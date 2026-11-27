"""
energy_map.py
=============
Adsorption-energy heat maps on (heterogeneous) surfaces.

  1. Surface  : host bulk (element / MP formula / MP id / CIF) -> slab, rotated so the normal is +z.
                Optionally substitute a dopant into the top layer(s): random alloy, a compact patch,
                or a stripe - e.g. a Ni-rich island on Cu(111).
  2. Grid     : lay an N x M grid of points over the surface cell. At every point the adsorbate's
                binding atom is placed above the local surface with its x, y pinned (FixCartesian);
                height and orientation relax with UMA. The slab is frozen by default (fast, and the
                map then reflects the surface as built).
  3. Map      : E_ads at every point -> periodic thin-plate-spline (RBF) interpolation -> a smooth,
                continuous energy surface. Darker = stronger binding (more negative E_ads).

  4. Compare  : a derived map re-uses a reference map's surface with some atoms substituted (e.g. one Cu
                -> Ni). Every point is recomputed (default) or only those within --local-radius of a changed
                atom (the rest copied from the reference). diff.png / diff.html show modified - reference.

Outputs (in the map directory): config.json, slab_initial.extxyz, slab_relaxed.extxyz, meta.json,
points.csv (one row per grid point, appended as they finish -> resumable), map.html, map.png
(+ diff.html, diff.png for derived maps).

Usage
  python energy_map.py maps/CuNi_patch_CO --host Cu --facet 111 --dopant Ni --pattern patch \
         --fraction 0.3 --adsorbate CO --grid 8
  python energy_map.py maps/CuNi_patch_CO              # resume an interrupted map
  python energy_map.py maps/CuNi_patch_CO --plot-only  # redraw map.html / map.png from points.csv
  python energy_map.py maps/Cu_H_Ni1 --reference maps/Cu_pure_H --substitute 120:Ni   # derived map
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from ase import Atom
from ase.constraints import FixAtoms, FixCartesian

from adsorption_pipeline import (INTERMEDIATES, REFERENCE_ENERGIES, build_slab, calculator_references,
                                 check_adsorbate, gas_reference, get_bulk, load_calculator, make_molecule,
                                 parse_miller, relax)

DEFAULTS = dict(host="Cu", mp_id=None, bulk_file=None, facet="111", termination=0, thickness=7.0,
                vacuum=15.0, min_ab=12.0, dopant=None, pattern="none", fraction=0.25, layers=1, seed=0,
                adsorbate="CO", rotation=0.0, tilt=0.0, height="auto", grid=8, freeze_slab=True,
                fmax=0.05, steps=200, model={"backend": "uma", "name": "uma-s-1p1", "device": None},
                references="oc20", reference=None, substitutions=[], local_radius=None, site_points=True)
PATTERNS = ("none", "single", "random", "patch", "stripe")

# Single-hue sequential ramp (light -> dark blue), kept as an option.
BLUES = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
         "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
# Multi-hue colour scales (the advisor asked for more than shades of one colour). Each is listed low -> high,
# so the low end = most negative E_ads = strongest binding. Viridis/Cividis are perceptually uniform and
# colour-blind safe; Turbo has the most contrast but is not perceptually uniform.
COLORSCALES = {"Viridis": "Viridis", "Plasma": "Plasma", "Turbo": "Turbo", "Cividis": "Cividis",
               "Blues (single hue)": [[k / (len(BLUES) - 1), c] for k, c in enumerate(BLUES[::-1])]}
# Diverging scale for difference maps: blue = binds MORE strongly after the change, red = less, white = no change
DIFF_SCALE = [[0.0, "#08306b"], [0.2, "#2171b5"], [0.4, "#9ecae1"], [0.5, "#f7f7f7"], [0.6, "#fcbba1"],
              [0.8, "#cb181d"], [1.0, "#67000d"]]
# Atom colours for the "balls" view (Jmol palette for common metals)
ELEMENT_COLORS = {"Cu": "#C88033", "Ni": "#50D050", "Co": "#F090A0", "Fe": "#E06633", "Zn": "#7D80B0",
                  "Ag": "#C0C0C0", "Au": "#FFD123", "Pd": "#006985", "Pt": "#D0D0E0", "Al": "#BFA6A6",
                  "Rh": "#0A7D8C", "Ru": "#248F8F", "Ir": "#175487", "Mo": "#54B5B5", "W": "#2194D6"}


# --------------------------------------------------------------------------- geometry helpers
def layer_index(atoms, tol=0.6):
    """0 = topmost layer, 1 = next, ... (atoms grouped by z with gaps > tol)."""
    z = atoms.positions[:, 2]
    order = np.argsort(-z)
    layers = np.empty(len(z), dtype=int)
    current, last = 0, z[order[0]]
    for i in order:
        if last - z[i] > tol:
            current += 1
        layers[i] = current
        last = z[i]
    return layers


def lateral_distance(atoms, xy, xy0):
    """In-plane minimum-image distances from points xy (N,2) to xy0 (2,)."""
    cell2 = atoms.cell[:2, :2]
    inv = np.linalg.inv(cell2)
    frac = (np.atleast_2d(xy) - xy0) @ inv
    frac -= np.round(frac)
    best = np.full(len(frac), np.inf)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            d = (frac + [i, j]) @ cell2
            best = np.minimum(best, np.linalg.norm(d, axis=1))
    return best


def prepare_slab(atoms):
    """Tags (1 = top layer, 0 = below) and the bottom half fixed - recomputed from geometry so it
    survives a round trip through extxyz."""
    layers = layer_index(atoms)
    atoms.set_tags(np.where(layers == 0, 1, 0))
    z = atoms.positions[:, 2]
    atoms.set_constraint(FixAtoms(indices=np.where(z < 0.5 * (z.min() + z.max()))[0]))
    return atoms


def substitute(atoms, dopant, pattern, fraction, layers=1, seed=0):
    """Replace a fraction of the atoms in the top `layers` layers (0 = all) by `dopant`.
    random: uniformly at random | patch: a compact island around the cell centre (a column through
    the substituted layers) | stripe: a band parallel to b through the cell centre."""
    if not dopant or pattern == "none" or (fraction <= 0 and pattern != "single"):
        return []
    lay = layer_index(atoms)
    cands = np.where(lay < layers)[0] if layers > 0 else np.arange(len(atoms))
    n = 1 if pattern == "single" else int(round(fraction * len(cands)))
    if n == 0:
        return []
    if pattern == "single":   # one dopant atom in the top layer, the one nearest the cell centre
        centre = 0.5 * (atoms.cell[0, :2] + atoms.cell[1, :2])
        top = np.where(lay == 0)[0]
        chosen = top[[int(np.argmin(lateral_distance(atoms, atoms.positions[top, :2], centre)))]]
    elif pattern == "random":
        chosen = np.random.default_rng(seed).choice(cands, n, replace=False)
    elif pattern == "patch":
        centre = 0.5 * (atoms.cell[0, :2] + atoms.cell[1, :2])
        d = lateral_distance(atoms, atoms.positions[cands, :2], centre)
        chosen = cands[np.argsort(d, kind="stable")[:n]]
    elif pattern == "stripe":
        u = atoms.get_scaled_positions()[cands, 0]
        d = np.abs(u - 0.5)
        chosen = cands[np.argsort(np.minimum(d, 1 - d), kind="stable")[:n]]
    else:
        raise ValueError(f"pattern must be one of {PATTERNS}")
    symbols = atoms.get_chemical_symbols()
    for i in chosen:
        symbols[i] = dopant
    atoms.set_chemical_symbols(symbols)
    return sorted(int(i) for i in chosen)


def build_surface(cfg, log=print):
    """Config -> ASE slab with normal along +z, a along x, optional dopant pattern applied."""
    from pymatgen.io.ase import AseAtomsAdaptor

    bulk, source = get_bulk(cfg.get("host"), cfg.get("mp_id"), cfg.get("bulk_file"), log=log)
    slab, n_term = build_slab(bulk, parse_miller(cfg["facet"]), cfg["thickness"], cfg["vacuum"],
                              int(cfg["termination"]), cfg["min_ab"])
    atoms = AseAtomsAdaptor.get_atoms(slab.get_orthogonal_c_slab())
    rcell, _ = atoms.cell.standard_form()
    atoms.set_cell(rcell, scale_atoms=True)
    atoms.wrap()
    if atoms.cell[2, 2] < 0:
        raise RuntimeError("unexpected cell orientation (c points down)")
    doped = substitute(atoms, cfg.get("dopant"), cfg.get("pattern", "none"), float(cfg.get("fraction", 0)),
                       int(cfg.get("layers", 1)), int(cfg.get("seed", 0)))
    prepare_slab(atoms)
    top_symbols = np.array(atoms.get_chemical_symbols())[atoms.get_tags() == 1]
    info = dict(source=source, n_terminations=n_term, n_atoms=len(atoms), n_doped=len(doped),
                formula=atoms.get_chemical_formula(mode="metal"),
                top_layer="".join(f"{s}{c}" for s, c in _count(top_symbols)))
    log(f"[surface] {cfg.get('host') or cfg.get('mp_id')}({cfg['facet']}) from {source}: {len(atoms)} atoms, "
        f"top layer {info['top_layer']}, cell {atoms.cell.lengths()[0]:.1f} x {atoms.cell.lengths()[1]:.1f} A")
    return atoms, info


def _count(symbols):
    u, c = np.unique(symbols, return_counts=True)
    return list(zip(u, c))


def surface_sites(slab, tol=1.2):
    """High-symmetry adsorption sites of the top layer, found geometrically (periodic):
    ontop = above an atom, bridge = midpoint of two touching atoms, hollow = centre of three mutually touching
    atoms (fcc/hcp told apart by whether a second-layer atom sits underneath). Returns a list of dicts
    {kind, x, y, atoms (slab indices), sub (hcp/fcc for hollows)} in a fixed, geometry-determined order."""
    layers = layer_index(slab)
    top = np.where(layers == 0)[0]
    sec = np.where(layers == 1)[0]
    cell2 = slab.cell[:2, :2]
    inv = np.linalg.inv(cell2)
    P = slab.positions[top, :2]
    shifts = [np.array([i, j]) @ cell2 for i in (-1, 0, 1) for j in (-1, 0, 1)]
    # nearest-neighbour distance in the top layer
    dmin = min(np.linalg.norm(P[a] - P[b] - sh) for a in range(len(P)) for b in range(len(P)) for sh in shifts
               if a != b or np.linalg.norm(sh) > 1e-6)
    cut = tol * dmin
    neigh = {}   # (a, b) -> image shift vector of b relative to a, for touching pairs
    for a in range(len(P)):
        for b in range(len(P)):
            for sh in shifts:
                if (a == b and np.linalg.norm(sh) < 1e-6):
                    continue
                if np.linalg.norm(P[b] + sh - P[a]) < cut:
                    neigh.setdefault(a, []).append((b, sh))
    out, seen = [], []

    def add(kind, xy, atoms_idx, sub=""):
        f = (np.asarray(xy) @ inv) % 1.0
        f[np.isclose(f, 1.0, atol=1e-6)] = 0.0
        xy = f @ cell2
        for q in seen:
            d = (xy - q) @ inv
            d -= np.round(d)
            if np.linalg.norm(d @ cell2) < 0.25:
                return
        seen.append(xy)
        out.append(dict(kind=kind, x=float(xy[0]), y=float(xy[1]), atoms=[int(top[k]) for k in atoms_idx], sub=sub))

    for a in range(len(P)):
        add("ontop", P[a], [a])
    for a in range(len(P)):
        for b, sh in neigh.get(a, []):
            add("bridge", (P[a] + P[b] + sh) / 2, [a, b])
    for a in range(len(P)):
        nb = neigh.get(a, [])
        for x in range(len(nb)):
            for y in range(x + 1, len(nb)):
                (b, sb), (c, sc) = nb[x], nb[y]
                if np.linalg.norm((P[b] + sb) - (P[c] + sc)) < cut:
                    centre = (P[a] + P[b] + sb + P[c] + sc) / 3
                    sub = ""
                    if len(sec):
                        dsec = lateral_distance(slab, slab.positions[sec, :2], centre).min()
                        sub = "hcp" if dsec < 0.5 * dmin else "fcc"
                    add("hollow", centre, [a, b, c], sub)
    return out


def site_points(slab):
    """surface_sites() as grid-point rows (i < 0 so they never collide with the regular grid's i, j)."""
    inv = np.linalg.inv(slab.cell[:2, :2])
    code = {"ontop": 0, "bridge": 1, "hollow": 2}
    rows = []
    for k, st in enumerate(surface_sites(slab)):
        u, v = np.array([st["x"], st["y"]]) @ inv
        rows.append(dict(i=-(k + 1), j=code[st["kind"]], u=u, v=v, x=st["x"], y=st["y"],
                         kind=st["kind"] + (f"-{st['sub']}" if st["sub"] else "")))
    return pd.DataFrame(rows)


def grid_points(atoms, n, sites=False):
    """n points along the longer in-plane vector, proportionally fewer along the shorter one.
    sites=True also adds every high-symmetry site: a regular grid coarser than half the atom spacing aliases
    the periodic energy surface (peaks over atoms fall between grid points), the sites pin the extremes."""
    la, lb = atoms.cell.lengths()[:2]
    na, nb = (n, max(2, int(round(n * lb / la)))) if la >= lb else (max(2, int(round(n * la / lb))), n)
    u, v = (np.arange(na) + 0.5) / na, (np.arange(nb) + 0.5) / nb
    rows = []
    for i, uu in enumerate(u):
        for j, vv in enumerate(v):
            x, y = np.array([uu, vv]) @ atoms.cell[:2, :2]
            rows.append(dict(i=i, j=j, u=uu, v=vv, x=x, y=y, kind="grid"))
    grid = pd.DataFrame(rows)
    return pd.concat([grid, site_points(atoms)], ignore_index=True) if sites else grid


def local_top(atoms, xy, radius=2.6):
    """Height of the highest slab atom within `radius` (in-plane) of xy - follows steps."""
    d = lateral_distance(atoms, atoms.positions[:, :2], np.asarray(xy))
    near = d < radius
    return atoms.positions[near, 2].max() if near.any() else atoms.positions[:, 2].max()


START_HEIGHT = {"H": 1.0, "O": 1.2, "N": 1.3, "C": 1.7}   # Å above the local surface, by binding atom


def start_height(name, height="auto"):
    """'auto' = a height suited to the binding atom. A generic 1.8 Å start is too high for H: UMA pushes an H
    started 1.8 Å above a Ni-containing hollow off the surface (+3.1 eV), while from 1.0 Å it binds at -0.21 eV."""
    if height not in (None, "auto"):
        return float(height)
    return START_HEIGHT.get(INTERMEDIATES[name][0][0], 1.8)


def place_adsorbate(slab, name, xy, height, rotation, tilt, freeze_slab):
    """Put the adsorbate above point xy of the slab at its start height. The slab is frozen (or only its
    bottom layers are) and the adsorbate's binding atom may move only vertically, so it stays over xy."""
    atoms = slab.copy()
    n_slab = len(atoms)
    z0 = local_top(slab, xy) + start_height(name, height)
    mol = make_molecule(name, rotation, tilt)
    for site in mol:
        x, y, z = site.coords + [xy[0], xy[1], z0]
        atoms.append(Atom(site.specie.symbol, (x, y, z), tag=2))
    fixed = np.arange(n_slab) if freeze_slab else slab.constraints[0].index
    atoms.set_constraint([FixAtoms(indices=fixed), FixCartesian(n_slab, mask=(True, True, False))])
    return atoms


# --------------------------------------------------------------------------- run
def load_config(out_dir):
    with open(os.path.join(out_dir, "config.json")) as f:
        cfg = {**DEFAULTS, **json.load(f)}
    return cfg


def write_config(out_dir, cfg):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({**DEFAULTS, **cfg}, f, indent=2)


def resolve_map_dir(ref, out_dir):
    """A reference given as a bare map name lives next to out_dir (under maps/)."""
    if not ref:
        return None
    if os.path.isdir(ref):
        return ref
    return os.path.join(os.path.dirname(os.path.abspath(out_dir)), ref)


def apply_substitutions(atoms, substitutions):
    """[{'index': 120, 'element': 'Ni'}, ...] -> atoms with those sites swapped (geometry unchanged)."""
    symbols = atoms.get_chemical_symbols()
    for sub in substitutions:
        i = int(sub["index"])
        if not 0 <= i < len(symbols):
            raise ValueError(f"substitution index {i} outside the slab (0..{len(symbols) - 1})")
        symbols[i] = sub["element"]
    atoms.set_chemical_symbols(symbols)
    return atoms


def derived_config(ref_dir, substitutions, local_radius=None):
    """Config for a map that re-uses ref_dir's surface and grid with some atoms substituted."""
    cfg = load_config(ref_dir)
    cfg.update(reference=os.path.basename(os.path.normpath(ref_dir)), substitutions=list(substitutions),
               local_radius=local_radius)
    return cfg


def prepare_map(out_dir, log=print):
    """Build (or reload) the surface and the grid without running any model."""
    from ase.io import read, write

    cfg = load_config(out_dir)
    path = os.path.join(out_dir, "slab_initial.extxyz")
    if os.path.exists(path):
        atoms = prepare_slab(read(path))
        with open(os.path.join(out_dir, "surface.json")) as f:
            info = json.load(f)
    elif cfg.get("reference"):
        # derived map: identical starting geometry as the reference, only the chosen atoms swapped
        ref_dir = resolve_map_dir(cfg["reference"], out_dir)
        atoms = prepare_slab(apply_substitutions(read(os.path.join(ref_dir, "slab_initial.extxyz")),
                                                 cfg.get("substitutions", [])))
        with open(os.path.join(ref_dir, "surface.json")) as f:
            info = json.load(f)
        top_symbols = np.array(atoms.get_chemical_symbols())[atoms.get_tags() == 1]
        info.update(formula=atoms.get_chemical_formula(mode="metal"),
                    top_layer="".join(f"{s}{c}" for s, c in _count(top_symbols)),
                    reference=cfg["reference"], substitutions=cfg.get("substitutions", []))
        log(f"[surface] derived from {cfg['reference']}: "
            + ", ".join(f"#{s['index']} -> {s['element']}" for s in cfg.get("substitutions", [])))
        write(path, atoms)
        with open(os.path.join(out_dir, "surface.json"), "w") as f:
            json.dump(info, f, indent=2, default=int)
    else:
        atoms, info = build_surface(cfg, log)
        write(path, atoms)
        with open(os.path.join(out_dir, "surface.json"), "w") as f:
            json.dump(info, f, indent=2, default=int)
    return cfg, atoms, info, grid_points(atoms, int(cfg["grid"]), bool(cfg.get("site_points", True)))


POINT_COLUMNS = ["i", "j", "kind", "u", "v", "x", "y", "E_total", "E_ads", "converged", "steps", "flags", "error",
                 "height", "nearest_element", "n_dopant_within_3A", "source", "seconds"]


def _append_row(pts_path, row):
    """Append one grid point, columns in the file's own header order (old maps lack 'source')."""
    if os.path.exists(pts_path):
        with open(pts_path) as f:
            header = f.readline().strip().split(",")
        pd.DataFrame([row]).reindex(columns=header).to_csv(pts_path, mode="a", header=False, index=False)
    else:
        pd.DataFrame([row]).reindex(columns=POINT_COLUMNS).to_csv(pts_path, index=False)


def load_points(map_dir):
    """Read the map's points.csv (one row per sampled point: position, E_ads, flags), or None if absent."""
    p = os.path.join(map_dir, "points.csv")
    if not os.path.exists(p):
        return None
    pts = pd.read_csv(p)
    if "kind" not in pts:   # maps started before site points existed: rebuild the label from the index
        pts["kind"] = np.where(pts.i >= 0, "grid", pts.j.map({0: "ontop", 1: "bridge", 2: "hollow"}))
    return pts


def difference_points(mod, ref):
    """Grid points of a derived map minus its reference (same grid): E_ads = modified - reference."""
    m = usable_points(mod).merge(usable_points(ref)[["i", "j", "E_ads"]].rename(columns={"E_ads": "E_ref"}),
                                 on=["i", "j"], how="inner")
    m["E_mod"] = m["E_ads"]
    m["E_ads"] = m["E_mod"] - m["E_ref"]
    return m


def run_map(out_dir, calc=None, log=print):
    """Compute every grid point not yet in points.csv. Safe to interrupt and re-run."""
    from ase.io import read, write

    cfg, slab0, info, grid = prepare_map(out_dir, log)
    m = cfg["model"]
    meta_path = os.path.join(out_dir, "meta.json")
    pts_path = os.path.join(out_dir, "points.csv")
    done = pd.read_csv(pts_path) if os.path.exists(pts_path) else pd.DataFrame(columns=["i", "j"])
    if "error" in done and (done["error"].fillna("").astype(str) != "").any():
        # points that crashed (e.g. a CUDA error) are dropped so the resume recomputes them
        bad = done["error"].fillna("").astype(str) != ""
        log(f"[map] recomputing {int(bad.sum())} points that failed last time")
        done = done[~bad]
        done.to_csv(pts_path, index=False)
    done_ij = set(zip(done.i, done.j))
    todo = grid[[(r.i, r.j) not in done_ij for r in grid.itertuples()]]
    log(f"[map] {len(grid)} grid points, {len(done_ij)} done, {len(todo)} to run")
    if todo.empty:
        return pd.read_csv(pts_path)

    calc = calc or load_calculator(m["name"], m.get("device"), m["backend"], log)
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        slab = prepare_slab(read(os.path.join(out_dir, "slab_relaxed.extxyz")))
    else:
        slab = slab0.copy()
        e_slab, conv, n = relax(slab, calc, cfg["fmax"], 300)
        write(os.path.join(out_dir, "slab_relaxed.extxyz"), slab)
        refs = calculator_references(calc, cfg["fmax"], log) if cfg["references"] == "calculator" \
            else REFERENCE_ENERGIES
        meta = dict(E_slab=e_slab, slab_converged=conv, slab_steps=n, references=refs)
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        log(f"[map] clean slab relaxed: E = {e_slab:.3f} eV ({n} steps)")
    e_ref = gas_reference(cfg["adsorbate"], meta["references"])
    dopant = cfg.get("dopant") or (cfg["substitutions"][0]["element"] if cfg.get("substitutions") else None)
    top = np.where(slab.get_tags() == 1)[0]
    symbols = np.array(slab.get_chemical_symbols())
    # local recompute: points farther than local_radius from every substituted atom are copied from the
    # reference map (the slab is frozen, so a far-away change barely moves them); the rest are recomputed
    ref_pts, changed_xy = None, None
    if cfg.get("reference") and cfg.get("local_radius"):
        ref_pts = load_points(resolve_map_dir(cfg["reference"], out_dir))
        changed_xy = slab0.positions[[int(s["index"]) for s in cfg.get("substitutions", [])], :2]
        if ref_pts is not None:
            ref_pts = ref_pts.set_index(["i", "j"])
    times = []
    for k, p in enumerate(todo.itertuples()):
        t0 = time.time()
        xy = np.array([p.x, p.y])
        if ref_pts is not None and len(changed_xy) and (p.i, p.j) in ref_pts.index and                 min(lateral_distance(slab, changed_xy, xy)) > float(cfg["local_radius"]):
            row = {**ref_pts.loc[(p.i, p.j)].to_dict(), "i": p.i, "j": p.j, "source": "copied_from_reference",
                   "seconds": 0.0}
            _append_row(pts_path, row)
            with open(os.path.join(out_dir, "progress.json"), "w") as f:
                json.dump(dict(done=len(done_ij) + k + 1, total=len(grid), eta_s=0, updated=time.time()), f)
            continue
        atoms = place_adsorbate(slab, cfg["adsorbate"], xy, cfg["height"], cfg["rotation"], cfg["tilt"],
                                cfg["freeze_slab"])
        initial = atoms.copy()
        n_slab = len(slab)
        try:
            e, conv, nsteps = relax(atoms, calc, cfg["fmax"], int(cfg["steps"]))
            flags = check_adsorbate(initial, atoms, np.array([0.0, 0.0, 1.0]), n_slab)
            if "desorbed" in flags:
                # flew off: retry from lower down (guards against spurious repulsive regions of the model)
                h_low = max(0.8, 0.6 * start_height(cfg["adsorbate"], cfg["height"]))
                retry = place_adsorbate(slab, cfg["adsorbate"], xy, h_low, cfg["rotation"], cfg["tilt"],
                                        cfg["freeze_slab"])
                init2 = retry.copy()
                e2, conv2, n2 = relax(retry, calc, cfg["fmax"], int(cfg["steps"]))
                flags2 = check_adsorbate(init2, retry, np.array([0.0, 0.0, 1.0]), n_slab)
                if "desorbed" not in flags2 or e2 < e:
                    atoms, e, conv, nsteps, flags = retry, e2, conv2, nsteps + n2, flags2 + ["retried_lower"]
            e_ads = e - meta["E_slab"] - e_ref
            err = ""
        except Exception as exc:
            e = e_ads = np.nan
            conv, nsteps, flags, err = False, 0, [], f"{type(exc).__name__}: {exc}"
        d_top = lateral_distance(slab, slab.positions[top, :2], xy)
        nearest = symbols[top][np.argmin(d_top)]
        row = dict(i=p.i, j=p.j, kind=p.kind, u=p.u, v=p.v, x=p.x, y=p.y, E_total=e, E_ads=e_ads, converged=conv,
                   steps=nsteps, flags=",".join(flags), error=err,
                   height=float(atoms.positions[n_slab, 2] - local_top(slab, xy)),
                   nearest_element=nearest,
                   n_dopant_within_3A=int(np.sum((symbols[top] == dopant) & (d_top < 3.0))) if dopant else 0,
                   source="computed", seconds=round(time.time() - t0, 2))
        _append_row(pts_path, row)
        times.append(row["seconds"])
        eta = np.mean(times) * (len(todo) - k - 1)
        log(f"[map] {k + 1}/{len(todo)} ({p.i},{p.j}) E_ads = {e_ads:+.3f} eV, {nsteps} steps"
            f"{' ' + row['flags'] if row['flags'] else ''} ({row['seconds']:.0f}s, ETA {eta / 60:.1f} min)")
        with open(os.path.join(out_dir, "progress.json"), "w") as f:
            json.dump(dict(done=len(done_ij) + k + 1, total=len(grid), eta_s=eta, updated=time.time()), f)
    pts = pd.read_csv(pts_path)
    save_plots(out_dir, slab, pts, cfg)
    return pts


# --------------------------------------------------------------------------- interpolation & plots
def usable_points(points):
    """Points that enter the interpolation: an energy, and the adsorbate neither flew off nor sank in
    (a desorbed point says nothing about binding at that spot and would spike the spline)."""
    flags = points["flags"].fillna("").astype(str) if "flags" in points else pd.Series("", index=points.index)
    bad = flags.str.contains("desorbed|sank_into_surface")
    return points[points["E_ads"].notna() & ~bad]


def interpolate_map(points, cell2, res=160, smoothing=0.0):
    """Periodic thin-plate-spline fit through the grid energies, evaluated on a rectangle covering the
    cell (points outside the cell take the value of their periodic image)."""
    from scipy.interpolate import RBFInterpolator

    pts = usable_points(points)
    xy, e = pts[["x", "y"]].to_numpy(), pts["E_ads"].to_numpy()
    a, b = cell2
    tiled = np.vstack([xy + i * a + j * b for i in (-1, 0, 1) for j in (-1, 0, 1)])
    rbf = RBFInterpolator(tiled, np.tile(e, 9), kernel="thin_plate_spline", smoothing=smoothing)
    corners = np.array([[0, 0], a, a + b, b])
    (x0, y0), (x1, y1) = corners.min(0), corners.max(0)
    nx = res
    ny = max(20, int(res * (y1 - y0) / (x1 - x0)))
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    X, Y = np.meshgrid(xs, ys)
    q = np.c_[X.ravel(), Y.ravel()]
    frac = q @ np.linalg.inv(cell2)
    q = (frac % 1.0) @ cell2
    return xs, ys, rbf(q).reshape(X.shape)


def _top_atoms_tiled(slab, xs, ys):
    """Top-layer atoms plus periodic images that fall inside the plotted rectangle (index = slab index)."""
    top = np.where(slab.get_tags() == 1)[0]
    sym = np.array(slab.get_chemical_symbols())[top]
    a, b = slab.cell[0, :2], slab.cell[1, :2]
    rows = []
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            p = slab.positions[top, :2] + i * a + j * b
            inside = (p[:, 0] >= xs[0] - 0.5) & (p[:, 0] <= xs[-1] + 0.5) & \
                     (p[:, 1] >= ys[0] - 0.5) & (p[:, 1] <= ys[-1] + 0.5)
            rows += [(int(k), s, x, y, i == 0 and j == 0) for k, s, (x, y) in zip(top[inside], sym[inside], p[inside])]
    return pd.DataFrame(rows, columns=["index", "element", "x", "y", "home"])


def atom_traces(slab, xs, ys, style="balls", highlight=(), opacity=0.55, size=22):
    """Plotly traces for the top-layer atoms: 'balls' (shaded spheres in element colours), 'outlines', or none.
    Atoms whose index is in `highlight` (e.g. the substituted ones) get a thick ring."""
    import plotly.graph_objects as go

    if style == "none":
        return []
    df = _top_atoms_tiled(slab, xs, ys)
    traces = []
    for sym in sorted(df.element.unique(), key=lambda e: (df.element == e).sum(), reverse=True):
        sub = df[df.element == sym]
        color = ELEMENT_COLORS.get(sym, "#9CA3AF")
        if style == "balls":
            marker = dict(symbol="circle", size=size, color=color, opacity=opacity,
                          gradient=dict(type="radial", color="#FFFFFF"), line=dict(width=1, color="#1F2937"))
        else:
            marker = dict(symbol="circle-open", size=size * 0.6, color=color, line=dict(width=2.5))
        traces.append(go.Scatter(x=sub.x, y=sub.y, mode="markers", name=f"{sym} (top layer)", marker=marker,
                                 customdata=sub["index"], hovertemplate=f"{sym} atom #%{{customdata}}<extra></extra>"))
    hl = df[df["index"].isin(list(highlight))]
    if len(hl):
        traces.append(go.Scatter(x=hl.x, y=hl.y, mode="markers", name="substituted", hoverinfo="skip",
                                 marker=dict(symbol="circle-open", size=size + 8, color="#111827",
                                             line=dict(width=3))))
    return traces


def map_figure(slab, points, cfg, smoothing=0.0, colorscale="Viridis", show_points=True, atoms_style="balls",
               res=160, kind="value", highlight=(), zrange=None, height=560, title=None):
    """kind='value': E_ads with a multi-hue scale (low end = strongest binding).
    kind='difference': `points` holds modified - reference values; diverging scale centred on 0."""
    import plotly.graph_objects as go

    cell2 = slab.cell[:2, :2]
    xs, ys, Z = interpolate_map(points, cell2, res, smoothing)
    ads = cfg["adsorbate"]
    if kind == "difference":
        lim = zrange or max(0.02, float(np.nanmax(np.abs(Z))))
        heat = go.Heatmap(x=xs, y=ys, z=Z, colorscale=DIFF_SCALE, zmid=0, zmin=-lim, zmax=lim, zsmooth="best",
                          colorbar=dict(title=dict(text=f"ΔE<sub>ads</sub> *{ads} (eV)<br>blue = binds more",
                                                   side="right"), thickness=14),
                          hovertemplate="x %{x:.2f} Å<br>y %{y:.2f} Å<br>ΔE<sub>ads</sub> %{z:+.3f} eV<extra></extra>")
    else:
        scale = COLORSCALES.get(colorscale, colorscale)
        zr = dict(zmin=zrange[0], zmax=zrange[1]) if zrange else {}
        heat = go.Heatmap(x=xs, y=ys, z=Z, colorscale=scale, zsmooth="best", **zr,
                          colorbar=dict(title=dict(text=f"E<sub>ads</sub> *{ads} (eV)", side="right"),
                                        thickness=14),
                          hovertemplate="x %{x:.2f} Å<br>y %{y:.2f} Å<br>E<sub>ads</sub> %{z:.3f} eV<extra></extra>")
    fig = go.Figure(heat)
    a, b = cell2
    cell = np.array([[0, 0], a, a + b, b, [0, 0]])
    fig.add_trace(go.Scatter(x=cell[:, 0], y=cell[:, 1], mode="lines", name="unit cell", hoverinfo="skip",
                             line=dict(color="#0f172a", width=1.5, dash="dash")))
    for t in atom_traces(slab, xs, ys, atoms_style, highlight):
        fig.add_trace(t)
    if show_points:
        p = points.dropna(subset=["E_ads"])
        flags = p["flags"].fillna("") if "flags" in p else pd.Series([""] * len(p), index=p.index)
        fig.add_trace(go.Scatter(
            x=p.x, y=p.y, mode="markers", name="computed points",
            marker=dict(symbol="cross-thin", size=8, line=dict(width=1.5, color="#f8fafc")),
            customdata=np.c_[p.E_ads, p.nearest_element, flags],
            hovertemplate="point: %{customdata[0]:.3f} eV<br>nearest %{customdata[1]}<br>%{customdata[2]}<extra></extra>"))
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=70 if title else 40, b=10),
                      title=dict(text=title, x=0, font=dict(size=14)) if title else None,
                      legend=dict(orientation="h", y=1.06, x=0),
                      xaxis=dict(title="x (Å)", range=[xs[0], xs[-1]], showgrid=False, constrain="domain"),
                      yaxis=dict(title="y (Å)", range=[ys[0], ys[-1]], showgrid=False, scaleanchor="x",
                                 scaleratio=1))
    return fig


def _mpl_map(ax, slab, points, cfg, kind="value", highlight=(), cmap="viridis", vlim=None):
    """Matplotlib version of map_figure (for PNG reports)."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    xs, ys, Z = interpolate_map(points, slab.cell[:2, :2], res=300)
    if kind == "difference":
        lim = vlim or max(0.02, float(np.nanmax(np.abs(Z))))
        diff_cmap = LinearSegmentedColormap.from_list("diff", [(q, c) for q, c in DIFF_SCALE])
        im = ax.imshow(Z, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], cmap=diff_cmap,
                       norm=TwoSlopeNorm(0, -lim, lim), interpolation="bicubic")
    else:
        im = ax.imshow(Z, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], cmap=cmap, interpolation="bicubic",
                       vmin=vlim[0] if vlim else None, vmax=vlim[1] if vlim else None)
    df = _top_atoms_tiled(slab, xs, ys)
    for sym in df.element.unique():
        sub = df[df.element == sym]
        ax.scatter(sub.x, sub.y, s=170, c=ELEMENT_COLORS.get(sym, "#9CA3AF"), alpha=0.55, edgecolors="#1F2937",
                   linewidths=0.8, label=sym)
    hl = df[df["index"].isin(list(highlight))]
    if len(hl):
        ax.scatter(hl.x, hl.y, s=420, facecolors="none", edgecolors="#111827", linewidths=2.2, label="substituted")
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(ys[0], ys[-1])
    ax.set_xlabel("x (Å)")
    ax.set_ylabel("y (Å)")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    return im


def save_plots(out_dir, slab, points, cfg):
    """map.html / map.png, plus diff.html / diff.png when the map was derived from a reference."""
    if points.E_ads.notna().sum() < 4:
        return
    highlight = [int(s["index"]) for s in cfg.get("substitutions", [])]
    map_figure(slab, points, cfg, highlight=highlight).write_html(os.path.join(out_dir, "map.html"),
                                                                  include_plotlyjs="cdn")
    ref_pts = load_points(resolve_map_dir(cfg["reference"], out_dir)) if cfg.get("reference") else None
    diff = difference_points(points, ref_pts) if ref_pts is not None else None
    if diff is not None and len(diff) >= 4:
        map_figure(slab, diff, cfg, kind="difference", highlight=highlight).write_html(
            os.path.join(out_dir, "diff.html"), include_plotlyjs="cdn")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        what = (f" + {cfg['dopant']} {cfg['pattern']}" if cfg.get("dopant") and cfg["pattern"] != "none" else "")
        if highlight:
            what += " | " + ", ".join(f"#{x['index']}→{x['element']}" for x in cfg["substitutions"])
        fig, ax = plt.subplots(figsize=(7, 6))
        im = _mpl_map(ax, slab, points, cfg, highlight=highlight)
        fig.colorbar(im, ax=ax, label=f"E_ads *{cfg['adsorbate']} (eV)  (low = strong binding)")
        ax.set_title(f"*{cfg['adsorbate']} on {cfg.get('host')}({cfg['facet']}){what}")
        fig.savefig(os.path.join(out_dir, "map.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        if diff is not None and len(diff) >= 4:
            fig, ax = plt.subplots(figsize=(7, 6))
            im = _mpl_map(ax, slab, diff, cfg, kind="difference", highlight=highlight)
            fig.colorbar(im, ax=ax, label="ΔE_ads (modified − reference, eV); blue = binds more")
            ax.set_title(f"Change in *{cfg['adsorbate']} binding vs {cfg['reference']}")
            fig.savefig(os.path.join(out_dir, "diff.png"), dpi=150, bbox_inches="tight")
            plt.close(fig)
    except Exception as exc:
        print(f"[WARN] map.png skipped: {exc}")


# --------------------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir")
    p.add_argument("--host", help="element or MP formula of the host bulk")
    p.add_argument("--mp-id")
    p.add_argument("--bulk-file")
    p.add_argument("--facet")
    p.add_argument("--termination", type=int)
    p.add_argument("--min-ab", type=float, help="min in-plane cell size (A); bigger = room for patterns")
    p.add_argument("--thickness", type=float)
    p.add_argument("--dopant")
    p.add_argument("--pattern", choices=PATTERNS)
    p.add_argument("--fraction", type=float, help="fraction of candidate atoms replaced by the dopant")
    p.add_argument("--layers", type=int, help="substitute in the top N layers (0 = whole slab)")
    p.add_argument("--seed", type=int)
    p.add_argument("--adsorbate")
    p.add_argument("--rotation", type=float)
    p.add_argument("--tilt", type=float)
    p.add_argument("--grid", type=int, help="points along the longer cell vector")
    p.add_argument("--relax-slab", action="store_true", help="let the top half of the slab relax at every point")
    p.add_argument("--fmax", type=float)
    p.add_argument("--steps", type=int)
    p.add_argument("--model", help="uma-s-1p1 / uma-m-1p1")
    p.add_argument("--backend", choices=["uma", "emt"])
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--reference", help="derive from this map: same surface + grid, some atoms substituted")
    p.add_argument("--substitute", nargs="*", default=[], help="INDEX:ELEMENT pairs, e.g. 120:Ni 131:Ni")
    p.add_argument("--local-radius", type=float, default=None,
                   help="only recompute points within R A of a substituted atom; copy the rest from the reference")
    a = p.parse_args()

    if a.reference:
        if os.path.exists(os.path.join(a.out_dir, "points.csv")):
            raise SystemExit(f"{a.out_dir} already has results - use a new directory")
        subs = [{"index": int(x.split(":")[0]), "element": x.split(":")[1]} for x in a.substitute]
        if not subs:
            raise SystemExit("--reference needs at least one --substitute INDEX:ELEMENT")
        write_config(a.out_dir, derived_config(a.reference, subs, a.local_radius))
        run_map(a.out_dir, log=lambda m: print(m, flush=True))
        print(f"[map] done -> {a.out_dir}/points.csv, map.png, diff.png", flush=True)
        return

    new = {k: v for k, v in dict(host=a.host, mp_id=a.mp_id, bulk_file=a.bulk_file, facet=a.facet,
                                 termination=a.termination, min_ab=a.min_ab, thickness=a.thickness,
                                 dopant=a.dopant, pattern=a.pattern, fraction=a.fraction, layers=a.layers,
                                 seed=a.seed, adsorbate=a.adsorbate, rotation=a.rotation, tilt=a.tilt,
                                 grid=a.grid, fmax=a.fmax, steps=a.steps).items() if v is not None}
    if a.relax_slab:
        new["freeze_slab"] = False
    if a.model or a.backend:
        new["model"] = {**DEFAULTS["model"], **({"name": a.model} if a.model else {}),
                        **({"backend": a.backend} if a.backend else {})}
        if a.backend == "emt":
            new["references"] = "calculator"
    cfg_path = os.path.join(a.out_dir, "config.json")
    if new:
        if os.path.exists(os.path.join(a.out_dir, "points.csv")):
            raise SystemExit(f"{a.out_dir} already has results - use a new directory or omit the options to resume")
        if new.get("mp_id") or new.get("bulk_file"):
            new.setdefault("host", None)
        write_config(a.out_dir, {**(load_config(a.out_dir) if os.path.exists(cfg_path) else {}), **new})
    elif not os.path.exists(cfg_path):
        raise SystemExit("no config.json yet - pass at least --host/--mp-id/--bulk-file")

    log = lambda m: print(m, flush=True)  # noqa: E731
    if a.plot_only:
        from ase.io import read
        cfg = load_config(a.out_dir)
        slab = prepare_slab(read(os.path.join(a.out_dir, "slab_relaxed.extxyz")))
        save_plots(a.out_dir, slab, pd.read_csv(os.path.join(a.out_dir, "points.csv")), cfg)
        log(f"redrew {a.out_dir}/map.html and map.png")
    else:
        run_map(a.out_dir, log=log)
        log(f"[map] done -> {a.out_dir}/points.csv, map.html, map.png")


if __name__ == "__main__":
    main()
