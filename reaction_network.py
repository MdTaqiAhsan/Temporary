"""
reaction_network.py
===================
Full CO2 -> C1 reaction network on one surface, with every surface-step barrier from a UMA
nudged-elastic-band (NEB) calculation instead of BEP alpha/beta.

  stage        input                          output (in the run directory)
  -----------  -----------------------------  --------------------------------------------------------------
  1 surface    config.json                    slab.extxyz (relaxed), surface.json, sites.csv
  2 species    slab + network species         species.csv (every species x every distinct site),
                                              species/<name>.extxyz (most stable valid site)
  3 neb        species + network steps        neb/<step>__c<k>.json + .extxyz (band), neb.csv
  4 kinetics   species.csv + neb.csv          steps.csv (dE, Ea fwd/rev, k fwd/rev), pathways.csv,
                                              profiles.csv, network.png, profiles.png, bands.png

How a barrier is found (stage 3), algorithmically - no hand-built geometries:
  * every surface step is written as  combined  <->  separated : the bigger species of the step (e.g. COOH*)
    and the atoms that split off it (OH, or one H). For each of `n_configs` neighbouring sites the fragment is
    moved there from the relaxed combined species, and that separated state is relaxed. A state whose atoms
    re-bond, or whose fragment flies off, is rejected.
  * association steps run separated -> combined, dissociations combined -> separated. Each surviving pair of
    end points gets an NEB: IDPP interpolation, FIRE, then a climbing image, on `n_images` images.
  * the step's barrier is the LOWEST over the configurations (as the advisor suggested); every configuration is
    kept on disk for inspection.

Usage
  python reaction_network.py init runs/Cu111 --host Cu --facet 111
  python reaction_network.py all runs/Cu111              # resumable: re-run to continue after a stop
  python reaction_network.py status runs/Cu111
  python reaction_network.py kinetics runs/Cu111         # re-derive rates/figures (fast, no model)
  python reaction_network.py reslab runs/Cu111           # re-reference the bare slab (minutes), then kinetics
  python reaction_network.py diagram                     # draw the network (for checking, no calculations)
"""

import argparse
import glob
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from ase import Atom, Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.data import covalent_radii

from adsorption_pipeline import REFERENCE_ENERGIES, load_calculator, relax
from energy_map import build_surface, lateral_distance, layer_index, local_top, prepare_slab, surface_sites

warnings.filterwarnings("ignore")

PROJECT = os.path.dirname(os.path.abspath(__file__))
NETWORK_DEFAULT = os.path.join(PROJECT, "networks", "co2_to_c1.json")
KB = 8.617333262e-5          # eV/K
H_PLANCK = 4.135667696e-15   # eV s

DEFAULTS = dict(host="Cu", mp_id=None, bulk_file=None, facet="111", termination=0, thickness=7.0, vacuum=12.0,
                min_ab=7.0, max_layers=4, dopant=None, pattern="none", fraction=0.0, layers=1, seed=0,
                network=NETWORK_DEFAULT, steps=None, n_configs=3, n_images=7, fmax=0.05, relax_steps=300,
                neb_fmax=0.1, neb_steps=400, model={"backend": "uma", "name": "uma-s-1p1", "device": None},
                T_K=573.15)
STAGES = ("surface", "species", "neb", "kinetics")


# ============================================================================ config & io
def load_network(path=NETWORK_DEFAULT):
    """Read the reaction-network JSON (species, steps, pathways, gas energies) and check that every step
    balances its atoms."""
    with open(path, encoding="utf-8") as f:
        net = json.load(f)
    check_network(net)
    return net


def _composition(token, net):
    """'COOH*' / 'CO2(g)' -> Counter of elements."""
    from collections import Counter
    name = token.replace("*", "").replace("(g)", "")
    if name in net["species"]:
        return Counter(net["species"][name]["symbols"])
    import re
    c = Counter()
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", name):
        c[el] += int(n or 1)
    return c


def check_network(net):
    """Every step must conserve atoms, and every fragment index must exist in its combined species."""
    from collections import Counter
    for st in net["steps"]:
        lhs = sum((_composition(t, net) for t in st["reactants"]), Counter())
        rhs = sum((_composition(t, net) for t in st["products"]), Counter())
        if lhs != rhs:
            raise ValueError(f"step {st['id']} does not balance: {dict(lhs)} -> {dict(rhs)}")
        if st["type"] == "surface":
            n = len(net["species"][st["combined"]]["symbols"])
            if not all(0 <= i < n for i in st["fragment"]):
                raise ValueError(f"step {st['id']}: fragment {st['fragment']} outside {st['combined']} (0..{n - 1})")


def write_config(run_dir, cfg):
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**DEFAULTS, **cfg}, f, indent=2)


def load_config(run_dir):
    with open(os.path.join(run_dir, "config.json")) as f:
        return {**DEFAULTS, **json.load(f)}


def _jdump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


def stage_done(run_dir, stage):
    files = {"surface": "surface.json", "species": "species.csv", "neb": "neb.csv", "kinetics": "steps.csv"}
    return os.path.exists(os.path.join(run_dir, files[stage]))


def _calc(cfg, log):
    m = cfg["model"]
    return load_calculator(m["name"], m.get("device"), m["backend"], log)


def _read_slab(run_dir):
    from ase.io import read
    return prepare_slab(read(os.path.join(run_dir, "slab.extxyz")))


# ============================================================================ geometry helpers
def bonds(atoms, idx, scale=1.25):
    """Set of covalent bonds (i, j) among atom indices idx (minimum image)."""
    out = set()
    idx = list(idx)
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            d = atoms.get_distance(i, j, mic=True)
            if d < scale * (covalent_radii[atoms.numbers[i]] + covalent_radii[atoms.numbers[j]]):
                out.add((i, j))
    return out


def height_above(slab_part, atoms, i):
    """Height of atom i above the local surface (Å)."""
    return float(atoms.positions[i, 2] - local_top(slab_part, atoms.positions[i, :2]))


def place_species(slab, spec, xy, rotation=0.0):
    """slab + species with its origin above xy at the species' start height. Bottom half of slab fixed."""
    atoms = slab.copy()
    n_slab = len(slab)
    pos = np.array(spec["positions"], dtype=float)
    r = np.radians(rotation)
    pos = pos @ np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]]).T
    z0 = local_top(slab, xy) + spec["height"]
    for sym, p in zip(spec["symbols"], pos):
        atoms.append(Atom(sym, (p[0] + xy[0], p[1] + xy[1], p[2] + z0), tag=2))
    atoms.set_constraint(FixAtoms(indices=slab.constraints[0].index))
    return atoms, n_slab


def distinct_sites(slab):
    """One representative per distinct site: (kind, fcc/hcp, elements of the site atoms) - for an alloy every
    local chemical environment counts as its own site. Representative = nearest the cell centre."""
    centre = 0.5 * (slab.cell[0, :2] + slab.cell[1, :2])
    sym = slab.get_chemical_symbols()
    best = {}
    for st in surface_sites(slab):
        key = (st["kind"], st["sub"], "".join(sorted(sym[i] for i in st["atoms"])))
        d = float(lateral_distance(slab, np.array([[st["x"], st["y"]]]), centre)[0])
        if key not in best or d < best[key][0]:
            best[key] = (d, st)
    out = []
    for (kind, sub, els), (_, st) in sorted(best.items()):
        out.append(dict(site=f"{kind}{'-' + sub if sub else ''}-{els}", kind=kind, sub=sub, elements=els,
                        x=st["x"], y=st["y"]))
    return out


# ============================================================================ stage 1
def stage_surface(run_dir, calc=None, log=print):
    """Stage 1: build the slab from the run's config (host, facet, optional dopant), trim it to max_layers,
    relax it with UMA and write slab.extxyz, surface.json and the list of distinct sites (sites.csv)."""
    from ase.io import write
    cfg = load_config(run_dir)
    slab, info = build_surface({**cfg, "pattern": cfg.get("pattern") or "none"}, log)
    if cfg.get("max_layers"):   # pymatgen adds whole stacking repeats (3 or 6 layers for fcc(111)); trim the bottom
        lay = layer_index(slab)
        keep = np.where(lay < int(cfg["max_layers"]))[0]
        if len(keep) < len(slab):
            slab = slab[keep]
            slab.center(axis=2)
            prepare_slab(slab)
            info.update(n_atoms=len(slab), formula=slab.get_chemical_formula(mode="metal"),
                        layers=int(cfg["max_layers"]))
            log(f"[1 surface] trimmed to the top {cfg['max_layers']} layers: {len(slab)} atoms "
                f"(bottom {len(slab.constraints[0].index) // max(1, (slab.get_tags() == 1).sum())} fixed)")
    calc = calc or _calc(cfg, log)
    e, conv, n = relax(slab, calc, cfg["fmax"], cfg["relax_steps"])
    write(os.path.join(run_dir, "slab.extxyz"), slab)
    info.update(E_slab=e, converged=conv, steps=n, cell=[float(x) for x in slab.cell.lengths()])
    _jdump(os.path.join(run_dir, "surface.json"), info)
    sites = pd.DataFrame(distinct_sites(_read_slab(run_dir)))
    sites.to_csv(os.path.join(run_dir, "sites.csv"), index=False)
    log(f"[1 surface] {info['formula']}: E_slab = {e:.3f} eV ({n} steps), {len(sites)} distinct sites: "
        f"{', '.join(sites.site)}")
    return info


# ============================================================================ stage 2
def stage_species(run_dir, calc=None, log=print):
    """Every species on every distinct site -> E_ads; keep the most stable valid site."""
    from ase.io import write
    cfg = load_config(run_dir)
    net = load_network(cfg["network"])
    with open(os.path.join(run_dir, "surface.json")) as f:
        e_slab = json.load(f)["E_slab"]
    slab = _read_slab(run_dir)
    sites = pd.read_csv(os.path.join(run_dir, "sites.csv"))
    os.makedirs(os.path.join(run_dir, "species"), exist_ok=True)
    out_csv = os.path.join(run_dir, "species.csv")
    done = pd.read_csv(out_csv) if os.path.exists(out_csv) else pd.DataFrame(columns=["species", "site"])
    done_keys = set(zip(done.species, done.site))
    calc = calc or _calc(cfg, log)
    rows = []
    for name, spec in net["species"].items():
        for st in sites.itertuples():
            if (name, st.site) in done_keys:
                continue
            t0 = time.time()
            atoms, n_slab = place_species(slab, spec, np.array([st.x, st.y]))
            ads = list(range(n_slab, len(atoms)))
            b0 = bonds(atoms, ads)
            e, conv, nsteps = relax(atoms, calc, cfg["fmax"], cfg["relax_steps"])
            flags = []
            if bonds(atoms, ads) != b0:
                flags.append("bonds_changed")
            h = min(height_above(slab, atoms, i) for i in ads)
            if h > 3.2:
                flags.append("desorbed")
            if not conv:
                flags.append("not_converged")
            e_ads = e - e_slab - sum(REFERENCE_ENERGIES[s] for s in spec["symbols"])
            weak = spec.get("weak", False)
            valid = ("bonds_changed" not in flags) and (weak or "desorbed" not in flags)
            path = os.path.join(run_dir, "species", f"{name}__{st.site}.extxyz")
            write(path, atoms)
            row = dict(species=name, site=st.site, E_ads=e_ads, E_total=e, converged=conv, steps=nsteps,
                       min_height=round(h, 2), flags=",".join(flags), valid=valid, weak=weak,
                       seconds=round(time.time() - t0, 1), structure=os.path.relpath(path, run_dir))
            pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
            log(f"[2 species] {name:7s} @ {st.site:22s} E_ads = {e_ads:+.3f} eV "
                f"{'' if valid else '(rejected: ' + ','.join(flags) + ')'} ({row['seconds']:.0f}s)")
    df = pd.read_csv(out_csv)
    best = pick_best_species(df)
    for b in best.itertuples():
        src = os.path.join(run_dir, b.structure)
        dst = os.path.join(run_dir, "species", f"{b.species}.extxyz")
        with open(src) as fi, open(dst, "w") as fo:
            fo.write(fi.read())
    best.to_csv(os.path.join(run_dir, "species_best.csv"), index=False)
    log(f"[2 species] best sites: " + ", ".join(f"{r.species}@{r.site} {r.E_ads:+.2f}" for r in best.itertuples()))
    return best


def stage_reslab(run_dir, calc=None, log=print, tol=0.01):
    """Re-reference the bare-slab energy (fixes the Fe(110) artefact found on 2026-12-07).

    The bare slab from stage 1 can sit in a shallow local minimum: forces below fmax, but the slab relaxes
    further as soon as an adsorbate perturbs it. On Fe(110) every slab+adsorbate relaxation ended with the
    metal 0.6 A away from the stage-1 slab and 3.07 eV lower in energy, and that slab energy was booked as
    adsorption energy (all E_ads ~3 eV too negative). Here the adsorbate is stripped from every best-site
    species structure and the bare slab is relaxed again; the reference becomes the lowest of these and the
    stage-1 slab. E_ads (species.csv, species_best.csv) is recomputed from E_total with that reference.
    NEB results are untouched: start and end points of each band contain their own relaxed slab.
    Idempotent; backups *.bak_before_reslab are written once. Metals without the problem change by ~0."""
    from ase.io import read, write
    cfg = load_config(run_dir)
    net = load_network(cfg["network"])
    sj = os.path.join(run_dir, "surface.json")
    with open(sj) as f:
        surf = json.load(f)
    for name in ("surface.json", "species.csv", "species_best.csv", "steps.csv", "pathways.csv", "profiles.csv"):
        p = os.path.join(run_dir, name)
        if os.path.exists(p) and not os.path.exists(p + ".bak_before_reslab"):
            with open(p) as fi, open(p + ".bak_before_reslab", "w") as fo:
                fo.write(fi.read())
    e_orig = float(surf.get("E_slab_stage1", surf["E_slab"]))
    slab0 = _read_slab(run_dir)
    n = len(slab0)
    calc = calc or _calc(cfg, log)
    cand = [("stage-1 slab", e_orig, slab0)]
    for p in sorted(glob.glob(os.path.join(run_dir, "species", "*.extxyz"))):
        if "__" in os.path.basename(p):
            continue
        bare = read(p)[:n].copy()
        bare.set_tags(slab0.get_tags())
        bare.set_constraint(slab0.constraints[0].copy())
        e, conv, k = relax(bare, calc, cfg["fmax"], cfg["relax_steps"])
        cand.append((os.path.basename(p)[:-7], e, bare))
    src, e_new, slab_new = min(cand, key=lambda c: c[1])
    if e_orig - e_new < tol:
        src, e_new = "stage-1 slab", e_orig
    else:
        write(os.path.join(run_dir, "slab_reference.extxyz"), slab_new)
    surf.update(E_slab_stage1=e_orig, E_slab=e_new, reslab_correction_eV=e_new - e_orig, reslab_source=src,
                reslab_candidates=len(cand))
    _jdump(sj, surf)
    refs = {name: sum(REFERENCE_ENERGIES[s] for s in spec["symbols"]) for name, spec in net["species"].items()}
    sp = pd.read_csv(os.path.join(run_dir, "species.csv"))
    sp["E_ads"] = sp.E_total - e_new - sp.species.map(refs)
    sp.to_csv(os.path.join(run_dir, "species.csv"), index=False)
    pick_best_species(sp).to_csv(os.path.join(run_dir, "species_best.csv"), index=False)
    log(f"[reslab] E_slab {e_orig:.3f} -> {e_new:.3f} eV (correction {e_new - e_orig:+.3f} eV, from {src}; "
        f"{len(cand)} candidates); E_ads recomputed")
    return e_new - e_orig


def pick_best_species(df):
    """For each intermediate keep the lowest-energy placement that stayed intact on the surface (valid);
    if none stayed intact, fall back to the lowest one and mark it fallback=True."""
    rows = []
    for name, g in df.groupby("species", sort=False):
        ok = g[g.valid.astype(str).str.lower() == "true"]
        pick = (ok if len(ok) else g).sort_values("E_ads").iloc[0].to_dict()
        pick["fallback"] = len(ok) == 0
        rows.append(pick)
    return pd.DataFrame(rows)


# ============================================================================ stage 3
def separated_states(combined, n_slab, frag_local, slab, n_configs):
    """Move the fragment of the relaxed combined species to up to n_configs neighbouring sites, spread out
    around it. Returns [(atoms, site_dict)] (unrelaxed)."""
    ads = list(range(n_slab, len(combined)))
    frag = [n_slab + i for i in frag_local]
    rest = [i for i in ads if i not in frag]
    anchor = min(rest, key=lambda i: combined.positions[i, 2])
    a_xy = combined.positions[anchor, :2]
    cell2 = slab.cell[:2, :2]
    inv = np.linalg.inv(cell2)
    d_max = 0.5 * min(np.linalg.norm(cell2[0]), np.linalg.norm(cell2[1])) - 0.1   # stay inside the cell
    lowest = min(frag, key=lambda i: combined.positions[i, 2])
    el = combined[lowest].symbol
    prefer = {"H": ("hollow", "bridge", "ontop"), "O": ("hollow", "bridge", "ontop")}.get(el, ("hollow", "ontop", "bridge"))
    cands = []
    for st in surface_sites(slab):
        xy = np.array([st["x"], st["y"]])
        vec = (xy - a_xy) @ inv
        vec -= np.round(vec)
        vec = vec @ cell2
        d_a = float(np.linalg.norm(vec))
        d_r = min(float(lateral_distance(combined, combined.positions[[i], :2], xy)[0]) for i in rest)
        if 2.2 <= d_a <= min(4.6, d_max) and d_r >= 1.6:
            cands.append((prefer.index(st["kind"]), abs(d_a - 2.9), np.degrees(np.arctan2(vec[1], vec[0])),
                          a_xy + vec, st))
    cands.sort(key=lambda c: (c[0], c[1]))
    chosen = []
    for c in cands:
        if all(min(abs(c[2] - o[2]), 360 - abs(c[2] - o[2])) >= 50 for o in chosen):
            chosen.append(c)
        if len(chosen) == n_configs:
            break
    heights = {"H": 1.0, "O": 1.2, "C": 1.6}
    h_frag = heights.get(el, 1.5)
    out = []
    for _, _, ang, target, st in chosen:
        atoms = combined.copy()
        z = local_top(slab, target) + h_frag
        delta = np.array([target[0], target[1], z]) - atoms.positions[lowest]
        atoms.positions[frag] += delta
        # a physisorbed combined species (H2, H2O, HCOOH, CH3OH, CH4) floats ~3 Å up: lower what stays behind to
        # binding height too, or e.g. half of H2 is left as a lone H atom in vacuum (UMA gives it ~no force there)
        r_low = min(rest, key=lambda i: atoms.positions[i, 2])
        h_rest = atoms.positions[r_low, 2] - local_top(slab, atoms.positions[r_low, :2])
        if h_rest > 2.5:
            atoms.positions[rest, 2] -= h_rest - heights.get(atoms[r_low].symbol, 1.5)
        out.append((atoms, dict(site_kind=st["kind"] + (f"-{st['sub']}" if st["sub"] else ""),
                                angle=round(float(ang), 1), x=float(target[0]), y=float(target[1]))))
    return out


class _BandBatch:
    """Evaluates all moving images of a band in ONE batched UMA call per NEB step (each image's own call is
    dominated by CPU-side graph building, so batching roughly halves the time). Results are cached until any
    image moves."""

    def __init__(self, fc_calc, images):
        from fairchem.core.datasets.atomic_data import atomicdata_list_to_batch
        self.calc, self.images, self.key = fc_calc, images, None
        self._to_batch = atomicdata_list_to_batch

    def get(self, k):
        key = np.concatenate([img.positions.ravel() for img in self.images])
        if self.key is None or not np.array_equal(key, self.key):
            pred = self.calc.predictor.predict(self._to_batch([self.calc.a2g(img) for img in self.images]))
            E = pred["energy"].detach().cpu().numpy()
            F = pred["forces"].detach().cpu().numpy()
            self.E = E
            self.F = np.split(F, np.cumsum([len(img) for img in self.images])[:-1])
            self.key = key.copy()
        return float(self.E[k]), self.F[k].copy()


def _image_calc(batch, k):
    from ase.calculators.calculator import Calculator, all_changes

    class _ImageCalc(Calculator):
        implemented_properties = ["energy", "free_energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            e, f = batch.get(k)
            self.results = {"energy": e, "free_energy": e, "forces": f}

    return _ImageCalc()


def run_neb(initial, final, calc, n_images, fmax, steps, log=None):
    """IDPP-interpolated NEB with FIRE, then climbing image. End points must carry their energies."""
    from ase.mep import NEB
    from ase.optimize import FIRE

    images = [initial] + [initial.copy() for _ in range(n_images)] + [final]
    for img in images[1:-1]:
        img.set_constraint(FixAtoms(indices=initial.constraints[0].index))
    batched = hasattr(calc, "predictor") and hasattr(calc, "a2g")
    neb = NEB(images, climb=False, allow_shared_calculator=not batched, method="improvedtangent")
    try:
        neb.interpolate(method="idpp", mic=True, apply_constraint=False)
    except Exception:
        neb.interpolate(method="linear", mic=True, apply_constraint=False)
    if batched:
        band = _BandBatch(calc, images[1:-1])
        for k, img in enumerate(images[1:-1]):
            img.calc = _image_calc(band, k)
    else:
        for img in images[1:-1]:
            img.calc = calc
    opt = FIRE(neb, logfile=None)
    pre_conv = opt.run(fmax=max(0.15, fmax), steps=min(150, steps))
    n_pre = opt.nsteps
    neb.climb = True
    conv = opt.run(fmax=fmax, steps=steps)
    energies = [initial.get_potential_energy()]
    for img in images[1:-1]:
        e = img.get_potential_energy()
        f = img.get_forces()
        img.calc = SinglePointCalculator(img, energy=e, forces=f)
        energies.append(e)
    energies.append(final.get_potential_energy())
    return images, np.array(energies), bool(conv), int(opt.nsteps)   # FIRE's counter already spans both phases


def stage_neb(run_dir, calc=None, log=print, only=None):
    """Stage 3: for every surface step R1..R16, build n_configs separated start/end states around the
    combined species, relax them and run a climbing-image NEB for each. One json + band (.extxyz) per
    configuration goes into neb/; finished configurations are skipped, so the stage can be resumed."""
    from ase.io import read, write
    cfg = load_config(run_dir)
    net = load_network(cfg["network"])
    slab = _read_slab(run_dir)
    n_slab = len(slab)
    best = pd.read_csv(os.path.join(run_dir, "species_best.csv")).set_index("species")
    os.makedirs(os.path.join(run_dir, "neb"), exist_ok=True)
    wanted = only or cfg.get("steps")
    steps = [s for s in net["steps"] if s["type"] == "surface" and (not wanted or s["id"] in wanted)]
    calc = calc or _calc(cfg, log)
    for st in steps:
        combined = read(os.path.join(run_dir, "species", f"{st['combined']}.extxyz"))
        combined = prepare_combined(combined, slab)
        e_comb = float(best.loc[st["combined"], "E_total"])
        combined.calc = SinglePointCalculator(combined, energy=e_comb, forces=np.zeros((len(combined), 3)))
        ads = list(range(n_slab, len(combined)))
        frag = [n_slab + i for i in st["fragment"]]
        rest = [i for i in ads if i not in frag]
        b_comb = bonds(combined, ads)
        expect = {b for b in b_comb if not ((b[0] in frag) ^ (b[1] in frag))}
        seps = separated_states(combined, n_slab, st["fragment"], slab, cfg["n_configs"])
        if not seps:
            log(f"[3 neb] {st['id']}: no room to place the fragment - skipped")
        for k, (sep, site) in enumerate(seps):
            out_json = os.path.join(run_dir, "neb", f"{st['id']}__c{k}.json")
            if os.path.exists(out_json):
                continue
            t0 = time.time()
            res = dict(step=st["id"], label=st["label"], config=k, kind=st["kind"], **site, status="ok")
            e_sep, conv_sep, n_sep = relax(sep, calc, cfg["fmax"], cfg["relax_steps"])
            got = bonds(sep, ads)
            frag_h = min(height_above(slab, sep, i) for i in frag)
            weak = net["species"][st["combined"]].get("weak", False)
            res.update(E_separated=e_sep, E_combined=e_comb, separated_converged=conv_sep)
            if got != expect:
                res.update(status="rejected", reason="separated state re-bonded or broke apart" if
                           any((i in frag) ^ (j in frag) for i, j in got) else "fragment or rest changed bonds")
            elif frag_h > 3.2 and len(frag) == 1:
                res.update(status="rejected", reason="fragment left the surface")
            if res["status"] == "ok":
                sep.calc = SinglePointCalculator(sep, energy=e_sep, forces=np.zeros((len(sep), 3)))
                ini, fin = (sep, combined) if st["kind"] == "association" else (combined, sep)
                try:
                    images, E, conv, nsteps = run_neb(_with_energy(ini), _with_energy(fin), calc, cfg["n_images"],
                                                      cfg["neb_fmax"], cfg["neb_steps"])
                    its = int(np.argmax(E))
                    res.update(energies=[float(x) for x in E], Ea_fwd=float(E.max() - E[0]),
                               Ea_rev=float(E.max() - E[-1]), dE=float(E[-1] - E[0]), ts_image=its,
                               neb_converged=conv, neb_steps=nsteps,
                               barrierless=its in (0, len(E) - 1))
                    path = os.path.join(run_dir, "neb", f"{st['id']}__c{k}.extxyz")
                    write(path, images)
                    res["band"] = os.path.relpath(path, run_dir)
                except Exception as exc:
                    res.update(status="neb_failed", reason=f"{type(exc).__name__}: {exc}")
            res["seconds"] = round(time.time() - t0, 1)
            _jdump(out_json, res)
            _free_gpu_cache()
            if res["status"] == "ok":
                log(f"[3 neb] {st['id']:4s} c{k} ({site['site_kind']}): Ea = {res['Ea_fwd']:.3f} eV, "
                    f"dE = {res['dE']:+.3f} eV, {'converged' if res['neb_converged'] else 'NOT converged'} "
                    f"({res['neb_steps']} steps, {res['seconds']:.0f}s)")
            else:
                log(f"[3 neb] {st['id']:4s} c{k}: {res['status']} - {res.get('reason', '')} ({res['seconds']:.0f}s)")
    return collect_neb(run_dir, log)


def _free_gpu_cache():
    """PyTorch's caching allocator keeps growing over a long run of differently sized batches; on the 8 GB laptop
    GPU it reached 7.9 GB and spilled into shared memory (4x slower). Release it after every configuration."""
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _with_energy(atoms):
    a = atoms.copy()
    a.calc = SinglePointCalculator(a, energy=atoms.get_potential_energy(), forces=np.zeros((len(a), 3)))
    return a


def prepare_combined(atoms, slab):
    """Re-apply the slab's tags/constraint to a structure read back from disk."""
    n = len(slab)
    tags = np.zeros(len(atoms), dtype=int)
    tags[:n] = slab.get_tags()
    tags[n:] = 2
    atoms.set_tags(tags)
    atoms.set_constraint(FixAtoms(indices=slab.constraints[0].index))
    return atoms


def collect_neb(run_dir, log=print):
    """Gather every neb/*.json result into one table, neb.csv (one row per step x configuration)."""
    rows = []
    for p in sorted(glob.glob(os.path.join(run_dir, "neb", "*.json"))):
        with open(p) as f:
            r = json.load(f)
        r.pop("energies", None)
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(run_dir, "neb.csv"), index=False)
    if len(df):
        ok = df[df.status == "ok"]
        log(f"[3 neb] {len(df)} configurations, {len(ok)} with a band, over {df.step.nunique()} steps -> neb.csv")
    return df


# ============================================================================ stage 4
def token_energy(token, e_ads, gas):
    """Energy of one species token in a step: gas-phase energy for 'X(g)', adsorption energy for 'X*'."""
    name = token.replace("*", "").replace("(g)", "")
    return gas[name] if token.endswith("(g)") else e_ads[name]


def stage_kinetics(run_dir, log=print):
    """Thermodynamics from the best-site adsorption energies, barriers from NEB (lowest configuration)."""
    cfg = load_config(run_dir)
    net = load_network(cfg["network"])
    T = float(cfg.get("T_K") or net["conditions"]["T_K"])
    gas = net["gas_energies_eV"]
    best = pd.read_csv(os.path.join(run_dir, "species_best.csv"))
    e_ads = dict(zip(best.species, best.E_ads))
    neb = pd.read_csv(os.path.join(run_dir, "neb.csv")) if os.path.exists(os.path.join(run_dir, "neb.csv")) \
        else pd.DataFrame(columns=["step", "status"])
    kT = KB * T
    pref = kT / H_PLANCK
    rows = []
    for st in net["steps"]:
        dE = sum(token_energy(t, e_ads, gas) for t in st["products"]) - \
            sum(token_energy(t, e_ads, gas) for t in st["reactants"])
        row = dict(step=st["id"], reaction=st["label"], type=st["type"], dE=dE)
        if st["type"] == "surface":
            g = neb[(neb.step == st["id"]) & (neb.status == "ok")] if len(neb) else neb
            conv = g[g.neb_converged.astype(str).str.lower() == "true"] if len(g) else g
            pool = conv if len(conv) else g
            if len(pool):
                b = pool.sort_values("Ea_fwd").iloc[0]
                ea_neb = float(b.Ea_fwd)
                row.update(Ea_neb=ea_neb, dE_neb=float(b.dE), best_config=int(b.config),
                           configs_tried=int((neb.step == st["id"]).sum()), configs_ok=len(g),
                           neb_converged=bool(str(b.neb_converged).lower() == "true"),
                           barrierless=bool(str(b.barrierless).lower() == "true"))
                # barrier measured from the co-adsorbed end point; referenced to the separated (infinite
                # distance) states it can never be below the reaction energy
                Ea = max(ea_neb, dE, 0.0)
                row["source"] = "NEB"
            else:
                Ea = np.nan
                row.update(source="missing (no valid NEB)", configs_tried=int((neb.step == st["id"]).sum())
                           if len(neb) else 0, configs_ok=0)
        else:
            Ea = max(dE, 0.0)
            row["source"] = "non-activated adsorption" if st["type"] == "adsorption" else "desorption = dE"
        row.update(Ea_fwd=Ea, Ea_rev=Ea - dE if not np.isnan(Ea) else np.nan)
        row.update(k_fwd=pref * np.exp(-Ea / kT) if not np.isnan(Ea) else np.nan,
                   k_rev=pref * np.exp(-(Ea - dE) / kT) if not np.isnan(Ea) else np.nan)
        rows.append(row)
    steps = pd.DataFrame(rows)
    # for comparison: what the original 7-step model's placeholder BEP relation gives for the same reaction energy
    import kinetics as old
    old_map = {"R1": "R1", "R3": "R3", "R4": "R4", "R9": "R6", "R16": "R7"}   # this network -> kinetics.py ids
    bep = old.default_bep()
    steps["Ea_BEP_placeholder"] = [old.activation_energy(r.dE, bep[old_map[r.step]]["alpha"], bep[old_map[r.step]]["beta"],
                                                         old.STEPS[old_map[r.step]][5]) if r.step in old_map else np.nan
                                   for r in steps.itertuples()]
    steps.to_csv(os.path.join(run_dir, "steps.csv"), index=False)

    by = steps.set_index("step")
    prof_rows, path_rows = [], []
    for pname, pw in net["pathways"].items():
        E, states, ts_list, missing = 0.0, [0.0], [], []
        for k, sid in enumerate(pw["steps"]):
            r = by.loc[sid]
            ts = E + (r.Ea_fwd if not np.isnan(r.Ea_fwd) else max(r.dE, 0))
            if np.isnan(r.Ea_fwd):
                missing.append(sid)
            prof_rows.append(dict(pathway=pname, product=pw["product"], order=k, step=sid, reaction=r.reaction,
                                  E_before=E, E_ts=ts, E_after=E + r.dE))
            ts_list.append((ts, k, sid))
            E += r.dE
            states.append(E)
        # energetic span (Kozuch-Shaik, simplified): the largest climb from any earlier state to a later TS
        span, rds, tdi = -np.inf, None, None
        for ts, k, sid in ts_list:
            low = min(states[:k + 1])
            if ts - low > span:
                span, rds, tdi = ts - low, sid, int(np.argmin(states[:k + 1]))
        highest = max(ts_list)
        path_rows.append(dict(pathway=pname, product=pw["product"], n_steps=len(pw["steps"]), dE_overall=E,
                              highest_TS=highest[0], highest_TS_step=highest[2], energetic_span=span,
                              rate_determining_step=rds, missing_barriers=",".join(missing)))
    paths = pd.DataFrame(path_rows)
    # a route with a missing barrier (no valid NEB) would count that step as free, so it only competes when no
    # complete route to the product exists
    paths["complete"] = paths.missing_barriers.fillna("") == ""
    best_per = paths.sort_values(["complete", "energetic_span"], ascending=[False, True]) \
        .groupby("product").head(1).copy()
    w = np.exp(-(best_per.energetic_span - best_per.energetic_span.min()) / kT)
    best_per["relative_rate"] = w / w.sum()
    paths = paths.merge(best_per[["pathway", "relative_rate"]], on="pathway", how="left")
    paths["best_for_product"] = paths.relative_rate.notna()
    paths.to_csv(os.path.join(run_dir, "pathways.csv"), index=False)
    pd.DataFrame(prof_rows).to_csv(os.path.join(run_dir, "profiles.csv"), index=False)
    try:
        draw_network(net, os.path.join(run_dir, "network.png"), steps)
        draw_profiles(run_dir, net)
        draw_bands(run_dir, net)
    except Exception as exc:
        log(f"[WARN] figures skipped: {exc}")
    n_neb = int((steps.source == "NEB").sum())
    log(f"[4 kinetics] T = {T:.0f} K | {n_neb}/{(steps.type == 'surface').sum()} surface steps with NEB barriers | "
        "fastest route per product: " + ", ".join(f"{r.product} {r.energetic_span:.2f} eV ({r.pathway})"
                                                for r in best_per.sort_values("energetic_span").itertuples()))
    return steps, paths


# ============================================================================ figures
def draw_network(net, out_png, steps=None):
    """Reaction-network diagram. With `steps` the arrows are labelled and coloured by barrier."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    SX = 1.45   # horizontal stretch so neighbouring boxes leave room for their arrows
    L = {k: (v[0] * SX, v[1]) for k, v in net["layout"].items()}
    fig, ax = plt.subplots(figsize=(19, 7.8), dpi=160)
    ea = {}
    if steps is not None:
        ea = {r.step: r.Ea_fwd for r in steps.itertuples() if not pd.isna(r.Ea_fwd)}
    vals = [v for k, v in ea.items() if k.startswith("R")]
    norm = Normalize(vmin=0, vmax=max(1.5, max(vals) if vals else 1.5))
    cmap = plt.get_cmap("plasma_r")

    def label(name):
        import re
        return re.sub(r"(\d)", r"$_{\1}$", name)

    def node(name, gas=False):
        x, y = L[name]
        w, h = 1.5, 0.62
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    fc="#ffffff" if gas else "#eef4ff", ec="#475569" if gas else "#1d4ed8",
                                    lw=1.2, ls="--" if gas else "-", zorder=3))
        ax.text(x, y, label(name.replace("(g)", "")) + ("(g)" if gas else "*"), ha="center", va="center",
                fontsize=12, fontweight="bold" if not gas else "normal", color="#0f172a", zorder=4)

    def edge(a, b, sid, extra=""):
        (x1, y1), (x2, y2) = L[a], L[b]
        v = ea.get(sid)
        col = cmap(norm(v)) if v is not None else "#64748b"
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, lw=2.4 if v is not None else 1.6,
                              color=col, shrinkA=30, shrinkB=30, zorder=2, connectionstyle="arc3,rad=0.0")
        ax.add_patch(arr)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        txt = sid + (f"\n{v:.2f} eV" if v is not None else "") + (f"\n{extra}" if extra else "")
        ax.text(mx, my + 0.05, txt, ha="center", va="center", fontsize=8.5, color="#0f172a", zorder=5,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.9))

    c_species = ["CO2", "HCOO", "COOH", "HCOOH", "CO", "H2COOH", "HCO", "H2CO", "H3CO", "CH3OH", "CH3", "CH4"]
    for s in c_species:
        node(s)
    for g in ["CO2(g)", "HCOOH(g)", "CO(g)", "H2CO(g)", "CH3OH(g)", "CH4(g)"]:
        node(g, gas=True)
    edge("CO2(g)", "CO2", "A2")
    edge("CO2", "HCOO", "R2", "+H*")
    edge("CO2", "COOH", "R3", "+H*")
    edge("HCOO", "HCOOH", "R5", "+H*")
    edge("COOH", "HCOOH", "R6", "+H*")
    edge("COOH", "CO", "R4", "−OH*")
    edge("HCOOH", "H2COOH", "R7", "+H*")
    edge("H2COOH", "H2CO", "R8", "−OH*")
    edge("CO", "HCO", "R9", "+H*")
    edge("HCO", "H2CO", "R10", "+H*")
    edge("H2CO", "H3CO", "R11", "+H*")
    edge("H3CO", "CH3OH", "R12", "+H*")
    edge("H3CO", "CH3", "R13", "−O*")
    edge("CH3", "CH4", "R14", "+H*")
    edge("HCOOH", "HCOOH(g)", "D3")
    edge("CO", "CO(g)", "D1")
    edge("H2CO", "H2CO(g)", "D4")
    edge("CH3OH", "CH3OH(g)", "D5")
    edge("CH4", "CH4(g)", "D6")
    side = [("R1", "H₂* → 2H*  (H₂ dissociation; A1: H₂(g) → H₂*)"),
            ("R15", "O* + H* → OH*"), ("R16", "OH* + H* → H₂O*  (D2: H₂O* → H₂O(g))")]
    y0 = -3.75
    ax.text(6.3 * SX, y0 + 0.45, "Hydrogen and oxygen bookkeeping", fontsize=10.5, fontweight="bold", color="#0f172a")
    for i, (sid, txt) in enumerate(side):
        v = ea.get(sid)
        ax.text(6.3 * SX, y0 - 0.38 * i, f"{sid}: {txt}" + (f"   Ea = {v:.2f} eV" if v is not None else ""),
                fontsize=9.5, color="#334155")
    if vals:
        sm = ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01)
        cb.set_label("forward barrier Ea (eV)")
    ax.set_xlim(-2.6 * SX, 13.6 * SX)
    ax.set_ylim(-5.0, 3.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("CO₂ → C1 reaction network" + (" with NEB barriers" if vals else " (draft for verification)"),
                 fontsize=14, loc="left")
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def draw_profiles(run_dir, net):
    """Energy profile of the fastest pathway to each product (states + transition states)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    prof = pd.read_csv(os.path.join(run_dir, "profiles.csv"))
    paths = pd.read_csv(os.path.join(run_dir, "pathways.csv"))
    bestp = paths[paths.best_for_product]
    colors = {"CO": "#e66101", "HCOOH": "#5e3c99", "H2CO": "#1b9e77", "CH3OH": "#2166ac", "CH4": "#b2182b"}
    fig, ax = plt.subplots(figsize=(14, 6.2), dpi=160)
    for r in bestp.itertuples():
        g = prof[prof.pathway == r.pathway].sort_values("order")
        x = 0
        col = colors.get(r.product, "#333")
        for s in g.itertuples():
            ax.plot([x, x + 0.6], [s.E_before, s.E_before], color=col, lw=2.2)
            t = np.linspace(0, 1, 30)
            peak = max(s.E_ts, s.E_before, s.E_after)
            xx = x + 0.6 + t * 0.8
            yy = (1 - t) ** 2 * s.E_before + 2 * t * (1 - t) * (2 * peak - 0.5 * (s.E_before + s.E_after)) + t ** 2 * s.E_after
            ax.plot(xx, yy, color=col, lw=1.1, alpha=0.8)
            x += 1.4
        ax.plot([x, x + 0.6], [g.E_after.iloc[-1]] * 2, color=col, lw=2.2,
                label=f"{r.product} ({r.pathway}): span {r.energetic_span:.2f} eV, RDS {r.rate_determining_step}")
    ax.axhline(0, color="#cbd5e1", ls=":")
    ax.set_ylabel("Energy relative to CO₂(g) + H₂(g) (eV)")
    ax.set_xlabel("reaction coordinate (elementary steps)")
    ax.set_xticks([])
    ax.legend(fontsize=9, loc="lower left")
    ax.set_title("Fastest pathway to each C1 product (barriers from NEB)", loc="left")
    fig.savefig(os.path.join(run_dir, "profiles.png"), bbox_inches="tight")
    plt.close(fig)


def draw_bands(run_dir, net):
    """NEB energy bands of the lowest configuration of every surface step."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = sorted(glob.glob(os.path.join(run_dir, "neb", "*.json")))
    data = {}
    for p in files:
        with open(p) as f:
            r = json.load(f)
        if r.get("status") != "ok":
            continue
        if r["step"] not in data or r["Ea_fwd"] < data[r["step"]]["Ea_fwd"]:
            data[r["step"]] = r
    if not data:
        return
    ids = sorted(data, key=lambda s: int(s[1:]))
    n = len(ids)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 2.9 * rows), dpi=150, squeeze=False)
    for ax, sid in zip(axes.flat, ids):
        r = data[sid]
        E = np.array(r["energies"]) - r["energies"][0]
        ax.plot(range(len(E)), E, "o-", color="#2166ac", ms=4)
        ax.plot(int(np.argmax(E)), E.max(), "o", color="#b2182b", ms=7)
        ax.set_title(f"{sid}: {r['label']}\nEa {r['Ea_fwd']:.2f} eV, ΔE {r['dE']:+.2f} eV"
                     + ("" if r["neb_converged"] else " (not conv.)"), fontsize=8.5)
        ax.axhline(0, color="#cbd5e1", lw=0.8)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.supylabel("E − E(initial) (eV)")
    fig.supxlabel("NEB image")
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "bands.png"), bbox_inches="tight")
    plt.close(fig)


# ============================================================================ status / CLI
def status(run_dir):
    """Progress summary for the app and CLI: which stages are done, species and NEB counts, mean time
    per NEB configuration."""
    cfg = load_config(run_dir)
    net = load_network(cfg["network"])
    st = {s: stage_done(run_dir, s) for s in STAGES}
    n_species = len(net["species"])
    sites = pd.read_csv(os.path.join(run_dir, "sites.csv")) if os.path.exists(os.path.join(run_dir, "sites.csv")) else None
    sp = pd.read_csv(os.path.join(run_dir, "species.csv")) if os.path.exists(os.path.join(run_dir, "species.csv")) else None
    surf = [s for s in net["steps"] if s["type"] == "surface" and (not cfg.get("steps") or s["id"] in cfg["steps"])]
    neb_files = glob.glob(os.path.join(run_dir, "neb", "*.json"))
    secs = []
    for p in neb_files:
        with open(p) as f:
            secs.append(json.load(f).get("seconds", 0))
    return dict(stages=st, species_total=n_species * (len(sites) if sites is not None else 0),
                species_done=0 if sp is None else len(sp), neb_total=len(surf) * int(cfg["n_configs"]),
                neb_done=len(neb_files), neb_mean_s=float(np.mean(secs)) if secs else None)


def run_all(run_dir, log=print):
    """Run all four stages in order (surface -> species -> neb -> kinetics), skipping finished work."""
    cfg = load_config(run_dir)
    calc = None
    if not stage_done(run_dir, "surface"):
        calc = calc or _calc(cfg, log)
        stage_surface(run_dir, calc, log)
    calc = calc or _calc(cfg, log)
    stage_species(run_dir, calc, log)
    with open(os.path.join(run_dir, "surface.json")) as f:
        if "reslab_correction_eV" not in json.load(f):
            stage_reslab(run_dir, calc, log)
    stage_neb(run_dir, calc, log)
    stage_kinetics(run_dir, log)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("init")
    pi.add_argument("run_dir")
    for k in ("host", "mp_id", "bulk_file", "facet", "dopant", "pattern", "network"):
        pi.add_argument(f"--{k.replace('_', '-')}")
    for k in ("termination", "layers", "seed", "n_configs", "n_images", "neb_steps", "max_layers"):
        pi.add_argument(f"--{k.replace('_', '-')}", type=int)
    for k in ("thickness", "vacuum", "min_ab", "fraction", "fmax", "neb_fmax", "T_K"):
        pi.add_argument(f"--{k.replace('_', '-')}", type=float)
    pi.add_argument("--steps", nargs="*", help="only these surface steps (default: all)")
    pi.add_argument("--model")
    for name in STAGES + ("all", "status", "reslab"):
        sp = sub.add_parser(name)
        sp.add_argument("run_dir")
        if name == "neb":
            sp.add_argument("--only", nargs="*")
    pd_ = sub.add_parser("diagram")
    pd_.add_argument("--network", default=NETWORK_DEFAULT)
    pd_.add_argument("--out", default=os.path.join(PROJECT, "networks", "co2_to_c1_network.png"))
    a = p.parse_args()
    log = lambda m: print(m, flush=True)  # noqa: E731

    if a.cmd == "init":
        cfg = {k: v for k, v in vars(a).items() if k not in ("cmd", "run_dir", "model") and v is not None}
        if a.model:
            cfg["model"] = {**DEFAULTS["model"], "name": a.model}
        if cfg.get("mp_id") or cfg.get("bulk_file"):
            cfg.setdefault("host", None)
        write_config(a.run_dir, cfg)
        log(f"wrote {a.run_dir}/config.json")
    elif a.cmd == "diagram":
        draw_network(load_network(a.network), a.out)
        log(f"wrote {a.out}")
    elif a.cmd == "status":
        s = status(a.run_dir)
        log("stages: " + "  ".join(f"{k}={'done' if v else '-'}" for k, v in s["stages"].items()))
        log(f"species: {s['species_done']}/{s['species_total']}   NEB configurations: {s['neb_done']}/{s['neb_total']}"
            + (f" (~{s['neb_mean_s']:.0f}s each)" if s["neb_mean_s"] else ""))
    elif a.cmd == "all":
        run_all(a.run_dir, log)
    elif a.cmd == "surface":
        stage_surface(a.run_dir, log=log)
    elif a.cmd == "species":
        stage_species(a.run_dir, log=log)
    elif a.cmd == "neb":
        stage_neb(a.run_dir, log=log, only=a.only)
    elif a.cmd == "kinetics":
        stage_kinetics(a.run_dir, log)
    elif a.cmd == "reslab":      # re-reference the bare slab, then redo the kinetics with the corrected E_ads
        stage_reslab(a.run_dir, log=log)
        stage_kinetics(a.run_dir, log)


if __name__ == "__main__":
    sys.exit(main())
