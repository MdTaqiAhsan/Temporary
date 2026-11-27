"""
pipeline.py
===========
Staged, resumable batch pipeline: many surfaces x many adsorbates -> CSV datasets.

Each stage reads only the previous stage's files and writes its own, so any stage can be
re-run, inspected or swapped out on its own:

  stage          input                                  output (inside the run directory)
  -------------  -------------------------------------  -------------------------------------------------
  1 surfaces     config.json                            01_surfaces/surfaces.csv, slabs/<surface_id>.json
  2 sites        01_surfaces                            02_sites/sites.csv, topviews/<surface_id>.png
  3 relax        02_sites + slabs + adsorbate list      03_relax/results/<job_id>.json,
                                                        03_relax/structures/<job_id>.extxyz,
                                                        03_relax/relaxations.csv
  4 adsorption   03_relax/relaxations.csv               04_adsorption/adsorption_energies.csv,
                                                        best_sites.csv, best_wide.csv
  5 activation   04_adsorption/best_sites.csv           05_activation/activation_energies.csv,
                                                        activation_wide.csv

Stage 3 is the expensive one. Every relaxation is written to its own result file as soon as it
finishes, so a killed job (wall-time, crash, Ctrl+C) resumes where it stopped, and several
processes can split the work with --shard i/n.

Usage
  # make a run directory with a config (or let the app write it)
  python pipeline.py init datasets/tm5 --materials Fe:mp-13 Co:mp-54 Ni:mp-23 Cu:mp-30 Zn:mp-79 \
         --max-index 1 --adsorbates all
  python pipeline.py all datasets/tm5             # stages 1-5, resumes stage 3 if interrupted
  python pipeline.py status datasets/tm5          # progress + ETA
  python pipeline.py relax datasets/tm5 --shard 0/2   # split stage 3 over two processes/GPUs
  python pipeline.py adsorption datasets/tm5      # re-run a single stage
"""

import argparse
import glob
import json
import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd

from adsorption_pipeline import (INTERMEDIATES, REFERENCE_ENERGIES, SITE_TYPES, build_slabs,
                                 calculator_references, check_adsorbate, find_sites, gas_reference,
                                 get_bulk, load_calculator, make_molecule, miller_label, parse_miller,
                                 relax, to_ase)

warnings.filterwarnings("ignore", module="pymatgen")

STAGES = ("surfaces", "sites", "relax", "adsorption", "activation")
DIRS = {"surfaces": "01_surfaces", "sites": "02_sites", "relax": "03_relax",
        "adsorption": "04_adsorption", "activation": "05_activation"}

# Pinned Materials Project ids for the first dataset. Co is pinned to hcp (mp-54): MP's PBE ground
# state is fcc (mp-102), but Co is hcp at the 300 C operating temperature.
TM5 = ["Fe:mp-13", "Co:mp-54", "Ni:mp-23", "Cu:mp-30", "Zn:mp-79"]

DEFAULT_CONFIG = {
    "materials": [],                 # list of {"label", "formula" | "mp_id" | "bulk_file"}
    "facets": {"max_index": 1, "include": [], "exclude": []},
    "terminations": "all",           # "all" or "first"
    "slab": {"thickness": 8.0, "vacuum": 15.0, "min_ab": 8.0, "max_atoms": 250},
    "sites": list(SITE_TYPES),
    "adsorbates": list(INTERMEDIATES),
    "placement": {"height": 1.8, "rotation": 0.0, "tilt": 0.0},
    "relax": {"fmax": 0.05, "steps": 300, "save_traj": False},
    "model": {"backend": "uma", "name": "uma-s-1p1", "device": None},
    "references": "oc20",            # "oc20" (tabulated, for UMA) or "calculator"
    "kinetics": {"T_C": 300.0, "co2_gas": -0.43, "bep": None},
}


# --------------------------------------------------------------------------- config & io
def parse_material(spec):
    """'Cu' -> formula, 'mp-30' -> MP id, 'Co:mp-54' -> labelled MP id, 'x.cif' / 'Lbl:x.cif' -> file."""
    if isinstance(spec, dict):
        return spec
    label, _, rest = spec.partition(":") if ":" in spec and not re.match(r"^[A-Za-z]:\\", spec) else ("", "", spec)
    rest = rest.strip()
    if re.fullmatch(r"mp-\d+", rest):
        return {"label": label or rest, "mp_id": rest}
    if os.path.splitext(rest)[1].lower() in (".cif", ".vasp", ".poscar") or os.path.exists(rest):
        return {"label": label or os.path.splitext(os.path.basename(rest))[0], "bulk_file": os.path.abspath(rest)}
    return {"label": label or rest, "formula": rest}


def make_config(**overrides):
    """Default dataset config with the given overrides applied; cleans up the materials list."""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    for key, val in overrides.items():
        if val is None:
            continue
        if isinstance(cfg.get(key), dict) and isinstance(val, dict):
            cfg[key].update(val)
        else:
            cfg[key] = val
    mats = [parse_material(m) for m in cfg["materials"] if not (isinstance(m, str) and not m.strip())]
    # blank rows (e.g. cleared in the app's table) carry no source - drop them
    cfg["materials"] = [m for m in mats if any(str(m.get(k) or "").strip() for k in ("formula", "mp_id", "bulk_file"))]
    for m in cfg["materials"]:
        if not str(m.get("label") or "").strip():
            m["label"] = m.get("formula") or m.get("mp_id") or os.path.splitext(os.path.basename(m["bulk_file"]))[0]
    return cfg


def write_config(run_dir, cfg):
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)


def load_config(run_dir):
    with open(os.path.join(run_dir, "config.json")) as f:
        return make_config(**json.load(f))


def stage_dir(run_dir, stage):
    d = os.path.join(run_dir, DIRS[stage])
    os.makedirs(d, exist_ok=True)
    return d


def _atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


def _load_slab(path):
    from pymatgen.core.surface import Slab

    with open(path) as f:
        return Slab.from_dict(json.load(f))


def stage_done(run_dir, stage):
    """True if a stage's main output file already exists (used to skip finished stages)."""
    files = {"surfaces": "surfaces.csv", "sites": "sites.csv", "relax": "relaxations.csv",
             "adsorption": "best_sites.csv", "activation": "activation_energies.csv"}
    return os.path.exists(os.path.join(run_dir, DIRS[stage], files[stage]))


# --------------------------------------------------------------------------- stage 1
def facet_list(bulk, facets):
    """Miller indices to build for one bulk: every symmetrically distinct facet up to max_index, plus
    'include', minus 'exclude'."""
    from pymatgen.core.surface import get_symmetrically_distinct_miller_indices

    millers = [tuple(m) for m in get_symmetrically_distinct_miller_indices(bulk, int(facets.get("max_index", 1)))] \
        if int(facets.get("max_index", 0)) > 0 else []
    for f in facets.get("include", []):
        m = parse_miller(f)
        if m not in millers:
            millers.append(m)
    exclude = {parse_miller(f) for f in facets.get("exclude", [])}
    return [m for m in millers if m not in exclude]


def stage_surfaces(run_dir, log=print):
    """config.json -> one row (and one slab file) per material x facet x termination."""
    cfg = load_config(run_dir)
    out = stage_dir(run_dir, "surfaces")
    os.makedirs(os.path.join(out, "slabs"), exist_ok=True)
    sc = cfg["slab"]
    rows = []
    for mat in cfg["materials"]:
        bulk, source = get_bulk(mat.get("formula"), mat.get("mp_id"), mat.get("bulk_file"), log=log)
        sg = bulk.get_space_group_info()[0]
        millers = facet_list(bulk, cfg["facets"])
        log(f"[1 surfaces] {mat['label']} ({source}, {sg}): facets {[miller_label(m) for m in millers]}")
        for hkl in millers:
            try:
                slabs = build_slabs(bulk, hkl, sc["thickness"], sc["vacuum"], sc["min_ab"])
            except Exception as exc:
                log(f"  skip {mat['label']}({miller_label(hkl)}): {exc}")
                continue
            for t, slab in enumerate(slabs):
                if cfg["terminations"] == "first" and t > 0:
                    break
                sid = f"{mat['label']}_{miller_label(hkl)}_t{t}"
                if len(slab) > sc["max_atoms"]:
                    log(f"  skip {sid}: {len(slab)} atoms > max_atoms {sc['max_atoms']}")
                    continue
                path = os.path.join(out, "slabs", f"{sid}.json")
                with open(path, "w") as f:
                    json.dump(slab.as_dict(), f)
                a, b, _, _, _, gamma = slab.lattice.parameters
                rows.append(dict(surface_id=sid, material=mat["label"], source=source, spacegroup=sg,
                                 facet=miller_label(hkl), miller=",".join(map(str, hkl)), termination=t,
                                 n_terminations=len(slabs), n_atoms=len(slab),
                                 composition=slab.composition.reduced_formula,
                                 a=round(a, 3), b=round(b, 3), gamma=round(gamma, 2),
                                 area=round(float(np.linalg.norm(np.cross(*slab.lattice.matrix[:2]))), 3),
                                 slab_file=os.path.relpath(path, run_dir)))
                log(f"  {sid}: {len(slab)} atoms")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "surfaces.csv"), index=False)
    log(f"[1 surfaces] {len(df)} surfaces -> {DIRS['surfaces']}/surfaces.csv")
    return df


# --------------------------------------------------------------------------- stage 2
def stage_sites(run_dir, log=print, topviews=True):
    """surfaces.csv -> every symmetry-distinct ontop / bridge / hollow site on each surface."""
    cfg = load_config(run_dir)
    surfaces = pd.read_csv(os.path.join(run_dir, DIRS["surfaces"], "surfaces.csv"))
    out = stage_dir(run_dir, "sites")
    rows = []
    for s in surfaces.itertuples():
        slab = _load_slab(os.path.join(run_dir, s.slab_file))
        _, sites = find_sites(slab, cfg["sites"], cfg["placement"]["height"], with_coordination=True)
        for label, xyz, n_coord in sites:
            rows.append(dict(surface_id=s.surface_id, material=s.material, facet=s.facet,
                             termination=s.termination, site_id=label, site_type=label.split("_")[0],
                             n_coord=n_coord, x=xyz[0], y=xyz[1], z=xyz[2]))
        if topviews:
            from adsorption_pipeline import _save_site_plot
            os.makedirs(os.path.join(out, "topviews"), exist_ok=True)
            _save_site_plot(slab, os.path.join(out, "topviews", f"{s.surface_id}.png"), log)
        log(f"[2 sites] {s.surface_id}: {len(sites)} sites")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "sites.csv"), index=False)
    n_jobs = len(surfaces) + len(df) * len(cfg["adsorbates"])
    log(f"[2 sites] {len(df)} sites on {len(surfaces)} surfaces -> {n_jobs} relaxations for stage 3")
    return df


# --------------------------------------------------------------------------- stage 3
def build_jobs(run_dir):
    """Clean slab first, then every site x adsorbate - grouped by surface so each slab loads once."""
    cfg = load_config(run_dir)
    surfaces = pd.read_csv(os.path.join(run_dir, DIRS["surfaces"], "surfaces.csv"))
    sites = pd.read_csv(os.path.join(run_dir, DIRS["sites"], "sites.csv"))
    jobs = []
    for s in surfaces.itertuples():
        jobs.append(dict(job_id=f"{s.surface_id}__slab", surface_id=s.surface_id, adsorbate="slab",
                         site_id="", x=None, y=None, z=None))
        for site in sites[sites.surface_id == s.surface_id].itertuples():
            for ads in cfg["adsorbates"]:
                jobs.append(dict(job_id=f"{s.surface_id}__{ads}__{site.site_id}", surface_id=s.surface_id,
                                 adsorbate=ads, site_id=site.site_id, x=site.x, y=site.y, z=site.z))
    return jobs


def _result_path(run_dir, job_id):
    return os.path.join(run_dir, DIRS["relax"], "results", f"{job_id}.json")


def _job_done(run_dir, job_id, retry_errors):
    p = _result_path(run_dir, job_id)
    if not os.path.exists(p):
        return False
    if retry_errors:
        with open(p) as f:
            return json.load(f).get("status") == "ok"
    return True


def stage_relax(run_dir, shard=(0, 1), limit=None, retry_errors=False, calc=None, log=print):
    """sites x adsorbates -> relaxed total energies, one result file per job (resumable)."""
    from ase.io import write
    from pymatgen.analysis.adsorption import AdsorbateSiteFinder

    cfg = load_config(run_dir)
    out = stage_dir(run_dir, "relax")
    for sub in ("results", "structures") + (("traj",) if cfg["relax"]["save_traj"] else ()):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    surfaces = pd.read_csv(os.path.join(run_dir, DIRS["surfaces"], "surfaces.csv")).set_index("surface_id")
    all_jobs = build_jobs(run_dir)
    i, n = shard
    mine = all_jobs[i::n]
    todo = [j for j in mine if not _job_done(run_dir, j["job_id"], retry_errors)]
    log(f"[3 relax] shard {i}/{n}: {len(mine)} jobs, {len(mine) - len(todo)} already done, {len(todo)} to run"
        + (f" (this call: first {limit})" if limit and limit < len(todo) else ""))
    if limit:
        todo = todo[:limit]
    if not todo:
        return collect_relaxations(run_dir)

    m = cfg["model"]
    calc = calc or load_calculator(m["name"], m.get("device"), m["backend"], log)
    if cfg["references"] == "calculator" and not os.path.exists(os.path.join(out, "references.json")):
        _atomic_json(os.path.join(out, "references.json"), calculator_references(calc, cfg["relax"]["fmax"], log))

    pl, rx = cfg["placement"], cfg["relax"]
    cache_id, slab, asf, normal, n_slab = None, None, None, None, None
    t_start, times = time.time(), []
    for k, job in enumerate(todo):
        t0 = time.time()
        res = {**job, "status": "error"}
        try:
            if job["surface_id"] != cache_id:
                cache_id = job["surface_id"]
                slab = _load_slab(os.path.join(run_dir, surfaces.loc[cache_id, "slab_file"]))
                asf = AdsorbateSiteFinder(slab)
                normal, n_slab = np.array(slab.normal), len(slab)
            if job["adsorbate"] == "slab":
                atoms = to_ase(slab, normal, n_slab)
            else:
                mol = make_molecule(job["adsorbate"], pl["rotation"], pl["tilt"])
                struct = asf.add_adsorbate(mol, np.array([job["x"], job["y"], job["z"]]),
                                           translate=False, reorient=True)
                atoms = to_ase(struct, normal, n_slab)
            initial = atoms.copy()
            traj = os.path.join(out, "traj", f"{job['job_id']}.traj") if rx["save_traj"] else None
            energy, conv, nsteps = relax(atoms, calc, rx["fmax"], rx["steps"], traj)
            flags = [] if job["adsorbate"] == "slab" else check_adsorbate(initial, atoms, normal, n_slab)
            struct_path = os.path.join(out, "structures", f"{job['job_id']}.extxyz")
            write(struct_path, atoms)
            res.update(status="ok", E_total=energy, converged=conv, steps=nsteps, flags=flags,
                       n_atoms=len(atoms), structure=os.path.relpath(struct_path, run_dir))
        except Exception as exc:  # one bad job must not kill an overnight run
            res.update(error=f"{type(exc).__name__}: {exc}")
        res["seconds"] = round(time.time() - t0, 2)
        _atomic_json(_result_path(run_dir, job["job_id"]), res)
        times.append(res["seconds"])
        eta = np.mean(times[-50:]) * (len(todo) - k - 1)
        msg = (f"E = {res['E_total']:.3f} eV, {res['steps']} steps{'' if res['converged'] else ' NOT CONVERGED'}"
               f"{' ' + ','.join(res['flags']) if res['flags'] else ''}") if res["status"] == "ok" \
            else f"ERROR {res['error']}"
        log(f"[3 relax] {k + 1}/{len(todo)} {job['job_id']}: {msg} ({res['seconds']:.0f}s, ETA {eta / 60:.0f} min)")
        _atomic_json(os.path.join(out, f"progress_shard{i}.json"),
                     dict(done=k + 1, total=len(todo), current=job["job_id"], eta_s=eta,
                          elapsed_s=time.time() - t_start, updated=time.time()))
    return collect_relaxations(run_dir)


def collect_relaxations(run_dir, log=print):
    """All per-job result files -> 03_relax/relaxations.csv."""
    files = glob.glob(os.path.join(run_dir, DIRS["relax"], "results", "*.json"))
    rows = []
    for p in files:
        with open(p) as f:
            r = json.load(f)
        r["flags"] = ",".join(r.get("flags") or [])
        rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["surface_id", "adsorbate", "site_id"])
    df.to_csv(os.path.join(stage_dir(run_dir, "relax"), "relaxations.csv"), index=False)
    log(f"[3 relax] collected {len(df)} results -> {DIRS['relax']}/relaxations.csv")
    return df


# --------------------------------------------------------------------------- stage 4
def stage_adsorption(run_dir, log=print):
    """Total energies -> E_ads = E(slab+ads) - E(slab) - sum n_i E_ref(i); best valid site per surface x adsorbate."""
    cfg = load_config(run_dir)
    rel = pd.read_csv(os.path.join(run_dir, DIRS["relax"], "relaxations.csv"), keep_default_na=False,
                      na_values=[""])
    surfaces = pd.read_csv(os.path.join(run_dir, DIRS["surfaces"], "surfaces.csv"))
    out = stage_dir(run_dir, "adsorption")
    refs = REFERENCE_ENERGIES
    ref_file = os.path.join(run_dir, DIRS["relax"], "references.json")
    if cfg["references"] == "calculator":
        with open(ref_file) as f:
            refs = json.load(f)

    ok = rel[rel.status == "ok"]
    e_slab = ok[ok.adsorbate == "slab"].set_index("surface_id")["E_total"]
    ads = ok[ok.adsorbate != "slab"].copy()
    ads["E_slab"] = ads.surface_id.map(e_slab)
    ads["E_ref"] = ads.adsorbate.map(lambda a: gas_reference(a, refs))
    ads["E_ads"] = ads.E_total - ads.E_slab - ads.E_ref
    ads["flags"] = ads["flags"].fillna("")
    conv = ads.converged.astype(str).str.lower() == "true"
    ads["valid"] = conv & (ads["flags"] == "") & ads.E_ads.notna()
    ads["site_type"] = ads.site_id.str.split("_").str[0]
    ads = ads.merge(surfaces[["surface_id", "material", "facet", "termination", "spacegroup"]], on="surface_id")
    cols = ["surface_id", "material", "facet", "termination", "spacegroup", "adsorbate", "site_id", "site_type",
            "E_ads", "E_total", "E_slab", "E_ref", "converged", "steps", "flags", "valid", "structure"]
    ads = ads[cols].sort_values(["material", "facet", "termination", "adsorbate", "E_ads"])
    ads.to_csv(os.path.join(out, "adsorption_energies.csv"), index=False)

    valid = ads[ads.valid]
    best = valid.loc[valid.groupby(["surface_id", "adsorbate"]).E_ads.idxmin()] if len(valid) else valid
    best.to_csv(os.path.join(out, "best_sites.csv"), index=False)
    wide = best.pivot_table(index=["surface_id", "material", "facet", "termination"], columns="adsorbate",
                            values="E_ads") if len(best) else pd.DataFrame()
    wide.to_csv(os.path.join(out, "best_wide.csv"))
    missing_slab = sorted(set(ads.surface_id) - set(e_slab.index))
    log(f"[4 adsorption] {len(ads)} E_ads ({int(ads.valid.sum())} valid), best sites for {len(best)} "
        f"surface x adsorbate pairs -> {DIRS['adsorption']}/"
        + (f"  (no clean-slab energy yet for {missing_slab})" if missing_slab else ""))
    return ads, best


# --------------------------------------------------------------------------- stage 5
def stage_activation(run_dir, log=print):
    """Best E_ads per surface -> BEP activation energies for the C1 network (kinetics.py)."""
    import kinetics

    cfg = load_config(run_dir)
    best = pd.read_csv(os.path.join(run_dir, DIRS["adsorption"], "best_sites.csv"))
    surfaces = pd.read_csv(os.path.join(run_dir, DIRS["surfaces"], "surfaces.csv")).set_index("surface_id")
    out = stage_dir(run_dir, "activation")
    kin = cfg["kinetics"]
    bep = kin.get("bep") or kinetics.default_bep()
    T = kin["T_C"] + 273.15
    rows = []
    for sid in surfaces.index:
        grp = best[best.surface_id == sid]
        e_ads = dict(zip(grp.adsorbate, grp.E_ads))
        s = surfaces.loc[sid]
        for r in kinetics.activation_table(e_ads, bep, kin["co2_gas"], T):
            rows.append(dict(surface_id=sid, material=s.material, facet=s.facet, termination=s.termination,
                             T_K=T, **r))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "activation_energies.csv"), index=False)
    wide = df.pivot_table(index=["surface_id", "material", "facet", "termination"], columns="step",
                          values="Ea") if df.Ea.notna().any() else pd.DataFrame()
    if {"R5", "R6"} <= set(wide.columns):
        wide["Ea_R5_minus_R6"] = wide.R5 - wide.R6   # > 0: CO hydrogenates before it desorbs (leans CH4)
    wide.to_csv(os.path.join(out, "activation_wide.csv"))
    log(f"[5 activation] {df.Ea.notna().sum()} activation energies over {len(surfaces)} surfaces "
        f"-> {DIRS['activation']}/")
    build_dataset(run_dir, log)
    return df


# --------------------------------------------------------------------------- combined table
def build_dataset(run_dir, log=print):
    """Everything in one table: dataset.csv in the run directory, one row per site x adsorbate.

    Surface and site descriptors are joined in, `is_best` marks the lowest valid site per
    surface x adsorbate, and the surface's activation energies are added as Ea_R1..Ea_R7 columns.
    Ea values are per surface, so they repeat on every row of that surface - filter on is_best (or
    group by surface_id) before averaging them."""
    ads = pd.read_csv(os.path.join(run_dir, DIRS["adsorption"], "adsorption_energies.csv"))
    surfaces = pd.read_csv(os.path.join(run_dir, DIRS["surfaces"], "surfaces.csv"))
    sites = pd.read_csv(os.path.join(run_dir, DIRS["sites"], "sites.csv"))
    best = pd.read_csv(os.path.join(run_dir, DIRS["adsorption"], "best_sites.csv"))
    act_path = os.path.join(run_dir, DIRS["activation"], "activation_energies.csv")

    df = ads.merge(surfaces[["surface_id", "source", "composition", "n_atoms", "area", "n_terminations"]],
                   on="surface_id", how="left")
    df = df.merge(sites[["surface_id", "site_id", "n_coord", "x", "y", "z"]], on=["surface_id", "site_id"],
                  how="left")
    best_keys = set(zip(best.surface_id, best.adsorbate, best.site_id))
    df["is_best"] = [k in best_keys for k in zip(df.surface_id, df.adsorbate, df.site_id)]

    import kinetics

    # Always the same Ea columns (blank where a step's intermediates are missing), so datasets line up.
    steps = list(kinetics.STEPS)
    ea = pd.DataFrame(index=pd.Index(surfaces.surface_id, name="surface_id"), columns=steps, dtype=float)
    if os.path.exists(act_path):
        act = pd.read_csv(act_path)
        ea.update(act.pivot_table(index="surface_id", columns="step", values="Ea"))
    ea["R5_minus_R6"] = ea.R5 - ea.R6   # > 0: CO hydrogenates before it desorbs (leans CH4)
    ea.columns = [f"Ea_{c}" for c in ea.columns]
    df = df.merge(ea.reset_index(), on="surface_id", how="left")

    front = ["material", "source", "spacegroup", "facet", "termination", "surface_id", "composition", "n_atoms",
             "area", "adsorbate", "site_id", "site_type", "n_coord", "E_ads", "valid", "is_best", "flags",
             "converged", "steps"]
    front = [c for c in front if c in df.columns]
    df = df[front + [c for c in df.columns if c not in front]]
    df = df.sort_values(["material", "facet", "termination", "adsorbate", "E_ads"])
    path = os.path.join(run_dir, "dataset.csv")
    df.to_csv(path, index=False)
    log(f"[dataset] {len(df)} rows x {df.shape[1]} columns -> dataset.csv")
    return df


# --------------------------------------------------------------------------- status & orchestration
def status(run_dir):
    """Progress summary for the app and CLI: stages done, relaxations ok/failed/total, mean time and ETA."""
    st = {s: stage_done(run_dir, s) for s in STAGES}
    info = dict(stages=st, total=0, ok=0, errors=0, mean_s=None, eta_s=None, running=[])
    if st["sites"]:
        jobs = build_jobs(run_dir)
        info["total"] = len(jobs)
        res_dir = os.path.join(run_dir, DIRS["relax"], "results")
        secs = []
        for j in jobs:
            p = os.path.join(res_dir, f"{j['job_id']}.json")
            if os.path.exists(p):
                with open(p) as f:
                    r = json.load(f)
                info["ok" if r.get("status") == "ok" else "errors"] += 1
                secs.append(r.get("seconds", 0))
        if secs:
            info["mean_s"] = float(np.mean(secs))
            info["eta_s"] = info["mean_s"] * (info["total"] - info["ok"] - info["errors"])
        for p in glob.glob(os.path.join(run_dir, DIRS["relax"], "progress_shard*.json")):
            with open(p) as f:
                prog = json.load(f)
            if time.time() - prog.get("updated", 0) < 600 and prog["done"] < prog["total"]:
                info["running"].append(prog)
    return info


def run_all(run_dir, force=False, shard=(0, 1), log=print):
    """Run stages 1-5 in order; stage 3 (relaxations) resumes where it stopped."""
    if force or not stage_done(run_dir, "surfaces"):
        stage_surfaces(run_dir, log)
    if force or not stage_done(run_dir, "sites"):
        stage_sites(run_dir, log)
    stage_relax(run_dir, shard=shard, log=log)
    stage_adsorption(run_dir, log)
    stage_activation(run_dir, log)


def _shard(s):
    i, n = (int(x) for x in s.split("/"))
    if not 0 <= i < n:
        raise argparse.ArgumentTypeError("shard must be i/n with 0 <= i < n")
    return i, n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("init", help="write <run_dir>/config.json")
    pi.add_argument("run_dir")
    pi.add_argument("--materials", nargs="+", default=TM5,
                    help="Cu | mp-30 | Co:mp-54 | Label:file.cif (default: Fe Co Ni Cu Zn pinned MP ids)")
    pi.add_argument("--max-index", type=int, default=1, help="all symmetry-distinct facets up to this Miller index")
    pi.add_argument("--include", nargs="*", default=[], help="extra facets, e.g. 211 0,0,1")
    pi.add_argument("--exclude", nargs="*", default=[])
    pi.add_argument("--terminations", choices=["all", "first"], default="all")
    pi.add_argument("--adsorbates", default="all", help=f"comma list of {list(INTERMEDIATES)} or 'all'")
    pi.add_argument("--sites", default="all", help="comma list of ontop,bridge,hollow or 'all'")
    pi.add_argument("--model", default="uma-s-1p1")
    pi.add_argument("--backend", default="uma", choices=["uma", "emt"])
    pi.add_argument("--device", default=None)
    pi.add_argument("--fmax", type=float, default=0.05)
    pi.add_argument("--steps", type=int, default=300)
    pi.add_argument("--max-atoms", type=int, default=250)
    pi.add_argument("--min-ab", type=float, default=8.0)
    pi.add_argument("--from-config", help="copy settings from an existing config.json")

    for name in STAGES + ("all", "status"):
        sp = sub.add_parser(name)
        sp.add_argument("run_dir")
        if name in ("relax", "all"):
            sp.add_argument("--shard", type=_shard, default=(0, 1), help="i/n: run every n-th job starting at i")
        if name == "relax":
            sp.add_argument("--limit", type=int, default=None, help="run at most N jobs (quick tests)")
            sp.add_argument("--retry-errors", action="store_true")
        if name == "all":
            sp.add_argument("--force", action="store_true", help="redo stages 1-2 even if their output exists")

    a = p.parse_args()
    log = lambda m: print(m, flush=True)  # noqa: E731

    if a.cmd == "init":
        if a.from_config:
            with open(a.from_config) as f:
                cfg = make_config(**json.load(f))
        else:
            ads = list(INTERMEDIATES) if a.adsorbates == "all" else [x.strip() for x in a.adsorbates.split(",")]
            sites = list(SITE_TYPES) if a.sites == "all" else [x.strip() for x in a.sites.split(",")]
            cfg = make_config(
                materials=a.materials, terminations=a.terminations, adsorbates=ads, sites=sites,
                facets={"max_index": a.max_index, "include": a.include, "exclude": a.exclude},
                slab={"max_atoms": a.max_atoms, "min_ab": a.min_ab},
                relax={"fmax": a.fmax, "steps": a.steps},
                model={"backend": a.backend, "name": a.model, "device": a.device},
                references="oc20" if a.backend == "uma" else "calculator")
        write_config(a.run_dir, cfg)
        log(f"wrote {os.path.join(a.run_dir, 'config.json')}")
    elif a.cmd == "status":
        s = status(a.run_dir)
        log("stages: " + "  ".join(f"{k}={'done' if v else '-'}" for k, v in s["stages"].items()))
        if s["total"]:
            left = s["total"] - s["ok"] - s["errors"]
            log(f"relaxations: {s['ok']} ok, {s['errors']} errors, {left} left of {s['total']}"
                + (f"  (~{s['mean_s']:.0f}s each, ~{s['eta_s'] / 3600:.1f} h left on one process)" if s["mean_s"] else ""))
    elif a.cmd == "all":
        run_all(a.run_dir, a.force, a.shard, log)
    elif a.cmd == "relax":
        stage_relax(a.run_dir, a.shard, a.limit, a.retry_errors, log=log)
    else:
        {"surfaces": stage_surfaces, "sites": stage_sites, "adsorption": stage_adsorption,
         "activation": stage_activation}[a.cmd](a.run_dir, log=log)


if __name__ == "__main__":
    sys.exit(main())
