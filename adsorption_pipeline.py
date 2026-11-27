"""
adsorption_pipeline.py
======================
Stage 1 + Stage 2 of the CO2RR catalyst-screening project.

    metal (or MP id / bulk file) + facet + site + intermediate  -->  adsorption energy

Steps
  1. Bulk structure from the Materials Project (mp-api) or a local CIF/POSCAR.
  2. Cleave a slab with pymatgen (SlabGenerator), expand it in-plane.
  3. Enumerate ontop / bridge / hollow sites (pymatgen AdsorbateSiteFinder).
  4. Place the C1 intermediate (*H, *OH, *CO, *CHO, *COOH, *CO2) on each site.
  5. Relax clean slab + each slab/adsorbate system with UMA (fairchem, task "oc20").
  6. E_ads = E(slab+ads) - E(slab) - sum_i n_i * E_ref(i)       (OC20 gas references)

Install
  pip install fairchem-core pymatgen mp-api ase matplotlib
  huggingface-cli login          # UMA weights are gated: request access on HF first
  export MP_API_KEY=your_key     # from materialsproject.org -> dashboard

Examples
  python adsorption_pipeline.py --metal Cu --facet 111 --site all --intermediate CO
  python adsorption_pipeline.py --metal Cu --facet 211 --site hollow --intermediate all
  python adsorption_pipeline.py --mp-id mp-30 --facet 100 --site bridge --intermediate COOH
  python adsorption_pipeline.py --bulk-file Cu.cif --facet 111 --intermediate H --dry-run
"""

import argparse
import json
import os
import re

import numpy as np
from ase import Atoms #Adsorbates
from ase.constraints import FixAtoms #Surface
from ase.data import covalent_radii, atomic_numbers
from ase.io import write #saves atomic structure to a file
from ase.optimize import LBFGS
from pymatgen.analysis.adsorption import AdsorbateSiteFinder #finds the sites on surface slabs
from pymatgen.core import Molecule, Structure 
from pymatgen.core.surface import SlabGenerator # takes a bulk crystal and cuts a surface slab with a certain Miller index, plus vacuum and thickness.
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

# --------------------------------------------------------------------------
# Intermediates. Binding atom sits at the origin, the rest points along +z
# (away from the surface). pymatgen re-orients +z onto the surface normal.
# Geometries are only starting guesses; UMA relaxes them.
# --------------------------------------------------------------------------
INTERMEDIATES = {
    "H":    (["H"],                [[0, 0, 0]]),
    "OH":   (["O", "H"],           [[0, 0, 0], [0, 0, 0.97]]),
    "CO":   (["C", "O"],           [[0, 0, 0], [0, 0, 1.15]]),
    "CHO":  (["C", "O", "H"],      [[0, 0, 0], [1.00, 0, 0.75], [-0.95, 0, 0.55]]),
    "COOH": (["C", "O", "O", "H"], [[0, 0, 0], [1.07, 0, 0.70], [-1.07, 0, 0.75], [-1.07, 0, 1.72]]),
    "CO2":  (["C", "O", "O"],      [[0, 0, 0], [1.10, 0, 0.65], [-1.10, 0, 0.65]]),
}

# OC20 per-atom gas-phase reference energies (eV, RPBE), built from H2, H2O, CO, N2:
#   H = 1/2 H2,  O = H2O - H2,  C = CO - (H2O - H2),  N = 1/2 N2
# These are the references the OC20 adsorption energies are defined against.
# >>> Cross-check these against the fairchem UMA catalysis tutorial before reporting numbers.
REFERENCE_ENERGIES = {"H": -3.477, "O": -7.204, "C": -7.282, "N": -8.083}

SITE_TYPES = ("ontop", "bridge", "hollow")


# --------------------------------------------------------------------------
# Stage 1: bulk -> slab -> sites
# --------------------------------------------------------------------------
#Converts a string of the facet into a tuple, 111 to (1,1,1)
def parse_miller(facet):
    """'111' -> (1,1,1);  '1,-1,0' or '1 -1 0' -> (1,-1,0)."""
    facet = str(facet).strip()
    if re.fullmatch(r"\d{3}", facet):
        return tuple(int(c) for c in facet)
    parts = re.split(r"[,\s]+", facet.strip("()"))
    if len(parts) != 3:
        raise ValueError(f"Can't parse facet '{facet}'. Use e.g. 111 or 1,-1,0")
    return tuple(int(p) for p in parts)

#Used to make fetch bulk crystals only elemental surfaces when MP isnt available
def ase_bulk(metal):
    """Offline fallback for pure elements: ASE's tabulated reference crystal structure."""
    from ase.build import bulk
    from pymatgen.io.ase import AseAtomsAdaptor

    if metal not in atomic_numbers:
        raise ValueError(f"'{metal}' is not an element - alloys need Materials Project or a CIF file")
    try:
        atoms = bulk(metal, cubic=True)
    except Exception:  # hcp etc. have no cubic cell
        atoms = bulk(metal)
    return AseAtomsAdaptor.get_structure(atoms)

#Retrieves mp_api key
def mp_api_key():
    """MP_API_KEY from the environment, or (Windows) the persistent user variable that `setx` writes -
    so terminals opened before `setx` still find it."""
    key = os.environ.get("MP_API_KEY")
    if not key and os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                key = winreg.QueryValueEx(k, "MP_API_KEY")[0]
            os.environ["MP_API_KEY"] = key
        except OSError:
            pass
    return key

#metal/mp_id/bulk file -> Bulk Crystal,source (MP or ASE)
def get_bulk(metal=None, mp_id=None, bulk_file=None, api_key=None, log=print):
    """Return (conventional bulk Structure, source label).

    Without mp-api / MP_API_KEY, pure elements fall back to ASE's reference lattices."""
    api_key = api_key or mp_api_key()
    if bulk_file:
        structure, source = Structure.from_file(bulk_file), os.path.basename(bulk_file)
    elif metal and not mp_id and (not api_key or not _has_mp_api()):
        log(f"[Bulk] no Materials Project access - using ASE reference lattice for {metal}")
        structure, source = ase_bulk(metal), f"ASE-{metal}"
    else:
        from mp_api.client import MPRester

        with MPRester(api_key) as mpr:
            if mp_id:
                structure, source = mpr.get_structure_by_material_id(mp_id), mp_id
            else:
                if not metal or not str(metal).strip():
                    raise ValueError("empty formula - give an element, formula or MP id")
                docs = mpr.materials.summary.search(
                    formula=metal,
                    fields=["material_id", "formula_pretty", "energy_above_hull", "structure"],
                )
                if not docs:
                    raise ValueError(f"No Materials Project entry for formula '{metal}'")
                # most stable polymorph; some entries have no hull energy -> rank them last
                doc = min(docs, key=lambda d: np.inf if d.energy_above_hull is None else d.energy_above_hull)
                structure, source = doc.structure, str(doc.material_id)
                ehull = "n/a" if doc.energy_above_hull is None else f"{doc.energy_above_hull:.3f}"
                log(f"[MP] {metal}: using {source} (E_hull = {ehull} eV/atom)")
    structure = SpacegroupAnalyzer(structure).get_conventional_standard_structure()
    return structure, source

#Helper function that checks if we have api access
def _has_mp_api():
    try:
        import mp_api.client  # noqa: F401
        return True
    except ImportError:
        return False


def build_slabs(bulk, miller, thickness=8.0, vacuum=15.0, min_ab=8.0):
    """Every termination of a facet, each repeated in-plane until a and b are >= min_ab (Angstrom)."""
    gen = SlabGenerator(
        bulk, miller,
        min_slab_size=thickness, min_vacuum_size=vacuum,
        center_slab=True, lll_reduce=True, max_normal_search=max(abs(i) for i in miller),
    )
    slabs = gen.get_slabs(symmetrize=False)
    if not slabs:
        raise RuntimeError(f"pymatgen produced no slab for {miller}")
    out = []
    for s in slabs:
        s = s.copy()
        a, b = s.lattice.abc[:2]
        s.make_supercell([max(1, int(np.ceil(min_ab / a))), max(1, int(np.ceil(min_ab / b))), 1])
        out.append(s)
    return out


def build_slab(bulk, miller, thickness=8.0, vacuum=15.0, termination=0, min_ab=8.0):
    """One termination of a facet. Returns (slab, number of terminations)."""
    slabs = build_slabs(bulk, miller, thickness, vacuum, min_ab)
    if termination >= len(slabs):
        raise ValueError(f"Termination {termination} requested, only {len(slabs)} available")
    return slabs[termination], len(slabs)


def miller_label(miller):
    """(1,-1,0) -> '1-10' (used in surface ids and file names)."""
    return "".join(str(i) for i in miller)


def classify_site(slab, xyz, tol=0.3):
    """Site type from how many slab atoms are (equally) nearest the site point.

    pymatgen's labels come from a Delaunay triangulation and call the 4-fold hollow of fcc(100)/(110)
    a 'bridge' (it is the midpoint of a square's diagonal), so the type is re-derived geometrically:
    1 nearest atom -> ontop, 2 -> bridge, >= 3 -> hollow. Returns (type, coordination)."""
    nbrs = slab.get_sites_in_sphere(np.asarray(xyz), 4.0)
    d = np.sort([n.nn_distance for n in nbrs])
    n = int(np.sum(d < d[0] + tol)) if len(d) else 0
    return ("ontop" if n <= 1 else "bridge" if n == 2 else "hollow"), n


def find_sites(slab, site_type="all", height=1.8, with_coordination=False):
    """Return list of (site_label, cartesian coords) for the top surface
    (plus the site coordination number if with_coordination)."""
    asf = AdsorbateSiteFinder(slab)
    found = asf.find_adsorption_sites(distance=height, symm_reduce=0.01)
    if site_type == "all":
        wanted = SITE_TYPES
    else:
        wanted = (site_type,) if isinstance(site_type, str) else tuple(site_type)
    sites, counts = [], {}
    for xyz in found.get("all", []):
        st, n = classify_site(slab, xyz)
        if st not in wanted:
            continue
        label = f"{st}_{counts.get(st, 0)}"
        counts[st] = counts.get(st, 0) + 1
        sites.append((label, np.array(xyz), n) if with_coordination else (label, np.array(xyz)))
    order = {t: i for i, t in enumerate(SITE_TYPES)}
    sites.sort(key=lambda s: (order[s[0].split("_")[0]], int(s[0].split("_")[1])))
    return asf, sites


def make_molecule(name, rotation=0.0, tilt=0.0):
    """Adsorbate with its binding atom at the origin.

    rotation: in-plane rotation about the surface normal (deg)
    tilt:     tilt of the molecular axis away from the normal, about the binding atom (deg)"""
    species, coords = INTERMEDIATES[name]
    xyz = np.array(coords, dtype=float)
    t, r = np.radians(tilt), np.radians(rotation)
    tilt_y = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    rot_z = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Molecule(species, xyz @ tilt_y.T @ rot_z.T)


def heights_along_normal(atoms, normal):
    """Height of every atom measured along the surface normal."""
    return atoms.get_positions() @ normal


def to_ase(structure, normal, n_slab):
    """pymatgen Structure/Slab -> ASE Atoms with OC20-style tags and bottom-half fixed."""
    atoms = Atoms(
        symbols=[s.specie.symbol for s in structure],
        positions=structure.cart_coords,
        cell=structure.lattice.matrix,
        pbc=True,
    )
    h = heights_along_normal(atoms, normal)
    h_slab = h[:n_slab]
    mid = 0.5 * (h_slab.min() + h_slab.max())
    top = h_slab.max()
    tags = np.zeros(len(atoms), dtype=int)
    tags[:n_slab][h_slab > top - 1.0] = 1          # surface layer
    tags[n_slab:] = 2                              # adsorbate
    atoms.set_tags(tags)
    atoms.set_constraint(FixAtoms(indices=[i for i in range(n_slab) if h[i] < mid]))
    return atoms


# --------------------------------------------------------------------------
# Stage 2: UMA relaxation + adsorption energy
# --------------------------------------------------------------------------
def load_calculator(model="uma-s-1p1", device=None, backend="uma", log=print):
    """Return the ASE calculator for the UMA model on GPU if available. On Windows (no Triton) it
    switches off compilation and uses fairchem's general backend: same energies, slower."""
    if backend == "emt":  # pipeline debugging only - energies are NOT physical
        from ase.calculators.emt import EMT
        log("[WARN] Using EMT test calculator - numbers are meaningless, for debugging only.")
        return EMT()
    import importlib.util

    import torch
    from fairchem.core import FAIRChemCalculator, pretrained_mlip
    from fairchem.core.units.mlip_unit.api.inference import inference_settings_default

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    settings = inference_settings_default()
    # torch.compile and UMA's fused GPU kernels need Triton, which doesn't ship with Windows Python.
    # Without it, run the same model on fairchem's general (train/eval) path - same energies, slower.
    if os.name == "nt" or importlib.util.find_spec("triton") is None:
        from fairchem.core.models.uma.nn.execution_backends import ExecutionMode

        settings.compile = False
        settings.merge_mole = False
        settings.execution_mode = ExecutionMode.GENERAL
    log(f"[UMA] loading {model} on {device} (task = oc20, compile = {settings.compile}, "
        f"backend = {getattr(settings.execution_mode, 'value', 'auto')})")
    predictor = pretrained_mlip.get_predict_unit(model, inference_settings=settings, device=device)
    return FAIRChemCalculator(predictor, task_name="oc20")


def relax(atoms, calc, fmax=0.05, steps=300, traj=None):
    """Relax the structure with LBFGS until all forces < fmax (eV/A) or `steps` is reached.
    Returns (energy in eV, converged?, number of steps)."""
    atoms.calc = calc
    opt = LBFGS(atoms, trajectory=traj, logfile=None)
    converged = opt.run(fmax=fmax, steps=steps)
    return float(atoms.get_potential_energy()), bool(converged), opt.nsteps


def check_adsorbate(initial, final, normal, n_slab):
    """Flag desorption, dissociation, or adsorbate sinking into the slab."""
    flags = []
    ads = list(range(n_slab, len(final)))
    h = heights_along_normal(final, normal)
    top = h[:n_slab].max()
    if h[ads].min() - top > 3.0:
        flags.append("desorbed")
    if h[ads].min() < top - 0.5:
        flags.append("sank_into_surface")

    def bonds(atoms):
        out = set()
        for ii, i in enumerate(ads):
            for j in ads[ii + 1:]:
                d = atoms.get_distance(i, j, mic=True)
                rc = covalent_radii[atoms.numbers[i]] + covalent_radii[atoms.numbers[j]]
                if d < 1.25 * rc:
                    out.add((i, j))
        return out

    if bonds(initial) != bonds(final):
        flags.append("bonds_changed")
    return flags


def gas_reference(name, refs=None):
    """Sum of the per-atom reference energies for an intermediate (the 'Sum refs' in
    E_ads = E(slab+ads) - E(slab) - Sum refs)."""
    species, _ = INTERMEDIATES[name]
    refs = refs or REFERENCE_ENERGIES
    return sum(refs[s] for s in species)


def calculator_references(calc, fmax=0.05, log=print):
    """Per-atom references from H2, H2O, CO relaxed in a box with *this* calculator
    (same recipe as OC20: H = H2/2, O = H2O - H2, C = CO - O). Use for non-UMA backends;
    for UMA keep the tabulated OC20 values (gas molecules are outside oc20's training data)."""
    from ase.build import molecule

    e = {}
    for m in ("H2", "H2O", "CO"):
        a = molecule(m)
        a.center(vacuum=7.0)
        a.pbc = True
        e[m] = relax(a, calc, fmax, 200)[0]
    refs = {"H": e["H2"] / 2, "O": e["H2O"] - e["H2"]}
    refs["C"] = e["CO"] - refs["O"]
    refs["N"] = REFERENCE_ENERGIES["N"]
    log("[Ref] calculator references: " + ", ".join(f"{k}={v:.3f}" for k, v in refs.items()))
    return refs


def compute_adsorption_energy(
    metal=None, mp_id=None, bulk_file=None, facet="111", site="all", intermediates=("CO",),
    model="uma-s-1p1", device=None, backend="uma", thickness=8.0, vacuum=15.0,
    termination=0, min_ab=8.0, height=1.8, fmax=0.05, steps=300, max_sites=None,
    outdir="results", dry_run=False, api_key=None, calc=None,
    rotation=0.0, tilt=0.0, references="oc20", log=print,
):
    """references: 'oc20' (tabulated, use with UMA) or 'calculator' (computed with calc).
    log: callable receiving progress lines (print by default, a UI hook in app.py)."""
    miller = parse_miller(facet)
    bulk, source = get_bulk(metal, mp_id, bulk_file, api_key, log)
    label = metal or source.replace(".cif", "")
    slab, n_term = build_slab(bulk, miller, thickness, vacuum, termination, min_ab)
    normal = np.array(slab.normal)
    n_slab = len(slab)
    asf, sites = find_sites(slab, site, height)
    if max_sites:
        sites = sites[:max_sites]

    hkl = "".join(str(i) for i in miller)
    run_dir = os.path.join(outdir, f"{label}_{hkl}_t{termination}")
    os.makedirs(run_dir, exist_ok=True)
    log(f"[Slab] {label}({hkl}) from {source}: {n_slab} atoms, termination "
          f"{termination}/{n_term - 1}, {len(sites)} '{site}' site(s)")
    _save_site_plot(slab, os.path.join(run_dir, "sites_topview.png"), log)

    clean = to_ase(slab, normal, n_slab)
    write(os.path.join(run_dir, "slab_initial.cif"), clean)

    if calc is None and not dry_run:  # pass calc in when looping over many surfaces
        calc = load_calculator(model, device, backend, log)
    meta = dict(material=label, source=source, facet=hkl, termination=termination,
                n_terminations=n_term, n_slab_atoms=n_slab, model=model, backend=backend,
                rotation=rotation, tilt=tilt, references=references)
    structures = {"slab": clean}
    refs = REFERENCE_ENERGIES
    if not dry_run and references == "calculator":
        refs = calculator_references(calc, fmax, log)
    meta["reference_energies"] = refs

    e_slab = None
    if not dry_run:
        e_slab, conv, n = relax(clean, calc, fmax, steps, os.path.join(run_dir, "slab.traj"))
        write(os.path.join(run_dir, "slab_relaxed.cif"), clean)
        log(f"[Slab] E_slab = {e_slab:.4f} eV  (converged={conv}, {n} steps)")
        meta["E_slab"] = e_slab

    results = []
    for name in intermediates:
        mol = make_molecule(name, rotation, tilt)
        for site_label, xyz in sites:
            struct = asf.add_adsorbate(mol, xyz, translate=False, reorient=True)
            atoms = to_ase(struct, normal, n_slab)
            tag = f"{name}_{site_label}"
            write(os.path.join(run_dir, f"{tag}_initial.cif"), atoms)
            row = dict(intermediate=name, site=site_label)
            if not dry_run:
                initial = atoms.copy()
                e_sys, conv, n = relax(atoms, calc, fmax, steps, os.path.join(run_dir, f"{tag}.traj"))
                write(os.path.join(run_dir, f"{tag}_relaxed.cif"), atoms)
                e_ads = e_sys - e_slab - gas_reference(name, refs)
                flags = check_adsorbate(initial, atoms, normal, n_slab)
                row.update(E_system=e_sys, E_ads=e_ads, converged=conv, steps=n, flags=flags)
                log(f"  *{name:5s} @ {site_label:10s}  E_ads = {e_ads:+.3f} eV  "
                      f"{'' if conv else '(NOT converged) '}{' '.join(flags)}")
            results.append(row)
            structures[tag] = atoms

    summary = _summarize(results) if not dry_run else {}
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump(dict(meta=meta, results=results, best=summary), f, indent=2)
    if summary:
        log("\nLowest valid E_ads per intermediate:")
        for name, r in summary.items():
            log(f"  *{name:5s}  {r['E_ads']:+.3f} eV  at {r['site']}")
    log(f"\nSaved structures, trajectories and results.json in {run_dir}/")
    return dict(meta=meta, results=results, best=summary, structures=structures, run_dir=run_dir)


def _summarize(results):
    """Lowest-energy site per intermediate, ignoring flagged/unconverged relaxations."""
    best = {}
    for r in results:
        if r.get("flags") or not r.get("converged"):
            continue
        name = r["intermediate"]
        if name not in best or r["E_ads"] < best[name]["E_ads"]:
            best[name] = r
    return best


def _save_site_plot(slab, path, log=print):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from pymatgen.analysis.adsorption import plot_slab

        fig, ax = plt.subplots(figsize=(6, 6))
        plot_slab(slab, ax, adsorption_sites=True)
        ax.set_title("Top view (x = adsorption sites)")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:  # plotting is a nice-to-have, never block the run
        log(f"[WARN] site plot skipped: {exc}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Surface + facet + site + intermediate -> E_ads (UMA)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--metal", help="Formula to look up on Materials Project, e.g. Cu, Pt, CuPd")
    src.add_argument("--mp-id", help="Materials Project id, e.g. mp-30")
    src.add_argument("--bulk-file", help="Local CIF/POSCAR of the bulk")
    p.add_argument("--facet", default="111", help="Miller index: 111, 100, 211, or 1,-1,0")
    p.add_argument("--site", default="all", choices=["all", *SITE_TYPES])
    p.add_argument("--intermediate", default="CO",
                   help=f"One of {list(INTERMEDIATES)}, comma list, or 'all'")
    p.add_argument("--model", default="uma-s-1p1", help="uma-s-1p1 (fast) or uma-m-1p1 (more accurate)")
    p.add_argument("--device", default=None, help="cuda / cpu (auto if omitted)")
    p.add_argument("--backend", default="uma", choices=["uma", "emt"], help="emt = offline debugging only")
    p.add_argument("--thickness", type=float, default=8.0, help="Min slab thickness (A)")
    p.add_argument("--vacuum", type=float, default=15.0, help="Min vacuum (A)")
    p.add_argument("--termination", type=int, default=0, help="Which slab termination (alloys can have several)")
    p.add_argument("--min-ab", type=float, default=8.0, help="Min in-plane cell length (A)")
    p.add_argument("--height", type=float, default=1.8, help="Initial adsorbate height above site (A)")
    p.add_argument("--fmax", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--rotation", type=float, default=0.0, help="Adsorbate rotation about surface normal (deg)")
    p.add_argument("--tilt", type=float, default=0.0, help="Adsorbate tilt away from the normal (deg)")
    p.add_argument("--references", default=None, choices=["oc20", "calculator"],
                   help="Gas references (default: oc20 for uma, calculator for emt)")
    p.add_argument("--max-sites", type=int, default=None, help="Cap number of sites (quick tests)")
    p.add_argument("--outdir", default="results")
    p.add_argument("--dry-run", action="store_true", help="Build structures only, no ML relaxations")
    a = p.parse_args()

    names = list(INTERMEDIATES) if a.intermediate.lower() == "all" else \
        [n.strip().lstrip("*").upper() for n in a.intermediate.split(",")]
    for n in names:
        if n not in INTERMEDIATES:
            p.error(f"Unknown intermediate '{n}'. Options: {list(INTERMEDIATES)}")

    compute_adsorption_energy(
        metal=a.metal, mp_id=a.mp_id, bulk_file=a.bulk_file, facet=a.facet, site=a.site,
        intermediates=names, model=a.model, device=a.device, backend=a.backend,
        thickness=a.thickness, vacuum=a.vacuum, termination=a.termination, min_ab=a.min_ab,
        height=a.height, fmax=a.fmax, steps=a.steps, max_sites=a.max_sites,
        outdir=a.outdir, dry_run=a.dry_run, rotation=a.rotation, tilt=a.tilt,
        references=a.references or ("oc20" if a.backend == "uma" else "calculator"),
    )


if __name__ == "__main__":
    main()
