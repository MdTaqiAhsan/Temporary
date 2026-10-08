"""
screen_co.py - first screen: *CO on six fcc metals, (111) facet, all sites.

Why *CO: it is the branching point of the C1 pathway. Weak binding -> CO desorbs
(CO product, like Au/Ag); moderate binding -> further hydrogenation (CH4, like Cu);
strong binding -> surface poisoned (Pt/Pd/Ni mostly make H2).

Run:  python screen_co.py            (needs MP_API_KEY and Hugging Face login)
      python screen_co.py --backend emt   (offline debugging, numbers meaningless)
"""
import argparse
import csv

from adsorption_pipeline import compute_adsorption_energy, load_calculator

# Fixed Materials Project ids so every run uses the same structures.
CATALYSTS = {
    "Cu": "mp-30",
    "Ag": "mp-124",
    "Au": "mp-81",
    "Pt": "mp-126",
    "Pd": "mp-2",
    "Ni": "mp-23",
}
INTERMEDIATE = "CO"
FACET = "111"

p = argparse.ArgumentParser()
p.add_argument("--model", default="uma-s-1p1")
p.add_argument("--backend", default="uma", choices=["uma", "emt"])
p.add_argument("--facet", default=FACET)
p.add_argument("--outdir", default="results_CO")
a = p.parse_args()

calc = load_calculator(a.model, backend=a.backend)  # load the model once, reuse it
rows = []
for metal, mp_id in CATALYSTS.items():
    print(f"\n========== {metal} ({mp_id}) ==========")
    out = compute_adsorption_energy(
        metal=metal, mp_id=mp_id, facet=a.facet, site="all", intermediates=[INTERMEDIATE],
        model=a.model, backend=a.backend, outdir=a.outdir, calc=calc,
    )
    best = out["best"].get(INTERMEDIATE)
    rows.append(dict(
        metal=metal, mp_id=mp_id, facet=a.facet, intermediate=INTERMEDIATE,
        best_site=best["site"] if best else "none_valid",
        E_ads_eV=round(best["E_ads"], 3) if best else "",
        all_sites="; ".join(f"{r['site']}={r['E_ads']:+.2f}{'*' if r['flags'] else ''}"
                            for r in out["results"]),
    ))

with open(f"{a.outdir}/summary_{INTERMEDIATE}_{a.facet}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

print(f"\n{'metal':6s} {'site':10s} E_ads(*{INTERMEDIATE})")
for r in sorted(rows, key=lambda r: r["E_ads_eV"] if r["E_ads_eV"] != "" else 99):
    print(f"{r['metal']:6s} {r['best_site']:10s} {r['E_ads_eV']}")
print(f"\nSummary CSV: {a.outdir}/summary_{INTERMEDIATE}_{a.facet}.csv  (* = flagged site)")
