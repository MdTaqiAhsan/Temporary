# CO₂RR catalyst screening pipeline

Surfaces × adsorbates → relaxed energies (UMA, fairchem) → adsorption energies → BEP activation energies,
as a staged pipeline where every stage reads the previous stage's files and writes its own CSV.

## Project layout

| Path | What it is |
|---|---|
| `app.py` | Entry point of the Streamlit app (just the page menu) |
| `ui/` | One file per app page (`batch.py`, `network.py`, `heatmap.py`, `single.py`) + shared helpers (`common.py`) |
| `adsorption_pipeline.py` | Core physics: build slab from Materials Project, find sites, place an adsorbate, relax with UMA, compute E_ads |
| `pipeline.py` | 5-stage batch dataset (surfaces → sites → relax → adsorption → activation) |
| `reaction_network.py` | CO₂ → C1 reaction network: species placement, NEB barriers, rate constants, pathways |
| `networks/co2_to_c1.json` | The network definition (edit this to add/remove steps); `co2_to_c1_network.png` is its diagram |
| `energy_map.py` | Adsorption-energy heat maps on pure / doped surfaces, reference vs modified, difference maps |
| `kinetics.py` | Rate constants and the old BEP placeholder barriers (kept for comparison) |
| `datasets/`, `reaction_runs/`, `maps/` | Results of the three tools (each run folder has its `config.json` and CSVs) |
| `report_figures/` | Figures used in the report |
| `docs/` | Project proposal, midterm presentation, and `Pipeline_Explained.pdf` (October version: barriers there are still BEP, now replaced by NEB) |
| `*.pbs` | Job scripts for the IITD HPC (PBS) |

## Setup

Python 3.12 with `fairchem-core pymatgen mp-api ase scipy pandas streamlit plotly psutil` (+ CUDA torch for GPU).
Set `MP_API_KEY` (Materials Project) as an environment variable and log in to Hugging Face once
(`hf auth login`, access to `facebook/UMA` needed) so the model weights can download.

## Run the app

```
python -m streamlit run app.py
```

| Page | What it does |
|---|---|
| 🧪 Batch dataset | Pick materials, facets (all up to a Miller index), sites and adsorbates → runs the 5 stages, shows progress, heat-map tables, downloads all CSVs |
| 🕸️ Reaction network (NEB) | Full CO₂ → C1 network on one surface (optionally doped) → every barrier from NEB (several starting configurations, lowest kept) → rate constants, fastest pathway per product |
| 🗺️ Energy heat map | Host surface + optional dopant (single / random / patch / stripe) → adsorbate on a grid + every high-symmetry site → spline map (multi-colour). Click atoms to substitute → modified map, shown vs the reference or as a difference map |
| 🔬 Single surface | One surface, interactive: sites × intermediates → E_ads → Ea, energy diagram, 3D structures |

Long runs start as background processes: closing the tab doesn't stop them, and the page picks them up again.

## The stages (`pipeline.py`)

| Stage | Input | Output (in `datasets/<name>/`) |
|---|---|---|
| 1 surfaces | `config.json` | `01_surfaces/surfaces.csv`, `slabs/*.json` |
| 2 sites | stage 1 | `02_sites/sites.csv` (site type + coordination), `topviews/*.png` |
| 3 relax | stage 2 × adsorbates | `03_relax/results/<job>.json`, `structures/<job>.extxyz`, `relaxations.csv` |
| 4 adsorption | `relaxations.csv` | `04_adsorption/adsorption_energies.csv`, `best_sites.csv`, `best_wide.csv` |
| 5 activation | `best_sites.csv` | `05_activation/activation_energies.csv`, `activation_wide.csv` |
| (combined) | stages 1, 2, 4, 5 | **`dataset.csv`**: one row per site × adsorbate with surface + site descriptors, E_ads, `is_best`, and the surface's `Ea_R1`…`Ea_R7` |

`dataset.csv` is the file to analyse or train on. Ea is a per-surface value repeated on every row of that
surface, so filter `is_best == True` (or group by `surface_id`) before averaging it.

```
python pipeline.py init datasets/tm5 --max-index 1      # Fe Co(hcp) Ni Cu Zn by default
python pipeline.py all datasets/tm5                     # stages 1-5; re-run to resume stage 3
python pipeline.py status datasets/tm5                  # progress + ETA
python pipeline.py adsorption datasets/tm5              # any single stage
```

## Reaction network with NEB (`reaction_network.py`)

The network (intermediates, elementary steps, pathways, gas energies) lives in `networks/co2_to_c1.json`;
edit it to add or remove steps. `python reaction_network.py diagram` redraws it for checking.

| Stage | Output (in `reaction_runs/<name>/`) |
|---|---|
| 1 surface | `slab.extxyz`, `surface.json`, `sites.csv` |
| 2 species | `species.csv` (every intermediate × every distinct site), `species_best.csv`, `species/*.extxyz` |
| 3 neb | `neb/<step>__c<k>.json` + `.extxyz` band per configuration, `neb.csv` |
| 4 kinetics | `steps.csv` (ΔE, Ea fwd/rev, k fwd/rev), `pathways.csv`, `profiles.csv`, `network.png`, `profiles.png`, `bands.png` |

```
python reaction_network.py init reaction_runs/Cu111 --host Cu --facet 111   # options: --dopant Ni --pattern single|random|patch --fraction 0.1
python reaction_network.py all reaction_runs/Cu111       # resumable
python reaction_network.py status reaction_runs/Cu111
python reaction_network.py kinetics reaction_runs/Cu111  # re-derive rates and figures only
```

## Heat maps (`energy_map.py`)

```
python energy_map.py maps/Cu_H --host Cu --facet 111 --adsorbate H --grid 8                 # new map
python energy_map.py maps/Cu_H                                                                # resume
python energy_map.py maps/Cu_H_Ni1 --reference maps/Cu_H --substitute 92:Ni                   # swap atom 92 -> Ni, compare
python energy_map.py maps/Cu_H_Ni1 --reference maps/Cu_H --substitute 92:Ni --local-radius 5  # only recompute near the swap
```

Every map samples a regular grid **plus every high-symmetry site** (on-top, bridge, fcc/hcp hollow): a grid
coarser than half the atom spacing aliases the periodic energy surface. Derived maps write `diff.png` /
`diff.html` (modified − reference; blue = binds more strongly).

## HPC

`qsub run_dataset.pbs` (resumable; resubmit after walltime). Needs the `co2rr` conda env with
`fairchem-core pymatgen mp-api ase scipy pandas`, `MP_API_KEY`, and UMA weights cached (`hf auth login`).

## Caveats

- The BEP α/β in `kinetics.py` are generic placeholders, not fitted — replace before reporting Ea.
- On Windows there is no Triton, so UMA runs uncompiled on fairchem's general backend (same energies, slower).
- Run ONE GPU job at a time on the 8 GB laptop GPU: two concurrent jobs crashed with a CUDA error and silently
  corrupted results computed around the crash.
- NEB barriers: no vibrational check of the transition state; no zero-point energy or entropy anywhere.
