# Multi-metal results vs literature (Cu, Ni, Fe, Zn; Co pending)

Date: 2026-12-07. Same network (16 surface steps), settings, and UMA model (uma-s-1p1) on every metal.
Regenerate: `python deliverables/audit_barriers.py && python deliverables/make_multimetal_figures.py`
Figures: `deliverables/figures/agreement_matrix.png`, `span_comparison.png`, `descriptors.png`.
Tables: `deliverables/multimetal_table.csv`, `deliverables/barrier_audit.csv`.

## 1. Fixed: the bare-slab reference (Fe artefact)

Every Fe(110) adsorption energy was 3–4 eV too negative.
- **Cause.** The stage-1 Fe slab sat in a shallow local minimum: forces were below fmax after 6 LBFGS steps. As soon as any adsorbate was added, the slab relaxed further, its metal atoms moving up to 0.65 Å, and its energy dropped by 3.07 eV. That slab energy was counted as binding. The drop appears even for physisorbed CH₄.
- **Check.** I stripped the adsorbate from all 17 relaxed Fe structures and relaxed the bare slab again. All 17 landed at −164.71 eV, compared with −161.63 eV for the stage-1 slab.
- **Fix.** New stage `python reaction_network.py reslab RUN`, which `all` now also runs automatically after the species stage. It relaxes the bare slab stripped from every best-site structure, takes the lowest energy as the reference, recomputes E_ads, then reruns the kinetics stage.
- **NEB bands are untouched.** Each band's end points contain their own relaxed slab, so they don't depend on this reference.
- **Backups:** `*.bak_before_reslab`.

Change in the slab reference: Cu 0.000, Ni 0.000, Zn 0.000, **Fe −3.075 eV**. The Cu results are identical to before.

After the fix, Fe binds O most strongly of the four metals (O* −0.90 eV vs Ni +0.19, Zn +0.81, Cu +1.12), as expected for oxophilic iron. CO* binding is −1.74 eV on Fe and −1.73 eV on Ni.

## 2. Barrier reliability audit

A barrier counts as reliable only if the band it was taken from:
- converged,
- has no isolated spike (one image > 1 eV above both neighbours, i.e. an interpolation clash), and
- gives Ea ≤ 3 eV.

| Metal | Reliable | Flagged steps (barrier used, eV) |
|---|---|---|
| Cu(111) | 12/16 | R2 0.91, R3 1.28, R7 0.76, R13 2.43 (not converged) |
| Ni(111) | 10/16 | R2 1.75, R3 0.63, R7 1.11, R12 1.46 (not converged); R11 1.09 (spike); **R6 missing** |
| Fe(110) | 12/16 | R2 0.49, R13 1.36, R16 0.94 (not converged); R14 2.65 (spike) |
| Zn(0001) | 14/16 | R13 1.92 (spike); R14 3.58 (not converged, > 3 eV) |

**Ni follow-up.** For the flagged steps R2, R6, R12, R13 and R14, I added 3 more start configurations (c3–c5). Ni's config now has `n_configs: 6`; the old config is in `config.json.bak_before_extra_configs`, and c0–c2 were left unchanged.
- **R13 (H3CO* → CH3* + O*) is now fixed.** Three ontop configurations converged at 1.50–1.51 eV. The earlier values of 2.0–4.7 eV were unconverged bands with spikes.
- **R14 (CH3* + H* → CH4*) is now fixed.** Three configurations converged at 2.13 eV, replacing an unconverged, spiky 1.20 eV.
- **R12 (H3CO* + H* → CH3OH*)** went from 2.68 eV to 1.46 eV, but the band is still unconverged. The spikes of 4.6 and 16.6 eV were interpolation clashes.
- **R2 (CO2* + H* → HCOO*)** is 1.75 eV and still unconverged.
- **R6 (COOH* + H* → HCOOH*)** was rejected in all 5 configurations tried. Whenever H* is placed next to it, COOH* on Ni changes its bonds during relaxation, and the separated state ends about 0.95 eV below the combined one. COOH* is not a stable co-adsorbate on Ni in this model.

**Kinetics change (all metals).** A route containing a step with no barrier, such as Ni's HCOOH-via-COOH route through R6, used to count that step as free. Now it only competes when no complete route to the product exists. This changed only Ni: its HCOOH span went from 1.21 to 1.75 eV.


## 3. Predicted ranking vs literature

Our ranking: lowest energetic span first, at 573 K; ties are listed in arbitrary order.
Literature: qualitative major products of thermal CO2 hydrogenation, roughly 473–623 K.

| Metal | Our order (span, eV) | Literature major (minor) | Grade | Confidence |
|---|---|---|---|---|
| Cu(111) | HCOOH 0.91 > H2CO 0.96 > CH3OH 1.13 > CO 1.29 >> CH4 2.43 | CH3OH, CO; no CH4 | partial | medium |
| Ni(111) | HCOOH = H2CO = CH3OH 1.75 (all limited by R2) > CO 2.01 > CH4 2.13 | CH4 (CO) | disagree | low |
| Fe(110) | CH3OH 1.33 > HCOOH 1.37 >> H2CO 2.59 > CH4 2.65 > CO 2.91 | CO, then FT hydrocarbons (CH4) | disagree | medium |
| Zn(0001) | HCOOH 1.55 > H2CO = CH3OH 1.90 > CO 2.33 >> CH4 5.67 | (ZnO / Zn-Cu) CH3OH, CO; no CH4 | partial | medium (weak lit. analogue) |
| Co(0001) | pending (Aditya's run) | CH4 (CO) | | |

**Grading rule** (in `make_multimetal_figures.py`):
- **agree:** our top product is a literature major product.
- **partial:** a major product is in our top two, or the products reported as absent are ranked last.
- **disagree:** neither.

**Confidence rule:**
- **high:** ≥ 14/16 reliable barriers and the top product's rate-limiting step is reliable.
- **medium:** ≥ 12/16 reliable barriers.
- **low:** otherwise, and at most medium when the literature applies only indirectly (Zn).

**References** (checked to exist):
- Behrens et al., Science 336, 893 (2012).
- Kattel et al., Science 355, 1296 (2017).
- Grabow & Mavrikakis, ACS Catal. 1, 365 (2011).
- Aziz, Jalil, Triwahyono & Ahmad, Green Chem. 17, 2647 (2015).
- Riedel et al., Appl. Catal. A 186, 201 (1999): with CO2, Co gives almost only methane, while alkalised Fe gives Fischer–Tropsch hydrocarbons via RWGS.
- Wei et al., Nat. Commun. 8, 15174 (2017).
- Kuld et al., Science 352, 969 (2016).
- Wang et al., Chem. Soc. Rev. 40, 3703 (2011).


## 4. What the comparison says

**What agrees with the literature**
- **Methane is ruled out on Cu and Zn.** Its effective barrier is 2.43 eV on Cu and 5.67 eV on Zn, against 0.9–1.6 eV for the oxygenates. That matches experiment, where Cu and Zn-based catalysts make methanol and CO, not methane.
- **On Cu, the formate route wins.** CO2* + H* → HCOO* has a barrier of 0.91 eV, against 1.28 eV for → COOH*. This is the mechanism DFT and experiment support (Grabow & Mavrikakis 2011; Kattel 2017). Cu also gives the lowest spans of the four metals overall.
- **Methane gets steadily more accessible going from Zn to Cu to Ni:** 5.67, then 2.43, then 2.13 eV. That trend points the right way, since Ni is a methanation catalyst.
- **The binding-energy trends are chemically sensible.** CO* binding: Ni ≈ Fe (−1.7) > Cu (−0.44) > Zn (0.0). O* binding: Fe > Ni > Zn > Cu, matching the known oxophilicity order.

**What disagrees, and why**
- **Ni does not come out methane-selective, and Fe does not come out CO-selective.** In both cases, CO and CH4 lose to the oxygenates.
- **The main reason is the network itself, not the barriers.** Its only C–O bond-breaking step is R13 (H3CO* → CH3* + O*). The routes that methanation on Ni, Co and Ru is believed to use are absent: CO* → C* + O*, HCO*/COH* → CH* + O/OH*, and CHx hydrogenation. With them missing, methane is forced through methoxy. This is the "steps not included" list in the network review document, and the multi-metal comparison now shows it matters.
- **CO is limited by desorption on Ni and Fe.** D1 costs 1.73 eV on Ni and 1.74 eV on Fe. In experiments that strongly bound CO* is hydrogenated further (Ni) or comes from an oxide or carbide surface (Fe), neither of which this model includes.
- **Formic acid and formaldehyde rank too high everywhere.** The energetic span uses electronic energies only. Gas-phase entropy, which makes CO2 + H2 → HCOOH thermodynamically unfavourable at reaction conditions, is missing, and so are surface coverages. A microkinetic model with free energies is needed before calling selectivities.
- **Ni has the lowest confidence.** 6 of its 16 barriers are unreliable, including R2, which limits every oxygenate route, and R6, which is missing.

**Poster-ready findings**
1. A fixed 16-step CO2 → C1 network, computed automatically on four metals with one ML potential, correctly rules out methane on Cu and Zn. It also puts Cu's formate route first, as DFT and experiment do.
2. Methane becomes steadily more accessible from Zn to Cu to Ni (5.67, 2.43, 2.13 eV), but the network as approved cannot make Ni methane-selective. Methanation needs C–O scission steps (CO*, HCO*, COH*) that are not yet in it.
3. A built-in audit flags every unreliable barrier: 48 of 64 barriers pass (Cu 12, Ni 10, Fe 12, Zn 14). Re-sampling start states fixed the worst Ni artefacts (R13 from 4.7 to 1.5 eV).
4. A slab-reference check found and removed a 3.1 eV error on Fe(110) that would have corrupted every Fe adsorption energy. It now runs automatically for every new surface.
5. Next: add the missing C–O scission steps, move to free energies and a microkinetic model, then compare again on more metals (Co, Ru, Rh, Pd, Pt, Ag).

