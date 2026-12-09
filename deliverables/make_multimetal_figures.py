"""Multi-metal comparison: our predicted product ranking vs the literature, with confidence, as poster figures.

Reads every finished run in reaction_runs/ (steps.csv, pathways.csv, species_best.csv) plus the barrier audit
(deliverables/audit_barriers.py). New metals (Co, Ru, Rh, Pd, Pt, Ag ...) plug in automatically once their run
folder is there and they have an entry in LIT below.

python deliverables/audit_barriers.py && python deliverables/make_multimetal_figures.py
Outputs: deliverables/figures/agreement_matrix.png, span_comparison.png, descriptors.png,
         deliverables/multimetal_table.csv
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_barriers import audit  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "deliverables", "figures")
PRODUCTS = ["CO", "HCOOH", "H2CO", "CH3OH", "CH4"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
MAROON = "#8B2327"
# categorical slots (reference palette, fixed order, never cycled) - one per metal, assigned by METAL_ORDER
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
METAL_ORDER = ["Cu", "Ni", "Fe", "Co", "Zn", "Ru", "Rh", "Pd", "Pt", "Ag"]
STATUS = {"agree": "#0aac23", "partial": "#fbb315", "disagree": "#dc3c3d"}

# --- literature: thermal CO2 hydrogenation (~473-623 K). Qualitative major/minor C1 products only.
#     'absent' = products reported as negligible. lit_conf: how directly the literature applies to a clean metal.
LIT = {
    "Cu": dict(major=["CH3OH", "CO"], minor=[], absent=["CH4"], lit_conf="high",
               note="methanol (Cu/ZnO, formate route) and CO by reverse water-gas shift; no methane",
               refs="Behrens et al., Science 336, 893 (2012); Grabow & Mavrikakis, ACS Catal. 1, 365 (2011); "
                    "Kattel et al., Science 355, 1296 (2017)"),
    "Ni": dict(major=["CH4"], minor=["CO"], absent=["CH3OH"], lit_conf="high",
               note="classic methanation catalyst; CO as by-product",
               refs="Aziz et al., Green Chem. 17, 2647 (2015); Wang et al., Chem. Soc. Rev. 40, 3703 (2011)"),
    "Fe": dict(major=["CO"], minor=["CH4"], absent=[], lit_conf="medium",
               note="reverse water-gas shift to CO, then Fischer-Tropsch hydrocarbons (C2+, outside this network); "
                    "working catalyst is oxide/carbide, not clean Fe",
               refs="Riedel et al., Appl. Catal. A 186, 201 (1999); Wei et al., Nat. Commun. 8, 15174 (2017)"),
    "Co": dict(major=["CH4"], minor=["CO"], absent=[], lit_conf="high",
               note="with CO2 feed Co gives mainly methane",
               refs="Riedel et al., Appl. Catal. A 186, 201 (1999); Wang et al., Chem. Soc. Rev. 40, 3703 (2011)"),
    "Zn": dict(major=["CH3OH", "CO"], minor=[], absent=["CH4"], lit_conf="low",
               note="evidence is for ZnO / Zn-promoted Cu (methanol, CO); metallic Zn is not a practical catalyst",
               refs="Kuld et al., Science 352, 969 (2016); Wang et al., Chem. Soc. Rev. 40, 3703 (2011)"),
    "Ru": dict(major=["CH4"], minor=[], absent=["CH3OH"], lit_conf="high", note="highly selective methanation",
               refs="Wang et al., Chem. Soc. Rev. 40, 3703 (2011)"),
    "Rh": dict(major=["CH4"], minor=["CO"], absent=[], lit_conf="medium", note="methane and CO",
               refs="Wang et al., Chem. Soc. Rev. 40, 3703 (2011)"),
    "Pd": dict(major=["CH3OH", "CO"], minor=[], absent=[], lit_conf="medium", note="methanol and CO",
               refs="Wang et al., Chem. Soc. Rev. 40, 3703 (2011)"),
    "Pt": dict(major=["CO"], minor=[], absent=[], lit_conf="medium", note="mostly reverse water-gas shift",
               refs="Wang et al., Chem. Soc. Rev. 40, 3703 (2011)"),
    "Ag": dict(major=["CO"], minor=[], absent=[], lit_conf="low", note="weak binding, very low activity",
               refs="Wang et al., Chem. Soc. Rev. 40, 3703 (2011)"),
}


def sub(s):
    return "".join(f"$_{c}$" if c.isdigit() and i and s[i - 1].isalpha() else c for i, c in enumerate(s))


def facet_label(run, metal):
    f = run[len(metal):]
    return {"001": "(0001)"}.get(f, f"({f})") if metal in ("Co", "Zn", "Ru") else f"({f})"


def load():
    rows, ads = [], {}
    runs = sorted(d for d in os.listdir(os.path.join(ROOT, "reaction_runs"))
                  if os.path.exists(os.path.join(ROOT, "reaction_runs", d, "pathways.csv")))
    for run in runs:
        metal = "".join(ch for ch in run if ch.isalpha())
        if metal not in LIT:
            continue
        p = pd.read_csv(os.path.join(ROOT, "reaction_runs", run, "pathways.csv"))
        b = p[p.best_for_product.astype(str) == "True"].set_index("product")
        aud = pd.DataFrame(audit(run)).set_index("step")
        best = pd.read_csv(os.path.join(ROOT, "reaction_runs", run, "species_best.csv")).set_index("species")
        ads[metal] = best.E_ads
        for prod in PRODUCTS:
            r = b.loc[prod]
            rds = r.rate_determining_step
            rows.append(dict(metal=metal, run=run, label=metal + facet_label(run, metal), product=prod,
                             span=r.energetic_span, rel=float(r.relative_rate), rds=rds,
                             rds_reliable=bool(aud.loc[rds, "reliable"]) if rds in aud.index else False,
                             n_reliable=int(aud.reliable.sum()), n_steps=len(aud)))
    df = pd.DataFrame(rows)
    df["order"] = df.metal.map({m: i for i, m in enumerate(METAL_ORDER)})
    return df.sort_values(["order", "product"]), ads


def grade(g):
    """agree: our #1 product is a literature major product. partial: a major product is in our top two, or our
    ranking correctly puts every 'absent' product last. disagree otherwise.
    confidence: high = >=14/16 reliable barriers and the top product's rate-limiting step reliable; medium = >=12/16;
    low otherwise (or if the literature itself only applies indirectly)."""
    lit = LIT[g.metal.iloc[0]]
    rk = g.sort_values("span")
    top = list(rk["product"])
    if top[0] in lit["major"]:
        gr = "agree"
    elif set(top[:2]) & set(lit["major"]) or (lit["absent"] and all(a in top[-len(lit["absent"]):] for a in lit["absent"])):
        gr = "partial"
    else:
        gr = "disagree"
    nrel = g.n_reliable.iloc[0]
    conf = "high" if nrel >= 14 and rk.rds_reliable.iloc[0] else ("medium" if nrel >= 12 else "low")
    if lit["lit_conf"] == "low" and conf == "high":
        conf = "medium"
    return pd.Series(dict(label=g.label.iloc[0], predicted_order=" > ".join(top), top=top[0], grade=gr,
                          confidence=conf, reliable=f"{nrel}/{g.n_steps.iloc[0]}", lit_major=", ".join(lit["major"]),
                          lit_minor=", ".join(lit["minor"]), lit_absent=", ".join(lit["absent"]),
                          lit_note=lit["note"], refs=lit["refs"]))


# ------------------------------------------------------------------ (a) agreement / confidence matrix
def agreement_matrix(df, summ):
    metals = list(dict.fromkeys(df.metal))
    nm, npd = len(metals), len(PRODUCTS)
    cmap = LinearSegmentedColormap.from_list("maroon_seq", ["#fbf1f1", "#e9b3b5", "#c8656a", MAROON, "#4a0f12"])
    lo, hi = -12, 0
    fig_h = 1.5 + 0.95 * nm
    fig, ax = plt.subplots(figsize=(14, fig_h), dpi=220)
    ax.set_xlim(0, npd + 2.6)
    ax.set_ylim(nm, -0.9)
    ax.axis("off")
    for j, prod in enumerate(PRODUCTS):
        ax.text(j + 0.5, -0.35, sub(prod), ha="center", va="center", fontsize=17, weight="bold", color=INK)
    ax.text(npd + 1.3, -0.35, "vs literature", ha="center", va="center", fontsize=15, weight="bold", color=INK)
    for i, m in enumerate(metals):
        g = df[df.metal == m].set_index("product")
        s = summ.loc[m]
        ax.text(-0.12, i + 0.5, s.label, ha="right", va="center", fontsize=17, weight="bold", color=INK)
        lit = LIT[m]
        for j, prod in enumerate(PRODUCTS):
            rel = g.loc[prod, "rel"]
            v = np.clip(np.log10(max(rel, 1e-30)), lo, hi)
            col = cmap((v - lo) / (hi - lo))
            ax.add_patch(Rectangle((j + 0.04, i + 0.04), 0.92, 0.92, fc=col, ec="white", lw=2))
            dark = (v - lo) / (hi - lo) > 0.55
            txt = f"{rel:.0%}" if rel >= 0.01 else ("<1%" if rel >= 1e-3 else f"10$^{{{int(np.floor(np.log10(max(rel, 1e-30))))}}}$")
            ax.text(j + 0.5, i + 0.42, txt, ha="center", va="center", fontsize=14,
                    color="white" if dark else INK, weight="bold")
            ax.text(j + 0.5, i + 0.72, f"{g.loc[prod, 'span']:.2f} eV", ha="center", va="center", fontsize=10.5,
                    color="white" if dark else INK2)
            if prod in lit["major"]:
                ax.add_patch(Rectangle((j + 0.07, i + 0.07), 0.86, 0.86, fc="none", ec=INK, lw=3.2))
                ax.text(j + 0.9, i + 0.17, "★", ha="right", va="center", fontsize=13, color="white" if dark else INK)
            elif prod in lit["minor"]:
                ax.add_patch(Rectangle((j + 0.07, i + 0.07), 0.86, 0.86, fc="none", ec=INK, lw=2, ls=(0, (3, 2))))
        x0 = npd + 0.25
        ax.add_patch(FancyBboxPatch((x0, i + 0.18), 0.32, 0.64, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=STATUS[s.grade], ec="none"))
        ax.text(x0 + 0.48, i + 0.38, s.grade, ha="left", va="center", fontsize=15, weight="bold", color=INK)
        ax.text(x0 + 0.48, i + 0.7, f"confidence: {s.confidence}  ({s.reliable} barriers ok)", ha="left",
                va="center", fontsize=10.5, color=INK2)
    # colour bar + key
    cax = fig.add_axes([0.13, 0.03, 0.34, 0.035])
    grad = np.linspace(lo, hi, 256)[None, :]
    cax.imshow(grad, aspect="auto", cmap=cmap, extent=[lo, hi, 0, 1])
    cax.set_yticks([])
    cax.set_xticks([-12, -9, -6, -3, 0], ["10$^{-12}$", "10$^{-9}$", "10$^{-6}$", "10$^{-3}$", "1"], fontsize=10.5,
                   color=INK2)
    for sp in cax.spines.values():
        sp.set_visible(False)
    cax.set_title("predicted share of the total rate at 573 K (energetic span); cell text: share, effective barrier",
                  fontsize=10.5, color=INK2, loc="left")
    fig.text(0.55, 0.045, "■ solid outline + ★ = major product in experiments      ▢ dashed outline = minor product",
             fontsize=11, color=INK, va="center")
    fig.savefig(os.path.join(OUT, "agreement_matrix.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ (b) energetic span per product, all metals
def span_comparison(df):
    metals = list(dict.fromkeys(df.metal))
    colors = {m: CAT[METAL_ORDER.index(m) % len(CAT)] for m in metals}
    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=220)
    off = np.linspace(-0.28, 0.28, len(metals)) if len(metals) > 1 else [0]
    for k, m in enumerate(metals):
        g = df[df.metal == m].set_index("product").loc[PRODUCTS]
        y = np.arange(len(PRODUCTS)) + off[k]
        ax.scatter(g.span, y, s=150, color=colors[m], edgecolor="white", linewidth=2, zorder=3,
                   label=g.label.iloc[0])
        for prod, yy, sp in zip(PRODUCTS, y, g.span):
            if prod in LIT[m]["major"]:
                ax.scatter([sp], [yy], s=330, facecolor="none", edgecolor=INK, linewidth=1.8, zorder=4)
    ax.set_yticks(range(len(PRODUCTS)), [sub(p) for p in PRODUCTS], fontsize=15)
    ax.invert_yaxis()
    ax.set_xlabel("effective barrier of the fastest route, energetic span (eV)   ← faster", fontsize=12.5,
                  color=INK2)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, labelsize=11.5)
    ax.set_xlim(0, max(6.0, df.span.max() + 0.3))
    h, lab = ax.get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="o", ls="", markersize=14, markerfacecolor="none", markeredgecolor=INK,
                        markeredgewidth=1.8))
    lab.append("major product in experiments")
    ax.legend(h, lab, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=11.5, frameon=False, ncol=1)
    ax.set_title("Which product each metal reaches most easily", loc="left", fontsize=15, weight="bold", color=INK)
    fig.savefig(os.path.join(OUT, "span_comparison.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ (c) binding-energy descriptors
def descriptors(ads, labels):
    metals = [m for m in METAL_ORDER if m in ads]
    species = [("H", "H*"), ("O", "O*"), ("CO", "CO*"), ("HCOO", "HCOO*"), ("CH3", "CH$_3$*")]
    fig, axs = plt.subplots(1, len(species), figsize=(15, 3.6), dpi=220, sharey=True)
    for ax, (sp, lab) in zip(axs, species):
        vals = [ads[m].get(sp, np.nan) for m in metals]
        y = np.arange(len(metals))
        ax.barh(y, vals, color=[CAT[METAL_ORDER.index(m) % len(CAT)] for m in metals], height=0.62)
        for yy, v in zip(y, vals):
            ax.text(v + (0.06 if v >= 0 else -0.06), yy, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right",
                    fontsize=10.5, color=INK)
        ax.axvline(0, color="#c2c2c2", lw=1)
        ax.set_title(lab, fontsize=14, weight="bold", color=INK)
        lim = max(1.0, np.nanmax(np.abs(vals)) + 0.9)
        ax.set_xlim(-lim, lim)
        ax.tick_params(colors=INK2, labelsize=10)
        ax.tick_params(axis="y", length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
    axs[0].set_yticks(range(len(metals)), [labels[m] for m in metals], fontsize=12.5)
    axs[0].invert_yaxis()
    fig.supxlabel("adsorption energy on the most stable site (eV; more negative = binds more strongly)", fontsize=11.5,
                  color=INK2, y=-0.04)
    fig.savefig(os.path.join(OUT, "descriptors.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    df, ads = load()
    summ = pd.DataFrame({m: grade(g) for m, g in df.groupby("metal", sort=False)}).T
    summ.to_csv(os.path.join(ROOT, "deliverables", "multimetal_table.csv"))
    print(summ[["label", "predicted_order", "lit_major", "grade", "confidence", "reliable"]].to_string())
    agreement_matrix(df, summ)
    span_comparison(df)
    descriptors(ads, dict(zip(df.metal, df.label)))
    print("figures in", OUT)
