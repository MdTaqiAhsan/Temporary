"""Figures for the end-term poster, slides and report (reads finished results only, no GPU).

python deliverables/make_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, "reaction_runs", "Cu111")
OUT = os.path.join(ROOT, "deliverables", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})

INK, MUTED, BLUE, GREEN, ORANGE, RED = "#1f2933", "#52606d", "#2f5d9a", "#2b8a3e", "#e8890c", "#c92a2a"
MAROON, MAROON_TINT = "#8B2327", "#f8efef"   # IIT Delhi - Abu Dhabi maroon


def sub(s):
    """'CH3OH' -> mathtext with subscript digits."""
    return "".join(f"$_{c}$" if c.isdigit() and i and s[i - 1].isalpha() else c for i, c in enumerate(s))


# ---------------------------------------------------------------- 1. pipeline schematic
def pipeline():
    fig, ax = plt.subplots(figsize=(14, 3.8), dpi=200)
    ax.set_xlim(0, 14.6)
    ax.set_ylim(0.25, 4.05)
    ax.axis("off")
    boxes = [
        ("Inputs", "any metal / alloy\n(Materials Project)\n+ reaction network\n(list of steps, JSON)"),
        ("1  Surface", "cut facet, build slab,\nswap atoms (dopants),\nfind distinct sites"),
        ("2  Intermediates", "every species on every\ndistinct site, relaxed\nwith UMA → E$_{ads}$"),
        ("3  Barriers (NEB)", "3 start configurations\nper step, climbing-image\nNEB → E$_a$ (lowest kept)"),
        ("4  Kinetics", "TST rate constants,\nenergetic span per route\n→ product ranking"),
    ]
    w, h, gap, x0, y0, hh = 2.6, 2.7, 0.32, 0.1, 1.2, 0.62
    for i, (title, body) in enumerate(boxes):
        x = x0 + i * (w + gap)
        edge = MAROON if i else "#6b6b6b"
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=MAROON_TINT if i else "#f3f3f3", ec=edge, lw=1.6))
        ax.add_patch(FancyBboxPatch((x, y0 + h - hh), w, hh, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=edge, ec=edge, lw=1.6))
        ax.add_patch(plt.Rectangle((x, y0 + h - hh), w, hh / 2, fc=edge, ec=edge, lw=1.6))  # square lower corners
        ax.text(x + w / 2, y0 + h - hh / 2, title, ha="center", va="center", fontsize=14, weight="bold", color="white")
        ax.text(x + w / 2, y0 + (h - hh) / 2, body, ha="center", va="center", fontsize=10.5, color=INK, linespacing=1.45)
        if i < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.03, y0 + h / 2), (x + w + gap - 0.03, y0 + h / 2),
                                         arrowstyle="-|>", mutation_scale=20, lw=2, color=MAROON))
    ax.text(7.0, 0.55, "Every stage writes its own files and resumes after a crash.   "
                       "Energies and forces: Meta's UMA machine-learned potential (uma-s-1p1), on one GPU.",
            ha="center", va="center", fontsize=11.5, color=MUTED, style="italic")
    fig.savefig(os.path.join(OUT, "pipeline.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 2. product ranking
def products():
    p = pd.read_csv(os.path.join(RUN, "pathways.csv"))
    b = p[p.best_for_product].copy()
    b["relative_rate"] = b.relative_rate.fillna(0.0)
    b = b.sort_values("energetic_span")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), dpi=200, gridspec_kw=dict(width_ratios=[1, 1], wspace=0.45))
    names = [sub(x) for x in b["product"]]
    y = np.arange(len(b))[::-1]
    cols = [GREEN if s < 1.0 else (ORANGE if s < 1.5 else RED) for s in b.energetic_span]
    a1.barh(y, b.energetic_span, color=cols, height=0.62)
    for yi, s, rds in zip(y, b.energetic_span, b.rate_determining_step):
        a1.text(s + 0.04, yi, f"{s:.2f} eV  (limited by {rds})", va="center", fontsize=11, color=INK)
    a1.set_yticks(y, names, fontsize=13)
    a1.set_xlim(0, 3.6)
    a1.set_xlabel("energetic span of the fastest route (eV)   lower = faster")
    a1.set_title("Effective barrier to each product", loc="left", fontsize=13.5, weight="bold")
    rr = np.clip(b.relative_rate.values, 1e-16, None)
    a2.barh(y, rr, color=cols, height=0.62)
    a2.set_xscale("log")
    a2.set_xlim(1e-15, 40)
    for yi, r in zip(y, b.relative_rate):
        a2.text(min(max(r, 1e-15) * 1.6, 1.2), yi, f"{r:.1%}" if r >= 1e-3 else f"{r:.0e}", va="center", fontsize=11, color=INK)
    a2.set_yticks(y, names, fontsize=13)
    a2.set_xlabel("relative rate ∝ exp(−span / k$_B$T), scaled to sum to 1")
    a2.set_title("Predicted product share at 573 K", loc="left", fontsize=13.5, weight="bold")
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(os.path.join(OUT, "products_Cu111.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 3. barriers per step
def barriers(compact=False):
    s = pd.read_csv(os.path.join(RUN, "steps.csv"))
    s = s[s.type == "surface"].copy()
    s["n"] = s.step.str[1:].astype(int)
    s = s.sort_values("n")
    fig, ax = plt.subplots(figsize=(13, 3.6 if compact else 4.4), dpi=200)
    x = np.arange(len(s))
    cols = [GREEN if e < 0.5 else (ORANGE if e < 1.0 else RED) for e in s.Ea_fwd]
    bars = ax.bar(x, s.Ea_fwd, color=cols, width=0.68)
    for bi, conv in zip(bars, s.neb_converged):
        if not conv:
            bi.set_hatch("///")
            bi.set_edgecolor("white")
    ax.scatter(x, s.dE, marker="_", s=380, color=INK, lw=2.2, zorder=3, label="reaction energy ΔE")
    ax.axhline(0, color="#9aa5b1", lw=0.8)
    labels = [f"{st}  " + sub(r.replace(" -> ", " → ")) for st, r in zip(s.step, s.reaction)]
    if compact:
        ax.set_xticks(x, list(s.step), fontsize=11)
    else:
        ax.set_xticks(x, labels, fontsize=10, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylabel("energy (eV)")
    ax.set_title("Forward barrier E$_a$ of every surface step on Cu(111) (NEB, lowest of 3 configurations)",
                 loc="left", fontsize=13.5, weight="bold")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GREEN, label="E$_a$ < 0.5 eV"), Patch(color=ORANGE, label="0.5–1.0 eV"),
                       Patch(color=RED, label="> 1.0 eV"),
                       Patch(facecolor="#999999", hatch="///", edgecolor="white", label="NEB not fully converged"),
                       plt.Line2D([], [], color=INK, marker="_", ls="", ms=16, mew=2.2, label="ΔE (product side)")],
              loc="upper left", fontsize=10, frameon=False, ncol=5)
    ax.set_ylim(-1.6, 2.9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(os.path.join(OUT, "barriers_compact.png" if compact else "barriers_Cu111.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    pipeline()
    products()
    barriers()
    barriers(compact=True)
    print("figures in", OUT)
