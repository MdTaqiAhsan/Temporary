"""Build the ACOD310 end-term slides from the course template.

python deliverables/presentation/build_slides.py [template.pptx]

Figures come from deliverables/figures (made by deliverables/make_figures.py).
Text markup: CO_{2} gives a subscript, x^{2} a superscript, **bold** gives bold.
"""

import os
import re
import sys

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(HERE), "figures")
OUT = os.path.join(HERE, "ACOD310_EndTerm_CO2RR.pptx")
TEMPLATE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "ACOD310_Sem1_2026-27_EndTermPresentation_template.pptx")

INK = RGBColor(0x1F, 0x29, 0x33)
MUTED = RGBColor(0x52, 0x60, 0x6D)
ACCENT = RGBColor(0x2F, 0x5D, 0x9A)

# content area below the title placeholder (Blank layout: title at y 0.93-1.51 in, logo top-right above it)
L, R = Inches(0.4), Inches(12.95)
TOP, BOTTOM = Inches(1.65), Inches(7.2)

TOKEN = re.compile(r"(\*\*.+?\*\*|_\{[^}]*\}|\^\{[^}]*\})")


def add_runs(par, text, size, color=INK, bold=False):
    """Add text with _{sub}, ^{sup} and **bold** markup to a paragraph."""
    for tok in TOKEN.split(text):
        if not tok:
            continue
        b, base = bold, 0
        if tok.startswith("**"):
            tok, b = tok[2:-2], True
        elif tok.startswith("_{"):
            tok, base = tok[2:-1], -25000
        elif tok.startswith("^{"):
            tok, base = tok[2:-1], 30000
        r = par.add_run()
        r.text = tok
        r.font.size = Pt(size)
        r.font.bold = b
        if color is not None:
            r.font.color.rgb = color
        if base:
            r.font._element.set("baseline", str(base))


def set_title(slide, text):
    t = slide.shapes.title
    t.text_frame.clear()
    add_runs(t.text_frame.paragraphs[0], text, 30, None, bold=True)   # colour from the template


def text_box(slide, x, y, w, h, items, size=18, gap=8, color=INK):
    """items: list of str (bullet) or ('h', str) heading or ('p', str) plain paragraph."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    first = True
    for it in items:
        kind, txt = (it if isinstance(it, tuple) else ("b", it))
        par = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        par.space_after = Pt(gap)
        if kind == "b":
            add_runs(par, "•  ", size, ACCENT, bold=True)
            add_runs(par, txt, size, color)
        elif kind == "h":
            add_runs(par, txt, size + 2, ACCENT, bold=True)
        else:
            add_runs(par, txt, size, color)
    return tb


def picture(slide, name, x, y, w=None, h=None):
    """Place a figure scaled to fit inside the w x h box, centred in it."""
    path = os.path.join(FIG, name)
    iw, ih = Image.open(path).size
    s = min(w / iw, h / ih)
    pw, ph = int(iw * s), int(ih * s)
    return slide.shapes.add_picture(path, x + (w - pw) // 2, y + (h - ph) // 2, pw, ph)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def caption(slide, x, y, w, text, size=14):
    text_box(slide, x, y, w, Inches(0.4), [("p", text)], size=size, gap=0, color=MUTED)


# ------------------------------------------------------------------------------------------------ build
prs = Presentation(TEMPLATE)
blank = next(l for l in prs.slide_layouts if l.name == "Blank")
W = R - L

# 1 title ------------------------------------------------------------------------------------------
s = prs.slides[0]
tf = s.shapes.title.text_frame
tf.clear()
add_runs(tf.paragraphs[0], "Automated reaction-network screening with a machine-learned potential: "
                           "CO_{2} hydrogenation to C1 products on Cu(111)", 34, INK, bold=True)
sub = [sh for sh in s.placeholders if sh.placeholder_format.idx == 1][0]
sub.text_frame.clear()
add_runs(sub.text_frame.paragraphs[0], "Mohammad Taqi Ahsan, Aditya Mohan", 22, INK)
add_runs(sub.text_frame.add_paragraph(), "Supervisor: Dr. Rachit Khare", 20, MUTED)
add_runs(sub.text_frame.add_paragraph(), "ACOD310 Mini Project · End-term presentation · 11 December 2026", 16, MUTED)
notes(s, "Good morning. We are Taqi and Aditya, working with Dr. Rachit Khare. Our project automates the "
         "calculation of a whole catalytic reaction network on a metal surface with a machine-learned potential, "
         "and we show it for CO2 hydrogenation on copper.")

# 2 outline (template text box kept) ---------------------------------------------------------------
notes(prs.slides[1], "The talk follows the four required parts: problem and literature, method, results, "
                     "and analysis with limitations.")

# 3 problem (re-use the template's third slide) -----------------------------------------------------
s = prs.slides[2]
set_title(s, "Problem statement")
text_box(s, L, TOP, Inches(7.3), BOTTOM - TOP, [
    ("h", "Why it matters"),
    "CO_{2} + H_{2} over a metal catalyst can give CO, formic acid, formaldehyde, methanol or methane.",
    "The metal surface decides **which** product forms: this selectivity is what we want to predict.",
    ("h", "Why it is hard"),
    "A prediction needs the energy of every intermediate on every site and the barrier of every step.",
    "With DFT each calculation takes hours to days, so most studies take one surface and a few steps.",
], size=19)
text_box(s, Inches(8.0), TOP + Inches(0.3), Inches(4.9), Inches(4.2), [
    ("h", "Our question"),
    ("p", "Can a machine-learned potential make the **whole** reaction network on a surface (every "
          "intermediate, every site, every barrier) cheap enough to automate?"),
    ("p", ""),
    ("p", "And does the answer make chemical sense?"),
], size=20)
notes(s, "CO2 hydrogenation can go to several C1 products, and which one you get depends on the metal surface. "
         "To predict it from first principles you need many energies and barriers, and with DFT that is too slow "
         "to do systematically. So our question is whether a machine-learned potential makes the full network "
         "cheap enough to automate, and whether the result is chemically sensible.")

# 4 literature ------------------------------------------------------------------------------------
s = prs.slides.add_slide(blank)
set_title(s, "Literature review: what we build on")
text_box(s, L, TOP, W, BOTTOM - TOP, [
    "**OC20 dataset**: about 1.3 million DFT relaxations of adsorbates on catalyst surfaces "
    "(Chanussot et al., ACS Catal. 2021).",
    "**UMA**: Meta's universal machine-learned potential trained on it; DFT-like energies and forces "
    "in milliseconds (Wood et al., arXiv 2025). We use uma-s-1p1.",
    "**Climbing-image NEB**: finds the minimum-energy path and the transition state between two states "
    "(Henkelman, Uberuaga & Jónsson, J. Chem. Phys. 2000).",
    "**CO**_{2}** hydrogenation on Cu**: DFT shows the formate (HCOO*) route leads to methanol and the "
    "carboxyl (COOH*) route to CO (Grabow & Mavrikakis, ACS Catal. 2011).",
    "**BEP / scaling relations**: barriers estimated from reaction energies (Nørskov et al., J. Catal. 2002). "
    "Used at our midterm; now replaced by explicit NEB barriers.",
    "**Energetic span**: ranks routes by the largest climb from an intermediate to a later transition state "
    "(Kozuch & Shaik, Acc. Chem. Res. 2011).",
], size=18, gap=10)
notes(s, "We build on the Open Catalyst dataset and Meta's UMA model trained on it, which gives near-DFT energies "
         "very fast. Barriers come from the climbing-image nudged elastic band method. For copper, earlier DFT work "
         "says the formate route is the main one. At the midterm we used BEP relations to guess barriers; now every "
         "barrier is computed. Routes are ranked with the energetic span model.")

# 5 methodology: pipeline -------------------------------------------------------------------------
s = prs.slides.add_slide(blank)
set_title(s, "Methodology: one pipeline, any surface, any network")
pic = picture(s, "pipeline.png", L, TOP, W, Inches(3.4))
text_box(s, L, TOP + Inches(3.55), W, Inches(1.9), [
    "The reaction network is a plain list of steps in a JSON file. CO_{2} → C1 is our example; "
    "another network plugs in without code changes.",
    "Each stage writes its own files and resumes after a crash; runs start from the app and keep going "
    "in the background.",
], size=18)
notes(s, "The pipeline has four stages. It builds the surface, places every intermediate on every distinct site, "
         "runs NEB for every step, and turns barriers into rates and a product ranking. The important point is that "
         "the network is just data: a list of steps in a JSON file, so the same code runs any network.")

# 6 methodology: details --------------------------------------------------------------------------
s = prs.slides.add_slide(blank)
set_title(s, "Methodology: equations and settings")
text_box(s, L, TOP, Inches(6.1), BOTTOM - TOP, [
    ("h", "Equations"),
    "E_{ads} = E(slab+X) − E(slab) − Σ n_{i} μ_{i}",
    "E_{a} = max(E_{a}^{NEB}, ΔE, 0)",
    "k = (k_{B}T / h) · exp(−E_{a} / k_{B}T)   (transition-state theory)",
    "Route ranking: energetic span δE; relative rate ∝ exp(−δE / k_{B}T), scaled to sum to 1",
], size=18, gap=10)
text_box(s, Inches(6.8), TOP, Inches(6.1), BOTTOM - TOP, [
    ("h", "Settings"),
    "Cu(111), 3×3 cell, 4 layers (36 atoms), bottom 2 layers fixed, 12 Å vacuum",
    "17 species, each relaxed on every distinct site: 68 relaxations",
    "NEB: 3 start configurations per step, 7 images, IDPP path, FIRE then climbing image, "
    "f_{max} 0.1 eV/Å; lowest barrier kept",
    "16 surface steps → 48 bands",
    "573 K (300 °C), 1 bar",
], size=18, gap=10)
notes(s, "Adsorption energies are referenced to gas-phase atoms. The barrier is the NEB barrier, but never below "
         "the reaction energy or zero. Rate constants come from transition-state theory at 573 K. For each step we "
         "try three start configurations, with the co-adsorbate on different nearby sites, and keep the lowest "
         "barrier.")

# 7 results: heat map tool ------------------------------------------------------------------------
s = prs.slides.add_slide(blank)
set_title(s, "Results: how one swapped atom changes binding")
picture(s, "heatmap_compare.png", L, TOP, W, Inches(3.15))
picture(s, "fe_cluster_diff.png", L, TOP + Inches(3.25), Inches(3.4), Inches(2.3))
text_box(s, Inches(4.1), TOP + Inches(3.3), Inches(8.8), Inches(2.3), [
    "Click a surface atom, choose a new element; only points within 5 Å of the change are recomputed "
    "(about a minute).",
    "Each map: 8×8 grid + every high-symmetry site = 214 constrained UMA relaxations, periodic spline.",
    "Six Cu → Fe (left): *H binds up to 0.6 eV more strongly over the Fe ring.",
], size=17, gap=8)
notes(s, "This is the heat-map tool. Top: hydrogen binding on pure copper, then with one copper replaced by nickel, "
         "and the difference. The nickel creates a strong-binding spot. Bottom left: six iron atoms; hydrogen binds "
         "much more strongly around them. Only the region near the change is recomputed, so a new map is quick.")

# 8 results: network ------------------------------------------------------------------------------
s = prs.slides.add_slide(blank)
set_title(s, "Results: the CO_{2} → C1 network on Cu(111)")
picture(s, "network_diagram_Cu111.png", L, TOP - Inches(0.1), Inches(5.6), BOTTOM - TOP + Inches(0.2))
text_box(s, Inches(6.3), TOP + Inches(0.2), Inches(6.6), BOTTOM - TOP, [
    "16 surface steps (R1–R16), 2 adsorption (A) and 6 desorption (D) steps; 17 intermediates.",
    "Every arrow shows its forward barrier from NEB (eV).",
    "Green < 0.5 eV, orange 0.5–1.0 eV, red > 1.0 eV; dashed = NEB not fully converged.",
    "Two entry routes from CO_{2}*: formate (HCOO*) and carboxyl (COOH*).",
    "Products: CO, HCOOH, H_{2}CO, CH_{3}OH, CH_{4}; O and OH leave as water.",
], size=18, gap=10)
notes(s, "This is the full network we computed on copper. CO2 adsorbs, then hydrogen adds either to the carbon, "
         "giving formate, or to an oxygen, giving carboxyl. From there the steps lead to the five C1 products. "
         "The colour shows the barrier, and dashed arrows are steps whose NEB did not fully converge.")

# 9 results: barriers -----------------------------------------------------------------------------
s = prs.slides.add_slide(blank)
set_title(s, "Results: barrier of every surface step")
picture(s, "barriers_Cu111.png", L, TOP, W, Inches(4.6))
caption(s, L, TOP + Inches(4.7), W, "Bars: forward barrier E_{a} (lowest of 3 NEB configurations). "
        "Dashes: reaction energy ΔE. Hatched: NEB not fully converged (R2, R3, R7, R13).", size=15)
notes(s, "Here are all sixteen barriers. Most hydrogenation steps after the first are low. The high ones are R3, "
         "the carboxyl route, R13, breaking the C-O bond of methoxy, and R15, adding hydrogen to atomic oxygen. "
         "Four steps did not fully converge, so those barriers are upper estimates.")

# 10 results: products ----------------------------------------------------------------------------
s = prs.slides.add_slide(blank)
set_title(s, "Results: predicted products at 573 K")
picture(s, "products_Cu111.png", L, TOP, W, Inches(3.5))
text_box(s, L, TOP + Inches(3.6), W, Inches(2.0), [
    "**Formate route wins**: CO_{2}* + H* → HCOO* (0.91 eV) is easier than → COOH* (1.28 eV), "
    "as in DFT studies of Cu.",
    "**Ranking**: HCOOH 70.9 % ≈ H_{2}CO 28.3 % > CH_{3}OH 0.8 % ≫ CO (3×10^{−4}) ≫ CH_{4} (3×10^{−14}).",
    "**Methane is blocked** by C–O scission of H_{3}CO* (R13, 2.43 eV): Cu does not make methane.",
    "**Cost**: ≈2.3 h per surface on a laptop GPU (RTX 4060): 0.2 h for 68 relaxations, 2.0 h for 48 NEB bands.",
], size=17, gap=7)
notes(s, "Combining the barriers along each route gives the energetic span. The fastest routes go to formic acid and "
         "formaldehyde, with methanol next. CO and especially methane are much slower; methane needs the C-O bond "
         "to break, which costs 2.4 eV. The whole network on one surface took about 2.3 hours on a laptop GPU.")

# 11 analysis and limitations ---------------------------------------------------------------------
s = prs.slides.add_slide(blank)
set_title(s, "Analysis and limitations")
text_box(s, L, TOP, W, BOTTOM - TOP, [
    "**A ranking, not rates.** The energetic span ignores coverages and gas pressures; a microkinetic "
    "model is the next step.",
    "**Experiment on Cu** gives methanol and CO (reverse water-gas shift), not free formic acid, so "
    "absolute selectivities should not be read from this.",
    "**Convergence**: 4 of 16 steps (R2, R3, R7, R13) did not fully converge; their barriers are upper estimates.",
    "**Transition states**: no vibrational check, no zero-point energy or entropy.",
    "**Missing steps** that could open new routes (direct CO_{2} dissociation, H_{2}COO*, COH*) are "
    "listed for our supervisor's review.",
    "**One ML potential** (UMA small); not yet checked against DFT for these barriers.",
], size=19, gap=12)
notes(s, "The result is a ranking, not a rate: there is no coverage or pressure dependence yet. The formate route "
         "agrees with the literature, but experiments on copper give methanol and CO, so the absolute shares should "
         "not be over-read. Some NEBs did not converge, we have no vibrational analysis, and a few possible steps "
         "are not in the network yet; we documented these for review.")

# 12 next steps -----------------------------------------------------------------------------------
s = prs.slides.add_slide(blank)
set_title(s, "Next steps")
text_box(s, L, TOP, Inches(8.4), BOTTOM - TOP, [
    "Run the same network on **Ni, Fe, Co (and Zn)** on the HPC and compare with known selectivity "
    "(Ni → methane, Cu → oxygenates).",
    "Keep **every configuration**, not only the lowest barrier, and average over sites.",
    "**Alloys and nanoparticles**: many random surface arrangements and particle sizes "
    "(terraces + edges), then a site-weighted rate.",
    "Compare a **small vs a larger ML potential**: how much do the predictions change?",
], size=19, gap=14)
text_box(s, Inches(8.9), TOP + Inches(1.2), Inches(4.2), Inches(2.6), [
    ("h", "Thank you"),
    ("p", "Questions welcome."),
    ("p", ""),
    ("p", "Code: github.com/MdTaqiAhsan/CO2RR"),
], size=16, color=MUTED)
notes(s, "Next we run the same network on nickel, iron and cobalt and check against known selectivity; nickel "
         "should make methane. Then we keep all configurations, move to alloys and nanoparticles with many random "
         "arrangements, and compare a small and a larger ML potential. Thank you; we are happy to take questions.")

prs.save(OUT)
print("wrote", OUT, "with", len(prs.slides), "slides")
