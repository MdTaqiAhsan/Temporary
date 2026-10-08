"""
app.py - interactive front end for the CO2RR screening pipeline.

    streamlit run app.py

Inputs : material (element / MP formula / MP id / CIF), facet, termination, site types,
         intermediates, adsorbate orientation, ML backend, slab + relaxation settings, BEP parameters
Outputs: adsorption energies per site, BEP activation energies + rate constants, energy diagrams,
         3D structures, downloadable JSON/CSV
"""

import importlib.util
import json
import os
import tempfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ase.data import covalent_radii
from ase.data.colors import jmol_colors

import kinetics
from adsorption_pipeline import (INTERMEDIATES, SITE_TYPES, compute_adsorption_energy, load_calculator,
                                 mp_api_key)

st.set_page_config(page_title="CO₂RR Catalyst Screener", page_icon="⚗️", layout="wide")

ACCENT = "#0f766e"
KIND_COLORS = {"surface": "#0f766e", "adsorption": "#6366f1", "desorption": "#f59e0b"}
METALS = ["Cu", "Ag", "Au", "Ni", "Pd", "Pt", "Rh", "Ir", "Ru", "Os", "Co", "Fe", "Zn", "Al"]
EMT_ELEMENTS = {"Al", "Cu", "Ag", "Au", "Ni", "Pd", "Pt"}
FACETS = ["111", "100", "110", "211", "311", "210", "Custom"]
MODELS = {"UMA small (uma-s-1p1, fast)": ("uma", "uma-s-1p1"),
          "UMA medium (uma-m-1p1, accurate)": ("uma", "uma-m-1p1"),
          "EMT (offline debugging only)": ("emt", "emt")}
PRETTY = {"H": "*H", "OH": "*OH", "CO": "*CO", "CHO": "*CHO", "COOH": "*COOH", "CO2": "*CO₂"}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 2rem; max-width: 1400px; }
.hero { background: linear-gradient(120deg, #0f766e 0%, #155e75 55%, #312e81 100%);
        color: white; padding: 1.6rem 2rem; border-radius: 18px; margin-bottom: 1.2rem; }
.hero h1 { color: white; margin: 0; font-weight: 800; font-size: 2.1rem; }
.hero p { margin: .35rem 0 0; opacity: .88; }
.chip { display: inline-block; padding: .18rem .65rem; border-radius: 999px; margin: .15rem .3rem .15rem 0;
        font-size: .8rem; font-weight: 600; }
.ok { background: #dcfce7; color: #166534; } .bad { background: #fee2e2; color: #991b1b; }
.warn { background: #fef3c7; color: #92400e; }
div[data-testid="stMetric"] { background: rgba(15,118,110,.06); border: 1px solid rgba(15,118,110,.18);
        border-radius: 14px; padding: .8rem 1rem; }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- environment
def _has(mod):
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


@st.cache_data(ttl=60)
def environment():
    hf = False
    if _has("huggingface_hub"):
        try:
            from huggingface_hub import get_token
            hf = bool(get_token())
        except Exception:
            pass
    return {"pymatgen": _has("pymatgen"), "ase": _has("ase"), "mp-api": _has("mp_api"),
            "MP_API_KEY": bool(mp_api_key()), "fairchem (UMA)": _has("fairchem"),
            "Hugging Face login": hf}


@st.cache_resource(show_spinner="Loading ML potential…")
def get_calculator(backend, model, device):
    return load_calculator(model, device or None, backend)


# --------------------------------------------------------------------------- plotting
def _rgb(n):
    r, g, b = (np.array(jmol_colors[n]) * 255).astype(int)
    return f"rgb({r},{g},{b})"


def atoms_figure(atoms, height=520):
    pos, nums, tags = atoms.positions, atoms.numbers, atoms.get_tags()
    fig = go.Figure()
    for is_ads in (False, True):
        m = (tags == 2) if is_ads else (tags != 2)
        if not m.any():
            continue
        fig.add_trace(go.Scatter3d(
            x=pos[m, 0], y=pos[m, 1], z=pos[m, 2], mode="markers",
            name="adsorbate" if is_ads else "slab",
            text=[f"{atoms[i].symbol} #{i}" for i in np.where(m)[0]], hoverinfo="text",
            marker=dict(size=covalent_radii[nums[m]] * (16 if is_ads else 14),
                        color=[_rgb(n) for n in nums[m]], opacity=1.0 if is_ads else 0.92,
                        line=dict(width=1, color="#1f2937"))))
    a, b = atoms.cell[0], atoms.cell[1]
    z0 = pos[tags != 2, 2].min() if (tags != 2).any() else 0
    corners = np.array([[0, 0, 0], a, a + b, b, [0, 0, 0]]) + [0, 0, z0]
    fig.add_trace(go.Scatter3d(x=corners[:, 0], y=corners[:, 1], z=corners[:, 2], mode="lines",
                               line=dict(color="#94a3b8", width=3, dash="dash"), name="cell (a, b)",
                               hoverinfo="skip"))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h"),
                      scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False,
                                 zaxis_visible=False, camera=dict(eye=dict(x=0.0, y=-1.4, z=1.3))))
    return fig


def profile_figure(rows):
    fig = go.Figure()
    colors = {"CO product": "#f59e0b", "CH4 route (to *CHO)": "#0f766e"}
    for pw, color in colors.items():
        pts, stop = kinetics.energy_profile(rows, pw)
        xs, ys = [], []
        for i, (lab, E, ts) in enumerate(pts):
            x0 = 2 * i
            if i > 0:  # barrier hump from previous level to this one
                Ep, xp = pts[i - 1][1], 2 * (i - 1) + 0.8
                t = np.linspace(0, 1, 30)
                peak = max(ts, Ep, E)
                xs += list(xp + t * (x0 - xp))
                ys += list((1 - t) ** 2 * Ep + 2 * t * (1 - t) * (2 * peak - 0.5 * (Ep + E)) + t ** 2 * E)
            xs += [x0, x0 + 0.8]
            ys += [E, E]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=pw, line=dict(color=color, width=3)))
        fig.add_trace(go.Scatter(x=[2 * i + 0.4 for i in range(len(pts))], y=[p[1] for p in pts],
                                 mode="text", text=[p[0] for p in pts], textposition="top center",
                                 showlegend=False, textfont=dict(color=color, size=11)))
        if stop:
            fig.add_annotation(x=2 * len(pts) - 1, y=pts[-1][1], text=f"{pw}: stops at {stop} (missing E_ads)",
                               showarrow=False, font=dict(color=color))
    fig.add_hline(y=0, line=dict(color="#cbd5e1", dash="dot"))
    fig.update_layout(height=430, template="plotly_white", yaxis_title="Energy (eV)",
                      xaxis=dict(showticklabels=False, title="reaction coordinate"),
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.08))
    return fig


# --------------------------------------------------------------------------- header
st.markdown("""<div class="hero"><h1>⚗️ CO₂RR Catalyst Screener</h1>
<p>Surface + facet + site + intermediate &rarr; adsorption energies (OCP / UMA) &rarr;
BEP activation energies for the C1 pathway (CO vs CH₄) · Dr. Rachit Khare mini project</p></div>""",
            unsafe_allow_html=True)

env = environment()
st.markdown("".join(f'<span class="chip {"ok" if v else "bad"}">{"✓" if v else "✗"} {k}</span>'
                    for k, v in env.items()), unsafe_allow_html=True)
if not env["fairchem (UMA)"]:
    st.caption("UMA isn't installed here, so only the EMT debug backend can run on this machine. "
               "Install with `pip install fairchem-core` + `huggingface-cli login` (UMA weights are gated), "
               "or run on the cluster.")

# --------------------------------------------------------------------------- sidebar inputs
sb = st.sidebar
sb.header("1 · Material")
src = sb.radio("Bulk source", ["Element", "MP formula", "MP id", "Upload CIF/POSCAR"], horizontal=True,
               help="Element works offline (ASE reference lattice). MP formula / id need mp-api + an API key.")
metal = mp_id = bulk_file = None
if src == "Element":
    pick = sb.selectbox("Metal", METALS + ["Other…"])
    metal = sb.text_input("Element symbol", "Fe") if pick == "Other…" else pick
elif src == "MP formula":
    metal = sb.text_input("Formula (most stable polymorph)", "CuPd")
elif src == "MP id":
    mp_id = sb.text_input("Materials Project id", "mp-30")
else:
    up = sb.file_uploader("Bulk structure", type=["cif", "vasp", "poscar", "txt"])
    if up:
        tmp = os.path.join(tempfile.gettempdir(), "co2rr_uploads")
        os.makedirs(tmp, exist_ok=True)
        bulk_file = os.path.join(tmp, up.name)
        with open(bulk_file, "wb") as f:
            f.write(up.getbuffer())
if src in ("MP formula", "MP id"):
    key = sb.text_input("MP API key", type="password", value=mp_api_key() or "")
    if key:
        os.environ["MP_API_KEY"] = key

sb.header("2 · Surface")
fc = sb.selectbox("Facet (Miller index)", FACETS)
facet = sb.text_input("h,k,l", "1,0,2") if fc == "Custom" else fc
c1, c2 = sb.columns(2)
termination = c1.number_input("Termination", 0, 20, 0, help="Alloys / low-symmetry facets can have several")
sites = sb.multiselect("Site types", list(SITE_TYPES), default=list(SITE_TYPES))

sb.header("3 · Adsorbates")
intermediates = sb.multiselect("Intermediates", list(INTERMEDIATES), default=list(INTERMEDIATES),
                               format_func=lambda n: PRETTY.get(n, n))
sb.caption("Orientation of the adsorbate before relaxation")
rotation = sb.slider("Rotation about surface normal (°)", 0, 360, 0, 15)
tilt = sb.slider("Tilt from normal (°)", 0, 90, 0, 5)

sb.header("4 · Model")
model_label = sb.selectbox("ML potential", list(MODELS), index=0 if env["fairchem (UMA)"] else 2)
backend, model = MODELS[model_label]
device = sb.selectbox("Device", ["auto", "cpu", "cuda"])
references = sb.radio("Gas references", ["oc20", "calculator"], horizontal=True,
                      index=0 if backend == "uma" else 1,
                      help="oc20 = tabulated OC20 RPBE values (use with UMA). calculator = relax H2/H2O/CO "
                           "with the chosen model (required for EMT).")

with sb.expander("Slab & relaxation settings"):
    thickness = st.number_input("Min slab thickness (Å)", 4.0, 30.0, 8.0, 1.0)
    vacuum = st.number_input("Vacuum (Å)", 8.0, 40.0, 15.0, 1.0)
    min_ab = st.number_input("Min in-plane size (Å)", 4.0, 20.0, 8.0, 0.5)
    height = st.number_input("Initial adsorbate height (Å)", 1.0, 3.5, 1.8, 0.1)
    fmax = st.number_input("fmax (eV/Å)", 0.01, 0.5, 0.05, 0.01)
    steps = st.number_input("Max optimizer steps", 10, 2000, 300, 10)
    max_sites = st.number_input("Max sites (0 = all)", 0, 50, 0)
    outdir = st.text_input("Output folder", "results")

sb.header("5 · Conditions")
T_C = sb.number_input("Temperature (°C)", 0.0, 1000.0, 300.0, 10.0)
co2_gas = sb.number_input("E[CO₂(g)] on the reference scale (eV)", -2.0, 1.0, kinetics.CO2_GAS_DEFAULT, 0.01,
                          help="= −ΔE(CO₂ + H₂ → CO + H₂O). Default: experimental RWGS ΔH = +0.43 eV.")

# --------------------------------------------------------------------------- run
warn = []
if backend == "uma" and not env["fairchem (UMA)"]:
    warn.append("UMA selected but fairchem isn't installed — switch to EMT or install fairchem-core.")
if backend == "emt":
    el = metal if src == "Element" else None
    if el and el not in EMT_ELEMENTS:
        warn.append(f"EMT only knows {', '.join(sorted(EMT_ELEMENTS))} (+H, C, N, O) — {el} will fail.")
    if references != "calculator":
        warn.append("EMT with OC20 references gives nonsense (~+15 eV). Use 'calculator' references.")
if src == "Upload CIF/POSCAR" and not bulk_file:
    warn.append("Upload a bulk structure file.")
if not intermediates or not sites:
    warn.append("Pick at least one intermediate and one site type.")
for w in warn:
    st.warning(w)


def cfg(dry):
    return dict(metal=metal, mp_id=mp_id, bulk_file=bulk_file, facet=facet, termination=int(termination),
                site=sites, intermediates=intermediates, model=model, backend=backend,
                device=None if device == "auto" else device, thickness=thickness, vacuum=vacuum,
                min_ab=min_ab, height=height, fmax=fmax, steps=int(steps),
                max_sites=int(max_sites) or None, outdir=outdir, dry_run=dry, rotation=float(rotation),
                tilt=float(tilt), references=references)


b1, b2, _ = st.columns([1, 1, 3])
preview = b1.button("👁 Preview structures", width="stretch", disabled=bool(warn and not sites))
go_run = b2.button("🚀 Run relaxations", type="primary", width="stretch", disabled=bool(warn))

if preview or go_run:
    lines = []
    with st.status("Building surface…" if preview else "Running pipeline…", expanded=True) as status:
        box = st.empty()

        def log(msg):
            lines.append(str(msg))
            box.code("\n".join(lines[-30:]), language=None)

        try:
            kw = cfg(dry=preview)
            if go_run:
                kw["calc"] = get_calculator(backend, model, kw["device"])
            out = compute_adsorption_energy(log=log, **kw)
            out["log"] = "\n".join(lines)
            st.session_state["preview" if preview else "result"] = out
            if go_run:
                st.session_state["e_ads"] = {k: v["E_ads"] for k, v in out["best"].items()}
            status.update(label="Done ✓", state="complete", expanded=False)
        except Exception as exc:
            status.update(label="Failed", state="error", expanded=True)
            st.exception(exc)

result = st.session_state.get("result")
prev = st.session_state.get("preview")

tab_ea, tab_ads, tab_struct, tab_bep, tab_log = st.tabs(
    ["⚡ Activation energies", "📊 Adsorption energies", "🧊 Structures", "🔧 BEP parameters", "📜 Log & files"])

# --------------------------------------------------------------------------- BEP params (editable)
if "bep" not in st.session_state:
    st.session_state["bep"] = kinetics.default_bep()
with tab_bep:
    st.markdown("**Ea = α·ΔE + β**, clipped so that `max(0, ΔE) ≤ Ea`. Adsorption is non-activated; "
                "desorption barrier = its reaction energy.")
    st.info("Defaults are generic placeholders for late transition metals, **not fitted**. Replace them with "
            "literature or DFT-fitted BEP relations before reporting numbers.")
    bep_df = pd.DataFrame([dict(step=k, reaction=v[0], kind=v[5], alpha=st.session_state["bep"][k]["alpha"],
                                beta=st.session_state["bep"][k]["beta"]) for k, v in kinetics.STEPS.items()])
    edited = st.data_editor(bep_df, disabled=["step", "reaction", "kind"], hide_index=True,
                            width="stretch", key="bep_editor")
    if st.button("Reset to defaults"):
        st.session_state["bep"] = kinetics.default_bep()
        st.rerun()
    bep = {r.step: dict(alpha=float(r.alpha), beta=float(r.beta)) for r in edited.itertuples()}

# --------------------------------------------------------------------------- activation energies
with tab_ea:
    st.markdown("Adsorption energies feeding the BEP model: filled from the lowest valid site of your last run. "
                "**You can also type values in directly** (e.g. from literature) without running anything.")
    e_prev = st.session_state.get("e_ads", {})
    e_df = pd.DataFrame([dict(intermediate=PRETTY[n], name=n, E_ads=e_prev.get(n)) for n in INTERMEDIATES])
    e_edit = st.data_editor(e_df, hide_index=True, disabled=["intermediate"], column_order=["intermediate", "E_ads"],
                            column_config={"E_ads": st.column_config.NumberColumn("E_ads (eV)", format="%.3f")},
                            key=f"eads_{id(result)}")
    e_ads = {r.name: float(r.E_ads) for r in e_edit.itertuples() if pd.notna(r.E_ads)}
    if result:
        no_valid = sorted({r["intermediate"] for r in result["results"]} - set(result["best"]))
        if no_valid:
            st.caption("No valid site (every placement flagged or unconverged): "
                       + ", ".join(PRETTY[n] for n in no_valid)
                       + ". Check the Adsorption tab, try another orientation, or enter a value by hand.")

    T = T_C + 273.15
    rows = kinetics.activation_table(e_ads, bep, co2_gas, T)
    df = pd.DataFrame(rows)
    ready = df.dropna(subset=["Ea"])
    if ready.empty:
        st.info("Run relaxations or enter adsorption energies above to see activation energies.")
    else:
        by = {r["step"]: r for r in rows}
        m = st.columns(4)
        rls = ready.loc[ready.Ea.idxmax()]
        m[0].metric("Highest barrier", f"{rls.Ea:.2f} eV", rls.step + " · " + rls.reaction, delta_color="off")
        for col, key, lab in ((m[1], "R5", "CO desorption Ea"), (m[2], "R6", "CO hydrogenation Ea")):
            col.metric(lab, "—" if by[key]["Ea"] is None else f"{by[key]['Ea']:.2f} eV")
        if by["R5"]["Ea"] is not None and by["R6"]["Ea"] is not None:
            d = by["R5"]["Ea"] - by["R6"]["Ea"]
            m[3].metric("Ea(desorb) − Ea(hydrogenate)", f"{d:+.2f} eV",
                        "leans CH₄" if d > 0 else "leans CO", delta_color="normal" if d > 0 else "inverse")

        c1, c2 = st.columns([1.1, 1])
        with c1:
            show = df[["step", "reaction", "dE", "Ea", "Ea_rev", "k_fwd", "missing"]].rename(columns={
                "dE": "ΔE (eV)", "Ea": "Ea (eV)", "Ea_rev": "Ea rev (eV)", "k_fwd": f"k fwd @ {T:.0f} K (s⁻¹)",
                "missing": "needs"})
            st.dataframe(show.style.format({"ΔE (eV)": "{:+.3f}", "Ea (eV)": "{:.3f}", "Ea rev (eV)": "{:.3f}",
                                            f"k fwd @ {T:.0f} K (s⁻¹)": "{:.2e}"}, na_rep="—")
                         .background_gradient(subset=["Ea (eV)"], cmap="YlOrRd"),
                         hide_index=True, width="stretch")
        with c2:
            fig = go.Figure(go.Bar(x=ready.Ea, y=ready.step + "  " + ready.reaction, orientation="h",
                                   marker_color=[KIND_COLORS[k] for k in ready.kind],
                                   text=[f"{v:.2f}" for v in ready.Ea], textposition="outside"))
            fig.update_layout(template="plotly_white", height=330, xaxis_title="Ea (eV)",
                              yaxis=dict(autorange="reversed"), margin=dict(l=10, r=30, t=10, b=10))
            st.plotly_chart(fig, width="stretch")
        st.subheader("Energy landscape")
        st.plotly_chart(profile_figure(rows), width="stretch")
        st.download_button("⬇ Activation energies (CSV)", df.to_csv(index=False), "activation_energies.csv")
        st.caption("Next stage: feed these Ea into steady-state microkinetic ODEs for coverages and S(CO) vs S(CH₄).")

# --------------------------------------------------------------------------- adsorption energies
with tab_ads:
    if not result:
        st.info("No relaxation run yet. Use **Preview** to check the slab, then **Run relaxations**.")
    else:
        meta = result["meta"]
        m = st.columns(4)
        m[0].metric("Surface", f"{meta['material']}({meta['facet']})", meta["source"], delta_color="off")
        m[1].metric("Slab atoms", meta["n_slab_atoms"])
        m[2].metric("Termination", f"{meta['termination']} / {meta['n_terminations'] - 1}")
        m[3].metric("Model", meta["model"], meta["backend"], delta_color="off")
        if meta["backend"] == "emt":
            st.warning("EMT numbers are for testing the pipeline only — not physical.")
        res = pd.DataFrame(result["results"])
        res["flags"] = res["flags"].apply(lambda f: ", ".join(f) if f else "")
        res["site_type"] = res["site"].str.split("_").str[0]
        fig = go.Figure()
        for st_type, color in zip(SITE_TYPES, ["#0f766e", "#6366f1", "#f59e0b"]):
            sub = res[res.site_type == st_type]
            if len(sub):
                fig.add_trace(go.Bar(x=sub.intermediate.map(PRETTY) + " · " + sub.site, y=sub.E_ads,
                                     name=st_type, marker_color=color,
                                     marker_pattern_shape=["x" if f else "" for f in sub["flags"]]))
        fig.update_layout(template="plotly_white", height=380, yaxis_title="E_ads (eV)",
                          margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
        st.caption("Hatched bars = flagged (desorbed / dissociated / sank) — excluded from 'best'.")
        st.dataframe(res[["intermediate", "site", "E_ads", "E_system", "converged", "steps", "flags"]]
                     .style.format({"E_ads": "{:+.3f}", "E_system": "{:.3f}"}),
                     hide_index=True, width="stretch")
        st.download_button("⬇ All sites (CSV)", res.to_csv(index=False), "adsorption_energies.csv")

# --------------------------------------------------------------------------- structures
with tab_struct:
    src_out = result if result else prev
    if not src_out:
        st.info("Click **Preview structures** to build the slab and see every adsorption placement.")
    else:
        if prev and result:
            which = st.radio("Show", ["Relaxed (last run)", "Initial (preview)"], horizontal=True)
            src_out = result if which.startswith("Relaxed") else prev
        structs = src_out["structures"]
        n_place = len(structs) - 1
        st.caption(f"{n_place} adsorbate placement(s) → {n_place + 1} relaxations for a full run.")
        name = st.selectbox("Structure", list(structs), format_func=lambda k: "clean slab" if k == "slab" else k)
        st.plotly_chart(atoms_figure(structs[name]), width="stretch")
        png = os.path.join(src_out["run_dir"], "sites_topview.png")
        if os.path.exists(png):
            with st.expander("Top view with all adsorption sites (pymatgen)"):
                st.image(png, width=420)

# --------------------------------------------------------------------------- log
with tab_log:
    for lab, o in (("Last run", result), ("Last preview", prev)):
        if o:
            st.markdown(f"**{lab}** → `{os.path.abspath(o['run_dir'])}`")
            st.code(o.get("log", ""), language=None)
    if result:
        st.download_button("⬇ results.json", json.dumps(
            {k: result[k] for k in ("meta", "results", "best")}, indent=2, default=str), "results.json")
