"""Reaction network: full CO2 -> C1 network on one surface, barriers from UMA NEB (reaction_network.py)."""

import io
import json
import os
import re
import zipfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import reaction_network as rn
from ui.common import (job_just_finished, live_fragment, METALS, PROJECT_DIR, atoms_figure, chip, env_chips, fmt_duration, hero, job_info, launch,
                       model_picker, stop_job, tail)

RUNS_DIR = os.path.join(PROJECT_DIR, "reaction_runs")
PRODUCT_COLORS = {"CO": "#e66101", "HCOOH": "#5e3c99", "H2CO": "#1b9e77", "CH3OH": "#2166ac", "CH4": "#b2182b"}

hero("🕸️ Reaction network (NEB)", "Every elementary step from CO₂ to the C1 products on one surface &rarr; "
     "transition states from nudged-elastic-band runs (several starting configurations, lowest barrier kept) "
     "&rarr; rate constants and the fastest pathway to each product")
env = env_chips()
net = rn.load_network()


def runs():
    if not os.path.isdir(RUNS_DIR):
        return []
    return sorted((d for d in os.listdir(RUNS_DIR) if os.path.exists(os.path.join(RUNS_DIR, d, "config.json"))),
                  key=lambda d: -os.path.getmtime(os.path.join(RUNS_DIR, d, "config.json")))


existing = runs()
if st.query_params.get("run") in existing:
    st.session_state["net_run"] = st.query_params["run"]
mode = st.radio("Run", ["➕ New run"] + existing, horizontal=True,
                index=1 + existing.index(st.session_state["net_run"]) if st.session_state.get("net_run") in existing
                else 0)

surface_steps = [s for s in net["steps"] if s["type"] == "surface"]

if mode == "➕ New run":
    st.image(os.path.join(PROJECT_DIR, "networks", "co2_to_c1_network.png"), width="stretch",
             caption="The network that will be computed (networks/co2_to_c1.json: edit it to add or remove steps)")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Surface**")
        src = st.radio("Material from", ["Element / formula", "MP id"], horizontal=True)
        host = mp_id = None
        if src == "Element / formula":
            host = st.selectbox("Metal", METALS + ["Other…"], index=METALS.index("Cu"))
            if host == "Other…":
                host = st.text_input("Element or MP formula", "CuPd")
        else:
            mp_id = st.text_input("Materials Project id", "mp-30")
        f1, f2 = st.columns(2)
        facet = f1.text_input("Facet", "111")
        termination = f2.number_input("Termination", 0, 10, 0)
        g1, g2 = st.columns(2)
        min_ab = g1.number_input("Min cell size (Å)", 5.0, 15.0, 7.0, 0.5,
                                 help="7 Å gives a 3×3 cell on Cu(111): 36 atoms with 4 layers, fast enough for NEB")
        max_layers = g2.number_input("Layers", 3, 8, 4, help="bottom half fixed")
    with c2:
        st.markdown("**Alloy / dopant (optional)**")
        dopant = st.selectbox("Dopant", ["(none)"] + METALS, index=0)
        dopant = None if dopant == "(none)" else dopant
        pattern = st.radio("Pattern", ["single", "random", "patch"], horizontal=True, disabled=not dopant,
                           help="single = one dopant atom (single-atom alloy) · random = random alloy at the given "
                                "concentration · patch = compact island")
        fraction = st.slider("Concentration in the top layer", 0.0, 1.0, 0.1, 0.05,
                             disabled=not dopant or pattern == "single")
        seed = st.number_input("Random seed", 0, 10_000, 0, disabled=not dopant or pattern != "random")
    with c3:
        st.markdown("**NEB settings**")
        n_configs = st.slider("Starting configurations per step", 1, 8, 3,
                              help="The fragment is moved to this many different neighbouring sites; the lowest "
                                   "barrier is kept")
        n_images = st.slider("Intermediate images", 3, 9, 5)
        neb_fmax = st.select_slider("Force tolerance (eV/Å)", [0.03, 0.05, 0.08, 0.1], value=0.05)
        steps_pick = st.multiselect("Surface steps", [s["id"] for s in surface_steps],
                                    default=[s["id"] for s in surface_steps],
                                    format_func=lambda i: f"{i}: {next(s['label'] for s in surface_steps if s['id'] == i)}")
        T_C = st.number_input("Temperature (°C)", 0.0, 1000.0, 300.0, 10.0)
        backend, model = model_picker(st, env, key="net_model")
    n_neb = len(steps_pick) * n_configs
    n_species = len(net["species"])
    st.markdown(f"{chip(f'{n_species} intermediates', 'idle')} "
                f"{chip(f'{n_neb} NEB runs', 'run')} "
                f"{chip('≈ ' + fmt_duration(n_neb * 120 + 600) + ' on the laptop GPU', 'warn')}",
                unsafe_allow_html=True)
    default = f"{host or mp_id}{facet}" + (f"_{dopant}{pattern}" if dopant else "")
    name = st.text_input("Run name (folder under reaction_runs/)", re.sub(r"[^\w.-]+", "_", default))
    if st.button("🚀 Run the network (background)", type="primary", disabled=not steps_pick):
        out = os.path.join(RUNS_DIR, name)
        if os.path.exists(os.path.join(out, "surface.json")):
            st.error(f"reaction_runs/{name} already exists - pick it above to resume, or choose another name.")
        else:
            rn.write_config(out, dict(host=host, mp_id=mp_id or None, facet=facet, termination=int(termination),
                                      min_ab=min_ab, max_layers=int(max_layers), dopant=dopant,
                                      pattern=pattern if dopant else "none", fraction=fraction, seed=int(seed),
                                      n_configs=n_configs, n_images=n_images, neb_fmax=neb_fmax,
                                      steps=None if len(steps_pick) == len(surface_steps) else steps_pick,
                                      T_K=T_C + 273.15, model={"backend": backend, "name": model, "device": None}))
            launch(["reaction_network.py", "all", out], out)
            st.session_state["net_run"] = name
            st.rerun()
    st.stop()

# --------------------------------------------------------------------------- existing run
out = os.path.join(RUNS_DIR, mode)
st.session_state["net_run"] = mode
cfg = rn.load_config(out)


def read(name):
    p = os.path.join(out, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def progress():
    s = rn.status(out)
    job = job_info(out)
    running = bool(job and job["running"])
    if job_just_finished(out, running):
        st.rerun(scope="app")
    cols = st.columns(4)
    labels = {"surface": "1 · Surface", "species": "2 · Intermediates", "neb": "3 · NEB", "kinetics": "4 · Kinetics"}
    for col, (k, lab) in zip(cols, labels.items()):
        done = s["stages"][k]
        if k == "species" and s["species_total"]:
            txt = f"{s['species_done']}/{s['species_total']}"
        elif k == "neb" and s["neb_total"]:
            txt = f"{s['neb_done']}/{s['neb_total']}"
        else:
            txt = ""
        state = chip("done", "ok") if done and (k != "neb" or s["neb_done"] >= s["neb_total"]) else \
            (chip("running", "run") if running else chip("pending", "idle"))
        col.markdown(f'<div class="stage"><h4>{lab}</h4>{state} <span class="io">{txt}</span></div>',
                     unsafe_allow_html=True)
    if s["neb_total"]:
        left = s["neb_total"] - s["neb_done"]
        st.progress(min(1.0, s["neb_done"] / s["neb_total"]),
                    text=f"NEB configurations {s['neb_done']}/{s['neb_total']}"
                         + (f" · ~{fmt_duration(s['neb_mean_s'])} each · ETA {fmt_duration(left * s['neb_mean_s'])}"
                            if s["neb_mean_s"] and running else ""))
    b1, b2, b3, _ = st.columns([1.2, 1, 1.4, 1.4])
    if running:
        b1.button("⏳ Running…", disabled=True, width="stretch")
        if b2.button("■ Stop", width="stretch"):
            stop_job(out)
            st.rerun()
    else:
        complete = s["stages"]["kinetics"] and s["neb_done"] >= s["neb_total"]
        if b1.button("✓ Complete" if complete else "▶ Run / resume", type="primary", disabled=complete,
                     width="stretch"):
            launch(["reaction_network.py", "all", out], out)
            st.rerun()
        if b2.button("↻ Kinetics", width="stretch", disabled=not s["stages"]["species"],
                     help="Recompute rates, pathways and figures from what is done so far (no model needed)"):
            rn.collect_neb(out, log=lambda *_: None)
            rn.stage_kinetics(out, log=lambda *_: None)
            st.rerun(scope="app")
    if running or os.path.exists(os.path.join(out, "run.log")):
        with st.expander("Live log" if running else "Last log", expanded=running):
            st.code(tail(os.path.join(out, "run.log"), 16) or "(empty)", language=None)


live_fragment(progress, out, 5)
st.caption(f"From a terminal or the HPC: `python reaction_network.py all reaction_runs/{mode}` (resumes) · "
           f"`python reaction_network.py status reaction_runs/{mode}`")

steps = read("steps.csv")
paths = read("pathways.csv")
prof = read("profiles.csv")
species_best = read("species_best.csv")
species_all = read("species.csv")
neb_all = read("neb.csv")

t_net, t_steps, t_paths, t_bands, t_species, t_files = st.tabs(
    ["🕸️ Network", "⚡ Barriers & rates", "📈 Pathways", "🧗 NEB bands", "🧩 Intermediates", "⬇ Files"])

with t_net:
    img = os.path.join(out, "network.png")
    st.image(img if os.path.exists(img) else os.path.join(PROJECT_DIR, "networks", "co2_to_c1_network.png"),
             width="stretch")
    st.caption("Arrow colour and label = forward barrier from NEB (lowest of the configurations tried).")

with t_steps:
    if steps is None:
        st.info("Barriers appear after stage 4 (press ↻ Kinetics for partial results while NEB runs).")
    else:
        surf = steps[steps.type == "surface"].copy()
        surf["order"] = surf.step.str[1:].astype(int)
        surf = surf.sort_values("order")
        fig = go.Figure(go.Bar(x=surf.Ea_fwd, y=surf.step + "  " + surf.reaction, orientation="h",
                               marker_color=["#2166ac" if str(c).lower() == "true" else "#f4a582"
                                             for c in surf.get("neb_converged", [True] * len(surf))],
                               text=[f"{v:.2f}" if not pd.isna(v) else "—" for v in surf.Ea_fwd],
                               textposition="outside",
                               hovertemplate="%{y}<br>Ea %{x:.3f} eV<extra></extra>"))
        fig.update_layout(template="plotly_white", height=34 * len(surf) + 80, xaxis_title="forward barrier Ea (eV)",
                          yaxis=dict(autorange="reversed"), margin=dict(l=10, r=40, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Blue = NEB converged; orange = best available band did not fully converge (treat with care).")
        T = float(cfg.get("T_K", 573.15))
        show = steps[["step", "reaction", "type", "dE", "Ea_neb", "Ea_fwd", "Ea_rev", "k_fwd", "k_rev", "source",
                      "configs_ok", "configs_tried"]].rename(columns={
            "dE": "ΔE (eV)", "Ea_neb": "Ea NEB (eV)", "Ea_fwd": "Ea fwd (eV)", "Ea_rev": "Ea rev (eV)",
            "k_fwd": f"k fwd @{T:.0f} K (1/s)", "k_rev": f"k rev @{T:.0f} K (1/s)"})
        st.dataframe(show.style.format({"ΔE (eV)": "{:+.3f}", "Ea NEB (eV)": "{:.3f}", "Ea fwd (eV)": "{:.3f}",
                                        "Ea rev (eV)": "{:.3f}", f"k fwd @{T:.0f} K (1/s)": "{:.2e}",
                                        f"k rev @{T:.0f} K (1/s)": "{:.2e}"}, na_rep="—"),
                     hide_index=True, width="stretch")

with t_paths:
    if paths is None:
        st.info("Pathways appear after stage 4.")
    else:
        best = paths[paths.best_for_product.astype(str).str.lower() == "true"].sort_values("energetic_span")
        m = st.columns(len(best))
        for col, r in zip(m, best.itertuples()):
            col.metric(r.product, f"{r.energetic_span:.2f} eV", f"via {r.pathway.split(' via ')[-1]} · RDS "
                       f"{r.rate_determining_step}", delta_color="off")
        st.caption("Energetic span = the largest climb from an earlier state to a later transition state along the "
                   "pathway; a lower span means a faster route (simplified energetic-span model, no coverages).")
        pick = st.multiselect("Pathways to plot", list(paths.pathway), default=list(best.pathway))
        fig = go.Figure()
        for pw in pick:
            g = prof[prof.pathway == pw].sort_values("order")
            prod = g["product"].iloc[0]
            xs, ys, x = [], [], 0.0
            for s in g.itertuples():
                xs += [x, x + 0.6]
                ys += [s.E_before, s.E_before]
                t = np.linspace(0, 1, 20)
                peak = max(s.E_ts, s.E_before, s.E_after)
                xs += list(x + 0.6 + 0.8 * t)
                ys += list((1 - t) ** 2 * s.E_before + 2 * t * (1 - t) * (2 * peak - 0.5 * (s.E_before + s.E_after))
                           + t ** 2 * s.E_after)
                x += 1.4
            xs += [x, x + 0.6]
            ys += [g.E_after.iloc[-1]] * 2
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=pw,
                                     line=dict(color=PRODUCT_COLORS.get(prod, "#444"), width=2.4,
                                               dash="solid" if pw in set(best.pathway) else "dot")))
        fig.add_hline(y=0, line=dict(color="#cbd5e1", dash="dot"))
        fig.update_layout(template="plotly_white", height=470, yaxis_title="E relative to CO₂(g) + H₂(g) (eV)",
                          xaxis=dict(showticklabels=False, title="elementary steps"),
                          legend=dict(orientation="h", y=1.12), margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(paths.drop(columns=["best_for_product"]), hide_index=True, width="stretch")

with t_bands:
    files = sorted(f for f in os.listdir(os.path.join(out, "neb")) if f.endswith(".json")) \
        if os.path.isdir(os.path.join(out, "neb")) else []
    if not files:
        st.info("No NEB runs yet.")
    else:
        recs = []
        for f in files:
            with open(os.path.join(out, "neb", f)) as fh:
                recs.append(json.load(fh))
        ids = sorted({r["step"] for r in recs}, key=lambda s: int(s[1:]))
        sid = st.selectbox("Step", ids, format_func=lambda i: f"{i}: {next(r['label'] for r in recs if r['step'] == i)}")
        mine = [r for r in recs if r["step"] == sid]
        fig = go.Figure()
        for r in mine:
            if r.get("status") == "ok":
                E = np.array(r["energies"]) - r["energies"][0]
                fig.add_trace(go.Scatter(x=list(range(len(E))), y=E, mode="lines+markers",
                                         name=f"config {r['config']} ({r['site_kind']}): Ea {r['Ea_fwd']:.2f} eV"
                                              + ("" if r["neb_converged"] else " · not converged")))
        fig.update_layout(template="plotly_white", height=360, xaxis_title="image", yaxis_title="E − E(initial) (eV)",
                          margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(pd.DataFrame([{k: r.get(k) for k in ("config", "site_kind", "status", "reason", "Ea_fwd", "Ea_rev",
                                                           "dE", "neb_converged", "neb_steps", "seconds")} for r in mine]),
                     hide_index=True, width="stretch")
        ok = [r for r in mine if r.get("status") == "ok" and r.get("band")]
        if ok:
            from ase.io import read as aread
            bestr = min(ok, key=lambda r: r["Ea_fwd"])
            band = aread(os.path.join(out, bestr["band"]), index=":")
            frame = st.select_slider("Image of the lowest band (0 = initial, last = final)", list(range(len(band))),
                                     value=int(bestr["ts_image"]))
            st.plotly_chart(atoms_figure(band[frame], height=420), width="stretch")

with t_species:
    if species_best is None:
        st.info("Intermediates appear after stage 2.")
    else:
        st.markdown("**Most stable site of every intermediate** (E_ads vs H₂, H₂O, CO references, OC20 convention)")
        st.dataframe(species_best[["species", "site", "E_ads", "flags", "valid", "fallback"]], hide_index=True,
                     width="stretch")
        with st.expander(f"All {len(species_all)} species × site relaxations"):
            st.dataframe(species_all.drop(columns=["structure"]), hide_index=True, width="stretch")

with t_files:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("config.json", "surface.json", "sites.csv", "species.csv", "species_best.csv", "neb.csv",
                  "steps.csv", "pathways.csv", "profiles.csv", "network.png", "profiles.png", "bands.png"):
            if os.path.exists(os.path.join(out, f)):
                z.write(os.path.join(out, f), f)
    st.download_button("⬇ All results (zip)", buf.getvalue(), f"{mode}_network.zip", type="primary")
    for f in ("profiles.png", "bands.png"):
        if os.path.exists(os.path.join(out, f)):
            st.image(os.path.join(out, f), width="stretch")
    st.json(cfg, expanded=False)
