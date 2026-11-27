"""Batch dataset: many surfaces x many adsorbates through the staged pipeline (pipeline.py)."""

import io
import os
import re
import zipfile

import pandas as pd
import streamlit as st

import kinetics
import pipeline as pl
from adsorption_pipeline import INTERMEDIATES, SITE_TYPES
from ui.common import (job_just_finished, live_fragment, DATASETS_DIR, DIVERGING, PRETTY, SEQ_BLUE, chip, env_chips, fmt_duration, hero,
                       job_info, launch, matrix_heatmap, model_picker, stop_job, tail)

hero("🧪 Batch dataset", "Set of surfaces × set of adsorbates &rarr; every facet, termination and site &rarr; "
     "relaxed energies &rarr; adsorption energies &rarr; activation energies, one CSV per stage")
env = env_chips()

STAGE_INFO = [
    ("surfaces", "1 · Surfaces", "config.json", "surfaces.csv + slab files"),
    ("sites", "2 · Sites", "surfaces", "sites.csv (+ top views)"),
    ("relax", "3 · Relax", "sites × adsorbates", "one result per job → relaxations.csv"),
    ("adsorption", "4 · Adsorption", "relaxations.csv", "adsorption_energies.csv, best_sites.csv"),
    ("activation", "5 · Activation", "best_sites.csv", "activation_energies.csv"),
]
PINNED = pd.DataFrame([pl.parse_material(m) for m in pl.TM5])[["label", "mp_id"]].rename(
    columns={"mp_id": "source"})
SEC_PER_JOB_GUESS = 4.0


def split_facets(text):
    """'211 0,0,1; 1,-1,0' -> ['211', '0,0,1', '1,-1,0'] (entries separated by spaces or ';')."""
    return [x for x in re.split(r"[;\s]+", text.strip()) if x]


def datasets():
    if not os.path.isdir(DATASETS_DIR):
        return []
    return sorted(d for d in os.listdir(DATASETS_DIR) if os.path.exists(os.path.join(DATASETS_DIR, d, "config.json")))


def read_csv(run_dir, stage, name):
    p = os.path.join(run_dir, pl.DIRS[stage], name)
    return pd.read_csv(p) if os.path.exists(p) else None


# --------------------------------------------------------------------------- choose / create
existing = datasets()
if st.query_params.get("dataset") in existing:   # deep link: ?dataset=<name>
    st.session_state["dataset"] = st.query_params["dataset"]
choice = st.selectbox("Dataset", ["➕ New dataset"] + existing,
                      index=1 + existing.index(st.session_state["dataset"])
                      if st.session_state.get("dataset") in existing else 0)

if choice == "➕ New dataset":
    with st.form("new_dataset"):
        c1, c2 = st.columns([1, 1.3])
        name = c1.text_input("Dataset name", "tm5_c1", help="Folder under datasets/")
        c1.markdown("**Materials** — label + Materials Project id, formula, or path to a CIF")
        mats = c1.data_editor(PINNED, num_rows="dynamic", hide_index=True, width="stretch",
                              column_config={"label": st.column_config.TextColumn("label", required=True),
                                             "source": st.column_config.TextColumn("mp-id / formula / CIF path",
                                                                                   required=True)})
        c1.caption("Co is pinned to hcp (mp-54): MP's lowest-energy Co is fcc (mp-102), but Co is hcp "
                   "at the 300 °C operating temperature.")
        with c2:
            st.markdown("**Facets**")
            f1, f2, f3 = st.columns(3)
            max_index = f1.number_input("Max Miller index", 0, 3, 1,
                                        help="All symmetry-distinct facets up to this index. "
                                             "1 → (100),(110),(111) for cubic; 2 adds (210),(211),(221)…")
            include = f2.text_input("Also include", "", placeholder="211 0,0,1", help="Separate with spaces")
            exclude = f3.text_input("Exclude", "")
            t1, t2 = st.columns(2)
            terminations = t1.radio("Terminations", ["all", "first"], horizontal=True)
            max_atoms = t2.number_input("Skip slabs with more atoms than", 40, 1000, 250, 10)
            st.markdown("**Adsorbates & sites**")
            ads = st.multiselect("Adsorbates", list(INTERMEDIATES), default=list(INTERMEDIATES),
                                 format_func=lambda n: PRETTY.get(n, n))
            sites = st.multiselect("Site types", list(SITE_TYPES), default=list(SITE_TYPES))
            o1, o2, o3 = st.columns(3)
            rotation = o1.number_input("Rotation (°)", 0.0, 360.0, 0.0, 15.0)
            tilt = o2.number_input("Tilt (°)", 0.0, 90.0, 0.0, 5.0)
            height = o3.number_input("Start height (Å)", 1.0, 3.5, 1.8, 0.1)
            st.markdown("**Model & relaxation**")
            backend, model = model_picker(st, env, key="batch_model")
            r1, r2, r3 = st.columns(3)
            fmax = r1.number_input("fmax (eV/Å)", 0.01, 0.5, 0.05, 0.01)
            steps = r2.number_input("Max steps", 20, 2000, 300, 20)
            min_ab = r3.number_input("Min in-plane size (Å)", 4.0, 20.0, 8.0, 0.5)
            k1, k2 = st.columns(2)
            T_C = k1.number_input("Temperature (°C)", 0.0, 1000.0, 300.0, 10.0)
            co2_gas = k2.number_input("E[CO₂(g)] (eV)", -2.0, 1.0, kinetics.CO2_GAS_DEFAULT, 0.01)
        submitted = st.form_submit_button("Create dataset & run stages 1–2", type="primary")

    if submitted:
        run_dir = os.path.join(DATASETS_DIR, name.strip())
        if os.path.exists(os.path.join(run_dir, "config.json")):
            st.error(f"datasets/{name} already exists — pick it from the list above or choose another name.")
            st.stop()
        rows = mats.fillna("").astype(str).apply(lambda c: c.str.strip())
        rows = rows[rows.source != ""]   # rows cleared in the table come back as "" - skip them
        if rows.empty:
            st.error("Add at least one material (mp-id, formula or CIF path in the source column).")
            st.stop()
        specs = [f"{r.label}:{r.source}" if r.label and r.label != r.source else r.source
                 for r in rows.itertuples()]
        cfg = pl.make_config(
            materials=specs, terminations=terminations, adsorbates=ads, sites=sites,
            facets={"max_index": int(max_index), "include": split_facets(include),
                    "exclude": split_facets(exclude)},
            slab={"max_atoms": int(max_atoms), "min_ab": float(min_ab)},
            placement={"height": height, "rotation": rotation, "tilt": tilt},
            relax={"fmax": fmax, "steps": int(steps)},
            model={"backend": backend, "name": model, "device": None},
            references="oc20" if backend == "uma" else "calculator",
            kinetics={"T_C": T_C, "co2_gas": co2_gas})
        pl.write_config(run_dir, cfg)
        lines = []
        with st.status("Stage 1–2: building surfaces and finding sites…", expanded=True) as status:
            box = st.empty()

            def log(m):
                lines.append(str(m))
                box.code("\n".join(lines[-20:]), language=None)

            try:
                pl.stage_surfaces(run_dir, log)
                pl.stage_sites(run_dir, log)
                status.update(label="Stages 1–2 done ✓", state="complete", expanded=False)
                st.session_state["dataset"] = name.strip()
                st.rerun()
            except Exception as exc:
                status.update(label="Failed", state="error")
                st.exception(exc)
    st.stop()

# --------------------------------------------------------------------------- dataset view
run_dir = os.path.join(DATASETS_DIR, choice)
st.session_state["dataset"] = choice
cfg = pl.load_config(run_dir)
rel_cmd = os.path.relpath(run_dir, os.path.dirname(DATASETS_DIR)).replace("\\", "/")


def progress_panel():
    s = pl.status(run_dir)
    job = job_info(run_dir)
    running = bool(job and job["running"])
    if job_just_finished(run_dir, running):
        st.rerun(scope="app")
    cols = st.columns(5)
    for col, (key, title, inp, outp) in zip(cols, STAGE_INFO):
        done = s["stages"][key]
        if key == "relax" and s["total"]:
            done = s["ok"] + s["errors"] >= s["total"]
            state = (chip("running", "run") if running else chip("partial", "warn")) \
                if 0 < s["ok"] + s["errors"] < s["total"] else chip("done", "ok") if done else chip("pending", "idle")
        else:
            state = chip("done", "ok") if done else chip("pending", "idle")
        col.markdown(f'<div class="stage"><h4>{title}</h4>{state}<div class="io">in: {inp}<br>out: {outp}'
                     f'</div></div>', unsafe_allow_html=True)

    if s["total"]:
        left = s["total"] - s["ok"] - s["errors"]
        frac = (s["ok"] + s["errors"]) / s["total"]
        st.progress(frac, text=f"Relaxations: {s['ok']} ok · {s['errors']} errors · {left} left of {s['total']}"
                               f" · ~{fmt_duration(s['mean_s'] or SEC_PER_JOB_GUESS)} each · "
                               f"ETA {fmt_duration(s['eta_s'] if s['mean_s'] else left * SEC_PER_JOB_GUESS)}")
    b1, b2, b3, b4, _ = st.columns([1.4, 1, 1.5, 1.3, 0.8])
    if running:
        b1.button("⏳ Running in background…", disabled=True, width="stretch")
        if b2.button("■ Stop", width="stretch"):
            stop_job(run_dir)
            st.rerun()
    else:
        complete = bool(s["total"]) and s["ok"] + s["errors"] >= s["total"] and s["stages"]["activation"]
        label = ("✓ All stages complete" if complete else
                 "▶ Run stages 1–5" if not s["stages"]["sites"] else
                 "▶ Run stages 3–5" if not s["ok"] else "▶ Resume stages 3–5")
        if b1.button(label, type="primary", width="stretch", disabled=complete or not cfg["materials"]):
            launch(["pipeline.py", "all", run_dir], run_dir)
            st.rerun()
        if b2.button("↻ Redo 4–5", width="stretch", disabled=not s["ok"],
                     help="Recompute adsorption + activation energies from the relaxations done so far "
                          "(fast, no model needed)"):
            pl.collect_relaxations(run_dir, log=lambda *_: None)
            pl.stage_adsorption(run_dir, log=lambda *_: None)
            pl.stage_activation(run_dir, log=lambda *_: None)
            st.rerun(scope="app")
    ds_path = os.path.join(run_dir, "dataset.csv")
    if os.path.exists(ds_path):
        with open(ds_path, "rb") as f:
            b3.download_button("⬇ dataset.csv (everything)", f.read(), f"{choice}_dataset.csv", type="primary",
                               width="stretch", help="One row per site × adsorbate with surface, site, E_ads and "
                                                     "the surface's Ea columns joined in")
    else:
        b3.button("⬇ dataset.csv", disabled=True, width="stretch", help="Written at the end of stage 5")
    b4.download_button("⬇ Stage CSVs (zip)", data=zip_csvs(), file_name=f"{choice}_csv.zip", width="stretch")
    if running or os.path.exists(os.path.join(run_dir, "run.log")):
        with st.expander("Live log" if running else "Last log", expanded=running):
            st.code(tail(os.path.join(run_dir, "run.log"), 18) or "(empty)", language=None)


def zip_csvs():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for d in pl.DIRS.values():
            folder = os.path.join(run_dir, d)
            if os.path.isdir(folder):
                for f in os.listdir(folder):
                    if f.endswith(".csv"):
                        z.write(os.path.join(folder, f), f"{d}/{f}")
        z.write(os.path.join(run_dir, "config.json"), "config.json")
        if os.path.exists(os.path.join(run_dir, "dataset.csv")):
            z.write(os.path.join(run_dir, "dataset.csv"), "dataset.csv")
    return buf.getvalue()


live_fragment(progress_panel, run_dir, 4)
st.caption(f"Same run from a terminal or on the HPC (resumes automatically): "
           f"`python pipeline.py all {rel_cmd}` · progress: `python pipeline.py status {rel_cmd}` · "
           f"split over GPUs/jobs: `--shard 0/2`, `--shard 1/2`")

# --------------------------------------------------------------------------- results
surfaces = read_csv(run_dir, "surfaces", "surfaces.csv")
sites = read_csv(run_dir, "sites", "sites.csv")
ads_all = read_csv(run_dir, "adsorption", "adsorption_energies.csv")
best = read_csv(run_dir, "adsorption", "best_sites.csv")
act = read_csv(run_dir, "activation", "activation_energies.csv")

t_ads, t_act, t_surf, t_sites, t_cfg = st.tabs(
    ["📊 Adsorption energies", "⚡ Activation energies", "🧱 Surfaces", "📍 Sites", "⚙️ Config"])

with t_surf:
    if surfaces is None:
        st.info("Stage 1 hasn't run yet.")
    else:
        m = st.columns(4)
        m[0].metric("Materials", surfaces.material.nunique())
        m[1].metric("Surfaces (facet × termination)", len(surfaces))
        m[2].metric("Sites", 0 if sites is None else len(sites))
        m[3].metric("Relaxations", pl.status(run_dir)["total"])
        st.dataframe(surfaces.drop(columns=["slab_file"]), hide_index=True, width="stretch")
        sid = st.selectbox("Top view", surfaces.surface_id)
        png = os.path.join(run_dir, pl.DIRS["sites"], "topviews", f"{sid}.png")
        if os.path.exists(png):
            st.image(png, width=420, caption=f"{sid}: adsorption sites (x)")

with t_sites:
    if sites is None:
        st.info("Stage 2 hasn't run yet.")
    else:
        pivot = sites.pivot_table(index="surface_id", columns="site_type", values="site_id", aggfunc="count",
                                  fill_value=0)
        st.dataframe(pivot, width="stretch")
        st.dataframe(sites, hide_index=True, width="stretch")

with t_ads:
    if best is None or best.empty:
        st.info("No adsorption energies yet — run stages 3–5 (you can press **Redo 4–5** any time to see "
                "partial results while stage 3 is still running).")
    else:
        mats = sorted(best.material.unique())
        pick = st.multiselect("Materials", mats, default=mats, key="ads_mats")
        b = best[best.material.isin(pick)]
        wide = b.pivot_table(index="surface_id", columns="adsorbate", values="E_ads")
        wide = wide[[a for a in INTERMEDIATES if a in wide.columns]].rename(columns=PRETTY)
        lim = float(abs(wide.to_numpy(dtype=float)[~pd.isna(wide.to_numpy(dtype=float))]).max()) if wide.size else 1
        fig = matrix_heatmap(wide, "Best-site E_ads (eV): blue = binds, red = unbound", DIVERGING, zmid=0)
        fig.data[0].update(zmin=-lim, zmax=lim)
        st.plotly_chart(fig, width="stretch")
        st.caption("Each cell is the lowest E_ads over all valid sites of that surface; flagged relaxations "
                   "(desorbed / dissociated / sank / not converged) are excluded.")
        with st.expander(f"All {len(ads_all)} site-resolved adsorption energies"):
            show = ads_all[ads_all.material.isin(pick)]
            only_valid = st.toggle("Only valid", value=False)
            if only_valid:
                show = show[show.valid]
            st.dataframe(show.drop(columns=["structure"]), hide_index=True, width="stretch")

with t_act:
    if act is None or act.Ea.isna().all():
        st.info("No activation energies yet.")
    else:
        st.warning("BEP α/β are generic placeholders (config → kinetics.bep), not fitted — "
                   "edit the config and press **Redo 4–5** once you have literature values.", icon="⚠️")
        wide = act.pivot_table(index="surface_id", columns="step", values="Ea")
        labels = {k: f"{k} {v[0]}" for k, v in kinetics.STEPS.items()}
        st.plotly_chart(matrix_heatmap(wide.rename(columns=labels), "Ea (eV) per elementary step", SEQ_BLUE,
                                       fmt="{:.2f}"), width="stretch")
        if {"R5", "R6"} <= set(wide.columns):
            d = (wide.R5 - wide.R6).dropna().sort_values()
            st.markdown("**Ea(CO desorption) − Ea(CO hydrogenation)** — > 0 leans CH₄, < 0 leans CO")
            st.bar_chart(d, horizontal=True, color="#2a78d6", height=max(220, 22 * len(d)))
        st.dataframe(act, hide_index=True, width="stretch")

with t_cfg:
    st.json(cfg, expanded=False)
    st.caption(f"datasets/{choice}/config.json — edit it and re-run stages to change settings.")
