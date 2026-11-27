"""Energy heat map: adsorbate on a grid over a (heterogeneous) surface -> smooth E_ads map."""

import json
import os
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import energy_map as em
from adsorption_pipeline import INTERMEDIATES
from ui.common import (job_just_finished, live_fragment, MAPS_DIR, METALS, PRETTY, atoms_figure, chip, env_chips, fmt_duration, hero, job_info,
                       launch, model_picker, stop_job, tail)

hero("🗺️ Energy heat map", "Place the adsorbate on a grid + every high-symmetry site &rarr; relax its height and "
     "orientation at each point &rarr; spline-interpolate to a continuous map. Then swap atoms and see the difference.")
env = env_chips()


def maps():
    if not os.path.isdir(MAPS_DIR):
        return []
    return sorted((d for d in os.listdir(MAPS_DIR) if os.path.exists(os.path.join(MAPS_DIR, d, "config.json"))),
                  key=lambda d: -os.path.getmtime(os.path.join(MAPS_DIR, d, "config.json")))


def top_view(slab, grid=None, dopant=None):
    """2D view of the top layer (and grid points) so the pattern can be checked before computing."""
    top = slab.get_tags() == 1
    sym = np.array(slab.get_chemical_symbols())
    fig = go.Figure()
    a, b = slab.cell[0, :2], slab.cell[1, :2]
    cell = np.array([[0, 0], a, a + b, b, [0, 0]])
    fig.add_trace(go.Scatter(x=cell[:, 0], y=cell[:, 1], mode="lines", name="unit cell",
                             line=dict(color="#0f172a", width=1.5, dash="dash"), hoverinfo="skip"))
    styles = [("circle", "#cbd5e1", "#0f172a"), ("diamond", "#fdba8c", "#ea580c"), ("square", "#c4b5fd", "#7c3aed")]
    for s, (shape, fill, line) in zip(sorted(set(sym[top]), key=lambda e: e == dopant), styles):
        m = top & (sym == s)
        fig.add_trace(go.Scatter(x=slab.positions[m, 0], y=slab.positions[m, 1], mode="markers", name=f"{s} (top)",
                                 marker=dict(symbol=shape, size=16, color=fill, line=dict(width=2, color=line)),
                                 hovertemplate=f"{s}<extra></extra>"))
    if grid is not None:
        fig.add_trace(go.Scatter(x=grid.x, y=grid.y, mode="markers", name=f"grid ({len(grid)} points)",
                                 marker=dict(symbol="cross-thin", size=9, line=dict(width=1.5, color="#2a78d6")),
                                 hoverinfo="skip"))
    fig.update_layout(template="plotly_white", height=430, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=1.08), xaxis=dict(title="x (Å)", showgrid=False),
                      yaxis=dict(title="y (Å)", showgrid=False, scaleanchor="x", scaleratio=1))
    return fig


# --------------------------------------------------------------------------- inputs
existing = maps()
if st.query_params.get("map") in existing:   # deep link: ?map=<name>
    st.session_state["map"] = st.query_params["map"]
mode = st.radio("Map", ["➕ New map"] + existing, horizontal=True,
                index=1 + existing.index(st.session_state["map"]) if st.session_state.get("map") in existing else 0)

if mode == "➕ New map":
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Host surface**")
        src = st.radio("Host from", ["Element / formula", "MP id"], horizontal=True)
        host = mp_id = None
        if src == "Element / formula":
            host = st.selectbox("Host", METALS + ["Other…"], index=METALS.index("Cu"))
            if host == "Other…":
                host = st.text_input("Element or MP formula (e.g. CuNi)", "CuNi")
        else:
            mp_id = st.text_input("Materials Project id", "mp-30")
        f1, f2 = st.columns(2)
        facet = f1.text_input("Facet", "111")
        termination = f2.number_input("Termination", 0, 10, 0)
        g1, g2 = st.columns(2)
        min_ab = g1.number_input("Min cell size (Å)", 6.0, 25.0, 12.0, 1.0,
                                 help="Bigger cells leave room for a patch to sit in a sea of host atoms")
        thickness = g2.number_input("Slab thickness (Å)", 4.0, 20.0, 7.0, 1.0)
    with c2:
        st.markdown("**Heterogeneity**")
        dopant = st.selectbox("Dopant", ["(none)"] + METALS, index=1 + METALS.index("Ni"))
        dopant = None if dopant == "(none)" else dopant
        pattern = st.radio("Pattern", list(em.PATTERNS), index=2, horizontal=True, disabled=not dopant,
                           help="single = one dopant atom at the cell centre · patch = compact island · "
                                "stripe = band along b · random = random alloy")
        fraction = st.slider("Fraction of candidate atoms replaced", 0.0, 1.0, 0.3, 0.05, disabled=not dopant)
        l1, l2 = st.columns(2)
        layers = l1.number_input("Layers doped (0 = all)", 0, 10, 1, disabled=not dopant)
        seed = l2.number_input("Random seed", 0, 10_000, 0, disabled=not dopant or pattern != "random")
    with c3:
        st.markdown("**Adsorbate & grid**")
        adsorbate = st.selectbox("Adsorbate", list(INTERMEDIATES), index=list(INTERMEDIATES).index("H"),
                                 format_func=lambda n: PRETTY.get(n, n))
        o1, o2 = st.columns(2)
        rotation = o1.number_input("Rotation (°)", 0.0, 360.0, 0.0, 15.0)
        tilt = o2.number_input("Tilt (°)", 0.0, 90.0, 0.0, 5.0)
        grid = st.slider("Grid points along the long side", 4, 20, 8,
                         help="8 → ~64 points; 12 → ~144. Each point is one constrained relaxation (~2–4 s on GPU).")
        freeze = st.toggle("Freeze slab (fast)", value=True,
                           help="Off: the top half of the slab relaxes at every point (slower, includes "
                                "surface response)")
        backend, model = model_picker(st, env, key="map_model")
    default_name = f"{host or mp_id}{dopant or ''}_{facet}_{pattern if dopant else 'pure'}_{adsorbate}_g{grid}"
    name = st.text_input("Map name (folder under maps/)", re.sub(r"[^\w.-]+", "_", default_name))
    cfg = dict(host=host, mp_id=mp_id or None, facet=facet, termination=int(termination), min_ab=min_ab,
               thickness=thickness, dopant=dopant, pattern=pattern if dopant else "none", fraction=fraction,
               layers=int(layers), seed=int(seed), adsorbate=adsorbate, rotation=rotation, tilt=tilt,
               grid=int(grid), freeze_slab=freeze, model={"backend": backend, "name": model, "device": None},
               references="oc20" if backend == "uma" else "calculator")

    b1, b2, _ = st.columns([1, 1.2, 2])
    if b1.button("👁 Preview surface", width="stretch"):
        try:
            with st.spinner("Building surface…"):
                slab, info = em.build_surface({**em.DEFAULTS, **cfg}, log=lambda *_: None)
            st.session_state["map_preview"] = (slab, info, em.grid_points(slab, int(grid)), dopant)
        except Exception as exc:
            st.exception(exc)
    if b2.button("🚀 Compute map (background)", type="primary", width="stretch"):
        out = os.path.join(MAPS_DIR, name)
        if os.path.exists(os.path.join(out, "points.csv")):
            st.error(f"maps/{name} already has results — choose another name.")
        else:
            em.write_config(out, cfg)
            launch(["energy_map.py", out], out)
            st.session_state["map"] = name
            st.session_state.pop("map_preview", None)
            st.rerun()
    if "map_preview" in st.session_state:
        slab, info, g, dop = st.session_state["map_preview"]
        st.markdown(f"{chip(info['formula'], 'idle')} {chip('top layer ' + info['top_layer'], 'idle')} "
                    f"{chip(str(len(g)) + ' grid points', 'run')} "
                    f"{chip('≈ ' + fmt_duration(len(g) * 3) + ' on GPU', 'warn')}", unsafe_allow_html=True)
        v1, v2 = st.columns(2)
        v1.plotly_chart(top_view(slab, g, dop), width="stretch")
        v2.plotly_chart(atoms_figure(slab, height=430), width="stretch")
    st.stop()

# --------------------------------------------------------------------------- existing map
out = os.path.join(MAPS_DIR, mode)
st.session_state["map"] = mode
cfg = em.load_config(out)
ref_dir = em.resolve_map_dir(cfg.get("reference"), out) if cfg.get("reference") else None
highlight = [int(s["index"]) for s in cfg.get("substitutions", [])]


def _slab(map_dir):
    from ase.io import read
    p = os.path.join(map_dir, "slab_relaxed.extxyz")
    if not os.path.exists(p):
        p = os.path.join(map_dir, "slab_initial.extxyz")
    return em.prepare_slab(read(p)) if os.path.exists(p) else None


def live_map():
    job = job_info(out)
    running = bool(job and job["running"])
    if job_just_finished(out, running):
        st.rerun(scope="app")
    pts = em.load_points(out)
    slab = _slab(out)
    total = None
    if os.path.exists(os.path.join(out, "progress.json")):
        with open(os.path.join(out, "progress.json")) as f:
            prog = json.load(f)
        total = prog["total"]
    n = 0 if pts is None else len(pts)

    h1, h2, _ = st.columns([2, 1, 1])
    desc = (f"*{cfg['adsorbate']} on {cfg.get('host') or cfg.get('mp_id')}({cfg['facet']})"
            + (f" + {cfg['dopant']} {cfg['pattern']}" if cfg.get("dopant") and cfg["pattern"] != "none" else "")
            + (f" · derived from **{cfg['reference']}**: " + ", ".join(f"#{s['index']}→{s['element']}"
                                                                    for s in cfg["substitutions"])
               if cfg.get("reference") else ""))
    h1.markdown(f"**{desc}** · {chip('running', 'run') if running else chip('stopped', 'idle')}",
                unsafe_allow_html=True)
    if running and h2.button("■ Stop", width="stretch"):
        stop_job(out)
        st.rerun()
    if not running and total and n < total and h2.button("▶ Resume", type="primary", width="stretch"):
        launch(["energy_map.py", out], out)
        st.rerun()
    if total:
        st.progress(min(1.0, n / total), text=f"{n} / {total} points"
                    + (f" · ETA {fmt_duration(prog.get('eta_s'))}" if running else ""))
    elif running:
        st.info("Building the surface and relaxing the clean slab…")

    if pts is None or em.usable_points(pts).shape[0] < 6 or slab is None:
        if running:
            st.caption("The map appears once a handful of points are done.")
        else:
            st.code(tail(os.path.join(out, "run.log"), 15) or "(no log)", language=None)
        return

    c1, c2, c3, c4 = st.columns(4)
    scale = c1.selectbox("Colour scale", list(em.COLORSCALES), index=0,
                         help="Multi-hue scales make small differences easier to read than one hue. "
                              "The low end is always the strongest binding.")
    atoms_style = c2.radio("Atoms", ["balls", "outlines", "none"], horizontal=True)
    smoothing = c3.slider("Smoothing", 0.0, 1.0, 0.0, 0.05, help="0 = spline passes exactly through every point")
    show_pts = c4.toggle("Computed points", value=False)

    ref_pts = em.load_points(ref_dir) if ref_dir else None
    if ref_pts is not None:
        view = st.radio("Show", ["Modified", "Reference", "Difference (modified − reference)", "Side by side"],
                        horizontal=True, index=2,
                        help="Difference: blue = the adsorbate binds MORE strongly than on the reference surface, "
                             "red = less strongly, white = unchanged")
        ref_slab = _slab(ref_dir)
        both = pd.concat([em.usable_points(pts).E_ads, em.usable_points(ref_pts).E_ads])
        zr = (float(both.min()), float(both.max()))     # one colour range so the two maps compare honestly
        if view == "Modified":
            st.plotly_chart(em.map_figure(slab, pts, cfg, smoothing, scale, show_pts, atoms_style, highlight=highlight,
                                          zrange=zr), width="stretch")
        elif view == "Reference":
            st.plotly_chart(em.map_figure(ref_slab, ref_pts, cfg, smoothing, scale, show_pts, atoms_style, zrange=zr),
                            width="stretch")
        elif view.startswith("Difference"):
            diff = em.difference_points(pts, ref_pts)
            st.plotly_chart(em.map_figure(slab, diff, cfg, smoothing, show_points=show_pts, atoms_style=atoms_style,
                                          kind="difference", highlight=highlight), width="stretch")
            near = diff[[min(em.lateral_distance(slab, slab.positions[highlight, :2], np.array([x, y]))) < 3.0
                         for x, y in zip(diff.x, diff.y)]] if highlight else diff
            m = st.columns(4)
            m[0].metric("Largest strengthening", f"{diff.E_ads.min():+.3f} eV")
            m[1].metric("Largest weakening", f"{diff.E_ads.max():+.3f} eV")
            m[2].metric("Mean change within 3 Å of the swap", f"{near.E_ads.mean():+.3f} eV" if len(near) else "—")
            far = diff.drop(near.index) if highlight else diff.iloc[0:0]
            m[3].metric("Mean change elsewhere", f"{far.E_ads.mean():+.3f} eV" if len(far) else "—")
        else:
            l, r = st.columns(2)
            l.plotly_chart(em.map_figure(ref_slab, ref_pts, cfg, smoothing, scale, show_pts, atoms_style, zrange=zr,
                                         height=470, title=f"Reference: {cfg['reference']}"), width="stretch")
            r.plotly_chart(em.map_figure(slab, pts, cfg, smoothing, scale, show_pts, atoms_style, zrange=zr,
                                         highlight=highlight, height=470, title="Modified"), width="stretch")
    else:
        st.plotly_chart(em.map_figure(slab, pts, cfg, smoothing, scale, show_pts, atoms_style, highlight=highlight),
                        width="stretch")

    valid = em.usable_points(pts)
    m = st.columns(4)
    m[0].metric("Strongest binding", f"{valid.E_ads.min():+.3f} eV",
                f"near {valid.loc[valid.E_ads.idxmin(), 'nearest_element']}", delta_color="off")
    m[1].metric("Weakest binding", f"{valid.E_ads.max():+.3f} eV",
                f"near {valid.loc[valid.E_ads.idxmax(), 'nearest_element']}", delta_color="off")
    m[2].metric("Spread", f"{valid.E_ads.max() - valid.E_ads.min():.3f} eV")
    m[3].metric("Points left out (flew off / sank)", int(len(pts.dropna(subset=['E_ads'])) - len(valid)))
    if "kind" in valid and valid["kind"].notna().any():
        by = valid.groupby("kind").E_ads.agg(["count", "mean", "min", "max"]).round(3)
        st.markdown("**E_ads by sampling point type** (high-symmetry sites vs the regular grid)")
        st.dataframe(by, width="stretch")
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇ points.csv", pts.to_csv(index=False), f"{mode}_points.csv", width="stretch")
    for col, fname, mime in ((d2, "map.png", "image/png"), (d3, "diff.png", "image/png")):
        p = os.path.join(out, fname)
        if os.path.exists(p):
            with open(p, "rb") as f:
                col.download_button(f"⬇ {fname}", f.read(), f"{mode}_{fname}", mime=mime, width="stretch")


live_fragment(live_map, out, 4)

# --------------------------------------------------------------------------- modify the surface and compare
job = job_info(out)
pts_now = em.load_points(out)
slab_now = _slab(out)
if slab_now is not None and pts_now is not None and not (job and job["running"]):
    with st.expander("🧪 Modify this surface and compare: click atoms, choose a new element, recompute",
                     expanded=False):
        st.caption("Click (or box/lasso-select) top-layer atoms below. The modified map re-uses this map's surface "
                   "and sampling points, so it can be compared point by point: this map becomes the reference.")
        top = np.where(slab_now.get_tags() == 1)[0]
        a, b = slab_now.cell[0, :2], slab_now.cell[1, :2]
        xs = np.linspace(min(0, b[0]), a[0] + max(0, b[0]), 10)
        ys = np.linspace(0, b[1], 10)
        fig = go.Figure()
        cell = np.array([[0, 0], a, a + b, b, [0, 0]])
        fig.add_trace(go.Scatter(x=cell[:, 0], y=cell[:, 1], mode="lines", name="unit cell", hoverinfo="skip",
                                 line=dict(color="#0f172a", width=1.5, dash="dash")))
        sym = np.array(slab_now.get_chemical_symbols())
        for el in sorted(set(sym[top])):
            idx = top[sym[top] == el]
            fig.add_trace(go.Scatter(
                x=slab_now.positions[idx, 0], y=slab_now.positions[idx, 1], mode="markers+text",
                text=[str(i) for i in idx], textposition="middle center", textfont=dict(size=9, color="#111827"),
                name=el, customdata=idx, hovertemplate=f"{el} #%{{customdata}}<extra></extra>",
                marker=dict(size=34, color=em.ELEMENT_COLORS.get(el, "#9CA3AF"),
                            gradient=dict(type="radial", color="#FFFFFF"), line=dict(width=1.2, color="#1F2937"))))
        if highlight:
            fig.add_trace(go.Scatter(x=slab_now.positions[highlight, 0], y=slab_now.positions[highlight, 1],
                                     mode="markers", name="already substituted", hoverinfo="skip",
                                     marker=dict(symbol="circle-open", size=44, color="#111827", line=dict(width=3))))
        fig.update_layout(template="plotly_white", height=480, margin=dict(l=10, r=10, t=10, b=10),
                          dragmode="select", legend=dict(orientation="h", y=1.06),
                          xaxis=dict(title="x (Å)", showgrid=False), yaxis=dict(title="y (Å)", showgrid=False,
                                                                              scaleanchor="x", scaleratio=1))
        ev = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode=("points", "box", "lasso"),
                             key=f"pick_{mode}")
        picked = []
        try:
            for ptn in ev.selection.points:
                cd = ptn.get("customdata")
                if cd is not None:
                    picked.append(int(cd[0] if isinstance(cd, (list, tuple)) else cd))
        except Exception:
            pass
        options = [int(i) for i in top]
        chosen = st.multiselect("Atoms to replace (click them above, or pick here)", options,
                                default=sorted(set(i for i in picked if i in options)),
                                format_func=lambda i: f"#{i} ({sym[i]})", key=f"chosen_{mode}_{len(picked)}")
        e1, e2, e3 = st.columns([1, 1.4, 1.6])
        new_el = e1.selectbox("Replace with", [m_ for m_ in METALS if m_ != (cfg.get("host") or "")], index=0
                              if "Ni" not in METALS else [m_ for m_ in METALS if m_ != (cfg.get("host") or "")].index("Ni"))
        how = e2.radio("Recompute", ["every point (exact)", "only points near the change (faster)"], index=0)
        radius = e3.slider("Radius for 'near' (Å)", 2.0, 8.0, 5.0, 0.5, disabled=how.startswith("every"),
                           help="Points farther than this from every replaced atom are copied from this map. "
                                "The slab is frozen, so a far-away swap barely changes them.")
        default_name = f"{mode}__" + "_".join(f"{i}{new_el}" for i in chosen) if chosen else f"{mode}__mod"
        name = st.text_input("New map name", re.sub(r"[^\w.-]+", "_", default_name)[:80], key=f"name_{mode}")
        if st.button("🚀 Compute the modified map and compare", type="primary", disabled=not chosen):
            new_dir = os.path.join(MAPS_DIR, name)
            if os.path.exists(os.path.join(new_dir, "points.csv")):
                st.error(f"maps/{name} already exists - choose another name.")
            else:
                subs = [{"index": int(i), "element": new_el} for i in chosen]
                em.write_config(new_dir, em.derived_config(out, subs, None if how.startswith("every") else radius))
                launch(["energy_map.py", new_dir], new_dir)
                st.session_state["map"] = name
                st.rerun()

with st.expander("Settings & files"):
    st.json(cfg, expanded=False)
    st.caption(f"maps/{mode}/ — resume or run on the HPC with `python energy_map.py maps/{mode}`")
    st.code(tail(os.path.join(out, "run.log"), 12) or "(no log)", language=None)
