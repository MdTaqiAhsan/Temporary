"""Shared look, environment checks, plots and background-job helpers for the Streamlit pages."""

import importlib.util
import json
import os
import subprocess
import sys
import time

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from ase.data import covalent_radii
from ase.data.colors import jmol_colors

import kinetics
from adsorption_pipeline import load_calculator, mp_api_key

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS_DIR = os.path.join(PROJECT_DIR, "datasets")
MAPS_DIR = os.path.join(PROJECT_DIR, "maps")

KIND_COLORS = {"surface": "#2a78d6", "adsorption": "#6250d6", "desorption": "#eb6834"}
METALS = ["Fe", "Co", "Ni", "Cu", "Zn", "Ag", "Au", "Pd", "Pt", "Rh", "Ir", "Ru", "Os", "Mo", "W", "Al"]
EMT_ELEMENTS = {"Al", "Cu", "Ag", "Au", "Ni", "Pd", "Pt"}
MODELS = {"UMA small (uma-s-1p1, fast)": ("uma", "uma-s-1p1"),
          "UMA medium (uma-m-1p1, accurate)": ("uma", "uma-m-1p1"),
          "EMT (offline debugging only)": ("emt", "emt")}
PRETTY = {"H": "*H", "OH": "*OH", "CO": "*CO", "CHO": "*CHO", "COOH": "*COOH", "CO2": "*CO₂"}

# Sequential (magnitude, e.g. Ea): one hue, light -> dark.
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
# Diverging (sign matters, e.g. E_ads: bound < 0 < unbound): blue <-> red through a neutral gray.
DIVERGING = [[0.0, "#0d366b"], [0.17, "#256abf"], [0.33, "#86b6ef"], [0.5, "#f0efec"],
             [0.67, "#f1a7a6"], [0.83, "#e34948"], [1.0, "#9c1f1f"]]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 2rem; max-width: 1400px; }
.hero { background: linear-gradient(120deg, #0f766e 0%, #155e75 55%, #312e81 100%);
        color: white; padding: 1.4rem 2rem; border-radius: 18px; margin-bottom: 1.0rem; }
.hero h1 { color: white; margin: 0; font-weight: 800; font-size: 2.0rem; }
.hero p { margin: .35rem 0 0; opacity: .88; }
.chip { display: inline-block; padding: .18rem .65rem; border-radius: 999px; margin: .15rem .3rem .15rem 0;
        font-size: .8rem; font-weight: 600; }
.ok { background: #dcfce7; color: #166534; } .bad { background: #fee2e2; color: #991b1b; }
.warn { background: #fef3c7; color: #92400e; } .idle { background: #e2e8f0; color: #334155; }
.run { background: #dbeafe; color: #1e40af; }
.stage { border: 1px solid rgba(15,118,110,.22); border-radius: 14px; padding: .7rem .9rem; height: 100%;
         background: rgba(15,118,110,.04); }
.stage h4 { margin: 0 0 .2rem 0; font-size: .95rem; }
.stage .io { font-size: .78rem; color: #475569; line-height: 1.35; }
div[data-testid="stMetric"] { background: rgba(15,118,110,.06); border: 1px solid rgba(15,118,110,.18);
        border-radius: 14px; padding: .8rem 1rem; }
</style>
"""


def hero(title, subtitle):
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def chip(text, kind):
    return f'<span class="chip {kind}">{text}</span>'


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
    gpu = False
    try:
        import torch
        gpu = torch.cuda.is_available()
    except Exception:
        pass
    return {"pymatgen": _has("pymatgen"), "ase": _has("ase"), "mp-api": _has("mp_api"),
            "MP_API_KEY": bool(mp_api_key()), "fairchem (UMA)": _has("fairchem"),
            "Hugging Face login": hf, "GPU": gpu}


def env_chips():
    env = environment()
    st.markdown("".join(chip(f"{'✓' if v else '✗'} {k}", "ok" if v else "bad") for k, v in env.items()),
                unsafe_allow_html=True)
    return env


@st.cache_resource(show_spinner="Loading ML potential…")
def get_calculator(backend, model, device):
    return load_calculator(model, device or None, backend)


def model_picker(container, env, key):
    label = container.selectbox("ML potential", list(MODELS), index=0 if env["fairchem (UMA)"] else 2, key=key)
    return MODELS[label]


# --------------------------------------------------------------------------- background jobs
def launch(args, run_dir):
    """Start `python -u <args>` detached from the Streamlit process; output -> run_dir/run.log.
    It keeps running if the browser tab or even Streamlit is closed."""
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "run.log")
    log = open(log_path, "a", encoding="utf-8")
    log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  python {' '.join(args)}\n")
    log.flush()
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        kw["start_new_session"] = True
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    key = mp_api_key()
    if key:
        env["MP_API_KEY"] = key
    p = subprocess.Popen([sys.executable, "-u", *args], cwd=PROJECT_DIR, stdout=log, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, env=env, **kw)
    with open(os.path.join(run_dir, "run.pid"), "w") as f:
        json.dump(dict(pid=p.pid, args=args, started=time.time()), f)
    return p.pid


def job_info(run_dir):
    """{'pid', 'args', 'started', 'running'} for the last job launched in run_dir, or None."""
    path = os.path.join(run_dir, "run.pid")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        info = json.load(f)
    info["running"] = False
    try:
        import psutil
        p = psutil.Process(info["pid"])
        info["running"] = p.is_running() and p.status() != psutil.STATUS_ZOMBIE and \
            any(a in " ".join(p.cmdline()) for a in info["args"][:1])
    except Exception:
        pass
    return info


def live_fragment(fn, run_dir, every):
    """Run fn as a fragment that auto-refreshes every `every` s ONLY while a job is running in run_dir.
    A fixed run_every kept redrawing finished maps (flicker, lost zoom/selection) forever."""
    job = job_info(run_dir)
    running = bool(job and job["running"])
    st.session_state[f"_live::{run_dir}"] = running
    st.fragment(fn, run_every=every if running else None)()


def job_just_finished(run_dir, running):
    """True once, on the first fragment refresh after the job stops: the caller then reruns the whole page so the
    fragment is re-registered without auto-refresh."""
    key = f"_live::{run_dir}"
    was = st.session_state.get(key, False)
    st.session_state[key] = running
    return was and not running


def stop_job(run_dir):
    info = job_info(run_dir)
    if not info or not info["running"]:
        return False
    import psutil
    p = psutil.Process(info["pid"])
    for c in p.children(recursive=True):
        c.kill()
    p.kill()
    return True


def tail(path, n=25):
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [ln.rstrip() for ln in f if "warp" not in ln.lower() and ln.strip()]
    return "\n".join(lines[-n:])


def fmt_duration(s):
    if s is None:
        return "—"
    s = float(s)
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.1f} h"


# --------------------------------------------------------------------------- plots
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


def matrix_heatmap(df, title, colorscale, zmid=None, fmt="{:+.2f}", unit="eV", height=None):
    """Small labelled matrix (rows = surfaces, cols = adsorbates / steps), values printed in cells."""
    z = df.to_numpy(dtype=float)
    text = [[("" if np.isnan(v) else fmt.format(v)) for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=[str(c) for c in df.columns], y=[str(i) for i in df.index], colorscale=colorscale, zmid=zmid,
        text=text, texttemplate="%{text}", textfont=dict(size=11), xgap=2, ygap=2,
        colorbar=dict(title=dict(text=unit, side="right"), thickness=12),
        hovertemplate="%{y}<br>%{x}: %{z:.3f} " + unit + "<extra></extra>"))
    fig.update_layout(template="plotly_white", title=dict(text=title, x=0, font=dict(size=14)),
                      height=height or max(260, 28 * len(df) + 150), margin=dict(l=10, r=10, t=80, b=10),
                      yaxis=dict(autorange="reversed"), xaxis=dict(side="top"))
    return fig


def profile_figure(rows):
    fig = go.Figure()
    colors = {"CO product": "#eb6834", "CH4 route (to *CHO)": "#2a78d6"}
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
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=pw, line=dict(color=color, width=2.5)))
        fig.add_trace(go.Scatter(x=[2 * i + 0.4 for i in range(len(pts))], y=[p[1] for p in pts],
                                 mode="text", text=[p[0] for p in pts], textposition="top center",
                                 showlegend=False, textfont=dict(color="#334155", size=11)))
        if stop:
            fig.add_annotation(x=2 * len(pts) - 1, y=pts[-1][1], text=f"{pw}: stops at {stop} (missing E_ads)",
                               showarrow=False, font=dict(color="#334155"))
    fig.add_hline(y=0, line=dict(color="#cbd5e1", dash="dot"))
    fig.update_layout(height=430, template="plotly_white", yaxis_title="Energy (eV)",
                      xaxis=dict(showticklabels=False, title="reaction coordinate"),
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.08))
    return fig
