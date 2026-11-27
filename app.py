"""
app.py - interactive front end for the CO2RR screening pipeline.

    streamlit run app.py

Pages
  🔬 Single surface   one material + facet: sites x intermediates -> E_ads -> BEP Ea   (ui/single.py)
  🧪 Batch dataset    many surfaces x adsorbates through the staged pipeline -> CSVs  (ui/batch.py, pipeline.py)
  🕸️ Reaction network full CO2 -> C1 network, NEB barriers, rates, pathways           (ui/network.py, reaction_network.py)
  🗺️ Energy heat map  adsorbate on a grid over a (doped) surface -> continuous map,
                      atom substitution + difference maps                              (ui/heatmap.py, energy_map.py)

Long runs (batch stage 3, heat maps) start as background processes, so they survive closing the tab; the
same commands run unchanged on the HPC.
"""

import streamlit as st

st.set_page_config(page_title="CO₂RR Catalyst Screener", page_icon="⚗️", layout="wide")

nav = st.navigation([
    st.Page("ui/batch.py", title="Batch dataset", icon="🧪", default=True),
    st.Page("ui/network.py", title="Reaction network (NEB)", icon="🕸️"),
    st.Page("ui/heatmap.py", title="Energy heat map", icon="🗺️"),
    st.Page("ui/single.py", title="Single surface", icon="🔬"),
])
nav.run()
