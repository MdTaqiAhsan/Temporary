"""
kinetics.py
===========
Stage 3 (first half) of the CO2RR project: adsorption energies -> reaction energies -> activation
energies via Bronsted-Evans-Polanyi (BEP) relations, plus Eyring rate constants.

Thermal CO2 hydrogenation network (C1 only, proposal conditions T = 300 C, P = 1 bar):

    R1  H2(g)  + 2*     -> 2 H*                 H2 dissociation
    R2  CO2(g) + *      -> CO2*                 CO2 adsorption
    R3  CO2*   + H*     -> COOH* + *            carboxyl formation
    R4  COOH*  + *      -> CO*   + OH*          C-OH scission
    R5  CO*             -> CO(g) + *            CO desorption        (CO product)
    R6  CO*    + H*     -> CHO*  + *            CO hydrogenation     (gateway to CH4)
    R7  OH*    + H*     -> H2O(g) + 2*          water formation

All adsorption energies share the same gas references (H = H2/2, O = H2O - H2, C = CO - O), so a
reaction energy is just  sum E_ads(products) - sum E_ads(reactants),  with the gas species H2, H2O
and CO at 0 by construction. CO2(g) is not 0: its energy on that scale is -dE(RWGS).

BEP:  Ea = alpha * dE + beta,  clipped to [max(0, dE), ...] so a barrier is never below the
reaction energy or negative. The default (alpha, beta) are generic starting values for late
transition metals, NOT fitted - replace them with literature/DFT-fitted relations before reporting.
"""

import numpy as np

KB = 8.617333262e-5          # eV/K
H_PLANCK = 4.135667696e-15   # eV s

# Energy of CO2(g) on the H2/H2O/CO reference scale = -dE(CO2 + H2 -> CO + H2O).
# Experimental RWGS dH(298 K) = +0.43 eV. Override with your own calculator value if available.
CO2_GAS_DEFAULT = -0.43

# key: (label, reactants, products, alpha, beta, kind)
#   reactants / products: adsorbate names (E_ads looked up) or gas names (energy from GAS)
STEPS = {
    "R1": ("H2 + 2* -> 2H*",          ["H2(g)"],       ["H", "H"],        0.60, 0.40, "surface"),
    "R2": ("CO2 + * -> CO2*",         ["CO2(g)"],      ["CO2"],           0.00, 0.00, "adsorption"),
    "R3": ("CO2* + H* -> COOH*",      ["CO2", "H"],    ["COOH"],          0.50, 0.90, "surface"),
    "R4": ("COOH* -> CO* + OH*",      ["COOH"],        ["CO", "OH"],      0.60, 0.80, "surface"),
    "R5": ("CO* -> CO(g) + *",        ["CO"],          ["CO(g)"],         1.00, 0.00, "desorption"),
    "R6": ("CO* + H* -> CHO*",        ["CO", "H"],     ["CHO"],           0.70, 0.90, "surface"),
    "R7": ("OH* + H* -> H2O(g)",      ["OH", "H"],     ["H2O(g)"],        0.50, 0.80, "surface"),
}

PATHWAYS = {
    # CO2 + H2 -> CO + H2O
    "CO product": ["R1", "R2", "R3", "R4", "R7", "R5"],
    # CO2 + 2 H2 -> *CHO + H2O + *H : the first CH4-committing step; later hydrogenations lumped
    "CH4 route (to *CHO)": ["R1", "R2", "R3", "R4", "R7", "R1", "R6"],
}


def gas_energies(co2_gas=CO2_GAS_DEFAULT):
    """Gas-phase reference energies (eV) on the same scale as the adsorption energies."""
    return {"H2(g)": 0.0, "H2O(g)": 0.0, "CO(g)": 0.0, "CO2(g)": co2_gas}


def default_bep():
    """Placeholder BEP alpha/beta for each step (generic values, not fitted)."""
    return {k: dict(alpha=v[3], beta=v[4]) for k, v in STEPS.items()}


def _energy(species, e_ads, gas):
    return gas[species] if species in gas else e_ads[species]


def reaction_energy(step, e_ads, gas):
    """Reaction energy dE of a step = sum of product energies - sum of reactant energies (eV)."""
    _, reac, prod, *_ = STEPS[step]
    return sum(_energy(s, e_ads, gas) for s in prod) - sum(_energy(s, e_ads, gas) for s in reac)


def activation_energy(dE, alpha, beta, kind):
    """Forward barrier. Adsorption is taken as non-activated; desorption barrier = its dE."""
    if kind in ("adsorption", "desorption"):
        return max(0.0, dE)
    return max(0.0, dE, alpha * dE + beta)


def rate_constant(Ea, T):
    """Harmonic transition-state-theory rate constant k = (kB*T/h) * exp(-Ea / (kB*T)), in 1/s."""
    return KB * T / H_PLANCK * np.exp(-Ea / (KB * T))


def activation_table(e_ads, bep=None, co2_gas=CO2_GAS_DEFAULT, T=573.15):
    """e_ads: {intermediate: E_ads in eV}. Returns a list of dict rows, one per elementary step."""
    bep = bep or default_bep()
    gas = gas_energies(co2_gas)
    rows = []
    for key, (label, reac, prod, _, _, kind) in STEPS.items():
        missing = sorted({s for s in reac + prod if s not in gas and s not in e_ads})
        row = dict(step=key, reaction=label, kind=kind, alpha=bep[key]["alpha"], beta=bep[key]["beta"])
        if missing:
            row.update(dE=None, Ea=None, Ea_rev=None, k_fwd=None, missing=", ".join("*" + m for m in missing))
        else:
            dE = reaction_energy(key, e_ads, gas)
            Ea = activation_energy(dE, bep[key]["alpha"], bep[key]["beta"], kind)
            row.update(dE=dE, Ea=Ea, Ea_rev=Ea - dE, k_fwd=rate_constant(Ea, T), missing="")
        rows.append(row)
    return rows


def energy_profile(rows, pathway):
    """Cumulative energy landscape along a pathway: list of (label, E_state, E_TS or None)."""
    by = {r["step"]: r for r in rows}
    E, points = 0.0, [("start", 0.0, None)]
    for key in PATHWAYS[pathway]:
        r = by[key]
        if r["dE"] is None:
            return points, key
        ts = E + r["Ea"]
        E += r["dE"]
        points.append((key, E, ts))
    return points, None
