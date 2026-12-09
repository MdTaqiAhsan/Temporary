"""Reliability audit of every surface-step barrier in every reaction run (reads finished results only, no GPU).

For each step it looks at the configuration the kinetics used (lowest Ea, converged ones preferred) and flags:
  rejected_all     no valid NEB at all (barrier missing)
  not_converged    the chosen band did not reach fmax
  spike            one image is > 1 eV above BOTH neighbours: an interpolation clash, not a real barrier
  very_high        Ea_NEB > 3 eV (implausible for a C1 hydrogenation / scission step on a metal)
A barrier is 'reliable' only with none of these flags. Writes deliverables/barrier_audit.csv.

python deliverables/audit_barriers.py [RUN ...]      (default: every folder in reaction_runs/)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def audit(run):
    rd = os.path.join(ROOT, "reaction_runs", run)
    steps = pd.read_csv(os.path.join(rd, "steps.csv"))
    rows = []
    for r in steps[steps.type == "surface"].itertuples():
        bands = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(rd, "neb", f"{r.step}__c*.json")))]
        ok = [b for b in bands if b.get("status") == "ok"]
        flags = []
        chosen = None
        if not ok:
            flags.append("rejected_all")
        else:
            conv = [b for b in ok if b.get("neb_converged")]
            chosen = min(conv or ok, key=lambda b: b["Ea_fwd"])
            E = np.array(chosen.get("energies", []))
            if not chosen.get("neb_converged"):
                flags.append("not_converged")
            if len(E) >= 3:
                inner = E[1:-1]
                left, right = E[:-2], E[2:]
                if np.any((inner - left > 1.0) & (inner - right > 1.0)):
                    flags.append("spike")
            if chosen["Ea_fwd"] > 3.0:
                flags.append("very_high")
        rows.append(dict(run=run, step=r.step, reaction=r.reaction, dE=r.dE, Ea_used=r.Ea_fwd,
                         Ea_neb=chosen["Ea_fwd"] if chosen else np.nan, configs_ok=len(ok), configs=len(bands),
                         n_converged=sum(bool(b.get("neb_converged")) for b in ok),
                         flags=",".join(flags), reliable=not flags))
    return rows


if __name__ == "__main__":
    runs = sys.argv[1:] or sorted(d for d in os.listdir(os.path.join(ROOT, "reaction_runs"))
                                  if os.path.exists(os.path.join(ROOT, "reaction_runs", d, "steps.csv")))
    df = pd.DataFrame([row for run in runs for row in audit(run)])
    df.to_csv(os.path.join(ROOT, "deliverables", "barrier_audit.csv"), index=False)
    for run, g in df.groupby("run", sort=False):
        bad = g[~g.reliable]
        print(f"{run}: {g.reliable.sum()}/{len(g)} reliable; flagged: " +
              ("; ".join(f"{b.step} {b.Ea_used:.2f} eV [{b.flags}]" for b in bad.itertuples()) or "none"))
