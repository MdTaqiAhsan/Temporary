#!/bin/bash
# Extra NEB start configurations (c3-c5) for the Ni(111) steps flagged by deliverables/audit_barriers.py.
cd "$(dirname "$0")"
echo "[$(date '+%F %T')] Ni extra configs start"
python reaction_network.py neb reaction_runs/Ni111 --only R2 R6 R12 R13 R14
python reaction_network.py kinetics reaction_runs/Ni111
echo "[$(date '+%F %T')] Ni extra configs DONE"
