#!/bin/bash
# Run the CO2 -> C1 network on several metals one after another on the local GPU (one GPU job at a time).
# Which metals: METALS="Ni:111 Fe:110" bash run_metals_local.sh   (default: all four)
# Same settings as reaction_runs/Cu111 (neb_steps 300). Resumable: re-run this script to continue.
cd "$(dirname "$0")"
for spec in ${METALS:-Ni:111 Fe:110 Co:001 Zn:001}; do
  metal=${spec%%:*}; facet=${spec##*:}; run=reaction_runs/${metal}${facet}
  echo "[$(date '+%F %T')] === $metal($facet) -> $run"
  [ -f "$run/config.json" ] || python reaction_network.py init "$run" --host "$metal" --facet "$facet" --neb-steps 300
  python reaction_network.py all "$run" || echo "[$(date '+%F %T')] $metal FAILED (exit $?)"
  python reaction_network.py status "$run"
done
echo "[$(date '+%F %T')] ALL DONE"
