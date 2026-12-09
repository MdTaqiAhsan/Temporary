#!/bin/bash
# Keep run_metals_local.sh going until every metal in METALS has results (steps.csv), restarting it if it dies
# (crash, out of memory, killed). Every restart resumes: finished species and NEB bands are skipped.
cd "$(dirname "$0")"
export METALS=${METALS:-Ni:111 Fe:110 Co:001 Zn:001}
done_all() { for spec in $METALS; do [ -f "reaction_runs/${spec%%:*}${spec##*:}/steps.csv" ] || return 1; done; }
for attempt in $(seq 1 40); do
  done_all && { echo "[$(date '+%F %T')] WATCHDOG: all metals finished ($METALS)"; exit 0; }
  echo "[$(date '+%F %T')] WATCHDOG: attempt $attempt"
  bash run_metals_local.sh
  done_all || sleep 60
done
echo "[$(date '+%F %T')] WATCHDOG: gave up after 40 attempts"
