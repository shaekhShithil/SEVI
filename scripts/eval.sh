#!/usr/bin/env bash
# Step 6: run a trained policy under SEVI. Saves videos and counts successes and accidents.
#
#     bash scripts/eval.sh block_pluck                                  # your policy, or else the downloaded one
#     bash scripts/eval.sh block_pluck models/block_pluck --episodes 5
FOLDER=""
if [ -n "${2:-}" ] && [ -d "$2" ]; then FOLDER=$(cd "$2" && pwd); set -- "$1" "${@:3}"; fi
source "$(dirname "$0")/common.sh"

if [ -z "$FOLDER" ]; then
    RUNS=runs
    for setting in "${EXTRA[@]}"; do case $setting in run_dir=*) RUNS=${setting#run_dir=} ;; esac; done
    FOLDER=$RUNS/$TASK
    [ -f "$FOLDER/policy.pt" ] || FOLDER=models/$TASK
fi
if [ ! -f "$FOLDER/policy.pt" ]; then
    echo "No trained policy for $TASK. Train one with scripts/reproduce.sh, or get ours with scripts/download_models.sh"
    exit 1
fi
say "6. Test the policy in $FOLDER"
run deploy --run "$FOLDER" "${EXTRA[@]}"
say "Done. Videos and results are in $FOLDER/deploy"
