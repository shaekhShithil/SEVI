#!/usr/bin/env bash
# One task from nothing to a trained and tested policy. Start with an empty data folder.
#
#     bash scripts/reproduce.sh block_pluck
#     bash scripts/reproduce.sh peg_insert                                    # needs Isaac Lab
#     bash scripts/reproduce.sh block_pluck data_dir=/tmp/d run_dir=/tmp/r    # any setting can be added
#
# Up to JOBS programs run at the same time. An Isaac Lab simulator with a learning policy needs about 4 GB of memory on
# the graphics card. SEEDS are the policies that learn without the filter, to show the critic how a learner fails.
set -euo pipefail
cd "$(dirname "$0")/.."
TASK=${1:?Which task? One of: $(ls configs | grep -v default | sed 's/.yaml//' | xargs)}
EXTRA=("${@:2}")
case $TASK in
    block_pluck) JOBS=${JOBS:-8} SEEDS=${SEEDS:-1 2 3 4 5 6 7 8} THREADS=1 ;;
    toy)         JOBS=${JOBS:-4} SEEDS=${SEEDS:-1 2} THREADS=2 ;;
    *)           JOBS=${JOBS:-4} SEEDS=${SEEDS:-1 2 3 4} THREADS=4 ;;
esac
export OMP_NUM_THREADS=$THREADS PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}

say() { echo "[$(date +%H:%M)] $*"; }
run() { python "scripts/$1.py" --task "$TASK" "${@:2}"; }
pids=()
start() {                             # run in the background, at most JOBS at once
    while (( $(jobs -rp | wc -l) >= JOBS )); do sleep 0.5; done
    run "$@" & pids+=($!)
}
finish() {                            # wait for all of them, stop if one failed
    for pid in "${pids[@]}"; do wait "$pid" || { say "A step failed, see the message above"; exit 1; }; done
    pids=()
}
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT

say "1. Record demonstrations, failures, recoveries and attempts of mixed quality"
for ((i = 1; i <= JOBS; i++)); do start collect --part "$i/$JOBS" "${EXTRA[@]}"; done
finish

say "2. Let policies learn without the filter, to see how they fail (simulation only)"
for s in $SEEDS; do start train_online --explore "${EXTRA[@]}" seed="$s"; done
finish

say "3. Train the safety critic and choose the alarm thresholds"
run train_offline "${EXTRA[@]}"

if python - "$TASK" <<'PY'
import sys
from omegaconf import OmegaConf
cfg = OmegaConf.merge(*(OmegaConf.load(f"configs/{name}.yaml") for name in ("default", sys.argv[1])))
sys.exit(cfg.recovery.data != "rescue")
PY
then
    say "4. Let an expert take over at the alarms, and train the recovery policy on what it does"
    for s in $SEEDS; do start collect_rescues "${EXTRA[@]}" seed="$s"; done
    finish
    run train_offline --recovery "${EXTRA[@]}"
fi

say "5. Learn the task online under SEVI, then test the policy"
run train_online "${EXTRA[@]}"
run deploy "${EXTRA[@]}"
say "Done. Videos and results are in the run folder, under $TASK/deploy"
