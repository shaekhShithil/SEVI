# Shared by the scripts in this folder: reads the task and the settings, and runs programs in parallel.
#
# JOBS programs run at the same time. An Isaac Lab simulator with a learning policy needs about 4 GB of memory on the
# graphics card. SEEDS are the policies that learn without the filter, to show the critic how a learner fails.
# Both can be changed:  JOBS=2 SEEDS="1 2" bash scripts/collect_data.sh peg_insert
set -euo pipefail
cd "$(dirname "$0")/.."
TASK=${1:-}
if [ ! -f "configs/$TASK.yaml" ] || [ "$TASK" = default ]; then
    echo "Usage: bash $0 <task> [setting=value ...]"
    echo "Tasks: $(ls configs | grep -v default | sed 's/.yaml//' | xargs)"
    exit 1
fi
EXTRA=("${@:2}")                      # settings, passed on to every program
case $TASK in
    block_pluck) JOBS=${JOBS:-8} SEEDS=${SEEDS:-1 2 3 4 5 6 7 8} THREADS=1 ;;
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
