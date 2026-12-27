#!/usr/bin/env bash
# Steps 3 and 4: train the safety critic and the recovery policy. Needs the data of collect_data.sh.
#
#     bash scripts/train_safety.sh block_pluck
source "$(dirname "$0")/common.sh"

say "3. Train the safety critic and choose the alarm thresholds"
run train_offline "${EXTRA[@]}"

if python - "$TASK" <<'PY'            # With recovery.data=recovery, step 3 has already trained the recovery policy.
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
