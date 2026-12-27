#!/usr/bin/env bash
# Step 5: learn the task online under SEVI. Needs the critic and the recovery policy of train_safety.sh.
#
#     bash scripts/train_policy.sh block_pluck
#     bash scripts/train_policy.sh block_pluck seed=1 online.steps=50000
source "$(dirname "$0")/common.sh"

say "5. Learn the task online under SEVI"
run train_online "${EXTRA[@]}"
