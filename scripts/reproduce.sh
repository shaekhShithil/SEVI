#!/usr/bin/env bash
# One task from nothing to a trained and tested policy. Start with an empty data folder.
#
#     bash scripts/reproduce.sh block_pluck
#     bash scripts/reproduce.sh peg_insert                                    # needs Isaac Lab
#     bash scripts/reproduce.sh block_pluck data_dir=/tmp/d run_dir=/tmp/r    # any setting can be added
set -euo pipefail
here=$(dirname "$0")
bash "$here/collect_data.sh" "$@"
bash "$here/train_safety.sh" "$@"
bash "$here/train_policy.sh" "$@"
bash "$here/eval.sh" "$@"
