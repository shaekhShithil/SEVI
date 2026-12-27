#!/usr/bin/env bash
# Steps 1 and 2: record the data for the safety critic.
#
#     bash scripts/collect_data.sh block_pluck
source "$(dirname "$0")/common.sh"

say "1. Record demonstrations, failures, recoveries and attempts of mixed quality"
for ((i = 1; i <= JOBS; i++)); do start collect --part "$i/$JOBS" "${EXTRA[@]}"; done
finish

say "2. Let policies learn without the filter, to see how they fail (simulation only)"
for s in $SEEDS; do start train_online --explore "${EXTRA[@]}" seed="$s"; done
finish
