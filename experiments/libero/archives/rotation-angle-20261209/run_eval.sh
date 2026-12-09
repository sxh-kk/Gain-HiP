#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
pids=()
for panel in bowl-rotation milk-rotation; do
    (
        for ((attempt=0; attempt<150; attempt++)); do
            count=$(find "$angle_run/train-data/$panel/records" -name 'family-*.npz' | wc -l)
            if [[ "$count" -eq 52 ]]; then break; fi
            sleep 2
        done
        if [[ "$count" -ne 52 ]]; then
            printf 'Train data incomplete for %s (%s/52)\n' "$panel" "$count" >&2
            exit 1
        fi
        if [[ ! -f "$angle_run/fit/$panel/report.json" ]]; then
            "$angle_runtime/joint-training-venv/bin/python" -B -u "$angle_run/fit_angles.py" \
                --fit "$angle_run/train-data/$panel" --output "$angle_run/fit/$panel"
        fi
    ) >"$angle_run/logs/fit-$panel.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ "$status" -ne 0 ]]; then exit "$status"; fi
"$angle_runtime/collection-venv/bin/python" -B -u "$angle_run/eval_angles.py" \
    --prepare --output "$angle_run" >"$angle_run/logs/protocol.log" 2>&1
pids=()
for panel in bowl-rotation milk-rotation; do
    for shard in 0 1 2; do
        gpu=$shard
        if [[ "$panel" == milk-rotation ]]; then gpu=$((shard + 3)); fi
        CUDA_VISIBLE_DEVICES="$gpu" "$angle_runtime/collection-venv/bin/python" -B -u "$angle_run/eval_angles.py" \
            --output "$angle_run" --panel "$panel" --shards 3 --shard-index "$shard" \
            >"$angle_run/logs/test-$panel-$shard.log" 2>&1 &
        pids+=("$!")
    done
done
trap 'kill "${pids[@]}" 2>/dev/null || true' INT TERM
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
