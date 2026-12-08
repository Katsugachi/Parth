#!/usr/bin/env bash
set -euo pipefail

workspace=${1:-"$HOME/.cache/parth-kd-pilot"}
python=${PYTHON:-python}
mkdir -p "$workspace"
exec 9>"$workspace/pipeline.lock"
flock -n 9

"$python" -u -m scripts.cache_kd_teacher --workspace "$workspace" >>"$workspace/teacher.log" 2>&1
for arm in a b c; do
    "$python" -u -m scripts.train_kd_proxy --workspace "$workspace" --arm "$arm" \
        >>"$workspace/train-$arm.log" 2>&1
    output="$workspace/$arm/eval"
    if [[ ! -f "$output/items.json" ]]; then
        args=()
        if [[ "$arm" == c ]]; then
            args+=(--kd-memory)
        fi
        "$python" -u -m scripts.run_leaderboard_eval "$workspace/$arm/model" --device cuda --dtype float16 \
            --batch-size 24 --output-dir "$output" --item-results "$output/items.json" "${args[@]}" \
            >>"$workspace/eval-$arm.log" 2>&1
    fi
    if [[ ! -f "$workspace/$arm/chat.jsonl" ]]; then
        "$python" -u -m scripts.manual_chat --kd-checkpoint "$workspace/$arm/model" --prompts \
            >"$workspace/$arm/chat.partial" 2>>"$workspace/chat-$arm.log"
        mv "$workspace/$arm/"{chat.partial,chat.jsonl}
    fi
done
"$python" -m scripts.bootstrap_kd "$workspace" | tee "$workspace/bootstrap.log"
