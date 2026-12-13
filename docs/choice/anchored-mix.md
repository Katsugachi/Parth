# Bounded anchored chat and reasoning trial

Use the original `mix-combined` export as `$PARENT`, the prepared
`sft-rows.npz` as `$SFT_ROWS`, and `curricula/second.json` as `$REPLAY`.
The [choice recipes](README.md) document both input builders.

```bash
PROBES=docs/choice/anchored-probes.json
mkdir "$OUT"
python -m scripts.train_anchored_mix train "$PARENT" "$OUT/final" \
  --data "$SFT_ROWS" --replay "$REPLAY" --probes "$PROBES" \
  --lr 3e-6 --steps 4000 --seconds 1020
python -m scripts.run_leaderboard_eval "$OUT/final" --device cuda --dtype float32 \
  --batch-size 32 --output-dir "$OUT/eval" --item-results "$OUT/eval/items.json"
python -m scripts.train_anchored_mix probe "$PARENT" --probes "$PROBES" > "$OUT/parent-probes.jsonl"
python -m scripts.train_anchored_mix probe "$OUT/final" --probes "$PROBES" > "$OUT/final-probes.jsonl"
```

Each optimizer step accumulates gradients from four chat rows, four worked-math
rows, and two ranking replay rows. The assistant loss in each masked SFT
microbatch is token CE plus mean token KL(parent || student) at assistant
positions, with the parent frozen. The total is `0.65 * chat + 0.35 * math +
0.35 * rank`; the ranking term is unchanged before weighting. The first of the
step or time caps ends the run. For a fixed-step rerun, use the actual steps from
`pilot.json` with a time cap that will not trigger.

The 20 prewritten probes are checked against both SFT partitions and all
eligible rank options for normalized full-prompt or 13-word overlap. Greedy
answers use the same system message and 96-token cap for both models. Label each
answer independently on three binary dimensions:

- **Correct:** materially accurate and consistent with the question; writing
  exercises preserve the requested meaning and details.
- **Helpful:** directly fulfills the request, including requested format or
  length, and offers usable advice when applicable.
- **Fluent:** readable, grammatical, and coherent without truncation or
  distracting repetition. An incorrect answer can still be fluent.

This small qualitative check is not a benchmark; it is not used for model
selection within the run. Historical FP32 scores do not measure private
ArithMark-4 or establish supervised-transfer board eligibility.
