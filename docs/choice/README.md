# Parth choice ranking · 14 December 2026

**Use V3 mixed for the next experiment.** The 138,437,376-parameter model
scored 29.99504 on the legacy index. V3 mixed and replay continued from
V2 rank with fresh optimizers. Their language scores are close, while mixed
gained 16.9 percentage points on ArithMark-3 relative to replay.

[Private Transformers exports](https://huggingface.co/Katsugachi/parth-ckpt/tree/parth-choice-ranking/choice)
· [Full results and paired counts](scores.json) · [SHA-256 manifest](sha256.json)
· [Small CPU trials](cpu-pilot.json)

## Full evaluations

Percent normalized accuracy, FP32, zero examples in the prompt, lm-eval 0.4.12.
The last column uses the historical ArithMark-3 formula. Each row has 2,376
ARC-Easy, 1,172 ARC-Challenge, 10,042 HellaSwag, 1,838 PIQA and 1,000 math items.

| Export | Training examples | ARC-E | ARC-C | HellaSwag | PIQA | AM3 | Legacy index |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 0 | 47.77 | 28.58 | 36.29 | 65.78 | 39.70 | 21.07 |
| v1-ce | 3,840 | 58.08 | 30.03 | 36.38 | 65.02 | 40.00 | 22.91 |
| v1-rank | 3,840 | 56.23 | 29.86 | 36.48 | 65.40 | 39.70 | 22.71 |
| v2-ce | 27,986 | 58.63 | 31.14 | 36.14 | 64.91 | 40.30 | 23.13 |
| **v2-rank** | **27,986** | **61.41** | **32.59** | **37.62** | **66.81** | **40.10** | **25.44** |
| v3-replay | +27,986 | 62.67 | 33.96 | 38.17 | 66.43 | 40.20 | 25.94 |
| v3-mixed | +27,986 | 62.46 | 34.04 | 38.35 | 66.43 | 57.10 | **30.00** |

The [private V3 output](https://www.kaggle.com/code/katsugachi/parth-rank-v3/output)
contains the mixed and replay folders (v3-mixed and v3-replay in the manifest).
Hugging Face private storage was full, so its archive ends at V2.
The V3 results were checked against all saved item predictions.
Relative to V2 rank, mixed fixed 247 AM3 errors and lost 77 correct answers.
Replay fixed 18 and lost 17. Mixed lost seven net PIQA answers. The mixed
recipe changed three sources together, so this comparison cannot isolate
the effect of arithmetic stories.

The historical baseline described as 21.08 rescored at 21.07255 on CPU.
GPU runs used Kaggle T4s. We matched document hashes or math IDs for every
item and recomputed each accuracy. The [leaderboard](https://huggingface.co/spaces/AxiomicLabs/Open_SLM_Leaderboard)
at revision `f948835c77db6de953b014ac0b0f1f071bedd451` uses private
ArithMark-4. No official score is available for these runs.

For V3 mixed the current index equals **21.7765 + (AM4 − 25) / 3.75**.
Passing 40 requires AM4 above 93.3381% at these language scores. Even a
hypothetical 70% AM4 gives 33.78. Language and arithmetic both need work.

## What changed

* Scaling answer-only cross-entropy (CE) added just 0.23 index points.
  Scaling ranking added 2.73. V2 includes the v1 examples. Both v2 arms
  restarted from the same base, with the same examples in the same order.
  The data mix also shifted as OpenBookQA ran out. This is one seed.
* Against base, v2-rank fixed 454 ARC-Easy items and broke 130. On ARC-Challenge
  the counts were 107 and 60, on HellaSwag 278 and 144, and on PIQA 86 and 67.
  V2-CE scored below base on HellaSwag and PIQA.
* Synthetic math accuracy rose from 39/128 to 115/128 on the practice split.
  Only 30 AM3 errors were corrected and 26 correct answers were lost. The
  separate 512-story CE experiment reached 40.0% AM3 (75 gains, 72 losses).
  Both 256-example CPU trials got 51/128 AM3 versus 52/128 for base.
  These partial runs have no full index. The rotated-question diagnostic in
  the CPU trial tests how much accuracy survives a mismatched prompt.
* Repeated evaluation influenced experiment selection. These results are
  exploratory. Chat quality and repeated-seed variability remain unmeasured.

## Recipe

Start from `Katsugachi/parth-ckpt@7a4e752d183f8763a6d4c7f8e6f23928d713188f`,
assistant SFT step 1,500. The tokenizer has 32,768 entries. Keep all 16 layers
trainable. No architecture changes or additional inference parameters are needed.

1. Shuffle the pinned training splits of SciQ, OpenBookQA, CommonsenseQA,
   SWAG and generated arithmetic with seed 17. Use the repository's 13-word
   overlap filter and short-context checks against public evaluation data.
   Remove duplicate prompts and invalid choices. Limit each sequence to 256
   tokens. A prompt hash selects the development pool. Hold out 128 per
   source and reuse the same 640 examples. Filtering cannot rule out semantic
   duplicates or overlap with private tests.
2. Take 768 per source for v1. For v2 take 6,144 per source except OpenBookQA
   (3,410). Shuffle the combined set. Use a single pass, batches of 8, AdamW
   at a constant 5e-6, default weight decay 0.01, gradient norm cap 1.0,
   FP32 weights and FP16 autocast with loss scaling on GPU.
3. Sum causal log probabilities over each continuation only. Divide by its
   character count for language tasks or answer token count for generated
   equations. Multiply these scores by 10 and apply cross-entropy across
   options. Add 0.2 times the correct continuation's mean token loss.
   The CE control uses just the latter token loss with weight 1.

## Reproduce and load

Use Python 3.12, the private base and tokenizer repositories, and a Kaggle
account for remote runs. Keep credentials in the environment and datasets
private. Review the upstream dataset terms before redistribution. The
export folders contain inference weights and tokenizers. Continuing from
them starts a fresh optimizer. The original native checkpoint remains pinned.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "Katsugachi/parth-ckpt"
options = dict(revision="parth-choice-ranking", subfolder="choice/v2-rank")
tokenizer = AutoTokenizer.from_pretrained(repo, **options)
model = AutoModelForCausalLM.from_pretrained(repo, **options).eval()
```

For V3, use the extracted Kaggle mixed or replay folder as the local model path.
The other Hugging Face subfolders are base, ce256, rank256, story512, v1-ce, v1-rank
and v2-ce. The following local commands train only the strongest recipe.
Use an empty output directory. The evaluator also runs unranked AM2.

```bash
python -m pip install -r requirements-data.txt -r requirements-eval.txt -r requirements-train.txt
python -m scripts.train_choice_pilot 21.08 runs/reproduce --objective rank --per-task 6144
python scripts/run_leaderboard_eval.py runs/reproduce --device cuda --output-dir runs/eval
python -m scripts.score_open_slm runs/eval/results.json
```

For the paired Kaggle run, install the Kaggle CLI and set OWNER to your Kaggle
username. Use new slugs. The second dataset reuses the first model export.

```bash
python -m scripts.push_choice_pilot prepare runs/transfer-v1
python -m scripts.push_choice_pilot upload runs/transfer-v1 --dataset "$OWNER/parth-choice-transfer-v1"
python -m scripts.push_choice_pilot prepare runs/scale-v2 --reuse-base runs/transfer-v1 --per-task 6144
python -m scripts.push_choice_pilot upload runs/scale-v2 --dataset "$OWNER/parth-scale-data-v2"
# Wait for both datasets to be ready before launching.
python -m scripts.push_choice_eval "$OWNER/parth-scale-v2" "$OWNER/parth-choice-transfer-v1" "$OWNER/parth-scale-data-v2" --train runs/transfer-v1 runs/scale-v2
```

## Where to push next

1. **V3 comparison (completed).** Both arms start from v2-rank and
   take 27,986 more examples. Replay reshuffles the previous set. Mixed uses
   12,000 fresh SWAG prompts, 6,000 WinoGrande prompts, 2,400 short arithmetic
   stories and 7,586 replay examples. Seed 31 sets the data order. Compare
   paired changes against v2, especially HellaSwag, PIQA and math. Equal
   example counts can have different token costs.
2. **Test numerical transfer separately.** Hold out entire operations, number
   ranges and story templates. Use plausible distractors for carries, signs
   and units. Compare ranking alone with short worked solutions followed by
   ranking. Reject runs that only improve familiar templates.
3. **Broaden physical reasoning.** Test independently sourced procedural
   examples with plausible wrong steps. Preserve science replay and measure
   forgetting. Replicate the winning change with a second seed before scaling.
   Reserve official AM4 verification for a strong candidate and confirm that
   supervised transfer is eligible under the current rules.

The separate OpenThink TPU trial starts from the original base and optimizes
masked assistant tokens. Validation loss alone cannot establish an index gain.
The TPU job remained queued at the December 14 check.
No weights or scores are attributed to unfinished work.

## Assistant-masked continuation

`scripts.train_chat_transfer` continues a local Parth HF export on assistant
tokens (including the turn-ending EOS). It takes one ranking replay batch out
of every eight optimizer steps; the other steps use assistant-token CE, not
the choice loss. The data builder uses pinned smol-smoltalk chat and rewriting
subsets and Orca Math worked answers, excludes the fixed chat prompts, and
uses the pinned public benchmark overlap filter. Supply the overlap-filtered
`second.json` from `scripts.train_choice_curriculum prepare` for replay.

```bash
python -m scripts.train_chat_transfer prepare "$PARENT" sft-rows.npz
python -m scripts.train_chat_transfer train "$PARENT" masked-sft \
  --data sft-rows.npz --replay "$CURRICULA/second.json" \
  --mid-step 9000 --steps 18000 --lr 1e-5
for checkpoint in mid final; do
  python -m scripts.manual_chat --hf-checkpoint "masked-sft/$checkpoint" --prompts
  python -m scripts.run_leaderboard_eval "masked-sft/$checkpoint" \
    --device cuda --dtype float32 --batch-size 32 --output-dir "eval-$checkpoint"
done
```

These scores are historical; public overlap filtering does not verify private
ArithMark-4 separation or supervised-transfer eligibility.


## V4 quantitative ranking

[Kaggle run](https://www.kaggle.com/code/katsugachi/parth-quant-v4) was queued on December 14.
Both arms continue V3 mixed with 20,480 new quantitative questions and
8,192 examples sampled from the V2 training set. In each group of four,
one quantity varies. The balanced arm reuses the four correct answers as
the option set, so every option is correct once. The near arm draws three
nearby incorrect numbers per question. Both arms see the same correct
continuations, order, replay and optimizer settings. The distractor distances
also differ, so a win would apply to the complete policy. The new math
examples use token normalization. The original 640-item development set
is unchanged.

Use the original V3 run output in runs/parth-rank-v3 and the prepared V3
curriculum in runs/rank-v3. The parent result must match the mounted
checkpoint report. Run these commands only for a new experiment.

```bash
python -m scripts.prepare_quantitative
python -m scripts.push_choice_pilot upload runs/quant-v4 --dataset "$OWNER/parth-quant-data-v4"
# After the dataset becomes ready
python -m scripts.push_choice_eval "$OWNER/parth-quant-v4" "$OWNER/parth-quant-data-v4" "$OWNER/parth-rank-v3" --quant runs/quant-v4
```
