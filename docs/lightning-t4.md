# Parth • one private Lightning T4 run

Run **one** training job. Leave the separate Kaggle pilot alone. Use a private
Studio with Python 3.11 or 3.12, CUDA PyTorch 2.6 or newer and 6 GB free disk.
Keep all outputs private. Do not upload weights, commit generated files,
submit to a leaderboard or run a hyperparameter sweep.

## 1. Prepare on CPU

The Studio needs a **KAGGLE_API_TOKEN** secret with read access to the two
private datasets below. Set it in the Studio secret manager and expose it
as an environment variable. Do not paste it into a terminal, chat, or git.
No HF write key or Lightning API key is needed. Alternatively place the two
extracted dataset directories at the indicated paths and skip the downloads.

From a fresh Studio terminal, run these commands with Bash. Use the same
persistent project directory after changing machines.

```bash
set -e
git clone https://github.com/Katsugachi/Parth.git parth-t4
cd parth-t4
git rev-parse HEAD
umask 077
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install 'transformers==4.57.6' 'tokenizers==0.22.2' 'huggingface-hub==0.36.0' 'numpy>=1.26,<3' 'pyarrow>=16' pyahocorasick 'kaggle==2.2.5'
mkdir -p runs/lightning/{parent,reference}
kaggle datasets download katsugachi/parth-human-chat-data-v1 -p runs/lightning/parent --unzip
kaggle datasets download katsugachi/parth-choice-transfer-v1 -p runs/lightning/reference --unzip
python -m scripts.lightning_t4 prepare
```

Stop on any failure. The last command verifies the two pinned manifests,
downloads one public SmolTalk shard, checks its SHA-256 and reproduces the
screened token matrix from the checked-in row indices. Expect 9,219 training
conversations and 1,470,010 supervised tokens. Resolve missing credentials or any checksum error on CPU.
The reference dataset contains an unused choices file. Its contents are
hashed for integrity and never passed to the model.

## 2. Train once

Select **one T4** only after preparation succeeds. Set a Studio auto-stop
timer if available. Reopen Bash in the repo root and run the block below.
The timeout caps the training process at 45 minutes. It cannot shut down
the Studio. **Switch back to CPU immediately on completion or failure.**

```bash
source .venv/bin/activate
set -eo pipefail
nvidia-smi
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  timeout -k 30s 45m python -u -m scripts.lightning_t4 train 2>&1 | tee -a runs/lightning/training.log
```

An existing trial directory prevents accidental retraining. If interrupted,
report the last completed validation and the exit code. Do not overwrite
or relaunch. A matching checkpoint and report can still be evaluated.
If no checkpoint beats the starting loss, report that outcome and stop.

## 3. Review on CPU

```bash
source .venv/bin/activate
OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 python -m scripts.lightning_t4 evaluate
```

Read only `runs/lightning/trial/blind/review.json` first. For each of the
12 prompts, independently grade both answers in display order. Put the
grades in `runs/lightning/trial/blind/judgments.json`, a JSON object with
the same prompt keys and two strings per key, e.g. `"inventory": ["both", "fail"]`.
The order is shuffled separately for every prompt. Ties are fine.

- `fluent` means coherent and complete without repetition, but incorrect or unhelpful.
- `useful` means grounded, correct and follows the request, but awkwardly phrased.
- `both` means fluent and useful. Concise fragments can qualify when requested.
- `fail` means neither.

Freeze those grades before inspecting `extended.json`. Note separately
whether more space resolved cutoffs or led to repetition. Short answers
are capped at 72 generated tokens, extended ones at 320. Then unblind.

```bash
python -m scripts.score_chat_review runs/lightning/trial/blind
cat runs/lightning/trial/{report,context}.json
```

Return the git SHA, elapsed GPU time, report, context scores, blind counts
and representative wins and failures **privately** to the owner. Retain
`runs/lightning/trial/best/` in the private Studio. A candidate should
improve on the reference's count of answers graded both without losing
grounding or introducing repetition. This small screen cannot prove a
leaderboard gain.

## Why this recipe

The 138,437,376-parameter parent is Parth step 183105, before the historical
chat and multiple-choice adaptations. The original step-1500 chat model
scores 2.0704 nats per assistant token on 94 held-out human conversations
versus 2.3090 for the parent. It also benefits more from seeing the correct
prompt in a paired prompt-swap test. Lower real-prompt loss and a larger
swapped-minus-real gap are encouraging, but word copying can increase the gap.

The new mix adds 4,700 replies capped at 192 tokens, 1,800 multi-turn dialogues and 1,500
rewrites from the general synthetic [SmolTalk subset](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)
to 1,219 reviewed human [OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst2)
conversations. The separate Kaggle pilot uses only the human rows.
The additional rows teach concise answers, follow-ups and editing. Each
conversation has equal loss weight within its batch, so long answers
cannot dominate simply by length. Only assistant tokens including EOS
are supervised. One shuffled pass, 512-token context, batch 8, AdamW, peak 2e-5, 5% warmup,
cosine decay, gradient clipping at 1 and FP16 autocast with FP32 weights.
Select the lowest held-out human assistant-token loss every 289 batches
and at the end. Stop if it rises more than 0.03 above the best.

No SWAG, ranking replay, benchmark train splits or generated arithmetic
drills are added. The screen rejects common multiple-choice formats,
exact normalized probe turns and public benchmark overlaps using the
repo's 13-word and short-context filters. The public evaluation data
serves only to exclude rows. The filter cannot rule out paraphrases,
pretraining exposure or overlap with private ArithMark-4. Eligibility
and the current Open SLM Index remain unverified.

For audit only, `python -m scripts.lightning_data` rebuilds the public row
index with the original private parent at `runs/human-v1` and the full
benchmark exclusion matcher. This requires more CPU RAM and is unnecessary
for a normal run. Do not regenerate or tune the index on review answers.
