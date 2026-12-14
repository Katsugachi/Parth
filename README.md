# Parth

Small chat assistant LLM. Work in progress.

## Single-T4 chat experiment

[Lightning instructions](docs/lightning-t4.md) for a private 138M dialogue
fine-tune and blind comparison against the original step-1500 assistant.
This experiment has no verified leaderboard result yet.

## Choice ranking experiments

The [experiment report](docs/choice/README.md) covers the 138M checkpoint,
training recipe, comparisons, limitations and next experiments. The best completed
run scores **30.00** (V3 mixed, rounded) on the historical ArithMark-3 index, up from **21.07**.
The current Open SLM Index requires private ArithMark-4 evaluation.
See the [private checkpoint archive](https://huggingface.co/Katsugachi/parth-ckpt/tree/parth-choice-ranking/choice)
through V2, the [V3 Kaggle outputs](https://www.kaggle.com/code/katsugachi/parth-rank-v3/output) and [verified file hashes](docs/choice/sha256.json).

## Open SLM evaluation

Install with Python 3.11 or newer: `python -m pip install -r requirements-eval.txt`.
For a CPU-only PyTorch wheel, add `--extra-index-url https://download.pytorch.org/whl/cpu`.

```sh
python scripts/run_leaderboard_eval.py HuggingFaceTB/SmolLM2-135M --device cpu --limit 8
```

Remove `--limit` for a full run. By default, `results.json` and `summary.md` are
written under `results/open-slm/<checkpoint-slug-and-hash>/full/` for full runs or
`results/open-slm/<checkpoint-slug-and-hash>/limit-N/` for limited runs. With
`--dtype float16`, those directory names end in `-float16`. Use
`--output-dir` to choose an exact directory. The four lm-eval tasks use FP32,
zero shots, and normalized accuracy. The official ArithMark-3 scorer uses
normalized accuracy and FP32 reference mode; ArithMark-2 uses its official raw
accuracy, with the script's FP32-on-CPU/BF16-on-CUDA precision. ArithMark-2 is
reported but excluded from both leaderboard scores. `--trust-remote-code` is
required for models that provide custom code; use it only for checkpoints you trust.

To run in a private Kaggle session, install the Kaggle CLI, provide `KAGGLE_API_TOKEN`
in the shell environment, and run:

```sh
python scripts/push_kaggle_eval.py YOUR_KAGGLE_USER/parth-eval HuggingFaceTB/SmolLM2-360M
kaggle kernels logs --follow YOUR_KAGGLE_USER/parth-eval
kaggle kernels output YOUR_KAGGLE_USER/parth-eval
```

## Pretraining data

Use Python 3.12 and install `requirements-data.txt`. The pipeline streams
pinned Parquet inputs instead of downloading the corpora wholesale.

```sh
python -m pip install -r requirements-data.txt
RAYON_NUM_THREADS=7 python -m parth.data.pipeline build \
  --output runs/pilot-1b --tokens 1000000000
python -m parth.data.pipeline publish \
  --output runs/pilot-1b --repo Katsugachi/parth-pretrain-tokens --run pilot-1b
python -m parth.data.pipeline verify \
  --repo Katsugachi/parth-pretrain-tokens --run pilot-1b
```

Use an HF write token in `HF_TOKEN` to publish, and a read token to verify or
stream; in Kaggle, inject it from notebook secrets. The uploader refuses public
datasets and existing run names. Keep the dataset private and observe the
original source licenses and attribution in the manifest.

| Source | Target token share |
| --- | ---: |
| Ultra-FineWeb English | 54% |
| FineWeb-Edu 100BT | 24% |
| UltraData-Math L3 synthetic Q&A | 8% |
| Cosmopedia v2 | 8% |
| FineMath 4+ | 4% |
| UltraData-Code L2 Python | 1% |
| UltraChat `train_sft` | 1% |

Both tokenizer sampling and shard generation discard documents that match a
normalized 13-word sequence from ARC-Easy/Challenge, HellaSwag, or PIQA
test/validation data, or from either complete ArithMark release. This is an exact
overlap filter, not a guarantee against paraphrases or overlaps shorter than 13
words. The 32,768-token byte-level BPE splits digits and includes chat-role and
document-end tokens. The builder packs EOS-delimited documents into 2,048-token
sequences (no padding); only the final document may be cut at the rounded-down
budget. The manifest records actual mix, benchmark and source revisions, filter
counts, sequence dimensions, token counts, and checksums.

For larger or parallel builds, split the source files with the same `--seed`
and `--parts`, a different `--part` (0-indexed) per job, and the same
`--tokenizer` pointing to the pilot's `tokenizer.json`. Give each part its
own output directory, budget, and remote run name. Partitions are disjoint by
source file, not by text. If an input runs out, the other inputs absorb its
share. Publish and verify each part before removing its local shards.

Read one verified NumPy `uint16[sequences, sequence_length]` shard at a time
without caching the whole run on the TPU VM:

```python
from parth.data.hub import RemoteRun

run = RemoteRun("Katsugachi/parth-pretrain-tokens", "pilot-1b", revision="COMMIT_SHA")
for shard in run.iter_shards():
    # Batch rows for the trainer, casting IDs to its preferred integer dtype.
    ...
```

### Build the 30B training set

```sh
RAYON_NUM_THREADS=7 python scripts/build_pretraining_parts.py \
  --workspace runs/main-30b --pilot runs/pilot-1b
```

This reuses the pilot tokenizer and builds six approximately 5B-token parts
with seed 83. It reserves all Parquet files opened by the pilot and assigns
each remaining source file to at most one part. It also rejects exact
tokenized pilot documents found in other source files, including a token-prefix
match for the final partial pilot document. This does not detect paraphrases.
The script retains a manifest receipt after each upload and deletes that part's
local payload, keeping about 10 GB of raw shards on disk at a time. If a build
is interrupted before completing a manifest, move its partial part directory
aside before restarting.

## Pretrain and resume

Parth uses a tied-embedding
138,437,376-parameter decoder with rotary embeddings, RMSNorm, SwiGLU and a
2,048-token context. The trainer uses BF16 on eight TPU replicas or FP16 and
gradient scaling on two T4s, with FP32 weights and AdamW state.

### Kaggle: private mounts and automatic chaining

On the VM, install `requirements-train.txt`, `kaggle==2.2.5`, and
`six==1.17.0` into the same Python environment, and authenticate the Kaggle CLI.
Keep `HF_TOKEN` on the VM for downloading HF shards and archiving checkpoints;
Kaggle jobs use neither credentials nor internet access.

```sh
python -m scripts.mirror_kaggle_data --pilot runs/pilot-1b \
  --parts runs/main-30b --workspace runs/kaggle-mirror
python -m scripts.chain_kaggle_pretrain cuda --workspace runs/t4-pilot \
  --tokens 9830400 --session-seconds 320 --timeout 1200 \
  --run pilot-1b --dataset-source katsugachi/parth-pilot-1b-00 \
  --checkpoint-run t4-pilot-native
```

The mirror waits for each 30B part's upload receipt and creates private datasets
of up to 48 shard files each (plus a manifest and tokenizer). For a full run
use `tpu`, list the data runs in order with repeated `--run` options, and mount
their mirrors with repeated `--dataset-source` options. Mount only the
immutable mirrors, not the pilot. The driver targets fixed slugs
`katsugachi/parth-t4-pretrain-pilot` and `katsugachi/parth-pretrain-tpu`.

Each session saves to `/kaggle/working/parth-checkpoint` about every 30 minutes
and again on graceful stop. The VM waits for a successful run, verifies the
output, archives it to the private `Katsugachi/parth-ckpt` repo, then pushes the
next version with the prior output mounted via `kernel_sources`. The mounted
checkpoint must match the expected step. The driver journals progress in its
workspace and stops at the requested budget rounded down to a full batch.
Restart the driver with the same arguments after a VM interruption. It
reconciles an interrupted submission against the latest Kaggle version; do not push
another version to the same slug while it runs. A failed Kaggle session stops
the chain; the last archived checkpoint is still available on HF.
A fresh workspace requires a new `--checkpoint-run` name. To continue an
existing run, keep its original workspace and journal.

When no session or submission is pending, resume pretraining on a larger
budget with `--append-mounted-runs`. Keep the original ordered runs and
dataset sources first, append new ones at the end, and increase `--tokens`.
The trainer verifies that the original mounts still have their saved revisions.

Use `--stop-after-version N` to archive an already submitted session without
launching its successor. Use `--max-sessions N` to cap the number of sessions
completed in the workspace; set it and `--timeout` together to stay within
your remaining accelerator quota. Both controls can change on restart.
If an older journal has already archived a session but lacks
`completed_sessions`, verify its archive history and record the total in the
journal before starting another session with `--max-sessions`.

For a TPU cutover, archive the converted checkpoint in a new checkpoint run
and mirror the identical `latest.json` (with a local state filename) and
`.npz` at the root of a private Kaggle dataset named `parth-checkpoint`.
Start a fresh TPU workspace with `--checkpoint-run` set to that converted run,
`--resume-dataset OWNER/parth-checkpoint`, and the same token runs and mirrors.
Only the first session mounts the checkpoint dataset; later sessions mount
the previous output. Warmup is inherited from the converted schedule.

### Direct HF streaming

Install `requirements-train.txt` on a CUDA PyTorch or TPU JAX machine with
access to the private HF datasets and checkpoint repo:

```sh
python -m parth.train.pretrain tpu --checkpoint-run main-30b-tpu \
  --run main-30b-part-00 --run main-30b-part-01 --run main-30b-part-02 \
  --run main-30b-part-03 --run main-30b-part-04 --run main-30b-part-05
```

The trainer pins the data commit and run order, reads one shard at a time, and
atomically saves the weights, optimizer, current step, and next data row after
about 30 minutes and on graceful stop. Run the same command in the next
session to continue. Each checkpoint run has one writer and must be resumed
on the same backend; JAX and PyTorch checkpoint formats are not interchangeable.
The default 8h40m trainer time limit leaves room for final checkpointing before
Kaggle's 9h limit. A hard kill can lose work since the last durable checkpoint.

The warmup–stable–decay schedule warms up for 100 steps, then holds the peak
learning rate indefinitely. Pass `--decay-steps N` to start cosine decay from the
checkpoint (or add `--checkpoint-run NEW --resume-from OLD` to fork without
changing the stable run). The decay start and length are saved with the
optimizer, so a resumed session continues the same schedule.

### Convert a pretraining checkpoint between CUDA and TPU

```sh
python -m parth.train.convert_checkpoint path/to/cuda/parth-checkpoint path/to/tpu/parth-checkpoint
```

Pass the local directory containing `latest.json` and its state file, and a
new output directory. The same command converts in the opposite direction.
It preserves FP32 weights, both AdamW moments and the optimizer step, data
cursor, schedule, and data identity. CUDA loss scaling is saved for an
immediate round trip; when converting a native TPU save, the CUDA scaler
starts at its default. FP16 and BF16 training are not numerically identical.
To move from a T4 global batch of two rows to eight TPU replicas:

```sh
python -m parth.train.convert_checkpoint path/to/cuda/parth-checkpoint path/to/tpu/parth-checkpoint \
  --batch-rows 8 --checkpoint-run main-tpu
```

The next TPU batch starts at the exact saved row, even when that row is not
divisible by eight. The reported step is the number of full TPU batches
represented by the consumed tokens; the WSD position uses the exact token
cursor. The AdamW update count is retained separately for bias correction.
By default, warmup and decay retain their original token budgets. The next
batch's rate is sampled at its endpoint, and no batch starts at or after the
decay end. Use `--schedule path/to/wsd.json` to
select a TPU-specific WSD configuration (for example
`{"peak": 0.0003, "warmup": 10}`, in TPU batch units).

For offline Kaggle resume, mount the converted `parth-checkpoint` directory
alongside the same pinned data, and pass
`--checkpoint-run main-tpu --kaggle-resume-step STEP` to the TPU trainer
(use the converted `latest.json` step, eight devices, and one row per device
for `--batch-rows 8`). Leave the trainer's schedule overrides unset to use the
converted schedule. Subsequent sessions must match the converted global batch.
The converter does not publish or replace an existing checkpoint run.

## Continued pretraining on teacher text

Use a regular next-token loss on published MiniCPM4 and Qwen3-30B-A3B
rewrites from the pinned Ultra-FineWeb-L3 English multi-style prose config
(55% of tokens), with
Ultra-FineWeb replay (35%) and UltraData-Math L1 web text (10%). This uses
Parth's tokenizer throughout; it uses no teacher weights or logits and
does not source from quiz or benchmark datasets. The builder rejects
recognizable quiz formatting, applies the pinned benchmark n-gram filter,
and drops exact duplicates and high lexical overlap between teacher prose
and organic web replay. It does not use the L3 QA config.
It cannot check the leaderboard's private ArithMark-4 set.

[The board's distillation clarification](https://huggingface.co/spaces/AxiomicLabs/Open_SLM_Leaderboard/discussions/341)
allows teacher-generated text subject to its data and generalization rules.
The student is Parth's own from-scratch, 138.4M-parameter checkpoint, not a
merge. A submission still requires open weights and independent evaluation.

For a 16.8M-token T4 pilot, mount the checksum-verified CUDA conversion of
`Katsugachi/parth-ckpt@1afcde1` (step 1,831,054) under
`WORK/mount/base/parth-checkpoint`. Set `WORK` to a new local workspace and
`TOKENIZER` to the pinned tokenizer from that checkpoint's data run:

```sh
python -m scripts.build_distillation_data --tokenizer "$TOKENIZER" \
  --output "$WORK/mount/l3-distill-16m" --run l3-distill-16m
python -m parth.train.pretrain cuda --mounted-data "$WORK/mount" \
  --local-checkpoints "$WORK/checkpoint" --run l3-distill-16m \
  --checkpoint-run parth-l3-distill-16m --base-run tpu-main-30b-native \
  --base-step 1831054 --devices 1 --batch-per-device 2 --peak-lr 2e-5 \
  --warmup-steps 200 --max-steps 4080
```

`--base-run` initializes only the weights; the optimizer, schedule and
data cursor start fresh. Omit `--sft` for full next-token training.
The manifest records the source revisions, filter counts, teacher and actual
token mixture. Keep the base mount unchanged; save each experiment separately.

For a ~3B-token TPU run, pass `--scaled --tokens 3000000000` to the
builder. Both budgets write only complete blocks at the 55/35/10 ratio.
Mirror the packed output with `scripts.mirror_kaggle_data --run`,
`--source` and the manifest's `kaggle_mirror.revision`.

Start the separate TPU chain with `scripts.chain_kaggle_pretrain tpu --distill`,
the mirror slugs, `--data-manifest /path/to/manifest.json`,
`--base-run tpu-main-30b-native --base-step 1831054`, a
completed Kaggle base kernel reference, and `--base-sha256` from the pinned
HF checkpoint. The chain caps `--tokens` at the actual packed size before
rounding to full TPU batches and verifies the mounted revision against the
manifest. Resuming the same workspace reuses that revision and cap without
needing the manifest again. Use a new `--checkpoint-run` and workspace. Set
`--checkpoint-branch` to an existing HF branch to keep the archive off main.
`--submit-only`
records the submitted version and exits after one status confirmation. Run
again without it to archive to HF and chain from the pinned prior output
rather than reloading the base.

### Matched-token TPU architecture comparison

Build one shared manifest with `scripts.build_distillation_data --matched
--tokens 10000000000 --run matched-10b` and the current tokenizer. The mix is
50% Ultra-FineWeb, 35% L3 English prose (no QA), 10% UltraData-Math L1 and 5%
permissively licensed files from GitHub Code Clean. It uses the same quiz,
benchmark-overlap, exact deduplication and web/prose near-duplicate filters.
Mirror the resulting shards once for both arms.

Use `scripts.chain_kaggle_pretrain tpu --matched-arm a` and `--matched-arm b`
with identical budgets, mirror slugs, and batch and schedule arguments, plus
the same `--data-manifest`. Both start from scratch with seed 17. Arm A is the
138,437,376-parameter default decoder. Arm B has 142,639,616 parameters:
32 layers, width 512, 8 query / 4 KV heads, SwiGLU width 2048 and tied embeddings.
Use separate workspaces and set both `--checkpoint-run` and
`--checkpoint-branch` to `parth-matched-10b-a` or `parth-matched-10b-b` as
appropriate. Create those private HF branches before first submission. Use
`--submit-only` to confirm the first version and exit. To finish an arm
that exceeds one session, resume its journal without `--submit-only`;
if Kaggle will only run one arm at a time, finish A before submitting B.

To build without keeping the local VM awake, run
`python -m scripts.push_kaggle_matched_data` from a clean, pushed checkout.
It submits seven private CPU kernels with a 12-hour timeout, then checks each
submitted version once. Each kernel replays the same canonical, filtered source
stream from its beginning to preserve exact and cross-source near-duplicate
rejection across part boundaries. Only its assigned, nonoverlapping token
range is written. Later parts therefore do more work, up to a full corpus pass.

After all seven versions are complete, run the following from the VM with
Kaggle and HF credentials:

```sh
python -m scripts.launch_kaggle_matched --workspace "$WORK/matched-tpu" \
  katsugachi/parth-matched-build-{00,01,02,03,04,05,06}/1
```

Replace each `/1` with the actual completed version. This fetches only the
manifests, validates the ranges, tokenizer and source agreement, and submits both
TPU arms using the seven versioned CPU outputs directly. The trainer recomputes
the pinned manifest revision before training and verifies each shard checksum
when read. There is no automatic CPU-to-TPU trigger. To finish/resume a TPU arm,
repeat with `--arm a --continue-arm` (or `b`); if quota prevents concurrent
arms, submit the second with `--arm b` after A finishes.

### Continue the 21.08 checkpoint on a T4

Use the CUDA training and evaluation dependencies, an authenticated Kaggle CLI,
and a write token for the private HF checkpoint repository. Save each completed
version's manifest under `$WORK/manifests/NN/matched-part-NN/manifest.json`, e.g.:

```sh
for i in {00..04}; do
  kaggle kernels output "katsugachi/parth-matched-build-$i/1" \
    -p "$WORK/manifests/$i" --file-pattern '(^|/)manifest\.json$' --page-size 200
done
nohup python -u -m scripts.train_t4_continue --workspace "$WORK" \
  --base-file "$BASE/step-000001500.pt" --tokenizer "$TOKENIZER" \
  katsugachi/parth-matched-build-{00,01,02,03,04}/1 > "$WORK/train.log" 2>&1 &
```

`BASE` is a local copy of the native checkpoint at
`Katsugachi/parth-ckpt@7a4e752d183f8763a6d4c7f8e6f23928d713188f`; its SHA-256
and the tokenizer are verified at launch. The worker reads the pinned parts
in order, verifying each shard before use and keeping only one shard cached.
It targets 5B tokens at context 2,048 with a 200-step warmup to `2e-5`, then a
constant rate and a linear decay over the final 15%.

The native checkpoint and atomic cursor are kept under
`$WORK/parth-checkpoint`. To resume after VM interruption, rerun the launch
with the same workspace and append only newly verified, contiguous parts to
the existing refs. At each ~1B-token milestone, training pauses for a private
archive to HF branch `parth-t4-continue` and the full pinned FP16 evaluation
under `$WORK/evaluations`. The default T4 cutoff is December 12, 2026, 00:00
UTC. For migration, `python -m parth.train.convert_checkpoint` can export the
native checkpoint to TPU format. For TPU v5e-8, convert into a directory named
`parth-checkpoint` with `--batch-rows 8`. In the TPU job mount that directory
and the versioned CPU outputs, then run:

```sh
python -m parth.train.pretrain --backend tpu --run matched-10b \
  --matched-kernel-parts --kaggle-data-revision "$MOUNTED_REVISION" \
  --checkpoint-run parth-t4-continue --kaggle-resume-step "$CONVERTED_STEP" \
  --mounted-data /kaggle/input --local-checkpoints /kaggle/working/parth-checkpoint
```

Use the step from the converted `latest.json` and the revision of the whole
selected mount from `verify_manifests(..., allow_prefix=True)`. The TPU trainer
accepts the saved prefix or a longer contiguous prefix with unchanged earlier
manifests; the scratch A/B launcher still requires all seven parts.

To submit that continuation through the resumable Kaggle chain, put the
converted checkpoint's `latest.json` and state file at the root of a private
Kaggle seed dataset, and archive the same checkpoint to the private HF branch
`parth-tpu-continue`. Set the checkpoint run to `parth-tpu-continue` when
converting. Pass the absolute token target from the converted schedule:

```sh
refs=()
for i in {00..05}; do
  refs+=(--data-kernel "katsugachi/parth-matched-build-$i/1")
done
python -m scripts.chain_kaggle_pretrain tpu --workspace "$TPU_WORK" \
  --run matched-10b --tokens "$TARGET_TOKENS" --part-manifests "$WORK/manifests" \
  --checkpoint-run parth-tpu-continue --checkpoint-branch parth-tpu-continue \
  --resume-dataset katsugachi/parth-t4-continue-seed "${refs[@]}" --submit-only
```

Keep the chain workspace. Rerun the same command without `--submit-only` to
archive the finished job and continue from its checkpoint in the next session.

## T4 knowledge-distillation proxy pilot

Use the pinned [SmolLM2-1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B)
FP16 teacher and its 49,152-token tokenizer. The corpus is the matched 50%
Ultra-FineWeb, 35% L3 English multi-style prose (no QA), 10% UltraData-Math L1
and 5% permissively licensed code mix with the same overlap, quiz and dedup
filters. The pilot packs 99,983,360 tokens in 512-token rows (511 prediction
targets per row).

All arms use the same shuffled rows, seed 17, batch size 8, one pass, and
the same warmup and cosine AdamW schedule (peak LR 3e-4). The from-scratch
7-layer, width-384 proxy uses 6 query / 3 KV heads, SwiGLU and tied
embeddings. A is plain next-token CE; B is 50% CE plus 50% teacher KL at
temperature 1. The teacher stores absolute log-probabilities on its top
32 tokens; KL treats the remaining probability as one tail bucket in each
distribution. C adds causal hashed bigram/trigram residual embeddings
to B; all arms start with identical backbone weights. A and B have
30,234,240 parameters each; C has 33,453,696, including both lookup tables
and their projection.

Run from the repo root on a CUDA machine with the eval and corpus dependencies
installed; allow at least 18 GiB of free disk for the cache, checkpoints and
downloaded teacher. Use `PYTHON` to select the environment if needed:

```sh
WORK="$HOME/.cache/parth-kd-pilot"
mkdir -p "$WORK"
nohup bash scripts/run_kd_pilot.sh "$WORK" >>"$WORK/pipeline.log" 2>&1 </dev/null &
```

Repeat the same command after a restart. Finished cache shards are reused
and interrupted shards are redone; each arm resumes from its last atomic
training checkpoint (every 15 minutes and at completion). Each arm gets
the full pinned zero-shot evaluation, ranked per-item hits, and fixed-prompt
greedy and sampling transcripts. The raw pretrained proxies have not been
chat-tuned. The final paired bootstrap is in `bootstrap.log`.

## Post-training and manual chat

Use the tokenizer from the base checkpoint's pinned data run. The SFT builder
interleaves the training splits of
[smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)
(Apache-2.0) and [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (MIT,
math word problems with short worked solutions). It records file revisions,
licenses, rejection counts, and the same 13-word ARC, HellaSwag, PIQA and
ArithMark index used by pretraining. Overlong conversations are dropped rather
than losing their answers. The template uses Parth's existing BOS, role, EOS
and padding IDs; only assistant text and its EOS contribute to loss.

```sh
python -m pip install -r requirements-data.txt
python -m scripts.build_sft_data --tokenizer runs/pilot-1b/tokenizer.json --output runs/sft-v1
python -m parth.data.pipeline publish --output runs/sft-v1 \
  --repo Katsugachi/parth-pretrain-tokens --run sft-v1
python -m scripts.mirror_kaggle_data --workspace runs/kaggle-mirror \
  --run sft-v1 --revision HF_UPLOAD_REVISION
```

For a Kaggle SFT chain, substitute the base step, mirror slug(s), and a token
budget that fits the available full batches (2,048 input positions per row;
this is not a count of supervised tokens). The first session mounts the
completed pretraining kernel's output and starts with its weights but a fresh
optimizer, schedule, and data cursor. The base checkpoint must match the
backend and tokenizer. Subsequent sessions mount the previous **SFT** checkpoint
and restore its state. The fixed, private SFT slugs are
`katsugachi/parth-sft-tpu` and `katsugachi/parth-sft-t4`; they do not replace
pretraining kernels. Use `cuda` and the corresponding completed base kernel for
T4 training. No credentials are used inside kernels.

```sh
python -m scripts.chain_kaggle_pretrain tpu --workspace runs/sft-tpu \
  --run sft-v1 --dataset-source katsugachi/parth-sft-v1-00 \
  --checkpoint-run sft-v1-tpu --base-run main-30b-tpu --base-step BASE_STEP \
  --base-kernel katsugachi/parth-pretrain-tpu --tokens TOKEN_BUDGET
```

For direct HF training, run `python -m parth.train.pretrain tpu --sft --run sft-v1
--checkpoint-run sft-v1-tpu --base-run main-30b-tpu --base-step BASE_STEP`
with the usual authenticated HF environment, or use `cuda` on T4. The default
SFT peak learning rate is 2e-5. Avoid changing options mid-chain; keep the
workspace journal.

```sh
python -m scripts.manual_chat --tokenizer runs/sft-v1/tokenizer.json \
  --run sft-v1-tpu --prompts
```

The fixed fluency suite prints one JSON line per prompt with greedy and seeded
top-k sampled answers. Omit `--prompts` for interactive chat (`/reset`,
`/quit`); set `--temperature 0` for greedy interaction. Use `--checkpoint
PATH/TO/parth-checkpoint` instead of `--run` for a local checkpoint. Run with
JAX for TPU-format checkpoints or PyTorch for CUDA-format checkpoints.
For extra chat-only inference, try `--chat-samples 3` with nonzero temperature.
It prefers a nonrepetitive majority reply when one exists; otherwise it keeps
the first nonrepetitive sample. This costs additional forward passes and does
not affect the leaderboard's multiple-choice likelihood scoring.

## Training throughput

The benchmark trains a 138.4M-parameter Llama-style decoder (32,768-token
vocabulary, 2,048-token sequences) on synthetic tokens. It times full forward,
backward, gradient synchronization, and AdamW steps after warmup. It excludes
compilation, dataset reads, checkpointing, and evaluation.

```sh
python scripts/push_kaggle_throughput.py YOUR_KAGGLE_USER/parth-tpu-throughput tpu
python scripts/push_kaggle_throughput.py YOUR_KAGGLE_USER/parth-gpu-throughput cuda
kaggle kernels output YOUR_KAGGLE_USER/parth-tpu-throughput
```

These jobs use Kaggle's preinstalled JAX on TPU v5e-8 (BF16) or PyTorch on T4 x2
(FP16) and will fail rather than fall back to CPU. Use
`python -m parth.train.throughput --help` to run directly on a matching runtime.
The report gives aggregate tokens/s, tokens at that rate over 20 hours, and
estimated model FLOPs utilization (MFU). MFU uses `6 * parameters + 6 * layers *
width * sequence_length` useful FLOPs/token, including causal attention, and
dense Tensor Core/MXU peaks of 65 TFLOPS per T4 and 197 TFLOPS per v5e chip.
