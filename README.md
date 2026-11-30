# Parth

Small chat assistant LLM. Work in progress.

## Open SLM evaluation

Install with Python 3.11 or newer: `python -m pip install -r requirements-eval.txt`.
For a CPU-only PyTorch wheel, add `--extra-index-url https://download.pytorch.org/whl/cpu`.

```sh
python scripts/run_leaderboard_eval.py HuggingFaceTB/SmolLM2-135M --device cpu --limit 8
```

Remove `--limit` for a full run. By default, `results.json` and `summary.md` are
written under `results/open-slm/<checkpoint-slug-and-hash>/full/` for full runs or
`results/open-slm/<checkpoint-slug-and-hash>/limit-N/` for limited runs. Use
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

Install `requirements-train.txt` in a CUDA PyTorch or TPU JAX runtime (use the
Kaggle accelerator image for the matching backend). Parth uses a tied-embedding
138,437,376-parameter decoder with rotary embeddings, RMSNorm, SwiGLU and a
2,048-token context. The trainer uses BF16 on eight TPU replicas or FP16 and
gradient scaling on two T4s, with FP32 weights and AdamW state.

```sh
python -m parth.train.pretrain tpu --checkpoint-run main-30b-tpu \
  --run main-30b-part-00 --run main-30b-part-01 --run main-30b-part-02 \
  --run main-30b-part-03 --run main-30b-part-04 --run main-30b-part-05
```

For Kaggle, run `python scripts/push_kaggle_pretrain.py OWNER/SLUG tpu ...` with
the same trainer flags. Use `cuda` instead of `tpu` for T4 x2. Attach the
Kaggle secret named `HF_TOKEN` to the kernel; it needs data read and checkpoint
write access. The private checkpoint repo defaults to `Katsugachi/parth-ckpt`.
The trainer pins the data commit and run order, reads one shard at a time, and
atomically saves the weights, optimizer, current step, and next data row after
about 30 minutes and on graceful stop. Run the same command in the next
session to continue. Each checkpoint run has one writer and must be resumed
on the same backend; JAX and PyTorch checkpoint formats are not interchangeable.
The default trainer time limit is 8h40m to leave room for the last upload before
Kaggle's 9h limit. A hard kill can lose work since the last completed upload.

The warmup–stable–decay schedule warms up for 100 steps, then holds the peak
learning rate indefinitely. Pass `--decay-steps N` to start cosine decay from the
checkpoint (or add `--checkpoint-run NEW --resume-from OLD` to fork without
changing the stable run). The decay start and length are saved with the
optimizer, so a resumed session continues the same schedule.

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
