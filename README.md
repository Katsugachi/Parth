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
