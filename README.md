# Parth

Small chat assistant LLM. Work in progress.

## Open SLM evaluation

Install with Python 3.11 or newer: `python -m pip install -r requirements-eval.txt`.
For a CPU-only PyTorch wheel, add `--extra-index-url https://download.pytorch.org/whl/cpu`.

```sh
python scripts/run_leaderboard_eval.py HuggingFaceTB/SmolLM2-135M --device cpu --limit 8
```

Remove `--limit` for a full run. Reports are written to `results/open-slm/results.json`
and `results/open-slm/summary.md` by default. The four lm-eval tasks use FP32,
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
