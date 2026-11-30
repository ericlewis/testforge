# TestForge correctness fixes

Implement the fixes below in `/Users/ericlewis/Developer/testforge`. Start from the **current working tree** on `main` (reviewed at `33809af`). It contains uncommitted and untracked implementations, including the ONNX runner, probability metrics, tracking code, and their tests. A fresh checkout of HEAD alone is missing part of the work. Inspect the current diff first and preserve unrelated changes.

The prior review ran the model-enabled CPU suite in an isolated copy: **208 passed, 1 failed**. The failure was `test_skip_dense_masks_and_forward_alias_match_4d_flat` in `tests/test_torch_modules.py`. CUDA precision was traced in code. It still needs hardware verification.

## 1. Protect training data and release exports

- **Training admission.** In `src/testforge/training/train_from_scratch.py`, exercise `parse_tern_parquet_row` with a choice between `foo` and `bar` and gold `{"score_complete":false,"probabilities":{"foo":0.25}}`. Today it admits `[1,0]`. Quarantine explicitly incomplete or partial score maps. Keep complete maps with legitimate zero probabilities eligible. For options with IDs `["z","0"]`, gold label `"0"` must select the second option. Resolve exact IDs across the whole menu before any positional fallback.
- **Quant release verification.** In `deploy/hf_endpoint/export_quants.py`, malformed pipeline output currently gets swallowed by `except KeyError`. Exercise the verify-and-push entry point with a stubbed pipeline returning `{}` and a mocked publisher. Require verification failure and zero publish calls. Check a valid response still passes. Keep this test offline.

## 2. Make each runtime honor the checkpoint

- **Native DI.** In `src/testforge/eval/native_di03_8gpu.py`, use the saved layout, separator policy, and `allow_state_to_single_q` throughout packing and collation, including extra option orders. Compare exact IDs, spans, positions and mask visibility with training for `state_first`, `qo_first`, and `q_state_o`. Cover a tokenizer without a separator token. Thread `--no-bf16` into the model’s inner autocast setting. Assert flag propagation on CPU and check actual operation precision on CUDA when available.
- **ONNX.** In `src/testforge/modeling/onnx_runner.py`, validate both the checkpoint configuration and the selected graph at load. Support or explicitly reject plain rendering, alternate layouts, the learned verify MLM residual, and incompatible intermediate-layer outputs. A scalar-mix checkpoint requires its selected taps. Test the existing lean-format baseline, one mixed-length batch, and an unsupported variant. Compare logits and calibrated probabilities under a stated tolerance appropriate for the graph precision.
- **Plain input and masks.** Pass a choice with omitted instructions through admission, tokenization, collation, and forward. The current plain renderer can leave an empty question span and the collator indexes a padded row with an unpadded Boolean mask. Match the evaluation fallback and cover empty option spans. For the existing failing mask test, use a backbone that actually consumes the mask. Compare attention visibility or logits on valid tokens, including a padded batch where padding content changes.

## 3. Correct the training schedule and measurement reports

- **Permutation training.** Derive optimizer steps from the actual batch plan after twins, token budgets, rank alignment, and gradient accumulation. Eight original rows each with a twin at batch size four must yield four microbatches. Combine triplet grouping and permutation loss in a regression case and verify both objectives receive pairs, or explicitly reject the combination before training.
- **Calibration.** Without usable calibration data, the trainer saves identity coefficients and reports `validation_half_split`. Record an unfitted identity calibrator, or implement and record a genuinely disjoint fit. In `src/testforge/eval/prob_quality.py`, reject/count invalid distributions before normalization. `[NaN,1]` must never score as perfect. For soft-target ECE, accumulate the gold probability of the predicted class. An exact `[0.6,0.4]` prediction against that target should yield zero ECE. Keep modal accuracy separately labeled.
- **Benchmark receipts.** The native evaluator gives every request the same chunk-duration-per-row value as HTTP and total latency. Record chunk duration, row count, and throughput explicitly. Publish request latency percentiles only when individual timings exist. Ensure `src/testforge/tracking.py` preserves that distinction and backfills a real `_o2` run as two orders. Preserve historical receipts and identify affected comparisons by configuration.

## Verification and delivery

Run from a scratch copy of the current tree with the CPU PyTorch, Transformers, PyArrow, SciPy and pytest dependencies available. The repository’s existing minimal virtual environment lacked PyTorch and pytest during review.

```sh
HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONPATH=src python -m pytest -q tests
```

Deliver the fixes and regression tests, the full suite result, and a short list of any checkpoint, CUDA, or ONNX paths still unverified. Use local fixtures and mocked publish calls. A production release or benchmark rerun is a separate decision.
