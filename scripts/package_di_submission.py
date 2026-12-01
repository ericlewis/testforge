#!/usr/bin/env python3
"""Validate an official `apolinario/decision-index` run and render turnkey PR + Space submission files.

Strictly local: validates run completeness/compliance and writes copy-ready PR & HF Space
markdown files to `--out-dir`. Never opens external PRs, pushes to Hugging Face, or posts
to Spaces.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class ValidationReport:
    ok: bool
    errors: list[str]
    warnings: list[str]
    public_index: float
    raw_score: float
    breadth_score: float
    completed: int
    ok_rows: int
    unsupported_rows: int
    error_rows: int


def _open_jsonl(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def validate_run_dir(
    run_dir: Path,
    *,
    model_revision: str,
    require_complete: bool = True,
) -> ValidationReport:
    """Validate `scores.json`, `environment.json`, and `results.jsonl(.gz)`."""
    errors: list[str] = []
    warnings: list[str] = []

    if not HEX40_RE.match(model_revision):
        errors.append(f"model_revision must be an exact 40-char lowercase hex SHA, got {model_revision!r}")

    scores_path = run_dir / "scores.json"
    if not scores_path.is_file():
        errors.append(f"Missing required file: {scores_path}")
        return ValidationReport(False, errors, warnings, 0.0, 0.0, 0.0, 0, 0, 0, 0)

    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    if require_complete and scores.get("complete") is not True:
        errors.append(f"scores.json reports complete={scores.get('complete')!r} (must be true)")

    score_block = scores.get("scores") or {}
    public_index = float(scores.get("decision_index", score_block.get("balanced_skill", 0.0)))
    raw_score = float(score_block.get("balanced_raw", 0.0))
    breadth_score = float(score_block.get("breadth_skill", 0.0))
    completed = int(scores.get("completed", 0))

    env_path = run_dir / "environment.json"
    if env_path.is_file():
        env = json.loads(env_path.read_text(encoding="utf-8"))
        prov = env.get("provenance") or env.get("engine_provenance") or {}
        if isinstance(prov, dict):
            if prov.get("on_overflow") not in (None, "error"):
                errors.append(f"environment.json provenance.on_overflow={prov.get('on_overflow')!r} (must be 'error')")
            if prov.get("max_seq_len") is not None and int(prov["max_seq_len"]) < 32768:
                warnings.append(f"max_seq_len={prov['max_seq_len']} < 32768")
    else:
        warnings.append(f"Missing optional environment.json in {run_dir}")

    results_path = run_dir / "results.jsonl.gz"
    if not results_path.is_file():
        results_path = run_dir / "results.jsonl"

    ok_rows = 0
    unsupported_rows = 0
    error_rows = 0
    if not results_path.is_file():
        errors.append(f"Missing results.jsonl.gz / results.jsonl in {run_dir}")
    else:
        with _open_jsonl(results_path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                st = row.get("status")
                if st == "ok":
                    ok_rows += 1
                elif st == "unsupported":
                    unsupported_rows += 1
                elif st == "error":
                    error_rows += 1

    if error_rows > 0:
        errors.append(f"Found {error_rows} status='error' rows in {results_path.name} (must be 0)")

    return ValidationReport(
        ok=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        public_index=public_index,
        raw_score=raw_score,
        breadth_score=breadth_score,
        completed=completed,
        ok_rows=ok_rows,
        unsupported_rows=unsupported_rows,
        error_rows=error_rows,
    )


def render_submission_files(
    report: ValidationReport,
    *,
    model_name: str,
    model_repo: str,
    model_revision: str,
    release_tag: str,
    results_dataset: str,
    results_dataset_sha: str,
    run_subdir: str,
    kit_commit: str,
    hardware_summary: str,
    orders: int = 1,
    pr_number_placeholder: str = "<PR_NUMBER>",
) -> dict[str, str]:
    """Render copy-ready PR and HF Space markdown artifacts from a validated run."""
    short_sha = model_revision[:8]
    ds_short = results_dataset_sha[:7]
    di_str = f"{report.public_index:.2f}"
    raw_str = f"{report.raw_score:.2f}"
    br_str = f"{report.breadth_score:.2f}"
    model_url = f"https://huggingface.co/{model_repo}/tree/{model_revision}"
    scores_url = f"https://huggingface.co/datasets/{results_dataset}/blob/{results_dataset_sha}/{run_subdir}/scores.json"
    run_url = f"https://huggingface.co/datasets/{results_dataset}/tree/{results_dataset_sha}/{run_subdir}"

    table_row = (
        f"| [{model_name} {release_tag}]({model_url}) @ `{short_sha}` (open weights, Apache-2.0) "
        f"| 0.3 | {di_str} | [scores.json]({scores_url}) ([complete run]({run_url})) "
        f"| `testforge.eval.di_herb_engine:HerbEngine` @ `{short_sha}`; kit `{kit_commit}` (0.3) "
        f"| {hardware_summary}; bf16 backbone + fp32 `HybridSetAttentionHead`, PyTorch blocked sliding-window SDPA, `orders={orders}`, calibrated `cal_a`/`cal_b` "
        f"| Text only; 32,768 max input tokens (`on_overflow=\"error\"`, no truncation; {report.ok_rows:,} / {report.completed:,} answered, {report.unsupported_rows} unsupported) |"
    )

    model_readme = f"""# {model_name} (`{release_tag}`)

{model_name} ([`{model_repo}`]({model_url}) @ `{short_sha}`, Apache-2.0) is a 152.9M-parameter bidirectional encoder decision model built on [`dmis-lab/UltraBERT-150M`](https://huggingface.co/dmis-lab/UltraBERT-150M) with a `HybridSetAttentionHead` (`width=384`, 6 heads, FP32) and per-type `LayerScalarMix`. It scores `choice`, `noul`, and `score` questions in a single forward pass (`0` generated tokens).

## Run

```bash
pip install -e ".[transformers]"
PYTHONPATH="src" python -m decision_index pipeline \\
  --edition 0.3 \\
  --engine testforge.eval.di_herb_engine:HerbEngine \\
  --option model={model_repo} \\
  --option revision={model_revision} \\
  --option max_seq_len=32768 \\
  --option orders={orders} \\
  --out {run_subdir}
```

## Submitted run & settings

- **Results:** [`{results_dataset}`]({run_url}) @ `{ds_short}` — public 0.3 index **{di_str}** (raw {raw_str}, breadth {br_str}), `complete: true`, {report.ok_rows:,} / {report.completed:,} scored requests `ok` ({report.unsupported_rows} unsupported, {report.error_rows} errors).
- **Hardware:** {hardware_summary}.
- **Settings:** `bfloat16` backbone, `float32` `HybridSetAttentionHead`, `orders={orders}`, `max_seq_len=32768`, `on_overflow="error"`, built-in `cal_a`/`cal_b` calibration from `decision_config.json`.
- **Limits:** Text only, `32,768` max input tokens, no truncation (`Unsupported` on overflow).
"""

    pr_body = f"""# PR Title
submissions: add {model_name} ({release_tag}), Decision Index 0.3 public run ({di_str})

# PR Body
Adds **{model_name} (`{model_repo}` @ `{model_revision}`, Apache-2.0)** to the Decision Index text leaderboard.

- **Model:** [`{model_repo}`]({model_url}) (`{release_tag}`, 152.9M params, Apache-2.0)
- **Complete 0.3 Public Run:** [`{results_dataset}`]({run_url}) (`complete: true`, {report.ok_rows:,} / {report.completed:,} ok, {report.unsupported_rows} unsupported)
- **Public 0.3 Score:** **{di_str}** (raw {raw_str}, breadth {br_str})
- **Declared Limits:** Text only; `32,768` max input tokens (`max_seq_len=32768`, `on_overflow="error"`, no truncation).
- **Runnable for Private 0.4 Eval:** Supports both in-process `testforge.eval.di_herb_engine:HerbEngine` and `POST /v1/systemone` via shipped `server.py` + `handler.py`.
"""

    space_post = f"""# Discussion Title
{model_name} ({release_tag}, 152.9M encoder) submission — decision-index PR #{pr_number_placeholder}

# Discussion Body
Hi! Submitting **{model_name} (`{model_repo}` @ `{model_revision}`, Apache-2.0)** — a 152.9M-parameter bidirectional encoder decision model (`UltraBERT-150M` + `HybridSetAttentionHead`, 0 generated tokens) — for Decision Index 0.4 private evaluation.

- **GitHub submission PR:** https://github.com/apolinario/decision-index/pull/{pr_number_placeholder}
- **Model weights (public, pinned, Apache-2.0):** {model_url}
- **Complete 0.3 public results dataset (ungated):** {run_url} (`complete: true`, {report.ok_rows:,} / {report.completed:,} ok, {report.unsupported_rows} unsupported, public 0.3 index **{di_str}**)
- **Inference for private run:** Supports both in-process `HerbEngine` and `POST /v1/systemone` via `server.py` + `handler.py` shipped in the model repo (`HERB_MAX_SEQ_LEN=32768 HERB_ON_OVERFLOW=error`).

Happy to help with any setup questions or test any serving script on our side!
"""

    return {
        "submissions_table_row.md": table_row + "\n",
        "submissions_herb150m_README.md": model_readme,
        "pr_body.md": pr_body,
        "space_post.md": space_post,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model-name", default="Herb-150M")
    p.add_argument("--model-repo", default="ericlewis/herb-150m")
    p.add_argument("--model-revision", required=True)
    p.add_argument("--release-tag", default="v1.1.4")
    p.add_argument("--results-dataset", default="ericlewis/herb-150m-decision-index-results")
    p.add_argument("--results-dataset-sha", default="<RESULTS_DATASET_COMMIT_SHA>")
    p.add_argument("--run-subdir", default="runs/herb-150m-v1.1.4")
    p.add_argument("--kit-commit", default="<KIT_COMMIT_SHA>")
    p.add_argument("--hardware", default="1x NVIDIA GB10 (DGX Spark)")
    p.add_argument("--orders", type=int, default=1)
    p.add_argument("--allow-incomplete", action="store_true")
    args = p.parse_args(argv)

    report = validate_run_dir(
        args.run_dir,
        model_revision=args.model_revision,
        require_complete=not args.allow_incomplete,
    )
    if not report.ok:
        for err in report.errors:
            print(f"ERROR: {err}")
        return 1

    files = render_submission_files(
        report,
        model_name=args.model_name,
        model_repo=args.model_repo,
        model_revision=args.model_revision,
        release_tag=args.release_tag,
        results_dataset=args.results_dataset,
        results_dataset_sha=args.results_dataset_sha,
        run_subdir=args.run_subdir,
        kit_commit=args.kit_commit,
        hardware_summary=args.hardware,
        orders=args.orders,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (args.out_dir / name).write_text(content, encoding="utf-8")
    print(json.dumps({"ok": True, "public_index": report.public_index, "files": sorted(files.keys())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
