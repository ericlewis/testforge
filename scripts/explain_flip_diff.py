#!/usr/bin/env python3
"""Level 1 Mechanistic Flip Explainer CLI (`HER-57`, `docs/HERB_FLIP_EXPLAINER_API_SPEC.md`).

Compares baseline payload `A` vs perturbed payload `B` across `noul`, `choice`, `score`,
or `box` using either a real `HerbEmbeddingGemma2` checkpoint (`--model-dir` / `--ckpt-dir`)
or an offline deterministic diagnostic head (`--mock-mode`) and emits a
`herb.flip_explainer.level1.v1` JSON receipt.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from testforge.diagnostics.flip_explainer import (  # noqa: E402
    CallableDecisionHeadBackend,
    HerbEG2MechanisticBackend,
    LayerOutputSnapshot,
    ModelTraceOutput,
    explain_flip_diff,
)


def _mock_rule_based_backend(
    payload: Mapping[str, Any],
    *,
    qid: str,
    primitive: str,
    capture_layers: bool = True,
) -> ModelTraceOutput:
    """Offline deterministic 24-layer synthetic decision backend for CLI smoke runs."""
    state_str = json.dumps(payload.get("state", ""), sort_keys=True).lower()
    qs = payload.get("questions") or {}
    qspec = qs.get(qid) if isinstance(qs, Mapping) else {}
    raw_criteria = (qspec or {}).get("criteria") if isinstance(qspec, Mapping) else None

    # Identify positive/negative signals cleanly by semantic content
    bad_terms = ("90 days", "deny", "reject", "contradict", "expired", "forbidden")
    is_perturbed = any(t in state_str for t in bad_terms)
    final_margin = -3.10 if is_perturbed else 2.84

    if primitive == "noul":
        keys = ["true", "false"]
        logits_end = {"true": final_margin / 2.0, "false": -final_margin / 2.0}
    elif primitive == "score":
        keys = [str(i) for i in range(len(raw_criteria))] if isinstance(raw_criteria, list) else ["0", "1", "2"]
        logits_end = {k: (2.2 if (idx == 0 and not is_perturbed) or (idx == len(keys) - 1 and is_perturbed) else -0.8) for idx, k in enumerate(keys)}
    else:
        keys = list(raw_criteria.keys()) if isinstance(raw_criteria, Mapping) else ["approve", "deny"]
        logits_end = {
            k: ((2.8 if (idx == 0 and not is_perturbed) or (idx == 1 and is_perturbed) else -0.6) if idx < 2 else -1.2)
            for idx, k in enumerate(keys)
        }

    layer_outputs: list[LayerOutputSnapshot] = []
    if capture_layers:
        for li in range(24):
            alpha = 1.0 / (1.0 + pow(2.718281828, -0.45 * (li - 13)))
            if is_perturbed:
                l_margin = 0.05 + (final_margin - 0.05) * alpha
            else:
                l_margin = 0.05 + (final_margin - 0.05) * alpha
            if primitive == "noul":
                l_logits = {"true": l_margin / 2.0, "false": -l_margin / 2.0}
            elif primitive == "score":
                l_logits = {
                    k: (l_margin if (idx == 0 and l_margin >= 0) or (idx == len(keys) - 1 and l_margin < 0) else 0.0)
                    for idx, k in enumerate(keys)
                }
            else:
                l_logits = {
                    keys[0]: l_margin if len(keys) > 0 else 0.0,
                    **{k: (0.0 if idx == 1 else -1.0) for idx, k in enumerate(keys[1:], start=1)},
                }
            h_vec = [round(1.0 + alpha * (0.8 if is_perturbed else 0.1), 6), round(alpha, 6)]
            layer_outputs.append(LayerOutputSnapshot(layer=li, logits_by_id=l_logits, hidden_vec=h_vec))

    return ModelTraceOutput(logits_by_id=logits_end, layer_outputs=layer_outputs)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate `herb.flip_explainer.level1.v1` mechanistic diff receipt.")
    p.add_argument("--model-dir", "--ckpt-dir", dest="model_dir", type=Path, default=None, help="HerbEmbeddingGemma2 checkpoint directory.")
    p.add_argument("--baseline-json", type=Path, required=True, help="Baseline request payload JSON file.")
    p.add_argument("--perturbed-json", type=Path, required=True, help="Perturbed request payload JSON file.")
    p.add_argument("--qid", type=str, required=True, help="Question ID to inspect.")
    p.add_argument("--primitive", choices=("noul", "choice", "score", "box"), default=None)
    p.add_argument("--output-json", type=Path, default=None, help="Destination JSON path for the Level 1 receipt.")
    p.add_argument("--skip-causal-replay", action="store_true", help="Emit diagnostic nomination only (`observed_input_edit`).")
    p.add_argument("--specificity-threshold", type=float, default=0.20)
    p.add_argument("--device", default="cpu")
    p.add_argument("--mock-mode", action="store_true", help="Run against deterministic 24-layer offline smoke head.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    baseline = json.loads(args.baseline_json.read_text(encoding="utf-8"))
    perturbed = json.loads(args.perturbed_json.read_text(encoding="utf-8"))

    if args.mock_mode:
        backend = CallableDecisionHeadBackend(_mock_rule_based_backend, model_name="herb-mock-24l")
    elif args.model_dir is not None:
        backend = HerbEG2MechanisticBackend(args.model_dir, device=args.device)
    else:
        raise SystemExit("ERROR: Specify either --model-dir/--ckpt-dir or --mock-mode.")

    receipt = explain_flip_diff(
        baseline,
        perturbed,
        backend=backend,
        qid=args.qid,
        primitive=args.primitive,
        run_causal_replay=not args.skip_causal_replay,
        specificity_threshold=args.specificity_threshold,
    )
    rendered = json.dumps(receipt, indent=2) + "\n"
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
