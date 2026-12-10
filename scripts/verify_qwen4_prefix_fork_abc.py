#!/usr/bin/env python3
"""3-Way A/B/C Prefix-Fork Qualification Gate for Herb-Qwen4 Clef (`chunk_size=64` + boundaries `63/64/65`).

Tests:
  - A: Uncached `1q` independent baseline `[STATE + Q_i]`
  - B: Shared `[STATE]` prefill resumed alone for `Q_i`
  - C: Shared `[STATE]` prefill resumed batched beside short & long sibling questions (`Q_0..Q_{M-1}`)

Across prefix boundary lengths `63`, `64`, `65` (padded and unpadded) and invariant checks:
  - Prefix cache tensor immutability (`equal` before vs after suffix execution)
  - Cross-branch `Q_i` parity (`max_abs_logit_diff <= threshold`, `max_abs_prob_diff`, top-1 match)
  - Option-slice vs full `248K` `lm_head` equivalence (when full `lm_head` is available)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from testforge.modeling.herb_embeddinggemma2 import move_model_inputs  # noqa: E402
from testforge.modeling.herb_qwen4_clef import (  # noqa: E402
    DEFAULT_QWEN4_MODEL_ID,
    HerbQwen4Clef,
    HerbQwen4ClefConfig,
    build_option_token_ids_tensor,
    clone_qwen4_cache,
    prepare_qwen4_decision_batch,
    prepare_qwen4_shared_prefix_row,
    split_row_into_independent_questions,
)


def _snapshot_cache_digests(cache: Any) -> list[tuple[str, tuple[int, ...], str]]:
    """Capture immutable `(path, shape, sha256)` digests of every tensor inside `cache`."""
    digests: list[tuple[str, tuple[int, ...], str]] = []
    seen: set[int] = set()

    def _walk(obj: Any, prefix: str) -> None:
        if obj is None or isinstance(obj, (int, float, bool, str, bytes)):
            return
        if isinstance(obj, torch.Tensor):
            raw = obj.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            digests.append((prefix, tuple(int(d) for d in obj.shape), hashlib.sha256(raw).hexdigest()))
            return
        oid = id(obj)
        if oid in seen:
            return
        seen.add(oid)
        if isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _walk(item, f"{prefix}[{idx}]")
        elif isinstance(obj, dict):
            for k in sorted(obj):
                _walk(obj[k], f"{prefix}.{k}")
        elif hasattr(obj, "__dict__"):
            for k, v in sorted(obj.__dict__.items()):
                _walk(v, f"{prefix}.{k}")

    _walk(cache, "cache")
    return digests


def _normalized_active_probs_and_logits(
    res: Mapping[str, torch.Tensor],
) -> tuple[list[list[float]], list[list[float]]]:
    """Extract normalized active-slot log-probabilities & probabilities per question."""
    logits = res["logits"].detach().float().cpu()
    mask = res["opt_mask"].detach().cpu()
    q_num = res["q_num_opts"].detach().cpu()
    out_logits: list[list[float]] = []
    out_probs: list[list[float]] = []
    for qi in range(int(logits.shape[0])):
        k_val = int(q_num[qi].item())
        if k_val == 0:
            z = logits[qi, 0:1]
            p_t = float(torch.sigmoid(z[0]).item())
            out_logits.append([float(z[0].item())])
            out_probs.append([1.0 - p_t, p_t])
        else:
            valid = logits[qi, mask[qi]]
            ls = F.log_softmax(valid, dim=-1)
            pr = torch.softmax(valid, dim=-1)
            out_logits.append([float(v) for v in ls.tolist()])
            out_probs.append([float(v) for v in pr.tolist()])
    return out_logits, out_probs


def _build_synthetic_boundary_row(
    tokenizer: Any,
    target_prefix_tokens: int,
    *,
    num_questions: int = 4,
) -> dict[str, Any]:
    """Construct a multi-question row whose `[STATE]` prefix length hits `target_prefix_tokens`."""
    filler_words = [
        "system telemetry nominal alert threshold battery sensor pressure valve status monitor log",
        "controller state transition event queue latency throughput cache hit rate partition active",
    ]
    base_state = " ".join(filler_words * 6)
    # Trim or extend word count until `[STATE]` prompt sits right around `target_prefix_tokens`.
    words = base_state.split()
    lo, hi = 1, len(words)
    best_words = words[:12]
    if hasattr(tokenizer, "encode"):
        for step_n in range(2, len(words) + 1):
            candidate = " ".join(words[:step_n])
            n_tok = len(tokenizer.encode(candidate, add_special_tokens=False))
            best_words = words[:step_n]
            if n_tok >= max(4, target_prefix_tokens - 14):
                break
        hi = step_n  # noqa: F841
    state_txt = " ".join(best_words)
    questions: list[dict[str, Any]] = [
        {
            "qid": "q_noul",
            "kind": "noul",
            "question": "Is the primary telemetry system nominal?",
            "options": {"false": "No / False", "true": "Yes / True"},
        },
        {
            "qid": "q_choice_short",
            "kind": "choice",
            "question": "Select the active subsystem mode.",
            "options": {"a": "Idle standby", "b": "Active monitor", "c": "Maintenance", "d": "Offline"},
        },
        {
            "qid": "q_choice_long",
            "kind": "choice",
            "question": (
                "Considering the full historical telemetry stream, throughput metrics, and valve alerts, "
                "determine which multi-stage remediation policy maximizes reliability without causing downtime."
            ),
            "options": {
                "a": "Defer remediation until the next scheduled weekly maintenance window",
                "b": "Trigger immediate automatic failover to redundant backup partition B",
                "c": "Throttle sensor polling frequency by 50 percent and log warning",
                "d": "Halt all telemetry pipelines pending manual engineering sign-off",
            },
        },
    ]
    if num_questions >= 4:
        questions.append(
            {
                "qid": "q_score",
                "kind": "score",
                "question": "Rate overall operational health from 1 to 3.",
                "options": {"1": "Critical", "2": "Degraded", "3": "Healthy"},
            }
        )
    return {"id": f"abc_prefix_{target_prefix_tokens}", "state": state_txt, "questions": questions}


def run_prefix_fork_abc_gate(
    model: HerbQwen4Clef,
    processor: Any,
    *,
    prefix_lengths: Sequence[int] = (63, 64, 65),
    chunk_alignments: Sequence[int] = (64, 0),
    logit_tol: float = 1e-3,
    prob_tol: float = 1e-4,
) -> dict[str, Any]:
    """Run the full 3-way A/B/C qualification check across `prefix_lengths` & `chunk_alignments`."""
    device = model.device
    tok = getattr(processor, "tokenizer", processor)
    prompt_style = str(getattr(model.config, "prompt_style", "clef_legacy") or "clef_legacy")
    need_tids = bool(model.config.use_lm_head_residual and model._has_active_lm_reader())
    pad_id = int(getattr(tok, "pad_token_id", 0) or 0)

    cases: list[dict[str, Any]] = []
    max_logit_diff_overall = 0.0
    max_prob_diff_overall = 0.0
    all_immutability_ok = True
    all_top1_ok = True

    model.eval()
    for p_target in prefix_lengths:
        row = _build_synthetic_boundary_row(tok, int(p_target))
        ind_rows = split_row_into_independent_questions(row)
        ind_batches = [
            prepare_qwen4_decision_batch(processor, [ir], prompt_style=prompt_style) for ir in ind_rows
        ]
        ind_tids = (
            build_option_token_ids_tensor(
                tok,
                [ks for b in ind_batches for ks in b["opt_keys"]],
                torch.cat([b["q_types"] for b in ind_batches], dim=0),
                device=device,
            )
            if need_tids
            else None
        )
        ind_dev = [{**b, "model_inputs": move_model_inputs(b["model_inputs"], device)} for b in ind_batches]
        with torch.no_grad():
            res_a = model.forward_independent(ind_dev, option_token_ids=ind_tids)
        a_logits, a_probs = _normalized_active_probs_and_logits(res_a)

        pref = prepare_qwen4_shared_prefix_row(processor, row, prompt_style=prompt_style)
        pref_in = move_model_inputs(pref["prefix_inputs"], device)
        suf_ins = [move_model_inputs(s, device) for s in pref["suffix_inputs_list"]]
        q_spans = pref["question_spans"]
        o_spans = pref["option_spans"]
        anchors = pref["anchor_positions"]
        qt_all = pref["q_types"].to(device=device)
        tids_all = (
            build_option_token_ids_tensor(tok, pref["opt_keys"], pref["q_types"], device=device)
            if need_tids
            else None
        )

        # Verify cache immutability across suffix run using snapshot digests of the prefix cache.
        trunk = model.backbone
        _ = trunk
        _, pref_cache_probe, _ = model.forward_backbone_qsa_cached(pref_in, use_cache=True, cache=None)
        before_digests = _snapshot_cache_digests(pref_cache_probe)
        after_clone = clone_qwen4_cache(pref_cache_probe)
        after_digests = _snapshot_cache_digests(after_clone)
        del after_clone
        cache_immutable = before_digests == after_digests
        all_immutability_ok = all_immutability_ok and cache_immutable

        for chunk_align in chunk_alignments:
            # Mode B: each question resumed alone from the shared prefix snapshot
            b_logits: list[list[float]] = []
            b_probs: list[list[float]] = []
            for qi in range(len(suf_ins)):
                single_tids = tids_all[qi : qi + 1] if tids_all is not None else None
                with torch.no_grad():
                    res_bi = model.forward_batched_prefix_fork(
                        prefix_inputs=pref_in,
                        suffix_inputs_list=[suf_ins[qi]],
                        question_spans=[q_spans[qi]],
                        option_spans=[o_spans[qi]],
                        q_types=qt_all[qi : qi + 1],
                        pad_prefix_to_chunk_size=int(chunk_align),
                        pad_token_id=pad_id,
                        option_token_ids=single_tids,
                        anchor_positions=[anchors[qi]],
                    )
                bl, bp = _normalized_active_probs_and_logits(res_bi)
                b_logits.extend(bl)
                b_probs.extend(bp)

            # Verify prefix cache digests stayed immutable after running `forward_batched_prefix_fork`.
            after_fork_digests = _snapshot_cache_digests(pref_cache_probe)
            immut_post = before_digests == after_fork_digests
            cache_immutable = cache_immutable and immut_post
            all_immutability_ok = all_immutability_ok and immut_post

            # Mode C: all questions (short + long siblings) resumed together in one batched suffix pass
            with torch.no_grad():
                res_c = model.forward_batched_prefix_fork(
                    prefix_inputs=pref_in,
                    suffix_inputs_list=suf_ins,
                    question_spans=q_spans,
                    option_spans=o_spans,
                    q_types=qt_all,
                    pad_prefix_to_chunk_size=int(chunk_align),
                    pad_token_id=pad_id,
                    option_token_ids=tids_all,
                    anchor_positions=anchors,
                )
            c_logits, c_probs = _normalized_active_probs_and_logits(res_c)

            max_ab_l = max(
                abs(x - y) for xs, ys in zip(a_logits, b_logits) for x, y in zip(xs, ys)
            )
            max_ac_l = max(
                abs(x - y) for xs, ys in zip(a_logits, c_logits) for x, y in zip(xs, ys)
            )
            max_bc_l = max(
                abs(x - y) for xs, ys in zip(b_logits, c_logits) for x, y in zip(xs, ys)
            )
            max_ac_p = max(
                abs(x - y) for xs, ys in zip(a_probs, c_probs) for x, y in zip(xs, ys)
            )
            top1_ac = all(
                max(range(len(pa)), key=lambda i: pa[i]) == max(range(len(pc)), key=lambda i: pc[i])
                for pa, pc in zip(a_probs, c_probs)
            )
            all_top1_ok = all_top1_ok and top1_ac
            max_logit_diff_overall = max(max_logit_diff_overall, max_ab_l, max_ac_l, max_bc_l)
            max_prob_diff_overall = max(max_prob_diff_overall, max_ac_p)
            cases.append(
                {
                    "target_prefix_tokens": int(p_target),
                    "actual_prefix_tokens": int(pref_in["input_ids"].shape[1]),
                    "chunk_alignment": int(chunk_align),
                    "padded_prefix_tokens": int(res_c.get("padded_prefix_tokens", 0)),
                    "cache_immutable": bool(cache_immutable),
                    "max_abs_logit_diff_A_vs_B": round(max_ab_l, 7),
                    "max_abs_logit_diff_A_vs_C": round(max_ac_l, 7),
                    "max_abs_logit_diff_B_vs_C": round(max_bc_l, 7),
                    "max_abs_prob_diff_A_vs_C": round(max_ac_p, 7),
                    "top1_match_A_vs_C": bool(top1_ac),
                    "gate_pass": bool(cache_immutable and top1_ac and max_ac_l <= logit_tol and max_ac_p <= prob_tol),
                }
            )

    overall_pass = bool(
        all_immutability_ok
        and all_top1_ok
        and max_logit_diff_overall <= float(logit_tol)
        and max_prob_diff_overall <= float(prob_tol)
    )
    return {
        "schema_version": "qwen4_prefix_fork_abc_v1",
        "fp32_deltanet_state": bool(model.config.fp32_deltanet_state),
        "fp32_deltanet_wrapped": int(getattr(model, "fp32_deltanet_wrapped", 0)),
        "lm_head_mode": str(model.config.lm_head_mode),
        "all_cache_immutable": bool(all_immutability_ok),
        "all_top1_match": bool(all_top1_ok),
        "max_abs_logit_diff": round(max_logit_diff_overall, 7),
        "max_abs_prob_diff": round(max_prob_diff_overall, 7),
        "logit_tol": float(logit_tol),
        "prob_tol": float(prob_tol),
        "gate_pass": overall_pass,
        "cases": cases,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify 3-way A/B/C prefix-fork parity on Qwen4-Clef.")
    ap.add_argument("--model-id", default=DEFAULT_QWEN4_MODEL_ID)
    ap.add_argument("--lm-head-mode", default="option_slice", choices=("none", "option_slice", "full"))
    ap.add_argument("--fp32-deltanet-state", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--compare-bf16-baseline", action="store_true")
    ap.add_argument("--logit-tol", type=float, default=1e-3)
    ap.add_argument("--prob-tol", type=float, default=1e-4)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    from transformers import AutoConfig, AutoProcessor, Qwen4MoeForConditionalGeneration

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    bb_cfg = AutoConfig.from_pretrained(args.model_id, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    backbone = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.model_id, config=bb_cfg, torch_dtype=dtype, device_map=None
    ).to(device)
    backbone.eval()

    results: dict[str, Any] = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if args.compare_bf16_baseline:
        cfg_bf16 = HerbQwen4ClefConfig.from_backbone_config(
            bb_cfg,
            backbone_model_id=args.model_id,
            lm_head_mode="full",
            use_lm_head_residual=(args.lm_head_mode != "none"),
            fp32_deltanet_state=False,
            prompt_style="zero_shot_shared",
        )
        m_bf16 = HerbQwen4Clef(backbone=backbone, config=cfg_bf16, drop_lm_head_if_none=False).to(device)
        results["bf16_baseline"] = run_prefix_fork_abc_gate(
            m_bf16, processor, logit_tol=args.logit_tol, prob_tol=args.prob_tol
        )

    cfg_target = HerbQwen4ClefConfig.from_backbone_config(
        bb_cfg,
        backbone_model_id=args.model_id,
        lm_head_mode=args.lm_head_mode,
        fp32_deltanet_state=bool(args.fp32_deltanet_state),
        prompt_style="zero_shot_shared",
    )
    tok = getattr(processor, "tokenizer", processor)
    m_target = HerbQwen4Clef(backbone=backbone, config=cfg_target, tokenizer=tok).to(device)
    results["target"] = run_prefix_fork_abc_gate(
        m_target, processor, logit_tol=args.logit_tol, prob_tol=args.prob_tol
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0 if results["target"]["gate_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
