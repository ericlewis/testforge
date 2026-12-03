"""Level 1 Mechanistic Flip Explainer & Causal Verification Replay (`HER-57`).

Implements the contract locked in `docs/HERB_FLIP_EXPLAINER_API_SPEC.md`:
  - `diagnostic` site nomination (`layer_logit_trace`, `token_deltas`, `spatial_delta_box`,
    and `SpatialBoxHeadV3` `delta_mask_stats`) — explicitly non-causal by construction.
  - Unicode scalar `[start, end)` + UTF-16 `[utf16_start, utf16_end)` offset parity over
    raw unescaped `target_text`.
  - Stable `semantic_id`-aligned probability deltas (invariant to option reordering or
    surface label-key shams).
  - Mandatory 3-pass `CausalVerificationReplay` (`edit_replay`, `restore_replay`,
    `matched_control`) outputting strict 3-state `verification_status`:
      - `"observed_input_edit"`
      - `"model_sensitivity_verified"`
      - `"cause_unverified"`
"""

from __future__ import annotations

import copy
import difflib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence


def _compute_box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute IoU for normalized `[top, left, bottom, right]` boxes without importing PIL."""
    top = max(float(a[0]), float(b[0]))
    left = max(float(a[1]), float(b[1]))
    bottom = min(float(a[2]), float(b[2]))
    right = min(float(a[3]), float(b[3]))
    inter = max(0.0, bottom - top) * max(0.0, right - left)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-12 else 0.0

SCHEMA_VERSION = "herb.flip_explainer.level1.v1"

FLIP_CAUSES: tuple[str, ...] = (
    "decisive_evidence",
    "visual_change",
    "option_order_bias",
    "label_prior_shift",
    "spurious_paraphrase",
)

VERIFICATION_STATUSES: tuple[str, ...] = (
    "observed_input_edit",
    "model_sensitivity_verified",
    "cause_unverified",
)

_SEGMENT_RE = re.compile(r"[^\s,;.\n!?]+(?:[ \t]+[^\s,;.\n!?]+){0,3}|[,;.\n!?]+")


def scalar_to_utf16_offset(text: str, scalar_idx: int) -> int:
    """Convert a 0-based Unicode scalar offset into a 0-based UTF-16 code-unit offset."""
    clamped = max(0, min(len(text), int(scalar_idx)))
    return len(text[:clamped].encode("utf-16-le")) // 2


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0 - 1e-15
    if x <= -35.0:
        return 1e-15
    if x >= 0.0:
        e = math.exp(-x)
        return 1.0 / (1.0 + e)
    e = math.exp(x)
    return e / (1.0 + e)


def _softmax_dict(logits_by_id: Mapping[str, float]) -> dict[str, float]:
    keys = list(logits_by_id.keys())
    if not keys:
        return {}
    vals = [float(logits_by_id[k]) for k in keys]
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    total = sum(exps)
    if not math.isfinite(total) or total <= 0.0:
        u = 1.0 / len(keys)
        return {k: u for k in keys}
    return {k: e / total for k, e in zip(keys, exps)}


def _cosine_similarity(a: Sequence[float] | None, b: Sequence[float] | None) -> float:
    if not a or not b or len(a) != len(b):
        return 1.0
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 1.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def _l2_distance(a: Sequence[float] | None, b: Sequence[float] | None) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


@dataclass(frozen=True)
class LayerOutputSnapshot:
    """Per-layer hidden & logit snapshot used strictly for `diagnostic` trace curves."""

    layer: int
    logits_by_id: dict[str, float]
    hidden_vec: list[float] | None = None
    hidden_cosine: float | None = None
    l2_shift: float | None = None


@dataclass
class ModelTraceOutput:
    """Structured output returned by any `DecisionHeadBackend` for baseline/perturbed/replay runs."""

    logits_by_id: dict[str, float]
    probabilities_by_id: dict[str, float] | None = None
    decision: Any = None
    confidence: float | None = None
    layer_outputs: list[LayerOutputSnapshot] = field(default_factory=list)
    box: dict[str, float] | None = None
    box_confidence: float | None = None
    mask_logits: list[list[float]] | None = None


class DecisionHeadBackend(Protocol):
    """Protocol implemented by both real `HerbEmbeddingGemma2` checkpoints and mock test heads."""

    model_name: str

    def predict_trace(
        self,
        payload: Mapping[str, Any],
        *,
        qid: str,
        primitive: str,
        capture_layers: bool = True,
    ) -> ModelTraceOutput: ...


class CallableDecisionHeadBackend:
    """Adapter wrapping an injectable callable `(payload, qid, primitive, capture_layers) -> ModelTraceOutput`."""

    def __init__(
        self,
        predict_fn: Callable[..., ModelTraceOutput],
        *,
        model_name: str = "herb-eg2-omni",
    ) -> None:
        self.predict_fn = predict_fn
        self.model_name = model_name

    def predict_trace(
        self,
        payload: Mapping[str, Any],
        *,
        qid: str,
        primitive: str,
        capture_layers: bool = True,
    ) -> ModelTraceOutput:
        return self.predict_fn(payload, qid=qid, primitive=primitive, capture_layers=capture_layers)


class HerbEG2MechanisticBackend:
    """White-box backend over a real `HerbEmbeddingGemma2` checkpoint (`layers[0..L-1]`, `head`, `box_head`)."""

    def __init__(
        self,
        ckpt_dir: Path | str,
        *,
        device: str = "cpu",
        model_name: str | None = None,
    ) -> None:
        import torch
        from testforge.modeling.herb_embeddinggemma2 import load_eg2_checkpoint

        self._torch = torch
        self._device = torch.device(device)
        dtype = torch.bfloat16 if self._device.type == "cuda" else torch.float32
        self.model, self.processor = load_eg2_checkpoint(
            ckpt_dir,
            dtype=dtype,
            device=self._device,
        )
        self.model.eval()
        self.model_name = model_name or str(ckpt_dir)

    def _run_layer_head_logits(
        self,
        layer_hs: Any,
        question_span: tuple[int, int],
        option_spans: Sequence[tuple[int, int]],
        q_type: int,
    ) -> tuple[list[float], list[float]]:
        torch = self._torch
        hs = layer_hs[0].float()
        qt = torch.tensor([q_type], dtype=torch.long, device=hs.device)
        q_vec = self.model.head.span_pool.pool_spans(hs, [question_span], role="question")
        o_vecs = self.model.head.span_pool.pool_spans(hs, list(option_spans), role="option").unsqueeze(0)
        k = len(option_spans)
        opt_mask = torch.ones((1, k), dtype=torch.bool, device=hs.device)
        q_num = torch.tensor([k], dtype=torch.long, device=hs.device)
        logits = self.model.head.score_pooled(q_vec, o_vecs, opt_mask, qt, q_num)[0, :k]
        pooled = q_vec[0].detach().cpu().tolist()
        return [float(v) for v in logits.detach().cpu().tolist()], [float(v) for v in pooled]

    def predict_trace(
        self,
        payload: Mapping[str, Any],
        *,
        qid: str,
        primitive: str,
        capture_layers: bool = True,
    ) -> ModelTraceOutput:
        from testforge.modeling.herb_embeddinggemma2 import (
            move_model_inputs,
            prepare_eg2_box_input,
            prepare_eg2_decision_batch,
        )

        torch = self._torch
        state = payload.get("state")
        q_spec = _extract_question_spec(payload, qid)
        images = payload.get("images")

        if primitive == "box":
            if self.model.box_head is None:
                raise RuntimeError("Checkpoint has no SpatialBoxHeadV3 (`box_head is None`).")
            if not isinstance(images, Sequence) or len(images) < 1:
                raise ValueError("`box` evaluation requires at least 1 scene image.")
            scene_img = images[0]
            ref_img = images[1] if len(images) > 1 else None
            box_in = prepare_eg2_box_input(
                self.processor,
                scene_image=scene_img,
                exemplar_image=ref_img,
                instructions=str(q_spec.get("instructions") or "Locate the queried target."),
                state=state,
            )
            dev_in = move_model_inputs(box_in["model_inputs"], self._device)
            with torch.inference_mode():
                out = self.model.forward_box(
                    dev_in,
                    scene_image_idx=int(box_in["scene_image_idx"]),
                    ref_image_indices=box_in["ref_image_indices"],
                    question_span=box_in.get("question_span"),
                )
            b = [float(v) for v in out["box"].detach().cpu().tolist()]
            conf_logit = float(out["conf_logit"].detach().cpu().item())
            conf = float(_sigmoid(conf_logit))
            mask_logits = out["mask_logits"].detach().cpu().tolist()
            box_dict = {"top": b[0], "left": b[1], "bottom": b[2], "right": b[3]}
            return ModelTraceOutput(
                logits_by_id={"present": conf_logit},
                probabilities_by_id={"present": conf},
                decision=box_dict if conf >= 0.5 else None,
                confidence=conf,
                box=box_dict,
                box_confidence=conf,
                mask_logits=mask_logits,
            )

        options_raw = _resolve_raw_options(q_spec, primitive)
        item: dict[str, Any] = {
            "state": state,
            "question": str(q_spec.get("instructions") or q_spec.get("question") or ""),
            "options": options_raw,
            "kind": primitive,
        }
        if images:
            item["images"] = list(images) if isinstance(images, Sequence) else [images]
        if payload.get("audio") is not None:
            item["audio"] = payload["audio"]

        batch = prepare_eg2_decision_batch(self.processor, [item])
        dev_in = move_model_inputs(batch["model_inputs"], self._device)
        qt = batch["q_types"].to(device=self._device)
        q_span = batch["question_spans"][0]
        o_spans = batch["option_spans"][0]
        o_keys = batch["option_keys"][0]
        q_type_int = int(qt[0].item())

        layers = self.model._text_layers()
        n_layers = len(layers)
        wanted = set(range(n_layers)) if capture_layers else (
            set(self.model.head.scalar_mix.selected_indices)
            if self.model.head.scalar_mix is not None
            else {n_layers - 1}
        )
        captured: dict[int, Any] = {}
        handles: list[Any] = []

        def _hook_for(li: int):
            def _fn(_mod: Any, _inp: Any, out: Any) -> None:
                captured[li] = out[0] if isinstance(out, tuple) else out

            return _fn

        with torch.inference_mode():
            try:
                for li in sorted(wanted):
                    handles.append(layers[li].register_forward_hook(_hook_for(li)))
                self.model.backbone(**dev_in, output_hidden_states=False, return_dict=True)
            finally:
                for h in handles:
                    h.remove()

            # Compute exact final model logits using the configured ScalarMix / final layer readout
            if self.model.head.scalar_mix is not None:
                mixed = self.model.head.scalar_mix(
                    captured,
                    q_types=qt if self.model.head.per_type_scalar_mix else None,
                ).float()
            else:
                mixed = captured[n_layers - 1].float()

            q_vec = self.model.head.span_pool.pool_spans(mixed[0], [q_span], role="question")
            o_vecs = self.model.head.span_pool.pool_spans(mixed[0], list(o_spans), role="option").unsqueeze(0)
            k = len(o_spans)
            opt_mask = torch.ones((1, k), dtype=torch.bool, device=self._device)
            q_num = torch.tensor([k], dtype=torch.long, device=self._device)
            final_logits_t = self.model.head.score_pooled(q_vec, o_vecs, opt_mask, qt, q_num)[0, :k]
            final_logits = {
                str(ok): float(lv)
                for ok, lv in zip(o_keys, final_logits_t.detach().cpu().tolist())
            }

            layer_outputs: list[LayerOutputSnapshot] = []
            if capture_layers:
                for li in range(n_layers):
                    l_logits, h_vec = self._run_layer_head_logits(
                        captured[li], q_span, o_spans, q_type_int
                    )
                    layer_outputs.append(
                        LayerOutputSnapshot(
                            layer=li,
                            logits_by_id={str(ok): float(lv) for ok, lv in zip(o_keys, l_logits)},
                            hidden_vec=h_vec,
                        )
                    )

            box_dict = None
            box_conf = None
            mask_logits = None
            if images and self.model.box_head is not None:
                scene_img = images[0]
                ref_img = images[1] if len(images) > 1 else None
                box_in = prepare_eg2_box_input(
                    self.processor,
                    scene_image=scene_img,
                    exemplar_image=ref_img,
                    instructions=item["question"],
                    state=state,
                )
                b_dev = move_model_inputs(box_in["model_inputs"], self._device)
                b_out = self.model.forward_box(
                    b_dev,
                    scene_image_idx=int(box_in["scene_image_idx"]),
                    ref_image_indices=box_in["ref_image_indices"],
                    question_span=box_in.get("question_span"),
                )
                bv = [float(v) for v in b_out["box"].detach().cpu().tolist()]
                box_dict = {"top": bv[0], "left": bv[1], "bottom": bv[2], "right": bv[3]}
                box_conf = float(_sigmoid(float(b_out["conf_logit"].detach().cpu().item())))
                mask_logits = b_out["mask_logits"].detach().cpu().tolist()

        return ModelTraceOutput(
            logits_by_id=final_logits,
            layer_outputs=layer_outputs,
            box=box_dict,
            box_confidence=box_conf,
            mask_logits=mask_logits,
        )


def _extract_question_spec(payload: Mapping[str, Any], qid: str) -> dict[str, Any]:
    qs = payload.get("questions")
    if isinstance(qs, Mapping) and qid in qs and isinstance(qs[qid], Mapping):
        return dict(qs[qid])
    if isinstance(payload.get("question"), Mapping):
        return dict(payload["question"])
    return {
        "type": payload.get("primitive") or payload.get("kind") or "choice",
        "instructions": str(payload.get("instructions") or payload.get("question") or ""),
        "criteria": payload.get("criteria") if payload.get("criteria") is not None else payload.get("options"),
    }


def _resolve_raw_options(q_spec: Mapping[str, Any], primitive: str) -> dict[str, str]:
    if primitive == "noul":
        raw_c = q_spec.get("criteria")
        if isinstance(raw_c, Mapping):
            return {
                "true": str(raw_c.get("true", "Yes / True")),
                "false": str(raw_c.get("false", "No / False")),
            }
        return {"true": "Yes / True", "false": "No / False"}
    raw_c = q_spec.get("criteria") if q_spec.get("criteria") is not None else q_spec.get("options")
    if isinstance(raw_c, Sequence) and not isinstance(raw_c, (str, bytes)):
        return {str(i): str(v) for i, v in enumerate(raw_c)}
    if isinstance(raw_c, Mapping):
        return {str(k): str(v) for k, v in raw_c.items()}
    return {"0": "0", "1": "1"}


@dataclass
class SemanticAlignment:
    """Stable `semantic_id` mapping across baseline `A` and perturbed `B`."""

    semantic_keys: list[str]
    b_to_semantic: dict[str, str]
    order_sham_detected: bool
    label_sham_detected: bool


def resolve_semantic_alignment(
    baseline_payload: Mapping[str, Any],
    perturbed_payload: Mapping[str, Any],
    *,
    qid: str,
    primitive: str,
) -> SemanticAlignment:
    """Map raw option keys in `perturbed` back to baseline's stable `semantic_id`s."""
    if primitive == "box":
        return SemanticAlignment(
            semantic_keys=["present"],
            b_to_semantic={"present": "present"},
            order_sham_detected=False,
            label_sham_detected=False,
        )

    qa = _extract_question_spec(baseline_payload, qid)
    qb = _extract_question_spec(perturbed_payload, qid)
    opts_a = _resolve_raw_options(qa, primitive)
    opts_b = _resolve_raw_options(qb, primitive)

    keys_a = list(opts_a.keys())
    keys_b = list(opts_b.keys())
    if primitive == "noul":
        keys_a = ["true", "false"]
        return SemanticAlignment(
            semantic_keys=keys_a,
            b_to_semantic={"true": "true", "false": "false"},
            order_sham_detected=False,
            label_sham_detected=False,
        )

    explicit_map = perturbed_payload.get("semantic_id_map") or qb.get("semantic_id_map")
    b_to_sem: dict[str, str] = {}
    label_sham = False

    if isinstance(explicit_map, Mapping):
        for kb in keys_b:
            b_to_sem[kb] = str(explicit_map.get(kb, kb))
        label_sham = any(k != v for k, v in b_to_sem.items())
    elif set(keys_a) == set(keys_b):
        b_to_sem = {kb: kb for kb in keys_b}
    else:
        # Attempt description-based alignment to detect surface label-key shams
        desc_to_a: dict[str, str] = {}
        for ka, va in opts_a.items():
            norm_v = " ".join(str(va).strip().lower().split())
            if norm_v and norm_v not in desc_to_a:
                desc_to_a[norm_v] = ka
        matched = 0
        for kb, vb in opts_b.items():
            norm_vb = " ".join(str(vb).strip().lower().split())
            if norm_vb in desc_to_a:
                b_to_sem[kb] = desc_to_a[norm_vb]
                matched += 1
            else:
                b_to_sem[kb] = kb
        if matched == len(keys_b) and keys_b != keys_a:
            label_sham = True

    # Order sham: identical `{semantic_id: text}` map, yet presentation key order changed
    opts_b_sem = {b_to_sem.get(kb, kb): vb for kb, vb in opts_b.items()}
    order_sham = (
        not label_sham
        and set(keys_a) == set(keys_b)
        and opts_a == opts_b_sem
        and keys_a != keys_b
    )
    if label_sham and opts_a != opts_b_sem:
        # Pure key renaming keeps option descriptions intact
        label_sham = all(
            " ".join(str(opts_a[sid]).strip().lower().split())
            == " ".join(str(opts_b_sem[sid]).strip().lower().split())
            for sid in opts_a
            if sid in opts_b_sem
        )

    return SemanticAlignment(
        semantic_keys=keys_a,
        b_to_semantic=b_to_sem,
        order_sham_detected=order_sham,
        label_sham_detected=label_sham,
    )


def _remap_dict_by_semantic(
    raw_map: Mapping[str, float],
    b_to_sem: Mapping[str, str] | None = None,
) -> dict[str, float]:
    if not b_to_sem:
        return {str(k): float(v) for k, v in raw_map.items()}
    return {str(b_to_sem.get(str(k), str(k))): float(v) for k, v in raw_map.items()}


def _summarize_outcome(
    trace: ModelTraceOutput,
    *,
    primitive: str,
    semantic_keys: Sequence[str],
    b_to_sem: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    if primitive == "box":
        conf_logit = float(trace.logits_by_id.get("present", 0.0))
        conf = float(
            trace.box_confidence
            if trace.box_confidence is not None
            else (trace.confidence if trace.confidence is not None else _sigmoid(conf_logit))
        )
        present = conf >= 0.5
        return {
            "decision": dict(trace.box) if (present and trace.box is not None) else None,
            "confidence": round(conf, 6),
            "probabilities": {"present": round(conf, 6), "absent": round(1.0 - conf, 6)},
            "logits": {"present": round(conf_logit, 6)},
            "_raw_probs": {"present": conf, "absent": 1.0 - conf},
            "_raw_logits": {"present": conf_logit},
            "_present": present,
        }

    logits_sem = _remap_dict_by_semantic(trace.logits_by_id, b_to_sem)
    # Order keys canonically by semantic_keys when all present
    ordered_keys = [k for k in semantic_keys if k in logits_sem] + [k for k in logits_sem if k not in semantic_keys]
    ordered_logits = {k: logits_sem[k] for k in ordered_keys}
    if trace.probabilities_by_id is not None:
        raw_probs_sem = _remap_dict_by_semantic(trace.probabilities_by_id, b_to_sem)
        ordered_probs = {k: float(raw_probs_sem.get(k, 0.0)) for k in ordered_keys}
    else:
        ordered_probs = _softmax_dict(ordered_logits)

    if primitive == "noul":
        p_true = float(ordered_probs.get("true", 0.5))
        decision: Any = p_true >= 0.5
        conf = float(trace.confidence if trace.confidence is not None else max(p_true, 1.0 - p_true))
    elif primitive == "score":
        expected_score = sum(i * float(ordered_probs[k]) for i, k in enumerate(ordered_keys))
        decision = round(expected_score, 6)
        k_len = max(2, len(ordered_keys))
        max_p = max(ordered_probs.values()) if ordered_probs else 0.5
        conf = float(trace.confidence if trace.confidence is not None else max(0.0, (max_p - 1.0 / k_len) / (1.0 - 1.0 / k_len)))
    else:
        winner = max(ordered_keys, key=lambda k: ordered_probs[k]) if ordered_keys else ""
        decision = b_to_sem.get(str(trace.decision), str(trace.decision)) if (b_to_sem and trace.decision is not None) else winner
        k_len = max(2, len(ordered_keys))
        max_p = max(ordered_probs.values()) if ordered_probs else 0.5
        conf = float(trace.confidence if trace.confidence is not None else max(0.0, (max_p - 1.0 / k_len) / (1.0 - 1.0 / k_len)))

    return {
        "decision": decision,
        "confidence": round(conf, 6),
        "probabilities": {k: round(v, 6) for k, v in ordered_probs.items()},
        "logits": {k: round(v, 6) for k, v in ordered_logits.items()},
        "_raw_probs": ordered_probs,
        "_raw_logits": ordered_logits,
    }


def _winner_and_margin(
    logits_sem: Mapping[str, float],
    probs_sem: Mapping[str, float],
    *,
    primitive: str,
    target_winner: str | None = None,
) -> tuple[str, float, float]:
    """Return `(winner_id, p_winner, margin_vs_runner_up)`."""
    if primitive == "box":
        p_pres = float(probs_sem.get("present", 0.5))
        logit_pres = float(logits_sem.get("present", 0.0))
        return "present", p_pres, logit_pres
    if not logits_sem:
        return "", 0.5, 0.0
    winner = target_winner if (target_winner and target_winner in logits_sem) else max(logits_sem, key=lambda k: logits_sem[k])
    others = [float(v) for k, v in logits_sem.items() if k != winner]
    runner_up = max(others) if others else 0.0
    return winner, float(probs_sem.get(winner, 0.5)), float(logits_sem[winner]) - runner_up


def compute_layer_logit_trace(
    trace_a: ModelTraceOutput,
    trace_b: ModelTraceOutput,
    *,
    primitive: str,
    winner_a: str,
    b_to_sem: Mapping[str, str],
    flipped: bool,
) -> tuple[list[dict[str, Any]], int | None, int | None, int]:
    """Compute diagnostic `layer_logit_trace`, `divergence_layer`, `sign_flip_layer`, `max_delta_layer`."""
    layers_a = {int(s.layer): s for s in trace_a.layer_outputs}
    layers_b = {int(s.layer): s for s in trace_b.layer_outputs}
    layer_ids = sorted(set(layers_a.keys()) & set(layers_b.keys()))
    if not layer_ids:
        return [], None, None, 0

    trace_rows: list[dict[str, Any]] = []
    for li in layer_ids:
        sa = layers_a[li]
        sb = layers_b[li]
        la = {str(k): float(v) for k, v in sa.logits_by_id.items()}
        lb = _remap_dict_by_semantic(sb.logits_by_id, b_to_sem)
        pa = _softmax_dict(la) if primitive != "box" else {"present": _sigmoid(float(la.get("present", 0.0)))}
        pb = _softmax_dict(lb) if primitive != "box" else {"present": _sigmoid(float(lb.get("present", 0.0)))}

        _, p_base, m_base = _winner_and_margin(la, pa, primitive=primitive, target_winner=winner_a)
        _, p_pert, m_pert = _winner_and_margin(lb, pb, primitive=primitive, target_winner=winner_a)
        d_margin = m_pert - m_base

        h_cos = sb.hidden_cosine if sb.hidden_cosine is not None else _cosine_similarity(sa.hidden_vec, sb.hidden_vec)
        l2 = sb.l2_shift if sb.l2_shift is not None else _l2_distance(sa.hidden_vec, sb.hidden_vec)

        trace_rows.append(
            {
                "layer": li,
                "p_baseline": round(p_base, 6),
                "p_perturbed": round(p_pert, 6),
                "margin_baseline": round(m_base, 6),
                "margin_perturbed": round(m_pert, 6),
                "delta_margin": round(d_margin, 6),
                "hidden_cosine": round(h_cos, 6),
                "l2_shift": round(l2, 6),
            }
        )

    final_d_margin = abs(trace_rows[-1]["delta_margin"])
    divergence_layer: int | None = None
    if flipped and final_d_margin > 1e-6:
        threshold = 0.50 * final_d_margin
        for row in trace_rows:
            if abs(row["delta_margin"]) >= threshold:
                divergence_layer = int(row["layer"])
                break

    def _sgn(v: float) -> int:
        if v > 1e-9:
            return 1
        if v < -1e-9:
            return -1
        return 0

    sign_flip_layer: int | None = None
    if trace_rows and _sgn(trace_rows[-1]["margin_baseline"]) != _sgn(trace_rows[-1]["margin_perturbed"]):
        n_rows = len(trace_rows)
        for i in range(n_rows):
            if all(_sgn(trace_rows[j]["margin_baseline"]) != _sgn(trace_rows[j]["margin_perturbed"]) for j in range(i, n_rows)):
                sign_flip_layer = int(trace_rows[i]["layer"])
                break

    max_delta_layer = int(trace_rows[0]["layer"])
    best_step = -1.0
    prev_dm = 0.0
    for row in trace_rows:
        step = abs(row["delta_margin"] - prev_dm)
        if step > best_step:
            best_step = step
            max_delta_layer = int(row["layer"])
        prev_dm = row["delta_margin"]

    return trace_rows, divergence_layer, sign_flip_layer, max_delta_layer


def _flatten_string_leaves(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    if isinstance(obj, str):
        return [(prefix, obj)]
    if isinstance(obj, Mapping):
        out: list[tuple[str, str]] = []
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            out.extend(_flatten_string_leaves(v, path))
        return out
    if isinstance(obj, Sequence) and not isinstance(obj, (bytes, bytearray)):
        out = []
        for i, v in enumerate(obj):
            path = f"{prefix}[{i}]" if prefix else f"[{i}]"
            out.extend(_flatten_string_leaves(v, path))
        return out
    return []


def _set_nested_value(obj: Any, dot_path: str, new_value: str) -> Any:
    copied = copy.deepcopy(obj)
    if dot_path == "":
        return new_value
    tokens = re.findall(r"[^.\[\]]+|\[\d+\]", dot_path)
    cur: Any = copied
    for tok in tokens[:-1]:
        if tok.startswith("[") and tok.endswith("]"):
            cur = cur[int(tok[1:-1])]
        else:
            cur = cur[tok]
    last = tokens[-1]
    if last.startswith("[") and last.endswith("]"):
        cur[int(last[1:-1])] = new_value
    else:
        cur[last] = new_value
    return copied


def _trim_span(text: str, a: int, b: int) -> tuple[int, int]:
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    return a, b


@dataclass(frozen=True)
class CandidateTextEdit:
    target: str
    source_side: str
    role: str
    a_text: str
    b_text: str
    a_start: int
    a_end: int
    b_start: int
    b_end: int

    @property
    def site_id(self) -> str:
        s = self.b_start if self.source_side == "perturbed" else self.a_start
        e = self.b_end if self.source_side == "perturbed" else self.a_end
        prefix = self.target if self.target else "state"
        return f"{prefix}:{s}..{e}"

    @property
    def display_text(self) -> str:
        if self.source_side == "baseline":
            return self.a_text[self.a_start : self.a_end]
        return self.b_text[self.b_start : self.b_end]

    @property
    def scalar_start(self) -> int:
        return self.a_start if self.source_side == "baseline" else self.b_start

    @property
    def scalar_end(self) -> int:
        return self.a_end if self.source_side == "baseline" else self.b_end


def _extract_candidate_text_edits(
    baseline_state: Any,
    perturbed_state: Any,
) -> list[CandidateTextEdit]:
    leaves_a = dict(_flatten_string_leaves(baseline_state))
    leaves_b = dict(_flatten_string_leaves(perturbed_state))
    all_paths = list(dict.fromkeys(list(leaves_a.keys()) + list(leaves_b.keys())))

    edits: list[CandidateTextEdit] = []
    for path in all_paths:
        sa = leaves_a.get(path, "")
        sb = leaves_b.get(path, "")
        if sa == sb:
            continue
        ma = list(_SEGMENT_RE.finditer(sa))
        mb = list(_SEGMENT_RE.finditer(sb))
        toks_a = [m.group(0) for m in ma]
        toks_b = [m.group(0) for m in mb]
        sm = difflib.SequenceMatcher(None, toks_a, toks_b)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            a_s = ma[i1].start() if i1 < i2 else (ma[i1 - 1].end() if i1 > 0 else 0)
            a_e = ma[i2 - 1].end() if i1 < i2 else a_s
            b_s = mb[j1].start() if j1 < j2 else (mb[j1 - 1].end() if j1 > 0 else 0)
            b_e = mb[j2 - 1].end() if j1 < j2 else b_s

            a_s, a_e = _trim_span(sa, a_s, a_e)
            b_s, b_e = _trim_span(sb, b_s, b_e)
            if tag == "delete":
                role = "removed"
                side = "baseline"
            elif tag == "insert":
                role = "added"
                side = "perturbed"
            else:
                role = "modified"
                side = "perturbed" if (b_e - b_s) > 0 else "baseline"

            edits.append(
                CandidateTextEdit(
                    target=path,
                    source_side=side,
                    role=role,
                    a_text=sa,
                    b_text=sb,
                    a_start=a_s,
                    a_end=a_e,
                    b_start=b_s,
                    b_end=b_e,
                )
            )
    return edits


def _apply_edit_to_baseline(baseline_payload: Mapping[str, Any], edit: CandidateTextEdit) -> dict[str, Any]:
    out = copy.deepcopy(dict(baseline_payload))
    leaves_a = dict(_flatten_string_leaves(out.get("state")))
    cur_a = leaves_a.get(edit.target, "")
    replacement = edit.b_text[edit.b_start : edit.b_end]
    new_str = cur_a[: edit.a_start] + replacement + cur_a[edit.a_end :]
    out["state"] = _set_nested_value(out.get("state"), edit.target, new_str)
    return out


def _restore_edit_on_perturbed(perturbed_payload: Mapping[str, Any], edit: CandidateTextEdit) -> dict[str, Any]:
    out = copy.deepcopy(dict(perturbed_payload))
    leaves_b = dict(_flatten_string_leaves(out.get("state")))
    cur_b = leaves_b.get(edit.target, "")
    restored_chunk = edit.a_text[edit.a_start : edit.a_end]
    new_str = cur_b[: edit.b_start] + restored_chunk + cur_b[edit.b_end :]
    out["state"] = _set_nested_value(out.get("state"), edit.target, new_str)
    return out


def _apply_matched_irrelevant_text_control(
    baseline_payload: Mapping[str, Any],
    edit: CandidateTextEdit,
) -> dict[str, Any]:
    """Apply a character-length-matched neutral perturbation disjoint from `edit`."""
    out = copy.deepcopy(dict(baseline_payload))
    leaves = _flatten_string_leaves(out.get("state"))
    # Prefer another leaf or an untouched prefix/suffix outside [a_start, a_end)
    target_path = edit.target
    target_str = dict(leaves).get(target_path, "")
    match_len = max(4, min(24, len(edit.display_text) or (edit.a_end - edit.a_start) or 8))

    # Pick an unaffected region cleanly outside [a_start, a_end)
    candidate_leaf = next(((p, s) for p, s in leaves if p != edit.target and len(s.strip()) > 0), None)
    if candidate_leaf is not None:
        c_path, c_str = candidate_leaf
        filler = (" note" * ((match_len // 5) + 1))[:match_len]
        new_str = c_str + " [" + filler.strip() + "]"
        out["state"] = _set_nested_value(out.get("state"), c_path, new_str)
        return out

    # Single string leaf: insert neutral annotation safely outside nominated span
    filler = (" verified_ctx" * ((match_len // 13) + 1))[:match_len].strip() or "ref"
    if edit.a_start > 4:
        new_str = f"[{filler}] " + target_str
    else:
        new_str = target_str + f" [{filler}]"
    out["state"] = _set_nested_value(out.get("state"), target_path, new_str)
    return out


def _build_token_deltas(
    baseline_payload: Mapping[str, Any],
    perturbed_payload: Mapping[str, Any],
    *,
    backend: DecisionHeadBackend,
    qid: str,
    primitive: str,
    winner_a: str,
    raw_logit_a_winner: float,
    raw_prob_a_winner: float,
    semantic_keys: Sequence[str],
    b_to_sem: Mapping[str, str],
) -> tuple[list[dict[str, Any]], list[CandidateTextEdit]]:
    edits = _extract_candidate_text_edits(baseline_payload.get("state"), perturbed_payload.get("state"))
    if not edits:
        return [], []

    scored: list[tuple[CandidateTextEdit, float, float]] = []
    for ed in edits:
        p_replay = _apply_edit_to_baseline(baseline_payload, ed)
        tr = backend.predict_trace(p_replay, qid=qid, primitive=primitive, capture_layers=False)
        out = _summarize_outcome(tr, primitive=primitive, semantic_keys=semantic_keys, b_to_sem=b_to_sem)
        d_logit = float(out["_raw_logits"].get(winner_a, 0.0)) - raw_logit_a_winner
        d_prob = float(out["_raw_probs"].get(winner_a, 0.0)) - raw_prob_a_winner
        scored.append((ed, d_logit, d_prob))

    total_abs = sum(abs(dl) for _, dl, _ in scored)
    rows: list[dict[str, Any]] = []
    for ed, dl, dp in scored:
        raw_txt = ed.a_text if ed.source_side == "baseline" else ed.b_text
        s = ed.scalar_start
        e = ed.scalar_end
        share = (abs(dl) / total_abs) if total_abs > 1e-9 else (1.0 / len(scored))
        rows.append(
            {
                "target": ed.target,
                "source_side": ed.source_side,
                "text": raw_txt[s:e],
                "start": s,
                "end": e,
                "utf16_start": scalar_to_utf16_offset(raw_txt, s),
                "utf16_end": scalar_to_utf16_offset(raw_txt, e),
                "role": ed.role,
                "delta_logit": round(dl, 6),
                "delta_prob": round(dp, 6),
                "attribution_share": round(share, 6),
            }
        )

    order = sorted(range(len(rows)), key=lambda i: abs(rows[i]["delta_logit"]), reverse=True)
    return [rows[i] for i in order], [edits[i] for i in order]


def _compute_giou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    iou = _compute_box_iou(box_a, box_b)
    c_top = min(float(box_a[0]), float(box_b[0]))
    c_left = min(float(box_a[1]), float(box_b[1]))
    c_bottom = max(float(box_a[2]), float(box_b[2]))
    c_right = max(float(box_a[3]), float(box_b[3]))
    c_area = max(0.0, c_bottom - c_top) * max(0.0, c_right - c_left)
    if c_area <= 1e-12:
        return iou
    inter = max(0.0, min(float(box_a[2]), float(box_b[2])) - max(float(box_a[0]), float(box_b[0]))) * max(
        0.0, min(float(box_a[3]), float(box_b[3])) - max(float(box_a[1]), float(box_b[1]))
    )
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    union = area_a + area_b - inter
    return float(iou - ((c_area - union) / c_area))


def compute_spatial_delta_box_and_mask(
    trace_a: ModelTraceOutput,
    trace_b: ModelTraceOutput,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Compute `spatial_delta_box` and strictly `diagnostic` `delta_mask_stats` (`SpatialBoxHeadV3`)."""
    spatial_delta_box: dict[str, Any] | None = None
    if trace_a.box is not None and trace_b.box is not None:
        ba = trace_a.box
        bb = trace_b.box
        vec_a = [float(ba["top"]), float(ba["left"]), float(ba["bottom"]), float(ba["right"])]
        vec_b = [float(bb["top"]), float(bb["left"]), float(bb["bottom"]), float(bb["right"])]
        ca_y, ca_x = 0.5 * (vec_a[0] + vec_a[2]), 0.5 * (vec_a[1] + vec_a[3])
        cb_y, cb_x = 0.5 * (vec_b[0] + vec_b[2]), 0.5 * (vec_b[1] + vec_b[3])
        conf_a = float(trace_a.box_confidence if trace_a.box_confidence is not None else (trace_a.confidence or 0.0))
        conf_b = float(trace_b.box_confidence if trace_b.box_confidence is not None else (trace_b.confidence or 0.0))
        spatial_delta_box = {
            "baseline_box": dict(ba),
            "perturbed_box": dict(bb),
            "delta_coords": {
                "d_top": round(vec_b[0] - vec_a[0], 6),
                "d_left": round(vec_b[1] - vec_a[1], 6),
                "d_bottom": round(vec_b[2] - vec_a[2], 6),
                "d_right": round(vec_b[3] - vec_a[3], 6),
            },
            "iou": round(_compute_box_iou(vec_a, vec_b), 6),
            "giou": round(_compute_giou(vec_a, vec_b), 6),
            "center_shift": round(math.hypot(cb_y - ca_y, cb_x - ca_x), 6),
            "baseline_confidence": round(conf_a, 6),
            "perturbed_confidence": round(conf_b, 6),
            "delta_confidence": round(conf_b - conf_a, 6),
        }

    delta_mask_stats: dict[str, Any] | None = None
    if trace_a.mask_logits is not None and trace_b.mask_logits is not None:
        ma = trace_a.mask_logits
        mb = trace_b.mask_logits
        hp = min(len(ma), len(mb))
        wp = min(len(ma[0]), len(mb[0])) if hp > 0 else 0
        if hp > 0 and wp > 0:
            deltas: list[float] = []
            probs_a: list[float] = []
            probs_b: list[float] = []
            peak_val = -1.0
            peak_cell = [0, 0]
            for py in range(hp):
                for px in range(wp):
                    va = float(ma[py][px])
                    vb = float(mb[py][px])
                    d = vb - va
                    deltas.append(d)
                    probs_a.append(_sigmoid(va))
                    probs_b.append(_sigmoid(vb))
                    if abs(d) > peak_val:
                        peak_val = abs(d)
                        peak_cell = [py, px]
            n_cells = len(deltas)
            py, px = peak_cell
            delta_mask_stats = {
                "diagnostic_only": True,
                "grid_hw": [hp, wp],
                "max_abs_delta_logit": round(max(abs(d) for d in deltas), 6),
                "mean_delta_logit": round(sum(deltas) / n_cells, 6),
                "l2_delta": round(math.sqrt(sum(d * d for d in deltas)), 6),
                "positive_shift_ratio": round(sum(1 for d in deltas if d > 0.0) / n_cells, 6),
                "peak_delta_cell": peak_cell,
                "peak_delta_box_norm": {
                    "top": round(py / hp, 6),
                    "left": round(px / wp, 6),
                    "bottom": round((py + 1) / hp, 6),
                    "right": round((px + 1) / wp, 6),
                },
                "cosine_mask_prob": round(_cosine_similarity(probs_a, probs_b), 6),
            }
    return spatial_delta_box, delta_mask_stats


def _make_visual_replay_payloads(
    baseline_payload: Mapping[str, Any],
    perturbed_payload: Mapping[str, Any],
    delta_mask_stats: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]:
    """Construct `(edit_replay, restore_replay, matched_control, site_id)` for visual edits."""
    peak_box = (delta_mask_stats or {}).get("peak_delta_box_norm") or {
        "top": 0.0,
        "left": 0.0,
        "bottom": 0.25,
        "right": 0.25,
    }
    peak_cell = (delta_mask_stats or {}).get("peak_delta_cell") or [0, 0]
    site_id = f"image_region:{peak_cell[0]},{peak_cell[1]}"

    # Construct disjoint area-matched control box outside peak region
    h = float(peak_box["bottom"]) - float(peak_box["top"])
    w = float(peak_box["right"]) - float(peak_box["left"])
    ctrl_top = 0.0 if float(peak_box["top"]) >= 0.5 else min(1.0 - h, 0.75)
    ctrl_left = 0.0 if float(peak_box["left"]) >= 0.5 else min(1.0 - w, 0.75)
    ctrl_box = {
        "top": round(ctrl_top, 6),
        "left": round(ctrl_left, 6),
        "bottom": round(ctrl_top + h, 6),
        "right": round(ctrl_left + w, 6),
    }

    p_edit = copy.deepcopy(dict(baseline_payload))
    p_edit["replay_op"] = "edit_image_region"
    p_edit["replay_region_box"] = dict(peak_box)
    p_edit["replay_source_images"] = perturbed_payload.get("images")
    if "image_mask_override" in perturbed_payload:
        p_edit["image_mask_override"] = copy.deepcopy(perturbed_payload["image_mask_override"])

    p_restore = copy.deepcopy(dict(perturbed_payload))
    p_restore["replay_op"] = "restore_image_region"
    p_restore["replay_region_box"] = dict(peak_box)
    p_restore["replay_source_images"] = baseline_payload.get("images")
    if "image_mask_override" in baseline_payload:
        p_restore["image_mask_override"] = copy.deepcopy(baseline_payload["image_mask_override"])
    elif "image_mask_override" in p_restore:
        p_restore.pop("image_mask_override", None)

    p_ctrl = copy.deepcopy(dict(baseline_payload))
    p_ctrl["replay_op"] = "matched_control_image_region"
    p_ctrl["replay_region_box"] = ctrl_box

    return p_edit, p_restore, p_ctrl, site_id


def _decisions_match(a: Any, b: Any, *, primitive: str) -> bool:
    if primitive == "box":
        if (a is None) != (b is None):
            return False
        if a is None and b is None:
            return True
        va = [a["top"], a["left"], a["bottom"], a["right"]]
        vb = [b["top"], b["left"], b["bottom"], b["right"]]
        return _compute_box_iou(va, vb) >= 0.5
    if primitive == "score":
        return abs(float(a) - float(b)) < 0.25
    return a == b


class CausalVerificationReplay:
    """Executes mandatory 3-pass counterfactual replay against the exact same `decision_head_id`."""

    def __init__(self, *, specificity_threshold: float = 0.20) -> None:
        self.specificity_threshold = float(specificity_threshold)

    def verify(
        self,
        *,
        backend: DecisionHeadBackend,
        baseline_payload: Mapping[str, Any],
        perturbed_payload: Mapping[str, Any],
        qid: str,
        primitive: str,
        baseline_summary: Mapping[str, Any],
        perturbed_summary: Mapping[str, Any],
        flipped: bool,
        candidate_edits: Sequence[CandidateTextEdit],
        delta_mask_stats: Mapping[str, Any] | None,
        alignment: SemanticAlignment,
    ) -> tuple[str, dict[str, Any], str | None]:
        """Return `(verification_status, causal_verification_dict, cause_override)`."""
        decision_head_id = f"{qid}:{primitive}"
        failure_reasons: list[str] = []

        has_visual_change = bool(
            delta_mask_stats is not None
            or baseline_payload.get("images") != perturbed_payload.get("images")
            or baseline_payload.get("image_mask_override") != perturbed_payload.get("image_mask_override")
        )

        # Pick nominated site & construct the 3 counterfactual replay payloads
        if alignment.order_sham_detected:
            nominated_site = {
                "kind": "option_order",
                "target": "criteria",
                "site_id": f"{qid}:options_order",
                "diagnostic_source": "option_order_diff",
            }
            failure_reasons.append("order_sham_non_causal")
        elif alignment.label_sham_detected:
            nominated_site = {
                "kind": "label_prior",
                "target": "criteria",
                "site_id": f"{qid}:label_rename",
                "diagnostic_source": "option_label_diff",
            }
            failure_reasons.append("label_sham_prior_shift")
        elif candidate_edits:
            top_edit = candidate_edits[0]
            nominated_site = {
                "kind": "text_span",
                "target": top_edit.target,
                "site_id": top_edit.site_id,
                "diagnostic_source": "token_deltas",
            }
        elif has_visual_change:
            peak_cell = (delta_mask_stats or {}).get("peak_delta_cell") or [0, 0]
            nominated_site = {
                "kind": "image_region",
                "target": "image_0",
                "site_id": f"image_region:{peak_cell[0]},{peak_cell[1]}",
                "diagnostic_source": "delta_mask_stats" if delta_mask_stats is not None else "image_diff",
            }
        else:
            nominated_site = {
                "kind": "text_span",
                "target": "",
                "site_id": f"{qid}:no_diff",
                "diagnostic_source": "observed_diff",
            }
            failure_reasons.append("no_actionable_edit_site")

        if alignment.order_sham_detected or alignment.label_sham_detected or (not candidate_edits and not has_visual_change):
            # Still execute baseline/perturbed/control replay passes against the target head
            p_edit = copy.deepcopy(dict(baseline_payload))
            p_restore = copy.deepcopy(dict(perturbed_payload))
            if alignment.order_sham_detected or alignment.label_sham_detected:
                # Re-running with baseline's canonical option map restores baseline behavior without touching state
                qa = _extract_question_spec(baseline_payload, qid)
                if isinstance(p_restore.get("questions"), Mapping) and qid in p_restore["questions"]:
                    p_restore["questions"] = dict(p_restore["questions"])
                    p_restore["questions"][qid] = copy.deepcopy(qa)
                p_edit["state"] = copy.deepcopy(perturbed_payload.get("state"))
            p_ctrl = copy.deepcopy(dict(baseline_payload))
            ctrl_target = _flatten_string_leaves(p_ctrl.get("state"))
            if ctrl_target:
                cp, cs = ctrl_target[0]
                p_ctrl["state"] = _set_nested_value(p_ctrl.get("state"), cp, cs + " [control]")
        elif candidate_edits:
            top_edit = candidate_edits[0]
            p_edit = _apply_edit_to_baseline(baseline_payload, top_edit)
            p_restore = _restore_edit_on_perturbed(perturbed_payload, top_edit)
            p_ctrl = _apply_matched_irrelevant_text_control(baseline_payload, top_edit)
        else:
            p_edit, p_restore, p_ctrl, _ = _make_visual_replay_payloads(
                baseline_payload, perturbed_payload, delta_mask_stats
            )

        tr_edit = backend.predict_trace(p_edit, qid=qid, primitive=primitive, capture_layers=False)
        tr_restore = backend.predict_trace(p_restore, qid=qid, primitive=primitive, capture_layers=False)
        tr_ctrl = backend.predict_trace(p_ctrl, qid=qid, primitive=primitive, capture_layers=False)

        edit_b_to_sem = alignment.b_to_semantic if "questions" in p_edit and p_edit.get("questions") == perturbed_payload.get("questions") else None
        restore_b_to_sem = alignment.b_to_semantic if p_restore.get("questions") == perturbed_payload.get("questions") else None

        out_edit = _summarize_outcome(
            tr_edit, primitive=primitive, semantic_keys=alignment.semantic_keys, b_to_sem=edit_b_to_sem
        )
        out_restore = _summarize_outcome(
            tr_restore, primitive=primitive, semantic_keys=alignment.semantic_keys, b_to_sem=restore_b_to_sem
        )
        out_ctrl = _summarize_outcome(
            tr_ctrl, primitive=primitive, semantic_keys=alignment.semantic_keys, b_to_sem=None
        )

        probs_a = baseline_summary["_raw_probs"]
        probs_b = perturbed_summary["_raw_probs"]
        probs_e = out_edit["_raw_probs"]
        probs_r = out_restore["_raw_probs"]
        probs_c = out_ctrl["_raw_probs"]

        reverses_flip = bool(
            flipped and _decisions_match(out_restore["decision"], baseline_summary["decision"], primitive=primitive)
        )
        reproduces_flip = bool(
            flipped and _decisions_match(out_edit["decision"], perturbed_summary["decision"], primitive=primitive)
        )
        control_induced_flip = bool(
            flipped and not _decisions_match(out_ctrl["decision"], baseline_summary["decision"], primitive=primitive)
        )

        sem_ids = list(probs_a.keys())
        semantic_prob_deltas: dict[str, dict[str, Any]] = {}
        max_abs_edit = 0.0
        max_abs_ctrl = 0.0
        for sid in sem_ids:
            pa = float(probs_a.get(sid, 0.0))
            pb = float(probs_b.get(sid, 0.0))
            pe = float(probs_e.get(sid, 0.0))
            pr = float(probs_r.get(sid, 0.0))
            pc = float(probs_c.get(sid, 0.0))
            d_edit = pe - pa
            d_restore = pr - pb
            d_ctrl = pc - pa
            max_abs_edit = max(max_abs_edit, abs(d_edit))
            max_abs_ctrl = max(max_abs_ctrl, abs(d_ctrl))
            semantic_prob_deltas[sid] = {
                "semantic_id": sid,
                "p_baseline": round(pa, 6),
                "p_edit_replay": round(pe, 6),
                "delta_p_edit": round(d_edit, 6),
                "p_perturbed": round(pb, 6),
                "p_restore_replay": round(pr, 6),
                "delta_p_restore": round(d_restore, 6),
                "reverses_flip": reverses_flip,
                "p_matched_control": round(pc, 6),
                "delta_p_matched_control": round(d_ctrl, 6),
            }

        eff_edit_shift = max_abs_edit
        eff_ctrl_shift = max_abs_ctrl
        if primitive == "box":
            base_box = baseline_summary["decision"]
            edit_box = out_edit["decision"]
            ctrl_box = out_ctrl["decision"]
            if isinstance(base_box, Mapping):
                bv = [base_box["top"], base_box["left"], base_box["bottom"], base_box["right"]]
                if isinstance(edit_box, Mapping):
                    ev = [edit_box["top"], edit_box["left"], edit_box["bottom"], edit_box["right"]]
                    eff_edit_shift = max(eff_edit_shift, 1.0 - _compute_box_iou(bv, ev))
                else:
                    eff_edit_shift = max(eff_edit_shift, 1.0)
                if isinstance(ctrl_box, Mapping):
                    cv = [ctrl_box["top"], ctrl_box["left"], ctrl_box["bottom"], ctrl_box["right"]]
                    eff_ctrl_shift = max(eff_ctrl_shift, 1.0 - _compute_box_iou(bv, cv))
                else:
                    eff_ctrl_shift = max(eff_ctrl_shift, 1.0)

        specificity_margin = eff_edit_shift - eff_ctrl_shift
        if not flipped:
            failure_reasons.append("no_decision_flip")
        if flipped and not reproduces_flip:
            failure_reasons.append(
                "mask_decoy_no_head_transfer"
                if (nominated_site["kind"] == "image_region" or has_visual_change)
                else "edit_replay_failed_to_reproduce_flip"
            )
        if flipped and not reverses_flip:
            failure_reasons.append("restore_replay_did_not_reverse_flip")
        if control_induced_flip or (flipped and specificity_margin < self.specificity_threshold):
            failure_reasons.append("matched_control_nonspecific_drift")

        verified_head_transfer = bool(
            flipped
            and not alignment.order_sham_detected
            and not alignment.label_sham_detected
            and reproduces_flip
            and reverses_flip
            and not control_induced_flip
            and specificity_margin >= self.specificity_threshold
        )

        verification_status = "model_sensitivity_verified" if verified_head_transfer else "cause_unverified"
        cause_override: str | None = None
        if alignment.order_sham_detected:
            cause_override = "option_order_bias"
        elif alignment.label_sham_detected:
            cause_override = "label_prior_shift"

        causal_verification = {
            "nominated_site": nominated_site,
            "decision_head_id": decision_head_id,
            "verified_head_transfer": verified_head_transfer,
            "reproduces_flip": reproduces_flip,
            "reverses_flip": reverses_flip,
            "specificity_margin": round(specificity_margin, 6),
            "failure_reasons": list(dict.fromkeys(failure_reasons)),
            "semantic_prob_deltas": semantic_prob_deltas,
        }
        return verification_status, causal_verification, cause_override


def _infer_flip_cause(
    *,
    flipped: bool,
    cause_override: str | None,
    alignment: SemanticAlignment,
    candidate_edits: Sequence[CandidateTextEdit],
    spatial_delta_box: Mapping[str, Any] | None,
    delta_mask_stats: Mapping[str, Any] | None,
    baseline_payload: Mapping[str, Any],
    perturbed_payload: Mapping[str, Any],
    verification_status: str,
) -> str | None:
    if not flipped:
        return None
    if cause_override is not None:
        return cause_override
    if alignment.order_sham_detected:
        return "option_order_bias"
    if alignment.label_sham_detected:
        return "label_prior_shift"
    if not candidate_edits and (
        spatial_delta_box is not None
        or delta_mask_stats is not None
        or baseline_payload.get("images") != perturbed_payload.get("images")
        or baseline_payload.get("image_mask_override") != perturbed_payload.get("image_mask_override")
    ):
        return "visual_change"
    if verification_status == "cause_unverified" and candidate_edits:
        return "spurious_paraphrase"
    return "decisive_evidence"


def explain_flip_diff(
    baseline_payload: Mapping[str, Any],
    perturbed_payload: Mapping[str, Any],
    *,
    backend: DecisionHeadBackend,
    qid: str,
    primitive: str | None = None,
    run_causal_replay: bool = True,
    specificity_threshold: float = 0.20,
) -> dict[str, Any]:
    """Generate a complete `herb.flip_explainer.level1.v1` mechanistic diff receipt."""
    qa = _extract_question_spec(baseline_payload, qid)
    eff_primitive = str(primitive or qa.get("type") or qa.get("kind") or "choice").strip().lower()
    if eff_primitive not in ("noul", "choice", "score", "box"):
        raise ValueError(f"Unsupported Level 1 primitive {eff_primitive!r}")

    alignment = resolve_semantic_alignment(
        baseline_payload,
        perturbed_payload,
        qid=qid,
        primitive=eff_primitive,
    )

    trace_a = backend.predict_trace(baseline_payload, qid=qid, primitive=eff_primitive, capture_layers=True)
    trace_b = backend.predict_trace(perturbed_payload, qid=qid, primitive=eff_primitive, capture_layers=True)

    sum_a = _summarize_outcome(
        trace_a,
        primitive=eff_primitive,
        semantic_keys=alignment.semantic_keys,
        b_to_sem=None,
    )
    sum_b = _summarize_outcome(
        trace_b,
        primitive=eff_primitive,
        semantic_keys=alignment.semantic_keys,
        b_to_sem=alignment.b_to_semantic,
    )

    flipped = not _decisions_match(sum_a["decision"], sum_b["decision"], primitive=eff_primitive)
    winner_a, p_a_win, m_a = _winner_and_margin(sum_a["_raw_logits"], sum_a["_raw_probs"], primitive=eff_primitive)
    _, p_b_win_of_a, m_b_of_a = _winner_and_margin(
        sum_b["_raw_logits"], sum_b["_raw_probs"], primitive=eff_primitive, target_winner=winner_a
    )
    delta_prob = p_b_win_of_a - p_a_win
    delta_margin = m_b_of_a - m_a

    layer_trace, div_layer, sign_flip_layer, max_delta_layer = compute_layer_logit_trace(
        trace_a,
        trace_b,
        primitive=eff_primitive,
        winner_a=winner_a,
        b_to_sem=alignment.b_to_semantic,
        flipped=flipped,
    )

    token_deltas, candidate_edits = _build_token_deltas(
        baseline_payload,
        perturbed_payload,
        backend=backend,
        qid=qid,
        primitive=eff_primitive,
        winner_a=winner_a,
        raw_logit_a_winner=float(sum_a["_raw_logits"].get(winner_a, 0.0)),
        raw_prob_a_winner=p_a_win,
        semantic_keys=alignment.semantic_keys,
        b_to_sem=alignment.b_to_semantic,
    )

    spatial_delta_box, delta_mask_stats = compute_spatial_delta_box_and_mask(trace_a, trace_b)

    causal_verification: dict[str, Any] | None = None
    cause_override: str | None = None
    if not run_causal_replay:
        verification_status = "observed_input_edit"
    else:
        replay = CausalVerificationReplay(specificity_threshold=specificity_threshold)
        verification_status, causal_verification, cause_override = replay.verify(
            backend=backend,
            baseline_payload=baseline_payload,
            perturbed_payload=perturbed_payload,
            qid=qid,
            primitive=eff_primitive,
            baseline_summary=sum_a,
            perturbed_summary=sum_b,
            flipped=flipped,
            candidate_edits=candidate_edits,
            delta_mask_stats=delta_mask_stats,
            alignment=alignment,
        )

    cause = _infer_flip_cause(
        flipped=flipped,
        cause_override=cause_override,
        alignment=alignment,
        candidate_edits=candidate_edits,
        spatial_delta_box=spatial_delta_box,
        delta_mask_stats=delta_mask_stats,
        baseline_payload=baseline_payload,
        perturbed_payload=perturbed_payload,
        verification_status=verification_status,
    )

    def _public_outcome(s: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "decision": s["decision"],
            "confidence": s["confidence"],
            "probabilities": s["probabilities"],
            "logits": s["logits"],
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "model": backend.model_name,
        "qid": qid,
        "primitive": eff_primitive,
        "flipped": flipped,
        "baseline": _public_outcome(sum_a),
        "perturbed": _public_outcome(sum_b),
        "delta_prob": round(delta_prob, 6),
        "delta_margin": round(delta_margin, 6),
        "divergence_layer": div_layer,
        "sign_flip_layer": sign_flip_layer,
        "max_delta_layer": max_delta_layer,
        "diagnostic_nomination": {
            "causal_by_construction": False,
            "nominated_artifacts": ["layer_logit_trace", "token_deltas", "delta_mask_stats"],
            "note": (
                "Layer traces, token deltas, and SpatialBoxHeadV3 delta_mask_stats are strictly "
                "diagnostic site nominations and never causal proof without head-level CausalVerificationReplay."
            ),
        },
        "layer_logit_trace": layer_trace,
        "token_deltas": token_deltas,
        "spatial_delta_box": spatial_delta_box,
        "delta_mask_stats": delta_mask_stats,
        "verification_status": verification_status,
        "causal_verification": causal_verification,
        "cause": cause,
    }


__all__ = [
    "FLIP_CAUSES",
    "SCHEMA_VERSION",
    "VERIFICATION_STATUSES",
    "CallableDecisionHeadBackend",
    "CandidateTextEdit",
    "CausalVerificationReplay",
    "DecisionHeadBackend",
    "HerbEG2MechanisticBackend",
    "LayerOutputSnapshot",
    "ModelTraceOutput",
    "SemanticAlignment",
    "compute_layer_logit_trace",
    "compute_spatial_delta_box_and_mask",
    "explain_flip_diff",
    "resolve_semantic_alignment",
    "scalar_to_utf16_offset",
]
