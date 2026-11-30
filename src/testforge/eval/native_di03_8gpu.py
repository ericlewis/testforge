#!/usr/bin/env python3
"""Native TypedDecisionModel 8-GPU fixed-1k & Official DI 0.3 Evaluator (no unsloth required)."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


def _sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _clef_render(value: Any) -> str:
    """Match unsloth/models/clef.py render(): raw str passthrough or sorted-key compact JSON."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _clef_parsed_state(state: Any) -> Any:
    """Match unsloth/models/decision.py _parsed(): JSON-parse serialized dict/list/str states."""
    if isinstance(state, str):
        stripped = state.strip()
        if stripped.startswith(("{", "[", '"')):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return state
    return state


def _clef_question_options(qspec: Mapping[str, Any]) -> tuple[list[tuple[str, Any]], dict[str, Any]]:
    """Match Clef option ordering and semantics for choice, noul, and score questions."""
    qt = str(qspec["type"])
    crit = qspec.get("criteria")
    if qt == "noul":
        base = {
            "true": "The proposition is true or the answer is yes.",
            "false": "The proposition is false or the answer is no.",
        }
        if isinstance(crit, Mapping):
            base.update({str(k): v for k, v in crit.items()})
        return [("true", base["true"]), ("false", base["false"])], {}
    if qt == "choice":
        if isinstance(crit, list):
            crit_map: Mapping[Any, Any] = dict.fromkeys(crit)
        else:
            crit_map = crit
        orig_keys = [str(k) for k in crit_map.keys()]
        opt_pairs = sorted((str(k), v) for k, v in crit_map.items())
        return opt_pairs, {"sorted_keys": [k for k, _ in opt_pairs], "orig_keys": orig_keys}
    if isinstance(crit, list):
        opt_pairs = [(str(i), v) for i, v in enumerate(crit)]
        legend = {str(i): v for i, v in enumerate(crit)}
    else:
        opt_pairs = [(str(k), v) for k, v in crit.items()]
        legend = {str(k): v for k, v in crit.items()}
    return opt_pairs, {"levels": [k for k, _ in opt_pairs], "legend": legend}


_QT_TO_ID = {"choice": 0, "score": 1, "noul": 2}


def _option_orders(n: int, k: int) -> list[list[int]]:
    """Return the first ``k`` distinct of: given, reversed, rotated by half, rotated and reversed."""
    given = list(range(n))
    rotated = given[n // 2 :] + given[: n // 2]
    out: list[list[int]] = []
    for perm in (given, given[::-1], rotated, rotated[::-1])[:k]:
        if perm not in out:
            out.append(perm)
    return out


def _finalize_choice_answer(orig_keys: list[str], prob_runs: list[dict[str, float]]) -> dict[str, Any]:
    """Average per-option probabilities across option-order passes in original criteria key order and renormalize."""
    if len(prob_runs) == 1:
        probs = {k: float(prob_runs[0][k]) for k in orig_keys}
    else:
        avg = {k: sum(float(run[k]) for run in prob_runs) / len(prob_runs) for k in orig_keys}
        tot = sum(avg.values())
        probs = (
            {k: val / tot for k, val in avg.items()}
            if tot > 0.0
            else {k: float(prob_runs[0][k]) for k in orig_keys}
        )
    return {"type": "choice", "choice": max(probs, key=probs.get), "probabilities": probs}


def _tokenize_clef_question(
    tok: Any,
    qid: str,
    qspec: Mapping[str, Any],
    *,
    render_format: str = "lean_start",
    noul_mask_verbalizer: bool = False,
    noul_mask_probe: str = " Answer: <|mask|>",
    mask_token_id: int | None = None,
) -> tuple[list[int], list[list[int]], dict[str, Any]]:
    from testforge.core.rendering import (
        render_option_compact,
        render_option_plain,
        render_question_compact,
        render_question_plain,
    )
    from testforge.core.types import DecisionQuestion, OptionSpec

    qt = str(qspec["type"])
    opt_pairs, meta = _clef_question_options(qspec)
    instructions = qspec.get("instructions")
    if instructions is None or instructions == "":
        instructions = str(qid)

    if render_format == "lean_start":
        q_str = _clef_render(instructions)
        o_strs: list[str] = []
        for opt_id, desc in opt_pairs:
            semantics: dict[str, Any] = {"option_id": opt_id}
            if desc is not None:
                semantics["description"] = desc
            o_strs.append(_clef_render(semantics))
    else:
        prompt_text = instructions if isinstance(instructions, str) else _clef_render(instructions)
        opts = [
            OptionSpec(id=str(opt_id), label=str(opt_id), description=("" if desc is None else str(desc)))
            for opt_id, desc in opt_pairs
        ]
        dq = DecisionQuestion(qid=str(qid), kind=qt, prompt=prompt_text, options=opts, target_probs=[])  # type: ignore[arg-type]
        if render_format == "plain":
            q_str = render_question_plain(dq)
            o_strs = [render_option_plain(o, qt, i) for i, o in enumerate(opts)]  # type: ignore[arg-type]
        else:
            q_str = render_question_compact(dq)
            o_strs = [render_option_compact(o, qt, i) for i, o in enumerate(opts)]  # type: ignore[arg-type]

    rel_mask_pos = -1
    if noul_mask_verbalizer and qt == "noul" and mask_token_id is not None:
        q_str = f"{q_str}{noul_mask_probe}"
    q_ids = tok.encode(q_str, add_special_tokens=False)
    if noul_mask_verbalizer and qt == "noul" and mask_token_id is not None:
        m_tid = int(mask_token_id)
        if m_tid not in q_ids:
            q_ids = list(q_ids) + [m_tid]
        for pos_i in range(len(q_ids) - 1, -1, -1):
            if int(q_ids[pos_i]) == m_tid:
                rel_mask_pos = pos_i
                break
    meta["noul_rel_mask_pos"] = rel_mask_pos
    o_ids = [tok.encode(s, add_special_tokens=False) for s in o_strs]
    return q_ids, o_ids, meta


def _build_clef_lean_item_from_ids(
    raw_s_ids: list[int],
    q_ids: list[int],
    o_ids: list[list[int]],
    meta: dict[str, Any],
    *,
    qt: str,
    source_index: int,
    max_seq_len: int = 32768,
    pad_token_id: int = 0,
    sep_token_id: int | None = None,
    bos_token_id: int | None = None,
    choice_perm: list[int] | None = None,
    prepend_bos: bool = True,
    layout: str = "state_first",
):
    from testforge.modeling.sequence import build_prefix_tree_sequence
    from testforge.training.train_from_scratch import TokenizedTreeItem

    if qt == "choice" and choice_perm is not None:
        o_ids = [o_ids[j] for j in choice_perm]
        meta = {**meta, "sorted_keys": [meta["sorted_keys"][j] for j in choice_perm]}

    has_bos = bool(prepend_bos and bos_token_id is not None)
    sep_unit = 1 if sep_token_id is not None else 0
    qo_len = len(q_ids) + sum(len(o) for o in o_ids) + sep_unit * (1 + len(o_ids))
    bos_unit = 1 if has_bos else 0
    if qo_len + bos_unit > max_seq_len:
        return None, meta

    if layout == "state_first":
        s_ids_in = ([int(bos_token_id)] + list(raw_s_ids)) if has_bos else list(raw_s_ids)
        seq_bos_id: int | None = None
        was_trunc = len(s_ids_in) > (max_seq_len - qo_len)
    else:
        s_ids_in = list(raw_s_ids)
        seq_bos_id = int(bos_token_id) if has_bos else None
        was_trunc = len(s_ids_in) > (max_seq_len - bos_unit - qo_len)

    seq = build_prefix_tree_sequence(
        state_ids=s_ids_in,
        question_ids_list=[q_ids],
        option_ids_nested=[o_ids],
        max_seq_len=max_seq_len,
        pad_token_id=pad_token_id,
        pad_multiple=1,
        bos_token_id=seq_bos_id,
        sep_token_id=sep_token_id,
        layout=layout,  # type: ignore[arg-type]
    )
    k = len(o_ids)
    rel_mp = int(meta.get("noul_rel_mask_pos", -1))
    abs_mp = (seq.question_spans[0][0] + rel_mp) if rel_mp >= 0 else -1
    item = TokenizedTreeItem(
        seq=seq,
        q_type=_QT_TO_ID[qt],
        target_probs=[1.0 / k] * k,
        state_truncated=was_trunc,
        source_index=source_index,
        noul_mask_pos=abs_mp,
        noul_true_idx=0,  # _clef_question_options always orders noul as [("true", ...), ("false", ...)]
    )
    return item, meta


def _build_clef_lean_item(
    tok: Any,
    state_obj: Any,
    qid: str,
    qspec: Mapping[str, Any],
    *,
    source_index: int,
    max_seq_len: int = 32768,
    pad_token_id: int = 0,
    sep_token_id: int | None = None,
    bos_token_id: int | None = None,
    choice_perm: list[int] | None = None,
    prepend_bos: bool = True,
    layout: str = "state_first",
    render_format: str = "lean_start",
    noul_mask_verbalizer: bool = False,
    noul_mask_probe: str = " Answer: <|mask|>",
    mask_token_id: int | None = None,
):
    """Build a TokenizedTreeItem matching training encoding and sequence layout token-for-token."""
    from testforge.core.rendering import render_state_field_lines, render_state_plain

    qt = str(qspec["type"])
    if render_format == "plain":
        state_rendered = render_state_plain(state_obj)
    elif render_format == "compact":
        state_rendered = render_state_field_lines(state_obj)
    else:
        state_rendered = _clef_render(_clef_parsed_state(state_obj))
    raw_s_ids = tok.encode(state_rendered, add_special_tokens=False)
    q_ids, o_ids, meta = _tokenize_clef_question(
        tok,
        qid,
        qspec,
        render_format=render_format,
        noul_mask_verbalizer=noul_mask_verbalizer,
        noul_mask_probe=noul_mask_probe,
        mask_token_id=mask_token_id,
    )
    return _build_clef_lean_item_from_ids(
        raw_s_ids,
        q_ids,
        o_ids,
        meta,
        qt=qt,
        source_index=source_index,
        max_seq_len=max_seq_len,
        pad_token_id=pad_token_id,
        sep_token_id=sep_token_id,
        bos_token_id=bos_token_id,
        choice_perm=choice_perm,
        prepend_bos=prepend_bos,
        layout=layout,
    )


def _load_calibrator(model_dir: Path, cal_json: str = ""):
    """Load optional LogCardinalityTemperatureCalibrator from --cal-json or model_dir/decision_config.json."""
    from testforge.calibration.calibrator import LogCardinalityTemperatureCalibrator

    cfg_path = Path(cal_json) if cal_json else (model_dir / "decision_config.json")
    if not cfg_path.is_file():
        return None
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    cal_a = [float(x) for x in data.get("cal_a", [0.0, 0.0, 0.0])]
    cal_b = [float(x) for x in data.get("cal_b", [0.0, 0.0, 0.0])]
    if not any(abs(x) > 1e-9 for x in (*cal_a, *cal_b)):
        return None
    return LogCardinalityTemperatureCalibrator(a=cal_a, b=cal_b)


def _apply_calibrator_to_logits(row_logits: Any, q_type: str, calibrator: Any) -> Any:
    """Scale 1D logit slice in-place-safe float tensor by 1 / T(q_type, K) when calibrated."""
    if calibrator is None:
        return row_logits
    qt_id = _QT_TO_ID.get(q_type, 0)
    temp = float(calibrator.temperature(qt_id, int(row_logits.shape[-1])))
    return row_logits / temp


def _run_shard_worker(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoTokenizer

    for entry in (str(args.kit_dir), str(args.eval_dir)):
        if entry and entry not in sys.path:
            sys.path.insert(0, entry)

    from decision_index import runner
    import testforge.modeling.klm  # noqa: F401 - register native KLM backbone
    import testforge.modeling.minimind_o  # noqa: F401 - register native MiniMind-3o Thinker
    from testforge.core.types import DecisionConfig
    from testforge.modeling.decision_model import TypedDecisionModel, _has_flash_attn, _has_flex_attn
    from testforge.modeling.registry import inspect_hf_model_config
    from testforge.training.train_from_scratch import (
        collate_tree_batch,
        resolve_prepend_bos,
        resolve_sep_token_id,
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_dir = Path(args.model_dir).resolve()
    calibrator = _load_calibrator(model_dir, getattr(args, "cal_json", ""))
    cfg_file = model_dir / "config.json"
    raw_model_type = ""
    if cfg_file.is_file():
        try:
            raw_model_type = str(json.loads(cfg_file.read_text(encoding="utf-8")).get("model_type") or "").strip().lower()
        except json.JSONDecodeError:
            raw_model_type = ""
    use_remote_code = False if raw_model_type == "minimind-o" else True
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=use_remote_code, local_files_only=True)
    hf_cfg = AutoConfig.from_pretrained(
        str(model_dir),
        trust_remote_code=use_remote_code,
        local_files_only=True,
    )
    if raw_model_type == "minimind-o":
        hf_cfg.auto_map = {}
    spec = inspect_hf_model_config(hf_cfg)
    eval_max_seq_len = min(int(getattr(args, "max_seq_len", 32768)), int(spec.native_max_context))

    dc_path = model_dir / "decision_config.json"
    dc = json.loads(dc_path.read_text(encoding="utf-8")) if dc_path.is_file() else {}
    jh_path = model_dir / "joint_head_config.json"
    jh_cfg = json.loads(jh_path.read_text(encoding="utf-8")) if jh_path.is_file() else {}
    seq_mode = str(dc.get("sequence", "sequential"))
    if dc:
        cfg = DecisionConfig.from_dict(dc)
        cfg.backbone_id = str(model_dir)
        cfg.model_type = spec.model_type
        cfg.max_seq_len = eval_max_seq_len
    else:
        cfg = DecisionConfig(
            backbone_id=str(model_dir),
            model_type=spec.model_type,
            sequence=seq_mode,
            layout="state_first",
            head_type=str(jh_cfg.get("kind", spec.default_head_type)),
            head_width=int(jh_cfg.get("width", 384)),
            sab_heads=int(jh_cfg.get("sab_heads", 6)),
            sab_ffn=int(jh_cfg.get("sab_ffn", 768)),
            scalar_mix_stride=int(jh_cfg.get("scalar_mix_stride", spec.recommended_scalar_mix_stride)),
            use_scalar_mix=bool(jh_cfg.get("use_scalar_mix", True)),
            per_type_scalar_mix=bool(jh_cfg.get("per_type_scalar_mix", True)),
            allow_state_to_single_q=False,
            max_seq_len=eval_max_seq_len,
            pad_multiple=64,
        )
    resolved_attn = args.attn_implementation
    if resolved_attn == "auto":
        if spec.model_type == "ultrabert":
            if seq_mode == "shared_flat":
                resolved_attn = "flex_attention" if (device.type == "cuda" and _has_flex_attn()) else "sdpa"
            elif device.type == "cuda" and _has_flash_attn():
                resolved_attn = "flash_attention_2"
            elif device.type == "cuda" and _has_flex_attn():
                resolved_attn = "flex_attention"
            else:
                resolved_attn = "sdpa"
        else:
            resolved_attn = "sdpa"
    load_kw: dict[str, Any] = {
        "decision_config": cfg,
        "trust_remote_code": use_remote_code,
        "local_files_only": True,
        "attn_implementation": resolved_attn,
    }
    model = TypedDecisionModel.from_hf_pretrained(str(model_dir), **load_kw).to(device)
    model.eval()
    quant_mode = str(getattr(args, "quantize", "none") or "none").lower()
    if quant_mode != "none":
        import torch.nn as _nn
        import torch.nn.functional as _F

        _fp8_max = 448.0

        class _EvalQLinear(_nn.Module):
            def __init__(self, lin: _nn.Linear, mode: str):
                super().__init__()
                self.in_features = lin.in_features
                self.out_features = lin.out_features
                self.mode = mode
                w = lin.weight.detach().float()
                if mode.startswith("fp8"):
                    s = w.abs().amax(dim=-1).clamp_min(1e-12) * (1.0 / _fp8_max)
                    q = (w / s.unsqueeze(1)).clamp(-_fp8_max, _fp8_max).to(torch.float8_e4m3fn)
                else:
                    s = w.abs().amax(dim=-1).clamp_min(1e-12) * (1.0 / 127.0)
                    q = (w / s.unsqueeze(1)).round().clamp(-127.0, 127.0).to(torch.int8)
                self.register_buffer("weight", q)
                self.register_buffer("weight_scale", s.float())
                self.bias = lin.bias

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                if self.mode == "fp8_w8a8" and x.is_cuda and self.in_features % 16 == 0 and self.out_features % 16 == 0:
                    orig_shape = x.shape
                    x2 = x.reshape(-1, self.in_features)
                    m = x2.size(0)
                    pad_m = (-m) % 16
                    x2p = _F.pad(x2, (0, 0, 0, pad_m)) if pad_m else x2
                    xs = x2p.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-12) * (1.0 / _fp8_max)
                    xf = (x2p.float() / xs).clamp(-_fp8_max, _fp8_max).to(torch.float8_e4m3fn)
                    od = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
                    y = torch._scaled_mm(xf, self.weight.t(), scale_a=xs, scale_b=self.weight_scale.unsqueeze(0), bias=(self.bias.to(od) if self.bias is not None else None), out_dtype=od)
                    if pad_m:
                        y = y[:m]
                    return y.to(x.dtype).view(*orig_shape[:-1], self.out_features)
                dt = x.dtype if x.dtype.is_floating_point else torch.float32
                w = self.weight.to(dt) * self.weight_scale.to(dt).unsqueeze(1)
                b = self.bias.to(dt) if self.bias is not None else None
                return _F.linear(x, w, b)

        layers_mod = getattr(model.backbone, "layers", None)
        if layers_mod is None:
            raise ValueError(f"--quantize={quant_mode} requires backbone.layers")
        for _layer in layers_mod:
            for _, _parent in list(_layer.named_modules()):
                for _cname, _child in list(_parent.named_children()):
                    if isinstance(_child, _nn.Linear):
                        setattr(_parent, _cname, _EvalQLinear(_child, quant_mode))
        model.eval()

    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    sep_id = resolve_sep_token_id(tok, spec.model_type)
    bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.cls_token_id
    mask_tid = getattr(tok, "mask_token_id", None)
    eval_render_format = str(cfg.render_format)
    eval_layout = str(cfg.layout)
    eval_allow_state_to_single_q = bool(cfg.allow_state_to_single_q)
    eval_noul_mask = bool(cfg.noul_mask_verbalizer)
    eval_noul_probe = str(cfg.noul_mask_probe)
    eval_prepend_bos = resolve_prepend_bos(spec.model_type, eval_render_format)
    from testforge.core.rendering import render_state_field_lines, render_state_plain
    loc_rad = model.backbone_spec.local_window_radius
    attn_impl = str(getattr(getattr(model.backbone, "config", None), "_attn_implementation", "sdpa"))
    engine_name = f"native_typed_{attn_impl}" + (f"_{quant_mode}" if quant_mode != "none" else "")

    rows_path = Path(args.shard_jsonl)
    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok_cnt = 0
    unsup_cnt = 0
    chunk_rows = max(1, int(args.eval_chunk_rows))
    token_budget = max(1024, int(args.token_budget))
    eval_orders = max(1, min(4, int(getattr(args, "orders", 1))))
    orders_margin = max(0.0, float(getattr(args, "orders_margin", 0.0)))
    use_bf16 = bool(device.type == "cuda" and not args.no_bf16)

    def _pack_eval_batches(valid_entries: list[tuple[int, int, str, dict[str, Any], dict[str, Any], Any]]) -> list[list[Any]]:
        # Sort short->long so similar-length rows pack into padded rectangles with near-zero waste.
        valid_entries.sort(key=lambda e: int(e[5].seq.unpadded_len))
        batches: list[list[Any]] = []
        cur: list[Any] = []
        cur_max_l = 0
        for entry in valid_entries:
            u_len = int(entry[5].seq.unpadded_len)
            a_len = ((u_len + 63) // 64) * 64
            if u_len > 8192:
                cap = 1
            elif u_len > 4096:
                cap = min(4, args.eval_max_batch)
            elif u_len > 2048:
                cap = min(16, args.eval_max_batch)
            else:
                cap = args.eval_max_batch
            cand_max = max(cur_max_l, a_len)
            if cur and (cand_max * (len(cur) + 1) > token_budget or len(cur) >= cap or cap == 1):
                batches.append(cur)
                cur = [entry]
                cur_max_l = a_len
            else:
                cur.append(entry)
                cur_max_l = cand_max
        if cur:
            batches.append(cur)
        return batches

    def _flush_chunk(pending_rows: list[dict[str, Any]], out_fh) -> None:
        nonlocal ok_cnt, unsup_cnt
        if not pending_rows:
            return
        chunk_t0 = time.monotonic()
        valid_entries: list[tuple[int, int, str, dict[str, Any], dict[str, Any], Any]] = []
        row_expected_qs: list[int] = [len(r["questions"]) for r in pending_rows]
        row_expected_passes: list[int] = [0] * len(pending_rows)
        row_seen_passes: list[int] = [0] * len(pending_rows)
        row_answers: list[dict[str, Any]] = [{} for _ in pending_rows]
        choice_accum: list[dict[str, list[dict[str, float]]]] = [{} for _ in pending_rows]
        choice_orig_keys: list[dict[str, list[str]]] = [{} for _ in pending_rows]
        deferred_q_cache: dict[tuple[int, str], tuple[list[int], list[int], list[list[int]], dict[str, Any], list[list[int]]]] = {}
        s_idx = 0
        adaptive = eval_orders >= 2 and orders_margin > 0.0

        for r_idx, row in enumerate(pending_rows):
            state_obj = row["state"]
            if eval_render_format == "plain":
                state_rendered = render_state_plain(state_obj)
            elif eval_render_format == "compact":
                state_rendered = render_state_field_lines(state_obj)
            else:
                state_rendered = _clef_render(_clef_parsed_state(state_obj))
            raw_s_ids = tok.encode(state_rendered, add_special_tokens=False)
            qs = row["questions"]
            for qid, qspec in qs.items():
                sqid = str(qid)
                qt = str(qspec["type"])
                q_ids, o_ids, base_meta = _tokenize_clef_question(
                    tok,
                    sqid,
                    qspec,
                    render_format=eval_render_format,
                    noul_mask_verbalizer=eval_noul_mask,
                    noul_mask_probe=eval_noul_probe,
                    mask_token_id=mask_tid,
                )
                if eval_orders >= 2 and qt == "choice":
                    choice_orig_keys[r_idx][sqid] = base_meta["orig_keys"]
                    perms: list[list[int] | None] = (
                        _option_orders(len(o_ids), eval_orders)
                        if len(o_ids) >= 2
                        else [None]
                    )
                else:
                    perms = [None]
                if adaptive:
                    row_expected_passes[r_idx] += 1
                    it0, meta0 = _build_clef_lean_item_from_ids(
                        raw_s_ids, q_ids, o_ids, base_meta,
                        qt=qt, source_index=s_idx, max_seq_len=eval_max_seq_len,
                        pad_token_id=pad_id, sep_token_id=sep_id, bos_token_id=bos_id,
                        choice_perm=perms[0], prepend_bos=eval_prepend_bos,
                        layout=eval_layout,
                    )
                    if it0 is not None:
                        if qt == "choice" and sqid not in choice_orig_keys[r_idx]:
                            choice_orig_keys[r_idx][sqid] = meta0["orig_keys"]
                        valid_entries.append((s_idx, r_idx, sqid, qspec, meta0, it0))
                        row_seen_passes[r_idx] += 1
                        extra_perms = [p for p in perms[1:] if p is not None]
                        if qt == "choice" and extra_perms:
                            deferred_q_cache[(r_idx, sqid)] = (raw_s_ids, q_ids, o_ids, base_meta, extra_perms)
                    s_idx += 1
                else:
                    row_expected_passes[r_idx] += len(perms)
                    for perm in perms:
                        it, meta = _build_clef_lean_item_from_ids(
                            raw_s_ids, q_ids, o_ids, base_meta,
                            qt=qt, source_index=s_idx, max_seq_len=eval_max_seq_len,
                            pad_token_id=pad_id, sep_token_id=sep_id, bos_token_id=bos_id,
                            choice_perm=perm, prepend_bos=eval_prepend_bos,
                            layout=eval_layout,
                        )
                        if it is not None:
                            if qt == "choice" and sqid not in choice_orig_keys[r_idx]:
                                choice_orig_keys[r_idx][sqid] = meta["orig_keys"]
                            valid_entries.append((s_idx, r_idx, sqid, qspec, meta, it))
                            row_seen_passes[r_idx] += 1
                        s_idx += 1

        # Filter to only items belonging to complete rows (all passes untrunced/present).
        complete_rows = {i for i in range(len(pending_rows)) if row_seen_passes[i] == row_expected_passes[i] and row_expected_passes[i] > 0}
        eval_entries = [e for e in valid_entries if e[1] in complete_rows]
        amp_ctx = torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=use_bf16,
        )

        def _score_batches(entries_list: list[tuple[int, int, str, dict[str, Any], dict[str, Any], Any]], check_margin: bool) -> list[tuple[int, str]]:
            uncertain: list[tuple[int, str]] = []
            if seq_mode in ("tree", "tree_causal"):
                batch_attn_mode = seq_mode
            elif seq_mode == "shared_flat":
                batch_attn_mode = "shared_flat"
            else:
                batch_attn_mode = "flat"
            skip_dense = (
                (batch_attn_mode == "flat" and (attn_impl in ("flash_attention_2", "flex_attention") or spec.model_type != "ultrabert"))
                or (batch_attn_mode == "shared_flat" and attn_impl == "flex_attention")
            )
            for grp in _pack_eval_batches(entries_list):
                batch = collate_tree_batch(
                    [e[5] for e in grp],
                    local_window_radius=loc_rad,
                    pad_token_id=pad_id,
                    allow_state_to_single_q=eval_allow_state_to_single_q,
                    attention_mode=batch_attn_mode,
                    is_causal=(batch_attn_mode == "tree_causal"),
                    skip_dense_masks=skip_dense,
                    device=device,
                    include_noul_mask=eval_noul_mask,
                )
                with amp_ctx:
                    logits = model.forward_tree_batch(batch, use_bf16_autocast=use_bf16)
                logits = logits.cpu().float()
                q_row = 0
                for _s_idx, r_idx, qid, qspec, meta, it in grp:
                    for tgt in it.resolved_targets:
                        k = len(tgt)
                        qt = qspec["type"]
                        row_logits = _apply_calibrator_to_logits(logits[q_row, :k], str(qt), calibrator)
                        p = F.softmax(row_logits, dim=-1).tolist()
                        if qt == "choice":
                            pmap_sorted = {opt: float(v) for opt, v in zip(meta["sorted_keys"], p)}
                            choice_accum[r_idx].setdefault(qid, []).append(pmap_sorted)
                            if check_margin and k >= 2 and (r_idx, qid) in deferred_q_cache:
                                top2 = torch.topk(row_logits, 2).values
                                if float(top2[0] - top2[1]) < orders_margin:
                                    uncertain.append((r_idx, qid))
                        elif qt == "noul":
                            row_answers[r_idx][qid] = {"type": "noul", "noul": min(1.0, max(0.0, float(p[0])))}
                        else:
                            legend = meta["legend"]
                            pmap = {lvl: float(v) for lvl, v in zip(meta["levels"], p)}
                            row_answers[r_idx][qid] = {
                                "type": "score",
                                "score": sum(i * float(v) for i, v in enumerate(p)),
                                "confidence": max(p),
                                "legend": legend,
                                "probabilities": pmap,
                            }
                        q_row += 1
            return uncertain

        uncertain_pairs = _score_batches(eval_entries, check_margin=adaptive)
        if uncertain_pairs:
            extra_entries: list[tuple[int, int, str, dict[str, Any], dict[str, Any], Any]] = []
            for r_idx, sqid in uncertain_pairs:
                raw_s_ids, q_ids, o_ids, base_meta, extra_perms = deferred_q_cache[(r_idx, sqid)]
                qspec = pending_rows[r_idx]["questions"][sqid]
                for perm in extra_perms:
                    it, meta = _build_clef_lean_item_from_ids(
                        raw_s_ids, q_ids, o_ids, base_meta,
                        qt="choice", source_index=s_idx, max_seq_len=eval_max_seq_len,
                        pad_token_id=pad_id, sep_token_id=sep_id, bos_token_id=bos_id,
                        choice_perm=perm, prepend_bos=eval_prepend_bos,
                        layout=eval_layout,
                    )
                    if it is not None:
                        extra_entries.append((s_idx, r_idx, sqid, qspec, meta, it))
                    s_idx += 1
            if extra_entries:
                _score_batches(extra_entries, check_margin=False)

        for r_idx in complete_rows:
            for qid, prob_runs in choice_accum[r_idx].items():
                row_answers[r_idx][qid] = _finalize_choice_answer(choice_orig_keys[r_idx][qid], prob_runs)

        chunk_elapsed_s = max(1e-9, time.monotonic() - chunk_t0)
        chunk_wall_ms = round(chunk_elapsed_s * 1000.0, 2)
        chunk_row_count = len(pending_rows)
        chunk_rows_per_sec = round(chunk_row_count / chunk_elapsed_s, 2)
        timing_meta = {
            "timing_granularity": "chunk",
            "per_request_timing_available": False,
            "chunk_wall_ms": chunk_wall_ms,
            "chunk_rows": chunk_row_count,
            "chunk_rows_per_sec": chunk_rows_per_sec,
            "total_wall_ms": None,
            "http_wall_ms": None,
        }
        for r_idx, row in enumerate(pending_rows):
            ev = row["_evaluation"]
            qs = row["questions"]
            if r_idx in complete_rows and len(row_answers[r_idx]) == row_expected_qs[r_idx]:
                resp = {"model": str(model_dir), "answers": row_answers[r_idx]}
                runner.validate(qs, resp)
                rec = {**ev, "engine": engine_name, "status": "ok", **timing_meta, "response": resp}
                ok_cnt += 1
            else:
                rec = {**ev, "engine": engine_name, "status": "unsupported", **timing_meta, "error": "truncated"}
                unsup_cnt += 1
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out_fh.flush()

    with rows_path.open("r", encoding="utf-8") as in_fh, out_path.open("w", encoding="utf-8") as out_fh, torch.no_grad():
        buf: list[dict[str, Any]] = []
        for line in in_fh:
            if not line.strip():
                continue
            buf.append(json.loads(line))
            if len(buf) >= chunk_rows:
                _flush_chunk(buf, out_fh)
                buf.clear()
        if buf:
            _flush_chunk(buf, out_fh)
            buf.clear()

    print(f"SHARD_DONE ok={ok_cnt} unsupported={unsup_cnt} out={out_path}", flush=True)


def _run_coordinator(args: argparse.Namespace) -> None:
    eval_dir = Path(args.eval_dir).resolve()
    kit_dir = Path(args.kit_dir).resolve()
    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))

    from decision_index import editions
    from decision_index.pipeline import score_run
    from decision_index.suite.io import Suite

    model_dir = Path(args.model_dir).resolve()
    sums = model_dir / "SHA256SUMS"
    if sums.is_file():
        subprocess.run(["sha256sum", "-c", "SHA256SUMS", "--quiet"], cwd=str(model_dir), check=True)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    if args.mode == "fixed1k":
        fixture = eval_dir / "fixed-1k.jsonl.gz"
        with gzip.open(fixture, "rt", encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]

        class _Sample:
            edition = editions.get("0.3")
            def rows(self, apply_exclusions: bool = False):
                return iter(rows)

        sample_obj: Any = _Sample()
    else:
        suite_dir = Path(args.suite_dir).resolve()
        if not (suite_dir / "selected-rows.jsonl.gz").is_file():
            from decision_index.suite.download import download

            download(suite_dir, dataset=args.suite_dataset, edition="0.3")
        suite_obj = Suite(suite_dir, "0.3")
        rows = list(suite_obj.rows(apply_exclusions=False))
        sample_obj = suite_obj

    raw_cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    visible_gpus = [x.strip() for x in raw_cvd.split(",") if x.strip()] if raw_cvd else []
    ngpu = max(1, int(args.gpus))
    if visible_gpus:
        assert ngpu <= len(visible_gpus), f"--gpus={ngpu} exceeds CUDA_VISIBLE_DEVICES={raw_cvd}"
    shard_inputs = [shards_dir / f"in_{i}.jsonl" for i in range(ngpu)]
    shard_outputs = [shards_dir / f"out_{i}.jsonl" for i in range(ngpu)]
    fhs = [p.open("w", encoding="utf-8") for p in shard_inputs]
    try:
        for idx, r in enumerate(rows):
            fhs[idx % ngpu].write(json.dumps(r, ensure_ascii=False) + "\n")
    finally:
        for f in fhs:
            f.close()

    def _launch(idx: int) -> tuple[int, int]:
        gpu_id = visible_gpus[idx] if visible_gpus else str(idx)
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": gpu_id,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "2",
        }
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--worker",
            "--model-dir", str(model_dir),
            "--shard-jsonl", str(shard_inputs[idx]),
            "--out-jsonl", str(shard_outputs[idx]),
            "--eval-dir", str(eval_dir),
            "--kit-dir", str(kit_dir),
            "--attn-implementation", str(args.attn_implementation),
            "--batch-size", str(args.batch_size),
            "--long-solo-threshold", str(args.long_solo_threshold),
            "--token-budget", str(args.token_budget),
            "--eval-chunk-rows", str(args.eval_chunk_rows),
            "--eval-max-batch", str(args.eval_max_batch),
            "--max-seq-len", str(args.max_seq_len),
            "--orders", str(args.orders),
            *(["--orders-margin", str(args.orders_margin)] if getattr(args, "orders_margin", 0.0) > 0.0 else []),
            *(["--cal-json", str(args.cal_json)] if args.cal_json else []),
            *(["--quantize", str(args.quantize)] if getattr(args, "quantize", "none") != "none" else []),
            *(["--no-bf16"] if args.no_bf16 else []),
        ]
        log_f = shards_dir / f"gpu_{idx}.log"
        with log_f.open("w", encoding="utf-8") as lf:
            rc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, check=False).returncode
        return idx, rc

    with ThreadPoolExecutor(max_workers=ngpu) as pool:
        rcs = list(pool.map(_launch, range(ngpu)))
    failed = [(i, rc) for i, rc in rcs if rc != 0]
    if failed:
        raise RuntimeError(f"Native eval workers failed: {failed}")

    merged_path = out_dir / ("results.jsonl.gz" if args.mode == "full" else "results.jsonl")
    seen: set[str] = set()
    counts = {"ok": 0, "unsupported": 0, "other": 0}
    opener = (lambda p: gzip.open(p, "wt", encoding="utf-8", compresslevel=6)) if args.mode == "full" else (lambda p: p.open("w", encoding="utf-8"))
    with opener(merged_path) as out_fh:
        for sp in shard_outputs:
            with sp.open("r", encoding="utf-8") as in_fh:
                for line in in_fh:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    rid = str(obj["run_id"])
                    assert rid not in seen, f"Duplicate run_id {rid}"
                    seen.add(rid)
                    st = obj.get("status")
                    if st == "ok":
                        counts["ok"] += 1
                    elif st == "unsupported":
                        counts["unsupported"] += 1
                    else:
                        counts["other"] += 1
                    out_fh.write(line if line.endswith("\n") else line + "\n")

    scored_dir = out_dir / "scored"
    scored_dir.mkdir(parents=True, exist_ok=True)
    _di_report: Any = None
    _orig_percentile: Any = None
    _di_stats: Any = None
    _orig_median: Any = None
    try:
        import decision_index.scoring.report as _di_report  # type: ignore[no-redef]

        _orig_percentile = getattr(_di_report, "percentile", None)
        _di_stats = getattr(_di_report, "statistics", None)
        _orig_median = getattr(_di_stats, "median", None) if _di_stats is not None else None
    except ImportError:
        _di_report = None
        _orig_percentile = None
        _di_stats = None
        _orig_median = None
    if _di_report is not None and callable(_orig_percentile):
        def _safe_percentile(values: Any, q: float) -> Any:
            vals = [v for v in values if v is not None]
            return None if not vals else _orig_percentile(vals, q)

        _di_report.percentile = _safe_percentile
    if _di_stats is not None and callable(_orig_median):
        def _safe_median(values: Any) -> Any:
            vals = [v for v in values if v is not None]
            return None if not vals else _orig_median(vals)

        _di_stats.median = _safe_median
    try:
        score_run(sample_obj, merged_path, args.name, scored_dir)
    finally:
        if _di_report is not None and callable(_orig_percentile):
            _di_report.percentile = _orig_percentile
        if _di_stats is not None and callable(_orig_median):
            _di_stats.median = _orig_median
    idx = json.loads((scored_dir / "index.json").read_text(encoding="utf-8"))
    bms = idx.get("benchmarks", {})
    dc_path = model_dir / "decision_config.json"
    dc_meta = json.loads(dc_path.read_text(encoding="utf-8")) if dc_path.is_file() else {}
    elapsed_s = max(1e-6, time.monotonic() - t0)
    summary = {
        "name": args.name,
        "mode": args.mode,
        "requests": len(seen),
        "counts": counts,
        "balanced_skill": round(idx["scores"]["balanced_skill"], 2),
        "balanced_raw": round(idx["scores"]["balanced_raw"], 2),
        "breadth_skill": round(idx["scores"]["breadth_skill"], 2),
        "sgd": round(bms.get("10", {}).get("skill", 0.0) * 100, 2),
        "sb": round(bms.get("34", {}).get("skill", 0.0) * 100, 2),
        "arcC": round(bms.get("27", {}).get("skill", 0.0) * 100, 2),
        "nli4ct": round(bms.get("42", {}).get("skill", 0.0) * 100, 2),
        "router": round(bms.get("6", {}).get("skill", 0.0) * 100, 2),
        "elapsed_s": round(elapsed_s, 1),
        "timing_granularity": "chunk",
        "per_request_timing_available": False,
        "chunk_rows_config": int(args.eval_chunk_rows),
        "chunk_wall_ms_total": round(elapsed_s * 1000.0, 2),
        "throughput_rows_per_sec": round(len(seen) / elapsed_s, 2),
        "orders": int(args.orders),
        "orders_margin": float(args.orders_margin),
        "layout": str(dc_meta.get("layout", "state_first")),
        "render_format": str(dc_meta.get("render_format", "lean_start")),
        "allow_state_to_single_q": bool(dc_meta.get("allow_state_to_single_q", False)),
        "quantize": str(getattr(args, "quantize", "none")),
        "use_bf16": not bool(args.no_bf16),
        "attn_implementation": str(args.attn_implementation),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    try:
        from testforge.tracking import TrackerSession, extract_di03_metrics

        scores_path = scored_dir / "scores.json"
        scores_data = json.loads(scores_path.read_text(encoding="utf-8")) if scores_path.is_file() else {}
        metrics = extract_di03_metrics(scores_data, summary) if scores_data else {
            f"di03/{k}": summary[k]
            for k in ("balanced_skill", "balanced_raw", "breadth_skill", "elapsed_s")
            if k in summary
        }
        if "di03/decision_index" not in metrics and "balanced_skill" in summary:
            metrics["di03/decision_index"] = float(summary["balanced_skill"])
        step_m = None
        if "step_" in args.name:
            import re as _re
            _m = _re.search(r"step_(\d+)", args.name)
            if _m:
                step_m = int(_m.group(1))
        tracker = TrackerSession(
            enabled=(not getattr(args, "no_wandb", False)),
            project=(getattr(args, "wandb_project", "") or None),
            name=args.name,
            group=(getattr(args, "wandb_group", "") or "di03"),
            job_type="di03_eval",
            tags=[args.mode, f"o{args.orders}"],
            config={
                "model_dir": str(args.model_dir),
                "mode": args.mode,
                "orders": args.orders,
                "orders_margin": args.orders_margin,
                "gpus": ngpu,
                "attn_implementation": args.attn_implementation,
            },
        )
        tracker.log(metrics, step=(step_m if step_m is not None else 0))
        tracker.finish()
    except Exception:
        pass
    print("NATIVE_EVAL_DONE", json.dumps(summary), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--mode", choices=["fixed1k", "full"], default="fixed1k")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--name", default="eval")
    p.add_argument("--out-dir", default="/tmp/native_eval")
    p.add_argument("--eval-dir", default="/workspace/testforge/eval")
    p.add_argument("--kit-dir", default="/workspace/testforge/eval/kit")
    p.add_argument("--suite-dir", default="/dev/shm/suite-0.3")
    p.add_argument("--suite-dataset", default="ericlewis/decision-index-suite-0.3")
    p.add_argument("--gpus", type=int, default=8)
    p.add_argument("--attn-implementation", default="auto", choices=["auto", "sdpa", "flash_attention_2", "flex_attention"])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--long-solo-threshold", type=int, default=4096)
    p.add_argument("--token-budget", type=int, default=32768)
    p.add_argument("--eval-chunk-rows", type=int, default=512)
    p.add_argument("--eval-max-batch", type=int, default=64)
    p.add_argument("--max-seq-len", type=int, default=32768)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--orders", type=int, default=1, choices=[1, 2, 3, 4], help="Option-order averaging passes (1-4) for choice questions")
    p.add_argument("--orders-margin", type=float, default=0.0, help="Confidence-gated multi-order threshold: only re-score extra orders when pass-0 top1-top2 logit margin < threshold (0 = always run all passes)")
    p.add_argument("--cal-json", default="", help="Optional JSON file with {'cal_a': [...], 'cal_b': [...]} overriding model_dir/decision_config.json")
    p.add_argument("--quantize", default="none", choices=["none", "fp8", "fp8_w8a8", "int8"], help="Apply zero-dep per-channel FP8/INT8 quantization to encoder linear layers during evaluation")
    p.add_argument("--wandb-project", default="", help="Optional W&B / Trackio project override (default: herb-150m)")
    p.add_argument("--wandb-group", default="di03", help="W&B / Trackio run group")
    p.add_argument("--no-wandb", action="store_true", help="Disable W&B / Trackio logging")
    p.add_argument("--shard-jsonl", default="")
    p.add_argument("--out-jsonl", default="")
    args = p.parse_args()
    if args.worker:
        _run_shard_worker(args)
    else:
        _run_coordinator(args)


if __name__ == "__main__":
    main()
