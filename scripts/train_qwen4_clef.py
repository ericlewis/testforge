#!/usr/bin/env python3
"""Frozen-Backbone Qwen4-35B-A3B Clef (HybridSetAttentionHead) Trainer.

Trains ONLY the FP32 ``HybridSetAttentionHead`` (~33 MB) hooked into the 10 Qwen Sparse
Attention (QSA) global layers ``[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]`` of frozen BF16
``Qwen4MoeForConditionalGeneration``:
  - Zero backbone gradients and zero ``lm_head`` computation (``torch.no_grad()`` trunk).
  - Corpus: English-primary Decision Index packs (``stage1``, ``stage2``, ``stage3``,
    ``v54``, ``v55``, ``herb_380m_v2_pack``, ``v21_longctx``, ``replay_longctx``,
    ``entity_other_v1``, ``failure_family``) with strict ``seed=9115`` & ``fixed-1k`` /
    sealed-panel identity firewall.
  - Objective: ``typed_proper_scoring_loss`` (PSR + Brier + RPS) + Born-Again KD +
    2-view permutation JS consistency + AdamW zero-WD audit + WSD LR schedule.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from train_eg2_text_kd import (  # noqa: E402
    _align_map_to_opt_keys,
    _maybe_permute_choice_item,
    build_length_bucketed_batches,
    compute_kd_kl_loss,
    compute_lr_multiplier,
    load_english_text_kd_corpus,
)
from testforge.core.types import TYPE_NOUL  # noqa: E402
from testforge.eval.di_herb_rust_engine import format_systemone_question  # noqa: E402
from testforge.modeling.herb_embeddinggemma2 import (  # noqa: E402
    _serialize_state_text,
    move_model_inputs,
    ordered_option_pairs,
)
from testforge.modeling.herb_qwen4_clef import (  # noqa: E402
    DEFAULT_QWEN4_MODEL_ID,
    HerbQwen4Clef,
    HerbQwen4ClefConfig,
    build_option_token_ids_tensor,
    build_qwen4_clef_param_groups,
    collect_canonical_option_token_ids,
    drop_backbone_lm_head,
    extract_option_lm_slice,
    load_qwen4_clef_checkpoint,
    move_qwen4_backbone_to_device,
    prepare_qwen4_decision_batch,
    save_qwen4_clef_checkpoint,
)
from testforge.training.losses import audit_zero_wd_names, typed_proper_scoring_loss  # noqa: E402
from testforge.training.qwen4_kd_recipe import (  # noqa: E402
    add_holdout_firewall_args,
    build_mandatory_holdout_probe_from_args,
    build_preflight_audit_report,
    classify_row_exclusion,
    load_qwen4_kd_parquet_rows,
    resolve_parquet_files,
)


def _norm_fp_text(text: Any) -> str:
    return " ".join(str(text or "").strip().lower().split())


def _canonical_question_text(qspec: Mapping[str, Any], *, fallback_qid: str = "") -> str:
    """Canonicalize instructions identically to `parse_tern_parquet_row` (sorted compact JSON for dicts)."""
    raw_instr = qspec.get("instructions")
    if raw_instr is None:
        raw_instr = qspec.get("prompt")
    if raw_instr is None:
        raw_instr = qspec.get("question")
    if isinstance(raw_instr, Mapping):
        text = json.dumps(raw_instr, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    else:
        text = str(raw_instr or "").strip()
    if not text and fallback_qid:
        return str(fallback_qid)
    return text


def _sq_sha256(state: Any, question: Any) -> str:
    s_n = _norm_fp_text(_serialize_state_text(state))
    if isinstance(question, Mapping):
        q_raw = json.dumps(question, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    else:
        q_raw = str(question or "")
    q_n = _norm_fp_text(q_raw)
    return hashlib.sha256(f"{s_n}\n{q_n}".encode("utf-8")).hexdigest()


def _iter_jsonl_any(path: Path) -> Iterable[dict[str, Any]]:
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for raw in fh:
            if raw.strip():
                yield json.loads(raw)


def _add_row_id_hashes(row: Mapping[str, Any], id_hashes: set[str]) -> None:
    ev = row.get("_evaluation")
    cands: list[Any] = [row.get(k) for k in ("id", "source_id", "row_id", "case_id", "item_id", "run_id")]
    if isinstance(ev, Mapping):
        cands.append(ev.get("run_id"))
    for raw_id in cands:
        if raw_id is not None:
            s = str(raw_id).strip()
            if s:
                id_hashes.add(hashlib.sha256(s.encode("utf-8")).hexdigest())


def collect_qwen4_blocked_sq_hashes(
    *,
    fixed1k_path: Path | None = None,
    blocked_manifests: Sequence[Path] = (),
) -> tuple[set[str], set[str], dict[str, int]]:
    """Build `(sq_hashes, id_hashes, counts)` blocking `fixed-1k` and sealed eval rows."""
    sq_hashes: set[str] = set()
    id_hashes: set[str] = set()
    counts: dict[str, int] = {}

    if fixed1k_path is not None:
        fp = Path(fixed1k_path).expanduser()
        if not fp.is_file():
            raise FileNotFoundError(f"Blocked fixed-1k path not found: {fp}")
        n_rows = 0
        for row in _iter_jsonl_any(fp):
            n_rows += 1
            _add_row_id_hashes(row, id_hashes)
            qs = row.get("questions") or {}
            if isinstance(qs, Mapping):
                for qid, qspec in qs.items():
                    if isinstance(qspec, Mapping):
                        q_txt = _canonical_question_text(qspec, fallback_qid=str(qid))
                        sq_hashes.add(_sq_sha256(row.get("state"), q_txt))
        counts["fixed1k_rows"] = n_rows

    for mp_raw in blocked_manifests:
        mp = Path(mp_raw).expanduser()
        if not mp.is_file():
            raise FileNotFoundError(f"Blocked manifest not found: {mp}")
        n_m = 0
        for row in _iter_jsonl_any(mp):
            n_m += 1
            _add_row_id_hashes(row, id_hashes)
            if any(k in row for k in ("question", "instructions", "prompt")):
                q_txt = _canonical_question_text(row)
                sq_hashes.add(_sq_sha256(row.get("state"), q_txt))
            if isinstance(row.get("questions"), Mapping):
                for qid, qspec in row["questions"].items():
                    if isinstance(qspec, Mapping):
                        q_txt = _canonical_question_text(qspec, fallback_qid=str(qid))
                        sq_hashes.add(_sq_sha256(row.get("state"), q_txt))
        counts[mp.name] = n_m

    return sq_hashes, id_hashes, counts


def filter_items_against_eval_firewall(
    items: Sequence[dict[str, Any]],
    *,
    sq_hashes: set[str],
    id_hashes: set[str],
) -> tuple[list[dict[str, Any]], int]:
    """Exclude any training item whose canonical `(state, question)` or `id` hits blocked sets."""
    if not sq_hashes and not id_hashes:
        return list(items), 0
    kept: list[dict[str, Any]] = []
    dropped = 0
    for it in items:
        id_hit = False
        for k in ("id", "source_id", "row_id", "case_id", "item_id", "run_id"):
            val = it.get(k)
            if val is None:
                continue
            s = str(val).strip()
            if not s:
                continue
            if hashlib.sha256(s.encode("utf-8")).hexdigest() in id_hashes:
                id_hit = True
                break
            if ":" in s:
                base_s = s.rsplit(":", 1)[0]
                if base_s and hashlib.sha256(base_s.encode("utf-8")).hexdigest() in id_hashes:
                    id_hit = True
                    break
        if id_hit:
            dropped += 1
            continue
        sqh = _sq_sha256(it.get("state"), it.get("question"))
        if sqh in sq_hashes:
            dropped += 1
            continue
        kept.append(it)
    return kept, dropped


from testforge.training.qwen4_kd_recipe import _extract_row_image_payloads  # noqa: E402


def kd_tern_rows_to_clef_items(kd_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert PR #46 `load_qwen4_kd_parquet_rows` output into Clef items with zero `cot_trace` leak."""
    items: list[dict[str, Any]] = []
    for row in kd_rows:
        qs = row.get("questions")
        gs = row.get("gold")
        if isinstance(qs, str):
            qs = json.loads(qs)
        if isinstance(gs, str):
            gs = json.loads(gs)
        if not isinstance(qs, Mapping) or not isinstance(gs, Mapping):
            continue
        tp_root = row.get("teacher_probs")
        if isinstance(tp_root, str):
            tp_root = json.loads(tp_root) if tp_root.strip() else {}
        if not isinstance(tp_root, Mapping):
            tp_root = {}

        state_val = row.get("state")
        row_id = str(row.get("id") or row.get("source_id") or "")
        src = str(row.get("source") or "qwen4_50k_kd")
        raw_imgs = row.get("images")
        imgs: list[Any] = []
        if isinstance(raw_imgs, (list, tuple)):
            imgs = [im for im in raw_imgs if im is not None]
        elif raw_imgs is not None:
            imgs = [raw_imgs]
        if not imgs:
            img_b, img_p, img_bl, img_pl = _extract_row_image_payloads(row)
            if img_b is not None:
                imgs.append(img_b)
            imgs.extend(img_bl)
            if not imgs:
                if img_p:
                    imgs.append(img_p)
                imgs.extend(img_pl)

        for qid, qspec in qs.items():
            if not isinstance(qspec, Mapping):
                continue
            payload, score_remap = format_systemone_question(qspec)
            kind = str(payload["type"]).lower()
            q_txt = _canonical_question_text(payload, fallback_qid=str(qid))
            if kind == "noul":
                crit = payload.get("criteria")
                opts = dict(crit) if isinstance(crit, Mapping) else {"false": "No / False", "true": "Yes / True"}
                opt_keys = ["false", "true"]
            elif kind == "score":
                levels = list(payload["criteria"])
                opt_keys = list(score_remap) if score_remap is not None else [str(i) for i in range(len(levels))]
                opts = {k: str(v if v is not None else k) for k, v in zip(opt_keys, levels)}
            else:
                pairs = ordered_option_pairs(payload.get("criteria"), kind)
                opt_keys = [k for k, _ in pairs]
                opts = dict(pairs)

            raw_g = gs.get(qid)
            gold_map: dict[str, float] = {}
            if isinstance(raw_g, Mapping):
                if "probabilities" in raw_g and isinstance(raw_g["probabilities"], Mapping):
                    gold_map = {str(k): float(v) for k, v in raw_g["probabilities"].items()}
                elif any(k in raw_g for k in ("value", "label", "choice", "score")):
                    val = next(raw_g[k] for k in ("value", "label", "choice", "score") if k in raw_g)
                    if kind == "noul":
                        is_t = (
                            bool(val)
                            if isinstance(val, bool)
                            else str(val).strip().lower() in ("true", "yes", "1", "t", "y")
                        )
                        tv = 1.0 if is_t else 0.0
                        gold_map = {"true": tv, "false": 1.0 - tv}
                    else:
                        c = str(val).strip()
                        gold_map = {k: (1.0 if k == c else 0.0) for k in opt_keys}
                else:
                    cand = {
                        str(k): float(v)
                        for k, v in raw_g.items()
                        if isinstance(v, (int, float)) and str(k) in set(opt_keys)
                    }
                    if cand and sum(max(0.0, v) for v in cand.values()) > 0.0:
                        gold_map = cand
            elif isinstance(raw_g, bool) and kind == "noul":
                tv = 1.0 if raw_g else 0.0
                gold_map = {"true": tv, "false": 1.0 - tv}
            elif raw_g is not None:
                c = str(raw_g).strip()
                gold_map = {k: (1.0 if k == c else 0.0) for k in opt_keys}

            if not gold_map:
                continue

            teacher_map: dict[str, float] | None = None
            raw_tp = tp_root.get(qid)
            if isinstance(raw_tp, Mapping) and raw_tp:
                teacher_map = {str(k): float(v) for k, v in raw_tp.items()}
                # Brief-CoT fallback/label smoothing when teacher probs are sparse/hard
                tot_t = sum(max(0.0, v) for v in teacher_map.values())
                if tot_t > 0.0:
                    teacher_map = {k: max(0.0, v) / tot_t for k, v in teacher_map.items()}
            elif str(row.get("cot_trace") or "").strip():
                # Label-smoothed gold fallback if CoT trace existed without soft probs
                eps = 0.05
                k_len = max(1, len(opt_keys))
                teacher_map = {
                    k: (1.0 - eps) * gold_map.get(k, 0.0) + eps / float(k_len)
                    for k in opt_keys
                }

            st_len = len(_serialize_state_text(state_val))
            item: dict[str, Any] = {
                "id": f"{row_id}:{qid}" if row_id else str(qid),
                "source": src,
                "state": state_val,
                "question": q_txt,
                "options": opts,
                "kind": kind,
                "gold_map": gold_map,
                "teacher_map": teacher_map,
                "approx_chars": st_len + len(q_txt) + sum(len(str(v)) for v in opts.values()),
                "cot_trace": "",
            }
            if imgs:
                item["images"] = imgs
            items.append(item)
    return items


def compute_qwen4_lwf_kl_loss(
    logits: torch.Tensor,
    lm_logits: torch.Tensor | None,
    opt_mask: torch.Tensor,
    q_num_opts: torch.Tensor,
    *,
    tau: float = 1.5,
    lm_active_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Learning without Forgetting (LwF) KL anchor toward frozen `lm_head` logprobs `z_lm`."""
    if lm_logits is None or int(logits.shape[0]) == 0:
        return logits.sum() * 0.0
    tau_safe = max(float(tau), 1e-4)
    q_count = int(logits.shape[0])
    losses: list[torch.Tensor] = []
    for qi in range(q_count):
        if lm_active_mask is not None and not bool(lm_active_mask[qi].item()):
            continue
        k = int(q_num_opts[qi].item())
        if k >= 2:
            m = opt_mask[qi, :k]
            if not bool(m.any()):
                continue
            s_i = logits[qi, :k][m].float() / tau_safe
            t_i = lm_logits[qi, :k][m].float().detach() / tau_safe
            log_ps = F.log_softmax(s_i, dim=-1)
            log_pt = F.log_softmax(t_i, dim=-1)
            pt = log_pt.exp()
            kl = torch.sum(pt * (log_pt - log_ps)) * (tau_safe * tau_safe)
            losses.append(kl)
        elif k == 0:
            # Canonical binary noul KL anchor
            ps = torch.sigmoid(logits[qi, 0].float() / tau_safe).clamp(1e-6, 1.0 - 1e-6)
            pt = torch.sigmoid(lm_logits[qi, 0].float().detach() / tau_safe).clamp(1e-6, 1.0 - 1e-6)
            kl_bin = (
                pt * (torch.log(pt) - torch.log(ps))
                + (1.0 - pt) * (torch.log(1.0 - pt) - torch.log(1.0 - ps))
            ) * (tau_safe * tau_safe)
            losses.append(kl_bin)
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


def load_audited_replay_parquet_items(
    paths_or_globs: Sequence[str | Path],
    *,
    fw_probe: Any | None,
    sq_hashes: set[str],
    id_hashes: set[str],
    max_rows: int = 0,
    seed: int = 20261204,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load Karpo/legacy replay Parquets and fail-closed audit against all holdout registries."""
    import pyarrow.parquet as pq

    files = resolve_parquet_files(paths_or_globs)
    if not files:
        raise FileNotFoundError(f"No Parquet files matched --replay-parquet: {list(paths_or_globs)}")

    raw_kept: list[dict[str, Any]] = []
    drop_probe = 0
    total_scanned = 0
    by_source: collections.Counter[str] = collections.Counter()
    for fp in files:
        pf = pq.ParquetFile(fp)
        for rg_i in range(pf.num_row_groups):
            for raw in pf.read_row_group(rg_i).to_pylist():
                total_scanned += 1
                excl, _reason, src_lbl = classify_row_exclusion(
                    raw,
                    _compiled_probe=fw_probe,
                    base_dir=fp.parent,
                )
                if excl:
                    drop_probe += 1
                    continue
                raw_kept.append(raw)
                by_source[str(src_lbl or raw.get("source") or fp.stem)] += 1

    if int(max_rows) > 0 and len(raw_kept) > int(max_rows):
        rng_r = random.Random(int(seed))
        rng_r.shuffle(raw_kept)
        raw_kept = raw_kept[: int(max_rows)]

    items = kd_tern_rows_to_clef_items(raw_kept)
    for it in items:
        it["pack_tag"] = "replay_parquet"
    items_kept, drop_sq = filter_items_against_eval_firewall(
        items, sq_hashes=sq_hashes, id_hashes=id_hashes
    )
    by_source_dict = {
        str(k): {
            "admitted_before_cap": int(v),
            "admitted_after_cap": int(v),
            "admitted": int(v),
            "dropped_by_cap": 0,
            "dropped": 0,
            "dropped_by_reason": {},
        }
        for k, v in by_source.items()
    }
    audit = {
        "files": [str(f) for f in files],
        "rows_scanned": int(total_scanned),
        "admitted_before_cap": int(len(items)),
        "admitted_after_cap": int(len(items_kept)),
        "admitted": int(len(items_kept)),
        "dropped": int(drop_probe + drop_sq),
        "dropped_by_cap": 0,
        "dropped_by_reason": {"holdout_probe": int(drop_probe), "sq_id_firewall": int(drop_sq)},
        "by_source": by_source_dict,
    }
    return items_kept, audit


def audit_and_load_data_root_items(
    data_root: Path,
    *,
    fw_probe: Any | None,
    sq_hashes: set[str],
    id_hashes: set[str],
    args: argparse.Namespace,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    """Load `--data-root` text-KD corpus and audit every item against all holdout registries."""
    dr_items, dr_counts = load_english_text_kd_corpus(
        data_root,
        rng=rng,
        rank=0,
        world_size=1,
        max_per_source=int(args.max_per_source),
        max_state_chars=int(args.max_state_chars),
        filter_english=not bool(args.include_non_english),
        include_herb380_v2=bool(args.include_herb380_v2),
        require_kd=not bool(args.allow_non_kd),
        longctx_repeat=int(args.longctx_repeat),
        high_k_repeat=int(args.high_k_repeat),
    )
    dr_after_hash, drop_hash = filter_items_against_eval_firewall(
        dr_items, sq_hashes=sq_hashes, id_hashes=id_hashes
    )
    dr_admitted: list[dict[str, Any]] = []
    drop_probe = 0
    for it in dr_after_hash:
        excl, _reason, _src = classify_row_exclusion(it, _compiled_probe=fw_probe, base_dir=data_root)
        if excl:
            drop_probe += 1
        else:
            dr_admitted.append(it)
    files_found = sorted(
        str(p)
        for p in data_root.rglob("*")
        if p.is_file() and p.suffix.lower() in (".parquet", ".jsonl", ".gz")
    )
    dr_by_source = {
        str(k): {
            "admitted_before_cap": int(v),
            "admitted_after_cap": int(v),
            "admitted": int(v),
            "dropped_by_cap": 0,
            "dropped": 0,
            "dropped_by_reason": {},
        }
        for k, v in dr_counts.items()
    }
    audit = {
        "files": files_found,
        "admitted_before_cap": len(dr_admitted),
        "admitted_after_cap": len(dr_admitted),
        "admitted": len(dr_admitted),
        "dropped": int(drop_hash + drop_probe),
        "dropped_by_cap": 0,
        "dropped_by_reason": {"sq_id_firewall": int(drop_hash), "holdout_probe": int(drop_probe)},
        "by_source": dr_by_source,
    }
    return dr_admitted, audit, files_found


def _forward_qwen4_items(
    model: HerbQwen4Clef,
    processor: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    max_seq_len: int,
    prompt_style: str,
) -> tuple[torch.Tensor, torch.Tensor, list[list[str]]]:
    """Run forward on `items`, isolating `bs=1` unpadded passes when `use_lora` is enabled.

    Left-padding (`attention_mask == 0`) inside `torch_chunk_gated_delta_rule` backward produces
    NaN gradients in `Qwen4MoeGatedDeltaNet` (`transformers==5.26.0`); isolating each sequence
    into an unpadded `bs=1` pass avoids padding zeros completely when LoRA backward is active.
    """
    tok = getattr(processor, "tokenizer", processor)
    use_lora = bool(getattr(model.config, "use_lora", False))
    sub_groups = [[it] for it in items] if (use_lora and len(items) > 1) else [list(items)]
    logits_parts: list[torch.Tensor] = []
    masks_parts: list[torch.Tensor] = []
    opt_keys_all: list[list[str]] = []
    for group in sub_groups:
        batch = prepare_qwen4_decision_batch(processor, group, max_seq_len=max_seq_len, prompt_style=prompt_style)
        dev_in = move_model_inputs(batch["model_inputs"], device)
        opt_tids = (
            build_option_token_ids_tensor(tok, batch["opt_keys"], batch["q_types"])
            if model.config.use_lm_head_residual
            else None
        )
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(
                model_inputs=dev_in,
                question_spans=batch["question_spans"],
                option_spans=batch["option_spans"],
                q_types=batch["q_types"].to(device=device),
                row_indices=batch["row_indices"],
                option_token_ids=opt_tids,
                anchor_positions=batch.get("anchor_positions"),
            )
        logits_parts.append(out["logits"].float())
        masks_parts.append(out["opt_mask"])
        opt_keys_all.extend(batch["opt_keys"])
    if len(logits_parts) == 1:
        return logits_parts[0], masks_parts[0], opt_keys_all
    max_k = max(int(t.shape[1]) for t in logits_parts)
    padded_logits = [
        F.pad(t, (0, max_k - int(t.shape[1])), value=-1e9) if int(t.shape[1]) < max_k else t
        for t in logits_parts
    ]
    padded_masks = [
        F.pad(m, (0, max_k - int(m.shape[1])), value=False) if int(m.shape[1]) < max_k else m
        for m in masks_parts
    ]
    return torch.cat(padded_logits, dim=0), torch.cat(padded_masks, dim=0), opt_keys_all


def compute_qwen4_permutation_consistency_loss(
    model: HerbQwen4Clef,
    processor: Any,
    choice_items: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    rng: random.Random,
    max_seq_len: int,
    mode: str = "sym_kl",
    tau: float = 1.0,
) -> torch.Tensor:
    """2-view option-permutation consistency (`sym_kl` or `js`) aligned by canonical option key."""
    if not choice_items:
        return torch.zeros((), device=device, dtype=torch.float32)

    view1: list[dict[str, Any]] = []
    view2: list[dict[str, Any]] = []
    for it in choice_items:
        v1 = dict(it)
        v1["preserve_option_order"] = False
        v2 = _maybe_permute_choice_item(it, rng, force=True)
        view1.append(v1)
        view2.append(v2)

    prompt_style = str(getattr(model.config, "prompt_style", "clef_legacy") or "clef_legacy")
    logits, opt_mask, opt_keys = _forward_qwen4_items(
        model, processor, view1 + view2, device=device, max_seq_len=max_seq_len, prompt_style=prompt_style
    )
    n = len(choice_items)
    tau_safe = max(float(tau), 1e-4)

    vals: list[torch.Tensor] = []
    for i in range(n):
        keys1 = opt_keys[i]
        keys2 = opt_keys[n + i]
        k = len(keys1)
        if k < 2:
            continue
        log_p1 = F.log_softmax(logits[i, :k].masked_fill(~opt_mask[i, :k], -1e9) / tau_safe, dim=-1)
        log_p2_raw = F.log_softmax(logits[n + i, :k].masked_fill(~opt_mask[n + i, :k], -1e9) / tau_safe, dim=-1)
        idx_map = {str(ok): j for j, ok in enumerate(keys2)}
        log_p2 = torch.stack([log_p2_raw[idx_map[str(ok)]] for ok in keys1])
        p1 = log_p1.exp()
        p2 = log_p2.exp()
        if mode == "js":
            m = 0.5 * (p1 + p2)
            kl1 = torch.sum(p1 * (log_p1 - torch.log(m.clamp_min(1e-8))))
            kl2 = torch.sum(p2 * (log_p2 - torch.log(m.clamp_min(1e-8))))
            vals.append(0.5 * (kl1 + kl2))
        else:
            # Symmetric KL consistency between original vs permuted option order
            kl_12 = torch.sum(p1.detach() * (log_p1.detach() - log_p2))
            kl_21 = torch.sum(p2.detach() * (log_p2.detach() - log_p1))
            vals.append(0.5 * (kl_12 + kl_21) * (tau_safe * tau_safe))
    return torch.stack(vals).mean() if vals else logits.sum() * 0.0


def compute_qwen4_permutation_js_loss(
    model: HerbQwen4Clef,
    processor: Any,
    choice_items: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    rng: random.Random,
    max_seq_len: int,
) -> torch.Tensor:
    """2-view option-permutation JS consistency aligned strictly by canonical option key."""
    return compute_qwen4_permutation_consistency_loss(
        model, processor, choice_items, device=device, rng=rng, max_seq_len=max_seq_len, mode="js"
    )


def compute_qwen4_noul_antisymmetry_loss(
    model: HerbQwen4Clef,
    processor: Any,
    noul_items: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    max_seq_len: int,
    tau: float = 1.0,
) -> torch.Tensor:
    """Symmetric binary KL consistency under `noul` polarity flip (swapping true/false criteria)."""
    if not noul_items:
        return torch.zeros((), device=device, dtype=torch.float32)

    view1: list[dict[str, Any]] = []
    view2: list[dict[str, Any]] = []
    for it in noul_items:
        opts = it.get("options") if isinstance(it.get("options"), Mapping) else {}
        t_desc = str(opts.get("true", "True — supported / condition holds"))
        f_desc = str(opts.get("false", "False — unsupported / condition does not hold"))
        v1 = dict(it)
        v1["kind"] = "noul"
        v1["options"] = {"false": f_desc, "true": t_desc}
        v2 = dict(it)
        v2["kind"] = "noul"
        v2["options"] = {"false": t_desc, "true": f_desc}
        view1.append(v1)
        view2.append(v2)

    prompt_style = str(getattr(model.config, "prompt_style", "clef_legacy") or "clef_legacy")
    logits, opt_mask, _ = _forward_qwen4_items(
        model, processor, view1 + view2, device=device, max_seq_len=max_seq_len, prompt_style=prompt_style
    )
    n = len(noul_items)
    tau_safe = max(float(tau), 1e-4)
    losses: list[torch.Tensor] = []
    for i in range(n):
        if int(opt_mask.shape[1]) >= 2 and bool(opt_mask[i, 0].item()) and bool(opt_mask[i, 1].item()):
            d1 = logits[i, 1] - logits[i, 0]
            d2 = logits[n + i, 1] - logits[n + i, 0]
        else:
            d1 = logits[i, 0]
            d2 = logits[n + i, 0]
        p1 = torch.sigmoid(d1 / tau_safe).clamp(1e-6, 1.0 - 1e-6)
        # Flipping true/false criteria swaps probabilities: P_orig(true) == 1 - P_flipped(true)
        q2 = torch.sigmoid(-d2 / tau_safe).clamp(1e-6, 1.0 - 1e-6)
        kl12 = p1.detach() * (torch.log(p1.detach()) - torch.log(q2)) + (1.0 - p1.detach()) * (
            torch.log(1.0 - p1.detach()) - torch.log(1.0 - q2)
        )
        kl21 = q2.detach() * (torch.log(q2.detach()) - torch.log(p1)) + (1.0 - q2.detach()) * (
            torch.log(1.0 - q2.detach()) - torch.log(1.0 - p1)
        )
        losses.append(0.5 * (kl12 + kl21) * (tau_safe * tau_safe))
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


def compute_qwen4_clef_step_loss(
    model: HerbQwen4Clef,
    processor: Any,
    chunk: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    rng: random.Random,
    max_state_chars: int,
    max_seq_len: int,
    beta_kd: float,
    tau_kd: float,
    brier_weight: float,
    rps_weight: float,
    js_weight: float,
    js_pairs: int,
    lwf_weight: float = 0.0,
    kl_lm_head_weight: float = 0.0,
    tau_lwf: float = 1.5,
    perm_kl_weight: float = 0.0,
    noul_flip_weight: float = 0.0,
    noul_flip_pairs: int = 2,
    backward_scale: float | None = 1.0,
    max_fwd_tokens: int = 16384,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run one length-guarded forward + trainable backward step (head + optional gates/LoRA)."""
    prepped = [
        _maybe_permute_choice_item(it, rng, force=False) if rng.random() < 0.7 else dict(it)
        for it in chunk
    ]

    def _split_and_recurse() -> tuple[torch.Tensor, dict[str, float]]:
        mid = max(1, len(chunk) // 2)
        left, right = chunk[:mid], chunk[mid:]
        w_l = float(len(left)) / float(len(chunk))
        w_r = float(len(right)) / float(len(chunk))
        l_loss, st_l = compute_qwen4_clef_step_loss(
            model, processor, left,
            device=device, rng=rng, max_state_chars=max_state_chars, max_seq_len=max_seq_len,
            beta_kd=beta_kd, tau_kd=tau_kd, brier_weight=brier_weight, rps_weight=rps_weight,
            js_weight=js_weight, js_pairs=js_pairs,
            lwf_weight=lwf_weight, kl_lm_head_weight=kl_lm_head_weight, tau_lwf=tau_lwf, perm_kl_weight=perm_kl_weight,
            noul_flip_weight=noul_flip_weight, noul_flip_pairs=noul_flip_pairs,
            backward_scale=(None if backward_scale is None else float(backward_scale) * w_l),
            max_fwd_tokens=max_fwd_tokens,
        )
        r_loss, st_r = compute_qwen4_clef_step_loss(
            model, processor, right,
            device=device, rng=rng, max_state_chars=max_state_chars, max_seq_len=max_seq_len,
            beta_kd=beta_kd, tau_kd=tau_kd, brier_weight=brier_weight, rps_weight=rps_weight,
            js_weight=js_weight, js_pairs=js_pairs,
            lwf_weight=lwf_weight, kl_lm_head_weight=kl_lm_head_weight, tau_lwf=tau_lwf, perm_kl_weight=perm_kl_weight,
            noul_flip_weight=noul_flip_weight, noul_flip_pairs=noul_flip_pairs,
            backward_scale=(None if backward_scale is None else float(backward_scale) * w_r),
            max_fwd_tokens=max_fwd_tokens,
        )
        return (w_l * l_loss + w_r * r_loss), {k: (w_l * st_l[k] + w_r * st_r[k]) for k in st_l}

    def _run_unpadded_main_items() -> tuple[torch.Tensor, dict[str, float]]:
        """Run unpadded `bs=1` forwards across `prepped` while preserving exact full-batch weights."""
        tok_local = getattr(processor, "tokenizer", processor)
        prepared_entries: list[tuple[dict[str, Any], dict[str, Any], torch.Tensor | None, bool]] = []
        for it in prepped:
            try:
                b1 = prepare_qwen4_decision_batch(
                    processor,
                    [it],
                    max_state_chars=max_state_chars,
                    max_seq_len=max_seq_len,
                    on_overflow="truncate_state",
                    prompt_style=prompt_style,
                )
            except ValueError as exc:
                if "exceeds max_seq_len" in str(exc):
                    print(f"[warn] skipping >max_seq_len item ({it.get('pack_tag', it.get('source', '?'))}): {exc}", flush=True)
                    continue
                raise
            need_tids = bool(model.config.use_lm_head_residual or (float(kl_lm_head_weight) > 0.0 and model._has_teacher_lm_slice()))
            tids_1 = (
                build_option_token_ids_tensor(tok_local, b1["opt_keys"], b1["q_types"])
                if need_tids
                else None
            )
            has_t = it.get("teacher_map") is not None
            prepared_entries.append((it, b1, tids_1, has_t))

        if not prepared_entries:
            return torch.zeros((), device=device, dtype=torch.float32), {
                "psr": 0.0,
                "kd": 0.0,
                "js": 0.0,
                "lwf": 0.0,
                "perm_kl": 0.0,
                "noul_flip": 0.0,
                "kd_frac": 0.0,
            }

        q_total = len(prepared_entries)
        n_teacher = sum(1 for _, _, _, ht in prepared_entries if ht)
        kd_frac_full = float(n_teacher) / float(q_total)
        eff_beta_full = float(beta_kd) * kd_frac_full

        # Count items eligible for LwF denominator identically to full-batch `compute_qwen4_lwf_kl_loss`
        lwf_eligible_flags: list[bool] = []
        for it, b1, tids_1, _ in prepared_entries:
            if not model.config.use_lm_head_residual or tids_1 is None:
                lwf_eligible_flags.append(False)
            elif int(b1["q_types"][0].item()) == TYPE_NOUL:
                lwf_eligible_flags.append(bool((tids_1[0, :2, :] >= 0).any(dim=-1).all().item()))
            else:
                kk = len(b1["opt_keys"][0])
                lwf_eligible_flags.append(kk >= 2 and bool((tids_1[0, :kk, :] >= 0).any(dim=-1).all().item()))
        n_lwf_full = sum(1 for flag in lwf_eligible_flags if flag)

        psr_acc = 0.0
        kd_acc = 0.0
        lwf_acc = 0.0
        loss_terms: list[torch.Tensor] = []
        for idx_e, (it, b1, tids_1, has_t) in enumerate(prepared_entries):
            dev_in_1 = move_model_inputs(b1["model_inputs"], device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out_1 = model(
                    model_inputs=dev_in_1,
                    question_spans=b1["question_spans"],
                    option_spans=b1["option_spans"],
                    q_types=b1["q_types"].to(device=device),
                    row_indices=b1["row_indices"],
                    option_token_ids=tids_1,
                    anchor_positions=b1.get("anchor_positions"),
                )
            lg_1 = out_1["logits"].float()
            om_1 = out_1["opt_mask"]
            qt_1 = out_1["q_types"]
            k_1 = len(b1["opt_keys"][0])
            k_max_1 = int(lg_1.shape[1])
            g_t = torch.zeros((1, k_max_1), dtype=torch.float32, device=device)
            g_t[0, :k_1] = torch.tensor(
                _align_map_to_opt_keys(it["gold_map"], it["kind"], b1["opt_keys"][0]),
                dtype=torch.float32,
                device=device,
            )
            psr_1, _ = typed_proper_scoring_loss(
                lg_1, g_t, om_1, qt_1, out_1["q_num_opts"],
                w_rps=float(rps_weight), w_brier=float(brier_weight), reduction="mean",
            )
            item_loss = ((1.0 - eff_beta_full) / float(q_total)) * psr_1
            psr_acc += float(psr_1.item()) / float(q_total)

            if has_t and n_teacher > 0:
                t_t = torch.zeros((1, k_max_1), dtype=torch.float32, device=device)
                t_t[0, :k_1] = torch.tensor(
                    _align_map_to_opt_keys(it["teacher_map"], it["kind"], b1["opt_keys"][0]),
                    dtype=torch.float32,
                    device=device,
                )
                has_t_1 = torch.ones((1,), dtype=torch.bool, device=device)
                kd_1 = compute_kd_kl_loss(lg_1, t_t, om_1, has_t_1, tau=float(tau_kd))
                item_loss = item_loss + (float(beta_kd) / float(q_total)) * kd_1
                kd_acc += float(kd_1.item()) / float(n_teacher)

            if float(lwf_weight) > 0.0 and lwf_eligible_flags[idx_e] and n_lwf_full > 0:
                lwf_1 = compute_qwen4_lwf_kl_loss(
                    lg_1,
                    out_1.get("lm_logits"),
                    om_1,
                    out_1["q_num_opts"],
                    tau=float(tau_lwf),
                    lm_active_mask=out_1.get("lm_residual_active_mask"),
                )
                item_loss = item_loss + (float(lwf_weight) / float(n_lwf_full)) * lwf_1
                lwf_acc += float(lwf_1.item()) / float(n_lwf_full)

            if float(kl_lm_head_weight) > 0.0 and out_1.get("teacher_lm_logits") is not None:
                kl_lm_1 = compute_qwen4_lwf_kl_loss(
                    lg_1,
                    out_1.get("teacher_lm_logits"),
                    om_1,
                    out_1["q_num_opts"],
                    tau=float(tau_lwf),
                )
                item_loss = item_loss + (float(kl_lm_head_weight) / float(q_total)) * kl_lm_1
                lwf_acc += float(kl_lm_1.item()) / float(q_total)

            if backward_scale is not None:
                if torch.isfinite(item_loss):
                    (item_loss * float(backward_scale)).backward()
                loss_terms.append(item_loss.detach())
            else:
                loss_terms.append(item_loss)

        total_main = torch.stack(loss_terms).sum() if loss_terms else torch.zeros((), device=device, dtype=torch.float32)
        st_main = {
            "psr": psr_acc,
            "kd": kd_acc,
            "js": 0.0,
            "lwf": lwf_acc,
            "perm_kl": 0.0,
            "noul_flip": 0.0,
            "kd_frac": kd_frac_full,
        }
        return total_main, st_main

    prompt_style = str(getattr(model.config, "prompt_style", "clef_legacy") or "clef_legacy")
    use_lora_flag = bool(getattr(model.config, "use_lora", False))
    try:
        batch = prepare_qwen4_decision_batch(
            processor,
            prepped,
            max_state_chars=max_state_chars,
            max_seq_len=max_seq_len,
            on_overflow="truncate_state",
            prompt_style=prompt_style,
        )
    except ValueError as exc:
        if "exceeds max_seq_len" not in str(exc):
            raise
        if len(chunk) > 1:
            if use_lora_flag:
                total, stats = _run_unpadded_main_items()
                batch = None
            else:
                return _split_and_recurse()
        else:
            print(f"[warn] skipping single >max_seq_len item ({chunk[0].get('pack_tag', chunk[0].get('source', '?'))}): {exc}", flush=True)
            return torch.zeros((), device=device, dtype=torch.float32), {
                "psr": 0.0,
                "kd": 0.0,
                "js": 0.0,
                "lwf": 0.0,
                "perm_kl": 0.0,
                "noul_flip": 0.0,
                "kd_frac": 0.0,
            }

    if batch is not None:
        bsz, seq_len = int(batch["model_inputs"]["input_ids"].shape[0]), int(batch["model_inputs"]["input_ids"].shape[1])
        attn_mask = batch["model_inputs"].get("attention_mask")
        needs_unpadded_lora = (
            use_lora_flag
            and bsz > 1
            and (
                (attn_mask is not None and not bool(torch.all(attn_mask == 1).item()))
                or (bsz * seq_len) > int(max_fwd_tokens)
            )
        )
        if needs_unpadded_lora:
            del batch
            total, stats = _run_unpadded_main_items()
        else:
            if bsz > 1 and (bsz * seq_len) > int(max_fwd_tokens):
                del batch
                return _split_and_recurse()

            tok = getattr(processor, "tokenizer", processor)
            need_tids_b = bool(model.config.use_lm_head_residual or (float(kl_lm_head_weight) > 0.0 and model._has_teacher_lm_slice()))
            opt_tids = (
                build_option_token_ids_tensor(tok, batch["opt_keys"], batch["q_types"])
                if need_tids_b
                else None
            )

            dev_in = None
            try:
                dev_in = move_model_inputs(batch["model_inputs"], device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(
                        model_inputs=dev_in,
                        question_spans=batch["question_spans"],
                        option_spans=batch["option_spans"],
                        q_types=batch["q_types"].to(device=device),
                        row_indices=batch["row_indices"],
                        option_token_ids=opt_tids,
                        anchor_positions=batch.get("anchor_positions"),
                    )
            except torch.OutOfMemoryError:
                del batch, dev_in
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if bsz > 1:
                    if use_lora_flag:
                        total, stats = _run_unpadded_main_items()
                        out = None
                    else:
                        return _split_and_recurse()
                else:
                    raise

            if out is not None:
                logits = out["logits"].float()
                opt_mask = out["opt_mask"]
                q_types = out["q_types"]
                q_count, k_max = logits.shape

                gold_t = torch.zeros((q_count, k_max), dtype=torch.float32, device=device)
                teacher_t = torch.zeros((q_count, k_max), dtype=torch.float32, device=device)
                has_teacher = torch.zeros((q_count,), dtype=torch.bool, device=device)
                for bi, (it, keys) in enumerate(zip(prepped, batch["opt_keys"])):
                    k = len(keys)
                    gold_t[bi, :k] = torch.tensor(_align_map_to_opt_keys(it["gold_map"], it["kind"], keys), dtype=torch.float32, device=device)
                    if it.get("teacher_map") is not None:
                        teacher_t[bi, :k] = torch.tensor(_align_map_to_opt_keys(it["teacher_map"], it["kind"], keys), dtype=torch.float32, device=device)
                        has_teacher[bi] = True

                psr, _ = typed_proper_scoring_loss(
                    logits, gold_t, opt_mask, q_types, out["q_num_opts"],
                    w_rps=float(rps_weight), w_brier=float(brier_weight), reduction="mean",
                )
                kd = compute_kd_kl_loss(logits, teacher_t, opt_mask, has_teacher, tau=float(tau_kd))
                kd_frac = float(has_teacher.float().mean().item())
                eff_beta = float(beta_kd) * kd_frac
                lwf = compute_qwen4_lwf_kl_loss(
                    logits,
                    out.get("lm_logits"),
                    opt_mask,
                    out["q_num_opts"],
                    tau=float(tau_lwf),
                    lm_active_mask=out.get("lm_residual_active_mask"),
                )
                kl_lm_t = (
                    compute_qwen4_lwf_kl_loss(
                        logits,
                        out.get("teacher_lm_logits"),
                        opt_mask,
                        out["q_num_opts"],
                        tau=float(tau_lwf),
                    )
                    if float(kl_lm_head_weight) > 0.0 and out.get("teacher_lm_logits") is not None
                    else logits.sum() * 0.0
                )
                main_loss = (
                    (1.0 - eff_beta) * psr
                    + eff_beta * kd
                    + float(lwf_weight) * lwf
                    + float(kl_lm_head_weight) * kl_lm_t
                )
                stats = {
                    "psr": float(psr.item()),
                    "kd": float(kd.item()),
                    "js": 0.0,
                    "lwf": float(lwf.item()) + float(kl_lm_t.item()),
                    "perm_kl": 0.0,
                    "noul_flip": 0.0,
                    "kd_frac": kd_frac,
                }

                if backward_scale is not None:
                    if torch.isfinite(main_loss):
                        (main_loss * float(backward_scale)).backward()
                    total = main_loss.detach()
                else:
                    total = main_loss

    # Option-order permutation consistency (JS or symmetric KL)
    use_perm = (float(js_weight) > 0.0 or float(perm_kl_weight) > 0.0) and int(js_pairs) > 0
    if use_perm:
        cands_c = [it for it in chunk if it["kind"] == "choice" and len(it["options"]) >= 2 and int(it.get("approx_chars", 0)) <= 4000][: int(js_pairs)]
        cands_s = [it for it in chunk if it["kind"] in ("score", "noul") and isinstance(it.get("state"), Mapping) and len(it["state"]) >= 2 and int(it.get("approx_chars", 0)) <= 4000][: max(1, int(js_pairs) // 2)]
        cands = cands_c + cands_s
        if cands:
            for js_i in range(0, len(cands), 2):
                sub = cands[js_i : js_i + 2]
                sub_w = float(len(sub)) / float(len(cands))
                aux_terms: list[torch.Tensor] = []
                try:
                    if float(js_weight) > 0.0:
                        l_js = compute_qwen4_permutation_consistency_loss(
                            model, processor, sub, device=device, rng=rng, max_seq_len=max_seq_len, mode="js"
                        )
                        stats["js"] += float(l_js.item()) * sub_w
                        aux_terms.append(float(js_weight) * sub_w * l_js)
                    if float(perm_kl_weight) > 0.0:
                        l_pkl = compute_qwen4_permutation_consistency_loss(
                            model, processor, sub, device=device, rng=rng, max_seq_len=max_seq_len, mode="sym_kl"
                        )
                        stats["perm_kl"] += float(l_pkl.item()) * sub_w
                        aux_terms.append(float(perm_kl_weight) * sub_w * l_pkl)
                except ValueError as exc:
                    if "exceeds max_seq_len" in str(exc):
                        continue
                    raise
                if aux_terms:
                    aux_loss = sum(aux_terms)
                    if backward_scale is not None:
                        if torch.isfinite(aux_loss):
                            (aux_loss * float(backward_scale)).backward()
                        total = total + aux_loss.detach()
                    else:
                        total = total + aux_loss

    # Polarity-flip antisymmetry consistency for noul verifiers
    if float(noul_flip_weight) > 0.0 and int(noul_flip_pairs) > 0:
        noul_cands = [it for it in chunk if it["kind"] == "noul" and int(it.get("approx_chars", 0)) <= 4000][: int(noul_flip_pairs)]
        if noul_cands:
            try:
                l_nf = compute_qwen4_noul_antisymmetry_loss(
                    model, processor, noul_cands, device=device, max_seq_len=max_seq_len
                )
                stats["noul_flip"] = float(l_nf.item())
                scaled_nf = float(noul_flip_weight) * l_nf
                if backward_scale is not None:
                    if torch.isfinite(scaled_nf):
                        (scaled_nf * float(backward_scale)).backward()
                    total = total + scaled_nf.detach()
                else:
                    total = total + scaled_nf
            except ValueError as exc:
                if "exceeds max_seq_len" not in str(exc):
                    raise

    return total, stats


def _sync_dir_to_bucket(local_dir: Path, bucket_uri: str) -> bool:
    """Sync a ~33 MB Clef head checkpoint directly to HF Bucket if requested."""
    if not bucket_uri.strip():
        return False
    clean_uri = bucket_uri.rstrip("/") + "/" + local_dir.name
    try:
        res = subprocess.run(
            ["hf", "buckets", "sync", str(local_dir), clean_uri],
            check=False,
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            return True
        print(f"[warn] hf buckets sync exited {res.returncode}: {res.stderr.strip()}", flush=True)
    except Exception as exc:
        print(f"[warn] bucket sync failed: {exc}", flush=True)
    return False


def _record_ckpt_hashes(ckpt_dir: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for fp in sorted(ckpt_dir.iterdir()):
        if fp.is_file():
            h = hashlib.sha256()
            with fp.open("rb") as fh:
                for blk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(blk)
            hashes[fp.name] = h.hexdigest()
    return hashes


def step_optimizer_with_finite_guard(
    optimizer: torch.optim.Optimizer,
    trainable_params: Sequence[torch.nn.Parameter],
    *,
    max_grad_norm: float = 1.0,
    stats: Mapping[str, float] | None = None,
    skip_nonfinite: bool = True,
) -> tuple[bool, str]:
    """Clip gradients and step optimizer only when all loss stats, gradients, and grad norm are finite."""
    if skip_nonfinite and stats is not None:
        bad_stats = [k for k, v in stats.items() if not math.isfinite(float(v))]
        if bad_stats:
            optimizer.zero_grad(set_to_none=True)
            return False, f"nonfinite_stats:{','.join(bad_stats)}"

    if skip_nonfinite:
        for p in trainable_params:
            if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                optimizer.zero_grad(set_to_none=True)
                return False, "nonfinite_grad"

    total_norm = torch.nn.utils.clip_grad_norm_(trainable_params, float(max_grad_norm))
    if skip_nonfinite and not math.isfinite(float(total_norm)):
        optimizer.zero_grad(set_to_none=True)
        return False, "nonfinite_grad_norm"

    optimizer.step()
    return True, "ok"


def evaluate_nonfinite_stop_criteria(
    skipped_nonfinite_steps: int,
    consecutive_nonfinite_steps: int,
    *,
    max_nonfinite_skips: int = 10,
    max_consecutive_nonfinite: int = 3,
) -> tuple[bool, str]:
    """Return `(should_abort, reason)` when cumulative or consecutive non-finite skips exceed bounds."""
    if int(max_consecutive_nonfinite) > 0 and int(consecutive_nonfinite_steps) >= int(max_consecutive_nonfinite):
        return True, f"max_consecutive_nonfinite_exceeded:{consecutive_nonfinite_steps}>={max_consecutive_nonfinite}"
    if int(max_nonfinite_skips) > 0 and int(skipped_nonfinite_steps) >= int(max_nonfinite_skips):
        return True, f"max_nonfinite_skips_exceeded:{skipped_nonfinite_steps}>={max_nonfinite_skips}"
    return False, "ok"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", type=str, default=DEFAULT_QWEN4_MODEL_ID)
    p.add_argument("--data-root", type=Path, default=None, help="Optional legacy text-KD JSONL/parquet root directory.")
    p.add_argument("--kd-parquet", action="append", default=[], help="PR #46 QWEN4_KD_PARQUET_SCHEMA parquet path/glob (e.g. qwen4_35b_a3b_text_25k.parquet, vqa_25k.parquet).")
    p.add_argument("--replay-parquet", action="append", default=[], help="Audited Karpo/legacy replay parquet path/glob (e.g. replay_combined_40000.parquet, replay_longctx_48000.parquet).")
    p.add_argument("--replay-max-rows", type=int, default=0, help="Optional cap (>0) on replay rows kept after firewall exclusion.")
    p.add_argument("--disagreement-policy", type=str, default="wclip", choices=["wclip", "keep_all", "require_agree", "gold_fallback"])
    p.add_argument("--min-valid-mass", type=float, default=0.95)
    add_holdout_firewall_args(p)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--bucket-uri", type=str, default="")
    p.add_argument("--init-clef-ckpt", type=Path, default=None, help="Optional saved Clef head checkpoint dir to resume from.")
    p.add_argument("--start-step", type=int, default=0, help="Resume step counter (continues from start_step + 1 through --steps).")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-per-source", type=int, default=20000)
    p.add_argument("--max-state-chars", type=int, default=0)
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--short-bs", type=int, default=16)
    p.add_argument("--med-bs", type=int, default=8)
    p.add_argument("--long-bs", type=int, default=4)
    p.add_argument("--max-batch-tokens", type=int, default=12288)
    p.add_argument("--max-fwd-tokens", type=int, default=16384)
    p.add_argument("--lr-head", type=float, default=2.0e-4)
    p.add_argument("--lora-lr", type=float, default=5.0e-5)
    p.add_argument("--lr-schedule", type=str, default="wsd", choices=["wsd", "cosine"])
    p.add_argument("--min-lr-ratio", type=float, default=0.10)
    p.add_argument("--warmup-steps", type=int, default=80)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--skip-nonfinite", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-nonfinite-skips", type=int, default=10, help="Hard-abort training if total skipped non-finite steps reaches this cap (<=0 disables).")
    p.add_argument("--max-consecutive-nonfinite", type=int, default=3, help="Hard-abort training if consecutive non-finite steps reaches this cap (<=0 disables).")
    p.add_argument("--beta-kd", type=float, default=0.55)
    p.add_argument("--tau-kd", type=float, default=1.5)
    p.add_argument("--brier-weight", type=float, default=0.50)
    p.add_argument("--rps-weight", type=float, default=0.25)
    p.add_argument("--js-weight", type=float, default=0.35)
    p.add_argument("--js-pairs", type=int, default=4)
    p.add_argument("--lwf-weight", type=float, default=0.0)
    p.add_argument("--tau-lwf", type=float, default=1.5)
    p.add_argument("--perm-kl-weight", type=float, default=0.0)
    p.add_argument("--noul-flip-weight", type=float, default=0.0)
    p.add_argument("--noul-flip-pairs", type=int, default=2)
    p.add_argument("--head-width", type=int, default=768)
    p.add_argument("--sab-heads", type=int, default=8)
    p.add_argument("--sab-ffn", type=int, default=1536)
    p.add_argument("--per-type-scalar-mix", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--hook-layer-scope", type=str, default="qsa", choices=["qsa", "all_upper", "all"])
    p.add_argument(
        "--prompt-style",
        type=str,
        default="auto",
        choices=["auto", "clef_legacy", "zero_shot_shared", "zero_shot_exact"],
        help="Prompt formatting style (`auto` picks `zero_shot_shared` when --use-lm-head-residual is set).",
    )
    p.add_argument("--use-lm-head-residual", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--lm-head-mode",
        type=str,
        default="full",
        choices=["none", "option_slice", "full"],
        help="`none` removes lm_head physically; `option_slice` keeps ~240KB option rows and drops full lm_head; `full` keeps HF lm_head.",
    )
    p.add_argument("--truncate-num-layers", type=int, default=None, help="Optionally truncate Qwen4 trunk to first N layers (e.g. 24 or 20).")
    p.add_argument("--fp32-deltanet-state", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--offload-ple-to-cpu", action=argparse.BooleanOptionalAction, default=False, help="Keep frozen 20.48B PLE ngram_embedding tables in CPU RAM (0 GPU VRAM).")
    p.add_argument("--kl-lm-head-weight", type=float, default=0.0, help="Warm-start KL loss from option_slice teacher logprobs into Clef head (even when lm_head_mode=none).")
    p.add_argument("--alpha-clef-init", type=float, default=0.0)
    p.add_argument("--tau-lm-init", type=float, default=1.0)
    p.add_argument("--use-lora", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--lora-layer-min", type=int, default=None)
    p.add_argument("--longctx-repeat", type=int, default=2)
    p.add_argument("--high-k-repeat", type=int, default=2)
    p.add_argument("--include-herb380-v2", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--include-non-english", action="store_true")
    p.add_argument("--allow-non-kd", action="store_true")
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--max-wall-seconds", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=20261204)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.preflight_audit:
        fw_probe, fw_registries = build_mandatory_holdout_probe_from_args(args)
        unprotected = bool(args.allow_unprotected_no_firewall)
        gate_failures: list[str] = []
        input_files: list[str] = []
        stream_audits: dict[str, Any] = {}
        sq_pf, id_pf, _ = collect_qwen4_blocked_sq_hashes(
            fixed1k_path=(args.fixed1k if args.fixed1k and Path(args.fixed1k).expanduser().is_file() else None),
            blocked_manifests=args.blocked_manifest,
        )
        if args.data_root is not None:
            dr = Path(args.data_root).expanduser()
            if fw_probe is None:
                gate_failures.append("unprotected_data_root_disallowed")
            elif not dr.exists():
                gate_failures.append("missing_data_root")
            else:
                dr_rng = random.Random(int(args.seed))
                dr_admitted, dr_audit, dr_files = audit_and_load_data_root_items(
                    dr,
                    fw_probe=fw_probe,
                    sq_hashes=sq_pf,
                    id_hashes=id_pf,
                    args=args,
                    rng=dr_rng,
                )
                input_files.extend(dr_files)
                stream_audits["data_root"] = dr_audit
                if not dr_admitted:
                    gate_failures.append("zero_data_root_rows_survived_exclusion")

        if args.replay_parquet:
            if fw_probe is None:
                gate_failures.append("unprotected_replay_parquet_disallowed")
            elif resolve_parquet_files(args.replay_parquet):
                rp_items, rp_audit = load_audited_replay_parquet_items(
                    args.replay_parquet,
                    fw_probe=fw_probe,
                    sq_hashes=sq_pf,
                    id_hashes=id_pf,
                    max_rows=int(args.replay_max_rows),
                    seed=int(args.seed),
                )
                input_files.extend(rp_audit["files"])
                stream_audits["replay"] = rp_audit
                if not rp_items:
                    gate_failures.append("zero_replay_rows_survived_exclusion")
            elif not unprotected:
                raise FileNotFoundError(f"No Parquet files matched --replay-parquet: {args.replay_parquet}")
            else:
                gate_failures.append("missing_replay_parquet_files")

        if args.kd_parquet:
            if resolve_parquet_files(args.kd_parquet):
                kd_rows_pf, kd_audit_pf = load_qwen4_kd_parquet_rows(
                    args.kd_parquet,
                    modality=None,
                    disagreement_policy=str(args.disagreement_policy),
                    min_valid_mass=float(args.min_valid_mass),
                    blocked_eval_index=fw_probe,
                    blocked_ids=args.blocked_id,
                    blocked_hashes=args.blocked_hash,
                )
                input_files.extend(kd_audit_pf["files"])
                stream_audits["kd"] = kd_audit_pf
                if not kd_rows_pf:
                    gate_failures.append("zero_kd_rows_survived_exclusion")
            elif not unprotected:
                raise FileNotFoundError(f"No Parquet files matched --kd-parquet: {args.kd_parquet}")
            else:
                gate_failures.append("missing_kd_parquet_files")
        elif "data_root" not in stream_audits and "replay" not in stream_audits:
            gate_failures.append("missing_kd_parquet_files")

        report = build_preflight_audit_report(
            entry_point="scripts/train_qwen4_clef.py",
            input_files=input_files,
            firewall_registries=fw_registries,
            stream_audits=stream_audits,
            allow_unprotected_no_firewall=unprotected,
            gate_failure_reasons=gate_failures,
        )
        if args.out_dir is not None:
            out_pf = Path(args.out_dir).expanduser()
            out_pf.mkdir(parents=True, exist_ok=True)
            (out_pf / "preflight_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0 if report["gate_pass"] else 2

    if args.out_dir is None:
        raise ValueError("--out-dir is required unless --preflight-audit is set")
    if args.data_root is None and not args.kd_parquet and not args.replay_parquet:
        raise ValueError("Provide --data-root, --kd-parquet, and/or --replay-parquet")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    rng = random.Random(int(args.seed))
    torch.manual_seed(int(args.seed))

    if bool(args.allow_unprotected_no_firewall):
        fw_probe = None
        sq_hashes, id_hashes, fw_counts = set(), set(), {"unprotected_override": 1}
    else:
        fw_probe, fw_registries = build_mandatory_holdout_probe_from_args(args)
        sq_hashes, id_hashes, fw_counts = collect_qwen4_blocked_sq_hashes(
            fixed1k_path=(args.fixed1k if args.fixed1k and Path(args.fixed1k).expanduser().is_file() else None),
            blocked_manifests=args.blocked_manifest,
        )
        fw_counts["holdout_registries"] = len(fw_registries)

    from transformers import AutoConfig, AutoProcessor, Qwen4MoeForConditionalGeneration

    bb_cfg = AutoConfig.from_pretrained(args.model_id, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    backbone = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.model_id,
        config=bb_cfg,
        torch_dtype=dtype,
        device_map=None,
    )
    n_ple_mods, n_ple_params = move_qwen4_backbone_to_device(
        backbone, device, offload_ple_to_cpu=bool(args.offload_ple_to_cpu)
    )
    if bool(args.offload_ple_to_cpu):
        print(f"[qwen4_clef_train] offloaded PLE ngram_embedding modules={n_ple_mods} params={n_ple_params:,} to CPU", flush=True)

    if args.init_clef_ckpt is not None:
        ckpt_dir = args.init_clef_ckpt.expanduser()
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(f"Resume Clef checkpoint directory not found: {ckpt_dir}")
        model, _ = load_qwen4_clef_checkpoint(ckpt_dir, backbone=backbone, device=device)
    else:
        eff_prompt_style = str(args.prompt_style)
        eff_res_flag = bool(args.use_lm_head_residual) or str(args.lm_head_mode) == "option_slice"
        if str(args.lm_head_mode) == "none":
            eff_res_flag = False
        if eff_prompt_style == "auto":
            eff_prompt_style = "zero_shot_shared" if eff_res_flag else "clef_legacy"
        tok_init = getattr(processor, "tokenizer", processor)
        teacher_slice_tuple = None
        if str(args.lm_head_mode) == "none" and float(args.kl_lm_head_weight) > 0.0:
            tids_init = collect_canonical_option_token_ids(tok_init)
            if tids_init:
                teacher_slice_tuple = extract_option_lm_slice(backbone, tids_init)
        clef_cfg = HerbQwen4ClefConfig.from_backbone_config(
            bb_cfg,
            backbone_model_id=args.model_id,
            head_width=int(args.head_width),
            sab_heads=int(args.sab_heads),
            sab_ffn=int(args.sab_ffn),
            per_type_scalar_mix=bool(args.per_type_scalar_mix),
            max_seq_len=int(args.max_seq_len),
            hook_layer_scope=str(args.hook_layer_scope),
            prompt_style=eff_prompt_style,
            use_lm_head_residual=eff_res_flag,
            lm_head_mode=str(args.lm_head_mode),
            truncate_num_layers=args.truncate_num_layers,
            fp32_deltanet_state=bool(args.fp32_deltanet_state),
            alpha_clef_init=float(args.alpha_clef_init),
            tau_lm_init=float(args.tau_lm_init),
            use_lora=bool(args.use_lora),
            lora_r=int(args.lora_r),
            lora_alpha=float(args.lora_alpha),
            lora_layer_min=args.lora_layer_min,
        )
        model = HerbQwen4Clef(backbone=backbone, config=clef_cfg, tokenizer=tok_init)
        model.head.to(device=device, dtype=torch.float32)
        if teacher_slice_tuple is not None:
            model.set_option_lm_slice(*teacher_slice_tuple, teacher_only=True)
    model.head.to(device=device, dtype=torch.float32)
    if model.alpha_clef is not None:
        model.alpha_clef.data = model.alpha_clef.data.to(device=device, dtype=torch.float32)
    if model.tau_lm is not None:
        model.tau_lm.data = model.tau_lm.data.to(device=device, dtype=torch.float32)

    p_counts = model.param_counts()
    if p_counts["backbone_base_trainable"] != 0:
        raise AssertionError(f"Expected 0 trainable base backbone params, got {p_counts}")

    param_groups = build_qwen4_clef_param_groups(
        model,
        lr_head=float(args.lr_head),
        lr_lora=float(args.lora_lr),
        weight_decay=float(args.weight_decay),
    )
    if audit_zero_wd_names(param_groups):
        raise AssertionError("Zero-WD audit failed")
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-6)

    items: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    if args.data_root is not None:
        dr_items, dr_audit, _dr_files = audit_and_load_data_root_items(
            args.data_root.expanduser(),
            fw_probe=fw_probe,
            sq_hashes=sq_hashes,
            id_hashes=id_hashes,
            args=args,
            rng=rng,
        )
        items.extend(dr_items)
        source_counts.update(dr_audit.get("by_source") or {})
        source_counts["data_root_dropped"] = int(dr_audit.get("dropped", 0))

    if args.replay_parquet:
        rp_items, rp_audit = load_audited_replay_parquet_items(
            args.replay_parquet,
            fw_probe=fw_probe,
            sq_hashes=sq_hashes,
            id_hashes=id_hashes,
            max_rows=int(args.replay_max_rows),
            seed=int(args.seed),
        )
        items.extend(rp_items)
        source_counts["replay_parquet_items"] = len(rp_items)
        source_counts["replay_parquet_dropped"] = int(rp_audit.get("dropped", 0))

    if args.kd_parquet:
        kd_rows, kd_audit = load_qwen4_kd_parquet_rows(
            args.kd_parquet,
            modality=None,
            disagreement_policy=str(args.disagreement_policy),
            min_valid_mass=float(args.min_valid_mass),
            blocked_eval_index=fw_probe,
            blocked_ids=args.blocked_id,
            blocked_hashes=args.blocked_hash,
        )
        pq_items = kd_tern_rows_to_clef_items(kd_rows)
        items.extend(pq_items)
        source_counts["kd_parquet_rows"] = len(kd_rows)
        source_counts["kd_parquet_items"] = len(pq_items)
        source_counts["kd_parquet_dropped"] = int(kd_audit.get("dropped_total", 0))

    items, fw_dropped = filter_items_against_eval_firewall(items, sq_hashes=sq_hashes, id_hashes=id_hashes)
    if not items:
        raise RuntimeError("Zero training items left after loading and firewall exclusion")

    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[qwen4_clef_train] items={len(items)} firewall_dropped={fw_dropped} counts={p_counts} sources={source_counts}",
        flush=True,
    )

    start_step = max(0, int(args.start_step))
    if start_step > 0:
        rng.seed(int(args.seed) + start_step)
        rng.shuffle(items)

    batches = build_length_bucketed_batches(
        items, rng=rng, short_bs=int(args.short_bs), med_bs=int(args.med_bs), long_bs=int(args.long_bs),
        max_batch_tokens=int(args.max_batch_tokens), max_seq_len=int(args.max_seq_len),
    )
    b_idx = 0
    t0 = time.perf_counter()
    model.train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    ckpt_hashes: dict[str, dict[str, str]] = {}
    completed_steps = start_step
    skipped_nonfinite_steps = 0
    consecutive_nonfinite_steps = 0
    aborted_nonfinite = False
    abort_reason = ""
    latest_finite_ckpt_dir: Path | None = None
    stopped_early = False

    for step in range(start_step + 1, int(args.steps) + 1):
        mult = compute_lr_multiplier(
            step - 1, total_steps=int(args.steps), warmup_steps=int(args.warmup_steps),
            lr_schedule=str(args.lr_schedule), min_lr_ratio=float(args.min_lr_ratio),
        )
        for pg in optimizer.param_groups:
            pg["lr"] = float(pg["base_lr"]) * mult

        optimizer.zero_grad(set_to_none=True)
        agg = {"psr": 0.0, "kd": 0.0, "js": 0.0, "lwf": 0.0, "perm_kl": 0.0, "noul_flip": 0.0, "kd_frac": 0.0}
        accum = max(1, int(args.grad_accum))
        for _ in range(accum):
            if b_idx >= len(batches):
                batches = build_length_bucketed_batches(
                    items, rng=rng, short_bs=int(args.short_bs), med_bs=int(args.med_bs), long_bs=int(args.long_bs),
                    max_batch_tokens=int(args.max_batch_tokens), max_seq_len=int(args.max_seq_len),
                )
                b_idx = 0
            chunk = batches[b_idx]
            b_idx += 1
            _loss, st = compute_qwen4_clef_step_loss(
                model, processor, chunk,
                device=device, rng=rng, max_state_chars=int(args.max_state_chars), max_seq_len=int(args.max_seq_len),
                beta_kd=float(args.beta_kd), tau_kd=float(args.tau_kd), brier_weight=float(args.brier_weight),
                rps_weight=float(args.rps_weight), js_weight=float(args.js_weight), js_pairs=int(args.js_pairs),
                lwf_weight=float(args.lwf_weight), kl_lm_head_weight=float(args.kl_lm_head_weight), tau_lwf=float(args.tau_lwf),
                perm_kl_weight=float(args.perm_kl_weight), noul_flip_weight=float(args.noul_flip_weight),
                noul_flip_pairs=int(args.noul_flip_pairs),
                backward_scale=1.0 / float(accum), max_fwd_tokens=int(args.max_fwd_tokens),
            )
            for k in agg:
                agg[k] += st[k] / float(accum)

        stepped, skip_reason = step_optimizer_with_finite_guard(
            optimizer,
            trainable_params,
            max_grad_norm=float(args.max_grad_norm),
            stats=agg,
            skip_nonfinite=bool(args.skip_nonfinite),
        )
        if stepped:
            consecutive_nonfinite_steps = 0
        else:
            skipped_nonfinite_steps += 1
            consecutive_nonfinite_steps += 1
            print(
                f"[warn] step {step}/{args.steps} skipped non-finite update ({skip_reason}, consec={consecutive_nonfinite_steps}, total_skipped={skipped_nonfinite_steps})",
                flush=True,
            )
            should_abort, stop_why = evaluate_nonfinite_stop_criteria(
                skipped_nonfinite_steps,
                consecutive_nonfinite_steps,
                max_nonfinite_skips=int(args.max_nonfinite_skips),
                max_consecutive_nonfinite=int(args.max_consecutive_nonfinite),
            )
            if should_abort:
                aborted_nonfinite = True
                abort_reason = stop_why
                print(
                    f"[error] step {step}/{args.steps} hard-aborting training ({stop_why}); preserving latest_finite_ckpt={latest_finite_ckpt_dir}",
                    flush=True,
                )
                break
        completed_steps = step

        wall_hit = float(args.max_wall_seconds) > 0.0 and (time.perf_counter() - t0) >= float(args.max_wall_seconds)
        if step == start_step + 1 or step == 25 or step % int(args.log_every) == 0 or step == int(args.steps) or wall_hit:
            elapsed = time.perf_counter() - t0
            steps_done_session = max(1, step - start_step)
            rate = steps_done_session / max(elapsed, 1e-3)
            eta = (int(args.steps) - step) / max(rate, 1e-6)
            print(
                f"[qwen4_clef] step {step}/{args.steps} lr={optimizer.param_groups[0]['lr']:.2e} "
                f"psr={agg['psr']:.4f} kd={agg['kd']:.4f} js={agg['js']:.4f} "
                f"lwf={agg['lwf']:.4f} pkl={agg['perm_kl']:.4f} nflip={agg['noul_flip']:.4f} "
                f"kd_frac={agg['kd_frac']:.2f} skipped={skipped_nonfinite_steps} ({rate:.3f} step/s, elapsed={elapsed:.0f}s, eta={eta:.0f}s)",
                flush=True,
            )

        if int(args.save_every) > 0 and step % int(args.save_every) == 0 and step < int(args.steps) and not wall_hit:
            all_params_finite = all(bool(torch.isfinite(p).all().item()) for p in trainable_params)
            if all_params_finite:
                cdir = out_dir / f"ckpt_step_{step}"
                save_qwen4_clef_checkpoint(model, cdir, extra_meta={"step": step, "psr": round(agg["psr"], 5) if math.isfinite(agg["psr"]) else -1.0, "skipped_nonfinite_steps": skipped_nonfinite_steps})
                ckpt_hashes[cdir.name] = _record_ckpt_hashes(cdir)
                latest_finite_ckpt_dir = cdir
                _sync_dir_to_bucket(cdir, args.bucket_uri)
            else:
                aborted_nonfinite = True
                abort_reason = "nonfinite_trainable_params_before_ckpt_save"
                break

        if wall_hit:
            stopped_early = True
            break

    final_dir = out_dir / "final"
    all_params_finite_final = all(bool(torch.isfinite(p).all().item()) for p in trainable_params)
    if not aborted_nonfinite and all_params_finite_final:
        save_qwen4_clef_checkpoint(model, final_dir, extra_meta={"step": completed_steps, "stopped_early": stopped_early, "skipped_nonfinite_steps": skipped_nonfinite_steps})
        ckpt_hashes["final"] = _record_ckpt_hashes(final_dir)
        latest_finite_ckpt_dir = final_dir
    elif not all_params_finite_final and not aborted_nonfinite:
        aborted_nonfinite = True
        abort_reason = "nonfinite_trainable_params_at_finish"

    manifest = {
        "schema_version": "qwen4_clef_train_manifest_v1",
        "model_id": args.model_id,
        "steps_target": int(args.steps),
        "steps_completed": int(completed_steps),
        "skipped_nonfinite_steps": int(skipped_nonfinite_steps),
        "consecutive_nonfinite_steps": int(consecutive_nonfinite_steps),
        "aborted_nonfinite": bool(aborted_nonfinite),
        "abort_reason": abort_reason,
        "latest_finite_ckpt_dir": (str(latest_finite_ckpt_dir) if latest_finite_ckpt_dir is not None else None),
        "stopped_early": bool(stopped_early),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "param_counts": p_counts,
        "firewall": {"blocked_counts": fw_counts, "filtered_overlap_count": int(fw_dropped)},
        "source_counts": source_counts,
        "checkpoint_sha256": ckpt_hashes,
    }
    manifest_txt = json.dumps(manifest, indent=2) + "\n"
    (out_dir / "train_manifest.json").write_text(manifest_txt, encoding="utf-8")
    if latest_finite_ckpt_dir is not None and latest_finite_ckpt_dir.is_dir():
        (latest_finite_ckpt_dir / "train_manifest.json").write_text(manifest_txt, encoding="utf-8")
        _sync_dir_to_bucket(latest_finite_ckpt_dir, args.bucket_uri)
    head_bytes = (
        (latest_finite_ckpt_dir / "herb_qwen4_clef_head.safetensors").stat().st_size
        if latest_finite_ckpt_dir is not None and (latest_finite_ckpt_dir / "herb_qwen4_clef_head.safetensors").is_file()
        else 0
    )
    print(json.dumps({"steps_completed": completed_steps, "aborted_nonfinite": aborted_nonfinite, "abort_reason": abort_reason, "elapsed_sec": manifest["elapsed_sec"], "head_bytes": head_bytes}), flush=True)
    return 4 if aborted_nonfinite else 0


if __name__ == "__main__":
    raise SystemExit(main())
