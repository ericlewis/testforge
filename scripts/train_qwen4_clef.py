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
import gzip
import hashlib
import json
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
from testforge.modeling.herb_embeddinggemma2 import (  # noqa: E402
    _serialize_state_text,
    move_model_inputs,
)
from testforge.modeling.herb_qwen4_clef import (  # noqa: E402
    DEFAULT_QWEN4_MODEL_ID,
    HerbQwen4Clef,
    HerbQwen4ClefConfig,
    build_qwen4_clef_param_groups,
    load_qwen4_clef_checkpoint,
    prepare_qwen4_decision_batch,
    save_qwen4_clef_checkpoint,
)
from testforge.training.losses import audit_zero_wd_names, typed_proper_scoring_loss  # noqa: E402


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

    batch = prepare_qwen4_decision_batch(processor, view1 + view2, max_seq_len=max_seq_len)
    dev_in = move_model_inputs(batch["model_inputs"], device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model(
            model_inputs=dev_in,
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=batch["q_types"].to(device=device),
            row_indices=batch["row_indices"],
        )
    logits = out["logits"].float()
    opt_mask = out["opt_mask"]
    n = len(choice_items)

    js_vals: list[torch.Tensor] = []
    for i in range(n):
        keys1 = batch["opt_keys"][i]
        keys2 = batch["opt_keys"][n + i]
        k = len(keys1)
        if k < 2:
            continue
        p1 = F.softmax(logits[i, :k].masked_fill(~opt_mask[i, :k], -1e9), dim=-1)
        p2_raw = F.softmax(logits[n + i, :k].masked_fill(~opt_mask[n + i, :k], -1e9), dim=-1)
        idx_map = {str(ok): j for j, ok in enumerate(keys2)}
        p2 = torch.stack([p2_raw[idx_map[str(ok)]] for ok in keys1])
        m = 0.5 * (p1 + p2)
        kl1 = torch.sum(p1 * (torch.log(p1.clamp_min(1e-8)) - torch.log(m.clamp_min(1e-8))))
        kl2 = torch.sum(p2 * (torch.log(p2.clamp_min(1e-8)) - torch.log(m.clamp_min(1e-8))))
        js_vals.append(0.5 * (kl1 + kl2))
    return torch.stack(js_vals).mean() if js_vals else logits.sum() * 0.0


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
    backward_scale: float | None = 1.0,
    max_fwd_tokens: int = 16384,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run one length-guarded forward + head-only backward step (`no_grad` on frozen backbone)."""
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
            backward_scale=(None if backward_scale is None else float(backward_scale) * w_l),
            max_fwd_tokens=max_fwd_tokens,
        )
        r_loss, st_r = compute_qwen4_clef_step_loss(
            model, processor, right,
            device=device, rng=rng, max_state_chars=max_state_chars, max_seq_len=max_seq_len,
            beta_kd=beta_kd, tau_kd=tau_kd, brier_weight=brier_weight, rps_weight=rps_weight,
            js_weight=js_weight, js_pairs=js_pairs,
            backward_scale=(None if backward_scale is None else float(backward_scale) * w_r),
            max_fwd_tokens=max_fwd_tokens,
        )
        return (w_l * l_loss + w_r * r_loss), {k: (w_l * st_l[k] + w_r * st_r[k]) for k in st_l}

    try:
        batch = prepare_qwen4_decision_batch(
            processor,
            prepped,
            max_state_chars=max_state_chars,
            max_seq_len=max_seq_len,
            on_overflow="truncate_state",
        )
    except ValueError as exc:
        if "exceeds max_seq_len" not in str(exc):
            raise
        if len(chunk) > 1:
            return _split_and_recurse()
        print(f"[warn] skipping single >max_seq_len item ({chunk[0].get('pack_tag', chunk[0].get('source', '?'))}): {exc}", flush=True)
        return torch.zeros((), device=device, dtype=torch.float32), {"psr": 0.0, "kd": 0.0, "js": 0.0, "kd_frac": 0.0}

    bsz, seq_len = int(batch["model_inputs"]["input_ids"].shape[0]), int(batch["model_inputs"]["input_ids"].shape[1])

    if bsz > 1 and (bsz * seq_len) > int(max_fwd_tokens):
        del batch
        return _split_and_recurse()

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
            )
    except torch.OutOfMemoryError:
        del batch, dev_in
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if bsz > 1:
            return _split_and_recurse()
        raise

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
    main_loss = (1.0 - eff_beta) * psr + eff_beta * kd
    stats = {"psr": float(psr.item()), "kd": float(kd.item()), "js": 0.0, "kd_frac": kd_frac}

    if backward_scale is not None:
        (main_loss * float(backward_scale)).backward()
        total = main_loss.detach()
    else:
        total = main_loss

    if float(js_weight) > 0.0 and int(js_pairs) > 0:
        cands_c = [it for it in chunk if it["kind"] == "choice" and len(it["options"]) >= 2 and int(it.get("approx_chars", 0)) <= 4000][: int(js_pairs)]
        cands_s = [it for it in chunk if it["kind"] in ("score", "noul") and isinstance(it.get("state"), Mapping) and len(it["state"]) >= 2 and int(it.get("approx_chars", 0)) <= 4000][: max(1, int(js_pairs) // 2)]
        cands = cands_c + cands_s
        if cands:
            for js_i in range(0, len(cands), 2):
                sub = cands[js_i : js_i + 2]
                try:
                    l_js = compute_qwen4_permutation_js_loss(
                        model, processor, sub, device=device, rng=rng, max_seq_len=max_seq_len
                    )
                except ValueError as exc:
                    if "exceeds max_seq_len" in str(exc):
                        continue
                    raise
                sub_w = float(len(sub)) / float(len(cands))
                stats["js"] += float(l_js.item()) * sub_w
                scaled_js = float(js_weight) * sub_w * l_js
                if backward_scale is not None:
                    (scaled_js * float(backward_scale)).backward()
                    total = total + scaled_js.detach()
                else:
                    total = total + scaled_js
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


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", type=str, default=DEFAULT_QWEN4_MODEL_ID)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--fixed1k", type=Path, default=None, help="Path to fixed-1k.jsonl(.gz) for firewall exclusion.")
    p.add_argument("--blocked-manifest", type=Path, action="append", default=[])
    p.add_argument("--out-dir", type=Path, required=True)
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
    p.add_argument("--lr-head", type=float, default=4.0e-4)
    p.add_argument("--lr-schedule", type=str, default="wsd", choices=["wsd", "cosine"])
    p.add_argument("--min-lr-ratio", type=float, default=0.10)
    p.add_argument("--warmup-steps", type=int, default=120)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--beta-kd", type=float, default=0.55)
    p.add_argument("--tau-kd", type=float, default=1.5)
    p.add_argument("--brier-weight", type=float, default=0.50)
    p.add_argument("--rps-weight", type=float, default=0.25)
    p.add_argument("--js-weight", type=float, default=0.35)
    p.add_argument("--js-pairs", type=int, default=4)
    p.add_argument("--head-width", type=int, default=768)
    p.add_argument("--sab-heads", type=int, default=8)
    p.add_argument("--sab-ffn", type=int, default=1536)
    p.add_argument("--per-type-scalar-mix", action=argparse.BooleanOptionalAction, default=True)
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    rng = random.Random(int(args.seed))
    torch.manual_seed(int(args.seed))

    sq_hashes, id_hashes, fw_counts = collect_qwen4_blocked_sq_hashes(
        fixed1k_path=args.fixed1k,
        blocked_manifests=args.blocked_manifest,
    )

    from transformers import AutoConfig, AutoProcessor, Qwen4MoeForConditionalGeneration

    bb_cfg = AutoConfig.from_pretrained(args.model_id, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    backbone = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.model_id,
        config=bb_cfg,
        torch_dtype=dtype,
        device_map=None,
    )
    backbone.to(device)

    if args.init_clef_ckpt is not None:
        ckpt_dir = args.init_clef_ckpt.expanduser()
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(f"Resume Clef checkpoint directory not found: {ckpt_dir}")
        model, _ = load_qwen4_clef_checkpoint(ckpt_dir, backbone=backbone, device=device)
    else:
        clef_cfg = HerbQwen4ClefConfig.from_backbone_config(
            bb_cfg,
            backbone_model_id=args.model_id,
            head_width=int(args.head_width),
            sab_heads=int(args.sab_heads),
            sab_ffn=int(args.sab_ffn),
            per_type_scalar_mix=bool(args.per_type_scalar_mix),
            max_seq_len=int(args.max_seq_len),
        )
        model = HerbQwen4Clef(backbone=backbone, config=clef_cfg)
    model.head.to(device=device, dtype=torch.float32)

    p_counts = model.param_counts()
    if p_counts["backbone_trainable"] != 0:
        raise AssertionError(f"Expected 0 trainable backbone params, got {p_counts}")

    param_groups = build_qwen4_clef_param_groups(model, lr_head=float(args.lr_head), weight_decay=float(args.weight_decay))
    if audit_zero_wd_names(param_groups):
        raise AssertionError("Zero-WD audit failed")
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-6)

    items, source_counts = load_english_text_kd_corpus(
        args.data_root.expanduser(),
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
    items, fw_dropped = filter_items_against_eval_firewall(items, sq_hashes=sq_hashes, id_hashes=id_hashes)
    if not items:
        raise RuntimeError(f"Zero training items left after loading from {args.data_root}")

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
    trainable_params = [p for p in model.head.parameters() if p.requires_grad]
    ckpt_hashes: dict[str, dict[str, str]] = {}
    completed_steps = start_step
    stopped_early = False

    for step in range(start_step + 1, int(args.steps) + 1):
        mult = compute_lr_multiplier(
            step - 1, total_steps=int(args.steps), warmup_steps=int(args.warmup_steps),
            lr_schedule=str(args.lr_schedule), min_lr_ratio=float(args.min_lr_ratio),
        )
        for pg in optimizer.param_groups:
            pg["lr"] = float(pg["base_lr"]) * mult

        optimizer.zero_grad(set_to_none=True)
        agg = {"psr": 0.0, "kd": 0.0, "js": 0.0, "kd_frac": 0.0}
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
                backward_scale=1.0 / float(accum), max_fwd_tokens=int(args.max_fwd_tokens),
            )
            for k in agg:
                agg[k] += st[k] / float(accum)

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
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
                f"kd_frac={agg['kd_frac']:.2f} ({rate:.3f} step/s, elapsed={elapsed:.0f}s, eta={eta:.0f}s)",
                flush=True,
            )

        if int(args.save_every) > 0 and step % int(args.save_every) == 0 and step < int(args.steps) and not wall_hit:
            cdir = out_dir / f"ckpt_step_{step}"
            save_qwen4_clef_checkpoint(model, cdir, extra_meta={"step": step, "psr": round(agg["psr"], 5)})
            ckpt_hashes[cdir.name] = _record_ckpt_hashes(cdir)
            _sync_dir_to_bucket(cdir, args.bucket_uri)

        if wall_hit:
            stopped_early = True
            break

    final_dir = out_dir / "final"
    save_qwen4_clef_checkpoint(model, final_dir, extra_meta={"step": completed_steps, "stopped_early": stopped_early})
    ckpt_hashes["final"] = _record_ckpt_hashes(final_dir)

    manifest = {
        "schema_version": "qwen4_clef_train_manifest_v1",
        "model_id": args.model_id,
        "steps_target": int(args.steps),
        "steps_completed": int(completed_steps),
        "stopped_early": bool(stopped_early),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "param_counts": p_counts,
        "firewall": {"blocked_counts": fw_counts, "filtered_overlap_count": int(fw_dropped)},
        "source_counts": source_counts,
        "checkpoint_sha256": ckpt_hashes,
    }
    manifest_txt = json.dumps(manifest, indent=2) + "\n"
    (out_dir / "train_manifest.json").write_text(manifest_txt, encoding="utf-8")
    (final_dir / "train_manifest.json").write_text(manifest_txt, encoding="utf-8")
    _sync_dir_to_bucket(final_dir, args.bucket_uri)
    print(json.dumps({"steps_completed": completed_steps, "elapsed_sec": manifest["elapsed_sec"], "head_bytes": (final_dir / "herb_qwen4_clef_head.safetensors").stat().st_size}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
