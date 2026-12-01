#!/usr/bin/env python3
"""From-Scratch `HerbFoundation` Trainer, Paired Muon-vs-AdamW & IsoFLOP Probe (`Pod 3`).

Executes paired identical-seed from-scratch pretraining & transfer experiments over
``HerbFoundationForMaskedLM`` and ``HerbFoundationForDecisions`` sharing a single
``HerbFoundationModel`` backbone (``dec_model.backbone = mlm_model.backbone``):

  1. ``adamw`` (``joint_mlm_decision``): Pure AdamW baseline from random init.
  2. ``muon_adamw_hybrid`` (``joint_mlm_decision``): Muon (2D hidden matrices) +
     AdamW (embeddings, norms, heads) with WSD schedule from the identical random init.
  3. ``muon_adamw_hybrid`` (``mlm_only`` -> downstream ``PortableHybridSetAttentionHead``
     fine-tune transfer probe): Tests whether MLM+span-corruption pretraining alone
     transfers into System One ``[STATE]/[Q]/[O]`` decisions vs joint pretraining.

Also logs periodic ``(step, tokens_seen, cum_flops, val_mlm_loss, val_sys1_loss,
val_sys1_acc, tok_per_s, peak_vram_mib)``, computes tokens-to-target speedup ratios
(``MuonAdamWHybrid`` vs ``AdamW``), fits Chinchilla / Inference-Amortized IsoFLOP curves
via ``fit_isoflop_scaling_law``, checks post-quant FP8 E4M3FN SNR (``>= 28 dB``),
and exports + roundtrip-verifies a Rust-ready bundle via ``export_herb_bundle``.

All Spark paths force ``attn_implementation="sdpa"`` and ``use_flash_attn=False``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import random
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from testforge.core.types import KIND_TO_TYPE_ID, TYPE_CHOICE, TYPE_NOUL, TYPE_SCORE  # noqa: E402
from testforge.eval.pretrain_proxy_suite import fit_isoflop_scaling_law  # noqa: E402
from testforge.modeling.herb_foundation import (  # noqa: E402
    HERB_SPECIAL_TOKENS,
    HerbFoundationConfig,
    HerbFoundationForDecisions,
    HerbFoundationForMaskedLM,
    assemble_system_one_ids,
    export_herb_bundle,
    load_herb_bundle,
)
from testforge.training.herb_optim import (  # noqa: E402
    MuonAdamWHybrid,
    WSDScheduleConfig,
    apply_wsd_lr_schedule,
    build_herb_pretrain_param_groups,
    measure_fp8_quant_snr,
    summarize_param_groups,
)
from testforge.training.losses import audit_zero_wd_names  # noqa: E402


# ---------------------------------------------------------------------------
# Spark Runtime & Memory Utilities
# ---------------------------------------------------------------------------


def configure_spark_runtime() -> dict[str, Any]:
    """Configures eager/SDPA-safe runtime settings for DGX Spark GB10 & CPU."""
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        import torch._dynamo as dynamo  # type: ignore[import-not-found]

        dynamo.config.suppress_errors = True
        dynamo.config.disable = True
    except Exception:
        pass
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    return {
        "host": platform.node(),
        "arch": platform.machine(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "bf16_supported": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
    }


def read_meminfo_available_mib() -> float | None:
    """Returns host MemAvailable in MiB from /proc/meminfo when available."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                return round(float(parts[1]) / 1024.0, 2)
    return None


def resolve_device(device_arg: str) -> torch.device:
    req = device_arg.strip().lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested (--device cuda) but torch.cuda.is_available() is False")
    return torch.device(req)


# ---------------------------------------------------------------------------
# Shared Backbone Container & Identical-Seed Construction
# ---------------------------------------------------------------------------


class JointHerbPretrainModel(nn.Module):
    """Joint MLM + System-One container sharing a single ``HerbFoundationModel`` backbone.

    Attribute names (``backbone``, ``mlm_head``, ``lm_head``, ``head``) match
    ``testforge.training.herb_optim._HEAD_PREFIXES`` so ``build_herb_pretrain_param_groups``
    isolates matrix parameters (Muon) from embeddings/norms/heads (AdamW) with zero
    weight-decay violations and zero duplicated backbone parameters.
    """

    def __init__(
        self,
        mlm_model: HerbFoundationForMaskedLM,
        dec_model: HerbFoundationForDecisions,
    ) -> None:
        super().__init__()
        if dec_model.backbone is not mlm_model.backbone:
            dec_model.backbone = mlm_model.backbone
        self.backbone = mlm_model.backbone
        self.mlm_head = mlm_model.head
        self.lm_head = mlm_model.cls
        self.head = dec_model.head
        self._mlm_wrapper = [mlm_model]
        self._dec_wrapper = [dec_model]

    @property
    def mlm_model(self) -> HerbFoundationForMaskedLM:
        return self._mlm_wrapper[0]

    @property
    def dec_model(self) -> HerbFoundationForDecisions:
        return self._dec_wrapper[0]


def build_foundation_config(
    tier_name: str,
    *,
    dry_run: bool = False,
    vocab_size: int | None = None,
    max_seq_len: int | None = None,
) -> HerbFoundationConfig:
    """Builds a Spark-safe ``HerbFoundationConfig`` (SDPA enforced, optional dry-run shrink)."""
    overrides: dict[str, Any] = {"attn_implementation": "sdpa"}
    if dry_run:
        overrides.update(
            {
                "vocab_size": int(vocab_size or 512),
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 3,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "head_width": 128,
                "sab_heads": 2,
                "sab_ffn": 128,
                "scalar_mix_stride": 1,
                "max_position_embeddings": int(max_seq_len or 512),
                "attention_windows": [128, 128, None],
                "rope_theta": [10000.0, 10000.0, 2560000.0],
            }
        )
    else:
        if vocab_size is not None:
            overrides["vocab_size"] = int(vocab_size)
        if max_seq_len is not None:
            overrides["max_position_embeddings"] = max(int(max_seq_len), 512)
    return HerbFoundationConfig.from_tier(tier_name, **overrides)


def create_seeded_joint_models(
    cfg: HerbFoundationConfig,
    *,
    seed: int,
    device: torch.device,
    gradient_checkpointing: bool = False,
) -> tuple[JointHerbPretrainModel, str]:
    """Initializes ``HerbFoundationForMaskedLM`` + ``HerbFoundationForDecisions`` sharing one backbone.

    Uses ``seed`` strictly so paired arms start from bit-for-bit identical initial weights.
    """
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    random.seed(int(seed))

    mlm_model = HerbFoundationForMaskedLM(cfg)
    dec_model = HerbFoundationForDecisions(cfg)
    dec_model.backbone = mlm_model.backbone
    if gradient_checkpointing:
        mlm_model.backbone.enable_gradient_checkpointing(True)

    joint = JointHerbPretrainModel(mlm_model, dec_model).to(device)
    # Keep decision head strictly FP32 per Rust serving & stability contract.
    joint.head.float()

    # Verify strict parameter deduplication and shared identity.
    assert joint.mlm_model.backbone is joint.dec_model.backbone
    unique_ptrs = {p.data_ptr() for _, p in joint.named_parameters()}
    all_params = list(joint.parameters())
    assert len(unique_ptrs) == len(all_params), "JointHerbPretrainModel contains aliased parameter duplicates"

    hasher = hashlib.sha256()
    with torch.no_grad():
        for name in sorted(dict(joint.backbone.named_parameters()).keys()):
            t = joint.backbone.get_parameter(name).detach().cpu().float().contiguous()
            hasher.update(name.encode("utf-8"))
            hasher.update(t.numpy().tobytes())
    return joint, hasher.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Corpus & Synthetic Data Support (MLM + System One `[STATE]/[Q]/[O]`)
# ---------------------------------------------------------------------------


def _read_records_any(path: Path, *, max_rows: int | None = None) -> list[dict[str, Any]]:
    """Loads rows from `.parquet`, `.jsonl`, `.jsonl.gz`, `.json`, `.pt`, or `.npz`."""
    suffix = path.name.lower()
    rows: list[dict[str, Any]] = []
    if suffix.endswith(".parquet"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(str(path))
        for batch in pf.iter_batches(batch_size=1024):
            for rec in batch.to_pylist():
                rows.append(dict(rec))
                if max_rows is not None and len(rows) >= max_rows:
                    return rows
        return rows
    if suffix.endswith(".jsonl.gz") or suffix.endswith(".jsonl"):
        opener = gzip.open if suffix.endswith(".jsonl.gz") else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
                if max_rows is not None and len(rows) >= max_rows:
                    return rows
        return rows
    if suffix.endswith(".json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            rows = [dict(r) for r in payload[:max_rows]]
        elif isinstance(payload, dict) and isinstance(payload.get("rows"), list):
            rows = [dict(r) for r in payload["rows"][:max_rows]]
        return rows
    if suffix.endswith(".pt"):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(obj, list):
            return [dict(r) for r in obj[:max_rows]]
        if isinstance(obj, Mapping) and "input_ids" in obj:
            ids = obj["input_ids"]
            labels = obj.get("labels")
            attn = obj.get("attention_mask")
            n = int(ids.shape[0]) if max_rows is None else min(int(ids.shape[0]), max_rows)
            for i in range(n):
                rec: dict[str, Any] = {"input_ids": ids[i].tolist()}
                if labels is not None:
                    rec["labels"] = labels[i].tolist()
                if attn is not None:
                    rec["attention_mask"] = attn[i].tolist()
                rows.append(rec)
            return rows
    raise ValueError(f"Unsupported shard format: {path}")


def _hash_tokenize(text: str, vocab_size: int, max_len: int) -> list[int]:
    """Deterministic fallback tokenizer when HF tokenizer is offline/unnecessary."""
    lo = 32
    span = max(32, int(vocab_size) - lo)
    toks: list[int] = []
    for word in str(text).split():
        h = int.from_bytes(hashlib.blake2b(word.encode("utf-8"), digest_size=4).digest(), "little")
        toks.append(lo + (h % span))
        if len(toks) >= max_len:
            break
    return toks or [lo]


def _load_tokenizer(tokenizer_name_or_dir: str | None) -> Any | None:
    if not tokenizer_name_or_dir:
        return None
    try:
        from transformers import AutoTokenizer

        try:
            return AutoTokenizer.from_pretrained(tokenizer_name_or_dir, local_files_only=True)
        except Exception:
            return AutoTokenizer.from_pretrained(tokenizer_name_or_dir)
    except Exception:
        return None


def _apply_dynamic_mlm_mask(
    input_ids: Sequence[int],
    *,
    mask_token_id: int,
    vocab_size: int,
    rng: random.Random,
    mlm_prob: float = 0.15,
    pad_token_id: int = 0,
) -> tuple[list[int], list[int]]:
    """BERT/span-friendly 80/10/10 masking over unmasked sequence."""
    out_ids = [int(t) for t in input_ids]
    labels = [-100] * len(out_ids)
    special = {0, 1, 2, 15, 16, int(pad_token_id), int(mask_token_id)}
    candidates = [i for i, t in enumerate(out_ids) if t not in special]
    if not candidates:
        return out_ids, labels
    n_mask = max(1, int(round(len(candidates) * mlm_prob)))
    chosen = rng.sample(candidates, min(n_mask, len(candidates)))
    min_rand = min(32, max(17, vocab_size - 1))
    for idx in chosen:
        labels[idx] = out_ids[idx]
        p = rng.random()
        if p < 0.80:
            out_ids[idx] = int(mask_token_id)
        elif p < 0.90 and vocab_size > min_rand + 1:
            out_ids[idx] = rng.randint(min_rand, vocab_size - 1)
    return out_ids, labels


def _normalize_mlm_row(
    row: Mapping[str, Any],
    *,
    seq_len: int,
    vocab_size: int,
    tokenizer: Any | None,
    rng: random.Random,
) -> dict[str, list[int]]:
    pad_id = int(HERB_SPECIAL_TOKENS["pad_token_id"])
    mask_id = int(HERB_SPECIAL_TOKENS["mask_token_id"])

    raw_ids = row.get("input_ids") or row.get("tokens")
    if raw_ids is None and "text" in row:
        text = str(row["text"])
        if tokenizer is not None:
            raw_ids = tokenizer.encode(text, add_special_tokens=True, truncation=True, max_length=seq_len)
        else:
            raw_ids = _hash_tokenize(text, vocab_size, seq_len)
    if raw_ids is None:
        raise KeyError("MLM row missing 'input_ids', 'tokens', or 'text'")

    ids = [int(t) % vocab_size for t in list(raw_ids)[:seq_len]]
    if "labels" in row and row["labels"] is not None:
        labels = [int(x) for x in list(row["labels"])[:seq_len]]
    else:
        ids, labels = _apply_dynamic_mlm_mask(
            ids,
            mask_token_id=mask_id,
            vocab_size=vocab_size,
            rng=rng,
            pad_token_id=pad_id,
        )

    attn = (
        [int(a) for a in list(row["attention_mask"])[:seq_len]]
        if row.get("attention_mask") is not None
        else [0 if t == pad_id else 1 for t in ids]
    )
    if len(ids) < seq_len:
        pad_n = seq_len - len(ids)
        ids.extend([pad_id] * pad_n)
        labels.extend([-100] * pad_n)
        attn.extend([0] * pad_n)
    return {"input_ids": ids, "labels": labels, "attention_mask": attn}


def _resolve_herb_type(raw_type: Any) -> int:
    if isinstance(raw_type, int):
        return int(raw_type)
    low = str(raw_type or "choice").strip().lower()
    if low in KIND_TO_TYPE_ID:
        return int(KIND_TO_TYPE_ID[low])
    return TYPE_CHOICE


def _normalize_sys1_row(
    row: Mapping[str, Any],
    *,
    max_seq_len: int,
    vocab_size: int,
    tokenizer: Any | None,
) -> dict[str, Any]:
    """Normalizes pre-tokenized OR raw ``lean_start`` rows into packed decision records."""
    if "input_ids" in row and "q_span" in row and "o_spans" in row:
        ids = [int(t) % vocab_size for t in row["input_ids"]][:max_seq_len]
        q_span = (int(row["q_span"][0]), int(row["q_span"][1]))
        o_spans = [(int(s), int(e)) for s, e in row["o_spans"]]
        herb_type = _resolve_herb_type(
            row.get("herb_type", row.get("q_type", row.get("task_type", "choice")))
        )
    else:
        state_obj = row.get("state", row.get("context", ""))
        state_str = json.dumps(state_obj, ensure_ascii=False, sort_keys=True) if isinstance(state_obj, Mapping) else str(state_obj)
        q_str = str(row.get("question", ""))
        raw_opts = row.get("options")
        herb_type = _resolve_herb_type(row.get("herb_type", row.get("task_type", row.get("kind", "choice"))))
        if not raw_opts:
            opts = ["true", "false"] if herb_type == TYPE_NOUL else ["yes", "no"]
        else:
            opts = [str(o) for o in raw_opts]

        def _enc(txt: str) -> list[int]:
            if tokenizer is not None:
                toks = tokenizer.encode(txt, add_special_tokens=False)
                return [int(t) % vocab_size for t in toks] or [32]
            return _hash_tokenize(txt, vocab_size, max(32, max_seq_len // 2))

        assembled = assemble_system_one_ids(
            _enc(state_str),
            _enc(q_str),
            [_enc(o) for o in opts],
            max_seq_len=max_seq_len,
        )
        ids = assembled["input_ids"]
        q_span = assembled["q_span"]
        o_spans = assembled["o_spans"]

    k = len(o_spans)
    raw_probs = row.get("target_probs")
    if raw_probs is not None:
        probs = [float(x) for x in raw_probs][:k]
    else:
        lbl = row.get("label", row.get("gold_index", 0))
        if isinstance(lbl, bool):
            idx = 0 if lbl else 1
        elif isinstance(lbl, str) and lbl.strip().lower() in ("true", "false"):
            idx = 0 if lbl.strip().lower() == "true" else 1
        else:
            idx = max(0, min(k - 1, int(lbl)))
        probs = [1.0 if i == idx else 0.0 for i in range(k)]

    total_p = sum(max(0.0, p) for p in probs)
    if total_p <= 0.0:
        probs = [1.0 / max(1, k)] * k
    else:
        probs = [max(0.0, p) / total_p for p in probs]

    return {
        "input_ids": ids,
        "q_span": q_span,
        "o_spans": o_spans,
        "herb_type": herb_type,
        "target_probs": probs,
        "slice": str(
            row.get(
                "slice_tag",
                row.get("slice", row.get("category", row.get("source", "general"))),
            )
        ),
    }


def build_synthetic_pretrain_corpus(
    *,
    vocab_size: int = 512,
    seq_len: int = 128,
    n_mlm_train: int = 128,
    n_mlm_val: int = 32,
    n_sys1_train: int = 128,
    n_sys1_val: int = 48,
    seed: int = 20261201,
) -> dict[str, list[dict[str, Any]]]:
    """Builds a deterministic, learnable synthetic MLM + System-One corpus for smoke/CI."""
    rng = random.Random(int(seed))
    lo = 32
    hi = max(lo + 48, vocab_size - 1)
    span = hi - lo
    sep_id = int(HERB_SPECIAL_TOKENS["sep_token_id"])
    bos_id = int(HERB_SPECIAL_TOKENS["bos_token_id"])
    mask_id = int(HERB_SPECIAL_TOKENS["mask_token_id"])

    # Deterministic token motif patterns so MLM loss strictly learns structure.
    motifs = [
        [lo + ((m * 11 + j * 3) % span) for j in range(16)]
        for m in range(12)
    ]

    def _make_mlm_split(n: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx in range(n):
            motif = motifs[idx % len(motifs)]
            raw = [motif[(pos + idx % 3) % len(motif)] for pos in range(seq_len)]
            masked, labels = _apply_dynamic_mlm_mask(
                raw, mask_token_id=mask_id, vocab_size=vocab_size, rng=rng, mlm_prob=0.15
            )
            out.append({"input_ids": masked, "labels": labels, "attention_mask": [1] * seq_len})
        return out

    # Learnable System-One [STATE]/[Q]/[O] decision rules across choice, noul, score & slices.
    slice_names = ("choice", "noul_negation", "arcC", "entity_other", "score")
    signal_pairs = [
        (lo + 1, lo + 2),
        (lo + 3, lo + 4),
        (lo + 5, lo + 6),
        (lo + 7, lo + 8),
        (lo + 9, lo + 10),
    ]

    def _make_sys1_split(n: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx in range(n):
            sl_idx = idx % len(slice_names)
            sl_name = slice_names[sl_idx]
            pos_tok, neg_tok = signal_pairs[sl_idx]
            is_pos = (idx // len(slice_names)) % 2 == 0
            filler = [lo + 15 + ((idx + j * 7) % max(10, span - 20)) for j in range(14)]
            state = filler[:6] + ([pos_tok, pos_tok] if is_pos else [neg_tok, neg_tok]) + filler[6:]
            if sl_name == "noul_negation":
                htype = TYPE_NOUL
                q_toks = [neg_tok if not is_pos else pos_tok, lo + 11, lo + 12]
                opts = [[lo + 13, pos_tok], [lo + 14, neg_tok]]
                gold = 0 if is_pos else 1
            elif sl_name == "score":
                htype = TYPE_SCORE
                q_toks = [pos_tok if is_pos else neg_tok, lo + 11, lo + 13]
                opts = [[lo + 12, pos_tok], [lo + 13, lo + 14], [lo + 14, neg_tok]]
                gold = 0 if is_pos else 2
            else:
                htype = TYPE_CHOICE
                q_toks = [pos_tok if is_pos else neg_tok, lo + 11]
                opt_a = [lo + 13, pos_tok]
                opt_b = [lo + 14, neg_tok]
                if idx % 2 == 0:
                    opts = [opt_a, opt_b]
                    gold = 0 if is_pos else 1
                else:
                    opts = [opt_b, opt_a]
                    gold = 1 if is_pos else 0

            assembled = assemble_system_one_ids(
                state,
                q_toks,
                opts,
                bos_token_id=bos_id,
                sep_token_id=sep_id,
                max_seq_len=max(seq_len, 128),
            )
            probs = [1.0 if i == gold else 0.0 for i in range(len(opts))]
            out.append(
                {
                    "input_ids": assembled["input_ids"],
                    "q_span": assembled["q_span"],
                    "o_spans": assembled["o_spans"],
                    "herb_type": htype,
                    "target_probs": probs,
                    "slice": sl_name,
                }
            )
        return out

    return {
        "mlm_train": _make_mlm_split(n_mlm_train),
        "mlm_val": _make_mlm_split(n_mlm_val),
        "sys1_train": _make_sys1_split(n_sys1_train),
        "sys1_val": _make_sys1_split(n_sys1_val),
    }


def _discover_corpus_files(corpus_dir: Path) -> dict[str, Path]:
    """Resolves standard shard files or manifest entries inside ``--corpus-dir``."""
    found: dict[str, Path] = {}
    manifest_path = corpus_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files_map = manifest.get("files") if isinstance(manifest.get("files"), Mapping) else {}
        for split_key, candidates in (
            ("mlm_train", ("mlm_train", "mlm_train_path", "pretrain_train", "mlm_shards")),
            ("mlm_val", ("mlm_val", "mlm_val_path", "pretrain_val")),
            ("sys1_train", ("sys1_train", "sys1_train_path", "decision_train", "sys1_shards")),
            ("sys1_val", ("sys1_val", "sys1_val_path", "decision_val")),
        ):
            for ck in candidates:
                val = files_map.get(ck) if ck in files_map else manifest.get(ck)
                raw_p: str | None = None
                if isinstance(val, str):
                    raw_p = val
                elif isinstance(val, Mapping) and isinstance(val.get("path"), str):
                    raw_p = str(val["path"])
                elif isinstance(val, list) and val:
                    first = val[0]
                    raw_p = first.get("path") if isinstance(first, Mapping) else str(first)
                if raw_p:
                    p = (corpus_dir / raw_p) if not Path(raw_p).is_absolute() else Path(raw_p)
                    if not p.exists():
                        p = corpus_dir / Path(raw_p).name
                    if p.exists():
                        found[split_key] = p
                        break

    exts = (".parquet", ".jsonl", ".jsonl.gz", ".json", ".pt")
    for split_key, stems in (
        ("mlm_train", ("mlm_train", "pretrain_train", "mlm_shard_000")),
        ("mlm_val", ("mlm_val", "pretrain_val")),
        ("sys1_train", ("sys1_train", "decision_train", "sys1_lean_train")),
        ("sys1_val", ("sys1_val", "decision_val", "sys1_lean_val")),
    ):
        if split_key in found:
            continue
        for stem in stems:
            for ext in exts:
                cand = corpus_dir / f"{stem}{ext}"
                if cand.is_file():
                    found[split_key] = cand
                    break
            if split_key in found:
                break
    return found


def load_pretrain_corpus(
    *,
    corpus_dir: Path | None,
    mlm_train_path: Path | None,
    mlm_val_path: Path | None,
    sys1_train_path: Path | None,
    sys1_val_path: Path | None,
    offline_synthetic: bool,
    vocab_size: int,
    seq_len: int,
    max_seq_len: int,
    tokenizer_dir: str | None,
    max_train_rows: int = 8192,
    max_val_rows: int = 512,
    seed: int = 20261201,
) -> dict[str, list[dict[str, Any]]]:
    """Loads MLM & System-One shards or builds deterministic offline synthetic corpus."""
    if offline_synthetic:
        return build_synthetic_pretrain_corpus(
            vocab_size=vocab_size,
            seq_len=seq_len,
            seed=seed,
        )

    discovered = _discover_corpus_files(corpus_dir) if corpus_dir is not None else {}
    p_mlm_tr = mlm_train_path or discovered.get("mlm_train")
    p_mlm_va = mlm_val_path or discovered.get("mlm_val")
    p_s1_tr = sys1_train_path or discovered.get("sys1_train")
    p_s1_va = sys1_val_path or discovered.get("sys1_val")

    if p_mlm_tr is None or p_s1_tr is None:
        raise FileNotFoundError(
            "Real corpus files not found. Provide --corpus-dir (with mlm_train/sys1_train) "
            "or explicit --mlm-train / --sys1-train paths, or pass --offline-synthetic."
        )

    tok = _load_tokenizer(tokenizer_dir)
    rng = random.Random(int(seed))

    raw_mlm_tr = _read_records_any(p_mlm_tr, max_rows=max_train_rows)
    raw_mlm_va = (
        _read_records_any(p_mlm_va, max_rows=max_val_rows)
        if p_mlm_va is not None
        else raw_mlm_tr[-min(max_val_rows, max(16, len(raw_mlm_tr) // 8)) :]
    )
    if p_mlm_va is None:
        raw_mlm_tr = raw_mlm_tr[: max(1, len(raw_mlm_tr) - len(raw_mlm_va))]

    raw_s1_tr = _read_records_any(p_s1_tr, max_rows=max_train_rows)
    raw_s1_va = (
        _read_records_any(p_s1_va, max_rows=max_val_rows)
        if p_s1_va is not None
        else raw_s1_tr[-min(max_val_rows, max(16, len(raw_s1_tr) // 8)) :]
    )
    if p_s1_va is None:
        raw_s1_tr = raw_s1_tr[: max(1, len(raw_s1_tr) - len(raw_s1_va))]

    return {
        "mlm_train": [
            _normalize_mlm_row(r, seq_len=seq_len, vocab_size=vocab_size, tokenizer=tok, rng=rng)
            for r in raw_mlm_tr
        ],
        "mlm_val": [
            _normalize_mlm_row(r, seq_len=seq_len, vocab_size=vocab_size, tokenizer=tok, rng=rng)
            for r in raw_mlm_va
        ],
        "sys1_train": [
            _normalize_sys1_row(r, max_seq_len=max_seq_len, vocab_size=vocab_size, tokenizer=tok)
            for r in raw_s1_tr
        ],
        "sys1_val": [
            _normalize_sys1_row(r, max_seq_len=max_seq_len, vocab_size=vocab_size, tokenizer=tok)
            for r in raw_s1_va
        ],
    }


# ---------------------------------------------------------------------------
# Batching, Losses, Evaluation & Speedup Metrics
# ---------------------------------------------------------------------------


def _sample_cycle_batch(
    rows: Sequence[Mapping[str, Any]],
    step: int,
    batch_size: int,
) -> list[Mapping[str, Any]]:
    n = len(rows)
    start = (step * batch_size) % n
    return [rows[(start + i) % n] for i in range(batch_size)]


def _mlm_batch_tensors(
    batch: Sequence[Mapping[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    ids = torch.tensor([list(r["input_ids"]) for r in batch], dtype=torch.long, device=device)
    labels = torch.tensor([list(r["labels"]) for r in batch], dtype=torch.long, device=device)
    attn = torch.tensor([list(r["attention_mask"]) for r in batch], dtype=torch.bool, device=device)
    active_tokens = int(attn.sum().item())
    return ids, labels, attn, active_tokens


def compute_sys1_batch_loss(
    dec_model: HerbFoundationForDecisions,
    batch: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    use_flash_attn: bool = False,
) -> tuple[torch.Tensor, int, int, dict[str, list[bool]], int]:
    """Runs packed System One forward (``use_flash_attn=False``) and computes soft-CE + accuracy."""
    flat_ids: list[int] = []
    cu = [0]
    q_spans: list[tuple[int, int]] = []
    o_spans_list: list[list[tuple[int, int]]] = []
    q_types: list[int] = []
    max_seq = 0
    for smp in batch:
        ids = smp["input_ids"]
        flat_ids.extend(int(t) for t in ids)
        cu.append(len(flat_ids))
        q_spans.append((int(smp["q_span"][0]), int(smp["q_span"][1])))
        o_spans_list.append([(int(s), int(e)) for s, e in smp["o_spans"]])
        q_types.append(int(smp["herb_type"]))
        max_seq = max(max_seq, len(ids))

    t_ids = torch.tensor(flat_ids, dtype=torch.long, device=device)
    t_cu = torch.tensor(cu, dtype=torch.int32, device=device)
    logits = dec_model.forward_packed_decisions(
        t_ids,
        t_cu,
        max_seq,
        q_spans,
        o_spans_list,
        q_types,
        use_flash_attn=use_flash_attn,
    )

    losses: list[torch.Tensor] = []
    correct = 0
    slice_hits: dict[str, list[bool]] = {}
    for b, smp in enumerate(batch):
        k = len(smp["o_spans"])
        row_logits = logits[b, :k].float()
        tgt = torch.tensor(smp["target_probs"], dtype=torch.float32, device=device)
        ce = -(tgt * F.log_softmax(row_logits, dim=-1)).sum()
        losses.append(ce)
        pred_idx = int(torch.argmax(row_logits).item())
        gold_idx = int(torch.argmax(tgt).item())
        hit = pred_idx == gold_idx
        correct += int(hit)
        sl = str(smp.get("slice", "general"))
        slice_hits.setdefault(sl, []).append(hit)

    return torch.stack(losses).mean(), correct, len(batch), slice_hits, len(flat_ids)


@torch.no_grad()
def evaluate_validation(
    joint: JointHerbPretrainModel,
    *,
    mlm_val: Sequence[Mapping[str, Any]],
    sys1_val: Sequence[Mapping[str, Any]],
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    use_flash_attn: bool = False,
) -> dict[str, Any]:
    """Evaluates held-out MLM loss and System One ``[STATE]/[Q]/[O]`` loss + accuracy."""
    joint.eval()
    amp_enabled = bool(use_bf16 and device.type == "cuda")

    mlm_losses: list[float] = []
    for i in range(0, len(mlm_val), batch_size):
        batch = mlm_val[i : i + batch_size]
        ids, labels, attn, _ = _mlm_batch_tensors(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = joint.mlm_model(ids, attention_mask=attn, labels=labels)
        mlm_losses.append(float(out["loss"].float().item()))

    sys1_losses: list[float] = []
    total_correct = 0
    total_count = 0
    slice_hits: dict[str, list[bool]] = {}
    for i in range(0, len(sys1_val), batch_size):
        batch = sys1_val[i : i + batch_size]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            loss_t, corr, cnt, sl_map, _ = compute_sys1_batch_loss(
                joint.dec_model, batch, device=device, use_flash_attn=use_flash_attn
            )
        sys1_losses.append(float(loss_t.item()))
        total_correct += corr
        total_count += cnt
        for k, vals in sl_map.items():
            slice_hits.setdefault(k, []).extend(vals)

    joint.train()
    val_mlm_loss = sum(mlm_losses) / max(1, len(mlm_losses))
    val_sys1_loss = sum(sys1_losses) / max(1, len(sys1_losses))
    val_sys1_acc = float(total_correct) / max(1, total_count)
    slice_acc = {
        k: round(sum(1 for h in vals if h) / max(1, len(vals)), 4)
        for k, vals in sorted(slice_hits.items())
    }
    return {
        "val_mlm_loss": round(val_mlm_loss, 6),
        "val_sys1_loss": round(val_sys1_loss, 6),
        "val_sys1_acc": round(val_sys1_acc, 6),
        "val_slice_acc": slice_acc,
    }


def compute_tokens_to_target_speedup(
    adamw_history: Sequence[Mapping[str, Any]],
    muon_history: Sequence[Mapping[str, Any]],
    *,
    metric_key: str = "val_mlm_loss",
    target_loss: float | None = None,
) -> dict[str, Any]:
    """Computes interpolated ``tokens_to_target`` speedup ratio (Muon vs AdamW)."""
    if not adamw_history or not muon_history:
        return {"metric_key": metric_key, "speedup_ratio": None, "reason": "missing_history"}

    adamw_losses = [float(p[metric_key]) for p in adamw_history if p.get(metric_key) is not None]
    muon_losses = [float(p[metric_key]) for p in muon_history if p.get(metric_key) is not None]
    if not adamw_losses or not muon_losses:
        return {"metric_key": metric_key, "speedup_ratio": None, "reason": "missing_metric"}

    # Default target is AdamW's best/final achieved loss so we measure how many fewer
    # tokens Muon needed to match AdamW's full budget quality.
    resolved_target = float(min(adamw_losses) if target_loss is None else target_loss)

    def _first_cross_tokens(hist: Sequence[Mapping[str, Any]]) -> tuple[float | None, float | None]:
        prev_tok: float | None = None
        prev_val: float | None = None
        for row in hist:
            val = float(row[metric_key])
            tok = float(row["tokens_seen"])
            step = float(row["step"])
            if val <= resolved_target:
                if prev_tok is not None and prev_val is not None and prev_val > val and prev_val > resolved_target:
                    frac = (prev_val - resolved_target) / (prev_val - val)
                    interp_tok = prev_tok + frac * (tok - prev_tok)
                    return interp_tok, step
                return tok, step
            prev_tok, prev_val = tok, val
        return None, None

    adamw_tok, adamw_step = _first_cross_tokens(adamw_history)
    muon_tok, muon_step = _first_cross_tokens(muon_history)
    ratio = None
    if adamw_tok is not None and muon_tok is not None and muon_tok > 0:
        ratio = round(adamw_tok / muon_tok, 4)
    return {
        "metric_key": metric_key,
        "target_loss": round(resolved_target, 6),
        "adamw_tokens_to_target": round(adamw_tok, 1) if adamw_tok is not None else None,
        "muon_tokens_to_target": round(muon_tok, 1) if muon_tok is not None else None,
        "adamw_step_to_target": adamw_step,
        "muon_step_to_target": muon_step,
        "speedup_ratio": ratio,
    }


# ---------------------------------------------------------------------------
# Arm Execution: Pretraining + Optional Downstream Transfer Probe
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmConfig:
    name: str
    optimizer_mode: str  # "adamw" | "muon_adamw_hybrid"
    objective: str       # "joint_mlm_decision" | "mlm_only"
    transfer_steps: int = 0


def _current_lrs(optimizer: MuonAdamWHybrid) -> tuple[float, float]:
    adamw_lr = 0.0
    muon_lr = 0.0
    for grp in optimizer.param_groups:
        if grp.get("optimizer_kind") == "muon":
            muon_lr = float(grp.get("lr", 0.0))
        else:
            adamw_lr = float(grp.get("lr", 0.0))
    return adamw_lr, muon_lr


def run_from_scratch_arm(
    arm: ArmConfig,
    *,
    tier_name: str,
    cfg: HerbFoundationConfig,
    corpus: Mapping[str, Sequence[Mapping[str, Any]]],
    steps: int,
    batch_size: int,
    eval_every: int,
    seed: int,
    device: torch.device,
    use_bf16: bool,
    gradient_checkpointing: bool,
    muon_lr: float,
    adamw_lr: float,
    head_lr: float,
    muon_weight_decay: float,
    adamw_weight_decay: float,
    sys1_loss_weight: float,
    wsd_schedule: WSDScheduleConfig,
    max_grad_norm: float = 1.0,
    bundle_dir: Path | None = None,
    tokenizer_dir: str | None = None,
) -> dict[str, Any]:
    """Runs one seeded from-scratch training arm (plus optional head transfer probe)."""
    joint, init_sha = create_seeded_joint_models(
        cfg, seed=seed, device=device, gradient_checkpointing=gradient_checkpointing
    )
    backbone_params = sum(p.numel() for p in joint.backbone.parameters())
    non_embed_params = backbone_params - int(joint.backbone.embed_tokens.weight.numel())
    amp_enabled = bool(use_bf16 and device.type == "cuda")

    param_groups = build_herb_pretrain_param_groups(
        joint,
        optimizer_mode=arm.optimizer_mode,
        muon_lr=muon_lr,
        adamw_lr=adamw_lr,
        head_lr=head_lr,
        muon_weight_decay=muon_weight_decay,
        adamw_weight_decay=adamw_weight_decay,
    )
    zero_wd_violations = audit_zero_wd_names(param_groups)
    if zero_wd_violations:
        raise RuntimeError(f"Zero-WD audit failed for {arm.name}: {zero_wd_violations}")

    optimizer = MuonAdamWHybrid(
        param_groups,
        adamw_betas=(0.9, 0.95),
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    history: list[dict[str, Any]] = []
    val0 = evaluate_validation(
        joint,
        mlm_val=corpus["mlm_val"],
        sys1_val=corpus["sys1_val"],
        batch_size=max(1, batch_size),
        device=device,
        use_bf16=use_bf16,
        use_flash_attn=False,
    )
    history.append(
        {
            "step": 0,
            "tokens_seen": 0,
            "cum_flops": 0.0,
            "train_loss": None,
            "train_mlm_loss": None,
            "train_sys1_loss": None,
            "val_mlm_loss": val0["val_mlm_loss"],
            "val_sys1_loss": val0["val_sys1_loss"],
            "val_sys1_acc": val0["val_sys1_acc"],
            "val_slice_acc": val0["val_slice_acc"],
            "tok_per_s": 0.0,
            "peak_vram_mib": round(
                float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2
            )
            if device.type == "cuda"
            else 0.0,
            "lr_adamw": 0.0,
            "lr_muon": 0.0,
            "grad_norm": 0.0,
            "nan_inf_count": 0,
        }
    )

    tokens_seen = 0
    nan_inf_count = 0
    t_start = time.monotonic()

    for step_idx in range(1, int(steps) + 1):
        apply_wsd_lr_schedule(optimizer, step_idx - 1, int(steps), wsd_schedule)
        optimizer.zero_grad(set_to_none=True)

        mlm_batch = _sample_cycle_batch(corpus["mlm_train"], step_idx - 1, batch_size)
        ids, labels, attn, mlm_toks = _mlm_batch_tensors(mlm_batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            mlm_out = joint.mlm_model(ids, attention_mask=attn, labels=labels)
            mlm_loss = mlm_out["loss"]

        step_tokens = mlm_toks
        sys1_loss_val: float | None = None
        total_loss = mlm_loss
        if arm.objective == "joint_mlm_decision":
            s1_batch = _sample_cycle_batch(corpus["sys1_train"], step_idx - 1, batch_size)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                s1_loss, _, _, _, s1_toks = compute_sys1_batch_loss(
                    joint.dec_model, s1_batch, device=device, use_flash_attn=False
                )
            step_tokens += s1_toks
            sys1_loss_val = float(s1_loss.detach().item())
            total_loss = mlm_loss + float(sys1_loss_weight) * s1_loss

        if not torch.isfinite(total_loss):
            nan_inf_count += 1
            raise RuntimeError(f"Non-finite loss encountered at step {step_idx} in arm {arm.name}")

        total_loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(joint.parameters(), float(max_grad_norm)).item())
        if not math.isfinite(gnorm):
            nan_inf_count += 1
        optimizer.step()
        tokens_seen += step_tokens

        if step_idx % max(1, int(eval_every)) == 0 or step_idx == int(steps):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = max(1e-6, time.monotonic() - t_start)
            val_metrics = evaluate_validation(
                joint,
                mlm_val=corpus["mlm_val"],
                sys1_val=corpus["sys1_val"],
                batch_size=max(1, batch_size),
                device=device,
                use_bf16=use_bf16,
                use_flash_attn=False,
            )
            lr_a, lr_m = _current_lrs(optimizer)
            peak_mib = (
                round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)
                if device.type == "cuda"
                else 0.0
            )
            history.append(
                {
                    "step": step_idx,
                    "tokens_seen": int(tokens_seen),
                    "cum_flops": float(6.0 * backbone_params * tokens_seen),
                    "train_loss": round(float(total_loss.detach().item()), 6),
                    "train_mlm_loss": round(float(mlm_loss.detach().item()), 6),
                    "train_sys1_loss": round(sys1_loss_val, 6) if sys1_loss_val is not None else None,
                    "val_mlm_loss": val_metrics["val_mlm_loss"],
                    "val_sys1_loss": val_metrics["val_sys1_loss"],
                    "val_sys1_acc": val_metrics["val_sys1_acc"],
                    "val_slice_acc": val_metrics["val_slice_acc"],
                    "tok_per_s": round(float(tokens_seen) / elapsed, 2),
                    "peak_vram_mib": peak_mib,
                    "lr_adamw": round(lr_a, 8),
                    "lr_muon": round(lr_m, 8),
                    "grad_norm": round(gnorm, 4),
                    "nan_inf_count": int(nan_inf_count),
                }
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    pretrain_elapsed = max(1e-6, time.monotonic() - t_start)

    # Optional downstream System One transfer probe when pretraining was mlm_only.
    transfer_report: dict[str, Any] | None = None
    if arm.transfer_steps > 0:
        t_xfer0 = time.monotonic()
        xfer_groups = build_herb_pretrain_param_groups(
            joint.dec_model,
            optimizer_mode=arm.optimizer_mode,
            muon_lr=muon_lr * 0.5,
            adamw_lr=adamw_lr,
            head_lr=max(head_lr, adamw_lr * 2.0),
            muon_weight_decay=muon_weight_decay,
            adamw_weight_decay=adamw_weight_decay,
        )
        if audit_zero_wd_names(xfer_groups):
            raise RuntimeError("Zero-WD audit failed on downstream transfer groups")
        xfer_opt = MuonAdamWHybrid(
            xfer_groups,
            adamw_betas=(0.9, 0.95),
        )
        xfer_wsd = WSDScheduleConfig(
            schedule_type=wsd_schedule.schedule_type,
            warmup_frac=0.1,
            stable_frac=0.6,
            min_lr_ratio=0.1,
        )
        xfer_curve: list[dict[str, Any]] = [
            {
                "transfer_step": 0,
                "val_sys1_loss": history[-1]["val_sys1_loss"],
                "val_sys1_acc": history[-1]["val_sys1_acc"],
            }
        ]
        xfer_tokens = 0
        for t_step in range(1, int(arm.transfer_steps) + 1):
            apply_wsd_lr_schedule(xfer_opt, t_step - 1, int(arm.transfer_steps), xfer_wsd)
            xfer_opt.zero_grad(set_to_none=True)
            s1_batch = _sample_cycle_batch(corpus["sys1_train"], t_step - 1, batch_size)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                s1_loss, _, _, _, s1_toks = compute_sys1_batch_loss(
                    joint.dec_model, s1_batch, device=device, use_flash_attn=False
                )
            if not torch.isfinite(s1_loss):
                raise RuntimeError(f"Non-finite transfer loss at step {t_step}")
            s1_loss.backward()
            torch.nn.utils.clip_grad_norm_(joint.dec_model.parameters(), float(max_grad_norm))
            xfer_opt.step()
            xfer_tokens += s1_toks
            if t_step % max(1, min(eval_every, int(arm.transfer_steps))) == 0 or t_step == int(arm.transfer_steps):
                v_x = evaluate_validation(
                    joint,
                    mlm_val=corpus["mlm_val"],
                    sys1_val=corpus["sys1_val"],
                    batch_size=max(1, batch_size),
                    device=device,
                    use_bf16=use_bf16,
                    use_flash_attn=False,
                )
                xfer_curve.append(
                    {
                        "transfer_step": t_step,
                        "transfer_tokens": int(xfer_tokens),
                        "val_sys1_loss": v_x["val_sys1_loss"],
                        "val_sys1_acc": v_x["val_sys1_acc"],
                        "val_slice_acc": v_x["val_slice_acc"],
                    }
                )
        transfer_report = {
            "transfer_steps": int(arm.transfer_steps),
            "transfer_tokens": int(xfer_tokens),
            "elapsed_seconds": round(time.monotonic() - t_xfer0, 3),
            "initial_val_sys1_loss": xfer_curve[0]["val_sys1_loss"],
            "initial_val_sys1_acc": xfer_curve[0]["val_sys1_acc"],
            "final_val_sys1_loss": xfer_curve[-1]["val_sys1_loss"],
            "final_val_sys1_acc": xfer_curve[-1]["val_sys1_acc"],
            "final_slice_acc": xfer_curve[-1].get("val_slice_acc", {}),
            "curve": xfer_curve,
        }

    # Measure post-quant FP8 E4M3FN SNR on the encoder weights.
    fp8_snr = measure_fp8_quant_snr(joint.dec_model)
    fp8_snr["passes_28db_gate"] = bool(float(fp8_snr.get("min_snr_db", 0.0)) >= 28.0)

    bundle_receipt: dict[str, Any] | None = None
    if bundle_dir is not None:
        exp_dir = bundle_dir / arm.name
        exp_info = export_herb_bundle(
            joint.dec_model,
            exp_dir,
            backbone_dtype=torch.bfloat16,
            quantize=None,
            max_seq_len=cfg.max_position_embeddings,
            tokenizer_dir=tokenizer_dir,
        )
        reloaded = load_herb_bundle(exp_dir, device="cpu")
        reloaded.backbone.config.attn_implementation = "sdpa"
        reloaded.eval()
        probe_batch = list(corpus["sys1_val"][: min(2, len(corpus["sys1_val"]))])
        with torch.no_grad():
            flat_ids: list[int] = []
            cu = [0]
            q_spans: list[tuple[int, int]] = []
            o_spans_list: list[list[tuple[int, int]]] = []
            q_types: list[int] = []
            max_s = 0
            for smp in probe_batch:
                ids = smp["input_ids"]
                flat_ids.extend(ids)
                cu.append(len(flat_ids))
                q_spans.append(tuple(smp["q_span"]))
                o_spans_list.append([tuple(sp) for sp in smp["o_spans"]])
                q_types.append(int(smp["herb_type"]))
                max_s = max(max_s, len(ids))
            cpu_orig = joint.dec_model.to("cpu").eval()
            t_i = torch.tensor(flat_ids, dtype=torch.long)
            t_c = torch.tensor(cu, dtype=torch.int32)
            l_orig = cpu_orig.forward_packed_decisions(
                t_i, t_c, max_s, q_spans, o_spans_list, q_types, use_flash_attn=False
            )
            l_reload = reloaded.forward_packed_decisions(
                t_i, t_c, max_s, q_spans, o_spans_list, q_types, use_flash_attn=False
            )
            max_diff = float((l_orig.float() - l_reload.float()).abs().max().item())
        bundle_receipt = {
            **exp_info,
            "roundtrip_max_abs_diff": round(max_diff, 6),
        }

    final_entry = history[-1]
    return {
        "arm": arm.name,
        "tier": tier_name,
        "optimizer_mode": arm.optimizer_mode,
        "objective": arm.objective,
        "seed": int(seed),
        "init_backbone_sha256": init_sha,
        "backbone_params": int(backbone_params),
        "non_embedding_params": int(non_embed_params),
        "head_params": int(sum(p.numel() for p in joint.head.parameters())),
        "rank_gate_shape": list(joint.head.rank_gate.shape),
        "zero_wd_violations": len(zero_wd_violations),
        "param_group_summary": summarize_param_groups(param_groups),
        "use_flash_attn": False,
        "attn_implementation": cfg.attn_implementation,
        "steps": int(steps),
        "tokens_seen": int(tokens_seen),
        "elapsed_seconds": round(pretrain_elapsed, 3),
        "avg_tok_per_s": round(float(tokens_seen) / pretrain_elapsed, 2),
        "peak_vram_mib": final_entry["peak_vram_mib"],
        "nan_inf_count": int(nan_inf_count),
        "initial_metrics": {
            "val_mlm_loss": history[0]["val_mlm_loss"],
            "val_sys1_loss": history[0]["val_sys1_loss"],
            "val_sys1_acc": history[0]["val_sys1_acc"],
        },
        "final_metrics": {
            "val_mlm_loss": final_entry["val_mlm_loss"],
            "val_sys1_loss": final_entry["val_sys1_loss"],
            "val_sys1_acc": final_entry["val_sys1_acc"],
            "val_slice_acc": final_entry["val_slice_acc"],
        },
        "fp8_quant_snr": fp8_snr,
        "transfer_probe": transfer_report,
        "bundle_export": bundle_receipt,
        "history": history,
    }


# ---------------------------------------------------------------------------
# Multi-Tier Campaign & IsoFLOP Scaling Orchestrator
# ---------------------------------------------------------------------------


def build_default_paired_arms(*, transfer_steps: int) -> list[ArmConfig]:
    return [
        ArmConfig(name="adamw_joint", optimizer_mode="adamw", objective="joint_mlm_decision"),
        ArmConfig(name="muon_joint", optimizer_mode="muon_adamw_hybrid", objective="joint_mlm_decision"),
        ArmConfig(
            name="muon_mlm_transfer",
            optimizer_mode="muon_adamw_hybrid",
            objective="mlm_only",
            transfer_steps=max(1, int(transfer_steps)),
        ),
    ]


def collect_isoflop_probe_points(
    primary_arms: Sequence[Mapping[str, Any]],
    extra_tier_runs: Sequence[Mapping[str, Any]],
) -> list[dict[str, float]]:
    """Extracts varied ``(params, tokens, loss)`` points for ``fit_isoflop_scaling_law``."""
    points: list[dict[str, float]] = []
    for arm in primary_arms:
        if arm.get("optimizer_mode") != "muon_adamw_hybrid":
            continue
        n_params = float(arm["backbone_params"])
        hist = arm.get("history", [])
        if len(hist) >= 2:
            mid = hist[len(hist) // 2]
            end = hist[-1]
            for row in (mid, end):
                if float(row.get("tokens_seen", 0)) > 0:
                    points.append(
                        {
                            "params": n_params,
                            "tokens": float(row["tokens_seen"]),
                            "loss": float(row["val_mlm_loss"]),
                        }
                    )
    for tier_run in extra_tier_runs:
        n_params = float(tier_run["backbone_params"])
        for row in tier_run.get("history", [])[1:]:
            if float(row.get("tokens_seen", 0)) > 0:
                points.append(
                    {
                        "params": n_params,
                        "tokens": float(row["tokens_seen"]),
                        "loss": float(row["val_mlm_loss"]),
                    }
                )
    return points


def run_campaign(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    rt = configure_spark_runtime()
    device = resolve_device(args.device)
    use_bf16 = bool(args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    primary_tier = args.primary_tier
    secondary_tier = args.secondary_tier
    primary_cfg = build_foundation_config(
        primary_tier,
        dry_run=args.dry_run,
        vocab_size=args.vocab_size,
        max_seq_len=args.max_seq_len,
    )
    corpus = load_pretrain_corpus(
        corpus_dir=args.corpus_dir,
        mlm_train_path=args.mlm_train,
        mlm_val_path=args.mlm_val,
        sys1_train_path=args.sys1_train,
        sys1_val_path=args.sys1_val,
        offline_synthetic=bool(args.offline_synthetic or args.dry_run),
        vocab_size=primary_cfg.vocab_size,
        seq_len=args.seq_len,
        max_seq_len=primary_cfg.max_position_embeddings,
        tokenizer_dir=args.tokenizer_dir,
        max_train_rows=args.max_train_rows,
        max_val_rows=args.max_val_rows,
        seed=args.seed,
    )

    wsd = WSDScheduleConfig(
        schedule_type=args.wsd_schedule,
        warmup_frac=args.warmup_frac,
        stable_frac=args.stable_frac,
        min_lr_ratio=args.min_lr_ratio,
    )

    arms = build_default_paired_arms(transfer_steps=args.transfer_steps)
    bundle_root: Path | None = None
    temp_bundle_ctx: tempfile.TemporaryDirectory[str] | None = None
    if args.bundle_dir is not None:
        bundle_root = Path(args.bundle_dir)
    elif args.dry_run:
        temp_bundle_ctx = tempfile.TemporaryDirectory(prefix="herb_from_scratch_bundle_")
        bundle_root = Path(temp_bundle_ctx.name)

    try:
        paired_results: list[dict[str, Any]] = []
        for arm in arms:
            res = run_from_scratch_arm(
                arm,
                tier_name=primary_tier,
                cfg=primary_cfg,
                corpus=corpus,
                steps=args.steps,
                batch_size=args.batch_size,
                eval_every=args.eval_every,
                seed=args.seed,
                device=device,
                use_bf16=use_bf16,
                gradient_checkpointing=args.gradient_checkpointing,
                muon_lr=args.muon_lr,
                adamw_lr=args.adamw_lr,
                head_lr=args.head_lr,
                muon_weight_decay=args.muon_weight_decay,
                adamw_weight_decay=args.adamw_weight_decay,
                sys1_loss_weight=args.sys1_loss_weight,
                wsd_schedule=wsd,
                max_grad_norm=args.max_grad_norm,
                bundle_dir=bundle_root if arm.name == "muon_joint" else None,
                tokenizer_dir=args.tokenizer_dir,
            )
            paired_results.append(res)

        # Verify identical initializations across paired arms.
        init_hashes = {r["init_backbone_sha256"] for r in paired_results}
        paired_identical_init = len(init_hashes) == 1

        # Compute tokens-to-target speedup ratios (MuonAdamWHybrid vs AdamW).
        adamw_res = next(r for r in paired_results if r["arm"] == "adamw_joint")
        muon_res = next(r for r in paired_results if r["arm"] == "muon_joint")
        mlm_speedup = compute_tokens_to_target_speedup(
            adamw_res["history"], muon_res["history"], metric_key="val_mlm_loss"
        )
        sys1_speedup = compute_tokens_to_target_speedup(
            adamw_res["history"], muon_res["history"], metric_key="val_sys1_loss"
        )

        # Run secondary tier throughput/loss & IsoFLOP scaling proof (e.g., herb_150m).
        extra_tier_runs: list[dict[str, Any]] = []
        if secondary_tier and int(args.secondary_steps) > 0:
            sec_cfg = build_foundation_config(
                secondary_tier,
                dry_run=args.dry_run,
                vocab_size=primary_cfg.vocab_size,
                max_seq_len=args.max_seq_len,
            )
            if args.dry_run:
                # Give secondary dry-run tier distinct depth/width so N varies cleanly for IsoFLOP.
                sec_cfg = HerbFoundationConfig.from_tier(
                    secondary_tier,
                    attn_implementation="sdpa",
                    vocab_size=primary_cfg.vocab_size,
                    hidden_size=192,
                    intermediate_size=384,
                    num_hidden_layers=4,
                    num_attention_heads=3,
                    num_key_value_heads=3,
                    head_dim=64,
                    head_width=192,
                    sab_heads=3,
                    sab_ffn=192,
                    scalar_mix_stride=2,
                    max_position_embeddings=primary_cfg.max_position_embeddings,
                    attention_windows=[128, 128, None, 128],
                    rope_theta=[10000.0, 10000.0, 2560000.0, 10000.0],
                )
            sec_res = run_from_scratch_arm(
                ArmConfig(name=f"{secondary_tier}_muon_joint", optimizer_mode="muon_adamw_hybrid", objective="joint_mlm_decision"),
                tier_name=secondary_tier,
                cfg=sec_cfg,
                corpus=corpus,
                steps=args.secondary_steps,
                batch_size=args.secondary_batch_size,
                eval_every=max(1, args.secondary_steps // 2),
                seed=args.seed,
                device=device,
                use_bf16=use_bf16,
                gradient_checkpointing=bool(args.secondary_gradient_checkpointing or args.gradient_checkpointing),
                muon_lr=args.muon_lr,
                adamw_lr=args.adamw_lr,
                head_lr=args.head_lr,
                muon_weight_decay=args.muon_weight_decay,
                adamw_weight_decay=args.adamw_weight_decay,
                sys1_loss_weight=args.sys1_loss_weight,
                wsd_schedule=wsd,
                max_grad_norm=args.max_grad_norm,
                bundle_dir=None,
                tokenizer_dir=args.tokenizer_dir,
            )
            extra_tier_runs.append(sec_res)

        isoflop_points = collect_isoflop_probe_points(paired_results, extra_tier_runs)
        isoflop_fit = fit_isoflop_scaling_law(isoflop_points) if len(isoflop_points) >= 3 else None

        report = {
            "schema_version": "from_scratch_pretrain_spark_v1",
            "mode": "dry_run" if args.dry_run else args.mode,
            "runtime": rt,
            "device": str(device),
            "bf16_active": use_bf16,
            "mem_available_mib_after": read_meminfo_available_mib(),
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "seed": int(seed) if False else int(args.seed),
            "paired_identical_init": paired_identical_init,
            "init_backbone_sha256": sorted(init_hashes),
            "primary_tier": primary_tier,
            "secondary_tier": secondary_tier,
            "paired_arms": paired_results,
            "secondary_tier_runs": extra_tier_runs,
            "tokens_to_target_speedup": {
                "mlm": mlm_speedup,
                "sys1": sys1_speedup,
            },
            "isoflop_probe_points": isoflop_points,
            "isoflop_scaling_fit": isoflop_fit,
            "gates": {
                "zero_wd_violations": sum(r["zero_wd_violations"] for r in paired_results + extra_tier_runs),
                "nan_inf_count": sum(r["nan_inf_count"] for r in paired_results + extra_tier_runs),
                "min_fp8_snr_db": min(
                    float(r["fp8_quant_snr"]["min_snr_db"]) for r in paired_results + extra_tier_runs
                ),
                "all_fp8_ge_28db": all(
                    bool(r["fp8_quant_snr"]["passes_28db_gate"]) for r in paired_results + extra_tier_runs
                ),
                "rank_gate_all_scalar": all(
                    r["rank_gate_shape"] == [] for r in paired_results + extra_tier_runs
                ),
            },
        }
    finally:
        if temp_bundle_ctx is not None:
            temp_bundle_ctx.cleanup()

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_name(f".{args.out.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, args.out)

    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("spark-campaign", "dry-run"), default="spark-campaign")
    p.add_argument("--dry-run", action="store_true", help="Run tiny end-to-end synthetic smoke test.")
    p.add_argument("--offline-synthetic", action="store_true", help="Use deterministic synthetic corpus.")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--primary-tier", default="herb_50m_proxy")
    p.add_argument("--secondary-tier", default="herb_150m")
    p.add_argument("--corpus-dir", type=Path, default=None)
    p.add_argument("--mlm-train", type=Path, default=None)
    p.add_argument("--mlm-val", type=Path, default=None)
    p.add_argument("--sys1-train", type=Path, default=None)
    p.add_argument("--sys1-val", type=Path, default=None)
    p.add_argument("--tokenizer-dir", default="ericlewis/herb-150m")
    p.add_argument("--bundle-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--vocab-size", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=15)
    p.add_argument("--transfer-steps", type=int, default=20)
    p.add_argument("--secondary-steps", type=int, default=20)
    p.add_argument("--secondary-batch-size", type=int, default=2)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--secondary-gradient-checkpointing", action="store_true")
    p.add_argument("--muon-lr", type=float, default=1.5e-3)
    p.add_argument("--adamw-lr", type=float, default=3.0e-4)
    p.add_argument("--head-lr", type=float, default=6.0e-4)
    p.add_argument("--muon-weight-decay", type=float, default=0.05)
    p.add_argument("--adamw-weight-decay", type=float, default=0.05)
    p.add_argument("--sys1-loss-weight", type=float, default=1.0)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--wsd-schedule", default="wsd_1sqrt", choices=("wsd_1sqrt", "wsd_cosine", "cosine"))
    p.add_argument("--warmup-frac", type=float, default=0.10)
    p.add_argument("--stable-frac", type=float, default=0.70)
    p.add_argument("--cooldown-frac", type=float, default=0.20)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--max-train-rows", type=int, default=8192)
    p.add_argument("--max-val-rows", type=int, default=512)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.mode == "dry-run":
        args.dry_run = True
    if args.dry_run:
        args.offline_synthetic = True
        if args.seq_len == 512:
            args.seq_len = 64
        if args.steps == 60:
            args.steps = 6
        if args.eval_every == 15:
            args.eval_every = 3
        if args.transfer_steps == 20:
            args.transfer_steps = 4
        if args.secondary_steps == 20:
            args.secondary_steps = 4
        if args.batch_size == 4:
            args.batch_size = 2
        if args.secondary_batch_size == 2:
            args.secondary_batch_size = 2
    report = run_campaign(args)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
