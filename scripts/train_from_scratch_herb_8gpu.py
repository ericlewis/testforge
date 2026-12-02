#!/usr/bin/env python3
"""Multi-GPU DDP (`torchrun --nproc_per_node=8`) Cluster M Phase-1 `HerbFoundation` Trainer.

Streams Zstd-sharded commercial-clean pretraining + `lean_start` `[STATE]/[Q]/[O]`
corpora produced by ``scripts/build_from_scratch_pretrain_corpus.py`` and executes
fail-closed pretraining over shared-backbone ``HerbFoundationForMaskedLM`` and
``HerbFoundationForDecisions`` (`dec_model.backbone = mlm_model.backbone`):

  - **Fail-Closed Firewall Gate BEFORE Step 1:** Verifies
    ``eval_firewall_receipt.json`` (``verdict == "GO"``, ``total_violations == 0``,
    ``six_gram_collisions == 0``, ``karpo_kd_rows == 0``).
  - **Optimizer & Schedule:** ``MuonAdamWHybrid`` + ``build_herb_pretrain_param_groups``
    (enforcing ``audit_zero_wd_names == []``) + ``WSDScheduleConfig`` (``wsd_1sqrt``).
  - **DDP Efficiency & Portability:** ``ddp.no_sync()`` gradient accumulation across
    micro-steps, ``--gradient-checkpointing`` for 32 GiB RTX 5090 headroom, and
    ``--use-flash-attn auto|true|false`` via ``has_flash_attn_varlen()``.
  - **Telemetry & Parity Export:** Logs global ``(step, tokens_seen, cum_flops,
    val_mlm_loss, val_sys1_loss, val_sys1_acc, tok_per_s, peak_vram_mib)``, verifies
    ``measure_fp8_quant_snr`` (``>= 28 dB``), and runs rank-0 ``export_herb_bundle``
    with strict scalar ``rank_gate.shape == ()``.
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
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from testforge.core.types import KIND_TO_TYPE_ID, TYPE_CHOICE, TYPE_NOUL, TYPE_SCORE  # noqa: E402
from testforge.modeling.herb_foundation import (  # noqa: E402
    HERB_FOUNDATION_TIERS,
    HERB_SPECIAL_TOKENS,
    HerbFoundationConfig,
    HerbFoundationForDecisions,
    HerbFoundationForMaskedLM,
    assemble_system_one_ids,
    export_herb_bundle,
    has_flash_attn_varlen,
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
# Fail-Closed Firewall Gate & Shard Discovery
# ---------------------------------------------------------------------------


def validate_corpus_firewall_receipt(
    corpus_dir: Path | None,
    *,
    firewall_receipt: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed validation of `eval_firewall_receipt.json` before step 1."""
    receipt_path = firewall_receipt
    if receipt_path is None:
        if corpus_dir is None:
            raise FileNotFoundError("Either --corpus-dir or --firewall-receipt must be provided")
        manifest_path = corpus_dir / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            files = manifest.get("files", {})
            fw_entry = files.get("eval_firewall_receipt") if isinstance(files, Mapping) else None
            if isinstance(fw_entry, Mapping) and isinstance(fw_entry.get("path"), str):
                cand = Path(fw_entry["path"])
                receipt_path = cand if cand.is_file() else (corpus_dir / cand.name)
        if receipt_path is None or not receipt_path.is_file():
            receipt_path = corpus_dir / "eval_firewall_receipt.json"

    if not receipt_path.is_file():
        raise FileNotFoundError(f"Fail-closed firewall gate missing receipt: {receipt_path}")

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    verdict = str(receipt.get("verdict", "")).upper()
    total_violations = int(receipt.get("total_violations", -1))
    six_gram = int(receipt.get("six_gram_collisions", -1))
    karpo_rows = int(receipt.get("karpo_kd_rows", -1))

    failures: list[str] = []
    if verdict != "GO":
        failures.append(f"verdict={verdict!r} != 'GO'")
    if total_violations != 0:
        failures.append(f"total_violations={total_violations} != 0")
    if six_gram != 0:
        failures.append(f"six_gram_collisions={six_gram} != 0")
    if karpo_rows != 0:
        failures.append(f"karpo_kd_rows={karpo_rows} != 0")

    if failures:
        raise RuntimeError(
            f"Fail-closed eval_firewall_receipt gate FAILED ({receipt_path}): {'; '.join(failures)}"
        )
    return {
        "receipt_path": str(receipt_path),
        "verdict": verdict,
        "total_violations": total_violations,
        "six_gram_collisions": six_gram,
        "karpo_kd_rows": karpo_rows,
    }


def _resolve_manifest_paths(
    corpus_dir: Path,
    manifest: Mapping[str, Any],
    keys: Sequence[str],
) -> list[Path]:
    files_map = manifest.get("files") if isinstance(manifest.get("files"), Mapping) else {}
    out: list[Path] = []
    seen: set[Path] = set()

    def _add_raw(raw_p: str) -> None:
        if not raw_p:
            return
        p = (corpus_dir / raw_p) if not Path(raw_p).is_absolute() else Path(raw_p)
        if not p.exists():
            p = corpus_dir / Path(raw_p).name
        if p.is_file() and p not in seen:
            seen.add(p)
            out.append(p)

    def _extract_path(obj: Any) -> str | None:
        if isinstance(obj, str):
            return obj
        if isinstance(obj, Mapping):
            for k in ("path", "filename", "rel_path"):
                v = obj.get(k)
                if isinstance(v, str) and v:
                    return v
        return None

    for ck in keys:
        val = files_map.get(ck) if ck in files_map else manifest.get(ck)
        single = _extract_path(val)
        if single is not None:
            _add_raw(single)
        elif isinstance(val, list):
            for item in val:
                raw_item = _extract_path(item)
                if raw_item is not None:
                    _add_raw(raw_item)
    return out


def discover_corpus_shards(corpus_dir: Path) -> dict[str, list[Path]]:
    """Discovers sharded Zstd Parquets / JSONLs for MLM and System One training/val."""
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory does not exist: {corpus_dir}")

    manifest_path = corpus_dir / "manifest.json"
    manifest: Mapping[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )

    shards: dict[str, list[Path]] = {
        "mlm_train": _resolve_manifest_paths(
            corpus_dir, manifest, ("mlm_train_shards", "mlm_train", "mlm_shards", "pretrain_train")
        ),
        "mlm_val": _resolve_manifest_paths(
            corpus_dir, manifest, ("mlm_val_shards", "mlm_val", "pretrain_val")
        ),
        "decision_train": _resolve_manifest_paths(
            corpus_dir,
            manifest,
            ("decision_train_shards", "decision_train", "decision_shards", "sys1_train", "sys1_train_shards"),
        ),
        "decision_val": _resolve_manifest_paths(
            corpus_dir,
            manifest,
            ("decision_val_shards", "decision_val", "sys1_val", "sys1_val_shards"),
        ),
    }

    glob_specs = (
        ("mlm_train", ("mlm_train*.parquet", "mlm_train*.jsonl*", "pretrain_train*.parquet")),
        ("mlm_val", ("mlm_val*.parquet", "mlm_val*.jsonl*", "pretrain_val*.parquet")),
        (
            "decision_train",
            ("decision_train*.parquet", "decision_train*.jsonl*", "sys1_train*.parquet"),
        ),
        (
            "decision_val",
            ("decision_val*.parquet", "decision_val*.jsonl*", "sys1_val*.parquet"),
        ),
    )
    for key, patterns in glob_specs:
        if shards[key]:
            continue
        matched: list[Path] = []
        for pat in patterns:
            matched.extend(sorted(corpus_dir.glob(pat)))
        # Preserve unique order
        uniq: list[Path] = []
        for p in matched:
            if p.is_file() and p not in uniq:
                uniq.append(p)
        shards[key] = uniq

    if not shards["mlm_train"]:
        raise FileNotFoundError(f"No MLM train shards found under {corpus_dir}")
    if not shards["mlm_val"]:
        raise FileNotFoundError(f"No MLM val shards found under {corpus_dir}")
    if not shards["decision_train"]:
        raise FileNotFoundError(f"No decision train shards found under {corpus_dir}")
    if not shards["decision_val"]:
        raise FileNotFoundError(f"No decision val shards found under {corpus_dir}")
    return shards


# ---------------------------------------------------------------------------
# Memory-Bounded Streaming Shard Iterators & Normalization
# ---------------------------------------------------------------------------


_MLM_PARQUET_COLUMNS: tuple[str, ...] = (
    "input_ids",
    "tokens",
    "text",
    "labels",
    "attention_mask",
)

_DECISION_PRETOK_COLUMNS: tuple[str, ...] = (
    "input_ids",
    "q_span",
    "o_spans",
    "q_type",
    "herb_type",
    "task_type",
    "kind",
    "gold_index",
    "label",
    "target_probs",
    "slice_tag",
    "slice",
    "source",
)


def _iter_shard_file(
    path: Path,
    *,
    batch_size: int = 256,
    columns: Sequence[str] | None = None,
) -> Iterator[dict[str, Any]]:
    low = path.name.lower()
    if low.endswith(".parquet"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(str(path))
        avail = set(pf.schema_arrow.names)
        selected_cols: list[str] | None = None
        if columns is not None:
            cand = [c for c in columns if c in avail]
            if cand:
                selected_cols = cand
        for batch in pf.iter_batches(batch_size=batch_size, columns=selected_cols):
            for rec in batch.to_pylist():
                yield dict(rec)
            del batch
        return
    if low.endswith(".jsonl.gz") or low.endswith(".jsonl"):
        opener = gzip.open if low.endswith(".jsonl.gz") else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return
    if low.endswith(".json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload if isinstance(payload, list) else payload.get("rows", [])
        for rec in rows:
            yield dict(rec)
        return
    raise ValueError(f"Unsupported shard file format: {path}")


def _hash_tokenize(text: str, vocab_size: int, max_len: int) -> list[int]:
    lo = 32
    span = max(32, int(vocab_size) - lo)
    toks: list[int] = []
    for word in str(text).split():
        h = int.from_bytes(hashlib.blake2b(word.encode("utf-8"), digest_size=4).digest(), "little")
        toks.append(lo + (h % span))
        if len(toks) >= max_len:
            break
    return toks or [lo]


def _apply_dynamic_mlm_mask(
    input_ids: Sequence[int],
    *,
    mask_token_id: int,
    vocab_size: int,
    rng: random.Random,
    mlm_prob: float = 0.15,
    pad_token_id: int = 0,
) -> tuple[list[int], list[int]]:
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
    rng: random.Random,
) -> dict[str, list[int]]:
    pad_id = int(HERB_SPECIAL_TOKENS["pad_token_id"])
    mask_id = int(HERB_SPECIAL_TOKENS["mask_token_id"])
    raw_ids = row.get("input_ids") or row.get("tokens")
    if raw_ids is None and "text" in row:
        raw_ids = _hash_tokenize(str(row["text"]), vocab_size, seq_len)
    if raw_ids is None:
        raise KeyError("MLM row missing 'input_ids', 'tokens', or 'text'")

    ids = [int(t) % vocab_size for t in list(raw_ids)[:seq_len]]
    if "labels" in row and row["labels"] is not None:
        labels = [int(x) for x in list(row["labels"])[:seq_len]]
    else:
        ids, labels = _apply_dynamic_mlm_mask(
            ids, mask_token_id=mask_id, vocab_size=vocab_size, rng=rng, pad_token_id=pad_id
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
    return int(KIND_TO_TYPE_ID.get(low, TYPE_CHOICE))


def _normalize_decision_row(
    row: Mapping[str, Any],
    *,
    max_seq_len: int,
    vocab_size: int,
) -> dict[str, Any]:
    if "input_ids" in row and "q_span" in row and "o_spans" in row:
        ids = [int(t) % vocab_size for t in row["input_ids"]][:max_seq_len]
        q_span = (int(row["q_span"][0]), int(row["q_span"][1]))
        o_spans = [(int(s), int(e)) for s, e in row["o_spans"]]
        herb_type = _resolve_herb_type(
            row.get("q_type", row.get("herb_type", row.get("task_type", "choice")))
        )
    else:
        state_obj = row.get("state", row.get("state_text", row.get("context", "")))
        state_str = (
            json.dumps(state_obj, ensure_ascii=False, sort_keys=True)
            if isinstance(state_obj, Mapping)
            else str(state_obj)
        )
        q_str = str(row.get("question", row.get("question_text", "")))
        herb_type = _resolve_herb_type(
            row.get("q_type", row.get("herb_type", row.get("task_type", row.get("kind", "choice"))))
        )
        raw_opts = row.get("options")
        opts = (
            [str(o) for o in raw_opts]
            if raw_opts
            else (["true", "false"] if herb_type == TYPE_NOUL else ["yes", "no"])
        )
        assembled = assemble_system_one_ids(
            _hash_tokenize(state_str, vocab_size, max(32, max_seq_len // 2)),
            _hash_tokenize(q_str, vocab_size, max(16, max_seq_len // 4)),
            [_hash_tokenize(o, vocab_size, 32) for o in opts],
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
        lbl = row.get("gold_index", row.get("label", 0))
        if isinstance(lbl, bool):
            idx = 0 if lbl else 1
        elif isinstance(lbl, str) and lbl.strip().lower() in ("true", "false"):
            idx = 0 if lbl.strip().lower() == "true" else 1
        else:
            idx = max(0, min(k - 1, int(lbl)))
        probs = [1.0 if i == idx else 0.0 for i in range(k)]

    tot = sum(max(0.0, p) for p in probs)
    probs = [1.0 / max(1, k)] * k if tot <= 0.0 else [max(0.0, p) / tot for p in probs]
    return {
        "input_ids": ids,
        "q_span": q_span,
        "o_spans": o_spans,
        "herb_type": herb_type,
        "target_probs": probs,
        "slice": str(row.get("slice_tag", row.get("slice", row.get("source", "general")))),
    }


def build_synthetic_pretrain_corpus(
    *,
    vocab_size: int = 512,
    seq_len: int = 64,
    n_mlm_train: int = 128,
    n_mlm_val: int = 32,
    n_dec_train: int = 128,
    n_dec_val: int = 32,
    seed: int = 20261201,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministic offline synthetic corpus for CPU/GPU `--dry-run` tests."""
    rng = random.Random(int(seed))
    lo = 32
    hi = max(lo + 48, vocab_size - 1)
    span = hi - lo
    bos_id = int(HERB_SPECIAL_TOKENS["bos_token_id"])
    sep_id = int(HERB_SPECIAL_TOKENS["sep_token_id"])
    mask_id = int(HERB_SPECIAL_TOKENS["mask_token_id"])

    motifs = [[lo + ((m * 9 + j * 3) % span) for j in range(16)] for m in range(10)]

    def _mlm(n: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx in range(n):
            motif = motifs[idx % len(motifs)]
            raw = [motif[(pos + idx % 3) % len(motif)] for pos in range(seq_len)]
            masked, labels = _apply_dynamic_mlm_mask(
                raw, mask_token_id=mask_id, vocab_size=vocab_size, rng=rng, mlm_prob=0.15
            )
            rows.append({"input_ids": masked, "labels": labels, "attention_mask": [1] * seq_len})
        return rows

    slices = ("choice", "noul_negation", "arc_c", "entity_other", "score")
    pairs = [(lo + 1, lo + 2), (lo + 3, lo + 4), (lo + 5, lo + 6), (lo + 7, lo + 8), (lo + 9, lo + 10)]

    def _dec(n: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx in range(n):
            s_idx = idx % len(slices)
            sl = slices[s_idx]
            pos_t, neg_t = pairs[s_idx]
            is_pos = (idx // len(slices)) % 2 == 0
            filler = [lo + 15 + ((idx + j * 7) % max(10, span - 20)) for j in range(12)]
            state = filler[:5] + ([pos_t, pos_t] if is_pos else [neg_t, neg_t]) + filler[5:]
            if sl == "noul_negation":
                htype = TYPE_NOUL
                q_t = [pos_t if is_pos else neg_t, lo + 11]
                opts = [[lo + 13, pos_t], [lo + 14, neg_t]]
                gold = 0 if is_pos else 1
            elif sl == "score":
                htype = TYPE_SCORE
                q_t = [pos_t if is_pos else neg_t, lo + 12]
                opts = [[lo + 13, pos_t], [lo + 14, lo + 15], [lo + 14, neg_t]]
                gold = 0 if is_pos else 2
            else:
                htype = TYPE_CHOICE
                q_t = [pos_t if is_pos else neg_t, lo + 11]
                opts = [[lo + 13, pos_t], [lo + 14, neg_t]] if idx % 2 == 0 else [[lo + 14, neg_t], [lo + 13, pos_t]]
                gold = (0 if is_pos else 1) if idx % 2 == 0 else (1 if is_pos else 0)
            asm = assemble_system_one_ids(
                state, q_t, opts, bos_token_id=bos_id, sep_token_id=sep_id, max_seq_len=max(seq_len, 128)
            )
            rows.append(
                {
                    "input_ids": asm["input_ids"],
                    "q_span": asm["q_span"],
                    "o_spans": asm["o_spans"],
                    "herb_type": htype,
                    "target_probs": [1.0 if i == gold else 0.0 for i in range(len(opts))],
                    "slice": sl,
                }
            )
        return rows

    return {
        "mlm_train": _mlm(n_mlm_train),
        "mlm_val": _mlm(n_mlm_val),
        "decision_train": _dec(n_dec_train),
        "decision_val": _dec(n_dec_val),
    }


class StreamingShardBatcher:
    """Memory-bounded rank-sharded cyclic batcher over Parquet/JSONL shards.

    When ``len(shard_paths) >= world_size`` (e.g., 60+ shards on 8 GPUs), each
    rank opens and streams only its disjoint slice ``paths[rank::world_size]``,
    cutting Parquet decode I/O and host RAM by ``world_size``x. Falls back to
    strided row sharding when fewer shards than ranks are present.
    """

    def __init__(
        self,
        shard_paths: Sequence[Path],
        *,
        normalize_fn: Any,
        rank: int,
        world_size: int,
        seed: int = 20261201,
        parquet_batch_size: int = 256,
        columns: Sequence[str] | None = None,
    ) -> None:
        self.shard_paths = list(shard_paths)
        self.normalize_fn = normalize_fn
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.seed = int(seed)
        self.parquet_batch_size = max(16, int(parquet_batch_size))
        self.columns = tuple(columns) if columns is not None else None
        self._epoch = 0
        self._iter: Iterator[dict[str, Any]] | None = None

    def _new_epoch_iter(self) -> Iterator[dict[str, Any]]:
        paths = list(self.shard_paths)
        rng = random.Random(self.seed + self._epoch * 1009)
        rng.shuffle(paths)
        self._epoch += 1
        if len(paths) >= self.world_size:
            for sp in paths[self.rank :: self.world_size]:
                for raw in _iter_shard_file(
                    sp, batch_size=self.parquet_batch_size, columns=self.columns
                ):
                    yield self.normalize_fn(raw)
            return
        row_idx = 0
        for sp in paths:
            for raw in _iter_shard_file(
                sp, batch_size=self.parquet_batch_size, columns=self.columns
            ):
                if (row_idx % self.world_size) == self.rank:
                    yield self.normalize_fn(raw)
                row_idx += 1

    def next_batch(self, batch_size: int) -> list[dict[str, Any]]:
        batch: list[dict[str, Any]] = []
        while len(batch) < batch_size:
            if self._iter is None:
                self._iter = self._new_epoch_iter()
            try:
                batch.append(next(self._iter))
            except StopIteration:
                self._iter = self._new_epoch_iter()
        return batch


def _decision_read_columns(shard_paths: Sequence[Path]) -> tuple[str, ...] | None:
    """Use compact column projection when Parquet shards carry pretokenized columns."""
    if not shard_paths or not shard_paths[0].name.lower().endswith(".parquet"):
        return None
    try:
        import pyarrow.parquet as pq

        avail = set(pq.ParquetFile(str(shard_paths[0])).schema_arrow.names)
        if {"input_ids", "q_span", "o_spans"}.issubset(avail):
            return _DECISION_PRETOK_COLUMNS
    except Exception:
        return None
    return None


def load_eval_rows(
    shard_paths: Sequence[Path],
    *,
    normalize_fn: Any,
    max_rows: int,
    columns: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sp in shard_paths:
        for raw in _iter_shard_file(sp, batch_size=256, columns=columns):
            rows.append(normalize_fn(raw))
            if len(rows) >= max_rows:
                return rows
    return rows


# ---------------------------------------------------------------------------
# Shared Backbone Model + DDP Helpers
# ---------------------------------------------------------------------------


class JointHerbPretrainModel(nn.Module):
    """Single-backbone joint container supporting unified `DDP.forward` & `no_sync()`."""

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

    def forward(
        self,
        *,
        mlm_input_ids: torch.Tensor,
        mlm_labels: torch.Tensor,
        mlm_attention_mask: torch.Tensor | None = None,
        sys1_batch: Sequence[Mapping[str, Any]] | None = None,
        sys1_loss_weight: float = 1.0,
        use_flash_attn: bool = False,
        amp_enabled: bool = False,
    ) -> dict[str, Any]:
        dev = mlm_input_ids.device
        mlm_loss = compute_masked_mlm_loss(
            self.backbone,
            self.mlm_head,
            self.lm_head,
            mlm_input_ids,
            attention_mask=mlm_attention_mask,
            labels=mlm_labels,
            amp_enabled=amp_enabled,
            use_flash_attn=use_flash_attn,
        )

        total_loss = mlm_loss
        sys1_loss_val: float | None = None
        sys1_tokens = 0
        if sys1_batch:
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                s1_loss, _, _, sys1_tokens = compute_sys1_batch_loss(
                    self.dec_model,
                    sys1_batch,
                    device=dev,
                    use_flash_attn=use_flash_attn,
                )
            sys1_loss_val = float(s1_loss.detach().item())
            total_loss = mlm_loss + float(sys1_loss_weight) * s1_loss

        return {
            "loss": total_loss,
            "mlm_loss": mlm_loss.detach(),
            "sys1_loss_val": sys1_loss_val,
            "sys1_tokens": int(sys1_tokens),
        }


def compute_masked_mlm_loss(
    backbone: nn.Module,
    mlm_head: nn.Module,
    lm_head: nn.Linear,
    input_ids: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    labels: torch.Tensor,
    amp_enabled: bool = False,
    use_flash_attn: bool = False,
) -> torch.Tensor:
    """Computes MLM cross-entropy strictly on masked tokens (``labels != -100``).

    Filtering ``hidden[labels != -100]`` before ``mlm_head`` + ``lm_head`` cuts
    vocab projection VRAM and FLOPs by ~6.7x while yielding mathematically
    identical loss and parameter gradients to full-sequence ``ignore_index=-100``.
    Uses ``backbone.forward_packed(..., use_flash_attn=True)`` when FlashAttention-2
    is enabled, and SDPA otherwise.
    """
    dev = input_ids.device
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
        if use_flash_attn:
            b_sz, seq_len = input_ids.shape
            if attention_mask is not None:
                valid = attention_mask.bool()
                lengths = valid.sum(dim=1, dtype=torch.int32)
                flat_ids = input_ids[valid]
                flat_labels = labels[valid]
            else:
                lengths = torch.full((b_sz,), seq_len, dtype=torch.int32, device=dev)
                flat_ids = input_ids.reshape(-1)
                flat_labels = labels.reshape(-1)
            cu_seqlens = torch.zeros((b_sz + 1,), dtype=torch.int32, device=dev)
            cu_seqlens[1:] = torch.cumsum(lengths, dim=0)
            max_seqlen = int(lengths.max().item()) if b_sz > 0 else 0
            bb_out = backbone.forward_packed(  # type: ignore[attr-defined]
                flat_ids,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                use_flash_attn=True,
            )
            flat_hidden = bb_out["last_hidden_state"]
        else:
            bb_out = backbone(input_ids, attention_mask=attention_mask)
            last_hidden = bb_out["last_hidden_state"]
            flat_hidden = last_hidden.reshape(-1, last_hidden.size(-1))
            flat_labels = labels.reshape(-1)

    active_mask = flat_labels != -100

    with torch.autocast(device_type=dev.type, enabled=False):
        if bool(active_mask.any().item()):
            sel_hidden = flat_hidden[active_mask].float()
            sel_labels = flat_labels[active_mask]
            proj = mlm_head(sel_hidden)
            logits = F.linear(proj, lm_head.weight.float())
            return F.cross_entropy(logits, sel_labels)
        # Degenerate zero-mask guard keeping graph parameters connected cleanly.
        zero_proj = mlm_head(flat_hidden[:1].float())
        return (zero_proj * 0.0).sum() + (lm_head.weight[:1].float() * 0.0).sum()


def compute_sys1_batch_loss(
    dec_model: HerbFoundationForDecisions,
    batch: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    use_flash_attn: bool = False,
) -> tuple[torch.Tensor, int, int, int]:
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
    for b, smp in enumerate(batch):
        k = len(smp["o_spans"])
        row_logits = logits[b, :k].float()
        tgt = torch.tensor(smp["target_probs"], dtype=torch.float32, device=device)
        losses.append(-(tgt * F.log_softmax(row_logits, dim=-1)).sum())
        if int(torch.argmax(row_logits).item()) == int(torch.argmax(tgt).item()):
            correct += 1
    return torch.stack(losses).mean(), correct, len(batch), len(flat_ids)


def resolve_use_flash_attn(flag: str) -> bool:
    norm = flag.strip().lower()
    if norm == "auto":
        return bool(has_flash_attn_varlen())
    if norm == "true":
        return True
    if norm == "false":
        return False
    raise ValueError(f"Unsupported --use-flash-attn value {flag!r}")


def build_foundation_config(
    tier_name: str,
    *,
    dry_run: bool = False,
    vocab_size: int | None = None,
    max_seq_len: int | None = None,
    use_flash_attn: bool = False,
) -> HerbFoundationConfig:
    overrides: dict[str, Any] = {
        "attn_implementation": "flash_attention_2" if use_flash_attn else "sdpa",
    }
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


def configure_runtime() -> None:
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


def init_distributed(device_arg: str = "auto") -> tuple[int, int, int, torch.device, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if (device_arg != "cpu" and torch.cuda.is_available()) else "gloo"
        dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        world_size = dist.get_world_size()

    if device_arg == "cpu" or not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    return rank, local_rank, world_size, device, bool(world_size > 1)


def _mlm_tensors(
    batch: Sequence[Mapping[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    ids = torch.tensor([list(r["input_ids"]) for r in batch], dtype=torch.long, device=device)
    labels = torch.tensor([list(r["labels"]) for r in batch], dtype=torch.long, device=device)
    attn = torch.tensor([list(r["attention_mask"]) for r in batch], dtype=torch.bool, device=device)
    return ids, labels, attn, int(attn.sum().item())


@torch.no_grad()
def evaluate_ddp_validation(
    joint: JointHerbPretrainModel,
    *,
    mlm_val: Sequence[Mapping[str, Any]],
    decision_val: Sequence[Mapping[str, Any]],
    batch_size: int,
    device: torch.device,
    amp_enabled: bool,
    use_flash_attn: bool,
    rank: int,
    world_size: int,
) -> dict[str, float]:
    joint.eval()
    mlm_sum = 0.0
    mlm_cnt = 0
    for idx in range(rank * batch_size, len(mlm_val), world_size * batch_size):
        batch = mlm_val[idx : idx + batch_size]
        ids, labels, attn, _ = _mlm_tensors(batch, device)
        loss_mlm = compute_masked_mlm_loss(
            joint.backbone,
            joint.mlm_head,
            joint.lm_head,
            ids,
            attention_mask=attn,
            labels=labels,
            amp_enabled=amp_enabled,
            use_flash_attn=use_flash_attn,
        )
        mlm_sum += float(loss_mlm.item()) * len(batch)
        mlm_cnt += len(batch)

    s1_sum = 0.0
    s1_correct = 0
    s1_cnt = 0
    for idx in range(rank * batch_size, len(decision_val), world_size * batch_size):
        batch = decision_val[idx : idx + batch_size]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            loss_t, corr, cnt, _ = compute_sys1_batch_loss(
                joint.dec_model, batch, device=device, use_flash_attn=use_flash_attn
            )
        s1_sum += float(loss_t.item()) * cnt
        s1_correct += corr
        s1_cnt += cnt

    if world_size > 1 and dist.is_initialized():
        stats = torch.tensor(
            [mlm_sum, float(mlm_cnt), s1_sum, float(s1_correct), float(s1_cnt)],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        mlm_sum, mlm_cnt_f, s1_sum, s1_corr_f, s1_cnt_f = stats.tolist()
        mlm_cnt = max(1, int(round(mlm_cnt_f)))
        s1_correct = int(round(s1_corr_f))
        s1_cnt = max(1, int(round(s1_cnt_f)))

    joint.train()
    return {
        "val_mlm_loss": round(mlm_sum / max(1, mlm_cnt), 6),
        "val_sys1_loss": round(s1_sum / max(1, s1_cnt), 6),
        "val_sys1_acc": round(float(s1_correct) / max(1, s1_cnt), 6),
    }


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Main Distributed Training Orchestration
# ---------------------------------------------------------------------------


def build_plan(args: argparse.Namespace, *, firewall_status: Mapping[str, Any] | None) -> dict[str, Any]:
    use_fa = resolve_use_flash_attn(args.use_flash_attn)
    cfg = build_foundation_config(
        args.tier,
        dry_run=args.dry_run,
        vocab_size=args.vocab_size,
        max_seq_len=args.max_seq_len,
        use_flash_attn=use_fa,
    )
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    tokens_per_step_est = world_size * int(args.grad_accum_steps) * int(args.micro_batch_size) * int(args.seq_len)
    return {
        "schema_version": "from_scratch_phase1_cluster_m_plan_v1",
        "stage_label": str(args.stage_label),
        "init_bundle": str(args.init_bundle) if args.init_bundle else None,
        "tier": args.tier,
        "objective": args.objective,
        "optimizer_mode": args.optimizer_mode,
        "world_size": world_size,
        "steps": int(args.steps),
        "micro_batch_size": int(args.micro_batch_size),
        "sys1_micro_batch_size": int(args.sys1_micro_batch_size or args.micro_batch_size),
        "grad_accum_steps": int(args.grad_accum_steps),
        "seq_len": int(args.seq_len),
        "estimated_mlm_tokens_per_step": tokens_per_step_est,
        "estimated_total_mlm_tokens": tokens_per_step_est * int(args.steps),
        "use_flash_attn": use_fa,
        "attn_implementation": cfg.attn_implementation,
        "gradient_checkpointing": bool(args.gradient_checkpointing),
        "bf16": bool(args.bf16),
        "wsd_schedule": args.wsd_schedule,
        "corpus_dir": str(args.corpus_dir) if args.corpus_dir else None,
        "out_dir": str(args.out_dir),
        "firewall_gate": dict(firewall_status) if firewall_status is not None else {"mode": "offline_synthetic"},
        "tier_spec": HERB_FOUNDATION_TIERS.get(args.tier, {}),
    }


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    configure_runtime()
    rank, local_rank, world_size, device, is_ddp = init_distributed(args.device)
    amp_enabled = bool(args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    use_fa = resolve_use_flash_attn(args.use_flash_attn)

    # Fail-closed eval_firewall_receipt.json gate BEFORE step 1.
    use_synthetic = bool(args.offline_synthetic or (args.dry_run and args.corpus_dir is None))
    firewall_status: dict[str, Any] | None = None
    if not use_synthetic or args.firewall_receipt is not None or args.corpus_dir is not None:
        firewall_status = validate_corpus_firewall_receipt(
            args.corpus_dir, firewall_receipt=args.firewall_receipt
        )

    if args.plan_only:
        plan = build_plan(args, firewall_status=firewall_status)
        if rank == 0:
            out_json = args.out_json or (args.out_dir / "from_scratch_phase1_plan.json")
            _atomic_write_json(out_json, plan)
        return plan

    cfg = build_foundation_config(
        args.tier,
        dry_run=args.dry_run,
        vocab_size=args.vocab_size,
        max_seq_len=args.max_seq_len,
        use_flash_attn=use_fa,
    )

    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    random.seed(int(args.seed))

    mlm_model = HerbFoundationForMaskedLM(cfg)
    dec_model = HerbFoundationForDecisions(cfg)
    dec_model.backbone = mlm_model.backbone
    if args.init_bundle is not None:
        bdir = Path(args.init_bundle)
        if not bdir.is_dir():
            raise FileNotFoundError(f"--init-bundle directory does not exist: {bdir}")
        loaded_bundle = load_herb_bundle(bdir, device="cpu")
        if list(loaded_bundle.head.rank_gate.shape) != []:
            raise ValueError(
                f"Expected scalar rank_gate shape [] in init-bundle, got {list(loaded_bundle.head.rank_gate.shape)}"
            )
        if (
            loaded_bundle.backbone.config.hidden_size != cfg.hidden_size
            or loaded_bundle.backbone.config.num_hidden_layers != cfg.num_hidden_layers
            or loaded_bundle.backbone.config.vocab_size != cfg.vocab_size
        ):
            raise ValueError(
                f"Init-bundle geometry ({loaded_bundle.backbone.config.hidden_size}H/"
                f"{loaded_bundle.backbone.config.num_hidden_layers}L/V={loaded_bundle.backbone.config.vocab_size}) "
                f"does not match target config ({cfg.hidden_size}H/{cfg.num_hidden_layers}L/V={cfg.vocab_size})"
            )
        mlm_model.backbone.load_state_dict(loaded_bundle.backbone.state_dict(), strict=True)
        dec_model.head.load_state_dict(loaded_bundle.head.state_dict(), strict=True)
        mlm_head_path = bdir / "mlm_head.safetensors"
        mlm_head_restored = False
        if mlm_head_path.is_file():
            from safetensors.torch import load_file

            raw_mlm_sd = load_file(str(mlm_head_path), device="cpu")
            head_sd = {k[len("head.") :]: v.float() for k, v in raw_mlm_sd.items() if k.startswith("head.")}
            cls_sd = {k[len("cls.") :]: v.float() for k, v in raw_mlm_sd.items() if k.startswith("cls.")}
            if head_sd:
                mlm_model.head.load_state_dict(head_sd, strict=True)
            if cls_sd:
                mlm_model.cls.load_state_dict(cls_sd, strict=True)
            mlm_head_restored = bool(head_sd or cls_sd)
        if rank == 0:
            print(
                f"[{args.stage_label}] Loaded Phase-1 weights from --init-bundle={bdir} "
                f"(backbone+head restored, mlm_head_restored={mlm_head_restored}, "
                f"rank_gate={list(dec_model.head.rank_gate.shape)}, "
                f"max_seq_len={cfg.max_position_embeddings})",
                flush=True,
            )
    if args.gradient_checkpointing:
        mlm_model.backbone.enable_gradient_checkpointing(True)

    joint = JointHerbPretrainModel(mlm_model, dec_model).to(device)
    joint.head.float()
    if args.objective == "mlm_only":
        for p in joint.head.parameters():
            p.requires_grad_(False)

    assert joint.mlm_model.backbone is joint.dec_model.backbone
    backbone_params = sum(p.numel() for p in joint.backbone.parameters())
    non_embed_params = backbone_params - int(joint.backbone.embed_tokens.weight.numel())

    param_groups = build_herb_pretrain_param_groups(
        joint,
        optimizer_mode=args.optimizer_mode,
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
        head_lr=args.head_lr,
        muon_weight_decay=args.muon_weight_decay,
        adamw_weight_decay=args.adamw_weight_decay,
    )
    zero_wd_violations = audit_zero_wd_names(param_groups)
    if zero_wd_violations:
        raise RuntimeError(f"Zero-WD audit failed: {zero_wd_violations}")

    optimizer = MuonAdamWHybrid(param_groups, adamw_betas=(0.9, 0.95))
    wsd = WSDScheduleConfig(
        schedule_type=args.wsd_schedule,
        warmup_frac=args.warmup_frac,
        stable_frac=args.stable_frac,
        min_lr_ratio=args.min_lr_ratio,
    )

    ddp_model: nn.Module = (
        nn.parallel.DistributedDataParallel(
            joint,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            find_unused_parameters=False,
        )
        if is_ddp
        else joint
    )

    rng = random.Random(int(args.seed) + rank)
    if use_synthetic:
        syn = build_synthetic_pretrain_corpus(
            vocab_size=cfg.vocab_size,
            seq_len=args.seq_len,
            seed=args.seed,
        )
        with tempfile.TemporaryDirectory(prefix="herb_8gpu_syn_") as tmp_dir:
            tpath = Path(tmp_dir)
            for k in ("mlm_train", "mlm_val", "decision_train", "decision_val"):
                (tpath / f"{k}.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in syn[k]) + "\n", encoding="utf-8"
                )
            mlm_batcher = StreamingShardBatcher(
                [tpath / "mlm_train.jsonl"],
                normalize_fn=lambda r: _normalize_mlm_row(
                    r, seq_len=args.seq_len, vocab_size=cfg.vocab_size, rng=rng
                ),
                rank=rank,
                world_size=world_size,
                seed=args.seed,
            )
            dec_batcher = StreamingShardBatcher(
                [tpath / "decision_train.jsonl"],
                normalize_fn=lambda r: _normalize_decision_row(
                    r, max_seq_len=cfg.max_position_embeddings, vocab_size=cfg.vocab_size
                ),
                rank=rank,
                world_size=world_size,
                seed=args.seed + 17,
            )
            mlm_val_rows = list(syn["mlm_val"])
            dec_val_rows = list(syn["decision_val"])
            return _run_train_loop(
                args=args,
                cfg=cfg,
                joint=joint,
                ddp_model=ddp_model,
                optimizer=optimizer,
                wsd=wsd,
                param_groups=param_groups,
                mlm_batcher=mlm_batcher,
                dec_batcher=dec_batcher,
                mlm_val_rows=mlm_val_rows,
                dec_val_rows=dec_val_rows,
                backbone_params=backbone_params,
                non_embed_params=non_embed_params,
                firewall_status=firewall_status or {"mode": "offline_synthetic"},
                rank=rank,
                world_size=world_size,
                device=device,
                is_ddp=is_ddp,
                amp_enabled=amp_enabled,
                use_fa=use_fa,
                t0=t0,
            )

    assert args.corpus_dir is not None
    shards = discover_corpus_shards(args.corpus_dir)
    mlm_norm = lambda r: _normalize_mlm_row(
        r, seq_len=args.seq_len, vocab_size=cfg.vocab_size, rng=rng
    )
    dec_norm = lambda r: _normalize_decision_row(
        r, max_seq_len=cfg.max_position_embeddings, vocab_size=cfg.vocab_size
    )
    dec_train_cols = _decision_read_columns(shards["decision_train"])
    dec_val_cols = _decision_read_columns(shards["decision_val"])
    mlm_batcher = StreamingShardBatcher(
        shards["mlm_train"],
        normalize_fn=mlm_norm,
        rank=rank,
        world_size=world_size,
        seed=args.seed,
        columns=_MLM_PARQUET_COLUMNS,
    )
    dec_batcher = StreamingShardBatcher(
        shards["decision_train"],
        normalize_fn=dec_norm,
        rank=rank,
        world_size=world_size,
        seed=args.seed + 17,
        columns=dec_train_cols,
    )
    mlm_val_rows = load_eval_rows(
        shards["mlm_val"],
        normalize_fn=mlm_norm,
        max_rows=args.max_val_rows,
        columns=_MLM_PARQUET_COLUMNS,
    )
    dec_val_rows = load_eval_rows(
        shards["decision_val"],
        normalize_fn=dec_norm,
        max_rows=args.max_val_rows,
        columns=dec_val_cols,
    )

    return _run_train_loop(
        args=args,
        cfg=cfg,
        joint=joint,
        ddp_model=ddp_model,
        optimizer=optimizer,
        wsd=wsd,
        param_groups=param_groups,
        mlm_batcher=mlm_batcher,
        dec_batcher=dec_batcher,
        mlm_val_rows=mlm_val_rows,
        dec_val_rows=dec_val_rows,
        backbone_params=backbone_params,
        non_embed_params=non_embed_params,
        firewall_status=firewall_status or {},
        rank=rank,
        world_size=world_size,
        device=device,
        is_ddp=is_ddp,
        amp_enabled=amp_enabled,
        use_fa=use_fa,
        t0=t0,
    )


def _run_train_loop(
    *,
    args: argparse.Namespace,
    cfg: HerbFoundationConfig,
    joint: JointHerbPretrainModel,
    ddp_model: nn.Module,
    optimizer: MuonAdamWHybrid,
    wsd: WSDScheduleConfig,
    param_groups: Sequence[dict[str, Any]],
    mlm_batcher: StreamingShardBatcher,
    dec_batcher: StreamingShardBatcher,
    mlm_val_rows: Sequence[Mapping[str, Any]],
    dec_val_rows: Sequence[Mapping[str, Any]],
    backbone_params: int,
    non_embed_params: int,
    firewall_status: Mapping[str, Any],
    rank: int,
    world_size: int,
    device: torch.device,
    is_ddp: bool,
    amp_enabled: bool,
    use_fa: bool,
    t0: float,
) -> dict[str, Any]:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    sys1_bs = int(args.sys1_micro_batch_size or args.micro_batch_size)
    grad_accum = max(1, int(args.grad_accum_steps))
    history: list[dict[str, Any]] = []

    val0 = evaluate_ddp_validation(
        joint,
        mlm_val=mlm_val_rows,
        decision_val=dec_val_rows,
        batch_size=max(1, args.micro_batch_size),
        device=device,
        amp_enabled=amp_enabled,
        use_flash_attn=use_fa,
        rank=rank,
        world_size=world_size,
    )
    history.append(
        {
            "step": 0,
            "tokens_seen": 0,
            "cum_flops": 0.0,
            **val0,
            "tok_per_s": 0.0,
            "peak_vram_mib": 0.0,
        }
    )

    global_tokens_seen = 0
    nan_inf_count = 0
    t_loop = time.monotonic()

    for step in range(1, int(args.steps) + 1):
        apply_wsd_lr_schedule(optimizer, step - 1, int(args.steps), wsd)
        optimizer.zero_grad(set_to_none=True)

        local_tokens_step = 0
        loss_accum = 0.0
        for micro_idx in range(grad_accum):
            mlm_b = mlm_batcher.next_batch(args.micro_batch_size)
            ids, labels, attn, mlm_toks = _mlm_tensors(mlm_b, device)
            s1_b = dec_batcher.next_batch(sys1_bs) if args.objective == "joint_mlm_decision" else None

            sync_now = (not is_ddp) or (micro_idx == grad_accum - 1)
            if sync_now:
                out = ddp_model(
                    mlm_input_ids=ids,
                    mlm_labels=labels,
                    mlm_attention_mask=attn,
                    sys1_batch=s1_b,
                    sys1_loss_weight=args.sys1_loss_weight,
                    use_flash_attn=use_fa,
                    amp_enabled=amp_enabled,
                )
                scaled_loss = out["loss"] / float(grad_accum)
                if not torch.isfinite(scaled_loss):
                    nan_inf_count += 1
                    raise RuntimeError(f"Non-finite loss at step {step} rank {rank}")
                scaled_loss.backward()
            else:
                with ddp_model.no_sync():  # type: ignore[attr-defined]
                    out = ddp_model(
                        mlm_input_ids=ids,
                        mlm_labels=labels,
                        mlm_attention_mask=attn,
                        sys1_batch=s1_b,
                        sys1_loss_weight=args.sys1_loss_weight,
                        use_flash_attn=use_fa,
                        amp_enabled=amp_enabled,
                    )
                    scaled_loss = out["loss"] / float(grad_accum)
                    if not torch.isfinite(scaled_loss):
                        nan_inf_count += 1
                        raise RuntimeError(f"Non-finite loss at step {step} rank {rank}")
                    scaled_loss.backward()

            local_tokens_step += mlm_toks + int(out["sys1_tokens"])
            loss_accum += float(scaled_loss.detach().item())

        gnorm = float(torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), float(args.max_grad_norm)).item())
        if not math.isfinite(gnorm):
            nan_inf_count += 1
        optimizer.step()

        if is_ddp and dist.is_initialized():
            tok_t = torch.tensor([local_tokens_step], dtype=torch.int64, device=device)
            dist.all_reduce(tok_t, op=dist.ReduceOp.SUM)
            global_tokens_seen += int(tok_t.item())
        else:
            global_tokens_seen += local_tokens_step

        if step % max(1, int(args.eval_every)) == 0 or step == int(args.steps):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = max(1e-6, time.monotonic() - t_loop)
            val_m = evaluate_ddp_validation(
                joint,
                mlm_val=mlm_val_rows,
                decision_val=dec_val_rows,
                batch_size=max(1, args.micro_batch_size),
                device=device,
                amp_enabled=amp_enabled,
                use_flash_attn=use_fa,
                rank=rank,
                world_size=world_size,
            )
            local_peak_mib = (
                float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
                if device.type == "cuda"
                else 0.0
            )
            if is_ddp and dist.is_initialized():
                peak_t = torch.tensor([local_peak_mib], dtype=torch.float64, device=device)
                dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)
                peak_mib = round(float(peak_t.item()), 2)
            else:
                peak_mib = round(local_peak_mib, 2)

            entry = {
                "step": int(step),
                "tokens_seen": int(global_tokens_seen),
                "cum_flops": float(6.0 * backbone_params * global_tokens_seen),
                "train_loss": round(loss_accum, 6),
                **val_m,
                "tok_per_s": round(float(global_tokens_seen) / elapsed, 2),
                "peak_vram_mib": peak_mib,
                "grad_norm": round(gnorm, 4),
                "nan_inf_count": int(nan_inf_count),
            }
            history.append(entry)
            if rank == 0:
                print(
                    f"[cluster-m step={step}/{args.steps}] tokens={global_tokens_seen} "
                    f"val_mlm={val_m['val_mlm_loss']:.4f} val_sys1={val_m['val_sys1_loss']:.4f} "
                    f"acc={val_m['val_sys1_acc']:.4f} tok/s={entry['tok_per_s']:.1f} "
                    f"vram={peak_mib:.1f}MiB",
                    flush=True,
                )

        if rank == 0 and int(args.save_every) > 0 and (step % int(args.save_every) == 0) and step < int(args.steps):
            ckpt_dir = Path(args.out_dir) / "checkpoints" / f"step_{step:06d}"
            export_herb_bundle(
                joint.dec_model,
                ckpt_dir,
                backbone_dtype=torch.bfloat16,
                quantize=None,
                max_seq_len=cfg.max_position_embeddings,
                tokenizer_dir=args.tokenizer_dir,
            )

    if is_ddp and dist.is_initialized():
        dist.barrier()

    report: dict[str, Any] = {}
    if rank == 0:
        fp8_snr = measure_fp8_quant_snr(joint.dec_model)
        fp8_snr["passes_28db_gate"] = bool(float(fp8_snr.get("min_snr_db", 0.0)) >= 28.0)

        quant_arg = None if args.export_quantize == "none" else args.export_quantize
        bundle_dir = Path(args.out_dir) / "bundle"
        bundle_info = export_herb_bundle(
            joint.dec_model,
            bundle_dir,
            backbone_dtype=torch.bfloat16,
            quantize=quant_arg,
            max_seq_len=cfg.max_position_embeddings,
            tokenizer_dir=args.tokenizer_dir,
        )
        if bundle_info.get("rank_gate_shape") != []:
            raise RuntimeError(
                f"Expected scalar rank_gate shape [], got {bundle_info.get('rank_gate_shape')}"
            )
        from safetensors.torch import save_file

        mlm_head_sd = {
            **{f"head.{k}": v.detach().cpu().float().contiguous() for k, v in joint.mlm_head.state_dict().items()},
            **{f"cls.{k}": v.detach().cpu().float().contiguous() for k, v in joint.lm_head.state_dict().items()},
        }
        save_file(mlm_head_sd, str(bundle_dir / "mlm_head.safetensors"))

        reloaded = load_herb_bundle(bundle_dir, device="cpu")
        reloaded.eval()
        probe_b = list(dec_val_rows[: min(2, len(dec_val_rows))])
        cpu_orig = joint.dec_model.to("cpu").eval()
        with torch.no_grad():
            l_orig, _, _, _ = compute_sys1_batch_loss(cpu_orig, probe_b, device=torch.device("cpu"))
            l_re, _, _, _ = compute_sys1_batch_loss(reloaded, probe_b, device=torch.device("cpu"))
            roundtrip_loss_diff = abs(float(l_orig.item()) - float(l_re.item()))

        report = {
            "schema_version": "from_scratch_phase1_cluster_m_v1",
            "stage_label": str(args.stage_label),
            "init_bundle": str(args.init_bundle) if args.init_bundle else None,
            "mode": "dry_run" if args.dry_run else "cluster_m_ddp",
            "host": platform.node(),
            "arch": platform.machine(),
            "tier": args.tier,
            "objective": args.objective,
            "optimizer_mode": args.optimizer_mode,
            "world_size": int(world_size),
            "ddp_active": bool(is_ddp),
            "bf16_active": bool(amp_enabled),
            "use_flash_attn": bool(use_fa),
            "attn_implementation": cfg.attn_implementation,
            "gradient_checkpointing": bool(args.gradient_checkpointing),
            "backbone_params": int(backbone_params),
            "non_embedding_params": int(non_embed_params),
            "rank_gate_shape": list(joint.head.rank_gate.shape),
            "zero_wd_violations": 0,
            "nan_inf_count": int(nan_inf_count),
            "param_group_summary": summarize_param_groups(param_groups),
            "firewall_gate": dict(firewall_status),
            "steps": int(args.steps),
            "tokens_seen": int(global_tokens_seen),
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "final_metrics": history[-1],
            "fp8_quant_snr": fp8_snr,
            "bundle_export": {
                **bundle_info,
                "roundtrip_val_loss_diff": round(roundtrip_loss_diff, 6),
            },
            "history": history,
        }
        out_json = args.out_json or (Path(args.out_dir) / "from_scratch_phase1_report.json")
        _atomic_write_json(out_json, report)

    if is_ddp and dist.is_initialized():
        dist.barrier()
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tier", default="herb_150m", choices=tuple(HERB_FOUNDATION_TIERS.keys()))
    p.add_argument("--objective", default="joint_mlm_decision", choices=("joint_mlm_decision", "mlm_only"))
    p.add_argument("--optimizer-mode", default="muon_adamw_hybrid", choices=("muon_adamw_hybrid", "adamw"))
    p.add_argument("--corpus-dir", type=Path, default=None)
    p.add_argument("--firewall-receipt", type=Path, default=None)
    p.add_argument("--init-bundle", type=Path, default=None)
    p.add_argument("--stage-label", default="phase1")
    p.add_argument("--out-dir", type=Path, default=Path("out/from_scratch_phase1"))
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--tokenizer-dir", default="ericlewis/herb-150m")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--micro-batch-size", "--micro-batch", dest="micro_batch_size", type=int, default=16)
    p.add_argument("--sys1-micro-batch-size", type=int, default=None)
    p.add_argument("--grad-accum-steps", "--grad-accum", dest="grad_accum_steps", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--max-val-rows", type=int, default=512)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--muon-lr", type=float, default=1.5e-3)
    p.add_argument("--adamw-lr", type=float, default=3.0e-4)
    p.add_argument("--head-lr", type=float, default=6.0e-4)
    p.add_argument("--muon-weight-decay", type=float, default=0.05)
    p.add_argument("--adamw-weight-decay", type=float, default=0.05)
    p.add_argument("--sys1-loss-weight", type=float, default=1.0)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--wsd-schedule", default="wsd_1sqrt", choices=("wsd_1sqrt", "wsd_cosine", "cosine"))
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--stable-frac", type=float, default=0.77)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use-flash-attn", default="auto", choices=("auto", "true", "false"))
    p.add_argument("--export-quantize", default="none", choices=("none", "fp8", "int8"))
    p.add_argument("--vocab-size", type=int, default=None)
    p.add_argument("--offline-synthetic", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--plan-only", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.dry_run:
        args.offline_synthetic = args.corpus_dir is None
        if args.seq_len == 512:
            args.seq_len = 64
        if args.steps == 2000:
            args.steps = 4
        if args.eval_every == 100:
            args.eval_every = 2
        if args.micro_batch_size == 16:
            args.micro_batch_size = 2
        if args.grad_accum_steps == 8:
            args.grad_accum_steps = 2
    report = run_training(args)
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
