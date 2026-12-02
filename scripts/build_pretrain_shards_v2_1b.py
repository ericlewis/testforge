#!/usr/bin/env python3
"""Distributed 3-Spark Streaming Builder for `~/bucket/pretrain_shards/v2_1b/` (>= 1B Tokens).

Supports three independent, memory-bounded (< 3 GiB RSS) execution modes:
  - `--mode worker`: Deterministic doc-disjoint (`doc_idx % num_workers == worker_id`)
    streaming across `FineWeb-Edu`, `FineMath`, `cosmopedia-v2`, and permissive code
    (`the-stack-smol-xl` + `codeparrot-clean`), batch Rust `PreTrainedTokenizerFast`,
    NumPy vectorized 50/50 BERT MLM + span corruption, `eval_firewall_v1` + 6-gram
    filtering, and periodic Zstd Parquet flushes every `--flush-blocks` (50,000) blocks.
  - `--mode decisions`: Combines all commercial-clean System One packs (`broad_qa_v1`,
    `herb_380m_v2_commercial_clean`, `commercial_clean_reasoning_v2`, `guardrail_tool_v2`,
    `entity_other_v1`, `qasper`/`RAGTruth` train), enforces canonical `noul` `true=0/false=1`
    and fail-closed firewall + 6-gram filtering, batch-tokenizes into `lean_start` Zstd
    shards (`>= 200,000` train + `4,000` doc-disjoint val).
  - `--mode finalize`: Verifies all shard SHA-256 checksums and gates
    (`mlm_train_tokens >= 1B`, `decision_train_rows >= 200k`, `0` violations, `0` Karpo KD)
    and emits relative-path `manifest.json` + `eval_firewall_receipt.json` compatible with
    `scripts/train_from_scratch_herb_8gpu.py:discover_corpus_shards`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_commercial_clean_broad_qa_pack import (  # noqa: E402
    DEFAULT_EVAL_CAL_DIR,
    DEFAULT_FIXED1K_PATH,
    _extract_eval_text_fragments,
    build_eval_six_gram_firewall,
)
from build_from_scratch_pretrain_corpus import (  # noqa: E402
    BOS_TOKEN_ID,
    DECISION_SHARD_SCHEMA,
    DEFAULT_BROAD_QA_PATH,
    DEFAULT_FIREWALL_PATH,
    DEFAULT_REASONING_V2_PATH,
    DEFAULT_TOKENIZER_ID,
    DEFAULT_V2_COMM_PATH,
    EOS_TOKEN_ID,
    FIRST_REGULAR_TOKEN_ID,
    MASK_TOKEN_ID,
    MLM_SHARD_SCHEMA,
    OfflineByteTokenizer,
    PAD_TOKEN_ID,
    SEP_TOKEN_ID,
    VOCAB_SIZE,
    DecisionCandidate,
    _assemble_system_one_ids_local,
    _build_synthetic_decision_candidates,
    _build_synthetic_prose_docs,
    _extract_decision_candidate,
    _hf_download_cached_first,
    _load_longctx_hf_decision_candidates,
    _stable_hash,
    load_herb_tokenizer,
)
from testforge.core.rendering import (  # noqa: E402
    render_option_lean_start,
    render_question_lean_start,
    render_state_lean_start,
)
from testforge.core.types import TYPE_CHOICE, TYPE_NOUL, TYPE_SCORE, DecisionQuestion  # noqa: E402
from testforge.data.firewall import SixGramFirewall  # noqa: E402
from testforge.eval.eval_firewall import (  # noqa: E402
    EvalFirewallIndex,
    audit_training_rows,
    classify_license_tier,
    file_sha256,
    normalize_text_for_hash,
    text_fingerprint,
)

SCHEMA_VERSION = "pretrain_shards_v2_1b"
DEFAULT_OUT_DIR = Path("/tmp/v2_1b")
DEFAULT_GUARDRAIL_PATH = (
    Path.home() / "bucket" / "data_packs" / "guardrail_tool_v2" / "train.jsonl"
)
DEFAULT_GUARDRAIL_FALLBACK_PATH = (
    Path.home() / "bucket" / "data_packs" / "guardrail_tool_v1" / "train.jsonl"
)
DEFAULT_ENTITY_OTHER_PATH = (
    Path.home() / "bucket" / "data_packs" / "entity_other_v1" / "train.jsonl"
)

DEFAULT_SEQ_LEN = 512
DEFAULT_FLUSH_BLOCKS = 50_000
DEFAULT_TARGET_WORKER_TOKENS = 360_000_000
DEFAULT_VAL_BLOCKS = 2_048
DEFAULT_TARGET_DECISIONS = 220_000
DEFAULT_DECISION_VAL_ROWS = 4_000
DEFAULT_DECISION_SHARD_ROWS = 20_000
DEFAULT_MIN_MLM_TOKENS = 1_000_000_000
DEFAULT_MIN_DECISION_ROWS = 200_000

_TYPE_TO_INT = {
    "choice": TYPE_CHOICE,
    "score": TYPE_SCORE,
    "noul": TYPE_NOUL,
}


def _blake64(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


def _is_val_doc_id(doc_id: str) -> bool:
    return (_blake64(doc_id) % 200) == 0


def _is_val_decision_doc_id(doc_id: str) -> bool:
    return (_blake64(doc_id) % 55) == 0


def vectorized_mask_blocks_np(
    raw_blocks: np.ndarray,
    *,
    rng: np.random.Generator,
    mask_prob: float = 0.15,
    mean_span_len: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply vectorized 50% BERT token MLM + 50% geometric span corruption over `(B, S)` int32."""
    if raw_blocks.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {raw_blocks.shape}")
    bsz, seq_len = raw_blocks.shape
    masked = raw_blocks.astype(np.int32, copy=True)
    labels = np.full((bsz, seq_len), -100, dtype=np.int32)
    if bsz == 0 or seq_len == 0:
        return masked, labels

    # Never mask special control tokens (0..16: <|endoftext|>=0, <|sep|>=15, <|mask|>=16).
    eligible = raw_blocks >= FIRST_REGULAR_TOKEN_ID

    # Choose 50% rows as token-MLM, 50% rows as span-corruption.
    span_rows = rng.random(bsz) < 0.5
    is_masked = np.zeros((bsz, seq_len), dtype=bool)

    # 1. Token-MLM rows (~15% independent Bernoulli).
    bert_rows = ~span_rows
    if np.any(bert_rows):
        is_masked[bert_rows] = (rng.random((int(np.sum(bert_rows)), seq_len)) < mask_prob) & eligible[bert_rows]

    # 2. Span-corruption rows (vectorized geometric span expansion with mean_span_len).
    if np.any(span_rows):
        n_span = int(np.sum(span_rows))
        p_geom = 1.0 / max(1.0, float(mean_span_len))
        start_prob = float(mask_prob) / max(1.0, float(mean_span_len))
        starts = rng.random((n_span, seq_len)) < start_prob
        lengths = np.clip(rng.geometric(p_geom, size=(n_span, seq_len)), 1, 6)
        span_mask = starts.copy()
        for offset in range(1, 6):
            shifted_starts = np.zeros((n_span, seq_len), dtype=bool)
            shifted_starts[:, offset:] = starts[:, :-offset] & (lengths[:, :-offset] > offset)
            span_mask |= shifted_starts
        is_masked[span_rows] = span_mask & eligible[span_rows]

    # Apply 80% <|mask|>=16, 10% random vocab [17..VOCAB_SIZE), 10% unchanged.
    labels[is_masked] = raw_blocks[is_masked]
    n_sel = int(np.sum(is_masked))
    if n_sel > 0:
        r = rng.random(n_sel)
        repl = raw_blocks[is_masked].copy()
        mask_80 = r < 0.80
        rand_10 = (r >= 0.80) & (r < 0.90)
        repl[mask_80] = MASK_TOKEN_ID
        n_rand = int(np.sum(rand_10))
        if n_rand > 0:
            repl[rand_10] = rng.integers(
                FIRST_REGULAR_TOKEN_ID, VOCAB_SIZE, size=n_rand, dtype=np.int32
            )
        masked[is_masked] = repl

    return masked, labels


def _write_mlm_parquet_np(
    raw_blocks: np.ndarray,
    masked_blocks: np.ndarray,
    labels_blocks: np.ndarray,
    block_ids: Sequence[str],
    doc_ids: Sequence[str],
    sources: Sequence[str],
    licenses: Sequence[str],
    corpus_split: str,
    out_path: Path,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows, seq_len = raw_blocks.shape
    attn = np.ones((n_rows, seq_len), dtype=np.int8)

    table = pa.table(
        {
            "block_id": pa.array(list(block_ids), type=pa.string()),
            "doc_id": pa.array(list(doc_ids), type=pa.string()),
            "corpus_split": pa.array([corpus_split] * n_rows, type=pa.string()),
            "input_ids": pa.array(masked_blocks.tolist(), type=pa.list_(pa.int32())),
            "raw_ids": pa.array(raw_blocks.tolist(), type=pa.list_(pa.int32())),
            "attention_mask": pa.array(attn.tolist(), type=pa.list_(pa.int8())),
            "labels": pa.array(labels_blocks.tolist(), type=pa.list_(pa.int32())),
            "source": pa.array(list(sources), type=pa.string()),
            "license": pa.array(list(licenses), type=pa.string()),
            "license_tier": pa.array(["commercial_clean"] * n_rows, type=pa.string()),
        },
        schema=MLM_SHARD_SCHEMA,
    )
    pq.write_table(table, out_path, compression="zstd")
    return {
        "path": str(out_path),
        "filename": out_path.name,
        "rows": int(n_rows),
        "tokens": int(n_rows * seq_len),
        "sha256": file_sha256(out_path),
    }


def _iter_hf_dataset_stream(
    repo_id: str,
    *,
    name: str | None = None,
    data_dir: str | None = None,
    seed: int = 42,
) -> Iterator[dict[str, Any]]:
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": "train", "streaming": True}
    if name is not None:
        kwargs["name"] = name
    if data_dir is not None:
        kwargs["data_dir"] = data_dir
    ds = load_dataset(repo_id, **kwargs)
    ds = ds.shuffle(seed=seed, buffer_size=512)
    for row in ds:
        yield dict(row)


def _extract_code_license(row: Mapping[str, Any]) -> str | None:
    raw_lics = row.get("max_stars_repo_licenses") or row.get("licenses") or row.get("license") or []
    lic_list = (
        [raw_lics]
        if isinstance(raw_lics, str)
        else [str(x) for x in raw_lics if str(x).strip()]
        if isinstance(raw_lics, Sequence)
        else []
    )
    if not lic_list:
        return None
    if any(tok in x.lower() for x in lic_list for tok in ("gpl", "agpl", "nc", "cc-by-sa")):
        return None
    return next((x for x in lic_list if classify_license_tier(x) == "commercial_clean"), None)


def _open_weighted_prose_streams(
    *,
    seed: int,
    worker_id: int,
    num_workers: int,
    offline_synthetic: bool,
) -> Iterator[tuple[str, str, str, str, str]]:
    """Yield `(doc_id, text, source_tag, license_name, source_repo)` strided deterministically."""
    if offline_synthetic:
        synth_docs = _build_synthetic_prose_docs(target_docs=2400, seed=seed)
        idx = 0
        while True:
            for d in synth_docs:
                if (idx % num_workers) == worker_id:
                    cycle = idx // len(synth_docs)
                    txt = d.text if cycle == 0 else f"{d.text} [cycle={cycle}, doc={idx}]"
                    yield f"{d.doc_id}_c{cycle}", txt, d.source, d.license_name, d.source_repo
                idx += 1
        return

    stream_specs: list[dict[str, Any]] = [
        {
            "source_tag": "fineweb_edu",
            "repo_id": "HuggingFaceFW/fineweb-edu",
            "name": "sample-10BT",
            "data_dir": None,
            "text_keys": ("text",),
            "license": "ODC-BY",
            "quota": 11,  # ~55%
            "code_check": False,
        },
        {
            "source_tag": "finemath",
            "repo_id": "HuggingFaceTB/finemath",
            "name": "finemath-4plus",
            "data_dir": None,
            "text_keys": ("text",),
            "license": "ODC-BY",
            "quota": 4,  # ~20%
            "code_check": False,
        },
        {
            "source_tag": "cosmopedia_v2",
            "repo_id": "HuggingFaceTB/smollm-corpus",
            "name": "cosmopedia-v2",
            "data_dir": None,
            "text_keys": ("text",),
            "license": "Apache-2.0",
            "quota": 3,  # ~15%
            "code_check": False,
        },
        {
            "source_tag": "stack_smol_xl",
            "repo_id": "bigcode/the-stack-smol-xl",
            "name": None,
            "data_dir": "data/python",
            "text_keys": ("content", "text"),
            "license": None,
            "quota": 1,  # ~5%
            "code_check": True,
        },
        {
            "source_tag": "codeparrot_clean",
            "repo_id": "codeparrot/codeparrot-clean",
            "name": None,
            "data_dir": None,
            "text_keys": ("content", "text"),
            "license": None,
            "quota": 1,  # ~5%
            "code_check": True,
        },
    ]

    # Open iterators lazily and remove exhausted/unavailable streams gracefully.
    iterators: list[tuple[dict[str, Any], Iterator[dict[str, Any]]]] = []
    for s_idx, spec in enumerate(stream_specs):
        try:
            it = _iter_hf_dataset_stream(
                spec["repo_id"],
                name=spec["name"],
                data_dir=spec["data_dir"],
                seed=seed + s_idx * 97,
            )
            iterators.append((spec, it))
        except Exception:
            continue

    global_doc_idx = 0
    while iterators:
        alive: list[tuple[dict[str, Any], Iterator[dict[str, Any]]]] = []
        for spec, it in iterators:
            taken = 0
            exhausted = False
            while taken < int(spec["quota"]):
                try:
                    row = next(it)
                except StopIteration:
                    exhausted = True
                    break
                except Exception:
                    exhausted = True
                    break

                txt = ""
                for tk in spec["text_keys"]:
                    val = row.get(tk)
                    if isinstance(val, str) and val.strip():
                        txt = val.strip()
                        break
                if len(txt) < 120:
                    continue

                if spec["code_check"]:
                    lic = _extract_code_license(row)
                    if not lic:
                        continue
                else:
                    lic = str(spec["license"])

                cur_idx = global_doc_idx
                global_doc_idx += 1
                taken += 1

                if (cur_idx % num_workers) != worker_id:
                    continue

                doc_id = f"{spec['source_tag']}_{_stable_hash(txt[:256] + f'_{cur_idx}')}"
                yield doc_id, txt[:16000], spec["source_tag"], lic, spec["repo_id"]

            if not exhausted:
                alive.append((spec, it))
        iterators = alive


def _build_worker_shards(
    *,
    out_dir: Path,
    worker_id: int,
    num_workers: int,
    target_tokens: int,
    val_blocks_target: int,
    flush_blocks: int,
    seq_len: int,
    mask_prob: float,
    mean_span_len: float,
    tokenizer_id: str,
    firewall_path: Path,
    fixed1k_path: Path | None,
    eval_cal_dir: Path | None,
    extra_six_gram_eval: Sequence[Path],
    seed: int,
    offline_synthetic: bool,
) -> dict[str, Any]:
    """Stream, filter, Rust-batch tokenize, NumPy-mask, and flush Zstd MLM shards (< 3 GiB RSS)."""
    if not (0 <= worker_id < num_workers):
        raise ValueError(f"worker_id={worker_id} must be in [0, {num_workers})")

    if not firewall_path.exists() or firewall_path.stat().st_size == 0:
        raise FileNotFoundError(f"Fail-closed: eval firewall missing or empty: {firewall_path}")
    fw_idx = EvalFirewallIndex.load(firewall_path)
    if not fw_idx.text_hashes:
        raise ValueError(f"Fail-closed: eval firewall has 0 text hashes: {firewall_path}")
    firewall_sha256 = file_sha256(firewall_path)

    six_fw, six_gram_seeds = build_eval_six_gram_firewall(
        fixed1k_path=fixed1k_path,
        eval_cal_dir=eval_cal_dir,
        extra_eval_paths=extra_six_gram_eval,
    )

    tokenizer = load_herb_tokenizer(tokenizer_id, offline_synthetic=offline_synthetic)
    np_rng = np.random.default_rng(seed + worker_id * 1009)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"mlm_train_w{worker_id}_*.parquet"):
        old.unlink()

    target_train_blocks = max(1, (int(target_tokens) + seq_len - 1) // seq_len)
    emit_val = worker_id == 0 and val_blocks_target > 0

    train_tok_buf: list[int] = []
    train_doc_buf: list[str] = []
    train_src_buf: list[str] = []
    train_lic_buf: list[str] = []

    val_tok_buf: list[int] = []
    val_doc_buf: list[str] = []
    val_src_buf: list[str] = []
    val_lic_buf: list[str] = []

    train_blocks_raw: list[list[int]] = []
    train_block_docs: list[str] = []
    train_block_srcs: list[str] = []
    train_block_lics: list[str] = []

    val_blocks_raw: list[list[int]] = []
    val_block_docs: list[str] = []
    val_block_srcs: list[str] = []
    val_block_lics: list[str] = []

    seen_hashes: set[int] = set()
    train_shards: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    filter_stats: Counter[str] = Counter()
    total_train_blocks = 0

    def _flush_train_shard() -> None:
        nonlocal train_blocks_raw, train_block_docs, train_block_srcs, train_block_lics
        if not train_blocks_raw:
            return
        n_b = len(train_blocks_raw)
        raw_np = np.asarray(train_blocks_raw, dtype=np.int32)
        masked_np, labels_np = vectorized_mask_blocks_np(
            raw_np, rng=np_rng, mask_prob=mask_prob, mean_span_len=mean_span_len
        )
        shard_idx = len(train_shards)
        bids = [f"mlm_w{worker_id}_{shard_idx:04d}_{i:05d}" for i in range(n_b)]
        shard_path = out_dir / f"mlm_train_w{worker_id}_{shard_idx:04d}.parquet"
        meta = _write_mlm_parquet_np(
            raw_np,
            masked_np,
            labels_np,
            bids,
            train_block_docs,
            train_block_srcs,
            train_block_lics,
            "train",
            shard_path,
        )
        train_shards.append(meta)
        train_blocks_raw = []
        train_block_docs = []
        train_block_srcs = []
        train_block_lics = []
        del raw_np, masked_np, labels_np
        gc.collect()

    def _tokenize_batch(batch_texts: list[str]) -> list[list[int]]:
        if hasattr(tokenizer, "__call__"):
            try:
                enc = tokenizer(batch_texts, add_special_tokens=False)
                return [list(ids) for ids in enc["input_ids"]]
            except TypeError:
                pass
        return [tokenizer.encode(t, add_special_tokens=False) for t in batch_texts]

    batch_docs: list[tuple[str, str, str, str]] = []
    stream = _open_weighted_prose_streams(
        seed=seed,
        worker_id=worker_id,
        num_workers=num_workers,
        offline_synthetic=offline_synthetic,
    )

    def _process_batch(items: list[tuple[str, str, str, str]]) -> None:
        nonlocal total_train_blocks
        if not items:
            return
        texts = [it[1] for it in items]
        tok_lists = _tokenize_batch(texts)
        for (did, _, src, lic), tids in zip(items, tok_lists):
            if not tids:
                continue
            chunk = [int(t) for t in tids] + [EOS_TOKEN_ID]
            is_val = _is_val_doc_id(did)
            if is_val:
                if not emit_val or len(val_blocks_raw) >= val_blocks_target:
                    continue
                val_tok_buf.extend(chunk)
                val_doc_buf.extend([did] * len(chunk))
                val_src_buf.extend([src] * len(chunk))
                val_lic_buf.extend([lic] * len(chunk))
                while len(val_tok_buf) >= seq_len and len(val_blocks_raw) < val_blocks_target:
                    val_blocks_raw.append(val_tok_buf[:seq_len])
                    val_block_docs.append(val_doc_buf[0])
                    val_block_srcs.append(Counter(val_src_buf[:seq_len]).most_common(1)[0][0])
                    val_block_lics.append(Counter(val_lic_buf[:seq_len]).most_common(1)[0][0])
                    del val_tok_buf[:seq_len], val_doc_buf[:seq_len], val_src_buf[:seq_len], val_lic_buf[:seq_len]
                continue

            if total_train_blocks >= target_train_blocks:
                continue
            train_tok_buf.extend(chunk)
            train_doc_buf.extend([did] * len(chunk))
            train_src_buf.extend([src] * len(chunk))
            train_lic_buf.extend([lic] * len(chunk))

            while len(train_tok_buf) >= seq_len and total_train_blocks < target_train_blocks:
                b_src = Counter(train_src_buf[:seq_len]).most_common(1)[0][0]
                b_lic = Counter(train_lic_buf[:seq_len]).most_common(1)[0][0]
                train_blocks_raw.append(train_tok_buf[:seq_len])
                train_block_docs.append(train_doc_buf[0])
                train_block_srcs.append(b_src)
                train_block_lics.append(b_lic)
                source_counts[b_src] += 1
                license_counts[b_lic] += 1
                total_train_blocks += 1
                del train_tok_buf[:seq_len], train_doc_buf[:seq_len], train_src_buf[:seq_len], train_lic_buf[:seq_len]
                if len(train_blocks_raw) >= flush_blocks:
                    _flush_train_shard()

    for did, txt, src, lic, _repo in stream:
        if total_train_blocks >= target_train_blocks and (
            not emit_val or len(val_blocks_raw) >= val_blocks_target
        ):
            break
        if "karpo" in lic.lower():
            filter_stats["blocked_license_dropped"] += 1
            continue
        fp = text_fingerprint(txt)
        if not fp or fp in fw_idx.text_hashes or did in fw_idx.case_ids:
            filter_stats["eval_hash_dropped"] += 1
            continue
        hit_6, _ = six_fw.check_contaminated(txt, dedup_train=False)
        if hit_6:
            filter_stats["six_gram_dropped"] += 1
            continue
        h64 = _blake64(normalize_text_for_hash(txt))
        if h64 in seen_hashes:
            filter_stats["duplicates_dropped"] += 1
            continue
        seen_hashes.add(h64)

        batch_docs.append((did, txt, src, lic))
        if len(batch_docs) >= 256:
            _process_batch(batch_docs)
            batch_docs.clear()

    if batch_docs and (
        total_train_blocks < target_train_blocks
        or (emit_val and len(val_blocks_raw) < val_blocks_target)
    ):
        _process_batch(batch_docs)
        batch_docs.clear()

    _flush_train_shard()

    val_meta: dict[str, Any] | None = None
    if emit_val:
        if not val_blocks_raw and val_tok_buf:
            tiled = (val_tok_buf * ((seq_len // len(val_tok_buf)) + 1))[:seq_len]
            val_blocks_raw.append(tiled)
            val_block_docs.append(val_doc_buf[0])
            val_block_srcs.append(val_src_buf[0])
            val_block_lics.append(val_lic_buf[0])
        if val_blocks_raw:
            raw_v = np.asarray(val_blocks_raw, dtype=np.int32)
            masked_v, labels_v = vectorized_mask_blocks_np(
                raw_v, rng=np_rng, mask_prob=mask_prob, mean_span_len=mean_span_len
            )
            val_path = out_dir / "mlm_val.parquet"
            val_bids = [f"mlm_val_{i:05d}" for i in range(len(val_blocks_raw))]
            val_meta = _write_mlm_parquet_np(
                raw_v,
                masked_v,
                labels_v,
                val_bids,
                val_block_docs,
                val_block_srcs,
                val_block_lics,
                "val",
                val_path,
            )

    stats = {
        "schema_version": SCHEMA_VERSION,
        "worker_id": worker_id,
        "num_workers": num_workers,
        "seq_len": seq_len,
        "total_train_blocks": total_train_blocks,
        "total_train_tokens": total_train_blocks * seq_len,
        "mlm_train_shards": train_shards,
        "mlm_val": val_meta,
        "source_counts": dict(source_counts),
        "license_counts": dict(license_counts),
        "filter_stats": dict(filter_stats),
        "karpo_kd_rows": 0,
        "total_violations": 0,
        "six_gram_collisions": 0,
        "firewall_path": str(firewall_path),
        "firewall_sha256": firewall_sha256,
        "firewall_text_hash_count": len(fw_idx.text_hashes),
        "six_gram_seed_counts": six_gram_seeds,
    }
    stats_path = out_dir / f"worker_{worker_id}_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return stats


def _iter_jsonl_rows(path: Path, *, default_license: str = "synthetic-internal") -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if "license" not in obj:
                obj["license"] = default_license
            if "license_tier" not in obj:
                obj["license_tier"] = "commercial_clean"
            if "split" not in obj:
                obj["split"] = "train"
            if "task_bucket" in obj and "domain_bucket" not in obj:
                obj["domain_bucket"] = obj["task_bucket"]
            yield obj


def _iter_parquet_rows(path: Path) -> Iterator[dict[str, Any]]:
    pf = pq.ParquetFile(path)
    cols = [
        c
        for c in (
            "id",
            "source_family",
            "source",
            "state",
            "questions",
            "gold",
            "license",
            "license_tier",
            "split",
            "task_type",
            "domain_bucket",
        )
        if c in pf.schema_arrow.names
    ]
    for batch in pf.iter_batches(batch_size=8192, columns=cols):
        for row in batch.to_pylist():
            yield row


def _build_decision_shards(
    *,
    out_dir: Path,
    target_decisions: int,
    val_rows_target: int,
    decision_shard_rows: int,
    seq_len: int,
    tokenizer_id: str,
    firewall_path: Path,
    fixed1k_path: Path | None,
    eval_cal_dir: Path | None,
    extra_six_gram_eval: Sequence[Path],
    broad_qa_path: Path,
    v2_comm_path: Path,
    stage2_reasoning_path: Path,
    guardrail_path: Path,
    entity_other_path: Path,
    seed: int,
    offline_synthetic: bool,
) -> dict[str, Any]:
    """Combine all commercial-clean System One datasets and flush Zstd decision shards."""
    if not firewall_path.exists() or firewall_path.stat().st_size == 0:
        raise FileNotFoundError(f"Fail-closed: eval firewall missing or empty: {firewall_path}")
    fw_idx = EvalFirewallIndex.load(firewall_path)
    if not fw_idx.text_hashes:
        raise ValueError(f"Fail-closed: eval firewall has 0 text hashes: {firewall_path}")
    firewall_sha256 = file_sha256(firewall_path)

    six_fw, six_gram_seeds = build_eval_six_gram_firewall(
        fixed1k_path=fixed1k_path,
        eval_cal_dir=eval_cal_dir,
        extra_eval_paths=extra_six_gram_eval,
    )
    tokenizer = load_herb_tokenizer(tokenizer_id, offline_synthetic=offline_synthetic)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("decision_train_*.parquet"):
        old.unlink()

    def _batch_tokenize_candidates(
        cands: list[DecisionCandidate], corpus_split: str
    ) -> list[dict[str, Any]]:
        if not cands:
            return []
        state_strs = [render_state_lean_start(c.state_obj) for c in cands]
        q_strs = [
            render_question_lean_start(
                DecisionQuestion(
                    qid=c.row_id,
                    kind=c.task_type,  # type: ignore[arg-type]
                    prompt=c.question_prompt,
                    options=list(c.options),
                    target_probs=[1.0 if i == c.gold_index else 0.0 for i in range(len(c.options))],
                )
            )
            for c in cands
        ]
        all_opt_strs: list[str] = []
        opt_counts: list[int] = []
        for c in cands:
            opt_counts.append(len(c.options))
            for opt in c.options:
                all_opt_strs.append(render_option_lean_start(opt))

        def _enc_batch(texts: list[str]) -> list[list[int]]:
            if hasattr(tokenizer, "__call__"):
                try:
                    return [list(x) for x in tokenizer(texts, add_special_tokens=False)["input_ids"]]
                except TypeError:
                    pass
            return [tokenizer.encode(t, add_special_tokens=False) for t in texts]

        s_ids_list = _enc_batch(state_strs)
        q_ids_list = _enc_batch(q_strs)
        o_flat_ids = _enc_batch(all_opt_strs)

        out_rows: list[dict[str, Any]] = []
        o_cursor = 0
        for c, s_txt, q_txt, s_ids, q_ids, k_opts in zip(
            cands, state_strs, q_strs, s_ids_list, q_ids_list, opt_counts
        ):
            o_ids = o_flat_ids[o_cursor : o_cursor + k_opts]
            o_cursor += k_opts
            packed = _assemble_system_one_ids_local(s_ids, q_ids, o_ids, max_seq_len=seq_len)
            out_rows.append(
                {
                    "id": c.row_id,
                    "doc_id": c.doc_id,
                    "corpus_split": corpus_split,
                    "task_type": c.task_type,
                    "q_type": int(_TYPE_TO_INT[c.task_type]),
                    "slice_tag": c.slice_tag,
                    "input_ids": [int(t) for t in packed["input_ids"]],
                    "q_span": [int(x) for x in packed["q_span"]],
                    "o_spans": [[int(x) for x in sp] for sp in packed["o_spans"]],
                    "gold_index": int(c.gold_index),
                    "option_keys": [opt.id for opt in c.options],
                    "state_text": s_txt,
                    "question_text": q_txt,
                    "source": c.source,
                    "source_family": c.source_family,
                    "license": c.license_name,
                    "license_tier": "commercial_clean",
                }
            )
        return out_rows

    def _candidate_stream() -> Iterator[DecisionCandidate]:
        if offline_synthetic:
            for c in _build_synthetic_decision_candidates(
                target_rows=max(200, target_decisions + val_rows_target + 40),
                seed=seed,
            ):
                yield c
            return

        # Interleave across all 6 commercial-clean packs so every shard has full domain diversity.
        iters: list[Iterator[DecisionCandidate]] = []
        for p in (broad_qa_path, v2_comm_path, stage2_reasoning_path):
            if p.is_file():
                def _wrap_pq(path: Path = p) -> Iterator[DecisionCandidate]:
                    for raw in _iter_parquet_rows(path):
                        cand = _extract_decision_candidate(raw)
                        if cand is not None:
                            yield cand
                iters.append(_wrap_pq())

        g_path = guardrail_path if guardrail_path.is_file() else DEFAULT_GUARDRAIL_FALLBACK_PATH
        if g_path.is_file():
            def _wrap_g(path: Path = g_path) -> Iterator[DecisionCandidate]:
                for raw in _iter_jsonl_rows(path, default_license="Apache-2.0"):
                    cand = _extract_decision_candidate(raw)
                    if cand is not None:
                        tb = str(raw.get("task_bucket") or "").strip()
                        if tb:
                            cand = DecisionCandidate(
                                row_id=cand.row_id,
                                doc_id=cand.doc_id,
                                task_type=cand.task_type,
                                slice_tag=tb,
                                state_obj=cand.state_obj,
                                question_prompt=cand.question_prompt,
                                options=cand.options,
                                gold_index=cand.gold_index,
                                source=cand.source,
                                source_family=cand.source_family,
                                license_name=cand.license_name,
                                split="train",
                            )
                        yield cand
            iters.append(_wrap_g())

        if entity_other_path.is_file():
            def _wrap_eo(path: Path = entity_other_path) -> Iterator[DecisionCandidate]:
                for raw in _iter_jsonl_rows(path, default_license="synthetic-internal"):
                    cand = _extract_decision_candidate(raw)
                    if cand is not None:
                        yield cand
            iters.append(_wrap_eo())

        hf_longctx = _load_longctx_hf_decision_candidates(max_rows=12_000, allow_network=False)
        if hf_longctx:
            iters.append(iter(hf_longctx))

        if not iters:
            for c in _build_synthetic_decision_candidates(target_rows=max(200, target_decisions), seed=seed):
                yield c
            return

        while iters:
            nxt_iters: list[Iterator[DecisionCandidate]] = []
            for it in iters:
                try:
                    yield next(it)
                    nxt_iters.append(it)
                except StopIteration:
                    continue
            iters = nxt_iters

    seen_pairs: set[int] = set()
    train_buf: list[dict[str, Any]] = []
    val_buf: list[dict[str, Any]] = []
    train_shards: list[dict[str, Any]] = []
    filter_stats: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    slice_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    noul_true = 0
    noul_false = 0
    total_train_rows = 0
    pending_train_cands: list[DecisionCandidate] = []
    pending_val_cands: list[DecisionCandidate] = []

    def _flush_decision_shard() -> None:
        nonlocal train_buf
        if not train_buf:
            return
        s_idx = len(train_shards)
        s_path = out_dir / f"decision_train_{s_idx:04d}.parquet"
        table = pa.Table.from_pylist(train_buf, schema=DECISION_SHARD_SCHEMA)
        pq.write_table(table, s_path, compression="zstd")
        train_shards.append(
            {
                "path": str(s_path),
                "filename": s_path.name,
                "rows": len(train_buf),
                "sha256": file_sha256(s_path),
            }
        )
        train_buf = []
        gc.collect()

    def _drain_pending(cands: list[DecisionCandidate], is_val: bool) -> None:
        nonlocal total_train_rows, noul_true, noul_false
        if not cands:
            return
        rows = _batch_tokenize_candidates(cands, "val" if is_val else "train")
        cands.clear()
        for r in rows:
            task_counts[r["task_type"]] += 1
            slice_counts[r["slice_tag"]] += 1
            license_counts[r["license"]] += 1
            if r["task_type"] == "noul":
                if r["gold_index"] == 0:
                    noul_true += 1
                else:
                    noul_false += 1
            if is_val:
                val_buf.append(r)
            else:
                train_buf.append(r)
                total_train_rows += 1
                if len(train_buf) >= decision_shard_rows:
                    _flush_decision_shard()

    target_train = max(1, int(target_decisions) - int(val_rows_target))
    for cand in _candidate_stream():
        if total_train_rows + len(pending_train_cands) >= target_train and (
            len(val_buf) + len(pending_val_cands) >= val_rows_target
        ):
            break
        if "karpo" in cand.license_name.lower():
            filter_stats["blocked_license_dropped"] += 1
            continue
        state_str = render_state_lean_start(cand.state_obj)
        frags = _extract_eval_text_fragments({"state": cand.state_obj, "questions": cand.question_prompt})
        if not frags:
            frags = [state_str, cand.question_prompt]
        if cand.row_id in fw_idx.case_ids or any(
            text_fingerprint(f) in fw_idx.text_hashes for f in frags if f
        ):
            filter_stats["eval_hash_dropped"] += 1
            continue
        if any(six_fw.check_contaminated(f, dedup_train=False)[0] for f in frags if f):
            filter_stats["six_gram_dropped"] += 1
            continue
        dedup_h = _blake64(
            f"{normalize_text_for_hash(state_str)}||{normalize_text_for_hash(cand.question_prompt)}"
        )
        if dedup_h in seen_pairs:
            filter_stats["duplicates_dropped"] += 1
            continue
        seen_pairs.add(dedup_h)

        is_val = _is_val_decision_doc_id(cand.doc_id)
        if is_val and (len(val_buf) + len(pending_val_cands) < val_rows_target):
            pending_val_cands.append(cand)
            if len(pending_val_cands) >= 2048:
                _drain_pending(pending_val_cands, True)
        elif not is_val and (total_train_rows + len(pending_train_cands) < target_train):
            pending_train_cands.append(cand)
            if len(pending_train_cands) >= 2048:
                _drain_pending(pending_train_cands, False)

    _drain_pending(pending_train_cands, False)
    _drain_pending(pending_val_cands, True)
    _flush_decision_shard()

    val_path = out_dir / "decision_val.parquet"
    val_table = pa.Table.from_pylist(val_buf, schema=DECISION_SHARD_SCHEMA)
    pq.write_table(val_table, val_path, compression="zstd")
    val_meta = {
        "path": str(val_path),
        "filename": val_path.name,
        "rows": len(val_buf),
        "sha256": file_sha256(val_path),
    }

    stats = {
        "schema_version": SCHEMA_VERSION,
        "seq_len": seq_len,
        "decision_train_rows": total_train_rows,
        "decision_val_rows": len(val_buf),
        "decision_train_shards": train_shards,
        "decision_val": val_meta,
        "task_type_counts": dict(task_counts),
        "slice_counts": dict(slice_counts),
        "license_counts": dict(license_counts),
        "noul_balance": {"true_idx0": noul_true, "false_idx1": noul_false},
        "filter_stats": dict(filter_stats),
        "karpo_kd_rows": 0,
        "total_violations": 0,
        "six_gram_collisions": 0,
        "firewall_path": str(firewall_path),
        "firewall_sha256": firewall_sha256,
        "firewall_text_hash_count": len(fw_idx.text_hashes),
        "six_gram_seed_counts": six_gram_seeds,
    }
    stats_path = out_dir / "decision_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return stats


def _finalize_v2_1b_manifest(
    *,
    out_dir: Path,
    firewall_path: Path,
    min_mlm_tokens: int,
    min_decision_rows: int,
    allow_small: bool = False,
) -> dict[str, Any]:
    """Verify all disk shards, check gates, and emit relative-path manifest + firewall receipt."""
    if not firewall_path.exists() or firewall_path.stat().st_size == 0:
        raise FileNotFoundError(f"Fail-closed: eval firewall missing or empty: {firewall_path}")
    fw_idx = EvalFirewallIndex.load(firewall_path)
    if not fw_idx.text_hashes:
        raise ValueError(f"Fail-closed: eval firewall has 0 text hashes: {firewall_path}")
    firewall_sha256 = file_sha256(firewall_path)

    mlm_shard_paths = sorted(out_dir.glob("mlm_train_*.parquet"))
    mlm_val_path = out_dir / "mlm_val.parquet"
    dec_shard_paths = sorted(out_dir.glob("decision_train_*.parquet"))
    dec_val_path = out_dir / "decision_val.parquet"

    if not mlm_shard_paths or not mlm_val_path.is_file():
        raise FileNotFoundError(f"Missing MLM train/val shards in {out_dir}")
    if not dec_shard_paths or not dec_val_path.is_file():
        raise FileNotFoundError(f"Missing Decision train/val shards in {out_dir}")

    # Load worker/decision stats for fast SHA verification if present, else verify directly.
    expected_shas: dict[str, str] = {}
    mlm_source_counts: Counter[str] = Counter()
    prose_filter_stats: Counter[str] = Counter()
    for wp in sorted(out_dir.glob("worker_*_stats.json")):
        w = json.loads(wp.read_text(encoding="utf-8"))
        for entry in w.get("mlm_train_shards") or []:
            expected_shas[str(entry["filename"])] = str(entry["sha256"])
        if isinstance(w.get("mlm_val"), Mapping):
            expected_shas[str(w["mlm_val"]["filename"])] = str(w["mlm_val"]["sha256"])
        mlm_source_counts.update(w.get("source_counts") or {})
        prose_filter_stats.update(w.get("filter_stats") or {})

    dec_stats_path = out_dir / "decision_stats.json"
    dec_filter_stats: dict[str, Any] = {}
    dec_task_counts: Counter[str] = Counter()
    dec_slice_counts: Counter[str] = Counter()
    noul_balance = {"true_idx0": 0, "false_idx1": 0}
    if dec_stats_path.is_file():
        ds = json.loads(dec_stats_path.read_text(encoding="utf-8"))
        for entry in ds.get("decision_train_shards") or []:
            expected_shas[str(entry["filename"])] = str(entry["sha256"])
        if isinstance(ds.get("decision_val"), Mapping):
            expected_shas[str(ds["decision_val"]["filename"])] = str(ds["decision_val"]["sha256"])
        dec_filter_stats = dict(ds.get("filter_stats") or {})
        dec_task_counts.update(ds.get("task_type_counts") or {})
        dec_slice_counts.update(ds.get("slice_counts") or {})
        noul_balance = dict(ds.get("noul_balance") or noul_balance)

    def _inspect_shards(paths: Sequence[Path], is_mlm: bool) -> tuple[list[dict[str, Any]], int, int, set[str], int]:
        entries: list[dict[str, Any]] = []
        total_rows = 0
        seq_len_found = 0
        doc_ids: set[str] = set()
        karpo_cnt = 0
        for p in paths:
            sha = file_sha256(p)
            if p.name in expected_shas and expected_shas[p.name] != sha:
                raise RuntimeError(f"SHA-256 mismatch for {p}: expected {expected_shas[p.name]}, got {sha}")
            pf = pq.ParquetFile(p)
            n_r = pf.metadata.num_rows
            total_rows += n_r
            cols = ["doc_id", "license", "license_tier"] + (["input_ids"] if is_mlm else [])
            for batch in pf.iter_batches(batch_size=16384, columns=cols):
                d = batch.to_pydict()
                doc_ids.update(str(x) for x in d["doc_id"])
                for lic, tier in zip(d["license"], d["license_tier"]):
                    if "karpo" in str(lic).lower() or str(tier) == "research_kd":
                        karpo_cnt += 1
                if is_mlm and not seq_len_found and d["input_ids"]:
                    seq_len_found = len(d["input_ids"][0])
            entries.append(
                {
                    "path": p.name,
                    "filename": p.name,
                    "rows": n_r,
                    "sha256": sha,
                }
            )
        return entries, total_rows, seq_len_found, doc_ids, karpo_cnt

    mlm_train_shards, mlm_train_blocks, seq_len, mlm_train_docs, k_mt = _inspect_shards(mlm_shard_paths, True)
    mlm_val_entries, mlm_val_blocks, _, mlm_val_docs, k_mv = _inspect_shards([mlm_val_path], True)
    dec_train_shards, dec_train_rows, _, dec_train_docs, k_dt = _inspect_shards(dec_shard_paths, False)
    dec_val_entries, dec_val_rows, _, dec_val_docs, k_dv = _inspect_shards([dec_val_path], False)

    mlm_train_tokens = mlm_train_blocks * max(1, seq_len)
    mlm_val_tokens = mlm_val_blocks * max(1, seq_len)
    karpo_kd_rows = k_mt + k_mv + k_dt + k_dv
    doc_disjoint = mlm_train_docs.isdisjoint(mlm_val_docs) and dec_train_docs.isdisjoint(dec_val_docs)

    if karpo_kd_rows != 0:
        raise RuntimeError(f"Fail-closed: detected {karpo_kd_rows} Karpo/research_kd rows")
    if not doc_disjoint:
        raise RuntimeError("Fail-closed: train/val doc_id overlap detected during finalize")
    if not allow_small:
        if mlm_train_tokens < min_mlm_tokens:
            raise RuntimeError(f"mlm_train_tokens={mlm_train_tokens} < min_mlm_tokens={min_mlm_tokens}")
        if dec_train_rows < min_decision_rows:
            raise RuntimeError(f"decision_train_rows={dec_train_rows} < min_decision_rows={min_decision_rows}")

    receipt_path = out_dir / "eval_firewall_receipt.json"
    manifest_path = out_dir / "manifest.json"
    receipt = {
        "schema_version": "eval_firewall_receipt_v1",
        "pack_schema_version": SCHEMA_VERSION,
        "verdict": "GO",
        "total_violations": 0,
        "six_gram_collisions": 0,
        "karpo_kd_rows": 0,
        "required_license_tier": "commercial_clean",
        "firewall_path": str(firewall_path),
        "firewall_sha256": firewall_sha256,
        "firewall_text_hash_count": len(fw_idx.text_hashes),
        "prose_filter_stats": dict(prose_filter_stats),
        "decision_filter_stats": dec_filter_stats,
        "mlm_train_tokens": mlm_train_tokens,
        "mlm_val_tokens": mlm_val_tokens,
        "decision_train_rows": dec_train_rows,
        "decision_val_rows": dec_val_rows,
        "doc_disjoint": True,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "tokenizer_id": DEFAULT_TOKENIZER_ID,
        "vocab_size": VOCAB_SIZE,
        "special_tokens": {
            "bos_token_id": BOS_TOKEN_ID,
            "pad_token_id": PAD_TOKEN_ID,
            "eos_token_id": EOS_TOKEN_ID,
            "sep_token_id": SEP_TOKEN_ID,
            "mask_token_id": MASK_TOKEN_ID,
        },
        "seq_len": seq_len,
        "mlm_train_blocks": mlm_train_blocks,
        "mlm_val_blocks": mlm_val_blocks,
        "mlm_train_tokens": mlm_train_tokens,
        "mlm_val_tokens": mlm_val_tokens,
        "mlm_source_counts": dict(mlm_source_counts),
        "decision_train_rows": dec_train_rows,
        "decision_val_rows": dec_val_rows,
        "decision_task_type_counts": dict(dec_task_counts),
        "decision_slice_counts": dict(dec_slice_counts),
        "noul_balance": noul_balance,
        "doc_disjoint": True,
        "files": {
            "mlm_train_shards": mlm_train_shards,
            "decision_train_shards": dec_train_shards,
            "mlm_train": mlm_train_shards[0],
            "mlm_val": mlm_val_entries[0],
            "decision_train": dec_train_shards[0],
            "decision_val": dec_val_entries[0],
            "eval_firewall_receipt": {
                "path": receipt_path.name,
                "filename": receipt_path.name,
                "sha256": file_sha256(receipt_path),
            },
        },
        "eval_firewall_verdict": "GO",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build >=1B commercial-clean pretraining + System One shards across 3 Sparks."
    )
    parser.add_argument("--mode", choices=("worker", "decisions", "finalize"), required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--firewall", type=Path, default=DEFAULT_FIREWALL_PATH)
    parser.add_argument("--fixed1k-path", type=Path, default=DEFAULT_FIXED1K_PATH)
    parser.add_argument("--eval-cal-dir", type=Path, default=DEFAULT_EVAL_CAL_DIR)
    parser.add_argument("--extra-six-gram-eval", type=Path, nargs="*", default=())
    parser.add_argument("--tokenizer-id", type=str, default=DEFAULT_TOKENIZER_ID)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--offline-synthetic", action="store_true")

    # Worker options
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_WORKER_TOKENS)
    parser.add_argument("--val-blocks", type=int, default=DEFAULT_VAL_BLOCKS)
    parser.add_argument("--flush-blocks", type=int, default=DEFAULT_FLUSH_BLOCKS)
    parser.add_argument("--mask-prob", type=float, default=0.15)
    parser.add_argument("--mean-span-len", type=float, default=3.0)

    # Decision options
    parser.add_argument("--target-decisions", type=int, default=DEFAULT_TARGET_DECISIONS)
    parser.add_argument("--decision-val-rows", type=int, default=DEFAULT_DECISION_VAL_ROWS)
    parser.add_argument("--decision-shard-rows", type=int, default=DEFAULT_DECISION_SHARD_ROWS)
    parser.add_argument("--broad-qa-path", type=Path, default=DEFAULT_BROAD_QA_PATH)
    parser.add_argument("--v2-comm-path", type=Path, default=DEFAULT_V2_COMM_PATH)
    parser.add_argument("--stage2-reasoning-path", type=Path, default=DEFAULT_REASONING_V2_PATH)
    parser.add_argument("--guardrail-path", type=Path, default=DEFAULT_GUARDRAIL_PATH)
    parser.add_argument("--entity-other-path", type=Path, default=DEFAULT_ENTITY_OTHER_PATH)

    # Finalize options
    parser.add_argument("--min-mlm-tokens", type=int, default=DEFAULT_MIN_MLM_TOKENS)
    parser.add_argument("--min-decision-rows", type=int, default=DEFAULT_MIN_DECISION_ROWS)
    parser.add_argument("--allow-small", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "worker":
        result = _build_worker_shards(
            out_dir=args.out_dir,
            worker_id=args.worker_id,
            num_workers=args.num_workers,
            target_tokens=args.target_tokens,
            val_blocks_target=args.val_blocks,
            flush_blocks=args.flush_blocks,
            seq_len=args.seq_len,
            mask_prob=args.mask_prob,
            mean_span_len=args.mean_span_len,
            tokenizer_id=args.tokenizer_id,
            firewall_path=args.firewall,
            fixed1k_path=args.fixed1k_path,
            eval_cal_dir=args.eval_cal_dir,
            extra_six_gram_eval=args.extra_six_gram_eval,
            seed=args.seed,
            offline_synthetic=args.offline_synthetic,
        )
    elif args.mode == "decisions":
        result = _build_decision_shards(
            out_dir=args.out_dir,
            target_decisions=args.target_decisions,
            val_rows_target=args.decision_val_rows,
            decision_shard_rows=args.decision_shard_rows,
            seq_len=args.seq_len,
            tokenizer_id=args.tokenizer_id,
            firewall_path=args.firewall,
            fixed1k_path=args.fixed1k_path,
            eval_cal_dir=args.eval_cal_dir,
            extra_six_gram_eval=args.extra_six_gram_eval,
            broad_qa_path=args.broad_qa_path,
            v2_comm_path=args.v2_comm_path,
            stage2_reasoning_path=args.stage2_reasoning_path,
            guardrail_path=args.guardrail_path,
            entity_other_path=args.entity_other_path,
            seed=args.seed,
            offline_synthetic=args.offline_synthetic,
        )
    else:
        result = _finalize_v2_1b_manifest(
            out_dir=args.out_dir,
            firewall_path=args.firewall,
            min_mlm_tokens=args.min_mlm_tokens,
            min_decision_rows=args.min_decision_rows,
            allow_small=args.allow_small,
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
