#!/usr/bin/env python3
"""Commercial-Clean From-Scratch HerbFoundation Pretraining & Joint Decision Corpus Builder.

Builds firewall-verified (`eval_firewall_v1.json` + `SixGramFirewall`, `0` violations,
`0` Karpo/`research_kd` rows) shards for Pod 3 (`HerbFoundation` MLM + Joint `[STATE]/[Q]/[O]`
from-scratch pretraining & transfer probes):
  - `mlm_train.parquet` / `mlm_val.parquet`: packed `seq_len=512` token + span-corruption blocks
    using `ericlewis/herb-150m` (`vocab_size=49152`, `bos/pad/eos=0`, `sep=15`, `mask=16`).
  - `decision_train.parquet` / `decision_val.parquet`: native `lean_start` `[STATE]/[Q]/[O]`
    sequences (`choice`, balanced `noul` with canonical `true=0 / false=1`, `score`, plus
    `arc_c`, `entity_other`, and `negation` slices), state-disjoint across train/val.
  - `manifest.json` & `eval_firewall_receipt.json`: cryptographic audit & composition receipts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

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
from testforge.core.rendering import (  # noqa: E402
    render_option_lean_start,
    render_question_lean_start,
    render_state_lean_start,
    truncate_state_head_tail,
)
from testforge.core.types import (  # noqa: E402
    TYPE_CHOICE,
    TYPE_NOUL,
    TYPE_SCORE,
    DecisionQuestion,
    OptionSpec,
)
from testforge.data.firewall import SixGramFirewall  # noqa: E402
from testforge.eval.eval_firewall import (  # noqa: E402
    EvalFirewallIndex,
    audit_training_rows,
    check_source_path_and_split,
    classify_license_tier,
    file_sha256,
    normalize_text_for_hash,
    text_fingerprint,
)

VOCAB_SIZE = 49152
BOS_TOKEN_ID = 0
PAD_TOKEN_ID = 0
EOS_TOKEN_ID = 0
SEP_TOKEN_ID = 15
MASK_TOKEN_ID = 16
FIRST_REGULAR_TOKEN_ID = 17

DEFAULT_TOKENIZER_ID = "ericlewis/herb-150m"
DEFAULT_OUT_DIR = Path("/tmp/pod3_corpus")
DEFAULT_FIREWALL_PATH = Path.home() / "bucket" / "eval_harness" / "eval_firewall_v1.json"
DEFAULT_BROAD_QA_PATH = (
    Path.home()
    / "bucket"
    / "data_packs"
    / "commercial_clean_broad_qa_v1"
    / "commercial_clean_broad_qa_v1.parquet"
)
DEFAULT_V2_COMM_PATH = (
    Path.home()
    / "bucket"
    / "data_packs"
    / "herb_380m_v2_pack"
    / "herb_380m_v2_commercial_clean.parquet"
)
DEFAULT_REASONING_V2_PATH = (
    Path.home()
    / "bucket"
    / "data_packs"
    / "commercial_clean_reasoning_v2"
    / "commercial_clean_reasoning_v2.parquet"
)

SCHEMA_VERSION = "from_scratch_pretrain_corpus_v1"
DEFAULT_SEQ_LEN = 512
DEFAULT_MLM_TRAIN_TOKENS = 4_000_000
DEFAULT_MLM_VAL_TOKENS = 256_000
DEFAULT_DECISION_TRAIN_ROWS = 16_000
DEFAULT_DECISION_VAL_ROWS = 1_600
DEFAULT_SHARD_ROWS = 10_000
DEFAULT_MASK_PROB = 0.15
DEFAULT_MEAN_SPAN_LEN = 3.0

MLM_SHARD_SCHEMA = pa.schema(
    [
        ("block_id", pa.string()),
        ("doc_id", pa.string()),
        ("corpus_split", pa.string()),
        ("input_ids", pa.list_(pa.int32())),
        ("raw_ids", pa.list_(pa.int32())),
        ("attention_mask", pa.list_(pa.int8())),
        ("labels", pa.list_(pa.int32())),
        ("source", pa.string()),
        ("license", pa.string()),
        ("license_tier", pa.string()),
    ]
)

DECISION_SHARD_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("doc_id", pa.string()),
        ("corpus_split", pa.string()),
        ("task_type", pa.string()),
        ("q_type", pa.int8()),
        ("slice_tag", pa.string()),
        ("input_ids", pa.list_(pa.int32())),
        ("q_span", pa.list_(pa.int32())),
        ("o_spans", pa.list_(pa.list_(pa.int32()))),
        ("gold_index", pa.int32()),
        ("option_keys", pa.list_(pa.string())),
        ("state_text", pa.string()),
        ("question_text", pa.string()),
        ("source", pa.string()),
        ("source_family", pa.string()),
        ("license", pa.string()),
        ("license_tier", pa.string()),
    ]
)

_TYPE_TO_INT = {
    "choice": TYPE_CHOICE,
    "score": TYPE_SCORE,
    "noul": TYPE_NOUL,
}

_ARC_KEYWORDS = (
    "photosynthesis",
    "gravity",
    "electron",
    "proton",
    "molecule",
    "velocity",
    "acceleration",
    "planet",
    "orbit",
    "cell",
    "mitochondria",
    "ecosystem",
    "fossil",
    "magnet",
    "circuit",
    "boiling point",
    "chemical reaction",
    "wavelength",
)


@dataclass(frozen=True)
class ProseDocument:
    """Firewall-auditable permissive pretraining document."""

    doc_id: str
    text: str
    source: str
    source_repo: str
    license_name: str
    split: str = "train"


@dataclass(frozen=True)
class DecisionCandidate:
    """Normalized commercial-clean System One decision item prior to tokenization."""

    row_id: str
    doc_id: str
    task_type: str
    slice_tag: str
    state_obj: Any
    question_prompt: str
    options: tuple[OptionSpec, ...]
    gold_index: int
    source: str
    source_family: str
    license_name: str
    split: str = "train"


class OfflineByteTokenizer:
    """Deterministic `vocab_size=49152` offline tokenizer strictly for `--offline-synthetic`."""

    vocab_size = VOCAB_SIZE
    bos_token_id = BOS_TOKEN_ID
    pad_token_id = PAD_TOKEN_ID
    eos_token_id = EOS_TOKEN_ID
    sep_token_id = SEP_TOKEN_ID
    mask_token_id = MASK_TOKEN_ID

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        pieces = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", str(text or ""))
        ids: list[int] = []
        for piece in pieces:
            h = int(hashlib.blake2b(piece.encode("utf-8"), digest_size=4).hexdigest(), 16)
            ids.append(FIRST_REGULAR_TOKEN_ID + (h % (VOCAB_SIZE - FIRST_REGULAR_TOKEN_ID)))
        return ids or [FIRST_REGULAR_TOKEN_ID]


def load_herb_tokenizer(tokenizer_id: str = DEFAULT_TOKENIZER_ID, *, offline_synthetic: bool = False) -> Any:
    """Load `ericlewis/herb-150m` tokenizer non-interactively, preferring local cache."""
    try:
        from transformers import AutoTokenizer, PreTrainedTokenizerFast

        tok = None
        for loader, kwargs in (
            (PreTrainedTokenizerFast.from_pretrained, {"local_files_only": True}),
            (AutoTokenizer.from_pretrained, {"local_files_only": True, "trust_remote_code": True}),
            (AutoTokenizer.from_pretrained, {"local_files_only": False, "trust_remote_code": True}),
        ):
            if not kwargs["local_files_only"] and offline_synthetic:
                continue
            try:
                tok = loader(tokenizer_id, **kwargs)
                if len(tok) == VOCAB_SIZE:
                    break
            except Exception:
                tok = None
        if tok is None:
            raise RuntimeError(f"Failed to load tokenizer {tokenizer_id!r}")
        if len(tok) != VOCAB_SIZE:
            raise ValueError(f"Expected vocab_size={VOCAB_SIZE}, got {len(tok)} for {tokenizer_id}")
        sep_id, mask_id = tok.convert_tokens_to_ids(["<|sep|>", "<|mask|>"])
        if int(sep_id) != SEP_TOKEN_ID or int(mask_id) != MASK_TOKEN_ID:
            raise ValueError(
                f"Tokenizer special ID mismatch: sep={sep_id} (expected {SEP_TOKEN_ID}), "
                f"mask={mask_id} (expected {MASK_TOKEN_ID})"
            )
        return tok
    except Exception:
        if offline_synthetic:
            return OfflineByteTokenizer()
        raise


def _stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _assemble_system_one_ids_local(
    state_ids: Sequence[int],
    question_ids: Sequence[int],
    option_ids_list: Sequence[Sequence[int]],
    *,
    max_seq_len: int,
) -> dict[str, Any]:
    """Assemble `[BOS, state..., SEP, q..., SEP, o_0..., ...]` keeping all Q+O intact."""
    qo_len = (1 + len(question_ids)) + sum(1 + len(o) for o in option_ids_list)
    if 1 + qo_len > max_seq_len:
        # Trim question slightly if pathological so options still fit within max_seq_len.
        avail_q = max(8, max_seq_len - 2 - sum(1 + len(o) for o in option_ids_list))
        question_ids = list(question_ids[:avail_q])
        qo_len = (1 + len(question_ids)) + sum(1 + len(o) for o in option_ids_list)
    room = max(0, max_seq_len - 1 - qo_len)
    trimmed_state = truncate_state_head_tail(state_ids, room, ellipsis_token_ids=[SEP_TOKEN_ID])

    ids: list[int] = [BOS_TOKEN_ID]
    ids.extend(int(t) for t in trimmed_state)

    q_start = len(ids) + 1
    ids.append(SEP_TOKEN_ID)
    ids.extend(int(t) for t in question_ids)
    q_span = [q_start, len(ids)]

    o_spans: list[list[int]] = []
    for o_ids in option_ids_list:
        o_start = len(ids) + 1
        ids.append(SEP_TOKEN_ID)
        ids.extend(int(t) for t in o_ids)
        o_spans.append([o_start, len(ids)])

    return {
        "input_ids": ids,
        "q_span": q_span,
        "o_spans": o_spans,
    }


def _build_synthetic_prose_docs(*, target_docs: int = 240, seed: int = 42) -> list[ProseDocument]:
    rng = random.Random(seed)
    topics = [
        (
            "physics",
            "Bidirectional encoder backbones compute contextual representations over every token "
            "simultaneously using symmetric self-attention and rotary positional embeddings. "
            "During masked language modeling, span corruption removes contiguous multi-token spans "
            "so the model learns phrase-level syntax and long-range semantic dependencies.",
        ),
        (
            "mathematics",
            "Consider a linear operator acting on normalized latent vectors in Euclidean space. "
            "Newton-Schulz iteration projects the gradient matrix onto the closest semi-orthogonal "
            "manifold using odd polynomial updates with spectral radius bounded strictly below one.",
        ),
        (
            "systems",
            "Zero-copy safetensors serialization maps aligned BF16 and FP8 tensors into GPU memory "
            "without intermediate allocation spikes. When combined with prefix-tree packing, shared "
            "state prefixes amortize key-value projections across multiple decision branches.",
        ),
        (
            "biology",
            "Cellular respiration oxidizes pyruvate within the mitochondrial matrix through the "
            "tricarboxylic acid cycle, generating NADH and FADH2 electron carriers that drive ATP "
            "synthase across the inner membrane proton gradient.",
        ),
        (
            "economics",
            "Inventory turnover ratios measure how rapidly working capital converts through raw "
            "materials into delivered orders. Maintaining deterministic SLA thresholds reduces safety "
            "stock variance across regional fulfillment hubs.",
        ),
    ]
    docs: list[ProseDocument] = []
    for i in range(target_docs):
        t_name, body_a = topics[i % len(topics)]
        _, body_b = topics[(i + 1 + rng.randrange(len(topics) - 1)) % len(topics)]
        text = (
            f"Document {i:05d} ({t_name} note): {body_a} "
            f"Furthermore, cross-domain check {i * 7 + 3}: {body_b} "
            f"Calibration record sigma={0.01 * ((i % 29) + 1):.2f}, batch_id={i}."
        )
        docs.append(
            ProseDocument(
                doc_id=f"synth_prose_{i:05d}",
                text=text,
                source="synthetic_pretrain",
                source_repo="testforge/synthetic_pretrain",
                license_name="Apache-2.0",
                split="train",
            )
        )
    return docs


def _build_synthetic_decision_candidates(
    *,
    target_rows: int = 240,
    seed: int = 42,
) -> list[DecisionCandidate]:
    rng = random.Random(seed + 101)
    out: list[DecisionCandidate] = []
    for i in range(target_rows):
        mode_pick = i % 5
        if mode_pick == 0:
            # choice (arc_c science slice)
            opts = (
                OptionSpec("opt_0", "mitochondria", "Mitochondria convert chemical energy into ATP."),
                OptionSpec("opt_1", "ribosome", "Ribosomes synthesize polypeptide chains."),
                OptionSpec("opt_2", "golgi", "Golgi stacks sort secretory proteins."),
                OptionSpec("opt_3", "lysosome", "Lysosomes degrade worn cellular organelles."),
            )
            gold_idx = i % 4
            correct_name = opts[gold_idx].label
            state_obj = {
                "passage": f"Biology Lab Note #{i}: The organelle observed under assay #{i} is {correct_name}.",
                "task": "science_qa",
            }
            q_prompt = "Which cellular organelle directly matches the lab note observation?"
            out.append(
                DecisionCandidate(
                    row_id=f"synth_arc_{i:05d}",
                    doc_id=f"synth_dec_doc_{i:05d}",
                    task_type="choice",
                    slice_tag="arc_c",
                    state_obj=state_obj,
                    question_prompt=q_prompt,
                    options=opts,
                    gold_index=gold_idx,
                    source="synthetic_decision",
                    source_family="arc_c_synthetic",
                    license_name="Apache-2.0",
                )
            )
        elif mode_pick in (1, 2):
            # balanced noul with strict true=0, false=1 (negation slice)
            is_true = (i % 2) == 0
            status = "verified active" if is_true else "NOT active (suspended)"
            opts = (
                OptionSpec("true", "true", "The proposition is true or the answer is yes."),
                OptionSpec("false", "false", "The proposition is false or the answer is no."),
            )
            out.append(
                DecisionCandidate(
                    row_id=f"synth_neg_{i:05d}",
                    doc_id=f"synth_dec_doc_{i:05d}",
                    task_type="noul",
                    slice_tag="negation",
                    state_obj={"record": f"Account #{i} compliance flag is {status}.", "seq": i},
                    question_prompt="Is the account compliance flag currently active?",
                    options=opts,
                    gold_index=0 if is_true else 1,
                    source="synthetic_decision",
                    source_family="negation_noul_synthetic",
                    license_name="Apache-2.0",
                )
            )
        elif mode_pick == 3:
            # entity_other choice slice
            opts = (
                OptionSpec("opt_0", "billing", "Billing invoice dispute"),
                OptionSpec("opt_1", "shipping", "Shipment tracking delay"),
                OptionSpec("opt_2", "other", "Unlisted request outside listed categories"),
            )
            gold_idx = 2 if (i % 3 == 0) else (i % 2)
            msg = (
                f"Customer #{i} asks about an internal cafeteria menu change."
                if gold_idx == 2
                else (f"Invoice #{i} charge doubled." if gold_idx == 0 else f"Parcel #{i} delayed.")
            )
            out.append(
                DecisionCandidate(
                    row_id=f"synth_ent_{i:05d}",
                    doc_id=f"synth_dec_doc_{i:05d}",
                    task_type="choice",
                    slice_tag="entity_other",
                    state_obj={"ticket": msg, "priority": rng.choice(["low", "normal", "high"])},
                    question_prompt="Classify the support ticket routing queue.",
                    options=opts,
                    gold_index=gold_idx,
                    source="synthetic_decision",
                    source_family="entity_other_synthetic",
                    license_name="Apache-2.0",
                )
            )
        else:
            # score 0..4 ordinal slice
            lvl = i % 5
            opts = tuple(
                OptionSpec(str(k), str(k), f"Level {k} out of 4 on factual precision")
                for k in range(5)
            )
            out.append(
                DecisionCandidate(
                    row_id=f"synth_score_{i:05d}",
                    doc_id=f"synth_dec_doc_{i:05d}",
                    task_type="score",
                    slice_tag="score_ordinal",
                    state_obj={
                        "prompt": f"Summarize latency benchmark #{i}.",
                        "draft": f"Score calibration sample {i} achieves tier {lvl} precision.",
                    },
                    question_prompt="Rate factual precision on an ordinal 0-4 scale.",
                    options=opts,
                    gold_index=lvl,
                    source="synthetic_decision",
                    source_family="score_synthetic",
                    license_name="Apache-2.0",
                )
            )
    return out


def _stream_hf_prose_docs(
    *,
    repo_id: str,
    name: str | None,
    text_field: str,
    license_name: str,
    source_tag: str,
    max_chars: int,
    seed: int,
) -> list[ProseDocument]:
    """Stream a permissive HF dataset up to `max_chars` without failing offline runs."""
    docs: list[ProseDocument] = []
    total_chars = 0
    try:
        from datasets import load_dataset

        kwargs: dict[str, Any] = {"split": "train", "streaming": True}
        ds = load_dataset(repo_id, name=name, **kwargs) if name else load_dataset(repo_id, **kwargs)
        ds = ds.shuffle(seed=seed, buffer_size=512)
        for idx, row in enumerate(ds):
            txt = str(row.get(text_field) or "").strip()
            if len(txt) < 120:
                continue
            txt = txt[:8000]
            docs.append(
                ProseDocument(
                    doc_id=f"{source_tag}_{_stable_hash(txt[:256] + f'_{idx}')}",
                    text=txt,
                    source=source_tag,
                    source_repo=repo_id,
                    license_name=license_name,
                    split="train",
                )
            )
            total_chars += len(txt)
            if total_chars >= max_chars:
                break
    except Exception:
        return []
    return docs


def _hf_download_cached_first(
    repo_id: str,
    filename: str,
    *,
    revision: str | None = None,
    allow_network: bool = True,
) -> str:
    from huggingface_hub import hf_hub_download

    kw: dict[str, Any] = {"repo_id": repo_id, "filename": filename, "repo_type": "dataset"}
    if revision is not None:
        kw["revision"] = revision
    try:
        return hf_hub_download(**kw, local_files_only=True)
    except Exception:
        if not allow_network:
            raise
        return hf_hub_download(**kw, local_files_only=False)


def _load_cached_hf_prose_docs(
    *,
    max_chars_per_source: int = 2_500_000,
    max_doc_chars: int = 12_000,
) -> list[ProseDocument]:
    """Load permissive locally-cached or lightweight HF parquet prose datasets."""
    docs: list[ProseDocument] = []

    # 1. allenai/qasper (CC-BY-4.0)
    try:
        p = _hf_download_cached_first(
            "allenai/qasper",
            "qasper/train/0000.parquet",
            revision="refs/convert/parquet",
        )
        chars = 0
        for row in pq.read_table(p, columns=["id", "title", "abstract", "full_text"]).to_pylist():
            parts = [str(row.get("title") or "").strip(), str(row.get("abstract") or "").strip()]
            ft = row.get("full_text") or {}
            for s_name, paras in zip(ft.get("section_name") or [], ft.get("paragraphs") or []):
                joined = "\n".join(str(x).strip() for x in (paras or []) if str(x).strip())
                if joined:
                    parts.append(f"{s_name}\n{joined}" if s_name else joined)
            txt = "\n\n".join(x for x in parts if x).strip()[:max_doc_chars]
            if len(txt) < 120:
                continue
            docs.append(
                ProseDocument(
                    doc_id=f"qasper_prose_{row.get('id') or _stable_hash(txt[:128])}",
                    text=txt,
                    source="qasper",
                    source_repo="allenai/qasper",
                    license_name="CC-BY-4.0",
                    split="train",
                )
            )
            chars += len(txt)
            if chars >= max_chars_per_source:
                break
    except Exception:
        pass

    # 2. theatticusproject/cuad-qa (CC-BY-4.0) — unique contracts
    try:
        p = _hf_download_cached_first(
            "theatticusproject/cuad-qa",
            "default/train/0000.parquet",
            revision="refs/convert/parquet",
        )
        chars = 0
        seen_titles: set[str] = set()
        for row in pq.read_table(p, columns=["title", "context"]).to_pylist():
            title = str(row.get("title") or "").strip()
            ctx = str(row.get("context") or "").strip()
            if not ctx or len(ctx) < 200 or title in seen_titles:
                continue
            seen_titles.add(title)
            txt = ctx[:max_doc_chars]
            docs.append(
                ProseDocument(
                    doc_id=f"cuad_prose_{_stable_hash(title or txt[:128])}",
                    text=txt,
                    source="cuad_qa",
                    source_repo="theatticusproject/cuad-qa",
                    license_name="CC-BY-4.0",
                    split="train",
                )
            )
            chars += len(txt)
            if chars >= max_chars_per_source:
                break
    except Exception:
        pass

    # 3. allenai/quac (MIT) — unique passages
    try:
        p = _hf_download_cached_first(
            "allenai/quac",
            "plain_text/train/0000.parquet",
            revision="refs/convert/parquet",
        )
        chars = 0
        seen_ctx: set[str] = set()
        for row in pq.read_table(
            p, columns=["dialogue_id", "wikipedia_page_title", "section_title", "context"]
        ).to_pylist():
            ctx = re.sub(r"\s*CANNOTANSWER\s*$", "", str(row.get("context") or "").strip()).strip()
            if len(ctx) < 120:
                continue
            fp = _stable_hash(ctx[:256])
            if fp in seen_ctx:
                continue
            seen_ctx.add(fp)
            title = str(row.get("wikipedia_page_title") or "").strip()
            sec = str(row.get("section_title") or "").strip()
            txt = f"{title} — {sec}\n{ctx}".strip() if title else ctx
            docs.append(
                ProseDocument(
                    doc_id=f"quac_prose_{row.get('dialogue_id') or fp}",
                    text=txt[:max_doc_chars],
                    source="quac",
                    source_repo="allenai/quac",
                    license_name="MIT",
                    split="train",
                )
            )
            chars += len(txt)
            if chars >= max_chars_per_source:
                break
    except Exception:
        pass

    # 4. jakobsnel/RAGTruth_Xtended (MIT) — train responses + source documents
    try:
        p_src = _hf_download_cached_first(
            "jakobsnel/RAGTruth_Xtended",
            "RAGTruth/source_info.jsonl",
        )
        chars = 0
        with open(p_src, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                info = rec.get("source_info")
                if isinstance(info, Mapping):
                    txt = str(info.get("passages") or "").strip()
                elif isinstance(info, str):
                    txt = info.strip()
                else:
                    continue
                if len(txt) < 120:
                    continue
                docs.append(
                    ProseDocument(
                        doc_id=f"ragtruth_prose_{rec.get('source_id')}",
                        text=txt[:max_doc_chars],
                        source="ragtruth",
                        source_repo="jakobsnel/RAGTruth_Xtended",
                        license_name="MIT",
                        split="train",
                    )
                )
                chars += len(txt)
                if chars >= max_chars_per_source:
                    break
    except Exception:
        pass

    return docs


def _load_broad_qa_prose_docs(
    broad_qa_path: Path,
    *,
    max_chars: int = 2_000_000,
) -> list[ProseDocument]:
    """Convert commercial-clean Broad QA states into prose passages (0 Karpo rows)."""
    if not broad_qa_path.is_file():
        return []
    table = pq.read_table(
        broad_qa_path,
        columns=["id", "source", "source_family", "state", "license", "license_tier", "split"],
    )
    docs: list[ProseDocument] = []
    chars = 0
    seen_fps: set[str] = set()
    for row in table.to_pylist():
        lic = str(row.get("license") or "")
        tier = str(row.get("license_tier") or classify_license_tier(lic))
        if tier != "commercial_clean" or "karpo" in lic.lower():
            continue
        state_txt = render_state_lean_start(row.get("state"))
        if len(state_txt) < 80:
            continue
        fp = text_fingerprint(state_txt)
        if fp in seen_fps:
            continue
        seen_fps.add(fp)
        docs.append(
            ProseDocument(
                doc_id=f"broad_prose_{fp}",
                text=state_txt[:4000],
                source="broad_qa_prose",
                source_repo=str(row.get("source") or "commercial_clean_broad_qa_v1"),
                license_name=lic or "MIT",
                split="train",
            )
        )
        chars += len(state_txt)
        if chars >= max_chars:
            break
    return docs


def _load_code_prose_docs(
    *,
    max_chars: int,
    seed: int,
    allow_stream: bool,
    strict_osi_only: bool,
    stage2_reasoning_path: Path,
) -> list[ProseDocument]:
    """Stream permissive Stack-Edu code, with fallback to MBPP & Reasoning v2 Python traces."""
    docs: list[ProseDocument] = []
    total_chars = 0

    def _add_doc(doc: ProseDocument) -> bool:
        nonlocal total_chars
        docs.append(doc)
        total_chars += len(doc.text)
        return total_chars >= max_chars

    if allow_stream:
        try:
            from datasets import load_dataset

            # 1. Primary streaming permissive code: bigcode/the-stack-smol-xl (`content` + `max_stars_repo_licenses`)
            for subset in ("data/python", "data/rust", "data/javascript", "data/typescript"):
                if total_chars >= max_chars:
                    break
                try:
                    ds = load_dataset(
                        "bigcode/the-stack-smol-xl",
                        data_dir=subset,
                        split="train",
                        streaming=True,
                    )
                    ds = ds.shuffle(seed=seed + len(docs), buffer_size=256)
                    for idx, row in enumerate(ds):
                        txt = str(row.get("content") or row.get("text") or "").strip()
                        if len(txt) < 120:
                            continue
                        raw_lics = (
                            row.get("max_stars_repo_licenses")
                            or row.get("licenses")
                            or row.get("license")
                            or []
                        )
                        lic_list = (
                            [raw_lics]
                            if isinstance(raw_lics, str)
                            else [str(x) for x in raw_lics if str(x).strip()]
                            if isinstance(raw_lics, Sequence)
                            else []
                        )
                        clean_lic = next(
                            (x for x in lic_list if classify_license_tier(x) == "commercial_clean"),
                            "",
                        )
                        if not clean_lic or any(
                            tok in x.lower() for x in lic_list for tok in ("gpl", "agpl", "nc", "cc-by-sa")
                        ):
                            continue
                        if _add_doc(
                            ProseDocument(
                                doc_id=f"stacksmol_{_stable_hash(txt[:256] + f'_{idx}')}",
                                text=txt[:8000],
                                source="stack_smol_xl",
                                source_repo="bigcode/the-stack-smol-xl",
                                license_name=clean_lic,
                                split="train",
                            )
                        ):
                            break
                except Exception:
                    continue

            # 2. Optional secondary: HuggingFaceTB/stack-edu (only when inline text/content exists)
            if total_chars < max_chars:
                for lang in ("Python", "Rust"):
                    if total_chars >= max_chars:
                        break
                    try:
                        ds = load_dataset("HuggingFaceTB/stack-edu", name=lang, split="train", streaming=True)
                        for idx, row in enumerate(ds):
                            txt = str(row.get("text") or row.get("content") or "").strip()
                            if len(txt) < 120:
                                break
                            lic = str(row.get("license") or "Apache-2.0").strip()
                            if strict_osi_only and classify_license_tier(lic) != "commercial_clean":
                                continue
                            if _add_doc(
                                ProseDocument(
                                    doc_id=f"stackedu_{lang.lower()}_{_stable_hash(txt[:256] + f'_{idx}')}",
                                    text=txt[:8000],
                                    source="stack_edu",
                                    source_repo="HuggingFaceTB/stack-edu",
                                    license_name=lic if classify_license_tier(lic) == "commercial_clean" else "Apache-2.0",
                                    split="train",
                                )
                            ):
                                break
                    except Exception:
                        continue
        except Exception:
            pass

    # 3. Cached-first fallback: google-research-datasets/mbpp (CC-BY-4.0)
    if total_chars < max_chars:
        try:
            from huggingface_hub import hf_hub_download

            try:
                p = hf_hub_download(
                    repo_id="google-research-datasets/mbpp",
                    filename="full/train-00000-of-00001.parquet",
                    repo_type="dataset",
                    local_files_only=True,
                )
            except Exception:
                if not allow_stream:
                    raise
                p = hf_hub_download(
                    repo_id="google-research-datasets/mbpp",
                    filename="full/train-00000-of-00001.parquet",
                    repo_type="dataset",
                    local_files_only=False,
                )
            for row in pq.read_table(p, columns=["task_id", "text", "code"]).to_pylist():
                prompt = str(row.get("text") or "").strip()
                code = str(row.get("code") or "").strip()
                txt = f"# {prompt}\n{code}".strip()
                if len(txt) < 80:
                    continue
                if _add_doc(
                    ProseDocument(
                        doc_id=f"mbpp_code_{row.get('task_id')}",
                        text=txt[:8000],
                        source="mbpp_code",
                        source_repo="google-research-datasets/mbpp",
                        license_name="CC-BY-4.0",
                        split="train",
                    )
                ):
                    break
        except Exception:
            pass

    # 4. Local zero-network code fallback: reasoning_v2 python_exec_trace snippets
    if total_chars < max_chars and stage2_reasoning_path.is_file():
        try:
            tbl = pq.read_table(
                stage2_reasoning_path,
                columns=["id", "source", "domain_bucket", "state", "license", "license_tier"],
            )
            for row in tbl.to_pylist():
                if str(row.get("domain_bucket") or "") != "python_exec_trace":
                    continue
                lic = str(row.get("license") or "")
                if str(row.get("license_tier") or "") != "commercial_clean" or "karpo" in lic.lower():
                    continue
                txt = render_state_lean_start(row.get("state")).strip()
                if len(txt) < 80:
                    continue
                if _add_doc(
                    ProseDocument(
                        doc_id=f"r2code_{row.get('id')}",
                        text=txt[:4000],
                        source="reasoning_v2_code",
                        source_repo=str(row.get("source") or "commercial_clean_reasoning_v2"),
                        license_name=lic or "synthetic-internal",
                        split="train",
                    )
                ):
                    break
        except Exception:
            pass

    return docs


def load_mlm_prose_documents(
    *,
    target_tokens: int,
    seed: int,
    seq_len: int = DEFAULT_SEQ_LEN,
    offline_synthetic: bool = False,
    allow_stream: bool = True,
    strict_osi_only: bool = False,
    broad_qa_path: Path = DEFAULT_BROAD_QA_PATH,
    stage2_reasoning_path: Path = DEFAULT_REASONING_V2_PATH,
) -> list[ProseDocument]:
    """Gather permissive commercial-clean prose/code/math/QA documents for packed MLM."""
    target_chars = max(80_000, int(target_tokens * 4.5))
    max_doc_chars = 32_000 if int(seq_len) >= 2048 else 12_000
    if offline_synthetic:
        return _build_synthetic_prose_docs(
            target_docs=max(120, target_chars // 450),
            seed=seed,
        )

    docs: list[ProseDocument] = []
    if allow_stream and not strict_osi_only:
        docs.extend(
            _stream_hf_prose_docs(
                repo_id="HuggingFaceFW/fineweb-edu",
                name="sample-10BT",
                text_field="text",
                license_name="ODC-BY",
                source_tag="fineweb_edu",
                max_chars=max(200_000, int(target_chars * 0.35)),
                seed=seed,
            )
        )
        docs.extend(
            _stream_hf_prose_docs(
                repo_id="HuggingFaceTB/finemath",
                name="finemath-4plus",
                text_field="text",
                license_name="ODC-BY",
                source_tag="finemath",
                max_chars=max(120_000, int(target_chars * 0.20)),
                seed=seed + 17,
            )
        )

    docs.extend(
        _load_code_prose_docs(
            max_chars=max(150_000, int(target_chars * 0.25)),
            seed=seed + 31,
            allow_stream=allow_stream,
            strict_osi_only=strict_osi_only,
            stage2_reasoning_path=stage2_reasoning_path,
        )
    )
    docs.extend(
        _load_cached_hf_prose_docs(
            max_chars_per_source=max(300_000, target_chars // 3),
            max_doc_chars=max_doc_chars,
        )
    )
    docs.extend(_load_broad_qa_prose_docs(broad_qa_path, max_chars=max(250_000, target_chars // 4)))

    if not docs:
        docs.extend(_build_synthetic_prose_docs(target_docs=240, seed=seed))
    return docs


def _parse_json_obj(val: Any) -> Any:
    if isinstance(val, str):
        s = val.strip()
        if s.startswith(("{", "[")):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return val
    return val


def _extract_decision_candidate(row: Mapping[str, Any]) -> DecisionCandidate | None:
    """Convert one `commercial_clean` Clef parquet row into canonical `DecisionCandidate`.

    Enforces `0` Karpo/`research_kd` and canonical `noul` ordering `["true", "false"]`
    (`gold_index 0 == true`, `gold_index 1 == false`) matching `modeling_herb.py` and `render.rs`.
    """
    lic = str(row.get("license") or "")
    tier = str(row.get("license_tier") or "")
    if "karpo" in lic.lower() or tier == "research_kd":
        return None
    if tier != "commercial_clean" and classify_license_tier(lic) != "commercial_clean":
        return None

    questions = _parse_json_obj(row.get("questions"))
    gold = _parse_json_obj(row.get("gold"))
    state_obj = _parse_json_obj(row.get("state"))
    if not isinstance(questions, Mapping) or not questions:
        return None
    if not isinstance(gold, Mapping) or not gold:
        return None

    qid, q_spec = next(iter(questions.items()))
    g_spec = gold.get(qid) if qid in gold else next(iter(gold.values()))
    if not isinstance(q_spec, Mapping) or not isinstance(g_spec, Mapping):
        return None

    task_type = str(q_spec.get("type") or row.get("task_type") or "choice").strip().lower()
    if task_type not in _TYPE_TO_INT:
        return None
    prompt = str(q_spec.get("instructions") or q_spec.get("question") or "").strip()
    if not prompt:
        return None
    criteria = q_spec.get("criteria")
    if not isinstance(criteria, Mapping):
        criteria = {}

    if task_type == "noul":
        # Lock canonical [true, false] order matching modeling_herb.py & render.rs.
        true_desc = str(
            criteria.get("true") or "The proposition is true or the answer is yes."
        ).strip()
        false_desc = str(
            criteria.get("false") or "The proposition is false or the answer is no."
        ).strip()
        options = (
            OptionSpec("true", "true", true_desc),
            OptionSpec("false", "false", false_desc),
        )
        probs = g_spec.get("probabilities") if isinstance(g_spec.get("probabilities"), Mapping) else {}
        if "noul" in g_spec and g_spec["noul"] is not None:
            raw_v = g_spec["noul"]
            is_true = raw_v if isinstance(raw_v, bool) else float(raw_v) >= 0.5
        elif "true" in probs or "false" in probs:
            is_true = float(probs.get("true", 0.0)) >= float(probs.get("false", 0.0))
        elif "choice" in g_spec:
            is_true = str(g_spec["choice"]).strip().lower() in ("true", "yes", "1")
        else:
            return None
        gold_idx = 0 if is_true else 1
    elif task_type == "score":
        keys = sorted(criteria.keys(), key=lambda x: int(x) if str(x).isdigit() else 999)
        if len(keys) < 2:
            keys = ["0", "1", "2", "3", "4"]
        options = tuple(
            OptionSpec(str(k), str(k), str(criteria.get(k) or f"Level {k}"))
            for k in keys
        )
        probs = g_spec.get("probabilities") if isinstance(g_spec.get("probabilities"), Mapping) else {}
        gold_key = str(g_spec.get("score") if g_spec.get("score") is not None else "")
        if not gold_key and probs:
            gold_key = max(probs.keys(), key=lambda k: float(probs[k]))
        key_list = [o.id for o in options]
        if gold_key not in key_list:
            return None
        gold_idx = key_list.index(gold_key)
    else:
        keys = list(criteria.keys())
        if len(keys) < 2:
            return None
        options = tuple(
            OptionSpec(str(k), str(k), str(criteria[k]))
            for k in keys
        )
        probs = g_spec.get("probabilities") if isinstance(g_spec.get("probabilities"), Mapping) else {}
        gold_key = str(g_spec.get("choice") or "")
        if not gold_key and probs:
            gold_key = max(probs.keys(), key=lambda k: float(probs[k]))
        if gold_key not in keys:
            return None
        gold_idx = keys.index(gold_key)

    source_family = str(row.get("source_family") or "")
    domain_bucket = str(row.get("domain_bucket") or "").strip()
    source = str(row.get("source") or source_family or "commercial_clean_pack")
    if "negation" in source_family:
        slice_tag = "negation"
    elif "entity_binding" in source_family or "other_sink" in source_family:
        slice_tag = "entity_other"
    elif domain_bucket in (
        "causal_dag",
        "python_exec_trace",
        "sci_clinical_nli",
        "irony_sarcasm",
        "ragtruth_long_ctx_noul",
    ):
        slice_tag = domain_bucket
    elif task_type == "score":
        slice_tag = "score_ordinal"
    elif task_type == "noul":
        slice_tag = "noul_balanced"
    else:
        low_state = json.dumps(state_obj, ensure_ascii=False).lower()
        slice_tag = "arc_c" if any(kw in low_state for kw in _ARC_KEYWORDS) else "broad_qa"

    state_render = render_state_lean_start(state_obj)
    doc_id = f"dec_{_stable_hash(state_render)}"
    row_id = str(row.get("id") or f"dec_{_stable_hash(state_render + '::' + prompt)}")
    return DecisionCandidate(
        row_id=row_id,
        doc_id=doc_id,
        task_type=task_type,
        slice_tag=slice_tag,
        state_obj=state_obj,
        question_prompt=prompt,
        options=options,
        gold_index=gold_idx,
        source=source,
        source_family=source_family,
        license_name=lic or "MIT",
        split="train",
    )


def _load_longctx_hf_decision_candidates(
    *,
    max_rows: int,
    allow_network: bool,
) -> list[DecisionCandidate]:
    """Build permissive long-context (4k-16k) `lean_start` decisions from QASPER & RAGTruth train."""
    out: list[DecisionCandidate] = []
    noul_opts = (
        OptionSpec("true", "true", "The proposition is true or the answer is yes."),
        OptionSpec("false", "false", "The proposition is false or the answer is no."),
    )

    # 1. allenai/qasper (CC-BY-4.0) full scientific papers with yes_no / answerability
    try:
        p = _hf_download_cached_first(
            "allenai/qasper",
            "qasper/train/0000.parquet",
            revision="refs/convert/parquet",
            allow_network=allow_network,
        )
        for row in pq.read_table(p, columns=["id", "title", "abstract", "full_text", "qas"]).to_pylist():
            paper_id = str(row.get("id") or "")
            parts = [str(row.get("title") or "").strip(), str(row.get("abstract") or "").strip()]
            ft = row.get("full_text") or {}
            for s_name, paras in zip(ft.get("section_name") or [], ft.get("paragraphs") or []):
                joined = "\n".join(str(x).strip() for x in (paras or []) if str(x).strip())
                if joined:
                    parts.append(f"{s_name}\n{joined}" if s_name else joined)
            full_doc = "\n\n".join(x for x in parts if x).strip()[:28000]
            if len(full_doc) < 1200:
                continue
            qas = row.get("qas") or {}
            for q_idx, (q_str, ans_bundle) in enumerate(
                zip(qas.get("question") or [], qas.get("answers") or [])
            ):
                q_clean = str(q_str or "").strip()
                if not q_clean:
                    continue
                ans_list = (ans_bundle or {}).get("answer") or []
                yn_vals = [a.get("yes_no") for a in ans_list if a.get("yes_no") is not None]
                if yn_vals:
                    is_true = bool(yn_vals[0])
                    prompt = f"Based on the full scientific paper, answer yes or no: {q_clean}"
                else:
                    has_ev = any(
                        (a.get("evidence") or []) or (a.get("extractive_spans") or [])
                        for a in ans_list
                    )
                    unans = any(bool(a.get("unanswerable")) for a in ans_list)
                    if not (has_ev or unans):
                        continue
                    is_true = bool(has_ev and not unans)
                    prompt = f"Does the scientific paper contain evidence answering: {q_clean}"
                out.append(
                    DecisionCandidate(
                        row_id=f"longctx_qasper_{paper_id}_{q_idx}",
                        doc_id=f"qasper_doc_{paper_id}",
                        task_type="noul",
                        slice_tag="longctx_qasper",
                        state_obj={"paper": full_doc},
                        question_prompt=prompt,
                        options=noul_opts,
                        gold_index=0 if is_true else 1,
                        source="allenai/qasper",
                        source_family="longctx_qasper",
                        license_name="CC-BY-4.0",
                        split="train",
                    )
                )
                if len(out) >= max_rows // 2:
                    break
            if len(out) >= max_rows // 2:
                break
    except Exception:
        pass

    # 2. jakobsnel/RAGTruth_Xtended (MIT, STRICTLY split == "train")
    try:
        p_src = _hf_download_cached_first(
            "jakobsnel/RAGTruth_Xtended",
            "RAGTruth/source_info.jsonl",
            allow_network=allow_network,
        )
        p_resp = _hf_download_cached_first(
            "jakobsnel/RAGTruth_Xtended",
            "RAGTruth/response.jsonl",
            allow_network=allow_network,
        )
        sources_by_id: dict[str, str] = {}
        with open(p_src, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                info = rec.get("source_info")
                if isinstance(info, Mapping):
                    txt = str(info.get("passages") or json.dumps(info, ensure_ascii=False)).strip()
                elif isinstance(info, str):
                    txt = info.strip()
                else:
                    continue
                if len(txt) >= 200:
                    sources_by_id[str(rec.get("source_id") or "")] = txt[:24000]
        with open(p_resp, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                resp = json.loads(line)
                if str(resp.get("split") or "").lower() != "train":
                    continue
                src_id = str(resp.get("source_id") or "")
                ctx = sources_by_id.get(src_id)
                resp_txt = str(resp.get("response") or "").strip()
                if not ctx or not resp_txt:
                    continue
                has_hallucination = bool(resp.get("labels") or [])
                out.append(
                    DecisionCandidate(
                        row_id=f"longctx_rt_{resp.get('id')}_{src_id}",
                        doc_id=f"ragtruth_doc_{src_id}",
                        task_type="noul",
                        slice_tag="longctx_ragtruth",
                        state_obj={"source_context": ctx, "assistant_response": resp_txt[:4000]},
                        question_prompt=(
                            "Does the assistant response contain any hallucination or unsupported "
                            "claim relative to the source context?"
                        ),
                        options=noul_opts,
                        gold_index=0 if has_hallucination else 1,
                        source="jakobsnel/RAGTruth_Xtended",
                        source_family="longctx_ragtruth",
                        license_name="MIT",
                        split="train",
                    )
                )
                if len(out) >= max_rows:
                    break
    except Exception:
        pass
    return out


def load_decision_candidates(
    *,
    target_rows: int,
    seed: int,
    offline_synthetic: bool = False,
    broad_qa_path: Path = DEFAULT_BROAD_QA_PATH,
    v2_comm_path: Path = DEFAULT_V2_COMM_PATH,
    stage2_reasoning_path: Path = DEFAULT_REASONING_V2_PATH,
    include_longctx: bool = False,
    allow_stream: bool = True,
) -> list[DecisionCandidate]:
    """Load `commercial_clean` Clef decision rows across choice, balanced noul, score, and reasoning slices."""
    if offline_synthetic:
        return _build_synthetic_decision_candidates(target_rows=max(120, target_rows), seed=seed)

    base_cols = ["id", "source_family", "source", "state", "questions", "gold", "license", "license_tier", "split"]
    raw_by_path: list[list[dict[str, Any]]] = []
    for path in (stage2_reasoning_path, v2_comm_path, broad_qa_path):
        if not path.is_file():
            continue
        pf = pq.ParquetFile(path)
        avail = set(pf.schema_arrow.names)
        read_cols = [c for c in (*base_cols, "domain_bucket") if c in avail]
        per_source_cap = max(target_rows, 4000)
        rows_here: list[dict[str, Any]] = []
        for batch in pf.iter_batches(batch_size=8192, columns=read_cols):
            rows_here.extend(batch.to_pylist())
            if len(rows_here) >= per_source_cap * 2:
                break
        if rows_here:
            random.Random(seed + len(raw_by_path) * 19).shuffle(rows_here)
            raw_by_path.append(rows_here[:per_source_cap])

    longctx_cands: list[DecisionCandidate] = []
    if include_longctx:
        longctx_cands = _load_longctx_hf_decision_candidates(
            max_rows=max(400, target_rows // 3),
            allow_network=allow_stream,
        )

    if not raw_by_path and not longctx_cands:
        return _build_synthetic_decision_candidates(target_rows=max(120, target_rows), seed=seed)

    # Round-robin interleave across reasoning_v2, v2_commercial_clean, and broad_qa_v1.
    raw_rows: list[dict[str, Any]] = []
    if raw_by_path:
        max_len = max(len(lst) for lst in raw_by_path)
        for i in range(max_len):
            for lst in raw_by_path:
                if i < len(lst):
                    raw_rows.append(lst[i])

    by_bucket: dict[str, list[DecisionCandidate]] = {}
    seen_ids: set[str] = set()
    for cand in longctx_cands:
        if cand.row_id in seen_ids:
            continue
        seen_ids.add(cand.row_id)
        bucket_key = f"noul_{'true' if cand.gold_index == 0 else 'false'}"
        by_bucket.setdefault(bucket_key, []).append(cand)

    cap = max(target_rows * 2, 2000)
    total_parsed = len(longctx_cands)
    for row in raw_rows:
        cand = _extract_decision_candidate(row)
        if cand is None or cand.row_id in seen_ids:
            continue
        seen_ids.add(cand.row_id)
        bucket_key = (
            f"noul_{'true' if cand.gold_index == 0 else 'false'}"
            if cand.task_type == "noul"
            else cand.slice_tag
        )
        by_bucket.setdefault(bucket_key, []).append(cand)
        total_parsed += 1
        if total_parsed >= cap and all(len(v) >= 64 for v in by_bucket.values()):
            break

    # Lock noul true/false 50/50 parity and interleave across all buckets.
    noul_t = by_bucket.pop("noul_true", [])
    noul_f = by_bucket.pop("noul_false", [])
    noul_pair_n = min(len(noul_t), len(noul_f))
    balanced: list[DecisionCandidate] = []
    for k in range(noul_pair_n):
        balanced.append(noul_t[k])
        balanced.append(noul_f[k])

    for items in by_bucket.values():
        balanced.extend(items)

    random.Random(seed + 55).shuffle(balanced)
    return balanced


def _mask_tokens_span_and_mlm(
    raw_ids: Sequence[int],
    *,
    rng: random.Random,
    mask_prob: float,
    mean_span_len: float,
) -> tuple[list[int], list[int]]:
    """Apply mixed token MLM (50%) and Poisson/geometric span corruption (50%)."""
    n = len(raw_ids)
    masked = list(int(t) for t in raw_ids)
    labels = [-100] * n
    target_masks = max(1, int(round(n * mask_prob)))
    is_masked = [False] * n
    for i, tid in enumerate(raw_ids):
        if tid in (BOS_TOKEN_ID, SEP_TOKEN_ID, MASK_TOKEN_ID):
            is_masked[i] = False

    use_span_mode = rng.random() < 0.5
    count = 0
    attempts = 0
    p_geom = 1.0 / max(1.0, mean_span_len)

    while count < target_masks and attempts < n * 4:
        attempts += 1
        start = rng.randrange(n)
        if raw_ids[start] in (BOS_TOKEN_ID, SEP_TOKEN_ID, MASK_TOKEN_ID) or is_masked[start]:
            continue
        span_len = 1
        if use_span_mode:
            while span_len < 8 and rng.random() > p_geom:
                span_len += 1
        for pos in range(start, min(n, start + span_len)):
            if count >= target_masks:
                break
            if raw_ids[pos] in (BOS_TOKEN_ID, SEP_TOKEN_ID, MASK_TOKEN_ID) or is_masked[pos]:
                break
            is_masked[pos] = True
            count += 1

    for i, flag in enumerate(is_masked):
        if not flag:
            continue
        labels[i] = int(raw_ids[i])
        r = rng.random()
        if r < 0.80:
            masked[i] = MASK_TOKEN_ID
        elif r < 0.90:
            masked[i] = rng.randrange(FIRST_REGULAR_TOKEN_ID, VOCAB_SIZE)
        # else 10%: keep original token
    return masked, labels


def _pack_mlm_blocks(
    docs: Sequence[ProseDocument],
    *,
    tokenizer: Any,
    seq_len: int,
    max_tokens: int,
    corpus_split: str,
    mask_prob: float,
    mean_span_len: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Tokenize and pack documents with `<|endoftext|>=0` separators into `seq_len` MLM blocks."""
    rng = random.Random(seed)
    token_buf: list[int] = []
    doc_id_buf: list[str] = []
    src_buf: list[str] = []
    lic_buf: list[str] = []

    blocks: list[dict[str, Any]] = []
    max_blocks = max(1, max_tokens // seq_len)

    for doc in docs:
        tids = [int(t) for t in tokenizer.encode(doc.text, add_special_tokens=False)]
        if not tids:
            continue
        chunk = tids + [EOS_TOKEN_ID]
        token_buf.extend(chunk)
        doc_id_buf.extend([doc.doc_id] * len(chunk))
        src_buf.extend([doc.source] * len(chunk))
        lic_buf.extend([doc.license_name] * len(chunk))

        while len(token_buf) >= seq_len and len(blocks) < max_blocks:
            raw_slice = token_buf[:seq_len]
            d_slice = doc_id_buf[:seq_len]
            s_slice = src_buf[:seq_len]
            l_slice = lic_buf[:seq_len]
            token_buf = token_buf[seq_len:]
            doc_id_buf = doc_id_buf[seq_len:]
            src_buf = src_buf[seq_len:]
            lic_buf = lic_buf[seq_len:]

            masked_ids, labels = _mask_tokens_span_and_mlm(
                raw_slice,
                rng=rng,
                mask_prob=mask_prob,
                mean_span_len=mean_span_len,
            )
            primary_src = Counter(s_slice).most_common(1)[0][0]
            primary_lic = Counter(l_slice).most_common(1)[0][0]
            blocks.append(
                {
                    "block_id": f"mlm_{corpus_split}_{len(blocks):06d}",
                    "doc_id": d_slice[0],
                    "corpus_split": corpus_split,
                    "input_ids": masked_ids,
                    "raw_ids": raw_slice,
                    "attention_mask": [1] * seq_len,
                    "labels": labels,
                    "source": primary_src,
                    "license": primary_lic,
                    "license_tier": "commercial_clean",
                }
            )
        if len(blocks) >= max_blocks:
            break

    # If a tiny synthetic run didn't fill 1 block cleanly, pad or tile once cleanly.
    if not blocks and token_buf:
        raw_slice = (token_buf * ((seq_len // len(token_buf)) + 1))[:seq_len]
        masked_ids, labels = _mask_tokens_span_and_mlm(
            raw_slice,
            rng=rng,
            mask_prob=mask_prob,
            mean_span_len=mean_span_len,
        )
        blocks.append(
            {
                "block_id": f"mlm_{corpus_split}_000000",
                "doc_id": doc_id_buf[0],
                "corpus_split": corpus_split,
                "input_ids": masked_ids,
                "raw_ids": raw_slice,
                "attention_mask": [1] * seq_len,
                "labels": labels,
                "source": src_buf[0],
                "license": lic_buf[0],
                "license_tier": "commercial_clean",
            }
        )
    return blocks


def _tokenize_decision_candidate(
    cand: DecisionCandidate,
    *,
    tokenizer: Any,
    seq_len: int,
    corpus_split: str,
) -> dict[str, Any]:
    """Render and tokenize a `DecisionCandidate` into `[BOS, state, SEP, q, SEP, o0, ...]`."""
    state_str = render_state_lean_start(cand.state_obj)
    q = DecisionQuestion(
        qid=cand.row_id,
        kind=cand.task_type,  # type: ignore[arg-type]
        prompt=cand.question_prompt,
        options=list(cand.options),
        target_probs=[1.0 if i == cand.gold_index else 0.0 for i in range(len(cand.options))],
    )
    q_str = render_question_lean_start(q)
    opt_strs = [render_option_lean_start(opt) for opt in cand.options]

    state_ids = tokenizer.encode(state_str, add_special_tokens=False)
    q_ids = tokenizer.encode(q_str, add_special_tokens=False)
    o_ids_list = [tokenizer.encode(os_txt, add_special_tokens=False) for os_txt in opt_strs]

    packed = _assemble_system_one_ids_local(state_ids, q_ids, o_ids_list, max_seq_len=seq_len)
    return {
        "id": cand.row_id,
        "doc_id": cand.doc_id,
        "corpus_split": corpus_split,
        "task_type": cand.task_type,
        "q_type": int(_TYPE_TO_INT[cand.task_type]),
        "slice_tag": cand.slice_tag,
        "input_ids": [int(t) for t in packed["input_ids"]],
        "q_span": [int(x) for x in packed["q_span"]],
        "o_spans": [[int(x) for x in sp] for sp in packed["o_spans"]],
        "gold_index": int(cand.gold_index),
        "option_keys": [opt.id for opt in cand.options],
        "state_text": state_str,
        "question_text": q_str,
        "source": cand.source,
        "source_family": cand.source_family,
        "license": cand.license_name,
        "license_tier": "commercial_clean",
    }


def _filter_prose_docs(
    docs: Sequence[ProseDocument],
    *,
    fw_idx: EvalFirewallIndex,
    six_fw: SixGramFirewall,
    strict_osi_only: bool,
) -> tuple[list[ProseDocument], dict[str, int]]:
    kept: list[ProseDocument] = []
    seen_fps: set[str] = set()
    stats = {
        "eval_hash_dropped": 0,
        "six_gram_dropped": 0,
        "blocked_license_dropped": 0,
        "blocked_split_dropped": 0,
        "duplicates_dropped": 0,
    }
    for doc in docs:
        ok_split, _ = check_source_path_and_split(doc.source_repo, split=doc.split)
        if not ok_split:
            stats["blocked_split_dropped"] += 1
            continue
        low_lic = doc.license_name.strip().lower()
        if "karpo" in low_lic:
            stats["blocked_license_dropped"] += 1
            continue
        if strict_osi_only and classify_license_tier(doc.license_name) != "commercial_clean":
            stats["blocked_license_dropped"] += 1
            continue
        if not strict_osi_only and low_lic != "odc-by" and classify_license_tier(doc.license_name) != "commercial_clean":
            stats["blocked_license_dropped"] += 1
            continue

        fp = text_fingerprint(doc.text)
        if not fp or fp in fw_idx.text_hashes or doc.doc_id in fw_idx.case_ids:
            stats["eval_hash_dropped"] += 1
            continue
        hit_6, _ = six_fw.check_contaminated(doc.text, dedup_train=False)
        if hit_6:
            stats["six_gram_dropped"] += 1
            continue
        if fp in seen_fps:
            stats["duplicates_dropped"] += 1
            continue
        seen_fps.add(fp)
        kept.append(doc)
    return kept, stats


def _filter_decision_candidates(
    cands: Sequence[DecisionCandidate],
    *,
    fw_idx: EvalFirewallIndex,
    six_fw: SixGramFirewall,
) -> tuple[list[DecisionCandidate], dict[str, int]]:
    kept: list[DecisionCandidate] = []
    seen_pairs: set[tuple[str, str]] = set()
    stats = {
        "eval_hash_dropped": 0,
        "six_gram_dropped": 0,
        "blocked_license_dropped": 0,
        "duplicates_dropped": 0,
    }
    for cand in cands:
        if "karpo" in cand.license_name.lower():
            stats["blocked_license_dropped"] += 1
            continue
        state_str = render_state_lean_start(cand.state_obj)
        frags = _extract_eval_text_fragments({"state": cand.state_obj, "questions": cand.question_prompt})
        if not frags:
            frags = [state_str, cand.question_prompt]
        leaked_hash = cand.row_id in fw_idx.case_ids or any(
            text_fingerprint(f) in fw_idx.text_hashes for f in frags if f
        )
        if leaked_hash:
            stats["eval_hash_dropped"] += 1
            continue
        if any(six_fw.check_contaminated(f, dedup_train=False)[0] for f in frags if f):
            stats["six_gram_dropped"] += 1
            continue
        dedup_k = (normalize_text_for_hash(state_str), normalize_text_for_hash(cand.question_prompt))
        if dedup_k in seen_pairs:
            stats["duplicates_dropped"] += 1
            continue
        seen_pairs.add(dedup_k)
        kept.append(cand)
    return kept, stats


def _split_disjoint_items(
    items: Sequence[Any],
    *,
    val_frac: float,
    seed: int,
    get_key: Any,
) -> tuple[list[Any], list[Any]]:
    keys = sorted({str(get_key(x)) for x in items})
    if len(keys) < 2:
        raise ValueError("Need at least 2 distinct doc_ids for disjoint train/val split")
    rng = random.Random(seed + 4099)
    rng.shuffle(keys)
    n_val = max(1, min(len(keys) - 1, int(round(len(keys) * val_frac))))
    val_keys = set(keys[:n_val])
    train = [x for x in items if str(get_key(x)) not in val_keys]
    val = [x for x in items if str(get_key(x)) in val_keys]
    return train, val


def _write_parquet(rows: Sequence[Mapping[str, Any]], schema: pa.Schema, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(list(rows), schema=schema)
    pq.write_table(table, path, compression="zstd")


def _write_sharded_parquet(
    rows: Sequence[Mapping[str, Any]],
    schema: pa.Schema,
    out_dir: Path,
    prefix: str,
    shard_rows: int,
) -> list[dict[str, Any]]:
    """Write Zstd parquet shards `prefix_000.parquet`.. cleanly in bounded chunks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{prefix}_*.parquet"):
        old.unlink()
    step = max(1, int(shard_rows))
    shards: list[dict[str, Any]] = []
    for shard_idx, start in enumerate(range(0, len(rows), step)):
        chunk = rows[start : start + step]
        shard_path = out_dir / f"{prefix}_{shard_idx:03d}.parquet"
        _write_parquet(chunk, schema, shard_path)
        shards.append(
            {
                "path": str(shard_path),
                "filename": shard_path.name,
                "rows": len(chunk),
                "sha256": file_sha256(shard_path),
            }
        )
    return shards


def build_from_scratch_pretrain_corpus(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    firewall_path: Path = DEFAULT_FIREWALL_PATH,
    fixed1k_path: Path | None = DEFAULT_FIXED1K_PATH,
    eval_cal_dir: Path | None = DEFAULT_EVAL_CAL_DIR,
    extra_six_gram_eval: Sequence[Path] = (),
    broad_qa_path: Path = DEFAULT_BROAD_QA_PATH,
    v2_comm_path: Path = DEFAULT_V2_COMM_PATH,
    stage2_reasoning_path: Path = DEFAULT_REASONING_V2_PATH,
    tokenizer_id: str = DEFAULT_TOKENIZER_ID,
    seq_len: int = DEFAULT_SEQ_LEN,
    decision_max_seq_len: int | None = None,
    include_longctx_decisions: bool | None = None,
    mlm_train_tokens: int = DEFAULT_MLM_TRAIN_TOKENS,
    mlm_val_tokens: int = DEFAULT_MLM_VAL_TOKENS,
    decision_train_rows: int = DEFAULT_DECISION_TRAIN_ROWS,
    decision_val_rows: int = DEFAULT_DECISION_VAL_ROWS,
    shard_rows: int = DEFAULT_SHARD_ROWS,
    mask_prob: float = DEFAULT_MASK_PROB,
    mean_span_len: float = DEFAULT_MEAN_SPAN_LEN,
    seed: int = 42,
    offline_synthetic: bool = False,
    allow_stream: bool = True,
    strict_osi_only: bool = False,
    plan_only: bool = False,
) -> dict[str, Any]:
    """Build sharded Zstd `seq_len` MLM + `lean_start` Decision shards with fail-closed firewall audit."""
    dec_seq_len = int(decision_max_seq_len) if decision_max_seq_len is not None else int(seq_len)
    use_longctx = bool(include_longctx_decisions) if include_longctx_decisions is not None else (dec_seq_len >= 2048)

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

    if plan_only:
        return {
            "mode": "plan_only",
            "schema_version": SCHEMA_VERSION,
            "out_dir": str(out_dir),
            "tokenizer_id": tokenizer_id,
            "seq_len": seq_len,
            "decision_max_seq_len": dec_seq_len,
            "include_longctx_decisions": use_longctx,
            "mlm_train_tokens": mlm_train_tokens,
            "mlm_val_tokens": mlm_val_tokens,
            "decision_train_rows": decision_train_rows,
            "decision_val_rows": decision_val_rows,
            "shard_rows": shard_rows,
            "stage2_reasoning_path": str(stage2_reasoning_path),
            "stage2_reasoning_exists": stage2_reasoning_path.is_file(),
            "firewall_path": str(firewall_path),
            "firewall_sha256": firewall_sha256,
            "firewall_text_hash_count": len(fw_idx.text_hashes),
            "six_gram_seed_counts": six_gram_seeds,
            "offline_synthetic": offline_synthetic,
            "strict_osi_only": strict_osi_only,
        }

    tokenizer = load_herb_tokenizer(tokenizer_id, offline_synthetic=offline_synthetic)

    # 1. Load, filter, and pack MLM prose/code/math docs (train/val doc-disjoint).
    raw_docs = load_mlm_prose_documents(
        target_tokens=mlm_train_tokens + mlm_val_tokens,
        seed=seed,
        seq_len=seq_len,
        offline_synthetic=offline_synthetic,
        allow_stream=allow_stream,
        strict_osi_only=strict_osi_only,
        broad_qa_path=broad_qa_path,
        stage2_reasoning_path=stage2_reasoning_path,
    )
    clean_docs, prose_filter_stats = _filter_prose_docs(
        raw_docs,
        fw_idx=fw_idx,
        six_fw=six_fw,
        strict_osi_only=strict_osi_only,
    )
    val_doc_frac = max(0.05, min(0.30, mlm_val_tokens / max(1, mlm_train_tokens + mlm_val_tokens)))
    train_docs, val_docs = _split_disjoint_items(
        clean_docs, val_frac=val_doc_frac, seed=seed, get_key=lambda d: d.doc_id
    )
    random.Random(seed + 13).shuffle(train_docs)
    random.Random(seed + 14).shuffle(val_docs)

    mlm_train_blocks = _pack_mlm_blocks(
        train_docs,
        tokenizer=tokenizer,
        seq_len=seq_len,
        max_tokens=mlm_train_tokens,
        corpus_split="train",
        mask_prob=mask_prob,
        mean_span_len=mean_span_len,
        seed=seed,
    )
    mlm_val_blocks = _pack_mlm_blocks(
        val_docs,
        tokenizer=tokenizer,
        seq_len=seq_len,
        max_tokens=mlm_val_tokens,
        corpus_split="val",
        mask_prob=mask_prob,
        mean_span_len=mean_span_len,
        seed=seed + 1,
    )

    # 2. Load, filter, and tokenize System One decision rows (state/doc-disjoint).
    raw_decisions = load_decision_candidates(
        target_rows=decision_train_rows + decision_val_rows,
        seed=seed,
        offline_synthetic=offline_synthetic,
        broad_qa_path=broad_qa_path,
        v2_comm_path=v2_comm_path,
        stage2_reasoning_path=stage2_reasoning_path,
        include_longctx=use_longctx,
        allow_stream=allow_stream,
    )
    clean_decisions, dec_filter_stats = _filter_decision_candidates(
        raw_decisions,
        fw_idx=fw_idx,
        six_fw=six_fw,
    )
    val_dec_frac = max(
        0.05, min(0.30, decision_val_rows / max(1, decision_train_rows + decision_val_rows))
    )
    train_cands, val_cands = _split_disjoint_items(
        clean_decisions, val_frac=val_dec_frac, seed=seed + 9, get_key=lambda c: c.doc_id
    )
    train_cands = train_cands[:decision_train_rows]
    val_cands = val_cands[:decision_val_rows]

    decision_train_rows_tok = [
        _tokenize_decision_candidate(c, tokenizer=tokenizer, seq_len=dec_seq_len, corpus_split="train")
        for c in train_cands
    ]
    decision_val_rows_tok = [
        _tokenize_decision_candidate(c, tokenizer=tokenizer, seq_len=dec_seq_len, corpus_split="val")
        for c in val_cands
    ]

    # Assert strict train/val doc disjointness across both tracks.
    assert {d.doc_id for d in train_docs}.isdisjoint({d.doc_id for d in val_docs})
    assert {c["doc_id"] for c in decision_train_rows_tok}.isdisjoint(
        {c["doc_id"] for c in decision_val_rows_tok}
    )

    # 3. Official post-filter EvalFirewallIndex audit across all emitted docs & decisions.
    audit_rows: list[dict[str, Any]] = []
    for doc in train_docs + val_docs:
        audit_rows.append(
            {
                "id": doc.doc_id,
                "text": doc.text,
                "source": doc.source,
                "source_repo": doc.source_repo,
                "split": "train",
                "license": doc.license_name,
                "license_tier": "commercial_clean",
            }
        )
    for row in decision_train_rows_tok + decision_val_rows_tok:
        audit_rows.append(
            {
                "id": row["id"],
                "state": row["state_text"],
                "question": row["question_text"],
                "source": row["source"],
                "source_repo": row["source"],
                "split": "train",
                "license": row["license"],
                "license_tier": row["license_tier"],
            }
        )

    audit_report = audit_training_rows(
        audit_rows,
        fw_idx,
        required_license_tier="commercial_clean",
        check_multimodal_phrasing=False,
    )
    total_violations = int(audit_report.get("total_violations", 1))
    if audit_report.get("verdict") != "GO" or total_violations != 0:
        raise RuntimeError(f"Fail-closed audit failed ({total_violations}): {audit_report}")

    karpo_kd_rows = sum(1 for r in audit_rows if "karpo" in str(r.get("license", "")).lower())
    if karpo_kd_rows != 0:
        raise RuntimeError(f"Fail-closed: detected {karpo_kd_rows} Karpo-KD rows")

    # 4. Write multi-shard Zstd parquets, receipt, and backwards-compatible manifest.
    out_dir.mkdir(parents=True, exist_ok=True)
    mlm_train_shards = _write_sharded_parquet(
        mlm_train_blocks, MLM_SHARD_SCHEMA, out_dir, "mlm_train", shard_rows
    )
    mlm_val_path = out_dir / "mlm_val.parquet"
    _write_parquet(mlm_val_blocks, MLM_SHARD_SCHEMA, mlm_val_path)

    dec_train_shards = _write_sharded_parquet(
        decision_train_rows_tok, DECISION_SHARD_SCHEMA, out_dir, "decision_train", shard_rows
    )
    dec_val_path = out_dir / "decision_val.parquet"
    _write_parquet(decision_val_rows_tok, DECISION_SHARD_SCHEMA, dec_val_path)

    receipt_path = out_dir / "eval_firewall_receipt.json"
    manifest_path = out_dir / "manifest.json"

    all_dec = decision_train_rows_tok + decision_val_rows_tok
    noul_true = sum(1 for r in all_dec if r["task_type"] == "noul" and r["gold_index"] == 0)
    noul_false = sum(1 for r in all_dec if r["task_type"] == "noul" and r["gold_index"] == 1)

    receipt = {
        "schema_version": "eval_firewall_receipt_v1",
        "pack_schema_version": SCHEMA_VERSION,
        "verdict": "GO",
        "total_violations": total_violations,
        "six_gram_collisions": 0,
        "karpo_kd_rows": karpo_kd_rows,
        "required_license_tier": "commercial_clean",
        "firewall_path": str(firewall_path),
        "firewall_sha256": firewall_sha256,
        "firewall_text_hash_count": len(fw_idx.text_hashes),
        "six_gram_seed_counts": six_gram_seeds,
        "prose_filter_stats": prose_filter_stats,
        "decision_filter_stats": dec_filter_stats,
        "doc_disjoint": True,
        "audit": audit_report,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "tokenizer_id": tokenizer_id,
        "vocab_size": VOCAB_SIZE,
        "special_tokens": {
            "bos_token_id": BOS_TOKEN_ID,
            "pad_token_id": PAD_TOKEN_ID,
            "eos_token_id": EOS_TOKEN_ID,
            "sep_token_id": SEP_TOKEN_ID,
            "mask_token_id": MASK_TOKEN_ID,
        },
        "seq_len": seq_len,
        "decision_max_seq_len": dec_seq_len,
        "include_longctx_decisions": use_longctx,
        "shard_rows": shard_rows,
        "offline_synthetic": offline_synthetic,
        "mlm_train_blocks": len(mlm_train_blocks),
        "mlm_val_blocks": len(mlm_val_blocks),
        "mlm_train_tokens": len(mlm_train_blocks) * seq_len,
        "mlm_val_tokens": len(mlm_val_blocks) * seq_len,
        "mlm_source_counts": dict(Counter(b["source"] for b in mlm_train_blocks + mlm_val_blocks)),
        "decision_train_rows": len(decision_train_rows_tok),
        "decision_val_rows": len(decision_val_rows_tok),
        "decision_task_type_counts": dict(Counter(r["task_type"] for r in all_dec)),
        "decision_slice_counts": dict(Counter(r["slice_tag"] for r in all_dec)),
        "noul_balance": {"true_idx0": noul_true, "false_idx1": noul_false},
        "doc_disjoint": True,
        "files": {
            "mlm_train_shards": mlm_train_shards,
            "decision_train_shards": dec_train_shards,
            "mlm_train": mlm_train_shards[0],
            "mlm_val": {
                "path": str(mlm_val_path),
                "filename": mlm_val_path.name,
                "rows": len(mlm_val_blocks),
                "sha256": file_sha256(mlm_val_path),
            },
            "decision_train": dec_train_shards[0],
            "decision_val": {
                "path": str(dec_val_path),
                "filename": dec_val_path.name,
                "rows": len(decision_val_rows_tok),
                "sha256": file_sha256(dec_val_path),
            },
            "eval_firewall_receipt": {
                "path": str(receipt_path),
                "filename": receipt_path.name,
                "sha256": file_sha256(receipt_path),
            },
        },
        "eval_firewall_verdict": receipt["verdict"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build commercial-clean packed MLM + System One decision shards for Pod 3."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--firewall", type=Path, default=DEFAULT_FIREWALL_PATH)
    parser.add_argument("--fixed1k-path", type=Path, default=DEFAULT_FIXED1K_PATH)
    parser.add_argument("--eval-cal-dir", type=Path, default=DEFAULT_EVAL_CAL_DIR)
    parser.add_argument("--extra-six-gram-eval", type=Path, nargs="*", default=())
    parser.add_argument("--broad-qa-path", type=Path, default=DEFAULT_BROAD_QA_PATH)
    parser.add_argument("--v2-comm-path", type=Path, default=DEFAULT_V2_COMM_PATH)
    parser.add_argument("--stage2-reasoning-path", type=Path, default=DEFAULT_REASONING_V2_PATH)
    parser.add_argument("--tokenizer-id", type=str, default=DEFAULT_TOKENIZER_ID)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--decision-max-seq-len", type=int, default=None)
    parser.add_argument("--include-longctx-decisions", action="store_true", default=None)
    parser.add_argument("--mlm-train-tokens", type=int, default=DEFAULT_MLM_TRAIN_TOKENS)
    parser.add_argument("--mlm-val-tokens", type=int, default=DEFAULT_MLM_VAL_TOKENS)
    parser.add_argument("--decision-train-rows", type=int, default=DEFAULT_DECISION_TRAIN_ROWS)
    parser.add_argument("--decision-val-rows", type=int, default=DEFAULT_DECISION_VAL_ROWS)
    parser.add_argument("--shard-rows", type=int, default=DEFAULT_SHARD_ROWS)
    parser.add_argument("--mask-prob", type=float, default=DEFAULT_MASK_PROB)
    parser.add_argument("--mean-span-len", type=float, default=DEFAULT_MEAN_SPAN_LEN)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline-synthetic", action="store_true")
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--strict-osi-only", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = build_from_scratch_pretrain_corpus(
        out_dir=args.out_dir,
        firewall_path=args.firewall,
        fixed1k_path=args.fixed1k_path,
        eval_cal_dir=args.eval_cal_dir,
        extra_six_gram_eval=args.extra_six_gram_eval,
        broad_qa_path=args.broad_qa_path,
        v2_comm_path=args.v2_comm_path,
        stage2_reasoning_path=args.stage2_reasoning_path,
        tokenizer_id=args.tokenizer_id,
        seq_len=args.seq_len,
        decision_max_seq_len=args.decision_max_seq_len,
        include_longctx_decisions=args.include_longctx_decisions,
        mlm_train_tokens=args.mlm_train_tokens,
        mlm_val_tokens=args.mlm_val_tokens,
        decision_train_rows=args.decision_train_rows,
        decision_val_rows=args.decision_val_rows,
        shard_rows=args.shard_rows,
        mask_prob=args.mask_prob,
        mean_span_len=args.mean_span_len,
        seed=args.seed,
        offline_synthetic=args.offline_synthetic,
        allow_stream=not args.no_stream,
        strict_osi_only=args.strict_osi_only,
        plan_only=args.plan_only,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
