"""Regression tests covering TestForge correctness review & handoff findings."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from testforge.core.types import DecisionConfig, DecisionQuestion, OptionSpec
from testforge.eval.native_di03_8gpu import (
    _build_clef_lean_item,
    _build_clef_lean_item_from_ids,
    _run_shard_worker,
    _tokenize_clef_question,
)
from testforge.modeling.decision_model import TypedDecisionModel
from testforge.modeling.sequence import build_dense_tree_mask_np, build_prefix_tree_sequence
from testforge.training.train_from_scratch import (
    TokenizedTreeItem,
    build_arg_parser,
    collate_tree_batch,
    parse_tern_parquet_row,
    pretokenize_examples,
    resolve_prepend_bos,
    resolve_sep_token_id,
    run_training,
)


class _WordTok:
    pad_token_id = 0
    sep_token_id = 2
    bos_token_id = 1
    eos_token_id = 3
    cls_token_id = 1
    mask_token_id = 4

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [10 + (sum(ord(c) for c in w) % 100) for w in str(text).split()]


class _NoSepTok(_WordTok):
    sep_token_id = None
    eos_token_id = None


def test_training_admission_quarantines_partial_or_incomplete_and_resolves_exact_ids_first() -> None:
    # 1) Explicit score_complete=False with partial probabilities must be quarantined (NOT turned into [1.0, 0.0]).
    row_incomplete = {
        "id": "r_inc",
        "state": "Ticket #101",
        "questions": {
            "q1": {
                "type": "choice",
                "instructions": "Pick one",
                "criteria": {"foo": "Foo option", "bar": "Bar option"},
            }
        },
        "gold": {
            "q1": {"score_complete": False, "probabilities": {"foo": 0.25}},
        },
    }
    adm, quar = parse_tern_parquet_row(row_incomplete)
    assert adm == []
    assert quar == 1

    # 2) Partial map without score_complete flag must also be quarantined (no silent 0.0 fill for missing options).
    row_partial = {
        "id": "r_part",
        "state": "Ticket #102",
        "questions": {
            "q1": {
                "type": "choice",
                "instructions": "Pick one",
                "criteria": {"foo": "Foo option", "bar": "Bar option"},
            }
        },
        "gold": {
            "q1": {"probabilities": {"foo": 0.25}},
        },
    }
    adm_p, quar_p = parse_tern_parquet_row(row_partial)
    assert adm_p == []
    assert quar_p == 1

    # 3) Complete map with legitimate 0.0 probabilities MUST remain eligible.
    row_complete_zero = {
        "id": "r_ok",
        "state": "Ticket #103",
        "questions": {
            "q1": {
                "type": "choice",
                "instructions": "Pick one",
                "criteria": {"foo": "Foo option", "bar": "Bar option", "baz": "Baz option"},
            }
        },
        "gold": {
            "q1": {"score_complete": True, "probabilities": {"foo": 0.7, "bar": 0.0, "baz": 0.3}},
        },
    }
    adm_ok, quar_ok = parse_tern_parquet_row(row_complete_zero)
    assert quar_ok == 0 and len(adm_ok) == 1
    assert np.allclose(adm_ok[0]["question"].target_probs, [0.7, 0.0, 0.3])

    # 4) Options with IDs ["z", "0"]: gold label "0" MUST select option index 1 ("0"), NOT positional index 0 ("z").
    row_id_collision = {
        "id": "r_id0",
        "state": "Numeric option ID collision test",
        "questions": {
            "q1": {
                "type": "choice",
                "instructions": "Which code?",
                "criteria": {"z": "Letter Z", "0": "Digit zero"},
            }
        },
        "gold": {
            "q1": {"label": "0"},
        },
    }
    adm_id, quar_id = parse_tern_parquet_row(row_id_collision)
    assert quar_id == 0 and len(adm_id) == 1
    assert [o.id for o in adm_id[0]["question"].options] == ["z", "0"]
    assert adm_id[0]["question"].target_probs == [0.0, 1.0]

    # 5) Options ["z", "0"] with partial map {"0": 0.8}: "0" belongs to option 1, so option 0 ("z") is missing -> quarantine!
    row_partial_collision = {
        **row_id_collision,
        "gold": {"q1": {"probabilities": {"0": 0.8}}},
    }
    adm_pc, quar_pc = parse_tern_parquet_row(row_partial_collision)
    assert adm_pc == []
    assert quar_pc == 1


@pytest.mark.parametrize("layout", ["state_first", "qo_first", "q_state_o"])
@pytest.mark.parametrize("allow_s2q", [False, True])
@pytest.mark.parametrize("use_no_sep", [False, True])
def test_native_di_matches_training_ids_spans_positions_and_masks_across_layouts(
    layout: str,
    allow_s2q: bool,
    use_no_sep: bool,
) -> None:
    tok = _NoSepTok() if use_no_sep else _WordTok()
    sep_id = resolve_sep_token_id(tok, "ultrabert")
    if use_no_sep:
        assert sep_id is None
    else:
        assert sep_id == 2

    state_obj = {"invoice": 418, "status": "paid", "method": "ach"}
    qspec = {
        "type": "choice",
        "instructions": "How was the invoice settled?",
        "criteria": {"ach": "ACH bank transfer", "card": "Credit card"},
    }
    row = {
        "id": "r1",
        "state": state_obj,
        "questions": {"q1": qspec},
        "gold": {"q1": {"label": "ach"}},
    }
    admitted, q_cnt = parse_tern_parquet_row(row, render_format="lean_start")
    assert q_cnt == 0 and len(admitted) == 1

    train_items, _ = pretokenize_examples(
        admitted,
        tok,
        max_seq_len=128,
        pad_token_id=tok.pad_token_id,
        sep_token_id=sep_id,
        bos_token_id=tok.bos_token_id,
        render_format="lean_start",
        layout=layout,
        prepend_bos=resolve_prepend_bos("ultrabert", "lean_start"),
    )
    eval_item, _ = _build_clef_lean_item(
        tok,
        state_obj,
        "q1",
        qspec,
        source_index=0,
        max_seq_len=128,
        pad_token_id=tok.pad_token_id,
        sep_token_id=sep_id,
        bos_token_id=tok.bos_token_id,
        prepend_bos=resolve_prepend_bos("ultrabert", "lean_start"),
        layout=layout,
        render_format="lean_start",
    )
    assert eval_item is not None
    t_seq = train_items[0].seq
    e_seq = eval_item.seq

    assert np.array_equal(t_seq.input_ids, e_seq.input_ids)
    assert np.array_equal(t_seq.logical_pos, e_seq.logical_pos)
    assert np.array_equal(t_seq.block_kind, e_seq.block_kind)
    assert t_seq.question_spans == e_seq.question_spans
    assert t_seq.option_spans == e_seq.option_spans

    t_mask = build_dense_tree_mask_np(t_seq, local_window_radius=128, allow_state_to_single_q=allow_s2q)
    e_mask = build_dense_tree_mask_np(e_seq, local_window_radius=128, allow_state_to_single_q=allow_s2q)
    assert np.array_equal(t_mask, e_mask)


def test_native_di_shard_worker_honors_layout_s2q_no_bf16_extra_orders_and_chunk_receipts(tmp_path: Path) -> None:
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    # Build tiny self-contained local HF checkpoint with layout="qo_first", allow_state_to_single_q=True, sequence="tree"
    vocab = {
        "[PAD]": 0,
        "[CLS]": 1,
        "[SEP]": 2,
        "[UNK]": 3,
        "invoice": 4,
        "paid": 5,
        "ach": 6,
        "card": 7,
        "method": 8,
        "bank": 9,
        "credit": 10,
        "how": 11,
    }
    tok_core = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok_core.pre_tokenizer = Whitespace()
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_core,
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        unk_token="[UNK]",
    )

    model_dir = tmp_path / "ckpt"
    bcfg = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=128,
    )
    bb = BertModel(bcfg).eval()
    dcfg = DecisionConfig(
        backbone_id=str(model_dir),
        model_type="bert",
        sequence="tree",
        layout="qo_first",
        head_type="hybrid_sab",
        head_width=16,
        sab_heads=2,
        sab_ffn=32,
        scalar_mix_stride=1,
        use_scalar_mix=True,
        allow_state_to_single_q=True,
        render_format="plain",
        max_seq_len=128,
        pad_multiple=16,
    )
    dm = TypedDecisionModel(bb, dcfg).eval()
    dm.save_pretrained(model_dir)
    hf_tok.save_pretrained(model_dir)

    shard_in = tmp_path / "shard_in.jsonl"
    shard_out = tmp_path / "shard_out.jsonl"
    sample_row = {
        "_evaluation": {"run_id": "row_001", "benchmark_id": "1"},
        "state": "invoice paid ach",
        "questions": {
            "q_method": {
                "type": "choice",
                "instructions": "how method",
                "criteria": {"ach": "bank", "card": "credit"},
            }
        },
    }
    shard_in.write_text(json.dumps(sample_row) + "\n", encoding="utf-8")

    # Stub minimal decision_index.runner.validate offline
    fake_runner = types.SimpleNamespace(validate=lambda qs, resp: None)
    fake_di_pkg = types.SimpleNamespace(runner=fake_runner)

    captured_bf16_flags: list[bool] = []
    captured_s2q_flags: list[bool] = []
    captured_layouts: list[str] = []

    orig_fwd = TypedDecisionModel.forward_tree_batch
    import testforge.training.train_from_scratch as tfs_mod
    import testforge.eval.native_di03_8gpu as ndi_mod

    orig_collate = tfs_mod.collate_tree_batch
    orig_build_ids = ndi_mod._build_clef_lean_item_from_ids

    def _spy_fwd(self, batch, *a, **kw):
        captured_bf16_flags.append(bool(kw.get("use_bf16_autocast", True)))
        return orig_fwd(self, batch, *a, **kw)

    def _spy_collate(items, *a, **kw):
        captured_s2q_flags.append(bool(kw.get("allow_state_to_single_q", False)))
        return orig_collate(items, *a, **kw)

    def _spy_build(*a, **kw):
        captured_layouts.append(str(kw.get("layout", "state_first")))
        return orig_build_ids(*a, **kw)

    args = types.SimpleNamespace(
        model_dir=str(model_dir),
        shard_jsonl=str(shard_in),
        out_jsonl=str(shard_out),
        eval_dir="",
        kit_dir="",
        attn_implementation="sdpa",
        batch_size=4,
        long_solo_threshold=4096,
        token_budget=4096,
        eval_chunk_rows=16,
        eval_max_batch=8,
        max_seq_len=128,
        no_bf16=True,
        orders=2,
        orders_margin=100.0,  # Force adaptive extra option order pass!
        cal_json="",
        quantize="none",
    )

    with (
        patch.dict(sys.modules, {"decision_index": fake_di_pkg, "decision_index.runner": fake_runner}),
        patch.object(TypedDecisionModel, "forward_tree_batch", _spy_fwd),
        patch.object(tfs_mod, "collate_tree_batch", _spy_collate),
        patch.object(ndi_mod, "_build_clef_lean_item_from_ids", _spy_build),
    ):
        _run_shard_worker(args)

    # Pass 0 + adaptive extra option order pass BOTH ran with layout="qo_first", allow_state_to_single_q=True, use_bf16_autocast=False!
    assert len(captured_layouts) == 2 and all(lay == "qo_first" for lay in captured_layouts)
    assert len(captured_s2q_flags) == 2 and all(flag is True for flag in captured_s2q_flags)
    assert len(captured_bf16_flags) == 2 and all(flag is False for flag in captured_bf16_flags)

    out_lines = [json.loads(line) for line in shard_out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(out_lines) == 1
    rec = out_lines[0]
    assert rec["status"] == "ok"
    assert rec["timing_granularity"] == "chunk"
    assert rec["per_request_timing_available"] is False
    assert rec["chunk_rows"] == 1
    assert rec["chunk_wall_ms"] >= 0.0
    assert rec["chunk_rows_per_sec"] > 0.0
    assert rec["total_wall_ms"] is None
    assert rec["http_wall_ms"] is None


def test_plain_omitted_instructions_and_empty_spans_in_padded_collator_and_forward() -> None:
    from transformers import BertConfig, BertModel

    tok = _WordTok()
    # 1) Omitted instructions through admission -> tokenization -> collation -> forward
    row = {
        "id": "r_no_instr",
        "state": {"ticket": "billing dispute on order 9"},
        "questions": {
            "route_queue": {
                "type": "choice",
                "instructions": None,
                "criteria": {"billing": "Billing team", "support": "General support"},
            }
        },
        "gold": {"route_queue": {"label": "billing"}},
    }
    admitted, quar = parse_tern_parquet_row(row, render_format="plain")
    assert quar == 0 and len(admitted) == 1
    assert admitted[0]["question"].prompt == "route_queue"

    items, _ = pretokenize_examples(
        admitted,
        tok,
        max_seq_len=128,
        pad_token_id=0,
        sep_token_id=2,
        bos_token_id=1,
        render_format="plain",
    )
    qs, qe = items[0].seq.question_spans[0]
    assert qe > qs  # non-empty question span from qid fallback

    # 2) Explicitly construct padded batch (L=64 > ul) with BOTH empty question span and empty option span
    seq_empty_with_sep = build_prefix_tree_sequence(
        state_ids=[10, 11, 12],
        question_ids_list=[[]],
        option_ids_nested=[[[], [20, 21]]],
        max_seq_len=64,
        pad_token_id=0,
        pad_multiple=1,
        sep_token_id=2,
    )
    seq_empty_no_sep = build_prefix_tree_sequence(
        state_ids=[10, 11, 12],
        question_ids_list=[[]],
        option_ids_nested=[[[], [20, 21]]],
        max_seq_len=64,
        pad_token_id=0,
        pad_multiple=1,
        sep_token_id=None,
    )
    empty_items = [
        TokenizedTreeItem(seq=seq_empty_with_sep, q_type=0, target_probs=[0.0, 1.0], state_truncated=False),
        TokenizedTreeItem(seq=seq_empty_no_sep, q_type=0, target_probs=[0.0, 1.0], state_truncated=False),
    ]
    batch = collate_tree_batch(
        empty_items,
        local_window_radius=None,
        pad_token_id=0,
        pad_multiple=64,  # Forces L=64 > ul!
        attention_mode="tree",
        device=torch.device("cpu"),
    )
    assert batch["input_ids"].shape[1] == 64
    assert "q_spans" not in batch  # fell back cleanly to boolean masks without IndexError!

    bcfg = BertConfig(
        vocab_size=128,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=128,
    )
    for head_type in ("hybrid_sab", "cosine"):
        dm = TypedDecisionModel(
            BertModel(bcfg).eval(),
            DecisionConfig(
                backbone_id="mock",
                model_type="bert",
                sequence="tree",
                head_type=head_type,  # type: ignore[arg-type]
                head_width=16,
                sab_heads=2,
                sab_ffn=32,
                scalar_mix_stride=1,
            ),
        ).eval()
        with torch.no_grad():
            z = dm.forward_tree_batch(batch, use_bf16_autocast=False)
        assert z.shape == (2, 2)
        assert torch.all(torch.isfinite(z))


def test_run_training_extra_val_packing_parity_and_unfitted_calibration_reporting(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
    import testforge.training.train_from_scratch as tfs_mod

    vocab = {
        "[PAD]": 0,
        "[CLS]": 1,
        "[SEP]": 2,
        "[UNK]": 3,
        "alpha": 4,
        "beta": 5,
        "ticket": 6,
        "billing": 7,
        "support": 8,
        "pick": 9,
        "queue": 10,
        "invoice": 11,
        "refund": 12,
    }
    tok_core = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok_core.pre_tokenizer = Whitespace()
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_core,
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        bos_token="[CLS]",
        unk_token="[UNK]",
    )

    bb_dir = tmp_path / "tiny_bb"
    bcfg = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=128,
    )
    BertModel(bcfg).save_pretrained(bb_dir)
    hf_tok.save_pretrained(bb_dir)

    rows = []
    for i in range(6):
        is_bill = i % 2 == 0
        rows.append(
            {
                "id": f"r{i}",
                "state": json.dumps({"ticket": "invoice refund" if is_bill else "alpha beta"}),
                "questions": json.dumps(
                    {
                        "q": {
                            "type": "choice",
                            "instructions": "pick queue",
                            "criteria": {"billing": "invoice refund", "support": "alpha beta"},
                        }
                    }
                ),
                "gold": json.dumps({"q": {"label": "billing" if is_bill else "support"}}),
            }
        )
    tr_pq = tmp_path / "train.parquet"
    va_pq = tmp_path / "val.parquet"
    pq.write_table(pa.Table.from_pylist(rows), tr_pq)
    pq.write_table(pa.Table.from_pylist(rows[:4]), va_pq)

    seen_pretok_ids: list[list[list[int]]] = []
    orig_pretok = tfs_mod.pretokenize_examples

    def _spy_pretok(*a, **kw):
        items, vis = orig_pretok(*a, **kw)
        seen_pretok_ids.append([it.seq.input_ids.tolist() for it in items])
        return items, vis

    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--backbone", str(bb_dir),
            "--train-parquet", str(tr_pq),
            "--val-parquet", str(va_pq),
            "--extra-val-parquet", f"same_val={va_pq}",
            "--out-dir", str(tmp_path / "out"),
            "--head", "hybrid_sab",
            "--head-width", "24",
            "--render-format", "plain",
            "--max-seq-len", "64",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--epochs", "1",
            "--max-steps", "2",
            "--frozen-warmup-steps", "0",
            "--cpu",
            "--no-wandb",
        ]
    )

    # Pretend model_type is ultrabert in resolve_prepend_bos so plain format requires BOS on BOTH val and extra-val!
    with (
        patch.object(tfs_mod, "resolve_prepend_bos", return_value=True),
        patch.object(tfs_mod, "pretokenize_examples", _spy_pretok),
    ):
        summary = run_training(args)

    # seen_pretok_ids: [0]=train, [1]=val, [2]=extra_val -> val and extra_val MUST pack identical token IDs with leading BOS!
    assert len(seen_pretok_ids) == 3
    assert seen_pretok_ids[1] == seen_pretok_ids[2]
    assert all(ids[0] == hf_tok.bos_token_id for ids in seen_pretok_ids[1])
    assert summary["final_val_ema"]["overall"] == summary["extra_val_ema"]["same_val"]["overall"]

    # Without --cal-parquet, trainer MUST report unfitted_identity (NEVER falsely claim validation_half_split!)
    assert summary["calibration_fit_source"] == "unfitted_identity"
    assert summary["calibration_fitted"] is False
    assert summary["calibration_thermometer"]["cal_a"] == [0.0, 0.0, 0.0]
    assert summary["calibration_thermometer"]["cal_b"] == [0.0, 0.0, 0.0]
