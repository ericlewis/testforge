"""Unit tests for Frozen Qwen4-35B-A3B Clef head, QSA hooks, lm_head bypass, & eval/train controls."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / "src"), str(_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_qwen4_clef_fixed1k import (  # noqa: E402
    build_arg_parser as build_eval_arg_parser,
    build_zero_shot_option_mapping,
    build_zero_shot_question_prompt,
    classify_fixed1k_row_buckets,
    compute_subquestion_calibration_metrics,
    evaluate_trained_fork_parity,
    measure_b200_clef_latency,
    predict_qwen4_clef_rows,
    predict_qwen4_clef_rows_detailed,
    run_herb_pro_v2_no_training_gate,
    run_qwen4_clef_packing_comparison,
    score_zero_shot_1tok_logprob_batch,
)
from testforge.modeling.herb_qwen4_clef import (  # noqa: E402
    CacheCloneError,
    DEFAULT_QWEN4_QSA_LAYERS,
    HerbQwen4Clef,
    HerbQwen4ClefConfig,
    _format_qwen4_state_text,
    broadcast_qwen4_cache,
    build_option_token_ids_tensor,
    build_qwen4_clef_param_groups,
    build_shared_state_isolated_attention_mask,
    build_shared_state_isolated_position_ids,
    clone_qwen4_cache,
    compute_option_logprobs_from_vocab_logits,
    load_qwen4_clef_checkpoint,
    prepare_qwen4_decision_batch,
    prepare_qwen4_shared_prefix_row,
    prepare_qwen4_shared_state_isolated_row,
    save_qwen4_clef_checkpoint,
    split_row_into_independent_questions,
    verify_cache_clone_isolation,
)
from testforge.training.losses import audit_zero_wd_names, typed_proper_scoring_loss  # noqa: E402
from train_eg2_text_kd import load_english_text_kd_corpus  # noqa: E402
from train_qwen4_clef import (  # noqa: E402
    build_arg_parser as build_train_arg_parser,
    collect_qwen4_blocked_sq_hashes,
    compute_qwen4_clef_step_loss,
    compute_qwen4_lwf_kl_loss,
    compute_qwen4_noul_antisymmetry_loss,
    compute_qwen4_permutation_consistency_loss,
    filter_items_against_eval_firewall,
    kd_tern_rows_to_clef_items,
    main as train_qwen4_clef_main,
)


class _ToyTextConfig:
    def __init__(
        self,
        hidden_size: int = 32,
        num_hidden_layers: int = 40,
        hc_count: int = 4,
        layer_types: list[str] | None = None,
    ) -> None:
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.hc_count = hc_count
        self.layer_types = (
            list(layer_types)
            if layer_types is not None
            else [
                "full_attention" if (i % 4 == 3) else "linear_attention"
                for i in range(num_hidden_layers)
            ]
        )


class _ToyVisionConfig:
    hidden_size = 24


class _ToyQwen4Config:
    _name_or_path = "Qwen/Qwen4-35B-A3B"
    model_type = "qwen4_moe"

    def __init__(
        self,
        hidden_size: int = 32,
        num_hidden_layers: int = 40,
        hc_count: int = 4,
        layer_types: list[str] | None = None,
    ) -> None:
        self.text_config = _ToyTextConfig(hidden_size, num_hidden_layers, hc_count, layer_types=layer_types)
        self.vision_config = _ToyVisionConfig()


class _ToyDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, hc_count: int) -> None:
        super().__init__()
        hc_dim = hidden_size * hc_count
        self.proj = nn.Linear(hc_dim, hc_dim, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(hc_dim) * 0.99)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x) * 0.5 + x * 0.5


class _ToyQwen4LanguageModel(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_hidden_layers: int, hc_count: int) -> None:
        super().__init__()
        self.hc_count = hc_count
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([_ToyDecoderLayer(hidden_size, hc_count) for _ in range(num_hidden_layers)])
        self.hyper_connection_mixer = nn.Linear(hidden_size * hc_count, hidden_size, bias=False)
        self.call_log: list[int] = []

    def forward(self, input_ids: torch.LongTensor, attention_mask: torch.Tensor | None = None, **_kw: Any) -> dict[str, torch.Tensor]:
        h = self.embed_tokens(input_ids).repeat(1, 1, self.hc_count)
        for li, layer in enumerate(self.layers):
            self.call_log.append(li)
            h = layer(h)
        out = self.hyper_connection_mixer(h)
        return {"last_hidden_state": out}


class _ToyQwen4Model(nn.Module):
    def __init__(self, cfg: _ToyQwen4Config, vocab_size: int = 256) -> None:
        super().__init__()
        self.language_model = _ToyQwen4LanguageModel(
            vocab_size=vocab_size,
            hidden_size=cfg.text_config.hidden_size,
            num_hidden_layers=cfg.text_config.num_hidden_layers,
            hc_count=cfg.text_config.hc_count,
        )

    def forward(self, input_ids: torch.LongTensor, attention_mask: torch.Tensor | None = None, **_kw: Any) -> dict[str, torch.Tensor]:
        return self.language_model(input_ids=input_ids, attention_mask=attention_mask, **_kw)


class _ToyQwen4ForConditionalGeneration(nn.Module):
    def __init__(self, cfg: _ToyQwen4Config | None = None, vocab_size: int = 256) -> None:
        super().__init__()
        self.config = cfg or _ToyQwen4Config()
        self.model = _ToyQwen4Model(self.config, vocab_size=vocab_size)
        self.lm_head = nn.Linear(self.config.text_config.hidden_size, vocab_size, bias=False)
        self.lm_head_calls = 0
        self.train_true_calls = 0

    def train(self, mode: bool = True):
        if mode:
            self.train_true_calls += 1
        return super().train(mode)

    def forward(self, input_ids: torch.LongTensor, attention_mask: torch.Tensor | None = None, **_kw: Any):
        self.lm_head_calls += 1
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = self.lm_head(out["last_hidden_state"])

        class _Resp:
            def __init__(self, l: torch.Tensor) -> None:
                self.logits = l

        return _Resp(logits)


class _MockTiktokenTokenizer:
    """Byte-level character tokenizer simulating Qwen4Tokenizer with tiktoken byte decoder (no fast offset_mapping)."""

    pad_token_id = 0
    all_special_ids = [0, 1, 2]
    is_fast = False

    def __init__(self) -> None:
        self.decoder = {i + 16: chr(i) for i in range(128)}
        self.byte_decoder = {chr(i): i for i in range(128)}
        self.padding_side = "right"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        raw = text.encode("utf-8")
        # Map bytes cleanly into single ids for 0..127 and split multi-byte deterministically
        ids = [16 + (b % 128) for b in raw]
        # Store exact byte map on a shadow encoding table? Instead keep clean ASCII in mock tests
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self.decoder.get(int(i), "") for i in ids if not (skip_special_tokens and i in self.all_special_ids))

    def __call__(self, texts: list[str], padding: bool = True, truncation: bool = False, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        seqs = [[1] + [16 + (ord(ch) % 128) for ch in t] + [2] for t in texts]
        mx = max(len(s) for s in seqs)
        if self.padding_side == "left":
            padded = [[0] * (mx - len(s)) + s for s in seqs]
            mask = [[0] * (mx - len(s)) + [1] * len(s) for s in seqs]
        else:
            padded = [s + [0] * (mx - len(s)) for s in seqs]
            mask = [[1] * len(s) + [0] * (mx - len(s)) for s in seqs]
        return {"input_ids": torch.tensor(padded, dtype=torch.long), "attention_mask": torch.tensor(mask, dtype=torch.long)}


class _MockQwen4Processor:
    def __init__(self) -> None:
        self.tokenizer = _MockTiktokenTokenizer()

    def apply_chat_template(
        self,
        convs: list[list[dict[str, Any]]],
        tokenize: bool = True,
        return_dict: bool = True,
        padding: bool = True,
        add_generation_prompt: bool = False,
        **_kw: Any,
    ) -> dict[str, torch.Tensor]:
        texts = []
        for msgs in convs:
            parts = []
            for m in msgs:
                role = m.get("role", "msg")
                c = m.get("content")
                if isinstance(c, str):
                    parts.append(f"[{role}]{c}\n")
                elif isinstance(c, list):
                    txt = "".join(
                        part["text"] for part in c if isinstance(part, dict) and part.get("type") == "text"
                    )
                    parts.append(f"[{role}]{txt}\n")
            if add_generation_prompt:
                parts.append("<asst>")
            texts.append("".join(parts))
        return self.tokenizer(texts, padding=padding, return_tensors="pt")


def test_qwen4_clef_hooks_bypass_lm_head_and_train_head_only(tmp_path: Path) -> None:
    torch.manual_seed(7)
    bb = _ToyQwen4ForConditionalGeneration()
    cfg = HerbQwen4ClefConfig.from_backbone_config(
        bb.config,
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
    )
    assert cfg.qsa_layer_indices == list(DEFAULT_QWEN4_QSA_LAYERS)
    assert cfg.hc_count == 4

    clef = HerbQwen4Clef(backbone=bb, config=cfg)
    counts = clef.param_counts()
    assert counts["backbone_trainable"] == 0
    assert counts["head_trainable"] > 0

    proc = _MockQwen4Processor()
    row_1p9 = {
        "state": "Shared router state snapshot.",
        "questions": [
            {"qid": f"q{i}", "question": f"Select lane {i}", "options": {"a": "Fast", "b": "Safe", "c": "Hold"}, "kind": "choice"}
            for i in range(10)
        ],
    }
    batch = prepare_qwen4_decision_batch(proc, [row_1p9], max_seq_len=2048)
    assert len(batch["question_spans"]) == 10
    assert batch["row_indices"] == [0] * 10
    for qs, os_list in zip(batch["question_spans"], batch["option_spans"]):
        assert qs[1] > qs[0]
        assert len(os_list) == 3 and all(e > s for s, e in os_list)

    captured_hooked: list[int] = []
    layers = bb.model.language_model.layers
    # Also spy on layer 0 (non-QSA) vs layer 3 (QSA) via Clef's forward_backbone_qsa
    taps = clef.forward_backbone_qsa(batch["model_inputs"])
    assert len(taps) == 10
    seq_l = int(batch["model_inputs"]["input_ids"].shape[1])
    for t in taps:
        assert tuple(t.shape) == (1, seq_l, 32)
        assert not t.requires_grad

    # Forward + head-only backward on 1+9q batch: ZERO lm_head calls & ZERO backbone grads
    train_calls_before = bb.train_true_calls
    clef.train()
    assert not bb.training
    assert bb.train_true_calls == train_calls_before
    out = clef(
        model_inputs=batch["model_inputs"],
        question_spans=batch["question_spans"],
        option_spans=batch["option_spans"],
        q_types=batch["q_types"],
        row_indices=batch["row_indices"],
    )
    assert bb.lm_head_calls == 0
    logits = out["logits"]
    assert tuple(logits.shape) == (10, 3)
    assert torch.isfinite(logits).all()

    targets = torch.tensor([[1.0, 0.0, 0.0]] * 10, dtype=torch.float32)
    loss, _ = typed_proper_scoring_loss(logits, targets, out["opt_mask"], out["q_types"], out["q_num_opts"], w_rps=0.25, w_brier=0.50)
    assert torch.isfinite(loss)

    groups = build_qwen4_clef_param_groups(clef, lr_head=1e-3, weight_decay=0.01)
    assert audit_zero_wd_names(groups) == []
    loss.backward()
    assert all(p.grad is None for p in bb.parameters())
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in clef.head.parameters())

    # Save head-only checkpoint (config + tiny safetensors, zero backbone file!) and verify round-trip
    ckpt_dir = tmp_path / "clef_head_only"
    save_qwen4_clef_checkpoint(clef, ckpt_dir, extra_meta={"step": 1})
    saved_names = sorted(p.name for p in ckpt_dir.iterdir())
    assert saved_names == ["herb_qwen4_clef_config.json", "herb_qwen4_clef_head.safetensors"]

    clef.eval()
    with torch.no_grad():
        ref_logits = clef(
            model_inputs=batch["model_inputs"],
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=batch["q_types"],
            row_indices=batch["row_indices"],
        )["logits"]

    bb2 = _ToyQwen4ForConditionalGeneration(bb.config)
    bb2.load_state_dict(bb.state_dict())
    loaded, _ = load_qwen4_clef_checkpoint(ckpt_dir, backbone=bb2, device="cpu")
    with torch.no_grad():
        got_logits = loaded(
            model_inputs=batch["model_inputs"],
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=batch["q_types"],
            row_indices=batch["row_indices"],
        )["logits"]
    assert torch.allclose(ref_logits, got_logits, atol=1e-6)
    assert bb2.lm_head_calls == 0
    assert all(len(layers[i]._forward_hooks) == 0 for i in range(40))


def test_qwen4_clef_train_step_and_fixed1k_firewall_and_eval_metrics(tmp_path: Path) -> None:
    import random

    bb = _ToyQwen4ForConditionalGeneration()
    clef = HerbQwen4Clef(bb, HerbQwen4ClefConfig.from_backbone_config(bb.config, head_width=24, sab_heads=4, sab_ffn=48))
    proc = _MockQwen4Processor()

    # Firewall test against fixed-1k.jsonl.gz + sealed jsonl
    f1k = tmp_path / "fixed-1k.jsonl.gz"
    f1k_row = {
        "_evaluation": {"run_id": "di_row_1", "dataset": "MMLU-Pro", "catalog_id": 2},
        "state": "Blocked fixed1k state paragraph.",
        "questions": {"q0": {"type": "choice", "instructions": "Pick blocked choice?", "criteria": {"a": "One", "b": "Two"}}},
        "expected": {"q0": "a"},
    }
    with gzip.open(f1k, "wt", encoding="utf-8") as fh:
        fh.write(json.dumps(f1k_row) + "\n")

    sq_h, id_h, counts = collect_qwen4_blocked_sq_hashes(fixed1k_path=f1k)
    assert counts["fixed1k_rows"] == 1
    train_pool = [
        {"id": "t_coll", "state": "Blocked fixed1k state paragraph.", "question": "Pick blocked choice?", "options": {"a": "1", "b": "2"}, "kind": "choice", "gold_map": {"a": 1.0, "b": 0.0}, "approx_chars": 80},
        {"id": "t_clean", "state": "Disjoint training context.", "question": "Which option matches?", "options": {"a": "Alpha", "b": "Beta", "c": "Gamma"}, "kind": "choice", "gold_map": {"a": 1.0, "b": 0.0, "c": 0.0}, "teacher_map": {"a": 0.8, "b": 0.1, "c": 0.1}, "approx_chars": 90},
    ]
    kept, dropped = filter_items_against_eval_firewall(train_pool, sq_hashes=sq_h, id_hashes=id_h)
    assert dropped == 1 and [x["id"] for x in kept] == ["t_clean"]

    loss, stats = compute_qwen4_clef_step_loss(
        clef,
        proc,
        kept * 2,
        device=torch.device("cpu"),
        rng=random.Random(1),
        max_state_chars=0,
        max_seq_len=512,
        beta_kd=0.55,
        tau_kd=1.5,
        brier_weight=0.50,
        rps_weight=0.25,
        js_weight=0.35,
        js_pairs=2,
        backward_scale=1.0,
        max_fwd_tokens=4096,
    )
    assert torch.isfinite(loss)
    assert stats["kd_frac"] == pytest.approx(1.0)
    assert bb.lm_head_calls == 0
    assert all(p.grad is None for p in bb.parameters())

    # Before 1-tok logprob & subquestion Brier/ECE check
    res, lat = score_zero_shot_1tok_logprob_batch(
        bb,
        proc,
        [{"option_items": [("A", "a", "One"), ("B", "b", "Two")], "messages": [{"role": "user", "content": "State\nPick?\nA) One\nB) Two\nAnswer:"}]}],
        device=torch.device("cpu"),
        batch_size=1,
    )
    assert len(res) == 1 and len(lat) == 1
    assert sum(res[0]["probs_by_canonical"].values()) == pytest.approx(1.0, abs=1e-5)

    cal = compute_subquestion_calibration_metrics(
        [f1k_row],
        {"di_row_1": {"q0": {"type": "choice", "choice": "a", "probabilities": {"a": 0.9, "b": 0.1}}}},
    )
    assert cal["n_subquestions"] == 1
    assert cal["accuracy"] == 1.0
    assert cal["brier"] == pytest.approx(0.02, abs=1e-4)


def test_qwen4_firewall_id_preservation_missing_fixed1k_and_dict_instructions(tmp_path: Path) -> None:
    import random

    # 1. Explicit missing --fixed1k fails closed instead of silently skipping exclusions.
    with pytest.raises(FileNotFoundError, match="Blocked fixed-1k path not found"):
        collect_qwen4_blocked_sq_hashes(fixed1k_path=tmp_path / "missing_fixed1k.jsonl.gz")

    # 2. End-to-end source-ID preservation & dict-instruction canonical JSON hashing through corpus loader.
    data_root = tmp_path / "corpus"
    ent_dir = data_root / "data_packs" / "entity_other_v1"
    ent_dir.mkdir(parents=True)
    train_rows = [
        {
            "id": "sealed_id_only_001",
            "state": "Different wording in training parquet.",
            "question": "Completely different question string?",
            "options": {"a": "Yes", "b": "No"},
            "gold_key": "a",
            "probabilities": {"a": 0.9, "b": 0.1},
        },
        {
            "id": "dict_q_002",
            "state": {"k": 1},
            "question": {"z": "last", "a": "first"},
            "options": {"x": "Left", "y": "Right"},
            "gold_key": "x",
            "probabilities": {"x": 0.85, "y": 0.15},
        },
        {
            "id": "clean_train_003",
            "state": "Truly disjoint state paragraph.",
            "question": "Which option holds?",
            "options": {"a": "Alpha", "b": "Beta"},
            "gold_key": "b",
            "probabilities": {"a": 0.1, "b": 0.9},
        },
    ]
    # Note: _load_entity_other_jsonl wraps `question` with `str(...)`, whereas raw `questions` JSON supports dict instructions directly.
    raw_dict_row = {
        "id": "dict_q_002",
        "state": {"k": 1},
        "questions": json.dumps(
            {
                "q0": {
                    "type": "choice",
                    "instructions": {"a": "first", "z": "last"},
                    "criteria": {"x": "Left", "y": "Right"},
                }
            }
        ),
        "gold": json.dumps({"q0": {"type": "choice", "probabilities": {"x": 0.85, "y": 0.15}}}),
        "teacher_probs": json.dumps({"q0": {"x": 0.85, "y": 0.15}}),
    }
    clean_row = {
        "id": "clean_train_003",
        "state": "Truly disjoint state paragraph.",
        "questions": json.dumps(
            {
                "q0": {
                    "type": "choice",
                    "instructions": "Which option holds?",
                    "criteria": {"a": "Alpha", "b": "Beta"},
                }
            }
        ),
        "gold": json.dumps({"q0": {"type": "choice", "probabilities": {"a": 0.1, "b": 0.9}}}),
        "teacher_probs": json.dumps({"q0": {"a": 0.1, "b": 0.9}}),
    }
    sealed_row = dict(train_rows[0])
    sealed_row["teacher_probs"] = {"a": 0.9, "b": 0.1}
    (ent_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in (sealed_row, raw_dict_row, clean_row)) + "\n",
        encoding="utf-8",
    )

    loaded_items, _counts = load_english_text_kd_corpus(
        data_root,
        rng=random.Random(123),
        rank=0,
        world_size=1,
        require_kd=False,
        longctx_repeat=1,
        high_k_repeat=1,
    )
    assert len(loaded_items) == 6  # entity_other_v1 has repeat=2 inside load_english_text_kd_corpus
    assert all(it.get("id") and it.get("source_id") for it in loaded_items)

    # ID-only blocked manifest row has NO state/question match with train_rows[0]; fixed-1k has reversed dict keys.
    blocked_manifest = tmp_path / "sealed_ids.jsonl"
    blocked_manifest.write_text(
        json.dumps({"id": "sealed_id_only_001", "state": "unrelated", "question": "unrelated"}) + "\n",
        encoding="utf-8",
    )
    f1k = tmp_path / "fixed1k_dict_q.jsonl.gz"
    with gzip.open(f1k, "wt", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "_evaluation": {"run_id": "different_run_id"},
                    "state": {"k": 1},
                    "questions": {
                        "q0": {
                            "type": "choice",
                            "instructions": {"z": "last", "a": "first"},
                            "criteria": {"x": "Left", "y": "Right"},
                        }
                    },
                    "expected": {"q0": "x"},
                }
            )
            + "\n"
        )

    sq_h, id_h, fw_counts = collect_qwen4_blocked_sq_hashes(fixed1k_path=f1k, blocked_manifests=[blocked_manifest])
    assert fw_counts["fixed1k_rows"] == 1
    assert fw_counts["sealed_ids.jsonl"] == 1
    kept, dropped = filter_items_against_eval_firewall(loaded_items, sq_hashes=sq_h, id_hashes=id_h)
    assert dropped == 4
    assert [it["source_id"] for it in kept] == ["clean_train_003", "clean_train_003"]


def test_qwen4_before_high_cardinality_and_labeled_score_remap() -> None:
    bb = _ToyQwen4ForConditionalGeneration()
    proc = _MockQwen4Processor()

    # High-cardinality 77-way (BANKING77-like) and 151-way (CLINC150-like) choice questions.
    q_77 = {"type": "choice", "instructions": "Classify intent 77.", "criteria": {f"intent_{i}": f"Desc {i}" for i in range(77)}}
    q_151 = {"type": "choice", "instructions": "Classify intent 151.", "criteria": {f"clinc_{i}": f"Opt {i}" for i in range(151)}}
    q_score = {
        "type": "score",
        "instructions": "Rate response quality.",
        "criteria": {"low": "Poor", "mid": "Fair", "high": "Great"},
    }

    for qspec, expected_n in ((q_77, 77), (q_151, 151), (q_score, 3)):
        opt_items, qtype, sremap = build_zero_shot_option_mapping(qspec)
        assert len(opt_items) == expected_n
        if qtype == "score":
            assert sremap == ["low", "mid", "high"]
        else:
            assert all(len(code) >= 2 for code, _, _ in opt_items)
        msgs = build_zero_shot_question_prompt("Context state.", qspec, opt_items)
        res, _ = score_zero_shot_1tok_logprob_batch(
            bb, proc, [{"option_items": opt_items, "messages": msgs}], device=torch.device("cpu"), batch_size=1
        )
        assert len(res[0]["probs_by_canonical"]) == expected_n
        assert sum(res[0]["probs_by_canonical"].values()) == pytest.approx(1.0, abs=1e-5)

    # Verify compute_subquestion_calibration_metrics aligns labeled score predictions + gold via score_remap.
    row_score = {
        "_evaluation": {"run_id": "score_row_1", "dataset": "CustomScore"},
        "state": "Candidate answer.",
        "questions": {"q0": q_score},
        "expected": {"q0": "high"},
    }
    cal = compute_subquestion_calibration_metrics(
        [row_score],
        {
            "score_row_1": {
                "q0": {
                    "type": "score",
                    "score": "high",
                    "probabilities": {"low": 0.05, "mid": 0.15, "high": 0.80},
                }
            }
        },
    )
    assert cal["n_subquestions"] == 1
    assert cal["accuracy"] == 1.0
    # 3-class Brier: mean((0.05-0)^2 + (0.15-0)^2 + (0.80-1)^2)? evaluate_predictions sums squared errors over classes = 0.0025+0.0225+0.04 = 0.065
    assert cal["brier"] == pytest.approx(0.065, abs=1e-4)
    assert cal["mean_conf"] == pytest.approx(0.80, abs=1e-4)


def test_qwen4_overflow_truncate_split_and_singleton_skip(tmp_path: Path) -> None:
    import random

    bb = _ToyQwen4ForConditionalGeneration()
    clef = HerbQwen4Clef(bb, HerbQwen4ClefConfig.from_backbone_config(bb.config, head_width=24, sab_heads=4, sab_ffn=48))
    proc = _MockQwen4Processor()

    # 1. Long state should truncate aggressively down cleanly within max_seq_len=160.
    huge_state_item = {
        "state": " ".join(["telemetry_entry"] * 200),
        "question": "Healthy?",
        "kind": "choice",
        "options": {"a": "Yes", "b": "No"},
        "gold_map": {"a": 1.0, "b": 0.0},
        "teacher_map": {"a": 0.9, "b": 0.1},
        "approx_chars": 3200,
    }
    b = prepare_qwen4_decision_batch(proc, [huge_state_item], max_state_chars=0, max_seq_len=160, on_overflow="truncate_state")
    assert int(b["model_inputs"]["input_ids"].shape[1]) <= 160

    # 2. Mixed chunk with an untruncatable giant question+options should split and train valid item cleanly.
    normal_item = {
        "state": "Short context.",
        "question": "Pick A?",
        "kind": "choice",
        "options": {"a": "Alpha", "b": "Beta"},
        "gold_map": {"a": 1.0, "b": 0.0},
        "teacher_map": {"a": 0.8, "b": 0.2},
        "approx_chars": 60,
    }
    untruncatable_item = {
        "state": "",
        "question": "Q " * 120,
        "kind": "choice",
        "options": {"a": "A " * 50, "b": "B " * 50},
        "gold_map": {"a": 1.0, "b": 0.0},
        "approx_chars": 500,
    }
    loss, stats = compute_qwen4_clef_step_loss(
        clef,
        proc,
        [normal_item, untruncatable_item],
        device=torch.device("cpu"),
        rng=random.Random(9),
        max_state_chars=0,
        max_seq_len=160,
        beta_kd=0.55,
        tau_kd=1.5,
        brier_weight=0.50,
        rps_weight=0.25,
        js_weight=0.0,
        js_pairs=0,
        backward_scale=1.0,
        max_fwd_tokens=4096,
    )
    assert torch.isfinite(loss)
    assert stats["psr"] > 0.0

    # 2b. Singleton overflow item skips cleanly instead of crashing training.
    skip_loss, skip_stats = compute_qwen4_clef_step_loss(
        clef,
        proc,
        [untruncatable_item],
        device=torch.device("cpu"),
        rng=random.Random(10),
        max_state_chars=0,
        max_seq_len=160,
        beta_kd=0.55,
        tau_kd=1.5,
        brier_weight=0.50,
        rps_weight=0.25,
        js_weight=0.0,
        js_pairs=0,
        backward_scale=1.0,
        max_fwd_tokens=4096,
    )
    assert float(skip_loss.item()) == 0.0
    assert skip_stats["psr"] == 0.0

    # 3. Verify --init-clef-ckpt parser flags & saved checkpoint round-trip.
    from train_qwen4_clef import build_arg_parser

    parsed = build_arg_parser().parse_args(
        ["--data-root", str(tmp_path), "--out-dir", str(tmp_path), "--init-clef-ckpt", str(tmp_path), "--start-step", "1000"]
    )
    assert parsed.init_clef_ckpt == tmp_path
    assert parsed.start_step == 1000


# ---------------------------------------------------------------------------
# Realistic 40-layer Hybrid Linear (DeltaNet) + Full Attention Qwen4 Mock
# ---------------------------------------------------------------------------


class _MutableHybridLayerCache:
    """Mutable per-layer cache simulating both `LinearAttentionLayer` (in-place copy_) & `DynamicCompressedLayer`."""

    def __init__(self, layer_type: str) -> None:
        self.layer_type = layer_type
        self.conv_states: dict[int, torch.Tensor] = {}
        self.recurrent_states: dict[int, torch.Tensor] = {}
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self.seq_len: int = 0


class _MutableHybridCache:
    """Mutable 40-layer Qwen4 hybrid cache where linear states update in-place via `.copy_()`."""

    def __init__(self, layer_types: list[str]) -> None:
        self.layers = [_MutableHybridLayerCache(lt) for lt in layer_types]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return int(self.layers[layer_idx].seq_len)


def _apply_rope_2d(x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    """Deterministic RoPE rotation `[B, L, D]` indexed by `position_ids` (`[B, L]`)."""
    half = x.shape[-1] // 2
    freqs = torch.arange(half, device=x.device, dtype=torch.float32) * 0.1 + 0.05
    angles = position_ids.float().unsqueeze(-1) * freqs.view(1, 1, half)
    cos = torch.cos(angles).to(dtype=x.dtype)
    sin = torch.sin(angles).to(dtype=x.dtype)
    x1, x2 = x[..., :half], x[..., half : 2 * half]
    rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if rot.shape[-1] < x.shape[-1]:
        rot = torch.cat([rot, x[..., 2 * half :]], dim=-1)
    return rot


class _HybridLinearDeltaNetLayer(nn.Module):
    """Causal conv1d + gated recurrent state layer mutating `cache.layers[i]` in-place."""

    def __init__(self, hidden_size: int, hc_count: int, layer_idx: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.layer_idx = layer_idx
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.g_proj = nn.Linear(hidden_size, 1, bias=True)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        h_hc: torch.Tensor,
        *,
        attention_mask: torch.Tensor,
        cache: _MutableHybridCache | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = h_hc.shape
        x = h_hc.unflatten(-1, (self.hc_count, self.hidden_size)).mean(dim=-2)
        if attention_mask.ndim == 4:
            # Linear/DeltaNet recurrence only accepts 1D validity; it cannot mask cross-branch tokens in 4D.
            valid = torch.ones((bsz, seq_len, 1), dtype=x.dtype, device=x.device)
        else:
            valid = attention_mask[:, -seq_len:].unsqueeze(-1).to(dtype=x.dtype)
        x = x * valid

        # Causal width-2 conv mixing with mutable conv_state
        lc = cache.layers[self.layer_idx] if cache is not None else None
        if lc is not None and 0 in lc.conv_states:
            prev_conv = lc.conv_states[0]
            x_cat = torch.cat([prev_conv, x], dim=1)
            x_conv = 0.7 * x_cat[:, 1:] + 0.3 * x_cat[:, :-1]
            # Mutate in-place to prove prefix cache isolation
            lc.conv_states[0].copy_(x[:, -1:, :].detach())
        else:
            prev_zero = torch.zeros((bsz, 1, self.hidden_size), device=x.device, dtype=x.dtype)
            x_cat = torch.cat([prev_zero, x], dim=1)
            x_conv = 0.7 * x_cat[:, 1:] + 0.3 * x_cat[:, :-1]
            if lc is not None:
                lc.conv_states[0] = x[:, -1:, :].detach().clone()

        q = self.q_proj(x_conv)
        k = self.k_proj(x_conv) / (self.hidden_size ** 0.5)
        v = self.v_proj(x_conv)
        decay = torch.sigmoid(self.g_proj(x_conv)) * 0.9

        if lc is not None and 0 in lc.recurrent_states:
            rec = lc.recurrent_states[0].clone()
        else:
            rec = torch.zeros((bsz, self.hidden_size, self.hidden_size), device=x.device, dtype=x.dtype)

        outs: list[torch.Tensor] = []
        for t in range(seq_len):
            m_t = valid[:, t : t + 1, :]  # [B, 1, 1]
            d_t = decay[:, t : t + 1, :]  # [B, 1, 1]
            upd = torch.bmm(k[:, t : t + 1, :].transpose(1, 2), v[:, t : t + 1, :])
            rec = torch.where(m_t.bool(), rec * d_t + upd, rec)
            o_t = torch.bmm(q[:, t : t + 1, :], rec)
            outs.append(o_t)

        if lc is not None:
            if 0 in lc.recurrent_states:
                lc.recurrent_states[0].copy_(rec.detach())
            else:
                lc.recurrent_states[0] = rec.detach().clone()
            lc.seq_len += seq_len

        delta_out = self.out_proj(torch.cat(outs, dim=1)) * valid
        return h_hc + delta_out.repeat(1, 1, self.hc_count) * 0.1


class _HybridFullAttentionQSALayer(nn.Module):
    """Causal RoPE full-attention QSA layer updating mutable `cache.layers[i]` KV tensors."""

    def __init__(self, hidden_size: int, hc_count: int, layer_idx: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.layer_idx = layer_idx
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        h_hc: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        cache: _MutableHybridCache | None = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = h_hc.shape
        x = h_hc.unflatten(-1, (self.hc_count, self.hidden_size)).mean(dim=-2)

        q = _apply_rope_2d(self.q_proj(x), position_ids)
        k_cur = _apply_rope_2d(self.k_proj(x), position_ids)
        v_cur = self.v_proj(x)

        if cache is not None:
            lc = cache.layers[self.layer_idx]
            if lc.keys is not None and lc.values is not None:
                k_all = torch.cat([lc.keys, k_cur.detach()], dim=1)
                v_all = torch.cat([lc.values, v_cur.detach()], dim=1)
            else:
                k_all = k_cur.detach().clone()
                v_all = v_cur.detach().clone()
            lc.keys = k_all
            lc.values = v_all
            lc.seq_len = int(k_all.shape[1])
            past_len = int(k_all.shape[1]) - q_len
        else:
            k_all = k_cur
            v_all = v_cur
            past_len = 0

        kv_len = int(k_all.shape[1])
        scores = torch.matmul(q, k_all.transpose(-1, -2)) / (self.hidden_size ** 0.5)

        if attention_mask.ndim == 4 and attention_mask.shape[-2:] == (q_len, kv_len):
            scores = scores + attention_mask.to(dtype=scores.dtype, device=scores.device).squeeze(1)
        else:
            q_pos = torch.arange(past_len, past_len + q_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(kv_len, device=x.device).unsqueeze(0)
            causal_ok = (k_pos <= q_pos).unsqueeze(0)  # [1, q_len, kv_len]
            if attention_mask.shape[1] >= kv_len:
                key_ok = attention_mask[:, -kv_len:].bool().unsqueeze(1)
            else:
                key_ok = torch.ones((bsz, 1, kv_len), dtype=torch.bool, device=x.device)
            scores = scores.masked_fill(~(causal_ok & key_ok), -1e9)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v_all)
        out = self.o_proj(ctx)
        return h_hc + out.repeat(1, 1, self.hc_count) * 0.1


class _HybridCausalQwen4LanguageModel(nn.Module):
    def __init__(self, cfg: _ToyQwen4Config, vocab_size: int = 256) -> None:
        super().__init__()
        tcfg = cfg.text_config
        self.cfg = tcfg
        self.hc_count = tcfg.hc_count
        self.embed_tokens = nn.Embedding(vocab_size, tcfg.hidden_size)
        self.layers = nn.ModuleList(
            [
                _HybridFullAttentionQSALayer(tcfg.hidden_size, tcfg.hc_count, i)
                if lt == "full_attention"
                else _HybridLinearDeltaNetLayer(tcfg.hidden_size, tcfg.hc_count, i)
                for i, lt in enumerate(tcfg.layer_types)
            ]
        )
        self.hyper_connection_mixer = nn.Linear(tcfg.hidden_size * tcfg.hc_count, tcfg.hidden_size, bias=False)
        self.call_log: list[dict[str, Any]] = []

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: _MutableHybridCache | None = None,
        cache: _MutableHybridCache | None = None,
        use_cache: bool = False,
        **_kw: Any,
    ) -> dict[str, Any]:
        active_cache = cache if cache is not None else past_key_values
        if use_cache and active_cache is None:
            active_cache = _MutableHybridCache(list(self.cfg.layer_types))

        bsz, seq_len = input_ids.shape
        if attention_mask is None:
            attention_mask = torch.ones((bsz, seq_len), dtype=torch.long, device=input_ids.device)
        past_len = active_cache.get_seq_length(0) if active_cache is not None else 0
        if position_ids is None:
            position_ids = (
                torch.arange(past_len, past_len + seq_len, dtype=torch.long, device=input_ids.device)
                .unsqueeze(0)
                .expand(bsz, -1)
            )
        elif position_ids.ndim == 3:
            position_ids = position_ids[0]

        self.call_log.append(
            {
                "bsz": int(bsz),
                "seq_len": int(seq_len),
                "has_cache": past_len > 0,
                "past_len": int(past_len),
                "pos_start": int(position_ids[0, 0].item()),
                "pos_end": int(position_ids[0, -1].item()),
            }
        )

        h = self.embed_tokens(input_ids).repeat(1, 1, self.hc_count)
        for layer in self.layers:
            if isinstance(layer, _HybridFullAttentionQSALayer):
                h = layer(h, position_ids=position_ids, attention_mask=attention_mask, cache=active_cache)
            else:
                h = layer(h, attention_mask=attention_mask, cache=active_cache)
        out = self.hyper_connection_mixer(h)
        return {"last_hidden_state": out, "cache": active_cache if use_cache else None}


class _HybridCausalQwen4Model(nn.Module):
    def __init__(self, cfg: _ToyQwen4Config, vocab_size: int = 256) -> None:
        super().__init__()
        self.language_model = _HybridCausalQwen4LanguageModel(cfg, vocab_size=vocab_size)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Any = None,
        use_cache: bool = False,
        **_kw: Any,
    ) -> dict[str, Any]:
        return self.language_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            **_kw,
        )


class _HybridCausalQwen4ForConditionalGeneration(nn.Module):
    def __init__(self, cfg: _ToyQwen4Config | None = None, vocab_size: int = 256) -> None:
        super().__init__()
        self.config = cfg or _ToyQwen4Config(hidden_size=24, num_hidden_layers=40, hc_count=4)
        self.model = _HybridCausalQwen4Model(self.config, vocab_size=vocab_size)
        self.lm_head = nn.Linear(self.config.text_config.hidden_size, vocab_size, bias=False)
        self.lm_head_calls = 0

    def forward(self, input_ids: torch.LongTensor, attention_mask: torch.Tensor | None = None, **_kw: Any):
        self.lm_head_calls += 1
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, **_kw)
        logits = self.lm_head(out["last_hidden_state"])

        class _Resp:
            def __init__(self, l: torch.Tensor) -> None:
                self.logits = l

        return _Resp(logits)


def test_qwen4_clef_packed_bleed_vs_independent_vs_shared_prefix_fork() -> None:
    torch.manual_seed(42)
    cfg_bb = _ToyQwen4Config(hidden_size=24, num_hidden_layers=40, hc_count=4)
    bb = _HybridCausalQwen4ForConditionalGeneration(cfg_bb)
    clef = HerbQwen4Clef(
        bb,
        HerbQwen4ClefConfig.from_backbone_config(bb.config, head_width=24, sab_heads=4, sab_ffn=48),
    ).eval()
    proc = _MockQwen4Processor()

    state_text = "Shared contract telemetry: clause_1=active; clause_2=restricted; zone=west-4."
    row_a = {
        "state": state_text,
        "questions": [
            {"qid": "q0", "question": "Authorize clause 1 transfer?", "options": {"a": "Approve transfer", "b": "Deny transfer"}, "kind": "choice"},
            {"qid": "q1", "question": "Is zone west-4 restricted?", "options": {"false": "No", "true": "Yes"}, "kind": "noul"},
            {"qid": "q2", "question": "Risk tier for zone?", "options": {"0": "Low", "1": "Med", "2": "High"}, "kind": "score"},
            {"qid": "q3", "question": "Primary fallback route?", "options": {"a": "Alpha", "b": "Beta", "c": "Gamma"}, "kind": "choice"},
        ],
    }
    # Flip ONLY Question 0's text/options to prove causal bleed in packed vs 0.000000 in independent/fork.
    row_b = {
        "state": state_text,
        "questions": [
            {"qid": "q0", "question": "COMPLETELY ALTERED QUESTION ZERO WITH EXTRA TOKENS AND DIFFERENT TEXT!", "options": {"a": "Override everything", "b": "Abort immediately"}, "kind": "choice"},
            *row_a["questions"][1:],
        ],
    }

    # 1. Packed shows causal cross-question sensitivity on Q1..Q3 when Q0 flips
    det_packed_a = predict_qwen4_clef_rows_detailed(
        clef, proc, [row_a], device=torch.device("cpu"), batch_size=1, apply_calibration=False, eval_packing_mode="packed"
    )
    det_packed_b = predict_qwen4_clef_rows_detailed(
        clef, proc, [row_b], device=torch.device("cpu"), batch_size=1, apply_calibration=False, eval_packing_mode="packed"
    )
    packed_q1_3_diff = max(
        abs(va - vb)
        for la, lb in zip(det_packed_a["logits"][0][1:], det_packed_b["logits"][0][1:])
        for va, vb in zip(la, lb)
    )
    assert packed_q1_3_diff > 1e-3, f"Expected causal cross-Q bleed in packed mode, got {packed_q1_3_diff}"

    # 2. Independent gives exact 0.000000 cross-question bleed on Q1..Q3 (batch_size=1) and <=1e-5 when batched
    det_ind_a = predict_qwen4_clef_rows_detailed(
        clef, proc, [row_a], device=torch.device("cpu"), batch_size=1, apply_calibration=False, eval_packing_mode="independent"
    )
    det_ind_b = predict_qwen4_clef_rows_detailed(
        clef, proc, [row_b], device=torch.device("cpu"), batch_size=1, apply_calibration=False, eval_packing_mode="independent"
    )
    ind_q1_3_diff = max(
        abs(va - vb)
        for la, lb in zip(det_ind_a["logits"][0][1:], det_ind_b["logits"][0][1:])
        for va, vb in zip(la, lb)
    )
    assert ind_q1_3_diff == 0.0
    det_ind_batched = predict_qwen4_clef_rows_detailed(
        clef, proc, [row_a], device=torch.device("cpu"), batch_size=2, apply_calibration=False, eval_packing_mode="independent"
    )
    ind_batched_diff = max(
        abs(va - vb)
        for la, lb in zip(det_ind_a["logits"][0], det_ind_batched["logits"][0])
        for va, vb in zip(la, lb)
    )
    assert ind_batched_diff <= 1e-5

    # 3. Shared-prefix fork: prefill [STATE] ONCE, fork M=4 branches with exact position_ids, match independent atol <= 1e-4
    bb.model.language_model.call_log.clear()
    prep = prepare_qwen4_shared_prefix_row(proc, row_a)
    state_len = int(prep["l_common"])
    assert state_len > len("Context:\n")

    # Spy on prefix_cache directly during shared_prefix_fork to verify zero post-branch mutation
    orig_cached_fn = clef.forward_backbone_qsa_cached
    captured_prefix_snapshots: list[tuple[Any, list[tuple[Any, Any, Any, Any, int]]]] = []

    def _spy_cached(model_inputs, *, use_cache: bool = True, cache: Any = None):
        taps, out_cache, rd = orig_cached_fn(model_inputs, use_cache=use_cache, cache=cache)
        if cache is None and out_cache is not None:
            snap = [
                (
                    lc.conv_states[0].clone() if 0 in lc.conv_states else None,
                    lc.recurrent_states[0].clone() if 0 in lc.recurrent_states else None,
                    lc.keys.clone() if lc.keys is not None else None,
                    lc.values.clone() if lc.values is not None else None,
                    int(lc.seq_len),
                )
                for lc in out_cache.layers
            ]
            captured_prefix_snapshots.append((out_cache, snap))
        return taps, out_cache, rd

    clef.forward_backbone_qsa_cached = _spy_cached  # type: ignore[method-assign]
    try:
        det_fork_a = predict_qwen4_clef_rows_detailed(
            clef, proc, [row_a], device=torch.device("cpu"), batch_size=1, apply_calibration=False, eval_packing_mode="shared_prefix_fork"
        )
    finally:
        clef.forward_backbone_qsa_cached = orig_cached_fn  # type: ignore[method-assign]

    assert len(captured_prefix_snapshots) == 1
    prefix_cache_obj, prefix_snap = captured_prefix_snapshots[0]
    for lc, (cs0, rs0, ks, vs, slen) in zip(prefix_cache_obj.layers, prefix_snap):
        assert int(lc.seq_len) == slen
        if cs0 is not None:
            assert torch.equal(lc.conv_states[0], cs0)
        if rs0 is not None:
            assert torch.equal(lc.recurrent_states[0], rs0)
        if ks is not None:
            assert torch.equal(lc.keys, ks)
        if vs is not None:
            assert torch.equal(lc.values, vs)
    assert det_fork_a["cache_fallback_rows"] == 0
    calls = list(bb.model.language_model.call_log)
    prefix_calls = [c for c in calls if not c["has_cache"]]
    branch_calls = [c for c in calls if c["has_cache"]]
    assert len(prefix_calls) == 1
    assert prefix_calls[0]["seq_len"] == state_len
    assert prefix_calls[0]["pos_start"] == 0
    assert prefix_calls[0]["pos_end"] == state_len - 1
    assert len(branch_calls) == 4
    for c in branch_calls:
        assert c["past_len"] == state_len
        assert c["pos_start"] == state_len
        assert c["pos_end"] == state_len + c["seq_len"] - 1

    # Mathematically identical logits to `independent` (atol <= 1e-4)
    max_ind_fork_diff = max(
        abs(va - vb)
        for la, lb in zip(det_ind_a["logits"][0], det_fork_a["logits"][0])
        for va, vb in zip(la, lb)
    )
    assert max_ind_fork_diff <= 1e-4, f"Expected independent vs shared_prefix_fork <= 1e-4, got {max_ind_fork_diff}"

    # Also verify 0.000000 cross-Q bleed in shared_prefix_fork when Q0 flips
    det_fork_b = predict_qwen4_clef_rows_detailed(
        clef, proc, [row_b], device=torch.device("cpu"), batch_size=1, apply_calibration=False, eval_packing_mode="shared_prefix_fork"
    )
    fork_q1_3_diff = max(
        abs(va - vb)
        for la, lb in zip(det_fork_a["logits"][0][1:], det_fork_b["logits"][0][1:])
        for va, vb in zip(la, lb)
    )
    assert fork_q1_3_diff == 0.0
    assert bb.lm_head_calls == 0


def test_qwen4_cache_clone_safety_invariants_and_fallback() -> None:
    torch.manual_seed(11)
    cfg_bb = _ToyQwen4Config(hidden_size=24, num_hidden_layers=40, hc_count=4)
    bb = _HybridCausalQwen4ForConditionalGeneration(cfg_bb)
    clef = HerbQwen4Clef(
        bb,
        HerbQwen4ClefConfig.from_backbone_config(bb.config, head_width=24, sab_heads=4, sab_ffn=48),
    ).eval()
    proc = _MockQwen4Processor()

    # 1. Mutable cache clone isolation: mutating cloned tensor storage never touches original
    orig_cache = _MutableHybridCache(list(cfg_bb.text_config.layer_types))
    orig_cache.layers[0].conv_states[0] = torch.ones((1, 1, 24))
    orig_cache.layers[0].recurrent_states[0] = torch.ones((1, 24, 24)) * 2.0
    orig_cache.layers[3].keys = torch.ones((1, 5, 24)) * 3.0
    orig_cache.layers[3].values = torch.ones((1, 5, 24)) * 4.0
    cloned_cache = clone_qwen4_cache(orig_cache)
    n_verified = verify_cache_clone_isolation(orig_cache, cloned_cache)
    assert n_verified >= 4
    cloned_cache.layers[0].conv_states[0].zero_()
    cloned_cache.layers[0].recurrent_states[0].add_(99.0)
    assert torch.all(orig_cache.layers[0].conv_states[0] == 1.0)
    assert torch.all(orig_cache.layers[0].recurrent_states[0] == 2.0)

    # 2. Broken / aliasing / opaque cache objects fail closed with CacheCloneError
    class _BrokenSelfClone:
        def __init__(self) -> None:
            self.tensor = torch.ones((1, 4))

        def clone(self):
            return self

    with pytest.raises(CacheCloneError, match="same object identity"):
        clone_qwen4_cache(_BrokenSelfClone())

    class _BrokenShallowClone:
        def __init__(self, t: torch.Tensor) -> None:
            self.tensor = t

        def clone(self):
            return _BrokenShallowClone(self.tensor)

    with pytest.raises(CacheCloneError, match="shares .* tensor storage"):
        clone_qwen4_cache(_BrokenShallowClone(torch.ones((1, 4))))

    class _OpaqueNoTensors:
        pass

    with pytest.raises(CacheCloneError, match="zero non-empty tensors"):
        clone_qwen4_cache(_OpaqueNoTensors())

    # 3. Backbone returning un-clonable/None cache raises when fallback=False and falls back cleanly when True
    class _NoCacheTrunk(nn.Module):
        def __init__(self, inner: _HybridCausalQwen4Model) -> None:
            super().__init__()
            self.language_model = inner.language_model

        def forward(self, input_ids: torch.LongTensor, attention_mask: torch.Tensor | None = None, **_kw: Any):
            res = self.language_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            return {"last_hidden_state": res["last_hidden_state"], "cache": None}

    bb_nocache = _HybridCausalQwen4ForConditionalGeneration(cfg_bb)
    bb_nocache.load_state_dict(bb.state_dict())
    bb_nocache.model = _NoCacheTrunk(bb_nocache.model)
    clef_nc = HerbQwen4Clef(bb_nocache, clef.config).eval()
    clef_nc.head.load_state_dict(clef.head.state_dict())

    row = {
        "state": "Prefix context for fallback verification.",
        "questions": [
            {"qid": "q0", "question": "First choice?", "options": {"a": "Yes", "b": "No"}, "kind": "choice"},
            {"qid": "q1", "question": "Second choice?", "options": {"a": "Left", "b": "Right"}, "kind": "choice"},
        ],
    }
    prep = prepare_qwen4_shared_prefix_row(proc, row)
    with pytest.raises(CacheCloneError):
        clef_nc.forward_shared_prefix_fork(
            prefix_inputs=prep["prefix_inputs"],
            suffix_inputs_list=prep["suffix_inputs_list"],
            question_spans=prep["question_spans"],
            option_spans=prep["option_spans"],
            q_types=prep["q_types"],
            fallback_to_independent=False,
            independent_batches=prep["independent_batches"],
        )

    fb_res = clef_nc.forward_shared_prefix_fork(
        prefix_inputs=prep["prefix_inputs"],
        suffix_inputs_list=prep["suffix_inputs_list"],
        question_spans=prep["question_spans"],
        option_spans=prep["option_spans"],
        q_types=prep["q_types"],
        fallback_to_independent=True,
        independent_batches=prep["independent_batches"],
    )
    assert fb_res["cache_fallback"] is True
    ind_ref = clef_nc.forward_independent(prep["independent_batches"])
    assert torch.allclose(fb_res["logits"], ind_ref["logits"], atol=1e-6)


def test_qwen4_eval_packing_modes_and_compare_breakout_controls(tmp_path: Path) -> None:
    torch.manual_seed(19)
    cfg_bb = _ToyQwen4Config(hidden_size=24, num_hidden_layers=40, hc_count=4)
    bb = _HybridCausalQwen4ForConditionalGeneration(cfg_bb)
    clef = HerbQwen4Clef(
        bb,
        HerbQwen4ClefConfig.from_backbone_config(bb.config, head_width=24, sab_heads=4, sab_ffn=48),
    ).eval()
    proc = _MockQwen4Processor()

    # Verify CLI arg parser accepts all 4 packing modes
    for mode in ("packed", "independent", "shared_prefix_fork", "compare"):
        parsed = build_eval_arg_parser().parse_args(
            [
                "--fixed1k", str(tmp_path / "f1k.jsonl.gz"),
                "--out-dir", str(tmp_path / "out"),
                "--out-json", str(tmp_path / "out.json"),
                "--eval-packing-mode", mode,
            ]
        )
        assert parsed.eval_packing_mode == mode

    # Build mixed panel matching fixed-1k structure: multi_q (ACOS, ContractNLI, BFCL) + matched 1q_short / 1q_long controls
    fixed1k_rows: list[dict[str, Any]] = [
        {
            "_evaluation": {"run_id": "acos_1", "dataset": "ACOS", "catalog_id": 101},
            "state": "Review: Laptop fan is noisy during compile but battery life is outstanding.",
            "questions": {
                f"q{i}": {
                    "type": "choice",
                    "instructions": f"Aspect sentiment {i}?",
                    "criteria": {"neg": "Negative", "neu": "Neutral", "pos": "Positive"},
                }
                for i in range(6)
            },
            "expected": {f"q{i}": "pos" for i in range(6)},
        },
        {
            "_evaluation": {"run_id": "cnli_1", "dataset": "ContractNLI", "catalog_id": 102},
            "state": "NDA Clause: Receiving Party shall not disclose Confidential Information to third parties.",
            "questions": {
                f"q{i}": {
                    "type": "choice",
                    "instructions": f"Does NDA prohibit disclosure scenario {i}?",
                    "criteria": {"entail": "Entailment", "contra": "Contradiction", "neutral": "Not mentioned"},
                }
                for i in range(4)
            },
            "expected": {f"q{i}": "entail" for i in range(4)},
        },
        {
            "_evaluation": {"run_id": "bfcl_1", "dataset": "BFCL", "catalog_id": 33},
            "state": "Tool call request: get_weather(city='Boston', unit='celsius')",
            "questions": {
                "q0": {"type": "choice", "instructions": "Select function?", "criteria": {"get_weather": "get_weather", "get_time": "get_time"}},
                "q1": {"type": "noul", "instructions": "Is unit celsius valid?"},
                "q2": {"type": "choice", "instructions": "Select city arg?", "criteria": {"Boston": "Boston", "Seattle": "Seattle"}},
            },
            "expected": {"q0": "get_weather", "q1": True, "q2": "Boston"},
        },
        # Short 1q controls
        {
            "_evaluation": {"run_id": "short_mmlu", "dataset": "MMLU-Pro", "catalog_id": 103},
            "state": "Brief note.",
            "questions": {"q0": {"type": "choice", "instructions": "Pick A?", "criteria": {"a": "Alpha", "b": "Beta"}}},
            "expected": {"q0": "a"},
        },
        {
            "_evaluation": {"run_id": "short_gsm", "dataset": "GSM8K", "catalog_id": 104},
            "state": "2 + 2 = 4.",
            "questions": {"q0": {"type": "choice", "instructions": "Sum?", "criteria": {"4": "Four", "5": "Five"}}},
            "expected": {"q0": "4"},
        },
        # Long 1q controls
        {
            "_evaluation": {"run_id": "long_mmlu", "dataset": "MMLU-Pro", "catalog_id": 103},
            "state": " ".join([f"Long telemetry context segment {i} nominal." for i in range(12)]),
            "questions": {"q0": {"type": "choice", "instructions": "Status?", "criteria": {"ok": "Nominal", "err": "Fault"}}},
            "expected": {"q0": "ok"},
        },
        {
            "_evaluation": {"run_id": "long_hover", "dataset": "HoVer claim verification", "catalog_id": 105},
            "state": " ".join([f"Evidence paragraph sentence {i} supports verification." for i in range(15)]),
            "questions": {"q0": {"type": "noul", "instructions": "Claim supported?"}},
            "expected": {"q0": True},
        },
    ]

    buckets = classify_fixed1k_row_buckets(fixed1k_rows)
    assert len(buckets["buckets"]["multi_q"]) == 3
    assert len(buckets["buckets"]["1q_short"]) == 2
    assert len(buckets["buckets"]["1q_long"]) == 2

    cmp_rep = run_qwen4_clef_packing_comparison(
        clef,
        proc,
        fixed1k_rows,
        device=torch.device("cpu"),
        max_seq_len=4096,
        batch_size=2,
        out_dir=tmp_path / "cmp_out",
    )
    assert cmp_rep["modes_evaluated"] == ["packed", "independent", "shared_prefix_fork"]
    sb = cmp_rep["slice_breakout"]
    assert sb["multi_q"]["n_rows"] == 3 and sb["multi_q"]["n_fields"] == 13
    assert sb["1q_short"]["n_rows"] == 2 and sb["1q_short"]["n_fields"] == 2
    assert sb["1q_long"]["n_rows"] == 2 and sb["1q_long"]["n_fields"] == 2
    assert set(sb["multi_q"]["per_dataset"].keys()) == {"ACOS", "BFCL", "ContractNLI"}

    # 1q controls match identically across packed / independent / shared_prefix_fork
    for b1q in ("1q_short", "1q_long"):
        assert sb[b1q]["deltas"]["independent_minus_packed"]["macro_row_score_delta"] == 0.0
        assert sb[b1q]["deltas"]["shared_prefix_fork_minus_independent"]["macro_row_score_delta"] == 0.0

    # Parity check between independent and shared_prefix_fork across ALL rows & slices
    parity = cmp_rep["parity_independent_vs_shared_prefix_fork"]
    assert parity["n_questions_compared"] == 17
    assert parity["max_abs_logit_diff"] <= 1e-4
    assert parity["all_close_1e4"] is True
    assert len(cmp_rep["per_row_deltas"]) == len(fixed1k_rows)

    # Verify predict_qwen4_clef_rows wrapper passes eval_packing_mode cleanly
    probs_ind, lat_ind = predict_qwen4_clef_rows(
        clef, proc, [{"state": r["state"], "questions": [{"qid": k, "question": v["instructions"], "options": v.get("criteria") or {"false": "No", "true": "Yes"}, "kind": v["type"]} for k, v in r["questions"].items()]} for r in fixed1k_rows],
        device=torch.device("cpu"), batch_size=2, eval_packing_mode="independent",
    )
    probs_fork, _ = predict_qwen4_clef_rows(
        clef, proc, [{"state": r["state"], "questions": [{"qid": k, "question": v["instructions"], "options": v.get("criteria") or {"false": "No", "true": "Yes"}, "kind": v["type"]} for k, v in r["questions"].items()]} for r in fixed1k_rows],
        device=torch.device("cpu"), batch_size=2, eval_packing_mode="shared_prefix_fork",
    )
    assert len(probs_ind) == len(probs_fork) == len(fixed1k_rows)
    assert len(lat_ind) == len(fixed1k_rows)


def test_qwen4_real_transformers_dynamic_cache_shared_prefix_fork() -> None:
    """Verify real `transformers==5.26.0` `Qwen4MoeForConditionalGeneration` (`DynamicCache` + `LinearAttentionLayer` + `DynamicCompressedLayer` + `PLE`)."""
    qwen4_cfg_mod = pytest.importorskip("transformers.models.qwen4_moe.configuration_qwen4_moe")
    qwen4_mod = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

    tcfg = qwen4_cfg_mod.Qwen4MoeTextConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=8,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=16,
        indexer_compress_ratio=4,
        ple_layer_ids=[1, 2, 3],
        ple_embed_dim=32,
        heads_per_ngram=2,
        ngram_size=3,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        eos_token_id=2,
        pad_token_id=0,
    )
    bb_cfg = qwen4_cfg_mod.Qwen4MoeConfig(
        text_config=tcfg.to_dict(),
        vision_config={"depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2, "out_hidden_size": 32},
    )
    torch.manual_seed(101)
    bb = qwen4_mod.Qwen4MoeForConditionalGeneration(bb_cfg).eval()
    clef_cfg = HerbQwen4ClefConfig.from_backbone_config(bb.config, head_width=24, sab_heads=4, sab_ffn=48)
    clef = HerbQwen4Clef(bb, clef_cfg).eval()
    proc = _MockQwen4Processor()

    row = {
        "state": "Real Qwen4Moe DynamicCache shared state context with non-aligned token count.",
        "questions": [
            {"qid": "q0", "question": "Check branch zero?", "options": {"a": "Option A", "b": "Option B"}, "kind": "choice"},
            {"qid": "q1", "question": "Check branch one?", "options": {"a": "Yes", "b": "No", "c": "Maybe"}, "kind": "choice"},
            {"qid": "q2", "question": "Verify boolean condition?", "options": {"false": "False", "true": "True"}, "kind": "noul"},
        ],
    }
    res_ind = predict_qwen4_clef_rows_detailed(
        clef, proc, [row], device=torch.device("cpu"), batch_size=1, apply_calibration=False, eval_packing_mode="independent"
    )
    res_fork = predict_qwen4_clef_rows_detailed(
        clef, proc, [row], device=torch.device("cpu"), batch_size=1, apply_calibration=False, eval_packing_mode="shared_prefix_fork"
    )
    assert res_fork["cache_fallback_rows"] == 0
    max_diff = max(
        abs(va - vb)
        for la, lb in zip(res_ind["logits"][0], res_fork["logits"][0])
        for va, vb in zip(la, lb)
    )
    assert max_diff <= 1e-4, f"Real Qwen4Moe DynamicCache parity diff {max_diff} > 1e-4"


def test_qwen4_zero_prefix_and_singleton_padding_and_notimpl_clone_fallback() -> None:
    torch.manual_seed(77)
    cfg_bb = _ToyQwen4Config(hidden_size=24, num_hidden_layers=40, hc_count=4)
    bb = _HybridCausalQwen4ForConditionalGeneration(cfg_bb)
    clef = HerbQwen4Clef(
        bb,
        HerbQwen4ClefConfig.from_backbone_config(bb.config, head_width=24, sab_heads=4, sab_ffn=48),
    ).eval()

    # 1. Zero-common-prefix tokenizer (different first token on empty state) & singleton padding (leading/trailing 0s)
    class _ZeroPrefixAndPadProcessor:
        def __init__(self, emit_singleton_padding: bool) -> None:
            self.emit_singleton_padding = emit_singleton_padding
            self.tokenizer = _MockTiktokenTokenizer()
            self._call_n = 0

        def apply_chat_template(
            self, convs: list[list[dict[str, Any]]], tokenize: bool = True, return_dict: bool = True, padding: bool = True, **_kw: Any
        ) -> dict[str, torch.Tensor]:
            texts = ["".join(p["text"] for p in msgs[-1]["content"] if isinstance(p, dict) and p.get("type") == "text") for msgs in convs]
            if not self.emit_singleton_padding:
                # Strip BOS=1 and inject a per-call distinct prefix token so l_common == 0 when state is empty
                seqs = []
                for t in texts:
                    self._call_n += 1
                    seqs.append([100 + self._call_n] + [16 + (ord(ch) % 128) for ch in t] + [2])
                mx = max(len(s) for s in seqs)
                padded = [s + [0] * (mx - len(s)) for s in seqs]
                mask = [[1] * len(s) + [0] * (mx - len(s)) for s in seqs]
                return {"input_ids": torch.tensor(padded, dtype=torch.long), "attention_mask": torch.tensor(mask, dtype=torch.long)}
            enc = self.tokenizer(texts, padding=padding, return_tensors="pt")
            # Append trailing pad token even for batch=1 so attention_mask is not all ones
            ids = torch.cat([enc["input_ids"], torch.zeros((enc["input_ids"].shape[0], 1), dtype=torch.long)], dim=1)
            mask = torch.cat([enc["attention_mask"], torch.zeros((enc["attention_mask"].shape[0], 1), dtype=torch.long)], dim=1)
            return {"input_ids": ids, "attention_mask": mask}

    row_empty_state = {
        "state": "",
        "questions": [
            {"qid": "q0", "question": "First choice?", "options": {"a": "Yes", "b": "No"}, "kind": "choice"},
            {"qid": "q1", "question": "Second choice?", "options": {"a": "Left", "b": "Right"}, "kind": "choice"},
        ],
    }

    for emit_pad in (False, True):
        proc_edge = _ZeroPrefixAndPadProcessor(emit_singleton_padding=emit_pad)
        prep = prepare_qwen4_shared_prefix_row(proc_edge, row_empty_state)
        assert prep["l_common"] == 0
        assert len(prep["suffix_inputs_list"]) == 2
        assert len(prep["independent_batches"]) == 2

        res_fork = clef.forward_shared_prefix_fork(
            prefix_inputs=prep["prefix_inputs"],
            suffix_inputs_list=prep["suffix_inputs_list"],
            question_spans=prep["question_spans"],
            option_spans=prep["option_spans"],
            q_types=prep["q_types"],
            fallback_to_independent=True,
            independent_batches=prep["independent_batches"],
        )
        assert res_fork["cache_fallback"] is True
        assert res_fork["cache_fallback_reason"] == "zero_common_prefix"
        res_ind = clef.forward_independent(prep["independent_batches"])
        assert torch.allclose(res_fork["logits"], res_ind["logits"], atol=1e-6)

        # Also test passing suffix_inputs_list directly without independent_batches
        res_fork_no_ind = clef.forward_shared_prefix_fork(
            prefix_inputs=prep["prefix_inputs"],
            suffix_inputs_list=prep["suffix_inputs_list"],
            question_spans=prep["question_spans"],
            option_spans=prep["option_spans"],
            q_types=prep["q_types"],
            fallback_to_independent=True,
            independent_batches=None,
        )
        assert res_fork_no_ind["cache_fallback"] is True
        assert torch.allclose(res_fork_no_ind["logits"], res_ind["logits"], atol=1e-6)

    # 2. Cache `.clone()` raising NotImplementedError / RuntimeError converts cleanly to CacheCloneError & falls back
    class _NotImplCloneCache(_MutableHybridCache):
        def clone(self):
            raise NotImplementedError("cache clone unsupported on this cache type")

    with pytest.raises(CacheCloneError, match="clone\\(\\) failed"):
        clone_qwen4_cache(_NotImplCloneCache(list(cfg_bb.text_config.layer_types)))

    class _NotImplCacheTrunk(nn.Module):
        def __init__(self, inner: _HybridCausalQwen4Model) -> None:
            super().__init__()
            self.language_model = inner.language_model

        def forward(self, input_ids: torch.LongTensor, attention_mask: torch.Tensor | None = None, **_kw: Any):
            res = self.language_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
            c = res["cache"]
            wrapped = _NotImplCloneCache(list(cfg_bb.text_config.layer_types))
            wrapped.layers = c.layers
            return {"last_hidden_state": res["last_hidden_state"], "cache": wrapped}

    bb_ni = _HybridCausalQwen4ForConditionalGeneration(cfg_bb)
    bb_ni.load_state_dict(bb.state_dict())
    bb_ni.model = _NotImplCacheTrunk(bb_ni.model)
    clef_ni = HerbQwen4Clef(bb_ni, clef.config).eval()
    clef_ni.head.load_state_dict(clef.head.state_dict())

    proc = _MockQwen4Processor()
    row_shared = {
        "state": "Shared prefix state for NotImplementedError clone fallback.",
        "questions": row_empty_state["questions"],
    }
    prep_ni = prepare_qwen4_shared_prefix_row(proc, row_shared)
    assert prep_ni["l_common"] > 0

    with pytest.raises(CacheCloneError, match="clone\\(\\) failed"):
        clef_ni.forward_shared_prefix_fork(
            prefix_inputs=prep_ni["prefix_inputs"],
            suffix_inputs_list=prep_ni["suffix_inputs_list"],
            question_spans=prep_ni["question_spans"],
            option_spans=prep_ni["option_spans"],
            q_types=prep_ni["q_types"],
            fallback_to_independent=False,
            independent_batches=prep_ni["independent_batches"],
        )

    res_ni_fb = clef_ni.forward_shared_prefix_fork(
        prefix_inputs=prep_ni["prefix_inputs"],
        suffix_inputs_list=prep_ni["suffix_inputs_list"],
        question_spans=prep_ni["question_spans"],
        option_spans=prep_ni["option_spans"],
        q_types=prep_ni["q_types"],
        fallback_to_independent=True,
        independent_batches=prep_ni["independent_batches"],
    )
    assert res_ni_fb["cache_fallback"] is True
    assert "clone() failed" in res_ni_fb["cache_fallback_reason"]
    ind_ref = clef_ni.forward_independent(prep_ni["independent_batches"])
    assert torch.allclose(res_ni_fb["logits"], ind_ref["logits"], atol=1e-6)


def test_qwen4_compare_mode_reordered_expected_vs_questions_qid_mapping(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import eval_qwen4_clef_fixed1k as ev_mod

    torch.manual_seed(88)
    cfg_bb = _ToyQwen4Config(hidden_size=24, num_hidden_layers=40, hc_count=4)
    bb = _HybridCausalQwen4ForConditionalGeneration(cfg_bb)
    clef = HerbQwen4Clef(
        bb,
        HerbQwen4ClefConfig.from_backbone_config(bb.config, head_width=24, sab_heads=4, sab_ffn=48),
    ).eval()
    proc = _MockQwen4Processor()

    # `questions` order is [q0, q1, q2], while `expected` order is intentionally reversed/rotated [q2, q0, q1]
    row = {
        "_evaluation": {"run_id": "reordered_row_1", "dataset": "BFCL", "catalog_id": 33},
        "state": "Tool context state.",
        "questions": {
            "q0": {"type": "choice", "instructions": "Q0?", "criteria": {"a": "A", "b": "B"}},
            "q1": {"type": "choice", "instructions": "Q1?", "criteria": {"c": "C", "d": "D"}},
            "q2": {"type": "choice", "instructions": "Q2?", "criteria": {"e": "E", "f": "F"}},
        },
        "expected": {"q2": "e", "q0": "a", "q1": "c"},
    }

    orig_predict = ev_mod.predict_qwen4_clef_rows_detailed
    perturbs = [0.001, 0.002, 0.003]  # in questions order: q0->0.001, q1->0.002, q2->0.003

    def _patched_predict(model, processor, packed_rows, **kwargs):
        out = orig_predict(model, processor, packed_rows, **kwargs)
        if kwargs.get("eval_packing_mode") == "shared_prefix_fork":
            new_logits = []
            for row_qs in out["logits"]:
                new_logits.append(
                    [[v + perturbs[qi] for v in q_ls] for qi, q_ls in enumerate(row_qs)]
                )
            out["logits"] = new_logits
        return out

    monkeypatch.setattr(ev_mod, "predict_qwen4_clef_rows_detailed", _patched_predict)
    cmp_rep = run_qwen4_clef_packing_comparison(
        clef,
        proc,
        [row],
        device=torch.device("cpu"),
        max_seq_len=2048,
        batch_size=1,
        out_dir=tmp_path / "cmp_reordered",
    )
    fields = cmp_rep["per_row_deltas"][0]["fields"]
    by_qid = {f["qid"]: f for f in fields}
    assert [f["qid"] for f in fields] == ["q2", "q0", "q1"]
    assert by_qid["q0"]["max_abs_logit_diff_ind_vs_fork"] == pytest.approx(0.001, abs=1e-5)
    assert by_qid["q1"]["max_abs_logit_diff_ind_vs_fork"] == pytest.approx(0.002, abs=1e-5)
    assert by_qid["q2"]["max_abs_logit_diff_ind_vs_fork"] == pytest.approx(0.003, abs=1e-5)


def test_qwen4_autocast_precision_parity_across_independent_fork_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import testforge.modeling.herb_qwen4_clef as hqc_mod

    torch.manual_seed(123)
    cfg_bb = _ToyQwen4Config(hidden_size=24, num_hidden_layers=40, hc_count=4)
    bb = _HybridCausalQwen4ForConditionalGeneration(cfg_bb)
    clef = HerbQwen4Clef(
        bb,
        HerbQwen4ClefConfig.from_backbone_config(bb.config, head_width=24, sab_heads=4, sab_ffn=48),
    ).eval()
    proc = _MockQwen4Processor()

    autocast_records: list[tuple[bool, torch.dtype]] = []
    orig_lm_forward = bb.model.language_model.forward

    def _probing_lm_forward(*args: Any, **kwargs: Any):
        autocast_records.append((bool(torch.is_autocast_enabled("cpu")), torch.get_autocast_dtype("cpu")))
        return orig_lm_forward(*args, **kwargs)

    bb.model.language_model.forward = _probing_lm_forward  # type: ignore[method-assign]

    row = {
        "state": "Autocast parity state context with shared tokens.",
        "questions": [
            {"qid": "q0", "question": "First decision?", "options": {"a": "Alpha", "b": "Beta"}, "kind": "choice"},
            {"qid": "q1", "question": "Second decision?", "options": {"a": "Gamma", "b": "Delta"}, "kind": "choice"},
        ],
    }
    prep = prepare_qwen4_shared_prefix_row(proc, row)
    assert prep["l_common"] > 0

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        # 1. Normal forward_independent
        autocast_records.clear()
        res_ind = clef.forward_independent(prep["independent_batches"])
        assert len(autocast_records) == 2
        assert all(rec == (True, torch.bfloat16) for rec in autocast_records)

        # 2. Normal forward_shared_prefix_fork (1 prefix + 2 suffix branches)
        autocast_records.clear()
        res_fork = clef.forward_shared_prefix_fork(
            prefix_inputs=prep["prefix_inputs"],
            suffix_inputs_list=prep["suffix_inputs_list"],
            question_spans=prep["question_spans"],
            option_spans=prep["option_spans"],
            q_types=prep["q_types"],
            fallback_to_independent=True,
            independent_batches=prep["independent_batches"],
        )
        assert res_fork["cache_fallback"] is False
        assert len(autocast_records) == 3
        assert all(rec == (True, torch.bfloat16) for rec in autocast_records)
        assert torch.allclose(res_fork["logits"], res_ind["logits"], atol=1e-4)

        # 3. Early CacheCloneError fallback (fails on qi == 0)
        orig_clone = hqc_mod.clone_qwen4_cache
        monkeypatch.setattr(hqc_mod, "clone_qwen4_cache", lambda _c: (_ for _ in ()).throw(CacheCloneError("early fail")))
        autocast_records.clear()
        res_early_fb = clef.forward_shared_prefix_fork(
            prefix_inputs=prep["prefix_inputs"],
            suffix_inputs_list=prep["suffix_inputs_list"],
            question_spans=prep["question_spans"],
            option_spans=prep["option_spans"],
            q_types=prep["q_types"],
            fallback_to_independent=True,
            independent_batches=prep["independent_batches"],
        )
        assert res_early_fb["cache_fallback"] is True
        assert all(rec == (True, torch.bfloat16) for rec in autocast_records)
        assert torch.allclose(res_early_fb["logits"], res_ind["logits"], atol=1e-6)

        # 4. Late CacheCloneError fallback (succeeds on qi == 0, fails on qi == 1)
        clone_calls = {"n": 0}

        def _fail_on_second_clone(cache_obj: Any) -> Any:
            clone_calls["n"] += 1
            if clone_calls["n"] >= 2:
                raise CacheCloneError("late fail on branch 1")
            return orig_clone(cache_obj)

        monkeypatch.setattr(hqc_mod, "clone_qwen4_cache", _fail_on_second_clone)
        autocast_records.clear()
        res_late_fb = clef.forward_shared_prefix_fork(
            prefix_inputs=prep["prefix_inputs"],
            suffix_inputs_list=prep["suffix_inputs_list"],
            question_spans=prep["question_spans"],
            option_spans=prep["option_spans"],
            q_types=prep["q_types"],
            fallback_to_independent=True,
            independent_batches=prep["independent_batches"],
        )
        assert res_late_fb["cache_fallback"] is True
        assert "late fail on branch 1" in res_late_fb["cache_fallback_reason"]
        assert all(rec == (True, torch.bfloat16) for rec in autocast_records)
        assert torch.allclose(res_late_fb["logits"], res_ind["logits"], atol=1e-6)


def test_qwen4_compare_separates_actual_fork_vs_fallback_and_single_q_metrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import testforge.modeling.herb_qwen4_clef as hqc_mod

    torch.manual_seed(202)
    cfg_bb = _ToyQwen4Config(hidden_size=24, num_hidden_layers=40, hc_count=4)
    bb = _HybridCausalQwen4ForConditionalGeneration(cfg_bb)
    clef = HerbQwen4Clef(
        bb,
        HerbQwen4ClefConfig.from_backbone_config(bb.config, head_width=24, sab_heads=4, sab_ffn=48),
    ).eval()
    proc = _MockQwen4Processor()

    rows: list[dict[str, Any]] = [
        {
            "_evaluation": {"run_id": "fork_row_acos", "dataset": "ACOS", "catalog_id": 101},
            "state": "Review: Display is crisp and battery lasts all day.",
            "questions": {
                "q0": {"type": "choice", "instructions": "Display?", "criteria": {"neg": "Neg", "pos": "Pos"}},
                "q1": {"type": "choice", "instructions": "Battery?", "criteria": {"neg": "Neg", "pos": "Pos"}},
                "q2": {"type": "noul", "instructions": "Overall positive?"},
            },
            "expected": {"q0": "pos", "q1": "pos", "q2": True},
        },
        {
            "_evaluation": {"run_id": "fb_row_cnli", "dataset": "ContractNLI", "catalog_id": 102},
            "state": "FORCE_FALLBACK Clause: Confidential documents expire in 5 years.",
            "questions": {
                "q0": {"type": "choice", "instructions": "Clause A?", "criteria": {"entail": "Yes", "contra": "No"}},
                "q1": {"type": "choice", "instructions": "Clause B?", "criteria": {"entail": "Yes", "contra": "No"}},
            },
            "expected": {"q0": "entail", "q1": "entail"},
        },
        {
            "_evaluation": {"run_id": "single_row_1", "dataset": "GSM8K", "catalog_id": 104},
            "state": "3 + 5 = 8.",
            "questions": {"q0": {"type": "choice", "instructions": "Sum?", "criteria": {"8": "Eight", "9": "Nine"}}},
            "expected": {"q0": "8"},
        },
    ]

    # Force CacheCloneError ONLY on fb_row_cnli during shared_prefix_fork so we exercise actual fork + fallback + single_q in one panel
    orig_prepare_sp = hqc_mod.prepare_qwen4_shared_prefix_row
    orig_fwd_fork = clef.forward_shared_prefix_fork

    def _tag_prepare(processor: Any, row_obj: Mapping[str, Any], **kw: Any) -> dict[str, Any]:
        prep = orig_prepare_sp(processor, row_obj, **kw)
        if "FORCE_FALLBACK" in str(row_obj.get("state", "")):
            # Simulate unclonable zero-common-prefix fallback on just this row
            prep["l_common"] = 0
            prep["prefix_inputs"] = {}
            prep["suffix_inputs_list"] = [dict(b["model_inputs"]) for b in prep["independent_batches"]]
            prep["question_spans"] = [b["question_spans"][0] for b in prep["independent_batches"]]
            prep["option_spans"] = [list(b["option_spans"][0]) for b in prep["independent_batches"]]
        return prep

    import eval_qwen4_clef_fixed1k as ev_mod
    monkeypatch.setattr(ev_mod, "prepare_qwen4_shared_prefix_row", _tag_prepare)

    cmp_rep = run_qwen4_clef_packing_comparison(
        clef,
        proc,
        rows,
        device=torch.device("cpu"),
        max_seq_len=2048,
        batch_size=1,
        out_dir=tmp_path / "cmp_sep",
    )

    fvb = cmp_rep["fork_vs_fallback_breakout"]
    assert fvb["fork_only"]["n_rows"] == 1
    assert fvb["fork_only"]["n_questions"] == 3
    assert fvb["fork_only"]["n_fields"] == 3
    assert fvb["fork_only"]["parity_independent_vs_shared_prefix_fork"]["n_questions_compared"] == 3
    assert fvb["fork_only"]["parity_independent_vs_shared_prefix_fork"]["max_abs_logit_diff"] <= 1e-4

    assert fvb["fallback_only"]["n_rows"] == 1
    assert fvb["fallback_only"]["n_questions"] == 2
    assert fvb["fallback_only"]["n_fields"] == 2
    assert fvb["fallback_only"]["parity_independent_vs_shared_prefix_fork"]["n_questions_compared"] == 2
    assert fvb["fallback_only"]["parity_independent_vs_shared_prefix_fork"]["max_abs_logit_diff"] <= 1e-6

    assert fvb["single_q_only"]["n_rows"] == 1
    assert fvb["single_q_only"]["n_questions"] == 1
    assert fvb["fallback_or_single_q"]["n_rows"] == 2
    assert fvb["fallback_or_single_q"]["n_questions"] == 3

    lat = cmp_rep["per_path_latency_ms"]
    assert lat["independent"]["n_rows"] == 3 and lat["independent"]["n_questions"] == 6
    assert lat["fork_serial_suffix_actual"]["n_rows"] == 1 and lat["fork_serial_suffix_actual"]["n_questions"] == 3
    assert lat["fallback_independent"]["n_rows"] == 1 and lat["fallback_independent"]["n_questions"] == 2
    assert lat["single_q"]["n_rows"] == 1 and lat["single_q"]["n_questions"] == 1
    assert "serially" in lat["latency_note"].lower()
    assert "132 ms" in lat["latency_note"]

    paths_by_rid = {r["run_id"]: r["shared_prefix_fork_path"] for r in cmp_rep["per_row_deltas"]}
    assert paths_by_rid == {
        "fork_row_acos": "fork_serial_suffix_actual",
        "fb_row_cnli": "fallback_independent",
        "single_row_1": "single_q",
    }
    _ = orig_fwd_fork


def test_shared_state_isolated_mask_and_position_ids() -> None:
    mask = build_shared_state_isolated_attention_mask(3, [2, 4], dtype=torch.float32)
    assert mask.shape == (1, 1, 9, 9)
    allowed = (mask[0, 0] == 0.0)
    disallowed_val = float(torch.finfo(torch.float32).min)
    assert torch.all(mask[0, 0][~allowed] == disallowed_val)

    # Prefix [0..3) is strictly causal
    assert torch.equal(allowed[:3, :3], torch.tril(torch.ones((3, 3), dtype=torch.bool)))
    assert not torch.any(allowed[:3, 3:])

    # Branch 0 [3..5) sees prefix [0..3) and causal self, zero attention to branch 1 [5..9)
    assert torch.all(allowed[3:5, :3])
    assert torch.equal(allowed[3:5, 3:5], torch.tril(torch.ones((2, 2), dtype=torch.bool)))
    assert not torch.any(allowed[3:5, 5:9])

    # Branch 1 [5..9) sees prefix [0..3) and causal self, zero attention to branch 0 [3..5)
    assert torch.all(allowed[5:9, :3])
    assert not torch.any(allowed[5:9, 3:5])
    assert torch.equal(allowed[5:9, 5:9], torch.tril(torch.ones((4, 4), dtype=torch.bool)))

    # Key padding mask hides padded prefix token 0 without breaking causal/branch isolation
    p_mask = torch.tensor([[0, 1, 1]], dtype=torch.long)
    mask_pad = build_shared_state_isolated_attention_mask(
        3, [2, 2], prefix_attention_mask=p_mask, dtype=torch.float32
    )
    assert not bool((mask_pad[0, 0, 3:, 0] == 0.0).any())
    assert torch.all(mask_pad[0, 0, 3:, 1:3] == 0.0)

    # RoPE position_ids reset cleanly per branch (+ rope_delta for multimodal)
    pos = build_shared_state_isolated_position_ids(3, [2, 4], rope_delta=5)
    assert pos.shape == (1, 9)
    assert pos[0].tolist() == [0, 1, 2, 8, 9, 8, 9, 10, 11]


def test_shared_state_isolated_pure_attention_add_reorder_and_counterfactual() -> None:
    torch.manual_seed(77)
    pure_layers = ["full_attention"] * 40
    cfg_pure = _ToyQwen4Config(hidden_size=24, num_hidden_layers=40, hc_count=4, layer_types=pure_layers)
    bb = _HybridCausalQwen4ForConditionalGeneration(cfg_pure)
    clef = HerbQwen4Clef(
        bb,
        HerbQwen4ClefConfig.from_backbone_config(bb.config, head_width=24, sab_heads=4, sab_ffn=48),
    ).eval()
    proc = _MockQwen4Processor()

    q_a = {"qid": "qa", "question": "Routing lane?", "options": {"a": "Alpha", "b": "Beta"}, "kind": "choice"}
    q_b = {"qid": "qb", "question": "Severity?", "options": {"low": "Low", "high": "High"}, "kind": "choice"}
    q_c = {"qid": "qc", "question": "Requires escalation?", "kind": "noul"}

    state_primary = "Evidence block: sensor readings show stable baseline voltage and nominal temperature."
    row_1q = {"state": state_primary, "questions": [q_a]}
    row_3q = {"state": state_primary, "questions": [q_a, q_b, q_c]}
    row_3q_reordered = {"state": state_primary, "questions": [q_c, q_a, q_b]}

    prep_1q = prepare_qwen4_shared_prefix_row(proc, row_1q)
    prep_3q = prepare_qwen4_shared_prefix_row(proc, row_3q)
    prep_re = prepare_qwen4_shared_prefix_row(proc, row_3q_reordered)

    # Independent 1q ground truth for each question
    ind_ref = clef.forward_independent(prep_3q["independent_batches"])
    ind_probs = torch.softmax(ind_ref["logits"].masked_fill(~ind_ref["opt_mask"], -1e4), dim=-1)

    bb.lm_head_calls = 0
    bb.model.language_model.call_log.clear()
    res_1q = clef.forward_shared_state_isolated(
        prefix_inputs=prep_1q["prefix_inputs"],
        suffix_inputs_list=prep_1q["suffix_inputs_list"],
        question_spans=prep_1q["question_spans"],
        option_spans=prep_1q["option_spans"],
        q_types=prep_1q["q_types"],
    )
    res_3q = clef.forward_shared_state_isolated(
        prefix_inputs=prep_3q["prefix_inputs"],
        suffix_inputs_list=prep_3q["suffix_inputs_list"],
        question_spans=prep_3q["question_spans"],
        option_spans=prep_3q["option_spans"],
        q_types=prep_3q["q_types"],
    )
    res_re = clef.forward_shared_state_isolated(
        prefix_inputs=prep_re["prefix_inputs"],
        suffix_inputs_list=prep_re["suffix_inputs_list"],
        question_spans=prep_re["question_spans"],
        option_spans=prep_re["option_spans"],
        q_types=prep_re["q_types"],
    )

    assert bb.lm_head_calls == 0
    # Exactly 1 backbone forward per isolated row call
    assert len(bb.model.language_model.call_log) == 3
    for out in (res_1q, res_3q, res_re):
        assert out["isolated_single_pass"] is True
        assert out["cache_fallback"] is False
        assert out["has_linear_attention_layers"] is False
        assert out["exact_isolation_guaranteed"] is True

    # 1. Question add invariance ([Q_a] vs [Q_a, Q_b, Q_c]) + exact match to independent 1q
    diff_1q_vs_ind = (res_1q["logits"][0, :2] - ind_ref["logits"][0, :2]).abs().max().item()
    diff_3q_vs_ind = (res_3q["logits"] - ind_ref["logits"]).abs().max().item()
    assert diff_1q_vs_ind < 1e-4
    assert diff_3q_vs_ind < 1e-4

    probs_3q = torch.softmax(res_3q["logits"].masked_fill(~res_3q["opt_mask"], -1e4), dim=-1)
    assert (probs_3q - ind_probs).abs().max().item() < 1e-4

    # 2. Question reorder invariance ([Q_a, Q_b, Q_c] vs [Q_c, Q_a, Q_b])
    reordered_to_orig = [1, 2, 0]  # [q_c, q_a, q_b] -> [q_a, q_b, q_c]
    for orig_i, re_i in enumerate(reordered_to_orig):
        k_opts = int(ind_ref["q_num_opts"][orig_i].item())
        n_eff = max(1, k_opts)  # noul stores its single binary logit at column 0 with k_opts == 0
        d_re = (res_re["logits"][re_i, :n_eff] - ind_ref["logits"][orig_i, :n_eff]).abs().max().item()
        assert d_re < 1e-4
        if k_opts > 0:
            p_re = torch.softmax(res_re["logits"][re_i, :k_opts], dim=-1)
            assert (p_re - ind_probs[orig_i, :k_opts]).abs().max().item() < 1e-4
        else:
            p_re_noul = torch.sigmoid(res_re["logits"][re_i, 0])
            p_ind_noul = torch.sigmoid(ind_ref["logits"][orig_i, 0])
            assert abs(float(p_re_noul.item()) - float(p_ind_noul.item())) < 1e-4

    # 3. Counterfactual evidence sensitivity: perturbing [STATE] shifts/flips identically to 1q independent
    state_cf = "Evidence block: CRITICAL thermal overload detected! Emergency shutdown required immediately!"
    prep_cf = prepare_qwen4_shared_prefix_row(proc, {"state": state_cf, "questions": [q_a, q_b, q_c]})
    ind_cf = clef.forward_independent(prep_cf["independent_batches"])
    iso_cf = clef.forward_shared_state_isolated(
        prefix_inputs=prep_cf["prefix_inputs"],
        suffix_inputs_list=prep_cf["suffix_inputs_list"],
        question_spans=prep_cf["question_spans"],
        option_spans=prep_cf["option_spans"],
        q_types=prep_cf["q_types"],
    )
    assert (iso_cf["logits"] - ind_cf["logits"]).abs().max().item() < 1e-4
    delta_ind = (ind_cf["logits"] - ind_ref["logits"]).abs().max().item()
    delta_iso = (iso_cf["logits"] - res_3q["logits"]).abs().max().item()
    assert delta_ind > 1e-3 and abs(delta_iso - delta_ind) < 1e-4

    # 4. Zero-prefix fallback dispatches cleanly to independent
    empty_pref = {"input_ids": prep_3q["prefix_inputs"]["input_ids"][:, :0]}
    fb_res = clef.forward_shared_state_isolated(
        prefix_inputs=empty_pref,
        suffix_inputs_list=[b["model_inputs"] for b in prep_3q["independent_batches"]],
        question_spans=[b["question_spans"][0] for b in prep_3q["independent_batches"]],
        option_spans=[list(b["option_spans"][0]) for b in prep_3q["independent_batches"]],
        q_types=prep_3q["q_types"],
        fallback_to_independent=True,
        independent_batches=prep_3q["independent_batches"],
    )
    assert fb_res["cache_fallback"] is True
    assert fb_res["isolated_single_pass"] is False
    assert (fb_res["logits"] - ind_ref["logits"]).abs().max().item() < 1e-6


def test_shared_state_isolated_hybrid_deltanet_recurrence_caveat() -> None:
    torch.manual_seed(91)
    # Hybrid Qwen4 config: 30 linear_attention (DeltaNet) + 10 full_attention (QSA)
    cfg_hyb = _ToyQwen4Config(hidden_size=24, num_hidden_layers=40, hc_count=4)
    bb = _HybridCausalQwen4ForConditionalGeneration(cfg_hyb)
    clef = HerbQwen4Clef(
        bb,
        HerbQwen4ClefConfig.from_backbone_config(bb.config, head_width=24, sab_heads=4, sab_ffn=48),
    ).eval()
    proc = _MockQwen4Processor()

    q0 = {"qid": "q0", "question": "Aspect A?", "options": {"neg": "Neg", "pos": "Pos"}, "kind": "choice"}
    q1 = {"qid": "q1", "question": "Aspect B?", "options": {"neg": "Neg", "pos": "Pos"}, "kind": "choice"}
    row_2q = {"state": "Review: fast delivery and clear docs.", "questions": [q0, q1]}
    row_rev = {"state": "Review: fast delivery and clear docs.", "questions": [q1, q0]}

    prep_2q = prepare_qwen4_shared_prefix_row(proc, row_2q)
    prep_rev = prepare_qwen4_shared_prefix_row(proc, row_rev)
    ind_ref = clef.forward_independent(prep_2q["independent_batches"])

    res_2q = clef.forward_shared_state_isolated(
        prefix_inputs=prep_2q["prefix_inputs"],
        suffix_inputs_list=prep_2q["suffix_inputs_list"],
        question_spans=prep_2q["question_spans"],
        option_spans=prep_2q["option_spans"],
        q_types=prep_2q["q_types"],
    )
    res_rev = clef.forward_shared_state_isolated(
        prefix_inputs=prep_rev["prefix_inputs"],
        suffix_inputs_list=prep_rev["suffix_inputs_list"],
        question_spans=prep_rev["question_spans"],
        option_spans=prep_rev["option_spans"],
        q_types=prep_rev["q_types"],
    )

    assert res_2q["isolated_single_pass"] is True
    assert res_2q["has_linear_attention_layers"] is True
    assert res_2q["exact_isolation_guaranteed"] is False
    assert "gateddeltanet" in res_2q["isolation_guarantee_note"].lower()

    # Branch 0 sees only [STATE], so it matches independent even on hybrid DeltaNet
    assert (res_2q["logits"][0] - ind_ref["logits"][0]).abs().max().item() < 1e-4
    # Branch 1 follows Branch 0 through sequential DeltaNet conv/recurrent state -> measurable leak!
    branch1_leak = (res_2q["logits"][1] - ind_ref["logits"][1]).abs().max().item()
    reorder_leak = (res_rev["logits"][1] - ind_ref["logits"][0]).abs().max().item()
    assert branch1_leak > 1e-4
    assert reorder_leak > 1e-4


def test_eval_shared_state_isolated_mode_and_latency_harness(tmp_path: Path) -> None:
    torch.manual_seed(55)
    pure_layers = ["full_attention"] * 40
    cfg_pure = _ToyQwen4Config(hidden_size=24, num_hidden_layers=40, hc_count=4, layer_types=pure_layers)
    bb = _HybridCausalQwen4ForConditionalGeneration(cfg_pure)
    clef = HerbQwen4Clef(
        bb,
        HerbQwen4ClefConfig.from_backbone_config(bb.config, head_width=24, sab_heads=4, sab_ffn=48),
    ).eval()
    proc = _MockQwen4Processor()

    parsed = build_eval_arg_parser().parse_args(
        [
            "--fixed1k", str(tmp_path / "f1k.jsonl.gz"),
            "--out-dir", str(tmp_path / "out"),
            "--out-json", str(tmp_path / "out.json"),
            "--eval-packing-mode", "shared_state_isolated",
        ]
    )
    assert parsed.eval_packing_mode == "shared_state_isolated"

    rows = [
        {
            "state": "Shared telemetry: CPU 42%, disk healthy, network nominal.",
            "questions": [
                {"qid": "q0", "question": "CPU okay?", "options": {"a": "Yes", "b": "No"}, "kind": "choice"},
                {"qid": "q1", "question": "Disk okay?", "options": {"a": "Yes", "b": "No"}, "kind": "choice"},
            ],
        },
        {
            "state": "Single question control row.",
            "questions": [
                {"qid": "q0", "question": "Valid?", "options": {"a": "Yes", "b": "No"}, "kind": "choice"},
            ],
        },
    ]

    prep_iso_0 = prepare_qwen4_shared_state_isolated_row(proc, rows[0])
    assert prep_iso_0["isolated_inputs"] is not None
    assert prep_iso_0["total_tokens"] == (
        prep_iso_0["l_common"] + sum(prep_iso_0["branch_lengths"])
    )

    det_ind = predict_qwen4_clef_rows_detailed(
        clef, proc, rows, device=torch.device("cpu"), max_seq_len=2048, batch_size=1,
        apply_calibration=False, eval_packing_mode="independent",
    )
    det_iso = predict_qwen4_clef_rows_detailed(
        clef, proc, rows, device=torch.device("cpu"), max_seq_len=2048, batch_size=4,
        apply_calibration=False, eval_packing_mode="shared_state_isolated",
    )
    assert det_iso["eval_packing_mode"] == "shared_state_isolated"
    assert det_iso["actual_isolated_rows"] == 1
    assert det_iso["single_q_rows"] == 1
    assert det_iso["cache_fallback_rows"] == 0
    assert det_iso["row_paths"] == ["shared_state_isolated_actual", "single_q"]
    for r_ind, r_iso in zip(det_ind["logits"], det_iso["logits"]):
        for l_ind, l_iso in zip(r_ind, r_iso):
            assert max(abs(a - b) for a, b in zip(l_ind, l_iso)) < 1e-4

    lat_report = measure_b200_clef_latency(
        clef, proc, device=torch.device("cpu"), reps=2, include_before_baseline=False
    )
    assert "clef_1q" in lat_report
    assert "clef_1p9q_single_pass" in lat_report
    iso_lat = lat_report["clef_1p9q_shared_state_isolated"]
    assert iso_lat["n_questions"] == 10
    assert iso_lat["batch_size"] == 1
    assert iso_lat["isolated_single_pass"] is True
    assert iso_lat["exact_isolation_guaranteed"] is True
    assert iso_lat["prefix_tokens"] > 0
    assert iso_lat["actual_tokens"] > lat_report["clef_1q"]["actual_tokens"]
    assert iso_lat["p50_ms"] > 0.0 and iso_lat["p95_ms"] >= iso_lat["p50_ms"]


def test_herb_pro_v2_lm_head_residual_step0_exact_match_and_save_load(tmp_path: Path) -> None:
    torch.manual_seed(11)
    bb = _HybridCausalQwen4ForConditionalGeneration()
    cfg = HerbQwen4ClefConfig.from_backbone_config(
        bb.config,
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
        hook_layer_scope="all_upper",
        use_lm_head_residual=True,
        alpha_clef_init=0.0,
        tau_lm_init=1.0,
    )
    assert cfg.hook_layer_scope == "all_upper"
    assert cfg.qsa_layer_indices == list(range(20, 40))

    clef = HerbQwen4Clef(backbone=bb, config=cfg).eval()
    assert float(clef.alpha_clef.item()) == 0.0
    assert float(clef.tau_lm.item()) == 1.0

    proc = _MockQwen4Processor()
    rows = [
        {
            "state": "Router telemetry shows node-3 thermal headroom at 12C.",
            "question": "Select thermal posture",
            "options": {"a": "Hold steady", "b": "Throttle 10%", "c": "Failover"},
            "kind": "choice",
        },
        {
            "state": "Router telemetry shows node-3 thermal headroom at 12C.",
            "question": "Is node-3 overheating right now?",
            "options": {"false": "No / False", "true": "Yes / True"},
            "kind": "noul",
        },
    ]
    batch = prepare_qwen4_decision_batch(proc, rows, max_seq_len=2048)
    opt_tids = build_option_token_ids_tensor(proc.tokenizer, batch["opt_keys"], batch["q_types"])

    with torch.inference_mode():
        # Reference exact raw `lm_head` option-token logprobs at final option span anchor
        bb_out = bb(input_ids=batch["model_inputs"]["input_ids"], attention_mask=batch["model_inputs"]["attention_mask"])
        anchors = [max(0, os_list[-1][1] - 1) for os_list in batch["option_spans"]]
        anchor_logits = torch.stack([bb_out.logits[ri, pos] for ri, pos in zip(batch["row_indices"], anchors)], dim=0)
        q_mask = torch.zeros((len(rows), int(opt_tids.shape[1])), dtype=torch.bool)
        for qi, keys in enumerate(batch["opt_keys"]):
            q_mask[qi, : len(keys)] = True
        ref_lm_lp = compute_option_logprobs_from_vocab_logits(anchor_logits, opt_tids, q_mask, batch["q_types"])

        out0 = clef(
            model_inputs=batch["model_inputs"],
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=batch["q_types"],
            row_indices=batch["row_indices"],
            option_token_ids=opt_tids,
        )
        for qi, keys in enumerate(batch["opt_keys"]):
            k = len(keys)
            diff = (out0["logits"][qi, :k] - ref_lm_lp[qi, :k]).abs().max().item()
            assert diff < 1e-6, f"Step-0 residual init must match raw lm_head exactly, got max diff {diff}"
            assert torch.allclose(out0["lm_logits"][qi, :k], ref_lm_lp[qi, :k], atol=1e-6)

        with torch.no_grad():
            clef.alpha_clef.fill_(0.75)
            clef.tau_lm.fill_(0.9)
        out_fused = clef(
            model_inputs=batch["model_inputs"],
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=batch["q_types"],
            row_indices=batch["row_indices"],
            option_token_ids=opt_tids,
        )

    ckpt_dir = tmp_path / "clef_res_ckpt"
    save_qwen4_clef_checkpoint(clef, ckpt_dir, extra_meta={"step": 1})
    bb2 = _HybridCausalQwen4ForConditionalGeneration()
    bb2.load_state_dict(bb.state_dict())
    clef2, cfg2 = load_qwen4_clef_checkpoint(ckpt_dir, backbone=bb2)
    assert cfg2.meta["step"] == 1 if hasattr(cfg2, "meta") else cfg2["meta"]["step"] == 1
    assert abs(float(clef2.alpha_clef.item()) - 0.75) < 1e-6
    assert abs(float(clef2.tau_lm.item()) - 0.9) < 1e-6
    with torch.inference_mode():
        out_reloaded = clef2.eval()(
            model_inputs=batch["model_inputs"],
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=batch["q_types"],
            row_indices=batch["row_indices"],
            option_token_ids=opt_tids,
        )
    assert torch.allclose(out_fused["logits"], out_reloaded["logits"], atol=1e-6)


def test_herb_pro_v2_targeted_lora_gradients_and_zero_wd_audit(tmp_path: Path) -> None:
    torch.manual_seed(17)
    bb_base = _HybridCausalQwen4ForConditionalGeneration()
    bb = _HybridCausalQwen4ForConditionalGeneration()
    bb.load_state_dict(bb_base.state_dict())

    cfg_no_lora = HerbQwen4ClefConfig.from_backbone_config(
        bb_base.config, head_width=24, sab_heads=4, sab_ffn=48, hook_layer_scope="all_upper", use_lora=False
    )
    cfg_lora = HerbQwen4ClefConfig.from_backbone_config(
        bb.config,
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
        hook_layer_scope="all_upper",
        use_lm_head_residual=True,
        use_lora=True,
        lora_r=4,
        lora_alpha=8.0,
        lora_layer_min=36,
    )
    clef_no_lora = HerbQwen4Clef(backbone=bb_base, config=cfg_no_lora).eval()
    clef = HerbQwen4Clef(backbone=bb, config=cfg_lora)
    clef.head.load_state_dict(clef_no_lora.head.state_dict(), strict=False)

    counts = clef.param_counts()
    assert counts["backbone_lora_trainable"] > 0
    assert counts["head_trainable"] > 0
    assert counts["backbone_trainable"] == 0
    assert counts["backbone_total"] > counts["backbone_lora_trainable"]
    # Ensure base weights remain strictly frozen while LoRA A/B are trainable
    for name, p in bb.named_parameters():
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            assert p.requires_grad, name
        else:
            assert not p.requires_grad, name

    proc = _MockQwen4Processor()
    row = {
        "state": "Disk queue latency jumped to 95ms on shard-2.",
        "question": "Should shard-2 shed background compaction?",
        "options": {"a": "Yes", "b": "No", "c": "Delay 5m"},
        "kind": "choice",
    }
    batch = prepare_qwen4_decision_batch(proc, [row], max_seq_len=2048)
    opt_tids = build_option_token_ids_tensor(proc.tokenizer, batch["opt_keys"], batch["q_types"])

    # Step 0 with lora_B=0 matches non-LoRA backbone taps identically
    with torch.inference_mode():
        taps_base = clef_no_lora.forward_backbone_qsa(batch["model_inputs"])
        taps_lora = clef.forward_backbone_qsa(batch["model_inputs"])
        for t0, t1 in zip(taps_base, taps_lora):
            assert torch.allclose(t0, t1, atol=1e-6)

    pgs = build_qwen4_clef_param_groups(clef, lr_lora=1e-4)
    assert audit_zero_wd_names(pgs) == []
    opt = torch.optim.AdamW(pgs)

    clef.train()
    target = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
    saw_head_grad = False
    saw_lora_a_grad = False
    saw_lora_b_grad = False
    for _step in range(3):
        opt.zero_grad(set_to_none=True)
        out = clef(
            model_inputs=batch["model_inputs"],
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=batch["q_types"],
            row_indices=batch["row_indices"],
            option_token_ids=opt_tids,
        )
        loss, _ = typed_proper_scoring_loss(out["logits"], target, out["opt_mask"], out["q_types"], out["q_num_opts"])
        loss.backward()
        if any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in clef.head.parameters()):
            saw_head_grad = True
        if any(n.endswith(".lora_A") and p.grad is not None and p.grad.abs().sum().item() > 0 for n, p in bb.named_parameters()):
            saw_lora_a_grad = True
        if any(n.endswith(".lora_B") and p.grad is not None and p.grad.abs().sum().item() > 0 for n, p in bb.named_parameters()):
            saw_lora_b_grad = True
        opt.step()

    assert saw_head_grad, "Clef head should receive non-zero gradient once alpha_clef unblocks after step 0"
    assert saw_lora_b_grad, "LoRA B should receive gradient once alpha_clef != 0"
    assert saw_lora_a_grad, "LoRA A should receive gradient once LoRA B != 0"

    # Verify save/load checkpoint round-trip preserves LoRA + head predictions
    ckpt_dir = tmp_path / "clef_lora_ckpt"
    save_qwen4_clef_checkpoint(clef, ckpt_dir, extra_meta={"step": 2})
    bb_reload = _HybridCausalQwen4ForConditionalGeneration()
    bb_reload.load_state_dict(bb_base.state_dict())
    clef_reloaded, _ = load_qwen4_clef_checkpoint(ckpt_dir, backbone=bb_reload)
    clef.eval()
    clef_reloaded.eval()
    with torch.inference_mode():
        o1 = clef(
            model_inputs=batch["model_inputs"],
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=batch["q_types"],
            row_indices=batch["row_indices"],
            option_token_ids=opt_tids,
        )
        o2 = clef_reloaded(
            model_inputs=batch["model_inputs"],
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=batch["q_types"],
            row_indices=batch["row_indices"],
            option_token_ids=opt_tids,
        )
    assert torch.allclose(o1["logits"], o2["logits"], atol=1e-6)


def test_herb_pro_v2_batched_prefix_fork_chunk_aligned_parity_and_invariants(tmp_path: Path) -> None:
    torch.manual_seed(29)
    bb = _HybridCausalQwen4ForConditionalGeneration()
    cfg = HerbQwen4ClefConfig.from_backbone_config(
        bb.config,
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
        hook_layer_scope="all_upper",
        use_lm_head_residual=True,
        alpha_clef_init=0.35,
    )
    clef = HerbQwen4Clef(backbone=bb, config=cfg).eval()
    proc = _MockQwen4Processor()

    q0 = {"qid": "q0", "question": "Primary cache state?", "options": {"a": "Warm", "b": "Cold"}, "kind": "choice"}
    q1 = {"qid": "q1", "question": "Did fallback engage?", "options": {"false": "No / False", "true": "Yes / True"}, "kind": "noul"}
    q2 = {"qid": "q2", "question": "Severity bucket?", "options": {"0": "Low", "1": "Med", "2": "High"}, "kind": "score"}

    row_2q = {"state": "Telemetry event alpha-14: cache=warm failover=inactive severity=low.", "questions": [q0, q1]}
    row_3q = {"state": row_2q["state"], "questions": [q0, q1, q2]}
    row_3q_reordered = {"state": row_2q["state"], "questions": [q2, q0, q1]}
    row_cf = {"state": "Counterfactual telemetry omega-99: cache=cold emergency=active critical.", "questions": [q0, q1, q2]}

    def _run_batched_fork(r: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        bb.model.language_model.call_log.clear()
        prep = prepare_qwen4_shared_prefix_row(proc, r, max_seq_len=2048)
        opt_tids = build_option_token_ids_tensor(proc.tokenizer, prep["opt_keys"], prep["q_types"])
        with torch.inference_mode():
            out = clef.forward_batched_prefix_fork(
                prefix_inputs=prep["prefix_inputs"],
                suffix_inputs_list=prep["suffix_inputs_list"],
                question_spans=prep["question_spans"],
                option_spans=prep["option_spans"],
                q_types=prep["q_types"],
                pad_prefix_to_chunk_size=64,
                option_token_ids=opt_tids,
            )
        return out, list(bb.model.language_model.call_log)

    def _run_ind_list(r: dict[str, Any]) -> torch.Tensor:
        prep = prepare_qwen4_shared_prefix_row(proc, r, max_seq_len=2048)
        opt_tids = build_option_token_ids_tensor(proc.tokenizer, prep["opt_keys"], prep["q_types"])
        with torch.inference_mode():
            out = clef.forward_independent(prep["independent_batches"], option_token_ids=opt_tids)
        return out["logits"]

    out_2q, log_2q = _run_batched_fork(row_2q)
    out_3q, log_3q = _run_batched_fork(row_3q)
    out_3q_re, _ = _run_batched_fork(row_3q_reordered)
    out_cf, _ = _run_batched_fork(row_cf)

    # Exactly 2 backbone calls: 1 chunk-aligned prefix [1, L_p%64==0] + 1 batched suffix [M, L_suf_max]
    assert len(log_2q) == 2
    assert log_2q[0]["bsz"] == 1 and out_2q["padded_prefix_tokens"] % 64 == 0
    assert log_2q[1]["bsz"] == 2 and out_2q["batched_prefix_fork"] is True
    assert len(log_3q) == 2 and log_3q[1]["bsz"] == 3
    assert out_3q["suffix_batch_shape"][0] == 3

    ind_2q = _run_ind_list(row_2q)
    ind_3q = _run_ind_list(row_3q)
    ind_cf = _run_ind_list(row_cf)

    # Exact < 1e-4 parity vs 1q independent + invariant under question add & reorder + counterfactual delta
    assert (out_2q["logits"][:, :2] - ind_2q[:, :2]).abs().max().item() < 1e-4
    assert (out_3q["logits"][:, :3] - ind_3q[:, :3]).abs().max().item() < 1e-4
    assert (out_3q_re["logits"][1, :2] - out_3q["logits"][0, :2]).abs().max().item() < 1e-4
    assert (out_3q_re["logits"][2, :2] - out_3q["logits"][1, :2]).abs().max().item() < 1e-4
    assert (out_3q_re["logits"][0, :3] - out_3q["logits"][2, :3]).abs().max().item() < 1e-4
    assert (out_cf["logits"][:, :3] - out_3q["logits"][:, :3]).abs().max().item() > 1e-3
    assert (out_cf["logits"][:, :3] - ind_cf[:, :3]).abs().max().item() < 1e-4

    # Eval harness integration & latency benchmark
    det_bfork = predict_qwen4_clef_rows_detailed(
        clef, proc, [row_3q], device=torch.device("cpu"), max_seq_len=2048, batch_size=4,
        apply_calibration=False, eval_packing_mode="batched_prefix_fork",
    )
    assert det_bfork["eval_packing_mode"] == "batched_prefix_fork"
    assert det_bfork["actual_batched_forked_rows"] == 1
    assert det_bfork["row_paths"] == ["batched_prefix_fork_actual"]

    lat = measure_b200_clef_latency(clef, proc, device=torch.device("cpu"), reps=2, include_before_baseline=False)
    assert lat["clef_1p9q_batched_prefix_fork"]["batched_prefix_fork"] is True
    assert lat["clef_1p9q_batched_prefix_fork"]["n_questions"] == 10

    # Mutating returned cache broadcast leaves original tensors intact; uncloneable tensor raises fallback
    c0 = _MutableHybridCache(["linear_attention", "full_attention"])
    c0.layers[0].conv_states[0] = torch.ones((1, 1, 8))
    c0.layers[1].keys = torch.ones((1, 4, 8))
    c0.layers[1].values = torch.ones((1, 4, 8))
    bc = broadcast_qwen4_cache(c0, 3)
    assert bc.layers[0].conv_states[0].shape[0] == 3
    bc.layers[1].keys[2].fill_(9.0)
    assert float(c0.layers[1].keys.max().item()) == 1.0


def test_herb_pro_v2_invariant_losses_kd_parquet_and_preflight_audit(tmp_path: Path) -> None:
    torch.manual_seed(37)
    bb = _HybridCausalQwen4ForConditionalGeneration()
    cfg = HerbQwen4ClefConfig.from_backbone_config(
        bb.config,
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
        hook_layer_scope="all_upper",
        use_lm_head_residual=True,
        alpha_clef_init=0.0,
        use_lora=True,
        lora_r=4,
        lora_alpha=8.0,
        lora_layer_min=36,
    )
    clef = HerbQwen4Clef(backbone=bb, config=cfg).train()
    proc = _MockQwen4Processor()

    c_item = {
        "state": "Alert 7: packet loss 4% on link-B.",
        "question": "Choose remediation",
        "options": {"a": "Reroute", "b": "Observe", "c": "Reset"},
        "kind": "choice",
        "gold_map": {"a": 0.9, "b": 0.05, "c": 0.05},
        "teacher_map": {"a": 0.85, "b": 0.1, "c": 0.05},
    }
    n_item = {
        "state": "Alert 7: packet loss 4% on link-B.",
        "question": "Is link-B degraded?",
        "options": {"false": "No / False", "true": "Yes / True"},
        "kind": "noul",
        "gold_map": {"false": 0.05, "true": 0.95},
        "teacher_map": {"false": 0.1, "true": 0.9},
    }

    import random
    rng = random.Random(42)
    step_loss, step_stats = compute_qwen4_clef_step_loss(
        clef,
        proc,
        [c_item, n_item],
        device=torch.device("cpu"),
        rng=rng,
        max_state_chars=0,
        max_seq_len=2048,
        beta_kd=0.35,
        tau_kd=2.0,
        brier_weight=0.1,
        rps_weight=0.1,
        js_weight=0.0,
        js_pairs=2,
        lwf_weight=0.1,
        tau_lwf=2.0,
        perm_kl_weight=0.1,
        noul_flip_weight=0.1,
        noul_flip_pairs=2,
        backward_scale=1.0,
    )
    assert float(step_loss.item()) > 0.0
    assert step_stats["lwf"] >= 0.0
    assert step_stats["perm_kl"] >= 0.0
    assert step_stats["noul_flip"] >= 0.0

    # Separate loss smoke checks
    js_l = compute_qwen4_permutation_consistency_loss(
        clef, proc, [c_item], device=torch.device("cpu"), rng=rng, max_seq_len=2048, mode="js"
    )
    assert float(js_l.item()) >= 0.0
    nf_l = compute_qwen4_noul_antisymmetry_loss(
        clef, proc, [n_item], device=torch.device("cpu"), max_seq_len=2048
    )
    assert float(nf_l.item()) >= 0.0
    lwf_l = compute_qwen4_lwf_kl_loss(
        torch.tensor([[1.0, -1.0, 0.0]]),
        torch.tensor([[0.8, -0.8, 0.0]]),
        torch.tensor([[True, True, True]]),
        torch.tensor([3]),
        tau=2.0,
    )
    assert float(lwf_l.item()) >= 0.0

    # PR #46 KD conversion drops cot_trace cleanly
    kd_rows = [
        {
            "id": "kd_1",
            "source": "qwen4_vqa_25k",
            "state": "Image scene with one bicycle.",
            "cot_trace": "SECRET_COT_TRACE_MUST_NOT_LEAK",
            "questions": {
                "q_cnt": {"type": "choice", "instructions": "How many bikes?", "criteria": {"a": "1", "b": "2", "c": "0"}},
                "q_has": {"type": "noul", "instructions": "Has helmet?", "criteria": {"true": "Yes", "false": "No"}},
            },
            "gold": {"q_cnt": {"value": "a"}, "q_has": {"value": False}},
            "teacher_probs": {"q_cnt": {"a": 0.92, "b": 0.05, "c": 0.03}},
        }
    ]
    clef_items = kd_tern_rows_to_clef_items(kd_rows)
    assert len(clef_items) == 2
    assert all("SECRET_COT_TRACE_MUST_NOT_LEAK" not in json.dumps(it) for it in clef_items)
    assert abs(clef_items[0]["teacher_map"]["a"] - 0.92) < 1e-6

    # Preflight audit positive & fail-closed exit code 2
    import pyarrow as pa
    import pyarrow.parquet as pq

    fw_json = tmp_path / "eval_firewall.json"
    fw_json.write_text(json.dumps({"case_ids": ["eval_0"]}), encoding="utf-8")
    f1k = tmp_path / "fixed1k.jsonl.gz"
    with gzip.open(f1k, "wt", encoding="utf-8") as fh:
        fh.write(json.dumps({"id": "eval_0", "state": "Eval state zero", "question": "Eval q?", "options": {"a": "1", "b": "2"}, "kind": "choice", "answer": "a"}) + "\n")
    sealed_jl = tmp_path / "sealed_gate.jsonl"
    sealed_jl.write_text(json.dumps({"id": "sealed_0", "state": "Sealed zero"}) + "\n", encoding="utf-8")
    cert_jl = tmp_path / "cert_manifest.jsonl"
    cert_jl.write_text(json.dumps({"id": "cert_0", "state": "Cert zero"}) + "\n", encoding="utf-8")

    kd_pq = tmp_path / "kd_train.parquet"
    tbl = pa.Table.from_pylist(
        [
            {
                "id": "train_0",
                "source": "qwen4_text_kd",
                "split": "train",
                "modality": "text",
                "kd_mode": "1tok_logprob",
                "valid_mass": 0.99,
                "state": "Train state zero",
                "questions": json.dumps({"q0": {"type": "choice", "instructions": "Train q?", "criteria": {"a": "1", "b": "2"}}}),
                "gold": json.dumps({"q0": {"value": "a"}}),
                "teacher_probs": json.dumps({"q0": {"a": 0.95, "b": 0.05}}),
                "cot_trace": "",
            }
        ]
    )
    pq.write_table(tbl, str(kd_pq))

    out_ok = tmp_path / "run_ok"
    rc_ok = train_qwen4_clef_main(
        [
            "--kd-parquet", str(kd_pq),
            "--eval-firewall", str(fw_json),
            "--fixed1k", str(f1k),
            "--sealed-gate", str(sealed_jl),
            "--cert-manifest", str(cert_jl),
            "--out-dir", str(out_ok),
            "--preflight-audit",
        ]
    )
    assert rc_ok == 0
    assert json.loads((out_ok / "preflight_audit.json").read_text(encoding="utf-8"))["gate_pass"] is True

    out_fail = tmp_path / "run_fail"
    rc_fail = train_qwen4_clef_main(
        [
            "--kd-parquet", str(kd_pq),
            "--allow-unprotected-no-firewall",
            "--out-dir", str(out_fail),
            "--preflight-audit",
        ]
    )
    assert rc_fail == 2

    # Combining unpopulated/missing --data-root alongside valid --kd-parquet must fail closed (exit 2)
    out_dr_fail = tmp_path / "run_dr_fail"
    rc_dr_fail = train_qwen4_clef_main(
        [
            "--data-root", str(tmp_path / "nonexistent_data_root"),
            "--kd-parquet", str(kd_pq),
            "--eval-firewall", str(fw_json),
            "--fixed1k", str(f1k),
            "--sealed-gate", str(sealed_jl),
            "--cert-manifest", str(cert_jl),
            "--out-dir", str(out_dr_fail),
            "--preflight-audit",
        ]
    )
    assert rc_dr_fail == 2


def test_herb_pro_v2_no_training_gate_exact_zero_diff() -> None:
    torch.manual_seed(43)
    bb = _HybridCausalQwen4ForConditionalGeneration(vocab_size=300)
    proc = _MockQwen4Processor()
    orig_encode = proc.tokenizer.encode

    def _single_tok_space_encode(text: str, add_special_tokens: bool = False) -> list[int]:
        if len(text) == 2 and text.startswith(" ") and "A" <= text[1] <= "Z":
            return [200 + (ord(text[1]) - ord("A"))]
        return orig_encode(text, add_special_tokens=add_special_tokens)

    proc.tokenizer.encode = _single_tok_space_encode  # type: ignore[method-assign]
    assert _format_qwen4_state_text({}) == ""
    assert _format_qwen4_state_text({"k": 1, "b": "x"}) == '{"k":1,"b":"x"}'

    rows = [
        {
            "_evaluation": {"run_id": "r0"},
            "state": {"cluster": "alpha", "healthy": True},
            "questions": {
                "q_choice": {
                    "type": "choice",
                    "instructions": {"task": "route", "note": "nominal"},
                    "criteria": {"b": "Degraded", "a": "Nominal", "c": "Offline"},
                },
                "q_noul": {
                    "type": "noul",
                    "instructions": "Is node healthy?",
                    "criteria": {"true": "Yes, healthy", "false": "No, unhealthy"},
                },
                "q_highk": {
                    "type": "choice",
                    "instructions": "Pick bucket",
                    "criteria": {f"opt_{i}": f"Bucket {i}" for i in range(30)},
                },
            },
        },
        {
            "_evaluation": {"run_id": "r1"},
            "state": {},
            "questions": {
                "q_empty": {
                    "type": "choice",
                    "instructions": "Pick lane",
                    "criteria": {"a": "Fast", "b": "Safe"},
                }
            },
        },
    ]
    gate = run_herb_pro_v2_no_training_gate(
        bb,
        proc,
        rows,
        device=torch.device("cpu"),
        max_seq_len=2048,
        prob_tol=1e-5,
        cf_delta_tol=1e-4,
    )
    assert gate["gate_pass"] is True, json.dumps(gate, indent=2)
    assert gate["canonical_serving_mode"] == "independent"
    assert gate["gate1_zero_residual_before_parity"]["exact_top1_matches"] == 3
    assert gate["gate1_zero_residual_before_parity"]["n_questions_k_le_26"] == 3
    assert gate["gate1_zero_residual_before_parity"]["n_questions_gt_26_multi_tok_skipped"] == 1
    assert gate["gate1_zero_residual_before_parity"]["max_prob_diff"] < 1e-6

    # Trained nonzero alpha_clef + LoRA fork diagnostic helper
    cfg_nz = HerbQwen4ClefConfig.from_backbone_config(
        bb.config,
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
        hook_layer_scope="all_upper",
        prompt_style="zero_shot_shared",
        use_lm_head_residual=True,
        alpha_clef_init=0.5,
        use_lora=True,
        lora_r=4,
        lora_alpha=8.0,
        lora_layer_min=36,
    )
    clef_nz = HerbQwen4Clef(backbone=bb, config=cfg_nz).eval()
    diag = evaluate_trained_fork_parity(
        clef_nz, proc, device=torch.device("cpu"), max_seq_len=2048, cf_delta_tol=1e-4
    )
    assert diag["serving_status"] == "experimental_non_exact_bf16_deltanet_quarantined"
    assert diag["canonical_serving_mode"] == "independent"
    assert diag["has_trainable_or_loaded_lora"] is True
    assert abs(float(diag["alpha_clef"]) - 0.5) < 1e-6
    assert diag["counterfactual_delta_ok"] is True


def test_herb_pro_v2_lora_unpadded_forward_isolation() -> None:
    torch.manual_seed(47)
    bb = _HybridCausalQwen4ForConditionalGeneration(vocab_size=300)
    proc = _MockQwen4Processor()
    cfg = HerbQwen4ClefConfig.from_backbone_config(
        bb.config,
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
        hook_layer_scope="all_upper",
        prompt_style="zero_shot_shared",
        use_lm_head_residual=True,
        alpha_clef_init=0.0,
        use_lora=True,
        lora_r=4,
        lora_alpha=8.0,
        lora_layer_min=36,
    )
    model = HerbQwen4Clef(backbone=bb, config=cfg).train()

    seen_masks: list[int] = []
    orig_fwd = model.forward

    def _spy_fwd(*args, **kwargs):
        mi = kwargs.get("model_inputs") or (args[0] if args else {})
        am = mi.get("attention_mask")
        if am is not None:
            seen_masks.append(int(am.min().item()))
            assert int(am.min().item()) == 1, f"Expected zero padding tokens under LoRA, got min mask={am.min().item()}"
        return orig_fwd(*args, **kwargs)

    model.forward = _spy_fwd  # type: ignore[method-assign]
    items = [
        {
            "id": "c_short",
            "source": "synth",
            "state": {"a": 1},
            "question": "Pick one",
            "options": {"a": "Short", "b": "Longer option text here"},
            "kind": "choice",
            "gold_map": {"a": 1.0, "b": 0.0},
            "teacher_map": {"a": 0.9, "b": 0.1},
            "approx_chars": 80,
        },
        {
            "id": "n_long",
            "source": "synth",
            "state": {"context": "much longer state payload " * 6},
            "question": "Does condition hold?",
            "options": {"true": "Yes supported", "false": "No unsupported"},
            "kind": "noul",
            "gold_map": {"true": 1.0, "false": 0.0},
            "teacher_map": {"true": 0.85, "false": 0.15},
            "approx_chars": 220,
        },
    ]
    import random
    from scripts.train_qwen4_clef import compute_qwen4_clef_step_loss

    loss, st = compute_qwen4_clef_step_loss(
        model,
        proc,
        items,
        device=torch.device("cpu"),
        rng=random.Random(7),
        max_state_chars=0,
        max_seq_len=2048,
        beta_kd=0.55,
        tau_kd=1.5,
        brier_weight=0.5,
        rps_weight=0.25,
        js_weight=0.0,
        js_pairs=1,
        lwf_weight=0.35,
        tau_lwf=1.5,
        perm_kl_weight=0.35,
        noul_flip_weight=0.25,
        noul_flip_pairs=1,
        backward_scale=1.0,
        max_fwd_tokens=4096,
    )
    assert torch.isfinite(loss)
    assert st["perm_kl"] >= 0.0 and st["noul_flip"] >= 0.0
    assert len(seen_masks) >= 6 and all(m == 1 for m in seen_masks)
    for n, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {n}"


def test_herb_pro_v2_mixed_coverage_loss_and_gradient_equivalence() -> None:
    """Mixed teacher + gold-only batch under active LoRA must match full-batch loss/gradients."""
    import random
    from scripts.train_qwen4_clef import compute_qwen4_clef_step_loss

    torch.manual_seed(61)
    # Build two identical models differing only in LoRA active vs disabled (since lora_B=0 at init,
    # head/alpha_clef/tau_lm outputs & gradients are directly comparable).
    bb_full = _HybridCausalQwen4ForConditionalGeneration(vocab_size=300)
    bb_lora = _HybridCausalQwen4ForConditionalGeneration(vocab_size=300)
    bb_lora.load_state_dict(bb_full.state_dict())
    # Mock single-layer pure-attention mask parity by testing zero-padding vs unpadded items on identical backbone
    proc = _MockQwen4Processor()
    cfg_full = HerbQwen4ClefConfig.from_backbone_config(
        bb_full.config,
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
        hook_layer_scope="all_upper",
        prompt_style="zero_shot_shared",
        use_lm_head_residual=True,
        alpha_clef_init=0.25,
        tau_lm_init=1.0,
        use_lora=False,
    )
    cfg_lora = HerbQwen4ClefConfig.from_backbone_config(
        bb_lora.config,
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
        hook_layer_scope="all_upper",
        prompt_style="zero_shot_shared",
        use_lm_head_residual=True,
        alpha_clef_init=0.25,
        tau_lm_init=1.0,
        use_lora=True,
        lora_r=4,
        lora_alpha=8.0,
        lora_layer_min=36,
    )
    m_full = HerbQwen4Clef(backbone=bb_full, config=cfg_full).train()
    m_lora = HerbQwen4Clef(backbone=bb_lora, config=cfg_lora).train()
    m_lora.head.load_state_dict(m_full.head.state_dict())

    # Equal-length items avoid left-padding drift in mock linear-attn while still differing in teacher presence,
    # then a second pass tests mixed lengths with spy verifying unpadded bs=1 execution & exact eff_beta scaling.
    mixed_items = [
        {
            "id": "with_teacher",
            "source": "synth",
            "state": {"context": "alpha state payload " * 3},
            "question": "Pick a or b",
            "options": {"a": "Option A", "b": "Option B"},
            "kind": "choice",
            "gold_map": {"a": 1.0, "b": 0.0},
            "teacher_map": {"a": 0.8, "b": 0.2},
            "approx_chars": 90,
        },
        {
            "id": "gold_only",
            "source": "synth",
            "state": {"context": "beta state payload " * 3},
            "question": "Pick x or y",
            "options": {"x": "Option X", "y": "Option Y"},
            "kind": "choice",
            "gold_map": {"x": 0.0, "y": 1.0},
            "teacher_map": None,
            "approx_chars": 85,
        },
    ]

    loss_full, st_full = compute_qwen4_clef_step_loss(
        m_full, proc, mixed_items, device=torch.device("cpu"), rng=random.Random(11),
        max_state_chars=0, max_seq_len=2048, beta_kd=0.55, tau_kd=1.5, brier_weight=0.5, rps_weight=0.25,
        js_weight=0.0, js_pairs=0, lwf_weight=0.5, tau_lwf=1.5, perm_kl_weight=0.0, noul_flip_weight=0.0,
        noul_flip_pairs=0, backward_scale=1.0, max_fwd_tokens=4096,
    )
    loss_lora, st_lora = compute_qwen4_clef_step_loss(
        m_lora, proc, mixed_items, device=torch.device("cpu"), rng=random.Random(11),
        max_state_chars=0, max_seq_len=2048, beta_kd=0.55, tau_kd=1.5, brier_weight=0.5, rps_weight=0.25,
        js_weight=0.0, js_pairs=0, lwf_weight=0.5, tau_lwf=1.5, perm_kl_weight=0.0, noul_flip_weight=0.0,
        noul_flip_pairs=0, backward_scale=1.0, max_fwd_tokens=1,  # triggers unpadded _run_unpadded_main_items
    )
    assert abs(float(loss_full.item()) - float(loss_lora.item())) < 1e-4
    assert abs(st_full["kd_frac"] - 0.5) < 1e-6 and abs(st_lora["kd_frac"] - 0.5) < 1e-6
    assert abs(st_full["psr"] - st_lora["psr"]) < 1e-4
    assert abs(st_full["kd"] - st_lora["kd"]) < 1e-4
    assert abs(st_full["lwf"] - st_lora["lwf"]) < 1e-4

    full_head_grads = {n: p.grad.detach().clone() for n, p in m_full.head.named_parameters() if p.grad is not None}
    lora_head_grads = {n: p.grad.detach().clone() for n, p in m_lora.head.named_parameters() if p.grad is not None}
    assert set(full_head_grads) == set(lora_head_grads) and len(full_head_grads) > 0
    for n in full_head_grads:
        max_diff = float((full_head_grads[n] - lora_head_grads[n]).abs().max().item())
        assert max_diff < 1e-4, f"Mixed-coverage gradient mismatch on {n}: {max_diff}"
    assert abs(float(m_full.alpha_clef.grad.item()) - float(m_lora.alpha_clef.grad.item())) < 1e-4
    assert abs(float(m_full.tau_lm.grad.item()) - float(m_lora.tau_lm.grad.item())) < 1e-4


def test_herb_pro_v2_nonfinite_step_skip_guard() -> None:
    from scripts.train_qwen4_clef import evaluate_nonfinite_stop_criteria, step_optimizer_with_finite_guard

    p = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float32))
    opt = torch.optim.AdamW([p], lr=1e-2)

    p.grad = torch.tensor([0.5, float("nan")], dtype=torch.float32)
    stepped, reason = step_optimizer_with_finite_guard(opt, [p], max_grad_norm=1.0, stats={"psr": 0.1})
    assert stepped is False and reason == "nonfinite_grad"
    assert torch.allclose(p.data, torch.tensor([1.0, -2.0]))
    assert p.grad is None

    p.grad = torch.tensor([0.5, 0.25], dtype=torch.float32)
    stepped_stat, reason_stat = step_optimizer_with_finite_guard(
        opt, [p], max_grad_norm=1.0, stats={"psr": float("nan")}
    )
    assert stepped_stat is False and "nonfinite_stats" in reason_stat
    assert torch.allclose(p.data, torch.tensor([1.0, -2.0]))

    p.grad = torch.tensor([0.5, -0.5], dtype=torch.float32)
    stepped_ok, reason_ok = step_optimizer_with_finite_guard(opt, [p], max_grad_norm=1.0, stats={"psr": 0.1})
    assert stepped_ok is True and reason_ok == "ok"
    assert torch.isfinite(p.data).all() and not torch.allclose(p.data, torch.tensor([1.0, -2.0]))

    assert evaluate_nonfinite_stop_criteria(2, 2, max_nonfinite_skips=10, max_consecutive_nonfinite=3) == (False, "ok")
    abort_consec, why_consec = evaluate_nonfinite_stop_criteria(3, 3, max_nonfinite_skips=10, max_consecutive_nonfinite=3)
    assert abort_consec is True and "max_consecutive_nonfinite_exceeded" in why_consec
    abort_tot, why_tot = evaluate_nonfinite_stop_criteria(10, 1, max_nonfinite_skips=10, max_consecutive_nonfinite=3)
    assert abort_tot is True and "max_nonfinite_skips_exceeded" in why_tot


def test_herb_pro_v2_k_gt_26_residual_fallback_and_coverage_audit() -> None:
    from scripts.eval_qwen4_clef_fixed1k import (
        audit_option_token_coverage,
        summarize_k_le_26_vs_k_gt_26,
        verify_matched_prompt_serializer_pin,
    )

    bb = _HybridCausalQwen4ForConditionalGeneration(vocab_size=300)
    proc = _MockQwen4Processor()
    orig_encode = proc.tokenizer.encode

    def _single_tok_az_only(text: str, add_special_tokens: bool = False) -> list[int]:
        if len(text) == 2 and text.startswith(" ") and "A" <= text[1] <= "Z":
            return [200 + (ord(text[1]) - ord("A"))]
        if len(text) == 1 and "A" <= text <= "Z":
            return [200 + (ord(text) - ord("A"))]
        if "AA" in text or "AB" in text:
            return [200, 200]  # simulate 2-token code for k > 26
        return orig_encode(text, add_special_tokens=add_special_tokens)

    proc.tokenizer.encode = _single_tok_az_only  # type: ignore[method-assign]
    rows = [
        {
            "_evaluation": {"run_id": "r_le26", "dataset": "MMLU", "catalog_id": 25},
            "state": {"s": 1},
            "questions": {"q0": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}}},
            "expected": {"q0": "a"},
        },
        {
            "_evaluation": {"run_id": "r_gt26", "dataset": "BANKING77", "catalog_id": 4},
            "state": {"s": 2},
            "questions": {"q0": {"type": "choice", "instructions": "Pick", "criteria": {f"k{i}": f"v{i}" for i in range(30)}}},
            "expected": {"q0": "k0"},
        },
    ]
    cov = audit_option_token_coverage(proc.tokenizer, rows)
    pin = verify_matched_prompt_serializer_pin(rows, processor=proc)
    assert pin["pass"] is True and pin["tokenized_verification_executed"] is True
    assert pin["exact_state_serializer_match"] is True and pin["rows_verified"] == 2
    assert cov["questions_k_le_26"] == 1
    assert cov["questions_k_gt_26"] == 1
    assert cov["single_token_covered_questions"] == 1
    assert cov["multi_token_uncovered_questions"] == 1

    preds = {
        "r_le26": {"q0": {"type": "choice", "choice": "a", "probabilities": {"a": 0.9, "b": 0.1}}},
        "r_gt26": {"q0": {"type": "choice", "choice": "k0", "probabilities": {f"k{i}": (0.9 if i == 0 else 0.1 / 29) for i in range(30)}}},
    }
    split = summarize_k_le_26_vs_k_gt_26(rows, preds, preds)
    assert split["rows_k_le_26"] == 1 and split["rows_k_gt_26"] == 1
    assert split["k_le_26"]["macro_row_score"] == 1.0 and split["k_gt_26"]["macro_row_score"] == 1.0

    # Verify _finalize_residual_fusion falls back cleanly on k>26 without -1e9 tau_lm gradients
    cfg = HerbQwen4ClefConfig.from_backbone_config(
        bb.config, head_width=24, sab_heads=4, sab_ffn=48, hook_layer_scope="all_upper",
        use_lm_head_residual=True, alpha_clef_init=0.5, tau_lm_init=1.0,
    )
    clef = HerbQwen4Clef(backbone=bb, config=cfg).train()
    from testforge.modeling.herb_qwen4_clef import build_option_token_ids_tensor, prepare_qwen4_decision_batch
    b_mix = prepare_qwen4_decision_batch(
        proc,
        [
            {"state": {"s": 1}, "question": "Pick", "options": {"a": "A", "b": "B"}, "kind": "choice"},
            {"state": {"s": 2}, "question": "Pick30", "options": {f"k{i}": f"v{i}" for i in range(30)}, "kind": "choice"},
        ],
        max_seq_len=2048,
    )
    tids = build_option_token_ids_tensor(proc.tokenizer, b_mix["opt_keys"], b_mix["q_types"])
    out = clef(
        model_inputs=b_mix["model_inputs"],
        question_spans=b_mix["question_spans"],
        option_spans=b_mix["option_spans"],
        q_types=b_mix["q_types"],
        row_indices=b_mix["row_indices"],
        option_token_ids=tids,
        anchor_positions=b_mix["anchor_positions"],
    )
    assert list(out["lm_residual_active_mask"].tolist()) == [True, False]
    assert torch.isfinite(out["lm_logits"]).all()
    loss_mix = out["logits"][out["opt_mask"]].sum()
    loss_mix.backward()
    assert torch.isfinite(clef.tau_lm.grad).all() and torch.isfinite(clef.alpha_clef.grad).all()


def test_herb_pro_v2_replay_and_kd_dual_stream_preflight_audit(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    fw_json = tmp_path / "eval_firewall_v1.json"
    fw_json.write_text(json.dumps({"rows": [{"id": "blocked_rp_1", "state": "s_blk", "question": "q_blk"}]}), encoding="utf-8")
    f1k = tmp_path / "fixed1k.jsonl"
    f1k.write_text(json.dumps({"_evaluation": {"run_id": "f1k_1"}, "state": "s_f", "questions": {"q": {"type": "choice", "instructions": "Q?", "criteria": {"a": "A", "b": "B"}}}}) + "\n", encoding="utf-8")
    sealed = tmp_path / "sealed.jsonl"
    sealed.write_text(json.dumps({"id": "seal_1", "state": "s_s", "question": "q_s"}) + "\n", encoding="utf-8")
    cert = tmp_path / "cert.jsonl"
    cert.write_text(json.dumps({"id": "cert_1", "state": "s_c", "question": "q_c"}) + "\n", encoding="utf-8")

    kd_pq = tmp_path / "kd.parquet"
    pq.write_table(
        pa.Table.from_pylist([
            {
                "id": "kd_ok_1", "source": "synth", "modality": "text", "license_tier": "open",
                "state": {"ctx": "clean kd"},
                "questions": json.dumps({"q": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}}}),
                "gold": json.dumps({"q": {"choice": "a", "probabilities": {"a": 1.0, "b": 0.0}}}),
                "teacher_probs": json.dumps({"q": {"a": 0.9, "b": 0.1}}),
                "teacher_top1": json.dumps({"q": "a"}), "valid_mass": 0.99, "gold_agrees_teacher": True, "cot_trace": "trace",
            }
        ]),
        kd_pq,
    )
    rp_pq = tmp_path / "replay.parquet"
    pq.write_table(
        pa.Table.from_pylist([
            {
                "id": "blocked_rp_1", "source_family": "bekko", "source": "bekko", "workflow": "bekko",
                "state": "s_blk",
                "questions": json.dumps({"q": {"type": "choice", "instructions": "q_blk", "criteria": {"a": "A", "b": "B"}}}),
                "gold": json.dumps({"q": {"choice": "a", "probabilities": {"a": 1.0, "b": 0.0}}}),
                "teacher_probs": json.dumps({"q": {"a": 0.9, "b": 0.1}}),
            },
            {
                "id": "rp_ok_1", "source_family": "isarcasm", "source": "isarcasm", "workflow": "isarcasm",
                "state": "clean replay context",
                "questions": json.dumps({"q": {"type": "choice", "instructions": "Sarcastic?", "criteria": {"no": "No", "yes": "Yes"}}}),
                "gold": json.dumps({"q": {"choice": "no", "probabilities": {"no": 1.0, "yes": 0.0}}}),
                "teacher_probs": json.dumps({"q": {"no": 0.9, "yes": 0.1}}),
            },
        ]),
        rp_pq,
    )
    out_dir = tmp_path / "audit_out"
    rc = train_qwen4_clef_main(
        [
            "--kd-parquet", str(kd_pq),
            "--replay-parquet", str(rp_pq),
            "--eval-firewall", str(fw_json),
            "--fixed1k", str(f1k),
            "--sealed-gate", str(sealed),
            "--cert-manifest", str(cert),
            "--out-dir", str(out_dir),
            "--preflight-audit",
        ]
    )
    assert rc == 0
    rep = json.loads((out_dir / "preflight_audit.json").read_text(encoding="utf-8"))
    assert rep["gate_pass"] is True
    assert "kd" in rep["streams"] and "replay" in rep["streams"]
    assert rep["streams"]["replay"]["admitted"] == 1
    assert rep["streams"]["replay"]["dropped"] == 1


def test_herb_pro_v2_prompt_comparator_pin_fail_closed_and_diffs() -> None:
    import copy
    import pytest
    from eval_qwen4_clef_fixed1k import verify_matched_prompt_serializer_pin

    proc = _MockQwen4Processor()
    sample_rows = [
        {
            "_evaluation": {"run_id": "r_pin_1"},
            "state": {"router": "edge-west", "load": 0.42, "notes": "nominal traffic " * 12},
            "questions": {
                "q0": {
                    "type": "choice",
                    "instructions": "Select traffic route",
                    "criteria": {"b": "Hold", "a": "Proceed", "c": "Reroute"},
                },
                "q1": {
                    "type": "noul",
                    "instructions": "Is link healthy?",
                    "criteria": {"true": "Yes", "false": "No"},
                },
            },
            "expected": {"q0": "a", "q1": True},
        }
    ]

    # 1) Fail closed on zero rows, zero questions, or missing processor/tokenizer.
    with pytest.raises(ValueError, match="empty_coverage"):
        verify_matched_prompt_serializer_pin([], processor=proc)
    empty_rep = verify_matched_prompt_serializer_pin([], processor=proc, raise_on_fail=False)
    assert empty_rep["pass"] is False and empty_rep["rows_checked"] == 0 and empty_rep["questions_checked"] == 0

    zero_q_rows = [{"_evaluation": {"run_id": "r0"}, "state": {"s": 1}, "questions": {}}]
    with pytest.raises(ValueError, match="empty_coverage"):
        verify_matched_prompt_serializer_pin(zero_q_rows, processor=proc)
    zero_q_rep = verify_matched_prompt_serializer_pin(zero_q_rows, processor=proc, raise_on_fail=False)
    assert zero_q_rep["pass"] is False and zero_q_rep["rows_checked"] == 1 and zero_q_rep["questions_checked"] == 0

    with pytest.raises(ValueError, match="missing_processor"):
        verify_matched_prompt_serializer_pin(sample_rows, processor=None)

    # 2) Same-path token equality vs honest native-before-vs-clef pipeline comparison label.
    pin_shared = verify_matched_prompt_serializer_pin(
        sample_rows,
        processor=proc,
        after_prompt_style="zero_shot_shared",
        eval_packing_mode="independent",
    )
    assert pin_shared["pass"] is True
    assert pin_shared["rows_checked"] == 1 and pin_shared["questions_checked"] == 2
    assert pin_shared["same_path_zero_residual"]["comparison_kind"] == "input_parity"
    assert pin_shared["same_path_zero_residual"]["input_parity_scope"] == "same_path_zero_residual"
    assert pin_shared["same_path_zero_residual"]["is_paired_score_delta"] is False
    assert pin_shared["same_path_zero_residual"]["pass"] is True
    assert pin_shared["same_path_zero_residual"]["token_ids_identical"] is True
    assert pin_shared["same_path_zero_residual"]["special_tokens_identical"] is True
    assert pin_shared["same_path_zero_residual"]["truncation_flags_identical"] is True
    assert pin_shared["native_before_vs_clef_after"]["comparison_kind"] == "pipeline_comparison"
    assert pin_shared["native_before_vs_clef_after"]["is_paired_score_delta"] is False
    assert pin_shared["native_before_vs_clef_after"]["exact_token_identity"] is False
    assert "system_message_diff" in pin_shared["native_before_vs_clef_after"]["structural_diffs"]

    pin_exact = verify_matched_prompt_serializer_pin(
        sample_rows,
        processor=proc,
        after_prompt_style="zero_shot_exact",
        eval_packing_mode="independent",
    )
    assert pin_exact["pass"] is True
    assert pin_exact["same_path_zero_residual"]["token_ids_identical"] is True
    assert pin_exact["native_before_vs_clef_after"]["comparison_kind"] == "pipeline_comparison"
    assert pin_exact["native_before_vs_clef_after"]["exact_token_identity"] is True

    pin_packed = verify_matched_prompt_serializer_pin(
        sample_rows,
        processor=proc,
        after_prompt_style="zero_shot_shared",
        eval_packing_mode="packed",
    )
    assert pin_packed["pass"] is True and pin_packed["same_path_zero_residual"]["token_ids_identical"] is True
    assert pin_packed["native_before_vs_clef_after"]["exact_token_identity"] is False
    assert any(
        d.startswith("packing_mismatch:packed")
        for d in pin_packed["native_before_vs_clef_after"]["structural_diffs"]
    )

    # 3) Template / delimiter / special-token drift detection (style mismatch & mutated chat template).
    with pytest.raises(ValueError, match="same_path_zero_residual_drift"):
        verify_matched_prompt_serializer_pin(
            sample_rows,
            processor=proc,
            after_prompt_style="zero_shot_shared",
            zero_residual_prompt_style="clef_legacy",
            eval_packing_mode="independent",
        )
    style_drift = verify_matched_prompt_serializer_pin(
        sample_rows,
        processor=proc,
        after_prompt_style="zero_shot_shared",
        zero_residual_prompt_style="clef_legacy",
        eval_packing_mode="independent",
        raise_on_fail=False,
    )
    assert style_drift["pass"] is False
    assert style_drift["same_path_zero_residual"]["rendered_prompt_mismatches"] == 2
    assert style_drift["same_path_zero_residual"]["template_delimiter_mismatches"] == 2
    assert style_drift["same_path_zero_residual"]["token_id_mismatches"] == 2

    drifted_proc = copy.deepcopy(proc)
    orig_chat_fn = drifted_proc.apply_chat_template

    def _mutated_chat_template(convs, **kw):
        out = orig_chat_fn(convs, **kw)
        # Drop generation prompt special marker / shift leading special ID to simulate template drift.
        out["input_ids"][:, 0] = 99
        return out

    drifted_proc.apply_chat_template = _mutated_chat_template  # type: ignore[method-assign]
    tpl_drift = verify_matched_prompt_serializer_pin(
        sample_rows,
        processor=proc,
        zero_residual_processor=drifted_proc,
        after_prompt_style="zero_shot_shared",
        eval_packing_mode="independent",
        raise_on_fail=False,
    )
    assert tpl_drift["pass"] is False
    assert tpl_drift["same_path_zero_residual"]["special_token_mismatches"] == 2
    assert tpl_drift["same_path_zero_residual"]["token_id_mismatches"] == 2

    # 4) Truncation mismatch detection on same-path comparator and pipeline comparison.
    with pytest.raises(ValueError, match="same_path_zero_residual_drift"):
        verify_matched_prompt_serializer_pin(
            sample_rows,
            processor=proc,
            after_prompt_style="zero_shot_shared",
            eval_packing_mode="independent",
            max_seq_len=360,
            zero_residual_max_seq_len=8192,
        )
    trunc_drift = verify_matched_prompt_serializer_pin(
        sample_rows,
        processor=proc,
        after_prompt_style="zero_shot_shared",
        eval_packing_mode="independent",
        max_seq_len=360,
        zero_residual_max_seq_len=8192,
        raise_on_fail=False,
    )
    assert trunc_drift["pass"] is False
    assert trunc_drift["same_path_zero_residual"]["truncation_flag_mismatches"] == 2
    assert trunc_drift["same_path_zero_residual"]["token_id_mismatches"] == 2

    # Matched tight max_seq_len on both Clef comparators still catches Before vs After truncation diff.
    trunc_pipe = verify_matched_prompt_serializer_pin(
        sample_rows,
        processor=proc,
        after_prompt_style="zero_shot_exact",
        eval_packing_mode="independent",
        max_seq_len=360,
        require_exact_native_token_identity=False,
    )
    assert trunc_pipe["pass"] is True
    assert trunc_pipe["same_path_zero_residual"]["truncation_flags_identical"] is True
    assert trunc_pipe["native_before_vs_clef_after"]["exact_token_identity"] is False


def test_herb_pro_v2_paired_unadapted_control_vs_trained_scores(tmp_path: Path) -> None:
    from eval_qwen4_clef_fixed1k import (
        _run_after_fixed1k_and_rwv2,
        evaluate_unadapted_clef_control_vs_trained,
        score_paired_control_vs_trained_questions,
        unadapted_clef_control,
    )
    from testforge.modeling.herb_qwen4_clef import _iter_lora_modules, prepare_qwen4_decision_batch

    torch.manual_seed(61)
    bb = _HybridCausalQwen4ForConditionalGeneration(vocab_size=300)
    proc = _MockQwen4Processor()
    orig_encode = proc.tokenizer.encode

    def _single_tok_az_only(text: str, add_special_tokens: bool = False) -> list[int]:
        if len(text) == 2 and text.startswith(" ") and "A" <= text[1] <= "Z":
            return [200 + (ord(text[1]) - ord("A"))]
        if len(text) == 1 and "A" <= text <= "Z":
            return [200 + (ord(text) - ord("A"))]
        if "AA" in text or "AB" in text:
            return [200, 200]
        return orig_encode(text, add_special_tokens=add_special_tokens)

    proc.tokenizer.encode = _single_tok_az_only  # type: ignore[method-assign]

    cfg = HerbQwen4ClefConfig.from_backbone_config(
        bb.config,
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
        hook_layer_scope="all_upper",
        prompt_style="zero_shot_shared",
        use_lm_head_residual=True,
        alpha_clef_init=1.5,
        tau_lm_init=0.8,
        use_lora=True,
        lora_r=4,
        lora_alpha=8.0,
        lora_layer_min=0,
    )
    clef = HerbQwen4Clef(backbone=bb, config=cfg).eval()
    with torch.no_grad():
        for _name, lmod in _iter_lora_modules(clef.backbone):
            lmod.lora_B.fill_(0.05)

    rows = [
        {
            "_evaluation": {"run_id": "pair_r1", "dataset": "MMLU", "catalog_id": 25},
            "state": {"topic": "routing"},
            "questions": {
                "q_c": {"type": "choice", "instructions": "Pick", "criteria": {"a": "Alpha", "b": "Beta"}},
                "q_n": {"type": "noul", "instructions": "Safe?", "criteria": {"true": "Yes", "false": "No"}},
            },
            "expected": {"q_c": "a", "q_n": True},
        },
        {
            "_evaluation": {"run_id": "pair_r2", "dataset": "BANKING77", "catalog_id": 4},
            "state": {"topic": "intents"},
            "questions": {
                "q_big": {
                    "type": "choice",
                    "instructions": "Pick intent",
                    "criteria": {f"k{i}": f"v{i}" for i in range(30)},
                }
            },
            "expected": {"q_big": "k0"},
        },
    ]

    # Verify control context actually disables LoRA & zeroes alpha_clef, then restores trained weights cleanly.
    b_check = prepare_qwen4_decision_batch(
        proc, [{"state": {"topic": "x"}, "question": "Pick", "options": {"a": "A", "b": "B"}, "kind": "choice"}],
        max_seq_len=1024, prompt_style="zero_shot_shared",
    )
    before_ctrl = clef(
        model_inputs=b_check["model_inputs"],
        question_spans=b_check["question_spans"],
        option_spans=b_check["option_spans"],
        q_types=b_check["q_types"],
        row_indices=b_check["row_indices"],
        anchor_positions=b_check["anchor_positions"],
    )["logits"].detach().clone()
    with unadapted_clef_control(clef) as ctrl:
        assert float(ctrl.alpha_clef.item()) == 0.0
        assert float(ctrl.tau_lm.item()) == 1.0
        assert all(not m.lora_enabled for _, m in _iter_lora_modules(ctrl.backbone))
    assert abs(float(clef.alpha_clef.item()) - 1.5) < 1e-6
    assert abs(float(clef.tau_lm.item()) - 0.8) < 1e-6
    assert all(m.lora_enabled for _, m in _iter_lora_modules(clef.backbone))
    after_ctrl = clef(
        model_inputs=b_check["model_inputs"],
        question_spans=b_check["question_spans"],
        option_spans=b_check["option_spans"],
        q_types=b_check["q_types"],
        row_indices=b_check["row_indices"],
        anchor_positions=b_check["anchor_positions"],
    )["logits"].detach()
    assert torch.allclose(before_ctrl, after_ctrl, atol=1e-6)

    after_rep = _run_after_fixed1k_and_rwv2(
        clef,
        proc,
        rows,
        [],
        device=torch.device("cpu"),
        max_seq_len=1024,
        batch_size=2,
        out_dir=tmp_path / "after_out",
        suite_dir=None,
        di_src_dir=None,
        eval_packing_mode="independent",
    )
    denom = after_rep["fixed1k"]["denominator_isolation"]
    assert denom["rows_k_le_26"] == 1 and denom["rows_k_gt_26"] == 1
    assert denom["questions_k_le_26"] == 2 and denom["questions_k_gt_26"] == 1

    paired = after_rep["fixed1k"]["paired_control_vs_trained"]
    assert paired["comparison_kind"] == "paired_unadapted_control_vs_trained_clef"
    assert paired["is_paired_score_delta"] is True
    assert paired["control_spec"]["alpha_clef"] == 0.0
    assert paired["control_spec"]["lora_disabled"] is True
    assert paired["n_paired_rows"] == 2
    assert paired["n_paired_questions"] == 3
    assert paired["rows_k_le_26"] == 1 and paired["rows_k_gt_26"] == 1
    assert paired["n_questions_k_le_26"] == 2 and paired["n_questions_k_gt_26"] == 1
    assert len(paired["per_question_scores"]) == 3
    assert {(r["run_id"], r["qid"], r["denominator_bucket"]) for r in paired["per_question_scores"]} == {
        ("pair_r1", "q_c", "k_le_26"),
        ("pair_r1", "q_n", "k_le_26"),
        ("pair_r2", "q_big", "k_gt_26"),
    }
    assert paired["same_path_input_parity"]["comparison_kind"] == "input_parity"
    assert paired["same_path_input_parity"]["is_paired_score_delta"] is False
    assert paired["native_before_vs_clef_after"]["comparison_kind"] == "pipeline_comparison"

    # Also verify exact paired score delta computation directly via pure scorer on synthetic flip cases.
    ctrl_preds = {
        "pair_r1": {
            "q_c": {"type": "choice", "choice": "b", "probabilities": {"a": 0.2, "b": 0.8}},
            "q_n": {"type": "noul", "value": True, "noul": 0.7, "probabilities": {"true": 0.7, "false": 0.3}},
        },
        "pair_r2": {
            "q_big": {"type": "choice", "choice": "k1", "probabilities": {f"k{i}": (0.6 if i == 1 else 0.4 / 29) for i in range(30)}},
        },
    }
    trn_preds = {
        "pair_r1": {
            "q_c": {"type": "choice", "choice": "a", "probabilities": {"a": 0.9, "b": 0.1}},
            "q_n": {"type": "noul", "value": True, "noul": 0.85, "probabilities": {"true": 0.85, "false": 0.15}},
        },
        "pair_r2": {
            "q_big": {"type": "choice", "choice": "k0", "probabilities": {f"k{i}": (0.75 if i == 0 else 0.25 / 29) for i in range(30)}},
        },
    }
    direct = score_paired_control_vs_trained_questions(rows, ctrl_preds, trn_preds)
    assert direct["n_paired_questions"] == 3
    assert direct["k_le_26"]["n_questions"] == 2
    assert direct["k_le_26"]["control_accuracy"] == 0.5
    assert direct["k_le_26"]["trained_accuracy"] == 1.0
    assert direct["k_le_26"]["delta_accuracy"] == 0.5
    assert direct["k_gt_26"]["n_questions"] == 1
    assert direct["k_gt_26"]["control_accuracy"] == 0.0
    assert direct["k_gt_26"]["trained_accuracy"] == 1.0
    assert direct["k_gt_26"]["delta_accuracy"] == 1.0
    assert direct["overall"]["improved_questions"] == 2 and direct["overall"]["tied_questions"] == 1


def test_herb_pro_v2_mixed_batch_zero_alpha_uncovered_option_behavior() -> None:
    from eval_qwen4_clef_fixed1k import unadapted_clef_control
    from testforge.modeling.herb_qwen4_clef import (
        _iter_lora_modules,
        build_option_token_ids_tensor,
        prepare_qwen4_decision_batch,
    )

    torch.manual_seed(71)
    bb = _HybridCausalQwen4ForConditionalGeneration(vocab_size=300)
    proc = _MockQwen4Processor()
    orig_encode = proc.tokenizer.encode

    def _single_tok_az_only(text: str, add_special_tokens: bool = False) -> list[int]:
        if len(text) == 2 and text.startswith(" ") and "A" <= text[1] <= "Z":
            return [200 + (ord(text[1]) - ord("A"))]
        if len(text) == 1 and "A" <= text <= "Z":
            return [200 + (ord(text) - ord("A"))]
        if "AA" in text or "AB" in text:
            return [200, 200]
        return orig_encode(text, add_special_tokens=add_special_tokens)

    proc.tokenizer.encode = _single_tok_az_only  # type: ignore[method-assign]
    cfg = HerbQwen4ClefConfig.from_backbone_config(
        bb.config,
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
        hook_layer_scope="all_upper",
        prompt_style="zero_shot_shared",
        use_lm_head_residual=True,
        alpha_clef_init=1.5,
        tau_lm_init=0.8,
        use_lora=True,
        lora_r=4,
        lora_alpha=8.0,
        lora_layer_min=0,
    )
    clef = HerbQwen4Clef(backbone=bb, config=cfg).eval()
    with torch.no_grad():
        for _name, lmod in _iter_lora_modules(clef.backbone):
            lmod.lora_B.fill_(0.05)

    b_mix = prepare_qwen4_decision_batch(
        proc,
        [
            {"state": {"s": 1}, "question": "Pick", "options": {"a": "One", "b": "Two"}, "kind": "choice"},
            {
                "state": {"s": 2},
                "question": "Pick30",
                "options": {f"k{i}": f"v{i}" for i in range(30)},
                "kind": "choice",
            },
        ],
        max_seq_len=2048,
        prompt_style="zero_shot_shared",
    )
    tids = build_option_token_ids_tensor(proc.tokenizer, b_mix["opt_keys"], b_mix["q_types"])
    assert tids is not None
    assert int(tids[0, 0, 0].item()) >= 0 and int(tids[0, 1, 0].item()) >= 0
    assert (tids[1, :30, :] == -1).all()

    with unadapted_clef_control(clef) as ctrl:
        assert float(ctrl.alpha_clef.item()) == 0.0
        assert float(ctrl.tau_lm.item()) == 1.0
        out = ctrl(
            model_inputs=b_mix["model_inputs"],
            question_spans=b_mix["question_spans"],
            option_spans=b_mix["option_spans"],
            q_types=b_mix["q_types"],
            row_indices=b_mix["row_indices"],
            option_token_ids=tids,
            anchor_positions=b_mix["anchor_positions"],
        )

    assert list(out["lm_residual_active_mask"].tolist()) == [True, False]
    # Covered k<=26 row receives non-uniform tau_lm * z_lm logits directly.
    cov_logits = out["logits"][0, :2]
    assert torch.allclose(cov_logits, out["lm_logits"][0, :2], atol=1e-6)
    cov_probs = torch.softmax(cov_logits, dim=-1)
    assert not torch.allclose(cov_probs, torch.full((2,), 0.5), atol=1e-4)

    # Uncovered k>26 row under alpha_clef=0 falls back to all-zero fused logits -> uniform 1/k & index-0 tie.
    uncov_logits = out["logits"][1, :30]
    assert torch.allclose(uncov_logits, torch.zeros(30), atol=1e-7)
    uncov_probs = torch.softmax(uncov_logits, dim=-1)
    assert torch.allclose(uncov_probs, torch.full((30,), 1.0 / 30.0), atol=1e-6)
    assert int(uncov_probs.argmax().item()) == 0


def test_herb_pro_v2_calibration_exclusions_imputations_and_noul_null_guard() -> None:
    from eval_qwen4_clef_fixed1k import (
        compute_matched_calibration_comparison,
        score_paired_control_vs_trained_questions,
    )

    q_score = {
        "type": "score",
        "instructions": "Rate",
        "criteria": {"low": "Poor", "high": "Great"},
    }
    rows = [
        {
            "_evaluation": {"run_id": "r_acos", "dataset": "ACOS", "catalog_id": 1},
            "state": "Review",
            "questions": {
                "q_noul_true": {"type": "noul", "instructions": "Valid?", "criteria": {"true": "Yes", "false": "No"}},
                "q_noul_default": {"type": "noul", "instructions": "Default?", "criteria": {"true": "Yes", "false": "No"}},
            },
            "expected": {"q_noul_true": True, "q_noul_default": "false"},
        },
        {
            "_evaluation": {"run_id": "r_phish", "dataset": "PhishNChips phishing decisions", "catalog_id": 25},
            "state": "Email",
            "questions": {
                "q_noul_null": {"type": "noul", "instructions": "Phish?", "criteria": {"true": "Yes", "false": "No"}},
            },
            "expected": {"q_noul_null": None},
        },
        {
            "_evaluation": {"run_id": "r_tool", "dataset": "ToolRet", "catalog_id": 25},
            "state": "Tools",
            "questions": {
                "q_choice_null": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}},
                "q_choice_unrec": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}},
                "q_choice_lt2": {"type": "choice", "instructions": "Only", "criteria": {"a": "Only"}},
                "q_choice_fallback": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}},
                "q_noexp": {"type": "choice", "instructions": "NoExp", "criteria": {"a": "A", "b": "B"}},
            },
            "expected": {
                "q_choice_null": None,
                "q_choice_unrec": "z",
                "q_choice_lt2": "a",
                "q_choice_fallback": "a",
            },
        },
        {
            "_evaluation": {"run_id": "r_score", "dataset": "ScoreBench", "catalog_id": 25},
            "state": "Rate",
            "questions": {
                "q_score_null": q_score,
                "q_score_unrec": q_score,
                "q_score_fallback": q_score,
                "q_missing_pred": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}},
            },
            "expected": {
                "q_score_null": None,
                "q_score_unrec": "bad_label",
                "q_score_fallback": "high",
                "q_missing_pred": "a",
            },
        },
        {
            "_evaluation": {"run_id": "r_big", "dataset": "BANKING77", "catalog_id": 4},
            "state": "Intent",
            "questions": {
                "q_big_unif": {
                    "type": "choice",
                    "instructions": "Intent",
                    "criteria": {f"k{i}": f"v{i}" for i in range(30)},
                },
            },
            "expected": {"q_big_unif": "k1"},
        },
        {
            "_evaluation": {"run_id": "r_big_cov", "dataset": "ChessBench", "catalog_id": 4},
            "state": "Move",
            "questions": {
                "q_big_cov": {
                    "type": "choice",
                    "instructions": "Move",
                    "criteria": {f"m{i}": f"v{i}" for i in range(30)},
                },
            },
            "expected": {"q_big_cov": "m0"},
        },
    ]

    before_preds = {
        "r_acos": {
            "q_noul_true": {"type": "noul", "value": True, "noul": 0.9, "probabilities": {"true": 0.9, "false": 0.1}},
            "q_noul_default": {"type": "noul", "value": False, "probabilities": {}},
        },
        "r_phish": {
            "q_noul_null": {"type": "noul", "value": False, "noul": 0.1, "probabilities": {"true": 0.1, "false": 0.9}},
        },
        "r_tool": {
            "q_choice_null": {"type": "choice", "choice": "a", "probabilities": {"a": 0.7, "b": 0.3}},
            "q_choice_unrec": {"type": "choice", "choice": "a", "probabilities": {"a": 0.7, "b": 0.3}},
            "q_choice_lt2": {"type": "choice", "choice": "a", "probabilities": {"a": 1.0}},
            "q_choice_fallback": {"type": "choice", "choice": "a", "probabilities": {}},
            "q_noexp": {"type": "choice", "choice": "a", "probabilities": {"a": 0.8, "b": 0.2}},
        },
        "r_score": {
            "q_score_null": {"type": "score", "score": "high", "probabilities": {"low": 0.2, "high": 0.8}},
            "q_score_unrec": {"type": "score", "score": "high", "probabilities": {"low": 0.2, "high": 0.8}},
            "q_score_fallback": {"type": "score", "score": "high", "probabilities": {}},
            "q_missing_pred": {"type": "choice", "choice": "a", "probabilities": {"a": 0.8, "b": 0.2}},
        },
        "r_big": {
            "q_big_unif": {"type": "choice", "choice": "k0", "probabilities": {f"k{i}": 1.0 / 30.0 for i in range(30)}},
        },
        "r_big_cov": {
            "q_big_cov": {
                "type": "choice",
                "choice": "m1",
                "probabilities": {f"m{i}": (0.6 if i == 1 else 0.4 / 29.0) for i in range(30)},
            },
        },
    }
    after_preds = {k: dict(v) for k, v in before_preds.items()}
    after_preds["r_score"] = {k: v for k, v in before_preds["r_score"].items() if k != "q_missing_pred"}
    after_preds["r_big"] = {
        "q_big_unif": {
            "type": "choice",
            "choice": "k1",
            "probabilities": {f"k{i}": (0.8 if i == 1 else 0.2 / 29.0) for i in range(30)},
        },
    }

    cal_after = compute_subquestion_calibration_metrics(rows, after_preds, return_included_ids=True)
    # Included: q_noul_true, q_noul_default, q_choice_fallback, q_score_fallback, q_big_unif, q_big_cov (6)
    assert cal_after["n_total_questions"] == 14
    assert cal_after["n_subquestions"] == 6
    assert cal_after["n_excluded"] == 8
    assert cal_after["coverage_rate"] == round(6.0 / 14.0, 5)
    assert cal_after["excluded_by_reason"] == {
        "choice_lt2_options": 1,
        "choice_null_gold": 1,
        "choice_unrecognized_gold": 1,
        "missing_expected_key": 1,
        "missing_prediction": 1,
        "noul_null_gold": 1,
        "score_null_gold": 1,
        "score_unrecognized_gold": 1,
    }
    assert cal_after["excluded_by_dataset"] == {
        "PhishNChips phishing decisions": 1,
        "ScoreBench": 3,
        "ToolRet": 4,
    }
    assert cal_after["imputation_counts"] == {
        "choice_uniform_fallback": 1,
        "noul_default_0.5": 1,
        "score_uniform_fallback": 1,
    }
    assert len(cal_after["included_question_ids"]) == 6
    assert ["r_phish", "q_noul_null"] not in cal_after["included_question_ids"]

    cmp_res = compute_matched_calibration_comparison(rows, before_preds, after_preds)
    assert cmp_res["id_set_identical"] is False
    assert cmp_res["n_before"] == 7
    assert cmp_res["n_after"] == 6
    assert cmp_res["n_matched"] == 6
    assert cmp_res["n_before_only"] == 1
    assert cmp_res["n_after_only"] == 0
    assert cmp_res["slices"]["overall"]["n_matched"] == 6
    assert cmp_res["slices"]["acos_only"]["n_matched"] == 2
    assert cmp_res["slices"]["non_acos"]["n_matched"] == 4
    assert cmp_res["slices"]["k_le_26"]["n_matched"] == 4
    assert cmp_res["slices"]["k_le_26_non_acos"]["n_matched"] == 2
    assert cmp_res["slices"]["k_gt_26"]["n_matched"] == 2

    # Without tokenizer/coverage evidence, k_gt_26 rows remain coverage `unknown` (never inferred from 1/k).
    paired_unk = score_paired_control_vs_trained_questions(rows, before_preds, after_preds)
    assert paired_unk["k_gt_26"]["k_gt_26_coverage_unknown"]["n_questions"] == 2
    assert paired_unk["k_gt_26"]["k_gt_26_single_token_covered"]["n_questions"] == 0
    assert paired_unk["k_gt_26"]["k_gt_26_multi_token_uncovered"]["n_questions"] == 0

    paired = score_paired_control_vs_trained_questions(
        rows,
        before_preds,
        after_preds,
        option_coverage_by_qid={("r_big", "q_big_unif"): False, ("r_big_cov", "q_big_cov"): True},
    )
    assert paired["k_gt_26"]["k_gt_26_single_token_covered"]["n_questions"] == 1
    assert paired["k_gt_26"]["k_gt_26_single_token_covered"]["control_degenerate_uniform_1_over_k"] is False
    assert paired["k_gt_26"]["k_gt_26_multi_token_uncovered"]["n_questions"] == 1
    assert paired["k_gt_26"]["k_gt_26_multi_token_uncovered"]["control_degenerate_uniform_1_over_k"] is True
    assert paired["k_gt_26"]["k_gt_26_multi_token_uncovered"]["control_accuracy"] == 0.0
    assert paired["k_gt_26"]["k_gt_26_multi_token_uncovered"]["trained_accuracy"] == 1.0
    assert paired["k_gt_26"]["control_degenerate_uniform_1_over_k"] is True

    db_acc = paired["dataset_balanced_field_accuracy"]
    # Null-gold questions (q_noul_null, q_choice_null, q_score_null) are excluded from gold_recs.
    assert db_acc["n_gold_questions"] == 10
    assert db_acc["all_gold_datasets"]["n_datasets"] == 5
    assert db_acc["ex_acos_gold_datasets"]["n_datasets"] == 4
    assert db_acc["pooled_non_acos"]["n_questions"] == 8


def test_herb_pro_v2_option_code_recoding_at_27_boundary() -> None:
    from eval_qwen4_clef_fixed1k import build_zero_shot_option_mapping
    from testforge.modeling.herb_qwen4_clef import _option_codes_for_count, build_option_token_ids_tensor

    codes_26 = _option_codes_for_count(26)
    codes_27 = _option_codes_for_count(27)
    assert codes_26 == [chr(ord("A") + i) for i in range(26)]
    assert len(codes_27) == 27
    assert all(len(c) == 2 for c in codes_27)
    assert codes_27[0] == "AA" and codes_27[25] == "AZ" and codes_27[26] == "BA"
    # Confirm recoding changes every existing 1..26 option label at the 26 -> 27 boundary.
    assert all(c26 != c27 for c26, c27 in zip(codes_26, codes_27[:26]))

    q26 = {"type": "choice", "instructions": "Pick", "criteria": {f"k{i}": f"v{i}" for i in range(26)}}
    q27 = {"type": "choice", "instructions": "Pick", "criteria": {f"k{i}": f"v{i}" for i in range(27)}}
    opt26, qt26, _ = build_zero_shot_option_mapping(q26)
    opt27, qt27, _ = build_zero_shot_option_mapping(q27)
    assert qt26 == "choice" and qt27 == "choice"
    assert [code for code, _, _ in opt26] == codes_26
    assert [code for code, _, _ in opt27] == codes_27

    proc = _MockQwen4Processor()
    orig_encode = proc.tokenizer.encode

    def _single_tok_az_only(text: str, add_special_tokens: bool = False) -> list[int]:
        s = text.strip()
        if len(s) == 1 and "A" <= s <= "Z":
            return [200 + (ord(s) - ord("A"))]
        if len(s) == 2 and all("A" <= ch <= "Z" for ch in s):
            return [200 + (ord(s[0]) - ord("A")), 200 + (ord(s[1]) - ord("A"))]
        return orig_encode(text, add_special_tokens=add_special_tokens)

    proc.tokenizer.encode = _single_tok_az_only  # type: ignore[method-assign]
    tids = build_option_token_ids_tensor(
        proc.tokenizer,
        [[f"k{i}" for i in range(26)], [f"k{i}" for i in range(27)]],
        torch.tensor([0, 0], dtype=torch.long),
    )
    assert tids is not None
    assert (tids[0, :26, 0] >= 200).all()
    assert (tids[1, :27, :] == -1).all()


def test_herb_pro_v2_coverage_vs_full_vector_uniformity_separation() -> None:
    from eval_qwen4_clef_fixed1k import score_paired_control_vs_trained_questions

    opts_30 = {f"k{i}": f"v{i}" for i in range(30)}
    rows = [
        {
            "_evaluation": {"run_id": "r_cov_nonunif", "dataset": "ChessBench", "catalog_id": 4},
            "state": "Board 1",
            "questions": {"q0": {"type": "choice", "instructions": "Pick", "criteria": opts_30}},
            "expected": {"q0": "k0"},
        },
        {
            "_evaluation": {"run_id": "r_missing_prob", "dataset": "ChessBench", "catalog_id": 4},
            "state": "Board 2",
            "questions": {"q0": {"type": "choice", "instructions": "Pick", "criteria": opts_30}},
            "expected": {"q0": "k0"},
        },
    ]

    # Covered k=30 where gold happens to have p=1/30 while k1 has 0.5 (non-uniform full vector!).
    non_uniform_probs = {f"k{i}": (1.0 / 30.0 if i == 0 else (0.5 if i == 1 else (0.5 - 1.0 / 30.0) / 28.0)) for i in range(30)}
    ctrl_preds = {
        "r_cov_nonunif": {"q0": {"type": "choice", "choice": "k1", "probabilities": non_uniform_probs}},
        "r_missing_prob": {"q0": {"type": "choice", "choice": "k1"}},  # Missing probabilities -> ctrl_p is None.
    }
    trn_preds = {
        "r_cov_nonunif": {"q0": {"type": "choice", "choice": "k0", "probabilities": {f"k{i}": (0.9 if i == 0 else 0.1 / 29.0) for i in range(30)}}},
        "r_missing_prob": {"q0": {"type": "choice", "choice": "k0", "probabilities": {f"k{i}": (0.9 if i == 0 else 0.1 / 29.0) for i in range(30)}}},
    }

    # Case 1: With explicit coverage proving both covered, p_gold == 1/30 MUST NOT promote to uncovered or uniform!
    res_cov = score_paired_control_vs_trained_questions(
        rows,
        ctrl_preds,
        trn_preds,
        option_coverage_by_qid={("r_cov_nonunif", "q0"): True, ("r_missing_prob", "q0"): True},
    )
    recs_cov = {r["run_id"]: r for r in res_cov["per_question_scores"]}
    assert recs_cov["r_cov_nonunif"]["option_single_token_covered"] is True
    assert recs_cov["r_cov_nonunif"]["option_coverage_status"] == "covered"
    assert recs_cov["r_cov_nonunif"]["control_full_vector_available"] is True
    assert recs_cov["r_cov_nonunif"]["control_prob_gold_equals_1_over_k"] is True
    assert recs_cov["r_cov_nonunif"]["control_full_vector_uniform_1_over_k"] is False
    assert recs_cov["r_cov_nonunif"]["control_degenerate_uniform_1_over_k"] is False
    assert res_cov["k_gt_26"]["k_gt_26_single_token_covered"]["n_questions"] == 2
    assert res_cov["k_gt_26"]["k_gt_26_multi_token_uncovered"]["n_questions"] == 0
    assert res_cov["k_gt_26"]["control_degenerate_uniform_1_over_k"] is False

    # Case 2: Without tokenizer/coverage evidence and missing probabilities, status remains None / "unknown".
    res_unk = score_paired_control_vs_trained_questions(rows, ctrl_preds, trn_preds)
    recs_unk = {r["run_id"]: r for r in res_unk["per_question_scores"]}
    assert recs_unk["r_missing_prob"]["option_single_token_covered"] is None
    assert recs_unk["r_missing_prob"]["option_coverage_status"] == "unknown"
    assert recs_unk["r_missing_prob"]["control_prob_gold"] is None
    assert recs_unk["r_missing_prob"]["control_full_vector_available"] is False
    assert recs_unk["r_missing_prob"]["control_full_vector_uniform_1_over_k"] is None
    assert recs_unk["r_missing_prob"]["control_degenerate_uniform_1_over_k"] is False
    assert res_unk["k_gt_26"]["k_gt_26_coverage_unknown"]["n_questions"] == 2


def test_herb_pro_v2_score_answer_normalization_preserves_calibration() -> None:
    from eval_qwen4_clef_fixed1k import score_paired_control_vs_trained_questions

    rows = [
        {
            "_evaluation": {"run_id": "r_sc_1", "dataset": "ScoreBench", "catalog_id": 25},
            "state": "Candidate text.",
            "questions": {
                "q_s": {"type": "score", "instructions": "Rate", "criteria": {"low": "Poor", "high": "Great"}},
            },
            "expected": {"q_s": "high"},
        }
    ]
    ctrl_preds = {
        "r_sc_1": {"q_s": {"type": "score", "score": "low", "probabilities": {"low": 0.7, "high": 0.3}}},
    }
    trn_preds = {
        "r_sc_1": {"q_s": {"type": "score", "score": "high", "probabilities": {"low": 0.1, "high": 0.9}}},
    }
    paired = score_paired_control_vs_trained_questions(rows, ctrl_preds, trn_preds)
    rec = paired["per_question_scores"][0]
    assert rec["control_pred"] == "low" and rec["control_score"] == 0.0
    assert rec["trained_pred"] == "high" and rec["trained_score"] == 1.0
    assert paired["dataset_balanced_field_accuracy"]["pooled_micro"]["control_accuracy"] == 0.0
    assert paired["dataset_balanced_field_accuracy"]["pooled_micro"]["trained_accuracy"] == 1.0
    # Raw prediction payloads remain unmutated for calibration.
    assert "choice" not in ctrl_preds["r_sc_1"]["q_s"]
    assert "choice" not in trn_preds["r_sc_1"]["q_s"]
    cal = compute_subquestion_calibration_metrics(rows, trn_preds)
    assert cal["n_subquestions"] == 1 and cal["accuracy"] == 1.0


def test_qwen4_lm_head_none_option_slice_parity_and_truncation(tmp_path: Path) -> None:
    from testforge.modeling.herb_qwen4_clef import (
        collect_canonical_option_token_ids,
        extract_option_lm_slice,
    )

    torch.manual_seed(42)
    cfg_bb = _ToyQwen4Config(hidden_size=24, num_hidden_layers=12, hc_count=4)
    proc = _MockQwen4Processor()
    tok = proc.tokenizer

    # 1. Compare full 248K-style lm_head vs 100KB option_slice on identical inputs
    bb_full = _ToyQwen4ForConditionalGeneration(cfg_bb, vocab_size=512)
    bb_slice = _ToyQwen4ForConditionalGeneration(cfg_bb, vocab_size=512)
    bb_slice.load_state_dict(bb_full.state_dict())

    cfg_full = HerbQwen4ClefConfig.from_backbone_config(
        bb_full.config,
        lm_head_mode="full",
        use_lm_head_residual=True,
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
        prompt_style="zero_shot_shared",
    )
    cfg_slice = HerbQwen4ClefConfig.from_backbone_config(
        bb_slice.config,
        lm_head_mode="option_slice",
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
        prompt_style="zero_shot_shared",
    )
    m_full = HerbQwen4Clef(backbone=bb_full, config=cfg_full, tokenizer=tok).eval()
    m_slice = HerbQwen4Clef(backbone=bb_slice, config=cfg_slice, tokenizer=tok).eval()
    m_slice.head.load_state_dict(m_full.head.state_dict())

    # option_slice must physically delete backbone.lm_head and only keep compact canonical rows
    assert getattr(m_slice.backbone, "lm_head", None) is None
    assert m_slice.option_lm_weight is not None
    assert int(m_slice.option_lm_weight.shape[0]) <= 128

    rows_test = [
        {
            "state": "Inventory status check.",
            "questions": [
                {
                    "qid": "q_choice",
                    "question": "Pick tier?",
                    "options": {"a": "Low", "b": "Med", "c": "High"},
                    "kind": "choice",
                },
                {
                    "qid": "q_noul",
                    "question": "Is active?",
                    "options": {"false": "No", "true": "Yes"},
                    "kind": "noul",
                },
            ],
        }
    ]
    batch = prepare_qwen4_decision_batch(proc, rows_test, prompt_style="zero_shot_shared")
    tids = build_option_token_ids_tensor(tok, batch["opt_keys"], batch["q_types"])
    assert tids is not None

    with torch.no_grad():
        out_f = m_full(
            model_inputs=batch["model_inputs"],
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=batch["q_types"],
            row_indices=batch["row_indices"],
            option_token_ids=tids,
        )
        out_s = m_slice(
            model_inputs=batch["model_inputs"],
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=batch["q_types"],
            row_indices=batch["row_indices"],
            option_token_ids=tids,
        )

    # Choice & noul normalized posteriors (softmax) must match < 1e-5
    p_full_c = torch.softmax(out_f["logits"][0, out_f["opt_mask"][0]], dim=-1)
    p_slice_c = torch.softmax(out_s["logits"][0, out_s["opt_mask"][0]], dim=-1)
    assert torch.allclose(p_full_c, p_slice_c, atol=1e-5)
    p_full_n = torch.softmax(out_f["logits"][1, out_f["opt_mask"][1]], dim=-1)
    p_slice_n = torch.softmax(out_s["logits"][1, out_s["opt_mask"][1]], dim=-1)
    assert torch.allclose(p_full_n, p_slice_n, atol=1e-5)

    # Save / reload roundtrip keeps backbone.lm_head deleted and preserves option_slice exactness
    ckpt_s = tmp_path / "ckpt_slice"
    save_qwen4_clef_checkpoint(m_slice, ckpt_s)
    bb_reload = _ToyQwen4ForConditionalGeneration(_ToyQwen4Config(hidden_size=24, num_hidden_layers=12, hc_count=4), vocab_size=512)
    bb_reload.model.load_state_dict(bb_full.model.state_dict())
    m_rel, _ = load_qwen4_clef_checkpoint(ckpt_s, backbone=bb_reload)
    assert getattr(m_rel.backbone, "lm_head", None) is None
    with torch.no_grad():
        out_r = m_rel(
            model_inputs=batch["model_inputs"],
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=batch["q_types"],
            row_indices=batch["row_indices"],
            option_token_ids=tids,
        )
    assert torch.allclose(
        torch.softmax(out_r["logits"][0, out_r["opt_mask"][0]], dim=-1),
        p_slice_c,
        atol=1e-6,
    )

    # 2. Pure lm_head_mode="none" + training-only teacher slice + layer truncation (12 -> 8 layers)
    bb_trunc = _ToyQwen4ForConditionalGeneration(_ToyQwen4Config(hidden_size=24, num_hidden_layers=12, hc_count=4), vocab_size=512)
    tids_can = collect_canonical_option_token_ids(tok)
    teacher_slice = extract_option_lm_slice(bb_trunc, tids_can)
    cfg_trunc = HerbQwen4ClefConfig.from_backbone_config(
        bb_trunc.config,
        lm_head_mode="none",
        truncate_num_layers=8,
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
        prompt_style="zero_shot_shared",
    )
    assert cfg_trunc.qsa_layer_indices == [3, 7]
    m_trunc = HerbQwen4Clef(backbone=bb_trunc, config=cfg_trunc).eval()
    assert getattr(m_trunc.backbone, "lm_head", None) is None
    assert len(m_trunc.backbone.model.language_model.layers) == 8
    assert m_trunc.backbone.config.text_config.num_hidden_layers == 8

    # Attach teacher_only slice during training -> emits teacher_lm_logits without saving option_lm in ckpt
    m_trunc.set_option_lm_slice(*teacher_slice, teacher_only=True)
    with torch.no_grad():
        out_t = m_trunc(
            model_inputs=batch["model_inputs"],
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=batch["q_types"],
            row_indices=batch["row_indices"],
            option_token_ids=tids,
        )
    assert "teacher_lm_logits" in out_t
    ckpt_n = tmp_path / "ckpt_none"
    save_qwen4_clef_checkpoint(m_trunc, ckpt_n)
    from safetensors.torch import load_file
    saved_sd = load_file(str(ckpt_n / "herb_qwen4_clef_head.safetensors"))
    assert not any(k.startswith("option_lm.") for k in saved_sd)

    # Verify eval_qwen4_clef_fixed1k paired control handles lm_head_mode="none" cleanly without crashing
    from eval_qwen4_clef_fixed1k import _run_after_fixed1k_and_rwv2, unadapted_clef_control
    with unadapted_clef_control(m_trunc) as ctrl_none:
        assert ctrl_none.alpha_clef is None
    none_eval = _run_after_fixed1k_and_rwv2(
        m_trunc,
        proc,
        [{
            "_evaluation": {"run_id": "none_r1", "dataset": "BANKING77", "catalog_id": 1},
            "state": {"topic": "billing"},
            "questions": {"q_c": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}}},
            "expected": {"q_c": "a"},
        }],
        [],
        device=torch.device("cpu"),
        max_seq_len=1024,
        batch_size=1,
        out_dir=tmp_path / "none_eval",
        suite_dir=None,
        di_src_dir=None,
        eval_packing_mode="independent",
        include_paired_control=True,
    )
    assert none_eval["fixed1k"]["paired_control_vs_trained"]["status"] == "skipped"


def test_qwen4_fp32_deltanet_and_prefix_fork_abc_gate() -> None:
    import verify_qwen4_prefix_fork_abc as vabc

    torch.manual_seed(11)
    cfg_bb = _ToyQwen4Config(hidden_size=24, num_hidden_layers=8, hc_count=4)
    bb = _HybridCausalQwen4ForConditionalGeneration(cfg_bb)
    cfg = HerbQwen4ClefConfig.from_backbone_config(
        bb.config,
        lm_head_mode="option_slice",
        fp32_deltanet_state=True,
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
        prompt_style="zero_shot_shared",
    )
    proc = _MockQwen4Processor()
    model = HerbQwen4Clef(backbone=bb, config=cfg, tokenizer=proc.tokenizer).eval()
    rep = vabc.run_prefix_fork_abc_gate(
        model,
        proc,
        prefix_lengths=(63, 64, 65),
        chunk_alignments=(64, 0),
        logit_tol=1e-3,
        prob_tol=1e-4,
    )
    assert rep["all_cache_immutable"] is True
    assert rep["all_top1_match"] is True
    assert rep["gate_pass"] is True
    assert len(rep["cases"]) == 6


def test_qwen4_serving_quantization_and_ple_cpu_offload() -> None:
    import certify_qwen4_clef_serving as cqs
    from testforge.modeling.herb_qwen4_clef import (
        _LoRALinear,
        move_qwen4_backbone_to_device,
    )

    torch.manual_seed(17)

    class _MockExperts(nn.Module):
        def __init__(self, num_experts: int = 4, hidden_dim: int = 32, inter_dim: int = 16) -> None:
            super().__init__()
            self.num_experts = num_experts
            self.hidden_dim = hidden_dim
            self.intermediate_dim = inter_dim
            self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter_dim, hidden_dim) * 0.2)
            self.down_proj = nn.Parameter(torch.randn(num_experts, hidden_dim, inter_dim) * 0.2)
            self.act_fn = torch.nn.functional.silu

        def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(hidden_states)
            mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hits = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
            for ei in hits:
                e = ei[0]
                if int(e) == self.num_experts:
                    continue
                tk_pos, tok_idx = torch.where(mask[e])
                cs = hidden_states[tok_idx]
                g, u = torch.nn.functional.linear(cs, self.gate_up_proj[e]).chunk(2, dim=-1)
                ch = torch.nn.functional.linear(self.act_fn(g) * u, self.down_proj[e])
                ch = ch * top_k_weights[tok_idx, tk_pos, None]
                out.index_add_(0, tok_idx, ch.to(out.dtype))
            return out

    class _MockNGram(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ngram_embedding = nn.Embedding(64, 16)

    class _MockTrunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ple = _MockNGram()
            self.proj = nn.Linear(512, 512, bias=False)
            self.lora_proj = _LoRALinear(nn.Linear(512, 512, bias=False), r=4)
            self.experts = _MockExperts(4, 512, 128)
            self.lm_head = nn.Linear(32, 64, bias=False)

    m_ref = _MockTrunk().eval()
    x = torch.randn(6, 512)
    tk_idx = torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3], [1, 2], [0, 3]])
    tk_w = torch.full((6, 2), 0.5)
    with torch.no_grad():
        ref_exp = m_ref.experts(x, tk_idx, tk_w)
        ref_lin = m_ref.proj(x)

    # INT8 & groupwise-64 INT4 quantization preserve close approximations and shrink footprint
    for qmode, lin_tol, exp_tol in (("int8", 0.02, 0.02), ("int4", 0.12, 0.28)):
        m_q = _MockTrunk()
        m_q.load_state_dict(m_ref.state_dict())
        st = cqs.quantize_qwen4_trunk_inplace(m_q, quant_mode=qmode)
        assert st["experts_quantized"] == 1
        assert st["linears_quantized"] == 1
        assert st["lora_bases_quantized"] == 1
        assert st["bytes_after"] < st["bytes_before"]
        with torch.no_grad():
            q_exp = m_q.experts(x, tk_idx, tk_w)
            q_lin = m_q.proj(x)
        rel_exp = float((ref_exp - q_exp).abs().mean().item()) / float(ref_exp.abs().mean().item())
        rel_lin = float((ref_lin - q_lin).abs().mean().item()) / float(ref_lin.abs().mean().item())
        assert rel_lin < lin_tol
        assert rel_exp < exp_tol

    n_mods, n_p = move_qwen4_backbone_to_device(m_ref, "cpu", offload_ple_to_cpu=True)
    assert (n_mods, n_p) == (0, 0)
    assert m_ref.ple.ngram_embedding.weight.device.type == "cpu"







