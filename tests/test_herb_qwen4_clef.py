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
    build_zero_shot_option_mapping,
    build_zero_shot_question_prompt,
    compute_subquestion_calibration_metrics,
    score_zero_shot_1tok_logprob_batch,
)
from testforge.modeling.herb_qwen4_clef import (  # noqa: E402
    DEFAULT_QWEN4_QSA_LAYERS,
    HerbQwen4Clef,
    HerbQwen4ClefConfig,
    build_qwen4_clef_param_groups,
    load_qwen4_clef_checkpoint,
    prepare_qwen4_decision_batch,
    save_qwen4_clef_checkpoint,
)
from testforge.training.losses import audit_zero_wd_names, typed_proper_scoring_loss  # noqa: E402
from train_eg2_text_kd import load_english_text_kd_corpus  # noqa: E402
from train_qwen4_clef import (  # noqa: E402
    collect_qwen4_blocked_sq_hashes,
    compute_qwen4_clef_step_loss,
    filter_items_against_eval_firewall,
)


class _ToyTextConfig:
    def __init__(self, hidden_size: int = 32, num_hidden_layers: int = 40, hc_count: int = 4) -> None:
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.hc_count = hc_count
        self.layer_types = [
            "full_attention" if (i % 4 == 3) else "linear_attention"
            for i in range(num_hidden_layers)
        ]


class _ToyVisionConfig:
    hidden_size = 24


class _ToyQwen4Config:
    _name_or_path = "Qwen/Qwen4-35B-A3B"
    model_type = "qwen4_moe"

    def __init__(self, hidden_size: int = 32, num_hidden_layers: int = 40, hc_count: int = 4) -> None:
        self.text_config = _ToyTextConfig(hidden_size, num_hidden_layers, hc_count)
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

    def apply_chat_template(self, convs: list[list[dict[str, Any]]], tokenize: bool = True, return_dict: bool = True, padding: bool = True, **_kw: Any) -> dict[str, torch.Tensor]:
        texts = []
        for msgs in convs:
            parts = []
            for part in msgs[-1]["content"]:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append(part["text"])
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
