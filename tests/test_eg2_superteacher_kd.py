"""Unit tests for 3-level online Herb-380M -> EG2 cross-tokenizer Super-Teacher KD."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest
import torch
import torch.nn as nn

from scripts.train_eg2_superteacher_kd import (
    Herb380MSuperTeacherAdapter,
    _step_lr_schedule,
    build_arg_parser,
    build_superteacher_kd_param_groups,
    compute_superteacher_kd_step,
    configure_eg2_kd_phase,
    load_superteacher_training_items,
    resolve_matched_tap_layers,
)
from testforge.modeling.heads import HybridSetAttentionHead
from testforge.modeling.herb_embeddinggemma2 import (
    HerbEmbeddingGemma2,
    HerbEmbeddingGemma2Config,
    load_eg2_checkpoint,
    save_eg2_checkpoint,
)
from testforge.training.herb_380m_kd import SameFamilySuperTeacherKD
from testforge.training.losses import audit_zero_wd_names
from tests.test_di_herb_eg2_engine import _DummyOffsetTokenizer


def _make_tiny_eg2(*, text_hidden_size: int = 32, head_width: int = 24, scalar_mix_stride: int = 2) -> HerbEmbeddingGemma2:
    from scripts.train_embeddinggemma2_omni import _build_tiny_eg2_config
    from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import EmbeddingGemma2Model

    hf_cfg = _build_tiny_eg2_config()
    backbone = EmbeddingGemma2Model(hf_cfg)
    cfg = HerbEmbeddingGemma2Config.from_backbone_config(
        hf_cfg,
        head_width=head_width,
        sab_heads=2,
        sab_ffn=48,
        box_head_dim=32,
        scalar_mix_stride=scalar_mix_stride,
        per_type_scalar_mix=False,
    )
    return HerbEmbeddingGemma2(backbone, cfg)


class _SyntheticCrossTokenizerHerb380M(nn.Module):
    """Mimics frozen HerbForDecisions with distinct hidden width (48), SAB width (32), and tokenizer."""

    def __init__(self, *, hidden_size: int = 48, width: int = 32, tap_layers: Sequence[int] = (1, 3, 5)) -> None:
        super().__init__()
        self.embed = nn.Embedding(256, hidden_size)
        self.head = HybridSetAttentionHead(
            hidden_size=hidden_size,
            num_layers=6,
            width=width,
            sab_heads=4,
            sab_ffn=64,
            scalar_mix_stride=2,
            use_scalar_mix=True,
            per_type_scalar_mix=True,
        )
        # Deterministic override so selected_indices match arbitrary tap_layers in synthetic tests.
        self.head.scalar_mix.selected_indices = list(tap_layers)

    def _tokenize_state(self, state: Any) -> list[int]:
        txt = json.dumps(state, sort_keys=True) if not isinstance(state, str) else state
        return [1 + (ord(ch) % 240) for ch in txt[:40]]

    def _prepare_question_spec(
        self,
        raw_state_ids: Sequence[int],
        *,
        question: Any,
        options: Mapping[Any, Any] | None = None,
        levels: Mapping[Any, Any] | None = None,
        kind: str | None = None,
        orders: int = 1,
        **_kwargs: Any,
    ) -> tuple[str, dict[str, Any], list[tuple[Sequence[int], int, tuple[int, int], Sequence[tuple[int, int]], int]]]:
        inferred = str(kind or "choice").lower()
        q_toks = [2 + (ord(c) % 230) for c in str(question)[:18]] or [3, 4]
        state = list(raw_state_ids)[:24] or [5, 6]

        def _make_seq(pairs: Sequence[tuple[str, Any]]) -> tuple[list[int], int, tuple[int, int], list[tuple[int, int]]]:
            ids = [0] + state + [1] + q_toks
            q_sp = (1 + len(state) + 1, len(ids))
            o_sps: list[tuple[int, int]] = []
            for ok, ov in pairs:
                ids.append(1)
                start = len(ids)
                # Deliberately distinct tokenization length per option relative to EG2's _DummyOffsetTokenizer.
                toks = [10 + (ord(c) % 230) for c in f"{ok}:{ov}"][:12] or [11, 12]
                ids.extend(toks)
                o_sps.append((start, len(ids)))
            return ids, len(ids), q_sp, o_sps

        if inferred == "choice":
            assert options is not None
            sorted_pairs = sorted((str(k), v) for k, v in options.items())
            perms = [list(range(len(sorted_pairs)))]
            if orders > 1 and len(sorted_pairs) >= 2:
                perms.append(list(reversed(perms[0])))
            passes = []
            perm_keys = []
            for p in perms:
                sub_pairs = [sorted_pairs[j] for j in p]
                perm_keys.append([k for k, _ in sub_pairs])
                ids, u_len, q_sp, o_sps = _make_seq(sub_pairs)
                passes.append((ids, u_len, q_sp, o_sps, 0))
            return "choice", {"perm_keys": perm_keys}, passes

        if inferred == "score":
            src = levels if levels is not None else options
            assert src is not None
            pairs = [(str(k), v) for k, v in src.items()]
            ids, u_len, q_sp, o_sps = _make_seq(pairs)
            return "score", {"keys": [k for k, _ in pairs]}, [(ids, u_len, q_sp, o_sps, 1)]

        # Match HerbForDecisions native ("true", "false") order while EG2 uses ("false", "true")!
        crit = options if isinstance(options, Mapping) else {}
        pairs = [("true", crit.get("true", "yes")), ("false", crit.get("false", "no"))]
        ids, u_len, q_sp, o_sps = _make_seq(pairs)
        return "noul", {}, [(ids, u_len, q_sp, o_sps, 2)]

    def _score_spans_batch(
        self,
        passes: Sequence[tuple[Sequence[int], int, tuple[int, int], Sequence[tuple[int, int]], int]],
        *,
        calibrate: bool = True,
    ) -> list[torch.Tensor]:
        del calibrate
        dev = self.embed.weight.device
        max_len = max(len(p[0]) for p in passes)
        bsz = len(passes)
        ids = torch.zeros((bsz, max_len), dtype=torch.long, device=dev)
        for bi, p in enumerate(passes):
            ids[bi, : len(p[0])] = torch.tensor(list(p[0]), dtype=torch.long, device=dev)
        base = self.embed(ids).float()
        captured = {idx: base * (1.0 + 0.05 * idx) for idx in self.head.scalar_mix.selected_indices}
        qt_t = torch.tensor([int(p[4]) for p in passes], dtype=torch.long, device=dev)
        mixed = self.head.scalar_mix(captured, q_types=qt_t)

        q_vecs, o_lists, ks = [], [], []
        for bi, (_, _, q_sp, o_sps, _) in enumerate(passes):
            q_vecs.append(self.head.span_pool.pool_spans(mixed[bi], [q_sp], role="question")[0])
            o_lists.append(self.head.span_pool.pool_spans(mixed[bi], o_sps, role="option"))
            ks.append(len(o_sps))

        max_k = max(ks)
        q_stack = torch.stack(q_vecs, dim=0)
        o_stack = q_stack.new_zeros((bsz, max_k, self.head.hidden_size))
        opt_mask = torch.zeros((bsz, max_k), dtype=torch.bool, device=dev)
        for bi, (ov, k_i) in enumerate(zip(o_lists, ks)):
            o_stack[bi, :k_i] = ov
            opt_mask[bi, :k_i] = True
        logits = self.head.score_pooled(q_stack, o_stack, opt_mask, qt_t, torch.tensor(ks, dtype=torch.long, device=dev))
        return [logits[bi, : ks[bi]] for bi in range(bsz)]


def _sample_mixed_chunk() -> list[dict[str, Any]]:
    return [
        {
            "state": "Refund ticket #42 amount=120 verified receipt",
            "question": "Approve refund?",
            "kind": "choice",
            "options": {"a": "Approve", "b": "Reject", "c": "Escalate"},
            "gold_map": {"a": 1.0, "b": 0.0, "c": 0.0},
            "preserve_option_order": False,
        },
        {
            "state": "Invoice mismatch detected on line item 2",
            "question": "Is escalation required?",
            "kind": "noul",
            "options": {"false": "No escalation", "true": "Yes escalate"},
            "gold_map": {"true": 1.0, "false": 0.0},
            "preserve_option_order": False,
        },
        {
            "state": "Candidate explanation is partially incomplete",
            "question": "Quality score?",
            "kind": "score",
            "options": {"0": "Poor", "1": "Fair", "2": "Good", "3": "Excellent"},
            "gold_map": {"0": 0.0, "1": 0.25, "2": 0.75, "3": 0.0},
            "preserve_option_order": True,
        },
    ]


def test_cross_tokenizer_3level_kd_alignment_and_finite_grads() -> None:
    student = _make_tiny_eg2(text_hidden_size=32, head_width=24, scalar_mix_stride=2)
    teacher = _SyntheticCrossTokenizerHerb380M(hidden_size=48, width=32, tap_layers=(1, 3, 5))
    tap_layers = resolve_matched_tap_layers(student, teacher.head.scalar_mix.selected_indices, requested=(1, 3, 5))
    assert tap_layers == (1, 3, 5)

    adapter = Herb380MSuperTeacherAdapter(teacher, tap_layers=tap_layers, max_seq_len=256, teacher_orders=2)
    kd_module = SameFamilySuperTeacherKD(
        num_taps=len(tap_layers),
        student_dim=int(student.config.text_hidden_size),
        teacher_dim=adapter.hidden_size,
    )

    configure_eg2_kd_phase(student, kd_module, warmup_only=False)
    # Cross-check key alignment specifically on inverted teacher ("true", "false") vs student ("false", "true") noul.
    noul_only = [_sample_mixed_chunk()[1]]
    t_out_noul = adapter.extract_batch(noul_only, [["false", "true"]], device=torch.device("cpu"))
    assert bool(t_out_noul["valid_mask"][0].item())
    assert t_out_noul["per_item_taps"][0][1].shape == (3, 48)  # [q_vec, false_vec, true_vec]
    assert t_out_noul["sab_opt_vecs"].shape == (1, 2, 32)

    proc = _DummyOffsetTokenizer()
    chunk = _sample_mixed_chunk()
    loss, stats = compute_superteacher_kd_step(
        student,
        proc,
        lambda its, keys, dev: adapter.extract_batch(its, keys, device=dev),
        kd_module,
        chunk,
        device=torch.device("cpu"),
        rng=random.Random(17),
        tap_layers=tap_layers,
        max_seq_len=256,
        warmup_only=False,
        backward_scale=1.0,
    )
    assert torch.isfinite(loss)
    assert stats["teacher_valid_frac"] == 1.0
    assert stats["logit"] >= 0.0 and stats["hidden"] >= 0.0 and stats["relation"] >= 0.0

    trunk_grads = [p.grad.abs().sum().item() for p in student.backbone.language_model.parameters() if p.grad is not None]
    head_grads = [p.grad.abs().sum().item() for p in student.head.parameters() if p.grad is not None]
    proj_grads = [p.grad.abs().sum().item() for p in kd_module.parameters() if p.grad is not None]
    teacher_grads = [p.grad for p in teacher.parameters() if p.grad is not None]

    assert trunk_grads and sum(trunk_grads) > 0.0
    assert head_grads and sum(head_grads) > 0.0
    assert proj_grads and sum(proj_grads) > 0.0
    assert len(teacher_grads) == 0


def test_projector_warmup_freezes_trunk_and_head_then_unfreezes_with_llrd() -> None:
    student = _make_tiny_eg2(text_hidden_size=32, head_width=24, scalar_mix_stride=2)
    teacher = _SyntheticCrossTokenizerHerb380M(hidden_size=48, width=32, tap_layers=(1, 3, 5))
    tap_layers = (1, 3, 5)
    adapter = Herb380MSuperTeacherAdapter(teacher, tap_layers=tap_layers, max_seq_len=256)
    kd_module = SameFamilySuperTeacherKD(
        num_taps=len(tap_layers),
        student_dim=int(student.config.text_hidden_size),
        teacher_dim=adapter.hidden_size,
    )

    warmup_counts = configure_eg2_kd_phase(student, kd_module, warmup_only=True)
    assert warmup_counts["trainable_text_backbone"] == 0
    assert warmup_counts["trainable_head"] == 0
    assert warmup_counts["trainable_projector"] > 0
    assert all(not p.requires_grad for p in student.parameters())
    assert all(p.requires_grad for p in kd_module.parameters())

    groups = build_superteacher_kd_param_groups(
        student,
        kd_module,
        lr_trunk=3.0e-5,
        lr_head=1.5e-4,
        lr_projector=3.0e-4,
        llrd=0.95,
    )
    assert audit_zero_wd_names(groups) == []
    trunk_lrs = sorted({float(g["lr"]) for g in groups if str(g.get("name", "")).startswith("trunk_")})
    assert len(trunk_lrs) >= 2  # LLRD decays trunk layer LRs

    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-6)
    is_warm, lr_t, lr_p = _step_lr_schedule(
        opt,
        step=5,
        total_steps=20,
        projector_warmup_steps=10,
        joint_warmup_steps=4,
        lr_schedule="wsd",
        min_lr_ratio=0.1,
    )
    assert is_warm is True and lr_t == 0.0 and lr_p > 0.0

    proc = _DummyOffsetTokenizer()
    chunk = _sample_mixed_chunk()[:2]
    loss_w, _ = compute_superteacher_kd_step(
        student,
        proc,
        lambda its, keys, dev: adapter.extract_batch(its, keys, device=dev),
        kd_module,
        chunk,
        device=torch.device("cpu"),
        rng=random.Random(1),
        tap_layers=tap_layers,
        max_seq_len=256,
        warmup_only=True,
    )
    assert torch.isfinite(loss_w)
    assert all(p.grad is None for p in student.parameters())
    assert sum(p.grad.abs().sum().item() for p in kd_module.parameters() if p.grad is not None) > 0.0

    # Transition cleanly to stage-2 joint training while keeping towers + box/span frozen.
    opt.zero_grad(set_to_none=True)
    joint_counts = configure_eg2_kd_phase(student, kd_module, warmup_only=False)
    assert joint_counts["trainable_text_backbone"] > 0
    assert joint_counts["trainable_head"] > 0
    assert joint_counts["frozen_total"] > 0
    assert all(not p.requires_grad for p in student.box_head.parameters())

    is_warm2, lr_t2, lr_p2 = _step_lr_schedule(
        opt,
        step=12,
        total_steps=20,
        projector_warmup_steps=10,
        joint_warmup_steps=4,
        lr_schedule="wsd",
        min_lr_ratio=0.1,
    )
    assert is_warm2 is False and lr_t2 > 0.0 and lr_p2 > 0.0


def test_zero_overhead_save_eg2_checkpoint_drops_projector_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import transformers
    from safetensors.torch import load_file

    student = _make_tiny_eg2(text_hidden_size=32, head_width=24, scalar_mix_stride=2)
    kd_module = SameFamilySuperTeacherKD(num_taps=3, student_dim=32, teacher_dim=48)
    _ = kd_module

    # Confirm default parser preserves requested Track #1 defaults and stride=2 architecture untouched.
    args = build_arg_parser().parse_args(["--init-ckpt", "init", "--out-dir", "out", "--data-root", "data"])
    assert args.projector_warmup_steps == 150
    assert args.alpha_logit == pytest.approx(0.70)
    assert args.tau == pytest.approx(1.8)
    assert args.alpha_hid == pytest.approx(0.15)
    assert args.alpha_rel == pytest.approx(0.15)
    assert args.llrd == pytest.approx(0.95)

    out_dir = save_eg2_checkpoint(
        student,
        tmp_path / "export_eg2",
        extra_meta={"superteacher_kd": {"zero_inference_overhead": True}},
    )
    heads_sd = load_file(str(out_dir / "herb_eg2_heads.safetensors"))
    bb_sd = load_file(str(out_dir / "backbone/model.safetensors"))
    assert all("projector" not in k.lower() for k in heads_sd)
    assert all("projector" not in k.lower() for k in bb_sd)

    proc = _DummyOffsetTokenizer()
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", staticmethod(lambda *a, **kw: proc))
    reloaded, _ = load_eg2_checkpoint(out_dir, dtype=torch.float32, device=torch.device("cpu"))
    assert reloaded.head.width == 24
    assert reloaded.config.scalar_mix_stride == 2


def test_gold_gating_disagreement_fallback_and_teacher_overflow_resilience() -> None:
    student = _make_tiny_eg2(text_hidden_size=32, head_width=24, scalar_mix_stride=2)
    kd_module = SameFamilySuperTeacherKD(num_taps=3, student_dim=32, teacher_dim=48)
    configure_eg2_kd_phase(student, kd_module, warmup_only=False)

    proc = _DummyOffsetTokenizer()
    chunk = _sample_mixed_chunk()[:2]  # item 0: choice gold=a (idx 0); item 1: overflow

    def _mock_teacher(items: Sequence[Mapping[str, Any]], keys_all: Sequence[Sequence[str]], dev: torch.device) -> dict[str, Any]:
        bsz = len(items)
        max_k = max(len(k) for k in keys_all)
        logits = torch.full((bsz, max_k), -1e4, dtype=torch.float32, device=dev)
        # Disagreement: gold is 'a' (pos 0 in sorted keys), force teacher highest logit onto non-gold key.
        gold_idx_0 = keys_all[0].index("a")
        wrong_idx_0 = (gold_idx_0 + 1) % len(keys_all[0])
        logits[0, : len(keys_all[0])] = 0.0
        logits[0, wrong_idx_0] = 6.0

        t_mask = torch.zeros((bsz, max_k), dtype=torch.bool, device=dev)
        t_mask[0, : len(keys_all[0])] = True
        per_item_taps = [{1: torch.randn(1 + len(keys_all[0]), 48), 3: torch.randn(1 + len(keys_all[0]), 48), 5: torch.randn(1 + len(keys_all[0]), 48)}, None]
        sab = torch.zeros((bsz, max_k, 32), dtype=torch.float32, device=dev)
        sab[0, : len(keys_all[0])] = torch.randn(len(keys_all[0]), 32)
        valid_mask = torch.tensor([True, False], dtype=torch.bool, device=dev)
        return {
            "logits": logits,
            "opt_mask": t_mask,
            "per_item_taps": per_item_taps,
            "sab_opt_vecs": sab,
            "valid_mask": valid_mask,
        }

    loss, stats = compute_superteacher_kd_step(
        student,
        proc,
        _mock_teacher,
        kd_module,
        chunk,
        device=torch.device("cpu"),
        rng=random.Random(3),
        tap_layers=(1, 3, 5),
        max_seq_len=256,
        warmup_only=False,
    )
    assert torch.isfinite(loss)
    assert stats["teacher_valid_frac"] == pytest.approx(0.5)
    assert stats["teacher_agree_rate"] == pytest.approx(0.0)
    assert stats["logit"] > 0.0


def test_load_superteacher_training_items_accepts_unscored_gold_parquets(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    extra_dir = tmp_path / "extra_pq"
    extra_dir.mkdir()
    table = pa.table(
        {
            "id": ["row_1"],
            "source_family": ["tools"],
            "source": ["unit_test"],
            "workflow": ["diag"],
            "state": ['{"ticket": "refund"}'],
            "questions": [json.dumps({"q0": {"type": "choice", "instructions": "Pick one", "criteria": {"a": "Yes", "b": "No"}}})],
            "gold": [json.dumps({"q0": {"type": "choice", "choice": "a", "probabilities": {"a": 1.0, "b": 0.0}}})],
            "teacher_probs": [None],
            "teacher_logits": [None],
        }
    )
    pq.write_table(table, extra_dir / "v40_unit_unscored.parquet")

    items, counts = load_superteacher_training_items(
        None,
        extra_parquet_dirs=[extra_dir],
        rng=random.Random(0),
        require_offline_kd=False,
    )
    assert len(items) == 1
    assert counts["v40_unit_unscored"] == 1
    assert items[0]["teacher_map"] is None
    assert items[0]["gold_map"] == {"a": 1.0, "b": 0.0}
