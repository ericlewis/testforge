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
    reduce_fixed_trainable_grads,
    resolve_matched_tap_layers,
    save_superteacher_student_checkpoint,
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
    pq.write_table(table, extra_dir / "train_unit_unscored.parquet")

    items, counts = load_superteacher_training_items(
        None,
        extra_parquet_dirs=[extra_dir],
        rng=random.Random(0),
        require_offline_kd=False,
    )
    assert len(items) == 1
    assert counts["train_unit_unscored"] == 1
    assert items[0]["teacher_map"] is None
    assert items[0]["gold_map"] == {"a": 1.0, "b": 0.0}


def test_extra_parquet_dir_firewall_before_open_and_seed9115_holdout_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    # 1. Firewall check runs BEFORE pq.ParquetFile is opened on forbidden paths/filenames.
    bad_dir = tmp_path / "extra_bad"
    bad_dir.mkdir()
    eval_file = bad_dir / "eval_sealed.parquet"
    eval_file.write_bytes(b"NOT_A_VALID_PARQUET")
    opened_paths: list[str] = []
    orig_pf = pq.ParquetFile

    def _spy_pf(path: Any, *a: Any, **kw: Any) -> Any:
        opened_paths.append(str(path))
        return orig_pf(path, *a, **kw)

    monkeypatch.setattr(pq, "ParquetFile", _spy_pf)
    with pytest.raises(ValueError, match="eval firewall"):
        load_superteacher_training_items(
            None,
            extra_parquet_dirs=[bad_dir],
            rng=random.Random(0),
        )
    assert opened_paths == []

    monkeypatch.setattr(pq, "ParquetFile", orig_pf)

    # 2. Protected stage3/v45 pack deterministically holds out seed=9115 row indices (min(300, N)).
    prot_dir = tmp_path / "extra_prot"
    prot_dir.mkdir()
    n_rows = 400
    rows_table = pa.table(
        {
            "id": [f"row_{i}" for i in range(n_rows)],
            "source_family": ["tools"] * n_rows,
            "source": ["unit_prot"] * n_rows,
            "workflow": ["diag"] * n_rows,
            "state": [f'{{"idx": {i}, "ticket": "refund"}}' for i in range(n_rows)],
            "questions": [
                json.dumps({"q0": {"type": "choice", "instructions": f"Pick {i}", "criteria": {"a": "Yes", "b": "No"}}})
                for i in range(n_rows)
            ],
            "gold": [json.dumps({"q0": {"type": "choice", "choice": "a", "probabilities": {"a": 1.0, "b": 0.0}}})] * n_rows,
            "teacher_probs": [None] * n_rows,
            "teacher_logits": [None] * n_rows,
        }
    )
    pq.write_table(rows_table, prot_dir / "v45_real_causal_400.parquet", row_group_size=100)

    all_indices = list(range(n_rows))
    random.Random(9115).shuffle(all_indices)
    expected_holdout = {f"Pick {i}" for i in all_indices[:300]}
    expected_keep = {f"Pick {i}" for i in all_indices[300:]}

    r0_items, _ = load_superteacher_training_items(
        None,
        extra_parquet_dirs=[prot_dir],
        rng=random.Random(1),
        rank=0,
        world_size=2,
        max_per_source=1000,
    )
    r1_items, _ = load_superteacher_training_items(
        None,
        extra_parquet_dirs=[prot_dir],
        rng=random.Random(2),
        rank=1,
        world_size=2,
        max_per_source=1000,
    )
    prompts_r0 = {it["question"] for it in r0_items}
    prompts_r1 = {it["question"] for it in r1_items}
    assert prompts_r0.isdisjoint(expected_holdout)
    assert prompts_r1.isdisjoint(expected_holdout)
    assert prompts_r0.isdisjoint(prompts_r1)
    assert prompts_r0 | prompts_r1 == expected_keep


def test_warmup_checkpoint_explicitly_persists_backbone_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import transformers
    from safetensors.torch import load_file

    student = _make_tiny_eg2(text_hidden_size=32, head_width=24, scalar_mix_stride=2)
    with torch.no_grad():
        marker_weight = student.backbone.language_model.embed_tokens.weight.detach().clone() + 0.375
        student.backbone.language_model.embed_tokens.weight.copy_(marker_weight)

    kd_module = SameFamilySuperTeacherKD(num_taps=3, student_dim=32, teacher_dim=48)
    counts = configure_eg2_kd_phase(student, kd_module, warmup_only=True)
    assert counts["trainable_text_backbone"] == 0
    assert all(not p.requires_grad for p in student.backbone.parameters())

    ckpt_dir = save_superteacher_student_checkpoint(student, tmp_path / "warmup_ckpt")
    assert (ckpt_dir / "backbone" / "model.safetensors").is_file()
    bb_sd = load_file(str(ckpt_dir / "backbone" / "model.safetensors"))
    emb_key = next(k for k in bb_sd if "embed_tokens.weight" in k)
    assert torch.allclose(bb_sd[emb_key], marker_weight)

    proc = _DummyOffsetTokenizer()
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", staticmethod(lambda *a, **kw: proc))
    reloaded, _ = load_eg2_checkpoint(ckpt_dir, dtype=torch.float32, device=torch.device("cpu"))
    assert torch.allclose(reloaded.backbone.language_model.embed_tokens.weight, marker_weight)


def test_noul_boolean_aliases_normalized_before_teacher_lookup() -> None:
    student = _make_tiny_eg2(text_hidden_size=32, head_width=24, scalar_mix_stride=2)
    teacher = _SyntheticCrossTokenizerHerb380M(hidden_size=48, width=32, tap_layers=(1, 3, 5))
    adapter = Herb380MSuperTeacherAdapter(teacher, tap_layers=(1, 3, 5), max_seq_len=256)
    kd_module = SameFamilySuperTeacherKD(num_taps=3, student_dim=32, teacher_dim=48)
    configure_eg2_kd_phase(student, kd_module, warmup_only=False)

    alias_chunk = [
        {
            "state": "Refund requested within 30 days",
            "question": "Approve refund?",
            "kind": "noul",
            "options": {"no": "Deny request", "yes": "Approve request"},
            "gold_map": {"yes": 1.0, "no": 0.0},
            "preserve_option_order": False,
        },
        {
            "state": "Account flagged for review",
            "question": "Allow auto-payout?",
            "kind": "noul",
            "options": {"False": "Block", "True": "Allow"},
            "gold_map": {"False": 1.0, "True": 0.0},
            "preserve_option_order": False,
        },
    ]

    t_out = adapter.extract_batch(
        alias_chunk,
        [["no", "yes"], ["False", "True"]],
        device=torch.device("cpu"),
    )
    assert bool(t_out["valid_mask"].all().item())
    assert bool(t_out["opt_mask"][0, :2].all().item())
    assert bool(t_out["opt_mask"][1, :2].all().item())

    proc = _DummyOffsetTokenizer()
    loss, stats = compute_superteacher_kd_step(
        student,
        proc,
        lambda its, keys, dev: adapter.extract_batch(its, keys, device=dev),
        kd_module,
        alias_chunk,
        device=torch.device("cpu"),
        rng=random.Random(11),
        tap_layers=(1, 3, 5),
        max_seq_len=256,
        warmup_only=False,
    )
    assert torch.isfinite(loss)
    assert stats["teacher_valid_frac"] == 1.0


def test_soft_gold_targets_preserved_on_teacher_disagreement_fallback() -> None:
    kd_module = SameFamilySuperTeacherKD(num_taps=3, student_dim=32, teacher_dim=48)
    s_logits = torch.tensor([[1.0, 2.0, 0.5]], dtype=torch.float32, requires_grad=True)
    # Teacher predicts option 0; gold argmax is 2 -> teacher disagrees!
    t_logits = torch.tensor([[5.0, 0.1, 0.2]], dtype=torch.float32)
    opt_mask = torch.tensor([[True, True, True]], dtype=torch.bool)
    gold_probs = torch.tensor([[0.0, 0.30, 0.70]], dtype=torch.float32)
    gold_idx = torch.tensor([2], dtype=torch.long)

    loss_soft, metrics_soft = kd_module.compute_super_teacher_kd_loss(
        s_logits,
        t_logits,
        gold_idx=gold_idx,
        gold_probs=gold_probs,
        opt_mask=opt_mask,
        alpha_logit=1.0,
        alpha_hid=0.0,
        alpha_rel=0.0,
    )
    expected_soft_ce = -(gold_probs * torch.log_softmax(s_logits, dim=-1)).sum(dim=-1).mean()
    expected_hard_ce = torch.nn.functional.cross_entropy(s_logits, gold_idx)
    assert metrics_soft["teacher_agree_rate"] == pytest.approx(0.0)
    assert loss_soft.item() == pytest.approx(expected_soft_ce.item(), rel=1e-5, abs=1e-6)
    assert abs(loss_soft.item() - expected_hard_ce.item()) > 0.1


def test_reduce_fixed_trainable_grads_2rank_missing_rank_collective(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import socket
    import torch.multiprocessing as mp
    import scripts.train_eg2_superteacher_kd as st_mod

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.close()

    out_dir = tmp_path / "ddp_collective"
    out_dir.mkdir()
    mp.spawn(
        _ddp_worker_missing_rank,
        args=(port, str(out_dir)),
        nprocs=2,
        join=True,
    )
    res_0 = torch.load(out_dir / "rank_0.pt", weights_only=False)
    res_1 = torch.load(out_dir / "rank_1.pt", weights_only=False)
    assert res_0["count"] == res_1["count"] > 0
    assert res_0["shapes"] == res_1["shapes"]
    assert res_0["rank_had_grad"] is True
    assert res_1["rank_had_grad"] is False
    for g0, g1 in zip(res_0["grads"], res_1["grads"]):
        assert torch.allclose(g0, g1, atol=1e-6)
        assert float(g0.abs().sum()) > 0.0

    # Also test ordered collective invocation directly when rank 1 supplies zero local gradients.
    torch.manual_seed(7)
    s_a = _make_tiny_eg2(text_hidden_size=32, head_width=24, scalar_mix_stride=2)
    kd_a = SameFamilySuperTeacherKD(num_taps=3, student_dim=32, teacher_dim=48)
    configure_eg2_kd_phase(s_a, kd_a, warmup_only=True)
    for idx, p in enumerate(kd_a.parameters()):
        p.grad = torch.full_like(p.data, float(idx + 1) * 0.5)

    torch.manual_seed(7)
    s_b = _make_tiny_eg2(text_hidden_size=32, head_width=24, scalar_mix_stride=2)
    kd_b = SameFamilySuperTeacherKD(num_taps=3, student_dim=32, teacher_dim=48)
    configure_eg2_kd_phase(s_b, kd_b, warmup_only=True)
    for p in (*s_b.parameters(), *kd_b.parameters()):
        assert p.grad is None

    seen_calls: list[list[tuple[str, tuple[int, ...]]]] = [[], []]

    def _make_recorder(rank_idx: int) -> Any:
        def _record(t: torch.Tensor, op: Any = None) -> None:
            del op
            seen_calls[rank_idx].append((str(t.dtype), tuple(t.shape)))

        return _record

    monkeypatch.setattr(st_mod.dist, "all_reduce", _make_recorder(0))
    red_a = reduce_fixed_trainable_grads(s_a, kd_a, world_size=2, is_dist=True)
    monkeypatch.setattr(st_mod.dist, "all_reduce", _make_recorder(1))
    red_b = reduce_fixed_trainable_grads(s_b, kd_b, world_size=2, is_dist=True)
    # No rank had grads on s_b/kd_b, so s_b stopped at flag check; verify same ordered reduction when flag > 0:
    assert red_a and red_b == []

    # Now coordinate rank 0 + rank 1 with flag all_reduce returning non-zero global count.
    seen_calls = [[], []]

    def _make_coord_recorder(rank_idx: int) -> Any:
        def _coord_all_reduce(t: torch.Tensor, op: Any = None) -> None:
            del op
            if t.numel() == 1 and t.dtype == torch.int32:
                t.fill_(1)
            seen_calls[rank_idx].append((str(t.dtype), tuple(t.shape)))

        return _coord_all_reduce

    for p in (*s_a.parameters(), *kd_a.parameters()):
        p.grad = None
    for idx, p in enumerate(kd_a.parameters()):
        p.grad = torch.full_like(p.data, float(idx + 1) * 0.5)
    for p in (*s_b.parameters(), *kd_b.parameters()):
        p.grad = None

    monkeypatch.setattr(st_mod.dist, "all_reduce", _make_coord_recorder(0))
    red_a2 = reduce_fixed_trainable_grads(s_a, kd_a, world_size=2, is_dist=True)
    monkeypatch.setattr(st_mod.dist, "all_reduce", _make_coord_recorder(1))
    red_b2 = reduce_fixed_trainable_grads(s_b, kd_b, world_size=2, is_dist=True)
    assert len(red_a2) == len(red_b2) > 0
    assert seen_calls[0] == seen_calls[1]


def _ddp_worker_missing_rank(rank: int, port: int, out_dir: str) -> None:
    import os
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=2)
    try:
        torch.manual_seed(101)
        student = _make_tiny_eg2(text_hidden_size=32, head_width=24, scalar_mix_stride=2)
        kd_module = SameFamilySuperTeacherKD(num_taps=3, student_dim=32, teacher_dim=48)
        configure_eg2_kd_phase(student, kd_module, warmup_only=True)

        proc = _DummyOffsetTokenizer()
        chunk = _sample_mixed_chunk()[:1]

        def _rank_teacher_fn(items: Sequence[Mapping[str, Any]], keys_all: Sequence[Sequence[str]], dev: torch.device) -> dict[str, Any]:
            bsz = len(items)
            max_k = len(keys_all[0])
            valid = rank == 0
            return {
                "logits": torch.zeros((bsz, max_k), dtype=torch.float32, device=dev),
                "opt_mask": torch.ones((bsz, max_k), dtype=torch.bool, device=dev),
                "per_item_taps": (
                    [{1: torch.ones(1 + max_k, 48), 3: torch.ones(1 + max_k, 48), 5: torch.ones(1 + max_k, 48)}]
                    if valid
                    else [None]
                ),
                "sab_opt_vecs": torch.zeros((bsz, max_k, 32), dtype=torch.float32, device=dev),
                "valid_mask": torch.tensor([valid], dtype=torch.bool, device=dev),
            }

        compute_superteacher_kd_step(
            student,
            proc,
            _rank_teacher_fn,
            kd_module,
            chunk,
            device=torch.device("cpu"),
            rng=random.Random(7),
            tap_layers=(1, 3, 5),
            max_seq_len=256,
            warmup_only=True,
            backward_scale=1.0,
        )
        rank_had_grad = any(p.grad is not None for p in kd_module.parameters())
        reduced = reduce_fixed_trainable_grads(student, kd_module, world_size=2, is_dist=True)
        torch.save(
            {
                "rank_had_grad": rank_had_grad,
                "count": len(reduced),
                "shapes": [tuple(p.shape) for p in reduced],
                "grads": [p.grad.detach().cpu().clone() for p in reduced if p.grad is not None],
            },
            Path(out_dir) / f"rank_{rank}.pt",
        )
    finally:
        dist.destroy_process_group()
