"""PyTorch verification suite (runs automatically when `torch` is installed; skipped cleanly on CPU-only laptops)."""

from __future__ import annotations

import json
import unittest

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed in local environment")
class TestTorchModules(unittest.TestCase):
    def test_hybrid_sab_head_zero_choice_flip_rate_and_score_only_rank_gating(self) -> None:
        from testforge.core.types import TYPE_CHOICE, TYPE_SCORE
        from testforge.modeling.heads import HybridSetAttentionHead

        torch.manual_seed(0)
        head = HybridSetAttentionHead(hidden_size=64, num_layers=6, width=48, sab_heads=6, sab_ffn=96, scalar_mix_stride=2)
        head.eval()

        q_vec = torch.randn(1, 64)
        o_vecs = torch.randn(1, 20, 64)
        mask = torch.ones(1, 20, dtype=torch.bool)
        q_num = torch.tensor([20], dtype=torch.long)

        # 1. Exact 0.0% choice flip rate across 20 random 20-way permutations!
        base_logits = head.score_pooled(q_vec, o_vecs, mask, torch.tensor([TYPE_CHOICE]), q_num)[0]
        for seed in range(20):
            g = torch.Generator().manual_seed(seed)
            perm = torch.randperm(20, generator=g)
            inv_perm = torch.argsort(perm)
            perm_logits = head.score_pooled(q_vec, o_vecs[:, perm, :], mask, torch.tensor([TYPE_CHOICE]), q_num)[0]
            restored = perm_logits[inv_perm]
            max_diff = float((base_logits - restored).abs().max().item())
            self.assertLess(max_diff, 1e-4)
            self.assertEqual(int(base_logits.argmax()), int(restored.argmax()))

        # 2. Score questions ARE order-aware (rank embeddings active ONLY on TYPE_SCORE)
        score_a = head.score_pooled(q_vec, o_vecs, mask, torch.tensor([TYPE_SCORE]), q_num)[0]
        rev = torch.arange(19, -1, -1)
        score_b = head.score_pooled(q_vec, o_vecs[:, rev, :], mask, torch.tensor([TYPE_SCORE]), q_num)[0][rev]
        self.assertGreater(float((score_a - score_b).abs().max().item()), 1e-4)

    def test_zero_wd_param_groups_and_mixed_dtype_edm2_ema(self) -> None:
        from testforge.modeling.heads import HybridSetAttentionHead
        from testforge.training.ema_merge import DualEDM2PowerEMA
        from testforge.training.losses import audit_zero_wd_names, build_optimizer_param_groups

        class _TinyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = nn.Sequential(nn.Linear(32, 32))
                self.head = HybridSetAttentionHead(hidden_size=32, num_layers=2, width=24, sab_heads=4, sab_ffn=48)

        m = _TinyModel()
        groups = build_optimizer_param_groups(m, encoder_lr=1.2e-5, head_lr=1.2e-4)
        self.assertEqual(audit_zero_wd_names(groups), [])

        # Simulate mixed BF16 backbone + FP32 head -> DualEDM2PowerEMA must update cleanly
        m.backbone.to(dtype=torch.bfloat16)
        ema = DualEDM2PowerEMA(m, gammas=(16.97, 6.94))
        ema.pause()
        self.assertEqual(ema.update(m), (1.0, 1.0))
        ema.reset_from(m)
        betas = ema.update(m)
        self.assertEqual(betas, (0.0, 0.0))

    def test_gate3_wclip_distill_and_hybrid_rlcd_backward(self) -> None:
        from testforge.core.types import TYPE_CHOICE, TYPE_SCORE, RowMode
        from testforge.distill.wclip_distill import Gate3WClipDistillLoss
        from testforge.training.rlcd_flywheel import HybridRLCDLoss

        z = torch.randn((3, 5), requires_grad=True)
        p_t = torch.tensor([[0.80, 0.06, 0.05, 0.05, 0.04], [0.1, 0.1, 0.6, 0.1, 0.1], [0.5, 0.3, 0.1, 0.05, 0.05]])
        y_g = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0], [0.3, 0.5, 0.1, 0.05, 0.05]])
        mask = torch.ones((3, 5), dtype=torch.bool)

        distill_loss, _ = Gate3WClipDistillLoss()(
            z, p_t, y_g, mask, torch.tensor([TYPE_CHOICE, TYPE_SCORE, TYPE_CHOICE]), torch.tensor([5, 5, 5])
        )
        distill_loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())

        z2 = torch.randn((3, 5), requires_grad=True)
        rlcd = HybridRLCDLoss()
        rl_loss, rm = rlcd(
            logits=z2,
            opt_mask=mask,
            q_types=torch.tensor([TYPE_CHOICE, TYPE_CHOICE, TYPE_SCORE]),
            q_num_opts=torch.tensor([5, 5, 5]),
            row_modes=torch.tensor([int(RowMode.SUPERVISED_GOLD), int(RowMode.BANDIT_ACTION), int(RowMode.BANDIT_CUTPOINT)]),
            targets=y_g,
            actions=torch.tensor([0, 2, 1]),
            outcomes=torch.tensor([0.0, 1.0, 1.0]),
            propensities=torch.tensor([1.0, 0.5, 0.5]),
            ref_logits=z2.detach().clone(),
        )
        rl_loss.backward()
        self.assertTrue(torch.isfinite(z2.grad).all())
        self.assertEqual(rm["should_halt"], 0.0)

    def test_typed_decision_model_forward_tree_batch_and_permutation_invariance(self) -> None:
        from testforge.core.types import DecisionConfig, TYPE_CHOICE
        from testforge.modeling.decision_model import TypedDecisionModel
        from testforge.modeling.sequence import build_prefix_tree_sequence
        from testforge.training.train_from_scratch import TokenizedTreeItem, collate_tree_batch

        class _MockConfig:
            model_type = "modernbert"
            hidden_size = 32
            num_hidden_layers = 2
            max_position_embeddings = 512

        class _MockOutput:
            def __init__(self, last_hidden_state: torch.Tensor) -> None:
                self.last_hidden_state = last_hidden_state
                self.hidden_states = None

        class _MockBackbone(nn.Module):
            """Positional+mask-respecting toy encoder verifying exact Prefix-Tree tree batching."""

            def __init__(self) -> None:
                super().__init__()
                self.config = _MockConfig()
                self.emb = nn.Embedding(100, 32)
                self.pos_emb = nn.Embedding(128, 32)
                self.proj = nn.Linear(32, 32)

            def forward(self, input_ids, position_ids=None, attention_mask=None, **kwargs):
                x = self.emb(input_ids) + self.pos_emb(position_ids.clamp(0, 127))
                # Masked mean over allowed keys (proves mask blocks sibling leak & PAD!)
                attn = attention_mask[:, 0].float()  # [B, L, L]
                attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1.0)
                mixed = torch.bmm(attn, self.proj(x))
                return _MockOutput(mixed)

        torch.manual_seed(7)
        cfg = DecisionConfig(backbone_id="mock", model_type="modernbert", sequence="tree", head_type="cosine", head_width=24)
        dm = TypedDecisionModel(_MockBackbone(), cfg).eval()

        s_ids = [10, 11, 12, 13]
        q_ids = [20, 21]
        opts_a = [[30, 31], [40, 41], [50, 51]]
        perm = [2, 0, 1]
        opts_b = [opts_a[i] for i in perm]
        inv_perm = [perm.index(i) for i in range(3)]

        it_a = TokenizedTreeItem(
            seq=build_prefix_tree_sequence(s_ids, [q_ids], [opts_a], max_seq_len=64, pad_multiple=1, sep_token_id=2),
            q_type=TYPE_CHOICE,
            target_probs=[0.0, 1.0, 0.0],
            state_truncated=False,
        )
        it_b = TokenizedTreeItem(
            seq=build_prefix_tree_sequence(s_ids, [q_ids], [opts_b], max_seq_len=64, pad_multiple=1, sep_token_id=2),
            q_type=TYPE_CHOICE,
            target_probs=[0.0, 0.0, 1.0],
            state_truncated=False,
        )
        batch = collate_tree_batch([it_a, it_b], local_window_radius=128, pad_multiple=8, device=torch.device("cpu"))
        logits = dm.forward_tree_batch(batch, use_bf16_autocast=False)
        self.assertEqual(tuple(logits.shape), (2, 3))
        z_a = logits[0]
        z_b_restored = logits[1][inv_perm]
        self.assertLess(float((z_a - z_b_restored).abs().max().item()), 1e-5)
        self.assertEqual(int(z_a.argmax()), int(z_b_restored.argmax()))

    def test_cosine_span_head_pre_head_norm_zero_wd_and_config_roundtrip(self) -> None:
        from testforge.core.types import DecisionConfig, TYPE_CHOICE
        from testforge.modeling.heads import CosineSpanHead
        from testforge.training.losses import audit_zero_wd_names, build_optimizer_param_groups

        cfg = DecisionConfig(head_type="cosine", use_input_norm=True)
        cfg_rt = DecisionConfig.from_dict(cfg.to_dict())
        self.assertTrue(cfg_rt.use_input_norm)

        class _TinyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = nn.Sequential(nn.Linear(32, 32))
                self.head = CosineSpanHead(hidden_size=32, width=24, use_input_norm=True)

        m = _TinyModel().eval()
        self.assertIsNotNone(m.head.q_norm)
        self.assertIsNotNone(m.head.o_norm)
        groups = build_optimizer_param_groups(m, encoder_lr=2.5e-5, head_lr=3e-4)
        self.assertEqual(audit_zero_wd_names(groups), [])

        torch.manual_seed(3)
        q_vec = torch.randn(1, 32) * 20.0
        o_vecs = torch.randn(1, 5, 32) * 20.0
        mask = torch.ones(1, 5, dtype=torch.bool)
        perm = torch.tensor([3, 1, 4, 0, 2])
        inv_perm = torch.argsort(perm)
        z_a = m.head.score_pooled(q_vec, o_vecs, mask, torch.tensor([TYPE_CHOICE]), torch.tensor([5]))[0]
        z_b = m.head.score_pooled(q_vec, o_vecs[:, perm, :], mask, torch.tensor([TYPE_CHOICE]), torch.tensor([5]))[0][inv_perm]
        self.assertLess(float((z_a - z_b).abs().max().item()), 1e-5)
        self.assertEqual(int(z_a.argmax()), int(z_b.argmax()))

    def test_gradient_checkpointing_matches_standard_forward_and_backward(self) -> None:
        from testforge.core.types import DecisionConfig, TYPE_CHOICE
        from testforge.modeling.decision_model import TypedDecisionModel
        from testforge.modeling.sequence import build_prefix_tree_sequence
        from testforge.training.train_from_scratch import TokenizedTreeItem, collate_tree_batch

        class _UltraCfg:
            model_type = "ultrabert"
            hidden_size = 24
            num_hidden_layers = 4
            num_attention_heads = 2
            attention_windows = [None, 4, None, 4]
            rope_theta = [10000.0, 10000.0, 10000.0, 10000.0]
            local_window_radius = 4
            max_position_embeddings = 128

        class _UltraLayer(nn.Module):
            def __init__(self, hidden: int) -> None:
                super().__init__()
                self.proj = nn.Linear(hidden, hidden)

            def forward(self, hidden_states, attention_mask=None, position_ids=None, position_embeddings=None, sliding_window=None):
                del position_ids, position_embeddings, sliding_window
                attn = (attention_mask[:, 0] > -1.0).float()
                attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1.0)
                return hidden_states + torch.tanh(torch.bmm(attn, self.proj(hidden_states)))

        class _DummyRoPE(nn.Module):
            def forward(self, x, p):
                del p
                return (x, x)

        class _UltraBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = _UltraCfg()
                self.embed_tokens = nn.Embedding(100, 24)
                self.layers = nn.ModuleList([_UltraLayer(24) for _ in range(4)])
                self.rotary_emb = nn.ModuleDict({"10000_0": _DummyRoPE()})
                self.norm = nn.LayerNorm(24)

        for head_type in ("native_cosine", "hybrid_sab"):
            torch.manual_seed(17)
            cfg = DecisionConfig(
                backbone_id="mock-ultra",
                model_type="ultrabert",
                sequence="tree",
                head_type=head_type,
                head_width=18,
                sab_heads=3,
                sab_ffn=36,
                scalar_mix_stride=2,
            )
            m_std = TypedDecisionModel(_UltraBackbone(), cfg).train()
            m_chk = TypedDecisionModel(_UltraBackbone(), cfg).train()
            m_chk.load_state_dict(m_std.state_dict())
            m_chk.enable_gradient_checkpointing(True)

            it = TokenizedTreeItem(
                seq=build_prefix_tree_sequence([5, 6, 7], [[8, 9]], [[[10, 11], [12, 13], [14, 15]]], max_seq_len=32, pad_multiple=1, sep_token_id=2),
                q_type=TYPE_CHOICE,
                target_probs=[0.0, 1.0, 0.0],
                state_truncated=False,
            )
            batch = collate_tree_batch([it], local_window_radius=4, pad_multiple=4, device=torch.device("cpu"))

            z_std = m_std.forward_tree_batch(batch, use_bf16_autocast=False)
            z_chk = m_chk.forward_tree_batch(batch, use_bf16_autocast=False)
            self.assertLess(float((z_std - z_chk).abs().max().item()), 1e-5)

            z_std.pow(2).sum().backward()
            z_chk.pow(2).sum().backward()
            for (n1, p1), (n2, p2) in zip(m_std.named_parameters(), m_chk.named_parameters()):
                self.assertEqual(n1, n2)
                if p1.grad is not None or p2.grad is not None:
                    self.assertIsNotNone(p1.grad, n1)
                    self.assertIsNotNone(p2.grad, n2)
                    self.assertLess(float((p1.grad - p2.grad).abs().max().item()), 1e-4, n1)

    def test_portable_hybrid_sab_head_parity_clef_type_remap_and_safetensors_roundtrip(self) -> None:
        from dataclasses import dataclass
        import tempfile
        from pathlib import Path
        from transformers import PreTrainedModel, PretrainedConfig
        from testforge.core.types import DecisionConfig, TYPE_CHOICE, TYPE_NOUL, TYPE_SCORE
        from testforge.modeling.decision_model import TypedDecisionModel
        from testforge.modeling.portable_hybrid_sab_head import PortableHybridSetAttentionHead

        @dataclass(frozen=True)
        class _MockClefQ:
            question_id: str
            question_type: int
            question_span: tuple[int, int]
            option_spans: tuple[tuple[int, int], ...]

        @dataclass(frozen=True)
        class _MockClefRecord:
            questions: tuple[_MockClefQ, ...]

        class _UltraHFConfig(PretrainedConfig):
            model_type = "ultrabert"

            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.hidden_size = 24
                self.num_hidden_layers = 4
                self.num_attention_heads = 2
                self.attention_windows = [None, 4, None, 4]
                self.local_window_radius = 4
                self.max_position_embeddings = 128

        class _DummyBackbone(PreTrainedModel):
            config_class = _UltraHFConfig
            _supports_sdpa = True

            def __init__(self, config: _UltraHFConfig | None = None) -> None:
                cfg = config or _UltraHFConfig()
                super().__init__(cfg)
                self.proj = nn.Linear(cfg.hidden_size, cfg.hidden_size)
                self.post_init()

        # 1. Exact state_dict parity + Clef type remap (0=noul->2, 1=choice->0, 2=score->1)
        torch.manual_seed(99)
        dm = TypedDecisionModel(
            _DummyBackbone(),
            DecisionConfig(
                backbone_id="dummy",
                model_type="ultrabert",
                sequence="tree",
                head_type="hybrid_sab",
                head_width=18,
                sab_heads=3,
                sab_ffn=36,
                scalar_mix_stride=2,
            ),
        ).eval()
        # Perturb per-type & rank params away from init so type-index swaps would show large error
        with torch.no_grad():
            dm.head.log_scale.copy_(torch.tensor([1.5, 2.2, 0.8]))
            dm.head.card_slope.copy_(torch.tensor([0.2, -0.3, 0.1]))
            dm.head.lin_gate.copy_(torch.tensor([0.4, -0.2, 0.7]))
            dm.head.rank_gate.fill_(0.85)

        phead = PortableHybridSetAttentionHead(
            hidden_size=24,
            num_layers=4,
            width=18,
            sab_heads=3,
            sab_ffn=36,
            scalar_mix_stride=2,
        ).eval()
        phead.load_state_dict(dm.head.state_dict(), strict=True)

        # Verify scalar_mix parity across 4+layers
        layer_hs = {i: torch.randn(2, 20, 24) for i in (1, 3)}
        self.assertLess(float((dm.head.scalar_mix(layer_hs) - phead.scalar_mix(layer_hs)).abs().max().item()), 1e-6)

        hidden = torch.randn(1, 20, 24)
        # 3 questions in one record: choice (K=3), score (K=4), noul (K=2)
        q_choice = _MockClefQ("qc", 1, (2, 5), ((6, 8), (8, 10), (10, 12)))
        q_score = _MockClefQ("qs", 2, (3, 6), ((7, 9), (9, 11), (11, 13), (13, 15)))
        q_noul = _MockClefQ("qn", 0, (4, 7), ((15, 17), (17, 19)))
        rec = _MockClefRecord(questions=(q_choice, q_score, q_noul))

        z_portable = phead.score_from_spans(hidden, [rec])  # [3, 4]
        for q_idx, (cq, tf_type) in enumerate([(q_choice, TYPE_CHOICE), (q_score, TYPE_SCORE), (q_noul, TYPE_NOUL)]):
            qv = dm.head.span_pool.pool_spans(hidden[0], [cq.question_span], role="question")  # [1, 24]
            ov = dm.head.span_pool.pool_spans(hidden[0], cq.option_spans, role="option").unsqueeze(0)  # [1, K, 24]
            mask = torch.ones((1, len(cq.option_spans)), dtype=torch.bool)
            z_ref = dm.head.score_pooled(qv, ov, mask, torch.tensor([tf_type]), torch.tensor([len(cq.option_spans)]))[0]
            self.assertLess(float((z_portable[q_idx, : len(cq.option_spans)] - z_ref).abs().max().item()), 1e-5)

        # Verify choice/noul permutation equivariance & score ordinal sensitivity on portable head
        rec_perm = _MockClefRecord(
            questions=(
                _MockClefQ("qc", 1, q_choice.question_span, (q_choice.option_spans[2], q_choice.option_spans[0], q_choice.option_spans[1])),
                _MockClefQ("qs", 2, q_score.question_span, tuple(reversed(q_score.option_spans))),
                _MockClefQ("qn", 0, q_noul.question_span, (q_noul.option_spans[1], q_noul.option_spans[0])),
            )
        )
        z_perm = phead.score_from_spans(hidden, [rec_perm])
        self.assertLess(float((z_portable[0, :3] - z_perm[0, [1, 2, 0]]).abs().max().item()), 1e-5)
        self.assertLess(float((z_portable[2, :2] - z_perm[2, [1, 0]]).abs().max().item()), 1e-5)
        self.assertGreater(float((z_portable[1, :4] - z_perm[1, [3, 2, 1, 0]]).abs().max().item()), 1e-3)

        # 2. Verify save_pretrained -> joint_head.safetensors roundtrip without decision_head.pt
        from transformers import AutoConfig, AutoModel

        AutoConfig.register("ultrabert", _UltraHFConfig, exist_ok=True)
        AutoModel.register(_UltraHFConfig, _DummyBackbone, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dm.save_pretrained(td_path)
            self.assertTrue((td_path / "joint_head.safetensors").is_file())
            jh_cfg = json.loads((td_path / "joint_head_config.json").read_text(encoding="utf-8"))
            self.assertEqual(jh_cfg["kind"], "hybrid_sab")
            self.assertEqual(jh_cfg["width"], 18)
            self.assertEqual(jh_cfg["scalar_mix_stride"], 2)
            # Remove decision_head.pt + decision_config.json to prove portable safetensors path works standalone
            (td_path / "decision_head.pt").unlink()
            (td_path / "decision_config.json").unlink()
            loaded = TypedDecisionModel.from_hf_pretrained(td_path, local_files_only=True)
            self.assertEqual(loaded.decision_config.head_type, "hybrid_sab")
            for k, v in dm.head.state_dict().items():
                self.assertLess(float((loaded.head.state_dict()[k] - v).abs().max().item()), 1e-6, k)

    def test_flat_pack_shared_state_packs_multi_q_and_isolates_empty_states(self) -> None:
        from testforge.core.types import DecisionConfig, DecisionQuestion, OptionSpec
        from testforge.modeling.decision_model import TypedDecisionModel
        from testforge.training.train_from_scratch import collate_tree_batch, pretokenize_examples

        class _CharTok:
            pad_token_id = 0
            sep_token_id = 2
            bos_token_id = 1

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                _ = add_special_tokens
                return [3 + (ord(ch) % 90) for ch in text[:40]]

        tok = _CharTok()
        examples = []
        # 3 independent empty-state rows MUST remain isolated (not packed together!)
        for i in range(3):
            examples.append(
                {
                    "state_text": "{}",
                    "question": DecisionQuestion(
                        qid=f"empty_{i}",
                        kind="choice",
                        prompt=f"Post {i}",
                        options=[
                            OptionSpec(id="A", label="against", description="against"),
                            OptionSpec(id="B", label="favor", description="favor"),
                            OptionSpec(id="C", label="neutral", description="neutral"),
                        ],
                        target_probs=[0.0, 0.0, 1.0],
                    ),
                }
            )
        # 16 questions sharing one non-empty state MUST pack into 1 item under pack_shared_state=True
        shared_state = '{"review": "Compact espresso grinder keeps static near zero."}'
        for qi in range(16):
            examples.append(
                {
                    "state_text": shared_state,
                    "question": DecisionQuestion(
                        qid=f"q_{qi}",
                        kind="choice",
                        prompt=f"Q{qi}?",
                        options=[
                            OptionSpec(id="no", label="no", description="no"),
                            OptionSpec(id="yes", label="yes", description="yes"),
                        ],
                        target_probs=[0.0, 1.0] if qi == 3 else [1.0, 0.0],
                    ),
                }
            )

        items, _vis = pretokenize_examples(
            examples,
            tok,
            max_seq_len=2048,
            pad_token_id=0,
            sep_token_id=2,
            bos_token_id=1,
            render_format="lean_start",
            layout="state_first",
            pack_shared_state=True,
            max_questions_per_seq=64,
        )
        self.assertEqual(len(items), 4)
        solo_counts = [len(it.resolved_q_types) for it in items]
        self.assertEqual(sorted(solo_counts), [1, 1, 1, 16])

        batch = collate_tree_batch(
            items,
            local_window_radius=16,
            pad_multiple=8,
            attention_mode="flat",
            device=torch.device("cpu"),
        )
        self.assertEqual(int(batch["targets"].shape[0]), 19)
        for b, it in enumerate(items):
            ul = it.seq.unpadded_len
            self.assertEqual(batch["pos_ids"][b, :ul].tolist(), list(range(ul)))
            self.assertTrue(bool(batch["global_mask"][b, :ul, :ul].all()))

        class _SimpleCfg:
            model_type = "mock"
            hidden_size = 24
            num_hidden_layers = 4
            attention_windows = [16, None, 16, None]
            rope_theta = [10000.0] * 4

        class _SimpleBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = _SimpleCfg()
                self.emb = nn.Embedding(100, 24)
                self.layers = nn.ModuleList([nn.Linear(24, 24) for _ in range(4)])

            def forward(self, input_ids, position_ids=None, attention_mask=None, output_hidden_states=False, return_dict=True):
                _ = (position_ids, attention_mask, return_dict)
                h = self.emb(input_ids)
                all_hs = [h]
                for layer in self.layers:
                    h = h + torch.tanh(layer(h))
                    all_hs.append(h)

                class _Out:
                    def __init__(self, last_hidden_state, hidden_states):
                        self.last_hidden_state = last_hidden_state
                        self.hidden_states = hidden_states

                return _Out(h, tuple(all_hs) if output_hidden_states else None)

        for head_type in ("native_cosine", "hybrid_sab"):
            cfg = DecisionConfig(
                backbone_id="mock",
                model_type="mock",
                sequence="sequential",
                layout="state_first",
                head_type=head_type,
                head_width=18,
                sab_heads=3,
                sab_ffn=36,
                scalar_mix_stride=2,
            )
            dm = TypedDecisionModel(_SimpleBackbone(), cfg).train()
            logits = dm.forward_tree_batch(batch, use_bf16_autocast=False)
            self.assertEqual(tuple(logits.shape), (19, 3))
            logits.pow(2).sum().backward()

    def test_skip_dense_masks_and_forward_alias_match_4d_flat(self) -> None:
        from testforge.core.types import DecisionConfig, DecisionQuestion, OptionSpec
        from testforge.modeling.decision_model import TypedDecisionModel
        from testforge.training.train_from_scratch import collate_tree_batch, pretokenize_examples

        class _Tok:
            pad_token_id = 0
            sep_token_id = 2
            bos_token_id = 1

            def encode(self, text: str, add_special_tokens: bool = False):
                return [3 + (sum(ord(c) for c in w) % 70) for w in str(text).split()] or [4]

        examples = [
            {
                "state_text": f"Memo {i}: inventory count reconciled at warehouse bay {i}.",
                "question": DecisionQuestion(
                    qid="answer",
                    kind="noul",
                    prompt="Is inventory reconciled?",
                    options=[OptionSpec("0", "No", "No"), OptionSpec("1", "Yes", "Yes")],
                    target_probs=[0.0, 1.0] if i % 2 == 0 else [1.0, 0.0],
                ),
            }
            for i in range(4)
        ]
        items, _ = pretokenize_examples(
            examples,
            _Tok(),
            max_seq_len=256,
            pad_token_id=0,
            sep_token_id=2,
            bos_token_id=1,
            render_format="lean_start",
            layout="state_first",
        )
        b_dense = collate_tree_batch(
            items,
            local_window_radius=8,
            pad_multiple=8,
            attention_mode="flat",
            skip_dense_masks=False,
            device=torch.device("cpu"),
        )
        b_2d = collate_tree_batch(
            items,
            local_window_radius=8,
            pad_multiple=8,
            attention_mode="flat",
            skip_dense_masks=True,
            device=torch.device("cpu"),
        )
        self.assertNotIn("global_mask", b_2d)
        self.assertNotIn("local_mask", b_2d)
        self.assertIn("attention_mask_2d", b_2d)
        for b, it in enumerate(items):
            ul = it.seq.unpadded_len
            self.assertTrue(bool((b_2d["attention_mask_2d"][b, :ul] == 1).all()))
            self.assertTrue(bool((b_2d["attention_mask_2d"][b, ul:] == 0).all()))

        class _MaskCheckCfg:
            model_type = "mock"
            hidden_size = 16
            num_hidden_layers = 2
            attention_windows = [8, None]
            rope_theta = [10000.0, 10000.0]

        seen_effective_vis: list[torch.Tensor] = []

        class _MaskCheckBackbone(nn.Module):
            """Attention-consuming mock backbone verifying 2D vs 4D mask visibility and pad isolation."""

            def __init__(self) -> None:
                super().__init__()
                self.config = _MaskCheckCfg()
                self.emb = nn.Embedding(100, 16)
                self.q_proj = nn.Linear(16, 16, bias=False)
                self.k_proj = nn.Linear(16, 16, bias=False)
                self.v_proj = nn.Linear(16, 16, bias=False)
                self.out_proj = nn.Linear(16, 16, bias=False)

            def forward(self, input_ids, position_ids=None, attention_mask=None, output_hidden_states=False, return_dict=True):
                _ = (position_ids, output_hidden_states, return_dict)
                x = self.emb(input_ids)  # [B, L, H]
                bsz, seq_len, hdim = x.shape
                assert attention_mask is not None
                if attention_mask.ndim == 2:
                    # Standard HF 2D valid-token mask [B, L] -> key visibility [B, L, L]
                    valid = attention_mask.bool()
                    vis = valid.unsqueeze(2) & valid.unsqueeze(1)
                    eye = torch.eye(seq_len, dtype=torch.bool, device=x.device).unsqueeze(0)
                    vis = vis | ((~vis.any(dim=-1, keepdim=True)) & eye)
                elif attention_mask.ndim == 4:
                    m = attention_mask[:, 0]
                    vis = m.bool() if m.dtype == torch.bool else (m > -1e4)
                else:
                    raise AssertionError(f"Unexpected mask ndim={attention_mask.ndim}")
                seen_effective_vis.append(vis.detach().clone())

                q = self.q_proj(x)
                k = self.k_proj(x)
                v = self.v_proj(x)
                scores = torch.matmul(q, k.transpose(-2, -1)) / (hdim ** 0.5)
                scores = scores.masked_fill(~vis, -1e9)
                attn = torch.softmax(scores, dim=-1)
                h = torch.tanh(self.out_proj(torch.matmul(attn, v)))

                class _Out:
                    last_hidden_state = h
                    hidden_states = None

                return _Out()

        cfg = DecisionConfig(
            backbone_id="mock",
            model_type="mock",
            sequence="sequential",
            layout="state_first",
            head_type="native_cosine",
            head_width=12,
        )
        torch.manual_seed(17)
        dm = TypedDecisionModel(_MaskCheckBackbone(), cfg).eval()
        with torch.no_grad():
            z_dense = dm.forward_tree_batch(b_dense, use_bf16_autocast=False)
            z_2d = dm(b_2d, use_bf16_autocast=False)

            # Mutate padding token IDs so any padding leak changes valid-token outputs immediately
            b_dense_alt = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b_dense.items()}
            b_2d_alt = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b_2d.items()}
            for b_i, it in enumerate(items):
                ul = it.seq.unpadded_len
                if ul < b_dense_alt["input_ids"].size(1):
                    b_dense_alt["input_ids"][b_i, ul:] = 91
                    b_2d_alt["input_ids"][b_i, ul:] = 91
            z_dense_alt = dm.forward_tree_batch(b_dense_alt, use_bf16_autocast=False)
            z_2d_alt = dm(b_2d_alt, use_bf16_autocast=False)

        self.assertTrue(torch.equal(seen_effective_vis[0], seen_effective_vis[1]))
        for b_i, it in enumerate(items):
            ul = it.seq.unpadded_len
            if ul < seen_effective_vis[0].size(1):
                self.assertFalse(bool(seen_effective_vis[0][b_i, :ul, ul:].any()))
                self.assertFalse(bool(seen_effective_vis[1][b_i, :ul, ul:].any()))
        self.assertTrue(torch.allclose(z_dense, z_2d, atol=1e-5))
        self.assertTrue(torch.allclose(z_dense, z_dense_alt, atol=1e-6))
        self.assertTrue(torch.allclose(z_2d, z_2d_alt, atol=1e-6))

    def test_prefetch_collated_batches_order_early_break_and_error(self) -> None:
        from unittest.mock import patch
        from testforge.training.train_from_scratch import _prefetch_collated_batches

        chunks = [[i] for i in range(8)]
        with patch("torch.cuda.set_device") as mock_set_dev:
            got = [
                b["val"]
                for b in _prefetch_collated_batches(
                    chunks, lambda c: {"val": c[0] * 10}, max_prefetch=2, cuda_device=torch.device("cuda")
                )
            ]
        self.assertEqual(got, [i * 10 for i in range(8)])
        mock_set_dev.assert_called_once_with(0)

        partial = []
        for b in _prefetch_collated_batches(chunks, lambda c: {"val": c[0]}, max_prefetch=2):
            partial.append(b["val"])
            if len(partial) == 2:
                break
        self.assertEqual(partial, [0, 1])

        def _bad_collate(c):
            if c[0] == 2:
                raise ValueError("boom_prefetch")
            return {"val": c[0]}

        with self.assertRaisesRegex(ValueError, "boom_prefetch"):
            list(_prefetch_collated_batches(chunks, _bad_collate, max_prefetch=2))

    def test_tf32_cli_flag_defaults_true_and_supports_no_tf32(self) -> None:
        from testforge.training.train_from_scratch import build_arg_parser

        base = ["--backbone", "b", "--train-parquet", "t.parquet", "--val-parquet", "v.parquet", "--out-dir", "o"]
        parser = build_arg_parser()
        self.assertTrue(parser.parse_args(base).tf32)
        self.assertTrue(parser.parse_args([*base, "--tf32"]).tf32)
        self.assertFalse(parser.parse_args([*base, "--no-tf32"]).tf32)

    def test_load_tern_parquet_examples_ddp_state_sharding(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        import pyarrow as pa
        import pyarrow.parquet as pq
        from testforge.training.train_from_scratch import load_tern_parquet_examples

        rows: list[dict[str, str]] = []
        # 8 distinct non-empty states x 3 rows each (24 rows)
        for s_idx in range(8):
            state_str = json.dumps({"doc": f"Shared non-empty document {s_idx} for DDP state sharding"})
            for q_idx in range(3):
                rows.append(
                    {
                        "id": f"st_{s_idx}_{q_idx}",
                        "source_family": "unit",
                        "source": "unit_state",
                        "workflow": "unit",
                        "triplet_id": "",
                        "state": state_str,
                        "questions": json.dumps(
                            {
                                "q1": {
                                    "type": "choice",
                                    "instructions": f"Question {q_idx}",
                                    "criteria": {"a": "alpha", "b": "beta"},
                                }
                            }
                        ),
                        "gold": json.dumps({"q1": {"probabilities": {"a": 1.0, "b": 0.0}}}),
                    }
                )
        # 1 triplet group of 3 rows sharing triplet_id across distinct states
        for t_idx in range(3):
            rows.append(
                {
                    "id": f"trip_{t_idx}",
                    "source_family": "unit",
                    "source": "unit_triplet",
                    "workflow": "unit",
                    "triplet_id": "triplet_group_007",
                    "state": json.dumps({"doc": f"Distinct triplet state {t_idx}"}),
                    "questions": json.dumps(
                        {
                            "q1": {
                                "type": "choice",
                                "instructions": "Triplet question",
                                "criteria": {"a": "alpha", "b": "beta"},
                            }
                        }
                    ),
                    "gold": json.dumps({"q1": {"probabilities": {"a": 0.0, "b": 1.0}}}),
                }
            )
        # 16 empty-state solo rows should distribute across multiple ranks rather than collapsing onto 1
        for e_idx in range(16):
            rows.append(
                {
                    "id": f"empty_{e_idx}",
                    "source_family": "unit",
                    "source": "unit_empty",
                    "workflow": "unit",
                    "triplet_id": "",
                    "state": "{}",
                    "questions": json.dumps(
                        {
                            "q1": {
                                "type": "choice",
                                "instructions": f"Empty state q {e_idx}",
                                "criteria": {"a": "alpha", "b": "beta"},
                            }
                        }
                    ),
                    "gold": json.dumps({"q1": {"probabilities": {"a": 1.0, "b": 0.0}}}),
                }
            )

        with tempfile.TemporaryDirectory() as td:
            pq_path = Path(td) / "ddp_shard_test.parquet"
            cols = list(rows[0].keys())
            pq.write_table(pa.table({c: pa.array([r[c] for r in rows], type=pa.string()) for c in cols}), pq_path)

            all_exs, all_stats = load_tern_parquet_examples([pq_path])
            self.assertEqual(all_stats["admitted_examples"], len(rows))
            all_ids = {ex["row_id"] for ex in all_exs}

            rank_id_sets: list[set[str]] = []
            state_to_ranks: dict[str, set[int]] = {}
            triplet_ranks: set[int] = set()
            empty_ranks_seen: set[int] = set()
            for r in range(4):
                r_exs, _ = load_tern_parquet_examples([pq_path], ddp_rank=r, ddp_world_size=4)
                r_ids = {ex["row_id"] for ex in r_exs}
                rank_id_sets.append(r_ids)
                for ex in r_exs:
                    rid = ex["row_id"]
                    if rid.startswith("st_"):
                        state_to_ranks.setdefault(ex["raw_state"], set()).add(r)
                    elif rid.startswith("trip_"):
                        triplet_ranks.add(r)
                    elif rid.startswith("empty_"):
                        empty_ranks_seen.add(r)

            union_ids: set[str] = set()
            for i in range(4):
                union_ids |= rank_id_sets[i]
                for j in range(i + 1, 4):
                    self.assertEqual(rank_id_sets[i] & rank_id_sets[j], set())
            self.assertEqual(union_ids, all_ids)
            self.assertEqual(len(state_to_ranks), 8)
            for st_key, rset in state_to_ranks.items():
                self.assertEqual(len(rset), 1, f"Shared state split across ranks: {st_key} -> {rset}")
            self.assertEqual(len(triplet_ranks), 1, f"Triplet group split across ranks: {triplet_ranks}")
            self.assertGreaterEqual(len(empty_ranks_seen), 2, "Empty-state rows collapsed onto a single rank")

    def test_pretokenize_state_to_instructions_prob(self) -> None:
        from testforge.core.types import DecisionQuestion, OptionSpec
        from testforge.modeling.sequence import BLOCK_STATE
        from testforge.training.train_from_scratch import build_arg_parser, pretokenize_examples

        parser = build_arg_parser()
        self.assertEqual(parser.parse_args(["--backbone", "b", "--train-parquet", "t", "--val-parquet", "v", "--out-dir", "o"]).state_to_instructions_prob, 0.0)
        self.assertAlmostEqual(
            parser.parse_args(
                ["--backbone", "b", "--train-parquet", "t", "--val-parquet", "v", "--out-dir", "o", "--state-to-instructions-prob", "0.35"]
            ).state_to_instructions_prob,
            0.35,
        )

        class _AsciiTok:
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                _ = add_special_tokens
                return [10 + ord(ch) for ch in text]

        def _make_q(qid: str) -> DecisionQuestion:
            return DecisionQuestion(
                qid=qid,
                kind="choice",
                prompt="Classify this item",
                options=[
                    OptionSpec(id="a", label="alpha", description="alpha"),
                    OptionSpec(id="b", label="beta", description="beta"),
                ],
                target_probs=[1.0, 0.0],
            )

        tok = _AsciiTok()
        solo_state = '{"title": "Solo context item", "score": 9}'
        shared_state = '{"context": "Shared passage across two questions"}'
        triplet_state = '{"context": "Contrastive triplet context"}'
        examples = [
            {"state_text": solo_state, "question": _make_q("solo_0")},
            {"state_text": shared_state, "question": _make_q("shared_0")},
            {"state_text": shared_state, "question": _make_q("shared_1")},
            {"state_text": triplet_state, "question": _make_q("trip_0"), "triplet_id": "g1"},
        ]

        items_0, _ = pretokenize_examples(
            examples,
            tok,
            max_seq_len=2048,
            pad_token_id=0,
            sep_token_id=2,
            bos_token_id=1,
            render_format="lean_start",
            layout="state_first",
            pack_shared_state=True,
            state_to_instructions_prob=0.0,
        )
        by_src_0 = {it.source_index: it for it in items_0 if it.source_index is not None}
        solo_0 = by_src_0[0]
        state_len_0 = int((solo_0.seq.block_kind == BLOCK_STATE).sum())
        self.assertGreater(state_len_0, 5)
        self.assertEqual(len(items_0), 3)  # solo_0, packed(shared_0+shared_1), trip_0

        items_1, _ = pretokenize_examples(
            examples,
            tok,
            max_seq_len=2048,
            pad_token_id=0,
            sep_token_id=2,
            bos_token_id=1,
            render_format="lean_start",
            layout="state_first",
            pack_shared_state=True,
            state_to_instructions_prob=1.0,
        )
        # Solo row moved into instructions -> state becomes "{}" (bos + "{}" = 3 tokens), packed group & triplet stay unchanged
        self.assertEqual(len(items_1), 3)
        by_src_1 = {it.source_index: it for it in items_1 if it.source_index is not None}
        solo_1 = by_src_1[0]
        state_len_1 = int((solo_1.seq.block_kind == BLOCK_STATE).sum())
        self.assertEqual(state_len_1, 3)
        q0_start, q0_end = solo_1.seq.question_spans[0]
        self.assertGreater(q0_end - q0_start, solo_0.seq.question_spans[0][1] - solo_0.seq.question_spans[0][0])
        packed_shared = [it for it in items_1 if it.source_indices_list == [1, 2]]
        self.assertEqual(len(packed_shared), 1)
        trip_1 = by_src_1[3]
        self.assertEqual(int((trip_1.seq.block_kind == BLOCK_STATE).sum()), 1 + len(triplet_state))


if __name__ == "__main__":
    unittest.main()
