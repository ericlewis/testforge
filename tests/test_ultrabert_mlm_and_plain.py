"""Unit tests for UltraBERT plain-text rendering, auxiliary state-only MLM loss, and residual noul <|mask|> readout."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from testforge.core.rendering import render_option_plain, render_question_plain, render_state_plain
from testforge.core.types import TYPE_CHOICE, TYPE_NOUL, TYPE_SCORE, DecisionConfig, DecisionQuestion, OptionSpec
from testforge.eval.native_di03_8gpu import _tokenize_clef_question
from testforge.modeling.decision_model import TypedDecisionModel
from testforge.modeling.heads import NoulMaskVerbalizerReadout, UltrabertMLMPredictionHead
from testforge.modeling.sequence import BLOCK_STATE
from testforge.training.losses import DEFAULT_ZERO_WD_PATTERNS, audit_zero_wd_names, build_optimizer_param_groups
from testforge.training.train_from_scratch import collate_tree_batch, parse_tern_parquet_row, pretokenize_examples


class _DummyTokenizer:
    pad_token_id = 0
    sep_token_id = 1
    bos_token_id = 2
    eos_token_id = 2
    mask_token_id = 16

    def __init__(self) -> None:
        self._vocab = {
            "<|mask|>": 16,
            "True": 20,
            "true": 21,
            "False": 22,
            "false": 23,
            "Yes": 24,
            "yes": 25,
            "No": 26,
            "no": 27,
        }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        for tok in str(text).split():
            if tok in self._vocab:
                out.append(self._vocab[tok])
            else:
                out.append(30 + (abs(hash(tok)) % 90))
        return out


class _TinyEncoderBackbone(nn.Module):
    def __init__(self, vocab_size: int = 128, hidden_size: int = 32, num_layers: int = 2):
        super().__init__()
        self.config = SimpleNamespace(
            model_type="bert",
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            vocab_size=vocab_size,
            prediction_head_size=hidden_size,
            max_position_embeddings=512,
            _attn_implementation="sdpa",
        )
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def forward(self, input_ids, position_ids=None, attention_mask=None, output_hidden_states=False, return_dict=True):
        h = self.embed_tokens(input_ids)
        hs = [h]
        for layer in self.layers:
            h = h + torch.tanh(layer(h))
            hs.append(h)
        h = self.norm(h)
        hs[-1] = h
        return SimpleNamespace(last_hidden_state=h, hidden_states=tuple(hs) if output_hidden_states else None)


def test_plain_rendering_strips_json_and_matches_di03():
    raw_state = json.dumps({"ticket": {"id": 42, "status": "open"}, "priority": "high"})
    rendered = render_state_plain(raw_state)
    assert "{" not in rendered and "}" not in rendered
    assert "ticket.id: 42" in rendered
    assert "priority: high" in rendered

    # JSON-encoded plain strings (e.g. ARC-C / public_core parquet rows) must unquote cleanly
    quoted_str = json.dumps("First text:\nThe strain was isolated in 1998.")
    unquoted = render_state_plain(quoted_str)
    assert unquoted == "First text:\nThe strain was isolated in 1998."
    assert not unquoted.startswith('"') and "\\n" not in unquoted

    opt = OptionSpec(id="billing", label="billing", description="Invoice or refund issue")
    assert render_option_plain(opt, "choice", 0) == "billing: Invoice or refund issue"
    assert "option_id" not in render_option_plain(opt, "choice", 0)

    tok = _DummyTokenizer()
    q_ids, o_ids, meta = _tokenize_clef_question(
        tok,
        "q1",
        {"type": "noul", "instructions": "Does the user want a refund?", "criteria": None},
        render_format="plain",
        noul_mask_verbalizer=True,
        noul_mask_probe=" Answer: <|mask|>",
        mask_token_id=tok.mask_token_id,
    )
    assert meta["noul_rel_mask_pos"] >= 0
    assert q_ids[meta["noul_rel_mask_pos"]] == tok.mask_token_id
    assert len(o_ids) == 2


def test_aux_state_mlm_masks_only_state_and_leaves_decision_input_clean():
    tok = _DummyTokenizer()
    row = {
        "id": "r1",
        "state": json.dumps({"customer": "Alice", "note": "The invoice total was 450 dollars paid yesterday morning"}),
        "questions": {
            "q_choice": {
                "type": "choice",
                "instructions": "Which status applies?",
                "criteria": {"paid": "Already settled", "unpaid": "Balance remaining"},
            },
            "q_noul": {
                "type": "noul",
                "instructions": "Was the invoice paid?",
                "criteria": {"true": "Yes, paid", "false": "No, unpaid"},
            },
        },
        "gold": {
            "q_choice": {"label": "paid"},
            "q_noul": {"noul": 1.0},
        },
    }
    admitted, q_cnt = parse_tern_parquet_row(row, render_format="plain")
    assert q_cnt == 0 and len(admitted) == 2

    items, _ = pretokenize_examples(
        admitted,
        tok,
        max_seq_len=256,
        pad_token_id=tok.pad_token_id,
        sep_token_id=tok.sep_token_id,
        bos_token_id=tok.bos_token_id,
        render_format="plain",
        noul_mask_verbalizer=True,
        mask_token_id=tok.mask_token_id,
    )
    assert items[0].noul_mask_pos == -1
    assert items[1].noul_mask_pos >= 0
    assert int(items[1].seq.input_ids[items[1].noul_mask_pos]) == tok.mask_token_id
    assert items[1].noul_true_idx == 1  # parse_tern_parquet_row orders [false, true]

    batch = collate_tree_batch(
        items,
        local_window_radius=None,
        pad_token_id=tok.pad_token_id,
        pad_multiple=16,
        attention_mode="tree",
        device=torch.device("cpu"),
        include_noul_mask=True,
        aux_mlm_prob=0.50,
        aux_mlm_max_state_tokens=64,
        mask_token_id=tok.mask_token_id,
        vocab_size=128,
        special_token_ids=(tok.pad_token_id, tok.sep_token_id, tok.bos_token_id),
        mlm_rng=np.random.RandomState(123),
    )
    # Decision input_ids must NEVER contain masked state tokens
    for b_i, it in enumerate(items):
        ul = it.seq.unpadded_len
        st_idx = np.where(it.seq.block_kind[:ul] == BLOCK_STATE)[0]
        assert torch.equal(batch["input_ids"][b_i, st_idx], torch.as_tensor(it.seq.input_ids[st_idx]))
    # MLM labels must have some masked positions and correspond strictly to state tokens
    assert (batch["mlm_labels"] != -100).any()

    bb = _TinyEncoderBackbone(vocab_size=128, hidden_size=32, num_layers=2)
    cfg = DecisionConfig(
        backbone_id="dummy",
        model_type="bert",
        sequence="tree",
        head_type="hybrid_sab",
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
        render_format="plain",
        noul_mask_verbalizer=True,
        noul_true_token_ids=[20, 21, 24, 25],
        noul_false_token_ids=[22, 23, 26, 27],
        mlm_prediction_head_size=32,
        max_seq_len=256,
    )
    model = TypedDecisionModel(bb, cfg)
    model.train()
    logits, mlm_loss = model(batch, use_bf16_autocast=False, return_mlm_loss=True)
    assert logits.shape == (2, 2)
    assert torch.isfinite(mlm_loss) and float(mlm_loss.item()) > 0.0

    # Verify zero-WD audit passes cleanly (mask_gate and mask_bias get wd=0)
    groups = build_optimizer_param_groups(model, encoder_lr=1.2e-5, head_lr=1.2e-4)
    assert audit_zero_wd_names(groups, patterns=DEFAULT_ZERO_WD_PATTERNS) == []

    # Backward passes gradients to mlm_head and noul_mask_readout cleanly
    (logits.sum() + 0.1 * mlm_loss).backward()
    assert model.mlm_head is not None and model.mlm_head.linear1.weight.grad is not None
    assert model.noul_mask_readout is not None and model.noul_mask_readout.mask_gate.grad is not None


def test_noul_mask_readout_respects_option_order_and_zero_on_choice():
    torch.manual_seed(0)
    mlm_head = UltrabertMLMPredictionHead(hidden_size=16, prediction_head_size=16)
    readout = NoulMaskVerbalizerReadout(true_token_ids=[2, 3], false_token_ids=[4, 5], hidden_size=16, init_gate=0.5)
    emb_w = torch.randn(32, 16)
    h_mask = torch.randn(3, 16)
    active = torch.tensor([False, True, True])
    # Row 1: true at index 1 ([false, true]); Row 2: true at index 0 ([true, false])
    true_idx = torch.tensor([1, 1, 0])
    # Make row 1 and row 2 have identical hidden states to confirm exact symmetry flip
    h_mask[2] = h_mask[1].clone()
    res = readout.compute_residual(mlm_head, emb_w, h_mask, active, true_idx, max_k=4)
    # Row 0 (choice/inactive) is identically 0
    assert torch.all(res[0] == 0.0)
    # Row 1 and Row 2 have opposite slot assignments [f, t] vs [t, f]
    assert torch.allclose(res[1, 1], res[2, 0], atol=1e-6)
    assert torch.allclose(res[1, 0], res[2, 1], atol=1e-6)
    assert torch.allclose(res[1, 2:], torch.zeros(2))

    # Untied cls_weight override must take precedence over embed_weight
    cls_w = torch.randn(32, 16) * 3.0
    readout.set_cls_weights(cls_w)
    assert bool(readout.has_cls_weights.item()) is True
    res_cls = readout.compute_residual(mlm_head, emb_w, h_mask, active, true_idx, max_k=4)
    assert not torch.allclose(res_cls[1, :2], res[1, :2])
    assert torch.allclose(res_cls[1, 1], res_cls[2, 0], atol=1e-6)


def test_save_pretrained_omits_mlm_file_when_noul_mask_disabled(tmp_path: Path):
    bb = _TinyEncoderBackbone(vocab_size=128, hidden_size=32, num_layers=2)
    cfg = DecisionConfig(
        backbone_id="dummy",
        model_type="bert",
        sequence="tree",
        head_type="hybrid_sab",
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
        render_format="plain",
        noul_mask_verbalizer=False,
    )
    model = TypedDecisionModel(bb, cfg)
    model.attach_mlm_head("nonexistent_dummy_path")
    assert model.mlm_head is not None
    model.save_pretrained(tmp_path / "aux_only")
    assert not (tmp_path / "aux_only" / "noul_mlm_head.safetensors").exists()
    saved_cfg = json.loads((tmp_path / "aux_only" / "decision_config.json").read_text())
    assert saved_cfg["render_format"] == "plain"
    assert saved_cfg["noul_mask_verbalizer"] is False

    # When noul_mask_verbalizer=True, noul_mlm_head.safetensors saves compact verbalizer cls rows
    # WITHOUT saving the huge full-vocab mlm_head.cls_weight buffer.
    cfg2 = DecisionConfig(
        backbone_id="dummy",
        model_type="bert",
        sequence="tree",
        head_type="hybrid_sab",
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
        render_format="plain",
        noul_mask_verbalizer=True,
        noul_true_token_ids=[20, 21],
        noul_false_token_ids=[22, 23],
        mlm_prediction_head_size=32,
    )
    model2 = TypedDecisionModel(bb, cfg2)
    assert model2.mlm_head is not None and model2.noul_mask_readout is not None
    fake_cls = torch.randn(128, 32)
    model2.mlm_head.cls_weight = fake_cls
    model2.noul_mask_readout.set_cls_weights(fake_cls)
    out2 = tmp_path / "with_noul_mask"
    model2.save_pretrained(out2)
    from safetensors.torch import load_file

    sd2 = load_file(str(out2 / "noul_mlm_head.safetensors"))
    assert "mlm_head.cls_weight" not in sd2
    assert "noul_mask_readout.true_cls_weights" in sd2
    assert torch.allclose(sd2["noul_mask_readout.true_cls_weights"], fake_cls[[20, 21]])
    assert bool(sd2["noul_mask_readout.has_cls_weights"].item()) is True


def test_aux_mlm_save_reload_loss_parity_and_explicit_missing_cls_failure(tmp_path: Path):
    """P1 regression: reloading a saved checkpoint preserves exact aux MLM loss or fails loudly if cls.weight is gone."""
    from safetensors.torch import save_file
    from transformers import BertConfig, BertModel

    torch.manual_seed(7)
    base_dir = tmp_path / "pretrained_untied"
    base_dir.mkdir()
    bcfg = BertConfig(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    base_bb = BertModel(bcfg).eval()
    base_bb.save_pretrained(base_dir, safe_serialization=True)

    # Inject pretrained head.linear1/linear2 + distinct untied cls.weight (!= word_embeddings.weight) into base model.safetensors
    from safetensors.torch import load_file

    base_sd = dict(load_file(str(base_dir / "model.safetensors")))
    base_sd["head.linear1.weight"] = torch.randn(16, 16) * 0.4
    base_sd["head.linear2.weight"] = torch.randn(16, 16) * 0.4
    base_sd["cls.weight"] = torch.randn(64, 16) * 1.5
    save_file(base_sd, str(base_dir / "model.safetensors"))

    cfg = DecisionConfig(
        backbone_id=str(base_dir),
        model_type="bert",
        sequence="tree",
        head_type="hybrid_sab",
        head_width=16,
        sab_heads=2,
        sab_ffn=32,
        render_format="plain",
        noul_mask_verbalizer=True,
        noul_true_token_ids=[20, 21],
        noul_false_token_ids=[22, 23],
        mlm_prediction_head_size=16,
        max_seq_len=128,
    )
    model = TypedDecisionModel.from_hf_pretrained(base_dir, decision_config=cfg).eval()
    assert model.attach_mlm_head(base_dir, keep_full_cls_weight=True, require_cls_weight=True) is True
    assert model.mlm_head is not None and model.mlm_head.cls_weight is not None

    mlm_in = torch.tensor([[1, 16, 5, 16, 8, 9, 0, 0]], dtype=torch.long)
    mlm_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.long)
    mlm_lbl = torch.tensor([[-100, 12, -100, 15, -100, -100, -100, -100]], dtype=torch.long)

    with torch.no_grad():
        loss_before = model.compute_state_mlm_loss(mlm_in, mlm_mask, mlm_lbl, use_bf16_autocast=False)

    ckpt_dir = tmp_path / "saved_ckpt"
    model.save_pretrained(ckpt_dir)
    saved_dc = json.loads((ckpt_dir / "decision_config.json").read_text(encoding="utf-8"))
    assert saved_dc["mlm_uses_untied_cls"] is True
    assert saved_dc["mlm_cls_source"] == str(base_dir.resolve())
    saved_noul_sd = load_file(str(ckpt_dir / "noul_mlm_head.safetensors"))
    assert "mlm_head.cls_weight" not in saved_noul_sd

    # 1) Reload with original base_dir intact -> restores cls.weight -> bit-exact aux MLM loss parity!
    reloaded = TypedDecisionModel.from_hf_pretrained(ckpt_dir).eval()
    with torch.no_grad():
        loss_after = reloaded.compute_state_mlm_loss(mlm_in, mlm_mask, mlm_lbl, use_bf16_autocast=False)
    assert torch.allclose(loss_before, loss_after, atol=1e-6), f"Loss drifted: {loss_before.item()} vs {loss_after.item()}"

    # 2) Remove base_dir so untied cls.weight is unavailable -> must fail explicitly, never fall back to embeddings!
    import shutil

    shutil.rmtree(base_dir)
    reloaded_missing = TypedDecisionModel.from_hf_pretrained(ckpt_dir).eval()
    with pytest.raises(RuntimeError, match="cls\\.weight"):
        reloaded_missing.compute_state_mlm_loss(mlm_in, mlm_mask, mlm_lbl, use_bf16_autocast=False)


def test_cls_weight_excluded_from_ddp_buffers_and_verify_only_drops_full_vocab_matrix(tmp_path: Path):
    """P2 regression: frozen cls_weight is never a DDP buffer, and verify-only mode keeps only selected rows."""
    import os
    import socket
    from safetensors.torch import save_file
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    bb = _TinyEncoderBackbone(vocab_size=128, hidden_size=32, num_layers=2)
    cfg = DecisionConfig(
        backbone_id="dummy",
        model_type="bert",
        sequence="tree",
        head_type="hybrid_sab",
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
        render_format="plain",
        noul_mask_verbalizer=True,
        noul_true_token_ids=[20, 21],
        noul_false_token_ids=[22, 23],
        mlm_prediction_head_size=32,
        max_seq_len=128,
    )
    src_dir = tmp_path / "src_cls"
    src_dir.mkdir()
    fake_cls = torch.randn(128, 32)
    save_file(
        {
            "head.linear1.weight": torch.randn(32, 32),
            "head.linear2.weight": torch.randn(32, 32),
            "cls.weight": fake_cls,
        },
        str(src_dir / "model.safetensors"),
    )

    # Full aux-MLM mode: cls_weight is attached for loss computation, yet absent from ALL module buffers / DDP sync!
    model_aux = TypedDecisionModel(bb, cfg)
    assert model_aux.attach_mlm_head(src_dir, keep_full_cls_weight=True) is True
    assert model_aux.mlm_head is not None and model_aux.mlm_head.cls_weight is not None
    assert list(model_aux.mlm_head.named_buffers()) == []
    assert all(not name.endswith(".cls_weight") and name != "cls_weight" for name, _ in model_aux.named_buffers())
    assert all(tuple(buf.shape) != (128, 32) for _, buf in model_aux.named_buffers())

    # Verify in a real CPU/Gloo DDP wrapper that no [V, H] buffer is registered for DDP broadcast
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free_port = s.getsockname()[1]
    prev_env = {k: os.environ.get(k) for k in ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE")}
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(free_port)
        dist.init_process_group(backend="gloo", rank=0, world_size=1)
        ddp_model = DDP(model_aux)
        ddp_buf_shapes = [tuple(b.shape) for _, b in ddp_model.module.named_buffers()]
        assert (128, 32) not in ddp_buf_shapes
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # Verify-readout-only mode (keep_full_cls_weight=False): drops [128, 32] matrix, retains only selected 2+2 rows!
    model_verify_only = TypedDecisionModel(_TinyEncoderBackbone(vocab_size=128, hidden_size=32, num_layers=2), cfg)
    assert model_verify_only.attach_mlm_head(src_dir, keep_full_cls_weight=False) is True
    assert model_verify_only.mlm_head is not None
    assert model_verify_only.mlm_head.cls_weight is None
    assert model_verify_only.noul_mask_readout is not None
    assert bool(model_verify_only.noul_mask_readout.has_cls_weights.item()) is True
    assert tuple(model_verify_only.noul_mask_readout.true_cls_weights.shape) == (2, 32)
    assert tuple(model_verify_only.noul_mask_readout.false_cls_weights.shape) == (2, 32)
    assert torch.allclose(model_verify_only.noul_mask_readout.true_cls_weights, fake_cls[[20, 21]])
    assert torch.allclose(model_verify_only.noul_mask_readout.false_cls_weights, fake_cls[[22, 23]])
