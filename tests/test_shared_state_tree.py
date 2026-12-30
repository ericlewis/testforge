"""Unit tests for P2 Shared-State Prefix-Tree runner (`shared_state_tree`)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from testforge.modeling.herb_foundation import HerbFoundationConfig
from testforge.modeling.herb_r_recurrent import HerbRRecurrentEncoder
from testforge.modeling.herb_v2_dual_encoder import DEFAULT_MARKER_IDS
from testforge.modeling.sequence import format_question_list_header
from testforge.modeling.shared_state_tree import SharedStateTreeRunner


class _ToyTok:
    bos_token_id = 0
    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = False):
        del add_special_tokens
        ids = [10 + (hash(w) % 40) for w in text.split()] if text else []
        return {"input_ids": ids}


def _make_tiny_model(seed: int = 0) -> HerbRRecurrentEncoder:
    torch.manual_seed(seed)
    cfg = HerbFoundationConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        attention_windows=[8, 8, None],
        rope_theta=[10000.0, 10000.0, 2560000.0],
    )
    m = HerbRRecurrentEncoder(
        cfg,
        proj_dim=16,
        d_r=16,
        n_heads=2,
        ffn_dim=32,
        recurrence_steps=2,
        use_state_cosine_residual=True,
        state_cosine_proj_dim=8,
        marker_ids={k: 60 + i for i, k in enumerate(DEFAULT_MARKER_IDS)},
    )
    m.eval()
    return m


def test_question_list_header_thresholds() -> None:
    assert format_question_list_header(["a", "b"], max_listed=0) == ""
    assert format_question_list_header(["only one"], max_listed=64) == ""
    hdr = format_question_list_header(["first question", "second question"], max_listed=64)
    assert "1. first question" in hdr and "2. second question" in hdr
    assert format_question_list_header([f"q{i}" for i in range(65)], max_listed=64) == ""


def test_cross_question_isolation_zero_diff_when_max_listed_zero() -> None:
    tok = _ToyTok()
    model = _make_tiny_model(3)
    runner = SharedStateTreeRunner(model, max_listed=0)
    state = "server latency spiked in us east region after deployment"
    q_a = {"type": "choice", "instructions": "pick severity", "criteria": {"low": "minor", "high": "page"}}
    q_b1 = {"type": "noul", "instructions": "rollback required now"}
    q_b2 = {"type": "choice", "instructions": "unrelated team owner", "criteria": {"infra": "", "ml": "", "app": ""}}

    with torch.no_grad():
        lg_1 = runner.forward_logits(runner.pack_request(tok, state, {"qa": q_a, "qb": q_b1}))[0]
        lg_2 = runner.forward_logits(runner.pack_request(tok, state, {"qa": q_a, "qb": q_b2}))[0]
        lg_solo = runner.forward_logits(runner.pack_request(tok, state, {"qa": q_a}))[0]

    assert torch.max(torch.abs(lg_1 - lg_2)).item() == 0.0
    # Different sequence lengths change CPU FP32 GEMM tiling order by a few ULPs.
    assert torch.max(torch.abs(lg_1 - lg_solo)).item() <= 1e-5


def test_option_permutation_invariance_and_mixed_predict() -> None:
    tok = _ToyTok()
    model = _make_tiny_model(5)
    runner = SharedStateTreeRunner(model, max_listed=64)
    state = "customer reported duplicate invoice charge on enterprise plan"
    opts_a = {"billing": "payment issue", "security": "access issue", "bug": "product defect"}
    opts_b = {"bug": "product defect", "billing": "payment issue", "security": "access issue"}

    with torch.no_grad():
        la = runner.forward_logits(
            runner.pack_request(tok, state, {"q1": {"type": "choice", "instructions": "route ticket", "criteria": opts_a}})
        )[0]
        lb = runner.forward_logits(
            runner.pack_request(tok, state, {"q1": {"type": "choice", "instructions": "route ticket", "criteria": opts_b}})
        )[0]
    perm = [list(opts_b.keys()).index(k) for k in opts_a.keys()]
    assert torch.max(torch.abs(la - lb[perm])).item() <= 1e-5

    questions = {
        "q1": {"type": "choice", "instructions": "route", "criteria": opts_a},
        "q2": {"type": "noul", "instructions": "needs refund"},
        "q3": {"type": "choice", "instructions": "priority", "criteria": {"p0": "", "p1": "", "p2": ""}},
        "q4": {"type": "noul", "instructions": "notify legal"},
    }
    packed = runner.pack_request(tok, state, questions)
    assert packed["header_used"] is True
    ans, n_toks = runner.predict(tok, state, questions, use_bf16_autocast=False)
    assert n_toks > 0
    assert set(ans.keys()) == {"q1", "q2", "q3", "q4"}
    assert ans["q1"]["type"] == "choice" and abs(sum(ans["q1"]["probabilities"].values()) - 1.0) < 1e-6
    assert ans["q2"]["type"] == "noul" and 0.0 <= ans["q2"]["noul"] <= 1.0
