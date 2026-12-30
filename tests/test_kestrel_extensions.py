"""Unit tests for P0 frozen-core isolated extensions (`kestrel_extensions`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from testforge.modeling.kestrel_extensions import (
    KestrelExtensionManager,
    LinearWordPointerHead,
    compute_core_fingerprint,
    decode_hysteresis_runs,
)


class _ToyCore(nn.Module):
    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.cfg = type("Cfg", (), {"hidden_size": hidden})()
        self.embed = nn.Embedding(64, hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.out = nn.Linear(hidden, 4)
        self.log_tau = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.embed(ids)
        h = self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))
        return h, self.out(h.mean(dim=1))


def test_core_zero_diff_and_fingerprint_stability() -> None:
    torch.manual_seed(0)
    core = _ToyCore(32)
    ids = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        _, base_logits = core(ids)
    fp_before = compute_core_fingerprint(core)

    mgr = KestrelExtensionManager(core, target_root=core)
    mgr.register_extension("extract", rank=4, alpha=8.0, head_type="word_pointer", head_rank=16)
    assert compute_core_fingerprint(core) == fp_before

    # Even after mutating adapter weights, core context must stay bit-exact 0.0.
    for p in mgr.extension_parameters("extract"):
        with torch.no_grad():
            p.add_(torch.randn_like(p) * 0.1)

    with torch.no_grad():
        with mgr.extension_context(None):
            _, after_core_logits = core(ids)
        with mgr.extension_context("extract"):
            _, ext_logits = core(ids)

    assert torch.max(torch.abs(base_logits - after_core_logits)).item() == 0.0
    assert torch.max(torch.abs(base_logits - ext_logits)).item() > 1e-4


def test_training_updates_only_extension_and_round_trip(tmp_path: Path) -> None:
    torch.manual_seed(1)
    core = _ToyCore(32)
    ids = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        _, base_logits = core(ids)

    mgr = KestrelExtensionManager(core, target_root=core)
    mgr.register_extension("span", rank=4, alpha=8.0, head_type="word_pointer", head_rank=16)
    fp0 = compute_core_fingerprint(core)

    opt = torch.optim.AdamW(mgr.extension_parameters("span"), lr=1e-2)
    target = torch.zeros(2, 12)
    target[:, 3:6] = 1.0
    for _ in range(3):
        opt.zero_grad()
        with mgr.extension_context("span"):
            h, _ = core(ids)
            lg = mgr.heads["span"](h)
        loss = F.binary_cross_entropy_with_logits(lg, target)
        loss.backward()
        opt.step()

    mgr.verify_core_intact()
    assert compute_core_fingerprint(core) == fp0
    with torch.no_grad(), mgr.extension_context(None):
        _, core_after_train = core(ids)
    assert torch.max(torch.abs(base_logits - core_after_train)).item() == 0.0

    # Round-trip save & load on fresh identical core
    bdir = mgr.save_bundle("span", tmp_path / "ext_span")
    with torch.no_grad(), mgr.extension_context("span"):
        h_ref, _ = core(ids)
        lg_ref = mgr.heads["span"](h_ref)

    fresh_core = _ToyCore(32)
    fresh_core.load_state_dict({k: v for k, v in core.state_dict().items() if ".lora_" not in k})
    fresh_mgr = KestrelExtensionManager(fresh_core, target_root=fresh_core)
    fresh_mgr.load_bundle(bdir)
    with torch.no_grad(), fresh_mgr.extension_context("span"):
        h_new, _ = fresh_core(ids)
        lg_new = fresh_mgr.heads["span"](h_new)
    assert torch.max(torch.abs(lg_ref - lg_new)).item() == 0.0

    # Corrupt fingerprint -> must raise ValueError
    meta_path = bdir / "extension.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["core_fingerprint"] = "0" * 64
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="core_fingerprint mismatch"):
        fresh_mgr.load_bundle(bdir)


def test_linear_word_pointer_l8192_and_hysteresis_runs() -> None:
    head = LinearWordPointerHead(hidden_size=32, rank=64)
    x = torch.randn(1, 8192, 32)
    with torch.no_grad():
        logits = head(x)
    assert logits.shape == (1, 8192)
    assert torch.isfinite(logits).all()

    probs = [0.1, 0.55, 0.45, 0.41, 0.35, 0.6, 0.7]
    runs = decode_hysteresis_runs(
        probs,
        start_threshold=0.5,
        continue_threshold=0.4,
        token_offsets=[(i * 2, i * 2 + 1) for i in range(len(probs))],
    )
    assert len(runs) == 2
    assert (runs[0]["start"], runs[0]["end"], runs[0]["char_start"], runs[0]["char_end"]) == (1, 4, 2, 7)
    assert (runs[1]["start"], runs[1]["end"], runs[1]["char_start"], runs[1]["char_end"]) == (5, 7, 10, 13)
