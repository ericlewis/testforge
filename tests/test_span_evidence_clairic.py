"""Unit tests for Track 3A Clairic verbatim `span_evidence` pack & Spark trainer."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from testforge.data.clairic_teacher import (
    convert_clairic_evidence_record,
    locate_verbatim_span,
)
from testforge.eval.eval_firewall import text_fingerprint
from testforge.training.losses import audit_zero_wd_names

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _write_fake_firewall(path: Path, forbidden_texts: list[str], forbidden_ids: list[str]) -> None:
    payload = {
        "schema_version": "eval_firewall_v1",
        "text_hashes": sorted({text_fingerprint(t) for t in forbidden_texts if text_fingerprint(t)}),
        "case_ids": sorted(set(forbidden_ids)),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_fake_sealed_manifest(path: Path, sealed_docs: list[dict[str, Any]]) -> None:
    lines = [json.dumps(row) for row in sealed_docs]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# (a) clairic_teacher anti-paraphrase & non-BMP UTF-16 offset parity
# ---------------------------------------------------------------------------


def test_clairic_teacher_non_bmp_utf16_and_anti_paraphrase() -> None:
    doc = "🧬 Telemetry 🚀: Cryo valve C-7 stabilized at 4.18 K after purge."
    quote = "stabilized at 4.18 K"
    match = locate_verbatim_span(doc, quote, label="evidence")
    assert match is not None
    assert doc[match.start : match.end] == quote

    # Two non-BMP surrogate pairs (`🧬` + `🚀`) appear before `quote` -> +2 UTF-16 units.
    expected_u16_start = len(doc[: match.start].encode("utf-16-le")) // 2
    expected_u16_end = len(doc[: match.end].encode("utf-16-le")) // 2
    assert match.utf16_start == expected_u16_start
    assert match.utf16_end == expected_u16_end
    assert match.utf16_start == match.start + 2

    # Paraphrased / hallucinated quote with supported=True MUST be rejected.
    paraphrase = {"supported": True, "quotes": [{"label": "evidence", "text": "cooled down to ~4 Kelvin"}]}
    assert (
        convert_clairic_evidence_record(
            doc_id="doc-nonbmp",
            context=doc,
            question="At what temperature did C-7 stabilize?",
            clairic_output=paraphrase,
        )
        is None
    )

    # Absent negative (supported=False) clears quotes cleanly.
    absent = convert_clairic_evidence_record(
        doc_id="doc-nonbmp-neg",
        context=doc,
        question="What voltage supplied the cryo heater?",
        clairic_output={"supported": False, "quotes": [{"label": "evidence", "text": "ignored"}]},
    )
    assert absent is not None
    assert absent["present"] is False
    assert absent["spans"] == []


# ---------------------------------------------------------------------------
# (b) build_span_evidence_clairic_pack fail-closed firewall, licenses & balance
# ---------------------------------------------------------------------------


def test_pack_builder_fail_closed_missing_or_empty_firewall(tmp_path: Path) -> None:
    import build_span_evidence_clairic_pack as builder

    fw = tmp_path / "fw.json"
    sealed = tmp_path / "sealed.jsonl"
    _write_fake_sealed_manifest(
        sealed,
        [
            {
                "case_id": "sealed_ev_1",
                "mode": "evidence",
                "target": "document",
                "instructions": "Identify SLA window.",
                "state": {"document": "Protected sealed evaluation passage about SLA maintenance hours."},
            }
        ],
    )

    with pytest.raises(FileNotFoundError):
        builder.build_span_evidence_clairic_pack(
            out_dir=tmp_path / "out",
            firewall_path=fw,
            sealed_manifest_path=sealed,
            synthetic_only=True,
            allow_small=True,
        )

    fw.write_text(json.dumps({"text_hashes": [], "case_ids": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="0 text hashes"):
        builder.build_span_evidence_clairic_pack(
            out_dir=tmp_path / "out",
            firewall_path=fw,
            sealed_manifest_path=sealed,
            synthetic_only=True,
            allow_small=True,
        )


def test_pack_builder_license_and_split_gating() -> None:
    import build_span_evidence_clairic_pack as builder

    base_ctx = "Section 5: Payments settle within 15 business days of invoice receipt."
    for bad_license in ("CC-BY-NC-4.0", "CC-BY-SA-4.0", "GPL-3.0", "Karpo-31B-KD", "unknown"):
        cand = builder.RawEvidenceCandidate(
            doc_id="d_bad_lic",
            context=base_ctx,
            question="When do payments settle?",
            candidate_quotes=("within 15 business days",),
            expected_present=True,
            source="test_src",
            source_repo="org/repo",
            license_name=bad_license,
            split="train",
        )
        assert builder._ground_candidate(cand, max_span_tokens=48, row_index=0) is None

    for bad_split in ("test", "val", "dev", "sealed"):
        cand = builder.RawEvidenceCandidate(
            doc_id="d_bad_split",
            context=base_ctx,
            question="When do payments settle?",
            candidate_quotes=("within 15 business days",),
            expected_present=True,
            source="test_src",
            source_repo="org/repo",
            license_name="Apache-2.0",
            split=bad_split,
        )
        assert builder._ground_candidate(cand, max_span_tokens=48, row_index=0) is None

    good = builder.RawEvidenceCandidate(
        doc_id="d_good",
        context=base_ctx,
        question="When do payments settle?",
        candidate_quotes=("within 15 business days",),
        expected_present=True,
        source="test_src",
        source_repo="org/repo",
        license_name="MIT",
        split="train",
    )
    row = builder._ground_candidate(good, max_span_tokens=48, row_index=0)
    assert row is not None
    assert row["present"] is True
    assert row["license_tier"] == "commercial_clean"
    assert row["spans"][0]["text"] == "within 15 business days"


def test_pack_builder_end_to_end_drops_collisions_and_enforces_neg_balance(tmp_path: Path) -> None:
    import build_span_evidence_clairic_pack as builder

    fw_text = "Confidential firewall leak text that must never enter any training pack split."
    sealed_text = "Sealed benchmark passage describing emergency coolant bypass procedure alpha seven."
    sealed_6gram_text = "This training passage copies emergency coolant bypass procedure alpha seven verbatim."

    fw_path = tmp_path / "eval_firewall_v1.json"
    _write_fake_firewall(fw_path, [fw_text], ["fw_case_999"])

    sealed_path = tmp_path / "manifest_sealed_v1.jsonl"
    _write_fake_sealed_manifest(
        sealed_path,
        [
            {
                "case_id": "sealed_ev_001",
                "mode": "evidence",
                "target": "document",
                "instructions": "Find emergency procedure.",
                "state": {"document": sealed_text},
                "gold_spans": [{"start": 0, "end": 6, "text": "Sealed"}],
            }
        ],
    )

    local_jsonl = tmp_path / "clairic_local.jsonl"
    local_rows = [
        # Eval firewall text hit -> must be dropped
        {
            "doc_id": "leak_fw",
            "context": fw_text,
            "question": "What must never enter?",
            "quotes": ["must never enter any training pack"],
            "supported": True,
            "license": "Apache-2.0",
        },
        # Sealed 6-gram hit -> must be dropped
        {
            "doc_id": "leak_6g",
            "context": sealed_6gram_text,
            "question": "Which procedure is copied?",
            "quotes": ["emergency coolant bypass procedure alpha seven"],
            "supported": True,
            "license": "MIT",
        },
        # Paraphrased quote -> must be dropped by anti-paraphrase gate
        {
            "doc_id": "paraphrase_bad",
            "context": "Billing invoices settle within 30 calendar days.",
            "question": "When do invoices settle?",
            "quotes": ["one month net settlement"],
            "supported": True,
            "license": "Apache-2.0",
        },
        # Non-commercial license -> must be dropped
        {
            "doc_id": "bad_lic",
            "context": "Non-commercial corpus document with verbatim quote target inside.",
            "question": "What target is inside?",
            "quotes": ["verbatim quote target"],
            "supported": True,
            "license": "CC-BY-NC-4.0",
        },
    ]
    local_jsonl.write_text("\n".join(json.dumps(r) for r in local_rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "span_evidence_pack"
    receipt = builder.build_span_evidence_clairic_pack(
        out_dir=out_dir,
        firewall_path=fw_path,
        sealed_manifest_path=sealed_path,
        local_clairic_jsonl=local_jsonl,
        target_rows=60,
        neg_frac=0.35,
        cal_frac=0.15,
        seed=20261201,
        synthetic_only=True,
        allow_small=True,
    )

    assert receipt["verdict"] == "GO"
    assert receipt["total_violations"] == 0
    assert receipt["sealed_collisions"] == 0
    assert receipt["firewall_text_hash_count"] >= 1
    assert receipt["eval_collisions_dropped"] >= 1
    assert receipt["sealed_collisions_dropped"] >= 1
    assert 0.30 <= receipt["neg_frac"] <= 0.40

    train_rows = pq.read_table(out_dir / "train.parquet").to_pylist()
    cal_rows = pq.read_table(out_dir / "cal.parquet").to_pylist()
    assert len(train_rows) > 0 and len(cal_rows) > 0
    assert {r["doc_id"] for r in train_rows}.isdisjoint({r["doc_id"] for r in cal_rows})
    assert {text_fingerprint(r["target_text"]) for r in train_rows}.isdisjoint(
        {text_fingerprint(r["target_text"]) for r in cal_rows}
    )
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["eval_firewall_verdict"] == "GO"


# ---------------------------------------------------------------------------
# (c) train_span_evidence_spark.py conditioned batching, zero-WD & dry-run
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed in local environment")
def test_trainer_conditioned_batch_and_zero_wd_audit() -> None:
    import train_span_evidence_spark as trainer
    from testforge.modeling.span_head import SpanBilinearHead, wrap_linears_with_task_lora
    from train_task_lora_adapter import TARGET_LINEAR_SUFFIXES, freeze_base_and_enable_task_lora

    tok = trainer._TinyCharTokenizer()
    batch = [
        {"context": "Find INV", "target_text": "Paid INV-9.", "spans": [{"start": 5, "end": 10}]},
        {"context": "Longer ctx", "target_text": "No match", "spans": []},
    ]
    input_ids, attn_mask, tgt_valid, padded_offs = trainer.encode_evidence_conditioned_batch(
        tok, batch, max_seq_len=64, device="cpu"
    )
    assert input_ids.shape == attn_mask.shape == tgt_valid.shape

    # BOS + context + SEP must have (0, 0) offsets and tgt_valid == False;
    # target_text tokens must align cleanly back to target_text[s:e].
    tgt0 = batch[0]["target_text"]
    ctx0_prefix_len = 1 + len("Find INV") + 1  # BOS + context + SEP
    assert not bool(tgt_valid[0, :ctx0_prefix_len].any().item())
    assert all(off == (0, 0) for off in padded_offs[0][:ctx0_prefix_len])

    valid_chars = "".join(
        tgt0[s:e]
        for valid, (s, e) in zip(tgt_valid[0].tolist(), padded_offs[0])
        if valid and e > s
    )
    assert valid_chars == tgt0

    spans_tok = trainer.char_spans_to_token_targets(padded_offs[0], batch[0]["spans"], max_span_tokens=16)
    assert len(spans_tok) == 1
    ti, tj, c_idx = spans_tok[0]
    assert c_idx == 0
    assert tgt0[padded_offs[0][ti][0] : padded_offs[0][tj][1]] == "INV-9"

    model = trainer._TinyWrappedModel(hidden_size=32)
    head = SpanBilinearHead(hidden_size=32, proj_dim=16, max_span_tokens=16)
    wrap_linears_with_task_lora(model.backbone, target_suffixes=TARGET_LINEAR_SUFFIXES, adapter_names=("evidence",), rank=4, alpha=8.0)
    freeze_base_and_enable_task_lora(model, "evidence", head=head)
    groups = trainer.build_span_evidence_param_groups(model, head, lr_lora=2.5e-4, lr_head=1e-3, weight_decay=0.01)
    assert audit_zero_wd_names(groups) == []


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed in local environment")
def test_trainer_fail_closed_pack_loader_and_dry_run_export(tmp_path: Path) -> None:
    import train_span_evidence_spark as trainer
    from safetensors.torch import load_file
    from testforge.modeling.span_head import SpanBilinearHead, wrap_linears_with_task_lora

    bad_pack = tmp_path / "bad_pack"
    bad_pack.mkdir()
    with pytest.raises(FileNotFoundError):
        trainer.load_span_evidence_pack(bad_pack, require_firewall_go=True)

    (bad_pack / "eval_firewall_receipt.json").write_text(
        json.dumps({"verdict": "NO-GO", "total_violations": 2}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="failed fail-closed firewall check"):
        trainer.load_span_evidence_pack(bad_pack, require_firewall_go=True)

    dry_out = tmp_path / "dry_run_out"
    rc = trainer.main(["--out-dir", str(dry_out), "--dry-run", "--max-steps", "3"])
    assert rc == 0

    adapter_file = dry_out / "adapters" / "span_evidence.safetensors"
    assert adapter_file.is_file()
    sd = load_file(str(adapter_file))
    assert any("lora_A" in k or "lora_B" in k for k in sd)
    assert any(k.startswith("span_head.") for k in sd)
    assert all(v.dtype == torch.bfloat16 for v in sd.values())

    # Blind sealed prediction emission never reads `gold_spans`
    sealed_path = tmp_path / "sealed.jsonl"
    _write_fake_sealed_manifest(
        sealed_path,
        [
            {
                "case_id": "ev_sealed_1",
                "mode": "evidence",
                "target": "document",
                "instructions": "Find invoice number.",
                "state": {"document": "Invoice INV-418 settled."},
            },
            {
                "case_id": "pii_sealed_ignored",
                "mode": "pii",
                "target": "text",
                "state": {"text": "Alice"},
            },
        ],
    )
    model = trainer._TinyWrappedModel(hidden_size=32).eval()
    wrap_linears_with_task_lora(model.backbone, target_suffixes=("q_proj",), adapter_names=("evidence",), rank=4, alpha=8.0)
    orig_bb = model.backbone

    class _ModelOutBackbone(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
            from types import SimpleNamespace

            out = self.inner(input_ids=input_ids, attention_mask=attention_mask)
            return SimpleNamespace(last_hidden_state=out["last_hidden_state"])

    model.backbone = _ModelOutBackbone(orig_bb)
    head = SpanBilinearHead(hidden_size=32, proj_dim=16, max_span_tokens=16).eval()
    preds_out = tmp_path / "preds.jsonl"
    count = trainer.emit_blind_sealed_predictions(
        model,
        head,
        trainer._TinyCharTokenizer(),
        sealed_manifest=sealed_path,
        out_path=preds_out,
        max_seq_len=64,
        device=torch.device("cpu"),
    )
    assert count == 1
    pred_rows = [json.loads(l) for l in preds_out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(pred_rows) == 1
    assert pred_rows[0]["case_id"] == "ev_sealed_1"
    assert pred_rows[0]["mode"] == "evidence"

    # Also verify load_span_evidence_pack succeeds on a valid GO pack
    go_pack = tmp_path / "go_pack"
    go_pack.mkdir()
    (go_pack / "eval_firewall_receipt.json").write_text(
        json.dumps({"verdict": "GO", "total_violations": 0}), encoding="utf-8"
    )
    (go_pack / "train.jsonl").write_text(
        json.dumps({"id": "1", "context": "Find SLA", "target_text": "SLA is 99.9%.", "spans": [{"start": 7, "end": 12}]}) + "\n",
        encoding="utf-8",
    )
    tr_rows, cal_rows, rec = trainer.load_span_evidence_pack(go_pack, require_firewall_go=True)
    assert rec["verdict"] == "GO"
    assert len(tr_rows) == 1 and cal_rows == []


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed in local environment")
def test_boundary_hard_neg_loss_and_init_adapter_warmstart(tmp_path: Path) -> None:
    import build_span_evidence_clairic_pack as builder
    import train_span_evidence_spark as trainer
    from testforge.modeling.span_head import SpanBilinearHead, wrap_linears_with_task_lora
    from train_task_lora_adapter import TARGET_LINEAR_SUFFIXES

    # (a) Synthetic inner-clause quote-wrapper templates strictly omit speaker attribution, quotes, and trailing period
    cands = builder._build_synthetic_candidates(target_count=40, seed=42)
    quoted = [c for c in cands if c.doc_id.startswith("synth_quoted_") and c.expected_present]
    assert quoted
    for c in quoted:
        for q in c.candidate_quotes:
            assert not q.endswith(".") and not q.startswith('"') and not q.endswith('"')

    # (b) Near-gold boundary hard-negative term (0.5 <= IoU < 1.0) penalizes off-by-1 boundary wrappers
    pair_logits = torch.full((1, 8, 8), -8.0)
    pair_logits[0, 2, 4] = 4.0   # exact gold [2, 4]
    pair_logits[0, 2, 5] = 4.0   # over-extended wrapper [2, 5], IoU = 3/4 = 0.75 >= 0.50
    gold_pairs = torch.zeros((1, 8, 8))
    gold_pairs[0, 2, 4] = 1.0
    valid_mask = torch.triu(torch.ones((1, 8, 8), dtype=torch.bool), diagonal=0)
    out = {
        "valid_mask": valid_mask,
        "pair_logits": pair_logits,
        "start_logits": torch.zeros((1, 8)),
        "end_logits": torch.zeros((1, 8)),
        "present_logit": torch.tensor([3.0]),
    }
    loss_no_bnd = trainer.compute_evidence_span_loss(out, gold_pairs, boundary_neg_weight=0.0)
    loss_with_bnd = trainer.compute_evidence_span_loss(out, gold_pairs, boundary_neg_weight=2.0)
    assert float(loss_with_bnd["pair"].item()) > float(loss_no_bnd["pair"].item()) + 0.5

    # (b2) Boundary wrapper normalization strips outer quotes & sentence-final periods while keeping abbreviations
    sample_a = 'Note: "Invoice INV-827 passed audit on Oct 19."'
    s_a, e_a = trainer.trim_span_boundary_wrappers(sample_a, 6, len(sample_a))
    assert sample_a[s_a:e_a] == "Invoice INV-827 passed audit on Oct 19"
    sample_b = "Acme Corp. Inc."
    s_b, e_b = trainer.trim_span_boundary_wrappers(sample_b, 0, len(sample_b))
    assert sample_b[s_b:e_b] == "Acme Corp. Inc."

    # (c) Dry-run export + --init-adapter warm-start roundtrip
    dry_out = tmp_path / "warm_src"
    assert trainer.main(["--out-dir", str(dry_out), "--dry-run", "--max-steps", "2"]) == 0
    adapter_file = dry_out / "adapters" / "span_evidence.safetensors"
    assert adapter_file.is_file()
    model = trainer._TinyWrappedModel(hidden_size=32)
    wrap_linears_with_task_lora(model.backbone, target_suffixes=TARGET_LINEAR_SUFFIXES, adapter_names=("evidence",), rank=4, alpha=8.0)
    head = SpanBilinearHead(hidden_size=32, proj_dim=16, max_span_tokens=16)
    from safetensors.torch import load_file

    init_sd = load_file(str(adapter_file))
    matched = sum(
        1
        for n, _ in model.named_parameters()
        if (n[: -len(".evidence")] if n.endswith(".evidence") else n) in init_sd
    )
    assert matched > 0
    assert any(k.startswith("span_head.") for k in init_sd) and isinstance(head, SpanBilinearHead)
