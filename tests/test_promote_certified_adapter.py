"""Unit and contract tests for `scripts/promote_certified_adapter.py`."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from promote_certified_adapter import (
    inspect_companion_safetensors,
    inspect_safetensors_adapter,
    main as cli_main,
    run_promotion_pipeline,
    validate_drift_and_qa_reports,
    validate_firewall_receipt,
    validate_systemone_response_contract,
)


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    """Writes a minimal valid binary safetensors file with zero-byte tensor payloads."""
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        # Store empty payloads with consistent offsets so header parsing succeeds cleanly
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset]}
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)


def _make_candle_lora_tensors(
    layers: int = 24,
    rank: int = 32,
    dtype: str = "BF16",
    include_span_head: bool = False,
) -> dict[str, tuple[str, list[int]]]:
    projs = (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    )
    out: dict[str, tuple[str, list[int]]] = {}
    for l in range(layers):
        for p in projs:
            out[f"backbone.layers.{l}.{p}.lora_A"] = (dtype, [rank, 768])
            out[f"backbone.layers.{l}.{p}.lora_B"] = (dtype, [768, rank])
    if include_span_head:
        out["span_head.start_proj.weight"] = ("F32", [256, 768])
        out["span_head.cal_span_T"] = ("F32", [])
    return out


class TestPromoteCertifiedAdapter(unittest.TestCase):
    def test_inspect_safetensors_accepts_valid_candle_lora_and_span(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gt_path = root / "guardrail_tool_lora.safetensors"
            _write_fake_safetensors(gt_path, _make_candle_lora_tensors(layers=24, rank=32))
            res = inspect_safetensors_adapter(gt_path, adapter_kind="guardrail_tool")
            self.assertTrue(res["passed"], res["errors"])
            self.assertEqual(res["lora_tensor_count"], 336)
            self.assertEqual(res["span_head_tensor_count"], 0)
            self.assertEqual(res["ranks"], [32])

            sp_path = root / "span_evidence.safetensors"
            _write_fake_safetensors(
                sp_path, _make_candle_lora_tensors(layers=24, rank=32, include_span_head=True)
            )
            res_sp = inspect_safetensors_adapter(sp_path, adapter_kind="span")
            self.assertTrue(res_sp["passed"], res_sp["errors"])
            self.assertEqual(res_sp["span_head_tensor_count"], 2)

    def test_inspect_safetensors_rejects_bad_keys_dtype_and_span_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Non-span adapter carrying span_head.* must fail closed
            bad_span = root / "router_with_span.safetensors"
            _write_fake_safetensors(
                bad_span, _make_candle_lora_tensors(layers=24, rank=32, include_span_head=True)
            )
            r1 = inspect_safetensors_adapter(bad_span, adapter_kind="router")
            self.assertFalse(r1["passed"])
            self.assertTrue(any("span_head" in e for e in r1["errors"]))

            # FP32 LoRA weight & unknown key must fail closed
            tensors = _make_candle_lora_tensors(layers=24, rank=28, dtype="F32")
            tensors["unexpected.bad_key"] = ("BF16", [4, 4])
            bad_dtype = root / "bad_dtype.safetensors"
            _write_fake_safetensors(bad_dtype, tensors)
            r2 = inspect_safetensors_adapter(bad_dtype, adapter_kind="audio")
            self.assertFalse(r2["passed"])
            self.assertTrue(any("Disallowed LoRA dtype" in e for e in r2["errors"]))
            self.assertTrue(any("unknown keys" in e for e in r2["errors"]))

    def test_companion_box_head_and_audio_projector_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bh_ok = root / "box_head.safetensors"
            _write_fake_safetensors(
                bh_ok,
                {
                    "box_head.mask_to_y_edges.weight": ("F32", [2, 2, 5]),
                    "box_head.mask_to_x_edges.weight": ("F32", [2, 2, 5]),
                },
            )
            self.assertTrue(inspect_companion_safetensors(bh_ok, companion_kind="box_head")["passed"])

            bh_bad = root / "box_head_bad.safetensors"
            _write_fake_safetensors(bh_bad, {"box_head.coarse_conv.weight": ("F32", [8, 8, 3, 3])})
            self.assertFalse(inspect_companion_safetensors(bh_bad, companion_kind="box_head")["passed"])

            ap_ok = root / "audio_projector.safetensors"
            _write_fake_safetensors(ap_ok, {"audio_projector.fc1.weight": ("BF16", [768, 512])})
            self.assertTrue(inspect_companion_safetensors(ap_ok, companion_kind="audio_projector")["passed"])

    def test_firewall_receipt_fails_closed_on_missing_or_empty_index(self) -> None:
        self.assertFalse(validate_firewall_receipt(None, source_label="missing")["passed"])
        self.assertFalse(
            validate_firewall_receipt(
                {"verdict": "GO", "total_violations": 0, "firewall_text_hash_count": 0},
                source_label="empty_index",
            )["passed"]
        )
        self.assertFalse(
            validate_firewall_receipt(
                {"verdict": "GO", "total_violations": 1, "firewall_text_hash_count": 37651},
                source_label="nonzero_viol",
            )["passed"]
        )
        ok = validate_firewall_receipt(
            {"verdict": "GO", "total_violations": 0, "firewall_text_hash_count": 37651},
            source_label="valid",
        )
        self.assertTrue(ok["passed"], ok["errors"])

    def test_drift_and_qa_report_fails_closed_on_nonzero_drift_or_missing_vision_drift(self) -> None:
        # Missing drift metrics -> fail closed
        r_missing = validate_drift_and_qa_reports({"steps": 100}, adapter_kind="router")
        self.assertFalse(r_missing["passed"])

        # Non-zero drift -> fail closed
        r_drift = validate_drift_and_qa_reports({"max_abs_base_diff": 1e-4}, adapter_kind="router")
        self.assertFalse(r_drift["passed"])

        # Multimodal adapter missing vision drift -> fail closed
        r_mm_no_vis = validate_drift_and_qa_reports(
            {"text_max_abs_logit_diff": 0.0}, adapter_kind="audio"
        )
        self.assertFalse(r_mm_no_vis["passed"])

        # Clean multimodal pass with metric thresholds
        r_mm_ok = validate_drift_and_qa_reports(
            {
                "text_max_abs_logit_diff": 0.0,
                "vision_only_max_abs_logit_diff": 0.0,
                "zero_wd_audit_violations": [],
                "post_reload_audio_lora_tensors": 336,
                "sealed_eval": {"after_audio_lora": {"overall": {"acc": 0.9667}}},
            },
            adapter_kind="audio",
            min_metrics=[("sealed_eval.after_audio_lora.overall.acc", 0.90)],
        )
        self.assertTrue(r_mm_ok["passed"], r_mm_ok["errors"])

    def test_systemone_response_contract_blocks_output_tokens_leak(self) -> None:
        clean = {
            "usage": {"input_tokens": 42},
            "answers": {"q0": {"type": "noul", "noul": 0.92}},
        }
        self.assertEqual(validate_systemone_response_contract(clean), [])

        leaked = {
            "usage": {"input_tokens": 42, "output_tokens": 1},
            "answers": {"q0": {"type": "noul", "noul": 0.92}},
        }
        errs = validate_systemone_response_contract(leaked)
        self.assertTrue(any("output_tokens" in e for e in errs))

    def test_end_to_end_dry_run_go_and_nogo_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sf = root / "guardrail_tool_lora.safetensors"
            _write_fake_safetensors(sf, _make_candle_lora_tensors(layers=24, rank=32))
            rep = root / "report.json"
            rep.write_text(
                json.dumps(
                    {
                        "max_abs_base_diff": 0.0,
                        "loaded_tensors": 336,
                        "firewall_receipt": {
                            "verdict": "GO",
                            "total_violations": 0,
                            "firewall_text_hash_count": 37651,
                        },
                    }
                ),
                encoding="utf-8",
            )
            out_rc = root / "promotion_receipt.json"
            rc_code = cli_main(
                [
                    "--adapter-path",
                    str(sf),
                    "--adapter-name",
                    "guardrail_tool",
                    "--adapter-kind",
                    "guardrail_tool",
                    "--report",
                    str(rep),
                    "--receipt-out",
                    str(out_rc),
                ]
            )
            self.assertEqual(rc_code, 0)
            saved = json.loads(out_rc.read_text(encoding="utf-8"))
            self.assertEqual(saved["verdict"], "GO")
            self.assertEqual(saved["upload_plan"]["mode"], "dry_run")
            self.assertFalse(saved["upload_plan"]["executed"])
            self.assertEqual(saved["upload_plan"]["repo_id"], "ericlewis/herb-150m")

            # Fail closed when drift > 0 even if --execute is requested (must NOT upload!)
            rep_bad = root / "report_bad.json"
            rep_bad.write_text(
                json.dumps(
                    {
                        "max_abs_base_diff": 0.002,
                        "firewall_receipt": {
                            "verdict": "GO",
                            "total_violations": 0,
                            "firewall_text_hash_count": 37651,
                        },
                    }
                ),
                encoding="utf-8",
            )
            bad_res = run_promotion_pipeline(
                adapter_path=sf,
                adapter_name="guardrail_tool",
                adapter_kind="guardrail_tool",
                report_path=rep_bad,
                execute=True,
            )
            self.assertEqual(bad_res["verdict"], "NO-GO")
            self.assertFalse(bad_res["upload_plan"]["executed"])


if __name__ == "__main__":
    unittest.main()
