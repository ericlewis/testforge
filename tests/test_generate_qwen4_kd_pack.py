"""Offline unit & contract tests for `scripts/generate_qwen4_kd_pack.py`."""

from __future__ import annotations

import gzip
import hashlib
import http.server
import json
import random
import sys
import threading
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import generate_qwen4_kd_pack as qkd  # noqa: E402
from testforge.eval.eval_firewall import EvalFirewallIndex, bytes_sha256  # noqa: E402
from testforge.training.train_from_scratch import parse_tern_parquet_row  # noqa: E402

try:
    from train_eg2_text_kd import parsed_example_to_eg2_item  # noqa: E402
except ImportError:  # torch optional in lightweight CPU test envs
    parsed_example_to_eg2_item = None


class _MockTeacherState:
    def __init__(self, handler_fn):
        self.handler_fn = handler_fn
        self.requests: list[dict[str, Any]] = []
        self.lock = threading.Lock()


def _start_mock_server(handler_fn):
    state = _MockTeacherState(handler_fn)

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            with state.lock:
                state.requests.append(payload)
            resp_obj = state.handler_fn(payload)
            body = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, state


def _lp_response(top_logprobs: list[dict[str, Any]], *, content: str = "A", reasoning: str = "") -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    return {
        "choices": [
            {
                "index": 0,
                "message": msg,
                "logprobs": {"content": [{"token": content, "logprob": top_logprobs[0]["logprob"], "top_logprobs": top_logprobs}]},
            }
        ],
        "timings": {"prompt_n": 100, "predicted_n": 1, "prompt_per_second": 500.0, "predicted_per_second": 0.0},
    }


def _cot_response(content: str, *, final_token: str | None = None, top_logprobs: list[dict[str, Any]] | None = None, reasoning: str = "") -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    choice: dict[str, Any] = {"index": 0, "message": msg}
    if final_token is not None and top_logprobs is not None:
        choice["logprobs"] = {
            "content": [
                {"token": "Step", "logprob": -0.1, "top_logprobs": [{"token": "Step", "logprob": -0.1}]},
                {"token": f" {final_token}", "logprob": top_logprobs[0]["logprob"], "top_logprobs": top_logprobs},
            ]
        }
    return {
        "choices": [choice],
        "timings": {"prompt_n": 140, "predicted_n": 24, "prompt_per_second": 550.0, "predicted_per_second": 48.0},
    }


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = list(rows[0].keys())
    cols = {k: [r.get(k) for r in rows] for k in keys}
    pq.write_table(pa.table(cols), path)


def test_1tok_logprob_extraction_mass_floor_and_reasoning_leak() -> None:
    opts = [("A", "opt_0", "Yes"), ("B", "opt_1", "No")]

    # High valid mass >= 0.95 passes and normalizes cleanly
    resp_ok = _lp_response(
        [
            {"token": "A", "logprob": -0.02},   # ~0.9802
            {"token": " B", "logprob": -4.10},  # ~0.0166
            {"token": "C", "logprob": -9.0},
        ],
        content="A",
    )
    out = qkd.extract_1tok_logprob_kd(resp_ok, opts, min_valid_mass=0.95)
    assert out["ok"] is True
    assert out["best_canonical"] == "opt_0"
    assert out["valid_mass"] >= 0.99
    assert pytest.approx(sum(out["probs_by_canonical"].values()), abs=1e-6) == 1.0
    assert out["probs_by_canonical"]["opt_0"] > out["probs_by_canonical"]["opt_1"]

    # Low valid mass (< 0.95 because 'C' is not in opts) is rejected
    resp_low = _lp_response(
        [
            {"token": "A", "logprob": -0.40},  # ~0.67
            {"token": "C", "logprob": -1.20},  # ~0.30 (invalid option)
            {"token": "B", "logprob": -4.00},
        ],
        content="A",
    )
    out_low = qkd.extract_1tok_logprob_kd(resp_low, opts, min_valid_mass=0.95)
    assert out_low["ok"] is False
    assert out_low["reason"] == "low_valid_mass"

    # Reasoning leak via reasoning_content or <think> is rejected
    resp_leak1 = _lp_response([{"token": "A", "logprob": -0.01}], content="A", reasoning="secret")
    assert qkd.extract_1tok_logprob_kd(resp_leak1, opts)["reason"] == "reasoning_leak"
    resp_leak2 = _lp_response([{"token": "A", "logprob": -0.01}], content="<think>hmm</think>A")
    assert qkd.extract_1tok_logprob_kd(resp_leak2, opts)["reason"] == "reasoning_leak"


def test_brief_cot_strict_parsing_soft_and_hard_and_rejections() -> None:
    opts = [(qkd.OPTION_ALPHABET[i], f"option_{i}", f"val {i}") for i in range(10)]

    # Soft target extracted from FINAL token logprobs + CoT trace
    resp_soft = _cot_response(
        "Step 1: Compute 2*4=8.\nStep 2: Match option H.\nFINAL: H",
        final_token="H",
        top_logprobs=[{"token": " H", "logprob": -0.05}, {"token": " G", "logprob": -3.1}],
    )
    out_soft = qkd.parse_strict_cot_response(resp_soft, opts)
    assert out_soft["ok"] is True
    assert out_soft["best_canonical"] == "option_7"
    assert "Step 1: Compute 2*4=8." in out_soft["cot_trace"]
    assert out_soft["probs_by_canonical"]["option_7"] > 0.90
    assert out_soft["probs_by_canonical"]["option_6"] > 0.01

    # Hard target fallback when no logprobs present
    resp_hard = _cot_response("Line 1.\nFINAL: C")
    out_hard = qkd.parse_strict_cot_response(resp_hard, opts)
    assert out_hard["ok"] is True
    assert out_hard["best_canonical"] == "option_2"
    assert out_hard["probs_by_canonical"]["option_2"] == 1.0
    assert out_hard["cot_trace"] == "Line 1."

    # Missing FINAL line or invalid option letter -> strictly rejected
    resp_bad1 = _cot_response("I think option C might be nice, or maybe D.")
    assert qkd.parse_strict_cot_response(resp_bad1, opts)["reason"] == "cot_parse_failed"
    resp_bad2 = _cot_response("Done.\nFINAL: Z")  # Z not in A..J
    assert qkd.parse_strict_cot_response(resp_bad2, opts)["reason"] == "cot_parse_failed"
    resp_leak = _cot_response("Step.\nFINAL: A", reasoning="leaked")
    assert qkd.parse_strict_cot_response(resp_leak, opts)["reason"] == "reasoning_leak"


def test_fail_closed_firewall_zero_http_calls_on_blocked_rows(tmp_path: Path) -> None:
    # 1. Blocked input paths fail closed immediately
    for bad_path in (
        Path("/tmp/eval_cal/v11_val_balanced.parquet"),
        Path("/tmp/stage3_pending/draft.parquet"),
        Path("/tmp/cert_suite_v2/train.parquet"),
        Path("/tmp/test.parquet"),
    ):
        with pytest.raises(ValueError):
            qkd.validate_input_source_path(bad_path)

    # 2. Build blocked fixed-1k, sealed_gate, extra manifest, and eval_firewall_v1
    fixed1k_path = tmp_path / "fixed-1k.jsonl.gz"
    with gzip.open(fixed1k_path, "wt", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "_evaluation": {"run_id": "fx_row_001"},
                    "state": {"b": 2, "a": 1, "note": "fixed1k canonical state collision check"},
                    "questions": {"q0": {"type": "noul", "instructions": "Is fixed-1k blocked?"}},
                }
            )
            + "\n"
        )

    sealed_gate_path = tmp_path / "sealed_gate.jsonl"
    sealed_gate_path.write_text(
        json.dumps(
            {
                "id": "sg_case_99",
                "family_id": "fam_sealed_42",
                "state": "Sealed invariance gate prompt text longer than sixteen chars.",
                "questions": {"q0": {"type": "choice", "instructions": "Pick one."}},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    extra_manifest = tmp_path / "blocked_manifest.jsonl"
    blocked_img = b"\x89PNG\r\n\x1a\nblocked_img_bytes_payload"
    extra_manifest.write_text(
        json.dumps(
            {
                "id": "custom_blocked_7",
                "image_sha256": bytes_sha256(blocked_img),
                "state": "Custom manifest state payload that must never reach teacher.",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    fw_idx = EvalFirewallIndex()
    fw_idx.case_ids.add("fw_case_777")
    fw_path = tmp_path / "eval_firewall_v1.json"
    fw_path.write_text(json.dumps(fw_idx.to_dict()), encoding="utf-8")

    # 3. Create a protected stage3_ready/ input parquet (500 rows -> 300 seed=9115 holdouts + blocked rows + 2 clean rows)
    stage3_dir = tmp_path / "stage3_ready"
    stage3_dir.mkdir(parents=True)
    in_pq = stage3_dir / "v45_sample_allow380.parquet"

    holdout_idx = qkd.compute_seed9115_holdout_indices(500, holdout_n=300, seed=9115)
    non_holdout = [i for i in range(500) if i not in holdout_idx]

    rows: list[dict[str, Any]] = []
    for i in range(500):
        # Default clean row
        row: dict[str, Any] = {
            "id": f"clean_id_{i}",
            "family_id": f"clean_fam_{i}",
            "source_family": "clean_train",
            "source": "synthetic_clean",
            "split": "train",
            "state": f"Unique clean training state number {i} with sufficient length.",
            "questions": json.dumps({"q0": {"type": "noul", "instructions": f"Is item {i} valid?"}}),
            "gold": json.dumps({"q0": {"type": "noul", "noul": True}}),
            "image_bytes": None,
        }
        rows.append(row)

    # Inject every type of blocked overlap into non-holdout indices
    i_fx_id, i_fx_json, i_sg_fam, i_man_img, i_fw_id, i_bad_repo, i_clean_1, i_clean_2 = non_holdout[:8]
    rows[i_fx_id]["id"] = "fx_row_001"
    # Reordered JSON keys for canonical sorted-JSON match
    rows[i_fx_json]["state"] = json.dumps({"note": "fixed1k canonical state collision check", "a": 1, "b": 2})
    rows[i_sg_fam]["family_id"] = "fam_sealed_42"
    rows[i_man_img]["image_bytes"] = blocked_img
    rows[i_fw_id]["id"] = "fw_case_777:sub"
    rows[i_bad_repo]["source"] = "lmms-lab/MME"
    rows[i_bad_repo]["split"] = "test"
    # Force all OTHER non-holdout rows after the first 8 to hit custom_blocked_7 ID so only i_clean_1 & i_clean_2 survive!
    for j in non_holdout[8:]:
        rows[j]["id"] = "custom_blocked_7"

    _write_parquet(in_pq, rows)

    def _mock_handler(payload: dict[str, Any]) -> dict[str, Any]:
        assert payload["chat_template_kwargs"]["enable_thinking"] is False
        return _lp_response([{"token": "A", "logprob": -0.01}, {"token": "B", "logprob": -4.6}], content="A")

    server, srv_state = _start_mock_server(_mock_handler)
    try:
        base_url = f"http://127.0.0.1:{server.server_port}"
        out_pq = tmp_path / "out_kd.parquet"
        rc = qkd.main(
            [
                "--input",
                str(in_pq),
                "--out-parquet",
                str(out_pq),
                "--base-url",
                base_url,
                "--fixed1k",
                str(fixed1k_path),
                "--sealed-gate",
                str(sealed_gate_path),
                "--blocked-manifest",
                str(extra_manifest),
                "--eval-firewall",
                str(fw_path),
            ]
        )
        assert rc == 0
        # STRICTLY 2 HTTP calls total (0 HTTP calls for the 300 seed=9115 rows and 198 blocked rows!)
        assert len(srv_state.requests) == 2
        tbl = pq.read_table(out_pq)
        assert tbl.num_rows == 2
        emitted_ids = set(tbl["id"].to_pylist())
        assert emitted_ids == {f"clean_id_{i_clean_1}", f"clean_id_{i_clean_2}"}
    finally:
        server.shutdown()
        server.server_close()


def test_mixed_text_vqa_score_roundtrip_and_resume(tmp_path: Path) -> None:
    # Build 1 text file (choice <8, choice >=8 high-K math, noul, score) + 1 VQA parquet
    text_pq = tmp_path / "text_train.parquet"
    text_rows = [
        {
            "id": "txt_choice_4",
            "source_family": "broad_qa",
            "source": "cais_mmlu_aux",
            "workflow": "qa",
            "state": "Water boils at 100C at sea level.",
            "questions": json.dumps(
                {
                    "q0": {
                        "type": "choice",
                        "instructions": "At what temperature does water boil?",
                        "criteria": {"a": "0C", "b": "50C", "c": "100C", "d": "212C"},
                    }
                }
            ),
            "gold": json.dumps({"q0": {"type": "choice", "label": "c"}}),
        },
        {
            "id": "txt_highk_math",
            "source_family": "v45_math_logic_aqua_gsm",
            "source": "openai_gsm8k",
            "workflow": "math",
            "state": "A box holds 6 apples. Sam buys 3 boxes.",
            "questions": json.dumps(
                {
                    "q_math": {
                        "type": "choice",
                        "instructions": "How many apples total?",
                        "criteria": {f"option_{i}": f"{10 + i * 2} apples" for i in range(10)},
                    }
                }
            ),
            "gold": json.dumps({"q_math": {"type": "choice", "label": "option_4"}}),
        },
        {
            "id": "txt_score",
            "source_family": "nvidia_helpsteer2",
            "source": "helpsteer2",
            "workflow": "scoring",
            "state": "Prompt: Explain gravity. Response: Gravity pulls mass together.",
            "questions": json.dumps(
                {
                    "q0": {
                        "type": "score",
                        "instructions": "Rate correctness 0-4.",
                        "criteria": {"0": "Wrong", "1": "Poor", "2": "Partial", "3": "Good", "4": "Exact"},
                    }
                }
            ),
            "gold": json.dumps({"q0": {"type": "score", "score": "4"}}),
        },
    ]
    _write_parquet(text_pq, text_rows)

    vqa_pq = tmp_path / "vqa_train.parquet"
    fake_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRfakevqa"
    vqa_rows = [
        {
            "uid": "vqa_noul_1",
            "source": "aokvqa_train_r1",
            "benchmark": "A-OKVQA-RealV1",
            "split": "train",
            "question_type": "noul",
            "state": json.dumps({"image": "<image>", "wave": "wave3"}),
            "question": "Is there a red bus in the photo?",
            "options_json": json.dumps({"false": "No", "true": "Yes"}),
            "gold_key": "true",
            "image_bytes": fake_png,
            "license": "Apache-2.0",
            "license_tier": "commercial_clean",
            "infonce_caption": "A red bus on a street.",
        }
    ]
    _write_parquet(vqa_pq, vqa_rows)

    def _mock_handler(payload: dict[str, Any]) -> dict[str, Any]:
        assert payload["chat_template_kwargs"]["enable_thinking"] is False
        user_msg = payload["messages"][1]["content"]
        # VQA multimodal check
        if isinstance(user_msg, list):
            assert user_msg[0]["type"] == "image_url"
            assert user_msg[0]["image_url"]["url"].startswith("data:image/png;base64,")
            return _lp_response([{"token": "A", "logprob": -0.02}, {"token": "B", "logprob": -4.0}], content="A")
        if "Show concise steps" in user_msg:
            return _cot_response(
                "Step 1: 6 * 3 = 18 apples.\nFINAL: E",
                final_token="E",
                top_logprobs=[{"token": " E", "logprob": -0.02}, {"token": " D", "logprob": -4.1}],
            )
        if "Rate correctness" in user_msg:
            return _lp_response([{"token": "E", "logprob": -0.03}, {"token": "D", "logprob": -3.6}], content="E")
        return _lp_response([{"token": "C", "logprob": -0.02}, {"token": "A", "logprob": -4.1}], content="C")

    server, srv_state = _start_mock_server(_mock_handler)
    try:
        base_url = f"http://127.0.0.1:{server.server_port}"
        out_pq = tmp_path / "qwen4_kd_out.parquet"

        # Pre-seed checkpoint for txt_choice_4 to verify resume skips it (0 redundant calls)
        cfg_fp = qkd.compute_generation_config_fingerprint(mode="auto", model_name="qwen4")
        seeded_uid = qkd.build_task_record_uid(text_pq, 0, "q0", config_fingerprint=cfg_fp)
        ckpt_path = out_pq.with_suffix(".ckpt.jsonl")
        ckpt_path.write_text(
            json.dumps(
                {
                    "record_uid": seeded_uid,
                    "status": "accepted",
                    "reason": "ok",
                    "kd_mode": "1tok_logprob",
                    "probs_by_canonical": {"a": 0.01, "b": 0.01, "c": 0.97, "d": 0.01},
                    "best_canonical": "c",
                    "valid_mass": 0.99,
                    "cot_trace": "",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        rc = qkd.main(
            [
                "--input",
                str(text_pq),
                "--input",
                str(vqa_pq),
                "--out-parquet",
                str(out_pq),
                "--base-url",
                base_url,
                "--mode",
                "auto",
                "--flush-every",
                "2",
                "--allow-unprotected-no-firewall",
            ]
        )
        assert rc == 0
        # 4 total tasks, 1 pre-checkpointed -> only 3 HTTP calls!
        assert len(srv_state.requests) == 3

        tbl = pq.read_table(out_pq)
        assert tbl.num_rows == 4
        out_rows = tbl.to_pylist()
        by_id = {r["id"]: r for r in out_rows}

        assert by_id["txt_highk_math:q_math"]["kd_mode"] == "brief_cot"
        assert "6 * 3 = 18" in by_id["txt_highk_math:q_math"]["cot_trace"]
        assert by_id["txt_score"]["question_type"] == "score"
        assert by_id["vqa_noul_1"]["modality"] == "vision"
        assert by_id["vqa_noul_1"]["image_bytes"] == fake_png
        assert by_id["vqa_noul_1"]["image_sha256"] == bytes_sha256(fake_png)

        # Round-trip compatibility with parse_tern_parquet_row & parsed_example_to_eg2_item
        for row in out_rows:
            assert "herb-380m" not in str(row["target_models"]).lower()
            assert "herb-150m" in str(row["target_models"])
            assert "eg2-omni-vqa" in str(row["target_models"])
            admitted, quarantined = parse_tern_parquet_row(row, render_format="compact")
            assert quarantined == 0
            assert len(admitted) == 1
            ex = admitted[0]
            assert ex["teacher_probs"] is not None
            assert pytest.approx(sum(ex["teacher_probs"]), abs=1e-5) == 1.0
            if parsed_example_to_eg2_item is not None:
                eg2_item = parsed_example_to_eg2_item(ex)
                assert eg2_item is not None
                assert eg2_item["teacher_map"] is not None

        # Verify manifest + sha256 sidecar
        man = json.loads(out_pq.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        assert man["generation_stats"]["resumed_from_checkpoint"] == 1
        assert man["generation_stats"]["accepted"] == 4
        assert man["quality_metrics"]["teacher_gold_agreement"] == 1.0
        sha_txt = out_pq.with_suffix(".parquet.sha256").read_text(encoding="utf-8").strip()
        assert sha_txt.startswith(hashlib.sha256(out_pq.read_bytes()).hexdigest())
    finally:
        server.shutdown()
        server.server_close()


def test_same_basename_multifile_record_uid_and_config_isolation(tmp_path: Path) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()

    # Same basename ("train.parquet"), same row index 0, same qid ("q0") across Tern and flat formats
    pq_a = dir_a / "train.parquet"
    pq_b = dir_b / "train.parquet"
    _write_parquet(
        pq_a,
        [
            {
                "id": "row_shared_0",
                "source_family": "clean_a",
                "state": "Context A for same-basename isolation.",
                "questions": json.dumps({"q0": {"type": "noul", "instructions": "Is A valid?"}}),
                "gold": json.dumps({"q0": {"type": "noul", "noul": True}}),
            }
        ],
    )
    _write_parquet(
        pq_b,
        [
            {
                "uid": "row_shared_0",
                "source": "clean_b",
                "question_type": "noul",
                "state": "Context B for flat-row isolation.",
                "question": "Is B valid?",
                "options_json": json.dumps({"false": "No", "true": "Yes"}),
                "gold_key": "true",
            }
        ],
    )

    reg = qkd.build_blocked_registry(allow_unprotected_no_firewall=True)
    tasks, _ = qkd.collect_firewall_cleared_tasks([pq_a, pq_b], registry=reg)
    assert len(tasks) == 2
    assert tasks[0].record_uid != tasks[1].record_uid

    calls: list[dict[str, Any]] = []

    def _post_fn(_url: str, payload: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        calls.append(payload)
        if payload["max_tokens"] > 1:
            return 5.0, _cot_response("Reason.\nFINAL: A", final_token="A", top_logprobs=[{"token": " A", "logprob": -0.01}])
        return 2.0, _lp_response([{"token": "A", "logprob": -0.01}, {"token": "B", "logprob": -4.5}], content="A")

    out_pq = tmp_path / "iso.parquet"
    ckpt = tmp_path / "iso.ckpt.jsonl"
    man1 = qkd.run_kd_factory(
        tasks=tasks,
        out_parquet=out_pq,
        checkpoint_jsonl=ckpt,
        mode="1tok_logprob",
        model_name="qwen4-v1",
        post_fn=_post_fn,
    )
    assert man1["generation_stats"]["accepted"] == 2
    assert len(calls) == 2

    # Same config resumes cleanly with 0 new teacher calls
    man_same = qkd.run_kd_factory(
        tasks=tasks,
        out_parquet=out_pq,
        checkpoint_jsonl=ckpt,
        mode="1tok_logprob",
        model_name="qwen4-v1",
        post_fn=_post_fn,
    )
    assert man_same["generation_stats"]["resumed_from_checkpoint"] == 2
    assert len(calls) == 2

    # Changed mode or model invalidates config fingerprint and re-generates (no stale reuse)
    man_cot = qkd.run_kd_factory(
        tasks=tasks,
        out_parquet=out_pq,
        checkpoint_jsonl=ckpt,
        mode="brief_cot",
        model_name="qwen4-v1",
        post_fn=_post_fn,
    )
    assert man_cot["generation_stats"]["resumed_from_checkpoint"] == 0
    assert man_cot["generation_stats"]["newly_processed"] == 2
    assert len(calls) == 4


def test_eval_firewall_default_json_dict_state_match(tmp_path: Path) -> None:
    from testforge.eval.eval_firewall import build_firewall_index

    # Build EvalFirewallIndex from a structured dict state (uses default json.dumps with spaces)
    sealed_dir = tmp_path / "eval_harness" / "span_eval_sealed_v1"
    sealed_dir.mkdir(parents=True)
    sealed_dict = {"z_key": "confidential state payload alpha", "a_key": 7, "nested": {"k": "v"}}
    (sealed_dir / "manifest_sealed_v1.jsonl").write_text(
        json.dumps({"case_id": "sealed_dict_001", "state": sealed_dict}) + "\n",
        encoding="utf-8",
    )
    fw_idx = build_firewall_index(tmp_path)
    fw_path = tmp_path / "eval_firewall_v1.json"
    fw_idx.save(fw_path)

    # Candidate training parquet stores the same dict as compact JSON with reordered keys & fresh ID
    in_pq = tmp_path / "train.parquet"
    compact_reordered = json.dumps({"nested": {"k": "v"}, "a_key": 7, "z_key": "confidential state payload alpha"}, separators=(",", ":"))
    _write_parquet(
        in_pq,
        [
            {
                "id": "fresh_unlisted_id_1",
                "source": "clean_train",
                "state": compact_reordered,
                "questions": json.dumps({"q0": {"type": "noul", "instructions": "Totally different question?"}}),
                "gold": json.dumps({"q0": {"type": "noul", "noul": True}}),
            },
            {
                "id": "fresh_clean_id_2",
                "source": "clean_train",
                "state": json.dumps({"clean": "unseen training context payload"}, separators=(",", ":")),
                "questions": json.dumps({"q0": {"type": "noul", "instructions": "Is clean item valid?"}}),
                "gold": json.dumps({"q0": {"type": "noul", "noul": True}}),
            },
        ],
    )

    reg = qkd.build_blocked_registry(eval_firewall_path=fw_path)
    tasks, fw_stats = qkd.collect_firewall_cleared_tasks([in_pq], registry=reg)
    assert len(tasks) == 1
    assert tasks[0].row_id == "fresh_clean_id_2"
    assert fw_stats.get("blocked_blocked_eval_firewall_text_fp", 0) == 1


def test_fail_closed_empty_registry_without_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TESTFORGE_BUCKET_ROOT", str(tmp_path / "empty_bucket"))
    in_pq = tmp_path / "train.parquet"
    _write_parquet(
        in_pq,
        [
            {
                "id": "c0",
                "state": "Simple clean state text.",
                "questions": json.dumps({"q0": {"type": "noul", "instructions": "Valid?"}}),
                "gold": json.dumps({"q0": {"type": "noul", "noul": True}}),
            }
        ],
    )
    out_pq = tmp_path / "out.parquet"

    with pytest.raises(ValueError, match="Fail-closed firewall requires"):
        qkd.build_blocked_registry()

    with pytest.raises(ValueError, match="Fail-closed firewall requires"):
        qkd.main(["--input", str(in_pq), "--out-parquet", str(out_pq), "--skip-health-check"])


def test_interrupted_jsonl_repair_corrupt_fail_and_http_error_retry(tmp_path: Path) -> None:
    import urllib.error

    # 1. Torn trailing fragment (unterminated) is repaired & newline restored
    ckpt_repair = tmp_path / "repair.ckpt.jsonl"
    valid_line = json.dumps({"record_uid": "u0", "status": "accepted", "reason": "ok"})
    ckpt_repair.write_bytes((valid_line + "\n" + '{"record_uid":"torn_u1","sta').encode("utf-8"))
    entries, completed = qkd._load_checkpoint(ckpt_repair)
    assert list(entries.keys()) == ["u0"]
    assert completed == {"u0"}
    assert ckpt_repair.read_bytes().endswith(b"\n")

    # 2. Valid trailing JSON line missing '\n' is preserved and '\n' restored
    ckpt_no_nl = tmp_path / "no_nl.ckpt.jsonl"
    ckpt_no_nl.write_bytes(valid_line.encode("utf-8"))
    entries2, completed2 = qkd._load_checkpoint(ckpt_no_nl)
    assert completed2 == {"u0"}
    assert ckpt_no_nl.read_bytes().endswith(b"\n")

    # 3. Corrupted newline-terminated record MUST still fail loudly
    ckpt_corrupt = tmp_path / "corrupt.ckpt.jsonl"
    ckpt_corrupt.write_bytes(b'{"broken": \n')
    with pytest.raises(json.JSONDecodeError):
        qkd._load_checkpoint(ckpt_corrupt)

    # 4. http_error:* is NOT in completed skip set so resume retries transient teacher failures
    in_pq = tmp_path / "retry.parquet"
    _write_parquet(
        in_pq,
        [
            {
                "id": "r0",
                "state": "Row zero context text.",
                "questions": json.dumps({"q0": {"type": "noul", "instructions": "Q0?"}}),
                "gold": json.dumps({"q0": {"type": "noul", "noul": True}}),
            },
            {
                "id": "r1",
                "state": "Row one context text.",
                "questions": json.dumps({"q0": {"type": "noul", "instructions": "Q1?"}}),
                "gold": json.dumps({"q0": {"type": "noul", "noul": True}}),
            },
        ],
    )
    reg = qkd.build_blocked_registry(allow_unprotected_no_firewall=True)
    tasks, _ = qkd.collect_firewall_cleared_tasks([in_pq], registry=reg)

    call_count = 0

    def _flaky_post(_url: str, payload: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        nonlocal call_count
        call_count += 1
        if "Q1?" in str(payload["messages"]) and call_count == 2:
            raise urllib.error.URLError("transient 503")
        return 2.0, _lp_response([{"token": "A", "logprob": -0.01}, {"token": "B", "logprob": -4.6}], content="A")

    out_pq = tmp_path / "retry_out.parquet"
    ckpt_retry = tmp_path / "retry_out.ckpt.jsonl"
    man1 = qkd.run_kd_factory(tasks=tasks, out_parquet=out_pq, checkpoint_jsonl=ckpt_retry, post_fn=_flaky_post)
    assert man1["generation_stats"]["accepted"] == 1
    assert man1["generation_stats"]["rejected_http_error"] == 1
    assert pq.read_table(out_pq).num_rows == 1

    # Resume: r0 skipped, r1 retried and accepted!
    man2 = qkd.run_kd_factory(tasks=tasks, out_parquet=out_pq, checkpoint_jsonl=ckpt_retry, post_fn=_flaky_post)
    assert call_count == 3  # 2 on run1 + only 1 retry on run2
    assert man2["generation_stats"]["resumed_from_checkpoint"] == 1
    assert man2["generation_stats"]["retried_http_errors"] == 1
    assert man2["generation_stats"]["accepted"] == 2
    assert pq.read_table(out_pq).num_rows == 2


def test_single_pass_non_quadratic_parquet_materialization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    in_pq = tmp_path / "many.parquet"
    _write_parquet(
        in_pq,
        [
            {
                "id": f"m_{i}",
                "state": f"Training context number {i} for streaming parquet write.",
                "questions": json.dumps({"q0": {"type": "noul", "instructions": f"Question {i}?"}}),
                "gold": json.dumps({"q0": {"type": "noul", "noul": True}}),
            }
            for i in range(10)
        ],
    )
    reg = qkd.build_blocked_registry(allow_unprotected_no_firewall=True)
    tasks, _ = qkd.collect_firewall_cleared_tasks([in_pq], registry=reg)

    write_calls = 0
    orig_write = qkd.write_parquet_atomic

    def _counting_write(rows, out_path, **kwargs):
        nonlocal write_calls
        write_calls += 1
        return orig_write(rows, out_path, **kwargs)

    monkeypatch.setattr(qkd, "write_parquet_atomic", _counting_write)

    def _ok_post(_url: str, _payload: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        return 1.0, _lp_response([{"token": "A", "logprob": -0.01}, {"token": "B", "logprob": -4.6}], content="A")

    out_pq = tmp_path / "streamed.parquet"
    man = qkd.run_kd_factory(tasks=tasks, out_parquet=out_pq, flush_every=1, post_fn=_ok_post)
    assert man["generation_stats"]["accepted"] == 10
    assert write_calls == 1
    assert pq.read_table(out_pq).num_rows == 10


def test_registry_rejects_empty_zero_identity_unsupported_and_missing_expected_sources(tmp_path: Path) -> None:
    # 1. Unsupported extension & non-record JSON structure rejected fail-closed
    bad_ext = tmp_path / "manifest.csv"
    bad_ext.write_text("id,state\nx,hello world text\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported record file extension"):
        qkd.build_blocked_registry(blocked_manifests=[bad_ext])
    with pytest.raises(ValueError, match="Unsupported record file extension"):
        qkd.collect_firewall_cleared_tasks(
            [bad_ext],
            registry=qkd.build_blocked_registry(allow_unprotected_no_firewall=True),
        )

    bad_json = tmp_path / "bad_struct.json"
    bad_json.write_text(json.dumps(["not_a_dict"]), encoding="utf-8")
    with pytest.raises(ValueError, match="Non-object JSON record"):
        list(qkd._iter_records_any(bad_json))

    # 2. Empty manifest & zero-identity dummy manifest rejected fail-closed
    empty_man = tmp_path / "empty.jsonl"
    empty_man.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="contributed 0 identities"):
        qkd.build_blocked_registry(blocked_manifests=[empty_man])

    dummy_man = tmp_path / "dummy.jsonl"
    dummy_man.write_text(json.dumps({"note": "unrelated", "count": 42}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="contributed 0 identities"):
        qkd.build_blocked_registry(blocked_manifests=[dummy_man])

    # 3. Empty EvalFirewallIndex rejected fail-closed
    empty_fw = tmp_path / "empty_fw.json"
    EvalFirewallIndex().save(empty_fw)
    with pytest.raises(ValueError, match="contributed 0 identities"):
        qkd.build_blocked_registry(eval_firewall_path=empty_fw)

    # 4. Missing expected_sources rejected fail-closed
    valid_man = tmp_path / "valid_blocked.jsonl"
    valid_man.write_text(
        json.dumps({"id": "blk_1", "state": "Valid blocked eval state string > 16 chars."}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Expected firewall registry source 'fixed1k' was not loaded"):
        qkd.build_blocked_registry(blocked_manifests=[valid_man], expected_sources=["fixed1k"])

    # 5. Empty task input file & 0 cleared tasks fail closed before any teacher calls
    empty_in = tmp_path / "empty_tasks.jsonl"
    empty_in.write_text("", encoding="utf-8")
    reg = qkd.build_blocked_registry(blocked_manifests=[valid_man])
    with pytest.raises(ValueError, match="contains 0 rows"):
        qkd.collect_firewall_cleared_tasks([empty_in], registry=reg)

    blocked_only_in = tmp_path / "blocked_only.parquet"
    _write_parquet(
        blocked_only_in,
        [
            {
                "id": "blk_1",
                "state": "Valid blocked eval state string > 16 chars.",
                "questions": json.dumps({"q0": {"type": "noul", "instructions": "Q?"}}),
                "gold": json.dumps({"q0": {"type": "noul", "noul": True}}),
            }
        ],
    )
    with pytest.raises(ValueError, match="No firewall-cleared tasks found"):
        qkd.collect_firewall_cleared_tasks([blocked_only_in], registry=reg)


def test_per_source_identity_coverage_logging_and_manifest_stats(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    fixed1k = tmp_path / "fixed-1k.jsonl.gz"
    with gzip.open(fixed1k, "wt", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "_evaluation": {"run_id": "fx_cov_1"},
                    "state": "Fixed 1k coverage state payload with sufficient length.",
                    "questions": {"q0": {"type": "noul", "instructions": "Covered?"}},
                }
            )
            + "\n"
        )
    fw_idx = EvalFirewallIndex()
    fw_idx.case_ids.add("fw_cov_id_1")
    fw_idx.text_hashes.add("a" * 32)
    fw_path = tmp_path / "eval_firewall_v1.json"
    fw_idx.save(fw_path)

    in_pq = tmp_path / "clean.parquet"
    _write_parquet(
        in_pq,
        [
            {
                "id": "clean_cov_1",
                "state": "Clean training context for coverage verification.",
                "questions": json.dumps({"q0": {"type": "noul", "instructions": "Is clean?"}}),
                "gold": json.dumps({"q0": {"type": "noul", "noul": True}}),
            }
        ],
    )

    def _mock_handler(payload: dict[str, Any]) -> dict[str, Any]:
        return _lp_response([{"token": "A", "logprob": -0.01}, {"token": "B", "logprob": -4.6}], content="A")

    server, srv_state = _start_mock_server(_mock_handler)
    try:
        out_pq = tmp_path / "cov_out.parquet"
        with caplog.at_level(logging.INFO, logger="generate_qwen4_kd_pack"):
            rc = qkd.main(
                [
                    "--input",
                    str(in_pq),
                    "--out-parquet",
                    str(out_pq),
                    "--base-url",
                    f"http://127.0.0.1:{server.server_port}",
                    "--fixed1k",
                    str(fixed1k),
                    "--eval-firewall",
                    str(fw_path),
                    "--expected-firewall-source",
                    "fixed1k",
                    "--expected-firewall-source",
                    "eval_firewall_v1.json",
                ]
            )
        assert rc == 0
        assert len(srv_state.requests) == 1
        assert "Firewall registry loaded source=fixed1k" in caplog.text
        assert "Firewall registry loaded source=eval_firewall:eval_firewall_v1.json" in caplog.text

        man = json.loads(out_pq.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        rstats = man["firewall"]["registry_stats"]
        assert rstats["fixed1k"]["rows"] == 1
        assert rstats["fixed1k"]["id_hashes_added"] == 1
        assert rstats["fixed1k"]["sq_hashes_added"] == 1
        assert rstats["fixed1k"]["state_hashes_added"] == 1
        assert rstats["fixed1k"]["total_identities_added"] >= 4
        assert rstats["eval_firewall:eval_firewall_v1.json"]["total_identities_added"] == 2
    finally:
        server.shutdown()
        server.server_close()


def test_atomic_tail_repair_preserves_prefix_on_crash_and_recovers_torn_tail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    in_pq = tmp_path / "crash.parquet"
    _write_parquet(
        in_pq,
        [
            {
                "id": "t0",
                "state": "Crash test state zero.",
                "questions": json.dumps({"q0": {"type": "noul", "instructions": "Q0?"}}),
                "gold": json.dumps({"q0": {"type": "noul", "noul": True}}),
            },
            {
                "id": "t1",
                "state": "Crash test state one.",
                "questions": json.dumps({"q0": {"type": "noul", "instructions": "Q1?"}}),
                "gold": json.dumps({"q0": {"type": "noul", "noul": True}}),
            },
        ],
    )
    reg = qkd.build_blocked_registry(allow_unprotected_no_firewall=True)
    tasks, _ = qkd.collect_firewall_cleared_tasks([in_pq], registry=reg)
    cfg_fp = qkd.compute_generation_config_fingerprint(mode="auto", model_name="qwen4")
    uid0 = qkd.build_task_record_uid(in_pq, 0, "q0", config_fingerprint=cfg_fp)
    uid1 = qkd.build_task_record_uid(in_pq, 1, "q0", config_fingerprint=cfg_fp)

    valid_prefix_obj = {
        "record_uid": uid0,
        "status": "accepted",
        "reason": "ok",
        "kd_mode": "1tok_logprob",
        "probs_by_canonical": {"false": 0.02, "true": 0.98},
        "best_canonical": "true",
        "valid_mass": 0.99,
        "cot_trace": "",
    }
    torn_tail = f'{{"record_uid": "{uid1}", "status": "acc'
    ckpt_path = tmp_path / "crash.ckpt.jsonl"
    orig_bytes = (json.dumps(valid_prefix_obj) + "\n" + torn_tail).encode("utf-8")
    ckpt_path.write_bytes(orig_bytes)

    # (a) Interrupted os.replace during repair leaves original valid prefix bytes on disk untouched & cleans temp files
    def _boom_replace(_src, _dst):
        raise OSError("simulated interrupted os.replace")

    monkeypatch.setattr(os, "replace", _boom_replace)
    with pytest.raises(OSError, match="simulated interrupted os.replace"):
        qkd._load_checkpoint(ckpt_path)
    assert ckpt_path.read_bytes() == orig_bytes
    assert list(tmp_path.glob("*.repair.*")) == []

    # (b) Normal torn-tail repair preserves valid prefix (t0 skipped) and retries t1 cleanly
    monkeypatch.undo()
    calls: list[dict[str, Any]] = []

    def _ok_post(_url: str, payload: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        calls.append(payload)
        return 1.5, _lp_response([{"token": "A", "logprob": -0.01}, {"token": "B", "logprob": -4.6}], content="A")

    out_pq = tmp_path / "crash_out.parquet"
    man = qkd.run_kd_factory(tasks=tasks, out_parquet=out_pq, checkpoint_jsonl=ckpt_path, post_fn=_ok_post)
    assert len(calls) == 1
    assert man["generation_stats"]["resumed_from_checkpoint"] == 1
    assert man["generation_stats"]["accepted"] == 2
    assert pq.read_table(out_pq).num_rows == 2
    # Checkpoint now has cleanly newline-terminated valid JSON lines for both t0 and t1
    reloaded_lines = [json.loads(ln) for ln in ckpt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [ln["record_uid"] for ln in reloaded_lines] == [uid0, uid1]


def test_multi_url_balancer_failover_and_spark_fleet_bolt_exclusion(tmp_path: Path) -> None:
    import urllib.error
    import qwen4_spark_fleet as qsf

    for bad_host in ("bolt", "bolt-1", "codex-bolt", "BOLT"):
        with pytest.raises(PermissionError, match="hands-off"):
            qsf.validate_spark_node_name(bad_host)

    assert qsf.parse_nodes_arg("bliss,blossom") == ["bliss", "blossom"]
    assert qkd.parse_server_urls("http://a:8096", "http://a:8096, http://b:8096, http://a:8096/") == [
        "http://a:8096",
        "http://b:8096",
    ]

    in_pq = tmp_path / "fleet.parquet"
    _write_parquet(
        in_pq,
        [
            {
                "id": f"f_{i}",
                "state": f"Multi-endpoint fleet routing state {i}.",
                "questions": json.dumps({"q0": {"type": "noul", "instructions": f"Fleet Q{i}?"}}),
                "gold": json.dumps({"q0": {"type": "noul", "noul": True}}),
            }
            for i in range(6)
        ],
    )
    reg = qkd.build_blocked_registry(allow_unprotected_no_firewall=True)
    tasks, _ = qkd.collect_firewall_cleared_tasks([in_pq], registry=reg)

    hit_urls: list[str] = []

    def _post_with_one_flaky(url: str, _payload: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        hit_urls.append(url)
        if url.endswith(":8097") and len([u for u in hit_urls if u.endswith(":8097")]) == 1:
            raise urllib.error.URLError("transient 503 on 8097")
        return 3.0, _lp_response([{"token": "A", "logprob": -0.01}, {"token": "B", "logprob": -4.6}], content="A")

    out_pq = tmp_path / "fleet_out.parquet"
    man = qkd.run_kd_factory(
        tasks=tasks,
        out_parquet=out_pq,
        server_urls=["http://127.0.0.1:8096", "http://127.0.0.1:8097"],
        workers=2,
        post_fn=_post_with_one_flaky,
    )
    assert man["generation_stats"]["accepted"] == 6
    assert man["base_urls"] == ["http://127.0.0.1:8096", "http://127.0.0.1:8097"]
    ep_stats = man["throughput"]["endpoint_stats"]
    assert ep_stats["http://127.0.0.1:8097"]["errors"] == 1
    assert ep_stats["http://127.0.0.1:8096"]["ok"] >= 2

