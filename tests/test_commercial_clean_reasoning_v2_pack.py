"""Tests for Pod 4A `reasoning_synth_v2` & `build_commercial_clean_reasoning_v2_pack.py` (`#916`/`#944`/`#970`)."""

from __future__ import annotations

import gzip
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_commercial_clean_reasoning_v2_pack as rqa  # noqa: E402
from testforge.data import reasoning_synth_v2 as rs2  # noqa: E402
from testforge.data.firewall import SixGramFirewall  # noqa: E402
from testforge.data.from_scratch_mix import (  # noqa: E402
    FastDeterministicTokenizer,
    pack_row_to_lean_start_tree,
)
from testforge.data.master_pack import (  # noqa: E402
    adapt_row_to_canonical,
    load_master_manifest,
    validate_master_manifest,
)
from testforge.eval import eval_firewall as ef  # noqa: E402


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), str(path))


def _write_jsonl(path: Path, rows: list[dict[str, Any]], *, gzipped: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if gzipped else Path.open
    with opener(path, "wt", encoding="utf-8") as fh:  # type: ignore[arg-type]
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_synthetic_reasoning_env(tmp_path: Path) -> dict[str, Path]:
    """Build isolated bucket, firewall, 6-gram eval suites, and Pod 4A local fixtures."""
    bucket_root = tmp_path / "bucket"
    sealed_dir = bucket_root / "eval_harness" / "span_eval_sealed_v1"
    sealed_dir.mkdir(parents=True)

    sealed_state_leak = (
        "Confidential clinical trial amendment protocol gamma-9 for Horizon Therapeutics."
    )
    sealed_option_leak = (
        "Disputed contract indemnification schedule forty-four from confidential filing."
    )
    _write_jsonl(
        sealed_dir / "manifest_sealed_v1.jsonl",
        [
            {"case_id": "sealed_r2_case_001", "state": sealed_state_leak},
            {"case_id": "sealed_r2_case_002", "state": sealed_option_leak},
        ],
    )
    fw_idx = ef.build_firewall_index(bucket_root)
    fw_path = bucket_root / "eval_harness" / "eval_firewall_v1.json"
    fw_idx.save(fw_path)

    # Seed >= 25 eval docs across fixed-1k and eval_cal/v11_val_balanced so DF filtering stays active
    fixed1k_6g_phrase = "meridian satellite telemetry recorded anomalous barometric oscillations"
    v11_6g_phrase = "subterranean basalt aquifer recharge slowed during prolonged drought"
    fixed1k_rows = [
        {"id": "fx_0", "state": f"Eval case: explain why {fixed1k_6g_phrase} across polar orbit."}
    ] + [
        {"id": f"fx_{i}", "state": f"Fixed benchmark prompt {i} covering benign synthetic eval text."}
        for i in range(1, 16)
    ]
    fixed1k_path = bucket_root / "eval_harness" / "eval" / "fixed-1k.jsonl.gz"
    _write_jsonl(fixed1k_path, fixed1k_rows, gzipped=True)

    eval_cal_dir = bucket_root / "eval_cal"
    v11_rows = [
        {"id": "v11_0", "state": f"Hydrology observation: {v11_6g_phrase} in southern basins."}
    ] + [
        {"id": f"v11_{i}", "state": f"Validation benchmark item {i} on regulatory compliance rules."}
        for i in range(1, 16)
    ]
    _write_parquet(eval_cal_dir / "v11_val_balanced.parquet", v11_rows)

    fixtures = tmp_path / "fixtures"

    # 1. jakobsnel/RAGTruth_Xtended (MIT): train rows + test/dev rows that MUST be excluded
    rt_dir = fixtures / "jakobsnel__RAGTruth_Xtended" / "RAGTruth"
    _write_jsonl(
        rt_dir / "source_info.jsonl",
        [
            {
                "source_id": "rt_s1",
                "task_type": "QA",
                "source_info": {
                    "passages": (
                        "Quarterly telemetry showed API p95 latency decreased from 42 ms in Q1 to 28 ms in Q2 "
                        "after deploying connection pooling across twelve regional edge gateways in Europe."
                    ),
                    "question": "How did API p95 latency change from Q1 to Q2?",
                },
            },
            {
                "source_id": "rt_s2",
                "task_type": "Summary",
                "source_info": (
                    "The municipal transit authority electrified 65 commuter buses in 2025, cutting diesel "
                    "consumption by 38% across coastal routes while maintaining 98.4% on-time departures."
                ),
            },
            {
                "source_id": "rt_s3_test",
                "task_type": "Summary",
                "source_info": (
                    "Held-out RAGTruth test passage that must never be admitted into commercial training data."
                ),
            },
            {
                "source_id": "rt_s4_dev",
                "task_type": "Summary",
                "source_info": (
                    "Held-out RAGTruth dev passage that must never be admitted into commercial training data."
                ),
            },
        ],
    )
    _write_jsonl(
        rt_dir / "response.jsonl",
        [
            {
                "source_id": "rt_s1",
                "split": "train",
                "response": "API p95 latency decreased from 42 ms in Q1 to 28 ms in Q2 across twelve edge gateways.",
                "labels": [],
            },
            {
                "source_id": "rt_s2",
                "split": "train",
                "response": "The transit authority electrified 140 diesel trains in 2021, reducing fares by 80%.",
                "labels": [{"label_type": "Evident Conflict"}],
            },
            {
                "source_id": "rt_s3_test",
                "split": "test",
                "response": "Leaked test split summary that must be rejected.",
                "labels": [],
            },
            {
                "source_id": "rt_s4_dev",
                "split": "dev",
                "response": "Leaked dev split summary that must be rejected.",
                "labels": [{"label_type": "Baseless Info"}],
            },
        ],
    )

    # 2. google-research-datasets/mbpp (CC-BY-4.0, full/train)
    _write_parquet(
        fixtures / "google-research-datasets__mbpp" / "full" / "train-00000-of-00001.parquet",
        [
            {
                "task_id": 101,
                "code": "def sum_even_squares(nums):\n    return sum(x * x for x in nums if x % 2 == 0)\n",
                "test_list": [
                    "assert sum_even_squares([1, 2, 3, 4]) == 20",
                    "assert sum_even_squares([3, 5, 7]) == 0",
                ],
            },
            {
                "task_id": 102,
                "code": "def clamp_values(vals, lo, hi):\n    return [max(lo, min(hi, v)) for v in vals]\n",
                "test_list": [
                    "assert clamp_values([1, 5, 10], 2, 8) == [2, 5, 8]",
                ],
            },
        ],
    )

    # 3. qiaojin/PubMedQA (MIT, pqa_artificial/train) - generate 40 unique rows so sample reliably hits PubMedQA
    pqa_rows = []
    for pi in range(40):
        is_yes = (pi % 2) == 0
        pqa_rows.append(
            {
                "pubid": f"pqa_r2_{pi:03d}",
                "question": f"Cohort {pi}: does targeted therapy variant {pi} preserve biomarker stability over 24 months?",
                "context": {
                    "contexts": [
                        f"In randomized cohort {pi} of {320 + pi * 7} adults, therapy variant {pi} changed annualized "
                        f"endpoint drift by {18 + (pi % 25)}% versus matched placebo over 24 months."
                    ]
                },
                "long_answer": (
                    f"Therapy variant {pi} altered annualized endpoint drift by {18 + (pi % 25)}% in cohort {pi}."
                ),
                "final_decision": "yes" if is_yes else "no",
            }
        )
    _write_parquet(
        fixtures / "qiaojin__PubMedQA" / "pqa_artificial" / "train-00000-of-00001.parquet",
        pqa_rows,
    )

    # 4. vllm-sr/router-signal-suite permissive train.jsonl slices
    r_base = fixtures / "vllm-sr__router-signal-suite" / "text"
    _write_jsonl(
        r_base / "ragtruth" / "hallucination" / "train.jsonl",
        [
            {
                "id": "rs_hall_1",
                "text": "Deployment checklist v3 requires canary metrics to remain green for 15 minutes.",
                "text_pair": "Canary metrics must remain green for 15 minutes under deployment checklist v3.",
                "label": "supported",
                "source": "ragtruth",
            }
        ],
    )
    _write_jsonl(
        r_base / "nf-cats" / "fact_check" / "train.jsonl",
        [
            {
                "id": "rs_fc_1",
                "text": "Verify whether the 2024 clinical meta-analysis reported p=0.012 on the primary endpoint.",
                "label": "FACT_CHECK_NEEDED",
                "source": "nf-cats",
            }
        ],
    )

    # 5. Clairic JSONL including clean rows + disallowed licenses + sealed case_id leak
    clairic_path = tmp_path / "clairic_reasoning_v2.jsonl"
    clairic_rows: list[dict[str, Any]] = []
    for ci in range(24):
        clairic_rows.append(
            {
                "id": f"clairic_irony_choice_{ci:02d}",
                "license": "Apache-2.0",
                "domain_bucket": "irony_sarcasm",
                "state": {
                    "context": f"deploy_chat_{ci}",
                    "utterance": f"Sure, running unreviewed schema migration {ci} at midnight is always relaxing.",
                },
                "instructions": "Classify whether the remark is sarcastic or literal.",
                "task_type": "choice",
                "options": {"sarcastic": "Uses mock praise for a stressful event.", "literal": "Sincere statement."},
                "gold_choice": "sarcastic",
            }
        )
    clairic_rows.extend(
        [
            {
                "id": "clairic_irony_clean",
                "license": "Apache-2.0",
                "domain_bucket": "irony_sarcasm",
                "state": {"context": "deploy_chat", "utterance": "Oh wonderful, another mandatory 3-hour Friday bug triage."},
                "instructions": "Is this utterance sarcastic or ironic rather than literal praise?",
                "task_type": "noul",
                "label": True,
            },
            {
                "id": "clairic_causal_clean",
                "license": "Apache-2.0",
                "domain_bucket": "causal_dag",
                "state": {"dag": "Z -> X -> Y; Z -> Y", "question": "Does conditioning on Z close the backdoor path?"},
                "instructions": "Is {Z} a valid backdoor adjustment set for X -> Y?",
                "task_type": "noul",
                "label": True,
            },
            # Blocked licenses (must be rejected)
            {
                "id": "clairic_blocked_ccbysa",
                "license": "CC-BY-SA-4.0",
                "domain_bucket": "irony_sarcasm",
                "state": {"utterance": "Blocked sharealike sample."},
                "instructions": "Is this ironic?",
                "task_type": "noul",
                "label": False,
            },
            {
                "id": "clairic_blocked_nc",
                "license": "CC-BY-NC-4.0",
                "domain_bucket": "sci_clinical_nli",
                "state": {"premise": "Blocked noncommercial sample.", "hypothesis": "Test."},
                "instructions": "Entailed?",
                "task_type": "noul",
                "label": False,
            },
            # Sealed case_id leak (must be dropped by eval_firewall_v1)
            {
                "id": "sealed_r2_case_001",
                "license": "Apache-2.0",
                "domain_bucket": "irony_sarcasm",
                "state": {"utterance": "Benign text carrying leaked sealed case_id."},
                "instructions": "Is this ironic?",
                "task_type": "noul",
                "label": False,
            },
        ]
    )
    _write_jsonl(clairic_path, clairic_rows)

    return {
        "bucket_root": bucket_root,
        "firewall": fw_path,
        "fixed1k": fixed1k_path,
        "eval_cal": eval_cal_dir,
        "fixtures": fixtures,
        "clairic": clairic_path,
        "sealed_state_leak": sealed_state_leak,
        "sealed_option_leak": sealed_option_leak,
        "fixed1k_6g_phrase": fixed1k_6g_phrase,
        "v11_6g_phrase": v11_6g_phrase,
    }


def test_causal_dag_bayes_ball_backdoor_and_counterfactual_math() -> None:
    # Chain: X -> M -> Y
    chain = [("X", "M"), ("M", "Y")]
    assert rs2.is_d_separated(chain, "X", "Y", ()) is False
    assert rs2.is_d_separated(chain, "X", "Y", ("M",)) is True

    # Fork: X <- C -> Y
    fork = [("C", "X"), ("C", "Y")]
    assert rs2.is_d_separated(fork, "X", "Y", ()) is False
    assert rs2.is_d_separated(fork, "X", "Y", ("C",)) is True

    # Collider + descendant: X -> K <- Y, K -> D
    collider = [("X", "K"), ("Y", "K"), ("K", "D")]
    assert rs2.is_d_separated(collider, "X", "Y", ()) is True
    assert rs2.is_d_separated(collider, "X", "Y", ("K",)) is False
    assert rs2.is_d_separated(collider, "X", "Y", ("D",)) is False

    # Pearl's backdoor criterion: C -> X, C -> Y, X -> M -> Y, X -> K <- Y
    edges = [("C", "X"), ("C", "Y"), ("X", "M"), ("M", "Y"), ("X", "K"), ("Y", "K")]
    assert rs2.is_valid_backdoor_set(edges, "X", "Y", ("C",)) is True
    assert rs2.is_valid_backdoor_set(edges, "X", "Y", ()) is False
    assert rs2.is_valid_backdoor_set(edges, "X", "Y", ("C", "M")) is False
    assert rs2.is_valid_backdoor_set(edges, "X", "Y", ("C", "K")) is False

    # Recompute counterfactual structural equations from emitted rows and verify gold labels
    rows = rs2.generate_causal_dag_rows(40, seed=20261201)
    assert len(rows) == 40
    cf_checked = 0
    workflows = Counter(r["workflow"] for r in rows)
    assert workflows["causal_d_separation_noul"] == 10
    assert workflows["causal_backdoor_choice"] == 10
    assert any("causal_do" in w for w in workflows)
    assert workflows["causal_counterfactual_noul"] == 10

    for row in rows:
        assert row["domain_bucket"] == "causal_dag"
        assert row["license"] == "synthetic-internal"
        if row["workflow"] == "causal_counterfactual_noul":
            st = json.loads(row["state"])
            eq_str = st["structural_equations"]
            # Map node names back via structural_equations: C=U_C; Z=U_Z; X=(C XOR U_X); M=(X AND U_M); Y=(M OR (Z AND U_Y))
            noise = st["exogenous_noise"]
            obs = st["factual_observation"]
            interv = st["intervention"]
            x_name = eq_str.split("; ")[2].split("=")[0]
            z_name = eq_str.split("; ")[1].split("=")[0]
            x_cf = int(interv.split("=")[1].rstrip(")"))
            u_m = int(noise["U_" + eq_str.split("; ")[3].split("=")[0]])
            u_y = int(noise["U_" + eq_str.split("; ")[4].split("=")[0]])
            z_val = int(obs[z_name])
            m_cf = int((x_cf == 1) and (u_m == 1))
            y_cf = int((m_cf == 1) or (z_val == 1 and u_y == 1))
            gold_noul = json.loads(row["gold"])["q0"]["noul"]
            assert gold_noul == float(y_cf)
            assert x_cf == 1 - int(obs[x_name])
            cf_checked += 1
    assert cf_checked == 10


def test_python_tracer_math_ast_safety_and_synth_generators() -> None:
    assert rs2.safe_exec_python_call("def f(x):\n    return [x * 2, x + 1]", "f(7)") == "[14, 8]"

    for bad_code, bad_call in [
        ("import os\ndef f(): return 1", "f()"),
        ("def f(): return open('/etc/passwd')", "f()"),
        ("def f(): return eval('1+1')", "f()"),
        ("def f(): return ().__class__", "f()"),
    ]:
        with pytest.raises(ValueError):
            rs2.safe_exec_python_call(bad_code, bad_call)

    py_rows = rs2.generate_python_trace_rows(24, seed=20261201)
    assert len(py_rows) == 24
    for row in py_rows:
        st = json.loads(row["state"])
        actual = rs2.safe_exec_python_call(st["python_code"], st["call_expression"])
        qs = json.loads(row["questions"])["q0"]
        gold = json.loads(row["gold"])["q0"]
        if row["task_type"] == "choice":
            assert len(qs["criteria"]) == 4
            assert qs["criteria"][gold["choice"]] == actual
        else:
            expected_truth = actual == st["candidate_output"]
            assert gold["noul"] == (1.0 if expected_truth else 0.0)

    # Hallucination pair + Clinical NLI + Irony/Sarcasm + Clairic converter checks
    rng = random.Random(7)
    long_passage = " ".join(["Telemetry sentence describing steady operation at 45 ms latency."] * 5)
    t_row = rs2.build_grounded_noul_pair(
        doc_id="p1",
        passage=long_passage,
        grounded_claim="The edge cluster maintained steady 45 ms latency across 12 nodes.",
        source="synthetic-internal/test",
        license_str="MIT",
        domain_bucket="ragtruth_long_ctx_noul",
        rng=rng,
        emit_true=True,
    )
    f_row = rs2.build_grounded_noul_pair(
        doc_id="p1",
        passage=long_passage,
        grounded_claim="The edge cluster maintained steady 45 ms latency across 12 nodes.",
        source="synthetic-internal/test",
        license_str="MIT",
        domain_bucket="ragtruth_long_ctx_noul",
        rng=rng,
        emit_true=False,
    )
    assert t_row is not None and json.loads(t_row["gold"])["q0"]["noul"] == 1.0
    assert f_row is not None and json.loads(f_row["gold"])["q0"]["noul"] == 0.0
    assert json.loads(f_row["state"])["claim"] != json.loads(t_row["state"])["claim"]

    assert rs2.generate_sci_clinical_nli_rows(12, seed=20261201)
    assert rs2.generate_irony_sarcasm_rows(12, seed=20261201)

    # Clairic license & bucket gating
    assert (
        rs2.convert_clairic_reasoning_record(
            {"license": "CC-BY-SA-4.0", "domain_bucket": "irony_sarcasm", "state": "x", "instructions": "y", "label": True},
            idx=0,
        )
        is None
    )
    assert (
        rs2.convert_clairic_reasoning_record(
            {"license": "CC-BY-NC-4.0", "domain_bucket": "irony_sarcasm", "state": "x", "instructions": "y", "label": True},
            idx=1,
        )
        is None
    )
    assert (
        rs2.convert_clairic_reasoning_record(
            {"license": "Apache-2.0", "domain_bucket": "unknown_bucket", "state": "x", "instructions": "y", "label": True},
            idx=2,
        )
        is None
    )


def test_fail_closed_firewall_license_and_six_gram_option_dropping(tmp_path: Path) -> None:
    env = _build_synthetic_reasoning_env(tmp_path)
    missing_fw = tmp_path / "missing_firewall.json"

    with pytest.raises(FileNotFoundError):
        rqa.load_fail_closed_firewall(missing_fw)

    empty_fw = tmp_path / "empty_fw.json"
    empty_fw.write_text(json.dumps({"text_hashes": [], "case_ids": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="empty index"):
        rqa.load_fail_closed_firewall(empty_fw)

    with pytest.raises(SystemExit):
        rqa.main(["--target-rows", "500", "--out-dir", str(tmp_path / "o"), "--firewall", str(env["firewall"])])

    fw_idx = ef.EvalFirewallIndex.load(env["firewall"])
    six_fw, _ = rqa.build_eval_six_gram_firewall(
        fixed1k_path=env["fixed1k"],
        eval_cal_dir=env["eval_cal"],
    )

    def _base_row(**overrides: Any) -> dict[str, Any]:
        row = rs2.make_reasoning_stage_row(
            row_id="test_base_ok",
            source_family="reasoning_v2_causal_dag",
            source="synthetic-internal/test",
            workflow="test_wf",
            state={"context": "Clean synthetic state with no eval overlap at all."},
            q_type="choice",
            instructions="Choose the right answer.",
            criteria={"a": "First clean choice.", "b": "Second clean choice."},
            probs={"a": 1.0, "b": 0.0},
            gold_choice="a",
            domain_bucket="causal_dag",
        )
        row.update(overrides)
        return row

    drops: Counter[str] = Counter()
    seen_h: set[str] = set()
    seen_ids: set[str] = set()

    # 1. Disallowed licenses
    for bad_lic in ("CC-BY-SA-4.0", "CC-BY-NC-4.0", "ODC-BY", "Karpo-31B-KD", "unknown"):
        assert (
            rqa._validate_admit_reasoning_row(
                _base_row(id=f"bad_{bad_lic}", license=bad_lic),
                fw_idx=fw_idx,
                six_fw=six_fw,
                seen_hashes=seen_h,
                seen_ids=seen_ids,
                drop_stats=drops,
            )
            is None
        )
    assert drops["blocked_license"] == 5

    # 2. Zero-mass gold quarantine
    assert (
        rqa._validate_admit_reasoning_row(
            _base_row(id="zero_mass", gold=json.dumps({"q0": {"type": "choice", "choice": "a", "probabilities": {"a": 0.0, "b": 0.0}}})),
            fw_idx=fw_idx,
            six_fw=six_fw,
            seen_hashes=seen_h,
            seen_ids=seen_ids,
            drop_stats=drops,
        )
        is None
    )
    assert drops["zero_mass_or_incomplete"] == 1

    # 3. Sealed eval_firewall_v1 collision inside state AND inside option text
    assert (
        rqa._validate_admit_reasoning_row(
            _base_row(id="fw_state_leak", state=json.dumps({"passage": env["sealed_state_leak"]})),
            fw_idx=fw_idx,
            six_fw=six_fw,
            seen_hashes=seen_h,
            seen_ids=seen_ids,
            drop_stats=drops,
        )
        is None
    )
    assert (
        rqa._validate_admit_reasoning_row(
            _base_row(
                id="fw_opt_leak",
                questions=json.dumps(
                    {
                        "q0": {
                            "type": "choice",
                            "instructions": "Select matching filing.",
                            "criteria": {"a": env["sealed_option_leak"], "b": "Unrelated clean schedule."},
                        }
                    }
                ),
            ),
            fw_idx=fw_idx,
            six_fw=six_fw,
            seen_hashes=seen_h,
            seen_ids=seen_ids,
            drop_stats=drops,
        )
        is None
    )
    assert drops["eval_firewall_collision"] == 2

    # 4. SixGramFirewall collisions inside state AND inside choice options
    assert (
        rqa._validate_admit_reasoning_row(
            _base_row(id="six_state_leak", state=json.dumps({"note": f"Check whether {env['fixed1k_6g_phrase']} today."})),
            fw_idx=fw_idx,
            six_fw=six_fw,
            seen_hashes=seen_h,
            seen_ids=seen_ids,
            drop_stats=drops,
        )
        is None
    )
    assert (
        rqa._validate_admit_reasoning_row(
            _base_row(
                id="six_opt_leak",
                questions=json.dumps(
                    {
                        "q0": {
                            "type": "choice",
                            "instructions": "Pick hydro logy summary.",
                            "criteria": {
                                "a": f"Because {env['v11_6g_phrase']} regionally.",
                                "b": "Unrelated dry season note.",
                            },
                        }
                    }
                ),
            ),
            fw_idx=fw_idx,
            six_fw=six_fw,
            seen_hashes=seen_h,
            seen_ids=seen_ids,
            drop_stats=drops,
        )
        is None
    )
    assert drops["six_gram_collision"] == 2


def test_end_to_end_reasoning_v2_balance_manifest_and_lean_start(tmp_path: Path) -> None:
    env = _build_synthetic_reasoning_env(tmp_path)
    out_dir = env["bucket_root"] / "data_packs" / "commercial_clean_reasoning_v2"

    rc = rqa.main(
        [
            "--target-rows",
            "300",
            "--allow-small-total",
            "--seed",
            "20261201",
            "--out-dir",
            str(out_dir),
            "--firewall",
            str(env["firewall"]),
            "--fixed1k-path",
            str(env["fixed1k"]),
            "--eval-cal-dir",
            str(env["eval_cal"]),
            "--local-fixtures-dir",
            str(env["fixtures"]),
            "--clairic-jsonl",
            str(env["clairic"]),
            "--bucket-root",
            str(env["bucket_root"]),
        ]
    )
    assert rc == 0

    parquet_path = out_dir / "commercial_clean_reasoning_v2.parquet"
    manifest_path = out_dir / "manifest.json"
    receipt_path = out_dir / "eval_firewall_receipt.json"
    assert parquet_path.is_file()
    assert manifest_path.is_file()
    assert receipt_path.is_file()

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["verdict"] == "GO"
    assert receipt["total_violations"] == 0
    assert receipt["six_gram_collisions"] == 0
    assert receipt["rows_emitted"] == 300

    # Strict non-train split exclusion (RAGTruth test + dev dropped) & blocked licenses dropped
    dropped = receipt["dropped_counts"]
    assert dropped.get("non_train_split_excluded", 0) == 2
    assert dropped.get("blocked_license", 0) >= 2

    # All 5 DI 0.3 weak-slice domains present
    db_counts = receipt["domain_bucket_counts"]
    for bucket in rs2.DOMAIN_BUCKETS:
        assert db_counts.get(bucket, 0) > 0, f"Missing domain_bucket {bucket!r}"

    # Balanced 25-35% noul and 50/50 +/- 2% true/false balance
    nb = receipt["noul_label_balance"]
    assert 0.25 <= nb["frac_of_pack"] <= 0.35
    assert 0.48 <= nb["true_frac"] <= 0.52
    assert nb["true_count"] + nb["false_count"] == nb["total"]

    # Master manifest validation
    manifest = load_master_manifest(manifest_path)
    val = validate_master_manifest(manifest, bucket_root=env["bucket_root"], check_files_exist=True)
    assert val["valid"], f"validate_master_manifest errors: {val['errors']}"
    assert val["counts"]["commercial_clean_shards"] == 1
    assert val["counts"]["train_shards"] == 1
    assert val["counts"]["eval_only_shards"] == 0

    # Independent row-level audit + lean_start tree packing across ALL 5 domains
    rows = pq.read_table(str(parquet_path)).to_pylist()
    assert len(rows) == 300

    fw_idx = ef.EvalFirewallIndex.load(env["firewall"])
    audit = ef.audit_training_rows(rows, fw_idx, required_license_tier="commercial_clean")
    assert audit["total_violations"] == 0

    six_fw, _ = rqa.build_eval_six_gram_firewall(
        fixed1k_path=env["fixed1k"],
        eval_cal_dir=env["eval_cal"],
    )
    tok = FastDeterministicTokenizer()
    seen_domains: set[str] = set()
    seen_sources: set[str] = set()

    for row in rows:
        assert row["license_tier"] == "commercial_clean"
        assert row["split"] == "train"
        assert row["license"] in ("MIT", "Apache-2.0", "CC-BY-4.0", "synthetic-internal")
        assert "rt_s3_test" not in str(row["id"])
        assert "rt_s4_dev" not in str(row["id"])
        assert "sealed_r2_case_" not in str(row["id"])

        for frag in rqa.extract_all_row_text_fragments(row):
            assert ef.text_fingerprint(frag) not in fw_idx.text_hashes
            hit, _ = six_fw.check_contaminated(frag, dedup_train=False)
            assert not hit

        canon = adapt_row_to_canonical(row, schema_adapter="stage_decision_v1")
        assert canon["task_type"] in ("choice", "noul", "score")
        assert len(canon["options"]) >= 2

        tree = pack_row_to_lean_start_tree(row, tok, max_seq_len=4096)
        assert tree.unpadded_len > 0
        assert len(tree.input_ids) == tree.unpadded_len
        assert len(tree.question_spans) == 1
        assert len(tree.option_spans) == 1
        assert len(tree.option_spans[0]) >= 2

        seen_domains.add(str(row["domain_bucket"]))
        seen_sources.add(str(row["source"]))

    assert seen_domains == set(rs2.DOMAIN_BUCKETS)
    assert "jakobsnel/RAGTruth_Xtended" in seen_sources
    assert "google-research-datasets/mbpp" in seen_sources
    assert "qiaojin/PubMedQA" in seen_sources
    assert "Cloudflare/clairic-flash" in seen_sources
