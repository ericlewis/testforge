"""Unit tests for Phase 2 Failure-Family Pack Builder (`build_failure_family_pack_v1.py`)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import build_failure_family_pack_v1 as ffp
from testforge.data.firewall import SixGramFirewall
from testforge.eval.eval_firewall import EvalFirewallIndex, text_fingerprint


def _make_firewall(tmp_path: Path, extra_texts: list[str] | None = None, extra_ids: list[str] | None = None) -> Path:
    texts = extra_texts or ["sealed sentinel baseline prompt for cryptographic eval firewall verification"]
    ids = extra_ids or ["sealed_case_sentinel_000"]
    fw = EvalFirewallIndex(
        schema_version="eval_firewall_v1",
        text_hashes={text_fingerprint(t) for t in texts if text_fingerprint(t)},
        case_ids=set(ids),
        suite_files={"sentinel": {"rows": len(texts)}},
    )
    fw_path = tmp_path / "eval_firewall_v1.json"
    fw.save(fw_path)
    return fw_path


def _write_real_fixtures(tmp_path: Path) -> dict[str, Path]:
    """Create tiny commercial_clean + contaminated/karpo fixtures matching loader paths."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    broad_qa = tmp_path / "broad_qa.parquet"
    bqa_rows = [
        {
            "id": "real_router_ok_1",
            "source_family": "router_signal_test",
            "source": "vllm-sr/router-signal-suite",
            "state": json.dumps({"prompt": "Summarize the latest invoice ledger totals in three concise bullets."}),
            "questions": json.dumps(
                {
                    "q0": {
                        "type": "choice",
                        "instructions": "Select the best domain route for this request.",
                        "criteria": {
                            "A": "finance",
                            "B": "creative writing",
                            "C": "chemistry",
                            "D": "other",
                        },
                    }
                }
            ),
            "gold": json.dumps({"q0": {"choice": "A"}}),
            "license": "Apache-2.0",
            "license_tier": "commercial_clean",
            "split": "train",
        },
        {
            "id": "real_arcc_ok_1",
            "source_family": "cais_mmlu_aux",
            "source": "cais/mmlu",
            "state": "In a biology photosynthesis experiment, chloroplasts convert carbon dioxide and light energy into glucose.",
            "questions": json.dumps(
                {
                    "q0": {
                        "type": "choice",
                        "instructions": "Which organelle performs photosynthesis in plant cells?",
                        "criteria": {
                            "A": "Chloroplast",
                            "B": "Ribosome",
                            "C": "Golgi apparatus",
                            "D": "Centrosome",
                        },
                    }
                }
            ),
            "gold": json.dumps({"q0": {"choice": "A"}}),
            "license": "MIT",
            "license_tier": "commercial_clean",
            "split": "train",
        },
        # Must be filtered by Karpo / license check
        {
            "id": "real_router_karpo_blocked",
            "source_family": "router_signal_test",
            "source": "karpo-distill/leak",
            "state": json.dumps({"prompt": "Karpo distilled synthetic leakage probe."}),
            "questions": json.dumps(
                {
                    "q0": {
                        "type": "choice",
                        "instructions": "Route query",
                        "criteria": {"A": "finance", "B": "other"},
                    }
                }
            ),
            "gold": json.dumps({"q0": {"choice": "A"}}),
            "license": "Karpo-31B KD",
            "license_tier": "research_kd",
            "split": "train",
        },
    ]
    pq.write_table(pa.Table.from_pylist(bqa_rows), broad_qa)

    reasoning_v2 = tmp_path / "reasoning_v2.parquet"
    rv2_rows = [
        {
            "id": "real_nli4ct_ok_1",
            "source_family": "sci_clinical_nli",
            "source": "nli4ct_clean",
            "state": "Randomized Phase II oncology study enrolled 210 adults; median PFS was 9.4 vs 5.1 months (p=0.008).",
            "questions": json.dumps(
                {
                    "q0": {
                        "type": "noul",
                        "instructions": "Does the study show statistically significant PFS prolongation?",
                        "criteria": {"true": "Yes, significant.", "false": "No, not significant."},
                    }
                }
            ),
            "gold": json.dumps({"q0": {"noul": True}}),
            "license": "CC-BY-4.0",
            "license_tier": "commercial_clean",
            "split": "train",
        },
    ]
    pq.write_table(pa.Table.from_pylist(rv2_rows), reasoning_v2)

    entity_other = tmp_path / "entity_other.jsonl"
    eo_rows = [
        {
            "id": "real_eo_ok_1",
            "source_family": "entity_other_pack",
            "source": "entity_other_clean",
            "state": {"snippet": "Acme Robotics hired three systems engineers in Boston.", "target": "Acme Robotics"},
            "questions": {
                "q0": {
                    "type": "choice",
                    "instructions": "Classify the entity.",
                    "criteria": {"A": "PERSON", "B": "LOC", "C": "ORG", "D": "OTHER"},
                }
            },
            "gold": {"q0": {"choice": "C"}},
            "license": "MIT",
            "license_tier": "commercial_clean",
            "split": "train",
        }
    ]
    entity_other.write_text("\n".join(json.dumps(r) for r in eo_rows) + "\n", encoding="utf-8")

    guardrail_v3 = tmp_path / "guardrail_v3.jsonl"
    w2c_rows = [
        {
            "id": "real_w2c_ok_1",
            "task_bucket": "when2call_action_mode",
            "source_family": "when2call_train",
            "source": "nvidia/When2Call",
            "state": {"user_prompt": "Check the weather in Seattle today.", "tools": ["get_weather(city)"]},
            "questions": {
                "q0": {
                    "type": "choice",
                    "instructions": "Pick action mode.",
                    "criteria": {
                        "A": "call_tool",
                        "B": "clarify_missing_param",
                        "C": "answer_directly",
                    },
                }
            },
            "gold": {"q0": {"choice": "A"}},
            "license": "CC-BY-4.0",
            "license_tier": "commercial_clean",
            "split": "train",
        }
    ]
    guardrail_v3.write_text("\n".join(json.dumps(r) for r in w2c_rows) + "\n", encoding="utf-8")

    return {
        "broad_qa": broad_qa,
        "reasoning_v2": reasoning_v2,
        "entity_other": entity_other,
        "guardrail_v3": guardrail_v3,
    }


def test_choice_shuffle_and_key_rename_change_sorted_options_and_keep_gold_id() -> None:
    spec = ffp._gen_arcc_families(count=2, seed=42)[0]
    rng = random.Random(123)
    views = ffp.expand_family_to_views(spec, num_shuffles=3, rng=rng)

    by_id = {v["view_id"]: v for v in views}
    assert set(by_id) == {"base", "shuffle_1", "shuffle_2", "shuffle_3", "paraphrase", "uuid_noise", "counterfactual"}

    base = by_id["base"]
    base_sorted = sorted((str(k), v) for k, v in base["options"].items())
    base_texts = [v for _, v in base_sorted]

    # shuffle_1 & shuffle_2 use A..D; shuffle_3 uses renamed keys 1..4; ALL change sorted option order
    assert list(by_id["shuffle_1"]["options"].keys()) == list(ffp.SLOT_KEYS[: len(spec.canonical_options)])
    assert list(by_id["shuffle_2"]["options"].keys()) == list(ffp.SLOT_KEYS[: len(spec.canonical_options)])
    assert list(by_id["shuffle_3"]["options"].keys()) == list(ffp.RENAMED_SLOT_KEYS[: len(spec.canonical_options)])

    for sid in ("shuffle_1", "shuffle_2", "shuffle_3"):
        sv = by_id[sid]
        assert sv["view_type"] == "choice_shuffle"
        shuf_sorted = sorted((str(k), v) for k, v in sv["options"].items())
        assert [v for _, v in shuf_sorted] != base_texts
        assert sv["slot_to_choice_id"][sv["gold_slot"]] == sv["gold_id"] == base["gold_id"]

    assert by_id["paraphrase"]["question"] != base["question"]
    assert by_id["uuid_noise"]["state"] != base["state"]
    assert by_id["counterfactual"]["gold_id"] != base["gold_id"]


def test_score_and_noul_views_preserve_ordinal_and_fixed_keys() -> None:
    fams = ffp._gen_nli4ct_families(count=6, seed=19)
    kinds = {f.kind for f in fams}
    assert kinds == {"choice", "noul", "score"}

    score_spec = next(f for f in fams if f.kind == "score")
    noul_spec = next(f for f in fams if f.kind == "noul")

    score_views = ffp.expand_family_to_views(score_spec, num_shuffles=3, rng=random.Random(7))
    assert [v["view_type"] for v in score_views] == ["base", "paraphrase", "uuid_noise", "counterfactual"]
    for sv in score_views:
        assert sv["kind"] == "score"
        assert list(sv["options"].keys()) == ["0", "1", "2", "3", "4"]
        assert sv["slot_to_choice_id"][sv["gold_slot"]] == sv["gold_id"]
    assert score_views[0]["gold_id"] != score_views[-1]["gold_id"]

    noul_views = ffp.expand_family_to_views(noul_spec, num_shuffles=3, rng=random.Random(7))
    assert [v["view_type"] for v in noul_views] == ["base", "paraphrase", "uuid_noise", "counterfactual"]
    for nv in noul_views:
        assert nv["kind"] == "noul"
        assert list(nv["options"].keys()) == ["true", "false"]
    assert noul_views[0]["gold_id"] != noul_views[-1]["gold_id"]


def test_fail_closed_firewall_and_whole_family_drop(tmp_path: Path) -> None:
    # Missing firewall fails closed
    with pytest.raises(FileNotFoundError):
        ffp.load_fail_closed_firewall(tmp_path / "missing_fw.json")

    # Empty firewall index fails closed
    empty_fw = tmp_path / "empty_fw.json"
    EvalFirewallIndex(schema_version="eval_firewall_v1", text_hashes=set(), case_ids=set(), suite_files={}).save(empty_fw)
    with pytest.raises(ValueError):
        ffp.load_fail_closed_firewall(empty_fw)

    # Whole-family drop if counterfactual view matches SixGramFirewall
    spec = ffp._gen_when2call_families(count=2, seed=99)[0]
    views = ffp.expand_family_to_views(spec, num_shuffles=2, rng=random.Random(11))
    cf_state_str = json.dumps(views[-1]["state"], sort_keys=True, ensure_ascii=False)
    six_fw = SixGramFirewall()
    six_fw.add_protected(cf_state_str)
    fw_idx = EvalFirewallIndex(
        schema_version="eval_firewall_v1",
        text_hashes={text_fingerprint("unrelated sealed benchmark sentence")},
        case_ids={"unrelated_sealed_id"},
        suite_files={},
    )
    ok, reason = ffp._family_passes_firewall(views, fw_idx=fw_idx, six_fw=six_fw)
    assert not ok
    assert reason == "six_gram_collision"

    # Hash collision on paraphrase question also drops whole family
    fw_idx2 = EvalFirewallIndex(
        schema_version="eval_firewall_v1",
        text_hashes={text_fingerprint(spec.paraphrased_question)},
        case_ids={"unrelated_sealed_id"},
        suite_files={},
    )
    ok2, reason2 = ffp._family_passes_firewall(views, fw_idx=fw_idx2, six_fw=SixGramFirewall())
    assert not ok2
    assert reason2 == "eval_hash_collision"

    # Nested list[dict] ToolRet-style 6-gram collision MUST drop whole family
    nested_gate = tmp_path / "eval_invariance_gate_v1"
    nested_gate.mkdir(parents=True)
    nested_jsonl = nested_gate / "sealed_gate.jsonl"
    nested_jsonl.write_text(
        json.dumps(
            {
                "case_id": "nested_toolret_0",
                "state": {
                    "available_tools": [
                        {"name": "nba_stats", "description": "Retrieve player per-36 career regular season statistics quickly."}
                    ]
                },
            }
        )
        + "\n"
        + json.dumps({"case_id": "cjk_eval", "state": {"note": "日本語のテストツール説明文"}})
        + "\n",
        encoding="utf-8",
    )
    discovered = ffp._discover_extra_gate_paths(tmp_path, ())
    assert nested_jsonl in discovered
    rec_fw, _ = ffp._build_recursive_eval_six_gram_firewall(extra_eval_paths=discovered)
    nested_spec = ffp.FamilySpec(
        family_id="ff_nested_collide_0",
        slice_name="when2call",
        kind="choice",
        state={
            "prompt": "Fetch stats",
            "available_tools": [
                {"name": "nba", "description": "Updates and retrieve player per-36 career regular season statistics quickly."}
            ],
        },
        question="Pick action",
        paraphrased_question="Choose the right action",
        canonical_options=(("call", "call tool"), ("ask", "ask user")),
        gold_id="call",
    )
    ok_nested, reason_nested = ffp._family_passes_firewall(
        ffp.expand_family_to_views(nested_spec, num_shuffles=1, rng=random.Random(3)),
        fw_idx=fw_idx,
        six_fw=rec_fw,
    )
    assert not ok_nested
    assert reason_nested == "six_gram_collision"

    # Pure non-ASCII CJK text & shared <6-word schema keys must NOT spuriously collide in SixGramFirewall
    cjk_spec = ffp.FamilySpec(
        family_id="ff_cjk_clean_0",
        slice_name="router",
        kind="noul",
        state={"note": "韓国語の異なるテキスト文章", "name": "nba_stats", "tier": "enterprise"},
        question="完全に別の質問テキストですか",
        paraphrased_question="もう一つの日本語の質問",
        canonical_options=(("true", "はい"), ("false", "いいえ")),
        gold_id="true",
    )
    ok_cjk, reason_cjk = ffp._family_passes_firewall(
        ffp.expand_family_to_views(cjk_spec, num_shuffles=1, rng=random.Random(3)),
        fw_idx=fw_idx,
        six_fw=rec_fw,
    )
    assert ok_cjk and reason_cjk is None


def test_build_pack_end_to_end_mock_and_no_teacher_cli(tmp_path: Path) -> None:
    fixtures = _write_real_fixtures(tmp_path / "real")

    # Plant an eval_invariance_gate_v1 6-gram collision targeting synthetic arcC #0
    seeded_arcc0 = ffp._gen_arcc_families(count=1, seed=20261202)[0]
    gate_dir = tmp_path / "gates"
    gate_dir.mkdir(parents=True)
    (gate_dir / "eval_invariance_gate_v1.jsonl").write_text(
        json.dumps({"case_id": "gate_seed_0", "state": seeded_arcc0.state, "question": seeded_arcc0.question}) + "\n",
        encoding="utf-8",
    )
    fw_path = _make_firewall(tmp_path)

    out_mock = tmp_path / "pack_mock"
    res = ffp.build_failure_family_pack_v1(
        out_dir=out_mock,
        firewall_path=fw_path,
        fixed1k_path=None,
        eval_cal_dir=None,
        gate_dir=gate_dir,
        broad_qa_path=fixtures["broad_qa"],
        reasoning_v2_path=fixtures["reasoning_v2"],
        entity_other_path=fixtures["entity_other"],
        guardrail_v3_path=fixtures["guardrail_v3"],
        synth_per_slice=8,
        real_per_slice=4,
        val_frac=0.2,
        num_shuffles=3,
        seed=20261202,
        mock_teacher=True,
    )

    manifest = res["manifest"]
    receipt = res["receipt"]
    assert receipt["verdict"] == "GO"
    assert receipt["total_violations"] == 0
    assert receipt["six_gram_collisions"] == 0
    assert receipt["karpo_kd_rows"] == 0
    assert receipt["dropped_counts"].get("six_gram_collision", 0) >= 1
    assert set(manifest["slice_counts"]) == set(ffp.SLICES)
    assert set(manifest["kind_counts"]) == {"choice", "noul", "score"}
    assert manifest["teacher_model"] == "mock-herb-380m-o4"
    assert manifest["teacher_orders"] == 4

    train_rows = [json.loads(line) for line in (out_mock / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    val_rows = [json.loads(line) for line in (out_mock / "val.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    train_fids = {r["family_id"] for r in train_rows}
    val_fids = {r["family_id"] for r in val_rows}
    assert train_fids and val_fids
    assert train_fids.isdisjoint(val_fids)

    all_ids = {r["id"] for r in train_rows + val_rows}
    assert not any(rid.startswith(seeded_arcc0.family_id) for rid in all_ids)
    assert not any("karpo" in str(r["license"]).lower() for r in train_rows + val_rows)

    for row in train_rows + val_rows:
        p = row["p_o4"]
        assert isinstance(p, dict)
        assert set(p.keys()) == set(row["slot_to_choice_id"].values())
        assert abs(sum(p.values()) - 1.0) < 1e-5
        assert row["p_o4_base"] is not None

    # No-teacher Arm 0 CLI run
    out_none = tmp_path / "pack_no_teacher"
    rc = ffp.main(
        [
            "--out-dir",
            str(out_none),
            "--firewall",
            str(fw_path),
            "--gate-dir",
            str(gate_dir),
            "--synth-per-slice",
            "6",
            "--real-per-slice",
            "0",
            "--offline-synthetic-only",
            "--no-teacher",
            "--num-shuffles",
            "2",
        ]
    )
    assert rc == 0
    manifest_none = json.loads((out_none / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_none["teacher_model"] == "none"
    assert manifest_none["teacher_orders"] == 0
    first_row = json.loads((out_none / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert first_row["p_o4"] is None
    assert first_row["p_o4_base"] is None
    assert first_row["teacher_model"] == "none"
    assert first_row["teacher_orders"] == 0

    # Mutually exclusive teacher flags fail closed
    with pytest.raises(ValueError):
        ffp.build_failure_family_pack_v1(
            out_dir=tmp_path / "bad",
            firewall_path=fw_path,
            fixed1k_path=None,
            eval_cal_dir=None,
            gate_dir=None,
            synth_per_slice=4,
            real_per_slice=0,
            offline_synthetic_only=True,
            mock_teacher=True,
            no_teacher=True,
        )
