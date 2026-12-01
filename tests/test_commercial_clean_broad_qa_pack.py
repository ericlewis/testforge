"""Tests for Track 3B `scripts/build_commercial_clean_broad_qa_pack.py` (`#774` / `#792`)."""

from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_commercial_clean_broad_qa_pack as bqa  # noqa: E402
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


def _build_synthetic_env(tmp_path: Path) -> dict[str, Path]:
    """Create isolated bucket, firewall, eval_cal, fixed-1k, and 7-source + clairic fixtures."""
    bucket_root = tmp_path / "bucket"
    sealed_dir = bucket_root / "eval_harness" / "span_eval_sealed_v1"
    sealed_dir.mkdir(parents=True)

    sealed_doc_state = (
        "Confidential clinical trial enrollment protocol alpha nine seven for Solaris Biotech."
    )
    sealed_inner_q = (
        "Which exact regulatory clause governs quarterly adverse event disclosures in treaty forty-two?"
    )
    _write_jsonl(
        sealed_dir / "manifest_sealed_v1.jsonl",
        [
            {"case_id": "sealed_eval_case_001", "state": sealed_doc_state},
            {"case_id": "sealed_eval_case_002", "state": sealed_inner_q},
        ],
    )
    fw_idx = ef.build_firewall_index(bucket_root)
    fw_path = bucket_root / "eval_harness" / "eval_firewall_v1.json"
    fw_idx.save(fw_path)

    # Seed >= 25 distinct protected docs across fixed-1k + eval_cal/v11_val_balanced
    fixed1k_leak_phrase = "orbital resonance stabilizes the eccentric asteroid belt trajectory cleanly"
    v11_leak_phrase = "catalytic hydrogenation selectively reduces terminal alkynes to cis alkenes"
    fixed1k_rows = [
        {"id": "fx_0", "state": f"Physics question: explain why {fixed1k_leak_phrase} under perturbation."}
    ] + [
        {
            "id": f"fx_{i}",
            "state": f"Distinct fixed eval benchmark stem number {i} covering unrelated astronomy facts.",
        }
        for i in range(1, 16)
    ]
    fixed1k_path = bucket_root / "eval_harness" / "eval" / "fixed-1k.jsonl.gz"
    _write_jsonl(fixed1k_path, fixed1k_rows, gzipped=True)

    eval_cal_dir = bucket_root / "eval_cal"
    v11_rows = [
        {"id": "v11_0", "state": f"Organic synthesis step: {v11_leak_phrase} over Lindlar catalyst."}
    ] + [
        {
            "id": f"v11_{i}",
            "state": f"Distinct validation benchmark item {i} examining constitutional administrative law.",
        }
        for i in range(1, 16)
    ]
    _write_parquet(eval_cal_dir / "v11_val_balanced.parquet", v11_rows)

    fixtures = tmp_path / "fixtures"

    # 1. cais/mmlu (both unwrapped and nested {"train": ...}, plus firewall & 6-gram leaks)
    _write_parquet(
        fixtures / "cais__mmlu" / "auxiliary_train" / "train-00000-of-00001.parquet",
        [
            {
                "train": {
                    "question": "What organelle synthesizes ATP via oxidative phosphorylation in eukaryotes?",
                    "subject": "college_biology",
                    "choices": ["Ribosome", "Mitochondrion", "Golgi apparatus", "Lysosome"],
                    "answer": 1,
                }
            },
            {
                "train": {
                    "question": "Which sorting algorithm has O(n log n) worst-case time complexity?",
                    "subject": "computer_science",
                    "choices": ["Bubble sort", "Merge sort", "Insertion sort", "Selection sort"],
                    "answer": 1,
                }
            },
            {
                "train": {
                    "question": sealed_inner_q,
                    "subject": "law",
                    "choices": ["Clause A", "Clause B", "Clause C", "Clause D"],
                    "answer": 0,
                }
            },
            {
                "train": {
                    "question": f"Why does {fixed1k_leak_phrase} over long timescales?",
                    "subject": "astronomy",
                    "choices": ["Gravity", "Drag", "Albedo", "Fusion"],
                    "answer": 0,
                }
            },
        ],
    )

    # 2. tau/commonsense_qa (including a v11_val 6-gram collision)
    _write_parquet(
        fixtures / "tau__commonsense_qa" / "data" / "train-00000-of-00001.parquet",
        [
            {
                "id": "csqa_clean_1",
                "question": "Where would someone store frozen vegetables for several months?",
                "question_concept": "freezer",
                "choices": {"label": ["A", "B", "C", "D", "E"], "text": ["oven", "freezer", "sink", "desk", "closet"]},
                "answerKey": "B",
            },
            {
                "id": "csqa_clean_2",
                "question": "What tool does a carpenter swing to drive a nail into timber?",
                "question_concept": "hammer",
                "choices": {"label": ["A", "B", "C", "D", "E"], "text": ["hammer", "whisk", "broom", "comb", "spoon"]},
                "answerKey": "A",
            },
            {
                "id": "csqa_leak_v11",
                "question": f"In lab chemistry, {v11_leak_phrase} during gentle mixing.",
                "question_concept": "alkyne",
                "choices": {"label": ["A", "B", "C", "D", "E"], "text": ["yes", "no", "heat", "salt", "acid"]},
                "answerKey": "A",
            },
        ],
    )

    # 3. qiaojin/PubMedQA
    _write_parquet(
        fixtures / "qiaojin__PubMedQA" / "pqa_artificial" / "train-00000-of-00001.parquet",
        [
            {
                "pubid": "pqa_1",
                "question": "Does regular aerobic exercise improve resting cardiovascular stroke volume?",
                "context": {"contexts": ["Controlled cohorts showed higher left-ventricular end-diastolic volume."]},
                "final_decision": "yes",
            },
            {
                "pubid": "pqa_2",
                "question": "Is single-dose vitamin C sufficient to cure acute bacterial pneumonia?",
                "context": {"contexts": ["Randomized trials showed no eradication of bacterial pathogens."]},
                "final_decision": "no",
            },
            {
                "pubid": "pqa_3",
                "question": "Does dietary magnesium alter bone mineral density in older adults?",
                "context": {"contexts": ["Observational findings remain mixed across heterogeneous subgroups."]},
                "final_decision": "maybe",
            },
        ],
    )

    # 4. openai/gsm8k
    _write_parquet(
        fixtures / "openai__gsm8k" / "main" / "train-00000-of-00001.parquet",
        [
            {
                "question": "Maya packs 6 crates with 14 notebooks per crate. How many notebooks total?",
                "answer": "6 * 14 = 84.\n#### 84",
            },
            {
                "question": "A bakery bakes 120 croissants and sells 45 before noon. How many remain?",
                "answer": "120 - 45 = 75.\n#### 75",
            },
        ],
    )

    # 5. argilla/distilabel-capybara-dpo-7k-binarized
    _write_parquet(
        fixtures / "argilla__distilabel-capybara-dpo-7k-binarized" / "data" / "train-00000-of-00001.parquet",
        [
            {
                "prompt": "Summarize the purpose of write-ahead logging in transactional databases.",
                "chosen": [{"role": "assistant", "content": "WAL records state changes sequentially before page flush for crash durability."}],
                "rejected": [{"role": "assistant", "content": "WAL deletes old rows automatically whenever memory fills."}],
            },
            {
                "prompt": "Explain why TLS uses ephemeral Diffie-Hellman key exchange.",
                "chosen": [{"role": "assistant", "content": "Ephemeral keys provide forward secrecy so past traffic stays safe if the cert key leaks."}],
                "rejected": [{"role": "assistant", "content": "TLS never rotates session secrets across connections."}],
            },
        ],
    )

    # 6. nvidia/HelpSteer2 (.jsonl.gz)
    _write_jsonl(
        fixtures / "nvidia__HelpSteer2" / "train.jsonl.gz",
        [
            {
                "prompt": "Give two tips for writing deterministic unit tests.",
                "response": "Seed PRNGs explicitly and isolate filesystem writes inside temporary directories.",
                "helpfulness": 4,
                "correctness": 4,
            },
            {
                "prompt": "What is the boiling point of water at 1 atm?",
                "response": "Liquid water boils at 100 degrees Celsius under standard atmospheric pressure.",
                "helpfulness": 3,
                "correctness": 4,
            },
        ],
        gzipped=True,
    )

    # 7. vllm-sr/router-signal-suite CLEAR train slices
    router_base = fixtures / "vllm-sr__router-signal-suite" / "text"
    _write_jsonl(
        router_base / "k-qa" / "domain" / "train.jsonl",
        [
            {"id": "rk1", "text": "Compute eigenvalues of a symmetric 3x3 Jacobian matrix.", "label": "math", "source": "k-qa"},
            {"id": "rk2", "text": "Compare contract remedies for anticipatory breach under UCC.", "label": "law", "source": "k-qa"},
        ],
    )
    _write_jsonl(
        router_base / "when2call" / "tool_need" / "train.jsonl",
        [
            {
                "id": "wt1",
                "text": "Check current inventory count for SKU 4092 in warehouse east.",
                "tools": [{"name": "get_inventory", "description": "Fetch live SKU stock."}],
                "label": "yes",
                "source": "when2call",
            },
            {
                "id": "wt2",
                "text": "Define idempotency in REST API design.",
                "tools": [{"name": "get_inventory", "description": "Fetch live SKU stock."}],
                "label": "no",
                "source": "when2call",
            },
        ],
    )
    _write_jsonl(
        router_base / "ragtruth" / "hallucination" / "train.jsonl",
        [
            {
                "id": "rh1",
                "text": "The server responded with HTTP 202 Accepted and queued job 91.",
                "text_pair": "The server queued job 91 and returned HTTP 202.",
                "label": "supported",
                "source": "ragtruth",
            },
        ],
    )

    # 8. Optional Clairic JSONL including blocked licenses, case_id leak, zero-mass, and exact duplicate
    clean_clairic = {
        "id": "clairic_clean_1",
        "license": "Apache-2.0",
        "state": json.dumps({"passage": "Granite cools slowly beneath the crust, forming coarse crystals."}),
        "questions": json.dumps({
            "q": {
                "type": "choice",
                "instructions": "Why does granite form coarse crystals?",
                "criteria": {"a": "Slow subsurface cooling", "b": "Rapid ocean quenching"},
            }
        }),
        "gold": json.dumps({"q": {"choice": "a", "probabilities": {"a": 1.0, "b": 0.0}}}),
        "task_type": "choice",
    }
    clairic_path = tmp_path / "clairic_broad_qa.jsonl"
    _write_jsonl(
        clairic_path,
        [
            clean_clairic,
            # Exact duplicate (same state + questions)
            {**clean_clairic, "id": "clairic_dup_1"},
            # Disallowed licenses (must be dropped)
            {**clean_clairic, "id": "clairic_bad_ccbysa", "license": "CC-BY-SA-4.0", "state": "Unique SA row text."},
            {**clean_clairic, "id": "clairic_bad_nc", "license": "CC-BY-NC-4.0", "state": "Unique NC row text."},
            # Sealed case_id leak (must be dropped by eval_firewall_v1)
            {**clean_clairic, "id": "sealed_eval_case_001", "state": "Benign text with leaked sealed case_id."},
            # Zero-mass gold (must be quarantined)
            {
                **clean_clairic,
                "id": "clairic_zero_mass",
                "state": "Row with all zero probabilities in gold.",
                "gold": json.dumps({"q": {"choice": "a", "probabilities": {"a": 0.0, "b": 0.0}}}),
            },
        ],
    )

    return {
        "bucket_root": bucket_root,
        "firewall": fw_path,
        "fixed1k": fixed1k_path,
        "eval_cal": eval_cal_dir,
        "fixtures": fixtures,
        "clairic": clairic_path,
    }


def test_strict_commercial_clean_license_gate() -> None:
    for ok_lic in ("MIT", "Apache-2.0", "CC-BY-4.0", "BSD-3-Clause"):
        assert bqa.assert_commercial_clean_license(ok_lic) == "commercial_clean"

    rejected = [
        ("CC-BY-SA", False),
        ("CC-BY-SA-4.0", False),
        ("CC-BY-NC", False),
        ("CC-BY-NC-4.0", False),
        ("ODC-BY", False),
        ("Karpo-31B-KD", False),
        ("LMSYS-Chat-1M", False),
        ("unknown", False),
        ("", False),
        (None, False),
        ("MIT", True),
    ]
    for lic, gated in rejected:
        with pytest.raises(ValueError, match="Disallowed license"):
            bqa.assert_commercial_clean_license(lic, gated=gated)


def test_fail_closed_missing_or_empty_firewall(tmp_path: Path) -> None:
    missing_fw = tmp_path / "does_not_exist_eval_firewall_v1.json"
    with pytest.raises(FileNotFoundError, match="eval_firewall_v1.json"):
        bqa.load_fail_closed_firewall(missing_fw)

    empty_hashes_fw = tmp_path / "empty_hashes.json"
    empty_hashes_fw.write_text(json.dumps({"text_hashes": [], "case_ids": ["c1"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="empty index"):
        bqa.load_fail_closed_firewall(empty_hashes_fw)

    empty_cases_fw = tmp_path / "empty_cases.json"
    empty_cases_fw.write_text(json.dumps({"text_hashes": ["h1"], "case_ids": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="empty index"):
        bqa.load_fail_closed_firewall(empty_cases_fw)

    out_dir = tmp_path / "out_fail"
    with pytest.raises(FileNotFoundError):
        bqa.main(
            [
                "--target-rows",
                "16",
                "--allow-small-total",
                "--out-dir",
                str(out_dir),
                "--firewall",
                str(missing_fw),
            ]
        )

    # Enforces production target bounds [80_000, 120_000] unless --allow-small-total is set
    with pytest.raises(SystemExit):
        bqa.main(["--target-rows", "16", "--out-dir", str(out_dir), "--firewall", str(empty_hashes_fw)])


def test_synthetic_end_to_end_build_drops_leaks_and_zero_mass(tmp_path: Path) -> None:
    env = _build_synthetic_env(tmp_path)
    out_dir = env["bucket_root"] / "data_packs" / "commercial_clean_broad_qa_v1"

    rc = bqa.main(
        [
            "--target-rows",
            "32",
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

    parquet_path = out_dir / "commercial_clean_broad_qa_v1.parquet"
    manifest_path = out_dir / "manifest.json"
    receipt_path = out_dir / "eval_firewall_receipt.json"
    assert parquet_path.is_file()
    assert manifest_path.is_file()
    assert receipt_path.is_file()

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["verdict"] == "GO"
    assert receipt["total_violations"] == 0
    assert receipt["six_gram_collisions"] == 0
    assert receipt["firewall_text_hash_count"] >= 2
    assert receipt["firewall_case_id_count"] >= 2

    dropped = receipt["dropped_counts"]
    assert dropped.get("eval_firewall_collision", 0) >= 2
    assert dropped.get("six_gram_collision", 0) >= 2
    assert dropped.get("blocked_license", 0) >= 2
    assert dropped.get("zero_mass_or_incomplete", 0) >= 1
    assert dropped.get("exact_duplicate", 0) >= 1

    # Re-read emitted parquet independently and confirm 0 violations across every row
    rows = pq.read_table(str(parquet_path)).to_pylist()
    assert len(rows) == receipt["rows_emitted"]
    assert len(rows) >= 10
    fw_idx = ef.EvalFirewallIndex.load(env["firewall"])
    audit = ef.audit_training_rows(rows, fw_idx, required_license_tier="commercial_clean")
    assert audit["total_violations"] == 0

    six_fw, _ = bqa.build_eval_six_gram_firewall(
        fixed1k_path=env["fixed1k"],
        eval_cal_dir=env["eval_cal"],
    )
    for row in rows:
        assert row["license_tier"] == "commercial_clean"
        assert row["split"] == "train"
        assert row["license"] in ("MIT", "Apache-2.0", "CC-BY-4.0")
        assert "sealed_eval_case_" not in str(row["id"])
        for frag in bqa._extract_eval_text_fragments(row):
            assert ef.text_fingerprint(frag) not in fw_idx.text_hashes
            hit, _ = six_fw.check_contaminated(frag, dedup_train=False)
            assert not hit, f"Unexpected residual 6-gram overlap in emitted row {row['id']}: {frag}"


def test_manifest_master_pack_and_lean_start_tree_compatibility(tmp_path: Path) -> None:
    env = _build_synthetic_env(tmp_path)
    out_dir = env["bucket_root"] / "data_packs" / "commercial_clean_broad_qa_v1"

    receipt = bqa.build_commercial_clean_broad_qa_pack(
        out_dir=out_dir,
        firewall_path=env["firewall"],
        target_rows=32,
        seed=20261201,
        fixed1k_path=env["fixed1k"],
        eval_cal_dir=env["eval_cal"],
        local_fixtures_dir=env["fixtures"],
        clairic_jsonl=env["clairic"],
        bucket_root=env["bucket_root"],
    )
    assert receipt["verdict"] == "GO"

    manifest_path = out_dir / "manifest.json"
    manifest = load_master_manifest(manifest_path)
    val_report = validate_master_manifest(
        manifest,
        bucket_root=env["bucket_root"],
        check_files_exist=True,
    )
    assert val_report["valid"], f"validate_master_manifest errors: {val_report['errors']}"
    assert val_report["counts"]["commercial_clean_shards"] == 1
    assert val_report["counts"]["train_shards"] == 1
    assert val_report["counts"]["eval_only_shards"] == 0

    rows = pq.read_table(str(out_dir / "commercial_clean_broad_qa_v1.parquet")).to_pylist()
    tok = FastDeterministicTokenizer()
    seen_task_types: set[str] = set()
    for row in rows:
        canon = adapt_row_to_canonical(row, schema_adapter="stage_decision_v1")
        tt = str(canon["task_type"])
        seen_task_types.add(tt)
        assert tt in ("choice", "noul", "score")
        assert len(canon["options"]) >= 2

        tree = pack_row_to_lean_start_tree(row, tok, max_seq_len=4096)
        assert tree.unpadded_len > 0
        assert len(tree.input_ids) == tree.unpadded_len
        assert len(tree.question_spans) == 1
        assert len(tree.option_spans) == 1
        assert len(tree.option_spans[0]) >= 2

    assert {"choice", "noul", "score"}.issubset(seen_task_types)


def test_converter_edge_cases_and_validate_admit_rejections(tmp_path: Path) -> None:
    rng = random.Random(42)
    gsm_spec = next(s for s in bqa.BROAD_QA_SOURCES if s.name == "gsm8k_train")
    row_gsm = bqa.convert_gsm8k_row(
        {"question": "Alice has 12 apples and buys 8 more.", "answer": "12 + 8 = 20\n#### 20"},
        0,
        gsm_spec,
        rng,
    )
    assert row_gsm is not None
    assert row_gsm["license"] == "MIT"
    assert row_gsm["task_type"] in ("choice", "noul")

    # Malformed gsm8k without #### marker returns None
    assert bqa.convert_gsm8k_row({"question": "Missing answer?", "answer": "42"}, 1, gsm_spec, rng) is None

    # HelpSteer2 ordinal bounds: score=5 out of range [0, 4] returns None
    hs_spec = next(s for s in bqa.BROAD_QA_SOURCES if s.name == "helpsteer2")
    assert (
        bqa.convert_helpsteer2_row(
            {"prompt": "p", "response": "r", "helpfulness": 5, "correctness": 4},
            0,
            hs_spec,
            rng,
        )
        is None
    )

    # _validate_admit_row rejects < 2 options even with valid license
    from collections import Counter

    fw_idx = ef.EvalFirewallIndex(
        text_hashes={"dummy_hash"},
        case_ids={"dummy_case"},
    )
    six_fw = SixGramFirewall(n=6, max_eval_df_frac=0.05)
    drops = Counter()
    single_opt_row = {
        "id": "single_opt_1",
        "license": "Apache-2.0",
        "license_tier": "commercial_clean",
        "split": "train",
        "state": "Single option state text.",
        "questions": json.dumps(
            {
                "q": {
                    "type": "choice",
                    "instructions": "Pick one.",
                    "criteria": {"only": "Only choice"},
                }
            }
        ),
        "gold": json.dumps({"q": {"choice": "only", "probabilities": {"only": 1.0}}}),
        "task_type": "choice",
    }
    res = bqa._validate_admit_row(
        single_opt_row,
        fw_idx=fw_idx,
        six_fw=six_fw,
        seen_hashes=set(),
        seen_ids=set(),
        drop_stats=drops,
    )
    assert res is None
    assert drops["lt_2_options"] == 1
