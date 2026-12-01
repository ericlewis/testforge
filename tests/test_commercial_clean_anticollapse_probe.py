"""Unit tests for Track 3B paired A/B commercial-clean anti-collapse Spark probe."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

try:
    import pytest
except ImportError:  # pragma: no cover
    class _PytestStub:
        class mark:
            @staticmethod
            def skipif(cond, reason=""):
                def _dec(fn):
                    return fn
                return _dec
    pytest = _PytestStub()  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import probe_commercial_clean_anticollapse_spark as probe  # noqa: E402
from testforge.eval.pretrain_proxy_suite import audit_candidate_mixture  # noqa: E402


def test_arm_a_fails_and_arm_b_passes_mixture_audit(tmp_path: Path):
    arm_a_mix, arm_b_mix = probe.build_arm_mixture_specs()
    audit_a = audit_candidate_mixture(arm_a_mix)
    audit_b = audit_candidate_mixture(arm_b_mix)
    assert audit_a["passed"] is False
    assert "narrow_template_collapse" in audit_a["failure_modes"]
    assert audit_b["passed"] is True
    assert audit_b["broad_core_weight"] == 0.72


def test_load_paired_arm_datasets_twotier_composition(tmp_path: Path):
    bucket = tmp_path / "bucket"
    (bucket / "stage3_ready").mkdir(parents=True)
    (bucket / "data_packs" / "entity_other_v1").mkdir(parents=True)
    broad_dir = bucket / "data_packs" / "commercial_clean_broad_qa_v1"
    broad_dir.mkdir(parents=True)

    # Create tiny synthetic JSONL shards in entity_other_v1 + broad_qa_v1
    ent_row = {
        "id": "ent_0",
        "state": json.dumps({"note": "Customer unit passed"}),
        "questions": json.dumps({"q": {"type": "choice", "instructions": "Which?", "criteria": {"a": "A", "b": "B"}}}),
        "gold": json.dumps({"q": {"choice": "a"}}),
        "license": "MIT",
    }
    (bucket / "data_packs" / "entity_other_v1" / "train.jsonl").write_text(
        json.dumps(ent_row) + "\n", encoding="utf-8"
    )
    broad_row = {
        "id": "mmlu_0",
        "source": "cais/mmlu",
        "state": json.dumps({"question": "What is 2+2?"}),
        "questions": json.dumps({"q": {"type": "choice", "instructions": "Solve.", "criteria": {"4": "four", "5": "five"}}}),
        "gold": json.dumps({"q": {"choice": "4"}}),
        "license": "MIT",
    }
    (broad_dir / "broad_qa_0.jsonl").write_text(
        "\n".join(json.dumps({**broad_row, "id": f"mmlu_{i}"}) for i in range(40)) + "\n",
        encoding="utf-8",
    )

    arm_a, arm_b, stats = probe.load_paired_arm_datasets(bucket, broad_dir, arm_rows_cap=40, seed=7)
    assert len(arm_a) == 40
    assert len(arm_b) == 40
    assert 0.65 <= stats["arm_b_tier1_broad_frac"] <= 0.75
    assert any("mmlu" in r["id"] for r in arm_b)
    assert all("mmlu" not in r["id"] for r in arm_a)


def test_local_verify_cli_smoke():
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "probe_commercial_clean_anticollapse_spark.py"), "--mode", "local-verify"],
        cwd=str(REPO_ROOT),
        env={"PYTHONPATH": str(REPO_ROOT / "src"), "HOME": str(Path.home()), "PATH": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["expected_gate"]["arm_a_rejected"] is True
    assert payload["expected_gate"]["arm_b_passed"] is True


@pytest.mark.skipif(torch is None, reason="PyTorch required for tiny synthetic train+eval probe test")
def test_tiny_herb_foundation_paired_train_and_eval():
    from testforge.modeling.herb_foundation import HerbFoundationConfig, HerbFoundationForDecisions

    class _ToyTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [20 + (abs(hash(w)) % 100) for w in str(text).split()[:24]] or [20]

    cfg = HerbFoundationConfig(
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=256,
        head_width=32,
        sab_heads=2,
        sab_ffn=64,
        scalar_mix_stride=1,
    )
    model = HerbFoundationForDecisions(cfg)
    tok = _ToyTok()
    canon_rows = [
        {
            "id": f"r_{i}",
            "task_type": "choice",
            "state": {"fact": f"item {i}"},
            "question": "Pick",
            "options": [{"id": "a", "label": "a", "description": "opt a"}, {"id": "b", "label": "b", "description": "opt b"}],
            "gold": {"probabilities": [1.0, 0.0] if i % 2 == 0 else [0.0, 1.0]},
        }
        for i in range(6)
    ]
    res = probe.train_probe_arm(
        "toy_arm",
        model,
        tok,
        canon_rows,
        warmup_steps=1,
        full_steps=2,
        batch_size=2,
        device=torch.device("cpu"),
    )
    assert res["full_steps"] == 2
    assert res["stage2_loss_end"] is not None

    di_rows = [
        {
            "_evaluation": {"run_id": "27:0", "catalog_id": 27},
            "state": {"q": "2+2"},
            "questions": {"q": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}}},
            "expected": {"q": {"label": "a"}},
        }
    ]
    ent_cases = [
        {"id": "e0", "pair_id": "p0", "options": ("a", "b", "other"), "criteria": {"a": "A", "b": "B", "other": "O"}, "gold_label": "a", "state": {"x": 1}, "instructions": "Pick"}
    ]
    from testforge.flywheel.negation_noul_pack import generate_negation_noul_eval_suite

    neg_rows = generate_negation_noul_eval_suite(n_families_per_spec=1, seed=1)[:10]
    ev = probe.evaluate_model_on_anticollapse_suite(
        model, tok, di_rows=di_rows, entity_cases=ent_cases, negation_rows=neg_rows, device=torch.device("cpu")
    )
    assert "di_fixed1k" in ev and "entity_other" in ev and "negation" in ev
