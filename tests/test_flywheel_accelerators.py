"""Unit tests for all 4 Flywheel accelerators (active miner, joint packing, task-vector merge, escalating router)."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import pyarrow as _pa  # noqa: F401

    _HAS_PYARROW = True
except ImportError:
    _HAS_PYARROW = False

try:
    import safetensors as _st  # noqa: F401

    _HAS_SAFETENSORS = True
except ImportError:
    _HAS_SAFETENSORS = False

try:
    import torch as _torch  # noqa: F401

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

from testforge.box.engines import EscalatingDecisionEngine
from testforge.box.workflows import WorkflowQuestionSpec
from testforge.core.types import DecisionQuestion, OptionSpec
from testforge.distill.decision_teachers import OpenAIDecisionsTeacher
from testforge.flywheel.active_miner import (
    compute_mining_priority,
    rescore_hard_rows_async,
    select_mined_with_replay,
    write_mined_parquet_pack,
)
from testforge.flywheel.turn_runner import build_calibration_3k
from testforge.training.task_vector_merge import (
    merge_task_vectors_on_disk,
    merge_tensor_dicts_fp64,
)
from testforge.training.train_from_scratch import (
    parse_tern_parquet_row,
    pretokenize_examples,
)


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1 + (sum(ord(c) for c in tok) % 500) for tok in str(text).split()] or [1]


class _FixedLocalEngine:
    release_id = "local-150m"
    backend_kind = "dummy_local"

    def __init__(self, probs_by_qid: dict[str, list[float]]):
        self.probs_by_qid = probs_by_qid

    def predict_workflow(self, *, state, state_text, questions, drop_label_names=False, grouped_mode=True):
        return {q.qid: {"probs": list(self.probs_by_qid[q.qid])} for q in questions}


class FlywheelAcceleratorsTests(unittest.TestCase):
    def test_active_miner_priority_replay_and_rescore_skips_soft(self) -> None:
        # Confident wrong error should outrank mild low-prob uncertainty
        p_g1, cw1, w1, h1, pr1 = compute_mining_priority([1.0, 0.0], [0.10, 0.90])
        p_g2, cw2, w2, h2, pr2 = compute_mining_priority([0.90, 0.10], [0.45, 0.55])
        p_g3, cw3, w3, h3, pr3 = compute_mining_priority([1.0, 0.0], [0.85, 0.15])
        self.assertTrue(h1 and w1)
        self.assertFalse(h2)
        self.assertTrue(h3 and not w3)
        self.assertGreater(pr1, pr2)

        q1 = DecisionQuestion("q", "choice", "Pick A or B", [OptionSpec("A", "A"), OptionSpec("B", "B")], [1.0, 0.0])
        q2 = DecisionQuestion("q", "choice", "Pick A or B", [OptionSpec("A", "A"), OptionSpec("B", "B")], [0.8, 0.2])
        rows = [
            {"row_id": "hard_wrong", "source_family": "f0", "source": "srcA/1", "state": "s0", "question": q1, "target_probs": [1.0, 0.0], "p_gold": 0.1, "argmax_wrong": True, "is_hard_label": True, "priority_score": pr1},
            {"row_id": "soft_uncertain", "source_family": "f1", "source": "srcA/2", "state": "s1", "question": q2, "target_probs": [0.8, 0.2], "p_gold": 0.45, "argmax_wrong": True, "is_hard_label": False, "priority_score": pr2},
            {"row_id": "easy_a", "source_family": "f2", "source": "srcA/3", "state": "s2", "question": q1, "target_probs": [1.0, 0.0], "p_gold": 0.92, "argmax_wrong": False, "is_hard_label": True, "priority_score": 0.08},
            {"row_id": "easy_b", "source_family": "f3", "source": "srcB/1", "state": "s3", "question": q1, "target_probs": [1.0, 0.0], "p_gold": 0.88, "argmax_wrong": False, "is_hard_label": True, "priority_score": 0.12},
            {"row_id": "hard_refuse", "source_family": "f4", "source": "srcB/2", "state": "s4", "question": q1, "target_probs": [1.0, 0.0], "p_gold": 0.20, "argmax_wrong": True, "is_hard_label": True, "priority_score": 2.0},
        ]
        sel, mstats = select_mined_with_replay(rows, max_hard_rows=3, low_prob_threshold=0.55, replay_frac=0.25, seed=7)
        self.assertEqual(mstats["selected_hard"], 3)
        self.assertGreaterEqual(mstats["selected_replay"], 1)

        seen_requests = []

        def fake_post(url, headers, payload, timeout):
            seen_requests.append(payload)
            if payload["input"] == "s4":
                return 200, {"model": "gpt-6-luna", "answers": [{"type": "refusal", "name": "q"}], "usage": {"input_tokens": 20}}
            return 200, {
                "model": "gpt-6-luna",
                "answers": [
                    {
                        "type": "choice",
                        "name": "q",
                        "probabilities": [{"value": "A", "probability": 0.82}, {"value": "B", "probability": 0.18}],
                    }
                ],
                "usage": {"input_tokens": 50},
            }

        oa = OpenAIDecisionsTeacher(api_key="test", http_post_fn=fake_post)
        prows, rstats = asyncio.run(rescore_hard_rows_async(sel, primary=oa))
        # Must NOT send already-soft row ("s1") to the teacher
        self.assertNotIn("s1", [r["input"] for r in seen_requests])
        self.assertEqual(rstats["already_soft_passed_through"], 1)
        self.assertEqual(rstats["quarantined"], 1)

        if _HAS_PYARROW:
            with tempfile.TemporaryDirectory() as tmp:
                manifest = write_mined_parquet_pack(prows, out_dir=tmp, mining_stats=mstats, rescore_stats=rstats)
                self.assertEqual(manifest["rows"], len(prows))

    def test_task_vector_merge_fp64_and_sign_consensus(self) -> None:
        parent = {"w": np.array([1.0, 2.0, -1.0, 4.0], dtype=np.float32), "idx": np.array([1, 2], dtype=np.int64)}
        arm_a = {"w": np.array([2.0, 4.0, -3.0, 5.0], dtype=np.float32), "idx": np.array([1, 2], dtype=np.int64)}
        arm_b = {"w": np.array([3.0, 1.0, -5.0, 2.0], dtype=np.float32), "idx": np.array([1, 2], dtype=np.int64)}
        # deltas: a=[+1, +2, -2, +1], b=[+2, -1, -4, -2]
        merged, st = merge_tensor_dicts_fp64(parent, [arm_a, arm_b], [0.5, 0.5])
        expected = np.array([1 + 0.5 * 1 + 0.5 * 2, 2 + 0.5 * 2 - 0.5 * 1, -1 - 1 - 2, 4 + 0.5 - 1.0], dtype=np.float32)
        np.testing.assert_allclose(merged["w"], expected, rtol=1e-6)
        self.assertEqual(merged["idx"].dtype, np.int64)
        self.assertEqual(st["merged_keys"], 1)

        # Sign consensus with opposite signs on element 1 & 3 (|a|>0.5, |b|<a on idx 1: consensus positive; idx 3: 0.5-1.0=-0.5 negative)
        merged_ties, _ = merge_tensor_dicts_fp64(parent, [arm_a, arm_b], [0.5, 0.5], trim_density=0.5, sign_consensus=True)
        self.assertTrue(np.all(np.isfinite(merged_ties["w"])))

        if _HAS_SAFETENSORS:
            from safetensors.numpy import load_file, save_file

            with tempfile.TemporaryDirectory() as tmp:
                tdir = Path(tmp)
                for name, val in (("parent", parent["w"]), ("arm_a", arm_a["w"]), ("arm_b", arm_b["w"])):
                    d = tdir / name
                    d.mkdir()
                    save_file({"backbone.w": val}, str(d / "model.safetensors"))
                    save_file({"head.s": np.array([float(len(name))], dtype=np.float32)}, str(d / "joint_head.safetensors"))
                    if name == "parent":
                        (d / "encoder_decision.py").write_text("# loader\n", encoding="utf-8")
                m = merge_task_vectors_on_disk(
                    parent_dir=tdir / "parent",
                    arm_dirs=[tdir / "arm_a", tdir / "arm_b"],
                    weights=[0.5, 0.5],
                    out_dir=tdir / "out",
                )
                self.assertEqual(m["total_tensors"], 2)
                self.assertTrue((tdir / "out" / "encoder_decision.py").is_file())
                out_w = load_file(str(tdir / "out" / "model.safetensors"))["backbone.w"]
                np.testing.assert_allclose(out_w, expected, rtol=1e-6)

    def test_joint_multi_question_state_packing(self) -> None:
        tok = _DummyTokenizer()
        long_state = " ".join(f"clause_{i}" for i in range(45))
        examples = [
            {
                "row_id": f"r:{k}",
                "source_family": "fam0",
                "state_text": long_state,
                "question": DecisionQuestion(f"q{k}", "choice", f"Question {k} prompt?", [OptionSpec("A", "A", "yes"), OptionSpec("B", "B", "no")], [0.8, 0.2]),
            }
            for k in range(3)
        ]
        unpacked, vis_unp = pretokenize_examples(examples, tok, max_seq_len=256, render_format="lean_start", pack_shared_state=False)
        packed, vis_pk = pretokenize_examples(examples, tok, max_seq_len=256, render_format="lean_start", pack_shared_state=True)
        self.assertEqual(len(unpacked), 3)
        self.assertEqual(len(packed), 1)
        self.assertEqual(vis_pk["unpacked_questions"], 3)
        self.assertGreater(vis_pk["token_savings_frac"], 0.40)
        self.assertEqual(len(packed[0].resolved_q_types), 3)

        if _HAS_TORCH:
            import torch
            import torch.nn as nn

            from testforge.core.types import DecisionConfig
            from testforge.modeling.decision_model import TypedDecisionModel
            from testforge.training.train_from_scratch import collate_tree_batch

            batch = collate_tree_batch(packed, local_window_radius=128, attention_mode="tree", device=torch.device("cpu"))
            self.assertEqual(tuple(batch["input_ids"].shape)[0], 1)
            self.assertEqual(tuple(batch["targets"].shape)[0], 3)
            self.assertEqual(batch["q_seq_index"].tolist(), [0, 0, 0])

            class _MockConfig:
                model_type = "modernbert"
                hidden_size = 32
                num_hidden_layers = 2
                max_position_embeddings = 512

            class _MockOutput:
                def __init__(self, last_hidden_state: torch.Tensor) -> None:
                    self.last_hidden_state = last_hidden_state
                    self.hidden_states = None

            class _MockBackbone(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.config = _MockConfig()
                    self.emb = nn.Embedding(600, 32)
                    self.pos_emb = nn.Embedding(256, 32)
                    self.proj = nn.Linear(32, 32)

                def forward(self, input_ids, position_ids=None, attention_mask=None, **kwargs):
                    x = self.emb(input_ids.clamp(0, 599)) + self.pos_emb(position_ids.clamp(0, 255))
                    attn = attention_mask[:, 0].float()
                    attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1.0)
                    mixed = torch.bmm(attn, self.proj(x))
                    return _MockOutput(mixed)

            torch.manual_seed(11)
            cfg = DecisionConfig(backbone_id="mock", model_type="modernbert", sequence="tree", head_type="cosine", head_width=24)
            dm = TypedDecisionModel(_MockBackbone(), cfg)
            logits = dm.forward_tree_batch(batch, use_bf16_autocast=False)
            self.assertEqual(tuple(logits.shape), (3, 2))
            self.assertTrue(bool(torch.isfinite(logits).all()))
            logits.sum().backward()
            grad_params = [p for p in dm.parameters() if p.grad is not None]
            self.assertGreater(len(grad_params), 0)
            for param in grad_params:
                self.assertTrue(bool(torch.isfinite(param.grad).all()))

    def test_escalating_decision_engine_and_zero_mass_fallback(self) -> None:
        local = _FixedLocalEngine({"confident_q": [0.92, 0.08], "uncertain_q": [0.53, 0.47], "refused_q": [0.51, 0.49]})
        teacher_calls = []

        def fake_post(url, headers, payload, timeout):
            teacher_calls.append([q["name"] for q in payload["questions"]])
            answers = []
            for q in payload["questions"]:
                if q["name"] == "refused_q":
                    answers.append({"type": "refusal", "name": "refused_q"})
                else:
                    answers.append({"type": "predicate", "name": q["name"], "probability": 0.12})
            return 200, {"model": "gpt-6-luna", "answers": answers, "usage": {"input_tokens": 80}}

        teacher = OpenAIDecisionsTeacher(api_key="test", http_post_fn=fake_post)
        with tempfile.TemporaryDirectory() as tmp:
            log_p = Path(tmp) / "escalations.jsonl"
            eng = EscalatingDecisionEngine(
                "tern-hybrid",
                local,
                teacher,
                confidence_threshold=0.70,
                margin_threshold=0.25,
                escalation_log_path=log_p,
            )
            qs = [
                WorkflowQuestionSpec("confident_q", "noul", "Is it billed?", "audited_fact", [OptionSpec("no", "no"), OptionSpec("yes", "yes")]),
                WorkflowQuestionSpec("uncertain_q", "noul", "Ambiguous edge?", "audited_fact", [OptionSpec("no", "no"), OptionSpec("yes", "yes")]),
                WorkflowQuestionSpec("refused_q", "noul", "Blocked query?", "audited_fact", [OptionSpec("no", "no"), OptionSpec("yes", "yes")]),
            ]
            out = eng.predict_workflow(state={"msg": "hello"}, state_text="msg: hello", questions=qs)
            teacher.close()

            self.assertEqual(teacher_calls, [["uncertain_q", "refused_q"]])
            self.assertFalse(out["confident_q"]["escalated"])
            self.assertEqual(out["confident_q"]["probs"], [0.92, 0.08])
            self.assertTrue(out["uncertain_q"]["escalated"])
            self.assertAlmostEqual(out["uncertain_q"]["probs"][1], 0.12, places=6)
            # Refusal falls back cleanly to local prediction without uniform corruption
            self.assertTrue(out["refused_q"]["teacher_quarantined"])
            self.assertEqual(out["refused_q"]["probs"], [0.51, 0.49])
            stats = eng.get_stats()
            self.assertEqual(stats["total_questions"], 3)
            self.assertEqual(stats["local_handled"], 1)
            self.assertEqual(stats["escalated_count"], 2)
            self.assertEqual(stats["teacher_failures"], 1)
            logged = [json.loads(l) for l in log_p.read_text().splitlines() if l.strip()]
            self.assertEqual(len(logged), 1)
            self.assertEqual(logged[0]["qid"], "uncertain_q")

    @unittest.skipUnless(_HAS_PYARROW, "pyarrow not installed in local environment")
    def test_cal3k_builder_blocks_train_families(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "flywheel_turn002a_arts"
            tdir.mkdir(parents=True)
            pq.write_table(
                pa.table({"source_family": ["shared_leaked_fam"]}),
                str(tdir / "arts_train.parquet"),
            )
            q_json = json.dumps({"q": {"type": "choice", "instructions": "Pick", "criteria": {"A": "a", "B": "b"}}})
            g_json = json.dumps({"q": {"probabilities": {"A": 1.0, "B": 0.0}}})
            pq.write_table(
                pa.table(
                    {
                        "id": ["v0", "v1", "v2"],
                        "source_family": ["shared_leaked_fam", "clean_val_1", "clean_val_2"],
                        "source": ["test/s", "test/s", "test/s"],
                        "workflow": ["w", "w", "w"],
                        "state": ['{"x":0}', '{"x":1}', '{"x":2}'],
                        "questions": [q_json, q_json, q_json],
                        "gold": [g_json, g_json, g_json],
                    }
                ),
                str(tdir / "arts_val.parquet"),
            )
            # Inject mock via monkeypatch-style environment by testing parse & family filter directly
            from testforge.flywheel import turn_runner as tr

            orig_resolve = tr._resolve_teacher_pair

            def fake_resolve(*args, **kwargs):
                def _fp(url, headers, payload, timeout):
                    return 200, {
                        "model": "gpt-6-luna",
                        "answers": [{"type": "choice", "name": "q", "probabilities": [{"value": "A", "probability": 0.9}, {"value": "B", "probability": 0.1}]}],
                        "usage": {"input_tokens": 30},
                    }
                return OpenAIDecisionsTeacher(api_key="t", http_post_fn=_fp), None, 0.0

            tr._resolve_teacher_pair = fake_resolve
            try:
                m = build_calibration_3k(
                    val_parquets=[tdir / "arts_val.parquet"],
                    out_dir=Path(tmp) / "cal_out",
                    target_rows=10,
                    verbose=False,
                )
            finally:
                tr._resolve_teacher_pair = orig_resolve

            self.assertEqual(m["blocked_train_family_overlap"], 1)
            self.assertEqual(m["rows"], 2)


if __name__ == "__main__":
    unittest.main()
