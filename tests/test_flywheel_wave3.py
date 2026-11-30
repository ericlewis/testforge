"""Offline unit tests for OpenAIReasoningGenerator & Wave 3 reasoning-synthesized packs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

try:
    import pyarrow as _pa  # noqa: F401

    _HAS_PYARROW = True
except ImportError:
    _HAS_PYARROW = False

from testforge.distill.decision_teachers import OpenAIDecisionsTeacher, TeacherHTTPError
from testforge.distill.reasoning_generator import (
    BudgetExceededError,
    OpenAIReasoningGenerator,
    generate_contrastive_for_failure_cluster,
)
from testforge.flywheel.wave2_superpack import TaskFirewall
from testforge.flywheel.wave3_reasoning_synth import (
    WAVE3_TASKS,
    build_wave3_reasoning_synth_pack,
    convert_raw_batch_to_candidates,
)


def _mock_wave3_raw_for_task(task_name: str, variant: int = 0) -> dict:
    if task_name == "toolret_retrieval":
        return {
            "episodes": [
                {
                    "query": f"Find an API endpoint to issue partial refunds on settled card charges (v{variant}).",
                    "candidates": [
                        {"tool_name": f"create_partial_refund_{variant}", "documentation": "Refund full or partial settled charge amount.", "is_relevant": True},
                        {"tool_name": f"list_charges_{variant}", "documentation": "Read-only pagination over settled card charges.", "is_relevant": False},
                        {"tool_name": f"void_auth_{variant}", "documentation": "Void an unsettled card authorization before capture.", "is_relevant": False},
                        {"tool_name": f"create_customer_{variant}", "documentation": "Create a billing customer profile.", "is_relevant": False},
                    ],
                }
            ]
        }
    if task_name == "bright_reasoning":
        return {
            "episodes": [
                {
                    "query": f"Two transactions read the same balance simultaneously and enforce an invariant independently, yet together violate it (v{variant}).",
                    "candidates": [
                        {"title": f"Snapshot Isolation Write Skew {variant}", "passage": "Disjoint writes after concurrent consistent reads can violate cross-row invariants under MVCC.", "is_relevant": True},
                        {"title": f"Lock Escalation Deadlock {variant}", "passage": "Balance locking order causes wait-for cycle aborts rather than silent invariant violation.", "is_relevant": False},
                        {"title": f"Dirty Read Cascade {variant}", "passage": "Reading uncommitted balances from aborted writers propagates transient state.", "is_relevant": False},
                    ],
                }
            ]
        }
    if task_name == "sata_multilabel":
        return {
            "episodes": [
                {
                    "paragraph": f"All badge holders may enter Lab A (v{variant}). Contractors require an escort after 18:00. Interns may not enter Server Vault.",
                    "question": f"Which statements hold under the policy (v{variant})?",
                    "options": [
                        {"text": "Contractors need an escort after 18:00.", "is_correct": True},
                        {"text": "Interns have unrestricted Server Vault access.", "is_correct": False},
                        {"text": "Badge holders are permitted in Lab A.", "is_correct": True},
                    ],
                }
            ]
        }
    if task_name == "bbh_reasoning":
        if variant == 0:
            return {
                "episodes": [
                    {
                        "archetype": "logical_deduction",
                        "question_prompt": "Alice arrived before Bob, and Carol arrived last. Who arrived first?",
                        "options": [
                            {"key": "(A)", "text": "Alice"},
                            {"key": "(B)", "text": "Bob"},
                            {"key": "(C)", "text": "Carol"},
                        ],
                        "verification_proof": "Order is Alice, Bob, Carol.",
                        "correct_key": "(A)",
                    }
                ]
            }
        return {
            "episodes": [
                {
                    "archetype": "boolean_expressions",
                    "question_prompt": f"Evaluate (True and (not False)) (v{variant}).",
                    "options": [{"key": "True", "text": "True"}, {"key": "False", "text": "False"}],
                    "verification_proof": "not False is True, True and True is True.",
                    "correct_key": "True",
                }
            ]
        }
    if task_name == "phishnchips_pairs":
        return {
            "pairs": [
                {
                    "scenario": f"SSO reset {variant}",
                    "phishing_email": {
                        "sender": "IT Helpdesk",
                        "from_addr": "support@okta-security-verify.com",
                        "subject": f"Urgent SSO password reset needed ({variant})",
                        "body": "Reset your corporate SSO credentials on our external verification portal.",
                        "link_display_text": "Verify SSO Now",
                        "link_url": "https://login-corp-verify.ru/sso",
                    },
                    "legitimate_email": {
                        "sender": "Internal Security",
                        "from_addr": "security@acme-corp.internal",
                        "subject": f"Scheduled certificate rotation notice ({variant})",
                        "body": "Please visit the standard internal portal to acknowledge the upcoming rotation.",
                        "link_display_text": "Open Internal Security Portal",
                        "link_url": "https://security.acme-corp.internal/certs",
                    },
                }
            ]
        }
    if task_name == "nli4ct_clinical":
        return {
            "episodes": [
                {
                    "primary_trial": {
                        "id": f"NCT000{variant}1",
                        "section": "Eligibility Criteria",
                        "text": f"Patients aged 18 to 65 years with eGFR >= 60 mL/min are eligible (v{variant}).",
                    },
                    "has_secondary_trial": False,
                    "secondary_trial": {"id": "", "section": "", "text": ""},
                    "statement": "Patients younger than 18 years are eligible for enrollment.",
                    "label": "Contradiction",
                }
            ]
        }
    raise AssertionError(task_name)


class Wave3ReasoningSynthTests(unittest.TestCase):
    def test_reasoning_generator_payload_retries_budget_and_contrastive(self) -> None:
        seen_payloads = []
        calls = {"n": 0}

        def fake_post(url, headers, payload, timeout):
            calls["n"] += 1
            seen_payloads.append(payload)
            if calls["n"] == 1:
                raise TeacherHTTPError(429, "Rate limited")
            resp_json = {
                "pairs": [
                    {
                        "scenario_summary": "Duplicate refund boundary",
                        "positive_state_json": '{"duplicate":true}',
                        "positive_gold_label": "yes",
                        "negative_state_json": '{"duplicate":false}',
                        "negative_gold_label": "no",
                        "contrastive_pivot": "duplicate charge flag",
                    }
                ]
            }
            return 200, {
                "id": "resp_1",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": json.dumps(resp_json)}],
                    }
                ],
                "usage": {
                    "input_tokens": 1000,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 10000,  # ~ $0.1525 at gpt-5.4 ceiling rates
                    "output_tokens_details": {"reasoning_tokens": 2000},
                },
            }

        gen = OpenAIReasoningGenerator(
            api_key="test-key",
            model="gpt-5.4",
            reasoning_effort="low",
            max_retries=2,
            max_cost_usd=0.05,
            http_post_fn=fake_post,
        )
        try:
            out = generate_contrastive_for_failure_cluster(
                gen,
                workflow_name="repair_triage",
                failure_description="Missed duplicate billing detection",
                question_schema={"type": "noul"},
                num_pairs=1,
            )
            self.assertEqual(len(out["pairs"]), 1)
            self.assertEqual(calls["n"], 2)  # retried 429 cleanly
            p = seen_payloads[-1]
            self.assertEqual(p["model"], "gpt-5.4")
            self.assertEqual(p["reasoning"], {"effort": "low"})
            self.assertEqual(p["text"]["format"]["type"], "json_schema")
            self.assertTrue(p["text"]["format"]["strict"])

            # Cumulative cost (~$0.1525) exceeded $0.05 -> next call must hard-stop!
            with self.assertRaises(BudgetExceededError):
                gen.generate_structured_sync(
                    "sys",
                    "usr",
                    "test_schema",
                    {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "additionalProperties": False},
                )
        finally:
            gen.close()

    def test_wave3_converters_firewall_and_agreement_gate_roundtrip(self) -> None:
        # 1. Verify all 6 converters + firewall blocking + counterfactual pair family sharing
        fw = TaskFirewall(n=6)
        blocked_ep = _mock_wave3_raw_for_task("bbh_reasoning", variant=0)
        fw.add(blocked_ep["episodes"][0]["question_prompt"])
        c_blocked, st_blocked = convert_raw_batch_to_candidates(
            task_name="bbh_reasoning",
            raw_obj=blocked_ep,
            batch_idx=0,
            split_role="train",
            firewall=fw,
            seen_hashes=set(),
        )
        self.assertEqual(len(c_blocked), 0)
        self.assertEqual(st_blocked["blocked_firewall_or_dup"], 1)

        seen = set()
        for t in WAVE3_TASKS:
            raw = _mock_wave3_raw_for_task(t, variant=1)
            cands, _ = convert_raw_batch_to_candidates(
                task_name=t,
                raw_obj=raw,
                batch_idx=0,
                split_role="train",
                firewall=fw,
                seen_hashes=seen,
            )
            self.assertGreaterEqual(len(cands), 1, f"Empty conversion for {t}")
            if t == "phishnchips_pairs":
                self.assertEqual(len(cands), 2)
                self.assertEqual(cands[0].family_id, cands[1].family_id)
                self.assertEqual(len(cands[0].items), 4)

        if not _HAS_PYARROW:
            return

        from testforge.training.train_from_scratch import load_tern_parquet_examples

        # 2. Full pack build with agreement gate + disagreement/refusal quarantine + parquet round-trip
        import threading

        gen_lock = threading.Lock()
        gen_idx = {"i": 0}
        sata_refusal_variant: list[int] = []

        def fake_gen_post(url, headers, payload, timeout):
            # Pick task deterministically from schema name
            sname = payload["text"]["format"]["name"]
            map_name = {
                "wave3_toolret": "toolret_retrieval",
                "wave3_bright": "bright_reasoning",
                "wave3_sata": "sata_multilabel",
                "wave3_bbh": "bbh_reasoning",
                "wave3_phish_pairs": "phishnchips_pairs",
                "wave3_nli4ct": "nli4ct_clinical",
            }[sname]
            with gen_lock:
                v = gen_idx["i"]
                gen_idx["i"] += 1
                if map_name == "sata_multilabel" and not sata_refusal_variant:
                    sata_refusal_variant.append(v + 1)
            obj = _mock_wave3_raw_for_task(map_name, variant=v + 1)
            if map_name == "phishnchips_pairs":
                o2 = _mock_wave3_raw_for_task(map_name, variant=v + 100)
                obj = {"pairs": obj["pairs"] + o2["pairs"]}
            return 200, {
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(obj)}]}],
                "usage": {"input_tokens": 120, "output_tokens": 80},
            }

        def fake_teacher_post(url, headers, payload, timeout):
            answers = []
            for idx_q, q in enumerate(payload["questions"]):
                qname = q["name"]
                qtype = q["type"]
                if qtype == "predicate":
                    # Phishing vs legit from body/from
                    s_txt = json.dumps(payload["input"])
                    is_ph = "login-corp-verify.ru" in s_txt
                    answers.append({"type": "predicate", "name": qname, "probability": 0.91 if is_ph else 0.08})
                else:
                    # Force 1 controlled disagreement on BRIGHT doc_1 and 1 refusal on SATA option_2 to test quarantine!
                    s_txt = json.dumps(payload["input"]) + " " + q.get("instructions", "")
                    if qname == "doc_1" and "Lock Escalation Deadlock" in q.get("instructions", ""):
                        # Generator marked is_relevant=False ("no"), teacher deliberately predicts "yes" -> mismatch!
                        answers.append(
                            {
                                "type": "choice",
                                "name": qname,
                                "probabilities": [{"value": "yes", "probability": 0.85}, {"value": "no", "probability": 0.15}],
                            }
                        )
                        continue
                    ref_v = sata_refusal_variant[0] if sata_refusal_variant else 3
                    if qname == "option_2" and f"Lab A (v{ref_v})" in s_txt:
                        answers.append({"type": "refusal", "name": qname})
                        continue
                    choices = [c["value"] for c in q["choices"]]
                    # Align with mock gold answers
                    gold_val = choices[0]
                    if qname == "verdict" or qname == "verdict_alt_minimal":
                        gold_val = "phishing" if "login-corp-verify.ru" in s_txt else "legitimate"
                    elif qname == "verdict_alt_click":
                        gold_val = "do_not_click" if "login-corp-verify.ru" in s_txt else "click"
                    elif qname == "answer":
                        gold_val = "Contradiction"
                    elif qname.startswith("option_"):
                        gold_val = "yes" if ("escort" in q["instructions"] or "Lab A" in q["instructions"]) else "no"
                    elif qname.startswith("doc_"):
                        gold_val = "yes" if ("partial_refund" in q["instructions"] or "Write Skew" in q["instructions"]) else "no"
                    elif choices == ["(A)", "(B)", "(C)"]:
                        gold_val = "(A)"
                    elif "True" in choices:
                        # Force non-CoT teacher wrong on v10 BBH to verify exempt anchoring keeps verifier-approved BBH!
                        gold_val = "False" if "v10)" in s_txt else "True"
                    probs_list = [
                        {"value": c, "probability": 0.88 if c == gold_val else round(0.12 / max(1, len(choices) - 1), 6)}
                        for c in choices
                    ]
                    answers.append({"type": "choice", "name": qname, "probabilities": probs_list})
            return 200, {"model": "gpt-6-luna", "answers": answers, "usage": {"input_tokens": 60}}

        def fake_bbh_verifier_post(url, headers, payload, timeout):
            # Last message has JSON {"problems": [...]}
            probs_req = json.loads(payload["input"][1]["content"])["problems"]
            ans = []
            for p_idx, item in enumerate(probs_req):
                # Reject the very first BBH problem to verify stage="reasoning_verifier" quarantine
                if p_idx == 0 and "b0:e0" in item["id"]:
                    ans.append({"id": item["id"], "chosen_key": "False"})
                else:
                    ans.append({"id": item["id"], "chosen_key": "True"})
            return 200, {
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps({"answers": ans})}]}],
                "usage": {"input_tokens": 50, "output_tokens": 30},
            }

        from testforge.flywheel import turn_runner as tr

        orig_resolve = tr._resolve_teacher_pair

        def fake_resolve(*args, **kwargs):
            return OpenAIDecisionsTeacher(api_key="t", http_post_fn=fake_teacher_post), None, 0.0

        tr._resolve_teacher_pair = fake_resolve
        try:
            with tempfile.TemporaryDirectory() as tmp:
                gen = OpenAIReasoningGenerator(api_key="t", http_post_fn=fake_gen_post, max_cost_usd=5.0)
                ver = OpenAIReasoningGenerator(api_key="t", model="gpt-6-sol", http_post_fn=fake_bbh_verifier_post, max_cost_usd=2.0)
                try:
                    manifest = build_wave3_reasoning_synth_pack(
                        tasks=WAVE3_TASKS,
                        episodes_per_task={t: 14 for t in WAVE3_TASKS},
                        generator=gen,
                        bbh_verifier=ver,
                        teacher_mode="openai",
                        require_teacher_agreement=True,
                        out_dir=Path(tmp) / "wave3_out",
                        verbose=False,
                    )
                finally:
                    gen.close()
                    ver.close()

                tstats = manifest["teacher_stats"]
                bstats = manifest["bbh_verifier_stats"]
                self.assertEqual(bstats["bbh_quarantined_disagree"], 1)
                self.assertGreater(bstats["bbh_verified_agree"], 0)
                self.assertGreater(tstats["quarantined_disagreements"], 0)
                self.assertGreater(tstats["quarantined_refusal_or_error"], 0)
                dis_log = Path(tmp) / "wave3_out" / "quarantined_disagreements.jsonl"
                self.assertTrue(dis_log.is_file())
                stages = {json.loads(l).get("stage") for l in dis_log.read_text().splitlines() if l.strip()}
                self.assertEqual(stages, {"reasoning_verifier", "decision_teacher"})

                import pyarrow.parquet as pq

                tr_p = Path(tmp) / "wave3_out" / "wave3_train.parquet"
                va_p = Path(tmp) / "wave3_out" / "wave3_val.parquet"
                tr_exs, tr_st = load_tern_parquet_examples([tr_p], render_format="lean_start")
                va_exs, va_st = load_tern_parquet_examples([va_p], render_format="lean_start")
                self.assertEqual(tr_st["quarantined_questions"], 0)
                self.assertEqual(va_st["quarantined_questions"], 0)
                self.assertGreater(len(tr_exs), 0)
                self.assertGreater(len(va_exs), 0)

                tr_fams = set(str(x) for x in pq.read_table(str(tr_p), columns=["source_family"])["source_family"].to_pylist())
                va_fams = set(str(x) for x in pq.read_table(str(va_p), columns=["source_family"])["source_family"].to_pylist())
                self.assertEqual(len(tr_fams & va_fams), 0)
        finally:
            tr._resolve_teacher_pair = orig_resolve


if __name__ == "__main__":
    unittest.main()
