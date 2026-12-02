from __future__ import annotations

from scripts.bench_diagnostic2_1q_vs_4q_needle import (
    parse_server_timing,
    run_isolation_test,
    run_needle_test,
    total_variation,
)


def test_parse_server_timing_and_tv() -> None:
    st = parse_server_timing("parse;dur=0.02, queue;dur=0.05, infer;dur=2.48, total;dur=2.61")
    assert st["infer"] == 2.48
    assert st["total"] == 2.61
    assert abs(total_variation({"a": 0.9, "b": 0.1}, {"a": 0.8, "b": 0.2}) - 0.1) < 1e-9


def test_isolation_and_needle_offline() -> None:
    def fake_post(base_url, payload, fresh_connection=False, timeout_s=60.0):
        qs = payload["questions"]
        answers = {}
        for qid in qs:
            if qid == "q_choice_route":
                answers[qid] = {"probabilities": {"ach": 0.95, "wire": 0.03, "card": 0.01, "check": 0.01}}
            elif qid == "q_noul_paid":
                answers[qid] = {"probabilities": {"true": 0.98, "false": 0.02}}
            elif qid == "q_score_urgency":
                answers[qid] = {"probabilities": {"Low routine": 0.90, "Medium follow-up": 0.07, "High priority": 0.02, "Critical outage": 0.01}}
            elif qid == "q_choice_region":
                answers[qid] = {"probabilities": {"eu_central": 0.92, "us_east": 0.04, "us_west": 0.02, "apac": 0.02}}
            else:
                answers[qid] = {"probabilities": {"wire": 0.5, "ach": 0.3, "none": 0.2}}
        return {"status": 200, "e2e_ms": 12.0, "infer_ms": 3.5, "body": {"answers": answers, "usage": {"input_tokens": 512}}}

    iso = run_isolation_test("http://fake", "herb-150m", "state", poster=fake_post)
    assert iso["max_tv_1q_vs_4q"] == 0.0
    assert iso["flips_1q_vs_4q"] == 0
    assert iso["max_tv_1q_vs_adv"] == 0.0

    needle = run_needle_test("http://fake", "herb-150m", long_tokens=1000, poster=fake_post)
    for pl in ("short_control", "start", "middle", "end"):
        for qid, rec in needle[pl]["results"].items():
            assert rec["correct"] is True
