"""Closed-Loop SchemaLab Engine:
  1. Concurrent Artifact-Grounded Schema Factory + Vectorized Novelty Gate
  2. Rao-Blackwellized Post-CoT Logprob Marginalization + Aleatoric/Epistemic JSD + Canonical W-Clip
  3. Family-Locked Minimal-Edit Boundary-Flip & Ambiguity Counterfactuals
  4. Active Student Calibration-Error Flywheel
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import re
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Literal, Sequence

from testforge.core.types import (
    DecisionQuestion,
    OptionSpec,
    WorkflowRecord,
    apply_wclip_np,
    compute_schema_fingerprint,
    entropy,
    kl_divergence,
)
from testforge.data.firewall import SixGramFirewall
from testforge.schemalab.novelty import SchemaNoveltyGate
from testforge.schemalab.teachers import CompletionResult, LogprobTeacher, MockLogprobTeacher

_OPTION_SYMBOLS = [chr(ord("A") + i) for i in range(26)]
StudentScorerFn = Callable[[WorkflowRecord], list[list[float]]]


def _extract_json(text: str) -> dict[str, Any]:
    s = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.S)
    raw = m.group(1) if m else s[s.find("{") : s.rfind("}") + 1]
    return json.loads(raw)


def split_by_family(
    records: Sequence[WorkflowRecord],
    dev_frac: float = 0.05,
    test_frac: float = 0.05,
    seed: int = 42,
) -> dict[str, list[WorkflowRecord]]:
    """Leak-proof family-level split: seed + counterfactual/flywheel variants never cross splits."""
    by_family: dict[str, list[WorkflowRecord]] = {}
    for r in records:
        by_family.setdefault(r.family_id, []).append(r)

    fams = list(by_family.keys())
    rng = random.Random(seed)
    rng.shuffle(fams)

    n = len(fams)
    n_test = int(round(n * test_frac))
    n_dev = int(round(n * dev_frac))
    test_set = set(fams[:n_test])
    dev_set = set(fams[n_test : n_test + n_dev])

    splits: dict[str, list[WorkflowRecord]] = {"train": [], "dev": [], "test": []}
    for fid, grp in by_family.items():
        if fid in test_set:
            splits["test"].extend(grp)
        elif fid in dev_set:
            splits["dev"].extend(grp)
        else:
            splits["train"].extend(grp)
    return splits


class RaoBlackwellMarginalizer:
    """
    Runs M option-permuted CoT rollouts across an ensemble of teachers, averages exact
    post-CoT conditional token distributions (rather than quantized hard votes), decomposes
    H(p_bar) = E[H(p_m)] (aleatoric) + JSD (epistemic), and applies canonical W-Clip.
    """

    def __init__(
        self,
        teachers: Sequence[LogprobTeacher],
        rollouts_per_question: int = 4,
        w_clip_eta: float = 0.50,
        w_clip_margin_scale: float = 0.70,
        max_concurrency: int = 16,
        seed: int = 42,
    ):
        self.teachers = list(teachers)
        self.rollouts = max(1, int(rollouts_per_question))
        self.w_clip_eta = float(w_clip_eta)
        self.w_clip_margin_scale = float(w_clip_margin_scale)
        self.sem = asyncio.Semaphore(max_concurrency)
        self.rng = random.Random(seed)

    @staticmethod
    def extract_dist_from_logprobs(
        result: CompletionResult,
        valid_symbols: list[str],
        *,
        require_complete_menu: bool = False,
    ) -> tuple[list[float] | None, str]:
        """
        Reconstructs post-CoT option distribution and returns `(probs_or_None, score_availability)`.
        If `require_complete_menu=True` and any option symbol is absent from `top_logprobs`,
        returns `(None, "partial_top_logprobs")` so partial menus are quarantined rather than
        silently turned into fake zeros or uniform distributions.
        """
        sym_to_idx = {s: i for i, s in enumerate(valid_symbols)}
        for entry in reversed(result.token_logprobs):
            tok_clean = entry.token.strip().upper()
            if tok_clean in sym_to_idx and entry.top_logprobs:
                mass = [0.0] * len(valid_symbols)
                seen: set[int] = set()
                for cand_tok, lp in entry.top_logprobs.items():
                    c = cand_tok.strip().upper()
                    if c in sym_to_idx:
                        idx = sym_to_idx[c]
                        mass[idx] += math.exp(lp)
                        seen.add(idx)
                tot = sum(mass)
                if tot <= 1e-12:
                    return None, "missing_all"
                if require_complete_menu and len(seen) < len(valid_symbols):
                    return None, "partial_top_logprobs"
                avail = "complete" if len(seen) == len(valid_symbols) else "partial_top_logprobs"
                return [m / tot for m in mass], avail

        if not require_complete_menu:
            m = re.search(r"FINAL_OPTION\s*:\s*([A-Z])\b", result.text.upper())
            if m and m.group(1) in sym_to_idx:
                probs = [0.0] * len(valid_symbols)
                probs[sym_to_idx[m.group(1)]] = 1.0
                return probs, "hard_vote_fallback"
        return None, "missing_all"

    async def marginalize(self, state: str, q: DecisionQuestion) -> DecisionQuestion:
        K = len(q.options)
        if K > len(_OPTION_SYMBOLS):
            raise ValueError(
                f"Single-token letter logprob mode supports K <= 26 (got {K}); chunk options or use local HF logprobs."
            )
        valid_symbols = _OPTION_SYMBOLS[:K]

        async def _single_rollout(r_idx: int) -> list[float] | None:
            teacher = self.teachers[r_idx % len(self.teachers)]
            order = list(range(K))
            if q.kind == "choice":
                random.Random(self.rng.randint(0, 2**31 - 1)).shuffle(order)

            rendered = "\n".join(
                f"{valid_symbols[shown]}. {q.options[orig].label}"
                + (f" — {q.options[orig].description}" if q.options[orig].description else "")
                for shown, orig in enumerate(order)
            )
            system = (
                "You are a calibrated System-2 decision analyst. Briefly reason inside "
                "<reasoning>...</reasoning> using ONLY the State and option criteria, then "
                "output the final line in exact format: FINAL_OPTION: <LETTER>"
            )
            user = (
                f"VALID_SYMBOLS={','.join(valid_symbols)}\n"
                f"STATE:\n{state}\n\n"
                f"QUESTION ({q.kind}): {q.prompt}\n\n"
                f"OPTIONS:\n{rendered}\n\n"
                f"End with: FINAL_OPTION: <one of {', '.join(valid_symbols)}>"
            )
            temp = 0.6 + 0.15 * (r_idx % 3)
            async with self.sem:
                try:
                    res = await teacher.complete(
                        system=system,
                        user=user,
                        temperature=temp,
                        max_tokens=384,
                        want_logprobs=True,
                        top_logprobs=min(20, max(K, 5)),
                    )
                except Exception:
                    return None

            shown_dist, avail = self.extract_dist_from_logprobs(res, valid_symbols)
            if shown_dist is None:
                return None
            canon = [0.0] * K
            for shown_idx, orig_idx in enumerate(order):
                canon[orig_idx] = shown_dist[shown_idx]
            return canon, avail

        raw_rollouts = [
            r for r in await asyncio.gather(*(_single_rollout(i) for i in range(self.rollouts))) if r is not None
        ]
        rollout_dists = [r[0] for r in raw_rollouts]
        avails = [r[1] for r in raw_rollouts]

        if not rollout_dists:
            # SPEC / IMPLEMENTATION: Never fabricate a uniform soft target on failed rollouts!
            q.target_probs = []
            q.score_complete = False
            q.quarantined = True
            q.quarantine_reason = "failed_rollouts"
            q.total_entropy = 0.0
            q.aleatoric_entropy = 0.0
            q.epistemic_jsd = 0.0
            q.metadata["n_valid_rollouts"] = 0
            q.metadata["eligible_soft_target"] = False
            q.metadata["score_availability"] = "missing_all"
            return q

        M = len(rollout_dists)
        p_bar = [sum(d[k] for d in rollout_dists) / M for k in range(K)]
        h_tot = entropy(p_bar)
        h_alea = sum(entropy(d) for d in rollout_dists) / M
        jsd = max(0.0, h_tot - h_alea)

        # Canonical EMNLP 2026 W-Clip (unified with Gate 3 distillation)
        clipped_probs, was_clipped, delta = apply_wclip_np(
            p_bar,
            gold_index=q.gold_index,
            eta=self.w_clip_eta,
            margin_scale=self.w_clip_margin_scale,
        )
        q.target_probs = clipped_probs
        q.total_entropy = round(h_tot, 5)
        q.aleatoric_entropy = round(h_alea, 5)
        q.epistemic_jsd = round(jsd, 5)
        q.score_complete = all(a == "complete" for a in avails)
        q.metadata["n_valid_rollouts"] = len(rollout_dists)
        q.metadata["score_availability"] = "complete" if q.score_complete else "partial_top_logprobs"
        q.metadata["eligible_soft_target"] = q.score_complete
        q.metadata["w_clipped"] = was_clipped
        q.metadata["w_clip_delta"] = round(delta, 5)
        return q.normalize_()


class SchemaLabEngine:
    """
    Concurrent TypeSafe-style closed-loop synthetic data lab:
      - Fans out artifact extraction, marginalization, and counterfactual generation concurrently
        under an async semaphore to saturate vLLM/SGLang continuous batching.
      - Uses an asyncio.Lock around the vectorized SchemaNoveltyGate for race-free dedup.
    """

    def __init__(
        self,
        synth_teacher: LogprobTeacher,
        label_teachers: Sequence[LogprobTeacher],
        firewall: SixGramFirewall | None = None,
        novelty_gate: SchemaNoveltyGate | None = None,
        rollouts_per_question: int = 4,
        max_concurrency: int = 16,
        seed: int = 42,
    ):
        self.synth = synth_teacher
        self.marginalizer = RaoBlackwellMarginalizer(
            teachers=label_teachers,
            rollouts_per_question=rollouts_per_question,
            max_concurrency=max_concurrency,
            seed=seed,
        )
        self.firewall = firewall or SixGramFirewall()
        self.novelty_gate = novelty_gate or SchemaNoveltyGate(max_cosine=0.85)
        self.sem = asyncio.Semaphore(max_concurrency)
        self._novelty_lock = asyncio.Lock()

    async def extract_schema_from_artifact(self, artifact_text: str) -> tuple[str, list[DecisionQuestion]] | None:
        system = (
            "EXTRACT_SCHEMA. Inspect the raw real-world artifact below and design a realistic "
            "enterprise decision schema with 2-3 independent questions (mix of choice, score, noul) "
            "grounded strictly in the artifact's structure, rules, and edge cases. "
            'Return strict JSON: {"workflow_name": str, "questions": [{"qid": str, '
            '"kind": "noul"|"choice"|"score", "prompt": str, '
            '"negated_prompt": str|null, "options": [{"id": str, "label": str, "description": str}]}]}.'
        )
        user = f"ARTIFACT:\n{artifact_text[:3000]}"
        async with self.sem:
            res = await self.synth.complete(system=system, user=user, temperature=0.8, max_tokens=1600)

        try:
            parsed = _extract_json(res.text)
        except Exception:
            return None

        qs: list[DecisionQuestion] = []
        for i, qd in enumerate(parsed.get("questions", [])):
            opts = [
                OptionSpec(
                    id=str(o.get("id", f"o{j}")),
                    label=str(o.get("label", f"Option {j+1}")),
                    description=str(o.get("description", "")),
                )
                for j, o in enumerate(qd.get("options", []))
            ]
            if len(opts) < 2:
                continue
            qs.append(
                DecisionQuestion(
                    qid=str(qd.get("qid", f"q{i}")),
                    kind=qd["kind"],
                    prompt=str(qd["prompt"]),
                    negated_prompt=qd.get("negated_prompt"),
                    options=opts,
                    target_probs=[1.0 / len(opts)] * len(opts),
                )
            )
        if not qs:
            return None

        async with self._novelty_lock:
            accepted, _ = self.novelty_gate.check_and_register(qs)
        if not accepted:
            return None
        return str(parsed.get("workflow_name", f"wf_{uuid.uuid4().hex[:6]}")), qs

    async def synthesize_counterfactual_state(
        self,
        rec: WorkflowRecord,
        mode: Literal["flip", "ambiguous"],
        focus_qid: str | None = None,
    ) -> str | None:
        focus_q = next((q for q in rec.questions if q.qid == focus_qid), rec.questions[0])
        order = sorted(range(len(focus_q.options)), key=lambda i: focus_q.target_probs[i], reverse=True)
        top_opt = focus_q.options[order[0]].label
        runner_opt = focus_q.options[order[1]].label if len(order) > 1 else top_opt

        directive = (
            f"Make a MINIMAL realistic edit so the answer shifts cleanly from '{top_opt}' to '{runner_opt}'."
            if mode == "flip"
            else f"Make a MINIMAL realistic edit (obscuring one deciding detail or adding a conflicting signal) "
                 f"so '{top_opt}' and '{runner_opt}' become genuinely borderline (~50/50)."
        )
        system = (
            "SYNTH_COUNTERFACTUAL. Edit the State minimally while preserving format and realism. "
            'Return strict JSON: {"edited_state": str, "edit_summary": str}.'
        )
        user = (
            f"MODE={mode}\nDIRECTIVE: {directive}\n"
            f"QUESTION: {focus_q.prompt}\n"
            f"ORIGINAL_STATE:\n{rec.state}\n---END_STATE---"
        )
        async with self.sem:
            res = await self.synth.complete(system=system, user=user, temperature=0.75, max_tokens=1500)
        try:
            edited = str(_extract_json(res.text)["edited_state"]).strip()
        except Exception:
            return None
        if not edited or self.firewall.is_contaminated(edited):
            return None
        return edited

    async def label_record(
        self,
        state: str,
        template_qs: Sequence[DecisionQuestion],
        family_id: str,
        workflow_id: str,
        variant: str,
        artifact_id: str,
    ) -> WorkflowRecord:
        cloned = [
            DecisionQuestion(
                qid=q.qid,
                kind=q.kind,
                prompt=q.prompt,
                negated_prompt=q.negated_prompt,
                options=list(q.options),
                target_probs=[1.0 / len(q.options)] * len(q.options),
            )
            for q in template_qs
        ]
        labeled = list(await asyncio.gather(*(self.marginalizer.marginalize(state, q) for q in cloned)))
        return WorkflowRecord(
            record_id=f"{family_id}_{variant}_{uuid.uuid4().hex[:6]}",
            family_id=family_id,
            workflow_id=workflow_id,
            schema_fingerprint=compute_schema_fingerprint(labeled),
            state=state,
            questions=labeled,
            variant=variant,
            source_artifact_id=artifact_id,
            source_family="schemalab",
            task=workflow_id,
        )

    async def _process_one_artifact(
        self,
        art_id: str,
        text: str,
        generate_counterfactuals: bool,
    ) -> tuple[str, list[WorkflowRecord]]:
        if self.firewall.is_contaminated(text):
            return "firewall_rejected", []

        extracted = await self.extract_schema_from_artifact(text)
        if extracted is None:
            return "novelty_rejected", []

        wf_name, base_qs = extracted
        family_id = f"fam_{uuid.uuid4().hex[:10]}"
        wf_id = f"{wf_name}:{compute_schema_fingerprint(base_qs)[:8]}"

        seed_rec = await self.label_record(text, base_qs, family_id, wf_id, "seed", art_id)
        out = [seed_rec]

        if generate_counterfactuals:
            async def _make_cf(mode: Literal["flip", "ambiguous"]) -> WorkflowRecord | None:
                cf_state = await self.synthesize_counterfactual_state(seed_rec, mode=mode)
                if cf_state is None:
                    return None
                return await self.label_record(cf_state, base_qs, family_id, wf_id, f"cf_{mode}", art_id)

            cf_results = await asyncio.gather(_make_cf("flip"), _make_cf("ambiguous"))
            out.extend([r for r in cf_results if r is not None])

        return "built", out

    async def build_from_artifacts(
        self,
        artifacts: Sequence[tuple[str, str]],
        generate_counterfactuals: bool = True,
    ) -> tuple[list[WorkflowRecord], dict[str, int]]:
        results = await asyncio.gather(
            *(self._process_one_artifact(art_id, text, generate_counterfactuals) for art_id, text in artifacts)
        )
        records: list[WorkflowRecord] = []
        stats = {
            "artifacts_seen": len(artifacts),
            "firewall_rejected": 0,
            "novelty_rejected": 0,
            "families_built": 0,
            "records_built": 0,
        }
        for status, recs in results:
            if status == "firewall_rejected":
                stats["firewall_rejected"] += 1
            elif status == "novelty_rejected":
                stats["novelty_rejected"] += 1
            else:
                stats["families_built"] += 1
                records.extend(recs)
                stats["records_built"] += len(recs)
        return records, stats


@dataclass
class CalibrationFailure:
    record: WorkflowRecord
    qid: str
    kl_error: float
    confident_wrong_penalty: float
    priority_score: float


class CalibrationFlywheel:
    """Mines confident student EMA errors and synthesizes family-locked boundary repairs."""

    def __init__(self, engine: SchemaLabEngine):
        self.engine = engine

    def mine_failures(
        self,
        records: Sequence[WorkflowRecord],
        student_scorer: StudentScorerFn,
        top_k: int = 100,
        min_priority: float = 0.15,
    ) -> list[CalibrationFailure]:
        failures: list[CalibrationFailure] = []
        for rec in records:
            student_dists = student_scorer(rec)
            for q, p_stu in zip(rec.questions, student_dists):
                kl = kl_divergence(q.target_probs, p_stu)
                t_top = max(range(len(q.target_probs)), key=lambda i: q.target_probs[i])
                s_top = max(range(len(p_stu)), key=lambda i: p_stu[i])
                conf_wrong = p_stu[s_top] if s_top != t_top else 0.0
                priority = kl + 1.5 * conf_wrong
                if priority >= min_priority:
                    failures.append(
                        CalibrationFailure(
                            record=rec,
                            qid=q.qid,
                            kl_error=kl,
                            confident_wrong_penalty=conf_wrong,
                            priority_score=priority,
                        )
                    )
        failures.sort(key=lambda f: f.priority_score, reverse=True)
        return failures[:top_k]

    async def synthesize_repairs(self, failures: Sequence[CalibrationFailure]) -> list[WorkflowRecord]:
        async def _repair_one(fail: CalibrationFailure) -> list[WorkflowRecord]:
            rec = fail.record
            out: list[WorkflowRecord] = []
            for mode in ("flip", "ambiguous"):
                cf_state = await self.engine.synthesize_counterfactual_state(
                    rec, mode=mode, focus_qid=fail.qid
                )
                if cf_state is None:
                    continue
                new_rec = await self.engine.label_record(
                    state=cf_state,
                    template_qs=rec.questions,
                    family_id=rec.family_id,
                    workflow_id=rec.workflow_id,
                    variant=f"flywheel_{mode}",
                    artifact_id=rec.source_artifact_id,
                )
                new_rec.metadata["mined_from_record"] = rec.record_id
                new_rec.metadata["mined_qid"] = fail.qid
                new_rec.metadata["student_priority"] = round(fail.priority_score, 4)
                out.append(new_rec)
            return out

        nested = await asyncio.gather(*(_repair_one(f) for f in failures))
        return [rec for grp in nested for rec in grp]


def run_smoke_test() -> dict[str, Any]:
    """Runs the complete offline SchemaLab smoke test and returns verification metrics."""
    fw = SixGramFirewall(n=6)
    fw.add_protected("Customer invoice 88211 was flagged for duplicate ACH debit on Wednesday morning.")

    artifacts = [
        ("art_contaminated", "Audit log: Customer invoice 88211 was flagged for duplicate ACH debit yesterday."),
        ("art_k8s", "Kubernetes deployment payments-api entered CrashLoopBackOff after OOMKilled at 512Mi memory limit."),
        ("art_msa", "Vendor indemnity clause 14.2 caps consequential liability at twelve months trailing subscription fees."),
        ("art_k8s_dup", "Kubernetes deployment payments-api entered CrashLoopBackOff after OOMKilled at 512Mi memory limit again."),
        ("art_aml", "Wire transfer $48,900 structured across four consecutive daily tranches just below reporting threshold."),
    ]
    teachers = [
        MockLogprobTeacher(name="teacher-A", bias_shift=+0.25, seed=11),
        MockLogprobTeacher(name="teacher-B", bias_shift=-0.25, seed=29),
    ]
    engine = SchemaLabEngine(
        synth_teacher=teachers[0],
        label_teachers=teachers,
        firewall=fw,
        novelty_gate=SchemaNoveltyGate(max_cosine=0.80),
        rollouts_per_question=4,
    )
    records, stats = asyncio.run(engine.build_from_artifacts(artifacts, generate_counterfactuals=True))
    assert stats["firewall_rejected"] == 1, f"Firewall failed: {stats}"
    assert stats["novelty_rejected"] == 1, f"Novelty gate failed: {stats}"
    assert stats["families_built"] == 3 and len(records) == 9

    seed_h = [q.total_entropy for r in records if r.variant == "seed" for q in r.questions]
    amb_h = [q.total_entropy for r in records if r.variant == "cf_ambiguous" for q in r.questions]
    mean_seed_h = sum(seed_h) / len(seed_h)
    mean_amb_h = sum(amb_h) / len(amb_h)
    assert mean_amb_h > mean_seed_h

    def overconfident_buggy_student(rec: WorkflowRecord) -> list[list[float]]:
        preds = []
        for q in rec.questions:
            K = len(q.options)
            p = [0.08 / max(1, K - 1)] * K
            p[-1] = 0.92
            preds.append(p)
        return preds

    flywheel = CalibrationFlywheel(engine)
    failures = flywheel.mine_failures(records, overconfident_buggy_student, top_k=3)
    assert len(failures) == 3
    repairs = asyncio.run(flywheel.synthesize_repairs(failures))
    assert len(repairs) == 6
    all_records = records + repairs

    splits = split_by_family(all_records, dev_frac=0.33, test_frac=0.33, seed=42)
    f_train = {r.family_id for r in splits["train"]}
    f_dev = {r.family_id for r in splits["dev"]}
    f_test = {r.family_id for r in splits["test"]}
    assert not (f_train & f_dev) and not (f_train & f_test) and not (f_dev & f_test)

    return {
        "stats": stats,
        "mean_seed_entropy": round(mean_seed_h, 4),
        "mean_ambiguous_entropy": round(mean_amb_h, 4),
        "mined_failures": len(failures),
        "repairs_built": len(repairs),
        "split_sizes": {k: len(v) for k, v in splits.items()},
    }
