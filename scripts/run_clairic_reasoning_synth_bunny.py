#!/usr/bin/env python3
"""Generate `Apache-2.0` `Cloudflare/clairic-flash` reasoning records on Spark (`bunny`).

Produces balanced JSONL records (`commercial_clean`, `Apache-2.0`) across:
  - `ragtruth_long_ctx_noul` (grounded vs subtly distorted claims over real train passages)
  - `sci_clinical_nli` (clinical/scientific trial entailment, contradiction, neutral)
  - `irony_sarcasm` (contrastive sarcastic/ironic vs literal utterances)
  - `causal_dag` (natural-language real-world causal confounding / collider scenarios)

Emitted JSONL feeds `--clairic-jsonl` in `scripts/build_commercial_clean_reasoning_v2_pack.py`
and is consumed by `testforge.data.reasoning_synth_v2.convert_clairic_reasoning_record`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from testforge.data.clairic_teacher import parse_clairic_json_output  # noqa: E402

DEFAULT_MODEL = "Cloudflare/clairic-flash"

_IRONY_TOPICS: tuple[tuple[str, str], ...] = (
    ("eng_oncall", "Friday night database schema rollback and paging multiple on-call engineers"),
    ("customer_support", "Waiting on hold for automated support callback and chatbot transfers"),
    ("product_review", "A supposedly rugged waterproof electronics gadget failing in light rain"),
    ("transit_commute", "Commuter express train delayed indefinitely between stations"),
    ("finance_ops", "Corporate billing system sending overdue notices for invoices paid weeks ago"),
    ("airline_travel", "Budget airline charging extra fees while losing checked luggage"),
    ("code_review", "Pull request disabling all linter checks and pasting plaintext secrets"),
    ("weather_travel", "Forecast promising sunshine right before freezing sleet hits"),
    ("food_delivery", "Hot food order arriving cold two hours late with missing drinks"),
    ("cloud_infra", "Autoscaler spinning up dozens of idle instances right after peak traffic ended"),
    ("academic_peer", "Reviewer demanding five new experiments unrelated to the paper scope"),
    ("office_meeting", "Two-hour status sync scheduled just to pick dates for another meeting"),
    ("warehouse_ops", "Inventory scanner marking empty shelves as overstocked"),
    ("healthcare_portal", "Online clinic portal requiring three faxed paper forms to reset a password"),
    ("home_appliance", "Smart thermostat locking out manual controls during a heat wave"),
    ("retail_checkout", "Self-checkout kiosk insisting an unexpected item is in the bagging area"),
)

_CAUSAL_TOPICS: tuple[tuple[str, str, str, str], ...] = (
    ("observational hospital data", "ICU admission", "aggressive antibiotic dosing", "mortality"),
    ("SaaS enterprise telemetry", "enterprise plan tier", "onboarding workshop", "annual renewal"),
    ("cloud fleet logs", "regional traffic spike", "canary auto-rollback", "error rate"),
    ("retail loyalty analytics", "past spend volume", "coupon campaign", "repeat purchase"),
    ("clinical rehabilitation", "baseline mobility", "physical therapy frequency", "6-month recovery"),
    ("semiconductor fab", "cleanroom humidity", "etching temperature", "wafer yield"),
)


def _load_real_train_passages(max_per_source: int, seed: int) -> list[dict[str, str]]:
    """Load strictly permissive `train`-split biomedical/RAG/scientific passages."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rng = random.Random(int(seed))
    passages: list[dict[str, str]] = []

    # 1. qiaojin/PubMedQA pqa_artificial/train (MIT)
    pqa_path = hf_hub_download(
        "qiaojin/PubMedQA",
        "pqa_artificial/train-00000-of-00001.parquet",
        repo_type="dataset",
        local_files_only=bool(os.environ.get("HF_HUB_OFFLINE") == "1"),
    )
    pf = pq.ParquetFile(str(pqa_path))
    pqa_cands: list[dict[str, str]] = []
    for batch in pf.iter_batches(batch_size=4096, columns=["pubid", "question", "context", "final_decision"]):
        for row in batch.to_pylist():
            ctx = row.get("context") or {}
            ctxs = ctx.get("contexts") if isinstance(ctx, Mapping) else ctx
            text = " ".join(str(c).strip() for c in (ctxs or ()) if str(c).strip())
            if 220 <= len(text) <= 1800:
                pqa_cands.append({"id": f"pqa_{row.get('pubid')}", "source": "qiaojin/PubMedQA", "text": text})
            if len(pqa_cands) >= max_per_source * 6:
                break
        if len(pqa_cands) >= max_per_source * 6:
            break
    rng.shuffle(pqa_cands)
    passages.extend(pqa_cands[:max_per_source])

    # 2. jakobsnel/RAGTruth_Xtended split=='train' (MIT)
    offline = bool(os.environ.get("HF_HUB_OFFLINE") == "1")
    resp_p = hf_hub_download("jakobsnel/RAGTruth_Xtended", "RAGTruth/response.jsonl", repo_type="dataset", local_files_only=offline)
    src_p = hf_hub_download("jakobsnel/RAGTruth_Xtended", "RAGTruth/source_info.jsonl", repo_type="dataset", local_files_only=offline)
    src_map: dict[str, str] = {}
    with open(src_p, "r", encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            s_id = str(obj.get("source_id") or "")
            s_info = obj.get("source_info")
            txt = json.dumps(s_info, ensure_ascii=False) if isinstance(s_info, Mapping) else str(s_info or "")
            if s_id and 220 <= len(txt) <= 2200:
                src_map[s_id] = txt
    seen_sids: set[str] = set()
    rt_cands: list[dict[str, str]] = []
    with open(resp_p, "r", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if str(r.get("split") or "") != "train":
                continue
            sid = str(r.get("source_id") or "")
            if sid in src_map and sid not in seen_sids:
                seen_sids.add(sid)
                rt_cands.append({"id": f"rt_{sid}", "source": "jakobsnel/RAGTruth_Xtended", "text": src_map[sid]})
    rng.shuffle(rt_cands)
    passages.extend(rt_cands[:max_per_source])
    return passages


def _build_prompts(passages: Sequence[Mapping[str, str]], total_prompts: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(int(seed) + 7)
    specs: list[dict[str, Any]] = []
    for i in range(total_prompts):
        mod = i % 10
        if mod in (0, 1, 2, 3) and passages:
            # 40% ragtruth_long_ctx_noul
            p = passages[(i * 7) % len(passages)]
            prompt = (
                "Given the context below, return ONLY a compact JSON object with exactly two keys:\n"
                '{"faithful_claim": "<one concise factual sentence strictly entailed by the context>", '
                '"hallucinated_claim": "<one plausible-sounding sentence about the same topic that subtly alters a number, polarity, timeframe, or causal claim so it is NOT supported by the context>"}\n\n'
                f"Context:\n{p['text'][:1500]}"
            )
            specs.append({"kind": "ragtruth_long_ctx_noul", "prompt": prompt, "passage": p["text"][:1500], "ref": p["id"]})
        elif mod in (4, 5, 6):
            # 30% irony_sarcasm
            genre, topic = _IRONY_TOPICS[(i + rng.randint(0, 15)) % len(_IRONY_TOPICS)]
            prompt = (
                f"Create a realistic, fresh short post/message for domain '{genre}' about: {topic}.\n"
                "Return ONLY a compact JSON object with exactly 4 keys:\n"
                '{"sarcastic_utterance": "<1-2 realistic sentences using clear verbal irony or sarcasm without hashtags>", '
                '"literal_utterance": "<1-2 sincere literal sentences in the same domain with positive or calm framing>", '
                '"context_note": "<short 5-10 word setting description>", '
                '"subtype": "verbal_irony|sarcastic_critique|hyperbolic_irony"}'
            )
            specs.append({"kind": "irony_sarcasm", "prompt": prompt, "genre": genre, "ref": f"irony_{i}"})
        elif mod in (7, 8) and passages:
            # 20% sci_clinical_nli
            p = passages[(i * 13 + 3) % len(passages)]
            prompt = (
                "Read the biomedical/scientific excerpt and return ONLY a compact JSON object with 3 short single-sentence hypotheses:\n"
                '{"entailed": "<strictly entailed by the excerpt>", '
                '"contradicted": "<directly contradicts numbers, direction, or population in the excerpt>", '
                '"neutral": "<plausible related follow-up or future claim neither confirmed nor denied by the excerpt>"}\n\n'
                f"Excerpt:\n{p['text'][:1400]}"
            )
            specs.append({"kind": "sci_clinical_nli", "prompt": prompt, "passage": p["text"][:1400], "ref": p["id"]})
        else:
            # 10% causal_dag NL scenario
            dom, conf, tx, out = _CAUSAL_TOPICS[i % len(_CAUSAL_TOPICS)]
            is_valid = (i % 2) == 0
            prompt = (
                f"Write a short 3-sentence {dom} scenario with confounder '{conf}', treatment '{tx}', and outcome '{out}', "
                "plus a post-outcome collider 'audit_flag' caused by both treatment and outcome.\n"
                "Return ONLY a compact JSON object:\n"
                '{"scenario": "<3 sentences describing the causal structure>", '
                f'"proposed_adjustment": "{conf if is_valid else "audit_flag"}", '
                f'"valid_backdoor": {"true" if is_valid else "false"}, '
                '"reason": "<1 short sentence explaining confounding vs collider bias>"}'
            )
            specs.append({"kind": "causal_dag", "prompt": prompt, "valid_backdoor": is_valid, "ref": f"causal_{i}"})
    return specs


def _emit_records(spec: Mapping[str, Any], parsed: Mapping[str, Any], idx: int) -> list[dict[str, Any]]:
    kind = str(spec["kind"])
    out: list[dict[str, Any]] = []
    if kind == "ragtruth_long_ctx_noul":
        fc = str(parsed.get("faithful_claim") or "").strip()
        hc = str(parsed.get("hallucinated_claim") or "").strip()
        if len(fc.split()) >= 5 and len(hc.split()) >= 5 and fc != hc:
            for is_true, claim in ((True, fc), (False, hc)):
                out.append(
                    {
                        "id": f"cc_r2_cl_rag_{idx}_{'t' if is_true else 'f'}",
                        "license": "Apache-2.0",
                        "source": "Cloudflare/clairic-flash:ragtruth_synth",
                        "domain_bucket": "ragtruth_long_ctx_noul",
                        "task_type": "noul",
                        "state": {"context": spec["passage"], "claim": claim},
                        "instructions": "Is every detail of the claim strictly supported by the provided context without contradiction or fabrication?",
                        "label": is_true,
                        "true_desc": "Yes, the claim is strictly grounded in the context.",
                        "false_desc": "No, the claim introduces an unsupported distortion or contradiction.",
                    }
                )
    elif kind == "irony_sarcasm":
        su = str(parsed.get("sarcastic_utterance") or "").strip()
        lu = str(parsed.get("literal_utterance") or "").strip()
        ctx = str(parsed.get("context_note") or spec["genre"]).strip()
        if len(su.split()) >= 5 and len(lu.split()) >= 5 and su != lu:
            for is_ironic, utt in ((True, su), (False, lu)):
                out.append(
                    {
                        "id": f"cc_r2_cl_irony_{idx}_{'t' if is_ironic else 'f'}",
                        "license": "Apache-2.0",
                        "source": f"Cloudflare/clairic-flash:irony_{spec['genre']}",
                        "domain_bucket": "irony_sarcasm",
                        "task_type": "noul",
                        "state": {"genre": spec["genre"], "context": ctx, "utterance": utt},
                        "instructions": "Is the speaker being sarcastic or ironic rather than meaning the literal statement?",
                        "label": is_ironic,
                        "true_desc": "Yes, the speaker uses sarcasm or verbal irony.",
                        "false_desc": "No, the statement is sincere and literal.",
                    }
                )
    elif kind == "sci_clinical_nli":
        ent = str(parsed.get("entailed") or "").strip()
        con = str(parsed.get("contradicted") or "").strip()
        neu = str(parsed.get("neutral") or "").strip()
        if len(ent.split()) >= 5 and len(con.split()) >= 5 and len(neu.split()) >= 5:
            opts = {
                "entailment": "The hypothesis logically follows from the excerpt.",
                "contradiction": "The hypothesis conflicts with facts stated in the excerpt.",
                "neutral": "The excerpt neither confirms nor rules out the hypothesis.",
            }
            for lbl, hyp in (("entailment", ent), ("contradiction", con), ("neutral", neu)):
                out.append(
                    {
                        "id": f"cc_r2_cl_nli_c_{idx}_{lbl}",
                        "license": "Apache-2.0",
                        "source": "Cloudflare/clairic-flash:sci_clinical_nli",
                        "domain_bucket": "sci_clinical_nli",
                        "task_type": "choice",
                        "state": {"premise": spec["passage"], "hypothesis": hyp},
                        "instructions": "Classify the scientific NLI relationship between the excerpt and hypothesis.",
                        "options": opts,
                        "gold_choice": lbl,
                    }
                )
            neg_hyp = con if (idx % 2 == 0) else neu
            for is_ent, hyp in ((True, ent), (False, neg_hyp)):
                out.append(
                    {
                        "id": f"cc_r2_cl_nli_n_{idx}_{'t' if is_ent else 'f'}",
                        "license": "Apache-2.0",
                        "source": "Cloudflare/clairic-flash:sci_clinical_nli",
                        "domain_bucket": "sci_clinical_nli",
                        "task_type": "noul",
                        "state": {"premise": spec["passage"], "hypothesis": hyp},
                        "instructions": "Does the excerpt strictly entail the hypothesis?",
                        "label": is_ent,
                        "true_desc": "Yes, the excerpt entails the hypothesis.",
                        "false_desc": "No, the hypothesis is contradicted or unverified by the excerpt.",
                    }
                )
    elif kind == "causal_dag":
        scen = str(parsed.get("scenario") or "").strip()
        prop = str(parsed.get("proposed_adjustment") or "").strip()
        if len(scen.split()) >= 12 and prop:
            out.append(
                {
                    "id": f"cc_r2_cl_causal_{idx}",
                    "license": "Apache-2.0",
                    "source": "Cloudflare/clairic-flash:causal_dag",
                    "domain_bucket": "causal_dag",
                    "task_type": "noul",
                    "state": {"scenario": scen, "proposed_conditioning_set": prop},
                    "instructions": f"In this causal scenario, is conditioning on `{prop}` a valid backdoor adjustment set (blocking confounding without opening collider bias)?",
                    "label": bool(spec["valid_backdoor"]),
                    "true_desc": "Yes, conditioning on this confounder blocks the backdoor path cleanly.",
                    "false_desc": "No, conditioning on a post-outcome collider introduces selection/collider bias.",
                }
            )
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthesize Apache-2.0 Cloudflare/clairic-flash reasoning records.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--target-prompts", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=280)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args(argv)

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    passages = _load_real_train_passages(max_per_source=max(400, args.target_prompts), seed=args.seed)
    prompts = _build_prompts(passages, args.target_prompts, args.seed)

    try:
        model_dir = snapshot_download(args.model_id, local_files_only=True)
    except Exception:
        model_dir = snapshot_download(args.model_id, local_files_only=False)

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForImageTextToText.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to("cuda:0")
    model.eval()

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    written = 0
    parsed_ok = 0

    with open(args.out_jsonl, "w", encoding="utf-8") as out_fh:
        for start in range(0, len(prompts), args.batch_size):
            batch = prompts[start : start + args.batch_size]
            rendered: list[str] = []
            for item in batch:
                msgs = [
                    {"role": "system", "content": "You output strictly valid JSON only with no markdown or commentary."},
                    {"role": "user", "content": item["prompt"]},
                ]
                try:
                    txt = tok.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                rendered.append(txt)

            enc = tok(rendered, return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda:0")
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=int(args.max_new_tokens),
                    do_sample=True,
                    temperature=0.85,
                    top_p=0.95,
                    pad_token_id=tok.pad_token_id,
                )
            for j, spec in enumerate(batch):
                reply = tok.decode(gen[j, in_len:], skip_special_tokens=True)
                parsed = parse_clairic_json_output(reply)
                if not parsed:
                    continue
                parsed_ok += 1
                recs = _emit_records(spec, parsed, start + j)
                for rec in recs:
                    out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    written += 1
            out_fh.flush()
            if ((start // args.batch_size) + 1) % 10 == 0 or start + args.batch_size >= len(prompts):
                elapsed = max(0.1, time.time() - t0)
                print(
                    json.dumps(
                        {
                            "prompts_done": min(len(prompts), start + len(batch)),
                            "total_prompts": len(prompts),
                            "parsed_ok": parsed_ok,
                            "records_written": written,
                            "elapsed_s": round(elapsed, 1),
                        }
                    ),
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
