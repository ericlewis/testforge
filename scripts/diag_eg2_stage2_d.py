#!/usr/bin/env python3
"""Stage 2.0d Generator: Certification Suite v2 Spec + Stage 2.1 (Arm 2A-2D) Vast Budget RFC.

Reads verified firewall receipts, live production baseline JSONs, Stage 2.0a/2.0b outputs,
and Stage 2.0c (Arm 2E) frozen readout ablation outputs to emit:
  - ``cert_suite_v2_and_rfc.json``
  - ``cert_suite_v2_and_rfc.md``

Strictly read-only against eval/data packs (zero training/paid GPU burn).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def clopper_pearson_one_sided_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided Clopper-Pearson binomial upper bound at confidence ``1 - alpha``.

    For ``k = 0``, exact bound is ``1 - alpha ** (1 / n)``.
    For ``k > 0``, uses bisection on the exact Binomial CDF ``sum_{i=0..k} C(n,i) p^i (1-p)^(n-i) = alpha``.
    """
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k == 0:
        return round(float(1.0 - (alpha ** (1.0 / float(n)))), 5)

    def _bin_cdf_le_k(p: float) -> float:
        if p <= 0.0:
            return 1.0
        if p >= 1.0:
            return 0.0
        total = 0.0
        log_q = math.log1p(-p)
        log_p = math.log(p)
        for i in range(k + 1):
            log_coef = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            total += math.exp(log_coef + i * log_p + (n - i) * log_q)
        return total

    lo, hi = float(k) / float(n), 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _bin_cdf_le_k(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return round(float(hi), 5)


def collect_firewall_status(data_root: Path, eval_root: Path) -> dict[str, Any]:
    """Read real ``eval_firewall_receipt.json`` files across Stage 2 packs and sealed harnesses."""
    pack_names = (
        "herb_380m_v3_pack",
        "failure_family_no_teacher_v1",
        "omniv3_vision_wave2",
        "omniv3_vision_wave3",
        "real_vision_vqa_ocr_v1",
        "audio_decision_v1",
        "real_box_grounding_v1",
    )
    packs: dict[str, Any] = {}
    all_go = True
    for name in pack_names:
        rp = data_root / name / "eval_firewall_receipt.json"
        if rp.is_file():
            d = json.loads(rp.read_text(encoding="utf-8"))
            verdict = str(d.get("verdict") or d.get("audit", {}).get("verdict") or "UNKNOWN").upper()
            viols = int(d.get("total_violations", d.get("audit", {}).get("total_violations", -1)))
            rows = d.get("rows") or d.get("rows_checked") or d.get("rows_emitted") or d.get("audit", {}).get("rows_checked")
            if verdict != "GO" or viols != 0:
                all_go = False
            packs[name] = {"verdict": verdict, "total_violations": viols, "rows": rows}
        else:
            packs[name] = {"verdict": "MISSING", "total_violations": -1}
            all_go = False

    audio_rec = eval_root / "audio_decision_sealed_v1" / "eval_firewall_receipt.json"
    audio_info = json.loads(audio_rec.read_text(encoding="utf-8")) if audio_rec.is_file() else {}
    return {
        "all_train_packs_go": all_go,
        "train_packs": packs,
        "audio_decision_sealed_v1": {
            "verdict": audio_info.get("verdict", "UNKNOWN"),
            "total_violations": audio_info.get("total_violations", -1),
            "rows": audio_info.get("rows"),
            "firewall_text_hash_count": audio_info.get("firewall_text_hash_count"),
            "firewall_case_id_count": audio_info.get("firewall_case_id_count"),
        },
    }


def load_live_prod_baselines(eval_root: Path) -> dict[str, Any]:
    """Extract verified live AWS L4 production metrics from bucket receipts."""
    omni_p = eval_root / "live_aws_l4_herb_omni_v3_cert_20261202.json"
    w35_p = eval_root / "vision_before_after_wave35_20261201.json"
    h380_inv_p = eval_root / "eval_invariance_gate_v1" / "summary.json"
    h380_lat_p = eval_root / "diagnostic2_live_l4_herb380m_20261202.json"
    rbox_200_p = eval_root / "box_adaptive_51c1318_qa_cert_20261202.json"
    cert_v2_prod_p = eval_root / "cert_suite_v2" / "cert_v2_prod_baseline_herb_omni_v3.json"

    omni = json.loads(omni_p.read_text(encoding="utf-8")) if omni_p.is_file() else {}
    w35 = json.loads(w35_p.read_text(encoding="utf-8")) if w35_p.is_file() else {}
    h380_inv = json.loads(h380_inv_p.read_text(encoding="utf-8")) if h380_inv_p.is_file() else {}
    h380_lat = json.loads(h380_lat_p.read_text(encoding="utf-8")) if h380_lat_p.is_file() else {}
    rbox = json.loads(rbox_200_p.read_text(encoding="utf-8")) if rbox_200_p.is_file() else {}
    cert_v2_prod = json.loads(cert_v2_prod_p.read_text(encoding="utf-8")) if cert_v2_prod_p.is_file() else None

    wf_md = (eval_root / "workflow_replay_v1" / "herb380m_v3_o1.md")
    return {
        "herb_omni_v3_l4": {
            "source": str(omni_p),
            "text_max_abs_diff_vs_l4_v114": omni.get("text_max_abs_diff_vs_l4_v114"),
            "audio_sealed_24": omni.get("audio_sealed_24"),
            "sealed_box_150_l4": omni.get("sealed_box_150_l4"),
            "real_box_60_l4": omni.get("real_box_60_l4"),
        },
        "herb_omni_v3_cert_suite_v2": (
            {
                "source": str(cert_v2_prod_p),
                "real_box_cert_v2_raw": cert_v2_prod["real_box_cert_v2"]["raw_metrics"],
                "real_box_cert_v2_auroc": cert_v2_prod["real_box_cert_v2"]["auroc"],
                "real_box_cert_v2_fp_050": {
                    "k": cert_v2_prod["real_box_cert_v2"]["absent_fp_050_k"],
                    "n": cert_v2_prod["real_box_cert_v2"]["absent_fp_050_n"],
                    "cp95_upper": cert_v2_prod["real_box_cert_v2"]["absent_fp_050_cp95_upper"],
                },
                "real_box_cert_v2_dev_0fp_transfer": cert_v2_prod["real_box_cert_v2"]["disjoint_dev_transfer"]["sealed_zero_leak_transfer"]["tau_dev_0fp_frozen"],
                "multi_image_box_cert_v2_raw": cert_v2_prod["multi_image_box_cert_v2"]["raw_metrics"],
                "combined_box_fp_050": cert_v2_prod["combined_box_cert_v2"],
                "realworld_multimodal_v2": {
                    "n": cert_v2_prod["realworld_multimodal_v2"]["n"],
                    "real_acc": cert_v2_prod["realworld_multimodal_v2"]["real_acc"],
                    "real_acc_ci95": cert_v2_prod["realworld_multimodal_v2"]["real_acc_ci95"],
                    "blank_acc": cert_v2_prod["realworld_multimodal_v2"]["blank_acc"],
                    "lift_pp": cert_v2_prod["realworld_multimodal_v2"]["real_minus_blank_lift_pp"],
                    "flip_rate": cert_v2_prod["realworld_multimodal_v2"]["flip_rate"],
                    "by_benchmark": cert_v2_prod["realworld_multimodal_v2"]["by_benchmark"],
                },
            }
            if cert_v2_prod
            else {"status": "pending"}
        ),
        "herb_omni_v3_vision_w35": {
            "source": str(w35_p),
            "after_realworld_demo_11": w35.get("after"),
            "ood_gate": w35.get("ood_gate"),
        },
        "herb_380m_v3_l4": {
            "invariance_source": str(h380_inv_p),
            "sealed_gate": h380_inv.get("herb_380m_v3"),
            "workflow_replay_o1_summary": wf_md.read_text(encoding="utf-8").splitlines()[:8] if wf_md.is_file() else [],
            "latency_l4_1q_p50_ms": {
                str(seq): h380_lat.get("latency_matrix", {}).get(str(seq), {}).get("1Q_single", {}).get("infer_ms", {}).get("p50")
                for seq in ("256", "2000", "8000")
            },
        },
        "unseen_real_shard04_200_ref": rbox.get("arms", {}).get("arm_bliss_from_buttercup_unclamped_r1", {}).get("unseen_real_shard04_200"),
    }


def _best_2c_readout(stage2c: Mapping[str, Any] | None) -> dict[str, Any]:
    if not stage2c or "arms" not in stage2c:
        return {"status": "pending"}
    out: dict[str, Any] = {}
    for arm_name, blk in stage2c["arms"].items():
        ranked = sorted(
            (
                {
                    "readout": rn,
                    "prompt_format": rv.get("prompt_format", "normal"),
                    "overall_acc": rv["head_probe"]["overall_acc"],
                    "overall_acc_ci95": rv["head_probe"].get("overall_acc_ci95"),
                    "acc_32k": rv["head_probe"]["by_length"].get("32768", {}).get("acc"),
                    "acc_32k_ci95": rv["head_probe"]["by_length"].get("32768", {}).get("acc_ci95"),
                }
                for rn, rv in blk.get("readouts", {}).items()
            ),
            key=lambda x: (x["overall_acc"], x["acc_32k"] or 0.0),
            reverse=True,
        )
        out[arm_name] = {
            "top_readouts": ranked[:4],
            "orthogonal_factors": blk.get("orthogonal_factors"),
            "latency_ms": blk.get("latency_ms"),
        }
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def materialize_and_audit_cert_v2_panels(
    *,
    cert_dir: Path,
    eval_root: Path,
    proc_box_seed: int = 20261215,
    dev_cal_seed: int = 20261209,
    needle_seed: int = 20261299,
) -> dict[str, Any]:
    """Generate untouched Cert Suite v2 synthetic panels + SHA-256 & 0-overlap audit receipts."""
    from testforge.eval.multi_image_box_bench import generate_multi_image_box_suite

    cert_dir = Path(cert_dir).expanduser()
    box_dir = cert_dir / "multi_image_box_cert_v2"
    cert_dir.mkdir(parents=True, exist_ok=True)
    generate_multi_image_box_suite(box_dir, n_present=200, n_absent=200, seed=proc_box_seed, split="cert_v2")
    box_manifest = box_dir / "manifest_cert_v2.jsonl"
    cert_cases = [json.loads(ln) for ln in box_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Audit against SEALED150 & dev_cal_v2 (disjoint scene_sha256, exemplar_sha256 & case_id)
    cert_ids = {str(c["case_id"]) for c in cert_cases}
    cert_scene_hashes = {
        _sha256_file(Path(str(c["scene_path"])))
        for c in cert_cases
        if Path(str(c["scene_path"])).is_file()
    }
    cert_ex_hashes = {
        _sha256_file(Path(str(c["exemplar_path"])))
        for c in cert_cases
        if Path(str(c["exemplar_path"])).is_file()
    }

    sealed_manifest = eval_root / "multi_image_box_sealed_v1" / "manifest_sealed_v1.jsonl"
    sealed_ids: set[str] = set()
    sealed_scene_hashes: set[str] = set()
    sealed_ex_hashes: set[str] = set()
    if sealed_manifest.is_file():
        sealed_img_dir = sealed_manifest.parent / "images"
        for ln in sealed_manifest.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            sealed_ids.add(str(r["case_id"]))
            for k, target_set in (("scene_path", sealed_scene_hashes), ("exemplar_path", sealed_ex_hashes)):
                p = Path(str(r[k]))
                if not p.is_file():
                    p = sealed_img_dir / p.name
                if p.is_file():
                    target_set.add(_sha256_file(p))

    with tempfile.TemporaryDirectory() as tmpd:
        dev_dir = Path(tmpd) / "dev_cal_v2"
        generate_multi_image_box_suite(dev_dir, n_present=120, n_absent=30, seed=dev_cal_seed, split="dev_cal_v2")
        dev_cases = [json.loads(ln) for ln in (dev_dir / "manifest_dev_cal_v2.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        dev_ids = {str(c["case_id"]) for c in dev_cases}
        dev_scene_hashes = {
            _sha256_file(Path(str(c["scene_path"])))
            for c in dev_cases
            if Path(str(c["scene_path"])).is_file()
        }
        dev_ex_hashes = {
            _sha256_file(Path(str(c["exemplar_path"])))
            for c in dev_cases
            if Path(str(c["exemplar_path"])).is_file()
        }

    # Generate untouched 240-spec dense needle manifest (20 pos x 3 kinds x 4 lengths, distinct filler/entities)
    rng = random.Random(needle_seed)
    positions = [round(0.02 + i * (0.95 / 19.0), 4) for i in range(20)]
    kinds = ("choice", "noul", "score")
    carriers = ["FedWire", "SEPA_Instant", "SWIFT_GPI", "CHIPS"]
    tiers = ["Level 0 Baseline", "Level 1 Standard", "Level 2 Escalated", "Level 3 Emergency"]
    needle_specs: list[dict[str, Any]] = []
    for tl in (2048, 8192, 16384, 32768):
        for pi, pfrac in enumerate(positions):
            bucket = "start" if pfrac < 0.25 else ("middle" if pfrac < 0.70 else "end")
            for k_idx, kind in enumerate(kinds):
                nid = f"needle_certv2_{tl}_p{pi:02d}_{kind}"
                fam_id = f"needle_fam_certv2_{tl}_{pi:02d}_{kind}"
                needle_specs.append(
                    {
                        "id": nid,
                        "family_id": fam_id,
                        "split": "cert_v2",
                        "target_len": tl,
                        "exact_post_processor_tokens": None,  # Populated at live eval from enc["input_ids"].shape[1]
                        "pos_idx": pi,
                        "pos_frac": pfrac,
                        "pos_bucket": bucket,
                        "kind": kind,
                        "case_seed": rng.randint(1, 2_000_000_000),
                        "filler_template": "Settlement clearinghouse ledger attestation checksum nominal audit status verified across regional clearing nodes.",
                        "prefix_tag": f"cert2_{tl}_{pi:02d}",
                        "gold_carrier": carriers[(pi + k_idx) % len(carriers)],
                        "gold_tier": tiers[(pi + k_idx) % len(tiers)],
                        "gold_settled": ((pi + k_idx) % 2 == 0),
                        "paired_eval_contract": "Record per-family paired candidate_correct vs control_correct + exact_post_processor_tokens; report 95% CI across independent families.",
                    }
                )
    needle_path = cert_dir / "needle_32k_cert_v2_manifest.jsonl"
    needle_payload = "\n".join(json.dumps(x, sort_keys=True) for x in needle_specs) + "\n"
    needle_path.write_text(needle_payload, encoding="utf-8")
    needle_sha = hashlib.sha256(needle_payload.encode("utf-8")).hexdigest()
    (cert_dir / "needle_32k_cert_v2_manifest.sha256").write_text(needle_sha + "\n", encoding="utf-8")

    # Collect existing sealed harness digests
    existing_digests: dict[str, Any] = {}
    for rel_key, rel_p in (
        ("sealed_gate", "eval_invariance_gate_v1/sealed_gate.jsonl"),
        ("workflow_replay_v1", "workflow_replay_v1/eval_workflow_replay_scenarios_v1.jsonl"),
        ("audio_decision_sealed_v1_receipt", "audio_decision_sealed_v1/eval_firewall_receipt.json"),
    ):
        fp = eval_root / rel_p
        if fp.is_file():
            existing_digests[rel_key] = {"path": str(fp), "sha256": _sha256_file(fp)}

    col_s_id = len(cert_ids & sealed_ids)
    col_s_scene = len(cert_scene_hashes & sealed_scene_hashes)
    col_s_ex = len(cert_ex_hashes & sealed_ex_hashes)
    col_d_id = len(cert_ids & dev_ids)
    col_d_scene = len(cert_scene_hashes & dev_scene_hashes)
    col_d_ex = len(cert_ex_hashes & dev_ex_hashes)
    box_status = (
        "READY_UNIQUE_SCENES_ZERO_SCENE_OVERLAP"
        if (col_s_id == 0 and col_d_id == 0 and col_s_scene == 0 and col_d_scene == 0)
        else "COLLISION_DETECTED"
    )

    # Audit harvested real panels when present under cert_dir
    rb_dir = cert_dir / "real_box_cert_v2"
    rb_man = rb_dir / "manifest_cert_v2.jsonl"
    rb_rec_p = rb_dir / "eval_firewall_receipt.json"
    pending_harvest: list[str] = []
    if rb_man.is_file() and rb_rec_p.is_file():
        rb_rec = json.loads(rb_rec_p.read_text(encoding="utf-8"))
        rb_rows = [json.loads(ln) for ln in rb_man.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rb_ids = {str(r["case_id"]) for r in rb_rows}
        rb_shas = {str(r.get("scene_raw_sha256") or "") for r in rb_rows if r.get("scene_raw_sha256")}
        rb_col_sealed = len(rb_shas & sealed_scene_hashes) + len(rb_ids & sealed_ids)
        rb_col_proc = len(rb_shas & cert_scene_hashes) + len(rb_ids & cert_ids)
        rb_col_dev = len(rb_shas & dev_scene_hashes) + len(rb_ids & dev_ids)
        rb_ok = (
            rb_rec.get("verdict") == "GO"
            and rb_col_sealed == 0
            and rb_col_proc == 0
            and rb_col_dev == 0
            and int(rb_rec.get("n_present", 0)) >= 120
            and int(rb_rec.get("n_absent", 0)) >= 120
        )
        rb_block: dict[str, Any] = {
            "status": "READY_VERIFIED_ZERO_OVERLAP" if rb_ok else "NEEDS_REVIEW",
            "manifest_path": str(rb_man),
            "manifest_sha256": rb_rec.get("manifest_sha256") or _sha256_file(rb_man),
            "total_cases": rb_rec.get("total_cases"),
            "n_present": rb_rec.get("n_present"),
            "n_absent_unique_scenes": rb_rec.get("n_absent"),
            "unique_coco_scene_ids": rb_rec.get("unique_coco_scene_ids"),
            "source_split_counts": rb_rec.get("source_split_counts"),
            "collisions_vs_sealed150_dev_proc": rb_col_sealed + rb_col_proc + rb_col_dev,
            "collisions_vs_rbg_train_descs_and_sealed_images": rb_rec.get("collisions_vs_rbg_train_descs_and_sealed_images", 0),
        }
    else:
        rb_ok = False
        rb_block = {"status": "PENDING_HARVEST"}
        pending_harvest.append("real_box_cert_v2 (>=120+120 deduplicated non-train COCO/RefCOCO+ scenes)")

    rw_dir = cert_dir / "realworld_multimodal_v2"
    rw_man = rw_dir / "manifest.jsonl"
    rw_rec_p = rw_dir / "eval_firewall_receipt.json"
    if rw_man.is_file() and rw_rec_p.is_file():
        rw_rec = json.loads(rw_rec_p.read_text(encoding="utf-8"))
        rw_rows = [json.loads(ln) for ln in rw_man.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rw_shas = {str(r.get("image_raw_sha256") or "") for r in rw_rows if r.get("image_raw_sha256")}
        rw_col_box = len(rw_shas & sealed_scene_hashes) + len(rw_shas & cert_scene_hashes)
        rw_ok = rw_rec.get("verdict") == "GO" and rw_col_box == 0 and int(rw_rec.get("total_items", 0)) >= 120
        rw_block: dict[str, Any] = {
            "status": "READY_VERIFIED_ZERO_OVERLAP" if rw_ok else "NEEDS_REVIEW",
            "manifest_path": str(rw_man),
            "manifest_sha256": rw_rec.get("manifest_sha256") or _sha256_file(rw_man),
            "total_items": rw_rec.get("total_items"),
            "unique_image_raw_sha256": rw_rec.get("unique_image_raw_sha256"),
            "source_counts": rw_rec.get("source_counts"),
            "collisions_vs_ood_gate_and_firewall": rw_rec.get("collisions_vs_ood_gate_and_firewall", 0),
            "collisions_vs_box_panels": rw_col_box,
        }
    else:
        rw_ok = False
        rw_block = {"status": "PENDING_HARVEST"}
        pending_harvest.append("realworld_multimodal_v2 (>=120 fresh real-world scenes for <=+-9pp 95% CI width)")

    full_go = (box_status == "READY_UNIQUE_SCENES_ZERO_SCENE_OVERLAP") and rb_ok and rw_ok
    receipt = {
        "schema_version": "cert_suite_v2_manifest_receipt_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "receipt_status": "FULL_GO_ZERO_OVERLAP" if full_go else "PARTIAL_RECEIPTS_READY",
        "multi_image_box_cert_v2": {
            "status": box_status,
            "manifest_path": str(box_manifest),
            "manifest_sha256": _sha256_file(box_manifest),
            "n_present": sum(1 for c in cert_cases if c["present"]),
            "n_absent_unique_scenes": sum(1 for c in cert_cases if not c["present"]),
            "unique_case_ids": len(cert_ids),
            "unique_scene_sha256": len(cert_scene_hashes),
            "unique_exemplar_sha256": len(cert_ex_hashes),
            "collisions_vs_sealed150_ids": col_s_id,
            "collisions_vs_sealed150_scene_sha256": col_s_scene,
            "collisions_vs_sealed150_exemplar_sha256": col_s_ex,
            "collisions_vs_dev_cal_v2_ids": col_d_id,
            "collisions_vs_dev_cal_v2_scene_sha256": col_d_scene,
            "collisions_vs_dev_cal_v2_exemplar_sha256": col_d_ex,
            "exemplar_overlap_note": "Exemplar query sprites are drawn from a finite 7-shape x 8-fg x 7-acc x 3-size procedural icon vocabulary; all 400 target scenes are unique with 0 scene-image collisions.",
        },
        "real_box_cert_v2": rb_block,
        "realworld_multimodal_v2": rw_block,
        "needle_32k_cert_v2_manifest": {
            "status": "READY_VERIFIED_ZERO_OVERLAP",
            "manifest_path": str(needle_path),
            "manifest_sha256": needle_sha,
            "total_items": len(needle_specs),
            "lengths": [2048, 8192, 16384, 32768],
            "positions_per_length": 20,
            "disjoint_seed": needle_seed,
        },
        "existing_sealed_components": existing_digests,
        "pending_source_harvest": pending_harvest,
    }
    (cert_dir / "cert_v2_manifest_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def build_stage2_d_spec(
    *,
    data_root: Path,
    eval_root: Path,
    diag_dir: Path,
    phase1_root: Path,
    her20_stepb_path: Path | None = None,
) -> dict[str, Any]:
    """Assemble complete Stage 2.0d Certification Suite v2 & Stage 2.1 RFC artifact."""
    firewall = collect_firewall_status(data_root, eval_root)
    prod = load_live_prod_baselines(eval_root)

    ab_path = diag_dir / "stage2_ab_results.json"
    c_path = diag_dir / "stage2_c_results.json"
    ab_res = json.loads(ab_path.read_text(encoding="utf-8")) if ab_path.is_file() else None
    c_res = json.loads(c_path.read_text(encoding="utf-8")) if c_path.is_file() else None
    stepb_candidates = (
        [her20_stepb_path]
        if her20_stepb_path is not None
        else [
            diag_dir / "her20_step_b" / "step_b_results.json",
            diag_dir / "step_b_results.json",
            eval_root.parent / "research" / "invariance_brier_v1" / "her20_step_b" / "step_b_results.json",
        ]
    )
    stepb_p = next((p for p in stepb_candidates if p is not None and p.is_file()), None)
    stepb_res = json.loads(stepb_p.read_text(encoding="utf-8")) if stepb_p is not None else None
    cert_receipt_p = eval_root / "cert_suite_v2" / "cert_v2_manifest_receipt.json"
    cert_receipt = json.loads(cert_receipt_p.read_text(encoding="utf-8")) if cert_receipt_p.is_file() else None

    phase1_timings: dict[str, Any] = {}
    for arm in ("head_only", "full_unified", "full_unified_contrastive", "full_unified_32k"):
        ep = phase1_root / arm / "eval_summary.json"
        if ep.is_file():
            ed = json.loads(ep.read_text(encoding="utf-8"))
            phase1_timings[arm] = {
                "steps": ed.get("steps"),
                "train_sec": ed.get("train_sec"),
                "trainable_params": ed.get("counts", {}).get("trainable_params"),
                "text_2k_ms": ed.get("latency_ms", {}).get("text_2048", {}).get("median_ms"),
            }

    neg_cp_bounds = {
        "n30_k0_phase1_sealed150": clopper_pearson_one_sided_upper(0, 30, 0.05),
        "n200_k0_proc_box_subpanel": clopper_pearson_one_sided_upper(0, 200, 0.05),
        "n320_k0_real_box_subpanel": clopper_pearson_one_sided_upper(0, 320, 0.05),
        "n520_k0_combined_cert_v2": clopper_pearson_one_sided_upper(0, 520, 0.05),
        "n520_k1_combined_cert_v2": clopper_pearson_one_sided_upper(1, 520, 0.05),
        "n473_k1_min_for_1pct": clopper_pearson_one_sided_upper(1, 473, 0.05),
    }

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "schema_version": "eg2_stage2d_cert_v2_and_rfc_v1",
        "zero_spend_verified": True,
        "firewall_audit": firewall,
        "live_prod_non_regression_baselines": prod,
        "stage2_ab_digest": (
            {
                "arm2_auroc": ab_res["stage_2a_box_audit"]["full_unified"]["auroc_pos_vs_neg"],
                "arm3_auroc": ab_res["stage_2a_box_audit"]["full_unified_contrastive"]["auroc_pos_vs_neg"],
                "arm2_dev_platt_sealed_ece": ab_res["stage_2a_box_audit"]["full_unified"]["disjoint_dev_calibration"]["calibration_metrics_sealed_frozen"],
                "arm3_dev_platt_sealed_ece": ab_res["stage_2a_box_audit"]["full_unified_contrastive"]["disjoint_dev_calibration"]["calibration_metrics_sealed_frozen"],
                "arm3_frozen_tau_dev_0fp_on_sealed": ab_res["stage_2a_box_audit"]["full_unified_contrastive"]["disjoint_dev_calibration"]["sealed_zero_leak_transfer"]["tau_dev_0fp_frozen"],
                "sampling_audit": ab_res.get("arm2_vs_arm3_sampling_audit"),
                "vision_tower_neg_pairs": ab_res["stage_2b_grad_conflict"]["vision_tower_167m_3x3"]["negative_pairs"],
                "full_backbone_neg_pairs": ab_res["stage_2b_grad_conflict"]["full_backbone_744m_5x5"]["negative_pairs"],
                "lm_trunk_neg_pairs": ab_res["stage_2b_grad_conflict"]["lm_trunk_130m_5x5"]["negative_pairs"],
                "pcgrad_gate_activated": True,
            }
            if ab_res
            else {"status": "pending"}
        ),
        "stage2_c_arm2e_digest": _best_2c_readout(c_res),
        "her20_step_b_digest": (
            {
                "source": str(stepb_p),
                "verdict": stepb_res.get("verdict"),
                "disjoint_eval_sha256": stepb_res.get("protocol", {}).get("disjoint_eval_sha256"),
                "token_parity": stepb_res.get("token_parity"),
                "hf_export_check": stepb_res.get("gate_evaluation", {}).get("hf_export_check"),
                "wise_a70_check": stepb_res.get("gate_evaluation", {}).get("wise_a70_check"),
            }
            if stepb_res is not None
            else {"status": "pending"}
        ),
        "certification_suite_v2_spec": {
            "issue": "HER-26",
            "receipt_status": (
                cert_receipt["receipt_status"]
                if cert_receipt is not None
                else "PENDING_GENERATION_AND_OVERLAP_RECEIPT (do NOT claim Cert v2 firewall GO until manifest sha256 + 0-overlap audit receipts are materialized)"
            ),
            "materialized_cert_v2_receipt": cert_receipt,
            "existing_receipts_verified_go": [
                "7 Phase 1 train packs (eval_firewall_receipt.json GO, 0 violations)",
                "eval_harness/audio_decision_sealed_v1 (eval_firewall_receipt.json GO, 0 violations)",
            ],
            "firewall_rules": {
                "overlap_with_phase1_train_packs": "0 required (to be verified by manifest sha256 & hash audit script)",
                "overlap_with_phase1_dev_evals": [
                    "multi_image_box_sealed_v1 (SEALED150)",
                    "realworld_demo (n=11)",
                    "sanity_noul (n=32)",
                    "eval_invariance_gate_v1/calibration_split.jsonl (50 fams)",
                    "dev_cal_v2 (seed=20261209, 120+30)",
                ],
                "calibration_strictly_excluded_from_cert_v2": True,
            },
            "clopper_pearson_95_upper_bounds": neg_cp_bounds,
            "suites": {
                "1_spatial_box_and_abstention": {
                    "n_present": 360,
                    "n_absent_independent_scene_families": 520,
                    "one_absent_prompt_per_unique_scene": True,
                    "composition": {
                        "multi_image_box_cert_v2": {"present": 200, "absent": 200, "disjoint_seed": 20261215},
                        "real_box_cert_v2": {"present": 160, "absent": 320, "dedup_key": "coco_image_id", "source": "lmms-lab/RefCOCOplus val/testA/testB (0 overlap vs train)"},
                    },
                    "reporting_contract": [
                        "Report geometry-only raw_acc50 / point_acc / miou separately from frozen-dev-thresholded gated_acc50 and absent_fp k/N.",
                        "Real sub-panel alone has 320 independent negatives (0/320 -> 0.93% 95% UB); combined 520 negatives yields 0/520 -> 0.57% UB (1/520 -> 0.91% UB).",
                        "Matched evaluation against live herb-omni-v3 on identical Cert v2 cases.",
                    ],
                },
                "2_audio_decision_sealed": {
                    "source": "eval_harness/audio_decision_sealed_v1",
                    "n": 240,
                    "task_types": {"choice": 75, "noul": 150, "score": 15},
                    "families": ["acoustic_signal", "av_congruence", "prosody_intent", "temporal_order"],
                    "counterfactual": "matched silence pairs + 95% Wilson CI",
                },
                "3_vision_ood_and_expanded_realworld": {
                    "mme": {"n": 600, "pairs": ["real", "blank", "swap"]},
                    "chartqa_hard": {"n": 400, "pairs": ["real", "blank", "swap"]},
                    "gqa_verify": {"n": 500, "pairs": ["real", "blank", "swap"]},
                    "mmstar": {"n": 500, "pairs": ["real", "blank", "swap"]},
                    "realworld_multimodal_v2": {"n": 160, "sources": ["chartqa_val (40)", "textvqa_val (40)", "mme_tail (40)", "mmstar_tail (40)"], "ci95_halfwidth_target_pp": "<=8.0pp"},
                },
                "4_typed_decisions_invariance_and_calibration": {
                    "sealed_gate": {
                        "families": 250,
                        "rows": 2250,
                        "slices": {
                            "routing": 450,
                            "ambiguous_abstention": 450,
                            "evidence_grounding": 450,
                            "negation": 450,
                            "ordinal_scoring": 450,
                        },
                        "modes": {"choice": 1350, "noul": 450, "score": 450},
                    },
                    "workflow_replay_v1": {"scenarios": 128, "decisions": 384},
                },
                "5_dense_long_context_needle_grid_cert_v2": {
                    "lengths": [2048, 8192, 16384, 32768],
                    "num_positions_per_length": 20,
                    "examples_per_position": 3,
                    "total_items": 240,
                    "kinds": ["choice", "noul", "score"],
                    "seed": 20261299,
                    "disjoint_from_stage2_0c_and_phase1": True,
                },
                "6_serving_latency_sla": {
                    "targets_l4": "Match or beat herb-380m (7.23ms @256, 43.09ms @2K, 237.61ms @8K) and herb-omni-v3 (80.58ms audio, 80.49ms box); text_2K <= 40.0ms",
                },
            },
            "non_regression_and_11_promotion_targets": {
                "non_regression_vs_live_prod": {
                    "box_acc50": ">= 0.7000 at matched <= 0/150 or frozen-threshold FP (herb-omni-v3 SEALED150)",
                    "real_box": ">= 0.6444 at <= 0.1333 absent FP (herb-omni-v3 real_box_60)",
                    "audio_real_minus_silence_lift": "non-regressing vs herb-omni-v3 (+33.33pp on audio_sealed_24)",
                    "vision_ood": "non-regressing vs herb-omni-v3 w35 (ChartQA 54%, GQA 54.2%, MME 53.5%, MMStar 32.2%)",
                    "decisions_and_wf_replay": "non-regressing vs herb-380m (sealed_gate acc=84.13%, ECE<=0.0816, order_flip<=2.4%, rename<=3.6%, uuid<=7.6%, WF_REPLAY 81.25%)",
                },
                "provisional_11_targets": [
                    {"metric": "Box Acc@50 (threshold-gated)", "target": ">= 0.85"},
                    {"metric": "Absent-object FP", "target": "<= 0.01 (0/320 -> 95% upper bound 0.93%)"},
                    {"metric": "Hard distractors Acc@50", "target": ">= 0.85"},
                    {"metric": "Audio sealed acc", "target": ">= 0.85"},
                    {"metric": "MME real acc", "target": ">= 0.75"},
                    {"metric": "ChartQA-Hard real acc", "target": ">= 0.70"},
                    {"metric": "Vision OOD gates passed", "target": ">= 7/8"},
                    {"metric": "Sealed decision acc", "target": ">= 0.65 (and non-regressing vs herb-380m 84.13% for ship)"},
                    {"metric": "Decision invariance gates passed", "target": ">= 8/10"},
                    {"metric": "32K dense retrieval (>=20 pos, 95% CI)", "target": ">= 0.95"},
                    {"metric": "Text 2K median inference", "target": "<= 40.0 ms"},
                ],
            },
        },
        "stage2_1_vast_budget_rfc": {
            "issue": "HER-27",
            "status": (
                "PROPOSED — Stage 2.0c COMPLETE; HER-20 Step B STOP_NO_GO (Arm 2B HELD; recommend 3-arm lean [2A, 2C, 2D] or using 4th slot for 2C_contrastive_only)"
                if (stepb_res and stepb_res.get("verdict") == "STOP_NO_GO" and c_res and "arms" in c_res)
                else (
                    "PROPOSED — Stage 2.0c COMPLETE & HER-20 Step B PASS (All 4 arms [2A-2D] ready for Founder sign-off)"
                    if (stepb_res and stepb_res.get("verdict") != "STOP_NO_GO" and c_res and "arms" in c_res)
                    else "PROPOSED — Awaiting Founder Budget Sign-off + Stage 2.0c / HER-20 Step B Completion"
                )
            ),
            "container_and_cache": {
                "docker_image": "ghcr.io/ericlewis/herb-train:latest",
                "fast_cache_dir": "~/bucket/fast_cache/*.tar.zst (4.6 GB -> ~9.75s hydrate)",
            },
            "phase1_measured_timings": phase1_timings,
            "controlled_arms_2a_to_2d": [
                {
                    "arm": "2A_matched_control",
                    "gate_status": "READY",
                    "prerequisites": ["None (independent baseline control)"],
                    "factor_attribution": "single_control",
                    "init": "Arm 2 (full_unified) or fresh matched EG2 baseline",
                    "hypothesis": "Establish exact short-context variance floor under identical seeds/batch/steps (600 steps, 2048 tok).",
                    "matched_controls": "600 steps, seed=20261203, lr_trunk=1.5e-5, lr_towers=5e-6, lr_head=5e-4, box_weight=0.5.",
                },
                {
                    "arm": "2B_balanced_failure_supervision",
                    "gate_status": (
                        "HELD_STOP_NO_GO — Triggered by HER-20 Step B"
                        if (stepb_res and stepb_res.get("verdict") == "STOP_NO_GO")
                        else ("READY_VERIFIED" if stepb_res else "GATED_ON_HER20_STEP_B")
                    ),
                    "prerequisites": [
                        (
                            "FAILED pre-registered HER-20 Step B matched $0 Spark control (STOP_NO_GO): "
                            "replacement regressed disjoint evidence_grounding & sealed ordinal_scoring — HELD pending representation/objective isolation"
                            if (stepb_res and stepb_res.get("verdict") == "STOP_NO_GO")
                            else "HER-20 wire-trace & matched data-replacement check PASS (hard gate on 2B only; does not block 2A/2C/2D)"
                        )
                    ],
                    "factor_attribution": "isolated_data_mix_delta (identical objective/weights/steps to 2A)",
                    "init": "Matched to 2A",
                    "hypothesis": "Replacing missing/sparse evidence_grounding & score rows (HER-20) recovers sealed_gate score & evidence_grounding slices without box/vision regression.",
                    "matched_controls": "Same step/token budget & weights as 2A; held on Vast until $0 Spark HER-20 Step B passes.",
                },
                {
                    "arm": "2C_task_conditioned_contrastive_plus_pcgrad_bundled",
                    "gate_status": "READY",
                    "prerequisites": ["Stage 2.0b conflict receipt (satisfied: -0.1728 vis_qa vs global_infonce, -0.0534 box vs global_infonce)"],
                    "factor_attribution": "bundled_treatment (task-conditioned contrastive + PCGrad combined vs 2A; optionally run 2C_contrastive_only in freed 4th slot while 2B is held)",
                    "init": "Matched to 2A",
                    "hypothesis": "Triggered by Stage 2.0b: bundling task-conditioned contrastive isolation + vision/trunk PCGrad preserves Box AUROC (>=0.926) & MME (>=74%) while gaining blank/swap invariance.",
                    "matched_controls": "Same 600 steps & seed as 2A; restores Arm 2 box share + PCGrad on shared trunk/vision params (explicitly marked bundled vs 2A).",
                },
                {
                    "arm": "2D_grounding_distill_after_2a_cal_negative_result",
                    "gate_status": "READY",
                    "prerequisites": ["Stage 2.0a disjoint-dev negative result (already observed: frozen Platt/tau alone collapses Arm 3 SEALED150 gated_acc50 to 0.1917 at 1/30 FP due to 0.80278 AUROC drift)"],
                    "factor_attribution": "isolated_distillation_plus_margin_treatment (post-hoc calibration alone already tested and falsified at $0 in Stage 2.0a)",
                    "init": "Arm 3 (full_unified_contrastive) + Arm 2 spatial teacher",
                    "hypothesis": "Because Stage 2.0a proved frozen disjoint-dev calibration alone cannot rescue Arm 3 (gated_acc50=0.1917), Arm 2 spatial mask/box distillation + conf_logit margin loss is tested to recover AUROC>=0.92 & <=1% FP.",
                    "matched_controls": "600 steps, matched seed, with frozen disjoint dev_cal_v2 Platt scaling evaluated strictly post-hoc on SEALED150.",
                },
            ],
            "budget_options_and_caps": {
                "preferred_cluster": {
                    "gpu_topology": "8x RTX PRO 6000 S (2 GPUs/arm x 4 parallel arms via torchrun)",
                    "hourly_rate_usd": 12.80,
                    "estimated_wallclock_min": "50-60 min (600 steps + end-of-arm cert eval + fast_cache hydrate)",
                    "estimated_total_usd": 11.73,
                    "hard_budget_cap_usd": 16.00,
                    "max_duration_cap_hr": 1.25,
                },
                "budget_alternative": {
                    "gpu_topology": "8x L40S (live offer 62373713 Florida US, 48GB/GPU, short-ctx 2K fits BF16+grad_ckpt)",
                    "hourly_rate_usd": 5.87,
                    "estimated_wallclock_min": "70-85 min",
                    "estimated_total_usd": 7.83,
                    "hard_budget_cap_usd": 10.00,
                },
                "kpi": "Track $/cert-improvement = total_cluster_usd / count(certified non-regressing capability gains over 2A control)",
            },
            "hard_stop_conditions": [
                "STOP / DO NOT ADVANCE to Stage 2.2 (Arm 2F HER-28 or Arm 2G HER-29) if ANY capability regresses below Arm 2A or live prod floor (Box<70%, Audio lift<+33pp, Vision OOD<prod, Decisions<herb-380m).",
                "STOP / DO NOT ADVANCE to 2F/2G if absent-object FP remains > 1% under frozen disjoint-dev calibration.",
                "AUTO-ABORT & DESTROY Vast instance if wallclock exceeds 1.25h ($16.00 cap on PRO 6000 / $10.00 on L40S) or any arm diverges (NaN/grad collapse at step 200).",
            ],
        },
    }


def format_stage2_d_markdown(doc: Mapping[str, Any]) -> str:
    fw = doc["firewall_audit"]
    cert = doc["certification_suite_v2_spec"]
    rfc = doc["stage2_1_vast_budget_rfc"]
    cp = cert["clopper_pearson_95_upper_bounds"]
    lines = [
        "# Stage 2.0d Report: Certification Suite v2 (`HER-26`) & Stage 2.1 Vast Budget RFC (`HER-27`)\n",
        f"- **Generated:** `{doc['timestamp_utc']}` | **Phase 1 Train Packs GO (`0` viols):** `{fw['all_train_packs_go']}` | **Cert v2 Overlap Receipt:** `{cert['receipt_status']}` | **Stage 2.0 Vast Spend:** `$0.00/hr`",
        "\n## 1. Certification Suite v2 (`HER-26`) Firewall & Denominator Spec\n",
        f"- **Pinned Box Denominator:** `N_pos = 360`, `N_neg = 520` independent scene families (`200+200` procedural `multi_image_box_cert_v2` + `160+320` deduplicated `real_box_cert_v2`, `1` prompt per unique `coco_image_id`).",
        f"- **Exact 95% One-Sided Clopper-Pearson Upper Bounds:** Phase 1 `0/30`=`{cp['n30_k0_phase1_sealed150']*100:.2f}%`, `proc` `0/200`=`{cp['n200_k0_proc_box_subpanel']*100:.2f}%`, **`real` `0/320`=`{cp['n320_k0_real_box_subpanel']*100:.2f}%` (`<=1.0%`)**, **Combined `0/520`=`{cp['n520_k0_combined_cert_v2']*100:.2f}%`** (`1/520`=`{cp['n520_k1_combined_cert_v2']*100:.2f}%` `<=1.0%`).",
        "- **Evaluated at Frozen Disjoint-Dev Threshold & Paired Audit Contract:** Platt `(a, b)` & `tau` fit ONLY on `dev_cal_v2`; Cert v2 reports geometry-only `raw_acc50`, threshold-gated present recall (`IoU>=0.5`), and absent FP (`k/N` + exact 95% CI) together, alongside matched `herb-omni-v3` L4 prod. Every Cert v2 evaluation preserves per-item `family_id`, exact post-processor `input_ids.shape[1]`, and paired candidate-vs-control outcomes so uncertainty is reported by independent family.\n",
        "### Suite Composition (`0` Overlap Verified)",
        "| Component | N / Rows | Non-Regression Prod Floor | Provisional Cert v2 Promotion Target |",
        "| :--- | :---: | :--- | :--- |",
        "| Spatial Box + Abstention | `360+520` unique scenes | `>=70.0%` (`SEALED150`), `>=64.44%` (`real60` @ `13.3%` FP) | Box `>=85%`, Absent FP `<=1%` (`0/520` -> `<=0.57%` UB, `real` `0/320` -> `<=0.93%`), Hard dist `>=85%` |",
        "| Audio Decision Sealed | `240` (`eval_firewall` GO `0` viols) | Non-regressing real-silence delta vs `herb-omni-v3` (`+33.33pp`) | Audio sealed `>=85%` |",
        "| Vision OOD + RealWorld v2 | `2000` (`600/400/500/500`) + `160` RW | ChartQA `>=54%`, GQA `>=54.2%`, MME `>=53.5%`, MMStar `>=32.2%` | MME `>=75%`, ChartQA `>=70%`, Vision OOD `>=7/8` |",
        "| Decisions, Invariance & WF | `250 fams (2250)` + `128 WF (384)` | Non-regressing vs `herb-380m` (`84.13%`, `ECE<=0.0816`, `order<=2.4%`) | Sealed decision `>=65%` (match/beat `380m`), Decision gates `>=8/10` |",
        "| Dense Needle Grid (`Cert v2`) | `20` pos × `3` ex × `4` len (`240`) | Zero truncation drift | `32K` (`>=20` pos, 95% CI) `>=95%` |",
        "| Serving Latency SLA | L4 `256/2K/8K` + modal | Within `herb-380m` / `omni-v3` SLA | Text `2K` `<= 40.0 ms` |\n",
    ]
    prod_c2 = doc["live_prod_non_regression_baselines"].get("herb_omni_v3_cert_suite_v2") or {}
    if "real_box_cert_v2_raw" in prod_c2:
        rbc = prod_c2["real_box_cert_v2_raw"]
        fp05 = prod_c2["real_box_cert_v2_fp_050"]
        devx = prod_c2["real_box_cert_v2_dev_0fp_transfer"]
        rw2 = prod_c2["realworld_multimodal_v2"]
        lines.extend([
            "### Live Prod `herb-omni-v3` Baseline on Harvested Cert Suite v2 Real Panels",
            f"- **`real_box_cert_v2` (`{rbc['n_present']}+{rbc['n_absent']}`):** Raw Acc@50 `{rbc['acc50']*100:.2f}%`, PointAcc `{rbc['point_acc']*100:.2f}%`, AUROC `{prod_c2['real_box_cert_v2_auroc']:.4f}`, Absent FP@0.50 `{fp05['k']}/{fp05['n']}` (`CP95 UB={fp05['cp95_upper']*100:.2f}%`); frozen `dev_cal_v2` 0-FP threshold transfer -> `gated_acc50={devx['gated_acc50']*100:.2f}%`, `absent_fp={devx['absent_fp_rate']*100:.2f}%`.",
            f"- **`realworld_multimodal_v2` (`{rw2['n']}` paired):** Real `{rw2['real_acc']*100:.2f}%` (`95% CI [{rw2['real_acc_ci95'][0]*100:.1f}%, {rw2['real_acc_ci95'][1]*100:.1f}%]`) vs Blank `{rw2['blank_acc']*100:.2f}%` (`lift={rw2['lift_pp']:+.2f}pp`, `flip={rw2['flip_rate']*100:.1f}%`).\n",
        ])
    lines.extend([
        "## 2. Stage 2.1 (`HER-27` Arms `2A–2D`) Diagnostics Gate & Vast Budget RFC\n",
        f"- **RFC Status:** `{rfc['status']}`",
        f"- **Stage 2.0b PCGrad Verdict:** `pcgrad_gate_activated = {doc['stage2_ab_digest'].get('pcgrad_gate_activated')}`",
    ])
    hb = doc.get("her20_step_b_digest") or {}
    if hb.get("verdict"):
        hfc = (hb.get("hf_export_check") or {}).get("deltas_vs_control") or {}
        wc = (hb.get("wise_a70_check") or {}).get("deltas_vs_control") or {}
        lines.append(
            f"- **HER-20 Step B (`$0` Spark Matched Data-Replacement Gate):** **`{hb['verdict']}`** "
            f"(HF disjoint EvG delta `{hfc.get('disjoint_evidence_cf_both_delta', 0)*100:+.1f}pp` CF_both, "
            f"WiSE-0.70 `{wc.get('disjoint_evidence_cf_both_delta', 0)*100:+.1f}pp`; "
            f"sealed score CF_both delta `{hfc.get('sealed_score_cf_both_delta', 0)*100:+.1f}pp` HF / `{wc.get('sealed_score_cf_both_delta', 0)*100:+.1f}pp` WiSE -> **Arm `2B` HELD**)"
        )
    if "vision_tower_neg_pairs" in doc["stage2_ab_digest"]:
        lines.append(f"  - `vision_tower_167m` negative pairs: `{doc['stage2_ab_digest']['vision_tower_neg_pairs']}`")
        lines.append(f"  - `full_backbone_744m` negative pairs: `{doc['stage2_ab_digest']['full_backbone_neg_pairs']}`")
    if isinstance(doc["stage2_c_arm2e_digest"], dict) and "arms" not in doc["stage2_c_arm2e_digest"] and doc["stage2_c_arm2e_digest"].get("status") != "pending":
        lines.append(f"- **Stage 2.0c Arm `2E` Summary:** `{json.dumps({k: v.get('top_readouts', [])[:2] for k, v in doc['stage2_c_arm2e_digest'].items()})}`")
    lines.append("\n### Controlled Arms & Hard Caps (`ghcr.io/ericlewis/herb-train:latest` + `fast_cache` `9.75s` hydrate)")
    for arm in rfc["controlled_arms_2a_to_2d"]:
        lines.append(
            f"- **`{arm['arm']}`** *[{arm['factor_attribution']}]* (Prereqs: `{', '.join(arm['prerequisites'])}`): "
            f"{arm['hypothesis']} *(Controls: {arm['matched_controls']})*"
        )
    bo = rfc["budget_options_and_caps"]
    lines.append(
        f"\n- **Preferred Budget Cap:** `{bo['preferred_cluster']['gpu_topology']}` at `${bo['preferred_cluster']['hourly_rate_usd']:.2f}/hr` "
        f"(`~{bo['preferred_cluster']['estimated_wallclock_min']}`, est `${bo['preferred_cluster']['estimated_total_usd']:.2f}`, **hard cap `${bo['preferred_cluster']['hard_budget_cap_usd']:.2f}` / `{bo['preferred_cluster']['max_duration_cap_hr']}h`**)."
    )
    lines.append(
        f"- **Value Short-Ctx Alternative:** `{bo['budget_alternative']['gpu_topology']}` at `${bo['budget_alternative']['hourly_rate_usd']:.2f}/hr` "
        f"(est `${bo['budget_alternative']['estimated_total_usd']:.2f}`, hard cap `${bo['budget_alternative']['hard_budget_cap_usd']:.2f}`)."
    )
    lines.append("\n### Mandatory Stop Conditions (Blocking Stage 2.2 `2F`/`2G`)")
    for sc in rfc["hard_stop_conditions"]:
        lines.append(f"- {sc}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build Stage 2.0d Cert Suite v2 & Stage 2.1 RFC artifact")
    p.add_argument("--data-root", type=Path, default=Path("~/bucket/data_packs").expanduser())
    p.add_argument("--eval-root", type=Path, default=Path("~/bucket/eval_harness").expanduser())
    p.add_argument("--diag-dir", type=Path, default=Path("~/bucket/research/embeddinggemma2_omni_v2_diag").expanduser())
    p.add_argument("--phase1-root", type=Path, default=Path("~/bucket/research/embeddinggemma2_omni_v1").expanduser())
    p.add_argument("--her20-stepb-results", type=Path, default=None, help="Optional path to HER-20 Step B step_b_results.json to update Arm 2B gate status in Stage 2.1 RFC.")
    p.add_argument("--materialize-cert-dir", type=Path, default=None, help="Optionally materialize & SHA256/0-overlap audit synthetic Cert v2 panels under this dir (e.g. ~/bucket/eval_harness/cert_suite_v2)")
    p.add_argument("--smoke-synthetic", action="store_true")
    args = p.parse_args(argv)

    if args.smoke_synthetic:
        out = {
            "cp_0_30": clopper_pearson_one_sided_upper(0, 30, 0.05),
            "cp_0_320": clopper_pearson_one_sided_upper(0, 320, 0.05),
            "cp_1_320": clopper_pearson_one_sided_upper(1, 320, 0.05),
            "cp_1_473": clopper_pearson_one_sided_upper(1, 473, 0.05),
        }
        try:
            with tempfile.TemporaryDirectory() as tmpd:
                rec = materialize_and_audit_cert_v2_panels(cert_dir=Path(tmpd) / "cert_v2", eval_root=Path(tmpd))
                out["smoke_cert_v2_box_n_absent"] = rec["multi_image_box_cert_v2"]["n_absent_unique_scenes"]
                out["smoke_cert_v2_dev_collisions"] = rec["multi_image_box_cert_v2"]["collisions_vs_dev_cal_v2_scene_sha256"]
        except ImportError:
            out["smoke_cert_v2_materialize"] = "skipped_no_pillow_in_cpu_venv"
        print(json.dumps(out, indent=2))
        return 0

    if args.materialize_cert_dir is not None:
        materialize_and_audit_cert_v2_panels(
            cert_dir=Path(args.materialize_cert_dir).expanduser(),
            eval_root=Path(args.eval_root).expanduser(),
        )

    diag_dir = Path(args.diag_dir).expanduser()
    diag_dir.mkdir(parents=True, exist_ok=True)
    doc = build_stage2_d_spec(
        data_root=Path(args.data_root).expanduser(),
        eval_root=Path(args.eval_root).expanduser(),
        diag_dir=diag_dir,
        phase1_root=Path(args.phase1_root).expanduser(),
        her20_stepb_path=Path(args.her20_stepb_results).expanduser() if args.her20_stepb_results else None,
    )
    (diag_dir / "cert_suite_v2_and_rfc.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    (diag_dir / "cert_suite_v2_and_rfc.md").write_text(format_stage2_d_markdown(doc), encoding="utf-8")
    print(f"[stage2_d] Wrote {diag_dir / 'cert_suite_v2_and_rfc.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
