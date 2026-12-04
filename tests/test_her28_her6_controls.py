"""Unit tests for HER-28 panel-comparable overlap audit and HER-6 counterfactual-pair grounding."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / "src"), str(_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_her6_counterfactual_grounding import (  # noqa: E402
    build_counterfactual_2k_8k_16k_pairs,
    score_counterfactual_pair,
    summarize_counterfactual_pairs,
)
from eval_her28_modality_cal_and_overlap import (  # noqa: E402
    audit_and_filter_calibration_pools,
    build_blocked_panel_index,
    select_her28_recommended_regime,
)


def _write_png(path: Path, rgb: tuple[int, int, int]) -> tuple[str, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (16, 16), rgb)
    im.save(path, format="PNG")
    raw_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    rgb_sha = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
    return raw_sha, rgb_sha


def _write_wav(path: Path, freq_hz: float) -> tuple[np.ndarray, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(1600, dtype=np.float32) / 16000.0
    wav = (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    sf.write(str(path), wav, 16000)
    read_wav, _ = sf.read(str(path), dtype="float32")
    pcm_sha = hashlib.sha256(np.ascontiguousarray(read_wav, dtype=np.float32).tobytes()).hexdigest()
    return read_wav, pcm_sha


def test_panel_comparable_overlap_catches_rgb_audio_pcm_and_text_collisions(tmp_path: Path) -> None:
    sg_path = tmp_path / "sealed_gate.jsonl"
    sg_path.write_text(json.dumps({"id": "sg_1", "state": "blocked text state", "question": "Blocked Q?"}) + "\n")

    cert_dir = tmp_path / "cert_suite_v2"
    rb_img = cert_dir / "real_box_cert_v2/images/rb_scene.png"
    rb_raw_sha, rb_rgb_sha = _write_png(rb_img, (11, 22, 33))
    (cert_dir / "real_box_cert_v2/manifest_cert_v2.jsonl").write_text(
        json.dumps(
            {
                "case_id": "rb_1",
                "coco_image_id": 999888,
                "scene_path": str(rb_img),
                "exemplar_path": str(rb_img),
                "scene_raw_sha256": rb_raw_sha,
                "scene_rgb_sha256": rb_rgb_sha,
                "instructions": "Locate.",
            }
        )
        + "\n"
    )
    mib_img = cert_dir / "multi_image_box_cert_v2/images/mib_scene.png"
    _write_png(mib_img, (44, 55, 66))
    (cert_dir / "multi_image_box_cert_v2/manifest_cert_v2.jsonl").write_text(
        json.dumps({"case_id": "mib_1", "scene_path": str(mib_img), "exemplar_path": str(mib_img), "category": "cat", "instructions": "Locate"})
        + "\n"
    )
    rw_img = cert_dir / "realworld_multimodal_v2/images/rw.png"
    rw_raw_sha, rw_rgb_sha = _write_png(rw_img, (77, 88, 99))
    (cert_dir / "realworld_multimodal_v2/manifest.jsonl").write_text(
        json.dumps({"item_id": "rw_1", "state": "<image>", "question": "Chart Q?", "image_raw_sha256": rw_raw_sha, "image_rgb_sha256": rw_rgb_sha})
        + "\n"
    )
    (cert_dir / "needle_32k_cert_v2_manifest.jsonl").write_text(json.dumps({"id": "n32_1", "case_seed": 42}) + "\n")

    conf_dir = tmp_path / "confirm_meta"
    for rel, row in (
        ("real_box_cert_v2_confirm/manifest_cert_v2.jsonl", {"case_id": "crb_1", "coco_image_id": 777666, "scene_raw_sha256": "c_raw", "scene_rgb_sha256": "c_rgb", "instructions": "Locate."}),
        ("multi_image_box_cert_v2_confirm/manifest_cert_v2_confirm.jsonl", {"case_id": "cmib_1", "scene_path": "s.png", "exemplar_path": "e.png", "category": "cat", "instructions": "Locate."}),
        ("realworld_multimodal_v2_confirm/manifest.jsonl", {"item_id": "crw_1", "state": "<image>", "question": "Confirm Chart Q?", "image_raw_sha256": "crw_raw", "image_rgb_sha256": "crw_rgb"}),
        ("needle_32k_confirm_manifest.jsonl", {"id": "cn32_1", "state": "confirm long text", "question": "Confirm Needle Q?"}),
    ):
        p = conf_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(row) + "\n")

    aud_dir = tmp_path / "audio_sealed"
    wav_path = aud_dir / "wavs/a1.wav"
    aud_wav, _ = _write_wav(wav_path, 440.0)
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": "aud_s1",
                    "split": "sealed_eval",
                    "source": "synth",
                    "family": "tone",
                    "task_type": "choice",
                    "question": "Tone count?",
                    "options_json": json.dumps({"a": "A", "b": "B"}),
                    "gold_key": "a",
                    "gold_idx": 0,
                    "audio_path": "wavs/a1.wav",
                    "image_path": None,
                    "infonce_caption": "tone",
                    "license": "synthetic",
                    "license_tier": "clean",
                    "audio_sha256": hashlib.sha256(wav_path.read_bytes()).hexdigest(),
                }
            ]
        ),
        aud_dir / "eval_sealed.parquet",
    )

    blocked = build_blocked_panel_index(
        sealed_gate_path=sg_path,
        cert_v2_dir=cert_dir,
        confirm_meta_dir=conf_dir,
        audio_sealed_dir=aud_dir,
    )
    clean_img = Image.new("RGB", (16, 16), (210, 211, 212))
    colliding_vis = Image.new("RGB", (16, 16), (77, 88, 99))  # exact RGB collision with rw_img!
    clean_wav = np.zeros(1600, dtype=np.float32)

    filtered, audit = audit_and_filter_calibration_pools(
        {
            "text_fit": [
                {"state": "blocked text state", "question": "Blocked Q?"},
                {"state": "confirm long text", "question": "Confirm Needle Q?"},
                {"state": "clean cal state", "question": "Clean Q?"},
            ],
            "vision_fit": [
                {"state": "", "question": "Different text Q", "images": [colliding_vis]},
                {"state": "", "question": "COCO Q", "images": [clean_img], "image_source": "COCO_val2014_000000777666.jpg"},
                {"state": "", "question": "Clean vis Q", "images": [clean_img]},
            ],
            "audio_fit": [
                {"state": "", "question": "Different audio Q", "audio": {"array": aud_wav}},
                {"state": "", "question": "Clean aud Q", "audio": {"array": clean_wav}},
            ],
        },
        blocked,
    )
    assert len(filtered["text_fit"]) == 1
    assert len(filtered["vision_fit"]) == 1
    assert len(filtered["audio_fit"]) == 1
    assert audit["pre_filter_collision_count"] == 5
    assert audit["post_filter_total_overlap"] == 0
    assert audit["pool_identity_coverage"]["vision_fit"]["has_image_rgb_hash_pct"] == 100.0
    assert audit["pool_identity_coverage"]["audio_fit"]["has_audio_pcm_hash_pct"] == 100.0


def test_counterfactual_pair_2k_8k_16k_builder_and_scoring_rule() -> None:
    class _ToyTokenizer:
        image_token = "<|image|>"
        audio_token = "<|audio|>"

        def __call__(self, text: list[str], padding: bool = True, return_offsets_mapping: bool = True, return_tensors: str = "pt", **_kw: Any) -> dict[str, Any]:
            import torch

            rows_ids = []
            rows_off = []
            for s in text:
                words = s.split()
                pos = 0
                ids = []
                offs = []
                for wi, w in enumerate(words):
                    idx = s.find(w, pos)
                    if idx < 0:
                        idx = pos
                    ids.append(100 + (abs(hash(w)) % 5000))
                    offs.append((idx, idx + len(w)))
                    pos = idx + len(w)
                rows_ids.append(ids)
                rows_off.append(offs)
            mx = max(len(r) for r in rows_ids)
            return {
                "input_ids": torch.tensor([r + [0] * (mx - len(r)) for r in rows_ids], dtype=torch.long),
                "attention_mask": torch.tensor([[1] * len(r) + [0] * (mx - len(r)) for r in rows_ids], dtype=torch.long),
                "offset_mapping": torch.tensor([r + [(0, 0)] * (mx - len(r)) for r in rows_off], dtype=torch.long),
            }

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return " ".join(str(x) for x in ids)

    class _ToyProc:
        def __init__(self) -> None:
            self.image_token = "<|image|>"
            self.audio_token = "<|audio|>"
            self.tokenizer = _ToyTokenizer()

        def __call__(self, text: list[str], **kw: Any) -> dict[str, Any]:
            return self.tokenizer(text, **kw)

    proc = _ToyProc()
    toy_cells = (
        ("short", "control_a", 120),
        ("2k", "beginning", 260),
        ("2k", "middle", 260),
        ("2k", "end", 260),
    )
    pairs = build_counterfactual_2k_8k_16k_pairs(proc, max_seq_len=2048, pairs_per_cell=4, cell_targets=toy_cells)
    assert len(pairs) == len(toy_cells) * 4
    short_p = [p for p in pairs if p["tier"] == "short"][0]
    b, cf = short_p["base"], short_p["counterfactual"]
    assert b["options"] == cf["options"]
    assert b["question"] == cf["question"]
    assert b["gold_key"] != cf["gold_key"]
    b_pre, b_post = b["state"].split(b["decisive_line"], 1)
    c_pre, c_post = cf["state"].split(cf["decisive_line"], 1)
    assert b_pre == c_pre and b_post == c_post

    # Scoring rule: MUST get both correct AND flip prediction
    ok_pair = score_counterfactual_pair(
        {"gold_key": "opt_a", "pred_key": "opt_a", "probs_by_key": {"opt_a": 0.8, "opt_b": 0.2}},
        {"gold_key": "opt_b", "pred_key": "opt_b", "probs_by_key": {"opt_a": 0.1, "opt_b": 0.9}},
    )
    assert ok_pair["pair_grounded"] is True
    assert ok_pair["cf_gold_prob_shift"] == 0.7

    # Constant opt_a bias: base correct, counterfactual still picks opt_a -> FAILS
    stuck_pair = score_counterfactual_pair(
        {"gold_key": "opt_a", "pred_key": "opt_a", "probs_by_key": {"opt_a": 0.9, "opt_b": 0.1}},
        {"gold_key": "opt_b", "pred_key": "opt_a", "probs_by_key": {"opt_a": 0.9, "opt_b": 0.1}},
    )
    assert stuck_pair["base_correct"] is True
    assert stuck_pair["cf_correct"] is False
    assert stuck_pair["any_flip"] is False
    assert stuck_pair["pair_grounded"] is False

    # Base wrong + counterfactual flips to wrong answer -> FAILS
    summary = summarize_counterfactual_pairs(
        [
            {**ok_pair, "base_tokens": 2000, "cf_tokens": 2000},
            {**stuck_pair, "base_tokens": 2000, "cf_tokens": 2000},
        ]
    )
    assert summary["n_pairs"] == 2
    assert summary["paired_flip_accuracy"] == 0.5
    assert summary["base_acc"] == 1.0
    assert summary["cf_target_acc"] == 0.5


def test_select_her28_recommended_regime_rejects_saturated_small_mm_fits() -> None:
    regimes = {
        "raw_uncalibrated": {
            "disjoint_ood_eval": {"text": {"overall": {"ece": 0.085, "soft_nll": 0.953}}},
        },
        "text_cal_keep_mm_unscaled": {
            "config_patch": {
                "cal_a": [0.504, 0.394, 1.346],
                "cal_b": [-0.029, 0.0, 0.0],
                "vision_cal_a": [0.0, 0.0, 0.0],
                "vision_cal_b": [0.0, 0.0, 0.0],
                "audio_cal_a": [0.0, 0.0, 0.0],
                "audio_cal_b": [0.0, 0.0, 0.0],
                "omni_cal_a": [0.0, 0.0, 0.0],
                "omni_cal_b": [0.0, 0.0, 0.0],
            },
            "disjoint_ood_eval": {"text": {"overall": {"ece": 0.0164, "soft_nll": 0.890}}},
        },
        "modality_aware_keep_audio_unscaled": {
            "config_patch": {
                "vision_cal_a": [1.488, 0.0, 0.0],
                "vision_cal_b": [-0.808, 0.0, 0.0],
            },
            "fit_report": {"modalities": {"vision": {"gate_passed": True, "fit_summary": {"type_0": {"n": 350}, "type_2": {"n": 200}}}}},
        },
        "modality_aware_per_modality_nonsharp": {
            "config_patch": {
                "vision_cal_a": [1.488, 0.0, 0.0],
                "vision_cal_b": [-0.808, 0.0, 0.0],
                "audio_cal_a": [1.118, 0.0, 2.5],
                "audio_cal_b": [0.081, 0.0, 0.0],
                "omni_cal_a": [0.587, 0.0, 2.5],
                "omni_cal_b": [0.0, 0.0, 0.0],
            },
            "fit_report": {
                "modalities": {
                    "vision": {"gate_passed": True, "fit_summary": {"type_0": {"n": 350}, "type_2": {"n": 200}}},
                    "audio": {"gate_passed": True, "fit_summary": {"type_0": {"n": 450}, "type_2": {"n": 150}}},
                    "omni_av": {"gate_passed": True, "fit_summary": {"type_0": {"n": 200}, "type_2": {"n": 200}}},
                }
            },
        },
    }
    winner, details = select_her28_recommended_regime(regimes)
    assert winner == "text_cal_keep_mm_unscaled"
    assert details["modality_aware_per_modality_nonsharp"]["accepted"] is False
    assert details["modality_aware_per_modality_nonsharp"]["modality_checks"]["vision"]["n_fit"] == 550
    assert details["modality_aware_per_modality_nonsharp"]["modality_checks"]["audio"]["n_fit"] == 600
    assert details["modality_aware_per_modality_nonsharp"]["modality_checks"]["omni_av"]["n_fit"] == 400
    assert any("saturated_log_scale" in r for r in details["modality_aware_per_modality_nonsharp"]["modality_checks"]["audio"]["rejection_reasons"])
    assert any("excessive_bias_shift" in r for r in details["modality_aware_keep_audio_unscaled"]["modality_checks"]["vision"]["rejection_reasons"])

    # Well-conditioned large-N MM overrides ARE accepted if all pass bounds & support
    well_conditioned = {
        **regimes,
        "modality_aware_per_modality_nonsharp": {
            "config_patch": {
                "vision_cal_a": [0.4, 0.0, 0.6],
                "vision_cal_b": [0.02, 0.0, 0.0],
                "audio_cal_a": [0.2, 0.0, 0.3],
                "audio_cal_b": [0.01, 0.0, 0.0],
                "omni_cal_a": [0.15, 0.0, 0.25],
                "omni_cal_b": [0.0, 0.0, 0.0],
            },
            "fit_report": {
                "modalities": {
                    "vision": {"gate_passed": True, "fit_summary": {"type_0": {"n": 900}, "type_2": {"n": 600}}},
                    "audio": {"gate_passed": True, "fit_summary": {"type_0": {"n": 700}, "type_2": {"n": 500}}},
                    "omni_av": {"gate_passed": True, "fit_summary": {"type_0": {"n": 500}, "type_2": {"n": 500}}},
                }
            },
        },
    }
    winner2, details2 = select_her28_recommended_regime(well_conditioned)
    assert winner2 == "modality_aware_per_modality_nonsharp"
    assert details2["modality_aware_per_modality_nonsharp"]["accepted"] is True
