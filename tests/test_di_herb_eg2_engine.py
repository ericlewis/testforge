"""Unit tests for `HerbEG2Engine`, EG2 thermometer calibration, and OOD safety guardrails."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from scripts.calibrate_eg2 import (
    align_target_vector,
    assert_zero_manifest_overlap,
    fit_and_gate_eg2_calibrator,
)
from testforge.calibration.calibrator import LogCardinalityTemperatureCalibrator
from testforge.core.types import TYPE_CHOICE, TYPE_NOUL, TYPE_SCORE, softmax_np
from testforge.eval.di_herb_eg2_engine import HerbEG2Engine, Unsupported
from testforge.modeling.herb_embeddinggemma2 import (
    HerbEmbeddingGemma2Config,
    apply_eg2_type_calibrator,
    prepare_eg2_decision_batch,
)


class _DummyOffsetTokenizer:
    image_token = "<|image|>"
    audio_token = "<|audio|>"

    def __call__(
        self,
        text: list[str],
        padding: bool = True,
        return_offsets_mapping: bool = True,
        return_tensors: str = "pt",
        **_kwargs: Any,
    ) -> dict[str, Any]:
        max_len = max(max(1, len(s) // 4 + 2) for s in text)
        ids = []
        masks = []
        offsets = []
        for s in text:
            # 1 token per 4 chars so max_seq_len=64 triggers cleanly on >256-char state
            tok_n = max(2, (len(s) + 3) // 4)
            row_ids = [10 + (i % 50) for i in range(tok_n)]
            row_off = [(i * 4, min(len(s), (i + 1) * 4)) for i in range(tok_n)]
            pad = max_len - tok_n
            ids.append(row_ids + [0] * pad)
            masks.append([1] * tok_n + [0] * pad)
            offsets.append(row_off + [(0, 0)] * pad)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "offset_mapping": torch.tensor(offsets, dtype=torch.long),
        }


class _DummyEG2Model:
    def __init__(self, *, cal_a=(0.0, 0.0, 0.0), cal_b=(0.0, 0.0, 0.0)) -> None:
        self.config = HerbEmbeddingGemma2Config(cal_a=list(cal_a), cal_b=list(cal_b))
        self.calls: list[dict[str, Any]] = []

    def eval(self) -> "_DummyEG2Model":
        return self

    def __call__(
        self,
        *,
        mode: str,
        model_inputs: dict[str, Any],
        question_spans: list[tuple[int, int]],
        option_spans: list[list[tuple[int, int]]],
        q_types: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        assert mode == "decisions"
        self.calls.append(
            {
                "seq_len": int(model_inputs["input_ids"].shape[1]),
                "question_spans": list(question_spans),
                "option_spans": list(option_spans),
                "q_types": q_types.tolist(),
            }
        )
        bsz = len(option_spans)
        max_k = max(len(o) for o in option_spans)
        logits = torch.zeros((bsz, max_k), dtype=torch.float32)
        mask = torch.zeros((bsz, max_k), dtype=torch.bool)
        for bi, (qt, opts) in enumerate(zip(q_types.tolist(), option_spans)):
            k = len(opts)
            mask[bi, :k] = True
            if qt == TYPE_NOUL and k >= 2:
                # EG2 canonical slot order is ["false", "true"] -> make "true" (slot 1) higher
                logits[bi, 0] = -1.5
                logits[bi, 1] = 2.0
            else:
                for oi in range(k):
                    logits[bi, oi] = float(k - oi)
        return {"logits": logits, "opt_mask": mask}


def test_herb_eg2_engine_handles_choice_score_noul_and_no_truncation() -> None:
    dummy = _DummyEG2Model()
    proc = _DummyOffsetTokenizer()
    engine = HerbEG2Engine(
        model="/tmp/fake-eg2",
        max_seq_len=256,
        orders=2,
        calibrate=True,
        _model_instance=dummy,
        _processor=proc,
    )
    assert engine.max_seq_len == 256
    assert engine.on_overflow == "error"

    questions = {
        "q_choice": {"type": "choice", "instructions": "Pick one", "criteria": {"a": "Alpha", "b": "Beta"}},
        "q_verify": {"kind": "verify", "instructions": "Verified?"},
        "q_score": {"type": "score", "instructions": {"task": "Rate quality"}, "criteria": {"low": "Poor", "high": "Great"}},
    }
    resp, raw = engine({"summary": "clean state"}, questions)
    assert raw is None
    ans = resp["answers"]

    assert ans["q_choice"]["type"] == "choice"
    assert ans["q_choice"]["choice"] in ("a", "b")
    assert len(dummy.calls) >= 1
    assert len(ans["q_choice"]["probabilities"]) == 2

    # Verify R1 key lookup gives high p_true when slot 1 ("true") has higher logit
    assert ans["q_verify"]["type"] == "noul"
    assert ans["q_verify"]["value"] is True
    assert ans["q_verify"]["noul"] > 0.9
    assert pytest.approx(ans["q_verify"]["probabilities"]["true"] + ans["q_verify"]["probabilities"]["false"], abs=1e-6) == 1.0

    # Score non-numeric dict criteria must preserve caller keys on remap
    assert ans["q_score"]["type"] == "score"
    assert set(ans["q_score"]["probabilities"].keys()) == {"low", "high"}
    assert ans["q_score"]["score"] in ("low", "high")


def test_herb_eg2_engine_raises_unsupported_on_overflow_without_truncating() -> None:
    dummy = _DummyEG2Model()
    proc = _DummyOffsetTokenizer()
    engine = HerbEG2Engine(
        model="/tmp/fake-eg2",
        max_seq_len=32,
        _model_instance=dummy,
        _processor=proc,
    )
    long_state = "token " * 120
    with pytest.raises(Unsupported, match="exceeds max_seq_len=32"):
        engine(long_state, {"q1": {"type": "noul", "instructions": "True?"}})
    # Model forward must NOT have run on overflowed input
    assert dummy.calls == []


def test_apply_eg2_type_calibrator_matches_fp64_reference() -> None:
    cal_a = [0.25, 0.30, -0.10]
    cal_b = [0.15, 0.05, 0.0]
    logits = torch.tensor([[2.0, 1.0, 0.5, 0.0], [1.2, -0.4, 0.8, 0.0], [-1.0, 2.5, 0.0, 0.0]])
    q_types = torch.tensor([0, 1, 2])
    opt_mask = torch.tensor(
        [
            [True, True, True, True],
            [True, True, True, False],
            [True, True, False, False],
        ]
    )
    scaled = apply_eg2_type_calibrator(logits, q_types, opt_mask, cal_a, cal_b)
    ref_cal = LogCardinalityTemperatureCalibrator(cal_a, cal_b)
    for row_i, (qt, k) in enumerate([(0, 4), (1, 3), (2, 2)]):
        p_torch = torch.softmax(scaled[row_i, :k], dim=-1).numpy()
        p_ref = ref_cal.calibrate_probs(logits[row_i, :k].numpy(), qt)
        assert np.allclose(p_torch, p_ref, atol=1e-6)


def test_calibration_guardrails_block_score_inversion_and_ood_regression(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    fit_z, fit_y, fit_t = [], [], []
    # High-confidence small ordinal score split that would invert unconstrained T < 1
    for _ in range(90):
        z = np.array([2.4, -0.5, -1.8, -2.5], dtype=np.float64)
        y = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        fit_z.append(z.tolist())
        fit_y.append(y.tolist())
        fit_t.append(TYPE_SCORE)
    # Overconfident choice split (needs T > 1)
    for k in (2, 6):
        for _ in range(120):
            z_true = rng.normal(0.0, 1.4, size=k)
            p_true = softmax_np(z_true)
            fit_z.append((z_true * 2.2).tolist())
            fit_y.append(p_true.tolist())
            fit_t.append(TYPE_CHOICE)
    # Slightly miscalibrated noul split on fit, but inverted on OOD -> OOD gate reverts noul while keeping choice!
    for _ in range(80):
        fit_z.append([-3.0, 3.0])
        fit_y.append([0.0, 1.0])
        fit_t.append(TYPE_NOUL)

    ood_choice_z, ood_choice_y, ood_choice_t = [], [], []
    for k in (2, 6):
        for _ in range(100):
            z_true = rng.normal(0.0, 1.4, size=k)
            p_true = softmax_np(z_true)
            ood_choice_z.append((z_true * 2.2).tolist())
            ood_choice_y.append(p_true.tolist())
            ood_choice_t.append(TYPE_CHOICE)

    ood_score_z, ood_score_y, ood_score_t = [], [], []
    for _ in range(80):
        # Hard OOD score cases where low T would explode NLL
        ood_score_z.append([2.0, 1.9, -1.0, -2.0])
        ood_score_y.append([0.0, 1.0, 0.0, 0.0])
        ood_score_t.append(TYPE_SCORE)

    ood_noul_z = [[-0.2, 0.2] for _ in range(80)]
    ood_noul_y = [[0.45, 0.55] for _ in range(80)]
    ood_noul_t = [TYPE_NOUL] * 80

    final_cal, report = fit_and_gate_eg2_calibrator(
        fit_logits=fit_z,
        fit_targets=fit_y,
        fit_qtypes=fit_t,
        fit_weights=None,
        ood_splits={
            "ood_choice": (ood_choice_z, ood_choice_y, ood_choice_t),
            "ood_score": (ood_score_z, ood_score_y, ood_score_t),
            "ood_noul": (ood_noul_z, ood_noul_y, ood_noul_t),
        },
    )
    # Guardrail 1: score cal_a[1] >= 0.0 & cal_b[1] >= 0.0 (never sharpens score!)
    assert report["raw_candidate_params"]["cal_a"][1] >= 0.0
    assert final_cal.a[1] >= 0.0
    assert final_cal.b[1] >= 0.0
    # Guardrail 2: choice improved OOD NLL & stayed active
    assert report["primitive_checks"]["choice"]["kept"] is True
    assert report["gate_passed"] is True

    # Guardrail 3: noul alignment matches canonical ["false", "true"] slot order
    proc = _DummyOffsetTokenizer()
    batch = prepare_eg2_decision_batch(
        proc,
        [{"state": "s", "question": "q?", "options": {"true": "yes", "false": "no"}, "kind": "noul"}],
    )
    assert batch["opt_keys"][0] == ["false", "true"]
    assert align_target_vector({"true": 0.9, "false": 0.1}, "noul", batch["opt_keys"][0]) == pytest.approx([0.1, 0.9])

    # Overlap check catches duplicates
    assert assert_zero_manifest_overlap([{"state": "a", "question": "q1"}], set(), split_name="ok") == 0
    manifest = tmp_path / "blocked.json"
    manifest.write_text(json.dumps([{"state": "a", "question": "q1"}]), encoding="utf-8")
    from scripts.calibrate_eg2 import collect_blocked_fingerprints

    blocked = collect_blocked_fingerprints([manifest])
    with pytest.raises(RuntimeError, match="Firewall violation"):
        assert_zero_manifest_overlap([{"state": "a", "question": "q1"}], blocked, split_name="leak")


def test_herb_eg2_engine_unpacks_load_eg2_checkpoint_tuple(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    dummy = _DummyEG2Model(cal_a=[0.1, 0.0, 0.0], cal_b=[0.0, 0.0, 0.0])
    proc = _DummyOffsetTokenizer()
    seen: list[dict[str, Any]] = []

    def _fake_load(ckpt_dir, *, fallback_backbone_path, dtype, device):
        seen.append({"ckpt_dir": ckpt_dir, "fallback": fallback_backbone_path, "dtype": dtype, "device": str(device)})
        return dummy, proc

    monkeypatch.setattr("testforge.eval.di_herb_eg2_engine.load_eg2_checkpoint", _fake_load)
    engine = HerbEG2Engine(model=str(ckpt), device="cpu", dtype="float32", max_seq_len=128)
    assert len(seen) == 1
    assert engine.provenance["cal_a"] == [0.1, 0.0, 0.0]
    resp, _ = engine("s", {"q": {"type": "noul", "instructions": "True?"}})
    assert resp["answers"]["q"]["value"] is True


def test_collect_blocked_fingerprints_fails_closed_on_invalid_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    from scripts.calibrate_eg2 import collect_blocked_fingerprints

    valid = tmp_path / "valid.jsonl"
    valid.write_text(json.dumps({"state": "s0", "question": "q0"}) + "\n", encoding="utf-8")
    assert len(collect_blocked_fingerprints([valid])) == 1

    # 1. Missing manifest path
    missing = tmp_path / "missing_manifest.jsonl"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        collect_blocked_fingerprints([missing])
    with pytest.raises(FileNotFoundError, match="does not exist"):
        collect_blocked_fingerprints([valid, missing])

    # 2. Non-file manifest path (directory)
    non_file = tmp_path / "dir_manifest"
    non_file.mkdir()
    with pytest.raises(ValueError, match="not a regular file"):
        collect_blocked_fingerprints([non_file])

    # 3. Unreadable / corrupt manifest inputs (bad JSON, non-UTF8, permission error)
    malformed = tmp_path / "malformed.jsonl"
    malformed.write_text("{not-valid-json\n", encoding="utf-8")
    with pytest.raises(ValueError):
        collect_blocked_fingerprints([malformed])

    bad_utf8 = tmp_path / "bad_utf8.jsonl"
    bad_utf8.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(UnicodeDecodeError):
        collect_blocked_fingerprints([bad_utf8])

    unreadable = tmp_path / "unreadable.jsonl"
    unreadable.write_text(json.dumps({"state": "s", "question": "q"}) + "\n", encoding="utf-8")
    if os.geteuid() != 0:
        unreadable.chmod(0o000)
        try:
            with pytest.raises(PermissionError):
                collect_blocked_fingerprints([unreadable])
        finally:
            unreadable.chmod(0o644)
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **kw: (_ for _ in ()).throw(PermissionError("denied")))
    with pytest.raises(PermissionError, match="denied"):
        collect_blocked_fingerprints([valid])
    monkeypatch.undo()

    # 4. Empty / zero-usable-fingerprint manifest inputs
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="0 usable fingerprints"):
        collect_blocked_fingerprints([empty_file])

    empty_json = tmp_path / "empty.json"
    empty_json.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="0 usable fingerprints"):
        collect_blocked_fingerprints([empty_json])

    no_q = tmp_path / "no_question.jsonl"
    no_q.write_text(json.dumps({"id": "case_0", "state": "only_state"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="0 usable fingerprints"):
        collect_blocked_fingerprints([no_q])
    with pytest.raises(ValueError, match="0 usable fingerprints"):
        collect_blocked_fingerprints([valid, no_q])


def test_eg2_modality_aware_calibrator_honors_explicit_unscaled_and_mixed_batches() -> None:
    from PIL import Image
    from testforge.modeling.herb_embeddinggemma2 import (
        apply_eg2_modality_type_calibrator,
        infer_eg2_item_modality,
        resolve_eg2_modality_calibrator,
    )

    # Legacy config omits modality fields -> to_dict preserves backward schema, falls back to text cal_a/b
    legacy_cfg = HerbEmbeddingGemma2Config(cal_a=[0.4, 0.0, 1.2], cal_b=[0.1, 0.0, 0.0])
    assert "audio_cal_a" not in legacy_cfg.to_dict()
    assert resolve_eg2_modality_calibrator(legacy_cfg, "audio") == ([0.4, 0.0, 1.2], [0.1, 0.0, 0.0])

    # Explicit audio_cal_a=[0,0,0] keeps audio unscaled while text stays calibrated
    mod_cfg = HerbEmbeddingGemma2Config(
        cal_a=[0.4, 0.0, 1.2],
        cal_b=[0.1, 0.0, 0.0],
        vision_cal_a=[0.2, 0.0, 0.3],
        vision_cal_b=[0.0, 0.0, 0.0],
        audio_cal_a=[0.0, 0.0, 0.0],
        audio_cal_b=[0.0, 0.0, 0.0],
    )
    assert mod_cfg.to_dict()["audio_cal_a"] == [0.0, 0.0, 0.0]
    assert resolve_eg2_modality_calibrator(mod_cfg, "text") == ([0.4, 0.0, 1.2], [0.1, 0.0, 0.0])
    assert resolve_eg2_modality_calibrator(mod_cfg, "vision") == ([0.2, 0.0, 0.3], [0.0, 0.0, 0.0])
    assert resolve_eg2_modality_calibrator(mod_cfg, "audio") == ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])

    img = Image.new("RGB", (8, 8), (10, 20, 30))
    wav = np.zeros(160, dtype=np.float32)
    assert infer_eg2_item_modality({"state": "txt"}) == "text"
    assert infer_eg2_item_modality({"images": [img]}) == "vision"
    assert infer_eg2_item_modality({"audio": wav}) == "audio"
    assert infer_eg2_item_modality({"images": img, "audio": wav}) == "omni_av"

    logits = torch.tensor([[2.0, 0.5], [-1.0, 2.5], [1.5, -0.5]], dtype=torch.float32)
    q_types = torch.tensor([2, 2, 0])
    opt_mask = torch.tensor([[True, True], [True, True], [True, True]])
    scaled = apply_eg2_modality_type_calibrator(
        logits, q_types, opt_mask, mod_cfg, ["text", "audio", "vision"]
    )
    # Text row 0 scaled by exp(1.2)
    p_text_ref = LogCardinalityTemperatureCalibrator([0.4, 0.0, 1.2], [0.1, 0.0, 0.0]).calibrate_probs(
        logits[0].numpy(), 2
    )
    assert np.allclose(torch.softmax(scaled[0], dim=-1).numpy(), p_text_ref, atol=1e-6)
    # Audio row 1 strictly unscaled
    assert torch.allclose(scaled[1], logits[1], atol=1e-7)
    # Vision row 2 scaled by exp(0.2)
    p_vis_ref = LogCardinalityTemperatureCalibrator([0.2, 0.0, 0.3], [0.0, 0.0, 0.0]).calibrate_probs(
        logits[2].numpy(), 0
    )
    assert np.allclose(torch.softmax(scaled[2], dim=-1).numpy(), p_vis_ref, atol=1e-6)


def test_fit_modality_aware_eg2_calibrators_isolates_and_reverts_failing_to_raw() -> None:
    from scripts.calibrate_eg2 import fit_modality_aware_eg2_calibrators

    # Text fit + OOD both overconfident -> text cal keeps non-zero scaling
    text_fit_z = [[3.0, -3.0] if i % 2 == 0 else [-3.0, 3.0] for i in range(60)]
    text_fit_y = [[0.9, 0.1] if i % 2 == 0 else [0.1, 0.9] for i in range(60)]
    text_fit_t = [TYPE_NOUL] * 60
    # Audio fit looks overconfident, but OOD is actually confident & 100% accurate -> non-sharpening reverts audio to [0,0,0]
    aud_fit_z = [[2.5, -2.5] for _ in range(40)]
    aud_fit_y = [[0.65, 0.35] for _ in range(40)]
    aud_ood_z = [[0.2, -0.2] for _ in range(40)]
    aud_ood_y = [[0.98, 0.02] for _ in range(40)]

    patch, rep = fit_modality_aware_eg2_calibrators(
        fit_by_modality={
            "text": (text_fit_z, text_fit_y, text_fit_t, None),
            "audio": (aud_fit_z, aud_fit_y, [TYPE_NOUL] * 40, None),
        },
        ood_splits_by_modality={
            "text": {"text_ood": (text_fit_z, text_fit_y, text_fit_t)},
            "audio": {"audio_ood": (aud_ood_z, aud_ood_y, [TYPE_NOUL] * 40)},
        },
    )
    assert rep["modalities"]["text"]["gate_passed"] is True
    assert patch["cal_a"][2] > 0.1
    assert patch["audio_cal_a"] == [0.0, 0.0, 0.0]
    assert patch["audio_cal_b"] == [0.0, 0.0, 0.0]
    assert rep["modalities"]["vision"]["verdict"] == "NO_DATA_EXPLICIT_UNSCALED"
    assert patch["vision_cal_a"] == [0.0, 0.0, 0.0]

    # Explicit keep_unscaled_modalities=("audio",) preserves [0,0,0] directly
    patch_keep, rep_keep = fit_modality_aware_eg2_calibrators(
        fit_by_modality={"text": (text_fit_z, text_fit_y, text_fit_t, None), "audio": (aud_fit_z, aud_fit_y, [TYPE_NOUL] * 40, None)},
        ood_splits_by_modality={"text": {"text_ood": (text_fit_z, text_fit_y, text_fit_t)}, "audio": {"audio_ood": (aud_ood_z, aud_ood_y, [TYPE_NOUL] * 40)}},
        keep_unscaled_modalities=("audio",),
    )
    assert rep_keep["modalities"]["audio"]["verdict"] == "EXPLICIT_UNSCALED"
    assert patch_keep["audio_cal_a"] == [0.0, 0.0, 0.0]
