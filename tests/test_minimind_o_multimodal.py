"""Unit & integration tests for multimodal MiniMind-3o (`sensevoice_pure`, `multimodal_decision`, `export_hf`)."""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import wave
import zlib
from pathlib import Path

try:
    import numpy as np
    import torch
    import transformers  # noqa: F401
    from safetensors.torch import save_file as save_safetensors

    _HAS_DEPS = True
except ImportError:
    _HAS_DEPS = False

try:
    from PIL import Image as _PIL_Image  # noqa: F401

    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False


def _make_png_bytes(width: int = 32, height: int = 32, rgb: tuple[int, int, int] = (20, 120, 220)) -> bytes:
    pixel = bytes(rgb)
    raw_rows = b"".join(b"\x00" + (pixel * width) for _ in range(height))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_rows)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _make_wav_bytes(duration_s: float = 0.25, sample_rate: int = 16000, freq: float = 440.0) -> bytes:
    n_samples = max(1, int(round(duration_s * sample_rate)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples = [
            int(12000 * math.sin(2.0 * math.pi * freq * i / sample_rate))
            for i in range(n_samples)
        ]
        wf.writeframes(struct.pack(f"<{n_samples}h", *samples))
    return buf.getvalue()


class _TinyTokenizer:
    """Minimal deterministic byte-level HF-like tokenizer for fast CPU tests."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.sep_token_id = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids = [36 + (b % (self.vocab_size - 36)) for b in text.encode("utf-8")]
        return ids or [36]


def _write_tiny_fast_tokenizer(dst_dir: Path, vocab_size: int = 256) -> None:
    """Writes a real minimal `PreTrainedTokenizerFast` bundle (ByteLevel/WordLevel) to `dst_dir`."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import PreTrainedTokenizerFast

    vocab: dict[str, int] = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<|vision_start|>": 9,
        "<|vision_end|>": 10,
        "<|image_pad|>": 12,
        "<|audio_start|>": 14,
        "<|audio_end|>": 15,
        "<|audio_pad|>": 16,
    }
    # Populate printable ASCII + fallback tokens up to vocab_size
    for idx in range(36, vocab_size):
        ch = chr(idx) if 32 <= idx < 127 else f"<tok_{idx}>"
        if ch not in vocab:
            vocab[ch] = idx
    vocab["<unk>"] = 3
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = ByteLevel(add_prefix_space=False)
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        bos_token="<|im_start|>",
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        unk_token="<unk>",
    )
    fast_tok.save_pretrained(str(dst_dir))


@unittest.skipUnless(_HAS_DEPS, "torch / transformers / safetensors / numpy required")
class TestMiniMindOmniMultimodal(unittest.TestCase):
    def _build_tiny_decision_config(
        self,
        *,
        use_bidirectional: bool = False,
        max_audio_frames: int = 32,
        lora_rank: int = 4,
    ):
        from testforge.modeling.minimind_o import MiniMindOmniConfig
        from testforge.modeling.minimind_o.multimodal_decision import MiniMindOmniDecisionConfig

        text_cfg = MiniMindOmniConfig(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            intermediate_size=128,
            vocab_size=256,
            max_position_embeddings=512,
            use_bidirectional_attention=use_bidirectional,
        )
        vis_cfg = {
            "model_type": "siglip_vision_model",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_channels": 3,
            "image_size": 32,
            "patch_size": 16,
            "hidden_act": "gelu_pytorch_tanh",
            "layer_norm_eps": 1e-6,
        }
        aud_cfg = {
            "input_size": 560,
            "output_size": 32,
            "attention_heads": 4,
            "linear_units": 64,
            "num_blocks": 2,
            "tp_blocks": 1,
            "kernel_size": 5,
            "sanm_shfit": 0,
            "normalize_before": True,
            "fs": 16000,
            "window": "hamming",
            "n_mels": 80,
            "frame_length_ms": 25.0,
            "frame_shift_ms": 10.0,
            "lfr_m": 7,
            "lfr_n": 6,
            "max_audio_frames": max_audio_frames,
        }
        return MiniMindOmniDecisionConfig(
            text_config=text_cfg.to_dict(),
            vision_config=vis_cfg,
            audio_config=aud_cfg,
            has_vision=True,
            has_audio=True,
            head_width=32,
            sab_heads=4,
            sab_ffn=64,
            scalar_mix_stride=1,
            use_scalar_mix=True,
            per_type_scalar_mix=True,
            lora_rank=lora_rank,
            lora_alpha=8.0,
            max_seq_len=512,
            pad_multiple=16,
        )

    def test_sensevoice_pure_frontend_and_encoder_strict_load(self) -> None:
        from testforge.modeling.minimind_o.sensevoice_pure import (
            KaldiWavFrontend,
            SenseVoiceEncoderSmall,
            load_sensevoice_pure,
        )

        torch.manual_seed(0)
        enc = SenseVoiceEncoderSmall(
            input_size=560,
            output_size=32,
            attention_heads=4,
            linear_units=64,
            num_blocks=2,
            tp_blocks=1,
            kernel_size=11,
        )
        sd = enc.state_dict()

        # Check full 50+20 key count matches SenseVoiceSmall (914 encoder keys)
        full_enc = SenseVoiceEncoderSmall()
        self.assertEqual(len(full_enc.state_dict()), 914)

        front = KaldiWavFrontend()
        for sr in (8000, 16000, 44100, 48000):
            t = torch.arange(int(sr * 0.25), dtype=torch.float32) / float(sr)
            wav = 0.25 * torch.sin(2.0 * math.pi * 440.0 * t)
            fb, fl = front(wav, sample_rate=sr)
            self.assertEqual(fb.ndim, 3)
            self.assertEqual(fb.shape[-1], 560)
            out, ol = enc(fb, fl)
            self.assertEqual(out.shape[:2], fb.shape[:2])
            self.assertEqual(out.shape[2], 32)
            self.assertTrue(torch.isfinite(out).all())

        # Verify Kaldi 32768 scaling changes log-mel energy vs unscaled 1/32768 signal
        wav_unit = 0.2 * torch.sin(2.0 * math.pi * 440.0 * torch.arange(3200, dtype=torch.float32) / 16000.0)
        fb_unit, _ = front(wav_unit, sample_rate=16000)
        fb_tiny, _ = front(wav_unit / 32768.0, sample_rate=16000)
        self.assertGreater(float((fb_unit - fb_tiny).abs().mean().item()), 5.0)

        # Verify variable-length batch masking zeros out padded frames
        w_batch = torch.randn(2, 6400) * 0.1
        lens = torch.tensor([300, 6400])
        fb_b, fl_b = front(w_batch, lens, sample_rate=16000)
        out_b, ol_b = enc(fb_b, fl_b)
        self.assertEqual(ol_b.tolist(), fl_b.tolist())
        self.assertTrue(torch.all(out_b[0, ol_b[0] :] == 0.0))

        # Test strict=True loading from synthetic model.pt + am.mvn + config.yaml
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            pt_sd = {f"encoder.{k}": v.half() for k, v in sd.items()}
            pt_sd["embed.weight"] = torch.randn(16, 560).half()
            pt_sd["ctc.ctc_lo.weight"] = torch.randn(25055, 32).half()
            pt_sd["ctc.ctc_lo.bias"] = torch.randn(25055).half()
            torch.save(pt_sd, p / "model.pt")
            shift_vals = " ".join(["-1.25"] * 560)
            rescale_vals = " ".join(["0.4"] * 560)
            (p / "am.mvn").write_text(
                f"<Nnet>\n<Splice> 560 560\n[ 0 ]\n<AddShift> 560 560\n<LearnRateCoef> 0 [ {shift_vals} ]\n"
                f"<Rescale> 560 560\n<LearnRateCoef> 0 [ {rescale_vals} ]\n</Nnet>\n",
                encoding="utf-8",
            )
            (p / "config.yaml").write_text(
                "encoder_conf:\n  output_size: 32\n  attention_heads: 4\n  linear_units: 64\n"
                "  num_blocks: 2\n  tp_blocks: 1\n  kernel_size: 11\n"
                "frontend_conf:\n  fs: 16000\n  window: hamming\n  n_mels: 80\n"
                "  frame_length: 25\n  frame_shift: 10\n  lfr_m: 7\n  lfr_n: 6\n",
                encoding="utf-8",
            )
            enc2, front2 = load_sensevoice_pure(p)
            self.assertTrue(torch.allclose(front2.cmvn_shift, torch.full((560,), -1.25)))
            self.assertTrue(torch.allclose(front2.cmvn_rescale, torch.full((560,), 0.4)))
            out2, _ = enc2(fb, fl)
            self.assertTrue(torch.allclose(out, out2, atol=2e-2))

    def test_multimodal_forward_backward_text_parity_and_thread_safety(self) -> None:
        from testforge.core.types import DecisionConfig
        from testforge.modeling.decision_model import TypedDecisionModel
        from testforge.modeling.minimind_o import MiniMindOmniConfig, MiniMindOmniThinkerModel
        from testforge.modeling.minimind_o.multimodal_decision import (
            TYPE_CHOICE,
            MiniMindOmniForDecisions,
            _build_dense_tree_mask_np,
            _build_prefix_tree,
        )

        torch.manual_seed(7)
        cfg = self._build_tiny_decision_config(use_bidirectional=False, max_audio_frames=12)
        mm_model = MiniMindOmniForDecisions(cfg)
        mm_model.tokenizer = _TinyTokenizer(256)
        mm_model.eval()

        # Build matching text-only TypedDecisionModel with exact same backbone + head weights
        t_cfg = MiniMindOmniConfig(**cfg.text_config)
        t_backbone = MiniMindOmniThinkerModel(t_cfg)
        bb_sd = {
            k: v.detach().clone()
            for k, v in mm_model.backbone.state_dict().items()
            if "vision_lora." not in k and "audio_lora." not in k
        }
        t_backbone.load_state_dict(bb_sd, strict=True)
        d_cfg = DecisionConfig(
            backbone_id="tiny",
            model_type="minimind-o",
            sequence="tree_causal",
            head_type="hybrid_sab",
            head_width=32,
            sab_heads=4,
            sab_ffn=64,
            scalar_mix_stride=1,
            use_scalar_mix=True,
            per_type_scalar_mix=True,
            max_seq_len=512,
            pad_multiple=16,
        )
        txt_model = TypedDecisionModel(backbone=t_backbone, decision_config=d_cfg)
        txt_model.head.load_state_dict(mm_model.head.state_dict(), strict=True)
        txt_model.eval()

        # Mutate ALL LoRA + projector + scale weights strongly to non-zero values
        with torch.no_grad():
            for name, p in mm_model.named_parameters():
                if any(tag in name for tag in ("vision_lora.", "audio_lora.", "vision_proj.", "audio_proj.", "out_scale")):
                    p.normal_(mean=0.0, std=0.5)

        # Verify exact 0.000000 text parity even after mutating modality parameters!
        tok = mm_model.tokenizer
        seq, _, _ = _build_prefix_tree(
            tok.encode("Invoice 42 paid via ACH."),
            [tok.encode("Payment method?")],
            [[tok.encode('{"option_id":"ach"}'), tok.encode('{"option_id":"card"}')]],
            max_seq_len=128,
            pad_token_id=0,
            pad_multiple=16,
            sep_token_id=2,
            bos_token_id=1,
        )
        ul = seq.unpadded_len
        g_sub = _build_dense_tree_mask_np(seq, is_causal=True)
        q_tok = np.zeros((1, ul), dtype=bool)
        q_tok[0, seq.question_spans[0][0] : seq.question_spans[0][1]] = True
        o_tok = np.zeros((1, 2, ul), dtype=bool)
        for oi, (os_, oe_) in enumerate(seq.option_spans[0]):
            o_tok[0, oi, os_:oe_] = True
        t_batch = {
            "input_ids": torch.from_numpy(seq.input_ids[:ul]).unsqueeze(0),
            "pos_ids": torch.from_numpy(seq.logical_pos[:ul]).unsqueeze(0),
            "global_mask": torch.from_numpy(g_sub[:ul, :ul]).unsqueeze(0),
            "q_token_mask": torch.from_numpy(q_tok),
            "opt_token_masks": torch.from_numpy(o_tok),
            "opt_valid": torch.ones((1, 2), dtype=torch.bool),
            "q_types": torch.tensor([TYPE_CHOICE], dtype=torch.long),
            "q_num_opts": torch.tensor([2], dtype=torch.long),
        }
        with torch.no_grad():
            ref_logits = txt_model.forward_tree_batch(t_batch, use_bf16_autocast=False)
            mm_logits = mm_model.forward_tree_batch(t_batch, use_bf16_autocast=False)
        self.assertEqual(float((ref_logits - mm_logits).abs().max().item()), 0.0)

        # Verify adaptive audio cap: 0.4s -> ~7 frames (native), 1.5s -> ~25 frames > 12 -> pooled <= 12
        wav_short = torch.randn(6400) * 0.1
        wav_long = torch.randn(24000) * 0.1
        aud_short = mm_model.encode_audio_waveforms([(wav_short, 16000)])[0]
        aud_long = mm_model.encode_audio_waveforms([(wav_long, 16000)])[0]
        self.assertLessEqual(aud_short.size(0), 12)
        self.assertLessEqual(aud_long.size(0), 12)
        self.assertGreater(aud_long.size(0), 4)

        # Test modality-isolated gradients for Vision-only, Audio-only, and Joint-AV backward
        mm_model.freeze_for_multimodal_training(freeze_projectors=False)
        mm_model.train()

        def _build_mm_train_batch(with_vis: bool, with_aud: bool) -> dict:
            media_ids: list[int] = []
            if with_vis:
                media_ids.extend([9] + [12] * 4 + [10])
            if with_aud:
                media_ids.extend([14] + [16] * aud_short.size(0) + [15])
            mseq, _, _ = _build_prefix_tree(
                tok.encode("Inspect media."),
                [tok.encode("Match?")],
                [[tok.encode('{"option_id":"true"}'), tok.encode('{"option_id":"false"}')]],
                max_seq_len=256,
                pad_token_id=0,
                pad_multiple=16,
                sep_token_id=2,
                media_prefix_ids=media_ids,
                bos_token_id=1,
            )
            mul = mseq.unpadded_len
            mg = _build_dense_tree_mask_np(mseq, is_causal=True)
            mq = np.zeros((1, mul), dtype=bool)
            mq[0, mseq.question_spans[0][0] : mseq.question_spans[0][1]] = True
            mo = np.zeros((1, 2, mul), dtype=bool)
            for oi, (os_, oe_) in enumerate(mseq.option_spans[0]):
                mo[0, oi, os_:oe_] = True
            b_dict = {
                "input_ids": torch.from_numpy(mseq.input_ids[:mul]).unsqueeze(0),
                "pos_ids": torch.from_numpy(mseq.logical_pos[:mul]).unsqueeze(0),
                "global_mask": torch.from_numpy(mg[:mul, :mul]).unsqueeze(0),
                "q_token_mask": torch.from_numpy(mq),
                "opt_token_masks": torch.from_numpy(mo),
                "opt_valid": torch.ones((1, 2), dtype=torch.bool),
                "q_types": torch.tensor([2], dtype=torch.long),
                "q_num_opts": torch.tensor([2], dtype=torch.long),
            }
            if with_vis:
                b_dict["pixel_values"] = torch.randn(1, 3, 32, 32)
            if with_aud:
                b_dict["audio_waveforms"] = wav_short.unsqueeze(0)
                b_dict["audio_lengths"] = torch.tensor([wav_short.numel()], dtype=torch.long)
            return b_dict

        # 1) Vision-only backward
        mm_model.zero_grad(set_to_none=True)
        lv = mm_model.forward_tree_batch(_build_mm_train_batch(True, False), use_bf16_autocast=False)
        lv.sum().backward()
        self.assertIsNotNone(mm_model.vision_out_scale.grad)
        self.assertIsNone(mm_model.audio_out_scale.grad)
        self.assertTrue(any(p.grad is not None for n, p in mm_model.named_parameters() if "vision_lora." in n))
        self.assertFalse(any(p.grad is not None for n, p in mm_model.named_parameters() if "audio_lora." in n))

        # 2) Audio-only backward
        mm_model.zero_grad(set_to_none=True)
        la = mm_model.forward_tree_batch(_build_mm_train_batch(False, True), use_bf16_autocast=False)
        la.sum().backward()
        self.assertIsNotNone(mm_model.audio_out_scale.grad)
        self.assertIsNone(mm_model.vision_out_scale.grad)
        self.assertTrue(any(p.grad is not None for n, p in mm_model.named_parameters() if "audio_lora." in n))
        self.assertFalse(any(p.grad is not None for n, p in mm_model.named_parameters() if "vision_lora." in n))

        # 3) Joint-AV backward
        mm_model.zero_grad(set_to_none=True)
        lav = mm_model.forward_tree_batch(_build_mm_train_batch(True, True), use_bf16_autocast=False)
        lav.sum().backward()
        self.assertIsNotNone(mm_model.vision_out_scale.grad)
        self.assertIsNotNone(mm_model.audio_out_scale.grad)

        # 4) Thread-safety test: concurrent text-only thread vs multimodal thread
        mm_model.eval()
        baseline_txt = mm_model.choose("Invoice 42 paid via ACH.", "Method?", {"ach": "ACH", "card": "Card"})
        img_arr = np.full((32, 32, 3), 200, dtype=np.uint8) if _HAS_PIL else torch.rand(3, 32, 32)
        errors: list[str] = []
        barrier = threading.Barrier(2)

        def _text_worker() -> None:
            barrier.wait(timeout=5.0)
            for _ in range(8):
                r = mm_model.choose("Invoice 42 paid via ACH.", "Method?", {"ach": "ACH", "card": "Card"})
                if r["probabilities"] != baseline_txt["probabilities"]:
                    errors.append(f"Text thread contaminated: {r['probabilities']} vs {baseline_txt['probabilities']}")
                    break

        def _mm_worker() -> None:
            barrier.wait(timeout=5.0)
            for _ in range(8):
                r = mm_model.verify("Check media", "Match?", images=img_arr, audio=(wav_short, 16000))
                if not (0.0 <= r["probabilities"]["true"] <= 1.0):
                    errors.append("Invalid multimodal prob")
                    break

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_text_worker)
            f2 = pool.submit(_mm_worker)
            f1.result(timeout=30.0)
            f2.result(timeout=30.0)
        self.assertEqual(errors, [])

    def test_herb_api_parity_calibrators_and_standalone_export_roundtrip(self) -> None:
        from testforge.modeling.minimind_o.export_hf import export_hf_bundle
        from testforge.modeling.minimind_o.multimodal_decision import MiniMindOmniForDecisions

        torch.manual_seed(11)
        cfg = self._build_tiny_decision_config(use_bidirectional=False, max_audio_frames=16)
        cfg.cal_a = [0.2, 0.0, 0.0]
        cfg.vision_cal_a = [-0.3, 0.0, 0.0]
        cfg.audio_cal_a = [0.4, 0.0, 0.0]
        cfg.omni_cal_a = [0.5, 0.0, 0.0]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tok_dir = root / "tok"
            tok_dir.mkdir()
            _write_tiny_fast_tokenizer(tok_dir, vocab_size=256)

            export_dir = root / "hf_export"
            model = MiniMindOmniForDecisions(cfg)
            with torch.no_grad():
                model.audio_frontend.cmvn_shift.fill_(0.05)
                model.audio_frontend.cmvn_rescale.fill_(0.95)
                for n, p in model.named_parameters():
                    if "vision_lora." in n or "audio_lora." in n:
                        p.normal_(mean=0.0, std=0.2)

            from transformers import PreTrainedTokenizerFast

            model.tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tok_dir))
            model.eval()

            # Test Herb API parity + input formats
            wav_bytes = _make_wav_bytes(0.25, 16000)
            wav_path = root / "clip.wav"
            wav_path.write_bytes(wav_bytes)
            img_input = _make_png_bytes(32, 32) if _HAS_PIL else torch.rand(3, 32, 32)

            # 0.0% choice permutation invariance check across orders=1 vs reversed options
            c1 = model.choose("Ticket closed", "Severity?", {"low": "Low", "high": "High"}, orders=1)
            c2 = model.choose("Ticket closed", "Severity?", {"high": "High", "low": "Low"}, orders=1)
            self.assertAlmostEqual(c1["probabilities"]["low"], c2["probabilities"]["low"], places=5)
            self.assertEqual(c1["type"], "choice")

            v_res = model.verify("System online", "Is offline?", audio=wav_path)
            self.assertEqual(v_res["type"], "noul")
            self.assertIn("noul", v_res)
            self.assertIn("value", v_res)
            self.assertAlmostEqual(v_res["probabilities"]["true"] + v_res["probabilities"]["false"], 1.0, places=5)

            s_res = model.score("Audio clip", "Quality?", ["bad", "ok", "good"], images=img_input, audio={"array": np.zeros(3200, dtype=np.float32), "sampling_rate": 16000})
            self.assertEqual(s_res["type"], "score")
            self.assertIn("expected", s_res)

            many_res = model.ask_many(
                "Shared state",
                {
                    "q1": {"type": "noul", "instructions": "Valid?"},
                    "q2": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}},
                },
                audio=wav_bytes,
            )
            self.assertEqual(set(many_res.keys()), {"q1", "q2"})

            batch_res = model.decide_batch(
                [
                    {"state": "S1", "question": "Q1?", "type": "noul"},
                    {"state": "S2", "question": "Q2?", "options": ["x", "y"], "images": img_input},
                    {"state": "S3", "question": "Q3?", "levels": ["0", "1", "2"], "type": "score", "audio": (np.zeros(3200, dtype=np.float32), 8000)},
                ]
            )
            self.assertEqual([r["type"] for r in batch_res], ["noul", "choice", "score"])

            # Export standalone HF bundle
            written = export_hf_bundle(model, export_dir, tokenizer=model.tokenizer, model_name="tiny-omni")
            self.assertIn("SHA256SUMS", written)
            self.assertIn("model.safetensors", written)
            self.assertIn("decision_config.json", written)

            # Verify SHA256SUMS integrity
            for line in (export_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
                expected_hex, fname = line.split("  ", 1)
                actual_hex = hashlib.sha256((export_dir / fname).read_bytes()).hexdigest()
                self.assertEqual(actual_hex, expected_hex, f"Checksum mismatch for {fname}")

            # Verify from_text_champion helper on saved text-like directory
            text_dir = root / "text_champ"
            text_dir.mkdir()
            bb_clean = {
                k: v.detach().cpu()
                for k, v in model.backbone.state_dict().items()
                if "vision_lora." not in k and "audio_lora." not in k
            }
            save_safetensors(bb_clean, str(text_dir / "model.safetensors"))
            save_safetensors({k: v.detach().cpu() for k, v in model.head.state_dict().items()}, str(text_dir / "joint_head.safetensors"))
            (text_dir / "config.json").write_text(json.dumps(cfg.text_config, indent=2), encoding="utf-8")
            (text_dir / "decision_config.json").write_text(json.dumps({"sequence": "tree_causal", "head_width": 32, "sab_heads": 4, "sab_ffn": 64, "scalar_mix_stride": 1, "per_type_scalar_mix": True, "render_format": "lean_start", "max_seq_len": 512, "pad_multiple": 16}), encoding="utf-8")
            _write_tiny_fast_tokenizer(text_dir, vocab_size=256)
            mm_dir = root / "mm3o"
            mm_dir.mkdir()
            proj_sd = {f"vision_proj.{k}": v.detach().cpu() for k, v in model.vision_proj.state_dict().items()}
            proj_sd.update({f"audio_proj.{k}": v.detach().cpu() for k, v in model.audio_proj.state_dict().items()})
            save_safetensors(proj_sd, str(mm_dir / "model.safetensors"))
            rebuilt = MiniMindOmniForDecisions.from_text_champion(
                text_dir, mm_dir, siglip_dir=None, sensevoice_dir=None, lora_rank=4, lora_alpha=8.0
            )
            self.assertIsNotNone(rebuilt.tokenizer)

            # Subprocess round-trip WITHOUT testforge on sys.path
            expected_c1 = c1["probabilities"]
            expected_v = v_res["probabilities"]
            expected_s = s_res["probabilities"]
            probe_code = f"""
import sys, json
sys.path = [p for p in sys.path if "testforge" not in p]
assert "testforge" not in sys.modules
import torch
from transformers import AutoConfig, AutoModel, AutoModelForMultipleChoice

cfg = AutoConfig.from_pretrained({str(export_dir)!r}, trust_remote_code=True)
assert cfg.model_type == "minimind-o-decision"
m1 = AutoModel.from_pretrained({str(export_dir)!r}, trust_remote_code=True).eval()
m2 = AutoModelForMultipleChoice.from_pretrained({str(export_dir)!r}, trust_remote_code=True).eval()
assert "testforge" not in sys.modules
assert torch.allclose(m2.audio_frontend.cmvn_shift, torch.full((560,), 0.05))
assert torch.allclose(m2.audio_frontend.cmvn_rescale, torch.full((560,), 0.95))

c = m2.choose("Ticket closed", "Severity?", {{"low": "Low", "high": "High"}}, orders=1)
v = m2.verify("System online", "Is offline?", audio={str(wav_path)!r})
img_in = open({str(wav_path)!r}, "rb").read()  # dummy check below
s = m2.score("Audio clip", "Quality?", ["bad", "ok", "good"],
             images=torch.rand(3, 32, 32) if not {_HAS_PIL} else {bytes(_make_png_bytes(32, 32))!r},
             audio={{"array": [0.0]*3200, "sampling_rate": 16000}})
print(json.dumps({{"c": c["probabilities"], "v": v["probabilities"], "s": s["probabilities"]}}))
"""
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            proc = subprocess.run(
                [sys.executable, "-c", probe_code],
                env=env,
                cwd=str(root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Standalone HF subprocess failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
            parsed = json.loads(proc.stdout.strip().splitlines()[-1])
            for k, val in expected_c1.items():
                self.assertAlmostEqual(parsed["c"][k], val, places=5)
            for k, val in expected_v.items():
                self.assertAlmostEqual(parsed["v"][k], val, places=5)
            if _HAS_PIL:
                for k, val in expected_s.items():
                    self.assertAlmostEqual(parsed["s"][k], val, places=5)


if __name__ == "__main__":
    unittest.main()
