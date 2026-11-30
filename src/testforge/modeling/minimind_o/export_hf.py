"""Standalone Hugging Face exporter for `MiniMindOmniForDecisions`.

Produces a completely self-contained HF bundle directory with:
  - `config.json` with `auto_map` for `AutoConfig`, `AutoModel`, `AutoModelForMultipleChoice`
  - `model.safetensors` (including `audio_frontend.cmvn_shift` / `cmvn_rescale`)
  - Tokenizer files (`tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, ...)
  - `decision_config.json`
  - Standalone `.py` files (`configuration_minimind_o.py`, `modeling_minimind_o.py`,
    `sensevoice_pure.py`, `hybrid_sab_head.py`, `multimodal_decision.py`) using
    relative imports and ZERO `testforge` dependency
  - `README.md` and `SHA256SUMS`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from .multimodal_decision import MiniMindOmniForDecisions

_TESTFORGE_IMPORT_RE = re.compile(r"^\s*(?:from|import)\s+testforge(?:\.|\s|$)", re.MULTILINE)

_TOKENIZER_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "chat_template.jinja",
)


def _assert_zero_testforge_imports(py_path: Path) -> None:
    text = py_path.read_text(encoding="utf-8")
    m = _TESTFORGE_IMPORT_RE.search(text)
    if m is not None:
        raise RuntimeError(
            f"Exported standalone file {py_path} contains forbidden testforge import: {m.group(0)!r}"
        )


def _copy_standalone_code(dst_dir: Path) -> list[str]:
    pkg_dir = Path(__file__).resolve().parent
    modeling_dir = pkg_dir.parent
    file_map = {
        pkg_dir / "configuration_minimind_o.py": dst_dir / "configuration_minimind_o.py",
        pkg_dir / "modeling_minimind_o.py": dst_dir / "modeling_minimind_o.py",
        pkg_dir / "sensevoice_pure.py": dst_dir / "sensevoice_pure.py",
        pkg_dir / "multimodal_decision.py": dst_dir / "multimodal_decision.py",
        modeling_dir / "portable_hybrid_sab_head.py": dst_dir / "hybrid_sab_head.py",
    }
    written: list[str] = []
    for src, dst in file_map.items():
        if not src.is_file():
            raise FileNotFoundError(f"Required standalone source file missing: {src}")
        shutil.copy2(src, dst)
        _assert_zero_testforge_imports(dst)
        written.append(dst.name)
    return written


def _build_readme(cfg_dict: dict[str, Any], model_name: str) -> str:
    has_v = bool(cfg_dict.get("has_vision", True))
    has_a = bool(cfg_dict.get("has_audio", True))
    modalities = ", ".join(
        ["text"] + (["vision"] if has_v else []) + (["audio"] if has_a else [])
    )
    return (
        "---\n"
        "license: apache-2.0\n"
        "library_name: transformers\n"
        "tags:\n"
        "- herb\n"
        "- typed-decisions\n"
        "- multimodal\n"
        "- minimind-o\n"
        "---\n\n"
        f"# {model_name}\n\n"
        f"Self-contained multimodal typed-decision model (`{modalities}`; `noul`, `choice`, `score`) "
        "built on the MiniMind-3o Thinker backbone, frozen SigLIP2 vision encoder, pure-PyTorch "
        "SenseVoiceSmall audio encoder, ContextVar-gated modality LoRAs, and FP32 `PortableHybridSetAttentionHead`.\n\n"
        "- **Bit-identical Text:** When `images=None` and `audio=None`, modality LoRAs are gated off "
        "and zero media tokens are prepended.\n"
        "- **Zero External Audio Deps:** No `funasr`, `torchaudio`, `librosa`, or `testforge` required.\n\n"
        "```python\n"
        "from transformers import AutoModelForMultipleChoice\n\n"
        f"model = AutoModelForMultipleChoice.from_pretrained(\"{model_name}\", trust_remote_code=True).eval()\n"
        "res = model.verify(\"Invoice #418 ($240.00) was paid via ACH.\", \"Is the invoice unpaid?\")\n"
        "```\n"
    )


def export_hf_bundle(
    model: MiniMindOmniForDecisions,
    out_dir: str | Path,
    *,
    tokenizer: Any = None,
    tokenizer_src_dir: str | Path | None = None,
    model_name: str = "minimind-3o-decision-omni",
    backbone_id: str | None = None,
    release_date: str = "2026-11-30",
    save_dtype: torch.dtype | None = None,
) -> list[str]:
    """Exports a completely self-contained HF directory with SHA256SUMS."""
    dst = Path(out_dir)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    # 1. Copy standalone Python modules and verify zero testforge imports
    _copy_standalone_code(dst)

    # 2. Save config.json with explicit auto_map for AutoConfig, AutoModel, AutoModelForMultipleChoice
    orig_auto_map = getattr(model.config, "auto_map", None)
    orig_arch = getattr(model.config, "architectures", None)
    try:
        model.config.architectures = ["MiniMindOmniForDecisions"]
        model.config.auto_map = {
            "AutoConfig": "multimodal_decision.MiniMindOmniDecisionConfig",
            "AutoModel": "multimodal_decision.MiniMindOmniForDecisions",
            "AutoModelForMultipleChoice": "multimodal_decision.MiniMindOmniForDecisions",
        }
        model.config.save_pretrained(dst)
    finally:
        if orig_auto_map is None:
            if hasattr(model.config, "auto_map"):
                delattr(model.config, "auto_map")
        else:
            model.config.auto_map = orig_auto_map
        if orig_arch is None:
            if hasattr(model.config, "architectures"):
                delattr(model.config, "architectures")
        else:
            model.config.architectures = orig_arch

    # 3. Save model.safetensors cleanly (keep FP32 head, LoRA, scales, CMVN buffers!)
    raw_sd = model.state_dict()
    clean_sd: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        t = v.detach().cpu()
        if save_dtype is not None and t.is_floating_point():
            keep_fp32 = (
                k.startswith("head.")
                or "vision_lora." in k
                or "audio_lora." in k
                or "vision_proj." in k
                or "audio_proj." in k
                or k in ("vision_out_scale", "audio_out_scale")
                or k.startswith("audio_frontend.")
            )
            if not keep_fp32:
                t = t.to(dtype=save_dtype)
        clean_sd[k] = t.contiguous()
    save_file(clean_sd, str(dst / "model.safetensors"))

    # 4. Save / copy tokenizer files
    tok = tokenizer if tokenizer is not None else getattr(model, "tokenizer", None)
    if tok is not None and hasattr(tok, "save_pretrained"):
        tok.save_pretrained(dst)
    if tokenizer_src_dir is not None:
        src_tok = Path(tokenizer_src_dir)
        for fn in _TOKENIZER_FILES:
            src_f = src_tok / fn
            dst_f = dst / fn
            if src_f.is_file() and not dst_f.is_file():
                shutil.copy2(src_f, dst_f)

    # 5. Write decision_config.json (compatible with handler.py & TestForge)
    cfg_dict = model.config.to_dict()
    dc = {
        "backbone_id": str(backbone_id or model_name),
        "model_type": "minimind-o-decision",
        "sequence": str(model.config.sequence),
        "layout": str(model.config.layout),
        "head_type": "hybrid_sab",
        "head_width": int(model.config.head_width),
        "sab_heads": int(model.config.sab_heads),
        "sab_ffn": int(model.config.sab_ffn),
        "scalar_mix_stride": int(model.config.scalar_mix_stride),
        "use_scalar_mix": bool(model.config.use_scalar_mix),
        "per_type_scalar_mix": bool(model.config.per_type_scalar_mix),
        "render_format": str(model.config.render_format),
        "allow_state_to_single_q": bool(model.config.allow_state_to_single_q),
        "max_seq_len": int(model.config.max_seq_len),
        "pad_multiple": int(model.config.pad_multiple),
        "has_vision": bool(model.config.has_vision),
        "has_audio": bool(model.config.has_audio),
        "lora_rank": int(model.config.lora_rank),
        "lora_alpha": float(model.config.lora_alpha),
        "cal_a": list(model.config.cal_a),
        "cal_b": list(model.config.cal_b),
        "vision_cal_a": list(model.config.vision_cal_a),
        "vision_cal_b": list(model.config.vision_cal_b),
        "audio_cal_a": list(model.config.audio_cal_a),
        "audio_cal_b": list(model.config.audio_cal_b),
        "omni_cal_a": list(model.config.omni_cal_a),
        "omni_cal_b": list(model.config.omni_cal_b),
        "release_date": str(release_date),
    }
    (dst / "decision_config.json").write_text(json.dumps(dc, indent=2) + "\n", encoding="utf-8")

    # 6. Write README.md
    (dst / "README.md").write_text(_build_readme(cfg_dict, model_name), encoding="utf-8")

    # 7. Write SHA256SUMS
    written = sorted(p.name for p in dst.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    sum_lines = []
    for name in written:
        digest = hashlib.sha256((dst / name).read_bytes()).hexdigest()
        sum_lines.append(f"{digest}  {name}")
    (dst / "SHA256SUMS").write_text("\n".join(sum_lines) + "\n", encoding="utf-8")
    return written + ["SHA256SUMS"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export MiniMindOmniForDecisions to a standalone HF bundle.")
    parser.add_argument("--ckpt-dir", required=True, help="Trained MiniMindOmniForDecisions directory.")
    parser.add_argument("--out-dir", required=True, help="Output standalone HF export directory.")
    parser.add_argument("--model-name", default="minimind-3o-decision-omni")
    parser.add_argument("--tokenizer-dir", default="", help="Optional fallback tokenizer directory.")
    parser.add_argument("--save-bf16-backbone", action="store_true", help="Cast frozen backbone/vision/audio encoders to bf16 while keeping FP32 head/LoRA/projectors/CMVN.")
    args = parser.parse_args(argv)

    model = MiniMindOmniForDecisions.from_pretrained(args.ckpt_dir, trust_remote_code=False)
    model.eval()
    written = export_hf_bundle(
        model,
        args.out_dir,
        tokenizer_src_dir=(args.tokenizer_dir or args.ckpt_dir),
        model_name=args.model_name,
        save_dtype=(torch.bfloat16 if args.save_bf16_backbone else None),
    )
    print(f"Exported standalone HF bundle to {args.out_dir} ({len(written)} files).")


if __name__ == "__main__":
    main()


__all__ = ["export_hf_bundle"]
