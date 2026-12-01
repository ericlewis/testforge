#!/usr/bin/env python3
"""Turnkey CLI to build a Candle-compatible Herb-380M init bundle from vela3-fast.

Loads Apache-2.0 ``vllm-sr/vela3-fast/model.safetensors``, slices ``embed_tokens``
from ``49160 -> 49152``, verifies all 24 UltraBERT-380M layers, attaches a fresh
FP32 ``PortableHybridSetAttentionHead(H=1024, width=512)``, copies tokenizer and
portable modeling files from ``--template-v114-dir``, and writes ``config.json``,
``joint_head_config.json``, ``decision_config.json``, ``model.safetensors``,
``joint_head.safetensors``, and ``surgery_report.json``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from testforge.modeling.herb_380m_surgery import (
    build_herb_380m_config_json,
    build_herb_380m_head,
    build_herb_380m_joint_head_config,
    convert_vela3_fast_state_dict,
    normalize_portable_head_state_dict,
)

_PORTABLE_FILES_TO_COPY: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "configuration_ultrabert.py",
    "modeling_ultrabert.py",
    "encoder_decision.py",
    "encoder_decision_hybrid.py",
    "hybrid_sab_head.py",
    "modeling_herb.py",
    "lean_sequence.py",
    "cosine_head.py",
    "decision.json",
    "decision_template.jinja",
    "unsloth_decision_config.json",
    "LICENSE",
)


def _load_safetensors(path: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    return dict(load_file(str(path), device="cpu"))


def _save_safetensors(state_dict: dict[str, torch.Tensor], path: Path) -> None:
    from safetensors.torch import save_file

    save_file({k: v.contiguous() for k, v in state_dict.items()}, str(path))


@dataclass
class _DummyQuestion:
    question_type: int
    question_span: tuple[int, int]
    option_spans: list[tuple[int, int]]


@dataclass
class _DummyRecord:
    questions: list[_DummyQuestion]


def run_forward_sanity_check(head_width: int = 512) -> dict[str, Any]:
    """Verifies PortableHybridSetAttentionHead(H=1024) on choice, score, and noul."""
    head = build_herb_380m_head(
        num_layers=24,
        hidden_size=1024,
        width=head_width,
        layer_stride=4,
        num_sab_layers=1,
        num_sab_heads=8,
    )
    head.eval()
    selected = head.scalar_mix.selected_indices
    hidden_map = {
        layer_idx: torch.randn(1, 24, 1024, dtype=torch.float32) * 0.02
        for layer_idx in selected
    }
    # Clef question_type encoding: 0=noul (2 opts), 1=choice (4 opts), 2=score (3 opts)
    records = [
        _DummyRecord(
            questions=[
                _DummyQuestion(question_type=1, question_span=(1, 4), option_spans=[(5, 7), (7, 9), (9, 11), (11, 13)]),
                _DummyQuestion(question_type=2, question_span=(1, 4), option_spans=[(5, 7), (7, 9), (9, 11)]),
                _DummyQuestion(question_type=0, question_span=(1, 4), option_spans=[(5, 7), (7, 9)]),
            ]
        )
    ]
    with torch.no_grad():
        mixed = {
            0: head.scalar_mix(hidden_map, q_types=torch.tensor([0])),
            1: head.scalar_mix(hidden_map, q_types=torch.tensor([1])),
            2: head.scalar_mix(hidden_map, q_types=torch.tensor([2])),
        }
        logits = head.score_from_spans(mixed, records)

    if logits.shape != (3, 4):
        raise RuntimeError(f"Expected sanity logits shape (3, 4), got {tuple(logits.shape)}")
    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite logits observed during forward sanity check")
    return {
        "ok": True,
        "logits_shape": list(logits.shape),
        "selected_layers": selected,
        "head_width": int(head_width),
    }


def build_herb_380m_init_bundle(
    *,
    vela3_dir: Path,
    template_v114_dir: Path,
    out_dir: Path,
    head_width: int = 512,
    verify_forward: bool = False,
) -> dict[str, Any]:
    """Builds the complete Herb-380M initialization bundle in ``out_dir``."""
    vela_weights_path = vela3_dir / "model.safetensors"
    if not vela_weights_path.is_file():
        raise FileNotFoundError(f"Missing Vela3 weights: {vela_weights_path}")

    template_cfg_path = template_v114_dir / "config.json"
    if not template_cfg_path.is_file():
        raise FileNotFoundError(f"Missing v1.1.4 template config.json: {template_cfg_path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    vela_sd = _load_safetensors(vela_weights_path)
    backbone_sd, surgery_report = convert_vela3_fast_state_dict(
        vela_sd,
        target_vocab_size=49152,
        prefix="",
    )
    _save_safetensors(backbone_sd, out_dir / "model.safetensors")

    head = build_herb_380m_head(
        num_layers=24,
        hidden_size=1024,
        width=head_width,
        layer_stride=4,
        num_sab_layers=1,
        num_sab_heads=8,
    )
    head_sd = normalize_portable_head_state_dict(head.state_dict())
    _save_safetensors(head_sd, out_dir / "joint_head.safetensors")

    base_v114_cfg = json.loads(template_cfg_path.read_text(encoding="utf-8"))
    vela_cfg_path = vela3_dir / "config.json"
    vela_cfg = json.loads(vela_cfg_path.read_text(encoding="utf-8")) if vela_cfg_path.is_file() else None
    herb_cfg = build_herb_380m_config_json(base_v114_cfg, vela_config=vela_cfg, head_width=head_width)
    (out_dir / "config.json").write_text(json.dumps(herb_cfg, indent=2) + "\n", encoding="utf-8")

    jh_cfg = build_herb_380m_joint_head_config(
        hidden_size=1024,
        num_layers=24,
        head_width=head_width,
        num_sab_heads=8,
        scalar_mix_stride=4,
    )
    (out_dir / "joint_head_config.json").write_text(json.dumps(jh_cfg, indent=2) + "\n", encoding="utf-8")

    dc_path = template_v114_dir / "decision_config.json"
    if dc_path.is_file():
        dc = json.loads(dc_path.read_text(encoding="utf-8"))
        dc["backbone_id"] = "ericlewis/herb-380m"
        dc["head_width"] = int(head_width)
        dc["sab_heads"] = 8
        dc["sab_ffn"] = int(head_width) * 2
        dc["scalar_mix_stride"] = 4
        dc["cal_a"] = [0.0, 0.0, 0.0]
        dc["cal_b"] = [0.0, 0.0, 0.0]
        (out_dir / "decision_config.json").write_text(json.dumps(dc, indent=2) + "\n", encoding="utf-8")

    copied_files: list[str] = []
    for fname in _PORTABLE_FILES_TO_COPY:
        src = template_v114_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)
            copied_files.append(fname)

    surgery_report["copied_template_files"] = copied_files
    surgery_report["head_width"] = int(head_width)
    surgery_report["head_tensor_count"] = len(head_sd)

    if verify_forward:
        surgery_report["forward_sanity"] = run_forward_sanity_check(head_width=head_width)

    (out_dir / "surgery_report.json").write_text(json.dumps(surgery_report, indent=2) + "\n", encoding="utf-8")
    return surgery_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Herb-380M init bundle from vela3-fast.")
    parser.add_argument("--vela3-dir", type=Path, required=True, help="Directory with vela3-fast model.safetensors")
    parser.add_argument(
        "--template-v114-dir",
        type=Path,
        required=True,
        help="Herb-150M v1.1.4 directory for tokenizer + portable modeling files",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for Herb-380M init bundle")
    parser.add_argument("--head-width", type=int, default=512, help="HybridSetAttentionHead width (default: 512)")
    parser.add_argument("--verify-forward", action="store_true", help="Run forward sanity check on choice/score/noul")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_herb_380m_init_bundle(
        vela3_dir=args.vela3_dir,
        template_v114_dir=args.template_v114_dir,
        out_dir=args.out_dir,
        head_width=args.head_width,
        verify_forward=args.verify_forward,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "out_dir": str(args.out_dir),
                "copied_backbone_tensors": len(report["copied_keys"]),
                "dropped_vela_tensors": len(report["dropped_keys"]),
                "sliced_embed_shape": report["sliced_embed_shape"],
                "head_tensor_count": report["head_tensor_count"],
                "forward_sanity": report.get("forward_sanity"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
