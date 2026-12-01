from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from testforge.modeling.span_head import (
    SPAN_MODES,
    SpanBilinearHead,
    load_flat_safetensors,
    wrap_linears_with_task_lora,
)
from train_task_lora_adapter import (
    TARGET_LINEAR_SUFFIXES,
    TinyUltraBERTBackbone,
    assert_only_task_lora_and_head_trainable,
    assert_train_only_path,
    build_arg_parser,
    filter_commercial_router_train_rows,
    freeze_base_and_enable_task_lora,
    main,
)


def test_freeze_guard_blocks_unfrozen_base_and_other_adapters() -> None:
    model = TinyUltraBERTBackbone(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2)
    head = SpanBilinearHead(hidden_size=16, proj_dim=8, max_span_tokens=4)
    wrap_linears_with_task_lora(
        model,
        target_suffixes=TARGET_LINEAR_SUFFIXES,
        adapter_names=SPAN_MODES,
        rank=4,
        alpha=4.0,
    )

    trainable = freeze_base_and_enable_task_lora(model, "router")
    # 2 layers * 7 projections * 2 (lora_A, lora_B) = 28 tensors
    assert len(trainable) == 28
    assert not model.embed_tokens.weight.requires_grad
    assert not model.router_head.weight.requires_grad
    assert_only_task_lora_and_head_trainable(model, "router")

    # Mutating a base parameter to requires_grad=True must trip the Freeze Guard
    model.router_head.weight.requires_grad_(True)
    with pytest.raises(RuntimeError, match="Freeze guard violated"):
        assert_only_task_lora_and_head_trainable(model, "router")
    model.router_head.weight.requires_grad_(False)

    # Mutating a non-active adapter to requires_grad=True must also trip the Freeze Guard
    model.layers[0].self_attn.q_proj.lora_A["ner"].requires_grad_(True)
    with pytest.raises(RuntimeError, match="Freeze guard violated"):
        assert_only_task_lora_and_head_trainable(model, "router")
    model.layers[0].self_attn.q_proj.lora_A["ner"].requires_grad_(False)

    # Span mode allows SpanBilinearHead + active span adapter while keeping base frozen
    freeze_base_and_enable_task_lora(model, "ner", head=head)
    assert not model.embed_tokens.weight.requires_grad
    assert not model.router_head.weight.requires_grad
    assert head.biaffine.requires_grad
    assert_only_task_lora_and_head_trainable(model, "ner", head=head)


def test_license_and_split_leakage_guard() -> None:
    rows = [
        {"id": "ok_apache", "source": "webinstruct", "license": "Apache-2.0", "split": "train"},
        {"id": "ok_mit", "source": "minicheck", "license": "MIT", "split": "train"},
        {"id": "ok_ccby4", "source": "aegis2", "license": "CC BY 4.0", "split": "train"},
        {"id": "ok_cc0", "source": "prompts-chat", "license": "CC0 1.0", "split": "train-additions"},
        {"id": "bad_polyguard", "source": "polyguard-itw", "license": "CC BY 4.0", "split": "train"},
        {"id": "bad_ccbysa", "source": "exams", "license": "CC BY-SA 4.0", "split": "train"},
        {"id": "bad_ccbync", "source": "toxicchat", "license": "CC BY-NC 4.0", "split": "train"},
        {"id": "bad_gpl", "source": "some-gpl", "license": "GPL-3.0", "split": "train"},
        {"id": "bad_research", "source": "jailbreakhub", "license": "MIT; research-only", "split": "train"},
        {"id": "bad_gated", "source": "hackaprompt", "license": "MIT, gated", "split": "train"},
        {"id": "bad_unknown", "source": "yahoo", "license": "unknown", "split": "train"},
        {"id": "leak_hold", "source": "xstest", "license": "CC BY 4.0", "split": "hold-xstest"},
        {"id": "leak_fresh", "source": "aegis2", "license": "CC BY 4.0", "split": "fresh"},
        {"id": "leak_dev", "source": "aegis2", "license": "Apache-2.0", "split": "dev"},
        {"id": "leak_test", "source": "aegis2", "license": "Apache-2.0", "split": "test"},
        {"id": "odc_wildchat", "source": "wildchat", "license": "ODC-BY", "split": "train"},
        {"id": "odc_wildfeedback", "source": "wildfeedback", "license": "ODC-BY", "split": "train"},
        {"id": "odc_gated", "source": "wildguardmix", "license": "ODC-BY, gated", "split": "train"},
    ]

    # Default: exclude ODC-BY
    kept_strict, stats_strict = filter_commercial_router_train_rows(rows, include_odc_by=False)
    assert [r["id"] for r in kept_strict] == ["ok_apache", "ok_mit", "ok_ccby4", "ok_cc0"]
    assert stats_strict["blocked_split"] == 4
    assert stats_strict["blocked_license"] == 10

    # Opt-in ODC-BY: allows wildchat & wildfeedback, still blocks wildguardmix & leaks
    kept_odc, stats_odc = filter_commercial_router_train_rows(rows, include_odc_by=True)
    assert [r["id"] for r in kept_odc] == [
        "ok_apache",
        "ok_mit",
        "ok_ccby4",
        "ok_cc0",
        "odc_wildchat",
        "odc_wildfeedback",
    ]
    assert stats_odc["blocked_split"] == 4
    assert stats_odc["blocked_license"] == 8

    # Hard-fail on leaked filenames
    for bad_path in (
        "text/aegis2/safety/dev.jsonl",
        "text/aegis2/safety/test.jsonl",
        "text/xstest/safety/hold-xstest.jsonl",
        "text/aegis2/safety/fresh-safety.jsonl",
    ):
        with pytest.raises(ValueError, match="Split-leakage violation"):
            assert_train_only_path(bad_path)

    assert_train_only_path("text/nemotron-v3/safety/train.jsonl")
    assert_train_only_path("text/satml-ctf/jailbreak/train-additions.jsonl")


def test_cli_odc_by_flag_toggle() -> None:
    parser = build_arg_parser()
    assert parser.parse_args(["--task", "router"]).include_odc_by is False
    assert parser.parse_args(["--task", "router", "--exclude-odc-by"]).include_odc_by is False
    assert parser.parse_args(["--task", "router", "--include-odc-by"]).include_odc_by is True


def test_cli_router_dry_run_end_to_end(tmp_path: Path) -> None:
    rc = main(["--task", "router", "--dry-run", "--output-dir", str(tmp_path)])
    assert rc == 0

    adapter_path = tmp_path / "adapters" / "router_lora.safetensors"
    assert adapter_path.is_file()
    tensors = load_flat_safetensors(adapter_path)
    assert len(tensors) == 28  # 2 layers * 7 projections * (lora_A + lora_B)
    assert all(t.dtype == torch.bfloat16 for t in tensors.values())

    summary = json.loads((tmp_path / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["task"] == "router"
    assert summary["steps"] == 3
    assert summary["max_abs_base_diff"] == 0.0
    assert summary["reload_base_diff"] == 0.0


def test_cli_span_dry_run_end_to_end_with_cal_temp(tmp_path: Path) -> None:
    rc = main(
        ["--task", "span", "--span-mode", "pii", "--dry-run", "--output-dir", str(tmp_path)]
    )
    assert rc == 0

    adapter_path = tmp_path / "adapters" / "span_pii.safetensors"
    assert adapter_path.is_file()
    tensors = load_flat_safetensors(adapter_path)
    assert "span_head.cal_span_T" in tensors
    assert all(t.dtype == torch.bfloat16 for t in tensors.values())

    summary = json.loads((tmp_path / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["task"] == "span"
    assert summary["adapter_name"] == "pii"
    assert summary["steps"] == 3
    assert math.isfinite(summary["cal_span_T"]) and summary["cal_span_T"] > 0.0
    assert summary["reloaded_cal_span_T"] == pytest.approx(summary["cal_span_T"], rel=1e-2, abs=1e-2)
    assert summary["max_abs_base_diff"] == 0.0
    assert summary["reload_base_diff"] == 0.0
