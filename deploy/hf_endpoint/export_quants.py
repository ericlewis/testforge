"""Automated per-channel FP8 (E4M3FN) and INT8 quantization export & Hub release script for Herb models."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

QUANT_SPECS: dict[str, dict[str, Any]] = {
    "fp8": {
        "method": "fp8_e4m3fn_channelwise",
        "weight_dtype": "float8_e4m3fn",
        "scale_dtype": "float32",
        "scale_granularity": "per_output_channel",
        "default_compute": "w8a16",
        "embeddings_dtype": "bfloat16",
        "norms_dtype": "bfloat16",
        "head_dtype": "float32",
        "max_val": 448.0,
    },
    "int8": {
        "method": "int8_channelwise",
        "weight_dtype": "int8",
        "scale_dtype": "float32",
        "scale_granularity": "per_output_channel",
        "default_compute": "w8a16",
        "embeddings_dtype": "bfloat16",
        "norms_dtype": "bfloat16",
        "head_dtype": "float32",
        "max_val": 127.0,
    },
}

_QUANT_LINEAR_SUFFIXES = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)

_COMPANION_FILES = (
    "LICENSE",
    "configuration_ultrabert.py",
    "cosine_head.py",
    "decision.json",
    "decision_config.json",
    "decision_template.jinja",
    "encoder_decision.py",
    "hybrid_sab_head.py",
    "joint_head.safetensors",
    "joint_head_config.json",
    "lean_sequence.py",
    "modeling_herb.py",
    "modeling_ultrabert.py",
    "tokenizer.json",
    "tokenizer_config.json",
    "unsloth_decision_config.json",
)


def is_quantizable_encoder_weight(key: str) -> bool:
    """Returns True for transformer linear projection `.weight` keys inside `layers.*`."""
    return key.startswith("layers.") and key.endswith(_QUANT_LINEAR_SUFFIXES)


def build_quant_config(
    src_cfg: Mapping[str, Any],
    kind: str,
    *,
    quantized_layers: int = 168,
) -> dict[str, Any]:
    """Produces companion `config.json` with `herb_quantization` metadata while preserving `auto_map`."""
    if kind not in QUANT_SPECS:
        raise ValueError(f"Unsupported quant kind {kind!r}; expected one of {tuple(QUANT_SPECS)}")
    spec = QUANT_SPECS[kind]
    cfg = dict(src_cfg)
    cfg["herb_quantization"] = {
        "method": spec["method"],
        "weight_dtype": spec["weight_dtype"],
        "scale_dtype": spec["scale_dtype"],
        "scale_granularity": spec["scale_granularity"],
        "default_compute": spec["default_compute"],
        "embeddings_dtype": spec["embeddings_dtype"],
        "norms_dtype": spec["norms_dtype"],
        "head_dtype": spec["head_dtype"],
        "quantized_layers": int(quantized_layers),
    }
    return cfg


def quantize_encoder_state_dict(
    state_dict: Mapping[str, Any],
    kind: str,
    *,
    expected_layers: int = 168,
) -> tuple[dict[str, Any], int]:
    """Per-output-channel symmetric quantization of UltraBERT linear layers; embeddings/norms cast to BF16."""
    import torch

    if kind not in QUANT_SPECS:
        raise ValueError(f"Unsupported quant kind {kind!r}; expected one of {tuple(QUANT_SPECS)}")
    max_val = float(QUANT_SPECS[kind]["max_val"])
    target_dtype = torch.float8_e4m3fn if kind == "fp8" else torch.int8

    out: dict[str, torch.Tensor] = {}
    q_count = 0
    for key, val in state_dict.items():
        if is_quantizable_encoder_weight(key) and val.ndim == 2:
            wf = val.detach().to(dtype=torch.float32)
            scale = (wf.abs().amax(dim=1) / max_val).clamp(min=1e-12).to(dtype=torch.float32)
            scaled = wf / scale.unsqueeze(1)
            if kind == "int8":
                scaled = scaled.round()
            w_q = scaled.clamp(-max_val, max_val).to(dtype=target_dtype)
            out[key] = w_q.contiguous()
            out[f"{key}_scale"] = scale.contiguous()
            q_count += 1
        else:
            out[key] = val.detach().to(dtype=torch.bfloat16).contiguous()

    if expected_layers > 0 and q_count != expected_layers:
        raise ValueError(f"Expected {expected_layers} quantized linear layers, got {q_count}")
    return out, q_count


def _build_companion_readme(source_repo: str, source_revision: str, kind: str, target_repo: str) -> str:
    fmt = "FP8 (`float8_e4m3fn`)" if kind == "fp8" else "INT8 (`int8`)"
    return (
        "---\n"
        "license: apache-2.0\n"
        "language:\n"
        "- en\n"
        "library_name: transformers\n"
        "base_model:\n"
        f"- {source_repo}\n"
        "tags:\n"
        "- herb\n"
        "- typed-decisions\n"
        "- quantized\n"
        f"- {kind}\n"
        "---\n\n"
        f"# {target_repo}\n\n"
        f"Automated per-output-channel {fmt} companion bundle exported from "
        f"[`{source_repo}`](https://huggingface.co/{source_repo}) (revision `{source_revision}`).\n\n"
        "- **Encoder:** 168 per-output-channel quantized linear layers (`float32` scales), "
        "`bfloat16` embeddings/norms, zero `torchao` dependency.\n"
        "- **Decision Head:** `HybridSetAttentionHead` kept strictly in `float32` (`joint_head.safetensors`).\n"
        "- **Supports:** `AutoModelForMultipleChoice` (`HerbForDecisions`) and "
        "`transformers >= 5.24` native `pipeline(\"decision\", ..., trust_remote_code=True)` (`HerbForDecision`).\n\n"
        "```python\n"
        "import torch\n"
        "from transformers import pipeline\n\n"
        f"decide = pipeline(\"decision\", model=\"{target_repo}\", trust_remote_code=True, dtype=torch.bfloat16)\n"
        "answers = decide({\n"
        "    \"state\": \"Invoice #418 ($240.00) was paid on 2026-11-26 via ACH.\",\n"
        "    \"questions\": {\n"
        "        \"unpaid\": {\"type\": \"noul\", \"instructions\": \"Is the invoice unpaid?\"},\n"
        "        \"method\": {\"type\": \"choice\", \"instructions\": \"How was it paid?\", \"criteria\": {\"ach\": \"ACH\", \"card\": \"Card\"}},\n"
        "    },\n"
        "})\n"
        "```\n"
    )


def export_quant_bundle(
    src_dir: Path,
    dst_dir: Path,
    *,
    kind: str,
    source_repo: str,
    source_revision: str,
    target_repo: str,
) -> list[str]:
    """Exports a quantized FP8 or INT8 bundle from `src_dir` into `dst_dir`, returning written filenames."""
    from safetensors.torch import load_file, save_file

    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    raw_sd = load_file(str(src_dir / "model.safetensors"))
    q_sd, q_layers = quantize_encoder_state_dict(raw_sd, kind, expected_layers=168)
    save_file(q_sd, str(dst_dir / "model.safetensors"))

    src_cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    dst_cfg = build_quant_config(src_cfg, kind, quantized_layers=q_layers)
    (dst_dir / "config.json").write_text(json.dumps(dst_cfg, indent=2) + "\n", encoding="utf-8")

    for fn in _COMPANION_FILES:
        src_file = src_dir / fn
        if src_file.is_file():
            shutil.copy2(src_file, dst_dir / fn)

    (dst_dir / "README.md").write_text(
        _build_companion_readme(source_repo, source_revision, kind, target_repo),
        encoding="utf-8",
    )

    sum_lines = []
    written = sorted(p.name for p in dst_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    for name in written:
        digest = hashlib.sha256((dst_dir / name).read_bytes()).hexdigest()
        sum_lines.append(f"{digest}  {name}")
    (dst_dir / "SHA256SUMS").write_text("\n".join(sum_lines) + "\n", encoding="utf-8")
    return written + ["SHA256SUMS"]


def verify_quant_bundle(bundle_dir: Path, *, kind: str) -> dict[str, Any]:
    """Smoke-tests an exported quant bundle via both `AutoModelForMultipleChoice` and `pipeline('decision')`."""
    import torch
    from transformers import AutoModelForMultipleChoice, pipeline

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    state = "Invoice #418 ($240.00) was paid on 2026-11-26 via ACH."

    mc = AutoModelForMultipleChoice.from_pretrained(str(bundle_dir), trust_remote_code=True, dtype=dtype).to(device).eval()
    v_res = mc.verify(state, "Is the invoice unpaid?")
    c_res = mc.choose(state, "How was it paid?", {"ach": "ACH bank transfer", "card": "Credit card"})
    del mc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    assert v_res["value"] is False and float(v_res["probabilities"]["true"]) < 0.25, f"{kind} verify failed: {v_res}"
    assert c_res["choice"] == "ach", f"{kind} choose failed: {c_res}"

    out: dict[str, Any] = {
        "device": device,
        "verify_unpaid": v_res["value"],
        "verify_p_true": round(float(v_res["probabilities"]["true"]), 6),
        "choice_method": c_res["choice"],
        "choice_p_ach": round(float(c_res["probabilities"]["ach"]), 6),
    }

    pipe_dev = 0 if torch.cuda.is_available() else -1
    pipe = None
    try:
        pipe = pipeline("decision", model=str(bundle_dir), trust_remote_code=True, dtype=dtype, device=pipe_dev)
    except KeyError as exc:
        if "decision" in str(exc).lower():
            out["pipeline_noul"] = None
            return out
        raise

    p_res = pipe(
        {
            "state": state,
            "questions": {
                "unpaid": {"type": "noul", "instructions": "Is the invoice unpaid?"},
                "method": {
                    "type": "choice",
                    "instructions": "How was it paid?",
                    "criteria": {"ach": "ACH bank transfer", "card": "Credit card"},
                },
            },
        }
    )
    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not isinstance(p_res, Mapping) or "unpaid" not in p_res or "method" not in p_res:
        raise ValueError(f"{kind} pipeline returned malformed response (missing required question keys): {p_res!r}")
    unpaid_res = p_res["unpaid"]
    method_res = p_res["method"]
    if not isinstance(unpaid_res, Mapping) or "noul" not in unpaid_res:
        raise ValueError(f"{kind} pipeline returned malformed 'unpaid' entry: {unpaid_res!r}")
    if not isinstance(method_res, Mapping) or "choice" not in method_res:
        raise ValueError(f"{kind} pipeline returned malformed 'method' entry: {method_res!r}")
    p_unpaid = float(unpaid_res["noul"])
    if not math.isfinite(p_unpaid) or not (0.0 <= p_unpaid < 0.25):
        raise AssertionError(f"{kind} pipeline unpaid failed: {p_res}")
    if method_res["choice"] != "ach":
        raise AssertionError(f"{kind} pipeline method failed: {p_res}")
    out["pipeline_noul"] = round(p_unpaid, 6)
    out["pipeline_choice"] = method_res["choice"]

    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export and optionally verify/push Herb FP8 & INT8 Hub bundles.")
    p.add_argument("--source-repo", default="ericlewis/herb-150m")
    p.add_argument(
        "--source-dir",
        default=None,
        help="Optional local staged release directory to export from instead of downloading --source-repo.",
    )
    p.add_argument("--revision", default="main")
    p.add_argument("--fp8-repo", default="ericlewis/herb-150m-fp8")
    p.add_argument("--int8-repo", default="ericlewis/herb-150m-int8")
    p.add_argument("--work-dir", default="/tmp/herb_quants_export")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--push", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    api = None
    if args.source_dir:
        src_dir = Path(args.source_dir).resolve()
        if not src_dir.is_dir():
            raise FileNotFoundError(f"--source-dir does not exist or is not a directory: {src_dir}")
        resolved_rev = args.revision
        print(f"Using local staged directory {src_dir} (revision={resolved_rev})")
    else:
        from huggingface_hub import HfApi, snapshot_download

        api = HfApi()
        resolved_rev = api.model_info(args.source_repo, revision=args.revision).sha
        src_dir = Path(
            snapshot_download(
                args.source_repo,
                revision=resolved_rev,
                allow_patterns=["*.safetensors", "*.json", "*.py", "*.jinja", "LICENSE"],
            )
        )
        print(f"Downloaded {args.source_repo}@{resolved_rev} to {src_dir}")

    work_root = Path(args.work_dir)
    targets = (("fp8", args.fp8_repo), ("int8", args.int8_repo))
    summary: dict[str, Any] = {"source_repo": args.source_repo, "source_revision": resolved_rev, "targets": {}}

    for kind, target_repo in targets:
        dst_dir = work_root / kind
        files = export_quant_bundle(
            src_dir,
            dst_dir,
            kind=kind,
            source_repo=args.source_repo,
            source_revision=resolved_rev,
            target_repo=target_repo,
        )
        entry: dict[str, Any] = {"repo": target_repo, "files": len(files)}
        if args.verify:
            entry["verify"] = verify_quant_bundle(dst_dir, kind=kind)
        if args.push:
            from huggingface_hub import CommitOperationAdd, HfApi

            if api is None:
                api = HfApi()
            ops = [CommitOperationAdd(path_in_repo=fn, path_or_fileobj=str(dst_dir / fn)) for fn in files]
            cinfo = api.create_commit(
                repo_id=target_repo,
                repo_type="model",
                operations=ops,
                commit_message=f"Sync {kind} companion weights from {args.source_repo}@{resolved_rev[:8]}",
            )
            entry["commit_oid"] = getattr(cinfo, "oid", None)
            entry["commit_url"] = str(getattr(cinfo, "commit_url", ""))
        summary["targets"][kind] = entry
        print(f"[{kind}] {json.dumps(entry)}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
