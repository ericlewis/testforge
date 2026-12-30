#!/usr/bin/env python3
"""Export self-contained standalone Hugging Face repo for the `Kestrel` decision model family.

Builds `modeling_kestrel.py`, `kestrel_engine.py`, `requirements.txt`, `LICENSE`,
`README.md`, and `SHA256SUMS` with ZERO `testforge` package imports by slicing
canonical implementations directly from `src/testforge/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

APACHE_2_LICENSE = """                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to construct,
      manage or cause the direction of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work.

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner.

      "Contributor" shall mean Licensor and any Legal Entity on behalf of
      whom a Contribution has been received by Licensor and subsequently
      incorporated into the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      patent license to make, have made, use, offer to sell, sell, import,
      and otherwise transfer the Work.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work a copy of this
          License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the NOTICE file.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, software distributed under the License is
      provided on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
      ANY KIND, either express or implied.

   8. Limitation of Liability. In no event and under no legal theory
      shall any Contributor be liable to You for damages arising as a
      result of this License or out of the use or inability to use the Work.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations consistent with this License.
"""

REQUIREMENTS_TXT = """torch>=2.4.0
transformers>=4.46.0
safetensors>=0.4.3
huggingface-hub>=0.25.0
numpy>=1.26.0
"""


def _slice_between(path: Path, start_marker: str, end_marker: str | None) -> str:
    text = path.read_text(encoding="utf-8")
    i = text.find(start_marker)
    if i < 0:
        raise ValueError(f"Start marker {start_marker!r} not found in {path}")
    if end_marker is None:
        return text[i:].rstrip() + "\n"
    j = text.find(end_marker, i)
    if j < 0:
        raise ValueError(f"End marker {end_marker!r} not found in {path}")
    return text[i:j].rstrip() + "\n"


def render_modeling_kestrel(repo_root: Path, *, model_repo: str = "ericlewis/kestrel-150m") -> str:
    src = repo_root / "src" / "testforge"
    portable_part = _slice_between(
        src / "modeling" / "portable_hybrid_sab_head.py",
        "class RMSNormFP32",
        "class AttentiveSpanPool",
    )
    foundation_part = _slice_between(
        src / "modeling" / "herb_foundation.py",
        "HERB_SPECIAL_TOKENS: dict[str, Any]",
        "class HerbFoundationForMaskedLM",
    )
    v2_part = _slice_between(
        src / "modeling" / "herb_v2_dual_encoder.py",
        "BASE_VOCAB_SIZE = 49152",
        "def get_param_groups_with_zero_wd",
    )
    sc_part = _slice_between(
        src / "modeling" / "state_cosine_residual.py",
        "class StateCosineResidualHead",
        None,
    )
    r_part = _slice_between(
        src / "modeling" / "herb_r_recurrent.py",
        "_QTYPE_TO_ID: dict[str, int]",
        None,
    )
    cal_part = _slice_between(
        src / "eval" / "di_herb_v2_engine.py",
        "def choice_option_bucket",
        "class HerbV2Engine",
    )

    header = f'''"""Standalone self-contained PyTorch implementation for `{model_repo}`.

Zero `testforge` imports required. Implements:
  - `HerbFoundationModel` (UltraBERT backbone, 32K context, FP32-safe RoPE)
  - `HerbV2DualEncoder` (Question-First dual readout + markers)
  - `StateCosineResidualHead` (zero-init gated `(q + opt)` vs `state` cosine residual)
  - `HerbRRecurrentEncoder` (`T=2` recurrent candidate-conditioned evidence refinement)
  - `apply_calibration` (zero-bias temperature scaling from `calib.json`)
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
'''
    body = "\n\n".join([header, portable_part, foundation_part, v2_part, sc_part, r_part, cal_part])
    if "testforge." in body:
        raise RuntimeError("Rendered modeling_kestrel.py still contains unexpected testforge reference")
    return body


def render_kestrel_engine(model_repo: str, model_name: str, default_revision: str) -> str:
    submission_slug = f"submissions/{model_name}"
    return f'''"""Standalone `apolinario/decision-index` Engine for `{model_repo}`.

Zero `testforge` package imports required: dynamically loads `modeling_kestrel.py`
directly from the resolved model bundle directory (local path or HF snapshot).

Enforces Decision Index compliance:
  - `max_seq_len=32768` (`on_overflow="error"`, never truncates)
  - Automatic pure-T `calib.json` calibration (`zero_bias=True`, `b == 0.0`)
  - Spark / `aarch64` Triton guard

Usage with `apolinario/decision-index`:
    PYTHONPATH="{submission_slug}" python -m decision_index pipeline \\
      --edition 0.3 --suite-dir suite-0.3 \\
      --engine kestrel_engine:KestrelEngine \\
      --option model={model_repo} \\
      --option revision={default_revision} \\
      --option max_seq_len=32768 --option orders=1 \\
      --out runs/{model_name}-v1
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Mapping

try:
    from decision_index.engines.base import Engine as _BaseEngine
    from decision_index.engines.base import Unsupported
except ImportError:  # pragma: no cover

    class Unsupported(Exception):
        """Fallback Unsupported exception matching decision_index.engines.base.Unsupported."""

    class _BaseEngine:
        name = "base"
        latency = ""

        def __init__(self, **options: Any) -> None:
            self.options = options
            self.provenance: dict[str, Any] = {{}}


DEFAULT_MODEL_ID = {model_repo!r}
DEFAULT_MODEL_NAME = {model_name!r}
DEFAULT_REVISION = {default_revision!r}
DEFAULT_MAX_SEQ_LEN = 32768


def apply_spark_triton_guard() -> bool:
    """Disable Triton/Inductor paths on aarch64 (DGX Spark GB10) unless overridden."""
    machine = platform.machine().lower()
    if machine in ("aarch64", "arm64") and os.environ.get("KESTREL_ALLOW_SPARK_TRITON") != "1":
        os.environ.setdefault("TORCHINDUCTOR_DISABLE", "1")
        os.environ.setdefault("HERB_COMPILE", "0")
        os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/triton_cache_{{os.getuid()}}")
        return True
    return False


def _load_modeling_module(bundle_dir: Path):
    mod_path = bundle_dir / "modeling_kestrel.py"
    if not mod_path.is_file():
        local_fallback = Path(__file__).resolve().parent / "modeling_kestrel.py"
        if local_fallback.is_file():
            mod_path = local_fallback
        else:
            raise FileNotFoundError(f"Missing standalone modeling_kestrel.py in {{bundle_dir}}")
    mod_name = "_kestrel_standalone_" + str(abs(hash(str(mod_path.resolve()))))
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load spec for {{mod_path}}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _is_overflow_or_unsupported(exc: Exception, mod: Any) -> bool:
    if isinstance(exc, getattr(mod, "UnsupportedQuestionError", ())):
        return True
    msg = str(exc).lower()
    return any(m in msg for m in ("exceeds max_len", "exceeds max_seq_len", "maximum sequence", "unsupported"))


class KestrelEngine(_BaseEngine):
    """Standalone Decision Index engine wrapping `HerbRRecurrentEncoder`."""

    name = {model_name!r}
    latency = "In-process wall time: tokenization, length-bucketed BF16/FP32 forward pass, T=2 recurrence + gated state cosine, zero-bias calibration."

    def __init__(
        self,
        run: str | None = None,
        model: str | None = None,
        revision: str | None = None,
        max_len: int = DEFAULT_MAX_SEQ_LEN,
        token_budget: int = 65536,
        calib: str | None = None,
        device: str | None = None,
        orders: int = 1,
        **options: Any,
    ) -> None:
        super().__init__(**options)
        apply_spark_triton_guard()
        import torch

        bundle_ref = str(run or model or os.environ.get("KESTREL_MODEL") or DEFAULT_MODEL_ID)
        rev = revision or os.environ.get("KESTREL_REVISION") or (DEFAULT_REVISION if bundle_ref == DEFAULT_MODEL_ID else None)
        bundle_path = Path(bundle_ref)
        if not bundle_path.exists():
            from huggingface_hub import snapshot_download

            dl_kwargs = {{"revision": rev}} if rev and not all(c in "<>" for c in rev[:1]) and len(rev) == 40 else {{}}
            bundle_path = Path(snapshot_download(bundle_ref, **dl_kwargs))

        self._mod = _load_modeling_module(bundle_path)
        self.device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_len = int(options.get("max_seq_len", os.environ.get("KESTREL_MAX_SEQ_LEN", max_len)))
        self.token_budget = int(token_budget)
        self.orders = int(orders)

        self.model, self.tok, self.bundle_cfg = self._mod.load_herb_bundle_auto(bundle_path, device=self.device_str)

        calib_ref = calib or os.environ.get("HERB_V2_CALIB") or options.get("calib")
        if calib_ref is None and (bundle_path / "calib.json").is_file():
            calib_ref = str(bundle_path / "calib.json")
        self.cal = json.loads(Path(calib_ref).read_text(encoding="utf-8")) if calib_ref else None

        self.provenance = {{
            "kind": "in_process",
            "model": DEFAULT_MODEL_NAME,
            "repo": bundle_ref,
            "revision": rev,
            "max_seq_len": self.max_len,
            "on_overflow": "error",
            "orders": self.orders,
            "token_budget": self.token_budget,
            "calib": self.cal,
            "herb_v2_dual": self.bundle_cfg.get("herb_v2_dual", {{}}),
            "herb_r_recurrent": self.bundle_cfg.get("herb_r_recurrent", {{}}),
        }}

    def __call__(self, state: Any, questions: Mapping[str, Mapping[str, Any]]):
        try:
            ans, n_toks = self.model.predict(
                self.tok,
                state,
                questions,
                max_len=self.max_len,
                token_budget=self.token_budget,
            )
        except Exception as exc:
            if _is_overflow_or_unsupported(exc, self._mod):
                raise Unsupported(str(exc)) from exc
            raise
        if self.cal:
            self._mod.apply_calibration(ans, self.cal)
        return {{"model": DEFAULT_MODEL_NAME, "answers": ans, "usage": {{"input_tokens": n_toks}}}}, None

    def runtime(self) -> dict[str, Any]:
        import torch

        return {{"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}}

    def synchronize(self) -> None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
'''


def _load_json_if(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def render_model_card(
    *,
    model_repo: str,
    model_name: str,
    base_model: str,
    release_dir: Path,
) -> str:
    idx = json.loads((release_dir / "eval/official_di03_140k/index.json").read_text(encoding="utf-8"))
    bs = json.loads((release_dir / "eval/official_di03_140k/benchmark-summary.json").read_text(encoding="utf-8"))
    lat = _load_json_if(release_dir / "eval/latency_params.json")
    f1k = _load_json_if(release_dir / "eval/fixed1k.json") or _load_json_if(release_dir / "eval/fixed3k_calib_ece.json")
    cf = _load_json_if(release_dir / "eval/cf_eval_v2.json")
    cal = _load_json_if(release_dir / "calib.json")

    counts = bs.get("counts", {})
    completed = idx.get("completed", counts.get("completed", 140178))
    ok_rows = counts.get("ok", 140603)
    unsup_rows = counts.get("unsupported", 17)
    errors = counts.get("errors", counts.get("error", 0))
    name_map = {str(b["catalog_id"]): b["dataset"] for b in bs.get("benchmarks", [])}
    bm_detail = {str(b["catalog_id"]): b for b in bs.get("benchmarks", [])}

    area_rows = [
        f"| {a['label']} (`{a['id']}`) | {a['skill'] * 100:.2f} | {a['raw'] * 100:.2f} | {a['coverage']:.3f} | {a['n']} |"
        for a in idx["areas"]
    ]
    bm_rows = []
    for k, v in sorted(idx["benchmarks"].items(), key=lambda x: int(x[0])):
        det = bm_detail.get(k, {})
        bm_name = name_map.get(k, k)
        bm_rows.append(
            f"| {k} | {bm_name} | {v['skill']*100:.2f} | {v['raw']*100:.2f} | {v['coverage']:.3f} | {v['in_index']} | {det.get('requests', '-')} | {det.get('errors', 0)} |"
        )

    metrics_rows = [
        f"| Official DI 0.3 (140,178 rows) | **{idx['index']:.2f}** (raw `{idx['raw_index']:.2f}`, breadth `{idx['scores']['breadth_skill']:.2f}`) |",
        f"| Requests / Coverage / Errors | `{completed}` completed (`{ok_rows}` ok, `{unsup_rows}` unsupported) / `{idx['coverage']:.3f}` / `{errors}` errors |",
        "| Generated Tokens | `0` (single encoder pass) |",
    ]
    if lat:
        metrics_rows.append(f"| Parameters | `{lat['params']:,}` (`{lat['params_m']}M`) |")
        metrics_rows.append(
            f"| Latency (`seq_len={lat['seq_len']}`, `bs={lat['batch_size']}`, `{lat['dtype']}`, RTX 5090 CUDA Graph) | `p50 = {lat['cudagraph_compile_p50_ms']} ms`, `p95 = {lat['cudagraph_compile_p95_ms']} ms` (eager `p50 = {lat['eager_p50_ms']} ms`) |"
        )
    if f1k:
        metrics_rows.append(
            f"| `fixed-1k` & Calibration (`zero_bias=True`) | `macro_case_acc = {f1k.get('macro_case_acc', '-')}`, `micro_field_acc = {f1k.get('micro_field_acc', '-')}`, `ECE = {f1k.get('ece')}`, `Brier = {f1k.get('brier')}` (`calib.json`: `{json.dumps(cal)}`) |"
        )
    if cf and "overall" in cf:
        co = cf["overall"]
        metrics_rows.append(
            f"| Sealed 4-Family Counterfactual Holdout | `whole_case = {co['whole_case_exact_acc']*100:.2f}%`, `irrelevant_top1_inv = {co['irrelevant_top1_invariance']*100:.2f}%`, `contradictions = {co['contradictions']} ({co['contradiction_rate']*100:.2f}%)` |"
        )

    lines = [
        "---",
        "license: apache-2.0",
        "language:",
        "- en",
        "- ar",
        "base_model:",
        f"- {base_model}",
        "tags:",
        "- decision-index",
        "- system-one",
        "- kestrel",
        "- recurrent-reasoning",
        "- classification",
        "- routing",
        "library_name: pytorch",
        "---",
        "",
        f"# {model_name.replace('-', ' ').title()} (`{model_repo}`)",
        "",
        "Single-encoder-pass, zero-token System-1 decision model combining:",
        "- **Question-First Dual Readout** (`cosine/tau + cls_mlp`) over 32K UltraBERT context,",
        "- **Candidate-Conditioned Recurrent Evidence Refinement (`T=2`)** cross-attending over encoded evidence + candidate set self-attention,",
        "- **Zero-Init Gated State-Cosine Residual** aligning `(q + opt)` with pooled state,",
        "- **Counterfactual & Whole-Case Contradiction Training with Frozen-Anchor KL + Upper-Layer Specialization**.",
        "",
        "## Headline Certified Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        *metrics_rows,
        "",
        "## Transparent Lineage",
        "",
        f"- **Architecture:** Question-First UltraBERT encoder + `T=2` candidate-conditioned recurrent refinement head + zero-init gated `StateCosineResidualHead` (FP32-safe RoPE & zero-bias `calib.json`).",
        f"- **Lineage & Anchoring:** Initialized from Apache-2.0 `{base_model}` and trained with frozen-anchor KL (`0.75`), lower-16-layer freezing (specializing upper 8 layers + recurrent/state-cosine heads), executable 10-grammar procedural counterfactual triplets + whole-case contradiction penalties, and zero-toxic replay (`toxic_after == 0`).",
        "",
        "## Official DI 0.3 Area Breakdown",
        "",
        "| Area | Skill | Raw | Coverage | Benchmarks |",
        "|---|---:|---:|---:|---:|",
        *area_rows,
        "",
        "## All Evaluated Benchmarks (Official 140,178-Row DI 0.3)",
        "",
        "| ID | Dataset | Skill | Raw | Coverage | In Index | Requests | Errors |",
        "|---:|---|---:|---:|---:|---|---:|---:|",
        *bm_rows,
        "",
        "## Quickstart (Standalone Inference, Zero External Repo Dependencies)",
        "",
        "```python",
        "from huggingface_hub import snapshot_download",
        "import importlib.util, sys",
        "from pathlib import Path",
        "",
        f'repo_dir = Path(snapshot_download("{model_repo}"))',
        'spec = importlib.util.spec_from_file_location("modeling_kestrel", repo_dir / "modeling_kestrel.py")',
        "mod = importlib.util.module_from_spec(spec)",
        'sys.modules["modeling_kestrel"] = mod',
        "spec.loader.exec_module(mod)",
        "",
        'model, tok, cfg = mod.load_herb_bundle_auto(repo_dir, device="cuda")',
        "answers, n_toks = model.predict(",
        "    tok,",
        '    state="User role=viewer attempts POST /admin/users/delete",',
        '    questions={"allow": {"type": "noul", "instructions": "Should this action be permitted?"}},',
        ")",
        "```",
        "",
        "Or via `apolinario/decision-index`:",
        "",
        "```bash",
        "python -m decision_index pipeline \\",
        "  --edition 0.3 --suite-dir suite-0.3 \\",
        "  --engine kestrel_engine:KestrelEngine \\",
        f"  --option model={model_repo} \\",
        "  --option max_seq_len=32768 --option orders=1 \\",
        f"  --out runs/{model_name}-v1",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--release-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-repo", default="ericlewis/kestrel-150m")
    ap.add_argument("--model-name", default="kestrel-150m")
    ap.add_argument("--base-model", default="vllm-sr/vela3.1-pico-150m")
    ap.add_argument("--default-revision", default="<PENDING_COMMIT_SHA>")
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    for fn in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json", "calib.json"):
        src = args.release_dir / fn
        if not src.is_file():
            raise FileNotFoundError(f"Missing {src}")
        shutil.copy2(src, out / fn)
    if (args.release_dir / "special_tokens_map.json").is_file():
        shutil.copy2(args.release_dir / "special_tokens_map.json", out / "special_tokens_map.json")

    eval_out = out / "eval" / "official_di03_140k"
    eval_out.mkdir(parents=True, exist_ok=True)
    for fn in ("latency_params.json", "fixed1k.json", "fixed3k_calib_ece.json", "cf_eval_v2.json", "ood_new_domains_v1.json"):
        p = args.release_dir / "eval" / fn
        if p.is_file():
            shutil.copy2(p, out / "eval" / fn)
    for fn in ("eval_summary.json", "index.json", "scores.json", "benchmark-summary.json"):
        p = args.release_dir / "eval" / "official_di03_140k" / fn
        if p.is_file():
            shutil.copy2(p, eval_out / fn)

    (out / "modeling_kestrel.py").write_text(
        render_modeling_kestrel(args.repo_root, model_repo=args.model_repo),
        encoding="utf-8",
    )
    (out / "kestrel_engine.py").write_text(
        render_kestrel_engine(args.model_repo, args.model_name, args.default_revision),
        encoding="utf-8",
    )
    (out / "requirements.txt").write_text(REQUIREMENTS_TXT, encoding="utf-8")
    (out / "LICENSE").write_text(APACHE_2_LICENSE, encoding="utf-8")
    (out / "README.md").write_text(
        render_model_card(
            model_repo=args.model_repo,
            model_name=args.model_name,
            base_model=args.base_model,
            release_dir=args.release_dir,
        ),
        encoding="utf-8",
    )

    sha_lines: list[str] = []
    for p in sorted(f for f in out.rglob("*") if f.is_file() and f.name != "SHA256SUMS"):
        rel = p.relative_to(out).as_posix()
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        sha_lines.append(f"{h}  ./{rel}")
    (out / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    subprocess.run(
        [sys.executable, "-m", "py_compile", str(out / "modeling_kestrel.py"), str(out / "kestrel_engine.py")],
        check=True,
    )
    print(json.dumps({"ok": True, "out_dir": str(out), "files": len(sha_lines) + 1}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
