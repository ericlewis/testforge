"""Official Decision Index Engine wrapper for `HerbV2DualEncoder`.

Usage with `apolinario/decision-index`:
    PYTHONPATH="src" python -m decision_index run \
      --edition 0.3 \
      --engine testforge.eval.di_herb_v2_engine:HerbV2Engine \
      --option run=/path/to/bundle \
      --option max_len=32768 \
      --out runs/herb-150m-v2
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

try:
    from decision_index.engines.base import Engine as _BaseEngine
    from decision_index.engines.base import Unsupported
except ImportError:  # pragma: no cover

    class Unsupported(Exception):
        """Fallback Unsupported exception."""

    class _BaseEngine:
        name = "base"
        latency = ""

        def __init__(self, **options: Any) -> None:
            self.options = options
            self.provenance: dict[str, Any] = {}

from testforge.eval.di_herb_engine import apply_spark_triton_guard
from testforge.modeling.herb_r_recurrent import load_herb_bundle_auto
from testforge.modeling.herb_v2_dual_encoder import (
    HerbV2DualEncoder,
    UnsupportedQuestionError,
)


def choice_option_bucket(n_options: int) -> str:
    """Bucket a choice question's option count matching MOBIUS-1 Flash calibration."""
    n = int(n_options)
    if n <= 2:
        return "2"
    if n <= 4:
        return "3-4"
    if n <= 9:
        return "5-9"
    return "10+"


def apply_calibration(answers: dict[str, dict[str, Any]], cal: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Apply post-hoc temperature/bias calibration per question type (with optional choice option-count buckets)."""
    for a in answers.values():
        qt = a.get("type")
        if qt == "noul" and "noul" in cal:
            c = cal["noul"]
            p = min(max(float(a["noul"]), 1e-12), 1.0 - 1e-12)
            z = math.log(p / (1.0 - p)) / float(c["T"]) + float(c.get("b", 0.0))
            a["noul"] = 1.0 / (1.0 + math.exp(-z))
        elif qt == "choice" and isinstance(a.get("probabilities"), dict):
            pr = a["probabilities"]
            if set(pr) == {"yes", "no"} and "yesno" in cal:
                c = cal["yesno"]
                py_raw = max(float(pr["yes"]), 1e-30)
                pn_raw = max(float(pr["no"]), 1e-30)
                z = (math.log(py_raw) - math.log(pn_raw)) / float(c["T"]) + float(c.get("b", 0.0))
                py = 1.0 / (1.0 + math.exp(-z))
                a["probabilities"] = {k: (py if k == "yes" else 1.0 - py) for k in pr}
                a["choice"] = "yes" if py >= 0.5 else "no"
            elif "choice" in cal:
                c_cfg = cal["choice"]
                buckets = c_cfg.get("buckets")
                ks = list(pr.keys())
                if isinstance(buckets, Mapping) and choice_option_bucket(len(ks)) in buckets:
                    T = float(buckets[choice_option_bucket(len(ks))])
                else:
                    T = float(c_cfg["T"])
                zs = [math.log(max(float(pr[k]), 1e-30)) / T for k in ks]
                mx = max(zs)
                ex = [math.exp(v - mx) for v in zs]
                sm = sum(ex)
                a["probabilities"] = {k: v / sm for k, v in zip(ks, ex)}
                a["choice"] = max(a["probabilities"], key=a["probabilities"].get)
    return answers


class HerbV2Engine(_BaseEngine):
    """Decision Index engine for `HerbV2DualEncoder` bundles."""

    name = "herb-150m-v2"
    latency = "In-process wall time: rendering, tokenization, and length-bucketed BF16/FP32 forward pass."

    def __init__(
        self,
        run: str | None = None,
        model: str | None = None,
        max_len: int = 32768,
        token_budget: int = 65536,
        calib: str | None = None,
        device: str | None = None,
        **options: Any,
    ) -> None:
        super().__init__(**options)
        apply_spark_triton_guard()
        bundle_ref = run or model or os.environ.get("HERB_V2_BUNDLE")
        if not bundle_ref:
            raise ValueError("HerbV2Engine requires --option run=<bundle_dir>")
        self.device_str = device or ("cuda" if __import__("torch").cuda.is_available() else "cpu")
        self.max_len = int(options.get("max_seq_len", max_len))
        self.token_budget = int(token_budget)
        self.model, self.tok, self.bundle_cfg = load_herb_bundle_auto(
            bundle_ref,
            device=self.device_str,
        )
        calib_ref = calib or os.environ.get("HERB_V2_CALIB") or options.get("calib")
        self.cal = json.loads(Path(calib_ref).read_text(encoding="utf-8")) if calib_ref else None
        self.provenance = {
            "model": "herb-r-150m" if self.bundle_cfg.get("herb_r_recurrent") else "herb-150m-v2",
            "bundle_ref": str(bundle_ref),
            "max_len": self.max_len,
            "token_budget": self.token_budget,
            "calib": self.cal,
            "herb_v2_dual": self.bundle_cfg.get("herb_v2_dual", {}),
            "herb_r_recurrent": self.bundle_cfg.get("herb_r_recurrent", {}),
        }

    def __call__(self, state: Any, questions: Mapping[str, Mapping[str, Any]]):
        try:
            ans, n_toks = self.model.predict(
                self.tok,
                state,
                questions,
                max_len=self.max_len,
                token_budget=self.token_budget,
            )
        except UnsupportedQuestionError as exc:
            raise Unsupported(str(exc)) from exc
        if self.cal:
            apply_calibration(ans, self.cal)
        return {"model": "herb-150m-v2", "answers": ans, "usage": {"input_tokens": n_toks}}, None

    def runtime(self) -> dict[str, Any]:
        import torch

        return {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}

    def synchronize(self) -> None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
