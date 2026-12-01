#!/usr/bin/env python3
"""Render a Founder-ready Before-vs-After Real-World Vision Demo Card.

Takes:
  - ``--before``: Baseline ``eval_omni_realworld_demo.py`` JSON receipt
    (e.g. ``~/bucket/eval_results/omni_v211_realworld_baseline.json``).
  - ``--after``: Candidate ``eval_omni_realworld_demo.py`` JSON receipt
    (e.g. Cluster F Wave 2.5 ``omni_v3_wave25`` output).
  - Optional ``--before-ood`` / ``--after-ood``: ``vision_ood_gate.py`` JSON
    receipts to append the 4-benchmark OOD Real-vs-Blank summary.

Produces:
  1. A crisp Markdown Founder Before-vs-After Demo Card (stdout / ``--markdown-out``)
     with overall lift, category deltas, per-example Real-vs-Blank predictions,
     and copy-pasteable local + live ``curl`` verification commands (including
     ``bennys-cracked-screen.jpg``).
  2. An optional machine-readable JSON summary (``--json-out``) with schema
     ``vision_before_after_demo_v1``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_BASELINE_PATH = Path.home() / "bucket/eval_results/omni_v211_realworld_baseline.json"
DEFAULT_ENDPOINT = "https://herb.ericlewis.ai/v1/systemone"
DEFAULT_CRACKED_SCREEN_IMAGE = "bennys-cracked-screen.jpg"


def load_realworld_payload(data_or_path: Mapping[str, Any] | Path | str) -> dict[str, Any]:
    """Load and normalize an ``omni_realworld_demo_v1`` payload.

    Accepts either:
      - The top-level CLI output ``{"elapsed_sec": ..., "candidate": {...}}``
        from ``scripts/eval_omni_realworld_demo.py``, OR
      - The inner ``omni_realworld_demo_v1`` dict directly.
    """
    if isinstance(data_or_path, (Path, str)):
        raw = json.loads(Path(data_or_path).read_text(encoding="utf-8"))
    else:
        raw = dict(data_or_path)

    if isinstance(raw.get("candidate"), Mapping):
        inner = dict(raw["candidate"])
    else:
        inner = dict(raw)

    required = ("real_acc", "blank_acc", "real_minus_blank_lift_pp", "flip_rate")
    missing = [k for k in required if k not in inner]
    if missing:
        raise ValueError(f"Invalid realworld demo payload; missing keys: {missing}")
    return inner


def load_ood_gate_payload(data_or_path: Mapping[str, Any] | Path | str) -> dict[str, Any]:
    """Load and validate a ``vision_ood_real_vs_blank_gate_v1`` payload."""
    if isinstance(data_or_path, (Path, str)):
        raw = json.loads(Path(data_or_path).read_text(encoding="utf-8"))
    else:
        raw = dict(data_or_path)
    if not isinstance(raw.get("benchmarks"), Mapping):
        raise ValueError("Invalid vision_ood_gate payload; missing 'benchmarks' mapping.")
    return raw


def compute_before_after_summary(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    before_ood: Mapping[str, Any] | None = None,
    after_ood: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute structured Before-vs-After deltas across overall & subtask metrics."""
    b_real = float(before["real_acc"])
    b_blank = float(before["blank_acc"])
    b_lift = float(before["real_minus_blank_lift_pp"])
    b_flip = float(before["flip_rate"])

    a_real = float(after["real_acc"])
    a_blank = float(after["blank_acc"])
    a_lift = float(after["real_minus_blank_lift_pp"])
    a_flip = float(after["flip_rate"])

    b_cats = before.get("by_subtask") or {}
    a_cats = after.get("by_subtask") or {}
    all_cats = sorted(set(b_cats.keys()) | set(a_cats.keys()))

    by_subtask: dict[str, dict[str, Any]] = {}
    for cat in all_cats:
        bc = b_cats.get(cat) or {}
        ac = a_cats.get(cat) or {}
        b_c_real = float(bc.get("real_acc", 0.0))
        b_c_blank = float(bc.get("blank_acc", 0.0))
        b_c_lift = float(bc.get("lift_pp", 0.0))
        a_c_real = float(ac.get("real_acc", 0.0))
        a_c_blank = float(ac.get("blank_acc", 0.0))
        a_c_lift = float(ac.get("lift_pp", 0.0))
        by_subtask[cat] = {
            "n": int(ac.get("n", bc.get("n", 0))),
            "before_real_acc": round(b_c_real, 4),
            "before_blank_acc": round(b_c_blank, 4),
            "before_lift_pp": round(b_c_lift, 2),
            "after_real_acc": round(a_c_real, 4),
            "after_blank_acc": round(a_c_blank, 4),
            "after_lift_pp": round(a_c_lift, 2),
            "delta_real_acc_pp": round((a_c_real - b_c_real) * 100.0, 2),
            "delta_lift_pp": round(a_c_lift - b_c_lift, 2),
        }

    ood_summary: dict[str, Any] | None = None
    if before_ood is not None and after_ood is not None:
        b_bm = before_ood.get("benchmarks") or {}
        a_bm = after_ood.get("benchmarks") or {}
        ood_summary = {}
        for bm_name in sorted(set(b_bm.keys()) | set(a_bm.keys())):
            bb = b_bm.get(bm_name) or {}
            ab = a_bm.get(bm_name) or {}
            ood_summary[bm_name] = {
                "n": int(ab.get("n", bb.get("n", 0))),
                "before_real_acc": bb.get("real_acc"),
                "before_lift_pp": bb.get("real_minus_blank_lift_pp"),
                "after_real_acc": ab.get("real_acc"),
                "after_lift_pp": ab.get("real_minus_blank_lift_pp"),
                "after_flip_rate": ab.get("flip_rate"),
            }

    return {
        "schema_version": "vision_before_after_demo_v1",
        "verdict": after.get("verdict", "NO-GO"),
        "before_label": str(before.get("label", "before")),
        "after_label": str(after.get("label", "after")),
        "deltas": {
            "real_acc_pp": round((a_real - b_real) * 100.0, 2),
            "blank_acc_pp": round((a_blank - b_blank) * 100.0, 2),
            "lift_pp": round(a_lift - b_lift, 2),
            "flip_rate_pp": round((a_flip - b_flip) * 100.0, 2),
        },
        "before": {
            "verdict": before.get("verdict", "NO-GO"),
            "n": int(before.get("n", 0)),
            "real_acc": round(b_real, 4),
            "blank_acc": round(b_blank, 4),
            "real_minus_blank_lift_pp": round(b_lift, 2),
            "flip_rate": round(b_flip, 4),
        },
        "after": {
            "verdict": after.get("verdict", "NO-GO"),
            "n": int(after.get("n", 0)),
            "real_acc": round(a_real, 4),
            "blank_acc": round(a_blank, 4),
            "real_minus_blank_lift_pp": round(a_lift, 2),
            "flip_rate": round(a_flip, 4),
        },
        "by_subtask": by_subtask,
        "ood_gate": ood_summary,
    }


def _render_verification_commands(
    *,
    after_label: str,
    endpoint_url: str,
    cracked_screen_image: str,
) -> list[str]:
    """Return copy-pasteable local & live curl verification commands."""
    cand_ref = after_label if ("/" in after_label or after_label.startswith(".")) else "<path_or_hf_ref_to_omni_v3_wave25>"
    return [
        "## Copy-Pasteable Verification Commands",
        "",
        "### 1. Local Real-World Demo (with `bennys-cracked-screen.jpg`)",
        "```bash",
        "PYTHONPATH=src .venv/bin/python scripts/eval_omni_realworld_demo.py \\",
        f"  --candidate {cand_ref} \\",
        f"  --cracked-screen-image {cracked_screen_image} \\",
        "  --device cuda \\",
        "  --out /tmp/omni_v3_wave25_realworld.json",
        "```",
        "",
        "### 2. Live API `curl` Check (`POST /v1/systemone`)",
        "```bash",
        f'IMG_B64=$(base64 -w0 "{cracked_screen_image}")',
        f'curl -sS -D - "{endpoint_url}" \\',
        '  -H "Content-Type: application/json" \\',
        '  -H "Authorization: Bearer ${HERB_API_KEY}" \\',
        "  -d @- <<EOF",
        "{",
        '  "model": "herb-omni",',
        '  "assets": {',
        '    "img_0": {',
        '      "type": "image",',
        '      "format": "jpeg",',
        '      "data_base64": "'"$IMG_B64"'"',
        "    }",
        "  },",
        '  "state": {',
        '    "image": "<img_0>",',
        '    "context": "Customer support warranty attachment."',
        "  },",
        '  "questions": {',
        '    "cracked": {',
        '      "type": "noul",',
        '      "instructions": "Is the device screen shown in this photograph visibly cracked or shattered?"',
        "    }",
        "  }",
        "}",
        "EOF",
        "```",
    ]


def render_before_after_card(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    before_ood: Mapping[str, Any] | None = None,
    after_ood: Mapping[str, Any] | None = None,
    endpoint_url: str = DEFAULT_ENDPOINT,
    cracked_screen_image: str = DEFAULT_CRACKED_SCREEN_IMAGE,
) -> str:
    """Render a crisp Founder Before-vs-After Demo Card in GitHub Markdown."""
    summary = compute_before_after_summary(
        before,
        after,
        before_ood=before_ood,
        after_ood=after_ood,
    )
    b = summary["before"]
    a = summary["after"]
    d = summary["deltas"]

    lines = [
        f"# Founder Vision Before/After Demo Card — **{summary['verdict']}**",
        "",
        f"- **Before (`{summary['before_label']}`):** "
        f"Real `{b['real_acc']*100:.1f}%` vs Blank `{b['blank_acc']*100:.1f}%` "
        f"(`{b['real_minus_blank_lift_pp']:+.1f} pp` lift, Flip `{b['flip_rate']*100:.1f}%`, Verdict `{b['verdict']}`)",
        f"- **After (`{summary['after_label']}`):** "
        f"Real **`{a['real_acc']*100:.1f}%`** vs Blank `{a['blank_acc']*100:.1f}%` "
        f"(**`{a['real_minus_blank_lift_pp']:+.1f} pp`** lift, Flip **`{a['flip_rate']*100:.1f}%`**, Verdict **{a['verdict']}**)",
        f"- **Net Gain:** Real Acc **`{d['real_acc_pp']:+.1f} pp`** | "
        f"Real-vs-Blank Lift **`{d['lift_pp']:+.1f} pp`** | "
        f"Flip Rate **`{d['flip_rate_pp']:+.1f} pp`**",
        "",
        "## Category Breakdown (Real vs Blank Control)",
        "",
        "| Category | N | Before Real / Blank (Lift) | After Real / Blank (Lift) | Δ Lift |",
        "|---|---:|---|---|---:|",
    ]

    for cat, m in summary["by_subtask"].items():
        b_str = f"{m['before_real_acc']*100:.1f}% / {m['before_blank_acc']*100:.1f}% (`{m['before_lift_pp']:+.1f}pp`)"
        a_str = f"**{m['after_real_acc']*100:.1f}%** / {m['after_blank_acc']*100:.1f}% (**`{m['after_lift_pp']:+.1f}pp`**)"
        lines.append(f"| `{cat}` | {m['n']} | {b_str} | {a_str} | **{m['delta_lift_pp']:+.1f}pp** |")

    b_examples = {e["item_id"]: e for e in (before.get("examples") or []) if "item_id" in e}
    a_examples = list(after.get("examples") or [])
    if a_examples:
        lines.extend(
            [
                "",
                "## Per-Example Visual Grounding (Real vs Blank Control)",
                "",
                "| Example | Gold | Before (Real / Blank) | After (Real / Blank) | Flip? |",
                "|---|---|---|---|---|",
            ]
        )
        for ex in a_examples:
            b_ex = b_examples.get(ex["item_id"])
            if b_ex is not None:
                b_mark = "PASS" if b_ex.get("real_ok") else "FAIL"
                b_str = f"`{b_ex['real_pred']}` ({float(b_ex['real_gold_prob']):.2f}, {b_mark}) / `{b_ex['blank_pred']}`"
            else:
                b_str = "—"
            a_mark = "PASS" if ex.get("real_ok") else "FAIL"
            a_str = f"**`{ex['real_pred']}`** ({float(ex['real_gold_prob']):.2f}, {a_mark}) / `{ex['blank_pred']}`"
            lines.append(
                f"| `{ex['item_id']}` | `{ex['gold']}` | {b_str} | {a_str} | {'YES' if ex.get('flipped') else 'no'} |"
            )

    if summary["ood_gate"] is not None:
        lines.extend(
            [
                "",
                "## OOD Real-vs-Blank Gate (`vision_ood_gate.py`)",
                "",
                "| Benchmark | N | Before Real (Lift) | After Real (Lift) | After Flip |",
                "|---|---:|---|---|---:|",
            ]
        )
        for bm_name, m in summary["ood_gate"].items():
            b_r = f"{m['before_real_acc']*100:.1f}%" if m["before_real_acc"] is not None else "—"
            b_l = f"{m['before_lift_pp']:+.1f}pp" if m["before_lift_pp"] is not None else "—"
            a_r = f"**{m['after_real_acc']*100:.1f}%**" if m["after_real_acc"] is not None else "—"
            a_l = f"**{m['after_lift_pp']:+.1f}pp**" if m["after_lift_pp"] is not None else "—"
            a_f = f"{m['after_flip_rate']*100:.1f}%" if m["after_flip_rate"] is not None else "—"
            lines.append(f"| `{bm_name}` | {m['n']} | {b_r} ({b_l}) | {a_r} ({a_l}) | {a_f} |")

    lines.append("")
    lines.extend(
        _render_verification_commands(
            after_label=summary["after_label"],
            endpoint_url=endpoint_url,
            cracked_screen_image=cracked_screen_image,
        )
    )
    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Render Founder Before-vs-After Real-World Vision Demo Card.")
    ap.add_argument(
        "--before",
        type=Path,
        default=DEFAULT_BASELINE_PATH,
        help=f"Baseline eval_omni_realworld_demo JSON (default: {DEFAULT_BASELINE_PATH}).",
    )
    ap.add_argument(
        "--after",
        type=Path,
        required=True,
        help="Candidate eval_omni_realworld_demo JSON (e.g. Cluster F omni_v3_wave25).",
    )
    ap.add_argument("--before-ood", type=Path, default=None, help="Optional baseline vision_ood_gate JSON.")
    ap.add_argument("--after-ood", type=Path, default=None, help="Optional candidate vision_ood_gate JSON.")
    ap.add_argument("--endpoint", type=str, default=DEFAULT_ENDPOINT, help="Live API URL for curl snippet.")
    ap.add_argument(
        "--cracked-screen-image",
        type=str,
        default=DEFAULT_CRACKED_SCREEN_IMAGE,
        help="Path to bennys-cracked-screen.jpg for copy-pasteable verification commands.",
    )
    ap.add_argument("--markdown-out", type=Path, default=None, help="Optional path to write Markdown card.")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON summary.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    before = load_realworld_payload(args.before)
    after = load_realworld_payload(args.after)
    before_ood = load_ood_gate_payload(args.before_ood) if args.before_ood is not None else None
    after_ood = load_ood_gate_payload(args.after_ood) if args.after_ood is not None else None

    md = render_before_after_card(
        before,
        after,
        before_ood=before_ood,
        after_ood=after_ood,
        endpoint_url=args.endpoint,
        cracked_screen_image=args.cracked_screen_image,
    )
    print(md, flush=True)

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")

    if args.json_out is not None:
        summary = compute_before_after_summary(
            before,
            after,
            before_ood=before_ood,
            after_ood=after_ood,
        )
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
