#!/usr/bin/env python3
"""Read-only Vast.ai pretraining topology planner, throughput modeler, and budget estimator.

Designs and verifies:
  1. Exact per-token FLOPs (accounting for 2:1 sliding=128 / global attention),
     VRAM footprint (DDP vs FSDP2 ZeRO-2 / ZeRO-3 under AdamW vs Muon+AdamW),
     and projected MFU / tok-per-sec across live Vast.ai GPU offers.
  2. Read-only live offer discovery via `testforge.box.vast_fleet` (NEVER calls
     `launch_instance` or `destroy_instance`, and strictly excludes hands-off
     nodes such as `63454332` and `bolt*`).
  3. Concrete `$250`, `$1,000`, and `$5,000` budget tier schedules and
     `Vast <-> HF Bucket -> Cloudflare R2` `/dev/shm` streaming guardrails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from testforge.box.vast_fleet import GuardrailConfig, run_vastai_json, search_offers  # noqa: E402

try:  # Optional integration with @vp-scaling's module once merged
    from testforge.training import pretrain_scaling as _pretrain_scaling  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    _pretrain_scaling = None

DEFAULT_CONFIG_PATH = _REPO_ROOT / "configs" / "pretrain_vast_tiers_v1.json"

# Read-only discovery target SKUs covering verified + relaxed searches
DEFAULT_DISCOVERY_TARGETS: tuple[tuple[str, int], ...] = (
    ("RTX_PRO_6000_S", 8),
    ("RTX_PRO_6000_WS", 8),
    ("RTX_PRO_6000_S", 4),
    ("RTX_5090", 8),
    ("H200", 8),
    ("H200", 4),
    ("B200", 8),
    ("B200", 4),
    ("H100_SXM", 8),
    ("H100_SXM", 4),
    ("A100_SXM4", 8),
    ("A100_SXM4", 4),
    ("L40S", 8),
)


def load_tier_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Loads `configs/pretrain_vast_tiers_v1.json`."""
    return json.loads(path.read_text(encoding="utf-8"))


def compute_effective_attention_ctx(seq_len: int, window_pattern: Sequence[int | None]) -> float:
    """Computes effective context length per layer under hybrid local/global attention."""
    if not window_pattern:
        return float(seq_len)
    eff_per_layer: list[float] = []
    for radius in window_pattern:
        if radius is None:
            eff_per_layer.append(float(seq_len))
        else:
            # Bidirectional sliding window of +/- radius tokens covers up to 2 * radius tokens.
            eff_per_layer.append(float(min(seq_len, 2 * int(radius))))
    return sum(eff_per_layer) / float(len(eff_per_layer))


def compute_flops_per_token(model_spec: Mapping[str, Any], seq_len: int) -> dict[str, float]:
    """Returns matmul, attention, total, and naive-6N GFLOPs/token for a model tier."""
    non_embed_m = float(model_spec["non_embed_backbone_params_m"])
    total_m = float(model_spec["total_params_m"])
    num_layers = int(model_spec["num_layers"])
    hidden_size = int(model_spec["hidden_size"])
    pattern = model_spec.get("window_pattern", [128, 128, None])

    s_eff = compute_effective_attention_ctx(seq_len, pattern)
    matmul_gflops = 6.0 * non_embed_m / 1e3
    # 12 * L * S_eff * H accounts for QK^T + AV in forward (4) and backward (8).
    attn_gflops = 12.0 * num_layers * s_eff * hidden_size / 1e9
    total_gflops = matmul_gflops + attn_gflops
    naive_6n_gflops = 6.0 * total_m / 1e3
    return {
        "effective_attn_ctx": round(s_eff, 2),
        "matmul_gflops_per_tok": round(matmul_gflops, 4),
        "attn_gflops_per_tok": round(attn_gflops, 4),
        "total_gflops_per_tok": round(total_gflops, 4),
        "naive_6n_gflops_per_tok": round(naive_6n_gflops, 4),
    }


def estimate_vram_per_gpu_gib(
    model_spec: Mapping[str, Any],
    *,
    num_gpus: int,
    strategy: str,
    optimizer: str = "muon_adamw_hybrid",
    micro_batch_tokens: int = 8192,
    activation_checkpointing: bool = True,
) -> dict[str, float]:
    """Estimates static + activation VRAM per GPU in GiB for DDP vs FSDP2."""
    total_params = float(model_spec["total_params_m"]) * 1e6
    num_layers = int(model_spec["num_layers"])
    hidden_size = int(model_spec["hidden_size"])
    intermediate_size = int(model_spec["intermediate_size"])

    # Static bytes/param: AdamW = 18 B (bf16 p + bf16 g + fp32 master + m + v);
    # Muon+AdamW hybrid saves ~5 B/param (1 momentum buffer on 2D hidden weights).
    bytes_per_param = 18.0 if optimizer == "adamw" else 13.0
    static_total_bytes = total_params * bytes_per_param

    strat_upper = strategy.upper()
    if "ZERO3" in strat_upper or "FULL_SHARD" in strat_upper:
        static_per_gpu_bytes = static_total_bytes / max(1, num_gpus)
        # Transient single-layer unsharded gather buffer (~10% overhead)
        static_per_gpu_bytes += (total_params * 4.0) / max(1, num_layers)
    elif "ZERO2" in strat_upper or "FSDP2" in strat_upper:
        # Params (2B) replicated during forward/backward or unsharded; grads + master + opt sharded
        sharded_bytes = total_params * (bytes_per_param - 2.0) / max(1, num_gpus)
        static_per_gpu_bytes = (total_params * 2.0) + sharded_bytes
    else:
        static_per_gpu_bytes = static_total_bytes

    # Activation footprint (rough analytical estimate in BF16):
    # Full checkpointing retains layer inputs (~2*B*S*H*L bytes) + 1-2 recomputed layer peak.
    per_layer_act_bytes = float(micro_batch_tokens) * (10.0 * hidden_size + 6.0 * intermediate_size) * 2.0
    if activation_checkpointing:
        act_bytes = (float(micro_batch_tokens) * hidden_size * 2.0 * num_layers) + (1.5 * per_layer_act_bytes)
    else:
        act_bytes = num_layers * per_layer_act_bytes

    static_gib = static_per_gpu_bytes / (1024.0**3)
    act_gib = act_bytes / (1024.0**3)
    return {
        "static_gib": round(static_gib, 2),
        "activation_gib": round(act_gib, 2),
        "total_estimated_gib": round(static_gib + act_gib, 2),
    }


def project_cluster_throughput(
    offer: Mapping[str, Any],
    model_spec: Mapping[str, Any],
    *,
    seq_len: int = 4096,
    mfu: float | None = None,
) -> dict[str, float]:
    """Projects tokens/sec, tokens/hr, and $/1B tokens for a Vast offer + model tier."""
    flops = compute_flops_per_token(model_spec, seq_len=seq_len)
    gflops_per_tok = flops["total_gflops_per_tok"]
    peak_bf16_tflops = float(offer["dense_bf16_tflops_total"])
    interconnect = str(offer.get("interconnect", "")).lower()

    if mfu is None:
        is_nvlink = ("nvlink" in interconnect) and ("no nvlink" not in interconnect)
        base_mfu = 0.44 if is_nvlink else 0.37
        # Tiny 50M proxy loses ~8pp MFU to kernel launch overhead; 32k loses ~5pp to attention/FSDP
        if float(model_spec["total_params_m"]) < 80.0:
            base_mfu -= 0.08
        if seq_len >= 16384:
            base_mfu -= 0.05
        mfu = max(0.22, base_mfu)

    achieved_tflops = peak_bf16_tflops * mfu
    tok_per_sec = (achieved_tflops * 1e12) / (gflops_per_tok * 1e9)
    tok_per_hr_b = (tok_per_sec * 3600.0) / 1e9
    dph = float(offer["dph_total"])
    cost_per_1b_usd = dph / max(tok_per_hr_b, 1e-9)

    return {
        "mfu": round(mfu, 3),
        "achieved_bf16_tflops": round(achieved_tflops, 1),
        "tok_per_sec": round(tok_per_sec, 0),
        "tokens_per_hr_b": round(tok_per_hr_b, 2),
        "usd_per_1b_tokens": round(cost_per_1b_usd, 3),
    }


def discover_live_offers_readonly(
    *,
    include_relaxed: bool = True,
    max_dph: float = 90.0,
) -> list[dict[str, Any]]:
    """Queries live Vast.ai offers strictly read-only (`search` only, never `launch`/`destroy`)."""
    strict_cfg = GuardrailConfig.from_env()
    relaxed_cfg = GuardrailConfig(
        max_dph=max_dph,
        max_clusters=strict_cfg.max_clusters,
        max_fleet_dph=max_dph,
        verified_only=True,
        min_reliability=0.97,
        min_inet_down=500.0,
        min_disk_gb=200,
    )
    results: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    for gpu_name, num_gpus in DEFAULT_DISCOVERY_TARGETS:
        offers = search_offers(
            gpu_name=gpu_name,
            num_gpus=num_gpus,
            cfg=relaxed_cfg if include_relaxed else strict_cfg,
            limit=3,
        )
        for o in offers:
            oid = int(o.get("id") or 0)
            if oid in seen_ids:
                continue
            seen_ids.add(oid)
            dph = float(o.get("dph_total") or 0.0)
            rel = float(o.get("reliability") or 0.0)
            inet = float(o.get("inet_down") or 0.0)
            disk = float(o.get("disk_space") or 0.0)
            passes_default = (
                dph <= strict_cfg.max_dph
                and rel >= strict_cfg.min_reliability
                and inet >= strict_cfg.min_inet_down
                and disk >= strict_cfg.min_disk_gb
            )
            results.append(
                {
                    "offer_id": oid,
                    "gpu_name": str(o.get("gpu_name") or ""),
                    "num_gpus": int(o.get("num_gpus") or 0),
                    "dph_total": round(dph, 2),
                    "reliability": round(rel, 3),
                    "inet_down_mbps": round(inet, 0),
                    "disk_gb": round(disk, 0),
                    "vram_per_gpu_gib": round(float(o.get("gpu_ram") or 0.0) / 1024.0, 1),
                    "cpu_ram_gib": round(float(o.get("cpu_ram") or 0.0) / 1024.0, 0),
                    "location": str(o.get("geolocation") or ""),
                    "passes_default_guardrails": passes_default,
                }
            )

    if include_relaxed:
        # Also surface H100 offers with low disk (<200 GB) transparently flagged
        h100_rows = run_vastai_json(["search", "offers", "rentable=true num_gpus>=4 gpu_name=H100_SXM", "-o", "dph_total"]) or []
        for o in h100_rows[:3]:
            oid = int(o.get("id") or 0)
            if oid in seen_ids:
                continue
            seen_ids.add(oid)
            results.append(
                {
                    "offer_id": oid,
                    "gpu_name": str(o.get("gpu_name") or ""),
                    "num_gpus": int(o.get("num_gpus") or 0),
                    "dph_total": round(float(o.get("dph_total") or 0.0), 2),
                    "reliability": round(float(o.get("reliability") or 0.0), 3),
                    "inet_down_mbps": round(float(o.get("inet_down") or 0.0), 0),
                    "disk_gb": round(float(o.get("disk_space") or 0.0), 0),
                    "vram_per_gpu_gib": round(float(o.get("gpu_ram") or 0.0) / 1024.0, 1),
                    "cpu_ram_gib": round(float(o.get("cpu_ram") or 0.0) / 1024.0, 0),
                    "location": str(o.get("geolocation") or ""),
                    "passes_default_guardrails": False,
                }
            )

    results.sort(key=lambda r: (not r["passes_default_guardrails"], r["dph_total"]))
    return results


def validate_plan_invariants(cfg: Mapping[str, Any]) -> list[str]:
    """Validates budget caps, guardrail flags, hands-off safety rails, and math consistency."""
    errors: list[str] = []

    rails = cfg.get("rails", {})
    if not rails.get("read_only_vast_discovery_only"):
        errors.append("rails.read_only_vast_discovery_only must be true")
    if not rails.get("zero_testforge_hub_nat_relay"):
        errors.append("rails.zero_testforge_hub_nat_relay must be true")
    if 63454332 not in rails.get("hands_off_vast_ids", []):
        errors.append("63454332 must appear in rails.hands_off_vast_ids")

    models = cfg.get("model_tiers", {})
    for name in ("herb_50m_proxy", "herb_150m", "herb_380m", "herb_500m"):
        if name not in models:
            errors.append(f"Missing required model tier: {name}")

    default_max_dph = float(rails.get("default_guardrails", {}).get("max_dph", 18.0))
    for offer in cfg.get("live_vast_offers_snapshot", []):
        if offer.get("passes_default_guardrails") and float(offer.get("dph_total", 0.0)) > default_max_dph:
            errors.append(f"Offer {offer.get('offer_id')} marked passes_default_guardrails but exceeds max_dph={default_max_dph}")

    for tier in cfg.get("budget_tiers", []):
        budget = float(tier["budget_usd"])
        alloc_cost = sum(float(a["cost_usd"]) for a in tier["allocations"])
        alloc_hours = sum(float(a["hours"]) for a in tier["allocations"])
        if alloc_cost > budget + 1e-6:
            errors.append(f"Tier {tier['tier_id']} allocations sum ${alloc_cost:.2f} > budget ${budget:.2f}")
        if abs(alloc_cost - float(tier["projected_spend_usd"])) > 0.25:
            errors.append(
                f"Tier {tier['tier_id']} alloc_cost ${alloc_cost:.2f} != projected_spend_usd ${tier['projected_spend_usd']:.2f}"
            )
        if abs(alloc_hours - float(tier["total_hours"])) > 0.15:
            errors.append(f"Tier {tier['tier_id']} alloc_hours {alloc_hours:.2f} != total_hours {tier['total_hours']:.2f}")

    return errors


def render_markdown_report(cfg: Mapping[str, Any], *, live_offers: Sequence[Mapping[str, Any]] | None = None) -> str:
    """Formats throughput projections, VRAM fit, and $250/$1k/$5k tables as Markdown."""
    lines: list[str] = []
    models = cfg["model_tiers"]
    offers = cfg["live_vast_offers_snapshot"]

    lines.append("# Herb From-Scratch Pretraining Topology & Costed Vast.ai Tiers")
    lines.append(f"- Snapshot UTC: `{cfg['captured_at_utc']}` | Pretrain Scaling Module Integrated: `{_pretrain_scaling is not None}`")
    lines.append("")
    lines.append("## 1. Per-Token Compute & VRAM Matrix (AdamW vs Muon+AdamW)")
    lines.append("| Model Tier | Total / Non-Embed Params | `4k` GFLOPs/tok (vs 6N) | `32k` GFLOPs/tok | DDP Static (Muon/AdamW) | FSDP2-ZeRO2 Static (8x) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for mname, mspec in models.items():
        f4 = compute_flops_per_token(mspec, 4096)
        f32 = compute_flops_per_token(mspec, 32768)
        v_ddp_m = estimate_vram_per_gpu_gib(mspec, num_gpus=8, strategy="DDP", optimizer="muon_adamw_hybrid")
        v_ddp_a = estimate_vram_per_gpu_gib(mspec, num_gpus=8, strategy="DDP", optimizer="adamw")
        v_fsdp = estimate_vram_per_gpu_gib(mspec, num_gpus=8, strategy="FSDP2_ZERO2", optimizer="muon_adamw_hybrid")
        lines.append(
            f"| `{mname}` | {mspec['total_params_m']:.2f}M / {mspec['non_embed_backbone_params_m']:.2f}M | "
            f"{f4['total_gflops_per_tok']:.3f} ({f4['naive_6n_gflops_per_tok']:.3f}) | "
            f"{f32['total_gflops_per_tok']:.3f} | "
            f"{v_ddp_m['static_gib']:.2f} / {v_ddp_a['static_gib']:.2f} GiB | "
            f"{v_fsdp['static_gib']:.2f} GiB (+{v_fsdp['activation_gib']:.2f} act) |"
        )

    lines.append("")
    lines.append("## 2. Projected `herb_380m` Throughput Across Live Vast.ai Clusters (`seq=4096`, BF16)")
    lines.append("| Offer ID | Cluster | $/hr | Default Guardrail? | Dense BF16 TFLOPS | Est MFU | tok/s | B tok/hr | $/1B tok |")
    lines.append("|---:|---|---:|:---:|---:|---:|---:|---:|---:|")
    h380 = models["herb_380m"]
    for off in offers:
        proj = project_cluster_throughput(off, h380, seq_len=4096)
        ok = "PASS" if off["passes_default_guardrails"] else "OVERRIDE"
        lines.append(
            f"| `{off['offer_id']}` | {off['num_gpus']}x {off['gpu_name']} ({off['location']}) | "
            f"${off['dph_total']:.2f} | {ok} | {off['dense_bf16_tflops_total']:.0f} | "
            f"{proj['mfu']*100:.1f}% | {proj['tok_per_sec']:,.0f} | {proj['tokens_per_hr_b']:.2f}B | ${proj['usd_per_1b_tokens']:.3f} |"
        )

    lines.append("")
    lines.append("## 3. Budget Tier Proposals (`$250`, `$1,000`, `$5,000`)")
    for tier in cfg["budget_tiers"]:
        rec = tier["recommended_cluster"]
        lines.append(
            f"### {tier['title']} — `${tier['projected_spend_usd']:.2f}` / `${tier['budget_usd']:.0f}` "
            f"({tier['total_hours']:.1f}h on `{rec['gpu_label']}` `id={rec['offer_id']}` @ `${rec['dph_total']:.2f}/hr`)"
        )
        for alloc in tier["allocations"]:
            lines.append(
                f"- **{alloc['phase']}** (`{alloc['model_tier']}`, `{alloc['topology']}`, `seq={alloc['seq_len']}`): "
                f"`{alloc['hours']:.1f}h` / `${alloc['cost_usd']:.2f}` -> `{alloc['target_tokens_b']:.1f}B` tokens ({alloc['note']})"
            )
        lines.append("")

    if live_offers is not None:
        lines.append("## 4. Live Read-Only Vast Discovery Check")
        lines.append(f"Discovered `{len(live_offers)}` live offers right now:")
        for o in live_offers[:10]:
            lines.append(
                f"- `id={o['offer_id']}` {o['num_gpus']}x {o['gpu_name']} `${o['dph_total']:.2f}/hr` "
                f"rel={o['reliability']} inet={o['inet_down_mbps']:.0f}Mb disk={o['disk_gb']:.0f}GB "
                f"guardrail={'PASS' if o['passes_default_guardrails'] else 'OVERRIDE'} ({o['location']})"
            )

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only Vast.ai pretraining tier & topology planner")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--live", action="store_true", help="Run live read-only vastai search offers discovery")
    parser.add_argument("--max-dph", type=float, default=90.0)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--markdown", action="store_true")
    parser.add_argument("--check", action="store_true", help="Validate plan invariants and exit non-zero on error")
    args = parser.parse_args(argv)

    cfg = load_tier_config(args.config)
    errors = validate_plan_invariants(cfg)
    if args.check:
        if errors:
            for err in errors:
                print(f"[ERROR] {err}", file=sys.stderr)
            return 2
        print(f"OK: {args.config.name} passed all topology, guardrail, and budget invariants.")
        if not args.json and not args.markdown and not args.live:
            return 0

    live_offers = discover_live_offers_readonly(include_relaxed=True, max_dph=args.max_dph) if args.live else None

    if args.json:
        out = {
            "config": cfg,
            "throughput_herb_380m_seq4096": {
                str(o["offer_id"]): project_cluster_throughput(o, cfg["model_tiers"]["herb_380m"], seq_len=4096)
                for o in cfg["live_vast_offers_snapshot"]
            },
            "invariant_errors": errors,
        }
        if live_offers is not None:
            out["live_offers"] = live_offers
        print(json.dumps(out, indent=2))
        return 0 if not errors else 2

    print(render_markdown_report(cfg, live_offers=live_offers))
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
