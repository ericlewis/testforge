"""FP64-accumulated WiSE-FT parameter blending sweep & checkpoint selector.

Interpolates the fine-tuned encoder backbone with `decisions-17m` (or any base HF
backbone) in FP64 (`(1 - alpha) * theta_base + alpha * theta_ft`), preserving the
fine-tuned typed decision head (`head.*`), and evaluates Pareto retention vs. transfer
across multiple datasets and the 216-case `field_lines` workflow bench.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import torch

    from testforge.eval.workflow_bench import predict_workflow_records, render_workflow_state, score_workflow_predictions
    from testforge.modeling.decision_model import TypedDecisionModel
    from testforge.modeling.heads import NativeJointCosineHead
    from testforge.schemalab.workflow_generator import generate_workflows
    from testforge.training.train_from_scratch import evaluate_items, load_tern_parquet_examples, pretokenize_examples

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


if _HAS_TORCH:

    def blend_state_dicts_fp64(
        base_sd: Mapping[str, torch.Tensor],
        ft_sd: Mapping[str, torch.Tensor],
        alpha: float,
    ) -> dict[str, torch.Tensor]:
        """
        Blends matching floating-point tensors in FP64 and rounds to `ft_sd` dtype:
            theta(alpha) = (1 - alpha) * base + alpha * ft
        Non-matching keys (e.g. `head.*` when blending a backbone-only base) stay at `ft`.
        """
        a = float(alpha)
        if not (0.0 <= a <= 1.0):
            raise ValueError(f"alpha must lie in [0, 1], got {alpha}")
        blended: dict[str, torch.Tensor] = {}
        matched = 0
        for key, ft_t in ft_sd.items():
            base_t = base_sd.get(key)
            if (
                base_t is not None
                and base_t.shape == ft_t.shape
                and ft_t.is_floating_point()
                and base_t.is_floating_point()
            ):
                interp = ((1.0 - a) * base_t.to(dtype=torch.float64, device="cpu") + a * ft_t.to(dtype=torch.float64, device="cpu"))
                blended[key] = interp.to(dtype=ft_t.dtype)
                matched += 1
            else:
                blended[key] = ft_t.detach().clone()
        return blended

    def run_wise_ft_sweep(
        *,
        base_model_dir: str | Path,
        finetuned_dir: str | Path,
        alphas: Sequence[float],
        eval_specs: Sequence[str],
        max_rows: int = 1000,
        max_seq_len: int = 1024,
        batch_size: int = 16,
        run_workflow_panel: bool = False,
        primary_metric_split: str | None = None,
        save_best_dir: str | Path | None = None,
        use_cpu: bool = False,
    ) -> dict[str, Any]:
        from transformers import AutoModel, AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() and not use_cpu else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(finetuned_dir, trust_remote_code=True, local_files_only=True)
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id

        base_backbone = AutoModel.from_pretrained(
            base_model_dir, trust_remote_code=True, local_files_only=True, torch_dtype=torch.float32
        )
        base_bb_sd = {k: v.detach().cpu().clone() for k, v in base_backbone.state_dict().items()}
        del base_backbone

        ft_model = TypedDecisionModel.from_hf_pretrained(
            finetuned_dir, trust_remote_code=True, local_files_only=True
        ).to(device)
        ft_model.eval()
        ft_bb_sd = {k: v.detach().cpu().clone() for k, v in ft_model.backbone.state_dict().items()}
        ft_head_sd = {k: v.detach().cpu().clone() for k, v in ft_model.head.state_dict().items()}

        base_head_sd: dict[str, torch.Tensor] | None = None
        base_path = Path(base_model_dir)
        if isinstance(ft_model.head, NativeJointCosineHead) and (base_path / "joint_head.safetensors").exists():
            from safetensors.torch import load_file

            cand = load_file(str(base_path / "joint_head.safetensors"))
            if set(cand.keys()) == set(ft_head_sd.keys()) and all(cand[k].shape == ft_head_sd[k].shape for k in ft_head_sd):
                base_head_sd = {k: v.detach().cpu().clone() for k, v in cand.items()}
        elif (base_path / "decision_head.pt").exists():
            cand = torch.load(base_path / "decision_head.pt", map_location="cpu")
            if isinstance(cand, dict) and set(cand.keys()) == set(ft_head_sd.keys()) and all(
                cand[k].shape == ft_head_sd[k].shape for k in ft_head_sd
            ):
                base_head_sd = {k: v.detach().cpu().clone() for k, v in cand.items()}

        eval_datasets: dict[str, Any] = {}
        for spec_str in eval_specs:
            if "=" not in spec_str:
                raise ValueError(f"--eval-parquets must be name=path, got {spec_str!r}")
            name, pat = spec_str.split("=", 1)
            ex_list, _ = load_tern_parquet_examples([pat], max_rows=max_rows, seed=42)
            items, _ = pretokenize_examples(
                ex_list, tokenizer, max_seq_len=max_seq_len, pad_token_id=pad_id, sep_token_id=sep_id
            )
            eval_datasets[name] = items

        wf_records = list(generate_workflows(seed=3407, families_per_cell=12)) if run_workflow_panel else []

        results: dict[str, Any] = {
            "base_model": str(base_model_dir),
            "finetuned_model": str(finetuned_dir),
            "head_blended": bool(base_head_sd is not None),
            "alphas": [float(a) for a in alphas],
            "sweep": [],
        }

        best_alpha: float | None = None
        best_score = -1.0
        target_split = primary_metric_split or (next(iter(eval_datasets)) if eval_datasets else None)

        for alpha in alphas:
            a_val = float(alpha)
            blended_bb = blend_state_dicts_fp64(base_bb_sd, ft_bb_sd, a_val)
            ft_model.backbone.load_state_dict(
                {k: v.to(device=device) for k, v in blended_bb.items()}, strict=True
            )
            if base_head_sd is not None:
                blended_hd = blend_state_dicts_fp64(base_head_sd, ft_head_sd, a_val)
                ft_model.head.load_state_dict(
                    {k: v.to(device=device) for k, v in blended_hd.items()}, strict=True
                )
            row: dict[str, Any] = {"alpha": a_val, "eval": {}}
            for name, items in eval_datasets.items():
                ev = evaluate_items(ft_model, items, batch_size=batch_size, pad_token_id=pad_id, device=device)
                ev.pop("_cache", None)
                row["eval"][name] = ev["overall"]
            if wf_records:
                p_preds, s_preds = predict_workflow_records(
                    ft_model,
                    tokenizer,
                    wf_records,
                    state_renderer=lambda r: render_workflow_state(r, "field_lines"),
                    device=device,
                    max_seq_len=max_seq_len,
                )
                row["workflow_field_lines"] = score_workflow_predictions(wf_records, p_preds, s_preds)
            results["sweep"].append(row)

            # Select best alpha by mean accuracy across eval splits (or workflow original if no parquets)
            if eval_datasets:
                mean_acc = sum(row["eval"][n]["accuracy"] for n in eval_datasets) / float(len(eval_datasets))
                score = row["eval"][target_split]["accuracy"] * 0.5 + mean_acc * 0.5 if target_split else mean_acc
            elif wf_records:
                score = float(row["workflow_field_lines"]["original"]["primary_correct"])
            else:
                score = 0.0
            if score > best_score:
                best_score = score
                best_alpha = a_val

        results["best_alpha"] = best_alpha
        if save_best_dir is not None and best_alpha is not None:
            blended_bb = blend_state_dicts_fp64(base_bb_sd, ft_bb_sd, best_alpha)
            ft_model.backbone.load_state_dict({k: v.to(device=device) for k, v in blended_bb.items()}, strict=True)
            if base_head_sd is not None:
                blended_hd = blend_state_dicts_fp64(base_head_sd, ft_head_sd, best_alpha)
                ft_model.head.load_state_dict({k: v.to(device=device) for k, v in blended_hd.items()}, strict=True)
            out_dir = Path(save_best_dir)
            ft_model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
            results["saved_best_dir"] = str(out_dir)
        return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="FP64 WiSE-FT Blend & Retention Sweep")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--finetuned-model", required=True)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--eval-parquets", nargs="*", default=[])
    parser.add_argument("--max-rows", type=int, default=1000)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--run-workflow-panel", action="store_true")
    parser.add_argument("--primary-split", default=None)
    parser.add_argument("--save-best-dir", default=None)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args(argv)
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for wise_ft")
    res = run_wise_ft_sweep(
        base_model_dir=args.base_model,
        finetuned_dir=args.finetuned_model,
        alphas=args.alphas,
        eval_specs=args.eval_parquets,
        max_rows=args.max_rows,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        run_workflow_panel=args.run_workflow_panel,
        primary_metric_split=args.primary_split,
        save_best_dir=args.save_best_dir,
        use_cpu=args.cpu,
    )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
