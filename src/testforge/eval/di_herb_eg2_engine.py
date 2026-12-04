"""In-process `apolinario/decision-index` Engine adapter for `HerbEmbeddingGemma2` (EG2 Omni).

Enforces Decision Index compliance:
- `max_seq_len=32768` (configurable via `--option max_seq_len=...` or `HERB_MAX_SEQ_LEN`)
- `on_overflow="error"` (NEVER truncates state; raises `Unsupported` if tokenized `seq_len > max_seq_len`)
- `cal_a` / `cal_b` 6-parameter log-cardinality temperature scaling from `herb_eg2_config.json`
- Canonical `noul` `"false"` / `"true"` key-based resolution (`R1`) and score-key preservation
- Spark / `aarch64` Triton guard (`apply_spark_triton_guard`)

Usage with `apolinario/decision-index`:
    HERB_EG2_PROCESSOR_PATH=/path/to/eg2_proc PYTHONPATH="src" \\
    python -m decision_index run --edition 0.3 --rows eval/fixed-1k.jsonl.gz \\
      --engine testforge.eval.di_herb_eg2_engine:HerbEG2Engine \\
      --option model=/path/to/checkpoint \\
      --option max_seq_len=32768 --option orders=1 \\
      --out runs/eg2-omni-fixed1k
"""

from __future__ import annotations

import json
import os
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from testforge.eval.di_herb_engine import (
    DEFAULT_MAX_SEQ_LEN,
    Unsupported,
    _BaseEngine,
    _is_capacity_overflow,
    apply_spark_triton_guard,
)
from testforge.eval.di_herb_rust_engine import (
    _as_bool,
    _remap_answer,
    format_systemone_question,
)
from testforge.modeling.herb_embeddinggemma2 import (
    DEFAULT_EG2_MODEL_ID,
    apply_eg2_modality_type_calibrator,
    infer_eg2_item_modality,
    load_eg2_checkpoint,
    move_model_inputs,
    ordered_option_pairs,
    prepare_eg2_decision_batch,
)


def _has_tokenizer_files(directory: Path) -> bool:
    return any(
        (directory / fname).is_file()
        for fname in ("tokenizer.json", "tokenizer_config.json", "processor_config.json")
    )


def resolve_eg2_processor_source(
    model_path_or_id: str,
    *,
    processor_path: str | None = None,
    backbone_model_id: str | None = None,
) -> str:
    """Resolve the local directory or HF repo ID holding `EmbeddingGemma2Processor`."""
    candidates: list[Path] = []
    explicit_proc = (processor_path or os.environ.get("HERB_EG2_PROCESSOR_PATH") or "").strip()
    if explicit_proc:
        candidates.append(Path(explicit_proc).expanduser())
    model_p = Path(model_path_or_id).expanduser()
    if model_p.is_dir():
        candidates.extend([model_p, model_p / "processor", model_p / "backbone"])

    for cand in candidates:
        if cand.is_dir() and _has_tokenizer_files(cand):
            return str(cand)
    return str(backbone_model_id or model_path_or_id or DEFAULT_EG2_MODEL_ID)


def resolve_eg2_processor(
    model_path_or_id: str,
    *,
    processor_path: str | None = None,
    backbone_model_id: str | None = None,
) -> Any:
    """Resolve and load the HuggingFace `EmbeddingGemma2Processor` for a checkpoint."""
    from transformers import AutoProcessor

    target = resolve_eg2_processor_source(
        model_path_or_id,
        processor_path=processor_path,
        backbone_model_id=backbone_model_id,
    )
    offline = _as_bool(os.environ.get("HF_HUB_OFFLINE"), default=False)
    try:
        return AutoProcessor.from_pretrained(target, trust_remote_code=True, local_files_only=offline or Path(target).is_dir())
    except Exception:
        if offline:
            raise
        return AutoProcessor.from_pretrained(target, trust_remote_code=True, local_files_only=True)


def _resolve_noul_probabilities(prob_map: Mapping[str, float]) -> tuple[float, float]:
    """Resolve `(p_true, p_false)` strictly by slot key (`R1`), never by positional assumption."""
    low = {str(k).strip().lower(): float(v) for k, v in prob_map.items()}
    p_true: float | None = None
    p_false: float | None = None
    for pk in ("true", "yes", "1"):
        if pk in low:
            p_true = low[pk]
            break
    for nk in ("false", "no", "0"):
        if nk in low:
            p_false = low[nk]
            break
    if p_true is None and p_false is not None:
        p_true = max(0.0, min(1.0, 1.0 - p_false))
    if p_false is None and p_true is not None:
        p_false = max(0.0, min(1.0, 1.0 - p_true))
    if p_true is None or p_false is None:
        vals = list(prob_map.values())
        if len(vals) >= 2:
            p_false, p_true = float(vals[0]), float(vals[1])
        else:
            p_true = float(vals[0]) if vals else 0.5
            p_false = 1.0 - p_true
    tot = p_true + p_false
    if tot > 0.0:
        return float(p_true / tot), float(p_false / tot)
    return 0.5, 0.5


def _build_choice_permutations(
    options: Mapping[str, Any],
    orders: int,
    *,
    seed_key: str,
) -> list[tuple[dict[str, str], bool]]:
    """Build deterministic choice option orderings for `orders >= 1` permutation averaging."""
    canon_pairs = ordered_option_pairs(options, "choice", preserve_option_order=False)
    canon_dict = {k: v for k, v in canon_pairs}
    if orders <= 1 or len(canon_pairs) <= 1:
        return [(canon_dict, False)]

    runs: list[tuple[dict[str, str], bool]] = [(canon_dict, False)]
    keys = [k for k, _ in canon_pairs]
    rng = random.Random(f"eg2:{seed_key}:{len(keys)}")
    for order_idx in range(1, orders):
        perm = list(keys)
        if len(perm) == 2:
            if order_idx % 2 == 1:
                perm.reverse()
        else:
            shift = order_idx % len(perm)
            perm = perm[shift:] + perm[:shift]
            if order_idx >= len(perm):
                rng.shuffle(perm)
        runs.append(({k: canon_dict[k] for k in perm}, True))
    return runs


class HerbEG2Engine(_BaseEngine):
    """In-process Decision Index engine wrapping `HerbEmbeddingGemma2`."""

    name = "herb-eg2"
    latency = "In-process HerbEmbeddingGemma2 decision forward pass (tokenization + forward + calibrated head)."

    def __init__(
        self,
        model: str = DEFAULT_EG2_MODEL_ID,
        revision: str | None = None,
        processor_path: str | None = None,
        device: str | None = None,
        dtype: str = "bfloat16",
        max_seq_len: int | str | None = None,
        orders: int | str = 1,
        calibrate: Any = True,
        batch_size: int | str = 8,
        eager_attention: Any = False,
        _model_instance: Any | None = None,
        _processor: Any | None = None,
        **options: Any,
    ) -> None:
        super().__init__(**options)
        self.spark_triton_guard = apply_spark_triton_guard()
        self.model_id = str(model)
        self.revision = revision
        self.orders = max(1, int(orders))
        self.calibrate = _as_bool(calibrate, default=True)
        self.batch_size = max(1, int(batch_size))

        env_max_len = (os.environ.get("HERB_MAX_SEQ_LEN") or "").strip()
        self.max_seq_len = (
            int(max_seq_len)
            if max_seq_len is not None and str(max_seq_len).strip() != ""
            else (int(env_max_len) if env_max_len else DEFAULT_MAX_SEQ_LEN)
        )
        self.on_overflow = "error"

        if _model_instance is not None:
            self.device = device or "cpu"
            self.dtype = str(dtype)
            self.model = _model_instance
            self.processor = _processor
            if self.processor is None:
                self.processor = resolve_eg2_processor(self.model_id, processor_path=processor_path)
        else:
            model_dir = Path(self.model_id).expanduser()
            if not model_dir.is_dir():
                from huggingface_hub import snapshot_download

                offline = _as_bool(os.environ.get("HF_HUB_OFFLINE"), default=False)
                dl_kwargs: dict[str, Any] = {"local_files_only": offline}
                if revision:
                    dl_kwargs["revision"] = str(revision)
                model_dir = Path(snapshot_download(self.model_id, **dl_kwargs))

            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.dtype = str(dtype)
            torch_dtype = getattr(torch, self.dtype) if isinstance(self.dtype, str) else self.dtype
            fallback_proc = resolve_eg2_processor_source(str(model_dir), processor_path=processor_path)
            loaded_model, loaded_proc = load_eg2_checkpoint(
                model_dir,
                fallback_backbone_path=fallback_proc,
                dtype=torch_dtype,
                device=torch.device(self.device),
            )
            self.model = loaded_model
            self.model.eval()
            if _processor is not None:
                self.processor = _processor
            elif (processor_path or os.environ.get("HERB_EG2_PROCESSOR_PATH") or "").strip():
                self.processor = resolve_eg2_processor(
                    str(model_dir),
                    processor_path=processor_path,
                    backbone_model_id=getattr(getattr(self.model, "config", None), "backbone_name_or_path", None),
                )
            else:
                self.processor = loaded_proc

        cfg = getattr(self.model, "config", None)
        self.provenance = {
            "kind": "in_process_eg2",
            "repo": self.model_id,
            "revision": self.revision,
            "device": self.device,
            "dtype": self.dtype,
            "max_seq_len": self.max_seq_len,
            "on_overflow": self.on_overflow,
            "orders": self.orders,
            "calibrate": self.calibrate,
            "cal_a": list(getattr(cfg, "cal_a", (0.0, 0.0, 0.0))) if cfg is not None else [0.0, 0.0, 0.0],
            "cal_b": list(getattr(cfg, "cal_b", (0.0, 0.0, 0.0))) if cfg is not None else [0.0, 0.0, 0.0],
            **{
                k: list(getattr(cfg, k))
                for k in ("vision_cal_a", "vision_cal_b", "audio_cal_a", "audio_cal_b", "omni_cal_a", "omni_cal_b")
                if cfg is not None and getattr(cfg, k, None) is not None
            },
            "spark_triton_guard": self.spark_triton_guard,
        }

    def _run_chunk(self, chunk: Sequence[Mapping[str, Any]], *, allow_split_on_oom: bool = True) -> list[dict[str, float]]:
        dev = torch.device(self.device)
        use_bf16_amp = dev.type == "cuda" and self.dtype in ("bfloat16", "bf16")
        cfg = getattr(self.model, "config", None)

        try:
            # Strictly pass max_seq_len=None & max_state_chars=0 so state is NEVER truncated.
            batch = prepare_eg2_decision_batch(
                self.processor,
                chunk,
                max_state_chars=0,
                max_seq_len=None,
            )
        except ValueError as exc:
            if _is_capacity_overflow(exc):
                raise Unsupported(str(exc)) from exc
            raise

        seq_len = int(batch["model_inputs"]["input_ids"].shape[1])
        if seq_len > self.max_seq_len:
            raise Unsupported(
                f"Input ({seq_len} tokens) exceeds max_seq_len={self.max_seq_len} (on_overflow='error')."
            )

        # Prevent massive OOMs on multi-question long-context rows (e.g., 31 ToolRet questions * ~10k tokens).
        if dev.type == "cuda":
            total_mem = int(torch.cuda.get_device_properties(dev).total_memory)
            token_budget = 49152 if total_mem >= 64 * (1024 ** 3) else 24576
        else:
            token_budget = 65536
        if len(chunk) > 1 and (len(chunk) * seq_len) > token_budget:
            del batch
            sub_bs = max(1, min(len(chunk) // 2, token_budget // max(seq_len, 1)))
            out_probs: list[dict[str, float]] = []
            for s in range(0, len(chunk), sub_bs):
                out_probs.extend(self._run_chunk(chunk[s : s + sub_bs], allow_split_on_oom=allow_split_on_oom))
            return out_probs

        dev_in = None
        try:
            dev_in = move_model_inputs(batch["model_inputs"], dev)
            amp_ctx = (
                torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
                if use_bf16_amp
                else nullcontext()
            )
            with amp_ctx:
                out = self.model(
                    mode="decisions",
                    model_inputs=dev_in,
                    question_spans=batch["question_spans"],
                    option_spans=batch["option_spans"],
                    q_types=batch["q_types"].to(device=dev),
                )
            logits = out["logits"].detach().float().cpu()
            opt_mask = out["opt_mask"].detach().cpu()
            del out, dev_in
        except torch.OutOfMemoryError:
            del batch, dev_in
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            if allow_split_on_oom and len(chunk) > 1:
                mid = max(1, len(chunk) // 2)
                return self._run_chunk(chunk[:mid], allow_split_on_oom=True) + self._run_chunk(
                    chunk[mid:], allow_split_on_oom=True
                )
            raise

        if self.calibrate and cfg is not None:
            logits = apply_eg2_modality_type_calibrator(
                logits,
                batch["q_types"],
                opt_mask,
                cfg,
                [infer_eg2_item_modality(it) for it in chunk],
            )
        chunk_probs: list[dict[str, float]] = []
        for bi, keys in enumerate(batch["opt_keys"]):
            k = len(keys)
            valid_logits = logits[bi, :k].masked_fill(~opt_mask[bi, :k], -1e4)
            probs = torch.softmax(valid_logits, dim=-1).tolist()
            chunk_probs.append({str(key): float(p) for key, p in zip(keys, probs)})
        return chunk_probs

    def _run_items(self, items: Sequence[Mapping[str, Any]]) -> list[dict[str, float]]:
        if not items:
            return []
        self.model.eval()
        all_probs: list[dict[str, float]] = []
        with torch.inference_mode():
            for start in range(0, len(items), self.batch_size):
                chunk = items[start : start + self.batch_size]
                all_probs.extend(self._run_chunk(chunk, allow_split_on_oom=True))
        return all_probs

    def _prepare_row_items(
        self,
        state: Any,
        questions: Mapping[str, Mapping[str, Any]],
        *,
        base_idx: int = 0,
    ) -> tuple[list[dict[str, Any]], list[tuple[str, str, list[str] | None, list[int]]]]:
        qids = list(questions.keys())
        flat_items: list[dict[str, Any]] = []
        meta_per_q: list[tuple[str, str, list[str] | None, list[int]]] = []

        for qid in qids:
            payload, score_remap = format_systemone_question(questions[qid])
            kind = str(payload["type"]).lower()
            instr = payload.get("instructions", "")
            if isinstance(instr, (Mapping, list, tuple)):
                q_text = json.dumps(instr, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            else:
                q_text = instr if isinstance(instr, str) else str(instr)

            if kind == "noul":
                crit = payload.get("criteria")
                if isinstance(crit, Mapping) and len(crit) >= 2:
                    opts_dict = {str(k): str(v or "") for k, v in crit.items()}
                else:
                    opts_dict = {"false": "No / False", "true": "Yes / True"}
                run_indices = [base_idx + len(flat_items)]
                flat_items.append(
                    {
                        "state": state,
                        "question": q_text,
                        "options": opts_dict,
                        "kind": "noul",
                        "preserve_option_order": False,
                    }
                )
            elif kind == "score":
                levels = list(payload["criteria"])
                opts_dict = {str(i): str(v if v is not None else i) for i, v in enumerate(levels)}
                run_indices = [base_idx + len(flat_items)]
                flat_items.append(
                    {
                        "state": state,
                        "question": q_text,
                        "options": opts_dict,
                        "kind": "score",
                        "preserve_option_order": True,
                    }
                )
            elif kind == "choice":
                crit = {str(k): str(v if v is not None else k) for k, v in payload["criteria"].items()}
                perms = _build_choice_permutations(crit, self.orders, seed_key=str(qid))
                run_indices = []
                for perm_opts, preserve_order in perms:
                    run_indices.append(base_idx + len(flat_items))
                    flat_items.append(
                        {
                            "state": state,
                            "question": q_text,
                            "options": perm_opts,
                            "kind": "choice",
                            "preserve_option_order": preserve_order,
                        }
                    )
            else:
                raise Unsupported(f"Unsupported question kind for HerbEG2Engine: {kind!r}")

            meta_per_q.append((str(qid), kind, score_remap, run_indices))
        return flat_items, meta_per_q

    def _assemble_row_response(
        self,
        meta_per_q: Sequence[tuple[str, str, list[str] | None, list[int]]],
        raw_prob_runs: Sequence[dict[str, float]],
    ) -> dict[str, Any]:
        answers: dict[str, Any] = {}
        for qid, kind, score_remap, run_indices in meta_per_q:
            if kind == "noul":
                p_true, p_false = _resolve_noul_probabilities(raw_prob_runs[run_indices[0]])
                ans: dict[str, Any] = {
                    "type": "noul",
                    "value": bool(p_true >= p_false),
                    "noul": float(p_true),
                    "probabilities": {"true": float(p_true), "false": float(p_false)},
                }
            elif kind == "score":
                prob_map = raw_prob_runs[run_indices[0]]
                keys = list(prob_map.keys())
                best_key = max(keys, key=lambda k: prob_map[k])
                try:
                    expected = sum(float(k) * float(prob_map[k]) for k in keys)
                except ValueError:
                    expected = sum(float(i) * float(prob_map[k]) for i, k in enumerate(keys))
                ans = _remap_answer(
                    {
                        "type": "score",
                        "score": best_key,
                        "expected": float(expected),
                        "probabilities": prob_map,
                    },
                    score_remap,
                )
                if score_remap is not None and best_key.isdigit() and int(best_key) < len(score_remap):
                    ans["score"] = score_remap[int(best_key)]
            else:
                base_keys = sorted(raw_prob_runs[run_indices[0]].keys(), key=str)
                if len(run_indices) == 1:
                    final_probs = {k: float(raw_prob_runs[run_indices[0]][k]) for k in base_keys}
                else:
                    avg = {
                        k: sum(float(raw_prob_runs[ri][k]) for ri in run_indices) / float(len(run_indices))
                        for k in base_keys
                    }
                    tot = sum(avg.values())
                    final_probs = (
                        {k: v / tot for k, v in avg.items()}
                        if tot > 0.0
                        else {k: float(raw_prob_runs[run_indices[0]][k]) for k in base_keys}
                    )
                ans = {
                    "type": "choice",
                    "choice": max(final_probs, key=lambda k: final_probs[k]),
                    "probabilities": final_probs,
                }
            answers[qid] = ans
        return {"model": self.model_id, "answers": answers}

    def evaluate_many(
        self,
        rows: Sequence[tuple[Any, Mapping[str, Mapping[str, Any]]]],
    ) -> list[tuple[dict[str, Any] | None, str | None]]:
        """Length-sorted cross-row batch evaluation with strict per-row `Unsupported` isolation."""
        if not rows:
            return []

        all_items: list[dict[str, Any]] = []
        item_row_idx: list[int] = []
        item_lengths: list[int] = []
        row_metas: dict[int, list[tuple[str, str, list[str] | None, list[int]]]] = {}
        row_errors: dict[int, str] = {}

        for row_idx, (state, questions) in enumerate(rows):
            state_len = len(state) if isinstance(state, str) else len(json.dumps(state, ensure_ascii=False))
            try:
                r_items, r_meta = self._prepare_row_items(state, questions, base_idx=len(all_items))
            except Unsupported as exc:
                row_errors[row_idx] = str(exc)
                continue
            row_metas[row_idx] = r_meta
            for it in r_items:
                opt_len = sum(len(str(v)) for v in it["options"].values())
                all_items.append(it)
                item_row_idx.append(row_idx)
                item_lengths.append(state_len + len(str(it["question"])) + opt_len)

        raw_probs: list[dict[str, float] | None] = [None] * len(all_items)
        if all_items:
            sorted_indices = sorted(range(len(all_items)), key=lambda idx: item_lengths[idx])
            self.model.eval()
            with torch.inference_mode():
                for start in range(0, len(sorted_indices), self.batch_size):
                    grp_idx = sorted_indices[start : start + self.batch_size]
                    grp_items = [all_items[i] for i in grp_idx]
                    try:
                        grp_out = self._run_chunk(grp_items, allow_split_on_oom=True)
                        for orig_i, pmap in zip(grp_idx, grp_out):
                            raw_probs[orig_i] = pmap
                    except Unsupported:
                        # Isolate exact overflowing item(s) without failing sibling rows in the batch.
                        for orig_i, single_it in zip(grp_idx, grp_items):
                            r_idx = item_row_idx[orig_i]
                            if r_idx in row_errors:
                                continue
                            try:
                                raw_probs[orig_i] = self._run_chunk([single_it], allow_split_on_oom=True)[0]
                            except Unsupported as single_exc:
                                row_errors[r_idx] = str(single_exc)

        safe_probs = [p if p is not None else {} for p in raw_probs]
        results: list[tuple[dict[str, Any] | None, str | None]] = []
        for row_idx in range(len(rows)):
            if row_idx in row_errors:
                results.append((None, row_errors[row_idx]))
                continue
            r_meta = row_metas[row_idx]
            missing_p = any(raw_probs[ri] is None for _, _, _, ris in r_meta for ri in ris)
            if missing_p:
                results.append((None, row_errors.get(row_idx, "unsupported")))
                continue
            results.append((self._assemble_row_response(r_meta, safe_probs), None))
        return results

    def __call__(self, state: Any, questions: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, Any], None]:
        flat_items, meta_per_q = self._prepare_row_items(state, questions, base_idx=0)
        raw_prob_runs = self._run_items(flat_items)
        return self._assemble_row_response(meta_per_q, raw_prob_runs), None


__all__ = [
    "HerbEG2Engine",
    "Unsupported",
    "resolve_eg2_processor",
]
