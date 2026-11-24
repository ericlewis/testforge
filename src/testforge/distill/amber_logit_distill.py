"""Zero-training Amber divergence audit & offline pre-softmax logit caching for 3-way NLI."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from testforge.calibration.metrics import confusion_matrix_np, evaluate_predictions
from testforge.core.types import TYPE_CHOICE, apply_wclip_np, kl_divergence, softmax_np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

NLI_LABELS: tuple[str, str, str] = ("entailed", "contradicted", "not_mentioned")
STATE_TAIL_FRAC = 0.25
BANDED_LONG_THRESHOLD = 2048
BANDED_BLOCK_SIZE = 1024

DEFAULT_AMBER_DIR = "data_packs/cache/amber-150m"
DEFAULT_TERN_NLI_TRAIN_DIR = "/Users/ericlewis/Developer/Tern/experiments/three_way_nli_training_20261120"
DEFAULT_TERN_NLI_DIAG_DIR = "/Users/ericlewis/Developer/Tern/experiments/three_way_nli_diagnostic_20261120"
DEFAULT_CALIBRATED_TEMPS: dict[str, float] = {
    "decisions": 0.4475650584435846,
    "jev": 1.0,
    "pplx": 0.5442114564326411,
}


def render_amber_state(state: Any) -> str:
    """Matches `amber_uni_core.render_state`: dicts become `key: value` lines."""
    if state is None or state in ("", {}, []):
        return ""
    if isinstance(state, str):
        return state
    if isinstance(state, dict):
        return "\n".join(
            f"{k}: {v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}"
            for k, v in state.items()
        )
    return json.dumps(state, ensure_ascii=False)


def fit_lengths(lengths: Sequence[int], budget: int) -> list[int]:
    """Largest common cap c with sum(min(n, c)) <= budget; returns each piece's kept length."""
    lens = [int(x) for x in lengths]
    if sum(lens) <= budget:
        return lens
    lo, hi = 0, max(lens, default=0)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(min(n, mid) for n in lens) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return [min(n, lo) for n in lens]


def clip_ids(ids: Sequence[int], n: int, tail: float = 0.0) -> list[int]:
    """Clips token id sequence to length n, preserving tail fraction when tail > 0."""
    id_list = list(ids)
    if len(id_list) <= n:
        return id_list
    if n <= 0:
        return []
    t = int(n * tail)
    return id_list[: n - t] + (id_list[len(id_list) - t :] if t else [])


def option_orders(n: int, k: int) -> list[list[int]]:
    """First k distinct of: as-given, reversed, rotated-by-half, rotated-and-reversed."""
    given = list(range(n))
    rotated = given[n // 2 :] + given[: n // 2]
    out: list[list[int]] = []
    for perm in (given, given[::-1], rotated, rotated[::-1])[: max(1, int(k))]:
        if perm not in out:
            out.append(perm)
    return out


def center_logits_np(logits: Sequence[float]) -> np.ndarray:
    """Zero-mean center logits per question so cross-order averaging preserves log-odds differences."""
    arr = np.asarray(logits, dtype=np.float64)
    return arr - float(np.mean(arr))


@dataclass(frozen=True)
class AmberSpecialTokens:
    cls: int
    sep: int
    mask: int
    pad: int

    @classmethod
    def of(cls, tok: Any) -> "AmberSpecialTokens":
        return cls(
            cls=int(tok.cls_token_id),
            sep=int(tok.sep_token_id),
            mask=int(tok.mask_token_id),
            pad=int(tok.pad_token_id),
        )


@dataclass
class AmberSeq:
    ids: list[int]
    markers: list[int]
    spans: list[tuple[int, int]]


def assemble_uni_seq(
    q_ids: Sequence[int],
    opt_ids: Sequence[Sequence[int]],
    s_ids: Sequence[int],
    sp: AmberSpecialTokens,
    max_len: int,
) -> AmberSeq:
    """Assembles Amber `uni` sequence `[CLS] instructions [SEP] state [SEP] [MASK] o1 ... [MASK] oK [SEP]`."""
    budget = max(0, int(max_len) - 4 - len(opt_ids))
    keep = fit_lengths([len(q_ids), len(s_ids), *(len(o) for o in opt_ids)], budget)
    ids: list[int] = [
        sp.cls,
        *clip_ids(q_ids, keep[0]),
        sp.sep,
        *clip_ids(s_ids, keep[1], STATE_TAIL_FRAC),
        sp.sep,
    ]
    markers: list[int] = []
    spans: list[tuple[int, int]] = []
    for o, n in zip(opt_ids, keep[2:]):
        markers.append(len(ids))
        ids.append(sp.mask)
        start = len(ids)
        ids.extend(clip_ids(o, n))
        spans.append((start, len(ids)))
    ids.append(sp.sep)
    return AmberSeq(ids=ids, markers=markers, spans=spans)


if _HAS_TORCH:

    @dataclass
    class AmberBatch:
        input_ids: torch.Tensor
        attention_mask: torch.Tensor
        seq: torch.Tensor
        marker: torch.Tensor
        start: torch.Tensor
        end: torch.Tensor
        question: torch.Tensor
        slot: torch.Tensor
        n_questions: int
        max_options: int

        def to(self, device: torch.device) -> "AmberBatch":
            moved = {
                k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                for k, v in self.__dict__.items()
            }
            return AmberBatch(**moved)

    def collate_amber_seqs(
        seqs: Sequence[AmberSeq],
        owners: Sequence[tuple[int, Sequence[int]]],
        pad_id: int,
    ) -> AmberBatch:
        """Collates AmberSeq records into a padded AmberBatch."""
        length = max(len(s.ids) for s in seqs)
        ids = torch.full((len(seqs), length), pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), length), dtype=torch.long)
        seq_idx: list[int] = []
        marker_idx: list[int] = []
        starts: list[int] = []
        ends: list[int] = []
        questions: list[int] = []
        slots: list[int] = []
        for i, (s, (qi, slot_order)) in enumerate(zip(seqs, owners)):
            ids[i, : len(s.ids)] = torch.tensor(s.ids, dtype=torch.long)
            mask[i, : len(s.ids)] = 1
            for m, (a, b), k in zip(s.markers, s.spans, slot_order):
                seq_idx.append(i)
                marker_idx.append(m)
                starts.append(a)
                ends.append(b)
                questions.append(qi)
                slots.append(int(k))
        return AmberBatch(
            input_ids=ids,
            attention_mask=mask,
            seq=torch.tensor(seq_idx, dtype=torch.long),
            marker=torch.tensor(marker_idx, dtype=torch.long),
            start=torch.tensor(starts, dtype=torch.long),
            end=torch.tensor(ends, dtype=torch.long),
            question=torch.tensor(questions, dtype=torch.long),
            slot=torch.tensor(slots, dtype=torch.long),
            n_questions=max(questions) + 1,
            max_options=max(slots) + 1,
        )

    class _BandMask:
        """Sliding-window attention marker for long unpadded ModernBERT passes."""

        def __init__(self, window: int) -> None:
            self.window = int(window)

    def _amber_banded_attention(
        module: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Any,
        scaling: float | None = None,
        dropout: float = 0.0,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None]:
        if not isinstance(attention_mask, _BandMask):
            out = F.scaled_dot_product_attention(query, key, value, scale=scaling)
        else:
            w, n = attention_mask.window, query.shape[2]
            pos = torch.arange(n, device=query.device)
            out = torch.empty_like(query)
            for s in range(0, n, BANDED_BLOCK_SIZE):
                e = min(n, s + BANDED_BLOCK_SIZE)
                a, b = max(0, s - w), min(n, e + w)
                near = (pos[s:e, None] - pos[None, a:b]).abs() <= w
                out[:, :, s:e] = F.scaled_dot_product_attention(
                    query[:, :, s:e], key[:, :, a:b], value[:, :, a:b], attn_mask=near, scale=scaling
                )
        return out.transpose(1, 2).contiguous(), None

    def _ensure_banded_registered() -> None:
        from transformers import AttentionInterface

        if "amber_banded" not in AttentionInterface._global_mapping:
            AttentionInterface.register("amber_banded", _amber_banded_attention)

    class AmberUniModel(nn.Module):
        """Exact `amber_uni_core.UniModel` wrapper returning raw pre-softmax FP32 option logits."""

        def __init__(
            self,
            encoder: nn.Module,
            hidden: int,
            width: int | None = None,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.encoder = encoder
            w = width or hidden
            self.head = nn.Sequential(
                nn.Linear(3 * hidden, w),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(w, 1),
            )

        def logits(self, b: AmberBatch, masks: dict[str, Any] | None = None) -> torch.Tensor:
            h = self.encoder(input_ids=b.input_ids, attention_mask=b.attention_mask if masks is None else masks)
            hs = h.last_hidden_state
            cs = F.pad(hs.float().cumsum(1), (0, 0, 1, 0))
            mean = (cs[b.seq, b.end] - cs[b.seq, b.start]) / (b.end - b.start).clamp(min=1).unsqueeze(-1).float()
            feats = torch.cat([hs[b.seq, b.marker].float(), mean, hs[b.seq, 0].float()], dim=-1)
            score = self.head(feats.to(self.head[0].weight.dtype)).squeeze(-1).float()
            out = torch.full((b.n_questions, b.max_options), float("-inf"), device=score.device)
            out[b.question, b.slot] = score
            return out

    class AmberBatchLogitScorer:
        """Length-sorted batched offline pre-softmax logit scorer for Amber `uni` checkpoints."""

        def __init__(
            self,
            model: AmberUniModel,
            tokenizer: Any,
            *,
            device: torch.device,
            dtype: torch.dtype,
            max_len: int = 4096,
            orders: int = 2,
            token_budget: int = 16384,
        ) -> None:
            self.model = model
            self.tok = tokenizer
            self.sp = AmberSpecialTokens.of(tokenizer)
            self.device = device
            self.dtype = dtype
            self.max_len = int(max_len)
            self.orders = int(orders)
            if self.orders not in (1, 2, 3, 4):
                raise ValueError(f"orders must be 1..4, got {self.orders}")
            self.token_budget = int(token_budget)
            enc_cfg = self.model.encoder.config
            self.attn = getattr(enc_cfg, "_attn_implementation", "sdpa")
            self.banded = getattr(enc_cfg, "model_type", "") == "modernbert" and self.attn == "sdpa"
            if self.banded:
                _ensure_banded_registered()

        @classmethod
        def from_dir(
            cls,
            model_dir: str | Path = DEFAULT_AMBER_DIR,
            *,
            device: str = "auto",
            dtype: str = "auto",
            max_len: int = 4096,
            orders: int | None = None,
            token_budget: int | None = None,
        ) -> "AmberBatchLogitScorer":
            from safetensors.torch import load_file
            from transformers import AutoConfig, AutoModel, AutoTokenizer

            d = Path(model_dir)
            uni_cfg = json.loads((d / "uni_config.json").read_text(encoding="utf-8"))
            if device == "auto":
                if torch.cuda.is_available():
                    dev = torch.device("cuda")
                elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                    dev = torch.device("mps")
                else:
                    dev = torch.device("cpu")
            else:
                dev = torch.device(device)

            if dtype == "auto":
                dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
            else:
                dt = {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]

            enc_cfg = AutoConfig.from_pretrained(d / "encoder", local_files_only=True)
            attn_impl = "sdpa" if getattr(AutoModel._model_mapping.get(type(enc_cfg), None), "_supports_sdpa", False) else "eager"
            encoder = AutoModel.from_config(enc_cfg, attn_implementation=attn_impl)
            model = AmberUniModel(encoder, int(uni_cfg["hidden"]), int(uni_cfg["width"]), float(uni_cfg["dropout"]))
            model.load_state_dict(load_file(str(d / "model.safetensors")), strict=True)
            model.to(dev, dt).eval()
            tok = AutoTokenizer.from_pretrained(d / "encoder", local_files_only=True)

            resolved_orders = int(orders if orders is not None else uni_cfg.get("orders", 2))
            resolved_budget = int(token_budget) if token_budget is not None else (65536 if dev.type == "cuda" else 16384)
            return cls(
                model=model,
                tokenizer=tok,
                device=dev,
                dtype=dt,
                max_len=max_len,
                orders=resolved_orders,
                token_budget=resolved_budget,
            )

        def _tokenize_texts(self, texts: list[str]) -> list[list[int]]:
            return self.tok(texts, add_special_tokens=False)["input_ids"] if texts else []

        @torch.no_grad()
        def score_cases(self, cases: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
            """Scores all cases in one length-sorted batched pass, returning centered raw logits & probs."""
            if not cases:
                return []

            # Deduplicate identical instructions/state tokenizations across cases & triplets
            state_strs = [render_amber_state(c["state"]) for c in cases]
            instr_strs = [str(c["instructions"]) for c in cases]
            uniq_states = list(dict.fromkeys(state_strs))
            uniq_instrs = list(dict.fromkeys(instr_strs))
            state_tok_map = dict(zip(uniq_states, self._tokenize_texts(uniq_states)))
            instr_tok_map = dict(zip(uniq_instrs, self._tokenize_texts(uniq_instrs)))

            all_opt_strs = [str(t) for c in cases for t in c["option_texts"]]
            uniq_opts = list(dict.fromkeys(all_opt_strs))
            opt_tok_map = dict(zip(uniq_opts, self._tokenize_texts(uniq_opts)))

            items: list[tuple[int, list[int], AmberSeq]] = []
            case_meta: list[tuple[str, list[str], int]] = []
            for ci, c in enumerate(cases):
                keys = [str(k) for k in c["option_keys"]]
                s_ids = state_tok_map[render_amber_state(c["state"])]
                q_ids = instr_tok_map[str(c["instructions"])]
                o_ids = [opt_tok_map[str(t)] for t in c["option_texts"]]
                perms = option_orders(len(keys), self.orders)
                seq_len0 = 0
                for p_idx, perm in enumerate(perms):
                    seq = assemble_uni_seq(q_ids, [o_ids[j] for j in perm], s_ids, self.sp, self.max_len)
                    if p_idx == 0:
                        seq_len0 = len(seq.ids)
                    items.append((ci, perm, seq))
                case_meta.append((str(c["id"]), keys, seq_len0))

            # Global sort across all N * orders sequences removes padding bubble
            sorted_idx = sorted(range(len(items)), key=lambda i: len(items[i][2].ids))
            raw_logits_per_item: dict[int, list[float]] = {}

            def _run_group(grp: list[int]) -> None:
                seqs = [items[i][2] for i in grp]
                owners = [(qi, list(range(len(items[i][2].markers)))) for qi, i in enumerate(grp)]
                batch = collate_amber_seqs(seqs, owners, self.sp.pad).to(self.device)
                if self.banded and batch.input_ids.shape[1] > BANDED_LONG_THRESHOLD:
                    cfg = self.model.encoder.config
                    cfg._attn_implementation = "amber_banded"
                    try:
                        logits_t = self.model.logits(
                            batch, {"full_attention": None, "sliding_attention": _BandMask(cfg.sliding_window)}
                        )
                    finally:
                        cfg._attn_implementation = self.attn
                else:
                    logits_t = self.model.logits(batch)
                logits_np = logits_t.detach().cpu().float().numpy()
                for qi, item_i in enumerate(grp):
                    perm = items[item_i][1]
                    vec = logits_np[qi, : len(perm)].tolist()
                    canon = [0.0] * len(perm)
                    for pos_in_seq, canon_slot in enumerate(perm):
                        canon[canon_slot] = float(vec[pos_in_seq])
                    raw_logits_per_item[item_i] = canon

            group: list[int] = []
            max_len_in_group = 0
            for idx in sorted_idx:
                L = len(items[idx][2].ids)
                if group and ((self.banded and L > BANDED_LONG_THRESHOLD) or (len(group) + 1) * max(max_len_in_group, L) > self.token_budget):
                    _run_group(group)
                    group = []
                    max_len_in_group = 0
                group.append(idx)
                max_len_in_group = max(max_len_in_group, L)
            if group:
                _run_group(group)

            by_case: list[list[list[float]]] = [[] for _ in cases]
            for item_i, (ci, _, _) in enumerate(items):
                by_case[ci].append(raw_logits_per_item[item_i])

            out: list[dict[str, Any]] = []
            for ci, (cid, keys, tok_len) in enumerate(case_meta):
                order_vecs = by_case[ci]
                centered = np.stack([center_logits_np(v) for v in order_vecs], axis=0)
                logits_mean = centered.mean(axis=0)
                order_probs = np.mean([softmax_np(np.asarray(v, dtype=np.float64)) for v in order_vecs], axis=0)
                probs_from_mean = softmax_np(logits_mean)
                diff = float(np.max(np.abs(centered[0] - centered[1]))) if len(order_vecs) >= 2 else 0.0
                out.append(
                    {
                        "id": cid,
                        "option_keys": keys,
                        "logits_by_order": [[round(float(x), 7) for x in v] for v in order_vecs],
                        "logits_mean": [round(float(x), 7) for x in logits_mean.tolist()],
                        "probs_order_avg": [round(float(x), 8) for x in order_probs.tolist()],
                        "probs_from_mean_logits": [round(float(x), 8) for x in probs_from_mean.tolist()],
                        "order_max_abs_diff": round(diff, 7),
                        "token_len": int(tok_len),
                    }
                )
            return out


def _probs_metrics_with_confusion(
    probs_list: Sequence[Sequence[float]],
    gold_indices: Sequence[int],
    labels: Sequence[str] = NLI_LABELS,
) -> dict[str, Any]:
    k = len(labels)
    one_hots = [[1.0 if j == g else 0.0 for j in range(k)] for g in gold_indices]
    base = evaluate_predictions(probs_list, one_hots, [TYPE_CHOICE] * len(gold_indices))
    preds = [int(np.argmax(p)) for p in probs_list]
    cm = confusion_matrix_np(gold_indices, preds, k)
    cm_dict = {
        labels[gi]: {labels[pi]: int(cm[gi, pi]) for pi in range(k)}
        for gi in range(k)
    }
    per_class: dict[str, dict[str, float]] = {}
    for idx, lbl in enumerate(labels):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "support": int(cm[idx, :].sum()),
            "correct": tp,
            "precision": round(prec, 5),
            "recall": round(rec, 5),
            "f1": round(f1, 5),
        }
    out: dict[str, Any] = {
        "n_rows": int(len(gold_indices)),
        "accuracy": round(float(base["accuracy"]), 5),
        "soft_nll": round(float(base["soft_nll"]), 5),
        "brier": round(float(base["brier"]), 5),
        "debiased_ece": round(float(base["debiased_ece"]), 5),
        "macro_f1": round(sum(v["f1"] for v in per_class.values()) / k, 5),
        "per_class": per_class,
        "confusion": cm_dict,
    }
    if "contradicted" in labels and "not_mentioned" in labels:
        ci = labels.index("contradicted")
        ni = labels.index("not_mentioned")
        c_sup = max(1, int(cm[ci, :].sum()))
        n_sup = max(1, int(cm[ni, :].sum()))
        out["contradicted_to_not_mentioned"] = {
            "count": int(cm[ci, ni]),
            "rate": round(float(cm[ci, ni]) / c_sup, 5),
        }
        out["not_mentioned_to_contradicted"] = {
            "count": int(cm[ni, ci]),
            "rate": round(float(cm[ni, ci]) / n_sup, 5),
        }
    return out


def _triplet_diagnostics(
    meta_rows: Sequence[Mapping[str, Any]],
    logits_or_logp_by_model: Mapping[str, np.ndarray],
    probs_by_model: Mapping[str, np.ndarray],
    labels: Sequence[str] = NLI_LABELS,
) -> dict[str, Any]:
    e_i, c_i, n_i = labels.index("entailed"), labels.index("contradicted"), labels.index("not_mentioned")
    by_triplet: dict[str, dict[str, int]] = {}
    for idx, row in enumerate(meta_rows):
        tid = str(row.get("triplet_id") or "")
        gold = str(row["gold"])
        if tid and gold in labels:
            by_triplet.setdefault(tid, {})[gold] = idx

    complete = [d for d in by_triplet.values() if "entailed" in d and "contradicted" in d and "not_mentioned" in d]
    result: dict[str, Any] = {"complete_triplets": len(complete)}
    if not complete:
        return result

    for mname, probs in probs_by_model.items():
        preds = np.argmax(probs, axis=-1)
        logits = logits_or_logp_by_model[mname]
        all3 = 0
        both_cn = 0
        deltas: list[float] = []
        for t in complete:
            ie, ic, inm = t["entailed"], t["contradicted"], t["not_mentioned"]
            ok_e = int(preds[ie]) == e_i
            ok_c = int(preds[ic]) == c_i
            ok_nm = int(preds[inm]) == n_i
            if ok_c and ok_nm:
                both_cn += 1
                if ok_e:
                    all3 += 1
            d_c = float(logits[ic, c_i] - logits[ic, n_i])
            d_nm = float(logits[inm, c_i] - logits[inm, n_i])
            deltas.append(d_c - d_nm)
        arr = np.asarray(deltas, dtype=np.float64)
        result[mname] = {
            "all_three_correct": all3,
            "all_three_correct_frac": round(all3 / len(complete), 5),
            "both_c_and_nm_correct": both_cn,
            "both_c_and_nm_correct_frac": round(both_cn / len(complete), 5),
            "delta_c_vs_nm_margin": {
                "mean": round(float(arr.mean()), 5),
                "median": round(float(np.median(arr)), 5),
                "p10": round(float(np.percentile(arr, 10)), 5),
                "frac_positive": round(float(np.mean(arr > 0.0)), 5),
            },
        }
    return result


def compute_teacher_divergence_audit(
    meta_rows: Sequence[Mapping[str, Any]],
    amber_records: Sequence[Mapping[str, Any]],
    three_teacher_probs: Sequence[Sequence[float]],
    *,
    provider_probs: Mapping[str, Sequence[Sequence[float]]] | None = None,
    labels: Sequence[str] = NLI_LABELS,
) -> dict[str, Any]:
    """Computes zero-training divergence, confusion, triplet margin, T-sweep, and W-Clip audit."""
    n = len(meta_rows)
    if not (len(amber_records) == n and len(three_teacher_probs) == n):
        raise ValueError("meta_rows, amber_records, and three_teacher_probs must align 1:1")
    gold_indices = [labels.index(str(r["gold"])) for r in meta_rows]

    amber_probs = np.asarray([r["probs_order_avg"] for r in amber_records], dtype=np.float64)
    amber_logits = np.asarray([r["logits_mean"] for r in amber_records], dtype=np.float64)
    p3 = np.asarray(three_teacher_probs, dtype=np.float64)
    p3 = p3 / np.maximum(p3.sum(axis=-1, keepdims=True), 1e-12)
    log_p3 = np.log(np.clip(p3, 1e-6, 1.0))

    overall: dict[str, Any] = {
        "amber_probs_order_avg": _probs_metrics_with_confusion(amber_probs.tolist(), gold_indices, labels),
        "amber_from_mean_logits": _probs_metrics_with_confusion(
            [r["probs_from_mean_logits"] for r in amber_records], gold_indices, labels
        ),
        "three_teacher": _probs_metrics_with_confusion(p3.tolist(), gold_indices, labels),
    }
    if provider_probs:
        for pname, pvals in provider_probs.items():
            overall[pname] = _probs_metrics_with_confusion(list(pvals), gold_indices, labels)

    triplets = _triplet_diagnostics(
        meta_rows,
        logits_or_logp_by_model={"amber": amber_logits, "three_teacher": log_p3},
        probs_by_model={"amber": amber_probs, "three_teacher": p3},
        labels=labels,
    )

    # Divergence Amber vs 3-teacher
    pred_a = np.argmax(amber_probs, axis=-1)
    pred_3 = np.argmax(p3, axis=-1)
    kl_a_3: list[float] = []
    kl_3_a: list[float] = []
    jsds: list[float] = []
    both_ok = a_only = t3_only = both_bad = 0
    by_author: dict[str, dict[str, int]] = {}
    by_gold: dict[str, dict[str, int]] = {}
    by_mech: dict[str, dict[str, int]] = {}

    for i, row in enumerate(meta_rows):
        pa = amber_probs[i].tolist()
        pt = p3[i].tolist()
        kl_a_3.append(kl_divergence(pa, pt, eps=1e-7))
        kl_3_a.append(kl_divergence(pt, pa, eps=1e-7))
        mid = [0.5 * (x + y) for x, y in zip(pa, pt)]
        jsds.append(0.5 * kl_divergence(pa, mid, eps=1e-7) + 0.5 * kl_divergence(pt, mid, eps=1e-7))

        g = gold_indices[i]
        ok_a = int(pred_a[i]) == g
        ok_3 = int(pred_3[i]) == g
        disagree = int(pred_a[i]) != int(pred_3[i])
        if ok_a and ok_3:
            both_ok += 1
        elif ok_a and not ok_3:
            a_only += 1
        elif not ok_a and ok_3:
            t3_only += 1
        else:
            both_bad += 1

        for key, bucket in (
            (str(row.get("author") or row.get("source") or "unknown"), by_author),
            (labels[g], by_gold),
            (str(row.get("mechanism") or "none"), by_mech),
        ):
            rec = bucket.setdefault(key, {"n": 0, "argmax_disagree": 0, "amber_only_ok": 0, "t3_only_ok": 0})
            rec["n"] += 1
            rec["argmax_disagree"] += int(disagree)
            rec["amber_only_ok"] += int(ok_a and not ok_3)
            rec["t3_only_ok"] += int(not ok_a and ok_3)

    def _pcts(vals: Sequence[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(arr.mean()), 5),
            "p50": round(float(np.median(arr)), 5),
            "p90": round(float(np.percentile(arr, 90)), 5),
            "p99": round(float(np.percentile(arr, 99)), 5),
        }

    top_mechs = dict(sorted(by_mech.items(), key=lambda kv: kv[1]["argmax_disagree"], reverse=True)[:15])
    divergence = {
        "top_class_agreement_rate": round(float(np.mean(pred_a == pred_3)), 5),
        "kl_amber_to_3teacher": _pcts(kl_a_3),
        "kl_3teacher_to_amber": _pcts(kl_3_a),
        "jsd": _pcts(jsds),
        "both_correct": both_ok,
        "amber_right_3teacher_wrong": a_only,
        "three_teacher_right_amber_wrong": t3_only,
        "both_wrong": both_bad,
        "by_author": by_author,
        "by_gold_class": by_gold,
        "top_mechanisms_by_disagreement": top_mechs,
    }

    temp_sweep: list[dict[str, float]] = []
    for temp in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        pt = softmax_np(amber_logits / temp, axis=-1)
        m = _probs_metrics_with_confusion(pt.tolist(), gold_indices, labels)
        kl_vs_3 = float(np.mean([kl_divergence(p3[i].tolist(), pt[i].tolist(), eps=1e-7) for i in range(n)]))
        temp_sweep.append(
            {
                "temperature": temp,
                "accuracy": m["accuracy"],
                "soft_nll": m["soft_nll"],
                "brier": m["brier"],
                "kl_3teacher_to_amber_T": round(kl_vs_3, 5),
            }
        )

    wclip_audit: dict[str, Any] = {}
    for mname, probs in (("amber", amber_probs), ("three_teacher", p3)):
        clipped: list[list[float]] = []
        trig = 0
        for i in range(n):
            cp, fired, _ = apply_wclip_np(probs[i].tolist(), gold_index=gold_indices[i], eta=0.50, margin_scale=0.70)
            clipped.append(cp)
            trig += int(fired)
        pre_m = _probs_metrics_with_confusion(probs.tolist(), gold_indices, labels)
        post_m = _probs_metrics_with_confusion(clipped, gold_indices, labels)
        wclip_audit[mname] = {
            "trigger_count": trig,
            "trigger_rate": round(trig / max(1, n), 5),
            "pre_acc": pre_m["accuracy"],
            "post_acc": post_m["accuracy"],
            "pre_nll": pre_m["soft_nll"],
            "post_nll": post_m["soft_nll"],
        }

    a_m = overall["amber_probs_order_avg"]
    t_m = overall["three_teacher"]
    a_c_rec = a_m["per_class"]["contradicted"]["recall"]
    t_c_rec = t_m["per_class"]["contradicted"]["recall"]
    a_nm_rec = a_m["per_class"]["not_mentioned"]["recall"]
    t_nm_rec = t_m["per_class"]["not_mentioned"]["recall"]
    verdict = (
        f"Amber acc={a_m['accuracy']:.4f} (NLL={a_m['soft_nll']:.4f}, C_rec={a_c_rec:.4f}, NM_rec={a_nm_rec:.4f}, C->NM={a_m['contradicted_to_not_mentioned']['count']}) "
        f"vs 3-teacher acc={t_m['accuracy']:.4f} (NLL={t_m['soft_nll']:.4f}, C_rec={t_c_rec:.4f}, NM_rec={t_nm_rec:.4f}, C->NM={t_m['contradicted_to_not_mentioned']['count']}); "
        f"agreement={divergence['top_class_agreement_rate']:.4f}, amber_only_ok={a_only}, 3teacher_only_ok={t3_only}."
    )
    return {
        "overall_metrics": overall,
        "triplet_metrics": triplets,
        "divergence": divergence,
        "temperature_sweep": temp_sweep,
        "wclip_audit": wclip_audit,
        "verdict": verdict,
    }


def _temp_normalize_probs(probs: Mapping[str, float], temp: float, labels: Sequence[str] = NLI_LABELS) -> np.ndarray:
    arr = np.array([max(float(probs[k]), 1e-12) for k in labels], dtype=np.float64)
    if abs(temp - 1.0) > 1e-9:
        arr = np.power(arr, 1.0 / float(temp))
    return arr / max(float(arr.sum()), 1e-12)


def _write_nli_parquet(rows: Sequence[Mapping[str, Any]], out_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    cols = [
        "id",
        "triplet_id",
        "source_family",
        "source",
        "workflow",
        "mechanism",
        "state",
        "questions",
        "gold",
        "teacher_probs",
        "teacher_logits",
        "teacher_3way_probs",
    ]
    data = {c: [str(r[c]) for r in rows] for c in cols}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(data), str(out_path))


def run_amber_nli_audit_and_build_pack(
    *,
    amber_dir: str | Path = DEFAULT_AMBER_DIR,
    train_dir: str | Path = DEFAULT_TERN_NLI_TRAIN_DIR,
    train_records: str | Path | None = None,
    calibrated_targets: str | Path | None = None,
    teacher_question: str | Path | None = None,
    diag_dir: str | Path = DEFAULT_TERN_NLI_DIAG_DIR,
    out_dir: str | Path = "data_packs/flywheel_nli_6912_amber_logits",
    device: str = "auto",
    dtype: str = "auto",
    orders: int = 2,
    token_budget: int | None = None,
    max_len: int = 4096,
) -> dict[str, Any]:
    """Scores 6,912 train + 144 conf + 288 cal NLI cases with Amber, audits vs 3-teacher, and writes Parquet."""
    t_start = time.perf_counter()
    train_p = Path(train_dir)
    train_records_p = Path(train_records) if train_records else (train_p / "training-records.jsonl")
    cal_targets_p = Path(calibrated_targets) if calibrated_targets else (train_p / "calibrated-targets.jsonl")
    teacher_q_p = Path(teacher_question) if teacher_question else (train_p / "teacher-question.json")
    diag_p = Path(diag_dir)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    tq = json.loads(teacher_q_p.read_text(encoding="utf-8"))
    instructions = str(tq["instructions"])
    option_keys = [str(k) for k in tq["ordered_options"]]
    criteria = {k: str(tq["criteria"][k]) for k in option_keys}
    option_texts = [criteria[k] for k in option_keys]

    # 1. Load 6,912 train cases + 3-teacher calibrated targets
    cal_map: dict[str, dict[str, float]] = {}
    with cal_targets_p.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            cal_map[str(rec["id"])] = {k: float(rec["probabilities"][k]) for k in option_keys}

    train_meta: list[dict[str, Any]] = []
    train_cases: list[dict[str, Any]] = []
    train_3t: list[list[float]] = []
    train_dec: list[list[float]] = []
    train_jev: list[list[float]] = []
    with train_records_p.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            cid = str(r["id"])
            if cid not in cal_map:
                raise KeyError(f"Missing id {cid} in calibrated-targets.jsonl")
            gold_lbl = str(r["source_gold"])
            train_meta.append(
                {
                    "id": cid,
                    "triplet_id": str(r["triplet_id"]),
                    "source_family": str(r["family_id"]),
                    "source": str(r.get("source") or r.get("author") or "unknown"),
                    "author": str(r.get("author") or "unknown"),
                    "mechanism": str(r.get("mechanism") or "none"),
                    "gold": gold_lbl,
                    "state_obj": r["state"],
                }
            )
            train_cases.append(
                {
                    "id": cid,
                    "state": r["state"],
                    "instructions": instructions,
                    "option_keys": option_keys,
                    "option_texts": option_texts,
                }
            )
            train_3t.append([cal_map[cid][k] for k in option_keys])
            t_info = r["teachers"]
            train_dec.append([float(t_info["decisions"]["probabilities"][k]) for k in option_keys])
            train_jev.append([float(t_info["jev"]["probabilities"][k]) for k in option_keys])

    # 2. Load confirmation (144) & calibration (288)
    def _load_diag_split(split_name: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[list[float]], dict[str, list[list[float]]]]:
        rows = [json.loads(line) for line in (diag_p / "local" / f"{split_name}.jsonl").open(encoding="utf-8")]
        triplets_list = json.loads((diag_p / "local" / f"{split_name}-triplets.json").read_text(encoding="utf-8"))
        id_to_tid: dict[str, str] = {}
        for tr in triplets_list:
            tid = f"{tr['family']}:{tr['contrast']}:{tr['claim_index']}"
            for lbl in option_keys:
                id_to_tid[str(tr[lbl])] = tid

        meta: list[dict[str, Any]] = []
        cases: list[dict[str, Any]] = []
        t3_list: list[list[float]] = []
        prov: dict[str, list[list[float]]] = {"decisions": [], "jev": [], "pplx": []}
        for r in rows:
            cid = str(r["id"])
            if cid not in id_to_tid:
                raise KeyError(f"Missing id {cid} in {split_name}-triplets.json")
            state_obj = {"document": r["document"], "claim": r["claim"]}
            meta.append(
                {
                    "id": cid,
                    "triplet_id": id_to_tid[cid],
                    "source_family": f"{split_name}/{r['family']}",
                    "source": split_name,
                    "author": str(r["family"]),
                    "mechanism": f"contrast_{r['contrast']}",
                    "gold": str(r["gold"]),
                    "state_obj": state_obj,
                }
            )
            cases.append(
                {
                    "id": cid,
                    "state": state_obj,
                    "instructions": instructions,
                    "option_keys": option_keys,
                    "option_texts": option_texts,
                }
            )
            norm_vecs: list[np.ndarray] = []
            for pname, temp in DEFAULT_CALIBRATED_TEMPS.items():
                pfile = diag_p / "local" / "teacher-reads" / split_name / pname / f"{cid}.json"
                pdata = json.loads(pfile.read_text(encoding="utf-8"))["probabilities"]
                prov[pname].append([float(pdata[k]) for k in option_keys])
                norm_vecs.append(_temp_normalize_probs(pdata, temp, option_keys))
            ens = np.mean(norm_vecs, axis=0)
            ens = ens / max(float(ens.sum()), 1e-12)
            t3_list.append(ens.tolist())
        return meta, cases, t3_list, prov

    conf_meta, conf_cases, conf_3t, conf_prov = _load_diag_split("confirmation")
    cal_meta, cal_cases, cal_3t, cal_prov = _load_diag_split("calibration")

    t_load = time.perf_counter()
    scorer = AmberBatchLogitScorer.from_dir(
        amber_dir, device=device, dtype=dtype, max_len=max_len, orders=orders, token_budget=token_budget
    )
    t_model = time.perf_counter()

    # Score all 3 splits in one combined sorted pass
    all_cases = train_cases + conf_cases + cal_cases
    all_scored = scorer.score_cases(all_cases)
    n_tr, n_cf, n_ca = len(train_cases), len(conf_cases), len(cal_cases)
    train_scored = all_scored[:n_tr]
    conf_scored = all_scored[n_tr : n_tr + n_cf]
    cal_scored = all_scored[n_tr + n_cf :]
    t_score = time.perf_counter()

    # Verify NaN-free & 1:1 ID alignment
    for split_meta, split_scored in ((train_meta, train_scored), (conf_meta, conf_scored), (cal_meta, cal_scored)):
        for m, s in zip(split_meta, split_scored):
            if m["id"] != s["id"]:
                raise RuntimeError(f"ID alignment mismatch: {m['id']} != {s['id']}")
            if not all(math.isfinite(x) for x in s["logits_mean"] + s["probs_order_avg"]):
                raise RuntimeError(f"Non-finite Amber output for id={m['id']}")

    # Run zero-training divergence audits
    audits = {
        "train_6912": compute_teacher_divergence_audit(
            train_meta,
            train_scored,
            train_3t,
            provider_probs={"decisions": train_dec, "jev": train_jev},
            labels=option_keys,
        ),
        "confirmation_144": compute_teacher_divergence_audit(
            conf_meta,
            conf_scored,
            conf_3t,
            provider_probs=conf_prov,
            labels=option_keys,
        ),
        "calibration_288": compute_teacher_divergence_audit(
            cal_meta,
            cal_scored,
            cal_3t,
            provider_probs=cal_prov,
            labels=option_keys,
        ),
    }

    # Write cached JSONLs
    for fname, recs in (
        ("amber_logits_6912.jsonl", train_scored),
        ("amber_logits_144_confirmation.jsonl", conf_scored),
        ("amber_logits_288_calibration.jsonl", cal_scored),
    ):
        with (out_p / fname).open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Write triplet-aware Parquet splits for TestForge trainer
    q_obj = {"relationship": {"type": "choice", "instructions": instructions, "criteria": criteria}}
    q_json = json.dumps(q_obj, ensure_ascii=False)

    def _to_parquet_rows(
        meta: Sequence[Mapping[str, Any]],
        scored: Sequence[Mapping[str, Any]],
        t3: Sequence[Sequence[float]],
        wf_tag: str,
    ) -> list[dict[str, str]]:
        out_rows: list[dict[str, str]] = []
        for m, s, p3 in zip(meta, scored, t3):
            g_lbl = str(m["gold"])
            g_probs = {k: (1.0 if k == g_lbl else 0.0) for k in option_keys}
            gold_obj = {"relationship": {"type": "choice", "choice": g_lbl, "probabilities": g_probs}}
            tp_obj = {"relationship": {k: float(v) for k, v in zip(option_keys, s["probs_order_avg"])}}
            tl_obj = {"relationship": {k: float(v) for k, v in zip(option_keys, s["logits_mean"])}}
            t3_obj = {"relationship": {k: float(v) for k, v in zip(option_keys, p3)}}
            out_rows.append(
                {
                    "id": str(m["id"]),
                    "triplet_id": str(m["triplet_id"]),
                    "source_family": str(m["source_family"]),
                    "source": str(m["source"]),
                    "workflow": wf_tag,
                    "mechanism": str(m["mechanism"]),
                    "state": json.dumps(m["state_obj"], ensure_ascii=False),
                    "questions": q_json,
                    "gold": json.dumps(gold_obj, ensure_ascii=False),
                    "teacher_probs": json.dumps(tp_obj, ensure_ascii=False),
                    "teacher_logits": json.dumps(tl_obj, ensure_ascii=False),
                    "teacher_3way_probs": json.dumps(t3_obj, ensure_ascii=False),
                }
            )
        return out_rows

    _write_nli_parquet(_to_parquet_rows(train_meta, train_scored, train_3t, "amber_nli_6912"), out_p / "nli_6912_train.parquet")
    _write_nli_parquet(_to_parquet_rows(conf_meta, conf_scored, conf_3t, "amber_nli_conf144"), out_p / "nli_144_confirmation.parquet")
    _write_nli_parquet(_to_parquet_rows(cal_meta, cal_scored, cal_3t, "amber_nli_cal288"), out_p / "nli_288_calibration.parquet")

    weights_sha = hashlib.sha256((Path(amber_dir) / "model.safetensors").read_bytes()).hexdigest()
    report = {
        "amber_dir": str(amber_dir),
        "amber_weights_sha256": weights_sha,
        "device": str(scorer.device),
        "dtype": str(scorer.dtype),
        "orders": scorer.orders,
        "max_len": scorer.max_len,
        "token_budget": scorer.token_budget,
        "counts": {"train": n_tr, "confirmation": n_cf, "calibration": n_ca, "total": len(all_cases)},
        "timing_sec": {
            "data_load": round(t_load - t_start, 3),
            "model_load": round(t_model - t_load, 3),
            "batched_scoring": round(t_score - t_model, 3),
            "total": round(time.perf_counter() - t_start, 3),
        },
        "mean_token_len": {
            "train": round(float(np.mean([r["token_len"] for r in train_scored])), 2),
            "confirmation": round(float(np.mean([r["token_len"] for r in conf_scored])), 2),
            "calibration": round(float(np.mean([r["token_len"] for r in cal_scored])), 2),
        },
        "order_symmetry_max_abs_diff": {
            "train_mean": round(float(np.mean([r["order_max_abs_diff"] for r in train_scored])), 5),
            "confirmation_mean": round(float(np.mean([r["order_max_abs_diff"] for r in conf_scored])), 5),
        },
        "audits": audits,
    }
    (out_p / "divergence_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
