"""Herb-150M v2 Question-First Dual-Readout Encoder (`HerbV2DualEncoder`).

Implements the unified single-pass Question-First architecture over an
UltraBERT-150M backbone (`24L x 768H`, `32K` context) with:
  - Shared bit-identical renderer (`render_text`, `render_option_text`,
    `normalize_question_options`, unified `noul` = 2-option `{no, yes}`)
  - 8 dedicated structural marker tokens (`vocab_size: 49152 -> 49160`):
    `[Q]`, `[O]`, `[ABS]`, `[SEP_SCHEMA]`, `[SEG_user]`, `[SEG_answer]`,
    `[E]`, `[SEG_context]`
  - Question-first sequence layout with NO truncation up to `max_len`:
    `[BOS] [Q] instructions [O] key_1: desc_1 ... [SEP_SCHEMA] [SEG_user] state [EOS]`
  - Dual FP32 readout (`cosine/tau` between `[O_i]+[Q]` and pooled `[SEG_user..state]`,
    plus `cls_mlp(H[O_i])`), with optional `LayerScalarMix(stride=2)` over transformer
    layers so multi-layer mixing can be A/B tested directly against top-layer readout.
  - Clean warm-start from `dmis-lab/UltraBERT-150M`, `ericlewis/herb-150m`, or local
    safetensors bundles without any key/shape ambiguity.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from testforge.modeling.herb_foundation import (
    HERB_FOUNDATION_TIERS,
    HerbFoundationConfig,
    HerbFoundationModel,
)
from testforge.modeling.portable_hybrid_sab_head import LayerScalarMix

BASE_VOCAB_SIZE = 49152
MARKERS: tuple[str, ...] = (
    "[Q]",
    "[O]",
    "[ABS]",
    "[SEP_SCHEMA]",
    "[SEG_user]",
    "[SEG_answer]",
    "[E]",
    "[SEG_context]",
)
DEFAULT_MARKER_IDS: dict[str, int] = {m: BASE_VOCAB_SIZE + i for i, m in enumerate(MARKERS)}
FULL_VOCAB_SIZE = BASE_VOCAB_SIZE + len(MARKERS)  # 49160


class UnsupportedQuestionError(ValueError):
    """Raised when an input exceeds `max_len` or has an unsupported question spec."""


def render_text(x: Any) -> str:
    """Canonical state/instruction/description renderer (no whitespace inflation on JSON)."""
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def render_option_text(name: str, desc: Any) -> str:
    """Render an option or label as `'name: description'` or `'name'` when empty."""
    d = render_text(desc)
    return str(name) if not d else f"{name}: {d}"


def normalize_question_options(q: Mapping[str, Any]) -> tuple[str, str, dict[str, str]]:
    """Normalize a decision question into `(qtype, instructions, ordered_options)`.

    Handles `choice`, `noul`/`verify`, `set`, and `score` uniformly:
      - `noul`: normalized to ordered `{"no": false_desc, "yes": true_desc}`
      - `choice`/`set`/`score`: reads `criteria` or `options` or `levels` (`dict` or `list`)
    """
    raw_type = q.get("type", q.get("kind", "choice"))
    qtype = str(raw_type or "choice").strip().lower()
    if qtype == "verify":
        qtype = "noul"
    instr = render_text(q.get("instructions") if q.get("instructions") is not None else q.get("question"))

    if qtype == "noul":
        crit = q.get("criteria") or q.get("options") or {}
        if isinstance(crit, dict):
            return qtype, instr, {"no": render_text(crit.get("false")), "yes": render_text(crit.get("true"))}
        return qtype, instr, {"no": "", "yes": ""}

    crit = q.get("criteria")
    if crit is None:
        crit = q.get("options")
    if crit is None:
        crit = q.get("levels")

    if isinstance(crit, Mapping):
        if not crit:
            raise UnsupportedQuestionError(f"{qtype} question has empty criteria")
        return qtype, instr, {str(k): render_text(v) for k, v in crit.items()}
    if isinstance(crit, (list, tuple)):
        names = [str(k) for k in crit]
        if not names:
            raise UnsupportedQuestionError(f"{qtype} question has empty option list")
        if len(set(names)) != len(names):
            raise UnsupportedQuestionError(f"duplicate option names in {qtype} question")
        return qtype, instr, {n: "" for n in names}

    raise UnsupportedQuestionError(f"unsupported or missing criteria for question type {qtype!r}")


def _default_150m_config(vocab_size: int = FULL_VOCAB_SIZE) -> HerbFoundationConfig:
    tier = dict(HERB_FOUNDATION_TIERS["herb_150m"])
    return HerbFoundationConfig(
        vocab_size=vocab_size,
        hidden_size=int(tier["hidden_size"]),
        num_hidden_layers=int(tier["num_hidden_layers"]),
        num_attention_heads=int(tier["num_attention_heads"]),
        num_key_value_heads=int(tier["num_key_value_heads"]),
        head_dim=int(tier["head_dim"]),
        intermediate_size=int(tier["intermediate_size"]),
        max_position_embeddings=32768,
    )


def build_herb_v2_config(
    src_cfg: Mapping[str, Any] | None = None,
    *,
    vocab_size: int = FULL_VOCAB_SIZE,
) -> HerbFoundationConfig:
    """Create a `HerbFoundationConfig` matching UltraBERT-150M / Herb-150M geometry."""
    base = _default_150m_config(vocab_size=vocab_size)
    if not src_cfg:
        return base
    kwargs: dict[str, Any] = {
        "vocab_size": int(vocab_size),
        "hidden_size": int(src_cfg.get("hidden_size", base.hidden_size)),
        "num_hidden_layers": int(src_cfg.get("num_hidden_layers", base.num_hidden_layers)),
        "num_attention_heads": int(src_cfg.get("num_attention_heads", base.num_attention_heads)),
        "num_key_value_heads": int(src_cfg.get("num_key_value_heads", base.num_key_value_heads)),
        "head_dim": int(src_cfg.get("head_dim", base.head_dim)),
        "intermediate_size": int(src_cfg.get("intermediate_size", base.intermediate_size)),
        "hidden_act": str(src_cfg.get("hidden_act", base.hidden_act)),
        "rms_norm_eps": float(src_cfg.get("rms_norm_eps", base.rms_norm_eps)),
        "max_position_embeddings": int(src_cfg.get("max_position_embeddings", 32768)),
        "bos_token_id": int(src_cfg.get("bos_token_id", 0)),
        "eos_token_id": int(src_cfg.get("eos_token_id", 0)),
        "pad_token_id": int(src_cfg.get("pad_token_id", 0)),
    }
    if src_cfg.get("attention_windows"):
        kwargs["attention_windows"] = list(src_cfg["attention_windows"])
    if src_cfg.get("rope_theta"):
        kwargs["rope_theta"] = list(src_cfg["rope_theta"])
    if src_cfg.get("recurrence_blocks"):
        kwargs["recurrence_blocks"] = list(src_cfg["recurrence_blocks"])
    if src_cfg.get("recurrence_steps"):
        kwargs["recurrence_steps"] = list(src_cfg["recurrence_steps"])
    return HerbFoundationConfig(**kwargs)


class HerbV2DualEncoder(nn.Module):
    """Question-first dual-readout encoder (`cosine/tau + cls_mlp`) at `[Q]` / `[O]` markers."""

    def __init__(
        self,
        cfg: HerbFoundationConfig | None = None,
        *,
        proj_dim: int = 256,
        use_scalar_mix: bool = False,
        scalar_mix_stride: int = 2,
        marker_ids: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or _default_150m_config(vocab_size=FULL_VOCAB_SIZE)
        self.proj_dim = int(proj_dim)
        self.use_scalar_mix = bool(use_scalar_mix)
        self.scalar_mix_stride = int(scalar_mix_stride)
        self.marker_ids = dict(marker_ids or DEFAULT_MARKER_IDS)

        self.encoder = HerbFoundationModel(self.cfg)
        h = self.cfg.hidden_size

        self.scalar_mix: LayerScalarMix | None = (
            LayerScalarMix(
                self.cfg.num_hidden_layers,
                h,
                layer_stride=self.scalar_mix_stride,
                per_type=False,
            )
            if self.use_scalar_mix
            else None
        )

        # Dual FP32-compatible readout head matching vela3_encoder.DecisionEncoder
        self.norm = nn.LayerNorm(h)
        self.w_o = nn.Linear(h, self.proj_dim)
        self.w_q = nn.Linear(h, self.proj_dim)
        self.w_p = nn.Linear(h, self.proj_dim)
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.05), dtype=torch.float32))
        self.cls_mlp = nn.Sequential(
            nn.Linear(h, 2 * h),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(2 * h, 1),
        )

    def _run_encoder(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if not self.use_scalar_mix or self.scalar_mix is None:
            out = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
            )
            return out["last_hidden_state"].float()

        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            selected_layer_indices=self.scalar_mix.selected_indices,
            output_hidden_states=False,
        )
        mixed = self.scalar_mix(out["layer_taps"], None)
        return mixed.float()

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        q_pos: Sequence[int],
        opt_pos: Sequence[Sequence[int]],
        pool_bounds: Sequence[tuple[int, int]],
    ) -> list[torch.Tensor]:
        """Compute per-question option logits for a batch of question-first sequences."""
        H = self._run_encoder(input_ids=input_ids, attention_mask=attention_mask)
        dev = H.device

        flat_b = [b for b, ops in enumerate(opt_pos) for _ in ops]
        flat_p = [p for ops in opt_pos for p in ops]
        if not flat_b:
            return [torch.empty((0,), device=dev, dtype=torch.float32) for _ in opt_pos]

        ob = torch.tensor(flat_b, device=dev, dtype=torch.long)
        op = torch.tensor(flat_p, device=dev, dtype=torch.long)
        b_idx = torch.arange(len(opt_pos), device=dev, dtype=torch.long)

        ps = torch.tensor([pb[0] for pb in pool_bounds], device=dev, dtype=torch.long)
        pe = torch.tensor([pb[1] for pb in pool_bounds], device=dev, dtype=torch.long)

        cs = F.pad(H.cumsum(dim=1), (0, 0, 1, 0))
        pooled = (cs[b_idx, pe] - cs[b_idx, ps]) / (pe - ps).clamp(min=1).unsqueeze(-1).float()

        # Run projection head strictly in FP32 for numerical stability even under BF16 autocast.
        with torch.amp.autocast("cuda", enabled=False):
            v = F.normalize(self.w_p(self.norm(pooled.float())), dim=-1)
            q_tensor = torch.tensor(q_pos, device=dev, dtype=torch.long)
            hq = H[b_idx, q_tensor].float()
            uq = self.w_q(self.norm(hq))
            ho = H[ob, op].float()
            u = F.normalize(self.w_o(self.norm(ho)) + uq[ob], dim=-1)
            tau = self.log_tau.float().exp().clamp(min=1e-4)
            lg = (u * v[ob]).sum(dim=-1) / tau + self.cls_mlp(ho).squeeze(-1)

        return list(torch.split(lg, [len(ops) for ops in opt_pos]))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        q_pos: Sequence[int],
        opt_pos: Sequence[Sequence[int]],
        pool_bounds: Sequence[tuple[int, int]],
    ) -> list[torch.Tensor]:
        """Standard nn.Module forward pass delegating to `forward_logits` for DDP compatibility."""
        return self.forward_logits(input_ids, attention_mask, q_pos, opt_pos, pool_bounds)

    @classmethod
    def encode_sequence(
        cls,
        tok: Any,
        marker_ids: Mapping[str, int],
        state: Any,
        question: Mapping[str, Any],
        *,
        max_len: int = 32768,
        state_ids: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Encode one `(state, question)` into `[BOS] [Q] instr [O] opt ... [SEP_SCHEMA] [SEG_user] state [EOS]`."""
        qtype, instr, opts = normalize_question_options(question)
        bos_id = int(getattr(tok, "bos_token_id", 0) or 0)
        eos_id = int(getattr(tok, "eos_token_id", 0) or 0)

        def _ids(s: str) -> list[int]:
            return tok(s, add_special_tokens=False)["input_ids"] if s else []

        ids: list[int] = [bos_id, int(marker_ids["[Q]"])] + _ids(instr)
        opt_pos: list[int] = []
        names: list[str] = []
        for name, desc in opts.items():
            opt_pos.append(len(ids))
            names.append(name)
            ids.append(int(marker_ids["[O]"]))
            ids.extend(_ids(render_option_text(name, desc)))

        ids.append(int(marker_ids["[SEP_SCHEMA]"]))
        pool_start = len(ids)
        ids.append(int(marker_ids["[SEG_user]"]))
        st_toks = list(state_ids) if state_ids is not None else _ids(render_text(state))
        ids.extend(st_toks)
        pool_end = len(ids)
        ids.append(eos_id)

        if len(ids) > int(max_len):
            raise UnsupportedQuestionError(f"input length {len(ids)} exceeds max_len={max_len}")

        return {
            "ids": ids,
            "q_pos": 1,
            "opt_pos": opt_pos,
            "names": names,
            "pool": (pool_start, pool_end),
            "qtype": qtype,
        }

    def initialize_from_backbone(self, source_dir_or_repo: str | Path, *, seed: int = 42) -> dict[str, Any]:
        """Warm-start encoder trunk from UltraBERT-150M, Herb-150M, or HerbV2 checkpoints."""
        src = str(source_dir_or_repo)
        p = Path(src)
        if not p.exists():
            from huggingface_hub import snapshot_download

            p = Path(snapshot_download(src))

        st_path = p / "model.safetensors"
        if not st_path.exists():
            raise FileNotFoundError(f"Missing model.safetensors in {p}")
        raw_sd = load_file(str(st_path))

        # Detect whether source is already a full HerbV2DualEncoder checkpoint.
        if any(k.startswith("encoder.") for k in raw_sd) and "w_o.weight" in raw_sd:
            missing, unexpected = self.load_state_dict(raw_sd, strict=False)
            return {"mode": "full_v2", "missing": missing, "unexpected": unexpected}

        # Otherwise load trunk weights into `self.encoder`.
        mapped: dict[str, torch.Tensor] = {}
        skipped: list[str] = []
        for k, v in raw_sd.items():
            ck = k
            if ck.startswith("ultrabert."):
                ck = ck[len("ultrabert.") :]
            elif ck.startswith("encoder."):
                ck = ck[len("encoder.") :]
            if ck.startswith(("cls.", "head.", "cls_mlp.", "w_", "norm.", "log_tau")) and ck != "norm.weight":
                skipped.append(k)
                continue
            if ck in ("embed_tokens.weight", "norm.weight") or ck.startswith("layers."):
                mapped[ck] = v
            else:
                skipped.append(k)

        enc_sd = self.encoder.state_dict()
        loaded = 0
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        for k, target_tensor in enc_sd.items():
            if k not in mapped:
                continue
            src_tensor = mapped[k]
            if k == "embed_tokens.weight" and src_tensor.shape[0] < target_tensor.shape[0]:
                # Preserve 49,152 base vocabulary rows and initialize the 8 markers cleanly.
                n_base = src_tensor.shape[0]
                with torch.no_grad():
                    target_tensor[:n_base].copy_(src_tensor.to(dtype=target_tensor.dtype))
                    mean_norm = src_tensor.float().std().item()
                    std = max(0.01, min(0.04, float(mean_norm)))
                    new_rows = torch.randn((target_tensor.shape[0] - n_base, target_tensor.shape[1]), generator=gen) * std
                    target_tensor[n_base:].copy_(new_rows.to(dtype=target_tensor.dtype))
                loaded += 1
            elif tuple(src_tensor.shape) == tuple(target_tensor.shape):
                with torch.no_grad():
                    target_tensor.copy_(src_tensor.to(dtype=target_tensor.dtype))
                loaded += 1

        return {"mode": "backbone_warmstart", "loaded_tensors": loaded, "skipped_tensors": len(skipped)}

    def save_bundle(
        self,
        out_dir: str | Path,
        tokenizer_src: str | Path | None = None,
        *,
        dtype: torch.dtype = torch.float32,
        extra_meta: Mapping[str, Any] | None = None,
    ) -> Path:
        """Save self-contained `model.safetensors`, `config.json`, and tokenizer files."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        sd: dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            t = v.detach().cpu().contiguous()
            # Keep readout head, norms, and log_tau in FP32; allow BF16/FP32 on trunk.
            is_head = not k.startswith("encoder.")
            sd[k] = t.float() if (is_head or dtype == torch.float32) else t.to(dtype=dtype)
        save_file(sd, str(out / "model.safetensors"))

        cfg_dict = {
            "architectures": ["UltrabertModel"],
            "model_type": "ultrabert",
            "vocab_size": self.cfg.vocab_size,
            "hidden_size": self.cfg.hidden_size,
            "num_hidden_layers": self.cfg.num_hidden_layers,
            "num_attention_heads": self.cfg.num_attention_heads,
            "num_key_value_heads": self.cfg.num_key_value_heads,
            "head_dim": self.cfg.head_dim,
            "intermediate_size": self.cfg.intermediate_size,
            "hidden_act": self.cfg.hidden_act,
            "rms_norm_eps": self.cfg.rms_norm_eps,
            "max_position_embeddings": self.cfg.max_position_embeddings,
            "attention_bias": False,
            "mlp_bias": False,
            "tie_word_embeddings": False,
            "bos_token_id": self.cfg.bos_token_id,
            "eos_token_id": self.cfg.eos_token_id,
            "pad_token_id": self.cfg.pad_token_id,
            "dtype": "bfloat16" if dtype == torch.bfloat16 else "float32",
            **(
                {
                    "recurrence_blocks": [list(b) for b in self.cfg.recurrence_blocks],
                    "recurrence_steps": [float(s) for s in self.cfg.recurrence_steps],
                }
                if getattr(self.cfg, "recurrence_blocks", None)
                else {}
            ),
            "herb_v2_dual": {
                "format": "herb-v2-qf-dual/1",
                "marker_ids": self.marker_ids,
                "n_vocab_base": BASE_VOCAB_SIZE,
                "n_vocab": self.cfg.vocab_size,
                "proj_dim": self.proj_dim,
                "use_scalar_mix": self.use_scalar_mix,
                "scalar_mix_stride": self.scalar_mix_stride,
                "tau": float(self.log_tau.detach().exp().item()),
                "max_len": 32768,
                **(dict(extra_meta) if extra_meta else {}),
            },
        }
        (out / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

        if tokenizer_src is not None:
            tp = Path(str(tokenizer_src))
            if not tp.exists():
                from huggingface_hub import snapshot_download

                tp = Path(snapshot_download(str(tokenizer_src)))
            for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
                src_f = tp / fn
                if src_f.exists():
                    (out / fn).write_bytes(src_f.read_bytes())

        return out

    @classmethod
    def load_bundle(
        cls,
        bundle_dir: str | Path,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple["HerbV2DualEncoder", Any, dict[str, Any]]:
        """Load saved `HerbV2DualEncoder` + tokenizer + metadata from directory or HF repo."""
        from transformers import AutoTokenizer

        p = Path(str(bundle_dir))
        if not p.exists():
            from huggingface_hub import snapshot_download

            p = Path(snapshot_download(str(bundle_dir)))

        raw_cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        v2_meta = raw_cfg.get("herb_v2_dual") or {}
        cfg = build_herb_v2_config(raw_cfg, vocab_size=int(raw_cfg.get("vocab_size", FULL_VOCAB_SIZE)))
        model = cls(
            cfg,
            proj_dim=int(v2_meta.get("proj_dim", 256)),
            use_scalar_mix=bool(v2_meta.get("use_scalar_mix", False)),
            scalar_mix_stride=int(v2_meta.get("scalar_mix_stride", 2)),
            marker_ids=v2_meta.get("marker_ids") or DEFAULT_MARKER_IDS,
        )
        sd = load_file(str(p / "model.safetensors"))
        model.load_state_dict(sd, strict=True)
        if dtype is not None:
            model.encoder.to(dtype=dtype)
        if device is not None:
            model = model.to(device)
        model.eval()
        tok = AutoTokenizer.from_pretrained(str(p), trust_remote_code=True)
        return model, tok, raw_cfg

    @torch.no_grad()
    def predict(
        self,
        tok: Any,
        state: Any,
        questions: Mapping[str, Mapping[str, Any]],
        *,
        max_len: int = 32768,
        token_budget: int = 65536,
        use_bf16_autocast: bool = True,
    ) -> tuple[dict[str, dict[str, Any]], int]:
        """Run length-bucketed single-pass decision inference over a request's questions."""
        if not questions:
            return {}, 0

        pad_id = int(getattr(tok, "pad_token_id", 0) or 0)
        state_toks: list[int] | None = None
        recs: list[dict[str, Any]] = []
        keys: list[str] = []

        for k, q in questions.items():
            if state_toks is None:
                st_str = render_text(state)
                state_toks = tok(st_str, add_special_tokens=False)["input_ids"] if st_str else []
            recs.append(
                self.encode_sequence(
                    tok,
                    self.marker_ids,
                    state,
                    q,
                    max_len=max_len,
                    state_ids=state_toks,
                )
            )
            keys.append(k)

        probs_out: list[np.ndarray] = [np.empty((0,)) for _ in recs]
        order = sorted(range(len(recs)), key=lambda i: len(recs[i]["ids"]))
        dev = next(self.parameters()).device
        amp_enabled = bool(use_bf16_autocast and dev.type == "cuda")

        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and len(recs[order[j]]["ids"]) * (j - i + 1) <= int(token_budget):
                j += 1
            grp = [recs[idx] for idx in order[i:j]]
            max_w = max(len(r["ids"]) for r in grp)
            x = torch.full((len(grp), max_w), pad_id, dtype=torch.long)
            msk = torch.zeros((len(grp), max_w), dtype=torch.long)
            for row_i, r in enumerate(grp):
                l = len(r["ids"])
                x[row_i, :l] = torch.tensor(r["ids"], dtype=torch.long)
                msk[row_i, :l] = 1

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                fwd_kwargs: dict[str, Any] = {}
                if getattr(self, "use_state_cosine_residual", False):
                    fwd_kwargs["q_types"] = [r["qtype"] for r in grp]
                logits_list = self.forward_logits(
                    x.to(dev),
                    msk.to(dev),
                    [r["q_pos"] for r in grp],
                    [r["opt_pos"] for r in grp],
                    [r["pool"] for r in grp],
                    **fwd_kwargs,
                )
            for idx, lg in zip(order[i:j], logits_list):
                z = lg.double().cpu().numpy()
                z = z - np.max(z)
                e = np.exp(z)
                probs_out[idx] = e / np.sum(e)
            i = j

        answers: dict[str, dict[str, Any]] = {}
        for k, r, p in zip(keys, recs, probs_out):
            qt = r["qtype"]
            pr = {n: float(v) for n, v in zip(r["names"], p)}
            if qt == "noul":
                answers[k] = {"type": "noul", "noul": float(pr["yes"])}
            elif qt == "score":
                # Keep expected normalized position + full per-level probabilities
                answers[k] = {
                    "type": "score",
                    "choice": max(pr, key=pr.get),
                    "probabilities": pr,
                }
            else:
                answers[k] = {
                    "type": "choice",
                    "choice": max(pr, key=pr.get),
                    "probabilities": pr,
                }

        total_tokens = sum(len(r["ids"]) for r in recs)
        return answers, total_tokens


def get_param_groups_with_zero_wd(
    model: HerbV2DualEncoder,
    *,
    encoder_lr: float = 4e-5,
    head_lr: float = 3e-4,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Build optimizer param groups with zero weight decay on norms, biases, `log_tau`, and markers."""
    no_decay_substrings = ("norm", "layernorm", "rmsnorm", "bias", "log_tau", "scalar_mix")
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_enc = name.startswith("encoder.")
        lr = float(encoder_lr) if is_enc else float(head_lr)
        low = name.lower()
        wd = 0.0 if (param.ndim <= 1 or any(s in low for s in no_decay_substrings) or "embed_tokens" in low) else float(weight_decay)
        groups.setdefault((lr, wd), []).append(param)

    return [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]
