"""CPU ONNX Runtime runner for Herb encoders paired with FP32 HybridSetAttentionHead."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .heads import HybridSetAttentionHead

_QT_TO_ID: dict[str, int] = {"choice": 0, "score": 1, "noul": 2}
_DEFAULT_ONNX_CANDIDATES: tuple[str, ...] = (
    "herb_backbone_int8.onnx",
    "onnx/herb_backbone_int8.onnx",
    "herb_backbone_int4.onnx",
    "onnx/herb_backbone_int4.onnx",
    "herb_backbone_fp32.onnx",
    "onnx/herb_backbone_fp32.onnx",
    "model.onnx",
)


def _render_value(value: Any) -> str:
    """Matches lean-start formatting: empty for None, raw str passthrough, or compact sorted JSON."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _parsed_state(state: Any, *, parse_json_state: bool = True) -> Any:
    """Safely parses serialized JSON strings before compact canonical rendering."""
    if state is None:
        return ""
    if parse_json_state and isinstance(state, str):
        stripped = state.strip()
        if stripped.startswith(("{", "[", '"')):
            try:
                return json.loads(stripped)
            except (json.JSONDecodeError, ValueError, TypeError, RecursionError):
                return state
    return state


def _option_orders(n: int, k: int) -> list[list[int]]:
    """Returns up to `k` distinct canonical option orders (max 4)."""
    given = list(range(n))
    rotated = given[n // 2 :] + given[: n // 2]
    out: list[list[int]] = []
    for perm in (given, given[::-1], rotated, rotated[::-1])[: max(1, int(k))]:
        if perm not in out:
            out.append(perm)
    return out


def _resolve_onnx_file(model_dir: Path, onnx_path: str | Path | None) -> Path:
    if onnx_path is not None:
        cand = Path(onnx_path).expanduser()
        if not cand.is_absolute() and not cand.is_file():
            cand = model_dir / cand
        if not cand.is_file():
            raise FileNotFoundError(f"ONNX backbone file not found: {cand}")
        return cand
    for rel in _DEFAULT_ONNX_CANDIDATES:
        cand = model_dir / rel
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Could not find exported ONNX backbone in {model_dir}; pass `onnx_path=...`."
    )


def _load_head_and_config(model_dir: Path) -> tuple[HybridSetAttentionHead, dict[str, Any], dict[str, Any]]:
    cfg_path = model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    jh_cfg_path = model_dir / "joint_head_config.json"
    jh_cfg = json.loads(jh_cfg_path.read_text(encoding="utf-8")) if jh_cfg_path.is_file() else {}
    dc_path = model_dir / "decision_config.json"
    dc = json.loads(dc_path.read_text(encoding="utf-8")) if dc_path.is_file() else {}

    jh_kind = str(jh_cfg.get("kind", "hybrid_sab"))
    if jh_kind != "hybrid_sab":
        raise ValueError(f"HerbOnnxCPU only supports 'hybrid_sab' heads; joint_head_config kind={jh_kind!r}")
    if dc.get("head_type") is not None and str(dc["head_type"]) != "hybrid_sab":
        raise ValueError(f"HerbOnnxCPU only supports head_type='hybrid_sab'; got {dc['head_type']!r}")

    use_scalar_mix = bool(jh_cfg.get("use_scalar_mix", dc.get("use_scalar_mix", True)))
    if "use_scalar_mix" in jh_cfg and "use_scalar_mix" in dc and bool(jh_cfg["use_scalar_mix"]) != bool(dc["use_scalar_mix"]):
        raise ValueError(
            f"Checkpoint mismatch: joint_head_config.use_scalar_mix={jh_cfg['use_scalar_mix']} "
            f"!= decision_config.use_scalar_mix={dc['use_scalar_mix']}"
        )
    scalar_mix_stride = int(jh_cfg.get("scalar_mix_stride", dc.get("scalar_mix_stride", 2)))
    if "scalar_mix_stride" in jh_cfg and "scalar_mix_stride" in dc and int(jh_cfg["scalar_mix_stride"]) != int(dc["scalar_mix_stride"]):
        raise ValueError(
            f"Checkpoint mismatch: joint_head_config.scalar_mix_stride={jh_cfg['scalar_mix_stride']} "
            f"!= decision_config.scalar_mix_stride={dc['scalar_mix_stride']}"
        )

    head = HybridSetAttentionHead(
        hidden_size=int(jh_cfg.get("hidden_size", cfg.get("hidden_size", 768))),
        num_layers=int(jh_cfg.get("num_layers", cfg.get("num_hidden_layers", 24))),
        width=int(jh_cfg.get("width", dc.get("head_width", 384))),
        sab_heads=int(jh_cfg.get("sab_heads", dc.get("sab_heads", 6))),
        sab_ffn=int(jh_cfg.get("sab_ffn", dc.get("sab_ffn", 768))),
        scalar_mix_stride=scalar_mix_stride,
        use_scalar_mix=use_scalar_mix,
        per_type_scalar_mix=bool(jh_cfg.get("per_type_scalar_mix", dc.get("per_type_scalar_mix", True))),
    )
    explicit_indices = dc.get("scalar_mix_layer_indices") or jh_cfg.get("scalar_mix_layer_indices")
    if explicit_indices is not None and head.scalar_mix is not None:
        exp_tuple = tuple(int(i) for i in explicit_indices)
        if exp_tuple != tuple(head.scalar_mix.selected_indices):
            raise ValueError(
                f"HerbOnnxCPU does not support custom scalar_mix_layer_indices={list(exp_tuple)} "
                f"differing from stride-selected {list(head.scalar_mix.selected_indices)}."
            )

    jh_safe = model_dir / "joint_head.safetensors"
    jh_pt = model_dir / "decision_head.pt"
    if jh_safe.is_file():
        from safetensors.torch import load_file

        sd = load_file(str(jh_safe), device="cpu")
    elif jh_pt.is_file():
        sd = torch.load(str(jh_pt), map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(
            f"Could not find `joint_head.safetensors` or `decision_head.pt` in {model_dir}"
        )
    head.load_state_dict(sd, strict=True)
    head.float().eval()
    for p in head.parameters():
        p.requires_grad_(False)

    return head, cfg, dc


class HerbOnnxCPU:
    """Drop-in CPU ONNX Runtime runner preserving FP32 HybridSetAttentionHead and calibration."""

    def __init__(
        self,
        *,
        session: Any,
        head: HybridSetAttentionHead,
        tokenizer: Any,
        config: Mapping[str, Any] | None = None,
        decision_config: Mapping[str, Any] | None = None,
        max_seq_len: int | None = None,
        max_position_window: int | None = None,
        on_overflow: Literal["truncate", "error"] = "truncate",
        warn_on_truncate: bool = True,
        parse_json_state: bool = True,
    ) -> None:
        self.session = session
        self.head = head.float().eval()
        self.tokenizer = tokenizer
        self.config = dict(config or {})
        self.decision_config = dict(decision_config or {})

        dc = self.decision_config
        self.render_format = str(dc.get("render_format", "lean_start"))
        if self.render_format != "lean_start":
            raise ValueError(
                f"HerbOnnxCPU only supports render_format='lean_start'; checkpoint specifies {self.render_format!r}."
            )
        self.layout = str(dc.get("layout", "state_first"))
        if self.layout != "state_first":
            raise ValueError(
                f"HerbOnnxCPU only supports layout='state_first'; checkpoint specifies {self.layout!r}."
            )
        if bool(dc.get("noul_mask_verbalizer", False)):
            raise ValueError(
                "HerbOnnxCPU does not support checkpoints with noul_mask_verbalizer=True (learned verify MLM residual)."
            )
        if dc.get("head_type") is not None and str(dc["head_type"]) != "hybrid_sab":
            raise ValueError(
                f"HerbOnnxCPU only supports head_type='hybrid_sab'; checkpoint specifies {dc['head_type']!r}."
            )
        seq_mode = str(dc.get("sequence", "sequential"))
        if seq_mode != "sequential":
            raise ValueError(
                f"HerbOnnxCPU runs flat 2D attention masks (sequence='sequential'); checkpoint specifies {seq_mode!r}."
            )

        self.max_seq_len = int(max_seq_len if max_seq_len is not None else dc.get("max_seq_len", 16384))
        self.max_position_window = int(
            max_position_window if max_position_window is not None else dc.get("max_position_window", 32768)
        )
        self.on_overflow = on_overflow
        self.warn_on_truncate = bool(warn_on_truncate)
        self.parse_json_state = bool(parse_json_state)
        self.pad_multiple = 1

        cal_a = dc.get("cal_a") or [0.0, 0.0, 0.0]
        cal_b = dc.get("cal_b") or [0.0, 0.0, 0.0]
        self._cal_a_list = [float(x) for x in cal_a]
        self._cal_b_list = [float(x) for x in cal_b]

        self._input_names = [inp.name for inp in self.session.get_inputs()]
        session_outputs = list(self.session.get_outputs())
        self._output_names = [out.name for out in session_outputs]
        scalar_mix = getattr(self.head, "scalar_mix", None)
        if scalar_mix is not None:
            self._selected_indices = tuple(sorted(scalar_mix.selected_indices))
        else:
            n_layers = int(self.config.get("num_hidden_layers", 24))
            self._selected_indices = (n_layers - 1,)

        self._validate_onnx_outputs(session_outputs, scalar_mix)

    def _validate_onnx_outputs(self, session_outputs: Sequence[Any], scalar_mix: Any) -> None:
        """Validates at load time that the selected ONNX graph exposes the exact hidden taps required."""
        by_name = {out.name: out for out in session_outputs}
        if scalar_mix is not None:
            tap_out = by_name.get("stacked_taps")
            if tap_out is None and len(session_outputs) == 1:
                shp = getattr(session_outputs[0], "shape", None)
                if shp is not None and len(shp) == 4:
                    tap_out = session_outputs[0]
            if tap_out is None:
                raise ValueError(
                    f"Scalar-mix checkpoint requires 4D 'stacked_taps' over {len(self._selected_indices)} layers "
                    f"{list(self._selected_indices)}, but ONNX graph outputs are {self._output_names}."
                )
            shp = getattr(tap_out, "shape", None)
            if shp is not None:
                if len(shp) != 4:
                    raise ValueError(
                        f"ONNX output {tap_out.name!r} must be rank-4 [num_taps, batch, seq, hidden], got shape {shp!r}."
                    )
                if isinstance(shp[0], int) and int(shp[0]) != len(self._selected_indices):
                    raise ValueError(
                        f"ONNX output {tap_out.name!r} provides {shp[0]} layer taps, "
                        f"but scalar_mix requires {len(self._selected_indices)} ({list(self._selected_indices)})."
                    )
                if isinstance(shp[3], int) and int(shp[3]) != int(self.head.hidden_size):
                    raise ValueError(
                        f"ONNX output {tap_out.name!r} hidden size {shp[3]} != head hidden_size {self.head.hidden_size}."
                    )
        else:
            has_valid = (
                "last_hidden_state" in by_name
                or "stacked_taps" in by_name
                or (
                    len(session_outputs) == 1
                    and getattr(session_outputs[0], "shape", None) is not None
                    and len(session_outputs[0].shape) in (3, 4)
                )
            )
            if not has_valid:
                raise ValueError(
                    f"ONNX graph outputs {self._output_names} do not provide 'last_hidden_state' or 3D/4D hidden states."
                )

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        onnx_path: str | Path | None = None,
        intra_op_num_threads: int | None = None,
        inter_op_num_threads: int | None = 1,
        providers: Sequence[str] | None = None,
        tokenizer: Any = None,
        **kwargs: Any,
    ) -> "HerbOnnxCPU":
        """Loads an exported backbone `.onnx` model with CPUExecutionProvider + FP32 head."""
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for HerbOnnxCPU (`pip install onnxruntime`)."
            ) from exc

        root = Path(model_dir).expanduser()
        onnx_file = _resolve_onnx_file(root, onnx_path)
        head, cfg, dc = _load_head_and_config(root)

        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(root), trust_remote_code=True)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_num_threads is not None and int(intra_op_num_threads) > 0:
            opts.intra_op_num_threads = int(intra_op_num_threads)
        if inter_op_num_threads is not None and int(inter_op_num_threads) > 0:
            opts.inter_op_num_threads = int(inter_op_num_threads)

        prov_list = list(providers) if providers is not None else ["CPUExecutionProvider"]
        session = ort.InferenceSession(str(onnx_file), sess_options=opts, providers=prov_list)
        return cls(
            session=session,
            head=head,
            tokenizer=tokenizer,
            config=cfg,
            decision_config=dc,
            **kwargs,
        )

    def _separator_id(self, tok: Any) -> int | None:
        if getattr(tok, "sep_token_id", None) is not None:
            return int(tok.sep_token_id)
        nl = tok.encode("\n", add_special_tokens=False)
        if len(nl) == 1:
            return int(nl[0])
        return None

    def _get_tokenizer(self, tokenizer: Any = None) -> Any:
        tok = tokenizer if tokenizer is not None else self.tokenizer
        if tok is None:
            raise ValueError("No tokenizer attached; pass `tokenizer=...`.")
        return tok

    def _tokenize_state(
        self,
        state: Any,
        *,
        tokenizer: Any = None,
        parse_json_state: bool | None = None,
    ) -> list[int]:
        tok = self._get_tokenizer(tokenizer)
        use_json = self.parse_json_state if parse_json_state is None else bool(parse_json_state)
        parsed = _parsed_state(state, parse_json_state=use_json)
        return list(tok.encode(_render_value(parsed), add_special_tokens=False))

    def _tokenize_question_and_options(
        self,
        question: Any,
        option_pairs: Sequence[tuple[str, Any]],
        *,
        tokenizer: Any = None,
    ) -> tuple[list[int], list[list[int]]]:
        tok = self._get_tokenizer(tokenizer)
        q_ids = list(tok.encode(_render_value(question), add_special_tokens=False))
        o_ids: list[list[int]] = []
        for opt_id, desc in option_pairs:
            semantics: dict[str, Any] = {"option_id": str(opt_id)}
            if desc is not None:
                semantics["description"] = desc
            o_ids.append(list(tok.encode(_render_value(semantics), add_special_tokens=False)))
        return q_ids, o_ids

    def _assemble_sequence(
        self,
        raw_state_ids: Sequence[int],
        q_ids: Sequence[int],
        o_ids: Sequence[Sequence[int]],
        *,
        tokenizer: Any = None,
        max_seq_len: int | None = None,
        on_overflow: Literal["truncate", "error"] | None = None,
        warn_on_truncate: bool | None = None,
    ) -> tuple[list[int], tuple[int, int], list[tuple[int, int]], int, bool, int]:
        tok = self._get_tokenizer(tokenizer)
        seq_limit = int(max_seq_len if max_seq_len is not None else self.max_seq_len)
        overflow_mode = self.on_overflow if on_overflow is None else str(on_overflow)
        emit_warn = self.warn_on_truncate if warn_on_truncate is None else bool(warn_on_truncate)

        bos_id = getattr(tok, "bos_token_id", None)
        bos_ids = [int(bos_id)] if bos_id is not None else []
        sep_id = self._separator_id(tok)
        sep = [sep_id] if sep_id is not None else []

        qo_len = len(sep) + len(q_ids) + sum(len(sep) + len(oi) for oi in o_ids)
        room = seq_limit - len(bos_ids) - qo_len
        if room < 0:
            raise ValueError(
                f"Question + options ({len(bos_ids) + qo_len} tokens) exceed max_seq_len={seq_limit}."
            )

        n_state = len(raw_state_ids)
        truncated = n_state > room
        dropped = max(0, n_state - room)
        if truncated:
            if overflow_mode == "error":
                raise ValueError(
                    f"Input ({len(bos_ids) + n_state + qo_len} tokens) exceeds max_seq_len={seq_limit} "
                    f"with on_overflow='error'."
                )
            if emit_warn:
                warnings.warn(
                    f"HerbOnnxCPU truncated {dropped} trailing state tokens to fit max_seq_len={seq_limit}.",
                    UserWarning,
                    stacklevel=3,
                )
            trimmed_state = raw_state_ids[:room]
        else:
            trimmed_state = raw_state_ids

        input_ids: list[int] = list(bos_ids)
        input_ids.extend(trimmed_state)
        q_start = len(input_ids) + len(sep)
        input_ids.extend(sep)
        input_ids.extend(q_ids)
        q_span = (q_start, len(input_ids))

        o_spans: list[tuple[int, int]] = []
        for oi in o_ids:
            o_start = len(input_ids) + len(sep)
            input_ids.extend(sep)
            input_ids.extend(oi)
            o_spans.append((o_start, len(input_ids)))

        unpadded_len = len(input_ids)
        pad_id = int(getattr(tok, "pad_token_id", None) or self.config.get("pad_token_id", 0) or 0)
        if self.pad_multiple > 1 and unpadded_len % self.pad_multiple != 0:
            pad_len = self.pad_multiple - (unpadded_len % self.pad_multiple)
            if unpadded_len + pad_len <= seq_limit:
                input_ids.extend([pad_id] * pad_len)

        return input_ids, q_span, o_spans, unpadded_len, truncated, dropped

    def _apply_calibrator(self, logits: torch.Tensor, q_type_id: int, num_opts: int) -> torch.Tensor:
        a = self._cal_a_list[q_type_id]
        b = self._cal_b_list[q_type_id]
        if abs(a) <= 1e-9 and abs(b) <= 1e-9:
            return logits
        log_k_ratio = math.log(max(2.0, float(num_opts)) / 2.0)
        log_t = max(-2.5, min(2.5, a + b * log_k_ratio))
        temp = math.exp(log_t)
        return logits / temp

    def encode(
        self,
        input_ids: np.ndarray | torch.Tensor,
        attention_mask: np.ndarray | torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Runs ONNX Runtime backbone forward pass and returns torch tensors."""
        ids_np = np.asarray(input_ids.cpu() if isinstance(input_ids, torch.Tensor) else input_ids, dtype=np.int64)
        if attention_mask is None:
            mask_np = np.ones(ids_np.shape, dtype=np.bool_)
        else:
            raw_m = attention_mask.cpu() if isinstance(attention_mask, torch.Tensor) else attention_mask
            mask_np = np.asarray(raw_m, dtype=np.bool_)

        feed: dict[str, np.ndarray] = {"input_ids": ids_np}
        if "attention_mask" in self._input_names:
            inp_info = next(i for i in self.session.get_inputs() if i.name == "attention_mask")
            if "int" in str(inp_info.type):
                feed["attention_mask"] = mask_np.astype(np.int64)
            else:
                feed["attention_mask"] = mask_np

        outs = self.session.run(self._output_names, feed)
        out_map = {name: torch.from_numpy(np.array(arr, copy=False)).float() for name, arr in zip(self._output_names, outs)}
        if "stacked_taps" in out_map:
            taps = out_map["stacked_taps"]
            out_map["last_hidden_state"] = taps[-1]
        elif len(outs) == 1 and outs[0].ndim == 4:
            taps = out_map[self._output_names[0]]
            out_map["stacked_taps"] = taps
            out_map["last_hidden_state"] = taps[-1]
        return out_map

    def _score_spans_batch(
        self,
        items: Sequence[tuple[Sequence[int], int, tuple[int, int], Sequence[tuple[int, int]], int]],
        *,
        calibrate: bool = True,
    ) -> list[torch.Tensor]:
        if not items:
            return []
        pad_id = int(getattr(self.tokenizer, "pad_token_id", None) or self.config.get("pad_token_id", 0) or 0)
        batch_sz = len(items)
        max_len = max(1, max(len(it[0]) for it in items))

        input_rows: list[list[int]] = []
        attn_rows: list[list[bool]] = []
        for ids, u_len, _, _, _ in items:
            row = list(ids)
            if len(row) < max_len:
                row.extend([pad_id] * (max_len - len(row)))
            input_rows.append(row)
            attn_rows.append(([True] * u_len) + ([False] * (max_len - u_len)))

        enc_out = self.encode(np.asarray(input_rows, dtype=np.int64), np.asarray(attn_rows, dtype=np.bool_))
        scalar_mix = getattr(self.head, "scalar_mix", None)
        if scalar_mix is not None:
            if "stacked_taps" not in enc_out:
                raise ValueError(
                    f"Scalar-mix checkpoint requires 'stacked_taps' output, got keys {sorted(enc_out.keys())}."
                )
            taps = enc_out["stacked_taps"]
            if taps.ndim != 4 or int(taps.shape[0]) != len(self._selected_indices):
                raise ValueError(
                    f"ONNX 'stacked_taps' shape {tuple(taps.shape)} does not match "
                    f"required {len(self._selected_indices)} scalar_mix taps ({list(self._selected_indices)})."
                )
            captured = {idx: taps[pos] for pos, idx in enumerate(self._selected_indices)}
            qt_tensor = torch.tensor([it[4] for it in items], dtype=torch.long)
            hidden_batch = (
                scalar_mix(captured, q_types=qt_tensor).float()
                if getattr(scalar_mix, "per_type", False)
                else scalar_mix(captured).float()
            )
        else:
            if "last_hidden_state" in enc_out:
                hidden_batch = enc_out["last_hidden_state"].float()
            elif len(enc_out) == 1:
                sole = next(iter(enc_out.values())).float()
                hidden_batch = sole[-1] if sole.ndim == 4 else sole
            else:
                raise ValueError(
                    f"ONNX graph did not return 'last_hidden_state'; got keys {sorted(enc_out.keys())}."
                )

        with torch.inference_mode():
            q_vecs_list: list[torch.Tensor] = []
            o_vecs_list: list[torch.Tensor] = []
            k_list: list[int] = []
            qt_list_i: list[int] = []
            for b_idx, (_, _, q_span, o_spans, q_type_id) in enumerate(items):
                hb = hidden_batch[b_idx]
                q_vecs_list.append(self.head.span_pool.pool_spans(hb, [q_span], role="question")[0])
                o_vecs_list.append(self.head.span_pool.pool_spans(hb, o_spans, role="option"))
                k_list.append(len(o_spans))
                qt_list_i.append(int(q_type_id))

            max_k = max(k_list)
            q_vecs = torch.stack(q_vecs_list, dim=0)
            o_vecs = torch.zeros((batch_sz, max_k, self.head.hidden_size), dtype=torch.float32)
            opt_mask = torch.zeros((batch_sz, max_k), dtype=torch.bool)
            for b_idx, (ov, k_i) in enumerate(zip(o_vecs_list, k_list)):
                if k_i > 0:
                    o_vecs[b_idx, :k_i] = ov
                    opt_mask[b_idx, :k_i] = True

            logits_batch = self.head.score_pooled(
                q_vecs,
                o_vecs,
                opt_mask,
                torch.tensor(qt_list_i, dtype=torch.long),
                torch.tensor(k_list, dtype=torch.long),
            )

        out: list[torch.Tensor] = []
        for b_idx, (k_i, qt_i) in enumerate(zip(k_list, qt_list_i)):
            row_logits = logits_batch[b_idx, :k_i]
            if calibrate:
                row_logits = self._apply_calibrator(row_logits, q_type_id=qt_i, num_opts=k_i)
            out.append(row_logits)
        return out

    def _prepare_question_spec(
        self,
        raw_state_ids: Sequence[int],
        *,
        question: Any,
        options: Sequence[Any] | Mapping[Any, Any] | None = None,
        levels: Sequence[Any] | Mapping[Any, Any] | None = None,
        kind: str | None = None,
        orders: int = 1,
        tokenizer: Any = None,
        max_seq_len: int | None = None,
        on_overflow: Literal["truncate", "error"] | None = None,
        warn_on_truncate: bool | None = None,
    ) -> tuple[str, dict[str, Any], list[tuple[Sequence[int], int, tuple[int, int], Sequence[tuple[int, int]], int]]]:
        inferred = kind or ("score" if levels is not None else ("choice" if options is not None else "noul"))

        if inferred == "choice":
            if options is None:
                raise ValueError("`options` is required when kind='choice'.")
            if isinstance(options, Mapping):
                orig_keys = [str(k) for k in options.keys()]
                sorted_pairs = sorted((str(k), v) for k, v in options.items())
            else:
                opts_seq = [str(x) for x in options]
                if not opts_seq:
                    raise ValueError("`options` must be non-empty.")
                orig_keys = opts_seq
                sorted_pairs = sorted((k, k) for k in opts_seq)

            q_ids, base_o_ids = self._tokenize_question_and_options(question, sorted_pairs, tokenizer=tokenizer)
            perms = _option_orders(len(sorted_pairs), orders) if len(sorted_pairs) >= 2 else [list(range(len(sorted_pairs)))]
            passes, perm_key_lists = [], []
            max_u_len, any_trunc, max_dropped = 0, False, 0
            for perm in perms:
                perm_key_lists.append([sorted_pairs[j][0] for j in perm])
                ids, q_span, o_spans, u_len, trunc, dropped = self._assemble_sequence(
                    raw_state_ids,
                    q_ids,
                    [base_o_ids[j] for j in perm],
                    tokenizer=tokenizer,
                    max_seq_len=max_seq_len,
                    on_overflow=on_overflow,
                    warn_on_truncate=warn_on_truncate,
                )
                passes.append((ids, u_len, q_span, o_spans, _QT_TO_ID["choice"]))
                max_u_len = max(max_u_len, u_len)
                any_trunc = any_trunc or trunc
                max_dropped = max(max_dropped, dropped)
            return (
                "choice",
                {
                    "orig_keys": orig_keys,
                    "perm_keys": perm_key_lists,
                    "truncated": any_trunc,
                    "dropped_state_tokens": max_dropped,
                    "input_tokens": max_u_len,
                },
                passes,
            )

        if inferred == "score":
            src = levels if levels is not None else options
            if src is None:
                raise ValueError("`levels` (or `options`) is required when kind='score'.")
            pairs = (
                [(str(k), v) for k, v in src.items()]
                if isinstance(src, Mapping)
                else [(str(i), v) for i, v in enumerate(list(src))]
            )
            if not pairs:
                raise ValueError("`levels` must be non-empty.")
            q_ids, o_ids = self._tokenize_question_and_options(question, pairs, tokenizer=tokenizer)
            ids, q_span, o_spans, u_len, trunc, dropped = self._assemble_sequence(
                raw_state_ids,
                q_ids,
                o_ids,
                tokenizer=tokenizer,
                max_seq_len=max_seq_len,
                on_overflow=on_overflow,
                warn_on_truncate=warn_on_truncate,
            )
            return (
                "score",
                {"keys": [k for k, _ in pairs], "truncated": trunc, "dropped_state_tokens": dropped, "input_tokens": u_len},
                [(ids, u_len, q_span, o_spans, _QT_TO_ID["score"])],
            )

        if inferred == "noul":
            desc: dict[str, Any] = {
                "true": "The proposition is true or the answer is yes.",
                "false": "The proposition is false or the answer is no.",
            }
            if isinstance(options, Mapping):
                desc.update({str(k): v for k, v in options.items()})
            pairs = [("true", desc["true"]), ("false", desc["false"])]
            q_ids, o_ids = self._tokenize_question_and_options(question, pairs, tokenizer=tokenizer)
            ids, q_span, o_spans, u_len, trunc, dropped = self._assemble_sequence(
                raw_state_ids,
                q_ids,
                o_ids,
                tokenizer=tokenizer,
                max_seq_len=max_seq_len,
                on_overflow=on_overflow,
                warn_on_truncate=warn_on_truncate,
            )
            return (
                "noul",
                {"truncated": trunc, "dropped_state_tokens": dropped, "input_tokens": u_len},
                [(ids, u_len, q_span, o_spans, _QT_TO_ID["noul"])],
            )

        raise ValueError(f"Unknown decision kind {inferred!r}; expected 'choice', 'score', or 'noul'.")

    def _format_question_result(
        self,
        inferred: str,
        meta: Mapping[str, Any],
        logits_list: Sequence[torch.Tensor],
    ) -> dict[str, Any]:
        if inferred == "choice":
            orig_keys: list[str] = meta["orig_keys"]
            prob_runs = [
                {p_keys[j]: float(probs[j]) for j in range(len(p_keys))}
                for p_keys, logits in zip(meta["perm_keys"], logits_list)
                for probs in (F.softmax(logits.float(), dim=-1).tolist(),)
            ]
            if len(prob_runs) == 1:
                final_probs = {k: float(prob_runs[0][k]) for k in orig_keys}
            else:
                avg = {k: sum(run[k] for run in prob_runs) / len(prob_runs) for k in orig_keys}
                tot = sum(avg.values())
                final_probs = {k: v / tot for k, v in avg.items()} if tot > 0 else {k: float(prob_runs[0][k]) for k in orig_keys}
            return {
                "type": "choice",
                "choice": max(final_probs, key=lambda k: final_probs[k]),
                "probabilities": final_probs,
                "truncated": bool(meta["truncated"]),
                "dropped_state_tokens": int(meta["dropped_state_tokens"]),
                "input_tokens": int(meta["input_tokens"]),
            }

        if inferred == "noul":
            probs = F.softmax(logits_list[0].float(), dim=-1).tolist()
            p_t, p_f = float(probs[0]), float(probs[1])
            return {
                "type": "noul",
                "value": p_t >= p_f,
                "probabilities": {"true": p_t, "false": p_f},
                "truncated": bool(meta["truncated"]),
                "dropped_state_tokens": int(meta["dropped_state_tokens"]),
                "input_tokens": int(meta["input_tokens"]),
            }

        keys: list[str] = meta["keys"]
        probs = F.softmax(logits_list[0].float(), dim=-1).tolist()
        prob_map = {keys[i]: float(probs[i]) for i in range(len(keys))}
        best_idx = max(range(len(keys)), key=lambda i: probs[i])
        try:
            expected = sum(float(k) * float(p) for k, p in prob_map.items())
        except ValueError:
            expected = sum(float(i) * float(probs[i]) for i in range(len(probs)))
        return {
            "type": "score",
            "score": keys[best_idx],
            "expected": expected,
            "probabilities": prob_map,
            "truncated": bool(meta["truncated"]),
            "dropped_state_tokens": int(meta["dropped_state_tokens"]),
            "input_tokens": int(meta["input_tokens"]),
        }

    def _run_chunked_passes(
        self,
        passes: Sequence[tuple[Sequence[int], int, tuple[int, int], Sequence[tuple[int, int]], int]],
        *,
        batch_size: int = 32,
        max_batch_tokens: int = 32768,
        calibrate: bool = True,
    ) -> list[torch.Tensor]:
        n = len(passes)
        if n == 0:
            return []
        if n == 1:
            return self._score_spans_batch(passes, calibrate=calibrate)

        indexed = sorted(range(n), key=lambda idx: len(passes[idx][0]))
        results: list[torch.Tensor | None] = [None] * n
        pos = 0
        max_b = max(1, int(batch_size))
        max_toks = max(1, int(max_batch_tokens))
        while pos < n:
            chunk_indices: list[int] = []
            cur_max_len = 0
            while pos < n and len(chunk_indices) < max_b:
                orig_idx = indexed[pos]
                cand_len = len(passes[orig_idx][0])
                next_max_len = max(cur_max_len, cand_len)
                if chunk_indices and next_max_len * (len(chunk_indices) + 1) > max_toks:
                    break
                chunk_indices.append(orig_idx)
                cur_max_len = next_max_len
                pos += 1
            for orig_idx, lg in zip(chunk_indices, self._score_spans_batch([passes[i] for i in chunk_indices], calibrate=calibrate)):
                results[orig_idx] = lg
        return [r for r in results if r is not None]

    def choose(
        self,
        state: Any,
        question: Any,
        options: Sequence[Any] | Mapping[Any, Any],
        *,
        orders: int = 1,
        tokenizer: Any = None,
        max_seq_len: int | None = None,
        on_overflow: Literal["truncate", "error"] | None = None,
        warn_on_truncate: bool | None = None,
        parse_json_state: bool | None = None,
        calibrate: bool = True,
    ) -> dict[str, Any]:
        raw_state_ids = self._tokenize_state(state, tokenizer=tokenizer, parse_json_state=parse_json_state)
        inferred, meta, passes = self._prepare_question_spec(
            raw_state_ids,
            question=question,
            options=options,
            kind="choice",
            orders=orders,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            on_overflow=on_overflow,
            warn_on_truncate=warn_on_truncate,
        )
        return self._format_question_result(inferred, meta, self._score_spans_batch(passes, calibrate=calibrate))

    def verify(
        self,
        state: Any,
        question: Any,
        *,
        criteria: Mapping[str, Any] | None = None,
        tokenizer: Any = None,
        max_seq_len: int | None = None,
        on_overflow: Literal["truncate", "error"] | None = None,
        warn_on_truncate: bool | None = None,
        parse_json_state: bool | None = None,
        calibrate: bool = True,
    ) -> dict[str, Any]:
        raw_state_ids = self._tokenize_state(state, tokenizer=tokenizer, parse_json_state=parse_json_state)
        inferred, meta, passes = self._prepare_question_spec(
            raw_state_ids,
            question=question,
            options=criteria,
            kind="noul",
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            on_overflow=on_overflow,
            warn_on_truncate=warn_on_truncate,
        )
        return self._format_question_result(inferred, meta, self._score_spans_batch(passes, calibrate=calibrate))

    def score(
        self,
        state: Any,
        question: Any,
        levels: Sequence[Any] | Mapping[Any, Any],
        *,
        tokenizer: Any = None,
        max_seq_len: int | None = None,
        on_overflow: Literal["truncate", "error"] | None = None,
        warn_on_truncate: bool | None = None,
        parse_json_state: bool | None = None,
        calibrate: bool = True,
    ) -> dict[str, Any]:
        raw_state_ids = self._tokenize_state(state, tokenizer=tokenizer, parse_json_state=parse_json_state)
        inferred, meta, passes = self._prepare_question_spec(
            raw_state_ids,
            question=question,
            levels=levels,
            kind="score",
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            on_overflow=on_overflow,
            warn_on_truncate=warn_on_truncate,
        )
        return self._format_question_result(inferred, meta, self._score_spans_batch(passes, calibrate=calibrate))

    def decide(
        self,
        state: Any,
        question: Any,
        *,
        options: Sequence[Any] | Mapping[Any, Any] | None = None,
        levels: Sequence[Any] | Mapping[Any, Any] | None = None,
        kind: str | None = None,
        orders: int = 1,
        tokenizer: Any = None,
        max_seq_len: int | None = None,
        on_overflow: Literal["truncate", "error"] | None = None,
        warn_on_truncate: bool | None = None,
        parse_json_state: bool | None = None,
        calibrate: bool = True,
    ) -> dict[str, Any]:
        raw_state_ids = self._tokenize_state(state, tokenizer=tokenizer, parse_json_state=parse_json_state)
        inferred, meta, passes = self._prepare_question_spec(
            raw_state_ids,
            question=question,
            options=options,
            levels=levels,
            kind=kind,
            orders=orders,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            on_overflow=on_overflow,
            warn_on_truncate=warn_on_truncate,
        )
        return self._format_question_result(inferred, meta, self._score_spans_batch(passes, calibrate=calibrate))

    def decide_batch(
        self,
        requests: Sequence[Mapping[str, Any]],
        *,
        orders: int = 1,
        batch_size: int = 32,
        max_batch_tokens: int = 32768,
        tokenizer: Any = None,
        max_seq_len: int | None = None,
        on_overflow: Literal["truncate", "error"] | None = None,
        warn_on_truncate: bool | None = None,
        parse_json_state: bool | None = None,
        calibrate: bool = True,
    ) -> list[dict[str, Any]]:
        if not requests:
            return []
        prepared: list[tuple[str, dict[str, Any], int, int]] = []
        all_passes = []
        for req in requests:
            raw_state_ids = self._tokenize_state(
                req.get("state"),
                tokenizer=tokenizer,
                parse_json_state=req.get("parse_json_state", parse_json_state),
            )
            inferred, meta, q_passes = self._prepare_question_spec(
                raw_state_ids,
                question=req.get("question", req.get("instructions")),
                options=req.get("options", req.get("criteria")),
                levels=req.get("levels"),
                kind=req.get("kind", req.get("type")),
                orders=int(req.get("orders", orders)),
                tokenizer=tokenizer,
                max_seq_len=req.get("max_seq_len", max_seq_len),
                on_overflow=req.get("on_overflow", on_overflow),
                warn_on_truncate=req.get("warn_on_truncate", warn_on_truncate),
            )
            start = len(all_passes)
            all_passes.extend(q_passes)
            prepared.append((inferred, meta, start, len(all_passes)))

        all_logits = self._run_chunked_passes(
            all_passes,
            batch_size=batch_size,
            max_batch_tokens=max_batch_tokens,
            calibrate=calibrate,
        )
        return [
            self._format_question_result(inferred, meta, all_logits[s:e])
            for inferred, meta, s, e in prepared
        ]


__all__ = ["HerbOnnxCPU"]
