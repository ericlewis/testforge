"""MOBIUS-inspired Shared-State Multi-Question Prefix-Tree runner for `HerbV2`/`Herb-R`.

Encodes the shared state ONCE inside a single `HerbFoundationModel` forward pass
while packing all `M` questions and their options as isolated Prefix-Tree branches
sharing logical RoPE offsets:
  - `state -> state` only (`0.0` cross-question leakage when `max_listed=0`)
  - `question_i -> state + question_i`
  - `option_(i,k) -> state + question_i + option_(i,k)` (0 sibling leakage -> permutation invariant)
  - Optional lightweight `question_list` prefix header (`max_listed=64`, `beyond="none"`)
    prepended to state when `2 <= M <= max_listed`.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from testforge.modeling.herb_v2_dual_encoder import (
    DEFAULT_MARKER_IDS,
    normalize_question_options,
    render_option_text,
    render_text,
)
from testforge.modeling.sequence import (
    PackedTreeSequence,
    build_dense_tree_mask_np,
    build_prefix_tree_sequence,
    format_question_list_header,
)

_QTYPE_TO_ID: dict[str, int] = {"choice": 0, "noul": 1, "score": 2}


class SharedStateTreeRunner:
    """Single-encoder-pass multi-question scorer over `HerbV2DualEncoder` / `HerbRRecurrentEncoder`."""

    def __init__(self, model: torch.nn.Module, *, max_listed: int = 0, pad_multiple: int = 1) -> None:
        self.model = model
        self.max_listed = int(max_listed)
        self.pad_multiple = int(pad_multiple)
        self.marker_ids: dict[str, int] = dict(getattr(model, "marker_ids", DEFAULT_MARKER_IDS))

    def _local_window_radius(self) -> int | None:
        windows = getattr(getattr(self.model, "cfg", None), "attention_windows", None) or []
        non_none = [int(w) for w in windows if w is not None]
        return min(non_none) if non_none else None

    def pack_request(
        self,
        tok: Any,
        state: Any,
        questions: Mapping[str, Mapping[str, Any]],
        *,
        max_seq_len: int = 32768,
        max_listed: int | None = None,
    ) -> dict[str, Any]:
        """Build a `state_first` `PackedTreeSequence` and per-question metadata."""
        if not questions:
            raise ValueError("questions must be non-empty")

        def _ids(s: str) -> list[int]:
            return tok(s, add_special_tokens=False)["input_ids"] if s else []

        eff_max_listed = self.max_listed if max_listed is None else int(max_listed)
        q_keys = list(questions.keys())
        q_types: list[str] = []
        opt_names: list[list[str]] = []
        q_ids_list: list[list[int]] = []
        opt_ids_nested: list[list[list[int]]] = []
        header_questions: list[str] = []

        q_marker = int(self.marker_ids["[Q]"])
        o_marker = int(self.marker_ids["[O]"])
        bos_id = int(getattr(tok, "bos_token_id", 0) or 0)
        pad_id = int(getattr(tok, "pad_token_id", 0) or 0)

        for qk in q_keys:
            qtype, instr, opts = normalize_question_options(questions[qk])
            q_types.append(qtype)
            header_questions.append(instr or qk)
            q_ids_list.append([q_marker] + _ids(instr))
            names_i: list[str] = []
            o_ids_i: list[list[int]] = []
            for name, desc in opts.items():
                names_i.append(name)
                o_ids_i.append([o_marker] + _ids(render_option_text(name, desc)))
            opt_names.append(names_i)
            opt_ids_nested.append(o_ids_i)

        header = format_question_list_header(header_questions, max_listed=eff_max_listed)
        state_text = render_text(state)
        state_prefix = [int(self.marker_ids["[SEG_user]"])]
        state_ids = _ids(header) + state_prefix + _ids(state_text)

        seq: PackedTreeSequence = build_prefix_tree_sequence(
            state_ids,
            q_ids_list,
            opt_ids_nested,
            max_seq_len=int(max_seq_len),
            pad_token_id=pad_id,
            pad_multiple=self.pad_multiple,
            bos_token_id=bos_id,
            sep_token_id=None,
            layout="state_first",
        )
        # Shared state span is every contiguous STATE token at the front of `state_first`.
        state_len = int(np.sum(seq.block_kind == 1))
        pool_bounds = (0, max(1, state_len))
        return {
            "seq": seq,
            "q_keys": q_keys,
            "q_types": q_types,
            "opt_names": opt_names,
            "pool_bounds": pool_bounds,
            "header_used": bool(header),
            "state_tokens": state_len,
        }

    def forward_logits(
        self,
        packed: Mapping[str, Any],
        *,
        use_bf16_autocast: bool = False,
    ) -> list[torch.Tensor]:
        """Run one backbone pass and return per-question option logits `[K_i]`."""
        seq: PackedTreeSequence = packed["seq"]
        dev = next(self.model.parameters()).device

        input_ids = torch.from_numpy(seq.input_ids).unsqueeze(0).to(dev)
        pos_ids = torch.from_numpy(seq.logical_pos).unsqueeze(0).to(dev)

        g_mask_np = build_dense_tree_mask_np(
            seq,
            is_causal=False,
            local_window_radius=None,
            allow_state_to_single_q=False,
        )
        g_mask = torch.from_numpy(g_mask_np).unsqueeze(0).unsqueeze(0).to(dev)

        local_win = self._local_window_radius()
        l_mask = None
        if local_win is not None:
            l_mask_np = build_dense_tree_mask_np(
                seq,
                is_causal=False,
                local_window_radius=local_win,
                allow_state_to_single_q=False,
            )
            l_mask = torch.from_numpy(l_mask_np).unsqueeze(0).unsqueeze(0).to(dev)

        use_mix = bool(getattr(self.model, "use_scalar_mix", False) and getattr(self.model, "scalar_mix", None) is not None)
        amp_enabled = bool(use_bf16_autocast and dev.type == "cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            if use_mix:
                enc_out = self.model.encoder(
                    input_ids=input_ids,
                    attention_mask=g_mask,
                    local_attention_mask=l_mask,
                    position_ids=pos_ids,
                    selected_layer_indices=self.model.scalar_mix.selected_indices,
                    output_hidden_states=False,
                )
                h_last = enc_out["last_hidden_state"].float()
                mixed = self.model.scalar_mix(enc_out["layer_taps"], None).float()
                gate_param = getattr(self.model, "scalar_mix_gate", None)
                if gate_param is not None:
                    h_main = h_last
                    h_ev = h_last + torch.tanh(gate_param.float()) * mixed
                else:
                    h_main = mixed
                    h_ev = mixed
            else:
                enc_out = self.model.encoder(
                    input_ids=input_ids,
                    attention_mask=g_mask,
                    local_attention_mask=l_mask,
                    position_ids=pos_ids,
                    output_hidden_states=False,
                )
                h_main = enc_out["last_hidden_state"].float()
                h_ev = h_main

        ps, pe = packed["pool_bounds"]
        pooled = h_main[0, ps:pe, :].mean(dim=0, keepdim=True).float()  # [1, H]
        q_keys: list[str] = packed["q_keys"]
        q_types: list[str] = packed["q_types"]
        n_q = len(q_keys)
        rec_head = getattr(self.model, "recurrent_head", None)
        sc_head = getattr(self.model, "state_cosine_head", None)
        out_logits: list[torch.Tensor] = []

        with torch.amp.autocast("cuda", enabled=False):
            v = F.normalize(self.model.w_p(self.model.norm(pooled)), dim=-1)  # [1, P]
            tau = self.model.log_tau.float().exp().clamp(min=1e-4)

            for qi in range(n_q):
                q_pos = seq.question_spans[qi][0]
                o_pos = [sp[0] for sp in seq.option_spans[qi]]
                op_t = torch.tensor(o_pos, device=dev, dtype=torch.long)

                hq_main = h_main[0, q_pos : q_pos + 1, :].float()  # [1, H]
                ho_flat = h_main[0, op_t, :].float()  # [K, H]
                uq = self.model.w_q(self.model.norm(hq_main))  # [1, P]
                u = F.normalize(self.model.w_o(self.model.norm(ho_flat)) + uq, dim=-1)  # [K, P]
                lg = (u * v).sum(dim=-1) / tau + self.model.cls_mlp(ho_flat).squeeze(-1)

                if sc_head is not None:
                    qt_id = torch.tensor([_QTYPE_TO_ID.get(q_types[qi].lower(), 0)], device=dev, dtype=torch.long)
                    res_mat = sc_head(
                        torch.zeros((1, len(o_pos)), device=dev, dtype=torch.float32),
                        hq_main,
                        ho_flat.unsqueeze(0),
                        pooled,
                        qt_id,
                    )
                    lg = lg + res_mat[0]

                if rec_head is not None:
                    hq_ev = h_ev[0, q_pos : q_pos + 1, :].float()
                    ho_ev = h_ev[0, op_t, :].float().unsqueeze(0)
                    cand_mask = torch.ones((1, len(o_pos)), device=dev, dtype=torch.bool)
                    deltas = rec_head.forward_steps(h_ev, hq_ev, ho_ev, cand_mask, [(ps, pe)])
                    lg = lg + deltas[-1][0]

                out_logits.append(lg)

        return out_logits

    @torch.no_grad()
    def predict(
        self,
        tok: Any,
        state: Any,
        questions: Mapping[str, Mapping[str, Any]],
        *,
        max_seq_len: int = 32768,
        max_listed: int | None = None,
        use_bf16_autocast: bool = True,
    ) -> tuple[dict[str, dict[str, Any]], int]:
        """Single-pass shared-state inference returning `(answers, input_tokens)`."""
        if not questions:
            return {}, 0
        packed = self.pack_request(tok, state, questions, max_seq_len=max_seq_len, max_listed=max_listed)
        logits_list = self.forward_logits(packed, use_bf16_autocast=use_bf16_autocast)
        answers: dict[str, dict[str, Any]] = {}
        for qk, qt, names, lg in zip(packed["q_keys"], packed["q_types"], packed["opt_names"], logits_list):
            z = lg.double().cpu().numpy()
            z = z - np.max(z)
            e = np.exp(z)
            probs = e / np.sum(e)
            if qt == "noul":
                idx_yes = names.index("yes")
                answers[qk] = {"type": "noul", "noul": float(probs[idx_yes])}
            elif qt == "score":
                pmap = {n: float(p) for n, p in zip(names, probs)}
                best = max(pmap, key=pmap.get)
                answers[qk] = {"type": "score", "score": best, "probabilities": pmap}
            else:
                pmap = {n: float(p) for n, p in zip(names, probs)}
                best = max(pmap, key=pmap.get)
                answers[qk] = {"type": "choice", "choice": best, "probabilities": pmap}
        return answers, int(packed["seq"].unpadded_len)
