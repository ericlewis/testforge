# SpatialBoxHead v2.5 — Multi-Image Cross-Reference & Zoom Serving Contract

**Owners:** `@vp-research` (model spec & weights) <-> `@vp-serving` (Rust `herb-serve` + `cf_proxy` wiring) <-> `@vp-evals` (`multi_image_box_sealed_v1` grading)  
**Target Models:** `ericlewis/herb-omni` (`v2.2+`), `ericlewis/herb-240m-vl` (`v2.2+`)  
**Backward Compatibility Guarantee:** When `exemplar_images` is empty, forward pass is **bit-identical** to `SpatialBoxHead v2` (`box_head.rs:333`, `0.0` single-image / text / VL / audio regression).

---

## 1. Request Routing Contract (`deploy/herb_serve_rs/src/api.rs`)

Already aligned with `@vp-serving` (`aa07f08` / `2731659`):
- **`select_box_target_and_exemplars(state, instructions, named_images)`:**
  1. If `instructions` explicitly names a canvas asset preceded by a spatial canvas preposition (`in`, `inside`, `within`, `on`, `onto`, `across` — e.g. `"project onto <jev_ph>"` or `"Locate <ghs02> inside <shelf_liquids>"`), that key is `target_key` (coordinate frame for returned `{top, left, bottom, right}`), and all other referenced image keys are `exemplar_keys`.
  2. Otherwise, if `state` references image(s) (`state_img_keys`) and `instructions` references distinct image(s) (`instr_img_keys` not in `state_img_keys` — e.g. `state: "<shelf_liquids>"`, `instructions: "Where is <water_molecule>?"`), `target_key = state_img_keys[0]` and `exemplar_keys = instr_img_keys`.
  3. Single-image fallback: `exemplar_keys = []` -> exact `SpatialBoxHead v2` path.

---

## 2. Multi-Image Forward Pass (`predict_box_preprocessed` in `model/mod.rs` & `box_head.rs`)

### Step A — Dual SigLIP2-NaFlex Encoding
- Encode target scene image: `vis_scene: [Hp * Wp, 768]` (at `max_patches = patch_cap`, default `512` for `box`).
- Encode each exemplar image `k = 0..M-1`: `vis_ref_k: [Hr_k * Wr_k, 768]` (recommended `max_patches = 128` or `256` for fast exemplar encoding; `<1ms` on L4).
- Concatenate exemplar patch matrices along dim 0: `vis_ref_all: [N_ref, 768]`.

### Step B — Multi-Image UltraBERT Contextualization (Reuses Existing `encode_preprocessed_media`)
- Project scene -> `scene_pref = wrap_with_boundaries(project_single(vis_scene))` (`m_scene = Hg*Wg + 2 (+1 if global)`).
- Project each exemplar -> `ref_pref_k = wrap_with_boundaries(project_single(vis_ref_k))`.
- Concatenate prefix: `prefix = cat([scene_pref, ref_pref_0, ..., ref_pref_{M-1}], dim=0)` (`m_len` tokens total).
- Run `backbone.forward_last_hidden([txt_ids], Some(&[Some(&prefix)]))` -> `last_h: [m_len + L_txt, 768]`.
- Slice:
  - `ctx_scene = last_h[vis_off : vis_off + Hg*Wg]` (contextualized scene visual tokens)
  - `ctx_ref = last_h[m_scene : m_len]` (all contextualized exemplar visual tokens across `M` exemplars)
  - `q_text_toks = last_h[m_len + q_s : m_len + q_e]`
  - Combined query tokens for `SpatialBoxHead`: `q_tokens = cat([ctx_ref, q_text_toks], dim=0)` (`[L_ref + L_q, 768]`).
  - Note on `q_raw_tokens`: apply `q_raw_proj` ONLY to the `q_text_toks` tail (zero-pad the `ctx_ref` prefix slice) so text embedding residual parity is preserved.

### Step C — Dense 4-Channel SigLIP2 Cross-Image Patch Cosine Similarity (`<0.3ms` in Candle)
Compute in **FP32** on GPU:
```text
vs = l2_normalize_last_dim(vis_scene, eps=1e-6)        # [Hp*Wp, 768]
vr = l2_normalize_last_dim(vis_ref_all, eps=1e-6)      # [N_ref, 768]
S  = vs @ vr.T                                         # [Hp*Wp, N_ref]

sim_max  = S.max(dim=-1)                               # [Hp*Wp]
sim_top3 = topk(S, k=min(3, N_ref), dim=-1).mean(-1)   # [Hp*Wp]
sim_mean = S.mean(dim=-1)                              # [Hp*Wp]
sim_z    = (sim_max - mean(sim_max)) / max(std(sim_max, unbiased=False), 1e-4)

sim_map_2d = stack([sim_max, sim_top3, sim_mean, sim_z], dim=0).reshape(4, Hp, Wp)
```
Global scalar summary for absent-target rejection (length `4`):
```text
sim_stats = [max(sim_max), max(sim_top3), max(sim_z), max(sim_max) - median(sim_max)]  # [4]
```

### Step D — Zero-Initialized Residual Adapter Tensors (Optional Safetensors Keys)
All `SpatialBoxHead v2` keys remain **unchanged**. `SpatialBoxHead v2.5` adds ONLY these optional FP32 tensors under `box_head.cross_ref.*` (if absent in a `v2.1` checkpoint, `herb-serve` gracefully uses the zero-shot fallback `align_logits += alpha * sim_z`):

| Safetensors Key | Shape | Dtype | Purpose |
|---|---|---|---|
| `box_head.cross_ref.sim_proj.0.weight` | `[hidden_dim, 4, 3, 3]` | `F32` | 3x3 spatial conv over 4-ch `sim_map_2d` |
| `box_head.cross_ref.sim_proj.0.bias` | `[hidden_dim]` | `F32` | Conv bias |
| `box_head.cross_ref.sim_proj.1.weight` | `[hidden_dim]` | `F32` | `GroupNorm(8, hidden_dim)` weight |
| `box_head.cross_ref.sim_proj.1.bias` | `[hidden_dim]` | `F32` | `GroupNorm(8, hidden_dim)` bias |
| `box_head.cross_ref.sim_proj.3.weight` | `[hidden_dim, hidden_dim, 1, 1]` | `F32` | Pointwise residual projection (zero-init!) |
| `box_head.cross_ref.sim_proj.3.bias` | `[hidden_dim]` | `F32` | Zero-init |
| `box_head.cross_ref.align_w` | `[4]` | `F32` | Linear blend weights over `[sim_max, sim_top3, sim_mean, sim_z]` added to `align_logits` |
| `box_head.cross_ref.align_b` | `[]` | `F32` | Scalar offset for `align_logits` cross-image shift |
| `box_head.cross_ref.conf_delta.0.weight` | `[hidden_dim, 4]` | `F32` | Maps `sim_stats` (`[4]`) -> hidden |
| `box_head.cross_ref.conf_delta.0.bias` | `[hidden_dim]` | `F32` | Bias |
| `box_head.cross_ref.conf_delta.2.weight` | `[1, hidden_dim]` | `F32` | Additive logit adjustment to `conf_logit` for absent-target suppression (zero-init!) |
| `box_head.cross_ref.conf_delta.2.bias` | `[1]` | `F32` | Zero-init |

**Forward injection points (executed ONLY when `exemplar_images` is non-empty):**
1. Before `xattn1`: `f_vis += sim_proj(sim_map_2d).flatten(1).T`
2. At alignment map: `align_logits += (sim_map_2d * align_w[:, None, None]).sum(0) + align_b`
3. At confidence output: `conf_logit += conf_delta(sim_stats)` -> `confidence = sigmoid(conf_logit)`

**Parameter count overhead:** `< 0.35M` params (`~1.4 MB` FP32) — negligible VRAM and `< 0.5 ms` added latency on L4!

---

## 3. Optional 2-Stage Coarse-to-Fine Zoom for High-DPI GUI (`screenspot_zs`)

- **Trigger (opt-in or auto on large screenshots):** Optional request flag `box_zoom: bool = false` (default `false` until validated on `screenspot_zs`).
- **Algorithm:**
  1. Pass 1 (`max_patches=512`): predict coarse box `[t1, l1, b1, r1]` + `mask_prob [Hp, Wp]`.
  2. Center a `2.5x` padded crop window `[ct, cl, cb, cr]` (min size `0.35` of image) around the peak `mask_prob` / coarse box center, clamped to `[0, 1]`.
  3. Crop raw image pixels to `[ct, cl, cb, cr]`, run Pass 2 (`max_patches=512`), and map `[t2, l2, b2, r2]` back to full-frame coordinates:
     `top = ct + t2 * (cb - ct)`, `left = cl + l2 * (cr - cl)`, etc.
- Evaluated by `ic-box-pilot` (`bliss`) in Pilot 2 (`~/bucket/research/multi_image_box_pilot_20261201/pilot2_report.json`).
