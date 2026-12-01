//! ContextVar-equivalent runtime-gated and load-time-merged Modality LoRA for Herb-Omni v3.
//!
//! Matches `src/testforge/modeling/herb_omni_v3.py` (`ModalityLoRALinear`) and
//! `docs/HERB_OMNI_V3_NO_BRIDGE_SPEC.md` §4 (`#136` Pin 3):
//! - **Runtime-gated (`has_media = false`):** executes `base.forward(x)` directly ->
//!   exact `0.000000` max abs diff vs untouched `UltraBERT-150M` (`v1.1.4`).
//! - **Runtime-gated (`has_media = true`):** adds `(alpha / rank) * (x @ A^T) @ B^T`
//!   computed in FP32 and cast back to output dtype.
//! - **Load-time merged (`HERB_MERGE_MODALITY_LORA=1`):** fuses
//!   `W_merged = W + (alpha / rank) * B @ A` at load time (`0.00 ms` runtime overhead).
//!
//! Flat Candle safetensors key layout (zero remapping):
//! `backbone.layers.{i}.{self_attn|mlp}.{q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}.lora_{A,B}`
//! where `lora_A: [rank, in_features]` and `lora_B: [out_features, rank]`.

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::{linear, linear_no_bias, Linear, Module, VarBuilder};
use serde::{Deserialize, Serialize};

/// Default projection module names targeted by Modality LoRA inside each UltraBERT layer.
pub const DEFAULT_MODALITY_LORA_TARGETS: &[&str] = &[
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
];

/// Environment variable enabling load-time LoRA weight merging (`W + (alpha/r) * B @ A`).
pub const ENV_MERGE_MODALITY_LORA: &str = "HERB_MERGE_MODALITY_LORA";

/// Returns `true` when `HERB_MERGE_MODALITY_LORA` is set to `1`, `true`, `yes`, or `on`.
pub fn should_merge_modality_lora_from_env() -> bool {
    match std::env::var(ENV_MERGE_MODALITY_LORA) {
        Ok(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        Err(_) => false,
    }
}

/// Configuration for flat Modality LoRA adapters (`config.json` -> `modality_lora`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModalityLoRAConfig {
    #[serde(default = "default_rank")]
    pub rank: usize,
    #[serde(default = "default_alpha")]
    pub alpha: f64,
    #[serde(default = "default_targets")]
    pub targets: Vec<String>,
    #[serde(default)]
    pub start_layer: usize,
    #[serde(default)]
    pub end_layer: Option<usize>,
}

fn default_rank() -> usize {
    32
}

fn default_alpha() -> f64 {
    32.0
}

fn default_targets() -> Vec<String> {
    DEFAULT_MODALITY_LORA_TARGETS
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

impl Default for ModalityLoRAConfig {
    fn default() -> Self {
        Self {
            rank: default_rank(),
            alpha: default_alpha(),
            targets: default_targets(),
            start_layer: 0,
            end_layer: None,
        }
    }
}

impl ModalityLoRAConfig {
    pub fn scaling(&self) -> f64 {
        self.alpha / (self.rank.max(1) as f64)
    }

    pub fn applies_to_layer(&self, layer_idx: usize) -> bool {
        if self.rank == 0 || layer_idx < self.start_layer {
            return false;
        }
        match self.end_layer {
            Some(end) => layer_idx < end,
            None => true,
        }
    }

    pub fn targets_proj(&self, proj_name: &str) -> bool {
        self.targets.iter().any(|t| t == proj_name)
    }
}

/// Canonical flat safetensors key prefix for a backbone Modality LoRA projection.
///
/// Example: `backbone.layers.0.self_attn.q_proj` (with `.lora_A` / `.lora_B` appended).
pub fn backbone_lora_key_prefix(layer_idx: usize, parent: &str, proj_name: &str) -> String {
    format!("backbone.layers.{layer_idx}.{parent}.{proj_name}")
}

/// Low-rank adapter weights (`lora_A: [rank, in_features]`, `lora_B: [out_features, rank]`).
#[derive(Debug, Clone)]
pub struct ModalityLoRAWeights {
    pub lora_a: Tensor,
    pub lora_b: Tensor,
    pub in_features: usize,
    pub out_features: usize,
    pub rank: usize,
    pub alpha: f64,
    pub scaling: f64,
}

impl ModalityLoRAWeights {
    pub fn new(
        lora_a: Tensor,
        lora_b: Tensor,
        in_features: usize,
        out_features: usize,
        rank: usize,
        alpha: f64,
    ) -> Result<Self> {
        if rank == 0 {
            bail!("ModalityLoRAWeights rank must be > 0");
        }
        let (ra, ia) = lora_a.dims2().context("lora_A must be 2D [rank, in_features]")?;
        let (ob, rb) = lora_b.dims2().context("lora_B must be 2D [out_features, rank]")?;
        if ra != rank || ia != in_features {
            bail!(
                "lora_A shape mismatch: expected [{rank}, {in_features}], got [{ra}, {ia}]"
            );
        }
        if ob != out_features || rb != rank {
            bail!(
                "lora_B shape mismatch: expected [{out_features}, {rank}], got [{ob}, {rb}]"
            );
        }
        let scaling = alpha / (rank as f64);
        Ok(Self {
            lora_a,
            lora_b,
            in_features,
            out_features,
            rank,
            alpha,
            scaling,
        })
    }

    /// Load `lora_A` and `lora_B` from `vb` (returns `Err` if either tensor is missing).
    pub fn load(
        in_features: usize,
        out_features: usize,
        rank: usize,
        alpha: f64,
        vb: &VarBuilder,
    ) -> Result<Self> {
        if rank == 0 {
            bail!("ModalityLoRAWeights::load requires rank > 0");
        }
        let lora_a = vb
            .get((rank, in_features), "lora_A")
            .context("loading lora_A")?
            .contiguous()?;
        let lora_b = vb
            .get((out_features, rank), "lora_B")
            .context("loading lora_B")?
            .contiguous()?;
        Self::new(lora_a, lora_b, in_features, out_features, rank, alpha)
    }

    /// Try to load `lora_A` and `lora_B` from `vb`; returns `Ok(None)` when absent.
    pub fn try_load(
        in_features: usize,
        out_features: usize,
        rank: usize,
        alpha: f64,
        vb: &VarBuilder,
    ) -> Result<Option<Self>> {
        if rank == 0 {
            return Ok(None);
        }
        let has_a = vb.contains_tensor("lora_A");
        let has_b = vb.contains_tensor("lora_B");
        if !has_a && !has_b {
            return Ok(None);
        }
        if has_a != has_b {
            bail!(
                "Partial Modality LoRA weights at {}: lora_A={has_a}, lora_B={has_b}",
                vb.prefix()
            );
        }
        Ok(Some(Self::load(in_features, out_features, rank, alpha, vb)?))
    }

    /// Compute `(alpha / rank) * (B @ A)` in FP32 and cast to `target_dtype` on `device`.
    pub fn delta_weight(&self, target_dtype: DType, device: &Device) -> Result<Tensor> {
        let a32 = self.lora_a.to_dtype(DType::F32)?;
        let b32 = self.lora_b.to_dtype(DType::F32)?;
        let delta = (b32.matmul(&a32)? * self.scaling)?;
        let delta = if delta.device().same_device(device) {
            delta
        } else {
            delta.to_device(device)?
        };
        Ok(delta.to_dtype(target_dtype)?)
    }

    /// Compute `(alpha / rank) * (x @ A^T) @ B^T` in FP32 and cast to `out_dtype`.
    ///
    /// Supports arbitrary input rank `>= 2` (e.g. `[L, in]` or `[B, L, in]`).
    pub fn forward_delta(&self, x: &Tensor, out_dtype: DType) -> candle_core::Result<Tensor> {
        let orig_dims = x.dims();
        let in_dim = *orig_dims.last().ok_or_else(|| {
            candle_core::Error::Msg("ModalityLoRAWeights::forward_delta requires >= 2D input".into())
        })?;
        let leading: usize = orig_dims[..orig_dims.len() - 1].iter().product();

        let x2d = x.to_dtype(DType::F32)?.reshape((leading, in_dim))?;
        let a_t = self.lora_a.to_dtype(DType::F32)?.t()?;
        let b_t = self.lora_b.to_dtype(DType::F32)?.t()?;
        let h = x2d.matmul(&a_t)?;
        let delta2d = (h.matmul(&b_t)? * self.scaling)?;

        let mut out_dims = orig_dims.to_vec();
        *out_dims.last_mut().unwrap() = self.out_features;
        delta2d.reshape(out_dims)?.to_dtype(out_dtype)
    }
}

/// Drop-in `Linear` wrapper supporting runtime-gated (`has_media`) and load-time-merged LoRA.
#[derive(Debug, Clone)]
pub struct ModalityLoRALinear {
    pub base: Linear,
    pub lora: Option<ModalityLoRAWeights>,
    pub merged: bool,
}

impl ModalityLoRALinear {
    /// Construct from an existing base `Linear` and optional `ModalityLoRAWeights`.
    ///
    /// When `merge_at_load` is `true` and `lora` is `Some`, folds
    /// `W_merged = W + (alpha / rank) * B @ A` into `base` immediately and drops `lora`
    /// so runtime forward has zero extra overhead.
    pub fn from_parts(
        base: Linear,
        lora: Option<ModalityLoRAWeights>,
        merge_at_load: bool,
    ) -> Result<Self> {
        if merge_at_load {
            if let Some(ref l) = lora {
                let w = base.weight();
                let delta = l.delta_weight(w.dtype(), w.device())?;
                let w_merged = (w + delta)?;
                let merged_linear = Linear::new(w_merged, base.bias().cloned());
                return Ok(Self {
                    base: merged_linear,
                    lora: None,
                    merged: true,
                });
            }
        }
        Ok(Self {
            base,
            lora,
            merged: false,
        })
    }

    /// Load base `Linear` + optional flat `lora_A`/`lora_B` from `vb`.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        in_features: usize,
        out_features: usize,
        has_bias: bool,
        rank: usize,
        alpha: f64,
        merge_at_load: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let base = if has_bias {
            linear(in_features, out_features, vb.clone())?
        } else {
            linear_no_bias(in_features, out_features, vb.clone())?
        };
        let lora = ModalityLoRAWeights::try_load(in_features, out_features, rank, alpha, &vb)?;
        Self::from_parts(base, lora, merge_at_load)
    }

    /// Forward pass with runtime modality gate.
    ///
    /// - When `has_media == false` (and not load-time merged): calls `self.base.forward(x)`
    ///   directly -> **exact `0.000000` text-only diff**.
    /// - When `has_media == true` and unmerged: adds `(alpha / rank) * (x @ A^T) @ B^T`.
    /// - When load-time merged (`HERB_MERGE_MODALITY_LORA=1`): calls `self.base.forward(x)`
    ///   directly -> **`0.00 ms` runtime overhead**.
    pub fn forward(&self, x: &Tensor, has_media: bool) -> candle_core::Result<Tensor> {
        let out = self.base.forward(x)?;
        if self.merged || !has_media {
            return Ok(out);
        }
        match &self.lora {
            Some(lora) => {
                let delta = lora.forward_delta(x, out.dtype())?;
                out + delta
            }
            None => Ok(out),
        }
    }

    pub fn is_merged(&self) -> bool {
        self.merged
    }

    pub fn has_lora(&self) -> bool {
        self.lora.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn make_vb<'a>(tensors: HashMap<String, Tensor>, dtype: DType, dev: &'a Device) -> VarBuilder<'a> {
        VarBuilder::from_tensors(tensors, dtype, dev)
    }

    #[test]
    fn test_text_only_exact_zero_diff() -> Result<()> {
        let dev = Device::Cpu;
        let (in_f, out_f, rank, alpha) = (16, 12, 4, 8.0);
        let w = Tensor::randn(0.0f32, 0.5, (out_f, in_f), &dev)?;
        let b = Tensor::randn(0.0f32, 0.1, out_f, &dev)?;
        let a = Tensor::randn(0.0f32, 0.25, (rank, in_f), &dev)?;
        let lb = Tensor::randn(0.0f32, 0.25, (out_f, rank), &dev)?;

        let base = Linear::new(w.clone(), Some(b.clone()));
        let lora = ModalityLoRAWeights::new(a, lb, in_f, out_f, rank, alpha)?;
        let mod_lin = ModalityLoRALinear::from_parts(base.clone(), Some(lora), false)?;

        let x = Tensor::randn(0.0f32, 1.0, (2, 5, in_f), &dev)?;
        let ref_out = base.forward(&x)?;
        let text_out = mod_lin.forward(&x, false)?;
        let diff = (&text_out - &ref_out)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(diff, 0.0, "text-only forward must have exact 0.000000 diff");
        Ok(())
    }

    #[test]
    fn test_multimodal_lora_active_and_load_time_merge_equivalence() -> Result<()> {
        let dev = Device::Cpu;
        let (in_f, out_f, rank, alpha) = (24, 16, 4, 16.0);
        let w = Tensor::randn(0.0f32, 0.2, (out_f, in_f), &dev)?;
        let a = Tensor::randn(0.0f32, 0.2, (rank, in_f), &dev)?;
        let lb = Tensor::randn(0.0f32, 0.2, (out_f, rank), &dev)?;

        let base = Linear::new(w.clone(), None);
        let lora_gated = ModalityLoRAWeights::new(a.clone(), lb.clone(), in_f, out_f, rank, alpha)?;
        let gated = ModalityLoRALinear::from_parts(base.clone(), Some(lora_gated), false)?;

        let lora_merged = ModalityLoRAWeights::new(a.clone(), lb.clone(), in_f, out_f, rank, alpha)?;
        let merged = ModalityLoRALinear::from_parts(base.clone(), Some(lora_merged), true)?;

        assert!(merged.is_merged());
        assert!(!merged.has_lora());

        let x = Tensor::randn(0.0f32, 1.0, (2, 7, in_f), &dev)?;
        let out_gated = gated.forward(&x, true)?;
        let out_merged = merged.forward(&x, true)?;
        let out_merged_false = merged.forward(&x, false)?;

        // Verify gated matches manual formula
        let scaling = alpha / (rank as f64);
        let expected_delta = (x
            .reshape((14, in_f))?
            .matmul(&a.t()?)?
            .matmul(&lb.t()?)?
            * scaling)?
            .reshape((2, 7, out_f))?;
        let expected = (base.forward(&x)? + expected_delta)?;
        let err_formula = (&out_gated - &expected)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(err_formula < 1e-6, "formula diff {err_formula}");

        // Verify load-time merge equivalence (< 1e-5)
        let err_merge = (&out_gated - &out_merged)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(err_merge < 1e-5, "merge diff {err_merge} >= 1e-5");

        let err_merged_mode = (&out_merged - &out_merged_false)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(err_merged_mode, 0.0);
        Ok(())
    }

    #[test]
    fn test_safetensors_flat_key_layout_load() -> Result<()> {
        let dev = Device::Cpu;
        let (h, inter, rank, alpha) = (16, 24, 4, 8.0);
        let mut tensors = HashMap::new();

        let q_prefix = backbone_lora_key_prefix(0, "self_attn", "q_proj");
        tensors.insert(format!("{q_prefix}.weight"), Tensor::randn(0.0f32, 0.1, (h, h), &dev)?);
        tensors.insert(format!("{q_prefix}.lora_A"), Tensor::randn(0.0f32, 0.1, (rank, h), &dev)?);
        tensors.insert(format!("{q_prefix}.lora_B"), Tensor::randn(0.0f32, 0.1, (h, rank), &dev)?);

        let g_prefix = backbone_lora_key_prefix(0, "mlp", "gate_proj");
        tensors.insert(format!("{g_prefix}.weight"), Tensor::randn(0.0f32, 0.1, (inter, h), &dev)?);
        tensors.insert(format!("{g_prefix}.lora_A"), Tensor::randn(0.0f32, 0.1, (rank, h), &dev)?);
        tensors.insert(format!("{g_prefix}.lora_B"), Tensor::randn(0.0f32, 0.1, (inter, rank), &dev)?);

        let vb = make_vb(tensors, DType::F32, &dev);
        let q_vb = vb.pp("backbone").pp("layers").pp(0).pp("self_attn").pp("q_proj");
        let g_vb = vb.pp("backbone").pp("layers").pp(0).pp("mlp").pp("gate_proj");

        let q_mod = ModalityLoRALinear::load(h, h, false, rank, alpha, false, q_vb)?;
        let g_mod = ModalityLoRALinear::load(h, inter, false, rank, alpha, true, g_vb)?;

        assert!(q_mod.has_lora() && !q_mod.is_merged());
        assert!(!g_mod.has_lora() && g_mod.is_merged());

        let x = Tensor::randn(0.0f32, 1.0, (1, 3, h), &dev)?;
        assert_eq!(q_mod.forward(&x, true)?.dims3()?, (1, 3, h));
        assert_eq!(g_mod.forward(&x, true)?.dims3()?, (1, 3, inter));
        Ok(())
    }
}
