use anyhow::{bail, Context, Result};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

fn default_rms_norm_eps() -> f64 {
    1e-6
}

fn deserialize_rope_theta<'de, D>(deserializer: D) -> std::result::Result<Vec<f64>, D::Error>
where
    D: Deserializer<'de>,
{
    let val = Option::<Value>::deserialize(deserializer)?;
    match val {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Number(n)) => {
            let f = n
                .as_f64()
                .ok_or_else(|| serde::de::Error::custom("rope_theta must be numeric"))?;
            Ok(vec![f])
        }
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let f = item
                    .as_f64()
                    .ok_or_else(|| serde::de::Error::custom("rope_theta entries must be numeric"))?;
                out.push(f);
            }
            Ok(out)
        }
        _ => Err(serde::de::Error::custom(
            "rope_theta must be a float or array of floats",
        )),
    }
}

fn deserialize_optional_token<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let val = Option::<Value>::deserialize(deserializer)?;
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(Value::Object(map)) => Ok(map
            .get("content")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())),
        _ => Ok(None),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct UltrabertConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub attention_windows: Vec<Option<usize>>,
    #[serde(default, deserialize_with = "deserialize_rope_theta")]
    pub rope_theta: Vec<f64>,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub pad_token_id: Option<u32>,
}

impl UltrabertConfig {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads)
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn window_for_layer(&self, idx: usize) -> Option<usize> {
        self.attention_windows.get(idx).copied().flatten()
    }

    pub fn rope_theta_for_layer(&self, idx: usize) -> f64 {
        if self.rope_theta.is_empty() {
            10000.0
        } else if self.rope_theta.len() == 1 {
            self.rope_theta[0]
        } else {
            self.rope_theta.get(idx).copied().unwrap_or(10000.0)
        }
    }
}

fn default_head_kind() -> String {
    "hybrid_sab".to_string()
}

fn default_width() -> usize {
    384
}

fn default_sab_heads() -> usize {
    6
}

fn default_sab_ffn() -> usize {
    768
}

fn default_scalar_mix_stride() -> usize {
    2
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct JointHeadConfig {
    #[serde(default = "default_head_kind")]
    pub kind: String,
    pub hidden_size: usize,
    pub num_layers: usize,
    #[serde(default = "default_width")]
    pub width: usize,
    #[serde(default = "default_sab_heads")]
    pub sab_heads: usize,
    #[serde(default = "default_sab_ffn")]
    pub sab_ffn: usize,
    #[serde(default = "default_scalar_mix_stride")]
    pub scalar_mix_stride: usize,
    #[serde(default = "default_true")]
    pub use_scalar_mix: bool,
    #[serde(default = "default_true")]
    pub per_type_scalar_mix: bool,
    #[serde(default)]
    pub scalar_mix_layer_indices: Option<Vec<usize>>,
}

impl JointHeadConfig {
    pub fn selected_indices(&self) -> Vec<usize> {
        if !self.use_scalar_mix {
            return vec![self.num_layers.saturating_sub(1)];
        }
        if let Some(ref explicit) = self.scalar_mix_layer_indices {
            let mut idxs: Vec<usize> = explicit.clone();
            idxs.sort_unstable();
            idxs.dedup();
            return idxs;
        }
        let stride = self.scalar_mix_stride.max(1);
        let mut idxs: Vec<usize> = ((stride - 1)..self.num_layers).step_by(stride).collect();
        let last = self.num_layers.saturating_sub(1);
        if !idxs.contains(&last) {
            idxs.push(last);
        }
        idxs
    }
}

fn default_cal() -> Vec<f32> {
    vec![0.0, 0.0, 0.0]
}

#[derive(Debug, Clone, Deserialize)]
pub struct DecisionConfig {
    #[serde(default)]
    pub backbone_id: Option<String>,
    #[serde(default)]
    pub release_date: Option<String>,
    #[serde(default)]
    pub max_seq_len: Option<usize>,
    #[serde(default)]
    pub max_position_window: Option<usize>,
    #[serde(default = "default_cal")]
    pub cal_a: Vec<f32>,
    #[serde(default = "default_cal")]
    pub cal_b: Vec<f32>,
}

impl Default for DecisionConfig {
    fn default() -> Self {
        Self {
            backbone_id: None,
            release_date: None,
            max_seq_len: None,
            max_position_window: None,
            cal_a: default_cal(),
            cal_b: default_cal(),
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct TokenizerConfig {
    #[serde(default, deserialize_with = "deserialize_optional_token")]
    pub sep_token: Option<String>,
    #[serde(default, deserialize_with = "deserialize_optional_token")]
    pub bos_token: Option<String>,
    #[serde(default, deserialize_with = "deserialize_optional_token")]
    pub pad_token: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct AccelConfig {
    pub cuda_graph: bool,
    pub native_fp8: bool,
    pub prefix_kv: bool,
}

impl AccelConfig {
    pub fn from_env() -> Self {
        let parse = |key: &str| {
            std::env::var(key)
                .map(|v| {
                    matches!(
                        v.trim().to_ascii_lowercase().as_str(),
                        "1" | "true" | "yes" | "on"
                    )
                })
                .unwrap_or(false)
        };
        Self {
            cuda_graph: parse("HERB_CUDA_GRAPH"),
            native_fp8: parse("HERB_NATIVE_FP8_GEMM"),
            prefix_kv: parse("HERB_PREFIX_KV"),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelCapabilities {
    pub vision: bool,
    pub audio: bool,
    #[serde(rename = "box")]
    pub box_head: bool,
    #[serde(default)]
    pub span: bool,
    #[serde(default)]
    pub router: bool,
    #[serde(default)]
    pub guardrail_tool: bool,
}

fn default_siglip_hidden() -> usize {
    768
}
fn default_siglip_inter() -> usize {
    3072
}
fn default_siglip_layers() -> usize {
    12
}
fn default_siglip_heads() -> usize {
    12
}
fn default_siglip_channels() -> usize {
    3
}
fn default_siglip_patch() -> usize {
    16
}
fn default_siglip_num_patches() -> usize {
    256
}
fn default_siglip_ln_eps() -> f64 {
    1e-6
}
fn default_siglip_act() -> String {
    "gelu_pytorch_tanh".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct Siglip2VisionConfig {
    #[serde(default = "default_siglip_hidden")]
    pub hidden_size: usize,
    #[serde(default = "default_siglip_inter")]
    pub intermediate_size: usize,
    #[serde(default = "default_siglip_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_siglip_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_siglip_channels")]
    pub num_channels: usize,
    #[serde(default = "default_siglip_patch")]
    pub patch_size: usize,
    #[serde(default = "default_siglip_num_patches")]
    pub num_patches: usize,
    #[serde(default = "default_siglip_ln_eps")]
    pub layer_norm_eps: f64,
    #[serde(default = "default_siglip_act")]
    pub hidden_act: String,
}

impl Default for Siglip2VisionConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_siglip_hidden(),
            intermediate_size: default_siglip_inter(),
            num_hidden_layers: default_siglip_layers(),
            num_attention_heads: default_siglip_heads(),
            num_channels: default_siglip_channels(),
            patch_size: default_siglip_patch(),
            num_patches: default_siglip_num_patches(),
            layer_norm_eps: default_siglip_ln_eps(),
            hidden_act: default_siglip_act(),
        }
    }
}

fn default_dasheng_depth() -> usize {
    12
}
fn default_dasheng_embed_dim() -> usize {
    768
}
fn default_dasheng_mels() -> usize {
    64
}
fn default_dasheng_heads() -> usize {
    12
}
fn default_dasheng_patch() -> [usize; 2] {
    [64, 4]
}
fn default_dasheng_target_len() -> usize {
    1008
}
fn default_mlp_ratio() -> f64 {
    4.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct DashengAudioConfig {
    #[serde(default = "default_dasheng_depth")]
    pub depth: usize,
    #[serde(default = "default_dasheng_embed_dim")]
    pub embed_dim: usize,
    #[serde(default = "default_dasheng_mels")]
    pub n_mels: usize,
    #[serde(default = "default_dasheng_heads")]
    pub num_heads: usize,
    #[serde(default = "default_dasheng_patch")]
    pub patch_size: [usize; 2],
    #[serde(default = "default_dasheng_patch")]
    pub patch_stride: [usize; 2],
    #[serde(default = "default_dasheng_target_len")]
    pub target_length: usize,
    #[serde(default = "default_mlp_ratio")]
    pub mlp_ratio: f64,
}

impl Default for DashengAudioConfig {
    fn default() -> Self {
        Self {
            depth: default_dasheng_depth(),
            embed_dim: default_dasheng_embed_dim(),
            n_mels: default_dasheng_mels(),
            num_heads: default_dasheng_heads(),
            patch_size: default_dasheng_patch(),
            patch_stride: default_dasheng_patch(),
            target_length: default_dasheng_target_len(),
            mlp_ratio: default_mlp_ratio(),
        }
    }
}

fn default_vision_max_patches() -> usize {
    256
}
fn default_pixel_shuffle() -> usize {
    2
}
fn default_proj_hidden() -> usize {
    768
}
fn default_audio_pool_stride() -> usize {
    4
}
fn default_vis_fusion_dim() -> usize {
    384
}
fn default_vis_fusion_heads() -> usize {
    6
}
fn default_fusion_basis() -> usize {
    64
}
fn default_aud_fusion_dim() -> usize {
    320
}
fn default_aud_fusion_heads() -> usize {
    8
}
fn default_aud_fusion_layers() -> usize {
    2
}
fn default_box_head_dim() -> usize {
    320
}
fn default_v3_image_tokens() -> usize {
    crate::model::omni_v3::DEFAULT_IMAGE_TOKENS
}
fn default_v3_highres_box_tokens() -> usize {
    crate::model::omni_v3::HIGHRES_BOX_TOKENS
}
fn default_v3_shared_state_sdpa_max_len() -> usize {
    crate::model::omni_v3::SHARED_STATE_DENSE_SDPA_MAX_LEN
}

#[derive(Debug, Clone, Deserialize)]
pub struct HerbMultimodalConfig {
    pub text_config: UltrabertConfig,
    #[serde(default)]
    pub vision_config: Siglip2VisionConfig,
    #[serde(default)]
    pub audio_config: Option<DashengAudioConfig>,
    pub head_config: JointHeadConfig,
    #[serde(default)]
    pub decision_config: DecisionConfig,

    #[serde(default)]
    pub has_audio: bool,
    #[serde(default)]
    pub has_vision_fusion: bool,
    #[serde(default)]
    pub has_audio_fusion: bool,
    #[serde(default)]
    pub has_box_head: bool,

    #[serde(default = "default_vision_max_patches")]
    pub vision_max_num_patches: usize,
    #[serde(default = "default_pixel_shuffle")]
    pub vision_pixel_shuffle_factor: usize,
    #[serde(default = "default_proj_hidden")]
    pub vision_projector_hidden_size: usize,
    #[serde(default)]
    pub vision_global_prefix: bool,

    #[serde(default = "default_vis_fusion_dim")]
    pub vision_fusion_dim: usize,
    #[serde(default = "default_vis_fusion_heads")]
    pub vision_fusion_heads: usize,
    #[serde(default = "default_fusion_basis")]
    pub vision_fusion_basis: usize,
    #[serde(default = "default_true")]
    pub vision_fusion_pyr80: bool,
    #[serde(default)]
    pub vision_fusion_tok_attn: bool,

    #[serde(default = "default_audio_pool_stride")]
    pub audio_pool_stride: usize,
    #[serde(default = "default_proj_hidden")]
    pub audio_projector_hidden_size: usize,

    #[serde(default = "default_aud_fusion_dim")]
    pub audio_fusion_dim: usize,
    #[serde(default = "default_aud_fusion_heads")]
    pub audio_fusion_heads: usize,
    #[serde(default = "default_fusion_basis")]
    pub audio_fusion_basis: usize,
    #[serde(default = "default_aud_fusion_layers")]
    pub audio_fusion_layers: usize,

    #[serde(default = "default_box_head_dim")]
    pub box_head_dim: usize,

    #[serde(default)]
    pub fusion_mode: crate::model::omni_v3::FusionMode,
    #[serde(default)]
    pub box_head_version: Option<usize>,
    #[serde(default = "default_v3_image_tokens")]
    pub default_image_tokens: usize,
    #[serde(default = "default_v3_highres_box_tokens")]
    pub highres_box_tokens: usize,
    #[serde(default = "default_v3_shared_state_sdpa_max_len")]
    pub shared_state_sdpa_max_len: usize,

    #[serde(default = "default_cal")]
    pub vision_cal_a: Vec<f32>,
    #[serde(default = "default_cal")]
    pub vision_cal_b: Vec<f32>,
    #[serde(default = "default_cal")]
    pub audio_cal_a: Vec<f32>,
    #[serde(default = "default_cal")]
    pub audio_cal_b: Vec<f32>,
    #[serde(default = "default_cal")]
    pub omni_cal_a: Vec<f32>,
    #[serde(default = "default_cal")]
    pub omni_cal_b: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelMetadata {
    pub name: String,
    pub description: String,
    pub release_date: String,
}

#[derive(Debug, Clone)]
pub struct ModelCatalog {
    pub model_name: String,
    pub entries: Vec<ModelMetadata>,
    pub accepted_names: HashSet<String>,
    pub allow_any_model: bool,
}

impl ModelCatalog {
    pub fn from_config_and_env(
        model_ref: &str,
        decision_cfg: &DecisionConfig,
        cli_model_name: Option<&str>,
        cli_model_aliases: Option<&str>,
        cli_model_description: Option<&str>,
        cli_model_release_date: Option<&str>,
        allow_any_model: bool,
    ) -> Self {
        Self::from_config_and_env_with_caps(
            model_ref,
            decision_cfg,
            ModelCapabilities::default(),
            cli_model_name,
            cli_model_aliases,
            cli_model_description,
            cli_model_release_date,
            allow_any_model,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_config_and_env_with_caps(
        model_ref: &str,
        decision_cfg: &DecisionConfig,
        caps: ModelCapabilities,
        cli_model_name: Option<&str>,
        cli_model_aliases: Option<&str>,
        cli_model_description: Option<&str>,
        cli_model_release_date: Option<&str>,
        allow_any_model: bool,
    ) -> Self {
        let repo_id = if model_ref.contains('/') && !model_ref.starts_with('/') {
            Some(model_ref.to_string())
        } else {
            None
        };
        let backbone_id = decision_cfg
            .backbone_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| repo_id.clone());

        let model_name = cli_model_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                if caps.vision {
                    Some(if caps.audio {
                        "herb-omni".to_string()
                    } else {
                        "herb-240m-vl".to_string()
                    })
                } else {
                    backbone_id
                        .as_deref()
                        .and_then(|b| b.rsplit('/').next())
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                }
            })
            .unwrap_or_else(|| "herb-150m".to_string());

        let mut q_types = vec!["noul", "choice", "score"];
        if caps.box_head {
            q_types.push("box");
        }
        if caps.span {
            q_types.push("span");
        }
        let q_types_desc = q_types.join(", ");
        let description = cli_model_description
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                if caps.audio {
                    format!("{model_name} multimodal decision model (text, vision, audio; {q_types_desc}).")
                } else if caps.vision {
                    format!("{model_name} vision-language decision model (text, vision; {q_types_desc}).")
                } else {
                    format!("{model_name} typed decision model ({q_types_desc}).")
                }
            });

        let release_date = cli_model_release_date
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                decision_cfg
                    .release_date
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            })
            .unwrap_or_else(|| "2026-11-29".to_string());

        let mut entries = vec![ModelMetadata {
            name: model_name.clone(),
            description,
            release_date: release_date.clone(),
        }];
        let mut seen = HashSet::new();
        seen.insert(model_name.clone());

        let mut alias_candidates: Vec<String> = Vec::new();
        if let Some(ref r) = repo_id {
            alias_candidates.push(r.clone());
        }
        if let Some(ref b) = backbone_id {
            if !caps.vision || b.rsplit('/').next() == Some(model_name.as_str()) {
                alias_candidates.push(b.clone());
            }
        }
        if caps.audio {
            alias_candidates.push("herb-omni-340m".to_string());
            alias_candidates.push("herb-omni-latest".to_string());
        } else if caps.vision {
            alias_candidates.push("herb-vl-latest".to_string());
        } else {
            alias_candidates.push("herb-latest".to_string());
        }
        if let Some(raw) = cli_model_aliases {
            for part in raw.split(',') {
                let trimmed = part.trim();
                if !trimmed.is_empty() {
                    alias_candidates.push(trimmed.to_string());
                }
            }
        }

        for alias in alias_candidates {
            if seen.insert(alias.clone()) {
                entries.push(ModelMetadata {
                    name: alias,
                    description: format!("Alias for {model_name}."),
                    release_date: release_date.clone(),
                });
            }
        }

        // Silent drop-in compatibility aliases accepted on /v1/systemone without polluting /v1/models.
        let mut accepted_names = seen;
        accepted_names.insert("jev-latest".to_string());
        accepted_names.insert("jev".to_string());
        if caps.vision || caps.audio {
            accepted_names.insert("herb-latest".to_string());
            accepted_names.insert("herb-150m".to_string());
        }
        if caps.vision && caps.audio {
            accepted_names.insert("herb-omni".to_string());
            accepted_names.insert("herb-omni-v3".to_string());
            accepted_names.insert("herb-omni-v3-latest".to_string());
            accepted_names.insert("ericlewis/herb-omni-v3".to_string());
            accepted_names.insert("herb-omni-next".to_string());
            accepted_names.insert("herb-omni-graft".to_string());
            accepted_names.insert("herb-omni-graft-latest".to_string());
            accepted_names.insert("herb-omni-v4".to_string());
            accepted_names.insert("herb-omni-v4-latest".to_string());
            accepted_names.insert("ericlewis/herb-omni-next".to_string());
            accepted_names.insert("ericlewis/herb-omni-graft".to_string());
            accepted_names.insert("ericlewis/herb-omni-v4".to_string());
            accepted_names.insert("herb-omni-dual".to_string());
            accepted_names.insert("herb-omni-dual-latest".to_string());
            accepted_names.insert("herb-dual".to_string());
            accepted_names.insert("ericlewis/herb-omni-dual".to_string());
        }

        Self {
            model_name,
            entries,
            accepted_names,
            allow_any_model,
        }
    }

    pub fn is_accepted(&self, req_model: &str) -> bool {
        self.allow_any_model || self.accepted_names.contains(req_model)
    }

    pub fn sorted_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.accepted_names.iter().cloned().collect();
        names.sort();
        names
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFamily {
    UltrabertText,
    HerbMultimodal,
    HerbEmbeddingGemma2,
    Herb150mGe2Graft,
    HerbDualTower,
}

fn default_eg2_text_hidden_size() -> usize {
    512
}
fn default_eg2_embedding_dim() -> usize {
    768
}
fn default_eg2_num_layers() -> usize {
    24
}
fn default_eg2_vision_hidden_size() -> usize {
    768
}
fn default_eg2_pooling_kernel_size() -> usize {
    3
}
fn default_eg2_init_scale() -> f64 {
    12.0
}
fn default_eg2_box_head_dim() -> usize {
    256
}
fn default_eg2_span_proj_dim() -> usize {
    192
}
fn default_eg2_span_max_tokens() -> usize {
    64
}
fn default_eg2_sliding_window() -> usize {
    512
}
fn default_eg2_max_pos() -> usize {
    262144
}

/// Top-level `herb_eg2_config.json` emitted by `HerbEmbeddingGemma2` checkpoints.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Eg2Config {
    pub model_type: String,
    #[serde(default)]
    pub backbone_name_or_path: String,
    #[serde(default = "default_eg2_text_hidden_size")]
    pub text_hidden_size: usize,
    #[serde(default = "default_eg2_embedding_dim")]
    pub embedding_dim: usize,
    #[serde(default = "default_eg2_num_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_eg2_vision_hidden_size")]
    pub vision_hidden_size: usize,
    #[serde(default = "default_eg2_pooling_kernel_size")]
    pub pooling_kernel_size: usize,
    #[serde(default = "default_width")]
    pub head_width: usize,
    #[serde(default = "default_sab_heads")]
    pub sab_heads: usize,
    #[serde(default = "default_sab_ffn")]
    pub sab_ffn: usize,
    #[serde(default = "default_scalar_mix_stride")]
    pub scalar_mix_stride: usize,
    #[serde(default = "default_true")]
    pub use_scalar_mix: bool,
    #[serde(default)]
    pub per_type_scalar_mix: bool,
    #[serde(default)]
    pub scalar_mix_layer_indices: Option<Vec<usize>>,
    #[serde(default = "default_eg2_init_scale")]
    pub init_scale: f64,
    #[serde(default = "default_eg2_box_head_dim")]
    pub box_head_dim: usize,
    #[serde(default = "default_true")]
    pub has_box_head: bool,
    #[serde(default)]
    pub has_span_head: bool,
    #[serde(default = "default_eg2_span_proj_dim")]
    pub span_proj_dim: usize,
    #[serde(default = "default_eg2_span_max_tokens")]
    pub span_max_tokens: usize,
    #[serde(default = "default_cal")]
    pub cal_a: Vec<f32>,
    #[serde(default = "default_cal")]
    pub cal_b: Vec<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_cal_a: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_cal_b: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_cal_a: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_cal_b: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub omni_cal_a: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub omni_cal_b: Option<Vec<f32>>,
}

impl Eg2Config {
    pub fn validate(&self) -> Result<()> {
        if self.model_type != "herb_embeddinggemma2" {
            bail!(
                "Expected model_type='herb_embeddinggemma2', got {:?}",
                self.model_type
            );
        }
        if self.text_hidden_size == 0 || self.num_hidden_layers == 0 {
            bail!("Eg2Config text_hidden_size and num_hidden_layers must be > 0");
        }
        if self.pooling_kernel_size == 0 {
            bail!("Eg2Config pooling_kernel_size must be > 0");
        }
        if self.has_span_head && (self.span_proj_dim == 0 || self.span_max_tokens == 0) {
            bail!("Eg2Config span_proj_dim and span_max_tokens must be > 0 when has_span_head is true");
        }
        if self.cal_a.len() != 3 || self.cal_b.len() != 3 {
            bail!(
                "Eg2Config cal_a/cal_b must have 3 elements (choice, score, noul), got {} and {}",
                self.cal_a.len(),
                self.cal_b.len()
            );
        }
        for (name, opt) in [
            ("vision_cal_a", &self.vision_cal_a),
            ("vision_cal_b", &self.vision_cal_b),
            ("audio_cal_a", &self.audio_cal_a),
            ("audio_cal_b", &self.audio_cal_b),
            ("omni_cal_a", &self.omni_cal_a),
            ("omni_cal_b", &self.omni_cal_b),
        ] {
            if let Some(vec) = opt {
                if vec.len() != 3 {
                    bail!(
                        "Eg2Config {name} must have 3 elements (choice, score, noul), got {}",
                        vec.len()
                    );
                }
            }
        }
        Ok(())
    }

    pub fn to_joint_head_config(&self) -> JointHeadConfig {
        JointHeadConfig {
            kind: default_head_kind(),
            hidden_size: self.text_hidden_size,
            num_layers: self.num_hidden_layers,
            width: self.head_width,
            sab_heads: self.sab_heads,
            sab_ffn: self.sab_ffn,
            scalar_mix_stride: self.scalar_mix_stride,
            use_scalar_mix: self.use_scalar_mix,
            per_type_scalar_mix: self.per_type_scalar_mix,
            scalar_mix_layer_indices: self.scalar_mix_layer_indices.clone(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Eg2PerLayerConfig {
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Eg2RopeSpec {
    #[serde(default = "default_eg2_rope_sliding")]
    pub rope_theta: f64,
    #[serde(default)]
    pub rope_type: Option<String>,
}

fn default_eg2_rope_sliding() -> f64 {
    10000.0
}
fn default_eg2_rope_full() -> f64 {
    1_000_000.0
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Eg2RopeParameters {
    #[serde(default)]
    pub full_attention: Option<Eg2RopeSpec>,
    #[serde(default)]
    pub sliding_attention: Option<Eg2RopeSpec>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Eg2TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub embedding_dim: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_eg2_text_hidden_size")]
    pub hidden_size_per_layer_input: usize,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub per_layer_config: HashMap<String, Eg2PerLayerConfig>,
    #[serde(default = "default_eg2_sliding_window")]
    pub sliding_window: usize,
    #[serde(default = "default_eg2_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub rope_parameters: Eg2RopeParameters,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub eos_token_id: Option<u32>,
    #[serde(default)]
    pub pad_token_id: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eg2LayerAttentionSpec {
    pub is_full_attention: bool,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_window: Option<usize>,
    pub rope_theta: f64,
}

impl Eg2TextConfig {
    /// Resolve per-layer heterogeneous attention dimensions (`5:1` sliding-512 vs full-262K MQA).
    pub fn layer_attention_spec(&self, idx: usize) -> Eg2LayerAttentionSpec {
        let is_full = self
            .layer_types
            .get(idx)
            .map(|t| t == "full_attention")
            .unwrap_or_else(|| idx % 6 == 5);
        let key_padded = format!("{idx:02}");
        let key_plain = idx.to_string();
        let override_cfg = self
            .per_layer_config
            .get(&key_padded)
            .or_else(|| self.per_layer_config.get(&key_plain));

        let head_dim = override_cfg
            .and_then(|c| c.head_dim)
            .unwrap_or(self.head_dim);
        let num_kv_heads = override_cfg
            .and_then(|c| c.num_key_value_heads)
            .unwrap_or(self.num_key_value_heads);
        let rope_theta = if is_full {
            self.rope_parameters
                .full_attention
                .as_ref()
                .map(|r| r.rope_theta)
                .unwrap_or_else(default_eg2_rope_full)
        } else {
            self.rope_parameters
                .sliding_attention
                .as_ref()
                .map(|r| r.rope_theta)
                .unwrap_or_else(default_eg2_rope_sliding)
        };

        Eg2LayerAttentionSpec {
            is_full_attention: is_full,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            sliding_window: if is_full {
                None
            } else {
                Some(self.sliding_window)
            },
            rope_theta,
        }
    }

    /// R5: Full-bidirectional EG2 disables prefix-isolated StatePrefixKv caching by default.
    pub fn supports_prefix_kv(&self) -> bool {
        false
    }
}

fn default_vis_inter() -> usize {
    3072
}
fn default_vis_layers() -> usize {
    16
}
fn default_vis_heads() -> usize {
    12
}
fn default_vis_head_dim() -> usize {
    64
}

#[derive(Debug, Clone, Deserialize)]
pub struct Eg2VisionConfig {
    pub hidden_size: usize,
    #[serde(default = "default_vis_inter")]
    pub intermediate_size: usize,
    #[serde(default = "default_vis_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_vis_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_vis_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_vis_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_eg2_pooling_kernel_size")]
    pub pooling_kernel_size: usize,
    #[serde(default)]
    pub default_output_length: usize,
    #[serde(default)]
    pub patch_size: usize,
    #[serde(default)]
    pub position_embedding_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub standardize: bool,
    #[serde(default)]
    pub rope_parameters: Option<Eg2RopeSpec>,
}

impl Eg2VisionConfig {
    pub fn patch_size_or_default(&self) -> usize {
        if self.patch_size == 0 {
            16
        } else {
            self.patch_size
        }
    }

    pub fn rope_theta(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .map(|r| r.rope_theta)
            .unwrap_or(100.0)
    }
}

fn default_audio_subsampling_channels() -> Vec<usize> {
    vec![128, 32]
}

fn default_audio_residual_weight() -> f64 {
    0.5
}

fn default_audio_invalid_logits_value() -> f64 {
    -1.0e9
}

fn default_audio_gradient_clipping() -> f64 {
    1.0e10
}

fn default_audio_hidden_act() -> String {
    "silu".to_string()
}

fn default_audio_layers() -> usize {
    12
}
fn default_audio_heads() -> usize {
    8
}
fn default_audio_conv_kernel() -> usize {
    5
}
fn default_audio_chunk_size() -> usize {
    12
}
fn default_audio_ctx_left() -> usize {
    13
}

#[derive(Debug, Clone, Deserialize)]
pub struct Eg2AudioConfig {
    pub hidden_size: usize,
    #[serde(default = "default_audio_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_audio_heads")]
    pub num_attention_heads: usize,
    pub output_proj_dims: usize,
    #[serde(default = "default_audio_conv_kernel")]
    pub conv_kernel_size: usize,
    #[serde(default = "default_audio_chunk_size")]
    pub attention_chunk_size: usize,
    #[serde(default = "default_audio_ctx_left")]
    pub attention_context_left: usize,
    #[serde(default)]
    pub attention_context_right: usize,
    #[serde(default)]
    pub attention_logit_cap: f64,
    #[serde(default = "default_audio_invalid_logits_value")]
    pub attention_invalid_logits_value: f64,
    #[serde(default)]
    pub use_clipped_linears: bool,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_audio_residual_weight")]
    pub residual_weight: f64,
    #[serde(default = "default_audio_gradient_clipping")]
    pub gradient_clipping: f64,
    #[serde(default = "default_audio_subsampling_channels")]
    pub subsampling_conv_channels: Vec<usize>,
    #[serde(default = "default_audio_hidden_act")]
    pub hidden_act: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Eg2BackboneConfig {
    pub model_type: String,
    pub text_config: Eg2TextConfig,
    pub vision_config: Eg2VisionConfig,
    pub audio_config: Eg2AudioConfig,
    #[serde(default)]
    pub boi_token_id: Option<u32>,
    #[serde(default)]
    pub eoi_token_id: Option<u32>,
    #[serde(default)]
    pub boa_token_id: Option<u32>,
    #[serde(default)]
    pub eoa_token_id: Option<u32>,
    #[serde(default)]
    pub image_token_id: Option<u32>,
    #[serde(default)]
    pub audio_token_id: Option<u32>,
}

/// Canonical HuggingFace `model_type` for single-checkpoint `Herb-150M + GE2` grafts.
pub const HERB_150M_GE2_GRAFT_MODEL_TYPE: &str = "herb_150m_ge2_graft";

/// Canonical HuggingFace `model_type` for single-piece `Herb-150M` + `EG2` dual-tower artifacts.
pub const HERB_DUAL_TOWER_MODEL_TYPE: &str = "herb_dual_tower";

/// Single-piece unified dual-tower configuration packing frozen `Herb-150M` (text fast path)
/// and `EG2` Omni (multimodal/box fast path) into one safetensors artifact.
#[derive(Debug, Clone, Deserialize)]
pub struct HerbDualTowerConfig {
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub text_tower_config: UltrabertConfig,
    pub joint_head_config: JointHeadConfig,
    pub eg2_config: Eg2Config,
    pub eg2_backbone_config: Eg2BackboneConfig,
    #[serde(default)]
    pub provenance: serde_json::Value,
}

impl HerbDualTowerConfig {
    pub fn validate(&self) -> Result<()> {
        if self.model_type != HERB_DUAL_TOWER_MODEL_TYPE {
            bail!(
                "expected model_type={HERB_DUAL_TOWER_MODEL_TYPE}, got {}",
                self.model_type
            );
        }
        if self.text_tower_config.hidden_size == 0 || self.text_tower_config.num_hidden_layers == 0 {
            bail!("herb_dual_tower requires non-zero text_tower_config dimensions");
        }
        self.eg2_config.validate()?;
        Ok(())
    }
}

/// Required subsystem tensor prefix groups inside a single-checkpoint `herb_150m_ge2_graft` archive.
///
/// Each entry is `(canonical_group_label, accepted_prefixes)`. The text trunk accepts either
/// `ultrabase` or `backbone` prefixes; all modal encoders, projectors, `SpatialBoxHeadV3`,
/// and `modality_cal` groups are mandatory.
pub const HERB_GRAFT_REQUIRED_TENSOR_PREFIX_GROUPS: &[(&str, &[&str])] = &[
    ("ultrabase/backbone", &["ultrabase", "backbone"]),
    ("gemma4_vision", &["gemma4_vision"]),
    ("gemma4_audio", &["gemma4_audio"]),
    ("vision_proj", &["vision_proj"]),
    ("audio_proj", &["audio_proj"]),
    ("box_head", &["box_head"]),
    ("modality_cal", &["modality_cal"]),
];

fn tensor_key_matches_prefix(key: &str, prefix: &str) -> bool {
    if key == prefix {
        return true;
    }
    key.strip_prefix(prefix)
        .is_some_and(|rest| rest.starts_with('.'))
}

/// Validate that a safetensors header key inventory contains every required subsystem
/// for a single-checkpoint `herb_150m_ge2_graft` release.
pub fn validate_graft_tensor_inventory<'a, I>(tensor_names: I) -> Result<()>
where
    I: IntoIterator<Item = &'a str>,
{
    let keys: Vec<&'a str> = tensor_names.into_iter().collect();
    if keys.is_empty() {
        bail!("herb_150m_ge2_graft tensor inventory is empty");
    }
    let mut missing: Vec<&'static str> = Vec::new();
    for &(label, aliases) in HERB_GRAFT_REQUIRED_TENSOR_PREFIX_GROUPS {
        let present = keys
            .iter()
            .any(|k| aliases.iter().any(|p| tensor_key_matches_prefix(k, p)));
        if !present {
            missing.push(label);
        }
    }
    if !missing.is_empty() {
        bail!(
            "herb_150m_ge2_graft missing required tensor prefix groups: {}",
            missing.join(", ")
        );
    }
    Ok(())
}

fn default_graft_audio_proj_in() -> usize {
    1536
}

fn default_graft_image_tokens() -> usize {
    280
}

fn default_graft_box_head_version() -> usize {
    3
}

fn default_one() -> usize {
    1
}

/// Single-checkpoint `Herb-150M + EG2 Modal Encoders` graft configuration (`HER-69`).
#[derive(Debug, Clone, Deserialize)]
pub struct Herb150mGe2GraftConfig {
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub text_config: UltrabertConfig,
    pub vision_config: Eg2VisionConfig,
    pub audio_config: Eg2AudioConfig,
    pub head_config: JointHeadConfig,
    #[serde(default)]
    pub decision_config: DecisionConfig,
    #[serde(default)]
    pub modality_lora: Option<crate::model::lora::ModalityLoRAConfig>,
    #[serde(default = "default_true")]
    pub text_pure_bit_invariant: bool,
    #[serde(default, alias = "use_mm_head")]
    pub has_mm_head: bool,
    #[serde(default = "default_true")]
    pub has_vision: bool,
    #[serde(default = "default_true")]
    pub has_audio: bool,
    #[serde(default = "default_true")]
    pub has_box_head: bool,
    #[serde(default = "default_graft_box_head_version")]
    pub box_head_version: usize,
    #[serde(default = "default_eg2_box_head_dim")]
    pub box_head_dim: usize,
    #[serde(default = "default_siglip_hidden")]
    pub vision_projector_in_dim: usize,
    #[serde(default = "default_siglip_hidden")]
    pub vision_projector_out_dim: usize,
    #[serde(default)]
    pub vision_proj_hidden_size: Option<usize>,
    #[serde(default = "default_graft_audio_proj_in")]
    pub audio_projector_in_dim: usize,
    #[serde(default = "default_siglip_hidden")]
    pub audio_projector_out_dim: usize,
    #[serde(default)]
    pub audio_proj_hidden_size: Option<usize>,
    #[serde(default = "default_one")]
    pub audio_pool_stride: usize,
    #[serde(default = "default_graft_image_tokens")]
    pub default_image_tokens: usize,
    #[serde(default)]
    pub cal_a: Option<Vec<f32>>,
    #[serde(default)]
    pub cal_b: Option<Vec<f32>>,
    #[serde(default = "default_cal")]
    pub vision_cal_a: Vec<f32>,
    #[serde(default = "default_cal")]
    pub vision_cal_b: Vec<f32>,
    #[serde(default = "default_cal")]
    pub audio_cal_a: Vec<f32>,
    #[serde(default = "default_cal")]
    pub audio_cal_b: Vec<f32>,
    #[serde(default = "default_cal")]
    pub omni_cal_a: Vec<f32>,
    #[serde(default = "default_cal")]
    pub omni_cal_b: Vec<f32>,
}

impl Herb150mGe2GraftConfig {
    /// Returns `true` when `has_media == false` requests must bypass modal encoders
    /// and disable `ModalityLoRA` to guarantee `0.000000` bit-invariance vs `Herb-150M`.
    pub fn requires_text_bypass_on_no_media(&self) -> bool {
        self.text_pure_bit_invariant
    }

    pub fn effective_vision_proj_hidden_size(&self) -> usize {
        self.vision_proj_hidden_size
            .unwrap_or(self.vision_projector_out_dim)
    }

    pub fn effective_audio_proj_hidden_size(&self) -> usize {
        self.audio_proj_hidden_size
            .unwrap_or(self.audio_projector_out_dim)
    }

    pub fn effective_cal_a(&self) -> &[f32] {
        self.cal_a
            .as_deref()
            .unwrap_or(self.decision_config.cal_a.as_slice())
    }

    pub fn effective_cal_b(&self) -> &[f32] {
        self.cal_b
            .as_deref()
            .unwrap_or(self.decision_config.cal_b.as_slice())
    }

    pub fn validate(&self) -> Result<()> {
        if self.model_type != HERB_150M_GE2_GRAFT_MODEL_TYPE {
            bail!(
                "expected model_type={HERB_150M_GE2_GRAFT_MODEL_TYPE}, got {}",
                self.model_type
            );
        }
        if !self.text_pure_bit_invariant {
            bail!("herb_150m_ge2_graft requires text_pure_bit_invariant=true");
        }
        if !self.has_vision || !self.has_audio {
            bail!("herb_150m_ge2_graft requires has_vision=true and has_audio=true");
        }
        if self.audio_pool_stride == 0 {
            bail!("herb_150m_ge2_graft requires audio_pool_stride > 0");
        }
        if self.text_config.num_hidden_layers == 0 || self.text_config.hidden_size == 0 {
            bail!("herb_150m_ge2_graft requires non-zero text_config dimensions");
        }
        if self.vision_projector_in_dim != self.vision_config.hidden_size
            || self.vision_projector_out_dim != self.text_config.hidden_size
        {
            bail!(
                "vision_proj dims ({} -> {}) must match vision hidden {} and text hidden {}",
                self.vision_projector_in_dim,
                self.vision_projector_out_dim,
                self.vision_config.hidden_size,
                self.text_config.hidden_size
            );
        }
        if self.audio_projector_in_dim != self.audio_config.output_proj_dims
            || self.audio_projector_out_dim != self.text_config.hidden_size
        {
            bail!(
                "audio_proj dims ({} -> {}) must match audio output_proj {} and text hidden {}",
                self.audio_projector_in_dim,
                self.audio_projector_out_dim,
                self.audio_config.output_proj_dims,
                self.text_config.hidden_size
            );
        }
        if self.head_config.hidden_size != self.text_config.hidden_size
            || self.head_config.num_layers != self.text_config.num_hidden_layers
        {
            bail!("head_config hidden_size/num_layers must match text_config");
        }
        if self.has_box_head && self.box_head_version != 3 {
            bail!(
                "herb_150m_ge2_graft SpatialBoxHeadV3 requires box_head_version=3, got {}",
                self.box_head_version
            );
        }
        if let Some(ref v) = self.cal_a {
            if v.len() != 3 {
                bail!("cal_a must have length 3, got {}", v.len());
            }
        }
        if let Some(ref v) = self.cal_b {
            if v.len() != 3 {
                bail!("cal_b must have length 3, got {}", v.len());
            }
        }
        for (name, vec) in [
            ("decision_config.cal_a", &self.decision_config.cal_a),
            ("decision_config.cal_b", &self.decision_config.cal_b),
            ("vision_cal_a", &self.vision_cal_a),
            ("vision_cal_b", &self.vision_cal_b),
            ("audio_cal_a", &self.audio_cal_a),
            ("audio_cal_b", &self.audio_cal_b),
            ("omni_cal_a", &self.omni_cal_a),
            ("omni_cal_b", &self.omni_cal_b),
        ] {
            if vec.len() != 3 {
                bail!("{name} must have length 3, got {}", vec.len());
            }
        }
        Ok(())
    }

    pub fn validate_tensor_inventory<'a, I>(&self, tensor_names: I) -> Result<()>
    where
        I: IntoIterator<Item = &'a str>,
    {
        self.validate()?;
        let keys: Vec<&'a str> = tensor_names.into_iter().collect();
        validate_graft_tensor_inventory(keys.iter().copied())?;
        if self.has_mm_head
            && !keys
                .iter()
                .any(|k| tensor_key_matches_prefix(k, "mm_head"))
        {
            bail!("herb_150m_ge2_graft has_mm_head=true requires mm_head.* tensor group");
        }
        Ok(())
    }
}

/// Resolved file handles for a two-tier `HerbEmbeddingGemma2` bundle
/// (`herb_eg2_config.json` + `herb_eg2_heads.safetensors` + `backbone/`).
#[derive(Debug, Clone)]
pub struct Eg2BundleFiles {
    pub herb_eg2_config_path: PathBuf,
    pub heads_safetensors: PathBuf,
    pub backbone_dir: PathBuf,
    pub backbone_config_path: PathBuf,
    pub backbone_safetensors: Vec<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct ModelFiles {
    pub is_multimodal: bool,
    pub model_family: ModelFamily,
    pub config_path: PathBuf,
    pub backbone_safetensors: Vec<PathBuf>,
    pub joint_head_config_path: Option<PathBuf>,
    pub joint_head_safetensors: Option<PathBuf>,
    pub tokenizer_path: PathBuf,
    pub eg2_tokenizer_path: Option<PathBuf>,
    pub decision_config_path: Option<PathBuf>,
    pub tokenizer_config_path: Option<PathBuf>,
    pub eg2_bundle: Option<Eg2BundleFiles>,
}

fn detect_config_family(config_path: &Path) -> Result<(bool, ModelFamily)> {
    let raw = std::fs::read_to_string(config_path)
        .with_context(|| format!("reading {}", config_path.display()))?;
    let val: Value = serde_json::from_str(&raw).context("parsing config.json")?;
    match val.get("model_type").and_then(|v| v.as_str()) {
        Some("herb_multimodal") => Ok((true, ModelFamily::HerbMultimodal)),
        Some(HERB_150M_GE2_GRAFT_MODEL_TYPE) => Ok((true, ModelFamily::Herb150mGe2Graft)),
        Some(HERB_DUAL_TOWER_MODEL_TYPE) => Ok((true, ModelFamily::HerbDualTower)),
        _ => Ok((false, ModelFamily::UltrabertText)),
    }
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

fn resolve_local_safetensors_in_dir(dir: &Path) -> Result<Vec<PathBuf>> {
    let single_weights = dir.join("model.safetensors");
    let index_file = dir.join("model.safetensors.index.json");
    if single_weights.is_file() {
        Ok(vec![single_weights])
    } else if index_file.is_file() {
        let idx: SafetensorsIndex = serde_json::from_str(
            &std::fs::read_to_string(&index_file)
                .with_context(|| format!("reading {}", index_file.display()))?,
        )?;
        let mut shard_names: Vec<String> = idx.weight_map.into_values().collect();
        shard_names.sort();
        shard_names.dedup();
        Ok(shard_names.into_iter().map(|s| dir.join(s)).collect())
    } else {
        bail!(
            "Could not find model.safetensors or model.safetensors.index.json in {}",
            dir.display()
        );
    }
}

impl ModelFiles {
    pub fn resolve(model_ref: &str) -> Result<Self> {
        let local = Path::new(model_ref);
        if local.is_dir() {
            return Self::from_local_dir(local);
        }
        Self::from_hf_hub(model_ref)
    }

    fn from_eg2_local_dir(dir: &Path) -> Result<Self> {
        let eg2_cfg_path = dir.join("herb_eg2_config.json");
        let heads_path = dir.join("herb_eg2_heads.safetensors");
        let backbone_dir = dir.join("backbone");
        let backbone_cfg_path = backbone_dir.join("config.json");
        for (label, p) in [
            ("herb_eg2_config.json", &eg2_cfg_path),
            ("herb_eg2_heads.safetensors", &heads_path),
            ("backbone/config.json", &backbone_cfg_path),
        ] {
            if !p.is_file() {
                bail!("Missing required EG2 file {label} in {}", dir.display());
            }
        }

        let root_tok = dir.join("tokenizer.json");
        let bb_tok = backbone_dir.join("tokenizer.json");
        let tokenizer_path = if root_tok.is_file() {
            root_tok
        } else if bb_tok.is_file() {
            bb_tok
        } else {
            bail!(
                "Missing required EG2 tokenizer.json (checked {} and {})",
                dir.join("tokenizer.json").display(),
                backbone_dir.join("tokenizer.json").display()
            );
        };

        let backbone_safetensors = resolve_local_safetensors_in_dir(&backbone_dir)?;
        let dc = dir.join("decision_config.json");
        let tc_root = dir.join("tokenizer_config.json");
        let tc_bb = backbone_dir.join("tokenizer_config.json");
        let tokenizer_config_path = if tc_root.is_file() {
            Some(tc_root)
        } else if tc_bb.is_file() {
            Some(tc_bb)
        } else {
            None
        };

        let bundle = Eg2BundleFiles {
            herb_eg2_config_path: eg2_cfg_path.clone(),
            heads_safetensors: heads_path.clone(),
            backbone_dir,
            backbone_config_path: backbone_cfg_path,
            backbone_safetensors: backbone_safetensors.clone(),
        };

        Ok(Self {
            is_multimodal: true,
            model_family: ModelFamily::HerbEmbeddingGemma2,
            config_path: eg2_cfg_path.clone(),
            backbone_safetensors,
            joint_head_config_path: Some(eg2_cfg_path),
            joint_head_safetensors: Some(heads_path),
            tokenizer_path,
            eg2_tokenizer_path: None,
            decision_config_path: dc.is_file().then_some(dc),
            tokenizer_config_path,
            eg2_bundle: Some(bundle),
        })
    }

    fn from_local_dir(dir: &Path) -> Result<Self> {
        if dir.join("herb_eg2_config.json").is_file() {
            return Self::from_eg2_local_dir(dir);
        }

        let config_path = dir.join("config.json");
        let tokenizer_path = dir.join("tokenizer.json");
        for (label, p) in [("config.json", &config_path), ("tokenizer.json", &tokenizer_path)] {
            if !p.is_file() {
                bail!("Missing required file {label} in {}", dir.display());
            }
        }

        let (is_multimodal, model_family) = detect_config_family(&config_path)?;
        let eg2_tokenizer_path = if model_family == ModelFamily::HerbDualTower {
            let eg2_tok = dir.join("eg2_tokenizer.json");
            if !eg2_tok.is_file() {
                bail!("Missing required file eg2_tokenizer.json in {}", dir.display());
            }
            Some(eg2_tok)
        } else {
            None
        };
        let (joint_head_config_path, joint_head_safetensors) = if is_multimodal {
            (None, None)
        } else {
            let jhc = dir.join("joint_head_config.json");
            let jhs = dir.join("joint_head.safetensors");
            for (label, p) in [
                ("joint_head_config.json", &jhc),
                ("joint_head.safetensors", &jhs),
            ] {
                if !p.is_file() {
                    bail!("Missing required file {label} in {}", dir.display());
                }
            }
            (Some(jhc), Some(jhs))
        };

        let backbone_safetensors = resolve_local_safetensors_in_dir(dir)?;
        let dc = dir.join("decision_config.json");
        let tc = dir.join("tokenizer_config.json");

        Ok(Self {
            is_multimodal,
            model_family,
            config_path,
            backbone_safetensors,
            joint_head_config_path,
            joint_head_safetensors,
            tokenizer_path,
            eg2_tokenizer_path,
            decision_config_path: dc.is_file().then_some(dc),
            tokenizer_config_path: tc.is_file().then_some(tc),
            eg2_bundle: None,
        })
    }

    fn resolve_hf_safetensors_with<F>(fetch: &F, prefix: &str) -> Result<Vec<PathBuf>>
    where
        F: Fn(&str) -> Result<PathBuf>,
    {
        let single_key = format!("{prefix}model.safetensors");
        let index_key = format!("{prefix}model.safetensors.index.json");
        match fetch(&single_key) {
            Ok(p) => Ok(vec![p]),
            Err(_) => {
                let index_path = fetch(&index_key).with_context(|| {
                    format!("downloading {single_key} or {index_key}")
                })?;
                let idx: SafetensorsIndex =
                    serde_json::from_str(&std::fs::read_to_string(&index_path)?)?;
                let mut shard_names: Vec<String> = idx.weight_map.into_values().collect();
                shard_names.sort();
                shard_names.dedup();
                let mut paths = Vec::with_capacity(shard_names.len());
                for name in shard_names {
                    let shard_key = format!("{prefix}{name}");
                    paths.push(fetch(&shard_key)?);
                }
                Ok(paths)
            }
        }
    }

    fn from_hf_hub(repo_id: &str) -> Result<Self> {
        let api = hf_hub::api::sync::Api::new().context("initializing hf-hub API")?;
        let repo = api.model(repo_id.to_string());
        let fetch = |key: &str| -> Result<PathBuf> {
            repo.get(key)
                .with_context(|| format!("downloading {key}"))
        };

        if let Ok(eg2_cfg_path) = repo.get("herb_eg2_config.json") {
            let heads_path = repo
                .get("herb_eg2_heads.safetensors")
                .context("downloading herb_eg2_heads.safetensors")?;
            let backbone_config_path = repo
                .get("backbone/config.json")
                .context("downloading backbone/config.json")?;
            let tokenizer_path = repo
                .get("tokenizer.json")
                .or_else(|_| repo.get("backbone/tokenizer.json"))
                .context("downloading tokenizer.json or backbone/tokenizer.json")?;
            let backbone_safetensors = Self::resolve_hf_safetensors_with(&fetch, "backbone/")?;
            let backbone_dir = backbone_config_path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."));
            let decision_config_path = repo.get("decision_config.json").ok();
            let tokenizer_config_path = repo
                .get("tokenizer_config.json")
                .or_else(|_| repo.get("backbone/tokenizer_config.json"))
                .ok();
            let bundle = Eg2BundleFiles {
                herb_eg2_config_path: eg2_cfg_path.clone(),
                heads_safetensors: heads_path.clone(),
                backbone_dir,
                backbone_config_path,
                backbone_safetensors: backbone_safetensors.clone(),
            };
            return Ok(Self {
                is_multimodal: true,
                model_family: ModelFamily::HerbEmbeddingGemma2,
                config_path: eg2_cfg_path.clone(),
                backbone_safetensors,
                joint_head_config_path: Some(eg2_cfg_path),
                joint_head_safetensors: Some(heads_path),
                tokenizer_path,
                eg2_tokenizer_path: None,
                decision_config_path,
                tokenizer_config_path,
                eg2_bundle: Some(bundle),
            });
        }

        let config_path = repo.get("config.json").context("downloading config.json")?;
        let (is_multimodal, model_family) = detect_config_family(&config_path)?;
        let tokenizer_path = repo
            .get("tokenizer.json")
            .context("downloading tokenizer.json")?;
        let eg2_tokenizer_path = if model_family == ModelFamily::HerbDualTower {
            Some(
                repo.get("eg2_tokenizer.json")
                    .context("downloading eg2_tokenizer.json")?,
            )
        } else {
            None
        };

        let (joint_head_config_path, joint_head_safetensors) = if is_multimodal {
            (None, None)
        } else {
            let jhc = repo
                .get("joint_head_config.json")
                .context("downloading joint_head_config.json")?;
            let jhs = repo
                .get("joint_head.safetensors")
                .context("downloading joint_head.safetensors")?;
            (Some(jhc), Some(jhs))
        };

        let backbone_safetensors = Self::resolve_hf_safetensors_with(&fetch, "")?;
        let decision_config_path = repo.get("decision_config.json").ok();
        let tokenizer_config_path = repo.get("tokenizer_config.json").ok();

        Ok(Self {
            is_multimodal,
            model_family,
            config_path,
            backbone_safetensors,
            joint_head_config_path,
            joint_head_safetensors,
            tokenizer_path,
            eg2_tokenizer_path,
            decision_config_path,
            tokenizer_config_path,
            eg2_bundle: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_eg2_config_json() -> &'static str {
        r#"{
          "model_type": "herb_embeddinggemma2",
          "backbone_name_or_path": "google/embeddinggemma-2",
          "text_hidden_size": 512,
          "embedding_dim": 768,
          "num_hidden_layers": 24,
          "vision_hidden_size": 768,
          "pooling_kernel_size": 3,
          "head_width": 384,
          "sab_heads": 6,
          "sab_ffn": 768,
          "scalar_mix_stride": 2,
          "use_scalar_mix": true,
          "per_type_scalar_mix": false,
          "init_scale": 12.0,
          "box_head_dim": 256,
          "has_box_head": true,
          "cal_a": [0.0, 0.0, 0.0],
          "cal_b": [0.0, 0.0, 0.0]
        }"#
    }

    fn sample_eg2_backbone_config_json() -> &'static str {
        r#"{
          "model_type": "embedding_gemma2",
          "boi_token_id": 255999,
          "boa_token_id": 256000,
          "image_token_id": 258880,
          "audio_token_id": 258881,
          "eoi_token_id": 258882,
          "eoa_token_id": 258883,
          "text_config": {
            "vocab_size": 262144,
            "hidden_size": 512,
            "embedding_dim": 768,
            "intermediate_size": 2048,
            "num_hidden_layers": 24,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "hidden_size_per_layer_input": 512,
            "sliding_window": 512,
            "max_position_embeddings": 262144,
            "layer_types": [
              "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
              "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
              "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
              "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"
            ],
            "per_layer_config": {
              "05": {"head_dim": 512, "num_key_value_heads": 1},
              "11": {"head_dim": 512, "num_key_value_heads": 1},
              "17": {"head_dim": 512, "num_key_value_heads": 1},
              "23": {"head_dim": 512, "num_key_value_heads": 1}
            },
            "rope_parameters": {
              "full_attention": {"rope_theta": 1000000.0, "rope_type": "default"},
              "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
            }
          },
          "vision_config": {
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_hidden_layers": 16,
            "num_attention_heads": 12,
            "num_key_value_heads": 12,
            "head_dim": 64,
            "pooling_kernel_size": 3,
            "default_output_length": 280,
            "patch_size": 16,
            "position_embedding_size": 10240
          },
          "audio_config": {
            "hidden_size": 1024,
            "num_hidden_layers": 12,
            "num_attention_heads": 8,
            "output_proj_dims": 1536,
            "conv_kernel_size": 5,
            "attention_chunk_size": 12,
            "attention_context_left": 13,
            "attention_context_right": 0,
            "attention_logit_cap": 50.0,
            "use_clipped_linears": true
          }
        }"#
    }

    #[test]
    fn test_eg2_config_heterogeneous_layers_and_joint_head() -> Result<()> {
        let eg2: Eg2Config = serde_json::from_str(sample_eg2_config_json())?;
        eg2.validate()?;
        assert_eq!(eg2.pooling_kernel_size, 3);
        let jhc = eg2.to_joint_head_config();
        assert_eq!(jhc.hidden_size, 512);
        assert_eq!(jhc.num_layers, 24);
        assert_eq!(jhc.selected_indices().len(), 12);
        assert!(!jhc.per_type_scalar_mix);

        let bb: Eg2BackboneConfig = serde_json::from_str(sample_eg2_backbone_config_json())?;
        assert_eq!(bb.model_type, "embedding_gemma2");
        assert!(!bb.text_config.supports_prefix_kv());

        let l0 = bb.text_config.layer_attention_spec(0);
        assert!(!l0.is_full_attention);
        assert_eq!(l0.head_dim, 256);
        assert_eq!(l0.num_key_value_heads, 2);
        assert_eq!(l0.sliding_window, Some(512));
        assert_eq!(l0.rope_theta, 10000.0);

        for full_idx in [5, 11, 17, 23] {
            let lf = bb.text_config.layer_attention_spec(full_idx);
            assert!(lf.is_full_attention);
            assert_eq!(lf.head_dim, 512);
            assert_eq!(lf.num_key_value_heads, 1);
            assert_eq!(lf.sliding_window, None);
            assert_eq!(lf.rope_theta, 1_000_000.0);
        }
        Ok(())
    }

    #[test]
    fn test_model_files_discovers_two_tier_eg2_bundle_single_and_sharded() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let bb_dir = root.join("backbone");
        std::fs::create_dir_all(&bb_dir)?;

        std::fs::write(root.join("herb_eg2_config.json"), sample_eg2_config_json())?;
        std::fs::write(root.join("herb_eg2_heads.safetensors"), b"stub-heads")?;
        std::fs::write(bb_dir.join("config.json"), sample_eg2_backbone_config_json())?;
        std::fs::write(bb_dir.join("model.safetensors"), b"stub-bb")?;
        std::fs::write(bb_dir.join("tokenizer.json"), b"{}")?;

        let files = ModelFiles::resolve(&root.to_string_lossy())?;
        assert_eq!(files.model_family, ModelFamily::HerbEmbeddingGemma2);
        assert!(files.is_multimodal);
        let bundle = files.eg2_bundle.as_ref().expect("expected eg2_bundle");
        assert_eq!(bundle.heads_safetensors, root.join("herb_eg2_heads.safetensors"));
        assert_eq!(bundle.backbone_safetensors, vec![bb_dir.join("model.safetensors")]);
        assert_eq!(files.tokenizer_path, bb_dir.join("tokenizer.json"));

        // Verify sharded backbone index resolution when model.safetensors is replaced by index JSON.
        std::fs::remove_file(bb_dir.join("model.safetensors"))?;
        std::fs::write(bb_dir.join("model-00001-of-00002.safetensors"), b"s1")?;
        std::fs::write(bb_dir.join("model-00002-of-00002.safetensors"), b"s2")?;
        std::fs::write(
            bb_dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#,
        )?;
        let sharded = ModelFiles::resolve(&root.to_string_lossy())?;
        let sb = sharded.eg2_bundle.as_ref().unwrap();
        assert_eq!(
            sb.backbone_safetensors,
            vec![
                bb_dir.join("model-00001-of-00002.safetensors"),
                bb_dir.join("model-00002-of-00002.safetensors"),
            ]
        );

        // Missing heads file must fail closed.
        std::fs::remove_file(root.join("herb_eg2_heads.safetensors"))?;
        assert!(ModelFiles::resolve(&root.to_string_lossy()).is_err());
        Ok(())
    }

    #[test]
    fn test_eg2_span_config_defaults_and_unified_omni_aliases() -> Result<()> {
        let eg2: Eg2Config = serde_json::from_str(sample_eg2_config_json())?;
        assert!(!eg2.has_span_head);
        assert_eq!(eg2.span_proj_dim, 192);
        assert_eq!(eg2.span_max_tokens, 64);

        let caps = ModelCapabilities {
            vision: true,
            audio: true,
            box_head: true,
            span: false,
            router: false,
            guardrail_tool: false,
        };
        let dec = DecisionConfig {
            backbone_id: Some("herb-eg2-omni".to_string()),
            ..Default::default()
        };
        let catalog = ModelCatalog::from_config_and_env_with_caps(
            "/tmp/eg2-ckpt",
            &dec,
            caps,
            None,
            None,
            None,
            None,
            false,
        );
        assert_eq!(catalog.model_name, "herb-omni");
        for alias in [
            "herb-omni",
            "herb-omni-v3",
            "herb-omni-v3-latest",
            "ericlewis/herb-omni-v3",
            "herb-omni-next",
            "herb-omni-v4",
            "herb-omni-v4-latest",
            "ericlewis/herb-omni-next",
            "ericlewis/herb-omni-v4",
            "herb-150m",
            "herb-latest",
        ] {
            assert!(catalog.is_accepted(alias), "expected omni alias {alias} to be accepted");
        }
        assert!(!catalog.is_accepted("herb-380m"));
        assert!(!catalog.is_accepted("nonexistent-model"));
        assert!(!catalog.entries.iter().any(|e| e.name == "herb-380m"));
        assert!(!catalog.entries.iter().any(|e| e.name == "herb-omni-next"));

        // Explicit --model-name herb-omni-next preserves parity across catalog & omni aliases
        let next_catalog = ModelCatalog::from_config_and_env_with_caps(
            "ericlewis/herb-omni-next",
            &dec,
            caps,
            Some("herb-omni-next"),
            Some("herb-omni-v4,herb-omni-v3"),
            None,
            None,
            false,
        );
        assert_eq!(next_catalog.model_name, "herb-omni-next");
        for alias in [
            "herb-omni-next",
            "ericlewis/herb-omni-next",
            "herb-omni-v4",
            "herb-omni-v3",
            "herb-omni",
            "herb-150m",
        ] {
            assert!(next_catalog.is_accepted(alias), "expected next_catalog alias {alias}");
        }
        assert!(!next_catalog.is_accepted("herb-380m"));
        Ok(())
    }

    fn sample_herb_150m_ge2_graft_config_json() -> &'static str {
        r#"{
          "model_type": "herb_150m_ge2_graft",
          "architectures": ["Herb150mGe2GraftForDecisions"],
          "text_pure_bit_invariant": true,
          "has_vision": true,
          "has_audio": true,
          "has_box_head": true,
          "box_head_version": 3,
          "box_head_dim": 256,
          "vision_projector_in_dim": 768,
          "vision_projector_out_dim": 768,
          "audio_projector_in_dim": 1536,
          "audio_projector_out_dim": 768,
          "default_image_tokens": 280,
          "text_config": {
            "vocab_size": 50368,
            "hidden_size": 768,
            "intermediate_size": 1024,
            "num_hidden_layers": 24,
            "num_attention_heads": 6,
            "head_dim": 128
          },
          "vision_config": {
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_hidden_layers": 16,
            "num_attention_heads": 12,
            "num_key_value_heads": 12,
            "head_dim": 64,
            "pooling_kernel_size": 3,
            "default_output_length": 280,
            "patch_size": 16,
            "position_embedding_size": 10240
          },
          "audio_config": {
            "hidden_size": 1024,
            "num_hidden_layers": 12,
            "num_attention_heads": 8,
            "output_proj_dims": 1536,
            "conv_kernel_size": 5,
            "attention_chunk_size": 12,
            "attention_context_left": 13,
            "attention_context_right": 0,
            "attention_logit_cap": 50.0,
            "use_clipped_linears": true
          },
          "head_config": {
            "kind": "hybrid_sab",
            "hidden_size": 768,
            "num_layers": 24,
            "width": 384,
            "sab_heads": 6,
            "sab_ffn": 768,
            "scalar_mix_stride": 2
          },
          "decision_config": {
            "backbone_id": "ericlewis/herb-150m",
            "release_date": "2026-12-05",
            "cal_a": [0.05, 0.0, 0.0],
            "cal_b": [0.0, 0.0, 0.0]
          },
          "modality_lora": {
            "rank": 16,
            "alpha": 16.0
          },
          "vision_cal_a": [0.0, 0.02, 0.0],
          "vision_cal_b": [0.0, 0.0, 0.0],
          "audio_cal_a": [0.0, 0.04, 0.0],
          "audio_cal_b": [0.0, 0.0, 0.0],
          "omni_cal_a": [0.0, 0.06, 0.0],
          "omni_cal_b": [0.0, 0.0, 0.0]
        }"#
    }

    #[test]
    fn test_herb_150m_ge2_graft_config_validation_and_prefix_inventory() -> Result<()> {
        let cfg: Herb150mGe2GraftConfig =
            serde_json::from_str(sample_herb_150m_ge2_graft_config_json())?;
        cfg.validate()?;
        assert!(cfg.requires_text_bypass_on_no_media());

        let base_prefixes = [
            "gemma4_vision.layers.0.self_attn.q_proj.weight",
            "gemma4_audio.layers.0.feed_forward1.linear.weight",
            "vision_proj.weight",
            "audio_proj.weight",
            "box_head.mask_head.0.weight",
            "modality_cal.vision_cal_a",
            "head.lin_readout.weight",
        ];

        // Accepts both ultrabase.* and backbone.* text trunk prefix variants.
        for trunk_key in [
            "ultrabase.layers.0.self_attn.q_proj.weight",
            "backbone.layers.0.self_attn.q_proj.weight",
        ] {
            let mut keys = vec![trunk_key];
            keys.extend_from_slice(&base_prefixes);
            cfg.validate_tensor_inventory(keys)?;
        }

        // Dropping any one required prefix group must fail closed and report the missing group.
        let full_keys = [
            ("ultrabase/backbone", "backbone.layers.0.self_attn.q_proj.weight"),
            ("gemma4_vision", "gemma4_vision.layers.0.self_attn.q_proj.weight"),
            ("gemma4_audio", "gemma4_audio.layers.0.feed_forward1.linear.weight"),
            ("vision_proj", "vision_proj.weight"),
            ("audio_proj", "audio_proj.weight"),
            ("box_head", "box_head.mask_head.0.weight"),
            ("modality_cal", "modality_cal.vision_cal_a"),
        ];
        for &(omitted_group, _) in &full_keys {
            let subset = full_keys
                .iter()
                .filter(|&&(group, _)| group != omitted_group)
                .map(|&(_, key)| key);
            let err = validate_graft_tensor_inventory(subset)
                .expect_err("missing prefix group should fail validation");
            let msg = format!("{err:#}");
            assert!(
                msg.contains(omitted_group),
                "expected missing group '{omitted_group}' in error, got: {msg}"
            );
        }

        // has_mm_head defaults to false for v1 compatibility, supports use_mm_head alias,
        // and validate_tensor_inventory fails closed when has_mm_head=true lacks mm_head.*.
        assert!(!cfg.has_mm_head);
        let mut mm_cfg = cfg.clone();
        mm_cfg.has_mm_head = true;
        let keys_without_mm: Vec<&str> = full_keys.iter().map(|&(_, k)| k).collect();
        let err_missing_mm = mm_cfg
            .validate_tensor_inventory(keys_without_mm.iter().copied())
            .expect_err("has_mm_head=true without mm_head.* must fail validation");
        assert!(format!("{err_missing_mm:#}").contains("mm_head"));
        let mut keys_with_mm = keys_without_mm;
        keys_with_mm.push("mm_head.lin_readout.weight");
        mm_cfg.validate_tensor_inventory(keys_with_mm)?;

        let mut mm_alias_json: serde_json::Value =
            serde_json::from_str(sample_herb_150m_ge2_graft_config_json())?;
        mm_alias_json["use_mm_head"] = serde_json::Value::Bool(true);
        let mm_alias_cfg: Herb150mGe2GraftConfig = serde_json::from_value(mm_alias_json)?;
        assert!(mm_alias_cfg.has_mm_head);

        // Invalid text_pure_bit_invariant or mismatched projector dimensions fail validation.
        let mut bad_cfg = cfg.clone();
        bad_cfg.text_pure_bit_invariant = false;
        assert!(bad_cfg.validate().is_err());

        let mut bad_proj = cfg.clone();
        bad_proj.vision_projector_out_dim = 512;
        assert!(bad_proj.validate().is_err());

        let mut bad_cal = cfg;
        bad_cal.omni_cal_a = vec![0.0, 0.0];
        assert!(bad_cal.validate().is_err());
        Ok(())
    }

    #[test]
    fn test_herb_150m_ge2_graft_model_files_catalog_and_zero_lora_text_invariance() -> Result<()> {
        use crate::model::lora::{ModalityLoRALinear, ModalityLoRAWeights};
        use candle_core::{Device, Tensor};
        use candle_nn::{Linear, Module};

        // 1. ModelFiles single-checkpoint resolution (no separate joint_head files required).
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        std::fs::write(
            root.join("config.json"),
            sample_herb_150m_ge2_graft_config_json(),
        )?;
        std::fs::write(root.join("tokenizer.json"), b"{}")?;
        std::fs::write(root.join("model.safetensors"), b"stub-graft-single")?;

        let files = ModelFiles::resolve(&root.to_string_lossy())?;
        assert_eq!(files.model_family, ModelFamily::Herb150mGe2Graft);
        assert!(files.is_multimodal);
        assert!(files.joint_head_config_path.is_none());
        assert!(files.joint_head_safetensors.is_none());
        assert_eq!(files.backbone_safetensors, vec![root.join("model.safetensors")]);

        // 2. Sharded model.safetensors.index.json resolution for single-checkpoint graft.
        std::fs::remove_file(root.join("model.safetensors"))?;
        std::fs::write(root.join("model-00001-of-00002.safetensors"), b"s1")?;
        std::fs::write(root.join("model-00002-of-00002.safetensors"), b"s2")?;
        std::fs::write(
            root.join("model.safetensors.index.json"),
            r#"{"weight_map":{"backbone.layers.0.weight":"model-00001-of-00002.safetensors","gemma4_vision.layers.0.weight":"model-00002-of-00002.safetensors"}}"#,
        )?;
        let sharded = ModelFiles::resolve(&root.to_string_lossy())?;
        assert_eq!(sharded.model_family, ModelFamily::Herb150mGe2Graft);
        assert_eq!(
            sharded.backbone_safetensors,
            vec![
                root.join("model-00001-of-00002.safetensors"),
                root.join("model-00002-of-00002.safetensors"),
            ]
        );

        // 3. Catalog resolution parity for herb-omni-graft and herb-omni-next.
        let cfg: Herb150mGe2GraftConfig =
            serde_json::from_str(sample_herb_150m_ge2_graft_config_json())?;
        let caps = ModelCapabilities {
            vision: cfg.has_vision,
            audio: cfg.has_audio,
            box_head: cfg.has_box_head,
            span: false,
            router: false,
            guardrail_tool: false,
        };
        let graft_catalog = ModelCatalog::from_config_and_env_with_caps(
            "ericlewis/herb-omni-graft",
            &cfg.decision_config,
            caps,
            Some("herb-omni-graft"),
            Some("herb-omni-next"),
            None,
            None,
            false,
        );
        assert_eq!(graft_catalog.model_name, "herb-omni-graft");
        for alias in [
            "herb-omni-graft",
            "herb-omni-graft-latest",
            "ericlewis/herb-omni-graft",
            "herb-omni-next",
            "ericlewis/herb-omni-next",
            "herb-omni-v3",
            "herb-omni",
            "herb-150m",
        ] {
            assert!(graft_catalog.is_accepted(alias), "expected alias {alias}");
        }
        assert!(!graft_catalog.is_accepted("herb-380m"));

        // 4. Pure-text zero-LoRA fast-path invariance (0.000000 max abs diff vs Herb-150M linear).
        assert!(cfg.requires_text_bypass_on_no_media());
        let lora_cfg = cfg
            .modality_lora
            .as_ref()
            .expect("expected graft modality_lora config");
        let dev = Device::Cpu;
        let h = 16usize;
        let w = Tensor::randn(0.0f32, 0.5, (h, h), &dev)?;
        let a = Tensor::randn(0.0f32, 0.25, (lora_cfg.rank, h), &dev)?;
        let lb = Tensor::randn(0.0f32, 0.25, (h, lora_cfg.rank), &dev)?;
        let base = Linear::new(w, None);
        let lora = ModalityLoRAWeights::new(a, lb, h, h, lora_cfg.rank, lora_cfg.alpha)?;
        let mod_lin = ModalityLoRALinear::from_parts(base.clone(), Some(lora), false)?;

        let x = Tensor::randn(0.0f32, 1.0, (2, 6, h), &dev)?;
        let base_out = base.forward(&x)?;
        let pure_text_out = mod_lin.forward(&x, !cfg.requires_text_bypass_on_no_media())?;
        let text_diff = (&pure_text_out - &base_out)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(
            text_diff, 0.0,
            "has_media=false pure-text graft bypass must yield exact 0.000000 diff"
        );

        let mm_out = mod_lin.forward(&x, true)?;
        let mm_diff = (&mm_out - &base_out)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(mm_diff > 1e-4, "has_media=true must engage ModalityLoRA");
        Ok(())
    }

    #[test]
    fn test_herb_dual_tower_config_discovery_and_aliases() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let dual_cfg = serde_json::json!({
            "model_type": HERB_DUAL_TOWER_MODEL_TYPE,
            "architectures": ["HerbDualTowerForDecisions"],
            "text_tower_config": {
                "vocab_size": 64,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 8
            },
            "joint_head_config": {
                "kind": "hybrid_sab",
                "hidden_size": 16,
                "num_layers": 4,
                "width": 16,
                "sab_heads": 2,
                "sab_ffn": 32,
                "scalar_mix_stride": 2,
                "use_scalar_mix": true,
                "per_type_scalar_mix": true
            },
            "eg2_config": serde_json::from_str::<Value>(sample_eg2_config_json())?,
            "eg2_backbone_config": serde_json::from_str::<Value>(sample_eg2_backbone_config_json())?
        });
        std::fs::write(root.join("config.json"), serde_json::to_string(&dual_cfg)?)?;
        std::fs::write(root.join("tokenizer.json"), b"{}")?;
        std::fs::write(root.join("model.safetensors"), b"stub-dual")?;

        // Missing eg2_tokenizer.json must fail closed.
        assert!(ModelFiles::resolve(&root.to_string_lossy()).is_err());

        std::fs::write(root.join("eg2_tokenizer.json"), b"{}")?;
        let files = ModelFiles::resolve(&root.to_string_lossy())?;
        assert_eq!(files.model_family, ModelFamily::HerbDualTower);
        assert!(files.is_multimodal);
        assert_eq!(files.eg2_tokenizer_path, Some(root.join("eg2_tokenizer.json")));

        let parsed: HerbDualTowerConfig =
            serde_json::from_str(&std::fs::read_to_string(root.join("config.json"))?)?;
        parsed.validate()?;

        let caps = ModelCapabilities {
            vision: true,
            audio: true,
            box_head: true,
            span: false,
            router: false,
            guardrail_tool: false,
        };
        let cat = ModelCatalog::from_config_and_env_with_caps(
            "ericlewis/herb-omni-dual",
            &DecisionConfig::default(),
            caps,
            Some("herb-omni-dual"),
            None,
            None,
            None,
            false,
        );
        for alias in ["herb-omni-dual", "herb-omni-dual-latest", "herb-dual", "herb-omni", "herb-150m"] {
            assert!(cat.is_accepted(alias), "expected dual alias {alias}");
        }
        assert!(!cat.is_accepted("herb-380m"));
        Ok(())
    }
}
