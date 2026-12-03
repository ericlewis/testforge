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

#[derive(Debug, Clone)]
pub struct ModelFiles {
    pub is_multimodal: bool,
    pub config_path: PathBuf,
    pub backbone_safetensors: Vec<PathBuf>,
    pub joint_head_config_path: Option<PathBuf>,
    pub joint_head_safetensors: Option<PathBuf>,
    pub tokenizer_path: PathBuf,
    pub decision_config_path: Option<PathBuf>,
    pub tokenizer_config_path: Option<PathBuf>,
}

fn detect_multimodal_config(config_path: &Path) -> Result<bool> {
    let raw = std::fs::read_to_string(config_path)
        .with_context(|| format!("reading {}", config_path.display()))?;
    let val: Value = serde_json::from_str(&raw).context("parsing config.json")?;
    Ok(val.get("model_type").and_then(|v| v.as_str()) == Some("herb_multimodal"))
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

impl ModelFiles {
    pub fn resolve(model_ref: &str) -> Result<Self> {
        let local = Path::new(model_ref);
        if local.is_dir() {
            return Self::from_local_dir(local);
        }
        Self::from_hf_hub(model_ref)
    }

    fn from_local_dir(dir: &Path) -> Result<Self> {
        let config_path = dir.join("config.json");
        let tokenizer_path = dir.join("tokenizer.json");
        for (label, p) in [("config.json", &config_path), ("tokenizer.json", &tokenizer_path)] {
            if !p.is_file() {
                bail!("Missing required file {label} in {}", dir.display());
            }
        }

        let is_multimodal = detect_multimodal_config(&config_path)?;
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

        let single_weights = dir.join("model.safetensors");
        let index_file = dir.join("model.safetensors.index.json");
        let backbone_safetensors = if single_weights.is_file() {
            vec![single_weights]
        } else if index_file.is_file() {
            let idx: SafetensorsIndex = serde_json::from_str(
                &std::fs::read_to_string(&index_file)
                    .with_context(|| format!("reading {}", index_file.display()))?,
            )?;
            let mut shard_names: Vec<String> = idx.weight_map.into_values().collect();
            shard_names.sort();
            shard_names.dedup();
            shard_names.into_iter().map(|s| dir.join(s)).collect()
        } else {
            bail!(
                "Could not find model.safetensors or model.safetensors.index.json in {}",
                dir.display()
            );
        };

        let dc = dir.join("decision_config.json");
        let tc = dir.join("tokenizer_config.json");

        Ok(Self {
            is_multimodal,
            config_path,
            backbone_safetensors,
            joint_head_config_path,
            joint_head_safetensors,
            tokenizer_path,
            decision_config_path: dc.is_file().then_some(dc),
            tokenizer_config_path: tc.is_file().then_some(tc),
        })
    }

    fn from_hf_hub(repo_id: &str) -> Result<Self> {
        let api = hf_hub::api::sync::Api::new().context("initializing hf-hub API")?;
        let repo = api.model(repo_id.to_string());

        let config_path = repo.get("config.json").context("downloading config.json")?;
        let is_multimodal = detect_multimodal_config(&config_path)?;
        let tokenizer_path = repo
            .get("tokenizer.json")
            .context("downloading tokenizer.json")?;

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

        let backbone_safetensors = match repo.get("model.safetensors") {
            Ok(p) => vec![p],
            Err(_) => {
                let index_path = repo
                    .get("model.safetensors.index.json")
                    .context("downloading model.safetensors or model.safetensors.index.json")?;
                let idx: SafetensorsIndex =
                    serde_json::from_str(&std::fs::read_to_string(&index_path)?)?;
                let mut shard_names: Vec<String> = idx.weight_map.into_values().collect();
                shard_names.sort();
                shard_names.dedup();
                let mut paths = Vec::with_capacity(shard_names.len());
                for name in shard_names {
                    paths.push(
                        repo.get(&name)
                            .with_context(|| format!("downloading shard {name}"))?,
                    );
                }
                paths
            }
        };

        let decision_config_path = repo.get("decision_config.json").ok();
        let tokenizer_config_path = repo.get("tokenizer_config.json").ok();

        Ok(Self {
            is_multimodal,
            config_path,
            backbone_safetensors,
            joint_head_config_path,
            joint_head_safetensors,
            tokenizer_path,
            decision_config_path,
            tokenizer_config_path,
        })
    }
}
