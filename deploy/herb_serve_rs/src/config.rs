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
        let backbone_id = decision_cfg
            .backbone_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                if model_ref.contains('/') && !model_ref.starts_with('/') {
                    Some(model_ref.to_string())
                } else {
                    None
                }
            });

        let model_name = cli_model_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                backbone_id
                    .as_deref()
                    .and_then(|b| b.rsplit('/').next())
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            })
            .unwrap_or_else(|| "herb-150m".to_string());

        let description = cli_model_description
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                format!("{model_name} typed decision model (noul, choice, score).")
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
        if let Some(ref b) = backbone_id {
            alias_candidates.push(b.clone());
        }
        alias_candidates.push("herb-latest".to_string());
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

        Self {
            model_name,
            entries,
            accepted_names: seen,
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
    pub config_path: PathBuf,
    pub backbone_safetensors: Vec<PathBuf>,
    pub joint_head_config_path: PathBuf,
    pub joint_head_safetensors: PathBuf,
    pub tokenizer_path: PathBuf,
    pub decision_config_path: Option<PathBuf>,
    pub tokenizer_config_path: Option<PathBuf>,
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
        let joint_head_config_path = dir.join("joint_head_config.json");
        let joint_head_safetensors = dir.join("joint_head.safetensors");
        let tokenizer_path = dir.join("tokenizer.json");

        for (label, p) in [
            ("config.json", &config_path),
            ("joint_head_config.json", &joint_head_config_path),
            ("joint_head.safetensors", &joint_head_safetensors),
            ("tokenizer.json", &tokenizer_path),
        ] {
            if !p.is_file() {
                bail!("Missing required file {label} in {}", dir.display());
            }
        }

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
        let joint_head_config_path = repo
            .get("joint_head_config.json")
            .context("downloading joint_head_config.json")?;
        let joint_head_safetensors = repo
            .get("joint_head.safetensors")
            .context("downloading joint_head.safetensors")?;
        let tokenizer_path = repo
            .get("tokenizer.json")
            .context("downloading tokenizer.json")?;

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
