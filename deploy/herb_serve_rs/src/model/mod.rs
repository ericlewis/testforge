pub mod audio;
pub mod audio_fusion;
pub mod box_head;
pub mod eg2_audio;
pub mod eg2_omni;
pub mod eg2_text;
pub mod eg2_vision;
pub mod head;
pub mod herb_150m_ge2_graft;
pub mod lora;
pub mod media_cache;
pub mod nn_ops;
pub mod omni_v3;
pub mod quant;
pub mod span_head;
pub mod ultrabert;
pub mod vision;
pub mod vision_fusion;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use indexmap::IndexMap;
use serde_json::Value;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::config::{
    DecisionConfig, Herb150mGe2GraftConfig, HerbDualTowerConfig, HerbMultimodalConfig,
    JointHeadConfig, ModelCapabilities, ModelCatalog, ModelFamily, ModelFiles, TokenizerConfig,
    UltrabertConfig,
};
use crate::media::{
    dasheng_log_mel_single, eg2_log_mel_single, preprocess_siglip2_naflex_image, DecodedAudio,
    PreprocessedImage,
};
use crate::model::audio::{DashengAudioEncoder, DashengAudioProjector};
use crate::model::audio_fusion::AudioCrossAttnBridge;
use crate::model::box_head::{BoxPrediction, SpatialBoxHead};
use crate::model::eg2_omni::Eg2OmniRuntime;
use crate::model::eg2_vision::preprocess_eg2_image_bytes;
use crate::model::head::HybridSetAttentionHead;
use crate::model::herb_150m_ge2_graft::{Herb150mGe2GraftLoaded, Herb150mGe2GraftMedia};
#[cfg(feature = "flash-attn")]
use crate::model::media_cache::{prefix_kv_cache_from_env, prefix_kv_cache_key, PrefixKvCache};
use crate::model::media_cache::MediaContextCache;
use crate::model::omni_v3::{
    EarlyInlineMediaConfig, FusionMode, MediaModality, MediaSpan, PlaceholderSpan, SpatialBoxHeadV3,
};
use crate::model::span_head::{
    decode_spans, DecodeOptions, LoraPair, OffsetUnit, SpanAdapterWeights, SpanAnswer,
    SpanBilinearHead, SpanHeadConfig, TaskLoRARegistry,
};
use crate::model::ultrabert::UltrabertBackbone;
use crate::model::vision::{NaFlexPixelShuffleProjector, Siglip2VisionEncoder};
use crate::model::vision_fusion::VisionCrossAttnBridge;
use crate::render::{render_value, MediaContext, SequencePass, TokenizerAdapter};

fn vec_to_cal3(v: &[f32]) -> [f32; 3] {
    [
        v.first().copied().unwrap_or(0.0),
        v.get(1).copied().unwrap_or(0.0),
        v.get(2).copied().unwrap_or(0.0),
    ]
}

fn cal_is_nonzero(a: &[f32; 3], b: &[f32; 3]) -> bool {
    a.iter().chain(b.iter()).any(|&v| v.abs() > 1e-9)
}

#[derive(Debug, Clone)]
pub struct SpanRequest {
    pub mode: String,
    pub target: String,
    pub target_text: String,
    pub context: Option<String>,
    pub instructions: String,
    pub labels: Option<IndexMap<String, String>>,
    pub threshold: f64,
    pub max_spans: usize,
    pub allow_overlap: bool,
}

fn load_span_adapters(
    model_ref: &str,
    span_adapters_dir: Option<&Path>,
    backbone: &mut UltrabertBackbone,
    device: &Device,
    dtype: DType,
) -> Result<TaskLoRARegistry> {
    let mut registry = TaskLoRARegistry::new();
    let dir: Option<PathBuf> = match span_adapters_dir {
        Some(d) => {
            if !d.is_dir() {
                bail!("Span adapters directory does not exist: {}", d.display());
            }
            Some(d.to_path_buf())
        }
        None => {
            let local_model = Path::new(model_ref);
            if local_model.is_dir() {
                let candidate = local_model.join("adapters");
                candidate.is_dir().then_some(candidate)
            } else {
                None
            }
        }
    };
    let Some(dir) = dir else {
        return Ok(registry);
    };

    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(&dir)
        .with_context(|| format!("reading span adapters dir {}", dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Some(stem) = fname.strip_suffix(".safetensors") {
            if let Some(mode) = stem.strip_prefix("span_") {
                if !mode.is_empty() {
                    entries.push((mode.to_string(), path));
                }
            }
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let head_cfg = SpanHeadConfig::default();
    for (mode, path) in entries {
        let weights =
            SpanAdapterWeights::load_safetensors(&mode, &path, &head_cfg, None, device, dtype)?;
        backbone.attach_span_adapter(&weights)?;
        tracing::info!(
            mode = %mode,
            path = %path.display(),
            lora_layers = weights.lora_layers.len(),
            has_head = weights.head.is_some(),
            "Loaded span LoRA adapter"
        );
        registry.register(weights);
    }
    Ok(registry)
}

fn load_named_adapter(
    adapter_name: &str,
    default_filename: &str,
    model_ref: &str,
    span_adapters_dir: Option<&Path>,
    explicit_path: Option<&Path>,
    backbone: &mut UltrabertBackbone,
    device: &Device,
    dtype: DType,
) -> Result<bool> {
    let path: Option<PathBuf> = match explicit_path {
        Some(p) => {
            if !p.is_file() {
                bail!("{adapter_name} adapter file does not exist: {}", p.display());
            }
            Some(p.to_path_buf())
        }
        None => {
            let from_span_dir = span_adapters_dir
                .map(|d| d.join(default_filename))
                .filter(|p| p.is_file());
            from_span_dir.or_else(|| {
                let local_model = Path::new(model_ref);
                if local_model.is_dir() {
                    let candidate = local_model.join("adapters").join(default_filename);
                    candidate.is_file().then_some(candidate)
                } else {
                    None
                }
            })
        }
    };
    let Some(path) = path else {
        return Ok(false);
    };

    let weights = load_named_adapter_weights(
        adapter_name,
        &path,
        device,
        dtype,
    )?;
    let Some(weights) = weights else {
        return Ok(false);
    };
    backbone.attach_span_adapter(&weights)?;
    tracing::info!(
        adapter = adapter_name,
        path = %path.display(),
        lora_layers = weights.lora_layers.len(),
        "Loaded LoRA adapter"
    );
    Ok(true)
}

fn load_named_adapter_weights(
    adapter_name: &str,
    path: &Path,
    device: &Device,
    dtype: DType,
) -> Result<Option<SpanAdapterWeights>> {
    if matches!(adapter_name, "box" | "audio_decision" | "vision") {
        let raw = candle_core::safetensors::load(path, device)
            .with_context(|| format!("loading {adapter_name} adapter safetensors {}", path.display()))?;
        let normalized: HashMap<String, Tensor> = raw
            .into_iter()
            .filter_map(|(k, v)| {
                let clean = k
                    .replace(".box_lora_A", ".lora_A")
                    .replace(".box_lora_B", ".lora_B")
                    .replace(".audio_lora_A", ".lora_A")
                    .replace(".audio_lora_B", ".lora_B")
                    .replace(".vision_lora_A", ".lora_A")
                    .replace(".vision_lora_B", ".lora_B");
                if adapter_name == "vision"
                    && !(clean.ends_with(".lora_A") || clean.ends_with(".lora_B"))
                {
                    return None;
                }
                Some((clean, v))
            })
            .collect();
        if normalized.is_empty() {
            return Ok(None);
        }
        Ok(Some(SpanAdapterWeights::from_tensors(
            adapter_name,
            normalized,
            &SpanHeadConfig::default(),
            None,
            device,
            dtype,
        )?))
    } else {
        Ok(Some(SpanAdapterWeights::load_safetensors(
            adapter_name,
            path,
            &SpanHeadConfig::default(),
            None,
            device,
            dtype,
        )?))
    }
}

fn compose_lora_weights(
    composed_name: &str,
    w1: &SpanAdapterWeights,
    w2: &SpanAdapterWeights,
) -> Result<SpanAdapterWeights> {
    let mut lora_layers = std::collections::BTreeMap::new();
    let mut keys: HashSet<&String> = w1.lora_layers.keys().collect();
    keys.extend(w2.lora_layers.keys());
    for mpath in keys {
        let pair = match (w1.lora_layers.get(mpath), w2.lora_layers.get(mpath)) {
            (Some(p1), Some(p2)) => {
                let s1 = p1.scaling.sqrt();
                let s2 = p2.scaling.sqrt();
                let a_cat = Tensor::cat(&[&(&p1.lora_a * s1)?, &(&p2.lora_a * s2)?], 0)?;
                let b_cat = Tensor::cat(&[&(&p1.lora_b * s1)?, &(&p2.lora_b * s2)?], 1)?;
                let total_rank = a_cat.dim(0)? as f64;
                LoraPair::new(a_cat, b_cat, total_rank)?
            }
            (Some(p1), None) => p1.clone(),
            (None, Some(p2)) => p2.clone(),
            (None, None) => unreachable!(),
        };
        lora_layers.insert(mpath.clone(), pair);
    }
    Ok(SpanAdapterWeights {
        mode: composed_name.to_string(),
        lora_layers,
        head: None,
    })
}

const SPAN_LABEL_PROTO_CACHE_CAP: usize = 512;

#[derive(Default)]
struct SpanLabelProtoCacheInner {
    map: HashMap<Vec<String>, Tensor>,
    order: VecDeque<Vec<String>>,
}

/// Bounded thread-safe cache for frozen base-backbone (`adapter=None`) span label prototypes.
/// Eliminates the redundant first 24-layer UltraBERT pass on repeated `type: "span"` label schemas
/// with exact `0.00000000` bit-identical tensors.
pub struct SpanLabelProtoCache {
    cap: usize,
    inner: Mutex<SpanLabelProtoCacheInner>,
}

impl SpanLabelProtoCache {
    pub fn new(cap: usize) -> Self {
        Self {
            cap,
            inner: Mutex::new(SpanLabelProtoCacheInner::default()),
        }
    }

    pub fn get(&self, key: &[String]) -> Option<Tensor> {
        if self.cap == 0 {
            return None;
        }
        let guard = self.inner.lock().ok()?;
        guard.map.get(key).cloned()
    }

    pub fn insert(&self, key: Vec<String>, val: Tensor) {
        if self.cap == 0 {
            return;
        }
        if let Ok(mut guard) = self.inner.lock() {
            if guard.map.contains_key(&key) {
                guard.map.insert(key, val);
                return;
            }
            if guard.order.len() >= self.cap {
                if let Some(old) = guard.order.pop_front() {
                    guard.map.remove(&old);
                }
            }
            guard.order.push_back(key.clone());
            guard.map.insert(key, val);
        }
    }
}

pub struct HerbEngine {
    pub model_family: ModelFamily,
    pub backbone: Option<UltrabertBackbone>,
    pub head: Option<HybridSetAttentionHead>,
    pub mm_head: Option<HybridSetAttentionHead>,
    pub eg2: Option<Arc<Eg2OmniRuntime>>,
    pub graft_media: Option<Arc<Herb150mGe2GraftMedia>>,
    pub vision_encoder: Option<Siglip2VisionEncoder>,
    pub vision_projector: Option<NaFlexPixelShuffleProjector>,
    pub vision_fusion: Option<VisionCrossAttnBridge>,
    pub audio_encoder: Option<DashengAudioEncoder>,
    pub audio_projector: Option<DashengAudioProjector>,
    pub audio_fusion: Option<AudioCrossAttnBridge>,
    pub box_head: Option<SpatialBoxHead>,
    pub box_head_v3: Option<SpatialBoxHeadV3>,
    pub fusion_mode: FusionMode,
    pub span_registry: TaskLoRARegistry,
    pub text_adapters: HashSet<String>,
    pub modality_lora_loaded: bool,
    pub box_lora_loaded: bool,
    pub audio_lora_loaded: bool,
    pub vision_lora_loaded: bool,

    pub vision_max_num_patches: usize,
    pub vision_global_prefix: bool,
    pub vision_fusion_tok_attn: bool,
    pub capabilities: ModelCapabilities,

    pub tokenizer: TokenizerAdapter,
    pub raw_tokenizer: tokenizers::Tokenizer,
    pub catalog: ModelCatalog,
    pub decision_config: DecisionConfig,
    pub cal_a: [f32; 3],
    pub cal_b: [f32; 3],
    pub vision_cal_a: [f32; 3],
    pub vision_cal_b: [f32; 3],
    pub audio_cal_a: [f32; 3],
    pub audio_cal_b: [f32; 3],
    pub omni_cal_a: [f32; 3],
    pub omni_cal_b: [f32; 3],
    pub media_cache: MediaContextCache,
    #[cfg(feature = "flash-attn")]
    pub prefix_kv_cache: PrefixKvCache,
    pub span_label_cache: SpanLabelProtoCache,
    pub device: Device,
    pub dtype: DType,
}

pub fn apply_type_calibrator(
    logits: &mut [f32],
    q_type_id: usize,
    cal_a: &[f32; 3],
    cal_b: &[f32; 3],
) {
    let a = cal_a[q_type_id];
    let b = cal_b[q_type_id];
    if a.abs() <= 1e-9 && b.abs() <= 1e-9 {
        return;
    }
    let num_opts = logits.len().max(2) as f32;
    let log_k_ratio = (num_opts / 2.0).ln();
    let log_t = (a + b * log_k_ratio).clamp(-2.5, 2.5);
    let temp = log_t.exp();
    for x in logits.iter_mut() {
        *x /= temp;
    }
}

impl HerbEngine {
    pub fn ultrabert(&self) -> Result<&UltrabertBackbone> {
        self.backbone
            .as_ref()
            .context("UltraBERT backbone not loaded (EG2 model active)")
    }

    pub fn head(&self) -> Result<&HybridSetAttentionHead> {
        self.head
            .as_ref()
            .context("UltraBERT HybridSetAttentionHead not loaded (EG2 model active)")
    }

    pub fn num_layers(&self) -> usize {
        if self.is_pure_eg2() {
            self.eg2.as_ref().map(|e| e.num_layers()).unwrap_or(0)
        } else if let Some(ref bb) = self.backbone {
            bb.num_layers
        } else {
            0
        }
    }

    pub fn is_eg2(&self) -> bool {
        self.eg2.is_some()
    }

    pub fn is_dual_tower(&self) -> bool {
        self.model_family == ModelFamily::HerbDualTower
    }

    pub fn is_pure_eg2(&self) -> bool {
        self.model_family == ModelFamily::HerbEmbeddingGemma2
    }

    pub fn max_pos(&self) -> usize {
        if self.is_pure_eg2() {
            self.eg2.as_ref().map(|e| e.max_pos()).unwrap_or(32768)
        } else if let Some(ref bb) = self.backbone {
            bb.max_pos
        } else {
            32768
        }
    }

    pub fn media_max_pos(&self) -> usize {
        if let Some(ref eg2) = self.eg2 {
            eg2.max_pos()
        } else {
            self.max_pos()
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load(
        model_ref: &str,
        device: Device,
        dtype: DType,
        max_pos_override: Option<usize>,
        cli_model_name: Option<&str>,
        cli_model_aliases: Option<&str>,
        cli_model_description: Option<&str>,
        cli_model_release_date: Option<&str>,
        allow_any_model: bool,
    ) -> Result<Self> {
        Self::load_with_span_adapters(
            model_ref,
            device,
            dtype,
            max_pos_override,
            cli_model_name,
            cli_model_aliases,
            cli_model_description,
            cli_model_release_date,
            allow_any_model,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_span_adapters(
        model_ref: &str,
        device: Device,
        dtype: DType,
        max_pos_override: Option<usize>,
        cli_model_name: Option<&str>,
        cli_model_aliases: Option<&str>,
        cli_model_description: Option<&str>,
        cli_model_release_date: Option<&str>,
        allow_any_model: bool,
        span_adapters_dir: Option<&Path>,
    ) -> Result<Self> {
        Self::load_with_adapters(
            model_ref,
            device,
            dtype,
            max_pos_override,
            cli_model_name,
            cli_model_aliases,
            cli_model_description,
            cli_model_release_date,
            allow_any_model,
            span_adapters_dir,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_adapters(
        model_ref: &str,
        device: Device,
        dtype: DType,
        max_pos_override: Option<usize>,
        cli_model_name: Option<&str>,
        cli_model_aliases: Option<&str>,
        cli_model_description: Option<&str>,
        cli_model_release_date: Option<&str>,
        allow_any_model: bool,
        span_adapters_dir: Option<&Path>,
        router_adapter_path: Option<&Path>,
    ) -> Result<Self> {
        Self::load_with_all_adapters(
            model_ref,
            device,
            dtype,
            max_pos_override,
            cli_model_name,
            cli_model_aliases,
            cli_model_description,
            cli_model_release_date,
            allow_any_model,
            span_adapters_dir,
            router_adapter_path,
            None,
            None,
            None,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_all_adapters(
        model_ref: &str,
        device: Device,
        dtype: DType,
        max_pos_override: Option<usize>,
        cli_model_name: Option<&str>,
        cli_model_aliases: Option<&str>,
        cli_model_description: Option<&str>,
        cli_model_release_date: Option<&str>,
        allow_any_model: bool,
        span_adapters_dir: Option<&Path>,
        router_adapter_path: Option<&Path>,
        box_adapter_path: Option<&Path>,
        guardrail_tool_adapter_path: Option<&Path>,
        audio_adapter_path: Option<&Path>,
        box_head_path: Option<&Path>,
        vision_adapter_path: Option<&Path>,
    ) -> Result<Self> {
        let files = ModelFiles::resolve(model_ref)?;
        if files.model_family == ModelFamily::HerbEmbeddingGemma2 {
            return Self::load_eg2_omni(
                model_ref,
                &files,
                device,
                dtype,
                max_pos_override,
                cli_model_name,
                cli_model_aliases,
                cli_model_description,
                cli_model_release_date,
                allow_any_model,
            );
        }
        if files.model_family == ModelFamily::Herb150mGe2Graft {
            return Self::load_graft_150m_ge2(
                model_ref,
                &files,
                device,
                dtype,
                max_pos_override,
                cli_model_name,
                cli_model_aliases,
                cli_model_description,
                cli_model_release_date,
                allow_any_model,
                span_adapters_dir,
                router_adapter_path,
                guardrail_tool_adapter_path,
            );
        }
        if files.model_family == ModelFamily::HerbDualTower {
            return Self::load_dual_tower(
                model_ref,
                &files,
                device,
                dtype,
                max_pos_override,
                cli_model_name,
                cli_model_aliases,
                cli_model_description,
                cli_model_release_date,
                allow_any_model,
                span_adapters_dir,
                router_adapter_path,
                guardrail_tool_adapter_path,
            );
        }
        if files.is_multimodal {
            return Self::load_multimodal(
                model_ref,
                &files,
                device,
                dtype,
                max_pos_override,
                cli_model_name,
                cli_model_aliases,
                cli_model_description,
                cli_model_release_date,
                allow_any_model,
                span_adapters_dir,
                router_adapter_path,
                box_adapter_path,
                guardrail_tool_adapter_path,
                audio_adapter_path,
                box_head_path,
                vision_adapter_path,
            );
        }

        let ub_cfg: UltrabertConfig = serde_json::from_str(
            &std::fs::read_to_string(&files.config_path)
                .with_context(|| format!("reading {}", files.config_path.display()))?,
        )
        .context("parsing config.json")?;

        let jh_cfg_path = files
            .joint_head_config_path
            .as_ref()
            .context("missing joint_head_config.json")?;
        let jh_cfg: JointHeadConfig = serde_json::from_str(
            &std::fs::read_to_string(jh_cfg_path)
                .with_context(|| format!("reading {}", jh_cfg_path.display()))?,
        )
        .context("parsing joint_head_config.json")?;

        let decision_config: DecisionConfig = match &files.decision_config_path {
            Some(p) => serde_json::from_str(
                &std::fs::read_to_string(p)
                    .with_context(|| format!("reading {}", p.display()))?,
            )
            .context("parsing decision_config.json")?,
            None => DecisionConfig::default(),
        };

        let tok_cfg: TokenizerConfig = match &files.tokenizer_config_path {
            Some(p) => serde_json::from_str(&std::fs::read_to_string(p)?).unwrap_or_default(),
            None => TokenizerConfig::default(),
        };

        let tokenizer = TokenizerAdapter::from_file(&files.tokenizer_path, &ub_cfg, &tok_cfg)?;
        let raw_tokenizer = tokenizers::Tokenizer::from_file(&files.tokenizer_path)
            .map_err(|e| anyhow::anyhow!("loading tokenizer {}: {e}", files.tokenizer_path.display()))?;

        let max_pos = max_pos_override
            .or(decision_config.max_position_window)
            .or(decision_config.max_seq_len)
            .unwrap_or(32768)
            .max(1024);

        let (backbone_vb, backbone_quantized) =
            quant::load_var_builder(&files.backbone_safetensors, dtype, &device)
                .context("loading backbone safetensors")?;
        if backbone_quantized {
            tracing::info!("Loaded quantized (FP8/INT8) backbone safetensors with per-channel dequantization");
        }
        let mut backbone = UltrabertBackbone::load(&ub_cfg, backbone_vb, max_pos, dtype, &device)?;
        let span_registry =
            load_span_adapters(model_ref, span_adapters_dir, &mut backbone, &device, dtype)?;
        let mut text_adapters = HashSet::new();
        if load_named_adapter(
            "router",
            "router_lora.safetensors",
            model_ref,
            span_adapters_dir,
            router_adapter_path,
            &mut backbone,
            &device,
            dtype,
        )? {
            text_adapters.insert("router".to_string());
        }
        if load_named_adapter(
            "guardrail_tool",
            "guardrail_tool_lora.safetensors",
            model_ref,
            span_adapters_dir,
            guardrail_tool_adapter_path,
            &mut backbone,
            &device,
            dtype,
        )? {
            text_adapters.insert("guardrail_tool".to_string());
        }

        let mut capabilities = ModelCapabilities::default();
        capabilities.span = !span_registry.is_empty();
        capabilities.router = text_adapters.contains("router");
        capabilities.guardrail_tool = text_adapters.contains("guardrail_tool");
        let catalog = ModelCatalog::from_config_and_env_with_caps(
            model_ref,
            &decision_config,
            capabilities,
            cli_model_name,
            cli_model_aliases,
            cli_model_description,
            cli_model_release_date,
            allow_any_model,
        );

        let jh_weights_path = files
            .joint_head_safetensors
            .as_ref()
            .context("missing joint_head.safetensors")?;
        let (head_vb, _) = quant::load_var_builder(
            std::slice::from_ref(jh_weights_path),
            DType::F32,
            &device,
        )
        .context("loading joint_head.safetensors")?;
        let head = HybridSetAttentionHead::load(&jh_cfg, head_vb, &device)?;

        let cal_a = vec_to_cal3(&decision_config.cal_a);
        let cal_b = vec_to_cal3(&decision_config.cal_b);

        Ok(Self {
            model_family: ModelFamily::UltrabertText,
            backbone: Some(backbone),
            head: Some(head),
            mm_head: None,
            eg2: None,
            graft_media: None,
            vision_encoder: None,
            vision_projector: None,
            vision_fusion: None,
            audio_encoder: None,
            audio_projector: None,
            audio_fusion: None,
            box_head: None,
            box_head_v3: None,
            fusion_mode: FusionMode::Bridge,
            span_registry,
            text_adapters,
            modality_lora_loaded: false,
            box_lora_loaded: false,
            audio_lora_loaded: false,
            vision_lora_loaded: false,
            vision_max_num_patches: 256,
            vision_global_prefix: false,
            vision_fusion_tok_attn: false,
            capabilities,
            tokenizer,
            raw_tokenizer,
            catalog,
            decision_config,
            cal_a,
            cal_b,
            vision_cal_a: [0.0; 3],
            vision_cal_b: [0.0; 3],
            audio_cal_a: [0.0; 3],
            audio_cal_b: [0.0; 3],
            omni_cal_a: [0.0; 3],
            omni_cal_b: [0.0; 3],
            media_cache: MediaContextCache::new(0),
            #[cfg(feature = "flash-attn")]
            prefix_kv_cache: prefix_kv_cache_from_env(),
            span_label_cache: SpanLabelProtoCache::new(SPAN_LABEL_PROTO_CACHE_CAP),
            device,
            dtype,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn load_eg2_omni(
        model_ref: &str,
        files: &ModelFiles,
        device: Device,
        dtype: DType,
        max_pos_override: Option<usize>,
        cli_model_name: Option<&str>,
        cli_model_aliases: Option<&str>,
        cli_model_description: Option<&str>,
        cli_model_release_date: Option<&str>,
        allow_any_model: bool,
    ) -> Result<Self> {
        let bundle = files
            .eg2_bundle
            .as_ref()
            .context("ModelFiles missing eg2_bundle for HerbEmbeddingGemma2")?;
        let runtime =
            Eg2OmniRuntime::load_from_bundle(bundle, &files.tokenizer_path, dtype, &device)?;

        let mut decision_config: DecisionConfig = match &files.decision_config_path {
            Some(p) => serde_json::from_str(
                &std::fs::read_to_string(p)
                    .with_context(|| format!("reading {}", p.display()))?,
            )
            .context("parsing decision_config.json")?,
            None => DecisionConfig::default(),
        };
        if decision_config.backbone_id.is_none() {
            decision_config.backbone_id = Some("herb-eg2-omni".to_string());
        }
        let max_pos = max_pos_override.unwrap_or_else(|| runtime.max_pos());
        if decision_config.max_seq_len.is_none() {
            decision_config.max_seq_len = Some(max_pos);
        }
        if decision_config.max_position_window.is_none() {
            decision_config.max_position_window = Some(max_pos);
        }

        let k = runtime
            .backbone_config
            .vision_config
            .pooling_kernel_size
            .max(1);
        let max_soft = if runtime.backbone_config.vision_config.default_output_length == 0 {
            280
        } else {
            runtime.backbone_config.vision_config.default_output_length
        };
        let vision_max_num_patches = max_soft * k * k;

        let capabilities = ModelCapabilities {
            vision: true,
            audio: true,
            box_head: runtime.box_head.is_some(),
            span: runtime.span_head.is_some(),
            router: false,
            guardrail_tool: false,
        };
        let catalog = ModelCatalog::from_config_and_env_with_caps(
            model_ref,
            &decision_config,
            capabilities,
            cli_model_name,
            cli_model_aliases,
            cli_model_description,
            cli_model_release_date,
            allow_any_model,
        );

        let raw_tokenizer = runtime.tokenizer.clone();
        let bos_id = runtime
            .backbone_config
            .text_config
            .bos_token_id
            .or_else(|| raw_tokenizer.token_to_id("<bos>"))
            .or_else(|| raw_tokenizer.token_to_id("[BOS]"))
            .or(Some(2));
        let eos_fallback = runtime
            .backbone_config
            .text_config
            .eos_token_id
            .or_else(|| raw_tokenizer.token_to_id("<eos>"))
            .or_else(|| raw_tokenizer.token_to_id("</s>"))
            .or(Some(1));
        let tokenizer = TokenizerAdapter::from_raw(
            raw_tokenizer.clone(),
            bos_id,
            eos_fallback,
            runtime.pad_token_id,
        );

        Ok(Self {
            model_family: ModelFamily::HerbEmbeddingGemma2,
            backbone: None,
            head: None,
            mm_head: None,
            eg2: Some(Arc::new(runtime)),
            graft_media: None,
            vision_encoder: None,
            vision_projector: None,
            vision_fusion: None,
            audio_encoder: None,
            audio_projector: None,
            audio_fusion: None,
            box_head: None,
            box_head_v3: None,
            fusion_mode: FusionMode::EarlyInline,
            span_registry: TaskLoRARegistry::default(),
            text_adapters: HashSet::new(),
            modality_lora_loaded: false,
            box_lora_loaded: false,
            audio_lora_loaded: false,
            vision_lora_loaded: false,
            vision_max_num_patches,
            vision_global_prefix: false,
            vision_fusion_tok_attn: false,
            capabilities,
            tokenizer,
            raw_tokenizer,
            catalog,
            decision_config,
            cal_a: [0.0; 3],
            cal_b: [0.0; 3],
            vision_cal_a: [0.0; 3],
            vision_cal_b: [0.0; 3],
            audio_cal_a: [0.0; 3],
            audio_cal_b: [0.0; 3],
            omni_cal_a: [0.0; 3],
            omni_cal_b: [0.0; 3],
            media_cache: MediaContextCache::from_env(),
            #[cfg(feature = "flash-attn")]
            prefix_kv_cache: prefix_kv_cache_from_env(),
            span_label_cache: SpanLabelProtoCache::new(SPAN_LABEL_PROTO_CACHE_CAP),
            device,
            dtype,
        })
    }

    fn resolve_dual_tower_eg2_dtype() -> Result<DType> {
        let spec = std::env::var("HERB_DUAL_EG2_DTYPE").unwrap_or_else(|_| "f32".to_string());
        match spec.trim().to_ascii_lowercase().as_str() {
            "" | "f32" | "fp32" | "float32" => Ok(DType::F32),
            "bf16" | "bfloat16" => Ok(DType::BF16),
            "f16" | "fp16" | "float16" => Ok(DType::F16),
            other => bail!("Unsupported HERB_DUAL_EG2_DTYPE={other:?}; expected f32, bf16, or fp16"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn load_dual_tower(
        model_ref: &str,
        files: &ModelFiles,
        device: Device,
        dtype: DType,
        max_pos_override: Option<usize>,
        cli_model_name: Option<&str>,
        cli_model_aliases: Option<&str>,
        cli_model_description: Option<&str>,
        cli_model_release_date: Option<&str>,
        allow_any_model: bool,
        span_adapters_dir: Option<&Path>,
        router_adapter_path: Option<&Path>,
        guardrail_tool_adapter_path: Option<&Path>,
    ) -> Result<Self> {
        let dual_cfg: HerbDualTowerConfig = serde_json::from_str(
            &std::fs::read_to_string(&files.config_path)
                .with_context(|| format!("reading {}", files.config_path.display()))?,
        )
        .context("parsing HerbDualTowerConfig from config.json")?;
        dual_cfg.validate()?;

        let eg2_tokenizer_path = files
            .eg2_tokenizer_path
            .as_ref()
            .context("ModelFiles missing eg2_tokenizer_path for HerbDualTower")?;

        let mut decision_config: DecisionConfig = match &files.decision_config_path {
            Some(p) => serde_json::from_str(
                &std::fs::read_to_string(p)
                    .with_context(|| format!("reading {}", p.display()))?,
            )
            .context("parsing decision_config.json")?,
            None => DecisionConfig::default(),
        };
        if decision_config.backbone_id.is_none() {
            decision_config.backbone_id = Some("herb-omni-dual".to_string());
        }

        let tok_cfg: TokenizerConfig = match &files.tokenizer_config_path {
            Some(p) => serde_json::from_str(&std::fs::read_to_string(p)?).unwrap_or_default(),
            None => TokenizerConfig::default(),
        };
        let tokenizer = TokenizerAdapter::from_file(
            &files.tokenizer_path,
            &dual_cfg.text_tower_config,
            &tok_cfg,
        )?;
        let raw_tokenizer = tokenizers::Tokenizer::from_file(&files.tokenizer_path).map_err(|e| {
            anyhow::anyhow!("loading tokenizer {}: {e}", files.tokenizer_path.display())
        })?;

        let max_pos = max_pos_override
            .or(decision_config.max_position_window)
            .or(decision_config.max_seq_len)
            .unwrap_or(32768)
            .max(1024);

        let (vb, vb_f32, quantized) =
            quant::load_var_builder_pair(&files.backbone_safetensors, dtype, &device)
                .context("loading herb_dual_tower safetensors")?;
        if quantized {
            tracing::info!("Loaded quantized (FP8/INT8) herb_dual_tower safetensors");
        }

        let mut backbone = UltrabertBackbone::load(
            &dual_cfg.text_tower_config,
            vb.pp("text_tower.backbone"),
            max_pos,
            dtype,
            &device,
        )
        .context("loading dual-tower text_tower.backbone")?;

        let text_head_root = vb_f32.pp("text_tower");
        let text_head_vb = if text_head_root.contains_tensor("head.q_proj.weight") {
            text_head_root.pp("head")
        } else {
            text_head_root
        };
        let head = HybridSetAttentionHead::load(&dual_cfg.joint_head_config, text_head_vb, &device)
            .context("loading dual-tower text_tower.head")?;

        let span_registry = load_span_adapters(
            model_ref,
            span_adapters_dir,
            &mut backbone,
            &device,
            dtype,
        )?;
        let mut text_adapters = HashSet::new();
        if load_named_adapter(
            "router",
            "router_lora.safetensors",
            model_ref,
            span_adapters_dir,
            router_adapter_path,
            &mut backbone,
            &device,
            dtype,
        )? {
            text_adapters.insert("router".to_string());
        }
        if load_named_adapter(
            "guardrail_tool",
            "guardrail_tool_lora.safetensors",
            model_ref,
            span_adapters_dir,
            guardrail_tool_adapter_path,
            &mut backbone,
            &device,
            dtype,
        )? {
            text_adapters.insert("guardrail_tool".to_string());
        }

        let eg2_dtype = Self::resolve_dual_tower_eg2_dtype()?;
        let (eg2_trunk_vb, eg2_f32_vb) = if eg2_dtype == DType::F32 {
            (vb_f32.pp("eg2_tower.backbone"), None)
        } else if eg2_dtype == dtype {
            (
                vb.pp("eg2_tower.backbone"),
                Some(vb_f32.pp("eg2_tower.backbone")),
            )
        } else {
            // SAFETY: read-only memory mapping of local safetensors weights at configured eg2_dtype.
            let custom_vb = unsafe {
                candle_nn::VarBuilder::from_mmaped_safetensors(
                    &files.backbone_safetensors,
                    eg2_dtype,
                    &device,
                )?
            };
            (
                custom_vb.pp("eg2_tower.backbone"),
                Some(vb_f32.pp("eg2_tower.backbone")),
            )
        };
        let eg2_runtime = Eg2OmniRuntime::load_from_varbuilder(
            dual_cfg.eg2_config,
            dual_cfg.eg2_backbone_config,
            eg2_trunk_vb,
            eg2_f32_vb,
            vb_f32.pp("eg2_tower"),
            eg2_tokenizer_path,
            eg2_dtype,
            &device,
        )
        .context("loading dual-tower eg2_tower")?;

        let k = eg2_runtime
            .backbone_config
            .vision_config
            .pooling_kernel_size
            .max(1);
        let max_soft = if eg2_runtime.backbone_config.vision_config.default_output_length == 0 {
            280
        } else {
            eg2_runtime.backbone_config.vision_config.default_output_length
        };
        let vision_max_num_patches = max_soft * k * k;

        let capabilities = ModelCapabilities {
            vision: true,
            audio: true,
            box_head: eg2_runtime.box_head.is_some(),
            span: !span_registry.is_empty() || eg2_runtime.span_head.is_some(),
            router: text_adapters.contains("router"),
            guardrail_tool: text_adapters.contains("guardrail_tool"),
        };
        let catalog = ModelCatalog::from_config_and_env_with_caps(
            model_ref,
            &decision_config,
            capabilities,
            cli_model_name,
            cli_model_aliases,
            cli_model_description,
            cli_model_release_date,
            allow_any_model,
        );

        let cal_a = vec_to_cal3(&decision_config.cal_a);
        let cal_b = vec_to_cal3(&decision_config.cal_b);

        Ok(Self {
            model_family: ModelFamily::HerbDualTower,
            backbone: Some(backbone),
            head: Some(head),
            mm_head: None,
            eg2: Some(Arc::new(eg2_runtime)),
            graft_media: None,
            vision_encoder: None,
            vision_projector: None,
            vision_fusion: None,
            audio_encoder: None,
            audio_projector: None,
            audio_fusion: None,
            box_head: None,
            box_head_v3: None,
            fusion_mode: FusionMode::EarlyInline,
            span_registry,
            text_adapters,
            modality_lora_loaded: false,
            box_lora_loaded: false,
            audio_lora_loaded: false,
            vision_lora_loaded: false,
            vision_max_num_patches,
            vision_global_prefix: false,
            vision_fusion_tok_attn: false,
            capabilities,
            tokenizer,
            raw_tokenizer,
            catalog,
            decision_config,
            cal_a,
            cal_b,
            vision_cal_a: [0.0; 3],
            vision_cal_b: [0.0; 3],
            audio_cal_a: [0.0; 3],
            audio_cal_b: [0.0; 3],
            omni_cal_a: [0.0; 3],
            omni_cal_b: [0.0; 3],
            media_cache: MediaContextCache::from_env(),
            #[cfg(feature = "flash-attn")]
            prefix_kv_cache: prefix_kv_cache_from_env(),
            span_label_cache: SpanLabelProtoCache::new(SPAN_LABEL_PROTO_CACHE_CAP),
            device,
            dtype,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn load_graft_150m_ge2(
        model_ref: &str,
        files: &ModelFiles,
        device: Device,
        dtype: DType,
        max_pos_override: Option<usize>,
        cli_model_name: Option<&str>,
        cli_model_aliases: Option<&str>,
        cli_model_description: Option<&str>,
        cli_model_release_date: Option<&str>,
        allow_any_model: bool,
        span_adapters_dir: Option<&Path>,
        router_adapter_path: Option<&Path>,
        guardrail_tool_adapter_path: Option<&Path>,
    ) -> Result<Self> {
        let graft_cfg: Herb150mGe2GraftConfig = serde_json::from_str(
            &std::fs::read_to_string(&files.config_path)
                .with_context(|| format!("reading {}", files.config_path.display()))?,
        )
        .context("parsing Herb150mGe2GraftConfig from config.json")?;
        graft_cfg.validate()?;

        let tensor_names = quant::read_safetensors_tensor_names(&files.backbone_safetensors)
            .context("scanning herb_150m_ge2_graft safetensors headers")?;
        graft_cfg.validate_tensor_inventory(tensor_names.iter().map(String::as_str))?;

        let tok_cfg: TokenizerConfig = match &files.tokenizer_config_path {
            Some(p) => serde_json::from_str(&std::fs::read_to_string(p)?).unwrap_or_default(),
            None => TokenizerConfig::default(),
        };
        let tokenizer =
            TokenizerAdapter::from_file(&files.tokenizer_path, &graft_cfg.text_config, &tok_cfg)?;
        let raw_tokenizer = tokenizers::Tokenizer::from_file(&files.tokenizer_path).map_err(|e| {
            anyhow::anyhow!("loading tokenizer {}: {e}", files.tokenizer_path.display())
        })?;

        let max_pos = max_pos_override
            .or(graft_cfg.decision_config.max_position_window)
            .or(graft_cfg.decision_config.max_seq_len)
            .unwrap_or(32768)
            .max(1024);

        let (vb, vb_f32, quantized) =
            quant::load_var_builder_pair(&files.backbone_safetensors, dtype, &device)
                .context("loading herb_150m_ge2_graft safetensors")?;
        if quantized {
            tracing::info!("Loaded quantized (FP8/INT8) herb_150m_ge2_graft safetensors");
        }

        let fallback_boundary_id = tokenizer.sep_id.or(tokenizer.bos_id).unwrap_or(1);
        let mut loaded = Herb150mGe2GraftLoaded::load_from_vb(
            &graft_cfg,
            vb,
            vb_f32,
            max_pos,
            dtype,
            &device,
            fallback_boundary_id,
        )?;

        let span_registry = load_span_adapters(
            model_ref,
            span_adapters_dir,
            &mut loaded.backbone,
            &device,
            dtype,
        )?;
        let mut text_adapters = HashSet::new();
        if load_named_adapter(
            "router",
            "router_lora.safetensors",
            model_ref,
            span_adapters_dir,
            router_adapter_path,
            &mut loaded.backbone,
            &device,
            dtype,
        )? {
            text_adapters.insert("router".to_string());
        }
        if load_named_adapter(
            "guardrail_tool",
            "guardrail_tool_lora.safetensors",
            model_ref,
            span_adapters_dir,
            guardrail_tool_adapter_path,
            &mut loaded.backbone,
            &device,
            dtype,
        )? {
            text_adapters.insert("guardrail_tool".to_string());
        }

        let k = graft_cfg.vision_config.pooling_kernel_size.max(1);
        let max_soft = if graft_cfg.vision_config.default_output_length == 0 {
            graft_cfg.default_image_tokens.max(1)
        } else {
            graft_cfg.vision_config.default_output_length
        };
        let vision_max_num_patches = max_soft * k * k;

        let capabilities = ModelCapabilities {
            vision: graft_cfg.has_vision,
            audio: graft_cfg.has_audio,
            box_head: loaded.box_head_v3.is_some(),
            span: !span_registry.is_empty(),
            router: text_adapters.contains("router"),
            guardrail_tool: text_adapters.contains("guardrail_tool"),
        };
        let catalog = ModelCatalog::from_config_and_env_with_caps(
            model_ref,
            &graft_cfg.decision_config,
            capabilities,
            cli_model_name,
            cli_model_aliases,
            cli_model_description,
            cli_model_release_date,
            allow_any_model,
        );

        Ok(Self {
            model_family: ModelFamily::Herb150mGe2Graft,
            backbone: Some(loaded.backbone),
            head: Some(loaded.head),
            mm_head: loaded.mm_head,
            eg2: None,
            graft_media: Some(Arc::new(loaded.media)),
            vision_encoder: None,
            vision_projector: None,
            vision_fusion: None,
            audio_encoder: None,
            audio_projector: None,
            audio_fusion: None,
            box_head: None,
            box_head_v3: loaded.box_head_v3,
            fusion_mode: FusionMode::EarlyInline,
            span_registry,
            text_adapters,
            modality_lora_loaded: loaded.modality_lora_loaded,
            box_lora_loaded: false,
            audio_lora_loaded: false,
            vision_lora_loaded: false,
            vision_max_num_patches,
            vision_global_prefix: false,
            vision_fusion_tok_attn: false,
            capabilities,
            tokenizer,
            raw_tokenizer,
            catalog,
            decision_config: graft_cfg.decision_config,
            cal_a: loaded.cal_a,
            cal_b: loaded.cal_b,
            vision_cal_a: loaded.vision_cal_a,
            vision_cal_b: loaded.vision_cal_b,
            audio_cal_a: loaded.audio_cal_a,
            audio_cal_b: loaded.audio_cal_b,
            omni_cal_a: loaded.omni_cal_a,
            omni_cal_b: loaded.omni_cal_b,
            media_cache: MediaContextCache::from_env(),
            #[cfg(feature = "flash-attn")]
            prefix_kv_cache: prefix_kv_cache_from_env(),
            span_label_cache: SpanLabelProtoCache::new(SPAN_LABEL_PROTO_CACHE_CAP),
            device,
            dtype,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn load_multimodal(
        model_ref: &str,
        files: &ModelFiles,
        device: Device,
        dtype: DType,
        max_pos_override: Option<usize>,
        cli_model_name: Option<&str>,
        cli_model_aliases: Option<&str>,
        cli_model_description: Option<&str>,
        cli_model_release_date: Option<&str>,
        allow_any_model: bool,
        span_adapters_dir: Option<&Path>,
        router_adapter_path: Option<&Path>,
        box_adapter_path: Option<&Path>,
        guardrail_tool_adapter_path: Option<&Path>,
        audio_adapter_path: Option<&Path>,
        box_head_path: Option<&Path>,
        vision_adapter_path: Option<&Path>,
    ) -> Result<Self> {
        let mm_cfg: HerbMultimodalConfig = serde_json::from_str(
            &std::fs::read_to_string(&files.config_path)
                .with_context(|| format!("reading {}", files.config_path.display()))?,
        )
        .context("parsing HerbMultimodalConfig from config.json")?;

        let fusion_mode = mm_cfg.fusion_mode;
        if fusion_mode == FusionMode::EarlyInline {
            EarlyInlineMediaConfig {
                fusion_mode,
                default_image_tokens: mm_cfg.default_image_tokens,
                highres_box_tokens: mm_cfg.highres_box_tokens,
                shared_state_sdpa_max_len: mm_cfg.shared_state_sdpa_max_len,
                vision_pixel_shuffle_factor: mm_cfg.vision_pixel_shuffle_factor,
                has_vision_fusion: mm_cfg.has_vision_fusion,
                has_audio_fusion: mm_cfg.has_audio_fusion,
                box_head_version: mm_cfg.box_head_version.unwrap_or(3),
                box_head_dim: mm_cfg.box_head_dim,
            }
            .validate()?;
        }

        let tok_cfg: TokenizerConfig = match &files.tokenizer_config_path {
            Some(p) => serde_json::from_str(&std::fs::read_to_string(p)?).unwrap_or_default(),
            None => TokenizerConfig::default(),
        };
        let tokenizer =
            TokenizerAdapter::from_file(&files.tokenizer_path, &mm_cfg.text_config, &tok_cfg)?;
        let raw_tokenizer = tokenizers::Tokenizer::from_file(&files.tokenizer_path)
            .map_err(|e| anyhow::anyhow!("loading tokenizer {}: {e}", files.tokenizer_path.display()))?;

        let has_audio = mm_cfg.has_audio && mm_cfg.audio_config.is_some();

        let max_pos = max_pos_override
            .or(mm_cfg.decision_config.max_position_window)
            .or(mm_cfg.decision_config.max_seq_len)
            .unwrap_or(32768)
            .max(1024);

        let (vb, vb_f32, mm_quantized) =
            quant::load_var_builder_pair(&files.backbone_safetensors, dtype, &device)
                .context("loading multimodal model.safetensors")?;
        if mm_quantized {
            tracing::info!("Loaded quantized (FP8/INT8) multimodal safetensors with per-channel dequantization");
        }

        let mut backbone = UltrabertBackbone::load(
            &mm_cfg.text_config,
            vb.pp("backbone"),
            max_pos,
            dtype,
            &device,
        )
        .context("loading multimodal backbone")?;

        let span_registry =
            load_span_adapters(model_ref, span_adapters_dir, &mut backbone, &device, dtype)?;
        let mut text_adapters = HashSet::new();
        if load_named_adapter(
            "router",
            "router_lora.safetensors",
            model_ref,
            span_adapters_dir,
            router_adapter_path,
            &mut backbone,
            &device,
            dtype,
        )? {
            text_adapters.insert("router".to_string());
        }
        if load_named_adapter(
            "guardrail_tool",
            "guardrail_tool_lora.safetensors",
            model_ref,
            span_adapters_dir,
            guardrail_tool_adapter_path,
            &mut backbone,
            &device,
            dtype,
        )? {
            text_adapters.insert("guardrail_tool".to_string());
        }
        let resolve_path = |default_filename: &str, explicit: Option<&Path>| -> Result<Option<PathBuf>> {
            match explicit {
                Some(p) => {
                    if !p.is_file() {
                        bail!("Adapter file does not exist: {}", p.display());
                    }
                    Ok(Some(p.to_path_buf()))
                }
                None => Ok(span_adapters_dir
                    .map(|d| d.join(default_filename))
                    .filter(|p| p.is_file())
                    .or_else(|| {
                        let local_model = Path::new(model_ref);
                        if local_model.is_dir() {
                            let candidate = local_model.join("adapters").join(default_filename);
                            candidate.is_file().then_some(candidate)
                        } else {
                            None
                        }
                    })),
            }
        };

        let box_w = match resolve_path("box_lora.safetensors", box_adapter_path)? {
            Some(p) => load_named_adapter_weights("box", &p, &device, dtype)?,
            None => None,
        };
        if let Some(ref w) = box_w {
            backbone.attach_span_adapter(w)?;
        }
        let box_lora_loaded = box_w.is_some();

        let audio_w = match resolve_path("audio_decision_lora.safetensors", audio_adapter_path)? {
            Some(p) => load_named_adapter_weights("audio_decision", &p, &device, dtype)?,
            None => None,
        };
        if let Some(ref w) = audio_w {
            backbone.attach_span_adapter(w)?;
        }
        let audio_lora_loaded = audio_w.is_some();

        let vis_path = resolve_path("vision_lora.safetensors", vision_adapter_path)?
            .or_else(|| resolve_path("omni_v3_trainable.safetensors", None).ok().flatten())
            .or_else(|| {
                let local_model = Path::new(model_ref);
                let p = local_model.join("omni_v3_trainable.safetensors");
                p.is_file().then_some(p)
            });
        let vision_w = match vis_path {
            Some(p) => load_named_adapter_weights("vision", &p, &device, dtype)?,
            None => None,
        };
        if let Some(ref w) = vision_w {
            backbone.attach_span_adapter(w)?;
        }
        let vision_lora_loaded = vision_w.is_some();

        if let (Some(ref vw), Some(ref bw)) = (&vision_w, &box_w) {
            let composed = compose_lora_weights("vision_box", vw, bw)?;
            backbone.attach_span_adapter(&composed)?;
        }
        if let (Some(ref vw), Some(ref aw)) = (&vision_w, &audio_w) {
            let composed = compose_lora_weights("vision_audio", vw, aw)?;
            backbone.attach_span_adapter(&composed)?;
        }

        let capabilities = ModelCapabilities {
            vision: true,
            audio: has_audio,
            box_head: mm_cfg.has_box_head,
            span: !span_registry.is_empty(),
            router: text_adapters.contains("router"),
            guardrail_tool: text_adapters.contains("guardrail_tool"),
        };
        let catalog = ModelCatalog::from_config_and_env_with_caps(
            model_ref,
            &mm_cfg.decision_config,
            capabilities,
            cli_model_name,
            cli_model_aliases,
            cli_model_description,
            cli_model_release_date,
            allow_any_model,
        );

        let head = HybridSetAttentionHead::load(&mm_cfg.head_config, vb_f32.pp("head"), &device)
            .context("loading multimodal head")?;

        let vision_encoder = Siglip2VisionEncoder::load(
            &mm_cfg.vision_config,
            vb.pp("vision_encoder"),
            dtype,
            &device,
        )
        .context("loading Siglip2VisionEncoder")?;

        let vision_projector = NaFlexPixelShuffleProjector::load(
            mm_cfg.vision_config.hidden_size,
            mm_cfg.vision_projector_hidden_size,
            mm_cfg.text_config.hidden_size,
            mm_cfg.vision_pixel_shuffle_factor,
            vb.pp("vision_projector"),
            vb.clone(),
        )
        .context("loading NaFlexPixelShuffleProjector")?;

        let vision_fusion = if mm_cfg.has_vision_fusion {
            Some(
                VisionCrossAttnBridge::load(
                    mm_cfg.vision_config.hidden_size,
                    mm_cfg.text_config.hidden_size,
                    mm_cfg.vision_fusion_dim,
                    mm_cfg.vision_fusion_heads,
                    mm_cfg.vision_fusion_basis,
                    mm_cfg.vision_fusion_pyr80,
                    mm_cfg.vision_fusion_tok_attn,
                    vb_f32.pp("vision_fusion"),
                    &device,
                )
                .context("loading VisionCrossAttnBridge")?,
            )
        } else {
            None
        };

        let (audio_encoder, audio_projector) = if has_audio {
            let acfg = mm_cfg.audio_config.as_ref().unwrap();
            let a_enc = DashengAudioEncoder::load(
                acfg,
                vb.pp("audio_encoder"),
                vb_f32.pp("audio_encoder"),
                dtype,
                &device,
            )
            .context("loading DashengAudioEncoder")?;
            let a_proj = DashengAudioProjector::load(
                acfg.embed_dim,
                mm_cfg.audio_projector_hidden_size,
                mm_cfg.text_config.hidden_size,
                mm_cfg.audio_pool_stride,
                vb.pp("audio_projector"),
                vb.clone(),
            )
            .context("loading DashengAudioProjector")?;
            (Some(a_enc), Some(a_proj))
        } else {
            (None, None)
        };

        let audio_fusion = if mm_cfg.has_audio_fusion && has_audio {
            let acfg = mm_cfg.audio_config.as_ref().unwrap();
            Some(
                AudioCrossAttnBridge::load(
                    acfg.embed_dim,
                    mm_cfg.vision_config.hidden_size,
                    mm_cfg.text_config.hidden_size,
                    mm_cfg.audio_fusion_dim,
                    mm_cfg.audio_fusion_heads,
                    mm_cfg.audio_fusion_basis,
                    mm_cfg.audio_fusion_layers,
                    vb_f32.pp("audio_fusion"),
                    &device,
                )
                .context("loading AudioCrossAttnBridge")?,
            )
        } else {
            None
        };

        let use_v3_box = fusion_mode == FusionMode::EarlyInline
            || mm_cfg.box_head_version == Some(3);
        let standalone_box_head_path: Option<PathBuf> = match box_head_path {
            Some(p) => {
                if !p.is_file() {
                    bail!("box_head file does not exist: {}", p.display());
                }
                Some(p.to_path_buf())
            }
            None => span_adapters_dir
                .map(|d| d.join("box_head.safetensors"))
                .filter(|p| p.is_file())
                .or_else(|| {
                    let local_model = Path::new(model_ref);
                    if !local_model.is_dir() {
                        return None;
                    }
                    let in_adapters = local_model.join("adapters").join("box_head.safetensors");
                    if in_adapters.is_file() {
                        Some(in_adapters)
                    } else {
                        let at_root = local_model.join("box_head.safetensors");
                        at_root.is_file().then_some(at_root)
                    }
                }),
        };

        let (box_head, box_head_v3) = if use_v3_box && (mm_cfg.has_box_head || standalone_box_head_path.is_some()) {
            let v3 = if let Some(ref p) = standalone_box_head_path {
                let raw = candle_core::safetensors::load(p, &device)
                    .with_context(|| format!("loading standalone box_head {}", p.display()))?;
                let normalized: HashMap<String, Tensor> = raw
                    .into_iter()
                    .map(|(k, v)| (k.strip_prefix("box_head.").unwrap_or(&k).to_string(), v))
                    .collect();
                let box_vb = candle_nn::VarBuilder::from_tensors(normalized, DType::F32, &device);
                SpatialBoxHeadV3::load(
                    mm_cfg.vision_config.hidden_size,
                    mm_cfg.text_config.hidden_size,
                    mm_cfg.box_head_dim,
                    box_vb,
                )
                .with_context(|| format!("loading SpatialBoxHeadV3 from {}", p.display()))?
            } else {
                SpatialBoxHeadV3::load(
                    mm_cfg.vision_config.hidden_size,
                    mm_cfg.text_config.hidden_size,
                    mm_cfg.box_head_dim,
                    vb_f32.pp("box_head"),
                )
                .context("loading SpatialBoxHeadV3 from model.safetensors")?
            };
            (None, Some(v3))
        } else if mm_cfg.has_box_head {
            (
                Some(
                    SpatialBoxHead::load(
                        mm_cfg.vision_config.hidden_size,
                        mm_cfg.text_config.hidden_size,
                        mm_cfg.box_head_dim,
                        8,
                        vb_f32.pp("box_head"),
                        &device,
                    )
                    .context("loading SpatialBoxHead")?,
                ),
                None,
            )
        } else {
            (None, None)
        };

        let mut capabilities = capabilities;
        capabilities.box_head = box_head.is_some() || box_head_v3.is_some();

        let cal_a = vec_to_cal3(&mm_cfg.decision_config.cal_a);
        let cal_b = vec_to_cal3(&mm_cfg.decision_config.cal_b);

        Ok(Self {
            model_family: ModelFamily::HerbMultimodal,
            backbone: Some(backbone),
            head: Some(head),
            mm_head: None,
            eg2: None,
            graft_media: None,
            vision_encoder: Some(vision_encoder),
            vision_projector: Some(vision_projector),
            vision_fusion,
            audio_encoder,
            audio_projector,
            audio_fusion,
            box_head,
            box_head_v3,
            fusion_mode,
            span_registry,
            text_adapters,
            modality_lora_loaded: false,
            box_lora_loaded,
            audio_lora_loaded,
            vision_lora_loaded,
            vision_max_num_patches: mm_cfg.vision_max_num_patches,
            vision_global_prefix: mm_cfg.vision_global_prefix,
            vision_fusion_tok_attn: mm_cfg.vision_fusion_tok_attn,
            capabilities,
            tokenizer,
            raw_tokenizer,
            catalog,
            decision_config: mm_cfg.decision_config,
            cal_a,
            cal_b,
            vision_cal_a: vec_to_cal3(&mm_cfg.vision_cal_a),
            vision_cal_b: vec_to_cal3(&mm_cfg.vision_cal_b),
            audio_cal_a: vec_to_cal3(&mm_cfg.audio_cal_a),
            audio_cal_b: vec_to_cal3(&mm_cfg.audio_cal_b),
            omni_cal_a: vec_to_cal3(&mm_cfg.omni_cal_a),
            omni_cal_b: vec_to_cal3(&mm_cfg.omni_cal_b),
            media_cache: MediaContextCache::from_env(),
            #[cfg(feature = "flash-attn")]
            prefix_kv_cache: prefix_kv_cache_from_env(),
            span_label_cache: SpanLabelProtoCache::new(SPAN_LABEL_PROTO_CACHE_CAP),
            device,
            dtype,
        })
    }

    pub fn vision_patch_size(&self) -> usize {
        if let Some(ref eg2) = self.eg2 {
            return eg2
                .backbone_config
                .vision_config
                .patch_size_or_default();
        }
        if let Some(ref graft) = self.graft_media {
            return graft.vision_model.config.patch_size_or_default();
        }
        self.vision_encoder
            .as_ref()
            .map(|v| v.patch_size)
            .unwrap_or(16)
    }

    pub fn resolve_max_patches(&self, high_res: bool, max_patches: Option<usize>) -> usize {
        if self.eg2.is_some() || self.graft_media.is_some() {
            return max_patches.unwrap_or(self.vision_max_num_patches);
        }
        max_patches.unwrap_or_else(|| {
            if high_res {
                512
            } else {
                self.vision_max_num_patches
            }
        })
    }

    pub fn preprocess_raw_image(&self, bytes: &[u8], cap: usize) -> Result<PreprocessedImage> {
        let eg2_vis_cfg = if let Some(ref eg2) = self.eg2 {
            Some(&eg2.backbone_config.vision_config)
        } else {
            self.graft_media.as_ref().map(|g| &g.vision_model.config)
        };
        if let Some(vis_cfg) = eg2_vis_cfg {
            let mut vcfg = vis_cfg.clone();
            if cap > 0 {
                let k = vcfg.pooling_kernel_size.max(1);
                vcfg.default_output_length = (cap / (k * k)).max(1);
            }
            let (pv, _pos, grid) = preprocess_eg2_image_bytes(bytes, &vcfg, &Device::Cpu)?;
            let img = image::load_from_memory(bytes).context("reading EG2 image dims")?;
            let patches = pv.squeeze(0)?.flatten_all()?.to_vec1::<f32>()?;
            return Ok(PreprocessedImage {
                patches,
                hp: grid.hp,
                wp: grid.wp,
                orig_w: img.width() as usize,
                orig_h: img.height() as usize,
            });
        }
        preprocess_siglip2_naflex_image(bytes, self.vision_patch_size(), cap)
    }

    pub fn preprocess_raw_audio(&self, samples_16k: &[f32]) -> Result<(Vec<f32>, usize, usize)> {
        if self.eg2.is_some() || self.graft_media.is_some() {
            return eg2_log_mel_single(samples_16k);
        }
        dasheng_log_mel_single(samples_16k)
    }

    /// Encode already-preprocessed images & audio spectrograms into a shared `MediaContext`.
    pub fn encode_preprocessed_media(
        &self,
        images: &[PreprocessedImage],
        audios: &[(Vec<f32>, usize, usize)], // (mel_64_x_t, t_mel, actual_mel_frames)
    ) -> Result<Option<Arc<MediaContext>>> {
        if images.is_empty() && audios.is_empty() {
            return Ok(None);
        }
        let mut res = self.encode_preprocessed_media_batch(&[(images, audios)])?;
        Ok(res.pop().flatten())
    }

    /// Encode a batch of media jobs together so SigLIP2 and Dasheng run a single
    /// packed varlen FlashAttention-2 (CUDA) or shape-grouped batch pass across jobs.
    pub fn encode_preprocessed_media_batch(
        &self,
        jobs: &[(&[PreprocessedImage], &[(Vec<f32>, usize, usize)])],
    ) -> Result<Vec<Option<Arc<MediaContext>>>> {
        if let Some(ref eg2) = self.eg2 {
            return eg2.encode_media_batch(jobs);
        }
        let bb_dtype = self.ultrabert()?.dtype;
        if let Some(ref graft) = self.graft_media {
            return graft.encode_media_batch(jobs, bb_dtype);
        }
        if jobs.is_empty() {
            return Ok(Vec::new());
        }

        let mut results: Vec<Option<Arc<MediaContext>>> = vec![None; jobs.len()];
        let mut active_indices: Vec<usize> = Vec::new();
        let mut flat_imgs: Vec<&PreprocessedImage> = Vec::new();
        let mut img_ranges: Vec<(usize, usize)> = Vec::new();
        let mut flat_auds: Vec<(&[f32], usize)> = Vec::new();
        let mut aud_ranges: Vec<(usize, usize)> = Vec::new();

        for (job_idx, &(imgs, auds)) in jobs.iter().enumerate() {
            if imgs.is_empty() && auds.is_empty() {
                continue;
            }
            active_indices.push(job_idx);

            let is = flat_imgs.len();
            for im in imgs {
                flat_imgs.push(im);
            }
            img_ranges.push((is, imgs.len()));

            let as_ = flat_auds.len();
            for (mel, t_mel, _) in auds {
                flat_auds.push((mel.as_slice(), *t_mel));
            }
            aud_ranges.push((as_, auds.len()));
        }

        if active_indices.is_empty() {
            return Ok(results);
        }

        let vis_outs: Vec<Tensor> = if !flat_imgs.is_empty() {
            let v_enc = self
                .vision_encoder
                .as_ref()
                .context("vision_encoder is not configured on this model")?;
            v_enc.forward_batch(&flat_imgs)?
        } else {
            Vec::new()
        };

        let aud_outs: Vec<Tensor> = if !flat_auds.is_empty() {
            let a_enc = self
                .audio_encoder
                .as_ref()
                .context("audio_encoder is not configured on this model")?;
            a_enc.forward_batch(&flat_auds)?
        } else {
            Vec::new()
        };

        for (active_pos, &job_idx) in active_indices.iter().enumerate() {
            let (imgs, auds) = jobs[job_idx];
            let use_vision = !imgs.is_empty();
            let use_audio = !auds.is_empty();

            let mut prefix_parts: Vec<Tensor> = Vec::new();
            let mut vis_grids: Option<Vec<(Tensor, usize, usize)>> = None;
            let mut vis_proj_shapes: Option<Vec<(usize, usize, usize)>> = None;
            let mut vis_pooled: Option<Vec<Tensor>> = None;
            let mut aud_seq: Option<Tensor> = None;

            if use_vision {
                let v_proj = self
                    .vision_projector
                    .as_ref()
                    .context("vision_projector is not configured on this model")?;
                let (start, count) = img_ranges[active_pos];
                let mut v_chunks = Vec::with_capacity(count);
                let mut grids = Vec::with_capacity(count);
                let mut proj_shapes = Vec::with_capacity(count);
                let mut pooled_list = self.vision_fusion.as_ref().map(|_| Vec::with_capacity(count));
                for offset in 0..count {
                    let img = &imgs[offset];
                    let vis_out = vis_outs[start + offset].clone();
                    let (proj, hg, wg) = v_proj.project_single(&vis_out, img.hp, img.wp)?;
                    let proj_len = proj.dim(0)?;
                    let wrapped = v_proj
                        .wrap_with_boundaries(&proj)?
                        .to_dtype(bb_dtype)?;
                    v_chunks.push(wrapped);
                    if let (Some(vf), Some(ref mut plist)) = (&self.vision_fusion, &mut pooled_list)
                    {
                        plist.push(vf.pool_single_image(&vis_out, img.hp, img.wp)?);
                    }
                    grids.push((vis_out, img.hp, img.wp));
                    proj_shapes.push((hg, wg, proj_len));
                }
                prefix_parts.push(Tensor::cat(&v_chunks, 0)?);
                vis_grids = Some(grids);
                vis_proj_shapes = Some(proj_shapes);
                vis_pooled = pooled_list;
            }

            if use_audio {
                let a_proj = self
                    .audio_projector
                    .as_ref()
                    .context("audio_projector is not configured on this model")?;
                let (start, count) = aud_ranges[active_pos];
                let mut a_chunks = Vec::with_capacity(count);
                let mut raw_seqs = Vec::with_capacity(count);
                for offset in 0..count {
                    let (_, _, actual_frames) = auds[offset];
                    let enc_h = &aud_outs[start + offset];
                    let (wrapped, raw_seq) = a_proj.project_single(enc_h, actual_frames)?;
                    a_chunks.push(wrapped.to_dtype(bb_dtype)?);
                    raw_seqs.push(raw_seq);
                }
                prefix_parts.push(Tensor::cat(&a_chunks, 0)?);
                aud_seq = Some(Tensor::cat(&raw_seqs, 0)?);
            }

            let prefix = Tensor::cat(&prefix_parts, 0)?;
            let prefix_len = prefix.dim(0)?;
            let ctx = Arc::new(MediaContext {
                prefix: Some(prefix),
                prefix_len,
                vis_grids,
                vis_proj_shapes,
                vis_pooled,
                box_static_feats: Arc::new(std::sync::OnceLock::new()),
                aud_seq,
                eg2_image_embeds: Vec::new(),
                eg2_audio_embeds: Vec::new(),
                use_vision,
                use_audio,
            });
            results[job_idx] = Some(ctx);
        }

        Ok(results)
    }

    /// Convenience helper: preprocess raw image bytes & decoded audio clips, then encode into `MediaContext`.
    pub fn encode_raw_media(
        &self,
        images_bytes: &[&[u8]],
        audios: &[DecodedAudio],
        high_res: bool,
        max_patches: Option<usize>,
    ) -> Result<Option<Arc<MediaContext>>> {
        let p_cap = self.resolve_max_patches(high_res, max_patches);
        let mut pre_imgs = Vec::with_capacity(images_bytes.len());
        for bytes in images_bytes {
            pre_imgs.push(self.preprocess_raw_image(bytes, p_cap)?);
        }
        let mut pre_auds = Vec::with_capacity(audios.len());
        for clip in audios {
            pre_auds.push(self.preprocess_raw_audio(&clip.samples_16k)?);
        }
        self.encode_preprocessed_media(&pre_imgs, &pre_auds)
    }

    fn apply_calibrator(
        &self,
        logits: &mut [f32],
        q_type_id: usize,
        use_vision: bool,
        use_audio: bool,
    ) {
        let (ca, cb) = if use_vision && use_audio && cal_is_nonzero(&self.omni_cal_a, &self.omni_cal_b) {
            (&self.omni_cal_a, &self.omni_cal_b)
        } else if use_audio && !use_vision && cal_is_nonzero(&self.audio_cal_a, &self.audio_cal_b) {
            (&self.audio_cal_a, &self.audio_cal_b)
        } else if use_vision && !use_audio && cal_is_nonzero(&self.vision_cal_a, &self.vision_cal_b) {
            (&self.vision_cal_a, &self.vision_cal_b)
        } else {
            (&self.cal_a, &self.cal_b)
        };
        apply_type_calibrator(logits, q_type_id, ca, cb);
    }

    pub fn score_batch(&self, passes: &[SequencePass], calibrate: bool) -> Result<Vec<Vec<f32>>> {
        if self.is_pure_eg2() {
            return self
                .eg2
                .as_ref()
                .context("eg2 runtime missing on HerbEmbeddingGemma2")?
                .score_batch(passes, calibrate);
        }
        if self.is_dual_tower() && passes.iter().any(|p| p.media.is_some()) {
            let eg2 = self
                .eg2
                .as_ref()
                .context("eg2 runtime missing on HerbDualTower")?;
            if passes.iter().all(|p| p.media.is_some()) {
                return eg2.score_batch(passes, calibrate);
            }
            let mut text_indices = Vec::new();
            let mut text_passes = Vec::new();
            let mut media_indices = Vec::new();
            let mut media_passes = Vec::new();
            for (idx, p) in passes.iter().enumerate() {
                if p.media.is_some() {
                    media_indices.push(idx);
                    media_passes.push(p.clone());
                } else {
                    text_indices.push(idx);
                    text_passes.push(p.clone());
                }
            }
            let mut out = vec![Vec::new(); passes.len()];
            if !text_passes.is_empty() {
                let text_res = self.score_batch(&text_passes, calibrate)?;
                for (orig_i, r) in text_indices.into_iter().zip(text_res.into_iter()) {
                    out[orig_i] = r;
                }
            }
            if !media_passes.is_empty() {
                let media_res = eg2.score_batch(&media_passes, calibrate)?;
                for (orig_i, r) in media_indices.into_iter().zip(media_res.into_iter()) {
                    out[orig_i] = r;
                }
            }
            return Ok(out);
        }
        if passes.is_empty() {
            return Ok(Vec::new());
        }
        let backbone = self.ultrabert()?;
        let head = self.head()?;

        let first_vis = passes[0].use_vision();
        let first_aud = passes[0].use_audio();
        let first_adapter = passes[0].adapter.as_deref();
        if passes.iter().any(|p| {
            p.use_vision() != first_vis
                || p.use_audio() != first_aud
                || p.adapter.as_deref() != first_adapter
        }) {
            let mut groups: HashMap<(bool, bool, Option<&str>), Vec<(usize, SequencePass)>> =
                HashMap::new();
            for (idx, p) in passes.iter().enumerate() {
                groups
                    .entry((p.use_vision(), p.use_audio(), p.adapter.as_deref()))
                    .or_default()
                    .push((idx, p.clone()));
            }
            let mut out = vec![Vec::new(); passes.len()];
            for grp in groups.into_values() {
                let sub_passes: Vec<SequencePass> = grp.iter().map(|(_, p)| p.clone()).collect();
                let sub_res = self.score_batch(&sub_passes, calibrate)?;
                for ((orig_i, _), r) in grp.into_iter().zip(sub_res.into_iter()) {
                    out[orig_i] = r;
                }
            }
            return Ok(out);
        }

        let auto_adapter: Option<&str> = if first_adapter.is_none() {
            match (first_vis, first_aud) {
                (true, true) => {
                    if self.vision_lora_loaded && self.audio_lora_loaded {
                        Some("vision_audio")
                    } else if self.audio_lora_loaded {
                        Some("audio_decision")
                    } else if self.vision_lora_loaded {
                        Some("vision")
                    } else if self.modality_lora_loaded {
                        Some("modality")
                    } else {
                        None
                    }
                }
                (true, false) => {
                    if self.vision_lora_loaded {
                        Some("vision")
                    } else if self.modality_lora_loaded {
                        Some("modality")
                    } else {
                        None
                    }
                }
                (false, true) => {
                    if self.audio_lora_loaded {
                        Some("audio_decision")
                    } else if self.modality_lora_loaded {
                        Some("modality")
                    } else {
                        None
                    }
                }
                (false, false) => None,
            }
        } else {
            None
        };
        let auto_passes: Option<Vec<SequencePass>> = auto_adapter.map(|ad| {
            passes
                .iter()
                .cloned()
                .map(|mut p| {
                    p.adapter = Some(ad.to_string());
                    p
                })
                .collect()
        });
        let eff_passes = auto_passes.as_deref().unwrap_or(passes);
        let active_head = if first_vis || first_aud {
            self.mm_head.as_ref().unwrap_or(head)
        } else {
            head
        };

        let packed_taps = backbone.forward_tapped_spans_packed(
            eff_passes,
            &active_head.selected_indices,
            self.tokenizer.pad_id,
        )?;
        let q_spans: Vec<(usize, usize)> = passes.iter().map(|p| p.shifted_q_span()).collect();
        let o_spans: Vec<Vec<(usize, usize)>> =
            passes.iter().map(|p| p.shifted_o_spans()).collect();
        let q_types: Vec<usize> = passes.iter().map(|p| p.q_type_id).collect();

        let head_out =
            active_head.score_packed_batch_with_vecs(&packed_taps, &q_spans, &o_spans, &q_types)?;
        let mut logits_2d = head_out.logits_2d;

        let vis_grids_batch: Vec<Option<&[(Tensor, usize, usize)]>> = passes
            .iter()
            .map(|p| {
                p.media
                    .as_ref()
                    .and_then(|m| m.vis_grids.as_deref())
            })
            .collect();
        let aud_seqs_batch: Vec<Option<&Tensor>> = passes
            .iter()
            .map(|p| p.media.as_ref().and_then(|m| m.aud_seq.as_ref()))
            .collect();

        let need_vis_fusion = self.vision_fusion.is_some()
            && first_vis
            && vis_grids_batch.iter().any(|g| g.is_some());
        let need_aud_fusion = self.audio_fusion.is_some()
            && first_aud
            && aud_seqs_batch.iter().any(|a| a.is_some());

        if need_vis_fusion || need_aud_fusion {
            let bsz = passes.len();
            let max_k = head_out.k_list.iter().copied().max().unwrap_or(1).max(1);
            let hidden_dim = backbone.hidden_size;
            let use_tok_attn = self
                .vision_fusion
                .as_ref()
                .map(|vf| vf.tok_attn)
                .unwrap_or(false)
                || need_aud_fusion;
            let max_q_tok = if use_tok_attn { 160 } else { 48 };

            // 1. Pure question-only UltraBERT pass (zero state/option/prefix contamination)
            let mut q_only_seqs: Vec<Vec<u32>> = Vec::with_capacity(bsz);
            for p in passes {
                let mut seq = if let Some(ref rq) = p.raw_q_ids {
                    rq.iter().copied().take(max_q_tok).collect::<Vec<u32>>()
                } else {
                    let (qs, qe) = p.q_span;
                    if qe > qs {
                        p.input_ids[qs..qe].iter().copied().take(max_q_tok).collect()
                    } else {
                        vec![1]
                    }
                };
                if seq.is_empty() {
                    seq.push(1);
                }
                q_only_seqs.push(seq);
            }
            let q_refs: Vec<&[u32]> = q_only_seqs.iter().map(|s| s.as_slice()).collect();
            let q_lh_list =
                backbone.forward_last_hidden(&q_refs, None, self.tokenizer.pad_id)?;

            let mlq = q_only_seqs.iter().map(|s| s.len()).max().unwrap_or(1).max(1);
            let mut q_only_vecs_list = Vec::with_capacity(bsz);
            let mut q_seq_h_rows = Vec::with_capacity(bsz);
            let mut q_seq_mask: Vec<Vec<bool>> = Vec::with_capacity(bsz);

            for lh_b in q_lh_list {
                let lq = lh_b.dim(0)?;
                q_only_vecs_list.push(lh_b.mean(0)?); // [H]
                let mut m_row = vec![false; mlq];
                for m in m_row.iter_mut().take(lq) {
                    *m = true;
                }
                q_seq_mask.push(m_row);
                if lq < mlq {
                    let pad = Tensor::zeros((mlq - lq, hidden_dim), DType::F32, &self.device)?;
                    q_seq_h_rows.push(Tensor::cat(&[lh_b, pad], 0)?);
                } else {
                    q_seq_h_rows.push(lh_b);
                }
            }
            let q_only_vecs = Tensor::stack(&q_only_vecs_list, 0)?; // [B, H]
            let q_seq_h = Tensor::stack(&q_seq_h_rows, 0)?; // [B, mlq, H]

            // 2. Crisp raw option token embeddings (single embed_ids lookup)
            let mut flat_ids: Vec<u32> = Vec::new();
            let mut flat_slices: Vec<(usize, usize, usize, usize)> = Vec::new();
            let mut max_lo = 1usize;

            for (b_idx, p) in passes.iter().enumerate() {
                let k_i = head_out.k_list[b_idx];
                if let Some(ref raw_o) = p.raw_o_ids {
                    if raw_o.len() == k_i {
                        for (j_opt, tok_seq) in raw_o.iter().enumerate() {
                            let s_off = flat_ids.len();
                            if tok_seq.is_empty() {
                                flat_ids.push(1);
                            } else {
                                flat_ids.extend_from_slice(tok_seq);
                            }
                            let ln = flat_ids.len() - s_off;
                            max_lo = max_lo.max(ln);
                            flat_slices.push((b_idx, j_opt, s_off, flat_ids.len()));
                        }
                        continue;
                    }
                }
                for (j_opt, &(os, oe)) in p.o_spans.iter().enumerate() {
                    let s_off = flat_ids.len();
                    if oe > os {
                        flat_ids.extend_from_slice(&p.input_ids[os..oe]);
                    } else {
                        flat_ids.push(1);
                    }
                    let ln = flat_ids.len() - s_off;
                    max_lo = max_lo.max(ln);
                    flat_slices.push((b_idx, j_opt, s_off, flat_ids.len()));
                }
            }

            let flat_emb = if !flat_ids.is_empty() {
                Some(backbone.embed_ids(&flat_ids)?.to_dtype(DType::F32)?)
            } else {
                None
            };

            let zero_h = Tensor::zeros(hidden_dim, DType::F32, &self.device)?;
            let mut o_raw_grid: Vec<Vec<Tensor>> = vec![vec![zero_h.clone(); max_k]; bsz];
            let mut o_seq_grid: Option<Vec<Vec<Tensor>>> = if use_tok_attn {
                let zero_lo = Tensor::zeros((max_lo, hidden_dim), DType::F32, &self.device)?;
                Some(vec![vec![zero_lo; max_k]; bsz])
            } else {
                None
            };
            let mut o_seq_mask: Option<Vec<Vec<Vec<bool>>>> = if use_tok_attn {
                Some(vec![vec![vec![false; max_lo]; max_k]; bsz])
            } else {
                None
            };

            if let Some(ref fe) = flat_emb {
                for (b_idx, j_opt, s_off, e_off) in flat_slices {
                    let ln = e_off - s_off;
                    let seg = fe.narrow(0, s_off, ln)?;
                    o_raw_grid[b_idx][j_opt] = seg.mean(0)?;
                    if let (Some(ref mut sg), Some(ref mut sm)) = (&mut o_seq_grid, &mut o_seq_mask)
                    {
                        sg[b_idx][j_opt] = if ln < max_lo {
                            let pad =
                                Tensor::zeros((max_lo - ln, hidden_dim), DType::F32, &self.device)?;
                            Tensor::cat(&[seg, pad], 0)?
                        } else {
                            seg
                        };
                        for m in sm[b_idx][j_opt].iter_mut().take(ln) {
                            *m = true;
                        }
                    }
                }
            }

            let mut o_raw_rows = Vec::with_capacity(bsz);
            for row in o_raw_grid {
                o_raw_rows.push(Tensor::stack(&row, 0)?);
            }
            let o_raws = Tensor::stack(&o_raw_rows, 0)?; // [B, max_k, H]

            let o_seq_emb = if let Some(grid) = o_seq_grid {
                let mut rows = Vec::with_capacity(bsz);
                for row in grid {
                    rows.push(Tensor::stack(&row, 0)?);
                }
                Some(Tensor::stack(&rows, 0)?) // [B, max_k, max_lo, H]
            } else {
                None
            };

            if need_vis_fusion {
                if let Some(ref vf) = self.vision_fusion {
                    let vis_pooled_batch: Vec<Option<&[Tensor]>> = passes
                        .iter()
                        .map(|p| p.media.as_ref().and_then(|m| m.vis_pooled.as_deref()))
                        .collect();
                    let vis_delta = vf.forward_with_pooled(
                        &vis_grids_batch,
                        Some(&vis_pooled_batch),
                        &q_only_vecs,
                        &o_raws,
                        &head_out.opt_mask,
                        &q_types,
                        if vf.tok_attn { Some(&q_seq_h) } else { None },
                        if vf.tok_attn { Some(&q_seq_mask) } else { None },
                        if vf.tok_attn { o_seq_emb.as_ref() } else { None },
                        if vf.tok_attn {
                            o_seq_mask.as_deref()
                        } else {
                            None
                        },
                    )?;
                    logits_2d = (logits_2d + vis_delta)?;
                }
            }

            if need_aud_fusion {
                if let Some(ref af) = self.audio_fusion {
                    let aud_delta = af.forward(
                        &aud_seqs_batch,
                        &q_only_vecs,
                        &o_raws,
                        &head_out.opt_mask,
                        &q_types,
                        &head_out.o_vecs,
                        Some(&head_out.q_vecs),
                        Some(&q_seq_h),
                        Some(&q_seq_mask),
                        o_seq_emb.as_ref(),
                        o_seq_mask.as_deref(),
                        if first_vis {
                            Some(&vis_grids_batch)
                        } else {
                            None
                        },
                    )?;
                    logits_2d = (logits_2d + aud_delta)?;
                }
            }
        }

        let logits_rows: Vec<Vec<f32>> = logits_2d.to_vec2()?;
        let mut out = Vec::with_capacity(passes.len());
        for (b, row) in logits_rows.into_iter().enumerate() {
            let mut slice = row[..head_out.k_list[b]].to_vec();
            if calibrate {
                self.apply_calibrator(&mut slice, q_types[b], first_vis, first_aud);
            }
            out.push(slice);
        }
        Ok(out)
    }

    pub fn supports_prefix_kv(&self) -> bool {
        if self.is_pure_eg2() {
            // R5: pure EG2 uses bidirectional attention across shared contexts; PrefixKV is unsupported.
            return false;
        }
        cfg!(feature = "flash-attn")
            && self.device.is_cuda()
            && matches!(self.dtype, DType::BF16 | DType::F16)
    }

    pub fn has_cached_prefix_kv(&self, prefix_ids: &[u32], adapter_name: Option<&str>) -> bool {
        #[cfg(feature = "flash-attn")]
        {
            if !self.prefix_kv_cache.is_enabled() || prefix_ids.is_empty() {
                return false;
            }
            let key = prefix_kv_cache_key(prefix_ids, adapter_name);
            self.prefix_kv_cache.contains(&key)
        }
        #[cfg(not(feature = "flash-attn"))]
        {
            let _ = (prefix_ids, adapter_name);
            false
        }
    }

    pub fn prefix_kv_cache_enabled(&self) -> bool {
        #[cfg(feature = "flash-attn")]
        {
            self.prefix_kv_cache.is_enabled()
        }
        #[cfg(not(feature = "flash-attn"))]
        {
            false
        }
    }

    #[cfg(feature = "flash-attn")]
    pub fn encode_state_prefix_kv(&self, prefix_ids: &[u32]) -> Result<ultrabert::StatePrefixKv> {
        self.ultrabert()?.encode_state_prefix_kv(prefix_ids, None)
    }

    #[cfg(feature = "flash-attn")]
    pub fn encode_state_prefix_kv_for_adapter(
        &self,
        prefix_ids: &[u32],
        adapter_name: Option<&str>,
    ) -> Result<Arc<ultrabert::StatePrefixKv>> {
        let key = prefix_kv_cache_key(prefix_ids, adapter_name);
        if let Some(hit) = self.prefix_kv_cache.get(&key) {
            return Ok(hit);
        }
        let kv = Arc::new(
            self.ultrabert()?
                .encode_state_prefix_kv(prefix_ids, adapter_name)?,
        );
        self.prefix_kv_cache.insert(key, kv.clone());
        Ok(kv)
    }

    #[cfg(feature = "flash-attn")]
    pub fn score_batch_with_prefix_kv(
        &self,
        prefix_kv: &ultrabert::StatePrefixKv,
        suffix_passes: &[SequencePass],
        calibrate: bool,
    ) -> Result<Vec<Vec<f32>>> {
        self.score_batch_with_prefix_kv_for_adapter(prefix_kv, suffix_passes, calibrate, None)
    }

    #[cfg(feature = "flash-attn")]
    pub fn score_batch_with_prefix_kv_for_adapter(
        &self,
        prefix_kv: &ultrabert::StatePrefixKv,
        suffix_passes: &[SequencePass],
        calibrate: bool,
        adapter_name: Option<&str>,
    ) -> Result<Vec<Vec<f32>>> {
        if suffix_passes.is_empty() {
            return Ok(Vec::new());
        }
        let eff_adapter = adapter_name.or_else(|| suffix_passes[0].adapter.as_deref());
        if suffix_passes
            .iter()
            .any(|p| p.adapter.as_deref().or(adapter_name) != eff_adapter)
        {
            bail!("Mixed adapters in score_batch_with_prefix_kv_for_adapter; group suffix passes by adapter first");
        }
        let backbone = self.ultrabert()?;
        let head = self.head()?;
        let packed_taps = backbone.forward_tapped_spans_with_prefix_kv(
            prefix_kv,
            suffix_passes,
            &head.selected_indices,
            eff_adapter,
        )?;
        let q_spans: Vec<(usize, usize)> = suffix_passes.iter().map(|p| p.q_span).collect();
        let o_spans: Vec<Vec<(usize, usize)>> =
            suffix_passes.iter().map(|p| p.o_spans.clone()).collect();
        let q_types: Vec<usize> = suffix_passes.iter().map(|p| p.q_type_id).collect();
        let head_out =
            head.score_packed_batch_with_vecs(&packed_taps, &q_spans, &o_spans, &q_types)?;
        let logits_rows: Vec<Vec<f32>> = head_out.logits_2d.to_vec2()?;
        let mut out = Vec::with_capacity(suffix_passes.len());
        for (b, row) in logits_rows.into_iter().enumerate() {
            let mut slice = row[..head_out.k_list[b]].to_vec();
            if calibrate {
                self.apply_calibrator(&mut slice, q_types[b], false, false);
            }
            out.push(slice);
        }
        Ok(out)
    }

    /// Run a batch of bounding-box questions sharing cached `MediaContext`(s) in a SINGLE
    /// varlen FlashAttention-2 UltraBERT backbone pass, while also deduplicating `state`
    /// tokenization and image-only `BoxImageStaticFeats` per unique `MediaContext`.
    pub fn predict_box_batch_with_media(
        &self,
        state: &Value,
        questions: &[Value],
        medias: &[Arc<MediaContext>],
        parse_json_state: bool,
    ) -> Result<Vec<BoxPrediction>> {
        self.predict_box_batch_with_media_keys(state, questions, medias, None, parse_json_state)
    }

    /// Variant of `predict_box_batch_with_media` accepting per-question asset keys (`[chosen_key, exemplar_keys...]`)
    /// so `EarlyInline` models can splice `<key>` placeholders inline via `omni_v3::splice_inline_media_embeds`.
    pub fn predict_box_batch_with_media_keys(
        &self,
        state: &Value,
        questions: &[Value],
        medias: &[Arc<MediaContext>],
        media_keys: Option<&[Vec<String>]>,
        parse_json_state: bool,
    ) -> Result<Vec<BoxPrediction>> {
        if let Some(ref eg2) = self.eg2 {
            return eg2.predict_box_batch(state, questions, medias, parse_json_state);
        }
        let backbone = self.ultrabert()?;
        if questions.is_empty() {
            return Ok(Vec::new());
        }
        if questions.len() != medias.len() {
            bail!(
                "predict_box_batch_with_media length mismatch: {} questions vs {} medias",
                questions.len(),
                medias.len()
            );
        }
        if let Some(mk) = media_keys {
            if mk.len() != questions.len() {
                bail!(
                    "predict_box_batch_with_media_keys media_keys mismatch: {} vs {}",
                    mk.len(),
                    questions.len()
                );
            }
        }
        if self.box_head.is_none() && self.box_head_v3.is_none() {
            bail!("This model does not have a box localization head configured.");
        }

        let sep_id = self.tokenizer.sep_id;
        let st_ids = if state.is_null() || state.as_str() == Some("") {
            Vec::new()
        } else {
            self.tokenizer.encode_state(state, parse_json_state)?
        };

        let box_adapter = match (self.vision_lora_loaded, self.box_lora_loaded) {
            (true, true) => Some("vision_box"),
            (false, true) => Some("box"),
            (true, false) => Some("vision"),
            (false, false) => self.modality_lora_loaded.then_some("modality"),
        };

        if self.fusion_mode == FusionMode::EarlyInline {
            if let Some(ref box_head_v3) = self.box_head_v3 {
                let n = questions.len();
                let prefix_insert_pos = usize::from(self.tokenizer.bos_id.is_some());
                let mut spliced_list: Vec<(omni_v3::SplicedSequence, String, (usize, usize))> =
                    Vec::with_capacity(n);

                for (i, (question, media)) in questions.iter().zip(medias.iter()).enumerate() {
                    let prefix = media
                        .prefix
                        .as_ref()
                        .context("MediaContext missing vision prefix for box prediction")?;
                    let vis_grids = media
                        .vis_grids
                        .as_ref()
                        .context("MediaContext missing vis_grids for box prediction")?;
                    let vis_proj_shapes = media
                        .vis_proj_shapes
                        .as_ref()
                        .context("MediaContext missing vis_proj_shapes for box prediction")?;
                    if vis_grids.is_empty() || vis_grids.len() != vis_proj_shapes.len() {
                        bail!("MediaContext vis_grids / vis_proj_shapes mismatch for inline box");
                    }

                    let q_text = render_value(question);
                    let mut q_ids = self.tokenizer.encode_text(&q_text)?;
                    if q_ids.is_empty() {
                        q_ids.push(sep_id.unwrap_or(1));
                    }
                    let mut txt_ids: Vec<u32> = Vec::new();
                    if let Some(bos) = self.tokenizer.bos_id {
                        txt_ids.push(bos);
                    }
                    if !st_ids.is_empty() {
                        txt_ids.extend(st_ids.iter().copied().take(512));
                        if let Some(sep) = sep_id {
                            txt_ids.push(sep);
                        }
                    }
                    let q_start = txt_ids.len();
                    txt_ids.extend(q_ids.iter().copied().take(128));
                    let q_end = txt_ids.len();
                    if let Some(sep) = sep_id {
                        txt_ids.push(sep);
                    }

                    let mut media_spans: Vec<MediaSpan> = Vec::with_capacity(vis_grids.len());
                    let mut offset = 0usize;
                    for (idx, (&(hg, wg, proj_len), &(_, hp, wp))) in
                        vis_proj_shapes.iter().zip(vis_grids.iter()).enumerate()
                    {
                        let chunk_len = 2 + proj_len;
                        let chunk = prefix.narrow(0, offset, chunk_len)?;
                        offset += chunk_len;
                        let key = media_keys
                            .and_then(|mk| mk.get(i))
                            .and_then(|ks| ks.get(idx))
                            .cloned()
                            .unwrap_or_else(|| format!("__img_{idx}__"));
                        let (chk_hg, chk_wg) = if proj_len == hg * wg {
                            (hg, wg)
                        } else {
                            (0, 0)
                        };
                        media_spans.push(MediaSpan::new(
                            key,
                            MediaModality::Image,
                            chunk,
                            true,
                            hp,
                            wp,
                            chk_hg,
                            chk_wg,
                        )?);
                    }

                    let target_key = media_spans[0].key.clone();
                    let keys_for_ph: Vec<String> =
                        media_spans.iter().map(|m| m.key.clone()).collect();
                    let phs = find_placeholder_token_spans(
                        &self.tokenizer,
                        &txt_ids,
                        &keys_for_ph,
                    )?;
                    let text_embeds = backbone.embed_ids(&txt_ids)?;
                    let spliced = omni_v3::splice_inline_media_embeds(
                        &text_embeds,
                        &phs,
                        &media_spans,
                        prefix_insert_pos,
                    )?;
                    spliced_list.push((spliced, target_key, (q_start, q_end)));
                }

                let embed_refs: Vec<&Tensor> = spliced_list
                    .iter()
                    .map(|(s, _, _)| &s.inputs_embeds)
                    .collect();
                let last_h_vec =
                    backbone.forward_last_hidden_embeds_with_adapter(&embed_refs, box_adapter)?;

                let mut preds: Vec<BoxPrediction> = Vec::with_capacity(n);
                for i in 0..n {
                    let (ref spliced, ref target_key, (q_start, q_end)) = spliced_list[i];
                    let coord = spliced.coord_for(target_key, 0)?;
                    let vis_grids = medias[i].vis_grids.as_ref().expect("checked above");
                    let vis_proj_shapes =
                        medias[i].vis_proj_shapes.as_ref().expect("checked above");
                    let (ref vis_out, hp, wp) = vis_grids[0];
                    let (hg, wg, proj_len) = vis_proj_shapes[0];
                    let has_glob = self.vision_global_prefix && proj_len == hg * wg + 1;
                    let ctx_vis = last_h_vec[i]
                        .narrow(0, coord.content_start + usize::from(has_glob), hg * wg)?;

                    let q_summary_opt = if self.model_family == ModelFamily::Herb150mGe2Graft {
                        let (rs, re) = spliced.remap_span(q_start, q_end)?;
                        (re > rs)
                            .then(|| last_h_vec[i].narrow(0, rs, re - rs))
                            .transpose()?
                    } else {
                        None
                    };

                    let ref_grids_owned: Vec<(&Tensor, usize, usize)> = vis_grids[1..]
                        .iter()
                        .map(|(t, h, w)| (t, *h, *w))
                        .collect();
                    let has_ref_vis = !ref_grids_owned.is_empty();
                    let ref_opt = has_ref_vis.then_some(ref_grids_owned.as_slice());

                    let p3 = box_head_v3.forward_single_with_ref_grids(
                        &ctx_vis,
                        hg,
                        wg,
                        vis_out,
                        hp,
                        wp,
                        q_summary_opt.as_ref(),
                        has_ref_vis,
                        ref_opt,
                    )?;
                    preds.push(BoxPrediction {
                        top: p3.top,
                        left: p3.left,
                        bottom: p3.bottom,
                        right: p3.right,
                        confidence: p3.confidence,
                        input_tokens: spliced.seq_len()?,
                    });
                }
                return Ok(preds);
            }
        }

        let n = questions.len();
        let mut txt_ids_list: Vec<Vec<u32>> = Vec::with_capacity(n);
        let mut q_spans: Vec<(usize, usize)> = Vec::with_capacity(n);
        let mut pref_refs: Vec<Option<&Tensor>> = Vec::with_capacity(n);
        let mut media_meta: Vec<(&Tensor, usize, usize, usize, usize, usize, usize)> =
            Vec::with_capacity(n);

        for (question, media) in questions.iter().zip(medias.iter()) {
            let prefix = media
                .prefix
                .as_ref()
                .context("MediaContext missing vision prefix for box prediction")?;
            let (vis_out, hp, wp) = media
                .vis_grids
                .as_ref()
                .and_then(|g| g.first())
                .context("MediaContext missing vis_grids for box prediction")?;
            let &(hg, wg, proj_len) = media
                .vis_proj_shapes
                .as_ref()
                .and_then(|s| s.first())
                .context("MediaContext missing vis_proj_shapes for box prediction")?;
            let m_len = prefix.dim(0)?;

            let q_text = render_value(question);
            let mut q_ids = self.tokenizer.encode_text(&q_text)?;
            if q_ids.is_empty() {
                q_ids.push(sep_id.unwrap_or(1));
            }
            let mut txt_ids: Vec<u32> = Vec::new();
            if !st_ids.is_empty() {
                txt_ids.extend(st_ids.iter().copied().take(512));
                if let Some(sep) = sep_id {
                    txt_ids.push(sep);
                }
            }
            let q_s = txt_ids.len();
            txt_ids.extend(q_ids.iter().copied().take(128));
            let q_e = txt_ids.len();
            if let Some(sep) = sep_id {
                txt_ids.push(sep);
            }

            q_spans.push((q_s, q_e));
            txt_ids_list.push(txt_ids);
            pref_refs.push(Some(prefix));
            media_meta.push((vis_out, *hp, *wp, hg, wg, proj_len, m_len));
        }

        // Single packed varlen FA2 (CUDA) or batched (CPU) backbone pass for all N box questions
        let txt_refs: Vec<&[u32]> = txt_ids_list.iter().map(|v| v.as_slice()).collect();
        let last_h_vec = backbone.forward_last_hidden_with_adapter(
            &txt_refs,
            Some(&pref_refs),
            self.tokenizer.pad_id,
            box_adapter,
        )?;

        // Embed all query tokens in one contiguous lookup
        let mut flat_q_ids: Vec<u32> = Vec::new();
        let mut q_raw_ranges: Vec<(usize, usize)> = Vec::with_capacity(n);
        for (i, &(q_s, q_e)) in q_spans.iter().enumerate() {
            let off = flat_q_ids.len();
            flat_q_ids.extend_from_slice(&txt_ids_list[i][q_s..q_e]);
            q_raw_ranges.push((off, flat_q_ids.len() - off));
        }
        let flat_q_raw = backbone.embed_ids(&flat_q_ids)?.to_dtype(DType::F32)?;

        // Group box questions by unique Arc<MediaContext> so all questions sharing the same image
        // execute SpatialBoxHead (`ctx_proj`, `xattn1`, `v_sattn`, `xattn2`, `conv1/2`, mask, edges,
        // confidence) in ONE batched GPU pass instead of B sequential B=1 passes.
        let mut group_order: Vec<usize> = Vec::new();
        let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
        for i in 0..n {
            let media_ptr = Arc::as_ptr(&medias[i]) as usize;
            groups
                .entry(media_ptr)
                .or_insert_with(|| {
                    group_order.push(media_ptr);
                    Vec::new()
                })
                .push(i);
        }

        let mut preds: Vec<Option<BoxPrediction>> = vec![None; n];
        for media_ptr in group_order {
            let idxs = &groups[&media_ptr];
            let first = idxs[0];
            let (vis_out, hp, wp, hg, wg, proj_len, m_len) = media_meta[first];
            let has_glob = self.vision_global_prefix && proj_len == hg * wg + 1;
            let vis_off = if has_glob { 2 } else { 1 };

            if let Some(ref box_head_v3) = self.box_head_v3 {
                let ref_grids_owned: Vec<(&Tensor, usize, usize)> = medias[first]
                    .vis_grids
                    .as_deref()
                    .filter(|g| g.len() > 1)
                    .map(|g| g[1..].iter().map(|(t, h, w)| (t, *h, *w)).collect())
                    .unwrap_or_default();
                let has_ref_vis = !ref_grids_owned.is_empty();
                let ref_opt = has_ref_vis.then_some(ref_grids_owned.as_slice());
                for &i in idxs {
                    let last_h = &last_h_vec[i];
                    let ctx_vis = last_h.narrow(0, vis_off, hg * wg)?;
                    let p3 = box_head_v3.forward_single_with_ref_grids(
                        &ctx_vis,
                        hg,
                        wg,
                        vis_out,
                        hp,
                        wp,
                        None,
                        has_ref_vis,
                        ref_opt,
                    )?;
                    preds[i] = Some(BoxPrediction {
                        top: p3.top,
                        left: p3.left,
                        bottom: p3.bottom,
                        right: p3.right,
                        confidence: p3.confidence,
                        input_tokens: m_len + txt_ids_list[i].len(),
                    });
                }
                continue;
            }

            let box_head = self.box_head.as_ref().expect("checked above");
            let sf = if let Some(cached) = medias[first].box_static_feats.get() {
                cached
            } else {
                let computed = box_head.prepare_image_static_feats(vis_out, hp, wp)?;
                let _ = medias[first].box_static_feats.set(computed);
                medias[first]
                    .box_static_feats
                    .get()
                    .expect("box_static_feats OnceLock just initialized")
            };

            let mut ctx_vis_list = Vec::with_capacity(idxs.len());
            let mut q_tokens_list = Vec::with_capacity(idxs.len());
            let mut q_raw_list = Vec::with_capacity(idxs.len());
            let mut seq_lens = Vec::with_capacity(idxs.len());
            for &i in idxs {
                let (q_s, q_e) = q_spans[i];
                let (q_off, q_len) = q_raw_ranges[i];
                let last_h = &last_h_vec[i];
                ctx_vis_list.push(last_h.narrow(0, vis_off, hg * wg)?);
                q_tokens_list.push(last_h.narrow(0, m_len + q_s, q_e - q_s)?);
                q_raw_list.push(Some(flat_q_raw.narrow(0, q_off, q_len)?));
                seq_lens.push(m_len + txt_ids_list[i].len());
            }

            let group_preds = box_head.forward_batch_with_static_feats(
                &sf,
                &ctx_vis_list,
                hg,
                wg,
                &q_tokens_list,
                &q_raw_list,
                &seq_lens,
            )?;
            for (&i, pred) in idxs.iter().zip(group_preds.into_iter()) {
                preds[i] = Some(pred);
            }
        }
        Ok(preds.into_iter().map(|p| p.unwrap()).collect())
    }

    /// Run bounding-box grounding reusing an already-encoded single-image `MediaContext`
    /// (skips redundant SigLIP2 + `vision_projector` passes across multi-box or repeated-image requests).
    pub fn predict_box_with_media(
        &self,
        state: &Value,
        question: &Value,
        media: &MediaContext,
        parse_json_state: bool,
    ) -> Result<BoxPrediction> {
        let prefix = media
            .prefix
            .as_ref()
            .context("MediaContext missing vision prefix for box prediction")?;
        let (vis_out, hp, wp) = media
            .vis_grids
            .as_ref()
            .and_then(|g| g.first())
            .context("MediaContext missing vis_grids for box prediction")?;
        let &(hg, wg, proj_len) = media
            .vis_proj_shapes
            .as_ref()
            .and_then(|s| s.first())
            .context("MediaContext missing vis_proj_shapes for box prediction")?;
        self.predict_box_from_encoded(
            state,
            question,
            vis_out,
            *hp,
            *wp,
            prefix,
            hg,
            wg,
            proj_len,
            parse_json_state,
        )
    }

    /// Run bounding-box grounding on an already-preprocessed image (`modeling_herb_mm.py:box`).
    pub fn predict_box_preprocessed(
        &self,
        state: &Value,
        question: &Value,
        image: &PreprocessedImage,
        parse_json_state: bool,
    ) -> Result<BoxPrediction> {
        if let Some(ref eg2) = self.eg2 {
            let media = self
                .encode_preprocessed_media(std::slice::from_ref(image), &[])?
                .context("Failed to encode image for EG2 box prediction")?;
            let mut preds = eg2.predict_box_batch(
                state,
                std::slice::from_ref(question),
                &[media],
                parse_json_state,
            )?;
            return preds.pop().context("Missing EG2 box prediction");
        }
        let backbone = self.ultrabert()?;
        let v_enc = self
            .vision_encoder
            .as_ref()
            .context("vision_encoder missing")?;
        let v_proj = self
            .vision_projector
            .as_ref()
            .context("vision_projector missing")?;

        let vis_out = v_enc.forward_single(&image.patches, image.hp, image.wp)?;
        let (vis_pref, hg, wg) = v_proj.project_single(&vis_out, image.hp, image.wp)?;
        let proj_len = vis_pref.dim(0)?;
        let prefix = v_proj
            .wrap_with_boundaries(&vis_pref)?
            .to_dtype(backbone.dtype)?;
        self.predict_box_from_encoded(
            state,
            question,
            &vis_out,
            image.hp,
            image.wp,
            &prefix,
            hg,
            wg,
            proj_len,
            parse_json_state,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn predict_box_from_encoded(
        &self,
        state: &Value,
        question: &Value,
        vis_out: &Tensor,
        hp: usize,
        wp: usize,
        prefix: &Tensor,
        hg: usize,
        wg: usize,
        vis_pref_len: usize,
        parse_json_state: bool,
    ) -> Result<BoxPrediction> {
        if self.box_head.is_none() && self.box_head_v3.is_none() {
            bail!("This model does not have a box localization head configured.");
        }
        let m_len = prefix.dim(0)?;

        let sep_id = self.tokenizer.sep_id;
        let st_ids = if state.is_null() || state.as_str() == Some("") {
            Vec::new()
        } else {
            self.tokenizer.encode_state(state, parse_json_state)?
        };
        let q_text = render_value(question);
        let mut q_ids = self.tokenizer.encode_text(&q_text)?;
        if q_ids.is_empty() {
            q_ids.push(sep_id.unwrap_or(1));
        }

        let mut txt_ids: Vec<u32> = Vec::new();
        if !st_ids.is_empty() {
            txt_ids.extend(st_ids.iter().copied().take(512));
            if let Some(sep) = sep_id {
                txt_ids.push(sep);
            }
        }
        let q_s = txt_ids.len();
        txt_ids.extend(q_ids.iter().copied().take(128));
        let q_e = txt_ids.len();
        if let Some(sep) = sep_id {
            txt_ids.push(sep);
        }

        let seq_len = m_len + txt_ids.len();
        let backbone = self.ultrabert()?;
        let q_raw_toks = backbone
            .embed_ids(&txt_ids[q_s..q_e])?
            .to_dtype(DType::F32)?;

        let box_adapter = match (self.vision_lora_loaded, self.box_lora_loaded) {
            (true, true) => Some("vision_box"),
            (false, true) => Some("box"),
            (true, false) => Some("vision"),
            (false, false) => self.modality_lora_loaded.then_some("modality"),
        };
        let last_h_vec = backbone.forward_last_hidden_with_adapter(
            &[txt_ids.as_slice()],
            Some(&[Some(prefix)]),
            self.tokenizer.pad_id,
            box_adapter,
        )?;
        let last_h = &last_h_vec[0];

        let has_glob = self.vision_global_prefix && vis_pref_len == hg * wg + 1;
        let vis_off = if has_glob { 2 } else { 1 };
        let ctx_vis = last_h.narrow(0, vis_off, hg * wg)?;
        let q_toks = last_h.narrow(0, m_len + q_s, q_e - q_s)?;

        if let Some(ref box_head_v3) = self.box_head_v3 {
            let p3 = box_head_v3.forward_single_with_peak_window(
                &ctx_vis,
                hg,
                wg,
                vis_out,
                hp,
                wp,
                None,
                false,
            )?;
            return Ok(BoxPrediction {
                top: p3.top,
                left: p3.left,
                bottom: p3.bottom,
                right: p3.right,
                confidence: p3.confidence,
                input_tokens: seq_len,
            });
        }

        let box_head = self.box_head.as_ref().expect("checked above");
        box_head.forward_single(
            vis_out,
            hp,
            wp,
            &ctx_vis,
            hg,
            wg,
            &q_toks,
            Some(&q_raw_toks),
            seq_len,
        )
    }

    fn forward_span_hidden_states(
        &self,
        seqs: &[&[u32]],
        adapter_mode: Option<&str>,
    ) -> Result<Vec<Tensor>> {
        let use_eg2_span = self.is_pure_eg2()
            || (self.is_dual_tower()
                && self.span_registry.is_empty()
                && self.eg2.as_ref().is_some_and(|e| e.span_head.is_some()));
        if use_eg2_span {
            if let Some(ref eg2) = self.eg2 {
                let mut out = Vec::with_capacity(seqs.len());
                for seq in seqs {
                    out.push(eg2.forward_span_hidden(seq)?.squeeze(0)?);
                }
                return Ok(out);
            }
        }
        let backbone = self.ultrabert()?;
        backbone.forward_last_hidden_with_adapter(seqs, None, self.tokenizer.pad_id, adapter_mode)
    }

    /// Run full-bidirectional span extraction over raw unescaped `target_text`
    /// (`UltraBERT` gated-LoRA or `HER-28` EG2 R6 pre-projection `SpanBilinearHead`).
    pub fn predict_span(&self, req: &SpanRequest) -> Result<(SpanAnswer, usize)> {
        let use_eg2_span = self.is_pure_eg2()
            || (self.is_dual_tower()
                && self.span_registry.is_empty()
                && self.eg2.as_ref().is_some_and(|e| e.span_head.is_some()));
        let (head, max_pos, span_adapter): (&SpanBilinearHead, usize, Option<&str>) =
            if use_eg2_span {
                let eg2 = self.eg2.as_ref().expect("checked above");
                let head = eg2
                    .span_head
                    .as_ref()
                    .context("This EG2 model does not have span_head weights loaded.")?;
                (head, eg2.max_pos(), None)
            } else {
                if self.span_registry.is_empty() {
                    bail!("This model does not have any span adapters loaded.");
                }
                let adapter_mode: &str = if self.span_registry.get(&req.mode).is_some() {
                    req.mode.as_str()
                } else if self.span_registry.get("custom").is_some() {
                    "custom"
                } else if self.span_registry.get("pii").is_some() {
                    "pii"
                } else {
                    self.span_registry
                        .modes()
                        .into_iter()
                        .next()
                        .context("No span adapters registered")?
                };
                let head = self
                    .span_registry
                    .head_for(adapter_mode)
                    .with_context(|| format!("Span adapter '{adapter_mode}' is missing span_head weights"))?;
                (head, self.ultrabert()?.max_pos, Some(adapter_mode))
            };

        let target_char_len = req.target_text.chars().count();
        if req.target_text.is_empty() {
            return Ok((
                SpanAnswer {
                    kind: "span".to_string(),
                    mode: req.mode.clone(),
                    target: req.target.clone(),
                    target_char_len,
                    present_prob: 0.0,
                    spans: Vec::new(),
                },
                0,
            ));
        }

        let ctx_trimmed = req
            .context
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let (ids_vec, offsets_vec): (Vec<u32>, Vec<(usize, usize)>) = if let Some(ctx) = ctx_trimmed
        {
            // Full-bidirectional conditioned encoding (`_encode_conditioned_batch` in pilot_span_modes_all.py):
            // `[BOS] <context> [SEP] <target_text> [SEP]` with `(0, 0)` offsets on BOS/context/SEP
            // so `SpanBilinearHead` scores ONLY `target_text` spans while cross-attending to `context`.
            let t_enc = self
                .raw_tokenizer
                .encode(req.target_text.as_str(), false)
                .map_err(|e| anyhow::anyhow!("span target tokenization error: {e}"))?;
            let t_ids = t_enc.get_ids();
            let t_offs = t_enc.get_offsets();

            let mut seq_ids: Vec<u32> = Vec::with_capacity(max_pos.min(t_ids.len() + 256));
            let mut seq_offs: Vec<(usize, usize)> = Vec::with_capacity(seq_ids.capacity());
            if let Some(bos) = self.tokenizer.bos_id {
                seq_ids.push(bos);
                seq_offs.push((0, 0));
            }
            let max_ctx = max_pos
                .saturating_sub(t_ids.len().min(max_pos / 2) + 3)
                .max(32);
            let c_enc = self
                .raw_tokenizer
                .encode_fast(ctx, false)
                .map_err(|e| anyhow::anyhow!("span context tokenization error: {e}"))?;
            let c_take = c_enc.get_ids().len().min(max_ctx);
            seq_ids.extend_from_slice(&c_enc.get_ids()[..c_take]);
            seq_offs.extend(std::iter::repeat((0, 0)).take(c_take));
            if let Some(sep) = self.tokenizer.sep_id {
                seq_ids.push(sep);
                seq_offs.push((0, 0));
            }
            let sep_reserve = usize::from(self.tokenizer.sep_id.is_some());
            let rem = max_pos
                .saturating_sub(seq_ids.len() + sep_reserve)
                .max(4)
                .min(t_ids.len());
            seq_ids.extend_from_slice(&t_ids[..rem]);
            seq_offs.extend_from_slice(&t_offs[..rem]);
            if let Some(sep) = self.tokenizer.sep_id {
                seq_ids.push(sep);
                seq_offs.push((0, 0));
            }
            let cap = seq_ids.len().min(max_pos);
            seq_ids.truncate(cap);
            seq_offs.truncate(cap);
            (seq_ids, seq_offs)
        } else {
            let enc = self
                .raw_tokenizer
                .encode(req.target_text.as_str(), true)
                .map_err(|e| anyhow::anyhow!("span tokenization error: {e}"))?;
            let full_ids = enc.get_ids();
            let full_offsets = enc.get_offsets();
            let cap = full_ids.len().min(max_pos);
            (full_ids[..cap].to_vec(), full_offsets[..cap].to_vec())
        };

        let seq_len = ids_vec.len();
        if seq_len == 0 {
            return Ok((
                SpanAnswer {
                    kind: "span".to_string(),
                    mode: req.mode.clone(),
                    target: req.target.clone(),
                    target_char_len,
                    present_prob: 0.0,
                    spans: Vec::new(),
                },
                0,
            ));
        }
        let ids: &[u32] = &ids_vec;
        let offsets: &[(usize, usize)] = &offsets_vec;
        let token_valid: Vec<u8> = offsets.iter().map(|&(s, e)| u8::from(e > s)).collect();
        if !token_valid.iter().any(|&v| v == 1) {
            return Ok((
                SpanAnswer {
                    kind: "span".to_string(),
                    mode: req.mode.clone(),
                    target: req.target.clone(),
                    target_char_len,
                    present_prob: 0.0,
                    spans: Vec::new(),
                },
                seq_len,
            ));
        }

        // Encode inline label prototypes with base backbone (adapter = None, matching training).
        let mut label_names: Vec<String> = Vec::new();
        let mut label_texts: Vec<String> = Vec::new();
        if let Some(ref lmap) = req.labels {
            for (k, desc) in lmap {
                label_names.push(k.clone());
                let trimmed = desc.trim();
                if trimmed.is_empty() {
                    label_texts.push(k.clone());
                } else if trimmed.starts_with(k.as_str()) {
                    label_texts.push(trimmed.to_string());
                } else {
                    label_texts.push(format!("{k}: {trimmed}"));
                }
            }
        }
        if label_names.is_empty() {
            label_names.push(req.mode.clone());
            let instr = req.instructions.trim();
            if instr.is_empty() {
                label_texts.push(req.mode.clone());
            } else {
                label_texts.push(format!("{}: {instr}", req.mode));
            }
        }

        // Single-label modes (e.g. hallucination) have softmax([1]) == 1.0 identically, so
        // skip the label prototype backbone pass altogether. For multi-label schemas (PII/NER),
        // cache frozen base-backbone prototypes by exact label_texts for 0.00000000 bit-exact reuse.
        let e_labels: Option<Tensor> = if label_names.len() > 1 {
            if let Some(cached) = self.span_label_cache.get(&label_texts) {
                Some(cached)
            } else {
                let mut label_id_vecs: Vec<Vec<u32>> = Vec::with_capacity(label_texts.len());
                let sep_fallback = self.tokenizer.sep_id.unwrap_or(1);
                for lt in &label_texts {
                    let l_enc = self
                        .raw_tokenizer
                        .encode_fast(lt.as_str(), true)
                        .map_err(|e| anyhow::anyhow!("span label tokenization error: {e}"))?;
                    let mut l_ids: Vec<u32> = l_enc.get_ids().iter().copied().take(48).collect();
                    if l_ids.is_empty() {
                        l_ids.push(sep_fallback);
                    }
                    label_id_vecs.push(l_ids);
                }
                let label_slices: Vec<&[u32]> = label_id_vecs.iter().map(|v| v.as_slice()).collect();
                let proto_h = self.forward_span_hidden_states(&label_slices, None)?;
                let mut proto_vecs: Vec<Tensor> = Vec::with_capacity(proto_h.len());
                for h in proto_h {
                    proto_vecs.push(h.mean(0)?);
                }
                let el = Tensor::stack(&proto_vecs, 0)?.unsqueeze(0)?; // [1, C, D]
                self.span_label_cache.insert(label_texts, el.clone());
                Some(el)
            }
        } else {
            None
        };

        // Full-bidirectional backbone pass capturing R6 last-layer hidden states.
        let h_list = self.forward_span_hidden_states(&[ids], span_adapter)?;
        let h_target = h_list.into_iter().next().unwrap().unsqueeze(0)?; // [1, L, D]

        let (present_prob, cands) = head.forward_single_candidates(
            &h_target,
            offsets,
            e_labels.as_ref(),
            &label_names,
            req.threshold,
            &req.mode,
        )?;
        let ans = decode_spans(
            &req.target_text,
            &cands,
            &DecodeOptions {
                mode: req.mode.clone(),
                target: req.target.clone(),
                threshold: req.threshold,
                max_spans: req.max_spans,
                allow_overlap: req.allow_overlap,
                present_prob,
                offset_unit: OffsetUnit::Byte,
                ndigits: Some(4),
            },
        );
        Ok((ans, seq_len))
    }
}

/// Find exact token spans for `<key>` placeholders inside `input_ids` (matching Python
/// `find_placeholder_token_spans`: checks both `"<{key}>"` and `" <{key}>"` tokenizations,
/// sorted and deduplicated non-overlapping).
pub fn find_placeholder_token_spans(
    tokenizer: &TokenizerAdapter,
    input_ids: &[u32],
    asset_keys: &[String],
) -> Result<Vec<PlaceholderSpan>> {
    let mut spans: Vec<PlaceholderSpan> = Vec::new();
    let n = input_ids.len();
    for key in asset_keys {
        let tag = format!("<{key}>");
        let pat_plain = tokenizer.encode_text(&tag)?;
        let pat_spaced = tokenizer.encode_text(&format!(" {tag}"))?;
        let mut found = false;
        for pat in [&pat_plain, &pat_spaced] {
            let plen = pat.len();
            if plen == 0 || plen > n {
                continue;
            }
            for idx in 0..=(n - plen) {
                if &input_ids[idx..idx + plen] == pat.as_slice() {
                    spans.push(PlaceholderSpan::new(key.clone(), idx, idx + plen)?);
                    found = true;
                    break;
                }
            }
            if found {
                break;
            }
        }
    }
    spans.sort_by_key(|s| (s.start, s.end));
    let mut clean: Vec<PlaceholderSpan> = Vec::with_capacity(spans.len());
    let mut last_end = 0usize;
    for sp in spans {
        if sp.start >= last_end {
            last_end = sp.end;
            clean.push(sp);
        }
    }
    Ok(clean)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::eg2_omni::write_synthetic_eg2_full_bundle;
    use crate::model::herb_150m_ge2_graft::tests::{
        build_tiny_ultrabert_and_head_tensors, write_wordlevel_tokenizer,
    };
    use crate::render::{
        prepare_choice_passes, prepare_noul_passes, prepare_score_passes, OverflowPolicy,
    };
    use std::io::Cursor;

    fn tiny_dual_png(w: u32, h: u32) -> Result<Vec<u8>> {
        let mut img = image::RgbImage::new(w, h);
        for (x, y, px) in img.enumerate_pixels_mut() {
            *px = image::Rgb([(x * 13 % 255) as u8, (y * 17 % 255) as u8, 64]);
        }
        let mut buf = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut buf), image::ImageFormat::Png)?;
        Ok(buf)
    }

    #[test]
    fn test_herb_dual_tower_load_bit_exact_text_and_eg2_routing_parity() -> Result<()> {
        let dev = Device::Cpu;
        let text_dir = tempfile::tempdir()?;
        let eg2_dir = tempfile::tempdir()?;
        let dual_dir = tempfile::tempdir()?;

        let (vocab, h, inter, n_layers, heads, head_dim, width, sab_ffn) =
            (64usize, 16, 32, 4, 2, 8, 16, 32);
        let text_cfg = serde_json::json!({
            "model_type": "ultrabert",
            "vocab_size": vocab,
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": n_layers,
            "num_attention_heads": heads,
            "num_key_value_heads": heads,
            "head_dim": head_dim,
            "attention_windows": [16, 16, null, 16],
            "rope_theta": [10000.0, 10000.0, 2560000.0, 10000.0]
        });
        let head_cfg = serde_json::json!({
            "kind": "hybrid_sab",
            "hidden_size": h,
            "num_layers": n_layers,
            "width": width,
            "sab_heads": heads,
            "sab_ffn": sab_ffn,
            "scalar_mix_stride": 2,
            "use_scalar_mix": true,
            "per_type_scalar_mix": true
        });
        let dec_cfg = serde_json::json!({
            "cal_a": [0.1, 0.15, 0.2],
            "cal_b": [0.01, -0.02, 0.0],
            "backbone_id": "ericlewis/herb-150m"
        });
        write_wordlevel_tokenizer(text_dir.path(), vocab)?;
        std::fs::write(text_dir.path().join("config.json"), serde_json::to_string(&text_cfg)?)?;
        std::fs::write(text_dir.path().join("joint_head_config.json"), serde_json::to_string(&head_cfg)?)?;
        std::fs::write(text_dir.path().join("decision_config.json"), serde_json::to_string(&dec_cfg)?)?;
        let (bb_tensors, head_tensors) = build_tiny_ultrabert_and_head_tensors(
            "", "", vocab, h, inter, n_layers, heads, head_dim, width, sab_ffn, &dev,
        )?;
        candle_core::safetensors::save(&bb_tensors, text_dir.path().join("model.safetensors"))?;
        candle_core::safetensors::save(&head_tensors, text_dir.path().join("joint_head.safetensors"))?;

        write_synthetic_eg2_full_bundle(eg2_dir.path())?;

        // Pack single-piece model.safetensors & config.json with unified prefixes.
        let mut merged: HashMap<String, Tensor> = HashMap::new();
        for (k, v) in bb_tensors {
            merged.insert(format!("text_tower.backbone.{k}"), v);
        }
        for (k, v) in head_tensors {
            merged.insert(format!("text_tower.head.{k}"), v);
        }
        for (k, v) in candle_core::safetensors::load(eg2_dir.path().join("backbone/model.safetensors"), &dev)? {
            merged.insert(format!("eg2_tower.backbone.{k}"), v);
        }
        for (k, v) in candle_core::safetensors::load(eg2_dir.path().join("herb_eg2_heads.safetensors"), &dev)? {
            if k == "logit_scale"
                || k.starts_with("head.")
                || k.starts_with("box_head.")
                || k.starts_with("span_head.")
            {
                merged.insert(format!("eg2_tower.{k}"), v);
            } else {
                merged.insert(format!("eg2_tower.head.{k}"), v);
            }
        }
        candle_core::safetensors::save(&merged, dual_dir.path().join("model.safetensors"))?;

        let eg2_cfg_val: Value =
            serde_json::from_str(&std::fs::read_to_string(eg2_dir.path().join("herb_eg2_config.json"))?)?;
        let eg2_bb_cfg_val: Value =
            serde_json::from_str(&std::fs::read_to_string(eg2_dir.path().join("backbone/config.json"))?)?;
        let dual_cfg = serde_json::json!({
            "model_type": "herb_dual_tower",
            "architectures": ["HerbDualTowerForDecisions"],
            "text_tower_config": text_cfg,
            "joint_head_config": head_cfg,
            "eg2_config": eg2_cfg_val,
            "eg2_backbone_config": eg2_bb_cfg_val,
        });
        std::fs::write(dual_dir.path().join("config.json"), serde_json::to_string(&dual_cfg)?)?;
        std::fs::write(dual_dir.path().join("decision_config.json"), serde_json::to_string(&dec_cfg)?)?;
        std::fs::copy(text_dir.path().join("tokenizer.json"), dual_dir.path().join("tokenizer.json"))?;
        std::fs::copy(text_dir.path().join("tokenizer_config.json"), dual_dir.path().join("tokenizer_config.json"))?;
        std::fs::copy(eg2_dir.path().join("tokenizer.json"), dual_dir.path().join("eg2_tokenizer.json"))?;

        let text_engine = HerbEngine::load(
            text_dir.path().to_str().unwrap(), Device::Cpu, DType::F32, Some(256), None, None, None, None, false,
        )?;
        let eg2_engine = HerbEngine::load(
            eg2_dir.path().to_str().unwrap(), Device::Cpu, DType::F32, Some(256), None, None, None, None, false,
        )?;
        let dual_engine = HerbEngine::load(
            dual_dir.path().to_str().unwrap(), Device::Cpu, DType::F32, Some(256),
            Some("herb-omni-dual"), Some("herb-dual"), None, None, false,
        )?;

        assert_eq!(dual_engine.model_family, ModelFamily::HerbDualTower);
        assert!(dual_engine.is_dual_tower());
        assert!(dual_engine.is_eg2());
        assert!(!dual_engine.is_pure_eg2());
        assert!(dual_engine.capabilities.vision && dual_engine.capabilities.audio && dual_engine.capabilities.box_head);
        assert!(dual_engine.catalog.is_accepted("herb-omni-dual"));
        assert!(dual_engine.catalog.is_accepted("herb-dual"));

        // 1. Pure-text invariance: 0.000000 diff vs standalone UltraBERT with zero EG2 media encodes.
        let st_ids = text_engine.tokenizer.encode_state(&Value::String("State".into()), true)?;
        let (_, mut noul_passes) = prepare_noul_passes(
            &text_engine.tokenizer, &st_ids, Some(&Value::String("Healthy".into())),
            Some(&Value::String("true".into())), Some(&Value::String("false".into())),
            256, OverflowPolicy::Truncate,
        )?;
        let p_noul = noul_passes.remove(0);

        let mut choice_crit = IndexMap::new();
        choice_crit.insert("yes".to_string(), None);
        choice_crit.insert("no".to_string(), None);
        let (_, mut choice_passes) = prepare_choice_passes(
            &text_engine.tokenizer, &st_ids, Some(&Value::String("Question".into())),
            &choice_crit, 1, 256, OverflowPolicy::Truncate,
        )?;
        let p_choice = choice_passes.remove(0);

        let (_, mut score_passes) = prepare_score_passes(
            &text_engine.tokenizer, &st_ids, Some(&Value::String("Locate".into())),
            &[Value::String("low".into()), Value::String("high".into())],
            256, OverflowPolicy::Truncate,
        )?;
        let p_score = score_passes.remove(0);
        let text_passes = vec![p_noul, p_choice, p_score];

        let dual_eg2 = dual_engine.eg2.as_ref().expect("dual eg2");
        for cal in [false, true] {
            let ref_t = text_engine.score_batch(&text_passes, cal)?;
            let dual_t = dual_engine.score_batch(&text_passes, cal)?;
            for (qi, (r, d)) in ref_t.iter().zip(dual_t.iter()).enumerate() {
                for (oi, (&rv, &dv)) in r.iter().zip(d.iter()).enumerate() {
                    assert_eq!((rv - dv).abs(), 0.0, "pure-text drift at cal={cal}, q={qi}, opt={oi}");
                }
            }
        }
        assert_eq!(dual_eg2.vision_encode_count(), 0);
        assert_eq!(dual_eg2.audio_encode_count(), 0);

        // 2. Multimodal decision & box parity vs standalone EG2 + co-batched pure-text 0.000000 diff.
        let png = tiny_dual_png(24, 24)?;
        let pre_img = dual_engine.preprocess_raw_image(&png, 256)?;
        let wav: Vec<f32> = (0..4000).map(|i| (i as f32 * 0.04).sin() * 0.3).collect();
        let (mel, t_mel, valid) = dual_engine.preprocess_raw_audio(&wav)?;

        let ref_eg2 = eg2_engine.eg2.as_ref().unwrap();
        let ref_ctx_vis = eg2_engine.encode_preprocessed_media_batch(&[(std::slice::from_ref(&pre_img), &[])])?.remove(0).unwrap();
        let dual_ctx_vis = dual_engine.encode_preprocessed_media_batch(&[(std::slice::from_ref(&pre_img), &[])])?.remove(0).unwrap();
        let ref_ctx_omni = eg2_engine.encode_preprocessed_media_batch(&[(std::slice::from_ref(&pre_img), &[(mel.clone(), t_mel, valid)])])?.remove(0).unwrap();
        let dual_ctx_omni = dual_engine.encode_preprocessed_media_batch(&[(std::slice::from_ref(&pre_img), &[(mel, t_mel, valid)])])?.remove(0).unwrap();

        let state_v = serde_json::json!("alpha");
        let (_, ref_vis_p) = ref_eg2.prepare_noul_passes(&state_v, Some(&Value::String("q".into())), None, None, 256, OverflowPolicy::Truncate, Some(ref_ctx_vis.clone()))?;
        let (_, dual_vis_p) = dual_eg2.prepare_noul_passes(&state_v, Some(&Value::String("q".into())), None, None, 256, OverflowPolicy::Truncate, Some(dual_ctx_vis.clone()))?;
        let (_, ref_omni_p) = ref_eg2.prepare_noul_passes(&state_v, Some(&Value::String("q".into())), None, None, 256, OverflowPolicy::Truncate, Some(ref_ctx_omni))?;
        let (_, dual_omni_p) = dual_eg2.prepare_noul_passes(&state_v, Some(&Value::String("q".into())), None, None, 256, OverflowPolicy::Truncate, Some(dual_ctx_omni))?;

        let ref_vis_out = eg2_engine.score_batch(&ref_vis_p, true)?;
        let ref_omni_out = eg2_engine.score_batch(&ref_omni_p, true)?;
        let ref_text_cal = text_engine.score_batch(&text_passes, true)?;

        let mixed = vec![
            text_passes[0].clone(),
            dual_vis_p[0].clone(),
            text_passes[1].clone(),
            dual_omni_p[0].clone(),
            text_passes[2].clone(),
        ];
        let enc_v_before = dual_eg2.vision_encode_count();
        let enc_a_before = dual_eg2.audio_encode_count();
        let mixed_out = dual_engine.score_batch(&mixed, true)?;
        assert_eq!(dual_eg2.vision_encode_count(), enc_v_before);
        assert_eq!(dual_eg2.audio_encode_count(), enc_a_before);

        for (&rv, &dv) in ref_text_cal[0].iter().zip(mixed_out[0].iter()) {
            assert_eq!((rv - dv).abs(), 0.0);
        }
        for (&rv, &dv) in ref_text_cal[1].iter().zip(mixed_out[2].iter()) {
            assert_eq!((rv - dv).abs(), 0.0);
        }
        for (&rv, &dv) in ref_text_cal[2].iter().zip(mixed_out[4].iter()) {
            assert_eq!((rv - dv).abs(), 0.0);
        }
        for (&rv, &dv) in ref_vis_out[0].iter().zip(mixed_out[1].iter()) {
            assert!((rv - dv).abs() < 1e-5, "vis drift {rv} vs {dv}");
        }
        for (&rv, &dv) in ref_omni_out[0].iter().zip(mixed_out[3].iter()) {
            assert!((rv - dv).abs() < 1e-5, "omni drift {rv} vs {dv}");
        }

        let b_ref = eg2_engine.predict_box_batch_with_media_keys(&state_v, &[Value::String("find".into())], &[ref_ctx_vis], None, false)?;
        let b_dual = dual_engine.predict_box_batch_with_media_keys(&state_v, &[Value::String("find".into())], &[dual_ctx_vis], None, false)?;
        assert!((b_ref[0].top - b_dual[0].top).abs() < 1e-5);
        assert!((b_ref[0].confidence - b_dual[0].confidence).abs() < 1e-5);
        Ok(())
    }
}
