pub mod head;
pub mod ultrabert;

use anyhow::{Context, Result};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;

use crate::config::{
    DecisionConfig, JointHeadConfig, ModelCatalog, ModelFiles, TokenizerConfig, UltrabertConfig,
};
use crate::model::head::HybridSetAttentionHead;
use crate::model::ultrabert::UltrabertBackbone;
use crate::render::{SequencePass, TokenizerAdapter};

pub struct HerbEngine {
    pub backbone: UltrabertBackbone,
    pub head: HybridSetAttentionHead,
    pub tokenizer: TokenizerAdapter,
    pub catalog: ModelCatalog,
    pub decision_config: DecisionConfig,
    pub cal_a: [f32; 3],
    pub cal_b: [f32; 3],
    pub device: Device,
    pub dtype: DType,
}

impl HerbEngine {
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
        let files = ModelFiles::resolve(model_ref)?;

        let ub_cfg: UltrabertConfig = serde_json::from_str(
            &std::fs::read_to_string(&files.config_path)
                .with_context(|| format!("reading {}", files.config_path.display()))?,
        )
        .context("parsing config.json")?;

        let jh_cfg: JointHeadConfig = serde_json::from_str(
            &std::fs::read_to_string(&files.joint_head_config_path)
                .with_context(|| format!("reading {}", files.joint_head_config_path.display()))?,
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
            Some(p) => serde_json::from_str(&std::fs::read_to_string(p)?)
                .unwrap_or_default(),
            None => TokenizerConfig::default(),
        };

        let tokenizer = TokenizerAdapter::from_file(&files.tokenizer_path, &ub_cfg, &tok_cfg)?;
        let catalog = ModelCatalog::from_config_and_env(
            model_ref,
            &decision_config,
            cli_model_name,
            cli_model_aliases,
            cli_model_description,
            cli_model_release_date,
            allow_any_model,
        );

        let max_pos = max_pos_override
            .or(decision_config.max_position_window)
            .or(decision_config.max_seq_len)
            .unwrap_or(32768)
            .max(1024);

        // SAFETY: weight files are read-only mmaped safetensors owned by the model directory.
        let backbone_vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&files.backbone_safetensors, dtype, &device)
                .context("mmaping backbone safetensors")?
        };
        let backbone = UltrabertBackbone::load(&ub_cfg, backbone_vb, max_pos, dtype, &device)?;

        let head_vb = unsafe {
            VarBuilder::from_mmaped_safetensors(
                std::slice::from_ref(&files.joint_head_safetensors),
                DType::F32,
                &device,
            )
            .context("mmaping joint_head.safetensors")?
        };
        let head = HybridSetAttentionHead::load(&jh_cfg, head_vb, &device)?;

        let mut cal_a = [0.0f32; 3];
        let mut cal_b = [0.0f32; 3];
        for i in 0..3 {
            cal_a[i] = decision_config.cal_a.get(i).copied().unwrap_or(0.0);
            cal_b[i] = decision_config.cal_b.get(i).copied().unwrap_or(0.0);
        }

        Ok(Self {
            backbone,
            head,
            tokenizer,
            catalog,
            decision_config,
            cal_a,
            cal_b,
            device,
            dtype,
        })
    }

    fn apply_calibrator(&self, logits: &mut [f32], q_type_id: usize) {
        let a = self.cal_a[q_type_id];
        let b = self.cal_b[q_type_id];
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

    pub fn score_batch(&self, passes: &[SequencePass], calibrate: bool) -> Result<Vec<Vec<f32>>> {
        if passes.is_empty() {
            return Ok(Vec::new());
        }
        let item_taps = self.backbone.forward_tapped_spans(
            passes,
            &self.head.selected_indices,
            self.tokenizer.pad_id,
        )?;
        let q_spans: Vec<(usize, usize)> = passes.iter().map(|p| p.q_span).collect();
        let o_spans: Vec<Vec<(usize, usize)>> = passes.iter().map(|p| p.o_spans.clone()).collect();
        let q_types: Vec<usize> = passes.iter().map(|p| p.q_type_id).collect();

        let mut logits = self
            .head
            .score_tapped_batch(&item_taps, &q_spans, &o_spans, &q_types)?;
        if calibrate {
            for (row, &qt) in logits.iter_mut().zip(q_types.iter()) {
                self.apply_calibrator(row, qt);
            }
        }
        Ok(logits)
    }
}
