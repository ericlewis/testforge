//! Request-scoped deduplication and vision-encoding cache for multi-`box` and `v2.5` cross-ref queries.
//!
//! Avoids repeating SigLIP2-NaFlex preprocessing and `Siglip2VisionEncoder` + `NaFlexPixelShuffleProjector`
//! forward passes when multiple `box` questions in a single request share a scene or exemplar image.

use anyhow::Result;
use candle_core::Tensor;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::assets::{extract_backtick_paths, find_referenced_asset_keys};
use crate::media::PreprocessedImage;

/// Cache key for preprocessed SigLIP2-NaFlex image patches within a request.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BoxImageKey {
    pub asset_key: String,
    pub max_num_patches: usize,
}

impl BoxImageKey {
    pub fn new(asset_key: impl Into<String>, max_num_patches: usize) -> Self {
        Self {
            asset_key: asset_key.into(),
            max_num_patches,
        }
    }
}

/// Cache key for encoded SigLIP2 + projector vision prefixes, invalidated by payload hash or resolution.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BoxEncodedVisionKey {
    pub asset_key: String,
    pub bytes_hash: u64,
    pub max_num_patches: usize,
}

impl BoxEncodedVisionKey {
    pub fn from_bytes(
        asset_key: impl Into<String>,
        image_bytes: &[u8],
        max_num_patches: usize,
    ) -> Self {
        Self {
            asset_key: asset_key.into(),
            bytes_hash: hash_image_bytes(image_bytes),
            max_num_patches,
        }
    }
}

/// Deterministic 64-bit FNV-1a hash over raw image bytes (avoids extra hash-crate dependencies).
pub fn hash_image_bytes(bytes: &[u8]) -> u64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;
    let mut h = FNV_OFFSET_BASIS ^ (bytes.len() as u64);
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Reusable SigLIP2 + pixel-shuffle projector outputs for a single preprocessed image.
#[derive(Debug, Clone)]
pub struct EncodedVisionPrefix {
    pub vis_out: Tensor,
    pub vis_pref: Tensor,
    pub prefix: Tensor,
    pub hg: usize,
    pub wg: usize,
    pub hp: usize,
    pub wp: usize,
}

/// Request-scoped cache for both preprocessed image patches and encoded vision prefixes.
#[derive(Debug, Default)]
pub struct BoxImagePrepCache {
    prep: HashMap<BoxImageKey, Arc<PreprocessedImage>>,
    encoded: HashMap<BoxEncodedVisionKey, Arc<EncodedVisionPrefix>>,
}

impl BoxImagePrepCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn prep_len(&self) -> usize {
        self.prep.len()
    }

    pub fn encoded_len(&self) -> usize {
        self.encoded.len()
    }

    pub fn get_prep(
        &self,
        asset_key: &str,
        max_num_patches: usize,
    ) -> Option<&Arc<PreprocessedImage>> {
        let key = BoxImageKey::new(asset_key, max_num_patches);
        self.prep.get(&key)
    }

    pub fn insert_prep(
        &mut self,
        asset_key: impl Into<String>,
        max_num_patches: usize,
        img: Arc<PreprocessedImage>,
    ) {
        self.prep
            .insert(BoxImageKey::new(asset_key, max_num_patches), img);
    }

    /// Return cached preprocessed image for `(asset_key, max_num_patches)` or compute and store it once.
    pub fn get_or_preprocess<F>(
        &mut self,
        asset_key: &str,
        max_num_patches: usize,
        preprocess_fn: F,
    ) -> Result<Arc<PreprocessedImage>>
    where
        F: FnOnce() -> Result<PreprocessedImage>,
    {
        let key = BoxImageKey::new(asset_key, max_num_patches);
        if let Some(cached) = self.prep.get(&key) {
            return Ok(Arc::clone(cached));
        }
        let built = Arc::new(preprocess_fn()?);
        self.prep.insert(key, Arc::clone(&built));
        Ok(built)
    }

    pub fn get_encoded(
        &self,
        asset_key: &str,
        image_bytes: &[u8],
        max_num_patches: usize,
    ) -> Option<&Arc<EncodedVisionPrefix>> {
        let key = BoxEncodedVisionKey::from_bytes(asset_key, image_bytes, max_num_patches);
        self.encoded.get(&key)
    }

    pub fn insert_encoded(
        &mut self,
        asset_key: impl Into<String>,
        image_bytes: &[u8],
        max_num_patches: usize,
        prefix: Arc<EncodedVisionPrefix>,
    ) {
        let key = BoxEncodedVisionKey::from_bytes(asset_key, image_bytes, max_num_patches);
        self.encoded.insert(key, prefix);
    }

    /// Return cached SigLIP2/projector prefix for `(asset_key, bytes_hash, max_num_patches)` or encode once.
    pub fn get_or_encode<F>(
        &mut self,
        asset_key: &str,
        image_bytes: &[u8],
        max_num_patches: usize,
        encode_fn: F,
    ) -> Result<Arc<EncodedVisionPrefix>>
    where
        F: FnOnce() -> Result<EncodedVisionPrefix>,
    {
        let key = BoxEncodedVisionKey::from_bytes(asset_key, image_bytes, max_num_patches);
        if let Some(cached) = self.encoded.get(&key) {
            return Ok(Arc::clone(cached));
        }
        let built = Arc::new(encode_fn()?);
        self.encoded.insert(key, Arc::clone(&built));
        Ok(built)
    }
}

/// Resolved target scene and exemplar reference keys for a single `box` question.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoxQuestionPlan {
    pub qid: String,
    pub target_asset_key: String,
    pub exemplar_asset_keys: Vec<String>,
    pub max_num_patches: usize,
}

/// Request-wide `box` execution plan with deduplicated `(asset_key, max_num_patches)` encoding list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrossRefBoxPlan {
    pub questions: Vec<BoxQuestionPlan>,
    pub unique_images: Vec<BoxImageKey>,
}

fn has_canvas_preposition_before(haystack: &str, key: &str) -> bool {
    if key.is_empty() {
        return false;
    }
    let mut search_start = 0usize;
    while let Some(rel) = haystack[search_start..].find(key) {
        let pos = search_start + rel;
        let prefix = haystack[..pos]
            .trim_end()
            .trim_end_matches(|c| matches!(c, '<' | '`' | '"' | '\''))
            .trim_end();
        let word_start = prefix
            .rfind(|c: char| !c.is_ascii_alphabetic())
            .map(|i| i + 1)
            .unwrap_or(0);
        let word = &prefix[word_start..];
        if matches!(
            word.to_ascii_lowercase().as_str(),
            "in" | "inside" | "within" | "on" | "onto" | "across"
        ) {
            return true;
        }
        search_start = pos + key.len();
    }
    false
}

/// Select the target scene image key (coordinate canvas) and any distinct visual query exemplar keys
/// referenced in `raw_instr` (matching `SpatialBoxHead v2.5` cross-ref routing).
pub fn select_box_target_and_exemplars(
    raw_instr: &Value,
    img_keys: &[String],
    state_img_keys: &[String],
    shared_img_keys: &[String],
    state_path_to_img_keys: &HashMap<String, Vec<String>>,
    leaf_to_img_paths: &HashMap<String, Vec<String>>,
) -> (String, Vec<String>) {
    let direct_hits = find_referenced_asset_keys(raw_instr, img_keys);
    let state_set: HashSet<&str> = state_img_keys.iter().map(String::as_str).collect();
    let instr_text = match raw_instr {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };

    let mut target_key: Option<String> = direct_hits
        .iter()
        .find(|k| state_set.contains(k.as_str()))
        .cloned();

    if target_key.is_none() {
        target_key = direct_hits
            .iter()
            .find(|k| has_canvas_preposition_before(&instr_text, k))
            .cloned();
    }

    if target_key.is_none() {
        for b_ref in extract_backtick_paths(raw_instr) {
            if let Some(hits) = state_path_to_img_keys.get(&b_ref) {
                if let Some(first) = hits.first() {
                    target_key = Some(first.clone());
                    break;
                }
            }
            if let Some(matches) = leaf_to_img_paths.get(&b_ref) {
                if matches.len() == 1 {
                    if let Some(first) = state_path_to_img_keys
                        .get(&matches[0])
                        .and_then(|v| v.first())
                    {
                        target_key = Some(first.clone());
                        break;
                    }
                }
            }
        }
    }

    let chosen_key = target_key
        .or_else(|| state_img_keys.first().cloned())
        .or_else(|| direct_hits.first().cloned())
        .or_else(|| shared_img_keys.first().cloned())
        .or_else(|| img_keys.first().cloned())
        .unwrap_or_else(|| "__extra_image_0".to_string());

    let exemplars: Vec<String> = direct_hits
        .into_iter()
        .filter(|k| k != &chosen_key)
        .collect();
    (chosen_key, exemplars)
}

/// Plan once-per-request preprocessing and once-per-unique-image SigLIP2 encoding across all `box` questions.
pub fn select_box_assets_dedup(
    questions: &[(String, &Value, usize)],
    img_keys: &[String],
    state_img_keys: &[String],
    shared_img_keys: &[String],
    state_path_to_img_keys: &HashMap<String, Vec<String>>,
    leaf_to_img_paths: &HashMap<String, Vec<String>>,
) -> CrossRefBoxPlan {
    let mut planned = Vec::with_capacity(questions.len());
    let mut unique_images = Vec::new();
    let mut seen: HashSet<BoxImageKey> = HashSet::new();

    for (qid, raw_instr, max_num_patches) in questions {
        let (target_asset_key, exemplar_asset_keys) = select_box_target_and_exemplars(
            raw_instr,
            img_keys,
            state_img_keys,
            shared_img_keys,
            state_path_to_img_keys,
            leaf_to_img_paths,
        );

        let target_key = BoxImageKey::new(target_asset_key.clone(), *max_num_patches);
        if seen.insert(target_key.clone()) {
            unique_images.push(target_key);
        }
        for ex_key in &exemplar_asset_keys {
            let k = BoxImageKey::new(ex_key.clone(), *max_num_patches);
            if seen.insert(k.clone()) {
                unique_images.push(k);
            }
        }

        planned.push(BoxQuestionPlan {
            qid: qid.clone(),
            target_asset_key,
            exemplar_asset_keys,
            max_num_patches: *max_num_patches,
        });
    }

    CrossRefBoxPlan {
        questions: planned,
        unique_images,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn dummy_preprocessed(hp: usize, wp: usize) -> PreprocessedImage {
        PreprocessedImage {
            patches: vec![0.0_f32; hp * wp * 4],
            hp,
            wp,
            orig_w: wp * 16,
            orig_h: hp * 16,
        }
    }

    fn dummy_encoded(hg: usize, wg: usize) -> Result<EncodedVisionPrefix> {
        let dev = Device::Cpu;
        Ok(EncodedVisionPrefix {
            vis_out: Tensor::zeros((hg * wg * 4, 8), DType::F32, &dev)?,
            vis_pref: Tensor::zeros((hg * wg, 8), DType::F32, &dev)?,
            prefix: Tensor::zeros((hg * wg + 2, 8), DType::F32, &dev)?,
            hg,
            wg,
            hp: hg * 2,
            wp: wg * 2,
        })
    }

    #[test]
    fn four_box_questions_sharing_scene_preprocess_and_encode_once() -> Result<()> {
        let img_keys = vec!["shelf_liquids".to_string()];
        let state_img_keys = vec!["shelf_liquids".to_string()];
        let shared_img_keys = state_img_keys.clone();
        let state_paths = HashMap::new();
        let leaf_paths = HashMap::new();

        let q_vals = [
            Value::String("Locate the green bottle".into()),
            Value::String("Locate the milk carton".into()),
            Value::String("Locate the orange juice".into()),
            Value::String("Locate the soda can".into()),
        ];
        let questions: Vec<(String, &Value, usize)> = q_vals
            .iter()
            .enumerate()
            .map(|(i, v)| (format!("q{i}"), v, 1024))
            .collect();

        let plan = select_box_assets_dedup(
            &questions,
            &img_keys,
            &state_img_keys,
            &shared_img_keys,
            &state_paths,
            &leaf_paths,
        );
        assert_eq!(plan.questions.len(), 4);
        assert_eq!(
            plan.unique_images,
            vec![BoxImageKey::new("shelf_liquids", 1024)]
        );

        let mut cache = BoxImagePrepCache::new();
        let preprocess_count = AtomicUsize::new(0);
        let encode_count = AtomicUsize::new(0);
        let shelf_bytes = b"fake-png-shelf-liquids";

        let mut refs = Vec::new();
        for q in &plan.questions {
            let pre = cache.get_or_preprocess(&q.target_asset_key, q.max_num_patches, || {
                preprocess_count.fetch_add(1, Ordering::SeqCst);
                Ok(dummy_preprocessed(32, 32))
            })?;
            let enc = cache.get_or_encode(
                &q.target_asset_key,
                shelf_bytes,
                q.max_num_patches,
                || {
                    encode_count.fetch_add(1, Ordering::SeqCst);
                    dummy_encoded(pre.hp / 2, pre.wp / 2)
                },
            )?;
            refs.push(enc);
        }

        assert_eq!(preprocess_count.load(Ordering::SeqCst), 1);
        assert_eq!(encode_count.load(Ordering::SeqCst), 1);
        assert_eq!(cache.prep_len(), 1);
        assert_eq!(cache.encoded_len(), 1);
        for r in &refs[1..] {
            assert!(Arc::ptr_eq(&refs[0], r));
        }
        Ok(())
    }

    #[test]
    fn distinct_resolutions_and_bytes_invalidate_cleanly() -> Result<()> {
        let mut cache = BoxImagePrepCache::new();
        let preprocess_count = AtomicUsize::new(0);
        let encode_count = AtomicUsize::new(0);

        let bytes_v1 = b"shelf-image-v1";
        let bytes_v2 = b"shelf-image-v2";

        let pre_256 = cache.get_or_preprocess("shelf_liquids", 256, || {
            preprocess_count.fetch_add(1, Ordering::SeqCst);
            Ok(dummy_preprocessed(16, 16))
        })?;
        let pre_1024 = cache.get_or_preprocess("shelf_liquids", 1024, || {
            preprocess_count.fetch_add(1, Ordering::SeqCst);
            Ok(dummy_preprocessed(32, 32))
        })?;
        assert!(!Arc::ptr_eq(&pre_256, &pre_1024));
        assert_eq!(preprocess_count.load(Ordering::SeqCst), 2);

        let enc_256 = cache.get_or_encode("shelf_liquids", bytes_v1, 256, || {
            encode_count.fetch_add(1, Ordering::SeqCst);
            dummy_encoded(8, 8)
        })?;
        let enc_1024 = cache.get_or_encode("shelf_liquids", bytes_v1, 1024, || {
            encode_count.fetch_add(1, Ordering::SeqCst);
            dummy_encoded(16, 16)
        })?;
        let enc_1024_v2 = cache.get_or_encode("shelf_liquids", bytes_v2, 1024, || {
            encode_count.fetch_add(1, Ordering::SeqCst);
            dummy_encoded(16, 16)
        })?;

        assert_eq!(encode_count.load(Ordering::SeqCst), 3);
        assert!(!Arc::ptr_eq(&enc_256, &enc_1024));
        assert!(!Arc::ptr_eq(&enc_1024, &enc_1024_v2));

        // Repeat hit on (shelf_liquids, bytes_v1, 1024) must not re-encode
        let enc_1024_hit = cache.get_or_encode("shelf_liquids", bytes_v1, 1024, || {
            encode_count.fetch_add(1, Ordering::SeqCst);
            dummy_encoded(16, 16)
        })?;
        assert_eq!(encode_count.load(Ordering::SeqCst), 3);
        assert!(Arc::ptr_eq(&enc_1024, &enc_1024_hit));
        Ok(())
    }

    #[test]
    fn cross_ref_scene_and_exemplar_cache_hits() -> Result<()> {
        let img_keys = vec![
            "shelf_liquids".to_string(),
            "water_molecule".to_string(),
            "milk_carton".to_string(),
        ];
        let state_img_keys = vec!["shelf_liquids".to_string()];
        let shared_img_keys = state_img_keys.clone();
        let state_paths = HashMap::new();
        let leaf_paths = HashMap::new();

        let q1 = Value::String("Where is <water_molecule>?".into());
        let q2 = Value::String("Where is <water_molecule> next to <milk_carton>?".into());
        let questions = vec![
            ("q1".to_string(), &q1, 1024),
            ("q2".to_string(), &q2, 1024),
        ];

        let plan = select_box_assets_dedup(
            &questions,
            &img_keys,
            &state_img_keys,
            &shared_img_keys,
            &state_paths,
            &leaf_paths,
        );

        assert_eq!(plan.questions[0].target_asset_key, "shelf_liquids");
        assert_eq!(
            plan.questions[0].exemplar_asset_keys,
            vec!["water_molecule".to_string()]
        );
        assert_eq!(plan.questions[1].target_asset_key, "shelf_liquids");
        assert_eq!(
            plan.questions[1].exemplar_asset_keys,
            vec!["water_molecule".to_string(), "milk_carton".to_string()]
        );
        assert_eq!(
            plan.unique_images,
            vec![
                BoxImageKey::new("shelf_liquids", 1024),
                BoxImageKey::new("water_molecule", 1024),
                BoxImageKey::new("milk_carton", 1024),
            ]
        );

        let mut payloads: HashMap<&str, &[u8]> = HashMap::new();
        payloads.insert("shelf_liquids", b"bytes-shelf");
        payloads.insert("water_molecule", b"bytes-water");
        payloads.insert("milk_carton", b"bytes-milk");

        let mut cache = BoxImagePrepCache::new();
        let preprocess_count = AtomicUsize::new(0);
        let encode_count = AtomicUsize::new(0);

        for key in &plan.unique_images {
            let bytes = payloads[key.asset_key.as_str()];
            let pre = cache.get_or_preprocess(&key.asset_key, key.max_num_patches, || {
                preprocess_count.fetch_add(1, Ordering::SeqCst);
                Ok(dummy_preprocessed(16, 16))
            })?;
            cache.get_or_encode(&key.asset_key, bytes, key.max_num_patches, || {
                encode_count.fetch_add(1, Ordering::SeqCst);
                dummy_encoded(pre.hp / 2, pre.wp / 2)
            })?;
        }

        // Subsequent per-question lookups for scene + exemplars are 100% cache hits.
        for q in &plan.questions {
            assert!(cache
                .get_encoded(
                    &q.target_asset_key,
                    payloads[q.target_asset_key.as_str()],
                    q.max_num_patches
                )
                .is_some());
            for ex in &q.exemplar_asset_keys {
                assert!(cache
                    .get_encoded(ex, payloads[ex.as_str()], q.max_num_patches)
                    .is_some());
            }
        }

        assert_eq!(preprocess_count.load(Ordering::SeqCst), 3);
        assert_eq!(encode_count.load(Ordering::SeqCst), 3);
        Ok(())
    }
}
