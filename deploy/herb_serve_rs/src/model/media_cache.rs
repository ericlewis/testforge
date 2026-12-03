//! Content-addressed bounded LRU cache for encoded multimodal `MediaContext` tensors.
//!
//! Skips redundant SigLIP2 vision & Dasheng audio encoder passes (`media_enc: ~15-35ms -> ~0.05ms`)
//! when repeated `/v1/systemone` requests ask follow-up questions over the same image/audio assets.
//! Uses zero external dependencies (self-contained FIPS 180-4 SHA-256).

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use crate::media::{DecodedAudio, PreprocessedImage};
use crate::render::MediaContext;

const DEFAULT_CACHE_CAPACITY: usize = 32;
#[cfg(feature = "flash-attn")]
const DEFAULT_PREFIX_KV_CACHE_CAPACITY: usize = 4;

/// Compact FIPS 180-4 SHA-256 streaming hasher (zero external crate dependencies).
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            Self::compress(&mut self.state, &block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn update_usize(&mut self, val: usize) {
        self.update(&(val as u64).to_le_bytes());
    }

    fn update_f32_slice(&mut self, vals: &[f32]) {
        self.update_usize(vals.len());
        // SAFETY: `f32` has no padding bytes and `align_to` produces a valid byte view.
        let bytes = unsafe {
            std::slice::from_raw_parts(vals.as_ptr() as *const u8, std::mem::size_of_val(vals))
        };
        self.update(bytes);
    }

    fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

/// Deterministic SHA-256 content key covering raw compressed image bytes, decoded audio samples,
/// and vision preprocessing parameters (`patch_size`, `patch_cap`).
///
/// Checking this key in `api::preprocess_and_encode_media` skips BOTH CPU image decode/resize
/// (`media_pre`) AND GPU SigLIP2/Dasheng forward (`media_enc`) on cache hits, while avoiding
/// hashing ~786 KB of `f32` patches per image on the GPU worker thread.
pub fn raw_media_job_key(
    images: &[Vec<u8>],
    audios: &[DecodedAudio],
    patch_size: usize,
    patch_cap: usize,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"herb-raw-media-v1");
    h.update_usize(patch_size);
    h.update_usize(patch_cap);
    h.update_usize(images.len());
    for img_bytes in images {
        h.update_usize(img_bytes.len());
        h.update(img_bytes);
    }
    h.update_usize(audios.len());
    for clip in audios {
        h.update_f32_slice(&clip.samples_16k);
    }
    h.finalize()
}

/// Deterministic SHA-256 content key for a single image payload + vision preprocessing params.
pub fn raw_image_asset_key(image_bytes: &[u8], patch_size: usize, patch_cap: usize) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"herb-raw-img-v1");
    h.update_usize(patch_size);
    h.update_usize(patch_cap);
    h.update_usize(image_bytes.len());
    h.update(image_bytes);
    h.finalize()
}

/// Deterministic SHA-256 content key for a single decoded 16 kHz audio payload.
pub fn raw_audio_asset_key(audio: &DecodedAudio) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"herb-raw-aud-v1");
    h.update_f32_slice(&audio.samples_16k);
    h.finalize()
}

/// Deterministic SHA-256 content key covering all preprocessed image patches/dims and audio mels.
pub fn media_job_key(
    images: &[PreprocessedImage],
    audios: &[(Vec<f32>, usize, usize)],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"herb-media-ctx-v1");
    h.update_usize(images.len());
    for im in images {
        h.update_usize(im.hp);
        h.update_usize(im.wp);
        h.update_f32_slice(&im.patches);
    }
    h.update_usize(audios.len());
    for (mel, t_mel, actual_frames) in audios {
        h.update_usize(*t_mel);
        h.update_usize(*actual_frames);
        h.update_f32_slice(mel);
    }
    h.finalize()
}

/// Deterministic SHA-256 content key covering `prefix_ids` and optional adapter name
/// for bounding and indexing cached `1x` shared-state `StatePrefixKv` entries.
pub fn prefix_kv_cache_key(prefix_ids: &[u32], adapter_name: Option<&str>) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"herb-prefix-kv-v1");
    h.update_usize(prefix_ids.len());
    for &id in prefix_ids {
        h.update(&id.to_le_bytes());
    }
    match adapter_name {
        Some(name) => {
            h.update(&[1u8]);
            h.update_usize(name.len());
            h.update(name.as_bytes());
        }
        None => {
            h.update(&[0u8]);
        }
    }
    h.finalize()
}

struct LruInner<V> {
    map: HashMap<[u8; 32], V>,
    order: VecDeque<[u8; 32]>,
}

/// Thread-safe bounded LRU cache keyed by 256-bit content hashes.
pub struct BoundedLruCache<V> {
    capacity: usize,
    inner: Mutex<LruInner<V>>,
}

impl<V: Clone> BoundedLruCache<V> {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            inner: Mutex::new(LruInner {
                map: HashMap::with_capacity(capacity.min(64)),
                order: VecDeque::with_capacity(capacity.min(64)),
            }),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.capacity > 0
    }

    pub fn contains(&self, key: &[u8; 32]) -> bool {
        if self.capacity == 0 {
            return false;
        }
        self.inner
            .lock()
            .map(|guard| guard.map.contains_key(key))
            .unwrap_or(false)
    }

    pub fn get(&self, key: &[u8; 32]) -> Option<V> {
        if self.capacity == 0 {
            return None;
        }
        let mut guard = self.inner.lock().ok()?;
        let val = guard.map.get(key).cloned()?;
        if let Some(pos) = guard.order.iter().position(|k| k == key) {
            guard.order.remove(pos);
            guard.order.push_back(*key);
        }
        Some(val)
    }

    pub fn insert(&self, key: [u8; 32], value: V) {
        if self.capacity == 0 {
            return;
        }
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        if guard.map.contains_key(&key) {
            guard.map.insert(key, value);
            if let Some(pos) = guard.order.iter().position(|k| k == &key) {
                guard.order.remove(pos);
            }
            guard.order.push_back(key);
            return;
        }
        while guard.order.len() >= self.capacity {
            if let Some(oldest) = guard.order.pop_front() {
                guard.map.remove(&oldest);
            }
        }
        guard.order.push_back(key);
        guard.map.insert(key, value);
    }
}

/// Thread-safe bounded LRU cache mapping `media_job_key` -> `Arc<MediaContext>`.
pub type MediaContextCache = BoundedLruCache<Arc<MediaContext>>;

impl MediaContextCache {
    pub fn from_env() -> Self {
        let cap = std::env::var("HERB_MEDIA_CACHE_ENTRIES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_CACHE_CAPACITY);
        Self::new(cap)
    }
}

#[cfg(feature = "flash-attn")]
pub type PrefixKvCache = BoundedLruCache<Arc<crate::model::ultrabert::StatePrefixKv>>;

#[cfg(feature = "flash-attn")]
pub fn prefix_kv_cache_from_env() -> PrefixKvCache {
    let cap = std::env::var("HERB_PREFIX_KV_CACHE_ENTRIES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_PREFIX_KV_CACHE_CAPACITY);
    BoundedLruCache::new(cap)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8; 32]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        let h_empty = Sha256::new().finalize();
        assert_eq!(
            hex(&h_empty),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let mut h_abc = Sha256::new();
        h_abc.update(b"abc");
        assert_eq!(
            hex(&h_abc.finalize()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn media_context_lru_hit_eviction_and_disabled() {
        let mk_ctx = |len: usize| {
            Arc::new(MediaContext {
                prefix: None,
                prefix_len: len,
                vis_grids: None,
                vis_proj_shapes: None,
                vis_pooled: None,
                box_static_feats: Arc::new(std::sync::OnceLock::new()),
                aud_seq: None,
                eg2_image_embeds: Vec::new(),
                eg2_audio_embeds: Vec::new(),
                use_vision: true,
                use_audio: false,
            })
        };

        let cache = MediaContextCache::new(2);
        let k1 = [1u8; 32];
        let k2 = [2u8; 32];
        let k3 = [3u8; 32];

        cache.insert(k1, mk_ctx(10));
        cache.insert(k2, mk_ctx(20));
        // Touch k1 so k2 becomes LRU
        assert_eq!(cache.get(&k1).unwrap().prefix_len, 10);
        // Insert k3 -> evicts k2
        cache.insert(k3, mk_ctx(30));
        assert!(cache.get(&k2).is_none());
        assert_eq!(cache.get(&k1).unwrap().prefix_len, 10);
        assert_eq!(cache.get(&k3).unwrap().prefix_len, 30);

        let disabled = MediaContextCache::new(0);
        disabled.insert(k1, mk_ctx(99));
        assert!(disabled.get(&k1).is_none());
    }

    #[test]
    fn media_job_key_distinguishes_dims_and_audio_frames() {
        let im_a = PreprocessedImage {
            patches: vec![0.1, 0.2, 0.3, 0.4],
            hp: 2,
            wp: 2,
            orig_w: 32,
            orig_h: 32,
        };
        let im_b = PreprocessedImage {
            patches: vec![0.1, 0.2, 0.3, 0.4],
            hp: 4,
            wp: 1,
            orig_w: 32,
            orig_h: 32,
        };
        assert_ne!(media_job_key(&[im_a.clone()], &[]), media_job_key(&[im_b], &[]));
        assert_eq!(media_job_key(&[im_a.clone()], &[]), media_job_key(&[im_a], &[]));
    }

    #[test]
    fn raw_media_job_key_distinguishes_patch_cap_bytes_and_audio() {
        let img1 = vec![0x89, 0x50, 0x4e, 0x47, 1, 2, 3];
        let img2 = vec![0x89, 0x50, 0x4e, 0x47, 1, 2, 4];
        let aud1 = DecodedAudio {
            samples_16k: vec![0.0, 0.25, -0.5],
        };
        let aud2 = DecodedAudio {
            samples_16k: vec![0.0, 0.25, -0.4],
        };
        let k_base = raw_media_job_key(&[img1.clone()], &[aud1.clone()], 16, 256);
        assert_eq!(k_base, raw_media_job_key(&[img1.clone()], &[aud1.clone()], 16, 256));
        assert_ne!(k_base, raw_media_job_key(&[img1.clone()], &[aud1.clone()], 16, 512));
        assert_ne!(k_base, raw_media_job_key(&[img2], &[aud1], 16, 256));
        assert_ne!(k_base, raw_media_job_key(&[img1], &[aud2], 16, 256));
    }

    #[test]
    fn prefix_kv_cache_key_distinguishes_tokens_and_adapter() {
        let ids_a = [0u32, 11, 22, 33];
        let ids_b = [0u32, 11, 22, 34];
        let k_base = prefix_kv_cache_key(&ids_a, None);
        assert_eq!(k_base, prefix_kv_cache_key(&ids_a, None));
        assert_ne!(k_base, prefix_kv_cache_key(&ids_b, None));
        assert_ne!(k_base, prefix_kv_cache_key(&ids_a, Some("router")));
        assert_ne!(
            prefix_kv_cache_key(&ids_a, Some("router")),
            prefix_kv_cache_key(&ids_a, Some("guardrail_tool"))
        );
    }

    #[test]
    fn raw_single_asset_keys_distinguish_payloads_and_caps() {
        let img_a = vec![1u8, 2, 3];
        let img_b = vec![1u8, 2, 4];
        let aud_a = DecodedAudio {
            samples_16k: vec![0.1, -0.2],
        };
        let aud_b = DecodedAudio {
            samples_16k: vec![0.1, -0.3],
        };
        assert_eq!(
            raw_image_asset_key(&img_a, 16, 2520),
            raw_image_asset_key(&img_a, 16, 2520)
        );
        assert_ne!(
            raw_image_asset_key(&img_a, 16, 2520),
            raw_image_asset_key(&img_b, 16, 2520)
        );
        assert_ne!(
            raw_image_asset_key(&img_a, 16, 2520),
            raw_image_asset_key(&img_a, 16, 512)
        );
        assert_eq!(raw_audio_asset_key(&aud_a), raw_audio_asset_key(&aud_a));
        assert_ne!(raw_audio_asset_key(&aud_a), raw_audio_asset_key(&aud_b));
    }

    #[test]
    fn bounded_lru_contains_and_eviction() {
        let cache = BoundedLruCache::new(2);
        let k1 = [10u8; 32];
        let k2 = [20u8; 32];
        let k3 = [30u8; 32];
        cache.insert(k1, 1usize);
        cache.insert(k2, 2usize);
        assert!(cache.contains(&k1));
        assert_eq!(cache.get(&k1), Some(1));
        cache.insert(k3, 3usize);
        assert!(!cache.contains(&k2));
        assert!(cache.contains(&k1));
        assert!(cache.contains(&k3));
    }
}
