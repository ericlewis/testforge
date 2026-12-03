//! Asset decoding (base64, data URI, multipart parts, raw arrays), zstd inflation, and placeholder routing.

use anyhow::{bail, Result};
use base64::Engine as _;
use indexmap::IndexMap;
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::io::{Cursor, Read};

use crate::config::ModelCapabilities;
use crate::media::{decode_audio_bytes_to_16k_mono, resample_to_16k, DecodedAudio};

pub const MAX_BODY_BYTES: usize = 50 * 1024 * 1024; // 50 MiB

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZstdError {
    TooLarge,
    InvalidStream,
}

/// Inflate a `Content-Encoding: zstd` payload with a strict output byte ceiling (zip-bomb guard).
pub fn inflate_zstd_limited(compressed: &[u8], max_bytes: usize) -> std::result::Result<Vec<u8>, ZstdError> {
    let mut decoder = ruzstd::decoding::StreamingDecoder::new(Cursor::new(compressed))
        .map_err(|_| ZstdError::InvalidStream)?;
    let mut out = Vec::new();
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let n = decoder.read(&mut chunk).map_err(|_| ZstdError::InvalidStream)?;
        if n == 0 {
            break;
        }
        if out.len().saturating_add(n) > max_bytes {
            return Err(ZstdError::TooLarge);
        }
        out.extend_from_slice(&chunk[..n]);
    }
    Ok(out)
}

fn strip_data_uri(raw: &str) -> Result<&str> {
    let s = raw.trim();
    if s.len() >= 5 && s[..5].eq_ignore_ascii_case("data:") {
        let Some(comma) = s.find(',') else {
            bail!("Invalid data URI: expected 'data:<mime>;base64,<payload>'.");
        };
        if !s[..comma].to_ascii_lowercase().contains(";base64") {
            bail!("Invalid data URI: expected 'data:<mime>;base64,<payload>'.");
        }
        return Ok(&s[(comma + 1)..]);
    }
    Ok(s)
}

pub fn decode_base64_bytes(raw: &str, label: &str) -> Result<Vec<u8>> {
    let payload = strip_data_uri(raw)?;
    let cleaned: String = payload.chars().filter(|c| !c.is_whitespace()).collect();
    if cleaned.is_empty() {
        bail!("Empty base64 payload for {label}.");
    }
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(cleaned.as_bytes())
        .map_err(|e| anyhow::anyhow!("Invalid base64 payload for {label}: {e}"))?;
    if decoded.is_empty() {
        bail!("Decoded empty bytes for {label}.");
    }
    Ok(decoded)
}

pub fn decode_image_value(
    item: &Value,
    multipart_files: &HashMap<String, Vec<u8>>,
    label: &str,
) -> Result<Vec<u8>> {
    match item {
        Value::String(s) => decode_base64_bytes(s, label),
        Value::Object(map) => {
            if let Some(part_v) = map.get("part").filter(|v| !v.is_null()) {
                let part_name = part_v
                    .as_str()
                    .map(str::trim)
                    .unwrap_or("");
                if part_name.is_empty() {
                    bail!("Empty multipart part name for {label}.");
                }
                let Some(raw) = multipart_files.get(part_name) else {
                    bail!("Missing multipart file part {part_name:?} for {label}.");
                };
                if raw.is_empty() {
                    bail!("Empty multipart file part {part_name:?} for {label}.");
                }
                return Ok(raw.clone());
            }
            for key in ["data_base64", "base64", "b64"] {
                if let Some(v) = map.get(key).filter(|v| !v.is_null()) {
                    let Some(s) = v.as_str() else {
                        bail!("Field {key:?} for {label} must be a base64 string.");
                    };
                    return decode_base64_bytes(s, label);
                }
            }
            bail!("Image asset {label} must provide 'data_base64' or 'part'.");
        }
        _ => bail!("Unsupported image input type for {label}."),
    }
}

pub fn decode_audio_value(
    item: &Value,
    default_sr: u32,
    multipart_files: &HashMap<String, Vec<u8>>,
    label: &str,
) -> Result<DecodedAudio> {
    match item {
        Value::String(s) => {
            let bytes = decode_base64_bytes(s, label)?;
            decode_audio_bytes_to_16k_mono(&bytes, default_sr)
        }
        Value::Object(map) => {
            if let Some(arr_v) = map.get("array").filter(|v| !v.is_null()) {
                let Some(arr) = arr_v.as_array() else {
                    bail!("Audio 'array' for {label} must be a list of numbers.");
                };
                if arr.is_empty() {
                    bail!("Empty audio array for {label}.");
                }
                let mut samples = Vec::with_capacity(arr.len());
                for elem in arr {
                    if let Some(f) = elem.as_f64() {
                        samples.push(f as f32);
                    } else if let Some(sub) = elem.as_array() {
                        // Multi-channel frame: average channels
                        let mut sum = 0.0_f64;
                        let mut cnt = 0usize;
                        for ch in sub {
                            if let Some(cf) = ch.as_f64() {
                                sum += cf;
                                cnt += 1;
                            }
                        }
                        if cnt > 0 {
                            samples.push((sum / cnt as f64) as f32);
                        }
                    } else {
                        bail!("Audio 'array' for {label} contains non-numeric values.");
                    }
                }
                if samples.is_empty() {
                    bail!("Empty audio array for {label}.");
                }
                let sr = map
                    .get("sampling_rate")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as u32)
                    .unwrap_or(default_sr);
                return Ok(DecodedAudio {
                    samples_16k: resample_to_16k(&samples, sr),
                });
            }
            if let Some(part_v) = map.get("part").filter(|v| !v.is_null()) {
                let part_name = part_v.as_str().map(str::trim).unwrap_or("");
                if part_name.is_empty() {
                    bail!("Empty multipart part name for {label}.");
                }
                let Some(raw) = multipart_files.get(part_name) else {
                    bail!("Missing multipart file part {part_name:?} for {label}.");
                };
                return decode_audio_bytes_to_16k_mono(raw, default_sr);
            }
            for key in ["data_base64", "base64", "b64"] {
                if let Some(v) = map.get(key).filter(|v| !v.is_null()) {
                    let Some(s) = v.as_str() else {
                        bail!("Field {key:?} for {label} must be a base64 string.");
                    };
                    let bytes = decode_base64_bytes(s, label)?;
                    return decode_audio_bytes_to_16k_mono(&bytes, default_sr);
                }
            }
            bail!("Audio asset {label} must provide 'data_base64', 'part', or 'array'.");
        }
        _ => bail!("Unsupported audio input type for {label}."),
    }
}

#[derive(Debug, Default)]
pub struct ExtractedAssets {
    pub named_images: IndexMap<String, Vec<u8>>,
    pub named_audios: IndexMap<String, DecodedAudio>,
    pub extra_images: Vec<Vec<u8>>,
    pub extra_audios: Vec<DecodedAudio>,
}

impl ExtractedAssets {
    pub fn has_any_images(&self) -> bool {
        !self.named_images.is_empty() || !self.extra_images.is_empty()
    }

    pub fn has_any_audio(&self) -> bool {
        !self.named_audios.is_empty() || !self.extra_audios.is_empty()
    }
}

pub fn extract_assets_from_payload(
    payload: &Map<String, Value>,
    caps: ModelCapabilities,
    multipart_files: &HashMap<String, Vec<u8>>,
) -> Result<ExtractedAssets> {
    let mut out = ExtractedAssets::default();
    let default_sr = payload
        .get("sampling_rate")
        .and_then(|v| v.as_u64())
        .map(|n| n as u32)
        .unwrap_or(16000);

    if let Some(assets_v) = payload.get("assets").filter(|v| !v.is_null()) {
        let Some(amap) = assets_v.as_object() else {
            bail!("`assets` must be a JSON object mapping asset names to asset specs.");
        };
        for (name, spec) in amap {
            let Some(sobj) = spec.as_object() else {
                bail!("Asset {name:?} must be an object.");
            };
            let atype = sobj
                .get("type")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            match atype.as_str() {
                "image" => {
                    if !caps.vision {
                        bail!("Image assets require a vision-language model and are not supported by this text-only model.");
                    }
                    let bytes =
                        decode_image_value(spec, multipart_files, &format!("assets.{name}"))?;
                    out.named_images.insert(name.clone(), bytes);
                }
                "audio" => {
                    if !caps.audio {
                        bail!("Audio assets require an audio-capable model (e.g. herb-omni) and are not supported by this model.");
                    }
                    let sr = sobj
                        .get("sampling_rate")
                        .and_then(|v| v.as_u64())
                        .map(|n| n as u32)
                        .unwrap_or(default_sr);
                    let aud = decode_audio_value(
                        spec,
                        sr,
                        multipart_files,
                        &format!("assets.{name}"),
                    )?;
                    out.named_audios.insert(name.clone(), aud);
                }
                other => {
                    bail!("Unsupported asset type {other:?} for asset {name:?}; expected 'image' or 'audio'.");
                }
            }
        }
    }

    if let Some(imgs_v) = payload.get("images").filter(|v| !v.is_null()) {
        if !caps.vision {
            bail!("Image assets require a vision-language model and are not supported by this text-only model.");
        }
        match imgs_v {
            Value::Array(arr) => {
                for (idx, item) in arr.iter().enumerate() {
                    out.extra_images.push(decode_image_value(
                        item,
                        multipart_files,
                        &format!("images[{idx}]"),
                    )?);
                }
            }
            single => {
                out.extra_images
                    .push(decode_image_value(single, multipart_files, "images[0]")?);
            }
        }
    }

    if let Some(img_v) = payload.get("image").filter(|v| !v.is_null()) {
        if !caps.vision {
            bail!("Image assets require a vision-language model and are not supported by this text-only model.");
        }
        out.extra_images
            .push(decode_image_value(img_v, multipart_files, "image")?);
    }

    if let Some(aud_v) = payload.get("audio").filter(|v| !v.is_null()) {
        if !caps.audio {
            bail!("Audio assets require an audio-capable model (e.g. herb-omni) and are not supported by this model.");
        }
        match aud_v {
            Value::Array(arr) => {
                for (idx, item) in arr.iter().enumerate() {
                    out.extra_audios.push(decode_audio_value(
                        item,
                        default_sr,
                        multipart_files,
                        &format!("audio[{idx}]"),
                    )?);
                }
            }
            single => {
                out.extra_audios.push(decode_audio_value(
                    single,
                    default_sr,
                    multipart_files,
                    "audio[0]",
                )?);
            }
        }
    }

    Ok(out)
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Checks whether `key` occurs in `haystack` with non-word boundaries `(?<!\w)key(?!\w)`.
pub fn contains_word_bounded(haystack: &str, key: &str) -> bool {
    if key.is_empty() {
        return false;
    }
    if haystack == key {
        return true;
    }
    let mut search_start = 0usize;
    while let Some(rel) = haystack[search_start..].find(key) {
        let start = search_start + rel;
        let end = start + key.len();
        let prev_ok = haystack[..start]
            .chars()
            .next_back()
            .map(|c| !is_word_char(c))
            .unwrap_or(true);
        let next_ok = haystack[end..]
            .chars()
            .next()
            .map(|c| !is_word_char(c))
            .unwrap_or(true);
        if prev_ok && next_ok {
            return true;
        }
        // Advance by one char past start
        if let Some(ch) = haystack[start..].chars().next() {
            search_start = start + ch.len_utf8();
        } else {
            break;
        }
    }
    false
}

fn replace_word_bounded(haystack: &str, key: &str, rep: &str) -> String {
    if key.is_empty() || !haystack.contains(key) {
        return haystack.to_string();
    }
    let mut out = String::with_capacity(haystack.len());
    let mut cursor = 0usize;
    while let Some(rel) = haystack[cursor..].find(key) {
        let start = cursor + rel;
        let end = start + key.len();
        let prev_ok = haystack[..start]
            .chars()
            .next_back()
            .map(|c| !is_word_char(c))
            .unwrap_or(true);
        let next_ok = haystack[end..]
            .chars()
            .next()
            .map(|c| !is_word_char(c))
            .unwrap_or(true);
        if prev_ok && next_ok {
            out.push_str(&haystack[cursor..start]);
            out.push_str(rep);
            cursor = end;
        } else if let Some(ch) = haystack[start..].chars().next() {
            let next_pos = start + ch.len_utf8();
            out.push_str(&haystack[cursor..next_pos]);
            cursor = next_pos;
        } else {
            break;
        }
    }
    out.push_str(&haystack[cursor..]);
    out
}

pub fn find_referenced_asset_keys(val: &Value, keys: &[String]) -> Vec<String> {
    if keys.is_empty() {
        return Vec::new();
    }
    let mut found = Vec::new();
    let mut seen = HashSet::new();

    fn walk(val: &Value, keys: &[String], found: &mut Vec<String>, seen: &mut HashSet<String>) {
        match val {
            Value::String(s) => {
                for k in keys {
                    if !seen.contains(k) && contains_word_bounded(s, k) {
                        seen.insert(k.clone());
                        found.push(k.clone());
                    }
                }
            }
            Value::Object(map) => {
                for v in map.values() {
                    walk(v, keys, found, seen);
                }
            }
            Value::Array(arr) => {
                for item in arr {
                    walk(item, keys, found, seen);
                }
            }
            _ => {}
        }
    }

    walk(val, keys, &mut found, &mut seen);
    // Preserve canonical `keys` ordering (consistent with `[image 1]`, `[image 2]` numbering)
    let order: HashMap<&str, usize> = keys
        .iter()
        .enumerate()
        .map(|(i, k)| (k.as_str(), i))
        .collect();
    found.sort_by_key(|k| order.get(k.as_str()).copied().unwrap_or(usize::MAX));
    found
}

pub fn map_state_paths_to_asset_keys(
    state: &Value,
    keys: &[String],
) -> HashMap<String, Vec<String>> {
    let mut path_map = HashMap::new();
    if keys.is_empty() {
        return path_map;
    }

    fn walk(
        val: &Value,
        path: &str,
        keys: &[String],
        path_map: &mut HashMap<String, Vec<String>>,
    ) -> Vec<String> {
        match val {
            Value::String(_) => {
                let hits = find_referenced_asset_keys(val, keys);
                if !path.is_empty() && !hits.is_empty() {
                    path_map.insert(path.to_string(), hits.clone());
                }
                hits
            }
            Value::Object(map) => {
                let mut merged = Vec::new();
                let mut seen = HashSet::new();
                for (k, v) in map {
                    let sub = if path.is_empty() {
                        k.clone()
                    } else {
                        format!("{path}.{k}")
                    };
                    for h in walk(v, &sub, keys, path_map) {
                        if seen.insert(h.clone()) {
                            merged.push(h);
                        }
                    }
                }
                if !path.is_empty() && !merged.is_empty() {
                    path_map.insert(path.to_string(), merged.clone());
                }
                merged
            }
            Value::Array(arr) => {
                let mut merged = Vec::new();
                let mut seen = HashSet::new();
                for (idx, item) in arr.iter().enumerate() {
                    let sub = if path.is_empty() {
                        idx.to_string()
                    } else {
                        format!("{path}.{idx}")
                    };
                    for h in walk(item, &sub, keys, path_map) {
                        if seen.insert(h.clone()) {
                            merged.push(h);
                        }
                    }
                }
                if !path.is_empty() && !merged.is_empty() {
                    path_map.insert(path.to_string(), merged.clone());
                }
                merged
            }
            _ => Vec::new(),
        }
    }

    walk(state, "", keys, &mut path_map);
    path_map
}

pub fn extract_backtick_paths(val: &Value) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    fn walk(val: &Value, out: &mut Vec<String>, seen: &mut HashSet<String>) {
        match val {
            Value::String(s) => {
                let bytes = s.as_bytes();
                let mut i = 0usize;
                while i < bytes.len() {
                    if bytes[i] == b'`' {
                        let start = i + 1;
                        let mut j = start;
                        while j < bytes.len() && bytes[j] != b'`' && bytes[j] != b'\n' {
                            j += 1;
                        }
                        if j < bytes.len() && bytes[j] == b'`' {
                            let inner = s[start..j].trim();
                            if !inner.is_empty() && seen.insert(inner.to_string()) {
                                out.push(inner.to_string());
                            }
                            i = j + 1;
                            continue;
                        }
                    }
                    i += 1;
                }
            }
            Value::Object(map) => {
                for v in map.values() {
                    walk(v, out, seen);
                }
            }
            Value::Array(arr) => {
                for item in arr {
                    walk(item, out, seen);
                }
            }
            _ => {}
        }
    }

    walk(val, &mut out, &mut seen);
    out
}

pub fn replace_asset_placeholders(val: &Value, replacements: &HashMap<String, String>) -> Value {
    if replacements.is_empty() {
        return val.clone();
    }
    let mut ordered_keys: Vec<&String> = replacements.keys().collect();
    ordered_keys.sort_by(|a, b| b.len().cmp(&a.len()));

    fn walk(
        val: &Value,
        replacements: &HashMap<String, String>,
        ordered_keys: &[&String],
    ) -> Value {
        match val {
            Value::String(s) => {
                if let Some(exact) = replacements.get(s) {
                    return Value::String(exact.clone());
                }
                if s.starts_with('<') && s.ends_with('>') && s.len() >= 3 {
                    if let Some(exact) = replacements.get(&s[1..s.len() - 1]) {
                        return Value::String(exact.clone());
                    }
                }
                let mut cur = s.clone();
                for &k in ordered_keys {
                    let angled = format!("<{k}>");
                    if cur.contains(&angled) {
                        cur = cur.replace(&angled, &replacements[k]);
                    }
                    if cur.contains(k.as_str()) {
                        cur = replace_word_bounded(&cur, k, &replacements[k]);
                    }
                }
                Value::String(cur)
            }
            Value::Object(map) => {
                let mut out = Map::with_capacity(map.len());
                for (k, v) in map {
                    out.insert(k.clone(), walk(v, replacements, ordered_keys));
                }
                Value::Object(out)
            }
            Value::Array(arr) => Value::Array(
                arr.iter()
                    .map(|item| walk(item, replacements, ordered_keys))
                    .collect(),
            ),
            other => other.clone(),
        }
    }

    walk(val, replacements, &ordered_keys)
}

fn single_image_phrase(idx: usize, total: usize) -> String {
    if total <= 1 {
        "the image".to_string()
    } else {
        format!("image {}", idx + 1)
    }
}

fn single_audio_phrase(idx: usize, total: usize) -> String {
    if total <= 1 {
        "the audio".to_string()
    } else {
        format!("audio {}", idx + 1)
    }
}

fn resolve_path_hits(
    b_ref: &str,
    state_path_to_keys: &HashMap<String, Vec<String>>,
    leaf_to_paths: &HashMap<String, Vec<String>>,
) -> Vec<String> {
    if let Some(hits) = state_path_to_keys.get(b_ref) {
        return hits.clone();
    }
    if let Some(matches) = leaf_to_paths.get(b_ref) {
        if let Some(first_path) = matches.first() {
            if let Some(first_hits) = state_path_to_keys.get(first_path) {
                let all_agree = matches[1..]
                    .iter()
                    .all(|p| state_path_to_keys.get(p) == Some(first_hits));
                if all_agree {
                    return first_hits.clone();
                }
            }
        }
    }
    Vec::new()
}

fn ends_with_determiner_and_space(out: &str) -> bool {
    let trimmed = out.trim_end_matches(|c| c == ' ' || c == '\t');
    if trimmed.len() == out.len() {
        return false;
    }
    let word_start = trimmed
        .char_indices()
        .rev()
        .take_while(|&(_, c)| is_word_char(c))
        .last()
        .map(|(idx, _)| idx)
        .unwrap_or(trimmed.len());
    let word = &trimmed[word_start..];
    matches!(
        word.to_ascii_lowercase().as_str(),
        "the"
            | "this"
            | "that"
            | "these"
            | "those"
            | "a"
            | "an"
            | "my"
            | "your"
            | "his"
            | "her"
            | "its"
            | "our"
            | "their"
    )
}

fn is_sentence_start(out: &str) -> bool {
    let trimmed = out.trim_end_matches(|c: char| c.is_whitespace());
    if trimmed.is_empty() {
        return true;
    }
    if out[trimmed.len()..].contains('\n') {
        return true;
    }
    matches!(trimmed.chars().next_back(), Some('.' | '?' | '!'))
}

fn capitalize_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => {
            let mut out = first.to_uppercase().to_string();
            out.push_str(chars.as_str());
            out
        }
    }
}

fn apply_media_phrase_hygiene(out: &str, base_phrase: &str) -> String {
    if let Some(stripped) = base_phrase.strip_prefix("the ") {
        if ends_with_determiner_and_space(out) {
            return stripped.to_string();
        }
    }
    if is_sentence_start(out) {
        return capitalize_first(base_phrase);
    }
    base_phrase.to_string()
}

#[derive(Clone, Copy)]
enum MediaKind {
    Image(usize),
    Audio(usize),
}

fn normalize_question_text_media_refs(
    s: &str,
    img_keys: &[String],
    aud_keys: &[String],
    state_path_to_img_keys: &HashMap<String, Vec<String>>,
    leaf_to_img_paths: &HashMap<String, Vec<String>>,
    state_path_to_aud_keys: &HashMap<String, Vec<String>>,
    leaf_to_aud_paths: &HashMap<String, Vec<String>>,
    ordered_asset_keys: &[(&str, MediaKind)],
    key_lookup: &HashMap<&str, MediaKind>,
) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'`' {
            let start = i + 1;
            let mut j = start;
            while j < bytes.len() && bytes[j] != b'`' && bytes[j] != b'\n' {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'`' {
                let inner = s[start..j].trim();
                let base_phrase: Option<String> = if !inner.is_empty() {
                    if let Some(&kind) = key_lookup.get(inner) {
                        Some(match kind {
                            MediaKind::Image(idx) => single_image_phrase(idx, img_keys.len()),
                            MediaKind::Audio(idx) => single_audio_phrase(idx, aud_keys.len()),
                        })
                    } else {
                        let img_hits =
                            resolve_path_hits(inner, state_path_to_img_keys, leaf_to_img_paths);
                        let aud_hits =
                            resolve_path_hits(inner, state_path_to_aud_keys, leaf_to_aud_paths);
                        if !img_hits.is_empty() && aud_hits.is_empty() {
                            if img_hits.len() == 1 {
                                key_lookup.get(img_hits[0].as_str()).map(|kind| match kind {
                                    MediaKind::Image(idx) => {
                                        single_image_phrase(*idx, img_keys.len())
                                    }
                                    MediaKind::Audio(idx) => {
                                        single_audio_phrase(*idx, aud_keys.len())
                                    }
                                })
                            } else {
                                Some("the images".to_string())
                            }
                        } else if !aud_hits.is_empty() && img_hits.is_empty() {
                            if aud_hits.len() == 1 {
                                key_lookup.get(aud_hits[0].as_str()).map(|kind| match kind {
                                    MediaKind::Image(idx) => {
                                        single_image_phrase(*idx, img_keys.len())
                                    }
                                    MediaKind::Audio(idx) => {
                                        single_audio_phrase(*idx, aud_keys.len())
                                    }
                                })
                            } else {
                                Some("the audio clips".to_string())
                            }
                        } else {
                            None
                        }
                    }
                } else {
                    None
                };

                if let Some(phrase) = base_phrase {
                    let rep = apply_media_phrase_hygiene(&out, &phrase);
                    out.push_str(&rep);
                    i = j + 1;
                    continue;
                } else {
                    out.push_str(&s[i..=j]);
                    i = j + 1;
                    continue;
                }
            }
        }

        let prev_ok = s[..i]
            .chars()
            .next_back()
            .map(|c| !is_word_char(c))
            .unwrap_or(true);
        let mut matched = None;
        if prev_ok {
            for &(key, kind) in ordered_asset_keys {
                if s[i..].starts_with(key) {
                    let end = i + key.len();
                    let next_ok = s[end..]
                        .chars()
                        .next()
                        .map(|c| !is_word_char(c))
                        .unwrap_or(true);
                    if next_ok {
                        matched = Some((key.len(), kind));
                        break;
                    }
                }
            }
        }

        if let Some((key_len, kind)) = matched {
            let base = match kind {
                MediaKind::Image(idx) => single_image_phrase(idx, img_keys.len()),
                MediaKind::Audio(idx) => single_audio_phrase(idx, aud_keys.len()),
            };
            let rep = apply_media_phrase_hygiene(&out, &base);
            out.push_str(&rep);
            i += key_len;
            continue;
        }

        if let Some(ch) = s[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    out
}

/// Normalize backticked state-field references and asset keys in question text (`instructions`,
/// `criteria`, `criteria_true`, `criteria_false`) into natural multimodal phrasing (`"the image"`,
/// `"image 1"`, `"the audio"`, `"audio 1"`), while leaving non-asset backticked references untouched.
pub fn normalize_question_media_refs(
    val: &Value,
    img_keys: &[String],
    aud_keys: &[String],
    state_path_to_img_keys: &HashMap<String, Vec<String>>,
    leaf_to_img_paths: &HashMap<String, Vec<String>>,
    state_path_to_aud_keys: &HashMap<String, Vec<String>>,
    leaf_to_aud_paths: &HashMap<String, Vec<String>>,
) -> Value {
    if img_keys.is_empty() && aud_keys.is_empty() {
        return val.clone();
    }

    let mut key_lookup: HashMap<&str, MediaKind> =
        HashMap::with_capacity(img_keys.len() + aud_keys.len());
    let mut ordered_asset_keys: Vec<(&str, MediaKind)> =
        Vec::with_capacity(img_keys.len() + aud_keys.len());

    for (idx, k) in img_keys.iter().enumerate() {
        let kind = MediaKind::Image(idx);
        key_lookup.insert(k.as_str(), kind);
        ordered_asset_keys.push((k.as_str(), kind));
    }
    for (idx, k) in aud_keys.iter().enumerate() {
        let kind = MediaKind::Audio(idx);
        key_lookup.entry(k.as_str()).or_insert(kind);
        ordered_asset_keys.push((k.as_str(), kind));
    }
    ordered_asset_keys.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

    fn walk(
        val: &Value,
        img_keys: &[String],
        aud_keys: &[String],
        state_path_to_img_keys: &HashMap<String, Vec<String>>,
        leaf_to_img_paths: &HashMap<String, Vec<String>>,
        state_path_to_aud_keys: &HashMap<String, Vec<String>>,
        leaf_to_aud_paths: &HashMap<String, Vec<String>>,
        ordered_asset_keys: &[(&str, MediaKind)],
        key_lookup: &HashMap<&str, MediaKind>,
    ) -> Value {
        match val {
            Value::String(s) => Value::String(normalize_question_text_media_refs(
                s,
                img_keys,
                aud_keys,
                state_path_to_img_keys,
                leaf_to_img_paths,
                state_path_to_aud_keys,
                leaf_to_aud_paths,
                ordered_asset_keys,
                key_lookup,
            )),
            Value::Object(map) => {
                let mut out = Map::with_capacity(map.len());
                for (k, v) in map {
                    out.insert(
                        k.clone(),
                        walk(
                            v,
                            img_keys,
                            aud_keys,
                            state_path_to_img_keys,
                            leaf_to_img_paths,
                            state_path_to_aud_keys,
                            leaf_to_aud_paths,
                            ordered_asset_keys,
                            key_lookup,
                        ),
                    );
                }
                Value::Object(out)
            }
            Value::Array(arr) => Value::Array(
                arr.iter()
                    .map(|item| {
                        walk(
                            item,
                            img_keys,
                            aud_keys,
                            state_path_to_img_keys,
                            leaf_to_img_paths,
                            state_path_to_aud_keys,
                            leaf_to_aud_paths,
                            ordered_asset_keys,
                            key_lookup,
                        )
                    })
                    .collect(),
            ),
            other => other.clone(),
        }
    }

    walk(
        val,
        img_keys,
        aud_keys,
        state_path_to_img_keys,
        leaf_to_img_paths,
        state_path_to_aud_keys,
        leaf_to_aud_paths,
        &ordered_asset_keys,
        &key_lookup,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_placeholder_routing_and_replacement() {
        let state = serde_json::json!({
            "before": "asset_1",
            "after": "asset_2",
            "note": "Compare asset_1 with asset_10"
        });
        let keys = vec!["asset_1".to_string(), "asset_2".to_string()];
        let refs = find_referenced_asset_keys(&state, &keys);
        assert_eq!(refs, vec!["asset_1", "asset_2"]);

        let path_map = map_state_paths_to_asset_keys(&state, &keys);
        assert_eq!(path_map.get("before").unwrap(), &vec!["asset_1".to_string()]);
        assert_eq!(path_map.get("after").unwrap(), &vec!["asset_2".to_string()]);

        let instr = Value::String("Locate the button in `after` screenshot".into());
        assert_eq!(extract_backtick_paths(&instr), vec!["after"]);

        let mut reps = HashMap::new();
        reps.insert("asset_1".into(), "[image 1]".into());
        reps.insert("asset_2".into(), "[image 2]".into());
        let cleaned = replace_asset_placeholders(&state, &reps);
        assert_eq!(cleaned["before"], "[image 1]");
        assert_eq!(cleaned["after"], "[image 2]");
        // Word-boundary check: asset_10 must NOT be rewritten!
        assert_eq!(cleaned["note"], "Compare [image 1] with asset_10");

        let angled = serde_json::json!({"frame": "<asset_1>", "desc": "See <asset_2> now"});
        let cleaned_angled = replace_asset_placeholders(&angled, &reps);
        assert_eq!(cleaned_angled["frame"], "[image 1]");
        assert_eq!(cleaned_angled["desc"], "See [image 2] now");
    }

    #[test]
    fn test_zstd_roundtrip_and_limit() {
        let payload = b"{\"model\":\"herb-omni\",\"state\":\"hello world\"}".repeat(100);
        let compressed = zstd::stream::encode_all(Cursor::new(&payload), 3).unwrap();
        let inflated = inflate_zstd_limited(&compressed, MAX_BODY_BYTES).unwrap();
        assert_eq!(inflated, payload);

        // Zip-bomb limit enforcement
        assert_eq!(inflate_zstd_limited(&compressed, 64), Err(ZstdError::TooLarge));
        // Corrupt stream
        assert_eq!(
            inflate_zstd_limited(b"not-a-zstd-frame", MAX_BODY_BYTES),
            Err(ZstdError::InvalidStream)
        );
    }

    fn build_leaf_map(path_map: &HashMap<String, Vec<String>>) -> HashMap<String, Vec<String>> {
        let mut leaf_map: HashMap<String, Vec<String>> = HashMap::new();
        for path in path_map.keys() {
            let leaf = path.rsplit('.').next().unwrap_or(path).to_string();
            leaf_map.entry(leaf).or_default().push(path.clone());
        }
        leaf_map
    }

    #[test]
    fn test_normalize_question_media_refs_single_image_and_determiners() {
        let state = serde_json::json!({
            "photo": "img_photo",
            "claim": "Screen is cracked",
            "user_notes": "Customer dropped phone"
        });
        let img_keys = vec!["img_photo".to_string()];
        let aud_keys: Vec<String> = Vec::new();
        let state_path_to_img = map_state_paths_to_asset_keys(&state, &img_keys);
        let leaf_to_img = build_leaf_map(&state_path_to_img);
        let state_path_to_aud = HashMap::new();
        let leaf_to_aud = HashMap::new();

        let norm = |s: &str| -> String {
            normalize_question_media_refs(
                &Value::String(s.to_string()),
                &img_keys,
                &aud_keys,
                &state_path_to_img,
                &leaf_to_img,
                &state_path_to_aud,
                &leaf_to_aud,
            )
            .as_str()
            .unwrap()
            .to_string()
        };

        assert_eq!(
            norm("How severe is the damage to the phone in `photo`?"),
            "How severe is the damage to the phone in the image?"
        );
        assert_eq!(
            norm("Does `photo` support `claim`?"),
            "Does the image support `claim`?"
        );
        assert_eq!(
            norm("Does the `photo` show damage?"),
            "Does the image show damage?"
        );
        assert_eq!(
            norm("Is this `photo` blurry?"),
            "Is this image blurry?"
        );
        assert_eq!(
            norm("`photo` shows a cracked screen"),
            "The image shows a cracked screen"
        );
        assert_eq!(
            norm("Look closely. `photo` shows damage.\n`photo` is clear."),
            "Look closely. The image shows damage.\nThe image is clear."
        );
        // Word-boundary check on determiners (e.g. "banana" ends with "a", must NOT strip "the ")
        assert_eq!(
            norm("Compare banana `photo` with `user_notes`"),
            "Compare banana the image with `user_notes`"
        );
        // Direct backticked and bare asset keys
        assert_eq!(
            norm("What is in `img_photo`?"),
            "What is in the image?"
        );
        assert_eq!(
            norm("What is in img_photo?"),
            "What is in the image?"
        );
        // Non-asset backticks untouched
        assert_eq!(
            norm("Check `claim` and `user_notes`"),
            "Check `claim` and `user_notes`"
        );
    }

    #[test]
    fn test_normalize_question_media_refs_asset_key_equals_field_name() {
        let state = serde_json::json!({"photo": "photo"});
        let img_keys = vec!["photo".to_string()];
        let aud_keys: Vec<String> = Vec::new();
        let state_path_to_img = map_state_paths_to_asset_keys(&state, &img_keys);
        let leaf_to_img = build_leaf_map(&state_path_to_img);
        let empty = HashMap::new();

        let out = normalize_question_media_refs(
            &Value::String("What color is `photo`?".into()),
            &img_keys,
            &aud_keys,
            &state_path_to_img,
            &leaf_to_img,
            &empty,
            &empty,
        );
        assert_eq!(out, Value::String("What color is the image?".into()));
    }

    #[test]
    fn test_normalize_question_media_refs_multi_image_and_nested_leaves() {
        let state = serde_json::json!({
            "front": "img_1",
            "back": "img_2",
            "gallery": ["img_1", "img_2"],
            "evidence": {
                "front_photo": "img_1",
                "shared_name": "img_1"
            },
            "other": {
                "shared_name": "img_2"
            },
            "mirror": {
                "dup_leaf": "img_1"
            },
            "backup": {
                "dup_leaf": "img_1"
            }
        });
        let img_keys = vec!["img_1".to_string(), "img_2".to_string()];
        let aud_keys: Vec<String> = Vec::new();
        let state_path_to_img = map_state_paths_to_asset_keys(&state, &img_keys);
        let leaf_to_img = build_leaf_map(&state_path_to_img);
        let empty = HashMap::new();

        let norm = |s: &str| -> String {
            normalize_question_media_refs(
                &Value::String(s.to_string()),
                &img_keys,
                &aud_keys,
                &state_path_to_img,
                &leaf_to_img,
                &empty,
                &empty,
            )
            .as_str()
            .unwrap()
            .to_string()
        };

        assert_eq!(
            norm("Compare `front` and `back`."),
            "Compare image 1 and image 2."
        );
        assert_eq!(
            norm("`front` shows the top."),
            "Image 1 shows the top."
        );
        assert_eq!(
            norm("Inspect `gallery`."),
            "Inspect the images."
        );
        assert_eq!(
            norm("Inspect the `gallery`."),
            "Inspect the images."
        );
        // Nested exact path and unique leaf
        assert_eq!(
            norm("Check `evidence.front_photo` and `front_photo`."),
            "Check image 1 and image 1."
        );
        // Ambiguous leaf across distinct asset keys stays untouched
        assert_eq!(
            norm("Check `shared_name`."),
            "Check `shared_name`."
        );
        // Multiple paths sharing leaf name that agree on the same asset key normalize cleanly
        assert_eq!(
            norm("Check `dup_leaf`."),
            "Check image 1."
        );
        // Bare asset key word-boundary check
        assert_eq!(
            norm("Compare img_1 with img_10"),
            "Compare image 1 with img_10"
        );
    }

    #[test]
    fn test_normalize_question_media_refs_audio_single_and_multi() {
        let state = serde_json::json!({
            "clip": "aud_1",
            "clips": ["aud_1", "aud_2"],
            "second": "aud_2"
        });
        let img_keys: Vec<String> = Vec::new();
        let empty = HashMap::new();

        // Single audio
        let single_aud = vec!["aud_1".to_string()];
        let sp_single = map_state_paths_to_asset_keys(&state, &single_aud);
        let lf_single = build_leaf_map(&sp_single);
        assert_eq!(
            normalize_question_media_refs(
                &Value::String("`clip` contains speech. Listen to the `clip`.".into()),
                &img_keys,
                &single_aud,
                &empty,
                &empty,
                &sp_single,
                &lf_single,
            ),
            Value::String("The audio contains speech. Listen to the audio.".into())
        );

        // Multi audio
        let multi_aud = vec!["aud_1".to_string(), "aud_2".to_string()];
        let sp_multi = map_state_paths_to_asset_keys(&state, &multi_aud);
        let lf_multi = build_leaf_map(&sp_multi);
        assert_eq!(
            normalize_question_media_refs(
                &Value::String("Compare `clip` and `second` across `clips`.".into()),
                &img_keys,
                &multi_aud,
                &empty,
                &empty,
                &sp_multi,
                &lf_multi,
            ),
            Value::String("Compare audio 1 and audio 2 across the audio clips.".into())
        );
        assert_eq!(
            normalize_question_media_refs(
                &Value::String("`second` is louder.".into()),
                &img_keys,
                &multi_aud,
                &empty,
                &empty,
                &sp_multi,
                &lf_multi,
            ),
            Value::String("Audio 2 is louder.".into())
        );
    }
}
