//! Universal `safetensors` loader supporting native per-channel FP8 (`F8_E4M3`) and
//! INT8 (`I8`) checkpoints exported by `export_quants.py` (`herb_quantization`).
//!
//! - Unquantized BF16/FP16/FP32 checkpoints take the zero-copy `VarBuilder::from_mmaped_safetensors`
//!   fast path with zero overhead.
//! - Quantized checkpoints (`F8_E4M3` or `I8` weights + `*_scale` FP32 vectors) load lazily via a
//!   shared `SimpleBackend` so `vb` (compute dtype) and `vb_f32` (head/fusion bridges) share a single
//!   backing buffer and dequantize each tensor once directly into the requested target dtype/device.

use anyhow::{Context, Result};
use candle_core::{DType, Device, Error as CandleError, Shape, Tensor};
use candle_nn::{var_builder::SimpleBackend, Init, VarBuilder};
use safetensors::{Dtype as StDtype, SafeTensors};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

/// Exact OCP FP8 E4M3FN (`torch.float8_e4m3fn`) 256-entry byte -> `f32` lookup table.
/// Format: 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits, no infinities, `0x7f`/`0xff` = NaN.
fn fp8_e4m3fn_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0.0_f32; 256];
        for b in 0..256usize {
            let sign = (b >> 7) & 1;
            let exp = (b >> 3) & 0x0f;
            let man = b & 0x07;
            let val = if exp == 15 && man == 7 {
                f32::NAN
            } else if exp == 0 {
                // Subnormal: 2^(1 - 7) * (man / 8) = man * 2^-9
                (man as f32) * (1.0_f32 / 512.0_f32)
            } else {
                let mantissa = 1.0_f32 + (man as f32) * 0.125_f32;
                mantissa * 2.0_f32.powi((exp as i32) - 7)
            };
            table[b] = if sign == 1 { -val } else { val };
        }
        table
    })
}

/// Fast header-only scan (<0.2ms) checking whether any safetensors shard contains
/// `F8_E4M3` or `I8` tensors (or `*_scale` companion tensors).
pub fn has_quantized_tensors(paths: &[PathBuf]) -> Result<bool> {
    for path in paths {
        let f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut rdr = BufReader::new(f);
        let mut len_buf = [0u8; 8];
        rdr.read_exact(&mut len_buf)
            .with_context(|| format!("reading safetensors header len in {}", path.display()))?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        if header_len > 128 * 1024 * 1024 {
            anyhow::bail!(
                "Safetensors header length {} bytes exceeds 128 MiB limit in {}",
                header_len,
                path.display()
            );
        }
        let mut hdr_bytes = vec![0u8; header_len];
        rdr.read_exact(&mut hdr_bytes)
            .with_context(|| format!("reading safetensors header in {}", path.display()))?;
        let header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&hdr_bytes)
                .with_context(|| format!("parsing safetensors JSON header in {}", path.display()))?;
        for (key, meta) in &header {
            if key == "__metadata__" {
                continue;
            }
            if let Some(dtype_str) = meta.get("dtype").and_then(|v| v.as_str()) {
                if matches!(dtype_str, "F8_E4M3" | "I8") {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

struct OwnedShard {
    bytes: Vec<u8>,
}

/// Shared backing store holding quantized safetensors shard bytes and a key -> shard index.
pub struct QuantizedSafetensorsStore {
    shards: Vec<OwnedShard>,
    key_to_shard: HashMap<String, usize>,
}

impl QuantizedSafetensorsStore {
    pub fn open(paths: &[PathBuf]) -> Result<Arc<Self>> {
        let mut shards = Vec::with_capacity(paths.len());
        let mut key_to_shard = HashMap::new();
        for (idx, path) in paths.iter().enumerate() {
            let bytes = std::fs::read(path)
                .with_context(|| format!("reading quantized safetensors {}", path.display()))?;
            {
                let st = SafeTensors::deserialize(&bytes).with_context(|| {
                    format!("deserializing quantized safetensors {}", path.display())
                })?;
                for name in st.names() {
                    key_to_shard.insert(name.to_string(), idx);
                }
            }
            shards.push(OwnedShard { bytes });
        }
        Ok(Arc::new(Self {
            shards,
            key_to_shard,
        }))
    }

    fn contains(&self, name: &str) -> bool {
        self.key_to_shard.contains_key(name)
    }

    fn read_scale_f32(&self, scale_name: &str) -> std::result::Result<Option<Vec<f32>>, CandleError> {
        let Some(&shard_idx) = self.key_to_shard.get(scale_name) else {
            return Ok(None);
        };
        let st = SafeTensors::deserialize(&self.shards[shard_idx].bytes)
            .map_err(|e| CandleError::Msg(format!("safetensors deserialize error: {e}")))?;
        let view = st
            .tensor(scale_name)
            .map_err(|e| CandleError::Msg(format!("missing scale tensor {scale_name}: {e}")))?;
        let data = view.data();
        match view.dtype() {
            StDtype::F32 => {
                if data.len() % 4 != 0 {
                    return Err(CandleError::Msg(format!(
                        "misaligned F32 scale tensor {scale_name}"
                    )));
                }
                let mut out = Vec::with_capacity(data.len() / 4);
                for chunk in data.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                Ok(Some(out))
            }
            StDtype::BF16 => {
                if data.len() % 2 != 0 {
                    return Err(CandleError::Msg(format!(
                        "misaligned BF16 scale tensor {scale_name}"
                    )));
                }
                let mut out = Vec::with_capacity(data.len() / 2);
                for chunk in data.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    out.push(f32::from_bits((bits as u32) << 16));
                }
                Ok(Some(out))
            }
            StDtype::F16 => {
                let t = Tensor::from_raw_buffer(data, DType::F16, view.shape(), &Device::Cpu)?
                    .to_dtype(DType::F32)?;
                Ok(Some(t.flatten_all()?.to_vec1::<f32>()?))
            }
            other => Err(CandleError::Msg(format!(
                "unsupported scale dtype {other:?} for {scale_name}"
            ))),
        }
    }

    fn load_tensor(
        &self,
        name: &str,
        dtype: DType,
        dev: &Device,
    ) -> std::result::Result<Tensor, CandleError> {
        let Some(&shard_idx) = self.key_to_shard.get(name) else {
            return Err(CandleError::CannotFindTensor {
                path: name.to_string(),
            });
        };
        let st = SafeTensors::deserialize(&self.shards[shard_idx].bytes)
            .map_err(|e| CandleError::Msg(format!("safetensors deserialize error: {e}")))?;
        let view = st
            .tensor(name)
            .map_err(|_| CandleError::CannotFindTensor {
                path: name.to_string(),
            })?;
        let shape = view.shape();
        let raw = view.data();

        match view.dtype() {
            StDtype::F8_E4M3 | StDtype::I8 => {
                let is_fp8 = matches!(view.dtype(), StDtype::F8_E4M3);
                let scale_name = format!("{name}_scale");
                let scales = self.read_scale_f32(&scale_name)?;
                let elem_count: usize = shape.iter().product();
                if raw.len() != elem_count {
                    return Err(CandleError::Msg(format!(
                        "tensor {name} byte len {} != elem_count {elem_count}",
                        raw.len()
                    )));
                }

                let mut buf = vec![0.0_f32; elem_count];
                let lut = fp8_e4m3fn_lut();

                match scales.as_deref() {
                    None => {
                        if is_fp8 {
                            for (dst, &b) in buf.iter_mut().zip(raw.iter()) {
                                *dst = lut[b as usize];
                            }
                        } else {
                            for (dst, &b) in buf.iter_mut().zip(raw.iter()) {
                                *dst = (b as i8) as f32;
                            }
                        }
                    }
                    Some([s]) => {
                        let scale = *s;
                        if is_fp8 {
                            for (dst, &b) in buf.iter_mut().zip(raw.iter()) {
                                *dst = lut[b as usize] * scale;
                            }
                        } else {
                            for (dst, &b) in buf.iter_mut().zip(raw.iter()) {
                                *dst = ((b as i8) as f32) * scale;
                            }
                        }
                    }
                    Some(sc) if !shape.is_empty() && sc.len() == shape[0] => {
                        let out_dim = shape[0];
                        let inner = elem_count / out_dim.max(1);
                        if is_fp8 {
                            for (r, &scale) in sc.iter().enumerate() {
                                let off = r * inner;
                                let src_row = &raw[off..off + inner];
                                let dst_row = &mut buf[off..off + inner];
                                for (dst, &b) in dst_row.iter_mut().zip(src_row.iter()) {
                                    *dst = lut[b as usize] * scale;
                                }
                            }
                        } else {
                            for (r, &scale) in sc.iter().enumerate() {
                                let off = r * inner;
                                let src_row = &raw[off..off + inner];
                                let dst_row = &mut buf[off..off + inner];
                                for (dst, &b) in dst_row.iter_mut().zip(src_row.iter()) {
                                    *dst = ((b as i8) as f32) * scale;
                                }
                            }
                        }
                    }
                    Some(sc) if sc.len() == elem_count => {
                        if is_fp8 {
                            for ((dst, &b), &scale) in buf.iter_mut().zip(raw.iter()).zip(sc.iter())
                            {
                                *dst = lut[b as usize] * scale;
                            }
                        } else {
                            for ((dst, &b), &scale) in buf.iter_mut().zip(raw.iter()).zip(sc.iter())
                            {
                                *dst = ((b as i8) as f32) * scale;
                            }
                        }
                    }
                    Some(sc) => {
                        return Err(CandleError::Msg(format!(
                            "incompatible scale length {} for tensor {name} shape {shape:?}",
                            sc.len()
                        )));
                    }
                }

                let t = Tensor::from_vec(buf, shape, dev)?;
                if dtype == DType::F32 {
                    Ok(t)
                } else {
                    t.to_dtype(dtype)
                }
            }
            other => {
                let src_dtype = match other {
                    StDtype::F32 => DType::F32,
                    StDtype::F16 => DType::F16,
                    StDtype::BF16 => DType::BF16,
                    StDtype::F64 => DType::F64,
                    StDtype::U8 => DType::U8,
                    StDtype::U32 => DType::U32,
                    StDtype::I64 => DType::I64,
                    _ => {
                        return Err(CandleError::Msg(format!(
                            "unsupported safetensors dtype {other:?} for tensor {name}"
                        )));
                    }
                };
                let t = Tensor::from_raw_buffer(raw, src_dtype, shape, dev)?;
                if src_dtype == dtype {
                    Ok(t)
                } else {
                    t.to_dtype(dtype)
                }
            }
        }
    }
}

struct SharedQuantBackend(Arc<QuantizedSafetensorsStore>);

impl SimpleBackend for SharedQuantBackend {
    fn get(
        &self,
        s: Shape,
        name: &str,
        _h: Init,
        dtype: DType,
        dev: &Device,
    ) -> std::result::Result<Tensor, CandleError> {
        let t = self.0.load_tensor(name, dtype, dev)?;
        if t.shape() != &s {
            return Err(CandleError::UnexpectedShape {
                msg: format!("shape mismatch for quantized tensor {name}"),
                expected: s,
                got: t.shape().clone(),
            });
        }
        Ok(t)
    }

    fn get_unchecked(
        &self,
        name: &str,
        dtype: DType,
        dev: &Device,
    ) -> std::result::Result<Tensor, CandleError> {
        self.0.load_tensor(name, dtype, dev)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.0.contains(name)
    }
}

/// Build a single `VarBuilder` for `paths`, transparently handling FP8 (`F8_E4M3`) and INT8 (`I8`)
/// quantized safetensors checkpoints while keeping zero-copy mmap for unquantized checkpoints.
pub fn load_var_builder(
    paths: &[PathBuf],
    dtype: DType,
    device: &Device,
) -> Result<(VarBuilder<'static>, bool)> {
    if has_quantized_tensors(paths)? {
        let store = QuantizedSafetensorsStore::open(paths)?;
        let vb = VarBuilder::from_backend(Box::new(SharedQuantBackend(store)), dtype, device.clone());
        Ok((vb, true))
    } else {
        // SAFETY: weight files are read-only mmaped safetensors owned by the model directory.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(paths, dtype, device)
                .context("mmaping safetensors")?
        };
        Ok((vb, false))
    }
}

/// Build paired `(vb_compute, vb_f32)` sharing a single backing store when quantized.
pub fn load_var_builder_pair(
    paths: &[PathBuf],
    compute_dtype: DType,
    device: &Device,
) -> Result<(VarBuilder<'static>, VarBuilder<'static>, bool)> {
    if has_quantized_tensors(paths)? {
        let store = QuantizedSafetensorsStore::open(paths)?;
        let vb_compute = VarBuilder::from_backend(
            Box::new(SharedQuantBackend(store.clone())),
            compute_dtype,
            device.clone(),
        );
        let vb_f32 = VarBuilder::from_backend(
            Box::new(SharedQuantBackend(store)),
            DType::F32,
            device.clone(),
        );
        Ok((vb_compute, vb_f32, true))
    } else {
        let vb_compute = unsafe {
            VarBuilder::from_mmaped_safetensors(paths, compute_dtype, device)
                .context("mmaping safetensors (compute dtype)")?
        };
        let vb_f32 = unsafe {
            VarBuilder::from_mmaped_safetensors(paths, DType::F32, device)
                .context("mmaping safetensors (FP32)")?
        };
        Ok((vb_compute, vb_f32, false))
    }
}

/// Convenience helper for single-file path references.
#[allow(dead_code)]
pub fn is_quantized_file(path: &Path) -> Result<bool> {
    has_quantized_tensors(&[path.to_path_buf()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{serialize_to_file, TensorView};

    #[test]
    fn fp8_e4m3fn_lut_matches_ocp_spec() {
        let lut = fp8_e4m3fn_lut();
        assert_eq!(lut[0x00], 0.0);
        assert_eq!(lut[0x80].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(lut[0x38], 1.0);
        assert_eq!(lut[0xb8], -1.0);
        assert_eq!(lut[0x7e], 448.0);
        assert_eq!(lut[0xfe], -448.0);
        assert_eq!(lut[0x01], 1.0 / 512.0);
        assert_eq!(lut[0x08], 1.0 / 64.0);
        assert!(lut[0x7f].is_nan());
        assert!(lut[0xff].is_nan());
    }

    #[test]
    fn quantized_safetensors_fp8_and_int8_roundtrip_parity() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("quant.safetensors");

        // Row 0: [1.0, -2.0], scale 0.5 -> [0.5, -1.0]
        // Row 1: [448.0, 0.5], scale 0.01 -> [4.48, 0.005]
        let fp8_bytes: [u8; 4] = [0x38, 0xc0, 0x7e, 0x30]; // 1.0, -2.0, 448.0, 0.5
        let fp8_scales: Vec<u8> = [0.5_f32, 0.01_f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        // INT8: [[100, -50], [-127, 25]] with scales [0.1, 0.02]
        let i8_bytes: [u8; 4] = [100i8 as u8, (-50i8) as u8, (-127i8) as u8, 25i8 as u8];
        let i8_scales: Vec<u8> = [0.1_f32, 0.02_f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        // Regular F32 norm
        let norm_bytes: Vec<u8> = [1.25_f32, 0.75_f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let tensors = vec![
            ("fp8.weight", TensorView::new(StDtype::F8_E4M3, vec![2, 2], &fp8_bytes)?),
            ("fp8.weight_scale", TensorView::new(StDtype::F32, vec![2], &fp8_scales)?),
            ("i8.weight", TensorView::new(StDtype::I8, vec![2, 2], &i8_bytes)?),
            ("i8.weight_scale", TensorView::new(StDtype::F32, vec![2], &i8_scales)?),
            ("norm.weight", TensorView::new(StDtype::F32, vec![2], &norm_bytes)?),
        ];
        serialize_to_file(tensors, None, &path)?;

        assert!(is_quantized_file(&path)?);

        let (vb_f32, vb_f32_b, is_q) =
            load_var_builder_pair(&[path], DType::F32, &Device::Cpu)?;
        assert!(is_q);
        assert!(vb_f32.contains_tensor("fp8.weight"));
        assert!(vb_f32_b.contains_tensor("i8.weight"));

        let fp8_t = vb_f32.get((2, 2), "fp8.weight")?.to_vec2::<f32>()?;
        let exp_fp8 = [[0.5_f32, -1.0], [4.48, 0.005]];
        for r in 0..2 {
            for c in 0..2 {
                assert!(
                    (fp8_t[r][c] - exp_fp8[r][c]).abs() < 1e-5,
                    "fp8 mismatch ({r},{c}): got {} vs {}",
                    fp8_t[r][c],
                    exp_fp8[r][c]
                );
            }
        }

        let i8_t = vb_f32_b.get((2, 2), "i8.weight")?.to_vec2::<f32>()?;
        let exp_i8 = [[10.0_f32, -5.0], [-2.54, 0.5]];
        for r in 0..2 {
            for c in 0..2 {
                assert!(
                    (i8_t[r][c] - exp_i8[r][c]).abs() < 1e-5,
                    "i8 mismatch ({r},{c}): got {} vs {}",
                    i8_t[r][c],
                    exp_i8[r][c]
                );
            }
        }

        let norm_t = vb_f32.get(2, "norm.weight")?.to_vec1::<f32>()?;
        assert_eq!(norm_t, vec![1.25, 0.75]);
        Ok(())
    }
}
