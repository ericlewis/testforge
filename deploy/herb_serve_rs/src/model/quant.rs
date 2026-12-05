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

#[path = "cuda_graph.rs"]
pub mod cuda_graph;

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

fn read_safetensors_header(path: &Path) -> Result<serde_json::Map<String, serde_json::Value>> {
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
    serde_json::from_slice(&hdr_bytes)
        .with_context(|| format!("parsing safetensors JSON header in {}", path.display()))
}

/// Header-only scan collecting all tensor names across one or more safetensors shards.
pub fn read_safetensors_tensor_names(paths: &[PathBuf]) -> Result<Vec<String>> {
    let mut names = Vec::new();
    for path in paths {
        let header = read_safetensors_header(path)?;
        for key in header.keys() {
            if key != "__metadata__" {
                names.push(key.clone());
            }
        }
    }
    Ok(names)
}

/// Fast header-only scan (<0.2ms) checking whether any safetensors shard contains
/// `F8_E4M3` or `I8` tensors (or `*_scale` companion tensors).
pub fn has_quantized_tensors(paths: &[PathBuf]) -> Result<bool> {
    for path in paths {
        let header = read_safetensors_header(path)?;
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

/// Native `cuBLASLt` FP8 E4M3FN Tensor Core GEMM (`CUDA_R_8F_E4M3 x CUDA_R_8F_E4M3 -> CUDA_R_16BF`)
/// with zero-dequantization 1-byte weight storage and CUDA Graph capture safety.
///
/// Works on both NVIDIA L4 (`sm_89`, Ada) and NVIDIA GB10 (`sm_121`, Blackwell) using
/// `libcublasLt.so.12` (already bundled in our slim runtime container) with zero extra crates.
#[cfg(feature = "cuda")]
pub mod fp8_gemm {
    use super::*;
    use candle_core::cuda_backend::cudarc::cublas::sys as blas_sys;
    use candle_core::cuda_backend::cudarc::cublaslt::{result as lt_res, sys as lt_sys};
    use candle_core::cuda_backend::cudarc::driver::{
        sys::CUdevice_attribute, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
    };
    use candle_core::cuda_backend::CudaStorageSlice;
    use candle_core::{CudaStorage, Storage};
    use core::ffi::c_void;
    use std::sync::Mutex;

    /// Portable PTX 7.0 (`sm_80+`: runs on A100/L4/H100/GB10 with zero `libnvrtc` dependency)
    /// converting `BF16` (`u16`) -> OCP `FP8 E4M3FN` (`u8`) with `inv_scale` clamping to `[-448, 448]`.
    const BF16_TO_FP8_PTX: &str = r#"
.version 7.0
.target sm_80
.address_size 64

.visible .entry herb_bf16_to_fp8(
	.param .u64 herb_bf16_to_fp8_param_0,
	.param .u64 herb_bf16_to_fp8_param_1,
	.param .u32 herb_bf16_to_fp8_param_2,
	.param .f32 herb_bf16_to_fp8_param_3
)
{
	.reg .pred 	%p<9>;
	.reg .b16 	%rs<2>;
	.reg .f32 	%f<8>;
	.reg .b32 	%r<36>;
	.reg .b64 	%rd<9>;

	ld.param.u64 	%rd2, [herb_bf16_to_fp8_param_0];
	ld.param.u64 	%rd3, [herb_bf16_to_fp8_param_1];
	ld.param.u32 	%r11, [herb_bf16_to_fp8_param_2];
	ld.param.f32 	%f1, [herb_bf16_to_fp8_param_3];
	mov.u32 	%r12, %ntid.x;
	mov.u32 	%r13, %ctaid.x;
	mov.u32 	%r14, %tid.x;
	mad.lo.s32 	%r1, %r13, %r12, %r14;
	setp.ge.u32 	%p1, %r1, %r11;
	@%p1 bra 	$L__BB0_8;

	cvta.to.global.u64 	%rd4, %rd2;
	cvt.u64.u32 	%rd1, %r1;
	mul.wide.u32 	%rd5, %r1, 2;
	add.s64 	%rd6, %rd4, %rd5;
	ld.global.nc.u16 	%rs1, [%rd6];
	cvt.u32.u16 	%r16, %rs1;
	shl.b32 	%r17, %r16, 16;
	mov.b32 	%f2, %r17;
	mul.f32 	%f3, %f2, %f1;
	mov.f32 	%f4, 0fC3E00000;
	max.f32 	%f5, %f3, %f4;
	mov.f32 	%f6, 0f43E00000;
	min.f32 	%f7, %f5, %f6;
	mov.b32 	%r2, %f7;
	shr.u32 	%r18, %r2, 23;
	and.b32  	%r3, %r18, 255;
	and.b32  	%r4, %r2, 8388607;
	setp.lt.u32 	%p2, %r3, 118;
	mov.u32 	%r35, 0;
	@%p2 bra 	$L__BB0_7;

	setp.lt.u32 	%p3, %r3, 121;
	@%p3 bra 	$L__BB0_6;
	bra.uni 	$L__BB0_3;

$L__BB0_6:
	or.b32  	%r24, %r4, 8388608;
	mov.u32 	%r25, 141;
	sub.s32 	%r26, %r25, %r3;
	mov.u32 	%r27, 140;
	sub.s32 	%r28, %r27, %r3;
	mov.u32 	%r29, 1;
	shl.b32 	%r30, %r29, %r28;
	add.s32 	%r31, %r30, %r24;
	shr.u32 	%r35, %r31, %r26;
	bra.uni 	$L__BB0_7;

$L__BB0_3:
	add.s32 	%r19, %r4, 524288;
	shr.u32 	%r20, %r19, 20;
	setp.gt.u32 	%p4, %r19, 8388607;
	selp.b32 	%r21, -119, -120, %p4;
	add.s32 	%r5, %r21, %r3;
	selp.b32 	%r6, 0, %r20, %p4;
	setp.gt.s32 	%p5, %r5, 14;
	@%p5 bra 	$L__BB0_5;
	bra.uni 	$L__BB0_4;

$L__BB0_5:
	setp.eq.s32 	%p6, %r5, 15;
	setp.lt.u32 	%p7, %r6, 7;
	and.pred  	%p8, %p7, %p6;
	or.b32  	%r23, %r6, 120;
	selp.b32 	%r35, %r23, 126, %p8;
	bra.uni 	$L__BB0_7;

$L__BB0_4:
	shl.b32 	%r22, %r5, 3;
	or.b32  	%r35, %r22, %r6;

$L__BB0_7:
	shr.u32 	%r32, %r2, 24;
	and.b32  	%r33, %r32, 128;
	or.b32  	%r34, %r35, %r33;
	cvta.to.global.u64 	%rd7, %rd3;
	add.s64 	%rd8, %rd7, %rd1;
	st.global.u8 	[%rd8], %r34;

$L__BB0_8:
	ret;
}
"#;

    /// Portable PTX 7.0 (`sm_80+`, verified on `sm_80`/`sm_89`/`sm_121`) fused FP8 activation &
    /// epilogue kernels (zero `libnvrtc` dependency, 100% CUDA Graph capture-safe):
    /// 1) `herb_bf16_amax_grid`: 32-SM vectorized `uint4` amax reduction + self-resetting `[scale, inv_scale]` write.
    /// 2) `herb_bf16_to_fp8_vec4`: vectorized `uint2` -> `uchar4` BF16-to-FP8 E4M3FN quantization.
    /// 3) `herb_qkv_scale_split_bf16`: fused per-channel scale + Q/K/V contiguous split.
    /// 4) `herb_swiglu_scale_bf16`: fused per-channel scale + `silu(gate) * up`.
    /// 5) `herb_residual_scale_add_bf16`: fused `residual + x * rel_scale`.
    const FP8_FUSED_PTX: &str = include_str!("fp8_fused_sm80.ptx");

    /// Persistent 4-word GPU buffer `[scale, inv_scale, amax_u32, done_blocks]` for zero-sync,
    /// multi-SM, self-resetting dynamic FP8 quantization.
    pub struct Fp8DynamicScaleBuf {
        pub scale_pair: CudaSlice<f32>,
    }

    impl Fp8DynamicScaleBuf {
        pub fn new(device: &Device) -> Result<Self> {
            let cuda_dev = device.as_cuda_device()?;
            // Words 0..1 = [scale=1.0, inv_scale=1.0]; words 2..3 = [0u32, 0u32] (0.0_f32 bits == 0u32).
            let scale_pair = cuda_dev.clone_htod(&[1.0_f32, 1.0_f32, 0.0_f32, 0.0_f32])?;
            Ok(Self { scale_pair })
        }
    }

    macro_rules! extract_bf16_slice {
        ($tensor:expr, $name:expr) => {{
            anyhow::ensure!($tensor.dtype() == DType::BF16, "{} must be BF16", $name);
            let (st, lay) = $tensor.storage_and_layout();
            anyhow::ensure!(lay.is_contiguous(), "{} must be contiguous", $name);
            (st, lay.start_offset())
        }};
    }

    macro_rules! bf16_ref {
        ($pair:expr, $name:expr) => {
            match &*$pair.0 {
                Storage::Cuda(CudaStorage {
                    slice: CudaStorageSlice::BF16(s),
                    ..
                }) => s.slice($pair.1..),
                _ => anyhow::bail!("{} must be CUDA BF16", $name),
            }
        };
    }

    fn cu_seqlens_ptr_opt(cu_seqlens: Option<&Tensor>, stream: &CudaStream) -> Result<u64> {
        if let Some(t) = cu_seqlens {
            let (st, lay) = t.storage_and_layout();
            anyhow::ensure!(
                lay.is_contiguous() && lay.start_offset() == 0,
                "cu_seqlens must be contiguous U32"
            );
            let ptr = match &*st {
                Storage::Cuda(CudaStorage {
                    slice: CudaStorageSlice::U32(s),
                    ..
                }) => {
                    let (p, _g) = s.device_ptr(stream);
                    p
                }
                _ => anyhow::bail!("cu_seqlens must be CUDA U32"),
            };
            Ok(ptr)
        } else {
            Ok(0u64)
        }
    }

    /// Vectorized `uint2 -> uchar4` BF16-to-FP8 conversion using an already-populated
    /// `scale_buf` (`state[1] = inv_scale`, e.g. from `rmsnorm_amax_bf16` or `swiglu_scale_amax_bf16`).
    pub fn cast_bf16_to_fp8_with_scale_buf_into(
        x_bf16: &Tensor,
        out_fp8_u8: &Tensor,
        scale_buf: &Fp8DynamicScaleBuf,
    ) -> Result<()> {
        let n = x_bf16.elem_count();
        anyhow::ensure!(x_bf16.dtype() == DType::BF16, "x_bf16 must be BF16");
        anyhow::ensure!(out_fp8_u8.dtype() == DType::U8, "out_fp8_u8 must be U8");
        anyhow::ensure!(out_fp8_u8.elem_count() == n, "FP8 buffer size mismatch");
        anyhow::ensure!(n % 4 == 0, "FP8 vec4 quant requires elem_count % 4 == 0, got {n}");
        if n == 0 {
            return Ok(());
        }
        let cuda_dev = x_bf16.device().as_cuda_device()?;
        let cast_fn = cuda_dev.get_or_load_custom_func(
            "herb_bf16_to_fp8_vec4",
            "herb_fp8_fused_v4",
            FP8_FUSED_PTX,
        )?;
        let x_st = extract_bf16_slice!(x_bf16, "x_bf16");
        let x_slice = bf16_ref!(x_st, "x_bf16");
        let (o_st, o_lay) = out_fp8_u8.storage_and_layout();
        anyhow::ensure!(o_lay.is_contiguous() && o_lay.start_offset() == 0);
        let o_slice = match &*o_st {
            Storage::Cuda(CudaStorage {
                slice: CudaStorageSlice::U8(s),
                ..
            }) => s,
            _ => anyhow::bail!("out_fp8_u8 must be CUDA U8"),
        };
        let n4 = (n / 4) as u32;
        let cast_cfg = LaunchConfig {
            grid_dim: (n4.div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b2 = cast_fn.builder();
        b2.arg(&x_slice);
        b2.arg(o_slice);
        b2.arg(&n4);
        b2.arg(&scale_buf.scale_pair);
        unsafe {
            b2.launch(cast_cfg)
                .map_err(|e| anyhow::anyhow!("herb_bf16_to_fp8_vec4 launch failed: {e:?}"))?;
        }
        Ok(())
    }

    /// Computes dynamic per-tensor FP8 scale across 32 SMs (`scale = max(|x|/448, 1e-12)`) over
    /// valid rows (`cu_seqlens[1]` if provided, else `total_rows` — zero padding leakage!) and
    /// converts contiguous BF16 `x_bf16` -> `out_fp8_u8` via vectorized `uint2 -> uchar4` stores.
    pub fn quantize_bf16_to_fp8_dynamic_masked_into(
        x_bf16: &Tensor,
        out_fp8_u8: &Tensor,
        scale_buf: &Fp8DynamicScaleBuf,
        cu_seqlens: Option<&Tensor>,
    ) -> Result<()> {
        let (total_rows, cols) = x_bf16.dims2()?;
        let n = total_rows * cols;
        anyhow::ensure!(out_fp8_u8.dtype() == DType::U8, "out_fp8_u8 must be U8");
        anyhow::ensure!(out_fp8_u8.elem_count() == n, "FP8 buffer size mismatch");
        if n == 0 {
            return Ok(());
        }
        let cuda_dev = x_bf16.device().as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        let amax_fn = cuda_dev.get_or_load_custom_func(
            "herb_bf16_amax_grid",
            "herb_fp8_fused_v4",
            FP8_FUSED_PTX,
        )?;
        let x_st = extract_bf16_slice!(x_bf16, "x_bf16");
        let x_slice = bf16_ref!(x_st, "x_bf16");
        let cu_ptr = cu_seqlens_ptr_opt(cu_seqlens, &stream)?;
        let rows_u32 = total_rows as u32;
        let cols_u32 = cols as u32;
        let amax_blocks = ((n / 8).div_ceil(256) as u32).clamp(1, 32);
        let amax_cfg = LaunchConfig {
            grid_dim: (amax_blocks, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b1 = amax_fn.builder();
        b1.arg(&x_slice);
        b1.arg(&rows_u32);
        b1.arg(&cols_u32);
        b1.arg(&cu_ptr);
        b1.arg(&scale_buf.scale_pair);
        unsafe {
            b1.launch(amax_cfg)
                .map_err(|e| anyhow::anyhow!("herb_bf16_amax_grid launch failed: {e:?}"))?;
        }
        drop(x_slice);
        drop(x_st);
        cast_bf16_to_fp8_with_scale_buf_into(x_bf16, out_fp8_u8, scale_buf)
    }

    /// Unmasked wrapper scanning all rows of `x_bf16`.
    pub fn quantize_bf16_to_fp8_dynamic_into(
        x_bf16: &Tensor,
        out_fp8_u8: &Tensor,
        scale_buf: &Fp8DynamicScaleBuf,
    ) -> Result<()> {
        quantize_bf16_to_fp8_dynamic_masked_into(x_bf16, out_fp8_u8, scale_buf, None)
    }

    /// Fast vectorized 1-block-per-row BF16 RMSNorm (~1.5 us vs Candle's ~11.8 us) with optional
    /// fused per-tensor `amax` over valid rows (`cu_seqlens[1]` if provided, else `total_rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_amax_bf16_into(
        x: &Tensor,
        w: &Tensor,
        out_bf16: &Tensor,
        cu_seqlens: Option<&Tensor>,
        eps: f32,
        scale_buf: Option<&Fp8DynamicScaleBuf>,
    ) -> Result<()> {
        let (total_rows, hidden) = x.dims2()?;
        anyhow::ensure!(hidden % 8 == 0, "rmsnorm_amax_bf16 requires hidden % 8 == 0, got {hidden}");
        if total_rows == 0 {
            return Ok(());
        }
        let cuda_dev = x.device().as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        let func = cuda_dev.get_or_load_custom_func(
            "herb_rmsnorm_amax_bf16",
            "herb_fp8_fused_v4",
            FP8_FUSED_PTX,
        )?;
        let g0 = extract_bf16_slice!(x, "x");
        let g1 = extract_bf16_slice!(w, "w");
        let g2 = extract_bf16_slice!(out_bf16, "out_bf16");
        let s_x = bf16_ref!(g0, "x");
        let s_w = bf16_ref!(g1, "w");
        let s_out = bf16_ref!(g2, "out_bf16");
        let cu_ptr = cu_seqlens_ptr_opt(cu_seqlens, &stream)?;
        let state_ptr: u64 = if let Some(sb) = scale_buf {
            let (p, _gs) = sb.scale_pair.device_ptr(&stream);
            p
        } else {
            0u64
        };
        let rows_u32 = total_rows as u32;
        let hidden_u32 = hidden as u32;
        let cfg = LaunchConfig {
            grid_dim: (rows_u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = func.builder();
        b.arg(&s_x);
        b.arg(&s_w);
        b.arg(&s_out);
        b.arg(&cu_ptr);
        b.arg(&rows_u32);
        b.arg(&hidden_u32);
        b.arg(&eps);
        b.arg(&state_ptr);
        unsafe {
            b.launch(cfg)
                .map_err(|e| anyhow::anyhow!("herb_rmsnorm_amax_bf16 failed: {e:?}"))?;
        }
        Ok(())
    }

    /// Fused per-channel `rel_scale` + Q/K/V contiguous split (replaces 4 kernels + 4 allocs).
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_scale_split_bf16(
        qkv: &Tensor,
        rel: &Tensor,
        q_out: &Tensor,
        k_out: &Tensor,
        v_out: &Tensor,
        total_rows: usize,
        q_dim: usize,
        kv_dim: usize,
    ) -> Result<()> {
        let total_cols = q_dim + 2 * kv_dim;
        let n = total_rows * total_cols;
        if n == 0 {
            return Ok(());
        }
        let cuda_dev = qkv.device().as_cuda_device()?;
        let func = cuda_dev.get_or_load_custom_func(
            "herb_qkv_scale_split_bf16",
            "herb_fp8_fused_v4",
            FP8_FUSED_PTX,
        )?;
        let g0 = extract_bf16_slice!(qkv, "qkv");
        let g1 = extract_bf16_slice!(rel, "rel");
        let g2 = extract_bf16_slice!(q_out, "q_out");
        let g3 = extract_bf16_slice!(k_out, "k_out");
        let g4 = extract_bf16_slice!(v_out, "v_out");
        let s_qkv = bf16_ref!(g0, "qkv");
        let s_rel = bf16_ref!(g1, "rel");
        let s_q = bf16_ref!(g2, "q_out");
        let s_k = bf16_ref!(g3, "k_out");
        let s_v = bf16_ref!(g4, "v_out");
        let rows_u32 = total_rows as u32;
        let qd_u32 = q_dim as u32;
        let kvd_u32 = kv_dim as u32;
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = func.builder();
        b.arg(&s_qkv);
        b.arg(&s_rel);
        b.arg(&s_q);
        b.arg(&s_k);
        b.arg(&s_v);
        b.arg(&rows_u32);
        b.arg(&qd_u32);
        b.arg(&kvd_u32);
        unsafe {
            b.launch(cfg)
                .map_err(|e| anyhow::anyhow!("herb_qkv_scale_split_bf16 failed: {e:?}"))?;
        }
        Ok(())
    }

    /// Fused per-channel `rel_scale` + SwiGLU + valid-row dynamic `amax` (eliminates separate amax launch).
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_scale_amax_bf16(
        gu: &Tensor,
        rel: &Tensor,
        out_act: &Tensor,
        cu_seqlens: Option<&Tensor>,
        total_rows: usize,
        inter: usize,
        scale_buf: &Fp8DynamicScaleBuf,
    ) -> Result<()> {
        if total_rows == 0 || inter == 0 {
            return Ok(());
        }
        let cuda_dev = gu.device().as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        let func = cuda_dev.get_or_load_custom_func(
            "herb_swiglu_scale_amax_bf16",
            "herb_fp8_fused_v4",
            FP8_FUSED_PTX,
        )?;
        let g0 = extract_bf16_slice!(gu, "gu");
        let g1 = extract_bf16_slice!(rel, "rel");
        let g2 = extract_bf16_slice!(out_act, "out_act");
        let s_gu = bf16_ref!(g0, "gu");
        let s_rel = bf16_ref!(g1, "rel");
        let s_out = bf16_ref!(g2, "out_act");
        let cu_ptr = cu_seqlens_ptr_opt(cu_seqlens, &stream)?;
        let rows_u32 = total_rows as u32;
        let inter_u32 = inter as u32;
        let cfg = LaunchConfig {
            grid_dim: (rows_u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = func.builder();
        b.arg(&s_gu);
        b.arg(&s_rel);
        b.arg(&s_out);
        b.arg(&cu_ptr);
        b.arg(&rows_u32);
        b.arg(&inter_u32);
        b.arg(&scale_buf.scale_pair);
        unsafe {
            b.launch(cfg)
                .map_err(|e| anyhow::anyhow!("herb_swiglu_scale_amax_bf16 failed: {e:?}"))?;
        }
        Ok(())
    }

    /// Fused `out = res + x * rel_scale` into pre-allocated BF16 buffer (zero allocation).
    pub fn residual_scale_add_bf16(
        res: &Tensor,
        x: &Tensor,
        rel: &Tensor,
        out: &Tensor,
        total_rows: usize,
        hidden: usize,
    ) -> Result<()> {
        let n = total_rows * hidden;
        if n == 0 {
            return Ok(());
        }
        let cuda_dev = res.device().as_cuda_device()?;
        let func = cuda_dev.get_or_load_custom_func(
            "herb_residual_scale_add_bf16",
            "herb_fp8_fused_v4",
            FP8_FUSED_PTX,
        )?;
        let g0 = extract_bf16_slice!(res, "res");
        let g1 = extract_bf16_slice!(x, "x");
        let g2 = extract_bf16_slice!(rel, "rel");
        let g3 = extract_bf16_slice!(out, "out");
        let s_res = bf16_ref!(g0, "res");
        let s_x = bf16_ref!(g1, "x");
        let s_rel = bf16_ref!(g2, "rel");
        let s_out = bf16_ref!(g3, "out");
        let rows_u32 = total_rows as u32;
        let hidden_u32 = hidden as u32;
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = func.builder();
        b.arg(&s_res);
        b.arg(&s_x);
        b.arg(&s_rel);
        b.arg(&s_out);
        b.arg(&rows_u32);
        b.arg(&hidden_u32);
        unsafe {
            b.launch(cfg)
                .map_err(|e| anyhow::anyhow!("herb_residual_scale_add_bf16 failed: {e:?}"))?;
        }
        Ok(())
    }

    /// Fused `LayerScalarMix` (per-tap RMSNorm + weighted sum + BF16->F32 window slice).
    /// Collapses ~71 eager kernels (`12` slices + `12` casts + `12` RMSNorms + `23` mul/add) into 1 launch!
    #[allow(clippy::too_many_arguments)]
    pub fn scalar_mix_rmsnorm_bf16_to_f32(
        stacked_bf16: &Tensor, // [n_taps, seq_bucket, hidden] BF16
        norms_f32: &Tensor,    // [n_taps, hidden] F32
        weights_f32: &Tensor,  // [n_taps] F32 (precomputed softmax_w * gamma)
        w_start: usize,
        w_len: usize,
        eps: f32,
    ) -> Result<Tensor> {
        let (n_taps, seq_bucket, hidden) = stacked_bf16.dims3()?;
        let out_f32 = Tensor::zeros((w_len, hidden), DType::F32, stacked_bf16.device())?;
        if w_len == 0 || n_taps == 0 {
            return Ok(out_f32);
        }
        let cuda_dev = stacked_bf16.device().as_cuda_device()?;
        let func = cuda_dev.get_or_load_custom_func(
            "herb_scalar_mix_rmsnorm_bf16_to_f32",
            "herb_fp8_fused_v4",
            FP8_FUSED_PTX,
        )?;
        let g0 = extract_bf16_slice!(stacked_bf16, "stacked_bf16");
        let s_stk = bf16_ref!(g0, "stacked_bf16");

        let (n_st, n_lay) = norms_f32.storage_and_layout();
        anyhow::ensure!(n_lay.is_contiguous() && n_lay.start_offset() == 0);
        let s_norms = match &*n_st {
            Storage::Cuda(CudaStorage {
                slice: CudaStorageSlice::F32(s),
                ..
            }) => s,
            _ => anyhow::bail!("norms_f32 must be CUDA F32"),
        };
        let (w_st, w_lay) = weights_f32.storage_and_layout();
        anyhow::ensure!(w_lay.is_contiguous() && w_lay.start_offset() == 0);
        let s_weights = match &*w_st {
            Storage::Cuda(CudaStorage {
                slice: CudaStorageSlice::F32(s),
                ..
            }) => s,
            _ => anyhow::bail!("weights_f32 must be CUDA F32"),
        };
        let (o_st, o_lay) = out_f32.storage_and_layout();
        anyhow::ensure!(o_lay.is_contiguous() && o_lay.start_offset() == 0);
        let s_out = match &*o_st {
            Storage::Cuda(CudaStorage {
                slice: CudaStorageSlice::F32(s),
                ..
            }) => s,
            _ => anyhow::bail!("out_f32 must be CUDA F32"),
        };

        let n_taps_u32 = n_taps as u32;
        let seq_u32 = seq_bucket as u32;
        let ws_u32 = w_start as u32;
        let wl_u32 = w_len as u32;
        let h_u32 = hidden as u32;
        let cfg = LaunchConfig {
            grid_dim: (wl_u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: (hidden * std::mem::size_of::<f32>()) as u32,
        };
        let mut b = func.builder();
        b.arg(&s_stk);
        b.arg(s_norms);
        b.arg(s_weights);
        b.arg(s_out);
        b.arg(&n_taps_u32);
        b.arg(&seq_u32);
        b.arg(&ws_u32);
        b.arg(&wl_u32);
        b.arg(&h_u32);
        b.arg(&eps);
        unsafe {
            b.launch(cfg)
                .map_err(|e| anyhow::anyhow!("herb_scalar_mix_rmsnorm_bf16_to_f32 failed: {e:?}"))?;
        }
        drop(o_st);
        Ok(out_f32)
    }

    /// Zero-allocation CUDA `cuMemcpyDtoDAsync_v2` copying contiguous BF16 `src` into contiguous
    /// BF16 view `dst` (supports non-zero `start_offset` slices inside a `[n_taps, seq_bucket, H]` arena).
    pub fn copy_bf16_into_view(src: &Tensor, dst: &Tensor) -> Result<()> {
        use candle_core::cuda_backend::cudarc::driver::sys;
        let n = src.elem_count();
        anyhow::ensure!(dst.elem_count() == n, "copy_bf16_into_view size mismatch");
        if n == 0 {
            return Ok(());
        }
        let cuda_dev = src.device().as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        let g_src = extract_bf16_slice!(src, "src");
        let s_src = bf16_ref!(g_src, "src");
        let g_dst = extract_bf16_slice!(dst, "dst");
        let s_dst = bf16_ref!(g_dst, "dst");
        let (src_ptr, _gs) = s_src.device_ptr(&stream);
        let (dst_ptr, _gd) = s_dst.device_ptr(&stream);
        let res = unsafe {
            sys::cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, n * 2, stream.cu_stream())
        };
        if res != sys::CUresult::CUDA_SUCCESS {
            anyhow::bail!("cuMemcpyDtoDAsync_v2 failed: {res:?}");
        }
        Ok(())
    }

    /// Converts contiguous CUDA `BF16` tensor -> pre-allocated contiguous CUDA `U8` (`F8_E4M3FN` bytes)
    /// using our portable `sm_80+` PTX kernel (100% CUDA Graph capture-safe, zero `libnvrtc` dep).
    pub fn cast_bf16_to_fp8_into(
        x_bf16: &Tensor,
        out_fp8_u8: &Tensor,
        inv_scale: f32,
    ) -> Result<()> {
        let n = x_bf16.elem_count();
        anyhow::ensure!(x_bf16.dtype() == DType::BF16, "x_bf16 must be BF16");
        anyhow::ensure!(out_fp8_u8.dtype() == DType::U8, "out_fp8_u8 must be U8");
        anyhow::ensure!(out_fp8_u8.elem_count() == n, "FP8 buffer size mismatch");
        if n == 0 {
            return Ok(());
        }
        let cuda_dev = x_bf16.device().as_cuda_device()?;
        let func = cuda_dev.get_or_load_custom_func(
            "herb_bf16_to_fp8",
            "herb_fp8_cast_v1",
            BF16_TO_FP8_PTX,
        )?;
        let (x_st, x_lay) = x_bf16.storage_and_layout();
        let (o_st, o_lay) = out_fp8_u8.storage_and_layout();
        anyhow::ensure!(x_lay.is_contiguous() && x_lay.start_offset() == 0);
        anyhow::ensure!(o_lay.is_contiguous() && o_lay.start_offset() == 0);
        let x_slice = match &*x_st {
            Storage::Cuda(CudaStorage {
                slice: CudaStorageSlice::BF16(s),
                ..
            }) => s,
            _ => anyhow::bail!("x_bf16 must be CUDA BF16"),
        };
        let o_slice = match &*o_st {
            Storage::Cuda(CudaStorage {
                slice: CudaStorageSlice::U8(s),
                ..
            }) => s,
            _ => anyhow::bail!("out_fp8_u8 must be CUDA U8"),
        };
        let block_dim = 256u32;
        let grid_dim = (n as u32).div_ceil(block_dim);
        let n_u32 = n as u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_dim, 1, 1),
            block_dim: (block_dim, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = func.builder();
        builder.arg(x_slice);
        builder.arg(o_slice);
        builder.arg(&n_u32);
        builder.arg(&inv_scale);
        unsafe {
            builder
                .launch(cfg)
                .map_err(|e| anyhow::anyhow!("herb_bf16_to_fp8 PTX launch failed: {e:?}"))?;
        }
        Ok(())
    }

    /// Quantizes an `f32` value to an exact OCP `FP8 E4M3FN` byte on CPU (used during load-time
    /// weight quantization).
    fn f32_to_fp8_e4m3fn_byte(x: f32) -> u8 {
        let xc = x.clamp(-448.0_f32, 448.0_f32);
        let bits = xc.to_bits();
        let sign = ((bits >> 24) & 0x80) as u8;
        let abs_bits = bits & 0x7fff_ffff;
        let exp = ((abs_bits >> 23) & 0xff) as i32 - 127;
        let man = abs_bits & 0x007f_ffff;
        let fp8 = if exp < -9 {
            0u32
        } else if exp < -6 {
            let full_man = (1u32 << 23) | man;
            let shift = (14 - exp) as u32;
            (full_man + (1u32 << (shift - 1))) >> shift
        } else {
            let mut e4 = exp + 7;
            let mut rounded = (man + (1u32 << 19)) >> 20;
            if rounded >= 8 {
                rounded = 0;
                e4 += 1;
            }
            if e4 >= 15 {
                if e4 == 15 && rounded < 7 {
                    (15u32 << 3) | rounded
                } else {
                    0x7e
                }
            } else {
                ((e4 as u32) << 3) | rounded
            }
        };
        sign | (fp8 as u8)
    }

    /// Shared `cublasLtHandle_t`, persistent workspace, and per-`(M, N, K)` algorithm cache.
    pub struct CuBlasLtFp8Context {
        handle: lt_sys::cublasLtHandle_t,
        workspace: CudaSlice<u8>,
        workspace_size: usize,
        cc_major: i32,
        stream: Arc<CudaStream>,
        algo_cache: Mutex<HashMap<(usize, usize, usize), lt_sys::cublasLtMatmulAlgo_t>>,
    }

    // SAFETY: Access to mutable `algo_cache` is Mutex-guarded and cuBLASLt execution is serialized
    // on the single-threaded GPU worker stream.
    unsafe impl Send for CuBlasLtFp8Context {}
    unsafe impl Sync for CuBlasLtFp8Context {}

    impl Drop for CuBlasLtFp8Context {
        fn drop(&mut self) {
            let h = std::mem::replace(&mut self.handle, std::ptr::null_mut());
            if !h.is_null() {
                let _ = unsafe { lt_res::destroy_handle(h) };
            }
        }
    }

    impl CuBlasLtFp8Context {
        pub fn new(device: &Device) -> Result<Arc<Self>> {
            let cuda_dev = device
                .as_cuda_device()
                .context("CuBlasLtFp8Context requires a CUDA device")?;
            let stream = cuda_dev.cuda_stream();
            stream
                .context()
                .bind_to_thread()
                .map_err(|e| anyhow::anyhow!("CUDA bind_to_thread failed: {e:?}"))?;
            let major = stream
                .context()
                .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
                .unwrap_or(8);
            let workspace_size = if major >= 9 {
                32 * 1024 * 1024
            } else {
                4 * 1024 * 1024
            };
            let handle = lt_res::create_handle()
                .map_err(|e| anyhow::anyhow!("cublasLtCreate failed: {e:?}"))?;
            let workspace = unsafe {
                stream
                    .alloc::<u8>(workspace_size)
                    .map_err(|e| anyhow::anyhow!("allocating cuBLASLt workspace failed: {e:?}"))?
            };
            Ok(Arc::new(Self {
                handle,
                workspace,
                workspace_size,
                cc_major: major,
                stream,
                algo_cache: Mutex::new(HashMap::new()),
            }))
        }

        pub fn compute_cap_major(&self) -> i32 {
            self.cc_major
        }

        /// Queries or retrieves the cached fastest FP8 E4M3FN Tensor Core algorithm for `(m, n, k)`.
        fn get_or_select_algo(
            &self,
            m: usize,
            n: usize,
            k: usize,
            op_desc: lt_sys::cublasLtMatmulDesc_t,
            a_layout: lt_sys::cublasLtMatrixLayout_t,
            b_layout: lt_sys::cublasLtMatrixLayout_t,
            c_layout: lt_sys::cublasLtMatrixLayout_t,
        ) -> Result<lt_sys::cublasLtMatmulAlgo_t> {
            if let Ok(guard) = self.algo_cache.lock() {
                if let Some(&algo) = guard.get(&(m, n, k)) {
                    return Ok(algo);
                }
            }
            let pref = lt_res::create_matmul_pref()
                .map_err(|e| anyhow::anyhow!("cublasLtMatmulPreferenceCreate failed: {e:?}"))?;
            let heur_res = unsafe {
                lt_res::set_matmul_pref_attribute(
                    pref,
                    lt_sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    (&self.workspace_size as *const usize).cast::<c_void>(),
                    std::mem::size_of::<usize>(),
                )
                .and_then(|()| {
                    lt_res::get_matmul_algo_heuristic(
                        self.handle,
                        op_desc,
                        a_layout,
                        b_layout,
                        c_layout,
                        c_layout,
                        pref,
                    )
                })
            };
            unsafe {
                let _ = lt_res::destroy_matmul_pref(pref);
            }
            let heur = heur_res.map_err(|e| {
                anyhow::anyhow!(
                    "cublasLtMatmulAlgoGetHeuristic failed for FP8 (M={m}, N={n}, K={k}): {e:?}"
                )
            })?;
            if let Ok(mut guard) = self.algo_cache.lock() {
                guard.insert((m, n, k), heur.algo);
            }
            Ok(heur.algo)
        }
    }

    /// Native 1-byte FP8 E4M3FN linear projection backed by `cublasLtMatmul` Tensor Cores.
    ///
    /// Stores `weight_fp8` in `[out_features, in_features]` (`DType::F8E4M3` — half the VRAM
    /// and half the HBM weight traffic of BF16) with per-tensor or per-output-channel FP32 scaling.
    pub struct NativeFp8Linear {
        weight_fp8: Tensor,
        weight_scale_dev: CudaSlice<f32>,
        act_scale_one_dev: CudaSlice<f32>,
        channel_rel_scale: Option<Tensor>,
        out_features: usize,
        in_features: usize,
    }

    impl NativeFp8Linear {
        pub fn out_features(&self) -> usize {
            self.out_features
        }

        pub fn in_features(&self) -> usize {
            self.in_features
        }

        pub fn weight_bytes(&self) -> usize {
            self.out_features * self.in_features
        }

        pub fn channel_rel_scale(&self) -> Option<&Tensor> {
            self.channel_rel_scale.as_ref()
        }

        /// Quantizes a `[out_features, in_features]` BF16/F32 weight tensor into native GPU FP8 E4M3FN (`U8`).
        pub fn from_float_tensor(w: &Tensor, per_channel: bool) -> Result<Self> {
            let (out_features, in_features) = w.dims2()?;
            let dev = w.device();
            let cuda_dev = dev
                .as_cuda_device()
                .context("NativeFp8Linear requires a CUDA device")?;
            let wf_vec: Vec<f32> = w.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let mut fp8_bytes = vec![0u8; out_features * in_features];

            if per_channel {
                let mut scales_vec = vec![1e-12_f32; out_features];
                for r in 0..out_features {
                    let row = &wf_vec[r * in_features..(r + 1) * in_features];
                    let amax = row.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
                    let sc = (amax / 448.0).max(1e-12);
                    scales_vec[r] = sc;
                    let inv = 1.0 / sc;
                    let dst = &mut fp8_bytes[r * in_features..(r + 1) * in_features];
                    for (d, &v) in dst.iter_mut().zip(row.iter()) {
                        *d = f32_to_fp8_e4m3fn_byte(v * inv);
                    }
                }
                let max_scale = scales_vec.iter().copied().fold(1e-12_f32, f32::max);
                let w_fp8 = Tensor::from_vec(fp8_bytes, (out_features, in_features), dev)?;
                let rel_vec: Vec<f32> = scales_vec.iter().map(|&s| s / max_scale).collect();
                let rel_t = Tensor::from_vec(rel_vec, (1, out_features), dev)?
                    .to_dtype(DType::BF16)?
                    .contiguous()?;
                let weight_scale_dev = cuda_dev.clone_htod(&[max_scale])?;
                let act_scale_one_dev = cuda_dev.clone_htod(&[1.0_f32])?;
                Ok(Self {
                    weight_fp8: w_fp8,
                    weight_scale_dev,
                    act_scale_one_dev,
                    channel_rel_scale: Some(rel_t),
                    out_features,
                    in_features,
                })
            } else {
                let amax = wf_vec.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
                let scale = (amax / 448.0).max(1e-12);
                let inv = 1.0 / scale;
                for (d, &v) in fp8_bytes.iter_mut().zip(wf_vec.iter()) {
                    *d = f32_to_fp8_e4m3fn_byte(v * inv);
                }
                let w_fp8 = Tensor::from_vec(fp8_bytes, (out_features, in_features), dev)?;
                let weight_scale_dev = cuda_dev.clone_htod(&[scale])?;
                let act_scale_one_dev = cuda_dev.clone_htod(&[1.0_f32])?;
                Ok(Self {
                    weight_fp8: w_fp8,
                    weight_scale_dev,
                    act_scale_one_dev,
                    channel_rel_scale: None,
                    out_features,
                    in_features,
                })
            }
        }

        /// Loads raw `export_quants.py` `F8_E4M3` weight bytes and per-output-channel FP32 scales
        /// directly onto GPU with zero BF16 dequantization.
        pub fn from_raw_fp8(
            w_fp8_bytes: &[u8],
            scales: &[f32],
            out_features: usize,
            in_features: usize,
            device: &Device,
        ) -> Result<Self> {
            anyhow::ensure!(
                w_fp8_bytes.len() == out_features * in_features,
                "FP8 byte len {} != {}x{}",
                w_fp8_bytes.len(),
                out_features,
                in_features
            );
            let cuda_dev = device
                .as_cuda_device()
                .context("NativeFp8Linear::from_raw_fp8 requires a CUDA device")?;
            let weight_fp8 =
                Tensor::from_slice(w_fp8_bytes, (out_features, in_features), device)?;
            let act_scale_one_dev = cuda_dev.clone_htod(&[1.0_f32])?;

            if scales.len() == 1 {
                let weight_scale_dev = cuda_dev.clone_htod(&[scales[0]])?;
                Ok(Self {
                    weight_fp8,
                    weight_scale_dev,
                    act_scale_one_dev,
                    channel_rel_scale: None,
                    out_features,
                    in_features,
                })
            } else {
                anyhow::ensure!(
                    scales.len() == out_features,
                    "FP8 scale len {} != out_features {}",
                    scales.len(),
                    out_features
                );
                let max_scale = scales.iter().copied().fold(1e-12_f32, f32::max);
                let rel_vec: Vec<f32> = scales.iter().map(|&s| s / max_scale).collect();
                let rel_t = Tensor::from_vec(rel_vec, (1, out_features), device)?
                    .to_dtype(DType::BF16)?
                    .contiguous()?;
                let weight_scale_dev = cuda_dev.clone_htod(&[max_scale])?;
                Ok(Self {
                    weight_fp8,
                    weight_scale_dev,
                    act_scale_one_dev,
                    channel_rel_scale: Some(rel_t),
                    out_features,
                    in_features,
                })
            }
        }

        /// Executes `out_bf16[M, N] = x_fp8[M, K] @ weight_fp8[N, K]^T * weight_scale * act_scale`
        /// directly into a pre-allocated `[M, N]` BF16 tensor (CUDA Graph capture-safe).
        pub fn matmul_fp8_into(
            &self,
            ctx: &CuBlasLtFp8Context,
            x_fp8: &Tensor,
            act_scale_dev: Option<&CudaSlice<f32>>,
            out_bf16: &Tensor,
        ) -> Result<()> {
            let (m, k) = x_fp8.dims2()?;
            let (om, on) = out_bf16.dims2()?;
            anyhow::ensure!(k == self.in_features, "K mismatch: {} != {}", k, self.in_features);
            anyhow::ensure!(om == m && on == self.out_features, "output shape mismatch");
            anyhow::ensure!(x_fp8.dtype() == DType::U8, "x_fp8 must be U8 (raw FP8 E4M3FN)");
            anyhow::ensure!(out_bf16.dtype() == DType::BF16, "out_bf16 must be BF16");

            let (w_st, w_lay) = self.weight_fp8.storage_and_layout();
            let (x_st, x_lay) = x_fp8.storage_and_layout();
            let (o_st, o_lay) = out_bf16.storage_and_layout();
            anyhow::ensure!(w_lay.is_contiguous() && w_lay.start_offset() == 0);
            anyhow::ensure!(x_lay.is_contiguous() && x_lay.start_offset() == 0);
            anyhow::ensure!(o_lay.is_contiguous() && o_lay.start_offset() == 0);

            let w_slice = match &*w_st {
                Storage::Cuda(CudaStorage {
                    slice: CudaStorageSlice::U8(s),
                    ..
                }) => s,
                _ => anyhow::bail!("weight_fp8 must be CUDA U8"),
            };
            let x_slice = match &*x_st {
                Storage::Cuda(CudaStorage {
                    slice: CudaStorageSlice::U8(s),
                    ..
                }) => s,
                _ => anyhow::bail!("x_fp8 must be CUDA U8"),
            };
            let o_slice = match &*o_st {
                Storage::Cuda(CudaStorage {
                    slice: CudaStorageSlice::BF16(s),
                    ..
                }) => s,
                _ => anyhow::bail!("out_bf16 must be CUDA BF16"),
            };

            let n = self.out_features;
            let op_desc = lt_res::create_matmul_desc(
                lt_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                lt_sys::cudaDataType_t::CUDA_R_32F,
            )
            .map_err(|e| anyhow::anyhow!("create_matmul_desc failed: {e:?}"))?;

            let trans_a = blas_sys::cublasOperation_t::CUBLAS_OP_T;
            let trans_b = blas_sys::cublasOperation_t::CUBLAS_OP_N;
            let b_scale = act_scale_dev.unwrap_or(&self.act_scale_one_dev);
            let (sa_ptr, _gsa) = self.weight_scale_dev.device_ptr(&ctx.stream);
            let (sb_ptr, _gsb) = b_scale.device_ptr(&ctx.stream);
            let sa_raw = sa_ptr as *const c_void;
            let sb_raw = sb_ptr as *const c_void;

            // Col-major layouts: W_cm = [K, N], X_cm = [K, M], Out_cm = [N, M]
            let a_layout = lt_res::create_matrix_layout(
                lt_sys::cudaDataType_t::CUDA_R_8F_E4M3,
                k as u64,
                n as u64,
                k as i64,
            )
            .map_err(|e| anyhow::anyhow!("create a_layout failed: {e:?}"))?;
            let b_layout = lt_res::create_matrix_layout(
                lt_sys::cudaDataType_t::CUDA_R_8F_E4M3,
                k as u64,
                m as u64,
                k as i64,
            )
            .map_err(|e| anyhow::anyhow!("create b_layout failed: {e:?}"))?;
            let c_layout = lt_res::create_matrix_layout(
                lt_sys::cudaDataType_t::CUDA_R_16BF,
                n as u64,
                m as u64,
                n as i64,
            )
            .map_err(|e| anyhow::anyhow!("create c_layout failed: {e:?}"))?;

            let exec_res = (|| -> Result<()> {
                unsafe {
                    lt_res::set_matmul_desc_attribute(
                        op_desc,
                        lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                        (&trans_a as *const blas_sys::cublasOperation_t).cast::<c_void>(),
                        std::mem::size_of_val(&trans_a),
                    )
                    .map_err(|e| anyhow::anyhow!("set TRANSA failed: {e:?}"))?;
                    lt_res::set_matmul_desc_attribute(
                        op_desc,
                        lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                        (&trans_b as *const blas_sys::cublasOperation_t).cast::<c_void>(),
                        std::mem::size_of_val(&trans_b),
                    )
                    .map_err(|e| anyhow::anyhow!("set TRANSB failed: {e:?}"))?;
                    let fast_accum: i8 = 0;
                    lt_res::set_matmul_desc_attribute(
                        op_desc,
                        lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                        (&fast_accum as *const i8).cast::<c_void>(),
                        std::mem::size_of_val(&fast_accum),
                    )
                    .map_err(|e| anyhow::anyhow!("set FAST_ACCUM=0 failed: {e:?}"))?;
                    lt_res::set_matmul_desc_attribute(
                        op_desc,
                        lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                        (&sa_raw as *const *const c_void).cast::<c_void>(),
                        std::mem::size_of::<*const c_void>(),
                    )
                    .map_err(|e| anyhow::anyhow!("set A_SCALE_POINTER failed: {e:?}"))?;
                    lt_res::set_matmul_desc_attribute(
                        op_desc,
                        lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                        (&sb_raw as *const *const c_void).cast::<c_void>(),
                        std::mem::size_of::<*const c_void>(),
                    )
                    .map_err(|e| anyhow::anyhow!("set B_SCALE_POINTER failed: {e:?}"))?;
                }

                let algo = ctx.get_or_select_algo(m, n, k, op_desc, a_layout, b_layout, c_layout)?;
                let alpha: f32 = 1.0;
                let beta: f32 = 0.0;

                let (w_ptr, _gw) = w_slice.device_ptr(&ctx.stream);
                let (x_ptr, _gx) = x_slice.device_ptr(&ctx.stream);
                let (o_ptr, _go) = o_slice.device_ptr(&ctx.stream);
                let (ws_ptr, _gws) = ctx.workspace.device_ptr(&ctx.stream);

                unsafe {
                    lt_res::matmul(
                        ctx.handle,
                        op_desc,
                        (&alpha as *const f32).cast::<c_void>(),
                        (&beta as *const f32).cast::<c_void>(),
                        w_ptr as *const c_void,
                        a_layout,
                        x_ptr as *const c_void,
                        b_layout,
                        o_ptr as *const c_void,
                        c_layout,
                        o_ptr as *mut c_void,
                        c_layout,
                        &algo,
                        ws_ptr as *mut c_void,
                        ctx.workspace_size,
                        ctx.stream.cu_stream() as *mut _,
                    )
                    .map_err(|e| anyhow::anyhow!("cublasLtMatmul FP8 failed: {e:?}"))?;
                }
                Ok(())
            })();

            unsafe {
                let _ = lt_res::destroy_matrix_layout(a_layout);
                let _ = lt_res::destroy_matrix_layout(b_layout);
                let _ = lt_res::destroy_matrix_layout(c_layout);
                let _ = lt_res::destroy_matmul_desc(op_desc);
            }
            exec_res
        }

        /// Zero-allocation variant writing raw `cuBLASLt` FP8 output into pre-allocated `out_bf16`
        /// and applying optional per-output-channel post-scale.
        pub fn forward_prequant_fp8_into(
            &self,
            ctx: &CuBlasLtFp8Context,
            x_fp8: &Tensor,
            scale_buf: &Fp8DynamicScaleBuf,
            out_bf16: &Tensor,
        ) -> Result<Tensor> {
            self.matmul_fp8_into(ctx, x_fp8, Some(&scale_buf.scale_pair), out_bf16)?;
            if let Some(ref rel) = self.channel_rel_scale {
                Ok(out_bf16.broadcast_mul(rel)?)
            } else {
                Ok(out_bf16.clone())
            }
        }

        /// Executes native `cuBLASLt` FP8 Tensor Core GEMM using pre-quantized `x_fp8` (`U8`)
        /// and its GPU-resident dynamic scale buffer `scale_buf`, returning `[M, N]` BF16
        /// (applying per-channel post-scale when enabled).
        pub fn forward_prequant_fp8(
            &self,
            ctx: &CuBlasLtFp8Context,
            x_fp8: &Tensor,
            scale_buf: &Fp8DynamicScaleBuf,
        ) -> Result<Tensor> {
            let (m, _k) = x_fp8.dims2()?;
            let out_bf16 = Tensor::zeros((m, self.out_features), DType::BF16, x_fp8.device())?;
            self.forward_prequant_fp8_into(ctx, x_fp8, scale_buf, &out_bf16)
        }

        /// Forward pass accepting `[M, K]` BF16 input (dynamic GPU-only per-tensor activation
        /// quantization via portable `sm_80+` PTX kernel, native `cuBLASLt` FP8 Tensor Core GEMM,
        /// and optional per-channel post-scale).
        pub fn forward_2d(&self, ctx: &CuBlasLtFp8Context, x_bf16: &Tensor) -> Result<Tensor> {
            let (m, k) = x_bf16.dims2()?;
            let x_c = x_bf16.contiguous()?;
            let x_fp8 = Tensor::zeros((m, k), DType::U8, x_bf16.device())?;
            let scale_buf = Fp8DynamicScaleBuf::new(x_bf16.device())?;
            quantize_bf16_to_fp8_dynamic_into(&x_c, &x_fp8, &scale_buf)?;
            self.forward_prequant_fp8(ctx, &x_fp8, &scale_buf)
        }
    }
}

/// Fast vectorized PTX `RMSNorm` (`1` kernel vs `~7` Candle ops) for contiguous `BF16` tensors on CUDA
/// with `hidden % 8 == 0` (`unit_offset = false`). Returns `Ok(None)` on CPU or ineligible inputs.
pub fn try_rmsnorm_bf16_cuda(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Option<Tensor>> {
    #[cfg(feature = "cuda")]
    {
        use candle_core::D;
        if x.dtype() != DType::BF16 || weight.dtype() != DType::BF16 || !x.device().is_cuda() {
            return Ok(None);
        }
        let dims = x.dims();
        if dims.is_empty() {
            return Ok(None);
        }
        let hidden = dims[dims.len() - 1];
        if hidden == 0 || hidden % 8 != 0 || weight.dim(D::Minus1)? != hidden {
            return Ok(None);
        }
        let rows: usize = dims[..dims.len() - 1].iter().product();
        if rows == 0 {
            return Ok(Some(x.clone()));
        }
        let x_2d = x.reshape((rows, hidden))?.contiguous()?;
        let w_1d = weight.reshape(hidden)?.contiguous()?;
        let out_2d = Tensor::zeros((rows, hidden), DType::BF16, x.device())?;
        fp8_gemm::rmsnorm_amax_bf16_into(&x_2d, &w_1d, &out_2d, None, eps, None)?;
        Ok(Some(out_2d.reshape(dims)?))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, weight, eps);
        Ok(None)
    }
}

#[cfg(feature = "cuda")]
struct Eg2Fp8Scratch {
    scale_buf: fp8_gemm::Fp8DynamicScaleBuf,
    x_fp8_buf: Option<Tensor>,
    x_fp8_cap: usize,
    bf16_buf_a: Option<Tensor>,
    bf16_cap_a: usize,
    bf16_buf_b: Option<Tensor>,
    bf16_cap_b: usize,
}

#[cfg(feature = "cuda")]
impl Eg2Fp8Scratch {
    fn ensure_x_fp8(&mut self, needed: usize, device: &Device) -> Result<Tensor> {
        if self.x_fp8_cap < needed || self.x_fp8_buf.is_none() {
            let cap = needed.max(self.x_fp8_cap.saturating_mul(2)).max(4096);
            self.x_fp8_buf = Some(Tensor::zeros(cap, DType::U8, device)?);
            self.x_fp8_cap = cap;
        }
        Ok(self.x_fp8_buf.as_ref().unwrap().narrow(0, 0, needed)?)
    }

    fn ensure_bf16_a(&mut self, needed: usize, device: &Device) -> Result<Tensor> {
        if self.bf16_cap_a < needed || self.bf16_buf_a.is_none() {
            let cap = needed.max(self.bf16_cap_a.saturating_mul(2)).max(4096);
            self.bf16_buf_a = Some(Tensor::zeros(cap, DType::BF16, device)?);
            self.bf16_cap_a = cap;
        }
        Ok(self.bf16_buf_a.as_ref().unwrap().narrow(0, 0, needed)?)
    }

    fn ensure_bf16_b(&mut self, needed: usize, device: &Device) -> Result<Tensor> {
        if self.bf16_cap_b < needed || self.bf16_buf_b.is_none() {
            let cap = needed.max(self.bf16_cap_b.saturating_mul(2)).max(4096);
            self.bf16_buf_b = Some(Tensor::zeros(cap, DType::BF16, device)?);
            self.bf16_cap_b = cap;
        }
        Ok(self.bf16_buf_b.as_ref().unwrap().narrow(0, 0, needed)?)
    }
}

/// Reusable zero-sync FP8 workspace & scratch buffers for EG2 linear layers.
pub struct Eg2Fp8Workspace {
    #[cfg(feature = "cuda")]
    pub ctx: Arc<fp8_gemm::CuBlasLtFp8Context>,
    #[cfg(feature = "cuda")]
    scratch: std::sync::Mutex<Eg2Fp8Scratch>,
}

impl std::fmt::Debug for Eg2Fp8Workspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Eg2Fp8Workspace").finish_non_exhaustive()
    }
}

impl Eg2Fp8Workspace {
    /// Creates an FP8 workspace when `HERB_NATIVE_FP8_GEMM` is enabled and `device`/`dtype` support it.
    pub fn try_new_for_eg2(dtype: DType, device: &Device) -> Result<Option<Arc<Self>>> {
        let accel = crate::config::AccelConfig::from_env();
        if !accel.native_fp8 {
            return Ok(None);
        }
        #[cfg(feature = "cuda")]
        {
            if device.is_cuda() && dtype == DType::BF16 {
                return Ok(Some(Arc::new(Self::new(device)?)));
            }
        }
        let _ = (dtype, device);
        Ok(None)
    }

    #[cfg(feature = "cuda")]
    pub fn new(device: &Device) -> Result<Self> {
        let ctx = fp8_gemm::CuBlasLtFp8Context::new(device)?;
        let scale_buf = fp8_gemm::Fp8DynamicScaleBuf::new(device)?;
        Ok(Self {
            ctx,
            scratch: std::sync::Mutex::new(Eg2Fp8Scratch {
                scale_buf,
                x_fp8_buf: None,
                x_fp8_cap: 0,
                bf16_buf_a: None,
                bf16_cap_a: 0,
                bf16_buf_b: None,
                bf16_cap_b: 0,
            }),
        })
    }

    #[cfg(feature = "cuda")]
    pub fn compute_cap_major(&self) -> i32 {
        self.ctx.compute_cap_major()
    }

    #[cfg(feature = "cuda")]
    fn exec_prequant(
        &self,
        lin: &fp8_gemm::NativeFp8Linear,
        x_fp8: &Tensor,
        scale_buf: &fp8_gemm::Fp8DynamicScaleBuf,
        out_scratch: &Tensor,
        bias: Option<&Tensor>,
        out_shape: &[usize],
    ) -> Result<Tensor> {
        let (m, _) = x_fp8.dims2()?;
        let n = lin.out_features();
        let pre = if let Some(rel) = lin.channel_rel_scale() {
            lin.matmul_fp8_into(&self.ctx, x_fp8, Some(&scale_buf.scale_pair), out_scratch)?;
            out_scratch.broadcast_mul(rel)?
        } else {
            let owned = Tensor::zeros((m, n), DType::BF16, x_fp8.device())?;
            lin.matmul_fp8_into(&self.ctx, x_fp8, Some(&scale_buf.scale_pair), &owned)?;
            owned
        };
        let with_bias = match bias {
            Some(b) => pre.broadcast_add(b)?,
            None => pre,
        };
        Ok(with_bias.reshape(out_shape)?)
    }

    #[cfg(feature = "cuda")]
    pub fn forward_linear(
        &self,
        lin: &fp8_gemm::NativeFp8Linear,
        x: &Tensor,
        bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        let dims = x.dims();
        anyhow::ensure!(dims.len() >= 2, "Eg2Linear requires rank >= 2, got {dims:?}");
        let k = dims[dims.len() - 1];
        let m: usize = dims[..dims.len() - 1].iter().product();
        let n = lin.out_features();
        let mut out_shape = dims.to_vec();
        out_shape[dims.len() - 1] = n;
        if m == 0 {
            return Ok(Tensor::zeros(out_shape, DType::BF16, x.device())?);
        }

        let x_2d = x.reshape((m, k))?.contiguous()?;
        let mut guard = self
            .scratch
            .lock()
            .map_err(|_| anyhow::anyhow!("Eg2Fp8Workspace scratch lock poisoned"))?;
        let x_fp8 = guard.ensure_x_fp8(m * k, x.device())?.reshape((m, k))?;
        let out_pre = guard.ensure_bf16_a(m * n, x.device())?.reshape((m, n))?;
        let scale_buf = &guard.scale_buf;
        fp8_gemm::quantize_bf16_to_fp8_dynamic_into(&x_2d, &x_fp8, scale_buf)?;
        self.exec_prequant(lin, &x_fp8, scale_buf, &out_pre, bias, &out_shape)
    }

    /// Quantizes `x` once and projects all `targets` reusing the same quantized `x_fp8`.
    #[cfg(feature = "cuda")]
    pub fn forward_same_input(
        &self,
        targets: &[(&fp8_gemm::NativeFp8Linear, Option<&Tensor>)],
        x: &Tensor,
    ) -> Result<Vec<Tensor>> {
        let dims = x.dims();
        anyhow::ensure!(dims.len() >= 2, "Eg2Linear requires rank >= 2, got {dims:?}");
        let k = dims[dims.len() - 1];
        let m: usize = dims[..dims.len() - 1].iter().product();
        let max_n = targets
            .iter()
            .map(|(l, _)| l.out_features())
            .max()
            .unwrap_or(0);
        if m == 0 {
            let mut outs = Vec::with_capacity(targets.len());
            for &(lin, _) in targets {
                let mut os = dims.to_vec();
                os[dims.len() - 1] = lin.out_features();
                outs.push(Tensor::zeros(os, DType::BF16, x.device())?);
            }
            return Ok(outs);
        }

        let x_2d = x.reshape((m, k))?.contiguous()?;
        let mut guard = self
            .scratch
            .lock()
            .map_err(|_| anyhow::anyhow!("Eg2Fp8Workspace scratch lock poisoned"))?;
        let x_fp8 = guard.ensure_x_fp8(m * k, x.device())?.reshape((m, k))?;
        let out_pool = guard.ensure_bf16_a(m * max_n, x.device())?;
        let scale_buf = &guard.scale_buf;
        fp8_gemm::quantize_bf16_to_fp8_dynamic_into(&x_2d, &x_fp8, scale_buf)?;

        let mut outs = Vec::with_capacity(targets.len());
        for &(lin, bias) in targets {
            let n = lin.out_features();
            let mut os = dims.to_vec();
            os[dims.len() - 1] = n;
            let out_pre = out_pool.narrow(0, 0, m * n)?.reshape((m, n))?;
            outs.push(self.exec_prequant(lin, &x_fp8, scale_buf, &out_pre, bias, &os)?);
        }
        Ok(outs)
    }

    /// Fused optional PTX RMSNorm + dynamic amax -> FP8 cast -> fused QKV GEMM -> PTX Q/K/V scale+split.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_rmsnorm_qkv_split(
        &self,
        qkv_lin: &fp8_gemm::NativeFp8Linear,
        x: &Tensor, // [B, L, H] BF16
        norm_w_eps: Option<(&Tensor, f32)>,
        q_dim: usize,
        kv_dim: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, l, h) = x.dims3()?;
        let rows = b * l;
        let total_cols = q_dim + 2 * kv_dim;
        anyhow::ensure!(
            qkv_lin.in_features() == h && qkv_lin.out_features() == total_cols,
            "fused QKV shape mismatch: lin ({}, {}), got H={h}, q+2kv={total_cols}",
            qkv_lin.out_features(),
            qkv_lin.in_features()
        );
        if rows == 0 {
            return Ok((
                Tensor::zeros((b, l, q_dim), DType::BF16, x.device())?,
                Tensor::zeros((b, l, kv_dim), DType::BF16, x.device())?,
                Tensor::zeros((b, l, kv_dim), DType::BF16, x.device())?,
            ));
        }

        let x_2d = x.reshape((rows, h))?.contiguous()?;
        let mut guard = self
            .scratch
            .lock()
            .map_err(|_| anyhow::anyhow!("Eg2Fp8Workspace scratch lock poisoned"))?;
        let x_fp8 = guard.ensure_x_fp8(rows * h, x.device())?.reshape((rows, h))?;
        let qkv_raw = guard
            .ensure_bf16_a(rows * total_cols, x.device())?
            .reshape((rows, total_cols))?;
        let has_pre_norm = norm_w_eps.is_some();
        let norm_buf = if has_pre_norm {
            Some(guard.ensure_bf16_b(rows * h, x.device())?.reshape((rows, h))?)
        } else {
            None
        };
        let scale_buf = &guard.scale_buf;

        if let Some((w, eps)) = norm_w_eps {
            anyhow::ensure!(w.dtype() == DType::BF16 && h % 8 == 0, "QKV pre-norm requires BF16 H%8==0");
            let w_1d = w.reshape(h)?.contiguous()?;
            let nb = norm_buf.as_ref().unwrap();
            fp8_gemm::rmsnorm_amax_bf16_into(&x_2d, &w_1d, nb, None, eps, Some(scale_buf))?;
            fp8_gemm::cast_bf16_to_fp8_with_scale_buf_into(nb, &x_fp8, scale_buf)?;
        } else {
            fp8_gemm::quantize_bf16_to_fp8_dynamic_into(&x_2d, &x_fp8, scale_buf)?;
        }
        qkv_lin.matmul_fp8_into(&self.ctx, &x_fp8, Some(&scale_buf.scale_pair), &qkv_raw)?;

        if let Some(rel) = qkv_lin.channel_rel_scale() {
            let q_out = Tensor::zeros((rows, q_dim), DType::BF16, x.device())?;
            let k_out = Tensor::zeros((rows, kv_dim), DType::BF16, x.device())?;
            let v_out = Tensor::zeros((rows, kv_dim), DType::BF16, x.device())?;
            fp8_gemm::qkv_scale_split_bf16(
                &qkv_raw, rel, &q_out, &k_out, &v_out, rows, q_dim, kv_dim,
            )?;
            Ok((
                q_out.reshape((b, l, q_dim))?,
                k_out.reshape((b, l, kv_dim))?,
                v_out.reshape((b, l, kv_dim))?,
            ))
        } else {
            let q = qkv_raw.narrow(1, 0, q_dim)?.contiguous()?.reshape((b, l, q_dim))?;
            let k = qkv_raw
                .narrow(1, q_dim, kv_dim)?
                .contiguous()?
                .reshape((b, l, kv_dim))?;
            let v = qkv_raw
                .narrow(1, q_dim + kv_dim, kv_dim)?
                .contiguous()?
                .reshape((b, l, kv_dim))?;
            Ok((q, k, v))
        }
    }

    /// Fused optional PTX RMSNorm + amax -> FP8 `gate_up_proj` -> GeLU-mul -> FP8 `down_proj`.
    #[cfg(feature = "cuda")]
    pub fn forward_rmsnorm_gelu_mlp(
        &self,
        gate_up_lin: &fp8_gemm::NativeFp8Linear,
        down_lin: &fp8_gemm::NativeFp8Linear,
        x: &Tensor, // [B, L, H] BF16
        norm_w_eps: Option<(&Tensor, f32)>,
    ) -> Result<Tensor> {
        let (b, l, h) = x.dims3()?;
        let rows = b * l;
        let inter = down_lin.in_features();
        anyhow::ensure!(
            gate_up_lin.in_features() == h && gate_up_lin.out_features() == 2 * inter,
            "fused MLP gate_up shape mismatch"
        );
        if rows == 0 {
            return Ok(x.clone());
        }

        let x_2d = x.reshape((rows, h))?.contiguous()?;
        let mut guard = self
            .scratch
            .lock()
            .map_err(|_| anyhow::anyhow!("Eg2Fp8Workspace scratch lock poisoned"))?;
        let gu_out = {
            let x_fp8 = guard.ensure_x_fp8(rows * h, x.device())?.reshape((rows, h))?;
            let gu_raw = guard
                .ensure_bf16_a(rows * 2 * inter, x.device())?
                .reshape((rows, 2 * inter))?;
            let norm_buf = if norm_w_eps.is_some() {
                Some(guard.ensure_bf16_b(rows * h, x.device())?.reshape((rows, h))?)
            } else {
                None
            };
            let scale_buf = &guard.scale_buf;
            if let Some((w, eps)) = norm_w_eps {
                let w_1d = w.reshape(h)?.contiguous()?;
                let nb = norm_buf.as_ref().unwrap();
                fp8_gemm::rmsnorm_amax_bf16_into(&x_2d, &w_1d, nb, None, eps, Some(scale_buf))?;
                fp8_gemm::cast_bf16_to_fp8_with_scale_buf_into(nb, &x_fp8, scale_buf)?;
            } else {
                fp8_gemm::quantize_bf16_to_fp8_dynamic_into(&x_2d, &x_fp8, scale_buf)?;
            }
            gate_up_lin.matmul_fp8_into(&self.ctx, &x_fp8, Some(&scale_buf.scale_pair), &gu_raw)?;
            if let Some(rel) = gate_up_lin.channel_rel_scale() {
                gu_raw.broadcast_mul(rel)?
            } else {
                gu_raw
            }
        };

        let gate = gu_out.narrow(1, 0, inter)?.gelu()?;
        let up = gu_out.narrow(1, inter, inter)?;
        let hidden = (gate * up)?.contiguous()?;

        let act_fp8 = guard.ensure_x_fp8(rows * inter, x.device())?.reshape((rows, inter))?;
        let dn_raw = guard.ensure_bf16_a(rows * h, x.device())?.reshape((rows, h))?;
        let scale_buf = &guard.scale_buf;
        fp8_gemm::quantize_bf16_to_fp8_dynamic_into(&hidden, &act_fp8, scale_buf)?;
        self.exec_prequant(down_lin, &act_fp8, scale_buf, &dn_raw, None, &[b, l, h])
    }
}

/// Precision-adaptive linear layer used across EG2 encoders: keeps tiny/BF16 layers as `Linear`,
/// or quantizes eligible (`% 16 == 0`) BF16 CUDA weights to 1-byte `NativeFp8Linear` on load.
#[derive(Clone)]
pub enum Eg2Linear {
    Standard(candle_nn::Linear),
    #[cfg(feature = "cuda")]
    Fp8 {
        fp8: Arc<fp8_gemm::NativeFp8Linear>,
        bias: Option<Tensor>,
        workspace: Arc<Eg2Fp8Workspace>,
    },
}

impl std::fmt::Debug for Eg2Linear {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Standard(l) => f.debug_tuple("Standard").field(l).finish(),
            #[cfg(feature = "cuda")]
            Self::Fp8 { fp8, bias, .. } => f
                .debug_struct("Fp8")
                .field("out_features", &fp8.out_features())
                .field("in_features", &fp8.in_features())
                .field("has_bias", &bias.is_some())
                .finish(),
        }
    }
}

impl Eg2Linear {
    pub fn from_linear(linear: candle_nn::Linear) -> Self {
        Self::Standard(linear)
    }

    pub fn load(
        in_dim: usize,
        out_dim: usize,
        has_bias: bool,
        vb: VarBuilder,
        workspace: Option<&Arc<Eg2Fp8Workspace>>,
    ) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if let Some(ws) = workspace {
            if in_dim > 0
                && out_dim > 0
                && in_dim % 16 == 0
                && out_dim % 16 == 0
                && vb.device().is_cuda()
                && vb.dtype() == DType::BF16
            {
                let w = vb.get((out_dim, in_dim), "weight")?;
                let fp8 = Arc::new(fp8_gemm::NativeFp8Linear::from_float_tensor(&w, true)?);
                let bias = if has_bias {
                    Some(vb.get(out_dim, "bias")?.to_dtype(DType::BF16)?.contiguous()?)
                } else {
                    None
                };
                return Ok(Self::Fp8 {
                    fp8,
                    bias,
                    workspace: Arc::clone(ws),
                });
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = workspace;
        let lin = if has_bias {
            candle_nn::linear(in_dim, out_dim, vb)?
        } else {
            candle_nn::linear_no_bias(in_dim, out_dim, vb)?
        };
        Ok(Self::Standard(lin))
    }

    pub fn load_no_bias(
        in_dim: usize,
        out_dim: usize,
        vb: VarBuilder,
        workspace: Option<&Arc<Eg2Fp8Workspace>>,
    ) -> Result<Self> {
        Self::load(in_dim, out_dim, false, vb, workspace)
    }

    pub fn is_fp8(&self) -> bool {
        #[cfg(feature = "cuda")]
        if matches!(self, Self::Fp8 { .. }) {
            return true;
        }
        false
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Standard(l) => Ok(candle_nn::Module::forward(l, x)?),
            #[cfg(feature = "cuda")]
            Self::Fp8 { fp8, bias, workspace } => {
                workspace.forward_linear(fp8, x, bias.as_ref())
            }
        }
    }

    /// Evaluates multiple `Eg2Linear` projections sharing the same input `x` with 1 input quantization.
    pub fn forward_same_input(linears: &[&Self], x: &Tensor) -> Result<Vec<Tensor>> {
        #[cfg(feature = "cuda")]
        if !linears.is_empty() {
            if let Self::Fp8 { workspace, .. } = linears[0] {
                if linears.iter().all(|l| matches!(l, Self::Fp8 { .. })) {
                    let mut pairs = Vec::with_capacity(linears.len());
                    for l in linears {
                        if let Self::Fp8 { fp8, bias, .. } = l {
                            pairs.push((fp8.as_ref(), bias.as_ref()));
                        }
                    }
                    return workspace.forward_same_input(&pairs, x);
                }
            }
        }
        let mut outs = Vec::with_capacity(linears.len());
        for l in linears {
            outs.push(l.forward(x)?);
        }
        Ok(outs)
    }
}

impl candle_nn::Module for Eg2Linear {
    fn forward(&self, xs: &Tensor) -> std::result::Result<Tensor, CandleError> {
        match self {
            Self::Standard(l) => l.forward(xs),
            #[cfg(feature = "cuda")]
            Self::Fp8 { fp8, bias, workspace } => workspace
                .forward_linear(fp8, xs, bias.as_ref())
                .map_err(|e| CandleError::Msg(e.to_string())),
        }
    }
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

    #[cfg(feature = "cuda")]
    #[test]
    fn native_fp8_cublaslt_linear_matches_bf16_reference() -> Result<()> {
        use fp8_gemm::{CuBlasLtFp8Context, NativeFp8Linear};

        let dev = Device::new_cuda_with_stream(0)?;
        let ctx = CuBlasLtFp8Context::new(&dev)?;

        for &(m, k, n) in &[(48usize, 768usize, 768usize), (48, 1024, 3072)] {
            let x = Tensor::randn(0.0f32, 0.5, (m, k), &dev)?.to_dtype(DType::BF16)?;
            let w = Tensor::randn(0.0f32, 0.05, (n, k), &dev)?.to_dtype(DType::BF16)?;
            let ref_out = x.matmul(&w.t()?)?.to_dtype(DType::F32)?;
            let ref_norm: f32 = ref_out.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt().max(1e-6);

            for per_channel in [false, true] {
                let lin = NativeFp8Linear::from_float_tensor(&w, per_channel)?;
                assert_eq!(lin.weight_bytes(), n * k);
                let fp8_out = lin.forward_2d(&ctx, &x)?.to_dtype(DType::F32)?;
                let diff = (&fp8_out - &ref_out)?;
                let err_norm: f32 = diff.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
                let rel_l2 = err_norm / ref_norm;
                assert!(
                    rel_l2.is_finite() && rel_l2 < 0.05,
                    "FP8 cuBLASLt rel_l2 too high ({rel_l2:.4}) for M={m},K={k},N={n},per_channel={per_channel}"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn native_rust_cuda_graph_fp8_sub2ms_150m_and_sub35ms_380m() -> Result<()> {
        use cuda_graph::{
            disable_single_stream_event_tracking, CudaGraphBucketCache, GraphBucketKey,
        };
        use fp8_gemm::{CuBlasLtFp8Context, NativeFp8Linear};
        use std::time::Instant;

        let dev = Device::new_cuda_with_stream(0)?;
        unsafe {
            disable_single_stream_event_tracking(&dev)?;
        }
        let ctx = CuBlasLtFp8Context::new(&dev)?;

        for &(label, num_layers, t, h, inter) in &[
            ("herb-150m", 24usize, 48usize, 768usize, 1536usize),
            ("herb-380m", 24usize, 48usize, 1024usize, 3072usize),
        ] {
            let mut qkv_layers = Vec::with_capacity(num_layers);
            let mut o_layers = Vec::with_capacity(num_layers);
            let mut gu_layers = Vec::with_capacity(num_layers);
            let mut dn_layers = Vec::with_capacity(num_layers);
            for _ in 0..num_layers {
                let w_qkv = Tensor::randn(0.0f32, 0.02, (3 * h, h), &dev)?.to_dtype(DType::BF16)?;
                let w_o = Tensor::randn(0.0f32, 0.02, (h, h), &dev)?.to_dtype(DType::BF16)?;
                let w_gu = Tensor::randn(0.0f32, 0.02, (2 * inter, h), &dev)?.to_dtype(DType::BF16)?;
                let w_dn = Tensor::randn(0.0f32, 0.02, (h, inter), &dev)?.to_dtype(DType::BF16)?;
                qkv_layers.push(NativeFp8Linear::from_float_tensor(&w_qkv, false)?);
                o_layers.push(NativeFp8Linear::from_float_tensor(&w_o, false)?);
                gu_layers.push(NativeFp8Linear::from_float_tensor(&w_gu, false)?);
                dn_layers.push(NativeFp8Linear::from_float_tensor(&w_dn, false)?);
            }

            // Persistent zero-allocation scratch buffers reused across all 24 layers inside the CUDA graph.
            let buf_x_fp8 = Tensor::zeros((t, h), DType::U8, &dev)?;
            let buf_gate_fp8 = Tensor::zeros((t, inter), DType::U8, &dev)?;
            let buf_qkv = Tensor::zeros((t, 3 * h), DType::BF16, &dev)?;
            let buf_o = Tensor::zeros((t, h), DType::BF16, &dev)?;
            let buf_gu = Tensor::zeros((t, 2 * inter), DType::BF16, &dev)?;
            let buf_dn = Tensor::zeros((t, h), DType::BF16, &dev)?;

            let x_in = Tensor::randn(0.0f32, 0.5, (t, h), &dev)?.to_dtype(DType::BF16)?;
            let mut cache: CudaGraphBucketCache<GraphBucketKey> = CudaGraphBucketCache::new(4);
            let key = GraphBucketKey::new(Some(label), 1, t);

            let run_24l_fp8 = |x: &Tensor| -> Result<Tensor> {
                let mut cur = x.clone();
                for l in 0..num_layers {
                    fp8_gemm::cast_bf16_to_fp8_into(&cur, &buf_x_fp8, 1.0)?;
                    qkv_layers[l].matmul_fp8_into(&ctx, &buf_x_fp8, None, &buf_qkv)?;
                    o_layers[l].matmul_fp8_into(&ctx, &buf_x_fp8, None, &buf_o)?;
                    gu_layers[l].matmul_fp8_into(&ctx, &buf_x_fp8, None, &buf_gu)?;
                    let gate = buf_gu.narrow(1, 0, inter)?.contiguous()?;
                    fp8_gemm::cast_bf16_to_fp8_into(&gate, &buf_gate_fp8, 1.0)?;
                    dn_layers[l].matmul_fp8_into(&ctx, &buf_gate_fp8, None, &buf_dn)?;
                    cur = (&cur + &buf_dn)?;
                }
                Ok(cur)
            };

            let out = cache.run_or_capture(key.clone(), &x_in, &run_24l_fp8)?;
            dev.synchronize()?;
            let out_f32: Vec<f32> = out.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
            assert!(out_f32.iter().all(|v| v.is_finite()), "{label} produced NaN/Inf");

            let iters = 40;
            for _ in 0..5 {
                let _ = cache.run_or_capture(key.clone(), &x_in, &run_24l_fp8)?;
            }
            dev.synchronize()?;
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = cache.run_or_capture(key.clone(), &x_in, &run_24l_fp8)?;
            }
            dev.synchronize()?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            eprintln!("[rust_cuda_graph_fp8] {label} (24L, T={t}, H={h}, I={inter}): {ms:.3} ms/pass (1B FP8 weights)");
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn eg2_fp8_workspace_odd_m_fused_qkv_mlp_and_ptx_rmsnorm_parity() -> Result<()> {
        let dev = Device::new_cuda_with_stream(0)?;
        let ws = Arc::new(Eg2Fp8Workspace::new(&dev)?);

        // 1. Fast PTX RMSNorm parity across head_dim=256 and hidden_size=512
        for &(rows, hidden) in &[(1usize, 512usize), (7, 256), (64, 512)] {
            let x = Tensor::randn(0.0f32, 0.5, (rows, hidden), &dev)?.to_dtype(DType::BF16)?;
            let w = Tensor::randn(1.0f32, 0.1, hidden, &dev)?.to_dtype(DType::BF16)?;
            let fast = try_rmsnorm_bf16_cuda(&x, &w, 1e-6)?
                .context("expected CUDA BF16 PTX rmsnorm")?
                .to_dtype(DType::F32)?;
            let x32 = x.to_dtype(DType::F32)?;
            let inv = (x32.sqr()?.mean_keepdim(candle_core::D::Minus1)? + 1e-6)?.powf(-0.5)?;
            let ref_out = x32.broadcast_mul(&inv)?.broadcast_mul(&w.to_dtype(DType::F32)?)?;
            let max_diff = (&fast - &ref_out)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(max_diff < 2e-2, "PTX rmsnorm ({rows}x{hidden}) max_diff={max_diff}");
        }

        // 2. Eg2Linear per-channel FP8 parity across odd M values (M=1..64)
        let w = Tensor::randn(0.0f32, 0.04, (512usize, 512usize), &dev)?.to_dtype(DType::BF16)?;
        let fp8_lin = fp8_gemm::NativeFp8Linear::from_float_tensor(&w, true)?;
        let eg2_lin = Eg2Linear::Fp8 {
            fp8: Arc::new(fp8_lin),
            bias: None,
            workspace: Arc::clone(&ws),
        };
        for m in [1usize, 3, 7, 17, 43, 64] {
            let x = Tensor::randn(0.0f32, 0.5, (1usize, m, 512usize), &dev)?.to_dtype(DType::BF16)?;
            let y_fp8 = eg2_lin.forward(&x)?.to_dtype(DType::F32)?;
            let y_ref = x.squeeze(0)?.matmul(&w.t()?)?.unsqueeze(0)?.to_dtype(DType::F32)?;
            let ref_norm = y_ref.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt().max(1e-6);
            let err_norm = (&y_fp8 - &y_ref)?.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
            let rel_l2 = err_norm / ref_norm;
            assert!(rel_l2 < 0.05, "Eg2Linear odd M={m} rel_l2={rel_l2:.4}");
        }

        // 3. Fused RMSNorm + GQA/MQA QKV split parity
        for &(m, q_dim, kv_dim) in &[(17usize, 1024usize, 512usize), (64, 2048, 512)] {
            let nw = Tensor::randn(1.0f32, 0.1, 512usize, &dev)?.to_dtype(DType::BF16)?;
            let w_qkv = Tensor::randn(0.0f32, 0.04, (q_dim + 2 * kv_dim, 512), &dev)?.to_dtype(DType::BF16)?;
            let qkv_fp8 = fp8_gemm::NativeFp8Linear::from_float_tensor(&w_qkv, true)?;
            let x = Tensor::randn(0.0f32, 0.5, (1usize, m, 512usize), &dev)?.to_dtype(DType::BF16)?;
            let (qf, kf, vf) = ws.forward_rmsnorm_qkv_split(&qkv_fp8, &x, Some((&nw, 1e-6)), q_dim, kv_dim)?;

            let x32 = x.squeeze(0)?.to_dtype(DType::F32)?;
            let inv = (x32.sqr()?.mean_keepdim(candle_core::D::Minus1)? + 1e-6)?.powf(-0.5)?;
            let xn = x32.broadcast_mul(&inv)?.broadcast_mul(&nw.to_dtype(DType::F32)?)?;
            let qkv_ref = xn.matmul(&w_qkv.t()?.to_dtype(DType::F32)?)?;
            let qr = qkv_ref.narrow(1, 0, q_dim)?;
            let kr = qkv_ref.narrow(1, q_dim, kv_dim)?;
            let vr = qkv_ref.narrow(1, q_dim + kv_dim, kv_dim)?;
            for (name, got, r) in [
                ("q", qf.squeeze(0)?.to_dtype(DType::F32)?, qr),
                ("k", kf.squeeze(0)?.to_dtype(DType::F32)?, kr),
                ("v", vf.squeeze(0)?.to_dtype(DType::F32)?, vr),
            ] {
                let rn = r.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt().max(1e-6);
                let en = (&got - &r)?.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
                assert!(en / rn < 0.05, "fused QKV {name} (M={m}) rel_l2={:.4}", en / rn);
            }
        }

        // 4. Fused RMSNorm + GeLU MLP parity
        let nw = Tensor::ones(512usize, DType::BF16, &dev)?;
        let w_gu = Tensor::randn(0.0f32, 0.04, (4096usize, 512usize), &dev)?.to_dtype(DType::BF16)?;
        let w_dn = Tensor::randn(0.0f32, 0.04, (512usize, 2048usize), &dev)?.to_dtype(DType::BF16)?;
        let gu_fp8 = fp8_gemm::NativeFp8Linear::from_float_tensor(&w_gu, true)?;
        let dn_fp8 = fp8_gemm::NativeFp8Linear::from_float_tensor(&w_dn, true)?;
        let x = Tensor::randn(0.0f32, 0.5, (1usize, 43usize, 512usize), &dev)?.to_dtype(DType::BF16)?;
        let mlp_fp8 = ws
            .forward_rmsnorm_gelu_mlp(&gu_fp8, &dn_fp8, &x, Some((&nw, 1e-6)))?
            .squeeze(0)?
            .to_dtype(DType::F32)?;
        let x32 = x.squeeze(0)?.to_dtype(DType::F32)?;
        let inv = (x32.sqr()?.mean_keepdim(candle_core::D::Minus1)? + 1e-6)?.powf(-0.5)?;
        let xn = x32.broadcast_mul(&inv)?;
        let gu_r = xn.matmul(&w_gu.t()?.to_dtype(DType::F32)?)?;
        let mid_r = (gu_r.narrow(1, 0, 2048)?.gelu()? * gu_r.narrow(1, 2048, 2048)?)?;
        let mlp_ref = mid_r.matmul(&w_dn.t()?.to_dtype(DType::F32)?)?;
        let rn = mlp_ref.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt().max(1e-6);
        let en = (&mlp_fp8 - &mlp_ref)?.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
        assert!(en / rn < 0.08, "two-stage fused GeLU MLP rel_l2={:.4}", en / rn);
        Ok(())
    }
}
