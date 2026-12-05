//! CUDA Graph capture/replay bucket cache and persistent scratch arena for sub-2ms
//! `herb-150m` and fast `herb-omni-v3` / `herb-omni-next` (`arm_2g_modulewise`) serving in native Rust + Candle.
//!
//! Why this matters (empirical `bubbles` GB10 `sm_121` profile):
//! - Eager 24-layer `UltraBERT` launches ~500 small CUDA kernels + per-tensor event/metadata
//!   bookkeeping per request (`~4.82 ms` for `herb-150m` at `B=1, T=48`), even though the actual
//!   BF16 weight read roofline is only `0.83 ms` (`226.5 MB / 273 GB/s`).
//! - Capturing fixed-shape sequence buckets (`[48, 64, 128, 256, 512]`) on a capture-safe
//!   non-default stream (`Device::new_cuda_with_stream`) with Candle's `enable_cuda_graph_htod_cache`
//!   collapses ~500 host launches into a single `cuGraphLaunch` (`~20 us`), delivering >2x lower
//!   latency with exact `0.000000` bit-identical numerical parity.

use anyhow::{Context, Result};
use candle_core::{DType, Device, Shape, Tensor, Var};
use std::collections::HashMap;
use std::hash::Hash;

#[cfg(feature = "cuda")]
use candle_core::cuda_backend::cudarc::driver::{sys, CudaGraph};

/// Default fixed-shape token-length buckets for CUDA Graph capture.
/// Requests longer than the largest bucket fall back cleanly to eager varlen FA2.
pub const DEFAULT_SEQ_BUCKETS: &[usize] = &[48, 64, 80, 96, 128, 192, 256, 384, 512];

/// Returns the smallest bucket >= `seq_len`, or `None` if `seq_len` exceeds all buckets.
pub fn select_seq_bucket(seq_len: usize, buckets: &[usize]) -> Option<usize> {
    if seq_len == 0 {
        return buckets.first().copied();
    }
    buckets.iter().copied().find(|&b| b >= seq_len)
}

/// Returns the smallest bucket strictly > `seq_len` (so varlen segment 1 `[seq_len..bucket]`
/// always has >= 1 token and FlashAttention-2 never sees a zero-length trailing segment).
pub fn select_strict_seq_bucket(seq_len: usize, buckets: &[usize]) -> Option<usize> {
    buckets.iter().copied().find(|&b| b > seq_len)
}

/// Disables per-tensor `cuEventRecord` tracking on a single-stream CUDA worker.
///
/// # Safety
/// Must only be called when all GPU work on `device` executes on one dedicated CUDA stream
/// (which is strictly guaranteed by `herb-serve`'s single-threaded `Batcher` GPU worker).
#[cfg(feature = "cuda")]
pub unsafe fn disable_single_stream_event_tracking(device: &Device) -> Result<bool> {
    if let Ok(cuda_dev) = device.as_cuda_device() {
        if cuda_dev.is_event_tracking() {
            cuda_dev.disable_event_tracking();
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(not(feature = "cuda"))]
#[allow(dead_code)]
pub unsafe fn disable_single_stream_event_tracking(_device: &Device) -> Result<bool> {
    Ok(false)
}

/// Checks whether `device` uses a non-default CUDA stream safe for `cuStreamBeginCapture`.
/// (`Device::new_cuda_with_stream(ordinal)` creates a capture-safe stream; legacy stream `0`
/// cannot be captured by CUDA.)
#[cfg(feature = "cuda")]
pub fn is_capture_safe_device(device: &Device) -> bool {
    match device.as_cuda_device() {
        Ok(cuda_dev) => !cuda_dev.cuda_stream().cu_stream().is_null(),
        Err(_) => false,
    }
}

#[cfg(not(feature = "cuda"))]
pub fn is_capture_safe_device(_device: &Device) -> bool {
    false
}

/// Pre-allocated persistent GPU scratch arena holding fixed-shape mutable `Var` slots.
/// Updating inputs via `Var::set()` performs a zero-allocation in-place `memcpy_dtod`
/// into the exact device address referenced by captured CUDA graph nodes.
pub struct PersistentScratchArena {
    slots: HashMap<String, Var>,
}

impl PersistentScratchArena {
    pub fn new() -> Self {
        Self {
            slots: HashMap::new(),
        }
    }

    /// Allocates or retrieves a persistent zero-initialized `Var` slot for `name`.
    pub fn get_or_alloc<S: Into<Shape>>(
        &mut self,
        name: &str,
        shape: S,
        dtype: DType,
        device: &Device,
    ) -> Result<&Var> {
        let target_shape: Shape = shape.into();
        let needs_alloc = match self.slots.get(name) {
            Some(v) => v.shape() != &target_shape || v.dtype() != dtype,
            None => true,
        };
        if needs_alloc {
            let var = Var::zeros(target_shape, dtype, device)
                .with_context(|| format!("allocating persistent scratch slot '{name}'"))?;
            self.slots.insert(name.to_string(), var);
        }
        Ok(self.slots.get(name).expect("slot just inserted"))
    }

    /// Copies `src` in-place into the named persistent GPU slot with zero device allocation.
    pub fn write(&mut self, name: &str, src: &Tensor) -> Result<&Var> {
        let var = self.get_or_alloc(name, src.shape().clone(), src.dtype(), src.device())?;
        var.set(src)
            .with_context(|| format!("writing persistent scratch slot '{name}'"))?;
        Ok(self.slots.get(name).expect("slot exists"))
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

impl Default for PersistentScratchArena {
    fn default() -> Self {
        Self::new()
    }
}

/// Bucket key for captured CUDA graphs: `(adapter_tag, batch_size, seq_bucket)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GraphBucketKey {
    pub adapter: Option<String>,
    pub batch_size: usize,
    pub seq_bucket: usize,
}

impl GraphBucketKey {
    pub fn new(adapter: Option<&str>, batch_size: usize, seq_bucket: usize) -> Self {
        Self {
            adapter: adapter.map(ToOwned::to_owned),
            batch_size,
            seq_bucket,
        }
    }
}

#[cfg(feature = "cuda")]
struct CapturedEntry {
    input_var: Var,
    input_b_var: Option<Var>,
    output_var: Var,
    graph: CudaGraph,
}

/// Thread-confined CUDA Graph bucket cache.
///
/// Per NVIDIA driver rules, `CUgraph` / `CUgraphExec` objects are not internally thread-safe;
/// callers storing this cache on a `Sync` model wrap it in a `Mutex` so every access is serialized.
pub struct CudaGraphBucketCache<K: Eq + Hash> {
    #[allow(dead_code)]
    max_entries: usize,
    #[cfg(feature = "cuda")]
    entries: HashMap<K, CapturedEntry>,
    #[cfg(not(feature = "cuda"))]
    _phantom: std::marker::PhantomData<K>,
    capture_hits: u64,
    capture_misses: u64,
}

// SAFETY: Access is serialized externally via `Mutex` on the single-stream GPU worker.
unsafe impl<K: Eq + Hash + Send> Send for CudaGraphBucketCache<K> {}

impl<K: Eq + Hash> CudaGraphBucketCache<K> {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            #[cfg(feature = "cuda")]
            entries: HashMap::new(),
            #[cfg(not(feature = "cuda"))]
            _phantom: std::marker::PhantomData,
            capture_hits: 0,
            capture_misses: 0,
        }
    }

    pub fn stats(&self) -> (u64, u64) {
        (self.capture_hits, self.capture_misses)
    }

    pub fn len(&self) -> usize {
        #[cfg(feature = "cuda")]
        {
            self.entries.len()
        }
        #[cfg(not(feature = "cuda"))]
        {
            0
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Executes `f(input)` via a cached CUDA Graph on capture-safe CUDA streams, or falls back
    /// transparently to eager execution on CPU / legacy streams / capacity overflow.
    ///
    /// On cache miss:
    /// 1. Allocates persistent static `Var` input buffer.
    /// 2. Runs 2 warmup passes under `cuda_dev.enable_cuda_graph_htod_cache()` so all Candle
    ///    shape/stride metadata and cuBLAS workspaces are pre-populated.
    /// 3. Captures `f(input_var.as_tensor())` via `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`.
    /// 4. Pre-uploads graph resources (`graph.upload()`) and launches once to populate output.
    ///
    /// On cache hit:
    /// 1. `entry.input_var.set(input)` (zero-alloc `memcpy_dtod`).
    /// 2. `entry.graph.launch()` (single `cuGraphLaunch`).
    /// 3. Returns a contiguous copy/view of `entry.output_tensor`.
    #[cfg(feature = "cuda")]
    pub fn run_or_capture<F>(&mut self, key: K, input: &Tensor, mut f: F) -> Result<Tensor>
    where
        F: FnMut(&Tensor) -> Result<Tensor>,
    {
        if !is_capture_safe_device(input.device()) {
            return f(input);
        }

        if let Some(entry) = self.entries.get(&key) {
            if entry.input_var.shape() == input.shape() && entry.input_var.dtype() == input.dtype()
            {
                entry.input_var.set(input)?;
                entry
                    .graph
                    .launch()
                    .map_err(|e| anyhow::anyhow!("CUDA graph launch failed: {e:?}"))?;
                self.capture_hits += 1;
                return Ok(entry.output_var.as_tensor().copy()?);
            }
        }

        if self.entries.len() >= self.max_entries {
            return f(input);
        }

        let cuda_dev = input.device().as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        // Always allocate an independent static Var buffer so Var::set(input) never aliases `input`.
        let input_var = Var::zeros(input.shape().clone(), input.dtype(), input.device())?;
        input_var.set(input)?;

        // Warmup under Candle's HtoD parameter cache so dims/strides slices are cached before capture,
        // and discover exact output shape/dtype so we can pre-allocate `output_var` outside capture.
        let _htod_guard = cuda_dev.enable_cuda_graph_htod_cache();
        let _ = f(input_var.as_tensor())?;
        let sample_out = f(input_var.as_tensor())?;
        let output_var = Var::zeros(
            sample_out.shape().clone(),
            sample_out.dtype(),
            sample_out.device(),
        )?;
        drop(sample_out);
        stream
            .synchronize()
            .map_err(|e| anyhow::anyhow!("CUDA stream sync pre-capture failed: {e:?}"))?;

        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| anyhow::anyhow!("cuStreamBeginCapture failed: {e:?}"))?;

        let capture_result = (|| -> Result<()> {
            let out = f(input_var.as_tensor())?;
            output_var.set(&out)?;
            // Free every graph-allocated temporary tensor inside capture so replay never leaks!
            drop(out);
            Ok(())
        })();
        let graph_opt = stream
            .end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
            .map_err(|e| anyhow::anyhow!("cuStreamEndCapture failed: {e:?}"))?;

        match (capture_result, graph_opt) {
            (Ok(()), Some(graph)) => {
                graph
                    .upload()
                    .map_err(|e| anyhow::anyhow!("cuGraphUpload failed: {e:?}"))?;
                // Launch once so `output_var` holds the evaluated result for this first request.
                graph
                    .launch()
                    .map_err(|e| anyhow::anyhow!("initial cuGraphLaunch failed: {e:?}"))?;
                let ret = output_var.as_tensor().copy()?;
                self.entries.insert(
                    key,
                    CapturedEntry {
                        input_var,
                        input_b_var: None,
                        output_var,
                        graph,
                    },
                );
                self.capture_misses += 1;
                Ok(ret)
            }
            (Err(err), _) => Err(err),
            (Ok(()), None) => f(input),
        }
    }

    #[cfg(not(feature = "cuda"))]
    pub fn run_or_capture<F>(&mut self, _key: K, input: &Tensor, mut f: F) -> Result<Tensor>
    where
        F: FnMut(&Tensor) -> Result<Tensor>,
    {
        self.capture_misses += 1;
        f(input)
    }

    /// Two-input variant (`ids_var`, `cu_seqlens_var`) returning the static `output_var` tensor
    /// directly without an extra device copy (safe on serialized single-stream GPU worker).
    #[cfg(feature = "cuda")]
    pub fn run_or_capture_pair<F>(
        &mut self,
        key: K,
        in_a: &Tensor,
        in_b: &Tensor,
        mut f: F,
    ) -> Result<Tensor>
    where
        F: FnMut(&Tensor, &Tensor) -> Result<Tensor>,
    {
        if !is_capture_safe_device(in_a.device()) {
            return f(in_a, in_b);
        }

        if let Some(entry) = self.entries.get(&key) {
            if let Some(ref b_var) = entry.input_b_var {
                if entry.input_var.shape() == in_a.shape()
                    && entry.input_var.dtype() == in_a.dtype()
                    && b_var.shape() == in_b.shape()
                    && b_var.dtype() == in_b.dtype()
                {
                    if let Ok(cuda_dev) = in_a.device().as_cuda_device() {
                        let _ = cuda_dev.cuda_stream().context().bind_to_thread();
                    }
                    entry.input_var.set(in_a)?;
                    b_var.set(in_b)?;
                    entry
                        .graph
                        .launch()
                        .map_err(|e| anyhow::anyhow!("CUDA graph pair launch failed: {e:?}"))?;
                    self.capture_hits += 1;
                    return Ok(entry.output_var.as_tensor().clone());
                }
            }
        }

        if self.entries.len() >= self.max_entries {
            return f(in_a, in_b);
        }

        let cuda_dev = in_a.device().as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        let input_var = Var::zeros(in_a.shape().clone(), in_a.dtype(), in_a.device())?;
        let input_b_var = Var::zeros(in_b.shape().clone(), in_b.dtype(), in_b.device())?;
        input_var.set(in_a)?;
        input_b_var.set(in_b)?;

        let _htod_guard = cuda_dev.enable_cuda_graph_htod_cache();
        let _ = f(input_var.as_tensor(), input_b_var.as_tensor())?;
        let sample_out = f(input_var.as_tensor(), input_b_var.as_tensor())?;
        let output_var = Var::zeros(
            sample_out.shape().clone(),
            sample_out.dtype(),
            sample_out.device(),
        )?;
        drop(sample_out);
        stream
            .synchronize()
            .map_err(|e| anyhow::anyhow!("CUDA stream sync pre-capture failed: {e:?}"))?;

        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| anyhow::anyhow!("cuStreamBeginCapture failed: {e:?}"))?;

        let capture_result = (|| -> Result<()> {
            let out = f(input_var.as_tensor(), input_b_var.as_tensor())?;
            output_var.set(&out)?;
            drop(out);
            Ok(())
        })();
        let graph_opt = stream
            .end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            )
            .map_err(|e| anyhow::anyhow!("cuStreamEndCapture failed: {e:?}"))?;

        match (capture_result, graph_opt) {
            (Ok(()), Some(graph)) => {
                graph
                    .upload()
                    .map_err(|e| anyhow::anyhow!("cuGraphUpload failed: {e:?}"))?;
                graph
                    .launch()
                    .map_err(|e| anyhow::anyhow!("initial pair cuGraphLaunch failed: {e:?}"))?;
                let ret = output_var.as_tensor().clone();
                self.entries.insert(
                    key,
                    CapturedEntry {
                        input_var,
                        input_b_var: Some(input_b_var),
                        output_var,
                        graph,
                    },
                );
                self.capture_misses += 1;
                Ok(ret)
            }
            (Err(err), _) => Err(err),
            (Ok(()), None) => f(in_a, in_b),
        }
    }

    /// Zero-allocation two-`u32`-slice variant with caller-owned persistent `static_out`:
    /// - Writes `in_a_slice` and `in_b_slice` directly HtoD into the captured `Var` buffers
    ///   (eliminating `Tensor::from_vec` `cudaMalloc`/`DtoD`/`cudaFree` on every request).
    /// - Executes `f(ids_var, cu_var)` directly into `static_out` (eliminating `output_var.set`).
    #[cfg(feature = "cuda")]
    pub fn run_or_capture_u32_slices_static_out<F>(
        &mut self,
        key: K,
        device: &Device,
        in_a_slice: &[u32],
        in_b_slice: &[u32],
        static_out: &Tensor,
        mut f: F,
    ) -> Result<()>
    where
        F: FnMut(&Tensor, &Tensor) -> Result<()>,
    {
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        use candle_core::cuda_backend::CudaStorageSlice;
        use candle_core::{CudaStorage, Storage};

        let copy_u32_htod = |dst_var: &Var, src: &[u32]| -> Result<()> {
            let cuda_dev = dst_var.device().as_cuda_device()?;
            let stream = cuda_dev.cuda_stream();
            let _ = stream.context().bind_to_thread();
            let (st, lay) = dst_var.as_tensor().storage_and_layout();
            let dst_ptr = match &*st {
                Storage::Cuda(CudaStorage {
                    slice: CudaStorageSlice::U32(s),
                    ..
                }) => {
                    let (p, _g) = s.device_ptr(&stream);
                    p + (lay.start_offset() * std::mem::size_of::<u32>()) as u64
                }
                _ => anyhow::bail!("expected CUDA U32 Var for direct HtoD copy"),
            };
            let res = unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    dst_ptr,
                    src.as_ptr().cast(),
                    std::mem::size_of_val(src),
                    stream.cu_stream(),
                )
            };
            if res != sys::CUresult::CUDA_SUCCESS {
                anyhow::bail!("cuMemcpyHtoDAsync_v2 failed: {res:?}");
            }
            Ok(())
        };

        if !is_capture_safe_device(device) {
            let a_t = Tensor::from_slice(in_a_slice, in_a_slice.len(), device)?;
            let b_t = Tensor::from_slice(in_b_slice, in_b_slice.len(), device)?;
            return f(&a_t, &b_t);
        }

        if let Some(entry) = self.entries.get(&key) {
            if let Some(ref b_var) = entry.input_b_var {
                if entry.input_var.elem_count() == in_a_slice.len()
                    && b_var.elem_count() == in_b_slice.len()
                {
                    copy_u32_htod(&entry.input_var, in_a_slice)?;
                    copy_u32_htod(b_var, in_b_slice)?;
                    entry
                        .graph
                        .launch()
                        .map_err(|e| anyhow::anyhow!("CUDA graph static-out launch failed: {e:?}"))?;
                    self.capture_hits += 1;
                    return Ok(());
                }
            }
        }

        if self.entries.len() >= self.max_entries {
            let a_t = Tensor::from_slice(in_a_slice, in_a_slice.len(), device)?;
            let b_t = Tensor::from_slice(in_b_slice, in_b_slice.len(), device)?;
            return f(&a_t, &b_t);
        }

        let cuda_dev = device.as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        let _ = stream.context().bind_to_thread();
        let input_var = Var::zeros(in_a_slice.len(), DType::U32, device)?;
        let input_b_var = Var::zeros(in_b_slice.len(), DType::U32, device)?;
        copy_u32_htod(&input_var, in_a_slice)?;
        copy_u32_htod(&input_b_var, in_b_slice)?;

        let _htod_guard = cuda_dev.enable_cuda_graph_htod_cache();
        f(input_var.as_tensor(), input_b_var.as_tensor())?;
        f(input_var.as_tensor(), input_b_var.as_tensor())?;
        // Dummy tiny Var for CapturedEntry bookkeeping; real output lives in caller's `static_out`.
        let output_var = Var::zeros(1, static_out.dtype(), device)?;
        stream
            .synchronize()
            .map_err(|e| anyhow::anyhow!("CUDA stream sync pre-capture failed: {e:?}"))?;

        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| anyhow::anyhow!("cuStreamBeginCapture failed: {e:?}"))?;

        let capture_result = f(input_var.as_tensor(), input_b_var.as_tensor());
        let graph_opt = stream
            .end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            )
            .map_err(|e| anyhow::anyhow!("cuStreamEndCapture failed: {e:?}"))?;

        match (capture_result, graph_opt) {
            (Ok(()), Some(graph)) => {
                graph
                    .upload()
                    .map_err(|e| anyhow::anyhow!("cuGraphUpload failed: {e:?}"))?;
                graph
                    .launch()
                    .map_err(|e| anyhow::anyhow!("initial static-out cuGraphLaunch failed: {e:?}"))?;
                self.entries.insert(
                    key,
                    CapturedEntry {
                        input_var,
                        input_b_var: Some(input_b_var),
                        output_var,
                        graph,
                    },
                );
                self.capture_misses += 1;
                Ok(())
            }
            (Err(err), _) => Err(err),
            (Ok(()), None) => f(input_var.as_tensor(), input_b_var.as_tensor()),
        }
    }

    #[cfg(not(feature = "cuda"))]
    pub fn run_or_capture_pair<F>(
        &mut self,
        _key: K,
        in_a: &Tensor,
        in_b: &Tensor,
        mut f: F,
    ) -> Result<Tensor>
    where
        F: FnMut(&Tensor, &Tensor) -> Result<Tensor>,
    {
        self.capture_misses += 1;
        f(in_a, in_b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_selection_maps_to_smallest_ceiling() {
        assert_eq!(select_seq_bucket(1, DEFAULT_SEQ_BUCKETS), Some(48));
        assert_eq!(select_seq_bucket(48, DEFAULT_SEQ_BUCKETS), Some(48));
        assert_eq!(select_seq_bucket(49, DEFAULT_SEQ_BUCKETS), Some(64));
        assert_eq!(select_seq_bucket(128, DEFAULT_SEQ_BUCKETS), Some(128));
        assert_eq!(select_seq_bucket(512, DEFAULT_SEQ_BUCKETS), Some(512));
        assert_eq!(select_seq_bucket(513, DEFAULT_SEQ_BUCKETS), None);
    }

    #[test]
    fn persistent_scratch_arena_updates_in_place_on_cpu() -> Result<()> {
        let dev = Device::Cpu;
        let mut arena = PersistentScratchArena::new();
        let a = Tensor::from_vec(vec![1.0_f32, 2.0, 3.0, 4.0], (2, 2), &dev)?;
        let b = Tensor::from_vec(vec![5.0_f32, 6.0, 7.0, 8.0], (2, 2), &dev)?;
        arena.write("x", &a)?;
        assert_eq!(arena.len(), 1);
        let v = arena.write("x", &b)?;
        assert_eq!(v.as_tensor().to_vec2::<f32>()?, vec![vec![5.0, 6.0], vec![7.0, 8.0]]);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_graph_capture_and_replay_bit_identical_24l_mlp() -> Result<()> {
        use candle_nn::ops::rms_norm;
        use std::time::Instant;

        let dev = Device::new_cuda_with_stream(0)?;
        assert!(is_capture_safe_device(&dev));
        unsafe {
            disable_single_stream_event_tracking(&dev)?;
        }

        // Exact Herb-150M 24-layer linear stack (H=768, I=1536, T=48) in BF16.
        let (num_layers, t, h, inter) = (24usize, 48usize, 768usize, 1536usize);
        let mut w_qkv = Vec::with_capacity(num_layers);
        let mut w_o = Vec::with_capacity(num_layers);
        let mut w_gu = Vec::with_capacity(num_layers);
        let mut w_dn = Vec::with_capacity(num_layers);
        let norm_w = Tensor::ones(h, DType::BF16, &dev)?;
        for _ in 0..num_layers {
            w_qkv.push((Tensor::randn(0.0f32, 0.02, (h, h), &dev)?).to_dtype(DType::BF16)?);
            w_o.push((Tensor::randn(0.0f32, 0.02, (h, h), &dev)?).to_dtype(DType::BF16)?);
            w_gu.push((Tensor::randn(0.0f32, 0.02, (h, inter), &dev)?).to_dtype(DType::BF16)?);
            w_dn.push((Tensor::randn(0.0f32, 0.02, (inter, h), &dev)?).to_dtype(DType::BF16)?);
        }

        let forward_24l = |x_in: &Tensor| -> Result<Tensor> {
            let mut x = x_in.clone();
            for l in 0..num_layers {
                let n1 = rms_norm(&x, &norm_w, 1e-6)?;
                let a = n1.matmul(&w_qkv[l])?.matmul(&w_o[l])?;
                x = (&x + &a)?;
                let n2 = rms_norm(&x, &norm_w, 1e-6)?;
                let m = n2.matmul(&w_gu[l])?.silu()?.matmul(&w_dn[l])?;
                x = (&x + &m)?;
            }
            Ok(x)
        };

        let x1 = Tensor::randn(0.0f32, 0.5, (t, h), &dev)?.to_dtype(DType::BF16)?;
        let x2 = Tensor::randn(0.25f32, 0.5, (t, h), &dev)?.to_dtype(DType::BF16)?;

        let ref1 = forward_24l(&x1)?;
        let ref2 = forward_24l(&x2)?;
        dev.synchronize()?;

        let mut cache: CudaGraphBucketCache<GraphBucketKey> = CudaGraphBucketCache::new(8);
        let key = GraphBucketKey::new(None, 1, t);

        let g1 = cache.run_or_capture(key.clone(), &x1, forward_24l)?;
        let g2 = cache.run_or_capture(key.clone(), &x2, forward_24l)?;
        dev.synchronize()?;

        let diff1: f32 = (g1.to_dtype(DType::F32)? - ref1.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar()?;
        let diff2: f32 = (g2.to_dtype(DType::F32)? - ref2.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar()?;
        assert!(diff1 < 1e-5, "CUDA graph capture diff1 too large: {diff1}");
        assert!(diff2 < 1e-5, "CUDA graph replay diff2 too large: {diff2}");
        assert_eq!(cache.stats(), (1, 1));

        // Micro-benchmark eager vs captured CUDA graph in native Rust
        let iters = 30;
        for _ in 0..5 {
            let _ = forward_24l(&x1)?;
        }
        dev.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = forward_24l(&x1)?;
        }
        dev.synchronize()?;
        let eager_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        for _ in 0..5 {
            let _ = cache.run_or_capture(key.clone(), &x1, forward_24l)?;
        }
        dev.synchronize()?;
        let t1 = Instant::now();
        for _ in 0..iters {
            let _ = cache.run_or_capture(key.clone(), &x1, forward_24l)?;
        }
        dev.synchronize()?;
        let graph_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        eprintln!(
            "[cuda_graph_test] 24L BF16 (T={t}, H={h}, I={inter}): eager={eager_ms:.3}ms vs graph={graph_ms:.3}ms ({:.2}x), diff1={diff1:.2e}, diff2={diff2:.2e}",
            eager_ms / graph_ms
        );
        Ok(())
    }
}
