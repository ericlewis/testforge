//! Pure-Rust media preprocessors matching `media_preprocessors.py` (SigLIP2-NaFlex + Dasheng HTK log-mel).

use anyhow::{bail, Context, Result};
use rustfft::{num_complex::Complex, Fft, FftPlanner};
use std::f64::consts::PI;
use std::io::Cursor;
use std::sync::{Arc, OnceLock};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    /// Patchified RGB pixels in `[hp * wp, patch_size * patch_size * 3]` row-major order, normalized to `[-1, 1]`.
    pub patches: Vec<f32>,
    pub hp: usize,
    pub wp: usize,
    pub orig_w: usize,
    pub orig_h: usize,
}

#[derive(Debug, Clone)]
pub struct DecodedAudio {
    /// Mono 16 kHz float32 waveform.
    pub samples_16k: Vec<f32>,
}

/// Exact match to `media_preprocessors.py:get_image_size_for_max_num_patches`.
pub fn get_image_size_for_max_num_patches(
    image_height: usize,
    image_width: usize,
    patch_size: usize,
    max_num_patches: usize,
) -> (usize, usize) {
    let eps = 1e-5_f64;
    let ps = patch_size.max(1) as f64;
    let ih = image_height.max(1) as f64;
    let iw = image_width.max(1) as f64;

    let scaled = |scale: f64, size: f64| -> usize {
        let s = ((size * scale) / ps).ceil() * ps;
        (s as usize).max(patch_size)
    };

    let mut lo = eps / 10.0;
    let mut hi = 100.0_f64;
    while (hi - lo) >= eps {
        let mid = 0.5 * (lo + hi);
        let th = scaled(mid, ih);
        let tw = scaled(mid, iw);
        if (th / patch_size) * (tw / patch_size) <= max_num_patches {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (scaled(lo, ih), scaled(lo, iw))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PilResizeFilter {
    Bilinear,
    Bicubic,
}

#[inline]
fn pil_catmull_rom(x: f64) -> f64 {
    const BICUBIC_A: f64 = -0.5;
    let d = x.abs();
    if d < 1.0 {
        ((BICUBIC_A + 2.0) * d - (BICUBIC_A + 3.0)) * d * d + 1.0
    } else if d < 2.0 {
        (((d - 5.0) * d + 8.0) * d - 4.0) * BICUBIC_A
    } else {
        0.0
    }
}

fn compute_pil_coeffs(
    src_size: usize,
    dst_size: usize,
    filter: PilResizeFilter,
) -> Vec<(usize, Vec<f64>)> {
    let scale = (src_size as f64) / (dst_size as f64);
    let filterscale = scale.max(1.0);
    let support = match filter {
        PilResizeFilter::Bilinear => filterscale,
        PilResizeFilter::Bicubic => 2.0 * filterscale,
    };
    let mut table = Vec::with_capacity(dst_size);

    for out_idx in 0..dst_size {
        let center = (out_idx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
        let xmax = ((center + support + 0.5).floor() as isize).min(src_size as isize) as usize;
        let count = xmax.saturating_sub(xmin);
        if count == 0 {
            let clamped = (center.floor() as isize).clamp(0, (src_size - 1) as isize) as usize;
            table.push((clamped, vec![1.0]));
            continue;
        }
        let mut weights = Vec::with_capacity(count);
        let mut sum = 0.0_f64;
        for src_i in xmin..xmax {
            let d = (src_i as f64 + 0.5 - center) / filterscale;
            let w = match filter {
                PilResizeFilter::Bilinear => (1.0 - d.abs()).max(0.0),
                PilResizeFilter::Bicubic => pil_catmull_rom(d),
            };
            weights.push(w);
            sum += w;
        }
        if sum.abs() > 0.0 {
            for w in &mut weights {
                *w /= sum;
            }
        } else {
            weights.fill(1.0 / (count as f64));
        }
        table.push((xmin, weights));
    }
    table
}

fn quantize_coeffs_q14(coeffs: &[(usize, Vec<f64>)]) -> Vec<(usize, Vec<i32>)> {
    const Q14_SCALE: f64 = (1_i32 << 14) as f64;
    coeffs
        .iter()
        .map(|(xmin, ws)| {
            let q = ws
                .iter()
                .map(|&w| {
                    if w < 0.0 {
                        (-0.5 + w * Q14_SCALE).ceil() as i32
                    } else {
                        (0.5 + w * Q14_SCALE).floor() as i32
                    }
                })
                .collect();
            (*xmin, q)
        })
        .collect()
}

fn resize_horizontal_rows(
    rgb: &[u8],
    src_w: usize,
    dst_w: usize,
    y_start: usize,
    h_coeffs: &[(usize, Vec<f64>)],
    tmp_chunk: &mut [u8],
) {
    let dst_row_bytes = dst_w * 3;
    let rows = tmp_chunk.len() / dst_row_bytes;
    for local_y in 0..rows {
        let src_row = (y_start + local_y) * src_w * 3;
        let dst_row = &mut tmp_chunk[local_y * dst_row_bytes..(local_y + 1) * dst_row_bytes];
        for (x, (xmin, weights)) in h_coeffs.iter().enumerate() {
            let mut r = 0.0_f64;
            let mut g = 0.0_f64;
            let mut b = 0.0_f64;
            for (k, &w) in weights.iter().enumerate() {
                let off = src_row + (*xmin + k) * 3;
                r += (rgb[off] as f64) * w;
                g += (rgb[off + 1] as f64) * w;
                b += (rgb[off + 2] as f64) * w;
            }
            let out_off = x * 3;
            dst_row[out_off] = (r + 0.5).floor().clamp(0.0, 255.0) as u8;
            dst_row[out_off + 1] = (g + 0.5).floor().clamp(0.0, 255.0) as u8;
            dst_row[out_off + 2] = (b + 0.5).floor().clamp(0.0, 255.0) as u8;
        }
    }
}

fn resize_vertical_rows(
    tmp: &[u8],
    dst_w: usize,
    y_start: usize,
    v_coeffs: &[(usize, Vec<f64>)],
    out_chunk: &mut [u8],
) {
    let dst_row_bytes = dst_w * 3;
    let rows = out_chunk.len() / dst_row_bytes;
    for local_y in 0..rows {
        let (ymin, ref weights) = v_coeffs[y_start + local_y];
        let dst_row = &mut out_chunk[local_y * dst_row_bytes..(local_y + 1) * dst_row_bytes];
        for x in 0..dst_w {
            let mut r = 0.0_f64;
            let mut g = 0.0_f64;
            let mut b = 0.0_f64;
            let x3 = x * 3;
            for (k, &w) in weights.iter().enumerate() {
                let off = (ymin + k) * dst_row_bytes + x3;
                r += (tmp[off] as f64) * w;
                g += (tmp[off + 1] as f64) * w;
                b += (tmp[off + 2] as f64) * w;
            }
            dst_row[x3] = (r + 0.5).floor().clamp(0.0, 255.0) as u8;
            dst_row[x3 + 1] = (g + 0.5).floor().clamp(0.0, 255.0) as u8;
            dst_row[x3 + 2] = (b + 0.5).floor().clamp(0.0, 255.0) as u8;
        }
    }
}

fn resize_horizontal_rows_q14(
    rgb: &[u8],
    src_w: usize,
    dst_w: usize,
    y_start: usize,
    h_coeffs: &[(usize, Vec<i32>)],
    tmp_chunk: &mut [u8],
) {
    const HALF_Q14: i32 = 1 << 13;
    let dst_row_bytes = dst_w * 3;
    let rows = tmp_chunk.len() / dst_row_bytes;
    for local_y in 0..rows {
        let src_row = (y_start + local_y) * src_w * 3;
        let dst_row = &mut tmp_chunk[local_y * dst_row_bytes..(local_y + 1) * dst_row_bytes];
        for (x, (xmin, weights)) in h_coeffs.iter().enumerate() {
            let mut r = HALF_Q14;
            let mut g = HALF_Q14;
            let mut b = HALF_Q14;
            for (k, &w) in weights.iter().enumerate() {
                let off = src_row + (*xmin + k) * 3;
                r += (rgb[off] as i32) * w;
                g += (rgb[off + 1] as i32) * w;
                b += (rgb[off + 2] as i32) * w;
            }
            let out_off = x * 3;
            dst_row[out_off] = (r >> 14).clamp(0, 255) as u8;
            dst_row[out_off + 1] = (g >> 14).clamp(0, 255) as u8;
            dst_row[out_off + 2] = (b >> 14).clamp(0, 255) as u8;
        }
    }
}

fn resize_vertical_rows_q14(
    tmp: &[u8],
    dst_w: usize,
    y_start: usize,
    v_coeffs: &[(usize, Vec<i32>)],
    out_chunk: &mut [u8],
) {
    const HALF_Q14: i32 = 1 << 13;
    let dst_row_bytes = dst_w * 3;
    let rows = out_chunk.len() / dst_row_bytes;
    for local_y in 0..rows {
        let (ymin, ref weights) = v_coeffs[y_start + local_y];
        let dst_row = &mut out_chunk[local_y * dst_row_bytes..(local_y + 1) * dst_row_bytes];
        for x in 0..dst_w {
            let mut r = HALF_Q14;
            let mut g = HALF_Q14;
            let mut b = HALF_Q14;
            let x3 = x * 3;
            for (k, &w) in weights.iter().enumerate() {
                let off = (ymin + k) * dst_row_bytes + x3;
                r += (tmp[off] as i32) * w;
                g += (tmp[off + 1] as i32) * w;
                b += (tmp[off + 2] as i32) * w;
            }
            dst_row[x3] = (r >> 14).clamp(0, 255) as u8;
            dst_row[x3 + 1] = (g >> 14).clamp(0, 255) as u8;
            dst_row[x3 + 2] = (b >> 14).clamp(0, 255) as u8;
        }
    }
}

fn dispatch_row_stripes<F: Fn(usize, &mut [u8]) + Sync>(
    n_rows: usize,
    row_bytes: usize,
    out: &mut [u8],
    worker: F,
) {
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8);
    if n_threads > 1 && n_rows >= 256 {
        let rows_per_chunk = n_rows.div_ceil(n_threads).max(32);
        let chunk_bytes = rows_per_chunk * row_bytes;
        let w_ref = &worker;
        std::thread::scope(|s| {
            for (idx, chunk) in out.chunks_mut(chunk_bytes).enumerate() {
                let y_start = idx * rows_per_chunk;
                s.spawn(move || w_ref(y_start, chunk));
            }
        });
    } else {
        worker(0, out);
    }
}

fn resize_rgb_pil_with_filter(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    filter: PilResizeFilter,
) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h {
        return rgb.to_vec();
    }

    let h_coeffs = compute_pil_coeffs(src_w, dst_w, filter);
    let v_coeffs = compute_pil_coeffs(src_h, dst_h, filter);
    let mut tmp = vec![0u8; src_h * dst_w * 3];
    let mut out = vec![0u8; dst_h * dst_w * 3];

    match filter {
        PilResizeFilter::Bilinear => {
            dispatch_row_stripes(src_h, dst_w * 3, &mut tmp, |y_start, chunk| {
                resize_horizontal_rows(rgb, src_w, dst_w, y_start, &h_coeffs, chunk);
            });
            dispatch_row_stripes(dst_h, dst_w * 3, &mut out, |y_start, chunk| {
                resize_vertical_rows(&tmp, dst_w, y_start, &v_coeffs, chunk);
            });
        }
        PilResizeFilter::Bicubic => {
            let h_q14 = quantize_coeffs_q14(&h_coeffs);
            let v_q14 = quantize_coeffs_q14(&v_coeffs);
            dispatch_row_stripes(src_h, dst_w * 3, &mut tmp, |y_start, chunk| {
                resize_horizontal_rows_q14(rgb, src_w, dst_w, y_start, &h_q14, chunk);
            });
            dispatch_row_stripes(dst_h, dst_w * 3, &mut out, |y_start, chunk| {
                resize_vertical_rows_q14(&tmp, dst_w, y_start, &v_q14, chunk);
            });
        }
    }
    out
}

/// Exact 2-pass separable antialiased triangle resize matching Pillow `Image.Resampling.BILINEAR`.
/// Parallelizes row stripes across CPU cores for large images (`>= 256` rows) with bit-identical output.
pub fn resize_rgb_pil_bilinear(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    resize_rgb_pil_with_filter(rgb, src_w, src_h, dst_w, dst_h, PilResizeFilter::Bilinear)
}

/// Exact 2-pass separable antialiased Catmull-Rom (`a=-0.5`) resize with intermediate `u8` clamping,
/// matching Pillow `Image.Resampling.BICUBIC` / Torchvision CPU `uint8` `BICUBIC` (`antialias=True`).
pub fn resize_rgb_pil_bicubic(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    resize_rgb_pil_with_filter(rgb, src_w, src_h, dst_w, dst_h, PilResizeFilter::Bicubic)
}

/// Decode an image (PNG/JPEG/WebP/GIF/BMP) and preprocess into SigLIP2-NaFlex normalized patches.
pub fn preprocess_siglip2_naflex_image(
    bytes: &[u8],
    patch_size: usize,
    max_num_patches: usize,
) -> Result<PreprocessedImage> {
    if bytes.is_empty() {
        bail!("Empty image payload");
    }
    let dyn_img = image::load_from_memory(bytes).context("decoding image bytes")?;
    let rgb = dyn_img.to_rgb8();
    let orig_w = rgb.width() as usize;
    let orig_h = rgb.height() as usize;
    if orig_w == 0 || orig_h == 0 {
        bail!("Image has zero dimensions ({orig_w}x{orig_h})");
    }

    let (th, tw) = get_image_size_for_max_num_patches(orig_h, orig_w, patch_size, max_num_patches);
    let hp = th / patch_size;
    let wp = tw / patch_size;
    let resized = resize_rgb_pil_bilinear(rgb.as_raw(), orig_w, orig_h, tw, th);

    // Patchify in [hp, wp, patch_size, patch_size, 3] order with (x / 255.0 - 0.5) / 0.5
    static NORM_LUT: OnceLock<[f32; 256]> = OnceLock::new();
    let lut = NORM_LUT.get_or_init(|| {
        let mut arr = [0.0_f32; 256];
        for (i, slot) in arr.iter_mut().enumerate() {
            *slot = ((i as f32) / 255.0 - 0.5) / 0.5;
        }
        arr
    });
    let pdim = patch_size * patch_size * 3;
    let mut patches = vec![0.0_f32; hp * wp * pdim];
    let mut out_idx = 0usize;
    for py in 0..hp {
        let y_base = py * patch_size;
        for px in 0..wp {
            let x_base = px * patch_size;
            for dy in 0..patch_size {
                let row_off = (y_base + dy) * tw * 3 + x_base * 3;
                let row_bytes = &resized[row_off..row_off + patch_size * 3];
                for &b in row_bytes {
                    patches[out_idx] = lut[b as usize];
                    out_idx += 1;
                }
            }
        }
    }

    Ok(PreprocessedImage {
        patches,
        hp,
        wp,
        orig_w,
        orig_h,
    })
}

/// Exact linear resampling to 16 kHz matching `media_preprocessors.py:load_waveform_16k` (`np.interp`).
pub fn resample_to_16k(wav: &[f32], src_sr: u32) -> Vec<f32> {
    if wav.is_empty() || src_sr == 16000 || src_sr == 0 {
        return wav.to_vec();
    }
    let n_in = wav.len();
    let n_out = (((n_in as f64) * 16000.0 / (src_sr as f64)).round() as usize).max(1);
    if n_in == 1 {
        return vec![wav[0]; n_out];
    }
    let inv_in = 1.0 / (n_in as f64);
    let inv_out = 1.0 / (n_out as f64);
    let max_xp = ((n_in - 1) as f64) * inv_in;
    let mut out = Vec::with_capacity(n_out);
    for j in 0..n_out {
        let x = (j as f64) * inv_out;
        if x <= 0.0 {
            out.push(wav[0]);
        } else if x >= max_xp {
            out.push(wav[n_in - 1]);
        } else {
            let pos = x * (n_in as f64);
            let idx = (pos.floor() as usize).min(n_in - 2);
            let frac = (pos - (idx as f64)) as f32;
            out.push(wav[idx] * (1.0 - frac) + wav[idx + 1] * frac);
        }
    }
    out
}

/// Decode encoded audio bytes (WAV, FLAC, MP3, OGG/Vorbis, M4A/AAC, AIFF) to 16 kHz mono f32.
pub fn decode_audio_bytes_to_16k_mono(bytes: &[u8], fallback_sr: u32) -> Result<DecodedAudio> {
    if bytes.is_empty() {
        bail!("Invalid or unsupported audio payload: empty audio bytes");
    }

    let cursor = Cursor::new(bytes.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());
    let probed = symphonia::default::get_probe()
        .format(
            &Hint::new(),
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .context("probing audio container/format")?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .or_else(|| format.tracks().first())
        .context("no audio tracks found in stream")?;
    let track_id = track.id;
    let codec_params = track.codec_params.clone();
    let mut sample_rate = codec_params.sample_rate.unwrap_or(fallback_sr);

    let mut decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .context("initializing audio codec decoder")?;

    let mut mono_samples: Vec<f32> = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(err) => {
                if !mono_samples.is_empty() {
                    break;
                }
                return Err(err).context("reading audio packet");
            }
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(err) => return Err(err).context("decoding audio packet"),
        };

        let spec = *decoded.spec();
        if spec.rate > 0 {
            sample_rate = spec.rate;
        }
        let n_ch = spec.channels.count().max(1);
        let duration = decoded.capacity() as u64;

        let buf = sample_buf.get_or_insert_with(|| SampleBuffer::<f32>::new(duration, spec));
        if buf.capacity() < decoded.frames() * n_ch {
            *buf = SampleBuffer::<f32>::new(duration, spec);
        }
        buf.copy_interleaved_ref(decoded);

        let interleaved = buf.samples();
        if n_ch == 1 {
            mono_samples.extend_from_slice(interleaved);
        } else {
            let inv_ch = 1.0_f32 / (n_ch as f32);
            for frame in interleaved.chunks_exact(n_ch) {
                let sum: f32 = frame.iter().copied().sum();
                mono_samples.push(sum * inv_ch);
            }
        }
    }

    if mono_samples.is_empty() {
        bail!("Invalid or unsupported audio payload: decoded empty audio stream");
    }

    let samples_16k = resample_to_16k(&mono_samples, sample_rate);
    Ok(DecodedAudio { samples_16k })
}

struct DashengMelConstants {
    /// Periodic Hann window of length 512.
    hann_512: [f32; 512],
    /// Sparse non-zero HTK mel filterbank weights per FFT bin (`0..257`): `(mel_idx, weight)`.
    mel_sparse: Vec<Vec<(usize, f32)>>,
    /// Cached 512-point forward FFT plan (reused across calls).
    fft_512: Arc<dyn Fft<f32>>,
    /// Required scratch buffer length for `fft_512.process_with_scratch`.
    fft_scratch_len: usize,
}

fn dasheng_constants() -> &'static DashengMelConstants {
    static CACHE: OnceLock<DashengMelConstants> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut hann_512 = [0.0_f32; 512];
        for (n, slot) in hann_512.iter_mut().enumerate() {
            let w = 0.5 - 0.5 * (2.0 * PI * (n as f64) / 512.0).cos();
            *slot = w as f32;
        }

        let hz_to_mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).log10();
        let mel_to_hz = |mel: f64| 700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0);

        let n_freqs = 257usize;
        let n_mels = 64usize;
        let sr = 16000.0_f64;
        let f_min = 0.0_f64;
        let f_max = 8000.0_f64;

        let all_freqs: Vec<f64> = (0..n_freqs)
            .map(|i| (sr / 2.0) * (i as f64) / ((n_freqs - 1) as f64))
            .collect();
        let m_min = hz_to_mel(f_min);
        let m_max = hz_to_mel(f_max);
        let f_pts: Vec<f64> = (0..(n_mels + 2))
            .map(|i| {
                let m = m_min + (m_max - m_min) * (i as f64) / ((n_mels + 1) as f64);
                mel_to_hz(m)
            })
            .collect();
        let f_diff: Vec<f64> = (0..(n_mels + 1)).map(|i| f_pts[i + 1] - f_pts[i]).collect();

        let mut mel_sparse = vec![Vec::with_capacity(2); n_freqs];
        for (fi, &freq) in all_freqs.iter().enumerate() {
            for m in 0..n_mels {
                let slope_down = f_pts[m] - freq;
                let slope_up = f_pts[m + 2] - freq;
                let down = -slope_down / f_diff[m];
                let up = slope_up / f_diff[m + 1];
                let w = down.min(up).max(0.0) as f32;
                if w > 0.0 {
                    mel_sparse[fi].push((m, w));
                }
            }
        }

        let mut planner = FftPlanner::<f32>::new();
        let fft_512 = planner.plan_fft_forward(512);
        let fft_scratch_len = fft_512.get_inplace_scratch_len();

        DashengMelConstants {
            hann_512,
            mel_sparse,
            fft_512,
            fft_scratch_len,
        }
    })
}

/// Compute exact Dasheng 64-bin HTK power-dB log-mel spectrogram for a single 16 kHz mono clip.
/// Returns `(mel_64_x_t_row_major, t_mel, actual_mel_frames)`.
pub fn dasheng_log_mel_single(wav_16k: &[f32]) -> Result<(Vec<f32>, usize, usize)> {
    const N_FFT: usize = 512;
    const HOP: usize = 160;
    const PAD: usize = N_FFT / 2; // 256
    const TOP_DB: f32 = 120.0;

    let consts = dasheng_constants();
    let orig_len = wav_16k.len();
    let actual_mel_frames = ((orig_len / HOP) + 1).max(4);
    let eff_len = orig_len.max(N_FFT);

    let mut base = vec![0.0_f32; eff_len];
    if orig_len > 0 {
        base[..orig_len].copy_from_slice(wav_16k);
    }

    // Center=True reflect padding matching torch.stft(..., center=True, pad_mode="reflect")
    let mut padded = vec![0.0_f32; eff_len + 2 * PAD];
    for i in 0..PAD {
        padded[i] = base[PAD - i];
    }
    padded[PAD..(PAD + eff_len)].copy_from_slice(&base);
    for i in 0..PAD {
        padded[PAD + eff_len + i] = base[eff_len - 2 - i];
    }

    let t_mel = (padded.len() - N_FFT) / HOP + 1;
    let mut buf = vec![Complex::new(0.0_f32, 0.0_f32); N_FFT];
    let mut scratch = vec![Complex::new(0.0_f32, 0.0_f32); consts.fft_scratch_len];

    // Output layout: [64, t_mel]
    let mut mel_db = vec![0.0_f32; 64 * t_mel];
    let mut max_db = f32::NEG_INFINITY;

    for t in 0..t_mel {
        let start = t * HOP;
        for n in 0..N_FFT {
            buf[n] = Complex::new(padded[start + n] * consts.hann_512[n], 0.0);
        }
        consts.fft_512.process_with_scratch(&mut buf, &mut scratch);

        let mut mel_col = [0.0_f32; 64];
        for (fi, cpx) in buf[..257].iter().enumerate() {
            let pwr = cpx.re * cpx.re + cpx.im * cpx.im;
            if pwr == 0.0 {
                continue;
            }
            for &(m, w) in &consts.mel_sparse[fi] {
                mel_col[m] += pwr * w;
            }
        }

        for m in 0..64 {
            let db = 10.0 * mel_col[m].max(1e-10_f32).log10();
            if db > max_db {
                max_db = db;
            }
            mel_db[m * t_mel + t] = db;
        }
    }

    let floor_db = max_db - TOP_DB;
    for v in &mut mel_db {
        if *v < floor_db {
            *v = floor_db;
        }
    }

    Ok((mel_db, t_mel, actual_mel_frames))
}

struct Eg2MelConstants {
    hann_320: [f32; 320],
    mel_sparse: Vec<Vec<(usize, f32)>>,
    fft_512: Arc<dyn Fft<f32>>,
    fft_scratch_len: usize,
}

fn build_htk_mel_sparse(n_freqs: usize, n_mels: usize, sr: f64, f_min: f64, f_max: f64) -> Vec<Vec<(usize, f32)>> {
    let hz_to_mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).log10();
    let mel_to_hz = |mel: f64| 700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0);
    let all_freqs: Vec<f64> = (0..n_freqs)
        .map(|i| (sr / 2.0) * (i as f64) / ((n_freqs - 1) as f64))
        .collect();
    let m_min = hz_to_mel(f_min);
    let m_max = hz_to_mel(f_max);
    let f_pts: Vec<f64> = (0..(n_mels + 2))
        .map(|i| mel_to_hz(m_min + (m_max - m_min) * (i as f64) / ((n_mels + 1) as f64)))
        .collect();
    let f_diff: Vec<f64> = (0..(n_mels + 1)).map(|i| f_pts[i + 1] - f_pts[i]).collect();

    let mut mel_sparse = vec![Vec::with_capacity(2); n_freqs];
    for (fi, &freq) in all_freqs.iter().enumerate() {
        for m in 0..n_mels {
            let down = -(f_pts[m] - freq) / f_diff[m];
            let up = (f_pts[m + 2] - freq) / f_diff[m + 1];
            let w = down.min(up).max(0.0) as f32;
            if w > 0.0 {
                mel_sparse[fi].push((m, w));
            }
        }
    }
    mel_sparse
}

fn eg2_mel_constants() -> &'static Eg2MelConstants {
    static CACHE: OnceLock<Eg2MelConstants> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut hann_320 = [0.0_f32; 320];
        for (n, slot) in hann_320.iter_mut().enumerate() {
            *slot = (0.5 - 0.5 * (2.0 * PI * (n as f64) / 320.0).cos()) as f32;
        }
        let mel_sparse = build_htk_mel_sparse(257, 128, 16000.0, 0.0, 8000.0);
        let mut planner = FftPlanner::<f32>::new();
        let fft_512 = planner.plan_fft_forward(512);
        let fft_scratch_len = fft_512.get_inplace_scratch_len();
        Eg2MelConstants {
            hann_320,
            mel_sparse,
            fft_512,
            fft_scratch_len,
        }
    })
}

/// Exact port of `transformers.models.gemma4.feature_extraction_gemma4.Gemma4AudioFeatureExtractor`.
/// Returns `(mel_t_x_128_row_major, t_mel, valid_mel_frames)`.
pub fn eg2_log_mel_single(wav_16k: &[f32]) -> Result<(Vec<f32>, usize, usize)> {
    const FRAME_LEN: usize = 320;
    const HOP_LEN: usize = 160;
    const N_FFT: usize = 512;
    const PAD_LEFT: usize = FRAME_LEN / 2; // 160 semicausal padding
    const PAD_MULT: usize = 128;
    const MAX_SAMPLES: usize = 480_000;
    const MEL_FLOOR: f32 = 1e-3;
    const N_MELS: usize = 128;

    let consts = eg2_mel_constants();
    let orig_len = wav_16k.len().min(MAX_SAMPLES);
    // HF Gemma4AudioFeatureExtractor needs >= PAD_LEFT + 1 samples (161 @ 16kHz = ~10ms)
    // for frame 0's mask end_idx (320) to fall inside valid samples. Right-pad ultra-short
    // non-empty clips cleanly to 161 valid mask samples while leaving >=161 bit-identical.
    let mask_valid_len = if orig_len == 0 {
        0
    } else {
        orig_len.max(PAD_LEFT + 1)
    };
    let eff_len = mask_valid_len.max(1);
    let padded_speech_len = eff_len.div_ceil(PAD_MULT) * PAD_MULT;
    let total_len = PAD_LEFT + padded_speech_len;

    let mut padded_wav = vec![0.0_f32; total_len];
    if orig_len > 0 {
        padded_wav[PAD_LEFT..PAD_LEFT + orig_len].copy_from_slice(&wav_16k[..orig_len]);
    }
    let mut mask = vec![false; total_len];
    for m in &mut mask[PAD_LEFT..PAD_LEFT + mask_valid_len] {
        *m = true;
    }

    let unfold_win = FRAME_LEN + 1;
    let t_mel = if total_len >= unfold_win {
        (total_len - unfold_win) / HOP_LEN + 1
    } else {
        0
    };
    if t_mel == 0 {
        return Ok((vec![0.0_f32; N_MELS], 1, 0));
    }

    let mut mel_out = vec![0.0_f32; t_mel * N_MELS];
    let mut buf = vec![Complex::new(0.0_f32, 0.0_f32); N_FFT];
    let mut scratch = vec![Complex::new(0.0_f32, 0.0_f32); consts.fft_scratch_len];
    let mut valid_frames = 0usize;

    for t in 0..t_mel {
        let end_idx = t * HOP_LEN + unfold_win - 1;
        if !mask[end_idx] {
            continue;
        }
        valid_frames = t + 1;
        let start = t * HOP_LEN;
        for n in 0..FRAME_LEN {
            buf[n] = Complex::new(padded_wav[start + n] * consts.hann_320[n], 0.0);
        }
        for slot in &mut buf[FRAME_LEN..N_FFT] {
            *slot = Complex::new(0.0, 0.0);
        }
        consts.fft_512.process_with_scratch(&mut buf, &mut scratch);

        let mut mel_bins = [0.0_f32; N_MELS];
        for (fi, cpx) in buf[..257].iter().enumerate() {
            let mag = cpx.re.hypot(cpx.im);
            if mag == 0.0 {
                continue;
            }
            for &(m, w) in &consts.mel_sparse[fi] {
                mel_bins[m] += mag * w;
            }
        }
        let row = &mut mel_out[t * N_MELS..(t + 1) * N_MELS];
        for m in 0..N_MELS {
            row[m] = (mel_bins[m] + MEL_FLOOR).ln();
        }
    }

    Ok((mel_out, t_mel, valid_frames))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_naflex_sizing_matches_python() {
        assert_eq!(get_image_size_for_max_num_patches(600, 800, 16, 256), (224, 288));
        assert_eq!(get_image_size_for_max_num_patches(600, 800, 16, 512), (304, 416));
        assert_eq!(get_image_size_for_max_num_patches(256, 256, 16, 256), (256, 256));
        assert_eq!(get_image_size_for_max_num_patches(100, 1000, 16, 256), (80, 800));
    }

    #[test]
    fn test_dasheng_mel_sine_wave_shape_and_peak() {
        // 1 second 1000 Hz sine wave at 16 kHz
        let sr = 16000usize;
        let wav: Vec<f32> = (0..sr)
            .map(|i| (2.0 * PI * 1000.0 * (i as f64) / (sr as f64)).sin() as f32)
            .collect();
        let (mel, t_mel, actual_frames) = dasheng_log_mel_single(&wav).unwrap();
        assert_eq!(t_mel, 101);
        assert_eq!(actual_frames, 101);
        assert_eq!(mel.len(), 64 * 101);
        // Peak mel bin at center frame should be around 1000 Hz (bin ~22 in 64-bin HTK 0..8kHz)
        let mut best_m = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for m in 0..64 {
            let v = mel[m * t_mel + 50];
            if v > best_v {
                best_v = v;
                best_m = m;
            }
        }
        assert!((18..=26).contains(&best_m), "unexpected 1kHz peak bin: {best_m}");
    }

    #[test]
    fn test_wav_decode_roundtrip() {
        // Minimal 16-bit PCM mono WAV header + 1600 samples at 16 kHz
        let n_samples = 1600u32;
        let data_bytes = n_samples * 2;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&16000u32.to_le_bytes()); // sr
        wav.extend_from_slice(&(16000u32 * 2).to_le_bytes()); // byte rate
        wav.extend_from_slice(&2u16.to_le_bytes()); // block align
        wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..n_samples {
            let s = ((2.0 * PI * 440.0 * (i as f64) / 16000.0).sin() * 16000.0) as i16;
            wav.extend_from_slice(&s.to_le_bytes());
        }
        let dec = decode_audio_bytes_to_16k_mono(&wav, 16000).unwrap();
        assert_eq!(dec.samples_16k.len(), 1600);
        assert!(dec.samples_16k[10].abs() > 0.1);
    }

    #[test]
    fn test_parallel_resize_matches_sequential_bit_exact() {
        let (src_w, src_h, dst_w, dst_h) = (320, 288, 160, 144);
        let rgb: Vec<u8> = (0..(src_w * src_h * 3))
            .map(|i| ((i * 37 + (i / 13) * 19) % 256) as u8)
            .collect();

        let par_out = resize_rgb_pil_bilinear(&rgb, src_w, src_h, dst_w, dst_h);

        let h_coeffs = compute_pil_coeffs(src_w, dst_w, PilResizeFilter::Bilinear);
        let mut tmp = vec![0u8; src_h * dst_w * 3];
        resize_horizontal_rows(&rgb, src_w, dst_w, 0, &h_coeffs, &mut tmp);
        let v_coeffs = compute_pil_coeffs(src_h, dst_h, PilResizeFilter::Bilinear);
        let mut seq_out = vec![0u8; dst_h * dst_w * 3];
        resize_vertical_rows(&tmp, dst_w, 0, &v_coeffs, &mut seq_out);

        assert_eq!(par_out.len(), dst_w * dst_h * 3);
        assert_eq!(par_out, seq_out, "parallel resize must match sequential bit-for-bit");

        let bic_par = resize_rgb_pil_bicubic(&rgb, src_w, src_h, dst_w, dst_h);
        let h_bic = quantize_coeffs_q14(&compute_pil_coeffs(src_w, dst_w, PilResizeFilter::Bicubic));
        let mut tmp_bic = vec![0u8; src_h * dst_w * 3];
        resize_horizontal_rows_q14(&rgb, src_w, dst_w, 0, &h_bic, &mut tmp_bic);
        let v_bic = quantize_coeffs_q14(&compute_pil_coeffs(src_h, dst_h, PilResizeFilter::Bicubic));
        let mut seq_bic = vec![0u8; dst_h * dst_w * 3];
        resize_vertical_rows_q14(&tmp_bic, dst_w, 0, &v_bic, &mut seq_bic);
        assert_eq!(bic_par, seq_bic, "parallel bicubic resize must match sequential bit-for-bit");
    }

    #[test]
    fn test_bicubic_resize_clamps_intermediate_pass_on_sharp_edges() {
        // Sharp [255, 0, 255] edges trigger Catmull-Rom undershoot in the horizontal pass;
        // intermediate u8 clamping + Q14 weights matches Pillow/Torchvision CPU uint8 antialias bicubic.
        let (src_w, src_h, dst_w, dst_h) = (16, 16, 24, 24);
        let mut rgb = vec![255u8; src_w * src_h * 3];
        for y in 0..src_h {
            for x in 0..src_w {
                if (x >= 5 && x <= 7) || (y >= 5 && y <= 7) {
                    let off = (y * src_w + x) * 3;
                    rgb[off] = 0;
                    rgb[off + 1] = 0;
                    rgb[off + 2] = 0;
                }
            }
        }
        let h_coeffs = quantize_coeffs_q14(&compute_pil_coeffs(src_w, dst_w, PilResizeFilter::Bicubic));
        let mut tmp = vec![0u8; src_h * dst_w * 3];
        resize_horizontal_rows_q14(&rgb, src_w, dst_w, 0, &h_coeffs, &mut tmp);
        let v_coeffs = quantize_coeffs_q14(&compute_pil_coeffs(src_h, dst_h, PilResizeFilter::Bicubic));
        let mut out = vec![0u8; dst_h * dst_w * 3];
        resize_vertical_rows_q14(&tmp, dst_w, 0, &v_coeffs, &mut out);

        assert_eq!(resize_rgb_pil_bicubic(&rgb, src_w, src_h, dst_w, dst_h), out);
        // White interior far from black bar remains exact 255
        assert_eq!(out[0], 255);
        // Dark intersection remains dark (0)
        assert_eq!(out[(9 * dst_w + 9) * 3], 0);
    }

    #[test]
    fn test_eg2_mel_sine_wave_shape_and_peak() {
        let sr = 16000usize;
        let wav: Vec<f32> = (0..sr)
            .map(|i| (2.0 * PI * 440.0 * (i as f64) / (sr as f64)).sin() as f32)
            .collect();
        let (mel, t_mel, valid) = eg2_log_mel_single(&wav).unwrap();
        assert_eq!(t_mel, 99);
        assert_eq!(valid, 99);
        assert_eq!(mel.len(), 99 * 128);
        let mut best_m = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for m in 0..128 {
            let v = mel[50 * 128 + m];
            if v > best_v {
                best_v = v;
                best_m = m;
            }
        }
        assert!((12..=24).contains(&best_m), "unexpected 440Hz peak mel bin: {best_m}");
    }

    #[test]
    fn test_eg2_mel_ultra_short_4_sample_clip_yields_one_valid_frame() {
        let short = [0.0_f32, 0.05, -0.05, 0.02];
        let (mel, t_mel, valid) = eg2_log_mel_single(&short).unwrap();
        assert_eq!(t_mel, 1);
        assert_eq!(valid, 1);
        assert_eq!(mel.len(), 128);
        assert!(mel.iter().all(|v| v.is_finite()));
    }
}
