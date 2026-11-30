"""Zero-dependency Pure-PyTorch SenseVoiceSmall encoder & Kaldi fbank frontend.

Implements `KaldiWavFrontend` (16 kHz resampling, 32768.0 Kaldi scaling, 0.97 preemphasis,
Hamming window, 512-pt FFT power spectrum, 80-bin triangular mel filterbank, log-mel,
LFR m=7/n=6 stacking, and Kaldi `am.mvn` AddShift/Rescale buffers) and
`SenseVoiceEncoderSmall` (50-block SANM + 20-block TP SANM) with zero external audio
dependencies (no `funasr`, no `torchaudio`, no `librosa`, no `scipy`).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Minimal YAML parser for SenseVoice `config.yaml` without requiring PyYAML."""
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text)
        if isinstance(loaded, dict):
            return loaded
    except ImportError:
        pass

    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]

    def _coerce(val: str) -> Any:
        s = val.strip()
        if not s:
            return ""
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            return s[1:-1]
        low = s.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        if low in ("null", "none", "~"):
            return None
        try:
            return int(s)
        except ValueError:
            pass
        try:
            return float(s)
        except ValueError:
            return s

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if ":" not in stripped:
            continue
        key, rest = stripped.split(":", 1)
        key = key.strip()
        val = rest.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        cur = stack[-1][1]
        if not val:
            sub: dict[str, Any] = {}
            cur[key] = sub
            stack.append((indent, sub))
        else:
            cur[key] = _coerce(val)
    return root


def parse_kaldi_am_mvn(mvn_path: str | Path, expected_dim: int = 560) -> tuple[torch.Tensor, torch.Tensor]:
    """Parses Kaldi Nnet1 `am.mvn` (`<AddShift>` and `<Rescale>`) into FP32 tensors."""
    text = Path(mvn_path).read_text(encoding="utf-8")

    def _extract_after_tag(tag: str) -> torch.Tensor:
        m = re.search(rf"{re.escape(tag)}.*?\[([^\]]+)\]", text, flags=re.DOTALL)
        if m is None:
            raise ValueError(f"Could not find {tag} bracketed vector in {mvn_path}.")
        vals = [float(x) for x in m.group(1).strip().split()]
        if len(vals) != expected_dim:
            raise ValueError(f"{tag} vector in {mvn_path} has length {len(vals)}, expected {expected_dim}.")
        return torch.tensor(vals, dtype=torch.float32)

    cmvn_shift = _extract_after_tag("<AddShift>")
    cmvn_rescale = _extract_after_tag("<Rescale>")
    return cmvn_shift, cmvn_rescale


def _resample_1d_pure_torch(wav: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    """Resamples 1D mono waveform `[T]` from `orig_sr` to `target_sr` in pure PyTorch."""
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"Sample rates must be positive, got orig_sr={orig_sr}, target_sr={target_sr}")
    if orig_sr == target_sr or wav.numel() == 0:
        return wav.float()
    wf = wav.float()
    t_in = wf.numel()
    t_out = max(1, int(round(t_in * float(target_sr) / float(orig_sr))))
    if t_in < 4 or t_out == t_in:
        return F.interpolate(wf.view(1, 1, t_in), size=t_out, mode="linear", align_corners=False).view(t_out)

    # Windowed-sinc (Hann) resampling for clean anti-aliasing without scipy/torchaudio.
    ratio = float(target_sr) / float(orig_sr)
    cutoff = min(1.0, ratio)
    num_zeros = 16
    half_width = num_zeros / cutoff
    pos_out = torch.arange(t_out, device=wf.device, dtype=torch.float32) / ratio
    k_min = torch.floor(pos_out - half_width).long()
    k_span = int(math.ceil(2.0 * half_width)) + 2
    offsets = torch.arange(k_span, device=wf.device, dtype=torch.long)
    k_idx = k_min.unsqueeze(1) + offsets.unsqueeze(0)  # [T_out, K]
    valid = (k_idx >= 0) & (k_idx < t_in)
    k_clamped = k_idx.clamp(0, t_in - 1)

    dt = pos_out.unsqueeze(1) - k_idx.float()
    # torch.sinc(x) computes sin(pi*x)/(pi*x)
    sinc_val = torch.sinc(cutoff * dt)
    win_arg = (dt / half_width).clamp(-1.0, 1.0)
    window = 0.5 * (1.0 + torch.cos(math.pi * win_arg)) * (dt.abs() <= half_width).float()
    weights = sinc_val * window * valid.float()
    w_sum = weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
    weights = weights / w_sum
    gathered = wf[k_clamped]
    return (gathered * weights).sum(dim=1)


def _build_kaldi_mel_filterbank(
    *,
    num_mel_bins: int = 80,
    padded_window_size: int = 512,
    sample_freq: float = 16000.0,
    low_freq: float = 20.0,
    high_freq: float = 8000.0,
) -> torch.Tensor:
    """Builds exact Kaldi triangular mel filterbank matrix `[padded_window_size // 2 + 1, num_mel_bins]`."""
    num_fft_bins = padded_window_size // 2
    fft_bin_width = float(sample_freq) / float(padded_window_size)
    mel_low = 1127.0 * math.log(1.0 + float(low_freq) / 700.0)
    nyquist = 0.5 * float(sample_freq)
    eff_high = nyquist + float(high_freq) if high_freq <= 0.0 else float(high_freq)
    mel_high = 1127.0 * math.log(1.0 + eff_high / 700.0)

    mel_points = torch.linspace(mel_low, mel_high, num_mel_bins + 2, dtype=torch.float64)
    left_mel = mel_points[:-2].unsqueeze(0)    # [1, M]
    center_mel = mel_points[1:-1].unsqueeze(0) # [1, M]
    right_mel = mel_points[2:].unsqueeze(0)    # [1, M]

    freqs = torch.arange(num_fft_bins, dtype=torch.float64) * fft_bin_width
    mel_freqs = (1127.0 * torch.log1p(freqs / 700.0)).unsqueeze(1)  # [F-1, 1]

    up_slope = (mel_freqs - left_mel) / (center_mel - left_mel).clamp_min(1e-12)
    down_slope = (right_mel - mel_freqs) / (right_mel - center_mel).clamp_min(1e-12)
    bins = torch.minimum(up_slope, down_slope).clamp_min(0.0)
    # Pad Nyquist bin (index num_fft_bins) with zeros to shape [num_fft_bins + 1, num_mel_bins]
    fb = torch.zeros((num_fft_bins + 1, num_mel_bins), dtype=torch.float32)
    fb[:num_fft_bins] = bins.float()
    return fb


def _build_window(window_type: str, frame_length: int) -> torch.Tensor:
    n = torch.arange(frame_length, dtype=torch.float64)
    if window_type == "hamming":
        w = 0.54 - 0.46 * torch.cos(2.0 * math.pi * n / max(1, frame_length - 1))
    elif window_type == "povey":
        hann = 0.5 - 0.5 * torch.cos(2.0 * math.pi * n / max(1, frame_length - 1))
        w = hann.pow(0.85)
    elif window_type == "hann":
        w = 0.5 - 0.5 * torch.cos(2.0 * math.pi * n / max(1, frame_length - 1))
    else:
        raise ValueError(f"Unsupported window_type {window_type!r}; expected 'hamming', 'povey', or 'hann'.")
    return w.float()


class KaldiWavFrontend(nn.Module):
    """Pure-PyTorch Kaldi fbank + LFR + `am.mvn` CMVN frontend matching FunASR `WavFrontend`."""

    def __init__(
        self,
        fs: int = 16000,
        window: str = "hamming",
        n_mels: int = 80,
        frame_length_ms: float = 25.0,
        frame_shift_ms: float = 10.0,
        preemphasis: float = 0.97,
        low_freq: float = 20.0,
        high_freq: float = 8000.0,
        lfr_m: int = 7,
        lfr_n: int = 6,
        remove_dc_offset: bool = True,
        cmvn_file: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.fs = int(fs)
        self.window_type = str(window)
        self.n_mels = int(n_mels)
        self.frame_length = int(round(self.fs * float(frame_length_ms) / 1000.0))  # 400
        self.frame_shift = int(round(self.fs * float(frame_shift_ms) / 1000.0))    # 160
        self.n_fft = 1 << (self.frame_length - 1).bit_length()                     # 512
        self.preemphasis = float(preemphasis)
        self.low_freq = float(low_freq)
        self.high_freq = float(high_freq)
        self.lfr_m = int(lfr_m)
        self.lfr_n = int(lfr_n)
        self.remove_dc_offset = bool(remove_dc_offset)
        self.output_dim = self.n_mels * self.lfr_m

        probe_dev = torch.empty(0).device
        self._frontend_buffers_ready: bool = probe_dev.type != "meta"
        if probe_dev.type == "meta":
            self.register_buffer("window_fn", torch.empty(self.frame_length, dtype=torch.float32), persistent=False)
            self.register_buffer(
                "mel_filterbank",
                torch.empty((self.n_fft // 2 + 1, self.n_mels), dtype=torch.float32),
                persistent=False,
            )
        else:
            self.register_buffer("window_fn", _build_window(self.window_type, self.frame_length), persistent=False)
            self.register_buffer(
                "mel_filterbank",
                _build_kaldi_mel_filterbank(
                    num_mel_bins=self.n_mels,
                    padded_window_size=self.n_fft,
                    sample_freq=float(self.fs),
                    low_freq=self.low_freq,
                    high_freq=self.high_freq,
                ),
                persistent=False,
            )
        # Stored as persistent buffers so CMVN weights serialize in model.safetensors!
        self.register_buffer("cmvn_shift", torch.zeros(self.output_dim, dtype=torch.float32), persistent=True)
        self.register_buffer("cmvn_rescale", torch.ones(self.output_dim, dtype=torch.float32), persistent=True)

        if cmvn_file is not None and Path(cmvn_file).is_file():
            self.load_am_mvn(cmvn_file)

    def load_am_mvn(self, mvn_path: str | Path) -> None:
        shift, rescale = parse_kaldi_am_mvn(mvn_path, expected_dim=self.output_dim)
        with torch.no_grad():
            self.cmvn_shift.copy_(shift.to(device=self.cmvn_shift.device, dtype=torch.float32))
            self.cmvn_rescale.copy_(rescale.to(device=self.cmvn_rescale.device, dtype=torch.float32))

    def _ensure_frontend_buffers(self, device: torch.device) -> None:
        """Lazily rebuilds non-persistent buffers in pure FP32 if lost under meta-device init."""
        ready = getattr(self, "_frontend_buffers_ready", False)
        with torch.autocast(device_type=device.type, enabled=False):
            if (
                not ready
                or self.window_fn.device != device
                or self.window_fn.dtype != torch.float32
                or self.window_fn.numel() != self.frame_length
                or float(self.window_fn.abs().sum().item()) == 0.0
            ):
                self.window_fn = _build_window(self.window_type, self.frame_length).to(device=device)
            if (
                not ready
                or self.mel_filterbank.device != device
                or self.mel_filterbank.dtype != torch.float32
                or self.mel_filterbank.shape != (self.n_fft // 2 + 1, self.n_mels)
                or float(self.mel_filterbank.abs().sum().item()) == 0.0
            ):
                self.mel_filterbank = _build_kaldi_mel_filterbank(
                    num_mel_bins=self.n_mels,
                    padded_window_size=self.n_fft,
                    sample_freq=float(self.fs),
                    low_freq=self.low_freq,
                    high_freq=self.high_freq,
                ).to(device=device)
        self._frontend_buffers_ready = True

    def compute_fbank_single(self, wav_1d: torch.Tensor, sample_rate: int | None = None) -> torch.Tensor:
        """Computes `[T_lfr, n_mels * lfr_m]` CMVN-normalized LFR fbank for one mono waveform."""
        sr = int(sample_rate) if sample_rate is not None else self.fs
        with torch.autocast(device_type=wav_1d.device.type, enabled=False):
            w = wav_1d.float().reshape(-1)
            if sr != self.fs:
                w = _resample_1d_pure_torch(w, sr, self.fs)
            if w.numel() < self.frame_length:
                w = F.pad(w, (0, self.frame_length - w.numel()))

            self._ensure_frontend_buffers(w.device)

            # CRITICAL KALDI SCALING: [-1, 1] float -> PCM-equivalent scale
            w = w * 32768.0

            frames = w.unfold(0, self.frame_length, self.frame_shift)  # [N_frames, 400]
            if self.remove_dc_offset:
                frames = frames - frames.mean(dim=-1, keepdim=True)
            if self.preemphasis != 0.0:
                prev = torch.cat([frames[:, :1], frames[:, :-1]], dim=-1)
                frames = frames - self.preemphasis * prev

            windowed = frames * self.window_fn.to(device=frames.device, dtype=frames.dtype)
            spec = torch.fft.rfft(windowed, n=self.n_fft)
            power = spec.real.pow(2) + spec.imag.pow(2)
            mel_energies = torch.matmul(power, self.mel_filterbank.to(device=power.device, dtype=power.dtype))
            fb = torch.log(mel_energies.clamp_min(1e-10))  # [N_frames, 80]

            # LFR stacking (lfr_m=7, lfr_n=6) repeating first frame (m-1)//2 = 3 times
            t_orig = fb.size(0)
            t_lfr = int(math.ceil(t_orig / float(self.lfr_n)))
            left_n = (self.lfr_m - 1) // 2
            if left_n > 0:
                left_pad = fb[:1].expand(left_n, -1)
                fb_l = torch.cat([left_pad, fb], dim=0)
            else:
                fb_l = fb
            needed = (t_lfr - 1) * self.lfr_n + self.lfr_m
            if needed > fb_l.size(0):
                right_pad = fb_l[-1:].expand(needed - fb_l.size(0), -1)
                fb_l = torch.cat([fb_l, right_pad], dim=0)
            stacked = fb_l.unfold(0, self.lfr_m, self.lfr_n).transpose(1, 2).contiguous()  # [T_lfr, lfr_m, 80]
            lfr = stacked.view(t_lfr, self.output_dim)

            shift = self.cmvn_shift.to(device=lfr.device, dtype=torch.float32)
            rescale = self.cmvn_rescale.to(device=lfr.device, dtype=torch.float32)
            return (lfr.float() + shift) * rescale

    def forward(
        self,
        waveform: torch.Tensor,
        waveform_lengths: torch.Tensor | None = None,
        sample_rate: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Accepts `[T]` or `[B, T]` float waveforms and returns `(feats [B, T_lfr, 560], feat_lens [B])`."""
        if waveform.ndim == 1:
            feats = self.compute_fbank_single(waveform, sample_rate=sample_rate)
            lens = torch.tensor([feats.size(0)], dtype=torch.long, device=feats.device)
            return feats.unsqueeze(0), lens

        bsz = waveform.size(0)
        feat_list: list[torch.Tensor] = []
        len_list: list[int] = []
        for b in range(bsz):
            wb = waveform[b]
            if waveform_lengths is not None:
                wb = wb[: int(waveform_lengths[b].item())]
            fb = self.compute_fbank_single(wb, sample_rate=sample_rate)
            feat_list.append(fb)
            len_list.append(fb.size(0))

        max_t = max(len_list) if len_list else 1
        padded = waveform.new_zeros((bsz, max_t, self.output_dim), dtype=torch.float32)
        for b, fb in enumerate(feat_list):
            padded[b, : fb.size(0)] = fb
        return padded, torch.tensor(len_list, dtype=torch.long, device=padded.device)


class SinusoidalPositionEncoder(nn.Module):
    """FunASR SenseVoice 1-indexed sinusoidal positional encoder."""

    def encode(self, positions: torch.Tensor, depth: int, dtype: torch.dtype) -> torch.Tensor:
        device = positions.device
        pos_f = positions.float()
        half = depth // 2
        log_inc = math.log(10000.0) / max(1.0, float(depth) / 2.0 - 1.0)
        inv_timescales = torch.exp(torch.arange(half, device=device, dtype=torch.float32) * (-log_inc))
        scaled_time = pos_f.view(1, -1, 1) * inv_timescales.view(1, 1, -1)
        enc = torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=2)
        if enc.size(-1) < depth:
            enc = F.pad(enc, (0, depth - enc.size(-1)))
        return enc.to(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, timesteps, input_dim = x.size()
        positions = torch.arange(1, timesteps + 1, device=x.device).unsqueeze(0)
        return x + self.encode(positions, input_dim, x.dtype)


class MultiHeadedAttentionSANM(nn.Module):
    """SANM multi-head attention + depthwise FSMN memory block matching `SenseVoiceSmall`."""

    def __init__(
        self,
        n_head: int,
        in_feat: int,
        n_feat: int,
        dropout_rate: float = 0.0,
        kernel_size: int = 11,
        sanm_shfit: int = 0,
    ) -> None:
        super().__init__()
        if n_feat % n_head != 0:
            raise ValueError(f"n_feat ({n_feat}) must be divisible by n_head ({n_head})")
        self.d_k = n_feat // n_head
        self.h = int(n_head)
        self.linear_out = nn.Linear(n_feat, n_feat)
        self.linear_q_k_v = nn.Linear(in_feat, n_feat * 3)
        self.dropout = nn.Dropout(p=dropout_rate)

        self.kernel_size = int(kernel_size)
        self.fsmn_block = nn.Conv1d(
            n_feat,
            n_feat,
            self.kernel_size,
            stride=1,
            padding=0,
            groups=n_feat,
            bias=False,
        )
        left_padding = (self.kernel_size - 1) // 2
        if sanm_shfit > 0:
            left_padding = left_padding + int(sanm_shfit)
        self.left_padding = left_padding
        self.right_padding = self.kernel_size - 1 - left_padding

    def forward_fsmn(self, inputs: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is not None:
            m = mask.transpose(1, 2).to(dtype=inputs.dtype)  # [B, T, 1]
            inputs = inputs * m
        x = inputs.transpose(1, 2)  # [B, C, T]
        x = F.pad(x, (self.left_padding, self.right_padding))
        x = self.fsmn_block(x).transpose(1, 2)
        x = x + inputs
        if mask is not None:
            x = x * mask.transpose(1, 2).to(dtype=x.dtype)
        return x

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q_k_v = self.linear_q_k_v(x)
        q, k, v = torch.split(q_k_v, self.h * self.d_k, dim=-1)
        q_h = q.view(bsz, seq_len, self.h, self.d_k).transpose(1, 2)
        k_h = k.view(bsz, seq_len, self.h, self.d_k).transpose(1, 2)
        v_h = v.view(bsz, seq_len, self.h, self.d_k).transpose(1, 2)

        fsmn_memory = self.forward_fsmn(v, mask)

        attn_mask: torch.Tensor | None = None
        if mask is not None:
            # mask is [B, 1, T] bool/0-1. Ensure each batch row has >=1 valid key to avoid NaN softmax.
            key_ok = mask.bool()  # [B, 1, T]
            has_any = key_ok.any(dim=-1, keepdim=True)
            safe_key = key_ok | (~has_any)
            attn_mask = safe_key.unsqueeze(1)  # [B, 1, 1, T]

        att_out = F.scaled_dot_product_attention(
            q_h,
            k_h,
            v_h,
            attn_mask=attn_mask,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=False,
        )
        att_out = att_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.h * self.d_k)
        return self.linear_out(att_out) + fsmn_memory


class PositionwiseFeedForward(nn.Module):
    """Positionwise ReLU FFN matching FunASR `SenseVoiceSmall`."""

    def __init__(self, idim: int, hidden_units: int, dropout_rate: float = 0.0) -> None:
        super().__init__()
        self.w_1 = nn.Linear(idim, hidden_units)
        self.w_2 = nn.Linear(hidden_units, idim)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class EncoderLayerSANM(nn.Module):
    """Pre-LN SANM encoder block matching `SenseVoiceEncoderSmall` keys."""

    def __init__(
        self,
        in_size: int,
        size: int,
        attention_heads: int = 4,
        linear_units: int = 2048,
        dropout_rate: float = 0.0,
        attention_dropout_rate: float = 0.0,
        kernel_size: int = 11,
        sanm_shfit: int = 0,
        normalize_before: bool = True,
    ) -> None:
        super().__init__()
        self.in_size = int(in_size)
        self.size = int(size)
        self.normalize_before = bool(normalize_before)
        self.self_attn = MultiHeadedAttentionSANM(
            attention_heads,
            in_size,
            size,
            dropout_rate=attention_dropout_rate,
            kernel_size=kernel_size,
            sanm_shfit=sanm_shfit,
        )
        self.feed_forward = PositionwiseFeedForward(size, linear_units, dropout_rate)
        self.norm1 = nn.LayerNorm(in_size)
        self.norm2 = nn.LayerNorm(size)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        residual = x
        if self.normalize_before:
            x = self.norm1(x)
        attn_out = self.dropout(self.self_attn(x, mask))
        if self.in_size == self.size:
            x = residual + attn_out
        else:
            x = attn_out
        if not self.normalize_before:
            x = self.norm1(x)

        residual = x
        if self.normalize_before:
            x = self.norm2(x)
        x = residual + self.dropout(self.feed_forward(x))
        if not self.normalize_before:
            x = self.norm2(x)
        return x


class SenseVoiceEncoderSmall(nn.Module):
    """Pure-PyTorch `SenseVoiceEncoderSmall` with exact `model.pt` state_dict key parity."""

    def __init__(
        self,
        input_size: int = 560,
        output_size: int = 512,
        attention_heads: int = 4,
        linear_units: int = 2048,
        num_blocks: int = 50,
        tp_blocks: int = 20,
        dropout_rate: float = 0.0,
        attention_dropout_rate: float = 0.0,
        normalize_before: bool = True,
        kernel_size: int = 11,
        sanm_shfit: int = 0,
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.attention_heads = int(attention_heads)
        self.linear_units = int(linear_units)
        self.num_blocks = int(num_blocks)
        self.tp_blocks = int(tp_blocks)
        self.kernel_size = int(kernel_size)
        self.sanm_shfit = int(sanm_shfit)
        self.normalize_before = bool(normalize_before)

        self.embed = SinusoidalPositionEncoder()
        self.encoders0 = nn.ModuleList(
            [
                EncoderLayerSANM(
                    in_size=self.input_size,
                    size=self.output_size,
                    attention_heads=self.attention_heads,
                    linear_units=self.linear_units,
                    dropout_rate=dropout_rate,
                    attention_dropout_rate=attention_dropout_rate,
                    kernel_size=self.kernel_size,
                    sanm_shfit=self.sanm_shfit,
                    normalize_before=self.normalize_before,
                )
            ]
        )
        self.encoders = nn.ModuleList(
            [
                EncoderLayerSANM(
                    in_size=self.output_size,
                    size=self.output_size,
                    attention_heads=self.attention_heads,
                    linear_units=self.linear_units,
                    dropout_rate=dropout_rate,
                    attention_dropout_rate=attention_dropout_rate,
                    kernel_size=self.kernel_size,
                    sanm_shfit=self.sanm_shfit,
                    normalize_before=self.normalize_before,
                )
                for _ in range(max(0, self.num_blocks - 1))
            ]
        )
        self.after_norm = nn.LayerNorm(self.output_size)
        self.tp_encoders = nn.ModuleList(
            [
                EncoderLayerSANM(
                    in_size=self.output_size,
                    size=self.output_size,
                    attention_heads=self.attention_heads,
                    linear_units=self.linear_units,
                    dropout_rate=dropout_rate,
                    attention_dropout_rate=attention_dropout_rate,
                    kernel_size=self.kernel_size,
                    sanm_shfit=self.sanm_shfit,
                    normalize_before=self.normalize_before,
                )
                for _ in range(max(0, self.tp_blocks))
            ]
        )
        self.tp_norm = nn.LayerNorm(self.output_size)

    def forward(
        self,
        xs_pad: torch.Tensor,
        ilens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, max_len, _ = xs_pad.shape
        if ilens is None:
            ilens = torch.full((bsz,), max_len, dtype=torch.long, device=xs_pad.device)
        else:
            ilens = ilens.to(device=xs_pad.device, dtype=torch.long).clamp(0, max_len)

        seq_range = torch.arange(max_len, device=xs_pad.device).unsqueeze(0)
        masks = (seq_range < ilens.unsqueeze(1)).unsqueeze(1)  # [B, 1, T] bool

        x = xs_pad * math.sqrt(float(self.output_size))
        x = self.embed(x)
        for layer in self.encoders0:
            x = layer(x, masks)
        for layer in self.encoders:
            x = layer(x, masks)
        x = self.after_norm(x)
        olens = masks.squeeze(1).long().sum(dim=1)
        for layer in self.tp_encoders:
            x = layer(x, masks)
        x = self.tp_norm(x)
        x = x * masks.transpose(1, 2).to(dtype=x.dtype)
        return x, olens

    @classmethod
    def from_sensevoice_dir(
        cls,
        model_dir: str | Path,
        *,
        dtype: torch.dtype = torch.float32,
        frontend: KaldiWavFrontend | None = None,
    ) -> "SenseVoiceEncoderSmall":
        """Loads `SenseVoiceSmall/model.pt` (`encoder.*` strict=True) and optional `am.mvn` into `frontend`."""
        root = Path(model_dir)
        cfg_yaml = root / "config.yaml"
        enc_conf: dict[str, Any] = {}
        front_conf: dict[str, Any] = {}
        if cfg_yaml.is_file():
            parsed = _parse_simple_yaml(cfg_yaml.read_text(encoding="utf-8"))
            if isinstance(parsed.get("encoder_conf"), dict):
                enc_conf = parsed["encoder_conf"]
            if isinstance(parsed.get("frontend_conf"), dict):
                front_conf = parsed["frontend_conf"]

        lfr_m = int(front_conf.get("lfr_m", 7))
        n_mels = int(front_conf.get("n_mels", 80))
        input_size = int(enc_conf.get("input_size", n_mels * lfr_m))
        model = cls(
            input_size=input_size,
            output_size=int(enc_conf.get("output_size", 512)),
            attention_heads=int(enc_conf.get("attention_heads", 4)),
            linear_units=int(enc_conf.get("linear_units", 2048)),
            num_blocks=int(enc_conf.get("num_blocks", 50)),
            tp_blocks=int(enc_conf.get("tp_blocks", 20)),
            dropout_rate=float(enc_conf.get("dropout_rate", 0.0)),
            attention_dropout_rate=float(enc_conf.get("attention_dropout_rate", 0.0)),
            normalize_before=bool(enc_conf.get("normalize_before", True)),
            kernel_size=int(enc_conf.get("kernel_size", 11)),
            sanm_shfit=int(enc_conf.get("sanm_shfit", 0)),
        )

        ckpt_path = root / "model.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing SenseVoice checkpoint at {ckpt_path}")
        try:
            raw_sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        except TypeError:
            raw_sd = torch.load(ckpt_path, map_location="cpu")
        if isinstance(raw_sd, dict) and "state_dict" in raw_sd and isinstance(raw_sd["state_dict"], dict):
            raw_sd = raw_sd["state_dict"]
        if not isinstance(raw_sd, dict):
            raise ValueError(f"Unexpected SenseVoice checkpoint format in {ckpt_path}")

        enc_sd = {
            k[len("encoder.") :]: v.to(dtype=dtype)
            for k, v in raw_sd.items()
            if isinstance(k, str) and k.startswith("encoder.")
        }
        model.load_state_dict(enc_sd, strict=True)
        model.to(dtype=dtype)

        mvn_path = root / "am.mvn"
        if mvn_path.is_file():
            if frontend is not None:
                frontend.load_am_mvn(mvn_path)
            shift, rescale = parse_kaldi_am_mvn(mvn_path, expected_dim=input_size)
            object.__setattr__(model, "_am_mvn_shift", shift)
            object.__setattr__(model, "_am_mvn_rescale", rescale)
        return model


def load_sensevoice_pure(
    model_dir: str | Path,
    *,
    dtype: torch.dtype = torch.float32,
) -> tuple[SenseVoiceEncoderSmall, KaldiWavFrontend]:
    """Loads both `SenseVoiceEncoderSmall` and `KaldiWavFrontend` (with `am.mvn`) from `model_dir`."""
    root = Path(model_dir)
    cfg_yaml = root / "config.yaml"
    front_conf: dict[str, Any] = {}
    if cfg_yaml.is_file():
        parsed = _parse_simple_yaml(cfg_yaml.read_text(encoding="utf-8"))
        if isinstance(parsed.get("frontend_conf"), dict):
            front_conf = parsed["frontend_conf"]

    mvn_path = root / "am.mvn"
    frontend = KaldiWavFrontend(
        fs=int(front_conf.get("fs", 16000)),
        window=str(front_conf.get("window", "hamming")),
        n_mels=int(front_conf.get("n_mels", 80)),
        frame_length_ms=float(front_conf.get("frame_length", 25.0)),
        frame_shift_ms=float(front_conf.get("frame_shift", 10.0)),
        lfr_m=int(front_conf.get("lfr_m", 7)),
        lfr_n=int(front_conf.get("lfr_n", 6)),
        cmvn_file=mvn_path if mvn_path.is_file() else None,
    )
    encoder = SenseVoiceEncoderSmall.from_sensevoice_dir(root, dtype=dtype, frontend=frontend)
    return encoder, frontend


__all__ = [
    "EncoderLayerSANM",
    "KaldiWavFrontend",
    "MultiHeadedAttentionSANM",
    "PositionwiseFeedForward",
    "SenseVoiceEncoderSmall",
    "SinusoidalPositionEncoder",
    "load_sensevoice_pure",
    "parse_kaldi_am_mvn",
]
