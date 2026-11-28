"""Log-mel spectrogram features computed on the fly (no torchaudio dependency)."""
from __future__ import annotations

import math

import torch
from torch import nn

from .data import SAMPLE_RATE


def _hz_to_mel(f):
    return 2595.0 * math.log10(1.0 + f / 700.0)


def mel_filterbank(n_mels: int, n_fft: int, sr: int) -> torch.Tensor:
    n_bins = n_fft // 2 + 1
    mels = torch.linspace(_hz_to_mel(0.0), _hz_to_mel(sr / 2), n_mels + 2)
    hz = 700.0 * (10 ** (mels / 2595.0) - 1.0)
    bins = torch.linspace(0, sr / 2, n_bins)
    fb = torch.zeros(n_mels, n_bins)
    for m in range(n_mels):
        lo, mid, hi = hz[m], hz[m + 1], hz[m + 2]
        up = (bins - lo) / (mid - lo)
        down = (hi - bins) / (hi - mid)
        fb[m] = torch.clamp(torch.minimum(up, down), min=0.0)
    return fb


class LogMel(nn.Module):
    """[B, 8000] waveform -> [B, 1, 32, 32] per-sample standardized log-mel."""

    def __init__(self, n_mels: int = 32, n_frames: int = 32, n_fft: int = 256, hop: int = 250):
        super().__init__()
        self.n_fft, self.hop, self.n_frames = n_fft, hop, n_frames
        self.register_buffer("window", torch.hann_window(n_fft))
        self.register_buffer("fb", mel_filterbank(n_mels, n_fft, SAMPLE_RATE))

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(wav, self.n_fft, self.hop, window=self.window, center=True, return_complex=True)
        mel = self.fb @ spec.abs().pow(2)
        x = torch.log(mel + 1e-6)[:, :, : self.n_frames]
        x = (x - x.mean(dim=(1, 2), keepdim=True)) / (x.std(dim=(1, 2), keepdim=True) + 1e-5)
        return x.unsqueeze(1)
