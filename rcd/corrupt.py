"""The noise knob: per-sample image corruption and audio signal-to-noise ratio.

Each test condition decides which modality can be trusted. Tune the levels with
`python calibrate.py` so that, in `both_corrupted`, each unimodal network is clearly
below what fusion can reach.
"""
from __future__ import annotations

import torch

# img_sigma: std of additive Gaussian noise on [0, 1] images
# img_occ:   side (pixels) of a random square filled with noise
# snr_db:    audio signal-to-noise ratio in dB (None = clean)
CONDITIONS: dict[str, dict] = {
    "clean": dict(img_sigma=0.0, img_occ=0, snr_db=None),
    "image_reliable": dict(img_sigma=0.1, img_occ=0, snr_db=-12.0),
    "audio_reliable": dict(img_sigma=0.9, img_occ=16, snr_db=20.0),
    "both_corrupted": dict(img_sigma=0.6, img_occ=12, snr_db=-3.0),
}
CONDITION_NAMES = list(CONDITIONS)


def _levels(names: list[str], device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sig = torch.tensor([CONDITIONS[n]["img_sigma"] for n in names], device=device)
    occ = torch.tensor([CONDITIONS[n]["img_occ"] for n in names], device=device)
    snr = torch.tensor([100.0 if CONDITIONS[n]["snr_db"] is None else CONDITIONS[n]["snr_db"] for n in names], device=device)
    return sig, occ, snr


def corrupt_images(x: torch.Tensor, sigma: torch.Tensor, occ: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    b, _, h, w = x.shape
    dev = x.device
    x = x + sigma.view(b, 1, 1, 1) * torch.randn(x.shape, generator=gen, device=dev)
    if (occ > 0).any():
        r0 = (torch.rand(b, generator=gen, device=dev) * (h - occ + 1)).floor()
        c0 = (torch.rand(b, generator=gen, device=dev) * (w - occ + 1)).floor()
        ar_h = torch.arange(h, device=dev)[None]
        ar_w = torch.arange(w, device=dev)[None]
        mr = (ar_h >= r0[:, None]) & (ar_h < (r0 + occ)[:, None])
        mc = (ar_w >= c0[:, None]) & (ar_w < (c0 + occ)[:, None])
        mask = (mr[:, :, None] & mc[:, None, :]).unsqueeze(1)
        fill = torch.rand(x.shape, generator=gen, device=dev)
        x = torch.where(mask, fill, x)
    return x.clamp(0.0, 1.0)


def corrupt_audio(x: torch.Tensor, snr_db: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    p_signal = x.pow(2).mean(dim=1, keepdim=True).clamp_min(1e-8)
    p_noise = p_signal / (10.0 ** (snr_db.view(-1, 1) / 10.0))
    return x + p_noise.sqrt() * torch.randn(x.shape, generator=gen, device=x.device)


def corrupt_batch(img, aud, names: list[str], gen: torch.Generator | None = None):
    sig, occ, snr = _levels(names, img.device)
    return corrupt_images(img, sig, occ, gen), corrupt_audio(aud, snr, gen)


def sample_condition_names(n: int, gen: torch.Generator) -> list[str]:
    """Training mixture: every condition equally likely, per sample."""
    idx = torch.randint(0, len(CONDITION_NAMES), (n,), generator=gen)
    return [CONDITION_NAMES[i] for i in idx.tolist()]
