"""Data loading for the AV-MNIST stage (MNIST images + Free Spoken Digit Dataset audio).

Pairs are built per class: every image is paired with a random audio clip of the same digit,
the same construction AV-MNIST uses. A synthetic fallback lets the whole pipeline run offline.
"""
from __future__ import annotations

import io
import urllib.request
import wave
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

FSDD_URL = "https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/heads/master.zip"
SAMPLE_RATE = 8000
N_SAMPLES = 8000  # 1 second of audio per clip


@dataclass
class AVData:
    img_train: torch.Tensor  # [N, 1, 28, 28] float in [0, 1]
    y_train: torch.Tensor  # [N] long
    aud_train: torch.Tensor  # [M, N_SAMPLES] float
    aud_y_train: torch.Tensor  # [M] long
    img_test: torch.Tensor
    y_test: torch.Tensor
    aud_test: torch.Tensor
    aud_y_test: torch.Tensor
    num_classes: int = 10
    name: str = "avmnist"


# ---------------------------------------------------------------- audio helpers

def _read_wav(raw: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(raw)) as w:
        n, width, channels, rate = w.getnframes(), w.getsampwidth(), w.getnchannels(), w.getframerate()
        frames = w.readframes(n)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
    x = np.frombuffer(frames, dtype=dtype).astype(np.float32)
    if width == 1:
        x = x - 128.0
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:  # linear resample, good enough for spoken digits
        t_old = np.linspace(0, 1, len(x), endpoint=False)
        t_new = np.linspace(0, 1, int(len(x) * SAMPLE_RATE / rate), endpoint=False)
        x = np.interp(t_new, t_old, x).astype(np.float32)
    return x


def _fix_length(x: np.ndarray) -> np.ndarray:
    """Center-crop or zero-pad to exactly N_SAMPLES, then peak-normalize."""
    if len(x) >= N_SAMPLES:
        start = (len(x) - N_SAMPLES) // 2
        x = x[start:start + N_SAMPLES]
    else:
        pad = N_SAMPLES - len(x)
        x = np.pad(x, (pad // 2, pad - pad // 2))
    peak = np.abs(x).max()
    return x / peak if peak > 0 else x


def load_fsdd(root: Path) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    cache = root / "fsdd.pt"
    if cache.exists():
        return torch.load(cache)
    zip_path = root / "fsdd.zip"
    if not zip_path.exists():
        print(f"Downloading FSDD from {FSDD_URL} ...")
        urllib.request.urlretrieve(FSDD_URL, zip_path)
    splits = {"train": ([], []), "test": ([], [])}
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if "/recordings/" not in name or not name.endswith(".wav"):
                continue
            digit, _speaker, index = Path(name).stem.split("_")
            x = _fix_length(_read_wav(z.read(name)))
            split = "test" if int(index) < 5 else "train"  # standard FSDD split
            splits[split][0].append(x)
            splits[split][1].append(int(digit))
    out = {k: (torch.tensor(np.stack(v[0])), torch.tensor(v[1])) for k, v in splits.items()}
    torch.save(out, cache)
    return out


def load_mnist(root: Path):
    from torchvision.datasets import MNIST  # imported lazily so synthetic mode needs no torchvision

    tr = MNIST(str(root), train=True, download=True)
    te = MNIST(str(root), train=False, download=True)
    f = lambda d: (d.data.float().div(255.0).unsqueeze(1), d.targets.long())
    return f(tr), f(te)


def load_avmnist(root: Path) -> AVData:
    (xi_tr, yi_tr), (xi_te, yi_te) = load_mnist(root)
    fsdd = load_fsdd(root)
    xa_tr, ya_tr = fsdd["train"]
    xa_te, ya_te = fsdd["test"]
    return AVData(xi_tr, yi_tr, xa_tr.float(), ya_tr.long(), xi_te, yi_te, xa_te.float(), ya_te.long())


# ---------------------------------------------------------------- synthetic fallback

def make_synthetic(n_train: int = 6000, n_test: int = 2000, num_classes: int = 10, seed: int = 0) -> AVData:
    """Offline stand-in with the same shapes as AV-MNIST, for smoke tests only."""
    g = torch.Generator().manual_seed(seed)
    protos = torch.rand(num_classes, 1, 28, 28, generator=g)
    protos = torch.nn.functional.avg_pool2d(protos, 5, 1, 2)
    protos = (protos - protos.amin()) / (protos.amax() - protos.amin())
    t = torch.arange(N_SAMPLES) / SAMPLE_RATE

    def images(n):
        y = torch.randint(0, num_classes, (n,), generator=g)
        x = (protos[y] + 0.25 * torch.randn(n, 1, 28, 28, generator=g)).clamp(0, 1)
        return x, y

    def audio(n):
        y = torch.randint(0, num_classes, (n,), generator=g)
        f0 = (300 + 120 * y).float()[:, None]
        phase = 2 * np.pi * torch.rand(n, 1, generator=g)
        env = torch.exp(-((t - 0.5) ** 2) / 0.05)[None]
        x = env * (torch.sin(2 * np.pi * f0 * t + phase) + 0.5 * torch.sin(4 * np.pi * f0 * t))
        x = x + 0.1 * torch.randn(n, N_SAMPLES, generator=g)
        return x / x.abs().amax(dim=1, keepdim=True), y

    xi_tr, yi_tr = images(n_train)
    xi_te, yi_te = images(n_test)
    xa_tr, ya_tr = audio(max(n_train // 4, 500))
    xa_te, ya_te = audio(max(n_test // 4, 200))
    return AVData(xi_tr, yi_tr, xa_tr, ya_tr, xi_te, yi_te, xa_te, ya_te, num_classes, "synthetic")


def load_data(root: Path, synthetic: bool, seed: int = 0) -> AVData:
    return make_synthetic(seed=seed) if synthetic else load_avmnist(root)


# ---------------------------------------------------------------- pairing

def pair_by_class(img_y: torch.Tensor, aud_y: torch.Tensor, num_classes: int, gen: torch.Generator) -> torch.Tensor:
    """For each image, the index of a random audio clip with the same label."""
    idx = torch.empty_like(img_y)
    for c in range(num_classes):
        img_pos = (img_y == c).nonzero(as_tuple=True)[0]
        aud_pos = (aud_y == c).nonzero(as_tuple=True)[0]
        if len(aud_pos) == 0:
            raise ValueError(f"No audio clips for class {c}")
        pick = torch.randint(0, len(aud_pos), (len(img_pos),), generator=gen)
        idx[img_pos] = aud_pos[pick]
    return idx
