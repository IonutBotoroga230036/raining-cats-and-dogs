"""Pretraining the frozen encoders, training the fusion, and evaluation per noise condition."""
from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .corrupt import CONDITION_NAMES, corrupt_batch, sample_condition_names
from .data import AVData, pair_by_class
from .encoders import StagedCNN
from .features import LogMel
from .plasticity import Plasticity


def get_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Stream:
    """Keeps tensors on the device; yields corrupted, class-paired batches."""

    def __init__(self, data: AVData, device: torch.device, seed: int):
        self.d, self.dev = data, device
        self.gen = torch.Generator().manual_seed(seed)
        self.dgen = torch.Generator(device=device).manual_seed(seed) if device.type in ("cuda", "cpu") else None
        self.img_tr, self.y_tr = data.img_train.to(device), data.y_train.to(device)
        self.aud_tr = data.aud_train.to(device)
        self.logmel = LogMel().to(device)

    def steps_per_epoch(self, bs: int) -> int:
        return len(self.y_tr) // bs

    def epoch(self, bs: int):
        pair = pair_by_class(self.d.y_train, self.d.aud_y_train, self.d.num_classes, self.gen).to(self.dev)
        perm = torch.randperm(len(self.y_tr), generator=self.gen).to(self.dev)
        for k in range(self.steps_per_epoch(bs)):
            idx = perm[k * bs:(k + 1) * bs]
            names = sample_condition_names(len(idx), self.gen)
            img, wav = corrupt_batch(self.img_tr[idx], self.aud_tr[pair[idx]], names, self.dgen)
            yield {"image": img, "audio": self.logmel(wav)}, self.y_tr[idx]


@torch.no_grad()
def test_batches(data: AVData, device: torch.device, condition: str, bs: int = 1000, seed: int = 1234):
    """Deterministic test set for one condition: fixed pairing, fixed noise."""
    gen = torch.Generator().manual_seed(seed)
    pair = pair_by_class(data.y_test, data.aud_y_test, data.num_classes, gen)
    logmel = LogMel().to(device)
    for k in range(0, len(data.y_test), bs):
        sl = slice(k, k + bs)
        img, wav = corrupt_batch(data.img_test[sl], data.aud_test[pair[sl]], [condition] * len(data.y_test[sl]), gen)
        yield {"image": img.to(device), "audio": logmel(wav.to(device))}, data.y_test[sl].to(device)


@torch.no_grad()
def evaluate(fn, data: AVData, device: torch.device) -> dict[str, float]:
    """fn(inputs) -> logits. Returns accuracy per condition."""
    out = {}
    for cond in CONDITION_NAMES:
        correct = total = 0
        for inputs, y in test_batches(data, device, cond):
            correct += (fn(inputs).argmax(1) == y).sum().item()
            total += len(y)
        out[cond] = correct / total
    return out


def pretrain_encoders(data: AVData, device, seed: int, epochs: int, bs: int, lr: float, ckpt_dir: Path) -> dict[str, StagedCNN]:
    """One frozen encoder per modality, trained on its own modality with the noise mixture. Cached."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    nets = {}
    for modality in ("image", "audio"):
        path = ckpt_dir / f"{data.name}_{modality}_seed{seed}_ep{epochs}.pt"
        torch.manual_seed(seed * 100 + (0 if modality == "image" else 1))
        net = StagedCNN(data.num_classes).to(device)
        if path.exists():
            net.load_state_dict(torch.load(path, map_location=device))
        else:
            print(f"Pretraining {modality} encoder ({epochs} epochs) ...")
            stream = Stream(data, device, seed * 100 + 7)
            opt = torch.optim.Adam(net.parameters(), lr=lr)
            for ep in range(epochs):
                for inputs, y in stream.epoch(bs):
                    loss = F.cross_entropy(net(inputs[modality]), y)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            torch.save(net.state_dict(), path)
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        nets[modality] = net
    return nets


def score_grads(model, stream_iter, n_batches: int) -> list[torch.Tensor]:
    """Average dense dL/d(C*M) over a few batches: the grow score matrix G per group."""
    acc = None
    for _ in range(n_batches):
        inputs, y = next(stream_iter)
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(inputs, record=True), y).backward()
        g = model.dense_grads()
        acc = g if acc is None else [a + b for a, b in zip(acc, g)]
    model.zero_grad(set_to_none=True)
    return [a / n_batches for a in acc]


def _batches_forever(stream: Stream, bs: int):
    while True:
        yield from stream.epoch(bs)


def train_fusion(model, data: AVData, device, seed: int, epochs: int, bs: int, lr: float,
                 plasticity: Plasticity | None = None, log_every: int = 200) -> dict:
    stream = Stream(data, device, seed * 100 + 11)
    score_stream = _batches_forever(Stream(data, device, seed * 100 + 13), bs)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    total = epochs * stream.steps_per_epoch(bs)
    step, t0 = 0, time.time()
    if plasticity is not None:
        plasticity.init_masks()
    model.train()
    for ep in range(epochs):
        for inputs, y in stream.epoch(bs):
            if plasticity is not None and plasticity.is_update_step(step):
                G = score_grads(model, score_stream, plasticity.cfg.score_batches)
                log = plasticity.update(step, G, opt)
                if step % (plasticity.cfg.update_every * 5) == 0:
                    print(f"  [wiring] step {step}: {log['active_edges']} edges, {log['bridge_params']} bridge params, "
                          f"+{log['grown']} -{log['dropped']} {log['bridges'] or ''}")
            loss = F.cross_entropy(model(inputs), y)
            opt.zero_grad()
            loss.backward()
            if plasticity is not None:
                plasticity.track()
            opt.step()
            if step % log_every == 0:
                print(f"  step {step}/{total} loss {loss.item():.4f}")
            step += 1
    model.eval()
    return dict(steps=total, seconds=round(time.time() - t0, 1))
