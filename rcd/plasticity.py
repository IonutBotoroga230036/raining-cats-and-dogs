"""The grow-and-prune rule.

Grow score  : |dL/dW| at zero-weight candidates, with W = C * M. For one edge group this is
              G = mean_b delta_tgt[b] a_src[b]^T, read straight off autograd (RigL-style).
Prune score : EMA of |C * dL/dC| over training steps (first-order Taylor / SNIP family).
Bridges     : when the edges about to be grown in one group are well explained by a rank-k
              matrix (top-k singular values of G hold >= tau of its energy) and k bridge
              neurons cost fewer parameters than those edges, grow k neurons instead.
              GradMax init: incoming U = 0, outgoing V = top-k left singular vectors of G,
              so the network function is unchanged at birth and the gradient on U is maximal.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .fusion import CrossWiredFusion

MODES = ("rigl", "grow_only", "prune_only", "static_random", "static_dense", "none")


@dataclass
class PlasticityConfig:
    mode: str = "rigl"
    budget: int = 2000  # parameter budget for edges + bridge neurons
    update_every: int = 100
    end_frac: float = 0.75  # wiring freezes after this fraction of training
    alpha: float = 0.3  # initial drop fraction, cosine-decayed
    score_batches: int = 4
    prune_beta: float = 0.9
    bridges: bool = True
    bridge_k_max: int = 4
    bridge_tau: float = 0.8
    bridge_scale: float = 1.0
    floor: float = 0.2  # minimum budget share per source modality (0 disables)


def _reset_adam(optimizer, p: torch.nn.Parameter, where: torch.Tensor) -> None:
    st = optimizer.state.get(p)
    if not st:
        return
    for key in ("exp_avg", "exp_avg_sq"):
        if key in st:
            st[key][where] = 0.0


class Plasticity:
    def __init__(self, model: CrossWiredFusion, cfg: PlasticityConfig, total_steps: int, gen: torch.Generator):
        assert cfg.mode in MODES, cfg.mode
        self.m, self.cfg, self.total, self.gen = model, cfg, total_steps, gen
        self.end_step = int(cfg.end_frac * total_steps)
        self.n_updates = max(1, math.ceil(self.end_step / cfg.update_every))
        self.prune_ema = [torch.zeros_like(c) for c in model.C]
        self.dense_possible = sum(c.numel() for c in model.C)
        self.history: list[dict] = []

    # ---------------------------------------------------------------- bookkeeping
    def used(self) -> int:
        return self.m.active_edges() + self.m.bridge_params()

    def alpha_at(self, step: int) -> float:
        return 0.5 * self.cfg.alpha * (1 + math.cos(math.pi * step / max(1, self.end_step)))

    def is_update_step(self, step: int) -> bool:
        return self.cfg.mode in ("rigl", "grow_only", "prune_only") and step % self.cfg.update_every == 0 and step < self.end_step

    @torch.no_grad()
    def track(self) -> None:
        """Call after loss.backward() each training step."""
        b = self.cfg.prune_beta
        for i, c in enumerate(self.m.C):
            if c.grad is not None:
                self.prune_ema[i].mul_(b).add_((1 - b) * (c * c.grad).abs())

    # ---------------------------------------------------------------- init
    @torch.no_grad()
    def init_masks(self) -> None:
        mode = self.cfg.mode
        if mode in ("prune_only", "static_dense"):
            for i, c in enumerate(self.m.C):
                self.m.set_mask(i, torch.ones_like(c))
        elif mode == "static_random":
            sizes = [c.numel() for c in self.m.C]
            k = min(self.cfg.budget, sum(sizes))
            pick = torch.randperm(sum(sizes), generator=self.gen)[:k]
            flat = torch.zeros(sum(sizes))
            flat[pick] = 1.0
            for i, part in enumerate(torch.split(flat, sizes)):
                self.m.set_mask(i, part.view_as(self.m.C[i]).to(self.m.C[i].device))
        # rigl / grow_only / none start empty; rigl and grow_only grow at step 0

    # ---------------------------------------------------------------- selection helpers
    def _flat(self, tensors):
        sizes = [t.numel() for t in tensors]
        return torch.cat([t.flatten() for t in tensors]), sizes

    def _select_grow(self, G: list[torch.Tensor], n: int, exclude: list[torch.Tensor]) -> list[torch.Tensor]:
        """Pick up to n inactive candidates by |G|, honoring the per-modality floor."""
        scores = [g.abs().masked_fill((self.m.mask(i) > 0) | exclude[i], -1.0) for i, g in enumerate(G)]
        flat, sizes = self._flat(scores)
        chosen = torch.zeros_like(flat, dtype=torch.bool)
        if self.cfg.floor > 0 and n > 0:
            for name in self.m.net_names:
                own = [i for i, g in enumerate(self.m.groups) if g.src == name]
                current = sum(int(self.m.mask(i).sum()) for i in own)
                need = min(n, max(0, math.ceil(self.cfg.floor * self.cfg.budget) - current))
                if need == 0:
                    continue
                only = torch.cat([s.flatten() if i in own else torch.full((s.numel(),), -1.0, device=s.device)
                                  for i, s in enumerate(scores)])
                only = only.masked_fill(chosen, -1.0)
                k = min(need, int((only >= 0).sum()))
                if k > 0:
                    chosen[torch.topk(only, k).indices] = True
                    n -= k
        rest = flat.masked_fill(chosen, -1.0)
        k = min(max(n, 0), int((rest >= 0).sum()))
        if k > 0:
            chosen[torch.topk(rest, k).indices] = True
        return [c.view_as(G[i]) for i, c in enumerate(torch.split(chosen, sizes))]

    def _maybe_bridge(self, i: int, G: torch.Tensor, n_selected: int):
        """Return V_init if a rank-k bridge beats n_selected separate edges, else None."""
        if not self.cfg.bridges or str(i) in self.m.bridge_U or n_selected == 0:
            return None
        g = self.m.groups[i]
        U, S, _ = torch.linalg.svd(G, full_matrices=False)
        energy = (S ** 2).cumsum(0) / (S ** 2).sum().clamp_min(1e-12)
        for k in range(1, min(self.cfg.bridge_k_max, len(S)) + 1):
            if energy[k - 1] >= self.cfg.bridge_tau:
                cost = k * (g.n_src + g.n_tgt)
                return U[:, :k] * self.cfg.bridge_scale if cost < n_selected else None
        return None

    # ---------------------------------------------------------------- the update
    @torch.no_grad()
    def update(self, step: int, G: list[torch.Tensor], optimizer) -> dict:
        mode, K = self.cfg.mode, self.cfg.budget
        dropped = [torch.zeros_like(self.m.mask(i), dtype=torch.bool) for i in range(len(G))]
        n_drop = 0

        # 1. drop
        if mode in ("rigl", "prune_only"):
            active = self.m.active_edges()
            if mode == "rigl":
                n_drop = int(round(self.alpha_at(step) * active)) if step > 0 else 0
            else:  # cubic schedule from dense down to the budget
                prog = min(1.0, step / max(1, self.end_step - self.cfg.update_every))
                target = int(K + (self.dense_possible - K) * (1 - prog) ** 3)
                n_drop = max(0, active - target)
            if n_drop > 0:
                ps = [self.prune_ema[i].masked_fill(self.m.mask(i) == 0, float("inf")) for i in range(len(G))]
                flat, sizes = self._flat(ps)
                idx = torch.topk(flat, n_drop, largest=False).indices
                hit = torch.zeros_like(flat, dtype=torch.bool)
                hit[idx] = True
                dropped = [h.view_as(G[i]) for i, h in enumerate(torch.split(hit, sizes))]
                for i, d in enumerate(dropped):
                    if d.any():
                        self.m.mask(i)[d] = 0.0
                        self.m.C[i].data[d] = 0.0
                        _reset_adam(optimizer, self.m.C[i], d)

        # 2. grow
        grown, new_bridges = 0, []
        if mode in ("rigl", "grow_only"):
            free = K - self.used()
            if mode == "grow_only":
                free = min(free, math.ceil(K / self.n_updates))
            if free > 0:
                sel = self._select_grow(G, free, dropped)
                for i, s in enumerate(sel):
                    n_sel = int(s.sum())
                    V0 = self._maybe_bridge(i, G[i], n_sel)
                    if V0 is not None:  # the bridge replaces this group's new edges
                        optimizer.add_param_group({"params": self.m.add_bridge(i, V0)})
                        new_bridges.append(self.m.groups[i].key)
                        continue
                    if n_sel:
                        self.m.mask(i)[s] = 1.0
                        self.m.C[i].data[s] = 0.0
                        _reset_adam(optimizer, self.m.C[i], s)
                        grown += n_sel
                        self.prune_ema[i][s] = 0.0

        log = dict(step=step, dropped=n_drop, grown=grown, bridges=new_bridges,
                   active_edges=self.m.active_edges(), bridge_params=self.m.bridge_params())
        self.history.append(log)
        return log
