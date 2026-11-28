"""Frozen networks joined by sparse, trainable cross connections and optional bridge neurons.

For every allowed (source stage s of network A) -> (target stage t of network B) pair there is
an edge group with a weight matrix C [n_tgt, n_src] and a binary mask M. The target's
pre-activation gains   (C * M) @ norm(pool(h_src))   plus, if grown, a bridge
V @ tanh(U @ norm(pool(h_src))).

Allowed pairs go strictly forward in normalized depth (depth(src) < depth(tgt)), which keeps
the joint graph acyclic while still allowing long jumps such as audio stage 0 -> image head.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .encoders import StagedCNN


@dataclass
class EdgeGroup:
    src: str
    s: int
    tgt: str
    t: int
    n_src: int
    n_tgt: int

    @property
    def key(self) -> str:
        return f"{self.src}{self.s}->{self.tgt}{self.t}"


def allowed_groups(nets: dict[str, StagedCNN], mode: str = "all") -> list[EdgeGroup]:
    """mode='all': any forward-in-depth pair. mode='adjacent': only source stage t-1 into target t
    (the progressive-nets pattern), to test whether long jumps matter."""
    groups = []
    for a, na in nets.items():
        for b, nb in nets.items():
            if a == b:
                continue
            for s in range(na.num_stages - 1):  # the head's logits are never a source
                for t in range(nb.num_stages):
                    if na.depth(s) >= nb.depth(t):
                        continue
                    if mode == "adjacent" and abs(nb.depth(t) - na.depth(s) - 1 / nb.num_stages) > 1e-6:
                        continue
                    groups.append(EdgeGroup(a, s, b, t, na.widths[s], nb.widths[t]))
    return groups


class CrossWiredFusion(nn.Module):
    def __init__(self, nets: dict[str, StagedCNN], groups: list[EdgeGroup]):
        super().__init__()
        self.nets = nn.ModuleDict(nets)
        for p in self.nets.parameters():
            p.requires_grad_(False)
        self.net_names = list(nets)
        self.groups = groups
        self.C = nn.ParameterList([nn.Parameter(torch.zeros(g.n_tgt, g.n_src)) for g in groups])
        for i, g in enumerate(groups):
            self.register_buffer(f"mask_{i}", torch.zeros(g.n_tgt, g.n_src))
        self.bridge_U = nn.ParameterDict()
        self.bridge_V = nn.ParameterDict()
        # learned logit mixing; at zero connections this is late fusion of logits
        self.logit_w = nn.Parameter(torch.full((len(nets),), 1.0 / len(nets)))
        # per-unit standardization of pooled source activations, set by calibrate()
        for name, net in nets.items():
            for s in range(net.num_stages - 1):
                self.register_buffer(f"mu_{name}{s}", torch.zeros(net.widths[s]))
                self.register_buffer(f"sd_{name}{s}", torch.ones(net.widths[s]))
        self.incoming: dict[tuple[str, int], list[int]] = {}
        for i, g in enumerate(groups):
            self.incoming.setdefault((g.tgt, g.t), []).append(i)
        order = [(net.depth(s), name, s) for name, net in nets.items() for s in range(net.num_stages)]
        self.order = sorted(order, key=lambda x: (x[0], self.net_names.index(x[1])))
        self._weff: list[torch.Tensor] = []

    # ---------------------------------------------------------------- helpers
    def mask(self, i: int) -> torch.Tensor:
        return getattr(self, f"mask_{i}")

    def set_mask(self, i: int, m: torch.Tensor) -> None:
        getattr(self, f"mask_{i}").copy_(m)

    def train(self, mode: bool = True):
        super().train(mode)
        self.nets.eval()  # frozen networks always run in eval mode
        return self

    def active_edges(self) -> int:
        return int(sum(self.mask(i).sum().item() for i in range(len(self.groups))))

    def bridge_params(self) -> int:
        return int(sum(u.numel() + self.bridge_V[k].numel() for k, u in self.bridge_U.items()))

    def trainable_params(self) -> int:
        return self.active_edges() + self.bridge_params() + self.logit_w.numel()

    def add_bridge(self, i: int, V_init: torch.Tensor) -> list[nn.Parameter]:
        g = self.groups[i]
        k = V_init.shape[1]
        U = nn.Parameter(torch.zeros(k, g.n_src, device=V_init.device))  # GradMax: incoming weights zero
        V = nn.Parameter(V_init.clone())  # outgoing weights from top singular vectors
        self.bridge_U[str(i)] = U
        self.bridge_V[str(i)] = V
        return [U, V]

    # ---------------------------------------------------------------- forward
    def _src(self, name: str, s: int, h: torch.Tensor) -> torch.Tensor:
        a = StagedCNN.pool(h)
        return (a - getattr(self, f"mu_{name}{s}")) / getattr(self, f"sd_{name}{s}")

    def forward(self, inputs: dict[str, torch.Tensor], record: bool = False, return_logits: bool = False):
        """record=True keeps dL/d(C*M) as a dense matrix for every group (the grow score)."""
        self._weff = []
        for i, C in enumerate(self.C):
            w = C * self.mask(i)
            if record:
                w.retain_grad()
            self._weff.append(w)
        h = dict(inputs)
        src: dict[tuple[str, int], torch.Tensor] = {}
        for _, name, s in self.order:
            net = self.nets[name]
            z = net.pre(s, h[name])
            for i in self.incoming.get((name, s), []):
                g = self.groups[i]
                a = src[(g.src, g.s)]
                add = a @ self._weff[i].T
                if str(i) in self.bridge_U:
                    add = add + torch.tanh(a @ self.bridge_U[str(i)].T) @ self.bridge_V[str(i)].T
                z = z + (add[:, :, None, None] if z.dim() == 4 else add)
            h[name] = net.post(s, z)
            if s < net.num_stages - 1:
                src[(name, s)] = self._src(name, s, h[name])
        logits = {n: h[n] for n in self.net_names}
        out = sum(self.logit_w[j] * logits[n] for j, n in enumerate(self.net_names))
        return (out, logits) if return_logits else out

    def dense_grads(self) -> list[torch.Tensor]:
        return [w.grad.detach().clone() if w.grad is not None else torch.zeros_like(w) for w in self._weff]

    @torch.no_grad()
    def calibrate(self, batches) -> None:
        """Set per-unit mean/std of pooled source activations, using the frozen nets alone."""
        sums, sqs, n = {}, {}, 0
        for inputs in batches:
            for name in self.net_names:
                net, h = self.nets[name], inputs[name]
                for s in range(net.num_stages - 1):
                    h = net.post(s, net.pre(s, h))
                    a = StagedCNN.pool(h)
                    sums[(name, s)] = sums.get((name, s), 0) + a.sum(0)
                    sqs[(name, s)] = sqs.get((name, s), 0) + a.pow(2).sum(0)
            n += next(iter(inputs.values())).shape[0]
        for (name, s), tot in sums.items():
            mu = tot / n
            sd = (sqs[(name, s)] / n - mu.pow(2)).clamp_min(1e-6).sqrt()
            getattr(self, f"mu_{name}{s}").copy_(mu)
            getattr(self, f"sd_{name}{s}").copy_(sd)

    def wiring(self) -> list[dict]:
        rows = []
        for i, g in enumerate(self.groups):
            m = self.mask(i)
            k = self.bridge_U[str(i)].shape[0] if str(i) in self.bridge_U else 0
            rows.append(dict(key=g.key, src=g.src, s=g.s, tgt=g.tgt, t=g.t,
                             src_depth=self.nets[g.src].depth(g.s), tgt_depth=self.nets[g.tgt].depth(g.t),
                             n_edges=int(m.sum().item()), possible=m.numel(), bridge_k=k,
                             bridge_params=k * (g.n_src + g.n_tgt),
                             edges=m.flatten().nonzero(as_tuple=True)[0].tolist()))
        return rows


class LateFusionMLP(nn.Module):
    """Baseline: concatenate the frozen nets' penultimate features, train an MLP."""

    def __init__(self, nets: dict[str, StagedCNN], hidden: int = 128, num_classes: int = 10):
        super().__init__()
        self.nets = nn.ModuleDict(nets)
        for p in self.nets.parameters():
            p.requires_grad_(False)
        d = sum(n.widths[3] for n in nets.values())
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, num_classes))

    def train(self, mode: bool = True):
        super().train(mode)
        self.nets.eval()
        return self

    def forward(self, inputs, **_):
        with torch.no_grad():
            f = torch.cat([self.nets[n].features(inputs[n]) for n in self.nets], dim=1)
        return self.mlp(f)

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.mlp.parameters())
