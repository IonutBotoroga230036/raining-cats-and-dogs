"""Run one method with one seed and write results/<data>/<method>_seed<k>.json.

Examples
  python run.py --method ours --seed 0
  python run.py --method ours --seed 0 --synthetic --epochs 2 --pretrain-epochs 1   # offline smoke test
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from rcd.data import load_data
from rcd.fusion import CrossWiredFusion, LateFusionMLP, allowed_groups
from rcd.plasticity import Plasticity, PlasticityConfig
from rcd.train import evaluate, get_device, pretrain_encoders, train_fusion

# method -> (kind, plasticity overrides, wiring mode)
METHODS: dict[str, tuple[str, dict, str]] = {
    # the proposed rule and its ablations
    "ours": ("cross", dict(mode="rigl"), "all"),
    "no_bridge": ("cross", dict(mode="rigl", bridges=False), "all"),
    "no_floor": ("cross", dict(mode="rigl", floor=0.0), "all"),
    "adjacent_only": ("cross", dict(mode="rigl"), "adjacent"),
    "grow_only": ("cross", dict(mode="grow_only"), "all"),
    "prune_only": ("cross", dict(mode="prune_only", bridges=False), "all"),
    # baselines
    "random_sparse": ("cross", dict(mode="static_random"), "all"),
    "dense_cross": ("cross", dict(mode="static_dense"), "all"),
    "adjacent_dense": ("cross", dict(mode="static_dense"), "adjacent"),  # progressive-nets style wiring
    "logit_avg": ("cross", dict(mode="none"), "all"),  # zero connections: late fusion of logits
    "late_fusion_mlp": ("mlp", {}, "all"),
    "image_only": ("uni", {}, "all"),
    "audio_only": ("uni", {}, "all"),
}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="ours", choices=list(METHODS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--synthetic", action="store_true", help="offline synthetic data (smoke tests only)")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--device", default=None)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--pretrain-epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--budget-frac", type=float, default=0.05, help="parameter budget as a fraction of dense cross connections")
    p.add_argument("--update-every", type=int, default=100)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--bridge-tau", type=float, default=0.8)
    p.add_argument("--floor", type=float, default=None, help="override the per-modality budget floor")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    device = get_device(args.device)
    data = load_data(Path(args.data_dir), args.synthetic, seed=args.seed)
    print(f"device={device} data={data.name} method={args.method} seed={args.seed}")
    nets = pretrain_encoders(data, device, args.seed, args.pretrain_epochs, args.batch_size, args.lr, Path(args.ckpt_dir))

    kind, overrides, wiring_mode = METHODS[args.method]
    result = dict(method=args.method, seed=args.seed, data=data.name, args=vars(args))
    t0 = time.time()

    if kind == "uni":
        modality = args.method.split("_")[0]
        net = nets[modality]
        result["acc"] = evaluate(lambda inp: net(inp[modality]), data, device)
        result["trainable_params"] = 0
    elif kind == "mlp":
        model = LateFusionMLP(nets, num_classes=data.num_classes).to(device)
        result["train"] = train_fusion(model, data, device, args.seed, args.epochs, args.batch_size, args.lr)
        result["acc"] = evaluate(model, data, device)
        result["trainable_params"] = model.trainable_params()
    else:
        groups = allowed_groups(nets, wiring_mode)
        model = CrossWiredFusion(nets, groups).to(device)
        dense_all = sum(g.n_src * g.n_tgt for g in allowed_groups(nets, "all"))
        cfg = PlasticityConfig(budget=int(args.budget_frac * dense_all), update_every=args.update_every,
                               alpha=args.alpha, bridge_tau=args.bridge_tau, **overrides)
        if args.floor is not None:
            cfg.floor = args.floor
        from rcd.train import Stream
        calib = Stream(data, device, args.seed * 100 + 17)
        model.calibrate(inp for (inp, _), _i in zip(calib.epoch(args.batch_size), range(20)))
        gen = torch.Generator().manual_seed(args.seed)
        steps = args.epochs * (len(data.y_train) // args.batch_size)
        plast = Plasticity(model, cfg, steps, gen)
        result["train"] = train_fusion(model, data, device, args.seed, args.epochs, args.batch_size, args.lr, plast)
        result["acc"] = evaluate(model, data, device)
        result["trainable_params"] = model.trainable_params()
        result["dense_possible"] = dense_all
        result["plasticity"] = asdict(cfg)
        result["wiring"] = model.wiring()
        result["history"] = plast.history
        result["logit_w"] = model.logit_w.detach().cpu().tolist()

    result["seconds"] = round(time.time() - t0, 1)
    out = Path(args.out_dir) / data.name
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.method}_seed{args.seed}.json"
    path.write_text(json.dumps(result, indent=1))
    accs = "  ".join(f"{k}={v:.3f}" for k, v in result["acc"].items())
    print(f"{args.method} seed {args.seed}: {accs}  params={result['trainable_params']}  -> {path}")
    return result


if __name__ == "__main__":
    main()
