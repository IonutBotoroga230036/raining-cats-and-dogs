"""Run several methods over several seeds, skipping runs that already have results.

  python sweep.py                                  # all methods, seeds 0-4
  python sweep.py --methods ours random_sparse --seeds 0 1 2
  python sweep.py --synthetic --epochs 2 --pretrain-epochs 1 --seeds 0   # offline smoke test
Any extra flags are passed through to run.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", default=list(run.METHODS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--out-dir", default="results")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--force", action="store_true", help="rerun even if a result exists")
    args, rest = p.parse_known_args()
    data_name = "synthetic" if args.synthetic else "avmnist"
    for seed in args.seeds:
        for method in args.methods:
            path = Path(args.out_dir) / data_name / f"{method}_seed{seed}.json"
            if path.exists() and not args.force:
                print(f"skip {path}")
                continue
            argv = ["--method", method, "--seed", str(seed), "--out-dir", args.out_dir] + rest
            if args.synthetic:
                argv.append("--synthetic")
            run.main(argv)


if __name__ == "__main__":
    main()
