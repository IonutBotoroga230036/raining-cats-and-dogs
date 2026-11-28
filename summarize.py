"""Summarize results: accuracy table, parameter cost, wiring maps and wiring stability.

  python summarize.py                 # reads results/avmnist
  python summarize.py --data synthetic
Writes results/<data>/summary.md, summary.csv, wiring_<method>.png and wiring_<method>.csv.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CONDS = ["clean", "image_reliable", "audio_reliable", "both_corrupted"]
ORDER = ["image_only", "audio_only", "logit_avg", "late_fusion_mlp", "dense_cross", "adjacent_dense",
         "random_sparse", "ours", "no_bridge", "no_floor", "adjacent_only", "grow_only", "prune_only"]


def load(folder: Path) -> dict[str, list[dict]]:
    runs = defaultdict(list)
    for f in sorted(folder.glob("*_seed*.json")):
        r = json.loads(f.read_text())
        runs[r["method"]].append(r)
    return runs


def mask_sets(r: dict) -> set:
    return {(w["key"], e) for w in r.get("wiring", []) for e in w["edges"]}


def jaccard_mean(runs: list[dict]) -> float | None:
    sets = [mask_sets(r) for r in runs]
    pairs = [(a, b) for a, b in itertools.combinations(sets, 2) if a or b]
    if not pairs:
        return None
    return float(np.mean([len(a & b) / len(a | b) for a, b in pairs]))


def layer_pair_matrix(runs: list[dict], direction: tuple[str, str]):
    """Mean parameter count (edges + bridge params) per (target stage, source stage)."""
    src, tgt = direction
    n_stage = 5
    m = np.zeros((n_stage, n_stage))
    for r in runs:
        for w in r.get("wiring", []):
            if w["src"] == src and w["tgt"] == tgt:
                m[w["t"], w["s"]] += w["n_edges"] + w.get("bridge_params", 0)
    return m / max(1, len(runs))


def plot_wiring(runs: list[dict], out_png: Path, out_csv: Path, title: str):
    directions = [("audio", "image"), ("image", "audio")]
    mats = {d: layer_pair_matrix(runs, d) for d in directions}
    with out_csv.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["direction", "source_stage", "target_stage", "mean_params"])
        for d, m in mats.items():
            for t in range(m.shape[0]):
                for s in range(m.shape[1]):
                    if m[t, s] > 0:
                        wr.writerow([f"{d[0]}->{d[1]}", s, t, round(float(m[t, s]), 1)])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping wiring plot")
        return
    vmax = max(m.max() for m in mats.values()) or 1.0
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for ax, (d, m) in zip(axes, mats.items()):
        im = ax.imshow(m[1:, :4], origin="lower", cmap="Blues", vmin=0, vmax=vmax)
        ax.set_xticks(range(4), [f"s{s}" for s in range(4)])
        ax.set_yticks(range(4), [f"t{t}" for t in range(1, 5)])
        ax.set_xlabel(f"{d[0]} source stage")
        ax.set_ylabel(f"{d[1]} target stage")
        ax.set_title(f"{d[0]} → {d[1]}")
        for t in range(1, 5):
            for s in range(4):
                if m[t, s] > 0:
                    label = f"{m[t, s]:.0f}" if m[t, s] >= 1 else f"{m[t, s]:.1f}"
                    ax.text(s, t - 1, label, ha="center", va="center", fontsize=8,
                            color="white" if m[t, s] > 0.6 * vmax else "black")
    fig.colorbar(im, ax=axes, label="mean parameters")
    fig.suptitle(title)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="avmnist")
    p.add_argument("--results", default="results")
    args = p.parse_args()
    folder = Path(args.results) / args.data
    runs = load(folder)
    if not runs:
        print(f"No results in {folder}")
        return

    rows = []
    methods = [m for m in ORDER if m in runs] + [m for m in runs if m not in ORDER]
    for m in methods:
        rs = runs[m]
        row = {"method": m, "seeds": len(rs)}
        for c in CONDS:
            v = np.array([r["acc"][c] for r in rs]) * 100
            row[c] = f"{v.mean():.1f} ± {v.std():.1f}"
        row["params"] = int(np.mean([r["trainable_params"] for r in rs]))
        dense = rs[0].get("dense_possible")
        row["% of dense"] = f"{100 * row['params'] / dense:.1f}" if dense else ""
        j = jaccard_mean(rs) if m not in ("dense_cross", "adjacent_dense") else None
        row["mask overlap"] = f"{j:.2f}" if j is not None else ""
        rows.append(row)

    cols = ["method", "seeds"] + CONDS + ["params", "% of dense", "mask overlap"]
    with (folder / "summary.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    (folder / "summary.md").write_text("Accuracy in % (mean ± std over seeds)\n\n" + "\n".join(md) + "\n")
    print("\n".join(md))

    for m in ("ours", "no_bridge", "random_sparse"):
        if m in runs:
            plot_wiring(runs[m], folder / f"wiring_{m}.png", folder / f"wiring_{m}.csv",
                        f"Where the connections went: {m} ({len(runs[m])} seeds)")
    print(f"\nWrote summary and wiring maps to {folder}")


if __name__ == "__main__":
    main()
