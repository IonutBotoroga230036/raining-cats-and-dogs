# Raining Cats and Dogs

Growing sparse cross-modal connections between frozen networks.

This repo is the stage 0 prototype from the research design: two small frozen CNNs (images and
spoken audio) on AV-MNIST, joined by a sparse set of cross connections that a gradient-based
grow-and-prune rule chooses during training. It also runs every baseline and ablation from the
design and produces the wiring maps.

## The rule in one paragraph

Each frozen network is split into stages. A cross connection runs from a channel or neuron in
stage `s` of one network to stage `t` of the other, only forward in normalized depth (so audio
stage 0 can feed the image head, but nothing loops). Every candidate starts at weight zero. Its
**grow score** is `|dL/dW|`, which autograd gives for all candidates at once. Live connections
get a **prune score** `|C * dL/dC|`, averaged over steps. Every `update_every` steps the rule drops
the weakest fraction (cosine-decayed) and grows the strongest candidates, within a fixed parameter
budget. When the edges about to grow in one layer pair are well explained by a rank-k matrix, it
grows **k bridge neurons** instead, initialized the GradMax way (incoming weights zero, outgoing
weights from the top singular vectors of the gradient), so the function is unchanged at birth.

## Layout

| Path | What it does |
| --- | --- |
| `rcd/data.py` | MNIST and FSDD download, class pairing, synthetic offline fallback |
| `rcd/corrupt.py` | The noise knob and the four test conditions |
| `rcd/features.py` | Log-mel spectrograms, no torchaudio needed |
| `rcd/encoders.py` | Staged CNN that exposes each stage for wiring |
| `rcd/fusion.py` | Frozen nets plus masked cross connections and bridges; late-fusion MLP baseline |
| `rcd/plasticity.py` | The grow-and-prune rule, bridge decision, all wiring modes |
| `rcd/train.py` | Encoder pretraining, fusion training, per-condition evaluation |
| `run.py` | One method, one seed, one JSON result |
| `sweep.py` | Methods by seeds, skips finished runs |
| `summarize.py` | Accuracy table, parameter cost, mask overlap across seeds, wiring heatmaps |
| `calibrate.py` | Checks the noise levels before a sweep |
| `notebooks/pipeline_walkthrough.ipynb` | The whole pipeline visualized, start to end, with every formula |

## The walkthrough notebook

```powershell
pip install jupyterlab
jupyter lab notebooks/pipeline_walkthrough.ipynb
```

It covers data and pairing, STFT and log-mel, the noise knob, encoder architecture and pretraining,
the wiring space, the grow score (with a numerical check that autograd equals the outer-product
formula), the bridge test, training with live wiring snapshots, the final wiring, knockout tests,
and single-seed baselines. It shares encoder checkpoints with `run.py`. Set `SYNTHETIC = True`
in the setup cell for an offline run.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For a CUDA GPU, install the matching torch build from pytorch.org first. The code picks CUDA,
then Apple MPS, then CPU automatically; force one with `--device cpu`.

## Workflow

1. **Smoke test, offline, about a minute on CPU.** Synthetic numbers mean nothing; this only proves the pipeline runs.
   ```powershell
   python sweep.py --synthetic --seeds 0 --epochs 2 --pretrain-epochs 1 --update-every 10
   python summarize.py --data synthetic
   ```
2. **Calibrate the noise knob on real data.** Downloads MNIST and the Free Spoken Digit Dataset into `data/`.
   ```powershell
   python calibrate.py --seed 0
   ```
   In `both_corrupted`, both unimodal networks should sit clearly below clean accuracy. If not,
   edit `CONDITIONS` in `rcd/corrupt.py`, delete `checkpoints/` and rerun.
3. **Run the sweep.** All 13 methods by 5 seeds.
   ```powershell
   python sweep.py
   python summarize.py
   ```
   Results land in `results/avmnist/`: `summary.md`, `summary.csv`, and `wiring_*.png` / `.csv`.

## Methods

| Name | What it is | Tests |
| --- | --- | --- |
| `ours` | Grow and prune, bridges, 20% per-modality floor | The proposal |
| `random_sparse` | Random static wiring, same budget | H2: does the rule choose better than chance |
| `dense_cross` | Every allowed connection | Upper bound, maximum cost (H1) |
| `adjacent_dense` | All connections from stage t-1 into stage t | Progressive-nets style wiring |
| `logit_avg` | No connections, learned logit mix | Late fusion of logits |
| `late_fusion_mlp` | MLP on concatenated features | Standard late-fusion baseline |
| `image_only`, `audio_only` | Frozen unimodal nets | Lower bounds per condition |
| `no_bridge` | Edges only | Value of bridge neurons |
| `no_floor` | No per-modality budget floor | Does one modality starve the other |
| `adjacent_only` | Grow and prune, adjacent stages only | Do long jumps matter |
| `grow_only` | Incremental growth, never drops | Value of pruning |
| `prune_only` | Start dense, prune down to budget | Value of growing |

The budget defaults to 5% of the dense cross-connection parameter count (`--budget-frac`).

## Reading the results against the design

- **H1, efficiency:** `ours` vs `dense_cross` in `both_corrupted`, at the `% of dense` column.
- **H2, selection:** `ours` vs `random_sparse` in `both_corrupted` across 5 seeds. This is the go or no-go gate.
- **H3, adaptive wiring:** compare `wiring_ours.png` from runs with different noise settings.
- **H4, stability:** the `mask overlap` column (mean pairwise Jaccard of final masks). Unit-level overlap can be low while layer-pair patterns are stable, so read it next to the heatmaps.

## Known limitations

- A connection unit is a channel for conv stages; sources are global-average-pooled, so spatial detail does not cross between networks.
- Bridges are permanent once grown, at most one per layer pair.
- The FSDD split is by recording index, so the same speakers appear in train and test.
- Cross connections add trainable capacity to frozen nets, so compare at equal parameters, not only against unimodal baselines.
