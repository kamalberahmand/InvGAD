# InvGAD: Adaptive Invariance Modeling for Graph Anomaly Detection

Reference implementation of the IEEE TKDE submission
**"InvGAD: Adaptive Invariance Modeling for Graph Anomaly Detection"**
(Berahmand, Mohammadi, Saberi-Movahed).

InvGAD reformulates attributed graph anomaly detection (GAD) as the explicit
detection of *cross-view invariance violations*. Two complementary
view-generating distributions—**Community Invariance (CI)** and **Attribute
Invariance (AI)**—are learned **jointly** with a shared graph encoder under a
contrastive (InfoNCE) objective. Anomaly scores are obtained as the cross-view
discrepancy *against the unperturbed graph*, and admit an additive
decomposition `s = α·s_CI + (1 − α)·s_AI` that attributes each detection to
the structural or attribute channel.

```
                                 ┌────────────────────────────────────┐
   Attributed Graph (A, X)       │                                    │
        │                        │   z^(s)  ─ InfoNCE ─  z^(a)        │
        ▼                        │     ▲                    ▲         │
 ┌────────────┐  ┌────────────┐  │     │                    │         │
 │ CI module  │  │ AI module  │ ─┘  shared GNN encoder f_θ            │
 │  p_ij^(s)  │  │  p_ik^(a)  │     │                    │            │
 └─────┬──────┘  └─────┬──────┘     │                    │            │
       │ G̃^(s)         │ G̃^(a)      │   z = f_θ(G, v)   │            │
       └──────┬────────┘            │                    │            │
              ▼                     ▼                    ▼            │
          shared encoder f_θ ───────►──────► s_CI = 1 - cos(z^(s), z) │
                                          └► s_AI = 1 - cos(z^(a), z) │
                                                                       │
                              s(v) = α·s_CI + (1−α)·s_AI ──────────────┘
```

## Installation

```bash
git clone https://github.com/<your-org>/InvGAD.git
cd InvGAD
python -m venv .venv && source .venv/bin/activate

# CPU-only quickstart:
pip install -r requirements.txt

# GPU build (recommended) — match torch / torch-geometric versions to CUDA:
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
pip install torch-geometric==2.5.2
pip install -r requirements.txt

# Editable install (optional):
pip install -e .
```

> **PyTorch Geometric** auxiliary wheels (`torch-scatter`, `torch-sparse`)
> are *not* required: the implementation only uses `torch_geometric.nn`
> message-passing layers, which work out-of-the-box on the latest
> PyTorch versions.

## Datasets

### Citation networks (Cora / Citeseer / PubMed)

Loaded automatically via PyTorch Geometric.  Anomalies are injected with the
**DOMINANT** protocol of Ding *et al.* (SDM 2019): a fraction of nodes are
inserted into dense cliques (structural anomalies) and another fraction has
its features replaced by the most-distant node among 50 random candidates
(attribute anomalies).

### Real-world benchmarks (YelpChi / Amazon / Reddit / Elliptic / DGraph-Fin / DARPA-TC)

Place each benchmark as a single `torch.save` dict at
`datasets/<name>.pt` with keys

```python
{
    "x":          Tensor (N, F),          # node features
    "edge_index": Tensor (2, E),          # symmetric edges
    "y":          Tensor (N,),            # 1 = anomaly, 0 = normal
}
```

These follow the layout used by **GADBench** and **BOND**; download links and
preprocessing scripts are listed at `https://github.com/squareRoot3/GADBench`
(YelpChi, Amazon, Reddit) and `https://github.com/pygod-team/data` (DGraph-Fin,
Elliptic, DARPA-TC).

## Training

The default training entry point is `scripts/train.py`.

### Quickstart on Cora

```bash
python -m scripts.train --config configs/cora.yaml --seed 0
```

### Train on a real-world benchmark

```bash
python -m scripts.train --config configs/yelpchi.yaml --device cuda --seed 0
```

### CLI overrides

Any field of the YAML config can be overridden from the command line:

```bash
python -m scripts.train \
    --config configs/default.yaml \
    --dataset Citeseer \
    --seed 1 \
    --epochs 300 \
    --log_dir runs/citeseer_seed1
```

### Reproducing the paper

The released config files use the exact hyperparameters from Appendix B of
the paper.  To reproduce a single benchmark over five seeds:

```bash
for s in 0 1 2 3 4; do
    python -m scripts.train --config configs/cora.yaml --seed $s
done
```

## Evaluation

```bash
python -m scripts.test \
    --config configs/cora.yaml \
    --ckpt runs/cora/best.pt
```

The script prints AUROC, AUPRC, Recall@K, plus the two channel-specific
AUROCs (`auroc_ci`, `auroc_ai`) for diagnostic interpretation of the
two-scale decomposition.  The mixing coefficient `α` can be overridden at
test time:

```bash
python -m scripts.test --config configs/cora.yaml \
    --ckpt runs/cora/best.pt --alpha 0.7
```

## Repository layout

```
InvGAD/
├── data/
│   ├── loaders.py           # Dataset loading + DOMINANT injection.
│   └── preprocess.py        # Bottom-K Laplacian eigendecomposition.
├── models/
│   ├── encoder.py           # GCN / GAT / GraphSAGE backbones.
│   ├── invariance_module.py # CI + AI view generators (Eqs. 7–13).
│   ├── contrastive_loss.py  # InfoNCE objective (Eq. 16).
│   └── invgad.py            # End-to-end InvGAD model.
├── training/
│   ├── trainer.py           # Training loop + label-free early stopping.
│   └── evaluation.py        # Standalone evaluator.
├── utils/
│   ├── metrics.py           # AUROC, AUPRC, Recall@K.
│   ├── logger.py            # stdout/file logger + optional TensorBoard.
│   └── config.py            # YAML loading + seed setting.
├── scripts/
│   ├── train.py             # Main training entry.
│   └── test.py              # Standalone evaluation entry.
├── configs/
│   ├── default.yaml         # All hyperparameters.
│   ├── cora.yaml
│   ├── citeseer.yaml
│   ├── pubmed.yaml
│   └── yelpchi.yaml
├── requirements.txt
├── setup.py
└── README.md
```

## Logs and checkpoints

Training writes:

* a plain-text log to `<log_dir>/train.log`,
* per-step scalars to TensorBoard (if `tensorboard` is installed),
* the best checkpoint (selected by the **InfoNCE-variance proxy**, Section
  6.1.4 of the paper) to `<ckpt_dir>/best.pt`.

To inspect TensorBoard:

```bash
tensorboard --logdir runs
```

## Label-free model selection

InvGAD is trained fully unsupervised. Hyperparameters and early stopping use
the **InfoNCE-variance proxy** — the variance of the per-batch contrastive
loss, smoothed over a 5-epoch window. The proxy depends only on the
unlabeled training graph and on the model's own loss; it never queries
anomaly labels and never touches the test split. See Section 6.1.4 of the
paper for the full protocol.

## Citation

If you use this code, please cite:

```bibtex
@article{berahmand2025invgad,
    title   = {InvGAD: Adaptive Invariance Modeling for Graph Anomaly Detection},
    author  = {Berahmand, Kamal and Mohammadi, Mehrnoush and Saberi-Movahed, Farid},
    journal = {IEEE Transactions on Knowledge and Data Engineering},
    year    = {2026},
}
```

## License

MIT License — see `LICENSE` for details.
