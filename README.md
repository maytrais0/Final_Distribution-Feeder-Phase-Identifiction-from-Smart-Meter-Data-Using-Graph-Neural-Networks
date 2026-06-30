# Phase Identification Project — Clean Pipeline

## Project structure

```
phase_id_project/
├── voltage_timeseries_30d.csv    ← 35040 × 91 voltage measurements (your data)
├── ground_truth_phases.csv       ← true phase labels for 91 loads
├── load_node_map.csv             ← maps load names to feeder bus numbers
├── feeder_edges.csv              ← feeder wiring (lines, switches, transformers)
│
├── scripts/
│   ├── 01_build_dataset.py       ← detrend → PCA → build 91-node PyG graph
│   ├── 02_baseline.py            ← spectral clustering baseline (~58% accuracy)
│   ├── 03_train_gnn.py           ← GraphSAGE node classifier (~84% accuracy)
│   ├── 04_robustness.py          ← noise / dropout / window sweeps (5 seeds)
│   ├── 05_plot_results.py        ← degradation-curve figures
│   └── 06_true_vs_predicted.py   ← per-load true vs predicted figure
│
└── outputs/                      ← created automatically when you run scripts
    ├── dataset_phaseID.pt
    ├── gnn_phaseID.pt
    ├── results/
    │   ├── baseline.txt
    │   ├── gnn.txt
    │   ├── robustness.csv
    │   └── per_load_predictions.csv
    └── figures/
        ├── robust_noise.png
        ├── robust_dropout.png
        ├── robust_window.png
        └── true_vs_predicted.png
```

---

## Setup (one time)

```bash
pip install torch torch_geometric scikit-learn pandas numpy networkx scipy matplotlib
```

---

## How to run — in order

**Step 0 — Edit DATA_DIR and OUT_DIR in each script**

At the top of every script you will see:
```python
DATA_DIR = r"D:\phase_id_project"        # ← folder with your 4 CSV files
OUT_DIR  = r"D:\phase_id_project\outputs"
```
Change these to wherever your files actually are. Everything else stays the same.

**Step 1 — Build the dataset**
```bash
python scripts/01_build_dataset.py
```
Expected output:
```
Loads (nodes): 91
Timesteps    : 35040
Phase counts  -> A:40  B:23  C:28
PCA: 20 components explain XX.X% of detrended variance
Feeder graph : 125 buses, 126 edges, 1 component(s)
Meter graph  : 91 nodes, XX undirected edges, 1 component(s)  ← want 1
Train / Val / Test = 54 / 18 / 19
Saved: .../outputs/dataset_phaseID.pt
```

**Step 2 — Run the baseline**
```bash
python scripts/02_baseline.py
```
Expected output:
```
Test accuracy : ~57-58%
Test macro-F1 : ~0.45
```

**Step 3 — Train the GNN**
```bash
python scripts/03_train_gnn.py
```
Expected output:
```
Test accuracy : ~84%
Test macro-F1 : ~0.81
Confusion matrix: all three phases predicted (no collapse)
```

**Step 4 — Robustness sweeps** (takes ~10-20 minutes)
```bash
python scripts/04_robustness.py
```

**Step 5 — Generate figures**
```bash
python scripts/05_plot_results.py
```

**Step 6 — True vs Predicted figure**
```bash
python scripts/06_true_vs_predicted.py
```

---

## Key results to expect

| Method | Test Accuracy | Macro-F1 |
|--------|--------------|----------|
| Baseline (Spectral Clustering) | ~57-58% | ~0.45 |
| GNN (GraphSAGE) | ~84% | ~0.81 |

The GNN confusion matrix should show all three phases being predicted
correctly (unlike the old version that collapsed to predicting only one class).

---

## Why the old version failed (and what was fixed)

| Problem | Fix |
|---------|-----|
| Graph nodes = all 132 buses; ~45 had no meter data (filled by averaging) | Nodes = 91 real load meters only |
| Features = raw mean/std/min/max of V,P,Q (encodes distance from substation, not phase) | Features = detrended-voltage PCA (20 components) |
| No class weights + no normalization → model collapsed to one class (42% acc) | Class weights for A:40/B:23/C:28 + feature standardization |
| Regulator buses (150R, 9R, 25R, 160R) not matched → disconnected graph | norm_bus() collapses variants → one connected component |
| No honest comparison | Spectral clustering baseline vs GNN, same test split |
