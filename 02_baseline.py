"""
02_baseline.py
==============
Voltage-correlation spectral clustering baseline for phase identification.

WHY THIS EXISTS:
   Before claiming the GNN is good, you need an honest bar to beat.
   This is the simplest sensible method: cluster meters by how similarly
   their (detrended) voltages move, then label clusters using a few known
   anchors. The GNN must beat this to justify its complexity.

METHOD:
   1. Detrend voltages — remove feeder-wide common mode.
   2. Compute pairwise Pearson correlation between all 91 meters.
   3. Spectral clustering into 3 groups using correlation as affinity.
   4. Align clusters to A/B/C using TRAIN-set labels (Hungarian assignment).
   5. Score on the TEST set only — same split as the GNN, fair comparison.

RUN AFTER: 01_build_dataset.py  (needs dataset_phaseID.pt for the split)
"""

import os
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import SpectralClustering
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from scipy.optimize import linear_sum_assignment

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR = r"D:\phase_id_project\phase_id_project"   # folder containing all 4 CSV files
OUT_DIR  = r"D:\phase_id_project\phase_id_project\outputs"
SEED     = 42

# ─────────────────────────────────────────────────────────────────────────────
# Load voltage data + the SAME train/test split the GNN uses
# ─────────────────────────────────────────────────────────────────────────────
volt = pd.read_csv(os.path.join(DATA_DIR, "voltage_timeseries_30d.csv"))
data = torch.load(os.path.join(OUT_DIR, "dataset_phaseID.pt"), weights_only=False)

load_names = data.load_names
y          = data.y.numpy()
train_mask = data.train_mask.numpy()
test_mask  = data.test_mask.numpy()

# ─────────────────────────────────────────────────────────────────────────────
# Detrend → correlation → affinity matrix
# ─────────────────────────────────────────────────────────────────────────────
V = volt[load_names].values.T.astype(np.float64)    # (91, T)
V = V - V.mean(axis=0, keepdims=True)               # detrend (remove common mode)
# corrcoef normalizes rows internally
corr = np.corrcoef(V)                       # (91, 91) Pearson correlation

# Shift correlation from [-1,1] to [0,1] — spectral clustering needs non-negative affinity
affinity = (corr + 1.0) / 2.0
np.fill_diagonal(affinity, 1.0)

# ─────────────────────────────────────────────────────────────────────────────
# Spectral clustering into 3 clusters
# ─────────────────────────────────────────────────────────────────────────────
clust      = SpectralClustering(n_clusters=3, affinity="precomputed",
                                random_state=SEED, assign_labels="discretize")
cluster_id = clust.fit_predict(affinity)    # (91,) with values in {0, 1, 2}

# ─────────────────────────────────────────────────────────────────────────────
# Align clusters → phases using TRAIN labels (Hungarian assignment)
# ─────────────────────────────────────────────────────────────────────────────
M = np.zeros((3, 3), dtype=int)
for i in np.where(train_mask)[0]:
    M[cluster_id[i], y[i]] += 1

row, col            = linear_sum_assignment(-M)
cluster_to_phase    = {r: c for r, c in zip(row, col)}
pred                = np.array([cluster_to_phase[c] for c in cluster_id])

# ─────────────────────────────────────────────────────────────────────────────
# Score on TEST set only
# ─────────────────────────────────────────────────────────────────────────────
acc = accuracy_score(y[test_mask], pred[test_mask])
f1  = f1_score(y[test_mask], pred[test_mask], average="macro")
cm  = confusion_matrix(y[test_mask], pred[test_mask], labels=[0, 1, 2])

print("=" * 55)
print("BASELINE — Voltage-Correlation Spectral Clustering")
print("=" * 55)
print(f"Test accuracy : {acc*100:.1f}%")
print(f"Test macro-F1 : {f1:.3f}")
print("Confusion matrix (rows=true A/B/C, cols=pred A/B/C):")
print(cm)
print()
print("(Expected: ~56-58% accuracy; GNN should beat this significantly)")

# Save
os.makedirs(os.path.join(OUT_DIR, "results"), exist_ok=True)
with open(os.path.join(OUT_DIR, "results", "baseline.txt"), "w") as f:
    f.write("Voltage-Correlation Spectral Clustering Baseline\n")
    f.write(f"Test accuracy: {acc*100:.1f}%\n")
    f.write(f"Test macro-F1: {f1:.3f}\n")
    f.write(f"Confusion matrix:\n{cm}\n")

print(f"Saved: {OUT_DIR}/results/baseline.txt")
