"""
07_result_analysis.py
=====================

Additional publication-quality figures.

Creates:

1. confusion_matrix.png
2. baseline_vs_gnn.png
3. pca_scatter.png
4. phase_distribution.png
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import torch.nn.functional as F

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
)

from torch_geometric.nn import SAGEConv

# ------------------------------------------------------------------
# PATHS
# ------------------------------------------------------------------

DATA_DIR = r"D:\phase_id_project\phase_id_project"
OUT_DIR  = r"D:\phase_id_project\phase_id_project\outputs"

FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ------------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------------

data = torch.load(
    os.path.join(OUT_DIR, "dataset_phaseID.pt"),
    weights_only=False
)

mu = data.x[data.train_mask].mean(0, keepdim=True)
sd = data.x[data.train_mask].std(0, keepdim=True) + 1e-9
data.x = (data.x - mu) / sd

# ------------------------------------------------------------------
# MODEL
# ------------------------------------------------------------------

class SAGE(torch.nn.Module):
    def __init__(self, in_ch, hidden, out_ch=3):
        super().__init__()

        self.conv1 = SAGEConv(in_ch, hidden)
        self.conv2 = SAGEConv(hidden, out_ch)

    def forward(self, x, edge_index):

        x = F.relu(
            self.conv1(x, edge_index)
        )

        return self.conv2(
            x,
            edge_index
        )

# SAME AS TRAINING SCRIPT
model = SAGE(
    data.x.shape[1],
    32
)

model.load_state_dict(
    torch.load(
        os.path.join(
            OUT_DIR,
            "gnn_phaseID.pt"
        ),
        weights_only=True
    )
)

model.eval()

with torch.no_grad():

    pred = model(
        data.x,
        data.edge_index
    ).argmax(1)

# ------------------------------------------------------------------
# LABELS
# ------------------------------------------------------------------

true_int = data.y.numpy()
pred_int = pred.numpy()

test_mask = data.test_mask.numpy()

int_to_phase = {
    0: "A",
    1: "B",
    2: "C"
}

COLORS = {
    "A": "#E05A5A",
    "B": "#4A90D9",
    "C": "#4CAF50"
}

# ------------------------------------------------------------------
# ACTUAL TEST ACCURACY
# ------------------------------------------------------------------

gnn_acc = accuracy_score(
    true_int[test_mask],
    pred_int[test_mask]
) * 100

baseline_acc = 73.7

# ==========================================================
# FIGURE 1
# CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(
    true_int[test_mask],
    pred_int[test_mask],
    labels=[0, 1, 2]
)

fig, ax = plt.subplots(
    figsize=(6, 5)
)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["A", "B", "C"],
    yticklabels=["A", "B", "C"],
    cbar=True,
    ax=ax
)

ax.set_xlabel(
    "Predicted Phase",
    fontsize=12
)

ax.set_ylabel(
    "True Phase",
    fontsize=12
)

ax.set_title(
    f"GraphSAGE Confusion Matrix\nAccuracy = {gnn_acc:.1f}%",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIG_DIR,
        "confusion_matrix.png"
    ),
    dpi=300
)

plt.close()

# ==========================================================
# FIGURE 2
# BASELINE VS GNN
# ==========================================================

fig, ax = plt.subplots(
    figsize=(6, 5)
)

bars = ax.bar(
    ["Correlation\nBaseline", "GraphSAGE"],
    [baseline_acc, gnn_acc],
    color=["#D94801", "#2166AC"]
)

for b, v in zip(
    bars,
    [baseline_acc, gnn_acc]
):
    ax.text(
        b.get_x() + b.get_width()/2,
        v + 1,
        f"{v:.1f}%",
        ha="center",
        fontweight="bold",
        fontsize=14
    )

ax.set_ylim(0, 100)

ax.set_ylabel(
    "Accuracy (%)",
    fontsize=13
)

ax.set_title(
    "Baseline vs GraphSAGE",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIG_DIR,
        "baseline_vs_gnn.png"
    ),
    dpi=300
)

plt.close()

# ==========================================================
# FIGURE 3
# PCA SCATTER
# ==========================================================

pca_path = os.path.join(
    OUT_DIR,
    "X_pca.npy"
)

if os.path.exists(pca_path):

    X_pca = np.load(
        pca_path
    )

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    for phase in ["A", "B", "C"]:

        idx = [
            i
            for i, v in enumerate(true_int)
            if int_to_phase[v] == phase
        ]

        ax.scatter(
            X_pca[idx, 0],
            X_pca[idx, 1],
            label=f"Phase {phase}",
            color=COLORS[phase],
            alpha=0.75,
            s=90
        )

    explained = (
        np.var(X_pca[:,0]) +
        np.var(X_pca[:,1])
    ) / np.var(X_pca)

    ax.set_xlabel(
        "PC1",
        fontsize=12
    )

    ax.set_ylabel(
        "PC2",
        fontsize=12
    )

    ax.set_title(
        f"PCA Feature Space\n(PC1+PC2 capture {explained*100:.1f}% variance)",
        fontsize=16,
        fontweight="bold"
    )

    ax.legend(
        fontsize=12
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIG_DIR,
            "pca_scatter.png"
        ),
        dpi=300
    )

    plt.close()

# ==========================================================
# FIGURE 4
# PHASE DISTRIBUTION
# ==========================================================

counts = [
    (true_int == 0).sum(),
    (true_int == 1).sum(),
    (true_int == 2).sum()
]

fig, ax = plt.subplots(
    figsize=(6, 5)
)

bars = ax.bar(
    ["Phase A", "Phase B", "Phase C"],
    counts,
    color=[
        COLORS["A"],
        COLORS["B"],
        COLORS["C"]
    ]
)

for b, v in zip(
    bars,
    counts
):

    ax.text(
        b.get_x() + b.get_width()/2,
        v + 0.5,
        str(v),
        ha="center",
        fontweight="bold",
        fontsize=12
    )

ax.set_ylabel(
    "Number of Loads",
    fontsize=12
)

ax.set_title(
    "Phase Label Distribution",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIG_DIR,
        "phase_distribution.png"
    ),
    dpi=300
)

plt.close()

print("\nSaved:")
print("confusion_matrix.png")
print("baseline_vs_gnn.png")
print("pca_scatter.png")
print("phase_distribution.png")
print(f"\nCurrent GraphSAGE Accuracy = {gnn_acc:.1f}%")