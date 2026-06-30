"""
05_plot_results.py
==================
Generates all 5 publication-quality figures matching mentor's style:
   figures/accuracy_by_phase.png   — bar chart per phase with n= labels
   figures/robust_noise.png        — error bar degradation curve (noise)
   figures/robust_dropout.png      — error bar degradation curve (dropout)
   figures/robust_window.png       — error bar degradation curve (window)
   figures/true_vs_predicted.png   — feeder network graph side by side

RUN AFTER: 03_train_gnn.py  and  04_robustness.py
"""

import os, numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  ← only edit these two lines
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR = r"D:\phase_id_project\phase_id_project"
OUT_DIR  = r"D:\phase_id_project\phase_id_project\outputs"

os.makedirs(f"{OUT_DIR}/figures", exist_ok=True)

# ── Load all saved outputs ────────────────────────────────────────────────────
data       = torch.load(f"{OUT_DIR}/dataset_phaseID.pt", weights_only=False)
edges_df   = pd.read_csv(f"{DATA_DIR}/feeder_edges.csv")
nodemap    = pd.read_csv(f"{DATA_DIR}/load_node_map.csv", dtype={"node": str})
robust_df  = pd.read_csv(f"{OUT_DIR}/results/robustness.csv")

# Re-apply standardization (needed to reload model)
mu = data.x[data.train_mask].mean(0, keepdim=True)
sd = data.x[data.train_mask].std(0, keepdim=True) + 1e-9
data.x = (data.x - mu) / sd

# Reload GNN and get predictions
class SAGE(torch.nn.Module):
    def __init__(self, in_ch, hidden, out_ch=3):
        super().__init__()
        self.conv1 = SAGEConv(in_ch, hidden)
        self.conv2 = SAGEConv(hidden, out_ch)
    def forward(self, x, ei):
        x = F.relu(self.conv1(x, ei))
        x = F.dropout(x, p=0.3, training=self.training)
        return self.conv2(x, ei)

model = SAGE(data.x.shape[1], 32)
model.load_state_dict(torch.load(f"{OUT_DIR}/gnn_phaseID.pt", weights_only=True))
model.eval()
with torch.no_grad():
    pred_int = model(data.x, data.edge_index).argmax(1).numpy()

int_to_phase = {0: "A", 1: "B", 2: "C"}
true_int     = data.y.numpy()
load_names   = data.load_names
test_mask    = data.test_mask.numpy()
true_phases  = [int_to_phase[i] for i in true_int]
pred_phases  = [int_to_phase[i] for i in pred_int]

COLORS     = {"A": "#E05A5A", "B": "#4A90D9", "C": "#4CAF50"}
GNN_COLOR  = "#2166AC"
BASE_COLOR = "#D94801"
plt.rcParams.update({"font.size": 11, "axes.grid": True,
                     "grid.color": "#CCCCCC", "grid.linestyle": "-",
                     "axes.facecolor": "white", "figure.facecolor": "white"})

# =============================================================================
# FIGURE 1 — accuracy_by_phase.png
# =============================================================================
fig, ax = plt.subplots(figsize=(8, 6))
fig.patch.set_facecolor("#F5F5F0"); ax.set_facecolor("#F5F5F0")
for pi, phase in enumerate("ABC"):
    idx = [i for i in np.where(test_mask)[0] if true_phases[i] == phase]
    n   = len(idx)
    acc = sum(pred_phases[i] == phase for i in idx) / n * 100 if n else 0
    ax.bar(phase, acc, color=COLORS[phase], width=0.5, zorder=3)
    ax.text(pi, acc + 1.5, f"n={n}", ha="center", fontsize=12, fontweight="bold")
ax.set_ylim(0, 115)
ax.set_ylabel("GNN test accuracy (%)", fontsize=12)
ax.set_title("GNN accuracy by phase\n(does it specifically help minority Phase B?)", fontsize=13)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["A", "B", "C"], fontsize=13)
ax.yaxis.grid(True, color="#CCCCCC"); ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/figures/accuracy_by_phase.png", dpi=150, bbox_inches="tight")
plt.close(fig); print("Saved: accuracy_by_phase.png")

# =============================================================================
# FIGURE 2/3/4 — robustness error bar plots
# =============================================================================
def errorbar_plot(sub, x_col, xlabel, title, out_name, base_dashed=True, ylim=(30,100)):
    fig, ax = plt.subplots(figsize=(8, 6))
    x  = sub[x_col].values
    gm = sub["gnn_mean"].values * 100
    gs = sub["gnn_std"].values  * 100
    ax.errorbar(x, gm, yerr=gs, fmt="-o", color=GNN_COLOR, linewidth=2,
                markersize=6, capsize=5, capthick=1.5, label="GNN (GraphSAGE)", zorder=3)
    if "base_mean" in sub and sub["base_mean"].notna().any():
        bm = sub["base_mean"].values * 100
        bs = sub["base_std"].values  * 100
        ls = "--" if base_dashed else "-"
        ax.errorbar(x, bm, yerr=bs, fmt=f"{ls}s", color=BASE_COLOR, linewidth=2,
                    markersize=6, capsize=5, capthick=1.5, label="Baseline (correlation)", zorder=3)
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel("Test accuracy (%)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, color="#CCCCCC"); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/figures/{out_name}", dpi=150, bbox_inches="tight")
    plt.close(fig); print(f"Saved: {out_name}")

errorbar_plot(robust_df[robust_df["sweep"]=="noise"], "value",
              "Measurement noise (pu std)",
              "Phase-ID robustness vs measurement noise (pu std)",
              "robust_noise.png")

sub_do = robust_df[robust_df["sweep"]=="dropout"].copy()
errorbar_plot(sub_do, "value",
              "Meter dropout fraction",
              "Phase-ID robustness vs meter dropout fraction",
              "robust_dropout.png")

errorbar_plot(robust_df[robust_df["sweep"]=="window_days"].sort_values("value"), "value",
              "Observation window (days)",
              "Phase-ID robustness vs observation window (days)",
              "robust_window.png")

# =============================================================================
# FIGURE 5 — true_vs_predicted.png  (network graph side by side)
# =============================================================================
def norm_bus(b):
    b = str(b).upper().split(".")[0].replace("_OPEN","")
    if b.endswith("R") and b[:-1].isdigit(): b = b[:-1]
    if b.endswith("S") and b[:-1].isdigit(): b = b[:-1]
    return b

G_meter = nx.Graph()
G_meter.add_nodes_from(range(len(load_names)))
ei = data.edge_index.numpy()
for i in range(ei.shape[1]):
    G_meter.add_edge(int(ei[0,i]), int(ei[1,i]))

pos       = nx.spring_layout(G_meter, seed=42, k=1.2)
true_col  = [COLORS[true_phases[i]] for i in range(len(load_names))]
pred_col  = [COLORS[pred_phases[i]] for i in range(len(load_names))]
wrong     = [i for i in np.where(test_mask)[0] if true_phases[i] != pred_phases[i]]
n_wrong   = len(wrong)
n_test    = test_mask.sum()
test_acc  = (n_test - n_wrong) / n_test * 100

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
fig.patch.set_facecolor("#F0EFE9")
for ax in (ax1, ax2): ax.set_facecolor("#F0EFE9"); ax.axis("off")

def draw_graph(ax, node_colors, title, wrong_nodes):
    nx.draw_networkx_edges(G_meter, pos, ax=ax, edge_color="#BBBBBB", width=0.8, alpha=0.7)
    nx.draw_networkx_nodes(G_meter, pos, ax=ax, node_color=node_colors,
                           node_size=220, linewidths=0.5, edgecolors="#888888")
    if wrong_nodes:
        nx.draw_networkx_nodes(G_meter, pos, nodelist=wrong_nodes, ax=ax,
                               node_color=[node_colors[i] for i in wrong_nodes],
                               node_size=280, linewidths=2.5, edgecolors="black")
    nx.draw_networkx_labels(G_meter, pos, ax=ax,
                            labels={i: load_names[i] for i in range(len(load_names))},
                            font_size=4.5, font_color="#222222")
    ax.set_title(title, fontsize=13, pad=10)

draw_graph(ax1, true_col, "TRUE phase (ground truth)", wrong)
draw_graph(ax2, pred_col, "GNN-PREDICTED phase", wrong)
fig.suptitle(f"Phase identification: true vs predicted  |  Test accuracy: {test_acc:.1f}%"
             f"  ({n_wrong} misclassified out of {n_test} test loads)",
             fontsize=13, y=0.97)

patches = [mpatches.Patch(color=COLORS[p], label=f"Phase {p}") for p in "ABC"]
misc    = mpatches.Patch(facecolor="gray", edgecolor="black", linewidth=2,
                          label="Misclassified (test set)")
fig.legend(handles=patches + [misc], loc="lower center", ncol=4,
           fontsize=11, frameon=True, bbox_to_anchor=(0.5, 0.01))
fig.tight_layout(rect=[0, 0.05, 1, 0.97])
fig.savefig(f"{OUT_DIR}/figures/true_vs_predicted.png", dpi=150, bbox_inches="tight")
plt.close(fig); print("Saved: true_vs_predicted.png")
print(f"\nAll 5 figures saved to: {OUT_DIR}/figures/")
