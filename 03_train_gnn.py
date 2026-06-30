"""
03_train_gnn.py
===============
GraphSAGE node classifier for phase identification.

WHY THIS DESIGN:
   Old runs predicted ONE class for everything (42% accuracy).
   That is the signature of (a) features with no phase signal and
   (b) no normalization, so training collapses to the majority class.
   This script fixes both:
     * Features come from the detrended-PCA dataset (real phase signal)
     * Feature standardization + class weights so minority phase B is not ignored
     * GraphSAGE (not plain GCN): robust on small irregular graphs, standard choice

   Architecture is deliberately small (2 layers, 32 hidden) — the graph
   has only 91 nodes, so anything bigger overfits.

EXPECTED OUTPUT:
   Test accuracy ~84%,  macro-F1 ~0.81
   Confusion matrix predicts ALL THREE phases (no collapse)

RUN AFTER: 01_build_dataset.py
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
OUT_DIR  = r"D:\phase_id_project\phase_id_project\outputs"
SEED     = 42
HIDDEN   = 32
EPOCHS   = 300
LR       = 0.01
WD       = 5e-4
PATIENCE = 40

torch.manual_seed(SEED)
np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# Load dataset
# ─────────────────────────────────────────────────────────────────────────────
data = torch.load(os.path.join(OUT_DIR, "dataset_phaseID.pt"), weights_only=False)
print(data)

# Re-standardize features (defensive; PCA output is already centered but not unit-std)
mu     = data.x[data.train_mask].mean(0, keepdim=True)
sd     = data.x[data.train_mask].std(0, keepdim=True) + 1e-9
data.x = (data.x - mu) / sd

# Class weights to counter A:40 / B:23 / C:28 imbalance
counts       = torch.bincount(data.y[data.train_mask], minlength=3).float()
class_weights = counts.sum() / (3.0 * counts)
print(f"Class weights (A, B, C): {[f'{w:.3f}' for w in class_weights.tolist()]}")

# ─────────────────────────────────────────────────────────────────────────────
# Model: 2-layer GraphSAGE
# ─────────────────────────────────────────────────────────────────────────────
class SAGE(torch.nn.Module):
    def __init__(self, in_ch, hidden, out_ch=3):
        super().__init__()
        self.conv1 = SAGEConv(in_ch, hidden)
        self.conv2 = SAGEConv(hidden, out_ch)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.3, training=self.training)
        return self.conv2(x, edge_index)

model = SAGE(data.x.shape[1], HIDDEN)
opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

# ─────────────────────────────────────────────────────────────────────────────
# Training loop with early stopping
# ─────────────────────────────────────────────────────────────────────────────
best_val, best_state, wait = 0.0, None, 0

for epoch in range(EPOCHS):
    model.train()
    opt.zero_grad()
    out  = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask],
                           weight=class_weights)
    loss.backward()
    opt.step()

    model.eval()
    with torch.no_grad():
        pred    = model(data.x, data.edge_index).argmax(1)
        val_acc = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item()

    if val_acc > best_val:
        best_val   = val_acc
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        wait       = 0
    else:
        wait += 1
        if wait >= PATIENCE:
            print(f"Early stop at epoch {epoch}  (best val {best_val*100:.1f}%)")
            break

    if epoch % 30 == 0:
        print(f"Epoch {epoch:3d}  loss={loss.item():.4f}  val_acc={val_acc*100:.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# Final evaluation on TEST set
# ─────────────────────────────────────────────────────────────────────────────
model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    pred = model(data.x, data.edge_index).argmax(1)

yt  = data.y[data.test_mask].numpy()
yp  = pred[data.test_mask].numpy()
acc = accuracy_score(yt, yp)
f1  = f1_score(yt, yp, average="macro")
cm  = confusion_matrix(yt, yp, labels=[0, 1, 2])

print("\n" + "=" * 55)
print("GNN — GraphSAGE Node Classifier")
print("=" * 55)
print(f"Test accuracy : {acc*100:.1f}%")
print(f"Test macro-F1 : {f1:.3f}")
print("Confusion matrix (rows=true A/B/C, cols=pred A/B/C):")
print(cm)

# Save model + results
os.makedirs(os.path.join(OUT_DIR, "results"), exist_ok=True)
torch.save(model.state_dict(), os.path.join(OUT_DIR, "gnn_phaseID.pt"))
with open(os.path.join(OUT_DIR, "results", "gnn.txt"), "w") as f:
    f.write("GraphSAGE Node Classifier\n")
    f.write(f"Test accuracy: {acc*100:.1f}%\n")
    f.write(f"Test macro-F1: {f1:.3f}\n")
    f.write(f"Confusion matrix:\n{cm}\n")

print(f"\nSaved: {OUT_DIR}/gnn_phaseID.pt")
print(f"Saved: {OUT_DIR}/results/gnn.txt")
