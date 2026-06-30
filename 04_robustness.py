"""
04_robustness.py
================
Robustness sweeps for the phase identification GNN vs baseline.

THREE SWEEPS:
   1. Noise     — add Gaussian noise (σ = 0, 0.005, 0.01, 0.02, 0.03) to voltages
   2. Dropout   — randomly zero out meter readings (0%, 10%, 20%, 30%, 40%)
   3. Window    — train/evaluate on shorter observation windows (365, 30, 7, 3 days)

Each condition is repeated over 5 random seeds → reports mean ± std accuracy.
This shows how gracefully each method degrades under real-world imperfections.

RUN AFTER: 01_build_dataset.py  and  03_train_gnn.py
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from sklearn.cluster import SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR = r"D:\phase_id_project\phase_id_project"   # folder containing all 4 CSV files
OUT_DIR  = r"D:\phase_id_project\phase_id_project\outputs"
SEEDS    = [42, 1, 2, 3, 4]
N_PCA    = 20
HIDDEN   = 32
EPOCHS   = 300
LR       = 0.01
WD       = 5e-4
PATIENCE = 40

# ─────────────────────────────────────────────────────────────────────────────
# Load base data
# ─────────────────────────────────────────────────────────────────────────────
base_data = torch.load(os.path.join(OUT_DIR, "dataset_phaseID.pt"), weights_only=False)
volt_df   = pd.read_csv(os.path.join(DATA_DIR, "voltage_timeseries_30d.csv"))

load_names = base_data.load_names
y_int      = base_data.y.numpy()
edge_index = base_data.edge_index
V_base     = volt_df[load_names].values.T.astype(np.float64)   # (91, T)
T_full     = V_base.shape[1]   # 35040 timesteps (30 days × 1440 min)


# ─────────────────────────────────────────────────────────────────────────────
# Helper: build PCA features from a voltage matrix
# ─────────────────────────────────────────────────────────────────────────────
def build_features(V, seed=42):
    """Detrend → standardize → PCA (20 components)."""
    V = V - V.mean(axis=0, keepdims=True)           # detrend
    V = StandardScaler().fit_transform(V.T).T       # standardize
    pca = PCA(n_components=N_PCA, random_state=seed)
    return pca.fit_transform(V)                      # (91, 20)


# ─────────────────────────────────────────────────────────────────────────────
# Helper: train GNN and return test accuracy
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


def run_gnn(X_np, y, edge_index, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.40, random_state=seed, stratify=y)
    va, te  = train_test_split(tmp, test_size=0.50, random_state=seed, stratify=y[tmp])

    def mask(ix):
        m = torch.zeros(len(y), dtype=torch.bool); m[ix] = True; return m

    X = torch.tensor(X_np, dtype=torch.float)
    mu = X[mask(tr)].mean(0, keepdim=True)
    sd = X[mask(tr)].std(0, keepdim=True) + 1e-9
    X  = (X - mu) / sd

    y_t  = torch.tensor(y, dtype=torch.long)
    cnt  = torch.bincount(y_t[mask(tr)], minlength=3).float()
    wts  = cnt.sum() / (3.0 * cnt)

    data = Data(x=X, edge_index=edge_index, y=y_t,
                train_mask=mask(tr), val_mask=mask(va), test_mask=mask(te))

    model = SAGE(X.shape[1], HIDDEN)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    best_val, best_state, wait = 0.0, None, 0

    for epoch in range(EPOCHS):
        model.train(); opt.zero_grad()
        out  = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask], weight=wts)
        loss.backward(); opt.step()

        model.eval()
        with torch.no_grad():
            pred    = model(data.x, data.edge_index).argmax(1)
            val_acc = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item()
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(data.x, data.edge_index).argmax(1)
    return accuracy_score(y[mask(te).numpy()], pred[mask(te)].numpy())


# ─────────────────────────────────────────────────────────────────────────────
# Helper: run spectral clustering baseline and return test accuracy
# ─────────────────────────────────────────────────────────────────────────────
def run_baseline(V, y, seed):
    np.random.seed(seed)
    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.40, random_state=seed, stratify=y)
    _, te   = train_test_split(tmp, test_size=0.50, random_state=seed, stratify=y[tmp])

    Vd   = V - V.mean(axis=0, keepdims=True)
    Vd   = Vd / (Vd.std(axis=1, keepdims=True) + 1e-9)
    corr = np.corrcoef(Vd)
    aff  = np.clip((corr + 1.0) / 2.0, 0, 1)
    np.fill_diagonal(aff, 1.0)

    cid  = SpectralClustering(3, affinity="precomputed",
                              random_state=seed,
                              assign_labels="discretize").fit_predict(aff)
    M    = np.zeros((3, 3), dtype=int)
    for i in tr:
        M[cid[i], y[i]] += 1
    row, col = linear_sum_assignment(-M)
    c2p      = {r: c for r, c in zip(row, col)}
    pred     = np.array([c2p[c] for c in cid])
    return accuracy_score(y[te], pred[te])


# ─────────────────────────────────────────────────────────────────────────────
# SWEEP 1 — Gaussian noise on voltages
# ─────────────────────────────────────────────────────────────────────────────
noise_levels = [0.0, 0.005, 0.01, 0.02, 0.03]
rows = []
for sigma in noise_levels:
    gnn_accs, base_accs = [], []
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        V   = V_base + rng.randn(*V_base.shape) * sigma
        X   = build_features(V, seed)
        gnn_accs.append(run_gnn(X, y_int, edge_index, seed))
        base_accs.append(run_baseline(V, y_int, seed))
    rows.append(dict(sweep="noise", value=sigma,
                     gnn_mean=np.mean(gnn_accs), gnn_std=np.std(gnn_accs),
                     base_mean=np.mean(base_accs), base_std=np.std(base_accs)))
    print(f"Noise σ={sigma:.3f}  GNN={np.mean(gnn_accs)*100:.1f}±{np.std(gnn_accs)*100:.1f}%  "
          f"Base={np.mean(base_accs)*100:.1f}±{np.std(base_accs)*100:.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# SWEEP 2 — Meter dropout (randomly zero out readings)
# ─────────────────────────────────────────────────────────────────────────────
dropout_rates = [0.0, 0.1, 0.2, 0.3, 0.4]
for rate in dropout_rates:
    gnn_accs = []
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        V   = V_base.copy()
        mask_do = rng.rand(*V.shape) < rate
        V[mask_do] = 0.0
        X = build_features(V, seed)
        gnn_accs.append(run_gnn(X, y_int, edge_index, seed))
    rows.append(dict(sweep="dropout", value=rate,
                     gnn_mean=np.mean(gnn_accs), gnn_std=np.std(gnn_accs),
                     base_mean=None, base_std=None))
    print(f"Dropout {rate*100:.0f}%  GNN={np.mean(gnn_accs)*100:.1f}±{np.std(gnn_accs)*100:.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# SWEEP 3 — Shorter observation windows
# ─────────────────────────────────────────────────────────────────────────────
MINS_PER_DAY = 1440
windows = {365: T_full, 30: 30*MINS_PER_DAY, 7: 7*MINS_PER_DAY, 3: 3*MINS_PER_DAY}
for days, T_win in windows.items():
    T_use = min(T_win, T_full)
    V_win = V_base[:, :T_use]
    gnn_accs, base_accs = [], []
    for seed in SEEDS:
        X = build_features(V_win, seed)
        gnn_accs.append(run_gnn(X, y_int, edge_index, seed))
        base_accs.append(run_baseline(V_win, y_int, seed))
    rows.append(dict(sweep="window_days", value=days,
                     gnn_mean=np.mean(gnn_accs), gnn_std=np.std(gnn_accs),
                     base_mean=np.mean(base_accs), base_std=np.std(base_accs)))
    print(f"Window {days}d  GNN={np.mean(gnn_accs)*100:.1f}±{np.std(gnn_accs)*100:.1f}%  "
          f"Base={np.mean(base_accs)*100:.1f}±{np.std(base_accs)*100:.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# Save
# ─────────────────────────────────────────────────────────────────────────────
df = pd.DataFrame(rows)
os.makedirs(os.path.join(OUT_DIR, "results"), exist_ok=True)
out_csv = os.path.join(OUT_DIR, "results", "robustness.csv")
df.to_csv(out_csv, index=False)
print(f"\nSaved: {out_csv}")
print(df.to_string(index=False))
