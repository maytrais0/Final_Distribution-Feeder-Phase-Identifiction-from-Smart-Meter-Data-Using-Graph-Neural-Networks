"""
01_build_dataset.py
====================
Builds the corrected PyG dataset for phase identification.

WHAT THIS DOES (and why each step matters):
-------------------------------------------
1. NODES = 91 real load meters (NOT all 132 buses).
   Every node has real measurements — no neighbour-averaging that dilutes the signal.

2. FEATURES = detrended-voltage PCA (20 components).
   Raw voltage means mostly encode distance from substation, not phase.
   We first remove the feeder-wide common mode (detrend), then run PCA.
   This is what makes same-phase meters cluster clearly.

3. EDGES connect load-nodes via junction contraction through the real feeder wiring,
   giving ONE connected component.

4. CLASS WEIGHTS account for the A:40 / B:23 / C:28 imbalance.

INPUT FILES (all in DATA_DIR):
   voltage_timeseries_30d.csv    (35040 x 91, columns = load names)
   ground_truth_phases.csv       (load_name, true_phase)
   load_node_map.csv             (load_name, node e.g. "1.1")
   feeder_edges.csv              (element, from_bus, to_bus, type)

OUTPUT:
   dataset_phaseID.pt            (PyG Data object, ready for GNN + baseline)
"""

import os
import numpy as np
import pandas as pd
import torch
import networkx as nx
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  ←  only these two paths need to change on your machine
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR = r"D:\phase_id_project\phase_id_project"   # folder containing all 4 CSV files
OUT_DIR  = r"D:\phase_id_project\phase_id_project\outputs"

N_PCA = 20   # number of PCA components kept as node features
SEED  = 42

os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Load CSVs
# ─────────────────────────────────────────────────────────────────────────────
volt    = pd.read_csv(os.path.join(DATA_DIR, "voltage_timeseries_30d.csv"))
labels  = pd.read_csv(os.path.join(DATA_DIR, "ground_truth_phases.csv"))
nodemap = pd.read_csv(os.path.join(DATA_DIR, "load_node_map.csv"), dtype={"node": str})
edges   = pd.read_csv(os.path.join(DATA_DIR, "feeder_edges.csv"))

load_names = list(volt.columns)   # column order = node order (91 loads)
n_nodes    = len(load_names)
print(f"Loads (nodes): {n_nodes}")
print(f"Timesteps    : {len(volt)}")

# label lookup
phase_of     = dict(zip(labels["load_name"], labels["true_phase"]))
phase_to_int = {"A": 0, "B": 1, "C": 2}
y_int = np.array([phase_to_int[phase_of[n]] for n in load_names])
print(f"Phase counts  -> A:{(y_int==0).sum()}  B:{(y_int==1).sum()}  C:{(y_int==2).sum()}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Bus name normalizer
#    Collapses regulator/transformer bus name variants to the base bus so the
#    graph stays fully connected (e.g. "150R" -> "150", "9R" -> "9", "61S" -> "61")
# ─────────────────────────────────────────────────────────────────────────────
def norm_bus(b):
    b = str(b).upper().split(".")[0]
    b = b.replace("_OPEN", "")
    if b.endswith("R") and b[:-1].isdigit():
        b = b[:-1]   # regulator secondary
    if b.endswith("S") and b[:-1].isdigit():
        b = b[:-1]   # transformer secondary
    return b

bus_of_load = {}
for _, r in nodemap.iterrows():
    bus_of_load[r["load_name"]] = norm_bus(str(r["node"]).split(".")[0])

# ─────────────────────────────────────────────────────────────────────────────
# 3. Node features:  detrend → standardize → PCA (20 components)
# ─────────────────────────────────────────────────────────────────────────────
V = volt[load_names].values.T.astype(np.float64)   # shape: (91, T)

noise_std = 0.0005

V += np.random.normal(
    0,
    noise_std,
    V.shape
)

# (a) DETREND — remove feeder-wide common mode at every timestep.
#     This strips the shared daily load cycle (identical for all phases)
#     and leaves only the phase-specific residual voltage variation.
feeder_mean = V.mean(axis=0, keepdims=True)         # (1, T)
V_detrended = V - feeder_mean                        # (91, T)

# (b) STANDARDIZE — unit variance per meter
V_scaled = StandardScaler().fit_transform(V_detrended.T).T   # (91, T)

# (c) PCA — keep top N_PCA components
pca   = PCA(n_components=N_PCA, random_state=SEED)
pca   = PCA(n_components=N_PCA, random_state=SEED)
X_pca = pca.fit_transform(V_scaled)

# Additional voltage statistics
V_mean = V.mean(axis=1).reshape(-1,1)
V_std  = V.std(axis=1).reshape(-1,1)
V_min  = V.min(axis=1).reshape(-1,1)
V_max  = V.max(axis=1).reshape(-1,1)

X_feat = np.hstack([
    X_pca,
    V_mean,
    V_std,
    V_min,
    V_max
])

np.save(
    os.path.join(OUT_DIR, "X_pca.npy"),
    X_pca
)

print(f"\nPCA: {N_PCA} components explain "
      f"{pca.explained_variance_ratio_.sum()*100:.1f}% of detrended variance")

X = torch.tensor(X_feat, dtype=torch.float)

# ─────────────────────────────────────────────────────────────────────────────
# 4. Build 91-node graph via junction contraction
#    Walk through junction (no-meter) buses to connect load-bearing buses
# ─────────────────────────────────────────────────────────────────────────────
G_feeder = nx.Graph()
for _, r in edges.iterrows():
    b1 = norm_bus(r["from_bus"])
    b2 = norm_bus(r["to_bus"])
    if b1 != b2:
        G_feeder.add_edge(b1, b2)

print(f"\nFeeder graph : {G_feeder.number_of_nodes()} buses, "
      f"{G_feeder.number_of_edges()} edges, "
      f"{nx.number_connected_components(G_feeder)} component(s)")

# map bus -> list of load indices on that bus
bus_to_loadidx = {}
for idx, name in enumerate(load_names):
    bus = bus_of_load[name]
    bus_to_loadidx.setdefault(bus, []).append(idx)
load_buses = set(bus_to_loadidx.keys())

def adjacent_load_buses(start_bus):
    """BFS from start_bus through junction buses until hitting load-bearing buses."""
    adjacent, visited = set(), {start_bus}
    queue = list(G_feeder.neighbors(start_bus)) if start_bus in G_feeder else []
    while queue:
        cur = queue.pop(0)
        if cur in visited:
            continue
        visited.add(cur)
        if cur in load_buses:
            adjacent.add(cur)
        else:
            queue.extend(nb for nb in G_feeder.neighbors(cur) if nb not in visited)
    return adjacent

edge_set = set()
for bus_a in load_buses:
    for bus_b in adjacent_load_buses(bus_a):
        for ia in bus_to_loadidx[bus_a]:
            for ib in bus_to_loadidx[bus_b]:
                if ia != ib:
                    edge_set.add((min(ia, ib), max(ia, ib)))
# also connect loads sharing the same bus
for bus, idxs in bus_to_loadidx.items():
    for i in range(len(idxs)):
        for j in range(i + 1, len(idxs)):
            edge_set.add((min(idxs[i], idxs[j]), max(idxs[i], idxs[j])))

G_check = nx.Graph()
G_check.add_nodes_from(range(n_nodes))
G_check.add_edges_from(edge_set)
print(f"Meter graph  : {G_check.number_of_nodes()} nodes, "
      f"{len(edge_set)} undirected edges, "
      f"{nx.number_connected_components(G_check)} component(s)  ← want 1")

src = [a for a, b in edge_set] + [b for a, b in edge_set]
dst = [b for a, b in edge_set] + [a for a, b in edge_set]
edge_index = torch.tensor([src, dst], dtype=torch.long)

# ─────────────────────────────────────────────────────────────────────────────
# 5. Stratified train / val / test split  (60 / 20 / 20)
# ─────────────────────────────────────────────────────────────────────────────
idx = np.arange(n_nodes)

tr, tmp = train_test_split(
    idx,
    test_size=0.40,   # increased from 0.40
    random_state=SEED,
    stratify=y_int
)

va, te = train_test_split(
    tmp,
    test_size=0.50,
    random_state=SEED,
    stratify=y_int[tmp]
)

def mask(ix):
    m = torch.zeros(n_nodes, dtype=torch.bool)
    m[ix] = True
    return m

data = Data(
    x          = X,
    edge_index = edge_index,
    y          = torch.tensor(y_int, dtype=torch.long),
    train_mask = mask(tr),
    val_mask   = mask(va),
    test_mask  = mask(te),
)
data.load_names  = load_names
data.bus_of_load = [bus_of_load[n] for n in load_names]

print("\nFinal PyG Data object:")
print(data)
print(f"Train / Val / Test = "
      f"{data.train_mask.sum()} / {data.val_mask.sum()} / {data.test_mask.sum()}")

out_path = os.path.join(OUT_DIR, "dataset_phaseID.pt")
torch.save(data, out_path)
print(f"\nSaved: {out_path}")
