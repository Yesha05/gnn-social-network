# ⬡ GNN Social Network Analysis
### Friend Recommendation System using Graph Neural Networks

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![NetworkX](https://img.shields.io/badge/NetworkX-3.x-orange)](https://networkx.org)
[![PyG](https://img.shields.io/badge/PyTorch_Geometric-2.x-red)](https://pyg.org)
[![DGL](https://img.shields.io/badge/DGL-1.x-green)](https://dgl.ai)
[![Flask](https://img.shields.io/badge/Flask-3.x-lightgrey)](https://flask.palletsprojects.com)

> **Reference:** [Analytics Vidhya — Getting Started with GNN Implementation](https://www.analyticsvidhya.com/blog/2024/03/getting-started-with-gnn-implementation/)

---

## Problem Statement

Build a **Friend Recommendation System** using a Graph Neural Network. Users are nodes, friendships are edges. A 2-layer GCN generates node embeddings that capture both user features and the graph structure — enabling high-quality friend recommendations.

---

## Project Structure

```
gnn-social-network/
├── backend/
│   ├── gnn_core.py          # NetworkX + NumPy GCN (no PyTorch needed)
│   ├── app.py               # Flask REST API
│   └── requirements.txt
├── frontend/
│   └── index.html           # Interactive dashboard
├── notebooks/
│   └── gnn_analysis.ipynb   # Full analysis with PyG + DGL
├── .github/
│   └── workflows/
│       └── ci.yml
└── README.md
```

---

## 1. Graph Definition

**Nodes (8 users):** Alice, Bob, Carol, David, Eve, Frank, Grace, Henry

**Node Features (4D):**
| Feature | Description |
|---------|-------------|
| `age_group` | Normalized age bracket [0,1] |
| `interests_count` | Number of interests [0,1] |
| `activity_score` | Posting frequency [0,1] |
| `tenure_years` | Account age [0,1] |

**Edges (11 friendships)**

**Edge Features (3D):**
| Feature | Description |
|---------|-------------|
| `interaction_strength` | Like/comment rate [0,1] |
| `common_friends_ratio` | Fraction of mutual friends [0,1] |
| `message_frequency` | DM rate [0,1] |

---

## 2. Matrices

### Adjacency Matrix (A)
`A[i][j] = 1` if users i and j are friends. **8×8 symmetric binary matrix.**

### Incidence Matrix (B)
`B[i][e] = 1` if user i participates in edge e. **8×11 binary matrix.**

### Degree Matrix (D)
Diagonal matrix where `D[i][i] = deg(vᵢ)`.

### Laplacian (L)
`L = D - A`  
- Positive semi-definite  
- `rank(L) = n - c` where c = connected components  

### Normalized Laplacian (L_norm)
`L_norm = D^{-½} L D^{-½}`  
Eigenvalues ∈ [0, 2], used in spectral GCN.

---

## 3. GCN Architecture

```
Input X (8×4)
     ↓
Layer 1: H¹ = ReLU(Â·X·W₁)    [4 → 8]
     ↓
Layer 2: H² = ReLU(Â·H¹·W₂)   [8 → 4]
     ↓
Node Embeddings H² (8×4)
```

Where `Â = D^{-½}(A+I)D^{-½}` (normalized adjacency with self-loops).

---

## Quick Start

### Backend (Python API)

```bash
cd backend
pip install -r requirements.txt
python app.py
# API available at http://localhost:5000
```

**API Endpoints:**
| Endpoint | Description |
|----------|-------------|
| `GET /api/analysis` | Full analysis JSON |
| `GET /api/nodes` | Node features |
| `GET /api/edges` | Edge features |
| `GET /api/matrices` | All 5 matrices |
| `GET /api/embeddings` | GCN node embeddings |
| `GET /api/computational-graph` | GCN forward pass for Alice |
| `GET /api/stats` | Graph statistics |

### Frontend

Open `frontend/index.html` in any browser — no server needed (data embedded).

### Jupyter Notebook

```bash
pip install jupyter networkx numpy scipy matplotlib
# For GNN frameworks:
pip install torch torch_geometric dgl
jupyter notebook notebooks/gnn_analysis.ipynb
```

---

## Graph Statistics

| Metric | Value |
|--------|-------|
| Nodes | 8 |
| Edges | 11 |
| Density | 0.3929 |
| Avg Clustering | 0.2708 |
| Diameter | 3 |
| Avg Degree | 2.75 |
| Top Centrality | Grace (0.381) |
| Top PageRank | Grace (0.1825) |

---

## License

MIT
