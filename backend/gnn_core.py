"""
GNN Social Network Analysis - Core Module
Problem: Friend Recommendation in a Social Network
Uses: NetworkX for graph construction and matrix computation
      Manual GCN implementation (no PyTorch dependency required)
"""

import networkx as nx
import numpy as np
import json
from scipy.sparse import csr_matrix

# ─────────────────────────────────────────────
# 1. SOCIAL NETWORK DEFINITION
# ─────────────────────────────────────────────

# Nodes: Users in the social network
# Problem: Friend Recommendation System
# Each node has features: [age_group, interests_count, posts_per_week, account_age_years]

USERS = {
    0: {"name": "Alice",   "age_group": 0.8, "interests": 0.9, "activity": 0.7, "tenure": 0.9},
    1: {"name": "Bob",     "age_group": 0.6, "interests": 0.7, "activity": 0.5, "tenure": 0.8},
    2: {"name": "Carol",   "age_group": 0.7, "interests": 0.8, "activity": 0.9, "tenure": 0.6},
    3: {"name": "David",   "age_group": 0.5, "interests": 0.6, "activity": 0.4, "tenure": 0.7},
    4: {"name": "Eve",     "age_group": 0.9, "interests": 0.5, "activity": 0.8, "tenure": 0.5},
    5: {"name": "Frank",   "age_group": 0.4, "interests": 0.9, "activity": 0.6, "tenure": 0.4},
    6: {"name": "Grace",   "age_group": 0.6, "interests": 0.7, "activity": 0.9, "tenure": 0.9},
    7: {"name": "Henry",   "age_group": 0.7, "interests": 0.4, "activity": 0.3, "tenure": 0.3},
}

# Edges: Friendship connections
# Edge features: [interaction_strength, common_friends_ratio, message_frequency]
FRIENDSHIPS = [
    (0, 1, {"strength": 0.9, "common": 0.7, "messages": 0.8}),
    (0, 2, {"strength": 0.7, "common": 0.5, "messages": 0.6}),
    (0, 3, {"strength": 0.5, "common": 0.4, "messages": 0.3}),
    (1, 2, {"strength": 0.8, "common": 0.6, "messages": 0.7}),
    (1, 4, {"strength": 0.6, "common": 0.3, "messages": 0.5}),
    (2, 5, {"strength": 0.7, "common": 0.5, "messages": 0.6}),
    (3, 6, {"strength": 0.9, "common": 0.8, "messages": 0.9}),
    (4, 5, {"strength": 0.4, "common": 0.2, "messages": 0.3}),
    (5, 6, {"strength": 0.8, "common": 0.7, "messages": 0.8}),
    (6, 7, {"strength": 0.5, "common": 0.3, "messages": 0.4}),
    (0, 6, {"strength": 0.3, "common": 0.2, "messages": 0.2}),
]


def build_graph():
    G = nx.Graph()
    for node_id, attrs in USERS.items():
        G.add_node(node_id, **attrs)
    for u, v, attrs in FRIENDSHIPS:
        G.add_edge(u, v, **attrs)
    return G


# ─────────────────────────────────────────────
# 2. MATRIX COMPUTATIONS
# ─────────────────────────────────────────────

def compute_adjacency_matrix(G):
    """A[i][j] = 1 if edge exists between i and j"""
    n = len(G.nodes)
    A = np.zeros((n, n), dtype=int)
    for u, v in G.edges():
        A[u][v] = 1
        A[v][u] = 1
    return A

def compute_incidence_matrix(G):
    """B[i][e] = 1 if node i is incident to edge e"""
    nodes = sorted(G.nodes())
    edges = list(G.edges())
    n, m = len(nodes), len(edges)
    B = np.zeros((n, m), dtype=int)
    for e_idx, (u, v) in enumerate(edges):
        B[u][e_idx] = 1
        B[v][e_idx] = 1
    return B, edges

def compute_degree_matrix(G):
    """D[i][i] = degree of node i"""
    n = len(G.nodes)
    D = np.zeros((n, n), dtype=int)
    for node in G.nodes():
        D[node][node] = G.degree(node)
    return D

def compute_laplacian_matrix(A, D):
    """L = D - A"""
    return D - A

def compute_normalized_laplacian(A, D):
    """L_norm = D^{-1/2} L D^{-1/2}"""
    n = D.shape[0]
    D_inv_sqrt = np.zeros_like(D, dtype=float)
    for i in range(n):
        if D[i][i] > 0:
            D_inv_sqrt[i][i] = 1.0 / np.sqrt(D[i][i])
    L = D - A
    return D_inv_sqrt @ L @ D_inv_sqrt


# ─────────────────────────────────────────────
# 3. MANUAL GCN NODE EMBEDDING
# ─────────────────────────────────────────────

def get_node_features(G):
    """Build feature matrix X: shape [N, 4]"""
    n = len(G.nodes)
    X = np.zeros((n, 4))
    for node_id in sorted(G.nodes()):
        data = G.nodes[node_id]
        X[node_id] = [
            data.get("age_group", 0),
            data.get("interests", 0),
            data.get("activity", 0),
            data.get("tenure", 0),
        ]
    return X

def gcn_layer(A, X, W):
    """
    GCN Layer: H = ReLU(D^{-1/2} A_hat D^{-1/2} X W)
    A_hat = A + I (self-loops)
    """
    n = A.shape[0]
    A_hat = A + np.eye(n)
    # Degree of A_hat
    D_hat = np.diag(A_hat.sum(axis=1))
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D_hat)))
    A_norm = D_inv_sqrt @ A_hat @ D_inv_sqrt
    # Linear transform + aggregate
    out = A_norm @ X @ W
    # ReLU
    return np.maximum(0, out)

def compute_node_embeddings(G, target_node=0):
    """
    2-layer GCN for node embeddings
    Returns embeddings for all nodes + computational graph for target_node
    """
    np.random.seed(42)
    A = compute_adjacency_matrix(G)
    X = get_node_features(G)

    n, in_features = X.shape
    hidden_dim = 8
    out_dim = 4

    # Random weight matrices (in real GNN these are learned)
    W1 = np.random.randn(in_features, hidden_dim) * 0.5
    W2 = np.random.randn(hidden_dim, out_dim) * 0.5

    # Layer 1
    H1 = gcn_layer(A, X, W1)
    # Layer 2
    H2 = gcn_layer(A, H1, W2)

    # Computational graph for target node
    neighbors = list(G.neighbors(target_node))
    n_hat = A + np.eye(n)
    D_hat = np.diag(n_hat.sum(axis=1))
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D_hat)))
    A_norm = D_inv_sqrt @ n_hat @ D_inv_sqrt

    comp_graph = {
        "target_node": target_node,
        "target_name": USERS[target_node]["name"],
        "neighbors": neighbors,
        "neighbor_names": [USERS[nb]["name"] for nb in neighbors],
        "layer1_weights": W1.tolist(),
        "layer2_weights": W2.tolist(),
        "agg_coefficients_layer1": {
            nb: float(A_norm[target_node][nb]) for nb in [target_node] + neighbors
        },
        "input_features": X[target_node].tolist(),
        "hidden_repr": H1[target_node].tolist(),
        "output_embedding": H2[target_node].tolist(),
        "all_embeddings": H2.tolist(),
    }

    return H2, comp_graph


# ─────────────────────────────────────────────
# 4. GRAPH STATISTICS
# ─────────────────────────────────────────────

def compute_graph_stats(G):
    return {
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "density": round(nx.density(G), 4),
        "avg_clustering": round(nx.average_clustering(G), 4),
        "is_connected": nx.is_connected(G),
        "diameter": nx.diameter(G) if nx.is_connected(G) else None,
        "avg_degree": round(sum(dict(G.degree()).values()) / G.number_of_nodes(), 2),
        "degree_sequence": sorted([d for _, d in G.degree()], reverse=True),
        "centrality": {
            USERS[n]["name"]: round(v, 4)
            for n, v in nx.betweenness_centrality(G).items()
        },
        "pagerank": {
            USERS[n]["name"]: round(v, 4)
            for n, v in nx.pagerank(G).items()
        }
    }


# ─────────────────────────────────────────────
# 5. FULL ANALYSIS RUNNER
# ─────────────────────────────────────────────

def run_full_analysis():
    G = build_graph()
    A = compute_adjacency_matrix(G)
    D = compute_degree_matrix(G)
    B, edges = compute_incidence_matrix(G)
    L = compute_laplacian_matrix(A, D)
    L_norm = compute_normalized_laplacian(A, D)
    X = get_node_features(G)
    embeddings, comp_graph = compute_node_embeddings(G, target_node=0)
    stats = compute_graph_stats(G)

    node_labels = [USERS[i]["name"] for i in sorted(USERS.keys())]
    edge_labels = [f"{USERS[u]['name']}-{USERS[v]['name']}" for u, v in edges]

    return {
        "nodes": [
            {
                "id": nid,
                "name": USERS[nid]["name"],
                "features": {
                    "age_group": USERS[nid]["age_group"],
                    "interests_count": USERS[nid]["interests"],
                    "activity_score": USERS[nid]["activity"],
                    "tenure_years": USERS[nid]["tenure"],
                },
                "degree": G.degree(nid),
            }
            for nid in sorted(USERS.keys())
        ],
        "edges": [
            {
                "source": u,
                "target": v,
                "source_name": USERS[u]["name"],
                "target_name": USERS[v]["name"],
                "features": {
                    "interaction_strength": data["strength"],
                    "common_friends_ratio": data["common"],
                    "message_frequency": data["messages"],
                },
            }
            for u, v, data in G.edges(data=True)
        ],
        "matrices": {
            "adjacency": {
                "data": A.tolist(),
                "labels": node_labels,
                "description": "A[i][j] = 1 if users i and j are friends",
            },
            "incidence": {
                "data": B.tolist(),
                "row_labels": node_labels,
                "col_labels": edge_labels,
                "description": "B[i][e] = 1 if user i is in edge e",
            },
            "degree": {
                "data": D.tolist(),
                "labels": node_labels,
                "description": "D[i][i] = number of friends of user i",
            },
            "laplacian": {
                "data": L.tolist(),
                "labels": node_labels,
                "description": "L = D - A (captures graph structure)",
            },
            "normalized_laplacian": {
                "data": [[round(v, 4) for v in row] for row in L_norm.tolist()],
                "labels": node_labels,
                "description": "L_norm = D^{-1/2} L D^{-1/2}",
            },
        },
        "node_features": {
            "matrix": X.tolist(),
            "labels": node_labels,
            "feature_names": ["age_group", "interests_count", "activity_score", "tenure_years"],
        },
        "embeddings": {
            "matrix": embeddings.tolist(),
            "labels": node_labels,
            "dim": 4,
        },
        "computational_graph": comp_graph,
        "stats": stats,
    }


if __name__ == "__main__":
    result = run_full_analysis()
    print(json.dumps(result, indent=2))
