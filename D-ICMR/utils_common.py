"""
Common Utilities for DGCluster Enhanced Implementations
"""

import numpy as np
import random
import scipy as sp
import scipy.sparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim.lr_scheduler as lr_scheduler

from torch_geometric.datasets import Planetoid, Amazon, Coauthor
from torch_geometric.nn import GCNConv, GATConv, GINConv, SAGEConv

from sklearn.cluster import Birch
from sklearn.metrics.cluster import normalized_mutual_info_score
from sklearn.metrics import f1_score

import networkx as nx


# Output Redirection

class Tee:
    """Write to both stdout and a file simultaneously."""
    def __init__(self, filepath):
        self.file = open(filepath, 'w')
        self.stdout = sys.stdout

    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()


# Need sys import for Tee
import sys


"""
Intra/inter-cluster edge perturbation for graph clustering robustness
evaluation, following the protocol: for perturbation rate mu, remove
mu*|E| intra-cluster edges and add an equal number of new inter-cluster
edges.

Works with PyG-style undirected edge_index (each edge stored in both
directions) and true node labels y (needed to classify edges as intra-
or inter-cluster -- this uses ground-truth labels, standard for this
kind of controlled robustness study, not the model's own predictions).
"""
import torch
import numpy as np


def perturb_intra_inter_edges(edge_index, y, mu, seed=0, verbose=True):
    """
    edge_index : (2, |E|) LongTensor, undirected (each edge stored twice)
    y          : (N,) true cluster labels (LongTensor or array-like)
    mu         : perturbation rate in [0, 1]
    seed       : RNG seed, for reproducibility across mu sweeps

    Returns a new (2, |E'|) LongTensor edge_index, still undirected
    and duplicate-free, with exactly floor(mu*|E_undirected|) intra-
    cluster edges removed and the same number of new, previously-
    absent inter-cluster edges added.
    """
    rng = np.random.RandomState(seed)
    y_np = y.cpu().numpy() if torch.is_tensor(y) else np.asarray(y)
    N = len(y_np)

    # Reduce to the unique undirected edge set (row < col) so we don't
    # double-process the (i,j)/(j,i) duplicate PyG stores.
    row, col = edge_index[0].cpu().numpy(), edge_index[1].cpu().numpy()
    mask = row < col
    row, col = row[mask], col[mask]
    edge_set = set(zip(row.tolist(), col.tolist()))
    n_edges_undirected = len(edge_set)

    n_perturb = int(round(mu * n_edges_undirected))

    intra_edges = [(i, j) for (i, j) in edge_set if y_np[i] == y_np[j]]
    if n_perturb > len(intra_edges):
        raise ValueError(
            f"mu={mu} requests removing {n_perturb} intra-cluster edges, "
            f"but only {len(intra_edges)} exist ({n_edges_undirected} total "
            f"undirected edges). Reduce mu or check label assignment."
        )

    # ── Remove n_perturb random intra-cluster edges ──
    remove_idx = rng.choice(len(intra_edges), size=n_perturb, replace=False)
    edges_to_remove = {intra_edges[i] for i in remove_idx}
    remaining_edges = edge_set - edges_to_remove

    # ── Add n_perturb new, previously-absent inter-cluster edges ──
    added_edges = set()
    attempts, max_attempts = 0, max(1000, n_perturb * 200)
    while len(added_edges) < n_perturb and attempts < max_attempts:
        i, j = rng.randint(0, N, size=2)
        attempts += 1
        if i == j or y_np[i] == y_np[j]:
            continue
        a, b = (i, j) if i < j else (j, i)
        if (a, b) in remaining_edges or (a, b) in added_edges:
            continue
        added_edges.add((a, b))

    if len(added_edges) < n_perturb:
        print(f"[warn] mu={mu}: only found {len(added_edges)}/{n_perturb} "
              f"valid new inter-cluster edges after {attempts} attempts "
              f"(graph may be too dense, or too few distinct clusters, to "
              f"supply enough non-existing inter-cluster pairs).")

    final_edges = remaining_edges | added_edges

    # ── Rebuild a symmetric (undirected, PyG-style) edge_index ──
    final_edges = list(final_edges)
    row_new = [e[0] for e in final_edges] + [e[1] for e in final_edges]
    col_new = [e[1] for e in final_edges] + [e[0] for e in final_edges]
    new_edge_index = torch.tensor([row_new, col_new], dtype=torch.long)

    if verbose:
        print(f"mu={mu:.2f}: removed {len(edges_to_remove)} intra-cluster edges, "
              f"added {len(added_edges)} inter-cluster edges "
              f"({n_edges_undirected} -> {len(final_edges)} undirected edges)")

    return new_edge_index


# Dataset Loading

def load_dataset(dataset_name):
    if dataset_name == 'cora':
        return Planetoid(root='data', name="Cora")
    elif dataset_name == 'citeseer':
        return Planetoid(root='data', name="Citeseer")
    elif dataset_name == 'pubmed':
        return Planetoid(root='data', name="PubMed")
    elif dataset_name == 'computers':
        return Amazon(root='data', name='Computers')
    elif dataset_name == 'photo':
        return Amazon(root='data', name='Photo')
    elif dataset_name == 'coauthorcs':
        return Coauthor(root='data/Coauthor', name='CS')
    elif dataset_name == 'coauthorphysics':
        return Coauthor(root='data/Coauthor', name='Physics')
    else:
        raise NotImplementedError(f'Dataset: {dataset_name} not implemented.')


# GNN Model (Multi-Scale)

class GNN_MultiScale(nn.Module):
   
    def __init__(self, in_dim, out_dim, base_model='gcn'):
        super(GNN_MultiScale, self).__init__()
        if base_model == 'gcn':
            self.conv1 = GCNConv(in_dim, 256)
            self.conv2 = GCNConv(256, 128)
            self.conv3 = GCNConv(128, 64)
        elif base_model == 'gat':
            self.conv1 = GATConv(in_dim, 256)
            self.conv2 = GATConv(256, 128)
            self.conv3 = GATConv(128, 64)
        elif base_model == 'gin':
            self.conv1 = GINConv(nn.Linear(in_dim, 256))
            self.conv2 = GINConv(nn.Linear(256, 128))
            self.conv3 = GINConv(nn.Linear(128, 64))
        elif base_model == 'sage':
            self.conv1 = SAGEConv(in_dim, 256)
            self.conv2 = SAGEConv(256, 128)
            self.conv3 = SAGEConv(128, 64)

        # Multi-scale projection: concat(h1, h2, h3) = 256+128+64 = 448 -> out_dim
        self.proj = nn.Linear(448, out_dim)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        # Layer 1 (local structure)
        h1 = F.selu(self.conv1(x, edge_index))
        h1 = F.dropout(h1, training=self.training)

        # Layer 2 (meso structure)
        h2 = F.selu(self.conv2(h1, edge_index))
        h2 = F.dropout(h2, training=self.training)

        # Layer 3 (global structure)
        h3 = self.conv3(h2, edge_index)

        # Multi-scale concatenation: local + meso + global
        x = torch.cat([h1, h2, h3], dim=1)  # 448-dim

        # Project to output dimension
        x = self.proj(x)  # out_dim

        # Embedding transformations (key to DGCluster)
        # Step 1: Per-node sum normalization (Eq. 3 in paper) - BUG FIX
        x = x / (x.sum(dim=1, keepdim=True) + 1e-8)
        # Step 2: tanh activation (bounds to [-1, 1])
        x = (F.tanh(x)) ** 2  # tanh + square (bounds to positive space)
        # Step 3: L2 normalization (projects onto unit sphere)
        x = F.normalize(x)

        return x


# =============================================================================
# Metric Computation
# =============================================================================

def compute_fast_modularity(clusters, num_nodes, num_edges, torch_sparse_adj, degree, device):
    
    mx = max(clusters)
    M = np.zeros((num_nodes, mx + 1))
    for i in range(len(clusters)):
        M[i][clusters[i]] = 1
    M = torch.tensor(M).double().to(device)
    x = torch.matmul(torch.t(M), torch_sparse_adj.double())
    x = torch.trace(torch.matmul(x, M))
    y = torch.matmul(torch.t(M), degree.double())
    y = torch.trace(torch.matmul(torch.t(y.unsqueeze(dim=0)), y.unsqueeze(dim=0)))
    y = y / (2 * num_edges)
    return ((x - y) / (2 * num_edges)).item()


def compute_nmi(clusters, labels):
    
    return normalized_mutual_info_score(clusters, labels)


def compute_conductance(clusters, Graph):
    
    comms = [[] for _ in range(max(clusters) + 1)]
    for i in range(len(clusters)):
        comms[clusters[i]].append(i)
    conductance = []
    for com in comms:
        try:
            conductance.append(nx.conductance(Graph, com, weight='weight'))
        except Exception:
            continue
    return conductance


def sample_f1_score(test_data, clusters, num_nodes):
    
    k = 10
    res = 0
    for _ in range(k):
        s = random.sample(range(0, num_nodes), min(1000, num_nodes))
        mx = max(clusters)
        s_clusters = clusters[s]
        MM = np.zeros((len(s_clusters), mx + 1))
        for i in range(len(s_clusters)):
            MM[i][s_clusters[i]] = 1
        MM = torch.matmul(torch.tensor(MM), torch.t(torch.tensor(MM))).flatten()
        labels = test_data.y.squeeze()
        mx = max(labels)
        s_labels = labels[s]
        CM = np.zeros((len(s_labels), mx + 1))
        for i in range(len(s_labels)):
            CM[i][s_labels[i]] = 1
        CM = torch.matmul(torch.tensor(CM), torch.t(torch.tensor(CM))).flatten()
        res += f1_score(CM, MM)
    return res / k


# Sparse Matrix Conversion

def convert_scipy_to_torch_sparse(sp_adj):
    """Convert a scipy sparse matrix to a PyTorch sparse tensor."""
    sp_adj = sp_adj.tocoo()
    indices = torch.tensor(np.vstack((sp_adj.row, sp_adj.col)))
    return torch.sparse_coo_tensor(indices, torch.tensor(sp_adj.data), size=sp_adj.shape)


# Loss Functions ( Baseline)

def modularity_loss(s_output, s_adj, s_degree, num_nodes, num_edges, device):
    sample_size = s_output.shape[0]
    # Tr(X^T A X): actual intra-cluster edges
    x = torch.matmul(torch.t(s_output).double(), s_adj.double().to(device))
    x = torch.trace(torch.matmul(x, s_output.double()))
    # Tr(X^T d d^T X) / (2m): expected edges under null model
    y = torch.matmul(torch.t(s_output).double(), s_degree.double().to(device))
    y = (y ** 2).sum() / (2 * num_edges)
    scaling = num_nodes ** 2 / (sample_size ** 2)
    return -((x - y) / (2 * num_edges)) * scaling


def auxiliary_loss(output, s, oh_labels):

    sample_size = len(s)
    out = output[s, :].float()
    C = oh_labels[s, :].float()
    t1 = torch.trace(torch.matmul(torch.matmul(torch.t(C), C), torch.matmul(torch.t(C), C)))
    t2 = torch.trace(torch.matmul(torch.matmul(torch.t(out), out), torch.matmul(torch.t(out), out)))
    t3 = torch.trace(torch.matmul(torch.matmul(torch.t(out), C), torch.t(torch.matmul(torch.t(out), C))))
    return 1 / (sample_size ** 2) * (t1 + t2 - 2 * t3)


def regularization_loss(output, s):
    out = output[s, :]
    ss = (out.sum(dim=0) ** 2).sum()
    avg_sim = 1 / (len(s) ** 2) * ss
    return avg_sim ** 2


# Training

def train_model(model, optimizer, data, sparse_adj, degree, oh_labels, 
                num_nodes, num_edges, device, epochs, lam, alp, 
                extra_loss_fn=None, extra_loss_weight=0.0):
    
    scheduler = lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.1, total_iters=epochs)
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(data)
        
        # Standard losses (L1 + L2 + L3)
        sample_size = int(1 * num_nodes)
        s = random.sample(range(0, num_nodes), sample_size)
        s_output = out[s, :]
        s_adj = convert_scipy_to_torch_sparse(sparse_adj[s, :][:, s])
        s_degree = degree[s]
        
        m_loss = modularity_loss(s_output, s_adj, s_degree, num_nodes, num_edges, device)
        aux_loss = lam * auxiliary_loss(out, s, oh_labels)
        reg_loss = alp * regularization_loss(out, s)
        
        loss = m_loss + aux_loss + reg_loss
        
        # Extra loss (e.g., contrastive)
        if extra_loss_fn is not None and extra_loss_weight > 0:
            extra = extra_loss_fn(out, data)
            loss = loss + extra_loss_weight * extra
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        optimizer.step()
        scheduler.step()


# Dataset Configuration

DATASETS = ['citeseer', 'pubmed', 'computers', 'photo']

DATASET_NAMES = {
    'cora': 'Cora', 'citeseer': 'CiteSeer', 'pubmed': 'PubMed',
    'computers': 'Amazon PC', 'photo': 'Amazon Photo',
    'coauthorcs': 'Coauthor CS', 'coauthorphysics': 'Coauthor PHY'
}

LAMBDAS = [0.0, 0.2, 0.8]
SEEDS = [0, 1, 2, 3, 4]
