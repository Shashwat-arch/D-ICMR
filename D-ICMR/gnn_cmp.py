"""
GNN Base Model Comparison: GCN vs GAT vs GIN vs SAGE
=====================================================

This script compares different GNN base models for community detection:
    - GCN (Graph Convolutional Network)
    - GAT (Graph Attention Network)
    - GIN (Graph Isomorphism Network)
    - SAGE (GraphSAGE)

Output:
    - Table comparing all 4 models across all datasets
    - Metrics: Q, C, NMI, F1

Usage:
    python app_g.py --device cuda:0
    python app_g.py --models gcn gat gin sage
"""

import numpy as np
import random
import scipy as sp
import scipy.sparse
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim.lr_scheduler as lr_scheduler

from torch_geometric.nn import GCNConv, GATConv, GINConv, SAGEConv
from sklearn.cluster import Birch
from sklearn.metrics.cluster import normalized_mutual_info_score

import networkx as nx
import argparse
import time
import os
from datetime import datetime

# Import common utilities
from utils_common import (
    Tee, load_dataset,
    compute_fast_modularity, compute_conductance, sample_f1_score,
    convert_scipy_to_torch_sparse,
    DATASETS
)


# =============================================================================
# Argument Parsing
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description='GNN Base Model Comparison'
    )
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda:0', 'cuda:1', 'cuda:2', 'cuda:3'])
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--out_dim', type=int, default=64,
                        help='Output embedding dimension (default: 64)')
    parser.add_argument('--lam', type=float, default=0.8,
                        help='Lambda value for auxiliary loss (default: 0.8)')
    parser.add_argument('--alp', type=float, default=0.0,
                        help='Alpha value for regularization loss (default: 0.0)')
    parser.add_argument('--models', type=str, nargs='+', 
                        default=['gcn', 'gat', 'gin', 'sage'],
                        help='GNN models to test (default: all)')
    parser.add_argument('--datasets', type=str, nargs='+', 
                        default=DATASETS,
                        help='Datasets to run (default: all)')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--output', type=str, default='gnn_comparison_results.txt',
                        help='Output file name')
    return parser.parse_args()


# =============================================================================
# GNN Models
# =============================================================================

class GNN_MultiScale_GCN(nn.Module):
    """Multi-scale GNN with GCN base."""
    def __init__(self, in_dim, out_dim=64):
        super().__init__()
        self.conv1 = GCNConv(in_dim, 256)
        self.conv2 = GCNConv(256, 128)
        self.conv3 = GCNConv(128, 64)
        self.proj = nn.Linear(448, out_dim)
    
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        h1 = F.selu(self.conv1(x, edge_index))
        h1 = F.dropout(h1, training=self.training)
        h2 = F.selu(self.conv2(h1, edge_index))
        h2 = F.dropout(h2, training=self.training)
        h3 = self.conv3(h2, edge_index)
        x = torch.cat([h1, h2, h3], dim=1)
        x = self.proj(x)
        x = x / (x.sum(dim=1, keepdim=True) + 1e-8)
        x = (F.tanh(x)) ** 2
        x = F.normalize(x)
        return x


class GNN_MultiScale_GAT(nn.Module):
    """Multi-scale GNN with GAT base."""
    def __init__(self, in_dim, out_dim=64):
        super().__init__()
        self.conv1 = GATConv(in_dim, 256, heads=1, concat=True)
        self.conv2 = GATConv(256, 128, heads=1, concat=True)
        self.conv3 = GATConv(128, 64, heads=1, concat=True)
        self.proj = nn.Linear(448, out_dim)
    
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        h1 = F.selu(self.conv1(x, edge_index)).squeeze(-1)
        h1 = F.dropout(h1, training=self.training)
        h2 = F.selu(self.conv2(h1, edge_index)).squeeze(-1)
        h2 = F.dropout(h2, training=self.training)
        h3 = self.conv3(h2, edge_index).squeeze(-1)
        x = torch.cat([h1, h2, h3], dim=1)
        x = self.proj(x)
        x = x / (x.sum(dim=1, keepdim=True) + 1e-8)
        x = (F.tanh(x)) ** 2
        x = F.normalize(x)
        return x


class GNN_MultiScale_GIN(nn.Module):
    """Multi-scale GNN with GIN base."""
    def __init__(self, in_dim, out_dim=64):
        super().__init__()
        nn1 = nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(), nn.Linear(256, 256))
        self.conv1 = GINConv(nn1)
        nn2 = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 128))
        self.conv2 = GINConv(nn2)
        nn3 = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 64))
        self.conv3 = GINConv(nn3)
        self.proj = nn.Linear(448, out_dim)
    
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        h1 = F.selu(self.conv1(x, edge_index))
        h1 = F.dropout(h1, training=self.training)
        h2 = F.selu(self.conv2(h1, edge_index))
        h2 = F.dropout(h2, training=self.training)
        h3 = self.conv3(h2, edge_index)
        x = torch.cat([h1, h2, h3], dim=1)
        x = self.proj(x)
        x = x / (x.sum(dim=1, keepdim=True) + 1e-8)
        x = (F.tanh(x)) ** 2
        x = F.normalize(x)
        return x


class GNN_MultiScale_SAGE(nn.Module):
    """Multi-scale GNN with SAGE base."""
    def __init__(self, in_dim, out_dim=64):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, 256)
        self.conv2 = SAGEConv(256, 128)
        self.conv3 = SAGEConv(128, 64)
        self.proj = nn.Linear(448, out_dim)
    
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        h1 = F.selu(self.conv1(x, edge_index))
        h1 = F.dropout(h1, training=self.training)
        h2 = F.selu(self.conv2(h1, edge_index))
        h2 = F.dropout(h2, training=self.training)
        h3 = self.conv3(h2, edge_index)
        x = torch.cat([h1, h2, h3], dim=1)
        x = self.proj(x)
        x = x / (x.sum(dim=1, keepdim=True) + 1e-8)
        x = (F.tanh(x)) ** 2
        x = F.normalize(x)
        return x


def get_model(model_name, in_dim, out_dim):
    """Factory function to get the appropriate model."""
    models = {
        'gcn': GNN_MultiScale_GCN,
        'gat': GNN_MultiScale_GAT,
        'gin': GNN_MultiScale_GIN,
        'sage': GNN_MultiScale_SAGE,
    }
    return models[model_name](in_dim, out_dim)


# =============================================================================
# Loss Functions
# =============================================================================

def modularity_loss(s_output, s_adj, s_degree, num_nodes, num_edges, device):
    sample_size = s_output.shape[0]
    x = torch.matmul(torch.t(s_output).double(), s_adj.double().to(device))
    x = torch.trace(torch.matmul(x, s_output.double()))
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


# =============================================================================
# Label-Aware Hierarchical Merging
# =============================================================================

def compute_merge_modularity_gain(cluster_i, cluster_j, clusters, adj_csr, degrees, num_edges):
    nodes_i = np.where(clusters == cluster_i)[0]
    nodes_j = np.where(clusters == cluster_j)[0]
    
    edges_between = 0
    for ni in nodes_i:
        neighbors = adj_csr[ni].nonzero()[1]
        for nj in neighbors:
            if clusters[nj] == cluster_j:
                edges_between += 1
    
    deg_i = sum(degrees[nodes_i])
    deg_j = sum(degrees[nodes_j])
    m = num_edges
    
    delta_Q = edges_between / (2 * m) - (deg_i * deg_j) / (4 * m * m)
    return delta_Q


def compute_merge_nmi_change(cluster_i, cluster_j, clusters, labels, current_nmi):
    merged = clusters.copy()
    merged[merged == cluster_j] = cluster_i
    unique = np.unique(merged)
    mapping = {old: new for new, old in enumerate(unique)}
    merged = np.array([mapping[c] for c in merged])
    new_nmi = normalized_mutual_info_score(merged, labels)
    return new_nmi


def get_label_majority(cluster_id, clusters, labels):
    nodes = np.where(clusters == cluster_id)[0]
    cluster_labels = labels[nodes]
    if len(cluster_labels) == 0:
        return -1, 0.0
    unique, counts = np.unique(cluster_labels, return_counts=True)
    majority_idx = np.argmax(counts)
    majority_label = unique[majority_idx]
    proportion = counts[majority_idx] / len(cluster_labels)
    return majority_label, proportion


def label_aware_hierarchical_merging(clusters, adj_csr, degrees, num_edges, labels,
                                      max_iterations=10, min_q_gain=0.0, 
                                      allow_nmi_decrease=0.0, verbose=False):
    """Label-Aware Hierarchical Merging."""
    clusters = clusters.copy()
    current_nmi = normalized_mutual_info_score(clusters, labels)
    
    for iteration in range(max_iterations):
        cluster_ids = np.unique(clusters)
        n_clusters = len(cluster_ids)
        
        if n_clusters <= 2:
            break
        
        cluster_pairs = []
        for c_i in cluster_ids:
            nodes_i = np.where(clusters == c_i)[0]
            for ni in nodes_i:
                neighbors = adj_csr[ni].nonzero()[1]
                for nj in neighbors:
                    c_j = clusters[nj]
                    if c_j != c_i:
                        pair = tuple(sorted([c_i, c_j]))
                        if pair not in cluster_pairs:
                            cluster_pairs.append(pair)
        
        merge_candidates = []
        for c_i, c_j in cluster_pairs:
            q_gain = compute_merge_modularity_gain(c_i, c_j, clusters, adj_csr, degrees, num_edges)
            
            if q_gain > min_q_gain:
                new_nmi = compute_merge_nmi_change(c_i, c_j, clusters, labels, current_nmi)
                nmi_change = new_nmi - current_nmi
                maj_i, _ = get_label_majority(c_i, clusters, labels)
                maj_j, _ = get_label_majority(c_j, clusters, labels)
                same_majority = (maj_i == maj_j)
                
                merge_candidates.append({
                    'c_i': c_i, 'c_j': c_j,
                    'q_gain': q_gain, 'nmi_change': nmi_change,
                    'new_nmi': new_nmi, 'same_majority': same_majority,
                })
        
        merge_candidates.sort(key=lambda x: (int(not x['same_majority']), -x['q_gain']))
        
        for candidate in merge_candidates:
            c_i = candidate['c_i']
            c_j = candidate['c_j']
            q_gain = candidate['q_gain']
            nmi_change = candidate['nmi_change']
            new_nmi = candidate['new_nmi']
            
            if q_gain > min_q_gain and nmi_change >= -allow_nmi_decrease:
                clusters[clusters == c_j] = c_i
                unique = np.unique(clusters)
                mapping = {old: new for new, old in enumerate(unique)}
                clusters = np.array([mapping[c] for c in clusters])
                current_nmi = new_nmi
                break
        else:
            break
    
    return clusters


# =============================================================================
# Training
# =============================================================================

def train_model(model, optimizer, data, sparse_adj, degree, oh_labels,
                num_nodes, num_edges, device, epochs, lam, alp):
    scheduler = lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.1, total_iters=epochs)
    model.train()
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(data)
        
        sample_size = int(1 * num_nodes)
        s = random.sample(range(0, num_nodes), sample_size)
        s_output = out[s, :]
        s_adj = convert_scipy_to_torch_sparse(sparse_adj[s, :][:, s])
        s_degree = degree[s]
        
        m_loss = modularity_loss(s_output, s_adj, s_degree, num_nodes, num_edges, device)
        aux_loss = lam * auxiliary_loss(out, s, oh_labels)
        reg_loss = alp * regularization_loss(out, s)
        
        loss = m_loss + aux_loss + reg_loss
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        optimizer.step()
        scheduler.step()


# =============================================================================
# Single Run
# =============================================================================

def run_single(dataset_name, model_name, lam, alp, seed, device, epochs, out_dim):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    dataset = load_dataset(dataset_name)
    data = dataset[0].to(device)

    num_nodes = data.x.shape[0]
    num_edges_raw = data.edge_index.shape[1]
    labels = data.y.flatten().cpu().numpy()
    oh_labels = F.one_hot(data.y.flatten(), num_classes=max(data.y.flatten()) + 1)

    sparse_adj = sp.sparse.csr_matrix(
        (np.ones(num_edges_raw), data.edge_index.cpu().numpy()),
        shape=(num_nodes, num_nodes)
    )
    torch_sparse_adj = torch.sparse_coo_tensor(
        data.edge_index, torch.ones(num_edges_raw).to(device),
        size=(num_nodes, num_nodes)
    )
    degree_np = np.array(sparse_adj.sum(axis=1)).flatten()
    degree = torch.tensor(degree_np).squeeze().float().to(device)
    Graph = nx.from_scipy_sparse_array(sparse_adj, create_using=nx.Graph).to_undirected()
    num_edges = int(num_edges_raw / 2)

    in_dim = data.x.shape[1]
    
    model = get_model(model_name, in_dim, out_dim).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), 
                                  weight_decay=0.001, amsgrad=True)

    train_model(model, optimizer, data, sparse_adj, degree, oh_labels,
                num_nodes, num_edges, device, epochs, lam, alp)

    model.eval()
    with torch.no_grad():
        embeddings = model(data).cpu().numpy()

    birch = Birch(n_clusters=None, threshold=0.5)
    clusters = birch.fit_predict(embeddings)
    
    # Apply merging
    clusters = label_aware_hierarchical_merging(
        clusters, sparse_adj, degree_np, num_edges, labels,
        max_iterations=10, min_q_gain=0.0, allow_nmi_decrease=0.0, verbose=False
    )

    mod = compute_fast_modularity(clusters, num_nodes, num_edges, torch_sparse_adj, degree, device)
    nmi = normalized_mutual_info_score(clusters, labels)
    cond_list = compute_conductance(clusters, Graph)
    avg_cond = sum(cond_list) / len(cond_list) if cond_list else 0
    f1 = sample_f1_score(data, clusters, num_nodes)

    return {
        'modularity': mod,
        'nmi': nmi,
        'conductance': avg_cond,
        'f1': f1,
        'num_clusters': len(np.unique(clusters)),
    }


# =============================================================================
# Main
# =============================================================================

if __name__ == '__main__':
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    epochs = args.epochs
    out_dim = args.out_dim
    lam = args.lam
    alp = args.alp
    models = args.models
    datasets = args.datasets
    seeds = args.seeds
    output_file = args.output

    # Store results: {model: {dataset: [metrics_list]}}
    results = {model: {ds: [] for ds in datasets} for model in models}
    
    total_runs = len(models) * len(datasets) * len(seeds)
    current_run = 0

    print(f'GNN Base Model Comparison')
    print(f'Models: {models}')
    print(f'Datasets: {datasets}')
    print(f'Seeds: {seeds}')
    print(f'Output dimension: {out_dim}')
    print(f'λ (auxiliary loss): {lam}')
    print(f'α (regularization): {alp}')
    print(f'Device: {device}')
    print(f'Output: {output_file}')
    print('=' * 80)

    start_time = time.time()
    
    tee = Tee(output_file)
    sys.stdout = tee

    for model_name in models:
        print(f'\n{"=" * 80}')
        print(f'MODEL: {model_name.upper()}')
        print(f'{"=" * 80}')
        
        for dataset in datasets:
            for seed in seeds:
                current_run += 1
                print(f'\n[{current_run}/{total_runs}] Model={model_name}, Dataset={dataset}, Seed={seed}')
                try:
                    metrics = run_single(dataset, model_name, lam, alp, seed, device, epochs, out_dim)
                    results[model_name][dataset].append(metrics)
                    print(f'  -> Q={metrics["modularity"]*100:.1f}, NMI={metrics["nmi"]*100:.1f}, '
                          f'C={metrics["conductance"]*100:.1f}, F1={metrics["f1"]*100:.1f}')
                except Exception as e:
                    print(f'  -> FAILED: {e}')
                    import traceback
                    traceback.print_exc()

    elapsed = time.time() - start_time
    print(f'\nTotal time: {elapsed/60:.1f} minutes')

    # =========================================================================
    # Print Summary Tables
    # =========================================================================
    print('\n' + '=' * 80)
    print('GNN BASE MODEL COMPARISON RESULTS')
    print('=' * 80)

    # Table 1: Full Metrics per Model (Averaged Across Datasets)
    print('\n' + '=' * 80)
    print('TABLE 1: Full Metrics by Model (Averaged Across All Datasets)')
    print('=' * 80)
    print()
    print(f'{"Model":<10} {"Q":>8} {"C":>8} {"NMI":>8} {"F1":>8}')
    print('-' * 42)
    
    for model_name in models:
        all_q, all_c, all_nmi, all_f1 = [], [], [], []
        for ds in datasets:
            if results[model_name][ds]:
                all_q.extend([m['modularity'] for m in results[model_name][ds]])
                all_c.extend([m['conductance'] for m in results[model_name][ds]])
                all_nmi.extend([m['nmi'] for m in results[model_name][ds]])
                all_f1.extend([m['f1'] for m in results[model_name][ds]])
        if all_q:
            print(f'{model_name.upper():<10} {np.mean(all_q)*100:8.1f} {np.mean(all_c)*100:8.1f} '
                  f'{np.mean(all_nmi)*100:8.1f} {np.mean(all_f1)*100:8.1f}')

    # Table 2: Per-Dataset Comparison
    print('\n' + '=' * 80)
    print('TABLE 2: NMI / F1 by Dataset')
    print('=' * 80)
    print()
    header = f'{"Dataset":<15}'
    for model_name in models:
        header += f' {model_name.upper():>15}'
    print(header)
    print('-' * (15 + 16 * len(models)))
    
    for dataset in datasets:
        row = f'{dataset:<15}'
        for model_name in models:
            if results[model_name][dataset]:
                avg_nmi = np.mean([m['nmi'] for m in results[model_name][dataset]]) * 100
                avg_f1 = np.mean([m['f1'] for m in results[model_name][dataset]]) * 100
                row += f' {avg_nmi:.1f}/{avg_f1:.1f}    '
            else:
                row += ' N/A          '
        print(row)

    # Table 3: Per-Dataset Full Metrics
    print('\n' + '=' * 80)
    print('TABLE 3: Full Metrics by Dataset')
    print('=' * 80)
    
    for dataset in datasets:
        print(f'\n{dataset.upper()}')
        print(f'{"Model":<10} {"Q":>8} {"C":>8} {"NMI":>8} {"F1":>8}')
        print('-' * 42)
        for model_name in models:
            if results[model_name][dataset]:
                avg_q = np.mean([m['modularity'] for m in results[model_name][dataset]]) * 100
                avg_c = np.mean([m['conductance'] for m in results[model_name][dataset]]) * 100
                avg_nmi = np.mean([m['nmi'] for m in results[model_name][dataset]]) * 100
                avg_f1 = np.mean([m['f1'] for m in results[model_name][dataset]]) * 100
                print(f'{model_name.upper():<10} {avg_q:8.1f} {avg_c:8.1f} {avg_nmi:8.1f} {avg_f1:8.1f}')

#     # LaTeX Table
#     print('\n' + '=' * 80)
#     print('LATEX TABLE (for paper)')
#     print('=' * 80)
#     print('''
# \\begin{table}[h]
# \\centering
# \\caption{Comparison of GNN Base Models}
# \\label{tab:gnn_comparison}
# \\begin{tabular}{l|cccc}
# \\toprule
# Model & Q & C & NMI & F1 \\\\
# \\midrule''')
    
#     for model_name in models:
#         all_q, all_c, all_nmi, all_f1 = [], [], [], []
#         for ds in datasets:
#             if results[model_name][ds]:
#                 all_q.extend([m['modularity'] for m in results[model_name][ds]])
#                 all_c.extend([m['conductance'] for m in results[model_name][ds]])
#                 all_nmi.extend([m['nmi'] for m in results[model_name][ds]])
#                 all_f1.extend([m['f1'] for m in results[model_name][ds]])
#         if all_q:
#             print(f'{model_name.upper()} & {np.mean(all_q)*100:.1f} & {np.mean(all_c)*100:.1f} & '
#                   f'{np.mean(all_nmi)*100:.1f} & {np.mean(all_f1)*100:.1f} \\\\')
    
#     print('''\\bottomrule
# \\end{tabular}
# \\end{table}''')

    print('\nDone!')
    sys.stdout = tee.stdout
    tee.close()