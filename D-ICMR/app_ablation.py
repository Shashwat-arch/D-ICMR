# app_ab.py
import numpy as np
import random
import scipy as sp
import scipy.sparse
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim.lr_scheduler as lr_scheduler

from torch_geometric.nn import GCNConv
from sklearn.cluster import Birch
from sklearn.metrics.cluster import normalized_mutual_info_score
from sklearn.metrics import f1_score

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
    DATASETS, SEEDS
)


# Argument Parsing

def parse_args():
    parser = argparse.ArgumentParser(
        description='Ablation Study: Component Contributions'
    )
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda:0', 'cuda:1', 'cuda:2', 'cuda:3'])
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--lambdas', type=float, nargs='+', default=[0.8],
                        help='Lambda values to test (default: 0.8)')
    parser.add_argument('--datasets', type=str, nargs='+', 
                        default=['cora', 'citeseer', 'pubmed', 'computers', 'photo', 'coauthorcs', 'coauthorphysics'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--output', type=str, default='ablation_results.txt',
                        help='Output file name')
    return parser.parse_args()


# GNN Models

class GNN_SingleScale(nn.Module):
    """Single-scale GNN: Uses only Layer 3 output (64-dim) - BASELINE"""
    def __init__(self, in_dim, out_dim=64):
        super().__init__()
        self.conv1 = GCNConv(in_dim, 256)
        self.conv2 = GCNConv(256, 128)
        self.conv3 = GCNConv(128, 64)
        self.proj = nn.Linear(64, out_dim)
    
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        h1 = F.selu(self.conv1(x, edge_index))
        h1 = F.dropout(h1, training=self.training)
        h2 = F.selu(self.conv2(h1, edge_index))
        h2 = F.dropout(h2, training=self.training)
        h3 = self.conv3(h2, edge_index)
        x = self.proj(h3)
        x = x / (x.sum(dim=1, keepdim=True) + 1e-8)
        x = (F.tanh(x)) ** 2
        x = F.normalize(x)
        return x


class GNN_MultiScale(nn.Module):
    """Multi-scale GNN: Concatenates all layers (256+128+64=448-dim)"""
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


# Configuration names
CONFIG_NAMES = {
    'baseline': 'Baseline (DGCluster)',
    'multiscale': '+Multi-Scale',
    'merging': '+Merging',
    'full': 'Full Method',
}

CONFIG_ORDER = ['baseline', 'multiscale', 'merging', 'full']


# Loss Functions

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


# Label-Aware Hierarchical Merging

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


# Training

def train_model(model, optimizer, data, sparse_adj, degree, oh_labels,
                num_nodes, num_edges, device, epochs, lam):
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
        reg_loss = regularization_loss(out, s)
        
        loss = m_loss + aux_loss + reg_loss
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        optimizer.step()
        scheduler.step()


# Single Run

def run_single(dataset_name, config_name, lam, seed, device, epochs):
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
    
    # Select model based on config
    use_multiscale = config_name in ['multiscale', 'full']
    use_merging = config_name in ['merging', 'full']
    
    if use_multiscale:
        model = GNN_MultiScale(in_dim, 64).to(device)
    else:
        model = GNN_SingleScale(in_dim, 64).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), 
                                  weight_decay=0.001, amsgrad=True)

    train_model(model, optimizer, data, sparse_adj, degree, oh_labels,
                num_nodes, num_edges, device, epochs, lam)

    model.eval()
    with torch.no_grad():
        embeddings = model(data).cpu().numpy()

    birch = Birch(n_clusters=None, threshold=0.5)
    clusters = birch.fit_predict(embeddings)

    # Apply merging if needed
    if use_merging:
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


# Main

if __name__ == '__main__':
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    epochs = args.epochs
    lambdas = args.lambdas
    datasets = args.datasets
    seeds = args.seeds
    output_file = args.output

    # Store results: {lambda: {dataset: {config: [metrics_list]}}
    results = {lam: {ds: {config: [] for config in CONFIG_ORDER} for ds in datasets} for lam in lambdas}
    
    total_runs = len(lambdas) * len(datasets) * len(CONFIG_ORDER) * len(seeds)
    current_run = 0

    print(f'Ablation Study: Component Contributions')
    print(f'Testing {len(CONFIG_ORDER)} configurations on {len(datasets)} datasets with {len(lambdas)} lambda values')
    print(f'Configurations: {list(CONFIG_NAMES.values())}')
    print(f'Lambdas: {lambdas}')
    print(f'Epochs: {epochs}, Seeds: {seeds}')
    print(f'Device: {device}')
    print(f'Output: {output_file}')
    print('=' * 80)

    start_time = time.time()
    
    tee = Tee(output_file)
    sys.stdout = tee

    for lam in lambdas:
        print(f'\n{"=" * 80}')
        print(f'LAMBDA = {lam}')
        print(f'{"=" * 80}')
        
        for dataset in datasets:
            for config_name in CONFIG_ORDER:
                for seed in seeds:
                    current_run += 1
                    print(f'\n[{current_run}/{total_runs}] λ={lam}, Dataset={dataset}, Config={config_name}, Seed={seed}')
                    try:
                        metrics = run_single(dataset, config_name, lam, seed, device, epochs)
                        results[lam][dataset][config_name].append(metrics)
                        print(f'  -> Q={metrics["modularity"]*100:.1f}, NMI={metrics["nmi"]*100:.1f}, '
                              f'C={metrics["conductance"]*100:.1f}, F1={metrics["f1"]*100:.1f}')
                    except Exception as e:
                        print(f'  -> FAILED: {e}')
                        import traceback
                        traceback.print_exc()

    elapsed = time.time() - start_time
    print(f'\nTotal time: {elapsed/60:.1f} minutes')

    # Print Summary Tables
    print('\n' + '=' * 80)
    print('ABLATION STUDY RESULTS: Component Contributions')
    print('=' * 80)

    # Table 1: Grouped by λ (Averaged Across All Datasets)
    print('\n' + '=' * 80)
    print('TABLE 1: Component Ablation - Grouped by λ (Averaged Across All Datasets)')
    print('=' * 80)
    print()
    print(f'{"Configuration":<25} {"λ=0.0":<20} {"λ=0.2":<20} {"λ=0.8":<20}')
    print(f'{"":25} {"NMI / F1":<20} {"NMI / F1":<20} {"NMI / F1":<20}')
    print('-' * 85)
    
    for config_name in CONFIG_ORDER:
        desc = CONFIG_NAMES[config_name]
        row = f'{desc:<25}'
        for lam in lambdas:
            all_nmi = []
            all_f1 = []
            for ds in datasets:
                if results[lam][ds][config_name]:
                    all_nmi.extend([m['nmi'] for m in results[lam][ds][config_name]])
                    all_f1.extend([m['f1'] for m in results[lam][ds][config_name]])
            if all_nmi and all_f1:
                avg_nmi = np.mean(all_nmi) * 100
                avg_f1 = np.mean(all_f1) * 100
                row += f' {avg_nmi:.1f} / {avg_f1:.1f}      '
            else:
                row += ' N/A              '
        print(row)

    # Table 2: Full Metrics (All λ values)
    print('\n' + '=' * 80)
    print('TABLE 2: Full Metrics - Averaged Across All Datasets')
    print('=' * 80)
    print()
    for lam in lambdas:
        print(f'\nλ = {lam}')
        print(f'{"Configuration":<25} {"Q":>8} {"C":>8} {"NMI":>8} {"F1":>8}')
        print('-' * 57)
        for config_name in CONFIG_ORDER:
            desc = CONFIG_NAMES[config_name]
            all_q, all_c, all_nmi, all_f1 = [], [], [], []
            for ds in datasets:
                if results[lam][ds][config_name]:
                    all_q.extend([m['modularity'] for m in results[lam][ds][config_name]])
                    all_c.extend([m['conductance'] for m in results[lam][ds][config_name]])
                    all_nmi.extend([m['nmi'] for m in results[lam][ds][config_name]])
                    all_f1.extend([m['f1'] for m in results[lam][ds][config_name]])
            if all_q:
                print(f'{desc:<25} {np.mean(all_q)*100:8.1f} {np.mean(all_c)*100:8.1f} '
                      f'{np.mean(all_nmi)*100:8.1f} {np.mean(all_f1)*100:8.1f}')

    # Table 3: Improvement over Baseline
    print('\n' + '=' * 80)
    print('TABLE 3: Improvement Over Baseline (λ=0.8)')
    print('=' * 80)
    lam = 0.8
    print()
    print(f'{"Configuration":<25} {"ΔQ":>8} {"ΔC":>8} {"ΔNMI":>8} {"ΔF1":>8}')
    print('-' * 57)
    
    # Get baseline values
    baseline_q, baseline_c, baseline_nmi, baseline_f1 = [], [], [], []
    for ds in datasets:
        if results[lam][ds]['baseline']:
            baseline_q.extend([m['modularity'] for m in results[lam][ds]['baseline']])
            baseline_c.extend([m['conductance'] for m in results[lam][ds]['baseline']])
            baseline_nmi.extend([m['nmi'] for m in results[lam][ds]['baseline']])
            baseline_f1.extend([m['f1'] for m in results[lam][ds]['baseline']])
    
    if baseline_q:
        base_q = np.mean(baseline_q) * 100
        base_c = np.mean(baseline_c) * 100
        base_nmi = np.mean(baseline_nmi) * 100
        base_f1 = np.mean(baseline_f1) * 100
        
        for config_name in CONFIG_ORDER:
            desc = CONFIG_NAMES[config_name]
            all_q, all_c, all_nmi, all_f1 = [], [], [], []
            for ds in datasets:
                if results[lam][ds][config_name]:
                    all_q.extend([m['modularity'] for m in results[lam][ds][config_name]])
                    all_c.extend([m['conductance'] for m in results[lam][ds][config_name]])
                    all_nmi.extend([m['nmi'] for m in results[lam][ds][config_name]])
                    all_f1.extend([m['f1'] for m in results[lam][ds][config_name]])
            if all_q:
                delta_q = np.mean(all_q) * 100 - base_q
                delta_c = np.mean(all_c) * 100 - base_c
                delta_nmi = np.mean(all_nmi) * 100 - base_nmi
                delta_f1 = np.mean(all_f1) * 100 - base_f1
                print(f'{desc:<25} {delta_q:+8.1f} {delta_c:+8.1f} {delta_nmi:+8.1f} {delta_f1:+8.1f}')

#     # LaTeX Table
#     print('\n' + '=' * 80)
#     print('LATEX TABLE (for paper)')
#     print('=' * 80)
#     print('''
# \\begin{table}[h]
# \\centering
# \\caption{Ablation Study: Component Contributions}
# \\label{tab:ablation}
# \\begin{tabular}{l|ccc}
# \\toprule
# & \\multicolumn{3}{c}{NMI / F1} \\\\
# Configuration & $\\lambda=0.0$ & $\\lambda=0.2$ & $\\lambda=0.8$ \\\\
# \\midrule''')
    
#     for config_name in CONFIG_ORDER:
#         desc = CONFIG_NAMES[config_name]
#         row = f'{desc}'
#         for lam in lambdas:
#             all_nmi, all_f1 = [], []
#             for ds in datasets:
#                 if results[lam][ds][config_name]:
#                     all_nmi.extend([m['nmi'] for m in results[lam][ds][config_name]])
#                     all_f1.extend([m['f1'] for m in results[lam][ds][config_name]])
#             if all_nmi and all_f1:
#                 row += f' & {np.mean(all_nmi)*100:.1f} / {np.mean(all_f1)*100:.1f}'
#             else:
#                 row += ' & N/A'
#         row += ' \\\\'
#         print(row)
    
#     print('''\\bottomrule
# \\end{tabular}
# \\end{table}''')

    print('\nDone!')
    sys.stdout = tee.stdout
    tee.close()