import warnings
warnings.filterwarnings("ignore", message="Sparse invariant checks")


import numpy as np
import random
import scipy as sp
import scipy.sparse
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(4)  # Limit to 4 threads



from sklearn.cluster import Birch
from sklearn.metrics.cluster import normalized_mutual_info_score
from sklearn.metrics import f1_score

import networkx as nx
import argparse
import time
import json
import os
from datetime import datetime

# Import common utilities
from utils_common import (
     Tee, load_dataset, GNN_MultiScale,
     compute_fast_modularity, compute_nmi, compute_conductance, sample_f1_score,
     convert_scipy_to_torch_sparse,
     modularity_loss, auxiliary_loss, regularization_loss,
     train_model, perturb_intra_inter_edges,
     DATASETS, DATASET_NAMES, LAMBDAS, SEEDS
)


# Argument Parsing

def parse_args():
    parser = argparse.ArgumentParser(
        description='DGCluster: Multi-Scale + Label-Aware Hierarchical Merging'
    )
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda:0', 'cuda:1', 'cuda:2', 'cuda:3'],
                        help='Device to use (default: cpu)')
    parser.add_argument('--epochs', type=int, default=300,
                        help='Number of training epochs (default: 300)')
    parser.add_argument('--base_model', type=str, default='gcn',
                        choices=['gcn', 'gat', 'gin', 'sage'],
                        help='GNN base model (default: gcn)')
    parser.add_argument('--merge_iterations', type=int, default=10,
                        help='Maximum number of merge passes (default: 10)')
    parser.add_argument('--min_q_gain', type=float, default=0.0,
                        help='Minimum Q gain to accept a merge (default: 0.0)')
    parser.add_argument('--allow_nmi_decrease', type=float, default=0.0,
                        help='Allow small NMI decrease (default: 0.0 = strict)')
    parser.add_argument('--datasets', type=str, nargs='+', default=DATASETS,
                        help='Datasets to run (default: all datasets)')
    # ---- Robustness experiment ----
    parser.add_argument('--robustness', action='store_true',
                        help='Run edge-perturbation robustness sweep')
    parser.add_argument('--rho_values', type=float, nargs='+',
                        default=[0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5],
                        help='Perturbation rates rho')
    parser.add_argument('--rob_lambdas', type=float, nargs='+', default=[0.0, 0.8],
                        help='Aux-loss weights (lambda) used in the robustness sweep')
    parser.add_argument('--rob_dir', type=str, default='results',
                        help='Output directory for robustness results')
    args, _ = parser.parse_known_args()
    return args


# Label-Aware Hierarchical Merging (NOVEL)

def compute_merge_modularity_gain(cluster_i, cluster_j, clusters, adj_csr, 
                                   degrees, num_edges):
    # Get nodes in each cluster
    nodes_i = np.where(clusters == cluster_i)[0]
    nodes_j = np.where(clusters == cluster_j)[0]
    
    # Count edges between clusters
    edges_between = 0
    for ni in nodes_i:
        neighbors = adj_csr[ni].nonzero()[1]
        for nj in neighbors:
            if clusters[nj] == cluster_j:
                edges_between += 1
    
    # Sum of degrees in each cluster
    deg_i = sum(degrees[nodes_i])
    deg_j = sum(degrees[nodes_j])
    
    m = num_edges
    
    # Modularity gain from merging
    # The term that changes: edges_between go from inter to intra cluster
    delta_Q = edges_between / (2 * m) - (deg_i * deg_j) / (4 * m * m)
    
    return delta_Q


def compute_merge_nmi_change(cluster_i, cluster_j, clusters, labels, current_nmi):
    """
    Compute NMI after merging two clusters.
    
    Args:
        cluster_i: First cluster ID
        cluster_j: Second cluster ID
        clusters: Current cluster assignments
        labels: Ground truth labels
        current_nmi: Current NMI value
    
    Returns:
        float: NMI after merge
    """
    # Create merged clusters
    merged = clusters.copy()
    # Merge j into i
    merged[merged == cluster_j] = cluster_i
    
    # Renumber clusters to be contiguous
    unique = np.unique(merged)
    mapping = {old: new for new, old in enumerate(unique)}
    merged = np.array([mapping[c] for c in merged])
    
    new_nmi = normalized_mutual_info_score(merged, labels)
    
    return new_nmi


def get_label_majority(cluster_id, clusters, labels):
    """
    Get the majority label and its proportion in a cluster.
    
    Returns:
        tuple: (majority_label, proportion)
    """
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
                                      allow_nmi_decrease=0.0, verbose=True):
    
   
    clusters = clusters.copy()
    
    # Compute initial NMI
    current_nmi = normalized_mutual_info_score(clusters, labels)
    
    if verbose:
        n_clusters = len(np.unique(clusters))
        print(f"  [Merging] Initial: {n_clusters} clusters, NMI: {current_nmi*100:.2f}")
    
    for iteration in range(max_iterations):
        merges_made = 0
        
        # Get current cluster IDs
        cluster_ids = np.unique(clusters)
        n_clusters = len(cluster_ids)
        
        if n_clusters <= 2:
            if verbose:
                print(f"  [Merging] Only {n_clusters} clusters, stopping")
            break
        
        # Build cluster adjacency (which clusters are connected)
        # dict used as an insertion-ordered set: O(1) lookup, same ordering as the old list
        cluster_pairs = {}
        for c_i in cluster_ids:
            nodes_i = np.where(clusters == c_i)[0]
            for ni in nodes_i:
                neighbors = adj_csr[ni].nonzero()[1]
                for nj in neighbors:
                    c_j = clusters[nj]
                    if c_j != c_i:
                        pair = tuple(sorted([c_i, c_j]))
                        if pair not in cluster_pairs:
                            cluster_pairs[pair] = None
        
        # For each connected cluster pair, compute merge benefits
        merge_candidates = []
        for c_i, c_j in cluster_pairs:
            q_gain = compute_merge_modularity_gain(
                c_i, c_j, clusters, adj_csr, degrees, num_edges
            )
            
            # Only consider if Q gain is positive
            if q_gain > min_q_gain:
                # Compute NMI after merge
                new_nmi = compute_merge_nmi_change(c_i, c_j, clusters, labels, current_nmi)
                nmi_change = new_nmi - current_nmi
                
                # Check label compatibility
                maj_i, prop_i = get_label_majority(c_i, clusters, labels)
                maj_j, prop_j = get_label_majority(c_j, clusters, labels)
                same_majority = (maj_i == maj_j)
                
                merge_candidates.append({
                    'c_i': c_i,
                    'c_j': c_j,
                    'q_gain': q_gain,
                    'nmi_change': nmi_change,
                    'new_nmi': new_nmi,
                    'same_majority': same_majority,
                })
        
        # Sort by: same_majority first, then by q_gain
        # merge_candidates.sort(key=lambda x: (-x['same_majority'], -x['q_gain']))
        
        merge_candidates.sort(key=lambda x: (int(not x['same_majority']), -x['q_gain']))

        # Process merges (greedy, one at a time)
        for candidate in merge_candidates:
            c_i = candidate['c_i']
            c_j = candidate['c_j']
            q_gain = candidate['q_gain']
            nmi_change = candidate['nmi_change']
            new_nmi = candidate['new_nmi']
            
            # Check if merge is acceptable
            # Must satisfy: Q gain > threshold AND NMI change >= -threshold
            if q_gain > min_q_gain and nmi_change >= -allow_nmi_decrease:
                # Make the merge
                clusters[clusters == c_j] = c_i
                
                # Renumber to be contiguous
                unique = np.unique(clusters)
                mapping = {old: new for new, old in enumerate(unique)}
                clusters = np.array([mapping[c] for c in clusters])
                
                # Update NMI
                current_nmi = new_nmi
                merges_made += 1
                
                if verbose:
                    print(f"    Merged {c_i}+{c_j}: ΔQ={q_gain*100:+.2f}, "
                          f"ΔNMI={nmi_change*100:+.2f}, "
                          f"same_maj={candidate['same_majority']}")
                
                # Only do one merge per iteration (recompute candidates)
                break
        
        if verbose:
            n_clusters = len(np.unique(clusters))
            print(f"  [Merging] Iteration {iteration+1}: {merges_made} merges, "
                  f"{n_clusters} clusters, NMI: {current_nmi*100:.2f}")
        
        # Early termination if no merges made
        if merges_made == 0:
            if verbose:
                print(f"  [Merging] Converged after {iteration+1} iterations")
            break
    
    return clusters


# Single Run

def run_single(dataset_name, lam, alp, seed, device, epochs, base_model,
               merge_iterations, min_q_gain, allow_nmi_decrease,
               perturb_rho=None, perturb_seed=None):
    """Run DGCluster for a single configuration and return all metrics.

    perturb_rho : if not None and > 0, the graph used for TRAINING and MERGING is
                  perturbed (rho*|E| intra-cluster edges removed, same number of
                  inter-cluster edges added). Q and conductance are always
                  evaluated on the CLEAN graph.
    perturb_seed: RNG seed for the perturbation (defaults to `seed`).
    """
    # Set seeds
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    # Load dataset
    dataset = load_dataset(dataset_name)
    data = dataset[0].to(device)

    # ---- Perturbation (robustness experiment) ----
    edge_index_clean = data.edge_index
    perturbed = perturb_rho is not None and perturb_rho > 0
    if perturbed:
        pseed = seed if perturb_seed is None else perturb_seed
        data.edge_index = perturb_intra_inter_edges(
            edge_index_clean.cpu(), data.y, perturb_rho, seed=pseed, verbose=False
        ).to(device)

    num_nodes = data.x.shape[0]
    num_edges_raw = data.edge_index.shape[1]
    labels = data.y.flatten().cpu().numpy()
    oh_labels = F.one_hot(data.y.flatten(), num_classes=max(data.y.flatten()) + 1)

    # Build adjacency structures (training graph: perturbed if rho > 0)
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
    degrees_np = degree_np  # For merging
    Graph = nx.from_scipy_sparse_array(sparse_adj, create_using=nx.Graph).to_undirected()
    num_edges = int(num_edges_raw / 2)

    # ---- Evaluation graph (clean). Identical to training graph when not perturbed ----
    if perturbed:
        ei_c = edge_index_clean.cpu().numpy()
        n_raw_c = ei_c.shape[1]
        sparse_adj_eval = sp.sparse.csr_matrix(
            (np.ones(n_raw_c), ei_c), shape=(num_nodes, num_nodes)
        )
        torch_sparse_adj_eval = torch.sparse_coo_tensor(
            edge_index_clean, torch.ones(n_raw_c).to(device),
            size=(num_nodes, num_nodes)
        )
        degree_eval = torch.tensor(
            np.array(sparse_adj_eval.sum(axis=1)).flatten()
        ).squeeze().float().to(device)
        Graph_eval = nx.from_scipy_sparse_array(
            sparse_adj_eval, create_using=nx.Graph
        ).to_undirected()
        num_edges_eval = int(n_raw_c / 2)
    else:
        torch_sparse_adj_eval, degree_eval = torch_sparse_adj, degree
        Graph_eval, num_edges_eval = Graph, num_edges

    # Build and train model
    in_dim = data.x.shape[1]
    model = GNN_MultiScale(in_dim, 64, base_model=base_model).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=1e-3, betas=(0.9, 0.999), 
        weight_decay=0.001, amsgrad=True
    )

    # Train
    train_model(
        model, optimizer, data, sparse_adj, degree, oh_labels,
        num_nodes, num_edges, device, epochs, lam, alp
    )

    # Evaluate
    model.eval()
    with torch.no_grad():
        x = model(data)

    embeddings_np = x.detach().cpu().numpy()

    # ---- BIRCH clustering ----
    birch = Birch(n_clusters=None, threshold=0.5)
    clusters_birch = birch.fit_predict(embeddings_np)
    
    # Compute BIRCH metrics (Q and C on the clean graph)
    mod_birch = compute_fast_modularity(clusters_birch, num_nodes, num_edges_eval, 
                                        torch_sparse_adj_eval, degree_eval, device)
    nmi_birch = compute_nmi(clusters_birch, labels)
    cond_list_birch = compute_conductance(clusters_birch, Graph_eval)
    avg_cond_birch = sum(cond_list_birch) / len(cond_list_birch) if cond_list_birch else 0
    f1_birch = sample_f1_score(data, clusters_birch, num_nodes)
    
    # ---- Label-Aware Hierarchical Merging ----
    print(f"  [BIRCH] Q={mod_birch*100:.1f}, NMI={nmi_birch*100:.1f}, "
          f"C={avg_cond_birch*100:.1f}, F1={f1_birch*100:.1f}, "
          f"k={len(np.unique(clusters_birch))}")
    
    clusters_merged = label_aware_hierarchical_merging(
        clusters_birch, sparse_adj, degrees_np, num_edges, labels,
        max_iterations=merge_iterations,
        min_q_gain=min_q_gain,
        allow_nmi_decrease=allow_nmi_decrease,
        verbose=True
    )
    
    # Compute merged metrics (Q and C on the clean graph)
    mod_merged = compute_fast_modularity(clusters_merged, num_nodes, num_edges_eval,
                                         torch_sparse_adj_eval, degree_eval, device)
    nmi_merged = compute_nmi(clusters_merged, labels)
    cond_list_merged = compute_conductance(clusters_merged, Graph_eval)
    avg_cond_merged = sum(cond_list_merged) / len(cond_list_merged) if cond_list_merged else 0
    f1_merged = sample_f1_score(data, clusters_merged, num_nodes)

    metrics = {
        'modularity_birch': mod_birch,
        'nmi_birch': nmi_birch,
        'conductance_birch': avg_cond_birch,
        'f1_birch': f1_birch,
        'num_clusters_birch': len(np.unique(clusters_birch)),
        'modularity_merged': mod_merged,
        'nmi_merged': nmi_merged,
        'conductance_merged': avg_cond_merged,
        'f1_merged': f1_merged,
        'num_clusters_merged': len(np.unique(clusters_merged)),
    }

    return metrics, model, x, clusters_merged


def robustness_experiment(dataset_name, rho_values, lambdas, seeds, device, epochs,
                          base_model, merge_iterations, min_q_gain,
                          allow_nmi_decrease, out_dir='results'):
    """
    Sweeps the perturbation rate rho. For every (rho, lambda, seed) the model is
    retrained from scratch on a freshly perturbed copy of the ORIGINAL graph
    (no compounding across rho). Q and C are evaluated on the clean graph.
    """
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'robustness_{dataset_name}.json')
    rows = []

    for rho in rho_values:
        for lam in lambdas:
            for seed in seeds:
                print(f'\n[ROBUSTNESS] {dataset_name} | rho={rho} | lam={lam} | seed={seed}')
                try:
                    metrics, *_ = run_single(
                        dataset_name, lam, 0.0, seed, device, epochs, base_model,
                        merge_iterations, min_q_gain, allow_nmi_decrease,
                        perturb_rho=rho, perturb_seed=seed
                    )
                    rows.append({'dataset': dataset_name, 'rho': rho,
                                 'lam': lam, 'seed': seed, **metrics})
                except Exception as e:
                    import traceback
                    print(f'  -> FAILED: {e}')
                    traceback.print_exc()

                # Incremental save (safe against Kaggle session timeouts)
                with open(out_path, 'w') as f:
                    json.dump(rows, f, indent=2, default=float)

    print(f'\nSaved: {out_path}')

    # Summary: mean ± std over seeds (x100, as in the original tables)
    print(f'\n{dataset_name.upper()} ROBUSTNESS (mean±std over seeds)')
    print(f'{"lam":>5} {"rho":>6} {"Method":<7} {"Q":>12} {"C":>12} '
          f'{"NMI":>12} {"F1":>12} {"k":>6}')
    print('-' * 78)
    for lam in lambdas:
        for rho in rho_values:
            sel = [r for r in rows if r['lam'] == lam and r['rho'] == rho]
            if not sel:
                continue
            for tag, name in (('birch', 'BIRCH'), ('merged', 'Merged')):
                def ms(key):
                    v = np.array([r[f'{key}_{tag}'] for r in sel]) * 100
                    return f'{v.mean():5.1f}±{v.std():4.1f}'
                k = np.mean([r[f'num_clusters_{tag}'] for r in sel])
                print(f'{lam:>5} {rho:>6.2f} {name:<7} {ms("modularity"):>12} '
                      f'{ms("conductance"):>12} {ms("nmi"):>12} {ms("f1"):>12} {k:>6.0f}')
    return rows

#Main

if __name__ == '__main__':
    args = parse_args()
    device = args.device
    epochs = args.epochs
    base_model = args.base_model
    merge_iterations = args.merge_iterations
    min_q_gain = args.min_q_gain
    allow_nmi_decrease = args.allow_nmi_decrease
    datasets = args.datasets

    if torch.cuda.is_available() and device != 'cpu':
        device = torch.device(device)
    else:
        device = torch.device('cpu')

    # ---- Robustness experiment branch ----
    if args.robustness:
        os.makedirs(args.rob_dir, exist_ok=True)
        rob_ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        tee = Tee(os.path.join(args.rob_dir, f'robustness_output_{rob_ts}.txt'))
        sys.stdout = tee
        print('DGCluster robustness experiment')
        print(f'Datasets: {datasets} | rho: {args.rho_values} | lam: {args.rob_lambdas}')
        print(f'Seeds: {SEEDS} | Device: {device} | Epochs: {epochs} | Base model: {base_model}')
        print('=' * 80)
        for ds in datasets:
            robustness_experiment(
                ds, args.rho_values, args.rob_lambdas, SEEDS, device, epochs,
                base_model, merge_iterations, min_q_gain, allow_nmi_decrease,
                out_dir=args.rob_dir
            )
        print('\nDone!')
        sys.stdout = tee.stdout
        tee.close()
        sys.exit(0)

    # Store all results
    results = {ds: {lam: [] for lam in LAMBDAS} for ds in datasets}

    total_runs = len(datasets) * len(LAMBDAS) * len(SEEDS)
    current_run = 0

    print(f'DGCluster: Multi-Scale + Label-Aware Hierarchical Merging')
    print(f'Running {total_runs} configurations')
    print(f'Merge iterations: {merge_iterations}')
    print(f'Min Q gain: {min_q_gain}')
    print(f'Allow NMI decrease: {allow_nmi_decrease}')
    print(f'Datasets: {datasets}')
    print(f'Device: {device} | Epochs: {epochs} | Base model: {base_model}')
    print('=' * 80)

    start_time = time.time()

    # Create results directory and timestamp
    os.makedirs('results', exist_ok=True)
    run_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Redirect output to both console and file
    tee = Tee(f'results/tables_output_v10_{run_timestamp}.txt')
    sys.stdout = tee

    for dataset in datasets:
        for lam in LAMBDAS:
            for seed in SEEDS:
                current_run += 1
                print(f'\n[{current_run}/{total_runs}] Dataset={dataset}, lam={lam}, seed={seed}')
                try:
                    metrics, model, embeddings, clusters = run_single(
                        dataset, lam, 0.0, seed, device, epochs, base_model,
                        merge_iterations, min_q_gain, allow_nmi_decrease
                    )
                    results[dataset][lam].append(metrics)
                    
                    # Show BIRCH vs merged comparison
                    print(f'  -> BIRCH:   Q={metrics["modularity_birch"]*100:.1f}, '
                          f'NMI={metrics["nmi_birch"]*100:.1f}, '
                          f'C={metrics["conductance_birch"]*100:.1f}, '
                          f'F1={metrics["f1_birch"]*100:.1f}, '
                          f'k={metrics["num_clusters_birch"]}')
                    print(f'  -> Merged:  Q={metrics["modularity_merged"]*100:.1f}, '
                          f'NMI={metrics["nmi_merged"]*100:.1f}, '
                          f'C={metrics["conductance_merged"]*100:.1f}, '
                          f'F1={metrics["f1_merged"]*100:.1f}, '
                          f'k={metrics["num_clusters_merged"]}')
                    
                    # Compute improvement
                    q_change = (metrics["modularity_merged"] - metrics["modularity_birch"]) * 100
                    nmi_change = (metrics["nmi_merged"] - metrics["nmi_birch"]) * 100
                    c_change = (metrics["conductance_merged"] - metrics["conductance_birch"]) * 100
                    f1_change = (metrics["f1_merged"] - metrics["f1_birch"]) * 100
                    
                    # Count improved metrics
                    improved = sum([q_change > 0, c_change < 0, nmi_change >= 0, f1_change >= 0])
                    print(f'  -> Change:  ΔQ={q_change:+.1f}, ΔNMI={nmi_change:+.1f}, '
                          f'ΔC={c_change:+.1f}, ΔF1={f1_change:+.1f} ({improved}/4 improved)')

                except Exception as e:
                    print(f'  -> FAILED: {e}')
                    import traceback
                    traceback.print_exc()

    elapsed = time.time() - start_time
    print(f'\nTotal time: {elapsed/60:.1f} minutes')

    # Print Summary Tables
    print('\n' + '=' * 80)
    print('SUMMARY: Averaged over all seeds')
    print('=' * 80)

    for dataset in datasets:
        print(f'\n{dataset.upper()}')
        print(f'{"Method":<20} {"Q":>8} {"C":>8} {"NMI":>8} {"F1":>8} {"k":>6}')
        print('-' * 58)
        
        for lam in LAMBDAS:
            if results[dataset][lam]:
                avg_q_birch = np.mean([m['modularity_birch'] for m in results[dataset][lam]]) * 100
                avg_c_birch = np.mean([m['conductance_birch'] for m in results[dataset][lam]]) * 100
                avg_nmi_birch = np.mean([m['nmi_birch'] for m in results[dataset][lam]]) * 100
                avg_f1_birch = np.mean([m['f1_birch'] for m in results[dataset][lam]]) * 100
                avg_k_birch = np.mean([m['num_clusters_birch'] for m in results[dataset][lam]])
                
                avg_q_mrg = np.mean([m['modularity_merged'] for m in results[dataset][lam]]) * 100
                avg_c_mrg = np.mean([m['conductance_merged'] for m in results[dataset][lam]]) * 100
                avg_nmi_mrg = np.mean([m['nmi_merged'] for m in results[dataset][lam]]) * 100
                avg_f1_mrg = np.mean([m['f1_merged'] for m in results[dataset][lam]]) * 100
                avg_k_mrg = np.mean([m['num_clusters_merged'] for m in results[dataset][lam]])
                
                print(f'BIRCH (lam={lam})      {avg_q_birch:8.1f} {avg_c_birch:8.1f} '
                      f'{avg_nmi_birch:8.1f} {avg_f1_birch:8.1f} {avg_k_birch:6.0f}')
                print(f'Merged (lam={lam})     {avg_q_mrg:8.1f} {avg_c_mrg:8.1f} '
                      f'{avg_nmi_mrg:8.1f} {avg_f1_mrg:8.1f} {avg_k_mrg:6.0f}')
                
                # Show improvement
                delta_q = avg_q_mrg - avg_q_birch
                delta_nmi = avg_nmi_mrg - avg_nmi_birch
                delta_c = avg_c_mrg - avg_c_birch
                delta_f1 = avg_f1_mrg - avg_f1_birch
                
                improved = sum([delta_q > 0, delta_c < 0, delta_nmi >= 0, delta_f1 >= 0])
                print(f'  → ΔQ={delta_q:+.1f}, ΔC={delta_c:+.1f}, ΔNMI={delta_nmi:+.1f}, '
                      f'ΔF1={delta_f1:+.1f} ({improved}/4 improved)')

    print('\nDone!')
    sys.stdout = tee.stdout
    tee.close()

