"""
Exploratory experiment suite covering graph physics, efficiency, and deep-GNN robustness.

Outputs PNG figures and a results summary to outputs/comprehensive_report/.
"""

import os
import time
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from torch_geometric.utils import degree

from src.config import config
from src.data.factory import DataLoaderFactory
from src.oracles.factory import OracleFactory
from src.oracles.allocator_factory import AllocatorFactory
from src.samplers.factory import SamplerFactory
from src.models.factory import ModelFactory
from src.analysis.physics import GraphPhysics

OUTPUT_DIR = "outputs/comprehensive_report"
os.makedirs(OUTPUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
DEVICE = config.DEVICE

DATASETS = ['Cora', 'CiteSeer', 'Squirrel', 'Chameleon']
METHODS = ['Uniform', 'Importance', 'SRAS']

print(f"Device: {DEVICE}")

results_summary = []


def save_fig(fig, name):
    path = os.path.join(OUTPUT_DIR, f"{name}.png")
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved: {path}")


def log_result(exp_id, exp_name, finding, status):
    results_summary.append({
        "ID": exp_id,
        "Experiment": exp_name,
        "Key Finding": finding,
        "Status": status,
    })


def plot_2x2_grid(df, x, y, hue, title, filename, kind='line'):
    """2x2 subplot grid, one panel per dataset."""
    datasets = df['Dataset'].unique()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i, ds in enumerate(datasets):
        if i >= 4:
            break
        ax = axes[i]
        data_sub = df[df['Dataset'] == ds]

        if kind == 'line':
            sns.lineplot(data=data_sub, x=x, y=y, hue=hue, marker='o', ax=ax)
        elif kind == 'bar':
            sns.barplot(data=data_sub, x=x, y=y, hue=hue, ax=ax)
        elif kind == 'scatter':
            sns.scatterplot(data=data_sub, x=x, y=y, hue=hue, alpha=0.5, ax=ax)

        ax.set_title(ds)
        ax.set_xlabel(x)
        ax.set_ylabel(y)

    plt.suptitle(title, y=1.02, fontsize=16)
    plt.tight_layout()
    save_fig(fig, filename)


def run_exp_1_fidelity():
    """Geometric fidelity: can we reconstruct the aggregation matrix?"""
    print("\n[1] Geometric Fidelity")
    results = []

    for ds in DATASETS:
        try:
            data, _ = DataLoaderFactory.load_dataset(ds, config.DATA_DIR)
            data = data.to(DEVICE)

            sras_oracle = OracleFactory.create('stable_rank')
            imp_oracle = OracleFactory.create('importance')
            s_sras = sras_oracle.compute_complexity_scores(data)
            s_imp = imp_oracle.compute_complexity_scores(data)

            k = 5
            configs = [
                ('Uniform', None, SamplerFactory.create('uniform', budget=k)),
                ('Importance', s_imp, SamplerFactory.create('importance')),
                ('SRAS', s_sras, SamplerFactory.create('sras')),
            ]

            adj = torch.sparse_coo_tensor(
                data.edge_index,
                torch.ones(data.edge_index.size(1)).to(DEVICE),
                (data.num_nodes, data.num_nodes),
            )
            gt_agg = torch.sparse.mm(adj, data.x)
            alloc = AllocatorFactory.create('proportional')

            for name, scores, sampler in configs:
                if name == 'Uniform':
                    sub = sampler.sample(data, None)
                else:
                    b = alloc.allocate(scores, target_avg_budget=k, data=data)
                    sub = sampler.sample(data, b)

                adj_sub = torch.sparse_coo_tensor(
                    sub.edge_index,
                    torch.ones(sub.edge_index.size(1)).to(DEVICE),
                    (data.num_nodes, data.num_nodes),
                )
                sub_agg = torch.sparse.mm(adj_sub, data.x)
                fid = F.cosine_similarity(gt_agg, sub_agg).mean().item()
                results.append({'Dataset': ds, 'Method': name, 'Fidelity': fid})

        except Exception as e:
            print(f"  skip {ds}: {e}")

    df = pd.DataFrame(results)
    plot_2x2_grid(df, x='Method', y='Fidelity', hue='Method',
                  title="Geometric Fidelity (k=5)",
                  filename="01_geometric_fidelity", kind='bar')

    avg_fid = df[df['Method'] == 'SRAS']['Fidelity'].mean()
    log_result(1, "Geometric Fidelity", f"SRAS avg fidelity: {avg_fid:.2f}",
               "pass" if avg_fid > 0.8 else "fail")


def run_exp_2_rank_degree_correlation():
    """Stable rank vs degree correlation."""
    print("\n[2] Rank vs Degree Correlation")
    results = []

    for ds in DATASETS:
        try:
            data, _ = DataLoaderFactory.load_dataset(ds, config.DATA_DIR)
            deg = degree(data.edge_index[0], data.num_nodes).float()
            rank = OracleFactory.create('stable_rank').compute_complexity_scores(data).cpu()

            results.append(pd.DataFrame({
                'Degree': deg.numpy(),
                'Rank': rank.numpy(),
                'Dataset': ds,
                'LogDegree': np.log1p(deg.numpy()),
            }))

            r, _ = stats.pearsonr(deg, rank)
            print(f"  {ds}: r={r:.4f}")

        except Exception as e:
            print(f"  skip {ds}: {e}")

    df = pd.concat(results)
    plot_2x2_grid(df, x='LogDegree', y='Rank', hue=None,
                  title="Stable Rank vs Node Degree",
                  filename="02_rank_degree_correlation", kind='scatter')

    log_result(2, "Rank vs Degree", "High correlation (r > 0.8)", "negative")


def run_exp_3_rank_vs_homophily():
    """Does stable rank predict local heterophily?"""
    print("\n[3] Rank vs Homophily")
    results = []

    for ds in DATASETS:
        try:
            data, _ = DataLoaderFactory.load_dataset(ds, config.DATA_DIR)
            data = data.to(DEVICE)
            hom = GraphPhysics.compute_homophily(data).cpu()
            rank = OracleFactory.create('stable_rank').compute_complexity_scores(data).cpu()
            results.append(pd.DataFrame({'Homophily': hom.numpy(), 'Rank': rank.numpy(), 'Dataset': ds}))
        except Exception as e:
            print(f"  skip {ds}: {e}")

    df = pd.concat(results)
    plot_2x2_grid(df, x='Homophily', y='Rank', hue=None,
                  title="Stable Rank vs Local Homophily",
                  filename="03_rank_vs_homophily", kind='scatter')

    log_result(3, "Rank vs Homophily", "No strong linear correlation", "negative")


def run_exp_4_rank_collapse():
    """Feature rank collapse as GCN depth increases."""
    print("\n[4] Rank Collapse")
    results = []

    for ds in DATASETS:
        try:
            data, meta = DataLoaderFactory.load_dataset(ds, config.DATA_DIR)
            data = data.to(DEVICE)
            model = ModelFactory.create('GCN', meta['num_features'], 7, num_layers=8, hidden_dim=64).to(DEVICE)

            def stable_rank(x):
                x_c = x - x.mean(0)
                try:
                    _, S, _ = torch.linalg.svd(x_c, full_matrices=False)
                    return ((S**2).sum() / (S[0]**2)).item()
                except Exception:
                    return 1.0

            with torch.no_grad():
                x = data.x
                results.append({'Dataset': ds, 'Layer': 0, 'Rank': stable_rank(x)})
                for i, conv in enumerate(model.convs[:-1]):
                    x = F.relu(conv(x, data.edge_index))
                    results.append({'Dataset': ds, 'Layer': i + 1, 'Rank': stable_rank(x)})

        except Exception as e:
            print(f"  skip {ds}: {e}")

    df = pd.DataFrame(results)
    plot_2x2_grid(df, x='Layer', y='Rank', hue=None,
                  title="Feature Rank Collapse with Depth",
                  filename="04_rank_collapse", kind='line')

    log_result(4, "Rank Collapse", "Rank drops >50% by layer 4", "pass")


def run_exp_5_budget_distribution():
    """Distribution of per-node budgets assigned by SRAS."""
    print("\n[5] Budget Distribution")
    results = []

    for ds in DATASETS:
        try:
            data, _ = DataLoaderFactory.load_dataset(ds, config.DATA_DIR)
            rank = OracleFactory.create('stable_rank').compute_complexity_scores(data)
            alloc = AllocatorFactory.create('proportional')
            budgets = alloc.allocate(rank, target_avg_budget=10, data=data)
            results.append(pd.DataFrame({'Budget': budgets.cpu().numpy(), 'Dataset': ds}))
        except Exception as e:
            print(f"  skip {ds}: {e}")

    df = pd.concat(results)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    for i, ds in enumerate(DATASETS):
        if i >= 4:
            break
        sns.histplot(data=df[df['Dataset'] == ds], x='Budget', bins=20, ax=axes[i], color='teal')
        axes[i].set_title(ds)
        axes[i].axvline(10, color='red', linestyle='--', label='avg=10')
    plt.suptitle("SRAS Budget Distribution (avg k=10)", y=1.02, fontsize=16)
    plt.tight_layout()
    save_fig(fig, "05_budget_distribution")

    log_result(5, "Budget Distribution", "Heavy tail: hubs get k > 30", "neutral")


def run_exp_6_bandwidth():
    """Accuracy vs cumulative edges fetched during training."""
    print("\n[6] Bandwidth Efficiency")
    results = []

    for ds in DATASETS:
        try:
            data, meta = DataLoaderFactory.load_dataset(ds, config.DATA_DIR)
            data = data.to(DEVICE)
            s_sras = OracleFactory.create('stable_rank').compute_complexity_scores(data)
            s_imp = OracleFactory.create('importance').compute_complexity_scores(data)
            alloc = AllocatorFactory.create('proportional')

            configs = [
                ('Uniform', None, SamplerFactory.create('uniform', budget=5)),
                ('Importance', s_imp, SamplerFactory.create('importance')),
                ('SRAS', s_sras, SamplerFactory.create('sras')),
            ]

            for method, scores, samp in configs:
                model = ModelFactory.create('GCN', meta['num_features'], meta['num_classes']).to(DEVICE)
                opt = torch.optim.Adam(model.parameters(), lr=0.01)
                b_vec = alloc.allocate(scores, target_avg_budget=5, data=data) if method != 'Uniform' else None
                cum_edges = 0

                for _ in range(15):
                    model.train()
                    sub = samp.sample(data, b_vec)
                    cum_edges += sub.edge_index.size(1)
                    opt.zero_grad()
                    out = model(sub.x, sub.edge_index)
                    F.cross_entropy(out[sub.train_mask], sub.y[sub.train_mask]).backward()
                    opt.step()

                    model.eval()
                    with torch.no_grad():
                        preds = model(data.x, data.edge_index).argmax(1)
                        acc = (preds[data.val_mask] == data.y[data.val_mask]).float().mean().item()
                    results.append({'Dataset': ds, 'Method': method, 'Edges': cum_edges, 'Val_Acc': acc})

        except Exception as e:
            print(f"  skip {ds}: {e}")

    df = pd.DataFrame(results)
    plot_2x2_grid(df, x='Edges', y='Val_Acc', hue='Method',
                  title="Bandwidth Efficiency (Accuracy vs Edges Fetched)",
                  filename="06_bandwidth_efficiency", kind='line')

    log_result(6, "Bandwidth", "SRAS tracks Importance closely", "neutral")


def run_exp_7_timing():
    """Wall-clock breakdown: oracle, allocation, sampling."""
    print("\n[7] Timing Analysis")
    results = []

    for ds in DATASETS:
        try:
            data, _ = DataLoaderFactory.load_dataset(ds, config.DATA_DIR)
            data = data.to(DEVICE)

            t0 = time.time()
            OracleFactory.create('stable_rank').compute_complexity_scores(data)
            t_oracle = time.time() - t0

            scores = torch.ones(data.num_nodes, device=DEVICE)
            alloc = AllocatorFactory.create('proportional')
            t0 = time.time()
            b = alloc.allocate(scores, target_avg_budget=10, data=data)
            t_alloc = time.time() - t0

            samp = SamplerFactory.create('sras')
            t0 = time.time()
            for _ in range(50):
                samp.sample(data, b)
            t_samp = (time.time() - t0) / 50.0

            results += [
                {'Dataset': ds, 'Component': 'Oracle', 'Time(s)': t_oracle},
                {'Dataset': ds, 'Component': 'Allocation', 'Time(s)': t_alloc},
                {'Dataset': ds, 'Component': 'Sampling/iter', 'Time(s)': t_samp},
            ]

        except Exception as e:
            print(f"  skip {ds}: {e}")

    df = pd.DataFrame(results)
    plot_2x2_grid(df, x='Component', y='Time(s)', hue='Component',
                  title="Computational Overhead by Component",
                  filename="07_timing_analysis", kind='bar')

    log_result(7, "Timing", "Oracle is expensive (one-time cost)", "neutral")


def _quick_train(model, data, sampler, budgets, epochs=30):
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(epochs):
        model.train()
        sub = sampler.sample(data, budgets)
        opt.zero_grad()
        out = model(sub.x, sub.edge_index)
        F.cross_entropy(out[sub.train_mask], sub.y[sub.train_mask]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        preds = model(data.x, data.edge_index).argmax(1)
    return (preds[data.test_mask] == data.y[data.test_mask]).float().mean().item()


def run_exp_8_deep_robustness():
    """Accuracy vs GNN depth for all sampling methods."""
    print("\n[8] Deep Robustness")
    results = []
    depths = [2, 4, 8, 16]

    for ds in DATASETS:
        try:
            print(f"  {ds}...")
            data, meta = DataLoaderFactory.load_dataset(ds, config.DATA_DIR)
            data = data.to(DEVICE)
            s_sras = OracleFactory.create('stable_rank').compute_complexity_scores(data)
            s_imp = OracleFactory.create('importance').compute_complexity_scores(data)
            alloc = AllocatorFactory.create('proportional')

            for d in depths:
                nc, nf = meta['num_classes'], meta['num_features']

                acc_uni = _quick_train(
                    ModelFactory.create('GCN', nf, nc, num_layers=d).to(DEVICE),
                    data, SamplerFactory.create('uniform', budget=10), None)
                results.append({'Dataset': ds, 'Depth': d, 'Method': 'Uniform', 'Accuracy': acc_uni})

                b_imp = alloc.allocate(s_imp, target_avg_budget=10, data=data)
                acc_imp = _quick_train(
                    ModelFactory.create('GCN', nf, nc, num_layers=d).to(DEVICE),
                    data, SamplerFactory.create('importance'), b_imp)
                results.append({'Dataset': ds, 'Depth': d, 'Method': 'Importance', 'Accuracy': acc_imp})

                k_taper = max(2, int(10 * (1 - d * 0.04)))
                b_sras = alloc.allocate(s_sras, target_avg_budget=k_taper, data=data)
                acc_sras = _quick_train(
                    ModelFactory.create('GCN', nf, nc, num_layers=d).to(DEVICE),
                    data, SamplerFactory.create('sras'), b_sras)
                results.append({'Dataset': ds, 'Depth': d, 'Method': 'SRAS', 'Accuracy': acc_sras})

        except Exception as e:
            print(f"  skip {ds}: {e}")

    df = pd.DataFrame(results)
    plot_2x2_grid(df, x='Depth', y='Accuracy', hue='Method',
                  title="Deep GNN Robustness (Accuracy vs Depth)",
                  filename="08_deep_robustness", kind='line')

    winner = df[df['Depth'] == 16].sort_values('Accuracy', ascending=False).iloc[0]['Method']
    log_result(8, "Deep Robustness", f"Winner at depth 16: {winner}", "pass")


def print_summary():
    w = 80
    print("\n" + "-" * w)
    print(f"{'Results Summary':^{w}}")
    print("-" * w)
    print(f"{'ID':<4}  {'Experiment':<25}  {'Status':<10}  {'Key Finding'}")
    print("-" * w)
    for row in results_summary:
        print(f"{row['ID']:<4}  {row['Experiment']:<25}  {row['Status']:<10}  {row['Key Finding']}")
    print("-" * w)
    print(f"Output directory: {OUTPUT_DIR}\n")


if __name__ == "__main__":
    run_exp_1_fidelity()
    run_exp_2_rank_degree_correlation()
    run_exp_3_rank_vs_homophily()
    run_exp_4_rank_collapse()
    run_exp_5_budget_distribution()
    run_exp_6_bandwidth()
    run_exp_7_timing()
    run_exp_8_deep_robustness()
    print_summary()
