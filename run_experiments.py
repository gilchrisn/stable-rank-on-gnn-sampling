"""
Experiment runner for the SRAS empirical study.

Six experiments, each run over multiple seeds with paired t-tests.
Results are written to outputs/rigorous_results/{csv,tables,figures}.

Usage:
    python run_experiments.py                        # all experiments, 10 seeds
    python run_experiments.py --exp 1 3              # specific experiments
    python run_experiments.py --seeds 5 --datasets Cora CiteSeer
"""

import os
import time
import argparse
import json
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from torch_geometric.utils import degree

from src.config import config
from src.data.factory import DataLoaderFactory
from src.oracles.factory import OracleFactory
from src.oracles.allocator_factory import AllocatorFactory
from src.samplers.factory import SamplerFactory
from src.models.factory import ModelFactory

warnings.filterwarnings("ignore", category=UserWarning)

RESULTS_DIR = "outputs/rigorous_results"
TABLES_DIR  = os.path.join(RESULTS_DIR, "tables")
CSV_DIR     = os.path.join(RESULTS_DIR, "csv")

DEFAULT_SEEDS    = list(range(10))
DEFAULT_DATASETS = ["Cora", "CiteSeer", "PubMed", "Chameleon", "Squirrel"]
DEFAULT_MODELS   = ["GCN", "GAT", "SAGE"]
DEFAULT_BUDGETS  = [3, 5, 10, 20, 50]
DEFAULT_DEPTHS   = [2, 4, 8, 16]
METHODS          = ["Full", "Uniform", "Importance", "SRAS"]

EPOCHS      = 200
PATIENCE    = 20
HIDDEN_DIM  = 64
LR          = 0.01
WEIGHT_DECAY = 5e-4
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_dirs():
    for d in [RESULTS_DIR, TABLES_DIR, CSV_DIR]:
        os.makedirs(d, exist_ok=True)


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_and_evaluate(model, data, epochs=EPOCHS, patience=PATIENCE,
                       sampler=None, budget_vector=None, track_curves=False):
    """Train with optional sampling and early stopping; evaluate on the full graph."""
    data  = data.to(DEVICE)
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val_loss = float("inf")
    best_state    = None
    best_epoch    = 0
    stale         = 0
    train_losses  = []
    val_accs      = []

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        if sampler is not None:
            sub  = sampler.sample(data, budget_vector)
            out  = model(sub.x, sub.edge_index)
            loss = F.cross_entropy(out[sub.train_mask], sub.y[sub.train_mask])
        else:
            out  = model(data.x, data.edge_index)
            loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])

        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits  = model(data.x, data.edge_index)
            val_loss = F.cross_entropy(logits[data.val_mask], data.y[data.val_mask]).item()
            val_acc  = (logits[data.val_mask].argmax(1) == data.y[data.val_mask]).float().mean().item()

        if track_curves:
            train_losses.append(loss.item())
            val_accs.append(val_acc)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch    = epoch
            stale         = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        logits   = model(data.x, data.edge_index)
        test_acc = (logits[data.test_mask].argmax(1) == data.y[data.test_mask]).float().mean().item()
        val_acc  = (logits[data.val_mask].argmax(1)  == data.y[data.val_mask]).float().mean().item()

    return {
        "test_acc":    test_acc,
        "val_acc":     val_acc,
        "best_epoch":  best_epoch,
        "train_curve": train_losses if track_curves else None,
        "val_curve":   val_accs    if track_curves else None,
    }


def make_model(arch, num_features, num_classes, num_layers=2):
    return ModelFactory.create(
        arch, in_features=num_features, out_features=num_classes,
        hidden_dim=HIDDEN_DIM, num_layers=num_layers
    )


def sampling_config(method, data, budget_k):
    """Return (sampler, budget_vector) for a given method name."""
    if method == "Full":
        return None, None
    if method == "Uniform":
        return SamplerFactory.create("uniform", budget=budget_k), None

    oracle_type  = "importance" if method == "Importance" else "stable_rank"
    sampler_type = "importance" if method == "Importance" else "sras"
    scores  = OracleFactory.create(oracle_type).compute_complexity_scores(data)
    budgets = AllocatorFactory.create("proportional").allocate(scores, target_avg_budget=budget_k, data=data)
    return SamplerFactory.create(sampler_type), budgets


def significance_marker(p_val):
    if p_val < 0.001: return "***"
    if p_val < 0.01:  return "**"
    if p_val < 0.05:  return "*"
    return ""


def save_tex(lines, filename):
    path = os.path.join(TABLES_DIR, filename)
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"  [table] {path}")


# --- Experiment 1: Classification Accuracy ----------------------------------

def experiment_1(datasets, models, seeds, budget_k=10):
    print(f"\nExp 1: Classification Accuracy  (k={budget_k}, {len(seeds)} seeds)")
    rows = []

    for ds_name in datasets:
        try:
            data, meta = DataLoaderFactory.load_dataset(ds_name, config.DATA_DIR)
        except Exception as e:
            print(f"  skip {ds_name}: {e}"); continue

        for arch in models:
            method_results = defaultdict(list)

            for seed in seeds:
                set_seed(seed)
                dev_data = data.to(DEVICE)
                for method in METHODS:
                    sampler, bvec = sampling_config(method, dev_data, budget_k)
                    result = train_and_evaluate(make_model(arch, meta["num_features"], meta["num_classes"]),
                                                dev_data, sampler=sampler, budget_vector=bvec)
                    method_results[method].append(result["test_acc"])
                    print(f"  {ds_name} {arch} seed={seed} {method}: {result['test_acc']:.4f}")

            sras = method_results["SRAS"]
            for method in METHODS:
                accs = method_results[method]
                sig  = ""
                if method != "SRAS" and len(accs) >= 2:
                    _, p = stats.ttest_rel(sras, accs)
                    sig  = significance_marker(p)
                rows.append({"Dataset": ds_name, "Model": arch, "Method": method,
                              "Accuracy": np.mean(accs), "Std": np.std(accs),
                              "Significance": sig, "Raw": accs})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(CSV_DIR, "exp1_accuracy.csv"), index=False)
    _write_accuracy_table(df)
    return df


def _write_accuracy_table(df):
    methods = df["Method"].unique()
    lines = [
        "% Exp 1: Classification Accuracy (mean±std, 10 seeds)",
        "% Bold = best per row. * p<0.05, ** p<0.01, *** p<0.001 (paired t-test vs SRAS)",
        f"\\begin{{tabular}}{{ll{'c' * len(methods)}}}",
        "\\toprule",
        "Dataset & Model & " + " & ".join(methods) + " \\\\",
        "\\midrule",
    ]
    for ds in df["Dataset"].unique():
        first = True
        for mdl in df["Model"].unique():
            sub  = df[(df["Dataset"] == ds) & (df["Model"] == mdl)]
            if sub.empty: continue
            best = sub["Accuracy"].max()
            cells = []
            for m in methods:
                row = sub[sub["Method"] == m]
                if row.empty: cells.append("--"); continue
                acc, std, sig = row["Accuracy"].values[0], row["Std"].values[0], row["Significance"].values[0]
                cell = f"{acc*100:.1f}$\\pm${std*100:.1f}{sig}"
                if abs(acc - best) < 1e-6:
                    cell = f"\\textbf{{{cell}}}"
                cells.append(cell)
            lines.append(f"{''.join([ds if first else ''])} & {mdl} & " + " & ".join(cells) + " \\\\")
            first = False
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    save_tex(lines, "exp1_accuracy.tex")


# --- Experiment 2: Budget Sensitivity ---------------------------------------

def experiment_2(datasets, seeds, budgets=None, arch="GCN"):
    budgets = budgets or DEFAULT_BUDGETS
    print(f"\nExp 2: Budget Sensitivity  (budgets={budgets}, {len(seeds)} seeds)")
    rows = []

    for ds_name in datasets:
        try:
            data, meta = DataLoaderFactory.load_dataset(ds_name, config.DATA_DIR)
        except Exception as e:
            print(f"  skip {ds_name}: {e}"); continue

        full_accs = []
        for seed in seeds:
            set_seed(seed)
            result = train_and_evaluate(make_model(arch, meta["num_features"], meta["num_classes"]), data.to(DEVICE))
            full_accs.append(result["test_acc"])
        rows.append({"Dataset": ds_name, "Budget": 999, "Method": "Full",
                     "Accuracy": np.mean(full_accs), "Std": np.std(full_accs), "Raw": full_accs})

        for k in budgets:
            for method in ["Uniform", "Importance", "SRAS"]:
                accs = []
                for seed in seeds:
                    set_seed(seed)
                    dev_data = data.to(DEVICE)
                    sampler, bvec = sampling_config(method, dev_data, k)
                    result = train_and_evaluate(make_model(arch, meta["num_features"], meta["num_classes"]),
                                                dev_data, sampler=sampler, budget_vector=bvec)
                    accs.append(result["test_acc"])
                rows.append({"Dataset": ds_name, "Budget": k, "Method": method,
                             "Accuracy": np.mean(accs), "Std": np.std(accs), "Raw": accs})
                print(f"  {ds_name} k={k} {method}: {np.mean(accs):.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(CSV_DIR, "exp2_budget_sensitivity.csv"), index=False)
    return df


# --- Experiment 3: Deep GNN Robustness -------------------------------------

def experiment_3(datasets, seeds, depths=None, arch="GCN", budget_k=10):
    depths = depths or DEFAULT_DEPTHS
    print(f"\nExp 3: Deep GNN Robustness  (depths={depths}, {len(seeds)} seeds)")
    rows = []

    for ds_name in datasets:
        try:
            data, meta = DataLoaderFactory.load_dataset(ds_name, config.DATA_DIR)
        except Exception as e:
            print(f"  skip {ds_name}: {e}"); continue

        for depth in depths:
            print(f"  {ds_name} depth={depth}")
            for method in METHODS:
                accs = []
                for seed in seeds:
                    set_seed(seed)
                    dev_data = data.to(DEVICE)
                    sampler, bvec = sampling_config(method, dev_data, budget_k)
                    result = train_and_evaluate(
                        make_model(arch, meta["num_features"], meta["num_classes"], num_layers=depth),
                        dev_data, sampler=sampler, budget_vector=bvec)
                    accs.append(result["test_acc"])
                rows.append({"Dataset": ds_name, "Depth": depth, "Method": method,
                             "Accuracy": np.mean(accs), "Std": np.std(accs), "Raw": accs})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(CSV_DIR, "exp3_deep_robustness.csv"), index=False)
    _write_depth_table(df)
    return df


def _write_depth_table(df):
    methods = df["Method"].unique()
    lines = [
        "% Exp 3: Deep GNN Robustness (mean±std, 10 seeds)",
        f"\\begin{{tabular}}{{lc{'c' * len(methods)}}}",
        "\\toprule",
        "Dataset & Depth & " + " & ".join(methods) + " \\\\",
        "\\midrule",
    ]
    for ds in df["Dataset"].unique():
        first = True
        for d in sorted(df["Depth"].unique()):
            sub  = df[(df["Dataset"] == ds) & (df["Depth"] == d)]
            best = sub["Accuracy"].max()
            cells = []
            for m in methods:
                row = sub[sub["Method"] == m]
                if row.empty: cells.append("--"); continue
                acc, std = row["Accuracy"].values[0], row["Std"].values[0]
                cell = f"{acc*100:.1f}$\\pm${std*100:.1f}"
                if abs(acc - best) < 1e-6:
                    cell = f"\\textbf{{{cell}}}"
                cells.append(cell)
            lines.append(f"{''.join([ds if first else ''])} & {d} & " + " & ".join(cells) + " \\\\")
            first = False
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    save_tex(lines, "exp3_deep_robustness.tex")


# --- Experiment 4: Convergence Speed ----------------------------------------

def experiment_4(datasets, seeds, arch="GCN", budget_k=10):
    print(f"\nExp 4: Convergence Speed  ({len(seeds)} seeds)")
    all_curves = {}
    target_rows = []

    for ds_name in datasets:
        try:
            data, meta = DataLoaderFactory.load_dataset(ds_name, config.DATA_DIR)
        except Exception as e:
            print(f"  skip {ds_name}: {e}"); continue

        all_curves[ds_name] = {}
        for method in METHODS:
            loss_curves, acc_curves = [], []
            for seed in seeds:
                set_seed(seed)
                dev_data = data.to(DEVICE)
                sampler, bvec = sampling_config(method, dev_data, budget_k)
                result = train_and_evaluate(
                    make_model(arch, meta["num_features"], meta["num_classes"]),
                    dev_data, sampler=sampler, budget_vector=bvec,
                    track_curves=True, patience=999)
                if result["train_curve"]:
                    loss_curves.append(result["train_curve"])
                    acc_curves.append(result["val_curve"])

            if not loss_curves:
                continue

            L = max(len(c) for c in loss_curves)
            pad = lambda curves: np.array([c + [c[-1]] * (L - len(c)) for c in curves])
            pl, pa = pad(loss_curves), pad(acc_curves)

            all_curves[ds_name][method] = {
                "loss_mean": pl.mean(0).tolist(), "loss_std": pl.std(0).tolist(),
                "acc_mean":  pa.mean(0).tolist(), "acc_std":  pa.std(0).tolist(),
            }

            if method != "Full" and "Full" in all_curves[ds_name]:
                target = np.max(all_curves[ds_name]["Full"]["acc_mean"]) * 0.9
                reached = np.where(pa.mean(0) >= target)[0]
                target_rows.append({
                    "Dataset": ds_name, "Method": method,
                    "Target_Acc": target,
                    "Epochs_to_Target": int(reached[0]) + 1 if len(reached) else EPOCHS,
                })

        print(f"  {ds_name} done")

    with open(os.path.join(CSV_DIR, "exp4_convergence_curves.json"), "w") as f:
        json.dump(all_curves, f, indent=2)

    if target_rows:
        pd.DataFrame(target_rows).to_csv(os.path.join(CSV_DIR, "exp4_epochs_to_target.csv"), index=False)

    return all_curves


# --- Experiment 5: Geometric Fidelity ---------------------------------------

def experiment_5(datasets, seeds, budgets=None, arch="GCN"):
    budgets = budgets or DEFAULT_BUDGETS
    print(f"\nExp 5: Geometric Fidelity  (budgets={budgets}, {len(seeds)} seeds)")
    rows = []

    for ds_name in datasets:
        try:
            data, meta = DataLoaderFactory.load_dataset(ds_name, config.DATA_DIR)
        except Exception as e:
            print(f"  skip {ds_name}: {e}"); continue

        for seed in seeds:
            set_seed(seed)
            dev_data = data.to(DEVICE)
            model = make_model(arch, meta["num_features"], meta["num_classes"])
            train_and_evaluate(model, dev_data)
            model.eval()

            with torch.no_grad():
                exact_emb  = model.get_embeddings(dev_data.x, dev_data.edge_index)
                exact_pred = model(dev_data.x, dev_data.edge_index).argmax(1)

            for k in budgets:
                for method in ["Uniform", "Importance", "SRAS"]:
                    sampler, bvec = sampling_config(method, dev_data, k)
                    sub = sampler.sample(dev_data, bvec)
                    with torch.no_grad():
                        approx_emb  = model.get_embeddings(sub.x, sub.edge_index)
                        approx_pred = model(sub.x, sub.edge_index).argmax(1)

                    rows.append({
                        "Dataset":    ds_name,
                        "Seed":       seed,
                        "Budget":     k,
                        "Method":     method,
                        "Fidelity":   F.cosine_similarity(exact_emb, approx_emb, dim=1).mean().item(),
                        "Agreement":  (exact_pred == approx_pred).float().mean().item(),
                        "Edge_Ratio": sub.edge_index.size(1) / dev_data.edge_index.size(1),
                    })

        print(f"  {ds_name} done")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(CSV_DIR, "exp5_fidelity.csv"), index=False)
    df.groupby(["Dataset", "Budget", "Method"]).agg(
        Fidelity_Mean=("Fidelity", "mean"),   Fidelity_Std=("Fidelity", "std"),
        Agreement_Mean=("Agreement", "mean"),  Agreement_Std=("Agreement", "std"),
        Edge_Ratio_Mean=("Edge_Ratio", "mean"),
    ).reset_index().to_csv(os.path.join(CSV_DIR, "exp5_fidelity_agg.csv"), index=False)
    return df


# --- Experiment 6: Rank–Degree Diagnostic -----------------------------------

def experiment_6(datasets):
    print(f"\nExp 6: Rank–Degree Diagnostic")
    corr_rows, node_rows = [], []

    for ds_name in datasets:
        try:
            data, _ = DataLoaderFactory.load_dataset(ds_name, config.DATA_DIR)
        except Exception as e:
            print(f"  skip {ds_name}: {e}"); continue

        deg  = degree(data.edge_index[0], data.num_nodes).float().cpu().numpy()
        rank = OracleFactory.create("stable_rank").compute_complexity_scores(data).cpu().numpy()

        pr, pp = stats.pearsonr(deg, rank)
        sr, sp = stats.spearmanr(deg, rank)

        corr_rows.append({"Dataset": ds_name, "Pearson_r": pr, "Pearson_p": pp,
                          "Spearman_rho": sr, "Spearman_p": sp,
                          "Rank_Mean": rank.mean(), "Rank_Std": rank.std(),
                          "Degree_Mean": deg.mean(), "Degree_Std": deg.std(),
                          "Num_Nodes": data.num_nodes, "Num_Edges": data.edge_index.size(1)})

        for i in range(data.num_nodes):
            node_rows.append({"Dataset": ds_name, "Degree": deg[i],
                               "StableRank": rank[i], "LogDegree": np.log1p(deg[i])})

        verdict = "UNIQUE" if abs(pr) < 0.8 else "CORRELATED WITH DEGREE"
        print(f"  {ds_name}: Pearson r={pr:.3f}, Spearman rho={sr:.3f} → {verdict}")

    df = pd.DataFrame(corr_rows)
    df.to_csv(os.path.join(CSV_DIR, "exp6_rank_degree_correlation.csv"), index=False)
    pd.DataFrame(node_rows).to_csv(os.path.join(CSV_DIR, "exp6_node_scatter.csv"), index=False)

    lines = [
        "% Exp 6: Stable Rank vs Degree Correlation",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Dataset & Pearson $r$ & $p$-value & Spearman $\\rho$ & Verdict \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        v = "Unique" if abs(row["Pearson_r"]) < 0.8 else "Correlated"
        lines.append(f"{row['Dataset']} & {row['Pearson_r']:.3f} & "
                     f"{row['Pearson_p']:.1e} & {row['Spearman_rho']:.3f} & {v} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    save_tex(lines, "exp6_correlation.tex")
    return df


# --- CLI --------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="SRAS experiment suite")
    parser.add_argument("--exp",      nargs="*",  type=int, default=None)
    parser.add_argument("--seeds",    type=int,   default=10)
    parser.add_argument("--datasets", nargs="*",  default=None)
    parser.add_argument("--models",   nargs="*",  default=None)
    parser.add_argument("--budget",   type=int,   default=10)
    args = parser.parse_args()

    setup_dirs()

    seeds    = list(range(args.seeds))
    datasets = args.datasets or DEFAULT_DATASETS
    models   = args.models   or DEFAULT_MODELS
    exps     = args.exp      or [1, 2, 3, 4, 5, 6]

    print(f"Device: {DEVICE} | Seeds: {len(seeds)} | Datasets: {datasets}")
    t0 = time.time()

    if 1 in exps: experiment_1(datasets, models, seeds, budget_k=args.budget)
    if 2 in exps: experiment_2(datasets, seeds)
    if 3 in exps: experiment_3(datasets, seeds)
    if 4 in exps: experiment_4(datasets, seeds)
    if 5 in exps: experiment_5(datasets, seeds)
    if 6 in exps: experiment_6(datasets)

    print(f"\nDone. Total: {(time.time()-t0)/60:.1f} min → {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
