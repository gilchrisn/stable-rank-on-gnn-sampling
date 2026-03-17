"""
Generate figures from experiment outputs.

Usage:
  python plot_results.py              # all plots
  python plot_results.py --exp 1 3    # specific experiments
"""

import os
import sys
import json
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore", category=UserWarning)

RESULTS_DIR = "outputs/rigorous_results"
CSV_DIR = os.path.join(RESULTS_DIR, "csv")
FIGS_DIR = os.path.join(RESULTS_DIR, "figures")

METHOD_COLORS = {
    "Full": "#2c3e50",
    "Uniform": "#3498db",
    "Importance": "#e67e22",
    "SRAS": "#e74c3c",
}
METHOD_MARKERS = {
    "Full": "s",
    "Uniform": "o",
    "Importance": "^",
    "SRAS": "D",
}

def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "legend.fontsize": 9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    os.makedirs(FIGS_DIR, exist_ok=True)


def savefig(fig, name):
    path = os.path.join(FIGS_DIR, f"{name}.pdf")
    fig.savefig(path)
    path_png = os.path.join(FIGS_DIR, f"{name}.png")
    fig.savefig(path_png)
    plt.close(fig)
    print(f"  [FIG] {path}")


def plot_exp1():
    csv_path = os.path.join(CSV_DIR, "exp1_accuracy.csv")
    if not os.path.exists(csv_path):
        print("  [SKIP] exp1_accuracy.csv not found")
        return

    df = pd.read_csv(csv_path)
    datasets = df["Dataset"].unique()
    models = df["Model"].unique()
    methods = [m for m in ["Full", "Uniform", "Importance", "SRAS"] if m in df["Method"].unique()]

    n_ds = len(datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(4 * n_ds, 4), sharey=True)
    if n_ds == 1:
        axes = [axes]

    for ax, ds in zip(axes, datasets):
        sub = df[df["Dataset"] == ds]
        x_labels = []
        x_pos = []
        bar_data = {}

        for m_idx, mdl in enumerate(models):
            for meth_idx, meth in enumerate(methods):
                row = sub[(sub["Model"] == mdl) & (sub["Method"] == meth)]
                if row.empty:
                    continue
                key = f"{mdl}"
                if key not in bar_data:
                    bar_data[key] = {"pos": m_idx, "methods": {}}
                bar_data[key]["methods"][meth] = (row["Accuracy"].values[0], row["Std"].values[0])

        n_methods = len(methods)
        width = 0.8 / n_methods

        for meth_idx, meth in enumerate(methods):
            positions = []
            heights = []
            errors = []
            for m_idx, mdl in enumerate(models):
                key = mdl
                if key in bar_data and meth in bar_data[key]["methods"]:
                    acc, std = bar_data[key]["methods"][meth]
                    positions.append(m_idx + (meth_idx - n_methods / 2 + 0.5) * width)
                    heights.append(acc * 100)
                    errors.append(std * 100)

            ax.bar(positions, heights, width * 0.9, yerr=errors,
                   label=meth, color=METHOD_COLORS.get(meth, "#999"),
                   capsize=2, edgecolor="white", linewidth=0.5)

        ax.set_title(ds)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models)
        ax.set_xlabel("")

    axes[0].set_ylabel("Test Accuracy (%)")
    axes[-1].legend(loc="lower right", framealpha=0.9)
    fig.suptitle("Classification Accuracy (k=10, 10 seeds)", y=1.02, fontsize=14)
    plt.tight_layout()
    savefig(fig, "fig1_accuracy_benchmark")


def plot_exp2():
    csv_path = os.path.join(CSV_DIR, "exp2_budget_sensitivity.csv")
    if not os.path.exists(csv_path):
        print("  [SKIP] exp2_budget_sensitivity.csv not found")
        return

    df = pd.read_csv(csv_path)
    df_sampled = df[df["Budget"] != 999]  # exclude Full sentinel
    df_full = df[df["Budget"] == 999]

    datasets = df_sampled["Dataset"].unique()
    n_ds = len(datasets)
    cols = min(3, n_ds)
    rows_n = (n_ds + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(5 * cols, 4 * rows_n), squeeze=False)

    for idx, ds in enumerate(datasets):
        ax = axes[idx // cols][idx % cols]
        sub = df_sampled[df_sampled["Dataset"] == ds]

        for method in sub["Method"].unique():
            msub = sub[sub["Method"] == method].sort_values("Budget")
            ax.errorbar(msub["Budget"], msub["Accuracy"] * 100, yerr=msub["Std"] * 100,
                        marker=METHOD_MARKERS.get(method, "o"),
                        color=METHOD_COLORS.get(method, "#999"),
                        label=method, capsize=3, linewidth=1.5, markersize=5)

        # Full graph baseline
        full_row = df_full[df_full["Dataset"] == ds]
        if not full_row.empty:
            full_acc = full_row["Accuracy"].values[0] * 100
            ax.axhline(full_acc, color=METHOD_COLORS["Full"], linestyle="--",
                       alpha=0.7, label=f"Full ({full_acc:.1f}%)")

        ax.set_title(ds)
        ax.set_xlabel("Budget k")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
        ax.set_xticks([3, 5, 10, 20, 50])

    axes[0][0].set_ylabel("Test Accuracy (%)")
    axes[0][-1].legend(loc="lower right", framealpha=0.9)

    # Hide empty subplots
    for idx in range(n_ds, rows_n * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    fig.suptitle("Budget Sensitivity: Accuracy vs Sampling Budget k", y=1.02, fontsize=14)
    plt.tight_layout()
    savefig(fig, "fig2_budget_sensitivity")


def plot_exp3():
    csv_path = os.path.join(CSV_DIR, "exp3_deep_robustness.csv")
    if not os.path.exists(csv_path):
        print("  [SKIP] exp3_deep_robustness.csv not found")
        return

    df = pd.read_csv(csv_path)
    datasets = df["Dataset"].unique()
    n_ds = len(datasets)
    cols = min(3, n_ds)
    rows_n = (n_ds + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(5 * cols, 4 * rows_n), squeeze=False)

    for idx, ds in enumerate(datasets):
        ax = axes[idx // cols][idx % cols]
        sub = df[df["Dataset"] == ds]

        for method in sub["Method"].unique():
            msub = sub[sub["Method"] == method].sort_values("Depth")
            ax.errorbar(msub["Depth"], msub["Accuracy"] * 100, yerr=msub["Std"] * 100,
                        marker=METHOD_MARKERS.get(method, "o"),
                        color=METHOD_COLORS.get(method, "#999"),
                        label=method, capsize=3, linewidth=1.5, markersize=5)

        ax.set_title(ds)
        ax.set_xlabel("GNN Depth (Layers)")
        ax.set_xticks(sorted(df["Depth"].unique()))

    axes[0][0].set_ylabel("Test Accuracy (%)")
    axes[0][-1].legend(loc="best", framealpha=0.9)

    for idx in range(n_ds, rows_n * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    fig.suptitle("Deep GNN Robustness: Accuracy vs Network Depth (k=10)", y=1.02, fontsize=14)
    plt.tight_layout()
    savefig(fig, "fig3_deep_robustness")


def plot_exp4():
    json_path = os.path.join(CSV_DIR, "exp4_convergence_curves.json")
    if not os.path.exists(json_path):
        print("  [SKIP] exp4_convergence_curves.json not found")
        return

    with open(json_path) as f:
        all_curves = json.load(f)

    datasets = list(all_curves.keys())
    n_ds = len(datasets)

    # Two figures: loss curves and accuracy curves
    for metric_key, metric_label, fname in [
        ("loss_mean", "Training Loss", "fig4a_convergence_loss"),
        ("acc_mean", "Validation Accuracy", "fig4b_convergence_accuracy"),
    ]:
        cols = min(3, n_ds)
        rows_n = (n_ds + cols - 1) // cols
        fig, axes = plt.subplots(rows_n, cols, figsize=(5 * cols, 4 * rows_n), squeeze=False)

        for idx, ds in enumerate(datasets):
            ax = axes[idx // cols][idx % cols]
            curves = all_curves[ds]

            for method, cdata in curves.items():
                if metric_key not in cdata:
                    continue
                y = np.array(cdata[metric_key])
                std_key = metric_key.replace("mean", "std")
                y_std = np.array(cdata.get(std_key, np.zeros_like(y)))
                x = np.arange(1, len(y) + 1)

                color = METHOD_COLORS.get(method, "#999")
                ax.plot(x, y, label=method, color=color, linewidth=1.2)
                ax.fill_between(x, y - y_std, y + y_std, alpha=0.15, color=color)

            ax.set_title(ds)
            ax.set_xlabel("Epoch")
            if "loss" in metric_key:
                ax.set_yscale("log")

        axes[0][0].set_ylabel(metric_label)
        axes[0][-1].legend(loc="best", framealpha=0.9)

        for idx in range(n_ds, rows_n * cols):
            axes[idx // cols][idx % cols].set_visible(False)

        fig.suptitle(f"Convergence: {metric_label} over Training Epochs", y=1.02, fontsize=14)
        plt.tight_layout()
        savefig(fig, fname)

    # Epochs-to-target bar chart
    csv_path = os.path.join(CSV_DIR, "exp4_epochs_to_target.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(data=df, x="Dataset", y="Epochs_to_Target", hue="Method",
                    palette=METHOD_COLORS, ax=ax)
        ax.set_ylabel("Epochs to 90% of Full Accuracy")
        ax.set_title("Convergence Speed: Epochs to Reach 90% Target Accuracy")
        plt.tight_layout()
        savefig(fig, "fig4c_epochs_to_target")


def plot_exp5():
    csv_path = os.path.join(CSV_DIR, "exp5_fidelity_agg.csv")
    if not os.path.exists(csv_path):
        print("  [SKIP] exp5_fidelity_agg.csv not found")
        return

    df = pd.read_csv(csv_path)
    datasets = df["Dataset"].unique()
    n_ds = len(datasets)

    # Fidelity vs Budget curves
    cols = min(3, n_ds)
    rows_n = (n_ds + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(5 * cols, 4 * rows_n), squeeze=False)

    for idx, ds in enumerate(datasets):
        ax = axes[idx // cols][idx % cols]
        sub = df[df["Dataset"] == ds]

        for method in sub["Method"].unique():
            msub = sub[sub["Method"] == method].sort_values("Budget")
            ax.errorbar(msub["Budget"], msub["Fidelity_Mean"],
                        yerr=msub["Fidelity_Std"],
                        marker=METHOD_MARKERS.get(method, "o"),
                        color=METHOD_COLORS.get(method, "#999"),
                        label=method, capsize=3, linewidth=1.5, markersize=5)

        ax.set_title(ds)
        ax.set_xlabel("Budget k")
        ax.set_ylim(0, 1.05)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
        ax.set_xticks([3, 5, 10, 20, 50])

    axes[0][0].set_ylabel("Cosine Fidelity")
    axes[0][-1].legend(loc="lower right", framealpha=0.9)

    for idx in range(n_ds, rows_n * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    fig.suptitle("Geometric Fidelity: Embedding Similarity vs Budget", y=1.02, fontsize=14)
    plt.tight_layout()
    savefig(fig, "fig5a_fidelity_curves")

    # Agreement vs Budget
    fig2, axes2 = plt.subplots(rows_n, cols, figsize=(5 * cols, 4 * rows_n), squeeze=False)

    for idx, ds in enumerate(datasets):
        ax = axes2[idx // cols][idx % cols]
        sub = df[df["Dataset"] == ds]

        for method in sub["Method"].unique():
            msub = sub[sub["Method"] == method].sort_values("Budget")
            ax.errorbar(msub["Budget"], msub["Agreement_Mean"],
                        yerr=msub["Agreement_Std"],
                        marker=METHOD_MARKERS.get(method, "o"),
                        color=METHOD_COLORS.get(method, "#999"),
                        label=method, capsize=3, linewidth=1.5, markersize=5)

        ax.set_title(ds)
        ax.set_xlabel("Budget k")
        ax.set_ylim(0, 1.05)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
        ax.set_xticks([3, 5, 10, 20, 50])

    axes2[0][0].set_ylabel("Prediction Agreement")
    axes2[0][-1].legend(loc="lower right", framealpha=0.9)

    for idx in range(n_ds, rows_n * cols):
        axes2[idx // cols][idx % cols].set_visible(False)

    fig2.suptitle("Prediction Agreement: Label Consistency vs Budget", y=1.02, fontsize=14)
    plt.tight_layout()
    savefig(fig2, "fig5b_agreement_curves")


def plot_exp6():
    csv_path = os.path.join(CSV_DIR, "exp6_node_scatter.csv")
    corr_path = os.path.join(CSV_DIR, "exp6_rank_degree_correlation.csv")

    if not os.path.exists(csv_path):
        print("  [SKIP] exp6_node_scatter.csv not found")
        return

    df = pd.read_csv(csv_path)
    df_corr = pd.read_csv(corr_path) if os.path.exists(corr_path) else None

    datasets = df["Dataset"].unique()
    n_ds = len(datasets)
    cols = min(3, n_ds)
    rows_n = (n_ds + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(5 * cols, 4.5 * rows_n), squeeze=False)

    for idx, ds in enumerate(datasets):
        ax = axes[idx // cols][idx % cols]
        sub = df[df["Dataset"] == ds]

        ax.scatter(sub["LogDegree"], sub["StableRank"], alpha=0.15, s=8,
                   color="#3498db", edgecolors="none")

        # Add regression line
        slope, intercept, r_val, p_val, _ = stats.linregress(sub["LogDegree"], sub["StableRank"])
        x_line = np.linspace(sub["LogDegree"].min(), sub["LogDegree"].max(), 100)
        ax.plot(x_line, slope * x_line + intercept, "r--", linewidth=1.5, alpha=0.8)

        # Annotate
        corr_text = f"r = {r_val:.3f}"
        if df_corr is not None:
            crow = df_corr[df_corr["Dataset"] == ds]
            if not crow.empty:
                rho = crow["Spearman_rho"].values[0]
                corr_text += f"\n$\\rho$ = {rho:.3f}"

        ax.text(0.05, 0.95, corr_text, transform=ax.transAxes,
                va="top", fontsize=10, bbox=dict(boxstyle="round,pad=0.3",
                facecolor="white", alpha=0.8))

        ax.set_title(ds)
        ax.set_xlabel("log(1 + Degree)")
        ax.set_ylabel("Stable Rank")

    for idx in range(n_ds, rows_n * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    fig.suptitle("Stable Rank vs Node Degree: Signal Independence", y=1.02, fontsize=14)
    plt.tight_layout()
    savefig(fig, "fig6_rank_vs_degree")


def main():
    parser = argparse.ArgumentParser(description="Generate plots from experiment results")
    parser.add_argument("--exp", nargs="*", type=int, default=None)
    args = parser.parse_args()

    setup_style()

    exps = args.exp or [1, 2, 3, 4, 5, 6]

    print("Generating publication-quality figures...")

    plotters = {
        1: ("Accuracy Benchmark", plot_exp1),
        2: ("Budget Sensitivity", plot_exp2),
        3: ("Deep Robustness", plot_exp3),
        4: ("Convergence", plot_exp4),
        5: ("Fidelity", plot_exp5),
        6: ("Rank vs Degree", plot_exp6),
    }

    for exp_id in exps:
        if exp_id in plotters:
            name, fn = plotters[exp_id]
            print(f"\n  Figure {exp_id}: {name}")
            fn()

    print(f"\nAll figures saved to: {FIGS_DIR}/")


if __name__ == "__main__":
    main()
