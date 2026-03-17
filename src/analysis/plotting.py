"""Publication-ready plot generation for stress test dashboards."""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os
import torch
import numpy as np
from typing import Dict, Any

sns.set_theme(style="whitegrid", context="notebook", font_scale=0.9)

PALETTE = {
    'Uniform': '#e74c3c',
    'SRAS': '#f1c40f',
    'Imp': '#3498db',
    'Cov': '#2ecc71',
    'Exact': 'black',
}


class Plotter:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def save_plot(self, filename: str):
        path = os.path.join(self.output_dir, filename)
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"  saved: {path}")

    def plot_stress_dashboard(
        self,
        dataset_name: str,
        ranks: torch.Tensor,
        degrees: torch.Tensor,
        homophily: torch.Tensor,
        stats_df: pd.DataFrame,
        error_df: pd.DataFrame,
        bucket_df: pd.DataFrame,
    ):
        fig, axes = plt.subplots(4, 3, figsize=(18, 22))
        corr = float(pd.Series(ranks.numpy()).corr(pd.Series(homophily.numpy())))
        fig.suptitle(f"{dataset_name} — rank/homophily r={corr:.2f}", fontsize=16, y=0.99)

        sns.histplot(x=ranks.numpy(), kde=True, ax=axes[0, 0], color='purple')
        axes[0, 0].set_title("Stable Rank Distribution")

        sns.histplot(x=degrees.numpy(), kde=True, ax=axes[0, 1], color='orange', log_scale=True)
        axes[0, 1].set_title("Degree Distribution")

        if len(ranks) > 1000:
            axes[0, 2].hexbin(homophily.numpy(), ranks.numpy(), gridsize=25, cmap='inferno', mincnt=1)
        else:
            sns.scatterplot(x=homophily.numpy(), y=ranks.numpy(), ax=axes[0, 2], alpha=0.5, color='teal')
        axes[0, 2].set_title("Rank vs Homophily")

        sns.barplot(data=stats_df, x='Method', y='Accuracy', ax=axes[1, 0], palette=PALETTE)
        axes[1, 0].set_ylim(0, 1.0)
        axes[1, 0].set_title("Accuracy")

        sns.barplot(data=stats_df, x='Method', y='Orphan_Rate', ax=axes[1, 1], palette="Reds")
        axes[1, 1].set_title("Orphan Rate")

        sns.barplot(data=stats_df, x='Method', y='Energy_Ratio', ax=axes[1, 2], palette="Blues")
        axes[1, 2].set_title("Energy Ratio")
        axes[1, 2].axhline(1.0, color='red', linestyle='--')

        sns.lineplot(data=error_df, x='Rank_Bin', y='Error', hue='Method', palette=PALETTE, ax=axes[2, 0])
        axes[2, 0].set_title("Error vs Complexity")

        sns.lineplot(data=error_df, x='Degree_Bin', y='Error', hue='Method', palette=PALETTE, ax=axes[2, 1])
        axes[2, 1].set_title("Error vs Degree")

        sns.kdeplot(data=error_df, x='Error', hue='Method', fill=True, common_norm=False, ax=axes[2, 2], palette=PALETTE)
        axes[2, 2].set_title("Error Density")

        sns.barplot(data=bucket_df, x='Bucket', y='Correct', hue='Method', palette=PALETTE, ax=axes[3, 0])
        axes[3, 0].set_title("Accuracy by Node Type")

        axes[3, 1].axis('off')
        axes[3, 2].axis('off')

        self.save_plot(f"{dataset_name}_dashboard.png")
