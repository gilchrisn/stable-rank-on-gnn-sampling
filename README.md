# Why Importance Sampling Works: A Stable Rank Perspective on GNN Neighborhood Sampling

Degree-proportional importance sampling is the dominant heuristic for scaling GNNs, but its theoretical grounding is weak. This project shows that the **matrix-sketching-optimal sampling budget** (derived from the stable rank of neighborhood feature matrices) **collapses to node degree** on real-world graphs (Pearson r = 0.88--0.97). This provides a spectral justification for the heuristic: it is a first-order approximation to the theoretically optimal allocation.

---

## Core Result

![Rank vs Degree](outputs/rigorous_results/figures/fig6_rank_vs_degree.png)

Stable rank measures the effective dimensionality of a node's neighborhood feature space. Matrix sketching theory says you need k ~ sr(A) samples to reconstruct A faithfully. We computed sr(A_{N(v)}) for every node across five graphs:

| Dataset | Pearson r | Spearman ρ |
|---|---|---|
| Cora | 0.887 | 0.960 |
| CiteSeer | 0.949 | 0.878 |
| PubMed | 0.886 | 0.909 |
| Chameleon | 0.884 | 0.917 |
| Squirrel | 0.970 | 0.982 |

**Interpretation:** Degree-proportional sampling (`k_v ~ deg(v)`) closely tracks the sketching-theoretic optimum (`k_v ~ sr(A_{N(v)})`). The heuristic works because high-degree neighborhoods mechanically have higher effective dimensionality.

**Why this happens:** For a node with degree d_v, the neighborhood matrix A ∈ R^{d_v × d} has sr(A) ≤ d_v. On power-law graphs where most nodes have small degree, this upper bound binds tightly. Among high-degree nodes, the Frobenius norm grows as ~d_v while the spectral norm grows sublinearly, so the ratio sr = ||A||_F² / σ₁² scales approximately linearly with degree.

---

## Classification Accuracy

![Accuracy Benchmark](outputs/rigorous_results/figures/fig1_accuracy_benchmark.png)

SRAS (stable-rank-proportional budgets) and Importance (degree-proportional budgets) produce **statistically indistinguishable results** in 13 of 15 dataset-model configurations (paired t-test, 10 seeds). This confirms the equivalence predicted by the rank--degree correlation.

```
Dataset     Model   Full          Uniform       Importance    SRAS
Cora        GCN     80.6±0.5      79.5±0.9      80.1±0.6      80.0±0.5
            GAT     80.2±2.0      79.8±1.0      79.7±1.3      80.4±1.0
            SAGE    78.8±0.7      78.1±1.2      78.6±0.5      78.9±0.5
CiteSeer    GCN     68.7±0.6      68.6±0.5      68.4±0.6      68.1±0.7
            GAT     65.3±1.7      67.1±1.7      65.7±1.7      66.7±1.7
            SAGE    67.0±1.1      66.9±1.1      66.8±0.7      66.5±1.1
PubMed      GCN     78.5±0.4      78.2±0.4      78.3±0.4      78.5±0.3
            GAT     77.2±1.0      76.3±0.9      76.9±1.1      77.9±0.9
            SAGE    75.4±0.5      75.2±0.7      75.3±0.5      75.5±0.5
Chameleon   GCN     39.0±2.8      33.2±4.0      37.3±4.2      36.9±5.1
            GAT     45.5±1.6      46.0±0.7      46.0±1.5      44.4±1.7
            SAGE    49.6±1.0      49.7±0.6      50.1±0.9      49.4±0.7
Squirrel    GCN     25.9±1.7      25.0±1.5      25.4±1.6      26.8±2.2
            GAT     28.9±2.0      29.3±1.0      29.2±0.9      29.5±0.6
            SAGE    36.2±0.7      36.3±0.9      35.0±1.2      36.9±1.2
```

---

## Secondary Finding: Subsampling as Oversmoothing Regularizer

![Deep Robustness](outputs/rigorous_results/figures/fig3_deep_robustness.png)

At depth 8 on PubMed, **Uniform sampling (69.4%) beats the full graph (51.7%) by 17.7 percentage points**. Degree-correlated methods (Importance: 52.0%, SRAS: 58.3%) do not achieve this because they preserve proportionally more hub edges, which are the primary channels for oversmoothing.

This means the optimal sampling strategy depends on depth: degree-proportional is near-optimal for shallow GNNs (where reconstruction matters), but uniform is better for deep GNNs (where regularization matters).

---

## Additional Experiments

### Budget Sensitivity
![Budget Sensitivity](outputs/rigorous_results/figures/fig2_budget_sensitivity.png)

SRAS and Importance track each other at every budget level k ∈ {3, 5, 10, 20, 50}, converging to full-graph accuracy by k ≈ 20.

### Convergence
![Convergence Loss](outputs/rigorous_results/figures/fig4a_convergence_loss.png)
![Convergence Accuracy](outputs/rigorous_results/figures/fig4b_convergence_accuracy.png)

### Geometric Fidelity
![Fidelity](outputs/rigorous_results/figures/fig5a_fidelity_curves.png)
![Agreement](outputs/rigorous_results/figures/fig5b_agreement_curves.png)

SRAS achieves high cosine fidelity with the full-graph aggregation. However, reconstruction quality and classification utility are different objectives---good fidelity does not predict good accuracy.

---

## Repository Structure

```
stable_rank/
├── src/
│   ├── config.py
│   ├── data/                      # Planetoid and Wikipedia loaders
│   ├── oracles/                   # BudgetOracle: stable_rank, importance, hutchinson
│   ├── samplers/                  # GraphSampler: sras, uniform, importance
│   ├── models/                    # GCN, GAT, GraphSAGE
│   ├── training/                  # GNNTrainer with early stopping
│   ├── experiments/               # BaseExperiment + 6 experiment implementations
│   ├── analysis/                  # Homophily, Dirichlet energy, reconstruction error
│   └── metrics/                   # Paired t-tests, significance formatting
├── run_experiments.py             # Main experiment runner (Exps 1-6)
├── plot_results.py                # Figure generation from CSV/JSON
├── master_runner.py               # Exploratory 8-experiment suite
├── main.py                       # CLI entry point
├── report/
│   ├── main.tex                   # Full paper
│   └── references.bib
└── outputs/rigorous_results/      # All CSVs, LaTeX tables, and figures
```

---

## Reproducing Results

```bash
# install
pip install torch torch_geometric scipy pandas seaborn matplotlib
pip install -e .

# run all 6 experiments (10 seeds each)
python run_experiments.py --datasets Cora CiteSeer PubMed Chameleon Squirrel \
                          --models GCN GAT SAGE --seeds 10

# generate figures
python plot_results.py

# compile report
cd report && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Extending the Framework

Add a new oracle by implementing `compute_complexity_scores`:

```python
from src.oracles.base import BudgetOracle

class MyOracle(BudgetOracle):
    def compute_complexity_scores(self, data, layer_idx=0):
        return my_scores(data)  # shape [num_nodes]
```

Register in `src/oracles/factory.py`. The same pattern applies to allocators and samplers.

---

## License

MIT
