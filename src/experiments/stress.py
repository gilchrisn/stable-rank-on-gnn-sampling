"""Starvation stress test: performance under extreme budget constraints (k=3)."""

import torch
import pandas as pd
import numpy as np
from torch_geometric.utils import degree
from .base import BaseExperiment
from ..data.factory import DataLoaderFactory
from ..oracles.factory import OracleFactory
from ..oracles.allocator_factory import AllocatorFactory
from ..samplers.factory import SamplerFactory
from ..models.factory import ModelFactory
from ..analysis.physics import GraphPhysics
from ..analysis.plotting import Plotter


class StressTestExperiment(BaseExperiment):
    """Physics and accuracy analysis at k=3 (starvation budget)."""

    def setup(self) -> None:
        print(f"[StressTest] Loading {self.args.dataset}...")
        self.data, self.metadata = DataLoaderFactory.load_dataset(self.args.dataset, self.config.DATA_DIR)
        self.data = self.data.to(self.device)
        self.target_budget = 3

        self.oracle_rank = OracleFactory.create('stable_rank')
        self.oracle_imp = OracleFactory.create('importance')

        self.allocators = {
            'Uniform': AllocatorFactory.create('uniform'),
            'SRAS': AllocatorFactory.create('proportional'),
            'Cov': AllocatorFactory.create('coverage'),
            'Imp': AllocatorFactory.create('proportional'),
        }

        self.samplers = {
            'Uniform': SamplerFactory.create('uniform', budget=self.target_budget),
            'SRAS': SamplerFactory.create('sras'),
            'Cov': SamplerFactory.create('sras'),
            'Imp': SamplerFactory.create('importance'),
        }

        self.model = ModelFactory.create(
            'GAT',
            in_features=self.metadata['num_features'],
            out_features=self.metadata['num_classes'],
        )

    def run(self):
        print("[StressTest] Computing scores...")
        ranks = self.oracle_rank.compute_complexity_scores(self.data)
        imp_scores = self.oracle_imp.compute_complexity_scores(self.data)
        homophily = GraphPhysics.compute_homophily(self.data)

        self.train_baseline_model(self.model, self.data)

        subgraphs = {}
        alloc_inputs = {'Uniform': None, 'SRAS': ranks, 'Cov': ranks, 'Imp': imp_scores}

        for name, allocator in self.allocators.items():
            scores = alloc_inputs[name]
            if scores is None:
                scores = torch.ones(self.data.num_nodes, device=self.device)
            budgets = allocator.allocate(scores, target_avg_budget=self.target_budget, data=self.data)
            subgraphs[name] = self.samplers[name].sample(self.data, budgets)

        stats = []
        full_energy = GraphPhysics.compute_dirichlet_energy(self.data)
        errors = {}

        for name, sub in subgraphs.items():
            orp = GraphPhysics.compute_orphan_rate(sub, self.data.num_nodes)
            en = GraphPhysics.compute_dirichlet_energy(self.data, sub.edge_index)
            rec_err = GraphPhysics.compute_reconstruction_error(sub, self.data)
            errors[name] = rec_err.cpu()

            self.model.eval()
            out = self.model(sub.x, sub.edge_index)
            acc = (out.argmax(dim=1)[self.data.test_mask] == self.data.y[self.data.test_mask]).float().mean().item()

            stats.append({
                'Method': name,
                'Orphan_Rate': orp,
                'Energy_Ratio': en / full_energy,
                'Accuracy': acc,
            })

        degrees = degree(self.data.edge_index[0], self.data.num_nodes).cpu()
        bucket_df = self._compute_tail_analysis(degrees, subgraphs)

        stats_df = pd.DataFrame(stats)
        error_df = self._prepare_error_df(ranks, degrees, errors)

        output_dir = self.save_results({'stats': stats}, "metrics.json")
        plotter = Plotter(output_dir)
        plotter.plot_stress_dashboard(
            self.args.dataset, ranks.cpu(), degrees, homophily.cpu(),
            stats_df, error_df, bucket_df,
        )
        return {'status': 'success'}

    def _compute_tail_analysis(self, degrees, subgraphs):
        buckets = ['tail (<3)' if d < 3 else 'hub (>10)' if d > 10 else 'mid' for d in degrees.numpy()]
        data = []
        for name, sub in subgraphs.items():
            out = self.model(sub.x, sub.edge_index)
            correct = (out.argmax(dim=1) == self.data.y).cpu().numpy()
            mask = self.data.test_mask.cpu().numpy()

            df = pd.DataFrame({'Bucket': buckets, 'Correct': correct, 'IsTest': mask})
            summary = df[df['IsTest']].groupby('Bucket')['Correct'].mean().reset_index()
            summary['Method'] = name
            data.append(summary)

        return pd.concat(data, ignore_index=True)

    def _prepare_error_df(self, ranks, degrees, errors):
        mask = torch.rand(len(ranks)) < 0.2 if len(ranks) > 5000 else torch.ones(len(ranks), dtype=torch.bool)

        dfs = []
        for name, err in errors.items():
            dfs.append(pd.DataFrame({
                'Rank': ranks[mask].cpu().numpy(),
                'Degree': degrees[mask].numpy(),
                'Error': err[mask].numpy(),
                'Method': name,
            }))

        full = pd.concat(dfs, ignore_index=True)
        try:
            full['Rank_Bin'] = pd.qcut(full['Rank'], 10, labels=False, duplicates='drop')
        except Exception:
            full['Rank_Bin'] = pd.cut(full['Rank'], 10, labels=False)

        max_deg = degrees.max().item()
        full['Degree_Bin'] = pd.cut(
            full['Degree'],
            bins=np.logspace(0, np.log10(max_deg + 1), 10),
            labels=False,
        )
        return full
