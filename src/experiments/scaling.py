"""Budget sensitivity and depth scaling experiments."""

from .base import BaseExperiment
from ..data.factory import DataLoaderFactory
from ..oracles.factory import OracleFactory
from ..oracles.allocator_factory import AllocatorFactory
from ..samplers.factory import SamplerFactory
from ..models.factory import ModelFactory
from ..metrics.registry import MetricRegistry
import torch
import torch.nn.functional as F
from torch.optim import Adam


class ScalingExperiment(BaseExperiment):
    """Budget sensitivity and depth scaling in a single experiment class."""

    def setup(self):
        self.data, self.metadata = DataLoaderFactory.load_dataset(self.args.dataset, self.config.DATA_DIR)
        self.data = self.data.to(self.device)
        self.metrics = MetricRegistry.get_metrics(['fidelity'])

        self.oracle_sras = OracleFactory.create('hutchinson')
        self.scores_sras = self.oracle_sras.compute_complexity_scores(self.data)
        self.scores_uni = torch.ones(self.data.num_nodes, device=self.device)

    def run(self):
        mode = getattr(self.args, 'mode', 'budget')
        if mode == 'budget':
            return self.run_budget_sensitivity()
        elif mode == 'depth':
            return self.run_depth_scaling()
        else:
            raise ValueError(f"Unknown scaling mode: {mode}")

    def run_budget_sensitivity(self):
        print("[Scaling] Budget sensitivity...")
        self.model = ModelFactory.create(
            'GCN',
            in_features=self.metadata['num_features'],
            out_features=self.metadata['num_classes'],
        )
        exact_emb, _ = self.train_baseline_model(self.model, self.data)

        allocator = AllocatorFactory.create('proportional')
        sampler = SamplerFactory.create('sras')
        results = []

        for k in [5, 10, 20, 50]:
            b_vec = allocator.allocate(self.scores_sras, target_avg_budget=k, data=self.data)
            sub = sampler.sample(self.data, b_vec).to(self.device)

            with torch.no_grad():
                approx = self.model.get_embeddings(sub.x, sub.edge_index)

            fid = self.metrics[0].compute(exact_emb, approx)
            results.append({'budget': k, 'fidelity': fid})
            print(f"  k={k}: fidelity {fid:.4f}")

        return {'experiment': 'sensitivity', 'results': results}

    def run_depth_scaling(self):
        print("[Scaling] Depth scaling...")
        allocator = AllocatorFactory.create('proportional')
        b_vec = allocator.allocate(self.scores_sras, target_avg_budget=10, data=self.data)
        sampler = SamplerFactory.create('sras')
        results = []

        for d in [2, 4, 8, 16]:
            print(f"  depth {d}...")
            model = ModelFactory.create(
                'GCN',
                in_features=self.metadata['num_features'],
                out_features=self.metadata['num_classes'],
                num_layers=d,
            ).to(self.device)

            optimizer = Adam(model.parameters(), lr=0.01)
            for _ in range(50):
                model.train()
                optimizer.zero_grad()
                sub = sampler.sample(self.data, b_vec).to(self.device)
                out = model(sub.x, sub.edge_index)
                F.cross_entropy(out[self.data.train_mask], self.data.y[self.data.train_mask]).backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                out = model(self.data.x, self.data.edge_index)
            acc = (out[self.data.test_mask].argmax(dim=1) == self.data.y[self.data.test_mask]).float().mean().item()
            results.append({'depth': d, 'accuracy': acc})
            print(f"    acc: {acc:.4f}")

        return {'experiment': 'depth', 'results': results}
