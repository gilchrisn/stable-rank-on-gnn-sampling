"""Baseline and iso-compute benchmark experiments."""

from .base import BaseExperiment
from ..data.factory import DataLoaderFactory
from ..oracles.factory import OracleFactory
from ..oracles.allocator_factory import AllocatorFactory
from ..samplers.factory import SamplerFactory
from ..models.factory import ModelFactory
from ..metrics.registry import MetricRegistry
import torch


class BaselineExperiment(BaseExperiment):
    """SRAS vs Uniform at a fixed average neighbor budget."""

    def setup(self):
        print(f"[Baseline] Setting up {self.args.dataset}...")
        self.data, self.metadata = DataLoaderFactory.load_dataset(self.args.dataset, self.config.DATA_DIR)
        self.model = ModelFactory.create(
            self.args.model,
            in_features=self.metadata['num_features'],
            out_features=self.metadata['num_classes'],
        )
        self.oracle = OracleFactory.create(self.args.oracle)
        self.sampler = SamplerFactory.create('sras')
        self.metrics = MetricRegistry.get_metrics(['fidelity', 'agreement'])

        self.allocator_name = getattr(self.args, 'allocator', 'proportional')
        self.sras_alloc = AllocatorFactory.create(self.allocator_name)
        self.uni_alloc = AllocatorFactory.create('uniform')

    def run(self):
        exact_emb, exact_logits = self.train_baseline_model(self.model, self.data)
        scores = self.oracle.compute_complexity_scores(self.data)
        target_k = self.args.budget

        results = {'dataset': self.args.dataset, 'budget': target_k, 'methods': {}}

        for name, alloc, score_vec in [
            ('Uniform', self.uni_alloc, None),
            (f'SRAS-{self.allocator_name}', self.sras_alloc, scores),
        ]:
            if score_vec is None:
                score_vec = torch.ones(self.data.num_nodes)

            budgets = alloc.allocate(score_vec, target_avg_budget=target_k, data=self.data)
            sub = self.sampler.sample(self.data, budgets).to(self.device)

            self.model.eval()
            with torch.no_grad():
                approx_emb = self.model.get_embeddings(sub.x, sub.edge_index)
                approx_logits = self.model(sub.x, sub.edge_index)

            met_vals = {}
            for m in self.metrics:
                target = exact_emb if 'fidelity' in m.name.lower() else exact_logits
                approx = approx_emb if 'fidelity' in m.name.lower() else approx_logits
                met_vals[m.name] = m.compute(target, approx)

            pred = approx_logits[self.data.test_mask].argmax(dim=1)
            acc = (pred == self.data.y[self.data.test_mask].to(self.device)).float().mean().item()
            met_vals['accuracy'] = acc

            results['methods'][name] = met_vals
            print(f"[{name}] Acc: {acc:.4f} | Fid: {met_vals.get('CosineFidelityMetric', 0):.4f}")

        return results


class IsoComputeExperiment(BaseExperiment):
    """Comparison fixing total edge budget across methods."""

    def setup(self):
        self.data, self.metadata = DataLoaderFactory.load_dataset(self.args.dataset, self.config.DATA_DIR)
        self.model = ModelFactory.create(
            self.args.model,
            in_features=self.metadata['num_features'],
            out_features=self.metadata['num_classes'],
        )
        self.oracle = OracleFactory.create('stable_rank')
        self.sampler = SamplerFactory.create('sras')
        self.metrics = MetricRegistry.get_metrics(['fidelity'])
        self.allocator = AllocatorFactory.create('proportional', min_budget=1, max_budget=1000)

    def run(self):
        exact_emb, _ = self.train_baseline_model(self.model, self.data)

        total_edges = self.args.total_budget
        target_avg = total_edges / self.data.num_nodes
        scores_sras = self.oracle.compute_complexity_scores(self.data)
        scores_uni = torch.ones(self.data.num_nodes)

        results = {'target_total': total_edges, 'methods': {}}

        for name, scores in [('Uniform', scores_uni), ('SRAS', scores_sras)]:
            budgets = self.allocator.allocate(scores, target_avg_budget=target_avg)
            sub = self.sampler.sample(self.data, budgets).to(self.device)

            self.model.eval()
            with torch.no_grad():
                approx_emb = self.model.get_embeddings(sub.x, sub.edge_index)

            val = self.metrics[0].compute(exact_emb, approx_emb)
            results['methods'][name] = {'fidelity': val, 'edges': sub.edge_index.size(1)}
            print(f"[{name}] Fidelity: {val:.4f} | Edges: {sub.edge_index.size(1)}")

        return results
