import torch
from torch_geometric.data import Data
from torch_geometric.utils import degree
from typing import Optional, Any

from .base import BudgetOracle

class StableRankOracle(BudgetOracle):
    """Computes stable rank sr(A) = ||A||_F^2 / ||A||_2^2 on neighborhood feature matrices."""

    def __init__(self, top_k_hubs: Optional[int] = None, **kwargs: Any):
        super().__init__(**kwargs)
        self.top_k_hubs = top_k_hubs

    def compute_complexity_scores(self, data: Data, layer_idx: int = 0) -> torch.Tensor:
        num_nodes = data.num_nodes
        features = data.x
        row, col = data.edge_index

        scores = torch.ones(num_nodes, dtype=torch.float, device=features.device)

        if self.top_k_hubs and self.top_k_hubs < num_nodes:
            deg = degree(row, num_nodes=num_nodes)
            _, hub_indices = torch.topk(deg, self.top_k_hubs)
            nodes_to_compute = hub_indices.tolist()
        else:
            nodes_to_compute = range(num_nodes)

        for node_idx in nodes_to_compute:
            neighbors = col[row == node_idx]
            if len(neighbors) < 2:
                continue
            scores[node_idx] = self._stable_rank(features[neighbors])

        return scores

    def _stable_rank(self, matrix: torch.Tensor) -> float:
        """sr(A) = ||A - mean(A)||_F^2 / sigma_1^2."""
        A = matrix - matrix.mean(dim=0, keepdim=True)
        try:
            _, S, _ = torch.linalg.svd(A, full_matrices=False)
            if S[0] ** 2 > 1e-9:
                return ((S ** 2).sum() / S[0] ** 2).item()
        except RuntimeError:
            pass
        return 1.0