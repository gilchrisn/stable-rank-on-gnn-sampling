import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import scatter
from typing import Any

from .base import Metric

class MeanAggregationErrorMetric(Metric):
    """
    Measures structural preservation by computing the error between 
    mean feature aggregation on the full graph vs. the sampled subgraph.
    """

    def compute(self, 
                exact: Data, 
                sampled: Data, 
                **kwargs: Any) -> float:
        """
        Calculates the cosine distance between aggregated features.

        Args:
            exact: Reference PyG Data object (full graph).
            sampled: Sampled PyG Data object (subgraph).

        Returns:
            Mean cosine error (1 - cosine_similarity).
        """
        if not isinstance(exact, Data) or not isinstance(sampled, Data):
            raise TypeError("Inputs must be torch_geometric.data.Data objects.")

        x = exact.x
        num_nodes = exact.num_nodes

        # Compare aggregation using ground truth vs sampled structure
        gt_agg = self._compute_mean_agg(exact.edge_index, x, num_nodes)
        sub_agg = self._compute_mean_agg(sampled.edge_index, x, num_nodes)

        similarity = F.cosine_similarity(gt_agg, sub_agg, dim=1)
        return 1.0 - similarity.mean().item()

    def _compute_mean_agg(self, 
                          edge_index: torch.Tensor, 
                          x: torch.Tensor, 
                          num_nodes: int) -> torch.Tensor:
        """Computes mean neighborhood aggregation (D^-1 * A * X)."""
        row, col = edge_index
        
        # Aggregate neighbor features into source nodes
        out = scatter(x[col], row, dim=0, dim_size=num_nodes, reduce='mean')
        
        return out

    @property
    def higher_is_better(self) -> bool:
        return False