import torch
from torch_geometric.data import Data
from torch_geometric.utils import degree
from typing import Any

from .base import BudgetOracle

class ImportanceOracle(BudgetOracle):
    """Estimates node complexity based on topological importance (degree)."""
    
    def compute_complexity_scores(self, 
                                  data: Data, 
                                  layer_idx: int = 0, 
                                  **kwargs: Any) -> torch.Tensor:
        """
        Computes degree-based importance scores for all nodes.
        
        Returns:
            A float tensor of degrees, clamped to a minimum of 1.0.
        """
        num_nodes = data.num_nodes
        row, _ = data.edge_index
        
        # Clamp at 1.0 to prevent zero-score assignments for isolated nodes
        return degree(row, num_nodes, dtype=torch.float).clamp(min=1.0)