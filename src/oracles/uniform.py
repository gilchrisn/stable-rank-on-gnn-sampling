import torch
from torch_geometric.data import Data
from typing import Any

from .base import BudgetOracle

class UniformOracle(BudgetOracle):
    """Oracle that assigns a uniform complexity score to all nodes."""
    
    def __init__(self, default_score: float = 1.0, **kwargs: Any):
        super().__init__(**kwargs)
        self.default_score = default_score
    
    def compute_complexity_scores(self, 
                                  data: Data, 
                                  layer_idx: int = 0) -> torch.Tensor:
        """
        Returns a constant complexity score for every node in the graph.
        """
        return torch.full((data.num_nodes,), 
                          self.default_score, 
                          dtype=torch.float, 
                          device=data.x.device)