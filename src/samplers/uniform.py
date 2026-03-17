import torch
from torch_geometric.data import Data
from typing import Optional, Any

from .base import NeighborhoodSampler
from .sras import SRASSampler

class UniformSampler(NeighborhoodSampler):
    """
    Implements uniform neighborhood sampling by assigning a fixed budget to all nodes.
    """
    
    def __init__(self, budget: int = 10, num_layers: int = 2, **kwargs: Any):
        super().__init__(num_layers, **kwargs)
        self.budget = budget
        # Initialize internal sampler once to avoid overhead during sampling calls
        self._delegate = SRASSampler(num_layers)
    
    def sample(self,
               data: Data,
               budget_vector: torch.Tensor,
               target_nodes: Optional[torch.Tensor] = None) -> Data:
        """
        Samples neighbors using a constant budget, overriding any provided budget_vector.
        """
        num_nodes = data.num_nodes
        device = data.edge_index.device
        
        # Generate constant budget across all nodes
        constant_budget = torch.full(
            (num_nodes,), 
            self.budget, 
            dtype=torch.long, 
            device=device
        )
        
        return self._delegate.sample(data, constant_budget, target_nodes)