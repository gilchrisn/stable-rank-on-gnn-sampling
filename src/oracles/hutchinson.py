import torch
from torch_geometric.data import Data
from torch_geometric.utils import degree, add_self_loops, remove_self_loops
from typing import Optional, Any

from .base import BudgetOracle

class HutchinsonOracle(BudgetOracle):
    """
    Estimates node complexity using randomized stable rank approximation.
    """
    
    def __init__(self, 
                 num_samples: int = 20,
                 power_iterations: int = 5,
                 top_k_hubs: Optional[int] = None,
                 include_self_loops: bool = True,
                 **kwargs: Any):
        super().__init__(**kwargs)
        self.num_samples = num_samples
        self.power_iterations = power_iterations
        self.top_k_hubs = top_k_hubs
        self.include_self_loops = include_self_loops
    
    def compute_complexity_scores(self, 
                                  data: Data,
                                  layer_idx: int = 0) -> torch.Tensor:
        num_nodes = data.num_nodes
        features = data.x
        device = features.device
        edge_index = data.edge_index
        
        if self.include_self_loops:
            edge_index, _ = remove_self_loops(edge_index)
            edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
            
        row, col = edge_index
        scores = torch.ones(num_nodes, dtype=torch.float, device=device)
        
        # Determine target nodes for computation
        if self.top_k_hubs and self.top_k_hubs < num_nodes:
            degrees = degree(row, num_nodes=num_nodes)
            _, hub_indices = torch.topk(degrees, self.top_k_hubs)
            compute_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
            compute_mask[hub_indices] = True
        else:
            compute_mask = torch.ones(num_nodes, dtype=torch.bool, device=device)
        
        for node_idx in range(num_nodes):
            if not compute_mask[node_idx]:
                continue
            
            neighbors = col[row == node_idx]
            if len(neighbors) < 2:
                continue
            
            # Neighborhood feature matrix A centered around the mean
            A = features[neighbors]
            A_centered = A - A.mean(dim=0, keepdim=True)
            
            # Stable Rank = ||A||_F^2 / ||A||_2^2
            frobenius_sq = (A_centered ** 2).sum()
            spectral_sq = self._power_iteration(A_centered)
            
            if spectral_sq > 1e-6:
                scores[node_idx] = frobenius_sq / spectral_sq
            
        return scores
    
    def _power_iteration(self, matrix: torch.Tensor) -> float:
        """Estimates the squared spectral norm of a matrix."""
        d = matrix.size(1)
        v = torch.randn(d, device=matrix.device)
        v = v / (v.norm() + 1e-8)
        
        for _ in range(self.power_iterations):
            # v = A^T (A v)
            mv = matrix @ v
            v = (matrix.T @ mv)
            v = v / (v.norm() + 1e-8)
        
        spectral_sq = (matrix @ v).pow(2).sum()
        return spectral_sq.item()