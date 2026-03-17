import torch
from torch_geometric.data import Data
from torch_geometric.utils import degree
from typing import Optional, Any

from .base import NeighborhoodSampler

class SRASSampler(NeighborhoodSampler):
    """
    Stable-Rank Adaptive Sampler (SRAS).
    
    Implements a vectorized sort-and-rank strategy to sample neighborhoods 
    in parallel based on node-specific budget constraints.
    """
    
    def __init__(self, num_layers: int = 2, **kwargs: Any):
        super().__init__(num_layers, **kwargs)
    
    def sample(self,
               data: Data,
               budget_vector: torch.Tensor,
               target_nodes: Optional[torch.Tensor] = None) -> Data:
        edge_index = data.edge_index
        num_edges = edge_index.size(1)
        num_nodes = data.num_nodes
        device = edge_index.device
        
        if budget_vector.device != device:
            budget_vector = budget_vector.to(device)
        
        row, col = edge_index
        
        # 1. Randomized Shuffle
        # Perform global shuffle followed by stable sort to group neighbors randomly by source
        perm_random = torch.argsort(torch.rand(num_edges, device=device))
        row, col = row[perm_random], col[perm_random]
        
        perm_row = torch.argsort(row, stable=True)
        row, col = row[perm_row], col[perm_row]
        
        # 2. Local Ranking
        # Generate CSR-style pointers to compute ranks within each neighborhood
        deg = degree(row, num_nodes=num_nodes, dtype=torch.long)
        ptr = torch.zeros(num_nodes + 1, dtype=torch.long, device=device)
        torch.cumsum(deg, dim=0, out=ptr[1:])
        
        local_ranks = torch.arange(num_edges, device=device) - ptr[row]
        
        # 3. Budget Filtering
        mask = local_ranks < budget_vector[row]
        new_edge_index = torch.stack([row[mask], col[mask]])
        
        # 4. Data Reconstruction
        sampled_data = Data(
            x=data.x,
            edge_index=new_edge_index,
            y=data.y,
            num_nodes=num_nodes
        )
        
        # Transfer PyG metadata masks
        for key in ['train_mask', 'val_mask', 'test_mask']:
            if hasattr(data, key):
                setattr(sampled_data, key, getattr(data, key))
                
        return sampled_data