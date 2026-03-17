import torch
from torch_geometric.data import Data
from torch_geometric.utils import degree
from typing import Optional, Any

from .base import NeighborhoodSampler

class ImportanceSampler(NeighborhoodSampler):
    """
    Neighborhood sampler that implements vectorized weighted reservoir sampling
    using Efraimidis-Spirakis scores.
    """
    
    def sample(self,
               data: Data,
               budget_vector: torch.Tensor,
               target_nodes: Optional[torch.Tensor] = None) -> Data:
        edge_index = data.edge_index
        num_nodes = data.num_nodes
        device = edge_index.device
        row, col = edge_index
        
        # Calculate weights based on destination node degree
        deg = degree(row, num_nodes, dtype=torch.float)
        weights = deg[col].clamp(min=1.0)
        
        # Efraimidis-Spirakis weighted sampling: score = log(u) / weight
        u = torch.rand(edge_index.size(1), device=device).clamp(min=1e-6)
        scores = torch.log(u) / weights
        
        # Sort by source node (stable) and weighted scores (descending)
        perm = torch.argsort(scores, descending=True)
        row_sorted, col_sorted = row[perm], col[perm]
        
        perm_row = torch.argsort(row_sorted, stable=True)
        row_final, col_final = row_sorted[perm_row], col_sorted[perm_row]
        
        # Calculate local ranks within each node's neighborhood
        deg_real = degree(row_final, num_nodes=num_nodes, dtype=torch.long)
        ptr = torch.cat([torch.zeros(1, dtype=torch.long, device=device), deg_real.cumsum(0)])
        
        local_ranks = torch.arange(edge_index.size(1), device=device) - ptr[row_final]
        
        # Filter based on node-wise budget
        if budget_vector.device != device:
            budget_vector = budget_vector.to(device)
            
        mask = local_ranks < budget_vector[row_final]
        new_edge_index = torch.stack([row_final[mask], col_final[mask]])
        
        # Construct output Data object
        sampled_data = Data(
            x=data.x,
            edge_index=new_edge_index,
            y=data.y,
            num_nodes=num_nodes
        )
        
        # Transfer common PyG graph metadata
        for key in ['train_mask', 'val_mask', 'test_mask']:
            if hasattr(data, key):
                setattr(sampled_data, key, getattr(data, key))
                
        return sampled_data