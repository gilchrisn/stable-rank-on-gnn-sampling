"""Graph-level metrics: homophily, Dirichlet energy, orphan rate, reconstruction error."""

import torch
import torch.nn.functional as F
from torch_geometric.utils import degree
from torch_geometric.data import Data
from typing import Dict, Any

class GraphPhysics:
    """Static utilities for graph geometry and topology metrics."""

    @staticmethod
    def compute_homophily(data: Data) -> torch.Tensor:
        """Per-node feature homophily: mean cosine similarity with neighbors."""
        row, col = data.edge_index
        x_norm = F.normalize(data.x, p=2, dim=1)
        edge_sim = (x_norm[row] * x_norm[col]).sum(dim=1)
        
        deg = degree(row, data.num_nodes, dtype=torch.float).clamp(min=1)
        homophily = torch.zeros(data.num_nodes, device=data.x.device)
        homophily.index_add_(0, row, edge_sim)
        return homophily / deg

    @staticmethod
    def compute_dirichlet_energy(data: Data, edge_index: torch.Tensor = None) -> float:
        """Dirichlet energy x^T L x under the normalized Laplacian (lower = smoother)."""
        if edge_index is None: 
            edge_index = data.edge_index
        
        row, col = edge_index
        deg = degree(row, data.num_nodes, dtype=torch.float)
        
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        x_norm = data.x * deg_inv_sqrt.view(-1, 1)
        
        src, dst = x_norm[row], x_norm[col]
        dist = (src - dst).pow(2).sum(dim=1)
        return dist.sum().item()

    @staticmethod
    def compute_orphan_rate(subgraph: Data, num_full_nodes: int) -> float:
        """Returns % of nodes that became isolated (degree 0)."""
        if subgraph.edge_index.numel() == 0: 
            return 100.0
        connected_nodes = torch.unique(subgraph.edge_index.flatten())
        num_connected = connected_nodes.size(0)
        return 100 * (1.0 - (num_connected / num_full_nodes))

    @staticmethod
    def compute_reconstruction_error(subgraph: Data, full_data: Data) -> torch.Tensor:
        """Computes || Agg(Sub) - Agg(Full) ||_2 per node."""
        def get_agg(edges, x, num_nodes):
            row, col = edges
            out = torch.zeros_like(x)
            out.index_add_(0, row, x[col])
            deg = torch.bincount(row, minlength=num_nodes).clamp(min=1).float().unsqueeze(1)
            return out / deg

        gt_agg = get_agg(full_data.edge_index, full_data.x, full_data.num_nodes)
        sub_agg = get_agg(subgraph.edge_index, full_data.x, full_data.num_nodes)

        return 1.0 - F.cosine_similarity(gt_agg, sub_agg, dim=1)