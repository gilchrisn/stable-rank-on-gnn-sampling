import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from typing import Any

from .base import BaseGNN

class GAT(BaseGNN):
    """
    Graph Attention Network (GAT) implementation following the BaseGNN interface.
    
    Architecture:
        Multi-head attention layers with ELU activation and dropout, 
        followed by a single-head output layer for node classification.
    """

    def __init__(self,
                 in_features: int,
                 hidden_dim: int,
                 out_features: int,
                 num_layers: int = 2,
                 heads: int = 8,
                 dropout: float = 0.6,
                 **kwargs: Any):
        super().__init__(in_features, hidden_dim, out_features, num_layers)
        
        self.dropout = dropout
        self.convs = nn.ModuleList()
        
        # Initial layer: Input -> Hidden (concatenated heads)
        self.convs.append(
            GATConv(in_features, hidden_dim, heads=heads, dropout=dropout)
        )
        
        # Intermediate layers
        for _ in range(num_layers - 2):
            self.convs.append(
                GATConv(hidden_dim * heads, hidden_dim, heads=heads, dropout=dropout)
            )
        
        # Output layer: Hidden -> Classes (averaged heads)
        self.convs.append(
            GATConv(hidden_dim * heads, out_features, heads=1, concat=False, dropout=dropout)
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Performs forward pass with dropout and ELU activation."""
        for conv in self.convs[:-1]:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.elu(conv(x, edge_index))
        
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.convs[-1](x, edge_index)

    def get_embeddings(self, 
                       x: torch.Tensor, 
                       edge_index: torch.Tensor, 
                       layer: int = -1) -> torch.Tensor:
        """Extracts node embeddings at a specific layer."""
        if layer == -1:
            layer = len(self.convs) - 2
            
        curr_x = x
        for i, conv in enumerate(self.convs[:layer + 1]):
            if i > 0:
                curr_x = F.dropout(curr_x, p=self.dropout, training=self.training)
            
            curr_x = conv(curr_x, edge_index)
            
            if i < len(self.convs) - 1:
                curr_x = F.elu(curr_x)
                
        return curr_x