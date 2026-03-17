import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from typing import Any

from .base import BaseGNN

class GraphSAGE(BaseGNN):
    """
    GraphSAGE implementation using mean aggregation.
    
    Architecture consists of a configurable number of SAGEConv layers 
    with ReLU activations and dropout for the hidden layers.
    """
    
    def __init__(self,
                 in_features: int,
                 hidden_dim: int,
                 out_features: int,
                 num_layers: int = 2,
                 dropout: float = 0.5,
                 **kwargs: Any):
        super().__init__(in_features, hidden_dim, out_features, num_layers)
        
        self.dropout = dropout
        self.convs = nn.ModuleList()
        
        # Input layer
        self.convs.append(SAGEConv(in_features, hidden_dim))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim))
        
        # Output layer
        self.convs.append(SAGEConv(hidden_dim, out_features))
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass through the GNN stack."""
        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        return self.convs[-1](x, edge_index)
    
    def get_embeddings(self, 
                       x: torch.Tensor, 
                       edge_index: torch.Tensor,
                       layer: int = -1) -> torch.Tensor:
        """Extracts node embeddings from the specified layer index."""
        if layer == -1:
            layer = len(self.convs) - 2
        
        curr_x = x
        for i, conv in enumerate(self.convs[:layer + 1]):
            curr_x = conv(curr_x, edge_index)
            if i < len(self.convs) - 1:
                curr_x = F.relu(curr_x)
        
        return curr_x