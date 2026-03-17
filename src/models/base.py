from abc import ABC, abstractmethod
import torch
import torch.nn as nn

class BaseGNN(nn.Module, ABC):
    """
    Abstract base class for GNN architectures.
    
    Provides a unified interface for forward passes and intermediate 
    embedding extraction across different GNN implementations.
    """
    
    def __init__(self, 
                 in_features: int,
                 hidden_dim: int,
                 out_features: int,
                 num_layers: int = 2):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.out_features = out_features
        self.num_layers = num_layers
    
    @abstractmethod
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Performs the forward pass.
        
        Returns:
            torch.Tensor: Node logits of shape [num_nodes, out_features].
        """
        pass
    
    @abstractmethod
    def get_embeddings(self, 
                       x: torch.Tensor, 
                       edge_index: torch.Tensor,
                       layer: int = -1) -> torch.Tensor:
        """
        Extracts intermediate layer representations.

        Args:
            layer: Index of the layer to extract. Defaults to -1 (final hidden layer).
        """
        pass
    
    @property
    def name(self) -> str:
        return self.__class__.__name__