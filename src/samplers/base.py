from abc import ABC, abstractmethod
from typing import Optional, Any
import torch
from torch_geometric.data import Data

class NeighborhoodSampler(ABC):
    """
    Abstract base class for graph neighborhood sampling strategies.
    
    Implementations should select a subset of edges based on node-wise 
    budget constraints while preserving graph metadata.
    """
    
    def __init__(self, num_layers: int = 2, **kwargs: Any):
        """
        Initializes the sampler.

        Args:
            num_layers: Number of GNN layers for multi-hop sampling.
        """
        self.num_layers = num_layers
        self.config = kwargs

    @abstractmethod
    def sample(self,
               data: Data,
               budget_vector: torch.Tensor,
               target_nodes: Optional[torch.Tensor] = None) -> Data:
        """
        Samples a subgraph according to the provided budget vector.
        
        Args:
            data: The input PyG Data object.
            budget_vector: Integer tensor [num_nodes] specifying budget k_v per node.
            target_nodes: Optional mask or indices of nodes to sample from.
            
        Returns:
            A PyG Data object containing the sampled subgraph.
        """
        pass
    
    @property
    def name(self) -> str:
        """Returns the class name of the sampler."""
        return self.__class__.__name__