import torch
import torch.nn.functional as F
from typing import Optional, Any
from .base import Metric

class CosineFidelityMetric(Metric):
    """
    Computes the cosine similarity between node embeddings generated from 
    exact and sampled graphs to measure representation preservation.
    """
    
    def compute(self,
                exact: torch.Tensor,
                sampled: torch.Tensor,
                mask: Optional[torch.Tensor] = None,
                **kwargs: Any) -> float:
        """
        Calculates the average cosine similarity between two embedding tensors.
        
        Args:
            exact: Reference embeddings of shape [num_nodes, embed_dim].
            sampled: Sampled embeddings of shape [num_nodes, embed_dim].
            mask: Optional boolean tensor to filter evaluation nodes.
        """
        # dim=1 ensures similarity is computed per-node
        similarity = F.cosine_similarity(exact, sampled, dim=1)
        
        if mask is not None:
            return similarity[mask].mean().item()
            
        return similarity.mean().item()
    
    @property
    def higher_is_better(self) -> bool:
        return True