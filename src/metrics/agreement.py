import torch
from typing import Optional, Any
from .base import Metric

class PredictionAgreementMetric(Metric):
    """
    Computes the classification consistency between exact and sampled graph predictions.
    """
    
    def compute(self,
                exact: torch.Tensor,
                sampled: torch.Tensor,
                mask: Optional[torch.Tensor] = None,
                **kwargs: Any) -> float:
        """
        Calculates the ratio of identical predictions between two sets of logits.
        
        Args:
            exact: Reference logits of shape [num_nodes, num_classes].
            sampled: Comparison logits of shape [num_nodes, num_classes].
            mask: Optional boolean tensor to filter evaluation nodes.
        """
        pred_exact = exact.argmax(dim=1)
        pred_sampled = sampled.argmax(dim=1)
        
        agreement = (pred_exact == pred_sampled).float()
        
        if mask is not None:
            return agreement[mask].mean().item()
            
        return agreement.mean().item()
    
    @property
    def higher_is_better(self) -> bool:
        return True