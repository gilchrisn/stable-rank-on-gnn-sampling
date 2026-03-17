from abc import ABC, abstractmethod
from typing import Any
import torch

class Metric(ABC):
    """
    Abstract base class for evaluation metrics comparing sampled 
    graphs against exact reference graphs.
    """
    
    @abstractmethod
    def compute(self, 
                exact: Any, 
                sampled: Any, 
                **kwargs: Any) -> float:
        """
        Computes the metric value based on reference and sampled data.
        
        Args:
            exact: The reference or ground truth data.
            sampled: The sampled or approximated data.
            **kwargs: Implementation-specific context.
            
        Returns:
            Scalar metric value.
        """
        pass
    
    @property
    def name(self) -> str:
        """Returns the metric implementation name."""
        return self.__class__.__name__
    
    @property
    def higher_is_better(self) -> bool:
        """Indicates if higher metric values correspond to better performance."""
        return True