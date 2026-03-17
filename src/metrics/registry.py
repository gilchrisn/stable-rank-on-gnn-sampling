from typing import Dict, Type, List, Any
from .base import Metric
from .fidelity import CosineFidelityMetric
from .agreement import PredictionAgreementMetric

class MetricRegistry:
    """Registry for managing and instantiating evaluation metrics."""
    
    _registry: Dict[str, Type[Metric]] = {
        'fidelity': CosineFidelityMetric,
        'cosine': CosineFidelityMetric,
        'agreement': PredictionAgreementMetric,
        'prediction': PredictionAgreementMetric,
    }
    
    @classmethod
    def register(cls, name: str, metric_class: Type[Metric]) -> None:
        """Adds a custom metric to the registry."""
        if not issubclass(metric_class, Metric):
            raise TypeError(f"Class {metric_class} must inherit from Metric")
        
        cls._registry[name.lower()] = metric_class
    
    @classmethod
    def create(cls, name: str) -> Metric:
        """
        Instantiates a metric by name.
        
        Raises:
            ValueError: If the metric name is not registered.
        """
        lookup_name = name.lower()
        metric_cls = cls._registry.get(lookup_name)
        
        if not metric_cls:
            available = ', '.join(cls._registry.keys())
            raise ValueError(f"Unknown metric '{name}'. Available: {available}")
        
        return metric_cls()
    
    @classmethod
    def get_metrics(cls, names: List[str]) -> List[Metric]:
        """Returns a list of instantiated metrics based on the provided names."""
        return [cls.create(name) for name in names]