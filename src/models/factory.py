from typing import Type, Dict, Any
from .base import BaseGNN
from .gcn import GCN
from .sage import GraphSAGE
from .gat import GAT

class ModelFactory:
    """Registry and factory for GNN model instantiation."""
    
    _registry: Dict[str, Type[BaseGNN]] = {
        'GCN': GCN,
        'SAGE': GraphSAGE,
        'GRAPHSAGE': GraphSAGE,
        'GAT': GAT,
    }
    
    @classmethod
    def register(cls, name: str, model_class: Type[BaseGNN]) -> None:
        """Registers a custom model class to the factory."""
        if not issubclass(model_class, BaseGNN):
            raise TypeError(f"Class {model_class} must inherit from BaseGNN")
        
        cls._registry[name.upper()] = model_class
    
    @classmethod
    def create(cls,
               name: str,
               in_features: int,
               out_features: int,
               hidden_dim: int = 64,
               num_layers: int = 2,
               **kwargs: Any) -> BaseGNN:
        """
        Instantiates a model from the registry.
        
        Raises:
            ValueError: If the model name is not found in the registry.
        """
        lookup_name = name.upper()
        model_cls = cls._registry.get(lookup_name)
        
        if not model_cls:
            available = ', '.join(cls._registry.keys())
            raise ValueError(f"Unknown model '{name}'. Available: {available}")
        
        return model_cls(
            in_features=in_features,
            hidden_dim=hidden_dim,
            out_features=out_features,
            num_layers=num_layers,
            **kwargs
        )