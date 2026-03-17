from typing import Dict, Type, Any
from .base import NeighborhoodSampler
from .sras import SRASSampler
from .uniform import UniformSampler
from .importance import ImportanceSampler

class SamplerFactory:
    """Factory for managing and instantiating NeighborhoodSampler implementations."""
    
    _registry: Dict[str, Type[NeighborhoodSampler]] = {
        'sras': SRASSampler,
        'uniform': UniformSampler,
        'importance': ImportanceSampler,
        'weighted': ImportanceSampler
    }
    
    @classmethod
    def register(cls, name: str, sampler_class: Type[NeighborhoodSampler]) -> None:
        """Registers a custom sampler strategy into the factory."""
        cls._registry[name.lower()] = sampler_class
        
    @classmethod
    def create(cls, name: str, **kwargs: Any) -> NeighborhoodSampler:
        """
        Instantiates a sampler by name.
        
        Raises:
            ValueError: If the sampler name is not registered.
        """
        target_name = name.lower()
        sampler_cls = cls._registry.get(target_name)
        
        if not sampler_cls:
            available = ", ".join(cls._registry.keys())
            raise ValueError(f"Unknown sampler '{name}'. Available: {available}")
            
        return sampler_cls(**kwargs)