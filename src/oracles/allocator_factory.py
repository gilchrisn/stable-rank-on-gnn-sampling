from typing import Dict, Type, Any
from .allocators import (
    BudgetAllocator, 
    ProportionalAllocator, 
    QuantileAllocator, 
    UniformAllocator,
    CoverageAllocator,
    GoldenSRASAllocator
)

class AllocatorFactory:
    """Factory for managing and instantiating BudgetAllocator implementations."""
    
    _registry: Dict[str, Type[BudgetAllocator]] = {
        'proportional': ProportionalAllocator,
        'quantile': QuantileAllocator,
        'uniform': UniformAllocator,
        'coverage': CoverageAllocator,
        'hybrid': CoverageAllocator,
        'golden': GoldenSRASAllocator,
        'sras': GoldenSRASAllocator
    }

    @classmethod
    def register(cls, name: str, allocator_class: Type[BudgetAllocator]) -> None:
        """Registers a custom allocator class to the factory."""
        cls._registry[name.lower()] = allocator_class

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> BudgetAllocator:
        """
        Instantiates an allocator based on the provided name.
        
        Raises:
            ValueError: If the allocator name is not registered.
        """
        target_name = name.lower()
        allocator_cls = cls._registry.get(target_name)
        
        if not allocator_cls:
            available = ", ".join(cls._registry.keys())
            raise ValueError(f"Unknown allocator '{name}'. Available types: {available}")
        
        return allocator_cls(**kwargs)