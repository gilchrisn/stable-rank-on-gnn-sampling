from typing import Dict, Type, List, Any
from .base import BudgetOracle
from .stable_rank import StableRankOracle
from .hutchinson import HutchinsonOracle
from .importance import ImportanceOracle

class OracleFactory:
    """Factory for managing and instantiating BudgetOracle implementations."""
    
    _registry: Dict[str, Type[BudgetOracle]] = {
        'stable_rank': StableRankOracle,
        'svd': StableRankOracle,
        'hutchinson': HutchinsonOracle,
        'randomized': HutchinsonOracle,
        'importance': ImportanceOracle,
    }
    
    @classmethod
    def register(cls, name: str, oracle_class: Type[BudgetOracle]) -> None:
        """Registers a new oracle type to the factory."""
        if not issubclass(oracle_class, BudgetOracle):
            raise TypeError(f"Class {oracle_class} must inherit from BudgetOracle")
        
        cls._registry[name.lower()] = oracle_class
    
    @classmethod
    def create(cls, name: str, **kwargs: Any) -> BudgetOracle:
        """
        Instantiates an oracle by name with provided configuration.
        
        Raises:
            ValueError: If the oracle name is not in the registry.
        """
        lookup_name = name.lower()
        oracle_cls = cls._registry.get(lookup_name)
        
        if not oracle_cls:
            available = ', '.join(cls._registry.keys())
            raise ValueError(
                f"Unknown oracle '{name}'. Available: {available}"
            )
        
        return oracle_cls(**kwargs)
    
    @classmethod
    def list_oracles(cls) -> List[str]:
        """Returns a list of all registered oracle identifiers."""
        return list(cls._registry.keys())