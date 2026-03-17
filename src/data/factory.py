from typing import Tuple, Dict, Any, Type
from torch_geometric.data import Data
from .base import BaseGraphLoader
from .loaders import PlanetoidLoader, RedditLoader, WikipediaLoader

class DataLoaderFactory:
    """
    Factory for creating data loaders.
    """
    
    _registry: Dict[str, Type[BaseGraphLoader]] = {
        'cora': PlanetoidLoader,
        'citeseer': PlanetoidLoader,
        'pubmed': PlanetoidLoader,
        'reddit': RedditLoader,
        'chameleon': WikipediaLoader,
        'squirrel': WikipediaLoader,
    }

    @classmethod
    def load_dataset(cls, name: str, root_dir: str) -> Tuple[Data, Dict[str, Any]]:
        """
        Load a dataset by name.
        
        Args:
            name: Dataset name (case insensitive)
            root_dir: Directory to save/load data
            
        Returns:
            Tuple (Data object, Metadata dict)
        """
        key = name.lower()
        if key not in cls._registry:
            raise ValueError(f"Dataset '{name}' not supported. Available: {list(cls._registry.keys())}")
        
        loader_class = cls._registry[key]
        loader = loader_class()
        return loader.load(name, root_dir)