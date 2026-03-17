import os
import yaml
import torch
import logging
from typing import Dict, Any, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class DatasetConfig:
    """Configuration for dataset metadata and paths."""
    name: str
    path: str
    num_features: int = 0
    num_classes: int = 0
    
    def __post_init__(self):
        if not os.path.exists(self.path):
            logger.warning(f"Dataset path not found: {self.path}")

class Config:
    """Singleton configuration manager for system settings and hyperparameters."""
    
    _instance: Optional['Config'] = None
    _initialized: bool = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if Config._initialized:
            return
        
        # System
        self.DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.SEED = 42
        
        # Paths
        self.PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.DATA_DIR = os.path.join(self.PROJECT_ROOT, "datasets")
        self.OUTPUT_DIR = os.path.join(self.PROJECT_ROOT, "outputs")
        self.MODEL_DIR = os.path.join(self.OUTPUT_DIR, "models")
        self.RESULTS_DIR = os.path.join(self.OUTPUT_DIR, "results")
        
        # Hyperparameters
        self.HIDDEN_DIM = 64
        self.LEARNING_RATE = 0.001
        self.WEIGHT_DECAY = 5e-4
        self.EPOCHS = 200
        self.PATIENCE = 20
        
        # Sampling & Oracle
        self.DEFAULT_BUDGET = 10
        self.NUM_LAYERS = 2
        self.STABLE_RANK_METHOD = 'svd'
        self.MIN_BUDGET = 1
        self.MAX_BUDGET = 50
        
        # Evaluation
        self.COMPUTE_FIDELITY = True
        self.COMPUTE_AGREEMENT = True
        self.COMPUTE_DENSITY = True
        
        # Registry
        self.DATASETS: Dict[str, DatasetConfig] = {
            'Cora': DatasetConfig('Cora', os.path.join(self.DATA_DIR, 'Cora')),
            'CiteSeer': DatasetConfig('CiteSeer', os.path.join(self.DATA_DIR, 'CiteSeer')),
            'PubMed': DatasetConfig('PubMed', os.path.join(self.DATA_DIR, 'PubMed')),
        }
        
        self._ensure_directories()
        Config._initialized = True
    
    def _ensure_directories(self) -> None:
        """Initializes workspace filesystem."""
        dirs = [self.DATA_DIR, self.OUTPUT_DIR, self.MODEL_DIR, self.RESULTS_DIR]
        for d in dirs:
            os.makedirs(d, exist_ok=True)
    
    def load_from_file(self, config_path: str) -> None:
        """Updates configuration from a YAML source."""
        if not os.path.exists(config_path):
            logger.error(f"Config file not found: {config_path}")
            return
        
        with open(config_path, 'r') as f:
            data = yaml.safe_load(f) or {}
            
        for k, v in data.items():
            if hasattr(self, k):
                setattr(self, k, v)
    
    def update_from_args(self, args: Any) -> None:
        """Overwrites settings from a parsed argparse Namespace."""
        if hasattr(args, 'device') and args.device != 'auto':
            self.DEVICE = torch.device(args.device)
        
        if hasattr(args, 'seed'):
            self.SEED = args.seed
            torch.manual_seed(self.SEED)
        
        if hasattr(args, 'output_dir'):
            self.OUTPUT_DIR = args.output_dir
            self._ensure_directories()
    
    def get_dataset_config(self, name: str) -> DatasetConfig:
        """Retrieves config for a specific dataset identifier."""
        if name not in self.DATASETS:
            raise KeyError(f"Dataset '{name}' not found. Registered: {list(self.DATASETS.keys())}")
        return self.DATASETS[name]
    
    def __repr__(self) -> str:
        return f"Config(device={self.DEVICE}, seed={self.SEED}, datasets={list(self.DATASETS.keys())})"

# Global instance
config = Config()