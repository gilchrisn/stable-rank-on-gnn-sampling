"""Abstract base class for experiments (Template Method pattern)."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple
import torch
import json
import os
from datetime import datetime

from ..config import config
from ..models.base import BaseGNN
from ..training.trainer import GNNTrainer
from torch_geometric.data import Data

class BaseExperiment(ABC):
    def __init__(self, args):
        self.args = args
        self.config = config
        self.results = {}
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.device = config.DEVICE

    @abstractmethod
    def setup(self) -> None:
        """Load data, models, and components."""
        pass

    @abstractmethod
    def run(self) -> Dict[str, Any]:
        """Execute the experiment logic."""
        pass

    def train_baseline_model(self, model: BaseGNN, data: Data) -> Tuple[torch.Tensor, torch.Tensor]:
        """Train on the full graph and return (embeddings, logits)."""
        print("[Experiment] Training reference model...")
        trainer = GNNTrainer(model)
        trainer.fit(data, verbose=True)
        
        model.eval()
        with torch.no_grad():
            data = data.to(self.device)
            emb = model.get_embeddings(data.x, data.edge_index)
            logits = model(data.x, data.edge_index)
        return emb, logits

    def save_results(self, data: Dict[str, Any], filename: str = "results.json"):
        # Helper to serialize tensors
        def default(o):
            if isinstance(o, torch.Tensor): return o.tolist()
            return str(o)

        exp_dir = os.path.join(
            config.RESULTS_DIR, 
            self.__class__.__name__.lower().replace("experiment", ""),
            f"{self.args.dataset}_{self.timestamp}"
        )
        os.makedirs(exp_dir, exist_ok=True)
        
        path = os.path.join(exp_dir, filename)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=default)
        print(f"[Experiment] Results saved to {path}")
        return exp_dir