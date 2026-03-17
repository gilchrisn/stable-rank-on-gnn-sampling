import logging
from typing import Dict, Any, Tuple

import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.data import Data

from .callbacks import EarlyStopping
from ..config import config

logger = logging.getLogger(__name__)

class GNNTrainer:
    """Engine for training and evaluating GNN models on homogeneous graphs."""

    def __init__(self, model: torch.nn.Module):
        self.device = config.DEVICE
        self.model = model.to(self.device)
        
        self.epochs = config.EPOCHS
        self.optimizer = Adam(
            self.model.parameters(), 
            lr=config.LEARNING_RATE, 
            weight_decay=config.WEIGHT_DECAY
        )
        self.early_stopping = EarlyStopping(patience=config.PATIENCE)

    def fit(self, data: Data, verbose: bool = True) -> Dict[str, float]:
        """
        Executes the training loop with validation and early stopping.
        
        Returns:
            Dictionary containing best validation loss and final test accuracy.
        """
        data = data.to(self.device)
        
        if not all(hasattr(data, m) for m in ['train_mask', 'val_mask', 'test_mask']):
            raise ValueError("Data object is missing required split masks.")

        logger.info(f"Starting training on {self.device}")

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            self.optimizer.zero_grad()
            
            logits = self.model(data.x, data.edge_index)
            loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
            
            loss.backward()
            self.optimizer.step()
            
            val_loss, val_acc = self.evaluate(data, data.val_mask)
            self.early_stopping(val_loss, self.model)
            
            if verbose and epoch % 10 == 0:
                logger.info(
                    f"Epoch {epoch:03d} | Train Loss: {loss:.4f} | "
                    f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
                )
            
            if self.early_stopping.early_stop:
                logger.info(f"Early stopping triggered at epoch {epoch}")
                break

        self.early_stopping.load_best_weights(self.model)
        test_loss, test_acc = self.evaluate(data, data.test_mask)
        
        logger.info(f"Final Test Accuracy: {test_acc:.4f}")
        
        return {
            'val_loss': self.early_stopping.best_loss,
            'test_acc': test_acc
        }

    @torch.no_grad()
    def evaluate(self, data: Data, mask: torch.Tensor) -> Tuple[float, float]:
        """Evaluates model performance on a specific subset of nodes."""
        self.model.eval()
        data = data.to(self.device)
        
        logits = self.model(data.x, data.edge_index)
        subset_logits = logits[mask]
        subset_y = data.y[mask]

        loss = F.cross_entropy(subset_logits, subset_y).item()
        acc = (subset_logits.argmax(dim=1) == subset_y).float().mean().item()
        
        return loss, acc