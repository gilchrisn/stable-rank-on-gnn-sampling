import copy
import logging
import torch
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)

class EarlyStopping:
    """
    Monitors validation loss and stops training after a period of non-improvement.
    Stores the state dict of the best performing model.
    """
    
    def __init__(self, patience: int = 20, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = np.inf
        self.best_model_state: Optional[dict] = None
        self.early_stop = False

    def __call__(self, val_loss: float, model: torch.nn.Module) -> None:
        """Checks if validation loss has improved and updates early stopping state."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_model_state = copy.deepcopy(model.state_dict())
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

    def load_best_weights(self, model: torch.nn.Module) -> None:
        """Restores the weights from the best recorded model state."""
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)
            logger.info(f"Restored best model weights with Loss: {self.best_loss:.4f}")