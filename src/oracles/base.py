from abc import ABC, abstractmethod
from typing import Any
import torch
from torch_geometric.data import Data


class BudgetOracle(ABC):
    """Base class for node complexity oracles.

    Scores produced here are consumed by a BudgetAllocator to derive
    per-node sampling budgets.
    """

    def __init__(self, **kwargs: Any):
        self.config = kwargs

    @abstractmethod
    def compute_complexity_scores(self, data: Data, layer_idx: int = 0) -> torch.Tensor:
        """Return a float tensor of complexity scores, shape [num_nodes]."""

    @property
    def name(self) -> str:
        return self.__class__.__name__