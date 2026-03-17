"""Abstract base classes for graph data loading."""

from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any
import torch
from torch_geometric.data import Data


class BaseGraphLoader(ABC):
    """Base class for graph data loaders."""

    @abstractmethod
    def load(self, dataset_name: str, root_dir: str) -> Tuple[Data, Dict[str, Any]]:
        """Load dataset and return (graph, metadata).

        Metadata keys: num_nodes, num_features, num_classes,
        train_mask, val_mask, test_mask.
        """
        pass

    def _validate_graph(self, data: Data) -> None:
        required = ['x', 'edge_index', 'y']
        missing = [a for a in required if not hasattr(data, a)]
        if missing:
            raise ValueError(f"Graph missing required attributes: {missing}")
        if data.y.size(0) != data.x.size(0):
            raise ValueError(
                f"Label count ({data.y.size(0)}) != node count ({data.x.size(0)})"
            )

    def _create_splits(
        self,
        num_nodes: int,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        indices = torch.randperm(num_nodes)
        num_train = int(num_nodes * train_ratio)
        num_val = int(num_nodes * val_ratio)

        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[indices[:num_train]] = True

        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask[indices[num_train:num_train + num_val]] = True

        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask[indices[num_train + num_val:]] = True

        return train_mask, val_mask, test_mask
