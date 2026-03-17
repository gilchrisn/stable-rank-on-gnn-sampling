"""Concrete dataset loader implementations."""

import os
from typing import Tuple, Dict, Any
import torch
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid, Reddit, WikipediaNetwork, Flickr
import torch_geometric.transforms as T

from .base import BaseGraphLoader


class PlanetoidLoader(BaseGraphLoader):
    """Loads Cora, CiteSeer, and PubMed citation networks."""

    def load(self, dataset_name: str, root_dir: str) -> Tuple[Data, Dict[str, Any]]:
        print(f"[{dataset_name}] Loading...")
        
        dataset = Planetoid(root=root_dir, name=dataset_name)
        data = dataset[0]
        
        self._validate_graph(data)
        
        metadata = {
            'num_nodes': data.num_nodes,
            'num_features': data.num_features,
            'num_classes': dataset.num_classes,
            'train_mask': data.train_mask,
            'val_mask': data.val_mask,
            'test_mask': data.test_mask,
            'num_edges': data.edge_index.size(1)
        }
        
        print(f"  Nodes: {metadata['num_nodes']:,}")
        print(f"  Edges: {metadata['num_edges']:,}")
        print(f"  Features: {metadata['num_features']}")
        print(f"  Classes: {metadata['num_classes']}")
        
        return data, metadata


class RedditLoader(BaseGraphLoader):
    """Loads the Reddit dataset."""

    def load(self, dataset_name: str, root_dir: str) -> Tuple[Data, Dict[str, Any]]:
        print("[Reddit] Loading...")
        
        dataset = Reddit(root=root_dir)
        data = dataset[0]
        
        self._validate_graph(data)
        
        metadata = {
            'num_nodes': data.num_nodes,
            'num_features': data.num_features,
            'num_classes': dataset.num_classes,
            'train_mask': data.train_mask,
            'val_mask': data.val_mask,
            'test_mask': data.test_mask,
            'num_edges': data.edge_index.size(1)
        }
        
        return data, metadata
    
class WikipediaLoader(BaseGraphLoader):
    """Loads Chameleon and Squirrel heterophilous graphs."""

    def load(self, dataset_name: str, root_dir: str) -> Tuple[Data, Dict[str, Any]]:
        print(f"[{dataset_name}] Loading...")

        dataset = WikipediaNetwork(root=root_dir, name=dataset_name, geom_gcn_preprocess=True)
        data = dataset[0]

        self._validate_graph(data)

        # WikipediaNetwork returns masks of shape [num_nodes, num_splits]; use split 0.
        if hasattr(data, 'train_mask') and data.train_mask.dim() == 2:
            n_splits = data.train_mask.size(1)
            print(f"  Using split 0 of {n_splits}")
            data.train_mask = data.train_mask[:, 0]
            data.val_mask   = data.val_mask[:, 0]
            data.test_mask  = data.test_mask[:, 0]

        if not hasattr(data, 'train_mask'):
            print("  No splits found; generating random 60/20/20 split.")
            t, v, te = self._create_splits(data.num_nodes)
            data.train_mask, data.val_mask, data.test_mask = t, v, te
             
        metadata = {
            'num_nodes': data.num_nodes,
            'num_features': data.num_features,
            'num_classes': dataset.num_classes,
            'num_edges': data.edge_index.size(1)
        }
        
        print(f"  Nodes: {metadata['num_nodes']:,}")
        print(f"  Edges: {metadata['num_edges']:,}")
        
        return data, metadata