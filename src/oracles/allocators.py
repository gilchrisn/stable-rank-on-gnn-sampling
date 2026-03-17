from abc import ABC, abstractmethod
from typing import Optional, Dict, Any

import torch
import numpy as np
from torch_geometric.data import Data
from torch_geometric.utils import degree


class BudgetAllocator(ABC):
    """Base class for budget allocation strategies that normalize scores to target budgets."""
    
    def __init__(self, min_budget: int = 1, max_budget: int = 50):
        self.min_budget = min_budget
        self.max_budget = max_budget
    
    @abstractmethod
    def allocate(self, 
                 raw_scores: torch.Tensor, 
                 target_avg_budget: float, 
                 **kwargs: Any) -> torch.Tensor:
        """Computes budget allocation for each node based on raw complexity scores."""
        pass
    
    def _clamp_budgets(self, budgets: torch.Tensor) -> torch.Tensor:
        return torch.clamp(budgets, self.min_budget, self.max_budget).long()
    
    def _adjust_to_target(self, budgets: torch.Tensor, target_total: float) -> torch.Tensor:
        """Adjusts budgets via stochastic rounding to strictly match the target total."""
        current_total = budgets.sum().item()
        diff = int(target_total) - current_total
        
        if diff == 0:
            return budgets
        
        if diff > 0:
            adjustable = (budgets < self.max_budget).nonzero(as_tuple=True)[0]
        else:
            adjustable = (budgets > self.min_budget).nonzero(as_tuple=True)[0]
            
        if len(adjustable) == 0:
            return budgets
            
        num_adjustments = min(abs(diff), len(adjustable))
        perm = torch.randperm(len(adjustable), device=adjustable.device)[:num_adjustments]
        indices = adjustable[perm]
        
        if diff > 0:
            budgets[indices] += 1
        else:
            budgets[indices] -= 1
            
        return budgets


class ProportionalAllocator(BudgetAllocator):
    """Allocates budgets proportionally to node scores."""
    
    def allocate(self, raw_scores: torch.Tensor, target_avg_budget: float, **kwargs: Any) -> torch.Tensor:
        num_nodes = len(raw_scores)
        total_budget_ops = target_avg_budget * num_nodes
        
        if raw_scores.sum() == 0:
            return torch.full((num_nodes,), int(target_avg_budget), 
                              dtype=torch.long, device=raw_scores.device)
        
        weights = raw_scores / raw_scores.sum()
        budgets_float = weights * total_budget_ops
        
        floor_x = torch.floor(budgets_float)
        prob = budgets_float - floor_x
        budgets = (floor_x + (torch.rand_like(budgets_float) < prob)).long()
        
        budgets = self._clamp_budgets(budgets)
        return self._adjust_to_target(budgets, total_budget_ops)


class GoldenSRASAllocator(BudgetAllocator):
    """
    Implements SRAS 'Golden Formula': k_v = ceil( C * sr(N(v)) * log(d) ).
    """
    
    def __init__(self, min_budget: int = 1, max_budget: int = 100, force_absolute_C: Optional[float] = None):
        super().__init__(min_budget, max_budget)
        self.force_absolute_C = force_absolute_C

    def allocate(self, raw_scores: torch.Tensor, target_avg_budget: float, **kwargs: Any) -> torch.Tensor:
        data = kwargs.get('data')
        if data is None:
            raise ValueError("GoldenSRASAllocator requires 'data' object in kwargs.")
            
        d = data.num_features
        num_nodes = len(raw_scores)
        log_d = np.log(d + 1.0)
        base_demand = raw_scores * log_d
        
        if self.force_absolute_C is not None:
            C = self.force_absolute_C
            budgets_float = C * base_demand
        else:
            mean_base = base_demand.mean().item() + 1e-9
            C = target_avg_budget / mean_base
            budgets_float = C * base_demand

        budgets = self._clamp_budgets(torch.ceil(budgets_float).long())
        
        if self.force_absolute_C is None:
            budgets = self._adjust_to_target(budgets, target_avg_budget * num_nodes)
            
        return budgets


class QuantileAllocator(BudgetAllocator):
    """Bins nodes into min/max/target budgets based on score percentiles."""
    
    def __init__(self, min_budget: int = 1, max_budget: int = 50, 
                 low_percentile: float = 0.25, high_percentile: float = 0.75):
        super().__init__(min_budget, max_budget)
        self.low_percentile = low_percentile
        self.high_percentile = high_percentile
    
    def allocate(self, raw_scores: torch.Tensor, target_avg_budget: float, **kwargs: Any) -> torch.Tensor:
        num_nodes = len(raw_scores)
        p_low = torch.quantile(raw_scores, self.low_percentile)
        p_high = torch.quantile(raw_scores, self.high_percentile)
        
        budgets = torch.full((num_nodes,), int(target_avg_budget), 
                              dtype=torch.long, device=raw_scores.device)
        
        budgets[raw_scores <= p_low] = self.min_budget
        budgets[raw_scores >= p_high] = self.max_budget
        
        return self._adjust_to_target(budgets, target_avg_budget * num_nodes)


class UniformAllocator(BudgetAllocator):
    """Assigns the same target budget to all nodes."""
    
    def allocate(self, raw_scores: torch.Tensor, target_avg_budget: float, **kwargs: Any) -> torch.Tensor:
        return torch.full((len(raw_scores),), int(target_avg_budget), 
                          dtype=torch.long, device=raw_scores.device)


class CoverageAllocator(ProportionalAllocator):
    """Hybrid allocator combining structural (topology) and geometric scores."""

    def __init__(self, min_budget: int = 1, max_budget: int = 50, 
                 alpha: float = 1.0, beta: float = 1.0, auto_calibrate: bool = True): 
        super().__init__(min_budget, max_budget)
        self.alpha = alpha
        self.beta = beta
        self.auto_calibrate = auto_calibrate

    def allocate(self, raw_scores: torch.Tensor, target_avg_budget: float, **kwargs: Any) -> torch.Tensor:
        data = kwargs.get('data')
        if data is None:
            raise ValueError("CoverageAllocator requires 'data' object in kwargs.")
            
        num_nodes = data.num_nodes
        row, _ = data.edge_index
        deg = degree(row, num_nodes, dtype=torch.float).to(raw_scores.device)
        topo_scores = torch.log2(deg.clamp(min=1.0))

        if self.auto_calibrate:
            gamma = raw_scores.mean() / (topo_scores.mean() + 1e-9)
            final_geo = raw_scores
            final_topo = topo_scores * gamma
        else:
            final_geo = self.alpha * raw_scores
            final_topo = self.beta * topo_scores

        hybrid_scores = torch.maximum(final_geo, final_topo)
        return super().allocate(hybrid_scores, target_avg_budget)