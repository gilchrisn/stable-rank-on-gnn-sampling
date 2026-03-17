from typing import Dict, Type
from .base import BaseExperiment
from .benchmarks import BaselineExperiment, IsoComputeExperiment
from .stress import StressTestExperiment
from .diagnostics import AutopsyExperiment
from .scaling import ScalingExperiment


class ExperimentFactory:
    _registry: Dict[str, Type[BaseExperiment]] = {
        'baseline': BaselineExperiment,
        'iso-compute': IsoComputeExperiment,
        'stress-test': StressTestExperiment,
        'autopsy': AutopsyExperiment,
        'scaling': ScalingExperiment,
    }

    @classmethod
    def create(cls, name: str, args) -> BaseExperiment:
        if name not in cls._registry:
            raise ValueError(f"Unknown experiment: '{name}'. Available: {list(cls._registry.keys())}")
        return cls._registry[name](args)
