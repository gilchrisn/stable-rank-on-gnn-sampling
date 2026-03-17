from .base import BaseExperiment
from .benchmarks import BaselineExperiment, IsoComputeExperiment
from .stress import StressTestExperiment
from .diagnostics import AutopsyExperiment
from .scaling import ScalingExperiment
from .registry import ExperimentFactory