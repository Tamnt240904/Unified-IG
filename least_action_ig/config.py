"""Dataclass configuration schemas for the least-action IG scaffold."""

from __future__ import annotations

from dataclasses import dataclass, field

from .types import BaselineMode, MethodName


@dataclass
class ModelConfig:
    """Configuration for model construction in the initial scaffold."""

    model_name: str = "resnet50"
    pretrained: bool = True


@dataclass
class PathConfig:
    """Configuration for discrete path construction."""

    num_steps: int = 64
    baseline_mode: BaselineMode = "zero"


@dataclass
class MeasureOptConfig:
    """Configuration for attribution-measure optimization stubs."""

    num_measure_iters: int = 0
    entropy_reg: float = 0.0
    measure_lr: float = 1e-2


@dataclass
class PathOptConfig:
    """Configuration for path optimization stubs."""

    num_path_iters: int = 0
    num_groups: int = 1
    path_lr: float = 1e-2


@dataclass
class MethodConfig:
    """Configuration for selecting an attribution method and target class."""

    method_name: MethodName = "ig"
    target_index: int = 0


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration composed from nested dataclasses."""

    seed: int = 0
    device: str = "cpu"
    num_alt_iters: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)
    path: PathConfig = field(default_factory=PathConfig)
    measure_opt: MeasureOptConfig = field(default_factory=MeasureOptConfig)
    path_opt: PathOptConfig = field(default_factory=PathOptConfig)
    method: MethodConfig = field(default_factory=MethodConfig)


__all__ = [
    "ExperimentConfig",
    "MeasureOptConfig",
    "MethodConfig",
    "ModelConfig",
    "PathConfig",
    "PathOptConfig",
]
