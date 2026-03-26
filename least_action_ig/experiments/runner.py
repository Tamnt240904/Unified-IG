"""Experiment runner stubs."""

from __future__ import annotations

import torch

from least_action_ig.config import ExperimentConfig
from least_action_ig.types import AttributionResult


def run_single_method(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    experiment_config: ExperimentConfig,
    eps: float,
) -> AttributionResult:
    """Run one attribution method for a single input sample.

    Args:
        model: PyTorch model that produces class logits.
        input_tensor: Input sample to explain.
        experiment_config: Method, path, and optimization configuration.
        eps: Numerical stability constant for future implementations.

    Returns:
        Attribution result payload for the selected method.

    Note:
        This is an intentional scaffold stub.
    """

    raise NotImplementedError("Single-method execution is not implemented yet.")


def run_experiment_suite(
    model: torch.nn.Module,
    input_tensors: torch.Tensor,
    experiment_config: ExperimentConfig,
    eps: float,
) -> list[AttributionResult]:
    """Run the future experiment suite over a batch or dataset tensor.

    Args:
        model: PyTorch model that produces class logits.
        input_tensors: Collection of input samples to explain.
        experiment_config: Method, path, and optimization configuration.
        eps: Numerical stability constant for future implementations.

    Returns:
        List of attribution result payloads.

    Note:
        This is an intentional scaffold stub.
    """

    raise NotImplementedError("Experiment-suite execution is not implemented yet.")


__all__ = ["run_experiment_suite", "run_single_method"]
