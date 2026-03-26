"""Alternating optimization stubs."""

from __future__ import annotations

import torch

from least_action_ig.config import ExperimentConfig
from least_action_ig.types import AttributionResult


def alternating_optimization(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    baseline_tensor: torch.Tensor,
    experiment_config: ExperimentConfig,
    eps: float,
) -> AttributionResult:
    """Run the future alternating optimization procedure for joint optimization.

    Args:
        model: PyTorch model that produces class logits.
        input_tensor: Input sample to explain.
        baseline_tensor: Baseline sample with the same shape as ``input_tensor``.
        experiment_config: Full experiment configuration for the optimization loop.
        eps: Numerical stability constant for future implementations.

    Returns:
        Attribution result payload for the joint optimization method.

    Note:
        This is an intentional scaffold stub.
    """

    raise NotImplementedError("Alternating optimization is not implemented yet.")


__all__ = ["alternating_optimization"]
