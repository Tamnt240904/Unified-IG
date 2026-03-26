"""Runner stub for standard integrated gradients."""

from __future__ import annotations

import torch

from least_action_ig.config import ExperimentConfig
from least_action_ig.types import AttributionResult


def run_ig(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    experiment_config: ExperimentConfig,
    eps: float,
) -> AttributionResult:
    """Run the standard IG scaffold for a single input.

    Args:
        model: PyTorch model that produces class logits.
        input_tensor: Input sample to explain.
        experiment_config: Method, path, and optimization configuration.
        eps: Numerical stability constant for future implementations.

    Returns:
        Attribution result payload for the IG method.

    Note:
        This is an intentional scaffold stub.
    """

    raise NotImplementedError("The IG runner is not implemented yet.")


__all__ = ["run_ig"]
