"""Runner stub for IDGI."""

from __future__ import annotations

import torch

from least_action_ig.config import ExperimentConfig
from least_action_ig.types import AttributionResult


def run_idgi(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    experiment_config: ExperimentConfig,
    eps: float,
) -> AttributionResult:
    """Run the IDGI scaffold for a single input.

    Args:
        model: PyTorch model that produces class logits.
        input_tensor: Input sample to explain.
        experiment_config: Method, path, and optimization configuration.
        eps: Numerical stability constant for future implementations.

    Returns:
        Attribution result payload for the IDGI method.

    Note:
        This is an intentional scaffold stub.
    """

    raise NotImplementedError("The IDGI runner is not implemented yet.")


__all__ = ["run_idgi"]
