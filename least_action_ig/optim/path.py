"""Path optimization stubs."""

from __future__ import annotations

import torch

from least_action_ig.config import PathOptConfig


def optimize_path(
    input_tensor: torch.Tensor,
    baseline_tensor: torch.Tensor,
    step_weights: torch.Tensor,
    path_opt_config: PathOptConfig,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Optimize a path schedule and return the induced discrete path tensors.

    Args:
        input_tensor: Input sample to explain.
        baseline_tensor: Baseline sample with the same shape as ``input_tensor``.
        step_weights: Attribution-measure weights used to guide optimization.
        path_opt_config: Hyperparameters for the path optimization stub.
        eps: Numerical stability constant for future implementations.

    Returns:
        Tuple containing ``velocity_matrix``, ``path_points``, and ``path_deltas``.

    Note:
        This is an intentional scaffold stub.
    """

    raise NotImplementedError("Path optimization is not implemented yet.")


__all__ = ["optimize_path"]
