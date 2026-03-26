"""Attribution-measure optimization stubs."""

from __future__ import annotations

import torch

from least_action_ig.config import MeasureOptConfig


def optimize_measure(
    step_scores: torch.Tensor,
    step_grads: torch.Tensor,
    path_deltas: torch.Tensor,
    measure_opt_config: MeasureOptConfig,
    eps: float,
) -> torch.Tensor:
    """Optimize attribution-measure weights for a fixed discrete path.

    Args:
        step_scores: Target scores sampled along the discrete path.
        step_grads: Target-score gradients sampled along the path.
        path_deltas: Discrete displacements between consecutive path points.
        measure_opt_config: Optimization hyperparameters for the measure stub.
        eps: Numerical stability constant for future implementations.

    Returns:
        Tensor containing optimized ``step_weights``.

    Note:
        This is an intentional scaffold stub.
    """

    raise NotImplementedError("Measure optimization is not implemented yet.")


__all__ = ["optimize_measure"]
