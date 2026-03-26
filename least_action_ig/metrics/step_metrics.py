"""Per-step metric stubs for discrete attribution paths."""

from __future__ import annotations

import torch


def compute_step_metrics(
    step_scores: torch.Tensor,
    step_grads: torch.Tensor,
    path_deltas: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-step score-change and fidelity tensors for a single-sample path.

    Args:
        step_scores: Target scores sampled along the discrete path.
        step_grads: Target-score gradients sampled along the path.
        path_deltas: Discrete displacements between consecutive path points.
        eps: Numerical stability constant used in ``step_fidelity``.

    Returns:
        Tuple containing ``pred_delta_f``, ``actual_delta_f``, ``lin_residual``,
        and ``step_fidelity``.

    Note:
        ``pred_delta_f`` is the gradient-predicted output change.
        ``actual_delta_f`` is the actual output change.
        ``lin_residual`` is ``actual_delta_f - pred_delta_f``.
        ``step_fidelity`` is computed as ``pred_delta_f / (actual_delta_f + eps)``.
    """

    if step_scores.ndim != 1:
        raise ValueError("compute_step_metrics expected step_scores to be a 1D tensor.")
    if step_grads.ndim < 2:
        raise ValueError(
            "compute_step_metrics expected step_grads to have at least 2 dimensions."
        )
    if path_deltas.ndim != step_grads.ndim:
        raise ValueError(
            "compute_step_metrics expected path_deltas.ndim to match step_grads.ndim."
        )
    if step_grads.shape != path_deltas.shape:
        raise ValueError(
            "compute_step_metrics expected step_grads and path_deltas to have the same shape."
        )
    if step_scores.shape[0] != step_grads.shape[0] + 1:
        raise ValueError(
            "compute_step_metrics expected len(step_scores) to equal num_steps + 1."
        )

    pred_delta_f = (step_grads * path_deltas).flatten(start_dim=1).sum(dim=1)
    actual_delta_f = step_scores[1:] - step_scores[:-1]
    lin_residual = actual_delta_f - pred_delta_f
    step_fidelity = pred_delta_f / (actual_delta_f + eps)
    return pred_delta_f, actual_delta_f, lin_residual, step_fidelity


__all__ = ["compute_step_metrics"]
