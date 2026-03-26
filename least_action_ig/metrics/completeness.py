"""Completeness-related attribution stubs."""

from __future__ import annotations

import torch


def compute_attributions(
    step_weights: torch.Tensor,
    step_grads: torch.Tensor,
    path_deltas: torch.Tensor,
) -> torch.Tensor:
    """Compute the final attribution tensor for a single-sample path.

    Args:
        step_weights: Attribution-measure weights over discrete steps.
        step_grads: Target-score gradients sampled along the path.
        path_deltas: Discrete displacements between consecutive path points.

    Returns:
        Tensor containing final ``attributions``.

    Note:
        Internal per-step contributions are implicitly
        ``step_weights * step_grads * path_deltas``. Only the summed
        ``attributions`` tensor is returned.
    """

    if step_weights.ndim != 1:
        raise ValueError(
            "compute_attributions expected step_weights to be a 1D tensor."
        )
    if step_grads.ndim < 2:
        raise ValueError(
            "compute_attributions expected step_grads to have at least 2 dimensions."
        )
    if path_deltas.ndim != step_grads.ndim:
        raise ValueError(
            "compute_attributions expected path_deltas.ndim to match step_grads.ndim."
        )
    if step_grads.shape != path_deltas.shape:
        raise ValueError(
            "compute_attributions expected step_grads and path_deltas to have the same shape."
        )
    if step_weights.shape[0] != step_grads.shape[0]:
        raise ValueError(
            "compute_attributions expected step_weights and step_grads to agree on num_steps."
        )

    weight_shape = (step_weights.shape[0],) + (1,) * (step_grads.ndim - 1)
    attributions = (
        step_weights.view(weight_shape) * step_grads * path_deltas
    ).sum(dim=0)
    return attributions


def rescale_for_completeness(
    attributions: torch.Tensor,
    input_score_delta: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Apply global rescaling so summed attributions better match ``input_score_delta``.

    Args:
        attributions: Final attribution tensor before completeness rescaling.
        input_score_delta: Score difference between input and baseline.
        eps: Numerical stability constant used in the global scaling factor.

    Returns:
        Tensor containing rescaled ``attributions`` with the same shape.

    Note:
        The scaling factor is computed from the full attribution sum.
    """

    if attributions.numel() == 0:
        raise ValueError(
            "rescale_for_completeness expected attributions to be non-empty."
        )
    if input_score_delta.ndim != 0:
        raise ValueError(
            "rescale_for_completeness expected input_score_delta to be a scalar tensor."
        )

    scale = input_score_delta / (attributions.sum() + eps)
    return attributions * scale


def compute_completeness_error(
    attributions: torch.Tensor,
    input_score_delta: torch.Tensor,
) -> torch.Tensor:
    """Compute the signed completeness error for a final attribution tensor.

    Args:
        attributions: Final attribution tensor after any completeness rescaling.
        input_score_delta: Score difference between input and baseline.

    Returns:
        Scalar tensor containing ``completeness_error``.

    Note:
        Downstream code may later take an absolute value if needed for
        reporting. This primitive intentionally preserves the sign for
        debugging and analysis.
    """

    if attributions.numel() == 0:
        raise ValueError(
            "compute_completeness_error expected attributions to be non-empty."
        )
    if input_score_delta.ndim != 0:
        raise ValueError(
            "compute_completeness_error expected input_score_delta to be a scalar tensor."
        )

    completeness_error = attributions.sum() - input_score_delta
    return completeness_error


__all__ = [
    "compute_attributions",
    "compute_completeness_error",
    "rescale_for_completeness",
]
