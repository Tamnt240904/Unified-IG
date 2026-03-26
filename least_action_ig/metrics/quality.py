"""Quality-metric stubs for attribution-path evaluation."""

from __future__ import annotations

import torch


def compute_effective_weights(
    step_weights: torch.Tensor,
    actual_delta_f: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Compute the effective measure from ``step_weights`` and ``actual_delta_f``.

    Args:
        step_weights: Attribution-measure weights over discrete steps.
        actual_delta_f: Actual score changes across discrete steps.
        eps: Numerical stability constant used in the ``sum + eps`` normalization.

    Returns:
        Tensor containing ``effective_weights``.

    Note:
        This implementation normalizes using ``effective_weights.sum() + eps``.
        This function does not enforce that ``step_weights`` already lies on a
        simplex.
    """

    if step_weights.ndim != 1:
        raise ValueError(
            "compute_effective_weights expected step_weights to be a 1D tensor."
        )
    if actual_delta_f.ndim != 1:
        raise ValueError(
            "compute_effective_weights expected actual_delta_f to be a 1D tensor."
        )
    if step_weights.shape != actual_delta_f.shape:
        raise ValueError(
            "compute_effective_weights expected step_weights and actual_delta_f to have the same shape."
        )

    effective_weights = step_weights * actual_delta_f.pow(2)
    effective_weights = effective_weights / (effective_weights.sum() + eps)
    return effective_weights


def compute_quality_metrics(
    effective_weights: torch.Tensor,
    step_fidelity: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute weighted fidelity statistics for path quality evaluation.

    Args:
        effective_weights: Effective weights used for quality aggregation.
        step_fidelity: Per-step fidelity values.
        eps: Numerical stability constant for future implementations.

    Returns:
        Tuple containing ``phi_mean``, ``phi_var``, and ``phi_cv2``.
        ``phi_var`` corresponds to ``Var_nu(phi)``.
        ``phi_cv2`` corresponds to ``CV^2(phi)``.

    Note:
        ``quality_score`` is not returned by this function. Downstream code may
        compute it later as ``1 / (1 + phi_cv2)`` if needed.
    """

    if effective_weights.ndim != 1:
        raise ValueError(
            "compute_quality_metrics expected effective_weights to be a 1D tensor."
        )
    if step_fidelity.ndim != 1:
        raise ValueError(
            "compute_quality_metrics expected step_fidelity to be a 1D tensor."
        )
    if effective_weights.shape != step_fidelity.shape:
        raise ValueError(
            "compute_quality_metrics expected effective_weights and step_fidelity to have the same shape."
        )

    phi_mean = (effective_weights * step_fidelity).sum()
    phi_var = (effective_weights * (step_fidelity - phi_mean).pow(2)).sum()
    phi_cv2 = phi_var / (phi_mean.pow(2) + eps)
    return phi_mean, phi_var, phi_cv2


__all__ = ["compute_effective_weights", "compute_quality_metrics"]
