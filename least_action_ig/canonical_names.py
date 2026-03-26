"""Canonical names and validation helpers for the scaffold."""

from __future__ import annotations

METHOD_NAMES: tuple[str, ...] = (
    "ig",
    "idgi",
    "guided_ig",
    "measure_opt",
    "joint_opt",
)
"""Canonical method names supported by the scaffold."""

BASELINE_MODES: tuple[str, ...] = ("zero",)
"""Canonical baseline construction modes supported by the scaffold."""

ATTRIBUTION_RESULT_KEYS: tuple[str, ...] = (
    "attributions",
    "path_points",
    "path_deltas",
    "step_scores",
    "step_grads",
    "pred_delta_f",
    "actual_delta_f",
    "lin_residual",
    "step_fidelity",
    "step_weights",
    "effective_weights",
    "phi_mean",
    "phi_var",
    "phi_cv2",
    "quality_score",
    "completeness_error",
)
"""Canonical output keys for :class:`least_action_ig.types.AttributionResult`."""


def is_valid_method_name(method_name: str) -> bool:
    """Return whether ``method_name`` is one of the canonical method names."""

    return method_name in METHOD_NAMES


def is_valid_baseline_mode(baseline_mode: str) -> bool:
    """Return whether ``baseline_mode`` is one of the canonical baseline modes."""

    return baseline_mode in BASELINE_MODES


def get_attribution_result_keys() -> tuple[str, ...]:
    """Return the canonical ordered result keys used across the scaffold."""

    return ATTRIBUTION_RESULT_KEYS


__all__ = [
    "ATTRIBUTION_RESULT_KEYS",
    "BASELINE_MODES",
    "METHOD_NAMES",
    "get_attribution_result_keys",
    "is_valid_baseline_mode",
    "is_valid_method_name",
]
