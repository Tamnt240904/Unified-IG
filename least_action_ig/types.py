"""Shared typing definitions for the least-action IG scaffold."""

from __future__ import annotations

from typing import Literal, TypedDict

import torch

MethodName = Literal["ig", "idgi", "guided_ig", "measure_opt", "joint_opt"]
BaselineMode = Literal["zero"]


class AttributionResult(TypedDict):
    """Typed output payload returned by attribution method runners."""

    attributions: torch.Tensor
    path_points: torch.Tensor
    path_deltas: torch.Tensor
    step_scores: torch.Tensor
    step_grads: torch.Tensor
    pred_delta_f: torch.Tensor
    actual_delta_f: torch.Tensor
    lin_residual: torch.Tensor
    step_fidelity: torch.Tensor
    step_weights: torch.Tensor
    effective_weights: torch.Tensor
    phi_mean: torch.Tensor
    phi_var: torch.Tensor
    phi_cv2: torch.Tensor
    quality_score: torch.Tensor
    completeness_error: torch.Tensor


__all__ = ["AttributionResult", "BaselineMode", "MethodName"]
