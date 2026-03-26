"""Straight-line path construction stubs."""

from __future__ import annotations

import torch


def build_straight_path(
    input_tensor: torch.Tensor,
    baseline_tensor: torch.Tensor,
    num_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a straight discrete path from ``baseline_tensor`` to ``input_tensor``.

    Args:
        input_tensor: Single-sample input tensor to explain.
        baseline_tensor: Single-sample baseline with the same shape as ``input_tensor``.
        num_steps: Number of discrete integration steps.

    Returns:
        Tuple containing ``t_grid``, ``path_points``, and ``path_deltas``.

    Note:
        This primitive handles single-sample path construction only, so there
        is no batch dimension in ``input_tensor`` or ``baseline_tensor``.
        Later callers may add a batch dimension when passing a single
        path point to the model.
    """

    if input_tensor.shape != baseline_tensor.shape:
        raise ValueError(
            "build_straight_path expected input_tensor and baseline_tensor to have the same shape."
        )
    if input_tensor.numel() == 0 or baseline_tensor.numel() == 0:
        raise ValueError(
            "build_straight_path expected non-empty input_tensor and baseline_tensor."
        )
    if num_steps < 1:
        raise ValueError("build_straight_path expected num_steps >= 1.")

    t_grid = torch.linspace(
        0.0,
        1.0,
        steps=num_steps + 1,
        device=input_tensor.device,
        dtype=input_tensor.dtype,
    )
    input_delta = input_tensor - baseline_tensor
    view_shape = (num_steps + 1,) + (1,) * input_tensor.ndim
    path_points = baseline_tensor.unsqueeze(0) + t_grid.view(view_shape) * input_delta.unsqueeze(0)
    path_deltas = path_points[1:] - path_points[:-1]
    return t_grid, path_points, path_deltas


__all__ = ["build_straight_path"]
