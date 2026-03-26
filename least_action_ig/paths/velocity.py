"""Velocity-driven path construction stubs."""

from __future__ import annotations

import torch


def build_velocity_path(
    input_tensor: torch.Tensor,
    baseline_tensor: torch.Tensor,
    velocity_matrix: torch.Tensor,
    feature_to_group: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a discrete path induced by a grouped velocity schedule.

    Args:
        input_tensor: Input sample to explain.
        baseline_tensor: Baseline sample with the same shape as ``input_tensor``.
        velocity_matrix: Group-by-step velocity schedule.
        feature_to_group: Mapping from flattened feature index to group index.

    Returns:
        Tuple containing ``path_points`` and ``path_deltas``.

    Note:
        This is an intentional scaffold stub.
    """

    raise NotImplementedError("Velocity-path construction is not implemented yet.")


__all__ = ["build_velocity_path"]
