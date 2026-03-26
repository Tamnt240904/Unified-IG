"""Score-function helpers for model evaluation stubs."""

from __future__ import annotations

import torch


def compute_target_score(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_index: int,
) -> torch.Tensor:
    """Return per-sample raw target logits for ``input_tensor``.

    Args:
        model: PyTorch model that produces class logits.
        input_tensor: Input sample to evaluate.
        target_index: Class index whose raw logit is treated as the score.

    Returns:
        Tensor of shape ``[B]`` containing the per-sample raw target logits.

    Note:
        The caller is responsible for any later aggregation if a scalar is
        needed for gradient computation. Only plain tensor outputs of shape
        ``[B, C]`` are supported in this primitive implementation.
    """

    model_output = model(input_tensor)
    if not isinstance(model_output, torch.Tensor):
        raise ValueError(
            "compute_target_score expected model(input_tensor) to return a torch.Tensor."
        )
    if model_output.ndim != 2:
        raise ValueError(
            "compute_target_score expected model output to have rank 2 with shape [B, C]."
        )
    if model_output.shape[1] == 0:
        raise ValueError(
            "compute_target_score expected the class dimension C to be non-empty."
        )
    if target_index < 0 or target_index >= model_output.shape[1]:
        raise ValueError(
            "compute_target_score expected target_index to satisfy "
            f"0 <= target_index < {model_output.shape[1]}, got {target_index}."
        )

    return model_output[:, target_index]


__all__ = ["compute_target_score"]
