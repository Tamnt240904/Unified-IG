"""Path evaluation and gradient extraction primitives."""

from __future__ import annotations

import torch

from least_action_ig.models.score import compute_target_score


def evaluate_path_scores(
    model: torch.nn.Module,
    path_points: torch.Tensor,
    target_index: int,
) -> torch.Tensor:
    """Evaluate one target score per path point by treating ``path_points`` as a batch.

    Args:
        model: PyTorch model that produces class logits.
        path_points: Path tensor whose leading dimension is the path step dimension.
        target_index: Class index whose raw logit is treated as the score.

    Returns:
        Tensor containing one target score per path point.

    Note:
        ``path_points`` is treated as a batch of inputs, and the leading
        dimension is the path step dimension.
    """

    if path_points.ndim < 2:
        raise ValueError(
            "evaluate_path_scores expected path_points to have at least 2 dimensions."
        )
    if path_points.shape[0] < 2:
        raise ValueError(
            "evaluate_path_scores expected path_points to contain at least 2 path points."
        )

    step_scores = compute_target_score(model, path_points, target_index)
    return step_scores


def compute_path_gradients(
    model: torch.nn.Module,
    path_points: torch.Tensor,
    target_index: int,
) -> torch.Tensor:
    """Compute target-score gradients step-by-step along the discrete path.

    Args:
        model: PyTorch model that produces class logits.
        path_points: Path tensor whose leading dimension is the path step dimension.
        target_index: Class index whose raw logit is differentiated.

    Returns:
        Tensor containing gradients evaluated at ``path_points[k]`` for
        ``k = 0, ..., num_steps - 1``.

    Note:
        The final path point is not included in ``step_grads``.
        ``torch.autograd.grad`` is used step-by-step.
        The caller is responsible for the model mode.
    """

    if path_points.ndim < 2:
        raise ValueError(
            "compute_path_gradients expected path_points to have at least 2 dimensions."
        )
    if path_points.shape[0] < 2:
        raise ValueError(
            "compute_path_gradients expected path_points to contain at least 2 path points."
        )

    collected_step_grads: list[torch.Tensor] = []
    with torch.enable_grad():
        for step_index in range(path_points.shape[0] - 1):
            path_point_k = (
                path_points[step_index].detach().clone().unsqueeze(0).requires_grad_(True)
            )
            target_score_k = compute_target_score(model, path_point_k, target_index)[0]
            grad_k = torch.autograd.grad(target_score_k, path_point_k)[0][0]
            collected_step_grads.append(grad_k)

    step_grads = torch.stack(collected_step_grads, dim=0)
    return step_grads
