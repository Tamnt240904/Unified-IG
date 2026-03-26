"""Smoke tests for implemented primitives and remaining scaffold stubs."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from least_action_ig.evaluation.path_eval import (
    compute_path_gradients,
    evaluate_path_scores,
)
from least_action_ig.experiments.configs import build_default_experiment_config
from least_action_ig.methods.ig import run_ig
from least_action_ig.metrics.completeness import (
    compute_attributions,
    compute_completeness_error,
    rescale_for_completeness,
)
from least_action_ig.metrics.quality import (
    compute_effective_weights,
    compute_quality_metrics,
)


class SmokeEvaluationModel(torch.nn.Module):
    """Dummy model with a fixed linear class-1 logit for smoke coverage."""

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        class_zero_logit = -input_tensor[:, 0] + 0.5 * input_tensor[:, 1]
        class_one_logit = 2.0 * input_tensor[:, 0] + 3.0 * input_tensor[:, 1] + 1.0
        class_two_logit = input_tensor[:, 0] - input_tensor[:, 1] - 2.0
        return torch.stack(
            (class_zero_logit, class_one_logit, class_two_logit),
            dim=1,
        )


def test_implemented_primitives_run_in_smoke_flow() -> None:
    """Verify the evaluation and metric primitives execute together without errors."""

    model = SmokeEvaluationModel()
    step_weights = torch.tensor([0.25, 0.75], dtype=torch.float32)
    actual_delta_f = torch.tensor([1.0, 2.0], dtype=torch.float32)
    step_fidelity = torch.tensor([1.0, 3.0], dtype=torch.float32)
    step_grads = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    path_deltas = torch.tensor([[10.0, 20.0], [30.0, 40.0]], dtype=torch.float32)
    input_score_delta = torch.tensor(200.0, dtype=torch.float32)
    path_points = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, 2.0],
            [2.0, 4.0],
        ],
        dtype=torch.float32,
    )

    effective_weights = compute_effective_weights(
        step_weights,
        actual_delta_f,
        eps=1e-8,
    )
    phi_mean, phi_var, phi_cv2 = compute_quality_metrics(
        effective_weights,
        step_fidelity,
        eps=1e-8,
    )
    attributions = compute_attributions(step_weights, step_grads, path_deltas)
    rescaled_attributions = rescale_for_completeness(
        attributions,
        input_score_delta,
        eps=1e-8,
    )
    completeness_error = compute_completeness_error(
        rescaled_attributions,
        input_score_delta,
    )
    step_scores = evaluate_path_scores(model, path_points, target_index=1)
    extracted_step_grads = compute_path_gradients(
        model,
        path_points,
        target_index=1,
    )

    assert effective_weights.shape == (2,)
    assert phi_mean.ndim == 0
    assert phi_var.ndim == 0
    assert phi_cv2.ndim == 0
    assert attributions.shape == (2,)
    assert rescaled_attributions.shape == (2,)
    assert completeness_error.ndim == 0
    assert step_scores.shape == (3,)
    assert extracted_step_grads.shape == (2, 2)


def test_run_ig_raises_not_implemented() -> None:
    """Verify a method runner remains an intentional scaffold stub."""

    model = torch.nn.Identity()
    input_tensor = torch.zeros(1, 3)
    experiment_config = build_default_experiment_config()

    with pytest.raises(NotImplementedError):
        run_ig(model, input_tensor, experiment_config, eps=1e-8)
