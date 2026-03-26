"""Focused behavior tests for implemented primitives."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from least_action_ig.evaluation.path_eval import (
    compute_path_gradients,
    evaluate_path_scores,
)
from least_action_ig.metrics.completeness import (
    compute_attributions,
    compute_completeness_error,
    rescale_for_completeness,
)
from least_action_ig.metrics.quality import (
    compute_effective_weights,
    compute_quality_metrics,
)
from least_action_ig.utils.numerical import DEFAULT_EPS


class DeterministicLinearModel(torch.nn.Module):
    """Dummy linear model with a fixed class-1 logit of ``2*x0 + 3*x1 + 1``."""

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        class_zero_logit = -input_tensor[:, 0] + 0.5 * input_tensor[:, 1]
        class_one_logit = 2.0 * input_tensor[:, 0] + 3.0 * input_tensor[:, 1] + 1.0
        class_two_logit = input_tensor[:, 0] - input_tensor[:, 1] - 2.0
        return torch.stack(
            (class_zero_logit, class_one_logit, class_two_logit),
            dim=1,
        )


def test_compute_effective_weights_matches_expected_values() -> None:
    """Verify effective-weight normalization on a small exact example."""

    step_weights = torch.tensor([0.2, 0.8], dtype=torch.float32)
    actual_delta_f = torch.tensor([1.0, 2.0], dtype=torch.float32)

    effective_weights = compute_effective_weights(
        step_weights,
        actual_delta_f,
        eps=DEFAULT_EPS,
    )

    expected_effective_weights = torch.tensor(
        [0.05882353, 0.94117647],
        dtype=torch.float32,
    )
    assert effective_weights.shape == (2,)
    assert torch.allclose(effective_weights, expected_effective_weights)


def test_compute_effective_weights_raises_for_non_1d_step_weights() -> None:
    """Verify validation rejects non-1D step weights."""

    step_weights = torch.zeros((1, 2), dtype=torch.float32)
    actual_delta_f = torch.zeros(2, dtype=torch.float32)

    with pytest.raises(ValueError, match="step_weights"):
        compute_effective_weights(step_weights, actual_delta_f, eps=DEFAULT_EPS)


def test_compute_effective_weights_raises_for_non_1d_actual_delta_f() -> None:
    """Verify validation rejects non-1D score deltas."""

    step_weights = torch.zeros(2, dtype=torch.float32)
    actual_delta_f = torch.zeros((1, 2), dtype=torch.float32)

    with pytest.raises(ValueError, match="actual_delta_f"):
        compute_effective_weights(step_weights, actual_delta_f, eps=DEFAULT_EPS)


def test_compute_effective_weights_raises_for_shape_mismatch() -> None:
    """Verify validation rejects mismatched step counts."""

    step_weights = torch.zeros(2, dtype=torch.float32)
    actual_delta_f = torch.zeros(3, dtype=torch.float32)

    with pytest.raises(ValueError, match="same shape"):
        compute_effective_weights(step_weights, actual_delta_f, eps=DEFAULT_EPS)


def test_compute_quality_metrics_matches_expected_values() -> None:
    """Verify weighted fidelity statistics on a small exact example."""

    effective_weights = torch.tensor([0.25, 0.75], dtype=torch.float32)
    step_fidelity = torch.tensor([1.0, 3.0], dtype=torch.float32)

    phi_mean, phi_var, phi_cv2 = compute_quality_metrics(
        effective_weights,
        step_fidelity,
        eps=DEFAULT_EPS,
    )

    assert torch.allclose(phi_mean, torch.tensor(2.5, dtype=torch.float32))
    assert torch.allclose(phi_var, torch.tensor(0.75, dtype=torch.float32))
    assert torch.allclose(phi_cv2, torch.tensor(0.12, dtype=torch.float32))


def test_compute_quality_metrics_raises_for_non_1d_effective_weights() -> None:
    """Verify validation rejects non-1D effective weights."""

    effective_weights = torch.zeros((1, 2), dtype=torch.float32)
    step_fidelity = torch.zeros(2, dtype=torch.float32)

    with pytest.raises(ValueError, match="effective_weights"):
        compute_quality_metrics(effective_weights, step_fidelity, eps=DEFAULT_EPS)


def test_compute_quality_metrics_raises_for_non_1d_step_fidelity() -> None:
    """Verify validation rejects non-1D fidelity values."""

    effective_weights = torch.zeros(2, dtype=torch.float32)
    step_fidelity = torch.zeros((1, 2), dtype=torch.float32)

    with pytest.raises(ValueError, match="step_fidelity"):
        compute_quality_metrics(effective_weights, step_fidelity, eps=DEFAULT_EPS)


def test_compute_quality_metrics_raises_for_shape_mismatch() -> None:
    """Verify validation rejects mismatched step counts."""

    effective_weights = torch.zeros(2, dtype=torch.float32)
    step_fidelity = torch.zeros(3, dtype=torch.float32)

    with pytest.raises(ValueError, match="same shape"):
        compute_quality_metrics(effective_weights, step_fidelity, eps=DEFAULT_EPS)


def test_compute_attributions_matches_expected_values() -> None:
    """Verify weighted attribution accumulation on a small exact example."""

    step_weights = torch.tensor([0.25, 0.75], dtype=torch.float32)
    step_grads = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    path_deltas = torch.tensor([[10.0, 20.0], [30.0, 40.0]], dtype=torch.float32)

    attributions = compute_attributions(step_weights, step_grads, path_deltas)

    expected_attributions = torch.tensor([70.0, 130.0], dtype=torch.float32)
    assert attributions.shape == (2,)
    assert torch.allclose(attributions, expected_attributions)


def test_compute_attributions_raises_for_non_1d_step_weights() -> None:
    """Verify validation rejects non-1D step weights."""

    step_weights = torch.zeros((1, 2), dtype=torch.float32)
    step_grads = torch.zeros((2, 2), dtype=torch.float32)
    path_deltas = torch.zeros((2, 2), dtype=torch.float32)

    with pytest.raises(ValueError, match="step_weights"):
        compute_attributions(step_weights, step_grads, path_deltas)


def test_compute_attributions_raises_for_low_rank_step_grads() -> None:
    """Verify validation rejects step gradients with rank below 2."""

    step_weights = torch.zeros(2, dtype=torch.float32)
    step_grads = torch.zeros(2, dtype=torch.float32)
    path_deltas = torch.zeros(2, dtype=torch.float32)

    with pytest.raises(ValueError, match="at least 2 dimensions"):
        compute_attributions(step_weights, step_grads, path_deltas)


def test_compute_attributions_raises_for_mismatched_shapes() -> None:
    """Verify validation rejects mismatched gradient and delta shapes."""

    step_weights = torch.zeros(2, dtype=torch.float32)
    step_grads = torch.zeros((2, 2), dtype=torch.float32)
    path_deltas = torch.zeros((2, 3), dtype=torch.float32)

    with pytest.raises(ValueError, match="same shape"):
        compute_attributions(step_weights, step_grads, path_deltas)


def test_compute_attributions_raises_for_step_count_mismatch() -> None:
    """Verify validation rejects inconsistent numbers of steps."""

    step_weights = torch.zeros(3, dtype=torch.float32)
    step_grads = torch.zeros((2, 2), dtype=torch.float32)
    path_deltas = torch.zeros((2, 2), dtype=torch.float32)

    with pytest.raises(ValueError, match="num_steps"):
        compute_attributions(step_weights, step_grads, path_deltas)


def test_rescale_for_completeness_matches_expected_values() -> None:
    """Verify global completeness rescaling on a small exact example."""

    attributions = torch.tensor([2.0, 3.0], dtype=torch.float32)
    input_score_delta = torch.tensor(10.0, dtype=torch.float32)

    rescaled_attributions = rescale_for_completeness(
        attributions,
        input_score_delta,
        eps=DEFAULT_EPS,
    )

    expected_attributions = torch.tensor([4.0, 6.0], dtype=torch.float32)
    assert torch.allclose(rescaled_attributions, expected_attributions)


def test_rescale_for_completeness_raises_for_empty_attributions() -> None:
    """Verify validation rejects empty attribution tensors."""

    attributions = torch.empty((0,), dtype=torch.float32)
    input_score_delta = torch.tensor(1.0, dtype=torch.float32)

    with pytest.raises(ValueError, match="non-empty"):
        rescale_for_completeness(attributions, input_score_delta, eps=DEFAULT_EPS)


def test_rescale_for_completeness_raises_for_non_scalar_input_score_delta() -> None:
    """Verify validation rejects non-scalar score deltas."""

    attributions = torch.tensor([2.0, 3.0], dtype=torch.float32)
    input_score_delta = torch.tensor([10.0], dtype=torch.float32)

    with pytest.raises(ValueError, match="scalar tensor"):
        rescale_for_completeness(attributions, input_score_delta, eps=DEFAULT_EPS)


def test_compute_completeness_error_matches_zero_example() -> None:
    """Verify signed completeness error on a zero-error example."""

    attributions = torch.tensor([4.0, 6.0], dtype=torch.float32)
    input_score_delta = torch.tensor(10.0, dtype=torch.float32)

    completeness_error = compute_completeness_error(attributions, input_score_delta)

    assert torch.allclose(
        completeness_error,
        torch.tensor(0.0, dtype=torch.float32),
    )


def test_compute_completeness_error_preserves_sign() -> None:
    """Verify the completeness-error primitive keeps the signed mismatch."""

    attributions = torch.tensor([3.0, 6.0], dtype=torch.float32)
    input_score_delta = torch.tensor(10.0, dtype=torch.float32)

    completeness_error = compute_completeness_error(attributions, input_score_delta)

    assert torch.allclose(
        completeness_error,
        torch.tensor(-1.0, dtype=torch.float32),
    )


def test_compute_completeness_error_raises_for_empty_attributions() -> None:
    """Verify validation rejects empty attribution tensors."""

    attributions = torch.empty((0,), dtype=torch.float32)
    input_score_delta = torch.tensor(1.0, dtype=torch.float32)

    with pytest.raises(ValueError, match="non-empty"):
        compute_completeness_error(attributions, input_score_delta)


def test_compute_completeness_error_raises_for_non_scalar_input_score_delta() -> None:
    """Verify validation rejects non-scalar score deltas."""

    attributions = torch.tensor([2.0, 3.0], dtype=torch.float32)
    input_score_delta = torch.tensor([10.0], dtype=torch.float32)

    with pytest.raises(ValueError, match="scalar tensor"):
        compute_completeness_error(attributions, input_score_delta)


def test_evaluate_path_scores_matches_expected_values() -> None:
    """Verify one target score is returned for each path point."""

    model = DeterministicLinearModel()
    path_points = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, 2.0],
            [2.0, 4.0],
        ],
        dtype=torch.float32,
    )
    target_index = 1

    step_scores = evaluate_path_scores(model, path_points, target_index)

    expected_step_scores = torch.tensor([1.0, 9.0, 17.0], dtype=torch.float32)
    assert step_scores.shape == (3,)
    assert torch.allclose(step_scores, expected_step_scores)


def test_evaluate_path_scores_raises_for_low_rank_path_points() -> None:
    """Verify validation rejects path tensors with rank below 2."""

    model = DeterministicLinearModel()
    path_points = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32)

    with pytest.raises(ValueError, match="at least 2 dimensions"):
        evaluate_path_scores(model, path_points, target_index=1)


def test_evaluate_path_scores_raises_for_too_few_path_points() -> None:
    """Verify validation rejects a path tensor with fewer than two points."""

    model = DeterministicLinearModel()
    path_points = torch.tensor([[0.0, 0.0]], dtype=torch.float32)

    with pytest.raises(ValueError, match="at least 2 path points"):
        evaluate_path_scores(model, path_points, target_index=1)


def test_compute_path_gradients_matches_expected_values() -> None:
    """Verify gradients are extracted for the first ``num_steps`` path points."""

    model = DeterministicLinearModel()
    path_points = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, 2.0],
            [2.0, 4.0],
        ],
        dtype=torch.float32,
    )
    target_index = 1

    step_grads = compute_path_gradients(model, path_points, target_index)

    expected_step_grads = torch.tensor(
        [
            [2.0, 3.0],
            [2.0, 3.0],
        ],
        dtype=torch.float32,
    )
    assert step_grads.shape == (2, 2)
    assert torch.allclose(step_grads, expected_step_grads)


def test_compute_path_gradients_raises_for_low_rank_path_points() -> None:
    """Verify validation rejects path tensors with rank below 2."""

    model = DeterministicLinearModel()
    path_points = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32)

    with pytest.raises(ValueError, match="at least 2 dimensions"):
        compute_path_gradients(model, path_points, target_index=1)


def test_compute_path_gradients_raises_for_too_few_path_points() -> None:
    """Verify validation rejects a path tensor with fewer than two points."""

    model = DeterministicLinearModel()
    path_points = torch.tensor([[0.0, 0.0]], dtype=torch.float32)

    with pytest.raises(ValueError, match="at least 2 path points"):
        compute_path_gradients(model, path_points, target_index=1)
