"""Interface tests for implemented evaluation-layer primitives."""

from __future__ import annotations

import importlib

import pytest

pytest.importorskip("torch")

from least_action_ig.evaluation import (
    compute_path_gradients as reexported_compute_path_gradients,
    evaluate_path_scores as reexported_evaluate_path_scores,
)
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


def test_modules_import_successfully() -> None:
    """Import only the modules touched by this prompt."""

    module_names = [
        "least_action_ig.evaluation",
        "least_action_ig.evaluation.path_eval",
        "least_action_ig.metrics.quality",
        "least_action_ig.metrics.completeness",
        "least_action_ig.utils.numerical",
    ]

    for module_name in module_names:
        assert importlib.import_module(module_name) is not None


def test_required_primitive_functions_exist() -> None:
    """Verify the implemented primitive functions are present with exact names."""

    required_functions = {
        "compute_effective_weights": compute_effective_weights,
        "compute_quality_metrics": compute_quality_metrics,
        "compute_attributions": compute_attributions,
        "rescale_for_completeness": rescale_for_completeness,
        "compute_completeness_error": compute_completeness_error,
        "evaluate_path_scores": evaluate_path_scores,
        "compute_path_gradients": compute_path_gradients,
    }

    for expected_name, required_function in required_functions.items():
        assert callable(required_function)
        assert required_function.__name__ == expected_name


def test_default_eps_exists() -> None:
    """Verify the shared numerical constant remains explicit."""

    assert DEFAULT_EPS == 1e-8


def test_evaluation_package_reexports_public_functions() -> None:
    """Verify the evaluation package re-exports the two public functions."""

    assert reexported_evaluate_path_scores is evaluate_path_scores
    assert reexported_compute_path_gradients is compute_path_gradients
