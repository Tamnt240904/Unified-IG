"""Evaluation primitives for model-based path scoring and gradients."""

from .path_eval import compute_path_gradients, evaluate_path_scores

__all__ = ["compute_path_gradients", "evaluate_path_scores"]
