"""Thin helpers around experiment configuration dataclasses."""

from __future__ import annotations

from least_action_ig.config import ExperimentConfig


def build_default_experiment_config() -> ExperimentConfig:
    """Build a default experiment configuration for CLI and tests."""

    return ExperimentConfig()


__all__ = ["build_default_experiment_config"]
