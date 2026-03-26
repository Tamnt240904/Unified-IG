"""CLI stub for running an experiment suite."""

from __future__ import annotations

import argparse
from typing import Sequence

from least_action_ig.experiments.configs import build_default_experiment_config


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the experiment-suite runner."""

    parser = argparse.ArgumentParser(description="Run a least-action IG experiment suite.")
    parser.add_argument("--device", default="cpu", help="Torch device string.")
    parser.add_argument("--num-steps", type=int, default=64, help="Number of path steps.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for the run.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Build a default experiment config for an experiment-suite CLI invocation."""

    parsed_args = parse_args(argv)
    experiment_config = build_default_experiment_config()
    experiment_config.device = parsed_args.device
    experiment_config.path.num_steps = parsed_args.num_steps
    experiment_config.seed = parsed_args.seed

    raise NotImplementedError("Experiment CLI execution is not implemented yet.")


if __name__ == "__main__":
    main()
