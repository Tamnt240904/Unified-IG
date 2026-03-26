"""CLI stub for running a single attribution method."""

from __future__ import annotations

import argparse
from typing import Sequence, cast

from least_action_ig.canonical_names import METHOD_NAMES
from least_action_ig.experiments.configs import build_default_experiment_config
from least_action_ig.types import MethodName


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the single-method runner."""

    parser = argparse.ArgumentParser(description="Run one least-action IG method.")
    parser.add_argument("--method-name", default="ig", help="Canonical method name.")
    parser.add_argument("--target-index", type=int, default=0, help="Target class index.")
    parser.add_argument("--device", default="cpu", help="Torch device string.")
    parser.add_argument("--num-steps", type=int, default=64, help="Number of path steps.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Build a default experiment config for a single-method CLI invocation."""

    parsed_args = parse_args(argv)
    if parsed_args.method_name not in METHOD_NAMES:
        raise ValueError(
            f"Unsupported method_name {parsed_args.method_name!r}. "
            f"Expected one of {METHOD_NAMES}."
        )

    experiment_config = build_default_experiment_config()
    experiment_config.device = parsed_args.device
    experiment_config.path.num_steps = parsed_args.num_steps
    experiment_config.method.method_name = cast(MethodName, parsed_args.method_name)
    experiment_config.method.target_index = parsed_args.target_index

    raise NotImplementedError("CLI execution is not implemented yet.")


if __name__ == "__main__":
    main()
