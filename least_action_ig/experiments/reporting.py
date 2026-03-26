"""Reporting stubs for experiment outputs."""

from __future__ import annotations

from least_action_ig.types import AttributionResult


def summarize_results(results: list[AttributionResult]) -> dict[str, float]:
    """Summarize experiment results into scalar metrics for reporting.

    Args:
        results: Attribution result payloads collected from experiments.

    Returns:
        Dictionary of scalar summary metrics.

    Note:
        This is an intentional scaffold stub.
    """

    raise NotImplementedError("Result summarization is not implemented yet.")


def format_results_table(results: list[AttributionResult]) -> str:
    """Format experiment results as a human-readable table string.

    Args:
        results: Attribution result payloads collected from experiments.

    Returns:
        Table-formatted string for future CLI reporting.

    Note:
        This is an intentional scaffold stub.
    """

    raise NotImplementedError("Result-table formatting is not implemented yet.")


__all__ = ["format_results_table", "summarize_results"]
