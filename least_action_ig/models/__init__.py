"""Model helpers for the least-action IG scaffold."""

from .resnet import build_resnet50_model
from .score import compute_target_score

__all__ = ["build_resnet50_model", "compute_target_score"]
