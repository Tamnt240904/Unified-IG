"""Backbone construction stubs."""

from __future__ import annotations

import torch


def build_resnet50_model(pretrained: bool = True) -> torch.nn.Module:
    """Build the only supported backbone in the initial scaffold: ResNet-50.

    Args:
        pretrained: Whether the future implementation should request pretrained weights.

    Returns:
        PyTorch module placeholder for a ResNet-50 backbone.

    Note:
        This is an intentional scaffold stub.
    """

    raise NotImplementedError("ResNet-50 model construction is not implemented yet.")


__all__ = ["build_resnet50_model"]
