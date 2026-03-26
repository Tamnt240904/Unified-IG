"""Public package surface for the least-action IG scaffold."""

from .canonical_names import (
    ATTRIBUTION_RESULT_KEYS,
    BASELINE_MODES,
    METHOD_NAMES,
    get_attribution_result_keys,
    is_valid_baseline_mode,
    is_valid_method_name,
)
from .config import (
    ExperimentConfig,
    MeasureOptConfig,
    MethodConfig,
    ModelConfig,
    PathConfig,
    PathOptConfig,
)
from .types import AttributionResult, BaselineMode, MethodName

__all__ = [
    "ATTRIBUTION_RESULT_KEYS",
    "BASELINE_MODES",
    "METHOD_NAMES",
    "AttributionResult",
    "BaselineMode",
    "ExperimentConfig",
    "MeasureOptConfig",
    "MethodConfig",
    "MethodName",
    "ModelConfig",
    "PathConfig",
    "PathOptConfig",
    "get_attribution_result_keys",
    "is_valid_baseline_mode",
    "is_valid_method_name",
]
