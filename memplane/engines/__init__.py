"""Phase 2 execution engines: SGLang rollout adapter, mlx-lm FTQ streamer, and MemPlaneUnifiedEngine."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from memplane.engines.sglang_adapter import (
    LocalReferenceRolloutBackend,
    RolloutBackend,
    RolloutGroupResult,
    SGLangRolloutAdapter,
)
from memplane.engines.unified_engine import EngineConfig, MemPlaneUnifiedEngine

if TYPE_CHECKING:
    from memplane.engines.mlx_ftq_streamer import (
        MLX_AVAILABLE,
        EdgeStreamReport,
        MlxFtqNVMeStreamer,
        sensitivities_to_ftq_plan,
    )

_LAZY_EXPORTS = (
    "EdgeStreamReport",
    "MLX_AVAILABLE",
    "MlxFtqNVMeStreamer",
    "sensitivities_to_ftq_plan",
)

__all__ = [
    "EdgeStreamReport",
    "EngineConfig",
    "LocalReferenceRolloutBackend",
    "MLX_AVAILABLE",
    "MemPlaneUnifiedEngine",
    "MlxFtqNVMeStreamer",
    "RolloutBackend",
    "RolloutGroupResult",
    "SGLangRolloutAdapter",
    "sensitivities_to_ftq_plan",
]


def __getattr__(name: str) -> Any:
    """Lazy-load optional FTQ streamer so trimmed exports without async_io_backend remain importable."""
    if name in _LAZY_EXPORTS:
        from memplane.engines import mlx_ftq_streamer

        return getattr(mlx_ftq_streamer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
