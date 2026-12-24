"""Phase 3 hardware projection model from Phase 1 JSONL traces."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from memplane.modeling.hardware_proj import (
        HARDWARE_PROFILES,
        HardwareProfile,
        project_records,
    )

__all__ = ["HARDWARE_PROFILES", "HardwareProfile", "project_records"]


def __getattr__(name: str) -> Any:
    """PEP 562 lazy import to avoid RuntimeWarning when running `python -m memplane.modeling.hardware_proj`."""
    if name in __all__:
        from memplane.modeling import hardware_proj

        return getattr(hardware_proj, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
