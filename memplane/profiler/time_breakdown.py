"""M1 per-step phase timing and straggler tail bubble analyzer."""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from memplane.profiler.schema import PhaseTiming

try:
    import torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional GPU dependency
    torch = None

VALID_PHASES: tuple[str, ...] = (
    "rollout_decode_ms",
    "straggler_bubble_ms",
    "weight_sync_repack_ms",
    "redundant_prefill_ms",
    "forward_ms",
    "backward_ms",
    "optimizer_offload_ms",
    "other_ms",
)

_PHASE_ALIASES: dict[str, str] = {
    "rollout": "rollout_decode_ms",
    "rollout_decode": "rollout_decode_ms",
    "decode": "rollout_decode_ms",
    "straggler": "straggler_bubble_ms",
    "bubble": "straggler_bubble_ms",
    "weight_sync": "weight_sync_repack_ms",
    "repack": "weight_sync_repack_ms",
    "weight_sync_repack": "weight_sync_repack_ms",
    "redundant_prefill": "redundant_prefill_ms",
    "prefill": "redundant_prefill_ms",
    "forward": "forward_ms",
    "fwd": "forward_ms",
    "backward": "backward_ms",
    "bwd": "backward_ms",
    "optimizer": "optimizer_offload_ms",
    "offload": "optimizer_offload_ms",
    "optimizer_offload": "optimizer_offload_ms",
    "other": "other_ms",
}


def compute_straggler_bubble_ms(seq_finish_times_ms: Sequence[float]) -> float:
    """Compute rollout group tail-bubble overhead: max(t) - mean(t)."""
    if len(seq_finish_times_ms) <= 1:
        return 0.0
    max_t = max(seq_finish_times_ms)
    mean_t = sum(seq_finish_times_ms) / len(seq_finish_times_ms)
    return max(0.0, float(max_t - mean_t))


class PhaseTimer:
    """Context-manager timer using CUDA Events when available, else perf_counter."""

    def __init__(self, use_cuda: bool | None = None, use_nvtx: bool = False) -> None:
        cuda_available = bool(torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available())
        self.use_cuda = cuda_available if use_cuda is None else (use_cuda and cuda_available)
        self.use_nvtx = use_nvtx and self.use_cuda
        self._totals: dict[str, float] = {name: 0.0 for name in VALID_PHASES}

    def _canonical_name(self, name: str) -> str:
        if name in self._totals:
            return name
        if name in _PHASE_ALIASES:
            return _PHASE_ALIASES[name]
        return "other_ms"

    def add_ms(self, name: str, elapsed_ms: float) -> None:
        key = self._canonical_name(name)
        self._totals[key] += max(0.0, float(elapsed_ms))

    def reset(self) -> None:
        for k in self._totals:
            self._totals[k] = 0.0

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        key = self._canonical_name(name)
        if self.use_nvtx and torch is not None:
            torch.cuda.nvtx.range_push(key)
        if self.use_cuda and torch is not None:
            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)
            start_evt.record()
            try:
                yield
            finally:
                end_evt.record()
                torch.cuda.synchronize()
                elapsed_ms = float(start_evt.elapsed_time(end_evt))
                self._totals[key] += max(0.0, elapsed_ms)
                if self.use_nvtx:
                    torch.cuda.nvtx.range_pop()
        else:
            t0 = time.perf_counter()
            try:
                yield
            finally:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._totals[key] += max(0.0, elapsed_ms)

    def to_phase_timing(self) -> PhaseTiming:
        return PhaseTiming(**self._totals)

    def as_dict(self) -> dict[str, Any]:
        return self.to_phase_timing().to_dict()
