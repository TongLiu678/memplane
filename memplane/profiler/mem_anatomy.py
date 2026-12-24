"""M2 HBM and Host DRAM memory anatomy and fragmentation tracker."""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

from memplane.profiler.schema import MemorySnapshot

try:
    import torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional GPU dependency
    torch = None


def _read_host_memory() -> tuple[int, int]:
    """Return (host_rss_bytes, host_total_bytes) without external dependencies."""
    rss_bytes = 0
    total_bytes = 0

    # Linux /proc/meminfo & /proc/self/status (Colab and servers)
    if Path("/proc/self/status").exists():
        try:
            for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        rss_bytes = int(parts[1]) * 1024
                        break
        except OSError:
            pass

    if Path("/proc/meminfo").exists():
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        total_bytes = int(parts[1]) * 1024
                        break
        except OSError:
            pass

    # Cross-platform fallback for RSS (macOS ru_maxrss is bytes; Linux is KiB)
    if rss_bytes == 0:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_bytes = int(ru) if sys.platform == "darwin" else int(ru) * 1024

    if total_bytes == 0:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            total_bytes = int(pages) * int(page_size)
        except (ValueError, OSError, AttributeError):
            total_bytes = 0

    return rss_bytes, total_bytes


class MemoryAnatomyTracker:
    """Tracks CUDA memory, host RSS, fragmentation, and registered state components."""

    def __init__(self, device: int | str | None = None) -> None:
        self.device = device
        self._components: dict[str, int] = {}
        self._base_weight_copies: int = 1
        self._cuda_override: tuple[int, int, int] | None = None

    def register_component(self, name: str, nbytes: int) -> None:
        """Register explicit byte footprint for a logical component."""
        self._components[name] = max(0, int(nbytes))

    def set_base_weight_copies(self, copies: int) -> None:
        """Record how many physical copies of base weights reside in memory."""
        self._base_weight_copies = max(0, int(copies))

    def set_simulated_cuda_bytes(self, allocated: int, reserved: int, peak: int | None = None) -> None:
        """Override CUDA readings for dry-run simulations or CPU tests."""
        alloc = max(0, int(allocated))
        res = max(alloc, int(reserved))
        pk = max(res, int(peak)) if peak is not None else res
        self._cuda_override = (alloc, res, pk)

    def clear_simulated_cuda_bytes(self) -> None:
        self._cuda_override = None

    def reset(self) -> None:
        self._components.clear()
        self._base_weight_copies = 1
        self._cuda_override = None

    def _read_cuda_bytes(self) -> tuple[int, int, int]:
        if self._cuda_override is not None:
            return self._cuda_override
        if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available():
            dev = self.device if self.device is not None else torch.cuda.current_device()
            return (
                int(torch.cuda.memory_allocated(dev)),
                int(torch.cuda.memory_reserved(dev)),
                int(torch.cuda.max_memory_allocated(dev)),
            )
        return (0, 0, 0)

    def snapshot(self) -> MemorySnapshot:
        cuda_alloc, cuda_res, cuda_peak = self._read_cuda_bytes()
        host_rss, host_total = _read_host_memory()
        return MemorySnapshot(
            timestamp_s=time.time(),
            cuda_allocated_bytes=cuda_alloc,
            cuda_reserved_bytes=cuda_res,
            cuda_peak_bytes=cuda_peak,
            host_rss_bytes=host_rss,
            host_total_bytes=host_total,
            base_weights_bytes=self._components.get("base_weights", 0),
            kv_cache_bytes=self._components.get("kv_cache", 0),
            activations_bytes=self._components.get("activations", 0),
            optimizer_states_bytes=self._components.get("optimizer_states", 0),
            base_weight_copies=self._base_weight_copies,
            components=dict(self._components),
        )

    def dump_cuda_snapshot(self, out_path: str | os.PathLike[str]) -> bool:
        """Best-effort CUDA allocator snapshot dump for offline visualization."""
        if torch is None or not hasattr(torch, "cuda") or not torch.cuda.is_available():
            return False
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            snap: Any = torch.cuda.memory_snapshot()
            path.write_text(json.dumps(snap), encoding="utf-8")
            return True
        except Exception:
            return False
