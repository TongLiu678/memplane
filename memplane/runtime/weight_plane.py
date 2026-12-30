"""Module 1: Dual-Track Zero-Copy Weight Plane (read-only base + CoW versioned LoRA)."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ImmutableBaseTrack:
    """Descriptor for the single shared, read-only packed base weight plane."""

    model_name: str
    quant_format: str
    num_params: int
    bytes_per_param: float
    zero_copy_shared: bool = True
    variable_bitrate_track: Any = None

    @property
    def packed_bytes(self) -> int:
        if self.variable_bitrate_track is not None:
            return int(self.variable_bitrate_track.total_payload_bytes)
        return int(round(self.num_params * self.bytes_per_param))

    @property
    def fp16_bytes(self) -> int:
        return int(self.num_params * 2)


@dataclass(frozen=True)
class VersionedDeltaHandle:
    """Copy-on-Write immutable snapshot of low-rank adapter matrices (A, B)."""

    version: int
    rank: int
    adapters: dict[str, tuple[np.ndarray, np.ndarray]]
    created_at: float = field(default_factory=time.time)

    def delta_bytes(self) -> int:
        total = 0
        for a, b in self.adapters.values():
            total += int(a.nbytes + b.nbytes)
        return total

    def layer_names(self) -> list[str]:
        return list(self.adapters.keys())


class DualTrackWeightPlane:
    """Manages one immutable base track plus a ref-counted ring of versioned deltas."""

    def __init__(self, base_track: ImmutableBaseTrack, max_retained_versions: int = 16) -> None:
        if max_retained_versions < 2:
            raise ValueError("max_retained_versions must be >= 2")
        self.base_track = base_track
        self.max_retained_versions = max_retained_versions
        self._lock = threading.Lock()
        self._versions: dict[int, VersionedDeltaHandle] = {}
        self._version_order: deque[int] = deque()
        self._refcounts: dict[int, int] = {}
        self._latest_version: int = -1

        self.total_delta_sync_bytes: int = 0
        self.equivalent_full_sync_bytes: int = 0
        self.num_publishes: int = 0

    @property
    def latest_version(self) -> int:
        with self._lock:
            return self._latest_version

    def resident_copies(self) -> int:
        """Base track is always stored exactly once (zero-copy shared)."""
        return 1

    def publish_delta(
        self,
        adapters: dict[str, tuple[np.ndarray, np.ndarray]],
        rank: int,
    ) -> VersionedDeltaHandle:
        """Atomically snapshot adapters as a read-only CoW VersionedDeltaHandle."""
        frozen: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, (a, b) in adapters.items():
            a_copy = np.array(a, copy=True)
            b_copy = np.array(b, copy=True)
            a_copy.setflags(write=False)
            b_copy.setflags(write=False)
            frozen[name] = (a_copy, b_copy)

        with self._lock:
            new_version = self._latest_version + 1
            handle = VersionedDeltaHandle(version=new_version, rank=rank, adapters=frozen)
            self._versions[new_version] = handle
            self._version_order.append(new_version)
            self._refcounts[new_version] = 0
            self._latest_version = new_version
            self.num_publishes += 1
            self.total_delta_sync_bytes += handle.delta_bytes()
            self.equivalent_full_sync_bytes += self.base_track.packed_bytes
            self._evict_unreferenced_locked()
            return handle

    def acquire_version(self, version: int | None = None) -> VersionedDeltaHandle:
        """Pin and return a delta handle (latest if version is None)."""
        with self._lock:
            target = self._latest_version if version is None else version
            if target not in self._versions:
                raise KeyError(f"Delta version {target} is not available (latest={self._latest_version})")
            self._refcounts[target] += 1
            return self._versions[target]

    def release_version(self, version: int) -> None:
        """Decrement ref-count for a previously acquired delta handle."""
        with self._lock:
            if version not in self._refcounts:
                raise KeyError(f"Delta version {version} is unknown")
            if self._refcounts[version] <= 0:
                raise RuntimeError(f"Delta version {version} ref-count underflow")
            self._refcounts[version] -= 1
            self._evict_unreferenced_locked()

    def _evict_unreferenced_locked(self) -> None:
        while len(self._version_order) > self.max_retained_versions:
            oldest = self._version_order[0]
            if oldest == self._latest_version or self._refcounts.get(oldest, 0) > 0:
                # Try scanning for any other evictable older version
                evicted = False
                for v in list(self._version_order):
                    if v != self._latest_version and self._refcounts.get(v, 0) == 0:
                        self._version_order.remove(v)
                        self._versions.pop(v, None)
                        self._refcounts.pop(v, None)
                        evicted = True
                        break
                if not evicted:
                    break
            else:
                self._version_order.popleft()
                self._versions.pop(oldest, None)
                self._refcounts.pop(oldest, None)

    def sync_savings_ratio(self) -> float:
        """Factor by which delta sync reduces traffic vs full-weight broadcast."""
        if self.total_delta_sync_bytes <= 0:
            return 0.0
        return self.equivalent_full_sync_bytes / self.total_delta_sync_bytes

    def retained_versions(self) -> list[int]:
        with self._lock:
            return list(self._version_order)
