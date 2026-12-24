"""Module 2: Cross-tier Unified Paged State Pool with Radix ref-counting & role transitions."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

_GEN_SEQ_MASK = (1 << 64) - 1
_PrefixIndexKey = tuple[str, int | None]


def _validate_kv_epoch(kv_epoch: int | None) -> int | None:
    if kv_epoch is None:
        return None
    if isinstance(kv_epoch, bool) or not isinstance(kv_epoch, int):
        raise TypeError(f"kv_epoch must be int or None, got {type(kv_epoch).__name__}")
    if kv_epoch < 0:
        raise ValueError("kv_epoch must be non-negative")
    return kv_epoch


def _validate_gen_seq(gen_seq: int) -> int:
    if isinstance(gen_seq, bool) or not isinstance(gen_seq, int):
        raise TypeError(f"gen_seq must be int, got {type(gen_seq).__name__}")
    if gen_seq < 0 or gen_seq > _GEN_SEQ_MASK:
        raise ValueError(f"gen_seq must be in [0, {_GEN_SEQ_MASK}], got {gen_seq}")
    return gen_seq


class PageTier(str, Enum):
    """Physical memory tiers managed by the unified page table."""

    HBM = "hbm"
    LOCAL_DRAM = "local_dram"
    CXL_EMULATED = "cxl_emulated"
    NVME_LOCAL = "nvme_local"
    NVME_SHARED_POOL = "nvme_shared_pool"


def default_ssd_tier_configs(
    *,
    hbm_bytes: int = 256 * 1024 * 1024,
    dram_bytes: int = 512 * 1024 * 1024,
    cxl_bytes: int = 1024 * 1024 * 1024,
    nvme_local_bytes: int = 4 * 1024 * 1024 * 1024,
    nvme_shared_bytes: int = 16 * 1024 * 1024 * 1024,
) -> dict[PageTier, "TierConfig"]:
    """Return a 5-tier config spanning HBM, DRAM, CXL, local NVMe, and shared NVMe-oF pool."""
    return {
        PageTier.HBM: TierConfig(capacity_bytes=hbm_bytes, bandwidth_gbps=2000.0, latency_us=0.3),
        PageTier.LOCAL_DRAM: TierConfig(capacity_bytes=dram_bytes, bandwidth_gbps=200.0, latency_us=0.1),
        PageTier.CXL_EMULATED: TierConfig(capacity_bytes=cxl_bytes, bandwidth_gbps=32.0, latency_us=0.4),
        PageTier.NVME_LOCAL: TierConfig(capacity_bytes=nvme_local_bytes, bandwidth_gbps=7.0, latency_us=80.0),
        PageTier.NVME_SHARED_POOL: TierConfig(capacity_bytes=nvme_shared_bytes, bandwidth_gbps=12.0, latency_us=180.0),
    }


class PageRole(str, Enum):
    """Logical role of a fixed-size physical page."""

    FREE = "free"
    KV_PREFIX = "kv_prefix"
    KV_GEN = "kv_gen"
    TRAIN_ACTIVATION = "train_activation"
    GRAD_BUFFER = "grad_buffer"


@dataclass(frozen=True)
class TierConfig:
    """Capacity and latency/bandwidth profile for a memory tier."""

    capacity_bytes: int
    bandwidth_gbps: float
    latency_us: float


@dataclass
class _PageEntry:
    page_id: int
    tier: PageTier
    role: PageRole = PageRole.FREE
    refcount: int = 0
    prefix_key: str | None = None
    kv_epoch: int | None = None
    gen_seq: int = 0


class UnifiedPagedStatePool:
    """Fixed-size page pool spanning HBM / Local DRAM / CXL-emulated memory.

    Supports:
    - Radix-style shared prompt prefix ref-counting (`alloc_prefix`, `fork_prefix`)
      with optional/opt-in `kv_epoch` key qualification (Inv-1 / EC-2)
    - Monotonic 64-bit `gen_seq` incarnation counters for ABA-safe role transitions
      and releases (Inv-3 / EC-4)
    - Zero-copy role transitions (`KV_GEN` -> `TRAIN_ACTIVATION`) tracking avoided re-prefill bytes
    - Cross-tier page migration with exact transfer byte & emulated latency accounting
    """

    def __init__(
        self,
        tier_configs: dict[PageTier, TierConfig] | None = None,
        page_size_bytes: int = 2 * 1024 * 1024,
        *,
        require_kv_epoch: bool = False,
    ) -> None:
        if page_size_bytes <= 0:
            raise ValueError("page_size_bytes must be positive")
        self.page_size_bytes = page_size_bytes
        self.require_kv_epoch = bool(require_kv_epoch)
        if tier_configs is None:
            tier_configs = {
                PageTier.HBM: TierConfig(capacity_bytes=256 * 1024 * 1024, bandwidth_gbps=2000.0, latency_us=0.3),
                PageTier.LOCAL_DRAM: TierConfig(capacity_bytes=512 * 1024 * 1024, bandwidth_gbps=200.0, latency_us=0.1),
                PageTier.CXL_EMULATED: TierConfig(capacity_bytes=1024 * 1024 * 1024, bandwidth_gbps=32.0, latency_us=0.4),
            }
        self.tier_configs = dict(tier_configs)
        self._lock = threading.Lock()
        self._pages: dict[int, _PageEntry] = {}
        self._free_lists: dict[PageTier, list[int]] = {t: [] for t in self.tier_configs}
        self._prefix_index: dict[_PrefixIndexKey, list[int]] = {}
        self._next_gen_seq: int = 1

        pid = 0
        for tier, cfg in self.tier_configs.items():
            num_pages = max(0, cfg.capacity_bytes // self.page_size_bytes)
            for _ in range(num_pages):
                self._pages[pid] = _PageEntry(page_id=pid, tier=tier)
                self._free_lists[tier].append(pid)
                pid += 1

        # Telemetry counters
        self.avoided_reprefill_bytes: int = 0
        self.role_transitions: int = 0
        self.total_migration_bytes: int = 0
        self.total_emulated_latency_us: float = 0.0
        self.prefix_forks: int = 0
        self.total_prefetch_bytes: int = 0
        self.total_hidden_io_us: float = 0.0
        self.total_exposed_stall_us: float = 0.0

    def _resolve_kv_epoch(self, kv_epoch: int | None, *, required: bool) -> int | None:
        epoch = _validate_kv_epoch(kv_epoch)
        if epoch is None and required:
            raise ValueError("kv_epoch is required when require_kv_epoch=True")
        return epoch

    def _alloc_gen_seq_locked(self) -> int:
        if self._next_gen_seq > _GEN_SEQ_MASK:
            raise OverflowError("64-bit gen_seq counter exhausted")
        seq = self._next_gen_seq
        self._next_gen_seq += 1
        return seq

    def _alloc_raw_locked(
        self,
        count: int,
        tier: PageTier,
        role: PageRole,
        *,
        kv_epoch: int | None = None,
    ) -> list[int]:
        free = self._free_lists.get(tier, [])
        if len(free) < count:
            raise MemoryError(f"Tier {tier.value} out of pages: need {count}, free {len(free)}")
        if count > 0 and self._next_gen_seq + count - 1 > _GEN_SEQ_MASK:
            raise OverflowError("64-bit gen_seq counter exhausted")
        allocated: list[int] = []
        for _ in range(count):
            pid = free.pop()
            entry = self._pages[pid]
            entry.role = role
            entry.refcount = 1
            entry.prefix_key = None
            entry.kv_epoch = kv_epoch
            entry.gen_seq = self._alloc_gen_seq_locked()
            allocated.append(pid)
        return allocated

    def alloc_pages(
        self,
        num_pages: int,
        tier: PageTier = PageTier.HBM,
        role: PageRole = PageRole.KV_GEN,
        *,
        kv_epoch: int | None = None,
    ) -> list[int]:
        """Allocate unshared pages on a specific tier."""
        epoch = self._resolve_kv_epoch(
            kv_epoch,
            required=self.require_kv_epoch and role in (PageRole.KV_PREFIX, PageRole.KV_GEN),
        )
        with self._lock:
            return self._alloc_raw_locked(num_pages, tier, role, kv_epoch=epoch)

    def alloc_prefix(
        self,
        prefix_key: str,
        num_pages: int,
        tier: PageTier = PageTier.HBM,
        *,
        kv_epoch: int | None = None,
    ) -> list[int]:
        """Allocate or reuse a shared Radix prefix block.

        Prefixes are indexed by ``(prefix_key, kv_epoch)``. Leaving ``kv_epoch=None``
        preserves legacy caller behavior when ``require_kv_epoch=False``; passing
        distinct integer epochs isolates identical ``prefix_key`` strings (Inv-1 / EC-2).
        """
        epoch = self._resolve_kv_epoch(kv_epoch, required=self.require_kv_epoch)
        idx_key: _PrefixIndexKey = (prefix_key, epoch)
        with self._lock:
            if idx_key in self._prefix_index:
                pids = list(self._prefix_index[idx_key])
                for pid in pids:
                    self._pages[pid].refcount += 1
                self.prefix_forks += 1
                return pids

            pids = self._alloc_raw_locked(num_pages, tier, PageRole.KV_PREFIX, kv_epoch=epoch)
            for pid in pids:
                self._pages[pid].prefix_key = prefix_key
            self._prefix_index[idx_key] = list(pids)
            return pids

    def fork_prefix(
        self,
        prefix_key: str,
        *,
        kv_epoch: int | None = None,
    ) -> list[int]:
        """Increment ref-count on an existing shared prefix for a new rollout trajectory."""
        epoch = self._resolve_kv_epoch(kv_epoch, required=self.require_kv_epoch)
        idx_key: _PrefixIndexKey = (prefix_key, epoch)
        with self._lock:
            if idx_key not in self._prefix_index:
                raise KeyError(f"Prefix key {prefix_key!r} not found (kv_epoch={epoch!r})")
            pids = list(self._prefix_index[idx_key])
            for pid in pids:
                self._pages[pid].refcount += 1
            self.prefix_forks += 1
            return pids

    def get_gen_seqs(self, page_ids: Sequence[int]) -> dict[int, int]:
        """Return a snapshot mapping each ``page_id`` to its current 64-bit ``gen_seq``."""
        with self._lock:
            return {pid: self._pages[pid].gen_seq for pid in page_ids}

    def get_page_epochs(self, page_ids: Sequence[int]) -> dict[int, int | None]:
        """Return a snapshot mapping each ``page_id`` to its ``kv_epoch``."""
        with self._lock:
            return {pid: self._pages[pid].kv_epoch for pid in page_ids}

    def transition_role(
        self,
        page_ids: list[int],
        new_role: PageRole,
        *,
        requires_grad: bool = False,
        ref_only: bool = False,
        prefix_jvp: bool = False,
        expected_gen_seqs: Mapping[int, int] | None = None,
        expected_kv_epoch: int | None = None,
    ) -> int:
        """Zero-copy in-place role transition (e.g., KV_GEN -> TRAIN_ACTIVATION).

        Returns bytes spared from re-prefill when transitioning KV pages into training state.

        When transitioning ``KV_PREFIX`` or ``KV_GEN`` pages into ``TRAIN_ACTIVATION`` or
        ``GRAD_BUFFER`` with ``requires_grad=True``, callers must explicitly opt into a
        sound mode via ``ref_only=True`` (gradient-free reference pass) or
        ``prefix_jvp=True`` (prefix K/V Jacobian-vector products recomputed in backward);
        otherwise ``ValueError`` is raised before mutating any page (CE-1).

        When ``expected_gen_seqs`` is supplied, every page must match its captured 64-bit
        ``gen_seq`` incarnation counter before any page mutates (Inv-3 / EC-4 ABA guard).
        When ``expected_kv_epoch`` is supplied, every page must match that ``kv_epoch``.
        """
        exp_epoch = _validate_kv_epoch(expected_kv_epoch)
        avoided = 0
        with self._lock:
            for pid in page_ids:
                entry = self._pages[pid]
                if entry.role == PageRole.FREE:
                    raise ValueError(f"Cannot transition free page {pid}")
                if expected_gen_seqs is not None:
                    if pid not in expected_gen_seqs:
                        raise ValueError(f"Missing expected gen_seq for page {pid}")
                    exp_seq = _validate_gen_seq(expected_gen_seqs[pid])
                    if entry.gen_seq != exp_seq:
                        raise ValueError(
                            f"ABA generation mismatch for page {pid}: "
                            f"expected gen_seq={exp_seq}, actual={entry.gen_seq}"
                        )
                if exp_epoch is not None and entry.kv_epoch != exp_epoch:
                    raise ValueError(
                        f"kv_epoch mismatch for page {pid}: "
                        f"expected {exp_epoch}, actual {entry.kv_epoch}"
                    )
                if (
                    requires_grad
                    and not (ref_only or prefix_jvp)
                    and entry.role in (PageRole.KV_PREFIX, PageRole.KV_GEN)
                    and new_role in (PageRole.TRAIN_ACTIVATION, PageRole.GRAD_BUFFER)
                ):
                    raise ValueError(
                        f"Refusing zero-copy transition {entry.role.value} -> {new_role.value} "
                        f"for page {pid} with requires_grad=True: detached_prefix KV pages invert "
                        "gradients (CE-1); pass ref_only=True or prefix_jvp=True."
                    )
            for pid in page_ids:
                entry = self._pages[pid]
                if entry.role in (PageRole.KV_PREFIX, PageRole.KV_GEN) and new_role in (
                    PageRole.TRAIN_ACTIVATION,
                    PageRole.GRAD_BUFFER,
                ):
                    avoided += self.page_size_bytes
                entry.role = new_role
                self.role_transitions += 1
            self.avoided_reprefill_bytes += avoided
        return avoided

    def migrate_pages(self, page_ids: list[int], target_tier: PageTier) -> tuple[int, float]:
        """Migrate pages to target_tier and return (bytes_transferred, emulated_latency_us)."""
        if target_tier not in self.tier_configs:
            raise ValueError(f"Unknown tier: {target_tier}")
        with self._lock:
            if not page_ids:
                return (0, 0.0)
            unique_ids: list[int] = []
            seen: set[int] = set()
            for pid in page_ids:
                entry = self._pages[pid]
                if entry.role == PageRole.FREE:
                    raise ValueError(f"Cannot migrate free page {pid}")
                if pid not in seen:
                    seen.add(pid)
                    unique_ids.append(pid)
            # Determine unique pages that actually move
            moving = [pid for pid in unique_ids if self._pages[pid].tier != target_tier]
            if not moving:
                return (0, 0.0)
            target_free = self._free_lists[target_tier]
            if len(target_free) < len(moving):
                raise MemoryError(
                    f"Target tier {target_tier.value} lacks capacity: need {len(moving)}, free {len(target_free)}"
                )

            total_latency_us = 0.0
            transferred_bytes = 0
            target_cfg = self.tier_configs[target_tier]
            for pid in moving:
                entry = self._pages[pid]
                src_cfg = self.tier_configs[entry.tier]
                # Swap a physical free slot on target_tier back to entry.tier
                free_slot = target_free.pop()
                self._pages[free_slot].tier = entry.tier
                self._free_lists[entry.tier].append(free_slot)
                entry.tier = target_tier

                bottleneck_gbps = max(1e-6, min(src_cfg.bandwidth_gbps, target_cfg.bandwidth_gbps))
                transfer_us = (self.page_size_bytes / (bottleneck_gbps * 1e9)) * 1e6
                total_latency_us += src_cfg.latency_us + target_cfg.latency_us + transfer_us
                transferred_bytes += self.page_size_bytes

            self.total_migration_bytes += transferred_bytes
            self.total_emulated_latency_us += total_latency_us
            return (transferred_bytes, total_latency_us)

    def prefetch_pages(
        self,
        page_ids: list[int],
        target_tier: PageTier,
        lookahead_window_us: float,
    ) -> tuple[int, float, float]:
        """Prefetch pages into ``target_tier`` and account hidden vs. exposed I/O stall.

        Returns ``(transferred_bytes, io_latency_us, exposed_stall_us)``.
        """
        if lookahead_window_us < 0.0:
            raise ValueError("lookahead_window_us must be non-negative")
        transferred_bytes, io_latency_us = self.migrate_pages(page_ids, target_tier)
        hidden_us = min(io_latency_us, lookahead_window_us)
        exposed_stall_us = max(0.0, io_latency_us - lookahead_window_us)
        with self._lock:
            self.total_prefetch_bytes += transferred_bytes
            self.total_hidden_io_us += hidden_us
            self.total_exposed_stall_us += exposed_stall_us
        return (transferred_bytes, io_latency_us, exposed_stall_us)

    def release(
        self,
        page_ids: list[int],
        *,
        expected_gen_seqs: Mapping[int, int] | None = None,
    ) -> int:
        """Decrement ref-count on pages and return those reaching zero to their free lists.

        When ``expected_gen_seqs`` is supplied, all pages are validated before any ref-count
        is decremented so a stale handle cannot release a recycled page (Inv-3 / EC-4).
        Reclaiming a page increments its monotonic 64-bit ``gen_seq``.
        """
        freed = 0
        with self._lock:
            if expected_gen_seqs is not None:
                counts: dict[int, int] = {}
                for pid in page_ids:
                    entry = self._pages[pid]
                    if pid not in expected_gen_seqs:
                        raise ValueError(f"Missing expected gen_seq for page {pid}")
                    exp_seq = _validate_gen_seq(expected_gen_seqs[pid])
                    if entry.gen_seq != exp_seq:
                        raise ValueError(
                            f"ABA generation mismatch for page {pid}: "
                            f"expected gen_seq={exp_seq}, actual={entry.gen_seq}"
                        )
                    counts[pid] = counts.get(pid, 0) + 1
                for pid, dec in counts.items():
                    if self._pages[pid].refcount < dec:
                        raise RuntimeError(f"Double free detected on page {pid}")
            else:
                counts = {}
                for pid in page_ids:
                    counts[pid] = counts.get(pid, 0) + 1
            pending_frees = sum(1 for pid, dec in counts.items() if self._pages[pid].refcount == dec)
            if pending_frees > 0 and self._next_gen_seq + pending_frees - 1 > _GEN_SEQ_MASK:
                raise OverflowError("64-bit gen_seq counter exhausted")
            for pid in page_ids:
                entry = self._pages[pid]
                if entry.refcount <= 0:
                    raise RuntimeError(f"Double free detected on page {pid}")
                entry.refcount -= 1
                if entry.refcount == 0:
                    if entry.prefix_key is not None:
                        self._prefix_index.pop((entry.prefix_key, entry.kv_epoch), None)
                        entry.prefix_key = None
                    entry.kv_epoch = None
                    entry.role = PageRole.FREE
                    entry.gen_seq = self._alloc_gen_seq_locked()
                    self._free_lists[entry.tier].append(pid)
                    freed += 1
        return freed

    def stats(self) -> dict[str, object]:
        with self._lock:
            per_tier = {
                tier.value: {
                    "total_pages": sum(1 for p in self._pages.values() if p.tier == tier),
                    "free_pages": len(self._free_lists[tier]),
                    "used_pages": sum(
                        1 for p in self._pages.values() if p.tier == tier and p.role != PageRole.FREE
                    ),
                }
                for tier in self.tier_configs
            }
            return {
                "page_size_bytes": self.page_size_bytes,
                "require_kv_epoch": self.require_kv_epoch,
                "next_gen_seq": self._next_gen_seq,
                "per_tier": per_tier,
                "active_prefixes": len(self._prefix_index),
                "prefix_forks": self.prefix_forks,
                "role_transitions": self.role_transitions,
                "avoided_reprefill_bytes": self.avoided_reprefill_bytes,
                "total_migration_bytes": self.total_migration_bytes,
                "total_emulated_latency_us": self.total_emulated_latency_us,
                "total_prefetch_bytes": self.total_prefetch_bytes,
                "total_hidden_io_us": self.total_hidden_io_us,
                "total_exposed_stall_us": self.total_exposed_stall_us,
            }
