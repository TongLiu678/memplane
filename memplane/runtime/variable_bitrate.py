"""Variable-bitrate (FTQ-style) 4 KiB extent packing, IO-aware allocation, and KV compaction.

Provides pure-Python / NumPy primitives with zero external dependencies for:
1. The 57-level FTQ bitrate grid (``1.000`` to ``8.000`` bpw in ``0.125`` bpw steps).
2. Per-16-row tile descriptors and ``VariableBitrateTrack`` summaries.
3. First-Fit-Decreasing ``ExtentPacker4KiB`` packing with CRC32 integrity and compact
   directory lookup to eliminate small-read amplification on NVMe/RDMA storage.
4. ``solve_io_aware_bitrates`` balancing sensitivity, polled lookahead byte budgets,
   and TP/EP cross-rank straggler skew.
5. ``trellis_decode_roofline`` modeling when trellis ALU decode cost is hidden behind
   storage/network I/O.
6. ``TwoTierKVCompactor`` modeling hot-path lightweight KV writes plus asynchronous
   background cold-KV compaction with atomic ``codebook_epoch`` bumps.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

FTQ_BPW_STEP: float = 0.125
FTQ_MIN_BPW: float = 1.0
FTQ_MAX_BPW: float = 8.0
FTQ_BITRATE_LEVELS: tuple[float, ...] = tuple(
    round(FTQ_MIN_BPW + i * FTQ_BPW_STEP, 3) for i in range(57)
)


def snap_to_ftq_bpw(bpw: float) -> float:
    """Clamp and snap an arbitrary bitrate to the nearest 57-level FTQ grid value."""
    if not math.isfinite(float(bpw)):
        raise ValueError(f"bpw must be finite, got {bpw!r}")
    clamped = max(FTQ_MIN_BPW, min(FTQ_MAX_BPW, float(bpw)))
    idx = int(round((clamped - FTQ_MIN_BPW) / FTQ_BPW_STEP))
    idx = max(0, min(len(FTQ_BITRATE_LEVELS) - 1, idx))
    return FTQ_BITRATE_LEVELS[idx]


@dataclass(frozen=True)
class RowTileSpec:
    """Per-tile variable-bitrate weight or KV descriptor (default 16-row block)."""

    tile_id: str
    layer_name: str
    row_start: int
    rows: int = 16
    cols: int = 4096
    sensitivity: float = 1.0
    bpw: float = 4.0
    codebook_epoch: int = 0
    rank_id: int = 0

    def __post_init__(self) -> None:
        if not self.tile_id:
            raise ValueError("tile_id must be non-empty")
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError("rows and cols must be positive")
        if self.sensitivity < 0.0:
            raise ValueError("sensitivity must be non-negative")
        if self.codebook_epoch < 0:
            raise ValueError("codebook_epoch must be non-negative")
        if self.rank_id < 0:
            raise ValueError("rank_id must be non-negative")
        object.__setattr__(self, "bpw", snap_to_ftq_bpw(self.bpw))

    @property
    def num_weights(self) -> int:
        return self.rows * self.cols

    @property
    def payload_bytes(self) -> int:
        return math.ceil(self.num_weights * self.bpw / 8.0)

    @property
    def fp16_bytes(self) -> int:
        return self.num_weights * 2


@dataclass(frozen=True)
class VariableBitrateTrack:
    """Summary descriptor for a mixed-bitrate model weight track."""

    model_name: str
    tiles: tuple[RowTileSpec, ...]
    extent_bytes: int = 4096

    @property
    def total_params(self) -> int:
        return sum(t.num_weights for t in self.tiles)

    @property
    def total_payload_bytes(self) -> int:
        return sum(t.payload_bytes for t in self.tiles)

    @property
    def fp16_bytes(self) -> int:
        return sum(t.fp16_bytes for t in self.tiles)

    @property
    def mean_bpw(self) -> float:
        params = self.total_params
        if params <= 0:
            return 0.0
        return (self.total_payload_bytes * 8.0) / float(params)

    @property
    def compression_ratio(self) -> float:
        payload = self.total_payload_bytes
        if payload <= 0:
            return 0.0
        return self.fp16_bytes / float(payload)

    def per_rank_bytes(self) -> dict[int, int]:
        totals: dict[int, int] = {}
        for t in self.tiles:
            totals[t.rank_id] = totals.get(t.rank_id, 0) + t.payload_bytes
        return totals


@dataclass(frozen=True)
class ExtentDirectoryEntry:
    """Compact lookup record mapping a tile to its packed 4 KiB extent slice."""

    extent_id: int
    offset: int
    length: int
    bpw: float
    codebook_epoch: int
    crc32: int


@dataclass
class _ExtentBuffer:
    extent_id: int
    capacity: int
    used: int = 0
    buf: bytearray = field(default_factory=bytearray)
    tile_ids: list[str] = field(default_factory=list)


class ExtentPacker4KiB:
    """Packs variable-bitrate tile slices into aligned 4 KiB extents (FFD bin packing).

    Tiles larger than ``extent_bytes`` are assigned multi-extent contiguous spans
    rounded up to ``extent_bytes`` boundaries; smaller tiles share 4 KiB extents
    to minimize read amplification and metadata overhead.
    """

    def __init__(self, extent_bytes: int = 4096) -> None:
        if extent_bytes <= 0 or extent_bytes % 512 != 0:
            raise ValueError("extent_bytes must be a positive multiple of 512")
        self.extent_bytes = extent_bytes
        self._extents: dict[int, _ExtentBuffer] = {}
        self._directory: dict[str, ExtentDirectoryEntry] = {}
        self._next_extent_id = 1
        self._total_payload_bytes = 0
        self._total_aligned_bytes = 0
        self._num_tiles = 0

    def pack_tiles(
        self,
        tiles: Sequence[RowTileSpec],
        payloads: dict[str, bytes] | None = None,
    ) -> dict[str, ExtentDirectoryEntry]:
        """Pack tiles using First-Fit Decreasing for sub-extent items."""
        # Sort descending by length so small tiles fill holes left by larger tiles.
        def _tile_len(tile: RowTileSpec) -> int:
            if payloads is not None and tile.tile_id in payloads:
                return len(payloads[tile.tile_id])
            return tile.payload_bytes

        ordered = sorted(tiles, key=_tile_len, reverse=True)
        entries: dict[str, ExtentDirectoryEntry] = {}
        for tile in ordered:
            raw = (
                payloads[tile.tile_id]
                if payloads is not None and tile.tile_id in payloads
                else self._deterministic_stub_payload(tile)
            )
            entries[tile.tile_id] = self.pack_one(tile, raw)
        return entries

    def _deterministic_stub_payload(self, tile: RowTileSpec) -> bytes:
        header = f"{tile.tile_id}|{tile.bpw:.3f}|{tile.codebook_epoch}".encode("utf-8")
        # Cap synthetic backing payload for huge virtual tiles only via caller payloads;
        # otherwise use real byte length matching tile.payload_bytes.
        n = tile.payload_bytes
        if len(header) >= n:
            return header[:n]
        pad = b"\x5a" * (n - len(header))
        return header + pad

    def pack_one(self, tile: RowTileSpec, payload: bytes) -> ExtentDirectoryEntry:
        length = len(payload)
        if length <= 0:
            raise ValueError(f"Tile {tile.tile_id!r} payload must be non-empty")
        crc = zlib.crc32(payload) & 0xFFFFFFFF

        target_ext: _ExtentBuffer | None = None
        if length <= self.extent_bytes:
            for ext in self._extents.values():
                if ext.capacity == self.extent_bytes and (ext.capacity - ext.used) >= length:
                    target_ext = ext
                    break

        if target_ext is None:
            span_bytes = math.ceil(length / self.extent_bytes) * self.extent_bytes
            eid = self._next_extent_id
            self._next_extent_id += 1
            target_ext = _ExtentBuffer(
                extent_id=eid,
                capacity=span_bytes,
                buf=bytearray(span_bytes),
            )
            self._extents[eid] = target_ext
            self._total_aligned_bytes += span_bytes

        offset = target_ext.used
        target_ext.buf[offset : offset + length] = payload
        target_ext.used += length
        target_ext.tile_ids.append(tile.tile_id)

        entry = ExtentDirectoryEntry(
            extent_id=target_ext.extent_id,
            offset=offset,
            length=length,
            bpw=tile.bpw,
            codebook_epoch=tile.codebook_epoch,
            crc32=crc,
        )
        self._directory[tile.tile_id] = entry
        self._total_payload_bytes += length
        self._num_tiles += 1
        return entry

    def lookup(self, tile_id: str) -> tuple[int, int, int, float, int, int]:
        """Return compact tuple ``(extent_id, offset, length, bpw, codebook_epoch, crc32)``."""
        entry = self._directory[tile_id]
        return (
            entry.extent_id,
            entry.offset,
            entry.length,
            entry.bpw,
            entry.codebook_epoch,
            entry.crc32,
        )

    def get_extent_bytes(self, extent_id: int) -> bytes:
        return bytes(self._extents[extent_id].buf)

    def verify_tile(self, tile_id: str) -> bool:
        entry = self._directory[tile_id]
        ext = self._extents[entry.extent_id]
        data = bytes(ext.buf[entry.offset : entry.offset + entry.length])
        return (zlib.crc32(data) & 0xFFFFFFFF) == entry.crc32

    @property
    def num_extents(self) -> int:
        return len(self._extents)

    @property
    def total_payload_bytes(self) -> int:
        return self._total_payload_bytes

    @property
    def total_aligned_bytes(self) -> int:
        return self._total_aligned_bytes

    @property
    def packing_efficiency(self) -> float:
        if self._total_aligned_bytes <= 0:
            return 0.0
        return self._total_payload_bytes / float(self._total_aligned_bytes)

    def read_amplification(self) -> float:
        """Packed aligned bytes divided by ideal payload bytes (1.0 = zero waste)."""
        if self._total_payload_bytes <= 0:
            return 1.0
        return self._total_aligned_bytes / float(self._total_payload_bytes)

    def naive_per_tile_aligned_bytes(self) -> int:
        total = 0
        for entry in self._directory.values():
            total += math.ceil(entry.length / self.extent_bytes) * self.extent_bytes
        return total

    def naive_read_amplification(self) -> float:
        if self._total_payload_bytes <= 0:
            return 1.0
        return self.naive_per_tile_aligned_bytes() / float(self._total_payload_bytes)

    def extent_ids(self) -> list[int]:
        return list(self._extents.keys())

    def dump_contiguous(self) -> tuple[bytes, dict[int, int]]:
        """Serialize all packed extents into a single 4 KiB-aligned backing buffer."""
        chunks: list[bytes] = []
        offsets: dict[int, int] = {}
        cursor = 0
        for eid, ext in self._extents.items():
            offsets[eid] = cursor
            raw = bytes(ext.buf)
            chunks.append(raw)
            cursor += len(raw)
        return b"".join(chunks), offsets


def _assign_balanced_ranks(
    tiles: Sequence[RowTileSpec],
    num_ranks: int,
    *,
    decode_weight: float = 0.0,
) -> list[RowTileSpec]:
    """Longest-Processing-Time-First (LPT) bin assignment across TP/EP ranks."""
    if num_ranks <= 1:
        return [replace(t, rank_id=0) for t in tiles]

    def _cost(t: RowTileSpec) -> float:
        return float(t.payload_bytes) + decode_weight * float(t.num_weights)

    rank_loads = [0.0] * num_ranks
    assigned: dict[int, int] = {}
    for idx in sorted(range(len(tiles)), key=lambda i: _cost(tiles[i]), reverse=True):
        best_rank = min(range(num_ranks), key=lambda r: rank_loads[r])
        assigned[idx] = best_rank
        rank_loads[best_rank] += _cost(tiles[idx])
    return [replace(tiles[i], rank_id=assigned[i]) for i in range(len(tiles))]


def rank_load_skew(tiles: Sequence[RowTileSpec], num_ranks: int) -> float:
    """Return ``max_rank_bytes / min_rank_bytes`` (1.0 = perfectly balanced)."""
    if num_ranks <= 1 or not tiles:
        return 1.0
    totals = [0] * num_ranks
    for t in tiles:
        totals[t.rank_id % num_ranks] += t.payload_bytes
    lo = min(totals)
    hi = max(totals)
    if lo <= 0:
        return float("inf") if hi > 0 else 1.0
    return hi / float(lo)


def solve_io_aware_bitrates(
    tiles: Sequence[RowTileSpec],
    *,
    io_bw_gbps: float,
    lookahead_ms: float,
    target_mean_bpw: float | None = None,
    num_ranks: int = 1,
    max_rank_skew: float = 1.05,
) -> list[RowTileSpec]:
    """Allocate 57-level FTQ bitrates under lookahead I/O budget and TP/EP skew bound.

    1. Converts ``io_bw_gbps * lookahead_ms`` into an aggregate byte budget (capped by
       ``target_mean_bpw`` when supplied).
    2. Ranks tiles by sensitivity and greedily upgrades bitrate levels in ``0.125`` bpw
       increments without exceeding the byte budget.
    3. Assigns tiles to ``num_ranks`` via LPT scheduling to satisfy ``max_rank_skew``
       (and steps down the single heaviest rank if skew still exceeds ``max_rank_skew``).
    """
    if not tiles:
        return []
    if io_bw_gbps <= 0.0 or lookahead_ms <= 0.0:
        raise ValueError("io_bw_gbps and lookahead_ms must be positive")
    if num_ranks <= 0:
        raise ValueError("num_ranks must be positive")
    if max_rank_skew < 1.0:
        raise ValueError("max_rank_skew must be >= 1.0")

    io_budget_bytes = int(math.floor(io_bw_gbps * 1e9 * (lookahead_ms / 1000.0)))
    total_params = sum(t.num_weights for t in tiles)
    if target_mean_bpw is not None:
        target_bytes = int(math.floor(total_params * float(target_mean_bpw) / 8.0))
        budget_bytes = min(io_budget_bytes, target_bytes)
    else:
        budget_bytes = io_budget_bytes

    # Sensitivity-weighted initial target clamped to FTQ grid.
    min_bytes = sum(math.ceil(t.num_weights * FTQ_MIN_BPW / 8.0) for t in tiles)
    if budget_bytes <= min_bytes:
        allocated = [replace(t, bpw=FTQ_MIN_BPW) for t in tiles]
    else:
        weights = [max(1e-6, t.sensitivity) for t in tiles]
        mean_w = sum(weights) / float(len(weights))
        base_bpw = (budget_bytes * 8.0) / float(total_params)
        bpws = [
            snap_to_ftq_bpw(base_bpw * (0.6 + 0.4 * (w / mean_w)))
            for w in weights
        ]
        # Trim highest-bitrate low-sensitivity tiles if initial proposal overshoots budget.
        cur_bytes = sum(math.ceil(tiles[i].num_weights * bpws[i] / 8.0) for i in range(len(tiles)))
        order_down = sorted(range(len(tiles)), key=lambda i: (tiles[i].sensitivity, -bpws[i]))
        while cur_bytes > budget_bytes:
            changed = False
            for i in order_down:
                if bpws[i] > FTQ_MIN_BPW:
                    old_b = math.ceil(tiles[i].num_weights * bpws[i] / 8.0)
                    new_bpw = snap_to_ftq_bpw(bpws[i] - FTQ_BPW_STEP)
                    new_b = math.ceil(tiles[i].num_weights * new_bpw / 8.0)
                    bpws[i] = new_bpw
                    cur_bytes -= old_b - new_b
                    changed = True
                    if cur_bytes <= budget_bytes:
                        break
            if not changed:
                break

        # Greedily upgrade highest-sensitivity tiles while remaining within budget.
        order_up = sorted(range(len(tiles)), key=lambda i: (tiles[i].sensitivity, -bpws[i]), reverse=True)
        for i in order_up:
            while bpws[i] < FTQ_MAX_BPW:
                old_b = math.ceil(tiles[i].num_weights * bpws[i] / 8.0)
                new_bpw = snap_to_ftq_bpw(bpws[i] + FTQ_BPW_STEP)
                new_b = math.ceil(tiles[i].num_weights * new_bpw / 8.0)
                delta = new_b - old_b
                if cur_bytes + delta <= budget_bytes:
                    bpws[i] = new_bpw
                    cur_bytes += delta
                else:
                    break

        allocated = [replace(tiles[i], bpw=bpws[i]) for i in range(len(tiles))]

    balanced = _assign_balanced_ranks(allocated, num_ranks)
    # Optional skew repair if one tile dominates a rank.
    if num_ranks > 1:
        for _ in range(len(balanced)):
            if rank_load_skew(balanced, num_ranks) <= max_rank_skew:
                break
            totals = [0] * num_ranks
            for t in balanced:
                totals[t.rank_id] += t.payload_bytes
            heaviest_rank = max(range(num_ranks), key=lambda r: totals[r])
            candidates = [
                (i, t)
                for i, t in enumerate(balanced)
                if t.rank_id == heaviest_rank and t.bpw > FTQ_MIN_BPW
            ]
            if not candidates:
                break
            idx, tile = min(candidates, key=lambda pair: pair[1].sensitivity)
            balanced[idx] = replace(tile, bpw=snap_to_ftq_bpw(tile.bpw - FTQ_BPW_STEP))
    return balanced


def trellis_decode_roofline(
    *,
    total_params: int,
    bpw: float,
    io_bw_gbps: float,
    compute_tflops: float,
    decode_ops_per_weight: float = 12.0,
) -> dict[str, Any]:
    """Model trellis-decode ALU time vs. storage/network I/O time."""
    if total_params <= 0 or io_bw_gbps <= 0.0 or compute_tflops <= 0.0:
        raise ValueError("total_params, io_bw_gbps, and compute_tflops must be positive")
    normalized_bpw = snap_to_ftq_bpw(bpw)
    packed_bytes = total_params * normalized_bpw / 8.0
    fp16_bytes = total_params * 2.0
    io_time_ms = (packed_bytes / (io_bw_gbps * 1e9)) * 1000.0
    decode_ops = total_params * decode_ops_per_weight
    decode_time_ms = (decode_ops / (compute_tflops * 1e12)) * 1000.0
    # Bandwidth at which io_time == decode_time:
    crossover_bw_gbps = (packed_bytes / (decode_ops / (compute_tflops * 1e12))) / 1e9
    return {
        "bpw": normalized_bpw,
        "io_bw_gbps": io_bw_gbps,
        "compute_tflops": compute_tflops,
        "decode_ops_per_weight": decode_ops_per_weight,
        "packed_gb": round(packed_bytes / 1e9, 4),
        "fp16_gb": round(fp16_bytes / 1e9, 4),
        "effective_bw_amplification": round(fp16_bytes / packed_bytes, 3),
        "io_time_ms": round(io_time_ms, 4),
        "decode_time_ms": round(decode_time_ms, 4),
        "io_bound": io_time_ms >= decode_time_ms,
        "crossover_bw_gbps": round(crossover_bw_gbps, 2),
    }


@dataclass
class _HotColdKVEntry:
    block_id: str
    num_tokens: int
    head_dim: int
    tier: str  # "hot" or "cold"
    bpw: float
    codebook_epoch: int
    bytes_size: int
    crc32: int


class TwoTierKVCompactor:
    """Hot lightweight KV writes (FP8/INT4) with async cold trellis compaction."""

    def __init__(
        self,
        *,
        hot_bpw: float = 8.0,
        cold_bpw: float = 2.5,
        extent_bytes: int = 4096,
    ) -> None:
        self.hot_bpw = snap_to_ftq_bpw(hot_bpw)
        self.cold_bpw = snap_to_ftq_bpw(cold_bpw)
        self.extent_bytes = extent_bytes
        self._entries: dict[str, _HotColdKVEntry] = {}
        self._epoch = 0
        self.compaction_count = 0
        self.hot_bytes_written = 0
        self.cold_bytes_archived = 0

    @property
    def codebook_epoch(self) -> int:
        return self._epoch

    def write_hot(self, block_id: str, *, num_tokens: int, head_dim: int = 128) -> dict[str, Any]:
        nbytes = math.ceil(num_tokens * head_dim * 2 * self.hot_bpw / 8.0)
        crc = zlib.crc32(f"hot|{block_id}|{self.hot_bpw:.3f}|{self._epoch}|{nbytes}".encode()) & 0xFFFFFFFF
        entry = _HotColdKVEntry(
            block_id=block_id,
            num_tokens=num_tokens,
            head_dim=head_dim,
            tier="hot",
            bpw=self.hot_bpw,
            codebook_epoch=self._epoch,
            bytes_size=nbytes,
            crc32=crc,
        )
        self._entries[block_id] = entry
        self.hot_bytes_written += nbytes
        return {
            "block_id": block_id,
            "tier": "hot",
            "bpw": entry.bpw,
            "codebook_epoch": entry.codebook_epoch,
            "bytes": nbytes,
            "crc32": crc,
        }

    def compact_cold(
        self,
        block_ids: Sequence[str],
        *,
        target_bpw: float | None = None,
        fail_block_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """Atomically re-compress selected hot blocks into cold 4 KiB trellis extents."""
        new_bpw = self.cold_bpw if target_bpw is None else snap_to_ftq_bpw(target_bpw)
        fails = fail_block_ids or set()
        next_epoch = self._epoch + 1
        compacted = 0
        rolled_back = 0
        before_bytes = 0
        after_bytes = 0

        for bid in block_ids:
            entry = self._entries.get(bid)
            if entry is None:
                continue
            if bid in fails:
                # Atomic rollback: keep original hot entry and epoch untouched.
                rolled_back += 1
                continue
            old_bytes = entry.bytes_size
            new_bytes = math.ceil(entry.num_tokens * entry.head_dim * 2 * new_bpw / 8.0)
            crc = zlib.crc32(f"cold|{bid}|{new_bpw:.3f}|{next_epoch}|{new_bytes}".encode()) & 0xFFFFFFFF
            self._entries[bid] = _HotColdKVEntry(
                block_id=bid,
                num_tokens=entry.num_tokens,
                head_dim=entry.head_dim,
                tier="cold",
                bpw=new_bpw,
                codebook_epoch=next_epoch,
                bytes_size=new_bytes,
                crc32=crc,
            )
            before_bytes += old_bytes
            after_bytes += new_bytes
            self.cold_bytes_archived += new_bytes
            compacted += 1

        if compacted > 0:
            self._epoch = next_epoch
            self.compaction_count += compacted

        return {
            "compacted": compacted,
            "rolled_back": rolled_back,
            "new_codebook_epoch": self._epoch,
            "before_bytes": before_bytes,
            "after_bytes": after_bytes,
            "compression_gain": round(before_bytes / after_bytes, 3) if after_bytes > 0 else 1.0,
        }

    def stats(self) -> dict[str, Any]:
        hot_count = sum(1 for e in self._entries.values() if e.tier == "hot")
        cold_count = sum(1 for e in self._entries.values() if e.tier == "cold")
        total_bytes = sum(e.bytes_size for e in self._entries.values())
        return {
            "hot_blocks": hot_count,
            "cold_blocks": cold_count,
            "total_resident_bytes": total_bytes,
            "codebook_epoch": self._epoch,
            "compaction_count": self.compaction_count,
            "hot_bytes_written": self.hot_bytes_written,
            "cold_bytes_archived": self.cold_bytes_archived,
        }


__all__ = [
    "ExtentDirectoryEntry",
    "ExtentPacker4KiB",
    "FTQ_BITRATE_LEVELS",
    "FTQ_BPW_STEP",
    "FTQ_MAX_BPW",
    "FTQ_MIN_BPW",
    "RowTileSpec",
    "TwoTierKVCompactor",
    "VariableBitrateTrack",
    "rank_load_skew",
    "snap_to_ftq_bpw",
    "solve_io_aware_bitrates",
    "trellis_decode_roofline",
]
