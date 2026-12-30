"""Apple Silicon / ``mlx-lm`` edge streamer for FTQ variable-bitrate 4 KiB extents.

Consumes the exact ``[(layer_name, sensitivity), ...]`` output format produced by
``mlx_lm.quant.dynamic_quant.estimate_sensitivities`` without modifying ``mlx-lm``,
builds a 57-level FTQ ``VariableBitrateTrack`` packed into 4 KiB extents, and streams
layers from NVMe using ``DirectPosixPolledBackend`` (``F_NOCACHE`` on macOS) with
configurable lookahead prefetching.

Gracefully runs on pure NumPy/CPU when ``mlx.core`` is unavailable, and exposes real
``mlx.core`` array conversion when installed on Apple Silicon.
"""

from __future__ import annotations

import math
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from memplane.runtime.async_io_backend import (
    DirectPosixPolledBackend,
    IOErrorCode,
    IOOpKind,
    IOSQE,
)
from memplane.runtime.variable_bitrate import (
    ExtentPacker4KiB,
    RowTileSpec,
    VariableBitrateTrack,
    solve_io_aware_bitrates,
)

try:
    import mlx.core as mx  # type: ignore[import-not-found]

    MLX_AVAILABLE = True
except Exception:
    mx = None
    MLX_AVAILABLE = False


def sensitivities_to_ftq_plan(
    sensitivities: Sequence[tuple[str, float]],
    *,
    rows_per_layer: int = 256,
    rows_per_tile: int = 16,
    cols: int = 4096,
    target_bpw: float = 3.0,
    io_bw_gbps: float = 6.0,
    lookahead_ms: float = 4.0,
    extent_bytes: int = 4096,
    model_name: str = "mlx_ftq_edge_model",
) -> tuple[VariableBitrateTrack, ExtentPacker4KiB]:
    """Convert ``mlx-lm`` layer sensitivities into an FTQ 4 KiB-packed plan."""
    if not sensitivities:
        raise ValueError("sensitivities must be non-empty")
    if rows_per_layer <= 0 or rows_per_tile <= 0 or cols <= 0:
        raise ValueError("rows_per_layer, rows_per_tile, and cols must be positive")

    tiles: list[RowTileSpec] = []
    for layer_name, sens in sensitivities:
        safe_sens = max(0.0, float(sens))
        num_tiles = max(1, math.ceil(rows_per_layer / rows_per_tile))
        for idx in range(num_tiles):
            row_start = idx * rows_per_tile
            cur_rows = min(rows_per_tile, rows_per_layer - row_start)
            # Mild positional variation within a layer models real outlier row bands.
            band_weight = safe_sens * (1.25 if idx == 0 else (1.1 if idx == num_tiles - 1 else 0.95))
            tiles.append(
                RowTileSpec(
                    tile_id=f"{layer_name}:r{row_start}",
                    layer_name=layer_name,
                    row_start=row_start,
                    rows=cur_rows,
                    cols=cols,
                    sensitivity=band_weight,
                    bpw=target_bpw,
                )
            )

    allocated = solve_io_aware_bitrates(
        tiles,
        io_bw_gbps=io_bw_gbps,
        lookahead_ms=lookahead_ms,
        target_mean_bpw=target_bpw,
        num_ranks=1,
    )
    track = VariableBitrateTrack(
        model_name=model_name,
        tiles=tuple(allocated),
        extent_bytes=extent_bytes,
    )
    packer = ExtentPacker4KiB(extent_bytes=extent_bytes)
    packer.pack_tiles(allocated)
    return track, packer


@dataclass(frozen=True)
class EdgeStreamReport:
    """Measured streaming results from ``MlxFtqNVMeStreamer``."""

    mlx_available: bool
    direct_io_active: bool
    direct_io_mode: str
    num_layers: int
    num_tiles: int
    mean_bpw: float
    total_payload_bytes: int
    total_aligned_bytes: int
    fp16_bytes: int
    uniform_int4_bytes: int
    packing_efficiency: float
    read_amplification: float
    lookahead_layers: int
    elapsed_ms: float
    effective_ftq_bw_gbps: float
    effective_fp16_equiv_bw_gbps: float
    crc_checks_passed: int
    crc_checks_failed: int
    sample_array_backend: str


class MlxFtqNVMeStreamer:
    """Double-buffered / lookahead NVMe streamer for FTQ-packed edge models."""

    def __init__(
        self,
        track: VariableBitrateTrack,
        packer: ExtentPacker4KiB,
        *,
        backing_path: str | Path | None = None,
        direct_io: bool = True,
        sq_depth: int = 128,
        cq_depth: int = 256,
    ) -> None:
        self.track = track
        self.packer = packer
        self.direct_io = direct_io
        self.sq_depth = sq_depth
        self.cq_depth = cq_depth
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        if backing_path is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="mlx_ftq_stream_")
            self.backing_path = Path(self._tmpdir.name) / "ftq_extents.bin"
        else:
            self.backing_path = Path(backing_path)
            self.backing_path.parent.mkdir(parents=True, exist_ok=True)

        raw_blob, self._extent_offsets = packer.dump_contiguous()
        self.backing_path.write_bytes(raw_blob)
        self._layer_order: list[str] = []
        self._layer_tiles: dict[str, list[RowTileSpec]] = {}
        for tile in track.tiles:
            if tile.layer_name not in self._layer_tiles:
                self._layer_order.append(tile.layer_name)
                self._layer_tiles[tile.layer_name] = []
            self._layer_tiles[tile.layer_name].append(tile)

    def stream_all_layers(
        self,
        *,
        lookahead_layers: int = 2,
        verify_crc32: bool = True,
        convert_sample_to_mlx: bool = False,
    ) -> EdgeStreamReport:
        """Stream every layer's packed 4 KiB extents via polled direct I/O."""
        if lookahead_layers < 0:
            raise ValueError("lookahead_layers must be >= 0")

        backend = DirectPosixPolledBackend(
            self.backing_path,
            sq_depth=self.sq_depth,
            cq_depth=self.cq_depth,
            direct_io=self.direct_io,
            align_bytes=self.packer.extent_bytes,
        )
        try:
            # Group unique extents required per layer (dedup shared extents within a layer).
            layer_extent_reqs: list[list[tuple[int, int, int, int | None]]] = []
            for lname in self._layer_order:
                seen_eids: set[int] = set()
                reqs: list[tuple[int, int, int, int | None]] = []
                for tile in self._layer_tiles[lname]:
                    eid, offset, length, _, _, crc = self.packer.lookup(tile.tile_id)
                    if eid in seen_eids and not verify_crc32:
                        continue
                    seen_eids.add(eid)
                    file_off = self._extent_offsets[eid] + (offset if verify_crc32 else 0)
                    req_len = length if verify_crc32 else self.packer.extent_bytes
                    reqs.append((eid, file_off, req_len, crc if verify_crc32 else None))
                layer_extent_reqs.append(reqs)

            t0 = time.perf_counter()
            inflight_by_layer: dict[int, list[int]] = {}
            sample_bytes: bytes = b""
            user_data = 1

            def _submit_layer(layer_idx: int) -> None:
                if layer_idx in inflight_by_layer or layer_idx >= len(layer_extent_reqs):
                    return
                ids: list[int] = []
                for _, file_off, req_len, expected_crc in layer_extent_reqs[layer_idx]:
                    # Keep SQ/CQ headroom when streaming large models.
                    while len(backend._sq) + 1 >= backend.sq_depth:
                        backend.reap(min_complete=1)
                    sid = backend.submit(
                        IOSQE(
                            op=IOOpKind.READ,
                            offset=file_off,
                            length=req_len,
                            user_data=user_data,
                            expected_crc32=expected_crc,
                        )
                    )
                    ids.append(sid)
                inflight_by_layer[layer_idx] = ids

            # Prime initial lookahead window.
            for idx in range(min(len(layer_extent_reqs), lookahead_layers + 1)):
                _submit_layer(idx)

            for idx in range(len(layer_extent_reqs)):
                # Issue next lookahead prefetch before waiting on current layer.
                _submit_layer(idx + lookahead_layers)
                pending = len(inflight_by_layer.get(idx, ()))
                if pending > 0:
                    cqes = backend.reap(min_complete=pending)
                    for cqe in cqes:
                        if cqe.status != IOErrorCode.OK:
                            raise RuntimeError(f"Edge stream I/O error: {cqe.status} ({cqe.error})")
                        if not sample_bytes and cqe.data:
                            sample_bytes = cqe.data[:64]

            # Drain any trailing prefetched completions.
            backend.reap()
            elapsed_ms = max(1e-3, (time.perf_counter() - t0) * 1000.0)
            stats = backend.stats()
        finally:
            backend.close()

        array_backend = "numpy"
        if sample_bytes:
            arr_np = np.frombuffer(sample_bytes, dtype=np.uint8)
            if convert_sample_to_mlx and MLX_AVAILABLE and mx is not None:
                arr_mx = mx.array(arr_np)
                _ = arr_mx.shape
                array_backend = "mlx"
            else:
                _ = arr_np.shape

        elapsed_s = elapsed_ms / 1000.0
        bytes_read = float(stats["bytes_read"])
        eff_ftq_gbps = (bytes_read / elapsed_s) / 1e9
        fp16_bytes = self.track.fp16_bytes
        int4_bytes = int(math.ceil(self.track.total_params * 4.0 / 8.0))
        eff_fp16_gbps = (float(fp16_bytes) / elapsed_s) / 1e9

        return EdgeStreamReport(
            mlx_available=MLX_AVAILABLE,
            direct_io_active=bool(stats["direct_io_active"]),
            direct_io_mode=str(stats["direct_io_mode"]),
            num_layers=len(self._layer_order),
            num_tiles=len(self.track.tiles),
            mean_bpw=round(self.track.mean_bpw, 3),
            total_payload_bytes=self.track.total_payload_bytes,
            total_aligned_bytes=self.packer.total_aligned_bytes,
            fp16_bytes=fp16_bytes,
            uniform_int4_bytes=int4_bytes,
            packing_efficiency=round(self.packer.packing_efficiency, 4),
            read_amplification=round(self.packer.read_amplification(), 4),
            lookahead_layers=lookahead_layers,
            elapsed_ms=round(elapsed_ms, 3),
            effective_ftq_bw_gbps=round(eff_ftq_gbps, 3),
            effective_fp16_equiv_bw_gbps=round(eff_fp16_gbps, 3),
            crc_checks_passed=int(stats["crc_checks_passed"]),
            crc_checks_failed=int(stats["crc_checks_failed"]),
            sample_array_backend=array_backend,
        )

    def close(self) -> None:
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "MLX_AVAILABLE",
    "EdgeStreamReport",
    "MlxFtqNVMeStreamer",
    "sensitivities_to_ftq_plan",
]
