"""Tests for FTQ 4 KiB extent packing, polled direct/remote backends, mlx-lm streamer, and I9–I11 bridge."""

from __future__ import annotations

import math
import zlib
from pathlib import Path

import pytest

from memplane.engines.mlx_ftq_streamer import MlxFtqNVMeStreamer, sensitivities_to_ftq_plan
from memplane.runtime.async_io_backend import (
    AsyncIOBackend,
    DirectPosixPolledBackend,
    IOErrorCode,
    IOOpKind,
    IOSQE,
    LinuxIoUringPolledBackend,
    MockedRemotePolledTransportBackend,
    StaleEpochError,
    probe_io_uring_support,
)
from memplane.runtime.variable_bitrate import (
    FTQ_BITRATE_LEVELS,
    ExtentPacker4KiB,
    RowTileSpec,
    TwoTierKVCompactor,
    VariableBitrateTrack,
    rank_load_skew,
    snap_to_ftq_bpw,
    solve_io_aware_bitrates,
    trellis_decode_roofline,
)
from memplane.runtime.weight_plane import ImmutableBaseTrack


def test_ftq_grid_and_extent_packing_reduces_read_amplification() -> None:
    assert len(FTQ_BITRATE_LEVELS) == 57
    assert FTQ_BITRATE_LEVELS[0] == 1.0
    assert FTQ_BITRATE_LEVELS[-1] == 8.0
    assert snap_to_ftq_bpw(2.68) == 2.625
    assert snap_to_ftq_bpw(2.69) == 2.75
    assert snap_to_ftq_bpw(0.2) == 1.0
    assert snap_to_ftq_bpw(12.0) == 8.0

    # Small tiles share 4 KiB extents, slashing read amplification vs naive per-tile 4 KiB reads.
    tiles = [
        RowTileSpec(
            tile_id=f"t{i}",
            layer_name="layer0",
            row_start=i * 16,
            rows=16,
            cols=256,
            sensitivity=1.0 + (i % 4),
            bpw=FTQ_BITRATE_LEVELS[(i * 3) % 25],
        )
        for i in range(32)
    ]
    packer = ExtentPacker4KiB(extent_bytes=4096)
    packer.pack_tiles(tiles)
    assert packer.num_extents < len(tiles)
    assert packer.read_amplification() < packer.naive_read_amplification()
    assert packer.packing_efficiency > 0.75
    for tile in tiles:
        assert packer.verify_tile(tile.tile_id)
        eid, off, length, bpw, epoch, crc = packer.lookup(tile.tile_id)
        assert eid >= 1 and off >= 0 and length == tile.payload_bytes
        assert bpw == tile.bpw and epoch == 0 and crc != 0


def test_io_aware_solver_and_tp_ep_skew_bound() -> None:
    tiles = [
        RowTileSpec(
            tile_id=f"l{i}",
            layer_name=f"layer_{i // 8}",
            row_start=(i % 8) * 16,
            rows=16,
            cols=1024,
            sensitivity=0.2 + (i % 6) * 0.5,
            bpw=4.0,
        )
        for i in range(32)
    ]
    solved = solve_io_aware_bitrates(
        tiles,
        io_bw_gbps=14.0,
        lookahead_ms=2.0,
        target_mean_bpw=3.0,
        num_ranks=4,
        max_rank_skew=1.05,
    )
    assert len(solved) == len(tiles)
    assert rank_load_skew(solved, 4) <= 1.05

    track = VariableBitrateTrack(model_name="test-7b-slice", tiles=tuple(solved))
    assert track.mean_bpw <= 3.05
    base = ImmutableBaseTrack(
        model_name="test-7b-slice",
        quant_format="ftq-57",
        num_params=track.total_params,
        bytes_per_param=0.5,
        variable_bitrate_track=track,
    )
    assert base.packed_bytes == track.total_payload_bytes
    # Backward compatibility when variable_bitrate_track is omitted.
    legacy = ImmutableBaseTrack("legacy", "int4", 1024, 0.5)
    assert legacy.packed_bytes == 512


def test_trellis_roofline_and_two_tier_kv_compactor() -> None:
    nvme = trellis_decode_roofline(
        total_params=7_000_000_000, bpw=2.75, io_bw_gbps=14.0, compute_tflops=67.0
    )
    hbm = trellis_decode_roofline(
        total_params=7_000_000_000, bpw=2.75, io_bw_gbps=3350.0, compute_tflops=989.0
    )
    assert nvme["io_bound"] is True
    assert nvme["effective_bw_amplification"] > 5.0
    assert nvme["crossover_bw_gbps"] > 14.0
    assert math.isfinite(hbm["decode_time_ms"])

    compactor = TwoTierKVCompactor(hot_bpw=8.0, cold_bpw=2.5)
    compactor.write_hot("b1", num_tokens=64, head_dim=128)
    compactor.write_hot("b2", num_tokens=64, head_dim=128)
    out = compactor.compact_cold(["b1", "b2"], fail_block_ids={"b2"})
    assert out["compacted"] == 1
    assert out["rolled_back"] == 1
    assert out["new_codebook_epoch"] == 1
    assert out["compression_gain"] > 3.0


def test_direct_linux_and_remote_polled_backends(tmp_path: Path) -> None:
    probe = probe_io_uring_support()
    assert "io_uring_supported" in probe

    backing = tmp_path / "direct.bin"
    payload = b"ftq-polled-test!" * 256  # 4096 bytes
    crc = zlib.crc32(payload) & 0xFFFFFFFF

    be = DirectPosixPolledBackend(backing, sq_depth=8, cq_depth=16, direct_io=True)
    assert isinstance(be, AsyncIOBackend)
    try:
        be.submit(IOSQE(op=IOOpKind.WRITE, offset=0, data=payload, epoch=1, expected_crc32=crc))
        assert be.reap(min_complete=1)[0].ok
        bad_id = be.submit(IOSQE(op=IOOpKind.READ, offset=0, length=4096, epoch=1, expected_crc32=crc))
        assert be.cancel(bad_id) is True
        cqe_cancel = be.reap(min_complete=1)[0]
        assert cqe_cancel.status == IOErrorCode.CANCELLED

        be.advance_epoch(2)
        with pytest.raises(StaleEpochError):
            be.submit(IOSQE(op=IOOpKind.READ, offset=0, length=4096, epoch=1))

        be.submit(IOSQE(op=IOOpKind.READ, offset=0, length=4096, epoch=2, expected_crc32=crc))
        cqe_ok = be.reap(min_complete=1)[0]
        assert cqe_ok.ok and cqe_ok.data == payload
        st = be.stats()
        assert st["crc_checks_passed"] == 2 and st["stale_epoch_rejections"] == 1
    finally:
        be.close()

    ring = LinuxIoUringPolledBackend(backing, sq_depth=8, cq_depth=16, sqpoll=True)
    try:
        assert ring.stats()["backend"] == "linux_io_uring_polled"
        assert ring.stats()["sqpoll_requested"] is True
    finally:
        ring.close()

    remote = MockedRemotePolledTransportBackend(
        backing_bytes=payload, rtt_us=15.0, link_bw_gbps=50.0
    )
    try:
        remote.submit(IOSQE(op=IOOpKind.READ, offset=0, length=4096, expected_crc32=crc))
        rcqe = remote.reap(min_complete=1)[0]
        assert rcqe.ok and rcqe.data == payload and rcqe.latency_us > 15.0
    finally:
        remote.close()


def test_mlx_ftq_nvme_streamer_end_to_end() -> None:
    sens = [(f"model.layers.{i}.attn", 0.5 + 0.3 * i) for i in range(6)]
    track, packer = sensitivities_to_ftq_plan(
        sens,
        rows_per_layer=32,
        rows_per_tile=16,
        cols=256,
        target_bpw=2.75,
        io_bw_gbps=6.0,
        lookahead_ms=2.0,
    )
    streamer = MlxFtqNVMeStreamer(track, packer, direct_io=True)
    try:
        rep = streamer.stream_all_layers(lookahead_layers=2, verify_crc32=True)
    finally:
        streamer.close()
    assert rep.num_layers == 6
    assert rep.num_tiles == 12
    assert rep.crc_checks_failed == 0
    assert rep.crc_checks_passed >= 12
    assert rep.effective_fp16_equiv_bw_gbps > rep.effective_ftq_bw_gbps


def test_memplane_compressed_polled_bridge_passes_i9_i11_fuzzer() -> None:
    cp_mod = pytest.importorskip("kv_lifecycle.compressed_polled_io")
    bridge_mod = pytest.importorskip("memplane.runtime.lifecycle_bridge")
    bridges: list[object] = []

    def factory(total_pages: int) -> object:
        bridge = bridge_mod.MemPlaneCompressedPolledBridge(total_pages=total_pages)
        bridges.append(bridge)
        return bridge

    try:
        res = cp_mod.run_compressed_polled_suite(
            factory,
            cp_mod.CompressedPolledFuzzConfig(num_seeds=100, ops_per_seed=80, total_pages=12),
        )
        assert res.passed, f"MemPlane bridge failed {res.failed_invariant}: {res.error}"
    finally:
        for b in bridges:
            b.close()  # type: ignore[attr-defined]
