"""Reproducible benchmark: FTQ 4 KiB packing, direct polled I/O, roofline, KV compaction & Apple Silicon edge streaming.

Writes JSON report to ``outputs/ftq_ssd_polled_report.json`` and prints a concise summary table.
Runs in < 5 seconds locally with zero GPU or network requirements.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any

from memplane.engines.mlx_ftq_streamer import MlxFtqNVMeStreamer, sensitivities_to_ftq_plan
from memplane.runtime.async_io_backend import (
    DirectPosixPolledBackend,
    IOOpKind,
    IOSQE,
    LinuxIoUringPolledBackend,
    MockedRemotePolledTransportBackend,
    SimulatedIoUringBackend,
    probe_io_uring_support,
)
from memplane.runtime.variable_bitrate import (
    ExtentPacker4KiB,
    RowTileSpec,
    TwoTierKVCompactor,
    rank_load_skew,
    solve_io_aware_bitrates,
    trellis_decode_roofline,
)


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def bench_io_backends(*, num_extents: int = 256, extent_bytes: int = 4096) -> dict[str, Any]:
    """Compare buffered POSIX, DirectPosixPolledBackend, SimulatedIoUringBackend & LinuxIoUringPolledBackend."""
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="ftq_io_bench_") as tmpdir:
        path = Path(tmpdir) / "extents.bin"
        rng = random.Random(7)
        blobs = [rng.randbytes(extent_bytes) for _ in range(num_extents)]
        crcs = [zlib.crc32(b) & 0xFFFFFFFF for b in blobs]
        path.write_bytes(b"".join(blobs))

        # 1. Buffered POSIX os.pread baseline
        fd = os.open(path, os.O_RDONLY)
        try:
            lats_us: list[float] = []
            t0 = time.perf_counter()
            for i in range(num_extents):
                s = time.perf_counter()
                data = os.pread(fd, extent_bytes, i * extent_bytes)
                assert (zlib.crc32(data) & 0xFFFFFFFF) == crcs[i]
                lats_us.append((time.perf_counter() - s) * 1e6)
            elapsed_s = max(1e-6, time.perf_counter() - t0)
        finally:
            os.close(fd)
        results["buffered_posix_pread"] = {
            "throughput_mbps": round((num_extents * extent_bytes / elapsed_s) / 1e6, 2),
            "p50_us": round(_pct(lats_us, 50), 2),
            "p99_us": round(_pct(lats_us, 99), 2),
            "direct_io_active": False,
        }

        # 2. DirectPosixPolledBackend (F_NOCACHE on macOS / O_DIRECT on Linux)
        direct_be = DirectPosixPolledBackend(path, sq_depth=64, cq_depth=128, direct_io=True)
        try:
            lats_us = []
            t0 = time.perf_counter()
            for i in range(0, num_extents, 16):
                batch_end = min(num_extents, i + 16)
                s = time.perf_counter()
                direct_be.submit_batch(
                    [
                        IOSQE(
                            op=IOOpKind.READ,
                            offset=j * extent_bytes,
                            length=extent_bytes,
                            expected_crc32=crcs[j],
                        )
                        for j in range(i, batch_end)
                    ]
                )
                cqes = direct_be.reap(min_complete=batch_end - i)
                assert all(c.ok for c in cqes)
                per_op_us = ((time.perf_counter() - s) * 1e6) / max(1, len(cqes))
                lats_us.extend([per_op_us] * len(cqes))
            elapsed_s = max(1e-6, time.perf_counter() - t0)
            st = direct_be.stats()
        finally:
            direct_be.close()
        results["direct_posix_polled"] = {
            "throughput_mbps": round((num_extents * extent_bytes / elapsed_s) / 1e6, 2),
            "p50_us": round(_pct(lats_us, 50), 2),
            "p99_us": round(_pct(lats_us, 99), 2),
            "direct_io_active": st["direct_io_active"],
            "direct_io_mode": st["direct_io_mode"],
        }

        # 3. SimulatedIoUringBackend (expects an integer file descriptor)
        sim_fd = os.open(path, os.O_RDONLY)
        sim_be = SimulatedIoUringBackend(sim_fd, sq_depth=64, cq_depth=128)
        try:
            lats_us = []
            t0 = time.perf_counter()
            for i in range(0, num_extents, 16):
                batch_end = min(num_extents, i + 16)
                s = time.perf_counter()
                sim_be.submit_batch(
                    [
                        IOSQE(
                            op=IOOpKind.READ,
                            offset=j * extent_bytes,
                            length=extent_bytes,
                            expected_crc32=crcs[j],
                        )
                        for j in range(i, batch_end)
                    ]
                )
                cqes = sim_be.reap(min_complete=batch_end - i)
                assert all(c.ok for c in cqes)
                per_op_us = ((time.perf_counter() - s) * 1e6) / max(1, len(cqes))
                lats_us.extend([per_op_us] * len(cqes))
            elapsed_s = max(1e-6, time.perf_counter() - t0)
        finally:
            sim_be.close()
            os.close(sim_fd)
        results["simulated_io_uring"] = {
            "throughput_mbps": round((num_extents * extent_bytes / elapsed_s) / 1e6, 2),
            "p50_us": round(_pct(lats_us, 50), 2),
            "p99_us": round(_pct(lats_us, 99), 2),
            "direct_io_active": False,
        }

        # 4. LinuxIoUringPolledBackend (probe + clean fallback)
        ring_be = LinuxIoUringPolledBackend(path, sq_depth=64, cq_depth=128, sqpoll=True)
        try:
            ring_st = ring_be.stats()
        finally:
            ring_be.close()
        results["linux_io_uring_probe"] = probe_io_uring_support()
        results["linux_io_uring_active"] = ring_st["io_uring_active"]

        # 5. MockedRemotePolledTransportBackend (400Gbps RDMA model)
        rem_be = MockedRemotePolledTransportBackend(
            backing_bytes=b"".join(blobs),
            rtt_us=12.0,
            link_bw_gbps=50.0,
            sq_depth=64,
            cq_depth=128,
        )
        try:
            rem_be.submit_batch(
                [
                    IOSQE(
                        op=IOOpKind.READ,
                        offset=j * extent_bytes,
                        length=extent_bytes,
                        expected_crc32=crcs[j],
                    )
                    for j in range(16)
                ]
            )
            rem_cqes = rem_be.reap(min_complete=16)
            assert all(c.ok for c in rem_cqes)
            results["mocked_rdma_400g"] = {
                "mean_modeled_latency_us": round(
                    sum(c.latency_us for c in rem_cqes) / len(rem_cqes), 2
                ),
                "rtt_us": rem_be.rtt_us,
                "link_bw_gbps": rem_be.link_bw_gbps,
            }
        finally:
            rem_be.close()

    return results


def bench_ftq_packing_and_skew() -> dict[str, Any]:
    """Compare naive per-tile alignment & unbalanced ranks vs FFD 4 KiB packing & LPT balancing."""
    rng = random.Random(19)
    # 128 small 16-row tiles (e.g., cols=128 => ~256..2048 B per tile) sharing 4 KiB extents.
    raw_tiles: list[RowTileSpec] = []
    for i in range(128):
        sens = math.exp(rng.gauss(0.0, 0.85))
        raw_tiles.append(
            RowTileSpec(
                tile_id=f"L{i // 16}.r{(i % 16) * 16}",
                layer_name=f"layer_{i // 16}",
                row_start=(i % 16) * 16,
                rows=16,
                cols=256,
                sensitivity=sens,
                bpw=3.0,
                rank_id=i % 4,
            )
        )

    # Unbalanced: naive contiguous assignment by sensitivity-sorted order onto 4 ranks.
    by_sens = sorted(raw_tiles, key=lambda t: t.sensitivity, reverse=True)
    unbalanced_tiles = [
        RowTileSpec(
            tile_id=t.tile_id,
            layer_name=t.layer_name,
            row_start=t.row_start,
            rows=t.rows,
            cols=t.cols,
            sensitivity=t.sensitivity,
            bpw=6.0 if idx < 32 else (3.5 if idx < 64 else 1.75),
            rank_id=min(3, idx // 32),
        )
        for idx, t in enumerate(by_sens)
    ]
    unbalanced_skew = rank_load_skew(unbalanced_tiles, 4)

    balanced_tiles = solve_io_aware_bitrates(
        raw_tiles,
        io_bw_gbps=12.0,
        lookahead_ms=1.0,
        target_mean_bpw=2.75,
        num_ranks=4,
        max_rank_skew=1.05,
    )
    balanced_skew = rank_load_skew(balanced_tiles, 4)

    packer = ExtentPacker4KiB(extent_bytes=4096)
    packer.pack_tiles(balanced_tiles)

    return {
        "num_tiles": len(balanced_tiles),
        "num_extents_4k": packer.num_extents,
        "total_payload_bytes": packer.total_payload_bytes,
        "packed_aligned_bytes": packer.total_aligned_bytes,
        "naive_per_tile_aligned_bytes": packer.naive_per_tile_aligned_bytes(),
        "packing_efficiency": round(packer.packing_efficiency, 4),
        "packed_read_amplification": round(packer.read_amplification(), 4),
        "naive_read_amplification": round(packer.naive_read_amplification(), 4),
        "unbalanced_tp4_skew": round(unbalanced_skew, 4),
        "balanced_tp4_skew": round(balanced_skew, 4),
    }


def bench_roofline_sweep() -> list[dict[str, Any]]:
    """Trellis decode ALU vs I/O Roofline across PCIe Gen4/Gen5 SSD, 400G RDMA, and HBM3."""
    scenarios = [
        ("pcie_gen4_nvme", 7.0, 67.0),
        ("pcie_gen5_nvme", 14.0, 67.0),
        ("rdma_400g", 50.0, 989.0),
        ("hbm3_h100", 3350.0, 989.0),
    ]
    rows: list[dict[str, Any]] = []
    for label, io_bw_gbps, tflops in scenarios:
        for bpw in (2.0, 2.75, 4.0):
            entry = trellis_decode_roofline(
                total_params=7_000_000_000,
                bpw=bpw,
                io_bw_gbps=io_bw_gbps,
                compute_tflops=tflops,
                decode_ops_per_weight=12.0,
            )
            entry["tier"] = label
            rows.append(entry)
    return rows


def bench_two_tier_kv_compaction() -> dict[str, Any]:
    """Simulate hot FP8 KV write -> async cold 2.5 bpw trellis compaction."""
    compactor = TwoTierKVCompactor(hot_bpw=8.0, cold_bpw=2.5, extent_bytes=4096)
    ids = [f"kv_blk_{i:03d}" for i in range(64)]
    for bid in ids:
        compactor.write_hot(bid, num_tokens=128, head_dim=128)
    before_stats = compactor.stats()
    res = compactor.compact_cold(ids[:48], fail_block_ids={"kv_blk_010", "kv_blk_020"})
    after_stats = compactor.stats()
    return {
        "before_hot_bytes": before_stats["total_resident_bytes"],
        "after_total_bytes": after_stats["total_resident_bytes"],
        "compaction_result": res,
        "after_stats": after_stats,
    }


def bench_mlx_edge_streamer() -> dict[str, Any]:
    """Microbenchmark ``MlxFtqNVMeStreamer`` across 16 layers with lookahead prefetch."""
    sensitivities = [(f"model.layers.{i}.mlp", 0.5 + (i % 5) * 0.6) for i in range(16)]
    track, packer = sensitivities_to_ftq_plan(
        sensitivities,
        rows_per_layer=64,
        rows_per_tile=16,
        cols=256,
        target_bpw=2.75,
        io_bw_gbps=6.0,
        lookahead_ms=4.0,
    )
    streamer = MlxFtqNVMeStreamer(track, packer, direct_io=True)
    try:
        rep0 = streamer.stream_all_layers(lookahead_layers=0, verify_crc32=True)
        rep2 = streamer.stream_all_layers(lookahead_layers=2, verify_crc32=True)
    finally:
        streamer.close()
    return {
        "lookahead_0": rep0.__dict__,
        "lookahead_2": rep2.__dict__,
    }


def run_all_benchmarks() -> dict[str, Any]:
    return {
        "io_backends": bench_io_backends(),
        "ftq_packing_and_skew": bench_ftq_packing_and_skew(),
        "roofline_sweep": bench_roofline_sweep(),
        "two_tier_kv_compaction": bench_two_tier_kv_compaction(),
        "mlx_edge_streamer": bench_mlx_edge_streamer(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FTQ + polled SSD benchmark suite")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("outputs/ftq_ssd_polled_report.json"),
        help="Path to write JSON report",
    )
    args = parser.parse_args()
    report = run_all_benchmarks()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    io = report["io_backends"]
    pk = report["ftq_packing_and_skew"]
    kv = report["two_tier_kv_compaction"]
    mx_rep = report["mlx_edge_streamer"]["lookahead_2"]
    print("FTQ + Polled SSD Benchmark Summary")
    print("=" * 68)
    print(
        f"I/O (4 KiB): buffered={io['buffered_posix_pread']['throughput_mbps']} MB/s | "
        f"direct_polled={io['direct_posix_polled']['throughput_mbps']} MB/s "
        f"(mode={io['direct_posix_polled']['direct_io_mode']}) | "
        f"sim_uring={io['simulated_io_uring']['throughput_mbps']} MB/s"
    )
    print(
        f"4 KiB Packing: efficiency={pk['packing_efficiency']*100:.1f}% | "
        f"read_amp={pk['packed_read_amplification']:.3f}x (naive {pk['naive_read_amplification']:.3f}x) | "
        f"TP4 skew={pk['unbalanced_tp4_skew']:.2f}x -> {pk['balanced_tp4_skew']:.2f}x"
    )
    print(
        f"Two-Tier KV: compacted={kv['compaction_result']['compacted']} "
        f"rolled_back={kv['compaction_result']['rolled_back']} "
        f"gain={kv['compaction_result']['compression_gain']:.2f}x"
    )
    print(
        f"Edge Streamer (lookahead=2): mean_bpw={mx_rep['mean_bpw']} | "
        f"eff_ftq={mx_rep['effective_ftq_bw_gbps']:.3f} GB/s | "
        f"fp16_equiv={mx_rep['effective_fp16_equiv_bw_gbps']:.3f} GB/s | "
        f"crc_ok={mx_rep['crc_checks_passed']} | backend={mx_rep['sample_array_backend']}"
    )
    print(f"Wrote report to {args.out_json}")


if __name__ == "__main__":
    main()
