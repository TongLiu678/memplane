# MemPlane

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TongLiu678/memplane/blob/main/benchmarks/colab_phase1_profile.ipynb)

**Memory-Centric Unified Rollout-Train Engine & Profiling Suite for LLM Post-Training**

`MemPlane` reframes long-CoT RL post-training (e.g., GRPO / PPO / DPO) as a **read-mostly, memory-centric workload** rather than forcing dense GPU training layouts onto memory-bound sampling and state management.

It provides:
1. **Phase 1 Characterization Suite (`memplane.profiler`)** — Reproducible M1–M5 measurements without bare-metal MSR permissions (built for Colab L4 / A100 / H100 + High-RAM and single-node servers):
   - **M1 (`time_breakdown.py`)**: Per-step phase timings (`rollout_decode_ms`, `weight_sync_repack_ms`, `redundant_prefill_ms`, `forward_ms`, `backward_ms`, `optimizer_offload_ms`, `other_ms`) + straggler tail bubble.
   - **M2 (`mem_anatomy.py`)**: HBM vs Host DRAM memory breakdown, allocator fragmentation, and duplicate base-weight copies.
   - **M3 (`rw_write_amp.py`)**: Deterministic HBM/PCIe/DRAM byte accounting, read/write ratio, and write amplification factor (with optional `pynvml` PCIe sampler).
   - **M4 (`schema.py` / `paged_pool.py`)**: Redundant re-prefill token/byte tracking across rollout-to-train transitions.
   - **M5 (`benchmarks/staleness_probe.py`)**: Bounded staleness $\tau$ vs. convergence reward and throughput curve with clipped off-policy importance sampling.
2. **Core Runtime Modules (`memplane.runtime`)**:
   - `weight_plane.py` — **Dual-Track Zero-Copy Weight Plane**: single read-only packed base track (with optional `variable_bitrate_track`) + ref-counted Copy-on-Write versioned LoRA delta handles.
   - `paged_pool.py` — **Unified Paged State Pool**: cross-tier (`HBM` / `LOCAL_DRAM` / `CXL_EMULATED`) 2 MiB page pool with Radix-style shared prefix ref-counting, zero-copy role transitions (`KV_GEN` → `TRAIN_ACTIVATION`), and emulated CXL/PCIe latency accounting.
   - `near_mem_ops.py` — **Near-Memory Compute Ops**: exact unbiased `stochastic_round_inplace`, host-resident `NearMemoryAdamW` with sparse write tracking, GRPO group advantages, and SMC systematic resampling.
   - `async_scheduler.py` — **Bounded-Staleness Async Scheduler**: version-tagged trajectory queue, staleness rejection ($\tau \le \tau_{\max}$), clipped IS weights, and ESS telemetry.
   - `variable_bitrate.py` — **FTQ-Style 57-Level Packing & Two-Tier KV Compaction**: `1.000`–`8.000` bpw (`0.125` step), FFD `ExtentPacker4KiB`, TP/EP skew-balanced I/O-aware bitrate solver, trellis decode roofline, and atomic hot→cold `TwoTierKVCompactor`.
   - `async_io_backend.py` — **Polled SQ/CQ Direct & Remote Backends**: `DirectPosixPolledBackend` (macOS `F_NOCACHE` / Linux `O_DIRECT`), `LinuxIoUringPolledBackend` (kernel/`liburing` probe + clean fallback), `SimulatedIoUringBackend`, and `MockedRemotePolledTransportBackend` with CRC32 and `EpochFence`.
3. **Phase 2 Unified Execution Engines (`memplane.engines`)**:
   - `sglang_adapter.py` — **SGLang Rollout Adapter**: connects to in-process `sglang.Engine` or HTTP endpoint with RadixAttention shared-prefix accounting and lightweight LoRA delta hot-swap tracking (plus `LocalReferenceRolloutBackend` for CPU testing).
   - `mlx_ftq_streamer.py` — **Apple Silicon / `mlx-lm` FTQ Edge Streamer**: consumes `dynamic_quant` layer sensitivity lists without modifying `mlx-lm`, packs 4 KiB extents, and streams layers via `F_NOCACHE` polled lookahead (with automatic NumPy fallback).
   - `unified_engine.py` — **`MemPlaneUnifiedEngine`**: wires the core runtime modules (`DualTrackWeightPlane`, `UnifiedPagedStatePool`, `NearMemoryAdamW`, `BoundedStalenessScheduler`) with strict page/version ref-counting into a single rollout-train loop emitting `StepProfileRecord` traces.
4. **Hardware Projection Seed (`memplane.modeling.hardware_proj`)**:
   - Projects step time, energy (mJ), write-endurance lifetime, and speedups from Phase 1 JSONL traces onto `A100_PCIe_HostRAM`, `H100_CXL3_PNM`, `HBM4_BaseDie_PIM`, and `NVM_CIM_ReadMostly`.

## Repository Layout

```text
memplane/
├── __init__.py
├── math_tasks.py            # Verifiable math generator + reward parser
├── engines/
│   ├── mlx_ftq_streamer.py  # Apple Silicon / mlx-lm FTQ 4 KiB NVMe streamer
│   ├── sglang_adapter.py    # SGLang RadixAttention rollout & delta-sync adapter
│   └── unified_engine.py    # Phase 2 end-to-end MemPlaneUnifiedEngine
├── profiler/
│   ├── schema.py            # JSONL dataclasses & logger
│   ├── time_breakdown.py    # M1 phase timer & straggler bubble
│   ├── mem_anatomy.py       # M2 HBM/DRAM anatomy & fragmentation
│   ├── rw_write_amp.py      # M3 read/write ratio & write amplification
│   └── plot_figures.py      # Publication-grade Figs 1-4 (PDF + PNG)
├── runtime/
│   ├── weight_plane.py      # Module 1: dual-track zero-copy weights
│   ├── paged_pool.py        # Module 2: unified cross-tier paged pool
│   ├── near_mem_ops.py      # Module 3: SIMD-style AdamW, SR, GRPO, SMC
│   ├── async_scheduler.py   # Module 4: bounded-staleness IS scheduler
│   ├── variable_bitrate.py  # FTQ 57-level 4 KiB packing & two-tier KV compaction
│   └── async_io_backend.py  # Direct (F_NOCACHE/O_DIRECT), io_uring probe & remote SQ/CQ
└── modeling/
    └── hardware_proj.py     # Phase 3 CXL-PNM / HBM-PIM / NVM-CIM model
benchmarks/
├── baseline_grpo_sync.py    # --mode dry-run | real
├── staleness_probe.py       # M5 sweep (--mode synthetic | real)
├── ftq_ssd_polled_bench.py  # FTQ 4 KiB packing, direct polled I/O, roofline & edge streaming
├── math_tasks.py            # Compatibility re-export
└── colab_phase1_profile.ipynb
configs/
├── colab_l4_7b.yaml
├── colab_a100_14b_32b.yaml
└── colab_h100_moe_30b.yaml
scripts/
└── collect_colab_results.py # Aggregate metrics.json -> Figs 1-4 & summary
tests/
├── test_memplane.py
└── test_ftq_polled_tiering.py
```

## Quickstart (Local CPU Dry-Run)

```bash
pip install -e ".[dev]"
pytest -v

python benchmarks/baseline_grpo_sync.py --mode dry-run --steps 5 --output outputs/profile.jsonl
python benchmarks/staleness_probe.py --mode synthetic --steps 60 --output outputs/staleness.jsonl
python benchmarks/ftq_ssd_polled_bench.py --out-json outputs/ftq_ssd_polled_report.json
python -m memplane.profiler.plot_figures --profile-log outputs/profile.jsonl --staleness-log outputs/staleness.jsonl --out-dir outputs/figs
python -m memplane.modeling.hardware_proj --profile-log outputs/profile.jsonl --out outputs/hw_proj.json
```

## Colab Quickstart

Open `benchmarks/colab_phase1_profile.ipynb` in Google Colab (L4 24GB / A100 40–80GB / H100 80GB + High-RAM). The notebook auto-detects the GPU tier, mounts Google Drive (when available) to persist JSONL traces across disconnects, runs real-GPU M1–M4 (`sync_lora_offload` vs `memplane_dual_track`, optional `sync_full_offload`) and M5 bounded-staleness GRPO sweeps on verifiable math tasks, and renders Figs 1–4 plus the hardware projection inline.

- Leave `QUICK_SMOKE = True` in Cell 1 for a fast 2–3 minute real-GPU check with `Qwen/Qwen2.5-1.5B-Instruct` (`--max-new-tokens 256`).
- Set `QUICK_SMOKE = False` for the full GPU-tier sweep (`7B` / `14B` / `30B-A3B` MoE, `--dataset gsm8k` or `synthetic_math`).

## Phase 1 Empirical Results

![fig1_time_breakdown](results/figs/fig1_time_breakdown.png)
![fig2_memory_anatomy](results/figs/fig2_memory_anatomy.png)
![fig3_write_amp_rw](results/figs/fig3_write_amp_rw.png)
![fig4_staleness_curve](results/figs/fig4_staleness_curve.png)

See [`results/SUMMARY.md`](results/SUMMARY.md) for the full metrics table.

## License

Apache-2.0
