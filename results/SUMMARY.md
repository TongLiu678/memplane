# MemPlane Phase 1 — Collected Results Summary

## M1–M4 GRPO Profiling

| Source | Strategy | Count | Mean Step (ms) | Tokens/s | Write Amp | R/W Ratio | Base Copies | Mean Reward |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `memplane_phase1_grpo_smoke_v3` | `sync_lora_offload` | 3 | 48774.6 | 15.4 | 8.00x | 2330.53x | 2.0x | 0.500 |
| `memplane_phase1_grpo_smoke_v3` | `memplane_dual_track` | 3 | 47934.6 | 15.5 | 55.82x | 2854.80x | 1.0x | 0.267 |

## M5 Bounded-Staleness Probe

| Source | Tau | Count | Final Reward | Mean ESS | Mean KL | Rel. Throughput |
|---|---|---:|---:|---:|---:|---:|
| `memplane_phase1_m5_staleness_v2` | `tau_0` | 6 | 0.000 | 219.21 | 0.0000 | 1.00x |
| `memplane_phase1_m5_staleness_v2` | `tau_1` | 6 | 0.250 | 213.73 | -0.0001 | 1.19x |
| `memplane_phase1_m5_staleness_v2` | `tau_2` | 6 | 0.250 | 215.36 | 0.0002 | 1.27x |
| `memplane_phase1_m5_staleness_v2` | `tau_4` | 6 | 0.250 | 220.95 | 0.0004 | 1.31x |
| `memplane_phase1_m5_staleness_v2` | `tau_8` | 6 | 0.500 | 205.55 | 0.0001 | 1.45x |

## Hardware Projections (`memplane_dual_track`)

| Target Hardware | Proj. Step (ms) | Speedup | Energy (mJ/step) | NVM Endurance (hrs) |
|---|---:|---:|---:|---:|
| `A100_PCIe_HostRAM` | 47934.6 | 1.00x | 6132.47 | ∞ (DRAM/HBM) |
| `H100_CXL3_PNM` | 18974.9 | 2.53x | 4292.31 | ∞ (DRAM/HBM) |
| `HBM4_BaseDie_PIM` | 10272.9 | 4.67x | 2452.79 | ∞ (DRAM/HBM) |
| `NVM_CIM_ReadMostly` | 13286.5 | 3.61x | 698.79 | 5921069.6 |

## Artifacts
- `profile_real.jsonl` — reconstructed M1–M4 records
- `staleness_real.jsonl` — reconstructed M5 rows
- `hw_proj.json` — PIM / PNM / CIM hardware projection
- `figs/` — publication-grade figures (PDF + 300 DPI PNG)
