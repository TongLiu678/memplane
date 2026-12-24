# MemPlane Phase 1 — Collected Results Summary

## M1–M4 GRPO Profiling

| Source | Strategy | Count | Mean Step (ms) | Tokens/s | Write Amp | R/W Ratio | Base Copies | Mean Reward |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `memplane_phase1_grpo_smoke_v3` | `sync_lora_offload` | 3 | 48774.6 | 15.4 | 8.00x | 2330.53x | 2.0x | 0.500 |
| `memplane_phase1_grpo_smoke_v3` | `memplane_dual_track` | 3 | 47934.6 | 15.5 | 55.82x | 2854.80x | 1.0x | 0.267 |

## Hardware Projections (`memplane_dual_track`)

| Target Hardware | Proj. Step (ms) | Speedup | Energy (mJ/step) | NVM Endurance (hrs) |
|---|---:|---:|---:|---:|
| `A100_PCIe_HostRAM` | 47934.6 | 1.00x | 6132.47 | ∞ (DRAM/HBM) |
| `H100_CXL3_PNM` | 18974.9 | 2.53x | 4292.31 | ∞ (DRAM/HBM) |
| `HBM4_BaseDie_PIM` | 10272.9 | 4.67x | 2452.79 | ∞ (DRAM/HBM) |
| `NVM_CIM_ReadMostly` | 13286.5 | 3.61x | 698.79 | 5921069.6 |

## Artifacts
- `profile_real.jsonl` — reconstructed M1–M4 records
- `hw_proj.json` — PIM / PNM / CIM hardware projection
- `figs/` — publication-grade figures (PDF + 300 DPI PNG)
