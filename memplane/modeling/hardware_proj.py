"""Phase 3 analytical projection model for CXL-PNM, HBM-PIM, and NVM-CIM targets."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from memplane.profiler.schema import StepProfileRecord, load_records


@dataclass(frozen=True)
class HardwareProfile:
    """Analytical bandwidth, energy, and write-endurance model for a memory tier."""

    name: str
    hbm_bw_gbps: float
    near_mem_bw_gbps: float
    link_bw_gbps: float
    read_pj_per_bit: float
    write_pj_per_bit: float
    link_pj_per_bit: float
    write_endurance_cycles: float | None  # None = practically unlimited (DRAM/HBM)
    capacity_bytes: float
    in_memory_compute_speedup: float


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "A100_PCIe_HostRAM": HardwareProfile(
        name="A100_PCIe_HostRAM",
        hbm_bw_gbps=1555.0,
        near_mem_bw_gbps=120.0,
        link_bw_gbps=25.0,
        read_pj_per_bit=4.0,
        write_pj_per_bit=5.5,
        link_pj_per_bit=14.0,
        write_endurance_cycles=None,
        capacity_bytes=256.0 * (1024**3),
        in_memory_compute_speedup=1.0,
    ),
    "H100_CXL3_PNM": HardwareProfile(
        name="H100_CXL3_PNM",
        hbm_bw_gbps=3350.0,
        near_mem_bw_gbps=512.0,
        link_bw_gbps=64.0,
        read_pj_per_bit=2.8,
        write_pj_per_bit=3.8,
        link_pj_per_bit=7.0,
        write_endurance_cycles=None,
        capacity_bytes=1024.0 * (1024**3),
        in_memory_compute_speedup=1.35,
    ),
    "HBM4_BaseDie_PIM": HardwareProfile(
        name="HBM4_BaseDie_PIM",
        hbm_bw_gbps=6000.0,
        near_mem_bw_gbps=1800.0,
        link_bw_gbps=256.0,
        read_pj_per_bit=1.6,
        write_pj_per_bit=2.4,
        link_pj_per_bit=3.5,
        write_endurance_cycles=None,
        capacity_bytes=288.0 * (1024**3),
        in_memory_compute_speedup=1.75,
    ),
    "NVM_CIM_ReadMostly": HardwareProfile(
        name="NVM_CIM_ReadMostly",
        hbm_bw_gbps=3350.0,
        near_mem_bw_gbps=2400.0,
        link_bw_gbps=64.0,
        read_pj_per_bit=0.45,
        write_pj_per_bit=18.0,
        link_pj_per_bit=7.0,
        write_endurance_cycles=1e7,
        capacity_bytes=2048.0 * (1024**3),
        in_memory_compute_speedup=2.2,
    ),
}


def _bytes_to_mj(nbytes: float, pj_per_bit: float) -> float:
    return (nbytes * 8.0 * pj_per_bit) * 1e-9


def project_strategy(
    records: list[StepProfileRecord],
    hw: HardwareProfile,
    baseline_hw: HardwareProfile,
) -> dict[str, Any]:
    """Project average step latency, energy (mJ), speedup, and endurance for one strategy."""
    n = len(records)
    mean_hbm_r = sum(r.write_amp.hbm_read_bytes for r in records) / n
    mean_hbm_w = sum(r.write_amp.hbm_write_bytes for r in records) / n
    mean_host_r = sum(r.write_amp.host_read_bytes for r in records) / n
    mean_host_w = sum(r.write_amp.host_write_bytes for r in records) / n
    mean_pcie = sum(r.write_amp.pcie_h2d_bytes + r.write_amp.pcie_d2h_bytes for r in records) / n
    mean_phys_w = sum(
        (r.write_amp.physical_write_bytes if r.write_amp.physical_write_bytes > 0 else r.write_amp.total_write_bytes)
        for r in records
    ) / n

    # Compute-bound + memory-bound decomposition from measured step timing
    mean_decode_ms = sum(r.timing.rollout_decode_ms for r in records) / n
    mean_bubble_ms = sum(r.timing.straggler_bubble_ms for r in records) / n
    mean_sync_ms = sum(r.timing.weight_sync_repack_ms for r in records) / n
    mean_prefill_ms = sum(r.timing.redundant_prefill_ms for r in records) / n
    mean_opt_ms = sum(r.timing.optimizer_offload_ms for r in records) / n
    mean_compute_ms = sum(r.timing.forward_ms + r.timing.backward_ms + r.timing.other_ms for r in records) / n

    hbm_scale = baseline_hw.hbm_bw_gbps / hw.hbm_bw_gbps
    near_scale = baseline_hw.near_mem_bw_gbps / hw.near_mem_bw_gbps
    link_scale = baseline_hw.link_bw_gbps / hw.link_bw_gbps

    proj_decode_ms = (mean_decode_ms * hbm_scale) / hw.in_memory_compute_speedup
    proj_sync_ms = mean_sync_ms * link_scale
    proj_prefill_ms = mean_prefill_ms * hbm_scale
    proj_opt_ms = (mean_opt_ms * near_scale) / hw.in_memory_compute_speedup
    proj_step_ms = proj_decode_ms + mean_bubble_ms + proj_sync_ms + proj_prefill_ms + proj_opt_ms + mean_compute_ms

    base_step_ms = (
        mean_decode_ms + mean_bubble_ms + mean_sync_ms + mean_prefill_ms + mean_opt_ms + mean_compute_ms
    )
    speedup = (base_step_ms / proj_step_ms) if proj_step_ms > 0 else 0.0

    # Data movement energy (mJ per step)
    energy_read_mj = _bytes_to_mj(mean_hbm_r + mean_host_r, hw.read_pj_per_bit)
    energy_write_mj = _bytes_to_mj(mean_hbm_w + mean_host_w, hw.write_pj_per_bit)
    energy_link_mj = _bytes_to_mj(mean_pcie, hw.link_pj_per_bit)
    total_energy_mj = energy_read_mj + energy_write_mj + energy_link_mj

    # Endurance lifetime estimate assuming uniform wear-leveling over active capacity
    mean_active_bytes = max(
        1.0,
        sum(
            max(
                r.memory.base_weights_bytes + r.memory.optimizer_states_bytes,
                1,
            )
            for r in records
        )
        / n,
    )
    endurance_hours: float | None = None
    endurance_years: float | None = None
    if hw.write_endurance_cycles is not None and mean_phys_w > 0:
        total_writable_bytes = min(mean_active_bytes, hw.capacity_bytes) * hw.write_endurance_cycles
        steps_lifetime = total_writable_bytes / mean_phys_w
        seconds_lifetime = steps_lifetime * (proj_step_ms / 1000.0)
        endurance_hours = seconds_lifetime / 3600.0
        endurance_years = endurance_hours / (24.0 * 365.25)

    return {
        "hardware": hw.name,
        "projected_step_ms": round(proj_step_ms, 3),
        "baseline_step_ms": round(base_step_ms, 3),
        "speedup_vs_baseline_hw": round(speedup, 3),
        "energy_mj_per_step": round(total_energy_mj, 3),
        "energy_breakdown_mj": {
            "read": round(energy_read_mj, 3),
            "write": round(energy_write_mj, 3),
            "link": round(energy_link_mj, 3),
        },
        "mean_physical_write_gb_per_step": round(mean_phys_w / (1024**3), 4),
        "endurance_hours": None if endurance_hours is None else round(endurance_hours, 2),
        "endurance_years": None if endurance_years is None else round(endurance_years, 3),
    }


def project_records(
    records: list[StepProfileRecord],
    profiles: dict[str, HardwareProfile] | None = None,
) -> dict[str, Any]:
    """Project all strategies present in records across all hardware profiles."""
    if not records:
        raise ValueError("Cannot project empty record list")
    hw_map = profiles if profiles is not None else HARDWARE_PROFILES
    baseline_hw = hw_map.get("A100_PCIe_HostRAM", next(iter(hw_map.values())))

    by_strategy: dict[str, list[StepProfileRecord]] = {}
    for r in records:
        by_strategy.setdefault(r.strategy, []).append(r)

    results: dict[str, Any] = {
        "baseline_hardware": baseline_hw.name,
        "hardware_profiles": {k: asdict(v) for k, v in hw_map.items()},
        "projections": {},
    }
    for strat, strat_records in by_strategy.items():
        results["projections"][strat] = {
            hw_name: project_strategy(strat_records, hw, baseline_hw)
            for hw_name, hw in hw_map.items()
        }
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Project MemPlane Phase 1 traces to PIM/PNM/CIM targets.")
    parser.add_argument("--profile-log", required=True, help="Input JSONL profile trace.")
    parser.add_argument("--out", required=True, help="Output JSON projection report.")
    args = parser.parse_args(argv)

    records = load_records(args.profile_log)
    report = project_records(records)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
