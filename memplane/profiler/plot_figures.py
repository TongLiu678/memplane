"""Publication-grade figure generator (Figs 1-4, PDF + 300 DPI PNG)."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from memplane.profiler.schema import StepProfileRecord, load_records

_PALETTE = {
    "rollout_decode_ms": "#2B6CB0",
    "straggler_bubble_ms": "#63B3ED",
    "weight_sync_repack_ms": "#DD6B20",
    "redundant_prefill_ms": "#E53E3E",
    "forward_ms": "#38A169",
    "backward_ms": "#2F855A",
    "optimizer_offload_ms": "#805AD5",
    "other_ms": "#A0AEC0",
}

_PHASE_LABELS = {
    "rollout_decode_ms": "Rollout Decode",
    "straggler_bubble_ms": "Straggler Bubble",
    "weight_sync_repack_ms": "Weight Sync / Repack",
    "redundant_prefill_ms": "Redundant Prefill",
    "forward_ms": "Train Forward",
    "backward_ms": "Train Backward",
    "optimizer_offload_ms": "Optimizer / Offload",
    "other_ms": "Other",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "grid.alpha": 0.25,
            "figure.facecolor": "white",
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def _group_by_strategy(records: list[StepProfileRecord]) -> dict[str, list[StepProfileRecord]]:
    grouped: dict[str, list[StepProfileRecord]] = defaultdict(list)
    for r in records:
        grouped[r.strategy].append(r)
    return dict(grouped)


def plot_fig1_time_breakdown(records: list[StepProfileRecord], out_dir: Path) -> tuple[Path, Path]:
    """Fig 1 (M1): Stacked per-step phase time breakdown across strategies."""
    grouped = _group_by_strategy(records)
    strategies = list(grouped.keys())
    x = np.arange(len(strategies))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.3, 1.0]})
    bottoms_abs = np.zeros(len(strategies))
    bottoms_pct = np.zeros(len(strategies))

    totals = np.array(
        [np.mean([r.timing.total_ms for r in grouped[s]]) for s in strategies],
        dtype=np.float64,
    )
    totals_safe = np.where(totals > 0, totals, 1.0)

    for key, label in _PHASE_LABELS.items():
        vals = np.array(
            [np.mean([getattr(r.timing, key) for r in grouped[s]]) for s in strategies],
            dtype=np.float64,
        )
        if np.all(vals == 0):
            continue
        ax1.bar(x, vals / 1000.0, bottom=bottoms_abs / 1000.0, label=label, color=_PALETTE[key], width=0.58)
        pcts = (vals / totals_safe) * 100.0
        ax2.bar(x, pcts, bottom=bottoms_pct, label=label, color=_PALETTE[key], width=0.58)
        bottoms_abs += vals
        bottoms_pct += pcts

    ax1.set_xticks(x)
    ax1.set_xticklabels(strategies, rotation=15, ha="right")
    ax1.set_ylabel("Step Time (s)")
    ax1.set_title("M1: Absolute Step Time Breakdown")
    ax1.grid(axis="y")

    ax2.set_xticks(x)
    ax2.set_xticklabels(strategies, rotation=15, ha="right")
    ax2.set_ylabel("Share of Step Time (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("M1: Normalized Phase Composition")
    ax2.grid(axis="y")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08), fontsize=8.5)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig1_time_breakdown")


def plot_fig2_memory_anatomy(records: list[StepProfileRecord], out_dir: Path) -> tuple[Path, Path]:
    """Fig 2 (M2): HBM vs Host DRAM memory components and duplicate weight copies."""
    grouped = _group_by_strategy(records)
    strategies = list(grouped.keys())
    x = np.arange(len(strategies))
    gb = 1024.0**3

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), gridspec_kw={"width_ratios": [1.4, 0.9]})

    comp_specs = [
        ("base_weights_bytes", "Base Weights", "#2B6CB0"),
        ("kv_cache_bytes", "KV Cache", "#38A169"),
        ("activations_bytes", "Activations", "#DD6B20"),
        ("optimizer_states_bytes", "Optimizer States", "#805AD5"),
        ("fragmentation_bytes", "Allocator Fragmentation", "#E53E3E"),
    ]
    bottoms = np.zeros(len(strategies))
    for attr, label, color in comp_specs:
        vals = np.array(
            [np.mean([getattr(r.memory, attr) for r in grouped[s]]) / gb for s in strategies],
            dtype=np.float64,
        )
        ax1.bar(x, vals, bottom=bottoms, label=label, color=color, width=0.56)
        bottoms += vals

    ax1.set_xticks(x)
    ax1.set_xticklabels(strategies, rotation=15, ha="right")
    ax1.set_ylabel("Memory Footprint (GiB)")
    ax1.set_title("M2: Peak State Anatomy (Logical + Frag)")
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", fontsize=8.2)

    copies = np.array(
        [np.mean([r.memory.base_weight_copies for r in grouped[s]]) for s in strategies],
        dtype=np.float64,
    )
    bars = ax2.bar(x, copies, color=["#E53E3E" if c > 1.5 else "#38A169" for c in copies], width=0.5)
    for bar, c in zip(bars, copies):
        ax2.text(bar.get_x() + bar.get_width() / 2, c + 0.08, f"{c:.1f}x", ha="center", va="bottom", fontsize=9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(strategies, rotation=15, ha="right")
    ax2.set_ylabel("Resident Base-Weight Copies")
    ax2.set_ylim(0, max(3.5, float(np.max(copies)) * 1.3))
    ax2.set_title("M2: Base-Weight Duplication Factor")
    ax2.grid(axis="y")

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_memory_anatomy")


def plot_fig3_write_amp_rw(records: list[StepProfileRecord], out_dir: Path) -> tuple[Path, Path]:
    """Fig 3 (M3): Read/write ratio and write amplification comparison."""
    grouped = _group_by_strategy(records)
    strategies = list(grouped.keys())
    x = np.arange(len(strategies))

    rw_ratios = np.array(
        [np.mean([r.write_amp.read_write_ratio for r in grouped[s]]) for s in strategies],
        dtype=np.float64,
    )
    waf_vals = np.array(
        [
            np.mean(
                [
                    r.write_amp.write_amplification_factor
                    for r in grouped[s]
                    if np.isfinite(r.write_amp.write_amplification_factor)
                ]
                or [0.0]
            )
            for s in strategies
        ],
        dtype=np.float64,
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
    b1 = ax1.bar(x, rw_ratios, color="#2B6CB0", width=0.52)
    for bar, v in zip(b1, rw_ratios):
        ax1.text(bar.get_x() + bar.get_width() / 2, v * 1.03 + 0.05, f"{v:.1f}x", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(strategies, rotation=15, ha="right")
    ax1.set_ylabel("Read / Write Byte Ratio")
    ax1.set_title("M3: Read-Mostly Traffic Ratio")
    ax1.grid(axis="y")

    b2 = ax2.bar(x, np.maximum(waf_vals, 1e-2), color="#DD6B20", width=0.52)
    ax2.set_yscale("log")
    for bar, v in zip(b2, waf_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, max(v, 1e-2) * 1.15, f"{v:.1f}x", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(strategies, rotation=15, ha="right")
    ax2.set_ylabel("Write Amplification (Physical / Logical, log)")
    ax2.set_title("M3: Write Amplification Factor")
    ax2.grid(axis="y", which="both")

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_write_amp_rw")


def _load_staleness_log(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def plot_fig4_staleness_curve(staleness_rows: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    """Fig 4 (M5): Reward convergence and throughput vs staleness tau."""
    by_tau: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in staleness_rows:
        by_tau[int(row["tau"])].append(row)

    taus = sorted(by_tau.keys())
    cmap = plt.get_cmap("viridis")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0))
    final_rewards: list[float] = []
    throughputs: list[float] = []

    for idx, tau in enumerate(taus):
        series = sorted(by_tau[tau], key=lambda r: int(r["step"]))
        steps = [int(r["step"]) for r in series]
        rewards = [float(r["reward"]) for r in series]
        color = cmap(idx / max(1, len(taus) - 1))
        ax1.plot(steps, rewards, label=f"τ={tau}", color=color, linewidth=1.8)
        tail = rewards[max(0, len(rewards) - max(1, len(rewards) // 5)) :]
        final_rewards.append(float(np.mean(tail)))
        throughputs.append(float(np.mean([float(r.get("throughput_rel", 1.0)) for r in series])))

    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Mean Reward")
    ax1.set_title("M5: Reward Convergence vs. Staleness τ")
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=8.5)

    ax2_t = ax2.twinx()
    l1 = ax2.plot(taus, final_rewards, "o-", color="#2B6CB0", linewidth=2.0, label="Final Reward")
    l2 = ax2_t.plot(taus, throughputs, "s--", color="#DD6B20", linewidth=2.0, label="Rel. Throughput")
    ax2.set_xlabel("Max Staleness τ (steps)")
    ax2.set_ylabel("Final Mean Reward", color="#2B6CB0")
    ax2_t.set_ylabel("Relative Throughput (x)", color="#DD6B20")
    ax2.set_title("M5: Reward vs. Throughput Trade-off")
    ax2.grid(True)
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="center right", fontsize=8.5)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_staleness_curve")


def generate_all_figures(
    profile_log: str | Path,
    out_dir: str | Path,
    staleness_log: str | Path | None = None,
) -> list[Path]:
    """Generate Figs 1-3 (and Fig 4 when staleness_log is provided)."""
    _configure_style()
    out = Path(out_dir)
    records = load_records(profile_log)
    if not records:
        raise ValueError(f"No profile records found in {profile_log}")

    created: list[Path] = []
    created.extend(plot_fig1_time_breakdown(records, out))
    created.extend(plot_fig2_memory_anatomy(records, out))
    created.extend(plot_fig3_write_amp_rw(records, out))

    if staleness_log is not None and Path(staleness_log).exists():
        rows = _load_staleness_log(Path(staleness_log))
        if rows:
            created.extend(plot_fig4_staleness_curve(rows, out))

    return created


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate MemPlane Phase 1 Figs 1-4.")
    parser.add_argument("--profile-log", required=True, help="Path to M1-M4 JSONL profile log.")
    parser.add_argument("--staleness-log", default=None, help="Optional path to M5 staleness JSONL log.")
    parser.add_argument("--out-dir", required=True, help="Directory for PDF and PNG outputs.")
    args = parser.parse_args(argv)

    created = generate_all_figures(args.profile_log, args.out_dir, args.staleness_log)
    for p in created:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
