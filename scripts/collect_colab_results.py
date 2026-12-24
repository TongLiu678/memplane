"""Collect completed Colab Phase 1 metrics.json payloads and render Figs 1-4 + SUMMARY.md."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable regardless of cwd.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from memplane.modeling.hardware_proj import project_records
from memplane.profiler.plot_figures import generate_all_figures
from memplane.profiler.schema import StepProfileRecord


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _discover_metrics(done_dir: Path) -> tuple[list[Path], list[Path]]:
    """Scan done/<job_id>/metrics.json and classify into (grpo_files, m5_files)."""
    grpo_files: list[Path] = []
    m5_files: list[Path] = []
    if not done_dir.exists():
        return grpo_files, m5_files

    for metrics_path in sorted(done_dir.glob("*/metrics.json")):
        job_name = metrics_path.parent.name
        if not job_name.startswith("memplane_phase1_"):
            continue
        try:
            data = _load_json(metrics_path)
        except Exception:
            continue
        if isinstance(data.get("records"), list) and data["records"]:
            grpo_files.append(metrics_path)
        elif isinstance(data.get("rows"), list) and data["rows"]:
            m5_files.append(metrics_path)
    return grpo_files, m5_files


def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item) + "\n")


def _format_summary_md(
    grpo_payloads: list[tuple[str, dict[str, Any]]],
    m5_payloads: list[tuple[str, dict[str, Any]]],
    hw_report: dict[str, Any] | None,
) -> str:
    lines: list[str] = ["# MemPlane Phase 1 — Collected Results Summary", ""]

    if grpo_payloads:
        lines.append("## M1–M4 GRPO Profiling")
        lines.append("")
        lines.append(
            "| Source | Strategy | Count | Mean Step (ms) | Tokens/s | Write Amp | R/W Ratio | Base Copies | Mean Reward |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for label, payload in grpo_payloads:
            summary = payload.get("summary", {})
            for strat, stats in summary.items():
                if stats.get("oom") and stats.get("mean_total_ms") is None:
                    lines.append(f"| `{label}` | `{strat}` | 0 | OOM | — | — | — | — | — |")
                    continue
                waf = stats.get("mean_write_amp")
                waf_s = "—" if waf is None else f"{float(waf):.2f}x"
                rew = stats.get("mean_reward")
                rew_s = "—" if rew is None else f"{float(rew):.3f}"
                lines.append(
                    f"| `{label}` | `{strat}` | {stats.get('count', 0)} | "
                    f"{float(stats.get('mean_total_ms', 0.0)):.1f} | "
                    f"{float(stats.get('mean_tokens_per_s', 0.0)):.1f} | "
                    f"{waf_s} | {float(stats.get('mean_rw_ratio', 0.0)):.2f}x | "
                    f"{float(stats.get('mean_base_copies', 0.0)):.1f}x | {rew_s} |"
                )
        lines.append("")

    if m5_payloads:
        lines.append("## M5 Bounded-Staleness Probe")
        lines.append("")
        lines.append("| Source | Tau | Count | Final Reward | Mean ESS | Mean KL | Rel. Throughput |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for label, payload in m5_payloads:
            for tau_key, stats in payload.get("summary", {}).items():
                kl = stats.get("mean_kl_div")
                kl_s = "—" if kl is None else f"{float(kl):.4f}"
                lines.append(
                    f"| `{label}` | `{tau_key}` | {stats.get('count', 0)} | "
                    f"{float(stats.get('final_reward', 0.0)):.3f} | "
                    f"{float(stats.get('mean_ess', 0.0)):.2f} | {kl_s} | "
                    f"{float(stats.get('mean_throughput_rel', 0.0)):.2f}x |"
                )
        lines.append("")

    if hw_report is not None:
        lines.append("## Hardware Projections (`memplane_dual_track`)")
        lines.append("")
        dual = hw_report.get("projections", {}).get("memplane_dual_track", {})
        if dual:
            lines.append("| Target Hardware | Proj. Step (ms) | Speedup | Energy (mJ/step) | NVM Endurance (hrs) |")
            lines.append("|---|---:|---:|---:|---:|")
            for hw_name, stats in dual.items():
                end_h = stats.get("endurance_hours")
                end_s = "∞ (DRAM/HBM)" if end_h is None else f"{float(end_h):.1f}"
                lines.append(
                    f"| `{hw_name}` | {float(stats.get('projected_step_ms', 0.0)):.1f} | "
                    f"{float(stats.get('speedup_vs_baseline_hw', 0.0)):.2f}x | "
                    f"{float(stats.get('energy_mj_per_step', 0.0)):.2f} | {end_s} |"
                )
            lines.append("")

    lines.append("## Artifacts")
    lines.append("- `profile_real.jsonl` — reconstructed M1–M4 records")
    if m5_payloads:
        lines.append("- `staleness_real.jsonl` — reconstructed M5 rows")
    lines.append("- `hw_proj.json` — PIM / PNM / CIM hardware projection")
    lines.append("- `figs/` — publication-grade figures (PDF + 300 DPI PNG)")
    lines.append("")
    return "\n".join(lines)


def collect_results(
    out_dir: str | Path,
    done_dir: str | Path | None = None,
    grpo_metrics: list[str | Path] | None = None,
    m5_metrics: list[str | Path] | None = None,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    grpo_paths: list[Path] = [Path(p) for p in (grpo_metrics or [])]
    m5_paths: list[Path] = [Path(p) for p in (m5_metrics or [])]
    if done_dir is not None and not grpo_paths and not m5_paths:
        disc_grpo, disc_m5 = _discover_metrics(Path(done_dir))
        grpo_paths.extend(disc_grpo)
        m5_paths.extend(disc_m5)

    grpo_payloads: list[tuple[str, dict[str, Any]]] = []
    all_records: list[dict[str, Any]] = []
    for p in grpo_paths:
        data = _load_json(p)
        label = p.parent.name if p.name == "metrics.json" else p.stem
        grpo_payloads.append((label, data))
        all_records.extend(list(data.get("records", [])))

    m5_payloads: list[tuple[str, dict[str, Any]]] = []
    all_rows: list[dict[str, Any]] = []
    for p in m5_paths:
        data = _load_json(p)
        label = p.parent.name if p.name == "metrics.json" else p.stem
        m5_payloads.append((label, data))
        all_rows.extend(list(data.get("rows", [])))

    if not all_records:
        raise ValueError("No GRPO metrics.json records found to collect.")

    profile_jsonl = out / "profile_real.jsonl"
    _write_jsonl(profile_jsonl, all_records)

    staleness_jsonl: Path | None = None
    if all_rows:
        staleness_jsonl = out / "staleness_real.jsonl"
        _write_jsonl(staleness_jsonl, all_rows)

    figs_dir = out / "figs"
    created_figs = generate_all_figures(profile_jsonl, figs_dir, staleness_jsonl)

    step_records = [StepProfileRecord.from_dict(r) for r in all_records if not r.get("metadata", {}).get("oom")]
    hw_report: dict[str, Any] | None = None
    hw_path = out / "hw_proj.json"
    if step_records:
        hw_report = project_records(step_records)
        hw_path.write_text(json.dumps(hw_report, indent=2) + "\n", encoding="utf-8")

    summary_path = out / "SUMMARY.md"
    summary_path.write_text(_format_summary_md(grpo_payloads, m5_payloads, hw_report), encoding="utf-8")

    return {
        "profile_jsonl": str(profile_jsonl),
        "staleness_jsonl": None if staleness_jsonl is None else str(staleness_jsonl),
        "hw_proj_json": str(hw_path) if hw_report is not None else None,
        "summary_md": str(summary_path),
        "figures": [str(p) for p in created_figs],
        "grpo_record_count": len(all_records),
        "m5_row_count": len(all_rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect MemPlane Phase 1 Colab metrics and render Figs 1-4.")
    parser.add_argument("--done-dir", default=None, help="Directory containing completed <job_id>/metrics.json subdirectories.")
    parser.add_argument("--grpo-metrics", nargs="*", default=None, help="Explicit GRPO metrics.json file(s).")
    parser.add_argument("--m5-metrics", nargs="*", default=None, help="Explicit M5 staleness metrics.json file(s).")
    parser.add_argument("--out-dir", required=True, help="Output directory for JSONL, figs, hw_proj.json, SUMMARY.md.")
    args = parser.parse_args(argv)

    result = collect_results(
        out_dir=args.out_dir,
        done_dir=args.done_dir,
        grpo_metrics=args.grpo_metrics,
        m5_metrics=args.m5_metrics,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
