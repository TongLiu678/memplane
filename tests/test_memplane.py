"""Comprehensive CPU test suite for MemPlane profiler, runtime, modeling, and benchmarks."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from memplane import __version__
from memplane.modeling import HARDWARE_PROFILES, project_records
from memplane.profiler import (
    MemoryAnatomyTracker,
    PhaseTimer,
    ProfileLogger,
    RedundantPrefillMetrics,
    RWWriteAmpTracker,
    StepProfileRecord,
    compute_straggler_bubble_ms,
    load_records,
)
from memplane.profiler.plot_figures import generate_all_figures
from memplane.runtime import (
    BoundedStalenessScheduler,
    DualTrackWeightPlane,
    ImmutableBaseTrack,
    NearMemoryAdamW,
    PageRole,
    PageTier,
    TierConfig,
    TrajectoryItem,
    UnifiedPagedStatePool,
    compute_grpo_group_advantages,
    smc_resample_indices,
    stochastic_round_inplace,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_version() -> None:
    assert __version__ == "0.1.0"


# --- Profiler Tests ---


def test_phase_timer_and_straggler_bubble() -> None:
    timer = PhaseTimer(use_cuda=False)
    with timer.phase("rollout_decode_ms"):
        time.sleep(0.005)
    timer.add_ms("weight_sync", 12.5)
    timing = timer.to_phase_timing()
    assert timing.rollout_decode_ms >= 3.0
    assert timing.weight_sync_repack_ms == pytest.approx(12.5)
    assert timing.total_ms >= timing.rollout_decode_ms + 12.5

    assert compute_straggler_bubble_ms([]) == 0.0
    assert compute_straggler_bubble_ms([100.0]) == 0.0
    assert compute_straggler_bubble_ms([10.0, 20.0, 60.0]) == pytest.approx(60.0 - 30.0)


def test_memory_anatomy_tracker() -> None:
    tracker = MemoryAnatomyTracker()
    tracker.register_component("base_weights", 1024)
    tracker.register_component("kv_cache", 512)
    tracker.set_base_weight_copies(2)
    tracker.set_simulated_cuda_bytes(allocated=2000, reserved=2600, peak=3000)

    snap = tracker.snapshot()
    assert snap.base_weights_bytes == 1024
    assert snap.kv_cache_bytes == 512
    assert snap.base_weight_copies == 2
    assert snap.fragmentation_bytes == 600
    assert snap.cuda_peak_bytes == 3000
    assert snap.host_rss_bytes > 0


def test_rw_write_amp_and_logger_roundtrip(tmp_path: Path) -> None:
    rw = RWWriteAmpTracker()
    rw.record_hbm(read_bytes=1000, write_bytes=100)
    rw.record_pcie(h2d_bytes=200, d2h_bytes=50)
    rw.record_host(read_bytes=400, write_bytes=50)
    rw.record_write_amp(logical_delta_bytes=40, physical_write_bytes=200)
    assert rw.start_nvml_sampling() in (True, False)
    rw.stop_nvml_sampling()

    metrics = rw.snapshot()
    assert metrics.read_write_ratio == pytest.approx(1600 / 200)
    assert metrics.write_amplification_factor == pytest.approx(5.0)

    log_path = tmp_path / "trace.jsonl"
    rec = StepProfileRecord(
        step=0,
        strategy="memplane_dual_track",
        model_name="test-7b",
        gpu_tier="cpu",
        group_size=4,
        seq_len=1024,
        write_amp=metrics,
        redundant_prefill=RedundantPrefillMetrics(
            rollout_prompt_tokens=200,
            rollout_gen_tokens=400,
            train_prefill_tokens=100,
            reused_prefix_tokens=500,
        ),
        tokens_per_s=123.4,
    )
    with ProfileLogger(log_path) as logger:
        logger.log(rec)

    loaded = load_records(log_path)
    assert len(loaded) == 1
    assert loaded[0].strategy == "memplane_dual_track"
    assert loaded[0].write_amp.write_amplification_factor == pytest.approx(5.0)
    assert loaded[0].redundant_prefill.reuse_ratio == pytest.approx(500 / 600)


# --- Runtime Module Tests ---


def test_dual_track_weight_plane_cow_isolation() -> None:
    base = ImmutableBaseTrack("Qwen2.5-7B", "int4_awq", num_params=10_000_000, bytes_per_param=0.55)
    plane = DualTrackWeightPlane(base, max_retained_versions=2)

    a = np.ones((8, 4), dtype=np.float32)
    b = np.zeros((4, 8), dtype=np.float32)
    h0 = plane.publish_delta({"q_proj": (a, b)}, rank=4)
    pinned = plane.acquire_version(h0.version)

    # Mutate caller arrays after publish; handle must remain unchanged and read-only
    a[:] = 99.0
    assert np.all(pinned.adapters["q_proj"][0] == 1.0)
    assert not pinned.adapters["q_proj"][0].flags.writeable

    # Publish 3 more versions; pinned v0 must stay alive until released
    plane.publish_delta({"q_proj": (a, b)}, rank=4)
    plane.publish_delta({"q_proj": (a, b)}, rank=4)
    plane.publish_delta({"q_proj": (a, b)}, rank=4)
    assert 0 in plane.retained_versions()
    assert plane.resident_copies() == 1
    assert plane.sync_savings_ratio() > 100.0

    plane.release_version(h0.version)
    # Publishing another version after release must evict unreferenced v0
    plane.publish_delta({"q_proj": (a, b)}, rank=4)
    assert 0 not in plane.retained_versions()
    assert plane.retained_versions() == [3, 4]


def test_unified_paged_state_pool_refcount_role_and_migrate() -> None:
    pool = UnifiedPagedStatePool(
        tier_configs={
            PageTier.HBM: TierConfig(capacity_bytes=8 * 1024 * 1024, bandwidth_gbps=2000.0, latency_us=0.3),
            PageTier.CXL_EMULATED: TierConfig(capacity_bytes=16 * 1024 * 1024, bandwidth_gbps=32.0, latency_us=0.4),
        },
        page_size_bytes=2 * 1024 * 1024,
    )
    p1 = pool.alloc_prefix("prompt-A", num_pages=2, tier=PageTier.HBM)
    p2 = pool.fork_prefix("prompt-A")
    assert p1 == p2
    assert pool.prefix_forks == 1

    # Zero-copy transition KV -> TRAIN_ACTIVATION
    avoided = pool.transition_role(p1, PageRole.TRAIN_ACTIVATION)
    assert avoided == 2 * 2 * 1024 * 1024

    # Migrate to CXL-emulated tier
    moved_bytes, latency_us = pool.migrate_pages(p1, PageTier.CXL_EMULATED)
    assert moved_bytes == 2 * 2 * 1024 * 1024
    assert latency_us > 10.0

    # First release keeps pages alive (refcount 2 -> 1); second frees them
    assert pool.release(p1) == 0
    assert pool.release(p2) == 2
    assert pool.stats()["active_prefixes"] == 0


def test_stochastic_rounding_unbiased() -> None:
    rng = np.random.default_rng(12345)
    target = 0.37
    step = 0.25
    arr = np.full(200_000, target, dtype=np.float64)
    _, changed = stochastic_round_inplace(arr, step_size=step, rng=rng)
    assert changed == 200_000
    assert abs(float(np.mean(arr)) - target) < 0.002
    assert set(np.unique(arr)).issubset({0.25, 0.50})


def test_near_memory_adamw_grpo_and_smc() -> None:
    rng = np.random.default_rng(0)
    params = {"w": np.zeros((16, 16), dtype=np.float32)}
    grads = {"w": rng.standard_normal((16, 16), dtype=np.float32) * 0.01}
    opt = NearMemoryAdamW(params, lr=1e-3, sr_step_size=1e-3, seed=0)
    stats = opt.step(grads)
    assert stats.host_read_bytes > 0
    assert stats.host_write_bytes > 0
    assert 0.0 <= stats.sparse_write_ratio <= 1.0

    adv = compute_grpo_group_advantages([0.0, 0.5, 1.0])
    assert abs(float(np.mean(adv))) < 1e-6
    assert adv[2] > adv[1] > adv[0]

    # Degenerate weights must trigger systematic resampling
    indices, ess, resampled = smc_resample_indices([0.0, -50.0, -50.0, -50.0], ess_threshold=0.5, rng=rng)
    assert resampled is True
    assert ess == pytest.approx(1.0, abs=1e-3)
    assert np.all(indices == 0)

    # Uniform weights must skip resampling
    _, ess_u, resampled_u = smc_resample_indices([0.0, 0.0, 0.0, 0.0], ess_threshold=0.5, rng=rng)
    assert resampled_u is False
    assert ess_u == pytest.approx(4.0)


def test_bounded_staleness_scheduler_and_is_clipping() -> None:
    sched = BoundedStalenessScheduler(max_staleness=2, clip_eps_low=0.2, clip_eps_high=0.28)
    sched.enqueue(TrajectoryItem("old", delta_version=0, prompt_tokens=10, gen_tokens=20, reward=1.0))
    sched.enqueue(TrajectoryItem("ok1", delta_version=2, prompt_tokens=10, gen_tokens=20, reward=0.5))
    sched.enqueue(TrajectoryItem("ok2", delta_version=4, prompt_tokens=10, gen_tokens=20, reward=0.0))

    batch = sched.pop_batch(current_version=4, batch_size=4)
    assert [b.traj_id for b in batch] == ["ok1", "ok2"]
    assert sched.total_rejected_stale == 1

    weights, ess = sched.compute_is_weights([0.0, -5.0, 5.0], [0.0, 0.0, 0.0])
    assert weights[0] == pytest.approx(1.0)
    assert weights[1] == pytest.approx(0.8)
    assert weights[2] == pytest.approx(1.28)
    assert 0.0 < ess <= 3.0


# --- End-to-End Dry-Run, Plotting, Projection & Notebook Validation ---


def test_dry_run_plots_projection_and_notebook(tmp_path: Path) -> None:
    profile_log = tmp_path / "profile.jsonl"
    staleness_log = tmp_path / "staleness.jsonl"
    figs_dir = tmp_path / "figs"

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "baseline_grpo_sync.py"),
            "--mode",
            "dry-run",
            "--steps",
            "3",
            "--output",
            str(profile_log),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "staleness_probe.py"),
            "--mode",
            "synthetic",
            "--steps",
            "25",
            "--output",
            str(staleness_log),
        ],
        check=True,
    )

    records = load_records(profile_log)
    assert len(records) == 9  # 3 strategies * 3 steps

    created = generate_all_figures(profile_log, figs_dir, staleness_log)
    assert len(created) == 8  # 4 figures * (pdf + png)
    for path in created:
        assert path.exists() and path.stat().st_size > 1024

    report = project_records(records)
    assert set(HARDWARE_PROFILES.keys()) == set(report["hardware_profiles"].keys())
    nvm_proj = report["projections"]["memplane_dual_track"]["NVM_CIM_ReadMostly"]
    assert nvm_proj["endurance_hours"] is not None and nvm_proj["endurance_hours"] > 0

    # Validate Colab notebook JSON schema
    nb_path = REPO_ROOT / "benchmarks" / "colab_phase1_profile.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 5


def test_math_tasks_extraction_and_rewards() -> None:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
    try:
        from math_tasks import (
            compute_math_reward,
            extract_numeric_answer,
            generate_math_problems,
            load_problems,
        )
    finally:
        sys.path.pop(0)

    problems = generate_math_problems(9, seed=123)
    assert len(problems) == 9
    assert {p.category for p in problems} == {"arithmetic", "linear_eq", "geometry"}
    assert len(load_problems("synthetic_math", 3, seed=1)) == 3

    assert extract_numeric_answer("Step 1... therefore \\boxed{1,234}") == pytest.approx(1234.0)
    assert extract_numeric_answer("Work shown\n#### 42.5") == pytest.approx(42.5)
    assert extract_numeric_answer("So the answer is 17.") == pytest.approx(17.0)
    assert extract_numeric_answer("no numbers here") is None

    assert compute_math_reward("The answer is \\boxed{60}.", 60.0) == pytest.approx(1.0)
    assert compute_math_reward("The answer is \\boxed{59}.", 60.0) == pytest.approx(0.1)
    assert compute_math_reward("I am not sure.", 60.0) == pytest.approx(0.0)


def test_real_mode_cpu_guards_and_strategy_filter(tmp_path: Path) -> None:
    # --strategies filtering in dry-run mode
    profile_log = tmp_path / "filtered.jsonl"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "baseline_grpo_sync.py"),
            "--mode",
            "dry-run",
            "--strategies",
            "sync_lora_offload,memplane_dual_track",
            "--steps",
            "2",
            "--output",
            str(profile_log),
        ],
        check=True,
    )
    recs = load_records(profile_log)
    assert len(recs) == 4
    assert {r.strategy for r in recs} == {"sync_lora_offload", "memplane_dual_track"}

    # --mode real must fail cleanly with RuntimeError message (not NotImplementedError)
    res_base = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "baseline_grpo_sync.py"),
            "--mode",
            "real",
            "--steps",
            "1",
            "--output",
            str(tmp_path / "real_base.jsonl"),
        ],
        capture_output=True,
        text=True,
    )
    assert res_base.returncode != 0
    assert "NotImplementedError" not in res_base.stderr
    assert "RuntimeError" in res_base.stderr

    res_m5 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "staleness_probe.py"),
            "--mode",
            "real",
            "--steps",
            "1",
            "--output",
            str(tmp_path / "real_m5.jsonl"),
        ],
        capture_output=True,
        text=True,
    )
    assert res_m5.returncode != 0
    assert "NotImplementedError" not in res_m5.stderr
    assert "RuntimeError" in res_m5.stderr


def test_hardware_proj_cli_zero_runtime_warning(tmp_path: Path) -> None:
    profile_log = tmp_path / "profile.jsonl"
    hw_out = tmp_path / "hw_proj.json"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "baseline_grpo_sync.py"),
            "--mode",
            "dry-run",
            "--steps",
            "2",
            "--output",
            str(profile_log),
        ],
        check=True,
    )
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "memplane.modeling.hardware_proj",
            "--profile-log",
            str(profile_log),
            "--out",
            str(hw_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "RuntimeWarning" not in res.stderr
    assert hw_out.exists()
    data = json.loads(hw_out.read_text(encoding="utf-8"))
    assert "projections" in data


def test_phase1_scripts_bundle_isolation_and_metrics_markers(tmp_path: Path) -> None:
    import os
    import shutil

    start_tag = "===COLAB_METRICS_JSON_START==="
    end_tag = "===COLAB_METRICS_JSON_END==="

    # Simulate exact bundle runner bundle layout: only script + memplane/ (no configs/, no benchmarks/math_tasks.py)
    bundle_root = tmp_path / "colab_bundle"
    (bundle_root / "benchmarks").mkdir(parents=True)
    shutil.copytree(REPO_ROOT / "memplane", bundle_root / "memplane")
    shutil.copy2(REPO_ROOT / "benchmarks" / "baseline_grpo_sync.py", bundle_root / "benchmarks" / "baseline_grpo_sync.py")
    shutil.copy2(REPO_ROOT / "benchmarks" / "staleness_probe.py", bundle_root / "benchmarks" / "staleness_probe.py")

    clean_env = dict(os.environ)
    clean_env.pop("PYTHONPATH", None)

    p_base = subprocess.run(
        [
            sys.executable,
            str(bundle_root / "benchmarks" / "baseline_grpo_sync.py"),
            "--mode",
            "dry-run",
            "--steps",
            "1",
            "--group-size",
            "4",
            "--lora-rank",
            "16",
            "--output",
            str(tmp_path / "iso_base.jsonl"),
        ],
        cwd=str(bundle_root),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert start_tag in p_base.stdout and end_tag in p_base.stdout
    base_payload = json.loads(p_base.stdout.split(start_tag, 1)[1].split(end_tag, 1)[0])
    assert base_payload["mode"] == "dry-run"
    assert len(base_payload["records"]) == 3
    assert set(base_payload["summary"].keys()) == {"sync_full", "sync_lora_offload", "memplane_dual_track"}

    p_m5 = subprocess.run(
        [
            sys.executable,
            str(bundle_root / "benchmarks" / "staleness_probe.py"),
            "--mode",
            "synthetic",
            "--taus",
            "0,2",
            "--steps",
            "5",
            "--output",
            str(tmp_path / "iso_m5.jsonl"),
        ],
        cwd=str(bundle_root),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert start_tag in p_m5.stdout and end_tag in p_m5.stdout
    m5_payload = json.loads(p_m5.stdout.split(start_tag, 1)[1].split(end_tag, 1)[0])
    assert m5_payload["mode"] == "synthetic"
    assert m5_payload["taus"] == [0, 2]
    assert set(m5_payload["summary"].keys()) == {"tau_0", "tau_2"}
    assert len(m5_payload["rows"]) == 10


def test_collect_colab_results_end_to_end(tmp_path: Path) -> None:
    start_tag = "===COLAB_METRICS_JSON_START==="
    end_tag = "===COLAB_METRICS_JSON_END==="

    p_base = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "baseline_grpo_sync.py"),
            "--mode",
            "dry-run",
            "--steps",
            "2",
            "--output",
            str(tmp_path / "src_base.jsonl"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    grpo_data = json.loads(p_base.stdout.split(start_tag, 1)[1].split(end_tag, 1)[0])

    p_m5 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "staleness_probe.py"),
            "--mode",
            "synthetic",
            "--taus",
            "0,1,4",
            "--steps",
            "10",
            "--output",
            str(tmp_path / "src_m5.jsonl"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    m5_data = json.loads(p_m5.stdout.split(start_tag, 1)[1].split(end_tag, 1)[0])

    done_dir = tmp_path / "done"
    (done_dir / "memplane_phase1_grpo_mock").mkdir(parents=True)
    (done_dir / "memplane_phase1_m5_mock").mkdir(parents=True)
    (done_dir / "memplane_phase1_grpo_mock" / "metrics.json").write_text(
        json.dumps(grpo_data), encoding="utf-8"
    )
    (done_dir / "memplane_phase1_m5_mock" / "metrics.json").write_text(
        json.dumps(m5_data), encoding="utf-8"
    )

    out_dir = tmp_path / "collected"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "collect_colab_results.py"),
            "--done-dir",
            str(done_dir),
            "--out-dir",
            str(out_dir),
        ],
        check=True,
    )

    assert (out_dir / "profile_real.jsonl").exists()
    assert (out_dir / "staleness_real.jsonl").exists()
    assert (out_dir / "hw_proj.json").exists()
    summary_text = (out_dir / "SUMMARY.md").read_text(encoding="utf-8")
    assert "M1–M4 GRPO Profiling" in summary_text
    assert "M5 Bounded-Staleness Probe" in summary_text
    assert "Hardware Projections" in summary_text
    for stem in ("fig1_time_breakdown", "fig2_memory_anatomy", "fig3_write_amp_rw", "fig4_staleness_curve"):
        for ext in ("pdf", "png"):
            fig = out_dir / "figs" / f"{stem}.{ext}"
            assert fig.exists() and fig.stat().st_size > 1024


def test_phase2_unified_engine_and_sglang_adapter(tmp_path: Path) -> None:
    from memplane.engines import (
        EngineConfig,
        LocalReferenceRolloutBackend,
        MemPlaneUnifiedEngine,
        SGLangRolloutAdapter,
    )
    from memplane.math_tasks import generate_math_problems

    # SGLangRolloutAdapter must instantiate cleanly on CPU without sglang installed
    sgl_adapter = SGLangRolloutAdapter()
    assert isinstance(sgl_adapter.is_sglang_available(), bool)

    cfg = EngineConfig(
        model_name="Qwen/Qwen2.5-7B-Instruct",
        gpu_tier="l4_24gb",
        group_size=4,
        lora_rank=16,
        max_new_tokens=192,
        max_staleness=2,
        sr_step_size=1e-4,
        seed=17,
    )
    backend = LocalReferenceRolloutBackend(seed=17)
    engine = MemPlaneUnifiedEngine(cfg, backend=backend)

    # Verify SGLang adapter delta-sync accounting using a real VersionedDeltaHandle
    h_latest = engine.weight_plane.acquire_version()
    try:
        synced = sgl_adapter.sync_delta(h_latest)
        assert synced == h_latest.delta_bytes()
        assert sgl_adapter.active_delta_version == h_latest.version
    finally:
        engine.weight_plane.release_version(h_latest.version)

    problems = generate_math_problems(4, seed=17)
    log_path = tmp_path / "phase2.jsonl"
    records = engine.run(problems, steps=4, log_path=log_path)
    assert len(records) == 4

    # Runtime invariants
    assert engine.weight_plane.resident_copies() == 1
    assert engine.weight_plane.latest_version >= 4
    assert engine.weight_plane.sync_savings_ratio() > 10.0
    assert engine.pool.avoided_reprefill_bytes > 0
    pool_stats = engine.pool.stats()
    for tier_info in pool_stats["per_tier"].values():  # type: ignore[union-attr]
        assert tier_info["used_pages"] == 0
    assert engine.scheduler.total_accepted > 0

    # End-to-end compatibility with load_records & hardware projection
    loaded = load_records(log_path)
    assert len(loaded) == 4
    report = project_records(loaded)
    assert "memplane_dual_track" in report["projections"]


def test_near_memory_adamw_8bit_lazy_reduces_write_amp() -> None:
    rng = np.random.default_rng(2026)
    shape = (128, 128)
    base_p = np.zeros(shape, dtype=np.float32)

    # Realistic sparse/noisy gradient: 5% strong signal, 95% tiny noise below threshold
    grad = rng.normal(0.0, 2e-4, size=shape).astype(np.float32)
    mask = rng.random(shape) < 0.05
    grad[mask] = rng.normal(0.0, 5e-2, size=int(np.sum(mask))).astype(np.float32)

    opt_fp32 = NearMemoryAdamW(
        {"w": base_p.copy()},
        lr=1e-3,
        sr_step_size=1e-4,
        quantize_moments_8bit=False,
        lazy_moment_threshold=0.0,
        seed=0,
    )
    opt_8bit_lazy = NearMemoryAdamW(
        {"w": base_p.copy()},
        lr=1e-3,
        sr_step_size=1e-4,
        quantize_moments_8bit=True,
        moment_block_size=256,
        lazy_moment_threshold=2e-3,
        seed=0,
    )

    stats_fp32 = opt_fp32.step({"w": grad})
    stats_lazy = opt_8bit_lazy.step({"w": grad})

    # 8-bit blockwise moments must use < 0.35x the memory of dense FP32 moments
    assert stats_lazy.state_footprint_bytes < 0.35 * stats_fp32.state_footprint_bytes
    # Lazy 8-bit updates must slash physical host writes >20x & achieve WAF < 2.0x
    assert stats_lazy.host_write_bytes < 0.05 * stats_fp32.host_write_bytes
    assert stats_lazy.changed_elements > 0
    assert stats_lazy.write_amplification < 2.0
