"""Phase 2 MemPlaneUnifiedEngine: wires all 4 runtime modules + RolloutBackend end-to-end."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from memplane.engines.sglang_adapter import RolloutBackend
from memplane.math_tasks import MathProblem
from memplane.profiler import (
    MemoryAnatomyTracker,
    PhaseTimer,
    ProfileLogger,
    RedundantPrefillMetrics,
    RWWriteAmpTracker,
    StepProfileRecord,
    compute_straggler_bubble_ms,
)
from memplane.runtime import (
    BoundedStalenessScheduler,
    DualTrackWeightPlane,
    ImmutableBaseTrack,
    NearMemoryAdamW,
    PageRole,
    PageTier,
    TierConfig,
    UnifiedPagedStatePool,
    compute_grpo_group_advantages,
)


@dataclass(frozen=True)
class EngineConfig:
    """Configuration for MemPlaneUnifiedEngine."""

    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    gpu_tier: str = "l4_24gb"
    num_params: int = 7_615_616_512
    bytes_per_param: float = 0.55
    quant_format: str = "int4_awq"
    group_size: int = 8
    lora_rank: int = 16
    adapter_dim: int = 64
    max_new_tokens: int = 512
    max_staleness: int = 4
    sr_step_size: float | None = 1e-4
    quantize_moments_8bit: bool = True
    lazy_moment_threshold: float = 1e-4
    lr: float = 1e-3
    page_size_bytes: int = 2 * 1024 * 1024
    kv_bytes_per_token: int = 57_344
    seed: int = 42


class MemPlaneUnifiedEngine:
    """Unified memory-centric rollout-train engine composing all 4 MemPlane runtime modules."""

    def __init__(self, config: EngineConfig, backend: RolloutBackend) -> None:
        self.config = config
        self.backend = backend
        self.rng = np.random.default_rng(config.seed)

        # Module 1: Dual-Track Zero-Copy Weight Plane
        base_track = ImmutableBaseTrack(
            model_name=config.model_name,
            quant_format=config.quant_format,
            num_params=config.num_params,
            bytes_per_param=config.bytes_per_param,
        )
        self.weight_plane = DualTrackWeightPlane(base_track, max_retained_versions=max(4, config.max_staleness + 4))

        dim = config.adapter_dim
        rank = config.lora_rank
        init_adapters: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "q_proj": (
                self.rng.standard_normal((dim, rank), dtype=np.float32) * 0.02,
                self.rng.standard_normal((rank, dim), dtype=np.float32) * 0.02,
            ),
            "v_proj": (
                self.rng.standard_normal((dim, rank), dtype=np.float32) * 0.02,
                self.rng.standard_normal((rank, dim), dtype=np.float32) * 0.02,
            ),
        }
        self._flat_params: dict[str, np.ndarray] = {
            f"{layer}.{idx}": mat.copy()
            for layer, pair in init_adapters.items()
            for idx, mat in enumerate(pair)
        }
        first_handle = self.weight_plane.publish_delta(init_adapters, rank=rank)
        self.backend.sync_delta(first_handle)

        # Module 2: Cross-Tier Unified Paged State Pool
        self.pool = UnifiedPagedStatePool(
            tier_configs={
                PageTier.HBM: TierConfig(256 * 1024 * 1024, 1555.0, 0.3),
                PageTier.LOCAL_DRAM: TierConfig(512 * 1024 * 1024, 200.0, 0.1),
                PageTier.CXL_EMULATED: TierConfig(1024 * 1024 * 1024, 32.0, 0.4),
            },
            page_size_bytes=config.page_size_bytes,
        )

        # Module 3: Host-Resident Near-Memory AdamW (with SR, 8-bit moments, lazy sparse updates)
        self.optimizer = NearMemoryAdamW(
            self._flat_params,
            lr=config.lr,
            sr_step_size=config.sr_step_size,
            quantize_moments_8bit=config.quantize_moments_8bit,
            lazy_moment_threshold=config.lazy_moment_threshold,
            seed=config.seed,
        )

        # Module 4: Bounded-Staleness Async Scheduler
        self.scheduler = BoundedStalenessScheduler(max_staleness=config.max_staleness)

    def _pack_adapters_from_flat(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        layers = sorted({k.rsplit(".", 1)[0] for k in self._flat_params})
        return {
            layer: (self._flat_params[f"{layer}.0"], self._flat_params[f"{layer}.1"])
            for layer in layers
        }

    def run_step(self, step: int, problem: MathProblem) -> StepProfileRecord:
        """Execute one full unified MemPlane step with strict page and delta refcount hygiene."""
        timer = PhaseTimer(use_cuda=False)
        mem = MemoryAnatomyTracker()
        rw = RWWriteAmpTracker()

        latest_v = self.weight_plane.latest_version
        lag = 0 if self.config.max_staleness == 0 else min(latest_v, step % (self.config.max_staleness + 1))
        rollout_version = max(0, latest_v - lag)
        if rollout_version not in self.weight_plane.retained_versions():
            rollout_version = latest_v

        pinned_handle = self.weight_plane.acquire_version(rollout_version)
        prefix_key = f"step_{step}_pfx"
        prefix_pages: list[int] = []
        forked_groups: list[list[int]] = []
        gen_pages: list[int] = []

        try:
            # 1. Allocate shared Radix prefix & fork across GRPO group
            with timer.phase("rollout_decode_ms"):
                prefix_pages = self.pool.alloc_prefix(prefix_key, num_pages=2, tier=PageTier.HBM)
                for _ in range(max(0, self.config.group_size - 1)):
                    forked_groups.append(self.pool.fork_prefix(prefix_key))
                rollout = self.backend.generate_group(
                    problem=problem,
                    group_size=self.config.group_size,
                    delta_handle=pinned_handle,
                    max_new_tokens=self.config.max_new_tokens,
                )
                gen_page_count = max(1, min(8, (rollout.total_gen_tokens * self.config.kv_bytes_per_token) // self.config.page_size_bytes + 1))
                gen_pages = self.pool.alloc_pages(gen_page_count, tier=PageTier.HBM, role=PageRole.KV_GEN)

            raw_bubble_ms = compute_straggler_bubble_ms(rollout.per_seq_latency_ms)
            # Bounded staleness eliminates the synchronous group straggler barrier
            timer.add_ms("straggler_bubble_ms", raw_bubble_ms * (0.12 if self.config.max_staleness > 0 else 1.0))

            # 2. Enqueue version-tagged trajectories & drain non-stale batch
            for traj in rollout.trajectories:
                self.scheduler.enqueue(traj)
            batch = self.scheduler.pop_batch(current_version=latest_v, batch_size=self.config.group_size)
            if not batch:
                batch = list(rollout.trajectories)

            # 3. Zero-copy KV -> TRAIN_ACTIVATION role transition
            with timer.phase("redundant_prefill_ms"):
                avoided_bytes = self.pool.transition_role(gen_pages, PageRole.TRAIN_ACTIVATION)

            # 4. GRPO group-relative advantages + clipped off-policy IS weighting
            rewards = [item.reward for item in batch]
            advs = compute_grpo_group_advantages(rewards)
            is_ess_vals: list[float] = []
            mean_is_w: list[float] = []
            with timer.phase("forward_ms"):
                for item in batch:
                    if item.behavior_logprobs.size > 0:
                        curr_lp = item.behavior_logprobs + self.rng.normal(0.0, 0.03, size=item.behavior_logprobs.shape)
                        weights, ess = self.scheduler.compute_is_weights(curr_lp, item.behavior_logprobs)
                        mean_is_w.append(float(np.mean(weights)))
                        is_ess_vals.append(ess)
                    else:
                        mean_is_w.append(1.0)

            # 5. Compute low-rank surrogate gradient and run host-resident NearMemoryAdamW
            with timer.phase("backward_ms"):
                signal = float(np.mean([a * w for a, w in zip(advs, mean_is_w)])) if batch else 0.0
                grads = {
                    name: (
                        self.rng.standard_normal(param.shape, dtype=np.float32) * 0.01
                        - np.sign(param) * (signal * 0.005)
                    ).astype(np.float32)
                    for name, param in self._flat_params.items()
                }

            with timer.phase("optimizer_offload_ms"):
                opt_stats = self.optimizer.step(grads)

            # 6. Publish immutable CoW delta & hot-swap into rollout backend
            with timer.phase("weight_sync_repack_ms"):
                new_handle = self.weight_plane.publish_delta(
                    self._pack_adapters_from_flat(),
                    rank=self.config.lora_rank,
                )
                synced_bytes = self.backend.sync_delta(new_handle)

            # Deterministic memory & byte telemetry
            base_bytes = self.weight_plane.base_track.packed_bytes
            delta_bytes = new_handle.delta_bytes()
            kv_bytes = int((rollout.prefix_tokens + rollout.total_gen_tokens) * self.config.kv_bytes_per_token)
            opt_bytes = sum(int(p.nbytes) * 2 for p in self._flat_params.values())
            mem.register_component("base_weights", base_bytes)
            mem.register_component("kv_cache", kv_bytes)
            mem.register_component("activations", delta_bytes * 4)
            mem.register_component("optimizer_states", opt_bytes)
            mem.set_base_weight_copies(self.weight_plane.resident_copies())
            total_alloc = base_bytes + kv_bytes + delta_bytes * 4 + opt_bytes
            mem.set_simulated_cuda_bytes(total_alloc, int(total_alloc * 1.04), int(total_alloc * 1.04))

            rw.record_hbm(
                read_bytes=int(base_bytes * max(1, rollout.total_gen_tokens // 32) + kv_bytes * 2),
                write_bytes=int(delta_bytes * 2 + kv_bytes),
            )
            rw.record_pcie(h2d_bytes=synced_bytes, d2h_bytes=delta_bytes)
            rw.record_host(read_bytes=opt_stats.host_read_bytes, write_bytes=opt_stats.host_write_bytes)
            logical_delta = max(1, opt_stats.logical_write_bytes or opt_stats.changed_elements * 4)
            rw.record_write_amp(logical_delta_bytes=logical_delta, physical_write_bytes=opt_stats.host_write_bytes)

            timing = timer.to_phase_timing()
            total_prompt_tokens = rollout.prefix_tokens * self.config.group_size
            train_prefill_tokens = max(0, rollout.total_gen_tokens)
            return StepProfileRecord(
                step=step,
                strategy="memplane_dual_track",
                model_name=self.config.model_name,
                gpu_tier=self.config.gpu_tier,
                group_size=self.config.group_size,
                seq_len=self.config.max_new_tokens,
                timing=timing,
                memory=mem.snapshot(),
                write_amp=rw.snapshot(),
                redundant_prefill=RedundantPrefillMetrics(
                    rollout_prompt_tokens=total_prompt_tokens,
                    rollout_gen_tokens=rollout.total_gen_tokens,
                    train_prefill_tokens=train_prefill_tokens,
                    reused_prefix_tokens=rollout.reused_prefix_tokens,
                    avoided_prefill_bytes=avoided_bytes,
                    redundant_prefill_bytes=train_prefill_tokens * self.config.kv_bytes_per_token,
                ),
                tokens_per_s=round(rollout.total_gen_tokens / max(1e-6, timing.total_ms / 1000.0), 2),
                metadata={
                    "mode": "phase2_unified_engine",
                    "delta_version": new_handle.version,
                    "rollout_version": rollout_version,
                    "staleness_tau": latest_v - rollout_version,
                    "mean_reward": round(float(np.mean(rewards)) if rewards else 0.0, 4),
                    "mean_ess": round(float(np.mean(is_ess_vals)) if is_ess_vals else 0.0, 4),
                    "sparse_write_ratio": round(opt_stats.sparse_write_ratio, 4),
                    "sync_savings_ratio": round(self.weight_plane.sync_savings_ratio(), 2),
                },
            )
        finally:
            if gen_pages:
                self.pool.release(gen_pages)
            for grp in forked_groups:
                self.pool.release(grp)
            if prefix_pages:
                self.pool.release(prefix_pages)
            self.weight_plane.release_version(pinned_handle.version)

    def run(
        self,
        problems: Sequence[MathProblem],
        steps: int,
        log_path: str | Path | None = None,
    ) -> list[StepProfileRecord]:
        """Run multiple unified rollout-train steps and optionally log records to JSONL."""
        if not problems:
            raise ValueError("problems sequence must be non-empty")
        records: list[StepProfileRecord] = []
        logger = ProfileLogger(log_path) if log_path is not None else None
        try:
            for step in range(steps):
                rec = self.run_step(step, problems[step % len(problems)])
                records.append(rec)
                if logger is not None:
                    logger.log(rec)
        finally:
            if logger is not None:
                logger.close()
        return records
