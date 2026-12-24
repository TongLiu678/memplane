"""Module 4: Bounded-Staleness Asynchronous Scheduler with clipped IS correction."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TrajectoryItem:
    """Single rollout trajectory tagged with the delta version that generated it."""

    traj_id: str
    delta_version: int
    prompt_tokens: int
    gen_tokens: int
    reward: float
    behavior_logprobs: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    prefix_key: str | None = None


class BoundedStalenessScheduler:
    """Version-tagged trajectory queue enforcing staleness bound τ_max and IS clipping."""

    def __init__(
        self,
        max_staleness: int = 2,
        clip_eps_low: float = 0.2,
        clip_eps_high: float = 0.28,
    ) -> None:
        if max_staleness < 0:
            raise ValueError("max_staleness must be >= 0")
        self.max_staleness = max_staleness
        self.clip_eps_low = clip_eps_low
        self.clip_eps_high = clip_eps_high
        self._queue: deque[TrajectoryItem] = deque()

        self.total_enqueued: int = 0
        self.total_accepted: int = 0
        self.total_rejected_stale: int = 0
        self.staleness_histogram: dict[int, int] = {}

    def enqueue(self, item: TrajectoryItem) -> None:
        self._queue.append(item)
        self.total_enqueued += 1

    def pop_batch(self, current_version: int, batch_size: int) -> list[TrajectoryItem]:
        """Drain up to ``batch_size`` trajectories satisfying τ = current - item.version <= τ_max."""
        accepted: list[TrajectoryItem] = []
        while self._queue and len(accepted) < batch_size:
            item = self._queue.popleft()
            tau = current_version - item.delta_version
            if tau > self.max_staleness:
                self.total_rejected_stale += 1
                continue
            if tau < 0:
                # Generated on a future version; defer back to queue end
                self._queue.append(item)
                break
            self.total_accepted += 1
            self.staleness_histogram[tau] = self.staleness_histogram.get(tau, 0) + 1
            accepted.append(item)
        return accepted

    def compute_is_weights(
        self,
        current_logprobs: np.ndarray | list[float],
        behavior_logprobs: np.ndarray | list[float],
    ) -> tuple[np.ndarray, float]:
        """Compute clipped off-policy importance sampling ratios and effective sample size (ESS)."""
        curr = np.asarray(current_logprobs, dtype=np.float64)
        beh = np.asarray(behavior_logprobs, dtype=np.float64)
        if curr.shape != beh.shape:
            raise ValueError(f"Logprob shape mismatch: {curr.shape} vs {beh.shape}")
        if curr.size == 0:
            return curr, 0.0

        log_ratio = np.clip(curr - beh, -20.0, 20.0)
        raw_ratio = np.exp(log_ratio)
        clipped = np.clip(raw_ratio, 1.0 - self.clip_eps_low, 1.0 + self.clip_eps_high)
        denom = np.sum(clipped * clipped)
        ess = float((np.sum(clipped) ** 2) / denom) if denom > 0.0 else 0.0
        return clipped, ess

    def stats(self) -> dict[str, object]:
        return {
            "max_staleness": self.max_staleness,
            "pending": len(self._queue),
            "total_enqueued": self.total_enqueued,
            "total_accepted": self.total_accepted,
            "total_rejected_stale": self.total_rejected_stale,
            "staleness_histogram": dict(self.staleness_histogram),
        }
