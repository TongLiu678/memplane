"""Module 4: Bounded-Staleness Asynchronous Scheduler with clipped IS correction."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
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
    group_id: str | None = None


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
        self.total_accepted_groups: int = 0
        self.total_rejected_groups: int = 0
        self.total_commit_accepted: int = 0
        self.total_commit_rejected_stale: int = 0
        self.total_commit_rejected_future: int = 0
        self.total_commit_accepted_groups: int = 0
        self.total_commit_rejected_groups: int = 0
        self.staleness_histogram: dict[int, int] = {}
        self.commit_staleness_histogram: dict[int, int] = {}

    def enqueue(self, item: TrajectoryItem) -> None:
        self._queue.append(item)
        self.total_enqueued += 1

    def pop_batch(self, current_version: int, batch_size: int) -> list[TrajectoryItem]:
        """Drain up to ``batch_size`` trajectories satisfying τ = current - item.version <= τ_max.

        Trajectories carrying a non-``None`` ``group_id`` are admitted, deferred, or
        rejected atomically across all queued members sharing that ``group_id`` to
        prevent GRPO group survivorship bias (CE-3).
        """
        accepted: list[TrajectoryItem] = []
        deferred: list[TrajectoryItem] = []
        while self._queue and len(accepted) < batch_size:
            item = self._queue.popleft()
            if item.group_id is not None:
                gid = item.group_id
                group = [item]
                remaining: deque[TrajectoryItem] = deque()
                while self._queue:
                    other = self._queue.popleft()
                    if other.group_id == gid:
                        group.append(other)
                    else:
                        remaining.append(other)
                self._queue = remaining

                taus = [current_version - member.delta_version for member in group]
                if any(tau > self.max_staleness for tau in taus):
                    self.total_rejected_stale += len(group)
                    self.total_rejected_groups += 1
                    continue
                if any(tau < 0 for tau in taus) or len(group) > (batch_size - len(accepted)):
                    deferred.extend(group)
                    continue
                for member, tau in zip(group, taus):
                    self.total_accepted += 1
                    self.staleness_histogram[tau] = self.staleness_histogram.get(tau, 0) + 1
                    accepted.append(member)
                self.total_accepted_groups += 1
                continue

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
        if deferred:
            self._queue.extend(deferred)
        return accepted

    def validate_commit_batch(
        self,
        items: Sequence[TrajectoryItem],
        commit_version: int,
        *,
        requeue_future: bool = False,
    ) -> list[TrajectoryItem]:
        """Phase-2 commit-time staleness barrier enforcing 0 <= τ <= τ_max (Inv-6 / EC-3).

        Re-validates dequeued trajectories immediately before gradient accumulation /
        optimizer commit so epoch advances or visibility lags between ``pop_batch``
        and commit cannot bypass ``max_staleness``.

        Items sharing a non-``None`` ``group_id`` are admitted or rejected atomically
        across all members present in ``items`` to preserve GRPO group integrity (CE-3):
        if any member has ``tau > max_staleness``, the entire group is rejected as stale
        (and never re-queued); otherwise if any member has ``tau < 0``, the entire group
        is rejected as future (and appended back to the queue when ``requeue_future=True``).
        """
        if isinstance(commit_version, bool) or not isinstance(commit_version, int):
            raise TypeError(f"commit_version must be int, got {type(commit_version).__name__}")
        if commit_version < 0:
            raise ValueError("commit_version must be non-negative")

        if not items:
            return []

        grouped: dict[str, list[TrajectoryItem]] = {}
        for item in items:
            if item.group_id is not None:
                grouped.setdefault(item.group_id, []).append(item)

        admitted: list[TrajectoryItem] = []
        seen_groups: set[str] = set()
        for item in items:
            if item.group_id is not None:
                gid = item.group_id
                if gid in seen_groups:
                    continue
                seen_groups.add(gid)
                group = grouped[gid]
                taus = [commit_version - member.delta_version for member in group]
                if any(tau > self.max_staleness for tau in taus):
                    self.total_commit_rejected_stale += len(group)
                    self.total_commit_rejected_groups += 1
                    continue
                if any(tau < 0 for tau in taus):
                    self.total_commit_rejected_future += len(group)
                    self.total_commit_rejected_groups += 1
                    if requeue_future:
                        self._queue.extend(group)
                    continue
                for member, tau in zip(group, taus):
                    self.total_commit_accepted += 1
                    self.commit_staleness_histogram[tau] = (
                        self.commit_staleness_histogram.get(tau, 0) + 1
                    )
                    admitted.append(member)
                self.total_commit_accepted_groups += 1
                continue

            tau = commit_version - item.delta_version
            if tau > self.max_staleness:
                self.total_commit_rejected_stale += 1
                continue
            if tau < 0:
                self.total_commit_rejected_future += 1
                if requeue_future:
                    self._queue.append(item)
                continue
            self.total_commit_accepted += 1
            self.commit_staleness_histogram[tau] = (
                self.commit_staleness_histogram.get(tau, 0) + 1
            )
            admitted.append(item)
        return admitted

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
            "total_accepted_groups": self.total_accepted_groups,
            "total_rejected_groups": self.total_rejected_groups,
            "total_commit_accepted": self.total_commit_accepted,
            "total_commit_rejected_stale": self.total_commit_rejected_stale,
            "total_commit_rejected_future": self.total_commit_rejected_future,
            "total_commit_accepted_groups": self.total_commit_accepted_groups,
            "total_commit_rejected_groups": self.total_commit_rejected_groups,
            "staleness_histogram": dict(self.staleness_histogram),
            "commit_staleness_histogram": dict(self.commit_staleness_histogram),
        }
