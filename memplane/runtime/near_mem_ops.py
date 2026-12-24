"""Module 3: Near-memory compute kernels (stochastic rounding, AdamW, GRPO, SMC)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def stochastic_round_inplace(
    arr: np.ndarray,
    step_size: float,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, int]:
    """Apply exact unbiased stochastic rounding onto multiples of ``step_size``.

    For each element x, let q = x / step_size, floor = floor(q), frac = q - floor.
    Rounds up to floor + 1 with probability frac, else down to floor.
    In expectation E[SR(x)] == x strictly.

    Returns ``(arr, num_changed_elements)``.
    """
    if step_size <= 0.0:
        raise ValueError("step_size must be positive")
    if rng is None:
        rng = np.random.default_rng()

    before = arr.copy()
    scaled = arr.astype(np.float64, copy=False) / step_size
    floored = np.floor(scaled)
    frac = scaled - floored
    u = rng.random(size=arr.shape)
    rounded = np.where(u < frac, floored + 1.0, floored) * step_size
    arr[...] = rounded.astype(arr.dtype, copy=False)
    changed = int(np.count_nonzero(arr != before))
    return arr, changed


@dataclass
class OptimizerStepStats:
    """Telemetry from a single host-resident NearMemoryAdamW update."""

    host_read_bytes: int
    host_write_bytes: int
    total_elements: int
    changed_elements: int

    @property
    def sparse_write_ratio(self) -> float:
        if self.total_elements <= 0:
            return 0.0
        return self.changed_elements / self.total_elements


class NearMemoryAdamW:
    """Host-resident AdamW optimizer for low-rank adapters with optional stochastic rounding."""

    def __init__(
        self,
        params: dict[str, np.ndarray],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        sr_step_size: float | None = None,
        seed: int = 0,
    ) -> None:
        self.params = params
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.sr_step_size = sr_step_size
        self.rng = np.random.default_rng(seed)
        self._m: dict[str, np.ndarray] = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}
        self._v: dict[str, np.ndarray] = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}
        self._t: int = 0

    def step(self, grads: dict[str, np.ndarray]) -> OptimizerStepStats:
        """Perform one AdamW step purely in host memory and report byte/sparsity telemetry."""
        self._t += 1
        bc1 = 1.0 - self.beta1**self._t
        bc2 = 1.0 - self.beta2**self._t

        read_bytes = 0
        write_bytes = 0
        total_elems = 0
        changed_elems = 0

        for name, param in self.params.items():
            if name not in grads:
                continue
            g = grads[name].astype(np.float32, copy=False)
            m = self._m[name]
            v = self._v[name]

            # Read: param + grad + m + v
            read_bytes += int(param.nbytes + g.nbytes + m.nbytes + v.nbytes)
            total_elems += int(param.size)

            m *= self.beta1
            m += (1.0 - self.beta1) * g
            v *= self.beta2
            v += (1.0 - self.beta2) * (g * g)

            m_hat = m / bc1
            v_hat = v / bc2
            update = m_hat / (np.sqrt(v_hat) + self.eps)

            if self.sr_step_size is not None:
                candidate = param.astype(np.float32, copy=True)
                if self.weight_decay != 0.0:
                    candidate *= 1.0 - self.lr * self.weight_decay
                candidate -= self.lr * update
                # Track exact changes at quantization step granularity
                prev = param.copy()
                stochastic_round_inplace(candidate, self.sr_step_size, rng=self.rng)
                param[...] = candidate.astype(param.dtype, copy=False)
                changed = int(np.count_nonzero(param != prev))
                changed_elems += changed
                # Sparse physical param write + optimizer state updates
                write_bytes += int(changed * param.itemsize + m.nbytes + v.nbytes)
            else:
                prev = param.copy()
                if self.weight_decay != 0.0:
                    param[...] = (param * (1.0 - self.lr * self.weight_decay) - self.lr * update).astype(
                        param.dtype, copy=False
                    )
                else:
                    param[...] = (param - self.lr * update).astype(param.dtype, copy=False)
                changed = int(np.count_nonzero(param != prev))
                changed_elems += changed
                write_bytes += int(param.nbytes + m.nbytes + v.nbytes)

        return OptimizerStepStats(
            host_read_bytes=read_bytes,
            host_write_bytes=write_bytes,
            total_elements=total_elems,
            changed_elements=changed_elems,
        )


def compute_grpo_group_advantages(rewards: np.ndarray | list[float], eps: float = 1e-8) -> np.ndarray:
    """Group-relative normalized advantages for GRPO: (r - mean(r)) / (std(r) + eps)."""
    r = np.asarray(rewards, dtype=np.float64)
    if r.size == 0:
        return r
    mean = np.mean(r)
    std = np.std(r)
    return (r - mean) / (std + eps)


def smc_resample_indices(
    log_weights: np.ndarray | list[float],
    ess_threshold: float = 0.5,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float, bool]:
    """Systematic resampling for SMC particle filtering when ESS/N falls below threshold.

    Returns ``(indices, ess, resampled)``.
    """
    lw = np.asarray(log_weights, dtype=np.float64)
    n = lw.size
    if n == 0:
        return np.array([], dtype=np.int64), 0.0, False
    if rng is None:
        rng = np.random.default_rng()

    lw_shifted = lw - np.max(lw)
    weights = np.exp(lw_shifted)
    w_sum = np.sum(weights)
    if w_sum <= 0.0 or not np.isfinite(w_sum):
        weights = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        weights /= w_sum

    ess = float(1.0 / np.sum(weights * weights))
    if ess >= ess_threshold * n:
        return np.arange(n, dtype=np.int64), ess, False

    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    u0 = rng.random() / n
    positions = u0 + np.arange(n, dtype=np.float64) / n
    indices = np.searchsorted(cdf, positions, side="right")
    indices = np.clip(indices, 0, n - 1).astype(np.int64)
    return indices, ess, True
