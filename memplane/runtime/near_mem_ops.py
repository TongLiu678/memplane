"""Module 3: Near-memory compute kernels (stochastic rounding, 8-bit lazy AdamW, GRPO, SMC)."""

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


def _quantize_blockwise_int8(arr: np.ndarray, block_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric block-wise int8 quantization with safe all-zero block handling."""
    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    n = flat.size
    if n == 0:
        return np.zeros((0,), dtype=np.int8), np.zeros((0,), dtype=np.float32)
    num_blocks = (n + block_size - 1) // block_size
    padded_len = num_blocks * block_size
    if padded_len != n:
        padded = np.zeros(padded_len, dtype=np.float32)
        padded[:n] = flat
    else:
        padded = flat
    blocks = padded.reshape(num_blocks, block_size)
    max_abs = np.max(np.abs(blocks), axis=1)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(blocks / scales[:, None]), -127, 127).astype(np.int8)
    return q.reshape(-1)[:n].copy(), scales


def _dequantize_blockwise_int8(
    q: np.ndarray,
    scales: np.ndarray,
    shape: tuple[int, ...],
    block_size: int,
) -> np.ndarray:
    """Inverse of ``_quantize_blockwise_int8``."""
    n = q.size
    if n == 0:
        return np.zeros(shape, dtype=np.float32)
    num_blocks = scales.size
    padded_len = num_blocks * block_size
    if padded_len != n:
        padded = np.zeros(padded_len, dtype=np.float32)
        padded[:n] = q.astype(np.float32)
    else:
        padded = q.astype(np.float32)
    deq = padded.reshape(num_blocks, block_size) * scales[:, None]
    return deq.reshape(-1)[:n].reshape(shape).copy()


def _quantize_blockwise_uint8(arr: np.ndarray, block_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Non-negative block-wise uint8 quantization for AdamW second moment v >= 0."""
    flat = np.maximum(np.asarray(arr, dtype=np.float32).reshape(-1), 0.0)
    n = flat.size
    if n == 0:
        return np.zeros((0,), dtype=np.uint8), np.zeros((0,), dtype=np.float32)
    num_blocks = (n + block_size - 1) // block_size
    padded_len = num_blocks * block_size
    if padded_len != n:
        padded = np.zeros(padded_len, dtype=np.float32)
        padded[:n] = flat
    else:
        padded = flat
    blocks = padded.reshape(num_blocks, block_size)
    max_val = np.max(blocks, axis=1)
    scales = np.where(max_val > 0.0, max_val / 255.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(blocks / scales[:, None]), 0, 255).astype(np.uint8)
    return q.reshape(-1)[:n].copy(), scales


def _dequantize_blockwise_uint8(
    q: np.ndarray,
    scales: np.ndarray,
    shape: tuple[int, ...],
    block_size: int,
) -> np.ndarray:
    """Inverse of ``_quantize_blockwise_uint8``."""
    n = q.size
    if n == 0:
        return np.zeros(shape, dtype=np.float32)
    num_blocks = scales.size
    padded_len = num_blocks * block_size
    if padded_len != n:
        padded = np.zeros(padded_len, dtype=np.float32)
        padded[:n] = q.astype(np.float32)
    else:
        padded = q.astype(np.float32)
    deq = padded.reshape(num_blocks, block_size) * scales[:, None]
    return np.maximum(deq.reshape(-1)[:n].reshape(shape), 0.0).copy()


@dataclass
class OptimizerStepStats:
    """Telemetry from a single host-resident NearMemoryAdamW update."""

    host_read_bytes: int
    host_write_bytes: int
    total_elements: int
    changed_elements: int
    moment_write_bytes: int = 0
    state_footprint_bytes: int = 0
    logical_write_bytes: int = 0

    @property
    def sparse_write_ratio(self) -> float:
        if self.total_elements <= 0:
            return 0.0
        return self.changed_elements / self.total_elements

    @property
    def write_amplification(self) -> float:
        if self.changed_elements <= 0:
            return 0.0
        logical_bytes = self.logical_write_bytes if self.logical_write_bytes > 0 else max(1, self.changed_elements * 4)
        return self.host_write_bytes / logical_bytes


class NearMemoryAdamW:
    """Host-resident AdamW optimizer with optional stochastic rounding, 8-bit moments, and lazy updates."""

    def __init__(
        self,
        params: dict[str, np.ndarray],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        sr_step_size: float | None = None,
        quantize_moments_8bit: bool = False,
        moment_block_size: int = 256,
        lazy_moment_threshold: float = 0.0,
        seed: int = 0,
    ) -> None:
        if moment_block_size <= 0:
            raise ValueError("moment_block_size must be positive")
        if lazy_moment_threshold < 0.0:
            raise ValueError("lazy_moment_threshold must be >= 0.0")
        self.params = params
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.sr_step_size = sr_step_size
        self.quantize_moments_8bit = quantize_moments_8bit
        self.moment_block_size = moment_block_size
        self.lazy_moment_threshold = lazy_moment_threshold
        self.rng = np.random.default_rng(seed)
        self._t: int = 0

        if self.quantize_moments_8bit:
            self._m: dict[str, np.ndarray] = {}
            self._v: dict[str, np.ndarray] = {}
            self._mq: dict[str, np.ndarray] = {}
            self._ms: dict[str, np.ndarray] = {}
            self._vq: dict[str, np.ndarray] = {}
            self._vs: dict[str, np.ndarray] = {}
            for k, val in params.items():
                z = np.zeros_like(val, dtype=np.float32)
                mq, ms = _quantize_blockwise_int8(z, self.moment_block_size)
                vq, vs = _quantize_blockwise_uint8(z, self.moment_block_size)
                self._mq[k], self._ms[k] = mq, ms
                self._vq[k], self._vs[k] = vq, vs
        else:
            self._m = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}
            self._v = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}
            self._mq = {}
            self._ms = {}
            self._vq = {}
            self._vs = {}

    def state_footprint_bytes(self) -> int:
        """Total bytes occupied by optimizer moment buffers (m, v + scales)."""
        if self.quantize_moments_8bit:
            return sum(
                int(self._mq[k].nbytes + self._ms[k].nbytes + self._vq[k].nbytes + self._vs[k].nbytes)
                for k in self._mq
            )
        return sum(int(self._m[k].nbytes + self._v[k].nbytes) for k in self._m)

    def step(self, grads: dict[str, np.ndarray]) -> OptimizerStepStats:
        """Perform one AdamW step purely in host memory and report byte/sparsity telemetry."""
        self._t += 1
        bc1 = 1.0 - self.beta1**self._t
        bc2 = 1.0 - self.beta2**self._t

        read_bytes = 0
        write_bytes = 0
        moment_write_bytes = 0
        logical_write_bytes = 0
        total_elems = 0
        changed_elems = 0

        for name, param in self.params.items():
            if name not in grads:
                continue
            g = grads[name].astype(np.float32, copy=False)
            total_elems += int(param.size)
            use_lazy = self.lazy_moment_threshold > 0.0
            active = (np.abs(g) >= self.lazy_moment_threshold) if use_lazy else None

            if self.quantize_moments_8bit:
                old_mq, old_ms = self._mq[name], self._ms[name]
                old_vq, old_vs = self._vq[name], self._vs[name]
                m = _dequantize_blockwise_int8(old_mq, old_ms, param.shape, self.moment_block_size)
                v = _dequantize_blockwise_uint8(old_vq, old_vs, param.shape, self.moment_block_size)
                read_bytes += int(
                    param.nbytes
                    + g.nbytes
                    + old_mq.nbytes
                    + old_ms.nbytes
                    + old_vq.nbytes
                    + old_vs.nbytes
                )
                if active is not None:
                    m = np.where(active, self.beta1 * m + (1.0 - self.beta1) * g, m)
                    v = np.where(active, self.beta2 * v + (1.0 - self.beta2) * (g * g), v)
                else:
                    m = self.beta1 * m + (1.0 - self.beta1) * g
                    v = self.beta2 * v + (1.0 - self.beta2) * (g * g)

                new_mq, new_ms = _quantize_blockwise_int8(m, self.moment_block_size)
                new_vq, new_vs = _quantize_blockwise_uint8(v, self.moment_block_size)
                mw = int(
                    np.count_nonzero(new_mq != old_mq) * new_mq.itemsize
                    + np.count_nonzero(new_ms != old_ms) * new_ms.itemsize
                    + np.count_nonzero(new_vq != old_vq) * new_vq.itemsize
                    + np.count_nonzero(new_vs != old_vs) * new_vs.itemsize
                )
                self._mq[name], self._ms[name] = new_mq, new_ms
                self._vq[name], self._vs[name] = new_vq, new_vs
                moment_write_bytes += mw
            else:
                m = self._m[name]
                v = self._v[name]
                read_bytes += int(param.nbytes + g.nbytes + m.nbytes + v.nbytes)
                if active is not None:
                    prev_m = m.copy()
                    prev_v = v.copy()
                    m[active] = self.beta1 * m[active] + (1.0 - self.beta1) * g[active]
                    v[active] = self.beta2 * v[active] + (1.0 - self.beta2) * (g[active] * g[active])
                    mw = int(
                        np.count_nonzero(m != prev_m) * m.itemsize
                        + np.count_nonzero(v != prev_v) * v.itemsize
                    )
                else:
                    m *= self.beta1
                    m += (1.0 - self.beta1) * g
                    v *= self.beta2
                    v += (1.0 - self.beta2) * (g * g)
                    mw = int(m.nbytes + v.nbytes)
                moment_write_bytes += mw

            m_hat = m / bc1
            v_hat = v / bc2
            update = m_hat / (np.sqrt(v_hat) + self.eps)

            if self.sr_step_size is not None:
                candidate = param.astype(np.float32, copy=True)
                if self.weight_decay != 0.0:
                    candidate *= 1.0 - self.lr * self.weight_decay
                if active is not None:
                    candidate = np.where(active, candidate - self.lr * update, candidate)
                else:
                    candidate -= self.lr * update
                prev = param.copy()
                stochastic_round_inplace(candidate, self.sr_step_size, rng=self.rng)
                param[...] = candidate.astype(param.dtype, copy=False)
                changed = int(np.count_nonzero(param != prev))
                changed_elems += changed
                logical_write_bytes += int(changed * param.itemsize)
                write_bytes += int(changed * param.itemsize) + mw
            else:
                prev = param.copy()
                updated = param.astype(np.float32, copy=True)
                if self.weight_decay != 0.0:
                    updated *= 1.0 - self.lr * self.weight_decay
                if active is not None:
                    updated = np.where(active, updated - self.lr * update, updated)
                else:
                    updated -= self.lr * update
                param[...] = updated.astype(param.dtype, copy=False)
                changed = int(np.count_nonzero(param != prev))
                changed_elems += changed
                logical_write_bytes += int(changed * param.itemsize)
                write_bytes += (int(changed * param.itemsize) if use_lazy else int(param.nbytes)) + mw

        return OptimizerStepStats(
            host_read_bytes=read_bytes,
            host_write_bytes=write_bytes,
            total_elements=total_elems,
            changed_elements=changed_elems,
            moment_write_bytes=moment_write_bytes,
            state_footprint_bytes=self.state_footprint_bytes(),
            logical_write_bytes=logical_write_bytes,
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
