"""Rollout backend protocol, SGLang RadixAttention adapter, and local CPU reference backend."""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from memplane.math_tasks import MathProblem, compute_math_reward
from memplane.runtime.async_scheduler import TrajectoryItem
from memplane.runtime.weight_plane import VersionedDeltaHandle


@dataclass
class RolloutGroupResult:
    """Outputs and prefix-sharing telemetry from generating one GRPO group."""

    trajectories: list[TrajectoryItem]
    per_seq_latency_ms: list[float]
    prefix_tokens: int
    reused_prefix_tokens: int
    delta_version: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_gen_tokens(self) -> int:
        return sum(t.gen_tokens for t in self.trajectories)


@runtime_checkable
class RolloutBackend(Protocol):
    """Protocol implemented by inference engines plugged into MemPlaneUnifiedEngine."""

    def generate_group(
        self,
        problem: MathProblem,
        group_size: int,
        delta_handle: VersionedDeltaHandle,
        max_new_tokens: int,
    ) -> RolloutGroupResult:
        ...

    def sync_delta(self, delta_handle: VersionedDeltaHandle) -> int:
        """Hot-swap delta weights into the rollout engine; return bytes synced."""
        ...


class SGLangRolloutAdapter:
    """Adapter bridging MemPlane to SGLang (in-process ``sglang.Engine`` or HTTP server).

    Supports:
    - RadixAttention shared-prefix accounting (``(group_size - 1) * prompt_tokens``)
    - Version-tagged ``TrajectoryItem`` emission for bounded-staleness training
    - Lightweight LoRA delta hot-swap tracking (MB-scale vs full-weight broadcast)

    Safe to instantiate on CPU hosts without ``sglang`` installed.
    """

    def __init__(
        self,
        base_url: str | None = None,
        engine: Any | None = None,
        lora_endpoint: str | None = None,
        temperature: float = 0.8,
        timeout_s: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/") if base_url else None
        self.engine = engine
        self.lora_endpoint = lora_endpoint
        self.temperature = float(temperature)
        self.timeout_s = float(timeout_s)
        self.active_delta_version: int = -1
        self.total_delta_bytes_synced: int = 0
        self.total_sync_calls: int = 0

    @staticmethod
    def is_sglang_available() -> bool:
        try:
            import sglang  # type: ignore[import-not-found]  # noqa: F401

            return True
        except ImportError:
            return False

    def sync_delta(self, delta_handle: VersionedDeltaHandle) -> int:
        """Record and (when connected to an HTTP endpoint) notify SGLang of a new delta version."""
        synced = delta_handle.delta_bytes()
        if self.base_url and self.lora_endpoint:
            url = f"{self.base_url}/{self.lora_endpoint.lstrip('/')}"
            payload = json.dumps(
                {
                    "lora_name": f"memplane_v{delta_handle.version}",
                    "version": delta_handle.version,
                    "rank": delta_handle.rank,
                    "delta_bytes": synced,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    _ = resp.read()
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise RuntimeError(f"Failed to push delta v{delta_handle.version} to {url}: {exc}") from exc

        self.active_delta_version = delta_handle.version
        self.total_delta_bytes_synced += synced
        self.total_sync_calls += 1
        return synced

    def _estimate_tokens(self, text: str) -> int:
        return max(1, len(text.split()))

    def generate_group(
        self,
        problem: MathProblem,
        group_size: int,
        delta_handle: VersionedDeltaHandle,
        max_new_tokens: int,
    ) -> RolloutGroupResult:
        """Generate a GRPO group using in-process ``sglang.Engine`` or HTTP ``/generate``."""
        if self.engine is None and not self.base_url:
            raise RuntimeError(
                "SGLangRolloutAdapter has no active engine or base_url. "
                "Provide `engine=sglang.Engine(...)`, `base_url='http://host:30000'`, "
                "or use `LocalReferenceRolloutBackend` for CPU tests."
            )

        prefix_key = f"pfx_{abs(hash(problem.prompt)) % 10_000_000}"
        prompt_tokens = self._estimate_tokens(problem.prompt)
        sampling_params = {
            "temperature": self.temperature,
            "max_new_tokens": int(max_new_tokens),
        }
        lora_name = f"memplane_v{delta_handle.version}"

        trajectories: list[TrajectoryItem] = []
        latencies_ms: list[float] = []

        if self.engine is not None:
            for idx in range(group_size):
                t0 = time.perf_counter()
                out = self.engine.generate(
                    problem.prompt,
                    sampling_params,
                    lora_path=lora_name if self.active_delta_version == delta_handle.version else None,
                    return_logprob=True,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                text = str(out.get("text", "")) if isinstance(out, dict) else str(out)
                meta = out.get("meta_info", {}) if isinstance(out, dict) else {}
                gen_tokens = int(meta.get("completion_tokens", self._estimate_tokens(text)))
                prompt_toks = int(meta.get("prompt_tokens", prompt_tokens))
                raw_lps = meta.get("output_token_logprobs", [])
                lp_arr = np.asarray(
                    [float(x[0]) if isinstance(x, (list, tuple)) else float(x) for x in raw_lps],
                    dtype=np.float64,
                )
                trajectories.append(
                    TrajectoryItem(
                        traj_id=f"sglang-v{delta_handle.version}-{idx}",
                        delta_version=delta_handle.version,
                        prompt_tokens=prompt_toks,
                        gen_tokens=gen_tokens,
                        reward=compute_math_reward(text, problem.answer),
                        behavior_logprobs=lp_arr,
                        prefix_key=prefix_key,
                    )
                )
                latencies_ms.append(elapsed_ms)
                prompt_tokens = prompt_toks
        else:
            url = f"{self.base_url}/generate"
            for idx in range(group_size):
                body = json.dumps(
                    {
                        "text": problem.prompt,
                        "sampling_params": sampling_params,
                        "return_logprob": True,
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    url,
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                t0 = time.perf_counter()
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                        out = json.loads(resp.read().decode("utf-8"))
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    raise RuntimeError(f"SGLang HTTP request to {url} failed: {exc}") from exc
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                text = str(out.get("text", ""))
                meta = out.get("meta_info", {})
                gen_tokens = int(meta.get("completion_tokens", self._estimate_tokens(text)))
                prompt_toks = int(meta.get("prompt_tokens", prompt_tokens))
                raw_lps = meta.get("output_token_logprobs", [])
                lp_arr = np.asarray(
                    [float(x[0]) if isinstance(x, (list, tuple)) else float(x) for x in raw_lps],
                    dtype=np.float64,
                )
                trajectories.append(
                    TrajectoryItem(
                        traj_id=f"sglang-http-v{delta_handle.version}-{idx}",
                        delta_version=delta_handle.version,
                        prompt_tokens=prompt_toks,
                        gen_tokens=gen_tokens,
                        reward=compute_math_reward(text, problem.answer),
                        behavior_logprobs=lp_arr,
                        prefix_key=prefix_key,
                    )
                )
                latencies_ms.append(elapsed_ms)
                prompt_tokens = prompt_toks

        reused = max(0, group_size - 1) * prompt_tokens
        return RolloutGroupResult(
            trajectories=trajectories,
            per_seq_latency_ms=latencies_ms,
            prefix_tokens=prompt_tokens,
            reused_prefix_tokens=reused,
            delta_version=delta_handle.version,
            metadata={"backend": "sglang", "active_delta_version": self.active_delta_version},
        )


class LocalReferenceRolloutBackend:
    """Deterministic CPU reference backend for unit tests and local ablations."""

    def __init__(self, seed: int = 42, target_dim: int = 32) -> None:
        self.rng = np.random.default_rng(seed)
        self.target_dim = target_dim
        self.active_delta_version: int = -1
        self.total_delta_bytes_synced: int = 0
        self.total_sync_calls: int = 0

    def sync_delta(self, delta_handle: VersionedDeltaHandle) -> int:
        synced = delta_handle.delta_bytes()
        self.active_delta_version = delta_handle.version
        self.total_delta_bytes_synced += synced
        self.total_sync_calls += 1
        return synced

    def _adapter_score(self, delta_handle: VersionedDeltaHandle) -> float:
        total = 0.0
        for a, b in delta_handle.adapters.values():
            total += float(np.mean(a @ b))
        return float(1.0 / (1.0 + math.exp(-np.clip(total * 5.0, -10.0, 10.0))))

    def generate_group(
        self,
        problem: MathProblem,
        group_size: int,
        delta_handle: VersionedDeltaHandle,
        max_new_tokens: int,
    ) -> RolloutGroupResult:
        prompt_tokens = max(32, len(problem.prompt.split()) * 2)
        prefix_key = f"ref_pfx_{abs(hash(problem.prompt)) % 10_000_000}"
        skill = self._adapter_score(delta_handle)

        raw_lens = self.rng.lognormal(mean=math.log(max(64.0, max_new_tokens * 0.4)), sigma=0.45, size=group_size)
        gen_lens = np.clip(raw_lens, 32, max_new_tokens).astype(int)

        trajectories: list[TrajectoryItem] = []
        latencies_ms: list[float] = []
        for idx, g_len in enumerate(gen_lens):
            p_correct = float(np.clip(0.25 + 0.55 * skill + self.rng.normal(0.0, 0.1), 0.05, 0.95))
            if self.rng.random() < p_correct:
                response = f"Let us solve carefully. Final answer: \\boxed{{{int(problem.answer)}}}"
            else:
                response = f"Trying estimate: \\boxed{{{int(problem.answer) + 1}}}"
            reward = compute_math_reward(response, problem.answer)
            # Sample compact token-level behavior logprobs
            lp_count = min(16, int(g_len))
            beh_lps = -np.abs(self.rng.normal(0.6 - 0.25 * skill, 0.18, size=lp_count))
            trajectories.append(
                TrajectoryItem(
                    traj_id=f"local-v{delta_handle.version}-{idx}",
                    delta_version=delta_handle.version,
                    prompt_tokens=prompt_tokens,
                    gen_tokens=int(g_len),
                    reward=reward,
                    behavior_logprobs=beh_lps.astype(np.float64),
                    prefix_key=prefix_key,
                )
            )
            latencies_ms.append(float(g_len) * 1.15)

        reused = max(0, group_size - 1) * prompt_tokens
        return RolloutGroupResult(
            trajectories=trajectories,
            per_seq_latency_ms=latencies_ms,
            prefix_tokens=prompt_tokens,
            reused_prefix_tokens=reused,
            delta_version=delta_handle.version,
            metadata={"backend": "local_reference", "skill": round(skill, 4)},
        )
