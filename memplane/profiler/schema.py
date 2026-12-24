"""Structured JSONL profiling schema and durable append logger for MemPlane."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PhaseTiming:
    """M1 per-step timing breakdown in milliseconds."""

    rollout_decode_ms: float = 0.0
    straggler_bubble_ms: float = 0.0
    weight_sync_repack_ms: float = 0.0
    redundant_prefill_ms: float = 0.0
    forward_ms: float = 0.0
    backward_ms: float = 0.0
    optimizer_offload_ms: float = 0.0
    other_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return (
            self.rollout_decode_ms
            + self.straggler_bubble_ms
            + self.weight_sync_repack_ms
            + self.redundant_prefill_ms
            + self.forward_ms
            + self.backward_ms
            + self.optimizer_offload_ms
            + self.other_ms
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_ms"] = self.total_ms
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PhaseTiming:
        valid = {k: float(data.get(k, 0.0)) for k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class MemorySnapshot:
    """M2 HBM and Host DRAM memory anatomy snapshot (bytes)."""

    timestamp_s: float = 0.0
    cuda_allocated_bytes: int = 0
    cuda_reserved_bytes: int = 0
    cuda_peak_bytes: int = 0
    host_rss_bytes: int = 0
    host_total_bytes: int = 0
    base_weights_bytes: int = 0
    kv_cache_bytes: int = 0
    activations_bytes: int = 0
    optimizer_states_bytes: int = 0
    base_weight_copies: int = 1
    components: dict[str, int] = field(default_factory=dict)

    @property
    def fragmentation_bytes(self) -> int:
        return max(0, self.cuda_reserved_bytes - self.cuda_allocated_bytes)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["fragmentation_bytes"] = self.fragmentation_bytes
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemorySnapshot:
        kwargs: dict[str, Any] = {}
        for k, f in cls.__dataclass_fields__.items():
            if k == "components":
                kwargs[k] = {str(ck): int(cv) for ck, cv in dict(data.get(k, {})).items()}
            elif k == "timestamp_s":
                kwargs[k] = float(data.get(k, 0.0))
            else:
                default = 1 if k == "base_weight_copies" else 0
                kwargs[k] = int(data.get(k, default))
        return cls(**kwargs)


@dataclass
class WriteAmpMetrics:
    """M3 deterministic read/write traffic and write amplification metrics (bytes)."""

    hbm_read_bytes: int = 0
    hbm_write_bytes: int = 0
    pcie_h2d_bytes: int = 0
    pcie_d2h_bytes: int = 0
    host_read_bytes: int = 0
    host_write_bytes: int = 0
    logical_delta_bytes: int = 0
    physical_write_bytes: int = 0
    nvml_pcie_tx_kb_s: float = 0.0
    nvml_pcie_rx_kb_s: float = 0.0

    @property
    def total_read_bytes(self) -> int:
        return self.hbm_read_bytes + self.host_read_bytes + self.pcie_h2d_bytes

    @property
    def total_write_bytes(self) -> int:
        return self.hbm_write_bytes + self.host_write_bytes + self.pcie_d2h_bytes

    @property
    def read_write_ratio(self) -> float:
        denom = max(1, self.total_write_bytes)
        return self.total_read_bytes / denom

    @property
    def write_amplification_factor(self) -> float:
        phys = self.physical_write_bytes if self.physical_write_bytes > 0 else self.total_write_bytes
        if self.logical_delta_bytes <= 0:
            return 0.0 if phys == 0 else float("inf")
        return phys / self.logical_delta_bytes

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_read_bytes"] = self.total_read_bytes
        d["total_write_bytes"] = self.total_write_bytes
        d["read_write_ratio"] = self.read_write_ratio
        waf = self.write_amplification_factor
        d["write_amplification_factor"] = None if waf == float("inf") else waf
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WriteAmpMetrics:
        kwargs: dict[str, Any] = {}
        for k in cls.__dataclass_fields__:
            if k in ("nvml_pcie_tx_kb_s", "nvml_pcie_rx_kb_s"):
                kwargs[k] = float(data.get(k, 0.0))
            else:
                kwargs[k] = int(data.get(k, 0))
        return cls(**kwargs)


@dataclass
class RedundantPrefillMetrics:
    """M4 redundant prefill token and byte tracking across rollout -> train."""

    rollout_prompt_tokens: int = 0
    rollout_gen_tokens: int = 0
    train_prefill_tokens: int = 0
    reused_prefix_tokens: int = 0
    avoided_prefill_bytes: int = 0
    redundant_prefill_bytes: int = 0

    @property
    def reuse_ratio(self) -> float:
        total = self.reused_prefix_tokens + self.train_prefill_tokens
        if total <= 0:
            return 0.0
        return self.reused_prefix_tokens / total

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["reuse_ratio"] = self.reuse_ratio
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RedundantPrefillMetrics:
        return cls(**{k: int(data.get(k, 0)) for k in cls.__dataclass_fields__})


@dataclass
class StepProfileRecord:
    """Unified per-step record persisted to JSONL during Phase 1/2 profiling."""

    step: int
    strategy: str
    model_name: str
    gpu_tier: str
    group_size: int
    seq_len: int
    timing: PhaseTiming = field(default_factory=PhaseTiming)
    memory: MemorySnapshot = field(default_factory=MemorySnapshot)
    write_amp: WriteAmpMetrics = field(default_factory=WriteAmpMetrics)
    redundant_prefill: RedundantPrefillMetrics = field(default_factory=RedundantPrefillMetrics)
    tokens_per_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    recorded_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "strategy": self.strategy,
            "model_name": self.model_name,
            "gpu_tier": self.gpu_tier,
            "group_size": self.group_size,
            "seq_len": self.seq_len,
            "timing": self.timing.to_dict(),
            "memory": self.memory.to_dict(),
            "write_amp": self.write_amp.to_dict(),
            "redundant_prefill": self.redundant_prefill.to_dict(),
            "tokens_per_s": self.tokens_per_s,
            "metadata": self.metadata,
            "recorded_at": self.recorded_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StepProfileRecord:
        return cls(
            step=int(data.get("step", 0)),
            strategy=str(data.get("strategy", "unknown")),
            model_name=str(data.get("model_name", "unknown")),
            gpu_tier=str(data.get("gpu_tier", "cpu")),
            group_size=int(data.get("group_size", 1)),
            seq_len=int(data.get("seq_len", 0)),
            timing=PhaseTiming.from_dict(data.get("timing", {})),
            memory=MemorySnapshot.from_dict(data.get("memory", {})),
            write_amp=WriteAmpMetrics.from_dict(data.get("write_amp", {})),
            redundant_prefill=RedundantPrefillMetrics.from_dict(data.get("redundant_prefill", {})),
            tokens_per_s=float(data.get("tokens_per_s", 0.0)),
            metadata=dict(data.get("metadata", {})),
            recorded_at=float(data.get("recorded_at", 0.0)),
        )


class ProfileLogger:
    """Append-mode durable JSONL logger (flush + fsync on every write)."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")

    def log(self, record: StepProfileRecord | dict[str, Any]) -> None:
        payload = record.to_dict() if isinstance(record, StepProfileRecord) else dict(record)
        self._fh.write(json.dumps(payload, sort_keys=False) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()

    def __enter__(self) -> ProfileLogger:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def load_records(path: str | os.PathLike[str]) -> list[StepProfileRecord]:
    """Load StepProfileRecord entries from a JSONL file."""
    records: list[StepProfileRecord] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(StepProfileRecord.from_dict(json.loads(line)))
    return records
