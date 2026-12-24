"""M3 deterministic read/write traffic, write amplification, and optional NVML PCIe sampler."""

from __future__ import annotations

import threading
import time
from typing import Any

from memplane.profiler.schema import WriteAmpMetrics

try:
    import pynvml  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional GPU dependency
    pynvml = None


class RWWriteAmpTracker:
    """Tracks deterministic byte counters + optional background pynvml PCIe sampling."""

    def __init__(self, gpu_index: int = 0, sample_interval_s: float = 0.25) -> None:
        self.gpu_index = gpu_index
        self.sample_interval_s = sample_interval_s
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml_handle: Any = None
        self._pcie_tx_samples: list[float] = []
        self._pcie_rx_samples: list[float] = []

        self.hbm_read_bytes = 0
        self.hbm_write_bytes = 0
        self.pcie_h2d_bytes = 0
        self.pcie_d2h_bytes = 0
        self.host_read_bytes = 0
        self.host_write_bytes = 0
        self.logical_delta_bytes = 0
        self.physical_write_bytes = 0

    def reset(self) -> None:
        with self._lock:
            self.hbm_read_bytes = 0
            self.hbm_write_bytes = 0
            self.pcie_h2d_bytes = 0
            self.pcie_d2h_bytes = 0
            self.host_read_bytes = 0
            self.host_write_bytes = 0
            self.logical_delta_bytes = 0
            self.physical_write_bytes = 0
            self._pcie_tx_samples.clear()
            self._pcie_rx_samples.clear()

    def record_hbm(self, read_bytes: int = 0, write_bytes: int = 0) -> None:
        with self._lock:
            self.hbm_read_bytes += max(0, int(read_bytes))
            self.hbm_write_bytes += max(0, int(write_bytes))

    def record_pcie(self, h2d_bytes: int = 0, d2h_bytes: int = 0) -> None:
        with self._lock:
            self.pcie_h2d_bytes += max(0, int(h2d_bytes))
            self.pcie_d2h_bytes += max(0, int(d2h_bytes))

    def record_host(self, read_bytes: int = 0, write_bytes: int = 0) -> None:
        with self._lock:
            self.host_read_bytes += max(0, int(read_bytes))
            self.host_write_bytes += max(0, int(write_bytes))

    def record_write_amp(self, logical_delta_bytes: int = 0, physical_write_bytes: int = 0) -> None:
        with self._lock:
            self.logical_delta_bytes += max(0, int(logical_delta_bytes))
            self.physical_write_bytes += max(0, int(physical_write_bytes))

    def start_nvml_sampling(self) -> bool:
        """Start background NVML PCIe throughput sampling. Safely no-ops if unavailable."""
        if pynvml is None:
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        try:
            pynvml.nvmlInit()
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
        except Exception:
            self._nvml_handle = None
            return False

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return True

    def _sample_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                tx = float(
                    pynvml.nvmlDeviceGetPcieThroughput(
                        self._nvml_handle, pynvml.NVML_PCIE_UTIL_TX_BYTES
                    )
                )
                rx = float(
                    pynvml.nvmlDeviceGetPcieThroughput(
                        self._nvml_handle, pynvml.NVML_PCIE_UTIL_RX_BYTES
                    )
                )
                with self._lock:
                    self._pcie_tx_samples.append(tx)
                    self._pcie_rx_samples.append(rx)
            except Exception:
                break
            time.sleep(self.sample_interval_s)

    def stop_nvml_sampling(self) -> None:
        if self._thread is None:
            return
        self._stop_event.set()
        self._thread.join(timeout=2.0)
        self._thread = None
        if pynvml is not None and self._nvml_handle is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_handle = None

    def snapshot(self) -> WriteAmpMetrics:
        with self._lock:
            mean_tx = (
                sum(self._pcie_tx_samples) / len(self._pcie_tx_samples)
                if self._pcie_tx_samples
                else 0.0
            )
            mean_rx = (
                sum(self._pcie_rx_samples) / len(self._pcie_rx_samples)
                if self._pcie_rx_samples
                else 0.0
            )
            return WriteAmpMetrics(
                hbm_read_bytes=self.hbm_read_bytes,
                hbm_write_bytes=self.hbm_write_bytes,
                pcie_h2d_bytes=self.pcie_h2d_bytes,
                pcie_d2h_bytes=self.pcie_d2h_bytes,
                host_read_bytes=self.host_read_bytes,
                host_write_bytes=self.host_write_bytes,
                logical_delta_bytes=self.logical_delta_bytes,
                physical_write_bytes=self.physical_write_bytes,
                nvml_pcie_tx_kb_s=mean_tx,
                nvml_pcie_rx_kb_s=mean_rx,
            )

    def __enter__(self) -> RWWriteAmpTracker:
        self.start_nvml_sampling()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop_nvml_sampling()
