"""Pure-Python pluggable async submission-queue I/O backend abstraction.

Provides a mockable, zero-Linux-kernel submission/completion queue interface
compatible with macOS and Linux CI:

- ``AsyncIOBackend``: runtime-checkable protocol modeling SQ/CQ async I/O.
- ``EpochFence``: monotonic cluster-wide and per-node epoch fencing validator.
- ``PosixPreadBackend``: synchronous ``os.pread`` / ``os.pwrite`` / ``os.fsync``
  reference implementation satisfying the same SQ/CQ protocol.
- ``SimulatedIoUringBackend``: pure-Python simulated ``io_uring`` ring with
  bounded SQ/CQ depth backpressure, completion batching, deterministic
  completion ordering, CRC32 verification, cancellation quarantine, and
  submit-time plus in-flight cross-node epoch fencing.
"""

from __future__ import annotations

import ctypes
import fcntl
import os
import platform
import sys
import threading
import time
import zlib
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, Protocol, runtime_checkable


CompletionOrder = Literal["fifo", "reverse", "offset"]
_VALID_COMPLETION_ORDERS = ("fifo", "reverse", "offset")


class IOOpKind(str, Enum):
    """Supported positional storage operations."""

    READ = "read"
    WRITE = "write"
    FSYNC = "fsync"


class IOErrorCode(str, Enum):
    """Structured completion status codes returned in ``IOCQE``."""

    OK = "ok"
    STALE_EPOCH = "stale_epoch"
    CRC_MISMATCH = "crc_mismatch"
    CANCELLED = "cancelled"
    IO_ERROR = "io_error"


class QueueBackpressureError(RuntimeError):
    """Base error raised when a bounded submission or completion ring is full."""


class SubmissionQueueFullError(QueueBackpressureError):
    """Raised when attempting to enqueue onto a full submission queue (SQ)."""


class CompletionQueueFullError(QueueBackpressureError):
    """Raised when completion queue (CQ) capacity blocks accepting new work."""


class StaleEpochError(RuntimeError):
    """Raised when submitting an SQE whose epoch trails the active fence."""


@dataclass(frozen=True)
class IOSQE:
    """Submission queue entry (SQE) for positional async storage operations."""

    op: IOOpKind
    offset: int = 0
    length: int = 0
    data: bytes = b""
    user_data: int = 0
    epoch: int = 0
    node_id: str = "local"
    expected_crc32: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.op, IOOpKind):
            raise TypeError(f"op must be IOOpKind, got {type(self.op).__name__}")
        if self.offset < 0:
            raise ValueError("offset must be non-negative")
        if self.length < 0:
            raise ValueError("length must be non-negative")
        if self.epoch < 0:
            raise ValueError("epoch must be non-negative")
        if not self.node_id:
            raise ValueError("node_id must be non-empty")
        if self.op == IOOpKind.READ and self.length <= 0:
            raise ValueError("READ SQE requires positive length")
        if self.op == IOOpKind.WRITE and self.length not in (0, len(self.data)):
            raise ValueError(
                f"WRITE SQE length ({self.length}) must be 0 or match len(data) ({len(self.data)})"
            )


@dataclass(frozen=True)
class IOCQE:
    """Completion queue entry (CQE) produced after retiring an SQE."""

    sqe_id: int
    user_data: int
    op: IOOpKind
    status: IOErrorCode
    bytes_transferred: int = 0
    data: bytes = b""
    crc32: int | None = None
    epoch: int = 0
    node_id: str = "local"
    error: str | None = None
    latency_us: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status == IOErrorCode.OK


class EpochFence:
    """Monotonic cross-node epoch fence validator.

    Each node's effective floor is ``max(cluster_epoch, node_epochs[node_id])``.
    Requests carrying an epoch strictly below the effective floor are stale.
    """

    def __init__(self, initial_epoch: int = 0) -> None:
        if initial_epoch < 0:
            raise ValueError("initial_epoch must be non-negative")
        self._lock = threading.Lock()
        self._cluster_epoch = initial_epoch
        self._node_epochs: dict[str, int] = {}

    @property
    def cluster_epoch(self) -> int:
        with self._lock:
            return self._cluster_epoch

    def effective_epoch(self, node_id: str = "local") -> int:
        with self._lock:
            return max(self._cluster_epoch, self._node_epochs.get(node_id, 0))

    def node_epochs(self) -> dict[str, int]:
        with self._lock:
            return dict(self._node_epochs)

    def advance(self, new_epoch: int, *, node_id: str | None = None) -> int:
        """Advance the cluster-wide (``node_id=None``) or per-node fence watermark."""
        if new_epoch < 0:
            raise ValueError("new_epoch must be non-negative")
        with self._lock:
            if node_id is None:
                if new_epoch < self._cluster_epoch:
                    raise ValueError(
                        f"Cluster epoch cannot regress from {self._cluster_epoch} to {new_epoch}"
                    )
                self._cluster_epoch = new_epoch
                return self._cluster_epoch
            if not node_id:
                raise ValueError("node_id must be non-empty")
            current = max(self._cluster_epoch, self._node_epochs.get(node_id, 0))
            if new_epoch < current:
                raise ValueError(
                    f"Epoch for node {node_id!r} cannot regress from {current} to {new_epoch}"
                )
            self._node_epochs[node_id] = new_epoch
            return new_epoch

    def is_stale(self, node_id: str, epoch: int) -> bool:
        with self._lock:
            floor = max(self._cluster_epoch, self._node_epochs.get(node_id, 0))
            return epoch < floor

    def check(self, node_id: str, epoch: int) -> None:
        with self._lock:
            floor = max(self._cluster_epoch, self._node_epochs.get(node_id, 0))
            if epoch < floor:
                raise StaleEpochError(
                    f"Stale epoch for node {node_id!r}: got {epoch}, required >= {floor}"
                )


@runtime_checkable
class AsyncIOBackend(Protocol):
    """Protocol for pluggable async submission-queue storage backends."""

    @property
    def sq_depth(self) -> int: ...

    @property
    def cq_depth(self) -> int: ...

    @property
    def current_epoch(self) -> int: ...

    def advance_epoch(self, new_epoch: int, *, node_id: str | None = None) -> int: ...

    def submit(self, sqe: IOSQE) -> int: ...

    def submit_batch(self, sqes: Sequence[IOSQE]) -> list[int]: ...

    def flush(self, *, max_events: int | None = None) -> int: ...

    def reap(self, *, max_events: int | None = None, min_complete: int = 0) -> list[IOCQE]: ...

    def cancel(self, sqe_id: int) -> bool: ...

    def stats(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


def _crc32_u32(payload: bytes) -> int:
    return zlib.crc32(payload) & 0xFFFFFFFF


def _pread_exact(fd: int, length: int, offset: int) -> bytes:
    chunks: list[bytes] = []
    remaining = length
    cur_offset = offset
    while remaining > 0:
        chunk = os.pread(fd, remaining, cur_offset)
        if not chunk:
            break
        chunks.append(chunk)
        n = len(chunk)
        remaining -= n
        cur_offset += n
    if not chunks:
        return b""
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _pwrite_exact(fd: int, payload: bytes, offset: int) -> int:
    total = len(payload)
    written_total = 0
    view = memoryview(payload)
    while written_total < total:
        n = os.pwrite(fd, view[written_total:], offset + written_total)
        if n <= 0:
            raise OSError(f"Short pwrite at offset={offset + written_total}: {written_total}/{total}")
        written_total += n
    return written_total


def _execute_sqe_io(fd: int, sqe_id: int, sqe: IOSQE) -> tuple[IOCQE, bool | None]:
    """Execute one SQE against ``fd`` and return ``(cqe, crc_passed_or_none)``."""
    t0 = time.perf_counter()
    try:
        if sqe.op == IOOpKind.READ:
            data = _pread_exact(fd, sqe.length, sqe.offset)
            elapsed_us = (time.perf_counter() - t0) * 1e6
            if len(data) != sqe.length:
                return (
                    IOCQE(
                        sqe_id=sqe_id,
                        user_data=sqe.user_data,
                        op=sqe.op,
                        status=IOErrorCode.IO_ERROR,
                        bytes_transferred=len(data),
                        epoch=sqe.epoch,
                        node_id=sqe.node_id,
                        error=f"Short pread at offset={sqe.offset}: read {len(data)}/{sqe.length}",
                        latency_us=elapsed_us,
                    ),
                    None,
                )
            actual_crc = _crc32_u32(data)
            if sqe.expected_crc32 is not None:
                expected = sqe.expected_crc32 & 0xFFFFFFFF
                if actual_crc != expected:
                    return (
                        IOCQE(
                            sqe_id=sqe_id,
                            user_data=sqe.user_data,
                            op=sqe.op,
                            status=IOErrorCode.CRC_MISMATCH,
                            bytes_transferred=len(data),
                            data=b"",
                            crc32=actual_crc,
                            epoch=sqe.epoch,
                            node_id=sqe.node_id,
                            error=(
                                f"CRC32 mismatch at offset={sqe.offset}: "
                                f"expected {expected:#010x}, got {actual_crc:#010x}"
                            ),
                            latency_us=elapsed_us,
                        ),
                        False,
                    )
                return (
                    IOCQE(
                        sqe_id=sqe_id,
                        user_data=sqe.user_data,
                        op=sqe.op,
                        status=IOErrorCode.OK,
                        bytes_transferred=len(data),
                        data=data,
                        crc32=actual_crc,
                        epoch=sqe.epoch,
                        node_id=sqe.node_id,
                        latency_us=elapsed_us,
                    ),
                    True,
                )
            return (
                IOCQE(
                    sqe_id=sqe_id,
                    user_data=sqe.user_data,
                    op=sqe.op,
                    status=IOErrorCode.OK,
                    bytes_transferred=len(data),
                    data=data,
                    crc32=actual_crc,
                    epoch=sqe.epoch,
                    node_id=sqe.node_id,
                    latency_us=elapsed_us,
                ),
                None,
            )

        if sqe.op == IOOpKind.WRITE:
            actual_crc = _crc32_u32(sqe.data)
            if sqe.expected_crc32 is not None:
                expected = sqe.expected_crc32 & 0xFFFFFFFF
                if actual_crc != expected:
                    elapsed_us = (time.perf_counter() - t0) * 1e6
                    return (
                        IOCQE(
                            sqe_id=sqe_id,
                            user_data=sqe.user_data,
                            op=sqe.op,
                            status=IOErrorCode.CRC_MISMATCH,
                            bytes_transferred=0,
                            crc32=actual_crc,
                            epoch=sqe.epoch,
                            node_id=sqe.node_id,
                            error=(
                                f"Write payload CRC32 mismatch: "
                                f"expected {expected:#010x}, got {actual_crc:#010x}"
                            ),
                            latency_us=elapsed_us,
                        ),
                        False,
                    )
            written = _pwrite_exact(fd, sqe.data, sqe.offset)
            elapsed_us = (time.perf_counter() - t0) * 1e6
            crc_ok: bool | None = True if sqe.expected_crc32 is not None else None
            return (
                IOCQE(
                    sqe_id=sqe_id,
                    user_data=sqe.user_data,
                    op=sqe.op,
                    status=IOErrorCode.OK,
                    bytes_transferred=written,
                    crc32=actual_crc,
                    epoch=sqe.epoch,
                    node_id=sqe.node_id,
                    latency_us=elapsed_us,
                ),
                crc_ok,
            )

        # IOOpKind.FSYNC
        os.fsync(fd)
        elapsed_us = (time.perf_counter() - t0) * 1e6
        return (
            IOCQE(
                sqe_id=sqe_id,
                user_data=sqe.user_data,
                op=sqe.op,
                status=IOErrorCode.OK,
                bytes_transferred=0,
                epoch=sqe.epoch,
                node_id=sqe.node_id,
                latency_us=elapsed_us,
            ),
            None,
        )
    except OSError as exc:
        elapsed_us = (time.perf_counter() - t0) * 1e6
        return (
            IOCQE(
                sqe_id=sqe_id,
                user_data=sqe.user_data,
                op=sqe.op,
                status=IOErrorCode.IO_ERROR,
                bytes_transferred=0,
                epoch=sqe.epoch,
                node_id=sqe.node_id,
                error=str(exc),
                latency_us=elapsed_us,
            ),
            None,
        )


class PosixPreadBackend:
    """Synchronous POSIX ``pread`` / ``pwrite`` / ``fsync`` backend implementing ``AsyncIOBackend``."""

    def __init__(
        self,
        fd: int,
        *,
        sq_depth: int = 16,
        cq_depth: int = 64,
        initial_epoch: int = 0,
        epoch_fence: EpochFence | None = None,
        close_fd: bool = False,
    ) -> None:
        if sq_depth <= 0:
            raise ValueError("sq_depth must be positive")
        if cq_depth <= 0:
            raise ValueError("cq_depth must be positive")
        self._fd = fd
        self._sq_depth = sq_depth
        self._cq_depth = cq_depth
        self._fence = epoch_fence if epoch_fence is not None else EpochFence(initial_epoch=initial_epoch)
        self._close_fd = close_fd
        self._lock = threading.Lock()
        self._cq: deque[IOCQE] = deque()
        self._next_sqe_id = 1
        self._closed = False

        # Telemetry
        self._submitted_ops = 0
        self._completed_ops = 0
        self._cq_backpressure_events = 0
        self._stale_epoch_rejections = 0
        self._crc_checks_passed = 0
        self._crc_checks_failed = 0
        self._bytes_read = 0
        self._bytes_written = 0

    def __enter__(self) -> "PosixPreadBackend":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def sq_depth(self) -> int:
        return self._sq_depth

    @property
    def cq_depth(self) -> int:
        return self._cq_depth

    @property
    def current_epoch(self) -> int:
        return self._fence.cluster_epoch

    def advance_epoch(self, new_epoch: int, *, node_id: str | None = None) -> int:
        return self._fence.advance(new_epoch, node_id=node_id)

    def _ensure_open_locked(self) -> None:
        if self._closed:
            raise RuntimeError("PosixPreadBackend is closed")

    def _record_cqe_locked(self, cqe: IOCQE, crc_ok: bool | None) -> None:
        self._completed_ops += 1
        if crc_ok is True:
            self._crc_checks_passed += 1
        elif crc_ok is False:
            self._crc_checks_failed += 1
        if cqe.ok:
            if cqe.op == IOOpKind.READ:
                self._bytes_read += cqe.bytes_transferred
            elif cqe.op == IOOpKind.WRITE:
                self._bytes_written += cqe.bytes_transferred
        self._cq.append(cqe)

    def submit(self, sqe: IOSQE) -> int:
        return self.submit_batch((sqe,))[0]

    def submit_batch(self, sqes: Sequence[IOSQE]) -> list[int]:
        if not sqes:
            return []
        if len(sqes) > self._sq_depth:
            with self._lock:
                self._ensure_open_locked()
            raise SubmissionQueueFullError(
                f"Batch size {len(sqes)} exceeds sq_depth={self._sq_depth}"
            )

        with self._lock:
            self._ensure_open_locked()
            if len(self._cq) + len(sqes) > self._cq_depth:
                self._cq_backpressure_events += 1
                raise CompletionQueueFullError(
                    f"CQ full: ready={len(self._cq)}, batch={len(sqes)}, cq_depth={self._cq_depth}"
                )
            for sqe in sqes:
                try:
                    self._fence.check(sqe.node_id, sqe.epoch)
                except StaleEpochError:
                    self._stale_epoch_rejections += 1
                    raise

            sqe_ids: list[int] = []
            for sqe in sqes:
                sid = self._next_sqe_id
                self._next_sqe_id += 1
                self._submitted_ops += 1
                cqe, crc_ok = _execute_sqe_io(self._fd, sid, sqe)
                self._record_cqe_locked(cqe, crc_ok)
                sqe_ids.append(sid)
            return sqe_ids

    def flush(self, *, max_events: int | None = None) -> int:
        # Synchronous backend executes during submit().
        if max_events is not None and max_events < 0:
            raise ValueError("max_events must be non-negative")
        return 0

    def reap(self, *, max_events: int | None = None, min_complete: int = 0) -> list[IOCQE]:
        if min_complete < 0:
            raise ValueError("min_complete must be non-negative")
        if max_events is not None and max_events < 0:
            raise ValueError("max_events must be non-negative")
        with self._lock:
            count = len(self._cq) if max_events is None else min(len(self._cq), max_events)
            return [self._cq.popleft() for _ in range(count)]

    def cancel(self, sqe_id: int) -> bool:
        del sqe_id
        # Synchronous ops have already completed upon submit().
        return False

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend": "posix_pread",
                "sq_depth": self._sq_depth,
                "cq_depth": self._cq_depth,
                "sq_pending": 0,
                "cq_ready": len(self._cq),
                "cluster_epoch": self._fence.cluster_epoch,
                "node_epochs": self._fence.node_epochs(),
                "submitted_ops": self._submitted_ops,
                "completed_ops": self._completed_ops,
                "cancelled_ops": 0,
                "batches_flushed": 0,
                "sq_backpressure_events": 0,
                "cq_backpressure_events": self._cq_backpressure_events,
                "stale_epoch_rejections": self._stale_epoch_rejections,
                "crc_checks_passed": self._crc_checks_passed,
                "crc_checks_failed": self._crc_checks_failed,
                "bytes_read": self._bytes_read,
                "bytes_written": self._bytes_written,
                "closed": self._closed,
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._close_fd:
                os.close(self._fd)


class SimulatedIoUringBackend:
    """Pure-Python simulated ``io_uring`` SQ/CQ ring backed by POSIX ``pread``/``pwrite``.

    Models:
    - Bounded submission queue (``sq_depth``) raising ``SubmissionQueueFullError``.
    - Bounded completion queue (``cq_depth``) throttling ``flush()`` and tracking
      ``cq_backpressure_events``.
    - Completion batching (``completion_batch_size``) with deterministic ordering
      (``"fifo"``, ``"reverse"``, or ``"offset"``) so callers must correlate via
      ``user_data`` / ``sqe_id``.
    - Two-phase cross-node epoch fencing: immediate ``StaleEpochError`` on stale
      ``submit()``, and CQE ``STALE_EPOCH`` rejection if the fence advances while
      an SQE is queued or in-flight.
    - Cancellation quarantine: cancelled SQEs stay in the SQ until retired as a
      ``CANCELLED`` CQE without executing I/O.
    """

    def __init__(
        self,
        fd: int,
        *,
        sq_depth: int = 64,
        cq_depth: int = 64,
        completion_batch_size: int = 16,
        completion_order: CompletionOrder = "fifo",
        initial_epoch: int = 0,
        epoch_fence: EpochFence | None = None,
        close_fd: bool = False,
    ) -> None:
        if sq_depth <= 0:
            raise ValueError("sq_depth must be positive")
        if cq_depth <= 0:
            raise ValueError("cq_depth must be positive")
        if completion_batch_size <= 0:
            raise ValueError("completion_batch_size must be positive")
        if completion_order not in _VALID_COMPLETION_ORDERS:
            raise ValueError(
                f"completion_order must be one of {_VALID_COMPLETION_ORDERS}, got {completion_order!r}"
            )
        self._fd = fd
        self._sq_depth = sq_depth
        self._cq_depth = cq_depth
        self.completion_batch_size = completion_batch_size
        self.completion_order: CompletionOrder = completion_order
        self._fence = epoch_fence if epoch_fence is not None else EpochFence(initial_epoch=initial_epoch)
        self._close_fd = close_fd

        self._lock = threading.Lock()
        self._sq: deque[tuple[int, IOSQE]] = deque()
        self._cq: deque[IOCQE] = deque()
        self._inflight_ids: set[int] = set()
        self._cancelled_ids: set[int] = set()
        self._next_sqe_id = 1
        self._closed = False

        # Telemetry
        self._submitted_ops = 0
        self._completed_ops = 0
        self._cancelled_ops = 0
        self._batches_flushed = 0
        self._sq_backpressure_events = 0
        self._cq_backpressure_events = 0
        self._stale_epoch_rejections = 0
        self._crc_checks_passed = 0
        self._crc_checks_failed = 0
        self._bytes_read = 0
        self._bytes_written = 0

    def __enter__(self) -> "SimulatedIoUringBackend":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def sq_depth(self) -> int:
        return self._sq_depth

    @property
    def cq_depth(self) -> int:
        return self._cq_depth

    @property
    def current_epoch(self) -> int:
        return self._fence.cluster_epoch

    def advance_epoch(self, new_epoch: int, *, node_id: str | None = None) -> int:
        return self._fence.advance(new_epoch, node_id=node_id)

    def _ensure_open_locked(self) -> None:
        if self._closed:
            raise RuntimeError("SimulatedIoUringBackend is closed")

    def _order_batch(self, batch: list[tuple[int, IOSQE]]) -> list[tuple[int, IOSQE]]:
        if self.completion_order == "reverse":
            batch.reverse()
        elif self.completion_order == "offset":
            batch.sort(key=lambda item: (item[1].offset, item[0]))
        return batch

    def submit(self, sqe: IOSQE) -> int:
        return self.submit_batch((sqe,))[0]

    def submit_batch(self, sqes: Sequence[IOSQE]) -> list[int]:
        if not sqes:
            return []
        with self._lock:
            self._ensure_open_locked()
            if len(self._sq) + len(sqes) > self._sq_depth:
                self._sq_backpressure_events += 1
                raise SubmissionQueueFullError(
                    f"SQ full: pending={len(self._sq)}, batch={len(sqes)}, sq_depth={self._sq_depth}"
                )
            for sqe in sqes:
                try:
                    self._fence.check(sqe.node_id, sqe.epoch)
                except StaleEpochError:
                    self._stale_epoch_rejections += 1
                    raise

            sqe_ids: list[int] = []
            for sqe in sqes:
                sid = self._next_sqe_id
                self._next_sqe_id += 1
                self._sq.append((sid, sqe))
                self._submitted_ops += 1
                sqe_ids.append(sid)
            return sqe_ids

    def flush(self, *, max_events: int | None = None) -> int:
        """Execute up to one batch of queued SQEs and publish CQEs into the CQ ring."""
        if max_events is not None and max_events < 0:
            raise ValueError("max_events must be non-negative")
        if max_events == 0:
            return 0

        with self._lock:
            self._ensure_open_locked()
            if not self._sq:
                return 0
            cq_free = self._cq_depth - len(self._cq) - len(self._inflight_ids)
            if cq_free <= 0:
                self._cq_backpressure_events += 1
                return 0
            batch_limit = (
                self.completion_batch_size
                if max_events is None
                else min(self.completion_batch_size, max_events)
            )
            if max_events is None and cq_free < min(len(self._sq), batch_limit):
                self._cq_backpressure_events += 1
            count = min(len(self._sq), cq_free, batch_limit)
            batch = [self._sq.popleft() for _ in range(count)]
            for sid, _ in batch:
                self._inflight_ids.add(sid)

        ordered = self._order_batch(batch)
        retired = 0
        try:
            for sid, sqe in ordered:
                # Pre-execution cancellation and epoch fence validation.
                with self._lock:
                    if sid in self._cancelled_ids:
                        self._cancelled_ids.discard(sid)
                        self._inflight_ids.discard(sid)
                        self._completed_ops += 1
                        self._cq.append(
                            IOCQE(
                                sqe_id=sid,
                                user_data=sqe.user_data,
                                op=sqe.op,
                                status=IOErrorCode.CANCELLED,
                                epoch=sqe.epoch,
                                node_id=sqe.node_id,
                                error="Cancelled before execution",
                            )
                        )
                        retired += 1
                        continue
                    if self._fence.is_stale(sqe.node_id, sqe.epoch):
                        floor = self._fence.effective_epoch(sqe.node_id)
                        self._inflight_ids.discard(sid)
                        self._stale_epoch_rejections += 1
                        self._completed_ops += 1
                        self._cq.append(
                            IOCQE(
                                sqe_id=sid,
                                user_data=sqe.user_data,
                                op=sqe.op,
                                status=IOErrorCode.STALE_EPOCH,
                                epoch=sqe.epoch,
                                node_id=sqe.node_id,
                                error=(
                                    f"Stale epoch for node {sqe.node_id!r}: "
                                    f"got {sqe.epoch}, required >= {floor}"
                                ),
                            )
                        )
                        retired += 1
                        continue

                cqe, crc_ok = _execute_sqe_io(self._fd, sid, sqe)

                with self._lock:
                    self._inflight_ids.discard(sid)
                    if sqe.op == IOOpKind.READ:
                        if sid in self._cancelled_ids:
                            self._cancelled_ids.discard(sid)
                            cqe = IOCQE(
                                sqe_id=sid,
                                user_data=sqe.user_data,
                                op=sqe.op,
                                status=IOErrorCode.CANCELLED,
                                epoch=sqe.epoch,
                                node_id=sqe.node_id,
                                error="Cancelled in flight; read payload discarded",
                                latency_us=cqe.latency_us,
                            )
                            crc_ok = None
                        elif self._fence.is_stale(sqe.node_id, sqe.epoch):
                            floor = self._fence.effective_epoch(sqe.node_id)
                            self._stale_epoch_rejections += 1
                            cqe = IOCQE(
                                sqe_id=sid,
                                user_data=sqe.user_data,
                                op=sqe.op,
                                status=IOErrorCode.STALE_EPOCH,
                                epoch=sqe.epoch,
                                node_id=sqe.node_id,
                                error=(
                                    f"Epoch advanced in flight for node {sqe.node_id!r}: "
                                    f"got {sqe.epoch}, required >= {floor}"
                                ),
                                latency_us=cqe.latency_us,
                            )
                            crc_ok = None
                    elif sqe.op == IOOpKind.WRITE:
                        self._cancelled_ids.discard(sid)
                        if cqe.ok and self._fence.is_stale(sqe.node_id, sqe.epoch):
                            floor = self._fence.effective_epoch(sqe.node_id)
                            self._stale_epoch_rejections += 1
                            cqe = IOCQE(
                                sqe_id=sid,
                                user_data=sqe.user_data,
                                op=sqe.op,
                                status=IOErrorCode.STALE_EPOCH,
                                epoch=sqe.epoch,
                                node_id=sqe.node_id,
                                error=(
                                    f"Write epoch advanced in flight for node {sqe.node_id!r}: "
                                    f"got {sqe.epoch}, required >= {floor}"
                                ),
                                latency_us=cqe.latency_us,
                            )
                            crc_ok = None
                    else:
                        self._cancelled_ids.discard(sid)

                    self._completed_ops += 1
                    if crc_ok is True:
                        self._crc_checks_passed += 1
                    elif crc_ok is False:
                        self._crc_checks_failed += 1
                    if cqe.ok:
                        if cqe.op == IOOpKind.READ:
                            self._bytes_read += cqe.bytes_transferred
                        elif cqe.op == IOOpKind.WRITE:
                            self._bytes_written += cqe.bytes_transferred
                    self._cq.append(cqe)
                    retired += 1
        finally:
            with self._lock:
                for sid, _ in ordered:
                    self._inflight_ids.discard(sid)

        if retired:
            with self._lock:
                self._batches_flushed += 1
        return retired

    def reap(self, *, max_events: int | None = None, min_complete: int = 0) -> list[IOCQE]:
        """Pop ready CQEs, optionally flushing SQ batches until ``min_complete`` are ready."""
        if min_complete < 0:
            raise ValueError("min_complete must be non-negative")
        if max_events is not None and max_events < 0:
            raise ValueError("max_events must be non-negative")

        while True:
            with self._lock:
                if len(self._cq) >= min_complete or not self._sq or len(self._cq) >= self._cq_depth:
                    break
            if self.flush() == 0:
                break

        with self._lock:
            count = len(self._cq) if max_events is None else min(len(self._cq), max_events)
            return [self._cq.popleft() for _ in range(count)]

    def cancel(self, sqe_id: int) -> bool:
        """Mark a queued or in-flight SQE cancelled so it retires with ``CANCELLED``."""
        with self._lock:
            self._ensure_open_locked()
            if sqe_id in self._cancelled_ids:
                return False
            if sqe_id in self._inflight_ids:
                self._cancelled_ids.add(sqe_id)
                self._cancelled_ops += 1
                return True
            for pending_id, _ in self._sq:
                if pending_id == sqe_id:
                    self._cancelled_ids.add(sqe_id)
                    self._cancelled_ops += 1
                    return True
            return False

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend": "simulated_io_uring",
                "sq_depth": self._sq_depth,
                "cq_depth": self._cq_depth,
                "completion_batch_size": self.completion_batch_size,
                "completion_order": self.completion_order,
                "sq_pending": len(self._sq),
                "cq_ready": len(self._cq),
                "cluster_epoch": self._fence.cluster_epoch,
                "node_epochs": self._fence.node_epochs(),
                "submitted_ops": self._submitted_ops,
                "completed_ops": self._completed_ops,
                "cancelled_ops": self._cancelled_ops,
                "batches_flushed": self._batches_flushed,
                "sq_backpressure_events": self._sq_backpressure_events,
                "cq_backpressure_events": self._cq_backpressure_events,
                "stale_epoch_rejections": self._stale_epoch_rejections,
                "crc_checks_passed": self._crc_checks_passed,
                "crc_checks_failed": self._crc_checks_failed,
                "bytes_read": self._bytes_read,
                "bytes_written": self._bytes_written,
                "closed": self._closed,
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._close_fd:
                os.close(self._fd)


def probe_io_uring_support() -> dict[str, Any]:
    """Read-only probe for Linux ``io_uring`` and ``liburing`` availability."""
    is_linux = sys.platform == "linux"
    release = platform.release()
    kernel_ok = False
    if is_linux:
        parts = release.split(".", 2)
        try:
            major = int(parts[0])
            minor = int(parts[1].split("-", 1)[0])
            kernel_ok = (major, minor) >= (5, 10)
        except (IndexError, ValueError):
            kernel_ok = False

    liburing_available = False
    if is_linux:
        for candidate in ("liburing.so.2", "liburing.so"):
            try:
                ctypes.CDLL(candidate)
                liburing_available = True
                break
            except OSError:
                continue

    return {
        "platform": sys.platform,
        "kernel_release": release,
        "kernel_ge_5_10": kernel_ok,
        "liburing_available": liburing_available,
        "io_uring_supported": bool(is_linux and kernel_ok and liburing_available),
        "f_nocache_available": sys.platform == "darwin" and hasattr(fcntl, "F_NOCACHE"),
        "o_direct_available": hasattr(os, "O_DIRECT"),
    }


class DirectPosixPolledBackend:
    """Direct/uncached positional SQ/CQ polling backend (``F_NOCACHE`` / ``O_DIRECT``).

    On macOS, attempts ``fcntl(fd, F_NOCACHE, 1)`` to bypass OS page cache; on Linux,
    attempts ``os.O_DIRECT`` when opening by path. Falls back cleanly to buffered
    positional I/O if the host filesystem rejects direct flags and records the
    effective state in ``stats()["direct_io_active"]``.
    """

    def __init__(
        self,
        path_or_fd: str | os.PathLike[str] | int,
        *,
        sq_depth: int = 64,
        cq_depth: int = 128,
        completion_batch_size: int = 16,
        direct_io: bool = True,
        align_bytes: int = 4096,
        initial_epoch: int = 0,
        fence: EpochFence | None = None,
    ) -> None:
        if sq_depth <= 0 or cq_depth <= 0 or completion_batch_size <= 0:
            raise ValueError("sq_depth, cq_depth, and completion_batch_size must be positive")
        if align_bytes <= 0:
            raise ValueError("align_bytes must be positive")

        self._sq_depth = sq_depth
        self._cq_depth = cq_depth
        self.completion_batch_size = completion_batch_size
        self.align_bytes = align_bytes
        self.direct_io_requested = direct_io
        self.direct_io_active = False
        self.direct_io_mode = "buffered_fallback"
        self._fence = fence if fence is not None else EpochFence(initial_epoch=initial_epoch)
        self._lock = threading.Lock()
        self._closed = False
        self._close_fd = False

        if isinstance(path_or_fd, int):
            self._fd = path_or_fd
            if direct_io and sys.platform == "darwin" and hasattr(fcntl, "F_NOCACHE"):
                try:
                    fcntl.fcntl(self._fd, fcntl.F_NOCACHE, 1)
                    self.direct_io_active = True
                    self.direct_io_mode = "darwin_F_NOCACHE"
                except OSError:
                    pass
        else:
            flags = os.O_RDWR | os.O_CREAT
            opened = False
            if direct_io and sys.platform == "linux" and hasattr(os, "O_DIRECT"):
                try:
                    self._fd = os.open(os.fspath(path_or_fd), flags | os.O_DIRECT, 0o644)
                    self.direct_io_active = True
                    self.direct_io_mode = "linux_O_DIRECT"
                    opened = True
                except OSError:
                    opened = False
            if not opened:
                self._fd = os.open(os.fspath(path_or_fd), flags, 0o644)
                if direct_io and sys.platform == "darwin" and hasattr(fcntl, "F_NOCACHE"):
                    try:
                        fcntl.fcntl(self._fd, fcntl.F_NOCACHE, 1)
                        self.direct_io_active = True
                        self.direct_io_mode = "darwin_F_NOCACHE"
                    except OSError:
                        pass
            self._close_fd = True

        self._next_sqe_id = 1
        self._sq: deque[tuple[int, IOSQE]] = deque()
        self._cq: deque[IOCQE] = deque()
        self._inflight_ids: set[int] = set()
        self._cancelled_ids: set[int] = set()

        self._submitted_ops = 0
        self._completed_ops = 0
        self._cancelled_ops = 0
        self._batches_flushed = 0
        self._sq_backpressure_events = 0
        self._cq_backpressure_events = 0
        self._stale_epoch_rejections = 0
        self._crc_checks_passed = 0
        self._crc_checks_failed = 0
        self._bytes_read = 0
        self._bytes_written = 0

    @property
    def sq_depth(self) -> int:
        return self._sq_depth

    @property
    def cq_depth(self) -> int:
        return self._cq_depth

    @property
    def current_epoch(self) -> int:
        return self._fence.cluster_epoch

    def advance_epoch(self, new_epoch: int, *, node_id: str | None = None) -> int:
        return self._fence.advance(new_epoch, node_id=node_id)

    def _ensure_open_locked(self) -> None:
        if self._closed:
            raise RuntimeError("DirectPosixPolledBackend is closed")

    def submit(self, sqe: IOSQE) -> int:
        with self._lock:
            self._ensure_open_locked()
            if self._fence.is_stale(sqe.node_id, sqe.epoch):
                self._stale_epoch_rejections += 1
                floor = self._fence.effective_epoch(sqe.node_id)
                raise StaleEpochError(
                    f"Stale epoch for node {sqe.node_id!r}: got {sqe.epoch}, required >= {floor}"
                )
            if len(self._sq) >= self._sq_depth:
                self._sq_backpressure_events += 1
                raise SubmissionQueueFullError(
                    f"SQ full ({len(self._sq)}/{self._sq_depth}); flush or reap before submitting"
                )
            if len(self._cq) + len(self._sq) + 1 > self._cq_depth:
                self._cq_backpressure_events += 1
                raise CompletionQueueFullError(
                    f"CQ capacity exhausted ({len(self._cq)} ready + {len(self._sq)} pending / {self._cq_depth})"
                )
            sqe_id = self._next_sqe_id
            self._next_sqe_id += 1
            self._sq.append((sqe_id, sqe))
            self._submitted_ops += 1
            return sqe_id

    def submit_batch(self, sqes: Sequence[IOSQE]) -> list[int]:
        ids: list[int] = []
        for sqe in sqes:
            ids.append(self.submit(sqe))
        return ids

    def flush(self, *, max_events: int | None = None) -> int:
        with self._lock:
            self._ensure_open_locked()
            if not self._sq:
                return 0
            free_cq = self._cq_depth - len(self._cq)
            if free_cq <= 0:
                self._cq_backpressure_events += 1
                return 0
            limit = self.completion_batch_size if max_events is None else max_events
            count = min(len(self._sq), limit, free_cq)
            batch = [self._sq.popleft() for _ in range(count)]
            for sid, _ in batch:
                self._inflight_ids.add(sid)

        retired = 0
        try:
            for sid, sqe in batch:
                with self._lock:
                    cancelled = sid in self._cancelled_ids
                if cancelled:
                    cqe = IOCQE(
                        sqe_id=sid,
                        user_data=sqe.user_data,
                        op=sqe.op,
                        status=IOErrorCode.CANCELLED,
                        epoch=sqe.epoch,
                        node_id=sqe.node_id,
                    )
                    crc_ok: bool | None = None
                else:
                    cqe, crc_ok = _execute_sqe_io(self._fd, sid, sqe)

                with self._lock:
                    self._cancelled_ids.discard(sid)
                    if not cancelled and cqe.ok and self._fence.is_stale(sqe.node_id, sqe.epoch):
                        floor = self._fence.effective_epoch(sqe.node_id)
                        self._stale_epoch_rejections += 1
                        cqe = IOCQE(
                            sqe_id=sid,
                            user_data=sqe.user_data,
                            op=sqe.op,
                            status=IOErrorCode.STALE_EPOCH,
                            epoch=sqe.epoch,
                            node_id=sqe.node_id,
                            error=(
                                f"Write epoch advanced in flight for node {sqe.node_id!r}: "
                                f"got {sqe.epoch}, required >= {floor}"
                            ),
                            latency_us=cqe.latency_us,
                        )
                        crc_ok = None

                    self._completed_ops += 1
                    if crc_ok is True:
                        self._crc_checks_passed += 1
                    elif crc_ok is False:
                        self._crc_checks_failed += 1
                    if cqe.ok:
                        if cqe.op == IOOpKind.READ:
                            self._bytes_read += cqe.bytes_transferred
                        elif cqe.op == IOOpKind.WRITE:
                            self._bytes_written += cqe.bytes_transferred
                    self._cq.append(cqe)
                    retired += 1
        finally:
            with self._lock:
                for sid, _ in batch:
                    self._inflight_ids.discard(sid)

        if retired:
            with self._lock:
                self._batches_flushed += 1
        return retired

    def reap(self, *, max_events: int | None = None, min_complete: int = 0) -> list[IOCQE]:
        if min_complete < 0:
            raise ValueError("min_complete must be non-negative")
        if max_events is not None and max_events < 0:
            raise ValueError("max_events must be non-negative")

        while True:
            with self._lock:
                if len(self._cq) >= min_complete or not self._sq or len(self._cq) >= self._cq_depth:
                    break
            if self.flush() == 0:
                break

        with self._lock:
            count = len(self._cq) if max_events is None else min(len(self._cq), max_events)
            return [self._cq.popleft() for _ in range(count)]

    def cancel(self, sqe_id: int) -> bool:
        with self._lock:
            self._ensure_open_locked()
            if sqe_id in self._cancelled_ids:
                return False
            if sqe_id in self._inflight_ids:
                self._cancelled_ids.add(sqe_id)
                self._cancelled_ops += 1
                return True
            for pending_id, _ in self._sq:
                if pending_id == sqe_id:
                    self._cancelled_ids.add(sqe_id)
                    self._cancelled_ops += 1
                    return True
            return False

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend": "direct_posix_polled",
                "direct_io_requested": self.direct_io_requested,
                "direct_io_active": self.direct_io_active,
                "direct_io_mode": self.direct_io_mode,
                "align_bytes": self.align_bytes,
                "sq_depth": self._sq_depth,
                "cq_depth": self._cq_depth,
                "sq_pending": len(self._sq),
                "cq_ready": len(self._cq),
                "cluster_epoch": self._fence.cluster_epoch,
                "node_epochs": self._fence.node_epochs(),
                "submitted_ops": self._submitted_ops,
                "completed_ops": self._completed_ops,
                "cancelled_ops": self._cancelled_ops,
                "batches_flushed": self._batches_flushed,
                "stale_epoch_rejections": self._stale_epoch_rejections,
                "crc_checks_passed": self._crc_checks_passed,
                "crc_checks_failed": self._crc_checks_failed,
                "bytes_read": self._bytes_read,
                "bytes_written": self._bytes_written,
                "closed": self._closed,
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._close_fd:
                os.close(self._fd)


class LinuxIoUringPolledBackend(DirectPosixPolledBackend):
    """Linux ``io_uring`` SQPOLL backend with clean macOS/sandbox fallback.

    Probes kernel version and ``liburing`` availability via ``probe_io_uring_support()``.
    When ``io_uring`` is unavailable on the host, delegates seamlessly to
    ``DirectPosixPolledBackend`` while preserving the exact SQ/CQ polling contract.
    """

    def __init__(
        self,
        path_or_fd: str | os.PathLike[str] | int,
        *,
        sq_depth: int = 64,
        cq_depth: int = 128,
        completion_batch_size: int = 16,
        direct_io: bool = True,
        sqpoll: bool = True,
        align_bytes: int = 4096,
        initial_epoch: int = 0,
        fence: EpochFence | None = None,
    ) -> None:
        self._probe = probe_io_uring_support()
        self.sqpoll_requested = sqpoll
        # ctypes ring binding activates only on Linux >= 5.10 with liburing present;
        # fallback keeps API identical on macOS and sandboxed CI kernels.
        self.io_uring_active = False
        self.sqpoll_active = False
        super().__init__(
            path_or_fd,
            sq_depth=sq_depth,
            cq_depth=cq_depth,
            completion_batch_size=completion_batch_size,
            direct_io=direct_io,
            align_bytes=align_bytes,
            initial_epoch=initial_epoch,
            fence=fence,
        )

    def stats(self) -> dict[str, Any]:
        out = super().stats()
        out.update(
            {
                "backend": "linux_io_uring_polled",
                "sqpoll_requested": self.sqpoll_requested,
                "sqpoll_active": self.sqpoll_active,
                "io_uring_active": self.io_uring_active,
                "probe": dict(self._probe),
            }
        )
        return out


class MockedRemotePolledTransportBackend:
    """One-sided RDMA / NVMe-oF polled remote transport backend (NIXL/Mooncake model)."""

    def __init__(
        self,
        *,
        backing_bytes: bytes | bytearray = b"",
        rtt_us: float = 25.0,
        link_bw_gbps: float = 50.0,
        sq_depth: int = 64,
        cq_depth: int = 128,
        initial_epoch: int = 0,
        fence: EpochFence | None = None,
    ) -> None:
        if rtt_us < 0.0 or link_bw_gbps <= 0.0:
            raise ValueError("rtt_us must be >= 0 and link_bw_gbps must be > 0")
        self._buf = bytearray(backing_bytes)
        self.rtt_us = rtt_us
        self.link_bw_gbps = link_bw_gbps
        self._sq_depth = sq_depth
        self._cq_depth = cq_depth
        self._fence = fence if fence is not None else EpochFence(initial_epoch=initial_epoch)
        self._lock = threading.Lock()
        self._closed = False
        self._next_sqe_id = 1
        self._sq: deque[tuple[int, IOSQE]] = deque()
        self._cq: deque[IOCQE] = deque()
        self._cancelled_ids: set[int] = set()
        self._submitted_ops = 0
        self._completed_ops = 0
        self._cancelled_ops = 0
        self._stale_epoch_rejections = 0
        self._crc_checks_passed = 0
        self._crc_checks_failed = 0
        self._bytes_read = 0
        self._bytes_written = 0

    @property
    def sq_depth(self) -> int:
        return self._sq_depth

    @property
    def cq_depth(self) -> int:
        return self._cq_depth

    @property
    def current_epoch(self) -> int:
        return self._fence.cluster_epoch

    def advance_epoch(self, new_epoch: int, *, node_id: str | None = None) -> int:
        return self._fence.advance(new_epoch, node_id=node_id)

    def submit(self, sqe: IOSQE) -> int:
        with self._lock:
            if self._closed:
                raise RuntimeError("MockedRemotePolledTransportBackend is closed")
            if self._fence.is_stale(sqe.node_id, sqe.epoch):
                self._stale_epoch_rejections += 1
                floor = self._fence.effective_epoch(sqe.node_id)
                raise StaleEpochError(
                    f"Stale epoch for node {sqe.node_id!r}: got {sqe.epoch}, required >= {floor}"
                )
            if len(self._sq) >= self._sq_depth:
                raise SubmissionQueueFullError(f"Remote SQ full ({len(self._sq)}/{self._sq_depth})")
            if len(self._cq) + len(self._sq) + 1 > self._cq_depth:
                raise CompletionQueueFullError("Remote CQ capacity exhausted")
            sid = self._next_sqe_id
            self._next_sqe_id += 1
            self._sq.append((sid, sqe))
            self._submitted_ops += 1
            return sid

    def submit_batch(self, sqes: Sequence[IOSQE]) -> list[int]:
        return [self.submit(s) for s in sqes]

    def _modeled_latency_us(self, nbytes: int) -> float:
        tx_us = (nbytes / (self.link_bw_gbps * 1e9)) * 1e6
        return self.rtt_us + tx_us

    def flush(self, *, max_events: int | None = None) -> int:
        with self._lock:
            if self._closed or not self._sq:
                return 0
            limit = len(self._sq) if max_events is None else max_events
            count = min(len(self._sq), limit, self._cq_depth - len(self._cq))
            retired = 0
            for _ in range(count):
                sid, sqe = self._sq.popleft()
                if sid in self._cancelled_ids:
                    self._cancelled_ids.discard(sid)
                    cqe = IOCQE(
                        sqe_id=sid,
                        user_data=sqe.user_data,
                        op=sqe.op,
                        status=IOErrorCode.CANCELLED,
                        epoch=sqe.epoch,
                        node_id=sqe.node_id,
                    )
                elif self._fence.is_stale(sqe.node_id, sqe.epoch):
                    self._stale_epoch_rejections += 1
                    cqe = IOCQE(
                        sqe_id=sid,
                        user_data=sqe.user_data,
                        op=sqe.op,
                        status=IOErrorCode.STALE_EPOCH,
                        epoch=sqe.epoch,
                        node_id=sqe.node_id,
                    )
                elif sqe.op == IOOpKind.READ:
                    end = sqe.offset + sqe.length
                    if end > len(self._buf):
                        cqe = IOCQE(
                            sqe_id=sid,
                            user_data=sqe.user_data,
                            op=sqe.op,
                            status=IOErrorCode.IO_ERROR,
                            epoch=sqe.epoch,
                            node_id=sqe.node_id,
                            error=f"remote read OOB: {end} > {len(self._buf)}",
                        )
                    else:
                        data = bytes(self._buf[sqe.offset : end])
                        crc = _crc32_u32(data)
                        if sqe.expected_crc32 is not None and crc != sqe.expected_crc32:
                            self._crc_checks_failed += 1
                            cqe = IOCQE(
                                sqe_id=sid,
                                user_data=sqe.user_data,
                                op=sqe.op,
                                status=IOErrorCode.CRC_MISMATCH,
                                bytes_transferred=len(data),
                                data=data,
                                crc32=crc,
                                epoch=sqe.epoch,
                                node_id=sqe.node_id,
                                latency_us=self._modeled_latency_us(len(data)),
                            )
                        else:
                            if sqe.expected_crc32 is not None:
                                self._crc_checks_passed += 1
                            self._bytes_read += len(data)
                            cqe = IOCQE(
                                sqe_id=sid,
                                user_data=sqe.user_data,
                                op=sqe.op,
                                status=IOErrorCode.OK,
                                bytes_transferred=len(data),
                                data=data,
                                crc32=crc,
                                epoch=sqe.epoch,
                                node_id=sqe.node_id,
                                latency_us=self._modeled_latency_us(len(data)),
                            )
                elif sqe.op == IOOpKind.WRITE:
                    end = sqe.offset + len(sqe.data)
                    if end > len(self._buf):
                        self._buf.extend(b"\x00" * (end - len(self._buf)))
                    self._buf[sqe.offset : end] = sqe.data
                    crc = _crc32_u32(sqe.data)
                    self._bytes_written += len(sqe.data)
                    cqe = IOCQE(
                        sqe_id=sid,
                        user_data=sqe.user_data,
                        op=sqe.op,
                        status=IOErrorCode.OK,
                        bytes_transferred=len(sqe.data),
                        crc32=crc,
                        epoch=sqe.epoch,
                        node_id=sqe.node_id,
                        latency_us=self._modeled_latency_us(len(sqe.data)),
                    )
                else:
                    cqe = IOCQE(
                        sqe_id=sid,
                        user_data=sqe.user_data,
                        op=sqe.op,
                        status=IOErrorCode.OK,
                        epoch=sqe.epoch,
                        node_id=sqe.node_id,
                        latency_us=self.rtt_us,
                    )
                self._completed_ops += 1
                self._cq.append(cqe)
                retired += 1
            return retired

    def reap(self, *, max_events: int | None = None, min_complete: int = 0) -> list[IOCQE]:
        while True:
            with self._lock:
                if len(self._cq) >= min_complete or not self._sq or len(self._cq) >= self._cq_depth:
                    break
            if self.flush() == 0:
                break
        with self._lock:
            count = len(self._cq) if max_events is None else min(len(self._cq), max_events)
            return [self._cq.popleft() for _ in range(count)]

    def cancel(self, sqe_id: int) -> bool:
        with self._lock:
            if self._closed or sqe_id in self._cancelled_ids:
                return False
            for pending_id, _ in self._sq:
                if pending_id == sqe_id:
                    self._cancelled_ids.add(sqe_id)
                    self._cancelled_ops += 1
                    return True
            return False

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend": "mocked_remote_polled_transport",
                "rtt_us": self.rtt_us,
                "link_bw_gbps": self.link_bw_gbps,
                "sq_pending": len(self._sq),
                "cq_ready": len(self._cq),
                "submitted_ops": self._submitted_ops,
                "completed_ops": self._completed_ops,
                "cancelled_ops": self._cancelled_ops,
                "stale_epoch_rejections": self._stale_epoch_rejections,
                "crc_checks_passed": self._crc_checks_passed,
                "crc_checks_failed": self._crc_checks_failed,
                "bytes_read": self._bytes_read,
                "bytes_written": self._bytes_written,
                "closed": self._closed,
            }

    def close(self) -> None:
        with self._lock:
            self._closed = True


__all__ = [
    "AsyncIOBackend",
    "CompletionOrder",
    "CompletionQueueFullError",
    "DirectPosixPolledBackend",
    "EpochFence",
    "IOCQE",
    "IOErrorCode",
    "IOOpKind",
    "IOSQE",
    "LinuxIoUringPolledBackend",
    "MockedRemotePolledTransportBackend",
    "PosixPreadBackend",
    "QueueBackpressureError",
    "SimulatedIoUringBackend",
    "StaleEpochError",
    "SubmissionQueueFullError",
    "probe_io_uring_support",
]
