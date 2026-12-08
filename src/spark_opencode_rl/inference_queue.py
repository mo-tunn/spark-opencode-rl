"""Bounded dynamic microbatch queue for one colocated policy model."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

T = TypeVar("T")
R = TypeVar("R")


@dataclass
class _Pending(Generic[T, R]):
    value: T
    submitted_at: float
    expires_at: float
    ready: threading.Event
    result: R | Exception | None = None
    error: BaseException | None = None
    queue_wait_seconds: float = 0.0
    batch_size: int = 0


class DynamicBatchQueue(Generic[T, R]):
    """Coalesce concurrent requests into bounded batches with backpressure.

    The processor is called by a single worker, so all model access is serialized
    and an optimizer update cannot race active inference. Arrival timing controls
    the batch size; no request is duplicated, reordered within a response, or
    silently dropped.
    """

    def __init__(self, processor: Callable[[list[T]], list[R | Exception]], *, max_batch_size: int,
                 max_queue_size: int, wait_ms: float = 8.0):
        if max_batch_size < 1 or max_queue_size < max_batch_size or wait_ms < 0:
            raise ValueError("Invalid inference queue bounds")
        self.processor = processor
        self.max_batch_size = max_batch_size
        self.wait_seconds = wait_ms / 1000
        self._queue: queue.Queue[_Pending[T, R] | None] = queue.Queue(maxsize=max_queue_size)
        self._closed = False
        self._close_lock = threading.Lock()
        self._worker = threading.Thread(target=self._run, name="spark-inference-batcher", daemon=True)
        self._worker.start()

    def submit(self, value: T, *, timeout: float = 120.0) -> tuple[R, float, int]:
        now = time.perf_counter()
        pending: _Pending[T, R] = _Pending(value, now, now + timeout, threading.Event())
        with self._close_lock:
            if self._closed:
                raise RuntimeError("Inference queue is closed")
            self._queue.put(pending, timeout=max(0, pending.expires_at - time.perf_counter()))
        if not pending.ready.wait(timeout=max(0, pending.expires_at - time.perf_counter())):
            raise TimeoutError("Inference request timed out in the queue")
        if pending.error is not None:
            raise RuntimeError(
                f"Inference batch failed: {type(pending.error).__name__}: {pending.error}"
            ) from pending.error
        if pending.result is None:
            raise RuntimeError("Inference batch returned no result")
        if isinstance(pending.result, Exception):
            raise pending.result
        return pending.result, pending.queue_wait_seconds, pending.batch_size

    def _run(self) -> None:
        while True:
            first = self._queue.get()
            if first is None:
                self._queue.task_done()
                return
            batch = [first]
            stop_after_batch = False
            deadline = time.perf_counter() + self.wait_seconds
            while len(batch) < self.max_batch_size:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    next_item = self._queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if next_item is None:
                    self._queue.task_done()
                    stop_after_batch = True
                    break
                batch.append(next_item)
            batch_started = time.perf_counter()
            live = []
            for item in batch:
                if item.expires_at <= batch_started:
                    item.error = TimeoutError("Inference expired before model execution")
                    item.ready.set()
                    self._queue.task_done()
                else:
                    live.append(item)
            batch = live
            try:
                if not batch:
                    if stop_after_batch:
                        return
                    continue
                results = self.processor([item.value for item in batch])
                if len(results) != len(batch):
                    raise RuntimeError("Inference processor changed batch cardinality")
                for item, result in zip(batch, results, strict=True):
                    item.result = result
            except BaseException as error:
                for item in batch:
                    item.error = error
            finally:
                for item in batch:
                    item.queue_wait_seconds = max(0.0, batch_started - item.submitted_at)
                    item.batch_size = len(batch)
                    item.ready.set()
                    self._queue.task_done()
            if stop_after_batch:
                return

    def close(self, *, timeout: float = 10.0) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self._queue.put(None, timeout=timeout)
        self._worker.join(timeout=timeout)
        if self._worker.is_alive():
            raise TimeoutError("Inference queue worker did not stop")

    def __enter__(self) -> "DynamicBatchQueue[T, R]":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
