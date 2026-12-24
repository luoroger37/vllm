# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prioritize foreground transfers over speculative D2H writes."""

import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.utils.math_utils import cdiv
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    GPULoadStoreSpec,
    LoadStoreSpec,
    TransferResult,
)

if TYPE_CHECKING:
    from vllm.v1.kv_offload.cpu.gpu_worker import SingleDirectionOffloadingHandler


@dataclass(slots=True)
class _Write:
    paused: float = 0.0
    pauses: int = 0
    cancelled: bool = False


class StoreGate:
    """One gate per MultiConnector worker, shared with its sender threads."""

    def __init__(self, chunk_blocks: int = 16, store_max_defer_ms: int = 200):
        if type(chunk_blocks) is not int or chunk_blocks < 1:
            raise ValueError("chunk_blocks must be a positive integer")
        if type(store_max_defer_ms) is not int or store_max_defer_ms < 0:
            raise ValueError("store_max_defer_ms must be a non-negative integer")
        self.chunk_blocks = chunk_blocks
        self.max_defer = store_max_defer_ms / 1000
        self.high_prio_io_inflight = 0
        self.condition = threading.Condition()

    @contextmanager
    def priority(self) -> Iterator[None]:
        with self.condition:
            self.high_prio_io_inflight += 1
        try:
            yield
        finally:
            with self.condition:
                self.high_prio_io_inflight -= 1
                if not self.high_prio_io_inflight:
                    self.condition.notify_all()

    def admit(self, write: _Write) -> bool:
        with self.condition:
            if self.high_prio_io_inflight and not write.cancelled:
                write.pauses += 1
                start = time.monotonic()
                idle = self.condition.wait_for(
                    lambda: not self.high_prio_io_inflight or write.cancelled,
                    timeout=self.max_defer - write.paused,
                )
                write.paused += time.monotonic() - start
                if not idle or write.paused > self.max_defer:
                    write.cancelled = True
            return not write.cancelled


def store_chunks(
    src: GPULoadStoreSpec, dst: BlockIDsLoadStoreSpec, width: int, chunk_blocks: int
) -> Iterator[tuple[GPULoadStoreSpec, BlockIDsLoadStoreSpec]]:
    """Keep the original HMA group and intra-CPU-page offset for each slice."""
    gpu_start = cpu_start = 0
    for g, (size, index) in enumerate(zip(src.group_sizes, src.block_indices)):
        if not size:
            continue
        skip = index % width
        for start in range(0, size, chunk_blocks):
            end = min(start + chunk_blocks, size)
            sizes = [0] * len(src.group_sizes)
            sizes[g] = end - start
            indices = list(src.block_indices)
            indices[g] += start
            lo = cpu_start + (skip + start) // width
            hi = cpu_start + cdiv(skip + end, width)
            yield (
                GPULoadStoreSpec(
                    src.block_ids[gpu_start + start : gpu_start + end].tolist(),
                    sizes,
                    indices,
                ),
                type(dst)(dst.block_ids[lo:hi].tolist()),
            )
        gpu_start += size
        cpu_start += cdiv(skip + size, width)
    assert cpu_start == len(dst.block_ids)


class GatedStores:
    """A single submission thread owns the store stream and descriptor pool.

    Only one slice may have outstanding DMA. Completion (even cancellation)
    fences that slice before the scheduler can reuse either endpoint.
    """

    def __init__(self, handler: "SingleDirectionOffloadingHandler", gate: StoreGate):
        self.handler = handler
        self.gate = gate
        self.pending: dict[int, tuple[_Write, Future[TransferResult]]] = {}
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kv-d2h")

    def transfer_async(
        self, job_id: int, src: GPULoadStoreSpec, dst: LoadStoreSpec
    ) -> bool:
        assert isinstance(dst, BlockIDsLoadStoreSpec)
        # Capture the producer stream on its own thread, before deferral.
        ready = torch.cuda.current_stream().record_event()
        write = _Write()
        self.pending[job_id] = (
            write,
            self.executor.submit(self._copy, write, job_id, ready, src, dst),
        )
        return True

    def _copy(
        self,
        write: _Write,
        job_id: int,
        ready: torch.cuda.Event,
        src: GPULoadStoreSpec,
        dst: BlockIDsLoadStoreSpec,
    ) -> TransferResult:
        with torch.cuda.device(ready.device):
            return self._run(write, job_id, ready, src, dst)

    def _run(
        self,
        write: _Write,
        job_id: int,
        ready: torch.cuda.Event,
        src: GPULoadStoreSpec,
        dst: BlockIDsLoadStoreSpec,
    ) -> TransferResult:
        elapsed = 0.0
        size = 0
        for gpu, cpu in store_chunks(
            src, dst, self.handler.dst_blocks_per_chunk, self.gate.chunk_blocks
        ):
            if not self.gate.admit(write):
                return TransferResult(job_id, False, cancelled=True)
            self.handler.transfer_async(job_id, gpu, cpu, producer=ready)
            self.handler.wait({job_id})
            (result,) = self.handler.get_finished()
            assert result.success and result.transfer_time is not None
            assert result.transfer_size is not None
            elapsed += result.transfer_time
            size += result.transfer_size
        return TransferResult(job_id, True, size, elapsed)

    def cancel(self, ids: set[int]) -> None:
        with self.gate.condition:
            for job_id in self.pending.keys() & ids:
                write, future = self.pending[job_id]
                if not future.done():
                    write.cancelled = True
                    future.cancel()
            self.gate.condition.notify_all()

    def wait(self, job_ids: set[int]) -> None:
        for job_id in self.pending.keys() & job_ids:
            _, future = self.pending[job_id]
            if not future.cancelled():
                future.result()

    def get_finished(self) -> list[TransferResult]:
        results = []
        for job_id, (write, future) in list(self.pending.items()):
            if not future.done():
                continue
            if not future.cancelled():
                result = future.result()
            if write.cancelled:
                result = TransferResult(job_id, False, cancelled=True)
            results.append(result)
            del self.pending[job_id]
        return results

    def shutdown(self) -> None:
        self.cancel(set(self.pending))
        self.executor.shutdown()
        try:
            self.get_finished()
        finally:
            self.handler.shutdown()
