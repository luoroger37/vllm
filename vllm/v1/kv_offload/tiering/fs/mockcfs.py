# SPDX-License-Identifier: Apache-2.0
"""A shared filesystem tier. Only the scheduler publishes durable samples."""

import errno
import json
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import replace
from itertools import chain
from pathlib import Path

import httpx
import zmq

from vllm.distributed.kv_events import EventBatch, ZmqEventPublisher
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    OffloadingSpec,
    OffloadKey,
    ReqContext,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.tiering.base import JobId, JobResult, TransferJob
from vllm.v1.kv_offload.tiering.fs.manager import (
    FileSystemTierManager,
    FsAsyncLookupManager,
)
from vllm.v1.kv_offload.tiering.l3 import SAMPLE, L3Request

logger = init_logger(__name__)


class MockLookup(FsAsyncLookupManager):
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> bool | None:
        if l3 := req_context.get_state(L3Request):
            if l3.decode:
                return False
            end = l3.position(req_context, key)
            if l3.failed_at is not None and end >= l3.failed_at:
                return False
            if end <= l3.hint:
                l3.skipped += 1
                return True

        tier = self._tier
        assert isinstance(tier, MockCFSTierManager)
        length = req_context.prompt_tokens
        if length is not None and length < tier.read_min_prompt_tokens:
            return False
        return super().lookup(key, req_context)

    def batch_lookup(
        self, keys: list[OffloadKey], req_context: ReqContext
    ) -> Iterable[bool]:
        if l3 := req_context.get_state(L3Request):
            l3.probes += len(keys)
        tier = self._tier
        assert isinstance(tier, MockCFSTierManager)
        if tier.http is None:
            return super().batch_lookup(keys, req_context)
        paths = [tier.relative(tier.file_mapper.get_file_name(key)) for key in keys]
        hits = tier.http.post("/exists", json=paths).raise_for_status().json()
        if (
            not isinstance(hits, list)
            or len(hits) != len(paths)
            or any(type(hit) is not bool for hit in hits)
        ):
            raise ValueError("invalid MockCFS lookup response")
        return hits


class MockCFSTierManager(FileSystemTierManager):
    """Use the FS transfer queue and partial promotion completion unchanged."""

    lookup_cls = MockLookup

    def __init__(
        self,
        offloading_spec: OffloadingSpec,
        primary_kv_view: memoryview,
        tier_type: str,
        root_dir: str,
        event_endpoint: str,
        index_block_size: int,
        model_id: str,
        layout_key: str,
        storage_domain: str,
        min_tokens: int = 4096,
        shared_url: str | None = None,
        replay_endpoint: str | None = None,
        batch_io: bool = False,
        replay_steps: int = 16384,
        read_min_prompt_tokens: int = 0,
        store_min_prompt_tokens: int = 0,
        **kwargs,
    ):
        if not 1 <= replay_steps <= 16384:
            raise ValueError("invalid MockCFS replay window")
        if index_block_size <= 0 or SAMPLE % index_block_size or min_tokens < 0:
            raise ValueError("invalid MockCFS block size or admission threshold")
        if any(
            type(limit) is not int or limit < 0
            for limit in (read_min_prompt_tokens, store_min_prompt_tokens)
        ):
            raise ValueError(
                "MockCFS read and store minimums must be non-negative integers"
            )
        config = offloading_spec.config
        self.strides = {
            group.group_id: group.tokens_per_block * offloading_spec.blocks_per_chunk
            for group in config.groups
            if group.sliding_window_size_in_chunks is None
        }
        if not self.strides:
            raise ValueError("MockCFS requires a full-attention group")
        self.domain = dict(
            model_id=model_id, layout_key=layout_key, storage_domain=storage_domain
        )
        self.min_tokens = min_tokens
        self.read_min_prompt_tokens = read_min_prompt_tokens
        self.store_min_prompt_tokens = store_min_prompt_tokens
        self.root = Path(root_dir)
        self.batch_io = batch_io
        self.http = (
            httpx.Client(
                base_url=shared_url,
                timeout=60,
                trust_env=False,
                limits=httpx.Limits(
                    max_connections=64,
                    max_keepalive_connections=48,
                    keepalive_expiry=120,
                ),
            )
            if shared_url
            else None
        )
        self.pub = None
        # The per-DP scheduler owns a single transfer job spanning all TP/PP
        # ranks. complete_store() gates cascade on pending_count == 0.
        if config.parallel.rank == 0 and replay_endpoint is not None:
            self.pub = ZmqEventPublisher(
                data_parallel_rank=config.parallel.data_parallel_index,
                endpoint=event_endpoint,
                replay_endpoint=replay_endpoint,
                topic=f"l3/{uuid.uuid4().hex}",
                buffer_steps=replay_steps,
                max_queue_size=8192,
            )
        elif config.parallel.rank == 0:
            self.pub = zmq.Context.instance().socket(zmq.PUB)
            self.pub.setsockopt(zmq.LINGER, 0)
            self.pub.connect(event_endpoint)
        self.jobs: dict[JobId, TransferJob] = {}
        self.missing: set[JobId] = set()
        self._verified_prompt: dict[JobId, list[OffloadKey]] = {}
        super().__init__(
            offloading_spec, primary_kv_view, tier_type, root_dir, **kwargs
        )

    def _publish(self, event: dict) -> None:
        if isinstance(self.pub, ZmqEventPublisher):
            self.pub.publish(EventBatch(ts=time.time(), events=[event]))
        else:
            assert self.pub is not None
            self.pub.send_json(event)

    def relative(self, path: str) -> str:
        return Path(path).relative_to(self.root).as_posix()

    def _batch(self, paths: list[str], offsets: list[int], *, write: bool) -> None:
        assert self.http is not None
        size = self._block_size
        limit = max(1, (16 << 20) // size)
        view = self._primary_kv_view.cast("B")
        done = 0
        try:
            for pos in range(0, len(paths), limit):
                names = [self.relative(p) for p in paths[pos : pos + limit]]
                indices = offsets[pos : pos + limit]
                header = json.dumps(dict(paths=names, size=size)).encode() + b"\n"
                if write:
                    content = b"".join([header] + [view[i : i + size] for i in indices])
                    self.http.post("/write", content=content).raise_for_status()
                    done += len(names)
                    continue
                response = self.http.post("/read", content=header).raise_for_status()
                data = memoryview(response.content)
                count = response.headers.get("x-pages", "")
                if (
                    not count.isdecimal()
                    or int(count) > len(names)
                    or len(data) != int(count) * size
                ):
                    raise OSError(errno.EIO, "invalid MockCFS response")
                for j in range(int(count)):
                    offset = indices[j]
                    view[offset : offset + size] = data[j * size : (j + 1) * size]
                    done += 1
                if int(count) != len(names):
                    raise FileNotFoundError(errno.ENOENT, "MockCFS GC", paths[done])
        except (OSError, httpx.HTTPError) as exc:
            exc.num_succeeded = done
            raise

    def _store(self, paths: list[str], offsets: list[int]) -> None:
        if self.http is None:
            return super()._store(paths, offsets)
        if self.batch_io:
            try:
                return self._batch(paths, offsets, write=True)
            except httpx.HTTPError as exc:
                raise OSError(errno.EIO, str(exc)) from exc
        view = self._primary_kv_view.cast("B")
        for path, offset in zip(paths, offsets, strict=True):
            data = bytes(view[offset : offset + self._block_size])
            self.http.put("/kv/" + self.relative(path), content=data).raise_for_status()

    def _load(self, job_id: JobId, paths: list[str], offsets: list[int]) -> None:
        try:
            if self.http is None:
                return super()._load(job_id, paths, offsets)
            if self.batch_io:
                return self._batch(paths, offsets, write=False)
            view = self._primary_kv_view.cast("B")
            for i, (path, offset) in enumerate(zip(paths, offsets, strict=True)):
                try:
                    response = self.http.get("/kv/" + self.relative(path))
                    if response.status_code == 404:
                        raise FileNotFoundError(errno.ENOENT, "MockCFS GC", path)
                    data = response.raise_for_status().content
                    if len(data) != self._block_size:
                        raise OSError(errno.EIO, "short MockCFS read", path)
                    view[offset : offset + self._block_size] = data
                except (OSError, httpx.HTTPError) as exc:
                    exc.num_succeeded = i
                    raise
        except (OSError, httpx.HTTPError) as exc:
            if isinstance(exc, OSError) and exc.errno == errno.ENOENT:
                self.missing.add(job_id)
            if isinstance(exc, httpx.HTTPError):
                error = OSError(errno.EIO, str(exc))
                error.num_succeeded = exc.num_succeeded
                raise error from exc
            raise

    def should_cascade(self, req_context: ReqContext) -> bool:
        # Decode writes may only use idle capacity. Reject them before
        # create_store_job pins any primary pages.
        l3 = req_context.get_state(L3Request)
        if not l3 or not l3.decode:
            return not self.store_min_prompt_tokens or (
                req_context.prompt_tokens is not None
                and req_context.prompt_tokens >= self.store_min_prompt_tokens
            )
        # Never preempt a promotion. Allow bounded same-DP decode writes
        # to overlap so that consecutive checkpoints do not drop each other.
        return len(self.jobs) < 32 and all(
            not j.is_promotion and j.req_context.get_state(L3Request).decode
            for j in self.jobs.values()
        )

    def _make_store_task(self, job: TransferJob) -> Callable[[], None]:
        store = super()._make_store_task(job)
        ctx = job.req_context
        l3 = ctx.get_state(L3Request)
        if self.pub is None or not l3 or not l3.prompt_keys:
            return store

        # Only the first D store takes the snapshot. Check the final, atomically
        # published files on the I/O worker, bypassing hints and cached lookups.
        keys, l3.prompt_keys = l3.prompt_keys, []

        def store_and_check() -> None:
            store()
            try:
                hits = self._lookup_manager.batch_lookup(keys, ctx)
                self._verified_prompt[job.job_id] = [
                    key for key, hit in zip(keys, hits, strict=True) if hit
                ]
            except (httpx.HTTPError, OSError) as exc:
                # The suffix write succeeded. Keep its ACK pending behind the gap.
                logger.warning(
                    "Cannot confirm MockCFS prompt for %s: %s", ctx.req_id, exc
                )

        return store_and_check

    def submit_store(self, job_metadata: TransferJob) -> None:
        self.jobs[job_metadata.job_id] = job_metadata
        super().submit_store(job_metadata)

    def submit_load(self, job_metadata: TransferJob) -> None:
        ctx = job_metadata.req_context
        if l3 := ctx.get_state(L3Request):
            # Jobs may interleave cache groups. Stop at the earliest failed page.
            keys = list(job_metadata.keys)
            order = sorted(range(len(keys)), key=lambda i: l3.position(ctx, keys[i]))
            job_metadata = replace(
                job_metadata,
                keys=[keys[i] for i in order],
                chunk_ids=job_metadata.chunk_ids[order],
            )
        self.jobs[job_metadata.job_id] = job_metadata
        super().submit_load(job_metadata)

    def get_finished_jobs(self) -> Iterable[JobResult]:
        for result in super().get_finished_jobs():
            job = self.jobs.pop(result.job_id)
            prompt = self._verified_prompt.pop(result.job_id, ())
            ctx = job.req_context
            l3 = ctx.get_state(L3Request)
            missing = job.job_id in self.missing
            self.missing.discard(job.job_id)
            if l3 and job.is_promotion and not result.success:
                kept = len(result.successful_keys or ())
                end = l3.position(ctx, list(job.keys)[kept])
                sample = l3.truncate(end)
                if missing and sample is not None and self.pub is not None:
                    self._publish(
                        {
                            **self.domain,
                            "type": "L3_PRUNE_FROM",
                            "broken_coarse_seq_hash": sample,
                            "ts_ms": time.time_ns() // 1_000_000,
                        }
                    )
                    logger.info(
                        "L3_PRUNE_FROM req=%s hash=%d end=%d kept=%d hint=%d",
                        ctx.req_id,
                        sample,
                        end,
                        kept,
                        l3.hint,
                    )
            elif l3 and job.is_promotion:
                # These pages are already durable. Advance the prefix without
                # advertising them again, so later writes can extend it.
                l3.stored(ctx, job.keys, self.strides)
            elif (
                l3
                and result.success
                and self.pub is not None
                and (l3.decode or (ctx.prompt_tokens or 0) >= self.min_tokens)
            ):
                for key in job.keys:
                    group = get_offload_group_idx(key)
                    if group in self.strides and l3.position(ctx, key) % SAMPLE == 0:
                        logger.info(
                            "MockCFS sample req=%s group=%d end=%d path=%s",
                            ctx.req_id,
                            group,
                            l3.position(ctx, key),
                            self.relative(self.file_mapper.get_file_name(key)),
                        )
                delta = l3.stored(ctx, chain(prompt, job.keys), self.strides)
                if delta:
                    logger.info(
                        "L3_ACK req=%s decode=%s hashes=%s",
                        ctx.req_id,
                        l3.decode,
                        delta,
                    )
                    self._publish(
                        {
                            **self.domain,
                            "type": "L3_STORED",
                            "coarse_seq_hashes": delta,
                            "ts_ms": time.time_ns() // 1_000_000,
                        }
                    )
                    logger.info(
                        "L3_STORED req=%s delta=%d through=%d",
                        ctx.req_id,
                        len(delta),
                        l3.emitted * SAMPLE,
                    )
            if job.is_promotion:
                logger.info(
                    "MockCFS read req=%s keys=%d success=%s",
                    ctx.req_id,
                    len(job.keys),
                    result.success,
                )
            yield result

    def on_request_finished(self, req_context: ReqContext) -> None:
        super().on_request_finished(req_context)
        if l3 := req_context.get_state(L3Request):
            logger.info(
                "MockCFS req=%s hint=%d skipped=%d probes=%d failed_at=%s",
                req_context.req_id,
                l3.hint,
                l3.skipped,
                l3.probes,
                l3.failed_at,
            )

    def shutdown(self) -> None:
        super().shutdown()
        if isinstance(self.pub, ZmqEventPublisher):
            self.pub.shutdown()
        elif self.pub is not None:
            self.pub.close()
        if self.http is not None:
            self.http.close()
