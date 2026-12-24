# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import sys
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.v1.kv_offload.base import (
    LookupResult,
    ReqContext,
    ScheduleEndContext,
    make_offload_key,
)
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.tiering.base import TransferJob
from vllm.v1.kv_offload.tiering.eic import EicTierManager
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)

pytestmark = pytest.mark.skip_global_cleanup


class ControlledStorage:
    class Buffers(list):
        def append(self, address, length, registered):
            super().append((address, length))

    def __init__(self):
        self.condition = threading.Condition()
        self.started = []
        self.release = {kind: threading.Event() for kind in b"fsp"}

    def init(self, *args):
        return 0

    def deinit(self):
        return 0

    def register_memory(self, *args):
        return True

    def unregister_memory(self, *args):
        pass

    def mget(self, keys, options, buffers):
        kind = bytes.fromhex(keys[0].rsplit(":", 1)[1])[0]
        with self.condition:
            self.started.append(kind)
            self.condition.notify_all()
        assert self.release[kind].wait(timeout=10)
        for address, length in buffers:
            ctypes.memset(address, kind, length)
        return 0, None, SimpleNamespace(status_codes=[0] * len(keys))

    def read_started(self, kind, count=1, timeout=5):
        with self.condition:
            return self.condition.wait_for(
                lambda: self.started.count(ord(kind)) >= count, timeout=timeout
            )


@contextmanager
def configured_tier(monkeypatch, *, read_lanes=4, protocol_version="v5", **options):
    storage = ControlledStorage()
    monkeypatch.setitem(
        sys.modules,
        "eic",
        SimpleNamespace(
            __version__="1.7.3",
            Client=lambda: storage,
            StringVector=list,
            IOBuffers=storage.Buffers,
            InitOption=SimpleNamespace,
            MemoryInfo=SimpleNamespace,
            GetOption=SimpleNamespace,
            TransportType=SimpleNamespace(TRANSPORT_RDMA=0),
            MemoryType=SimpleNamespace(MEMORY_CUDA=0),
            LogLevel=int,
            StatusCode=SimpleNamespace(
                SUCCESS=0, PARTIAL_FAILED=2, KEY_NOT_EXIST=5, FAILED=6
            ),
        ),
    )
    torch_empty = torch.empty

    def cpu_staging(*args, pin_memory=False, **kwargs):
        # The mock SDK consumes virtual addresses without registering for DMA.
        return torch_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", cpu_staging)
    config = OffloadingConfig(
        groups=(OffloadingGroupConfig(64, ("group",), 8),),
        worker_kv_bytes_per_block=64,
        enable_kv_cache_events=False,
        extra_config={"cpu_bytes_to_use": 8192},
        engine_id="test",
        model=OffloadingModelConfig("test", "float16"),
        cache=OffloadingCacheConfig(64, 1),
        parallel=OffloadingParallelConfig(0, 1, 1, 1, 1, 1, 0, 1, None, False),
        packed_group_byte_ranges=((8, ((0, 64),)),),
        packed_pcp_replicated_groups=(8,),
    )
    host = np.zeros((24, 64), dtype=np.uint8)
    tier = EicTierManager(
        CPUOffloadingSpec(config),
        memoryview(host),
        "eic",
        "mock",
        "test",
        "test",
        "test",
        "0" * 64,
        "1" * 64,
        "",
        "",
        60,
        protocol_version=protocol_version,
        read_lanes=read_lanes,
        **options,
        batch_chunks=1,
        canonical_replicated_pages=True,
        atomic_page_publish=True,
    )
    try:
        yield tier, storage, host
    finally:
        for event in storage.release.values():
            event.set()
        tier.shutdown()


@pytest.fixture
def eic_tier(monkeypatch):
    with configured_tier(monkeypatch) as current:
        yield current


def job(job_id, name, slots):
    keys = [make_offload_key(name.encode() + bytes([slot]), 8) for slot in slots]
    return TransferJob(job_id, keys, np.array(slots), True, ReqContext(req_id=name))


@pytest.mark.parametrize("max_pages", [0, 1])
def test_demand_promotes_and_publishes_shared_prefix_between_steps(
    eic_tier, monkeypatch, max_pages
):
    tier, storage, host = eic_tier
    prefix = [make_offload_key(b"f" + bytes([i]), 8) for i in range(4)]
    probe_started = threading.Event()
    release_probe = threading.Event()
    finish_poll = threading.Event()

    def exists(keys, deadline):
        probe_started.set()
        assert release_probe.wait(timeout=5)
        return [key != prefix[2] for key in keys]

    monkeypatch.setattr(tier, "exists", exists)
    region = MagicMock()
    region.create_kv_memoryview.return_value = memoryview(host)
    primary = CPUPrimaryTierOffloadingManager(len(host), region)
    manager = TieringOffloadingManager(
        primary,
        [tier],
        event_driven_eic_loads=True,
        tier_poll_interval_s=60,
        max_inflight_l3_read_bytes=max_pages * host.strides[0],
    )
    complete_write = primary.complete_write

    def publish(keys, context, success):
        complete_write(keys, context, success)
        finish_poll.set()

    monkeypatch.setattr(primary, "complete_write", publish)
    try:
        contexts = [ReqContext(req_id="first"), ReqContext(req_id="follower")]
        with manager.lock:
            for context in contexts:
                manager.on_new_request(context)
                assert all(
                    manager.lookup(key, context) is LookupResult.RETRY for key in prefix
                )
                manager.track_demand_prefix(context, prefix)
            manager.on_schedule_end(
                ScheduleEndContext(new_req_ids=(), preempted_req_ids=())
            )

        assert probe_started.wait(5)
        assert not storage.started
        release_probe.set()
        assert storage.read_started("f")
        with manager.lock:
            assert primary.lookup(prefix[0], contexts[0]) is LookupResult.HIT_PENDING
        storage.release[ord("f")].set()
        assert finish_poll.wait(5)
        with manager.lock:
            expected_pages = max_pages or 2
            for context in contexts:
                assert [primary.lookup(key, context) for key in prefix] == [
                    LookupResult.HIT
                ] * expected_pages + [LookupResult.MISS] * (
                    len(prefix) - expected_pages
                )
            assert storage.started == [ord("f")] * expected_pages
            if max_pages:
                assert manager.read_budget.inflight_bytes == host.strides[0]
                manager.prepare_load(prefix[:expected_pages], contexts[0])
                manager.complete_load(prefix[:expected_pages], contexts[0])
                assert manager.read_budget.inflight_bytes == 0
            else:
                assert not manager.has_pending_work()
    finally:
        release_probe.set()
        storage.release[ord("f")].set()
        manager._stop_tier_poll_thread()


@pytest.mark.parametrize("reset", [False, True])
def test_late_demand_lookup_does_not_reserve_host_after_removal(
    eic_tier, monkeypatch, reset
):
    tier, storage, host = eic_tier
    key = make_offload_key(b"f", 8)
    lookup_started = threading.Event()
    release_probe = threading.Event()
    drained = threading.Event()

    def exists(keys, deadline):
        lookup_started.set()
        assert release_probe.wait(5)
        return [True]

    monkeypatch.setattr(tier, "exists", exists)
    drain = tier.drain_lookup_results

    def observe_drain():
        drain()
        if release_probe.is_set():
            drained.set()

    monkeypatch.setattr(tier, "drain_lookup_results", observe_drain)
    region = MagicMock()
    region.create_kv_memoryview.return_value = memoryview(host)
    primary = CPUPrimaryTierOffloadingManager(len(host), region)
    manager = TieringOffloadingManager(primary, [tier], event_driven_eic_loads=True)
    context = ReqContext(req_id="request")
    try:
        with manager.lock:
            manager.on_new_request(context)
            assert manager.lookup(key, context) is LookupResult.RETRY
            manager.track_demand_prefix(context, [key])
            manager.on_schedule_end(
                ScheduleEndContext(new_req_ids=(), preempted_req_ids=())
            )
        assert lookup_started.wait(5)
        with manager.lock:
            if reset:
                manager.reset_cache()
                manager.on_reset_flushed()
            else:
                manager.on_request_finished(context)
        release_probe.set()
        assert drained.wait(5)
        with manager.lock:
            assert primary.lookup(key, context) is LookupResult.MISS
            assert primary._num_write_pending_chunks == 0
            assert not storage.started
    finally:
        release_probe.set()
        manager._stop_tier_poll_thread()


def test_failed_event_allocation_leaves_the_demand_path_available(
    eic_tier, monkeypatch
):
    tier, storage, host = eic_tier
    key = make_offload_key(b"f", 8)
    attempted = threading.Event()
    region = MagicMock()
    region.create_kv_memoryview.return_value = memoryview(host)
    primary = CPUPrimaryTierOffloadingManager(len(host), region)
    manager = TieringOffloadingManager(primary, [tier], event_driven_eic_loads=True)
    allocation = primary.prepare_write

    def block_once(keys, context):
        attempted.set()
        return None

    monkeypatch.setattr(primary, "prepare_write", block_once)
    monkeypatch.setattr(tier, "exists", lambda keys, deadline: [True] * len(keys))
    context = ReqContext(req_id="request")
    end = ScheduleEndContext(new_req_ids=(), preempted_req_ids=())
    try:
        with manager.lock:
            manager.on_new_request(context)
            assert manager.lookup(key, context) is LookupResult.RETRY
            manager.track_demand_prefix(context, [key])
            manager.on_schedule_end(end)
        assert attempted.wait(5)
        with manager.lock:
            assert not manager._demand_prefixes
            assert primary.lookup(key, context) is LookupResult.MISS
            monkeypatch.setattr(primary, "prepare_write", allocation)
            assert manager.lookup(key, context) is LookupResult.HIT_PENDING
            manager.on_schedule_end(end)
            manager.on_schedule_end(end)
        assert storage.read_started("f")
        storage.release[ord("f")].set()
        tier.drain_jobs()
        with manager.lock:
            manager.on_schedule_end(end)
            assert primary.lookup(key, context) is LookupResult.HIT
            assert storage.started == [ord("f")]
    finally:
        storage.release[ord("f")].set()
        manager._stop_tier_poll_thread()


def test_eic_event_poll_sleeps_without_work(eic_tier, monkeypatch):
    tier, _, host = eic_tier
    region = MagicMock()
    region.create_kv_memoryview.return_value = memoryview(host)
    primary = CPUPrimaryTierOffloadingManager(len(host), region)
    entered = threading.Event()
    start = TieringOffloadingManager._start_tier_poll_thread
    with monkeypatch.context() as patch:
        patch.setattr(
            TieringOffloadingManager, "_start_tier_poll_thread", lambda _: None
        )
        manager = TieringOffloadingManager(primary, [tier], event_driven_eic_loads=True)
    calls = []
    wait = manager._tier_poll_wakeup.wait

    def record_wait(timeout):
        calls.append(timeout)
        entered.set()
        return wait(timeout)

    monkeypatch.setattr(manager._tier_poll_wakeup, "wait", record_wait)
    start(manager)
    try:
        assert entered.wait(5) and calls == [None]
        assert manager._lock.acquire(timeout=1)
        manager._lock.release()
    finally:
        manager._stop_tier_poll_thread()


@pytest.mark.parametrize(
    "opts",
    [
        dict(read_lanes=9),
        dict(read_lanes=True),
        dict(read_lanes=3, protocol_version="legacy"),
        dict(max_pending_read_jobs=1),
        dict(read_queue_wait_ms=1),
        dict(read_queue_wait_ms=1, max_pending_read_jobs=-1),
        dict(read_queue_wait_ms=-1, max_pending_read_jobs=1),
        dict(read_queue_wait_ms=60001, max_pending_read_jobs=1),
        dict(read_queue_wait_ms=100, max_pending_read_jobs=True),
        dict(read_queue_wait_ms=1.2, max_pending_read_jobs=1),
        dict(read_lanes=0, read_queue_wait_ms=1, max_pending_read_jobs=1),
        dict(
            read_lanes=1,
            protocol_version="legacy",
            read_queue_wait_ms=1,
            max_pending_read_jobs=1,
        ),
    ],
)
def test_read_admission_config(monkeypatch, opts):
    with (
        pytest.raises(ValueError, match="EIC read"),
        configured_tier(monkeypatch, **opts),
    ):
        pytest.fail("invalid EIC read options accepted")


@pytest.mark.parametrize("lanes", [2, 4, 8])
def test_read_lane_limit_without_queue(monkeypatch, lanes):
    with configured_tier(monkeypatch, read_lanes=lanes) as (tier, storage, host):
        for i in range(lanes):
            assert tier.has_read_capacity()
            tier.submit_load(job(i, "f" + str(i), [i]))
        assert storage.read_started("f", lanes)
        assert not tier.has_read_capacity()
        tier.submit_load(job(lanes, "s", [lanes]))
        (failed,) = tier.get_finished_jobs()
        assert not failed.success and failed.job_id == lanes
        assert not tier._waiting_reads and not host.any()
        storage.release[ord("f")].set()
        tier.drain_jobs()
        ok = list(tier.get_finished_jobs())
        assert len(ok) == lanes and all(a.success for a in ok)
        assert tier.has_read_capacity() and not tier.has_pending_work()


def test_read_queue_fifo_and_lease(monkeypatch, tmp_path):
    from vllm.v1.kv_offload.tiering import eic
    from vllm.v1.kv_offload.tiering.host_budget import HostByteBudget

    monkeypatch.setattr(
        eic, "HostByteBudget", lambda name, cap: HostByteBudget(name, cap, tmp_path)
    )
    with configured_tier(
        monkeypatch,
        read_lanes=1,
        max_pending_read_jobs=2,
        read_queue_wait_ms=5000,
        host_byte_budget_bytes=192,
    ) as (tier, storage, host):
        for i, key in enumerate(("f", "s", "p", "s2")):
            assert tier.has_read_capacity() == (i < 3)
            tier.submit_load(job(i, key, [i]))
        assert storage.read_started("f")
        assert list(tier._waiting_reads) == [1, 2]
        assert set(tier._budget_leases) == {0, 1, 2}
        (refused,) = tier.get_finished_jobs()
        assert not refused.success and refused.job_id == 3
        for i, key in enumerate("fsp"):
            assert storage.read_started(key)
            assert storage.started == list(b"fsp"[: i + 1])
            storage.release[ord(key)].set()
            tier._pending[i][1].result(timeout=5)
            (result,) = tier.get_finished_jobs()
            assert result.success and result.job_id == i
            assert (host[i] == ord(key)).all()
            assert i not in tier._budget_leases
        assert not tier._budget_leases and not tier._read_progress
        assert not tier.has_pending_work() and not host[3].any()


@pytest.mark.parametrize(
    "action", ["expire", "request_deadline", "cancel", "reset", "close"]
)
def test_read_queue_abort_without_io(monkeypatch, action):
    with configured_tier(
        monkeypatch,
        read_lanes=1,
        max_pending_read_jobs=1,
        read_queue_wait_ms=5000,
        read_timeout_ms=10000,
    ) as (tier, storage, host):
        active = job(0, "f", [0])
        queued = job(1, "s", [1])
        tier.submit_load(active)
        assert storage.read_started("f")
        if action == "request_deadline":
            tier._read_deadlines["s"] = time.monotonic() + 0.15
        tier.submit_load(queued)
        assert not tier.has_read_capacity()
        if action == "cancel":
            queued.req_context.request_finished = True
            tier.on_request_finished(queued.req_context)
        elif action == "reset":
            storage.release[ord("f")].set()
            tier.drain_jobs()
        elif action == "close":
            queued.req_context.request_finished = True
        else:
            delay = tier.next_read_queue_delay()
            assert delay is not None and 0 < delay <= (
                0.15 if action == "request_deadline" else 5
            )
            now = time.monotonic() + delay + 0.01
            with monkeypatch.context() as patch:
                patch.setattr(time, "monotonic", lambda: now)
                results = list(tier.get_finished_jobs())
        if action not in ("expire", "request_deadline"):
            results = list(tier.get_finished_jobs())
        (rejected,) = [a for a in results if a.job_id == 1]
        assert not rejected.success and rejected.deferred_release is None
        assert not getattr(rejected, "missing", False)
        assert tier.has_read_capacity() and tier.next_read_queue_delay() is None
        storage.release[ord("f")].set()
        tier.drain_jobs()
        list(tier.get_finished_jobs())
        assert storage.started == [ord("f")] and not host[1].any()
        assert not tier.has_pending_work() and not tier._read_progress
        assert tier._pending_reads == 0 and not tier._retired_reads


def test_queue_timer_wakes_event_poll(monkeypatch):
    with configured_tier(
        monkeypatch, read_lanes=1, max_pending_read_jobs=1, read_queue_wait_ms=100
    ) as (tier, storage, host):
        region = MagicMock()
        region.create_kv_memoryview.return_value = memoryview(host)
        primary = CPUPrimaryTierOffloadingManager(len(host), region)
        manager = TieringOffloadingManager(primary, [tier], event_driven_eic_loads=True)
        expired = threading.Event()
        # This test submits directly to the tier so it owns the completions.
        results = []

        def consume():
            results.extend(tier.get_finished_jobs())
            if any(r.job_id == 1 for r in results):
                expired.set()

        try:
            with manager.lock:
                monkeypatch.setattr(manager, "poll_tiers", consume)
                tier.submit_load(job(0, "f", [0]))
                assert storage.read_started("f")
                tier.submit_load(job(1, "s", [1]))
            assert expired.wait(2)
            assert len(results) == 1 and not results[0].success
            assert storage.started == [ord("f")]
        finally:
            manager._stop_tier_poll_thread()


def test_queue_late_worker_with_borrowed_lane(monkeypatch):
    with configured_tier(
        monkeypatch, read_lanes=2, max_pending_read_jobs=1, read_queue_wait_ms=50
    ) as (tier, storage, host):
        borrowed = [tier._read_lanes.get_nowait() for _ in range(2)]
        try:
            tier.submit_load(job(0, "f", [0]))
            tier._pending[0][1].result(timeout=2)
            (result,) = tier.get_finished_jobs()
            assert not result.success and not storage.started and not host.any()
        finally:
            for lane in borrowed:
                tier._read_lanes.put(lane)


def test_later_read_with_earlier_deadline_expires_first(monkeypatch):
    from vllm.v1.kv_offload.tiering.l3 import L3Request

    with configured_tier(
        monkeypatch,
        read_lanes=1,
        max_pending_read_jobs=2,
        read_queue_wait_ms=5000,
        read_timeout_ms=10000,
    ) as (tier, storage, host):
        tier.submit_load(job(0, "f", [0]))
        assert storage.read_started("f")
        tier.submit_load(job(1, "s", [1]))
        second = job(2, "p", [2])
        state = L3Request([11], 1024)
        second.req_context.set_state(state)
        second.req_context.set_offload_key_position(second.keys[0], 64)
        tier._l3_pub = MagicMock()
        tier._read_deadlines["p"] = time.monotonic() + 1
        tier.submit_load(second)
        assert list(tier._waiting_reads) == [1, 2]
        with monkeypatch.context() as patch:
            now = time.monotonic() + 1.1
            patch.setattr(time, "monotonic", lambda: now)
            (failed,) = tier.get_finished_jobs()
        assert not failed.success and failed.job_id == 2
        assert state.read_closed and not state.repair_eligible
        assert not tier._l3_pub.send_json.called
        assert list(tier._waiting_reads) == [1] and not host[2].any()
        assert storage.started == [ord("f")]
        storage.release[ord("f")].set()
        tier._pending[0][1].result(timeout=5)
        assert [r.job_id for r in tier.get_finished_jobs()] == [0]
        assert (
            storage.read_started("s")
            and tier._pending[1][2] == tier._read_deadlines["s"]
        )
        storage.release[ord("s")].set()
        tier.drain_jobs()
        assert [r.job_id for r in tier.get_finished_jobs()] == [1]
        assert not tier.has_pending_work()


@pytest.mark.parametrize("lanes,limit", [(4, 8), (4, 16), (8, 8), (8, 16)])
def test_read_queue_does_not_allocate_extra_lanes_or_workers(monkeypatch, lanes, limit):
    with configured_tier(
        monkeypatch,
        read_lanes=lanes,
        max_pending_read_jobs=limit,
        read_queue_wait_ms=5000,
    ) as (tier, storage, _):
        for i in range(lanes):
            tier.submit_load(job(i, "f" + str(i), [i]))
        assert storage.read_started("f", lanes)
        waiting = [job(lanes + i, "s" + str(i), [lanes + i]) for i in range(limit)]
        for w in waiting:
            assert tier.has_read_capacity()
            tier.submit_load(w)
        assert not tier.has_read_capacity()
        assert tier._pending_reads == len(tier._pending) == lanes
        assert len(tier._waiting_reads) == limit
        assert tier._read_lanes.empty() and tier._borrow_read_lane() is None
        for w in waiting:
            w.req_context.request_finished = True
            tier.on_request_finished(w.req_context)
        assert tier.has_read_capacity()
        assert {r.job_id for r in tier.get_finished_jobs() if not r.success} == {
            w.job_id for w in waiting
        }
        assert not tier._waiting_reads
        storage.release[ord("f")].set()
        tier.drain_jobs()
        assert len(list(tier.get_finished_jobs())) == lanes
        assert tier._read_lanes.qsize() == lanes and not tier.has_pending_work()
