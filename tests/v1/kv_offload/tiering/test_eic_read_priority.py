# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import sys
import threading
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


@pytest.fixture
def eic_tier(monkeypatch):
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
    host = np.zeros((12, 64), dtype=np.uint8)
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
        protocol_version="v5",
        read_lanes=4,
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
