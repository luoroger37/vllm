# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read decisions, durable publication and multi-group EIC I/O for the L3 sidecar."""

import threading
from contextlib import contextmanager
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
import zmq

from tests.v1.kv_offload.tiering.eic_stub import Storage, install_sdk
from vllm.v1.kv_offload.base import LookupResult, ReqContext, make_offload_key
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.tiering.base import JobResult, TransferJob
from vllm.v1.kv_offload.tiering.eic import EicTierManager
from vllm.v1.kv_offload.tiering.l3 import (
    L3ReadMode,
    L3ReadPolicy,
    L3Request,
    L3State,
)


@contextmanager
def indexed_tier(
    monkeypatch, read_min_prompt_tokens=0, store_min_prompt_tokens=0, **options
):
    """Exercise independent keys in two full attention groups and one SWA group."""
    storage = Storage(register_primary=False)
    install_sdk(monkeypatch, lambda: storage)
    config = OffloadingConfig(
        groups=(
            OffloadingGroupConfig(512, ("a",), 0),
            OffloadingGroupConfig(512, ("b",), 1),
            OffloadingGroupConfig(512, ("swa",), 2, 1),
        ),
        worker_kv_bytes_per_block=64,
        packed_group_byte_ranges=((0, ((0, 24),)), (1, ((24, 48),)), (2, ((48, 64),))),
        enable_kv_cache_events=False,
        extra_config={"cpu_bytes_to_use": 8192},
        engine_id="test",
        model=OffloadingModelConfig("test", "float16"),
        cache=OffloadingCacheConfig(64, 1),
        parallel=OffloadingParallelConfig(0, 1, 1, 1, 1, 1, 0, 1, None, False),
    )
    endpoint = f"inproc://{uuid4()}"
    with zmq.Context.instance().socket(zmq.SUB) as sub:
        sub.subscribe(b"")
        sub.bind(endpoint)
        tier = EicTierManager(
            CPUOffloadingSpec(config),
            memoryview(bytearray(512)).cast("B", (8, 64)),
            "eic",
            "local",
            "test",
            "",
            "test",
            "0" * 64,
            "1" * 64,
            "",
            "",
            60,
            read_min_prompt_tokens=read_min_prompt_tokens,
            store_min_prompt_tokens=store_min_prompt_tokens,
            l3_events=dict(
                event_endpoint=endpoint,
                index_block_size=64,
                model_id="model",
                layout_key="layout",
                storage_domain="pool",
                **options,
            ),
        )
        try:
            # Drive the bound inproc SUB subscription before the first PUB send.
            assert not sub.poll(0)
            yield tier, sub
        finally:
            tier.shutdown()


def request_keys(policy, hint=2048):
    ctx = ReqContext("p", prompt_tokens=2049)
    state = L3Request([101, 102], hint, policy=policy)
    ctx.set_state(state)
    keys = [
        make_offload_key(i.to_bytes(8, "big"), g) for i in range(1, 5) for g in (0, 1)
    ]
    for i, key in enumerate(keys):
        ctx.set_offload_key_position(key, (i // 2 + 1) * 512)
    ctx.set_offload_key_position(make_offload_key(b"swa", 2), 2048)
    return ctx, state, keys


@pytest.mark.parametrize(
    "options",
    [
        {"read_mode": "tail"},
        {"read_mode": None},
        {"read_mode": True},
        *(
            {"tail_probe_min_tokens": v}
            for v in [True, 0, -1024, 1023, 1.0, "1024", None]
        ),
    ],
)
def test_eic_multigroup_rejects_invalid_options_before_opening_io(monkeypatch, options):
    with (
        pytest.raises(ValueError, match="read_mode|tail_probe_min_tokens"),
        indexed_tier(monkeypatch, **options),
    ):
        pytest.fail("invalid configuration accepted")


def test_defaults():
    policy = L3ReadPolicy.parse({})
    assert policy.mode is L3ReadMode.OPTIMISTIC
    assert policy.tail_probe_min_tokens == 16384


@pytest.mark.parametrize(
    "mode,hint,tail,full",
    [
        ("optimistic", 2048, None, False),
        ("optimistic", 0, None, True),
        ("pessimistic", 2048, None, True),
        ("pessimistic", 0, None, True),
        ("tail_probe", 0, None, True),
        ("tail_probe", 1024, None, False),
        ("tail_probe", 2048, "hit", False),
        ("tail_probe", 2048, "miss", True),
        ("tail_probe", 2048, "timeout", True),
        ("tail_probe", 2048, "invalid", True),
    ],
)
def test_eic_multigroup_lookup_and_load(monkeypatch, mode, hint, tail, full):
    calls = []

    def exists(names, options):
        calls.append(list(names))
        if len(calls) == 1:
            if tail == "timeout":
                raise TimeoutError("slow")
            if tail == "invalid":
                return 0, SimpleNamespace(status_codes=[])
            if tail == "miss":
                return 2, SimpleNamespace(status_codes=[0, 5])
        return 0, SimpleNamespace(status_codes=[0] * len(names))

    with indexed_tier(monkeypatch, read_mode=mode, tail_probe_min_tokens=2048) as (
        tier,
        sub,
    ):
        monkeypatch.setattr(tier._lookup_client.storage, "mexist", exists)
        policy = tier._l3_pub.config.policy
        ctx, state, keys = request_keys(policy, hint)
        tier.submit_store(
            TransferJob(0, keys, np.arange(len(keys)), False, ReqContext("seed"))
        )
        tier.drain_jobs()
        (seed,) = tier.get_finished_jobs()
        assert seed.success
        io = tier._lookup
        ready = threading.Event()
        io.notify_on_completion(ready)
        assert state.state is L3State.INIT
        if tail:
            assert tier.lookup(keys[0], ctx) is LookupResult.RETRY
            assert state.state is L3State.TAIL_PROBING
            assert ready.wait(3)
            ready.clear()
        active = keys[:4] if hint == 1024 else keys
        if full:
            assert all(tier.lookup(key, ctx) is LookupResult.RETRY for key in active)
            assert state.state is L3State.PROBING
            io.flush()
            assert ready.wait(3)
        assert all(tier.lookup(key, ctx) is LookupResult.HIT for key in active)
        assert state.state is L3State.LOADING
        assert state.initial_hint == hint

        def names(batch):
            return [tier._storage_key(k, False) for k in batch]

        expected = [names(keys[-2:])] if tail else []
        if full:
            expected.append(names(active))
        assert calls == expected
        if tail == "miss":
            assert sub.poll(1000)
            prune = sub.recv_json()
            assert prune["type"] == "L3_PRUNE_FROM"
            assert prune["broken_coarse_seq_hash"] == 102
            assert state.failed_at is None
        assert not sub.poll(0)
        tier.submit_load(TransferJob(1, active, np.arange(len(active)), True, ctx))
        tier.drain_jobs()
        (result,) = tier.get_finished_jobs()
        assert result.success
        if not hint:
            assert sub.poll(1000)
            event = sub.recv_json()
            assert event["type"] == "L3_STORED"
            assert event["coarse_seq_hashes"] == [101, 102]
        assert not sub.poll(10)
        tier.on_request_finished(ctx)


@pytest.mark.parametrize("ok", [True, False])
def test_writing_is_terminal_even_after_a_failed_write(ok):
    ctx, s, keys = request_keys(L3ReadPolicy(), 0)
    events = []
    strides = {0: 512, 1: 512}
    s.record_probe([True])
    s.on_load_finished(
        ctx, keys[:4], JobResult(1, True), strides, False, {}, events.append
    )
    assert events.pop()["coarse_seq_hashes"] == [101]
    s.on_store_finished(ctx, keys[4:], strides, ok, {}, events.append)
    assert s.state is L3State.WRITING and not s.repair_eligible
    assert len(events) == int(ok)
    s.on_load_finished(ctx, keys, JobResult(2, True), strides, False, {}, events.append)
    assert len(events) == int(ok)
    s.on_store_finished(ctx, keys[4:], strides, True, {}, events.append)
    assert [e["coarse_seq_hashes"] for e in events] == [[102]]
    assert s.state is L3State.WRITING


def test_illegal_callbacks_and_missing_tail_key(monkeypatch):
    with indexed_tier(
        monkeypatch, read_mode="tail_probe", tail_probe_min_tokens=1024
    ) as (
        tier,
        sub,
    ):
        ctx, s, keys = request_keys(tier._l3_pub.config.policy)
        client = tier._l3_pub
        before = s.invalid_transitions
        s.on_probe_result(True)
        assert s.invalid_transitions == before + 1
        before = s.invalid_transitions
        s.on_tail_result(True, client)
        assert s.invalid_transitions == before + 1
        assert tier.lookup(keys[0], ctx) is LookupResult.RETRY
        before = s.invalid_transitions
        s.on_probe_result(False)
        assert s.invalid_transitions == before + 1
        before = s.invalid_transitions
        s.on_store_finished(ctx, keys, tier._l3_pub.config.strides, True, {}, None)
        assert s.invalid_transitions == before + 1
        before = s.invalid_transitions
        s.on_load_finished(
            ctx, keys, JobResult(1, True), tier._l3_pub.config.strides, False, {}, None
        )
        assert s.invalid_transitions == before + 1
        tier.on_request_finished(ctx)
        # A missing local mapping is not evidence of a missing remote page.
        ctx = ReqContext("incomplete")
        ctx.set_offload_key_position(keys[0], 512)
        ctx.set_offload_key_position(keys[-1], 2048)
        s = L3Request([101, 102], 2048, policy=client.config.policy)
        ctx.set_state(s)
        assert tier.lookup(keys[0], ctx) is LookupResult.RETRY
        assert s.state is L3State.PROBING and not s.repair_eligible
        before = s.invalid_transitions
        s.on_tail_result(False, client)
        assert s.invalid_transitions == before + 1
        s.on_store_finished(ctx, [], tier._l3_pub.config.strides, False, {}, None)
        assert tier.lookup(keys[0], ctx) is LookupResult.MISS
        before = s.invalid_transitions
        s.on_probe_result(True)
        assert s.invalid_transitions == before + 1
        before = s.invalid_transitions
        s.on_tail_result(False, client)
        assert s.invalid_transitions == before + 1
        assert not sub.poll(10)
        tier.on_request_finished(ctx)


def test_cancel_during_inflight_probe_and_ignore_late_read(monkeypatch):
    started = threading.Event()
    proceed = threading.Event()
    done = threading.Event()
    calls = []

    def exists(names, options):
        calls.append(list(names))
        started.set()
        assert proceed.wait(5)
        return 5, SimpleNamespace(status_codes=[5, 5])

    with indexed_tier(
        monkeypatch, read_mode="tail_probe", tail_probe_min_tokens=2048
    ) as (
        tier,
        sub,
    ):
        monkeypatch.setattr(tier._lookup_client.storage, "mexist", exists)
        tier._lookup.notify_on_completion(done)
        ctx, s, keys = request_keys(tier._l3_pub.config.policy)
        try:
            assert tier.lookup(keys[0], ctx) is LookupResult.RETRY
            assert started.wait(3)
            assert all(tier.lookup(k, ctx) is LookupResult.RETRY for k in keys)
            assert s.probes == 2 and len(calls) == 1
            ctx.request_finished = True
            tier.on_request_finished(ctx)
        finally:
            proceed.set()
        assert done.wait(3)
        assert tier.lookup(keys[0], ctx) is LookupResult.MISS
        assert s.state is L3State.READ_CLOSED and not s.repair_eligible
        s.on_load_finished(
            ctx,
            keys,
            JobResult(1, False),
            tier._l3_pub.config.strides,
            True,
            {},
            tier._l3_pub.send_json,
        )
        assert s.failed_at is None and not sub.poll(10)


@pytest.mark.parametrize("present", [True, False])
@pytest.mark.parametrize("gap_index", [0, 4])
def test_prune_once_per_checkpoint_after_tail_verdict(monkeypatch, present, gap_index):
    with indexed_tier(
        monkeypatch, read_mode="tail_probe", tail_probe_min_tokens=2048
    ) as (
        tier,
        sub,
    ):
        ctx, s, keys = request_keys(tier._l3_pub.config.policy)
        if present:
            for key in keys[-2:]:
                tier._lookup_client.storage.pages[tier._storage_key(key, False)] = b"x"
        ready = threading.Event()
        tier._lookup.notify_on_completion(ready)
        assert tier.lookup(keys[0], ctx) is LookupResult.RETRY
        assert ready.wait(3)
        if present:
            assert tier.lookup(keys[0], ctx) is LookupResult.HIT
        else:
            assert tier.lookup(keys[0], ctx) is LookupResult.RETRY
            assert sub.poll(1000)
            assert sub.recv_json()["broken_coarse_seq_hash"] == 102
            # A successful fallback after a miss must not enable read repair.
            s.on_probe_result(True)
        assert s.state is L3State.LOADING
        s.on_tail_result(False, tier._l3_pub)
        assert s.invalid_transitions == 1
        failure = JobResult(8, False, keys[:gap_index])
        s.on_load_finished(
            ctx,
            keys,
            failure,
            tier._l3_pub.config.strides,
            True,
            {},
            tier._l3_pub.send_json,
        )
        assert not s.repair_eligible
        if present or gap_index == 0:
            assert sub.poll(1000)
            assert sub.recv_json()["broken_coarse_seq_hash"] == 101 + gap_index // 4
        assert not sub.poll(10)
        tier.on_request_finished(ctx)


@pytest.mark.parametrize("mode", list(L3ReadMode))
def test_decode_never_probes_or_repairs(monkeypatch, mode):
    with indexed_tier(monkeypatch, read_mode=mode.value) as (tier, sub):
        ctx = ReqContext("dec", prompt_tokens=1024)
        state = L3Request([42], 0, decode=True, policy=tier._l3_pub.config.policy)
        ctx.set_state(state)
        assert tier.lookup(make_offload_key(b"d", 0), ctx) is LookupResult.MISS
        assert not state.repair_eligible and not state.probes
        state.on_store_finished(
            ctx, [], tier._l3_pub.config.strides, True, {}, tier._l3_pub.send_json
        )
        assert state.state is L3State.WRITING and not sub.poll(10)
        tier.on_request_finished(ctx)


@pytest.mark.parametrize("hint", [15360, 16384, 17408])
def test_tail_boundary_uses_hint_not_prompt_end(monkeypatch, hint):
    with indexed_tier(monkeypatch, read_mode="tail_probe") as (tier, sub):
        ctx = ReqContext("long", prompt_tokens=18433)
        state = L3Request(list(range(1, 19)), hint, policy=tier._l3_pub.config.policy)
        ctx.set_state(state)
        keys = []
        for i in range(1, 37):
            for g in (0, 1):
                key = make_offload_key(i.to_bytes(8, "big"), g)
                keys.append(key)
                ctx.set_offload_key_position(key, i * 512)
        if hint < 16384:
            assert tier.lookup(keys[0], ctx) is LookupResult.HIT
            assert state.probes == 0
        else:
            ready = threading.Event()
            tier._lookup.notify_on_completion(ready)
            assert tier.lookup(keys[0], ctx) is LookupResult.RETRY
            assert ready.wait(3)
            assert tier.lookup(keys[0], ctx) is LookupResult.RETRY
            assert state.probes == 2
            assert sub.poll(1000)
            assert sub.recv_json()["broken_coarse_seq_hash"] == hint // 1024
            ready.clear()
            tier._lookup.flush()
            assert ready.wait(3)
            assert tier.lookup(keys[0], ctx) is LookupResult.MISS
            assert state.state is L3State.PROBING
            # The full fallback now confirms an earlier gap at checkpoint 1.
            assert sub.poll(1000) and sub.recv_json()["broken_coarse_seq_hash"] == 1
        assert not sub.poll(10)
        tier.on_request_finished(ctx)


@pytest.mark.parametrize("store_minimum", [0, 2048])
@pytest.mark.parametrize("hint", [0, 1024])
def test_read_and_store_thresholds_are_independent(monkeypatch, store_minimum, hint):
    with indexed_tier(
        monkeypatch, read_min_prompt_tokens=2048, store_min_prompt_tokens=store_minimum
    ) as (tier, sub):
        key = make_offload_key(b"x", 0)
        short = ReqContext("short", prompt_tokens=2047)
        short.set_offload_key_position(key, 512)
        state = L3Request([1], hint)
        short.set_state(state)
        assert tier.lookup(key, short) is LookupResult.MISS
        assert state.state == L3State.INIT and not tier._lookup._req_keys
        assert tier.should_cascade(short) == (store_minimum == 0)
        boundary = ReqContext("boundary", prompt_tokens=2048)
        boundary.set_offload_key_position(key, 512)
        boundary.set_state(L3Request([1, 2], hint))
        expected = LookupResult.HIT if hint else LookupResult.RETRY
        assert tier.lookup(key, boundary) is expected
        assert tier.should_cascade(boundary)
        tier.on_request_finished(boundary)
        tier.on_request_finished(short)
        assert not sub.poll(0)
