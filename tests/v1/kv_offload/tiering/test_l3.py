# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read decisions, durable publication and MockCFS I/O for the L3 sidecar."""

import json
import threading
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import httpx
import numpy as np
import pytest
import zmq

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
from vllm.v1.kv_offload.tiering.fs.mockcfs import MockCFSTierManager
from vllm.v1.kv_offload.tiering.l3 import (
    L3ReadMode,
    L3ReadPolicy,
    L3Request,
    L3State,
)


@contextmanager
def mock_tier(root, **options):
    config = OffloadingConfig(
        groups=(
            OffloadingGroupConfig(512, ("a",), 0),
            OffloadingGroupConfig(512, ("b",), 1),
            OffloadingGroupConfig(512, ("swa",), 2, 1),
        ),
        worker_kv_bytes_per_block=64,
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
        tier = MockCFSTierManager(
            CPUOffloadingSpec(config),
            memoryview(bytearray(512)).cast("B", (8, 64)),
            "mockcfs",
            str(root),
            endpoint,
            64,
            "model",
            "layout",
            "pool",
            n_read_threads=1,
            n_write_threads=1,
            **options,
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
def test_mockcfs_rejects_invalid_options_before_opening_io(tmp_path, options):
    with (
        pytest.raises(ValueError, match="read_mode|tail_probe_min_tokens"),
        mock_tier(tmp_path, **options),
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
def test_mockcfs_lookup_and_load(tmp_path, mode, hint, tail, full):
    calls = []

    def storage(req):
        if req.url.path == "/exists":
            calls.append(json.loads(req.content))
            if len(calls) == 1:
                if tail == "timeout":
                    raise httpx.ReadTimeout("slow")
                if tail == "invalid":
                    return httpx.Response(200, json=[0, 0])
                if tail == "miss":
                    return httpx.Response(200, json=[True, False])
            return httpx.Response(200, json=[True] * len(calls[-1]))
        assert req.method == "GET"
        return httpx.Response(200, content=b"A" * 64)

    with mock_tier(tmp_path, read_mode=mode, tail_probe_min_tokens=2048) as (tier, sub):
        tier.http = httpx.Client(
            transport=httpx.MockTransport(storage), base_url="http://mock"
        )
        policy = tier._l3_client.config.policy
        ctx, state, keys = request_keys(policy, hint)
        io = tier._lookup_manager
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
            return [tier.relative(tier.file_mapper.get_file_name(k)) for k in batch]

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


def test_illegal_callbacks_and_missing_tail_key(tmp_path):
    with mock_tier(tmp_path, read_mode="tail_probe", tail_probe_min_tokens=1024) as (
        tier,
        sub,
    ):
        ctx, s, keys = request_keys(tier._l3_client.config.policy)
        client = tier._l3_client
        with pytest.raises(AssertionError):
            s.on_probe_result(True)
        with pytest.raises(AssertionError):
            s.on_tail_result(True, client)
        assert tier.lookup(keys[0], ctx) is LookupResult.RETRY
        with pytest.raises(AssertionError):
            s.on_probe_result(False)
        with pytest.raises(AssertionError):
            s.on_store_finished(ctx, keys, tier.strides, True, {}, None)
        with pytest.raises(AssertionError):
            s.on_load_finished(
                ctx, keys, JobResult(1, True), tier.strides, False, {}, None
            )
        tier.on_request_finished(ctx)
        # A missing local mapping is not evidence of a missing remote page.
        ctx = ReqContext("incomplete")
        ctx.set_offload_key_position(keys[0], 512)
        ctx.set_offload_key_position(keys[-1], 2048)
        s = L3Request([101, 102], 2048, policy=client.config.policy)
        ctx.set_state(s)
        assert tier.lookup(keys[0], ctx) is LookupResult.RETRY
        assert s.state is L3State.PROBING and not s.repair_eligible
        with pytest.raises(AssertionError):
            s.on_tail_result(False, client)
        s.on_store_finished(ctx, [], tier.strides, False, {}, None)
        assert tier.lookup(keys[0], ctx) is LookupResult.MISS
        with pytest.raises(AssertionError):
            s.on_probe_result(True)
        with pytest.raises(AssertionError):
            s.on_tail_result(False, client)
        assert not sub.poll(10)
        tier.on_request_finished(ctx)


def test_cancel_during_inflight_probe_and_ignore_late_read(tmp_path):
    started = threading.Event()
    proceed = threading.Event()
    done = threading.Event()
    calls = []

    def storage(req):
        calls.append(json.loads(req.content))
        started.set()
        assert proceed.wait(5)
        return httpx.Response(200, json=[False, False])

    with mock_tier(tmp_path, read_mode="tail_probe", tail_probe_min_tokens=2048) as (
        tier,
        sub,
    ):
        tier.http = httpx.Client(
            transport=httpx.MockTransport(storage), base_url="http://mock"
        )
        tier._lookup_manager.notify_on_completion(done)
        ctx, s, keys = request_keys(tier._l3_client.config.policy)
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
        assert s.state is L3State.PROBING
        s.on_load_finished(
            ctx, keys, JobResult(1, False), tier.strides, True, {}, tier._publish
        )
        assert s.failed_at is None and not sub.poll(10)


@pytest.mark.parametrize("present", [True, False])
@pytest.mark.parametrize("gap_index", [0, 4])
def test_prune_once_per_checkpoint_after_tail_verdict(tmp_path, present, gap_index):
    with mock_tier(tmp_path, read_mode="tail_probe", tail_probe_min_tokens=2048) as (
        tier,
        sub,
    ):
        ctx, s, keys = request_keys(tier._l3_client.config.policy)
        if present:
            for key in keys[-2:]:
                path = Path(tier.file_mapper.get_file_name(key))
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"A" * 64)
        ready = threading.Event()
        tier._lookup_manager.notify_on_completion(ready)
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
        with pytest.raises(AssertionError):
            s.on_tail_result(False, tier._l3_client)
        failure = JobResult(8, False, keys[:gap_index])
        s.on_load_finished(ctx, keys, failure, tier.strides, True, {}, tier._publish)
        assert not s.repair_eligible
        if present or gap_index == 0:
            assert sub.poll(1000)
            assert sub.recv_json()["broken_coarse_seq_hash"] == 101 + gap_index // 4
        assert not sub.poll(10)
        tier.on_request_finished(ctx)


@pytest.mark.parametrize("mode", list(L3ReadMode))
def test_decode_never_probes_or_repairs(tmp_path, mode):
    with mock_tier(tmp_path, read_mode=mode.value) as (tier, sub):
        ctx = ReqContext("dec", prompt_tokens=1024)
        state = L3Request([42], 0, decode=True, policy=tier._l3_client.config.policy)
        ctx.set_state(state)
        assert tier.lookup(make_offload_key(b"d", 0), ctx) is LookupResult.MISS
        assert not state.repair_eligible and not state.probes
        state.on_store_finished(ctx, [], tier.strides, True, {}, tier._publish)
        assert state.state is L3State.WRITING and not sub.poll(10)
        tier.on_request_finished(ctx)


@pytest.mark.parametrize("hint", [15360, 16384, 17408])
def test_tail_boundary_uses_hint_not_prompt_end(tmp_path, hint):
    with mock_tier(tmp_path, read_mode="tail_probe") as (tier, sub):
        ctx = ReqContext("long", prompt_tokens=18433)
        state = L3Request(
            list(range(1, 19)), hint, policy=tier._l3_client.config.policy
        )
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
            tier._lookup_manager.notify_on_completion(ready)
            assert tier.lookup(keys[0], ctx) is LookupResult.RETRY
            assert ready.wait(3)
            assert tier.lookup(keys[0], ctx) is LookupResult.RETRY
            assert state.probes == 2
            assert sub.poll(1000)
            assert sub.recv_json()["broken_coarse_seq_hash"] == hint // 1024
            ready.clear()
            tier._lookup_manager.flush()
            assert ready.wait(3)
            assert tier.lookup(keys[0], ctx) is LookupResult.MISS
            assert state.state is L3State.PROBING
        assert not sub.poll(10)
        tier.on_request_finished(ctx)
