# SPDX-License-Identifier: Apache-2.0
"""Contracts for serialized lookup, lossless ACKs and bounded L3 sampling."""

import threading
from types import SimpleNamespace
from uuid import uuid4

import msgspec
import numpy as np
import pytest
import zmq

from tests.v1.kv_offload.tiering import test_eic_primary_rdma as rdma
from tests.v1.kv_offload.tiering.test_l3 import indexed_tier, request_keys
from vllm.v1.kv_offload.base import LookupResult, ReqContext, make_offload_key
from vllm.v1.kv_offload.tiering.async_lookup import LookupVerdict
from vllm.v1.kv_offload.tiering.base import JobResult, TransferJob
from vllm.v1.kv_offload.tiering.l3 import (
    AdaptiveConfig,
    BreakerState,
    L3Controller,
    L3ReadMode,
    L3ReadPolicy,
    L3Request,
    L3State,
    prune_event,
    stored_event,
)

make_tier = rdma.make_tier


def config(**options):
    return dict(
        model_id="m",
        layout_key="layout",
        storage_domain="s",
        index_block_size=64,
        event_endpoint=f"inproc://{uuid4()}",
        **options,
    )


@pytest.mark.parametrize("mode", list(L3ReadMode))
def test_short_positive_never_schedules_probe(monkeypatch, mode):
    with indexed_tier(
        monkeypatch,
        read_mode=mode,
        read_min_prompt_tokens=2050,
        tail_probe_min_tokens=1024,
    ) as (tier, sub):
        ctx, s, keys = request_keys(tier._l3_pub.config.policy)
        assert tier.lookup(keys[0], ctx) is LookupResult.MISS
        assert s.state is L3State.INIT and s.skipped == s.probes == 0
        assert not tier._lookup._req_keys and not sub.poll(0)


@pytest.mark.parametrize(
    "opts",
    [
        {"tail_probe_points": 0},
        {"tail_probe_points": 4},
        {"tail_probe_points": True},
        {"tail_probe_points": 2.0},
        {"prune_capacity": 0},
        {"prune_capacity": 65537},
        {"prune_capacity": True},
        {"adaptive": "yes"},
        {"adaptive": {"other": 1}},
        {"adaptive": {"window": 0}},
        {"adaptive": {"short_rate": 1.1}},
        {"adaptive": {"recovery_rate": 0.25}},
        {"adaptive": {"error_limit": False}},
        {"adaptive": {"cooldown_s": float("nan")}},
    ],
)
def test_config_boundary(monkeypatch, opts):
    with pytest.raises(ValueError), indexed_tier(monkeypatch, **opts):
        pytest.fail("accepted invalid option")


@pytest.mark.parametrize("close_first", [True, False])
def test_probe_accounted_only_by_owner(monkeypatch, close_first):
    with indexed_tier(monkeypatch) as (tier, _):
        ctx, s, keys = request_keys(tier._l3_pub.config.policy, 0)
        io = tier._lookup
        entered, release, done = (threading.Event() for _ in range(3))
        owner = threading.get_ident()

        def wait_in_worker(batch, context):
            assert threading.get_ident() != owner
            entered.set()
            assert release.wait(3)
            return (LookupVerdict.HIT,) * len(batch)

        monkeypatch.setattr(io, "batch_lookup", wait_in_worker)
        io.notify_on_completion(done)
        for key in keys:
            assert tier.lookup(key, ctx) is LookupResult.RETRY
        io.flush()
        assert entered.wait(3)
        if close_first:
            tier.on_request_finished(ctx)
        release.set()
        assert done.wait(3)
        assert s.probes == 0 and not s.probe_hit
        io.drain_results()
        assert not s.probe_hit and s.probes == (0 if close_first else len(keys))
        if not close_first:
            assert tier.lookup(keys[0], ctx) is LookupResult.HIT
            assert s.probe_hit
            tier.on_request_finished(ctx)
        assert s.state is L3State.READ_CLOSED
        assert not io._lookup_state and not io._req_keys


@pytest.mark.parametrize("finished", [True, False])
def test_late_load_cannot_repair_but_final_ack_survives(monkeypatch, finished):
    with indexed_tier(monkeypatch) as (tier, sub):
        cfg = tier._l3_pub.config
        ctx, s, keys = request_keys(cfg.policy, 0)
        s.state = L3State.LOADING
        s.probe_hit = True
        if finished:
            ctx.request_finished = True
            tier.on_request_finished(ctx)
        else:
            s.close_reads(error=True)
        assert not s.repair_eligible and s.state is L3State.READ_CLOSED
        assert tier.lookup(keys[0], ctx) is LookupResult.MISS
        tier.submit_load(TransferJob(1, keys, np.arange(8), True, ctx))
        assert not list(tier.get_finished_jobs())[0].success
        s.on_load_finished(
            ctx,
            keys,
            JobResult(2, True),
            cfg.strides,
            False,
            cfg.domain,
            tier._l3_pub.send_json,
        )
        assert not s.confirmed and not sub.poll(0)
        assert not s.on_probe_result(True) and s.invalid_transitions == 1
        for i in range(2):
            delta = s.on_store_finished(
                ctx, keys, cfg.strides, True, cfg.domain, tier._l3_pub.send_json
            )
            assert delta == ([] if i else s.samples)
        assert s.state is L3State.WRITING and sub.poll(1000)
        assert sub.recv_json()["coarse_seq_hashes"] == [101, 102]
        assert not sub.poll(5)


def test_ack_after_recomputing_gap():
    ctx, s, keys = request_keys(L3ReadPolicy())
    s.truncate(512)
    assert s.stored(ctx, keys, {0: 512, 1: 512}) == [101, 102]


@pytest.mark.parametrize("verdict", list(LookupVerdict))
def test_probe_inside_advertised_prefix_only(monkeypatch, verdict):
    with indexed_tier(monkeypatch, read_mode="pessimistic") as (tier, sub):
        client = tier._l3_pub
        ctx, s, keys = request_keys(client.config.policy, 1024)
        s.state = L3State.PROBING
        s.on_probe_result(verdict, ctx, keys[-1], client)
        assert not sub.poll(0)
        for key in keys[:4]:
            s.on_probe_result(verdict, ctx, key, client)
        if verdict == LookupVerdict.CONFIRMED_MISS:
            assert sub.poll(1000) and sub.recv_json()["broken_coarse_seq_hash"] == 101
        assert not sub.poll(5) and not s.repair_eligible


@pytest.mark.parametrize("points,ends", [(1, [24]), (2, [8, 24]), (3, [8, 16, 24])])
def test_one_eic_call_earliest_gap(make_tier, monkeypatch, points, ends):
    opts = config(read_mode="tail_probe", tail_probe_points=points)
    with zmq.Context.instance().socket(zmq.SUB) as sub:
        sub.subscribe(b"")
        sub.bind(opts["event_endpoint"])
        tier, storage, _, _ = make_tier(slots=32, l3_events=opts)
        assert not sub.poll(0)
        tier._lookup_batch_keys = 1
        ctx = ReqContext("p", prompt_tokens=24577)
        s = L3Request(list(range(1, 25)), 24576, policy=tier._l3_pub.config.policy)
        ctx.set_state(s)
        for i in range(1, 25):
            ctx.set_offload_key_position(make_offload_key(bytes([i]), 8), i * 1024)
        calls = []

        def miss(names, option):
            calls.append(list(names))
            return 5, SimpleNamespace(status_codes=[5] * len(names))

        monkeypatch.setattr(storage, "mexist", miss, raising=False)
        event = threading.Event()
        tier._lookup.notify_on_completion(event)
        key = make_offload_key(b"\x01", 8)
        assert tier.lookup(key, ctx) is LookupResult.RETRY and event.wait(3)
        assert tier.lookup(key, ctx) is LookupResult.RETRY
        assert calls == [[tier._page_key(bytes([i])) for i in ends]]
        assert sub.poll(1000) and sub.recv_json()["broken_coarse_seq_hash"] == ends[0]
        assert not sub.poll(5) and not s.repair_eligible
        tier.on_request_finished(ctx)


def test_multigroup_probe_order(monkeypatch):
    with indexed_tier(
        monkeypatch,
        read_mode="tail_probe",
        tail_probe_min_tokens=1024,
        tail_probe_points=3,
    ) as (tier, sub):
        ctx, s, keys = request_keys(tier._l3_pub.config.policy)
        probes = []

        def check(ks, ctx):
            probes.append(ks)
            return [True, False, False, False]

        io = tier._lookup
        monkeypatch.setattr(io, "check_tail", check)
        done = threading.Event()
        io.notify_on_completion(done)
        assert tier.lookup(keys[0], ctx) is LookupResult.RETRY and done.wait(3)
        assert tier.lookup(keys[0], ctx) is LookupResult.RETRY
        assert probes == [keys[2:4] + keys[6:]]
        assert sub.poll(1000) and sub.recv_json()["broken_coarse_seq_hash"] == 101
        assert not sub.poll(5)
        tier.on_request_finished(ctx)


@pytest.mark.parametrize(
    "status,codes", [(0, [True]), (0, [5.0]), (2, [6]), (0, []), (6, [5])]
)
def test_eic_error_is_not_an_eviction(make_tier, status, codes):
    tier, *_ = make_tier(l3_events=config())
    with pytest.raises(RuntimeError):
        tier._outcomes(status, SimpleNamespace(status_codes=codes), 1, missing_ok=True)


def test_corrupt_crc_does_not_advertise_missing_key(make_tier):
    tier, storage, _, crc = make_tier(l3_events=config())
    key = make_offload_key(b"prefix", 8)
    payload = bytes(range(44))
    storage.pages[tier._page_key(b"prefix")] = payload + (crc(payload) ^ 1).to_bytes(4)
    with pytest.raises(OSError, match="CRC32C"):
        tier._transfer_direct_page_batch(
            tier._write_lane, [(b"prefix", {8: (key, 2)})], None, load=True
        )


def test_worker_single_half_open_and_old_epoch(monkeypatch):
    clock = 10.0
    monkeypatch.setattr(
        "vllm.v1.kv_offload.tiering.l3.time", SimpleNamespace(monotonic=lambda: clock)
    )
    c = L3Controller(AdaptiveConfig(window=2, error_limit=1, cooldown_s=1))
    assert L3ReadPolicy.parse({}).adaptive is None
    for short in (True, False):
        c.complete(0, error=False, short=short, observed=True)
    assert c.admit() == L3ReadMode.TAIL_PROBE
    c.complete(c.epoch, error=True, short=False, observed=True)
    assert c.admit() is None
    clock += 1
    assert c.admit() == L3ReadMode.PESSIMISTIC and c.admit() is None
    c.complete(0, error=False, short=False, observed=True)
    assert c.counters["stale"] == 1 and c.state is BreakerState.HALF_OPEN
    c.complete(c.epoch, error=False, short=False, observed=False)
    assert c.state is BreakerState.CIRCUIT_OPEN
    clock += 1
    assert c.admit() == L3ReadMode.PESSIMISTIC
    c.complete(c.epoch, error=False, short=False, observed=True)
    for _ in range(2):
        c.complete(c.epoch, error=False, short=False, observed=True)
    assert c.admit() == L3ReadMode.OPTIMISTIC


def test_dedup_bounded_not_sliding(monkeypatch):
    with indexed_tier(monkeypatch, prune_capacity=2) as (tier, sub):
        client = tier._l3_pub
        t = 10.0
        monkeypatch.setattr(
            "vllm.v1.kv_offload.tiering.l3.time",
            SimpleNamespace(monotonic=lambda: t, time_ns=lambda: int(t * 1e9)),
        )
        event = prune_event(client.config.domain, 1)
        client.send_json(event)
        t += 0.75
        client.send_json(event)
        t += 0.25
        client.send_json(event)
        for key in [2, 3, 1]:
            client.send_json(prune_event(client.config.domain, key))
        assert client.counters == dict(suppressed=1, pruned=5, evicted=2)
        assert len(client._prunes) == 2
        assert [
            sub.recv_json()["broken_coarse_seq_hash"]
            for _ in range(5)
            if sub.poll(1000)
        ] == [1, 1, 2, 3, 1]


def test_eic_replay_includes_only_published_events(make_tier):
    opts = config(replay_endpoint=f"inproc://{uuid4()}", replay_steps=8)
    tier, *_ = make_tier(l3_events=opts)
    client = tier._l3_pub
    cfg = client.publisher.get_publisher_config()
    with (
        zmq.Context.instance().socket(zmq.SUB) as sub,
        zmq.Context.instance().socket(zmq.DEALER) as peer,
    ):
        sub.subscribe(b"l3/")
        sub.connect(cfg.endpoint)
        peer.connect(cfg.replay_endpoint)
        events = [
            stored_event(client.config.domain, [101]),
            prune_event(client.config.domain, 101),
        ]
        for event in [*events, events[1]]:
            client.send_json(event)
        live = []
        for i, event in enumerate(events):
            assert sub.poll(3000)
            frame = sub.recv_multipart()
            assert frame[1] == i.to_bytes(8, "big")
            assert msgspec.msgpack.decode(frame[2])[1] == [event]
            live.append(frame)
        assert not sub.poll(10)
        peer.send_multipart([b"", bytes(8)])
        for frame in live:
            assert peer.poll(3000) and peer.recv_multipart() == [b"", *frame]
        assert peer.poll(3000) and peer.recv_multipart() == [b"", b"", b"\xff" * 8, b""]


@pytest.mark.parametrize("closed", [False, True])
def test_real_store_ack_after_read_closure(monkeypatch, closed):
    with indexed_tier(monkeypatch) as (tier, sub):
        ctx, s, keys = request_keys(tier._l3_pub.config.policy, 0)
        tier.submit_store(TransferJob(7, keys, np.arange(len(keys)), False, ctx))
        if closed:
            ctx.request_finished = True
            tier.on_request_finished(ctx)
        tier.drain_jobs()
        ack = list(tier.get_finished_jobs())
        assert len(ack) == 1 and ack[0].success
        assert set(tier._write_lane.client.storage.pages) == {
            tier._storage_key(k, False) for k in keys
        }
        assert sub.poll(1000) and sub.recv_json()["coarse_seq_hashes"] == s.samples
        assert s.state is L3State.WRITING and not s.repair_eligible
        assert not sub.poll(5)


@pytest.mark.parametrize("failure", [PermissionError, TimeoutError, OSError])
def test_eic_exceptions_never_prune(monkeypatch, failure):
    with indexed_tier(monkeypatch, read_mode="pessimistic") as (tier, sub):
        ctx, s, keys = request_keys(tier._l3_pub.config.policy)
        mgr = tier._lookup
        ready = threading.Event()
        mgr.notify_on_completion(ready)

        def unavailable(*args):
            raise failure("unavailable")

        monkeypatch.setattr(tier._lookup_client.storage, "mexist", unavailable)
        assert tier.lookup(keys[0], ctx) == LookupResult.RETRY
        mgr.flush()
        assert ready.wait(3)
        assert tier.lookup(keys[0], ctx) == LookupResult.MISS
        assert mgr.cached_verdict(keys[0]) == LookupVerdict.ERROR
        assert not sub.poll(10)
        tier.on_request_finished(ctx)
