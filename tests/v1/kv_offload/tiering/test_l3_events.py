# SPDX-License-Identifier: Apache-2.0
"""Request-local invariants, independent of the storage transport."""

import pytest

from vllm.v1.kv_offload.base import ReqContext, make_offload_key
from vllm.v1.kv_offload.tiering.l3 import L3Request


def test_store_waits_for_durable_prefix_in_every_group():
    state = L3Request([101, 102], 0)
    ctx = ReqContext("request")
    keys = [make_offload_key(bytes([i]), group) for group in (0, 1) for i in range(4)]
    for i, key in enumerate(keys):
        ctx.set_offload_key_position(key, (i % 4 + 1) * 512)
    strides = {0: 512, 1: 512}
    assert not state.stored(ctx, keys[1:], strides)
    assert state.stored(ctx, keys[:1], strides) == [101, 102]
    assert not state.stored(ctx, keys, strides)


def test_prune_once_and_never_readvertise_the_broken_suffix():
    state = L3Request(list(range(1, 65)), 65536)
    assert state.truncate(24640) == 25
    assert state.hint == 24576
    assert state.truncate(25600) is None
    assert state.failed_at == 24640
    ctx = ReqContext("request")
    key = make_offload_key(b"x", 0)
    ctx.set_offload_key_position(key, 65536)
    assert state.stored(ctx, [key], {0: 65536}) == list(range(1, 25))


def test_append_only_publishes_newly_durable_samples():
    state = L3Request([101, 102], 1024)
    ctx = ReqContext("request")
    prefix, suffix = (make_offload_key(bytes([i]), 0) for i in range(2))
    ctx.set_offload_key_position(prefix, 1024)
    ctx.set_offload_key_position(suffix, 2048)
    state.stored(ctx, [prefix], {0: 1024})
    assert state.stored(ctx, [suffix], {0: 1024}) == [102]


def test_failed_stage_never_acknowledges_store():
    from types import SimpleNamespace
    from unittest.mock import Mock

    import pytest

    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingWorkerMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
        OffloadingConnectorWorker,
    )

    worker = OffloadingConnectorWorker.__new__(OffloadingConnectorWorker)
    worker.worker = Mock()
    worker.worker.get_finished.return_value = [
        SimpleNamespace(job_id=17, success=False)
    ]
    worker._connector_worker_meta = OffloadingWorkerMetadata()
    with pytest.raises(RuntimeError, match="job 17 failed"):
        worker.get_finished(set())
    assert worker.build_connector_worker_meta() is None


def test_two_zmq_subscribers_and_replay_see_the_same_dp_batch():
    from contextlib import ExitStack
    from uuid import uuid4

    import msgspec
    import zmq

    from vllm.distributed.kv_events import ZmqEventPublisher
    from vllm.v1.kv_offload.tiering.l3 import L3EventClient

    base = f"inproc://{uuid4()}"
    ctx = zmq.Context.instance()
    with ExitStack() as stack:
        pub = ZmqEventPublisher(
            data_parallel_rank=3,
            endpoint=base,
            replay_endpoint=base + "-replay",
            topic="l3",
        )
        stack.callback(pub.shutdown)
        cfg = pub.get_publisher_config()
        subscribers = [stack.enter_context(ctx.socket(zmq.SUB)) for _ in range(2)]
        for sub in subscribers:
            sub.setsockopt(zmq.SUBSCRIBE, b"l3")
            sub.setsockopt(zmq.RCVTIMEO, 3000)
            sub.connect(cfg.endpoint)
        data = dict(model_id="m", layout_key="layout", storage_domain="pool")
        events = [
            dict(data, type="L3_STORED", ts_ms=2**42, coarse_seq_hashes=[2**64 - 1]),
            dict(
                data,
                type="L3_PRUNE_FROM",
                ts_ms=2**42 + 1,
                broken_coarse_seq_hash=2**64 - 1,
            ),
        ]
        live = []
        for i, event in enumerate(events):
            L3EventClient.publish(pub, event)
            record = subscribers[0].recv_multipart()
            assert record == subscribers[1].recv_multipart()
            assert record[:2] == [b"l3", i.to_bytes(8, "big")]
            assert msgspec.msgpack.decode(record[2])[1:] == [[event], 3]
            live.append(record)
        peer = stack.enter_context(ctx.socket(zmq.DEALER))
        peer.setsockopt(zmq.RCVTIMEO, 3000)
        assert cfg.replay_endpoint
        peer.connect(cfg.replay_endpoint)
        peer.send_multipart([b"", bytes(8)])
        for record in live:
            assert peer.recv_multipart() == [b"", *record]
        assert peer.recv_multipart() == [b"", b"", b"\xff" * 8, b""]


def test_decode_only_advertises_complete_committed_extension():
    from vllm.v1.kv_offload.tiering.l3 import sequence_samples

    ids = list(range(6144))
    l3 = L3Request(sequence_samples(ids, 64), 0, decode=True)
    ctx = ReqContext("decode", prompt_tokens=4096)
    keys = [make_offload_key(bytes([idx]), g) for g in (0, 1) for idx in range(6)]
    for i, key in enumerate(keys):
        ctx.set_offload_key_position(key, (i % 6 + 1) * 1024)
    strides = {0: 1024, 1: 1024}
    # D's suffix can finish first. Group 1 still lacks its last prompt page.
    assert not l3.stored(ctx, keys[4:6] + keys[10:], strides)
    assert not l3.stored(ctx, keys[:4] + keys[6:9], strides)
    assert l3.confirmed == {0: 6144, 1: 3072}
    assert l3.stored(ctx, [keys[9]], strides) == l3.samples[4:]
    assert not l3.stored(ctx, keys, strides)


def test_scheduler_group_is_not_a_transport_kwarg(monkeypatch):
    from vllm.config.kv_events import KVEventsConfig
    from vllm.distributed.kv_events import EventPublisherFactory

    def create(**kwargs):
        return kwargs

    monkeypatch.setitem(EventPublisherFactory._registry, "zmq", create)
    cfg = KVEventsConfig(enable_kv_cache_events=True, routing_gpu_group=8)
    result = EventPublisherFactory.create(cfg, 3)
    assert result["data_parallel_rank"] == 3
    assert "routing_gpu_group" not in result
    assert cfg.routing_gpu_group == 8


@pytest.mark.parametrize(
    "hint,kept,expected",
    [
        (0, 4, [("L3_STORED", [101, 102])]),
        (2048, 4, []),
        (1024, 4, []),
        (0, 3, [("L3_PRUNE_FROM", 102), ("L3_STORED", [101])]),
        (2048, 1, [("L3_PRUNE_FROM", 101)]),
        (0, 0, [("L3_PRUNE_FROM", 101)]),
    ],
)
def test_read_repair(hint, kept, expected):
    from vllm.v1.kv_offload.tiering.base import JobResult

    ctx = ReqContext("read")
    l3 = L3Request([101, 102], hint)
    ctx.set_state(l3)
    keys = [make_offload_key(bytes([i]), 0) for i in range(4)]
    for i, key in enumerate(keys):
        ctx.set_offload_key_position(key, (i + 1) * 512)
    if hint < 2048:
        l3.record_probe([True] * (4 - hint // 512))
    result = JobResult(7, kept == 4, keys[:kept] if kept < 4 else None)
    published = []
    l3.on_load_finished(ctx, keys, result, {0: 512}, kept < 4, {}, published.append)
    assert [
        (
            event["type"],
            event.get("coarse_seq_hashes", event.get("broken_coarse_seq_hash")),
        )
        for event in published
    ] == expected
    if kept == 4:
        l3.on_load_finished(ctx, keys, result, {0: 512}, False, {}, published.append)
        assert len(published) == len(expected)


def test_fallback_proof_needs_a_positive_probe_and_all_groups():
    from vllm.v1.kv_offload.tiering.base import JobResult

    ctx = ReqContext("groups")
    keys = [make_offload_key(b"h", i) for i in (0, 1)]
    for k in keys:
        ctx.set_offload_key_position(k, 1024)
    strides = {0: 1024, 1: 1024}
    success = JobResult(1, True)
    events = []
    for hits in ([False, False], [True, True]):
        state = L3Request([17], 0)
        state.record_probe(hits)
        state.on_load_finished(
            ctx, keys[1:], success, strides, False, {}, events.append
        )
        assert not events
        state.on_load_finished(
            ctx, keys[:1], success, strides, False, {}, events.append
        )
        assert len(events) == int(all(hits))
    assert events.pop()["coarse_seq_hashes"] == [17]
    # An acknowledged write cannot be mistaken for mget proof.
    state = L3Request([17], 0)
    state.record_probe([True, True])
    assert not state.stored(ctx, keys[:1], strides)
    state.on_load_finished(ctx, keys[1:], success, strides, False, {}, events.append)
    assert not events


def test_repair_ignores_successful_suffix_beyond_a_gap():
    from vllm.v1.kv_offload.tiering.base import JobResult

    ctx = ReqContext("holes")
    state = L3Request([17, 18, 19], 0)
    state.record_probe([True] * 3)
    keys = [make_offload_key(bytes([i]), 0) for i in range(3)]
    for i, k in enumerate(keys):
        ctx.set_offload_key_position(k, 1024 * (i + 1))
    events = []
    result = JobResult(1, False, [keys[0], keys[2]])
    state.on_load_finished(ctx, keys, result, {0: 1024}, True, {}, events.append)
    prune, repair = events
    assert prune["broken_coarse_seq_hash"] == 18
    assert repair["coarse_seq_hashes"] == [17]
    state.on_load_finished(
        ctx, keys, JobResult(2, True), {0: 1024}, False, {}, events.append
    )
    assert len(events) == 2
