# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.kv_offload.base import make_offload_key
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.tiering.eic import EicTierManager, _load_native_crc32c

pytestmark = pytest.mark.skip_global_cleanup


class Storage:
    class Buffers(list):
        def append(self, address, length, registered):
            assert registered
            super().append((address, length))

    def __init__(self, register_primary):
        self.register_primary = register_primary
        self.pages = {}
        self.registration = set()

    def init(self, *args):
        return 0

    def deinit(self):
        assert not self.registration
        return 0

    def register_memory(self, buffers, memory):
        if memory.type == 1 and not self.register_primary:
            return False
        self.registration.update(buffers)
        return True

    def unregister_memory(self, buffers):
        self.registration.difference_update(buffers)

    def mget(self, keys, options, values):
        codes = []
        for key, buffers, value_range in zip(keys, values, options.ranges, strict=True):
            assert options.enable_zcopy and options.atomic_read
            page = self.pages.get(key)
            if page is None:
                codes.append(5)
                continue
            offset = value_range.offset
            assert value_range.length == len(page) == sum(n for _, n in buffers)
            for address, length in buffers:
                ctypes.memmove(address, page[offset : offset + length], length)
                offset += length
            codes.append(0)
        return 2 if 5 in codes else 0, None, SimpleNamespace(status_codes=codes), None

    def mset(self, keys, values, options):
        assert options.ttl_second == 60 and options.atomic_write
        for key, (address, size) in zip(keys, values, strict=True):
            self.pages[key] = ctypes.string_at(address, size)
        return 0, SimpleNamespace(status_codes=[0] * len(keys)), None


@pytest.fixture
def make_tier(monkeypatch):
    crc = pytest.importorskip("google_crc32c")
    if crc.implementation != "c":
        pytest.skip("requires the C implementation")
    storage_instances = []
    tiers = []
    torch_empty = torch.empty
    monkeypatch.setattr(
        torch, "empty", lambda *args, pin_memory=False, **kw: torch_empty(*args, **kw)
    )

    def make(
        world_size=1, register_primary=True, native_crc=True, *, l3_events=None, slots=8
    ):
        def storage():
            client = Storage(register_primary)
            storage_instances.append(client)
            return client

        monkeypatch.setitem(
            sys.modules,
            "eic",
            SimpleNamespace(
                __version__="1.7.3",
                Client=storage,
                InnerClient=storage,
                StringVector=list,
                IOBuffers=Storage.Buffers,
                IOBufferVector=list,
                IGetOption=lambda: SimpleNamespace(ranges=[]),
                ValueRange=SimpleNamespace,
                SetOption=SimpleNamespace,
                GetOption=SimpleNamespace,
                ExistOption=SimpleNamespace,
                InitOption=SimpleNamespace,
                InitAdvancedOption=SimpleNamespace,
                MemoryInfo=SimpleNamespace,
                MemoryType=SimpleNamespace(MEMORY_CUDA=0, MEMORY_DEFAULT=1),
                TransportType=SimpleNamespace(TRANSPORT_RDMA=0),
                LogLevel=int,
                StatusCode=SimpleNamespace(
                    SUCCESS=0, PARTIAL_FAILED=2, KEY_NOT_EXIST=5, FAILED=6
                ),
            ),
        )
        if not native_crc:
            monkeypatch.setattr(
                "vllm.v1.kv_offload.tiering.eic._load_native_crc32c", lambda: None
            )
        elif _load_native_crc32c() is None:
            pytest.skip("C extension lacks the crc32c_extend symbol")
        config = OffloadingConfig(
            groups=(OffloadingGroupConfig(64, ("test",), 8),),
            worker_kv_bytes_per_block=64,
            enable_kv_cache_events=False,
            extra_config={"cpu_bytes_to_use": 8192},
            engine_id="test",
            model=OffloadingModelConfig("test", "float16"),
            cache=OffloadingCacheConfig(64, 1),
            parallel=OffloadingParallelConfig(
                0, world_size, 1, world_size, 1, 1, 0, 1, None, False
            ),
            packed_group_byte_ranges=((8, ((0, 12), (16, 48))),),
            packed_pcp_replicated_groups=(8,),
        )
        host = bytearray([0xA5] * (slots * world_size * 64))
        tier = EicTierManager(
            CPUOffloadingSpec(config),
            memoryview(host).cast("B", shape=(slots, world_size * 64)),
            "eic",
            "mock",
            "test",
            "",
            "local",
            "0" * 64,
            "1" * 64,
            "",
            "",
            60,
            protocol_version="v5",
            canonical_replicated_pages=True,
            atomic_page_publish=True,
            checksum_mode="crc32c",
            zero_copy_pages=True,
            l3_events=l3_events,
        )
        tiers.append(tier)
        return tier, storage_instances[-1], host, crc.value

    yield make

    for tier in tiers:
        tier.shutdown()


@pytest.mark.parametrize(
    "corrupt, missing", [(False, False), (True, False), (False, True)]
)
def test_direct_rdma_reads_original_wire_and_rejects_bad_crc(
    make_tier, corrupt, missing
):
    tier, storage, host, crc = make_tier()
    key = make_offload_key(b"prefix", 8)
    payload = bytes(range(44))
    if not missing:
        storage.pages[tier._page_key(b"prefix")] = payload + (
            crc(payload) ^ corrupt
        ).to_bytes(4)
    result = tier._transfer_direct_page_batch(
        tier._write_lane, [(b"prefix", {8: (key, 2)})], None, load=True
    )
    assert result == (([], 0) if corrupt or missing else ([key], 48))
    if not missing:
        assert host[128:140] == payload[:12]
        assert host[144:176] == payload[12:]
    assert host[140:144] == bytes([0xA5] * 4)
    assert host[:128] == bytes([0xA5] * 128)


@pytest.mark.parametrize("native_crc", [False, True])
def test_staging_writes_preserve_wire_and_ttl(make_tier, native_crc):
    tier, storage, host, crc = make_tier(native_crc=native_crc)
    key = make_offload_key(b"prefix", 8)
    host[:12] = bytes(range(12))
    host[16:48] = bytes(range(12, 44))
    assert tier._transfer_direct_page_batch(
        tier._write_lane, [(b"prefix", {8: (key, 0)})], None, load=False
    ) == ([key], 48)
    payload = bytes(range(44))
    assert storage.pages[tier._page_key(b"prefix")] == payload + crc(payload).to_bytes(
        4
    )


@pytest.mark.parametrize("world_size, registration", [(2, True), (1, False)])
def test_primary_mr_disabled_uses_staging(make_tier, world_size, registration):
    tier, storage, _, _ = make_tier(
        world_size=world_size, register_primary=registration
    )
    assert tier._primary_address is None
    assert tier._crc32c_extend is not None
    assert len(storage.registration) == 1


def test_direct_descriptors_cover_the_primary_region(make_tier):
    tier, _, host, _ = make_tier()
    assert len(tier._primary_span_buffers) == len(host) // tier.block_size_bytes
    assert all(len(slot) == 3 for slot in tier._primary_span_buffers)


@pytest.mark.parametrize(
    "hint,gap,expected",
    [
        (0, None, [("L3_STORED", [101, 102])]),
        (2048, None, []),
        (1024, None, []),  # probing beyond a positive hint must not trigger repair
        (0, 17, [("L3_PRUNE_FROM", 102), ("L3_STORED", [101])]),
        (0, 0, [("L3_PRUNE_FROM", 101)]),
        (2048, 0, [("L3_PRUNE_FROM", 101)]),
        (0, "timeout", []),
        (0, "no_probe", []),
    ],
)
def test_eic_read_repair_after_verified_mget(
    make_tier, monkeypatch, hint, gap, expected
):
    from uuid import uuid4

    import numpy as np
    import zmq

    from vllm.v1.kv_offload.base import LookupResult, ReqContext
    from vllm.v1.kv_offload.tiering.base import TransferJob
    from vllm.v1.kv_offload.tiering.l3 import L3Request

    endpoint = f"inproc://{uuid4()}"
    domain = dict(model_id="m", layout_key="layout", storage_domain="pool")
    with zmq.Context.instance().socket(zmq.SUB) as sub:
        sub.subscribe(b"")
        sub.bind(endpoint)
        tier, storage, host, crc = make_tier(
            slots=32,
            l3_events=dict(**domain, index_block_size=64, event_endpoint=endpoint),
        )
        ctx = ReqContext("test", prompt_tokens=2049)
        state = L3Request([101, 102], hint)
        ctx.set_state(state)
        keys = []
        payload = bytes(range(44))
        for i in range(32):
            raw = bytes([i])
            key = make_offload_key(raw, 8)
            keys.append(key)
            ctx.set_offload_key_position(key, (i + 1) * 64)
            storage.pages[tier._page_key(raw)] = payload + crc(payload).to_bytes(4)

        def probe(names, option):
            assert all(name in storage.pages for name in names)
            return 0, SimpleNamespace(status_codes=[0] * len(names))

        monkeypatch.setattr(storage, "mexist", probe, raising=False)
        for key in keys[: hint // 64]:
            assert tier.lookup(key, ctx) == LookupResult.HIT
        suffix = keys[hint // 64 :]
        if suffix and gap != "no_probe":
            assert all(tier._lookup.batch_lookup(suffix, ctx))
        assert not sub.poll(0)
        if isinstance(gap, int):
            del storage.pages[tier._page_key(bytes([gap]))]
        if gap == "timeout":

            def timeout(*args):
                raise TimeoutError

            monkeypatch.setattr(storage, "mget", timeout)
        tier.submit_load(TransferJob(7, keys, np.arange(32), True, ctx))
        tier.drain_jobs()
        assert not sub.poll(0)
        (result,) = tier.get_finished_jobs()
        assert result.success == (gap in (None, "no_probe"))
        assert state.probes == (0 if gap == "no_probe" else len(suffix))
        assert state.skipped == hint // 64
        for kind, val in expected:
            assert sub.poll(1000)
            event = sub.recv_json()
            stamp = event.pop("ts_ms")
            assert stamp > 0
            field = (
                "coarse_seq_hashes" if kind == "L3_STORED" else "broken_coarse_seq_hash"
            )
            assert event == dict(domain, type=kind, **{field: val})
        assert not sub.poll(10)


@pytest.mark.parametrize("ok", [False, True])
def test_eic_store_event_waits_for_ack(make_tier, monkeypatch, ok):
    from uuid import uuid4

    import numpy as np
    import zmq

    from vllm.v1.kv_offload.base import ReqContext
    from vllm.v1.kv_offload.tiering.base import TransferJob
    from vllm.v1.kv_offload.tiering.l3 import L3Request

    endpoint = f"inproc://{uuid4()}"
    domain = dict(model_id="m", layout_key="layout", storage_domain="pool")
    with zmq.Context.instance().socket(zmq.SUB) as sub:
        sub.subscribe(b"")
        sub.bind(endpoint)
        tier, storage, _, _ = make_tier(
            slots=16,
            l3_events=dict(**domain, index_block_size=64, event_endpoint=endpoint),
        )
        ctx = ReqContext("ack", prompt_tokens=1025)
        ctx.set_state(L3Request([333], 0))
        keys = [make_offload_key(bytes([i]), 8) for i in range(16)]
        for i, k in enumerate(keys):
            ctx.set_offload_key_position(k, (i + 1) * 64)
        if not ok:

            def timeout(*args):
                raise TimeoutError

            monkeypatch.setattr(storage, "mset", timeout)
        tier.submit_store(TransferJob(1, keys, np.arange(16), False, ctx))
        tier.drain_jobs()
        assert not sub.poll(0)
        (result,) = tier.get_finished_jobs()
        assert result.success == ok
        if ok:
            assert sub.poll(1000)
            event = sub.recv_json()
            assert event["type"] == "L3_STORED" and event["coarse_seq_hashes"] == [333]
        assert not sub.poll(10)


@pytest.mark.parametrize(
    "field,value",
    [
        ("tail_probe_min_tokens", 1),
        ("tail_probe_min_tokens", 0),
        ("tail_probe_min_tokens", True),
        ("read_mode", "unknown"),
        ("read_mode", None),
    ],
)
def test_eic_read_policy_rejects_bad_options(make_tier, field, value):
    config = dict(
        model_id="m",
        layout_key="layout",
        storage_domain="pool",
        event_endpoint="inproc://invalid",
        index_block_size=64,
    )
    config[field] = value
    with pytest.raises(ValueError, match=field):
        make_tier(slots=32, l3_events=config)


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
        ("tail_probe", 2048, "failed", True),
        ("tail_probe", 2048, "invalid", True),
    ],
)
def test_eic_read_policy(make_tier, monkeypatch, mode, hint, tail, full):
    import threading
    from uuid import uuid4

    import numpy as np
    import zmq

    from vllm.v1.kv_offload.base import LookupResult, ReqContext
    from vllm.v1.kv_offload.tiering.base import TransferJob
    from vllm.v1.kv_offload.tiering.l3 import L3Request, L3State

    endpoint = f"inproc://{uuid4()}"
    with zmq.Context.instance().socket(zmq.SUB) as sub:
        sub.subscribe(b"")
        sub.bind(endpoint)
        tier, storage, _, crc = make_tier(
            slots=32,
            l3_events=dict(
                model_id="m",
                layout_key="layout",
                storage_domain="pool",
                index_block_size=64,
                event_endpoint=endpoint,
                read_mode=mode,
                tail_probe_min_tokens=2048,
            ),
        )
        assert not sub.poll(0)
        payload = bytes(range(44))
        ctx = ReqContext("p", prompt_tokens=2049)
        state = L3Request([101, 102], hint, policy=tier._l3_pub.config.policy)
        ctx.set_state(state)
        keys = []
        pages = []
        for i in range(32):
            raw = bytes([i])
            keys.append(make_offload_key(raw, 8))
            ctx.set_offload_key_position(keys[-1], (i + 1) * 64)
            pages.append(tier._page_key(raw))
            storage.pages[pages[-1]] = payload + crc(payload).to_bytes(4)
        calls = []

        def probe(names, option):
            calls.append(list(names))
            if len(calls) == 1:
                if tail == "timeout":
                    raise TimeoutError("SDK timed out")
                if tail == "miss":
                    return 5, SimpleNamespace(status_codes=[5])
                if tail == "failed":
                    return 2, SimpleNamespace(status_codes=[6])
                if tail == "invalid":
                    return 0, SimpleNamespace(status_codes=[])
            return 0, SimpleNamespace(status_codes=[0] * len(names))

        monkeypatch.setattr(storage, "mexist", probe, raising=False)
        ready = threading.Event()
        io = tier._lookup
        io.notify_on_completion(ready)
        if tail:
            assert tier.lookup(keys[0], ctx, cached_only=True) is LookupResult.RETRY
            assert state.probes == 0
            assert tier.lookup(keys[0], ctx) is LookupResult.RETRY
            assert state.state is L3State.TAIL_PROBING
            assert ready.wait(3)
            ready.clear()
        active = keys[:16] if hint == 1024 else keys
        if full:
            assert all(tier.lookup(k, ctx) is LookupResult.RETRY for k in active)
            assert state.state is L3State.PROBING
            io.flush()
            assert ready.wait(3)
            io.drain_results()
        assert all(tier.lookup(k, ctx) is LookupResult.HIT for k in active)
        expected = [pages[-1:]] if tail else []
        if full:
            expected.append(pages)
        assert calls == expected
        assert state.state is L3State.LOADING
        assert state.probes == sum(map(len, expected))
        assert state.initial_hint == hint
        if tail == "miss":
            assert sub.poll(1000)
            prune = sub.recv_json()
            assert prune["type"] == "L3_PRUNE_FROM"
            assert prune["broken_coarse_seq_hash"] == 102
        assert not sub.poll(0)
        tier.submit_load(TransferJob(1, active, np.arange(len(active)), True, ctx))
        tier.drain_jobs()
        (result,) = tier.get_finished_jobs()
        assert result.success
        if not hint:
            assert sub.poll(1000)
            stored = sub.recv_json()
            assert stored["type"] == "L3_STORED"
            assert stored["coarse_seq_hashes"] == [101, 102]
        assert not sub.poll(10)
        tier.on_request_finished(ctx)


def test_expired_eic_request_does_not_consume_late_tail_miss(make_tier, monkeypatch):
    import threading
    from uuid import uuid4

    import zmq

    from vllm.v1.kv_offload.base import LookupResult, ReqContext
    from vllm.v1.kv_offload.tiering.l3 import L3Request, L3State

    endpoint = f"inproc://{uuid4()}"
    with zmq.Context.instance().socket(zmq.SUB) as sub:
        sub.subscribe(b"")
        sub.bind(endpoint)
        tier, storage, _, _ = make_tier(
            slots=32,
            l3_events=dict(
                model_id="m",
                layout_key="layout",
                storage_domain="pool",
                event_endpoint=endpoint,
                index_block_size=64,
                read_mode="tail_probe",
                tail_probe_min_tokens=1024,
            ),
        )
        assert not sub.poll(0)
        ctx = ReqContext("expired", prompt_tokens=2049)
        state = L3Request([100, 101], 2048, policy=tier._l3_pub.config.policy)
        ctx.set_state(state)
        key = make_offload_key(b"t", 8)
        ctx.set_offload_key_position(key, 2048)
        monkeypatch.setattr(
            storage,
            "mexist",
            lambda names, option: (5, SimpleNamespace(status_codes=[5])),
            raising=False,
        )
        done = threading.Event()
        tier._lookup.notify_on_completion(done)
        assert tier.lookup(key, ctx) is LookupResult.RETRY
        assert done.wait(3)
        # Expire the whole request before the scheduler consumes the result.
        tier._read_timeout_ms = 1000
        tier._read_deadlines[ctx.req_id] = 0.0
        assert tier.lookup(key, ctx) is LookupResult.MISS
        assert state.state is L3State.PROBING
        assert not sub.poll(10)
        tier.on_request_finished(ctx)
