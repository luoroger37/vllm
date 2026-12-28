# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.connector import (
    MooncakeStoreConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.coordinator import (
    ExternalCachedBlockPool,
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data import (
    ChunkedTokenDatabase,
    Dsv41MLALayout,
    KeyMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker import (
    KVCacheStoreRecvingThread,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    _DSV41_SM90_64_PAYLOAD_RANGES,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
)
from vllm.v1.request import RequestStatus

from .test_mooncake_store_worker import (
    _make_load_req,
    _make_store_sending_thread,
    _run_store_req,
)
from .test_output_aggregator import DummyModelRunnerOutput


def config(*, bounded=True, pcp=8):
    common = dict(num_kv_heads=1, head_size=128, dtype=torch.uint8)
    cache = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["swa"],
                SlidingWindowMLASpec(
                    block_size=32, sliding_window=128, bounded_replay=bounded, **common
                ),
            ),
            KVCacheGroupSpec(["mla"], MLAAttentionSpec(block_size=64, **common)),
            KVCacheGroupSpec(
                ["compressor"],
                CircularBufferSpec(block_size=32, head_size_v=0, **common),
            ),
        ],
    )
    engine = SimpleNamespace(
        cache_config=SimpleNamespace(swa_bounded_replay=bounded),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        model_config=SimpleNamespace(architecture="DeepseekV41ForCausalLM"),
        speculative_config=None,
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={"dsv41_mla_store": True},
            kv_load_failure_policy="recompute",
        ),
    )
    MooncakeStoreConnector._validate_kv_cache_config(engine, cache)
    assert cache.prefix_cacheable_group_ids == (1,)
    coord = MooncakeStoreCoordinator.from_kv_cache_config(cache, engine, 64, 32)
    assert cache.kv_cache_groups[1].kv_cache_spec.block_size == 64
    return coord


def database(rank):
    meta = KeyMetadata("dsv41", 0, rank, 0, 0, cache_prefix="test")
    layout = Dsv41MLALayout(meta, 32)
    return ChunkedTokenDatabase(meta, 2048, hash_block_size=32, store_layout=layout)


def hashes():
    return [i.to_bytes(8, "big") for i in range(192)]


def test_hybrid_pcp8():
    with pytest.raises(ValueError, match="MLA64"):
        config(bounded=False)
    with pytest.raises(ValueError, match="MLA64"):
        config(pcp=2)
    for pcp in (1, 8):
        coord = config(pcp=pcp)
        assert len(coord.kv_cache_groups) == 1 and coord.lcm_block_size == 2048
        h = hashes()
        for n in range(3):
            pool = ExternalCachedBlockPool(
                32, {(0, v) for v in [h[63], h[127], h[191]] if v != h[64 * n + 63]}
            )
            assert coord.find_longest_cache_hit(h, 6144, pool)[1] == 2048 * n


def test_noncontiguous_pages_no_padding_no_swa():
    arena = torch.empty((100, 116928), dtype=torch.uint8)
    views = [arena[:, a:b] for a, b in _DSV41_SM90_64_PAYLOAD_RANGES]
    layout = database(0).store_layout
    layout.register_kv_caches(views[::-1], 100)
    pages = list(range(1, 97))[::-1]
    addrs, sizes, first = layout.prepare_values([(2048, 4096)], pages, [0])
    assert first == [64]
    assert sum(sizes[0]) == 3665920
    assert addrs[0] == [v[p].data_ptr() for p in pages[32:64] for v in views]
    assert sizes[0] == [v.shape[1] for p in pages[32:64] for v in views]
    with pytest.raises(ValueError, match="layout"):
        layout.register_kv_caches([arena], 100)


def test_canonical_keys_once_per_object():
    keys = []
    for rank in range(8):
        db = database(rank)
        layout = db.store_layout
        (prefix,) = layout.lookup_key_prefixes([(0, r, 0, 0) for r in range(8)])
        assert layout.key_for(0, b"a") == prefix + "@61"
        assert "rank" not in prefix and "pcp" not in prefix
        keys.extend(
            layout.key_for(0, h)
            for _, _, h in db.process_tokens(
                6144, hashes(), put_step=8, put_step_rank=rank
            )
        )
    assert keys == [
        database(0).store_layout.key_for(0, hashes()[j]) for j in [63, 127, 191]
    ]


def request_and_db():
    req = _make_load_req("demo", hashes(), token_len=6144)
    req.block_ids = (list(range(1, 97)),)
    db = database(0)
    db.store_layout.register_kv_caches(
        [
            arena[:, a:b]
            for arena in [torch.empty(100, 116928, dtype=torch.uint8)]
            for a, b in _DSV41_SM90_64_PAYLOAD_RANGES
        ],
        100,
    )
    return req, db


SIZE = 3665920


@pytest.mark.parametrize(
    "result,want",
    [
        ([SIZE] * 3, 6144),
        ([SIZE, 5, SIZE], 2048),
        ([SIZE, -900, SIZE], 2048),
        ([SIZE, SIZE, 0], 4096),
        ([SIZE, SIZE - 1, SIZE], 2048),
        ([], 0),
        (None, 0),
        ([SIZE], 2048),
        ([-900, SIZE, SIZE], 0),
        (TimeoutError(), 0),
    ],
)
def test_first_gap(result, want):
    req, db = request_and_db()
    store = MagicMock()
    if isinstance(result, TimeoutError):
        store.batch_get_into_multi_buffers.side_effect = result
    else:
        store.batch_get_into_multi_buffers.return_value = result
    thread = KVCacheStoreRecvingThread(
        store, config(), [db], 2048, 0, threading.Event(), is_hma_required=True
    )
    thread.add_request(req)
    thread._handle_request(thread.request_queue.get())
    assert thread.get_and_clear_finished_requests() == {"demo"}
    assert thread.take_prefixes({"demo"}) == ({"demo": want} if want < 6144 else {})
    assert not thread.get_and_clear_block_ids_with_load_errors()
    assert thread.take_prefixes({"demo"}) == {}


@pytest.mark.parametrize("result", [[], [-900] * 3, TimeoutError()])
def test_save_failure_unpins(result):
    req, db = request_and_db()
    req.can_save = True
    req.load_spec = None
    store = MagicMock()
    store.batch_is_exist.return_value = [0] * 3
    if isinstance(result, TimeoutError):
        store.batch_put_from_multi_buffers.side_effect = result
    else:
        store.batch_put_from_multi_buffers.return_value = result
    thread = _make_store_sending_thread(
        store, coord=config(), token_databases=[db], block_size=2048
    )
    _run_store_req(thread, req)
    store.batch_put_from_multi_buffers.assert_called_once()
    assert thread.take_completed_saves() == {req.store_job_id: 1}
    assert thread._saved_offset.get(req.req_id, 0) == 0


def test_pcp_late_worker_minimum():
    agg = KVOutputAggregator(expected_finished_count=8)
    for i in range(8):
        recv = DummyModelRunnerOutput(finished_recving={"r"})
        if i in (0, 6):
            recv.kv_connector_output.failed_recving = {"r"}
            recv.kv_connector_output.verified_prefix_tokens = {
                "r": 4096 if i == 0 else 2048
            }
        out = agg.aggregate([recv]).kv_connector_output
        if i < 7:
            assert not out.finished_recving and not out.failed_recving
    assert out.verified_prefix_tokens == {"r": 2048}
    req = SimpleNamespace(
        status=RequestStatus.WAITING_FOR_REMOTE_KVS, num_computed_tokens=6144
    )
    sched = SimpleNamespace(
        requests={"r": req},
        recompute_kv_load_failures=True,
        failed_recving_kv_req_ids=set(),
    )
    assert not Scheduler._handle_failed_recving(
        sched, out.failed_recving, out.verified_prefix_tokens
    )
    assert req.num_computed_tokens == 2048 and sched.failed_recving_kv_req_ids == {"r"}


@pytest.mark.parametrize("index", [0, 1, 2])
def test_disk_mixed_endpoint(index):
    req, db = request_and_db()
    store = MagicMock()
    results = [SIZE] * 3
    results[index] = -1100
    store.batch_get_into_multi_buffers.return_value = results
    thread = KVCacheStoreRecvingThread(
        store, config(), [db], 2048, 0, threading.Event(), is_hma_required=True
    )
    thread.add_request(req)
    thread._handle_request(thread.request_queue.get())
    assert thread.get_and_clear_finished_requests() == {"demo"}
    assert thread.take_prefixes({"demo"}) == {"demo": index * 2048}
    store.batch_get_into_multi_buffers.assert_called_once()
    store.batch_get_buffer.assert_not_called()
