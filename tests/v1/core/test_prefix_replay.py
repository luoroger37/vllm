# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SWA bounded replay: after a prefix hit the scheduler recomputes the tail of
the hit to rebuild the non-cacheable sliding-window group, keeps the hit's
blocks, and hands the worker the replay start."""

import dataclasses

import pytest
import torch

from tests.v1.kv_connector.unit.utils import MockKVConfig, create_model_runner_output
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowMLASpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from .utils import create_requests, create_scheduler

BLOCK_SIZE = 16
WINDOW = 32
NUM_PROMPT_TOKENS = 100
# 100 tokens -> 6 full blocks cached -> 96-token hit.
HIT_TOKENS = NUM_PROMPT_TOKENS // BLOCK_SIZE * BLOCK_SIZE
FULL, SWA = 0, 1


def _replay_scheduler(
    *,
    long_prefill_token_threshold: int = 0,
    use_kv_connector: MockKVConfig | str | None = None,
) -> Scheduler:
    """A hybrid layout: one prefix-cacheable full-attention group and one
    replayed sliding-window group."""
    base = create_scheduler(
        block_size=BLOCK_SIZE,
        enable_prefix_caching=True,
        long_prefill_token_threshold=long_prefill_token_threshold,
        use_kv_connector=use_kv_connector,
    )
    vllm_config = base.vllm_config
    kv_cache_config = KVCacheConfig(
        num_blocks=10000,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["full"],
                FullAttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            KVCacheGroupSpec(
                ["swa"],
                SlidingWindowMLASpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=64,
                    dtype=torch.bfloat16,
                    sliding_window=WINDOW,
                    bounded_replay=True,
                ),
            ),
        ],
    )
    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=BLOCK_SIZE,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )
    scheduler.use_v2_model_runner = True
    assert scheduler.prefix_replay_tokens == WINDOW
    return scheduler


def _prefill(scheduler: Scheduler, request) -> None:
    scheduler.add_request(request)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens[request.request_id] == request.num_prompt_tokens
    scheduler.update_from_output(out, _step_output(out, [request]))


def _step_output(out, requests) -> ModelRunnerOutput:
    """Model output for every scheduled request: a token once its prefill is
    done (non-zero, so outputs never extend the all-zero shared prompt in the
    cache), nothing while it is still prefilling. schedule() has already
    advanced num_computed_tokens past this step's chunk."""
    scheduled = [r for r in requests if r.request_id in out.num_scheduled_tokens]
    return ModelRunnerOutput(
        req_ids=[r.request_id for r in scheduled],
        req_id_to_index={r.request_id: i for i, r in enumerate(scheduled)},
        sampled_token_ids=[
            [1000] if r.num_computed_tokens >= r.num_prompt_tokens else []
            for r in scheduled
        ],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=None,
    )


def _new_req_data(out, request):
    return next(r for r in out.scheduled_new_reqs if r.req_id == request.request_id)


def test_hit_replays_window_without_reallocating():
    scheduler = _replay_scheduler()
    expected_replay = WINDOW
    first, second = create_requests(
        num_requests=2,
        num_tokens=NUM_PROMPT_TOKENS,
        same_prompt=True,
        block_size=BLOCK_SIZE,
    )
    _prefill(scheduler, first)
    manager = scheduler.kv_cache_manager

    scheduler.add_request(second)
    out = scheduler.schedule()

    replay_start = HIT_TOKENS - expected_replay
    new_req = _new_req_data(out, second)
    assert new_req.num_computed_tokens == replay_start
    assert new_req.replay_start == replay_start
    assert (
        out.num_scheduled_tokens[second.request_id] == NUM_PROMPT_TOKENS - replay_start
    )

    first_blocks = manager.get_blocks(first.request_id).blocks
    second_blocks = manager.get_blocks(second.request_id).blocks
    # The full-attention hit is shared (replayed tokens included); only the
    # tail block is new.
    num_hit_blocks = HIT_TOKENS // BLOCK_SIZE
    assert second_blocks[FULL][:num_hit_blocks] == first_blocks[FULL][:num_hit_blocks]
    assert all(b.ref_cnt == 2 for b in second_blocks[FULL][:num_hit_blocks])
    assert len(second_blocks[FULL]) == num_hit_blocks + 1
    # The window group never hits: blocks below the window are null, the
    # window (replayed and new tokens) gets fresh blocks.
    num_skipped_blocks = (HIT_TOKENS - WINDOW + 1) // BLOCK_SIZE
    assert all(b.is_null for b in second_blocks[SWA][:num_skipped_blocks])
    num_window_blocks = len(second_blocks[SWA]) - num_skipped_blocks
    assert num_window_blocks == -(-NUM_PROMPT_TOKENS // BLOCK_SIZE) - num_skipped_blocks
    assert not any(b.is_null for b in second_blocks[SWA][num_skipped_blocks:])

    scheduler.update_from_output(out, _step_output(out, [first, second]))
    assert second.num_computed_tokens == NUM_PROMPT_TOKENS


def test_replay_only_chunks_make_progress():
    """A chunk cap smaller than the replay window schedules replay-only
    chunks; they advance the request instead of stalling it."""
    scheduler = _replay_scheduler(long_prefill_token_threshold=BLOCK_SIZE)
    first, second = create_requests(
        num_requests=2,
        num_tokens=NUM_PROMPT_TOKENS,
        same_prompt=True,
        block_size=BLOCK_SIZE,
    )
    scheduler.add_request(first)
    while first.num_computed_tokens < NUM_PROMPT_TOKENS:
        out = scheduler.schedule()
        scheduler.update_from_output(out, _step_output(out, [first]))

    scheduler.add_request(second)

    def full_blocks():
        return scheduler.kv_cache_manager.get_blocks(second.request_id).blocks[FULL]

    scheduled: list[int] = []
    while second.num_computed_tokens < NUM_PROMPT_TOKENS:
        out = scheduler.schedule()
        if not scheduled:
            new_req = _new_req_data(out, second)
            assert new_req.num_computed_tokens == HIT_TOKENS - WINDOW
            assert new_req.replay_start == HIT_TOKENS - WINDOW
            # A replay-only chunk adopts the hit and allocates nothing new.
            assert len(full_blocks()) == HIT_TOKENS // BLOCK_SIZE
        scheduled.append(out.num_scheduled_tokens[second.request_id])
        scheduler.update_from_output(out, _step_output(out, [first, second]))
    # 32 replayed + 4 new tokens in 16-token chunks: two replay-only chunks.
    assert scheduled == [BLOCK_SIZE, BLOCK_SIZE, NUM_PROMPT_TOKENS - HIT_TOKENS]
    assert len(full_blocks()) == -(-NUM_PROMPT_TOKENS // BLOCK_SIZE)
    assert second.status == RequestStatus.RUNNING


def test_async_remote_kv_hit_replays_after_load():
    """A KV-connector hit loaded asynchronously carries no window state
    either; the replay is applied when the load completes."""
    matched = 64
    scheduler = _replay_scheduler(
        use_kv_connector=MockKVConfig(matched_tokens=matched, is_async=True)
    )
    request = create_requests(
        num_requests=1, num_tokens=NUM_PROMPT_TOKENS, block_size=BLOCK_SIZE
    )[0]
    scheduler.add_request(request)
    out = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert request.request_id not in out.num_scheduled_tokens
    scheduler.update_from_output(
        out, create_model_runner_output([], finished_recving={request.request_id})
    )

    out = scheduler.schedule()
    new_req = _new_req_data(out, request)
    assert new_req.num_computed_tokens == matched - WINDOW
    assert new_req.replay_start == matched - WINDOW
    assert (
        out.num_scheduled_tokens[request.request_id]
        == NUM_PROMPT_TOKENS - matched + WINDOW
    )


def test_remote_kv_hit_is_taken_in_whole_blocks():
    """A hit ending one token short of a block boundary would put the replay
    window's first token in a block the sliding-window group retires, so a
    connector hit is cut back to whole blocks."""
    matched = 4 * BLOCK_SIZE - 1
    scheduler = _replay_scheduler(
        use_kv_connector=MockKVConfig(matched_tokens=matched, is_async=True)
    )
    request = create_requests(
        num_requests=1, num_tokens=NUM_PROMPT_TOKENS, block_size=BLOCK_SIZE
    )[0]
    scheduler.add_request(request)
    out = scheduler.schedule()
    scheduler.update_from_output(
        out, create_model_runner_output([], finished_recving={request.request_id})
    )
    out = scheduler.schedule()
    new_req = _new_req_data(out, request)
    hit = 3 * BLOCK_SIZE
    assert new_req.replay_start == hit - WINDOW
    assert new_req.num_computed_tokens == hit - WINDOW
    swa_manager = scheduler.kv_cache_manager.coordinator.single_type_managers[SWA]
    swa_blocks = scheduler.kv_cache_manager.get_blocks(request.request_id).blocks[SWA]
    assert swa_blocks[new_req.replay_start // BLOCK_SIZE] is not swa_manager._null_block


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("matched", [WINDOW, 4 * BLOCK_SIZE - 1])
def test_kv_load_carrying_window_does_not_replay(is_async, matched):
    """A load of the request's own blocks (P/D) restores every transfer group,
    window included, so the hit is taken as is: no replay, no cut to whole
    blocks, and a hit no longer than the window is kept."""
    scheduler = _replay_scheduler(
        use_kv_connector=MockKVConfig(matched_tokens=matched, is_async=is_async)
    )
    request = create_requests(
        num_requests=1, num_tokens=NUM_PROMPT_TOKENS, block_size=BLOCK_SIZE
    )[0]
    scheduler.connector.get_loaded_kv_cache_group_ids = lambda request: (FULL, SWA)
    scheduler.add_request(request)
    out = scheduler.schedule()
    if is_async:
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        scheduler.update_from_output(
            out, create_model_runner_output([], finished_recving={request.request_id})
        )
        out = scheduler.schedule()
    new_req = _new_req_data(out, request)
    assert new_req.num_computed_tokens == matched
    assert new_req.replay_start == 0
    assert out.num_scheduled_tokens[request.request_id] == NUM_PROMPT_TOKENS - matched


def test_decode_bench_fill_does_not_replay():
    """DecodeBenchConnector fills every group like a P/D transfer, so a filled
    request starts with a one-token decode step, not a replay."""
    scheduler = _replay_scheduler(use_kv_connector="DecodeBenchConnector")
    request = create_requests(
        num_requests=1, num_tokens=NUM_PROMPT_TOKENS, block_size=BLOCK_SIZE
    )[0]
    scheduler.add_request(request)
    out = scheduler.schedule()
    assert _new_req_data(out, request).replay_start == 0
    assert out.num_scheduled_tokens[request.request_id] == 1


@pytest.mark.parametrize("via_connector", [False, True])
def test_hit_no_longer_than_window_is_ignored(via_connector):
    """Such a hit would be recomputed in full anyway. It is not adopted (an
    async load of it is not even started), so a request has computed tokens
    iff it replays."""
    if via_connector:
        scheduler = _replay_scheduler(
            use_kv_connector=MockKVConfig(matched_tokens=WINDOW, is_async=True)
        )
        request = create_requests(
            num_requests=1, num_tokens=NUM_PROMPT_TOKENS, block_size=BLOCK_SIZE
        )[0]
    else:
        scheduler = _replay_scheduler()
        first = create_requests(
            num_requests=1, num_tokens=WINDOW, same_prompt=True, block_size=BLOCK_SIZE
        )[0]
        _prefill(scheduler, first)
        request = create_requests(
            num_requests=1,
            num_tokens=NUM_PROMPT_TOKENS,
            same_prompt=True,
            block_size=BLOCK_SIZE,
            req_ids=["long"],
        )[0]
    scheduler.add_request(request)
    out = scheduler.schedule()
    new_req = _new_req_data(out, request)
    assert request.status == RequestStatus.RUNNING
    assert new_req.num_computed_tokens == 0
    assert new_req.replay_start == 0
    assert out.num_scheduled_tokens[request.request_id] == NUM_PROMPT_TOKENS


@pytest.mark.parametrize("is_async", [True, False])
@pytest.mark.parametrize("loads_window", [True, False])
def test_kv_load_zeroing_respects_loaded_groups(is_async, loads_window):
    """Only groups restored by an async load skip zeroing. P/D loads include
    the non-cacheable window; stores leave it to be initialized locally."""
    local = 5 * BLOCK_SIZE
    scheduler = _replay_scheduler(use_kv_connector=MockKVConfig())
    if loads_window:
        scheduler.connector.get_loaded_kv_cache_group_ids = lambda request: (FULL, SWA)
    assert scheduler.needs_kv_cache_zeroing
    first = create_requests(
        num_requests=1, num_tokens=local, same_prompt=True, block_size=BLOCK_SIZE
    )[0]
    _prefill(scheduler, first)
    scheduler.connector.config = dataclasses.replace(
        scheduler.connector.config,
        matched_tokens=NUM_PROMPT_TOKENS - 1 - local,
        is_async=is_async,
    )
    request = create_requests(
        num_requests=1,
        num_tokens=NUM_PROMPT_TOKENS,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=["load"],
    )[0]
    scheduler.add_request(request)
    out = scheduler.schedule()

    manager = scheduler.kv_cache_manager
    hit_ids = {
        b.block_id for g in manager.get_blocks(first.request_id).blocks for b in g
    }
    swa_blocks = manager.get_blocks(request.request_id).blocks[SWA]
    assert any(
        not b.is_null and b.block_id not in hit_ids
        for b in swa_blocks[: local // BLOCK_SIZE]
    )
    zeroed = set(out.new_block_ids_to_zero or ())
    for group_id, blocks in enumerate(manager.get_blocks(request.request_id).blocks):
        new_ids = {
            b.block_id for b in blocks if not b.is_null and b.block_id not in hit_ids
        }
        assert new_ids
        if is_async and (group_id == FULL or loads_window):
            assert not new_ids & zeroed
        else:
            assert new_ids <= zeroed


def _v41_config() -> KVCacheConfig:
    swa = SlidingWindowMLASpec(
        block_size=32,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
        sliding_window=128,
        bounded_replay=True,
        extra_retained_tokens=64,
    )
    mla = FullAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )
    return KVCacheConfig(
        num_blocks=1024,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec([f"swa_{i}"], swa) for i in range(8)]
        + [KVCacheGroupSpec(["mla"], mla)],
    )


def _host_scheduler(
    monkeypatch, slots: int, connector: MockKVConfig | None = None, *, chunk: int = 0
) -> Scheduler:
    base = create_scheduler(
        block_size=64,
        enable_prefix_caching=True,
        use_kv_connector=connector,
        max_num_batched_tokens=chunk or 8192,
    )
    config = base.vllm_config
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_SWA_HOST_SLOTS", str(slots))
    return Scheduler(
        vllm_config=config,
        kv_cache_config=_v41_config(),
        block_size=64,
        hash_block_size=32,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(config),
    )


@pytest.mark.parametrize("suffix", [1, 32, 64, 127, 128, 129, 192, 256])
@pytest.mark.parametrize("chunk", [0, 64, 128])
def test_host_needs_a_full_prompt_suffix(monkeypatch, suffix, chunk):
    scheduler = _host_scheduler(monkeypatch, 1, chunk=chunk)
    (seed,) = create_requests(1, num_tokens=512, block_size=32, max_tokens=1)
    scheduler.add_request(seed)
    while seed.num_computed_tokens < seed.num_prompt_tokens:
        step = scheduler.schedule()
        assert step.num_scheduled_tokens
        scheduler.update_from_output(step, _step_output(step, [seed]))
    (follow,) = create_requests(
        1, num_tokens=512 + suffix, block_size=32, req_ids=["follow"]
    )
    scheduler.add_request(follow)
    step = scheduler.schedule()
    row = _new_req_data(step, follow)
    fast = suffix >= 128
    assert (row.num_computed_tokens, row.replay_start) == (
        (512, 0) if fast else (384, 384)
    )
    assert [copy.end for copy in step.swa_host_plan.loads] == ([512] if fast else [])
    assert step.num_scheduled_tokens["follow"] == min(
        chunk or 8192, suffix + (0 if fast else 128)
    )


@pytest.mark.parametrize("chunk", [1, 16, 32, 64])
def test_host_fragments_keep_bound_without_reloading(monkeypatch, chunk):
    scheduler = _host_scheduler(monkeypatch, 1)
    (seed,) = create_requests(1, num_tokens=512, block_size=32, max_tokens=1)
    _prefill(scheduler, seed)
    (follow,) = create_requests(
        1, num_tokens=704, block_size=32, req_ids=["follow"], max_tokens=1
    )
    scheduler.add_request(follow)
    scheduler.max_num_scheduled_tokens = chunk
    for offset in range(0, 192, chunk):
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {"follow": chunk}
        plan = step.swa_host_plan
        assert [c.end for c in plan.loads] == ([512] if not offset else [])
        assert plan.consumer_starts == ({"follow": 512} if offset < 128 else {})
        assert follow.replay_start == 0
        scheduler.update_from_output(step, _step_output(step, [follow]))
    assert follow.is_finished()
    assert follow.swa_restore_end == follow.consumer_kv_start == 0


@pytest.mark.parametrize("mode", ["logprobs", "zero", "ids"])
def test_host_excludes_full_row_requests(monkeypatch, mode):
    scheduler = _host_scheduler(monkeypatch, 1)
    (seed,) = create_requests(1, num_tokens=512, block_size=32, max_tokens=1)
    _prefill(scheduler, seed)
    (req,) = create_requests(1, num_tokens=640, block_size=32)
    host = scheduler.swa_host
    assert host.lookup(req, 512) == 0
    if mode == "ids":
        req.sampling_params.prompt_logprob_token_ids = [5]
    else:
        req.sampling_params.prompt_logprobs = int(mode == "logprobs")
    assert host.lookup(req, 512) is None


@pytest.mark.parametrize("preempt", [False, True])
def test_host_discard_bound_on_abort_or_preemption(monkeypatch, preempt):
    scheduler = _host_scheduler(monkeypatch, 1)
    (seed,) = create_requests(1, num_tokens=512, block_size=32, max_tokens=1)
    _prefill(scheduler, seed)
    (req,) = create_requests(1, num_tokens=640, block_size=32, req_ids=["follow"])
    scheduler.max_num_scheduled_tokens = 16
    scheduler.add_request(req)
    step = scheduler.schedule()
    assert step.swa_host_plan.consumer_starts == {"follow": 512}
    scheduler.update_from_output(step, _step_output(step, [req]))
    if preempt:
        scheduler.running.remove(req)
        scheduler._preempt_request(req, 0.0)
        scheduler.swa_host.slots.clear()
        again = scheduler.schedule()
        assert not again.swa_host_plan.consumer_starts
        assert not again.swa_host_plan.loads
    else:
        scheduler.finish_requests(["follow"], RequestStatus.FINISHED_ABORTED)
    assert req.swa_restore_end == req.consumer_kv_start == 0
    # Already dispatched metadata must not alias mutable scheduler state.
    assert step.swa_host_plan.consumer_starts == {"follow": 512}


def test_swa_host_mixed_batch(monkeypatch):
    scheduler = _host_scheduler(monkeypatch, 1)
    # Both prefixes remain in GPU MLA. Only the second SWA slot survives.
    first = create_requests(2, num_tokens=512, block_size=32, max_tokens=1)
    for r in first:
        _prefill(scheduler, r)
    for r in create_requests(2, num_tokens=640, block_size=32, req_ids=["x", "y"]):
        scheduler.add_request(r)
    out = scheduler.schedule()
    rows = {r.req_id: r for r in out.scheduled_new_reqs}
    assert rows["x"].num_computed_tokens == rows["x"].replay_start == 384
    assert rows["y"].num_computed_tokens == 512
    assert rows["y"].replay_start == 0
    assert out.num_scheduled_tokens == {"x": 256, "y": 128}
    assert out.swa_host_plan is not None
    (load,) = out.swa_host_plan.loads
    assert (load.req_id, load.end, load.slot) == ("y", 512, 0)
    assert len(load.blocks) == 8
    assert all(len(g) == 4 for g in load.blocks)
    assert out.swa_host_plan.saves[0].req_id == "y"
    assert not set(sum(load.blocks, [])) & set(sum(rows["x"].block_ids, []))


def test_swa_host_lru_reset(monkeypatch):
    scheduler = _host_scheduler(monkeypatch, 3)
    warm = create_requests(3, num_tokens=512, block_size=32, max_tokens=1)
    for r in warm[:2]:
        _prefill(scheduler, r)
    turns = create_requests(
        3, num_tokens=640, block_size=32, max_tokens=1, req_ids=["x", "y", "z"]
    )
    scheduler.add_request(turns[0])
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"x": 128}
    scheduler.update_from_output(out, _step_output(out, [turns[0]]))
    # The new 640 boundary occupies the third slot. Inserting z must
    # evict y, not the 512 boundary just used by x.
    _prefill(scheduler, warm[2])
    pool = scheduler.swa_host
    assert pool is not None
    assert [pool.lookup(t, 512) for t in turns] == [0, None, 1]
    assert pool.lookup(turns[0], 511) is None
    assert pool.lookup(turns[0], 256) is None
    assert scheduler.reset_prefix_cache()
    assert not pool.slots


@pytest.mark.parametrize("remainder", range(1, 64))
def test_swa_host_unaligned_snapshot(monkeypatch, remainder):
    scheduler = _host_scheduler(monkeypatch, 2)
    (r,) = create_requests(1, num_tokens=512 + remainder, block_size=32, max_tokens=1)
    _prefill(scheduler, r)
    (again,) = create_requests(1, num_tokens=641, block_size=32, req_ids=["again"])
    scheduler.add_request(again)
    out = scheduler.schedule()
    (row,) = out.scheduled_new_reqs
    assert (row.num_computed_tokens, row.replay_start) == (512, 0)
    assert out.num_scheduled_tokens == {"again": 129}
    (load,) = out.swa_host_plan.loads
    assert load.end == 512
    assert load.blocks == [list(group[12:16]) for group in row.block_ids[:8]]


@pytest.mark.parametrize("chunk", [256, 287, 319])
def test_swa_host_only_complete_prompt(monkeypatch, chunk):
    scheduler = _host_scheduler(monkeypatch, 2, chunk=chunk)
    (r,) = create_requests(1, num_tokens=639, block_size=32, max_tokens=1)
    scheduler.add_request(r)
    while r.num_computed_tokens < r.num_prompt_tokens:
        out = scheduler.schedule()
        assert out.num_scheduled_tokens
        saves = out.swa_host_plan.saves
        if r.num_computed_tokens < 639:
            assert not saves
        else:
            (save,) = saves.values()
            assert save.end == 576
            groups = scheduler.kv_cache_manager.get_blocks(r.request_id).blocks[:8]
            assert save.blocks == [[b.block_id for b in g[14:18]] for g in groups]
        scheduler.update_from_output(out, _step_output(out, [r]))


def test_swa_host_unaligned_mixed_replay_and_cold(monkeypatch):
    scheduler = _host_scheduler(monkeypatch, 1)
    for r in create_requests(2, num_tokens=545, block_size=32, max_tokens=1):
        _prefill(scheduler, r)
    for r in create_requests(
        3, num_tokens=689, block_size=32, req_ids=["miss", "fast", "cold"]
    ):
        scheduler.add_request(r)
    out = scheduler.schedule()
    assert {
        r.req_id: (r.num_computed_tokens, r.replay_start)
        for r in out.scheduled_new_reqs
    } == {"miss": (384, 384), "fast": (512, 0), "cold": (0, 0)}
    assert [c.req_id for c in out.swa_host_plan.loads] == ["fast"]
    assert [c.end for c in out.swa_host_plan.saves.values()] == [640]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA page copies")
def test_swa_host_copy_before_slot_reuse():
    from vllm.v1.core.swa_host import WindowCopy, WindowPlan
    from vllm.v1.worker.gpu.swa_host import SwaHostPool

    # Stride across layers is larger than the live page. Neighboring bytes
    # (e.g. another layer or group sharing the allocation) must not move.
    config = _v41_config()
    buffers = torch.randint(
        0, 256, (8, config.num_blocks, 2, 32, 128), device="cuda", dtype=torch.uint8
    )
    caches = {f"swa_{i}": b[:, 0] for i, b in enumerate(buffers)}
    from vllm.models.deepseek_v41.decoder_replay_layers import DecoderReplayLayers

    def unused(*args):
        raise AssertionError("No model execution during page copies")

    layers = DecoderReplayLayers(128, unused, unused, {"swa_7", "consumer"}, "swa_7")
    config.kv_cache_groups[7].layer_names.append("consumer")
    caches["consumer"] = buffers[7, :, 1]
    pool = SwaHostPool(1, config, caches, layers, None)
    assert pool.host.is_pinned()
    assert pool.host.numel() == 8 * 4 * 32 * 128

    def item(name, start):
        return WindowCopy(
            name, 0, 512, [[start + 4 * g + i for i in (1, 3, 2, 0)] for g in range(8)]
        )

    expected = buffers.clone()
    pool.begin(WindowPlan(saves={0: item("old", 1)}))
    pool.finish()
    buffers[:, :33, 0].zero_()
    pool.begin(WindowPlan(loads=[item("hit", 1)], saves={0: item("new", 33)}))
    pool.finish()
    pool.begin(WindowPlan(loads=[item("hit2", 65), item("hit3", 97)]))
    pool.finish()
    for g in range(8):
        i = 1 + 4 * g
        expected[g, :i, 0].zero_()
        expected[g, i + 4 : 33, 0].zero_()
        for off in (64, 96):
            expected[g, i + off : i + off + 4, 0] = expected[g, i + 32 : i + 36, 0]
    assert torch.equal(buffers, expected)


@pytest.mark.parametrize("has_window", [True, False])
def test_host_window_on_synchronous_mla_load(monkeypatch, has_window):
    # GPU MLA was evicted, but a local DRAM window can accompany a sync load.
    scheduler = _host_scheduler(
        monkeypatch, 1, MockKVConfig(matched_tokens=512, is_async=False)
    )
    scheduler.connector.get_loaded_kv_cache_group_ids = lambda request: (8,)
    (req,) = create_requests(1, num_tokens=640, block_size=32)
    host = scheduler.swa_host
    assert host is not None
    if has_window:
        key = host.key(req, 512)
        assert key is not None
        host.slots[key] = 0
    scheduler.add_request(req)
    out = scheduler.schedule()
    row = _new_req_data(out, req)
    assert row.num_computed_tokens == (512 if has_window else 384)
    assert row.replay_start == (0 if has_window else 384)
    assert out.swa_host_plan is not None
    assert [x.end for x in out.swa_host_plan.loads] == ([512] if has_window else [])


@pytest.mark.parametrize(
    "slot",
    ["absent", "present", "evicted_before_admission", "cancel_pending", "short_chunk"],
)
def test_host_window_after_asynchronous_mla_load(monkeypatch, slot):
    scheduler = _host_scheduler(
        monkeypatch,
        1,
        MockKVConfig(matched_tokens=512, is_async=True),
        chunk=64 if slot == "short_chunk" else 0,
    )
    scheduler.connector.get_loaded_kv_cache_group_ids = lambda request: (8,)
    (req,) = create_requests(1, num_tokens=640, block_size=32)
    host = scheduler.swa_host
    assert host is not None
    if slot != "absent":
        key = host.key(req, 512)
        assert key is not None
        host.slots[key] = 0
    scheduler.add_request(req)
    out = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert not out.swa_host_plan.loads
    scheduler.update_from_output(
        out, create_model_runner_output([], finished_recving={req.request_id})
    )
    if slot in ("evicted_before_admission", "cancel_pending"):
        with monkeypatch.context() as patch:
            patch.setattr(
                scheduler.kv_cache_manager, "allocate_slots", lambda *a, **kw: None
            )
            out = scheduler.schedule()
            assert not out.num_scheduled_tokens
            assert req.num_computed_tokens == 384
            assert req.swa_restore_end == 512
        if slot == "cancel_pending":
            # MockKVConnector only handles a single group on teardown.
            monkeypatch.setattr(
                scheduler, "_connector_finished", lambda r: (False, None)
            )
            scheduler.finish_requests([req.request_id], RequestStatus.FINISHED_ABORTED)
            assert req.swa_restore_end == req.consumer_kv_start == 0
            return
        host.slots.clear()

    out = scheduler.schedule()
    new = _new_req_data(out, req)
    if slot in ("present", "short_chunk"):
        assert new.num_computed_tokens == 512
        assert new.replay_start == 0
        (copy,) = out.swa_host_plan.loads
        assert copy.end == 512
        assert copy.blocks == [list(group[12:16]) for group in new.block_ids[:8]]
    else:
        assert new.num_computed_tokens == new.replay_start == 384
        assert not out.swa_host_plan.loads
    assert req.swa_restore_end == 0
    if slot == "short_chunk":
        assert out.num_scheduled_tokens[req.request_id] == 64


def test_host_window_refuses_full_hit(monkeypatch):
    scheduler = _host_scheduler(monkeypatch, 1)
    (req,) = create_requests(1, num_tokens=512, block_size=32, max_tokens=1)
    _prefill(scheduler, req)
    assert scheduler.swa_host is not None
    assert scheduler.swa_host.slots
    # The warmed request already contains a generated token. Test a fresh
    # request ending exactly at the cached boundary.
    (repeat,) = create_requests(1, num_tokens=512, block_size=32, req_ids=["repeat"])
    key = scheduler.swa_host.key(repeat, 512)
    assert key in scheduler.swa_host.slots
    assert scheduler.swa_host.lookup(repeat, 512) is None
