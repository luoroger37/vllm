# SPDX-License-Identifier: Apache-2.0
"""Request-local invariants, independent of the storage transport."""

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
