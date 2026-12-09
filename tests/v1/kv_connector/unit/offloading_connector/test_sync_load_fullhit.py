# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise sync H2D admission at the Mooncake Prefill full-hit boundary."""

import pytest
import torch
from transformers import OPTConfig

from tests.v1.kv_connector.unit.utils import (
    create_request,
    create_scheduler,
    create_vllm_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowMLASpec,
)
from vllm.v1.kv_offload.base import GPULoadStoreSpec, LookupResult
from vllm.v1.request import RequestStatus

BLOCK_SIZE = 64
REPLAY_WINDOW = 128
SYNC_BUDGET = 512 << 20


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "bounded_replay, effective_tokens, extra_token, budget, sync",
    [
        pytest.param(True, 256, 1, SYNC_BUDGET, True, id="exact-hit-replay"),
        pytest.param(True, 256, 1, 0, False, id="sync-disabled"),
        pytest.param(True, 256, 1, 1, False, id="over-budget"),
        pytest.param(False, 256, 0, SYNC_BUDGET, False, id="no-replay"),
        pytest.param(True, 128, 1, SYNC_BUDGET, None, id="hit-within-window"),
        pytest.param(True, 257, 1, SYNC_BUDGET, True, id="partial-hit"),
    ],
)
def test_mooncake_prefill_sync_load(
    tmp_path, bounded_replay, effective_tokens, extra_token, budget, sync
):
    OPTConfig().save_pretrained(tmp_path)
    config = create_vllm_config(
        model=str(tmp_path),
        block_size=BLOCK_SIZE,
        max_num_batched_tokens=512,
        kv_connector="MultiConnector",
        kv_role="kv_producer",
        disable_hybrid_kv_cache_manager=False,
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "MooncakeConnector", "kv_role": "kv_producer"},
                {
                    "kv_connector": "OffloadingConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "spec_name": "MockOffloadingSpec",
                        "spec_module_path": (
                            "tests.v1.kv_connector.unit.offloading_connector.utils"
                        ),
                        "sync_load_budget_bytes": budget,
                    },
                },
            ],
        },
    )
    config.scheduler_config.async_scheduling = False
    group_shape = dict(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )
    groups = [KVCacheGroupSpec(["full"], FullAttentionSpec(**group_shape))]
    if bounded_replay:
        groups.append(
            KVCacheGroupSpec(
                ["swa"],
                SlidingWindowMLASpec(
                    **group_shape, sliding_window=REPLAY_WINDOW, bounded_replay=True
                ),
            )
        )
    cache = KVCacheConfig(num_blocks=32, kv_cache_tensors=[], kv_cache_groups=groups)
    scheduler = create_scheduler(config, num_blocks=32, kv_cache_config=cache)
    connector = scheduler.connector
    assert isinstance(connector, MultiConnector)
    offloading = connector.sub_connectors[1]
    assert isinstance(offloading, OffloadingConnector)
    offloading.scheduler.manager.lookup.return_value = LookupResult.HIT

    request = create_request(
        num_tokens=effective_tokens + extra_token,
        block_size=BLOCK_SIZE,
        do_remote_decode=True,
    )
    assert request.kv_transfer_params is not None
    request.kv_transfer_params["transfer_id"] = "test-transfer"
    scheduler.add_request(request)
    assert request.num_tokens == effective_tokens

    output = scheduler.schedule()
    metadata = output.kv_connector_metadata
    assert isinstance(metadata, MultiKVConnectorMetadata)
    offload_metadata = metadata.metadata[1]
    assert isinstance(offload_metadata, OffloadingConnectorMetadata)
    request_id = request.request_id
    if sync is None:
        assert not offload_metadata.load_jobs
        assert output.num_scheduled_tokens[request_id] == effective_tokens
        return

    [job] = offload_metadata.load_jobs.values()
    assert job.req_id == request_id
    assert job.sync is sync
    assert isinstance(job.dst_spec, GPULoadStoreSpec)
    hit_tokens = effective_tokens // BLOCK_SIZE * BLOCK_SIZE
    assert job.dst_spec.group_sizes == [hit_tokens // BLOCK_SIZE]
    if sync:
        [scheduled_request] = output.scheduled_new_reqs
        assert scheduled_request.replay_start == hit_tokens - REPLAY_WINDOW
        assert request.status == RequestStatus.RUNNING
        assert output.num_scheduled_tokens[request_id] == (
            effective_tokens - hit_tokens + REPLAY_WINDOW
        )
    else:
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert request_id not in output.num_scheduled_tokens
