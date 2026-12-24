# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Private, bounded pinned memory for exact DSv4.1 SWA tails."""

from collections.abc import Collection
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm import _custom_ops as ops
from vllm.v1.core.swa_host import GROUPS, PAGE, WINDOW, WindowCopy, WindowPlan
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

if TYPE_CHECKING:
    from vllm.models.deepseek_v41.decoder_replay_layers import DecoderReplayLayers
    from vllm.v1.core.swa_exchange import Exchange
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
    from vllm.v1.worker.gpu.swa_remote import RemotePool


class SwaHostPool:
    def __init__(
        self,
        capacity: int,
        config: KVCacheConfig,
        caches: dict[str, torch.Tensor],
        layers: "DecoderReplayLayers | None",
        speculator: "BaseSpeculator | None",
        exchange: "Exchange | None" = None,
    ):
        if layers is None or layers.write_batch_kv is None or layers.window != WINDOW:
            raise ValueError("Host SWA requires full-row KV at the decoder boundary")
        excluded = layers.metadata_prefixes - {layers.first_swa_prefix}
        if speculator is not None:
            if (
                not isinstance(speculator, DraftModelSpeculator)
                or getattr(speculator, "context_window", None) != WINDOW
            ):
                raise ValueError("Host SWA requires a matching bounded draft window")
            excluded.update(speculator.draft_attn_layer_names)
        # Use actual layer views: BLHNC interleaves layers, and the backing
        # allocation is shared with other groups. Never copy a whole stride.
        bases, strides, sizes, indices = [], [], [], []
        names = []
        for i, group in enumerate(config.kv_cache_groups[:GROUPS]):
            for name in group.layer_names:
                if name in excluded:
                    continue
                view = caches[name]
                assert view.size(0) == config.num_blocks and view[0].is_contiguous()
                bases.append(view.data_ptr())
                strides.append(view.stride(0) * view.element_size())
                sizes.append(view[0].nbytes)
                indices.append(i)
                names.append(name)
        self.groups = np.array(indices)
        self.base = np.array(bases, dtype=np.int64)[:, None]
        self.stride = np.array(strides, dtype=np.int64)[:, None]
        self.sizes = np.repeat(np.array(sizes, dtype=np.int64), WINDOW // PAGE)
        offsets = self.sizes.cumsum()
        self.remote: RemotePool | None = None
        self.capacity = capacity
        header = 0
        width = int(offsets[-1])
        if exchange is not None:
            import msgspec

            from vllm.v1.worker.gpu.swa_remote import HEADER, shared_pool

            header = HEADER
            self.layout = msgspec.msgpack.encode((names, indices, sizes, WINDOW, PAGE))
            self.host, self.fd = shared_pool(
                capacity + exchange.staging + 1, width + header
            )
        else:
            self.host = torch.empty(
                (capacity, width), dtype=torch.uint8, device="cpu", pin_memory=True
            )
        self.offsets = offsets - self.sizes + self.host.data_ptr() + header
        self.pending: Collection[WindowCopy] = ()

    def connect(self, exchange: "Exchange", group) -> None:
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
            mooncake_connector,
        )
        from vllm.v1.worker.gpu.swa_remote import RemotePool

        connectors = getattr(group, "sub_connectors", [group])
        (connector,) = [
            c for c in connectors if isinstance(c, mooncake_connector.MooncakeConnector)
        ]
        worker = connector.connector_worker
        if worker is None or not worker.is_kv_producer:
            raise ValueError("remote SWA requires a Mooncake Prefill producer")
        self.remote = RemotePool(exchange, worker, self.host, self.layout, self.fd)

    def begin(self, plan: WindowPlan) -> None:
        if plan.loads:
            self._copy(plan.loads, load=True)
            if self.remote is not None:
                self.remote.consumed(
                    [c.slot for c in plan.loads if c.slot >= self.capacity]
                )
        self.pending = plan.saves.values()

    def finish(self) -> None:
        if self.pending:
            if self.remote is not None:
                self.remote.invalidate(self.pending)
            self._copy(self.pending, load=False)
            if self.remote is not None:
                self.remote.publish(self.pending)
            self.pending = ()

    def _copy(self, copies: Collection[WindowCopy], *, load: bool) -> None:
        # Same stream as zeroing, inference and the drafter. Reads precede
        # eviction writes, including when the slot is reused in this batch.
        blocks = np.array([c.blocks for c in copies], dtype=np.int64)
        slots = np.array([c.slot for c in copies], dtype=np.int64)
        gpu = torch.from_numpy(
            (self.base + blocks[:, self.groups] * self.stride).ravel()
        )
        cpu = torch.from_numpy(
            (self.offsets + slots[:, None] * self.host.stride(0)).ravel()
        )
        sizes = torch.from_numpy(np.tile(self.sizes, len(copies)))
        src, dst = (cpu, gpu) if load else (gpu, cpu)
        ops.swap_blocks_batch(src, dst, sizes)
