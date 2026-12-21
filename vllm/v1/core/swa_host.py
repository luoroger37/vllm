# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DP-local SWA windows. These pages are never prefix-cache or connector keys."""

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.v1.core.swa_exchange import Exchange, RemoteWindows

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.request import Request

# Window copies are scheduled only for complete DSv4.1 MLA boundaries.
GROUPS = 8
PAGE = 32
WINDOW = 128
ALIGN = 64
Key = tuple[int, bytes]


@dataclass(slots=True)
class WindowCopy:
    req_id: str
    slot: int
    end: int
    blocks: list[list[int]]
    digest: bytes = b""


@dataclass(slots=True)
class WindowPlan:
    loads: list[WindowCopy] = field(default_factory=list)
    # A load happens once. Its visibility bound can span multiple steps.
    consumer_starts: dict[str, int] = field(default_factory=dict)
    # At most one writer per slot, even if a batch exceeds the capacity.
    saves: dict[int, WindowCopy] = field(default_factory=dict)


class SwaHostIndex:
    """One ordered scheduler/worker pair owns the directory and pinned pool."""

    def __init__(self, capacity: int, hash_size: int, exchange: Exchange | None = None):
        self.remote = RemoteWindows(exchange) if exchange else None
        self.capacity = capacity
        self.hash_size = hash_size
        self.slots: OrderedDict[Key, int] = OrderedDict()

    def key(self, request: "Request", end: int) -> Key | None:
        if (
            end < WINDOW
            or end % ALIGN
            or end // self.hash_size > len(request.block_hashes)
        ):
            return None
        # Include vLLM's cache salt, LoRA and MM state via the prefix hash.
        return end, request.block_hashes[end // self.hash_size - 1]

    def _eligible(self, request: "Request", end: int) -> Key | None:
        # Only the producers are restored. The suffix has to supply an
        # entire window for both the decoder and the draft before decode.
        params = request.sampling_params
        if params is not None and (
            params.prompt_logprobs is not None
            or params.prompt_logprob_token_ids is not None
        ):
            return None
        if (
            request.skip_reading_prefix_cache
            or request.num_prompt_tokens - end < WINDOW
        ):
            return None
        return self.key(request, end)

    def speculate(self, request: "Request", local_end: int) -> None:
        # The connector may be promoting MLA to Host before it reports
        # a final (even synchronous) GPU load. The hint is never authoritative.
        if self.remote is None or request.request_id in self.remote.pending:
            return
        hint = (request.kv_transfer_params or {}).get("l3_hit_hint")
        if type(hint) is not int or not 0 < hint <= request.num_prompt_tokens:
            hint = (request.num_prompt_tokens - WINDOW) // ALIGN * ALIGN
        if hint > local_end:
            self.prefetch(request, hint)

    def prefetch(self, request: "Request", end: int) -> None:
        if self.remote is not None:
            key = self._eligible(request, end)
            if key is not None and key not in self.slots:
                self.remote.start(request.request_id, key)

    def lookup(self, request: "Request", end: int) -> int | None:
        key = self._eligible(request, end)
        if key is not None:
            if key in self.slots:
                return self.slots[key]
            if self.remote is not None:
                return self.remote.resolve(request.request_id, key)
        return None

    def restore(
        self,
        plan: WindowPlan,
        manager: "KVCacheManager",
        request: "Request",
        end: int,
        slot: int,
    ) -> None:
        key = self.key(request, end)
        assert key is not None
        if slot < self.capacity:
            self.slots.move_to_end(key)
        else:
            assert self.remote is not None
            self.remote.commit(request.request_id, slot)
        plan.loads.append(self._copy(manager, request.request_id, slot, end))
        request.consumer_kv_start = end

    def save(
        self,
        plan: WindowPlan,
        manager: "KVCacheManager",
        request: "Request",
        count: int,
    ) -> None:
        end = request.num_computed_tokens + count
        start = request.consumer_kv_start
        if start:
            plan.consumer_starts[request.request_id] = start
            if end >= start + WINDOW:
                request.consumer_kv_start = 0
        # Save the window at the final aligned boundary after the prompt runs.
        if end != request.num_prompt_tokens or request.skip_reading_prefix_cache:
            return
        end -= end % ALIGN
        key = self.key(request, end)
        if key is None or key in self.slots:
            return
        slot = len(self.slots)
        if slot == self.capacity:
            _, slot = self.slots.popitem(last=False)
        self.slots[key] = slot
        copy = self._copy(manager, request.request_id, slot, end)
        if self.remote is not None:
            copy.digest = key[1]
        plan.saves[slot] = copy

    @staticmethod
    def _copy(
        manager: "KVCacheManager", req_id: str, slot: int, end: int
    ) -> WindowCopy:
        groups = manager.get_blocks(req_id).blocks
        pages = []
        for group in groups[:GROUPS]:
            blocks = group[(end - WINDOW) // PAGE : end // PAGE]
            assert len(blocks) == WINDOW // PAGE and all(not b.is_null for b in blocks)
            pages.append([b.block_id for b in blocks])
        return WindowCopy(req_id, slot, end, pages)
