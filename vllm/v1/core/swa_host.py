# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DP-local SWA windows. These pages are never prefix-cache or connector keys."""

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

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


@dataclass(slots=True)
class WindowPlan:
    loads: list[WindowCopy] = field(default_factory=list)
    # A load happens once. Its visibility bound can span multiple steps.
    consumer_starts: dict[str, int] = field(default_factory=dict)
    # At most one writer per slot, even if a batch exceeds the capacity.
    saves: dict[int, WindowCopy] = field(default_factory=dict)


class SwaHostIndex:
    """One ordered scheduler/worker pair owns the directory and pinned pool."""

    def __init__(self, capacity: int, hash_size: int):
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

    def lookup(self, request: "Request", end: int) -> int | None:
        # Only the producers are restored. The suffix has to supply an
        # entire window for both the decoder and the draft before decode.
        params = request.sampling_params
        if params is not None and (
            params.prompt_logprobs is not None
            or params.prompt_logprob_token_ids is not None
        ):
            return None
        if request.num_prompt_tokens - end < WINDOW:
            return None
        key = self.key(request, end)
        return self.slots.get(key) if key is not None else None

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
        self.slots.move_to_end(key)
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
        plan.saves[slot] = self._copy(manager, request.request_id, slot, end)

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
