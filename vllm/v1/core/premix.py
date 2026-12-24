# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Joint eviction of complete MLA / SWA endpoints on a shared block pool."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING

from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
)
from vllm.v1.core.kv_cache_utils import (
    make_block_hash_with_group_id as key,
)

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool

MLA = 8
WINDOW = 4  # ceil((128 - 1) / 32)


class PremixIndex:
    """Track complete endpoints, not every interior page of a sparse window."""

    def __init__(self) -> None:
        self.windows: dict[BlockHash, tuple[BlockHash, ...]] = {}
        self.owners: dict[BlockHash, set[BlockHash]] = defaultdict(set)
        self.parents: dict[BlockHash, BlockHash | None] = {}
        self.children: Counter[BlockHash] = Counter()
        self.depth: dict[BlockHash, int] = {}
        self.hits: Counter[BlockHash] = Counter()
        self.pending: set[BlockHashWithGroupId] = set()

    def register(
        self,
        pool: "BlockPool",
        hashes: Sequence[BlockHash],
        group: int,
        start: int,
        end: int,
    ) -> None:
        # The final SWA group can also complete a reused MLA endpoint.
        cache = pool.cached_block_hash_to_block
        scale = 2 if group == MLA else 1
        for stop in range((start * scale // 2 + 1) * 2, end * scale + 1, 2):
            anchor = hashes[stop - 1]
            if cache.get_one_block(key(anchor, MLA)) is None:
                continue
            if anchor not in self.parents:
                parent = hashes[stop - 3] if stop > 2 else None
                self.parents[anchor] = parent
                self.depth[anchor] = stop
                if parent is not None:
                    self.children[parent] += 1
            if (
                anchor in self.windows
                or cache.get_one_block(key(anchor, MLA - 1)) is None
            ):
                continue
            tail = tuple(hashes[max(0, stop - WINDOW) : stop])
            if any(
                cache.get_one_block(key(h, g)) is None for h in tail for g in range(MLA)
            ):
                continue
            self.windows[anchor] = tail
            self.pending.discard(key(anchor, MLA))
            for h in tail:
                self.owners[h].add(anchor)
                if self.pending:
                    for g in range(MLA):
                        self.pending.discard(key(h, g))

    def touch(self, h: BlockHashWithGroupId) -> None:
        if get_group_id(h) == MLA:
            self.hits[get_block_hash(h)] += 1

    def priority(self, block: KVCacheBlock) -> tuple[int, int, int]:
        """Rank a release cohort. Shared pages inherit their most valuable owner."""
        k = block.block_hash
        assert k is not None
        h = get_block_hash(k)
        anchors = (h,) if get_group_id(k) == MLA else self.owners.get(h, ())
        return max(
            (
                (self.children[a] > 0, self.hits[a], -self.depth[a])
                for a in anchors
                if a in self.depth
            ),
            default=(0, 0, 0),
        )

    def evicted(self, pool: "BlockPool", missing: BlockHashWithGroupId) -> None:
        """Called when the last physical copy of a page leaves the cache."""
        self.pending.discard(missing)
        h = get_block_hash(missing)
        if get_group_id(missing) == MLA:
            parent = self.parents.pop(h, None)
            if parent is not None:
                self.children[parent] -= 1
                if not self.children[parent]:
                    del self.children[parent]
            self.hits.pop(h, None)
            self.depth.pop(h, None)
            anchors = (h,)
        else:
            anchors = tuple(self.owners.get(h, ()))
        for anchor in anchors:
            tail = self.windows.pop(anchor, None)
            if tail is None:
                continue
            self._release(pool, key(anchor, MLA))
            for part in tail:
                owners = self.owners[part]
                owners.remove(anchor)
                if owners:
                    continue
                del self.owners[part]
                for group in range(MLA):
                    self._release(pool, key(part, group))

    def _release(self, pool: "BlockPool", k: BlockHashWithGroupId) -> None:
        cache = pool.cached_block_hash_to_block
        while (block := cache.get_one_block(k)) is not None:
            if block.ref_cnt or block.block_id in pool._reuse_watchers:
                self.pending.add(k)
                return
            if block.prev_free_block is None:
                # This allocation's popleft_n already owns it. The regular
                # eviction loop will remove the hash; never enqueue it twice.
                return
            pool.free_block_queue.remove(block)
            pool.free_block_queue.prepend_n([block])
            pool._maybe_evict_cached_block(block)

    def released(self, pool: "BlockPool", blocks: list[KVCacheBlock]) -> None:
        if self.pending:
            for b in blocks:
                k = b.block_hash
                if k is not None and k in self.pending:
                    self._release(pool, k)
