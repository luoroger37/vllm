# SPDX-License-Identifier: Apache-2.0
"""Dynamo sequence samples and request-local promotion state."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from struct import pack

from vllm.v1.kv_offload.base import OffloadKey, ReqContext, get_offload_group_idx

SAMPLE = 1024


def sequence_samples(
    tokens: Sequence[int],
    block_size: int,
    lora_name: str | None = None,
    mm_hashes: dict[int, list[int]] | None = None,
) -> list[int]:
    """Hash native pages first. Only sample the rolling chain at 1K boundaries."""
    from xxhash import xxh3_64_intdigest as xxh3

    seed = (1337 + (xxh3(lora_name.encode()) if lora_name else 0)) % (1 << 64)
    hashes = []
    parent = None
    for start in range(0, len(tokens) // SAMPLE * SAMPLE, block_size):
        data = pack(f"<{block_size}I", *tokens[start : start + block_size])
        if mm_hashes and (objects := mm_hashes.get(start // block_size)):
            data += pack(f"<{len(objects)}Q", *sorted(objects))
        local = xxh3(data, seed=seed)
        parent = (
            local if parent is None else xxh3(pack("<QQ", parent, local), seed=1337)
        )
        if (start + block_size) % SAMPLE == 0:
            hashes.append(parent)
    return hashes


@dataclass(slots=True)
class L3Request:
    samples: list[int]
    hint: int
    decode: bool = False
    failed_at: int | None = None
    emitted: int = 0
    confirmed: dict[int, int] = field(default_factory=dict)
    pending: set[tuple[int, int]] = field(default_factory=set)
    prompt_keys: list[OffloadKey] = field(default_factory=list)
    skipped: int = 0
    probes: int = 0

    def position(self, ctx: ReqContext, key: OffloadKey) -> int:
        end = ctx.get_offload_key_position(key)
        assert end is not None
        return end

    def truncate(self, end: int) -> int | None:
        """Invalidate once before the next scheduler lookup, even on lost PUB."""
        sample = (end - 1) // SAMPLE
        self.hint = min(self.hint, sample * SAMPLE)
        if self.failed_at is not None:
            self.failed_at = min(self.failed_at, end)
            return None
        self.failed_at = end
        return self.samples[sample] if sample < len(self.samples) else None

    def stored(
        self, ctx: ReqContext, keys: Iterable[OffloadKey], strides: dict[int, int]
    ) -> list[int]:
        # Each full-attention group must cover the same prefix. Out-of-order
        # writes wait for the gap. SWA is restored by bounded replay.
        for key in keys:
            group = get_offload_group_idx(key)
            if group not in strides:
                continue
            end = self.position(ctx, key)
            cursor = self.confirmed.get(group, 0)
            if end <= cursor:
                continue
            self.pending.add((group, end))
            stride = strides[group]
            while (group, cursor + stride) in self.pending:
                cursor += stride
                self.pending.remove((group, cursor))
            self.confirmed[group] = cursor
        through = min(self.confirmed.get(g, 0) for g in strides)
        if self.failed_at is not None:
            through = min(through, self.failed_at - 1)
        count = min(through // SAMPLE, len(self.samples))
        first = self.emitted
        if self.decode:
            # P owns complete prompt checkpoints. This publication floor
            # never contributes to the contiguous, confirmed prefix above.
            assert ctx.prompt_tokens is not None
            first = max(first, ctx.prompt_tokens // SAMPLE)
        delta = self.samples[first:count]
        self.emitted = max(self.emitted, count)
        return delta
