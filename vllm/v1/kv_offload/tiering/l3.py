# SPDX-License-Identifier: Apache-2.0
"""Dynamo sequence samples and request-local promotion state."""

import time
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from struct import pack

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import OffloadKey, ReqContext, get_offload_group_idx
from vllm.v1.kv_offload.tiering.base import JobResult

logger = init_logger(__name__)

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
    repair_eligible: bool = field(init=False)
    probe_hit: bool = False

    def __post_init__(self) -> None:
        # A hinted read can later truncate its hint to zero. It must never
        # become eligible for read repair.
        self.repair_eligible = not self.decode and self.hint == 0

    def record_probe(self, hits: Sequence[bool]) -> None:
        self.probes += len(hits)
        self.probe_hit |= any(hits)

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
        # Read repair only covers the promotion phase. A delayed read must
        # not present an earlier write acknowledgement as a verified mget.
        self.repair_eligible = False
        return self._confirm(ctx, keys, strides)

    def _confirm(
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

    def finish_load(
        self,
        ctx: ReqContext,
        keys: Collection[OffloadKey],
        result: JobResult,
        strides: dict[int, int],
        missing: bool,
        domain: dict[str, str],
        publish: Callable[[dict], None] | None,
    ) -> None:
        """Commit successful pages on the scheduler thread, never on probe."""
        accepted = keys if result.success else result.successful_keys or ()
        if not result.success:
            seen = set(accepted)
            end = min(self.position(ctx, k) for k in keys if k not in seen)
            broken = self.truncate(end)
            if missing and broken is not None and publish is not None:
                publish(
                    {
                        **domain,
                        "type": "L3_PRUNE_FROM",
                        "broken_coarse_seq_hash": broken,
                        "ts_ms": time.time_ns() // 1_000_000,
                    }
                )
                logger.info(
                    "L3_PRUNE_FROM req=%s hash=%d end=%d kept=%d hint=%d",
                    ctx.req_id,
                    broken,
                    end,
                    len(accepted),
                    self.hint,
                )
        if not accepted:
            return
        # Direct reads also advance the durable cursor for later append ACKs.
        # Only newly completed, contiguous 1K groups strictly before a gap count.
        delta = self._confirm(ctx, accepted, strides)
        if self.repair_eligible and self.probe_hit and delta and publish is not None:
            publish(stored_event(domain, delta))


def stored_event(domain: dict[str, str], delta: list[int]) -> dict:
    return {
        **domain,
        "type": "L3_STORED",
        "coarse_seq_hashes": delta,
        "ts_ms": time.time_ns() // 1_000_000,
    }
