# SPDX-License-Identifier: Apache-2.0
"""L3 index protocol, nonblocking read policy and durable event publication."""

import time
import uuid
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from enum import Enum, auto
from struct import pack
from typing import Any

import zmq

from vllm.distributed.kv_events import EventBatch, ZmqEventPublisher
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadingSpec,
    OffloadKey,
    ReqContext,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.tiering.async_lookup import AsyncLookupManager
from vllm.v1.kv_offload.tiering.base import JobResult

logger = init_logger(__name__)

SAMPLE = 1024


class L3ReadMode(str, Enum):
    OPTIMISTIC = "optimistic"
    PESSIMISTIC = "pessimistic"
    TAIL_PROBE = "tail_probe"


class L3State(Enum):
    INIT = auto()
    TAIL_PROBING = auto()
    PROBING = auto()
    LOADING = auto()
    WRITING = auto()


@dataclass(frozen=True, slots=True)
class L3ReadPolicy:
    mode: L3ReadMode = L3ReadMode.OPTIMISTIC
    tail_probe_min_tokens: int = 16384

    @classmethod
    def parse(cls, options: Mapping[str, Any]) -> "L3ReadPolicy":
        if not isinstance(options, Mapping):
            raise ValueError("L3 options must be a mapping")
        mode = options.get("read_mode", L3ReadMode.OPTIMISTIC)
        minimum = options.get("tail_probe_min_tokens", 16384)
        if type(minimum) is not int or minimum <= 0 or minimum % SAMPLE:
            raise ValueError(
                "tail_probe_min_tokens must be a positive multiple of 1024"
            )
        try:
            return cls(L3ReadMode(mode), minimum)
        except ValueError as exc:
            raise ValueError(f"Invalid L3 read_mode: {mode!r}") from exc


@dataclass(frozen=True, slots=True)
class L3EventsConfig:
    endpoint: str
    domain: dict[str, str]
    strides: dict[int, int]
    policy: L3ReadPolicy
    replay_endpoint: str | None
    replay_steps: int

    @classmethod
    def parse(
        cls, options: Mapping[str, Any], spec: OffloadingSpec
    ) -> "L3EventsConfig":
        policy = L3ReadPolicy.parse(options)
        width = options.get("index_block_size")
        if type(width) is not int or width <= 0 or SAMPLE % width:
            raise ValueError("L3 index_block_size must divide 1024")

        def required(name: str) -> str:
            value = options.get(name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"L3 requires a nonempty {name}")
            return value

        endpoint = required("event_endpoint")
        domain = {
            name: required(name)
            for name in ("model_id", "layout_key", "storage_domain")
        }
        replay = options.get("replay_endpoint")
        steps = options.get("replay_steps", 16384)
        if replay is not None and (not isinstance(replay, str) or not replay):
            raise ValueError("Invalid L3 replay_endpoint")
        if type(steps) is not int or not 1 <= steps <= 16384:
            raise ValueError("Invalid L3 replay window")
        strides = {
            group.group_id: group.tokens_per_block * spec.blocks_per_chunk
            for group in spec.config.groups
            if group.sliding_window_size_in_chunks is None
        }
        if not strides:
            raise ValueError("L3 requires a full attention group")
        return cls(endpoint, domain, strides, policy, replay, steps)


class L3EventClient:
    """Rank-zero PUB or replayable publisher. Only the tier owner sends events."""

    def __init__(self, config: L3EventsConfig, dp_rank: int):
        self.config = config
        self.publisher: zmq.Socket | ZmqEventPublisher
        if config.replay_endpoint is not None:
            self.publisher = ZmqEventPublisher(
                data_parallel_rank=dp_rank,
                endpoint=config.endpoint,
                replay_endpoint=config.replay_endpoint,
                topic=f"l3/{uuid.uuid4().hex}",
                buffer_steps=config.replay_steps,
                max_queue_size=8192,
            )
        else:
            sock = zmq.Context.instance().socket(zmq.PUB)
            try:
                sock.connect(config.endpoint)
            except BaseException:
                sock.close(linger=0)
                raise
            self.publisher = sock

    @staticmethod
    def publish(pub: zmq.Socket | ZmqEventPublisher, event: dict) -> None:
        if isinstance(pub, ZmqEventPublisher):
            pub.publish(EventBatch(ts=time.time(), events=[event]))
        else:
            pub.send_json(event)

    def send_json(self, event: dict) -> None:
        self.publish(self.publisher, event)

    def close(self) -> None:
        if isinstance(self.publisher, ZmqEventPublisher):
            self.publisher.shutdown()
        else:
            self.publisher.close(linger=0)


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

    policy: L3ReadPolicy = field(default_factory=L3ReadPolicy, kw_only=True)
    state: L3State = field(init=False, default=L3State.INIT)
    initial_hint: int = field(init=False)
    _tail: Future[bool] | None = field(init=False, default=None)
    _tail_pruned: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self.initial_hint = self.hint
        self.repair_eligible = not self.decode and self.initial_hint == 0

    @property
    def mode(self) -> L3ReadMode:
        return self.policy.mode

    def _begin(self) -> None:
        assert self.state is L3State.INIT
        if not self.initial_hint or self.mode is L3ReadMode.PESSIMISTIC:
            self.state = L3State.PROBING
        elif (
            self.mode is L3ReadMode.TAIL_PROBE
            and self.initial_hint >= self.policy.tail_probe_min_tokens
        ):
            self.state = L3State.TAIL_PROBING
        else:
            self.state = L3State.LOADING

    def decide_lookup(
        self,
        ctx: ReqContext,
        key: OffloadKey,
        lookup: AsyncLookupManager,
        client: L3EventClient | None,
        exists: Callable[[list[OffloadKey], ReqContext], list[bool]],
        *,
        cached_only: bool = False,
    ) -> LookupResult | None:
        """None asks the adapter for a normal async lookup, RETRY waits for the tail."""
        if ctx.request_finished or self.decode or self.state is L3State.WRITING:
            return LookupResult.MISS
        end = self.position(ctx, key)
        if self.failed_at is not None and end >= self.failed_at:
            return LookupResult.MISS
        if self.state is L3State.INIT:
            self._begin()
        if self.state is L3State.TAIL_PROBING:
            if client is None or self.initial_hint // SAMPLE > len(self.samples):
                # No publisher or no checkpoint identity: use ordinary I/O.
                self.cancel_tail()
                return None
            if self._tail is None:
                if cached_only:
                    return LookupResult.RETRY
                groups = client.config.strides
                tail = {
                    get_offload_group_idx(k): k
                    for k in ctx.offload_keys_at(self.initial_hint)
                }
                if groups.keys() <= tail.keys():
                    keys = [tail[g] for g in groups]
                    self._tail = lookup.submit_probe(lambda: all(exists(keys, ctx)))
                    self.probes += len(keys)
                    return LookupResult.RETRY
                # No exact end key for this layout. No evidence of eviction.
                self.on_tail_result(None, client)
            elif not self._tail.done():
                return LookupResult.RETRY
            else:
                try:
                    present = self._tail.result()
                except Exception as exc:
                    logger.warning("L3 tail check failed req=%s: %s", ctx.req_id, exc)
                    present = None
                self.on_tail_result(present, client)
        if end <= self.hint and self.mode is not L3ReadMode.PESSIMISTIC:
            self.skipped += 1
            return LookupResult.HIT
        return None

    def on_tail_result(self, present: bool | None, client: L3EventClient) -> None:
        """A tail miss invalidates the hint, not the actual load cursor."""
        assert self.state is L3State.TAIL_PROBING
        self._tail = None
        if present:
            self.state = L3State.LOADING
            return
        self.hint = 0
        self.state = L3State.PROBING
        if present is False:
            self._tail_pruned = True
            sample = self.samples[self.initial_hint // SAMPLE - 1]
            client.send_json(prune_event(client.config.domain, sample))

    def record_probe(self, hits: Sequence[bool]) -> None:
        # Only the lookup worker records I/O. It never drives the state machine
        # or publishes events; duplicate cached lookups do not count as I/O.
        self.probes += len(hits)
        if any(hits):
            self.probe_hit = True

    def on_probe_result(self, found: bool | None) -> bool | None:
        assert self.state in (L3State.PROBING, L3State.LOADING)
        if found:
            # A positive result may also come from a coalesced async probe.
            self.probe_hit = True
            self.state = L3State.LOADING
        return found

    def cancel_tail(self) -> None:
        if self.state is L3State.TAIL_PROBING:
            if self._tail is not None:
                self._tail.cancel()
                self._tail = None
            self.hint = 0
            self.state = L3State.PROBING

    def log_stats(self, req_id: str) -> None:
        logger.info(
            "MockCFS req=%s hint=%d skipped=%d probes=%d failed_at=%s",
            req_id,
            self.hint,
            self.skipped,
            self.probes,
            self.failed_at,
        )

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

    def on_store_finished(
        self,
        ctx: ReqContext,
        keys: Iterable[OffloadKey],
        strides: dict[int, int],
        success: bool,
        domain: dict[str, str],
        publish: Callable[[dict], None] | None,
    ) -> list[int]:
        # There may be no load (cold start, decode, or a full primary hit).
        # Even a failed write ends the read-repair phase.
        if ctx.request_finished:
            self.cancel_tail()
        assert self.state is not L3State.TAIL_PROBING
        self.state = L3State.WRITING
        self.repair_eligible = False
        if not success:
            return []
        delta = self._confirm(ctx, keys, strides)
        if delta and publish is not None:
            publish(stored_event(domain, delta))
        return delta

    def stored(
        self, ctx: ReqContext, keys: Iterable[OffloadKey], strides: dict[int, int]
    ) -> list[int]:
        return self.on_store_finished(ctx, keys, strides, True, {}, None)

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

    def on_load_finished(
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
        if ctx.request_finished or self.state is L3State.WRITING:
            # A late load ACK must not borrow evidence from acknowledged writes.
            return
        assert self.state is not L3State.TAIL_PROBING
        # A promotion can also be supplied from a shared positive lookup.
        self.state = L3State.LOADING
        accepted = keys if result.success else result.successful_keys or ()
        if not result.success:
            seen = set(accepted)
            end = min(self.position(ctx, k) for k in keys if k not in seen)
            broken = self.truncate(end)
            already_pruned = (
                self._tail_pruned
                and (end - 1) // SAMPLE == self.initial_hint // SAMPLE - 1
            )
            if (
                missing
                and broken is not None
                and publish is not None
                and not already_pruned
            ):
                publish(prune_event(domain, broken))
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

    # Compatibility with the Phase 13B promotion callback.
    finish_load = on_load_finished


def prune_event(domain: dict[str, str], sample: int) -> dict:
    return {
        **domain,
        "type": "L3_PRUNE_FROM",
        "broken_coarse_seq_hash": sample,
        "ts_ms": time.time_ns() // 1_000_000,
    }


def stored_event(domain: dict[str, str], delta: list[int]) -> dict:
    return {
        **domain,
        "type": "L3_STORED",
        "coarse_seq_hashes": delta,
        "ts_ms": time.time_ns() // 1_000_000,
    }
