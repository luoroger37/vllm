# SPDX-License-Identifier: Apache-2.0
"""L3 index protocol, nonblocking read policy and durable event publication."""

import math
import time
import uuid
from collections import Counter, OrderedDict, deque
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
from vllm.v1.kv_offload.tiering.async_lookup import (
    AsyncLookupManager,
    LookupBatch,
    LookupVerdict,
)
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
    READ_CLOSED = auto()
    WRITING = auto()


class BreakerState(Enum):
    NORMAL = auto()
    GUARDED = auto()
    CIRCUIT_OPEN = auto()
    HALF_OPEN = auto()


@dataclass(frozen=True, slots=True)
class AdaptiveConfig:
    window: int = 32
    short_rate: float = 0.25
    recovery_rate: float = 0.05
    error_limit: int = 3
    cooldown_s: float = 5.0

    @classmethod
    def parse(cls, value: object) -> "AdaptiveConfig | None":
        if value is None or value is False:
            return None
        if value is True:
            return cls()
        if (
            not isinstance(value, dict)
            or value.keys() - cls.__dataclass_fields__.keys()
        ):
            raise ValueError("adaptive expects a bool or known controller settings")
        config = cls(**value)
        if any(
            type(x) is not int or x < 1 for x in (config.window, config.error_limit)
        ):
            raise ValueError(
                "adaptive window and error_limit must be positive integers"
            )
        if (
            any(
                type(x) not in (float, int) or not math.isfinite(x)
                for x in (config.short_rate, config.recovery_rate, config.cooldown_s)
            )
            or not 0 <= config.recovery_rate < config.short_rate <= 1
            or config.cooldown_s <= 0
        ):
            raise ValueError("invalid adaptive thresholds")
        return config


class L3Controller:
    """One per worker. The tier manager lock serializes admission and completion."""

    def __init__(self, config: AdaptiveConfig):
        self.config = config
        self.state = BreakerState.NORMAL
        self.epoch = 0
        self._window: deque[bool] = deque(maxlen=config.window)
        self._errors = 0
        self._retry_at = 0.0
        self.counters: Counter[str] = Counter()

    def _move(self, target: BreakerState) -> None:
        self.counters[f"{self.state.name}->{target.name}"] += 1
        self.epoch += 1
        self.state = target
        self._window.clear()
        self._errors = 0
        if target is BreakerState.CIRCUIT_OPEN:
            self._retry_at = time.monotonic() + self.config.cooldown_s
        logger.info("L3 adaptive transition state=%s epoch=%d", target.name, self.epoch)

    def admit(self) -> L3ReadMode | None:
        if self.state is BreakerState.NORMAL:
            return L3ReadMode.OPTIMISTIC
        if self.state is BreakerState.GUARDED:
            return L3ReadMode.TAIL_PROBE
        if (
            self.state is BreakerState.CIRCUIT_OPEN
            and time.monotonic() >= self._retry_at
        ):
            self._move(BreakerState.HALF_OPEN)
            return L3ReadMode.PESSIMISTIC
        self.counters["bypassed"] += 1
        return None

    def complete(self, epoch: int, *, error: bool, observed: bool, short: bool) -> None:
        """One observation per request. Ignore completions from older epochs."""
        if epoch != self.epoch:
            self.counters["stale"] += 1
            return
        self.counters[
            "errors" if error else "observed" if observed else "unobserved"
        ] += 1
        if self.state is BreakerState.HALF_OPEN:
            self._move(
                BreakerState.GUARDED
                if observed and not error
                else BreakerState.CIRCUIT_OPEN
            )
            return
        if error:
            self._errors += 1
            if self._errors >= self.config.error_limit:
                self._move(BreakerState.CIRCUIT_OPEN)
            return
        if not observed:
            return
        self._errors = 0
        self.counters["short_reads"] += int(short)
        self._window.append(short)
        if len(self._window) == self.config.window:
            rate = sum(self._window) / self.config.window
            if self.state is BreakerState.NORMAL and rate >= self.config.short_rate:
                self._move(BreakerState.GUARDED)
            elif (
                self.state is BreakerState.GUARDED and rate <= self.config.recovery_rate
            ):
                self._move(BreakerState.NORMAL)


@dataclass(frozen=True, slots=True)
class L3ReadPolicy:
    mode: L3ReadMode = L3ReadMode.OPTIMISTIC
    tail_probe_min_tokens: int = 16384
    tail_probe_points: int = 1
    adaptive: AdaptiveConfig | None = None

    def checkpoints(self, hint: int) -> tuple[int, ...]:
        """Pin 8K for long prompts. Always include the tail."""
        n = hint // SAMPLE
        count = min(n, self.tail_probe_points)
        points = [n * i // count for i in range(1, count)]
        if points and n >= 16:
            points[0] = 8
        return (*(x * SAMPLE for x in points), hint)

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
        points = options.get("tail_probe_points", 1)
        if type(points) is not int or points not in (1, 2, 3):
            raise ValueError("tail_probe_points must be 1, 2 or 3")
        adaptive = AdaptiveConfig.parse(options.get("adaptive"))
        try:
            return cls(L3ReadMode(mode), minimum, points, adaptive)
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
    prune_capacity: int = 4096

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
        capacity = options.get("prune_capacity", 4096)
        if type(capacity) is not int or not 1 <= capacity <= 65536:
            raise ValueError("prune_capacity must be in [1, 65536]")
        return cls(endpoint, domain, strides, policy, replay, steps, capacity)


class L3EventClient:
    """Rank-zero PUB or replayable publisher. Only the tier owner sends events."""

    def __init__(self, config: L3EventsConfig, dp_rank: int):
        self.config = config
        adaptive = config.policy.adaptive
        self.controller = L3Controller(adaptive) if adaptive is not None else None
        self._prunes: OrderedDict[int, float] = OrderedDict()
        self.counters: Counter[str] = Counter()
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
        if event["type"] == "L3_PRUNE_FROM":
            key = event["broken_coarse_seq_hash"]
            now = time.monotonic()
            if key in self._prunes and now - self._prunes[key] < 1:
                self.counters["suppressed"] += 1
                return
            self.publish(self.publisher, event)
            self._prunes[key] = now
            self._prunes.move_to_end(key)
            if len(self._prunes) > self.config.prune_capacity:
                self._prunes.popitem(last=False)
                self.counters["evicted"] += 1
            self.counters["pruned"] += 1
        else:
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
    skipped: int = 0
    probes: int = 0
    repair_eligible: bool = field(init=False)
    probe_hit: bool = False

    policy: L3ReadPolicy = field(default_factory=L3ReadPolicy, kw_only=True)
    state: L3State = field(init=False, default=L3State.INIT)
    initial_hint: int = field(init=False)
    _tail: Future[tuple[bool, ...]] | None = field(init=False, default=None)
    _first_prune: int | None = field(init=False, default=None)
    invalid_transitions: int = field(init=False, default=0)
    _controller: L3Controller | None = field(init=False, default=None)
    _epoch: int = field(init=False, default=0)
    _effective: L3ReadMode | None = field(init=False, default=None)
    _error: bool = field(init=False, default=False)
    _short: bool = field(init=False, default=False)
    _observed: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self.initial_hint = self.hint
        self.repair_eligible = not self.decode and self.initial_hint == 0

    @property
    def mode(self) -> L3ReadMode:
        return self._effective or self.policy.mode

    @property
    def read_closed(self) -> bool:
        return self.state in (L3State.READ_CLOSED, L3State.WRITING)

    def reject_transition(self, action: str) -> None:
        self.invalid_transitions += 1
        logger.warning("L3 rejected %s in %s", action, self.state.name)

    def close_reads(self, *, error: bool = False) -> None:
        if self.read_closed:
            return
        self.cancel_tail()
        self.repair_eligible = False
        self.state = L3State.READ_CLOSED
        if self._controller is not None:
            self._controller.complete(
                self._epoch,
                error=self._error or error,
                short=self._short,
                observed=self._observed,
            )
            self._controller = None

    def _begin(self, client: L3EventClient | None) -> None:
        if self.state is not L3State.INIT:
            self.reject_transition("begin")
            return
        if client is not None and client.controller is not None:
            self._effective = client.controller.admit()
            if self._effective is None:
                self.close_reads()
                return
            self._controller = client.controller
            self._epoch = client.controller.epoch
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
        """None requests a full lookup. RETRY waits for sampling."""
        if ctx.request_finished:
            self.close_reads()
        if self.decode or self.read_closed:
            return LookupResult.MISS
        end = self.position(ctx, key)
        if self.failed_at is not None and end >= self.failed_at:
            return LookupResult.MISS
        if self.state is L3State.INIT:
            self._begin(client)
            if self.read_closed:
                return LookupResult.MISS
        if self.state is L3State.TAIL_PROBING:
            if client is None or self.initial_hint // SAMPLE > len(self.samples):
                self.cancel_tail()
                return None
            if self._tail is None:
                if cached_only:
                    return LookupResult.RETRY
                groups = client.config.strides
                keys = []
                for point in self.policy.checkpoints(self.initial_hint):
                    full = {
                        get_offload_group_idx(k): k for k in ctx.offload_keys_at(point)
                    }
                    if not groups.keys() <= full.keys():
                        # Incomplete local layout is not evidence of eviction.
                        self.cancel_tail()
                        return None
                    keys.extend(full[g] for g in groups)
                self._tail = lookup.submit_probe(lambda: tuple(exists(keys, ctx)))
                self.probes += len(keys)
                return LookupResult.RETRY
            if not self._tail.done():
                return LookupResult.RETRY
            try:
                hits = self._tail.result()
            except Exception as exc:
                logger.warning("L3 sample probe failed req=%s: %s", ctx.req_id, exc)
                self.on_tail_result(None, client)
            else:
                width = len(client.config.strides)
                points = self.policy.checkpoints(self.initial_hint)
                if len(hits) != len(points) * width or any(
                    type(h) is not bool for h in hits
                ):
                    self.on_tail_result(None, client)
                else:
                    gap = next(
                        (points[i // width] for i, h in enumerate(hits) if not h), None
                    )
                    self.on_tail_result(gap is None, client, gap)
        if end <= self.hint and self.mode is not L3ReadMode.PESSIMISTIC:
            self.skipped += 1
            return LookupResult.HIT
        return None

    def _prune(
        self, end: int, domain: dict[str, str], publish: Callable[[dict], None]
    ) -> None:
        index = (end - 1) // SAMPLE
        if self._first_prune is not None and index >= self._first_prune:
            return
        if 0 <= index < len(self.samples):
            self._first_prune = index
            publish(prune_event(domain, self.samples[index]))

    def on_tail_result(
        self, present: bool | None, client: L3EventClient, gap: int | None = None
    ) -> None:
        """Failure of a sample drops the hint, never the actual load cursor."""
        if self.state is not L3State.TAIL_PROBING:
            self.reject_transition("tail")
            return
        self._tail = None
        if present:
            self.state = L3State.LOADING
            return
        self.hint = 0
        self.state = L3State.PROBING
        if present is False:
            self._observed = True
            self._prune(
                gap or self.initial_hint, client.config.domain, client.send_json
            )
        else:
            self._error = True

    def record_probe(self, hits: Sequence[bool]) -> None:
        if not self.read_closed:
            self.probes += len(hits)
            self.probe_hit |= any(hits)

    def on_probe_result(
        self,
        found: LookupVerdict | bool | None,
        ctx: ReqContext | None = None,
        key: OffloadKey | None = None,
        client: L3EventClient | None = None,
    ) -> bool | None:
        if self.state not in (L3State.PROBING, L3State.LOADING):
            self.reject_transition("probe")
            return False
        if found is None:
            return None
        verdict = LookupVerdict.parse(found)
        if verdict is LookupVerdict.ERROR:
            self._error = True
            return False
        self._observed = True
        if verdict is LookupVerdict.HIT:
            self.probe_hit = True
            self.state = L3State.LOADING
            return True
        if (
            self.initial_hint
            and client is not None
            and ctx is not None
            and key is not None
            and get_offload_group_idx(key) in client.config.strides
        ):
            end = self.position(ctx, key)
            if end <= self.initial_hint:
                self._prune(end, client.config.domain, client.send_json)
        return False

    def cancel_tail(self) -> None:
        if self.state is L3State.TAIL_PROBING:
            if self._tail is not None:
                self._tail.cancel()
                self._tail = None
            self.hint = 0
            self.state = L3State.PROBING

    def position(self, ctx: ReqContext, key: OffloadKey) -> int:
        end = ctx.get_offload_key_position(key)
        if end is None:
            raise ValueError("offload key has no token position")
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
        # Even a failed write ends read repair.
        if self.state is L3State.TAIL_PROBING and not ctx.request_finished:
            self.reject_transition("store")
            return []
        self.close_reads()
        self.state = L3State.WRITING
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
            # Only an ACK for the missing page can lift a short-read bound.
            # Publication still waits for all groups to be contiguous below.
            if self.state is L3State.WRITING and end == self.failed_at:
                self.failed_at = None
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
            if ctx.prompt_tokens is None:
                self.reject_transition("decode without prompt")
                return []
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
        if ctx.request_finished:
            self.close_reads()
        if self.read_closed:
            return
        if self.state is L3State.TAIL_PROBING:
            self.reject_transition("load")
            return
        self.state = L3State.LOADING
        accepted = keys if result.success else result.successful_keys or ()
        self._observed |= result.success or missing
        if not result.success:
            self._error |= not missing
            self._short |= missing
            seen = set(accepted)
            end = min(
                (self.position(ctx, k) for k in keys if k not in seen), default=None
            )
            if end is None:
                self.reject_transition("inconsistent load")
                return
            self.truncate(end)
            if missing and publish is not None:
                self._prune(end, domain, publish)
        if not accepted:
            return
        # Direct reads also advance the durable cursor for later append ACKs.
        # Only newly completed, contiguous 1K groups strictly before a gap count.
        delta = self._confirm(ctx, accepted, strides)
        if self.repair_eligible and self.probe_hit and delta and publish is not None:
            publish(stored_event(domain, delta))


def record_l3_probe(batch: LookupBatch) -> None:
    """Account for the originating request under the same lock as decide_lookup."""
    state = batch.context.get_state(L3Request)
    if (
        state is not None
        and not batch.context.request_finished
        and not state.read_closed
    ):
        state.probes += len(batch.entries)
        # A shared HIT is committed only when consumed by its request.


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
