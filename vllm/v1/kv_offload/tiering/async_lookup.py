# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AsyncLookupManager: per-tier async lookup manager for secondary tier
existence checks.

Each secondary tier that wants non-blocking lookups composes its own
AsyncLookupManager instance internally.  The manager maintains lookup
state and uses a background thread to execute batch_lookup() calls.

Locking design
--------------
There is no explicit lock.  Thread safety is achieved by ownership:

* _lookup_state and _lookup_batch are owned by whichever thread holds the
  OffloadingManager lock.  lookup(), flush(), and cleanup() read and write
  them directly.  That is usually the scheduler thread, but a tier reached
  through ParentManager -- a peer lookup fanning out from another tier, say --
  can arrive on the tiering manager's tier-poll thread instead.  Both hold
  the manager lock, so the accesses stay serialized.

* _lookup_queue is written by the scheduler (flush → put_nowait, one item
  per step, plus uncached one-shot probes) and read by the background
  thread (get). A Future carries each one-shot verdict back to the owner.

* _pending_results is written by the background thread (put) and read by
  the scheduler (get_nowait inside drain_results).  queue.SimpleQueue is
  thread-safe by design.

lookup() accumulates new keys in _lookup_batch without touching the queue.
flush() is called once per step from the tier's on_schedule_end(), posting
the entire batch as a single queue item so the background thread sees one
batch per step.
Results are drained on the first lookup after each flush, at flush(), and
after worker shutdown. In-flight lookups with no remaining request references
are retained until their results are drained, allowing new requests to share
the same probe.
"""

import queue
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterable
from concurrent.futures import Future
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Generic, TypeVar

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import OffloadKey, ReqContext

logger = init_logger(__name__)


class LookupVerdict(Enum):
    HIT = auto()
    CONFIRMED_MISS = auto()
    ERROR = auto()

    @classmethod
    def parse(cls, value: "LookupVerdict | bool") -> "LookupVerdict":
        if isinstance(value, cls):
            return value
        if type(value) is not bool:
            raise ValueError("invalid lookup verdict")
        return cls.HIT if value else cls.CONFIRMED_MISS


_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class LookupBatch:
    context: ReqContext
    entries: tuple[tuple[OffloadKey, int, LookupVerdict], ...]


class LookupStage(Enum):
    """Lifecycle stage of a lookup probe."""

    PENDING = auto()  # Accumulated in _lookup_batch, but not yet submitted.
    IN_FLIGHT = auto()  # Submitted to the worker, but not yet resolved.
    RESOLVED = auto()  # A final verdict has been applied to the state.


@dataclass(slots=True)
class LookupState:
    generation: int
    stage: LookupStage = LookupStage.PENDING
    result: LookupVerdict | None = None
    request_ids: set[str] = field(default_factory=set)  # requests asking for the lookup


@dataclass(slots=True)
class _Probe(Generic[_T]):
    check: Callable[[], _T]
    result: Future[_T]


class AsyncLookupManager(ABC):
    """Per-tier async lookup manager for secondary tier existence checks.

    Each secondary tier that wants non-blocking lookups composes its own
    AsyncLookupManager instance internally. The manager maintains lookup
    state (cache, queue) and uses a background thread to execute the actual
    batch_lookup() calls.

    Subclasses implement only batch_lookup() — all queue management,
    state tracking, and result delivery is provided by this base class.

    The owning tier delegates its lookup(), on_schedule_end(), and
    on_request_finished() to this manager:
      - lookup() → drain_results() + lookup state check
      - on_schedule_end() → flush()
      - on_request_finished() → cleanup()
    """

    def __init__(
        self,
        tier_type: str,
        *,
        max_outstanding_keys: int | None = None,
        context_independent: bool = False,
    ) -> None:
        if max_outstanding_keys is not None and max_outstanding_keys <= 0:
            raise ValueError("max_outstanding_keys must be positive")
        self._tier_type = tier_type
        self._max_outstanding_keys = max_outstanding_keys
        self._outstanding_keys = 0
        self._context_independent = context_independent

        # key → LookupState; owned by the tier's serialized control plane.
        self._lookup_state: dict[OffloadKey, LookupState] = {}
        # req_id → keys looked up by that request (reverse index for cleanup).
        self._req_keys: dict[str, set[OffloadKey]] = {}
        # Results from an older state must not be applied after cleanup removes
        # and recreates a key.
        self._next_generation = 0

        # Accumulates (key, req_context, generation) triples during lookup().
        # Flushed as one queue item per step by flush().
        self._lookup_batch: list[tuple[OffloadKey, ReqContext, int]] = []

        # Scheduler → worker: one full step's batch per item.
        # None is used as a shutdown sentinel.
        self._lookup_queue: queue.SimpleQueue[
            list[tuple[OffloadKey, ReqContext, int]] | _Probe[Any] | None
        ] = queue.SimpleQueue()

        # Worker → scheduler: completed result batches.
        self._pending_results: queue.SimpleQueue[tuple[LookupBatch, ...]] = (
            queue.SimpleQueue()
        )
        self.invalid_transitions = 0
        self._need_to_drain: bool = False
        self._completion_event: threading.Event | None = None

        self._thread = threading.Thread(
            target=self._worker,
            name=f"vllm_offloading_lookup_{tier_type}",
            daemon=True,
        )
        self._thread.start()

    @abstractmethod
    def batch_lookup(
        self, keys: list[OffloadKey], req_context: ReqContext
    ) -> Iterable[LookupVerdict | bool]:
        """Check whether a batch of blocks exist in this tier.

        Called from the worker thread — must be synchronous and must not
        touch the primary tier or scheduler state.

        Legacy tiers may return bools. Indexed tiers distinguish errors from absence.
        """
        ...

    # ------------------------------------------------------------------
    # Scheduler-thread API
    # ------------------------------------------------------------------

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> bool | None:
        verdict = self.lookup_verdict(key, req_context)
        return None if verdict is None else verdict is LookupVerdict.HIT

    def lookup_verdict(
        self, key: OffloadKey, req_context: ReqContext
    ) -> LookupVerdict | None:
        """None is pending. Backpressure never proves a missing key."""
        if self._need_to_drain:
            self.drain_results()
            self._need_to_drain = False
        req_id = req_context.req_id
        state = self._lookup_state.get(key)
        if state is None:
            if (
                self._max_outstanding_keys is not None
                and self._outstanding_keys >= self._max_outstanding_keys
            ):
                return LookupVerdict.ERROR
            state = LookupState(generation=self._next_generation)
            self._next_generation += 1
            self._outstanding_keys += 1
            self._lookup_state[key] = state
            self._lookup_batch.append((key, req_context, state.generation))
        state.request_ids.add(req_id)
        self._req_keys.setdefault(req_id, set()).add(key)
        return state.result

    def flush(self) -> None:
        """Post this step's accumulated keys to the worker thread.

        Called once per step from on_schedule_end() after all lookup() calls
        are done. The worker receives the full batch and processes it during
        the model-execution window, maximising time available before the next
        step's drain_results(). Also drains completed lookups when there
        are no new keys to submit.
        """
        self.drain_results()
        self._need_to_drain = True
        batch = self._lookup_batch
        self._lookup_batch = []
        in_flight_batch = []
        for key, req_context, generation in batch:
            state = self._lookup_state.get(key)
            if state is None or state.generation != generation:
                continue
            if state.stage is not LookupStage.PENDING:
                self._reject_transition(state)
                continue
            state.stage = LookupStage.IN_FLIGHT
            in_flight_batch.append((key, req_context, generation))
        if in_flight_batch:
            self._lookup_queue.put(in_flight_batch)

    def submit_probe(self, check: Callable[[], _T]) -> Future[_T]:
        """Run one request-local check without populating the shared key cache."""
        result: Future[_T] = Future()
        self._lookup_queue.put(_Probe(check, result))
        return result

    def notify_on_completion(self, event: threading.Event) -> None:
        """Wake the owner after the worker publishes a batch."""
        self._completion_event = event

    def cached_result(self, key: OffloadKey) -> bool | None:
        verdict = self.cached_verdict(key)
        return None if verdict is None else verdict is LookupVerdict.HIT

    def cached_verdict(self, key: OffloadKey) -> LookupVerdict | None:
        state = self._lookup_state.get(key)
        return state.result if state is not None else None

    def _reject_transition(self, state: LookupState) -> None:
        self.invalid_transitions += 1
        logger.warning(
            "Rejected duplicate lookup transition generation=%d stage=%s",
            state.generation,
            state.stage.name,
        )

    def on_batch_result(self, batch: LookupBatch) -> None:
        """Optional owner-side accounting, once per physical batch."""
        return None

    def drain_results(self) -> None:
        """Serialized by the tier manager lock, including request accounting."""
        while True:
            try:
                batches = self._pending_results.get_nowait()
            except queue.Empty:
                break
            for batch in batches:
                applied = False
                for key, generation, verdict in batch.entries:
                    state = self._lookup_state.get(key)
                    if state is None or state.generation != generation:
                        continue
                    if state.stage is not LookupStage.IN_FLIGHT:
                        self._reject_transition(state)
                        continue
                    self._outstanding_keys -= 1
                    if not state.request_ids:
                        del self._lookup_state[key]
                        continue
                    state.result = verdict
                    state.stage = LookupStage.RESOLVED
                    applied = True
                if applied:
                    self.on_batch_result(batch)

    def mark_miss(self, keys: Collection[OffloadKey]) -> None:
        """Force the cached verdict for ``keys`` to False after a failed load, so
        the scheduler stops re-issuing the doomed promotion (livelock, #49176).
        Keys with no cached entry are skipped, and so are keys whose entry is
        a newer probe still PENDING or IN_FLIGHT: its own result will land,
        and forcing it to RESOLVED here would violate ownership in
        flush() / drain_results() on the scheduler thread."""
        for key in keys:
            state = self._lookup_state.get(key)
            if state is not None and state.stage is LookupStage.RESOLVED:
                state.result = LookupVerdict.ERROR

    def cleanup(self, req_id: str) -> None:
        """Release request references, retaining in-flight lookups.

        Called from the tier's on_request_finished(). Uses the reverse
        index to visit only keys associated with this request.
        """
        for key in self._req_keys.pop(req_id, ()):
            state = self._lookup_state[key]
            state.request_ids.discard(req_id)
            if not state.request_ids and state.stage is not LookupStage.IN_FLIGHT:
                if state.stage is LookupStage.PENDING:
                    self._outstanding_keys -= 1
                del self._lookup_state[key]

    def shutdown(self) -> None:
        """Stop the worker thread and drain completed lookups."""
        self._lookup_queue.put(None)  # unblock _worker from _lookup_queue.get()
        self._thread.join()
        self.drain_results()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _worker(self) -> None:
        while True:
            pending = self._lookup_queue.get()
            if pending is None:
                break

            self._process_lookup(pending)
            # Queue.get() blocks before assigning the next item. Drop this one
            # and let the per-batch locals go out of scope before waiting.
            del pending

    def _process_lookup(
        self, pending: list[tuple[OffloadKey, ReqContext, int]] | _Probe[Any]
    ) -> None:
        if isinstance(pending, _Probe):
            if pending.result.set_running_or_notify_cancel():
                try:
                    hit = pending.check()
                except Exception as exc:
                    # Deliver I/O errors to the owner, distinct from a miss.
                    pending.result.set_exception(exc)
                else:
                    pending.result.set_result(hit)
                if self._completion_event is not None:
                    self._completion_event.set()
            return

        batches: dict[str | None, tuple[ReqContext, list[tuple[OffloadKey, int]]]] = {}
        for key, req_context, generation in pending:
            batch_id = None if self._context_independent else req_context.req_id
            if batch_id not in batches:
                batches[batch_id] = (req_context, [])
            batches[batch_id][1].append((key, generation))

        if not batches:
            return

        results: list[LookupBatch] = []
        for req_context, entries in batches.values():
            keys = [key for key, _ in entries]
            try:
                hits = [
                    LookupVerdict.parse(hit)
                    for hit in self.batch_lookup(keys, req_context)
                ]
                if len(hits) != len(keys):
                    raise ValueError("batch_lookup returned an incomplete result")
            except Exception as exc:
                logger.warning(
                    "batch_lookup failed on tier %s for %d keys: %s",
                    self._tier_type,
                    len(keys),
                    exc,
                )
                hits = [LookupVerdict.ERROR] * len(keys)

            results.append(
                LookupBatch(
                    req_context,
                    tuple(
                        (key, generation, hit)
                        for (key, generation), hit in zip(entries, hits, strict=True)
                    ),
                )
            )

        # Post the entire batch as one item — no lock needed.
        if results:
            self._pending_results.put(tuple(results))
            if self._completion_event is not None:
                self._completion_event.set()
