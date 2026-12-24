# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Optional EIC secondary tier for identically laid out Prefill pools."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import threading
import time
from _thread import LockType
from collections.abc import Callable, Collection, Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from ctypes import PyDLL, addressof, c_size_t, c_ubyte, c_uint32, c_void_p
from dataclasses import dataclass, field
from importlib.util import find_spec
from itertools import batched
from queue import Empty, SimpleQueue
from typing import Any, ClassVar

import torch

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    Medium,
    OffloadingSpec,
    OffloadKey,
    ReqContext,
    get_offload_block_hash,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.tiering.async_lookup import AsyncLookupManager, LookupVerdict
from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    RequestOffloadingContext,
    ScheduleEndContext,
    SecondaryTierManager,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.eic_page import EicPageChunks, EicPageLayout
from vllm.v1.kv_offload.tiering.host_budget import HostByteBudget, HostByteLease
from vllm.v1.kv_offload.tiering.l3 import (
    L3EventClient,
    L3EventsConfig,
    L3Request,
    record_l3_probe,
)

logger = init_logger(__name__)

_CHECKSUM_BYTES = hashlib.sha256().digest_size
_CRC32C = struct.Struct(">I")
_EMPTY_CHECKSUM = bytes(_CHECKSUM_BYTES)
_COMMIT_BYTES = 2 * _CHECKSUM_BYTES
_READ_BYTES_PER_SECOND = 900_000_000
_H2D_BYTES_PER_SECOND = 40_000_000_000
_READ_SETUP_SECONDS = 0.10
_BOUNDED_REPLAY_TOKENS = 134
_WRITE_COOLDOWN_SECONDS = 1.0


def _payload_checksum(key: str, payload: memoryview) -> bytes:
    digest = hashlib.sha256(key.encode())
    digest.update(payload)
    return digest.digest()


def _load_native_crc32c() -> Callable[[int, int, int], int] | None:
    # The pinned C wheel rejects memoryview at its Python boundary. Its public
    # crc32c_extend C entry point accepts a pointer into our registered buffer.
    # Keep the GIL across each short span call. Releasing it per span makes
    # the four RDMA lanes contend on reacquisition throughout a page batch.
    extension = find_spec("google_crc32c._crc32c")
    if extension is not None and extension.origin is not None:
        try:
            extend = PyDLL(extension.origin).crc32c_extend
        except (OSError, AttributeError) as exc:
            logger.warning("EIC direct CRC32C unavailable: %s", exc)
        else:
            extend.argtypes = (c_uint32, c_void_p, c_size_t)
            extend.restype = c_uint32
            return extend
    return None


@dataclass
class _EicClient:
    storage: Any
    lock: LockType = field(default_factory=threading.Lock)


@dataclass
class _EicLane:
    client: _EicClient
    staging: torch.Tensor
    view: memoryview


@dataclass(frozen=True)
class _EicReadWindow:
    started: float
    deadline: float


@dataclass
class _EicReadProgress:
    acquire_by: float | None = None
    keys: list[OffloadKey] = field(default_factory=list)
    lock: LockType = field(default_factory=threading.Lock)


@dataclass
class _EicReadState:
    active_job: int | None = None
    missing: set[OffloadKey] = field(default_factory=set)
    first_gap: int | None = None


@dataclass
class _EicResult(JobResult):
    # A verified storage gap, unlike timeouts, cancellations or admission errors.
    missing: bool = False


class _EicLookup(AsyncLookupManager):
    def __init__(self, tier: EicTierManager, max_outstanding_keys: int):
        self._tier = tier
        super().__init__(
            tier_type=tier.tier_type,
            max_outstanding_keys=max_outstanding_keys,
            context_independent=not tier._read_recompute_tokens_per_second
            and tier._l3_pub is None,
        )

    on_batch_result = staticmethod(record_l3_probe)

    def check_tail(self, keys: list[OffloadKey], ctx: ReqContext) -> list[bool]:
        # One request-local RPC even for replicated objects and a small
        # ordinary lookup batch limit. Coalesce groups sharing one page.
        tier = self._tier
        window = ctx.get_state(_EicReadWindow)
        deadline = window.deadline if window else tier._deadline(tier._read_timeout_ms)
        if tier._page_layout is not None:
            choices = [(tier._page_key(get_offload_block_hash(k)),) for k in keys]
        else:
            replicas = (False, True) if tier._deduplicate else (False,)
            choices = [tuple(tier._storage_key(k, r) for r in replicas) for k in keys]
        names = list(dict.fromkeys(n for row in choices for n in row))
        hits = tier._exist_names(names, tier._lookup_client, deadline)
        by_name = dict(zip(names, hits, strict=True))
        return [any(by_name[n] for n in row) for row in choices]

    def batch_lookup(
        self, keys: list[OffloadKey], req_context: ReqContext
    ) -> tuple[LookupVerdict, ...]:
        window = req_context.get_state(_EicReadWindow)
        deadline = window.deadline if window else None
        if self._tier._l3_pub is not None:
            hits = self._tier.exists(keys, deadline, strict=True)
        else:
            hits = self._tier.exists(keys, deadline)
        return tuple(LookupVerdict.parse(hit) for hit in hits)


class EicAdminOperations:
    """Call SDK administration methods on a caller-owned, initialized client.

    The caller controls the SDK options, namespace, and client lifetime.
    SDK return codes and outcomes are passed through, including partial failures.
    """

    def __init__(self, client: Any, sdk: Any):
        self._client = client
        self._sdk = sdk

    def _call(self, name: str, *args: Any) -> Any:
        method = getattr(self._client, name, None)
        if method is None:
            raise NotImplementedError(f"EIC SDK does not export {name}")
        return method(*args)

    def mdel(self, keys: Any, option: Any = None) -> Any:
        return self._call("mdel", keys, option)

    def mexpire(self, keys: Any, ttl_seconds: int, option: Any = None) -> Any:
        method = getattr(self._client, "mexpire", None)
        if method is not None:
            return method(keys, ttl_seconds, option)

        # SDK 1.7.3 exposes mexpire on the native adapter without a
        # corresponding Python Client method.
        native = getattr(self._client, "obj", None)
        method = getattr(native, "mexpire", None)
        if method is None or not hasattr(self._sdk, "ExpireOutcome"):
            raise NotImplementedError("EIC SDK does not export mexpire")
        if option is None:
            if not hasattr(self._sdk, "ExpireOption"):
                raise NotImplementedError("EIC SDK does not export ExpireOption")
            option = self._sdk.ExpireOption()
        outcome = self._sdk.ExpireOutcome()
        status = method(keys, ttl_seconds, option, outcome)
        return status, outcome

    def mttl(self, keys: Any, option: Any = None) -> Any:
        return self._call("mttl", keys, option)

    def stat_cluster(self, option: Any = None) -> Any:
        return self._call("stat_cluster", option)

    def create_keyset(self, name: str, option: Any = None) -> Any:
        return self._call("create_keyset", name, option)

    def get_keyset(self, name: str, option: Any = None) -> Any:
        return self._call("get_keyset", name, option)

    def exist_keyset(self, name: str, option: Any = None) -> Any:
        return self._call("exist_keyset", name, option)

    def delete_keyset(self, name: str, option: Any = None) -> Any:
        return self._call("delete_keyset", name, option)

    def modify_keyset(self, name: str, option: Any = None) -> Any:
        return self._call("modify_keyset", name, option)

    def list_keysets(self, option: Any = None) -> Any:
        return self._call("list_keysets", option)

    def list_keys_in_keyset(self, option: Any = None) -> Any:
        return self._call("list_keys_in_keyset", option)


class EicTierManager(SecondaryTierManager):
    """Store complete host chunks under an engine-independent content key.

    Each chunk includes the layout supplied by the primary tier. An object
    is written in one SDK call so there is no separately published manifest.
    Bound the size of registered Host memory independently of the host cache.
    The primary tier owns slot lifetime until a terminal JobResult.
    """

    medium: ClassVar[Medium] = Medium.STORAGE

    def __init__(
        self,
        offloading_spec: OffloadingSpec,
        primary_kv_view: memoryview,
        tier_type: str,
        endpoint: str,
        instance: str,
        namespace: str,
        domain: str,
        model_digest: str,
        layout_digest: str,
        flags_file: str,
        log_dir: str,
        ttl_seconds: int,
        batch_chunks: int = 8,
        max_queued_jobs: int = 64,
        max_store_pages_per_job: int = 0,
        cuda_id: int = 0,
        deduplicate_replicated_groups: bool = False,
        backpressure_detector: BackpressureDetector | None = None,
        read_lanes: int = 0,
        read_timeout_ms: int = 0,
        read_recompute_tokens_per_second: int = 0,
        read_min_prompt_tokens: int = 0,
        write_timeout_ms: int = 0,
        max_lookup_keys: int = 32768,
        store_min_prompt_tokens: int = 0,
        atomic_page_publish: bool = False,
        canonical_replicated_pages: bool = False,
        host_byte_budget_bytes: int = 0,
        host_byte_budget_name: str = "",
        protocol_version: str = "legacy",
        checksum_mode: str = "none",
        lookup_batch_keys: int = 1024,
        endpoint_type: str = "fixed_list",
        zero_copy_pages: bool = False,
        l3_events: dict[str, Any] | None = None,
        max_pending_read_jobs: int = 0,
        read_queue_wait_ms: int = 0,
    ) -> None:
        super().__init__(
            offloading_spec, primary_kv_view, tier_type, backpressure_detector
        )
        self.locality = Locality.REMOTE
        if not re.fullmatch(r"[a-z0-9-]{1,48}", domain) or not all(
            re.fullmatch(r"[a-f0-9]{64}", digest)
            for digest in (model_digest, layout_digest)
        ):
            raise ValueError("EIC requires a bounded domain and model/layout digests")
        direct_pages = protocol_version == "v5"
        max_batch = 256 if direct_pages else 64
        max_lanes = 8 if direct_pages else 2
        if not 0 < ttl_seconds <= 259200 or not 0 < batch_chunks <= max_batch:
            raise ValueError("Invalid EIC TTL or batch size")
        if max_queued_jobs <= 0 or max_lookup_keys <= 0:
            raise ValueError("Invalid EIC queue capacity")
        if not 0 <= max_store_pages_per_job <= max_batch or (
            max_store_pages_per_job and not atomic_page_publish
        ):
            raise ValueError(
                f"EIC store page caps require atomic pages (limit {max_batch})"
            )
        if min(store_min_prompt_tokens, read_min_prompt_tokens) < 0:
            raise ValueError("EIC minimum prompt lengths must be non-negative")
        if host_byte_budget_bytes < 0:
            raise ValueError("EIC host byte budget must be non-negative")
        if type(read_lanes) is not int or not 0 <= read_lanes <= max_lanes:
            raise ValueError(f"EIC read_lanes must be between 0 and {max_lanes}")
        if (
            type(max_pending_read_jobs) is not int
            or type(read_queue_wait_ms) is not int
            or max_pending_read_jobs < 0
            or not 0 <= read_queue_wait_ms <= 60_000
            or bool(max_pending_read_jobs) != bool(read_queue_wait_ms)
            or (max_pending_read_jobs and not (direct_pages and read_lanes))
        ):
            raise ValueError(
                "EIC read queue requires v5 read lanes, positive max_pending_read_jobs "
                "and read_queue_wait_ms (1..60000), or both set to zero"
            )
        if not 1 <= lookup_batch_keys <= 4096:
            raise ValueError("EIC lookup_batch_keys must be between 1 and 4096")
        if not all(0 <= ms <= 60_000 for ms in (read_timeout_ms, write_timeout_ms)):
            raise ValueError("Invalid EIC SDK timeout")
        if read_recompute_tokens_per_second < 0 or (
            read_recompute_tokens_per_second and not atomic_page_publish
        ):
            raise ValueError(
                "Adaptive EIC reads require atomic pages and a positive rate"
            )
        if canonical_replicated_pages and not atomic_page_publish:
            raise ValueError("Canonical EIC replication requires atomic pages")
        if protocol_version not in ("legacy", "v5"):
            raise ValueError("Unknown EIC protocol version")
        self._direct_pages = direct_pages
        if checksum_mode not in ("none", "crc32c") or (
            checksum_mode != "none" and not self._direct_pages
        ):
            raise ValueError("EIC CRC32C diagnostics require v5 pages")
        self._crc32c = None
        self._crc32c_extend = None
        if type(zero_copy_pages) is not bool:
            raise ValueError("zero_copy_pages must be a boolean")
        if checksum_mode == "crc32c":
            import google_crc32c

            if google_crc32c.implementation != "c":
                raise ValueError("EIC CRC32C diagnostics require the C implementation")
            self._crc32c = google_crc32c.value
            if zero_copy_pages:
                self._crc32c_extend = _load_native_crc32c()
        if primary_kv_view.nbytes % self.block_size_bytes:
            raise ValueError("EIC primary region is not aligned to a whole chunk")

        if offloading_spec.blocks_per_chunk != 1:
            raise ValueError("EIC direct layout requires one GPU block per chunk")
        config = offloading_spec.config
        self._l3_pub: L3EventClient | None = None
        events = (
            L3EventsConfig.parse(l3_events, offloading_spec)
            if l3_events is not None
            else None
        )
        self._engine_id = config.engine_id
        self._write_receipts = os.getenv("EIC_WRITE_RECEIPTS") == "1"
        self._read_receipts = os.getenv("EIC_READ_RECEIPTS") == "1"
        self._stalled_write: int | None = None
        self._write_resume_at = 0.0
        self._write_probe: int | None = None
        self._deduplicate = deduplicate_replicated_groups
        self._ranks = config.parallel.world_size
        self._host_rank_count = 1 if config.packed_pcp_single_copy_host else self._ranks
        self._bytes_per_rank = config.worker_kv_bytes_per_block
        self._local_ranges = dict(config.packed_group_byte_ranges)
        self._canonical_groups = frozenset(
            config.packed_pcp_replicated_groups if canonical_replicated_pages else ()
        )
        if canonical_replicated_pages and not self._canonical_groups:
            logger.warning("No certified EIC replica groups; using full-rank EIC pages")
        self._group_ranges = {
            group: tuple(
                (
                    rank * config.worker_kv_bytes_per_block + begin,
                    rank * config.worker_kv_bytes_per_block + end,
                )
                for rank in range(self._host_rank_count)
                for begin, end in spans
            )
            for group, spans in config.packed_group_byte_ranges
        }
        active_groups = {group.group_id for group in offloading_spec.config.groups}
        if self._group_ranges.keys() != active_groups:
            raise ValueError("EIC ranges must cover each offloaded cache group")
        if (
            config.packed_pcp_single_copy_host
            and active_groups != self._canonical_groups
        ):
            raise ValueError("Every single-copy Host L2 group must be certified")
        self._page_ranges = {
            group: self._local_ranges[group]
            if group in self._canonical_groups
            else spans
            for group, spans in self._group_ranges.items()
        }
        for spans in self._group_ranges.values():
            prior_end = 0
            for begin, end in spans:
                if not prior_end <= begin < end <= self.block_size_bytes:
                    raise ValueError("EIC byte ranges overlap or exceed a primary slot")
                prior_end = end
            if not spans:
                raise ValueError("EIC cache group cannot have an empty payload")
        if endpoint_type not in ("fixed_list", "consul"):
            raise ValueError("EIC endpoint_type must be 'fixed_list' or 'consul'")
        self._page_tokens = config.cache.tokens_per_hash
        self._page_layout: EicPageLayout | None = None
        if self._direct_pages and (
            len(active_groups) != 1
            or active_groups != self._canonical_groups
            or not active_groups <= {4, 8}
        ):
            raise ValueError("EIC v5 requires a certified canonical page group")
        if atomic_page_publish:
            if (
                self._deduplicate
                or self._page_tokens not in (64, 128)
                or any(
                    group.tokens_per_block != self._page_tokens
                    for group in config.groups
                )
            ):
                raise ValueError(
                    "Atomic EIC pages require full-rank 64- or 128-token groups"
                )
            self._page_layout = EicPageLayout(self._page_ranges)
            overhead = (
                (4 if self._crc32c else 0) if self._direct_pages else _COMMIT_BYTES
            )
            self._staging_stride = self._page_layout.payload_bytes + overhead
            if self._read_receipts:
                logger.info(
                    "EIC read layout payload_offsets=%s physical_spans=%s copies=%s",
                    self._page_layout.offsets,
                    self._page_ranges,
                    {
                        group: self._host_rank_count
                        if group in self._canonical_groups
                        else 1
                        for group in self._page_layout.groups
                    },
                )
        else:
            self._staging_stride = _CHECKSUM_BYTES + max(
                sum(end - begin for begin, end in spans)
                for spans in self._group_ranges.values()
            )

        # Native config describes the ordered groups, dtype and layout geometry.
        # Exclude worker-pool names and engine epochs; include the model weight
        # and task-verified format digests to fence incompatible representations.
        mapper = FileMapper.from_offloading_spec(
            "", offloading_spec, blocks_per_file=offloading_spec.blocks_per_chunk
        )
        identity = {
            "format": mapper.get_run_config(),
            "model_digest": model_digest,
            "layout_digest": layout_digest,
            "chunk_bytes": self.block_size_bytes,
            "group_ranges": self._group_ranges,
        }
        if self._deduplicate:
            identity["replica_dedup"] = True
        if self._canonical_groups:
            assert self._page_layout is not None
            identity.update(
                canonical_replica_groups=sorted(self._canonical_groups),
                chunk_bytes=self._page_layout.payload_bytes,
                group_ranges=self._page_ranges,
            )
        digest = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        version = "v3" if self._page_layout is not None else "v2"
        if self._canonical_groups:
            version = "v4"
        self._prefix = f"vllm-eic-{version}:{domain}:{digest}:"
        if self._direct_pages:
            # The page contains only certified rank-local source bytes. Its
            # identity does not depend on the number of copies in Host L2.
            direct_format = (
                model_digest,
                layout_digest,
                checksum_mode,
                config.model.dtype,
                config.cache.tokens_per_hash,
                tuple(
                    (
                        group.group_id,
                        group.layer_names,
                        self._page_ranges[group.group_id],
                    )
                    for group in config.groups
                ),
            )
            digest = hashlib.sha256(json.dumps(direct_format).encode()).hexdigest()
            self._prefix = f"v5:{domain}:{digest}:"
        self._host_budget = (
            HostByteBudget(
                host_byte_budget_name or domain,
                host_byte_budget_bytes,
            )
            if host_byte_budget_bytes
            else None
        )
        self._data = primary_kv_view.cast("B")
        self._primary_address: int | None = None
        self._primary_span_buffers: tuple[Any, ...] = ()
        self._batch_chunks = batch_chunks
        self._lookup_batch_keys = lookup_batch_keys if direct_pages else batch_chunks
        self._max_queued_jobs = max_queued_jobs
        self._max_store_pages_per_job = max_store_pages_per_job
        self._store_min_prompt_tokens = store_min_prompt_tokens
        self._namespace = namespace
        self._ttl_seconds = ttl_seconds

        import eic as sdk

        if sdk.__version__ != "1.7.3":
            raise ValueError("EIC secondary tier requires EIC SDK 1.7.3")
        self._sdk = sdk
        self._read_timeout_ms = read_timeout_ms
        self._read_recompute_tokens_per_second = read_recompute_tokens_per_second
        self._read_min_prompt_tokens = read_min_prompt_tokens
        self._write_timeout_ms = write_timeout_ms
        self._read_lane_count = read_lanes
        self._max_pending_read_jobs = max_pending_read_jobs
        self._read_queue_wait_s = read_queue_wait_ms / 1000
        # Manager-owned FIFO. Waiting jobs hold their Host lease, but no
        # staging lane, executor work item or RDMA operation.
        self._waiting_reads: dict[int, tuple[TransferJob, float | None, float]] = {}
        self._observed_read_rate = float(_READ_BYTES_PER_SECOND)
        self._read_ema_initialized = False
        self._resources = ExitStack()
        self._resources.callback(self._data.release)
        option = sdk.InitOption()
        option.transport_type = sdk.TransportType.TRANSPORT_RDMA
        if hasattr(sdk, "EndpointType") and hasattr(option, "endpoint_type"):
            option.endpoint_type = (
                sdk.EndpointType.CONSUL
                if endpoint_type == "consul"
                else sdk.EndpointType.FIXED_LIST
            )
        option.flag_file = flags_file
        option.log_dir = log_dir
        option.log_level = sdk.LogLevel(2)
        # Keep InitOption alive for process lifetime (EIC stores its pointer).
        self._init_option = option
        endpoint = endpoint.removeprefix("eic://")

        def open_storage() -> Any:
            if self._direct_pages and zero_copy_pages and self._host_rank_count == 1:
                (spans,) = self._page_ranges.values()
                crc_fits = (
                    self._crc32c_extend is not None
                    and spans[-1][1] <= self.block_size_bytes - _CRC32C.size
                )
                if self._crc32c is None or crc_fits:
                    storage = sdk.InnerClient()
                    advanced = sdk.InitAdvancedOption()
                    advanced.local_affinity = False
                    if storage.init(instance, endpoint, option, advanced) == int(
                        sdk.StatusCode.SUCCESS
                    ):
                        address = addressof(c_ubyte.from_buffer(self._data))
                        registered = sdk.IOBuffers()
                        registered.append(address, self._data.nbytes, True)
                        memory_info = sdk.MemoryInfo()
                        memory_info.type = sdk.MemoryType.MEMORY_DEFAULT
                        if storage.register_memory(registered, memory_info) is True:
                            self._resources.callback(self._deinit, storage)
                            self._resources.callback(
                                storage.unregister_memory, registered
                            )
                            self._primary_address = address
                            # Construct immutable SDK descriptors before any
                            # read lane starts. Per-page pybind calls in the
                            # native read loop serialize concurrent lanes.
                            ranges = spans
                            if self._crc32c_extend is not None:
                                end = self.block_size_bytes
                                ranges = (*spans, (end - _CRC32C.size, end))
                            descriptors = []
                            for base in range(
                                address,
                                address + self._data.nbytes,
                                self.block_size_bytes,
                            ):
                                buffers = sdk.IOBuffers()
                                for begin, end in ranges:
                                    buffers.append(base + begin, end - begin, True)
                                descriptors.append(buffers)
                            self._primary_span_buffers = tuple(descriptors)
                            logger.info(
                                "EIC zero-copy read enabled for %d Primary Host bytes",
                                self._data.nbytes,
                            )
                            return storage
                    storage.deinit()
                    logger.warning(
                        "EIC Primary Host registration unavailable; using staging"
                    )
            storage = sdk.Client()
            if storage.init(instance, endpoint, option) != int(sdk.StatusCode.SUCCESS):
                storage.deinit()
                raise RuntimeError("EIC client initialization failed")
            self._resources.callback(self._deinit, storage)
            return storage

        def open_lane(shared_storage: Any) -> _EicLane:
            # Share one thread-safe sdk.Client() per process to satisfy EIC's
            # unique cluster_uuid registration, while keeping per-lane locks and
            # independently registered staging buffers for concurrent I/O.
            client = _EicClient(shared_storage)
            staging = torch.empty(
                (batch_chunks, self._staging_stride), dtype=torch.uint8, pin_memory=True
            )
            view = memoryview(staging.numpy()).cast("B")
            self._resources.callback(view.release)
            registered = sdk.IOBuffers()
            registered.append(staging.data_ptr(), view.nbytes, True)
            memory_info = sdk.MemoryInfo()
            memory_info.type = sdk.MemoryType.MEMORY_CUDA
            memory_info.cuda_id = cuda_id
            if client.storage.register_memory(registered, memory_info) is not True:
                raise RuntimeError("EIC staging registration failed")
            self._resources.callback(client.storage.unregister_memory, registered)
            return _EicLane(client, staging, view)

        try:
            if events is not None and config.parallel.rank == 0:
                self._l3_pub = L3EventClient(
                    events, config.parallel.data_parallel_index
                )
                self._resources.callback(self._l3_pub.close)
            shared_storage = open_storage()
            self._write_lane = open_lane(shared_storage)
            self._read_lanes: SimpleQueue[_EicLane] = SimpleQueue()
            for _ in range(read_lanes):
                self._read_lanes.put(open_lane(shared_storage))
            self._lookup_client = (
                _EicClient(shared_storage) if read_lanes else self._write_lane.client
            )
        except BaseException:
            try:
                self._resources.close()
            finally:
                if self._host_budget is not None:
                    self._host_budget.close()
            raise

        self._write_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="eic_write"
        )
        self._read_executor = (
            ThreadPoolExecutor(max_workers=read_lanes, thread_name_prefix="eic_read")
            if read_lanes
            else self._write_executor
        )
        self._read_admission_lock = threading.Lock()
        self._read_borrow_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="eic_read_borrow")
            if read_lanes == 2
            and self._page_layout is not None
            and not direct_pages
            and os.getenv("EIC_V4_BORROW_READ_LANE") == "1"
            else None
        )
        self._read_batch_executor = (
            ThreadPoolExecutor(
                max_workers=read_lanes, thread_name_prefix="eic_read_batch"
            )
            if direct_pages and read_lanes > 1
            else None
        )
        self._pending: dict[
            int, tuple[TransferJob, Future[JobResult], float | None]
        ] = {}
        # An invalidated read keeps its staging lane and Host slots until the
        # worker can no longer touch them.
        self._retired_reads: dict[int, tuple[Future[JobResult], threading.Event]] = {}
        self._read_progress: dict[int, _EicReadProgress] = {}
        self._budget_leases: dict[int, HostByteLease] = {}
        self._rejected: list[tuple[TransferJob, JobResult]] = []
        self._pending_reads = 0
        self._read_progress_event: threading.Event | None = None
        self._read_deadlines: dict[str, float] = {}
        self._lookup = _EicLookup(self, max_lookup_keys)
        group_layout = tuple(
            (
                group.group_id,
                group.layer_names,
                self._local_ranges[group.group_id],
            )
            for group in config.groups
        )
        logger.info(
            "EIC packed groups (group_id, layer_names, rank_local_ranges): %s",
            group_layout,
        )
        logger.info(
            "EIC Host RDMA: slots=%d stride=%d read_lanes=%d write_lanes=1 "
            "registered_bytes=%d read_timeout_ms=%d write_timeout_ms=%d",
            self._data.nbytes // self.block_size_bytes,
            self.block_size_bytes,
            read_lanes,
            (1 + read_lanes) * batch_chunks * self._staging_stride,
            read_timeout_ms,
            write_timeout_ms,
        )

    def _deinit(self, storage: Any) -> None:
        if storage.deinit() != int(self._sdk.StatusCode.SUCCESS):
            raise RuntimeError("EIC deinitialization failed")

    def _storage_key(self, key: OffloadKey, replica: bool) -> str:
        suffix = (":r" if replica else ":f") if self._deduplicate else ""
        return self._prefix + key.hex() + suffix

    def _key_vector(self, names: Iterable[str]):
        vector = self._sdk.StringVector()
        for name in names:
            vector.append(name)
        return vector

    def _keys(self, keys: Iterable[OffloadKey], replicas: Iterable[bool]):
        return self._key_vector(
            self._storage_key(key, replica)
            for key, replica in zip(keys, replicas, strict=True)
        )

    def _commit_key(self, token_hash: bytes) -> str:
        return f"{self._prefix}commit:{token_hash.hex()}"

    def _page_key(self, token_hash: bytes) -> str:
        if self._direct_pages:
            return self._prefix + token_hash.hex()
        return self._commit_key(token_hash)

    def _page_data_key(self, digest: bytes) -> str:
        return f"{self._prefix}page:{digest.hex()}"

    def _integrity_failure(self, message: str) -> None:
        # A corrupt page cannot be promoted but is not KEY_NOT_EXIST.
        if self._l3_pub is not None:
            raise OSError(message)
        logger.warning(message)

    def _outcomes(self, status, outcome, count: int, *, missing_ok: bool) -> list[bool]:
        code = self._sdk.StatusCode
        entries = list(outcome.status_codes)
        if isinstance(status, (bool, float)) or any(
            isinstance(v, (bool, float)) for v in entries
        ):
            raise RuntimeError("invalid EIC status type")
        allowed = (code.SUCCESS, code.PARTIAL_FAILED, code.KEY_NOT_EXIST)
        missing_batch = (
            missing_ok
            and self._l3_pub is None
            and status == code.FAILED
            and code.KEY_NOT_EXIST in entries
            and all(item in (code.SUCCESS, code.KEY_NOT_EXIST) for item in entries)
        )
        if len(entries) != count or (status not in allowed and not missing_batch):
            raise RuntimeError(
                f"EIC batch error {status}, outcomes={len(entries)}/{count}"
            )
        if (
            self._l3_pub is not None
            and missing_ok
            and any(item not in (code.SUCCESS, code.KEY_NOT_EXIST) for item in entries)
        ):
            raise RuntimeError("EIC read returned an error other than a missing key")
        return [item == code.SUCCESS for item in entries]

    @staticmethod
    def _deadline(timeout_ms: int) -> float | None:
        return time.monotonic() + timeout_ms / 1000 if timeout_ms else None

    @staticmethod
    def _remaining_ms(deadline: float | None) -> int | None:
        if deadline is None:
            return None
        remaining = int((deadline - time.monotonic()) * 1000)
        if remaining <= 0:
            raise TimeoutError("EIC job exceeded its deadline")
        return remaining

    def _exist_batch(
        self,
        keys: list[OffloadKey],
        client: _EicClient,
        deadline: float | None,
        *,
        replica: bool,
    ) -> list[bool]:
        return self._exist_names(
            [self._storage_key(key, replica) for key in keys], client, deadline
        )

    def _exist_names(
        self, names: Collection[str], client: _EicClient, deadline: float | None
    ) -> list[bool]:
        if not names:
            return []
        option = self._sdk.ExistOption()
        option.ns = self._namespace
        if hasattr(option, "atomic_check"):
            option.atomic_check = True
        with client.lock:
            timeout = self._remaining_ms(deadline)
            if timeout is not None:
                option.timeout_ms = timeout
            status, result, *_ = client.storage.mexist(self._key_vector(names), option)
        return self._outcomes(status, result, len(names), missing_ok=True)

    def _read_modes(
        self, keys: list[OffloadKey], client: _EicClient, deadline: float | None
    ) -> list[bool | None]:
        """True uses the replica object, False the full object, None is absent."""
        if not self._deduplicate:
            hits = self._exist_batch(keys, client, deadline, replica=False)
            return [False if found else None for found in hits]
        replica = self._exist_batch(keys, client, deadline, replica=True)
        remaining = [key for key, found in zip(keys, replica, strict=True) if not found]
        full = iter(self._exist_batch(remaining, client, deadline, replica=False))
        return [True if found else False if next(full) else None for found in replica]

    def exists(
        self,
        keys: list[OffloadKey],
        deadline: float | None = None,
        *,
        strict: bool = False,
    ) -> list[bool]:
        if deadline is None:
            deadline = self._deadline(self._read_timeout_ms)
        if self._page_layout is not None:
            return self._pages_exist(keys, deadline, strict=strict)
        found = []
        try:
            for start in range(0, len(keys), self._batch_chunks):
                modes = self._read_modes(
                    keys[start : start + self._batch_chunks],
                    self._lookup_client,
                    deadline,
                )
                found.extend(mode is not None for mode in modes)
        except Exception as exc:
            if strict:
                raise
            logger.warning("EIC probe failed; falling back to recomputation: %s", exc)
            found.extend([False] * (len(keys) - len(found)))
        return found

    def _pages_exist(
        self, keys: list[OffloadKey], deadline: float | None, *, strict: bool
    ) -> list[bool]:
        names = [self._page_key(get_offload_block_hash(key)) for key in keys]
        unique = list(dict.fromkeys(names))
        results: dict[str, bool] = {}
        try:
            for batch in batched(unique, self._lookup_batch_keys):
                hits = self._exist_names(batch, self._lookup_client, deadline)
                results.update(zip(batch, hits, strict=True))
        except Exception as exc:
            if strict:
                raise
            logger.warning("EIC page probe failed: %s", exc)
        return [results.get(name, False) for name in names]

    def _can_store_replica(self, key: OffloadKey, chunk: int) -> bool:
        if not self._deduplicate or self._ranks < 2:
            return False
        offset = chunk * self.block_size_bytes
        spans = self._local_ranges[get_offload_group_idx(key)]
        for begin, end in spans:
            source = self._data[offset + begin : offset + end]
            for rank in range(1, self._ranks):
                start = offset + rank * self._bytes_per_rank
                if self._data[start + begin : start + end] != source:
                    return False
        return True

    def _copy_batch(
        self,
        lane: _EicLane,
        keys: list[OffloadKey],
        chunk_ids: list[int],
        deadline: float | None,
        *,
        load: bool,
    ) -> list[int]:
        if load and self._deduplicate:
            modes = self._read_modes(keys, lane.client, deadline)
        elif load:
            modes = [False] * len(keys)
        else:
            modes = [
                self._can_store_replica(key, chunk)
                for key, chunk in zip(keys, chunk_ids, strict=True)
            ]
        buffers = self._sdk.IOBuffers()
        view = lane.view
        active = []
        for i, (key, chunk, replica) in enumerate(
            zip(keys, chunk_ids, modes, strict=True)
        ):
            if replica is None:
                continue
            group = get_offload_group_idx(key)
            spans = self._local_ranges[group] if replica else self._group_ranges[group]
            start = i * self._staging_stride
            nbytes = sum(end - begin for begin, end in spans) + _CHECKSUM_BYTES
            header_end = start + _CHECKSUM_BYTES
            buffers.append(lane.staging.data_ptr() + start, nbytes, True)
            active.append((i, key, chunk, replica, spans, nbytes))
            if load:
                # A short or failed read cannot reuse the previous batch's digest.
                view[start:header_end] = _EMPTY_CHECKSUM
            else:
                self._copy_spans(view, spans, chunk, header_end, load=False)
                view[start:header_end] = _payload_checksum(
                    self._storage_key(key, replica), view[header_end : start + nbytes]
                )

        counts = [0] * len(keys)
        if not active:
            return counts
        vector = self._keys(
            (key for _, key, *_ in active),
            (replica for _, _, _, replica, *_ in active),
        )
        with lane.client.lock:
            timeout = self._remaining_ms(deadline)
            if load:
                option = self._sdk.GetOption()
                option.ns = self._namespace
                option.atomic_read = True
                if timeout is not None:
                    option.timeout_ms = timeout
                status, _, result = lane.client.storage.mget(vector, option, buffers)
            else:
                option = self._sdk.SetOption()
                option.ns = self._namespace
                option.atomic_write = True
                option.ttl_second = self._ttl_seconds
                if timeout is not None:
                    option.timeout_ms = timeout
                status, result = lane.client.storage.mset(vector, buffers, option)
        # The synchronous call owns its buffers until it returns, even if late.
        self._remaining_ms(deadline)
        successes = self._outcomes(status, result, len(active), missing_ok=load)
        for success, (i, key, chunk, replica, spans, nbytes) in zip(
            successes, active, strict=True
        ):
            if not success:
                continue
            if load:
                start = i * self._staging_stride
                header_end = start + _CHECKSUM_BYTES
                expected = _payload_checksum(
                    self._storage_key(key, replica),
                    view[header_end : start + nbytes],
                )
                if view[start:header_end] != expected:
                    self._integrity_failure("EIC payload integrity check failed")
                    continue
                self._copy_spans(
                    view,
                    spans,
                    chunk,
                    header_end,
                    load=True,
                    copies=self._ranks if replica else 1,
                )
            counts[i] = nbytes
        return counts

    def _transfer_objects(
        self,
        lane: _EicLane,
        rows: list[tuple[str, int, int]],
        deadline: float | None,
        *,
        load: bool,
    ) -> list[bool]:
        if not rows:
            return []
        vector = self._key_vector(name for name, _, _ in rows)
        buffers = self._sdk.IOBuffers()
        base = lane.staging.data_ptr()
        for _, offset, length in rows:
            buffers.append(base + offset, length, True)
        with lane.client.lock:
            timeout = self._remaining_ms(deadline)
            if load:
                options = self._sdk.GetOption()
                options.ns = self._namespace
                options.atomic_read = True
                if timeout is not None:
                    options.timeout_ms = timeout
                status, _, outcome, *_ = lane.client.storage.mget(
                    vector, options, buffers
                )
            else:
                options = self._sdk.SetOption()
                options.ns = self._namespace
                options.atomic_write = True
                options.ttl_second = self._ttl_seconds
                if timeout is not None:
                    options.timeout_ms = timeout
                # ISetOption in SDK 1.7.3 cannot carry a per-page TTL.
                status, outcome, *_ = lane.client.storage.mset(vector, buffers, options)
        if not self._direct_pages:
            self._remaining_ms(deadline)
        return self._outcomes(status, outcome, len(rows), missing_ok=load)

    def _store_page_batch(
        self,
        lane: _EicLane,
        pages: list[tuple[bytes, EicPageChunks]],
        deadline: float | None,
        *,
        job_id: int,
    ) -> tuple[list[OffloadKey], int]:
        if self._direct_pages:
            return self._transfer_direct_page_batch(lane, pages, deadline, load=False)
        layout = self._page_layout
        assert layout is not None
        view = lane.view
        rows: dict[str, tuple[str, int, int]] = {}
        commits = []
        for index, (token_hash, chunks) in enumerate(pages):
            if chunks.keys() != layout.offsets.keys():
                continue
            start = index * self._staging_stride
            payload = start + _COMMIT_BYTES
            for group, (_, slot) in chunks.items():
                self._copy_spans(
                    view,
                    self._page_ranges[group],
                    slot,
                    payload + layout.offsets[group][0],
                    load=False,
                )
            digest = hashlib.sha256(
                view[payload : payload + layout.payload_bytes]
            ).digest()
            commit_key = self._commit_key(token_hash)
            view[start : start + _CHECKSUM_BYTES] = digest
            view[start + _CHECKSUM_BYTES : payload] = _payload_checksum(
                commit_key, view[start : start + _CHECKSUM_BYTES]
            )
            data_key = self._page_data_key(digest)
            rows.setdefault(data_key, (data_key, payload, layout.payload_bytes))
            commits.append((commit_key, start, chunks, data_key))

        if self._write_receipts:
            logger.info(
                "EIC write epoch=%s job=%d stage=data_submit objects=%d at=%.6f",
                self._engine_id,
                job_id,
                len(rows),
                time.monotonic(),
            )
        data_acks = self._transfer_objects(
            lane, list(rows.values()), deadline, load=False
        )
        accepted = dict(zip(rows, data_acks, strict=True))
        ready = [
            (name, start, chunks)
            for name, start, chunks, data_key in commits
            if accepted[data_key]
        ]
        markers = [(name, start, _COMMIT_BYTES) for name, start, _ in ready]
        if self._write_receipts:
            logger.info(
                "EIC write epoch=%s job=%d stage=data_ack_commit_submit "
                "acked=%d objects=%d at=%.6f",
                self._engine_id,
                job_id,
                sum(data_acks),
                len(markers),
                time.monotonic(),
            )
        marker_acks = self._transfer_objects(lane, markers, deadline, load=False)
        if self._write_receipts:
            logger.info(
                "EIC write epoch=%s job=%d stage=commit_ack acked=%d at=%.6f",
                self._engine_id,
                job_id,
                sum(marker_acks),
                time.monotonic(),
            )
        successful = [
            key
            for (_, _, chunks), acked in zip(ready, marker_acks, strict=True)
            if acked
            for key, _ in chunks.values()
        ]
        return successful, sum(data_acks) * layout.payload_bytes + sum(
            marker_acks
        ) * _COMMIT_BYTES

    def _load_page_batch(
        self,
        lane: _EicLane,
        pages: list[tuple[bytes, EicPageChunks]],
        deadline: float | None,
        *,
        observed_job: TransferJob | None = None,
    ) -> tuple[list[OffloadKey], int]:
        if self._direct_pages:
            return self._transfer_direct_page_batch(
                lane, pages, deadline, load=True, observed_job=observed_job
            )
        layout = self._page_layout
        assert layout is not None
        view = lane.view
        markers = []
        for index, (token_hash, _) in enumerate(pages):
            start = index * self._staging_stride
            view[start : start + _COMMIT_BYTES] = bytes(_COMMIT_BYTES)
            markers.append((self._commit_key(token_hash), start, _COMMIT_BYTES))
        observe = observed_job is not None
        marker_start_ns = time.monotonic_ns() if observe else 0
        marker_hits = self._transfer_objects(lane, markers, deadline, load=True)
        marker_done_ns = time.monotonic_ns() if observe else 0
        offsets: dict[bytes, int] = {}
        ready = []
        for (name, start, _), (_, chunks), hit in zip(
            markers, pages, marker_hits, strict=True
        ):
            if not hit:
                continue
            digest_end = start + _CHECKSUM_BYTES
            payload = start + _COMMIT_BYTES
            ref = view[start:digest_end]
            if view[digest_end:payload] != _payload_checksum(name, ref):
                self._integrity_failure("EIC commit record failed integrity check")
                continue
            digest = bytes(ref)
            offsets.setdefault(digest, payload)
            ready.append((digest, chunks))

        rows = [
            (self._page_data_key(digest), offset, layout.payload_bytes)
            for digest, offset in offsets.items()
        ]
        data_start_ns = time.monotonic_ns() if observe else 0
        data_hits = self._transfer_objects(lane, rows, deadline, load=True)
        data_done_ns = time.monotonic_ns() if observe else 0
        valid: set[bytes] = set()
        for (digest, payload), hit in zip(offsets.items(), data_hits, strict=True):
            if not hit:
                continue
            actual = hashlib.sha256(
                view[payload : payload + layout.payload_bytes]
            ).digest()
            if actual == digest:
                valid.add(digest)
            else:
                self._integrity_failure("EIC complete page failed integrity check")
        copy_start_ns = time.monotonic_ns() if observe else 0
        successful = []
        for digest, chunks in ready:
            if digest not in valid:
                continue
            payload = offsets[digest]
            for group, (key, slot) in chunks.items():
                self._copy_spans(
                    view,
                    self._page_ranges[group],
                    slot,
                    payload + layout.offsets[group][0],
                    load=True,
                    copies=(
                        self._host_rank_count if group in self._canonical_groups else 1
                    ),
                )
                successful.append(key)
        if observed_job is not None:
            copy_done_ns = time.monotonic_ns()
            context = observed_job.req_context
            params = context.kv_transfer_params or {}
            logger.info(
                "EIC read timing %s",
                json.dumps(
                    {
                        "engine_id": self._engine_id,
                        "job_id": observed_job.job_id,
                        "request_id": context.req_id,
                        "transfer_id": params.get("transfer_id"),
                        "marker_start_ns": marker_start_ns,
                        "marker_done_ns": marker_done_ns,
                        "data_start_ns": data_start_ns,
                        "data_done_ns": data_done_ns,
                        "copy_start_ns": copy_start_ns,
                        "copy_done_ns": copy_done_ns,
                        "data_objects": len(rows),
                        "valid_objects": len(valid),
                        "same_slot_pages": sum(
                            digest in valid
                            and chunks.keys() == layout.offsets.keys()
                            and len({slot for _, slot in chunks.values()}) == 1
                            for digest, chunks in ready
                        ),
                        "payload_bytes": layout.payload_bytes,
                    },
                    separators=(",", ":"),
                ),
            )
        return successful, sum(marker_hits) * _COMMIT_BYTES + sum(
            data_hits
        ) * layout.payload_bytes

    def _transfer_direct_page_batch(
        self,
        lane: _EicLane,
        pages: list[tuple[bytes, EicPageChunks]],
        deadline: float | None,
        *,
        load: bool,
        observed_job: TransferJob | None = None,
    ) -> tuple[list[OffloadKey], int]:
        if load and self._primary_address is not None:
            return self._load_pages_into_primary(lane, pages, deadline, observed_job)
        layout = self._page_layout
        assert layout is not None
        view = lane.view
        rows = []
        entries = []
        for token_hash, chunks in pages:
            if not load and chunks.keys() != layout.offsets.keys():
                continue
            start = len(rows) * self._staging_stride
            rows.append((self._page_key(token_hash), start, self._staging_stride))
            entries.append(chunks)
            if load:
                continue
            for group, (_, slot) in chunks.items():
                self._copy_spans(
                    view,
                    self._page_ranges[group],
                    slot,
                    start + layout.offsets[group][0],
                    load=False,
                )
            if self._crc32c is not None:
                end = start + layout.payload_bytes
                _CRC32C.pack_into(view, end, self._staging_crc32c(lane, start, end))

        started = time.monotonic_ns() if observed_job is not None else 0
        hits = self._transfer_objects(lane, rows, deadline, load=load)
        fetched = time.monotonic_ns() if observed_job is not None else 0
        successful = []
        accepted = 0
        for (_, start, _), chunks, hit in zip(rows, entries, hits, strict=True):
            if not hit:
                continue
            if load:
                if self._crc32c is not None:
                    end = start + layout.payload_bytes
                    if (
                        self._staging_crc32c(lane, start, end)
                        != _CRC32C.unpack_from(view, end)[0]
                    ):
                        self._integrity_failure(
                            "EIC v5 page failed CRC32C verification"
                        )
                        continue
                for group, (_, slot) in chunks.items():
                    self._copy_spans(
                        view,
                        self._page_ranges[group],
                        slot,
                        start + layout.offsets[group][0],
                        load=True,
                        copies=self._host_rank_count,
                    )
            successful.extend(key for key, _ in chunks.values())
            accepted += 1

        if observed_job is not None:
            self._log_v5_read(
                observed_job,
                started,
                fetched,
                [name for name, _, _ in rows],
                accepted,
                primary_direct=False,
            )
        return successful, accepted * self._staging_stride

    def _staging_crc32c(self, lane: _EicLane, start: int, end: int) -> int:
        extend = self._crc32c_extend
        if extend is not None:
            return extend(0, lane.staging.data_ptr() + start, end - start)
        assert self._crc32c is not None
        return self._crc32c(bytes(lane.view[start:end]))

    def _load_pages_into_primary(
        self,
        lane: _EicLane,
        pages: list[tuple[bytes, EicPageChunks]],
        deadline: float | None,
        observed_job: TransferJob | None,
    ) -> tuple[list[OffloadKey], int]:
        primary = self._primary_address
        assert primary is not None
        (spans,) = self._page_ranges.values()
        crc_offset = self.block_size_bytes - _CRC32C.size
        extend = self._crc32c_extend
        vector = self._sdk.IOBufferVector()
        keys = self._sdk.StringVector()
        destinations = []
        for token_hash, chunks in pages:
            ((key, slot),) = chunks.values()
            base = slot * self.block_size_bytes
            vector.append(self._primary_span_buffers[slot])
            keys.append(self._page_key(token_hash))
            destinations.append((key, base))
        if not destinations:
            return [], 0

        option = self._sdk.IGetOption()
        option.ns = self._namespace
        option.enable_zcopy = True
        option.atomic_read = True
        option.version_keys = self._sdk.StringVector([""] * len(destinations))
        value_range = self._sdk.ValueRange()
        value_range.offset = 0
        value_range.length = self._staging_stride
        for _ in destinations:
            option.ranges.append(value_range)
        with lane.client.lock:
            timeout = self._remaining_ms(deadline)
            if timeout is not None:
                option.timeout_ms = timeout
            started = time.monotonic_ns() if observed_job is not None else 0
            status, _, outcome, _ = lane.client.storage.mget(keys, option, vector)
            fetched = time.monotonic_ns() if observed_job is not None else 0
        hits = self._outcomes(status, outcome, len(destinations), missing_ok=True)
        successful = []
        for (key, base), hit in zip(destinations, hits, strict=True):
            if not hit:
                continue
            if extend is not None:
                crc = 0
                for begin, end in spans:
                    crc = extend(crc, primary + base + begin, end - begin)
                if crc != _CRC32C.unpack_from(self._data, base + crc_offset)[0]:
                    self._integrity_failure("EIC v5 page failed CRC32C verification")
                    continue
            successful.append(key)
        if observed_job is not None:
            self._log_v5_read(
                observed_job,
                started,
                fetched,
                keys,
                len(successful),
                primary_direct=True,
            )
        return successful, len(successful) * self._staging_stride

    def _log_v5_read(
        self,
        job: TransferJob,
        started: int,
        fetched: int,
        keys: Sequence[str],
        accepted: int,
        *,
        primary_direct: bool,
    ) -> None:
        done = time.monotonic_ns()
        context = job.req_context
        layout = self._page_layout
        assert layout is not None
        logger.info(
            "EIC read timing %s",
            json.dumps(
                {
                    "protocol_version": "v5",
                    "engine_id": self._engine_id,
                    "job_id": job.job_id,
                    "request_id": context.req_id,
                    "transfer_id": (context.kv_transfer_params or {}).get(
                        "transfer_id"
                    ),
                    "marker_start_ns": started,
                    "marker_done_ns": started,
                    "data_start_ns": started,
                    "data_done_ns": fetched,
                    "copy_start_ns": fetched,
                    "copy_done_ns": done,
                    "data_objects": len(keys),
                    "valid_objects": accepted,
                    "same_slot_pages": accepted,
                    "payload_bytes": layout.payload_bytes,
                    "primary_direct": primary_direct,
                },
                separators=(",", ":"),
            ),
        )

    def _copy_spans(
        self,
        view: memoryview,
        spans: tuple[tuple[int, int], ...],
        chunk: int,
        stage_offset: int,
        *,
        load: bool,
        copies: int = 1,
    ) -> None:
        row_offset = chunk * self.block_size_bytes
        for rank in range(copies):
            primary_offset = row_offset + rank * self._bytes_per_rank
            cursor = stage_offset
            for start, end in spans:
                stage_end = cursor + end - start
                primary = slice(primary_offset + start, primary_offset + end)
                staging = slice(cursor, stage_end)
                if load:
                    self._data[primary] = view[staging]
                else:
                    view[staging] = self._data[primary]
                cursor = stage_end

    def _transfer(
        self,
        job: TransferJob,
        deadline: float | None,
        *,
        load: bool,
        progress: _EicReadProgress | None = None,
    ) -> JobResult:
        pooled = load and self._read_lane_count > 0
        acquire_by = progress.acquire_by if progress is not None else None
        if pooled and (self._read_borrow_executor or self._read_batch_executor):
            started = time.monotonic_ns()
            try:
                remaining = self._remaining_ms(
                    acquire_by if acquire_by is not None else deadline
                )
                lane = self._read_lanes.get(
                    timeout=None if remaining is None else remaining / 1_000
                )
            except (Empty, TimeoutError):
                return JobResult(job_id=job.job_id, success=False)
            if self._read_receipts:
                logger.info(
                    "EIC v4 read lane acquired job=%d wait_ns=%d",
                    job.job_id,
                    time.monotonic_ns() - started,
                )
        else:
            lane = self._read_lanes.get_nowait() if pooled else self._write_lane
        try:
            # A previous job may still be returning a borrowed staging lane.
            # Even if polling was delayed, do not start a stale queued read.
            if acquire_by is not None and (
                job.req_context.request_finished or time.monotonic() >= acquire_by
            ):
                return JobResult(job_id=job.job_id, success=False)
            return self._transfer_on_lane(
                job, lane, deadline, load=load, progress=progress
            )
        finally:
            if pooled:
                self._read_lanes.put(lane)

    def _borrow_read_lane(self) -> _EicLane | None:
        if not (self._read_borrow_executor or self._read_batch_executor):
            return None
        with self._read_admission_lock:
            # At full admission, let primary reads acquire the available lanes.
            if self._pending_reads >= self._read_lane_count:
                return None
            try:
                return self._read_lanes.get_nowait()
            except Empty:
                return None

    def _load_page_batches(
        self,
        job: TransferJob,
        lane: _EicLane,
        pages: list[tuple[bytes, EicPageChunks]],
        deadline: float | None,
    ) -> Iterable[tuple[list[OffloadKey], int]]:
        observed = job if self._read_receipts else None
        if self._read_batch_executor is not None:
            yield from self._load_page_window(lane, pages, deadline, observed)
            return
        batches = iter(batched(pages, self._batch_chunks))
        current = next(batches, None)
        while current is not None:
            self._remaining_ms(deadline)
            following = next(batches, None)
            spare = self._borrow_read_lane() if following is not None else None
            if spare is None:
                yield self._load_page_batch(
                    lane, list(current), deadline, observed_job=observed
                )
                current = following
                continue

            assert self._read_borrow_executor is not None and following is not None
            try:
                borrowed = self._read_borrow_executor.submit(
                    self._load_page_batch,
                    spare,
                    list(following),
                    deadline,
                    observed_job=observed,
                )
                if self._read_receipts:
                    logger.info("EIC v4 read lane borrowed job=%d", job.job_id)
                try:
                    primary = self._load_page_batch(
                        lane, list(current), deadline, observed_job=observed
                    )
                finally:
                    # The outer job must remain live until both SDK calls and
                    # both SHA/copy paths exit, including when primary raises.
                    wait((borrowed,))
                yield primary
                yield borrowed.result()
            finally:
                self._read_lanes.put(spare)
            current = next(batches, None)

    def _load_page_window(
        self,
        primary_lane: _EicLane,
        pages: list[tuple[bytes, EicPageChunks]],
        deadline: float | None,
        observed_job: TransferJob | None,
    ) -> Iterable[tuple[list[OffloadKey], int]]:
        executor = self._read_batch_executor
        assert executor is not None
        batches = iter(batched(pages, self._batch_chunks))
        pending: dict[Future[tuple[list[OffloadKey], int]], _EicLane] = {}
        batch = next(batches, None)

        def schedule(lane: _EicLane) -> None:
            nonlocal batch
            assert batch is not None
            pending[
                executor.submit(
                    self._load_page_batch,
                    lane,
                    list(batch),
                    deadline,
                    observed_job=observed_job,
                )
            ] = lane
            batch = next(batches, None)

        try:
            while pending or batch is not None:
                if batch is not None:
                    try:
                        self._remaining_ms(deadline)
                    except TimeoutError:
                        batch = None
                if batch is not None:
                    if all(lane is not primary_lane for lane in pending.values()):
                        schedule(primary_lane)
                    while batch is not None and (lane := self._borrow_read_lane()):
                        try:
                            schedule(lane)
                        except BaseException:
                            self._read_lanes.put(lane)
                            raise
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    lane = pending.pop(future)
                    if lane is not primary_lane:
                        self._read_lanes.put(lane)
                    try:
                        result = future.result()
                    except Exception as exc:
                        logger.warning("EIC v5 read batch failed: %s", exc)
                        continue
                    yield result
        finally:
            # Promotion cancellation may already have retired the failed slots.
            # Keep the enclosing job alive until neither staging nor L2 is in use.
            wait(pending)
            for lane in pending.values():
                if lane is not primary_lane:
                    self._read_lanes.put(lane)

    def _transfer_on_lane(
        self,
        job: TransferJob,
        lane: _EicLane,
        deadline: float | None,
        *,
        load: bool,
        progress: _EicReadProgress | None = None,
    ) -> JobResult:
        started = time.monotonic()
        successful = []
        bytes_transferred = 0
        write_ack_unknown = False
        missing = False
        keys = list(job.keys)
        chunks = [int(chunk) for chunk in job.chunk_ids]
        if len(keys) != len(chunks) or any(
            chunk < 0 or (chunk + 1) * self.block_size_bytes > self._data.nbytes
            for chunk in chunks
        ):
            raise ValueError("EIC job covers an invalid primary cache slot")
        pages = None
        if self._page_layout is not None:
            pages = list(self._page_layout.partition(keys, chunks).items())
        if progress is not None and len(set(chunks)) != len(chunks):
            raise ValueError("EIC v5 read must target distinct primary slots")
        try:
            if pages is not None:
                if load:
                    for accepted, count in self._load_page_batches(
                        job, lane, pages, deadline
                    ):
                        successful.extend(accepted)
                        bytes_transferred += count
                        if progress is not None:
                            with progress.lock:
                                progress.keys.extend(accepted)
                else:
                    for page_batch in batched(pages, self._batch_chunks):
                        self._remaining_ms(deadline)
                        accepted, count = self._store_page_batch(
                            lane, list(page_batch), deadline, job_id=job.job_id
                        )
                        successful.extend(accepted)
                        bytes_transferred += count
            else:
                for start in range(0, len(keys), self._batch_chunks):
                    stop = start + self._batch_chunks
                    batch = keys[start:stop]
                    self._remaining_ms(deadline)
                    sizes = self._copy_batch(
                        lane, batch, chunks[start:stop], deadline, load=load
                    )
                    bytes_transferred += sum(sizes)
                    successful.extend(
                        key for key, count in zip(batch, sizes, strict=True) if count
                    )
        except Exception as exc:
            logger.warning("EIC transfer %s failed: %s", job.job_id, exc)
            if not load:
                # An exception can hide ACKs from the last SDK call.
                write_ack_unknown = True
                if self._write_receipts:
                    logger.info(
                        "EIC write epoch=%s job=%d stage=transfer_failed "
                        "error=%s at=%.6f",
                        self._engine_id,
                        job.job_id,
                        type(exc).__name__,
                        time.monotonic(),
                    )
        else:
            # With L3 enabled, transport and integrity errors bypass this branch.
            missing = load and len(successful) < len(keys)
        if load and pages is not None:
            if (
                not self._direct_pages
                and deadline is not None
                and time.monotonic() >= deadline
            ):
                successful = []
            elif len(successful) != len(keys):
                successful = self._verified_prefix(job.req_context, pages, successful)
        return _EicResult(
            missing=missing,
            job_id=job.job_id,
            success=len(successful) == len(keys),
            successful_keys=tuple(successful) if load else None,
            transfer_time=time.monotonic() - started,
            transfer_bytes=None if write_ack_unknown else bytes_transferred,
        )

    @staticmethod
    def _verified_prefix(
        context: ReqContext,
        pages: list[tuple[bytes, EicPageChunks]],
        successful: list[OffloadKey],
    ) -> list[OffloadKey]:
        valid = set(successful)
        ordered = [[key for key, _ in chunks.values()] for _, chunks in pages]
        positions = [context.get_offload_key_position(keys[0]) for keys in ordered]
        if all(position is not None for position in positions):
            ordered = [
                keys
                for _, keys in sorted(
                    zip(positions, ordered), key=lambda row: row[0] or 0
                )
            ]
        prefix = []
        for keys in ordered:
            if not valid.issuperset(keys):
                break
            prefix.extend(keys)
        return prefix

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext()

    def _read_budget_seconds(
        self, n_pages: int, reusable_tokens: int, transfer_bytes: int
    ) -> float:
        rate = self._read_recompute_tokens_per_second
        rate_bytes = self._observed_read_rate
        queued = (
            (self._pending_reads + len(self._waiting_reads))
            / max(self._read_lane_count, 1)
            if self._direct_pages
            else 0
        )
        io = _READ_SETUP_SECONDS + transfer_bytes / rate_bytes * (1.0 + queued)
        native_h2d = (
            n_pages * self._bytes_per_rank * self._ranks / _H2D_BYTES_PER_SECOND
        )
        rebuild = (
            native_h2d if self._canonical_groups and self._host_rank_count > 1 else 0
        )
        economic = (
            (0.8 * reusable_tokens - _BOUNDED_REPLAY_TOKENS) / rate
            - native_h2d
            - rebuild
        )
        rounded = math.ceil(io * 25) / 20
        hard_limit = self._read_timeout_ms / 1000 if self._read_timeout_ms else 60.0
        bounded = min(rounded, economic, hard_limit)
        return bounded if bounded >= io else 0.0

    def _request_read_deadline(self, req_context: ReqContext) -> float | None:
        length = req_context.prompt_tokens
        if self._read_recompute_tokens_per_second and length is not None:
            window = req_context.get_state(_EicReadWindow)
            if window is None:
                pages = max(0, length - 1) // self._page_tokens
                budget = self._read_budget_seconds(
                    pages, self._page_tokens * pages, pages * self._staging_stride
                )
                started = time.monotonic()
                window = _EicReadWindow(started, started + budget)
                req_context.set_state(window)
            return window.deadline
        if not self._read_timeout_ms:
            return None
        req_id = req_context.req_id
        deadline = self._read_deadlines.get(req_id)
        if deadline is None:
            deadline = time.monotonic() + self._read_timeout_ms / 1000
            self._read_deadlines[req_id] = deadline
        return deadline

    def lookup(
        self, key: OffloadKey, req_context: ReqContext, *, cached_only: bool = False
    ) -> LookupResult:
        l3 = req_context.get_state(L3Request) if self._l3_pub is not None else None
        if req_context.request_finished or (l3 is not None and l3.read_closed):
            return LookupResult.MISS
        state = req_context.get_state(_EicReadState)
        if state is not None:
            position = req_context.get_offload_key_position(key)
            if key in state.missing or (
                position is not None
                and state.first_gap is not None
                and position >= state.first_gap
            ):
                return LookupResult.MISS
            if state.active_job is not None:
                return LookupResult.RETRY
        length = req_context.prompt_tokens
        if length is not None and length < self._read_min_prompt_tokens:
            return LookupResult.MISS
        deadline = self._request_read_deadline(req_context)
        if deadline is not None and time.monotonic() >= deadline:
            # The request budget takes precedence over a late tail verdict.
            if l3 is not None:
                l3.close_reads(error=True)
            return LookupResult.MISS
        if l3 is not None:
            decision = l3.decide_lookup(
                req_context,
                key,
                self._lookup,
                self._l3_pub,
                self._lookup.check_tail,
                cached_only=cached_only,
            )
            if decision is not None:
                return decision
        verdict = (
            self._lookup.cached_verdict(key)
            if cached_only
            else self._lookup.lookup_verdict(key, req_context)
        )
        if verdict is None:
            return LookupResult.RETRY
        found = (
            l3.on_probe_result(verdict, req_context, key, self._l3_pub)
            if l3 is not None
            else verdict is LookupVerdict.HIT
        )
        return LookupResult.HIT if found else LookupResult.MISS

    def should_cascade(self, req_context: ReqContext) -> bool:
        length = req_context.prompt_tokens
        return self._accepting_writes() and (
            self._store_min_prompt_tokens == 0
            or (length is not None and length >= self._store_min_prompt_tokens)
        )

    def _accepting_writes(self) -> bool:
        return (
            self._stalled_write is None
            and self._write_probe is None
            and time.monotonic() >= self._write_resume_at
        )

    def select_cascade_keys(
        self, ready_keys: Collection[OffloadKey], is_ready: Callable[[OffloadKey], bool]
    ) -> Collection[OffloadKey]:
        if self._page_layout is None:
            return ready_keys
        return self._page_layout.cascade_keys(ready_keys, is_ready)

    def cascade_batches(
        self, keys: Collection[OffloadKey]
    ) -> Iterable[Collection[OffloadKey]]:
        if not self._max_store_pages_per_job:
            return super().cascade_batches(keys)
        by_page: dict[bytes, list[OffloadKey]] = {}
        for key in keys:
            by_page.setdefault(get_offload_block_hash(key), []).append(key)
        return (
            [key for page in pages for key in page]
            for pages in batched(by_page.values(), self._max_store_pages_per_job)
        )

    def submit_store(self, job_metadata: TransferJob) -> None:
        self._submit(job_metadata, load=False)

    def submit_load(self, job_metadata: TransferJob) -> None:
        self._submit(job_metadata, load=True)

    def notify_read_progress(self, event: threading.Event) -> None:
        self._read_progress_event = event
        self._lookup.notify_on_completion(event)

    def drain_lookup_results(self) -> None:
        self._lookup.drain_results()

    def has_read_capacity(self) -> bool:
        if self._read_lane_count:
            return (
                self._pending_reads < self._read_lane_count
                or len(self._waiting_reads) < self._max_pending_read_jobs
            )
        return len(self._pending) + len(self._retired_reads) < self._max_queued_jobs

    def _submit(self, job: TransferJob, *, load: bool) -> None:
        state = None
        if (
            load
            and self._l3_pub is not None
            and (l3 := job.req_context.get_state(L3Request))
            and (l3.read_closed or job.req_context.request_finished)
        ):
            self._reject_job(job, "read_closed")
            return
        if load and self._page_layout is not None:
            state = job.req_context.get_state(_EicReadState)
            if state is None:
                state = _EicReadState()
                job.req_context.set_state(state)
            if state.active_job is not None:
                if l3 := job.req_context.get_state(L3Request):
                    l3.reject_transition("overlapping load")
                    l3.close_reads()
                self._reject_job(job, "overlapping_read")
                return
        pending_jobs = len(self._pending) + len(self._retired_reads)
        pending_writes = pending_jobs - self._pending_reads
        if not load and self._write_receipts:
            logger.info(
                "EIC write epoch=%s job=%d stage=attempt pending_writes=%d "
                "max_queued_jobs=%d at=%.6f",
                self._engine_id,
                job.job_id,
                pending_writes,
                self._max_queued_jobs,
                time.monotonic(),
            )
        if self._read_lane_count:
            at_capacity = (
                not self.has_read_capacity()
                if load
                else pending_writes >= self._max_queued_jobs
            )
        else:
            at_capacity = pending_jobs >= self._max_queued_jobs
        write_suspended = not load and not self._accepting_writes()
        if at_capacity or write_suspended:
            reason = "write_suspended" if write_suspended else "queue_full"
            self._reject_job(job, reason)
            return
        track_bytes = self._host_budget is not None or (
            load and self._read_recompute_tokens_per_second
        )
        transfer_bytes = self._job_transfer_bytes(job) if track_bytes else 0
        deadline = (
            self._request_read_deadline(job.req_context)
            if load
            else self._deadline(self._write_timeout_ms)
        )
        if load and deadline is not None and time.monotonic() >= deadline:
            self._reject_job(job, "read_deadline")
            return
        if load and (window := job.req_context.get_state(_EicReadWindow)) is not None:
            pages = transfer_bytes // self._staging_stride
            # Native promotion supplies only the missing contiguous spans.
            # Budget their actual recomputation cost, not the whole prompt.
            budget = self._read_budget_seconds(
                pages, self._page_tokens * pages, transfer_bytes
            )
            deadline = min(window.deadline, window.started + budget)
            if deadline - time.monotonic() < transfer_bytes / self._observed_read_rate:
                logger.info(
                    "EIC request %s promotion %d skipped: "
                    "restore cost exceeds remaining read budget",
                    job.req_context.req_id,
                    job.job_id,
                )
                self._reject_job(job, "read_deadline")
                return
            job.req_context.set_state(_EicReadWindow(window.started, deadline))
        if self._host_budget is not None:
            lease = self._host_budget.reserve(transfer_bytes)
            if lease is None:
                logger.info(
                    "EIC host byte budget rejected job %d (%s)",
                    job.job_id,
                    "read" if load else "write",
                )
                self._reject_job(job, "host_byte_budget")
                return
            self._budget_leases[job.job_id] = lease
        acquire_by = None
        if load and self._max_pending_read_jobs:
            acquire_by = time.monotonic() + self._read_queue_wait_s
            if deadline is not None:
                acquire_by = min(acquire_by, deadline)
            if self._pending_reads >= self._read_lane_count:
                assert state is not None
                state.active_job = job.job_id
                self._waiting_reads[job.job_id] = (job, deadline, acquire_by)
                if self._read_progress_event is not None:
                    self._read_progress_event.set()
                return
        self._start_transfer(job, deadline, load=load, acquire_by=acquire_by)
        if state is not None:
            state.active_job = job.job_id
        if not load and self._write_receipts:
            logger.info(
                "EIC write epoch=%s job=%d stage=enqueued chunks=%d bytes=%d "
                "slots=%s deadline=%s at=%.6f",
                self._engine_id,
                job.job_id,
                len(job.chunk_ids),
                transfer_bytes,
                tuple(int(chunk) for chunk in job.chunk_ids),
                deadline,
                time.monotonic(),
            )

    def _start_transfer(
        self,
        job: TransferJob,
        deadline: float | None,
        *,
        load: bool,
        acquire_by: float | None,
    ) -> None:
        executor = self._read_executor if load else self._write_executor
        progress = _EicReadProgress(acquire_by) if load and self._direct_pages else None
        with self._read_admission_lock:
            self._pending_reads += int(load)
            try:
                future = executor.submit(
                    self._transfer, job, deadline, load=load, progress=progress
                )
            except BaseException:
                self._pending_reads -= int(load)
                self._release_budget(job.job_id)
                raise
        self._pending[job.job_id] = job, future, deadline
        if progress is not None:
            self._read_progress[job.job_id] = progress
        if not load and self._write_resume_at:
            self._write_probe = job.job_id
        if load and (event := self._read_progress_event) is not None:
            future.add_done_callback(lambda _: event.set())

    def next_read_queue_delay(self) -> float | None:
        if not self._waiting_reads:
            return None
        return max(
            0.0, min(t for _, _, t in self._waiting_reads.values()) - time.monotonic()
        )

    def _advance_read_queue(self) -> None:
        # A later job may have an earlier request deadline than the head.
        for jid, (job, deadline, acquire_by) in list(self._waiting_reads.items()):
            ctx = job.req_context
            l3 = ctx.get_state(L3Request)
            now = time.monotonic()
            if ctx.request_finished or (l3 and l3.read_closed):
                reason = "read_closed"
            elif deadline is not None and now >= deadline:
                reason = "read_deadline"
            elif now >= acquire_by:
                reason = "read_queue_deadline"
                if l3 is not None:
                    l3.close_reads()
            elif self._pending_reads < self._read_lane_count:
                del self._waiting_reads[jid]
                self._start_transfer(job, deadline, load=True, acquire_by=acquire_by)
                continue
            else:
                continue
            del self._waiting_reads[jid]
            self._reject_job(job, reason)

    def _reject_job(self, job: TransferJob, reason: str) -> None:
        if reason == "read_deadline" and (l3 := job.req_context.get_state(L3Request)):
            l3.close_reads(error=True)
        self._rejected.append((job, JobResult(job_id=job.job_id, success=False)))
        if job.is_promotion and self._read_progress_event is not None:
            self._read_progress_event.set()
        if not job.is_promotion and self._write_receipts:
            logger.info(
                "EIC write epoch=%s job=%d stage=rejected reason=%s at=%.6f",
                self._engine_id,
                job.job_id,
                reason,
                time.monotonic(),
            )

    def _job_transfer_bytes(self, job: TransferJob) -> int:
        keys = list(job.keys)
        chunks = [int(chunk) for chunk in job.chunk_ids]
        if self._page_layout is not None:
            pages = self._page_layout.partition(keys, chunks)
            return len(pages) * self._staging_stride
        return sum(
            _CHECKSUM_BYTES
            + sum(
                end - start
                for start, end in self._group_ranges[get_offload_group_idx(key)]
            )
            for key in keys
        )

    def _release_budget(self, job_id: int) -> None:
        lease = self._budget_leases.pop(job_id, None)
        if lease is not None:
            lease.release()

    def _reap_retired_reads(self) -> None:
        for job_id, (future, releasable) in list(self._retired_reads.items()):
            if future.done():
                del self._retired_reads[job_id]
                with self._read_admission_lock:
                    self._pending_reads -= 1
                self._release_budget(job_id)
                releasable.set()

    def get_finished_jobs(self) -> Iterable[JobResult]:
        self._reap_retired_reads()
        results, self._rejected = self._rejected, []
        for job_id, (job, future, deadline) in list(self._pending.items()):
            if (
                job.is_promotion
                and deadline is not None
                and time.monotonic() >= deadline
                and (l3 := job.req_context.get_state(L3Request))
            ):
                l3.close_reads(error=True)
            if (
                job.is_promotion
                and self._page_layout is not None
                and (
                    job.req_context.request_finished
                    or (
                        not future.done()
                        and deadline is not None
                        and time.monotonic() >= deadline
                    )
                )
            ):
                prefix: list[OffloadKey] = []
                progress = self._read_progress.get(job_id)
                if progress is not None and not job.req_context.request_finished:
                    with progress.lock:
                        loaded = progress.keys.copy()
                    assert self._page_layout is not None
                    pages = list(
                        self._page_layout.partition(job.keys, job.chunk_ids).items()
                    )
                    prefix = self._verified_prefix(job.req_context, pages, loaded)
                    if len(prefix) == len(job.keys):
                        # All slots are complete. Wait for the final lane and
                        # accounting cleanup before reporting full success.
                        continue
                del self._pending[job_id]
                self._read_progress.pop(job_id, None)
                releasable = None
                if future.done() or future.cancel():
                    with self._read_admission_lock:
                        self._pending_reads -= 1
                else:
                    releasable = threading.Event()
                    self._retired_reads[job_id] = future, releasable
                results.append(
                    (
                        job,
                        JobResult(
                            job_id,
                            False,
                            successful_keys=tuple(prefix),
                            deferred_release=releasable,
                        ),
                    )
                )
                continue
            if not future.done():
                if job.is_promotion or deadline is None or time.monotonic() < deadline:
                    continue
                # Only queued work can be cancelled safely. An active call
                # keeps its reservation and primary slots until it returns.
                if not future.cancel() and not future.done():
                    if self._stalled_write is None:
                        self._stalled_write = job_id
                        logger.error(
                            "EIC write epoch=%s job=%d still running past "
                            "deadline; suspending writes and retaining pinned slots",
                            self._engine_id,
                            job_id,
                        )
                    continue
            del self._pending[job_id]
            self._read_progress.pop(job_id, None)
            with self._read_admission_lock:
                self._pending_reads -= int(job.is_promotion)
            if future.cancelled():
                result = JobResult(job_id=job_id, success=False)
                if not job.is_promotion and self._write_receipts:
                    logger.info(
                        "EIC write epoch=%s job=%d stage=cancelled "
                        "reason=queue_deadline at=%.6f",
                        self._engine_id,
                        job_id,
                        time.monotonic(),
                    )
            else:
                try:
                    result = future.result()
                except Exception:
                    logger.exception("Unexpected EIC failure on job %s", job_id)
                    result = JobResult(job_id=job_id, success=False)
            if self._stalled_write == job_id:
                self._stalled_write = None
                self._write_resume_at = time.monotonic() + _WRITE_COOLDOWN_SECONDS
            if self._write_probe == job_id:
                self._write_probe = None
                self._write_resume_at = (
                    0.0
                    if result.success
                    else time.monotonic() + _WRITE_COOLDOWN_SECONDS
                )
            results.append((job, result))

        if self._waiting_reads:
            self._advance_read_queue()
            results.extend(self._rejected)
            self._rejected.clear()
        for job, result in results:
            try:
                if job.is_promotion:
                    self._record_read_result(job, result)
                ctx = job.req_context
                if self._l3_pub is not None and (l3 := ctx.get_state(L3Request)):
                    config = self._l3_pub.config
                    if job.is_promotion:
                        l3.on_load_finished(
                            ctx,
                            job.keys,
                            result,
                            config.strides,
                            isinstance(result, _EicResult) and result.missing,
                            config.domain,
                            self._l3_pub.send_json,
                        )
                    else:
                        l3.on_store_finished(
                            ctx,
                            job.keys,
                            config.strides,
                            result.success,
                            config.domain,
                            self._l3_pub.send_json,
                        )
                yield result
            finally:
                if result.deferred_release is None:
                    self._release_budget(job.job_id)
                if not job.is_promotion and self._write_receipts:
                    ack_bytes = result.transfer_bytes
                    logger.info(
                        "EIC write epoch=%s job=%d stage=reaped success=%s "
                        "ack_bytes=%s at=%.6f",
                        self._engine_id,
                        job.job_id,
                        result.success,
                        ack_bytes if ack_bytes is not None else "unknown",
                        time.monotonic(),
                    )

    def _record_read_result(self, job: TransferJob, result: JobResult) -> None:
        context = job.req_context
        state = context.get_state(_EicReadState)
        if state is not None and state.active_job == job.job_id:
            state.active_job = None
        if result.success:
            if self._direct_pages and result.transfer_bytes and result.transfer_time:
                sample = result.transfer_bytes / result.transfer_time
                # Ignore tiny probes where the per-call fixed cost dominates.
                if result.transfer_bytes >= 16 * self._staging_stride:
                    self._observed_read_rate = (
                        0.75 * self._observed_read_rate + 0.25 * sample
                        if self._read_ema_initialized
                        else sample
                    )
                    self._read_ema_initialized = True
            return
        missing = set(job.keys) - set(result.successful_keys or ())
        if state is None:
            self._lookup.mark_miss(missing)
            return
        state.missing.update(missing)
        for key in missing:
            position = context.get_offload_key_position(key)
            if position is not None and (
                state.first_gap is None or position < state.first_gap
            ):
                state.first_gap = position

    def on_request_finished(self, req_context: ReqContext) -> None:
        if self._l3_pub is not None and (l3 := req_context.get_state(L3Request)):
            l3.close_reads()
        if (
            self._waiting_reads
            and (state := req_context.get_state(_EicReadState))
            and state.active_job is not None
            and state.active_job in self._waiting_reads
        ):
            job, _, _ = self._waiting_reads.pop(state.active_job)
            self._reject_job(job, "read_closed")
        self._read_deadlines.pop(req_context.req_id, None)
        self._lookup.cleanup(req_context.req_id)

    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        self._lookup.flush()

    def has_pending_work(self) -> bool:
        return bool(
            self._pending
            or self._waiting_reads
            or self._rejected
            or self._retired_reads
        )

    def drain_jobs(self) -> None:
        # reset_cache invalidates the slots reserved for unstarted jobs.
        for job, _, _ in self._waiting_reads.values():
            self._reject_job(job, "reset")
        self._waiting_reads.clear()
        wait(
            [future for _, future, _ in self._pending.values()]
            + [future for future, _ in self._retired_reads.values()]
        )
        self._reap_retired_reads()

    def shutdown(self) -> None:
        self._lookup.shutdown()
        for jid in self._waiting_reads:
            self._release_budget(jid)
        self._waiting_reads.clear()
        self._read_executor.shutdown(wait=True)
        if self._write_executor is not self._read_executor:
            self._write_executor.shutdown(wait=True)
        if self._read_borrow_executor is not None:
            self._read_borrow_executor.shutdown(wait=True)
        if self._read_batch_executor is not None:
            self._read_batch_executor.shutdown(wait=True)
        if self._host_budget is not None:
            self._host_budget.close()
        self._resources.close()
