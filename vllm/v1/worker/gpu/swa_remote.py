# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only access to committed producer windows on other Prefill workers."""

import ctypes as ct
import hmac
import mmap
import os
import secrets
import select
import socket
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import TYPE_CHECKING

import msgspec
import numpy as np
import torch
from prometheus_client import Counter, Gauge, Histogram

from vllm.logger import init_logger
from vllm.v1.core.swa_directory import DirectoryClient, peers
from vllm.v1.core.swa_exchange import Exchange, Key

if TYPE_CHECKING:
    from vllm.v1.core.swa_host import WindowCopy

logger = init_logger(__name__)
HEADER = 64
_results = Counter("vllm:swa_remote_lookups", "Remote window decisions", ["result"])
_bins = (
    0.00005,
    0.0001,
    0.0002,
    0.0003,
    0.0004,
    0.0006,
    0.001,
    0.002,
    0.005,
    0.01,
    0.05,
    0.2,
    1,
    8,
)
_rdma = Histogram(
    "vllm:swa_remote_rdma_seconds", "Two completed RDMA reads", buckets=_bins
)
_directory = Histogram(
    "vllm:swa_remote_directory_seconds", "Directory query RTT", buckets=_bins
)
_levels = Gauge(
    "vllm:swa_remote_current",
    "Remote SWA resources",
    ["kind"],
    multiprocess_mode="livesum",
)

# Aligned, seq_cst CPU stores to coherent pinned memory. The publishing
# thread must not commit an older generation over a newer DMA in flight.
_atomic = ct.CDLL("libatomic.so.1")
store_generation = _atomic.__atomic_store_8
store_generation.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_int]
store_generation.restype = None
_compare = _atomic.__atomic_compare_exchange_8
_compare.argtypes = [
    ct.c_void_p,
    ct.POINTER(ct.c_uint64),
    ct.c_uint64,
    ct.c_bool,
    ct.c_int,
    ct.c_int,
]
_compare.restype = ct.c_bool
_SEQ_CST = 5


_load = _atomic.__atomic_load_8
_load.argtypes = [ct.c_void_p, ct.c_int]
_load.restype = ct.c_uint64


class Region(msgspec.Struct, frozen=True, array_like=True):
    pid: int
    fd: int
    inode: int
    base: int
    length: int


def shared_pool(rows: int, width: int) -> tuple[torch.Tensor, int]:
    """Use the same pinned bytes for CUDA, local readers and the TE MR."""
    fd = os.memfd_create("swa-host")
    length = rows * width
    try:
        os.ftruncate(fd, length)
        data = mmap.mmap(fd, length)
        host = torch.frombuffer(data, dtype=torch.uint8).view(rows, width)
        err = torch.cuda.cudart().cudaHostRegister(host.data_ptr(), length, 0)
        if int(err):
            raise RuntimeError(f"SWA cudaHostRegister: {err}")
        return host, fd
    except (RuntimeError, OSError, ValueError):
        os.close(fd)
        raise


@lru_cache(maxsize=16)
def _mapping(region: Region) -> np.ndarray:
    # Do not map staging or scratch slots into a peer. PID and FD may be
    # reused on restart, so check the signed inode of the opened descriptor.
    with open(f"/proc/{region.pid}/fd/{region.fd}", "rb") as source:
        if os.fstat(source.fileno()).st_ino != region.inode:
            raise FileNotFoundError("SWA pool replaced")
        view = mmap.mmap(source.fileno(), region.length, access=mmap.ACCESS_READ)
    return np.frombuffer(view, dtype=np.uint8)


def read_shared(region: Region, src: int, dst: int, size: int, expected: int) -> str:
    offset = src - region.base
    if offset < 0 or offset + size > region.length or offset % size:
        return "stale"
    try:
        view = _mapping(region)
        if os.stat(f"/proc/{region.pid}/fd/{region.fd}").st_ino != region.inode:
            return "stale"
    except (OSError, ValueError):
        return "error"
    addr = view.ctypes.data + offset
    if expected & 1 or not expected or _load(addr, _SEQ_CST) != expected:
        return "stale"
    ct.memmove(dst, addr, size)
    return "hit" if _load(addr, _SEQ_CST) == expected else "stale"


class Location(msgspec.Struct, array_like=True):
    endpoint: str
    address: int
    generation: int
    engine_id: str
    dp: int
    region: Region | None = None


def read_window(
    engine, dst: int, size: int, endpoint: str, src: int, expected: int
) -> str:
    """Both calls wait for CQE. The second result goes in the local padding."""
    try:
        if engine.transfer_sync_read(endpoint, dst, src, size) != 0:
            return "error"
        if engine.transfer_sync_read(endpoint, dst + 8, src, 8) != 0:
            return "error"
    except (RuntimeError, OSError):
        return "error"
    first, last = (ct.c_uint64 * 2).from_address(dst)
    if not expected or expected & 1 or first != expected or last != expected:
        return "stale"
    return "hit"


class RemotePool:
    """Only the owning GPU process uses its MooncakeConnector's engine."""

    def __init__(
        self, config: Exchange, worker, host: torch.Tensor, layout: bytes, fd: int
    ):
        self.config = config
        self.engine = worker.engine
        self.endpoint = f"{worker.hostname}:{worker.rpc_port}"
        self.identity = (worker.engine_id, worker.dp_rank)
        self.secret = hmac.digest(config.secret, layout, "sha256")
        self.host = host
        self.base = host.data_ptr()
        self.size = host.stride(0)
        assert self.base % HEADER == self.size % HEADER == 0 and host.is_pinned()
        self.capacity = len(host) - config.staging - 1
        self.region = Region(
            os.getpid(), fd, os.fstat(fd).st_ino, self.base, self.capacity * self.size
        )
        self.scratch = self.base + (len(host) - 1) * self.size
        self.generation = secrets.randbits(62) << 1
        self.free = deque(range(self.capacity, len(host) - 1))
        self.leases: dict[tuple[str, int], int | None] = {}
        self.lock = threading.Lock()
        self.cooldown: dict[str, float] = {}
        self.lanes: dict[str, deque] = {}
        self.stop = threading.Event()
        self.changed = threading.Event()
        self.latest: dict[int, bytes] = {}
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.server.bind(config.address)
        self.server.listen(1)
        self.server.settimeout(0.1)
        if self.engine.register_memory(self.base, host.nbytes) != 0:
            self.server.close()
            self._unpin()
            raise RuntimeError("cannot register SWA pinned pool")
        self.lookup = DirectoryClient(config.directory)
        self.publish_client = DirectoryClient(config.directory)
        # One connected query socket per DP. Never run TE calls on this
        # thread: even a single dead owner can keep one reader busy for seconds.
        self.queries = ThreadPoolExecutor(1, thread_name_prefix="swa_query")
        self.queries.submit(self.lookup.rpc, b"").result()
        self.readers = ThreadPoolExecutor(4, thread_name_prefix="swa_read")
        self.warmer = ThreadPoolExecutor(1, thread_name_prefix="swa_warm")
        self.saves = ThreadPoolExecutor(1, thread_name_prefix="swa_save")
        self.loads = ThreadPoolExecutor(1, thread_name_prefix="swa_recycle")
        self.listener = threading.Thread(target=self._listen, daemon=True)
        self.publisher = threading.Thread(target=self._publish, daemon=True)
        self.listener.start()
        self.publisher.start()

    def close(self) -> None:
        self.stop.set()
        self.changed.set()
        self.publisher.join()
        self.listener.join()
        self.server.close()
        for pool in (self.warmer, self.queries, self.readers, self.loads, self.saves):
            pool.shutdown()
        _mapping.cache_clear()
        self.lookup.close()
        self.publish_client.close()
        # Peers that raced withdrawal may already have posted a READ.
        time.sleep(0.05)
        if self.engine.unregister_memory(self.base) != 0:
            raise RuntimeError("cannot deregister SWA pinned pool")

        self._unpin()

    def _unpin(self) -> None:
        os.close(self.region.fd)
        err = torch.cuda.cudart().cudaHostUnregister(self.base)
        if int(err):
            raise RuntimeError(f"SWA cudaHostUnregister: {err}")

    def _sign(self, key: bytes, addr: int, generation: int) -> bytes:
        body = msgspec.msgpack.encode(
            Location(self.endpoint, addr, generation, *self.identity, self.region)
        )
        return hmac.digest(self.secret, key + body, "sha256") + body

    def _peer(self, key: bytes, frame: bytes) -> Location | None:
        signature, body = frame[:32], frame[32:]
        if not hmac.compare_digest(
            signature, hmac.digest(self.secret, key + body, "sha256")
        ):
            return None
        peer = msgspec.msgpack.decode(body, type=Location)
        return None if peer.endpoint == self.endpoint else peer

    def _same_host(self, peer: Location) -> bool:
        return (
            peer.region is not None
            and self.endpoint.rsplit(":", 1)[0] == peer.endpoint.rsplit(":", 1)[0]
        )

    def _warm(self, peer: Location) -> None:
        if self._same_host(peer):
            return
        # Tiny reads open only a subset of the QPs used by striped transfers.
        for size in (8,) + (self.size,) * 8:
            if self.stop.is_set() or self._cooling(peer.endpoint):
                return
            try:
                if (
                    self.engine.transfer_sync_read(
                        peer.endpoint, self.scratch, peer.address, size
                    )
                    == 0
                ):
                    continue
            except (OSError, RuntimeError):
                pass
            self._trip(peer.endpoint)
            return

    def _publish(self) -> None:
        hello = b"+" + self._sign(b"+", self.scratch, 0)
        known: set[str] = set()
        sent: dict[int, bytes] = {}
        heartbeat = 0.0
        rpc = self.publish_client.rpc
        while not self.stop.is_set():
            self.changed.clear()
            now = time.monotonic()
            if now >= heartbeat:
                reply = rpc(b".")
                if reply == b"?":
                    # A new directory or connection knows none of our live slots.
                    reply = rpc(hello)
                    sent.clear()
                if reply and reply.startswith(b"+"):
                    current = set()
                    for data in peers(reply):
                        peer = self._peer(b"+", data)
                        if peer:
                            current.add(peer.endpoint)
                            if peer.endpoint not in known:
                                self.warmer.submit(self._warm, peer)
                    known = current
                heartbeat = now + (3 if reply else 1)
                with self.lock:
                    self.cooldown = {k: t for k, t in self.cooldown.items() if t > now}
                    _levels.labels("circuit").set(len(self.cooldown))
            for slot, frame in self.latest.copy().items():
                if self.stop.is_set() or sent.get(slot) == frame:
                    continue
                status = rpc(frame)
                if status != b"ok":
                    if status == b"?":
                        heartbeat = 0.0
                    break
                sent[slot] = frame
            self.changed.wait(max(0.0, heartbeat - time.monotonic()))
        rpc(b"-")

    def invalidate(self, copies) -> None:
        self.generation += 2
        for copy in copies:
            store_generation(
                self.base + copy.slot * self.size, self.generation - 1, _SEQ_CST
            )

    def publish(self, copies) -> None:
        self.saves.submit(
            self._complete,
            torch.cuda.current_stream().record_event(),
            self.generation,
            tuple(copies),
        )

    def _complete(
        self, event, generation: int, copies: tuple["WindowCopy", ...]
    ) -> None:
        event.synchronize()
        for copy in copies:
            addr = self.base + copy.slot * self.size
            old = ct.c_uint64(generation - 1)
            if not _compare(addr, ct.byref(old), generation, False, _SEQ_CST, _SEQ_CST):
                continue
            key = self._key((copy.end, copy.digest))
            self.latest[copy.slot] = b"=" + key + self._sign(key, addr, generation)
        self.changed.set()

    def _key(self, key: Key) -> bytes:
        return hmac.digest(self.secret, msgspec.msgpack.encode(key), "sha256")

    def _cooling(self, endpoint: str) -> bool:
        return self.cooldown.get(endpoint, 0.0) > time.monotonic()

    def _trip(self, endpoint: str) -> None:
        with self.lock:
            self.cooldown[endpoint] = time.monotonic() + 30
            _levels.labels("circuit").set(len(self.cooldown))

    def _listen(self) -> None:
        while not self.stop.is_set():
            try:
                conn, _ = self.server.accept()
            except TimeoutError:
                continue
            with conn:
                conn.setblocking(False)
                while not self.stop.is_set():
                    if not select.select([conn], [], [], 0.1)[0]:
                        continue
                    try:
                        msg = conn.recv(4096)
                        if not msg:
                            break
                        self._accept(conn, msgspec.msgpack.decode(msg))
                    except (ConnectionResetError, msgspec.DecodeError):
                        break
                with self.lock:
                    for slot in self.leases.values():
                        if slot is not None:
                            self._release(slot)
                    self.leases.clear()

    def _accept(self, conn, msg) -> None:
        rid, seq, value, *tail = msg
        token = (rid, seq)
        with self.lock:
            if not tail:
                slot = self.leases.pop(token, None)
                if value:
                    assert slot is not None
                    _results.labels("hit").inc()
                elif slot is not None:
                    self._release(slot)
                    _results.labels("timeout").inc()
                return
            if len(self.leases) >= self.config.staging:
                _results.labels("slot_full").inc()
                return
            self.leases[token] = None
        self.queries.submit(self._lookup, conn, token, tuple(value), tail[0])

    def _lookup(self, conn, token, window: Key, deadline: float) -> None:
        key = self._key(window)
        start = time.monotonic()
        reply = self.lookup.rpc(key)
        elapsed = time.monotonic() - start
        peer = self._peer(key, reply) if reply else None
        _directory.observe(elapsed)
        with self.lock:
            if peer is None:
                self.leases.pop(token, None)
                _results.labels("miss" if reply is not None else "timeout").inc()
                return
            # At most one in-flight transfer per peer, even before its first
            # failure. Other peers and P->D continue on their own lanes.
            if self._cooling(peer.endpoint):
                self.leases.pop(token, None)
                _results.labels("circuit_open").inc()
                return
            jobs = self.lanes.get(peer.endpoint)
            if jobs is None:
                jobs = self.lanes[peer.endpoint] = deque()
            jobs.append((conn, token, window, deadline, peer))
            if len(jobs) > 1:
                return
        self.readers.submit(self._drain, peer.endpoint, jobs)

    def _drain(self, endpoint: str, jobs: deque) -> None:
        while True:
            self._read(*jobs[0])
            with self.lock:
                jobs.popleft()
                if not jobs:
                    del self.lanes[endpoint]
                    return

    def _read(self, conn, token, window, deadline, peer) -> None:
        with self.lock:
            if token not in self.leases or time.monotonic() >= deadline:
                result = "timeout"
            elif self._cooling(peer.endpoint):
                result = "circuit_open"
            elif not self.free:
                result = "slot_full"
            else:
                slot = self.free.popleft()
                _levels.labels("staging").inc()
                result = None
            if result is not None:
                self.leases.pop(token, None)
                _results.labels(result).inc()
                return
        start = time.monotonic()
        dst = self.base + slot * self.size
        if self._same_host(peer):
            assert peer.region is not None
            result = read_shared(
                peer.region, peer.address, dst, self.size, peer.generation
            )
        else:
            result = read_window(
                self.engine,
                dst,
                self.size,
                peer.endpoint,
                peer.address,
                peer.generation,
            )
            _rdma.observe(time.monotonic() - start)
        if result == "error":
            self._trip(peer.endpoint)
        with self.lock:
            if result == "hit":
                if token in self.leases and time.monotonic() < deadline:
                    try:
                        conn.send(msgspec.msgpack.encode((*token, slot)))
                    except OSError:
                        result = "error"
                    else:
                        self.leases[token] = slot
                        return
                else:
                    result = "timeout"
            self.leases.pop(token, None)
            self._release(slot)
            _results.labels(result).inc()

    def _release(self, slot: int) -> None:
        self.free.append(slot)
        _levels.labels("staging").dec()

    def consumed(self, slots: list[int]) -> None:
        if slots:
            self.loads.submit(
                self._recycle, torch.cuda.current_stream().record_event(), slots
            )

    def _recycle(self, event, slots: list[int]) -> None:
        event.synchronize()
        for slot in slots:
            self._release(slot)
