# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only access to committed producer windows on other Prefill workers."""

import ctypes as ct
import hmac
import queue
import secrets
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import msgspec
import torch
import zmq

from vllm.logger import init_logger
from vllm.v1.core.swa_exchange import Exchange, Key

if TYPE_CHECKING:
    from vllm.v1.core.swa_host import WindowCopy

logger = init_logger(__name__)
HEADER = 64
STAGING = 8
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


class Location(msgspec.Struct, array_like=True):
    endpoint: str
    address: int
    generation: int
    engine_id: str
    dp: int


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

    def __init__(self, config: Exchange, worker, host: torch.Tensor, layout: bytes):
        self.config = config
        self.engine = worker.engine
        self.endpoint = f"{worker.hostname}:{worker.rpc_port}"
        self.identity = (worker.engine_id, worker.dp_rank)
        self.secret = hmac.digest(config.secret, layout, "sha256")
        self.host = host
        self.base = host.data_ptr()
        self.size = host.stride(0)
        assert self.base % HEADER == self.size % HEADER == 0 and host.is_pinned()
        self.capacity = len(host) - STAGING
        self.generation = secrets.randbits(62) << 1
        self.free: queue.SimpleQueue[int] = queue.SimpleQueue()
        for i in range(self.capacity, len(host)):
            self.free.put(i)
        self.stop = threading.Event()
        self.outbox: queue.Queue[bytes] = queue.Queue(self.capacity)
        self.local = threading.local()
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.server.bind(config.address)
        self.server.listen(STAGING)
        self.server.settimeout(0.1)
        if self.engine.register_memory(self.base, host.nbytes) != 0:
            self.server.close()
            raise RuntimeError("cannot register SWA pinned pool")
        self.context = zmq.Context()
        self.readers = ThreadPoolExecutor(STAGING, thread_name_prefix="swa_read")
        self.completions = ThreadPoolExecutor(1, thread_name_prefix="swa_event")
        self.listener = threading.Thread(target=self._listen, daemon=True)
        self.publisher = threading.Thread(target=self._publish, daemon=True)
        self.listener.start()
        self.publisher.start()

    def close(self) -> None:
        self.stop.set()
        self.listener.join()
        self.server.close()
        self.publisher.join()
        self.readers.shutdown(wait=True)
        self.completions.shutdown(wait=True)
        self.context.destroy(linger=0)
        if self.engine.unregister_memory(self.base) != 0:
            raise RuntimeError("cannot deregister SWA pinned pool")

    def _rpc(self, data: bytes) -> bytes:
        sock = getattr(self.local, "sock", None)
        if sock is None:
            sock = self.context.socket(zmq.REQ)
            sock.linger = 0
            sock.maxmsgsize = 1024
            sock.rcvtimeo = sock.sndtimeo = int(self.config.timeout * 1000)
            sock.connect(self.config.directory)
            self.local.sock = sock
        try:
            sock.send(data)
            return sock.recv()
        except zmq.ZMQError:
            sock.close()
            self.local.sock = None
            return b""

    def _publish(self) -> None:
        while not self.stop.is_set():
            try:
                frame = self.outbox.get(timeout=0.1)
            except queue.Empty:
                continue
            self._rpc(frame)

    def invalidate(self, copies) -> None:
        self.generation += 2
        for copy in copies:
            store_generation(
                self.base + copy.slot * self.size, self.generation - 1, _SEQ_CST
            )

    def publish(self, copies) -> None:
        self.completions.submit(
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
            body = msgspec.msgpack.encode(
                Location(self.endpoint, addr, generation, *self.identity)
            )
            frame = key + hmac.digest(self.secret, key + body, "sha256") + body
            try:
                self.outbox.put_nowait(frame)
            except queue.Full:
                # A missing advertisement is a replay, never a blocked D2H.
                logger.warning_once("SWA directory publication queue full")

    def _key(self, key: Key) -> bytes:
        return hmac.digest(self.secret, msgspec.msgpack.encode(key), "sha256")

    def _lookup(self, window: Key) -> Location | None:
        key = self._key(window)
        reply = self._rpc(key)
        if not reply:
            return None
        signature, body = reply[:32], reply[32:]
        if not hmac.compare_digest(
            signature, hmac.digest(self.secret, key + body, "sha256")
        ):
            return None
        peer = msgspec.msgpack.decode(body, type=Location)
        if (peer.engine_id, peer.dp) == self.identity:
            return None
        return peer

    def _listen(self) -> None:
        while not self.stop.is_set():
            try:
                conn, _ = self.server.accept()
            except TimeoutError:
                continue
            try:
                slot = self.free.get_nowait()
            except queue.Empty:
                conn.close()
                continue
            self.readers.submit(self._serve, conn, slot)

    def _serve(self, conn: socket.socket, slot: int) -> None:
        committed = False
        with conn:
            try:
                conn.settimeout(0.1)
                window, deadline = msgspec.msgpack.decode(
                    conn.recv(512), type=tuple[Key, float]
                )
                peer = self._lookup(window)
                if peer is None or time.monotonic() >= deadline:
                    return
                result = read_window(
                    self.engine,
                    self.base + slot * self.size,
                    self.size,
                    peer.endpoint,
                    peer.address,
                    peer.generation,
                )
                if result != "hit" or time.monotonic() >= deadline:
                    return
                conn.sendall(slot.to_bytes(4, "big"))
                # Admission can be deferred. EOF discards the tentative load.
                while not self.stop.is_set():
                    try:
                        committed = conn.recv(1) == b"+"
                        return
                    except TimeoutError:
                        continue
            except (OSError, msgspec.DecodeError):
                return
            finally:
                # No timeout can free a destination while its sync READ runs.
                if not committed:
                    self.free.put(slot)

    def consumed(self, slots: list[int]) -> None:
        if slots:
            self.completions.submit(
                self._recycle, torch.cuda.current_stream().record_event(), slots
            )

    def _recycle(self, event, slots: list[int]) -> None:
        event.synchronize()
        for slot in slots:
            self.free.put(slot)
