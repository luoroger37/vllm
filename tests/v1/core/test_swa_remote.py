# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
import mmap
import os
import subprocess
import time
from pathlib import Path

import msgspec
import pytest

from vllm.v1.core import swa_directory
from vllm.v1.worker.gpu.swa_remote import (
    Region,
    read_shared,
    read_window,
    store_generation,
)


def test_directory_lru_and_miss(tmp_path):
    exe = tmp_path / "directory"
    cpp = Path(swa_directory.__file__).with_suffix(".cpp")
    subprocess.run(["g++", "-std=c++17", cpp, "-o", exe], check=True)
    with subprocess.Popen([exe, "127.0.0.1", "0", "2"], stdout=subprocess.PIPE) as proc:
        try:
            port = int(proc.stdout.readline())
            publisher, reader = (
                swa_directory.DirectoryClient(f"tcp://127.0.0.1:{port}")
                for _ in range(2)
            )
            a, b, c = (bytes([i]) * 32 for i in range(3))
            put, get = publisher.rpc, reader.rpc
            assert put(b".") == b"?"
            assert put(b"+" + b"p" * 64) == b"+"
            assert put(b".") == b"ok"
            assert list(swa_directory.peers(get(b"+" + b"q" * 64))) == [b"p" * 64]
            assert list(swa_directory.peers(put(b"."))) == [b"q" * 64]
            for key in (a, b):
                assert get(key) == b""
                assert put(b"=" + key + b"s" * 48) == b"ok"
            assert get(a) == b"s" * 48
            assert put(b"=" + c + b"t" * 48) == b"ok"
            assert get(b) == b""
            assert get(c) == b"t" * 48
            assert put(b"-") == b"ok"
            assert get(c) == b""
            assert put(b".") == b"?"
            assert get(b".") == b"+"
            assert get(b".") == b"ok"
            publisher.close()
            reader.close()
        finally:
            proc.terminate()


def test_shared_generation_and_owner(monkeypatch):
    fd = os.memfd_create("swa-test")
    os.ftruncate(fd, 256)
    region = Region(os.getpid(), fd, os.fstat(fd).st_ino, 0, 256)
    dst = ctypes.create_string_buffer(128)

    def read():
        return read_shared(region, 128, ctypes.addressof(dst), 128, 2)

    try:
        with mmap.mmap(fd, 256) as mem:
            mem[128:136] = (2).to_bytes(8, "little")
            mem[192:] = b"8" * 64
            assert read() == "hit" and dst[64:] == mem[192:]
            copy = ctypes.memmove

            def overwrite(*args):
                copy(*args)
                mem[128:136] = (4).to_bytes(8, "little")

            monkeypatch.setattr(ctypes, "memmove", overwrite)
            assert read() == "stale"
            mem[128:136] = (3).to_bytes(8, "little")
            assert read() == "stale"
    finally:
        os.close(fd)
    assert read() in ("error", "stale")


@pytest.mark.parametrize(
    ("before", "after", "failure", "status", "reads"),
    [
        (2, 2, 0, "hit", 2),
        (1, 2, 0, "stale", 2),
        (2, 3, 0, "stale", 2),
        (2, 4, 0, "stale", 2),
        (4, 4, 0, "stale", 2),
        (2, 2, 1, "error", 1),
        (2, 2, 2, "error", 2),
    ],
)
def test_completion_order(before, after, failure, status, reads):
    src = ctypes.create_string_buffer(128)
    dst = ctypes.create_string_buffer(128)
    store_generation(ctypes.addressof(src), before, 5)
    src[64:] = b"8" * 64
    calls = []

    class Engine:
        def transfer_sync_read(self, endpoint, local, remote, size):
            calls.append(size)
            if len(calls) == failure:
                return -1
            ctypes.memmove(local, remote, size)
            store_generation(remote, after, 5)
            return 0

    assert (
        read_window(
            Engine(), ctypes.addressof(dst), 128, "peer:1", ctypes.addressof(src), 2
        )
        == status
    )
    assert calls == [128, 8][:reads]
    if status == "hit":
        assert dst[64:] == src[64:]


@pytest.mark.parametrize("chunk", [16, 32, 64, 128])
def test_remote_async_mla_fragment(monkeypatch, chunk):
    """Keep a single remote lease across the asynchronous MLA boundary."""
    import socket

    import msgspec

    from tests.v1.core.test_prefix_replay import (
        MockKVConfig,
        _host_scheduler,
        _new_req_data,
        create_model_runner_output,
        create_requests,
    )
    from vllm.v1.core.swa_exchange import Exchange, RemoteWindows

    scheduler = _host_scheduler(
        monkeypatch, 1, MockKVConfig(matched_tokens=512, is_async=True), chunk=chunk
    )
    scheduler.connector.get_loaded_kv_cache_group_ids = lambda request: (8,)
    (req,) = create_requests(1, num_tokens=640, block_size=32)
    host = scheduler.swa_host
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        listener.bind(b"")
        listener.listen(1)
        listener.settimeout(1)
        host.remote = RemoteWindows(Exchange(listener.getsockname(), "", b"", 1))
        scheduler.add_request(req)
        out = scheduler.schedule()
        assert not out.swa_host_plan.loads
        conn, _ = listener.accept()
        with conn:
            conn.settimeout(1)
            rid, seq, (end, digest), _deadline = msgspec.msgpack.decode(conn.recv(512))
            assert (end, digest) == host.key(req, 512)
            time.sleep(0.012)
            conn.sendall(msgspec.msgpack.encode((rid, seq, 1)))
            scheduler.update_from_output(
                out, create_model_runner_output([], finished_recving={req.request_id})
            )
            out = scheduler.schedule()
            new = _new_req_data(out, req)
            assert new.num_computed_tokens == 512 and new.replay_start == 0
            assert out.num_scheduled_tokens[req.request_id] == chunk
            assert out.swa_host_plan.consumer_starts == {req.request_id: 512}
            (copy,) = out.swa_host_plan.loads
            assert copy.slot == 1 and copy.end == 512
            assert (
                msgspec.msgpack.decode(conn.recv(512)) == [rid, seq, True]
                and not host.remote.pending
            )


def test_lease_replaced_on_partial_hit():
    import socket

    from vllm.v1.core.swa_exchange import Exchange, RemoteWindows

    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        listener.bind(b"")
        listener.listen(1)
        listener.settimeout(1)
        client = RemoteWindows(Exchange(listener.getsockname(), "", b""))
        a, b = (2048, b"a"), (1024, b"b")
        client.start("first", a)
        conn, _ = listener.accept()
        with conn:
            conn.settimeout(1)
            assert msgspec.msgpack.decode(conn.recv(512))[1] == 1
            conn.sendall(msgspec.msgpack.encode(("first", 1, 8)))
            client.start("first", b)
            assert msgspec.msgpack.decode(conn.recv(512)) == ["first", 1, False]
            assert msgspec.msgpack.decode(conn.recv(512))[1] == 2
            assert client.resolve("first", b) is None
            assert not client.pending
            assert msgspec.msgpack.decode(conn.recv(512)) == ["first", 2, False]
            assert client.resolve("sync", b) is None
            assert client.sock.gettimeout() == 0
            client.start("a", a)
            client.start("b", b)
            assert msgspec.msgpack.decode(conn.recv(512))[1] == 3
            assert msgspec.msgpack.decode(conn.recv(512))[1] == 4
            conn.sendall(msgspec.msgpack.encode(("b", 4, 10)))
            conn.sendall(msgspec.msgpack.encode(("a", 3, 20)))
            assert client.resolve("a", a) == 20
            assert client.resolve("b", b) == 10
            client.close()


@pytest.mark.parametrize("preempt", [False, True])
def test_pending_remote_window_is_discarded(monkeypatch, preempt):
    import socket

    from tests.v1.core.test_prefix_replay import (
        _host_scheduler,
        create_requests,
    )
    from vllm.v1.core.swa_exchange import Exchange, RemoteWindows
    from vllm.v1.request import RequestStatus

    scheduler = _host_scheduler(monkeypatch, 1, chunk=16)
    (req,) = create_requests(1, num_tokens=640, block_size=32)
    scheduler.add_request(req)
    scheduler.schedule()
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        listener.bind(b"")
        listener.listen(1)
        listener.settimeout(1)
        host = scheduler.swa_host
        host.remote = RemoteWindows(Exchange(listener.getsockname(), "", b"", 1))
        host.prefetch(req, 512)
        conn, _ = listener.accept()
        with conn:
            conn.settimeout(1)
            assert conn.recv(512)
            if preempt:
                scheduler.running.remove(req)
                scheduler._preempt_request(req, 0.0)
            else:
                scheduler.finish_requests(
                    [req.request_id], RequestStatus.FINISHED_ABORTED
                )
            assert not host.remote.pending
            assert msgspec.msgpack.decode(conn.recv(512)) == [req.request_id, 1, False]
            assert req.swa_restore_end == req.consumer_kv_start == 0


def test_no_remote_query_on_ineligible_or_local_prefix(monkeypatch):
    from unittest.mock import Mock

    from tests.v1.core.test_prefix_replay import _host_scheduler, create_requests
    from vllm.v1.core.swa_exchange import RemoteWindows

    scheduler = _host_scheduler(monkeypatch, 1)
    (req,) = create_requests(1, num_tokens=640, block_size=32)
    host = scheduler.swa_host
    host.remote = Mock(spec=RemoteWindows, pending={})
    req.sampling_params.prompt_logprobs = 0
    host.speculate(req, 0)
    assert host.lookup(req, 512) is None
    req.sampling_params.prompt_logprobs = None
    host.speculate(req, 0)
    host.prefetch(req, 576)
    assert host.lookup(req, 576) is None
    host.slots[host.key(req, 512)] = 0
    host.speculate(req, 0)
    assert host.lookup(req, 512) == 0
    host.remote.start.assert_not_called()
    host.remote.resolve.assert_not_called()

    host.slots.clear()
    req.kv_transfer_params = {"l3_hit_hint": 512}
    host.speculate(req, 0)
    host.remote.start.assert_called_once_with(req.request_id, host.key(req, 512))


def test_peer_failure_isolates_staging():
    import threading
    from collections import deque
    from unittest.mock import Mock

    from vllm.v1.worker.gpu.swa_remote import Location, RemotePool

    pool = RemotePool.__new__(RemotePool)
    pool.lock = threading.Lock()
    pool.cooldown = {}
    pool.free = deque([1])
    pool.leases = {}
    pool.engine = Mock()
    pool.engine.transfer_sync_read.return_value = -1
    pool.size = 128
    pool.base = 0
    peer = Location("failed", 1, 2, "src", 0)
    for i in range(2):
        pool.leases["a", i] = None
        pool._read(None, ("a", i), (128, b"x"), time.monotonic() + 2, peer)
        assert pool._cooling("failed") and not pool._cooling("ok")
        assert not pool.leases and list(pool.free) == [1]
    pool.engine.transfer_sync_read.assert_called_once()


def test_no_wait_even_with_outstanding_window():
    import socket
    from unittest.mock import patch

    from vllm.v1.core.swa_exchange import Exchange, RemoteWindows

    key = (128, b"a")
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        listener.bind(b"")
        listener.listen()
        client = RemoteWindows(Exchange(listener.getsockname(), "", b""))
        with patch(
            "vllm.v1.core.swa_exchange.time.monotonic", return_value=1.0
        ) as clock:
            client.start("a", key)
            client.start("b", key)
            client.start("c", key)
            conn, _ = listener.accept()
            with conn:
                assert not client.sock.getblocking()
                assert client.resolve("missing", key) is None
                assert client.resolve("a", key) is None
                conn.send(msgspec.msgpack.encode(("b", 2, 7)))
                clock.return_value = 1.042
                assert client.resolve("b", key) == 7
                client.commit("b", 7)
                conn.send(msgspec.msgpack.encode(("c", 3, 8)))
                clock.return_value = 1.201
                assert client.resolve("c", key) == 8
                client.discard("c")
                assert not client.pending
        client.close()
