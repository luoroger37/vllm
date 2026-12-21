# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes

import pytest

from vllm.v1.core.swa_directory import SwaDirectory
from vllm.v1.worker.gpu.swa_remote import read_window, store_generation


def test_directory_lru_and_miss():
    directory = SwaDirectory(2)
    a, b, c = (bytes([i]) * 32 for i in range(3))
    for key in (a, b):
        assert not directory.handle(key)
        directory.handle(key + b"signed-location")
    assert directory.handle(a) == b"signed-location"
    directory.handle(c + b"next")
    assert not directory.handle(b)
    assert not directory.handle(b"short")
    assert directory.handle(a) == b"signed-location"
    assert directory.handle(c) == b"next"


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
            (end, digest), _deadline = msgspec.msgpack.decode(conn.recv(512))
            assert (end, digest) == host.key(req, 512)
            conn.sendall((1).to_bytes(4, "big"))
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
            assert conn.recv(1) == b"+" and not host.remote.pending


def test_lease_replaced_on_partial_hit():
    import socket

    from vllm.v1.core.swa_exchange import Exchange, RemoteWindows

    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        listener.bind(b"")
        listener.listen(1)
        listener.settimeout(1)
        config = Exchange(listener.getsockname(), "", b"", 0.001)
        client = RemoteWindows(config)
        client.start("first", (2048, b"a"))
        conn, _ = listener.accept()
        with conn:
            conn.settimeout(1)
            assert conn.recv(512)
            conn.sendall((8).to_bytes(4, "big"))
            client.start("first", (1024, b"b"))
            with pytest.raises(ConnectionResetError):
                conn.recv(1)
        # Timeout while the peer still holds the second lease must replay.
        with listener.accept()[0] as conn:
            assert conn.recv(512)
            assert client.resolve("first", (1024, b"b")) is None
            assert not client.pending
            assert conn.recv(1) == b""
    assert client.resolve("first", (1024, b"b")) is None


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
            assert conn.recv(1) == b""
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
    host.prefetch(req, 576)
    assert host.lookup(req, 576) is None
    host.slots[host.key(req, 512)] = 0
    host.speculate(req, 0)
    assert host.lookup(req, 512) == 0
    host.remote.start.assert_not_called()
    host.remote.resolve.assert_not_called()
