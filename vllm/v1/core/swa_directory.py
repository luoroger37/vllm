# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent TCP client for the SWA directory. One caller per connection."""

import socket
from collections.abc import Iterator


def peers(reply: bytes) -> Iterator[bytes]:
    """Membership changes include a snapshot of length-prefixed signed peers."""
    offset = 1
    while offset + 2 <= len(reply):
        size = int.from_bytes(reply[offset : offset + 2], "big")
        offset += 2
        if size > 1024 or offset + size > len(reply):
            return
        yield reply[offset : offset + size]
        offset += size


class DirectoryClient:
    def __init__(self, address: str):
        host, port = address.removeprefix("tcp://").rsplit(":", 1)
        self.address = host, int(port)
        self.sock: socket.socket | None = None

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close()
            self.sock = None

    def rpc(self, frame: bytes) -> bytes | None:
        try:
            if self.sock is None:
                self.sock = socket.create_connection(self.address, timeout=0.02)
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.sock.sendall(len(frame).to_bytes(2, "big") + frame)
            # One request outstanding, so the next frame can never be coalesced.
            data = self.sock.recv(4096)
            if len(data) == 1:
                data += self.sock.recv(1)
            if len(data) < 2:
                raise ConnectionError("directory closed")
            size = int.from_bytes(data[:2], "big") + 2
            while len(data) < size:
                chunk = self.sock.recv(size - len(data))
                if not chunk:
                    raise ConnectionError("incomplete directory reply")
                data += chunk
            return data[2:]
        except OSError:
            self.close()
            return None
