# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-memory SWA locations. Only opaque keys and signed descriptors cross here."""

import argparse
import time
from collections import OrderedDict

import zmq


class SwaDirectory:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.entries: OrderedDict[bytes, tuple[bytes, bytes, float]] = OrderedDict()
        self.peers: dict[bytes, tuple[float, bytes]] = {}

    def expire(self, now: float) -> None:
        for owner, (until, _) in list(self.peers.items()):
            if until <= now:
                self.withdraw(owner)

    def withdraw(self, owner: bytes) -> None:
        self.peers.pop(owner, None)
        for key in [k for k, (peer, _, _) in self.entries.items() if peer == owner]:
            del self.entries[key]

    def handle(self, owner: bytes, frame: bytes) -> list[bytes]:
        if len(frame) == 32:
            hit = self.entries.get(frame)
            if hit is None:
                return [b""]
            if hit[2] <= time.monotonic():
                del self.entries[frame]
                return [b""]
            self.entries.move_to_end(frame)
            return [hit[1]]
        if frame == b"-":
            self.withdraw(owner)
        elif frame.startswith(b"+") and len(frame) > 33:
            if owner in self.peers or len(self.peers) < self.capacity:
                self.peers[owner] = (time.monotonic() + 5, frame[1:])
            return [v for k, (_, v) in self.peers.items() if k != owner] or [b""]
        elif owner in self.peers and len(frame) > 64 and frame.startswith(b"="):
            key = frame[1:33]
            self.entries[key] = (owner, frame[33:], time.monotonic() + 5)
            self.entries.move_to_end(key)
            if len(self.entries) > self.capacity:
                self.entries.popitem(last=False)
        return [b""]

    def serve(self, address: str) -> None:
        with zmq.Context() as context, context.socket(zmq.ROUTER) as server:
            server.maxmsgsize = 1024
            server.linger = 0
            server.bind(address)
            tick = 0.0
            while True:
                now = time.monotonic()
                if now >= tick:
                    self.expire(now)
                    tick = now + 0.25
                if not server.poll(250):
                    continue
                frames = server.recv_multipart()
                if len(frames) != 3 or frames[1]:
                    continue
                owner, _, body = frames
                server.send_multipart(
                    [owner, b"", *self.handle(owner, body)], zmq.DONTWAIT
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", required=True)
    parser.add_argument("--capacity", type=int, required=True)
    args = parser.parse_args()
    SwaDirectory(args.capacity).serve(args.bind)
