# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded in-memory SWA locations. No KV bytes, disk state or router events."""

import argparse
from collections import OrderedDict

import zmq


class SwaDirectory:
    """One REP loop serializes updates. Keys are 32-byte opaque digests."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.entries: OrderedDict[bytes, bytes] = OrderedDict()

    def handle(self, frame: bytes) -> bytes:
        if not 32 <= len(frame) <= 1024:
            return b""
        key = frame[:32]
        if len(frame) == 32:
            value = self.entries.get(key)
            if value is None:
                return b""
            self.entries.move_to_end(key)
            return value
        self.entries[key] = frame[32:]
        self.entries.move_to_end(key)
        if len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
        return b""

    def serve(self, address: str) -> None:
        with zmq.Context() as context, context.socket(zmq.REP) as server:
            server.setsockopt(zmq.MAXMSGSIZE, 1024)
            server.bind(address)
            while True:
                server.send(self.handle(server.recv()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", required=True)
    parser.add_argument("--capacity", type=int, required=True)
    args = parser.parse_args()
    SwaDirectory(args.capacity).serve(args.bind)
