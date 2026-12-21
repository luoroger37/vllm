# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nonblocking Scheduler end of one multiplexed connection per local DP."""

import hmac
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import msgspec

if TYPE_CHECKING:
    from vllm.config import VllmConfig

Name = Annotated[str, msgspec.Meta(min_length=1)]
Key = tuple[int, bytes]


class RemoteConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    directory: Annotated[str, msgspec.Meta(pattern=r"^tcp://[^/]+:[0-9]+$")]
    namespace: Name
    layout_key: Name
    secret_file: Name
    staging: Annotated[int, msgspec.Meta(ge=1, le=256)] = 32


@dataclass(frozen=True)
class Exchange:
    address: bytes
    directory: str
    secret: bytes
    staging: int = 32

    @classmethod
    def from_config(cls, config: "VllmConfig") -> "Exchange | None":
        kv = config.kv_transfer_config
        if kv is None or (raw := kv.get_from_extra_config("swa_remote", None)) is None:
            return None
        opts = msgspec.convert(raw, RemoteConfig)
        secret = Path(opts.secret_file).read_bytes()
        if len(secret) != 32:
            raise ValueError("SWA pool secret must contain 32 random bytes")
        scope = msgspec.msgpack.encode(
            (opts.namespace, opts.layout_key, config.model_config.model)
        )
        key = hmac.digest(secret, scope, "sha256")
        local = msgspec.msgpack.encode(
            (kv.engine_id, config.parallel_config.data_parallel_rank)
        )
        return cls(
            b"\0vllm-swa-" + hmac.digest(key, local, "sha256"),
            opts.directory,
            key,
            opts.staging,
        )


@dataclass
class Pending:
    key: Key
    seq: int
    slot: int | None = None


class RemoteWindows:
    """A sequence tag separates retries and reuse of a request ID."""

    def __init__(self, config: Exchange):
        self.config = config
        self.pending: dict[str, Pending] = {}
        self.sock: socket.socket | None = None
        self.seq = 0

    def close(self) -> None:
        self.pending.clear()
        if self.sock is not None:
            self.sock.close()
            self.sock = None

    def discard(self, rid: str) -> None:
        item = self.pending.pop(rid, None)
        if item is not None:
            self._send((rid, item.seq, False))

    def clear(self) -> None:
        for rid in list(self.pending):
            self.discard(rid)

    def _send(self, message: tuple) -> bool:
        try:
            if self.sock is None:
                self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
                self.sock.setblocking(False)
                self.sock.connect(self.config.address)
            self.sock.send(msgspec.msgpack.encode(message))
            return True
        except OSError:
            # Closing the connection also revokes every uncommitted lease.
            self.close()
            return False

    def start(self, rid: str, key: Key) -> None:
        item = self.pending.get(rid)
        if item is not None:
            if item.key == key:
                return
            self.discard(rid)
        self.seq += 1
        expires = time.monotonic() + 0.2
        if self._send((rid, self.seq, key, expires)):
            self.pending[rid] = Pending(key, self.seq)

    def resolve(self, rid: str, key: Key) -> int | None:
        item = self.pending.get(rid)
        if item is None:
            return None
        # The deadline limits pending I/O. Once acknowledged, a slot belongs
        # to this request until commit, discard or disconnect.
        if item.key == key:
            assert self.sock is not None
            while item.slot is None:
                try:
                    packet = self.sock.recv(4096)
                except BlockingIOError:
                    break
                except OSError:
                    self.close()
                    return None
                if not packet:
                    self.close()
                    return None
                name, seq, slot = msgspec.msgpack.decode(packet)
                other = self.pending.get(name)
                if other and other.seq == seq:
                    other.slot = slot
            if item.slot is not None:
                return item.slot
        self.discard(rid)
        return None

    def commit(self, rid: str, slot: int) -> None:
        item = self.pending.pop(rid)
        assert item.slot == slot
        if not self._send((rid, item.seq, True)):
            raise RuntimeError("lost SWA worker during committed GPU dispatch")
