# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One local socket per tentative lease. Only a committed load owns a GPU copy."""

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
    timeout_ms: Annotated[int, msgspec.Meta(ge=1, le=100)] = 5


@dataclass(frozen=True)
class Exchange:
    address: bytes
    directory: str
    secret: bytes
    timeout: float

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
            opts.timeout_ms / 1000,
        )


@dataclass
class Pending:
    key: Key
    channel: socket.socket
    deadline: float
    slot: int | None = None


class RemoteWindows:
    """Scheduler end. A miss never reserves GPU pages or changes the MLA hit."""

    def __init__(self, config: Exchange):
        self.config = config
        self.pending: dict[str, Pending] = {}

    def discard(self, rid: str) -> None:
        item = self.pending.pop(rid, None)
        if item is not None:
            item.channel.close()

    def clear(self) -> None:
        for item in self.pending.values():
            item.channel.close()
        self.pending.clear()

    def start(self, rid: str, key: Key) -> None:
        item = self.pending.get(rid)
        if item is not None:
            if item.key == key:
                return
            self.discard(rid)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        deadline = time.monotonic() + self.config.timeout
        try:
            sock.setblocking(False)
            sock.connect(self.config.address)
            sock.sendall(msgspec.msgpack.encode((key, deadline)))
        except OSError:
            sock.close()
            return
        self.pending[rid] = Pending(key, sock, deadline)

    def resolve(self, rid: str, key: Key) -> int | None:
        self.start(rid, key)
        item = self.pending.get(rid)
        if item is None or item.slot is not None:
            return item.slot if item else None
        try:
            # A queued completion is valid even when MLA took much longer.
            item.channel.settimeout(max(0, item.deadline - time.monotonic()))
            reply = item.channel.recv(4)
        except OSError:
            reply = b""
        if len(reply) != 4:
            self.discard(rid)
            return None
        item.slot = int.from_bytes(reply, "big")
        return item.slot

    def commit(self, rid: str, slot: int) -> None:
        item = self.pending.pop(rid)
        assert item.slot == slot
        with item.channel:
            # The dispatch already relies on this live worker. It is now
            # responsible for recycling the slot after its H2D event.
            item.channel.sendall(b"+")
