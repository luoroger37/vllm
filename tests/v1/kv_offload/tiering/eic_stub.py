# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import sys
from types import SimpleNamespace

import torch


class Storage:
    class Buffers(list):
        def append(self, address, length, registered):
            assert registered
            super().append((address, length))

    def __init__(self, register_primary):
        self.register_primary = register_primary
        self.pages = {}
        self.registration = set()

    def init(self, *args):
        return 0

    def deinit(self):
        assert not self.registration
        return 0

    def register_memory(self, buffers, memory):
        if memory.type == 1 and not self.register_primary:
            return False
        self.registration.update(buffers)
        return True

    def unregister_memory(self, buffers):
        self.registration.difference_update(buffers)

    def mexist(self, keys, options):
        codes = [0 if key in self.pages else 5 for key in keys]
        return 2 if 5 in codes else 0, SimpleNamespace(status_codes=codes)

    def mget(self, keys, options, values):
        if not hasattr(options, "ranges"):
            assert options.atomic_read
            for key, (address, size) in zip(keys, values, strict=True):
                data = self.pages[key]
                assert len(data) == size
                ctypes.memmove(address, data, size)
            return 0, None, SimpleNamespace(status_codes=[0] * len(keys))
        codes = []
        for key, buffers, value_range in zip(keys, values, options.ranges, strict=True):
            assert options.enable_zcopy and options.atomic_read
            page = self.pages.get(key)
            if page is None:
                codes.append(5)
                continue
            offset = value_range.offset
            assert value_range.length == len(page) == sum(n for _, n in buffers)
            for address, length in buffers:
                ctypes.memmove(address, page[offset : offset + length], length)
                offset += length
            codes.append(0)
        return 2 if 5 in codes else 0, None, SimpleNamespace(status_codes=codes), None

    def mset(self, keys, values, options):
        assert options.ttl_second == 60 and options.atomic_write
        for key, (address, size) in zip(keys, values, strict=True):
            self.pages[key] = ctypes.string_at(address, size)
        return 0, SimpleNamespace(status_codes=[0] * len(keys))


def install_sdk(monkeypatch, storage):
    torch_empty = torch.empty
    monkeypatch.setattr(
        torch, "empty", lambda *args, pin_memory=False, **kw: torch_empty(*args, **kw)
    )

    monkeypatch.setitem(
        sys.modules,
        "eic",
        SimpleNamespace(
            __version__="1.7.3",
            Client=storage,
            InnerClient=storage,
            StringVector=list,
            IOBuffers=Storage.Buffers,
            IOBufferVector=list,
            IGetOption=lambda: SimpleNamespace(ranges=[]),
            ValueRange=SimpleNamespace,
            SetOption=SimpleNamespace,
            GetOption=SimpleNamespace,
            ExistOption=SimpleNamespace,
            InitOption=SimpleNamespace,
            InitAdvancedOption=SimpleNamespace,
            MemoryInfo=SimpleNamespace,
            MemoryType=SimpleNamespace(MEMORY_CUDA=0, MEMORY_DEFAULT=1),
            TransportType=SimpleNamespace(TRANSPORT_RDMA=0),
            LogLevel=int,
            StatusCode=SimpleNamespace(
                SUCCESS=0, PARTIAL_FAILED=2, KEY_NOT_EXIST=5, FAILED=6
            ),
        ),
    )
