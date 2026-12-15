# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the NCCL path without a GPU or a real process group."""

from unittest.mock import MagicMock

import pytest
import torch

from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator


@pytest.mark.parametrize(
    ("global_mode", "fixed", "enabled"),
    [("0", "1", True), ("0", "0", False), ("1", "0", True)],
)
def test_variable_reduce_scatter_root(monkeypatch, global_mode, fixed, enabled):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", global_mode)
    monkeypatch.setenv("VLLM_DETERMINISTIC_REDUCE_SCATTER", fixed)
    monkeypatch.setattr(
        "vllm.distributed.device_communicators.cuda_communicator.current_platform.is_rocm",
        lambda: False,
    )
    comm = MagicMock()
    comm.pynccl_comm.disabled = False
    comm.world_size = 3
    comm.rank_in_group = 1
    comm._can_use_aiter_ag_rs.return_value = False
    x = torch.zeros((8, 32), dtype=torch.bfloat16)
    sizes = [1, 6, 1]
    out = CudaCommunicator._reduce_scatterv(comm, x, 0, sizes)
    assert list(out.shape) == [6, 32]
    nccl = comm.pynccl_comm
    if enabled:
        nccl.reduce.assert_called_once()
        nccl.scatter.assert_called_once()
        assert (
            nccl.reduce.call_args.kwargs["root"]
            == nccl.scatter.call_args.kwargs["root"]
            == 0
        )
        assert nccl.scatter.call_args.args[1] is nccl.reduce.call_args.args[0]
        assert nccl.scatter.call_args.args[2] == sizes
        nccl.reduce_scatterv.assert_not_called()
    else:
        nccl.reduce_scatterv.assert_called_once()
        nccl.reduce.assert_not_called()
