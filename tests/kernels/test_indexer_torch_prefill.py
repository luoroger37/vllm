# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cover compressed and ragged rows in the sparse indexer's torch reference."""

import torch

from vllm.model_executor.layers.indexer_topk import torch_row_topk


def test_ragged_topk():
    scores = torch.tensor(
        [
            [12.0, 11.0, 20.0, 8.0, 7.0],
            [12.0, 11.0, 7.0, 8.0, 20.0],
            [3.0, 4.0, 5.0, 6.0, 7.0],
        ]
    )
    end = torch.tensor([2, 4, 3], dtype=torch.int32)
    start = torch.tensor([0, 2, 3], dtype=torch.int32)
    out = torch.full((3, 4), 9, dtype=torch.int32)
    torch_row_topk(scores, end, out[:, :3], start)
    assert out.tolist() == [[0, 1, -1, 9], [1, 0, -1, 9], [-1, -1, -1, 9]]


def test_compressed_ties_and_short_rows():
    scores = torch.tensor([[1.0, 1.0, 3.0], [4.0, 0.0, 9.0]])
    end = torch.tensor([3, 1], dtype=torch.int32)
    out = torch.empty(2, 4, dtype=torch.int32)
    torch_row_topk(scores, end, out)
    assert sorted(out[0].tolist()) == [-1, 0, 1, 2]
    assert out[0, 0].item() == 2
    assert out[1].tolist() == [0, -1, -1, -1]
    ref = out.clone()
    torch_row_topk(scores, end, out)
    assert torch.equal(ref, out)
