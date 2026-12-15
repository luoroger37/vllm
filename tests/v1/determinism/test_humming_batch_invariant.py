# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Humming can use invariant GEMMs without changing the attention backend."""

import json

import pytest

from vllm import envs
from vllm.model_executor.layers.quantization.utils.humming import (
    get_humming_linear_compute_config,
)


@pytest.mark.parametrize(
    ("global_mode", "humming_mode", "invariant"),
    [("0", "1", True), ("0", "0", False), ("1", "0", True)],
)
def test_humming_invariance_scope(monkeypatch, global_mode, humming_mode, invariant):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", global_mode)
    monkeypatch.setenv("VLLM_HUMMING_BATCH_INVARIANT", humming_mode)
    config = json.loads(get_humming_linear_compute_config())
    assert config["use_batch_invariant"] is invariant
    assert envs.VLLM_BATCH_INVARIANT is (global_mode == "1")
