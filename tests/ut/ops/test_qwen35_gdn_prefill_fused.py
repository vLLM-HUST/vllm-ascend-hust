# SPDX-License-Identifier: Apache-2.0
"""Unit and NPU numerical tests for Qwen3.5 GDN Prefill fused Triton kernels."""

from __future__ import annotations

from types import SimpleNamespace

import torch

import vllm_ascend.ops  # noqa: F401
from vllm_ascend import envs
from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.ops.triton.gdn_prefill_fused import (
    fused_gdn_prefill_preprocess_supported,
    strided_z_gated_rmsnorm_supported,
)


def test_config_default_off(monkeypatch):
    monkeypatch.delenv("VLLM_HUST_GDN_PREFILL_FUSED", raising=False)
    assert "qwen35_gdn_prefill_fused" not in AscendConfig.__dataclass_fields__
    assert envs.VLLM_HUST_GDN_PREFILL_FUSED is False
    monkeypatch.setenv("VLLM_HUST_GDN_PREFILL_FUSED", "1")
    assert envs.VLLM_HUST_GDN_PREFILL_FUSED is True


def test_support_guards():
    assert fused_gdn_prefill_preprocess_supported(8, 16, 128) is True
    assert fused_gdn_prefill_preprocess_supported(3, 6, 128) is False
    assert fused_gdn_prefill_preprocess_supported(8, 16, 64) is False

    w_fp32 = torch.ones(128, dtype=torch.float32)
    w_bf16 = torch.ones(128, dtype=torch.bfloat16)
    norm_ok = SimpleNamespace(weight=w_fp32, bias=None, norm_before_gate=True, group_size=None, activation="silu")
    assert strided_z_gated_rmsnorm_supported(norm_ok, 16, 128) is True
    norm_bf16 = SimpleNamespace(weight=w_bf16, bias=None, norm_before_gate=True, group_size=128, activation="swish")
    assert strided_z_gated_rmsnorm_supported(norm_bf16, 16, 128) is True
    norm_bad = SimpleNamespace(weight=w_fp32, bias=None, norm_before_gate=False, group_size=None, activation="silu")
    assert strided_z_gated_rmsnorm_supported(norm_bad, 16, 128) is False
