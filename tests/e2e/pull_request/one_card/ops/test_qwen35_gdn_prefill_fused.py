# SPDX-License-Identifier: Apache-2.0
"""Unit and NPU numerical tests for Qwen3.5 GDN Prefill fused Triton kernels."""

from __future__ import annotations

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd

import vllm_ascend.ops  # noqa: F401
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.triton.fla.utils import clear_ssm_states
from vllm_ascend.ops.triton.gdn_prefill_fused import (
    fused_gdn_prefill_preprocess,
    fused_ssm_state_gather_clear_cast,
    fused_ssm_state_scatter_cast,
    qwen35_gdn_strided_gated_rmsnorm_fake,
)
from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


def test_gdn_prefill_preprocess_bit_exact():
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    init_device_properties_triton()

    for num_tokens in (1, 32, 1024, 8192):
        torch.manual_seed(42 + num_tokens)
        packed = torch.randn(num_tokens, 4096, device=device, dtype=torch.bfloat16)
        a = torch.randn(num_tokens, 16, device=device, dtype=torch.bfloat16)
        b = torch.randn(num_tokens, 16, device=device, dtype=torch.bfloat16)
        a_log = torch.randn(16, device=device, dtype=torch.float32)
        dt_bias = torch.randn(16, device=device, dtype=torch.bfloat16)

        # Reference baseline
        q_r, k_r, v_r = torch.split(packed, [1024, 1024, 2048], dim=-1)
        q_r = l2norm_fwd(q_r.contiguous().reshape(1, num_tokens, 8, 128)).squeeze(0).contiguous()
        k_r = l2norm_fwd(k_r.contiguous().reshape(1, num_tokens, 8, 128)).squeeze(0).contiguous()
        v_r = v_r.contiguous().reshape(num_tokens, 16, 128)
        g_r, beta_r = DeviceOperator.fused_gdn_gating(a_log, a, b, dt_bias)
        g_r = g_r.squeeze(0).to(torch.float32).contiguous()
        beta_r = beta_r.squeeze(0).to(v_r.dtype).contiguous()

        q_f, k_f, v_f, g_f, beta_f = fused_gdn_prefill_preprocess(packed, a, b, a_log, dt_bias, 8)
        for name, ref, fus in [
            ("q", q_r, q_f),
            ("k", k_r, k_f),
            ("v", v_r, v_f),
            ("g", g_r, g_f),
            ("beta", beta_r, beta_f),
        ]:
            assert ref.shape == fus.shape and ref.dtype == fus.dtype
            assert torch.isfinite(fus).all()
            diff = (ref.float() - fus.float()).abs().max().item()
            assert diff == 0.0, f"T={num_tokens} {name} diff={diff}"


def test_ssm_state_gather_and_scatter_bit_exact():
    device = torch.device("npu:0")
    torch.npu.set_device(device)

    torch.manual_seed(123)
    ssm_ref = torch.randn(64, 16, 128, 128, device=device, dtype=torch.float32)
    ssm_fus = ssm_ref.clone()
    idx = torch.tensor([2, 7, 15, 31, 40, 55, 60, 63], device=device, dtype=torch.int64)

    # 1. All False (first-chunk skip gather)
    hi_false = torch.zeros(8, device=device, dtype=torch.bool)
    ref_init = ssm_ref[idx]
    clear_ssm_states(ref_init, hi_false)
    ref_init = ref_init.to(torch.bfloat16).contiguous()
    fus_init = fused_ssm_state_gather_clear_cast(ssm_fus, idx, hi_false, has_any_initial_state=False)
    assert (ref_init - fus_init).abs().max().item() == 0.0

    # 2. Mixed True/False (continuation / prefix reuse)
    hi_mixed = torch.tensor([True, False, True, False, False, True, False, True], device=device, dtype=torch.bool)
    ref_mixed = ssm_ref[idx]
    clear_ssm_states(ref_mixed, hi_mixed)
    ref_mixed = ref_mixed.to(torch.bfloat16).contiguous()
    fus_mixed = fused_ssm_state_gather_clear_cast(ssm_fus, idx, hi_mixed, has_any_initial_state=True)
    assert (ref_mixed - fus_mixed).abs().max().item() == 0.0

    # 3. Scatter + Cast
    last_state = torch.randn(8, 16, 128, 128, device=device, dtype=torch.bfloat16)
    ssm_ref[idx] = last_state.to(torch.float32)
    fused_ssm_state_scatter_cast(ssm_fus, idx, last_state)
    assert (ssm_ref - ssm_fus).abs().max().item() == 0.0


def test_strided_z_gated_rmsnorm_bit_exact_and_compile():
    device = torch.device("npu:0")
    torch.npu.set_device(device)

    for w_dtype in (torch.float32, torch.bfloat16):
        w = torch.randn(128, device=device, dtype=w_dtype)
        for num_tokens in (1, 32, 2048, 8192):
            torch.manual_seed(99 + num_tokens)
            mixed_qkvz = torch.randn(num_tokens, 6144, device=device, dtype=torch.bfloat16)
            core_out = torch.randn(num_tokens, 16, 128, device=device, dtype=torch.bfloat16)

            fake = qwen35_gdn_strided_gated_rmsnorm_fake(core_out, mixed_qkvz, w, 4096, 1e-6)
            assert fake.shape == (num_tokens, 2048)

            _, z = mixed_qkvz.split([4096, 2048], dim=-1)
            z_flat = z.reshape(num_tokens, 16, 128).reshape(-1, 128)
            ref = layer_norm_fwd_npu(
                core_out.reshape(-1, 128),
                w,
                None,
                eps=1e-6,
                z=z_flat,
                group_size=128,
                norm_before_gate=True,
                is_rms_norm=True,
            )[0].reshape(num_tokens, 2048)

            fus = torch.ops.vllm.qwen35_gdn_strided_gated_rmsnorm(core_out, mixed_qkvz, w, 4096, 1e-6)
            assert torch.isfinite(fus).all()
            diff = (ref - fus).abs().max().item()
            assert diff == 0.0, f"T={num_tokens} w_dtype={w_dtype} diff={diff}"

    @torch.compile(fullgraph=True)
    def compiled_fn(x, qkvz, weight):
        return torch.ops.vllm.qwen35_gdn_strided_gated_rmsnorm(x, qkvz, weight, 4096, 1e-6)

    w = torch.randn(128, device=device, dtype=torch.float32)
    qkvz = torch.randn(64, 6144, device=device, dtype=torch.bfloat16)
    x = torch.randn(64, 16, 128, device=device, dtype=torch.bfloat16)
    y = compiled_fn(x, qkvz, w)
    assert y.shape == (64, 2048) and torch.isfinite(y).all()


@pytest.mark.parametrize(("width", "column"), [(1, 0), (2, 0), (3, 1)])
def test_ssm_cache_strided_block_table(width, column):
    """Check the whole cache and consume updated states in a different order."""
    init_device_properties_triton()
    table = torch.tensor([[3, 4, 8], [1, 2, 9], [5, 6, 7], [-1, 10, 11]], device="npu", dtype=torch.int32)
    table = table[:, :width].contiguous()
    idx = table[:, column]
    assert idx.stride(0) == width
    flags = torch.tensor([[1, 0], [1, 1], [0, 1], [1, 1]], dtype=torch.bool, device="npu")[:, 0]
    shape = (16, 128, 128)
    initial = torch.arange(12, dtype=torch.float32).view(-1, 1, 1, 1).expand(12, *shape).contiguous()
    state = initial.npu()
    slots = idx.tolist()
    expected = torch.zeros(4, *shape, dtype=torch.bfloat16)
    for row, (slot, active) in enumerate(zip(slots, flags.tolist(), strict=True)):
        if active and slot >= 0:
            expected[row] = initial[slot]
    actual = fused_ssm_state_gather_clear_cast(state, idx, flags)
    assert torch.equal(actual.cpu(), expected)
    updates = torch.arange(20, 24, dtype=torch.bfloat16).view(-1, 1, 1, 1).expand(4, *shape).contiguous()
    fused_ssm_state_scatter_cast(state, idx, updates.npu())
    for row, slot in enumerate(slots):
        if slot >= 0:
            initial[slot] = updates[row]
    assert torch.equal(state.cpu(), initial)
    other = table[[2, 0, 1], column]
    output = fused_ssm_state_gather_clear_cast(state, other, torch.ones_like(other, dtype=torch.bool))
    assert torch.equal(output.cpu(), updates[[2, 0, 1]])
