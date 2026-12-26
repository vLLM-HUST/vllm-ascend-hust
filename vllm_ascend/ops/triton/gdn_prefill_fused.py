# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Fused Triton kernels for Qwen3.5 GDN Prefill on Ascend NPU.

Fuses four memory-bound vector stages around ``npu_chunk_gated_delta_rule``:
1. ``fused_gdn_prefill_preprocess``: replaces ``rearrange_mixed_qkv`` +
   ``fused_gdn_gating`` + ``l2norm_fwd(q)`` + ``l2norm_fwd(k)`` + contiguous
   copies with a single 48-core persistent Triton launch.
2. ``fused_ssm_state_gather_clear_cast``: skips FP32 ``ssm_state`` gather/clear
   entirely on first-chunk prefills (allocating BF16 zeros directly), and fuses
   gather + clear + BF16 cast on continuation/mixed batches.
3. ``fused_ssm_state_scatter_cast``: fuses BF16->FP32 cast and indexed scatter
   into ``ssm_state`` (replacing ``Cast`` + ``IndexPutV2``).
4. ``torch.ops.vllm.qwen35_gdn_strided_gated_rmsnorm``: reads strided ``z``
   directly from ``mixed_qkvz[:, qkv_size:]`` (eliminating the non-contiguous
   ``TensorMove`` copy) and supports both FP32 and BF16 ``norm.weight``.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_HEAD_SIZE = 128
_DEFAULT_VECTOR_CORES = 48
_SSM_BLOCK_SIZE = 8192


def _vector_core_num() -> int:
    try:
        return int(torch.npu.get_device_properties(torch.npu.current_device()).vector_core_num)
    except Exception:
        return _DEFAULT_VECTOR_CORES


def fused_gdn_prefill_preprocess_supported(key_heads: int, value_heads: int, head_dim: int = _HEAD_SIZE) -> bool:
    return (
        head_dim == _HEAD_SIZE
        and key_heads > 0
        and value_heads > 0
        and value_heads % key_heads == 0
        and (key_heads & (key_heads - 1)) == 0
        and (value_heads & (value_heads - 1)) == 0
    )


def strided_z_gated_rmsnorm_supported(norm_layer: object, value_heads: int, head_dim: int = _HEAD_SIZE) -> bool:
    if head_dim != _HEAD_SIZE or value_heads <= 0 or (value_heads & (value_heads - 1)) != 0:
        return False
    weight = getattr(norm_layer, "weight", None)
    if weight is None or weight.ndim != 1 or weight.numel() != head_dim or not weight.is_contiguous():
        return False
    if weight.dtype not in (torch.float32, torch.bfloat16):
        return False
    if getattr(norm_layer, "bias", None) is not None:
        return False
    if not getattr(norm_layer, "norm_before_gate", True):
        return False
    group_size = getattr(norm_layer, "group_size", None)
    if group_size not in (None, head_dim):
        return False
    activation = getattr(norm_layer, "activation", "silu")
    return activation in ("silu", "swish")


@triton.jit
def _gdn_prefill_preprocess_kernel(
    packed_ptr,
    a_ptr,
    b_ptr,
    a_log_ptr,
    dt_bias_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    num_tokens,
    packed_stride,
    a_stride,
    b_stride,
    KEY_HEADS: tl.constexpr,
    VAL_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    k_offs = tl.arange(0, KEY_HEADS)[:, None] * HEAD_DIM + tl.arange(0, HEAD_DIM)[None, :]
    v_offs = tl.arange(0, VAL_HEADS)[:, None] * HEAD_DIM + tl.arange(0, HEAD_DIM)[None, :]
    h_offs = tl.arange(0, VAL_HEADS)

    neg_exp_alog = -tl.exp(tl.load(a_log_ptr + h_offs).to(tl.float32))
    dt_bias = tl.load(dt_bias_ptr + h_offs).to(tl.float32)

    k_base_off = KEY_HEADS * HEAD_DIM
    v_base_off = 2 * KEY_HEADS * HEAD_DIM

    for token in range(pid, num_tokens, NUM_PROGS):
        p_base = token * packed_stride
        q = tl.load(packed_ptr + p_base + k_offs).to(tl.float32)
        k = tl.load(packed_ptr + p_base + k_base_off + k_offs).to(tl.float32)
        q *= tl.rsqrt(tl.sum(q * q, axis=1) + 1.0e-6)[:, None]
        k *= tl.rsqrt(tl.sum(k * k, axis=1) + 1.0e-6)[:, None]

        qk_dst = token * (KEY_HEADS * HEAD_DIM) + k_offs
        tl.store(q_ptr + qk_dst, q.to(tl.bfloat16))
        tl.store(k_ptr + qk_dst, k.to(tl.bfloat16))

        v = tl.load(packed_ptr + p_base + v_base_off + v_offs)
        tl.store(v_ptr + token * (VAL_HEADS * HEAD_DIM) + v_offs, v)

        x = tl.load(a_ptr + token * a_stride + h_offs).to(tl.float32) + dt_bias
        softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        gb_dst = token * VAL_HEADS + h_offs
        tl.store(g_ptr + gb_dst, neg_exp_alog * softplus)
        tl.store(
            beta_ptr + gb_dst,
            tl.sigmoid(tl.load(b_ptr + token * b_stride + h_offs).to(tl.float32)).to(tl.bfloat16),
        )


def fused_gdn_prefill_preprocess(
    packed: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    key_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens = packed.shape[0]
    val_heads = a.shape[1]
    q = packed.new_empty((num_tokens, key_heads, _HEAD_SIZE))
    k = packed.new_empty((num_tokens, key_heads, _HEAD_SIZE))
    v = packed.new_empty((num_tokens, val_heads, _HEAD_SIZE))
    g = packed.new_empty((num_tokens, val_heads), dtype=torch.float32)
    beta = packed.new_empty((num_tokens, val_heads))
    num_progs = max(1, min(_vector_core_num(), num_tokens))
    _gdn_prefill_preprocess_kernel[(num_progs,)](
        packed,
        a,
        b,
        a_log,
        dt_bias,
        q,
        k,
        v,
        g,
        beta,
        num_tokens,
        packed.stride(0),
        a.stride(0),
        b.stride(0),
        KEY_HEADS=key_heads,
        VAL_HEADS=val_heads,
        HEAD_DIM=_HEAD_SIZE,
        NUM_PROGS=num_progs,
    )
    return q, k, v, g, beta


@triton.jit
def _gather_clear_cast_ssm_persistent(
    src_ptr,
    dst_ptr,
    idx_ptr,
    has_init_ptr,
    idx_stride,
    mask_stride,
    num_reqs,
    state_elems: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    blocks_per_req = (state_elems + BLOCK - 1) // BLOCK
    total_blocks = num_reqs * blocks_per_req
    zeros = tl.zeros((BLOCK,), dtype=tl.bfloat16)
    for b in range(pid, total_blocks, NUM_PROGS):
        req = b // blocks_per_req
        blk = b - req * blocks_per_req
        has_init = tl.load(has_init_ptr + req * mask_stride)
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < state_elems
        if has_init:
            slot = tl.load(idx_ptr + req * idx_stride).to(tl.int64)
            if slot >= 0:
                val = tl.load(src_ptr + slot * state_elems + offs, mask=mask).to(tl.bfloat16)
                tl.store(dst_ptr + req * state_elems + offs, val, mask=mask)
            else:
                tl.store(dst_ptr + req * state_elems + offs, zeros, mask=mask)
        else:
            tl.store(dst_ptr + req * state_elems + offs, zeros, mask=mask)


def fused_ssm_state_gather_clear_cast(
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    *,
    has_any_initial_state: bool = True,
) -> torch.Tensor:
    num_reqs = state_indices.shape[0]
    state_shape = ssm_state.shape[1:]
    if not has_any_initial_state:
        return torch.zeros((num_reqs, *state_shape), dtype=torch.bfloat16, device=ssm_state.device)

    out = torch.empty((num_reqs, *state_shape), dtype=torch.bfloat16, device=ssm_state.device)
    state_elems = int(ssm_state[0].numel())
    num_progs = _vector_core_num()
    _gather_clear_cast_ssm_persistent[(num_progs,)](
        ssm_state,
        out,
        state_indices,
        has_initial_state,
        # The first block-table column can be a view over speculative slots.
        state_indices.stride(0),
        has_initial_state.stride(0),
        num_reqs,
        state_elems=state_elems,
        BLOCK=_SSM_BLOCK_SIZE,
        NUM_PROGS=num_progs,
    )
    return out


@triton.jit
def _scatter_cast_ssm_persistent(
    dst_ptr,
    src_ptr,
    idx_ptr,
    idx_stride,
    num_reqs,
    state_elems: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    blocks_per_req = (state_elems + BLOCK - 1) // BLOCK
    total_blocks = num_reqs * blocks_per_req
    for b in range(pid, total_blocks, NUM_PROGS):
        req = b // blocks_per_req
        blk = b - req * blocks_per_req
        slot = tl.load(idx_ptr + req * idx_stride).to(tl.int64)
        if slot >= 0:
            offs = blk * BLOCK + tl.arange(0, BLOCK)
            mask = offs < state_elems
            val = tl.load(src_ptr + req * state_elems + offs, mask=mask).to(tl.float32)
            tl.store(dst_ptr + slot * state_elems + offs, val, mask=mask)


def fused_ssm_state_scatter_cast(
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    last_recurrent_state: torch.Tensor,
) -> None:
    num_reqs = state_indices.shape[0]
    state_elems = int(ssm_state[0].numel())
    num_progs = _vector_core_num()
    _scatter_cast_ssm_persistent[(num_progs,)](
        ssm_state,
        last_recurrent_state.contiguous(),
        state_indices,
        state_indices.stride(0),
        num_reqs,
        state_elems=state_elems,
        BLOCK=_SSM_BLOCK_SIZE,
        NUM_PROGS=num_progs,
    )


@triton.jit
def _strided_z_rmsnorm_gated_kernel(
    x_ptr,
    z_ptr,
    w_ptr,
    out_ptr,
    num_tokens,
    z_row_stride,
    z_col_offset,
    VAL_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EPS: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    w = tl.load(w_ptr + tl.arange(0, HEAD_DIM)).to(tl.float32)
    h_offs = tl.arange(0, VAL_HEADS)[:, None] * HEAD_DIM + tl.arange(0, HEAD_DIM)[None, :]
    for token in range(pid, num_tokens, NUM_PROGS):
        base = token * (VAL_HEADS * HEAD_DIM)
        x = tl.load(x_ptr + base + h_offs).to(tl.float32)
        z = tl.load(z_ptr + token * z_row_stride + z_col_offset + h_offs).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=1) / HEAD_DIM + EPS)[:, None]
        y = x * rstd * w[None, :]
        y = y * (z * tl.sigmoid(z))
        tl.store(out_ptr + base + h_offs, y.to(tl.bfloat16))


def qwen35_gdn_strided_gated_rmsnorm(
    core_attn_out: torch.Tensor,
    mixed_qkvz: torch.Tensor,
    weight: torch.Tensor,
    qkv_size: int,
    eps: float,
) -> torch.Tensor:
    num_tokens, val_heads, head_dim = core_attn_out.shape
    out = core_attn_out.new_empty((num_tokens, val_heads * head_dim))
    if num_tokens == 0:
        return out
    num_progs = max(1, min(_vector_core_num(), num_tokens))
    _strided_z_rmsnorm_gated_kernel[(num_progs,)](
        core_attn_out,
        mixed_qkvz,
        weight,
        out,
        num_tokens,
        mixed_qkvz.stride(0),
        qkv_size,
        VAL_HEADS=val_heads,
        HEAD_DIM=head_dim,
        EPS=eps,
        NUM_PROGS=num_progs,
    )
    return out


def qwen35_gdn_strided_gated_rmsnorm_fake(
    core_attn_out: torch.Tensor,
    mixed_qkvz: torch.Tensor,
    weight: torch.Tensor,
    qkv_size: int,
    eps: float,
) -> torch.Tensor:
    return core_attn_out.new_empty((core_attn_out.shape[0], core_attn_out.shape[1] * core_attn_out.shape[2]))


direct_register_custom_op(
    op_name="qwen35_gdn_strided_gated_rmsnorm",
    op_func=qwen35_gdn_strided_gated_rmsnorm,
    fake_impl=qwen35_gdn_strided_gated_rmsnorm_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
