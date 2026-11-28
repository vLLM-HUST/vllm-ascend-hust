# SPDX-License-Identifier: Apache-2.0
"""Pack and preprocess one-token BF16 GDN decode rows in one vector launch."""

import torch
from vllm.triton_utils import tl, triton

_HEAD_SIZE = 128
_ROWS_PER_PROGRAM = 16


@triton.jit
def _gdn_decode_preprocess(
    packed,
    a,
    b,
    a_log,
    dt_bias,
    query,
    key,
    value,
    gate,
    beta,
    tokens,
    packed_stride: tl.constexpr,
    a_stride: tl.constexpr,
    b_stride: tl.constexpr,
    key_heads: tl.constexpr,
    value_per_key: tl.constexpr,
    head_size: tl.constexpr,
    rows_per_program: tl.constexpr,
):
    rows = tl.program_id(0) * rows_per_program + tl.arange(0, rows_per_program)
    token = rows // key_heads
    head = rows % key_heads
    valid = token < tokens
    dims = tl.arange(0, head_size)
    q_offsets = token[:, None] * packed_stride + head[:, None] * head_size + dims[None, :]
    k_offsets = q_offsets + key_heads * head_size

    q = tl.load(packed + q_offsets, valid[:, None], other=0).to(tl.float32)
    k = tl.load(packed + k_offsets, valid[:, None], other=0).to(tl.float32)
    q *= tl.rsqrt(tl.sum(q * q, axis=1) + 1.0e-6)[:, None]
    k *= tl.rsqrt(tl.sum(k * k, axis=1) + 1.0e-6)[:, None]

    dense = rows[:, None] * head_size + dims[None, :]
    tl.store(query + dense, q, valid[:, None])
    tl.store(key + dense, k, valid[:, None])

    value_heads = key_heads * value_per_key
    for group in tl.static_range(value_per_key):
        v_head = head * value_per_key + group
        v_input = token[:, None] * packed_stride + (2 * key_heads + v_head[:, None]) * head_size + dims[None, :]
        v = tl.load(packed + v_input, valid[:, None], other=0)
        v_row = token * value_heads + v_head
        tl.store(value + v_row[:, None] * head_size + dims[None, :], v, valid[:, None])

        a_val = tl.load(a + token * a_stride + v_head, valid, other=0).to(tl.float32)
        b_val = tl.load(b + token * b_stride + v_head, valid, other=0).to(tl.float32)
        bias = tl.load(dt_bias + v_head).to(tl.float32)
        decay = tl.load(a_log + v_head).to(tl.float32)
        x = a_val + bias
        softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        tl.store(gate + v_row, -tl.exp(decay) * softplus, valid)
        tl.store(beta + v_row, tl.sigmoid(b_val), valid)


def fused_gdn_decode_preprocess(packed, a, b, a_log, dt_bias, key_heads):
    tokens, _ = packed.shape
    value_heads = a.shape[1]
    query = packed.new_empty((tokens, key_heads, _HEAD_SIZE))
    key = torch.empty_like(query)
    value = packed.new_empty((tokens, value_heads, _HEAD_SIZE))
    gate = a.new_empty((tokens, value_heads), dtype=torch.float32)
    beta = b.new_empty((tokens, value_heads))
    _gdn_decode_preprocess[(triton.cdiv(tokens * key_heads, _ROWS_PER_PROGRAM),)](
        packed,
        a,
        b,
        a_log,
        dt_bias,
        query,
        key,
        value,
        gate,
        beta,
        tokens,
        packed.stride(0),
        a.stride(0),
        b.stride(0),
        key_heads,
        value_heads // key_heads,
        _HEAD_SIZE,
        _ROWS_PER_PROGRAM,
    )
    return query, key, value, gate, beta
