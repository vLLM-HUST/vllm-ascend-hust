# SPDX-License-Identifier: Apache-2.0
"""Pack and preprocess one-token BF16 GDN decode rows in one vector launch.

The decode row is laid out as ``[q(key_heads * 128) | k(key_heads * 128) |
v(value_heads * 128)]`` per token. One program handles one token, so every
load/store block is a contiguous ``[key_heads, 128]`` or ``[value_heads]``
tile. Keeping the offsets affine matters on Ascend: a block assembled from
``rows // key_heads`` and ``rows % key_heads`` is lowered to scalar copies and
saturates the MTE3 store channel, while this layout stays vectorised.
"""

import torch
from vllm.triton_utils import tl, triton

_HEAD_SIZE = 128


def fused_gdn_decode_preprocess_supported(key_heads, value_heads):
    """The kernel builds power-of-two ``tl.arange`` tiles for both head counts."""
    return (
        key_heads > 0
        and value_heads % key_heads == 0
        and key_heads & (key_heads - 1) == 0
        and value_heads & (value_heads - 1) == 0
    )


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
    packed_stride: tl.constexpr,
    a_stride: tl.constexpr,
    b_stride: tl.constexpr,
    key_heads: tl.constexpr,
    value_per_key: tl.constexpr,
    head_size: tl.constexpr,
):
    token = tl.program_id(0)
    key_offsets = tl.arange(0, key_heads)[:, None] * head_size + tl.arange(0, head_size)[None, :]
    packed_base = token * packed_stride

    q = tl.load(packed + packed_base + key_offsets).to(tl.float32)
    k = tl.load(packed + packed_base + key_heads * head_size + key_offsets).to(tl.float32)
    q *= tl.rsqrt(tl.sum(q * q, axis=1) + 1.0e-6)[:, None]
    k *= tl.rsqrt(tl.sum(k * k, axis=1) + 1.0e-6)[:, None]

    dense = token * (key_heads * head_size) + key_offsets
    tl.store(query + dense, q.to(tl.bfloat16))
    tl.store(key + dense, k.to(tl.bfloat16))

    value_offsets = tl.arange(0, key_heads * value_per_key)[:, None] * head_size + tl.arange(0, head_size)[None, :]
    v = tl.load(packed + packed_base + 2 * key_heads * head_size + value_offsets)
    tl.store(value + token * (key_heads * value_per_key * head_size) + value_offsets, v)

    heads = tl.arange(0, key_heads * value_per_key)
    x = tl.load(a + token * a_stride + heads).to(tl.float32) + tl.load(dt_bias + heads).to(tl.float32)
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    out_base = token * (key_heads * value_per_key) + heads
    tl.store(gate + out_base, -tl.exp(tl.load(a_log + heads).to(tl.float32)) * softplus)
    tl.store(beta + out_base, tl.sigmoid(tl.load(b + token * b_stride + heads).to(tl.float32)).to(tl.bfloat16))


def fused_gdn_decode_preprocess(packed, a, b, a_log, dt_bias, key_heads):
    tokens, _ = packed.shape
    value_heads = a.shape[1]
    query = packed.new_empty((tokens, key_heads, _HEAD_SIZE))
    key = torch.empty_like(query)
    value = packed.new_empty((tokens, value_heads, _HEAD_SIZE))
    gate = a.new_empty((tokens, value_heads), dtype=torch.float32)
    beta = b.new_empty((tokens, value_heads))
    _gdn_decode_preprocess[(tokens,)](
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
        packed.stride(0),
        a.stride(0),
        b.stride(0),
        key_heads,
        value_heads // key_heads,
        _HEAD_SIZE,
    )
    return query, key, value, gate, beta
