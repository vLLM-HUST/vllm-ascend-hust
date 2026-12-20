# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd

from vllm_ascend.ops.triton.fused_gdn_gating import fused_gdn_gating_patch
from vllm_ascend.ops.triton.gdn_decode_preprocess import fused_gdn_decode_preprocess
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


@pytest.mark.parametrize("tokens", [1, 2, 7, 32, 33, 64, 128])
def test_fused_gdn_decode_preprocess_replays(tokens):
    init_device_properties_triton()
    key_heads, value_heads, dim = 8, 16, 128
    packed_width = (2 * key_heads + value_heads) * dim
    torch.manual_seed(42)
    packed = torch.randn((tokens, packed_width + dim), dtype=torch.bfloat16, device="npu")[:, :packed_width]
    ab = torch.randn((tokens, 2 * value_heads), dtype=torch.bfloat16, device="npu")
    a, b = ab.chunk(2, dim=1)
    a_log = torch.randn(value_heads, dtype=torch.float32, device="npu")
    dt_bias = torch.randn(value_heads, dtype=torch.bfloat16, device="npu")

    def baseline():
        q, k, v = packed.split((key_heads * dim, key_heads * dim, value_heads * dim), dim=1)
        q = l2norm_fwd(q.contiguous().view(tokens, key_heads, dim))
        k = l2norm_fwd(k.contiguous().view(tokens, key_heads, dim))
        g, beta = fused_gdn_gating_patch(a_log, a.contiguous(), b.contiguous(), dt_bias)
        return q, k, v.contiguous().view(tokens, value_heads, dim), g.squeeze(0), beta.squeeze(0)

    def optimized():
        return fused_gdn_decode_preprocess(packed, a, b, a_log, dt_bias, key_heads)

    expected = baseline()
    optimized()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = optimized()
    graph.replay()
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, atol=3e-3, rtol=5e-3)

    packed.mul_(0.5)
    ab.mul_(0.5)
    expected = baseline()
    graph.replay()
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, atol=3e-3, rtol=5e-3)
