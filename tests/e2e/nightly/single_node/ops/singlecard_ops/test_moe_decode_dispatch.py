# SPDX-License-Identifier: Apache-2.0
"""Replay the same graph with different expert sets and compare the full local MoE chain."""

import statistics
import time

import pytest
import torch
import torch_npu

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.moe_decode_dispatch import moe_decode_dispatch
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


def _elapsed_us(graph, repeats=100):
    torch.npu.synchronize()
    start = time.perf_counter_ns()
    for _ in range(repeats):
        graph.replay()
    torch.npu.synchronize()
    return (time.perf_counter_ns() - start) / (1000 * repeats)


@pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.MOE_SPARSE_GROUP_LIST),
    reason="Requires sparse BF16 GMM on this device",
)
@torch.inference_mode()
def test_single_row_dispatch_graph():
    init_device_properties_triton()
    generator = torch.Generator().manual_seed(42)
    x = torch.randn((1, 2048), generator=generator, dtype=torch.bfloat16).npu()
    ids = torch.arange(8, dtype=torch.int32, device="npu").view(1, 8)
    probs = torch.randn((1, 8), generator=generator).softmax(-1).to(x)
    w1 = x.new_empty((256, 2048, 512)).normal_(0, 0.02)
    w2 = x.new_empty((256, 256, 2048)).normal_(0, 0.02)

    def chain(sparse):
        if sparse:
            expanded, inverse, groups = moe_decode_dispatch(x, ids)
        else:
            expanded, inverse, groups, _ = torch_npu.npu_moe_init_routing_v2(
                x,
                ids,
                active_num=8,
                expert_num=256,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[0, 256],
                quant_mode=-1,
            )

        def matmul(rows, weight):
            return torch_npu.npu_grouped_matmul(
                x=[rows],
                weight=[weight],
                split_item=2,
                group_type=0,
                group_list=groups,
                group_list_type=2 if sparse else 1,
            )[0]

        gate_up = matmul(expanded, w1)
        down = matmul(torch_npu.npu_swiglu(gate_up), w2)
        combined = torch_npu.npu_moe_token_unpermute(down, sorted_indices=inverse.abs(), probs=probs)
        return groups, expanded, inverse, gate_up, down, combined

    graphs, outputs = [], []
    for sparse in (False, True):
        for _ in range(3):
            chain(sparse)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            outputs.append(chain(sparse))
        graphs.append(graph)

    routes = [[0] * 8, [255] * 8, [9, 2, 2, 0, 2, 1, 2, 9], [255, 1, 0, 42, 127, 2, 3, 254]]
    routes += [torch.randperm(256, generator=generator)[:8].tolist() for _ in range(24)]
    for route in routes:
        ids.copy_(torch.tensor([route], dtype=torch.int32))
        x.copy_(torch.randn(x.shape, generator=generator, dtype=x.dtype))
        for graph in graphs:
            graph.replay()
        reference, actual = outputs
        counts = reference[0].cpu()
        pairs = torch.stack((torch.arange(256), counts), dim=1)
        expected = pairs[torch.argsort(-(counts > 0).int(), stable=True)]
        torch.testing.assert_close(actual[0].cpu(), expected, rtol=0, atol=0)
        for a, b in zip(reference[1:], actual[1:]):
            torch.testing.assert_close(a.cpu(), b.cpu(), rtol=0, atol=0)

    # Benchmark dispatch + both GMMs + unpermute, including the cost of building the table.
    timings = [[], []]
    for trial in range(10):
        for index in range(2) if trial % 2 == 0 else reversed(range(2)):
            timings[index].append(_elapsed_us(graphs[index]))
    native, direct = map(statistics.median, timings)
    assert direct < native, f"full chain median {direct:.2f} us vs {native:.2f} us"
