"""Check that one capture follows changed physical pages and private suffix lengths."""

import json

import torch
from masked_shared_prefix_910b2 import masked_fia
from shared_kv_step_graph import DecodeGraph, SingletonFiaGraph, capture_decode_graph
from shared_prefix_910b2 import HEAD_DIM, PAGE_SIZE, paged_attention


def verify_shared_prefix():
    torch.manual_seed(79)
    batch, heads, kv_heads = 4, 16, 8
    device = "npu"
    key = torch.randn(40, PAGE_SIZE, kv_heads * HEAD_DIM, device=device, dtype=torch.bfloat16)
    value = torch.randn_like(key)
    query = torch.randn(batch, heads, HEAD_DIM, device=device, dtype=key.dtype)
    ids = torch.zeros(batch, dtype=torch.int32, device=device)
    positions = torch.zeros(batch, dtype=torch.int64, device=device)
    slots = torch.zeros_like(positions)
    table = torch.empty(batch, 20, dtype=torch.int32, device=device)
    entry = DecodeGraph.allocate(ids, positions, slots, table, prefix_pages=16, suffix_pages=2)

    def assign(shared, lengths):
        pages = torch.randperm(key.shape[0], dtype=table.dtype, device=device)
        table[:, :shared].copy_(pages[:shared])
        table[:, shared : shared + 2].copy_(pages[shared : shared + batch * 2].view(batch, 2))
        query.normal_()
        ids.add_(1)
        positions.copy_(torch.tensor([shared * PAGE_SIZE + n - 1 for n in lengths], device=device))
        slots.copy_(table[:, shared] * PAGE_SIZE)
        entry.refresh(ids, positions, slots, table, shared, lengths)

    def attention():
        entry.prepare_attention()
        return masked_fia(query, key, value, entry.mask, entry.page_table, kv_heads)

    assign(10, [8, 127, 129, 33])
    graph, output = capture_decode_graph(attention, torch.npu.Stream(), torch.npu.graph_pool_handle())
    for shared, lengths in ((10, [8, 127, 129, 33]), (12, [200, 131, 1, 8]), (14, [128, 129, 240, 256])):
        assign(shared, lengths)
        graph.replay()
        reference = paged_attention(
            query,
            key,
            value,
            table[:, : shared + 2].contiguous(),
            list(range(1, batch + 1)),
            [shared * PAGE_SIZE + length for length in lengths],
            kv_heads,
            lse=False,
        )[0]
        torch.testing.assert_close(output, reference, atol=0.004, rtol=0.025)
        torch.testing.assert_close(entry.positions, positions)
        torch.testing.assert_close(entry.slots, slots)
        print(
            json.dumps(
                {
                    "shared_pages": shared,
                    "suffix_lengths": lengths,
                    "max_abs_error": (output.float() - reference.float()).abs().max().item(),
                }
            )
        )


def verify_singleton():
    pages, heads, kv_heads = 32, 16, 8
    device = "npu"
    key = torch.randn(2 * pages, PAGE_SIZE, kv_heads * HEAD_DIM, device=device, dtype=torch.bfloat16)
    value = torch.randn_like(key)
    query = torch.randn(1, heads, HEAD_DIM, device=device, dtype=key.dtype)
    ids = torch.zeros(1, dtype=torch.int32, device=device)
    positions = torch.zeros(1, dtype=torch.int64, device=device)
    slots = torch.zeros_like(positions)
    table = torch.empty(1, pages, dtype=torch.int32, device=device)
    entry = SingletonFiaGraph.allocate(ids, positions, slots, table, pages)

    def assign(length):
        table.copy_(torch.randperm(key.shape[0], dtype=table.dtype, device=device)[:pages])
        positions.fill_(length - 1)
        slots.copy_(table[0, (length - 1) // PAGE_SIZE] * PAGE_SIZE + (length - 1) % PAGE_SIZE)
        query.normal_()
        entry.refresh(ids, positions, slots, table, length)

    def attention():
        entry.prepare_attention()
        return masked_fia(query, key, value, entry.mask, entry.page_table, kv_heads)

    assign(4094)
    graph, output = capture_decode_graph(attention, torch.npu.Stream(), torch.npu.graph_pool_handle())
    for length in (255, 2049, 4096):
        assign(length)
        graph.replay()
        reference = paged_attention(query, key, value, table, [1], [length], kv_heads, lse=False)[0]
        torch.testing.assert_close(output, reference, atol=0.004, rtol=0.025)
        torch.testing.assert_close(entry.positions, positions)
        torch.testing.assert_close(entry.slots, slots)
        print(
            json.dumps(
                {"singleton_length": length, "max_abs_error": (output.float() - reference.float()).abs().max().item()}
            )
        )


if __name__ == "__main__":
    with torch.inference_mode():
        verify_shared_prefix()
        verify_singleton()
