"""Measure one-call paged shared-prefix attention with private suffix masks."""

import argparse
import json

import torch
import torch_npu
from shared_prefix_910b2 import (
    HEAD_DIM,
    PAGE_SIZE,
    SharedPrefixDecode,
    graph_replay,
    paged_attention,
    time_replays,
)


def masked_fia(query, key, value, mask, table, kv_heads):
    out, _ = torch_npu.npu_fused_infer_attention_score(
        query.unsqueeze(0),
        key,
        value,
        input_layout="BSND",
        atten_mask=mask[None, None],
        block_table=table,
        block_size=PAGE_SIZE,
        actual_seq_lengths=[query.shape[0]],
        actual_seq_lengths_kv=[mask.shape[1]],
        num_heads=query.shape[1],
        num_key_value_heads=kv_heads,
        scale=HEAD_DIM**-0.5,
        sparse_mode=0,
    )
    return out.squeeze(0)


class MaskedSharedPrefix:
    """Each row sees the shared pages and the live tokens in its own suffix pages."""

    def __init__(self, prefix, suffix, lengths, kv_heads):
        self.prefix = prefix
        self.suffix = suffix
        self.lengths = lengths
        self.kv_heads = kv_heads
        self.batch_size, self.suffix_pages = suffix.shape
        self.prefix_tokens = prefix.numel() * PAGE_SIZE
        stride = self.suffix_pages * PAGE_SIZE
        prefix_positions = torch.zeros(
            self.batch_size,
            self.prefix_tokens,
            dtype=torch.bool,
            device=prefix.device,
        )
        lanes = torch.arange(self.batch_size, device=prefix.device)
        self.other_lanes = lanes[:, None] != lanes.repeat_interleave(stride)
        self.offsets = torch.arange(stride, device=prefix.device).repeat(self.batch_size)
        self.page_offsets = torch.arange(self.suffix_pages, device=prefix.device) * PAGE_SIZE
        self.prefix_mask = prefix_positions

    def inputs(self, *, prefix=None, suffix=None, lengths=None):
        prefix = self.prefix if prefix is None else prefix
        suffix = self.suffix if suffix is None else suffix
        lengths = self.lengths if lengths is None else lengths
        suffix_mask = self.other_lanes | (self.offsets >= lengths[:, None])
        mask = torch.cat((self.prefix_mask, suffix_mask), dim=1)
        # A shorter suffix can have unused table entries. Mask their tokens and
        # point those entries at a valid physical page for the fixed FIA launch.
        live_pages = self.page_offsets < lengths[:, None]
        safe_suffix = torch.where(live_pages, suffix, prefix[:, :1])
        table = torch.cat((prefix, safe_suffix.reshape(1, -1)), dim=1)
        return mask, table

    def __call__(self, query, key, value):
        mask, table = self.inputs()
        return self.attention(query, key, value, mask, table)

    def attention(self, query, key, value, mask, table):
        return masked_fia(query, key, value, mask, table, self.kv_heads)


def run_case(batch, prefix_tokens, iterations):
    kv_heads, query_heads = 8, 16
    prefix_pages = prefix_tokens // PAGE_SIZE
    cache_count = prefix_pages + batch
    q_ends = list(range(1, batch + 1))
    key = torch.randn(cache_count, PAGE_SIZE, kv_heads * HEAD_DIM, device="npu", dtype=torch.bfloat16)
    value = torch.randn_like(key)
    query = torch.randn(batch, query_heads, HEAD_DIM, device=key.device, dtype=key.dtype)
    ids = torch.randperm(cache_count, device=key.device, dtype=torch.int32)
    prefix = ids[:prefix_pages].reshape(1, -1)
    suffix = ids[prefix_pages:].reshape(-1, 1)
    lengths = [64 - i % 7 for i in range(batch)]
    lengths_gpu = torch.tensor(lengths, device=key.device, dtype=torch.int32)
    masked = MaskedSharedPrefix(prefix, suffix, lengths_gpu, kv_heads)
    split = SharedPrefixDecode(prefix, suffix, prefix_tokens, lengths, kv_heads)

    def baseline():
        table = torch.cat((prefix.expand(batch, -1), suffix), dim=1)
        return paged_attention(
            query,
            key,
            value,
            table,
            q_ends,
            [prefix_tokens + n for n in lengths],
            kv_heads,
            lse=False,
        )[0]

    # Generate plan metadata once, outside the per-layer attention measurement.
    mask, table = masked.inputs()
    baseline_table = torch.cat((prefix.expand(batch, -1), suffix), dim=1)

    def baseline_paged():
        return paged_attention(
            query,
            key,
            value,
            baseline_table,
            q_ends,
            [prefix_tokens + n for n in lengths],
            kv_heads,
            lse=False,
        )[0]

    # Match the compressed causal mask used by the standard vLLM Ascend
    # paged FIA decode path. Each sample has one query at the end of its KV.
    causal_mask = torch.ones((2048, 2048), device=key.device, dtype=torch.bool).triu_(1)

    def baseline_causal():
        return torch_npu.npu_fused_infer_attention_score(
            query,
            key,
            value,
            input_layout="TND",
            atten_mask=causal_mask,
            block_table=baseline_table,
            block_size=PAGE_SIZE,
            actual_seq_lengths=q_ends,
            actual_seq_lengths_kv=[prefix_tokens + n for n in lengths],
            num_heads=query_heads,
            num_key_value_heads=kv_heads,
            scale=HEAD_DIM**-0.5,
            sparse_mode=3,
        )[0]

    def masked_preplanned():
        return masked.attention(query, key, value, mask, table)

    reference = baseline().float()
    torch.testing.assert_close(baseline_causal().float(), reference, atol=0.004, rtol=0.025)
    actual = masked(query, key, value).float()
    torch.testing.assert_close(actual, reference, atol=0.004, rtol=0.025)
    captures = {
        name: graph_replay(fn)
        for name, fn in {
            "baseline": baseline_paged,
            "baseline_causal": baseline_causal,
            "split": lambda: split(query, key, value),
            "masked_preplanned": masked_preplanned,
            "masked_dynamic": lambda: masked(query, key, value),
        }.items()
    }
    times = time_replays({name: captured[0].replay for name, captured in captures.items()}, iterations, 7)

    # Confirm the graph follows live device suffix lengths and updated physical page IDs.
    lengths[:] = [length - 9 for length in lengths]
    lengths_gpu.copy_(torch.tensor(lengths, dtype=torch.int32))
    suffix.copy_(suffix.roll(1, dims=0))
    query.normal_()
    dynamic_graph, dynamic_output = captures["masked_dynamic"]
    dynamic_graph.replay()
    torch.testing.assert_close(dynamic_output.float(), baseline().float(), atol=0.004, rtol=0.025)
    return {
        "batch": batch,
        "prefix": prefix_tokens,
        "timings": times,
        "max_abs_error": (actual - reference).abs().max().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=40)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.manual_seed(37)
    for batch in (4, 8, 16):
        for prefix in (4096, 8192, 16384):
            print(json.dumps(run_case(batch, prefix, args.iterations)), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
