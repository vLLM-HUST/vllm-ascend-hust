"""Compare paged decode with graph-replayable shared-prefix attention on 910B2."""

import argparse
import json
from statistics import median
from time import perf_counter_ns

import torch
import torch_npu

PAGE_SIZE = 128
HEAD_DIM = 128


def paged_attention(query, key, value, table, q_ends, kv_lengths, kv_heads, *, lse):
    return torch_npu.npu_fused_infer_attention_score(
        query,
        key,
        value,
        block_table=table,
        actual_seq_lengths=q_ends,
        actual_seq_lengths_kv=kv_lengths,
        block_size=PAGE_SIZE,
        input_layout="TND",
        num_heads=query.shape[1],
        num_key_value_heads=kv_heads,
        scale=HEAD_DIM**-0.5,
        softmax_lse_flag=lse,
    )


def merge_attention(prefix_output, prefix_lse, suffix_output, suffix_lse):
    """Reduce two disjoint, nonempty KV partitions with a stable normalization."""
    prefix_weight = torch.sigmoid(prefix_lse - suffix_lse)
    delta = prefix_output.float() - suffix_output.float()
    return torch.addcmul(suffix_output.float(), delta, prefix_weight).to(suffix_output.dtype)


def merge_attention_native(prefix_output, prefix_lse, suffix_output, suffix_lse):
    output, _ = torch_npu.npu_attention_update(
        [prefix_lse.flatten(), suffix_lse.flatten()],
        [prefix_output.flatten(0, 1), suffix_output.flatten(0, 1)],
        0,
    )
    return output.view_as(prefix_output)


class SharedPrefixDecode:
    """A fixed group of one-token decode requests with page-aligned shared KV.

    Tables refer to the existing paged cache. One prefix row serves all queries;
    each request still has a private, nonempty suffix. This layout only applies
    to full-context attention, where every query may attend to the entire prefix.
    The constructor fixes graph geometry and the host lengths for this prototype.
    """

    def __init__(self, prefix_table, suffix_table, prefix_length, suffix_lengths, kv_heads):
        self.prefix_table = prefix_table
        self.suffix_table = suffix_table
        self.prefix_lengths = [prefix_length]
        self.suffix_lengths = list(suffix_lengths)
        self.batch_size = len(self.suffix_lengths)
        self.suffix_q_ends = list(range(1, self.batch_size + 1))
        self.kv_heads = kv_heads

    def prefix(self, query, key, value, *, lse=True, fold_heads=False):
        if not fold_heads:
            return paged_attention(
                query,
                key,
                value,
                self.prefix_table,
                [self.batch_size],
                self.prefix_lengths,
                self.kv_heads,
                lse=lse,
            )
        # Keep each KV head's group contiguous while moving requests to Q heads.
        batch, heads, dim = query.shape
        group = heads // self.kv_heads
        folded = query.view(batch, self.kv_heads, group, dim).transpose(0, 1)
        folded = folded.reshape(1, batch * heads, dim)
        output, logsumexp = paged_attention(
            folded,
            key,
            value,
            self.prefix_table,
            [1],
            self.prefix_lengths,
            self.kv_heads,
            lse=lse,
        )

        def unfold(tensor):
            return tensor.view(self.kv_heads, batch, group, -1).transpose(0, 1).reshape(batch, heads, -1)

        return unfold(output), unfold(logsumexp) if lse else logsumexp

    def suffix(self, query, key, value):
        return paged_attention(
            query,
            key,
            value,
            self.suffix_table,
            self.suffix_q_ends,
            self.suffix_lengths,
            self.kv_heads,
            lse=True,
        )

    def __call__(self, query, key, value, merge=merge_attention_native, *, fold_heads=False):
        return merge(*self.prefix(query, key, value, fold_heads=fold_heads), *self.suffix(query, key, value))

    def on_two_streams(self, query, key, value, suffix_stream):
        main_stream = torch.npu.current_stream()
        suffix_stream.wait_stream(main_stream)
        with torch.npu.stream(suffix_stream):
            suffix = self.suffix(query, key, value)
        prefix = self.prefix(query, key, value)
        main_stream.wait_stream(suffix_stream)
        for tensor in suffix:
            tensor.record_stream(main_stream)
        for tensor in (query, key, value, self.suffix_table):
            tensor.record_stream(suffix_stream)
        return merge_attention_native(*prefix, *suffix)


def graph_replay(operation):
    operation()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = operation()
    return graph, output


class DynamicSuffixReplay:
    """Replay one prefix plan while patching the actual suffix lengths on the host."""

    def __init__(self, plan, query, key, value, *, concurrent=False):
        self.plan = plan
        self.query = query
        self.key = key
        self.value = value
        self.max_suffix = plan.suffix_table.shape[1] * PAGE_SIZE
        self.kwargs = dict(
            query=query,
            key=key,
            value=value,
            block_table=plan.suffix_table,
            block_size=PAGE_SIZE,
            input_layout="TND",
            actual_seq_lengths=plan.suffix_q_ends,
            num_heads=query.shape[1],
            num_key_value_heads=plan.kv_heads,
            scale=HEAD_DIM**-0.5,
            softmax_lse_flag=True,
        )
        self.suffix = (torch.empty_like(query), torch.empty_like(query[..., :1], dtype=torch.float32))
        self.workspace = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
            **self.kwargs,
            actual_seq_lengths_kv=[self.max_suffix] * plan.batch_size,
        )
        self.ready = torch.npu.ExternalEvent()
        self.update_stream = torch.npu.Stream(device=query.device)
        self.suffix_stream = torch.npu.Stream(device=query.device) if concurrent else None
        self.handle = None
        self._suffix_attention(plan.suffix_lengths)
        plan.prefix(query, key, value)
        torch.npu.synchronize()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph):
            if self.suffix_stream is None:
                prefix = plan.prefix(query, key, value)
                self._capture_suffix()
            else:
                main_stream = torch.npu.current_stream()
                self.suffix_stream.wait_stream(main_stream)
                with torch.npu.stream(self.suffix_stream):
                    self._capture_suffix()
                prefix = plan.prefix(query, key, value)
                main_stream.wait_stream(self.suffix_stream)
            self.output = merge_attention_native(*prefix, *self.suffix)

    def _capture_suffix(self):
        stream = torch.npu.current_stream()
        self.ready.wait(stream)
        self.ready.reset(stream)
        torch.npu.graph_task_group_begin(stream)
        self._suffix_attention(self.plan.suffix_lengths)
        self.handle = torch.npu.graph_task_group_end(stream)

    def _suffix_attention(self, lengths):
        torch_npu.npu_fused_infer_attention_score.out(
            **self.kwargs,
            actual_seq_lengths_kv=lengths,
            workspace=self.workspace,
            out=self.suffix,
        )

    def replay(self, suffix_lengths):
        if len(suffix_lengths) != self.plan.batch_size or not all(
            1 <= length <= self.max_suffix for length in suffix_lengths
        ):
            raise ValueError("suffix lengths exceed the captured page-table capacity")
        self.update_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(self.update_stream):
            torch.npu.graph_task_update_begin(self.update_stream, self.handle)
            self._suffix_attention(suffix_lengths)
            torch.npu.graph_task_update_end(self.update_stream)
            self.ready.record(self.update_stream)
        self.graph.replay()
        return self.output


def time_replays(replays, iterations, repeats):
    samples = {name: [] for name in replays}
    for replay in replays.values():
        for _ in range(5):
            replay()
    torch.npu.synchronize()
    for repeat in range(repeats):
        names = list(replays)
        if repeat % 2:
            names.reverse()
        for name in names:
            start = torch.npu.Event(enable_timing=True)
            stop = torch.npu.Event(enable_timing=True)
            wall_start = perf_counter_ns()
            start.record()
            for _ in range(iterations):
                replays[name]()
            stop.record()
            stop.synchronize()
            wall_us = (perf_counter_ns() - wall_start) / iterations / 1_000
            device_us = start.elapsed_time(stop) * 1_000 / iterations
            samples[name].append((round(device_us, 3), round(wall_us, 3)))
    return {
        name: {
            "device_us": round(median(row[0] for row in rows), 3),
            "wall_us": round(median(row[1] for row in rows), 3),
            "samples_device_wall_us": rows,
        }
        for name, rows in samples.items()
    }


def run_case(batch_size, prefix_length, suffix_length, q_heads, kv_heads, iterations, repeats, parallel=False):
    prefix_pages = prefix_length // PAGE_SIZE
    suffix_pages = (suffix_length + PAGE_SIZE - 1) // PAGE_SIZE
    page_count = prefix_pages + batch_size * suffix_pages
    # Noncontiguous physical pages and private suffix pages, with no KV copy.
    pages = torch.randperm(page_count, dtype=torch.int32, device="npu")
    prefix_table = pages[:prefix_pages].reshape(1, -1).contiguous()
    suffix_table = pages[prefix_pages:].reshape(batch_size, -1).contiguous()
    full_table = torch.cat((prefix_table.expand(batch_size, -1), suffix_table), dim=1)
    duplicated_prefix_table = prefix_table.repeat(batch_size, 1)
    cache_shape = (page_count, PAGE_SIZE, kv_heads * HEAD_DIM)
    query = torch.randn((batch_size, q_heads, HEAD_DIM), dtype=torch.bfloat16, device="npu")
    key = torch.randn(cache_shape, dtype=torch.bfloat16, device="npu")
    value = torch.randn_like(key)
    q_ends = list(range(1, batch_size + 1))
    suffix_lengths = [max(1, suffix_length - i % 7) for i in range(batch_size)]
    full_lengths = [prefix_length + length for length in suffix_lengths]
    candidate = SharedPrefixDecode(prefix_table, suffix_table, prefix_length, suffix_lengths, kv_heads)

    def baseline():
        return paged_attention(
            query,
            key,
            value,
            full_table,
            q_ends,
            full_lengths,
            kv_heads,
            lse=False,
        )[0]

    def split():
        return candidate(query, key, value)

    def split_pointwise():
        return candidate(query, key, value, merge=merge_attention)

    def split_folded():
        return candidate(query, key, value, fold_heads=True)

    def baseline_prefix():
        return paged_attention(
            query,
            key,
            value,
            duplicated_prefix_table,
            q_ends,
            [prefix_length] * batch_size,
            kv_heads,
            lse=False,
        )[0]

    def grouped_prefix():
        return candidate.prefix(query, key, value, lse=False)[0]

    operations = {
        "baseline": baseline,
        "shared_prefix_native": split,
        "shared_prefix_pointwise": split_pointwise,
        "prefix_baseline": baseline_prefix,
        "prefix_multi_q": grouped_prefix,
    }
    if batch_size * q_heads <= 256 and batch_size * q_heads // kv_heads <= 64:
        operations["shared_prefix_folded"] = split_folded
    if parallel:
        suffix_stream = torch.npu.Stream()
        operations["shared_prefix_concurrent"] = lambda: candidate.on_two_streams(query, key, value, suffix_stream)
    captured = {name: graph_replay(op) for name, op in operations.items()}
    replays = {name: pair[0].replay for name, pair in captured.items()}
    errors = {}
    for step in range(2):
        # Keep captured addresses stable while changing Q and the page mappings.
        if step:
            query.normal_()
            prefix_table.copy_(prefix_table.flip(1))
            suffix_table.copy_(suffix_table.roll(1, dims=0))
            full_table[:, :prefix_pages].copy_(prefix_table)
            full_table[:, prefix_pages:].copy_(suffix_table)
            duplicated_prefix_table.copy_(prefix_table)
        for graph, _ in captured.values():
            graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(captured["baseline"][1], baseline(), atol=0.001, rtol=0.005)
        for name in operations.keys() - {"baseline", "prefix_baseline"}:
            reference = "prefix_baseline" if name == "prefix_multi_q" else "baseline"
            expected = captured[reference][1].float().cpu()
            actual = captured[name][1].float().cpu()
            torch.testing.assert_close(actual, expected, atol=0.004, rtol=0.025)
            errors[name] = max(errors.get(name, 0.0), (actual - expected).abs().max().item())
    for concurrent in (False, True) if parallel else (False,):
        name = "dynamic_suffix_concurrent" if concurrent else "dynamic_suffix_replay"
        dynamic = DynamicSuffixReplay(candidate, query, key, value, concurrent=concurrent)
        for step in (0, 1, 3):
            query.normal_()
            lengths = [max(1, length - step) for length in suffix_lengths]
            dynamic_output = dynamic.replay(lengths).float().cpu()
            expected = (
                paged_attention(
                    query,
                    key,
                    value,
                    full_table,
                    q_ends,
                    [prefix_length + length for length in lengths],
                    kv_heads,
                    lse=False,
                )[0]
                .float()
                .cpu()
            )
            torch.testing.assert_close(dynamic_output, expected, atol=0.004, rtol=0.025)
            errors[name] = max(errors.get(name, 0.0), (dynamic_output - expected).abs().max().item())
        replays[name] = lambda graph=dynamic: graph.replay(suffix_lengths)
    times = time_replays(replays, iterations, repeats)
    return {
        "batch": batch_size,
        "prefix": prefix_length,
        "max_suffix": suffix_length,
        "q_heads": q_heads,
        "kv_heads": kv_heads,
        "max_abs_error": errors,
        "timings": times,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--prefixes", type=int, nargs="+", default=[1024, 4096, 16384])
    parser.add_argument("--suffix", type=int, default=64)
    parser.add_argument("--q-heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--parallel", action="store_true")
    args = parser.parse_args()
    if any(length <= 0 or length % PAGE_SIZE for length in args.prefixes):
        parser.error("prefix lengths must be positive multiples of 128")
    if min(*args.batches, args.suffix, args.q_heads, args.kv_heads, args.iterations, args.repeats) <= 0:
        parser.error("dimensions and timing parameters must be positive")
    if args.q_heads % args.kv_heads:
        parser.error("query heads must be divisible by KV heads")
    torch.manual_seed(23)
    torch.npu.set_device(args.device)
    for batch_size in args.batches:
        for prefix_length in args.prefixes:
            result = run_case(
                batch_size,
                prefix_length,
                args.suffix,
                args.q_heads,
                args.kv_heads,
                args.iterations,
                args.repeats,
                args.parallel,
            )
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
