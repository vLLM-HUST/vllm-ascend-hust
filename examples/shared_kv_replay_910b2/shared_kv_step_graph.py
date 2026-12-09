"""Whole-decode replay for shared-prefix BF16 Qwen3 attention on Ascend."""

from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Callable
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass
from functools import wraps
from time import perf_counter
from types import MethodType

import torch
from masked_shared_prefix_910b2 import masked_fia
from shared_prefix_910b2 import HEAD_DIM, PAGE_SIZE


def capture_decode_graph(operation, capture_stream, pool):
    # Warm the real shape before capture. Only the runner's stream is a
    # dependency in this single-rank path, so preserve the caching allocator
    # instead of synchronizing and flushing the whole device on each miss.
    operation()
    capture_stream.wait_stream(torch.npu.current_stream())
    capture_stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.stream(capture_stream):
        graph.capture_begin(pool, capture_error_mode="global")
        try:
            output = operation()
        finally:
            graph.capture_end()
    return graph, output


@dataclass
class DecodeGraph:
    input_ids: torch.Tensor
    positions: torch.Tensor
    slots: torch.Tensor
    raw_table: torch.Tensor
    lengths: torch.Tensor
    page_table: torch.Tensor
    mask: torch.Tensor
    prefix_page_indices: torch.Tensor
    prefix_offsets: torch.Tensor
    suffix_offsets: torch.Tensor
    other_suffix_lanes: torch.Tensor
    suffix_page_offsets: torch.Tensor
    graph: object = None
    output: torch.Tensor | None = None

    @classmethod
    def allocate(cls, input_ids, positions, slots, table, prefix_pages, suffix_pages):
        batch = input_ids.numel()
        device = input_ids.device
        prefix_tokens = prefix_pages * PAGE_SIZE
        suffix_tokens = suffix_pages * PAGE_SIZE
        lanes = torch.arange(batch, device=device)
        return cls(
            torch.empty_like(input_ids),
            torch.empty_like(positions),
            torch.empty_like(slots),
            torch.empty_like(table),
            torch.empty(batch + 1, dtype=torch.int64, device=device),
            table.new_empty((1, prefix_pages + batch * suffix_pages)),
            torch.empty((batch, prefix_tokens + batch * suffix_tokens), dtype=torch.bool, device=device),
            torch.arange(prefix_pages, device=device).clamp(max=table.shape[1] - 1),
            torch.arange(prefix_tokens, device=device),
            torch.arange(suffix_tokens, device=device).repeat(batch),
            lanes[:, None] != lanes.repeat_interleave(suffix_tokens),
            torch.arange(suffix_pages, device=device),
        )

    def refresh(self, input_ids, positions, slots, table, shared, suffix_lengths):
        self.input_ids.copy_(input_ids)
        self.positions.copy_(positions)
        self.slots.copy_(slots)
        self.raw_table.copy_(table)
        self.lengths.copy_(
            torch.tensor([shared, *suffix_lengths], dtype=torch.int64, pin_memory=True), non_blocking=True
        )

    def prepare_attention(self):
        shared = self.lengths[0]
        suffix_lengths = self.lengths[1:, None]
        prefix_capacity = self.prefix_page_indices.numel()
        suffix_capacity = self.suffix_page_offsets.numel()
        first_page = self.raw_table[:1, :1]

        # CANN may read a page even if all its logits are masked. Substitute a
        # valid page wherever a padded index has no live KV allocation.
        self.page_table[:, :prefix_capacity].copy_(
            torch.where(
                self.prefix_page_indices < shared,
                self.raw_table[:1].index_select(1, self.prefix_page_indices),
                first_page,
            )
        )
        suffix = self.page_table[:, prefix_capacity:].view(self.raw_table.shape[0], suffix_capacity)
        suffix_indices = (shared + self.suffix_page_offsets).clamp(max=self.raw_table.shape[1] - 1)
        suffix.copy_(
            torch.where(
                self.suffix_page_offsets * PAGE_SIZE < suffix_lengths,
                self.raw_table.index_select(1, suffix_indices),
                first_page,
            )
        )

        split = self.prefix_offsets.numel()
        self.mask[:, :split].copy_(self.prefix_offsets >= shared * PAGE_SIZE)
        torch.logical_or(
            self.other_suffix_lanes,
            self.suffix_offsets >= suffix_lengths,
            out=self.mask[:, split:],
        )


@dataclass(frozen=True)
class StepGraphControl:
    activate: Callable[[bool], None]
    allow_capture: Callable[[bool], None]


@dataclass
class SingletonFiaGraph:
    input_ids: torch.Tensor
    positions: torch.Tensor
    slots: torch.Tensor
    raw_table: torch.Tensor
    length: torch.Tensor
    page_offsets: torch.Tensor
    token_offsets: torch.Tensor
    page_table: torch.Tensor
    mask: torch.Tensor
    graph: object = None
    output: torch.Tensor | None = None

    @classmethod
    def allocate(cls, input_ids, positions, slots, table, pages):
        tokens = pages * PAGE_SIZE
        return cls(
            torch.empty_like(input_ids),
            torch.empty_like(positions),
            torch.empty_like(slots),
            torch.empty_like(table),
            table.new_empty(1, dtype=torch.int32),
            torch.arange(pages, device=table.device) * PAGE_SIZE,
            torch.arange(tokens, device=table.device),
            table.new_empty((1, pages)),
            torch.empty((1, tokens), dtype=torch.bool, device=table.device),
        )

    def refresh(self, input_ids, positions, slots, table, length):
        self.input_ids.copy_(input_ids)
        self.positions.copy_(positions)
        self.slots.copy_(slots)
        self.raw_table.copy_(table)
        self.length.copy_(torch.tensor([length], dtype=torch.int32, pin_memory=True), non_blocking=True)

    def prepare_attention(self):
        pages = self.page_offsets.numel()
        self.page_table.copy_(
            torch.where(self.page_offsets < self.length, self.raw_table[:, :pages], self.raw_table[:, :1])
        )
        torch.ge(self.token_offsets, self.length, out=self.mask[0])


def install_step_graph(
    runner,
    minimum_prefix,
    minimum_batch,
    counters,
    *,
    verify=False,
    prefix_bucket_tokens=1024,
    graph_limit=8,
    prefix_capacities=(),
    singleton_capacities=(),
):
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context
    from vllm.v1.attention.backend import AttentionType

    from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl, AscendAttentionState

    config = runner.vllm_config
    if (
        config.model_config.hf_config.model_type != "qwen3"
        or config.parallel_config.world_size != 1
        or config.speculative_config is not None
    ):
        raise ValueError("This decode graph expects a single-rank, non-speculative Qwen3 model")
    if prefix_bucket_tokens <= 0 or prefix_bucket_tokens % PAGE_SIZE or graph_limit < 1:
        raise ValueError("Graph buckets must be page-aligned and the cache must hold at least one graph")
    bucket_pages = prefix_bucket_tokens // PAGE_SIZE
    if prefix_capacities != tuple(sorted(set(prefix_capacities))) or any(
        tokens <= 0 or tokens % PAGE_SIZE for tokens in prefix_capacities
    ):
        raise ValueError("Explicit prefix capacities must be unique, increasing, page-aligned sizes")
    capacity_pages = tuple(tokens // PAGE_SIZE for tokens in prefix_capacities)
    if singleton_capacities != tuple(sorted(set(singleton_capacities))) or any(
        tokens <= 0 or tokens % PAGE_SIZE for tokens in singleton_capacities
    ):
        raise ValueError("Singleton prefix capacities must be unique, increasing, page-aligned sizes")
    counters.setdefault("graph_evictions", 0)
    counters.setdefault("uncached_fallbacks", 0)
    counters.setdefault("singleton_replays", 0)
    capture_allowed = True

    current_prefix = ContextVar("step_graph_prefix", default=0)
    capturing = ContextVar("step_graph_attention", default=None)
    graphs = OrderedDict()
    capture_stream = torch.npu.Stream()
    # Shape graphs replay serially on the runner stream. Give them one pool;
    # a separate expandable segment per capture exhausts NPU virtual space.
    graph_pool = torch.npu.graph_pool_handle()
    original_execute = runner.execute_model
    original_model_forward = runner._model_forward
    original_attention = AscendAttentionBackendImpl.forward_impl

    @wraps(original_execute)
    def execute(self, scheduler_output, *args, **kwargs):
        groups = scheduler_output.num_common_prefix_blocks
        token = current_prefix.set(groups[0] if len(groups) == 1 else 0)
        try:
            return original_execute(scheduler_output, *args, **kwargs)
        finally:
            current_prefix.reset(token)

    @wraps(original_attention)
    def attention(impl, query, key, value, kv_cache, metadata, output):
        entry = capturing.get()
        if entry is None:
            return original_attention(impl, query, key, value, kv_cache, metadata, output)
        result = masked_fia(
            query,
            impl.key_cache.flatten(2),
            impl.value_cache.flatten(2),
            entry.mask,
            entry.page_table,
            impl.num_kv_heads,
        )
        output.view_as(result).copy_(result)
        return output

    @wraps(original_model_forward)
    def model_forward(
        self,
        num_tokens_padded,
        input_ids=None,
        positions=None,
        intermediate_tensors=None,
        inputs_embeds=None,
        **model_kwargs,
    ):
        def fallback():
            return original_model_forward(
                num_tokens_padded, input_ids, positions, intermediate_tensors, inputs_embeds, **model_kwargs
            )

        shared = current_prefix.get()
        if input_ids is None or positions is None:
            return fallback()
        singleton = bool(singleton_capacities) and num_tokens_padded == 1
        if not singleton and shared * PAGE_SIZE < minimum_prefix:
            return fallback()
        if intermediate_tensors is not None or inputs_embeds is not None or model_kwargs:
            return fallback()

        ctx = get_forward_context()
        layers = ctx.attn_metadata
        if not isinstance(layers, dict) or not layers:
            return fallback()
        metadata = next(iter(layers.values()))
        if any(item is not metadata for item in layers.values()):
            return fallback()
        batch = metadata.num_decodes
        lengths = metadata.seq_lens_list
        if (
            metadata.attn_state != AscendAttentionState.DecodeOnly
            or metadata.num_prefills
            or (batch < minimum_batch and not singleton)
            or batch != input_ids.numel()
            or batch != num_tokens_padded
            or not lengths
            or len(lengths) != batch
            or metadata.actual_seq_lengths_q != list(range(1, batch + 1))
        ):
            return fallback()

        prefix_pages = suffix_pages = 0
        if singleton:
            capacity_index = bisect_left(singleton_capacities, lengths[0])
            if capacity_index == len(singleton_capacities):
                return fallback()
            prefix_pages = singleton_capacities[capacity_index] // PAGE_SIZE
        else:
            shared = min(shared, (min(lengths) - 1) // PAGE_SIZE)
            if shared * PAGE_SIZE < minimum_prefix:
                return fallback()
            suffix_lengths = [length - shared * PAGE_SIZE for length in lengths]
            max_suffix = max(suffix_lengths)
            if max_suffix > 8 * PAGE_SIZE:
                return fallback()
            if capacity_pages:
                bucket_index = bisect_left(capacity_pages, shared)
                if bucket_index == len(capacity_pages):
                    return fallback()
                prefix_pages = capacity_pages[bucket_index]
            else:
                prefix_pages = ((shared + bucket_pages - 1) // bucket_pages) * bucket_pages
            suffix_pages = max(2, 1 << ((max_suffix - 1) // PAGE_SIZE).bit_length())

        table = metadata.block_tables[:batch]
        if singleton and prefix_pages > table.shape[1]:
            return fallback()
        slots = metadata.slot_mapping[:batch]
        shape = (batch, prefix_pages, suffix_pages, table.shape, positions.shape, input_ids.device, tuple(layers))
        entry = graphs.get(shape)
        start_refresh = perf_counter()
        if entry is None:
            if not capture_allowed:
                counters["uncached_fallbacks"] += 1
                return fallback()
            impls = [getattr(ctx.no_compile_layers.get(name), "impl", None) for name in layers]
            if any(
                type(impl) is not AscendAttentionBackendImpl
                or impl.head_size != HEAD_DIM
                or impl.scale != HEAD_DIM**-0.5
                or impl.attn_type != AttentionType.DECODER
                or impl.sliding_window is not None
                or impl.sinks is not None
                or impl.alibi_slopes is not None
                or impl.enable_c8_quant
                or impl.enable_hamming_sparse
                or impl.key_cache is None
                or impl.key_cache.dtype != torch.bfloat16
                or impl.key_cache.shape[1] != PAGE_SIZE
                for impl in impls
            ):
                return fallback()
            if singleton:
                entry = SingletonFiaGraph.allocate(input_ids, positions, slots, table, prefix_pages)
            else:
                entry = DecodeGraph.allocate(input_ids, positions, slots, table, prefix_pages, suffix_pages)
        if singleton:
            entry.refresh(input_ids, positions, slots, table, lengths[0])
        else:
            entry.refresh(input_ids, positions, slots, table, shared, suffix_lengths)
        counters["refresh_ms"] += (perf_counter() - start_refresh) * 1000

        def masked_forward():
            static_metadata = copy(metadata)
            static_metadata.slot_mapping = entry.slots
            saved_mode = ctx.cudagraph_runtime_mode
            ctx.cudagraph_runtime_mode = CUDAGraphMode.NONE
            ctx.attn_metadata = dict.fromkeys(layers, static_metadata)
            token = capturing.set(entry)
            try:
                entry.prepare_attention()
                return original_model_forward(num_tokens_padded, entry.input_ids, entry.positions)
            finally:
                capturing.reset(token)
                ctx.attn_metadata = layers
                ctx.cudagraph_runtime_mode = saved_mode

        if entry.graph is None:
            capture_start = perf_counter()
            if len(graphs) == graph_limit:
                torch.npu.current_stream().synchronize()
                _, evicted = graphs.popitem(last=False)
                evicted.graph.reset()
                del evicted
                counters["graph_evictions"] += 1
            entry.graph, entry.output = capture_decode_graph(masked_forward, capture_stream, graph_pool)
            graphs[shape] = entry
            counters["captures"] += 1
            counters["capture_ms"] += (perf_counter() - capture_start) * 1000
        graphs.move_to_end(shape)
        replay_start = perf_counter()
        entry.graph.replay()
        counters["replay_submit_ms"] += (perf_counter() - replay_start) * 1000
        if verify:
            reference = masked_forward()
            torch.testing.assert_close(entry.output, reference, atol=0.004, rtol=0.008)
            counters["verified_replays"] += 1
        counters["model_replays"] += 1
        counters["singleton_replays"] += singleton
        counters["layer_calls"] += len(layers)
        counters["layer_queries"] += len(layers) * batch
        return entry.output

    def activate(enabled):
        AscendAttentionBackendImpl.forward_impl = attention if enabled else original_attention
        runner.execute_model = MethodType(execute, runner) if enabled else original_execute
        runner._model_forward = MethodType(model_forward, runner) if enabled else original_model_forward

    def allow_capture(enabled):
        nonlocal capture_allowed
        capture_allowed = enabled

    activate(True)
    return StepGraphControl(activate, allow_capture)
