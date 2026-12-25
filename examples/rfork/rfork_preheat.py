# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional pre-load warmup for an isolated, single-rank RFork standby worker.

The caller must select a dense decoder using full-head NeoX rotary embeddings.
HF metadata can rule out incompatible layouts but cannot prove the forward path
of arbitrary model code. No model instance or weights are needed here.
"""

import time

import torch


def _validate(worker):
    cfg = worker.vllm_config
    model = cfg.model_config
    parallel = cfg.parallel_config
    if (
        parallel.world_size != 1
        or parallel.tensor_parallel_size != 1
        or parallel.data_parallel_size != 1
        or cfg.speculative_config is not None
        or model.dtype != torch.bfloat16
        or not model.enforce_eager
        or model.quantization is not None
        or model.is_moe
        or model.is_multimodal_model
        or model.is_encoder_decoder
        or model.is_hybrid
        or model.is_attention_free
        or model.skip_tokenizer_init
        or model.runner_type != "generate"
        or model.get_vocab_size() < 4
    ):
        raise ValueError("RFork preheat requires a single-rank dense BF16 eager decoder with a tokenizer")
    text = model.hf_text_config
    width = model.get_head_size()
    params = getattr(text, "rope_parameters", None) or getattr(text, "rope_scaling", None) or {}
    if (
        not isinstance(params, dict)
        or not (getattr(text, "rope_theta", None) or params.get("rope_theta"))
        or params.get("rope_type", params.get("type", "default")) != "default"
        or params.get("mrope_section") is not None
        or params.get("rope_interleaved", False)
        or not params.get("is_neox_style", True)
        or params.get("partial_rotary_factor", 1) != 1
        or getattr(text, "partial_rotary_factor", 1) != 1
        or getattr(text, "rotary_dim", width) != width
        or getattr(text, "rope_interleaved", False)
        or getattr(text, "rotary_interleaved", False)
        or not getattr(text, "is_neox_style", True)
        or width <= 0
        or width % 2
        or width * text.num_attention_heads != text.hidden_size
        or getattr(text, "num_key_value_heads", 0) <= 0
        or text.num_attention_heads % text.num_key_value_heads
    ):
        raise ValueError("RFork preheat requires full-width NeoX RoPE")

    runner = worker.model_runner
    tables = runner.input_batch.block_table.block_tables
    if len(tables) != 1 or runner.max_num_tokens < 23:
        raise ValueError("RFork preheat requires a single KV group and at least 23 batched tokens")
    table = tables[0]
    if (
        table.dcp_world_size != 1
        or getattr(table, "pcp_world_size", 1) != 1
        or table.use_hybrid_blocks
        or getattr(table, "is_circular", False)
        or table.max_num_batched_tokens != runner.max_num_tokens
        or table.block_size < 1
        or table.block_table.gpu.stride(0) * table.block_size < 23
    ):
        raise ValueError("RFork preheat requires an ordinary single-rank KV block table")


def _penalties(worker):
    from vllm_ascend.sample.penalties import apply_all_penalties

    device = worker.device
    vocab = worker.vllm_config.model_config.get_vocab_size()
    for batch in (1, 2):
        prompt = torch.full((batch, 23), 1, device=device, dtype=torch.int64)
        repetition = torch.full((batch,), 1.05, device=device, dtype=torch.float32)
        zeros = torch.zeros_like(repetition)
        for length in (0, 1, 7, 16):
            logits = torch.ones((batch, vocab), device=device, dtype=torch.float32)
            history = [[i + 2] * length for i in range(batch)]
            output = apply_all_penalties(logits, prompt, zeros, zeros, repetition, history)
            expected = torch.ones((batch, 4), device="cpu", dtype=torch.float32)
            expected[:, 1] = 1 / 1.05
            if length:
                for i in range(batch):
                    expected[i, i + 2] = 1 / 1.05
            if not torch.allclose(output[:, :4].cpu(), expected):
                raise RuntimeError("RFork penalty preheat produced incorrect logits")


def _slot(worker):
    from vllm_ascend.worker.block_table import PAD_SLOT_ID, BlockTable

    runner = worker.model_runner
    source = runner.input_batch.block_table.block_tables[0]
    stride = source.block_table.gpu.stride(0)
    block = source.block_size
    limit = source.max_num_batched_tokens
    # Only the layout is shared. The native constructor allocates private
    # buffers, including any backend-specific padding in the output.
    trial = BlockTable(
        block_size=block,
        max_num_reqs=2,
        max_num_blocks_per_req=stride,
        max_num_batched_tokens=limit,
        pin_memory=False,
        device=worker.device,
        kernel_sizes=[block],
        cp_kv_cache_interleave_size=source.cp_kv_cache_interleave_size,
    )
    table = torch.arange(3, 3 + 2 * stride, dtype=torch.int32, device="cpu").reshape(2, stride).flip(1)
    trial.block_table.gpu.copy_(table)
    for tokens, batch in ((23, 1), (1, 1), (2, 2), (16, 1)):
        starts = [0, tokens] if batch == 1 else [0, 1, 2]
        pos = list(range(tokens))
        query = torch.tensor(starts, dtype=runner.query_start_loc.gpu.dtype, device=worker.device)
        positions = torch.tensor(pos, dtype=runner.positions.dtype, device=worker.device)
        trial.slot_mapping.gpu.fill_(-77)
        trial.compute_slot_mapping(batch, query, positions)
        expected = [int(table[0 if batch == 1 else i, p // block]) * block + p % block for i, p in enumerate(pos)]
        if trial.slot_mapping.gpu[:limit].cpu().tolist() != expected + [PAD_SLOT_ID] * (limit - tokens):
            raise RuntimeError("RFork slot preheat produced incorrect indices")


def _rope(worker):
    from vllm_ascend.ops.rotary_embedding import rope_forward_oot

    model = worker.vllm_config.model_config
    text = model.hf_text_config
    width = model.get_head_size()
    kv = text.num_key_value_heads * width
    sizes = (text.hidden_size, kv, kv)
    # cos=0, sin=1 maps every NeoX head (1, 1) to (-1, 1).
    expected = torch.ones(width, dtype=model.dtype, device="cpu")
    expected[: width // 2] = -1
    for tokens in (1, 2, 23, 16):
        packed = torch.ones((tokens, sum(sizes)), dtype=model.dtype, device=worker.device)
        q, k, _ = packed.split(sizes, dim=-1)
        pos = torch.arange(tokens, dtype=torch.int64, device=worker.device)
        cache = torch.zeros((tokens, width), dtype=model.dtype, device=worker.device)
        cache[:, width // 2 :] = 1
        rotated = rope_forward_oot(pos, q, k, cache, width, width, True)
        for tensor, size in zip(rotated, sizes[:2], strict=True):
            if tensor.shape != (tokens, size) or not torch.equal(
                tensor.cpu().reshape(-1, width), expected.expand(tokens * (size // width), width)
            ):
                raise RuntimeError("RFork RoPE preheat produced incorrect rotation")


def preheat(worker) -> None:
    """Populate native caches and run synthetic operators before entering standby."""
    _validate(worker)
    from vllm.logger import logger
    from vllm.model_executor.model_loader.utils import get_model_architecture
    from vllm.tokenizers import cached_tokenizer_from_config
    from vllm.triton_utils import HAS_TRITON

    if not HAS_TRITON:
        raise ValueError("RFork preheat requires Triton")
    model = worker.vllm_config.model_config
    start = time.monotonic()
    get_model_architecture(model)
    logger.info("RFork preheat architecture took %.3f seconds", time.monotonic() - start)
    start = time.monotonic()
    cached_tokenizer_from_config(model_config=model)
    logger.info("RFork preheat tokenizer took %.3f seconds", time.monotonic() - start)
    try:
        with torch.inference_mode():
            for name, operation in (("penalties", _penalties), ("slot", _slot), ("rope", _rope)):
                start = time.monotonic()
                operation(worker)
                torch.npu.synchronize()
                logger.info("RFork preheat %s took %.3f seconds", name, time.monotonic() - start)
    finally:
        torch.npu.synchronize()
        torch.npu.empty_cache()
