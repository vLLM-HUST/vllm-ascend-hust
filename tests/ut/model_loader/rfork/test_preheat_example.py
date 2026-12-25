# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from examples.rfork import rfork_preheat as example


class TrialTable:
    def __init__(
        self,
        *,
        block_size,
        max_num_reqs,
        max_num_blocks_per_req,
        max_num_batched_tokens,
        pin_memory,
        device,
        kernel_sizes,
        cp_kv_cache_interleave_size,
    ):
        assert (block_size, max_num_reqs, max_num_blocks_per_req, max_num_batched_tokens) == (16, 2, 4, 64)
        assert not pin_memory and kernel_sizes == [16] and cp_kv_cache_interleave_size == 1
        self.block_table = NS(gpu=torch.empty((2, 4), dtype=torch.int32))
        self.slot_mapping = NS(gpu=torch.empty(68, dtype=torch.int32))

    def compute_slot_mapping(self, batch, query, positions):
        assert query.dtype == torch.int32 and positions.dtype == torch.int64
        slots = self.slot_mapping.gpu
        for row in range(batch):
            for i in range(query[row], query[row + 1]):
                p = int(positions[i])
                slots[i] = self.block_table.gpu[row, p // 16] * 16 + p % 16
        slots[len(positions) : 64] = -1


def penalties(logits, prompt, presence, frequency, repetition, history):
    assert prompt.dtype == torch.int64 and logits.dtype == torch.float32
    for i, ids in enumerate(history):
        for token in set(ids + prompt[i].tolist()):
            logits[i, token] /= repetition[i]
    return logits


def rotate(pos, q, k, cache, width, rotary, neox):
    assert q.stride(0) == 64 and neox and rotary == width and pos.dtype == torch.int64
    cos, sin = cache[pos].chunk(2, dim=-1)

    def apply(t):
        a, b = t.reshape(len(pos), -1, width).chunk(2, dim=-1)
        return torch.cat((a * cos[:, None] - b * sin[:, None], a * sin[:, None] + b * cos[:, None]), dim=-1).reshape(
            t.shape
        )

    return apply(q), apply(k)


@pytest.fixture
def trial(monkeypatch):
    model = NS(
        dtype=torch.bfloat16,
        enforce_eager=True,
        quantization=None,
        is_moe=False,
        is_multimodal_model=False,
        is_encoder_decoder=False,
        is_hybrid=False,
        is_attention_free=False,
        skip_tokenizer_init=False,
        runner_type="generate",
        get_vocab_size=lambda: 32,
        get_head_size=lambda: 8,
        hf_text_config=NS(
            num_attention_heads=4, num_key_value_heads=2, hidden_size=32, rope_parameters={"rope_theta": 10000.0}
        ),
    )
    parallel = NS(world_size=1, tensor_parallel_size=1, data_parallel_size=1)
    cfg = NS(model_config=model, parallel_config=parallel, speculative_config=None)
    source = NS(
        block_table=NS(gpu=torch.full((2, 4), 42, dtype=torch.int32)),
        slot_mapping=NS(gpu=torch.full((68,), 42, dtype=torch.int32)),
        use_hybrid_blocks=False,
        block_size=16,
        max_num_batched_tokens=64,
        cp_kv_cache_interleave_size=1,
        dcp_world_size=1,
    )
    runner = NS(
        max_num_tokens=64,
        input_batch=NS(block_table=NS(block_tables=[source])),
        positions=torch.zeros(64, dtype=torch.int64),
        query_start_loc=NS(gpu=torch.zeros(3, dtype=torch.int32)),
    )
    worker = NS(vllm_config=cfg, device="cpu", model_runner=runner)
    api = NS(
        architecture=Mock(),
        tokenizer=Mock(),
        penalties=Mock(side_effect=penalties),
        rotate=Mock(side_effect=rotate),
        table=Mock(side_effect=TrialTable),
        npu=Mock(),
    )
    monkeypatch.setattr(torch, "npu", api.npu, raising=False)
    for name, attrs in {
        "vllm.model_executor.model_loader.utils": NS(get_model_architecture=api.architecture),
        "vllm.tokenizers": NS(cached_tokenizer_from_config=api.tokenizer),
        "vllm.triton_utils": NS(HAS_TRITON=True),
        "vllm.logger": NS(logger=Mock()),
        "vllm_ascend.ops.rotary_embedding": NS(rope_forward_oot=api.rotate),
        "vllm_ascend.sample.penalties": NS(apply_all_penalties=api.penalties),
        "vllm_ascend.worker.block_table": NS(BlockTable=api.table, PAD_SLOT_ID=-1),
    }.items():
        monkeypatch.setitem(sys.modules, name, attrs)
    return NS(worker=worker, model=model, parallel=parallel, text=model.hf_text_config, api=api, source=source)


def test_preheat_uses_private_buffers_and_native_caches(trial):
    api = trial.api
    rng = torch.get_rng_state()
    example.preheat(trial.worker)
    api.architecture.assert_called_once_with(trial.model)
    api.tokenizer.assert_called_once_with(model_config=trial.model)
    api.table.assert_called_once()
    assert [len(c.args[0]) for c in api.rotate.call_args_list] == [1, 2, 23, 16]
    assert [(len(c.args[0]), len(c.args[-1][0])) for c in api.penalties.call_args_list] == [
        (b, n) for b in (1, 2) for n in (0, 1, 7, 16)
    ]
    assert (trial.source.block_table.gpu == 42).all() and (trial.source.slot_mapping.gpu == 42).all()
    assert torch.equal(torch.get_rng_state(), rng)
    api.npu.empty_cache.assert_called_once()
    api.npu.reset_peak_memory_stats.assert_not_called()


@pytest.mark.parametrize(
    "target,field,value",
    [
        ("parallel", "tensor_parallel_size", 2),
        ("model", "is_moe", True),
        ("model", "dtype", torch.float16),
        ("model", "enforce_eager", False),
        ("model", "quantization", "int8"),
        ("model", "is_multimodal_model", True),
        ("text", "rope_interleaved", True),
        ("text", "partial_rotary_factor", 0.5),
        ("text", "rope_parameters", {}),
        ("source", "use_hybrid_blocks", True),
    ],
)
def test_reject_before_cache_or_device_use(trial, target, field, value):
    setattr(getattr(trial, target), field, value)
    with pytest.raises(ValueError, match="RFork preheat"):
        example.preheat(trial.worker)
    trial.api.architecture.assert_not_called()
    trial.api.npu.synchronize.assert_not_called()


@pytest.mark.parametrize("bad", ["penalty", "slot", "RoPE"])
def test_wrong_result_stops_before_standby(trial, bad, monkeypatch):
    if bad == "penalty":
        trial.api.penalties.side_effect = lambda logits, *args: logits
    elif bad == "slot":
        monkeypatch.setattr(TrialTable, "compute_slot_mapping", lambda *args: None)
    else:
        trial.api.rotate.side_effect = lambda pos, q, k, *args: (q, k)
    with pytest.raises(RuntimeError, match=bad):
        example.preheat(trial.worker)
    trial.api.npu.empty_cache.assert_called_once()
