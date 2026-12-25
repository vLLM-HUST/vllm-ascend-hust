# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from .rfork_test_support import _load_module, _stub

GIB = 1 << 30
DEPLOYMENT = "a" * 64


@pytest.fixture
def runtime(monkeypatch):
    logger = Mock()
    _stub(monkeypatch, "vllm.logger", logger=logger)
    _stub(monkeypatch, "vllm", __version__="0.23.0")
    path = Path(__file__).resolve().parents[4] / "examples/rfork/rfork_capacity.py"
    capacity = _load_module(monkeypatch, "rfork_capacity", path)
    npu = SimpleNamespace(
        current_device=lambda: 0,
        get_device_name=lambda _: "npu",
        mem_get_info=lambda: (33 * GIB, 64 * GIB),
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    model = SimpleNamespace(
        model="m",
        revision=None,
        hf_text_config=SimpleNamespace(),
        quantization=None,
        dtype=torch.bfloat16,
        runner_type="generate",
        max_model_len=2048,
        is_multimodal_model=False,
        is_moe=False,
        is_hybrid=False,
        is_attention_free=False,
        is_encoder_decoder=False,
    )
    cache = SimpleNamespace(
        kv_cache_memory_bytes=None,
        num_gpu_blocks_override=None,
        enable_prefix_caching=True,
        block_size=128,
        cache_dtype="auto",
        gpu_memory_utilization=0.875,
    )
    config = SimpleNamespace(
        model_config=model,
        cache_config=cache,
        kv_transfer_config=None,
        lora_config=None,
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=2048),
        load_config=SimpleNamespace(
            model_loader_extra_config={"model_url": "m@1", "model_deploy_strategy_name": "single"}
        ),
    )
    worker = SimpleNamespace(
        vllm_config=config,
        model_runner=SimpleNamespace(model_memory_usage=26 * GIB),
        init_snapshot=SimpleNamespace(total_memory=64 * GIB, free_memory=62 * GIB),
        requested_memory=56 * GIB,
        device=SimpleNamespace(index=0, type="npu"),
        peak_activation_memory=GIB,
        non_torch_memory=GIB,
    )
    native = Mock(return_value=28 * GIB)
    assert capacity.determine(worker, "one", dict(deployment_sha256=DEPLOYMENT), native) == 28 * GIB
    native.assert_called_once_with()
    profile = json.loads(logger.info.call_args.args[1])
    return capacity, worker, dict(deployment_sha256=DEPLOYMENT, profile=profile)


def test_hit_returns_exact_bytes_without_native(runtime):
    capacity, worker, options = runtime
    native = Mock()
    assert capacity.determine(worker, "two", options, native) == worker.available_kv_cache_memory_bytes == 28 * GIB
    native.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        "budget",
        "weights",
        "device",
        "free",
        "initial",
        "version",
        "deployment",
        "cache",
        "model",
        "batch",
        "override",
        "offload",
        "kv_transfer",
        "runner",
        "groups",
        "multimodal",
        "moe",
        "sliding",
        "checksum",
        "same_job",
        "malformed",
    ],
)
def test_incompatible_replays_profile_once(runtime, change, monkeypatch):
    capacity, worker, options = runtime
    cfg = worker.vllm_config
    if change == "budget":
        worker.requested_memory += 1
    elif change == "weights":
        worker.model_runner.model_memory_usage += 1
    elif change == "device":
        worker.device.index = 1
    elif change == "free":
        torch.npu.mem_get_info = lambda: (32 * GIB, 64 * GIB)
    elif change == "initial":
        worker.init_snapshot.free_memory -= GIB
    elif change == "version":
        monkeypatch.setattr(sys.modules["vllm"], "__version__", "0.31.0")
    elif change == "deployment":
        options["deployment_sha256"] = "b" * 64
    elif change == "cache":
        cfg.cache_config.block_size = 16
    elif change == "model":
        cfg.model_config.revision = "new"
    elif change == "batch":
        cfg.scheduler_config.max_num_seqs += 1
    elif change == "override":
        cfg.cache_config.kv_cache_memory_bytes = 123
    elif change == "offload":
        cfg.cache_config.kv_offloading_size = 1
    elif change == "kv_transfer":
        cfg.kv_transfer_config = object()
    elif change == "runner":
        cfg.model_config.runner_type = "pooling"
    elif change == "groups":
        worker._kvpp_cache_allocation_plan = object()
    elif change == "multimodal":
        cfg.model_config.is_multimodal_model = True
    elif change == "moe":
        cfg.model_config.is_moe = True
    elif change == "sliding":
        cfg.model_config.hf_text_config.sliding_window = 64
    elif change == "checksum":
        options["profile"]["sha256"] = "0" * 64
    elif change == "malformed":
        options["profile"] = None
    native = Mock(return_value=7)
    assert capacity.determine(worker, "one" if change == "same_job" else "two", options, native) == 7
    native.assert_called_once_with()
    assert not hasattr(worker, "available_kv_cache_memory_bytes")


@pytest.mark.parametrize(("key", "value"), [("peak", -1), ("external", True), ("bytes", 1), ("free", float("nan"))])
def test_reject_invalid_accounting_even_with_digest(runtime, key, value):
    capacity, worker, options = runtime
    record = options["profile"]
    record["profile"][key] = value
    if isinstance(value, int):
        record["sha256"] = capacity._digest(record["profile"])
    native = Mock(side_effect=RuntimeError("profile failed"))
    with pytest.raises(RuntimeError, match="profile failed"):
        capacity.determine(worker, "two", options, native)
    native.assert_called_once_with()


def test_absolute_margin_is_independent_of_change(runtime):
    capacity, worker, options = runtime
    now = capacity._snapshot(worker, DEPLOYMENT)
    record = options["profile"]
    now["free"] = record["profile"]["free"] = 32 * GIB - 1
    record["sha256"] = capacity._digest(record["profile"])
    with pytest.raises(ValueError, match="insufficient"):
        capacity._validate(record, now, "two")
