# SPDX-License-Identifier: Apache-2.0
"""The single-row dispatch must leave unsupported routing modes unchanged."""

from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend import envs
from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.ops.fused_moe import token_dispatcher as dispatcher
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.ops.fused_moe.dataclass.router_input import MoeRouterInput
from vllm_ascend.quantization.quant_type import QuantType


@pytest.fixture
def configs(monkeypatch):
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen3_5_moe_text")),
        parallel_config=SimpleNamespace(tensor_parallel_size=2, enable_expert_parallel=False),
        lora_config=None,
    )
    ascend = SimpleNamespace(
        eplb_config=SimpleNamespace(dynamic_eplb=False),
        enable_force_eplb=False,
    )
    monkeypatch.setenv("VLLM_HUST_MOE_DECODE_DISPATCH", "1")
    monkeypatch.setattr(dispatcher, "HAS_TRITON", True)
    monkeypatch.setattr(dispatcher, "get_ascend_config", lambda: ascend)
    monkeypatch.setattr(dispatcher, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setattr(dispatcher, "get_current_hardware_profile", lambda: Mock(supports=lambda cap: True))
    monkeypatch.delenv("VLLM_HUST_GMM_ROUTE_TRACE_DIR", raising=False)
    return cfg, ascend


def make_dispatcher(top_k=8, experts=256, local=256):
    return dispatcher.TokenDispatcherWithAllGather(top_k=top_k, num_experts=experts, num_local_experts=local)


def tensor(shape, dtype, device="npu", contiguous=True):
    return SimpleNamespace(
        shape=torch.Size(shape),
        dtype=dtype,
        device=SimpleNamespace(type=device),
        is_contiguous=lambda: contiguous,
    )


def inputs():
    return dispatcher.MoETokenDispatchInput(
        hidden_states=tensor((1, 2048), torch.bfloat16),
        topk_ids=tensor((1, 8), torch.int32),
        topk_weights=torch.rand(1, 8),
        routing=MoeRouterInput(None, 0, None, False),
        quant=MoEQuantParams(),
    )


def test_env_switch_default_is_off(monkeypatch):
    monkeypatch.delenv("VLLM_HUST_MOE_DECODE_DISPATCH", raising=False)
    assert "qwen35_moe_decode_dispatch" not in AscendConfig.__dataclass_fields__
    assert envs.VLLM_HUST_MOE_DECODE_DISPATCH is False
    monkeypatch.setenv("VLLM_HUST_MOE_DECODE_DISPATCH", "1")
    assert envs.VLLM_HUST_MOE_DECODE_DISPATCH is True


def test_single_row_hit_and_multi_row_fallback(configs):
    d, data = make_dispatcher(), inputs()
    assert d._can_dispatch_single_row(data)
    for rows in (2, 8):
        assert not d._can_dispatch_single_row(
            replace(data, hidden_states=tensor((rows, 2048), torch.bfloat16))
        )


def test_cold_import_without_triton():
    root = Path(__file__).resolve().parents[3]
    script = textwrap.dedent(
        """
        import os
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock

        sys.modules["triton"] = None
        sys.modules["triton.language"] = None

        import vllm.triton_utils as triton_utils
        assert triton_utils.HAS_TRITON is False

        import vllm_ascend.ops.fused_moe.token_dispatcher as dispatcher
        from vllm_ascend.ops.triton import moe_decode_dispatch

        assert dispatcher.HAS_TRITON is False
        assert moe_decode_dispatch.HAS_TRITON is False

        config = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen3_5_moe_text")),
            parallel_config=SimpleNamespace(tensor_parallel_size=2, enable_expert_parallel=False),
            lora_config=None,
        )
        ascend = SimpleNamespace(
            eplb_config=SimpleNamespace(dynamic_eplb=False),
            enable_force_eplb=False,
        )
        os.environ["VLLM_HUST_MOE_DECODE_DISPATCH"] = "1"
        dispatcher.get_current_vllm_config_or_none = lambda: config
        dispatcher.get_ascend_config = lambda: ascend
        dispatcher.get_current_hardware_profile = lambda: Mock(supports=lambda cap: True)
        td = dispatcher.TokenDispatcherWithAllGather(top_k=8, num_experts=256, num_local_experts=256)
        assert td.use_decode_dispatch is False
        print("COLD_IMPORT_OK")
        """
    )
    env = os.environ.copy()
    paths = [str(root)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != str(root)]
    env["PYTHONPATH"] = os.pathsep.join(paths)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "COLD_IMPORT_OK" in proc.stdout


def test_static_dispatch_guards(configs, monkeypatch):
    config, ascend = configs
    assert make_dispatcher().use_decode_dispatch
    assert not make_dispatcher(top_k=4).use_decode_dispatch
    assert not make_dispatcher(experts=128).use_decode_dispatch
    assert not make_dispatcher(local=128).use_decode_dispatch
    with monkeypatch.context() as m:
        m.setenv("VLLM_HUST_MOE_DECODE_DISPATCH", "0")
        assert not make_dispatcher().use_decode_dispatch, "VLLM_HUST_MOE_DECODE_DISPATCH=0"
    with monkeypatch.context() as m:
        m.delenv("VLLM_HUST_MOE_DECODE_DISPATCH", raising=False)
        assert not make_dispatcher().use_decode_dispatch, "VLLM_HUST_MOE_DECODE_DISPATCH unset"
    for obj, key, value in [
        (ascend.eplb_config, "dynamic_eplb", True),
        (ascend, "enable_force_eplb", True),
        (config, "lora_config", object()),
        (config.model_config.hf_text_config, "model_type", "other"),
        (config.parallel_config, "enable_expert_parallel", True),
        (config.parallel_config, "tensor_parallel_size", 1),
        (dispatcher, "HAS_TRITON", False),
        (dispatcher, "get_current_vllm_config_or_none", lambda: None),
        (dispatcher, "get_current_hardware_profile", lambda: Mock(supports=lambda cap: False)),
    ]:
        with monkeypatch.context() as m:
            m.setattr(obj, key, value)
            assert not make_dispatcher().use_decode_dispatch, key


def test_dynamic_dispatch_guards(configs, monkeypatch):
    d, data = make_dispatcher(), inputs()
    assert d._can_dispatch_single_row(data)
    for x in [
        tensor((2, 2048), torch.bfloat16),
        tensor((8, 2048), torch.bfloat16),
        tensor((1, 4096), torch.bfloat16),
        tensor((1, 2048), torch.float16),
        tensor((1, 2048), torch.bfloat16, device="cpu"),
        tensor((1, 2048), torch.bfloat16, contiguous=False),
    ]:
        assert not d._can_dispatch_single_row(replace(data, hidden_states=x))
    for ids in [
        tensor((1, 4), torch.int32),
        tensor((1, 8), torch.int64),
        tensor((1, 8), torch.int32, device="cpu"),
        tensor((1, 8), torch.int32, contiguous=False),
    ]:
        assert not d._can_dispatch_single_row(replace(data, topk_ids=ids))
    for key, value in [
        ("physical_expert_count", 256),
        ("expert_map", torch.arange(256)),
        ("log2phy", torch.arange(256)),
        ("global_redundant_expert_num", 1),
        ("pertoken_scale", torch.ones(1)),
        ("apply_router_weight_on_input", True),
    ]:
        routing = replace(data.routing, **{key: value})
        assert not d._can_dispatch_single_row(replace(data, routing=routing)), key
    assert not d._can_dispatch_single_row(replace(data, quant=MoEQuantParams(quant_type=QuantType.W8A8)))
    d.set_lora_context(object())
    assert not d._can_dispatch_single_row(data)
    d.set_lora_context(None)
    monkeypatch.setenv("VLLM_HUST_GMM_ROUTE_TRACE_DIR", "trace")
    assert not d._can_dispatch_single_row(data)


def test_sparse_and_original_outputs(configs, monkeypatch):
    d, data = make_dispatcher(), inputs()
    rows, inverse = torch.zeros(8, 2048), torch.arange(8, dtype=torch.int32)
    counts = torch.zeros(256, dtype=torch.int64)
    pairs = torch.stack((torch.arange(256), counts), dim=1)
    fast = Mock(return_value=(rows, inverse, pairs))
    original = Mock(return_value=(rows, inverse, counts, None))
    monkeypatch.setattr(dispatcher.moe_decode_dispatch, "moe_decode_dispatch", fast)
    monkeypatch.setattr(dispatcher.DeviceOperator, "npu_moe_init_routing", original)
    output = d.token_dispatch(data)
    fast.assert_called_once_with(data.hidden_states, data.topk_ids)
    original.assert_not_called()
    assert output.group_list_type == 2 and output.group_list is pairs
    assert output.combine_metadata.expanded_row_idx is inverse
    assert output.combine_metadata.topk_weights is data.topk_weights
    assert output.dynamic_scale is None
    for request in (replace(data, hidden_states=tensor((8, 2048), torch.bfloat16)), data):
        if request is data:
            d.use_decode_dispatch = False
        output = d.token_dispatch(request)
        assert output.group_list_type == 1 and output.group_list is counts
    assert original.call_count == 2
    assert fast.call_count == 1
