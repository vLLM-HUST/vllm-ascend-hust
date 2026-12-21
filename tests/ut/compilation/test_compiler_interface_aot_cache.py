#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import sys
from unittest.mock import MagicMock

import torch

_stubbed_nge = importlib.util.find_spec("npugraph_ex") is None
if _stubbed_nge:
    sys.modules["npugraph_ex"] = MagicMock()
    sys.modules["npugraph_ex._acl_concrete_graph"] = MagicMock()
    sys.modules["npugraph_ex._acl_concrete_graph.static_kernel"] = MagicMock()
try:
    from vllm_ascend.compilation.compiler_interface import (
        _disable_pytorch_aot_cache_for_custom_compiler,
        fusion_pass_compile,
    )
    from vllm_ascend.utils import COMPILATION_PASS_KEY
finally:
    if _stubbed_nge:
        del sys.modules["npugraph_ex._acl_concrete_graph.static_kernel"]
        del sys.modules["npugraph_ex._acl_concrete_graph"]
        del sys.modules["npugraph_ex"]


def test_npugraph_ex_aot_cache_settings_are_scoped():
    dynamo_config = torch._dynamo.config
    functorch_config = torch._functorch.config
    original = {
        "caching_precompile": dynamo_config.caching_precompile,
        "bundled_autograd_cache": functorch_config.bundled_autograd_cache,
        "force_autograd_cache": functorch_config.force_autograd_cache,
        "enable_autograd_cache": functorch_config.enable_autograd_cache,
    }

    with (
        dynamo_config.patch(caching_precompile=True),
        functorch_config.patch(
            bundled_autograd_cache=True,
            force_autograd_cache=True,
            enable_autograd_cache=True,
        ),
    ):
        with _disable_pytorch_aot_cache_for_custom_compiler():
            assert dynamo_config.caching_precompile is False
            assert functorch_config.bundled_autograd_cache is False
            assert functorch_config.force_autograd_cache is False
            assert functorch_config.enable_autograd_cache is False

        assert dynamo_config.caching_precompile is True
        assert functorch_config.bundled_autograd_cache is True
        assert functorch_config.force_autograd_cache is True
        assert functorch_config.enable_autograd_cache is True

    assert dynamo_config.caching_precompile == original["caching_precompile"]
    assert functorch_config.bundled_autograd_cache == original["bundled_autograd_cache"]
    assert functorch_config.force_autograd_cache == original["force_autograd_cache"]
    assert functorch_config.enable_autograd_cache == original["enable_autograd_cache"]


def test_fusion_pass_compiles_under_bundled_autograd_cache():
    graph = torch.fx.symbolic_trace(lambda x: (x.sin() + 1,))
    x = torch.randn(4)
    config = torch._functorch.config

    def run_pass(gm):
        assert config.bundled_autograd_cache is False
        return gm

    with (
        torch._dynamo.config.patch(caching_precompile=True),
        config.patch(bundled_autograd_cache=True, force_autograd_cache=True, enable_autograd_cache=True),
    ):
        compiled, handle = fusion_pass_compile(graph, [x], {COMPILATION_PASS_KEY: run_pass}, MagicMock())
        assert config.bundled_autograd_cache is True
        assert torch._dynamo.config.caching_precompile is True
        assert handle is None
        torch.testing.assert_close(compiled(x), (x.sin() + 1,))
