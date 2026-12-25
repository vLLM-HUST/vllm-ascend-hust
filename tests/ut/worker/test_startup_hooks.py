# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest

from vllm_ascend.worker import startup_hooks as hooks


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setattr(hooks, "_hooks", {})


def test_composition():
    events = []

    @hooks.with_model_hooks
    def load(worker):
        events.append("native")
        return 1

    assert load(None) == 1

    def register(name, priority=0):
        hooks.register_startup_hook(
            name,
            priority=priority,
            before_load=lambda w: events.append(name),
            after_load=lambda w: events.append("/" + name),
        )

    register("b")
    register("a")
    register("c", -1)
    with pytest.raises(ValueError, match="Conflicting"):
        register("b")
    assert load(None) == 1
    assert events == ["native", "c", "a", "b", "native", "/b", "/a", "/c"]


def test_rejected_activation_never_loads():
    def reject(worker):
        raise RuntimeError("rejected")

    hooks.register_startup_hook("guard", before_load=reject)
    hooks.register_startup_hook("guard", before_load=reject)
    with pytest.raises(RuntimeError, match="rejected"):
        hooks.with_model_hooks(lambda w: pytest.fail("loaded"))(None)


@pytest.mark.parametrize("proposal", [True, -1, 0, 101, 1.5])
def test_invalid_capacity(proposal):
    worker = SimpleNamespace(cache_config=SimpleNamespace(kv_cache_memory_bytes=None), requested_memory=100)
    hooks.register_startup_hook("bad", capacity=lambda w: proposal)
    with pytest.raises(ValueError, match="Invalid"):
        hooks.with_capacity_hooks(lambda w: 1)(worker)


def test_capacity():
    worker = SimpleNamespace(cache_config=SimpleNamespace(kv_cache_memory_bytes=None), requested_memory=100)
    events: list[str | int] = []

    @hooks.with_capacity_hooks
    def determine(w):
        events.append("native")
        return 42

    hooks.register_startup_hook(
        "policy", capacity=lambda w: w.proposal, after_profile=lambda w, size: events.append(size)
    )
    with pytest.raises(ValueError, match="Multiple"):
        hooks.register_startup_hook("second", capacity=lambda w: None)
    worker.proposal = None
    assert determine(worker) == 42
    worker.proposal = 40
    assert determine(worker) == worker.available_kv_cache_memory_bytes == 40
    worker.cache_config.kv_cache_memory_bytes = 42
    assert determine(worker) == 42
    assert events == ["native", 42, "native"]


def test_falsy_callable_cannot_replace_provider():
    class Provider:
        def __bool__(self):
            return False

        def __call__(self, worker):
            return 21

    hooks.register_startup_hook("owner", capacity=lambda w: 31)
    with pytest.raises(ValueError, match="Multiple"):
        hooks.register_startup_hook("other", priority=-100, capacity=Provider())
