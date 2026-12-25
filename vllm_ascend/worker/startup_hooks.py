# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Process-local startup callbacks for trusted general plugins.

Register during general plugin initialization. The worker owns loading and
profiling. Callbacks run synchronously and errors abort startup.
"""

from collections.abc import Callable
from functools import wraps
from typing import Any, NamedTuple


class _Hooks(NamedTuple):
    priority: int
    before_load: Callable[[Any], None] | None
    after_load: Callable[[Any], None] | None
    capacity: Callable[[Any], int | None] | None
    after_profile: Callable[[Any, int], None] | None


_hooks: dict[str, _Hooks] = {}


def register_startup_hook(
    name: str,
    *,
    priority: int = 0,
    before_load: Callable[[Any], None] | None = None,
    after_load: Callable[[Any], None] | None = None,
    capacity: Callable[[Any], int | None] | None = None,
    after_profile: Callable[[Any, int], None] | None = None,
) -> None:
    """Lower priority runs first, ties use plugin name. One capacity provider."""
    hook = _Hooks(priority, before_load, after_load, capacity, after_profile)
    if name in _hooks:
        if _hooks[name] != hook:
            raise ValueError(f"Conflicting startup plugin: {name}")
        return
    if capacity is not None and any(h.capacity is not None for h in _hooks.values()):
        raise ValueError("Multiple KV capacity providers")
    _hooks[name] = hook


def _ordered() -> list[_Hooks]:
    return [_hooks[k] for k in sorted(_hooks, key=lambda k: (_hooks[k].priority, k))]


def with_model_hooks(native):
    @wraps(native)
    def load(worker, *args, **kwargs):
        hooks = _ordered()
        for hook in hooks:
            if hook.before_load is not None:
                hook.before_load(worker)
        result = native(worker, *args, **kwargs)
        for hook in reversed(hooks):
            if hook.after_load is not None:
                hook.after_load(worker)
        return result

    return load


def with_capacity_hooks(native):
    @wraps(native)
    def determine(worker):
        hooks = _ordered()
        if not hooks or worker.cache_config.kv_cache_memory_bytes is not None:
            return native(worker)
        for hook in hooks:
            if hook.capacity is not None:
                size = hook.capacity(worker)
                if size is not None:
                    if type(size) is not int or not 0 < size <= worker.requested_memory:
                        raise ValueError("Invalid KV capacity proposal")
                    worker.available_kv_cache_memory_bytes = size
                    return size
        result = native(worker)
        for hook in hooks:
            if hook.after_profile is not None:
                hook.after_profile(worker, result)
        return result

    return determine
