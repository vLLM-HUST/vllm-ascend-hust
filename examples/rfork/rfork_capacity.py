# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay a trusted native KV byte measurement on the same dedicated device."""

import hashlib
import json
import socket
from collections.abc import Callable

from vllm.logger import logger

_HEADROOM = 2 << 30
_FREE_TOLERANCE = 256 << 20


def _digest(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _snapshot(worker, deployment: str) -> dict:
    import torch
    import vllm

    config = worker.vllm_config
    model, cache, scheduler = config.model_config, config.cache_config, config.scheduler_config
    text = model.hf_text_config
    if (
        not isinstance(deployment, str)
        or len(deployment) != 64
        or any(c not in "0123456789abcdef" for c in deployment)
        or not vllm.__version__.startswith("0.23.")
        or cache.kv_cache_memory_bytes is not None
        or cache.num_gpu_blocks_override is not None
        or config.kv_transfer_config is not None
        or config.lora_config is not None
        or model.quantization is not None
        or model.dtype != torch.bfloat16
        or model.runner_type != "generate"
        or model.is_multimodal_model
        or getattr(text, "num_experts", None)
        or getattr(text, "num_local_experts", None)
        or model.is_moe
        or model.is_hybrid
        or model.is_attention_free
        or model.is_encoder_decoder
        or (getattr(text, "sliding_window", None) and getattr(text, "use_sliding_window", True))
        or getattr(worker, "_kvpp_cache_allocation_plan", None) is not None
        or getattr(cache, "kv_offloading_size", None)
    ):
        raise ValueError("unsupported capacity profile")
    device = torch.npu.current_device()
    free, total = torch.npu.mem_get_info()
    if worker.device.index != device or worker.device.type != "npu" or total != worker.init_snapshot.total_memory:
        raise ValueError("device changed")
    extra = config.load_config.model_loader_extra_config
    tags = dict(
        schema=1,
        deployment=deployment,
        host=socket.gethostname(),
        device=device,
        hardware=torch.npu.get_device_name(device),
        total=total,
        torch=str(torch.__version__),
        vllm=vllm.__version__,
        runner=type(worker.model_runner).__qualname__,
        model=model.model,
        revision=model.revision,
        identity=extra["model_url"],
        strategy=extra["model_deploy_strategy_name"],
        length=model.max_model_len,
        batch=scheduler.max_num_batched_tokens,
        sequences=scheduler.max_num_seqs,
        block=cache.block_size,
        dtype=str(cache.cache_dtype),
        prefix=cache.enable_prefix_caching,
        utilization=cache.gpu_memory_utilization,
    )
    return dict(
        fingerprint=_digest(tags),
        budget=int(worker.requested_memory),
        weights=int(worker.model_runner.model_memory_usage),
        initial=int(worker.init_snapshot.free_memory),
        free=int(free),
    )


def _validate(record: dict, now: dict, job: str) -> int:
    data = record["profile"]
    if record["sha256"] != _digest(data) or not isinstance(data["job"], str) or not data["job"] or data["job"] == job:
        raise ValueError("invalid profile provenance")
    if any(data[k] != now[k] for k in ("fingerprint", "budget", "weights")):
        raise ValueError("deployment or memory budget changed")
    for key in ("budget", "weights", "initial", "free", "bytes", "peak", "external"):
        if type(data[key]) is not int or data[key] < (0 if key in ("peak", "external") else 1):
            raise ValueError("invalid profile accounting")
    reserve = data["peak"] + data["external"]
    size = data["bytes"]
    if size + now["weights"] + reserve != now["budget"]:
        raise ValueError("native profile accounting mismatch")
    if any(now[k] < data[k] - _FREE_TOLERANCE for k in ("initial", "free")):
        raise ValueError("free memory decreased")
    if now["initial"] < now["budget"] or now["free"] < size + reserve + _HEADROOM:
        raise ValueError("insufficient free memory")
    return size


def determine(worker, job: str, options: dict, native: Callable[[], int]) -> int:
    """Invalid or stale records fall back once. Never retry a failed native profile."""
    try:
        current = _snapshot(worker, options["deployment_sha256"])
        if "profile" in options:
            size = _validate(options["profile"], current, job)
            worker.available_kv_cache_memory_bytes = size
            logger.info("RFork capacity hit bytes=%d", size)
            return size
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, RuntimeError, OSError) as exc:
        logger.warning("RFork capacity miss (%s), using native profiling", type(exc).__name__)
        return native()

    size = native()
    try:
        data = dict(
            current, job=job, bytes=int(size), peak=worker.peak_activation_memory, external=worker.non_torch_memory
        )
        record = dict(profile=data, sha256=_digest(data))
        _validate(record, current, "")
        logger.info("RFork capacity %s", json.dumps(record, separators=(",", ":")))
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        logger.warning("RFork native result cannot be reused (%s)", type(exc).__name__)
    return size
