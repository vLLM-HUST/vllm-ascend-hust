# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from examples.rfork import rfork_activation as activation

from .rfork_test_support import _load_module, _stub

OPTIONS = {"owner_id": "controller", "replica": "B", "status_url": "http://controller/status"}


def status(phase, cycle=1, job="new"):
    row = {"phase": phase, "cycle": cycle, "job_id": job}
    return {"owner_id": "controller", "standby_replica": "B", "error": None, "owned": {"B": row}}


@pytest.fixture
def worker(monkeypatch):
    native = Mock()
    _stub(monkeypatch, "vllm.logger", logger=logging.getLogger("test"))
    _stub(monkeypatch, "vllm_ascend.worker.worker", NPUWorker=type("Worker", (), {"load_model": native}))
    monkeypatch.setitem(sys.modules, "rfork_activation", activation)
    module = _load_module(monkeypatch, "rfork_standby", Path(activation.__file__).with_name("rfork_standby.py"))
    monkeypatch.setenv("RAY_JOB_CONFIG_JSON_ENV_VAR", json.dumps({"metadata": {"job_submission_id": "new"}}))
    instance = module.RForkStandbyWorker()
    instance.vllm_config = SimpleNamespace(
        load_config=SimpleNamespace(load_format="rfork", model_loader_extra_config={"rfork_standby": OPTIONS}),
        parallel_config=SimpleNamespace(world_size=1, data_parallel_size=1),
        model_config=SimpleNamespace(enforce_eager=True),
        speculative_config=None,
    )
    return instance, native


@pytest.mark.parametrize("cycle", [1, 2])
def test_early_start_or_new_job(monkeypatch, worker, cycle):
    instance, native = worker
    monkeypatch.setattr(activation, "_read_status", Mock(return_value=status("starting", cycle)))
    instance.load_model()
    native.assert_called_once_with()


def test_wait_before_native_load(monkeypatch, worker):
    instance, native = worker
    states = iter([status("standby"), status("starting")])

    def observe(url, timeout):
        native.assert_not_called()
        assert url == OPTIONS["status_url"] and 0 < timeout <= 2
        return next(states)

    monkeypatch.setattr(activation, "_read_status", observe)
    instance.load_model()
    native.assert_called_once_with()


@pytest.mark.parametrize(
    "state",
    [
        status("starting", job="stale"),
        status("starting", cycle=True),
        status("starting", cycle=2),
        status("draining"),
        dict(status("starting"), standby_replica="A"),
        dict(status("starting"), owner_id="other"),
        dict(status("starting"), error="unavailable"),
        dict(status("starting"), owned={}),
    ],
)
def test_never_load_on_invalid_release(monkeypatch, worker, state):
    instance, native = worker
    monkeypatch.setattr(activation, "_read_status", Mock(side_effect=[status("standby"), state]))
    with pytest.raises((RuntimeError, KeyError)):
        instance.load_model()
    native.assert_not_called()


def test_late_response_cannot_release(monkeypatch, worker):
    instance, native = worker
    monkeypatch.setattr(activation, "time", SimpleNamespace(monotonic=Mock(side_effect=[0, 1, 240])))
    monkeypatch.setattr(activation, "_read_status", Mock(return_value=status("starting")))
    with pytest.raises(TimeoutError):
        instance.load_model()
    native.assert_not_called()


def test_missing_ray_metadata(monkeypatch, worker):
    instance, native = worker
    monkeypatch.delenv("RAY_JOB_CONFIG_JSON_ENV_VAR")
    with pytest.raises(KeyError):
        instance.load_model()
    native.assert_not_called()


def test_reject_multi_rank(worker):
    instance, native = worker
    instance.vllm_config.parallel_config.world_size = 2
    with pytest.raises(ValueError):
        instance.load_model()
    native.assert_not_called()


@pytest.mark.parametrize("code,body", [(302, b"{}"), (500, b"{}"), (200, b" " * (1024 * 1024 + 1)), (200, b"bad")])
def test_reject_bad_response(monkeypatch, code, body):
    client = Mock()
    response = client.getresponse.return_value
    response.status = code
    response.read.return_value = body
    monkeypatch.setattr(activation, "HTTPConnection", Mock(return_value=client))
    with pytest.raises((ValueError, RuntimeError)):
        activation._read_status(OPTIONS["status_url"], 1)
    client.close.assert_called_once()


def test_timeout_does_not_release(monkeypatch, worker):
    instance, native = worker
    response = Mock(side_effect=[TimeoutError(), status("starting")])
    monkeypatch.setattr(activation, "_read_status", response)
    monkeypatch.setattr(
        activation, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: native.assert_not_called())
    )
    instance.load_model()
    assert response.call_count == 2
    native.assert_called_once_with()


@pytest.mark.parametrize("warm_ops", [True, False])
@pytest.mark.parametrize("replay", [True, False])
def test_options_are_independent(monkeypatch, worker, warm_ops, replay):
    instance, load = worker
    options = dict(OPTIONS, preheat=warm_ops)
    if replay:
        options["capacity"] = {"deployment_sha256": "a" * 64}
    instance.vllm_config.load_config.model_loader_extra_config["rfork_standby"] = options
    events = []
    parent = type(instance).__base__
    monkeypatch.setattr(parent, "determine_available_memory", lambda _: 11, raising=False)
    _stub(monkeypatch, "rfork_preheat", preheat=lambda _: events.append("warmup"))
    _stub(monkeypatch, "rfork_capacity", determine=lambda w, job, cfg, native: native() + 1)

    def check_release(url, timeout):
        events.append("release")
        return status("starting")

    monkeypatch.setattr(activation, "_read_status", check_release)
    load.side_effect = lambda: events.append("load")
    instance.load_model()
    assert events == (["warmup"] if warm_ops else []) + ["release", "load"]
    assert instance.determine_available_memory() == (12 if replay else 11)
    assert options["preheat"] is warm_ops
    assert ("capacity" in options) is replay


def test_bad_preheat_never_releases_model(monkeypatch, worker):
    instance, load = worker
    instance.vllm_config.load_config.model_loader_extra_config["rfork_standby"] = dict(OPTIONS, preheat=True)
    _stub(monkeypatch, "rfork_preheat", preheat=Mock(side_effect=ValueError("unsupported")))
    with pytest.raises(ValueError, match="unsupported"):
        instance.load_model()
    load.assert_not_called()
