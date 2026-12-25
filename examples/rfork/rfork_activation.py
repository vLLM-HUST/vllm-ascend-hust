# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Example Ray Jobs adapter for an instance controller on a trusted network."""

import json
import os
import time
from http.client import HTTPConnection, HTTPSConnection, IncompleteRead
from urllib.parse import urlsplit

_WAIT_SECONDS = 240
_REQUEST_SECONDS = 2.0
_POLL_SECONDS = 0.1
_MAX_STATUS_BYTES = 1024 * 1024


def _identifier(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a non-empty RFork standby identifier")
    return value


def submission_id() -> str:
    # Ray's driver config also contains runtime_env. Never log the config.
    metadata = json.loads(os.environ["RAY_JOB_CONFIG_JSON_ENV_VAR"])["metadata"]
    return _identifier(metadata["job_submission_id"])


def _read_status(url: str, timeout: float) -> dict:
    endpoint = urlsplit(url)
    if (
        endpoint.scheme not in ("http", "https")
        or not endpoint.hostname
        or endpoint.username is not None
        or endpoint.path != "/status"
        or endpoint.query
        or endpoint.fragment
    ):
        raise ValueError("Expected an absolute controller /status URL")
    connection = HTTPSConnection if endpoint.scheme == "https" else HTTPConnection
    client = connection(endpoint.hostname, endpoint.port, timeout=timeout)
    try:
        client.request("GET", endpoint.path)
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Controller status returned HTTP {response.status}")
        body = response.read(_MAX_STATUS_BYTES + 1)
        if len(body) > _MAX_STATUS_BYTES:
            raise ValueError("Oversized controller response")
        return json.loads(body)
    finally:
        client.close()


def wait_for_activation(job_id: str, *, status_url: str, owner_id: str, replica: str) -> None:
    """Allow early demand and subsequent submissions, never a different job."""
    _identifier(job_id)
    _identifier(owner_id)
    _identifier(replica)
    deadline = time.monotonic() + _WAIT_SECONDS
    cycle = None
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            state = _read_status(status_url, min(remaining, _REQUEST_SECONDS))
        except (ConnectionError, TimeoutError, IncompleteRead):
            # A status read may queue behind a reconciliation tick.
            time.sleep(_POLL_SECONDS)
            continue
        row = state["owned"][replica]
        current = row["cycle"]
        if (
            state["owner_id"] != owner_id
            or state["standby_replica"] != replica
            or state["error"] not in (None, "")
            or row["job_id"] != job_id
            or type(current) is not int
            or current < 1
            or (cycle is not None and current != cycle)
        ):
            raise RuntimeError("Controller identity or state mismatch")
        cycle = current
        if row["phase"] == "starting":
            if time.monotonic() >= deadline:
                break
            return
        if row["phase"] != "standby":
            raise RuntimeError("Controller refused RFork activation")
        time.sleep(_POLL_SECONDS)
    raise TimeoutError("Timed out waiting for RFork activation")
