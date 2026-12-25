# One-shot RFork standby with Ray Jobs

Use this example for a predicted scale-out on a dedicated Ascend worker.
It moves process startup, device setup and distributed initialization before
demand. The replica reserves **one entire NPU** while waiting. It still has to
load the model, profile KV capacity, initialize the engine and handle the
first request after activation.

[RFork](../../docs/source/user_guide/feature_guide/rfork.md) already handles
seed discovery, weight transfer, source leases, seed promotion and local
fallback. This example only pauses before the standard NPU worker loads.
There is no automatic registration, source patch or additional service.

## Run from a controller

1. Run a compatible RFork planner in a trusted test network. The included
   [planner](rfork_planner.py) is a mock for experiments. Install a matching
   YuanRong TransferEngine on both workers. Keep the checkpoint available.
2. Start A through the controller with the ordinary RFork flags. Check that A
   serves requests and is registered with the planner.
3. Configure the controller to reserve B once, omit it from routing and
   advertise the exact Ray submission ID in its existing status response.
   Put the absolute path of this directory on B's Ray Job `PYTHONPATH`.
   Run the commands below as controller-owned Ray Jobs. The controller sets
   the host and port and provides `MODEL`. Replace example names and endpoints.
   Both replicas need the same immutable weights, deployment identity and
   topology. Use an eager, single-rank dense model without speculative
   decoding on a platform whose normal worker is `NPUWorker`. Explicit
   worker selection bypasses platform auto-selection.

   ```bash
   # A
   vllm serve "$MODEL" --enforce-eager --load-format rfork \
     --model-loader-extra-config '{"model_url":"model@revision","model_deploy_strategy_name":"tp1","rfork_scheduler_url":"http://planner:18223"}'

   # B
   vllm serve "$MODEL" --enforce-eager --load-format rfork \
     --worker-cls rfork_standby.RForkStandbyWorker \
     --model-loader-extra-config '{"model_url":"model@revision","model_deploy_strategy_name":"tp1","rfork_scheduler_url":"http://planner:18223","rfork_standby":{"status_url":"http://controller:19083/status","owner_id":"example","replica":"B"}}'
   ```

4. After the worker logs `RFork standby` with event `enter`, verify A alone
   serves. Increase demand. Only the controller can change B's phase to
   `starting`. Check `resume`, `RFork weight transfer completed`,
   `source=transfer` and `loaded`. A local fallback can serve successfully
   but does not demonstrate weight reuse. Verify two seeds and zero
   outstanding leases. Admit B through normal health and routing checks,
   then compare real outputs. The loaded event alone cannot establish readiness.
5. Lower demand, stop new assignments to B, drain outstanding requests and KV
   membership, stop that exact job and verify A still answers. Remove B's
   worker override, example path and standby settings together with the
   controller reservation to return to on-demand RFork.

## Controller assumptions and failure handling

The [adapter](rfork_activation.py) reads Ray Jobs driver metadata and polls
a trusted controller's existing `GET /status`. Example response during reserve:

```json
{
  "owner_id": "example",
  "standby_replica": "B",
  "error": null,
  "owned": {"B": {"cycle": 1, "job_id": "ray-submission-id", "phase": "standby"}}
}
```

The job ID must be unique per submission. Activation requires the same owner,
designated replica, job ID and positive cycle. Early demand or a later job can
already be in `starting` at the first read. The worker only observes state.
The controller owns demand, routing, recovery and cleanup. Another control
plane can supply its own adapter in the deployment copy of this example.
No controller package is imported by the engine.

Use trusted job configuration and a restricted network. Status carries no
authentication here. Identity checks prevent stale activation but cannot
authenticate the controller. Do not expose the planner or status endpoint
publicly. Polling every 100 ms is intended for one short reservation. The
adapter retries transient connection and read timeouts within a 240 s
activation window. A late response cannot activate a worker. HTTP errors,
invalid state, missing metadata or expiry fail the job. Reconcile the failed
job and release its reservation before resubmitting with a fresh ID. Keep
the source available and size the engine startup timeout for this wait.
This example has no persistent warm pool or automatic replenishment.

## Optional startup optimizations

Both options are off by default. They apply only to the example worker on B.
Keep the standard RFork arguments and add the following fields inside
`rfork_standby` in B's existing `--model-loader-extra-config`. Copy all four
Python files (standby, activation, capacity and preheat) to the same import
directory on the worker. No engine installation step registers these files.

| Desired behavior | `preheat` | `capacity` |
| --- | --- | --- |
| Normal standby | omitted | omitted |
| Native calibration | omitted | object with `deployment_sha256` |
| Only preheat operators | `true` | omitted |
| Only reuse a measurement | omitted | object with `deployment_sha256` and `profile` |
| Both | `true` | object with `deployment_sha256` and `profile` |

### Calibrate and reuse on one dedicated NPU

Use a trusted, immutable deployment manifest. Include the actual model and
image digests, engine and example revisions, device allocation identity,
driver/runtime, effective model and scheduler configuration, and all relevant
memory settings. Keep trial IDs and the two option values out of this stable
manifest. Hash its bytes with SHA-256. Recalibrate on any deployment change.

1. Set `capacity` to an object with just `deployment_sha256` (64 lowercase
   hexadecimal digits). Activate B normally. The worker calls its parent once
   and logs `RFork capacity {"profile":...,"sha256":...}` after profiling.
   Check the final KV token count, outputs and memory headroom on this run.
2. From that successful job's trusted log, save the complete JSON after
   `RFork capacity ` as `observation.json`. Drain and release B. On the same
   dedicated device, use a new job ID and supply that record as shown below.
   The checksum detects corruption. It cannot authenticate an untrusted input.
3. Verify `RFork capacity hit bytes=` and the original KV token count. A miss
   runs native profiling once. A native error propagates. Reuse carries only
   a byte count, never KV contents, tensors, pointers or request state.

For example, use the following in the controller's existing configuration
renderer. Here `extra` is B's original model-loader configuration dictionary.

```python
import hashlib
import json
from pathlib import Path

standby = extra["rfork_standby"]
standby["capacity"] = {
    "deployment_sha256": hashlib.sha256(Path("deployment.json").read_bytes()).hexdigest(),
    "profile": json.loads(Path("observation.json").read_text()),
}
standby["preheat"] = True
```

The fast path is restricted to the tested vLLM 0.23 series, single-rank eager
BF16 dense decoders without explicit capacity overrides, sliding windows, LoRA
or KV transfer. Other versions use the parent worker, preserving newer startup
plans and budget logic. Native fixed KV bytes alone still run `profile_run`.
Here a validated hit skips that run, including its compilation side effects.
The worker checks the deployment, host and device, versions, shape and cache
settings, exact weights and budget, native memory accounting, free-memory loss
(up to 256 MiB) and at least 2 GiB extra headroom after the measured reserves.
A match cannot guarantee safety for new workloads. Validate the largest intended
batch and sequence lengths separately. Remove `capacity` to restore profiling.

### Preheat before waiting

Set `preheat` to the JSON boolean `true` only for a dense, full-head NeoX
rotary decoder supported by the native Triton kernels. Metadata alone cannot
validate custom model implementations. The example primes model architecture
and tokenizer lookup and runs synthetic penalty, slot mapping and rotary
operations with independent buffers. It checks their results before logging
`RFork preheat complete` and entering the wait. Invalid layouts or incorrect
results fail the opted-in job. Preheat adds lead time and can make demand
that arrives during preparation wait longer. No request is sent to B before
activation. Measure the first actual response independently of readiness.
Remove `preheat` to disable this path without changing capacity behavior.
