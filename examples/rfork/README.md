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
