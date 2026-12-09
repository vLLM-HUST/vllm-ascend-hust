# Experimental shared-KV replay on Ascend 910B2

This offline example evaluates masked attention for Qwen3 GQA decode when requests share a cached prefix. It also compares a singleton replay path with the shared-prefix-only policy. Run it in a dedicated vLLM worker process because the example temporarily rebinds the worker methods and attention implementation.

## Validated runtime

- Ascend 910B2, CANN 9.1, torch-npu 2.10.0.post4
- vLLM commit `0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665`
- vLLM Ascend commit `5cb98caaadeff42b5b62b996e34bb2aaa29d20fd`
- Qwen3-0.6B BF16 at `/models/Qwen3-0.6B`, single rank, 128-token KV pages

The example is opt-in. Its runner hooks depend on the pinned runtime. In particular, the scheduler on that runtime supplies the common-prefix page count for grouped decode.

## Verification

From this directory, set `ASCEND_RT_VISIBLE_DEVICES` to the intended card and run:

```sh
python3 verify_shared_kv_replay.py
python3 shared_prefix_910b2.py --batches 4 8 --prefixes 4096 16384 --iterations 25 --repeats 5
python3 masked_shared_prefix_910b2.py --iterations 30
```

The replay checks change the physical page table and sequence lengths while keeping the captured graph. The two microbenchmarks compare attention outputs against the paged FIA path. [Operator and replay results](results/operator-validation.json)

For an engine-level replay, set `VLLM_ENABLE_V1_MULTIPROCESSING=0`. The QASPER script takes the original test archive, the prepared prompts and, for historical comparisons, the baseline replay files. For the singleton comparison, the last two historical input arguments are unused and can point to the prepared prompts.

```sh
python3 prepare_qasper_replay.py qasper-test-and-evaluator-v0.3.tgz /models/Qwen3-0.6B prompts.jsonl
python3 qasper_shared_kv_cache_ab.py prompts.jsonl prompts.jsonl prompts.jsonl small.jsonl --single-tail
python3 qasper_shared_kv_cache_ab.py prompts.jsonl prompts.jsonl prompts.jsonl full.jsonl \
    --single-tail --full --winner singleton
```

Split the resulting rows by `arm` before running `score_qasper_replay.py`. The LongBench script takes the original LongBench archive and prompt templates. Place the official LongBench `metrics.py` on the Python import path with its dependencies installed.

```sh
python3 longbench_shared_kv_ab.py data.zip dataset2prompt.json longbench.jsonl
```

The capped singleton comparison reduced QASPER batch P95 from 362.6 to 351.1 ms and improved generation throughput by 4.5% with equal Answer F1. These replays use a fixed 32-token generation budget. On LongBench, MultiFieldQA-en throughput increased by 31.9%, while Answer F1 decreased by 0.28 percentage points. [QASPER results](results/qasper-singleton.json) · [LongBench results](results/longbench.json)
