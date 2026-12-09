"""Compare wide and capped singleton graph replay on the original LongBench test splits."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, median, quantiles
from time import perf_counter
from zipfile import ZipFile

import torch
from qasper_shared_kv_cache_ab import WIDE_TOKEN_COUNTS, make_policies, prewarm, summarize

DATASETS = {"narrativeqa": 200, "multifieldqa_en": 150, "gov_report": 200}
MAX_CONTEXT = 32768
ARMS = ("wide", "singleton")


def load_prompts(archive, templates, tokenizer, generation_tokens):
    suites = {}
    max_prompt_tokens = MAX_CONTEXT - generation_tokens
    with ZipFile(archive) as data:
        for name, expected in DATASETS.items():
            rows = [json.loads(line) for line in data.open(f"data/{name}.jsonl")]
            if len(rows) != expected or len({row["_id"] for row in rows}) != expected:
                raise ValueError(f"{name} must contain {expected} unique test examples")
            prompt_start, prompt_end = templates[name].split("{context}", 1)
            suite = []
            for row in rows:
                prefix_text = prompt_start + row["context"]
                prefix = tokenizer.encode(prefix_text, add_special_tokens=False)
                prompt = tokenizer.encode(prefix_text + prompt_end.format(**row), add_special_tokens=False)
                # Keep the full original prompt encoding and preload only the stable document prefix.
                prefix_count = next((i for i, (a, b) in enumerate(zip(prefix, prompt)) if a != b), len(prefix))
                truncated = len(prompt) > max_prompt_tokens
                if truncated:
                    suffix = prompt[prefix_count:]
                    keep = max_prompt_tokens - len(suffix)
                    head = keep // 2
                    prefix = prompt[:head] + prompt[prefix_count - (keep - head) : prefix_count]
                    prompt = prefix + suffix
                    prefix_count = len(prefix)
                suite.append(
                    {
                        "id": row["_id"],
                        "prefix": prompt[:prefix_count],
                        "prompt": prompt,
                        "answers": row["answers"],
                        "truncated": truncated,
                    }
                )
            suites[name] = suite
    return suites


def compare(rows, setup, metric_name):
    arms = {arm: {row["paper"]: row for row in rows if row["arm"] == arm} for arm in ARMS}
    if arms["wide"].keys() != arms["singleton"].keys():
        raise RuntimeError("unpaired document")
    metrics = summarize(rows)
    pairs = [(left, arms["singleton"][key]) for key, left in arms["wide"].items()]
    quality = {arm: mean(row["score"] for row in arm_rows.values()) for arm, arm_rows in arms.items()}
    first_differences = []
    for left, right in pairs:
        a, b = left["requests"][0], right["requests"][0]
        if a["cached"] != b["cached"]:
            raise RuntimeError(f"prefix-cache counts differ for {left['paper']}")
        difference = next((i for i, (x, y) in enumerate(zip(a["output"], b["output"], strict=True), 1) if x != y), None)
        if difference is not None:
            first_differences.append(
                {
                    "id": left["paper"],
                    "first_token_difference": difference,
                    "wide_score": left["score"],
                    "singleton_score": right["score"],
                    "prompt_tokens": right["prompt_tokens"],
                }
            )
    cohorts = {}
    for label, eligible in (("singleton_replayed", True), ("native_fallback", False)):
        group = [(a, b) for a, b in pairs if bool(b["candidate"]["singleton_replays"]) == eligible]
        if group:
            cohorts[label] = {
                "documents": len(group),
                "mean_ms": dict(zip(ARMS, (1000 * mean(row["elapsed_s"] for row in arm) for arm in zip(*group)))),
                "p95_ms": dict(
                    zip(
                        ARMS,
                        (
                            1000 * quantiles([row["elapsed_s"] for row in arm], n=20, method="inclusive")[18]
                            for arm in zip(*group)
                        ),
                    )
                )
                if len(group) > 1
                else {},
            }
    with_setup = {arm: metrics[arm]["seconds_with_prefix_preload"] + setup[arm]["seconds"] for arm in ARMS}
    return {
        "documents": len(pairs),
        "truncated_documents": sum(left["truncated"] for left, _ in pairs),
        "median_prompt_tokens": median(left["prompt_tokens"] for left, _ in pairs),
        "metrics": metrics,
        "cohorts": cohorts,
        "quality_metric": metric_name,
        "quality": quality,
        "token_difference_requests": len(first_differences),
        "quality_improved_requests": sum(b["score"] > a["score"] for a, b in pairs),
        "quality_regressed_requests": sum(b["score"] < a["score"] for a, b in pairs),
        "first_differences": first_differences,
        "throughput_ratio_including_prefix_preload": (
            metrics["wide"]["seconds_with_prefix_preload"] / metrics["singleton"]["seconds_with_prefix_preload"]
        ),
        "throughput_ratio_including_prefix_and_full_graph_setup": with_setup["wide"] / with_setup["singleton"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("templates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--generation-tokens", type=int, default=32)
    args = parser.parse_args()
    if not 2 <= args.generation_tokens <= 512:
        parser.error("generation token count must be between 2 and 512")
    from metrics import qa_f1_score, rouge_score
    from transformers import AutoTokenizer, GenerationConfig
    from vllm import LLM, SamplingParams

    model = "/models/Qwen3-0.6B"
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    eos = GenerationConfig.from_pretrained(model, local_files_only=True).eos_token_id
    stop_tokens = set(eos if isinstance(eos, list) else [eos])
    suites = load_prompts(
        args.archive, json.loads(args.templates.read_text(encoding="utf-8")), tokenizer, args.generation_tokens
    )
    llm = LLM(
        model=model,
        dtype="bfloat16",
        skip_tokenizer_init=True,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": list(range(1, 17))},
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_model_len=MAX_CONTEXT,
        max_num_batched_tokens=4096,
        max_num_seqs=16,
        disable_log_stats=True,
        kv_cache_memory_bytes=6 * 1024**3,
    )
    runner = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
    warm = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, detokenize=False)
    params = SamplingParams(temperature=0, max_tokens=args.generation_tokens, ignore_eos=True, detokenize=False)
    policies = make_policies(runner, ARMS)
    setup = {
        arm: prewarm(
            llm, warm, torch.npu.memory_reserved(), *policies[arm], WIDE_TOKEN_COUNTS, singleton=arm == "singleton"
        )
        for arm in ARMS
    }
    report = {
        "model": "Qwen3-0.6B BF16",
        "generation_tokens": args.generation_tokens,
        "archive_sha256": sha256(args.archive.read_bytes()).hexdigest(),
        "graph_setup": setup,
        "datasets": {},
    }
    with args.output.open("w", encoding="utf-8") as file:
        for dataset_index, (name, suite) in enumerate(suites.items()):
            print(f"begin {name} {len(suite)}", flush=True)
            rows = []
            metric = rouge_score if name == "gov_report" else qa_f1_score
            for i, doc in enumerate(suite):
                order = ARMS if (i + dataset_index) % 2 == 0 else ARMS[::-1]
                for arm in order:
                    control, counters = policies[arm]
                    control.activate(True)
                    try:
                        if not llm.reset_prefix_cache():
                            raise RuntimeError("could not reset prefix cache between A/B arms")
                        start = perf_counter()
                        llm.generate([{"prompt_token_ids": doc["prefix"]}], warm, use_tqdm=False)
                        warmup = perf_counter() - start
                        before = dict(counters)
                        start = perf_counter()
                        (response,) = llm.generate([{"prompt_token_ids": doc["prompt"]}], params, use_tqdm=False)
                        elapsed = perf_counter() - start
                    finally:
                        control.activate(False)
                    output = list(response.outputs[0].token_ids)
                    end = next((j for j, token in enumerate(output) if token in stop_tokens), len(output))
                    prediction = tokenizer.decode(output[:end], skip_special_tokens=True)
                    score = max(metric(prediction, answer) for answer in doc["answers"])
                    row = {
                        "arm": arm,
                        "paper": doc["id"],
                        "dataset": name,
                        "score": score,
                        "elapsed_s": elapsed,
                        "warmup_s": warmup,
                        "truncated": doc["truncated"],
                        "prompt_tokens": len(doc["prompt"]),
                        "candidate": {key: count - before[key] for key, count in counters.items()},
                        "requests": [{"id": doc["id"], "cached": response.num_cached_tokens, "output": output}],
                    }
                    rows.append(row)
                    print(json.dumps(row), file=file, flush=True)
            summary = compare(rows, setup, "ROUGE-L" if name == "gov_report" else "QA F1")
            report["datasets"][name] = summary
            args.output.with_suffix(".summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"complete {name}", flush=True)


if __name__ == "__main__":
    main()
