"""Same-engine paired replay benchmark for shared-prefix graph-cache policies."""

import argparse
import json
from pathlib import Path
from statistics import quantiles
from time import perf_counter

import torch
from shared_kv_step_graph import install_step_graph

TOKEN_COUNTS = (8192, 16384)
WIDE_TOKEN_COUNTS = (4096, *TOKEN_COUNTS)
# Keep long-context singleton decode on the native path. The 16K masked
# bucket regressed QASPER Answer F1 in the full paired run.
SINGLETON_CAPACITIES = (4096, 8192)
PREWARM_BATCHES = range(2, 9)


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def sample_papers(papers, baseline_path, previous_path):
    baseline = {r["paper"]: r for r in read_rows(baseline_path)}
    previous = {r["paper"]: r for r in read_rows(previous_path)}
    cohorts = [
        [id_ for id_, row in previous.items() if row["candidate"]["captures"]],
        [
            id_
            for id_, row in previous.items()
            if row["candidate"]["model_replays"] and not row["candidate"]["captures"]
        ],
    ]
    misses = [id_ for id_, row in previous.items() if not row["candidate"]["model_replays"]]
    tail = sorted(misses, key=lambda id_: previous[id_]["elapsed_s"] - baseline[id_]["elapsed_s"], reverse=True)[:8]
    small_long = [
        p["id"]
        for p in papers
        if p["id"] in previous
        and p["id"] not in tail
        and p["id"] in misses
        and 2 <= len(p["questions"]) <= 3
        and len(p["prefix"]) >= 4096
    ]
    stride = lambda group, n: group[:: max(1, len(group) // n)][:n]
    selected = set(tail + stride(small_long, 8))
    for cohort in cohorts:
        selected.update(stride(cohort, 4))
    other = [id_ for id_ in misses if id_ not in selected]
    selected.update(stride(other, 4))
    return [paper for paper in papers if paper["id"] in selected]


def sample_remaining_tail(papers, reference):
    old = {r["paper"]: r for r in read_rows(reference)}
    short = [
        p["id"]
        for p in papers
        if 2048 <= len(p["prefix"]) < 4096
        and 2 <= len(p["questions"]) <= max(PREWARM_BATCHES)
        and not old[p["id"]]["candidate"]["model_replays"]
    ]
    tail = sorted(short, key=lambda id_: old[id_]["elapsed_s"], reverse=True)[:8]
    representative = [id_ for id_ in short if id_ not in tail]
    mix = [p["id"] for p in papers if p["id"] not in short]
    selected = set(tail + representative[:: max(1, len(representative) // 8)][:8] + mix[:: max(1, len(mix) // 12)][:12])
    return [paper for paper in papers if paper["id"] in selected]


def sample_single_tail(papers):
    singles = {p["id"] for p in papers if len(p["questions"]) == 1}
    multi = [p["id"] for p in papers if len(p["questions"]) > 1]
    selected = singles | set(multi[:: max(1, len(multi) // 12)][:12])
    return [paper for paper in papers if paper["id"] in selected]


def make_policies(runner, arms):
    policies = {}
    configs = {
        "previous": (4096, 4, 1024, 8, ()),
        "bucketed": (4096, 4, 8192, 16, ()),
        "prewarmed": (4096, 2, 8192, len(TOKEN_COUNTS) * len(PREWARM_BATCHES), TOKEN_COUNTS),
        "wide": (2048, 2, 8192, len(WIDE_TOKEN_COUNTS) * len(PREWARM_BATCHES), WIDE_TOKEN_COUNTS),
        "singleton": (
            2048,
            2,
            8192,
            len(WIDE_TOKEN_COUNTS) * len(PREWARM_BATCHES) + len(SINGLETON_CAPACITIES),
            WIDE_TOKEN_COUNTS,
        ),
    }
    for name in arms:
        if name not in configs:
            continue
        minimum, batch, bucket, limit, capacities = configs[name]
        counters = dict.fromkeys(
            (
                "captures",
                "layer_calls",
                "layer_queries",
                "model_replays",
                "verified_replays",
                "capture_ms",
                "refresh_ms",
                "replay_submit_ms",
            ),
            0,
        )
        control = install_step_graph(
            runner,
            minimum,
            batch,
            counters,
            prefix_bucket_tokens=bucket,
            graph_limit=limit,
            prefix_capacities=capacities,
            singleton_capacities=SINGLETON_CAPACITIES if name == "singleton" else (),
        )
        control.activate(False)
        policies[name] = (control, counters)
    return policies


def prewarm(llm, params, old_step, control, counters, token_counts, *, singleton=False):
    control.activate(True)
    start = perf_counter()
    shared = [1700 + i % 97 for i in range(max(token_counts))]
    llm.generate([{"prompt_token_ids": shared}], params, use_tqdm=False)
    warm_decode = type(params)(temperature=0, max_tokens=2, ignore_eos=True, detokenize=False)
    for p in token_counts:
        for batch in PREWARM_BATCHES:
            batch_prefix = shared[:p]
            queries = [{"prompt_token_ids": batch_prefix + [9000 + batch * 17 + lane]} for lane in range(batch)]
            before = counters["captures"]
            llm.generate(queries, warm_decode, use_tqdm=False)
            if counters["captures"] - before != 1:
                raise RuntimeError(f"expected one warmed graph for batch={batch}, prefix={p}")
    if singleton:
        long_prompt = [1800 + i % 109 for i in range(max(SINGLETON_CAPACITIES) - 3)]
        for capacity in reversed(SINGLETON_CAPACITIES):
            before = counters["captures"]
            llm.generate([{"prompt_token_ids": long_prompt[: capacity - 3]}], warm_decode, use_tqdm=False)
            if counters["captures"] - before != 1:
                raise RuntimeError(f"expected one warmed singleton graph for capacity={capacity}")
    control.allow_capture(False)
    control.activate(False)
    if not llm.reset_prefix_cache():
        raise RuntimeError("prefix cache reset failed after prewarm")
    return {
        "seconds": perf_counter() - start,
        "captures": counters["captures"],
        "capture_ms": counters["capture_ms"],
        "reserved_delta_bytes": torch.npu.memory_reserved() - old_step,
    }


def summarize(rows):
    summary = {}
    for name in {row["arm"] for row in rows}:
        arm = [row for row in rows if row["arm"] == name]
        eligible = [row for row in arm if row["candidate"].get("model_replays")]
        times = [row["elapsed_s"] for row in arm]
        total = sum(times)
        warmup_total = sum(row["warmup_s"] for row in arm)
        tokens = sum(len(req["output"]) for row in arm for req in row["requests"])
        summary[name] = {
            "cases": len(arm),
            "requests": sum(len(row["requests"]) for row in arm),
            "tokens": tokens,
            "seconds": total,
            "seconds_with_prefix_preload": total + warmup_total,
            "p95_ms": quantiles(times, n=20, method="inclusive")[18] * 1000,
            "tok_per_s": tokens / total,
            "eligible_papers": len(eligible),
            "eligible_requests": sum(len(row["requests"]) for row in eligible),
            "captures": sum(row["candidate"].get("captures", 0) for row in arm),
            "evictions": sum(row["candidate"].get("graph_evictions", 0) for row in arm),
            "uncached_fallbacks": sum(row["candidate"].get("uncached_fallbacks", 0) for row in arm),
            "singleton_replays": sum(row["candidate"].get("singleton_replays", 0) for row in arm),
        }
    for metrics in summary.values():
        for arm in ("native", "previous", "prewarmed", "wide"):
            if arm in summary:
                metrics[f"relative_throughput_vs_{arm}"] = metrics["tok_per_s"] / summary[arm]["tok_per_s"]
                metrics[f"relative_p95_vs_{arm}"] = metrics["p95_ms"] / summary[arm]["p95_ms"]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("previous_native", type=Path)
    parser.add_argument("previous_step", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--winner", choices=("bucketed", "prewarmed", "wide", "singleton"))
    sample_source = parser.add_mutually_exclusive_group()
    sample_source.add_argument(
        "--extend-tail", type=Path, help="Sample remaining short-prefix tails from a prior full prewarmed run"
    )
    sample_source.add_argument("--single-tail", action="store_true", help="Include every singleton in the small A/B")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.full != bool(args.winner) or args.repeats < 1:
        parser.error("Specify a winning policy for a single full run, or repeat the small paired test")
    expected_tail_winner = "singleton" if args.single_tail else "wide" if args.extend_tail else None
    if args.full and (expected_tail_winner is not None or args.winner in ("wide", "singleton")):
        if args.winner != expected_tail_winner:
            parser.error("Specify the matching tail sample source and winning policy")

    from vllm import LLM, SamplingParams

    papers = read_rows(args.prompts)
    if not args.full:
        if args.single_tail:
            papers = sample_single_tail(papers)
        elif args.extend_tail:
            papers = sample_remaining_tail(papers, args.extend_tail)
        else:
            papers = sample_papers(papers, args.previous_native, args.previous_step)
    start = perf_counter()
    llm = LLM(
        model="/models/Qwen3-0.6B",
        dtype="bfloat16",
        skip_tokenizer_init=True,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": list(range(1, 17))},
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_model_len=32768,
        max_num_batched_tokens=4096,
        max_num_seqs=16,
        disable_log_stats=True,
        kv_cache_memory_bytes=6 * 1024**3,
    )
    startup_s = perf_counter() - start
    runner = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
    warm_params = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, detokenize=False)
    params = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True, detokenize=False)
    if args.single_tail:
        arms = ("wide", "singleton")
    elif args.extend_tail:
        arms = ("prewarmed", "wide")
    elif args.full:
        arms = ("native", "previous", args.winner)
    else:
        arms = ("native", "previous", "bucketed", "prewarmed")
    policies = make_policies(runner, arms)
    startup_prewarm = {
        arm: prewarm(llm, warm_params, torch.npu.memory_reserved(), *policies[arm], caps, singleton=arm == "singleton")
        for arm, caps in (("prewarmed", TOKEN_COUNTS), ("wide", WIDE_TOKEN_COUNTS), ("singleton", WIDE_TOKEN_COUNTS))
        if arm in arms
    }

    rows = []
    with args.output.open("w", encoding="utf-8") as file:
        for repeat in range(1 if args.full else args.repeats):
            for i, paper in enumerate(papers):
                start_arm = (i + repeat) % len(arms)
                order = arms[start_arm:] + arms[:start_arm]
                if (i // len(arms) + repeat) % 2:
                    order = order[::-1]
                for arm in order:
                    control, counters = policies.get(arm, (None, {}))
                    if control:
                        control.activate(True)
                    try:
                        if not llm.reset_prefix_cache():
                            raise RuntimeError("could not reset prefix cache between A/B arms")
                        prefix = paper["prefix"]
                        inputs = [{"prompt_token_ids": prefix + question["suffix"]} for question in paper["questions"]]
                        start = perf_counter()
                        llm.generate([{"prompt_token_ids": prefix}], warm_params, use_tqdm=False)
                        warmup_s = perf_counter() - start
                        before = dict(counters)
                        start = perf_counter()
                        results = llm.generate(inputs, params, use_tqdm=False)
                        elapsed_s = perf_counter() - start
                    finally:
                        if control:
                            control.activate(False)
                    row = {
                        "arm": arm,
                        "paper": paper["id"],
                        "repeat": repeat,
                        "prefix_tokens": len(prefix),
                        "elapsed_s": elapsed_s,
                        "warmup_s": warmup_s,
                        "candidate": {key: value - before[key] for key, value in counters.items()},
                        "requests": [
                            {"id": q["id"], "cached": r.num_cached_tokens, "output": list(r.outputs[0].token_ids)}
                            for q, r in zip(paper["questions"], results, strict=True)
                        ],
                    }
                    rows.append(row)
                    print(json.dumps(row), file=file, flush=True)
    summary = summarize(rows)
    qualified = []
    paired_mismatches = 0
    if args.single_tail:
        wide_rows = {(r["paper"], r["repeat"]): r for r in rows if r["arm"] == "wide"}
        paired_mismatches = sum(
            a["output"] != b["output"]
            for row in rows
            if row["arm"] == "singleton"
            for a, b in zip(wide_rows[row["paper"], row["repeat"]]["requests"], row["requests"], strict=True)
        )
    if not args.full:
        if args.single_tail:
            reference, candidates = "wide", ("singleton",)
        elif args.extend_tail:
            reference, candidates = "prewarmed", ("wide",)
        else:
            reference, candidates = "previous", ("bucketed", "prewarmed")
        for name in candidates:
            per_repeat = [summarize([row for row in rows if row["repeat"] == i])[name] for i in range(args.repeats)]
            summary[name]["per_repeat"] = per_repeat
            throughput_key = f"relative_throughput_vs_{reference}"
            p95_key = f"relative_p95_vs_{reference}"
            throughput_ratio = summary[name][throughput_key]
            p95_ratio = summary[name][p95_key]
            improves_throughput = (
                throughput_ratio >= 1.05 and p95_ratio <= 1 and sum(r[throughput_key] >= 1.05 for r in per_repeat) >= 2
            )
            improves_tail = (
                p95_ratio <= 0.95 and throughput_ratio >= 1 and sum(r[p95_key] <= 0.95 for r in per_repeat) >= 2
            )
            if improves_tail if args.single_tail else improves_throughput or improves_tail:
                qualified.append(name)
    winner = max(qualified, key=lambda name: summary[name]["tok_per_s"], default=None)
    report = {
        "papers": len(papers),
        "startup_s": startup_s,
        "extra_prewarm": startup_prewarm,
        "summary": summary,
        "winner": args.winner or winner,
    }
    if args.single_tail:
        report["token_mismatch_pairs"] = paired_mismatches
    args.output.with_suffix(".summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                **report,
                "summary": {
                    name: {k: v for k, v in metrics.items() if k != "per_repeat"} for name, metrics in summary.items()
                },
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
