# CANN 9.2 A2 validation and handoff

21 December 2026 · vLLM-HUST/vllm-ascend-hust · Ascend 910B2, ARM64

**Hold both merges to main.** Neither final revision has a complete A2 result. The temporary runners were retired at the end of the session and both E2E runs were cancelled to release capacity. There is no scheduled retry.

| PR | Head | E2E result |
| --- | --- | --- |
| [#79](https://github.com/vLLM-HUST/vllm-ascend-hust/pull/79) | `11ebbe6374de542756d1764ffa64f70eb7e4ecae` | [Run 50792195867](https://github.com/vLLM-HUST/vllm-ascend-hust/actions/runs/50792195867) · 6 successful jobs, 4 skipped, 24 cancelled |
| [#91](https://github.com/vLLM-HUST/vllm-ascend-hust/pull/91) | `9b9cbccac855edb0a43fd3b1a9776bcada3a50f1` | [Run 50792215558](https://github.com/vLLM-HUST/vllm-ascend-hust/actions/runs/50792215558) · 6 successful jobs, 4 skipped, 22 cancelled, 2 interrupted during installation |

Pre-commit including mypy and both CPU variants (v0.31.0 and c4df37df) passed on both heads. Their 4,573 non-directory entries differ in the sampler and its unit tests. The base was `c21c18abf8e7408e76f917554c0f61443e054e5e`. Device jobs used vLLM `c4df37dfcc7f72ca41cd43801a468526ecf99a2b`, CANN 9.2.0, PyTorch 2.13.0+cpu and torch-npu 2.13 RC. The ARM64 image digest was `sha256:ebcbad7774adca8ae9fe1a1daf738f369e9ee6fc51cd456820991551ea5333c7`.

## Changes already published

- #98, #101 and #102 landed in #97. #97, #103 and #99 landed in #79. #100 and #104 landed in #91. #105 and #106 fixed the ACL import type annotations on the respective branches without changing the Python AST.
- #97 corrected the CPU offload budget and waits for file writes before testing restore. The original combined run had one failure. Separate CPU and file-path checks succeeded after the correction, including 9,984 file-backed prefix tokens. Fourteen offload unit tests passed.
- #98 uses pitched H2D for eligible layouts. Seed 7991 yielded 957 eligible layouts and 243 fallbacks. The gap-inclusive 130 MiB byte check passed. See the timing protocol below.
- #99 defers communication imports to resolve a LoRA import cycle. The two upstream files had 28 passes and 35 skips independently. The Ascend LoRA unit suite had 31 passes. A previous main-target selection gate failed. The two-file fix went through #79.
- #100 preserves p=1 rows in mixed top-k/top-p batches. On 128 reference batches, mismatches fell from 8 to 0. Seven unit tests and two device sampling cases passed. A resource cleanup warning was observed.
- #101 added checksum verification for cached and direct FLA wheels. Eight path checks covered both workflows. #102 excludes intermediate language-adapter training checkpoints. The selected adapter payload dropped from 2,367,867,537 to 73,930,721 bytes.
- #103 scopes the AOTAutograd cache guard to the custom compiler, retaining graph capture. Two compiler unit tests passed. The earlier [DSpark failure](https://github.com/vLLM-HUST/vllm-ascend-hust/actions/runs/50737282221/job/156576810113) and [embedding failure](https://github.com/vLLM-HUST/vllm-ascend-hust/actions/runs/50737282221/job/156576810230) both reported an expected OutputCode and a returned GraphModule. The stalled DSpark worker was stopped after its failure.

## What actually ran

| Independent validation | Passed | Skipped | Scope |
| --- | ---: | ---: | --- |
| [Part 1](part1-retest.json) | 87 | 9 | 11 files, earlier #79 plus #103, first four also with #102. MiniCPM resumed after a timeout. |
| [Part 2](part2-retest.json) | 109 | 57 | 11 files, separate #79 checkout with #103. Pooling skipped 4 and the A5 layout suite skipped 53. Includes W8A8 and EC offload. |
| [Earlier sample](selected-summary.json) | 230 | 59 | 14 files from the #91 integration tree, overlaps other batches. |

The first two parts account for 196 passes and 66 skips across 22 files, with zero failures in their final individual retests. The #91 collection of 650 cases and the separate MSA check (3 passed, 4 skipped) do not increase that count. These were independent batches on earlier snapshots. The [selection manifest](groups91.json) covers 75 files in seven single-card groups. Upstream adds two files.

[Upstream](https://github.com/vLLM-HUST/vllm-ascend-hust/actions/runs/50792215558/job/156762006510) and [part 7](https://github.com/vLLM-HUST/vllm-ascend-hust/actions/runs/50792215558/job/156762006754) on #91 reached vLLM installation when the listeners were stopped on request. GitHub reports failure for both. Neither got to pytest. The other 42 device jobs were queued when shutdown began. See [device job links](device-jobs.json). No device job remains active for these runs.

## Copy timing

Run [dma-verify.py](dma-verify.py) and [compare_dma.py](compare_dma.py) from the checkout root with the matching native extension installed and a single assigned device mapped to logical 0. Use pinned host buffers, 256 KiB rows and 512 KiB destination stride. Warm each path once, alternate ordering over ten pairs per layout, synchronize the stream and compare destination bytes including gaps. Timings include segmentation and exclude descriptor construction and prefill. [Raw pairs](bench.json) list baseline first.

| Rows × groups | MiB | Batch median ms | Pitched median ms |
| --- | ---: | ---: | ---: |
| 32 × 64 | 512 | 37.51 | 30.60 |
| 78 × 56 | 1092 | 86.32 | 57.18 |
| 128 × 56 | 1792 | 135.98 | 95.33 |
| 4 × 512 | 512 | 58.71 | 33.04 |

The scope is the H2D copy phase on one 910B2. End-to-end throughput remains unmeasured.

## Next run, in order

1. Recheck both heads, base, synthetic merges, workflow contents, event, actor and new attempt IDs. Old runner allowlists are invalid on a rerun. Use single-job repository runners on allocated devices. Keep private runners, permissions and branch protections unchanged. Keep the listener separate from the worker, with no host Docker socket or cluster token.
2. Verify the image digest and disk headroom immediately before scheduling. Kubelet image eviction caused an init failure on a subsequent launch. Restoring the verified 4.8 GB OCI image fixed it. Check direct Git access from inside the worker, including both source repositories. Validate the FLA wheel digest.
3. Validate [the seven-model cache](models.json) with [seed.py](seed.py) and [the mount map](redirect.json). All 72 artifacts passed the hash and local lookup checks. Bind the manifest and map under /opt/ci and set HOME and MODELSCOPE_CACHE to an isolated writable job cache. This covers only the listed snapshots. Prestage the offline Alice adapter and tokenizers for upstream, MiniCPM for part 1, embedding, VL-7B, W8A8, EAGLE and MLA config for part 2. Part 7 needs the ilama SQL adapter in local-only mode and additional model weights. Its prefetch was interrupted. Check available space and validate the remaining model hashes before allocating additional cards.
4. Prioritize #79, the shared dependency. Repeat parts 1 and 2 on the final revision, resume upstream and part 7, then cover parts 3–6. GitHub assigns jobs by label. Confirm all seven parts plus upstream on each final head. Check the file-backed offload path and p=1 mixed batches again. Validate each skip against the device and test markers.
5. Track the ten A3 and four 310P jobs per PR separately. Match hardware labels. Recheck the full required gate and reviews on #79 first, then refresh #91 against the resulting base and repeat any invalidated checks. Retire each temporary runner and release the allocation when its job ends.
