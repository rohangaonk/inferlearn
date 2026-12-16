# 002 · The same benchmarks on an A10G (g5.xlarge)

*2026-12-16 · no L4 capacity in any us-east-1 zone, so this day ran on a g5.xlarge*

**Question:** The plan was FP8 KV cache vs BF16 on the L4. With no L4 available, the first
question became: what changes when only the GPU changes? Same model, same vLLM, same commands as
[000](../000-batching-and-kv-cache/README.md) and [001](../001-latency-under-overload/README.md).

**Hypothesis + prediction:**
- The A10G has the same 24 GB of memory as the L4 but ~600 GB/s of bandwidth instead of ~300 GB/s.
- Single request: 600 GB/s × ~0.9 ÷ 16.4 GB ≈ **33 tokens/s**, step ≈ 30 ms (L4: 16.7 tokens/s).
- Same memory, so the KV cache should be about the same size (~26k tokens) and the wall in the
  same place.

## Setup
- Hardware / instance: g5.xlarge (us-east-1d), NVIDIA A10G, 24 GB, **300 W power limit**
  (L4: 72 W), 4 vCPU, 16 GB RAM
- Engine + version: vLLM 0.35.0, pinned with `VLLM_VERSION=0.35.0 SMOKE=0 scripts/setup.sh`
  (versions recorded by setup in `results/env/` on the box)
- Model + precision: Qwen/Qwen3-8B, BF16 weights, BF16 KV cache. The S3 weight cache turned out to
  be empty, so setup downloaded the weights from Hugging Face to the local NVMe disk (and cached
  them to S3).
- Server command (exact):
  ```bash
  vllm serve $MODEL_DIR --served-model-name $MODEL --max-model-len 8192
  ```
- Benchmark commands (exact): 000's curl ladder (1, 16, 64, 128 requests, 8-token prompt, 500
  output tokens, `ignore_eos`, greedy), then 001's `vllm bench serve` (256 requests, 128-token
  random prompts, 500 output tokens, all at t=0) on a fresh server.
- How measured: vLLM's 10 s log lines ([measurements.csv](measurements.csv)), `time` around each
  curl batch, `vllm bench serve` client timings, and `/metrics` after the 256-request run.

## Results

### Startup: KV cache

```
Memory after warmup: 5.66 GiB free, 0.07 GiB committed to the KV cache, 1.19 GiB kept for transient
activations ...; 400 KV cache blocks (3.52 GiB) fit within the requested 22.08 GiB.
GPU KV cache size: 25,600 tokens, Maximum concurrency for 8,192 tokens per request: 3.12x
```

**25,600 tokens** (400 blocks × 64). The L4 had 26,112 (408 blocks): 2% smaller, essentially the
same wall. With 64 requests that's 400 tokens each (each needs 508); with 128, 200 each.

### Decode throughput vs number of requests (000's ladder)

| Requests at once | Total tokens/s | Per request | Time per step | Whole batch | KV cache | Notes |
|---|---|---|---|---|---|---|
| 1 | **29.1** | 29.1 | ~34 ms | 17.2 s | 1.3% | from `time`: 500 tokens ÷ 17.18 s |
| 16 | **417.6** | 26.1 | ~38 ms | 19.4 s (412 tok/s) | 20.1% | each user −10% |
| 64 | **1,420.7** | 22.2 | ~45 ms | 28.1 s | 83.5% → 100% | **16 preemptions**; 51 finished, then the 13 preempted ones ~8 s later |
| 128 | **1,928.2** peak | | | 41.4 s (~1,547 tok/s) | 96.2% → 100% | **93 preemptions** (70 + 23), up to 59 waiting; finished 54 / 29 / 45 at ~20 / 30 / 40 s |

Token checks from the log windows: 64 requests: 31,999 of 32,000; 128 requests: 63,997 of 64,000.

Compared with the L4 (000):

| | L4 | A10G | Ratio |
|---|---|---|---|
| 1 request | 16.7 tok/s | 29.1 tok/s | 1.74× |
| 16 requests | ~245 tok/s | 418 tok/s | 1.7× |
| 64 requests, peak window | 838 tok/s | 1,421 tok/s | 1.7× |
| 64 requests, whole run | ~40–45 s | 28.1 s | |
| 128 requests, peak window | 1,587 tok/s | 1,928 tok/s | 1.2× |
| 128 requests, whole run | ~70 s | 41.4 s | |
| Step time, 1 → 16 → 64 requests | 60 → 65 → 76 ms | 34 → 38 → 45 ms | |

### 256 requests at once (001's benchmark), fresh server

*The startup line above (25,600 tokens) is from the first server of the day, which compiled the
model fresh. This benchmark ran on a restart that loaded the compile from cache, which gets a bigger
KV cache: **30,208 tokens** (472 blocks), confirmed by a rerun in
[003](../003-fp8-kv-cache/README.md) that matched these numbers. The ladder above did run with
25,600.*

| | L4 (001 run C) | A10G |
|---|---|---|
| Duration | 191.8 s | **127.9 s** |
| Output tokens/s, average | 667 | **1,000** |
| Request throughput | 1.33 req/s | 2.00 req/s |
| TTFT mean / p50 | 42.2 s / 5.2 s | 28.8 s / **4.5 s** |
| TTFT p95 / p99 | 146.5 s / 148.1 s | **95.9 s** / 97.2 s |
| TPOT p50 / p95 / p99 | 149 / 262 / 268 ms | **95** / 169 / 179 ms |
| ITL p50 / p95 / p99 | 89 / 180 / 570 ms | **54** / 173 / 488 ms |
| E2E p50 / p95 | 124.0 s / 190.0 s | **81.7 s / 123.3 s** |
| Preemptions (`/metrics`) | 333 | **357** |
| Engine steps | 1,858 | 1,958 |
| Average step (duration ÷ steps) | 103.3 ms | **65.3 ms** |

256/256 succeeded. Server counters: `prompt_tokens_total` 32,768, `generation_tokens_total`
128,000, `iteration_tokens_total_sum` 160,768 = 32,768 + 128,000 exactly. "Peak output 2,512 tok/s"
is the client's 1-second bucket, not a real speed (see 001).

The result JSON is in `~/inferlearn/results/bench/` on the box; `scripts/down.sh` copies it to S3.

### From the vLLM 0.35.0 source (read on the Mac from the wheel, no GPU)

- **Preempted requests are recomputed.** `Scheduler._preempt_request` frees the request's KV blocks
  and sets `request.num_computed_tokens = 0`
  (`vllm/v1/core/sched/scheduler.py`).
- **The victim is the most recently admitted request**: `self.running.pop()` / `self.running[-1]`
  under the default FCFS policy.
- **Recompute is invisible in the token counters.** Prompt stats are recorded only
  `if request.prefill_stats and request.num_preemptions <= 0`, and taken once
  (`take_prefill_stats` sets them to `None`). `iteration_tokens_total` is built from the same
  numbers plus generated tokens.
- **FP8 KV cache changes the attention backend on this hardware.** FlashAttention accepts
  `--kv-cache-dtype fp8` only on sm90 (FA3) or sm100 (FA4) (`flash_attn_supports_kv_cache_dtype` in
  `vllm/v1/attention/backends/fa_utils.py`). On the L4 (sm89) and A10G (sm86), vLLM falls back to
  FlashInfer, which accepts FP8 KV on 8.x. To change one knob at a time, compare FP8 against BF16
  with `--attention-backend FLASHINFER`, not against the default.

## Explanation

**1. Single request: 1.74× faster, but a smaller share of peak bandwidth.**
29.1 tok/s × 16.4 GB = **~477 GB/s, ~80% of 600 GB/s**. The L4 reached 91%. The prediction of
~33 tok/s assumed the same efficiency. Not yet explained. One guess: fixed per-step costs
(sampling, scheduling, kernel launches) weigh more when the whole step is 34 ms instead of 60 ms.
*Answered in [003](../003-fp8-kv-cache/README.md): this card measures 516 GB/s, not 600, so the
single request used 92% of its real bandwidth.*

**2. Batching works the same way.** 16 requests: ~14× the throughput, each user 10% slower
(L4: 15×, −8%). The weights are still read once per step for every request in the batch.

**3. The wall is in the same place, because the memory is the same.** 64 requests: 400 tokens each
fit, 508 needed, so 16 preemptions. The faster GPU only reaches the wall sooner.

**4. KV cache usage counts whole 64-token blocks.** At 13:59:22 each of 128 requests held ~143
tokens = 3 blocks: 384 of 400 blocks = 96.2%, though the tokens filled only ~72%. All 128 requests
cross 192 tokens in the same step and each wants a 4th block. 16 get the last free blocks; the rest
force preemptions until everyone left has 4 blocks: 400 ÷ 4 = 100 fit. As they grow, 5 blocks
(80 fit) and 6 blocks (66 fit) follow, which is why the window ends with 69 running and 59 waiting.

**5. Recompute shows up as lost throughput and heavier steps.** At 13:59:42, 74 requests were
running but only 1,079 tok/s came out: readmitted requests were rebuilding their KV cache. At 256
requests the average step was 65.3 ms against 54 ms for a normal step (ITL p50), ~21% heavier
(L4: 103 vs 86–89 ms, ~17%).

**6. Overload has the same shape, just faster.** Every time in seconds shrank ~1.5×, but the KV
cache decides who runs, so the pattern stayed: two groups of users (TTFT mean 6× the median), and a
typical request paused for ~43% of its decode time (TPOT 95 ms vs ITL 54 ms; L4: 40%). More
bandwidth makes each step faster; only more KV capacity reduces the waiting.

**7. Reading log windows.** A window with prompt throughput > 0 is the one where requests started,
so it's partial. The first request's 25.3 tok/s came from such a window; `time` gave the real 29.1.

## Lessons in one line each
- More bandwidth makes every step faster; it doesn't move the KV cache wall.
- The same memory means the same wall: the useful batch is set by KV capacity, not by GPU speed.
- A faster GPU can use a smaller share of its peak bandwidth: fixed per-step costs matter more.
- KV cache usage is in blocks, so the wall arrives at a block boundary (192 tokens, not 200).
- vLLM recomputes preempted requests, and the token counters can't show it; step time can.
- Checking which kernel a flag selects is part of changing one knob at a time.

## Next
- BF16 with `--attention-backend FLASHINFER`: same 256-request benchmark (backend alone).
- FP8 KV cache with `--attention-backend FLASHINFER`: should hold ~51,200 tokens, so ~81 full
  requests instead of ~40. Expect fewer preemptions, lower p95 TTFT, higher throughput.
- One run per config; repeat only comparisons within ~15% of each other (001 saw 12% run-to-run).
- Why 80% of peak bandwidth on one request, against 91% on the L4.
