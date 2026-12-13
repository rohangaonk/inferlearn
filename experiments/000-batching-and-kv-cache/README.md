# 000 · Batching and the KV cache on one L4

*2026-12-13 · first day on the GPU*

**Question:** How fast does Qwen3-8B generate on one L4? What happens to throughput when many
requests run at the same time, and where does it stop scaling?

**Hypothesis + prediction:**
- Decode is memory-bandwidth bound: every token reads all ~16.4 GB of weights.
  At the L4's ~300 GB/s, the ceiling is about **19 tokens/s for a single request**.
- Batching shares that read across requests, so total throughput should grow almost linearly with
  the number of requests, while each request slows only slightly.
- The KV cache holds 26,112 tokens. 64 requests × ~508 tokens = ~32,500 tokens, which **doesn't fit**:
  expect trouble once each request passes 26,112 / 64 ≈ **408 tokens**.

## Setup
- Hardware / instance: g6.xlarge (us-east-1a), NVIDIA L4, 23,034 MiB, 72 W power cap, 4 vCPU, 16 GB RAM
- Driver / CUDA: driver 620.70.10, CUDA UMD 13.5 · PyTorch 2.14.0+cu132
- Engine + version: vLLM 0.35.0 (FlashAttention 2, FlashInfer sampling, torch.compile + CUDA graphs)
- Model + precision: Qwen/Qwen3-8B, BF16 weights, BF16 KV cache, no quantization
- Server command (exact):
  ```bash
  vllm serve Qwen/Qwen3-8B --max-model-len 8192
  ```
- Benchmark commands (exact): 8-token prompt, 500 output tokens forced with `ignore_eos`, greedy.
  ```bash
  # 1 request
  curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' \
    -d '{"model": "Qwen/Qwen3-8B", "prompt": "Write a long story about a robot.", "max_tokens": 500, "temperature": 0, "ignore_eos": true}'
  # N requests at once (N = 16, 64)
  seq N | xargs -P N -I{} curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' \
    -d '{"model": "Qwen/Qwen3-8B", "prompt": "Write a long story about a robot.", "max_tokens": 500, "temperature": 0, "ignore_eos": true}' -o /dev/null
  ```
- How measured: vLLM's own log line, averaged over 10 s windows. Only windows where all requests
  were generating for the full 10 s count (see [measurements.csv](measurements.csv) and the raw
  lines in [server-log.txt](server-log.txt)). No TTFT/ITL percentiles yet.

## Results

### Startup: where the memory goes

| Item | GiB | Source (log line) |
|---|---|---|
| GPU memory visible | 22.08 | `Free memory on device (21.83/22.08 GiB)` |
| Weights | 15.27 | `Model loading took 15.27 GiB` |
| Peak activations | 1.19 | `1.19 GiB for peak activation` |
| CUDA graphs | 0.53 | `Graph capturing finished in 13 secs, took 0.53 GiB` |
| KV cache allocated | 3.59 | `408 KV cache blocks (3.59 GiB)` |
| **KV cache capacity** | **26,112 tokens** | `GPU KV cache size: 26,112 tokens, Maximum concurrency for 8,192 tokens per request: 3.19x` |

Checked by hand: Qwen3-8B stores 36 layers × 8 KV heads × 128 dims × 2 (K, V) × 2 bytes =
**144 KiB per token**. 26,112 × 144 KiB = 3.59 GiB ✓. Block size = 26,112 / 408 = 64 tokens.

### Startup: where the time goes (cold start, ~7 min)

| Phase | Time |
|---|---|
| Download weights from Hugging Face (15.26 GiB) | 125 s |
| Load weights from EBS disk | 99 s (~158 MB/s, the disk is the bottleneck) |
| torch.compile | 31 s |
| FlashInfer kernel build (first use) | ~100 s |
| CUDA graph capture | 13 s |

### Decode throughput vs number of requests

| Requests at once | Total tokens/s | Per request tokens/s | Time per step | KV cache | Notes |
|---|---|---|---|---|---|
| 1 | **16.7** | 16.7 | 60 ms | 1.7% | 91% of peak memory bandwidth |
| 16 | **~245** (249.6 → 238.4) | ~15.3 | ~65 ms | 12% → 31% | 15× the throughput, each user −8% |
| 64 | **838 peak** (749 → 838 → 787 → 684) | ~13.1 | ~76 ms | 31% → 100% | **18 preemptions**, 9 requests pushed back to waiting |

**How the 64-request run ended:** all 64 requests returned `200 OK`, finishing in the
12:46:56–12:47:06 window, so the whole run took **~40–45 s** for 32,000 tokens (~750 tokens/s overall).
Sequentially, one request at a time, the same work would take 64 × 30 s ≈ 32 minutes.

**Token accounting check:** (748.9 + 838.2 + 787.2 + 684.2 + 141.2) tokens/s × 10 s = **31,997 tokens**
vs 64 × 500 = 32,000 expected. The log's windowed averages add up, so they can be trusted.

| Requests at once | Peak tokens/s | Per request | Time per step | KV cache | Notes |
|---|---|---|---|---|---|
| 128 | **1,587 peak** (510 → 1,587 → 1,205 → 836 → 606 → 894 → 631) | ~12.4 at peak | ~81 ms | 31% → 100% | **91 preemptions** (51 + 28 + 12), up to 69 waiting |

**128 requests: the ~800 tokens/s at 64 was not a ceiling.** My prediction before the run was that
throughput would peak around 800 again. Wrong: it peaked at **1,587 tokens/s**. Time per step went
60 → 64 → 76 → 81 ms for 1 → 16 → 64 → 128 requests. Doubling the batch barely changed the step,
because each step is still dominated by reading the weights once. Throughput ≈ batch ÷ step time.

The peak lasted one window. The cache filled at ~204 tokens per request (26,112 / 128, as predicted),
then throughput tracked the number of running requests (83 running → 1,205; 59 → 836; ~14.5 per
request). In the 12:58:46 window, 73 were running but only 606 tokens/s came out: that's when 69
evicted requests were readmitted, so the GPU was likely rebuilding their KV cache (work the log
doesn't count). Token check: 63,994 generated vs 64,000 expected; finished 55 + 14 + 35 + 24 = 128.
The generation counter counts only new output tokens, never recomputed ones.

Whole run ≈ 70 s (~900 tokens/s overall, better than 64's ~750). But **55 requests finished at
~40 s and the last 24 at ~70 s**: more total output, much worse latency for the unlucky ones.

## Explanation

**1. Single-request decode is memory-bound, and vLLM gets close to the limit.**
16.7 tokens/s × 16.4 GB per token = **274 GB/s, about 91% of the L4's 300 GB/s peak.** The compute
units mostly wait for weights to arrive. The missing ~9%: real bandwidth never reaches the
advertised peak, plus small per-step costs (sampling, scheduling, Python) and reading the KV cache.
Prediction of ~19 tokens/s was a good ceiling.

**2. Batching is nearly free until memory runs out.**
One step reads the weights once and uses them for every request in the batch. With 16 requests,
the step takes ~65 ms instead of 60 ms but produces 16 tokens: about 15× the throughput, with each
user only 8% slower. This is why continuous batching is the core idea of LLM serving.

**3. The KV cache costs bandwidth as well as space.**
Throughput falls as requests grow longer (16 requests: 249.6 → 238.4; 64 requests: 838 → 787).
Each step reads every request's KV cache too: at 94% usage that's ~24,600 tokens × 144 KiB ≈
**3.5 GB per step on top of 16.4 GB of weights**. Going from 16 to 64 requests (4×) gave only 3.4× the
throughput because the step time grew from ~65 ms to ~76 ms.

**4. When the KV cache fills, vLLM preempts.**
The prediction held: 26,112 / 64 = 408 tokens each, short of the 508 needed. At 100% KV usage vLLM
evicted requests (18 preemptions, `Running 55, Waiting 9`), freeing their KV cache. Throughput fell to
684 tokens/s. All 64 still completed, and the evicted ones finished in the same 10 s window as the
rest, so at this scale their stall was at most a few seconds (the log can't resolve it further).
Average throughput hides who got stalled; per-request latency percentiles would show it.

*Open question:* the usual way vLLM resumes an evicted request is to **recompute** its context
(prompt + tokens generated so far). For 9 requests that would be ~3,600 tokens of prefill, but the
next window shows `Avg prompt throughput: 0.0`. Either recomputed tokens aren't counted in that
number, or vLLM 0.35 (with its "extensible KV cache") resumed them another way. Check in the next
experiment with the `/metrics` counters or the vLLM docs for this version.

**5. Other things the startup log taught.**
- Qwen's `generation_config.json` overrides vLLM's sampling defaults (temperature 0.6, top_k 20,
  top_p 0.95). Benchmarks must set `temperature` and `max_tokens` explicitly, or use
  `--generation-config vllm`.
- Without `--max-model-len 8192`, the default 40k context needs more KV cache than the ~4–5 GiB left
  after weights, and vLLM refuses to start.
- Cold start is ~7 minutes, mostly download, a slow disk and one-time compilation. Because the box is
  terminated daily, this is paid every day. Weights on local NVMe or cached in S3 would cut it.

### Lessons in one line each
- Single-request speed ≈ memory bandwidth ÷ weight size.
- Batching multiplies throughput because the weights are read once per step for all requests.
- There is no fixed "GPU throughput": it's batch ÷ step time, and step time grows slowly while
  decode is memory-bound (1,587 tokens/s at 128 vs 838 at 64).
- KV cache capacity sets the useful batch size: tokens of capacity ÷ tokens per request.
- Past that point, preemption wastes work and hurts some users badly while averages look fine
  (128 requests: overall output went up, but the slowest requests took ~70 s vs ~40 s).
- Always predict the number first; the arithmetic from the startup log was right every time.

## Next
- Measure properly: TTFT, ITL and their p50/p99 per request, with `vllm bench serve` instead of 10 s
  log averages. Does preemption show up in p99 latency?
- `--kv-cache-dtype fp8`: should roughly double KV capacity (~52k tokens) and cut KV reads per step.
  Does the 64-request run then avoid preemption, and does throughput hold up better?
- `--max-num-seqs`: is it better to cap the batch so requests wait in line rather than get evicted?
- Not yet seen: `max_num_seqs`, `max_num_batched_tokens`, chunked prefill and prefix-caching settings.
  Read them from the `non-default args` startup line or `curl localhost:8000/metrics`.
- Questions to resolve: why does the log say 5.45 GiB is available for KV cache but only 3.59 GiB is
  allocated, with a GPU memory target of 1.0 (the "extensible KV cache" in vLLM 0.35)?
