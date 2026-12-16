# 003 · FP8 KV cache on the A10G, one knob at a time

*2026-12-16 · g5.xlarge (A10G), same box and day as [002](../002-a10g-baseline/README.md)*

**Question:** What does storing the KV cache in FP8 instead of BF16 change, with everything else
held the same?

**Hypothesis + prediction:**
- FP8 halves the bytes per KV token (144 KiB → 72 KiB), so the same memory should hold ~2× the
  tokens: ~51,200 instead of 25,600, or ~81 full requests (128 + 500 tokens) instead of ~40.
  (Made from 002's 25,600, a fresh-compile number. Measured: exactly 2× on the same backend.)
- With 256 requests at once: fewer preemptions, lower p95 TTFT, higher throughput.
- vLLM's FlashAttention allows FP8 KV only on sm90/sm100 (see 002), so on the A10G (sm86) FP8 means
  FlashInfer. The backend alone gets its own run first: **three configs, one change each**.

## Setup
- Hardware / instance: g5.xlarge (us-east-1d), NVIDIA A10G, 24 GB, sm86 (Ampere: **no FP8 tensor
  cores**)
- Engine + version: vLLM 0.35.0
- Model + precision: Qwen/Qwen3-8B, **BF16 weights and BF16 math in every config**. Only the KV
  cache's storage format changes. The log confirms it:
  `prefill=torch.bfloat16, decode=torch.bfloat16, decode_backend=flashinfer-native, kv_cache_dtype=torch.float8_e4m3fn, arch=sm86`
- Server commands (exact), a fresh server for each:
  ```bash
  # A: BF16 KV, FlashAttention (the default)
  vllm serve $MODEL_DIR --served-model-name $MODEL --max-model-len 8192
  # B: BF16 KV, FlashInfer
  vllm serve $MODEL_DIR --served-model-name $MODEL --max-model-len 8192 --attention-backend FLASHINFER
  # C: FP8 KV, FlashInfer
  vllm serve $MODEL_DIR --served-model-name $MODEL --max-model-len 8192 --kv-cache-dtype fp8 --attention-backend FLASHINFER
  ```
- Benchmark command (exact), the same as 001 and 002:
  ```bash
  vllm bench serve --backend vllm --model Qwen/Qwen3-8B --dataset-name random --random-input-len 128 --random-output-len 500 --ignore-eos --num-prompts 256 --request-rate inf --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 --save-result --result-dir ~/inferlearn/results/bench
  ```
  then
  ```bash
  curl -s localhost:8000/metrics | grep -E "^vllm:(num_preemptions_total|prompt_tokens_total|generation_tokens_total|iteration_tokens_total_(sum|count))"
  ```
- One run per config. Differences under ~15% are treated as possible noise (001 saw 12%
  run to run).
- **Every reported run is on a server that loaded the compiled model from the torch.compile
  cache.** A first start after changing a setting compiles fresh and gets a smaller KV cache (see
  *The compile-cache trap* below). C's first start was like that and is not reported; A was rerun on
  a cache-warm restart to be sure (it matched 002's run).

## Results

### Startup memory

| | A: BF16, FlashAttention | B: BF16, FlashInfer | C: FP8, FlashInfer |
|---|---|---|---|
| Model weights | 15.27 GiB | 15.27 GiB | 15.27 GiB |
| CUDA graphs | (not captured) | 0.85 GiB | 0.84 GiB |
| Free after warmup | 5.66 GiB | 4.91 GiB | 4.91 GiB |
| Kept for peak activations | 0.53 GiB | 0.53 GiB | 0.53 GiB |
| KV cache budget | 4.15 GiB | 3.38 GiB | 3.38 GiB |
| Bytes per block (64 tokens) | 9 MiB | 9 MiB | **4.5 MiB** |
| KV blocks | 472 | 384 | **768** |
| **KV cache tokens** | **30,208** | **24,576** | **49,152** |
| Full requests that fit (10 blocks each) | 47 | 38 | **76** |

- A → B: FlashInfer leaves 0.75 GiB less free, **88 fewer blocks (−19%)**.
- B → C: same budget, half the bytes per block: FP8 holds **exactly 2× the tokens**.
- A → C: 1.63×, because FP8's 2× has to make up for FlashInfer's memory first.

### 256 requests at once

Each change column is one knob: **B vs A** is the backend, **C vs B** is the KV dtype.

| | A: BF16, FlashAttention | B: BF16, FlashInfer | C: FP8, FlashInfer | B vs A | C vs B |
|---|---|---|---|---|---|
| Duration | 128.0 s | 137.0 s | **94.5 s** | +7% | **−31%** |
| Output tokens/s | 1,000 | 934 | **1,354** | −7% | **+45%** |
| Request throughput | 2.00 req/s | 1.87 req/s | **2.71 req/s** | | |
| TTFT mean | 29.6 s | 39.2 s | **4.6 s** | +33% | −88% |
| TTFT p50 | 4.81 s | 4.33 s | 4.59 s | | |
| TTFT p95 | 95.8 s | 108.3 s | **8.5 s** | +13% | −92% |
| TPOT p50 | 94.4 ms | 81.9 ms | 133.3 ms | −13% | **+63% (worse)** |
| ITL p50 | 54.0 ms | 48.5 ms | 53.2 ms | −10% | +10% |
| ITL p99 | 493.5 ms | 440.7 ms | 481.9 ms | | |
| E2E p50 | 81.7 s | 83.2 s | **71.1 s** | +2% | −15% |
| E2E p95 | 123.3 s | 135.3 s | **93.8 s** | +10% | −31% |
| Preemptions | 346 | 400 | **294** | +16% | −27% |
| Engine steps | 1,959 | 2,318 | **1,291** | +18% | −44% |
| Tokens per step (sum ÷ count) | 82 | 69 | **124** | −16% | +80% |
| Average step (duration ÷ steps) | 65.3 ms | 59.1 ms | 73.2 ms | −9% | +24% |

**Default (A) → FP8 + FlashInfer (C): −26% time, +35% throughput, E2E p95 −24%, TPOT p50 +41%.**

A's rerun matched 002's run (on a restarted server) almost exactly: 128.0 vs 127.9 s, 1,959 vs
1,958 steps, E2E p50/p95 identical. So 002's benchmark also had the 30,208-token cache.

All 256 requests succeeded in every run. `prompt_tokens_total` = 32,768 and
`generation_tokens_total` = 128,000 in every run. `iteration_tokens_total_sum` = 160,768 in A and B
and 160,704 in C (64 short): recomputed tokens after preemption are not counted (see 002), and in C
apparently one prompt's 64 tokens weren't either, likely a request preempted before its prompt
stats were recorded. So tokens per step is understated, most of all for B, which preempted the
most. The step count itself includes every pass, recompute too.

Result JSONs: `~/inferlearn/results/bench/` on the box; `scripts/down.sh` copies them to S3.

### Also measured: the A10G's real memory bandwidth

With the vLLM server stopped, a large-tensor read and copy test on the GPU gave **516 GB/s read-only**
and **476 GB/s copy (read + write)**: 86% of the advertised 600 GB/s. The single request in 002
(29.1 tok/s × 16.4 GB ≈ 477 GB/s) used **92% of the measured bandwidth**. This answers 002's open
question "why only 80% of peak": most of the gap is the card, not vLLM.

## Explanation

**1. FlashInfer alone (A → B): about the same.** B was 7% slower overall, under the noise line. Each
step was ~10% faster (ITL p50 48.5 vs 54.0 ms), but B had 88 fewer KV blocks (−19%), so it preempted
more (400 vs 346) and needed 18% more steps. Part of the "faster step" is only smaller batches (69 vs
82 tokens per step). The faster kernel and the lost memory roughly cancel. On Ampere, vLLM's
FlashAttention is FA2 (FA3/FA4 need Hopper/Blackwell), which was built mainly for training and
prefill; FlashInfer has kernels tuned for paged decode (grouping the 4 query heads that share each KV
head, splitting long KV across cores).

**2. FlashInfer needs a workspace.** When it splits a long KV across cores, the partial results and
their normalizers go to a scratch buffer and are merged afterwards; the per-batch work plan lives
there too. vLLM allocates it once at startup: ~394 MiB by default
(`VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE`, `_get_workspace_buffer` in
`vllm/v1/attention/backends/flashinfer.py`). Free memory after warmup was 0.75 GiB lower than A's, so
FlashInfer holds more than the workspace alone; the rest isn't itemized in the logs.

**3. How vLLM sizes the KV cache.** `measure_kv_cache_bytes` in
`vllm/v1/worker/extensible_kv_cache.py`: the KV cache gets the requested budget (22.08 GiB) minus
everything vLLM uses after warmup (weights, CUDA graphs, workspaces) minus the peak temporary memory
of a full-size warmup step. Temporary memory comes and goes every step, and the KV cache is one
fixed allocation, so the peak has to stay free or the first big step runs out of memory. The KV
cache is the only flexible item, so anything that grows elsewhere comes out of it.

**4. The compile-cache trap.** At startup vLLM loads the weights, compiles the model with
torch.compile, runs one full-size test step and measures its peak temporary memory, captures CUDA
graphs, and gives the KV cache what's left (explanation 3). Compiling takes ~20 s, so the result is
saved in `~/.cache/vllm/torch_compile_cache` and reused when the server starts again with the same
settings. Changing a setting such as the KV dtype makes a new cache entry, so the next start
compiles fresh. Every fresh compile today measured a **1.19 GiB** peak; every start that loaded from
the cache measured **0.53 GiB**:

| Start | Compile | Peak | KV tokens |
|---|---|---|---|
| A, first server of the day (002's ladder) | fresh | 1.19 GiB | 25,600 |
| A, restart (reported) | from cache | 0.53 GiB | 30,208 |
| B (reported) | from cache | 0.53 GiB | 24,576 |
| C, first start (not reported) | fresh | 1.19 GiB | 39,936 |
| C, restart (reported) | from cache | 0.53 GiB | 49,152 |

So on a fresh compile 0.66 GiB was set aside for nothing: 72 BF16 blocks for A (~4,600 tokens), 144
FP8 blocks for C (~9,200 tokens). Before this was spotted, it made FP8 look like 1.63× B's capacity
instead of 2×, and FlashInfer look like it cost 16 blocks instead of 88. The pattern is clear across
five starts; the mechanism (the compiler's own temporary memory being counted as
part of the test step's peak) is a guess, not checked in the code. **After changing any setting,
restart the server once before benchmarking.**

**5. "No FP8 hardware" means FP8 is storage only here.** Ampere tensor cores multiply FP16, BF16,
TF32 and INT8, not FP8. Each new K and V vector is converted to FP8 when written to the cache and
back to BF16 when attention reads it; the math stays BF16. The saving is memory and bytes read; the
cost is the conversion work. The L4 (Ada) and H100 can do FP8 math directly.

**6. Under overload, TTFT measures the queue, not the GPU.** All 256 requests arrive at t = 0 and
only as many run as fit in the KV cache. In A and B, many waited over a minute and a half for a
slot.

**7. Why C's TTFT p95 fell from 108 s to 8.5 s.** C has 768 blocks: exactly **256 requests × 3
blocks**. Three blocks hold 192 tokens, the 128-token prompt plus the first 64 generated tokens. So
every request could start and get its first token within the first few seconds. A's 472 and B's
384 blocks couldn't even hold all 256 prompts (2 blocks each = 512).

**8. Why TPOT got much worse (82 → 133 ms).** Two reasons:
- **The waiting moved.** After ~64 generated tokens, all 256 requests need a 4th block at the same
  moment, and most get preempted and recomputed *after* their first token. That stall counts in
  TPOT, not TTFT: TPOT p50 is 133 ms against an ITL p50 of 53 ms. TTFT got so good partly because
  the waiting moved, not only because it shrank.
- **Each step carries more requests.** A step's time ≈ reading all weights (16 GB, fixed) + reading
  every running request's KV + attention math for every token + (now) FP8 → BF16 conversion. FP8
  halves the bytes per KV token, but there are 2× as many tokens in flight, attention math scales
  with tokens, not bytes, and conversion is new work. Each step took 24% longer (59.1 → 73.2 ms)
  while carrying 80% more tokens. That is still bandwidth-bound: a step's time is set by the bytes
  it reads, and a bigger batch reads more.

**9. The arithmetic of the win.** 44% fewer steps × 24% longer steps ≈ 31% less time (137.0 →
94.5 s). Most of each step is the fixed weight read, so adding requests to a step is cheap; FP8
lets more of them fit. Total time, throughput and E2E p95 don't care *where* the waiting happened,
so they are the honest summary: −31%, +45%, −31% against B. Against the default (A): −26%, +35%,
−24%.

**10. Still overloaded.** 294 preemptions: 256 requests at once is still more than the ~76 that fit
at full length.

## Lessons in one line each
- Change one knob at a time, and check which kernel each flag actually selects.
- FP8 KV cache trades per-token speed (TPOT +63%) for capacity: 2× the tokens, more requests at
  once, everything finishes sooner (throughput +45%, E2E p95 −31%).
- FlashInfer on Ampere: ~10% faster decode steps, but 19% less KV cache; overall a wash here.
- The KV cache gets what's left after weights, graphs, workspaces and the activation reserve;
  any of those growing shrinks it.
- A fresh torch.compile inflates the startup activation reserve (1.19 vs 0.53 GiB) and shrinks the
  KV cache: restart once after changing a setting, before benchmarking.
- A TTFT win can be waiting moved into TPOT; judge by total time and E2E.
- Without FP8 hardware, FP8 is a storage format: convert on write, convert back on read.
- Under overload, TTFT measures the queue, not the GPU.
- Read the block count against the workload: 768 blocks = 256 × 3 explains the TTFT cliff.
- Record the startup KV line of the server the benchmark actually ran on, not an earlier start.
- Measure the card's bandwidth before judging efficiency against the spec sheet (516, not 600 GB/s).

## Next
- Confirm the compile-cache mechanism in the vLLM source.
- FP8 KV on the L4, which has FP8 hardware, when capacity returns.
