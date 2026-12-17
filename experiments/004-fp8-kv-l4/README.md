# 004 · FP8 KV cache on the L4, one knob at a time

*2026-12-17 · g6.xlarge (L4), the same three configs as [003](../003-fp8-kv-cache/README.md)*

**Question:** The L4 has FP8 tensor cores; the A10G in 003 did not. Does FP8 KV cache do better on
the L4?

**Hypothesis + prediction:**
- Capacity: FP8 doubles the KV tokens on the same backend, as on the A10G.
- Speed: if the L4 used its FP8 hardware, the per-step cost of FP8 (+24% on the A10G) should shrink.
- Overall: about the same win as 003 (default → FP8: −26% time, +35% throughput).

## Setup
- Hardware / instance: g6.xlarge (us-east-1d), NVIDIA L4, 23,034 MiB, sm89 (Ada: **has FP8 tensor
  cores**), driver 620.70.10
- Engine + version: vLLM 0.35.0, torch 2.14.0+cu132, CUDA 13.2
- Model + precision: Qwen/Qwen3-8B, BF16 weights. **The attention math stays BF16 even here**; the
  log for C:
  `prefill=torch.bfloat16, decode=torch.bfloat16, decode_backend=flashinfer-native, kv_cache_dtype=torch.float8_e4m3fn, arch=sm89`
- Server commands (exact), the same as 003:
  ```bash
  # A: BF16 KV, FlashAttention (the default)
  vllm serve $MODEL_DIR --served-model-name $MODEL --max-model-len 8192
  # B: BF16 KV, FlashInfer
  vllm serve $MODEL_DIR --served-model-name $MODEL --max-model-len 8192 --attention-backend FLASHINFER
  # C: FP8 KV, FlashInfer
  vllm serve $MODEL_DIR --served-model-name $MODEL --max-model-len 8192 --kv-cache-dtype fp8 --attention-backend FLASHINFER
  ```
- Benchmark command (exact), the same as 001–003:
  ```bash
  vllm bench serve --backend vllm --model Qwen/Qwen3-8B --dataset-name random --random-input-len 128 --random-output-len 500 --ignore-eos --num-prompts 256 --request-rate inf --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 --save-result --result-dir ~/inferlearn/results/bench
  ```
  then
  ```bash
  curl -s localhost:8000/metrics | grep -E "^vllm:(num_preemptions_total|prompt_tokens_total|generation_tokens_total|iteration_tokens_total_(sum|count))"
  ```
- One run per config, each on a fresh server. Differences under ~15% are treated as possible noise.
- **Every run is on a server that loaded the compiled model from the torch.compile cache** (003's
  compile-cache trap). A's cache came from setup's smoke test (same flags); B and C were each started
  once, stopped, and started again before benchmarking.

## Results

### KV cache at startup

| | A: BF16, FlashAttention | B: BF16, FlashInfer | C: FP8, FlashInfer |
|---|---|---|---|
| Bytes per block (64 tokens) | 9 MiB | 9 MiB | **4.5 MiB** |
| KV blocks | 480 | 400 | **800** |
| **KV cache tokens** | **30,720** | **25,600** | **51,200** |
| Full requests that fit (10 blocks each) | 48 | 40 | **80** |

- A → B: FlashInfer costs **80 blocks (−17%, ~0.70 GiB)**; 88 blocks on the A10G.
- B → C: half the bytes per block, **exactly 2× the tokens**, as on the A10G.
- Only the KV size line was recorded, not the full memory breakdown.

### 256 requests at once

Each change column is one knob: **B vs A** is the backend, **C vs B** is the KV dtype.

| | A: BF16, FlashAttention | B: BF16, FlashInfer | C: FP8, FlashInfer | B vs A | C vs B |
|---|---|---|---|---|---|
| Duration | 190.2 s | 212.8 s | **141.7 s** | +12% | **−33%** |
| Output tokens/s | 673 | 602 | **903** | −11% | **+50%** |
| Request throughput | 1.35 req/s | 1.20 req/s | **1.81 req/s** | | |
| TTFT mean | 40.9 s | 56.8 s | **5.2 s** | +39% | −91% |
| TTFT p50 | 5.22 s | 5.10 s | 5.19 s | | |
| TTFT p95 | 139.0 s | 170.9 s | **9.6 s** | +23% | −94% |
| TPOT p50 | 149.5 ms | 132.9 ms | 188.1 ms | −11% | **+42% (worse)** |
| ITL p50 | 88.8 ms | 84.8 ms | 90.7 ms | −5% | +7% |
| ITL p99 | 567.6 ms | 477.2 ms | 566.0 ms | | |
| E2E p50 | 122.8 s | 127.6 s | **99.1 s** | +4% | −22% |
| E2E p95 | 187.8 s | 211.7 s | **140.7 s** | +13% | −34% |
| Preemptions | 348 | 370 | **296** | +6% | −20% |
| Engine steps | 1,861 | 2,209 | **1,272** | +19% | −42% |
| Tokens per step (sum ÷ count) | 86 | 73 | **126** | −16% | +74% |
| Average step (duration ÷ steps) | 102.2 ms | 96.3 ms | 111.4 ms | −6% | +16% |

**Default (A) → FP8 + FlashInfer (C): −26% time, +34% throughput, E2E p95 −25%, TPOT p50 +26%.**
On the A10G (003): −26%, +35%, −24%, +41%.

All 256 requests succeeded in every run. `prompt_tokens_total` = 32,768 and
`generation_tokens_total` = 128,000 in every run. `iteration_tokens_total_sum` = 160,768 in A and B
and 160,704 in C (64 short), the same 64-token gap as C in 003.

Result JSONs: `~/inferlearn/results/bench/` on the box (`vllm-infqps-Qwen3-8B-20261217-181904.json`
A, `-183306.json` B, `-184746.json` C); `scripts/down.sh` copies them to S3.

### A matches 001, and corrects its KV number

| | A today | 001 run C (restarted server) |
|---|---|---|
| Duration | 190.2 s | 191.8 s |
| Engine steps | 1,861 | 1,858 |
| E2E p50 / p95 | 122.8 / 187.8 s | 124.0 / 190.0 s |

Same stack, same steps, same times. 001 recorded 26,112 KV tokens, but that was its first server of
the day, a fresh compile. Today's cache-warm A has 30,720, 4,608 tokens (≈0.63 GiB) more, about the
0.66 GiB the compile-cache trap cost on the A10G. 001's run C was a restart and very likely had
30,720 too.

## Explanation

**1. The L4's FP8 cores are not used.** The log says `decode=torch.bfloat16` on sm89 too. K and V
are stored as FP8 and converted back to BF16 when attention reads them; the query stays BF16, so
the tensor cores multiply BF16. FP8 is a storage format here, exactly as on the A10G. Two reasons
this is a sensible default:
- Decode attention is memory-bound: it reads every running request's KV and does little math per
  byte. Halving the bytes is the win; faster math units barely matter.
- FP8 math would need the query in FP8 too (tensor cores multiply matching types). e4m3 has 3
  mantissa bits, so that adds a second rounding to every attention score for little speed.

Not checked: whether vLLM 0.35 offers an FP8 query with FlashInfer on sm89.

**2. FP8's per-step cost is smaller on the L4.** Against B (same FlashInfer kernels), a step cost
+16% on the L4 (96.3 → 111.4 ms) and +24% on the A10G (59.1 → 73.2 ms), while carrying a similar
extra load (+74% and +80% tokens per step). A likely reason: Ada has hardware instructions to
convert FP8 to BF16/FP16, Ampere doesn't and converts with ordinary arithmetic. A guess, not
checked in FlashInfer's code.

**3. Yet the overall win is the same.** 42% fewer steps × 16% longer steps ≈ 33% less time against
B; against the default, −26% on both cards. The win comes from capacity (more requests per step,
fewer preemptions and recomputes), and capacity doubled on both cards. The cheaper conversion on the
L4 was offset by FlashInfer helping less there (−6% per step vs −9%).

**4. FlashInfer alone (A → B): slightly worse, as on the A10G.** Steps were 6% faster, but 80
fewer blocks meant 19% more steps: +12% time overall, just under the noise line.

**5. Why C's TTFT p95 fell from 171 s to 9.6 s.** Same cliff as 003. 800 blocks ≥ 256 requests ×
3 blocks (768), so every request starts and gets its first token in the first ~10 s. A's 480 and
B's 400 blocks can't even hold all 256 prompts (2 blocks each = 512); the last requests wait in the
queue for most of the run, and TTFT p95 measures that wait.

**6. Why TPOT got worse (133 → 188 ms).** After 192 tokens every request needs a 4th block at once
(1,024 > 800), so many are preempted *after* their first token. That stall counts in TPOT. C
didn't remove the waiting, it moved it from before the first token to between tokens. Total time
and E2E don't care where the waiting happened, so they are the fair comparison.

**7. The L4 vs the A10G.** Every step costs about 1.5–1.6× more on the L4 (A: 102.2 vs 65.3 ms),
in line with its lower memory bandwidth (300 vs 600 GB/s advertised). The ratios between configs
barely change; the card sets the speed, the KV format sets how many requests share each step.

## Lessons in one line each
- Having FP8 hardware doesn't mean FP8 math: check the log's `decode=` dtype.
- FP8 KV cache gives the same ~26% win on the L4 as on the A10G; the win is capacity, not math.
- FP8 conversion costs less per step on Ada than on Ampere (+16% vs +24%).
- 001's 26,112 KV tokens were a fresh-compile number; cache-warm is 30,720.
- Under overload, TTFT measures the queue; a TTFT win can be waiting moved into TPOT.

## Next
- FP8 weights and activations (W8A8) on the L4: the matrix multiplies with the weights are where
  FP8 tensor cores could pay off.
- Check whether vLLM offers an FP8 query for FlashInfer on sm89, and whether it changes speed or
  accuracy.
- Confirm the compile-cache mechanism in the vLLM source (from 003).
