# 005 · FP8 weights (W8A8) on the L4 — in progress

*2026-12-21 · gr6.4xlarge (L4), compared with 004's config A on the same GPU*

> **Status: first run only.** One single-request measurement and one 256-request benchmark. The
> step time and prefill came out slower than predicted; the next session reruns the benchmark with
> `nvidia-smi dmon` to find out why. Numbers below are real, explanations marked as open are not
> settled.

**Question:** 004 showed the L4's FP8 tensor cores go unused with an FP8 KV cache (attention math
stays BF16). What happens when the weights and activations are FP8, so the big matrix multiplies
can run on those cores?

**Hypothesis + prediction** (written before the run):
- Weights: 15.27 GiB → **8.79 GiB** (the checkpoint is 9.44 GB; embeddings and the output layer stay
  BF16, 1.24 B parameters).
- KV cache (still BF16, 9 MiB per block): 480 + 6.48 GiB ÷ 9 MiB ≈ **1,217 blocks, ~78,000 tokens**
  (2.5× A), ~121 full requests.
- Single request: decode reads every weight once per token, so speed scales with the weight bytes:
  16.7 tok/s × (16.4 ÷ 9.44) ≈ **29–31 tok/s**, an upper bound.
- 256 requests: 4 blocks each (1,024) fit, 5 (1,280) don't, so preemptions should start only after
  256 tokens per request. Rough guess: **80–100 s**, TTFT p95 under ~10 s.

## Setup
- Hardware / instance: **gr6.4xlarge** (us-east-1d), NVIDIA L4, 16 vCPU. No g6.xlarge or g6.2xlarge
  capacity; same GPU as 004's g6.xlarge, more CPU and RAM. 16 vCPU is the account's G-instance quota.
- Engine + version: vLLM 0.35.0 (pinned: `VLLM_VERSION=0.35.0 scripts/setup.sh Qwen/Qwen3-8B-FP8`)
- Model + precision: **Qwen/Qwen3-8B-FP8**, Qwen's own FP8 checkpoint: e4m3 weights in 128 × 128
  blocks, activations quantized dynamically (`quant_method: fp8`, `activation_scheme: dynamic`,
  `weight_block_size: [128, 128]`). KV cache BF16, default backend (FlashAttention). Only the
  checkpoint differs from 004's A.
- Server command (exact):
  ```bash
  vllm serve $MODEL_DIR --served-model-name $MODEL --max-model-len 8192
  ```
- Benchmark commands (exact):
  ```bash
  # 1 request, as in 000
  time curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' \
    -d '{"model": "Qwen/Qwen3-8B-FP8", "prompt": "Write a long story about a robot.", "max_tokens": 500, "temperature": 0, "ignore_eos": true}'
  # 256 requests, as in 001–004 (only the model name differs)
  vllm bench serve --backend vllm --model Qwen/Qwen3-8B-FP8 --dataset-name random --random-input-len 128 --random-output-len 500 --ignore-eos --num-prompts 256 --request-rate inf --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 --save-result --result-dir ~/inferlearn/results/bench
  ```
  Server counters read before and after the benchmark and subtracted.
- The benchmarked server loaded the compiled model from the torch.compile cache
  (`Directly load AOT compilation` present).

## Results

### KV cache at startup

| Start | Compile | KV blocks | KV tokens |
|---|---|---|---|
| Setup's smoke test | fresh | 1,128 | 72,192 |
| **Benchmarked server** | **from cache** | **1,192** | **76,288** |
| Prediction | | 1,217 | ~78,000 |
| 004 A (BF16 weights) | from cache | 480 | 30,720 |

- **2.48× A's capacity, 2% under the prediction.** The 25-block gap isn't itemized: the weight
  memory line wasn't recorded.
- The compile-cache trap again: the fresh compile lost 64 blocks (0.56 GiB), close to 003's 0.66 GiB.
- Full requests that fit: 119 (10 blocks each).

### One request alone

| | BF16 weights (000) | FP8 weights | Change |
|---|---|---|---|
| Tokens/s | 16.7 | **29.8** | **1.78×** |
| Time per token | 60 ms | 34 ms | |

500 tokens in 16.78 s (`time`); the one full 10 s log window also read 29.8 tok/s, and the windows
add up to 500 tokens. **Inside the 29–31 prediction.** The weight file is 1.74× smaller and the
speed rose 1.78×: with one request the gain is fewer bytes read, which says nothing yet about
FP8 math.

### 256 requests at once

| | A: all BF16 (004) | C: FP8 KV cache (004) | **FP8 weights** | vs A |
|---|---|---|---|---|
| Duration | 190.2 s | 141.7 s | **131.6 s** | −31% |
| Output tokens/s | 673 | 903 | **972** | +45% |
| Peak output tokens/s | 1,590 | 2,048 | 2,048 | |
| TTFT p50 / p95 | 5.2 / 139.0 s | 5.2 / 9.6 s | 7.1 / 13.3 s | |
| TPOT p50 | 149.5 ms | 188.1 ms | 196.0 ms | +31% |
| ITL p50 / p99 | 88.8 / 567.6 ms | 90.7 / 566.0 ms | 131.8 / 827.2 ms | |
| E2E p50 / p95 | 122.8 / 187.8 s | 99.1 / 140.7 s | 104.6 / 131.4 s | −15% / −30% |
| Preemptions | 348 | 296 | **137** | −61% |
| Engine steps | 1,861 | 1,272 | **908** | −51% |
| Tokens per step | 86 | 126 | **177** | |
| Average step | 102.2 ms | 111.4 ms | **145.0 ms** | +42% |

Server counters, benchmark only (after − before): preemptions 137, prompt tokens 32,768, generated
128,000, steps 908, tokens 160,704. All 256 requests succeeded.

Result JSON: `results/bench/vllm-infqps-Qwen3-8B-FP8-20261221-185237.json` (in S3;
`scripts/pull-results.sh` copies it to the Mac).

## Explanation so far

**1. Capacity: as predicted.** 1,192 blocks ≥ 1,024 (256 requests × 4 blocks), so every request
starts at once and preemptions begin only after 256 tokens: 137, the fewest of any run so far, and
half the steps of A.

**2. Single request: as predicted.** Decode with one request is limited by reading the weights;
FP8 halves most of those bytes.

**3. Step time: prediction wrong (open).** 145 ms per step against A's 102 ms. Each step carries
about twice the tokens (177 vs 86), which explains some of it but not obviously all: with one request
a step is 34 ms, yet at 256 requests the peak (2,048 tok/s ≈ 125 ms per step) is the same as C's,
which reads twice the weight bytes. At large batches the cheaper weights stop helping.

**4. Prefill looks slower, not faster (open).** In C and here, all 256 requests start at t = 0, yet
the slowest first token took 13.3 s here against 9.6 s in C (TTFT p50 7.1 vs 5.2 s). Prefill is
mostly math, which is where FP8 tensor cores should help. A hint, not proof: C also differs in
attention backend and KV format.

**Suspects to check:** the L4's 72 W power cap lowering clocks under heavy math; the FP8 matrix
multiply kernel vLLM picks on sm89 (block-scaled FP8, possibly not using the FP8 cores the way
expected); the cost of quantizing activations every step; run-to-run noise (one run only).

**5. Overall:** total time and E2E p95 both −30% against A; against the FP8 KV cache (C), −7%,
within noise.

## Next (next session)
- Rerun the same benchmark with `nvidia-smi dmon -s puc -d 1` in another shell: power, clocks and
  utilization during prefill and decode, and a second run for noise.
- Record the startup memory lines (weights, peak activations) to close the 25-block gap.
- Find which FP8 GEMM kernel vLLM 0.35 uses for block-scaled FP8 on sm89.
- Later: FP8 weights + FP8 KV cache together.
