# 001 · Latency percentiles under overload (256 requests)

*2026-12-13 · same box as [000](../000-batching-and-kv-cache/README.md)*

**Question:** What does each request actually experience (TTFT, time per token, end-to-end time,
p50 vs p95/p99) when far more requests arrive at once than the KV cache can hold? Is it better to
cap the batch so nothing gets preempted?

**Hypothesis + prediction:**
- KV capacity is 26,112 tokens and each request needs 128 + 500 = 628 tokens, so only ~41 requests
  fit fully. With 256 at once, expect heavy preemption and a long queue.
- Expect p95 TTFT to be far above p50, because late requests wait for earlier ones to free memory.
- Expect a typical step of about 81 ms, as at 128 requests in 000.
- Capping at 40 requests (no preemption): expected to *improve* throughput by removing preemption
  waste. **Wrong**, see below.

## Setup
- Hardware / instance: g6.xlarge (us-east-1a), NVIDIA L4, 4 vCPU · same stack as 000
- Engine + version: vLLM 0.35.0, PyTorch 2.14.0+cu132
- Model + precision: Qwen/Qwen3-8B, BF16 weights, BF16 KV cache
- Three runs, each with the same benchmark command:

| Run | Server command | Server state |
|---|---|---|
| A · uncapped | `vllm serve Qwen/Qwen3-8B --max-model-len 8192` | same server as 000 (counters include 000) |
| B · capped at 40 | `vllm serve Qwen/Qwen3-8B --max-model-len 8192 --max-num-seqs 40` | fresh restart |
| C · uncapped again | `vllm serve Qwen/Qwen3-8B --max-model-len 8192` | fresh restart |

- Benchmark command (exact): random prompts of 128 tokens, exactly 500 output tokens, all 256 sent at t=0.
  ```bash
  vllm bench serve \
    --backend vllm \
    --model Qwen/Qwen3-8B \
    --dataset-name random \
    --random-input-len 128 \
    --random-output-len 500 \
    --ignore-eos \
    --num-prompts 256 \
    --request-rate inf \
    --percentile-metrics ttft,tpot,itl,e2el \
    --metric-percentiles 50,95,99 \
    --save-result --result-dir ~/inferlearn/results/bench
  ```
- How measured:
  - `vllm bench serve` times every streamed token on the client side.
  - Server counters from `curl -s localhost:8000/metrics` after each run.
  - During run C: `top -c -d 2` and `nvidia-smi dmon -s u -d 1`.
  - The result JSONs (per-request TTFTs etc.) are still on the instance's disk and not copied here.

## Results

### Benchmark summary

| | A · uncapped | B · capped at 40 | C · uncapped again |
|---|---|---|---|
| Duration | 215.9 s | **279.8 s** | 191.8 s |
| Output tokens/s, average | 593 | **458** | 667 |
| Output tokens/s, peak | 1,350 | 560 | 1,590 |
| Request throughput | 1.19 req/s | 0.92 req/s | 1.33 req/s |
| Preemptions (server) | ~376 | **0** | 333 |
| TTFT mean / p50 | 54.5 s / **5.3 s** | 112.0 s / **122.8 s** | 42.2 s / **5.2 s** |
| TTFT p95 / p99 | 143.9 s / 175.6 s | 245.7 s / 245.7 s | 146.5 s / 148.1 s |
| TPOT p50 / p95 / p99 | 137 / 247 / 262 ms | **80 / 81 / 81 ms** | 149 / 262 / 268 ms |
| ITL p50 / p95 / p99 | 86 / 204 / 518 ms | **78 / 84 / 85 ms** | 89 / 180 / 570 ms |
| E2E p50 / p95 | 128.9 s / 214.1 s | 163.1 s / 279.7 s | 124.0 s / 190.0 s |

All runs: 256/256 succeeded, 32,768 input tokens, 128,000 output tokens.
Reference point: one request alone takes 500 / 16.7 ≈ **30 s**.

### Server counters after each run

| Counter | A* | B | C |
|---|---|---|---|
| `num_preemptions_total` | 485 | 0 | 333 |
| `prompt_tokens_total` | 34,445 | 32,768 | 32,768 |
| `generation_tokens_total` | 232,532 | 128,000 | 128,000 |
| `iteration_tokens_total_sum` | not read | 160,768 | 160,768 |
| `iteration_tokens_total_count` (engine steps) | not read | 3,511 | 1,858 |
| Average time per step (duration ÷ steps) | | **79.7 ms** | **103.3 ms** |

\* Run A's server had also served all of 000, so its counters are cumulative:
- Generation: 500 × (1 + 16 + 64 + 128 + 256) = 232,500 (+32).
- Prompts: 209 curl requests × ~8 tokens + 32,768 ≈ 34,440.
- Preemptions: 485 − 109 from 000 ≈ **376 in run A**.
- Prefix cache: 34,445 queries, 64 hits.

Every client-side token count matches the server counters exactly.

Engine steps by size, snapshot partway through run B (`iteration_tokens_total` histogram):

| Tokens per step | Steps | What they are |
|---|---|---|
| ≤ 16 | 3 | startup and the benchmark's single test request |
| 33–64 | 534 | decode: 40 running requests × 1 token |
| 129–256 | 2 | small prefills |
| 1,025–2,048 | 6 | prompt prefill in chunks (40 × 128 = 5,120 tokens) |

### CPU and GPU during run C

| Process | CPU |
|---|---|
| `VLLM::EngineCore` (scheduler + GPU launches) | **101.5%** (one full core) |
| `vllm serve` (API server: HTTP, streaming, detokenize) | 5.5% |
| `vllm bench serve` (client) | 2.5% |

`nvidia-smi dmon`: `sm` = **100%** in every sample. `mem` = 100% in almost every sample, with
occasional dips to 59% and 80%.

## Explanation

**1. Past the KV cache's capacity, uncapped throughput is lower and noisy.**
At 128 requests (000), the server averaged ~900 tokens/s. At 256 it averaged 593 (A) and 667 (C).
Twice the work took about three times as long. Some GPU time goes to work that produces no
delivered tokens; the most likely cause is evicted requests rebuilding their KV cache (see open
questions).

**2. The same configuration gave 12% different throughput on two runs.**
Uncapped, which requests get evicted and when depends on tiny timing differences, and evictions
cascade. The stable numbers across A and C: p50 TTFT ~5 s, p95 TTFT ~145 s, ITL p50 86–89 ms, peak
~1,350–1,590 tokens/s. Average throughput and the tails moved. One run of an overloaded server is not a
measurement: repeat runs and report the spread. The capped run, with its fixed waves, is predictable.

**3. Uncapped TTFT is lopsided: the mean is 8–10× the median.**
128-token prompts need only 2 KV blocks each, so the scheduler started more than half the requests
within ~5 s. The rest waited until earlier requests finished and freed memory, the slowest for
~2.5 minutes. p50 alone (5 s) would have hidden this.

**4. ITL p50 shows the step time; the gap to TPOT measures stalls.**
- ITL p50 (86–89 ms uncapped) is the gap between tokens in a normal step.
- TPOT is a request's whole decode time divided by its tokens, so it includes time spent paused.
  Uncapped, p50 TPOT (137–149 ms) is far above ITL p50: a typical request was stalled for about a
  third to two fifths of its decode time.
- ITL p99 of 518–570 ms: single gaps of half a second or more, from preemption pauses and from steps
  carrying big prefills.
- Capped, TPOT p50 ≈ p99 ≈ 80 ms: no stalls at all.

**5. Capping at 40 removed preemption but lost more than it saved.**
The 256 requests ran in waves: 40 started together, generated 500 tokens in lockstep, finished
together, and the next 40 started.
- 256 / 40 = **7 waves** (6 full, the last with only 16 requests).
- Each wave ≈ 500 steps × ~80 ms ≈ **40 s**. 7 × 40 s ≈ **280 s**, the measured duration.
- Steps: 7 × 500 decode + ~11 prefill ≈ 3,511, the measured count.
- TTFT follows the waves: p50 of 123 s ≈ 3 waves waited; p95 of 246 s ≈ 6 waves.

Throughput ≈ requests running ÷ step time: 40 / 80 ms ≈ 500 tokens/s. Uncapped, 128+ requests ran at
~86 ms per step. Preemption wastes some of that, but less than running only 40. The cap of 40 was also
too cautious: it reserves a full 628 tokens per request, but requests only reach that size at the
very end. The best cap is somewhere between 40 and uncapped; the real limit is KV cache capacity.

**6. The GPU is the bottleneck, not the CPU.**
EngineCore sits at 100% of one core, but `sm` was 100% in every sample: a kernel was running at every
moment, with no idle gaps between steps. EngineCore's 100% is spin-waiting on the GPU (CUDA sync
busy-waits). The API server, which does the streaming, is nearly idle, so streaming is not a cost
either. `sm` = 100% means "never idle", not "all compute units busy". `mem` at 100% fits decode
being memory-bandwidth bound; the dips are likely prefill-heavy seconds, which are compute-bound.

**7. Small step-time differences across measuring methods are noise.**
The capped run's server-side step (79.7 ms with 40 requests) is slightly slower than 000's ~76 ms with
64 requests. 000's number came from 10 s log averages with different prompts and no streaming; 5% is
within the difference between methods. Not chased further.

**8. Measurement lesson: peak tokens/s is quantized.**
The client buckets tokens per 1-second window. The capped run's "peak 560" = 40 tokens × 14 steps in
one second, not a real faster step. Use duration ÷ step count for step time instead.

## Lessons in one line each
- Look at p50 and p95/p99 together: a mean far above the median means two groups of users.
- ITL p50 ≈ the engine's step time; the gap between TPOT and ITL measures stalls.
- Under overload the same config varies ~12% run to run: repeat runs before trusting a difference.
- Capping the batch trades throughput and TTFT for smooth streaming; at 40 the trade was bad
  (458 vs 593–667 tokens/s, p50 E2E 163 s vs 124–129 s).
- The KV cache sets the useful batch size, and the useful batch sets throughput.
- `nvidia-smi` sm 100% + EngineCore 100% CPU = GPU-bound with a spinning CPU, not a CPU bottleneck.
- A counter matching expectations with no preemption doesn't prove it would show preemption waste:
  test a detector where the effect exists.
- Server counters (`/metrics`) and client numbers should add up exactly; check them every run.

## Open questions
- **Is a preempted request recomputed?** Run C had 333 preemptions, yet prompt, generation and
  iteration token counters all show zero extra tokens. Either:
  - (a) vLLM 0.35 doesn't recompute (e.g. it keeps or moves the evicted KV cache), or
  - (b) these counters count tokens as bookkeeping (each prompt once, each output token once), so
    recomputed work is invisible.

  Hint for recompute: the average step in run C was 103 ms vs 86–89 ms for a normal decode step, so
  many steps were heavier. Next: read vLLM 0.35's source on the box:
  ```bash
  VLLM=$(~/vllm-venv/bin/python -c 'import vllm,os;print(os.path.dirname(vllm.__file__))')
  grep -rn "iteration_tokens" $VLLM/v1/metrics/ | head
  grep -rn "num_prompt_tokens +=" $VLLM/v1/metrics/ | head
  grep -rn "def _preempt\|num_computed_tokens = 0\|RequestStatus.PREEMPTED" $VLLM/v1/core/sched/ | head -20
  ```
- How is uncapped TTFT split between the two groups? The result JSONs hold every request's TTFT.

## Next
- Settle the recompute question from the source (above).
- `--kv-cache-dtype fp8`: roughly double KV capacity (~52k tokens), so ~83 requests fit fully.
  Expect fewer preemptions and higher throughput at 256 requests.
- Sweep `--max-num-seqs` (e.g. 64, 96, 128) to find where throughput peaks, with 3 runs each.
- Realistic load: `--request-rate` (Poisson arrivals) instead of everything at t=0.
