# ConcurrentInferenceServer

A multithreaded C++20 inference-serving layer over [llama.cpp](https://github.com/ggml-org/llama.cpp): a bounded, thread-safe request queue with backpressure, a worker pool of independent decoding contexts, live token streaming, and per-request inference instrumentation (TTFT, inter-token latency, throughput).

## What this is / isn't

- **Compute kernel:** llama.cpp / ggml, unmodified, linked as a subproject.
- **This project:** the concurrent *serving* layer around it — request scheduling, a bounded queue with an explicit backpressure policy, a worker pool where each thread owns its own `llama_context`, deterministic cooperative shutdown, and production-style inference metrics.

The point is the systems engineering, not the model. No tensor math is reimplemented.

## Benchmarks

**Model:** Qwen2.5-1.5B-Instruct (1.54 B params), three quant levels from the same
repo. **Hardware:** Intel i7-9700F (8 cores / 8 threads, AVX2), 64 GB RAM,
NVIDIA RTX 2060 SUPER (8 GB), Windows 10 / MSVC. **Workload:** 16 requests ×
128 tokens each, greedy sampling. On CPU the total compute-thread budget is held
constant at 8 (workers × threads = 8) so the rows are apples-to-apples.

### CPU (AVX2)

| Quant  | Model RAM         | Workers×Threads | Aggregate tok/s | TTFT p50   | TTFT p95   | ITL mean    |
|--------|-------------------|-----------------|-----------------|------------|------------|-------------|
| Q4_K_M | 0.91 GB (935 MiB) | 1×8             | 21.2            | 150.8 ms   | 220.9 ms   | 46.2 ms/tok |
|        |                   | 2×4             | 25.0            | 273.1 ms   | 375.4 ms   | 78.5 ms/tok |
|        |                   | 4×2             | **26.8**        | 504.2 ms   | 567.5 ms   | 144.2 ms/tok|
|        |                   | 8×1             | 26.4            | 1096.1 ms  | 1109.4 ms  | 269.3 ms/tok|
| Q8_0   | 1.53 GB (1565 MiB)| 1×8             | 15.2            | 168.5 ms   | 254.8 ms   | 65.0 ms/tok |
|        |                   | 2×4             | 16.6            | 306.4 ms   | 389.0 ms   | 119.2 ms/tok|
|        |                   | 4×2             | 17.3            | 593.8 ms   | 786.2 ms   | 222.5 ms/tok|
|        |                   | 8×1             | **17.4**        | 1301.4 ms  | 1404.7 ms  | 439.8 ms/tok|
| F16    | 2.88 GB (2945 MiB)| 1×8             | 8.5             | 223.5 ms   | 343.3 ms   | 116.9 ms/tok|
|        |                   | 2×4             | 8.8             | 428.4 ms   | 619.8 ms   | 226.6 ms/tok|
|        |                   | 4×2             | **9.4**         | 565.0 ms   | 932.9 ms   | 424.4 ms/tok|
|        |                   | 8×1             | 9.3             | 697.3 ms   | 1030.3 ms  | 842.5 ms/tok|

_(Model RAM is the reported weight buffer; add ~0.4 GB per worker for KV cache +
compute buffers at `--n-ctx 4096`. Bold = best aggregate throughput per quant.)_

### GPU (CUDA, RTX 2060 SUPER, `--gpu-layers 99`) — _pending CUDA build_

| Quant  | Workers | Aggregate tok/s | TTFT p50   | TTFT p95   | ITL mean    |
|--------|---------|-----------------|------------|------------|-------------|
| Q4_K_M | 1       | _pending_       | _pending_  | _pending_  | _pending_   |
| Q4_K_M | 2       | _pending_       | _pending_  | _pending_  | _pending_   |
| Q4_K_M | 4       | _pending_       | _pending_  | _pending_  | _pending_   |

**Interpretation (CPU).** *Quantization* dominates throughput: Q4_K_M sustains
~2.8× the tokens/sec of F16 (26.8 vs 9.4 peak) at under a third of the memory
(0.91 vs 2.88 GB), with Q8_0 sitting in between (~17 tok/s, 1.53 GB). CPU decode
is memory-bandwidth-bound — every token streams the entire weight set, so fewer
bytes per weight translates almost linearly into more tokens/sec, making Q4_K_M
the clear default for CPU serving. *Worker scaling* is deliberately modest here:
with the thread budget pinned at 8, adding workers only overlaps each other's
memory stalls, so aggregate throughput creeps up ~25% from 1→4 workers (21→27
tok/s on Q4_K_M) and then flattens/dips at 8 — the workers are dividing the same
cores and the same memory bus, so there is no linear speedup to be had. What does
change sharply is per-request latency: TTFT p50 climbs from ~150 ms to ~1100 ms
and ITL from 46 to 269 ms/token as workers go 1→8, because each request now runs
on fewer threads and contends for the bus. The lesson: on a fixed CPU budget,
concurrency buys throughput *stability* and better core utilization, not
scaling, and it trades latency to get it.

**Interpretation (GPU).** _Pending the CUDA build/sweep — see below._

## Build (Windows / MSVC)

Requires CMake 3.21+, a C++20 MSVC toolchain, and Git.

```powershell
# 1. Pin a llama.cpp release tag in CMakeLists.txt (GIT_TAG), then:
cmake -B build
cmake --build build --config Release --parallel
```

The first configure clones and builds llama.cpp (a few minutes). The resulting
`llama`/`ggml` DLLs are copied next to the executable automatically.

Linux/macOS build identically (`cmake -B build && cmake --build build`).

## Get a model

Download any GGUF model into `models/` (git-ignored). A small (1–3B) instruct
model in a few quant levels is ideal for benchmarking:

```
models/
  model-Q4_K_M.gguf
  model-Q8_0.gguf
  model-F16.gguf
```

## Run

**Single request, streamed live (Milestone 1):**

```powershell
.\build\Release\inference_server.exe --model models\model-Q4_K_M.gguf `
  --prompt "Explain what a mutex is." --n-predict 128
```

**Concurrent load, aggregate stats (Milestone 2):**

```powershell
.\build\Release\inference_server.exe --model models\model-Q4_K_M.gguf `
  --workers 4 --requests 16 --n-predict 128
```

Run `--help` for all options.

## Benchmarking

Sweep concurrency and quantization to fill the table above:

```powershell
foreach ($w in 1,2,4,8) {
  .\build\Release\inference_server.exe --model models\model-Q4_K_M.gguf `
    --workers $w --requests ($w * 4) --n-predict 128
}
```

Repeat per quant level. Aggregate throughput is total generated tokens over
wall-clock time; TTFT/ITL are reported per request and summarized as p50/p95.

## Design notes

- **One model, many contexts.** The `llama_model` is loaded once and shared
  read-only. Each worker owns its own `llama_context` — contexts are not safe
  to share across threads for decode.
- **Backpressure.** The bounded queue offers `push()` (block until a slot frees)
  and `try_push()` (reject-when-full). The server uses blocking submit by
  default; `try_submit()` exposes the reject path for an HTTP front end.
- **Shutdown.** `close()` on the queue wakes all workers; each drains then exits;
  `shutdown()` joins them. No detached threads.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full picture.

## Roadmap

- [ ] OpenAI-compatible HTTP endpoint (`/v1/chat/completions`, SSE streaming)
- [ ] Continuous / in-flight batching (decode multiple sequences per step)
- [ ] Prefix / KV-cache reuse for a shared system prompt
- [ ] `/metrics` endpoint (Prometheus text format)

## Terms

TTFT (time to first token), ITL (inter-token latency), continuous batching,
KV-cache, quantization (GGUF: Q4_K_M / Q8_0 / F16).
