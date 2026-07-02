# Architecture

## Overview

```
                         submit(prompt)                     future<Result>
   caller / bench  ──────────────────────►  InferenceServer  ──────────────►  caller
                                                   │
                                                   ▼
                                       ┌────────────────────────┐
                                       │   BoundedQueue<Job>     │  capacity N
                                       │  (mutex + 2 cond vars)  │  backpressure
                                       └────────────────────────┘
                                          │        │        │
                             pop()        │        │        │
                          ┌───────────────┘        │        └───────────────┐
                          ▼                        ▼                        ▼
                    ┌───────────┐            ┌───────────┐            ┌───────────┐
                    │ worker 0  │            │ worker 1  │    ...      │ worker M  │
                    │ own ctx   │            │ own ctx   │            │ own ctx   │
                    └───────────┘            └───────────┘            └───────────┘
                          │                        │                        │
                          └────────────┬───────────┴────────────────────────┘
                                       ▼
                          shared read-only  llama_model
                                       │
                                       ▼
                               llama.cpp / ggml
                             (compute kernel only)
```

## Threading model

- **Producer(s):** whoever calls `submit()` / `try_submit()`. Thread-safe.
- **Queue:** a single `BoundedQueue<Job>` guarded by one mutex and two condition
  variables (`not_empty`, `not_full`). This is the same bounded-buffer pattern
  used for the frame queue in QtOpenGLQuadPlayers, applied to inference requests.
- **Consumers:** `M` worker threads. Each constructs its own `llama_context`
  (and sampler) on its own thread and loops: `pop()` a job, generate, fulfill
  the job's `std::promise`.

## Why one context per worker

`llama_model` is immutable after load and is shared by reference across all
workers. `llama_context` holds the KV-cache and decode state and is **not**
safe to use from multiple threads concurrently, so each worker owns exactly one.
Worker count is therefore the real concurrency knob (bounded by memory: each
context allocates its own KV-cache).

## Backpressure

The queue is bounded. Two policies:

- `push()` blocks the producer until a slot frees (used by `submit()`).
- `try_push()` returns `false` immediately when full (used by `try_submit()`),
  which is the correct behavior for an HTTP front end that should return a
  "server busy" status rather than buffer unbounded work.

## Shutdown

`shutdown()` is idempotent (guarded by an atomic). It `close()`s the queue,
which wakes every blocked worker. Each worker drains any remaining queued jobs,
sees the closed-and-empty condition, and returns; `shutdown()` then joins them.
No thread is detached and no in-flight request is dropped silently.

## Instrumentation

Each `RequestMetrics` records four timestamps — enqueue, start (worker pickup),
first token, end — plus prompt/generated token counts. From these:

- **queue wait** = start − enqueue
- **TTFT** = first token − start
- **ITL mean** = (end − first token) / (generated − 1)
- **throughput** = generated tokens / (end − first token)

`AggregateStats` summarizes a run: aggregate throughput over wall-clock time,
TTFT p50/p95, mean ITL, and queue-wait p50.

## Module map

| File | Responsibility |
|------|----------------|
| `include/bounded_queue.hpp` | Generic bounded thread-safe queue + backpressure |
| `include/metrics.hpp` | Per-request timing + aggregate stats (header-only) |
| `include/inference.hpp` / `src/inference.cpp` | llama.cpp wrapper (the only TU that includes `llama.h`) |
| `include/server.hpp` / `src/server.cpp` | Worker pool, job dispatch, lifecycle |
| `src/main.cpp` | CLI, single-stream mode, concurrent benchmark mode |
