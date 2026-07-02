#pragma once
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <vector>

namespace metrics {

using Clock = std::chrono::steady_clock;
using TimePoint = Clock::time_point;

inline double ms_between(TimePoint a, TimePoint b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// Per-request timing. enqueue_time/start_time are set by the server;
// first_token_time/end_time and the token counts are set during generation.
struct RequestMetrics {
    TimePoint enqueue_time{};      // when the caller submitted
    TimePoint start_time{};        // when a worker picked it up
    TimePoint first_token_time{};  // when the first token was produced
    TimePoint end_time{};          // when generation finished
    std::size_t prompt_tokens = 0;
    std::size_t gen_tokens = 0;

    double queue_wait_ms() const { return ms_between(enqueue_time, start_time); }
    double ttft_ms() const { return ms_between(start_time, first_token_time); }
    double gen_ms() const { return ms_between(first_token_time, end_time); }
    double total_ms() const { return ms_between(start_time, end_time); }

    double tokens_per_sec() const {
        double s = gen_ms() / 1000.0;
        return s > 0.0 ? static_cast<double>(gen_tokens) / s : 0.0;
    }
    // Mean inter-token latency (gap between successive generated tokens).
    double itl_mean_ms() const {
        return gen_tokens > 1 ? gen_ms() / static_cast<double>(gen_tokens - 1) : 0.0;
    }
};

// Linear-interpolated percentile over a copy of the samples.
inline double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = p / 100.0 * static_cast<double>(v.size() - 1);
    std::size_t lo = static_cast<std::size_t>(idx);
    std::size_t hi = std::min(lo + 1, v.size() - 1);
    double frac = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

// Server-wide aggregate for a benchmark run.
struct AggregateStats {
    std::size_t n_requests = 0;
    std::size_t total_gen_tokens = 0;
    double wall_ms = 0.0;
    double aggregate_tps = 0.0;  // total generated tokens / wall-clock time
    double ttft_p50 = 0.0;
    double ttft_p95 = 0.0;
    double itl_mean = 0.0;
    double queue_wait_p50 = 0.0;

    static AggregateStats from(const std::vector<RequestMetrics>& m, double wall_ms) {
        AggregateStats s;
        s.n_requests = m.size();
        s.wall_ms = wall_ms;
        std::vector<double> ttft, itl, qwait;
        ttft.reserve(m.size());
        itl.reserve(m.size());
        qwait.reserve(m.size());
        double itl_sum = 0.0;
        for (const auto& r : m) {
            s.total_gen_tokens += r.gen_tokens;
            ttft.push_back(r.ttft_ms());
            itl.push_back(r.itl_mean_ms());
            itl_sum += r.itl_mean_ms();
            qwait.push_back(r.queue_wait_ms());
        }
        s.ttft_p50 = percentile(ttft, 50);
        s.ttft_p95 = percentile(ttft, 95);
        s.queue_wait_p50 = percentile(qwait, 50);
        s.itl_mean = m.empty() ? 0.0 : itl_sum / static_cast<double>(m.size());
        double wall_s = wall_ms / 1000.0;
        s.aggregate_tps =
            wall_s > 0.0 ? static_cast<double>(s.total_gen_tokens) / wall_s : 0.0;
        return s;
    }

    void print() const {
        std::printf("\n=== Aggregate over %zu request(s) ===\n", n_requests);
        std::printf("  Wall time:            %.1f ms\n", wall_ms);
        std::printf("  Total gen tokens:     %zu\n", total_gen_tokens);
        std::printf("  Aggregate throughput: %.1f tok/s\n", aggregate_tps);
        std::printf("  TTFT p50 / p95:       %.1f / %.1f ms\n", ttft_p50, ttft_p95);
        std::printf("  ITL mean:             %.2f ms/token\n", itl_mean);
        std::printf("  Queue wait p50:       %.1f ms\n", queue_wait_p50);
    }
};

}  // namespace metrics
