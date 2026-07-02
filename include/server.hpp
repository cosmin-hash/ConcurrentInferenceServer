#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <future>
#include <string>
#include <thread>
#include <vector>

#include "bounded_queue.hpp"
#include "inference.hpp"
#include "metrics.hpp"

namespace server {

struct Result {
    std::string text;
    metrics::RequestMetrics metrics;
    bool ok = true;
    std::string error;
};

// A worker-pool inference server. One shared read-only Model; each worker owns
// its own decoding Context. Requests flow through a bounded queue (backpressure).
class InferenceServer {
public:
    InferenceServer(inference::Model& model,
                    int n_workers,
                    std::size_t queue_capacity,
                    inference::ContextParams cparams,
                    inference::GenParams gparams);
    ~InferenceServer();

    // Blocking submit: waits for a free queue slot. Returns a future result.
    std::future<Result> submit(std::string prompt,
                               std::function<void(const std::string&)> on_token = {});

    // Backpressure submit: returns false immediately if the queue is full.
    bool try_submit(std::string prompt,
                    std::future<Result>& out_future,
                    std::function<void(const std::string&)> on_token = {});

    void shutdown();
    std::size_t queue_depth() const { return queue_.size(); }

private:
    struct Job {
        std::uint64_t id = 0;
        std::string prompt;
        std::function<void(const std::string&)> on_token;
        metrics::TimePoint enqueue_time;
        std::promise<Result> promise;
    };

    void worker_loop(int worker_index);

    inference::Model& model_;
    int n_workers_;
    inference::ContextParams cparams_;
    inference::GenParams gparams_;
    BoundedQueue<Job> queue_;
    std::vector<std::thread> workers_;
    std::atomic<std::uint64_t> next_id_{0};
    std::atomic<bool> shutdown_{false};
};

}  // namespace server
