#include "server.hpp"

#include <utility>
#include <functional>   // std::function
#include <optional>   // std::optional
#include <string>   // std::string

namespace server {

InferenceServer::InferenceServer(inference::Model& model, int n_workers,
                                 std::size_t queue_capacity,
                                 inference::ContextParams cparams,
                                 inference::GenParams gparams)
    : model_(model),
      n_workers_(n_workers),
      cparams_(cparams),
      gparams_(gparams),
      queue_(queue_capacity) {
    workers_.reserve(static_cast<std::size_t>(n_workers_));
    for (int i = 0; i < n_workers_; ++i)
        workers_.emplace_back([this, i] { worker_loop(i); });
}

InferenceServer::~InferenceServer() { shutdown(); }

std::future<Result> InferenceServer::submit(
    std::string prompt, std::function<void(const std::string&)> on_token) {
    Job job;
    job.id = next_id_.fetch_add(1);
    job.prompt = std::move(prompt);
    job.on_token = std::move(on_token);
    job.enqueue_time = metrics::Clock::now();
    std::future<Result> fut = job.promise.get_future();
    queue_.push(std::move(job));  // blocks if the queue is full
    return fut;
}

bool InferenceServer::try_submit(std::string prompt, std::future<Result>& out_future,
                                 std::function<void(const std::string&)> on_token) {
    Job job;
    job.id = next_id_.fetch_add(1);
    job.prompt = std::move(prompt);
    job.on_token = std::move(on_token);
    job.enqueue_time = metrics::Clock::now();
    out_future = job.promise.get_future();
    return queue_.try_push(std::move(job));  // false => rejected (backpressure)
}

void InferenceServer::worker_loop(int /*worker_index*/) {
    // Each worker constructs its own context on its own thread. llama_context
    // is not safe to share across threads for decode; the model is shared.
    inference::Context ctx(model_, cparams_, gparams_);

    while (true) {
        std::optional<Job> job_opt = queue_.pop();
        if (!job_opt) break;  // queue closed and drained -> exit
        Job job = std::move(*job_opt);

        Result r;
        r.metrics.enqueue_time = job.enqueue_time;
        r.metrics.start_time = metrics::Clock::now();
        try {
            r.text = ctx.generate(job.prompt, job.on_token, r.metrics);
            r.ok = true;
        } catch (const std::exception& e) {
            r.ok = false;
            r.error = e.what();
            auto now = metrics::Clock::now();
            if (r.metrics.first_token_time == metrics::TimePoint{})
                r.metrics.first_token_time = now;
            r.metrics.end_time = now;
        }
        job.promise.set_value(std::move(r));
    }
}

void InferenceServer::shutdown() {
    bool expected = false;
    if (!shutdown_.compare_exchange_strong(expected, true)) return;  // once
    queue_.close();
    for (auto& t : workers_)
        if (t.joinable()) t.join();
}

}  // namespace server
