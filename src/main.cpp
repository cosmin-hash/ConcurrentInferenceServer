#include <cstdio>
#include <cstdlib>
#include <future>
#include <string>
#include <vector>

#include "inference.hpp"
#include "metrics.hpp"
#include "server.hpp"

namespace {

struct Args {
    std::string model;
    std::string prompt = "Explain what a mutex is, in one short paragraph.";
    int n_predict = 128;
    int n_workers = 1;
    int requests = 1;
    std::size_t queue_capacity = 64;
    int n_ctx = 4096;
    int n_threads = 4;
    int n_gpu_layers = 0;
    bool greedy = true;
};

void print_usage(const char* prog) {
    std::printf("Usage: %s --model <path.gguf> [options]\n"
                "  --model PATH        GGUF model file (required)\n"
                "  --prompt STR        prompt text\n"
                "  --n-predict N       max tokens to generate (default 128)\n"
                "  --workers N         worker threads / contexts (default 1)\n"
                "  --requests N        concurrent requests to fire (default 1)\n"
                "  --queue-capacity N  bounded queue capacity (default 64)\n"
                "  --n-ctx N           context size per worker (default 4096)\n"
                "  --threads N         llama threads per context (default 4)\n"
                "  --gpu-layers N      layers offloaded to GPU (default 0 = CPU)\n"
                "  --sampling MODE     'greedy' (default) or 'dist'\n"
                "  --help\n"
                "\n"
                "  requests<=1 : single request, tokens streamed live (Milestone 1)\n"
                "  requests>1  : N concurrent requests, aggregate stats (Milestone 2)\n",
                prog);
}

bool parse_args(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (k == "--model") a.model = next("--model");
        else if (k == "--prompt") a.prompt = next("--prompt");
        else if (k == "--n-predict") a.n_predict = std::atoi(next("--n-predict"));
        else if (k == "--workers") a.n_workers = std::atoi(next("--workers"));
        else if (k == "--requests") a.requests = std::atoi(next("--requests"));
        else if (k == "--queue-capacity")
            a.queue_capacity = static_cast<std::size_t>(std::atoll(next("--queue-capacity")));
        else if (k == "--n-ctx") a.n_ctx = std::atoi(next("--n-ctx"));
        else if (k == "--threads") a.n_threads = std::atoi(next("--threads"));
        else if (k == "--gpu-layers") a.n_gpu_layers = std::atoi(next("--gpu-layers"));
        else if (k == "--sampling") a.greedy = (std::string(next("--sampling")) == "greedy");
        else if (k == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "unknown arg: %s\n", k.c_str());
            return false;
        }
    }
    if (a.model.empty()) {
        std::fprintf(stderr, "error: --model is required\n\n");
        print_usage(argv[0]);
        return false;
    }
    return true;
}

}   // namespace

int main(int argc, char** argv) {
    Args a;
    if (!parse_args(argc, argv, a)) return 2;

    inference::backend_init();
    int rc = 0;
    try {
        inference::Model model(a.model, a.n_gpu_layers);

        inference::ContextParams cparams;
        cparams.n_ctx = a.n_ctx;
        cparams.n_threads = a.n_threads;

        inference::GenParams gparams;
        gparams.n_predict = a.n_predict;
        gparams.greedy = a.greedy;

        server::InferenceServer srv(model, a.n_workers, a.queue_capacity, cparams, gparams);

        if (a.requests <= 1) {
            // ---- Milestone 1: single request, stream tokens as produced ----
            std::printf("--- streaming response ---\n");
            auto fut = srv.submit(a.prompt, [](const std::string& piece) {
                std::fputs(piece.c_str(), stdout);
                std::fflush(stdout);
            });
            server::Result r = fut.get();
            std::printf("\n--- done ---\n");
            if (!r.ok) std::fprintf(stderr, "generation error: %s\n", r.error.c_str());
            std::printf("prompt tokens: %zu | gen tokens: %zu\n", r.metrics.prompt_tokens,
                        r.metrics.gen_tokens);
            std::printf("TTFT: %.1f ms | ITL mean: %.2f ms/tok | throughput: %.1f tok/s\n",
                        r.metrics.ttft_ms(), r.metrics.itl_mean_ms(), r.metrics.tokens_per_sec());
        } else {
            // ---- Milestone 2: fire N concurrent requests, then aggregate ----
            std::printf("Firing %d concurrent requests across %d worker(s)...\n", a.requests, a.n_workers);
            std::vector<std::future<server::Result>> futs;
            futs.reserve(static_cast<std::size_t>(a.requests));

            auto wall_start = metrics::Clock::now();
            for (int i = 0; i < a.requests; ++i)
                futs.push_back(srv.submit(a.prompt));   // no-op token callback

            std::vector<metrics::RequestMetrics> all;
            all.reserve(static_cast<std::size_t>(a.requests));
            for (auto& f : futs) {
                server::Result r = f.get();
                if (!r.ok) std::fprintf(stderr, "req error: %s\n", r.error.c_str());
                all.push_back(r.metrics);
            }
            auto wall_end = metrics::Clock::now();

            metrics::AggregateStats::from(all, metrics::ms_between(wall_start, wall_end)).print();
        }

        srv.shutdown();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fatal: %s\n", e.what());
        rc = 1;
    }

    inference::backend_free();
    return rc;
}
