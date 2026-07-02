#pragma once
#include <cstdint>
#include <functional>
#include <string>

#include "metrics.hpp"

// This header intentionally does NOT include llama.h. All llama.cpp types are
// held as opaque void* and cast inside inference.cpp, so the rest of the code
// base never depends on the (frequently-changing) llama.cpp headers.
namespace inference {

void backend_init();
void backend_free();

struct GenParams {
    int n_predict = 128;
    bool greedy = true;      // greedy is deterministic -> stable benchmarks
    float temp = 0.8f;
    float top_p = 0.95f;
    int top_k = 40;
    uint32_t seed = 0xDEADBEEFu;
};

struct ContextParams {
    int n_ctx = 4096;
    int n_threads = 4;  // llama compute threads per context
};

// Loads a model once. The model is read-only after load and is shared across
// all worker contexts.
class Model {
public:
    explicit Model(const std::string& path, int n_gpu_layers = 0);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    void* handle() const { return model_; }  // llama_model*
    void* vocab() const { return vocab_; }    // const llama_vocab*

private:
    void* model_ = nullptr;
    void* vocab_ = nullptr;
};

// One decoding context. NOT thread-safe: each worker thread owns exactly one.
class Context {
public:
    Context(const Model& model, const ContextParams& cparams, const GenParams& gparams);
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    // Runs a full generation for `prompt`. `on_token` (if set) is invoked for
    // each detokenized piece as it is produced. Fills the token counts and the
    // first_token_time/end_time fields of `m` (the caller sets enqueue/start).
    std::string generate(const std::string& prompt,
                         const std::function<void(const std::string&)>& on_token,
                         metrics::RequestMetrics& m);

private:
    const Model& model_;
    ContextParams cparams_;
    GenParams gparams_;
    void* ctx_ = nullptr;   // llama_context*
    void* smpl_ = nullptr;  // llama_sampler*
};

}  // namespace inference
