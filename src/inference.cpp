#include "inference.hpp"

#include <stdexcept>
#include <vector>
#include <cstdint>   // uint32_t
#include <functional>   // std::function
#include <string>   // std::string

// ============================================================================
// This is the ONLY translation unit that talks to llama.cpp.
//
// The llama.cpp C API changes often. If the build breaks here, reconcile the
// calls below against the headers in the release you pinned (llama.h). Every
// call that has been renamed at least once upstream is flagged [API-DRIFT]
// with its previous name, so fixing drift is a quick find-and-replace.
// ============================================================================
#include "llama.h"

namespace inference {

void backend_init() { llama_backend_init(); }
void backend_free() { llama_backend_free(); }

// ---------------------------------------------------------------- Model -----
Model::Model(const std::string& path, int n_gpu_layers) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;

    // [API-DRIFT] older name: llama_load_model_from_file
    llama_model* m = llama_model_load_from_file(path.c_str(), mparams);
    if (!m) throw std::runtime_error("failed to load model: " + path);
    model_ = m;

    // [API-DRIFT] older API had no vocab handle; tokenize/detokenize took the
    // model directly. Newer API routes them through const llama_vocab*.
    vocab_ = const_cast<llama_vocab*>(llama_model_get_vocab(m));
}

Model::~Model() {
    // [API-DRIFT] older name: llama_free_model
    if (model_) llama_model_free(static_cast<llama_model*>(model_));
}

// -------------------------------------------------------------- Context -----
Context::Context(const Model& model, const ContextParams& cparams,
                 const GenParams& gparams)
    : model_(model), cparams_(cparams), gparams_(gparams) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(cparams.n_ctx);
    cp.n_threads = cparams.n_threads;
    cp.n_threads_batch = cparams.n_threads;

    // [API-DRIFT] older name: llama_new_context_with_model
    llama_context* ctx =
        llama_init_from_model(static_cast<llama_model*>(model_.handle()), cp);
    if (!ctx) throw std::runtime_error("failed to create llama context");
    ctx_ = ctx;

    // Build the sampler chain. Greedy is the default for reproducible benchmarks.
    llama_sampler* smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (gparams.greedy) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(smpl, llama_sampler_init_top_k(gparams.top_k));
        llama_sampler_chain_add(smpl, llama_sampler_init_top_p(gparams.top_p, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(gparams.temp));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(gparams.seed));
    }
    smpl_ = smpl;
}

Context::~Context() {
    if (smpl_) llama_sampler_free(static_cast<llama_sampler*>(smpl_));
    if (ctx_) llama_free(static_cast<llama_context*>(ctx_));
}

std::string Context::generate(const std::string& prompt,
                              const std::function<void(const std::string&)>& on_token,
                              metrics::RequestMetrics& m) {
    auto* ctx = static_cast<llama_context*>(ctx_);
    auto* smpl = static_cast<llama_sampler*>(smpl_);
    auto* vocab = static_cast<const llama_vocab*>(model_.vocab());

    // --- tokenize the prompt (two-pass: query length, then fill) ---
    int n_est = static_cast<int>(prompt.size()) + 16;
    std::vector<llama_token> tokens(n_est);
    int n_tok = llama_tokenize(vocab, prompt.c_str(), static_cast<int>(prompt.size()),
                               tokens.data(), n_est,
                               /*add_special*/ true, /*parse_special*/ true);
    if (n_tok < 0) {
        tokens.resize(-n_tok);
        n_tok = llama_tokenize(vocab, prompt.c_str(), static_cast<int>(prompt.size()),
                               tokens.data(), static_cast<int>(tokens.size()), true, true);
    }
    if (n_tok <= 0) throw std::runtime_error("tokenization produced no tokens");
    tokens.resize(n_tok);
    m.prompt_tokens = static_cast<std::size_t>(n_tok);

    // --- prefill: decode the whole prompt in one batch ---
    llama_batch batch = llama_batch_get_one(tokens.data(), static_cast<int>(tokens.size()));
    if (llama_decode(ctx, batch) != 0)
        throw std::runtime_error("llama_decode failed on prompt (context too small?)");

    std::string out;
    bool first = true;
    char piece_buf[512];

    for (int i = 0; i < gparams_.n_predict; ++i) {
        // The chain samples and accepts the token internally.
        llama_token id = llama_sampler_sample(smpl, ctx, -1);

        // [API-DRIFT] older names: llama_token_is_eog, or compare to llama_token_eos
        if (llama_vocab_is_eog(vocab, id)) break;

        int n = llama_token_to_piece(vocab, id, piece_buf, sizeof(piece_buf),
                                     /*lstrip*/ 0, /*special*/ true);
        if (n < 0) throw std::runtime_error("llama_token_to_piece failed");

        if (first) {
            m.first_token_time = metrics::Clock::now();
            first = false;
        }
        std::string piece(piece_buf, static_cast<std::size_t>(n));
        out += piece;
        if (on_token) on_token(piece);
        ++m.gen_tokens;

        // Feed the new token back in to advance the context for the next step.
        llama_batch b = llama_batch_get_one(&id, 1);
        if (llama_decode(ctx, b) != 0)
            throw std::runtime_error("llama_decode failed during generation");
    }

    m.end_time = metrics::Clock::now();
    if (first) m.first_token_time = m.end_time;  // produced nothing
    return out;
}

}  // namespace inference
