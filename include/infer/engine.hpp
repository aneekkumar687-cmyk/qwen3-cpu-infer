#pragma once

#include "infer/backend.hpp"
#include "infer/kv_cache.hpp"
#include "infer/model.hpp"
#include "infer/profiler.hpp"

#include <cstdint>
#include <memory>
#include <random>
#include <span>
#include <vector>

namespace infer {

struct SamplingParams {
    float temperature = 0.0f; // 0.0 = deterministic greedy argmax
    float top_p = 1.0f;       // Nucleus sampling threshold (used if temperature > 0)
    std::uint64_t seed = 42;
};

struct GenerationStats {
    std::uint32_t prompt_tokens = 0;
    std::uint32_t generated_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;

    [[nodiscard]] double prefill_tok_per_s() const noexcept {
        return prefill_ms > 0.0 ? (1000.0 * prompt_tokens) / prefill_ms : 0.0;
    }
    [[nodiscard]] double decode_tok_per_s() const noexcept {
        return decode_ms > 0.0 ? (1000.0 * generated_tokens) / decode_ms : 0.0;
    }
};

/// End-to-end Qwen3 CPU inference engine with pre-allocated scratch buffers,
/// KV cache, per-operator profiling, and greedy / top-p sampling.
class InferenceEngine {
public:
    InferenceEngine(
        const Qwen3Model& model,
        std::unique_ptr<ComputeBackend> backend,
        std::uint32_t max_seq_len = 2048,
        bool enable_profiler = false);

    /// Run a single token forward pass at sequence position `pos`.
    /// Populates and returns a span over the raw output logits [vocab_size].
    std::span<const float> forward_token(std::int32_t token_id, std::uint32_t pos);

    /// Prefill a sequence of prompt tokens (fills KV cache) and return logits after the last token.
    std::span<const float> prefill(const std::vector<std::int32_t>& prompt_tokens);

    /// Sample the next token id from `logits`.
    [[nodiscard]] std::int32_t sample(std::span<const float> logits, const SamplingParams& params);

    /// Greedy argmax helper (useful for testing and KL checks).
    [[nodiscard]] static std::int32_t argmax(std::span<const float> logits) noexcept;

    [[nodiscard]] std::uint32_t max_seq_len() const noexcept { return max_seq_len_; }
    [[nodiscard]] const KVCache& kv_cache() const noexcept { return kv_; }
    [[nodiscard]] const Profiler& profiler() const noexcept { return profiler_; }
    [[nodiscard]] Profiler& profiler() noexcept { return profiler_; }

private:
    const Qwen3Model& model_;
    std::unique_ptr<ComputeBackend> backend_;
    std::uint32_t max_seq_len_ = 0;

    RoPETable rope_;
    KVCache kv_;
    Profiler profiler_;
    std::mt19937_64 rng_{42};

    // Pre-allocated activation scratch buffers (zero heap allocations during inference).
    std::vector<float> x_;
    std::vector<float> xb_;
    std::vector<float> xb2_;
    std::vector<float> q_;
    std::vector<float> k_;
    std::vector<float> v_;
    std::vector<float> attn_out_;
    std::vector<float> attn_scores_;
    std::vector<float> gate_;
    std::vector<float> up_;
    std::vector<float> h_;
    std::vector<float> logits_;
    std::vector<std::pair<float, std::int32_t>> top_p_buf_;
};

} // namespace infer
