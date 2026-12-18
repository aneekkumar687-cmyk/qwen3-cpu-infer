#pragma once

#include "infer/model.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infer {

/// Contiguous, cache-friendly KV cache for autoregressive decode.
/// Memory layout: [layer][pos][kv_head][head_dim]
/// Storing positions contiguously per layer minimizes TLB misses and matches
/// the sequential token-by-token scan during single-query decode attention.
class KVCache {
public:
    KVCache() = default;

    KVCache(std::uint32_t num_layers,
            std::uint32_t max_seq_len,
            std::uint32_t num_kv_heads,
            std::uint32_t head_dim)
        : num_layers_(num_layers),
          max_seq_len_(max_seq_len),
          num_kv_heads_(num_kv_heads),
          head_dim_(head_dim),
          kv_dim_(num_kv_heads * head_dim),
          k_buf_(static_cast<std::size_t>(num_layers) * max_seq_len * kv_dim_, 0.0f),
          v_buf_(static_cast<std::size_t>(num_layers) * max_seq_len * kv_dim_, 0.0f) {}

    static KVCache for_model(const ModelConfig& cfg, std::uint32_t max_seq_len) {
        return KVCache(cfg.num_layers, max_seq_len, cfg.num_kv_heads, cfg.head_dim);
    }

    void reset() noexcept {
        // Logical clear; values are overwritten before they are read.
    }

    [[nodiscard]] std::span<float> key_at(std::uint32_t layer, std::uint32_t pos) noexcept {
        return {k_buf_.data() + offset(layer, pos), kv_dim_};
    }

    [[nodiscard]] std::span<float> val_at(std::uint32_t layer, std::uint32_t pos) noexcept {
        return {v_buf_.data() + offset(layer, pos), kv_dim_};
    }

    [[nodiscard]] std::span<const float> key_at(
        std::uint32_t layer, std::uint32_t pos) const noexcept {
        return {k_buf_.data() + offset(layer, pos), kv_dim_};
    }

    [[nodiscard]] std::span<const float> val_at(
        std::uint32_t layer, std::uint32_t pos) const noexcept {
        return {v_buf_.data() + offset(layer, pos), kv_dim_};
    }

    [[nodiscard]] const float* layer_keys(std::uint32_t layer) const noexcept {
        return k_buf_.data() + static_cast<std::size_t>(layer) * max_seq_len_ * kv_dim_;
    }

    [[nodiscard]] const float* layer_vals(std::uint32_t layer) const noexcept {
        return v_buf_.data() + static_cast<std::size_t>(layer) * max_seq_len_ * kv_dim_;
    }

    [[nodiscard]] std::uint32_t num_layers() const noexcept { return num_layers_; }
    [[nodiscard]] std::uint32_t max_seq_len() const noexcept { return max_seq_len_; }
    [[nodiscard]] std::uint32_t num_kv_heads() const noexcept { return num_kv_heads_; }
    [[nodiscard]] std::uint32_t head_dim() const noexcept { return head_dim_; }
    [[nodiscard]] std::uint32_t kv_dim() const noexcept { return kv_dim_; }

    /// Total bytes allocated for both K and V buffers combined (FP32).
    [[nodiscard]] std::size_t bytes() const noexcept {
        return (k_buf_.size() + v_buf_.size()) * sizeof(float);
    }

    /// Analytic KV cache footprint formula: 2 * n_layers * seq_len * n_kv_heads * head_dim * elem_bytes.
    [[nodiscard]] static std::size_t estimate_bytes(
        const ModelConfig& cfg,
        std::uint32_t seq_len,
        std::size_t element_bytes = sizeof(float)) noexcept {
        return static_cast<std::size_t>(2) * cfg.num_layers * seq_len *
               cfg.num_kv_heads * cfg.head_dim * element_bytes;
    }

private:
    [[nodiscard]] std::size_t offset(std::uint32_t layer, std::uint32_t pos) const noexcept {
        return (static_cast<std::size_t>(layer) * max_seq_len_ + pos) * kv_dim_;
    }

    std::uint32_t num_layers_ = 0;
    std::uint32_t max_seq_len_ = 0;
    std::uint32_t num_kv_heads_ = 0;
    std::uint32_t head_dim_ = 0;
    std::uint32_t kv_dim_ = 0;
    std::vector<float> k_buf_;
    std::vector<float> v_buf_;
};

} // namespace infer
