#pragma once

#include "infer/gguf.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace infer {

/// Architectural hyperparameters for a Qwen3 (or compatible GQA+QK-Norm+SwiGLU) model.
struct ModelConfig {
    std::string architecture = "qwen3";
    std::uint32_t vocab_size = 0;
    std::uint32_t context_length = 4096;
    std::uint32_t embedding_length = 0; // d_model
    std::uint32_t feed_forward_length = 0; // d_ff
    std::uint32_t num_layers = 0;
    std::uint32_t num_heads = 0;
    std::uint32_t num_kv_heads = 0;
    std::uint32_t head_dim = 0;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    bool tie_word_embeddings = true;

    [[nodiscard]] std::uint32_t q_dim() const noexcept { return num_heads * head_dim; }
    [[nodiscard]] std::uint32_t kv_dim() const noexcept { return num_kv_heads * head_dim; }
    [[nodiscard]] std::uint32_t kv_group_size() const noexcept {
        return num_kv_heads > 0 ? num_heads / num_kv_heads : 1;
    }
};

/// Non-owning zero-copy view of a model weight tensor inside the GGUF mmap.
struct TensorView {
    const std::byte* data = nullptr;
    GGMLType type = GGMLType::F32;
    std::uint64_t rows = 0; // Outer dimension (output features)
    std::uint64_t cols = 0; // Inner dimension (input features)

    [[nodiscard]] bool valid() const noexcept { return data != nullptr; }
    [[nodiscard]] std::uint64_t numel() const noexcept { return rows * cols; }
};

struct LayerWeights {
    TensorView attn_norm;    // [d_model]
    TensorView wq;           // [q_dim, d_model]
    TensorView wk;           // [kv_dim, d_model]
    TensorView wv;           // [kv_dim, d_model]
    TensorView wo;           // [d_model, q_dim]
    TensorView attn_q_norm;  // [head_dim] (Qwen3 QK-Norm; optional)
    TensorView attn_k_norm;  // [head_dim] (Qwen3 QK-Norm; optional)

    TensorView ffn_norm;     // [d_model]
    TensorView w_gate;       // [d_ff, d_model]
    TensorView w_up;         // [d_ff, d_model]
    TensorView w_down;       // [d_model, d_ff]
};

/// Complete Qwen3 model backed by zero-copy views into a GGUFFile.
struct Qwen3Model {
    ModelConfig config;
    TensorView token_embd;   // [vocab_size, d_model]
    TensorView output_norm;  // [d_model]
    TensorView output_head;  // [vocab_size, d_model] (aliases token_embd if tied)
    std::vector<LayerWeights> layers;

    static Qwen3Model from_gguf(const GGUFFile& gguf);

    [[nodiscard]] std::size_t total_parameters() const noexcept;
    [[nodiscard]] std::size_t total_weight_bytes() const noexcept;
    void print_summary() const;
};

} // namespace infer
