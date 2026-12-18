#pragma once

#include "infer/model.hpp"

#include <bit>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace infer {

/// Exact bit-level conversion from IEEE 754 BF16 (top 16 bits of FP32) to FP32.
[[nodiscard]] inline float bf16_to_f32(std::uint16_t bf16) noexcept {
    const std::uint32_t bits = static_cast<std::uint32_t>(bf16) << 16;
    return std::bit_cast<float>(bits);
}

/// Truncating conversion from FP32 to BF16 (suitable for synthetic test fixtures).
[[nodiscard]] inline std::uint16_t f32_to_bf16(float value) noexcept {
    return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16);
}

/// Software conversion from IEEE 754 binary16 (FP16) to FP32.
[[nodiscard]] float fp16_to_f32(std::uint16_t h) noexcept;

/// Precomputed Rotary Position Embedding (RoPE) cos/sin lookup table.
/// Layout: [max_seq_len][head_dim / 2]
struct RoPETable {
    std::uint32_t max_seq_len = 0;
    std::uint32_t head_dim = 0;
    std::vector<float> cos_table;
    std::vector<float> sin_table;

    static RoPETable build(std::uint32_t max_seq_len, std::uint32_t head_dim, float theta);
};

/// Abstract compute backend interface so scalar, AVX2, or multithreaded kernels
/// can be swapped cleanly without changing the Transformer engine.
class ComputeBackend {
public:
    virtual ~ComputeBackend() = default;

    [[nodiscard]] virtual const char* name() const noexcept = 0;

    /// Copy and dequantize/upcast one row of a tensor (e.g., embedding lookup) into out.
    virtual void copy_row(const TensorView& table, std::uint32_t row, std::span<float> out) const = 0;

    /// Root Mean Square Layer Normalization: out[i] = (x[i] / rms(x)) * weight[i].
    virtual void rmsnorm(
        std::span<const float> x,
        const TensorView& weight,
        float eps,
        std::span<float> out) const = 0;

    /// Matrix-vector multiplication: out[r] = dot(W[r, :], x) for r in [0, W.rows).
    virtual void matmul(
        const TensorView& w,
        std::span<const float> x,
        std::span<float> out) const = 0;

    /// In-place Rotary Position Embedding across `num_heads` vectors of length `head_dim`.
    /// Uses split-half pairing (i, i + head_dim/2), matching HuggingFace / Qwen3 convention.
    virtual void rope(
        std::span<float> x,
        std::uint32_t num_heads,
        std::uint32_t head_dim,
        std::uint32_t pos,
        const RoPETable& table) const = 0;

    /// In-place numerically stable softmax over `x`.
    virtual void softmax(std::span<float> x) const = 0;

    /// SwiGLU elementwise activation: out[i] = silu(gate[i]) * up[i].
    virtual void swiglu(
        std::span<const float> gate,
        std::span<const float> up,
        std::span<float> out) const = 0;

    /// Residual stream addition: x[i] += y[i].
    virtual void add_inplace(std::span<float> x, std::span<const float> y) const = 0;

    /// Causal Grouped-Query Attention (GQA) for a single query step at `pos`.
    /// k_layer / v_layer point to the contiguous [seq_len][num_kv_heads * head_dim] buffers.
    virtual void gqa_attention(
        std::span<const float> q,
        const float* k_layer,
        const float* v_layer,
        std::uint32_t pos,
        std::uint32_t num_heads,
        std::uint32_t num_kv_heads,
        std::uint32_t head_dim,
        std::span<float> scores_scratch,
        std::span<float> out) const = 0;
};

[[nodiscard]] std::unique_ptr<ComputeBackend> make_scalar_backend();

} // namespace infer
