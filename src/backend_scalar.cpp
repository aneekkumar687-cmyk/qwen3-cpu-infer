#include "infer/backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace infer {

float fp16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp  = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;

    std::uint32_t f_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            // Subnormal FP16 -> normalized FP32
            std::uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            f_bits = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(f_bits);
}

RoPETable RoPETable::build(std::uint32_t max_seq_len, std::uint32_t head_dim, float theta) {
    if (head_dim % 2 != 0) {
        throw std::runtime_error("RoPETable: head_dim must be even");
    }
    const std::uint32_t half = head_dim / 2;
    RoPETable t;
    t.max_seq_len = max_seq_len;
    t.head_dim = head_dim;
    t.cos_table.resize(static_cast<std::size_t>(max_seq_len) * half);
    t.sin_table.resize(static_cast<std::size_t>(max_seq_len) * half);

    for (std::uint32_t i = 0; i < half; ++i) {
        const double inv_freq = 1.0 / std::pow(
            static_cast<double>(theta),
            static_cast<double>(2 * i) / static_cast<double>(head_dim));
        for (std::uint32_t pos = 0; pos < max_seq_len; ++pos) {
            const double angle = static_cast<double>(pos) * inv_freq;
            const std::size_t idx = static_cast<std::size_t>(pos) * half + i;
            t.cos_table[idx] = static_cast<float>(std::cos(angle));
            t.sin_table[idx] = static_cast<float>(std::sin(angle));
        }
    }
    return t;
}

namespace {

[[nodiscard]] inline float read_elem(const TensorView& tv, std::size_t idx) {
    switch (tv.type) {
        case GGMLType::F32: {
            float v = 0.0f;
            std::memcpy(&v, tv.data + idx * 4, 4);
            return v;
        }
        case GGMLType::BF16: {
            std::uint16_t b = 0;
            std::memcpy(&b, tv.data + idx * 2, 2);
            return bf16_to_f32(b);
        }
        case GGMLType::F16: {
            std::uint16_t h = 0;
            std::memcpy(&h, tv.data + idx * 2, 2);
            return fp16_to_f32(h);
        }
        default:
            throw std::runtime_error(
                std::string("ScalarBackend: unsupported tensor dtype ") + ggml_type_name(tv.type) +
                " (supported: F32, BF16, F16)");
    }
}

class ScalarBackend final : public ComputeBackend {
public:
    [[nodiscard]] const char* name() const noexcept override { return "scalar-f32"; }

    void copy_row(const TensorView& table, std::uint32_t row, std::span<float> out) const override {
        const std::size_t cols = table.cols;
        const std::size_t base = static_cast<std::size_t>(row) * cols;
        if (table.type == GGMLType::F32) {
            std::memcpy(out.data(), table.data + base * 4, cols * sizeof(float));
            return;
        }
        for (std::size_t c = 0; c < cols; ++c) {
            out[c] = read_elem(table, base + c);
        }
    }

    void rmsnorm(
        std::span<const float> x,
        const TensorView& weight,
        float eps,
        std::span<float> out) const override {
        const std::size_t n = x.size();
        float ss = 0.0f;
        for (std::size_t i = 0; i < n; ++i) {
            ss += x[i] * x[i];
        }
        const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = x[i] * inv_rms * read_elem(weight, i);
        }
    }

    void matmul(
        const TensorView& w,
        std::span<const float> x,
        std::span<float> out) const override {
        const std::size_t rows = w.rows;
        const std::size_t cols = w.cols;

        if (w.type == GGMLType::F32) {
            const auto* wf = reinterpret_cast<const float*>(w.data);
            for (std::size_t r = 0; r < rows; ++r) {
                const float* row = wf + r * cols;
                float acc = 0.0f;
                for (std::size_t c = 0; c < cols; ++c) {
                    acc += row[c] * x[c];
                }
                out[r] = acc;
            }
            return;
        }

        if (w.type == GGMLType::BF16) {
            const auto* wb = reinterpret_cast<const std::uint16_t*>(w.data);
            for (std::size_t r = 0; r < rows; ++r) {
                const std::uint16_t* row = wb + r * cols;
                float acc = 0.0f;
                for (std::size_t c = 0; c < cols; ++c) {
                    acc += bf16_to_f32(row[c]) * x[c];
                }
                out[r] = acc;
            }
            return;
        }

        if (w.type == GGMLType::F16) {
            const auto* wh = reinterpret_cast<const std::uint16_t*>(w.data);
            for (std::size_t r = 0; r < rows; ++r) {
                const std::uint16_t* row = wh + r * cols;
                float acc = 0.0f;
                for (std::size_t c = 0; c < cols; ++c) {
                    acc += fp16_to_f32(row[c]) * x[c];
                }
                out[r] = acc;
            }
            return;
        }

        throw std::runtime_error(
            std::string("ScalarBackend::matmul: unsupported dtype ") + ggml_type_name(w.type));
    }

    void rope(
        std::span<float> x,
        std::uint32_t num_heads,
        std::uint32_t head_dim,
        std::uint32_t pos,
        const RoPETable& table) const override {
        const std::uint32_t half = head_dim / 2;
        const std::size_t t_base = static_cast<std::size_t>(pos) * half;

        for (std::uint32_t h = 0; h < num_heads; ++h) {
            float* v = x.data() + static_cast<std::size_t>(h) * head_dim;
            for (std::uint32_t i = 0; i < half; ++i) {
                const float c = table.cos_table[t_base + i];
                const float s = table.sin_table[t_base + i];
                const float v0 = v[i];
                const float v1 = v[i + half];
                v[i]        = v0 * c - v1 * s;
                v[i + half] = v0 * s + v1 * c;
            }
        }
    }

    void softmax(std::span<float> x) const override {
        if (x.empty()) return;
        float max_val = x[0];
        for (float v : x) {
            if (v > max_val) max_val = v;
        }
        float sum = 0.0f;
        for (float& v : x) {
            v = std::exp(v - max_val);
            sum += v;
        }
        const float inv_sum = 1.0f / sum;
        for (float& v : x) {
            v *= inv_sum;
        }
    }

    void swiglu(
        std::span<const float> gate,
        std::span<const float> up,
        std::span<float> out) const override {
        const std::size_t n = out.size();
        for (std::size_t i = 0; i < n; ++i) {
            const float g = gate[i];
            const float silu = g / (1.0f + std::exp(-g));
            out[i] = silu * up[i];
        }
    }

    void add_inplace(std::span<float> x, std::span<const float> y) const override {
        const std::size_t n = x.size();
        for (std::size_t i = 0; i < n; ++i) {
            x[i] += y[i];
        }
    }

    void gqa_attention(
        std::span<const float> q,
        const float* k_layer,
        const float* v_layer,
        std::uint32_t pos,
        std::uint32_t num_heads,
        std::uint32_t num_kv_heads,
        std::uint32_t head_dim,
        std::span<float> scores_scratch,
        std::span<float> out) const override {
        const std::uint32_t kv_dim = num_kv_heads * head_dim;
        const std::uint32_t group_size = num_heads / num_kv_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const std::size_t seq_len = static_cast<std::size_t>(pos) + 1;

        for (std::uint32_t h = 0; h < num_heads; ++h) {
            const std::uint32_t kv_h = h / group_size;
            const float* qh = q.data() + static_cast<std::size_t>(h) * head_dim;

            // 1. Scaled dot-product QK^T / sqrt(d_k) over causal range [0, pos]
            for (std::size_t t = 0; t < seq_len; ++t) {
                const float* kh = k_layer + t * kv_dim + static_cast<std::size_t>(kv_h) * head_dim;
                float dot = 0.0f;
                for (std::uint32_t i = 0; i < head_dim; ++i) {
                    dot += qh[i] * kh[i];
                }
                scores_scratch[t] = dot * scale;
            }

            // 2. Numerically stable causal softmax
            auto scores = scores_scratch.subspan(0, seq_len);
            softmax(scores);

            // 3. Weighted sum over cached values V
            float* oh = out.data() + static_cast<std::size_t>(h) * head_dim;
            std::fill_n(oh, head_dim, 0.0f);
            for (std::size_t t = 0; t < seq_len; ++t) {
                const float w = scores[t];
                const float* vh = v_layer + t * kv_dim + static_cast<std::size_t>(kv_h) * head_dim;
                for (std::uint32_t i = 0; i < head_dim; ++i) {
                    oh[i] += w * vh[i];
                }
            }
        }
    }
};

} // namespace

std::unique_ptr<ComputeBackend> make_scalar_backend() {
    return std::make_unique<ScalarBackend>();
}

} // namespace infer
