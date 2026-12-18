#include "infer/engine.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace infer {

InferenceEngine::InferenceEngine(
    const Qwen3Model& model,
    std::unique_ptr<ComputeBackend> backend,
    std::uint32_t max_seq_len,
    bool enable_profiler)
    : model_(model),
      backend_(std::move(backend)),
      max_seq_len_(std::min(max_seq_len, model.config.context_length)),
      rope_(RoPETable::build(max_seq_len_, model.config.head_dim, model.config.rope_theta)),
      kv_(KVCache::for_model(model.config, max_seq_len_)),
      profiler_(enable_profiler) {
    if (!backend_) {
        throw std::runtime_error("InferenceEngine: backend cannot be null");
    }
    const auto& c = model_.config;
    x_.resize(c.embedding_length);
    xb_.resize(c.embedding_length);
    xb2_.resize(c.embedding_length);
    q_.resize(c.q_dim());
    k_.resize(c.kv_dim());
    v_.resize(c.kv_dim());
    attn_out_.resize(c.q_dim());
    attn_scores_.resize(max_seq_len_);
    gate_.resize(c.feed_forward_length);
    up_.resize(c.feed_forward_length);
    h_.resize(c.feed_forward_length);
    logits_.resize(c.vocab_size);
    top_p_buf_.resize(c.vocab_size);
}

std::span<const float> InferenceEngine::forward_token(std::int32_t token_id, std::uint32_t pos) {
    const auto& c = model_.config;
    if (token_id < 0 || static_cast<std::uint32_t>(token_id) >= c.vocab_size) {
        throw std::runtime_error("InferenceEngine: token_id out of range");
    }
    if (pos >= max_seq_len_) {
        throw std::runtime_error("InferenceEngine: sequence position exceeds max_seq_len");
    }

    // 1. Token embedding lookup
    {
        auto t = profiler_.scope(OpKind::Embedding);
        backend_->copy_row(model_.token_embd, static_cast<std::uint32_t>(token_id), x_);
    }

    // 2. Transformer layers
    for (std::uint32_t l = 0; l < c.num_layers; ++l) {
        const auto& lw = model_.layers[l];

        // 2a. Pre-attention RMSNorm
        {
            auto t = profiler_.scope(OpKind::RMSNorm);
            backend_->rmsnorm(x_, lw.attn_norm, c.rms_norm_eps, xb_);
        }

        // 2b. Q, K, V projections
        {
            auto t = profiler_.scope(OpKind::MatMulQKV);
            backend_->matmul(lw.wq, xb_, q_);
            backend_->matmul(lw.wk, xb_, k_);
            backend_->matmul(lw.wv, xb_, v_);
        }

        // 2c. Per-head QK-Norm (Qwen3 architecture)
        if (lw.attn_q_norm.valid() && lw.attn_k_norm.valid()) {
            auto t = profiler_.scope(OpKind::QKNorm);
            for (std::uint32_t h = 0; h < c.num_heads; ++h) {
                std::span<float> qh(q_.data() + static_cast<std::size_t>(h) * c.head_dim, c.head_dim);
                backend_->rmsnorm(qh, lw.attn_q_norm, c.rms_norm_eps, qh);
            }
            for (std::uint32_t h = 0; h < c.num_kv_heads; ++h) {
                std::span<float> kh(k_.data() + static_cast<std::size_t>(h) * c.head_dim, c.head_dim);
                backend_->rmsnorm(kh, lw.attn_k_norm, c.rms_norm_eps, kh);
            }
        }

        // 2d. Rotary Position Embedding (RoPE) on Q and K
        {
            auto t = profiler_.scope(OpKind::RoPE);
            backend_->rope(q_, c.num_heads, c.head_dim, pos, rope_);
            backend_->rope(k_, c.num_kv_heads, c.head_dim, pos, rope_);
        }

        // 2e. Store K and V into contiguous KV cache at current position
        {
            auto k_dst = kv_.key_at(l, pos);
            auto v_dst = kv_.val_at(l, pos);
            std::copy(k_.begin(), k_.end(), k_dst.begin());
            std::copy(v_.begin(), v_.end(), v_dst.begin());
        }

        // 2f. Causal Grouped-Query Attention (GQA)
        {
            auto t = profiler_.scope(OpKind::Attention);
            backend_->gqa_attention(
                q_,
                kv_.layer_keys(l),
                kv_.layer_vals(l),
                pos,
                c.num_heads,
                c.num_kv_heads,
                c.head_dim,
                attn_scores_,
                attn_out_);
        }

        // 2g. Attention output projection + residual add
        {
            auto t = profiler_.scope(OpKind::MatMulO);
            backend_->matmul(lw.wo, attn_out_, xb2_);
        }
        backend_->add_inplace(x_, xb2_);

        // 2h. Pre-FFN RMSNorm
        {
            auto t = profiler_.scope(OpKind::RMSNorm);
            backend_->rmsnorm(x_, lw.ffn_norm, c.rms_norm_eps, xb_);
        }

        // 2i. SwiGLU MLP: down(silu(gate(x)) * up(x))
        {
            auto t = profiler_.scope(OpKind::MatMulFFN);
            backend_->matmul(lw.w_gate, xb_, gate_);
            backend_->matmul(lw.w_up, xb_, up_);
        }
        {
            auto t = profiler_.scope(OpKind::SwiGLU);
            backend_->swiglu(gate_, up_, h_);
        }
        {
            auto t = profiler_.scope(OpKind::MatMulFFN);
            backend_->matmul(lw.w_down, h_, xb2_);
        }
        backend_->add_inplace(x_, xb2_);
    }

    // 3. Final RMSNorm + LM Head projection to vocabulary logits
    {
        auto t = profiler_.scope(OpKind::RMSNorm);
        backend_->rmsnorm(x_, model_.output_norm, c.rms_norm_eps, xb_);
    }
    {
        auto t = profiler_.scope(OpKind::LMHead);
        backend_->matmul(model_.output_head, xb_, logits_);
    }

    return logits_;
}

std::span<const float> InferenceEngine::prefill(const std::vector<std::int32_t>& prompt_tokens) {
    if (prompt_tokens.empty()) {
        throw std::runtime_error("InferenceEngine::prefill: prompt cannot be empty");
    }
    std::span<const float> last_logits;
    for (std::uint32_t pos = 0; pos < prompt_tokens.size(); ++pos) {
        last_logits = forward_token(prompt_tokens[pos], pos);
    }
    return last_logits;
}

std::int32_t InferenceEngine::argmax(std::span<const float> logits) noexcept {
    std::int32_t best_id = 0;
    float best_val = logits[0];
    for (std::size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_id = static_cast<std::int32_t>(i);
        }
    }
    return best_id;
}

std::int32_t InferenceEngine::sample(std::span<const float> logits, const SamplingParams& params) {
    if (params.temperature <= 0.0f) {
        return argmax(logits);
    }

    const float inv_t = 1.0f / params.temperature;
    float max_l = logits[0] * inv_t;
    for (float v : logits) {
        max_l = std::max(max_l, v * inv_t);
    }

    double sum = 0.0;
    const std::size_t n = logits.size();
    for (std::size_t i = 0; i < n; ++i) {
        const float p = std::exp(logits[i] * inv_t - max_l);
        top_p_buf_[i] = {p, static_cast<std::int32_t>(i)};
        sum += p;
    }

    const float inv_sum = static_cast<float>(1.0 / sum);
    for (auto& [p, _] : top_p_buf_) p *= inv_sum;

    std::sort(
        top_p_buf_.begin(), top_p_buf_.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });

    // Truncate to nucleus (top-p)
    float cum = 0.0f;
    std::size_t cutoff = 1;
    for (std::size_t i = 0; i < n; ++i) {
        cum += top_p_buf_[i].first;
        cutoff = i + 1;
        if (cum >= params.top_p) break;
    }

    std::uniform_real_distribution<float> dist(0.0f, cum);
    const float r = dist(rng_);
    float acc = 0.0f;
    for (std::size_t i = 0; i < cutoff; ++i) {
        acc += top_p_buf_[i].first;
        if (acc >= r) return top_p_buf_[i].second;
    }
    return top_p_buf_[0].second;
}

} // namespace infer
