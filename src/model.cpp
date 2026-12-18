#include "infer/model.hpp"

#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace infer {
namespace {

[[nodiscard]] TensorView make_view(const GGUFTensorInfo& t) {
    TensorView v;
    v.data = t.data.data();
    v.type = t.type;
    if (t.dims.size() == 1) {
        v.rows = 1;
        v.cols = t.dims[0];
    } else if (t.dims.size() == 2) {
        // GGUF stores innermost dim first: dims[0] = cols (in_features), dims[1] = rows (out_features).
        v.cols = t.dims[0];
        v.rows = t.dims[1];
    } else {
        throw std::runtime_error(
            "Qwen3Model: expected 1D or 2D tensor for '" + t.name + "'");
    }
    return v;
}

[[nodiscard]] TensorView optional_view(const GGUFFile& gguf, const std::string& name) {
    if (const auto* t = gguf.find_tensor(name)) {
        return make_view(*t);
    }
    return TensorView{};
}

[[nodiscard]] std::uint32_t get_u32(
    const GGUFFile& gguf, const std::string& key, std::uint32_t fallback = 0, bool required = false) {
    if (const auto* v = gguf.find_meta(key)) {
        return static_cast<std::uint32_t>(v->as_u64());
    }
    if (required) {
        throw std::runtime_error("Qwen3Model: missing required metadata '" + key + "'");
    }
    return fallback;
}

[[nodiscard]] float get_f32(
    const GGUFFile& gguf, const std::string& key, float fallback) {
    if (const auto* v = gguf.find_meta(key)) {
        return static_cast<float>(v->as_f64());
    }
    return fallback;
}

} // namespace

Qwen3Model Qwen3Model::from_gguf(const GGUFFile& gguf) {
    Qwen3Model model;
    ModelConfig& cfg = model.config;

    if (const auto* arch = gguf.find_meta("general.architecture")) {
        cfg.architecture = std::string(arch->as_string());
    }
    const std::string p = cfg.architecture + ".";

    cfg.embedding_length    = get_u32(gguf, p + "embedding_length", 0, true);
    cfg.feed_forward_length = get_u32(gguf, p + "feed_forward_length", 0, true);
    cfg.num_layers          = get_u32(gguf, p + "block_count", 0, true);
    cfg.num_heads           = get_u32(gguf, p + "attention.head_count", 0, true);
    cfg.num_kv_heads        = get_u32(gguf, p + "attention.head_count_kv", cfg.num_heads, false);
    cfg.context_length      = get_u32(gguf, p + "context_length", 4096, false);
    cfg.head_dim            = get_u32(gguf, p + "attention.key_length",
                                      cfg.embedding_length / cfg.num_heads, false);
    cfg.rms_norm_eps        = get_f32(gguf, p + "attention.layer_norm_rms_epsilon", 1e-6f);
    cfg.rope_theta          = get_f32(gguf, p + "rope.freq_base", 1000000.0f);

    model.token_embd = make_view(gguf.tensor("token_embd.weight"));
    cfg.vocab_size = static_cast<std::uint32_t>(model.token_embd.rows);

    model.output_norm = make_view(gguf.tensor("output_norm.weight"));

    if (const auto* out_w = gguf.find_tensor("output.weight")) {
        model.output_head = make_view(*out_w);
        cfg.tie_word_embeddings = false;
    } else {
        model.output_head = model.token_embd;
        cfg.tie_word_embeddings = true;
    }

    model.layers.resize(cfg.num_layers);
    for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
        const std::string lp = "blk." + std::to_string(l) + ".";
        auto& lw = model.layers[l];
        lw.attn_norm   = make_view(gguf.tensor(lp + "attn_norm.weight"));
        lw.wq          = make_view(gguf.tensor(lp + "attn_q.weight"));
        lw.wk          = make_view(gguf.tensor(lp + "attn_k.weight"));
        lw.wv          = make_view(gguf.tensor(lp + "attn_v.weight"));
        lw.wo          = make_view(gguf.tensor(lp + "attn_output.weight"));
        lw.attn_q_norm = optional_view(gguf, lp + "attn_q_norm.weight");
        lw.attn_k_norm = optional_view(gguf, lp + "attn_k_norm.weight");
        lw.ffn_norm    = make_view(gguf.tensor(lp + "ffn_norm.weight"));
        lw.w_gate      = make_view(gguf.tensor(lp + "ffn_gate.weight"));
        lw.w_up        = make_view(gguf.tensor(lp + "ffn_up.weight"));
        lw.w_down      = make_view(gguf.tensor(lp + "ffn_down.weight"));
    }

    return model;
}

std::size_t Qwen3Model::total_parameters() const noexcept {
    std::size_t n = token_embd.numel() + output_norm.numel();
    if (!config.tie_word_embeddings) n += output_head.numel();
    for (const auto& l : layers) {
        n += l.attn_norm.numel() + l.wq.numel() + l.wk.numel() + l.wv.numel() + l.wo.numel();
        if (l.attn_q_norm.valid()) n += l.attn_q_norm.numel();
        if (l.attn_k_norm.valid()) n += l.attn_k_norm.numel();
        n += l.ffn_norm.numel() + l.w_gate.numel() + l.w_up.numel() + l.w_down.numel();
    }
    return n;
}

std::size_t Qwen3Model::total_weight_bytes() const noexcept {
    auto b = [](const TensorView& tv) -> std::size_t {
        return tv.valid() ? ggml_type_byte_size(tv.type, tv.numel()) : 0;
    };
    std::size_t total = b(token_embd) + b(output_norm);
    if (!config.tie_word_embeddings) total += b(output_head);
    for (const auto& l : layers) {
        total += b(l.attn_norm) + b(l.wq) + b(l.wk) + b(l.wv) + b(l.wo);
        total += b(l.attn_q_norm) + b(l.attn_k_norm);
        total += b(l.ffn_norm) + b(l.w_gate) + b(l.w_up) + b(l.w_down);
    }
    return total;
}

void Qwen3Model::print_summary() const {
    const auto& c = config;
    std::cout << "=== Qwen3 Model Config ===\n"
              << "Architecture:   " << c.architecture << "\n"
              << "Layers:         " << c.num_layers << "\n"
              << "d_model:        " << c.embedding_length << "\n"
              << "d_ff:           " << c.feed_forward_length << "\n"
              << "Heads (Q/KV):   " << c.num_heads << " / " << c.num_kv_heads
              << " (GQA group = " << c.kv_group_size() << ")\n"
              << "head_dim:       " << c.head_dim << "\n"
              << "Vocab size:     " << c.vocab_size << "\n"
              << "Context length: " << c.context_length << "\n"
              << "RoPE theta:     " << c.rope_theta << "\n"
              << "Tied lm_head:   " << (c.tie_word_embeddings ? "yes" : "no") << "\n"
              << "Parameters:     " << std::fixed << std::setprecision(2)
              << (static_cast<double>(total_parameters()) / 1e6) << " M\n"
              << "Weight size:    " << (static_cast<double>(total_weight_bytes()) / (1024.0 * 1024.0))
              << " MiB\n";
}

} // namespace infer
