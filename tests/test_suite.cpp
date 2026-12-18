#include "infer/backend.hpp"
#include "infer/engine.hpp"
#include "infer/gguf.hpp"
#include "infer/kv_cache.hpp"
#include "infer/model.hpp"
#include "infer/tokenizer.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_passed = 0;

void expect_near(float a, float b, float tol, const char* msg) {
    if (std::fabs(a - b) > tol) {
        std::cerr << "FAIL: " << msg << " (got " << a << ", expected " << b
                  << ", diff " << std::fabs(a - b) << ")\n";
        std::exit(1);
    }
}

void run_test(const char* name, void (*fn)()) {
    fn();
    ++g_passed;
    std::cout << "[PASS] " << name << "\n";
}

// Helper to append little-endian scalars/strings into a synthetic GGUF byte buffer.
struct GGUFBuilder {
    std::vector<std::byte> buf;

    template <typename T>
    void write(T v) {
        const std::size_t off = buf.size();
        buf.resize(off + sizeof(T));
        std::memcpy(buf.data() + off, &v, sizeof(T));
    }

    void write_str(const std::string& s) {
        write<std::uint64_t>(s.size());
        const std::size_t off = buf.size();
        buf.resize(off + s.size());
        std::memcpy(buf.data() + off, s.data(), s.size());
    }

    void write_kv_u32(const std::string& k, std::uint32_t v) {
        write_str(k);
        write<std::uint32_t>(static_cast<std::uint32_t>(infer::GGUFValueType::UINT32));
        write<std::uint32_t>(v);
    }

    void write_kv_f32(const std::string& k, float v) {
        write_str(k);
        write<std::uint32_t>(static_cast<std::uint32_t>(infer::GGUFValueType::FLOAT32));
        write<float>(v);
    }

    void write_kv_str(const std::string& k, const std::string& v) {
        write_str(k);
        write<std::uint32_t>(static_cast<std::uint32_t>(infer::GGUFValueType::STRING));
        write_str(v);
    }

    void align(std::size_t a) {
        while (buf.size() % a != 0) buf.push_back(std::byte{0});
    }

    void write_tensor_info(
        const std::string& name,
        const std::vector<std::uint64_t>& dims,
        infer::GGMLType type,
        std::uint64_t offset) {
        write_str(name);
        write<std::uint32_t>(static_cast<std::uint32_t>(dims.size()));
        for (std::uint64_t d : dims) write<std::uint64_t>(d);
        write<std::uint32_t>(static_cast<std::uint32_t>(type));
        write<std::uint64_t>(offset);
    }

    void append_f32(const std::vector<float>& vals) {
        const std::size_t off = buf.size();
        buf.resize(off + vals.size() * sizeof(float));
        std::memcpy(buf.data() + off, vals.data(), vals.size() * sizeof(float));
    }
};

void test_bf16_fp16_conversion() {
    const float vals[] = {0.0f, 1.0f, -1.0f, 3.5f, -0.25f, 42.0f};
    for (float v : vals) {
        const std::uint16_t b = infer::f32_to_bf16(v);
        expect_near(infer::bf16_to_f32(b), v, 1e-2f, "bf16 round-trip");
    }
    // IEEE 754 FP16 1.0 = 0x3C00, -2.0 = 0xC000, 0.5 = 0x3800
    expect_near(infer::fp16_to_f32(0x3C00), 1.0f, 1e-6f, "fp16 1.0");
    expect_near(infer::fp16_to_f32(0xC000), -2.0f, 1e-6f, "fp16 -2.0");
    expect_near(infer::fp16_to_f32(0x3800), 0.5f, 1e-6f, "fp16 0.5");
}

void test_rmsnorm_and_softmax_and_swiglu() {
    auto backend = infer::make_scalar_backend();

    // RMSNorm: x=[3, 4], rms = sqrt((9+16)/2) = sqrt(12.5), w=[1, 2]
    std::vector<float> x = {3.0f, 4.0f};
    std::vector<float> w = {1.0f, 2.0f};
    std::vector<float> out(2, 0.0f);
    infer::TensorView wv{reinterpret_cast<const std::byte*>(w.data()), infer::GGMLType::F32, 1, 2};
    backend->rmsnorm(x, wv, 0.0f, out);
    const float inv_rms = 1.0f / std::sqrt(12.5f);
    expect_near(out[0], 3.0f * inv_rms * 1.0f, 1e-5f, "rmsnorm[0]");
    expect_near(out[1], 4.0f * inv_rms * 2.0f, 1e-5f, "rmsnorm[1]");

    // Softmax numerical stability with large shift
    std::vector<float> logits = {1000.0f, 1001.0f, 1002.0f};
    backend->softmax(logits);
    float sum = logits[0] + logits[1] + logits[2];
    expect_near(sum, 1.0f, 1e-6f, "softmax sum");
    assert(logits[2] > logits[1] && logits[1] > logits[0]);

    // SwiGLU: silu(0) * 5 = 0; silu(2) * 3 = (2 / (1 + e^-2)) * 3
    std::vector<float> gate = {0.0f, 2.0f};
    std::vector<float> up = {5.0f, 3.0f};
    backend->swiglu(gate, up, out);
    expect_near(out[0], 0.0f, 1e-6f, "swiglu[0]");
    expect_near(out[1], (2.0f / (1.0f + std::exp(-2.0f))) * 3.0f, 1e-5f, "swiglu[1]");
}

void test_matmul_f32_and_bf16() {
    auto backend = infer::make_scalar_backend();
    std::vector<float> wf = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}; // 2x3
    std::vector<float> x = {1.0f, 0.5f, -1.0f};
    std::vector<float> out_f32(2, 0.0f), out_bf16(2, 0.0f);

    infer::TensorView tv_f32{reinterpret_cast<const std::byte*>(wf.data()), infer::GGMLType::F32, 2, 3};
    backend->matmul(tv_f32, x, out_f32);
    expect_near(out_f32[0], -1.0f, 1e-6f, "matmul f32 row 0");
    expect_near(out_f32[1], 0.5f, 1e-6f, "matmul f32 row 1");

    std::vector<std::uint16_t> wb;
    for (float v : wf) wb.push_back(infer::f32_to_bf16(v));
    infer::TensorView tv_bf16{reinterpret_cast<const std::byte*>(wb.data()), infer::GGMLType::BF16, 2, 3};
    backend->matmul(tv_bf16, x, out_bf16);
    expect_near(out_bf16[0], out_f32[0], 1e-2f, "matmul bf16 row 0");
    expect_near(out_bf16[1], out_f32[1], 1e-2f, "matmul bf16 row 1");
}

void test_rope_norm_preservation() {
    auto backend = infer::make_scalar_backend();
    auto table = infer::RoPETable::build(16, 4, 10000.0f);
    std::vector<float> q = {1.0f, 2.0f, -0.5f, 1.5f};
    const float norm_before = std::sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    backend->rope(q, 1, 4, 5, table);
    const float norm_after = std::sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    expect_near(norm_before, norm_after, 1e-5f, "RoPE must preserve L2 norm");
}

void test_gqa_attention() {
    auto backend = infer::make_scalar_backend();
    // 2 query heads, 1 KV head (group size = 2), head_dim = 2, seq_len = 2
    std::vector<float> q = {1.0f, 0.0f,  0.0f, 1.0f};
    std::vector<float> k_layer = {1.0f, 0.0f,  0.0f, 1.0f};
    std::vector<float> v_layer = {10.0f, 0.0f,  0.0f, 20.0f};
    std::vector<float> scratch(8, 0.0f);
    std::vector<float> out(4, 0.0f);

    backend->gqa_attention(q, k_layer.data(), v_layer.data(), 1, 2, 1, 2, scratch, out);
    // Head 0 aligns with token 0 -> larger contribution from v[0]=[10, 0]
    assert(out[0] > out[1] / 2.0f);
    // Head 1 aligns with token 1 -> larger contribution from v[1]=[0, 20]
    assert(out[3] > out[2]);
}

void test_bpe_tokenizer_roundtrip() {
    std::vector<std::string> vocab = {
        "h", "e", "l", "o", "he", "ll", "hello",
        "\xC4\xA0", // 'Ġ' = space
        "\xC4\xA0w", "or", "ld", "\xC4\xA0world",
        "<|im_start|>", "<|im_end|>"
    };
    std::vector<std::string> merges = {
        "h e", "l l", "he ll", "hell o",
        "\xC4\xA0 w", "o r", "l d"
    };
    std::vector<std::int32_t> types(vocab.size(), 1);
    types[12] = 3; // <|im_start|>
    types[13] = 3; // <|im_end|>

    auto tok = infer::BPETokenizer::from_vocab_and_merges(vocab, merges, types, -1, 13);
    const auto ids = tok.encode("<|im_start|>he world<|im_end|>");
    assert(!ids.empty());
    assert(ids.front() == 12);
    assert(ids.back() == 13);
    const std::string decoded = tok.decode(ids);
    assert(decoded == "<|im_start|>he world<|im_end|>");
}

void test_synthetic_gguf_end_to_end() {
    // Build a minimal valid 1-layer Qwen3 GGUF entirely in memory and run forward + KV cache!
    const std::uint32_t vocab = 8, d_model = 4, d_ff = 6, n_heads = 2, n_kv = 1, head_dim = 2;
    const std::uint32_t q_dim = n_heads * head_dim; // 4
    const std::uint32_t kv_dim = n_kv * head_dim;   // 2

    GGUFBuilder b;
    b.write<std::uint32_t>(infer::GGUFFile::kMagic);
    b.write<std::uint32_t>(3);  // version
    b.write<std::uint64_t>(13); // tensor count
    b.write<std::uint64_t>(8);  // kv count

    b.write_kv_str("general.architecture", "qwen3");
    b.write_kv_str("general.name", "tiny-qwen3-test");
    b.write_kv_u32("qwen3.embedding_length", d_model);
    b.write_kv_u32("qwen3.feed_forward_length", d_ff);
    b.write_kv_u32("qwen3.block_count", 1);
    b.write_kv_u32("qwen3.attention.head_count", n_heads);
    b.write_kv_u32("qwen3.attention.head_count_kv", n_kv);
    b.write_kv_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);

    std::uint64_t off = 0;
    auto add_t = [&](const std::string& name, const std::vector<std::uint64_t>& dims) {
        b.write_tensor_info(name, dims, infer::GGMLType::F32, off);
        std::uint64_t n = 1;
        for (auto d : dims) n *= d;
        off += n * sizeof(float);
    };

    add_t("token_embd.weight", {d_model, vocab});
    add_t("output_norm.weight", {d_model});
    add_t("blk.0.attn_norm.weight", {d_model});
    add_t("blk.0.attn_q.weight", {d_model, q_dim});
    add_t("blk.0.attn_k.weight", {d_model, kv_dim});
    add_t("blk.0.attn_v.weight", {d_model, kv_dim});
    add_t("blk.0.attn_output.weight", {q_dim, d_model});
    add_t("blk.0.attn_q_norm.weight", {head_dim});
    add_t("blk.0.attn_k_norm.weight", {head_dim});
    add_t("blk.0.ffn_norm.weight", {d_model});
    add_t("blk.0.ffn_gate.weight", {d_model, d_ff});
    add_t("blk.0.ffn_up.weight", {d_model, d_ff});
    add_t("blk.0.ffn_down.weight", {d_ff, d_model});

    b.align(32);

    std::vector<float> weights(off / sizeof(float));
    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] = std::sin(static_cast<float>(i + 1) * 0.37f) * 0.2f;
    }
    b.append_f32(weights);

    infer::GGUFFile gguf(b.buf);
    auto model = infer::Qwen3Model::from_gguf(gguf);
    assert(model.config.vocab_size == vocab);
    assert(model.config.kv_group_size() == 2);
    assert(model.config.tie_word_embeddings);

    infer::InferenceEngine engine(model, infer::make_scalar_backend(), 32, true);
    auto logits = engine.prefill({1, 3, 5});
    assert(logits.size() == vocab);
    for (float v : logits) assert(std::isfinite(v));

    const std::int32_t next = infer::InferenceEngine::argmax(logits);
    assert(next >= 0 && next < static_cast<std::int32_t>(vocab));
    assert(engine.profiler().total_ms() >= 0.0);
    assert(engine.kv_cache().bytes() ==
           infer::KVCache::estimate_bytes(model.config, 32, sizeof(float)));
}

} // namespace

int main() {
    std::cout << "Running qwen3-cpu-infer unit test suite...\n";
    run_test("bf16_fp16_conversion", test_bf16_fp16_conversion);
    run_test("rmsnorm_softmax_swiglu", test_rmsnorm_and_softmax_and_swiglu);
    run_test("matmul_f32_and_bf16", test_matmul_f32_and_bf16);
    run_test("rope_norm_preservation", test_rope_norm_preservation);
    run_test("gqa_attention", test_gqa_attention);
    run_test("bpe_tokenizer_roundtrip", test_bpe_tokenizer_roundtrip);
    run_test("synthetic_gguf_end_to_end", test_synthetic_gguf_end_to_end);
    std::cout << "\nAll " << g_passed << " test suites passed.\n";
    return 0;
}
