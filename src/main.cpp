#include "infer/backend.hpp"
#include "infer/engine.hpp"
#include "infer/gguf.hpp"
#include "infer/model.hpp"
#include "infer/tokenizer.hpp"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct CliArgs {
    std::string model_path;
    std::string prompt = "The capital of France is";
    std::string dump_logits_path;
    std::uint32_t max_tokens = 32;
    std::uint32_t max_seq_len = 512;
    float temperature = 0.0f;
    float top_p = 0.9f;
    bool inspect = false;
    bool tokenize_only = false;
    bool chat = false;
    bool profile = false;
};

void print_usage(const char* prog) {
    std::cout
        << "qwen3-cpu-infer — From-scratch C++20 LLM CPU Inference Engine\n\n"
        << "Usage: " << prog << " --model <path.gguf> [options]\n\n"
        << "Options:\n"
        << "  --model <path>         Path to GGUF model file (F32, BF16, or F16 weights)\n"
        << "  --prompt <text>        Input prompt text\n"
        << "  --max-tokens <n>       Maximum new tokens to generate (default: 32)\n"
        << "  --max-seq-len <n>      KV cache sequence capacity (default: 512)\n"
        << "  --temp <float>         Sampling temperature; 0 = greedy (default: 0.0)\n"
        << "  --top-p <float>        Nucleus sampling threshold (default: 0.9)\n"
        << "  --chat                 Wrap prompt in Qwen3 ChatML template\n"
        << "  --inspect              Print GGUF header & model config summary and exit\n"
        << "  --tokenize-only        Tokenize prompt, print token IDs & decoded pieces, and exit\n"
        << "  --profile              Print per-operator wall-clock timing breakdown\n"
        << "  --dump-logits <path>   Write binary FP32 logits after prefill (for PyTorch KL check)\n"
        << "  -h, --help             Show this help message\n";
}

CliArgs parse_args(int argc, char** argv) {
    CliArgs args;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for flag: " + std::string(arg));
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--model") {
            args.model_path = next();
        } else if (arg == "--prompt") {
            args.prompt = next();
        } else if (arg == "--max-tokens") {
            args.max_tokens = static_cast<std::uint32_t>(std::stoul(next()));
        } else if (arg == "--max-seq-len") {
            args.max_seq_len = static_cast<std::uint32_t>(std::stoul(next()));
        } else if (arg == "--temp") {
            args.temperature = std::stof(next());
        } else if (arg == "--top-p") {
            args.top_p = std::stof(next());
        } else if (arg == "--dump-logits") {
            args.dump_logits_path = next();
        } else if (arg == "--inspect") {
            args.inspect = true;
        } else if (arg == "--tokenize-only") {
            args.tokenize_only = true;
        } else if (arg == "--chat") {
            args.chat = true;
        } else if (arg == "--profile") {
            args.profile = true;
        } else {
            throw std::runtime_error("Unknown flag: " + std::string(arg));
        }
    }
    return args;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const CliArgs args = parse_args(argc, argv);
        if (args.model_path.empty()) {
            print_usage(argv[0]);
            return 1;
        }

        infer::GGUFFile gguf(args.model_path);
        if (args.inspect) {
            gguf.print_summary();
            std::cout << "\n";
            const auto model = infer::Qwen3Model::from_gguf(gguf);
            model.print_summary();
            std::cout << "KV cache @ " << args.max_seq_len << " tok (FP32): "
                      << std::fixed << std::setprecision(2)
                      << (static_cast<double>(infer::KVCache::estimate_bytes(
                              model.config, args.max_seq_len, sizeof(float))) /
                          (1024.0 * 1024.0))
                      << " MiB\n";
            return 0;
        }

        const auto tokenizer = infer::BPETokenizer::from_gguf(gguf);
        const std::string prompt_text = args.chat
            ? tokenizer.apply_chat_template(args.prompt)
            : args.prompt;
        const auto prompt_ids = tokenizer.encode(prompt_text, false);

        if (args.tokenize_only) {
            std::cout << "Tokens (" << prompt_ids.size() << "):\n";
            for (std::int32_t id : prompt_ids) {
                std::cout << "  " << std::setw(6) << id << " -> \""
                          << tokenizer.decode_token(id) << "\"\n";
            }
            return 0;
        }

        const auto model = infer::Qwen3Model::from_gguf(gguf);
        infer::InferenceEngine engine(
            model, infer::make_scalar_backend(), args.max_seq_len, args.profile);

        infer::GenerationStats stats;
        stats.prompt_tokens = static_cast<std::uint32_t>(prompt_ids.size());

        const auto t_prefill_start = std::chrono::steady_clock::now();
        auto logits = engine.prefill(prompt_ids);
        const auto t_prefill_end = std::chrono::steady_clock::now();
        stats.prefill_ms = std::chrono::duration<double, std::milli>(
            t_prefill_end - t_prefill_start).count();

        if (!args.dump_logits_path.empty()) {
            std::ofstream ofs(args.dump_logits_path, std::ios::binary);
            if (!ofs) {
                throw std::runtime_error("Failed to open logits dump path: " + args.dump_logits_path);
            }
            ofs.write(
                reinterpret_cast<const char*>(logits.data()),
                static_cast<std::streamsize>(logits.size() * sizeof(float)));
            std::cout << "Dumped " << logits.size() << " FP32 logits to "
                      << args.dump_logits_path << "\n";
        }

        infer::SamplingParams sp;
        sp.temperature = args.temperature;
        sp.top_p = args.top_p;

        std::cout << args.prompt << std::flush;

        const auto t_decode_start = std::chrono::steady_clock::now();
        std::uint32_t pos = static_cast<std::uint32_t>(prompt_ids.size());
        for (std::uint32_t step = 0; step < args.max_tokens && pos < engine.max_seq_len(); ++step) {
            const std::int32_t next_id = engine.sample(logits, sp);
            if (tokenizer.eos_token_id() >= 0 && next_id == tokenizer.eos_token_id()) {
                break;
            }
            std::cout << tokenizer.decode_token(next_id) << std::flush;
            ++stats.generated_tokens;
            if (step + 1 < args.max_tokens && pos + 1 < engine.max_seq_len()) {
                logits = engine.forward_token(next_id, pos);
                ++pos;
            }
        }
        const auto t_decode_end = std::chrono::steady_clock::now();
        stats.decode_ms = std::chrono::duration<double, std::milli>(
            t_decode_end - t_decode_start).count();

        std::cout << "\n\n[perf] prefill: " << stats.prompt_tokens << " tok in "
                  << std::fixed << std::setprecision(1) << stats.prefill_ms << " ms ("
                  << stats.prefill_tok_per_s() << " tok/s) | decode: "
                  << stats.generated_tokens << " tok in "
                  << stats.decode_ms << " ms ("
                  << stats.decode_tok_per_s() << " tok/s)\n";

        if (args.profile) {
            engine.profiler().print_report(std::cout);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
