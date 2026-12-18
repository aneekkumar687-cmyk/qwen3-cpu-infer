#pragma once

#include "infer/gguf.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infer {

/// Byte-level BPE tokenizer matching Qwen3 / GPT-2 GGUF vocabularies.
/// Supports:
/// - GPT-2 unicode byte-to-character mapping (e.g., space ' ' -> U+0120 'Ġ')
/// - Rank-ordered BPE merge application
/// - Special token preservation (e.g., <|im_start|>, <|im_end|>, <|endoftext|>)
/// - Optional Qwen3 chat template formatting
class BPETokenizer {
public:
    BPETokenizer() = default;

    /// Construct directly from a loaded GGUF file's tokenizer.* metadata.
    static BPETokenizer from_gguf(const GGUFFile& gguf);

    /// Construct explicitly from vocabulary tokens and merge rules (useful for unit tests).
    static BPETokenizer from_vocab_and_merges(
        std::vector<std::string> vocab,
        std::vector<std::string> merges,
        std::vector<std::int32_t> token_types = {},
        std::int32_t bos_id = -1,
        std::int32_t eos_id = -1);

    [[nodiscard]] std::vector<std::int32_t> encode(
        std::string_view text, bool add_bos = false) const;

    [[nodiscard]] std::string decode(const std::vector<std::int32_t>& ids) const;
    [[nodiscard]] std::string decode_token(std::int32_t id) const;

    /// Format a single-turn user message using Qwen3 ChatML delimiters.
    [[nodiscard]] std::string apply_chat_template(
        std::string_view user_prompt,
        std::string_view system_prompt = "") const;

    [[nodiscard]] std::size_t vocab_size() const noexcept { return vocab_.size(); }
    [[nodiscard]] std::int32_t bos_token_id() const noexcept { return bos_id_; }
    [[nodiscard]] std::int32_t eos_token_id() const noexcept { return eos_id_; }
    [[nodiscard]] bool is_special_or_control(std::int32_t id) const noexcept;

private:
    void build_byte_tables();
    void encode_piece(std::string_view piece, std::vector<std::int32_t>& out) const;
    [[nodiscard]] std::vector<std::string_view> pre_tokenize(std::string_view text) const;

    std::vector<std::string> vocab_;
    std::vector<std::int32_t> token_types_; // 1=normal, 3=control, 4=user_defined, etc.
    std::unordered_map<std::string, std::int32_t> token_to_id_;
    std::unordered_map<std::string, std::int32_t> merge_ranks_;
    std::vector<std::pair<std::string, std::int32_t>> special_tokens_; // longest first

    std::string byte_to_unicode_[256];
    std::unordered_map<std::uint32_t, std::uint8_t> unicode_to_byte_;

    std::int32_t bos_id_ = -1;
    std::int32_t eos_id_ = -1;
};

} // namespace infer
