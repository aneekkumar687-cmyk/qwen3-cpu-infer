#include "infer/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <stdexcept>

namespace infer {
namespace {

[[nodiscard]] std::string encode_utf8(std::uint32_t cp) {
    std::string out;
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return out;
}

[[nodiscard]] bool decode_next_utf8(std::string_view s, std::size_t& idx, std::uint32_t& cp) {
    if (idx >= s.size()) return false;
    const auto b0 = static_cast<std::uint8_t>(s[idx]);
    if (b0 < 0x80u) {
        cp = b0;
        idx += 1;
        return true;
    }
    if ((b0 & 0xE0u) == 0xC0u && idx + 1 < s.size()) {
        cp = ((b0 & 0x1Fu) << 6) | (static_cast<std::uint8_t>(s[idx + 1]) & 0x3Fu);
        idx += 2;
        return true;
    }
    if ((b0 & 0xF0u) == 0xE0u && idx + 2 < s.size()) {
        cp = ((b0 & 0x0Fu) << 12) |
             ((static_cast<std::uint8_t>(s[idx + 1]) & 0x3Fu) << 6) |
             (static_cast<std::uint8_t>(s[idx + 2]) & 0x3Fu);
        idx += 3;
        return true;
    }
    if ((b0 & 0xF8u) == 0xF0u && idx + 3 < s.size()) {
        cp = ((b0 & 0x07u) << 18) |
             ((static_cast<std::uint8_t>(s[idx + 1]) & 0x3Fu) << 12) |
             ((static_cast<std::uint8_t>(s[idx + 2]) & 0x3Fu) << 6) |
             (static_cast<std::uint8_t>(s[idx + 3]) & 0x3Fu);
        idx += 4;
        return true;
    }
    cp = b0;
    idx += 1;
    return true;
}

} // namespace

void BPETokenizer::build_byte_tables() {
    // Standard GPT-2 bytes_to_unicode bijection:
    // Printable ASCII & Latin-1 bytes map to themselves; all remaining bytes
    // (including space 0x20 -> U+0120 'Ġ' and newline 0x0A -> U+010A 'Ċ')
    // map sequentially starting at U+0100.
    bool is_direct[256]{};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    std::uint32_t next_cp = 256;
    for (std::uint32_t b = 0; b < 256; ++b) {
        const std::uint32_t cp = is_direct[b] ? b : next_cp++;
        byte_to_unicode_[b] = encode_utf8(cp);
        unicode_to_byte_[cp] = static_cast<std::uint8_t>(b);
    }
}

BPETokenizer BPETokenizer::from_vocab_and_merges(
    std::vector<std::string> vocab,
    std::vector<std::string> merges,
    std::vector<std::int32_t> token_types,
    std::int32_t bos_id,
    std::int32_t eos_id) {
    BPETokenizer tok;
    tok.build_byte_tables();
    tok.vocab_ = std::move(vocab);
    tok.token_types_ = std::move(token_types);
    tok.bos_id_ = bos_id;
    tok.eos_id_ = eos_id;

    tok.token_to_id_.reserve(tok.vocab_.size());
    for (std::size_t i = 0; i < tok.vocab_.size(); ++i) {
        const auto id = static_cast<std::int32_t>(i);
        tok.token_to_id_.emplace(tok.vocab_[i], id);
        if (i < tok.token_types_.size() && (tok.token_types_[i] == 3 || tok.token_types_[i] == 4)) {
            if (!tok.vocab_[i].empty()) {
                tok.special_tokens_.emplace_back(tok.vocab_[i], id);
            }
        }
    }

    // Sort longest first so greedy matching resolves overlapping special tokens properly.
    std::sort(
        tok.special_tokens_.begin(),
        tok.special_tokens_.end(),
        [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    tok.merge_ranks_.reserve(merges.size());
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        tok.merge_ranks_.emplace(std::move(merges[rank]), static_cast<std::int32_t>(rank));
    }
    return tok;
}

BPETokenizer BPETokenizer::from_gguf(const GGUFFile& gguf) {
    const auto& vocab = gguf.meta("tokenizer.ggml.tokens").as_string_array();
    std::vector<std::string> merges;
    if (const auto* m = gguf.find_meta("tokenizer.ggml.merges")) {
        merges = m->as_string_array();
    }
    std::vector<std::int32_t> token_types;
    if (const auto* tt = gguf.find_meta("tokenizer.ggml.token_type")) {
        token_types = tt->as_i32_array();
    }
    std::int32_t bos = -1;
    std::int32_t eos = -1;
    if (const auto* b = gguf.find_meta("tokenizer.ggml.bos_token_id")) {
        bos = static_cast<std::int32_t>(b->as_u64());
    }
    if (const auto* e = gguf.find_meta("tokenizer.ggml.eos_token_id")) {
        eos = static_cast<std::int32_t>(e->as_u64());
    }
    return from_vocab_and_merges(vocab, std::move(merges), std::move(token_types), bos, eos);
}

bool BPETokenizer::is_special_or_control(std::int32_t id) const noexcept {
    if (id < 0) return false;
    const auto idx = static_cast<std::size_t>(id);
    if (idx >= token_types_.size()) return false;
    return token_types_[idx] == 3 || token_types_[idx] == 4;
}

std::vector<std::string_view> BPETokenizer::pre_tokenize(std::string_view text) const {
    // Lightweight GPT-2/Qwen3-style piece splitter:
    // keeps optional leading space attached to word/number runs, isolates punctuation/newlines.
    std::vector<std::string_view> pieces;
    std::size_t i = 0;
    const std::size_t n = text.size();

    while (i < n) {
        const std::size_t start = i;
        if (text[i] == '\n' || text[i] == '\r') {
            while (i < n && (text[i] == '\n' || text[i] == '\r')) ++i;
            pieces.push_back(text.substr(start, i - start));
            continue;
        }
        if (text[i] == ' ' && i + 1 < n) {
            const auto next = static_cast<unsigned char>(text[i + 1]);
            if (std::isalpha(next) || std::isdigit(next) || next >= 0x80) {
                ++i;
            }
        }
        const auto c = static_cast<unsigned char>(text[i]);
        if (std::isalpha(c) || c >= 0x80) {
            while (i < n) {
                const auto u = static_cast<unsigned char>(text[i]);
                if (std::isalpha(u) || u >= 0x80) ++i;
                else break;
            }
        } else if (std::isdigit(c)) {
            while (i < n && std::isdigit(static_cast<unsigned char>(text[i]))) ++i;
        } else if (text[i] == ' ') {
            while (i < n && text[i] == ' ') ++i;
        } else {
            ++i;
        }
        pieces.push_back(text.substr(start, i - start));
    }
    return pieces;
}

void BPETokenizer::encode_piece(std::string_view piece, std::vector<std::int32_t>& out) const {
    if (piece.empty()) return;

    // 1. Convert raw UTF-8 bytes into GPT-2 mapped unicode symbols.
    std::vector<std::string> symbols;
    symbols.reserve(piece.size());
    for (char ch : piece) {
        symbols.push_back(byte_to_unicode_[static_cast<std::uint8_t>(ch)]);
    }

    // 2. Iteratively merge the lowest-rank adjacent pair.
    std::string key;
    while (symbols.size() >= 2) {
        std::int32_t best_rank = std::numeric_limits<std::int32_t>::max();
        std::size_t best_pos = symbols.size();

        for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
            key.clear();
            key.reserve(symbols[i].size() + 1 + symbols[i + 1].size());
            key.append(symbols[i]);
            key.push_back(' ');
            key.append(symbols[i + 1]);
            auto it = merge_ranks_.find(key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_pos = i;
            }
        }

        if (best_pos == symbols.size()) break;

        symbols[best_pos].append(symbols[best_pos + 1]);
        symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_pos + 1));
    }

    // 3. Look up resulting subwords in the vocabulary (byte fallback if unknown).
    for (const auto& sym : symbols) {
        auto it = token_to_id_.find(sym);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
        } else {
            // Byte-by-byte fallback for unseen sequences
            for (char ch : sym) {
                std::string single(1, ch);
                auto bit = token_to_id_.find(single);
                if (bit != token_to_id_.end()) {
                    out.push_back(bit->second);
                }
            }
        }
    }
}

std::vector<std::int32_t> BPETokenizer::encode(std::string_view text, bool add_bos) const {
    std::vector<std::int32_t> ids;
    if (add_bos && bos_id_ >= 0) {
        ids.push_back(bos_id_);
    }

    std::size_t pos = 0;
    while (pos < text.size()) {
        // Check for a special/control token at current position.
        bool matched_special = false;
        for (const auto& [tok_str, tok_id] : special_tokens_) {
            if (text.substr(pos, tok_str.size()) == tok_str) {
                ids.push_back(tok_id);
                pos += tok_str.size();
                matched_special = true;
                break;
            }
        }
        if (matched_special) continue;

        // Scan until the next special token occurrence.
        std::size_t next_special = text.size();
        for (const auto& [tok_str, _] : special_tokens_) {
            const std::size_t found = text.find(tok_str, pos);
            if (found != std::string_view::npos && found < next_special) {
                next_special = found;
            }
        }

        const auto chunk = text.substr(pos, next_special - pos);
        for (auto piece : pre_tokenize(chunk)) {
            encode_piece(piece, ids);
        }
        pos = next_special;
    }
    return ids;
}

std::string BPETokenizer::decode_token(std::int32_t id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= vocab_.size()) {
        return "";
    }
    const std::string& raw = vocab_[static_cast<std::size_t>(id)];
    if (is_special_or_control(id)) {
        return raw;
    }

    std::string out;
    out.reserve(raw.size());
    std::size_t idx = 0;
    std::uint32_t cp = 0;
    while (decode_next_utf8(raw, idx, cp)) {
        auto it = unicode_to_byte_.find(cp);
        if (it != unicode_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(encode_utf8(cp));
        }
    }
    return out;
}

std::string BPETokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string out;
    for (std::int32_t id : ids) {
        out.append(decode_token(id));
    }
    return out;
}

std::string BPETokenizer::apply_chat_template(
    std::string_view user_prompt,
    std::string_view system_prompt) const {
    std::string out;
    if (!system_prompt.empty()) {
        out += "<|im_start|>system\n";
        out.append(system_prompt);
        out += "<|im_end|>\n";
    }
    out += "<|im_start|>user\n";
    out.append(user_prompt);
    out += "<|im_end|>\n<|im_start|>assistant\n";
    return out;
}

} // namespace infer
