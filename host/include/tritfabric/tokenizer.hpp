// TritFabric — WP-1.5 standalone byte-level BPE tokenizer for Qwen4 (GGUF `gpt2` model, pre `qwen4`).
//
// Everything comes from the already-mapped GGUF metadata (tokenizer.ggml.tokens / merges /
// token_type / eos / padding): no tokenizer files, no llama.dll. Token texts and merge strings
// are string_views into the read-only mapping.
//
// encode() reproduces llama.cpp 104431274 llama_tokenize(add_special = true, parse_special):
//   1. parse_special: split the text on CONTROL tokens (longest text first); otherwise the
//      text is one fragment (this vocab has no USER_DEFINED tokens; add_bos / add_eos = false);
//   2. pre-tokenize each fragment with the QWEN35 split rules (unicode_regex_split_custom_qwen35:
//      contractions | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} | ' '?[^\s\p{L}\p{M}\p{N}]+[\r\n]* |
//      \s*[\r\n]+ | \s+(?!\S) | \s+), over code points decoded like the oracle (invalid UTF-8 bytes
//      become U+FFFD), with the oracle's Unicode flag table (unicode_flags.inc, generated);
//   3. GPT-2 byte-to-unicode encoding of each word, then the BPE merge loop (lowest merge rank,
//      then leftmost pair) over its UTF-8 characters; a merged symbol missing from the vocab
//      falls back to its single-byte tokens.
// decode() is llama_token_to_piece: byte-decoded text for NORMAL tokens, the raw text for
// CONTROL tokens only when special = true, nothing for UNUSED ones.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tritfabric {

class GgufFile;

class Tokenizer {
public:
    enum TokenType : int32_t { kNormal = 1, kUnknown = 2, kControl = 3, kUserDefined = 4, kUnused = 5, kByte = 6 };

    explicit Tokenizer(const GgufFile& gguf);  // throws std::runtime_error on missing / malformed metadata

    std::vector<int32_t> encode(std::string_view text, bool parse_special = false) const;
    std::string decode(int32_t id, bool special = false) const;
    std::string decode(std::span<const int32_t> ids, bool special = false) const;

    int32_t n_vocab() const { return static_cast<int32_t>(text_.size()); }
    int32_t eos() const { return eos_; }
    int32_t pad() const { return pad_; }
    // End-of-generation ids: eos plus the vocab's <|endoftext|>, <|im_end|>, <|fim_pad|>,
    // <|repo_name|>, <|file_sep|> (llama.cpp special_eog_ids auto-detection).
    const std::vector<int32_t>& eog() const { return eog_; }
    bool is_eog(int32_t id) const;
    int32_t token_id(std::string_view text) const;  // -1 when absent
    std::string_view token_text(int32_t id) const { return text_[static_cast<size_t>(id)]; }
    int32_t token_type(int32_t id) const { return type_[static_cast<size_t>(id)]; }

    // Pre-tokenizer only (tests): the words of one fragment, as UTF-8 (before byte encoding).
    std::vector<std::string> pre_tokenize(std::string_view text) const;

private:
    void bpe_word(const std::string& word, std::vector<int32_t>& out) const;
    int rank(std::string_view left, std::string_view right) const;

    std::vector<std::string_view> text_;
    std::vector<int32_t> type_;
    std::unordered_map<std::string_view, int32_t> to_id_;
    std::unordered_map<std::string_view, int32_t> merge_rank_;  // "left right" -> rank
    std::vector<int32_t> control_by_len_;  // CONTROL ids, longest text first
    std::vector<int32_t> eog_;
    int32_t eos_ = -1;
    int32_t pad_ = -1;
    std::string byte_enc_[256];                         // byte -> UTF-8 of its GPT-2 code point
    std::unordered_map<uint32_t, uint8_t> byte_dec_;    // GPT-2 code point -> byte
};

}  // namespace tritfabric
