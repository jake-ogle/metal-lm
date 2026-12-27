#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace metal_lm {

struct AddedToken {
    uint32_t id = 0;
    std::string content;
    bool special = false;
    bool lstrip = false;
    bool rstrip = false;
    bool normalized = false;
};

// Native C++20 BPE tokenizer parsing HuggingFace tokenizer.json directly.
// Supports ByteLevel BPE (Qwen2/2.5/3, Llama 3, Mistral3/Tekken) and
// SentencePiece-style ByteFallback BPE (Gemma 2/3, Llama 2, Mistral).
class Tokenizer {
public:
    static Tokenizer load_from_file(const std::filesystem::path& tokenizer_json_path);
    static Tokenizer load_from_dir(const std::filesystem::path& model_dir);

    std::vector<uint32_t> encode(std::string_view text, bool parse_special = true) const;
    std::string decode(const std::vector<uint32_t>& ids, bool skip_special_tokens = false) const;
    std::string decode_token(uint32_t id, bool skip_special_tokens = false) const;

    size_t vocab_size() const noexcept { return id_to_token_.size(); }
    bool is_special_token(uint32_t id) const noexcept;
    int32_t token_to_id(std::string_view token) const noexcept;
    std::string_view id_to_token(uint32_t id) const noexcept;

    // Stateful helper that buffers partial multi-byte UTF-8 sequences when streaming tokens.
    class StreamDecoder {
    public:
        explicit StreamDecoder(const Tokenizer& tok, bool skip_special = true)
            : tok_(tok), skip_special_(skip_special) {}

        std::string push(uint32_t token_id);
        std::string flush();

    private:
        const Tokenizer& tok_;
        bool skip_special_;
        std::string pending_;
    };

private:
    struct MergeResult {
        uint32_t rank;
        uint32_t merged_id;
    };

    void encode_segment(std::string_view text, std::vector<uint32_t>& out) const;
    void bpe_encode_chunk(std::string_view chunk, std::vector<uint32_t>& out) const;
    void append_decoded_token(uint32_t id, bool skip_special, std::string& out) const;

    std::unordered_map<std::string, uint32_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::vector<uint8_t> id_is_special_;
    std::vector<uint8_t> id_is_added_;

    // Key: (uint64_t(left_id) << 32) | right_id -> {merge_rank, merged_id}
    std::unordered_map<uint64_t, MergeResult> merges_;

    // Byte value [0..255] -> token ID (GPT-2 byte-level symbol or <0xXX> byte fallback).
    uint32_t byte_token_id_[256] = {};
    bool has_byte_token_[256] = {};
    // Inverse GPT-2 byte-level Unicode codepoint [0..511] -> byte value or -1.
    int16_t cp_to_byte_[512] = {};

    enum class PreTokenizerKind : uint8_t {
        Cl100k = 0,
        Tekken = 1,
        None = 2,
        O200k = 3,
    };

    std::vector<AddedToken> added_tokens_;
    int32_t added_single_byte_[256];
    std::unordered_map<uint16_t, std::vector<uint32_t>> added_by_prefix2_;
    bool use_byte_level_ = true;
    bool ignore_merges_ = false;
    bool byte_fallback_ = false;
    bool decode_byte_fallback_ = false;
    bool replace_space_with_metaspace_ = false;
    bool prepend_metaspace_ = false;
    bool decode_metaspace_ = false;
    bool fuse_unk_ = false;
    int32_t unk_token_id_ = -1;
    bool use_nfc_ = false;
    bool add_prefix_space_ = false;
    uint32_t max_number_len_ = 1;  // 1 for Qwen2/Tekken (\p{N}), 3 for Llama-3/o200k (\p{N}{1,3})
    bool punct_includes_slash_ = true;  // Tekken and o200k_base use [\r\n/]*
    PreTokenizerKind pretokenizer_kind_ = PreTokenizerKind::Cl100k;
};

} // namespace metal_lm
