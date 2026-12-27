#include "metal_lm/tokenizer.h"

#include "tokenizer/unicode_tables.h"

#include <CoreFoundation/CoreFoundation.h>
#include <yyjson.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace metal_lm {

namespace {

std::string read_file_bytes(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open tokenizer file: " + p.string());
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void append_utf8(uint32_t cp, std::string& out) {
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

// Decodes one UTF-8 codepoint starting at text[pos], advancing pos.
// Invalid bytes are decoded as replacement U+FFFD and advance by 1.
uint32_t next_utf8_cp(std::string_view text, size_t& pos) noexcept {
    const uint8_t b0 = static_cast<uint8_t>(text[pos]);
    if (b0 < 0x80u) {
        pos += 1;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < text.size()) {
        const uint8_t b1 = static_cast<uint8_t>(text[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            pos += 2;
            return ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < text.size()) {
        const uint8_t b1 = static_cast<uint8_t>(text[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(text[pos + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            pos += 3;
            return ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < text.size()) {
        const uint8_t b1 = static_cast<uint8_t>(text[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(text[pos + 2]);
        const uint8_t b3 = static_cast<uint8_t>(text[pos + 3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            pos += 4;
            return ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
                   ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
        }
    }
    pos += 1;
    return 0xFFFDu;
}

bool is_all_ascii(std::string_view s) noexcept {
    for (unsigned char c : s) {
        if (c >= 0x80u) return false;
    }
    return true;
}

std::string normalize_nfc(std::string_view text) {
    if (text.empty() || is_all_ascii(text)) {
        return std::string(text);
    }

    CFStringRef cf = CFStringCreateWithBytes(
        kCFAllocatorDefault,
        reinterpret_cast<const UInt8*>(text.data()),
        static_cast<CFIndex>(text.size()),
        kCFStringEncodingUTF8,
        false);
    if (!cf) return std::string(text);

    CFMutableStringRef mut = CFStringCreateMutableCopy(kCFAllocatorDefault, 0, cf);
    CFRelease(cf);
    if (!mut) return std::string(text);

    CFStringNormalize(mut, kCFStringNormalizationFormC);

    CFIndex max_bytes =
        CFStringGetMaximumSizeForEncoding(CFStringGetLength(mut), kCFStringEncodingUTF8) + 1;
    if (max_bytes <= 0) {
        CFRelease(mut);
        return std::string(text);
    }
    std::string out(static_cast<size_t>(max_bytes), '\0');
    CFIndex used = 0;
    CFStringGetBytes(mut,
                     CFRangeMake(0, CFStringGetLength(mut)),
                     kCFStringEncodingUTF8,
                     0,
                     false,
                     reinterpret_cast<UInt8*>(out.data()),
                     max_bytes,
                     &used);
    CFRelease(mut);
    out.resize(static_cast<size_t>(used));
    return out;
}

// GPT-2 bytes_to_unicode bijection: returns codepoint for byte [0..255].
std::array<uint32_t, 256> build_gpt2_byte_to_cp() {
    std::array<uint32_t, 256> map{};
    std::array<bool, 256> direct{};
    for (int b = '!'; b <= '~'; ++b) direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;

    uint32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        map[b] = direct[b] ? static_cast<uint32_t>(b) : next_cp++;
    }
    return map;
}

inline uint32_t ascii_lower(uint32_t cp) noexcept {
    return (cp >= 'A' && cp <= 'Z') ? (cp + 32u) : cp;
}

inline bool is_nl(uint32_t cp) noexcept {
    return cp == '\r' || cp == '\n';
}

inline bool is_punct(uint32_t cp) noexcept {
    return !unicode::is_space(cp) && !unicode::is_letter(cp) && !unicode::is_number(cp);
}

// Matches the Qwen2 / Llama-3 pre-tokenizer regex exactly:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,max_num}|
//  ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::pair<size_t, size_t>> pretokenize_cl100k(std::string_view text,
                                                          uint32_t max_number_len) {
    std::vector<uint32_t> cps;
    std::vector<size_t> offsets;
    cps.reserve(text.size());
    offsets.reserve(text.size() + 1);

    size_t pos = 0;
    while (pos < text.size()) {
        offsets.push_back(pos);
        cps.push_back(next_utf8_cp(text, pos));
    }
    offsets.push_back(text.size());

    const size_t n = cps.size();
    std::vector<std::pair<size_t, size_t>> spans;
    spans.reserve(n / 2 + 1);

    size_t i = 0;
    while (i < n) {
        size_t j = i;
        const uint32_t c0 = cps[i];

        // Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (c0 == '\'' && i + 1 < n) {
            uint32_t c1 = ascii_lower(cps[i + 1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                j = i + 2;
            } else if (i + 2 < n) {
                uint32_t c2 = ascii_lower(cps[i + 2]);
                if ((c1 == 'r' && c2 == 'e') ||
                    (c1 == 'v' && c2 == 'e') ||
                    (c1 == 'l' && c2 == 'l')) {
                    j = i + 3;
                }
            }
        }

        // Alt 2: [^\r\n\p{L}\p{N}]?\p{L}+
        if (j == i) {
            if (unicode::is_letter(c0)) {
                j = i + 1;
                while (j < n && unicode::is_letter(cps[j])) ++j;
            } else if (!is_nl(c0) && !unicode::is_number(c0) &&
                       i + 1 < n && unicode::is_letter(cps[i + 1])) {
                j = i + 2;
                while (j < n && unicode::is_letter(cps[j])) ++j;
            }
        }

        // Alt 3: \p{N}{1,max_number_len}
        if (j == i && unicode::is_number(c0)) {
            j = i + 1;
            const size_t limit = std::min(n, i + static_cast<size_t>(max_number_len));
            while (j < limit && unicode::is_number(cps[j])) ++j;
        }

        // Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
        if (j == i) {
            size_t k = i;
            if (c0 == ' ' && i + 1 < n && is_punct(cps[i + 1])) {
                k = i + 1;
            }
            if (k < n && is_punct(cps[k])) {
                j = k + 1;
                while (j < n && is_punct(cps[j])) ++j;
                while (j < n && is_nl(cps[j])) ++j;
            }
        }

        // Alt 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (j == i && unicode::is_space(c0)) {
            size_t k = i;
            size_t last_nl = n;  // sentinel: none found
            while (k < n && unicode::is_space(cps[k])) {
                if (is_nl(cps[k])) last_nl = k;
                ++k;
            }
            if (last_nl != n) {
                // Alt 5: \s*[\r\n]+
                j = last_nl + 1;
            } else if (k == n) {
                // Alt 6: trailing whitespace at end of string
                j = k;
            } else if (k - i > 1) {
                // Alt 6: \s+(?!\S) leaves the last whitespace char for next match
                j = k - 1;
            } else {
                // Alt 7: single whitespace char before \S
                j = k;
            }
        }

        // Defensive fallback: always advance at least 1 codepoint
        if (j == i) j = i + 1;

        spans.emplace_back(offsets[i], offsets[j]);
        i = j;
    }

    return spans;
}

// Matches cased-Unicode pre-tokenizer regexes exactly:
// Tekken (Mistral3):
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|
//   \p{N}{1,max_num}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
// O200k (GPT-4o / Inkling-2-Mini): same word branches with optional trailing
// (?i:'s|'t|'re|'ve|'m|'ll|'d)? and optional '/' in the punctuation tail.
std::vector<std::pair<size_t, size_t>> pretokenize_cased_unicode(std::string_view text,
                                                                 uint32_t max_number_len,
                                                                 bool with_contractions,
                                                                 bool punct_includes_slash) {
    std::vector<uint32_t> cps;
    std::vector<size_t> offsets;
    cps.reserve(text.size());
    offsets.reserve(text.size() + 1);

    size_t pos = 0;
    while (pos < text.size()) {
        offsets.push_back(pos);
        cps.push_back(next_utf8_cp(text, pos));
    }
    offsets.push_back(text.size());

    const size_t n = cps.size();
    std::vector<std::pair<size_t, size_t>> spans;
    spans.reserve(n / 2 + 1);

    // Matches optional (?i:'s|'t|'re|'ve|'m|'ll|'d)? at k.
    auto match_contraction = [&](size_t k) -> size_t {
        if (!with_contractions || k + 1 >= n || cps[k] != '\'') return k;
        const uint32_t c1 = ascii_lower(cps[k + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
            return k + 2;
        }
        if (k + 2 < n) {
            const uint32_t c2 = ascii_lower(cps[k + 2]);
            if ((c1 == 'r' && c2 == 'e') ||
                (c1 == 'v' && c2 == 'e') ||
                (c1 == 'l' && c2 == 'l')) {
                return k + 3;
            }
        }
        return k;
    };

    // Matches [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+ at k (greedy with exact backtracking).
    auto match_u_star_l_plus = [&](size_t k) -> size_t {
        if (k >= n) return k;
        size_t u_end = k;
        while (u_end < n && unicode::is_tekken_upper(cps[u_end])) ++u_end;
        if (u_end < n && unicode::is_tekken_lower(cps[u_end])) {
            size_t l_end = u_end + 1;
            while (l_end < n && unicode::is_tekken_lower(cps[l_end])) ++l_end;
            return match_contraction(l_end);
        }
        // Backtrack U* to the last codepoint in [k, u_end) that is also in L.
        for (size_t p = u_end; p > k; --p) {
            if (unicode::is_tekken_lower(cps[p - 1])) {
                return match_contraction(p);
            }
        }
        return k;  // failed
    };

    // Matches [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]* at k.
    auto match_u_plus_l_star = [&](size_t k) -> size_t {
        if (k >= n || !unicode::is_tekken_upper(cps[k])) return k;
        size_t u_end = k + 1;
        while (u_end < n && unicode::is_tekken_upper(cps[u_end])) ++u_end;
        size_t l_end = u_end;
        while (l_end < n && unicode::is_tekken_lower(cps[l_end])) ++l_end;
        return match_contraction(l_end);
    };

    size_t i = 0;
    while (i < n) {
        size_t j = i;
        const uint32_t c0 = cps[i];
        const bool can_prefix = !is_nl(c0) && !unicode::is_letter(c0) && !unicode::is_number(c0);

        // Alt 1: [^\r\n\p{L}\p{N}]? U* L+ (?i:'s|'t|'re|'ve|'m|'ll|'d)?
        if (can_prefix && i + 1 < n) {
            size_t end = match_u_star_l_plus(i + 1);
            if (end > i + 1) j = end;
        }
        if (j == i) {
            size_t end = match_u_star_l_plus(i);
            if (end > i) j = end;
        }

        // Alt 2: [^\r\n\p{L}\p{N}]? U+ L* (?i:'s|'t|'re|'ve|'m|'ll|'d)?
        if (j == i) {
            if (can_prefix && i + 1 < n) {
                size_t end = match_u_plus_l_star(i + 1);
                if (end > i + 1) j = end;
            }
            if (j == i) {
                size_t end = match_u_plus_l_star(i);
                if (end > i) j = end;
            }
        }

        // Alt 3: \p{N}{1,max_number_len}
        if (j == i && unicode::is_number(c0)) {
            j = i + 1;
            const size_t limit = std::min(n, i + static_cast<size_t>(max_number_len));
            while (j < limit && unicode::is_number(cps[j])) ++j;
        }

        // Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n/]* (or [\r\n]* when punct_includes_slash is false)
        if (j == i) {
            size_t k = i;
            if (c0 == ' ' && i + 1 < n && is_punct(cps[i + 1])) {
                k = i + 1;
            }
            if (k < n && is_punct(cps[k])) {
                j = k + 1;
                while (j < n && is_punct(cps[j])) ++j;
                while (j < n && (is_nl(cps[j]) || (punct_includes_slash && cps[j] == '/'))) ++j;
            }
        }

        // Alt 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (j == i && unicode::is_space(c0)) {
            size_t k = i;
            size_t last_nl = n;
            while (k < n && unicode::is_space(cps[k])) {
                if (is_nl(cps[k])) last_nl = k;
                ++k;
            }
            if (last_nl != n) {
                j = last_nl + 1;
            } else if (k == n) {
                j = k;
            } else if (k - i > 1) {
                j = k - 1;
            } else {
                j = k;
            }
        }

        if (j == i) j = i + 1;
        spans.emplace_back(offsets[i], offsets[j]);
        i = j;
    }

    return spans;
}

std::vector<std::pair<size_t, size_t>> pretokenize_tekken(std::string_view text,
                                                          uint32_t max_number_len) {
    return pretokenize_cased_unicode(text, max_number_len,
                                     /*with_contractions=*/false,
                                     /*punct_includes_slash=*/true);
}

std::vector<std::pair<size_t, size_t>> pretokenize_o200k(std::string_view text,
                                                         uint32_t max_number_len,
                                                         bool punct_includes_slash) {
    return pretokenize_cased_unicode(text, max_number_len,
                                     /*with_contractions=*/true,
                                     punct_includes_slash);
}

constexpr std::string_view kMetaspace = "\xE2\x96\x81";  // U+2581 '▁'

int hex_digit_value(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    return -1;
}

// Parses SentencePiece byte-fallback token "<0x00>".."<0xFF>". Returns -1 if not a byte token.
int parse_byte_fallback_token(std::string_view s) noexcept {
    if (s.size() != 6 || s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') {
        return -1;
    }
    const int hi = hex_digit_value(s[3]);
    const int lo = hex_digit_value(s[4]);
    if (hi < 0 || lo < 0) return -1;
    return (hi << 4) | lo;
}

void inspect_normalizer_json(yyjson_val* norm,
                             bool& use_nfc,
                             bool& replace_space_metaspace,
                             bool& prepend_metaspace) {
    if (!norm || !yyjson_is_obj(norm)) return;
    yyjson_val* type_v = yyjson_obj_get(norm, "type");
    if (!type_v || !yyjson_is_str(type_v)) return;
    std::string_view type(yyjson_get_str(type_v), yyjson_get_len(type_v));

    if (type == "Sequence") {
        yyjson_val* arr = yyjson_obj_get(norm, "normalizers");
        if (arr && yyjson_is_arr(arr)) {
            size_t idx = 0, max = 0;
            yyjson_val* item = nullptr;
            yyjson_arr_foreach(arr, idx, max, item) {
                inspect_normalizer_json(item, use_nfc, replace_space_metaspace, prepend_metaspace);
            }
        }
    } else if (type == "NFC") {
        use_nfc = true;
    } else if (type == "Replace") {
        yyjson_val* pat = yyjson_obj_get(norm, "pattern");
        yyjson_val* pat_s = pat ? yyjson_obj_get(pat, "String") : nullptr;
        yyjson_val* content = yyjson_obj_get(norm, "content");
        if (pat_s && yyjson_is_str(pat_s) && content && yyjson_is_str(content)) {
            std::string_view from(yyjson_get_str(pat_s), yyjson_get_len(pat_s));
            std::string_view to(yyjson_get_str(content), yyjson_get_len(content));
            if (from == " " && to == kMetaspace) {
                replace_space_metaspace = true;
            }
        }
    } else if (type == "Prepend") {
        yyjson_val* prep = yyjson_obj_get(norm, "prepend");
        if (prep && yyjson_is_str(prep)) {
            std::string_view s(yyjson_get_str(prep), yyjson_get_len(prep));
            if (s == kMetaspace) {
                prepend_metaspace = true;
            }
        }
    }
}

void inspect_decoder_json(yyjson_val* dec,
                          bool& has_byte_level,
                          bool& decode_metaspace,
                          bool& decode_byte_fallback) {
    if (!dec || !yyjson_is_obj(dec)) return;
    yyjson_val* type_v = yyjson_obj_get(dec, "type");
    if (!type_v || !yyjson_is_str(type_v)) return;
    std::string_view type(yyjson_get_str(type_v), yyjson_get_len(type_v));

    if (type == "Sequence") {
        yyjson_val* arr = yyjson_obj_get(dec, "decoders");
        if (arr && yyjson_is_arr(arr)) {
            size_t idx = 0, max = 0;
            yyjson_val* item = nullptr;
            yyjson_arr_foreach(arr, idx, max, item) {
                inspect_decoder_json(item, has_byte_level, decode_metaspace, decode_byte_fallback);
            }
        }
    } else if (type == "ByteLevel") {
        has_byte_level = true;
    } else if (type == "ByteFallback") {
        decode_byte_fallback = true;
    } else if (type == "Metaspace") {
        decode_metaspace = true;
    } else if (type == "Replace") {
        yyjson_val* pat = yyjson_obj_get(dec, "pattern");
        yyjson_val* pat_s = pat ? yyjson_obj_get(pat, "String") : nullptr;
        yyjson_val* content = yyjson_obj_get(dec, "content");
        if (pat_s && yyjson_is_str(pat_s) && content && yyjson_is_str(content)) {
            std::string_view from(yyjson_get_str(pat_s), yyjson_get_len(pat_s));
            std::string_view to(yyjson_get_str(content), yyjson_get_len(content));
            if (from == kMetaspace && to == " ") {
                decode_metaspace = true;
            }
        }
    }
}

void inspect_pretokenizer_json(yyjson_val* pt,
                               uint32_t& max_number_len,
                               bool& add_prefix_space,
                               bool& is_o200k,
                               bool& is_tekken,
                               bool& punct_includes_slash,
                               bool& has_cl100k_regex,
                               bool& has_byte_level,
                               bool& replace_space_metaspace,
                               bool& prepend_metaspace,
                               bool& decode_metaspace) {
    if (!pt || !yyjson_is_obj(pt)) return;
    yyjson_val* type_v = yyjson_obj_get(pt, "type");
    if (!type_v || !yyjson_is_str(type_v)) return;
    std::string_view type(yyjson_get_str(type_v), yyjson_get_len(type_v));

    if (type == "Sequence") {
        yyjson_val* arr = yyjson_obj_get(pt, "pretokenizers");
        if (arr && yyjson_is_arr(arr)) {
            size_t idx = 0, max = 0;
            yyjson_val* item = nullptr;
            yyjson_arr_foreach(arr, idx, max, item) {
                inspect_pretokenizer_json(item, max_number_len, add_prefix_space,
                                          is_o200k, is_tekken, punct_includes_slash,
                                          has_cl100k_regex, has_byte_level,
                                          replace_space_metaspace, prepend_metaspace,
                                          decode_metaspace);
            }
        }
    } else if (type == "Split") {
        yyjson_val* pat = yyjson_obj_get(pt, "pattern");
        yyjson_val* re = pat ? yyjson_obj_get(pat, "Regex") : nullptr;
        if (re && yyjson_is_str(re)) {
            std::string_view s(yyjson_get_str(re), yyjson_get_len(re));
            if (s.find("\\p{Lu}") != std::string_view::npos &&
                s.find("\\p{Ll}") != std::string_view::npos) {
                if (s.find("(?i:") != std::string_view::npos) {
                    is_o200k = true;
                } else {
                    is_tekken = true;
                }
                punct_includes_slash = (s.find("[\\r\\n/]*") != std::string_view::npos);
            } else {
                has_cl100k_regex = true;
            }
            if (s.find("\\p{N}{1,3}") != std::string_view::npos) {
                max_number_len = 3;
            } else if (s.find("\\p{N}") != std::string_view::npos) {
                max_number_len = 1;
            }
        }
    } else if (type == "ByteLevel") {
        has_byte_level = true;
        yyjson_val* aps = yyjson_obj_get(pt, "add_prefix_space");
        if (aps && yyjson_is_bool(aps)) {
            add_prefix_space = yyjson_get_bool(aps);
        }
    } else if (type == "Metaspace") {
        replace_space_metaspace = true;
        decode_metaspace = true;
        bool should_prepend = true;
        if (yyjson_val* ps = yyjson_obj_get(pt, "prepend_scheme"); ps && yyjson_is_str(ps)) {
            std::string_view scheme(yyjson_get_str(ps), yyjson_get_len(ps));
            should_prepend = (scheme != "never");
        } else if (yyjson_val* aps = yyjson_obj_get(pt, "add_prefix_space"); aps && yyjson_is_bool(aps)) {
            should_prepend = yyjson_get_bool(aps);
        }
        if (should_prepend) prepend_metaspace = true;
    }
}

// Returns number of trailing incomplete UTF-8 bytes at end of s (0 if valid/complete).
size_t incomplete_utf8_tail_len(std::string_view s) noexcept {
    if (s.empty()) return 0;
    const size_t n = s.size();
    // Look back up to 3 bytes for a UTF-8 lead byte.
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        uint8_t b = static_cast<uint8_t>(s[n - back]);
        if ((b & 0xC0u) == 0x80u) continue;  // continuation byte
        size_t expected = 1;
        if ((b & 0xE0u) == 0xC0u) expected = 2;
        else if ((b & 0xF0u) == 0xE0u) expected = 3;
        else if ((b & 0xF8u) == 0xF0u) expected = 4;
        else return 0;  // ASCII or invalid lead byte
        return (back < expected) ? back : 0;
    }
    return 0;
}

} // namespace

Tokenizer Tokenizer::load_from_file(const std::filesystem::path& tokenizer_json_path) {
    std::string raw = read_file_bytes(tokenizer_json_path);

    yyjson_read_err err{};
    yyjson_doc* doc = yyjson_read_opts(raw.data(), raw.size(), 0, nullptr, &err);
    if (!doc) {
        throw std::runtime_error("Failed to parse " + tokenizer_json_path.string() + ": " +
                                 (err.msg ? err.msg : "json error"));
    }
    struct DocGuard {
        yyjson_doc* d;
        ~DocGuard() { yyjson_doc_free(d); }
    } guard{doc};

    yyjson_val* root = yyjson_doc_get_root(doc);
    if (!root || !yyjson_is_obj(root)) {
        throw std::runtime_error("tokenizer.json root is not a JSON object");
    }

    Tokenizer tok;
    std::fill(std::begin(tok.cp_to_byte_), std::end(tok.cp_to_byte_), static_cast<int16_t>(-1));
    std::fill(std::begin(tok.added_single_byte_), std::end(tok.added_single_byte_), -1);

    // Normalizer
    inspect_normalizer_json(yyjson_obj_get(root, "normalizer"),
                            tok.use_nfc_,
                            tok.replace_space_with_metaspace_,
                            tok.prepend_metaspace_);

    // Pre-tokenizer
    bool is_o200k = false;
    bool is_tekken = false;
    bool has_cl100k_regex = false;
    bool has_byte_level_pt = false;
    inspect_pretokenizer_json(yyjson_obj_get(root, "pre_tokenizer"),
                              tok.max_number_len_,
                              tok.add_prefix_space_,
                              is_o200k,
                              is_tekken,
                              tok.punct_includes_slash_,
                              has_cl100k_regex,
                              has_byte_level_pt,
                              tok.replace_space_with_metaspace_,
                              tok.prepend_metaspace_,
                              tok.decode_metaspace_);

    // Decoder
    bool has_byte_level_dec = false;
    inspect_decoder_json(yyjson_obj_get(root, "decoder"),
                         has_byte_level_dec,
                         tok.decode_metaspace_,
                         tok.decode_byte_fallback_);

    // Model vocab & merges
    yyjson_val* model = yyjson_obj_get(root, "model");
    if (!model || !yyjson_is_obj(model)) {
        throw std::runtime_error("Missing 'model' section in tokenizer.json");
    }

    if (yyjson_val* im = yyjson_obj_get(model, "ignore_merges"); im && yyjson_is_bool(im)) {
        tok.ignore_merges_ = yyjson_get_bool(im);
    }
    if (yyjson_val* bf = yyjson_obj_get(model, "byte_fallback"); bf && yyjson_is_bool(bf)) {
        tok.byte_fallback_ = yyjson_get_bool(bf);
    }
    if (yyjson_val* fu = yyjson_obj_get(model, "fuse_unk"); fu && yyjson_is_bool(fu)) {
        tok.fuse_unk_ = yyjson_get_bool(fu);
    }

    tok.use_byte_level_ = (!tok.byte_fallback_ && !tok.decode_byte_fallback_) ||
                          has_byte_level_pt || has_byte_level_dec;
    if (is_o200k) {
        tok.pretokenizer_kind_ = PreTokenizerKind::O200k;
    } else if (is_tekken) {
        tok.pretokenizer_kind_ = PreTokenizerKind::Tekken;
    } else if (has_cl100k_regex || tok.use_byte_level_) {
        tok.pretokenizer_kind_ = PreTokenizerKind::Cl100k;
    } else {
        tok.pretokenizer_kind_ = PreTokenizerKind::None;
    }

    yyjson_val* vocab = yyjson_obj_get(model, "vocab");
    if (!vocab || !yyjson_is_obj(vocab)) {
        throw std::runtime_error("Missing 'model.vocab' in tokenizer.json");
    }

    uint32_t max_id = 0;
    constexpr uint64_t kMaxVocabId = 4000000ull;
    const size_t vocab_count = yyjson_obj_size(vocab);
    tok.vocab_.reserve(vocab_count + 256);

    {
        size_t idx = 0, max = 0;
        yyjson_val* k = nullptr;
        yyjson_val* v = nullptr;
        yyjson_obj_foreach(vocab, idx, max, k, v) {
            if (!yyjson_is_str(k) || !yyjson_is_uint(v)) {
                throw std::runtime_error("Invalid entry in tokenizer.json model.vocab");
            }
            const uint64_t raw_id = yyjson_get_uint(v);
            if (raw_id > kMaxVocabId) {
                throw std::runtime_error("Token ID out of supported range in tokenizer.json: " +
                                         std::to_string(raw_id));
            }
            uint32_t id = static_cast<uint32_t>(raw_id);
            std::string piece(yyjson_get_str(k), yyjson_get_len(k));
            tok.vocab_.emplace(std::move(piece), id);
            if (id > max_id) max_id = id;
        }
    }

    // Added tokens
    if (yyjson_val* added = yyjson_obj_get(root, "added_tokens"); added && yyjson_is_arr(added)) {
        size_t idx = 0, max = 0;
        yyjson_val* item = nullptr;
        yyjson_arr_foreach(added, idx, max, item) {
            if (!yyjson_is_obj(item)) continue;
            yyjson_val* id_v = yyjson_obj_get(item, "id");
            yyjson_val* content_v = yyjson_obj_get(item, "content");
            if (!id_v || !yyjson_is_uint(id_v) || !content_v || !yyjson_is_str(content_v)) continue;
            const size_t content_len = yyjson_get_len(content_v);
            if (content_len == 0) continue;
            const uint64_t raw_id = yyjson_get_uint(id_v);
            if (raw_id > kMaxVocabId) {
                throw std::runtime_error("Added token ID out of supported range in tokenizer.json: " +
                                         std::to_string(raw_id));
            }

            AddedToken at;
            at.id = static_cast<uint32_t>(raw_id);
            at.content.assign(yyjson_get_str(content_v), content_len);
            if (yyjson_val* v = yyjson_obj_get(item, "special"); v && yyjson_is_bool(v))
                at.special = yyjson_get_bool(v);
            if (yyjson_val* v = yyjson_obj_get(item, "lstrip"); v && yyjson_is_bool(v))
                at.lstrip = yyjson_get_bool(v);
            if (yyjson_val* v = yyjson_obj_get(item, "rstrip"); v && yyjson_is_bool(v))
                at.rstrip = yyjson_get_bool(v);
            if (yyjson_val* v = yyjson_obj_get(item, "normalized"); v && yyjson_is_bool(v))
                at.normalized = yyjson_get_bool(v);

            if (at.id > max_id) max_id = at.id;
            tok.vocab_[at.content] = at.id;
            tok.added_tokens_.push_back(std::move(at));
        }
    }

    // Sort added tokens longest-first so prefix overlaps match greedily.
    std::sort(tok.added_tokens_.begin(), tok.added_tokens_.end(),
              [](const AddedToken& a, const AddedToken& b) {
                  return a.content.size() > b.content.size();
              });
    for (uint32_t i = 0; i < tok.added_tokens_.size(); ++i) {
        const auto& c = tok.added_tokens_[i].content;
        if (c.size() == 1) {
            uint8_t b0 = static_cast<uint8_t>(c[0]);
            if (tok.added_single_byte_[b0] < 0) {
                tok.added_single_byte_[b0] = static_cast<int32_t>(i);
            }
        } else if (c.size() >= 2) {
            uint16_t key = (static_cast<uint16_t>(static_cast<uint8_t>(c[0])) << 8) |
                           static_cast<uint16_t>(static_cast<uint8_t>(c[1]));
            tok.added_by_prefix2_[key].push_back(i);
        }
    }

    // Populate id -> token string & flags
    tok.id_to_token_.resize(static_cast<size_t>(max_id) + 1);
    tok.id_is_special_.assign(static_cast<size_t>(max_id) + 1, 0);
    tok.id_is_added_.assign(static_cast<size_t>(max_id) + 1, 0);

    for (const auto& [piece, id] : tok.vocab_) {
        tok.id_to_token_[id] = piece;
    }
    for (const auto& at : tok.added_tokens_) {
        tok.id_to_token_[at.id] = at.content;
        tok.id_is_added_[at.id] = 1;
        if (at.special) tok.id_is_special_[at.id] = 1;
    }

    // Unknown token ID (used by SentencePiece / ByteFallback BPE)
    if (yyjson_val* unk = yyjson_obj_get(model, "unk_token")) {
        std::string_view unk_s;
        if (yyjson_is_str(unk)) {
            unk_s = {yyjson_get_str(unk), yyjson_get_len(unk)};
        } else if (yyjson_is_obj(unk)) {
            if (yyjson_val* c = yyjson_obj_get(unk, "content"); c && yyjson_is_str(c)) {
                unk_s = {yyjson_get_str(c), yyjson_get_len(c)};
            }
        }
        if (!unk_s.empty()) {
            if (auto it = tok.vocab_.find(std::string(unk_s)); it != tok.vocab_.end()) {
                tok.unk_token_id_ = static_cast<int32_t>(it->second);
            }
        }
    }

    // Build byte <-> token_id table
    if (tok.use_byte_level_) {
        const auto byte_to_cp = build_gpt2_byte_to_cp();
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = byte_to_cp[b];
            tok.cp_to_byte_[cp] = static_cast<int16_t>(b);

            std::string utf8;
            append_utf8(cp, utf8);
            auto it = tok.vocab_.find(utf8);
            if (it == tok.vocab_.end()) {
                throw std::runtime_error("Byte-level symbol missing from vocab for byte " +
                                         std::to_string(b));
            }
            tok.byte_token_id_[b] = it->second;
            tok.has_byte_token_[b] = true;
        }
    } else {
        static constexpr char kHex[] = "0123456789ABCDEF";
        std::string key = "<0x00>";
        for (int b = 0; b < 256; ++b) {
            key[3] = kHex[(b >> 4) & 0xF];
            key[4] = kHex[b & 0xF];
            if (auto it = tok.vocab_.find(key); it != tok.vocab_.end()) {
                tok.byte_token_id_[b] = it->second;
                tok.has_byte_token_[b] = true;
            }
        }
    }

    // Parse BPE merges (supports both "a b" string entries and ["a", "b"] array entries)
    yyjson_val* merges = yyjson_obj_get(model, "merges");
    if (merges && yyjson_is_arr(merges)) {
        tok.merges_.reserve(yyjson_arr_size(merges));
        size_t idx = 0, max = 0;
        yyjson_val* entry = nullptr;
        std::string left_s, right_s, merged_s;
        uint32_t rank = 0;

        yyjson_arr_foreach(merges, idx, max, entry) {
            std::string_view left_v, right_v;
            if (yyjson_is_str(entry)) {
                std::string_view line(yyjson_get_str(entry), yyjson_get_len(entry));
                size_t sp = line.find(' ');
                if (sp == std::string_view::npos) {
                    ++rank;
                    continue;
                }
                left_v = line.substr(0, sp);
                right_v = line.substr(sp + 1);
            } else if (yyjson_is_arr(entry) && yyjson_arr_size(entry) == 2) {
                yyjson_val* a = yyjson_arr_get(entry, 0);
                yyjson_val* b = yyjson_arr_get(entry, 1);
                if (!yyjson_is_str(a) || !yyjson_is_str(b)) {
                    ++rank;
                    continue;
                }
                left_v = {yyjson_get_str(a), yyjson_get_len(a)};
                right_v = {yyjson_get_str(b), yyjson_get_len(b)};
            } else {
                ++rank;
                continue;
            }

            left_s.assign(left_v);
            right_s.assign(right_v);
            merged_s.clear();
            merged_s.reserve(left_v.size() + right_v.size());
            merged_s.append(left_v);
            merged_s.append(right_v);

            auto it_l = tok.vocab_.find(left_s);
            auto it_r = tok.vocab_.find(right_s);
            auto it_m = tok.vocab_.find(merged_s);
            if (it_l != tok.vocab_.end() && it_r != tok.vocab_.end() && it_m != tok.vocab_.end()) {
                uint64_t key = (static_cast<uint64_t>(it_l->second) << 32) |
                               static_cast<uint64_t>(it_r->second);
                tok.merges_.emplace(key, MergeResult{rank, it_m->second});
            }
            ++rank;
        }
    }

    return tok;
}

Tokenizer Tokenizer::load_from_dir(const std::filesystem::path& model_dir) {
    return load_from_file(model_dir / "tokenizer.json");
}

void Tokenizer::bpe_encode_chunk(std::string_view chunk, std::vector<uint32_t>& out) const {
    if (chunk.empty()) return;

    std::vector<uint32_t> syms;
    if (use_byte_level_) {
        // Fast path: 1 byte -> 1 token
        if (chunk.size() == 1) {
            out.push_back(byte_token_id_[static_cast<uint8_t>(chunk[0])]);
            return;
        }
        if (ignore_merges_) {
            std::string whole;
            whole.reserve(chunk.size() * 2);
            for (unsigned char c : chunk) {
                whole.append(id_to_token_[byte_token_id_[c]]);
            }
            if (auto it = vocab_.find(whole);
                it != vocab_.end() && it->second < id_is_added_.size() && !id_is_added_[it->second]) {
                out.push_back(it->second);
                return;
            }
        }
        syms.reserve(chunk.size());
        for (unsigned char c : chunk) {
            syms.push_back(byte_token_id_[c]);
        }
    } else {
        if (ignore_merges_) {
            if (auto it = vocab_.find(std::string(chunk));
                it != vocab_.end() && it->second < id_is_added_.size() && !id_is_added_[it->second]) {
                out.push_back(it->second);
                return;
            }
        }
        // SentencePiece / ByteFallback BPE: map each UTF-8 char directly or fall back to <0xXX> bytes.
        syms.reserve(chunk.size());
        std::string cp_utf8;
        size_t pos = 0;
        while (pos < chunk.size()) {
            const size_t start = pos;
            (void)next_utf8_cp(chunk, pos);
            std::string_view piece = chunk.substr(start, pos - start);
            cp_utf8.assign(piece);
            if (auto it = vocab_.find(cp_utf8); it != vocab_.end()) {
                syms.push_back(it->second);
            } else if (byte_fallback_) {
                for (unsigned char b : piece) {
                    if (has_byte_token_[b]) {
                        syms.push_back(byte_token_id_[b]);
                    } else if (unk_token_id_ >= 0) {
                        uint32_t uid = static_cast<uint32_t>(unk_token_id_);
                        if (!fuse_unk_ || syms.empty() || syms.back() != uid) {
                            syms.push_back(uid);
                        }
                    }
                }
            } else if (unk_token_id_ >= 0) {
                uint32_t uid = static_cast<uint32_t>(unk_token_id_);
                if (!fuse_unk_ || syms.empty() || syms.back() != uid) {
                    syms.push_back(uid);
                }
            }
        }
    }

    if (syms.size() <= 1) {
        out.insert(out.end(), syms.begin(), syms.end());
        return;
    }

    // Small chunks: simple linear scan avoids heap overhead.
    if (syms.size() <= 64) {
        while (syms.size() >= 2) {
            uint32_t best_rank = std::numeric_limits<uint32_t>::max();
            uint32_t best_left = 0;
            uint32_t best_right = 0;
            uint32_t best_merged = 0;

            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                uint64_t key = (static_cast<uint64_t>(syms[i]) << 32) |
                               static_cast<uint64_t>(syms[i + 1]);
                if (auto it = merges_.find(key); it != merges_.end()) {
                    if (it->second.rank < best_rank) {
                        best_rank = it->second.rank;
                        best_left = syms[i];
                        best_right = syms[i + 1];
                        best_merged = it->second.merged_id;
                    }
                }
            }

            if (best_rank == std::numeric_limits<uint32_t>::max()) {
                break;
            }

            // Merge all non-overlapping left-to-right occurrences of (best_left, best_right).
            size_t w = 0;
            for (size_t r = 0; r < syms.size(); ) {
                if (r + 1 < syms.size() && syms[r] == best_left && syms[r + 1] == best_right) {
                    syms[w++] = best_merged;
                    r += 2;
                } else {
                    syms[w++] = syms[r++];
                }
            }
            syms.resize(w);
        }

        out.insert(out.end(), syms.begin(), syms.end());
        return;
    }

    // Large chunks (e.g. SentencePiece without regex pre-tokenizer): O(N log N) min-heap + linked list.
    const uint32_t n = static_cast<uint32_t>(syms.size());
    constexpr uint32_t kNil = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> prev(n), next(n);
    std::vector<uint8_t> alive(n, 1);
    for (uint32_t i = 0; i < n; ++i) {
        prev[i] = (i == 0) ? kNil : (i - 1);
        next[i] = (i + 1 == n) ? kNil : (i + 1);
    }

    struct HeapEntry {
        uint32_t rank;
        uint32_t left;
        uint32_t left_tok;
        uint32_t right_tok;
        uint32_t merged_id;
        bool operator>(const HeapEntry& o) const noexcept {
            if (rank != o.rank) return rank > o.rank;
            return left > o.left;  // leftmost tie-break
        }
    };
    std::priority_queue<HeapEntry, std::vector<HeapEntry>, std::greater<HeapEntry>> pq;

    auto push_pair = [&](uint32_t l, uint32_t r) {
        if (l == kNil || r == kNil) return;
        uint64_t key = (static_cast<uint64_t>(syms[l]) << 32) | static_cast<uint64_t>(syms[r]);
        if (auto it = merges_.find(key); it != merges_.end()) {
            pq.push(HeapEntry{it->second.rank, l, syms[l], syms[r], it->second.merged_id});
        }
    };

    for (uint32_t i = 0; i + 1 < n; ++i) {
        push_pair(i, i + 1);
    }

    while (!pq.empty()) {
        HeapEntry e = pq.top();
        pq.pop();
        const uint32_t l = e.left;
        if (!alive[l]) continue;
        const uint32_t r = next[l];
        if (r == kNil || !alive[r]) continue;
        if (syms[l] != e.left_tok || syms[r] != e.right_tok) continue;

        syms[l] = e.merged_id;
        alive[r] = 0;
        const uint32_t rr = next[r];
        next[l] = rr;
        if (rr != kNil) prev[rr] = l;

        push_pair(prev[l], l);
        push_pair(l, next[l]);
    }

    for (uint32_t i = 0; i != kNil; i = next[i]) {
        out.push_back(syms[i]);
    }
}

void Tokenizer::encode_segment(std::string_view text, std::vector<uint32_t>& out) const {
    if (text.empty()) return;

    std::string normalized;
    std::string_view work = text;
    if (use_nfc_ && !is_all_ascii(text)) {
        normalized = normalize_nfc(text);
        work = normalized;
    }

    std::string metaspaced;
    if (replace_space_with_metaspace_ || prepend_metaspace_) {
        const bool need_prepend = prepend_metaspace_ &&
                                  !work.empty() &&
                                  work.substr(0, kMetaspace.size()) != kMetaspace;
        const bool has_space = replace_space_with_metaspace_ &&
                               work.find(' ') != std::string_view::npos;
        if (need_prepend || has_space) {
            metaspaced.reserve(work.size() + (need_prepend ? kMetaspace.size() : 0) + 16);
            if (need_prepend) metaspaced.append(kMetaspace);
            if (replace_space_with_metaspace_) {
                for (char c : work) {
                    if (c == ' ') metaspaced.append(kMetaspace);
                    else metaspaced.push_back(c);
                }
            } else {
                metaspaced.append(work);
            }
            work = metaspaced;
        }
    }

    std::string prefixed;
    if (add_prefix_space_ && !work.empty() && work[0] != ' ') {
        prefixed.reserve(work.size() + 1);
        prefixed.push_back(' ');
        prefixed.append(work);
        work = prefixed;
    }

    if (pretokenizer_kind_ == PreTokenizerKind::None) {
        bpe_encode_chunk(work, out);
        return;
    }
    std::vector<std::pair<size_t, size_t>> spans;
    if (pretokenizer_kind_ == PreTokenizerKind::O200k) {
        spans = pretokenize_o200k(work, max_number_len_, punct_includes_slash_);
    } else if (pretokenizer_kind_ == PreTokenizerKind::Tekken) {
        spans = pretokenize_tekken(work, max_number_len_);
    } else {
        spans = pretokenize_cl100k(work, max_number_len_);
    }
    for (auto [start, end] : spans) {
        bpe_encode_chunk(work.substr(start, end - start), out);
    }
}

std::vector<uint32_t> Tokenizer::encode(std::string_view text, bool parse_special) const {
    std::vector<uint32_t> ids;
    if (text.empty()) return ids;
    ids.reserve(text.size() / 3 + 4);

    if (!parse_special || added_tokens_.empty()) {
        encode_segment(text, ids);
        return ids;
    }

    // Split text around added_tokens (earliest occurrence first; longest match breaks ties).
    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_pos = std::string_view::npos;
        const AddedToken* best_tok = nullptr;

        for (size_t scan = pos; scan < text.size(); ++scan) {
            const uint8_t b0 = static_cast<uint8_t>(text[scan]);
            if (scan + 1 < text.size()) {
                uint16_t key = (static_cast<uint16_t>(b0) << 8) |
                               static_cast<uint16_t>(static_cast<uint8_t>(text[scan + 1]));
                if (auto it = added_by_prefix2_.find(key); it != added_by_prefix2_.end()) {
                    for (uint32_t idx : it->second) {
                        const auto& at = added_tokens_[idx];
                        if (scan + at.content.size() <= text.size() &&
                            std::memcmp(text.data() + scan, at.content.data(), at.content.size()) == 0) {
                            best_pos = scan;
                            best_tok = &at;
                            break;
                        }
                    }
                }
            }
            if (!best_tok && added_single_byte_[b0] >= 0) {
                best_pos = scan;
                best_tok = &added_tokens_[static_cast<size_t>(added_single_byte_[b0])];
            }
            if (best_tok) break;
        }

        if (!best_tok) {
            encode_segment(text.substr(pos), ids);
            break;
        }

        if (best_pos > pos) {
            std::string_view seg = text.substr(pos, best_pos - pos);
            if (best_tok->lstrip) {
                while (!seg.empty() && std::isspace(static_cast<unsigned char>(seg.back()))) {
                    seg.remove_suffix(1);
                }
            }
            encode_segment(seg, ids);
        }

        ids.push_back(best_tok->id);
        pos = best_pos + best_tok->content.size();

        if (best_tok->rstrip) {
            while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) {
                ++pos;
            }
        }
    }

    return ids;
}

void Tokenizer::append_decoded_token(uint32_t id, bool skip_special, std::string& out) const {
    if (id >= id_to_token_.size()) return;
    if (skip_special && id_is_special_[id]) return;

    const std::string& piece = id_to_token_[id];
    if (!use_byte_level_) {
        if (id_is_special_[id]) {
            out.append(piece);
            return;
        }
        if (decode_byte_fallback_) {
            if (int b = parse_byte_fallback_token(piece); b >= 0) {
                out.push_back(static_cast<char>(b));
                return;
            }
        }
        if (decode_metaspace_) {
            size_t pos = 0;
            while (pos < piece.size()) {
                size_t hit = piece.find(kMetaspace, pos);
                if (hit == std::string::npos) {
                    out.append(piece.data() + pos, piece.size() - pos);
                    break;
                }
                out.append(piece.data() + pos, hit - pos);
                out.push_back(' ');
                pos = hit + kMetaspace.size();
            }
        } else {
            out.append(piece);
        }
        return;
    }

    if (id_is_added_[id]) {
        out.append(piece);
        return;
    }

    size_t pos = 0;
    while (pos < piece.size()) {
        uint32_t cp = next_utf8_cp(piece, pos);
        if (cp < 512u && cp_to_byte_[cp] >= 0) {
            out.push_back(static_cast<char>(cp_to_byte_[cp]));
        } else {
            append_utf8(cp, out);
        }
    }
}

std::string Tokenizer::decode(const std::vector<uint32_t>& ids, bool skip_special_tokens) const {
    std::string out;
    out.reserve(ids.size() * 4);
    for (uint32_t id : ids) {
        append_decoded_token(id, skip_special_tokens, out);
    }
    return out;
}

std::string Tokenizer::decode_token(uint32_t id, bool skip_special_tokens) const {
    std::string out;
    append_decoded_token(id, skip_special_tokens, out);
    return out;
}

bool Tokenizer::is_special_token(uint32_t id) const noexcept {
    return id < id_is_special_.size() && id_is_special_[id] != 0;
}

int32_t Tokenizer::token_to_id(std::string_view token) const noexcept {
    try {
        auto it = vocab_.find(std::string(token));
        return (it == vocab_.end()) ? -1 : static_cast<int32_t>(it->second);
    } catch (...) {
        return -1;
    }
}

std::string_view Tokenizer::id_to_token(uint32_t id) const noexcept {
    if (id >= id_to_token_.size()) return {};
    return id_to_token_[id];
}

std::string Tokenizer::StreamDecoder::push(uint32_t token_id) {
    pending_.append(tok_.decode_token(token_id, skip_special_));
    const size_t tail = incomplete_utf8_tail_len(pending_);
    const size_t ready = pending_.size() - tail;
    if (ready == 0) return {};

    std::string emitted = pending_.substr(0, ready);
    pending_.erase(0, ready);
    return emitted;
}

std::string Tokenizer::StreamDecoder::flush() {
    std::string out = std::move(pending_);
    pending_.clear();
    return out;
}

} // namespace metal_lm
