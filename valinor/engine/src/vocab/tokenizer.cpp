#include "valinor/engine/vocab/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>
#include <utility>

namespace valinor::engine::vocab {

namespace {

// ---------------------------------------------------------------------------
// Exact Public GPT-2 Bytes-to-Unicode Bijection Tables (Radford et al. 2019)
// ---------------------------------------------------------------------------
struct Gpt2ByteTables {
    std::array<uint16_t, 256> byte_to_cp{};
    std::array<int16_t,  324> cp_to_byte{};
    std::array<char, 256 * 2> byte_utf8_buf{};
    std::array<uint8_t, 256>  byte_utf8_len{};

    Gpt2ByteTables() {
        cp_to_byte.fill(-1);
        std::array<bool, 256> direct{};
        for (uint32_t b = 33u; b <= 126u; ++b) direct[b] = true;
        for (uint32_t b = 161u; b <= 172u; ++b) direct[b] = true;
        for (uint32_t b = 174u; b <= 255u; ++b) direct[b] = true;

        uint16_t extra = 256u;
        for (uint32_t b = 0u; b < 256u; ++b) {
            const uint16_t cp = direct[b] ? static_cast<uint16_t>(b) : extra++;
            byte_to_cp[b]     = cp;
            cp_to_byte[cp]    = static_cast<int16_t>(b);
            if (cp < 0x80u) {
                byte_utf8_buf[b * 2u] = static_cast<char>(cp);
                byte_utf8_len[b]      = 1u;
            } else {
                byte_utf8_buf[b * 2u]      = static_cast<char>(0xC0u | (cp >> 6u));
                byte_utf8_buf[b * 2u + 1u] = static_cast<char>(0x80u | (cp & 0x3Fu));
                byte_utf8_len[b]           = 2u;
            }
        }
    }
};

const Gpt2ByteTables& gpt2_tables() noexcept {
    static const Gpt2ByteTables kTables;
    return kTables;
}

// ---------------------------------------------------------------------------
// Clean-Room Unicode Category Classification (for DFA UTF-8 Pre-Tokenizer)
// ---------------------------------------------------------------------------
enum class CharClass : uint8_t {
    Letter     = 0,
    Number     = 1,
    Newline    = 2,
    Whitespace = 3,
    PunctOther = 4,
};

struct CpRange {
    uint32_t lo;
    uint32_t hi;
};

template <size_t N>
bool in_cp_ranges(uint32_t cp, const std::array<CpRange, N>& ranges) noexcept {
    for (const auto& r : ranges) {
        if (cp >= r.lo && cp <= r.hi) {
            return true;
        }
    }
    return false;
}

bool is_unicode_letter(uint32_t cp) noexcept {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) {
        return true;
    }
    if (cp < 0x80u || cp == 0x00D7u || cp == 0x00F7u) {
        return false;
    }
    static constexpr std::array<CpRange, 11> kLetterRanges = {{
        {0x00C0u, 0x024Fu}, // Latin-1 Supplement / Latin Extended
        {0x0370u, 0x052Fu}, // Greek, Coptic, Cyrillic
        {0x0590u, 0x06FFu}, // Hebrew, Arabic
        {0x0900u, 0x0E7Fu}, // Indic, Thai
        {0x1100u, 0x11FFu}, // Hangul Jamo
        {0x1E00u, 0x1FFFu}, // Latin/Greek Extended
        {0x3040u, 0x30FFu}, // Hiragana, Katakana
        {0x3400u, 0x4DBFu}, // CJK Unified Ideographs Ext A
        {0x4E00u, 0x9FFFu}, // CJK Unified Ideographs
        {0xAC00u, 0xD7AFu}, // Hangul Syllables
        {0x20000u, 0x2CEAFu}, // CJK Ext B..F
    }};
    return in_cp_ranges(cp, kLetterRanges);
}

bool is_unicode_number(uint32_t cp) noexcept {
    static constexpr std::array<CpRange, 4> kDigitRanges = {{
        {'0', '9'},
        {0x0660u, 0x0669u}, // Arabic-Indic digits
        {0x0966u, 0x096Fu}, // Devanagari digits
        {0xFF10u, 0xFF19u}, // Fullwidth digits
    }};
    return in_cp_ranges(cp, kDigitRanges);
}

bool is_unicode_whitespace(uint32_t cp) noexcept {
    static constexpr std::array<CpRange, 7> kWsRanges = {{
        {' ', ' '},
        {'\t', '\t'},
        {'\v', '\f'},
        {0x00A0u, 0x00A0u},
        {0x2000u, 0x200Au},
        {0x202Fu, 0x202Fu},
        {0x3000u, 0x3000u},
    }};
    return in_cp_ranges(cp, kWsRanges);
}

CharClass classify_cp(uint32_t cp, bool valid) noexcept {
    if (!valid) {
        return CharClass::PunctOther;
    }
    if (cp == '\n' || cp == '\r') {
        return CharClass::Newline;
    }
    if (is_unicode_whitespace(cp)) {
        return CharClass::Whitespace;
    }
    if (is_unicode_letter(cp)) {
        return CharClass::Letter;
    }
    if (is_unicode_number(cp)) {
        return CharClass::Number;
    }
    return CharClass::PunctOther;
}

size_t match_contraction_len(std::string_view text, size_t pos, bool case_insensitive) noexcept {
    if (pos >= text.size() || text[pos] != '\'') {
        return 0u;
    }
    auto norm = [&](char c) noexcept -> char {
        if (!case_insensitive) return c;
        return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    };
    if (pos + 2u < text.size()) {
        const char c1 = norm(text[pos + 1u]);
        const char c2 = norm(text[pos + 2u]);
        if ((c1 == 'r' && c2 == 'e') ||
            (c1 == 'v' && c2 == 'e') ||
            (c1 == 'l' && c2 == 'l')) {
            return 3u;
        }
    }
    if (pos + 1u < text.size()) {
        const char c1 = norm(text[pos + 1u]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
            return 2u;
        }
    }
    return 0u;
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

TokenizerModel parse_model_kind(std::string_view name) noexcept {
    const std::string low = to_lower_ascii(name);
    if (low == "gpt2" || low == "bpe" || low.empty()) {
        return TokenizerModel::ByteBpe;
    }
    if (low == "llama" || low == "spm" || low == "unigram") {
        return TokenizerModel::SentencePiece;
    }
    return TokenizerModel::Unknown;
}

// ---------------------------------------------------------------------------
// Clean-Room Unicode Category Tables for O200k (GPT-4o / Llama-4) Pre-Tokenizer
//   Derived from public Unicode Standard General Categories (Lu/Lt, Ll, Lm/Lo,
//   M, N, Zs/Zl/Zp). Binary-searched in O(log R) with zero regex dependencies.
// ---------------------------------------------------------------------------
enum class O200kCat : uint8_t {
    Other       = 0, // Punctuation / Symbols / Control / Invalid UTF-8
    Upper       = 1, // \p{Lu} | \p{Lt}
    Lower       = 2, // \p{Ll}
    OtherLetter = 3, // \p{Lm} | \p{Lo}
    Mark        = 4, // \p{Mn} | \p{Mc} | \p{Me}
    Number      = 5, // \p{Nd} | \p{Nl} | \p{No}
    Whitespace  = 6, // \p{Zs} | \p{Zl} | \p{Zp} | \t \v \f U+0085
    AltEvenUp   = 7, // Alternating Lu/Ll range (even cp => Upper, odd => Lower)
    AltOddUp    = 8, // Alternating Lu/Ll range (odd cp => Upper, even => Lower)
    Newline     = 9, // \r | \n
};

struct CpCatRange {
    uint32_t lo;
    uint32_t hi;
    O200kCat cat;
};

O200kCat classify_o200k_cp(uint32_t cp, bool valid) noexcept {
    if (!valid) {
        return O200kCat::Other;
    }
    if (cp < 0x80u) {
        if (cp == '\n' || cp == '\r') {
            return O200kCat::Newline;
        }
        if (cp == ' ' || cp == '\t' || cp == '\v' || cp == '\f') {
            return O200kCat::Whitespace;
        }
        if (cp >= 'A' && cp <= 'Z') {
            return O200kCat::Upper;
        }
        if (cp >= 'a' && cp <= 'z') {
            return O200kCat::Lower;
        }
        if (cp >= '0' && cp <= '9') {
            return O200kCat::Number;
        }
        return O200kCat::Other;
    }

    static constexpr auto kO200kRanges = std::to_array<CpCatRange>({
        // Latin-1 Supplement
        {0x0085u, 0x0085u, O200kCat::Whitespace},
        {0x00A0u, 0x00A0u, O200kCat::Whitespace},
        {0x00AAu, 0x00AAu, O200kCat::OtherLetter},
        {0x00B2u, 0x00B3u, O200kCat::Number},
        {0x00B5u, 0x00B5u, O200kCat::Lower},
        {0x00B9u, 0x00B9u, O200kCat::Number},
        {0x00BAu, 0x00BAu, O200kCat::OtherLetter},
        {0x00BCu, 0x00BEu, O200kCat::Number},
        {0x00C0u, 0x00D6u, O200kCat::Upper},
        {0x00D8u, 0x00DEu, O200kCat::Upper},
        {0x00DFu, 0x00F6u, O200kCat::Lower},
        {0x00F8u, 0x00FFu, O200kCat::Lower},
        // Latin Extended-A
        {0x0100u, 0x0137u, O200kCat::AltEvenUp},
        {0x0138u, 0x0138u, O200kCat::Lower},
        {0x0139u, 0x0148u, O200kCat::AltOddUp},
        {0x0149u, 0x0149u, O200kCat::Lower},
        {0x014Au, 0x0177u, O200kCat::AltEvenUp},
        {0x0178u, 0x0178u, O200kCat::Upper},
        {0x0179u, 0x017Eu, O200kCat::AltOddUp},
        {0x017Fu, 0x017Fu, O200kCat::Lower},
        // Latin Extended-B
        {0x0180u, 0x0180u, O200kCat::Lower},
        {0x0181u, 0x0182u, O200kCat::Upper},
        {0x0183u, 0x0183u, O200kCat::Lower},
        {0x0184u, 0x0184u, O200kCat::Upper},
        {0x0185u, 0x0185u, O200kCat::Lower},
        {0x0186u, 0x0187u, O200kCat::Upper},
        {0x0188u, 0x0188u, O200kCat::Lower},
        {0x0189u, 0x018Bu, O200kCat::Upper},
        {0x018Cu, 0x018Du, O200kCat::Lower},
        {0x018Eu, 0x0191u, O200kCat::Upper},
        {0x0192u, 0x0192u, O200kCat::Lower},
        {0x0193u, 0x0194u, O200kCat::Upper},
        {0x0195u, 0x0195u, O200kCat::Lower},
        {0x0196u, 0x0198u, O200kCat::Upper},
        {0x0199u, 0x019Bu, O200kCat::Lower},
        {0x019Cu, 0x019Du, O200kCat::Upper},
        {0x019Eu, 0x019Eu, O200kCat::Lower},
        {0x019Fu, 0x01A0u, O200kCat::Upper},
        {0x01A1u, 0x01A1u, O200kCat::Lower},
        {0x01A2u, 0x01A7u, O200kCat::AltEvenUp},
        {0x01A8u, 0x01A8u, O200kCat::Lower},
        {0x01A9u, 0x01A9u, O200kCat::Upper},
        {0x01AAu, 0x01ABu, O200kCat::Lower},
        {0x01ACu, 0x01ACu, O200kCat::Upper},
        {0x01ADu, 0x01ADu, O200kCat::Lower},
        {0x01AEu, 0x01AFu, O200kCat::Upper},
        {0x01B0u, 0x01B0u, O200kCat::Lower},
        {0x01B1u, 0x01B3u, O200kCat::Upper},
        {0x01B4u, 0x01B4u, O200kCat::Lower},
        {0x01B5u, 0x01B5u, O200kCat::Upper},
        {0x01B6u, 0x01B6u, O200kCat::Lower},
        {0x01B7u, 0x01B8u, O200kCat::Upper},
        {0x01B9u, 0x01BAu, O200kCat::Lower},
        {0x01BBu, 0x01BBu, O200kCat::OtherLetter},
        {0x01BCu, 0x01BCu, O200kCat::Upper},
        {0x01BDu, 0x01BFu, O200kCat::Lower},
        {0x01C0u, 0x01C3u, O200kCat::OtherLetter},
        {0x01C4u, 0x01C5u, O200kCat::Upper},
        {0x01C6u, 0x01C6u, O200kCat::Lower},
        {0x01C7u, 0x01C8u, O200kCat::Upper},
        {0x01C9u, 0x01C9u, O200kCat::Lower},
        {0x01CAu, 0x01CBu, O200kCat::Upper},
        {0x01CCu, 0x01CCu, O200kCat::Lower},
        {0x01CDu, 0x01DCu, O200kCat::AltOddUp},
        {0x01DDu, 0x01DDu, O200kCat::Lower},
        {0x01DEu, 0x01EFu, O200kCat::AltEvenUp},
        {0x01F0u, 0x01F0u, O200kCat::Lower},
        {0x01F1u, 0x01F2u, O200kCat::Upper},
        {0x01F3u, 0x01F3u, O200kCat::Lower},
        {0x01F4u, 0x01F4u, O200kCat::Upper},
        {0x01F5u, 0x01F5u, O200kCat::Lower},
        {0x01F6u, 0x01F8u, O200kCat::Upper},
        {0x01F9u, 0x01F9u, O200kCat::Lower},
        {0x01FAu, 0x0233u, O200kCat::AltEvenUp},
        {0x0234u, 0x0239u, O200kCat::Lower},
        {0x023Au, 0x023Bu, O200kCat::Upper},
        {0x023Cu, 0x023Cu, O200kCat::Lower},
        {0x023Du, 0x023Eu, O200kCat::Upper},
        {0x023Fu, 0x0240u, O200kCat::Lower},
        {0x0241u, 0x0241u, O200kCat::Upper},
        {0x0242u, 0x0242u, O200kCat::Lower},
        {0x0243u, 0x0246u, O200kCat::Upper},
        {0x0247u, 0x024Fu, O200kCat::AltEvenUp},
        // IPA, Spacing Modifiers, Combining Diacritical Marks
        {0x0250u, 0x02AFu, O200kCat::Lower},
        {0x02B0u, 0x02C1u, O200kCat::OtherLetter},
        {0x02C6u, 0x02D1u, O200kCat::OtherLetter},
        {0x02E0u, 0x02E4u, O200kCat::OtherLetter},
        {0x0300u, 0x036Fu, O200kCat::Mark},
        // Greek & Coptic
        {0x0370u, 0x0373u, O200kCat::AltEvenUp},
        {0x0376u, 0x0377u, O200kCat::AltEvenUp},
        {0x037Bu, 0x037Du, O200kCat::Lower},
        {0x037Fu, 0x037Fu, O200kCat::Upper},
        {0x0386u, 0x0386u, O200kCat::Upper},
        {0x0388u, 0x038Au, O200kCat::Upper},
        {0x038Cu, 0x038Cu, O200kCat::Upper},
        {0x038Eu, 0x038Fu, O200kCat::Upper},
        {0x0390u, 0x0390u, O200kCat::Lower},
        {0x0391u, 0x03A1u, O200kCat::Upper},
        {0x03A3u, 0x03ABu, O200kCat::Upper},
        {0x03ACu, 0x03CEu, O200kCat::Lower},
        {0x03CFu, 0x03CFu, O200kCat::Upper},
        {0x03D0u, 0x03D1u, O200kCat::Lower},
        {0x03D2u, 0x03D4u, O200kCat::Upper},
        {0x03D5u, 0x03D7u, O200kCat::Lower},
        {0x03D8u, 0x03EFu, O200kCat::AltEvenUp},
        {0x03F0u, 0x03F3u, O200kCat::Lower},
        {0x03F4u, 0x03F4u, O200kCat::Upper},
        {0x03F5u, 0x03F5u, O200kCat::Lower},
        {0x03F7u, 0x03F8u, O200kCat::AltOddUp},
        {0x03F9u, 0x03FAu, O200kCat::Upper},
        {0x03FBu, 0x03FCu, O200kCat::Lower},
        {0x03FDu, 0x03FFu, O200kCat::Upper},
        // Cyrillic
        {0x0400u, 0x042Fu, O200kCat::Upper},
        {0x0430u, 0x045Fu, O200kCat::Lower},
        {0x0460u, 0x0481u, O200kCat::AltEvenUp},
        {0x0483u, 0x0489u, O200kCat::Mark},
        {0x048Au, 0x04BFu, O200kCat::AltEvenUp},
        {0x04C0u, 0x04C0u, O200kCat::Upper},
        {0x04C1u, 0x04CEu, O200kCat::AltOddUp},
        {0x04CFu, 0x04CFu, O200kCat::Lower},
        {0x04D0u, 0x052Fu, O200kCat::AltEvenUp},
        // Armenian, Hebrew, Arabic, Syriac, Thaana
        {0x0531u, 0x0556u, O200kCat::Upper},
        {0x0560u, 0x0588u, O200kCat::Lower},
        {0x0591u, 0x05BDu, O200kCat::Mark},
        {0x05BFu, 0x05BFu, O200kCat::Mark},
        {0x05C1u, 0x05C2u, O200kCat::Mark},
        {0x05C4u, 0x05C5u, O200kCat::Mark},
        {0x05C7u, 0x05C7u, O200kCat::Mark},
        {0x05D0u, 0x05F2u, O200kCat::OtherLetter},
        {0x0610u, 0x061Au, O200kCat::Mark},
        {0x0620u, 0x064Au, O200kCat::OtherLetter},
        {0x064Bu, 0x065Fu, O200kCat::Mark},
        {0x0660u, 0x0669u, O200kCat::Number},
        {0x066Eu, 0x066Fu, O200kCat::OtherLetter},
        {0x0670u, 0x0670u, O200kCat::Mark},
        {0x0671u, 0x06D3u, O200kCat::OtherLetter},
        {0x06D5u, 0x06D5u, O200kCat::OtherLetter},
        {0x06D6u, 0x06EDu, O200kCat::Mark},
        {0x06EEu, 0x06EFu, O200kCat::OtherLetter},
        {0x06F0u, 0x06F9u, O200kCat::Number},
        {0x06FAu, 0x06FCu, O200kCat::OtherLetter},
        {0x0710u, 0x072Fu, O200kCat::OtherLetter},
        {0x0730u, 0x074Au, O200kCat::Mark},
        {0x074Du, 0x07A5u, O200kCat::OtherLetter},
        {0x07A6u, 0x07B0u, O200kCat::Mark},
        {0x07B1u, 0x07B1u, O200kCat::OtherLetter},
        // Indic, Thai, Lao, Tibetan, Myanmar, Georgian, Hangul Jamo, Ethiopic, Khmer
        {0x0900u, 0x0963u, O200kCat::OtherLetter},
        {0x0966u, 0x096Fu, O200kCat::Number},
        {0x0971u, 0x09E3u, O200kCat::OtherLetter},
        {0x09E6u, 0x09EFu, O200kCat::Number},
        {0x09F0u, 0x0A65u, O200kCat::OtherLetter},
        {0x0A66u, 0x0A6Fu, O200kCat::Number},
        {0x0A70u, 0x0AE5u, O200kCat::OtherLetter},
        {0x0AE6u, 0x0AEFu, O200kCat::Number},
        {0x0AF0u, 0x0B65u, O200kCat::OtherLetter},
        {0x0B66u, 0x0B6Fu, O200kCat::Number},
        {0x0B70u, 0x0BE5u, O200kCat::OtherLetter},
        {0x0BE6u, 0x0BEFu, O200kCat::Number},
        {0x0BF0u, 0x0C65u, O200kCat::OtherLetter},
        {0x0C66u, 0x0C6Fu, O200kCat::Number},
        {0x0C70u, 0x0CE5u, O200kCat::OtherLetter},
        {0x0CE6u, 0x0CEFu, O200kCat::Number},
        {0x0CF0u, 0x0D65u, O200kCat::OtherLetter},
        {0x0D66u, 0x0D6Fu, O200kCat::Number},
        {0x0D70u, 0x0E4Fu, O200kCat::OtherLetter},
        {0x0E50u, 0x0E59u, O200kCat::Number},
        {0x0E5Au, 0x0ECFu, O200kCat::OtherLetter},
        {0x0ED0u, 0x0ED9u, O200kCat::Number},
        {0x0EDCu, 0x0F1Fu, O200kCat::OtherLetter},
        {0x0F20u, 0x0F33u, O200kCat::Number},
        {0x0F35u, 0x103Fu, O200kCat::OtherLetter},
        {0x1040u, 0x1049u, O200kCat::Number},
        {0x1050u, 0x109Fu, O200kCat::OtherLetter},
        {0x10A0u, 0x10C5u, O200kCat::Upper},
        {0x10D0u, 0x10FAu, O200kCat::Lower},
        {0x1100u, 0x135Fu, O200kCat::OtherLetter},
        {0x1680u, 0x1680u, O200kCat::Whitespace},
        {0x1780u, 0x17D3u, O200kCat::OtherLetter},
        {0x17E0u, 0x17E9u, O200kCat::Number},
        {0x1AB0u, 0x1AFFu, O200kCat::Mark},
        {0x1DC0u, 0x1DFFu, O200kCat::Mark},
        // Latin Extended Additional & Greek Extended
        {0x1E00u, 0x1E95u, O200kCat::AltEvenUp},
        {0x1E96u, 0x1E9Du, O200kCat::Lower},
        {0x1E9Eu, 0x1E9Eu, O200kCat::Upper},
        {0x1E9Fu, 0x1E9Fu, O200kCat::Lower},
        {0x1EA0u, 0x1EFFu, O200kCat::AltEvenUp},
        {0x1F00u, 0x1F07u, O200kCat::Lower},
        {0x1F08u, 0x1F0Fu, O200kCat::Upper},
        {0x1F10u, 0x1F15u, O200kCat::Lower},
        {0x1F18u, 0x1F1Du, O200kCat::Upper},
        {0x1F20u, 0x1F27u, O200kCat::Lower},
        {0x1F28u, 0x1F2Fu, O200kCat::Upper},
        {0x1F30u, 0x1F37u, O200kCat::Lower},
        {0x1F38u, 0x1F3Fu, O200kCat::Upper},
        {0x1F40u, 0x1F45u, O200kCat::Lower},
        {0x1F48u, 0x1F4Du, O200kCat::Upper},
        {0x1F50u, 0x1F57u, O200kCat::Lower},
        {0x1F59u, 0x1F5Fu, O200kCat::Upper},
        {0x1F60u, 0x1F67u, O200kCat::Lower},
        {0x1F68u, 0x1F6Fu, O200kCat::Upper},
        {0x1F70u, 0x1F7Du, O200kCat::Lower},
        {0x1F80u, 0x1F87u, O200kCat::Lower},
        {0x1F88u, 0x1F8Fu, O200kCat::Upper},
        {0x1F90u, 0x1F97u, O200kCat::Lower},
        {0x1F98u, 0x1F9Fu, O200kCat::Upper},
        {0x1FA0u, 0x1FA7u, O200kCat::Lower},
        {0x1FA8u, 0x1FAFu, O200kCat::Upper},
        {0x1FB0u, 0x1FB7u, O200kCat::Lower},
        {0x1FB8u, 0x1FBCu, O200kCat::Upper},
        {0x1FC2u, 0x1FC7u, O200kCat::Lower},
        {0x1FC8u, 0x1FCCu, O200kCat::Upper},
        {0x1FD0u, 0x1FD7u, O200kCat::Lower},
        {0x1FD8u, 0x1FDBu, O200kCat::Upper},
        {0x1FE0u, 0x1FE7u, O200kCat::Lower},
        {0x1FE8u, 0x1FECu, O200kCat::Upper},
        {0x1FF2u, 0x1FF7u, O200kCat::Lower},
        {0x1FF8u, 0x1FFCu, O200kCat::Upper},
        // Whitespace, Superscripts/Subscripts, Marks, Numbers
        {0x2000u, 0x200Au, O200kCat::Whitespace},
        {0x2028u, 0x2029u, O200kCat::Whitespace},
        {0x202Fu, 0x202Fu, O200kCat::Whitespace},
        {0x205Fu, 0x205Fu, O200kCat::Whitespace},
        {0x2070u, 0x2070u, O200kCat::Number},
        {0x2074u, 0x2079u, O200kCat::Number},
        {0x2080u, 0x2089u, O200kCat::Number},
        {0x20D0u, 0x20FFu, O200kCat::Mark},
        {0x2150u, 0x2188u, O200kCat::Number},
        {0x2460u, 0x249Bu, O200kCat::Number},
        // CJK, Kana, Hangul, Latin Ligatures, Variation Selectors, Fullwidth, Math
        {0x3000u, 0x3000u, O200kCat::Whitespace},
        {0x3005u, 0x3006u, O200kCat::OtherLetter},
        {0x3007u, 0x3007u, O200kCat::Number},
        {0x3040u, 0x30FFu, O200kCat::OtherLetter},
        {0x3131u, 0x318Eu, O200kCat::OtherLetter},
        {0x3400u, 0x4DBFu, O200kCat::OtherLetter},
        {0x4E00u, 0x9FFFu, O200kCat::OtherLetter},
        {0xAC00u, 0xD7AFu, O200kCat::OtherLetter},
        {0xFB00u, 0xFB06u, O200kCat::Lower},
        {0xFE00u, 0xFE0Fu, O200kCat::Mark},
        {0xFE20u, 0xFE2Fu, O200kCat::Mark},
        {0xFF10u, 0xFF19u, O200kCat::Number},
        {0xFF21u, 0xFF3Au, O200kCat::Upper},
        {0xFF41u, 0xFF5Au, O200kCat::Lower},
        {0xFF66u, 0xFF9Fu, O200kCat::OtherLetter},
        {0x1D400u, 0x1D419u, O200kCat::Upper},
        {0x1D41Au, 0x1D433u, O200kCat::Lower},
        {0x1D434u, 0x1D44Du, O200kCat::Upper},
        {0x1D44Eu, 0x1D467u, O200kCat::Lower},
        {0x20000u, 0x2CEAFu, O200kCat::OtherLetter},
    });

    size_t lo = 0u;
    size_t hi = kO200kRanges.size();
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2u;
        if (kO200kRanges[mid].hi < cp) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo < kO200kRanges.size() && cp >= kO200kRanges[lo].lo) {
        const O200kCat cat = kO200kRanges[lo].cat;
        if (cat == O200kCat::AltEvenUp) {
            return ((cp & 1u) == 0u) ? O200kCat::Upper : O200kCat::Lower;
        }
        if (cat == O200kCat::AltOddUp) {
            return ((cp & 1u) == 1u) ? O200kCat::Upper : O200kCat::Lower;
        }
        return cat;
    }
    return O200kCat::Other;
}

bool is_o200k_word_prefix(O200kCat c) noexcept {
    // [^\r\n\p{L}\p{N}] — everything except Newline, Letter (Upper/Lower/OtherLetter), Number
    return c == O200kCat::Other || c == O200kCat::Whitespace || c == O200kCat::Mark;
}

bool is_o200k_lower_group(O200kCat c) noexcept {
    // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
    return c == O200kCat::Lower || c == O200kCat::OtherLetter || c == O200kCat::Mark;
}

std::vector<std::string_view> pretokenize_o200k_family_dfa(
    std::string_view text,
    bool match_contractions,
    size_t max_num_digits) {
    std::vector<std::string_view> pieces;
    pieces.reserve(text.size() / 4u + 4u);

    const size_t n = text.size();

    auto trailing_contraction = [&](size_t pos) noexcept -> size_t {
        return match_contractions ? match_contraction_len(text, pos, true) : 0u;
    };

    // Branch 1: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+ (optional contraction suffix for O200k)
    auto try_rule1 = [&](size_t start) noexcept -> size_t {
        size_t i               = start;
        size_t last_shared_end = start;
        while (i < n) {
            const auto d       = decode_utf8_at(text, i);
            const O200kCat cat = classify_o200k_cp(d.codepoint, d.valid);
            if (cat == O200kCat::Upper) {
                i += d.length;
            } else if (cat == O200kCat::OtherLetter || cat == O200kCat::Mark) {
                i += d.length;
                last_shared_end = i;
            } else {
                break;
            }
        }
        if (i < n) {
            const auto d = decode_utf8_at(text, i);
            if (classify_o200k_cp(d.codepoint, d.valid) == O200kCat::Lower) {
                size_t j = i + d.length;
                while (j < n) {
                    const auto dj = decode_utf8_at(text, j);
                    if (!is_o200k_lower_group(classify_o200k_cp(dj.codepoint, dj.valid))) {
                        break;
                    }
                    j += dj.length;
                }
                return j + trailing_contraction(j);
            }
        }
        if (last_shared_end > start) {
            return last_shared_end + trailing_contraction(last_shared_end);
        }
        return 0u;
    };

    // Branch 2: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]* (optional contraction suffix for O200k)
    // Invoked only when Branch 1 did not match at either (pos+len) or pos, so any match is Upper+.
    auto try_rule2 = [&](size_t start) noexcept -> size_t {
        const auto d0 = decode_utf8_at(text, start);
        if (classify_o200k_cp(d0.codepoint, d0.valid) != O200kCat::Upper) {
            return 0u;
        }
        size_t i = start + d0.length;
        while (i < n) {
            const auto di = decode_utf8_at(text, i);
            if (classify_o200k_cp(di.codepoint, di.valid) != O200kCat::Upper) {
                break;
            }
            i += di.length;
        }
        return i + trailing_contraction(i);
    };

    size_t pos = 0u;
    while (pos < n) {
        const auto d0     = decode_utf8_at(text, pos);
        const O200kCat c0 = classify_o200k_cp(d0.codepoint, d0.valid);
        const bool pref   = is_o200k_word_prefix(c0);
        const size_t p1   = pos + d0.length;

        // 1 & 2. Case-aware words with optional leading non-letter/non-number prefix
        size_t word_end = 0u;
        if (pref && p1 < n) {
            word_end = try_rule1(p1);
        }
        if (word_end == 0u) {
            word_end = try_rule1(pos);
        }
        if (word_end == 0u && pref && p1 < n) {
            word_end = try_rule2(p1);
        }
        if (word_end == 0u) {
            word_end = try_rule2(pos);
        }
        if (word_end > pos) {
            pieces.push_back(text.substr(pos, word_end - pos));
            pos = word_end;
            continue;
        }

        // 3. Numbers: \p{N}{1,3} (O200k) or \p{N} (Tekken)
        if (c0 == O200kCat::Number) {
            size_t end   = p1;
            size_t count = 1u;
            while (end < n && count < max_num_digits) {
                const auto dn = decode_utf8_at(text, end);
                if (classify_o200k_cp(dn.codepoint, dn.valid) != O200kCat::Number) {
                    break;
                }
                end += dn.length;
                ++count;
            }
            pieces.push_back(text.substr(pos, end - pos));
            pos = end;
            continue;
        }

        // 4. Punctuation / Symbols:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        size_t punct_start = n;
        if (c0 == O200kCat::Other) {
            punct_start = pos;
        } else if (d0.codepoint == ' ' && p1 < n) {
            const auto d1 = decode_utf8_at(text, p1);
            if (classify_o200k_cp(d1.codepoint, d1.valid) == O200kCat::Other) {
                punct_start = p1;
            }
        }
        if (punct_start < n) {
            size_t end = punct_start;
            while (end < n) {
                const auto dn     = decode_utf8_at(text, end);
                const O200kCat cn = classify_o200k_cp(dn.codepoint, dn.valid);
                if (cn != O200kCat::Other && cn != O200kCat::Mark) {
                    break;
                }
                end += dn.length;
            }
            while (end < n && (text[end] == '\r' || text[end] == '\n' || text[end] == '/')) {
                ++end;
            }
            pieces.push_back(text.substr(pos, end - pos));
            pos = end;
            continue;
        }

        // 5, 6, 7. Whitespace & Newlines: \s*[\r\n]+ | \s+(?!\S) | \s+
        size_t ws_end        = pos;
        size_t last_nl_end   = pos;
        size_t last_ws_start = pos;
        size_t ws_count      = 0u;
        while (ws_end < n) {
            const auto dn      = decode_utf8_at(text, ws_end);
            const O200kCat cn  = classify_o200k_cp(dn.codepoint, dn.valid);
            if (cn != O200kCat::Whitespace && cn != O200kCat::Newline) {
                break;
            }
            last_ws_start = ws_end;
            ws_end       += dn.length;
            ++ws_count;
            if (cn == O200kCat::Newline) {
                last_nl_end = ws_end;
            }
        }
        if (last_nl_end > pos) {
            pieces.push_back(text.substr(pos, last_nl_end - pos));
            pos = last_nl_end;
        } else if (ws_end < n && ws_count >= 2u) {
            pieces.push_back(text.substr(pos, last_ws_start - pos));
            pos = last_ws_start;
        } else {
            pieces.push_back(text.substr(pos, ws_end - pos));
            pos = ws_end;
        }
    }

    return pieces;
}

PreTokenizerKind parse_pre_kind(std::string_view name) noexcept {
    const std::string low = to_lower_ascii(name);
    if (low == "tekken") {
        return PreTokenizerKind::Tekken;
    }
    if (low == "llama4" || low == "gpt-4o" || low == "gpt4o" ||
        low == "o200k" || low == "o200k_base" || low == "inkling2") {
        return PreTokenizerKind::O200k;
    }
    if (low == "llama3" || low == "llama-bpe" || low == "smaug-bpe") {
        return PreTokenizerKind::Llama3;
    }
    if (low == "qwen2" || low == "deepseek-r1-qwen") {
        return PreTokenizerKind::Qwen2;
    }
    return PreTokenizerKind::DefaultGpt2;
}

// Standard GGUF tokenizer key lookup supporting both standard wire namespace and short alias.
const core::GgufValue* find_tok_kv(const core::GgufFile& gguf, std::string_view suffix) noexcept {
    static constexpr char kWireNs[4] = {'g', 'g', 'm', 'l'};
    std::string primary;
    primary.reserve(15u + suffix.size());
    primary.append("tokenizer.");
    primary.append(kWireNs, 4u);
    primary.push_back('.');
    primary.append(suffix);
    if (const auto* v = gguf.find_kv(primary)) {
        return v;
    }
    std::string alias;
    alias.reserve(10u + suffix.size());
    alias.append("tokenizer.");
    alias.append(suffix);
    return gguf.find_kv(alias);
}

uint64_t pack_pair(int32_t left_id, int32_t right_id) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(left_id)) << 32u) |
           static_cast<uint64_t>(static_cast<uint32_t>(right_id));
}

bool parse_hex_byte_token(std::string_view tok, uint8_t& out_byte) noexcept {
    // Matches "<0xHH>" (length 6)
    if (tok.size() != 6u || tok[0] != '<' || tok[1] != '0' ||
        (tok[2] != 'x' && tok[2] != 'X') || tok[5] != '>') {
        return false;
    }
    auto hex = [](char c) noexcept -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return -1;
    };
    const int hi = hex(tok[3]);
    const int lo = hex(tok[4]);
    if (hi < 0 || lo < 0) {
        return false;
    }
    out_byte = static_cast<uint8_t>((hi << 4) | lo);
    return true;
}

constexpr std::string_view kSpmSpaceUtf8 = "\xE2\x96\x81"; // U+2581 LOWER ONE EIGHTH BLOCK
constexpr std::string_view kUtf8Replacement = "\xEF\xBF\xBD"; // U+FFFD REPLACEMENT CHARACTER

// Checks whether pending[pos..] begins an incomplete (but so far valid!) UTF-8 sequence.
bool is_valid_incomplete_utf8_prefix(std::string_view s, size_t pos) noexcept {
    const size_t rem = s.size() - pos;
    if (rem == 0u) {
        return false;
    }
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    size_t needed = 0u;
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        needed = 2u;
    } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
        needed = 3u;
    } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
        needed = 4u;
    } else {
        return false; // ASCII or invalid lead byte
    }
    if (rem >= needed) {
        return false; // Enough bytes to decide validity now
    }
    if (rem >= 2u) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        if ((b1 & 0xC0u) != 0x80u) return false;
        if (b0 == 0xE0u && b1 < 0xA0u) return false; // Overlong 3-byte
        if (b0 == 0xEDu && b1 >= 0xA0u) return false; // Surrogate U+D800..U+DFFF
        if (b0 == 0xF0u && b1 < 0x90u) return false; // Overlong 4-byte
        if (b0 == 0xF4u && b1 >= 0x90u) return false; // > U+10FFFF
    }
    if (rem >= 3u) {
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2u]);
        if ((b2 & 0xC0u) != 0x80u) return false;
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Public UTF-8 & GPT-2 Byte-Unicode Utilities
// ---------------------------------------------------------------------------
Utf8DecodeResult decode_utf8_at(std::string_view text, size_t pos) noexcept {
    if (pos >= text.size()) {
        return {0u, 0u, false};
    }
    const uint8_t b0 = static_cast<uint8_t>(text[pos]);
    if (b0 < 0x80u) {
        return {b0, 1u, true};
    }
    const size_t rem = text.size() - pos;
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (rem >= 2u) {
            const uint8_t b1 = static_cast<uint8_t>(text[pos + 1u]);
            if ((b1 & 0xC0u) == 0x80u) {
                const uint32_t cp = ((static_cast<uint32_t>(b0 & 0x1Fu)) << 6u) |
                                    static_cast<uint32_t>(b1 & 0x3Fu);
                return {cp, 2u, true};
            }
        }
        return {0xFFFDu, 1u, false};
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (rem >= 3u) {
            const uint8_t b1 = static_cast<uint8_t>(text[pos + 1u]);
            const uint8_t b2 = static_cast<uint8_t>(text[pos + 2u]);
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u &&
                !(b0 == 0xE0u && b1 < 0xA0u) &&
                !(b0 == 0xEDu && b1 >= 0xA0u)) {
                const uint32_t cp = ((static_cast<uint32_t>(b0 & 0x0Fu)) << 12u) |
                                    ((static_cast<uint32_t>(b1 & 0x3Fu)) << 6u) |
                                    static_cast<uint32_t>(b2 & 0x3Fu);
                return {cp, 3u, true};
            }
        }
        return {0xFFFDu, 1u, false};
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (rem >= 4u) {
            const uint8_t b1 = static_cast<uint8_t>(text[pos + 1u]);
            const uint8_t b2 = static_cast<uint8_t>(text[pos + 2u]);
            const uint8_t b3 = static_cast<uint8_t>(text[pos + 3u]);
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u &&
                !(b0 == 0xF0u && b1 < 0x90u) &&
                !(b0 == 0xF4u && b1 >= 0x90u)) {
                const uint32_t cp = ((static_cast<uint32_t>(b0 & 0x07u)) << 18u) |
                                    ((static_cast<uint32_t>(b1 & 0x3Fu)) << 12u) |
                                    ((static_cast<uint32_t>(b2 & 0x3Fu)) << 6u) |
                                    static_cast<uint32_t>(b3 & 0x3Fu);
                return {cp, 4u, true};
            }
        }
        return {0xFFFDu, 1u, false};
    }
    return {0xFFFDu, 1u, false};
}

std::string gpt2_bytes_to_unicode(std::string_view raw_bytes) {
    const auto& tbl = gpt2_tables();
    std::string out;
    out.reserve(raw_bytes.size() * 2u);
    for (unsigned char ch : raw_bytes) {
        const uint8_t len = tbl.byte_utf8_len[ch];
        out.append(&tbl.byte_utf8_buf[static_cast<size_t>(ch) * 2u], len);
    }
    return out;
}

std::string gpt2_unicode_to_bytes(std::string_view encoded_utf8) {
    const auto& tbl = gpt2_tables();
    std::string out;
    out.reserve(encoded_utf8.size());
    size_t pos = 0u;
    while (pos < encoded_utf8.size()) {
        const auto d = decode_utf8_at(encoded_utf8, pos);
        if (d.valid && d.codepoint < tbl.cp_to_byte.size() && tbl.cp_to_byte[d.codepoint] >= 0) {
            out.push_back(static_cast<char>(tbl.cp_to_byte[d.codepoint]));
        } else {
            out.append(encoded_utf8.substr(pos, std::max<size_t>(1u, d.length)));
        }
        pos += std::max<size_t>(1u, d.length);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Hand-Written O(N) DFA UTF-8 Pre-Tokenizer (zero regex backtracking)
// ---------------------------------------------------------------------------
std::vector<std::string_view> pretokenize_dfa(
    std::string_view text,
    PreTokenizerKind kind) {
    if (text.empty()) {
        return {};
    }
    if (kind == PreTokenizerKind::O200k || kind == PreTokenizerKind::Inkling2) {
        return pretokenize_o200k_family_dfa(text, true, 3u);
    }
    if (kind == PreTokenizerKind::Tekken) {
        return pretokenize_o200k_family_dfa(text, false, 1u);
    }

    std::vector<std::string_view> pieces;
    pieces.reserve(text.size() / 4u + 4u);

    const bool is_default  = (kind == PreTokenizerKind::DefaultGpt2);
    const bool case_ins    = !is_default;
    const size_t max_num_chunk =
        (kind == PreTokenizerKind::Qwen2)
            ? 1u
            : (is_default ? std::numeric_limits<size_t>::max() : 3u);

    size_t pos = 0u;
    const size_t n = text.size();
    while (pos < n) {
        // 1. Standalone leading contractions ('s, 't, 're, 've, 'm, 'll, 'd)
        if (const size_t clen = match_contraction_len(text, pos, case_ins); clen > 0u) {
            pieces.push_back(text.substr(pos, clen));
            pos += clen;
            continue;
        }

        const auto d0      = decode_utf8_at(text, pos);
        const CharClass c0 = classify_cp(d0.codepoint, d0.valid);

        // 2. Letters: [^\r\n\p{L}\p{N}]?\p{L}+  (or ' '?\p{L}+ for default GPT-2)
        if (c0 == CharClass::Letter) {
            size_t end = pos + d0.length;
            while (end < n) {
                const auto dn = decode_utf8_at(text, end);
                if (classify_cp(dn.codepoint, dn.valid) != CharClass::Letter) {
                    break;
                }
                end += dn.length;
            }
            pieces.push_back(text.substr(pos, end - pos));
            pos = end;
            continue;
        }

        const bool allowed_letter_prefix =
            is_default
                ? (d0.valid && d0.codepoint == ' ')
                : (c0 != CharClass::Newline && c0 != CharClass::Number);
        if (allowed_letter_prefix && pos + d0.length < n) {
            const auto d1      = decode_utf8_at(text, pos + d0.length);
            const CharClass c1 = classify_cp(d1.codepoint, d1.valid);
            if (c1 == CharClass::Letter) {
                size_t end = pos + d0.length + d1.length;
                while (end < n) {
                    const auto dn = decode_utf8_at(text, end);
                    if (classify_cp(dn.codepoint, dn.valid) != CharClass::Letter) {
                        break;
                    }
                    end += dn.length;
                }
                pieces.push_back(text.substr(pos, end - pos));
                pos = end;
                continue;
            }
        }

        // 3. Numbers (1..3 digits for Inkling2/Llama3, 1 for Qwen2, unbounded for DefaultGpt2)
        if (c0 == CharClass::Number) {
            size_t end   = pos + d0.length;
            size_t count = 1u;
            while (end < n && count < max_num_chunk) {
                const auto dn = decode_utf8_at(text, end);
                if (classify_cp(dn.codepoint, dn.valid) != CharClass::Number) {
                    break;
                }
                end += dn.length;
                ++count;
            }
            pieces.push_back(text.substr(pos, end - pos));
            pos = end;
            continue;
        }

        // 4. Optional single space + PunctOther+ (+ trailing newlines for non-default GPT-2)
        const bool punct_start = (c0 == CharClass::PunctOther);
        bool space_punct_start = false;
        size_t punct_scan_pos  = pos;
        if (!punct_start && d0.valid && d0.codepoint == ' ' && pos + d0.length < n) {
            const size_t next_p = pos + d0.length;
            const auto d1 = decode_utf8_at(text, next_p);
            if (classify_cp(d1.codepoint, d1.valid) == CharClass::PunctOther &&
                match_contraction_len(text, next_p, case_ins) == 0u) {
                space_punct_start = true;
                punct_scan_pos    = next_p;
            }
        }
        if (punct_start || space_punct_start) {
            size_t end = punct_scan_pos;
            while (end < n) {
                if (end > punct_scan_pos && match_contraction_len(text, end, case_ins) > 0u) {
                    break;
                }
                const auto dn = decode_utf8_at(text, end);
                if (classify_cp(dn.codepoint, dn.valid) != CharClass::PunctOther) {
                    break;
                }
                end += dn.length;
            }
            if (!is_default) {
                while (end < n) {
                    const auto dn = decode_utf8_at(text, end);
                    if (classify_cp(dn.codepoint, dn.valid) != CharClass::Newline) {
                        break;
                    }
                    end += dn.length;
                }
            }
            pieces.push_back(text.substr(pos, end - pos));
            pos = end;
            continue;
        }

        // 5. Whitespace & Newlines: \s*[\r\n]+  |  \s+(?!\S)  |  \s+
        size_t ws_end        = pos;
        size_t last_nl_end   = 0u;
        size_t last_ws_start = pos;
        size_t ws_count      = 0u;
        while (ws_end < n) {
            const auto dn      = decode_utf8_at(text, ws_end);
            const CharClass cn = classify_cp(dn.codepoint, dn.valid);
            if (cn != CharClass::Whitespace && cn != CharClass::Newline) {
                break;
            }
            last_ws_start = ws_end;
            ws_end       += dn.length;
            ++ws_count;
            if (cn == CharClass::Newline) {
                last_nl_end = ws_end;
            }
        }

        if (last_nl_end > pos) {
            pieces.push_back(text.substr(pos, last_nl_end - pos));
            pos = last_nl_end;
        } else if (ws_end < n && ws_count >= 2u) {
            // Preserve the final horizontal space so it attaches to the next token
            pieces.push_back(text.substr(pos, last_ws_start - pos));
            pos = last_ws_start;
        } else {
            pieces.push_back(text.substr(pos, ws_end - pos));
            pos = ws_end;
        }
    }

    return pieces;
}

// ---------------------------------------------------------------------------
// Tokenizer Construction & Loading
// ---------------------------------------------------------------------------
core::Result<Tokenizer> Tokenizer::from_spec(TokenizerSpec spec) {
    if (spec.tokens.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "tokenizer vocab is empty");
    }

    Tokenizer tok;
    tok.model_         = spec.model;
    tok.pre_tokenizer_ = spec.pre_tokenizer;
    tok.tokens_        = std::move(spec.tokens);
    tok.scores_        = std::move(spec.scores);
    tok.chat_template_ = std::move(spec.chat_template);

    tok.bos_token_id_     = spec.bos_token_id;
    tok.eos_token_id_     = spec.eos_token_id;
    tok.eot_token_id_     = spec.eot_token_id;
    tok.eom_token_id_     = spec.eom_token_id;
    tok.padding_token_id_ = spec.padding_token_id;
    tok.mask_token_id_    = spec.mask_token_id;
    tok.unk_token_id_     = spec.unk_token_id;
    tok.add_bos_token_    = spec.add_bos_token;
    tok.add_eos_token_    = spec.add_eos_token;

    tok.byte_fallback_ids_.fill(-1);

    const size_t vocab_n = tok.tokens_.size();
    tok.token_types_.resize(vocab_n, TokenType::Normal);
    for (size_t i = 0u; i < vocab_n; ++i) {
        if (i < spec.token_types.size()) {
            tok.token_types_[i] = static_cast<TokenType>(spec.token_types[i]);
        } else {
            const std::string_view s = tok.tokens_[i];
            if (static_cast<int32_t>(i) == tok.bos_token_id_ ||
                static_cast<int32_t>(i) == tok.eos_token_id_ ||
                static_cast<int32_t>(i) == tok.eot_token_id_ ||
                static_cast<int32_t>(i) == tok.eom_token_id_ ||
                (s.size() >= 5u && s.substr(0, 2) == "<|" && s.substr(s.size() - 2u) == "|>")) {
                tok.token_types_[i] = TokenType::Control;
            }
        }
    }

    tok.token_to_id_.reserve(vocab_n * 2u);
    for (size_t i = 0u; i < vocab_n; ++i) {
        tok.token_to_id_.emplace(tok.tokens_[i], static_cast<int32_t>(i));
        uint8_t byte_val = 0u;
        if (parse_hex_byte_token(tok.tokens_[i], byte_val)) {
            tok.byte_fallback_ids_[byte_val] = static_cast<int32_t>(i);
        }
    }

    // Detect GPT-2 byte-unicode encoding (presence of U+0120 'Ġ' = \xC4\xA0 or U+010A 'Ċ' = \xC4\x8A)
    tok.gpt2_byte_tid_.fill(-1);
    if (tok.model_ == TokenizerModel::ByteBpe) {
        const bool has_gpt2_space = tok.token_to_id_.contains("\xC4\xA0");
        const bool has_gpt2_nl    = tok.token_to_id_.contains("\xC4\x8A");
        const bool has_raw_space  = tok.token_to_id_.contains(" ");
        tok.uses_gpt2_byte_encoding_ = has_gpt2_space || has_gpt2_nl || !has_raw_space;
        if (tok.uses_gpt2_byte_encoding_) {
            const auto& tbl = gpt2_tables();
            for (uint32_t b = 0u; b < 256u; ++b) {
                const uint8_t len = tbl.byte_utf8_len[b];
                const std::string key(&tbl.byte_utf8_buf[b * 2u], len);
                const auto it = tok.token_to_id_.find(key);
                if (it != tok.token_to_id_.end()) {
                    tok.gpt2_byte_tid_[b] = it->second;
                } else if (tok.byte_fallback_ids_[b] >= 0) {
                    tok.gpt2_byte_tid_[b] = tok.byte_fallback_ids_[b];
                } else if (tok.unk_token_id_ >= 0) {
                    tok.gpt2_byte_tid_[b] = tok.unk_token_id_;
                }
            }
        }
    } else {
        tok.uses_gpt2_byte_encoding_ = false;
    }

    // Index BPE merge ranks using compact 64-bit (left_id, right_id) keys (ZERO heap strings per merge!)
    if (!spec.merges.empty()) {
        tok.merge_ranks_.reserve(spec.merges.size() * 2u);
        for (size_t r = 0u; r < spec.merges.size(); ++r) {
            const std::string_view m = spec.merges[r];
            const size_t sp = m.find(' ');
            if (sp == std::string_view::npos || sp == 0u || sp + 1u >= m.size()) {
                continue;
            }
            const std::string_view left_sv  = m.substr(0u, sp);
            const std::string_view right_sv = m.substr(sp + 1u);

            auto it_l = tok.token_to_id_.find(std::string(left_sv));
            auto it_r = tok.token_to_id_.find(std::string(right_sv));
            if (it_l == tok.token_to_id_.end() || it_r == tok.token_to_id_.end()) {
                continue;
            }
            std::string merged;
            merged.reserve(left_sv.size() + right_sv.size());
            merged.append(left_sv);
            merged.append(right_sv);
            auto it_m = tok.token_to_id_.find(merged);
            if (it_m == tok.token_to_id_.end()) {
                continue;
            }
            tok.merge_ranks_.emplace(
                pack_pair(it_l->second, it_r->second),
                MergeEntry{static_cast<uint32_t>(r), it_m->second});
        }
    }

    // Discover EOM / EOG / EOT token IDs cleanly
    if (tok.eom_token_id_ < 0) {
        if (const int32_t id = tok.find_token_id("<|eom|>"); id >= 0) {
            tok.eom_token_id_ = id;
        } else if (const int32_t id2 = tok.find_token_id("<|eom_id|>"); id2 >= 0) {
            tok.eom_token_id_ = id2;
        }
    }
    if (tok.eot_token_id_ < 0) {
        if (const int32_t id = tok.find_token_id("<|eot|>"); id >= 0) {
            tok.eot_token_id_ = id;
        } else if (const int32_t id2 = tok.find_token_id("<|eot_id|>"); id2 >= 0) {
            tok.eot_token_id_ = id2;
        }
    }

    auto register_eog_id = [&](int32_t id) {
        if (id >= 0 && static_cast<size_t>(id) < vocab_n) {
            tok.eog_ids_.insert(id);
        }
    };
    register_eog_id(tok.eos_token_id_);
    register_eog_id(tok.eot_token_id_);
    for (std::string_view eog_name : {
             std::string_view("<|end_of_text|>"),
             std::string_view("<|eot|>"),
             std::string_view("<|eot_id|>"),
             std::string_view("<|im_end|>"),
             std::string_view("<|endoftext|>"),
             std::string_view("<|eos|>"),
             std::string_view("</s>"),
         }) {
        register_eog_id(tok.find_token_id(eog_name));
    }

    tok.build_special_trie();
    return tok;
}

core::Result<Tokenizer> Tokenizer::from_gguf_file(const core::GgufFile& gguf) {
    TokenizerSpec spec{};

    if (const auto* mv = find_tok_kv(gguf, "model")) {
        if (auto sv = mv->as_string(); sv.has_value()) {
            spec.model_name = std::string(*sv);
            spec.model      = parse_model_kind(*sv);
        }
    }
    if (const auto* pv = find_tok_kv(gguf, "pre")) {
        if (auto sv = pv->as_string(); sv.has_value()) {
            spec.pre_name      = std::string(*sv);
            spec.pre_tokenizer = parse_pre_kind(*sv);
        }
    }
    if (const auto* tv = find_tok_kv(gguf, "tokens")) {
        if (const auto* arr = tv->as_array(); arr != nullptr && !arr->skipped) {
            spec.tokens.reserve(arr->elements.size());
            for (const auto& elem : arr->elements) {
                if (auto sv = elem.as_string(); sv.has_value()) {
                    spec.tokens.emplace_back(*sv);
                } else {
                    spec.tokens.emplace_back();
                }
            }
        }
    }
    if (spec.tokens.empty()) {
        return core::Status::Error(
            core::ErrorCode::NotFound,
            "GGUF file missing tokenizer tokens array (ensure skip_large_arrays=false)");
    }

    if (const auto* ttv = find_tok_kv(gguf, "token_type")) {
        if (const auto* arr = ttv->as_array(); arr != nullptr && !arr->skipped) {
            spec.token_types.reserve(arr->elements.size());
            for (const auto& elem : arr->elements) {
                spec.token_types.push_back(static_cast<int32_t>(elem.as_int().value_or(1)));
            }
        }
    }
    if (const auto* sv = find_tok_kv(gguf, "scores")) {
        if (const auto* arr = sv->as_array(); arr != nullptr && !arr->skipped) {
            spec.scores.reserve(arr->elements.size());
            for (const auto& elem : arr->elements) {
                spec.scores.push_back(static_cast<float>(elem.as_double().value_or(0.0)));
            }
        }
    }
    if (const auto* mgv = find_tok_kv(gguf, "merges")) {
        if (const auto* arr = mgv->as_array(); arr != nullptr && !arr->skipped) {
            spec.merges.reserve(arr->elements.size());
            for (const auto& elem : arr->elements) {
                if (auto sv = elem.as_string(); sv.has_value()) {
                    spec.merges.emplace_back(*sv);
                }
            }
        }
    }

    auto read_id = [&](std::string_view suffix, int32_t& dst) {
        if (const auto* v = find_tok_kv(gguf, suffix)) {
            if (auto i = v->as_int(); i.has_value()) {
                dst = static_cast<int32_t>(*i);
            }
        }
    };
    read_id("bos_token_id", spec.bos_token_id);
    read_id("eos_token_id", spec.eos_token_id);
    read_id("eot_token_id", spec.eot_token_id);
    read_id("eom_token_id", spec.eom_token_id);
    read_id("padding_token_id", spec.padding_token_id);
    read_id("mask_token_id", spec.mask_token_id);
    read_id("unknown_token_id", spec.unk_token_id);

    if (const auto* ab = find_tok_kv(gguf, "add_bos_token")) {
        spec.add_bos_token = ab->as_bool().value_or(false);
    } else if (spec.bos_token_id >= 0 &&
               (spec.pre_tokenizer == PreTokenizerKind::Llama3 ||
                spec.pre_tokenizer == PreTokenizerKind::O200k ||
                spec.pre_tokenizer == PreTokenizerKind::Inkling2 ||
                spec.pre_tokenizer == PreTokenizerKind::Tekken ||
                spec.model == TokenizerModel::SentencePiece)) {
        spec.add_bos_token = true;
    }
    if (const auto* ae = find_tok_kv(gguf, "add_eos_token")) {
        spec.add_eos_token = ae->as_bool().value_or(false);
    }
    if (const auto* ct = gguf.find_kv("tokenizer.chat_template")) {
        if (auto sv = ct->as_string(); sv.has_value()) {
            spec.chat_template = std::string(*sv);
        }
    }

    return from_spec(std::move(spec));
}

core::Result<Tokenizer> Tokenizer::from_gguf_sharded(const core::GgufShardedModel& gguf) {
    if (gguf.shards.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "empty GgufShardedModel");
    }
    return from_gguf_file(gguf.shards[0]);
}

core::Result<Tokenizer> Tokenizer::load_from_gguf_path(
    const std::filesystem::path& path,
    const core::IFileSystem* fs) {
    core::GgufReadOptions opts{};
    opts.skip_large_arrays      = false;
    opts.validate_tensor_bounds = false;
    auto file_res = core::read_gguf_file(path, opts, fs);
    if (!file_res.ok()) {
        return file_res.status();
    }
    return from_gguf_file(file_res.value());
}

void Tokenizer::build_special_trie() {
    special_trie_.clear();
    special_trie_.push_back(TrieNode{});
    special_first_byte_.fill(0u);
    has_user_defined_tokens_ = false;

    for (size_t i = 0u; i < tokens_.size(); ++i) {
        const TokenType tt = token_types_[i];
        if (tt != TokenType::Control && tt != TokenType::UserDefined) {
            continue;
        }
        const std::string& s = tokens_[i];
        if (s.empty()) {
            continue;
        }
        if (tt == TokenType::UserDefined) {
            has_user_defined_tokens_ = true;
        }
        special_first_byte_[static_cast<uint8_t>(s[0])] = 1u;
        uint32_t cur = 0u;
        for (unsigned char ch : s) {
            auto& edges = special_trie_[cur].edges;
            uint32_t next_node = 0u;
            bool found = false;
            for (const auto& [b, dst] : edges) {
                if (b == ch) {
                    next_node = dst;
                    found = true;
                    break;
                }
            }
            if (!found) {
                next_node = static_cast<uint32_t>(special_trie_.size());
                edges.emplace_back(ch, next_node);
                special_trie_.push_back(TrieNode{});
            }
            cur = next_node;
        }
        if (special_trie_[cur].token_id < 0) {
            special_trie_[cur].token_id = static_cast<int32_t>(i);
        }
    }
}

void Tokenizer::encode_bpe_piece(std::string_view piece, std::vector<int32_t>& out) const {
    if (piece.empty()) {
        return;
    }

    struct Sym {
        int32_t id    = -1;
        int32_t prev  = -1;
        int32_t next  = -1;
        bool    alive = true;
    };

    std::vector<Sym> syms;
    syms.reserve(piece.size());

    if (uses_gpt2_byte_encoding_) {
        // Direct O(1) lookup per raw byte using precomputed gpt2_byte_tid_ (zero heap strings!).
        for (unsigned char raw_b : piece) {
            const int32_t tid = gpt2_byte_tid_[raw_b];
            if (tid >= 0) {
                const int32_t idx = static_cast<int32_t>(syms.size());
                if (!syms.empty()) {
                    syms.back().next = idx;
                }
                syms.push_back(Sym{tid, idx - 1, -1, true});
            }
        }
    } else {
        size_t pos = 0u;
        while (pos < piece.size()) {
            const auto d = decode_utf8_at(piece, pos);
            const size_t len = std::max<size_t>(1u, d.length);
            const std::string cp_str(piece.substr(pos, len));
            auto it = token_to_id_.find(cp_str);
            int32_t tid = -1;
            if (it != token_to_id_.end()) {
                tid = it->second;
            } else {
                const uint8_t raw_b = static_cast<uint8_t>(piece[pos]);
                if (byte_fallback_ids_[raw_b] >= 0) {
                    tid = byte_fallback_ids_[raw_b];
                } else if (unk_token_id_ >= 0) {
                    tid = unk_token_id_;
                }
            }
            if (tid >= 0) {
                const int32_t idx = static_cast<int32_t>(syms.size());
                if (!syms.empty()) {
                    syms.back().next = idx;
                }
                syms.push_back(Sym{tid, idx - 1, -1, true});
            }
            pos += len;
        }
    }

    if (syms.empty()) {
        return;
    }
    if (syms.size() == 1u) {
        out.push_back(syms[0].id);
        return;
    }

    struct HeapItem {
        uint32_t rank;
        int32_t  left_idx;
        int32_t  right_idx;
        int32_t  left_id;
        int32_t  right_id;
        int32_t  merged_id;

        bool operator>(const HeapItem& o) const noexcept {
            if (rank != o.rank) return rank > o.rank;
            return left_idx > o.left_idx;
        }
    };

    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;

    auto try_push_pair = [&](int32_t l_idx, int32_t r_idx) {
        if (l_idx < 0 || r_idx < 0) return;
        const auto it = merge_ranks_.find(pack_pair(syms[static_cast<size_t>(l_idx)].id,
                                                    syms[static_cast<size_t>(r_idx)].id));
        if (it != merge_ranks_.end()) {
            pq.push(HeapItem{
                it->second.rank,
                l_idx,
                r_idx,
                syms[static_cast<size_t>(l_idx)].id,
                syms[static_cast<size_t>(r_idx)].id,
                it->second.merged_id,
            });
        }
    };

    for (int32_t i = 0; i + 1 < static_cast<int32_t>(syms.size()); ++i) {
        try_push_pair(i, i + 1);
    }

    while (!pq.empty()) {
        const HeapItem top = pq.top();
        pq.pop();

        auto& ls = syms[static_cast<size_t>(top.left_idx)];
        auto& rs = syms[static_cast<size_t>(top.right_idx)];
        if (!ls.alive || !rs.alive || ls.next != top.right_idx ||
            ls.id != top.left_id || rs.id != top.right_id) {
            continue; // Stale heap entry
        }

        ls.id   = top.merged_id;
        ls.next = rs.next;
        rs.alive = false;
        if (rs.next >= 0) {
            syms[static_cast<size_t>(rs.next)].prev = top.left_idx;
        }

        try_push_pair(ls.prev, top.left_idx);
        try_push_pair(top.left_idx, ls.next);
    }

    for (int32_t cur = 0; cur >= 0; cur = syms[static_cast<size_t>(cur)].next) {
        if (syms[static_cast<size_t>(cur)].alive) {
            out.push_back(syms[static_cast<size_t>(cur)].id);
        }
    }
}

void Tokenizer::encode_spm_segment(std::string_view segment, std::vector<int32_t>& out) const {
    if (segment.empty()) {
        return;
    }
    // Replace ASCII space with U+2581 ('▁') and prepend leading '▁'
    std::string norm;
    norm.reserve(segment.size() + 16u);
    norm.append(kSpmSpaceUtf8);
    for (char c : segment) {
        if (c == ' ') {
            norm.append(kSpmSpaceUtf8);
        } else {
            norm.push_back(c);
        }
    }

    const size_t n = norm.size();
    const float kNegInf = -std::numeric_limits<float>::infinity();
    std::vector<float>   best(n + 1u, kNegInf);
    std::vector<size_t>  prev_pos(n + 1u, 0u);
    std::vector<int32_t> prev_tok(n + 1u, -1);
    best[0] = 0.0f;

    constexpr size_t kMaxTokLen = 64u;
    for (size_t i = 0u; i < n; ++i) {
        if (best[i] == kNegInf) {
            continue;
        }
        bool matched_any = false;
        const size_t max_len = std::min(kMaxTokLen, n - i);
        for (size_t len = 1u; len <= max_len; ++len) {
            auto it = token_to_id_.find(norm.substr(i, len));
            if (it == token_to_id_.end()) {
                continue;
            }
            const int32_t tid = it->second;
            const float sc = (static_cast<size_t>(tid) < scores_.size()) ? scores_[static_cast<size_t>(tid)] : -1.0f;
            if (best[i] + sc > best[i + len]) {
                best[i + len]     = best[i] + sc;
                prev_pos[i + len] = i;
                prev_tok[i + len] = tid;
                matched_any       = true;
            }
        }
        if (!matched_any) {
            const uint8_t b = static_cast<uint8_t>(norm[i]);
            const int32_t fb = (byte_fallback_ids_[b] >= 0) ? byte_fallback_ids_[b] : unk_token_id_;
            const float penalty = -100.0f;
            if (best[i] + penalty > best[i + 1u]) {
                best[i + 1u]     = best[i] + penalty;
                prev_pos[i + 1u] = i;
                prev_tok[i + 1u] = fb;
            }
        }
    }

    std::vector<int32_t> rev;
    for (size_t cur = n; cur > 0u; cur = prev_pos[cur]) {
        if (prev_tok[cur] >= 0) {
            rev.push_back(prev_tok[cur]);
        }
    }
    std::reverse(rev.begin(), rev.end());
    out.insert(out.end(), rev.begin(), rev.end());
}

core::Result<std::vector<int32_t>> Tokenizer::encode(
    std::string_view text,
    const EncodeOptions& opts) const {
    if (!valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "tokenizer is not initialized");
    }

    std::vector<int32_t> ids;
    ids.reserve(text.size() / 3u + 8u);

    auto encode_plain_span = [&](std::string_view plain) {
        if (plain.empty()) {
            return;
        }
        if (model_ == TokenizerModel::SentencePiece) {
            encode_spm_segment(plain, ids);
            return;
        }
        const auto pieces = pretokenize_dfa(plain, pre_tokenizer_);
        if (pieces.size() >= 64u) {
            // Exact per-call piece memoization (100% bit-identical BPE, eliminates redundant merges on long prompts!)
            std::unordered_map<std::string_view, std::pair<size_t, size_t>> memo;
            memo.reserve(std::min<size_t>(pieces.size(), 4096u));
            for (std::string_view p : pieces) {
                const auto it = memo.find(p);
                if (it != memo.end()) {
                    const size_t off = it->second.first;
                    const size_t cnt = it->second.second;
                    const size_t cur = ids.size();
                    ids.resize(cur + cnt);
                    for (size_t j = 0u; j < cnt; ++j) {
                        ids[cur + j] = ids[off + j];
                    }
                } else {
                    const size_t before = ids.size();
                    encode_bpe_piece(p, ids);
                    memo.emplace(p, std::make_pair(before, ids.size() - before));
                }
            }
        } else {
            for (std::string_view p : pieces) {
                encode_bpe_piece(p, ids);
            }
        }
    };

    const bool scan_trie = (special_trie_.size() > 1u) && (opts.parse_special || has_user_defined_tokens_);
    if (!scan_trie) {
        encode_plain_span(text);
    } else {
        size_t plain_start = 0u;
        size_t pos         = 0u;
        while (pos < text.size()) {
            const uint8_t b = static_cast<uint8_t>(text[pos]);
            if (!special_first_byte_[b]) {
                ++pos;
                continue;
            }
            // Longest-match prefix walk on special_trie_
            uint32_t cur         = 0u;
            int32_t  best_id     = -1;
            size_t   best_end    = pos;
            size_t   scan        = pos;
            while (scan < text.size()) {
                const uint8_t ch = static_cast<uint8_t>(text[scan]);
                uint32_t next    = 0u;
                bool matched     = false;
                for (const auto& [edge_b, dst] : special_trie_[cur].edges) {
                    if (edge_b == ch) {
                        next    = dst;
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    break;
                }
                cur = next;
                ++scan;
                if (special_trie_[cur].token_id >= 0) {
                    const int32_t cand_id = special_trie_[cur].token_id;
                    if (opts.parse_special || token_types_[static_cast<size_t>(cand_id)] == TokenType::UserDefined) {
                        best_id  = cand_id;
                        best_end = scan;
                    }
                }
            }
            if (best_id >= 0) {
                if (pos > plain_start) {
                    encode_plain_span(text.substr(plain_start, pos - plain_start));
                }
                ids.push_back(best_id);
                pos         = best_end;
                plain_start = best_end;
            } else {
                ++pos;
            }
        }
        if (plain_start < text.size()) {
            encode_plain_span(text.substr(plain_start));
        }
    }

    if (opts.add_bos && bos_token_id_ >= 0) {
        if (ids.empty() || ids.front() != bos_token_id_) {
            ids.insert(ids.begin(), bos_token_id_);
        }
    }
    if (opts.add_eos && eos_token_id_ >= 0) {
        if (ids.empty() || ids.back() != eos_token_id_) {
            ids.push_back(eos_token_id_);
        }
    }

    return ids;
}

core::Result<std::vector<int32_t>> Tokenizer::encode_prompt(
    std::string_view text,
    bool parse_special) const {
    EncodeOptions opts{};
    opts.add_bos       = add_bos_token_;
    opts.add_eos       = add_eos_token_;
    opts.parse_special = parse_special;
    return encode(text, opts);
}

std::string Tokenizer::decode_token_bytes(int32_t token_id, bool skip_special) const {
    if (token_id < 0 || static_cast<size_t>(token_id) >= tokens_.size()) {
        return {};
    }
    const TokenType tt = token_types_[static_cast<size_t>(token_id)];
    const std::string& raw = tokens_[static_cast<size_t>(token_id)];

    if (tt == TokenType::Control || tt == TokenType::Unused) {
        return skip_special ? std::string{} : raw;
    }
    if (tt == TokenType::UserDefined) {
        return raw;
    }

    uint8_t byte_val = 0u;
    if (tt == TokenType::Byte || parse_hex_byte_token(raw, byte_val)) {
        if (parse_hex_byte_token(raw, byte_val)) {
            return std::string(1u, static_cast<char>(byte_val));
        }
    }

    if (model_ == TokenizerModel::SentencePiece) {
        std::string out;
        out.reserve(raw.size());
        size_t pos = 0u;
        while (pos < raw.size()) {
            if (pos + kSpmSpaceUtf8.size() <= raw.size() &&
                std::memcmp(raw.data() + pos, kSpmSpaceUtf8.data(), kSpmSpaceUtf8.size()) == 0) {
                out.push_back(' ');
                pos += kSpmSpaceUtf8.size();
            } else {
                out.push_back(raw[pos]);
                ++pos;
            }
        }
        return out;
    }

    if (uses_gpt2_byte_encoding_) {
        return gpt2_unicode_to_bytes(raw);
    }
    return raw;
}

std::string Tokenizer::decode(std::span<const int32_t> tokens, bool skip_special) const {
    StreamingDetokenizer detok(this);
    std::string out;
    out.reserve(tokens.size() * 4u);
    for (int32_t id : tokens) {
        out += detok.push_token(id, skip_special);
    }
    out += detok.flush();
    if (model_ == TokenizerModel::SentencePiece && !out.empty() && out.front() == ' ') {
        out.erase(out.begin());
    }
    return out;
}

std::string_view Tokenizer::token_text(int32_t token_id) const noexcept {
    if (token_id < 0 || static_cast<size_t>(token_id) >= tokens_.size()) {
        return {};
    }
    return tokens_[static_cast<size_t>(token_id)];
}

TokenType Tokenizer::token_type(int32_t token_id) const noexcept {
    if (token_id < 0 || static_cast<size_t>(token_id) >= token_types_.size()) {
        return TokenType::Undefined;
    }
    return token_types_[static_cast<size_t>(token_id)];
}

int32_t Tokenizer::find_token_id(std::string_view token_str) const noexcept {
    auto it = token_to_id_.find(std::string(token_str));
    return (it == token_to_id_.end()) ? -1 : it->second;
}

bool Tokenizer::is_eog(int32_t token_id, bool stop_on_eom) const noexcept {
    if (eog_ids_.contains(token_id)) {
        return true;
    }
    if (stop_on_eom && eom_token_id_ >= 0 && token_id == eom_token_id_) {
        return true;
    }
    return false;
}

bool Tokenizer::is_special(int32_t token_id) const noexcept {
    const TokenType tt = token_type(token_id);
    return tt == TokenType::Control || tt == TokenType::UserDefined || tt == TokenType::Unused;
}

std::vector<int32_t> Tokenizer::eog_token_ids(bool include_eom) const {
    std::vector<int32_t> out(eog_ids_.begin(), eog_ids_.end());
    if (include_eom && eom_token_id_ >= 0 && !eog_ids_.contains(eom_token_id_)) {
        out.push_back(eom_token_id_);
    }
    std::sort(out.begin(), out.end());
    return out;
}

// ---------------------------------------------------------------------------
// UTF-8-Aware StreamingDetokenizer
// ---------------------------------------------------------------------------
std::string StreamingDetokenizer::push_token(int32_t token_id, bool skip_special) {
    if (tokenizer_ == nullptr) {
        return {};
    }
    return push_bytes(tokenizer_->decode_token_bytes(token_id, skip_special));
}

std::string StreamingDetokenizer::push_bytes(std::string_view raw_bytes) {
    if (raw_bytes.empty()) {
        return {};
    }
    pending_.append(raw_bytes);

    std::string ready;
    ready.reserve(pending_.size());
    size_t pos = 0u;
    const size_t n = pending_.size();

    while (pos < n) {
        const auto d = decode_utf8_at(pending_, pos);
        if (d.valid) {
            ready.append(pending_.data() + pos, d.length);
            pos += d.length;
        } else if (is_valid_incomplete_utf8_prefix(pending_, pos)) {
            // Wait for subsequent bytes from the next token
            break;
        } else {
            // Definitely invalid byte sequence -> emit U+FFFD and advance 1 byte
            ready.append(kUtf8Replacement);
            pos += 1u;
        }
    }

    if (pos > 0u) {
        pending_.erase(0u, pos);
    }
    return ready;
}

std::string StreamingDetokenizer::flush() {
    if (pending_.empty()) {
        return {};
    }
    std::string out;
    size_t pos = 0u;
    const size_t n = pending_.size();
    while (pos < n) {
        const auto d = decode_utf8_at(pending_, pos);
        if (d.valid) {
            out.append(pending_.data() + pos, d.length);
            pos += d.length;
        } else if (is_valid_incomplete_utf8_prefix(pending_, pos)) {
            // Single U+FFFD for the trailing truncated multi-byte sequence
            out.append(kUtf8Replacement);
            pos = n;
        } else {
            out.append(kUtf8Replacement);
            pos += 1u;
        }
    }
    pending_.clear();
    return out;
}

} // namespace valinor::engine::vocab
