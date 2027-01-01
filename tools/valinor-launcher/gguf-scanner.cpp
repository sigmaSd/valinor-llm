#include "gguf-scanner.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <set>

namespace fs = std::filesystem;

namespace {

static std::string to_lower_copy(std::string s) {
    for (char & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

static bool contains_ci(const std::string & hay, const std::string & needle) {
    return to_lower_copy(hay).find(to_lower_copy(needle)) != std::string::npos;
}

// Pure binary GGUF header reader (256 KiB user-space buffer avoids lseek thrash on huge tokenizer arrays)
struct BinReader {
    std::ifstream ifs;
    std::vector<char> buf;
    size_t pos = 0;
    size_t end = 0;
    uint64_t offset = 0; // bytes consumed since the start of the file
    bool ok = true;

    explicit BinReader(const fs::path & p) : ifs(p, std::ios::binary), buf(256 * 1024) {
        ok = ifs.is_open();
    }

    bool refill() {
        if (!ok) return false;
        if (ifs.eof()) { ok = false; return false; }
        ifs.read(buf.data(), (std::streamsize) buf.size());
        end = (size_t) ifs.gcount();
        pos = 0;
        if (end == 0) { ok = false; return false; }
        return true;
    }

    bool read_bytes(char * dst, size_t n) {
        if (!ok) return false;
        while (n > 0) {
            if (pos == end && !refill()) return false;
            size_t avail = end - pos;
            size_t take  = n < avail ? n : avail;
            std::memcpy(dst, buf.data() + pos, take);
            pos += take;
            dst += take;
            n   -= take;
            offset += take;
        }
        return true;
    }

    template <typename T>
    bool read_pod(T & out) {
        return read_bytes((char *) &out, sizeof(T));
    }

    bool skip(uint64_t n) {
        if (!ok) return false;
        offset += n;
        uint64_t avail = (uint64_t) (end - pos);
        if (n <= avail) {
            pos += (size_t) n;
            return true;
        }
        n -= avail;
        pos = end = 0;
        if (ifs.eof()) { ok = false; return false; }
        ifs.seekg((std::streamoff) n, std::ios::cur);
        if (!ifs.good()) { ok = false; return false; }
        return true;
    }

    bool read_str(std::string & out, uint64_t max_len = 512 * 1024) {
        uint64_t len = 0;
        if (!read_pod(len)) return false;
        if (len > max_len) {
            if (!skip(len)) return false;
            out.clear();
            return true;
        }
        out.resize((size_t) len);
        if (len > 0 && !read_bytes(out.data(), (size_t) len)) {
            return false;
        }
        return true;
    }

    bool skip_val(uint32_t vtype) {
        switch (vtype) {
            case 0: case 1: case 7: return skip(1); // u8, i8, bool
            case 2: case 3:         return skip(2); // u16, i16
            case 4: case 5: case 6: return skip(4); // u32, i32, f32
            case 10: case 11: case 12: return skip(8); // u64, i64, f64
            case 8: { // string
                uint64_t len = 0;
                if (!read_pod(len)) return false;
                return skip(len);
            }
            case 9: { // array
                uint32_t etype = 0;
                uint64_t count = 0;
                if (!read_pod(etype) || !read_pod(count)) return false;
                if (count > 50000000ULL) { ok = false; return false; }
                switch (etype) {
                    case 0: case 1: case 7: return skip(count);
                    case 2: case 3:         return skip(count * 2);
                    case 4: case 5: case 6: return skip(count * 4);
                    case 10: case 11: case 12: return skip(count * 8);
                    default:
                        for (uint64_t i = 0; i < count; ++i) {
                            if (!skip_val(etype)) return false;
                        }
                        return true;
                }
            }
            default:
                ok = false;
                return false;
        }
    }
};

static std::string classify_family_label(const std::string & arch, const std::string & name, bool dflash_causal, const std::string & kind) {
    const std::string a = to_lower_copy(arch);
    const std::string n = to_lower_copy(name);

    if (kind == "lora") return "LoRA Adapter";
    if (kind == "mmproj" || a == "clip") return "Vision Projector";
    if (a == "dflash") return dflash_causal ? "DSpine Drafter" : "DFlash2 Drafter";
    if (a == "dspine2") return "DSpine2 Drafter";
    if (a == "qwen4exp" || a == "qwen4") return "Qwen4 MoE";
    if (a == "nemotron_h_moe" || a == "nemotron_h" || n.find("cascade-3") != std::string::npos) return "Cascade-3 / Nemotron-H";
    if (a == "nemochonk" || n.find("nemochonk") != std::string::npos) return "NemoChonk";
    if (a == "muse_glimmer" || a == "muse-glimmer" || n.find("muse") != std::string::npos || n.find("glimmer") != std::string::npos) return "Muse-Glimmer";
    if (a == "qwen3moe" || a == "qwen3next" || a == "qwen35moe") return "Qwen3 MoE";
    if (a == "qwen3" || a == "qwen35") return "Qwen3";
    if (a == "qwen2moe") return "Qwen2 MoE";
    if (a == "qwen2") return "Qwen2";
    if (a == "deepseek2" || a == "deepseek" || n.find("deepseek") != std::string::npos) return "DeepSeek";
    if (a == "gpt-oss" || a == "gptoss" || n.find("gpt-oss") != std::string::npos) return "GPT-OSS";
    if (a == "gemma4" || n.find("gemma-4") != std::string::npos || n.find("gemma4") != std::string::npos) return "Gemma 4";
    if (a == "gemma3" || a == "gemma2" || a == "gemma") return "Gemma";
    if (a == "glm4" || a == "glm4moe" || a == "chatglm") return "GLM-4";
    if (a.rfind("glm5", 0) == 0 || n.find("glm-5") != std::string::npos) return "GLM-5";
    if (a == "llama" || a == "llama4") return "Llama";
    if (a == "mistral3" || a == "mistral") return "Mistral";
    if (a == "phi3" || a == "phi2") return "Phi";
    if (a == "command-r") return "Command-R";
    if (a == "minimax-m2" || n.find("minimax") != std::string::npos) return "MiniMax";
    if (a == "kimi" || n.find("kimi") != std::string::npos) return "Kimi";
    if (!arch.empty()) return arch;
    return "GGUF Model";
}

static void detect_reasoning_capabilities(ValinorModelCaps & caps, const std::string & chat_tmpl) {
    const std::string a = to_lower_copy(caps.arch);
    const std::string n = to_lower_copy(caps.model_name);
    const std::string t = to_lower_copy(chat_tmpl);

    if (caps.kind != "model") {
        caps.supports_thinking           = false;
        caps.supports_reasoning_effort   = false;
        caps.supports_reasoning_preserve = false;
        caps.reasoning_effort_levels.clear();
        return;
    }

    // 1. Inspect Jinja chat template directly (highest accuracy)
    if (!t.empty()) {
        if (t.find("enable_thinking") != std::string::npos ||
            t.find("<think>") != std::string::npos ||
            t.find("</think>") != std::string::npos ||
            t.find("<|thought|>") != std::string::npos ||
            t.find("<|channel>thought") != std::string::npos ||
            t.find("reasoning_content") != std::string::npos) {
            caps.supports_thinking = true;
        }
        if (t.find("reasoning_effort") != std::string::npos) {
            caps.supports_reasoning_effort = true;
            caps.supports_thinking = true;

            // Extract supported effort levels mentioned in template in canonical order
            static const char * k_levels[] = { "none", "minimal", "low", "medium", "high", "xhigh" };
            for (const char * lvl : k_levels) {
                std::string q1 = std::string("'") + lvl + "'";
                std::string q2 = std::string("\"") + lvl + "\"";
                if (t.find(q1) != std::string::npos || t.find(q2) != std::string::npos) {
                    caps.reasoning_effort_levels.push_back(lvl);
                }
            }
            // If template mentions xhigh (or low+medium) with high as implicit else-default, ensure 'high' is selectable
            auto has_lvl = [&](const char * l) {
                return std::find(caps.reasoning_effort_levels.begin(), caps.reasoning_effort_levels.end(), l) != caps.reasoning_effort_levels.end();
            };
            if ((has_lvl("xhigh") || (has_lvl("low") && has_lvl("medium"))) && !has_lvl("high")) {
                auto it = std::find(caps.reasoning_effort_levels.begin(), caps.reasoning_effort_levels.end(), "xhigh");
                caps.reasoning_effort_levels.insert(it, "high");
            }
        }
        if (t.find("preserve_reasoning") != std::string::npos) {
            caps.supports_reasoning_preserve = true;
        }
    }

    // 2. Family-level fallback if template was missing or non-standard
    const bool is_qwen_think = (a == "qwen4exp" || a == "qwen4" || a == "qwen3" || a == "qwen3moe" ||
                                a == "qwen3next" || a == "qwen35" || a == "qwen35moe" ||
                                n.find("qwen3") != std::string::npos || n.find("qwen4") != std::string::npos);
    const bool is_nemochonk  = (a == "nemochonk" || n.find("nemochonk") != std::string::npos);
    const bool is_deepseek_r = (n.find("deepseek-r1") != std::string::npos || n.find("deepseek-v3.1") != std::string::npos ||
                                n.find("deepseek-v3.2") != std::string::npos || n.find("r1-") != std::string::npos);
    const bool is_gpt_oss    = (a == "gpt-oss" || a == "gptoss" || n.find("gpt-oss") != std::string::npos);
    const bool is_gemma4     = (a == "gemma4" || n.find("gemma-4") != std::string::npos || n.find("gemma4") != std::string::npos);
    const bool is_glm_think  = (a == "glm4" || a == "glm4moe" || n.find("glm-4.5") != std::string::npos || n.find("glm-4.7") != std::string::npos);
    const bool is_thinking_name = (n.find("thinking") != std::string::npos || n.find("reason") != std::string::npos || n.find("qwq") != std::string::npos);

    if (is_qwen_think || is_nemochonk || is_deepseek_r || is_gpt_oss || is_gemma4 || is_glm_think || is_thinking_name) {
        caps.supports_thinking = true;
    }
    if (is_gpt_oss || is_gemma4 || is_nemochonk) {
        caps.supports_reasoning_effort = true;
    }

    if (caps.supports_reasoning_effort && caps.reasoning_effort_levels.empty()) {
        if (is_gpt_oss) {
            caps.reasoning_effort_levels = { "low", "medium", "high" };
        } else {
            caps.reasoning_effort_levels = { "minimal", "low", "medium", "high" };
        }
    }
}

struct ShardMatch {
    bool        is_shard = false;
    int         index    = 1;
    int         total    = 1;
    std::string base_key;
};

static ShardMatch parse_shard_suffix(const std::string & filename) {
    static const std::regex re(R"((.+?)[-_.](\d{4,5})-of-(\d{4,5})\.gguf$)", std::regex::icase);
    std::smatch m;
    if (std::regex_match(filename, m, re)) {
        ShardMatch r;
        r.is_shard = true;
        r.base_key = m[1].str();
        r.index    = std::atoi(m[2].str().c_str());
        r.total    = std::atoi(m[3].str().c_str());
        return r;
    }
    return {};
}

static bool is_draft_vocab_file(const fs::path & fp) {
    const std::string low = to_lower_copy(fp.filename().u8string());
    if (low.size() < 4 || low.substr(low.size() - 4) != ".bin") {
        return false;
    }
    if (low.find("ranking") != std::string::npos || low.find("moe-cache") != std::string::npos) {
        return false;
    }
    const std::string parent_low = to_lower_copy(fp.parent_path().filename().u8string());
    if (parent_low == "draft-vocab" || parent_low == "draft_vocab") {
        return true;
    }
    return low.find("vocab") != std::string::npos ||
           low.find("en65k") != std::string::npos ||
           low == "en-fr.bin" ||
           low.find("draft") != std::string::npos;
}

static bool is_draft_vocab_filename(const std::string & fname) {
    return is_draft_vocab_file(fs::u8path(fname));
}

static std::string normalize_tag_text(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back(' ');
    for (char c : s) {
        unsigned char uc = (unsigned char) c;
        if (std::isalnum(uc) || c == '.') out.push_back((char) std::tolower(uc));
        else out.push_back(' ');
    }
    out.push_back(' ');
    return out;
}

// Extracts an explicit model generation tag when clearly stated in name/path (e.g. "qwen4", "qwen3.6", "nemochonk")
static std::string extract_gen_tag(const std::string & raw) {
    const std::string t = normalize_tag_text(raw);
    auto has = [&](const char * pat) { return t.find(pat) != std::string::npos; };
    if (has("nemochonk")) return "nemochonk";
    if (has("cascade 3") || has("cascade3") || has("nemotron")) return "nemotron_h";
    if (has("muse glimmer") || has("glimmer")) return "muse_glimmer";
    if (has("qwen4") || has("qwen 4")) return "qwen4";
    if (has("qwen3.8") || has("qwen 3.8") || has("q38")) return "qwen3.8";
    if (has("qwen3.6") || has("qwen 3.6")) return "qwen3.6";
    if (has("qwen3.5") || has("qwen 3.5")) return "qwen3.5";
    if (has("qwen3") || has("qwen 3")) return "qwen3";
    if (has("qwen2.5") || has("qwen 2.5")) return "qwen2.5";
    if (has("qwen2") || has("qwen 2")) return "qwen2";
    if (has("glm 5.3") || has("glm5.3") || has("glm53")) return "glm5.3";
    if (has("glm 5.2") || has("glm5.2") || has("glm52")) return "glm5.2";
    if (has("glm 5") || has("glm5")) return "glm5";
    if (has("glm 4.7") || has("glm4.7")) return "glm4.7";
    if (has("glm 4.5") || has("glm4.5")) return "glm4.5";
    if (has("glm 4") || has("glm4")) return "glm4";
    if (has("gemma 4") || has("gemma4")) return "gemma4";
    if (has("gemma 3") || has("gemma3")) return "gemma3";
    if (has("gemma 2") || has("gemma2")) return "gemma2";
    if (has("deepseek v3.2") || has("deepseek 3.2")) return "deepseek3.2";
    if (has("deepseek v3") || has("deepseek 3")) return "deepseek3";
    if (has("deepseek r1")) return "deepseek_r1";
    if (has("step 3.5") || has("step3.5") || has("step35")) return "step3.5";
    if (has("mimo 2") || has("mimo v2") || has("mimo2")) return "mimo2";
    if (has("gpt oss") || has("gptoss")) return "gpt_oss";
    if (has("llama 4") || has("llama4")) return "llama4";
    if (has("llama 3") || has("llama3")) return "llama3";
    if (has("mistral 3") || has("mistral3") || has("pixtral")) return "mistral";
    if (has("minicpm")) return "minicpm";
    return "";
}

static bool gen_tags_compatible(const std::string & model_tag, const std::string & model_arch, const std::string & cand_tag) {
    if (cand_tag.empty()) return true;
    std::string mtag = model_tag;
    if (mtag.empty()) {
        if (model_arch == "nemochonk") mtag = "nemochonk";
        else if (model_arch == "nemotron_h_moe" || model_arch == "nemotron_h") mtag = "nemotron_h";
        else if (model_arch == "qwen4exp") mtag = "qwen4";
        else if (model_arch == "qwen35" || model_arch == "qwen35moe") mtag = "qwen3.5";
        else if (model_arch == "qwen3" || model_arch == "qwen3moe" || model_arch == "qwen3next") mtag = "qwen3";
        else if (model_arch == "qwen2" || model_arch == "qwen2moe") mtag = "qwen2";
        else if (model_arch == "glm5-next") mtag = "glm5";
        else if (model_arch == "glm-dsa") mtag = "glm5.2";
        else if (model_arch == "glm4" || model_arch == "glm4moe") mtag = "glm4";
        else if (model_arch == "gemma4") mtag = "gemma4";
        else if (model_arch == "gemma3") mtag = "gemma3";
        else if (model_arch == "muse_glimmer" || model_arch == "muse-glimmer") mtag = "muse_glimmer";
        else if (model_arch == "step35") mtag = "step3.5";
        else if (model_arch == "mimo2") mtag = "mimo2";
        else if (model_arch == "deepseek32") mtag = "deepseek3.2";
        else if (model_arch == "deepseek2") mtag = "deepseek3";
    }
    if (mtag.empty()) return true;
    if (mtag == cand_tag) return true;
    // qwen4exp houses both Qwen3.8-Flash-Next (embd=2560) and Qwen4 (embd=2048); embedding_length separates them
    if ((mtag == "qwen4" && cand_tag == "qwen3.8") || (mtag == "qwen3.8" && cand_tag == "qwen4")) {
        return model_arch == "qwen4exp";
    }
    // Generic family tag (e.g. glm5 matches glm5.3)
    if ((mtag == "glm5" && (cand_tag == "glm5.2" || cand_tag == "glm5.3")) ||
        (cand_tag == "glm5" && (mtag == "glm5.2" || mtag == "glm5.3"))) {
        return true;
    }
    if ((mtag == "glm4" && (cand_tag == "glm4.5" || cand_tag == "glm4.7")) ||
        (cand_tag == "glm4" && (mtag == "glm4.5" || mtag == "glm4.7"))) {
        return true;
    }
    return false;
}

static bool projector_arch_compatible(const std::string & proj_type_raw, const std::string & model_arch_raw) {
    if (proj_type_raw.empty() || model_arch_raw.empty()) return true;
    const std::string pt = to_lower_copy(proj_type_raw);
    const std::string ma = to_lower_copy(model_arch_raw);

    if (pt.find("qwen3vl") != std::string::npos || pt.find("qwen25vl") != std::string::npos || pt.find("qwen2vl") != std::string::npos) {
        return ma.rfind("qwen", 0) == 0;
    }
    if (pt.find("pixtral") != std::string::npos) {
        return ma == "nemochonk" || ma.rfind("mistral", 0) == 0 || ma.rfind("pixtral", 0) == 0 || ma == "llama";
    }
    if (pt.find("glm5") != std::string::npos) {
        return ma.rfind("glm5", 0) == 0 || ma == "glm-dsa";
    }
    if (pt.find("glm4") != std::string::npos || pt.find("glm_edge") != std::string::npos) {
        return ma.rfind("glm", 0) == 0 || ma == "chatglm";
    }
    if (pt.find("gemma4") != std::string::npos) {
        return ma == "gemma4";
    }
    if (pt.find("gemma3") != std::string::npos) {
        return ma == "gemma3" || ma == "gemma3n";
    }
    if (pt.find("muse_glimmer") != std::string::npos || pt.find("muse-glimmer") != std::string::npos) {
        return ma == "muse_glimmer" || ma == "muse-glimmer";
    }
    if (pt.find("ling3") != std::string::npos) {
        return ma.rfind("bailing", 0) == 0;
    }
    if (pt.find("mimo") != std::string::npos) {
        return ma.rfind("mimo", 0) == 0;
    }
    if (pt.find("llama4") != std::string::npos) {
        return ma == "llama4";
    }
    if (pt.find("minicpm") != std::string::npos) {
        return ma.rfind("minicpm", 0) == 0 || ma.rfind("qwen", 0) == 0 || ma == "llama";
    }
    // Generic projector types (mlp, mlp_norm, ldp, ldpv2, etc.) rely on projection_dim + generation tag
    return true;
}

static bool is_qwen248k_model(const ValinorModelCaps & m) {
    const std::string a = to_lower_copy(m.arch);
    const std::string pre = to_lower_copy(m.tokenizer_pre);
    if (m.vocab_size > 0 && m.vocab_size != 248320) return false;
    if (pre == "qwen4" || pre == "qwen35") return true;
    return a == "qwen4exp" || a == "qwen4" || a == "qwen35" || a == "qwen35moe";
}

// GGUF tensor type ID helpers for Valinor Native complete 33-quant Active Tier-A matrix (ADR-0008):
// Active Tier-A 33 quants: F16(1), Q4_0(2), Q4_1(3), Q5_0(6), Q5_1(7), Q8_0(8), Q2_K(10), Q3_K(11),
// Q4_K(12), Q5_K(13), Q6_K(14), IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18), IQ1_S(19), IQ4_NL(20), IQ3_S(21),
// IQ2_S(22), IQ4_XS(23), IQ1_M(29), BF16(30), MXFP4(39), NVFP4(40), Q2_0(42), IQ3_K(43), IQ3_KS(44),
// IQ4_K(45), IQ5_K(46), IQ6_K(47), IQ4_KS(48), FP8(49), IQ2_M(50), IQ3_XS(51).
// Explicitly rejected dropped legacy quants (4): F64(28), TQ1_0(34), TQ2_0(35), Q1_0(41).
// Non-weight tensors: F32(0) norms/biases, plus 1D integer metadata tensors I8(24), I16(25), I32(26), I64(27).
static bool is_native_tier_a_weight_quant(uint32_t ttype, uint32_t n_dims) {
    switch (ttype) {
        case 0:  // F32 norms / small dense biases
        case 1:  // F16
        case 2:  // Q4_0
        case 3:  // Q4_1
        case 6:  // Q5_0
        case 7:  // Q5_1
        case 8:  // Q8_0
        case 10: // Q2_K
        case 11: // Q3_K
        case 12: // Q4_K
        case 13: // Q5_K
        case 14: // Q6_K
        case 16: // IQ2_XXS
        case 17: // IQ2_XS
        case 18: // IQ3_XXS
        case 19: // IQ1_S
        case 20: // IQ4_NL
        case 21: // IQ3_S
        case 22: // IQ2_S
        case 23: // IQ4_XS
        case 29: // IQ1_M
        case 30: // BF16
        case 39: // MXFP4
        case 40: // NVFP4
        case 42: // Q2_0
        case 43: // IQ3_K
        case 44: // IQ3_KS
        case 45: // IQ4_K
        case 46: // IQ5_K
        case 47: // IQ6_K
        case 48: // IQ4_KS
        case 49: // FP8
        case 50: // IQ2_M
        case 51: // IQ3_XS
            return true;
        default:
            break;
    }
    if (n_dims <= 1 && (ttype >= 24 && ttype <= 27)) {
        return true; // 1D integer metadata tensors (I8, I16, I32, I64); F64(28) remains rejected
    }
    return false;
}

static std::string gguf_quant_type_label(uint32_t ttype) {
    switch (ttype) {
        case 0:  return "F32";
        case 1:  return "F16";
        case 2:  return "Q4_0";
        case 3:  return "Q4_1";
        case 6:  return "Q5_0";
        case 7:  return "Q5_1";
        case 8:  return "Q8_0";
        case 9:  return "Q8_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 15: return "Q8_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 19: return "IQ1_S";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 24: return "I8";
        case 25: return "I16";
        case 26: return "I32";
        case 27: return "I64";
        case 28: return "F64";
        case 29: return "IQ1_M";
        case 30: return "BF16";
        case 34: return "TQ1_0";
        case 35: return "TQ2_0";
        case 39: return "MXFP4";
        case 40: return "NVFP4";
        case 41: return "Q1_0";
        case 42: return "Q2_0";
        case 43: return "IQ3_K";
        case 44: return "IQ3_KS";
        case 45: return "IQ4_K";
        case 46: return "IQ5_K";
        case 47: return "IQ6_K";
        case 48: return "IQ4_KS";
        case 49: return "FP8";
        case 50: return "IQ2_M";
        case 51: return "IQ3_XS";
        default: return "TYPE_" + std::to_string(ttype);
    }
}

// Weights per tensor type, over all parts of a model
struct QuantTally {
    struct Share { double elements = 0.0, bytes = 0.0; };
    std::map<uint32_t, Share> blocks; // the layers, which decide what a model is called
    std::map<uint32_t, Share> all;    // plus embeddings and output, for the average and the size
};

static bool ends_with_str(const std::string & s, const char * suffix) {
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

// Reads the tensor table that follows the metadata. Sizes come from the offsets, so new tensor types need no table here.
static bool tally_tensors(BinReader & r, uint64_t n_tensors, uint64_t file_size, uint64_t alignment, QuantTally & tally, std::set<std::string> * unsupported, uint32_t * lora_tensor_count = nullptr) {
    struct Item { uint64_t offset; double elements; uint32_t type; bool block; bool counts; };
    std::vector<Item> items;
    if (n_tensors == 0 || n_tensors > 100000ULL) {
        return false;
    }
    items.reserve((size_t) n_tensors);
    for (uint64_t ti = 0; ti < n_tensors; ++ti) {
        std::string name;
        uint32_t n_dims = 0;
        if (!r.read_str(name, 1024) || !r.read_pod(n_dims) || n_dims > 8) {
            return false;
        }
        if (lora_tensor_count && (ends_with_str(name, ".lora_a") || ends_with_str(name, ".lora_b"))) {
            ++(*lora_tensor_count);
        }
        Item it{ 0, 1.0, 0, false, false };
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = 0;
            if (!r.read_pod(dim)) return false;
            it.elements *= (double) dim;
        }
        if (!r.read_pod(it.type) || !r.read_pod(it.offset)) {
            return false;
        }
        if (unsupported && !is_native_tier_a_weight_quant(it.type, n_dims)) {
            unsupported->insert(gguf_quant_type_label(it.type));
        }
        it.block  = name.find("blk.") != std::string::npos;
        it.counts = n_dims >= 2 && name.find("per_layer") == std::string::npos; // lookup tables are not what the size in a name counts
        items.push_back(it);
    }
    if (alignment == 0) alignment = 32;
    const uint64_t data = (r.offset + alignment - 1) / alignment * alignment;
    std::sort(items.begin(), items.end(), [](const Item & a, const Item & b) { return a.offset < b.offset; });
    for (size_t i = 0; i < items.size(); ++i) {
        const uint64_t stop = i + 1 < items.size() ? items[i + 1].offset : (file_size > data ? file_size - data : 0);
        if (!items[i].counts || stop <= items[i].offset) continue;
        const double bytes = (double) (stop - items[i].offset);
        for (auto * m : { &tally.all, items[i].block ? &tally.blocks : nullptr }) {
            if (!m) continue;
            (*m)[items[i].type].elements += items[i].elements;
            (*m)[items[i].type].bytes    += bytes;
        }
    }
    return true;
}

// Another part of a split model: only its tensor table matters
static void tally_part(const fs::path & p, QuantTally & tally) {
    std::error_code ec;
    BinReader r(p);
    char magic[4] = {};
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0, alignment = 32;
    if (!r.ok || !r.read_pod(magic) || std::memcmp(magic, "GGUF", 4) != 0 || !r.read_pod(version) || version < 2 || version > 3 ||
        !r.read_pod(n_tensors) || !r.read_pod(n_kv) || n_kv > 100000ULL) {
        return;
    }
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0, v = 0;
        if (!r.read_str(key, 4096) || !r.read_pod(vtype)) return;
        if (key == "general.alignment" && vtype == 4) {
            if (!r.read_pod(v)) return;
            alignment = v;
        } else if (!r.skip_val(vtype)) {
            return;
        }
    }
    tally_tensors(r, n_tensors, (uint64_t) fs::file_size(p, ec), alignment, tally, nullptr);
}

// general.file_type (llama_ftype) -> the tensor type it stands for, and the size suffix people know it by
static bool declared_quant(uint32_t ftype, uint32_t & ttype, std::string & suffix) {
    static const std::map<uint32_t, std::pair<uint32_t, const char *>> known = {
        { 0, { 0, "" } },   { 1, { 1, "" } },    { 2, { 2, "" } },    { 3, { 3, "" } },    { 7, { 8, "" } },    { 8, { 6, "" } },
        { 9, { 7, "" } },   { 10, { 10, "" } },  { 11, { 11, "" } },  { 12, { 11, "_M" } }, { 13, { 11, "_L" } }, { 14, { 12, "" } },
        { 15, { 12, "_M" } }, { 16, { 13, "" } }, { 17, { 13, "_M" } }, { 18, { 14, "" } }, { 19, { 16, "" } },  { 20, { 17, "" } },
        { 21, { 10, "" } }, { 23, { 18, "" } },  { 24, { 19, "" } },  { 25, { 20, "" } },  { 26, { 21, "" } },  { 28, { 22, "" } },
        { 30, { 23, "" } }, { 31, { 29, "" } },  { 32, { 30, "" } },  { 36, { 34, "" } },  { 37, { 35, "" } },  { 38, { 39, "" } },
        { 39, { 40, "" } }, { 40, { 41, "" } },  { 41, { 42, "" } },
    };
    const auto it = known.find(ftype);
    if (it == known.end()) return false;
    ttype  = it->second.first;
    suffix = it->second.second;
    return true;
}

// "x-00001-of-00003.gguf", 2 -> "x-00002-of-00003.gguf"; empty when the name is not that of a part
static std::string model_part_name(const std::string & name, int no) {
    static const std::regex re(R"((.+[-_.])(\d{4,5})(-of-)(\d{4,5})(\.gguf)$)", std::regex::icase);
    std::smatch m;
    if (!std::regex_match(name, m, re) || no > std::atoi(m[4].str().c_str())) {
        return "";
    }
    std::string digits = std::to_string(no);
    if (digits.size() < m[2].str().size()) digits.insert(0, m[2].str().size() - digits.size(), '0');
    return m[1].str() + digits + m[3].str() + m[4].str() + m[5].str();
}

static std::string one_decimal(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f", v);
    return buf;
}

static void detect_quant(const QuantTally & tally, bool has_ftype, uint32_t ftype, ValinorModelCaps & caps) {
    const auto & use = tally.blocks.empty() ? tally.all : tally.blocks;
    double n = 0.0, bytes = 0.0, all_n = 0.0, all_bytes = 0.0;
    for (const auto & kv : use)       { n += kv.second.elements; bytes += kv.second.bytes; }
    for (const auto & kv : tally.all) { all_n += kv.second.elements; all_bytes += kv.second.bytes; }
    if (n <= 0.0 || all_n <= 0.0) {
        return;
    }
    std::vector<std::pair<double, uint32_t>> top;
    for (const auto & kv : use) top.push_back({ kv.second.elements / n, kv.first });
    std::sort(top.rbegin(), top.rend());

    const double bpw = all_bytes * 8.0 / all_n, block_bpw = bytes * 8.0 / n;
    const uint32_t main_type = top[0].second;
    const auto & main_share  = use.at(main_type);
    const double main_bpw    = main_share.bytes * 8.0 / main_share.elements;

    // The declared type is often wrong for mixes, so it only adds detail to what the tensors show.
    uint32_t said = 0;
    std::string suffix;
    const bool agrees = has_ftype && declared_quant(ftype, said, suffix) && said == main_type;
    if (top[0].first >= 0.70) {
        caps.quant_label = gguf_quant_type_label(main_type) + (agrees ? suffix : "");
    } else if (agrees && std::abs(block_bpw - main_bpw) <= 0.15 * main_bpw) {
        caps.quant_label = gguf_quant_type_label(main_type) + (suffix.empty() ? " mix" : suffix);
    } else {
        caps.quant_label = one_decimal(bpw) + " bpw";
    }
    for (size_t i = 0; i < top.size() && i < 3; ++i) {
        const int pct = (int) std::lround(top[i].first * 100.0);
        if (pct > 0) caps.quant_detail += gguf_quant_type_label(top[i].second) + " " + std::to_string(pct) + "%, ";
    }
    caps.quant_detail += one_decimal(bpw) + " bits per weight";
}

// Splits a metadata name into words, without tensor type names: those describe the file it was converted from as often as this one.
static std::vector<std::string> name_words(std::string s) {
    static const std::regex quant(R"((?:[IT]?Q\d+(?:_[A-Z0-9]+)*|BF16|F16|F32|(?:NV|MX)?FP\d+|INT\d+|\d+(?:\.\d+)?bpw|GGUF|GPTQ|AWQ))", std::regex::icase);
    static const std::set<std::string> junk = { "n/a", "na", "none", "null", "unknown", "untitled", "model", "hf", "weights", "output", "merged", "checkpoint" };
    static const std::regex hash(R"([0-9a-f]{12,})", std::regex::icase);
    if (junk.count(to_lower_copy(s))) return {};
    const size_t slash = s.find_last_of("/\\");
    if (slash != std::string::npos) s = s.substr(slash + 1);

    std::vector<std::string> words;
    std::string cur;
    const auto flush = [&]() {
        if (!cur.empty() && !std::regex_match(cur, quant)) {
            std::replace(cur.begin(), cur.end(), '_', ' ');
            words.push_back(cur);
        }
        cur.clear();
    };
    for (const char ch : s) {
        if (std::isspace((unsigned char) ch) || ch == '-' || ch == '(' || ch == ')' || ch == '[' || ch == ']' || ch == ',') flush();
        else cur += ch;
    }
    flush();
    if (words.size() == 1 && (std::regex_match(words[0], hash) || junk.count(to_lower_copy(words[0])))) return {};
    return words;
}

static bool is_size_word(const std::string & w)   { static const std::regex re(R"(\d+(?:\.\d+)?[BMT])", std::regex::icase); return std::regex_match(w, re); }
static bool is_active_word(const std::string & w) { static const std::regex re(R"(A\d+(?:\.\d+)?B)", std::regex::icase); return std::regex_match(w, re); }

// "30B" "A3B" -> "30B-A3B", everything else separated by spaces
static std::string join_words(const std::vector<std::string> & words) {
    std::string out;
    for (size_t i = 0; i < words.size(); ++i) {
        if (i) out += is_active_word(words[i]) && is_size_word(words[i - 1]) ? "-" : " ";
        out += words[i];
    }
    return out;
}

static std::string detect_type_name(const std::string & basename, const std::string & size_label, const std::string & finetune,
                                    const std::string & name, const std::string & arch, const std::string & family, double elements) {
    const auto size_of = [](const std::vector<std::string> & words) {
        std::vector<std::string> out;
        for (size_t i = 0; i < words.size() && out.empty(); ++i) {
            if (!is_size_word(words[i])) continue;
            out.push_back(words[i]);
            if (i + 1 < words.size() && is_active_word(words[i + 1])) out.push_back(words[i + 1]);
        }
        return out;
    };
    const std::vector<std::string> full = name_words(name);
    std::vector<std::string> words = name_words(basename);
    if (words.empty() && !full.empty()) {
        return join_words(full);
    }
    std::vector<std::string> tail;
    if (words.empty()) {
        if (arch.empty()) return "";
        words = name_words(family);
    } else {
        tail = name_words(finetune);
    }
    if (size_of(words).empty()) {
        std::vector<std::string> size = size_of(full);
        if (size.empty() && !size_label.empty()) {
            // "28B", "95B-A7B" and "Mini" say how big it is; "128x2.4B" counts experts
            const std::vector<std::string> label = name_words(size_label);
            if (!label.empty() && (is_size_word(label[0]) || std::all_of(label[0].begin(), label[0].end(), [](unsigned char c) { return std::isalpha(c) != 0; }))) size = label;
        }
        if (size.empty() && elements >= 1e6) {
            const double b = elements / 1e9;
            size.push_back(b >= 9.95 ? std::to_string(std::lround(b)) + "B" : b >= 1.0 ? one_decimal(b) + "B" : std::to_string(std::lround(elements / 1e6)) + "M");
        }
        words.insert(words.end(), size.begin(), size.end());
    }
    words.insert(words.end(), tail.begin(), tail.end());
    return join_words(words);
}

} // namespace

ValinorModelCaps valinor_inspect_gguf_file(const std::string & path) {
    ValinorModelCaps caps;
    std::error_code ec;
    fs::path p = fs::u8path(path);
    if (!fs::is_regular_file(p, ec)) {
        return caps;
    }

    const std::string fname = p.filename().u8string();
    const std::string fname_low = to_lower_copy(fname);

    if (is_draft_vocab_file(p)) {
        caps.probed       = true;
        caps.kind         = "vocab";
        caps.family_label = "Draft Vocab";
        caps.model_name   = fname;
        std::ifstream vf(p, std::ios::binary);
        if (vf.is_open()) {
            vf.seekg(0, std::ios::end);
            std::streamoff sz = vf.tellg();
            if (sz >= 4 && sz <= 32 * 1024 * 1024) {
                size_t cnt = (size_t) (sz / 4);
                vf.seekg(0);
                std::vector<int32_t> tids(cnt);
                vf.read((char *) tids.data(), (std::streamsize) (cnt * sizeof(int32_t)));
                if (vf.good() || vf.gcount() == (std::streamsize) (cnt * sizeof(int32_t))) {
                    int32_t mx = 0;
                    for (int32_t id : tids) {
                        if (id > mx) mx = id;
                    }
                    caps.vocab_entry_count  = (uint32_t) cnt;
                    caps.vocab_max_token_id = mx > 0 ? (uint32_t) mx : 0;
                }
            }
        }
        return caps;
    }

    BinReader r(p);
    if (!r.ok) {
        return caps;
    }

    char magic[4] = {};
    if (!r.read_pod(magic) || std::memcmp(magic, "GGUF", 4) != 0) {
        return caps;
    }
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!r.read_pod(version) || version < 2 || version > 3) {
        return caps;
    }
    if (!r.read_pod(n_tensors) || !r.read_pod(n_kv) || n_kv > 100000ULL) {
        return caps;
    }
    caps.tensor_count = (uint32_t) std::min<uint64_t>(n_tensors, 0xFFFFFFFFULL);

    std::string chat_tmpl;
    bool has_clip_vision = false;
    uint32_t nextn_predict_layers = 0;
    uint32_t vision_blocks = 0;
    std::string basename, size_label, finetune;
    uint32_t alignment = 32, ftype = 0;
    bool has_ftype = false;

    for (uint64_t i = 0; i < n_kv && r.ok; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!r.read_str(key, 4096) || !r.read_pod(vtype)) {
            break;
        }

        if (key == "general.architecture" && vtype == 8) {
            r.read_str(caps.arch, 256);
        } else if (key == "general.type" && vtype == 8) {
            r.read_str(caps.general_type, 128);
        } else if (key == "adapter.type" && vtype == 8) {
            r.read_str(caps.adapter_type, 128);
        } else if (key == "adapter.lora.alpha" && (vtype == 6 || vtype == 12 || vtype == 4 || vtype == 5)) {
            if (vtype == 6) {
                float v = 0.0f;
                if (r.read_pod(v) && std::isfinite(v)) { caps.lora_alpha = v; caps.has_lora_alpha = true; }
            } else if (vtype == 12) {
                double v = 0.0;
                if (r.read_pod(v) && std::isfinite(v)) { caps.lora_alpha = (float) v; caps.has_lora_alpha = true; }
            } else if (vtype == 4) {
                uint32_t v = 0;
                if (r.read_pod(v)) { caps.lora_alpha = (float) v; caps.has_lora_alpha = true; }
            } else {
                int32_t v = 0;
                if (r.read_pod(v)) { caps.lora_alpha = (float) v; caps.has_lora_alpha = true; }
            }
        } else if (key == "general.name" && vtype == 8) {
            r.read_str(caps.model_name, 512);
        } else if (key == "general.basename" && vtype == 8) {
            r.read_str(basename, 512);
        } else if (key == "general.size_label" && vtype == 8) {
            r.read_str(size_label, 512);
        } else if (key == "general.finetune" && vtype == 8) {
            r.read_str(finetune, 512);
        } else if (key == "general.file_type" && vtype == 4) {
            has_ftype = r.read_pod(ftype);
        } else if (key == "general.alignment" && vtype == 4) {
            r.read_pod(alignment);
        } else if (key == "tokenizer.chat_template" && vtype == 8) {
            r.read_str(chat_tmpl, 512 * 1024);
        } else if (key == "tokenizer.ggml.model" && vtype == 8) {
            r.read_str(caps.tokenizer_model, 128);
        } else if (key == "tokenizer.ggml.pre" && vtype == 8) {
            r.read_str(caps.tokenizer_pre, 128);
        } else if (key == "tokenizer.ggml.eos_token_id" && (vtype == 4 || vtype == 5 || vtype == 2)) {
            if (vtype == 2) { uint16_t v = 0; if (r.read_pod(v)) { caps.eos_token_id = v; caps.has_eos_token_id = true; } }
            else            { uint32_t v = 0; if (r.read_pod(v)) { caps.eos_token_id = v; caps.has_eos_token_id = true; } }
        } else if (key == "tokenizer.ggml.tokens" && vtype == 9) {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (r.read_pod(etype) && r.read_pod(count) && count <= 50000000ULL) {
                caps.vocab_size = (uint32_t) count;
                for (uint64_t j = 0; j < count; ++j) {
                    if (!r.skip_val(etype)) break;
                }
            }
        } else if (key == "clip.projector_type" && vtype == 8) {
            r.read_str(caps.projector_type, 128);
        } else if (key == "clip.vision.projection_dim" && (vtype == 4 || vtype == 5 || vtype == 2)) {
            if (vtype == 2) { uint16_t v = 0; if (r.read_pod(v)) caps.vision_proj_dim = v; }
            else            { uint32_t v = 0; if (r.read_pod(v)) caps.vision_proj_dim = v; }
        } else if ((key == "dflash.target_layers" || key == "dspine2.target_layers") && vtype == 9) {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (r.read_pod(etype) && r.read_pod(count) && count <= 1024ULL) {
                for (uint64_t j = 0; j < count; ++j) {
                    if (etype == 4 || etype == 5) {
                        uint32_t v = 0;
                        if (!r.read_pod(v)) break;
                        if (j < 64) caps.target_layers.push_back(v);
                    } else if (etype == 2 || etype == 3) {
                        uint16_t v = 0;
                        if (!r.read_pod(v)) break;
                        if (j < 64) caps.target_layers.push_back(v);
                    } else {
                        if (!r.skip_val(etype)) break;
                    }
                }
            }
        } else if ((key == "dflash.causal" || key == "dflash.attention.causal") && vtype == 7) {
            uint8_t b = 0;
            if (r.read_pod(b)) caps.dflash_causal = (b != 0);
        } else if (key == "clip.has_vision_encoder" && vtype == 7) {
            uint8_t b = 0;
            if (r.read_pod(b)) has_clip_vision = (b != 0);
        } else if (key.size() > 21 && key.substr(key.size() - 21) == ".nextn_predict_layers" && (vtype == 4 || vtype == 5 || vtype == 2)) {
            if (vtype == 2) { uint16_t v = 0; if (r.read_pod(v)) nextn_predict_layers = v; }
            else            { uint32_t v = 0; if (r.read_pod(v)) nextn_predict_layers = v; }
        } else if ((key.find(".vision.block_count") != std::string::npos || key == "vision.block_count") && (vtype == 4 || vtype == 5 || vtype == 2)) {
            if (vtype == 2) { uint16_t v = 0; if (r.read_pod(v)) vision_blocks = v; }
            else            { uint32_t v = 0; if (r.read_pod(v)) vision_blocks = v; }
        } else if (key.size() > 17 && key.substr(key.size() - 17) == ".embedding_length" &&
                   key.find(".vision.") == std::string::npos && key.find(".audio.") == std::string::npos &&
                   (vtype == 4 || vtype == 5 || vtype == 2)) {
            if (vtype == 2) { uint16_t v = 0; if (r.read_pod(v)) caps.embedding_length = v; }
            else            { uint32_t v = 0; if (r.read_pod(v)) caps.embedding_length = v; }
        } else if (key.size() > 11 && key.substr(key.size() - 11) == ".vocab_size" && (vtype == 4 || vtype == 5)) {
            uint32_t v = 0;
            if (r.read_pod(v) && caps.vocab_size == 0) caps.vocab_size = v;
        } else if (key == "split.no" && (vtype == 2 || vtype == 4)) {
            if (vtype == 2) { uint16_t v = 0; if (r.read_pod(v)) caps.split_no = v; }
            else            { uint32_t v = 0; if (r.read_pod(v)) caps.split_no = v; }
        } else if (key == "split.count" && (vtype == 2 || vtype == 4)) {
            if (vtype == 2) { uint16_t v = 0; if (r.read_pod(v)) caps.split_count = v; }
            else            { uint32_t v = 0; if (r.read_pod(v)) caps.split_count = v; }
        } else if (key.size() > 12 && key.substr(key.size() - 12) == ".block_count" && vtype == 4) {
            r.read_pod(caps.block_count);
        } else if (key.size() > 13 && key.substr(key.size() - 13) == ".expert_count" && vtype == 4) {
            r.read_pod(caps.expert_count);
        } else if (key.size() > 15 && key.substr(key.size() - 15) == ".context_length" && vtype == 4) {
            r.read_pod(caps.context_length);
        } else if (key.find("per_layer") != std::string::npos || key.find("ple_") != std::string::npos) {
            caps.has_ple_hint = true;
            r.skip_val(vtype);
        } else {
            r.skip_val(vtype);
        }
    }

    caps.nextn_predict_layers = nextn_predict_layers;

    // Inspect GGUF tensor info table right after KV section (< 0.2 ms) to verify
    // Valinor Native complete 33-quant Active Tier-A eligibility (ADR-0008).
    QuantTally tally;
    if (r.ok) {
        std::set<std::string> unsupported_set;
        if (tally_tensors(r, n_tensors, (uint64_t) fs::file_size(p, ec), alignment, tally, &unsupported_set, &caps.lora_tensor_count)) {
            caps.tensor_quants_checked = true;
            caps.native_unsupported_quants.assign(unsupported_set.begin(), unsupported_set.end());
            caps.native_m1_quants_ok = caps.native_unsupported_quants.empty();
            for (uint32_t i = 2; i <= std::min<uint32_t>(caps.split_count, 1000) && caps.split_no == 0; ++i) {
                const std::string part = model_part_name(fname, (int) i);
                if (!part.empty()) tally_part(p.parent_path() / fs::u8path(part), tally);
            }
            detect_quant(tally, has_ftype, ftype, caps);
        }
    }

    const std::string arch_low     = to_lower_copy(caps.arch);
    const std::string gen_type_low = to_lower_copy(caps.general_type);
    const std::string adp_type_low = to_lower_copy(caps.adapter_type);
    const bool has_lora_tensors    = (caps.lora_tensor_count > 0);
    const bool fname_hints_lora    = (fname_low.find("lora") != std::string::npos);
    const bool arch_hints_lora     = (arch_low.find("lora") != std::string::npos);
    const bool is_lora =
        (gen_type_low == "adapter" && (adp_type_low == "lora" || caps.has_lora_alpha || has_lora_tensors)) ||
        (adp_type_low == "lora" && gen_type_low != "model") ||
        (has_lora_tensors && (arch_hints_lora || fname_hints_lora || caps.has_lora_alpha));

    // Skip standalone tokenizer-only GGUF stubs (e.g. *-vocab.gguf with 1 dummy layer)
    if (!is_lora &&
        (fname_low.find("-vocab.gguf") != std::string::npos ||
         fname_low.find("_vocab.gguf") != std::string::npos ||
         (caps.block_count <= 1 && contains_ci(caps.model_name, "vocabulary")))) {
        return caps;
    }

    caps.probed = true;

    if (is_lora) {
        caps.kind = "lora";
    } else if (arch_low == "clip" || (has_clip_vision && caps.block_count == 0) || fname_low.find("mmproj") != std::string::npos) {
        caps.kind = "mmproj";
    } else if (arch_low == "dflash" || arch_low == "dspine2" ||
               fname_low.find("dflash") != std::string::npos ||
               fname_low.find("dspine") != std::string::npos ||
               fname_low.rfind("mtp-", 0) == 0 ||
               fname_low.rfind("mtp_", 0) == 0 ||
               fname_low.find("-mtp") != std::string::npos ||
               fname_low.find("_mtp") != std::string::npos ||
               fname_low.find("-draft") != std::string::npos ||
               fname_low.find("_draft") != std::string::npos) {
        caps.kind = "drafter";
    } else {
        caps.kind = "model";
        const bool arch_supports_mtp =
            (arch_low == "bailingmoe3" || arch_low == "cohere2moe" ||
             arch_low == "deepseek2"   || arch_low == "deepseek32" || arch_low == "deepseek4" ||
             arch_low == "glm4moe"     || arch_low == "glm-dsa"    || arch_low == "glm5-next" ||
             arch_low == "hy_v3"       || arch_low == "mimo2"      || arch_low == "nemochonk" ||
             arch_low == "nemotron_h_moe" || arch_low == "qwen35"  || arch_low == "qwen35moe" ||
             arch_low == "qwen3next"   || arch_low == "qwen4exp"   || arch_low == "step35");
        if (nextn_predict_layers > 0 && arch_supports_mtp) {
            caps.has_builtin_drafter   = true;
            caps.builtin_drafter_label = "Built-in MTP (" + std::to_string(nextn_predict_layers) + "L)";
        }
        if (has_clip_vision || vision_blocks > 0) {
            caps.has_builtin_vision   = true;
            caps.builtin_vision_label = "Built-in Vision";
        }
    }

    const std::string stored_name = caps.model_name;
    if (caps.model_name.empty()) {
        caps.model_name = fname;
    }
    if (arch_low == "qwen4exp" || fname_low.find("qwen3.8") != std::string::npos || fname_low.find("flash-next") != std::string::npos) {
        caps.has_ple_hint = true;
    }

    caps.family_label = classify_family_label(caps.arch, caps.model_name, caps.dflash_causal, caps.kind);
    double elements = 0.0;
    for (const auto & kv : tally.all) elements += kv.second.elements;
    caps.type_name = detect_type_name(basename, size_label, finetune, stored_name, caps.arch, caps.family_label, elements);
    detect_reasoning_capabilities(caps, chat_tmpl);
    return caps;
}

std::string valinor_missing_model_part(const std::string & path) {
    const fs::path p = fs::u8path(path);
    std::error_code ec;
    if (!fs::is_regular_file(p, ec)) {
        return p.filename().u8string();
    }
    const std::string name = p.filename().u8string();
    for (int i = 1; i <= 1000; ++i) {
        const std::string part = model_part_name(name, i);
        if (part.empty()) break;
        if (!fs::is_regular_file(p.parent_path() / fs::u8path(part), ec)) {
            return part;
        }
    }
    return "";
}

std::vector<std::string> valinor_default_scan_dirs() {
    std::vector<fs::path> candidates;
    std::error_code ec;

#if defined(_WIN32)
    if (const char * up = std::getenv("USERPROFILE"); up && up[0]) {
        fs::path home = fs::u8path(up);
        candidates.push_back(home / "models");
        candidates.push_back(home / "Models");
        candidates.push_back(home / "Downloads");
        candidates.push_back(home / ".lmstudio" / "models");
        candidates.push_back(home / ".cache" / "llama.cpp");
        candidates.push_back(home / ".cache" / "huggingface" / "hub");
    }
    if (const char * la = std::getenv("LOCALAPPDATA"); la && la[0]) {
        candidates.push_back(fs::u8path(la) / "Valinor" / "models");
    }
    for (const char * drv : { "C:\\models", "D:\\models", "E:\\models", "C:\\LLM", "D:\\LLM" }) {
        candidates.push_back(fs::path(drv));
    }
#else
    if (const char * home_env = std::getenv("HOME"); home_env && home_env[0]) {
        fs::path home(home_env);
        candidates.push_back(home / ".local" / "share" / "valinor" / "models");
        candidates.push_back(home / "models");
        candidates.push_back(home / "Models");
        candidates.push_back(home / ".cache" / "llama.cpp");
        candidates.push_back(home / ".lmstudio" / "models");
        candidates.push_back(home / ".cache" / "huggingface" / "hub");
    }
    candidates.push_back(fs::path("/models"));
    candidates.push_back(fs::path("/backup-models"));
#endif

    std::vector<std::string> out;
    std::set<std::string> seen;
    for (const auto & p : candidates) {
        if (fs::is_directory(p, ec)) {
            fs::path canon = fs::weakly_canonical(p, ec);
            std::string s = canon.empty() ? p.u8string() : canon.u8string();
            std::string key = to_lower_copy(s);
            if (seen.insert(key).second) {
                out.push_back(s);
            }
        }
    }
    return out;
}

std::vector<ValinorLocalFileEntry> valinor_scan_local_models(
    const std::vector<std::string> & scan_dirs,
    const std::string & exe_dir) {

    std::vector<fs::path> dirs;
    std::set<std::string> seen_dirs;
    std::error_code ec;

    auto add_dir = [&](const fs::path & p) {
        if (p.empty() || !fs::is_directory(p, ec)) return;
        fs::path c = fs::weakly_canonical(p, ec);
        std::string s = c.empty() ? p.u8string() : c.u8string();
        if (seen_dirs.insert(to_lower_copy(s)).second) {
            dirs.push_back(c.empty() ? p : c);
        }
    };

    for (const auto & d : scan_dirs) {
        add_dir(fs::u8path(d));
    }

    // Also inspect bundled draft-vocab folders near executable
    if (!exe_dir.empty()) {
        fs::path p = fs::u8path(exe_dir);
        for (int depth = 0; depth < 4 && !p.empty(); ++depth) {
            add_dir(p / "data" / "draft-vocab");
            add_dir(p / "draft-vocab");
            p = p.parent_path();
        }
    }

    struct ShardGroup {
        std::string first_path;
        std::string base_name;
        std::string folder;
        uint64_t    total_bytes = 0;
        int         count       = 0;
        int         declared_total = 1;
        int         min_index   = 999999;
    };

    std::map<std::string, ShardGroup> shard_groups;
    std::vector<ValinorLocalFileEntry> results;
    std::set<std::string> seen_paths;

    for (const auto & root : dirs) {
        std::error_code it_ec;
        fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, it_ec);
        fs::recursive_directory_iterator end;
        for (; !it_ec && it != end; it.increment(it_ec)) {
            if (it.depth() > 4) {
                it.disable_recursion_pending();
                continue;
            }
            if (!it->is_regular_file(ec)) {
                continue;
            }
            const fs::path & fp = it->path();
            const std::string ext = to_lower_copy(fp.extension().u8string());
            if (ext != ".gguf" && ext != ".bin") {
                continue;
            }
            const std::string fname = fp.filename().u8string();
            if (ext == ".bin" && !is_draft_vocab_file(fp)) {
                continue;
            }

            std::string full_str = fp.u8string();
            if (!seen_paths.insert(to_lower_copy(full_str)).second) {
                continue;
            }

            uint64_t fsz = (uint64_t) fs::file_size(fp, ec);
            if (ext == ".gguf" && fsz < 64) {
                continue; // skip empty/corrupt placeholder files
            }

            if (ext == ".gguf" && fsz >= 1024 * 1024) {
                ShardMatch sm = parse_shard_suffix(fname);
                if (sm.is_shard && sm.total > 1) {
                    std::string group_key = to_lower_copy((fp.parent_path() / sm.base_key).u8string());
                    auto & g = shard_groups[group_key];
                    g.total_bytes += fsz;
                    g.count       += 1;
                    g.declared_total = std::max(g.declared_total, sm.total);
                    g.base_name   = sm.base_key;
                    g.folder      = fp.parent_path().filename().u8string();
                    if (sm.index < g.min_index) {
                        g.min_index  = sm.index;
                        g.first_path = full_str;
                    }
                    continue;
                }
            }

            ValinorLocalFileEntry entry;
            entry.path         = full_str;
            entry.display_name = fp.stem().u8string();
            entry.folder       = fp.parent_path().filename().u8string();
            entry.total_bytes  = fsz;
            entry.shard_count  = 1;
            entry.caps         = valinor_inspect_gguf_file(full_str);
            entry.kind         = entry.caps.kind.empty() ? (ext == ".bin" ? "vocab" : "model") : entry.caps.kind;
            // Small (< 1 MiB) GGUF files are only accepted when verified as LoRA adapters
            if (ext == ".gguf" && fsz < 1024 * 1024 && entry.kind != "lora") {
                continue;
            }
            if (entry.caps.probed) {
                results.push_back(std::move(entry));
            }
        }
    }

    for (auto & [k, g] : shard_groups) {
        if (g.first_path.empty()) continue;
        ValinorLocalFileEntry entry;
        entry.path         = g.first_path;
        entry.display_name = g.base_name;
        entry.folder       = g.folder;
        entry.total_bytes  = g.total_bytes;
        entry.shard_count  = std::max(g.count, g.declared_total);
        entry.caps         = valinor_inspect_gguf_file(g.first_path);
        entry.kind         = entry.caps.kind.empty() ? "model" : entry.caps.kind;
        if (entry.caps.probed) {
            results.push_back(std::move(entry));
        }
    }

    std::sort(results.begin(), results.end(), [](const ValinorLocalFileEntry & a, const ValinorLocalFileEntry & b) {
        if (a.kind != b.kind) return a.kind < b.kind;
        return to_lower_copy(a.display_name) < to_lower_copy(b.display_name);
    });
    return results;
}

bool valinor_is_drafter_compatible(
    const ValinorModelCaps & model,
    const std::string & model_path,
    const ValinorModelCaps & drafter,
    const std::string & drafter_path) {

    if (!model.probed || model_path.empty() || !drafter.probed) {
        return false;
    }
    const std::string ma = to_lower_copy(model.arch);
    const std::string da = to_lower_copy(drafter.arch);
    const uint32_t m_trunk = (model.block_count > model.nextn_predict_layers)
        ? (model.block_count - model.nextn_predict_layers) : model.block_count;
    const uint32_t d_trunk = (drafter.block_count > drafter.nextn_predict_layers)
        ? (drafter.block_count - drafter.nextn_predict_layers) : drafter.block_count;

    const std::string m_tag = extract_gen_tag(model.model_name + " " + model_path);
    const std::string d_tag = extract_gen_tag(drafter.model_name + " " + drafter_path);

    // 1. DFlash / DSpine / DSpine2 drafters: require exact hidden dim, compatible target_layers, and matching tokenizer
    if (da == "dflash" || da == "dspine2") {
        if (model.embedding_length == 0 || drafter.embedding_length == 0 ||
            model.embedding_length != drafter.embedding_length) {
            return false;
        }
        if (!drafter.target_layers.empty() && m_trunk > 0) {
            uint32_t max_tl = 0;
            for (uint32_t tl : drafter.target_layers) {
                if (tl > max_tl) max_tl = tl;
            }
            if (max_tl > m_trunk) return false;
            // Drafters tap deep layers near the top of the trunk (within ~8 layers of trunk depth)
            if (m_trunk > max_tl + 10) return false;
        }
        if (drafter.vocab_size > 0 && model.vocab_size > 0 && drafter.vocab_size != model.vocab_size) {
            return false;
        }
        if (drafter.has_eos_token_id && model.has_eos_token_id && drafter.eos_token_id != model.eos_token_id) {
            return false;
        }
        if (!gen_tags_compatible(m_tag, ma, d_tag)) {
            return false;
        }
        return true;
    }

    // 2. External MTP drafter (e.g. mtp-Qwen4-35B-A3B, mtp-NemoChonk-Nano, mtp-Qwen3.8-Flash-Next)
    if (drafter.nextn_predict_layers > 0) {
        if (da != ma) return false;
        if (model.embedding_length > 0 && drafter.embedding_length > 0 &&
            model.embedding_length != drafter.embedding_length) {
            return false;
        }
        if (m_trunk > 0 && d_trunk > 0 && m_trunk != d_trunk) {
            return false;
        }
        if (drafter.vocab_size > 0 && model.vocab_size > 0 && drafter.vocab_size != model.vocab_size) {
            return false;
        }
        if (drafter.has_eos_token_id && model.has_eos_token_id && drafter.eos_token_id != model.eos_token_id) {
            return false;
        }
        if (!gen_tags_compatible(m_tag, ma, d_tag)) {
            return false;
        }
        return true;
    }

    // 3. Generic standalone small draft model: must share the exact tokenizer/vocab
    if (drafter.vocab_size == 0 || model.vocab_size == 0 || drafter.vocab_size != model.vocab_size) {
        return false;
    }
    if (drafter.has_eos_token_id && model.has_eos_token_id && drafter.eos_token_id != model.eos_token_id) {
        return false;
    }
    if (!drafter.tokenizer_model.empty() && !model.tokenizer_model.empty() &&
        to_lower_copy(drafter.tokenizer_model) != to_lower_copy(model.tokenizer_model)) {
        return false;
    }
    if (!gen_tags_compatible(m_tag, ma, d_tag)) {
        return false;
    }
    return true;
}

bool valinor_is_mmproj_compatible(
    const ValinorModelCaps & model,
    const std::string & model_path,
    const ValinorModelCaps & mmproj,
    const std::string & mmproj_path) {

    if (!model.probed || model_path.empty() || !mmproj.probed) {
        return false;
    }
    // Hard engine requirement (mtmd.cpp: n_embd_text == clip_n_mmproj_embd)
    if (model.embedding_length == 0 || mmproj.vision_proj_dim == 0 ||
        model.embedding_length != mmproj.vision_proj_dim) {
        return false;
    }
    const std::string ma = to_lower_copy(model.arch);
    if (!projector_arch_compatible(mmproj.projector_type, ma)) {
        return false;
    }
    const std::string m_tag = extract_gen_tag(model.model_name + " " + model_path);
    const std::string v_tag = extract_gen_tag(mmproj.model_name + " " + mmproj_path);
    if (!gen_tags_compatible(m_tag, ma, v_tag)) {
        return false;
    }
    return true;
}

bool valinor_is_vocab_compatible(
    const ValinorModelCaps & model,
    const std::string & model_path,
    const ValinorModelCaps & vocab,
    const std::string & vocab_path) {

    if (!model.probed || model_path.empty() || !vocab.probed) {
        return false;
    }
    // Hard bounds check: every token ID in the FR-Spec .bin must be < target vocab_size
    if (model.vocab_size > 0 && vocab.vocab_max_token_id >= model.vocab_size) {
        return false;
    }
    const std::string ma = to_lower_copy(model.arch);
    fs::path vp = fs::u8path(vocab_path);
    const std::string parent_low = to_lower_copy(vp.parent_path().filename().u8string());
    const std::string fname_low  = to_lower_copy(vp.filename().u8string());

    // Bundled Valinor/Strata draft-vocab/*.bin lists (en, fr, en-fr, latin, cjk, cyrillic, arabic)
    // are specifically for the 248,320-token Qwen3.5/3.8/4 tokenizer.
    if (parent_low == "draft-vocab" || parent_low == "draft_vocab" || fname_low == "en-fr.bin") {
        return is_qwen248k_model(model);
    }

    // NemoChonk FR-Spec vocabs (nemochonk-en65k*.bin)
    if (fname_low.find("nemochonk") != std::string::npos || parent_low.find("nemochonk") != std::string::npos) {
        return ma == "nemochonk";
    }

    // Check explicit model family tag on custom vocab filenames
    const std::string m_tag = extract_gen_tag(model.model_name + " " + model_path);
    const std::string v_tag = extract_gen_tag(vocab_path);
    if (!gen_tags_compatible(m_tag, ma, v_tag)) {
        return false;
    }

    // If no explicit tag, require same directory tree as model so unrelated generic .bin files don't leak across models
    std::error_code ec;
    fs::path mp = fs::u8path(model_path).parent_path();
    fs::path vdir = vp.parent_path();
    if (v_tag.empty() && !mp.empty() && !vdir.empty()) {
        std::string mp_s = to_lower_copy(mp.u8string());
        std::string vd_s = to_lower_copy(vdir.u8string());
        if (mp_s != vd_s && mp_s.find(vd_s) == std::string::npos && vd_s.find(mp_s) == std::string::npos) {
            return false;
        }
    }
    return true;
}

std::string valinor_sanitize_lora_id(const std::string & raw) {
    std::string out;
    out.reserve(raw.size());
    bool prev_dash = false;
    for (unsigned char c : raw) {
        if (std::isalnum(c)) {
            out.push_back((char) std::tolower(c));
            prev_dash = false;
        } else if (c == '_' || c == '-') {
            if (!out.empty() && !(c == '-' && prev_dash)) {
                out.push_back((char) c);
                prev_dash = (c == '-');
            }
        } else {
            if (!out.empty() && !prev_dash) {
                out.push_back('-');
                prev_dash = true;
            }
        }
        if (out.size() >= 64) {
            break;
        }
    }
    while (!out.empty() && (out.back() == '-' || out.back() == '_')) {
        out.pop_back();
    }
    if (out.empty()) {
        return "lora";
    }
    return out;
}

ScannedLora valinor_extract_scanned_lora(const ValinorLocalFileEntry & entry) {
    ScannedLora sl;
    const fs::path p = fs::u8path(entry.path);
    const std::string fname = p.filename().u8string();
    const std::string stem  = !entry.display_name.empty() ? entry.display_name : p.stem().u8string();
    sl.path              = entry.path;
    sl.filename          = fname;
    sl.id                = valinor_sanitize_lora_id(stem);
    sl.name              = (!entry.caps.model_name.empty() && entry.caps.model_name != fname) ? entry.caps.model_name : stem;
    sl.arch              = entry.caps.arch;
    sl.size_bytes        = entry.total_bytes;
    sl.alpha             = entry.caps.lora_alpha;
    sl.has_alpha         = entry.caps.has_lora_alpha;
    sl.tensor_count      = entry.caps.tensor_count;
    sl.lora_tensor_count = entry.caps.lora_tensor_count;
    return sl;
}

bool valinor_is_lora_compatible(
    const ValinorModelCaps & model,
    const std::string & model_path,
    const ValinorModelCaps & lora,
    const std::string & /*lora_path*/) {
    if (!lora.probed) {
        return false;
    }
    if (!model.probed || model_path.empty()) {
        return true;
    }
    auto canon = [](const std::string & s) {
        std::string a = to_lower_copy(s);
        if (a == "muse_glimmer") return std::string("muse-glimmer");
        return a;
    };
    const std::string ma = canon(model.arch);
    const std::string la = canon(lora.arch);
    if (ma.empty() || la.empty()) {
        return true;
    }
    return ma == la;
}
