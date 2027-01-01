#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct ValinorModelCaps {
    bool                     probed                      = false;
    std::string              arch;                        // e.g. "qwen4exp", "nemochonk", "qwen3moe", "dflash", "clip"
    std::string              model_name;                  // general.name
    std::string              family_label;                // Friendly label, e.g. "Qwen4 MoE", "NemoChonk", "DFlash2", "LoRA Adapter"
    std::string              kind;                        // "model", "drafter", "mmproj", "vocab", "lora"
    std::string              type_name;                   // What the model is, from its own metadata: "Qwen4 35B-A3B", or architecture and size
    std::string              quant_label;                 // Measured on its tensors: "Q4_K_M", "IQ3_S mix", "2.5 bpw"
    std::string              quant_detail;                // "IQ2_XXS 27%, IQ3_S 17%, IQ1_M 16%, 2.5 bits per weight"
    uint32_t                 block_count                 = 0;
    uint32_t                 nextn_predict_layers        = 0;
    uint32_t                 embedding_length            = 0;
    uint32_t                 expert_count                = 0;
    uint32_t                 context_length              = 0;
    uint32_t                 vocab_size                  = 0;
    uint32_t                 eos_token_id                = 0;
    bool                     has_eos_token_id            = false;
    std::string              tokenizer_model;
    std::string              tokenizer_pre;
    uint32_t                 vision_proj_dim             = 0;
    std::string              projector_type;
    std::vector<uint32_t>    target_layers;
    uint32_t                 vocab_entry_count           = 0;
    uint32_t                 vocab_max_token_id          = 0;
    uint32_t                 split_no                    = 0;
    uint32_t                 split_count                 = 1;
    bool                     dflash_causal               = false;
    bool                     has_ple_hint                = false;

    // Built-in model capabilities (drives "Model Default" dropdown options)
    bool                     has_builtin_drafter         = false;
    std::string              builtin_drafter_label;       // e.g. "Built-in MTP"
    bool                     has_builtin_vision          = false;
    std::string              builtin_vision_label;        // e.g. "Built-in Vision"

    // Thinking & reasoning capability detection (drives show/hide in UI)
    bool                     supports_thinking           = false;
    bool                     supports_reasoning_effort   = false;
    bool                     supports_reasoning_preserve = false;
    std::vector<std::string> reasoning_effort_levels;     // e.g. ["low", "medium", "high"] or ["minimal","low","medium","high"]

    // Valinor Native quant eligibility (ADR-0008: all 33 active Tier-A quants)
    bool                     tensor_quants_checked       = false;
    bool                     native_m1_quants_ok         = false;
    std::vector<std::string> native_unsupported_quants;

    // LoRA adapter metadata (populated when kind == "lora")
    std::string              general_type;                // general.type (e.g. "adapter")
    std::string              adapter_type;                // adapter.type (e.g. "lora")
    float                    lora_alpha                  = 0.0f; // adapter.lora.alpha
    bool                     has_lora_alpha              = false;
    uint32_t                 tensor_count                = 0;    // total GGUF tensor count
    uint32_t                 lora_tensor_count           = 0;    // tensors ending in .lora_a / .lora_b
};

struct ScannedLora {
    std::string path;
    std::string filename;
    std::string id;                // Sanitized filename stem (lowercase alnum, '-', '_')
    std::string name;              // general.name or filename stem
    std::string arch;              // general.architecture
    uint64_t    size_bytes   = 0;
    float       alpha        = 0.0f;
    bool        has_alpha    = false;
    uint32_t    tensor_count = 0;
    uint32_t    lora_tensor_count = 0;
};

struct ValinorLocalFileEntry {
    std::string      path;           // Full path to file (shard 1 for split GGUFs)
    std::string      display_name;   // Friendly filename without shard suffix
    std::string      folder;         // Parent directory name
    std::string      kind;           // "model", "drafter", "mmproj", "vocab", "lora"
    uint64_t         total_bytes     = 0;
    int              shard_count     = 1;
    ValinorModelCaps caps;
};

// Sanitize a filename stem or raw label into a safe lowercase LoRA adapter ID ([a-z0-9_-])
std::string valinor_sanitize_lora_id(const std::string & raw);

// Extract LoRA display metadata from a scanned local file entry
ScannedLora valinor_extract_scanned_lora(const ValinorLocalFileEntry & entry);

// Pure C++ GGUF v2/v3 metadata header reader (does NOT require ROCm or llama-common.dll!)
ValinorModelCaps valinor_inspect_gguf_file(const std::string & path);

// Default local directories to scan for GGUFs on this OS
std::vector<std::string> valinor_default_scan_dirs();

// Name of the first file that is missing for this model, drafter or projector: the file itself, or another part of a
// split GGUF ("-00001-of-00002.gguf"). Empty when everything is there. A link whose target is gone counts as missing.
std::string valinor_missing_model_part(const std::string & path);

// Scan directories (depth <= 4) for .gguf models/drafters/mmprojs and draft-vocab .bin files.
// Multi-shard GGUFs are collapsed into a single entry pointing to shard 1 with combined total_bytes.
std::vector<ValinorLocalFileEntry> valinor_scan_local_models(
    const std::vector<std::string> & scan_dirs,
    const std::string & exe_dir = "");

// Compatibility checks against the currently selected main model
bool valinor_is_drafter_compatible(
    const ValinorModelCaps & model,
    const std::string & model_path,
    const ValinorModelCaps & drafter,
    const std::string & drafter_path);

bool valinor_is_mmproj_compatible(
    const ValinorModelCaps & model,
    const std::string & model_path,
    const ValinorModelCaps & mmproj,
    const std::string & mmproj_path);

bool valinor_is_vocab_compatible(
    const ValinorModelCaps & model,
    const std::string & model_path,
    const ValinorModelCaps & vocab,
    const std::string & vocab_path);

bool valinor_is_lora_compatible(
    const ValinorModelCaps & model,
    const std::string & model_path,
    const ValinorModelCaps & lora,
    const std::string & lora_path);
