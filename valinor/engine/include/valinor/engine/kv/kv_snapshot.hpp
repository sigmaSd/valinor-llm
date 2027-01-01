#pragma once

#include "valinor/core/result.hpp"
#include "valinor/core/sha256.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace valinor::engine::kv {

inline constexpr std::string_view kValkvMagic                  = "VALKV001";
inline constexpr uint32_t         kValkvFormatVersion          = 1u;
inline constexpr size_t           kValkvPreambleBytes          = 72u;
inline constexpr uint32_t         kValkvFlagPinned             = 1u;
inline constexpr uint32_t         kValkvFlagHasRecurrentState  = 2u;
inline constexpr uint32_t         kValkvFlagHasLoraFingerprint = 4u;

// ---------------------------------------------------------------------------
// KvCacheFingerprint — Cryptographic Identity of a Model + KV + TP Layout
//   Snapshots are ONLY restored when every single field matches exactly.
// ---------------------------------------------------------------------------
struct KvCacheFingerprint {
    std::string      model_fingerprint;
    std::string      architecture;
    uint32_t         n_layers             = 0u;
    uint32_t         n_head_kv            = 0u;
    uint32_t         head_dim             = 0u;
    uint32_t         block_size           = kernels::kKvBlockSize;
    uint32_t         swa_window           = 0u;
    kernels::KvDtype kv_k_dtype           = kernels::KvDtype::F16;
    kernels::KvDtype kv_v_dtype           = kernels::KvDtype::F16;
    uint32_t         world_size           = 1u;
    std::string      tp_shard_hash;
    uint32_t         cache_format_version = kValkvFormatVersion;
    uint64_t         lora_fingerprint     = 0ull; // 0ull => base model (no active LoRA; 100% legacy .valkv parity)

    [[nodiscard]] bool operator==(const KvCacheFingerprint&) const noexcept = default;
    [[nodiscard]] bool matches_base_layout(const KvCacheFingerprint& other) const noexcept;
    [[nodiscard]] bool is_valid() const noexcept;
    [[nodiscard]] std::string fingerprint_hash() const;
};

// ---------------------------------------------------------------------------
// KvPrefixSnapshot — Block-Aligned (BLOCK_SIZE=16) Per-Rank K+V Blob Snapshot
//   Covers all Full-Attention blocks [0..num_full_blocks) plus the live SWA
//   tail [swa_start_logical_blk .. swa_start_logical_blk + num_swa_blocks).
// ---------------------------------------------------------------------------
struct KvPrefixSnapshot {
    KvCacheFingerprint                fingerprint{};
    std::vector<int32_t>              tokens;
    uint32_t                          swa_start_logical_blk = 0u;
    uint32_t                          num_full_blocks       = 0u;
    uint32_t                          num_swa_blocks        = 0u;
    std::vector<std::vector<uint8_t>> rank_payloads;
    std::vector<std::vector<uint8_t>> rank_recurrent_payloads; // Optional per-rank VALREC01 blobs (hybrid Mamba-2/SSM)

    [[nodiscard]] core::Status validate() const;
    [[nodiscard]] uint64_t     payload_bytes() const noexcept;
    [[nodiscard]] uint64_t     approx_memory_bytes() const noexcept;
    [[nodiscard]] std::string  prefix_key_hex() const;

    [[nodiscard]] static std::string compute_prefix_key_hex(
        const KvCacheFingerprint& fp,
        std::span<const int32_t> tokens);
};

// Parsed .valkv binary header metadata (populated without holding payload in RAM).
struct ValkvHeaderInfo {
    uint32_t              version               = kValkvFormatVersion;
    uint32_t              header_bytes          = 0u;
    uint64_t              payload_bytes         = 0u;
    bool                  pinned                = false;
    int64_t               last_access_unix_s    = 0;
    core::Sha256Digest    sha256_payload{};
    KvCacheFingerprint    fingerprint{};
    std::vector<int32_t>  tokens;
    uint32_t              swa_start_logical_blk = 0u;
    uint32_t              num_full_blocks       = 0u;
    uint32_t              num_swa_blocks        = 0u;
    bool                  has_recurrent_state   = false;
    std::vector<uint64_t> rank_payload_sizes;
    std::vector<uint64_t> rank_recurrent_payload_sizes;
};

// Pure-C++20 Zone 1 .valkv binary serialization & cryptographic validation helpers.
[[nodiscard]] core::Result<std::vector<uint8_t>> serialize_valkv(
    const KvPrefixSnapshot& snap,
    bool pinned,
    int64_t last_access_unix_s);

[[nodiscard]] core::Result<ValkvHeaderInfo> parse_valkv_header(
    std::span<const uint8_t> data,
    uint64_t total_file_bytes);

[[nodiscard]] core::Result<KvPrefixSnapshot> deserialize_valkv(
    std::span<const uint8_t> data,
    const KvCacheFingerprint* expected_fp = nullptr,
    ValkvHeaderInfo* out_header = nullptr);

// Streaming startup verification: checks magic, version, header CRC-32, exact file length,
// full payload SHA-256 (in 64 KiB chunks, O(1) RAM!), and optional expected_fp equality.
[[nodiscard]] core::Result<ValkvHeaderInfo> verify_valkv_file(
    const std::filesystem::path& path,
    const KvCacheFingerprint* expected_fp = nullptr);

// Reads & cryptographically verifies a full .valkv snapshot from disk.
[[nodiscard]] core::Result<KvPrefixSnapshot> read_valkv_file(
    const std::filesystem::path& path,
    const KvCacheFingerprint* expected_fp = nullptr,
    ValkvHeaderInfo* out_header = nullptr);

} // namespace valinor::engine::kv
