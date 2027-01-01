#include "valinor/engine/kv/kv_snapshot.hpp"

#include "valinor/core/fault_injector.hpp"
#include "valinor/core/sys_interfaces.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>

namespace valinor::engine::kv {

namespace {

constexpr uint32_t kMaxValkvHeaderBytes = 64u * 1024u * 1024u; // 64 MiB defensive upper bound
constexpr uint32_t kMaxValkvTokens      = 4u * 1024u * 1024u;
constexpr uint32_t kMaxValkvWorldSize   = 64u;
constexpr uint32_t kMaxValkvStringBytes = 4096u;

void append_u8(std::vector<uint8_t>& dst, uint8_t v) {
    dst.push_back(v);
}

void append_u16_le(std::vector<uint8_t>& dst, uint16_t v) {
    dst.push_back(static_cast<uint8_t>(v & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
}

void append_u32_le(std::vector<uint8_t>& dst, uint32_t v) {
    dst.push_back(static_cast<uint8_t>(v & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

void append_u64_le(std::vector<uint8_t>& dst, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        dst.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

void append_str(std::vector<uint8_t>& dst, std::string_view s) {
    append_u32_le(dst, static_cast<uint32_t>(s.size()));
    dst.insert(dst.end(), s.begin(), s.end());
}

void write_u32_le_at(std::vector<uint8_t>& dst, size_t off, uint32_t v) noexcept {
    dst[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
    dst[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    dst[off + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    dst[off + 3u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

struct ByteReader {
    std::span<const uint8_t> buf;
    size_t                   pos = 0u;
    bool                     ok  = true;

    [[nodiscard]] bool take(size_t n) noexcept {
        if (!ok || n > buf.size() - pos) {
            ok = false;
            return false;
        }
        return true;
    }

    void read_u8(uint8_t& out) noexcept {
        if (!take(1u)) return;
        out = buf[pos++];
    }

    void read_u16_le(uint16_t& out) noexcept {
        if (!take(2u)) return;
        out = static_cast<uint16_t>(buf[pos]) |
              (static_cast<uint16_t>(buf[pos + 1u]) << 8u);
        pos += 2u;
    }

    void read_u32_le(uint32_t& out) noexcept {
        if (!take(4u)) return;
        out = static_cast<uint32_t>(buf[pos]) |
              (static_cast<uint32_t>(buf[pos + 1u]) << 8u) |
              (static_cast<uint32_t>(buf[pos + 2u]) << 16u) |
              (static_cast<uint32_t>(buf[pos + 3u]) << 24u);
        pos += 4u;
    }

    void read_u64_le(uint64_t& out) noexcept {
        if (!take(8u)) return;
        uint64_t v = 0u;
        for (int i = 0; i < 8; ++i) {
            v |= static_cast<uint64_t>(buf[pos + static_cast<size_t>(i)]) << (i * 8);
        }
        pos += 8u;
        out = v;
    }

    void read_str(std::string& out, uint32_t max_len = kMaxValkvStringBytes) {
        uint32_t len = 0u;
        read_u32_le(len);
        if (!ok || len > max_len || !take(len)) {
            ok = false;
            return;
        }
        out.assign(reinterpret_cast<const char*>(buf.data() + pos), len);
        pos += len;
    }
};

uint32_t compute_header_crc32(std::span<const uint8_t> hdr) noexcept {
    // CRC-32 covers all header bytes except bytes [28..32) where the CRC itself is stored.
    uint32_t crc = core::crc32_ieee(hdr.subspan(0u, 28u), 0u);
    return core::crc32_ieee(hdr.subspan(32u), crc);
}

} // namespace

// ---------------------------------------------------------------------------
// KvCacheFingerprint
// ---------------------------------------------------------------------------
bool KvCacheFingerprint::matches_base_layout(const KvCacheFingerprint& other) const noexcept {
    return model_fingerprint == other.model_fingerprint &&
           architecture == other.architecture &&
           n_layers == other.n_layers &&
           n_head_kv == other.n_head_kv &&
           head_dim == other.head_dim &&
           block_size == other.block_size &&
           swa_window == other.swa_window &&
           kv_k_dtype == other.kv_k_dtype &&
           kv_v_dtype == other.kv_v_dtype &&
           world_size == other.world_size &&
           tp_shard_hash == other.tp_shard_hash &&
           cache_format_version == other.cache_format_version;
}

bool KvCacheFingerprint::is_valid() const noexcept {
    return !model_fingerprint.empty() &&
           !architecture.empty() &&
           n_layers > 0u &&
           n_head_kv > 0u &&
           head_dim > 0u &&
           (head_dim % kernels::kKvSubBlock) == 0u &&
           block_size == kernels::kKvBlockSize &&
           kernels::is_valid_kv_dtype(kv_k_dtype) &&
           kernels::is_valid_kv_dtype(kv_v_dtype) &&
           world_size >= 1u &&
           world_size <= kMaxValkvWorldSize &&
           cache_format_version == kValkvFormatVersion;
}

std::string KvCacheFingerprint::fingerprint_hash() const {
    core::Sha256 h;
    h.update_u32_le(static_cast<uint32_t>(model_fingerprint.size()));
    h.update(model_fingerprint);
    h.update_u32_le(static_cast<uint32_t>(architecture.size()));
    h.update(architecture);
    h.update_u32_le(n_layers);
    h.update_u32_le(n_head_kv);
    h.update_u32_le(head_dim);
    h.update_u32_le(block_size);
    h.update_u32_le(swa_window);
    h.update_u8(static_cast<uint8_t>(kv_k_dtype));
    h.update_u8(static_cast<uint8_t>(kv_v_dtype));
    h.update_u32_le(world_size);
    h.update_u32_le(static_cast<uint32_t>(tp_shard_hash.size()));
    h.update(tp_shard_hash);
    h.update_u32_le(cache_format_version);
    if (lora_fingerprint != 0ull) {
        h.update_u8(0x4Cu);
        h.update_u64_le(lora_fingerprint);
    }
    return h.hex();
}

// ---------------------------------------------------------------------------
// KvPrefixSnapshot
// ---------------------------------------------------------------------------
core::Status KvPrefixSnapshot::validate() const {
    if (!fingerprint.is_valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "KvPrefixSnapshot: invalid fingerprint");
    }
    if (tokens.empty() || (tokens.size() % fingerprint.block_size) != 0u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "KvPrefixSnapshot: tokens must be non-empty and block-aligned");
    }
    if (tokens.size() > kMaxValkvTokens) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "KvPrefixSnapshot: tokens exceed maximum");
    }
    const uint32_t expected_full_blocks = static_cast<uint32_t>(tokens.size() / fingerprint.block_size);
    if (num_full_blocks != expected_full_blocks) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "KvPrefixSnapshot: num_full_blocks mismatch with token count");
    }
    if (static_cast<uint64_t>(swa_start_logical_blk) + static_cast<uint64_t>(num_swa_blocks) >
        static_cast<uint64_t>(num_full_blocks)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "KvPrefixSnapshot: SWA block range exceeds num_full_blocks");
    }
    if (rank_payloads.size() != fingerprint.world_size) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "KvPrefixSnapshot: rank_payloads size mismatch with world_size");
    }
    if (!rank_recurrent_payloads.empty() && rank_recurrent_payloads.size() != fingerprint.world_size) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "KvPrefixSnapshot: rank_recurrent_payloads size mismatch with world_size");
    }
    return core::Status::Ok();
}

uint64_t KvPrefixSnapshot::payload_bytes() const noexcept {
    uint64_t sum = 0u;
    for (const auto& rp : rank_payloads) {
        sum += static_cast<uint64_t>(rp.size());
    }
    for (const auto& rr : rank_recurrent_payloads) {
        sum += static_cast<uint64_t>(rr.size());
    }
    return sum;
}

uint64_t KvPrefixSnapshot::approx_memory_bytes() const noexcept {
    return payload_bytes() +
           static_cast<uint64_t>(tokens.size()) * sizeof(int32_t) +
           static_cast<uint64_t>(sizeof(KvPrefixSnapshot));
}

std::string KvPrefixSnapshot::compute_prefix_key_hex(
    const KvCacheFingerprint& fp,
    std::span<const int32_t> tokens) {
    core::Sha256 h;
    const std::string fp_hash = fp.fingerprint_hash();
    h.update(fp_hash);
    h.update_u32_le(static_cast<uint32_t>(tokens.size()));
    for (int32_t tok : tokens) {
        h.update_u32_le(static_cast<uint32_t>(tok));
    }
    return h.hex();
}

std::string KvPrefixSnapshot::prefix_key_hex() const {
    return compute_prefix_key_hex(fingerprint, tokens);
}

// ---------------------------------------------------------------------------
// Cryptographic Binary .valkv Codec
// ---------------------------------------------------------------------------
core::Result<std::vector<uint8_t>> serialize_valkv(
    const KvPrefixSnapshot& snap,
    bool pinned,
    int64_t last_access_unix_s) {
    if (auto st = snap.validate(); !st.ok()) {
        return st;
    }

    // Compute payload total size and SHA-256 over concatenated rank payloads (+ optional recurrent payloads).
    const bool has_recurrent = !snap.rank_recurrent_payloads.empty();
    const bool has_lora_fp   = (snap.fingerprint.lora_fingerprint != 0ull);
    uint64_t total_payload = 0u;
    core::Sha256 payload_hasher;
    for (const auto& rp : snap.rank_payloads) {
        total_payload += static_cast<uint64_t>(rp.size());
        payload_hasher.update(rp);
    }
    if (has_recurrent) {
        for (const auto& rr : snap.rank_recurrent_payloads) {
            total_payload += static_cast<uint64_t>(rr.size());
            payload_hasher.update(rr);
        }
    }
    const core::Sha256Digest payload_sha = payload_hasher.finalize();

    // Build fixed 72-byte preamble + variable header
    std::vector<uint8_t> out;
    const size_t est_header =
        kValkvPreambleBytes + 128u +
        snap.fingerprint.model_fingerprint.size() +
        snap.fingerprint.architecture.size() +
        snap.fingerprint.tp_shard_hash.size() +
        snap.tokens.size() * sizeof(int32_t) +
        snap.rank_payloads.size() * sizeof(uint64_t) * (has_recurrent ? 2u : 1u);
    out.reserve(est_header + static_cast<size_t>(total_payload));

    // [0..8) magic
    out.insert(out.end(), kValkvMagic.begin(), kValkvMagic.end());
    // [8..12) version
    append_u32_le(out, kValkvFormatVersion);
    // [12..16) header_bytes placeholder
    append_u32_le(out, 0u);
    // [16..24) payload_bytes
    append_u64_le(out, total_payload);
    // [24..28) flags (bit 0 = pinned, bit 1 = has_recurrent_state, bit 2 = has_lora_fingerprint)
    const uint32_t flags = (pinned ? kValkvFlagPinned : 0u) |
                           (has_recurrent ? kValkvFlagHasRecurrentState : 0u) |
                           (has_lora_fp ? kValkvFlagHasLoraFingerprint : 0u);
    append_u32_le(out, flags);
    // [28..32) header_crc32 placeholder
    append_u32_le(out, 0u);
    // [32..40) last_access_unix_s
    append_u64_le(out, static_cast<uint64_t>(last_access_unix_s));
    // [40..72) sha256_payload
    out.insert(out.end(), payload_sha.begin(), payload_sha.end());

    // Variable header: KvCacheFingerprint
    append_str(out, snap.fingerprint.model_fingerprint);
    append_str(out, snap.fingerprint.architecture);
    append_u32_le(out, snap.fingerprint.n_layers);
    append_u32_le(out, snap.fingerprint.n_head_kv);
    append_u32_le(out, snap.fingerprint.head_dim);
    append_u32_le(out, snap.fingerprint.block_size);
    append_u32_le(out, snap.fingerprint.swa_window);
    append_u8(out, static_cast<uint8_t>(snap.fingerprint.kv_k_dtype));
    append_u8(out, static_cast<uint8_t>(snap.fingerprint.kv_v_dtype));
    append_u16_le(out, 0u);
    append_u32_le(out, snap.fingerprint.world_size);
    append_u32_le(out, snap.fingerprint.cache_format_version);
    append_str(out, snap.fingerprint.tp_shard_hash);

    // Variable header: snapshot geometry, tokens[], rank_payload_sizes[]
    append_u32_le(out, static_cast<uint32_t>(snap.tokens.size()));
    append_u32_le(out, snap.swa_start_logical_blk);
    append_u32_le(out, snap.num_full_blocks);
    append_u32_le(out, snap.num_swa_blocks);
    for (int32_t tok : snap.tokens) {
        append_u32_le(out, static_cast<uint32_t>(tok));
    }
    for (const auto& rp : snap.rank_payloads) {
        append_u64_le(out, static_cast<uint64_t>(rp.size()));
    }
    if (has_recurrent) {
        for (const auto& rr : snap.rank_recurrent_payloads) {
            append_u64_le(out, static_cast<uint64_t>(rr.size()));
        }
    }
    if (has_lora_fp) {
        append_u64_le(out, snap.fingerprint.lora_fingerprint);
    }

    const uint32_t header_bytes = static_cast<uint32_t>(out.size());
    write_u32_le_at(out, 12u, header_bytes);
    const uint32_t hdr_crc = compute_header_crc32(std::span<const uint8_t>(out.data(), header_bytes));
    write_u32_le_at(out, 28u, hdr_crc);

    // Payload: concatenated rank blobs (+ optional recurrent state blobs)
    for (const auto& rp : snap.rank_payloads) {
        out.insert(out.end(), rp.begin(), rp.end());
    }
    if (has_recurrent) {
        for (const auto& rr : snap.rank_recurrent_payloads) {
            out.insert(out.end(), rr.begin(), rr.end());
        }
    }
    return out;
}

core::Result<ValkvHeaderInfo> parse_valkv_header(
    std::span<const uint8_t> data,
    uint64_t total_file_bytes) {
    if (data.size() < kValkvPreambleBytes || total_file_bytes < kValkvPreambleBytes) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "valkv: file truncated before preamble");
    }
    if (std::memcmp(data.data(), kValkvMagic.data(), kValkvMagic.size()) != 0) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "valkv: bad magic header");
    }

    ByteReader r{data, kValkvMagic.size()};
    uint32_t   version       = 0u;
    uint32_t   header_bytes  = 0u;
    uint64_t   payload_bytes = 0u;
    uint32_t   pinned_flag   = 0u;
    uint32_t   stored_crc    = 0u;
    uint64_t   last_acc_u64  = 0u;

    r.read_u32_le(version);
    r.read_u32_le(header_bytes);
    r.read_u64_le(payload_bytes);
    r.read_u32_le(pinned_flag);
    r.read_u32_le(stored_crc);
    r.read_u64_le(last_acc_u64);

    if (version != kValkvFormatVersion) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "valkv: unsupported format version");
    }
    if (header_bytes < kValkvPreambleBytes || header_bytes > kMaxValkvHeaderBytes || header_bytes > data.size()) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "valkv: invalid or truncated header_bytes");
    }
    if (total_file_bytes < static_cast<uint64_t>(header_bytes) ||
        (total_file_bytes - static_cast<uint64_t>(header_bytes)) != payload_bytes) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "valkv: file size does not match header + payload");
    }

    const uint32_t actual_crc = compute_header_crc32(data.subspan(0u, header_bytes));
    if (actual_crc != stored_crc) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "valkv: header CRC-32 mismatch");
    }

    ValkvHeaderInfo info{};
    info.version             = version;
    info.header_bytes        = header_bytes;
    info.payload_bytes       = payload_bytes;
    info.pinned              = (pinned_flag & kValkvFlagPinned) != 0u;
    info.has_recurrent_state = (pinned_flag & kValkvFlagHasRecurrentState) != 0u;
    info.last_access_unix_s  = static_cast<int64_t>(last_acc_u64);
    std::memcpy(info.sha256_payload.data(), data.data() + 40u, info.sha256_payload.size());

    ByteReader hr{data.subspan(0u, header_bytes), kValkvPreambleBytes};
    uint8_t    k_dt_raw = 0u;
    uint8_t    v_dt_raw = 0u;
    uint16_t   pad0     = 0u;

    hr.read_str(info.fingerprint.model_fingerprint);
    hr.read_str(info.fingerprint.architecture);
    hr.read_u32_le(info.fingerprint.n_layers);
    hr.read_u32_le(info.fingerprint.n_head_kv);
    hr.read_u32_le(info.fingerprint.head_dim);
    hr.read_u32_le(info.fingerprint.block_size);
    hr.read_u32_le(info.fingerprint.swa_window);
    hr.read_u8(k_dt_raw);
    hr.read_u8(v_dt_raw);
    hr.read_u16_le(pad0);
    hr.read_u32_le(info.fingerprint.world_size);
    hr.read_u32_le(info.fingerprint.cache_format_version);
    hr.read_str(info.fingerprint.tp_shard_hash);
    uint32_t num_tokens = 0u;
    hr.read_u32_le(num_tokens);
    hr.read_u32_le(info.swa_start_logical_blk);
    hr.read_u32_le(info.num_full_blocks);
    hr.read_u32_le(info.num_swa_blocks);
    if (!hr.ok) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "valkv: truncated header metadata");
    }
    (void)pad0;
    info.fingerprint.kv_k_dtype = static_cast<kernels::KvDtype>(k_dt_raw);
    info.fingerprint.kv_v_dtype = static_cast<kernels::KvDtype>(v_dt_raw);
    if (!info.fingerprint.is_valid()) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "valkv: invalid fingerprint fields");
    }

    const bool bad_geom =
        (num_tokens == 0u) || (num_tokens > kMaxValkvTokens) ||
        ((num_tokens % info.fingerprint.block_size) != 0u) ||
        (info.num_full_blocks != num_tokens / info.fingerprint.block_size) ||
        (static_cast<uint64_t>(info.swa_start_logical_blk) + static_cast<uint64_t>(info.num_swa_blocks) >
         static_cast<uint64_t>(info.num_full_blocks));
    if (bad_geom) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "valkv: invalid token/block counts");
    }

    info.tokens.resize(num_tokens);
    for (uint32_t i = 0u; i < num_tokens; ++i) {
        uint32_t tok_u32 = 0u;
        hr.read_u32_le(tok_u32);
        info.tokens[i] = static_cast<int32_t>(tok_u32);
    }

    info.rank_payload_sizes.resize(info.fingerprint.world_size);
    uint64_t sum_ranks = 0u;
    for (uint32_t r = 0u; r < info.fingerprint.world_size; ++r) {
        uint64_t rsz = 0u;
        hr.read_u64_le(rsz);
        if (!hr.ok || rsz > payload_bytes || sum_ranks > payload_bytes - rsz) {
            return core::Status::Error(core::ErrorCode::CorruptFormat, "valkv: rank payload sizes invalid");
        }
        info.rank_payload_sizes[r] = rsz;
        sum_ranks += rsz;
    }
    if (info.has_recurrent_state) {
        info.rank_recurrent_payload_sizes.resize(info.fingerprint.world_size);
        for (uint32_t r = 0u; r < info.fingerprint.world_size; ++r) {
            uint64_t rsz = 0u;
            hr.read_u64_le(rsz);
            if (!hr.ok || rsz > payload_bytes || sum_ranks > payload_bytes - rsz) {
                return core::Status::Error(core::ErrorCode::CorruptFormat, "valkv: recurrent payload sizes invalid");
            }
            info.rank_recurrent_payload_sizes[r] = rsz;
            sum_ranks += rsz;
        }
    }
    if ((pinned_flag & kValkvFlagHasLoraFingerprint) != 0u) {
        hr.read_u64_le(info.fingerprint.lora_fingerprint);
        if (!hr.ok || info.fingerprint.lora_fingerprint == 0ull) {
            return core::Status::Error(core::ErrorCode::CorruptFormat, "valkv: invalid lora_fingerprint field");
        }
    }
    if (sum_ranks != payload_bytes || hr.pos != header_bytes) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "valkv: header trailing bytes or rank sum mismatch");
    }
    return info;
}

core::Result<KvPrefixSnapshot> deserialize_valkv(
    std::span<const uint8_t> data,
    const KvCacheFingerprint* expected_fp,
    ValkvHeaderInfo* out_header) {
    auto hdr_res = parse_valkv_header(data, static_cast<uint64_t>(data.size()));
    if (!hdr_res.ok()) {
        return hdr_res.status();
    }
    auto hdr = std::move(hdr_res.value());

    if (expected_fp != nullptr && hdr.fingerprint != *expected_fp) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "valkv: fingerprint mismatch (different model, KV dtype, or TP layout)");
    }

    const auto payload_span = data.subspan(hdr.header_bytes, static_cast<size_t>(hdr.payload_bytes));
    const core::Sha256Digest actual_sha = core::Sha256::digest(payload_span);
    if (actual_sha != hdr.sha256_payload) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "valkv: SHA-256 payload checksum mismatch");
    }

    KvPrefixSnapshot snap{};
    snap.fingerprint           = hdr.fingerprint;
    snap.tokens                = hdr.tokens;
    snap.swa_start_logical_blk = hdr.swa_start_logical_blk;
    snap.num_full_blocks       = hdr.num_full_blocks;
    snap.num_swa_blocks        = hdr.num_swa_blocks;
    snap.rank_payloads.resize(hdr.fingerprint.world_size);

    size_t off = 0u;
    for (uint32_t r = 0u; r < hdr.fingerprint.world_size; ++r) {
        const size_t rsz = static_cast<size_t>(hdr.rank_payload_sizes[r]);
        snap.rank_payloads[r].assign(
            payload_span.begin() + static_cast<std::ptrdiff_t>(off),
            payload_span.begin() + static_cast<std::ptrdiff_t>(off + rsz));
        off += rsz;
    }
    if (hdr.has_recurrent_state) {
        snap.rank_recurrent_payloads.resize(hdr.fingerprint.world_size);
        for (uint32_t r = 0u; r < hdr.fingerprint.world_size; ++r) {
            const size_t rsz = static_cast<size_t>(hdr.rank_recurrent_payload_sizes[r]);
            snap.rank_recurrent_payloads[r].assign(
                payload_span.begin() + static_cast<std::ptrdiff_t>(off),
                payload_span.begin() + static_cast<std::ptrdiff_t>(off + rsz));
            off += rsz;
        }
    }

    if (out_header != nullptr) {
        *out_header = std::move(hdr);
    }
    return snap;
}

core::Result<ValkvHeaderInfo> verify_valkv_file(
    const std::filesystem::path& path,
    const KvCacheFingerprint* expected_fp) {
    if (auto fault = core::FaultInjector::instance().check(core::kFaultIoReadFail); !fault.ok()) {
        return fault;
    }
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return core::Status::Error(core::ErrorCode::NotFound, "valkv: failed to open " + path.string());
    }
    const auto end_pos = ifs.tellg();
    if (end_pos < static_cast<std::streamoff>(kValkvPreambleBytes)) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "valkv: file smaller than preamble");
    }
    const uint64_t file_bytes = static_cast<uint64_t>(end_pos);

    ifs.seekg(0, std::ios::beg);
    std::array<uint8_t, kValkvPreambleBytes> pre{};
    if (!ifs.read(reinterpret_cast<char*>(pre.data()), static_cast<std::streamsize>(pre.size()))) {
        return core::Status::Error(core::ErrorCode::IoError, "valkv: short read on preamble");
    }
    if (std::memcmp(pre.data(), kValkvMagic.data(), kValkvMagic.size()) != 0) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "valkv: bad magic header");
    }
    const uint32_t header_bytes =
        static_cast<uint32_t>(pre[12]) |
        (static_cast<uint32_t>(pre[13]) << 8u) |
        (static_cast<uint32_t>(pre[14]) << 16u) |
        (static_cast<uint32_t>(pre[15]) << 24u);
    if (header_bytes < kValkvPreambleBytes || header_bytes > kMaxValkvHeaderBytes ||
        static_cast<uint64_t>(header_bytes) > file_bytes) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "valkv: invalid header_bytes");
    }

    std::vector<uint8_t> hdr_buf(header_bytes);
    std::memcpy(hdr_buf.data(), pre.data(), pre.size());
    const size_t rem_hdr = header_bytes - kValkvPreambleBytes;
    if (rem_hdr > 0u &&
        !ifs.read(reinterpret_cast<char*>(hdr_buf.data() + kValkvPreambleBytes), static_cast<std::streamsize>(rem_hdr))) {
        return core::Status::Error(core::ErrorCode::IoError, "valkv: short read on header");
    }

    auto hdr_res = parse_valkv_header(hdr_buf, file_bytes);
    if (!hdr_res.ok()) {
        return hdr_res.status();
    }
    auto hdr = std::move(hdr_res.value());

    if (expected_fp != nullptr && hdr.fingerprint != *expected_fp) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "valkv: fingerprint mismatch (different model, KV dtype, or TP layout)");
    }

    // Stream payload in 64 KiB chunks to verify SHA-256 with O(1) RAM overhead!
    std::array<uint8_t, 65536> chunk{};
    core::Sha256 hasher;
    uint64_t remaining = hdr.payload_bytes;
    while (remaining > 0u) {
        const size_t want = static_cast<size_t>(std::min<uint64_t>(remaining, chunk.size()));
        if (!ifs.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(want))) {
            return core::Status::Error(core::ErrorCode::CorruptFormat, "valkv: truncated payload read");
        }
        hasher.update(std::span<const uint8_t>(chunk.data(), want));
        remaining -= want;
    }

    if (hasher.finalize() != hdr.sha256_payload) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "valkv: SHA-256 payload checksum mismatch");
    }
    return hdr;
}

core::Result<KvPrefixSnapshot> read_valkv_file(
    const std::filesystem::path& path,
    const KvCacheFingerprint* expected_fp,
    ValkvHeaderInfo* out_header) {
    core::RealFileSystem fs;
    auto bytes = fs.read_all(path);
    if (!bytes.ok()) {
        return bytes.status();
    }
    return deserialize_valkv(bytes.value(), expected_fp, out_header);
}

} // namespace valinor::engine::kv
