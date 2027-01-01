#include "valinor/core/autopilot.hpp"
#include "valinor/core/fault_injector.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <numeric>
#include <sstream>

namespace valinor::core {

namespace {

constexpr uint64_t kBytesPerMib = 1024ULL * 1024ULL;

uint64_t compute_planned_lora_mib(uint64_t lora_weights_bytes) noexcept {
    return (lora_weights_bytes > 0u) ? ((lora_weights_bytes + kBytesPerMib - 1u) / kBytesPerMib) : 0u;
}

int64_t floor_512(int64_t mib) noexcept {
    return mib > 0 ? (mib / 512) * 512 : 0;
}

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

bool parse_bool_token(std::string_view s, bool& out) noexcept {
    const std::string low = to_lower_ascii(s);
    static constexpr std::string_view kTrueTokens[]  = {"1", "on", "true", "yes"};
    static constexpr std::string_view kFalseTokens[] = {"0", "off", "false", "no"};
    for (auto t : kTrueTokens) {
        if (low == t) {
            out = true;
            return true;
        }
    }
    for (auto f : kFalseTokens) {
        if (low == f) {
            out = false;
            return true;
        }
    }
    return false;
}

bool parse_i64_token(std::string_view s, int64_t& out) noexcept {
    if (s.empty()) {
        return false;
    }
    std::string tmp(s);
    char* end = nullptr;
    const long long v = std::strtoll(tmp.c_str(), &end, 10);
    if (end == tmp.c_str()) {
        return false;
    }
    out = static_cast<int64_t>(v);
    return true;
}

bool parse_f64_token(std::string_view s, double& out) noexcept {
    if (s.empty()) {
        return false;
    }
    std::string tmp(s);
    char* end = nullptr;
    const double v = std::strtod(tmp.c_str(), &end);
    if (end == tmp.c_str() || !std::isfinite(v)) {
        return false;
    }
    out = v;
    return true;
}

double kv_bytes_per_elem(KvDtype dt) noexcept {
    switch (dt) {
        case KvDtype::F16: return 2.0;
        case KvDtype::Fp8: return 1.0625;
        case KvDtype::Q8:  return 1.0625;
        case KvDtype::Q6:  return 0.875;
        case KvDtype::Q5:  return 0.75;
        case KvDtype::Q4:  return 0.625;
    }
    return 1.0625;
}

double estimate_tight_dense_kv_mib(
    const GgufModelSummary& model,
    int32_t n_ctx,
    int32_t ubatch,
    int32_t world_size,
    KvDtype kv_k,
    KvDtype kv_v,
    int32_t parallel_slots,
    bool tight_single_kv = false,
    bool host_sparse = false) noexcept {
    const uint32_t layers = std::max<uint32_t>(1u, model.block_count);
    const uint32_t n_kv_h = std::max<uint32_t>(1u, model.head_count_kv ? model.head_count_kv : 2u);
    const uint32_t head_d = std::max<uint32_t>(64u, model.key_length ? model.key_length : 128u);
    const uint32_t tp     = static_cast<uint32_t>(std::max<int32_t>(1, world_size));
    const uint32_t local_kv_h = (n_kv_h >= tp) ? ((n_kv_h + tp - 1u) / tp) : n_kv_h;
    const uint32_t par    = static_cast<uint32_t>(std::max<int32_t>(1, parallel_slots));
    const uint32_t swa_w  = (model.sliding_window > 0u)
                                ? model.sliding_window
                                : ((model.architecture == "muse-glimmer") ? 2048u : 0u);
    const uint32_t full_layers = (swa_w == 0u)
                                     ? layers
                                     : ((model.architecture == "muse-glimmer") ? std::max<uint32_t>(1u, layers / 4u) : 0u);
    const uint32_t swa_layers  = layers - full_layers;
    const bool     use_tight_kv = tight_single_kv && (par == 1u) && (layers >= 32u);
    const uint32_t full_seq_blks = (static_cast<uint32_t>(std::max<int32_t>(16, n_ctx)) + 15u) / 16u + 4u;
    const uint32_t total_full_blks =
        (par == 1u)
            ? (full_seq_blks + (use_tight_kv ? 8u : 32u))
            : std::max<uint32_t>(full_seq_blks + 32u, par * 16u + 32u);
    const uint32_t ub_u32 = static_cast<uint32_t>(std::max<int32_t>(16, ubatch));
    const uint32_t swa_base_ring = (swa_w > 0u) ? ((swa_w + 15u) / 16u + 2u) : 0u;
    const uint32_t swa_extra_ring = (swa_w >= 256u) ? (ub_u32 / 16u) : 0u;
    const uint32_t swa_ring_1 = (swa_base_ring > 0u) ? (swa_base_ring + swa_extra_ring) : 0u;
    uint32_t total_swa_blks = 0u;
    if (swa_base_ring > 0u) {
        if (par == 1u) {
            total_swa_blks = use_tight_kv
                                 ? (swa_ring_1 + 8u)
                                 : (swa_ring_1 * ((layers >= 32u) ? 2u : 4u));
        } else {
            // Only ONE slot runs a large prefill chunk at a time; expired SWA ring slots outside
            // swa_base_ring are trimmed immediately after each step/chunk (CAT5-R2-B1).
            total_swa_blks = swa_base_ring * (par + 2u) + swa_extra_ring;
        }
    }
    if (host_sparse) {
        // MuseGlimmerRunner places all KV layer pools in HostMappedSparse pinned host RAM
        // (total_vram_pool_bytes() == 0); only device block tables + write slots + 64 KiB stay in StateAndKv.
        const double batch_bt_b =
            (par > 1u)
                ? (static_cast<double>(par) * static_cast<double>(full_seq_blks) * 4.0 +
                   static_cast<double>(par) * static_cast<double>(std::max<uint32_t>(1u, swa_ring_1)) * 4.0)
                : 0.0;
        const double kv_tables_b =
            static_cast<double>(full_seq_blks) * 4.0 +
            static_cast<double>(std::max<uint32_t>(1u, swa_ring_1)) * 4.0 +
            static_cast<double>(ub_u32) * 4.0 +
            batch_bt_b + 65536.0;
        return std::max(1.0, kv_tables_b / static_cast<double>(kBytesPerMib));
    }
    const double bytes_per_blk =
        16.0 * static_cast<double>(local_kv_h) * static_cast<double>(head_d) *
        (kv_bytes_per_elem(kv_k) + kv_bytes_per_elem(kv_v));
    const double total_blks =
        static_cast<double>(full_layers) * static_cast<double>(total_full_blks) +
        static_cast<double>(swa_layers) * static_cast<double>(total_swa_blks);
    return (total_blks * bytes_per_blk) / static_cast<double>(kBytesPerMib) + 0.5;
}

double estimate_dense_prefill_slab_mib(
    const GgufModelSummary& model,
    int32_t ubatch,
    int32_t world_size) noexcept {
    const uint64_t t_u64  = static_cast<uint64_t>(std::max<int32_t>(16, ubatch));
    const double   T      = static_cast<double>(t_u64);
    const double   T_fp8  = static_cast<double>((t_u64 >= 128ull) ? ((t_u64 + 127ull) & ~127ull) : t_u64);
    const double H   = static_cast<double>(model.embedding_length > 0u ? model.embedding_length : 6656u);
    const double hd  = static_cast<double>(model.key_length > 0u ? model.key_length : 128u);
    const double tp  = static_cast<double>(std::max<int32_t>(1, world_size));
    const double Q   = static_cast<double>(model.head_count > 0u ? model.head_count : 32u) * hd / tp;
    const double KV  = static_cast<double>(model.head_count_kv > 0u ? model.head_count_kv : 2u) * hd / tp;
    const double FFN = static_cast<double>(model.feed_forward_length > 0u ? model.feed_forward_length : 19968u) / tp;

    const double res_b   = T * H * 4.0;
    const double reg1_b  = std::max(T * H * 2.0, T_fp8 * FFN + T * 4.0);
    const double qkvgao  = T * (3.0 * Q + 2.0 * KV) * 2.0;
    const double attn_s  = T_fp8 * std::max(H, Q) + T * 4.0;
    const double reg2_b  = std::max(T * FFN * 2.0, qkvgao + attn_s);
    const double reg3_b  = std::max(T * H * 4.0, T_fp8 * H + T * 4.0);
    return (res_b + reg1_b + reg2_b + reg3_b) / static_cast<double>(kBytesPerMib);
}

uint32_t estimate_drafter_tap_layers(
    DraftKind kind,
    const std::optional<GgufModelSummary>& drafter) noexcept {
    if (kind == DraftKind::None || !drafter.has_value()) {
        return 0u;
    }
    if (drafter->block_count > 0u) {
        return std::clamp<uint32_t>(drafter->block_count, 1u, 8u);
    }
    switch (kind) {
        case DraftKind::DFlash2:
        case DraftKind::DSpine:
        case DraftKind::DSpine2: return 5u;
        case DraftKind::DFly2:   return 2u;
        case DraftKind::Mtp:
        case DraftKind::Other:   return 1u;
        case DraftKind::None:    return 0u;
    }
    return 0u;
}

double estimate_compact_dense_decode_scratch_mib(
    const GgufModelSummary& model,
    int32_t world_size,
    int32_t parallel_slots = 1,
    int32_t n_ctx = 32768) noexcept {
    const double tp      = static_cast<double>(std::max<int32_t>(1, world_size));
    const double vocab   = static_cast<double>(model.vocab_size > 0u ? model.vocab_size : 202048u) / tp;
    const double ffn     = static_cast<double>(model.feed_forward_length > 0u ? model.feed_forward_length : 19968u) / tp;
    const double q_heads = std::max(1.0, static_cast<double>(model.head_count > 0u ? model.head_count : 32u) / tp);
    const double hd      = static_cast<double>(model.key_length > 0u ? model.key_length : 128u);
    const double max_lm  = std::max<double>(16.0, static_cast<double>(std::max<int32_t>(1, parallel_slots)));
    // Decode logits [max_lm, vocab] + FFN SwiGLU sk=4 scratch + Split-KV FA2 scratch + vtopk/metadata
    const double logits_mib = (max_lm * vocab * 4.0) / static_cast<double>(kBytesPerMib);
    const double swiglu_mib = (8.0 * max_lm * ffn * 4.0) / static_cast<double>(kBytesPerMib);
    const double fa2_splits = (n_ctx >= 32768) ? 32.0 : ((n_ctx >= 8192) ? 16.0 : 8.0);
    const double fa2_mib    = (max_lm * q_heads * fa2_splits * (hd + 4.0) * 4.0) / static_cast<double>(kBytesPerMib);
    const double meta_mib   = 2.0 + (static_cast<double>(std::max<int32_t>(1, n_ctx)) * 4.0) / static_cast<double>(kBytesPerMib);
    return logits_mib + swiglu_mib + fa2_mib + meta_mib;
}

double estimate_allvram_dense_scratch_mib(
    const GgufModelSummary& model,
    int32_t ubatch,
    int32_t world_size,
    int32_t parallel_slots = 1,
    int32_t n_ctx = 32768,
    uint32_t tap_layers = 0u) noexcept {
    const double T      = static_cast<double>(std::max<int32_t>(16, ubatch));
    const double max_lm = std::max<double>(16.0, static_cast<double>(std::max<int32_t>(1, parallel_slots)));
    const double H      = static_cast<double>(model.embedding_length > 0u ? model.embedding_length : 6656u);
    const double hd     = static_cast<double>(model.key_length > 0u ? model.key_length : 128u);
    const double tp     = static_cast<double>(std::max<int32_t>(1, world_size));
    const double Q      = static_cast<double>(model.head_count > 0u ? model.head_count : 32u) * hd / tp;
    const double KV     = static_cast<double>(model.head_count_kv > 0u ? model.head_count_kv : 2u) * hd / tp;
    const double FFN    = static_cast<double>(model.feed_forward_length > 0u ? model.feed_forward_length : 19968u) / tp;

    double acts_b =
        static_cast<double>(kBytesPerMib) +
        T * H * 4.0 +
        T * H * 2.0 +
        T * (3.0 * Q + 2.0 * KV) * 2.0 +
        T * H * 4.0 +
        T * FFN * 2.0;
    if (world_size == 2) {
        // sublayer_ffn_f32 (4 B/elem) + local_q8_slab_dev (int8 + fp16 scale per 32 elems = 1.0625 B/elem)
        acts_b += T * H * (4.0 + 1.0625);
    }
    if (tap_layers > 0u) {
        // tap_bufs_f16 (T * H * 2) + header_tap_bufs_f16 (max_lm * H * 2) per tapped layer
        acts_b += static_cast<double>(tap_layers) * (T + max_lm) * H * 2.0;
    }
    return acts_b / static_cast<double>(kBytesPerMib) +
           estimate_compact_dense_decode_scratch_mib(model, world_size, parallel_slots, n_ctx);
}

double estimate_tp_external_vram_mib(
    const GgufModelSummary& model,
    int32_t ubatch,
    int32_t world_size,
    bool has_drafter,
    bool tp_draft_shard) noexcept {
    if (world_size < 2) {
        return 0.0;
    }
    const double T = static_cast<double>(std::max<int32_t>(16, ubatch));
    const double H = static_cast<double>(model.embedding_length > 0u ? model.embedding_length : 6656u);
    // TpWorld::p2p_scratch_ (allocated per rank for all world_size >= 2)
    double ext_mib = std::max(4.0, (T * H * 4.0) / static_cast<double>(kBytesPerMib));
    if (world_size == 2) {
        // MuseGlimmerRunner peer_inbox_attn_buf + peer_inbox_ffn_buf (2 * T * H * sizeof(float))
        ext_mib += (2.0 * T * H * 4.0) / static_cast<double>(kBytesPerMib);
        if (has_drafter && tp_draft_shard) {
            // DFlash2 draft_peer_inbox_buf[2] + ingest_peer_inbox_buf[2] (kMaxIngestTokens = 512)
            ext_mib += (2.0 * (16.0 + 512.0) * H * 2.0) / static_cast<double>(kBytesPerMib);
        }
    }
    return ext_mib;
}

double estimate_runtime_driver_overhead_mib(
    bool is_windows,
    bool is_same_gpu_tp,
    int32_t world_size) noexcept {
    // ROCm/HIP driver context + preloaded .hsaco code-object resident VRAM baseline
    // (~350 MiB Windows WDDM/HIP, ~340 MiB Linux ROCm; shared across virtual ranks in --tp-same-gpu).
    const double base = is_windows ? 350.0 : 340.0;
    if (is_same_gpu_tp && world_size > 1) {
        return base / static_cast<double>(world_size);
    }
    return base;
}

double estimate_rank0_selector_codebook_vram_mib(
    const AutopilotPlan& plan,
    const AutopilotInput& input,
    size_t rank_idx,
    double pre_codebook_mib,
    uint64_t rank_budget_mib) noexcept {
    if (rank_idx != 0u || input.hw.is_windows || plan.is_same_gpu_tp ||
        plan.draft_kind == DraftKind::None || !input.drafter.has_value() ||
        input.drafter->selector_codebook_bytes == 0u) {
        return 0.0;
    }
    if (plan.host_arena_mode != HostArenaMode::AllVram ||
        plan.host_embed || plan.host_drafter_fc || plan.host_stream_ffn_layers > 0u) {
        return 0.0;
    }
    const double cb_mib =
        static_cast<double>(input.drafter->selector_codebook_bytes) / static_cast<double>(kBytesPerMib);
    // Matches server/src/main.cpp:1615-1627: promote selector codebooks into Rank-0 VRAM on Linux
    // ALL_VRAM only when headroom remains above Arena + runtime overhead.
    if (rank_budget_mib > 0u && (pre_codebook_mib + cb_mib + 64.0 > static_cast<double>(rank_budget_mib))) {
        return 0.0;
    }
    return cb_mib;
}

double estimate_drafter_vram_mib(
    const std::optional<GgufModelSummary>& drafter,
    int32_t world_size,
    bool tp_draft_shard,
    bool host_fc_weight) noexcept {
    if (!drafter.has_value()) {
        return 0.0;
    }
    uint64_t raw_b = drafter->total_tensor_bytes;
    if (drafter->selector_codebook_bytes < raw_b) {
        raw_b -= drafter->selector_codebook_bytes;
    }
    if (host_fc_weight && drafter->dflash_fc_bytes < raw_b) {
        raw_b -= drafter->dflash_fc_bytes;
    }
    const double weights_mib = static_cast<double>(raw_b) / static_cast<double>(kBytesPerMib);
    // Aliased DFlash2 workspace (~58 MiB on 5-layer Muse DFlash2; scaled proportionally for smaller drafters)
    const double ws_mib = std::min(62.0, std::max(12.0, weights_mib * 0.04 + 4.0));
    const double total  = weights_mib + ws_mib;
    return tp_draft_shard ? (total / static_cast<double>(std::max<int32_t>(1, world_size))) : total;
}

double estimate_nemotron_h_moe_state_kv_mib(
    const GgufModelSummary& model,
    int32_t n_ctx,
    int32_t world_size,
    KvDtype kv_k,
    KvDtype kv_v,
    bool host_sparse,
    int32_t parallel_slots) noexcept {
    const uint32_t tp        = static_cast<uint32_t>(std::max<int32_t>(1, world_size));
    const uint32_t par       = static_cast<uint32_t>(std::max<int32_t>(1, parallel_slots));
    const uint32_t blocks    = std::max<uint32_t>(1u, model.block_count ? model.block_count : 52u);
    const uint32_t n_attn    = (model.n_attn_layers > 0u)
                                   ? model.n_attn_layers
                                   : std::max<uint32_t>(1u, (blocks * 6u + 26u) / 52u);
    const uint32_t n_mamba   = (model.n_mamba_layers > 0u)
                                   ? model.n_mamba_layers
                                   : std::max<uint32_t>(1u, (blocks * 23u + 26u) / 52u);
    const uint32_t n_kv_h    = std::max<uint32_t>(1u, model.head_count_kv ? model.head_count_kv : 2u);
    const uint32_t local_kvh = (n_kv_h >= tp) ? ((n_kv_h + tp - 1u) / tp) : n_kv_h;
    const uint32_t head_d    = std::max<uint32_t>(64u, model.key_length ? model.key_length : 128u);

    // 1. Attention KV pool (ONLY n_attn layers, NoPE full context)
    const uint32_t full_seq_blks   = (static_cast<uint32_t>(std::max<int32_t>(16, n_ctx)) + 15u) / 16u + 4u;
    const uint32_t total_full_blks = (par == 1u)
                                         ? (full_seq_blks + 32u)
                                         : std::max<uint32_t>(full_seq_blks + 32u, par * 16u + 32u);
    double attn_kv_mib = 1.0;
    if (!host_sparse) {
        const double bytes_per_blk =
            16.0 * static_cast<double>(local_kvh) * static_cast<double>(head_d) *
            (kv_bytes_per_elem(kv_k) + kv_bytes_per_elem(kv_v));
        attn_kv_mib =
            (static_cast<double>(n_attn) * static_cast<double>(total_full_blks) * bytes_per_blk) /
                static_cast<double>(kBytesPerMib) +
            1.0;
    }

    // 2. Mamba-2 RecurrentStatePool (live + 2 ring checkpoints per slot + 16-node K-tail spec slab)
    const uint32_t d_inner_g  = model.ssm_inner_size ? model.ssm_inner_size : 4096u;
    const uint32_t n_heads_g  = model.ssm_time_step_rank ? model.ssm_time_step_rank : 64u;
    const uint32_t n_groups_g = model.ssm_group_count ? model.ssm_group_count : 8u;
    const uint32_t d_state    = model.ssm_state_size ? model.ssm_state_size : 128u;
    const uint32_t d_conv     = (model.ssm_conv_kernel >= 2u) ? model.ssm_conv_kernel : 4u;
    const uint32_t ssm_hd     = (n_heads_g > 0u) ? std::max<uint32_t>(1u, d_inner_g / n_heads_g) : 64u;
    const uint32_t local_grp  = std::max<uint32_t>(1u, (n_groups_g + tp - 1u) / tp);
    const uint32_t local_hd   = std::max<uint32_t>(1u, (n_heads_g + tp - 1u) / tp);
    const uint32_t local_din  = local_hd * ssm_hd;
    const uint32_t conv_dim   = local_din + 2u * local_grp * d_state;
    const uint64_t conv_b     = ((static_cast<uint64_t>(d_conv - 1u) * conv_dim * 4ull) + 255ull) & ~255ull;
    const uint64_t ssm_b      = ((static_cast<uint64_t>(local_hd) * ssm_hd * d_state * 4ull) + 255ull) & ~255ull;
    const uint64_t seq_b      = static_cast<uint64_t>(n_mamba) * (conv_b + ssm_b);
    const uint64_t tail_b     = static_cast<uint64_t>(n_mamba) * (16ull * (conv_dim + local_hd) * 2ull + 512ull);
    const uint64_t rec_total  = seq_b * (3ull * par) + tail_b + (16ull * conv_dim * 4ull) + 65536ull;
    const double   rec_mib    = static_cast<double>(rec_total) / static_cast<double>(kBytesPerMib);

    return attn_kv_mib + rec_mib;
}

double estimate_nemotron_h_moe_scratch_mib(
    const GgufModelSummary& model,
    int32_t ubatch,
    int32_t world_size,
    int32_t parallel_slots,
    int32_t n_ctx,
    uint32_t tap_layers,
    bool skip_prefill_taps) noexcept {
    const uint32_t tp     = static_cast<uint32_t>(std::max<int32_t>(1, world_size));
    const double   tp_d   = static_cast<double>(tp);
    const double   T      = static_cast<double>(std::max<int32_t>(16, ubatch));
    const double   max_lm = std::max<double>(16.0, static_cast<double>(std::max<int32_t>(1, parallel_slots)));
    const double   H      = static_cast<double>(model.embedding_length ? model.embedding_length : 2688u);
    const double   hd     = static_cast<double>(model.key_length ? model.key_length : 128u);
    const double   Q      = static_cast<double>(model.head_count ? model.head_count : 32u) * hd / tp_d;
    const double   KV     = static_cast<double>(model.head_count_kv ? model.head_count_kv : 2u) * hd / tp_d;
    const double   vocab  = static_cast<double>(model.vocab_size ? model.vocab_size : 131072u) / tp_d;

    // Persistent activation buffers
    double acts_b = T * H * 4.0 + T * H * 2.0 + T * H * 4.0; // residual_f32 + normed_f16 + sublayer_out_f32
    if (world_size >= 2) {
        acts_b += T * H * 1.0625; // Q8 prefill staging slab
    }

    // Aliased sublayer work slab: max(Attention, Mamba-2, MoE)
    const double fa2_splits = (n_ctx >= 32768) ? 32.0 : ((n_ctx >= 8192) ? 16.0 : 8.0);
    const double q_heads    = std::max(1.0, static_cast<double>(model.head_count ? model.head_count : 32u) / tp_d);
    const double attn_work  =
        T * (3.0 * Q + 2.0 * KV) * 2.0 +
        max_lm * q_heads * fa2_splits * (hd + 4.0) * 4.0 +
        T * std::max(H, Q) + 4.0 * static_cast<double>(kBytesPerMib);

    const uint32_t d_inner_g  = model.ssm_inner_size ? model.ssm_inner_size : 4096u;
    const uint32_t n_heads_g  = model.ssm_time_step_rank ? model.ssm_time_step_rank : 64u;
    const uint32_t n_groups_g = model.ssm_group_count ? model.ssm_group_count : 8u;
    const uint32_t d_state    = model.ssm_state_size ? model.ssm_state_size : 128u;
    const uint32_t ssm_hd     = (n_heads_g > 0u) ? std::max<uint32_t>(1u, d_inner_g / n_heads_g) : 64u;
    const double   local_grp  = static_cast<double>(std::max<uint32_t>(1u, (n_groups_g + tp - 1u) / tp));
    const double   local_hd   = static_cast<double>(std::max<uint32_t>(1u, (n_heads_g + tp - 1u) / tp));
    const double   local_din  = local_hd * static_cast<double>(ssm_hd);
    const double   conv_dim   = local_din + 2.0 * local_grp * static_cast<double>(d_state);
    const double   proj_dim   = local_din + conv_dim + local_hd;
    const double   ssd_toks   = std::min(T, (ubatch <= 2048) ? 256.0 : 512.0);
    const double   ssd_chunks = std::ceil(ssd_toks / 64.0);
    const double   mamba_work =
        T * proj_dim * 2.0 +
        T * local_din * 2.0 +
        ssd_toks * (conv_dim + local_din + 2.0 * local_hd) * 4.0 +
        ssd_chunks * local_din * static_cast<double>(d_state) * 4.0 +
        12.0 * static_cast<double>(kBytesPerMib);

    const double exp_ffn_l = static_cast<double>(
        model.expert_feed_forward_length ? model.expert_feed_forward_length
                                         : (model.feed_forward_length ? model.feed_forward_length : 1856u)) / tp_d;
    const double sh_ffn_l  = static_cast<double>(
        model.expert_shared_feed_forward_length ? model.expert_shared_feed_forward_length
                                                : static_cast<uint32_t>(exp_ffn_l * tp_d * 2.0)) / tp_d;
    const double top_k     = static_cast<double>(model.expert_used_count ? model.expert_used_count : 6u);
    const double moe_slab  = std::min(T, 2048.0);
    const double M         = moe_slab * top_k;
    const double moe_work  =
        M * H * 4.0 + M * exp_ffn_l * 2.0 + T * sh_ffn_l * 2.0 + 8.0 * static_cast<double>(kBytesPerMib);

    acts_b += std::max({attn_work, mamba_work, moe_work});

    // Decode logits + optional drafter tap buffers + metadata
    acts_b += max_lm * vocab * 4.0;
    if (tap_layers > 0u) {
        const double tap_t = skip_prefill_taps ? std::max(max_lm, 64.0) : T;
        acts_b += static_cast<double>(tap_layers) * (tap_t + max_lm) * H * 2.0;
    }
    acts_b += 4.0 * static_cast<double>(kBytesPerMib) + static_cast<double>(std::max<int32_t>(1, n_ctx)) * 4.0;
    return acts_b / static_cast<double>(kBytesPerMib);
}

double estimate_kv_per_rank_mib(
    const GgufModelSummary& model,
    int32_t n_ctx,
    int32_t world_size,
    KvDtype kv_k,
    KvDtype kv_v,
    bool host_sparse,
    int32_t parallel_slots) noexcept {
    const double ctx_scale = std::max(0.0625, static_cast<double>(n_ctx) / 262144.0);
    const double ratio = (kv_bytes_per_elem(kv_k) + kv_bytes_per_elem(kv_v)) /
                         (kv_bytes_per_elem(KvDtype::Q8) + kv_bytes_per_elem(KvDtype::Q4));
    const double par = static_cast<double>(std::max<int32_t>(1, parallel_slots));
    const double tp_div = static_cast<double>(std::max<int32_t>(1, world_size));

    if (model.architecture == "nemochonk") {
        const double rec_idx = 302.0 * ctx_scale + (par - 1.0) * 64.0;
        // MQA (1 KV head) replicates across TP ranks.
        const double sparse = host_sparse ? 0.0 : (832.0 * ctx_scale * ratio);
        return rec_idx + sparse;
    }
    if (model.architecture == "muse-glimmer") {
        if (host_sparse) {
            return 1.0;
        }
        const double head_div = (model.head_count_kv >= static_cast<uint32_t>(world_size)) ? tp_div : 1.0;
        return (1480.0 / head_div) * ctx_scale * ratio + (48.0 / head_div) * par;
    }
    if (model.architecture == "nemotron_h_moe") {
        return estimate_nemotron_h_moe_state_kv_mib(
            model, n_ctx, world_size, kv_k, kv_v, host_sparse, parallel_slots);
    }
    if (model.architecture == "hy_v4_flash") {
        const double k_ratio = kv_bytes_per_elem(kv_k) / kv_bytes_per_elem(KvDtype::Q8);
        return 2780.0 * ctx_scale * k_ratio + 80.0 * par;
    }
    if (model.architecture == "qwen4exp") {
        const bool is_125b = (model.expert_count == 0 || model.expert_count >= 512);
        const double idx_gdn = (is_125b ? 890.0 : 743.0) * ctx_scale + (par - 1.0) * 64.0;
        const double sparse_1x = (is_125b ? 2496.0 : 2080.0) * ctx_scale * ratio;
        const double head_div = (model.head_count_kv >= static_cast<uint32_t>(world_size)) ? tp_div : 1.0;
        return idx_gdn + (host_sparse ? 0.0 : (sparse_1x / head_div));
    }
    // Generic dense model estimate from GGUF dimensions.
    if (host_sparse) {
        return 1.0;
    }
    const uint32_t layers = std::max<uint32_t>(1u, model.block_count);
    const uint32_t n_kv_h = std::max<uint32_t>(1u, model.head_count_kv ? model.head_count_kv : 8u);
    const uint32_t head_d = std::max<uint32_t>(64u, model.key_length ? model.key_length : 128u);
    const double head_div = (n_kv_h >= static_cast<uint32_t>(world_size)) ? tp_div : 1.0;
    const double bytes = static_cast<double>(layers) * static_cast<double>(n_ctx) *
                         (static_cast<double>(n_kv_h) / head_div) * static_cast<double>(head_d) *
                         (kv_bytes_per_elem(kv_k) + kv_bytes_per_elem(kv_v));
    return bytes / static_cast<double>(kBytesPerMib);
}

int64_t estimate_sparse_kv_host_mib(
    const GgufModelSummary& model,
    int32_t n_ctx,
    int32_t world_size,
    int32_t ubatch = 2048,
    KvDtype kv_k = KvDtype::Q8,
    KvDtype kv_v = KvDtype::Q4,
    int32_t parallel_slots = 1,
    bool tight_single_kv = false) noexcept {
    if (!model.is_moe()) {
        const double per_rank_mib = estimate_tight_dense_kv_mib(
            model, n_ctx, ubatch, world_size, kv_k, kv_v, parallel_slots, tight_single_kv,
            /*host_sparse=*/false);
        return static_cast<int64_t>(std::llround(
            per_rank_mib * static_cast<double>(std::max<int32_t>(1, world_size))));
    }
    if (model.architecture != "nemochonk" && model.architecture != "qwen4exp") {
        return 0;
    }
    const double ctx_scale = std::max(0.0625, static_cast<double>(n_ctx) / 262144.0);
    if (model.architecture == "nemochonk") {
        // MQA (1 KV head) replicates per rank.
        return static_cast<int64_t>(std::llround(832.0 * static_cast<double>(world_size) * ctx_scale));
    }
    const bool is_125b = (model.expert_count == 0 || model.expert_count >= 512);
    const double base = is_125b ? 2496.0 : 2080.0;
    const double mult = (model.head_count_kv > 0 && model.head_count_kv < static_cast<uint32_t>(world_size))
                            ? static_cast<double>(world_size) / static_cast<double>(model.head_count_kv)
                            : 1.0;
    return static_cast<int64_t>(std::llround(base * mult * ctx_scale));
}

double find_calibrated_bw(
    const GpuDeviceInfo& gpu,
    const std::optional<HardwareCalibration>& cal) noexcept {
    if (cal.has_value()) {
        for (const auto& gc : cal->gpus) {
            if (gc.rocm_ordinal == gpu.rocm_ordinal && gc.gddr_bandwidth_gbps > 0.0) {
                return gc.gddr_bandwidth_gbps;
            }
        }
    }
    return estimate_gpu_bandwidth_gbps(gpu.gfx_target_version, gpu.vram_total_mib, gpu.is_unified);
}

bool calibration_confirms_p2p(
    const std::vector<RankPlan>& ranks,
    const std::optional<HardwareCalibration>& cal) noexcept {
    if (!cal.has_value() || ranks.size() < 2) {
        return false;
    }
    for (const auto& r : ranks) {
        bool found_ok = false;
        for (const auto& gc : cal->gpus) {
            if (gc.rocm_ordinal == r.rocm_ordinal && gc.p2p_supported && gc.p2p_bandwidth_gbps > 0.0) {
                found_ok = true;
                break;
            }
        }
        if (!found_ok) {
            return false;
        }
    }
    return true;
}

uint64_t effective_rank_vram_budget_mib(
    const RankPlan& rp,
    bool is_windows,
    bool ignore_busy_gpus) noexcept {
    if (is_windows) {
        if (ignore_busy_gpus) {
            return (rp.vram_budget_mib > 0u) ? rp.vram_budget_mib : rp.vram_free_mib;
        }
        return (rp.vram_budget_mib > 0u)
                   ? std::min(rp.vram_free_mib, rp.vram_budget_mib)
                   : rp.vram_free_mib;
    }
    return rp.vram_free_mib;
}

double estimate_rank_static_dense_mib(
    double dense_mib,
    double embed_mib,
    double ffn_per_layer_mib,
    int32_t world_size,
    double w_share,
    bool host_embed,
    uint32_t host_stream_ffn_layers) noexcept {
    double resident_dense = dense_mib;
    if (host_embed) {
        resident_dense = std::max(0.0, resident_dense - embed_mib);
    }
    if (host_stream_ffn_layers > 0u) {
        resident_dense = std::max(
            0.0, resident_dense - static_cast<double>(host_stream_ffn_layers) * ffn_per_layer_mib);
    }
    const double repl_embed =
        (!host_embed && world_size >= 2) ? std::min(resident_dense, embed_mib) : 0.0;
    return std::max(0.0, (resident_dense - repl_embed) * w_share + repl_embed);
}

// Runtime nemotron_h_moe shards Mamba-2, Attention, and shared experts uniformly across TP ranks
// (1 / world_size); only output.weight (vocab_shards) uses calibrated shard_weights. Never scale
// a smaller rank's dense weights below 1 / world_size, while still charging a larger rank's vocab share.
double estimate_nemotron_rank_static_dense_mib(
    double dense_mib,
    double embed_mib,
    int32_t world_size,
    double raw_w_share,
    bool host_embed) noexcept {
    const double uniform_share = 1.0 / static_cast<double>(std::max<int32_t>(1, world_size));
    const double resident_dense = host_embed ? std::max(0.0, dense_mib - embed_mib) : dense_mib;
    if (world_size <= 1) {
        return resident_dense;
    }
    const double repl_embed      = !host_embed ? std::min(resident_dense, embed_mib) : 0.0;
    const double sharded_dense   = std::max(0.0, resident_dense - repl_embed);
    const double vocab_out_mib   = std::min(sharded_dense, embed_mib);
    const double uniform_dense   = std::max(0.0, sharded_dense - vocab_out_mib);
    const double vocab_share     = std::max(uniform_share, raw_w_share);
    return std::max(0.0, uniform_dense * uniform_share + vocab_out_mib * vocab_share + repl_embed);
}

// Exact runtime per-rank MoE FFN fraction matching blocks::compute_moe_tp_shards() (uniform block
// split across TP ranks, independent of mixed-VRAM expert_pct asymmetry; e.g. Cascade-3 1856 ->
// Rank 0 = 960/1856 = 51.72%, Rank 1 = 896/1856 = 48.28%).
double nemotron_h_moe_rank_moe_frac(
    const GgufModelSummary& model,
    int32_t world_size,
    size_t rank_idx) noexcept {
    if (world_size <= 1) {
        return 1.0;
    }
    const uint32_t ws = static_cast<uint32_t>(world_size);
    const uint32_t eff_exp_ffn =
        (model.expert_feed_forward_length > 0u)
            ? model.expert_feed_forward_length
            : ((model.feed_forward_length > 0u) ? model.feed_forward_length : 1856u);
    const uint32_t q_blk = std::max<uint32_t>(1u, get_quant_type_info(model.dominant_weight_quant).block_size);
    uint32_t base_align  = std::lcm(64u, q_blk);
    if ((eff_exp_ffn % base_align) != 0u) {
        base_align = ((eff_exp_ffn % 64u) == 0u) ? 64u : 1u;
    }
    uint32_t eff_align = base_align;
    if (base_align == 64u && (eff_exp_ffn % 128u) == 0u && (eff_exp_ffn / 128u) >= ws) {
        eff_align = 128u;
    }
    const uint32_t n_blocks  = eff_exp_ffn / eff_align;
    const uint32_t base_blk  = n_blocks / ws;
    const uint32_t rem_blk   = n_blocks % ws;
    const uint32_t local_dim = (base_blk + (rank_idx < rem_blk ? 1u : 0u)) * eff_align;
    return static_cast<double>(local_dim) / static_cast<double>(eff_exp_ffn);
}

struct RankVramZones {
    uint64_t static_weights_mib = 0u;
    uint64_t state_kv_mib       = 0u;
    uint64_t scratch_mib        = 0u;
    uint64_t dynamic_pool_mib   = 0u;
};

RankVramZones compute_rank_vram_zones(
    const AutopilotPlan& plan,
    const AutopilotInput& input,
    size_t rank_idx) noexcept {
    const auto& model = input.model;
    const uint64_t raw_dense_b = (model.dense_bytes > 0u) ? model.dense_bytes : model.total_tensor_bytes;
    const double   dense_mib   = static_cast<double>(raw_dense_b) / static_cast<double>(kBytesPerMib);
    const double   embed_mib   = (model.embed_bytes > 0u)
                                     ? (static_cast<double>(model.embed_bytes) / static_cast<double>(kBytesPerMib))
                                     : ((model.architecture == "muse-glimmer") ? 722.0 : std::min(dense_mib * 0.12, 768.0));
    const double   ffn_per_layer_mib =
        (model.ffn_dense_bytes > 0u && model.block_count > 0u)
            ? ((static_cast<double>(model.ffn_dense_bytes) / static_cast<double>(kBytesPerMib)) /
               static_cast<double>(model.block_count))
            : ((model.block_count > 0u)
                   ? std::max(1.0, (std::max(0.0, dense_mib - embed_mib) * 0.78) / static_cast<double>(model.block_count))
                   : 214.0);
    const double w_share =
        (rank_idx < plan.ranks.size() && plan.ranks[rank_idx].shard_weight > 0.0)
            ? plan.ranks[rank_idx].shard_weight
            : (1.0 / static_cast<double>(std::max<int32_t>(1, plan.world_size)));

    double static_w_mib =
        (model.architecture == "nemotron_h_moe")
            ? (estimate_nemotron_rank_static_dense_mib(
                   dense_mib, embed_mib, plan.world_size, w_share, plan.host_embed) *
               1.075)
            : estimate_rank_static_dense_mib(
                  dense_mib, embed_mib, ffn_per_layer_mib, plan.world_size, w_share,
                  plan.host_embed, plan.host_stream_ffn_layers);
    if (model.is_moe()) {
        const double moe_mib = static_cast<double>(model.moe_expert_bytes) / static_cast<double>(kBytesPerMib);
        // Compact tail packing keeps QK <= 64 MoE overhead ~1.5% vs ~8% for QK == 256 on non-256 dims.
        const bool compact_q =
            (model.dominant_weight_quant == GgufQuantType::IQ4_NL ||
             model.dominant_weight_quant == GgufQuantType::Q2_0 ||
             model.dominant_weight_quant == GgufQuantType::Q4_0 ||
             model.dominant_weight_quant == GgufQuantType::Q4_1 ||
             model.dominant_weight_quant == GgufQuantType::Q8_0 ||
             model.dominant_weight_quant == GgufQuantType::MXFP4 ||
             model.dominant_weight_quant == GgufQuantType::NVFP4 ||
             model.dominant_weight_quant == GgufQuantType::BF16 ||
             model.dominant_weight_quant == GgufQuantType::F16 ||
             model.dominant_weight_quant == GgufQuantType::FP8);
        const double moe_pack_mult =
            (model.architecture == "nemotron_h_moe") ? (compact_q ? 1.018 : 1.080) : 1.0;
        const double exp_frac =
            (model.architecture == "nemotron_h_moe")
                ? nemotron_h_moe_rank_moe_frac(model, plan.world_size, rank_idx)
                : ((rank_idx < plan.ranks.size() && plan.ranks[rank_idx].expert_pct > 0.0)
                       ? (plan.ranks[rank_idx].expert_pct / 100.0)
                       : (1.0 / static_cast<double>(std::max<int32_t>(1, plan.world_size))));
        const double rank_moe_mib = moe_mib * exp_frac * moe_pack_mult;
        if (plan.host_arena_mode == HostArenaMode::AllVram) {
            static_w_mib += rank_moe_mib;
        } else if (model.architecture == "nemotron_h_moe" && plan.moe_vram_expert_budget_mib > 0u) {
            // Runtime passes cfg.moe_vram_expert_budget_bytes identically to every TP rank.
            static_w_mib += std::min(rank_moe_mib, static_cast<double>(plan.moe_vram_expert_budget_mib));
        }
    }

    const bool compact_dense_vram =
        !model.is_moe() && (plan.world_size == 1) &&
        ((plan.host_arena_mode == HostArenaMode::DenseHostStream) ||
         plan.host_embed || (plan.host_stream_ffn_layers > 0u));
    const bool compact_scratch =
        !model.is_moe() &&
        ((plan.host_arena_mode == HostArenaMode::DenseHostStream) ||
         plan.host_embed || (plan.host_stream_ffn_layers > 0u));
    const bool has_active_drafter =
        (plan.draft_kind != DraftKind::None) && input.drafter.has_value();
    const uint32_t tap_layers = estimate_drafter_tap_layers(plan.draft_kind, input.drafter);

    const double kv_mib = !model.is_moe()
                              ? estimate_tight_dense_kv_mib(
                                    model, plan.n_ctx, plan.n_ubatch, plan.world_size,
                                    plan.kv_k_dtype, plan.kv_v_dtype, plan.parallel_slots,
                                    compact_dense_vram, plan.kv_host_sparse)
                              : estimate_kv_per_rank_mib(
                                    model, plan.n_ctx, plan.world_size,
                                    plan.kv_k_dtype, plan.kv_v_dtype, plan.kv_host_sparse, plan.parallel_slots);

    double scratch_mib = 0.0;
    if (!model.is_moe()) {
        scratch_mib = compact_scratch
                          ? (estimate_dense_prefill_slab_mib(model, plan.n_ubatch, plan.world_size) +
                             estimate_compact_dense_decode_scratch_mib(model, plan.world_size, plan.parallel_slots, plan.n_ctx))
                          : estimate_allvram_dense_scratch_mib(
                                model, plan.n_ubatch, plan.world_size, plan.parallel_slots, plan.n_ctx, tap_layers);
    } else if (model.architecture == "nemotron_h_moe") {
        scratch_mib = estimate_nemotron_h_moe_scratch_mib(
            model, plan.n_ubatch, plan.world_size, plan.parallel_slots, plan.n_ctx,
            has_active_drafter ? tap_layers : 0u, plan.spec_skip_prefill_taps);
    } else {
        scratch_mib = estimate_dense_prefill_slab_mib(
                          model, std::min<int32_t>(plan.n_ubatch, 4096), plan.world_size) +
                      estimate_compact_dense_decode_scratch_mib(model, plan.world_size, plan.parallel_slots, plan.n_ctx);
    }
    scratch_mib += estimate_tp_external_vram_mib(
        model, plan.n_ubatch, plan.world_size, has_active_drafter, plan.tp_draft_shard);
    // Account for consistent ROCm/HIP runtime + code-object driver overhead (~350 MiB Win / ~340 MiB Linux)
    // aligned with check_all_ranks_fit() so dry-run & runtime budgets match across all architectures.
    scratch_mib += estimate_runtime_driver_overhead_mib(
        input.hw.is_windows, plan.is_same_gpu_tp, plan.world_size);

    const bool rank_hosts_drafter =
        has_active_drafter && (rank_idx == 0u || plan.tp_draft_shard);
    const double draft_mib = rank_hosts_drafter
                                 ? estimate_drafter_vram_mib(
                                       input.drafter, plan.world_size, plan.tp_draft_shard, plan.host_drafter_fc)
                                 : 0.0;
    const double staging_mib =
        (plan.host_stream_ffn_layers > 0u)
            ? (2.0 * (ffn_per_layer_mib / static_cast<double>(std::max<int32_t>(1, plan.world_size))) + 4.0)
            : 0.0;
    double dyn_mib = 2.0;
    if (plan.prefill_slab_decode_staging && draft_mib > 0.0 && staging_mib > 0.0) {
        dyn_mib = std::max(draft_mib, staging_mib) + 4.0;
    } else if (draft_mib > 0.0 || staging_mib > 0.0) {
        dyn_mib = draft_mib + staging_mib + 4.0;
    }

    const uint64_t rank_budget_mib =
        (rank_idx < plan.ranks.size())
            ? effective_rank_vram_budget_mib(plan.ranks[rank_idx], input.hw.is_windows, input.overrides.ignore_busy_gpus)
            : 0u;
    const double lora_mib_d = static_cast<double>(compute_planned_lora_mib(input.lora_weights_bytes));
    const double pre_cb_mib = static_w_mib + kv_mib + scratch_mib + dyn_mib + lora_mib_d;
    scratch_mib += estimate_rank0_selector_codebook_vram_mib(
        plan, input, rank_idx, pre_cb_mib, rank_budget_mib);

    RankVramZones z{};
    z.static_weights_mib = static_cast<uint64_t>(std::llround(std::max(0.0, static_w_mib)));
    z.state_kv_mib       = static_cast<uint64_t>(std::llround(std::max(0.0, kv_mib)));
    z.scratch_mib        = static_cast<uint64_t>(std::llround(std::max(0.0, scratch_mib)));
    z.dynamic_pool_mib   = static_cast<uint64_t>(std::ceil(dyn_mib));
    return z;
}

uint64_t estimate_rank_total_vram_mib(
    const AutopilotPlan& plan,
    const AutopilotInput& input,
    size_t rank_idx) noexcept {
    const RankVramZones z = compute_rank_vram_zones(plan, input, rank_idx);
    const uint64_t vis_u  = (rank_idx == 0u) ? plan.planned_vision_extra_mib : 0u;
    return z.static_weights_mib + z.state_kv_mib + z.scratch_mib + z.dynamic_pool_mib + vis_u + plan.planned_lora_mib;
}

void populate_planned_vram_breakdown(
    AutopilotPlan& plan,
    const AutopilotInput& input,
    bool dense_host_stream_zones_populated) noexcept {
    const auto& hw = input.hw;
    const auto& ov = input.overrides;

    plan.planned_lora_mib = compute_planned_lora_mib(input.lora_weights_bytes);

    if (!plan.ranks.empty()) {
        const auto& rp0 = plan.ranks[0];
        plan.planned_vram_total_mib  = rp0.vram_total_mib;
        plan.planned_vram_budget_mib = effective_rank_vram_budget_mib(rp0, hw.is_windows, ov.ignore_busy_gpus);
    }

    if (!dense_host_stream_zones_populated) {
        const RankVramZones z           = compute_rank_vram_zones(plan, input, 0u);
        plan.planned_static_weights_mib = z.static_weights_mib;
        plan.planned_state_kv_mib       = z.state_kv_mib;
        plan.planned_scratch_mib        = z.scratch_mib;
        plan.planned_dynamic_pool_mib   = z.dynamic_pool_mib;
        if (plan.dynamic_pool_bytes == 0u) {
            plan.dynamic_pool_bytes = plan.planned_dynamic_pool_mib * kBytesPerMib;
        }
    }

    plan.planned_vision_extra_mib = 0u;
    if (ov.has_mmproj) {
        const uint64_t full_vis_mib =
            (ov.mmproj_bytes > 0u)
                ? (((ov.mmproj_bytes + kBytesPerMib - 1u) / kBytesPerMib) + 160u)
                : 2048u;
        const uint64_t stream_vis_mib = std::min<uint64_t>(full_vis_mib, 320u);
        const uint64_t pre_vis_mib =
            plan.planned_static_weights_mib + plan.planned_state_kv_mib +
            plan.planned_scratch_mib + plan.planned_dynamic_pool_mib +
            plan.planned_lora_mib;
        const uint64_t safety_mib = hw.is_windows ? 128u : 256u;
        if (plan.planned_vram_budget_mib == 0u) {
            if (!plan.mmproj_lazy_gpu) {
                plan.planned_vision_extra_mib = full_vis_mib;
            } else if (plan.planned_dynamic_pool_mib < stream_vis_mib) {
                plan.planned_vision_extra_mib = stream_vis_mib - plan.planned_dynamic_pool_mib;
            } else {
                plan.planned_vision_extra_mib = 0u;
            }
        } else {
            const uint64_t cap_mib = (plan.planned_vram_budget_mib > safety_mib)
                                         ? (plan.planned_vram_budget_mib - safety_mib)
                                         : 0u;
            const uint64_t headroom_mib = (cap_mib > pre_vis_mib) ? (cap_mib - pre_vis_mib) : 0u;
            if (!plan.mmproj_lazy_gpu && headroom_mib >= full_vis_mib) {
                plan.planned_vision_extra_mib = full_vis_mib;
            } else if (plan.planned_dynamic_pool_mib >= stream_vis_mib) {
                plan.planned_vision_extra_mib = 0u;
            } else if ((stream_vis_mib - plan.planned_dynamic_pool_mib) <= headroom_mib) {
                plan.planned_vision_extra_mib = stream_vis_mib - plan.planned_dynamic_pool_mib;
            } else {
                plan.planned_vision_extra_mib = 0u;
            }
        }
    }

    plan.planned_total_vram_mib =
        plan.planned_static_weights_mib +
        plan.planned_state_kv_mib +
        plan.planned_scratch_mib +
        plan.planned_dynamic_pool_mib +
        plan.planned_vision_extra_mib +
        plan.planned_lora_mib;
}

} // namespace

std::string_view setting_source_name(SettingSource src) noexcept {
    switch (src) {
        case SettingSource::Default:      return "default";
        case SettingSource::Autopilot:    return "autopilot";
        case SettingSource::TunedProfile: return "tuned-profile";
        case SettingSource::Env:          return "env";
        case SettingSource::Cli:          return "cli";
    }
    return "default";
}

std::string_view kv_dtype_name(KvDtype dt) noexcept {
    switch (dt) {
        case KvDtype::F16: return "f16";
        case KvDtype::Fp8: return "fp8";
        case KvDtype::Q8:  return "q8";
        case KvDtype::Q6:  return "q6";
        case KvDtype::Q5:  return "q5";
        case KvDtype::Q4:  return "q4";
    }
    return "q8";
}

std::optional<KvDtype> parse_kv_dtype(std::string_view name) noexcept {
    struct Entry {
        std::string_view token;
        KvDtype          dtype;
    };
    static constexpr Entry kTable[] = {
        {"f16", KvDtype::F16}, {"fp16", KvDtype::F16},
        {"fp8", KvDtype::Fp8}, {"f8_e4m3", KvDtype::Fp8}, {"fp8_e4m3", KvDtype::Fp8}, {"e4m3", KvDtype::Fp8},
        {"q8",  KvDtype::Q8},  {"q8_0", KvDtype::Q8},
        {"q6",  KvDtype::Q6},  {"q6_0", KvDtype::Q6}, {"q6_k", KvDtype::Q6},
        {"q5",  KvDtype::Q5},  {"q5_0", KvDtype::Q5},
        {"q4",  KvDtype::Q4},  {"q4_0", KvDtype::Q4},
    };
    const std::string low = to_lower_ascii(name);
    for (const auto& e : kTable) {
        if (low == e.token) {
            return e.dtype;
        }
    }
    return std::nullopt;
}

std::string_view host_arena_mode_name(HostArenaMode mode) noexcept {
    switch (mode) {
        case HostArenaMode::AllVram:          return "ALL_VRAM";
        case HostArenaMode::DenseHostStream:  return "DENSE_HOST_STREAM";
        case HostArenaMode::LinuxPinAll:      return "LINUX_PIN_ALL";
        case HostArenaMode::LinuxPartialLru:  return "LINUX_PARTIAL_LRU";
        case HostArenaMode::WinPageCache:     return "WIN_PAGE_CACHE";
        case HostArenaMode::WinDirectIoArena: return "WIN_DIRECT_IO_ARENA";
    }
    return "ALL_VRAM";
}

std::string_view allreduce_transport_name(AllReduceTransport t) noexcept {
    switch (t) {
        case AllReduceTransport::None:         return "none";
        case AllReduceTransport::Bar1P2p:      return "bar1_p2p";
        case AllReduceTransport::CoherentHost: return "coherent_host";
    }
    return "none";
}

ModelSupportTier classify_model_architecture(std::string_view arch) noexcept {
    static constexpr std::string_view kFlagships[] = {
        "muse-glimmer", "nemotron_h_moe", "nemochonk", "qwen4exp", "hy_v4_flash",
    };
    for (auto a : kFlagships) {
        if (arch == a) return ModelSupportTier::NativeFlagship;
    }
    static constexpr std::string_view kGeneric[] = {
        "llama", "qwen2", "qwen3", "mistral",
    };
    for (auto a : kGeneric) {
        if (arch == a) return ModelSupportTier::GenericDense;
    }
    return ModelSupportTier::Unsupported;
}

std::optional<TpDraftShardMode> parse_tp_draft_shard_mode(std::string_view value) noexcept {
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.front()))) {
        value.remove_prefix(1);
    }
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back()))) {
        value.remove_suffix(1);
    }
    if (value.empty()) {
        return std::nullopt;
    }
    if (to_lower_ascii(value) == "auto") {
        return TpDraftShardMode::Auto;
    }
    bool b = false;
    if (parse_bool_token(value, b)) {
        return b ? TpDraftShardMode::On : TpDraftShardMode::Off;
    }
    return std::nullopt;
}

bool should_auto_tp_shard_drafter(int32_t world_size, uint32_t drafter_n_layers) noexcept {
    return (world_size >= 2) && (drafter_n_layers >= kTpDraftShardMinLayers);
}

std::optional<Gfx12NativeWmmaMode> parse_gfx12_native_wmma_mode(std::string_view value) noexcept {
    auto m = parse_tp_draft_shard_mode(value);
    if (!m.has_value()) {
        return std::nullopt;
    }
    if (*m == TpDraftShardMode::Auto) {
        return Gfx12NativeWmmaMode::Auto;
    }
    return (*m == TpDraftShardMode::On) ? Gfx12NativeWmmaMode::On : Gfx12NativeWmmaMode::Off;
}

std::optional<Gfx12TiledActMode> parse_gfx12_tiled_act_mode(std::string_view value) noexcept {
    auto m = parse_tp_draft_shard_mode(value);
    if (!m.has_value()) {
        return std::nullopt;
    }
    if (*m == TpDraftShardMode::Auto) {
        return Gfx12TiledActMode::Auto;
    }
    return (*m == TpDraftShardMode::On) ? Gfx12TiledActMode::On : Gfx12TiledActMode::Off;
}

bool should_auto_gfx12_native_wmma(const std::vector<RankPlan>& ranks) noexcept {
    for (const auto& r : ranks) {
        if (r.arch == GpuArch::Gfx12) {
            return true;
        }
    }
    return false;
}

bool should_auto_gfx12_tiled_act(const std::vector<RankPlan>& ranks, bool gfx12_native_wmma) noexcept {
    return gfx12_native_wmma && should_auto_gfx12_native_wmma(ranks);
}

std::optional<ParsedTpEnv> parse_valinor_tp_env(std::string_view value) noexcept {
    // Trim ASCII whitespace
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.front()))) {
        value.remove_prefix(1);
    }
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back()))) {
        value.remove_suffix(1);
    }
    if (value.empty()) {
        return std::nullopt;
    }

    bool b = false;
    if (parse_bool_token(value, b)) {
        ParsedTpEnv out{};
        out.enabled = b;
        if (!b) {
            out.explicit_world_size = 1;
        }
        return out;
    }

    // Parse strict positive integer N >= 2 (reject trailing garbage or overflow).
    uint64_t acc = 0;
    for (char c : value) {
        if (c < '0' || c > '9') {
            return std::nullopt;
        }
        const uint64_t digit = static_cast<uint64_t>(c - '0');
        if (acc > 1000000ULL) {
            return std::nullopt;
        }
        acc = acc * 10ULL + digit;
    }
    if (acc == 0ULL) {
        return ParsedTpEnv{false, 1};
    }
    if (acc == 1ULL) {
        return ParsedTpEnv{true, std::nullopt};
    }
    if (acc > 64ULL) {
        return std::nullopt;
    }
    return ParsedTpEnv{true, static_cast<int32_t>(acc)};
}

bool apply_autopilot_draft_decision(
    const AutopilotPlan& plan,
    std::filesystem::path& draft_path) noexcept {
    if (plan.active && plan.supported && plan.draft_kind == DraftKind::None && !draft_path.empty()) {
        draft_path.clear();
        return true;
    }
    return false;
}

UserOverrides parse_user_overrides(const std::vector<std::string>& args, const IEnvProvider& env) {
    UserOverrides ov;

    auto env_i32 = [&](std::string_view name, std::optional<int32_t>& dst, SettingSource* src = nullptr) {
        if (env.is_set(name)) {
            dst = static_cast<int32_t>(env.get_int(name, 0));
            if (src) *src = SettingSource::Env;
        }
    };
    auto env_i64 = [&](std::string_view name, std::optional<int64_t>& dst, SettingSource& src) {
        if (env.is_set(name)) {
            dst = env.get_int(name, 0);
            src = SettingSource::Env;
        }
    };
    auto env_bool = [&](std::string_view name, std::optional<bool>& dst, SettingSource* src = nullptr) {
        if (env.is_set(name)) {
            dst = env.get_bool(name, false);
            if (src) *src = SettingSource::Env;
        }
    };
    auto env_f64 = [&](std::string_view name, std::optional<double>& dst, SettingSource& src) {
        if (auto v = env.get(name); v.has_value()) {
            double d = 0.0;
            if (parse_f64_token(*v, d)) {
                dst = d;
                src = SettingSource::Env;
            }
        }
    };
    auto env_kv = [&](std::string_view name, std::optional<KvDtype>& dst, SettingSource& src) {
        if (auto v = env.get(name); v.has_value()) {
            if (auto dt = parse_kv_dtype(*v); dt.has_value()) {
                dst = *dt;
                src = SettingSource::Env;
            }
        }
    };

    // 1. Environment variables first (lower precedence than CLI).
    env_bool("VALINOR_AUTO", ov.auto_enabled);
    if (auto vtp = env.get("VALINOR_TP"); vtp.has_value()) {
        if (auto parsed = parse_valinor_tp_env(*vtp); parsed.has_value()) {
            ov.tp_enabled = parsed->enabled;
            if (parsed->explicit_world_size.has_value()) {
                ov.tp_world_size = *parsed->explicit_world_size;
            }
            ov.src_tp = SettingSource::Env;
        }
    }
    env_i32("VALINOR_TP_SIZE", ov.tp_world_size, &ov.src_tp);
    env_bool("VALINOR_TP_SAME_GPU", ov.tp_same_gpu, &ov.src_tp);
    env_i32("VALINOR_CTX_SIZE", ov.n_ctx, &ov.src_ctx);
    env_i32("VALINOR_BATCH_SIZE", ov.n_batch, &ov.src_batch);
    env_i32("VALINOR_UBATCH_SIZE", ov.n_ubatch, &ov.src_ubatch);
    env_kv("VALINOR_KV_K", ov.kv_k_dtype, ov.src_kv_k);
    env_kv("VALINOR_KV_V", ov.kv_v_dtype, ov.src_kv_v);
    env_i32("VALINOR_PARALLEL", ov.parallel_slots, &ov.src_parallel);
    env_i64("VALINOR_ARENA_MARGIN_MB", ov.arena_margin_mib, ov.src_margin);
    env_i64("VALINOR_CACHE_RAM", ov.cache_ram_mib, ov.src_cache_ram);
    env_i64("VALINOR_CACHE_DISK", ov.cache_disk_mib, ov.src_cache_disk);
    env_bool("VALINOR_PLE_RAM", ov.ple_in_ram, &ov.src_ple_ram);
    env_bool("VALINOR_KV_HOST_SPARSE", ov.kv_host_sparse, &ov.src_host_sparse);
    env_bool("VALINOR_UBATCH_FIT_NKV", ov.ubatch_fit_nkv, &ov.src_ubatch_fit);
    env_bool("VALINOR_SPEC_SKIP_PREFILL_TAPS", ov.spec_skip_prefill_taps, &ov.src_skip_taps);
    env_i32("VALINOR_SPEC_PREFILL_EVICT", ov.spec_prefill_evict_tokens, &ov.src_spec_evict);
    env_bool("VALINOR_MMPROJ_LAZY_GPU", ov.mmproj_lazy_gpu, &ov.src_mmproj_lazy);
    env_bool("VALINOR_DENSE_HOST_STREAM", ov.dense_host_stream, &ov.src_dense_host_stream);
    env_bool("VALINOR_HOST_EMBED", ov.host_embed, &ov.src_host_embed);
    env_bool("VALINOR_HOST_DRAFTER_FC", ov.host_drafter_fc, &ov.src_host_drafter_fc);
    if (env.is_set("VALINOR_OVERFLOW_FFN_LAYERS")) {
        const int64_t v = env.get_int("VALINOR_OVERFLOW_FFN_LAYERS", -1);
        if (v >= 0) {
            ov.overflow_ffn_layers = static_cast<uint32_t>(v);
            ov.src_overflow_ffn    = SettingSource::Env;
        }
    }
    env_i32("VALINOR_DRAFT_N_MAX", ov.draft_n_max, &ov.src_draft_n_max);
    env_f64("VALINOR_TREE_ALPHA", ov.tree_alpha, ov.src_tree_alpha);
    env_f64("VALINOR_TREE_MIN_P", ov.tree_min_p, ov.src_tree_min_p);
    env_i32("VALINOR_SUFFIX_DEPTH", ov.suffix_lookup_depth, &ov.src_suffix_depth);
    env_i32("VALINOR_GEMM_SPLIT_K", ov.gemm_split_k, &ov.src_gemm_split_k);
    env_i32("VALINOR_TP_Q8_PREFILL_THRESHOLD", ov.tp_q8_prefill_threshold, &ov.src_tp_q8_prefill_threshold);
    if (auto vds = env.get("VALINOR_TP_DRAFT_SHARD"); vds.has_value()) {
        if (auto m = parse_tp_draft_shard_mode(*vds); m.has_value()) {
            if (*m == TpDraftShardMode::Auto) {
                ov.tp_draft_shard     = std::nullopt;
                ov.src_tp_draft_shard = SettingSource::Default;
            } else {
                ov.tp_draft_shard     = (*m == TpDraftShardMode::On);
                ov.src_tp_draft_shard = SettingSource::Env;
            }
        }
    }
    if (auto vgw = env.get("VALINOR_GFX12_NATIVE_WMMA"); vgw.has_value()) {
        if (auto m = parse_gfx12_native_wmma_mode(*vgw); m.has_value()) {
            if (*m == Gfx12NativeWmmaMode::Auto) {
                ov.gfx12_native_wmma     = std::nullopt;
                ov.src_gfx12_native_wmma = SettingSource::Default;
            } else {
                ov.gfx12_native_wmma     = (*m == Gfx12NativeWmmaMode::On);
                ov.src_gfx12_native_wmma = SettingSource::Env;
            }
        }
    }
    if (auto vta = env.get("VALINOR_GFX12_TILED_ACT"); vta.has_value()) {
        if (auto m = parse_gfx12_tiled_act_mode(*vta); m.has_value()) {
            if (*m == Gfx12TiledActMode::Auto) {
                ov.gfx12_tiled_act     = std::nullopt;
                ov.src_gfx12_tiled_act = SettingSource::Default;
            } else {
                ov.gfx12_tiled_act     = (*m == Gfx12TiledActMode::On);
                ov.src_gfx12_tiled_act = SettingSource::Env;
            }
        }
    }
    env_i32("VALINOR_MOE_TAIL_SKIP", ov.moe_tail_skip, &ov.src_tail_skip);
    env_i32("VALINOR_LOOP_COUNT", ov.loop_count);

    // 2. CLI arguments override environment variables.
    for (size_t i = 0; i < args.size(); ++i) {
        std::string key = args[i];
        std::optional<std::string> eq_val;
        if (const size_t eq = key.find('='); eq != std::string::npos) {
            eq_val = key.substr(eq + 1);
            key    = key.substr(0, eq);
        }

        auto take_value = [&]() -> std::optional<std::string> {
            if (eq_val.has_value()) {
                return eq_val;
            }
            if (i + 1 < args.size()) {
                return args[++i];
            }
            return std::nullopt;
        };

        auto take_i64 = [&](int64_t min_val) -> std::optional<int64_t> {
            auto v = take_value();
            int64_t n = 0;
            if (v.has_value() && parse_i64_token(*v, n) && n >= min_val) {
                return n;
            }
            return std::nullopt;
        };

        auto cli_i32 = [&](int64_t min_val, std::optional<int32_t>& dst, SettingSource* src = nullptr) {
            if (auto n = take_i64(min_val); n.has_value()) {
                dst = static_cast<int32_t>(*n);
                if (src) *src = SettingSource::Cli;
            }
        };
        auto cli_i64 = [&](int64_t min_val, std::optional<int64_t>& dst, SettingSource& src) {
            if (auto n = take_i64(min_val); n.has_value()) {
                dst = *n;
                src = SettingSource::Cli;
            }
        };
        auto cli_f64 = [&](double min_val, std::optional<double>& dst, SettingSource& src) {
            if (auto v = take_value(); v.has_value()) {
                double d = 0.0;
                if (parse_f64_token(*v, d) && d >= min_val) {
                    dst = d;
                    src = SettingSource::Cli;
                }
            }
        };
        auto cli_kv = [&](std::optional<KvDtype>& dst, SettingSource& src) {
            if (auto v = take_value(); v.has_value()) {
                if (auto dt = parse_kv_dtype(*v); dt.has_value()) {
                    dst = *dt;
                    src = SettingSource::Cli;
                }
            }
        };

        if (key == "--valinor-auto") {
            bool b = true;
            if (auto v = take_value(); v.has_value() && parse_bool_token(*v, b)) {
                ov.auto_enabled = b;
            }
        } else if (key == "--no-valinor-auto") {
            ov.auto_enabled = false;
        } else if (key == "--valinor-auto-dry-run") {
            ov.dry_run = true;
        } else if (key == "--valinor-auto-dry-run-json") {
            ov.dry_run      = true;
            ov.dry_run_json = true;
        } else if (key == "--ignore-busy") {
            ov.ignore_busy_gpus = true;
        } else if (key == "--tp-size" || key == "--tp") {
            if (auto n = take_i64(1); n.has_value()) {
                ov.tp_world_size = static_cast<int32_t>(*n);
                ov.tp_enabled    = (*n > 1);
                ov.src_tp        = SettingSource::Cli;
            }
        } else if (key == "--tp-same-gpu") {
            ov.tp_same_gpu = true;
            ov.tp_enabled  = true;
            ov.src_tp      = SettingSource::Cli;
        } else if (key == "--tp-same-gpu-ranks") {
            if (auto n = take_i64(2); n.has_value()) {
                ov.tp_same_gpu       = true;
                ov.tp_same_gpu_ranks = static_cast<int32_t>(*n);
                ov.tp_enabled        = true;
                ov.src_tp            = SettingSource::Cli;
            }
        } else if (key == "-sm" || key == "--split-mode") {
            if (auto v = take_value(); v.has_value() && to_lower_ascii(*v) == "layer") {
                ov.layer_split_explicit = true;
                ov.tp_enabled           = false;
                ov.src_tp               = SettingSource::Cli;
            }
        } else if (key == "-c" || key == "--ctx-size" || key == "--ctx") {
            cli_i32(1, ov.n_ctx, &ov.src_ctx);
        } else if (key == "-b" || key == "--batch-size") {
            cli_i32(1, ov.n_batch, &ov.src_batch);
        } else if (key == "-ub" || key == "--ubatch-size") {
            cli_i32(1, ov.n_ubatch, &ov.src_ubatch);
        } else if (key == "-ctk" || key == "--cache-type-k" || key == "--kv-k") {
            cli_kv(ov.kv_k_dtype, ov.src_kv_k);
        } else if (key == "-ctv" || key == "--cache-type-v" || key == "--kv-v") {
            cli_kv(ov.kv_v_dtype, ov.src_kv_v);
        } else if (key == "-np" || key == "--parallel") {
            cli_i32(1, ov.parallel_slots, &ov.src_parallel);
        } else if (key == "--arena-margin-mib") {
            cli_i64(0, ov.arena_margin_mib, ov.src_margin);
        } else if (key == "--cache-ram") {
            cli_i64(0, ov.cache_ram_mib, ov.src_cache_ram);
        } else if (key == "--no-cache-ram") {
            ov.cache_ram_mib = 0;
            ov.src_cache_ram = SettingSource::Cli;
        } else if (key == "--cache-disk") {
            cli_i64(0, ov.cache_disk_mib, ov.src_cache_disk);
        } else if (key == "--no-cache-disk") {
            ov.cache_disk_mib = 0;
            ov.src_cache_disk = SettingSource::Cli;
        } else if (key == "--ple-ram" || key == "--no-ple-ram") {
            ov.ple_in_ram  = (key == "--ple-ram");
            ov.src_ple_ram = SettingSource::Cli;
        } else if (key == "--kv-host-sparse" || key == "--no-kv-host-sparse") {
            ov.kv_host_sparse  = (key == "--kv-host-sparse");
            ov.src_host_sparse = SettingSource::Cli;
        } else if (key == "--ubatch-fit-nkv" || key == "--no-ubatch-fit-nkv") {
            ov.ubatch_fit_nkv = (key == "--ubatch-fit-nkv");
            ov.src_ubatch_fit = SettingSource::Cli;
        } else if (key == "--spec-skip-prefill-taps" || key == "--no-spec-skip-prefill-taps") {
            ov.spec_skip_prefill_taps = (key == "--spec-skip-prefill-taps");
            ov.src_skip_taps          = SettingSource::Cli;
        } else if (key == "--spec-prefill-evict") {
            cli_i32(0, ov.spec_prefill_evict_tokens, &ov.src_spec_evict);
        } else if (key == "--mmproj-lazy-gpu" || key == "--no-mmproj-lazy-gpu") {
            ov.mmproj_lazy_gpu = (key == "--mmproj-lazy-gpu");
            ov.src_mmproj_lazy = SettingSource::Cli;
        } else if (key == "--mmproj-gpu-ttl") {
            cli_i32(0, ov.mmproj_gpu_ttl_sec);
        } else if (key == "--dense-host-stream" || key == "--no-dense-host-stream") {
            ov.dense_host_stream     = (key == "--dense-host-stream");
            ov.src_dense_host_stream = SettingSource::Cli;
        } else if (key == "--host-embed" || key == "--no-host-embed") {
            ov.host_embed     = (key == "--host-embed");
            ov.src_host_embed = SettingSource::Cli;
        } else if (key == "--host-drafter-fc" || key == "--no-host-drafter-fc") {
            ov.host_drafter_fc     = (key == "--host-drafter-fc");
            ov.src_host_drafter_fc = SettingSource::Cli;
        } else if (key == "--overflow-ffn-layers") {
            if (auto n = take_i64(0); n.has_value()) {
                ov.overflow_ffn_layers = static_cast<uint32_t>(*n);
                ov.src_overflow_ffn    = SettingSource::Cli;
            }
        } else if (key == "--spec-draft-n-max") {
            cli_i32(0, ov.draft_n_max, &ov.src_draft_n_max);
        } else if (key == "--tree-alpha") {
            cli_f64(0.0, ov.tree_alpha, ov.src_tree_alpha);
        } else if (key == "--tree-min-p") {
            cli_f64(0.0, ov.tree_min_p, ov.src_tree_min_p);
        } else if (key == "--suffix-depth") {
            cli_i32(0, ov.suffix_lookup_depth, &ov.src_suffix_depth);
        } else if (key == "--no-suffix-draft") {
            ov.suffix_lookup_depth = 0;
            ov.src_suffix_depth    = SettingSource::Cli;
        } else if (key == "--gemm-split-k") {
            cli_i32(0, ov.gemm_split_k, &ov.src_gemm_split_k);
        } else if (key == "--tp-q8-prefill-threshold") {
            cli_i32(0, ov.tp_q8_prefill_threshold, &ov.src_tp_q8_prefill_threshold);
        } else if (key == "--tp-draft-shard") {
            if (auto v = take_value(); v.has_value()) {
                if (auto m = parse_tp_draft_shard_mode(*v); m.has_value()) {
                    if (*m == TpDraftShardMode::Auto) {
                        ov.tp_draft_shard     = std::nullopt;
                        ov.src_tp_draft_shard = SettingSource::Default;
                    } else {
                        ov.tp_draft_shard     = (*m == TpDraftShardMode::On);
                        ov.src_tp_draft_shard = SettingSource::Cli;
                    }
                }
            }
        } else if (key == "--no-tp-draft-shard") {
            ov.tp_draft_shard     = false;
            ov.src_tp_draft_shard = SettingSource::Cli;
        } else if (key == "--gfx12-native-wmma") {
            if (auto v = take_value(); v.has_value()) {
                if (auto m = parse_gfx12_native_wmma_mode(*v); m.has_value()) {
                    if (*m == Gfx12NativeWmmaMode::Auto) {
                        ov.gfx12_native_wmma     = std::nullopt;
                        ov.src_gfx12_native_wmma = SettingSource::Default;
                    } else {
                        ov.gfx12_native_wmma     = (*m == Gfx12NativeWmmaMode::On);
                        ov.src_gfx12_native_wmma = SettingSource::Cli;
                    }
                }
            }
        } else if (key == "--no-gfx12-native-wmma") {
            ov.gfx12_native_wmma     = false;
            ov.src_gfx12_native_wmma = SettingSource::Cli;
        } else if (key == "--gfx12-tiled-act") {
            if (auto v = take_value(); v.has_value()) {
                if (auto m = parse_gfx12_tiled_act_mode(*v); m.has_value()) {
                    if (*m == Gfx12TiledActMode::Auto) {
                        ov.gfx12_tiled_act     = std::nullopt;
                        ov.src_gfx12_tiled_act = SettingSource::Default;
                    } else {
                        ov.gfx12_tiled_act     = (*m == Gfx12TiledActMode::On);
                        ov.src_gfx12_tiled_act = SettingSource::Cli;
                    }
                }
            }
        } else if (key == "--no-gfx12-tiled-act") {
            ov.gfx12_tiled_act     = false;
            ov.src_gfx12_tiled_act = SettingSource::Cli;
        } else if (key == "--moe-tail-skip") {
            cli_i32(0, ov.moe_tail_skip, &ov.src_tail_skip);
        } else if (key == "--loop-count") {
            cli_i32(1, ov.loop_count);
        }
    }

    return ov;
}

std::string compute_tuned_profile_key(
    const std::string& hardware_signature,
    uint64_t model_header_hash,
    uint64_t drafter_header_hash) {
    std::ostringstream oss;
    oss << hardware_signature
        << "_m" << std::hex << std::setfill('0') << std::setw(16) << model_header_hash
        << "_d" << std::setw(16) << drafter_header_hash;
    return oss.str();
}

std::filesystem::path tuned_profile_path(
    const std::filesystem::path& config_dir,
    const std::string& hardware_signature) {
    return config_dir / "tuned-profiles" / (hardware_signature + ".json");
}

std::filesystem::path tuned_profile_path(
    const std::filesystem::path& config_dir,
    const std::string& hardware_signature,
    uint64_t model_header_hash,
    uint64_t drafter_header_hash) {
    return config_dir / "tuned-profiles" /
           (compute_tuned_profile_key(hardware_signature, model_header_hash, drafter_header_hash) + ".json");
}

std::filesystem::path default_config_dir(const IEnvProvider& env) {
    if (auto v = env.get("VALINOR_CONFIG_DIR"); v.has_value() && !v->empty()) {
        return std::filesystem::path(*v);
    }
    if (auto v = env.get("XDG_CONFIG_HOME"); v.has_value() && !v->empty()) {
        return std::filesystem::path(*v) / "valinor";
    }
    if (auto v = env.get("LOCALAPPDATA"); v.has_value() && !v->empty()) {
        return std::filesystem::path(*v) / "Valinor";
    }
    if (auto v = env.get("HOME"); v.has_value() && !v->empty()) {
        return std::filesystem::path(*v) / ".config" / "valinor";
    }
    return std::filesystem::path(".valinor");
}

std::filesystem::path default_data_dir(const IEnvProvider& env) {
    if (auto v = env.get("VALINOR_DATA_DIR"); v.has_value() && !v->empty()) {
        return std::filesystem::path(*v);
    }
    if (auto v = env.get("XDG_DATA_HOME"); v.has_value() && !v->empty()) {
        return std::filesystem::path(*v) / "valinor";
    }
    if (auto v = env.get("LOCALAPPDATA"); v.has_value() && !v->empty()) {
        return std::filesystem::path(*v) / "Valinor";
    }
    if (auto v = env.get("HOME"); v.has_value() && !v->empty()) {
        return std::filesystem::path(*v) / ".local" / "share" / "valinor";
    }
    return std::filesystem::path(".valinor");
}

Result<TunedProfile> load_tuned_profile(
    const std::filesystem::path& path,
    const IFileSystem* fs_ptr) {
    RealFileSystem real_fs;
    const IFileSystem& fs = fs_ptr ? *fs_ptr : real_fs;

    auto raw = fs.read_all(path);
    if (!raw.ok()) {
        return raw.status();
    }
    const std::string_view sv(reinterpret_cast<const char*>(raw.value().data()), raw.value().size());
    nlohmann::json j = nlohmann::json::parse(sv.begin(), sv.end(), nullptr, false);
    if (j.is_discarded() || !j.is_object() || !j.contains("hardware_signature")) {
        return Status::Error(ErrorCode::CorruptFormat, "invalid tuned profile JSON");
    }

    TunedProfile tp;
    tp.hardware_signature  = j["hardware_signature"].get<std::string>();
    tp.model_header_hash   = j.value("model_header_hash", uint64_t{0});
    tp.drafter_header_hash = j.value("drafter_header_hash", uint64_t{0});

    auto read_opt_i32 = [&](const char* key, std::optional<int32_t>& dst) {
        if (auto it = j.find(key); it != j.end() && it->is_number_integer()) {
            dst = it->get<int32_t>();
        }
    };
    auto read_opt_f64 = [&](const char* key, std::optional<double>& dst) {
        if (auto it = j.find(key); it != j.end() && it->is_number()) {
            dst = it->get<double>();
        }
    };
    auto read_vec_f64 = [&](const char* key, std::vector<double>& dst) {
        if (auto it = j.find(key); it != j.end() && it->is_array()) {
            for (const auto& elem : *it) {
                if (elem.is_number()) dst.push_back(elem.get<double>());
            }
        }
    };

    read_opt_i32("n_batch", tp.n_batch);
    read_opt_i32("n_ubatch", tp.n_ubatch);
    read_opt_i32("draft_n_max", tp.draft_n_max);
    read_opt_f64("tree_alpha", tp.tree_alpha);
    read_opt_f64("tree_min_p", tp.tree_min_p);
    read_opt_i32("suffix_lookup_depth", tp.suffix_lookup_depth);
    read_opt_i32("gemm_split_k", tp.gemm_split_k);
    read_opt_i32("tp_q8_prefill_threshold", tp.tp_q8_prefill_threshold);
    if (auto it = j.find("tp_draft_shard"); it != j.end() && it->is_boolean()) {
        tp.tp_draft_shard = it->get<bool>();
    }
    read_opt_i32("moe_tail_skip", tp.moe_tail_skip);
    read_vec_f64("shard_weights", tp.shard_weights);
    read_vec_f64("expert_pcts", tp.expert_pcts);
    tp.model_name          = j.value("model_name", std::string{});
    tp.baseline_decode_tps = j.value("baseline_decode_tps", 0.0);
    tp.tuned_decode_tps    = j.value("tuned_decode_tps", 0.0);
    tp.speedup_pct         = j.value("speedup_pct", 0.0);
    return tp;
}

Status save_tuned_profile(
    const std::filesystem::path& path,
    const TunedProfile& profile,
    const IFileSystem* fs_ptr) {
    RealFileSystem real_fs;
    const IFileSystem& fs = fs_ptr ? *fs_ptr : real_fs;

    if (Status st = fs.create_directories(path.parent_path()); !st.ok()) {
        return st;
    }

    nlohmann::json j;
    j["hardware_signature"]  = profile.hardware_signature;
    j["model_header_hash"]   = profile.model_header_hash;
    j["drafter_header_hash"] = profile.drafter_header_hash;
    if (profile.n_batch.has_value())             j["n_batch"]             = *profile.n_batch;
    if (profile.n_ubatch.has_value())            j["n_ubatch"]            = *profile.n_ubatch;
    if (profile.draft_n_max.has_value())         j["draft_n_max"]         = *profile.draft_n_max;
    if (profile.tree_alpha.has_value())          j["tree_alpha"]          = *profile.tree_alpha;
    if (profile.tree_min_p.has_value())          j["tree_min_p"]          = *profile.tree_min_p;
    if (profile.suffix_lookup_depth.has_value()) j["suffix_lookup_depth"] = *profile.suffix_lookup_depth;
    if (profile.gemm_split_k.has_value())        j["gemm_split_k"]        = *profile.gemm_split_k;
    if (profile.tp_q8_prefill_threshold.has_value()) j["tp_q8_prefill_threshold"] = *profile.tp_q8_prefill_threshold;
    if (profile.tp_draft_shard.has_value())      j["tp_draft_shard"]      = *profile.tp_draft_shard;
    if (profile.moe_tail_skip.has_value())       j["moe_tail_skip"]       = *profile.moe_tail_skip;
    if (!profile.shard_weights.empty())          j["shard_weights"]       = profile.shard_weights;
    if (!profile.expert_pcts.empty())            j["expert_pcts"]         = profile.expert_pcts;
    if (!profile.model_name.empty())             j["model_name"]          = profile.model_name;
    if (profile.baseline_decode_tps > 0.0)       j["baseline_decode_tps"] = profile.baseline_decode_tps;
    if (profile.tuned_decode_tps > 0.0)          j["tuned_decode_tps"]    = profile.tuned_decode_tps;
    if (profile.speedup_pct != 0.0)              j["speedup_pct"]         = profile.speedup_pct;

    const std::string text = j.dump(2);
    return fs.write_all(path, std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(text.data()), text.size()));
}

AutopilotPlan plan_autopilot(const AutopilotInput& input, const IFileSystem* fs_ptr) {
    AutopilotPlan plan;
    const auto& hw    = input.hw;
    const auto& model = input.model;
    const auto& ov    = input.overrides;

    plan.hardware_signature = compute_hardware_signature(hw);
    plan.model_tier         = classify_model_architecture(model.architecture);
    plan.draft_kind         = input.drafter.has_value() ? input.drafter->draft_kind : DraftKind::None;
    plan.loop_count         = ov.loop_count.value_or(model.has_loop_metadata ? static_cast<int32_t>(model.loop_default_count) : 1);
    const uint64_t lora_mib   = compute_planned_lora_mib(input.lora_weights_bytes);
    const double   lora_mib_d = static_cast<double>(lora_mib);
    plan.planned_lora_mib     = lora_mib;

    // 1. Validate architecture & quantization compatibility (always enforced for Valinor Native).
    if (plan.model_tier == ModelSupportTier::Unsupported) {
        plan.supported     = false;
        plan.reject_reason = "Unsupported model architecture '" + model.architecture +
                             "' for Valinor Native (supported: muse-glimmer, nemotron_h_moe, nemochonk, qwen4exp, hy_v4_flash, llama, qwen2, qwen3, mistral); "
                             "Fix: use a supported architecture or select Valinor Classic in valinor-launcher";
        return plan;
    }

    if (model.has_dropped_legacy_quants()) {
        std::string names;
        for (size_t i = 0; i < model.dropped_legacy_quants.size(); ++i) {
            if (i > 0) names += ", ";
            names += std::string(get_quant_type_info(model.dropped_legacy_quants[i]).name);
        }
        plan.supported     = false;
        plan.reject_reason = "Model contains dropped legacy quantization format(s) [" + names +
                             "] which are not supported by Valinor Native (ADR-0008); "
                             "Fix: switch to a modern Tier-A quant (Q4_K_M, IQ4_KS, IQ3_S, Q8_0, BF16) or select Valinor Classic in valinor-launcher";
        return plan;
    }

    // 2. Filter candidate free GPUs and classify unsupported RDNA 2 / busy / iGPU hardware.
    std::vector<GpuDeviceInfo> free_supported_gpus;
    std::vector<std::string>   rdna2_details;
    std::vector<std::string>   busy_details;
    std::vector<std::string>   unaccess_details;
    std::vector<std::string>   igpu_details;

    auto fmt_gpu_brief = [](const GpuDeviceInfo& g) -> std::string {
        const std::string gname = g.name.empty() ? std::string(gpu_arch_name(g.arch)) : g.name;
        std::string s = "GPU " + std::to_string(g.rocm_ordinal) + " (" + gname + ", " +
                        std::to_string(g.vram_free_mib) + "/" + std::to_string(g.vram_total_mib) + " MiB free";
        if (g.drm_render_minor >= 0) {
            s += ", /dev/dri/renderD" + std::to_string(g.drm_render_minor);
        }
        s += ")";
        return s;
    };

    for (const auto& g_raw : hw.gpus) {
        if (!g_raw.render_accessible) {
            unaccess_details.push_back(fmt_gpu_brief(g_raw));
            continue;
        }
        if (g_raw.arch == GpuArch::Gfx103 && (g_raw.is_discrete || g_raw.vram_total_mib >= 7168)) {
            rdna2_details.push_back(fmt_gpu_brief(g_raw));
            continue;
        }
        if (!g_raw.is_discrete && !g_raw.is_unified) {
            igpu_details.push_back(fmt_gpu_brief(g_raw));
            continue;
        }
        if (!is_m1_supported_gpu_arch(g_raw.arch)) {
            continue;
        }
        GpuDeviceInfo g = g_raw;
        if (ov.ignore_busy_gpus) {
            if (hw.is_windows) {
                // Under WDDM, a secondary dry-run process sees a shrunk DXGI Local.Budget
                // (e.g. 12,540 MiB = 77.5% on a busy 16,191 MiB RX 9070 XT). Restore the
                // idle DXGI budget estimate unconditionally (16,191 - 772 = 15,419 MiB).
                const uint64_t win_reserve =
                    std::min<uint64_t>(772u, std::max<uint64_t>(512u, g.vram_total_mib / 20u));
                const uint64_t idle_win_budget =
                    (g.vram_total_mib > 1024u) ? (g.vram_total_mib - win_reserve) : g.vram_total_mib;
                g.vram_budget_mib = std::max(g.vram_budget_mib, idle_win_budget);
                g.vram_free_mib   = (g.vram_budget_mib > 0u) ? g.vram_budget_mib : g.vram_free_mib;
            } else {
                // Normalize ALL supported Linux GPUs uniformly so mixed busy+idle identical
                // cards preserve natural ordinal order (rank 0 = ordinal 0, 50/50 shard weights).
                const uint64_t idle_linux_free =
                    (g.vram_total_mib > 256u) ? (g.vram_total_mib - 256u) : g.vram_total_mib;
                g.vram_free_mib = idle_linux_free;
            }
        } else if (!is_gpu_free_for_plan(g)) {
            busy_details.push_back(fmt_gpu_brief(g));
            continue;
        }
        free_supported_gpus.push_back(g);
    }

    auto join_details = [](const std::vector<std::string>& items) -> std::string {
        std::string out;
        for (size_t i = 0; i < items.size(); ++i) {
            if (i > 0) out += "; ";
            out += items[i];
        }
        return out;
    };

    if (free_supported_gpus.empty()) {
        plan.supported = false;
        if (!rdna2_details.empty()) {
            plan.reject_reason = "Detected AMD RDNA 2 (gfx103x) GPU only [" + join_details(rdna2_details) +
                                 "]; RDNA 2 primary-tier support arrives in Milestone 5 — "
                                 "Fix: select Valinor Classic in valinor-launcher";
        } else if (!busy_details.empty()) {
            plan.reject_reason = "All compatible AMD RDNA 3/4 GPUs are currently busy (insufficient free VRAM) [" +
                                 join_details(busy_details) +
                                 "]; Fix: close competing GPU processes, stop existing valinor-server, or pass --ignore-busy for dry-run estimation";
        } else if (!unaccess_details.empty()) {
            plan.reject_reason = "AMD GPU KFD nodes found [" + join_details(unaccess_details) +
                                 "] but /dev/dri/renderD* is inaccessible (container passthrough permission denied); "
                                 "Fix: add user to 'render'/'video' group, run 'chmod 666 /dev/dri/renderD*', or pass /dev/dri into LXC container config";
        } else if (!igpu_details.empty()) {
            plan.reject_reason = "Only small integrated GPU detected (< 7 GiB VRAM) [" + join_details(igpu_details) +
                                 "]; no compatible discrete RDNA 3/4 or Strix Halo UMA GPU available; "
                                 "Fix: check HIP_VISIBLE_DEVICES / display GPU assignment or run on a supported RDNA 3/4 GPU";
        } else {
            plan.reject_reason = "No compatible AMD RDNA 3/4 (gfx11/gfx12) GPU detected; "
                                 "Fix: verify AMD ROCm/HIP driver installation, /dev/kfd + /dev/dri permissions, and HIP_VISIBLE_DEVICES";
        }
        return plan;
    }

    // 3. Handle explicit --valinor-auto off / VALINOR_AUTO=0.
    if (ov.auto_enabled.has_value() && !*ov.auto_enabled) {
        plan.autopilot_disabled = true;
        plan.active             = false;
        plan.supported          = true;

        // Build single-rank default (or explicit TP size if requested via CLI/env).
        int32_t ws = 1;
        if (ov.tp_world_size.has_value()) {
            ws = std::min<int32_t>(*ov.tp_world_size, static_cast<int32_t>(free_supported_gpus.size()));
        } else if (ov.tp_enabled.value_or(false) && free_supported_gpus.size() >= 2) {
            ws = static_cast<int32_t>(free_supported_gpus.size());
        }
        plan.world_size = std::max<int32_t>(1, ws);
        for (int32_t r = 0; r < plan.world_size; ++r) {
            const auto& g = free_supported_gpus[static_cast<size_t>(r)];
            RankPlan rp;
            rp.rank               = r;
            rp.rocm_ordinal       = g.rocm_ordinal;
            rp.arch               = g.arch;
            rp.gfx_target_version = g.gfx_target_version;
            rp.vram_total_mib     = g.vram_total_mib;
            rp.vram_free_mib      = g.vram_free_mib;
            rp.vram_budget_mib    = g.vram_budget_mib;
            rp.bandwidth_gbps     = find_calibrated_bw(g, input.calibration);
            rp.shard_weight       = 1.0 / static_cast<double>(plan.world_size);
            rp.expert_pct         = 100.0 / static_cast<double>(plan.world_size);
            rp.kv_head_replicated = (model.head_count_kv > 0 && model.head_count_kv < static_cast<uint32_t>(plan.world_size));
            rp.kv_heads_on_rank   = rp.kv_head_replicated ? model.head_count_kv
                                                          : (model.head_count_kv / static_cast<uint32_t>(plan.world_size));
            plan.ranks.push_back(rp);
        }

        // Apply explicit overrides over C++ defaults without Autopilot heuristics.
        plan.n_ctx                 = ov.n_ctx.value_or(8192);
        plan.src_ctx               = ov.n_ctx.has_value() ? ov.src_ctx : SettingSource::Default;
        plan.n_batch               = ov.n_batch.value_or(2048);
        plan.src_batch             = ov.n_batch.has_value() ? ov.src_batch : SettingSource::Default;
        plan.n_ubatch              = ov.n_ubatch.value_or(plan.n_batch);
        plan.src_ubatch            = ov.n_ubatch.has_value() ? ov.src_ubatch : SettingSource::Default;
        plan.parallel_slots        = ov.parallel_slots.value_or(1);
        plan.src_parallel          = ov.parallel_slots.has_value() ? ov.src_parallel : SettingSource::Default;
        plan.kv_k_dtype            = ov.kv_k_dtype.value_or(KvDtype::Q8);
        plan.src_kv_k              = ov.kv_k_dtype.has_value() ? ov.src_kv_k : SettingSource::Default;
        plan.kv_v_dtype            = ov.kv_v_dtype.value_or(KvDtype::Q4);
        plan.src_kv_v              = ov.kv_v_dtype.has_value() ? ov.src_kv_v : SettingSource::Default;
        plan.cache_ram_mib         = ov.cache_ram_mib.value_or(0);
        plan.src_cache_ram         = ov.cache_ram_mib.has_value() ? ov.src_cache_ram : SettingSource::Default;
        plan.cache_disk_mib        = ov.cache_disk_mib.value_or(16384);
        plan.src_cache_disk        = ov.cache_disk_mib.has_value() ? ov.src_cache_disk : SettingSource::Default;
        plan.arena_margin_mib      = ov.arena_margin_mib.value_or(4096);
        plan.src_margin            = ov.arena_margin_mib.has_value() ? ov.src_margin : SettingSource::Default;
        plan.kv_host_sparse        = ov.kv_host_sparse.value_or(false);
        plan.src_host_sparse       = ov.kv_host_sparse.has_value() ? ov.src_host_sparse : SettingSource::Default;
        plan.ubatch_fit_nkv        = ov.ubatch_fit_nkv.value_or(false);
        plan.src_ubatch_fit        = ov.ubatch_fit_nkv.has_value() ? ov.src_ubatch_fit : SettingSource::Default;
        plan.spec_skip_prefill_taps = ov.spec_skip_prefill_taps.value_or(false);
        plan.src_skip_taps         = ov.spec_skip_prefill_taps.has_value() ? ov.src_skip_taps : SettingSource::Default;
        plan.spec_prefill_evict_tokens = ov.spec_prefill_evict_tokens.value_or(0);
        plan.src_spec_evict        = ov.spec_prefill_evict_tokens.has_value() ? ov.src_spec_evict : SettingSource::Default;
        plan.mmproj_lazy_gpu       = ov.mmproj_lazy_gpu.value_or(false);
        plan.src_mmproj_lazy       = ov.mmproj_lazy_gpu.has_value() ? ov.src_mmproj_lazy : SettingSource::Default;
        plan.draft_n_max           = ov.draft_n_max.value_or(0);
        plan.src_draft_n_max       = ov.draft_n_max.has_value() ? ov.src_draft_n_max : SettingSource::Default;
        plan.tree_alpha            = ov.tree_alpha.value_or(0.7);
        plan.src_tree_alpha        = ov.tree_alpha.has_value() ? ov.src_tree_alpha : SettingSource::Default;
        plan.tree_min_p            = ov.tree_min_p.value_or(0.02);
        plan.src_tree_min_p        = ov.tree_min_p.has_value() ? ov.src_tree_min_p : SettingSource::Default;
        plan.suffix_lookup_depth   = ov.suffix_lookup_depth.value_or(0);
        plan.src_suffix_depth      = ov.suffix_lookup_depth.has_value() ? ov.src_suffix_depth : SettingSource::Default;
        plan.gemm_split_k          = ov.gemm_split_k.value_or(0);
        plan.src_gemm_split_k      = ov.gemm_split_k.has_value() ? ov.src_gemm_split_k : SettingSource::Default;
        plan.tp_q8_prefill_threshold     = ov.tp_q8_prefill_threshold.value_or(64);
        plan.src_tp_q8_prefill_threshold = ov.tp_q8_prefill_threshold.has_value()
                                               ? ov.src_tp_q8_prefill_threshold
                                               : SettingSource::Default;
        {
            const uint32_t d_layers = input.drafter.has_value() ? input.drafter->block_count : 0u;
            const bool auto_ds = should_auto_tp_shard_drafter(
                static_cast<uint32_t>(std::max<int32_t>(1, plan.world_size)), d_layers);
            plan.tp_draft_shard     = (plan.world_size >= 2) ? ov.tp_draft_shard.value_or(auto_ds) : false;
            plan.src_tp_draft_shard = ov.tp_draft_shard.has_value()
                                          ? ov.src_tp_draft_shard
                                          : SettingSource::Default;
        }
        {
            bool has_gfx12 = false;
            for (const auto& g : free_supported_gpus) {
                if (g.arch == GpuArch::Gfx12) {
                    has_gfx12 = true;
                    break;
                }
            }
            plan.gfx12_native_wmma     = ov.gfx12_native_wmma.value_or(has_gfx12);
            plan.src_gfx12_native_wmma = ov.gfx12_native_wmma.has_value()
                                             ? ov.src_gfx12_native_wmma
                                             : SettingSource::Default;
            plan.gfx12_tiled_act       = ov.gfx12_tiled_act.value_or(plan.gfx12_native_wmma && has_gfx12);
            plan.src_gfx12_tiled_act   = ov.gfx12_tiled_act.has_value()
                                             ? ov.src_gfx12_tiled_act
                                             : SettingSource::Default;
        }
        plan.moe_tail_skip         = ov.moe_tail_skip.value_or(0);
        plan.src_tail_skip         = ov.moe_tail_skip.has_value() ? ov.src_tail_skip : SettingSource::Default;
        plan.host_embed             = ov.host_embed.value_or(false);
        plan.src_host_embed         = ov.host_embed.has_value() ? ov.src_host_embed : SettingSource::Default;
        plan.host_drafter_fc        = ov.host_drafter_fc.value_or(false);
        plan.src_host_drafter_fc    = ov.host_drafter_fc.has_value() ? ov.src_host_drafter_fc : SettingSource::Default;
        plan.host_stream_ffn_layers = ov.overflow_ffn_layers.value_or(0u);
        plan.src_overflow_ffn      = ov.overflow_ffn_layers.has_value() ? ov.src_overflow_ffn : SettingSource::Default;
        if (ov.dense_host_stream.value_or(false) || plan.host_embed || plan.host_stream_ffn_layers > 0u) {
            plan.host_arena_mode       = HostArenaMode::DenseHostStream;
            plan.src_dense_host_stream = ov.dense_host_stream.has_value() ? ov.src_dense_host_stream : SettingSource::Cli;
        }
        plan.notes.push_back("Valinor Autopilot disabled via user override");
        populate_planned_vram_breakdown(plan, input, /*dense_host_stream_zones_populated=*/false);
        plan.all_ranks_within_budget = true;
        for (size_t r = 0; r < plan.ranks.size(); ++r) {
            const uint64_t cap = effective_rank_vram_budget_mib(plan.ranks[r], hw.is_windows, ov.ignore_busy_gpus);
            const uint64_t req = (r == 0u) ? plan.planned_total_vram_mib
                                           : estimate_rank_total_vram_mib(plan, input, r);
            if (cap > 0u && req > cap) {
                plan.all_ranks_within_budget = false;
                break;
            }
        }
        return plan;
    }

    plan.active    = true;
    plan.supported = true;

    // 4. Optional Tuned Profile auto-load (keyed by hardware_signature + model_header_hash + drafter_header_hash,
    //    with fallback to legacy hardware_signature.json).
    const uint64_t draft_hash = input.drafter.has_value() ? input.drafter->header_hash : 0;
    const std::string expected_profile_key =
        compute_tuned_profile_key(plan.hardware_signature, model.header_hash, draft_hash);
    std::optional<TunedProfile> active_tuned = input.tuned_profile;
    if (!active_tuned.has_value() && !input.config_dir.empty()) {
        RealFileSystem real_fs;
        const IFileSystem& fs = fs_ptr ? *fs_ptr : real_fs;
        const auto exact_path = tuned_profile_path(
            input.config_dir, plan.hardware_signature, model.header_hash, draft_hash);
        const auto legacy_path = tuned_profile_path(input.config_dir, plan.hardware_signature);
        const auto chosen_path = fs.is_regular_file(exact_path) ? exact_path : legacy_path;
        if (fs.is_regular_file(chosen_path)) {
            auto loaded = load_tuned_profile(chosen_path, &fs);
            if (loaded.ok()) {
                active_tuned = std::move(loaded.value());
            }
        }
    }
    if (active_tuned.has_value()) {
        const bool sig_ok   = (active_tuned->hardware_signature == plan.hardware_signature);
        const bool model_ok = (active_tuned->model_header_hash == 0 ||
                               active_tuned->model_header_hash == model.header_hash);
        const bool draft_ok = (active_tuned->drafter_header_hash == 0 ||
                               active_tuned->drafter_header_hash == draft_hash);
        if (!sig_ok || !model_ok || !draft_ok) {
            active_tuned.reset();
        } else {
            plan.tuned_profile_applied = true;
            plan.tuned_profile_key     = expected_profile_key;
            plan.notes.push_back("Applied tuned profile '" + expected_profile_key + "'");
        }
    }

    // 5. Select GPU rank ordering & arbitrary N-GPU TP plan.
    // Separate discrete GPUs from unified APUs (Strix Halo is single-GPU only).
    std::vector<GpuDeviceInfo> discrete_gpus;
    std::vector<GpuDeviceInfo> unified_gpus;
    for (const auto& g : free_supported_gpus) {
        if (g.is_unified) {
            unified_gpus.push_back(g);
        } else {
            discrete_gpus.push_back(g);
        }
    }

    std::vector<GpuDeviceInfo> pool;
    if (!discrete_gpus.empty()) {
        pool = discrete_gpus;
        plan.is_unified_apu = false;
    } else {
        pool = {unified_gpus.front()};
        plan.is_unified_apu = true;
    }

    // When HIP_VISIBLE_DEVICES is NOT explicitly set, sort larger-VRAM / faster card to Rank 0.
    if (!hw.hip_visible_explicit && pool.size() > 1) {
        std::stable_sort(pool.begin(), pool.end(), [&](const GpuDeviceInfo& a, const GpuDeviceInfo& b) {
            if (a.vram_free_mib != b.vram_free_mib) {
                return a.vram_free_mib > b.vram_free_mib;
            }
            const double bw_a = find_calibrated_bw(a, input.calibration);
            const double bw_b = find_calibrated_bw(b, input.calibration);
            if (std::abs(bw_a - bw_b) > 1.0) {
                return bw_a > bw_b;
            }
            return a.gfx_target_version > b.gfx_target_version;
        });
    }

    // Decide world_size (1..N) or virtual --tp-same-gpu.
    const bool same_gpu_req = ov.tp_same_gpu.value_or(false);
    if (same_gpu_req && !plan.is_unified_apu) {
        plan.is_same_gpu_tp = true;
        plan.world_size     = std::clamp<int32_t>(ov.tp_same_gpu_ranks.value_or(ov.tp_world_size.value_or(2)), 2, 4);
        plan.src_tp         = ov.src_tp != SettingSource::Default ? ov.src_tp : SettingSource::Cli;
    } else if (plan.is_unified_apu || ov.layer_split_explicit ||
               (ov.tp_enabled.has_value() && !*ov.tp_enabled)) {
        plan.world_size = 1;
        plan.src_tp     = ov.tp_enabled.has_value() || ov.layer_split_explicit ? ov.src_tp : SettingSource::Autopilot;
    } else if (ov.tp_world_size.has_value()) {
        plan.world_size = std::clamp<int32_t>(*ov.tp_world_size, 1, static_cast<int32_t>(pool.size()));
        plan.src_tp     = ov.src_tp;
    } else {
        // Auto-TP across all free compatible discrete GPUs (N = 1, 2, 3, 4, ...).
        plan.world_size = static_cast<int32_t>(pool.size());
        plan.src_tp     = SettingSource::Autopilot;
    }

    // Resolve TP-sharded multi-layer drafter policy (CLI > Env > TunedProfile > Autopilot > Default).
    // Auto-enabled when world_size >= 2 and drafter has >= 3 layers (e.g. 5-layer Muse DFlash2 1.88 GB);
    // 1-layer/2-layer drafters (e.g. MTP) stay Rank-0 only by default.
    const uint32_t drafter_layers = input.drafter.has_value() ? input.drafter->block_count : 0u;
    const bool     auto_tp_draft  = should_auto_tp_shard_drafter(plan.world_size, drafter_layers);
    if (plan.world_size >= 2 && input.drafter.has_value()) {
        if (ov.tp_draft_shard.has_value()) {
            plan.tp_draft_shard     = *ov.tp_draft_shard;
            plan.src_tp_draft_shard = ov.src_tp_draft_shard;
        } else if (active_tuned.has_value() && active_tuned->tp_draft_shard.has_value()) {
            plan.tp_draft_shard     = *active_tuned->tp_draft_shard;
            plan.src_tp_draft_shard = SettingSource::TunedProfile;
        } else {
            plan.tp_draft_shard     = auto_tp_draft;
            plan.src_tp_draft_shard = SettingSource::Autopilot;
        }
    } else {
        plan.tp_draft_shard     = false;
        plan.src_tp_draft_shard = ov.tp_draft_shard.has_value() ? ov.src_tp_draft_shard : SettingSource::Autopilot;
    }

    // Build RankPlan vector for arbitrary N ranks.
    plan.ranks.reserve(static_cast<size_t>(plan.world_size));
    const double draft_total_overhead_mib =
        input.drafter.has_value()
            ? std::max(512.0, estimate_drafter_vram_mib(input.drafter, 1, false, false))
            : 0.0;
    const double draft_rank0_overhead_mib =
        plan.tp_draft_shard
            ? (draft_total_overhead_mib / static_cast<double>(plan.world_size))
            : draft_total_overhead_mib;

    if (plan.is_same_gpu_tp) {
        const auto& base = pool.front();
        const double bw  = find_calibrated_bw(base, input.calibration);
        for (int32_t r = 0; r < plan.world_size; ++r) {
            RankPlan rp;
            rp.rank               = r;
            rp.rocm_ordinal       = base.rocm_ordinal;
            rp.arch               = base.arch;
            rp.gfx_target_version = base.gfx_target_version;
            rp.vram_total_mib     = base.vram_total_mib / static_cast<uint64_t>(plan.world_size);
            rp.vram_free_mib      = base.vram_free_mib / static_cast<uint64_t>(plan.world_size);
            rp.vram_budget_mib    = base.vram_budget_mib / static_cast<uint64_t>(plan.world_size);
            rp.bandwidth_gbps     = bw / static_cast<double>(plan.world_size);
            rp.shard_weight       = 1.0 / static_cast<double>(plan.world_size);
            rp.expert_pct         = 100.0 / static_cast<double>(plan.world_size);
            rp.virtual_same_gpu   = true;
            plan.ranks.push_back(rp);
        }
    } else {
        for (int32_t r = 0; r < plan.world_size; ++r) {
            const auto& g = pool[static_cast<size_t>(r)];
            RankPlan rp;
            rp.rank               = r;
            rp.rocm_ordinal       = g.rocm_ordinal;
            rp.arch               = g.arch;
            rp.gfx_target_version = g.gfx_target_version;
            rp.vram_total_mib     = g.vram_total_mib;
            rp.vram_free_mib      = g.vram_free_mib;
            rp.vram_budget_mib    = g.vram_budget_mib;
            rp.bandwidth_gbps     = find_calibrated_bw(g, input.calibration);
            plan.ranks.push_back(rp);
        }

        // Detect cross-generation heterogeneous TP (e.g. gfx1201 + gfx1100).
        for (size_t r = 1; r < plan.ranks.size(); ++r) {
            if (plan.ranks[r].arch != plan.ranks[0].arch) {
                plan.is_cross_gen_tp = true;
                break;
            }
        }

        // Compute calibrated bandwidth/VRAM-weighted asymmetric shard weights & MoE expert percentages.
        double total_bw   = 0.0;
        double total_vram = 0.0;
        for (const auto& rp : plan.ranks) {
            total_bw   += std::max(1.0, rp.bandwidth_gbps);
            total_vram += std::max(1.0, static_cast<double>(rp.vram_free_mib));
        }

        double weight_sum = 0.0;
        for (auto& rp : plan.ranks) {
            const double bw_frac   = std::max(1.0, rp.bandwidth_gbps) / total_bw;
            const double vram_frac = std::max(1.0, static_cast<double>(rp.vram_free_mib)) / total_vram;
            rp.shard_weight        = 0.6 * bw_frac + 0.4 * vram_frac;
            weight_sum            += rp.shard_weight;
        }
        for (auto& rp : plan.ranks) {
            rp.shard_weight /= weight_sum;
        }

        // MoE expert percentage proportional to post-overhead free VRAM slab (Rank 0 carries drafter overhead).
        const double dense_per_rank_est =
            (static_cast<double>(model.dense_bytes) / static_cast<double>(kBytesPerMib)) /
            static_cast<double>(plan.world_size);
        double slab_sum = 0.0;
        std::vector<double> slabs(plan.ranks.size(), 1.0);
        for (size_t r = 0; r < plan.ranks.size(); ++r) {
            const double base_vram = (hw.is_windows && plan.ranks[r].vram_budget_mib > 0)
                                         ? static_cast<double>(std::min(plan.ranks[r].vram_free_mib, plan.ranks[r].vram_budget_mib))
                                         : static_cast<double>(plan.ranks[r].vram_free_mib);
            const double draft_r_mib = (plan.tp_draft_shard || r == 0) ? draft_rank0_overhead_mib : 0.0;
            const double overhead    = dense_per_rank_est + 1024.0 + draft_r_mib + lora_mib_d;
            slabs[r] = std::max(512.0, base_vram - overhead);
            slab_sum += slabs[r];
        }
        for (size_t r = 0; r < plan.ranks.size(); ++r) {
            plan.ranks[r].expert_pct = (slabs[r] / slab_sum) * 100.0;
        }
    }

    // Resolve RDNA 4 (gfx12) native WMMA quantized prefill path (CLI > Env > Autopilot) for ALL topologies including --tp-same-gpu.
    if (ov.gfx12_native_wmma.has_value()) {
        plan.gfx12_native_wmma     = *ov.gfx12_native_wmma;
        plan.src_gfx12_native_wmma = ov.src_gfx12_native_wmma;
    } else {
        plan.gfx12_native_wmma     = should_auto_gfx12_native_wmma(plan.ranks);
        plan.src_gfx12_native_wmma = SettingSource::Autopilot;
    }
    if (ov.gfx12_tiled_act.has_value()) {
        plan.gfx12_tiled_act     = *ov.gfx12_tiled_act;
        plan.src_gfx12_tiled_act = ov.src_gfx12_tiled_act;
    } else {
        plan.gfx12_tiled_act     = should_auto_gfx12_tiled_act(plan.ranks, plan.gfx12_native_wmma);
        plan.src_gfx12_tiled_act = SettingSource::Autopilot;
    }

    // Apply tuned profile shard/expert weights if length matches world_size.
    if (active_tuned.has_value()) {
        if (active_tuned->shard_weights.size() == plan.ranks.size()) {
            const double sum = std::accumulate(active_tuned->shard_weights.begin(), active_tuned->shard_weights.end(), 0.0);
            if (sum > 0.0) {
                for (size_t r = 0; r < plan.ranks.size(); ++r) {
                    plan.ranks[r].shard_weight = active_tuned->shard_weights[r] / sum;
                }
            }
        }
        if (active_tuned->expert_pcts.size() == plan.ranks.size()) {
            const double sum = std::accumulate(active_tuned->expert_pcts.begin(), active_tuned->expert_pcts.end(), 0.0);
            if (sum > 0.0) {
                for (size_t r = 0; r < plan.ranks.size(); ++r) {
                    plan.ranks[r].expert_pct = (active_tuned->expert_pcts[r] / sum) * 100.0;
                }
            }
        }
    }

    // Assign KV heads per rank (automatic replication when n_head_kv < world_size).
    for (size_t r = 0; r < plan.ranks.size(); ++r) {
        if (model.head_count_kv == 0) {
            plan.ranks[r].kv_head_replicated = false;
            plan.ranks[r].kv_heads_on_rank   = 0;
        } else if (model.head_count_kv < static_cast<uint32_t>(plan.world_size)) {
            plan.ranks[r].kv_head_replicated = true;
            plan.ranks[r].kv_heads_on_rank   = model.head_count_kv;
        } else {
            plan.ranks[r].kv_head_replicated = false;
            const uint32_t base_h = model.head_count_kv / static_cast<uint32_t>(plan.world_size);
            const uint32_t rem_h  = model.head_count_kv % static_cast<uint32_t>(plan.world_size);
            plan.ranks[r].kv_heads_on_rank = base_h + (r < rem_h ? 1u : 0u);
        }
    }

    // Select AllReduce transport (BAR1 P2P vs coherent pinned-host fallback).
    const bool p2p_fault = !FaultInjector::instance().check(kFaultP2pUnavailable).ok();
    if (plan.world_size == 1) {
        plan.allreduce_transport = AllReduceTransport::None;
    } else if (plan.is_same_gpu_tp || hw.is_windows || p2p_fault || plan.world_size >= 3) {
        plan.allreduce_transport = AllReduceTransport::CoherentHost;
        if (p2p_fault) {
            plan.warnings.push_back("BAR1 P2P unavailable; falling back to coherent pinned-host AllReduce");
        }
    } else if (plan.is_cross_gen_tp) {
        plan.allreduce_transport = calibration_confirms_p2p(plan.ranks, input.calibration)
                                       ? AllReduceTransport::Bar1P2p
                                       : AllReduceTransport::CoherentHost;
    } else {
        // Same-gen 2-GPU Linux defaults to BAR1 P2P unless calibration reports P2P unsupported.
        const bool cal_disables_p2p =
            input.calibration.has_value() && !input.calibration->gpus.empty() &&
            !calibration_confirms_p2p(plan.ranks, input.calibration);
        plan.allreduce_transport = cal_disables_p2p ? AllReduceTransport::CoherentHost
                                                    : AllReduceTransport::Bar1P2p;
    }

    // Compute minimum effective free VRAM across ranks (honoring Windows WDDM Local.Budget).
    uint64_t min_rank_free_mib   = UINT64_MAX;
    uint64_t min_rank_budget_mib = UINT64_MAX;
    uint64_t min_rank_total_mib  = UINT64_MAX;
    for (const auto& rp : plan.ranks) {
        min_rank_free_mib  = std::min(min_rank_free_mib, rp.vram_free_mib);
        min_rank_total_mib = std::min(min_rank_total_mib, rp.vram_total_mib);
        const uint64_t eff_budget = (hw.is_windows && rp.vram_budget_mib > 0)
                                        ? std::min(rp.vram_free_mib, rp.vram_budget_mib)
                                        : rp.vram_free_mib;
        min_rank_budget_mib = std::min(min_rank_budget_mib, eff_budget);
    }

    const double dense_mib = static_cast<double>(model.dense_bytes) / static_cast<double>(kBytesPerMib);
    const double moe_mib   = static_cast<double>(model.moe_expert_bytes) / static_cast<double>(kBytesPerMib);
    const double ple_mib   = static_cast<double>(model.ple_bytes) / static_cast<double>(kBytesPerMib);
    const double dense_per_rank_mib = dense_mib / static_cast<double>(plan.world_size);

    const double embed_mib = (model.embed_bytes > 0)
                                 ? (static_cast<double>(model.embed_bytes) / static_cast<double>(kBytesPerMib))
                                 : ((model.architecture == "muse-glimmer") ? 722.0 : std::min(dense_mib * 0.12, 768.0));
    const double ffn_per_layer_mib =
        (model.ffn_dense_bytes > 0 && model.block_count > 0)
            ? ((static_cast<double>(model.ffn_dense_bytes) / static_cast<double>(kBytesPerMib)) /
               static_cast<double>(model.block_count))
            : ((model.block_count > 0)
                   ? std::max(1.0, (std::max(0.0, dense_mib - embed_mib) * 0.78) / static_cast<double>(model.block_count))
                   : 214.0);
    const double non_ffn_dense_mib =
        std::max(0.0, dense_mib - embed_mib - ffn_per_layer_mib * static_cast<double>(model.block_count));

    const uint64_t avail_ram_mib = hw.effective_ram_avail_mib();
    const uint64_t total_ram_mib = hw.ram_total_mib > 0 ? hw.ram_total_mib : avail_ram_mib;
    const uint64_t in_use_mib    = total_ram_mib > avail_ram_mib ? (total_ram_mib - avail_ram_mib) : 0;

    // Precompute base proportional host OS margin so DenseHostStream can enforce host RAM safety (WP-H1).
    const double base_pct = hw.is_windows ? 0.10 : 0.085;
    int64_t min_margin = (avail_ram_mib < 8192)
                             ? floor_512(static_cast<int64_t>(avail_ram_mib / 3))
                             : 2048;
    int64_t base_margin = std::clamp<int64_t>(
        floor_512(static_cast<int64_t>(std::llround(static_cast<double>(avail_ram_mib) * base_pct))),
        min_margin,
        10240);
    if (plan.is_unified_apu) {
        const int64_t uma_floor = (avail_ram_mib >= 12288)
                                      ? 6144
                                      : floor_512(static_cast<int64_t>(avail_ram_mib / 2));
        base_margin = std::max<int64_t>(base_margin, uma_floor);
    }
    const int64_t dense_eff_margin_est = ov.arena_margin_mib.value_or(base_margin);

    auto rank_budget_mib_at = [&](size_t r) -> uint64_t {
        return effective_rank_vram_budget_mib(plan.ranks[r], hw.is_windows, ov.ignore_busy_gpus);
    };
    auto rank_static_dense_at = [&](size_t r) -> double {
        const double w_share = (r < plan.ranks.size() && plan.ranks[r].shard_weight > 0.0)
                                   ? plan.ranks[r].shard_weight
                                   : (1.0 / static_cast<double>(std::max<int32_t>(1, plan.world_size)));
        return estimate_rank_static_dense_mib(
            dense_mib, embed_mib, ffn_per_layer_mib, plan.world_size, w_share, false, 0u);
    };

    // 6. Tight-VRAM OOM guard (supports WP 1B.2 DENSE_HOST_STREAM when discrete VRAM is 12+ GiB
    //    or explicitly requested, while still rejecting impossible configurations cleanly).
    //    Auto kv_host_sparse ALWAYS remains false on dense models; only activate when explicitly forced on.
    const bool dense_host_sparse = !model.is_moe() && ov.kv_host_sparse.value_or(false);
    constexpr double kDenseMinScratchMib = 192.0;
    const double dense_min_kv_mib =
        estimate_kv_per_rank_mib(model, 2048, plan.world_size, KvDtype::Q8, KvDtype::Q4, dense_host_sparse, 1);

    const bool user_forbids_dense_stream = ov.dense_host_stream.has_value() && !*ov.dense_host_stream;
    const bool user_forces_dense_stream =
        ov.dense_host_stream.value_or(false) ||
        ov.host_embed.value_or(false) ||
        (ov.overflow_ffn_layers.has_value() && *ov.overflow_ffn_layers > 0u);
    const bool can_dense_host_stream =
        !model.is_moe() &&
        !plan.is_unified_apu &&
        !user_forbids_dense_stream &&
        (avail_ram_mib >= 8192) &&
        ((plan.world_size == 1 && min_rank_free_mib >= 10240) || user_forces_dense_stream);

    auto rank_gpu_label = [&](size_t r) -> std::string {
        const int ord = (r < plan.ranks.size()) ? plan.ranks[r].rocm_ordinal : 0;
        std::string name;
        for (const auto& g : hw.gpus) {
            if (g.rocm_ordinal == ord && !g.name.empty()) {
                name = g.name;
                break;
            }
        }
        if (name.empty() && r < plan.ranks.size()) {
            name = std::string(gpu_arch_name(plan.ranks[r].arch));
        }
        return "GPU " + std::to_string(ord) + " (" + (name.empty() ? std::string("AMD GPU") : name) + ")";
    };

    if (model.is_moe()) {
        if (dense_per_rank_mib + lora_mib_d + 2560.0 > static_cast<double>(min_rank_budget_mib)) {
            const uint64_t w_mib   = static_cast<uint64_t>(std::ceil(dense_per_rank_mib));
            const uint64_t req_mib = w_mib + lora_mib + 2560u;
            plan.supported     = false;
            plan.reject_reason = "OOM guard: " + rank_gpu_label(0u) + " requires " + std::to_string(req_mib) +
                                 " MiB vs " + std::to_string(min_rank_budget_mib) +
                                 " MiB budget (Weights=" + std::to_string(w_mib) +
                                 " + KV+Scratch+Runtime=2560 + Draft=0 + Vision=0 + LoRA=" +
                                 std::to_string(lora_mib) + " MiB); "
                                 "Fix: use a smaller quant, reduce --ctx-size / -ctk q8 -ctv q4, or enable multi-GPU --tp 2";
            return plan;
        }
    } else if (can_dense_host_stream) {
        const double min_resident_per_rank_mib = non_ffn_dense_mib / static_cast<double>(plan.world_size);
        if (min_resident_per_rank_mib + lora_mib_d + kDenseMinScratchMib + dense_min_kv_mib > static_cast<double>(min_rank_free_mib)) {
            const uint64_t w_mib  = static_cast<uint64_t>(std::ceil(min_resident_per_rank_mib));
            const uint64_t kv_mib = static_cast<uint64_t>(std::ceil(dense_min_kv_mib));
            const uint64_t sc_mib = static_cast<uint64_t>(std::ceil(kDenseMinScratchMib));
            const uint64_t req_m  = w_mib + kv_mib + sc_mib + lora_mib;
            plan.supported     = false;
            plan.reject_reason = "OOM guard: non-FFN dense weights on " + rank_gpu_label(0u) + " require " +
                                 std::to_string(req_m) + " MiB vs " + std::to_string(min_rank_free_mib) +
                                 " MiB budget (Weights=" + std::to_string(w_mib) +
                                 " + KV=" + std::to_string(kv_mib) +
                                 " + Scratch=" + std::to_string(sc_mib) +
                                 " + Draft=0 + Vision=0 + LoRA=" + std::to_string(lora_mib) + " MiB); "
                                 "Fix: use a smaller quant, lower --ctx-size, or enable multi-GPU --tp 2";
            return plan;
        }
    } else {
        // Require actual per-rank dense weights (including replicated embed in TP) + minimal scratch/KV
        // to fit inside every rank's usable local VRAM.
        for (size_t r = 0; r < plan.ranks.size(); ++r) {
            const double rank_w = rank_static_dense_at(r);
            const uint64_t rank_cap = user_forbids_dense_stream ? plan.ranks[r].vram_free_mib : rank_budget_mib_at(r);
            if (rank_w + lora_mib_d + kDenseMinScratchMib + dense_min_kv_mib > static_cast<double>(rank_cap)) {
                const uint64_t w_mib  = static_cast<uint64_t>(std::ceil(rank_w));
                const uint64_t kv_mib = static_cast<uint64_t>(std::ceil(dense_min_kv_mib));
                const uint64_t sc_mib = static_cast<uint64_t>(std::ceil(kDenseMinScratchMib));
                const uint64_t req_m  = w_mib + kv_mib + sc_mib + lora_mib;
                plan.supported     = false;
                plan.reject_reason = "OOM guard: dense model Rank " + std::to_string(r) + " on " +
                                     rank_gpu_label(r) + " requires " + std::to_string(req_m) +
                                     " MiB vs " + std::to_string(rank_cap) +
                                     " MiB budget (Weights=" + std::to_string(w_mib) +
                                     " + KV=" + std::to_string(kv_mib) +
                                     " + Scratch=" + std::to_string(sc_mib) +
                                     " + Draft=0 + Vision=0 + LoRA=" + std::to_string(lora_mib) + " MiB); "
                                     "Fix: enable --dense-host-stream, use a smaller quant, lower --ctx-size / -ctk q8 -ctv q4, or use multi-GPU --tp 2";
                return plan;
            }
        }
    }

    // 7. Parallel slots & context / KV dtype sizing.
    plan.parallel_slots = std::clamp<int32_t>(ov.parallel_slots.value_or(1), 1, 32);
    plan.src_parallel   = ov.parallel_slots.has_value() ? ov.src_parallel : SettingSource::Autopilot;

    // Determine default KV dtype & context length.
    KvDtype auto_kv_k = KvDtype::Q8;
    KvDtype auto_kv_v = KvDtype::Q4;
    int32_t auto_ctx  = 65536;
    bool    dense_tight_local_fit = false;
    int32_t dense_tight_ub_cap    = 0;
    int32_t dense_stream_ub_chosen = 0;
    bool    dense_host_stream_active = false;

    if (!model.is_moe()) {
        // Dense model (Muse-Glimmer / generic dense): keep 100% inside local VRAM budget (0 MiB WDDM Shared spill).
        const double local_vram_cap_mib = static_cast<double>(min_rank_budget_mib);
        const bool   has_init_drafter   = (plan.draft_kind != DraftKind::None) && input.drafter.has_value();
        const uint32_t init_tap_layers  = estimate_drafter_tap_layers(plan.draft_kind, input.drafter);
        const double drv_ovh_mib =
            estimate_runtime_driver_overhead_mib(hw.is_windows, plan.is_same_gpu_tp, plan.world_size);

        auto all_ranks_f16_headroom = [&](int32_t ctx_cand) -> double {
            const int32_t eff_ctx = (model.context_length > 0 && ctx_cand > static_cast<int32_t>(model.context_length))
                                        ? static_cast<int32_t>(model.context_length)
                                        : ctx_cand;
            if (dense_host_sparse) {
                const int64_t host_f16_kv_mib = estimate_sparse_kv_host_mib(
                    model, eff_ctx, plan.world_size, 4096, KvDtype::F16, KvDtype::F16, plan.parallel_slots,
                    /*tight_single_kv=*/false);
                if (host_f16_kv_mib + dense_eff_margin_est > static_cast<int64_t>(avail_ram_mib)) {
                    return -1.0;
                }
            }
            const double kv_est = estimate_tight_dense_kv_mib(
                model, eff_ctx, 4096, plan.world_size, KvDtype::F16, KvDtype::F16, plan.parallel_slots,
                /*tight_single_kv=*/false, dense_host_sparse);
            const double f16_scratch_4k =
                estimate_allvram_dense_scratch_mib(
                    model, 4096, plan.world_size, plan.parallel_slots, eff_ctx, init_tap_layers) +
                estimate_tp_external_vram_mib(
                    model, 4096, plan.world_size, has_init_drafter, plan.tp_draft_shard) +
                drv_ovh_mib;
            double min_headroom = 1e18;
            for (size_t r = 0; r < plan.ranks.size(); ++r) {
                const bool has_dr = has_init_drafter && (r == 0u || plan.tp_draft_shard);
                const double dr_mib = has_dr
                                          ? (estimate_drafter_vram_mib(input.drafter, plan.world_size, plan.tp_draft_shard, false) + 4.0)
                                          : 2.0;
                const double req = rank_static_dense_at(r) + lora_mib_d + dr_mib + kv_est + f16_scratch_4k;
                min_headroom = std::min(min_headroom, static_cast<double>(rank_budget_mib_at(r)) - req);
            }
            return min_headroom;
        };

        const double headroom_262_f16 = all_ranks_f16_headroom(262144);
        const double headroom_131_f16 = all_ranks_f16_headroom(131072);

        // Runtime driver/code-object overhead (340-350 MiB) is already accounted for inside req,
        // so 256 / 128 MiB represents true safety headroom above actual OS VRAM usage.
        if (!user_forces_dense_stream && headroom_262_f16 >= 256.0) {
            auto_kv_k = KvDtype::F16;
            auto_kv_v = KvDtype::F16;
            auto_ctx  = 262144;
        } else if (!user_forces_dense_stream && headroom_131_f16 >= 128.0) {
            auto_kv_k = KvDtype::F16;
            auto_kv_v = KvDtype::F16;
            auto_ctx  = 131072;
        } else {
            auto_kv_k = KvDtype::Q8;
            auto_kv_v = KvDtype::Q4;

            const int32_t tier_max_ctx =
                (min_rank_budget_mib >= 18432) ? 131072 :
                (min_rank_budget_mib >= 14336) ? 65536 :
                (min_rank_budget_mib >= 10240) ? 32768 : 16384;

            // Check whether ALL_VRAM fits cleanly with desired context + drafter without streaming.
            const KvDtype eff_kv_k = ov.kv_k_dtype.value_or(auto_kv_k);
            const KvDtype eff_kv_v = ov.kv_v_dtype.value_or(auto_kv_v);
            const int32_t default_stream_ctx =
                (plan.draft_kind != DraftKind::None && min_rank_budget_mib < 18432) ? 32768 : tier_max_ctx;
            const int32_t target_ctx_for_fit =
                ov.n_ctx.value_or((model.context_length > 0 && default_stream_ctx > static_cast<int32_t>(model.context_length))
                                      ? static_cast<int32_t>(model.context_length)
                                      : default_stream_ctx);
            const int32_t fit_ub = (min_rank_budget_mib >= 18432) ? 4096 :
                                   (min_rank_budget_mib >= 12288) ? 2048 : 1024;
            const double kv_fit_mib = estimate_tight_dense_kv_mib(
                model, target_ctx_for_fit, fit_ub, plan.world_size, eff_kv_k, eff_kv_v, plan.parallel_slots,
                /*tight_single_kv=*/false, dense_host_sparse);
            const double comfortable_scratch_mib =
                estimate_allvram_dense_scratch_mib(
                    model, fit_ub, plan.world_size, plan.parallel_slots, target_ctx_for_fit, init_tap_layers) +
                estimate_tp_external_vram_mib(
                    model, fit_ub, plan.world_size, has_init_drafter, plan.tp_draft_shard) +
                drv_ovh_mib;
            const bool all_vram_fits_comfortably =
                (rank_static_dense_at(0u) + lora_mib_d + draft_rank0_overhead_mib + kv_fit_mib + comfortable_scratch_mib <= local_vram_cap_mib);

            if (can_dense_host_stream && (user_forces_dense_stream || !all_vram_fits_comfortably)) {
                // WP 1C.4 Exact Tight-VRAM DENSE_HOST_STREAM Layer Minimization:
                //   1) Place token_embd.weight in GPU-mapped pinned host RAM (host_embed = true, ~721 MiB saved)
                //   2) Dead-liveness aliased prefill_slab + pinned prefill taps + tight single-slot KV
                //   3) Reuse idle prefill_slab as decode Staging Slot 0 (0 MiB extra DynamicPool during decode;
                //      evict drafter during prefill >= ub so DynamicPool provides full 2-slot prefill staging!)
                //   4) Greedily minimize overflow FFN layers K using zero-drift host_drafter_fc and/or
                //      compact split-scale KV q6/q4 ONLY when they strictly reduce K (honoring CLI/Env overrides!).
                //   5) Verify BOTH local VRAM budget AND available host RAM safety (WP-H1 Mandates #1 & #2).
                auto_ctx = target_ctx_for_fit;
                int32_t ub_est = ov.n_ubatch.value_or(
                    ov.n_batch.value_or((min_rank_budget_mib >= 14336) ? 2048 : 1024));
                const bool host_embed_choice = ov.host_embed.value_or(true);
                const double driver_safety_mib = hw.is_windows ? 430.0 : 384.0;
                const double target_cap_mib    = std::max(4096.0, local_vram_cap_mib - driver_safety_mib);
                const double base_w_mib        = std::max(
                    0.0, dense_per_rank_mib - (host_embed_choice ? (embed_mib / static_cast<double>(plan.world_size)) : 0.0));
                const double ffn_layer_rank_mib = ffn_per_layer_mib / static_cast<double>(plan.world_size);
                const double staging_2slot_mib  = 2.0 * ffn_layer_rank_mib + 4.0;
                const bool   evict_explicit_off =
                    ov.spec_prefill_evict_tokens.has_value() && (*ov.spec_prefill_evict_tokens == 0);
                const double dflash_fc_mib =
                    input.drafter.has_value()
                        ? (static_cast<double>(input.drafter->dflash_fc_bytes) / static_cast<double>(kBytesPerMib))
                        : 0.0;

                struct TightPackCandidate {
                    KvDtype  kv_k             = KvDtype::Q8;
                    bool     host_fc          = false;
                    uint32_t k                = 0u;
                    bool     uses_slab        = false;
                    double   static_w_mib     = 0.0;
                    double   kv_mib           = 0.0;
                    double   scratch_mib      = 0.0;
                    double   ext_overhead_mib = 0.0;
                    double   dyn_pool_mib     = 0.0;
                };

                auto cand_total_vram_mib = [lora_mib](const TightPackCandidate& c) noexcept -> uint64_t {
                    return static_cast<uint64_t>(std::llround(std::max(0.0, c.static_w_mib))) +
                           static_cast<uint64_t>(std::llround(std::max(0.0, c.kv_mib))) +
                           static_cast<uint64_t>(std::llround(std::max(0.0, c.scratch_mib + c.ext_overhead_mib))) +
                           static_cast<uint64_t>(std::ceil(c.dyn_pool_mib)) +
                           lora_mib;
                };

                auto cand_host_stream_mib = [&](const TightPackCandidate& c, int32_t cand_ctx, int32_t cand_ub, bool dr_on) noexcept -> int64_t {
                    double h = (host_embed_choice ? embed_mib : 0.0) +
                               static_cast<double>(c.k) * ffn_per_layer_mib +
                               ((dr_on && c.host_fc) ? dflash_fc_mib : 0.0);
                    if (dense_host_sparse) {
                        h += static_cast<double>(estimate_sparse_kv_host_mib(
                            model, cand_ctx, plan.world_size, cand_ub, c.kv_k, eff_kv_v, plan.parallel_slots,
                            /*tight_single_kv=*/(plan.world_size == 1)));
                    }
                    return static_cast<int64_t>(std::ceil(h));
                };

                auto solve_best_pack = [&](int32_t cand_ctx, int32_t cand_ub, bool dr_on) -> TightPackCandidate {
                    const double prefill_slab_mib = estimate_dense_prefill_slab_mib(model, cand_ub, plan.world_size);
                    const double dec_scratch_mib  = estimate_compact_dense_decode_scratch_mib(
                        model, plan.world_size, plan.parallel_slots, cand_ctx);
                    const double scratch_est_mib  = prefill_slab_mib + dec_scratch_mib;
                    const double ext_ovh_mib      =
                        drv_ovh_mib +
                        estimate_tp_external_vram_mib(model, cand_ub, plan.world_size, dr_on, plan.tp_draft_shard);
                    const bool   can_reuse_prefill_slab =
                        (plan.world_size == 1) && (plan.parallel_slots == 1) &&
                        !evict_explicit_off && (prefill_slab_mib >= ffn_layer_rank_mib);
                    const bool has_fc = dr_on && input.drafter.has_value() && (input.drafter->dflash_fc_bytes > 0u);

                    auto eval_candidate = [&](KvDtype cand_k, bool cand_host_fc) -> TightPackCandidate {
                        TightPackCandidate c{};
                        c.kv_k             = cand_k;
                        c.host_fc          = dr_on && cand_host_fc;
                        c.kv_mib           = estimate_tight_dense_kv_mib(
                            model, cand_ctx, cand_ub, plan.world_size, cand_k, eff_kv_v, plan.parallel_slots,
                            /*tight_single_kv=*/(plan.world_size == 1), dense_host_sparse);
                        c.scratch_mib      = scratch_est_mib;
                        c.ext_overhead_mib = ext_ovh_mib;
                        const double draft_mib = dr_on
                                                     ? estimate_drafter_vram_mib(
                                                           input.drafter, plan.world_size, plan.tp_draft_shard, c.host_fc)
                                                     : 0.0;
                        const double dyn_k0   = dr_on ? (draft_mib + 4.0) : 2.0;
                        const double need_k0  = base_w_mib + lora_mib_d + c.kv_mib + c.scratch_mib + dyn_k0;

                        if (ov.overflow_ffn_layers.has_value()) {
                            c.k = std::min<uint32_t>(*ov.overflow_ffn_layers, model.block_count);
                        } else if (need_k0 <= target_cap_mib) {
                            c.k = 0u;
                        } else {
                            const double dyn_kpos = can_reuse_prefill_slab
                                                        ? (std::max(draft_mib, staging_2slot_mib) + 4.0)
                                                        : (draft_mib + staging_2slot_mib + 8.0);
                            const double excess   = std::max(0.0, base_w_mib + lora_mib_d + c.kv_mib + c.scratch_mib + dyn_kpos - target_cap_mib);
                            c.k = (ffn_layer_rank_mib > 0.0)
                                      ? std::min<uint32_t>(
                                            static_cast<uint32_t>(std::ceil(excess / ffn_layer_rank_mib)),
                                            model.block_count)
                                      : 0u;
                        }
                        c.uses_slab    = (c.k > 0u) && can_reuse_prefill_slab;
                        c.dyn_pool_mib = (c.k == 0u)
                                             ? dyn_k0
                                             : (c.uses_slab
                                                    ? (std::max(draft_mib, staging_2slot_mib) + 4.0)
                                                    : (draft_mib + staging_2slot_mib + 8.0));
                        c.static_w_mib = std::max(0.0, base_w_mib - static_cast<double>(c.k) * ffn_layer_rank_mib);
                        return c;
                    };

                    const bool base_host_fc = dr_on && ov.host_drafter_fc.value_or(false);
                    TightPackCandidate best_c = eval_candidate(eff_kv_k, base_host_fc);

                    if (!ov.overflow_ffn_layers.has_value() && best_c.k > 0u) {
                        const bool allow_auto_fc = !ov.host_drafter_fc.has_value() && has_fc && !base_host_fc;
                        const bool allow_auto_q6 = !ov.kv_k_dtype.has_value() && (eff_kv_k == KvDtype::Q8);
                        if (allow_auto_fc) {
                            const TightPackCandidate c_fc = eval_candidate(eff_kv_k, true);
                            if (c_fc.k < best_c.k) {
                                best_c = c_fc;
                            }
                        }
                        if (allow_auto_q6) {
                            const TightPackCandidate c_q6 = eval_candidate(KvDtype::Q6, best_c.host_fc);
                            if (c_q6.k < best_c.k) {
                                best_c = c_q6;
                            }
                        }
                        if (allow_auto_fc && allow_auto_q6) {
                            const TightPackCandidate c_both = eval_candidate(KvDtype::Q6, true);
                            if (c_both.k < best_c.k) {
                                best_c = c_both;
                            }
                        }
                    }
                    return best_c;
                };

                bool dr_active = (plan.draft_kind != DraftKind::None) && input.drafter.has_value();
                TightPackCandidate best = solve_best_pack(auto_ctx, ub_est, dr_active);

                auto fits_vram_and_ram = [&](const TightPackCandidate& c, int32_t cand_ctx, int32_t cand_ub, bool dr_on) -> bool {
                    const bool vram_ok = cand_total_vram_mib(c) <= min_rank_budget_mib;
                    const bool ram_ok  = (cand_host_stream_mib(c, cand_ctx, cand_ub, dr_on) + dense_eff_margin_est <=
                                          static_cast<int64_t>(avail_ram_mib));
                    return vram_ok && ram_ok;
                };

                // If initial DENSE_HOST_STREAM pack overflows VRAM or available host RAM,
                // progressively step down drafter and/or context/ubatch before rejecting cleanly.
                if (!ov.overflow_ffn_layers.has_value() && !fits_vram_and_ram(best, auto_ctx, ub_est, dr_active)) {
                    if (dr_active && !ov.draft_n_max.has_value()) {
                        const TightPackCandidate no_dr = solve_best_pack(auto_ctx, ub_est, false);
                        const bool improves_vram = (cand_total_vram_mib(best) > min_rank_budget_mib) &&
                                                   (cand_total_vram_mib(no_dr) < cand_total_vram_mib(best));
                        const bool improves_ram  = (cand_host_stream_mib(best, auto_ctx, ub_est, true) + dense_eff_margin_est >
                                                    static_cast<int64_t>(avail_ram_mib)) &&
                                                   (cand_host_stream_mib(no_dr, auto_ctx, ub_est, false) < cand_host_stream_mib(best, auto_ctx, ub_est, true));
                        if (fits_vram_and_ram(no_dr, auto_ctx, ub_est, false) || improves_vram || improves_ram) {
                            plan.warnings.push_back(
                                "Drafter disabled for DENSE_HOST_STREAM fit (keeps local VRAM <= " +
                                std::to_string(min_rank_budget_mib) + " MiB and host RAM <= " +
                                std::to_string(avail_ram_mib) + " MiB)");
                            plan.draft_kind     = DraftKind::None;
                            plan.tp_draft_shard = false;
                            dr_active           = false;
                            best                = no_dr;
                        }
                    }

                    if (!fits_vram_and_ram(best, auto_ctx, ub_est, dr_active)) {
                        struct StepTier {
                            int32_t ctx;
                            int32_t ub;
                        };
                        const StepTier step_tiers[] = {
                            {auto_ctx, 1024},
                            {16384,    1024},
                            {8192,      512},
                            {4096,      512},
                            {2048,      512},
                            {2048,      256},
                        };
                        for (const auto& st : step_tiers) {
                            const int32_t cand_ctx = ov.n_ctx.value_or(std::min(auto_ctx, st.ctx));
                            const int32_t cand_ub  = ov.n_ubatch.has_value()
                                                         ? *ov.n_ubatch
                                                         : (ov.n_batch.has_value() ? *ov.n_batch : std::min(ub_est, st.ub));
                            const TightPackCandidate stepped = solve_best_pack(cand_ctx, cand_ub, dr_active);
                            if (fits_vram_and_ram(stepped, cand_ctx, cand_ub, dr_active)) {
                                auto_ctx = cand_ctx;
                                ub_est   = cand_ub;
                                best     = stepped;
                                break;
                            }
                        }
                    }
                }

                const uint64_t final_vram_mib = cand_total_vram_mib(best);
                const int64_t  final_ram_mib  = cand_host_stream_mib(best, auto_ctx, ub_est, dr_active);
                const bool     vram_ok        = (final_vram_mib <= min_rank_budget_mib);
                const bool     ram_ok         = (final_ram_mib + dense_eff_margin_est <= static_cast<int64_t>(avail_ram_mib));

                if (!ram_ok && !user_forces_dense_stream) {
                    // Host RAM is too small to pin the streamed dense weights; fall back to ALL_VRAM
                    // if the model fits in VRAM without streaming, else reject cleanly!
                    if (rank_static_dense_at(0u) + lora_mib_d + kDenseMinScratchMib + dense_min_kv_mib <= local_vram_cap_mib) {
                        dense_host_stream_active = false;
                        plan.warnings.push_back(
                            "Skipped DENSE_HOST_STREAM (requires " + std::to_string(final_ram_mib + dense_eff_margin_est) +
                            " MiB host RAM > " + std::to_string(avail_ram_mib) +
                            " MiB available); falling back to ALL_VRAM local fit");
                    } else {
                        plan.supported     = false;
                        plan.reject_reason = "OOM guard: DENSE_HOST_STREAM on " + rank_gpu_label(0u) + " requires " +
                                             std::to_string(final_ram_mib) + " MiB streamed host weights + " +
                                             std::to_string(dense_eff_margin_est) +
                                             " MiB OS margin (" + std::to_string(final_ram_mib + dense_eff_margin_est) +
                                             " MiB total) vs " + std::to_string(avail_ram_mib) +
                                             " MiB available host RAM (VRAM zones: Weights=" +
                                             std::to_string(static_cast<uint64_t>(std::llround(best.static_w_mib))) +
                                             " + KV=" + std::to_string(static_cast<uint64_t>(std::llround(best.kv_mib))) +
                                             " + Scratch=" + std::to_string(static_cast<uint64_t>(std::llround(best.scratch_mib + best.ext_overhead_mib))) +
                                             " + Draft=" + std::to_string(static_cast<uint64_t>(std::ceil(best.dyn_pool_mib))) +
                                             " + Vision=0 + LoRA=" + std::to_string(lora_mib) +
                                             " MiB); Fix: use a smaller quant, close host apps to free RAM, or disable drafter (-md)";
                        return plan;
                    }
                } else if (!vram_ok && !ov.overflow_ffn_layers.has_value() && !ov.n_ctx.has_value()) {
                    plan.supported     = false;
                    plan.reject_reason = "OOM guard: even with " + std::to_string(best.k) + "/" +
                                         std::to_string(model.block_count) +
                                         " FFN layers streamed from host RAM, " + rank_gpu_label(0u) +
                                         " requires " + std::to_string(final_vram_mib) +
                                         " MiB vs " + std::to_string(min_rank_budget_mib) +
                                         " MiB budget (Weights=" +
                                         std::to_string(static_cast<uint64_t>(std::llround(best.static_w_mib))) +
                                         " + KV=" + std::to_string(static_cast<uint64_t>(std::llround(best.kv_mib))) +
                                         " + Scratch=" + std::to_string(static_cast<uint64_t>(std::llround(best.scratch_mib + best.ext_overhead_mib))) +
                                         " + Draft=" + std::to_string(static_cast<uint64_t>(std::ceil(best.dyn_pool_mib))) +
                                         " + Vision=0 + LoRA=" + std::to_string(lora_mib) +
                                         " MiB); Fix: use a smaller quant, lower --ctx-size / -ctk q8 -ctv q4, disable -md, or use multi-GPU --tp 2";
                    return plan;
                } else {
                    dense_host_stream_active        = true;
                    dense_stream_ub_chosen          = ub_est;
                    plan.host_arena_mode            = HostArenaMode::DenseHostStream;
                    plan.src_dense_host_stream      = ov.dense_host_stream.has_value() ? ov.src_dense_host_stream : SettingSource::Autopilot;
                    plan.host_embed                 = host_embed_choice;
                    plan.src_host_embed             = ov.host_embed.has_value() ? ov.src_host_embed : SettingSource::Autopilot;
                    auto_kv_k                       = best.kv_k;
                    plan.host_drafter_fc            = dr_active && best.host_fc;
                    plan.src_host_drafter_fc        = ov.host_drafter_fc.has_value() ? ov.src_host_drafter_fc : SettingSource::Autopilot;
                    plan.host_stream_ffn_layers     = best.k;
                    plan.src_overflow_ffn           = ov.overflow_ffn_layers.has_value() ? ov.src_overflow_ffn : SettingSource::Autopilot;
                    plan.prefill_slab_decode_staging = best.uses_slab;
                    plan.dynamic_pool_bytes         = static_cast<uint64_t>(std::ceil(best.dyn_pool_mib)) * kBytesPerMib;
                    plan.planned_static_weights_mib = static_cast<uint64_t>(std::llround(best.static_w_mib));
                    plan.planned_state_kv_mib       = static_cast<uint64_t>(std::llround(best.kv_mib));
                    plan.planned_scratch_mib        = static_cast<uint64_t>(std::llround(best.scratch_mib + best.ext_overhead_mib));
                    plan.planned_dynamic_pool_mib   = static_cast<uint64_t>(std::ceil(best.dyn_pool_mib));

                    plan.notes.push_back(
                        "Enabled DENSE_HOST_STREAM (host_embed=" + std::string(plan.host_embed ? "on" : "off") +
                        ", host_drafter_fc=" + std::string(plan.host_drafter_fc ? "on" : "off") +
                        ", overflow_ffn_layers=" + std::to_string(plan.host_stream_ffn_layers) + "/" +
                        std::to_string(model.block_count) +
                        ", kv=" + std::string(kv_dtype_name(best.kv_k)) + "/" + std::string(kv_dtype_name(eff_kv_v)) +
                        ", zones=" + std::to_string(plan.planned_static_weights_mib) + "/" +
                        std::to_string(plan.planned_state_kv_mib) + "/" +
                        std::to_string(plan.planned_scratch_mib) + "/" +
                        std::to_string(plan.planned_dynamic_pool_mib) + " MiB" +
                        ", dynamic_pool=" + std::to_string(plan.planned_dynamic_pool_mib) +
                        " MiB) to fit strictly inside " + std::to_string(min_rank_budget_mib) +
                        " MiB local VRAM budget (0 MiB WDDM Shared spill)");
                }
            }

            if (!dense_host_stream_active) {
                // ALL_VRAM tight-VRAM fit (either fits cleanly in ALL_VRAM, or user passed --no-dense-host-stream,
                // or host RAM insufficient for streaming / unified APU). Keep total VRAM strictly inside local budget (0 MiB Shared spill).
                plan.host_arena_mode        = HostArenaMode::AllVram;
                plan.host_embed             = ov.host_embed.value_or(false);
                plan.host_drafter_fc        = false;
                plan.host_stream_ffn_layers = 0u;
                plan.src_dense_host_stream  = ov.dense_host_stream.has_value() ? ov.src_dense_host_stream : SettingSource::Autopilot;
                plan.src_host_embed         = ov.host_embed.has_value() ? ov.src_host_embed : SettingSource::Autopilot;

                const int32_t nominal_ub =
                    (min_rank_budget_mib >= 18432) ? 4096 :
                    (min_rank_budget_mib >= 12288) ? 2048 : 1024;

                auto all_ranks_fit_allvram = [&](int32_t ctx_cand, int32_t ub_cand, bool dr_on, bool use_free_cap) -> bool {
                    const uint32_t cand_taps = dr_on ? estimate_drafter_tap_layers(plan.draft_kind, input.drafter) : 0u;
                    const double kv_mib = estimate_tight_dense_kv_mib(
                        model, ctx_cand, ub_cand, plan.world_size, auto_kv_k, auto_kv_v, plan.parallel_slots,
                        /*tight_single_kv=*/false, dense_host_sparse);
                    const double sc_mib =
                        estimate_allvram_dense_scratch_mib(
                            model, ub_cand, plan.world_size, plan.parallel_slots, ctx_cand, cand_taps) +
                        estimate_tp_external_vram_mib(
                            model, ub_cand, plan.world_size, dr_on, plan.tp_draft_shard) +
                        drv_ovh_mib;
                    for (size_t r = 0; r < plan.ranks.size(); ++r) {
                        const bool r_has_dr = dr_on && input.drafter.has_value() && (r == 0u || plan.tp_draft_shard);
                        const double dyn_mib = r_has_dr
                                                   ? (estimate_drafter_vram_mib(input.drafter, plan.world_size, plan.tp_draft_shard, false) + 4.0)
                                                   : 2.0;
                        const uint64_t req_mib =
                            static_cast<uint64_t>(std::llround(rank_static_dense_at(r))) +
                            static_cast<uint64_t>(std::llround(kv_mib)) +
                            static_cast<uint64_t>(std::llround(sc_mib)) +
                            static_cast<uint64_t>(std::ceil(dyn_mib)) +
                            lora_mib;
                        const uint64_t cap_mib = use_free_cap ? plan.ranks[r].vram_free_mib : rank_budget_mib_at(r);
                        if (req_mib > cap_mib) {
                            return false;
                        }
                    }
                    return true;
                };

                bool dr_on = (plan.draft_kind != DraftKind::None) && input.drafter.has_value();
                if (dr_on && !all_ranks_fit_allvram(4096, 512, true, false)) {
                    const uint32_t dr_taps = estimate_drafter_tap_layers(plan.draft_kind, input.drafter);
                    const uint64_t req_mib = static_cast<uint64_t>(
                        std::ceil(rank_static_dense_at(0u) + lora_mib_d + draft_rank0_overhead_mib +
                                  estimate_tight_dense_kv_mib(model, 4096, 512, plan.world_size, auto_kv_k, auto_kv_v, plan.parallel_slots, false, dense_host_sparse) +
                                  estimate_allvram_dense_scratch_mib(model, 512, plan.world_size, plan.parallel_slots, 4096, dr_taps) +
                                  estimate_tp_external_vram_mib(model, 512, plan.world_size, true, plan.tp_draft_shard) +
                                  drv_ovh_mib));
                    plan.warnings.push_back(
                        "Drafter disabled for ALL_VRAM local-VRAM fit (" + std::to_string(req_mib) +
                        " MiB exceeds " + std::to_string(min_rank_budget_mib) +
                        " MiB local VRAM budget; enable --dense-host-stream to run drafter with 0 MiB WDDM Shared spill)");
                    plan.draft_kind       = DraftKind::None;
                    plan.tp_draft_shard   = false;
                    plan.host_drafter_fc  = false;
                    dr_on                 = false;
                    dense_tight_local_fit = true;
                }

                static constexpr int32_t kCtxTiers[] = {131072, 65536, 32768, 16384, 8192, 4096, 2048};
                int32_t chosen_ctx = std::min<int32_t>(4096, tier_max_ctx);
                bool    fit_found  = false;
                for (int32_t cand : kCtxTiers) {
                    if (cand > tier_max_ctx) {
                        continue;
                    }
                    if (!dense_tight_local_fit && all_ranks_fit_allvram(cand, nominal_ub, dr_on, false)) {
                        chosen_ctx = cand;
                        fit_found  = true;
                        break;
                    }
                    if (all_ranks_fit_allvram(cand, 512, dr_on, false)) {
                        chosen_ctx            = cand;
                        fit_found             = true;
                        dense_tight_local_fit = true;
                        break;
                    }
                    if (all_ranks_fit_allvram(cand, 256, dr_on, false)) {
                        chosen_ctx            = cand;
                        fit_found             = true;
                        dense_tight_local_fit = true;
                        dense_tight_ub_cap    = 256;
                        break;
                    }
                }
                if (!fit_found) {
                    if (user_forbids_dense_stream) {
                        // Explicit --no-dense-host-stream fallback to dedicated free VRAM when conservative
                        // DXGI budget is tighter than model weights (honest warning emitted).
                        for (int32_t cand : kCtxTiers) {
                            if (cand > tier_max_ctx) {
                                continue;
                            }
                            if (all_ranks_fit_allvram(cand, 512, dr_on, true)) {
                                chosen_ctx = cand;
                                break;
                            }
                        }
                        plan.warnings.push_back(
                            "Tight local VRAM budget (" + std::to_string(min_rank_budget_mib) +
                            " MiB); capped context to " + std::to_string(chosen_ctx) +
                            " with KV=q8/q4 (enable --dense-host-stream for larger context/drafter headroom)");
                        dense_tight_local_fit = true;
                    } else {
                        const uint32_t fail_taps = dr_on ? estimate_drafter_tap_layers(plan.draft_kind, input.drafter) : 0u;
                        const uint64_t w_mib  = static_cast<uint64_t>(std::ceil(rank_static_dense_at(0u)));
                        const uint64_t kv_mib = static_cast<uint64_t>(std::ceil(estimate_tight_dense_kv_mib(
                            model, 2048, 256, plan.world_size, auto_kv_k, auto_kv_v, plan.parallel_slots, false, dense_host_sparse)));
                        const uint64_t sc_mib = static_cast<uint64_t>(std::ceil(
                            estimate_allvram_dense_scratch_mib(model, 256, plan.world_size, plan.parallel_slots, 2048, fail_taps) +
                            estimate_tp_external_vram_mib(model, 256, plan.world_size, dr_on, plan.tp_draft_shard) +
                            drv_ovh_mib));
                        const uint64_t req_m  = w_mib + kv_mib + sc_mib + lora_mib;
                        plan.supported     = false;
                        plan.reject_reason = "OOM guard: ALL_VRAM dense fit on " + rank_gpu_label(0u) +
                                             " requires " + std::to_string(req_m) + " MiB vs " +
                                             std::to_string(min_rank_budget_mib) +
                                             " MiB budget even at ctx=2048, ubatch=256 (Weights=" +
                                             std::to_string(w_mib) + " + KV=" + std::to_string(kv_mib) +
                                             " + Scratch=" + std::to_string(sc_mib) +
                                             " + Draft=0 + Vision=0 + LoRA=" + std::to_string(lora_mib) + " MiB); "
                                             "Fix: enable --dense-host-stream, use a smaller quant, lower --ctx-size, or use multi-GPU --tp 2";
                        return plan;
                    }
                } else if (chosen_ctx <= 32768 && (rank_static_dense_at(0u) + lora_mib_d + 1536.0 > local_vram_cap_mib)) {
                    dense_tight_local_fit = true;
                    plan.notes.push_back(
                        "Sized context=" + std::to_string(chosen_ctx) +
                        " with KV=q8/q4 to stay strictly inside " + std::to_string(min_rank_budget_mib) +
                        " MiB local VRAM budget (0 MiB WDDM Shared spill)");
                }
                auto_ctx = chosen_ctx;
            }
        }
    } else {
        // MoE models
        if (model.architecture == "hy_v4_flash") {
            auto_kv_k = KvDtype::Q8;
            auto_kv_v = KvDtype::Q8;
            if (min_rank_budget_mib >= 22528)      auto_ctx = 262144;
            else if (min_rank_budget_mib >= 18432) auto_ctx = 131072;
            else if (min_rank_budget_mib >= 14336) auto_ctx = 65536;
            else if (min_rank_budget_mib >= 10240) auto_ctx = 32768;
            else                                   auto_ctx = 16384;
        } else if (model.architecture == "nemotron_h_moe") {
            auto_kv_k = KvDtype::Q8;
            auto_kv_v = KvDtype::Q4;
            if (min_rank_budget_mib >= 13312)      auto_ctx = 262144;
            else if (min_rank_budget_mib >= 10240) auto_ctx = 131072;
            else                                   auto_ctx = 65536;
        } else {
            // qwen4exp, nemochonk
            auto_kv_k = KvDtype::Q8;
            auto_kv_v = KvDtype::Q4;
            if (min_rank_budget_mib >= 18432)      auto_ctx = 262144;
            else if (min_rank_budget_mib >= 14336) auto_ctx = 131072;
            else if (min_rank_budget_mib >= 10240) auto_ctx = 65536;
            else if (min_rank_budget_mib >= 8192)  auto_ctx = 32768;
            else                                   auto_ctx = 16384;
        }
    }

    if (model.context_length > 0 && auto_ctx > static_cast<int32_t>(model.context_length)) {
        auto_ctx = static_cast<int32_t>(model.context_length);
    }
    if (plan.is_same_gpu_tp && auto_ctx > 16384) {
        auto_ctx = 16384;
    }

    plan.kv_k_dtype = ov.kv_k_dtype.value_or(auto_kv_k);
    plan.src_kv_k   = ov.kv_k_dtype.has_value() ? ov.src_kv_k : SettingSource::Autopilot;
    plan.kv_v_dtype = ov.kv_v_dtype.value_or(auto_kv_v);
    plan.src_kv_v   = ov.kv_v_dtype.has_value() ? ov.src_kv_v : SettingSource::Autopilot;
    plan.n_ctx      = ov.n_ctx.value_or(auto_ctx);
    plan.src_ctx    = ov.n_ctx.has_value() ? ov.src_ctx : SettingSource::Autopilot;

    // 8. Smooth Proportional Free-RAM Sizing (16 GB - 256+ GB, incl. 24/48/80/96/192 GB).
    // (base_margin and min_margin were precomputed above before step 7 so DenseHostStream shares identical margins.)

    // Check if MoE model fits 100% in VRAM (single-GPU all-VRAM MoE fit check, and multi-GPU TP for nemotron_h_moe).
    bool moe_all_vram = false;
    bool nemotron_all_vram_used_host_embed = false;
    bool nemotron_all_vram_used_host_fc    = false;
    if (model.is_moe() && !plan.is_unified_apu) {
        if (model.architecture == "nemotron_h_moe") {
            const bool tight_discrete = (min_rank_budget_mib <= 21504u);
            const int32_t est_ub =
                ov.n_ubatch.value_or(ov.n_batch.value_or(
                    (plan.world_size >= 2 && min_rank_budget_mib >= 18432u)
                        ? 2048
                        : (tight_discrete ? 2048 : 4096)));
            const bool has_dr = (plan.draft_kind != DraftKind::None) && input.drafter.has_value();
            const uint32_t taps = has_dr ? estimate_drafter_tap_layers(plan.draft_kind, input.drafter) : 0u;
            const bool est_skip_taps = ov.spec_skip_prefill_taps.value_or(
                has_dr && plan.parallel_slots == 1 && plan.n_ctx >= 65536);
            const double kv_mib = estimate_nemotron_h_moe_state_kv_mib(
                model, plan.n_ctx, plan.world_size, plan.kv_k_dtype, plan.kv_v_dtype,
                ov.kv_host_sparse.value_or(false), plan.parallel_slots);
            const double sc_mib =
                estimate_nemotron_h_moe_scratch_mib(
                    model, est_ub, plan.world_size, plan.parallel_slots, plan.n_ctx, taps,
                    est_skip_taps) +
                estimate_tp_external_vram_mib(model, est_ub, plan.world_size, has_dr, plan.tp_draft_shard) +
                estimate_runtime_driver_overhead_mib(hw.is_windows, plan.is_same_gpu_tp, plan.world_size);
            const double safety_mib = hw.is_windows ? 192.0 : 128.0;
            const bool compact_q =
                (model.dominant_weight_quant == GgufQuantType::IQ4_NL ||
                 model.dominant_weight_quant == GgufQuantType::Q2_0 ||
                 model.dominant_weight_quant == GgufQuantType::Q4_0 ||
                 model.dominant_weight_quant == GgufQuantType::Q4_1 ||
                 model.dominant_weight_quant == GgufQuantType::Q8_0 ||
                 model.dominant_weight_quant == GgufQuantType::MXFP4 ||
                 model.dominant_weight_quant == GgufQuantType::NVFP4 ||
                 model.dominant_weight_quant == GgufQuantType::BF16 ||
                 model.dominant_weight_quant == GgufQuantType::F16 ||
                 model.dominant_weight_quant == GgufQuantType::FP8);
            const double moe_pack_mult = compact_q ? 1.018 : 1.080;

            auto check_all_ranks_fit = [&](bool try_host_embed, bool try_host_fc) -> bool {
                if (plan.ranks.empty()) return false;
                for (size_t r = 0; r < plan.ranks.size(); ++r) {
                    const double w_share = (plan.ranks[r].shard_weight > 0.0)
                                               ? plan.ranks[r].shard_weight
                                               : (1.0 / static_cast<double>(std::max<int32_t>(1, plan.world_size)));
                    const double dense_r = estimate_nemotron_rank_static_dense_mib(
                        dense_mib, embed_mib, plan.world_size, w_share, try_host_embed) * 1.075;
                    const double exp_frac = nemotron_h_moe_rank_moe_frac(model, plan.world_size, r);
                    const bool r_has_dr = has_dr && (r == 0u || plan.tp_draft_shard);
                    const double dr_mib = r_has_dr
                                              ? (estimate_drafter_vram_mib(
                                                     input.drafter, plan.world_size, plan.tp_draft_shard,
                                                     try_host_fc && plan.world_size == 1) + 4.0)
                                              : 2.0;
                    const double req_r = dense_r + lora_mib_d + moe_mib * exp_frac * moe_pack_mult +
                                         kv_mib + sc_mib + dr_mib + safety_mib;
                    if (req_r > static_cast<double>(rank_budget_mib_at(r))) {
                        return false;
                    }
                }
                return true;
            };

            const bool init_he = ov.host_embed.value_or(false);
            const bool init_fc = ov.host_drafter_fc.value_or(false);
            if (check_all_ranks_fit(init_he, init_fc)) {
                moe_all_vram = true;
            } else if (!ov.host_embed.has_value() &&
                       (static_cast<int64_t>(std::ceil(embed_mib)) + base_margin <= static_cast<int64_t>(avail_ram_mib))) {
                if (check_all_ranks_fit(true, init_fc)) {
                    moe_all_vram                      = true;
                    nemotron_all_vram_used_host_embed = true;
                } else if (!ov.host_drafter_fc.has_value() && has_dr && plan.world_size == 1 &&
                           input.drafter->dflash_fc_bytes > 0u &&
                           check_all_ranks_fit(true, true)) {
                    moe_all_vram                      = true;
                    nemotron_all_vram_used_host_embed = true;
                    nemotron_all_vram_used_host_fc    = true;
                }
            }
        } else if (plan.world_size == 1) {
            const double kv_mib = estimate_kv_per_rank_mib(
                model, plan.n_ctx, 1, plan.kv_k_dtype, plan.kv_v_dtype, ov.kv_host_sparse.value_or(false), plan.parallel_slots);
            const double total_vram_needed = dense_mib + lora_mib_d + moe_mib + kv_mib + draft_rank0_overhead_mib + 1536.0;
            if (total_vram_needed <= static_cast<double>(min_rank_budget_mib)) {
                moe_all_vram = true;
            }
        }
    }

    int64_t eff_margin = ov.arena_margin_mib.value_or(base_margin);
    plan.src_margin    = ov.arena_margin_mib.has_value() ? ov.src_margin : SettingSource::Autopilot;

    int64_t host_avail_after_extras = static_cast<int64_t>(avail_ram_mib);
    bool is_partial_streaming = false;

    if (!model.is_moe()) {
        if (!dense_host_stream_active) {
            plan.host_arena_mode = HostArenaMode::AllVram;
        }
    } else if (moe_all_vram) {
        plan.host_arena_mode = HostArenaMode::AllVram;
    } else {
        // MoE host backing: determine PIN_ALL/WIN_PAGE_CACHE vs PARTIAL_LRU/WIN_DIRECT_IO_ARENA.
        const int64_t moe_mib_i64 = static_cast<int64_t>(std::ceil(moe_mib));
        int64_t room = static_cast<int64_t>(avail_ram_mib) - eff_margin;

        // Generalized -1024 MiB PIN_ALL rescue nudge if routed experts barely miss fitting 100% in RAM.
        if (!ov.arena_margin_mib.has_value() && moe_mib_i64 > room &&
            moe_mib_i64 <= room + 1024 && eff_margin >= 3072) {
            eff_margin -= 1024;
            room       += 1024;
            plan.notes.push_back("Applied -1024 MiB margin rescue nudge to keep MoE experts 100% RAM-resident");
        }

        if (moe_mib_i64 <= room) {
            plan.host_arena_mode = hw.is_windows ? HostArenaMode::WinPageCache : HostArenaMode::LinuxPinAll;
            is_partial_streaming = false;
        } else {
            plan.host_arena_mode = hw.is_windows ? HostArenaMode::WinDirectIoArena : HostArenaMode::LinuxPartialLru;
            is_partial_streaming = true;

            if (!ov.arena_margin_mib.has_value()) {
                const double partial_pct = hw.is_windows ? 0.15 : 0.11;
                int64_t pm = floor_512(static_cast<int64_t>(std::llround(static_cast<double>(avail_ram_mib) * partial_pct)));
                if (avail_ram_mib >= 49152) {
                    pm = std::max<int64_t>(pm, hw.is_windows ? 7168 : 6144);
                } else {
                    pm = std::max<int64_t>(pm, min_margin);
                }
                if (plan.world_size >= 2) {
                    pm += 2048;
                }
                // Active-pressure cushion when > 25% of total RAM is already occupied.
                if (in_use_mib * 4 > total_ram_mib) {
                    const uint64_t excess = in_use_mib - (total_ram_mib / 4);
                    const int64_t cushion = std::min<int64_t>(2048, floor_512(static_cast<int64_t>(excess / 16)));
                    pm += cushion;
                }
                const int64_t max_partial_cap = floor_512(static_cast<int64_t>(
                    std::llround(static_cast<double>(avail_ram_mib) * (hw.is_windows ? 0.25 : 0.20))));
                eff_margin = std::min<int64_t>(pm, std::max<int64_t>(min_margin, max_partial_cap));
            }
        }
    }
    plan.arena_margin_mib = eff_margin;

    // 9. Long-context & prefill reclamation knobs (guarded so they never force PARTIAL streaming).
    const double dense_host_stream_mib =
        dense_host_stream_active
            ? ((plan.host_embed ? embed_mib : 0.0) +
               static_cast<double>(plan.host_stream_ffn_layers) * ffn_per_layer_mib +
               ((plan.host_drafter_fc && plan.draft_kind != DraftKind::None && input.drafter.has_value())
                    ? (static_cast<double>(input.drafter->dflash_fc_bytes) / static_cast<double>(kBytesPerMib))
                    : 0.0))
            : 0.0;

    const int32_t est_dense_ub = ov.n_ubatch.value_or(
        ov.n_batch.value_or(
            dense_host_stream_active
                ? ((dense_stream_ub_chosen > 0) ? dense_stream_ub_chosen : ((min_rank_budget_mib >= 14336) ? 2048 : 1024))
                : ((dense_tight_ub_cap > 0) ? dense_tight_ub_cap
                                            : (dense_tight_local_fit ? 512
                                                                     : ((min_rank_budget_mib >= 18432) ? 4096
                                                                                                       : ((min_rank_budget_mib >= 12288) ? 2048 : 1024))))));
    const int64_t sparse_host_mib = estimate_sparse_kv_host_mib(
        model, plan.n_ctx, plan.world_size, est_dense_ub, plan.kv_k_dtype, plan.kv_v_dtype,
        plan.parallel_slots, dense_host_stream_active && (plan.world_size == 1));

    // --mmproj-lazy-gpu (default ON on discrete GPUs when host RAM comfortably fits; OFF on Strix Halo UMA)
    const int64_t mmproj_mib = static_cast<int64_t>((ov.mmproj_bytes + kBytesPerMib - 1) / kBytesPerMib);
    bool auto_mmproj_lazy = false;
    if (ov.has_mmproj && !plan.is_unified_apu && !is_partial_streaming) {
        const int64_t base_host_mib = model.is_moe()
                                          ? (moe_all_vram ? 0 : static_cast<int64_t>(std::ceil(moe_mib)))
                                          : (static_cast<int64_t>(std::ceil(dense_host_stream_mib)) +
                                             (dense_host_sparse ? sparse_host_mib : 0));
        const int64_t needed = base_host_mib + mmproj_mib + eff_margin + 2048;
        if (needed <= host_avail_after_extras) {
            auto_mmproj_lazy = true;
        }
    }
    plan.mmproj_lazy_gpu    = ov.mmproj_lazy_gpu.value_or(auto_mmproj_lazy);
    plan.src_mmproj_lazy    = ov.mmproj_lazy_gpu.has_value() ? ov.src_mmproj_lazy : SettingSource::Autopilot;
    plan.mmproj_gpu_ttl_sec = ov.mmproj_gpu_ttl_sec.value_or(30);
    if (plan.mmproj_lazy_gpu) {
        host_avail_after_extras = std::max<int64_t>(0, host_avail_after_extras - mmproj_mib);
    }

    // --kv-host-sparse (Auto stays false on dense models; explicit --kv-host-sparse activates HostMappedSparse KV)
    bool auto_host_sparse = false;
    if ((model.architecture == "qwen4exp" || model.architecture == "nemochonk") &&
        !plan.is_unified_apu && !is_partial_streaming && sparse_host_mib > 0) {
        const int64_t needed = static_cast<int64_t>(std::ceil(moe_mib)) + sparse_host_mib + eff_margin + 2048;
        if (needed <= host_avail_after_extras) {
            const double post_dense_vram = std::max(
                1024.0, static_cast<double>(min_rank_budget_mib) - dense_per_rank_mib - 1024.0);
            const double sparse_per_rank =
                estimate_kv_per_rank_mib(model, plan.n_ctx, plan.world_size, plan.kv_k_dtype, plan.kv_v_dtype, false, plan.parallel_slots) -
                estimate_kv_per_rank_mib(model, plan.n_ctx, plan.world_size, plan.kv_k_dtype, plan.kv_v_dtype, true, plan.parallel_slots);

            const bool high_vram_multi_gpu = (plan.world_size >= 2 && min_rank_free_mib >= 18432);
            if (high_vram_multi_gpu) {
                if (sparse_per_rank >= 3584.0 && (sparse_per_rank / post_dense_vram) >= 0.22) {
                    auto_host_sparse = true;
                }
            } else {
                if ((plan.n_ctx > 262144 && min_rank_free_mib < 32768) ||
                    (sparse_per_rank >= 1536.0 && (sparse_per_rank / post_dense_vram) >= 0.14)) {
                    auto_host_sparse = true;
                }
            }
        }
    }
    plan.kv_host_sparse  = ov.kv_host_sparse.value_or(auto_host_sparse);
    plan.src_host_sparse = ov.kv_host_sparse.has_value() ? ov.src_host_sparse : SettingSource::Autopilot;
    if (plan.kv_host_sparse) {
        host_avail_after_extras = std::max<int64_t>(0, host_avail_after_extras - sparse_host_mib);
    }

    // --ubatch-fit-nkv
    const bool auto_ubatch_fit =
        !plan.is_unified_apu &&
        (model.is_moe() || dense_host_stream_active || dense_tight_local_fit);
    plan.ubatch_fit_nkv = ov.ubatch_fit_nkv.value_or(auto_ubatch_fit);
    plan.src_ubatch_fit = ov.ubatch_fit_nkv.has_value() ? ov.src_ubatch_fit : SettingSource::Autopilot;

    // --spec-prefill-evict & --spec-skip-prefill-taps
    const bool has_dflash_or_dspine =
        (plan.draft_kind == DraftKind::DFlash2 || plan.draft_kind == DraftKind::DSpine);
    int32_t auto_spec_evict = 0;
    if (has_dflash_or_dspine && plan.parallel_slots == 1 && !plan.is_unified_apu && !is_partial_streaming) {
        if (model.is_moe() && !moe_all_vram) {
            const bool vram_tight = (min_rank_free_mib < 22528) || (plan.n_ctx >= 524288 && min_rank_free_mib < 32768);
            const int64_t headroom_for_shadow =
                host_avail_after_extras - static_cast<int64_t>(std::ceil(moe_mib)) - eff_margin;
            if (vram_tight && headroom_for_shadow >= static_cast<int64_t>(draft_rank0_overhead_mib) + 2048) {
                auto_spec_evict = 16384;
            }
        } else if (!model.is_moe() && (dense_host_stream_active || dense_tight_local_fit)) {
            const int64_t headroom_for_shadow =
                host_avail_after_extras - static_cast<int64_t>(std::ceil(dense_host_stream_mib)) - eff_margin;
            if (headroom_for_shadow >= static_cast<int64_t>(draft_rank0_overhead_mib) + 2048) {
                auto_spec_evict = plan.prefill_slab_decode_staging ? 1024 : 16384;
            }
        }
    }
    plan.spec_prefill_evict_tokens = ov.spec_prefill_evict_tokens.value_or(auto_spec_evict);
    plan.src_spec_evict            = ov.spec_prefill_evict_tokens.has_value() ? ov.src_spec_evict : SettingSource::Autopilot;

    const bool auto_skip_taps =
        (has_dflash_or_dspine && plan.parallel_slots == 1 && !plan.is_unified_apu &&
         ((model.is_moe() && (plan.spec_prefill_evict_tokens > 0 || plan.n_ctx >= 65536)) ||
          (!model.is_moe() && (dense_host_stream_active || dense_tight_local_fit || plan.spec_prefill_evict_tokens > 0))));
    plan.spec_skip_prefill_taps = ov.spec_skip_prefill_taps.value_or(auto_skip_taps);
    plan.src_skip_taps          = ov.spec_skip_prefill_taps.has_value() ? ov.src_skip_taps : SettingSource::Autopilot;

    // 10. PLE residency & --cache-ram / --cache-disk sizing.
    const int64_t resident_host_model_mib =
        !model.is_moe()
            ? static_cast<int64_t>(std::ceil(
                  dense_host_stream_mib +
                  (plan.spec_prefill_evict_tokens > 0 ? draft_rank0_overhead_mib : 0.0)))
            : (moe_all_vram
                   ? 0
                   : (is_partial_streaming ? host_avail_after_extras : static_cast<int64_t>(std::ceil(moe_mib))));

    bool auto_ple_ram = false;
    if (ple_mib > 0.0 && !is_partial_streaming) {
        const int64_t ple_i64 = static_cast<int64_t>(std::ceil(ple_mib));
        const int64_t user_cram = ov.cache_ram_mib.value_or(0);
        if (resident_host_model_mib + ple_i64 + 2 * eff_margin + user_cram <= host_avail_after_extras) {
            auto_ple_ram = true;
        }
    }
    plan.ple_in_ram  = ov.ple_in_ram.value_or(auto_ple_ram);
    plan.src_ple_ram = ov.ple_in_ram.has_value() ? ov.src_ple_ram : SettingSource::Autopilot;

    const int64_t ple_charged_mib = plan.ple_in_ram ? static_cast<int64_t>(std::ceil(ple_mib)) : 0;
    const int64_t post_resident_headroom =
        host_avail_after_extras - resident_host_model_mib - ple_charged_mib - eff_margin;

    int64_t auto_cache_ram = 0;
    if (!is_partial_streaming && post_resident_headroom >= 6144) {
        const bool disk_backed_ple = (ple_mib > 0.0 && !plan.ple_in_ram);
        const double rate = disk_backed_ple
                                ? (hw.is_windows ? 0.25 : 0.30)
                                : (hw.is_windows ? 0.40 : 0.45);
        int64_t cap = disk_backed_ple ? 12288 : 32768;
        if (plan.is_unified_apu) {
            cap = std::min<int64_t>(cap, 8192);
        }
        auto_cache_ram = std::clamp<int64_t>(
            floor_512(static_cast<int64_t>(std::llround(static_cast<double>(post_resident_headroom - 4096) * rate))),
            1024,
            cap);
    }

    plan.cache_ram_mib  = ov.cache_ram_mib.value_or(auto_cache_ram);
    plan.src_cache_ram  = ov.cache_ram_mib.has_value() ? ov.src_cache_ram : SettingSource::Autopilot;
    plan.cache_disk_mib = ov.cache_disk_mib.value_or(16384); // ON by default (ADR-0009)
    plan.src_cache_disk = ov.cache_disk_mib.has_value() ? ov.src_cache_disk : SettingSource::Autopilot;

    if (is_partial_streaming && avail_ram_mib < 36864) {
        plan.ctx_checkpoints      = 2;
        plan.cache_ram_park_ckpts = 0;
    } else if (is_partial_streaming || plan.cache_ram_mib == 0) {
        plan.ctx_checkpoints      = 4;
        plan.cache_ram_park_ckpts = 0;
    } else {
        plan.ctx_checkpoints      = 8;
        plan.cache_ram_park_ckpts = 2;
    }

    // 11. Batch / ubatch, VRAM reserve, OOM spare, drafter & MoE tail-skip sizing
    //     (strict precedence: CLI > Env > Tuned Profile > Autopilot > Default).
    int32_t auto_batch = 4096;
    if (!model.is_moe()) {
        if (dense_host_stream_active) {
            auto_batch = (dense_stream_ub_chosen > 0)
                             ? dense_stream_ub_chosen
                             : ((min_rank_budget_mib >= 14336) ? 2048 : 1024);
        } else if (dense_tight_ub_cap > 0) {
            auto_batch = dense_tight_ub_cap;
        } else if (dense_tight_local_fit) {
            auto_batch = 512;
        } else if (min_rank_budget_mib >= 18432) {
            auto_batch = 4096;
        } else if (min_rank_budget_mib >= 12288) {
            auto_batch = 2048;
        } else {
            auto_batch = 1024;
        }
    } else if (model.architecture == "qwen4exp") {
        if (min_rank_budget_mib >= 18432 && avail_ram_mib >= 44032 && !is_partial_streaming) auto_batch = 32768;
        else if (min_rank_budget_mib >= 14336 && plan.world_size >= 2)                      auto_batch = 16384;
        else if (min_rank_budget_mib >= 14336)                                              auto_batch = 8192;
        else if (min_rank_budget_mib >= 10240)                                              auto_batch = 4096;
        else                                                                                auto_batch = 2048;
    } else if (model.architecture == "nemochonk") {
        if (min_rank_budget_mib >= 18432 && post_resident_headroom >= 16384 && !is_partial_streaming) {
            auto_batch = 16384;
        } else {
            auto_batch = 2048;
        }
    } else if (model.architecture == "nemotron_h_moe") {
        // Right-size prefill ubatch on <= 20 GiB discrete GPUs to 2048:
        // lifts Win11 6024 prefill (+12%) AND shrinks Mamba-2+MoE scratch from ~545 -> ~185 MiB!
        if (min_rank_budget_mib <= 21504u) auto_batch = 2048;
        else if (!is_partial_streaming)    auto_batch = 4096;
        else                               auto_batch = 2048;
    } else {
        // hy_v4_flash
        if (min_rank_budget_mib >= 18432 && !is_partial_streaming) auto_batch = 8192;
        else if (min_rank_budget_mib >= 12288)                     auto_batch = 4096;
        else                                                       auto_batch = 2048;
    }
    if (plan.is_same_gpu_tp && auto_batch > 2048) {
        auto_batch = 2048;
    }

    auto resolve_i32 = [](const std::optional<int32_t>& ov_v,
                          SettingSource ov_src,
                          const std::optional<int32_t>& tuned_v,
                          int32_t auto_v,
                          int32_t& out_v,
                          SettingSource& out_src) {
        if (ov_v.has_value()) {
            out_v   = *ov_v;
            out_src = ov_src;
        } else if (tuned_v.has_value()) {
            out_v   = *tuned_v;
            out_src = SettingSource::TunedProfile;
        } else {
            out_v   = auto_v;
            out_src = SettingSource::Autopilot;
        }
    };

    const std::optional<int32_t> tuned_batch = active_tuned ? active_tuned->n_batch : std::nullopt;
    const std::optional<int32_t> tuned_ub    = active_tuned ? active_tuned->n_ubatch : std::nullopt;
    resolve_i32(ov.n_batch, ov.src_batch, tuned_batch, auto_batch, plan.n_batch, plan.src_batch);
    resolve_i32(ov.n_ubatch, ov.src_ubatch, tuned_ub, plan.n_batch, plan.n_ubatch, plan.src_ubatch);

    // VRAM reserve & OOM spare
    if (plan.is_unified_apu) {
        plan.vram_reserve_mib = 1536;
        plan.oom_spare_mib    = 512;
    } else if (!model.is_moe() || moe_all_vram) {
        plan.vram_reserve_mib = 512;
        plan.oom_spare_mib    = 256;
    } else {
        plan.vram_reserve_mib = (plan.n_ubatch >= 16384) ? 1024 : (hw.is_windows ? 768 : 768);
        if (hw.is_windows && min_rank_budget_mib < 11264) {
            plan.vram_reserve_mib = 1280;
        }
        plan.oom_spare_mib = (min_rank_free_mib >= 14336 && !plan.is_same_gpu_tp) ? 512 : 256;
    }

    // Speculative draft_n_max & tree config
    int32_t auto_draft_n = 0;
    if (plan.draft_kind == DraftKind::DFlash2) {
        if (model.architecture == "muse-glimmer") {
            // WP 1B.3 ServerScheduler dynamically adapts active draft_n_max by live active slots
            // (full 15 when S==1, scaling down to 0 when S>=2 batched decode takes over).
            auto_draft_n = 15;
        } else if (model.architecture == "qwen4exp" && model.expert_count >= 512) {
            auto_draft_n = 6;
        } else {
            auto_draft_n = 7;
        }
    } else if (plan.draft_kind == DraftKind::DFly2 ||
               plan.draft_kind == DraftKind::DSpine ||
               plan.draft_kind == DraftKind::DSpine2) {
        auto_draft_n = 7;
    } else if (plan.draft_kind == DraftKind::Mtp) {
        auto_draft_n = (model.architecture == "nemochonk") ? 2 : 4;
    }

    auto resolve_f64 = [](const std::optional<double>& ov_v,
                          SettingSource ov_src,
                          const std::optional<double>& tuned_v,
                          double auto_v,
                          double& out_v,
                          SettingSource& out_src) {
        if (ov_v.has_value()) {
            out_v   = *ov_v;
            out_src = ov_src;
        } else if (tuned_v.has_value()) {
            out_v   = *tuned_v;
            out_src = SettingSource::TunedProfile;
        } else {
            out_v   = auto_v;
            out_src = SettingSource::Autopilot;
        }
    };

    const std::optional<int32_t> tuned_draft  = active_tuned ? active_tuned->draft_n_max : std::nullopt;
    const std::optional<double>  tuned_alpha  = active_tuned ? active_tuned->tree_alpha : std::nullopt;
    const std::optional<double>  tuned_min_p  = active_tuned ? active_tuned->tree_min_p : std::nullopt;
    const std::optional<int32_t> tuned_suffix = active_tuned ? active_tuned->suffix_lookup_depth : std::nullopt;
    const std::optional<int32_t> tuned_splitk = active_tuned ? active_tuned->gemm_split_k : std::nullopt;
    const std::optional<int32_t> tuned_tp_q8  = active_tuned ? active_tuned->tp_q8_prefill_threshold : std::nullopt;

    resolve_i32(ov.draft_n_max, ov.src_draft_n_max, tuned_draft, auto_draft_n, plan.draft_n_max, plan.src_draft_n_max);
    resolve_f64(ov.tree_alpha, ov.src_tree_alpha, tuned_alpha, 0.7, plan.tree_alpha, plan.src_tree_alpha);
    resolve_f64(ov.tree_min_p, ov.src_tree_min_p, tuned_min_p, 0.02, plan.tree_min_p, plan.src_tree_min_p);
    resolve_i32(ov.suffix_lookup_depth, ov.src_suffix_depth, tuned_suffix, 8, plan.suffix_lookup_depth, plan.src_suffix_depth);
    resolve_i32(ov.gemm_split_k, ov.src_gemm_split_k, tuned_splitk, 0, plan.gemm_split_k, plan.src_gemm_split_k);
    resolve_i32(ov.tp_q8_prefill_threshold, ov.src_tp_q8_prefill_threshold, tuned_tp_q8, 64,
                plan.tp_q8_prefill_threshold, plan.src_tp_q8_prefill_threshold);

    // MoE tail skip
    int32_t auto_tail_skip = 0;
    if (model.is_moe()) {
        if (model.architecture == "hy_v4_flash") {
            auto_tail_skip = 0;
        } else if (model.architecture == "qwen4exp" && model.expert_count >= 512) {
            auto_tail_skip = 5;
        } else if (model.expert_used_count > 0 && model.expert_used_count <= 10) {
            auto_tail_skip = 7;
        }
    }
    const std::optional<int32_t> tuned_tail = active_tuned ? active_tuned->moe_tail_skip : std::nullopt;
    resolve_i32(ov.moe_tail_skip, ov.src_tail_skip, tuned_tail, auto_tail_skip, plan.moe_tail_skip, plan.src_tail_skip);

    if (plan.draft_kind == DraftKind::None && !ov.tp_draft_shard.has_value()) {
        plan.tp_draft_shard = false;
    }

    // Compute exact per-rank VRAM expert budget for nemotron_h_moe (keeps WDDM Shared spill == 0.000 MiB).
    auto update_nemotron_moe_vram_budget = [&]() {
        if (model.architecture != "nemotron_h_moe" || !model.is_moe() || plan.ranks.empty()) {
            return;
        }
        if (ov.host_embed.has_value()) {
            plan.host_embed     = *ov.host_embed;
            plan.src_host_embed = ov.src_host_embed;
        } else if (nemotron_all_vram_used_host_embed) {
            plan.host_embed     = true;
            plan.src_host_embed = SettingSource::Autopilot;
        }
        if (ov.host_drafter_fc.has_value()) {
            plan.host_drafter_fc     = *ov.host_drafter_fc;
            plan.src_host_drafter_fc = ov.src_host_drafter_fc;
        } else if (nemotron_all_vram_used_host_fc) {
            plan.host_drafter_fc     = true;
            plan.src_host_drafter_fc = SettingSource::Autopilot;
        }
        const bool compact_q =
            (model.dominant_weight_quant == GgufQuantType::IQ4_NL ||
             model.dominant_weight_quant == GgufQuantType::Q2_0 ||
             model.dominant_weight_quant == GgufQuantType::Q4_0 ||
             model.dominant_weight_quant == GgufQuantType::Q4_1 ||
             model.dominant_weight_quant == GgufQuantType::Q8_0 ||
             model.dominant_weight_quant == GgufQuantType::MXFP4 ||
             model.dominant_weight_quant == GgufQuantType::NVFP4 ||
             model.dominant_weight_quant == GgufQuantType::BF16 ||
             model.dominant_weight_quant == GgufQuantType::F16 ||
             model.dominant_weight_quant == GgufQuantType::FP8);
        const double moe_pack_mult = compact_q ? 1.018 : 1.080;
        uint64_t max_rank_moe_mib = 0u;
        for (size_t r = 0; r < plan.ranks.size(); ++r) {
            const double exp_frac_r = nemotron_h_moe_rank_moe_frac(model, plan.world_size, r);
            const uint64_t rank_full_mib =
                static_cast<uint64_t>(std::ceil(moe_mib * exp_frac_r * moe_pack_mult));
            max_rank_moe_mib = std::max(max_rank_moe_mib, rank_full_mib);
        }
        if (plan.host_arena_mode == HostArenaMode::AllVram) {
            plan.moe_vram_expert_budget_mib = max_rank_moe_mib;
            return;
        }
        // Whenever full experts don't fit 100% in VRAM on tight discrete GPUs, offload token_embd (-393 MiB)
        // and drafter FC (-19..70 MiB) to pinned host RAM so maximum MoE experts stay VRAM-resident!
        if (!ov.host_embed.has_value() && !plan.host_embed && !plan.is_unified_apu &&
            (static_cast<int64_t>(std::ceil(embed_mib)) + eff_margin <= static_cast<int64_t>(avail_ram_mib))) {
            plan.host_embed     = true;
            plan.src_host_embed = SettingSource::Autopilot;
        }
        if (!ov.host_drafter_fc.has_value() && !plan.host_drafter_fc && !plan.is_unified_apu &&
            plan.world_size == 1 && plan.draft_kind != DraftKind::None &&
            input.drafter.has_value() && input.drafter->dflash_fc_bytes >= (64ull << 20u)) {
            plan.host_drafter_fc     = true;
            plan.src_host_drafter_fc = SettingSource::Autopilot;
        }
        plan.moe_vram_expert_budget_mib = 0u;
        // Size the shared per-rank expert VRAM budget from min_r(avail_exp_r) across ALL active TP ranks
        // because runtime passes cfg.moe_vram_expert_budget_bytes identically to every rank.
        // cap_r already reserves WDDM headroom on Windows and base_z.scratch_mib includes full runtime
        // driver overhead (350 MiB Win11 / 340 MiB Linux); keep a 64 MiB safety margin per rank.
        const uint64_t safety_mib = 64u;
        uint64_t min_avail_exp_mib = max_rank_moe_mib;
        for (size_t r = 0; r < plan.ranks.size(); ++r) {
            const RankVramZones base_z = compute_rank_vram_zones(plan, input, r);
            const uint64_t cap_r       = rank_budget_mib_at(r);
            const uint64_t non_exp_r   = base_z.static_weights_mib + base_z.state_kv_mib +
                                         base_z.scratch_mib + base_z.dynamic_pool_mib + lora_mib;
            const uint64_t avail_exp_r =
                (cap_r > non_exp_r + safety_mib) ? (cap_r - non_exp_r - safety_mib) : 0u;
            min_avail_exp_mib = std::min(min_avail_exp_mib, avail_exp_r);
        }
        plan.moe_vram_expert_budget_mib = min_avail_exp_mib;
    };
    update_nemotron_moe_vram_budget();

    populate_planned_vram_breakdown(plan, input, dense_host_stream_active);

    // Final per-rank VRAM budget verification (WP-H1 Mandate #1: zero OOM-on-boot plans).
    auto all_ranks_within_budget = [&](size_t& bad_rank, uint64_t& bad_req, uint64_t& bad_cap) -> bool {
        for (size_t r = 0; r < plan.ranks.size(); ++r) {
            const uint64_t cap = rank_budget_mib_at(r);
            const uint64_t req = (r == 0u) ? plan.planned_total_vram_mib
                                           : estimate_rank_total_vram_mib(plan, input, r);
            if (cap > 0u && req > cap) {
                bad_rank = r;
                bad_req  = req;
                bad_cap  = cap;
                return false;
            }
        }
        return true;
    };

    size_t   bad_rank = 0u;
    uint64_t bad_req  = 0u;
    uint64_t bad_cap  = 0u;
    if (!user_forbids_dense_stream && !ov.n_ctx.has_value() && !ov.n_ubatch.has_value() &&
        !ov.overflow_ffn_layers.has_value()) {
        if (!all_ranks_within_budget(bad_rank, bad_req, bad_cap) && !dense_host_stream_active) {
            if (plan.draft_kind != DraftKind::None && !ov.draft_n_max.has_value()) {
                plan.warnings.push_back(
                    "Drafter disabled for per-rank local VRAM fit (Rank " + std::to_string(bad_rank) +
                    " required " + std::to_string(bad_req) + " MiB > " + std::to_string(bad_cap) + " MiB budget)");
                plan.draft_kind       = DraftKind::None;
                plan.draft_n_max      = 0;
                plan.tp_draft_shard   = false;
                plan.host_drafter_fc  = false;
                plan.dynamic_pool_bytes = 0u;
                update_nemotron_moe_vram_budget();
                populate_planned_vram_breakdown(plan, input, false);
            }
            if (!all_ranks_within_budget(bad_rank, bad_req, bad_cap)) {
                static constexpr int32_t kFallbackUb[]  = {1024, 512, 256};
                static constexpr int32_t kFallbackCtx[] = {65536, 32768, 16384, 8192, 4096, 2048};
                for (int32_t ub_c : kFallbackUb) {
                    if (!ov.n_batch.has_value() && ub_c < plan.n_ubatch) {
                        plan.n_ubatch = ub_c;
                        plan.n_batch  = std::min(plan.n_batch, ub_c);
                        plan.dynamic_pool_bytes = 0u;
                        update_nemotron_moe_vram_budget();
                        populate_planned_vram_breakdown(plan, input, false);
                        if (all_ranks_within_budget(bad_rank, bad_req, bad_cap)) {
                            break;
                        }
                    }
                }
                if (!all_ranks_within_budget(bad_rank, bad_req, bad_cap)) {
                    for (int32_t ctx_c : kFallbackCtx) {
                        if (ctx_c < plan.n_ctx) {
                            plan.n_ctx = ctx_c;
                            plan.dynamic_pool_bytes = 0u;
                            update_nemotron_moe_vram_budget();
                            populate_planned_vram_breakdown(plan, input, false);
                            if (all_ranks_within_budget(bad_rank, bad_req, bad_cap)) {
                                break;
                            }
                        }
                    }
                }
            }
        }

        plan.all_ranks_within_budget = all_ranks_within_budget(bad_rank, bad_req, bad_cap);
        if (!plan.all_ranks_within_budget) {
            plan.supported     = false;
            plan.reject_reason = "OOM guard: Rank " + std::to_string(bad_rank) + " on " +
                                 rank_gpu_label(bad_rank) + " requires " + std::to_string(bad_req) +
                                 " MiB vs " + std::to_string(bad_cap) +
                                 " MiB budget (Weights=" + std::to_string(plan.planned_static_weights_mib) +
                                 " + KV=" + std::to_string(plan.planned_state_kv_mib) +
                                 " + Scratch=" + std::to_string(plan.planned_scratch_mib) +
                                 " + Draft=" + std::to_string(plan.planned_dynamic_pool_mib) +
                                 " + Vision=" + std::to_string(plan.planned_vision_extra_mib) +
                                 " + LoRA=" + std::to_string(plan.planned_lora_mib) +
                                 " MiB); Fix: enable --dense-host-stream, lower --ctx-size / -ctk q8 -ctv q4, disable -md, or use a smaller quant";
        }
    } else {
        // User supplied explicit sizing overrides (--ctx-size / --ubatch-size / --overflow-ffn-layers /
        // --no-dense-host-stream): honor the overrides while still computing & reporting exact per-rank fit.
        plan.all_ranks_within_budget = all_ranks_within_budget(bad_rank, bad_req, bad_cap);
        if (!plan.all_ranks_within_budget) {
            const RankVramZones bad_z =
                (bad_rank == 0u)
                    ? RankVramZones{plan.planned_static_weights_mib,
                                    plan.planned_state_kv_mib,
                                    plan.planned_scratch_mib,
                                    plan.planned_dynamic_pool_mib}
                    : compute_rank_vram_zones(plan, input, bad_rank);
            const uint64_t bad_vis = (bad_rank == 0u) ? plan.planned_vision_extra_mib : 0u;
            plan.warnings.push_back(
                "vram_over_budget: user override causes Rank " + std::to_string(bad_rank) +
                " on " + rank_gpu_label(bad_rank) + " to require " + std::to_string(bad_req) +
                " MiB vs " + std::to_string(bad_cap) +
                " MiB budget (Weights=" + std::to_string(bad_z.static_weights_mib) +
                " + KV=" + std::to_string(bad_z.state_kv_mib) +
                " + Scratch=" + std::to_string(bad_z.scratch_mib) +
                " + Draft=" + std::to_string(bad_z.dynamic_pool_mib) +
                " + Vision=" + std::to_string(bad_vis) +
                " + LoRA=" + std::to_string(plan.planned_lora_mib) +
                " MiB); Fix: relax --ctx-size / --ubatch-size / --overflow-ffn-layers, enable --dense-host-stream, disable -md, or use a smaller quant");
        }
    }
    return plan;
}

std::string format_autopilot_plan_text(const AutopilotPlan& plan) {
    std::ostringstream oss;
    oss << "=== Valinor Native Autopilot Plan ===\n";
    oss << "Status:       " << (plan.supported ? (plan.autopilot_disabled ? "DISABLED (manual)" : "ACTIVE") : "REJECTED") << "\n";
    if (!plan.supported) {
        oss << "Reason:       " << plan.reject_reason << "\n";
        return oss.str();
    }
    oss << "HW Signature: " << plan.hardware_signature << "\n";
    oss << "World Size:   " << plan.world_size
        << " (" << setting_source_name(plan.src_tp) << ")"
        << (plan.is_cross_gen_tp ? " [CROSS-GEN TP]" : "")
        << (plan.is_same_gpu_tp ? " [SAME-GPU TP]" : "")
        << (plan.is_unified_apu ? " [UNIFIED APU]" : "") << "\n";
    oss << "AllReduce:    " << allreduce_transport_name(plan.allreduce_transport) << "\n";
    for (const auto& r : plan.ranks) {
        oss << "  Rank " << r.rank
            << ": rocm=" << r.rocm_ordinal
            << " arch=" << gpu_arch_name(r.arch)
            << " gfx=" << r.gfx_target_version
            << " free=" << r.vram_free_mib << "/" << r.vram_total_mib << " MiB"
            << " bw=" << std::fixed << std::setprecision(0) << r.bandwidth_gbps << " GB/s"
            << " shard=" << std::setprecision(3) << r.shard_weight
            << " expert=" << std::setprecision(1) << r.expert_pct << "%"
            << " kv_heads=" << r.kv_heads_on_rank << (r.kv_head_replicated ? "(rep)" : "")
            << "\n";
    }
    oss << "Context:      " << plan.n_ctx << " (" << setting_source_name(plan.src_ctx) << ")\n";
    oss << "Batch/UBatch: " << plan.n_batch << " / " << plan.n_ubatch
        << " (" << setting_source_name(plan.src_batch) << ")\n";
    oss << "KV Cache:     K=" << kv_dtype_name(plan.kv_k_dtype) << " (" << setting_source_name(plan.src_kv_k) << ")"
        << ", V=" << kv_dtype_name(plan.kv_v_dtype) << " (" << setting_source_name(plan.src_kv_v) << ")\n";
    oss << "Host Arena:   " << host_arena_mode_name(plan.host_arena_mode);
    if (plan.host_arena_mode == HostArenaMode::DenseHostStream || plan.host_embed ||
        plan.host_drafter_fc || plan.host_stream_ffn_layers > 0) {
        oss << " host_embed=" << (plan.host_embed ? "on" : "off")
            << " host_drafter_fc=" << (plan.host_drafter_fc ? "on" : "off")
            << " overflow_ffn=" << plan.host_stream_ffn_layers
            << " prefill_slab_staging=" << (plan.prefill_slab_decode_staging ? "on" : "off");
    }
    if (plan.moe_vram_expert_budget_mib > 0) {
        oss << " moe_vram_experts=" << plan.moe_vram_expert_budget_mib << " MiB";
    }
    oss << " margin=" << plan.arena_margin_mib << " MiB (" << setting_source_name(plan.src_margin) << ")\n";
    if (plan.planned_total_vram_mib > 0 || plan.planned_static_weights_mib > 0 || plan.planned_dynamic_pool_mib > 0) {
        const uint64_t total_z = plan.planned_total_vram_mib > 0
                                     ? plan.planned_total_vram_mib
                                     : (plan.planned_static_weights_mib + plan.planned_state_kv_mib +
                                        plan.planned_scratch_mib + plan.planned_dynamic_pool_mib +
                                        plan.planned_vision_extra_mib + plan.planned_lora_mib);
        const bool vram_fits =
            plan.supported && plan.all_ranks_within_budget &&
            (plan.planned_vram_budget_mib == 0 || total_z <= plan.planned_vram_budget_mib);
        oss << "VRAM Zones:   StaticWeights=" << plan.planned_static_weights_mib
            << " MiB, StateAndKv=" << plan.planned_state_kv_mib
            << " MiB, Scratch=" << plan.planned_scratch_mib
            << " MiB, DynamicPool=" << plan.planned_dynamic_pool_mib
            << " MiB, VisionExtra=" << plan.planned_vision_extra_mib
            << " MiB, LoRA=" << plan.planned_lora_mib
            << " MiB (total=" << total_z << " / budget=" << plan.planned_vram_budget_mib
            << " / physical=" << plan.planned_vram_total_mib << " MiB, fits="
            << (vram_fits ? "yes" : "no") << ")\n";
    }
    oss << "Caches:       cache_ram=" << plan.cache_ram_mib << " MiB (" << setting_source_name(plan.src_cache_ram) << ")"
        << ", cache_disk=" << plan.cache_disk_mib << " MiB (" << setting_source_name(plan.src_cache_disk) << ")\n";
    oss << "Long-Ctx:     kv_host_sparse=" << (plan.kv_host_sparse ? "on" : "off")
        << ", ubatch_fit_nkv=" << (plan.ubatch_fit_nkv ? "on" : "off")
        << ", skip_taps=" << (plan.spec_skip_prefill_taps ? "on" : "off")
        << ", spec_evict=" << plan.spec_prefill_evict_tokens
        << ", mmproj_lazy=" << (plan.mmproj_lazy_gpu ? "on" : "off") << "\n";
    oss << "Speculative:  kind=" << draft_kind_name(plan.draft_kind)
        << " n_max=" << plan.draft_n_max << " (" << setting_source_name(plan.src_draft_n_max) << ")"
        << " tp_shard=" << (plan.tp_draft_shard ? "on" : "off")
        << " (" << setting_source_name(plan.src_tp_draft_shard) << ")"
        << " alpha=" << std::fixed << std::setprecision(2) << plan.tree_alpha
        << " (" << setting_source_name(plan.src_tree_alpha) << ")"
        << " min_p=" << std::setprecision(3) << plan.tree_min_p
        << " (" << setting_source_name(plan.src_tree_min_p) << ")"
        << " suffix=" << plan.suffix_lookup_depth
        << " (" << setting_source_name(plan.src_suffix_depth) << ")\n";
    oss << "Kernel:       gemm_split_k=" << plan.gemm_split_k
        << " (" << setting_source_name(plan.src_gemm_split_k) << ")"
        << " tp_q8_prefill=" << plan.tp_q8_prefill_threshold
        << " (" << setting_source_name(plan.src_tp_q8_prefill_threshold) << ")"
        << " gfx12_native_wmma=" << (plan.gfx12_native_wmma ? "on" : "off")
        << " (" << setting_source_name(plan.src_gfx12_native_wmma) << ")"
        << " gfx12_tiled_act=" << (plan.gfx12_tiled_act ? "on" : "off")
        << " (" << setting_source_name(plan.src_gfx12_tiled_act) << ")"
        << " tuned_profile=" << (plan.tuned_profile_applied ? plan.tuned_profile_key : "none") << "\n";
    for (const auto& n : plan.notes) {
        oss << "Note:         " << n << "\n";
    }
    for (const auto& w : plan.warnings) {
        oss << "Warning:      " << w << "\n";
    }
    return oss.str();
}

std::string format_autopilot_plan_json(const AutopilotPlan& plan) {
    nlohmann::json j;
    j["engine"]              = "valinor-native";
    j["active"]              = plan.active;
    j["autopilot_disabled"]  = plan.autopilot_disabled;
    j["supported"]           = plan.supported;
    j["reject_reason"]       = plan.reject_reason;
    j["hardware_signature"]  = plan.hardware_signature;
    j["world_size"]          = plan.world_size;
    j["is_cross_gen_tp"]     = plan.is_cross_gen_tp;
    j["is_same_gpu_tp"]      = plan.is_same_gpu_tp;
    j["is_unified_apu"]      = plan.is_unified_apu;
    j["allreduce_transport"] = std::string(allreduce_transport_name(plan.allreduce_transport));
    j["n_ctx"]               = plan.n_ctx;
    j["n_batch"]             = plan.n_batch;
    j["n_ubatch"]            = plan.n_ubatch;
    j["parallel_slots"]      = plan.parallel_slots;
    j["kv_k_dtype"]          = std::string(kv_dtype_name(plan.kv_k_dtype));
    j["kv_v_dtype"]          = std::string(kv_dtype_name(plan.kv_v_dtype));
    j["host_arena_mode"]             = std::string(host_arena_mode_name(plan.host_arena_mode));
    j["host_embed"]                  = plan.host_embed;
    j["host_drafter_fc"]             = plan.host_drafter_fc;
    j["prefill_slab_decode_staging"] = plan.prefill_slab_decode_staging;
    j["host_stream_ffn_layers"]      = plan.host_stream_ffn_layers;
    j["moe_vram_expert_budget_mib"]  = plan.moe_vram_expert_budget_mib;
    j["dynamic_pool_bytes"]          = plan.dynamic_pool_bytes;
    j["planned_static_weights_mib"]  = plan.planned_static_weights_mib;
    j["planned_state_kv_mib"]        = plan.planned_state_kv_mib;
    j["planned_scratch_mib"]         = plan.planned_scratch_mib;
    j["planned_dynamic_pool_mib"]    = plan.planned_dynamic_pool_mib;
    j["planned_vision_extra_mib"]    = plan.planned_vision_extra_mib;
    j["planned_lora_mib"]            = plan.planned_lora_mib;
    j["planned_total_vram_mib"]      = plan.planned_total_vram_mib;
    j["planned_vram_budget_mib"]     = plan.planned_vram_budget_mib;
    j["planned_vram_total_mib"]      = plan.planned_vram_total_mib;
    j["vram_fits"]                   =
        (plan.supported && plan.all_ranks_within_budget &&
         (plan.planned_vram_budget_mib == 0u || plan.planned_total_vram_mib <= plan.planned_vram_budget_mib));
    j["arena_margin_mib"]    = plan.arena_margin_mib;
    j["vram_reserve_mib"]    = plan.vram_reserve_mib;
    j["oom_spare_mib"]       = plan.oom_spare_mib;
    j["cache_ram_mib"]       = plan.cache_ram_mib;
    j["cache_disk_mib"]      = plan.cache_disk_mib;
    j["ple_in_ram"]          = plan.ple_in_ram;
    j["kv_host_sparse"]      = plan.kv_host_sparse;
    j["ubatch_fit_nkv"]      = plan.ubatch_fit_nkv;
    j["spec_skip_prefill_taps"]    = plan.spec_skip_prefill_taps;
    j["spec_prefill_evict_tokens"] = plan.spec_prefill_evict_tokens;
    j["mmproj_lazy_gpu"]     = plan.mmproj_lazy_gpu;
    j["draft_kind"]          = std::string(draft_kind_name(plan.draft_kind));
    j["draft_n_max"]         = plan.draft_n_max;
    j["draft_n_max_source"]  = std::string(setting_source_name(plan.src_draft_n_max));
    j["tp_draft_shard"]        = plan.tp_draft_shard;
    j["tp_draft_shard_source"] = std::string(setting_source_name(plan.src_tp_draft_shard));
    j["tree_alpha"]          = plan.tree_alpha;
    j["tree_alpha_source"]   = std::string(setting_source_name(plan.src_tree_alpha));
    j["tree_min_p"]          = plan.tree_min_p;
    j["tree_min_p_source"]   = std::string(setting_source_name(plan.src_tree_min_p));
    j["suffix_lookup_depth"] = plan.suffix_lookup_depth;
    j["suffix_depth_source"] = std::string(setting_source_name(plan.src_suffix_depth));
    j["gemm_split_k"]        = plan.gemm_split_k;
    j["gemm_split_k_source"] = std::string(setting_source_name(plan.src_gemm_split_k));
    j["tp_q8_prefill_threshold"]        = plan.tp_q8_prefill_threshold;
    j["tp_q8_prefill_threshold_source"] = std::string(setting_source_name(plan.src_tp_q8_prefill_threshold));
    j["gfx12_native_wmma"]              = plan.gfx12_native_wmma;
    j["gfx12_native_wmma_source"]       = std::string(setting_source_name(plan.src_gfx12_native_wmma));
    j["gfx12_tiled_act"]                = plan.gfx12_tiled_act;
    j["gfx12_tiled_act_source"]         = std::string(setting_source_name(plan.src_gfx12_tiled_act));
    j["tuned_profile_applied"] = plan.tuned_profile_applied;
    j["tuned_profile_key"]     = plan.tuned_profile_key;
    j["moe_tail_skip"]       = plan.moe_tail_skip;
    j["loop_count"]          = plan.loop_count;
    j["notes"]               = plan.notes;
    j["warnings"]            = plan.warnings;

    nlohmann::json ranks_j = nlohmann::json::array();
    for (const auto& r : plan.ranks) {
        ranks_j.push_back({
            {"rank", r.rank},
            {"rocm_ordinal", r.rocm_ordinal},
            {"arch", std::string(gpu_arch_name(r.arch))},
            {"gfx_target_version", r.gfx_target_version},
            {"vram_total_mib", r.vram_total_mib},
            {"vram_free_mib", r.vram_free_mib},
            {"vram_budget_mib", r.vram_budget_mib},
            {"bandwidth_gbps", r.bandwidth_gbps},
            {"shard_weight", r.shard_weight},
            {"expert_pct", r.expert_pct},
            {"kv_heads_on_rank", r.kv_heads_on_rank},
            {"kv_head_replicated", r.kv_head_replicated},
            {"virtual_same_gpu", r.virtual_same_gpu},
        });
    }
    j["ranks"] = std::move(ranks_j);
    return j.dump(2);
}

} // namespace valinor::core
