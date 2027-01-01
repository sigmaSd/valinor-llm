#include "valinor/engine/kv/elastic_kv.hpp"

#include "valinor/core/diagnostics.hpp"
#include "valinor/engine/kernels/paged_attention.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <unordered_map>

namespace valinor::engine::kv {

namespace {

constexpr uint32_t kMaxElasticSplits = 32u;

bool is_valid_far_target(kernels::KvDtype near_dt, kernels::KvDtype far_dt) noexcept {
    if (!kernels::is_valid_kv_dtype(near_dt) || !kernels::is_valid_kv_dtype(far_dt)) {
        return false;
    }
    const bool is_split_scale_far =
        (far_dt == kernels::KvDtype::Q8) ||
        (far_dt == kernels::KvDtype::Q6) ||
        (far_dt == kernels::KvDtype::Q5) ||
        (far_dt == kernels::KvDtype::Q4);
    if (!is_split_scale_far) {
        return false;
    }
    return kernels::kv_dtype_bits_per_weight(far_dt) < kernels::kv_dtype_bits_per_weight(near_dt);
}

uint32_t select_elastic_splits(
    uint32_t T,
    uint32_t n_head_q,
    uint32_t n_kv_hint,
    uint32_t num_splits_override) noexcept {
    if (T == 0u || n_head_q == 0u) {
        return 1u;
    }
    if (num_splits_override > 0u) {
        return std::clamp<uint32_t>(num_splits_override, 1u, kMaxElasticSplits);
    }
    if (T > 16u) {
        return 1u;
    }
    const uint32_t total_blocks = (n_kv_hint + kernels::kKvBlockSize - 1u) / kernels::kKvBlockSize;
    if (total_blocks < 16u) {
        return 1u;
    }
    const uint32_t base_wgs = T * n_head_q;
    if (base_wgs >= 256u) {
        return 1u;
    }
    const uint32_t desired = (256u + base_wgs - 1u) / base_wgs;
    const uint32_t max_s   = std::min<uint32_t>(total_blocks / 8u, 16u);
    return std::max<uint32_t>(1u, std::min<uint32_t>(desired, max_s));
}

uint32_t select_elastic_batched_splits(
    uint32_t B,
    uint32_t n_head_q,
    uint32_t max_n_kv_hint,
    uint32_t num_splits_override) noexcept {
    if (B == 0u || B > runtime::kMaxParallelSlots || n_head_q == 0u) {
        return 1u;
    }
    if (num_splits_override > 0u) {
        return std::clamp<uint32_t>(num_splits_override, 1u, kMaxElasticSplits);
    }
    const uint32_t total_blocks = (max_n_kv_hint + kernels::kKvBlockSize - 1u) / kernels::kKvBlockSize;
    if (total_blocks < 16u) {
        return 1u;
    }
    const uint32_t base_wgs = B * n_head_q;
    if (base_wgs >= 256u) {
        return 1u;
    }
    const uint32_t desired = (256u + base_wgs - 1u) / base_wgs;
    const uint32_t max_s   = std::min<uint32_t>(total_blocks / 8u, 16u);
    return std::max<uint32_t>(1u, std::min<uint32_t>(desired, max_s));
}

kernels::KvDtype default_far_k_dtype_for(kernels::KvDtype near_k) noexcept {
    switch (near_k) {
        case kernels::KvDtype::F16:
        case kernels::KvDtype::Fp8:
        case kernels::KvDtype::Q8:
            return kernels::KvDtype::Q6;
        case kernels::KvDtype::Q6:
            return kernels::KvDtype::Q5;
        case kernels::KvDtype::Q5:
            return kernels::KvDtype::Q4;
        case kernels::KvDtype::Q4:
        case kernels::KvDtype::Unknown:
            return kernels::KvDtype::Q4;
    }
    return kernels::KvDtype::Q4;
}

kernels::KvDtype default_far_v_dtype_for(kernels::KvDtype near_v) noexcept {
    switch (near_v) {
        case kernels::KvDtype::F16:
        case kernels::KvDtype::Fp8:
        case kernels::KvDtype::Q8:
        case kernels::KvDtype::Q6:
        case kernels::KvDtype::Q5:
            return kernels::KvDtype::Q4;
        case kernels::KvDtype::Q4:
        case kernels::KvDtype::Unknown:
            return kernels::KvDtype::Q4;
    }
    return kernels::KvDtype::Q4;
}

} // namespace

std::string_view kv_block_tier_name(KvBlockTier tier) noexcept {
    switch (tier) {
        case KvBlockTier::Near: return "near";
        case KvBlockTier::Far:  return "far";
    }
    return "unknown";
}

std::string_view elastic_kv_mode_name(ElasticKvMode mode) noexcept {
    switch (mode) {
        case ElasticKvMode::DualTierPool: return "dual_tier_pool";
        case ElasticKvMode::InPlace:      return "in_place";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// ElasticKvConfig
// ---------------------------------------------------------------------------
core::Status ElasticKvConfig::validate() const {
    if (!enabled) {
        return core::Status::Ok();
    }
    if (mode != ElasticKvMode::DualTierPool && mode != ElasticKvMode::InPlace) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "ElasticKvConfig: invalid mode");
    }
    if (!kernels::is_valid_kv_dtype(near_k_dtype) || !kernels::is_valid_kv_dtype(near_v_dtype)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "ElasticKvConfig: invalid near K/V dtype");
    }
    if (!is_valid_far_target(near_k_dtype, far_k_dtype)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "ElasticKvConfig: far_k_dtype must be a valid quantized format with strictly lower precision than near_k_dtype");
    }
    if (!is_valid_far_target(near_v_dtype, far_v_dtype)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "ElasticKvConfig: far_v_dtype must be a valid quantized format with strictly lower precision than near_v_dtype");
    }
    if (near_window_tokens == 0u || (near_window_tokens % kernels::kKvBlockSize) != 0u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "ElasticKvConfig: near_window_tokens must be a positive multiple of 16");
    }
    if (!std::isfinite(pressure_trigger_ratio) ||
        pressure_trigger_ratio <= 0.0f ||
        pressure_trigger_ratio > 1.0f) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "ElasticKvConfig: pressure_trigger_ratio must be finite and in (0.0, 1.0]");
    }
    if (!std::isfinite(pressure_target_ratio) ||
        pressure_target_ratio < 0.0f ||
        pressure_target_ratio > pressure_trigger_ratio) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "ElasticKvConfig: pressure_target_ratio must be finite and in [0.0, pressure_trigger_ratio]");
    }
    return core::Status::Ok();
}

core::Result<ElasticKvConfig> make_elastic_kv_config(
    kernels::KvDtype near_k_dtype,
    kernels::KvDtype near_v_dtype,
    uint32_t near_window_tokens,
    ElasticKvMode mode) {
    ElasticKvConfig cfg{};
    cfg.enabled            = true;
    cfg.mode               = mode;
    cfg.near_k_dtype       = near_k_dtype;
    cfg.near_v_dtype       = near_v_dtype;
    cfg.far_k_dtype        = default_far_k_dtype_for(near_k_dtype);
    cfg.far_v_dtype        = default_far_v_dtype_for(near_v_dtype);
    cfg.near_window_tokens = near_window_tokens;
    if (auto st = cfg.validate(); !st.ok()) {
        return st;
    }
    return cfg;
}

ElasticKvPoolPlan plan_elastic_kv_pool_blocks(
    const ElasticKvConfig& cfg,
    uint32_t total_full_blocks,
    uint32_t max_ctx,
    uint32_t max_parallel_slots) noexcept {
    ElasticKvPoolPlan plan{};
    plan.near_full_blocks = total_full_blocks;
    plan.far_full_blocks  = 0u;
    if (!cfg.enabled || total_full_blocks == 0u || cfg.mode != ElasticKvMode::DualTierPool) {
        return plan;
    }

    const uint32_t bs              = kernels::kKvBlockSize;
    const uint32_t slots           = std::max<uint32_t>(1u, max_parallel_slots);
    const uint32_t near_win_blocks = std::max<uint32_t>(1u, (cfg.near_window_tokens + bs - 1u) / bs);
    const uint32_t win_all         = near_win_blocks * slots;
    const float    eff_target      = std::clamp(cfg.pressure_target_ratio, 0.20f, 0.90f);
    const uint32_t hyst_near       = static_cast<uint32_t>(std::ceil(static_cast<double>(win_all) / static_cast<double>(eff_target)));
    const uint32_t burst_near      = win_all + std::max<uint32_t>(4u, win_all / 2u);
    const uint32_t desired_near    = std::max<uint32_t>(hyst_near, burst_near) + 2u * slots;
    const uint32_t min_near        = near_win_blocks + 2u;

    plan.near_full_blocks = std::min<uint32_t>(total_full_blocks, std::max<uint32_t>(desired_near, min_near));

    const uint32_t freed_from_near = total_full_blocks - plan.near_full_blocks;
    const uint32_t ctx_blocks      = (max_ctx > 0u) ? ((max_ctx + bs - 1u) / bs) : total_full_blocks;
    const uint32_t distant_ctx     = (ctx_blocks > near_win_blocks)
                                         ? (ctx_blocks - near_win_blocks)
                                         : std::min<uint32_t>(ctx_blocks, total_full_blocks / 2u);
    plan.far_full_blocks           = std::max<uint32_t>(4u, std::max<uint32_t>(freed_from_near, distant_ctx));
    return plan;
}

uint32_t compute_elastic_kv_prefill_chunk(
    uint32_t requested_chunk,
    uint32_t available_near_blocks) noexcept {
    if (requested_chunk == 0u) {
        return 0u;
    }
    const uint32_t safe_blocks = (available_near_blocks >= 3u) ? (available_near_blocks - 1u) : 1u;
    const uint64_t cap_toks    = static_cast<uint64_t>(safe_blocks) * static_cast<uint64_t>(kernels::kKvBlockSize);
    return static_cast<uint32_t>(std::min<uint64_t>(requested_chunk, cap_toks));
}

// ---------------------------------------------------------------------------
// ElasticKvController
// ---------------------------------------------------------------------------
core::Result<ElasticKvController> ElasticKvController::create(
    const ElasticKvConfig& cfg,
    uint32_t total_near_blocks,
    uint32_t n_full_layers,
    uint32_t n_head_kv,
    uint32_t head_dim) {
    if (auto st = cfg.validate(); !st.ok()) {
        return st;
    }
    if (cfg.enabled) {
        if (total_near_blocks == 0u || n_full_layers == 0u || n_head_kv == 0u ||
            head_dim == 0u || (head_dim % kernels::kKvSubBlock) != 0u) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "ElasticKvController: invalid KV pool geometry (total_near_blocks, n_full_layers, n_head_kv, head_dim)");
        }
    }

    ElasticKvController ctrl;
    ctrl.cfg_               = cfg;
    ctrl.total_near_blocks_ = total_near_blocks;
    ctrl.n_full_layers_     = n_full_layers;
    ctrl.n_head_kv_         = n_head_kv;
    ctrl.head_dim_          = head_dim;
    ctrl.near_states_.resize(total_near_blocks);

    if (cfg.enabled) {
        const uint64_t near_b =
            kernels::kv_block_bytes(cfg.near_k_dtype, n_head_kv, head_dim) +
            kernels::kv_block_bytes(cfg.near_v_dtype, n_head_kv, head_dim);
        const uint64_t far_b =
            kernels::kv_block_bytes(cfg.far_k_dtype, n_head_kv, head_dim) +
            kernels::kv_block_bytes(cfg.far_v_dtype, n_head_kv, head_dim);
        const uint64_t per_layer_saved = (near_b > far_b) ? (near_b - far_b) : 0u;
        ctrl.bytes_saved_per_block_    = per_layer_saved * static_cast<uint64_t>(n_full_layers);
    }

    return ctrl;
}

core::Status ElasticKvController::pin_near_block(int32_t near_block_id) {
    if (near_block_id < 0 || static_cast<size_t>(near_block_id) >= near_states_.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "pin_near_block: block_id out of range");
    }
    ++near_states_[static_cast<size_t>(near_block_id)].pin_refs;
    return core::Status::Ok();
}

core::Status ElasticKvController::unpin_near_block(int32_t near_block_id) {
    if (near_block_id < 0 || static_cast<size_t>(near_block_id) >= near_states_.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "unpin_near_block: block_id out of range");
    }
    auto& st = near_states_[static_cast<size_t>(near_block_id)];
    if (st.pin_refs > 0u) {
        --st.pin_refs;
    }
    return core::Status::Ok();
}

bool ElasticKvController::is_pinned_near(int32_t near_block_id) const noexcept {
    if (near_block_id < 0 || static_cast<size_t>(near_block_id) >= near_states_.size()) {
        return false;
    }
    return near_states_[static_cast<size_t>(near_block_id)].pin_refs > 0u;
}

KvBlockTier ElasticKvController::block_tier(int32_t block_entry) const noexcept {
    if (is_encoded_far_block(block_entry)) {
        return KvBlockTier::Far;
    }
    if (block_entry < 0 || static_cast<size_t>(block_entry) >= near_states_.size()) {
        return KvBlockTier::Near;
    }
    return near_states_[static_cast<size_t>(block_entry)].tier;
}

void ElasticKvController::on_near_block_reset(int32_t near_block_id) noexcept {
    if (near_block_id < 0 || static_cast<size_t>(near_block_id) >= near_states_.size()) {
        return;
    }
    auto& st     = near_states_[static_cast<size_t>(near_block_id)];
    st.tier      = KvBlockTier::Near;
    st.pin_refs  = 0u;
    st.last_pos  = 0u;
}

void ElasticKvController::reset_all() noexcept {
    for (auto& st : near_states_) {
        st.tier       = KvBlockTier::Near;
        st.pin_refs   = 0u;
        st.last_pos   = 0u;
        st.migrations = 0u;
    }
    stats_ = ElasticKvStats{};
}

float ElasticKvController::current_near_utilization(const PagedKvManager& mgr) const noexcept {
    const auto s = mgr.stats();
    if (s.total_full_blocks == 0u) {
        return 0.0f;
    }
    if (cfg_.mode == ElasticKvMode::DualTierPool) {
        return mgr.near_full_utilization();
    }
    // InPlace mode: count physical blocks still in high-precision Near tier that are in use.
    uint32_t near_used = 0u;
    const uint32_t limit = std::min<uint32_t>(
        s.total_full_blocks, static_cast<uint32_t>(near_states_.size()));
    for (uint32_t b = 0u; b < limit; ++b) {
        const bool in_use = (mgr.block_ref_count(static_cast<int32_t>(b)) > 0u) ||
                            mgr.is_block_cached(static_cast<int32_t>(b));
        if (in_use && near_states_[b].tier == KvBlockTier::Near) {
            ++near_used;
        }
    }
    return static_cast<float>(near_used) / static_cast<float>(s.total_full_blocks);
}

bool ElasticKvController::evaluate_pressure(const PagedKvManager& mgr) noexcept {
    if (!cfg_.enabled) {
        stats_.under_pressure = false;
        return false;
    }
    const float util = current_near_utilization(mgr);
    if (!stats_.under_pressure) {
        if (util >= cfg_.pressure_trigger_ratio) {
            stats_.under_pressure = true;
            ++stats_.pressure_events;
        }
    } else {
        if (util <= cfg_.pressure_target_ratio) {
            stats_.under_pressure = false;
        }
    }
    refresh_active_counts(mgr);
    return stats_.under_pressure;
}

void ElasticKvController::refresh_active_counts(const PagedKvManager& mgr) noexcept {
    const auto s = mgr.stats();
    if (cfg_.mode == ElasticKvMode::DualTierPool) {
        stats_.active_near_blocks = s.active_full_blocks;
        stats_.active_far_blocks  = s.active_far_full_blocks;
        return;
    }
    uint32_t near_cnt = 0u;
    uint32_t far_cnt  = 0u;
    const uint32_t limit = std::min<uint32_t>(
        s.total_full_blocks, static_cast<uint32_t>(near_states_.size()));
    for (uint32_t b = 0u; b < limit; ++b) {
        if (mgr.block_ref_count(static_cast<int32_t>(b)) > 0u) {
            if (near_states_[b].tier == KvBlockTier::Far) {
                ++far_cnt;
            } else {
                ++near_cnt;
            }
        }
    }
    stats_.active_near_blocks = near_cnt;
    stats_.active_far_blocks  = far_cnt;
}

core::Result<std::vector<ElasticDownquantOp>> ElasticKvController::plan_downquant_batch(
    PagedKvManager& mgr) {
    std::vector<ElasticDownquantOp> ops;
    if (!cfg_.enabled) {
        return ops;
    }
    if (!evaluate_pressure(mgr)) {
        return ops;
    }

    const auto kv_stats = mgr.stats();
    if (kv_stats.total_full_blocks == 0u) {
        return ops;
    }
    const uint32_t bs = kernels::kKvBlockSize;

    // Pass 1: collect every physical near block that sits inside ANY sequence's near window
    // so shared prefixes remain full-precision until EVERY active consumer moves past near_window_tokens.
    std::vector<uint8_t> protected_near(near_states_.size(), 0u);
    struct CandidateInfo {
        uint32_t min_logical_pos = std::numeric_limits<uint32_t>::max();
        uint32_t owner_seq       = 0u;
    };
    std::unordered_map<int32_t, CandidateInfo> candidates;

    const auto seq_ids = mgr.active_seq_ids();
    for (uint32_t sid : seq_ids) {
        const uint32_t slen = mgr.seq_len(sid);
        const auto bt       = mgr.full_block_table(sid);
        const uint32_t near_cutoff_tok =
            (slen > cfg_.near_window_tokens) ? (slen - cfg_.near_window_tokens) : 0u;

        for (size_t lb = 0u; lb < bt.size(); ++lb) {
            const int32_t entry = bt[lb];
            if (entry < 0 || is_encoded_far_block(entry)) {
                continue;
            }
            const size_t idx = static_cast<size_t>(entry);
            if (idx >= near_states_.size()) {
                continue;
            }
            const uint32_t blk_start_tok = static_cast<uint32_t>(lb) * bs;
            const uint32_t blk_end_tok   = blk_start_tok + bs;
            // Strictly older than (slen - near_window_tokens) AND full (never touch partial tail block).
            const bool in_near_window = (blk_end_tok > near_cutoff_tok) || (blk_end_tok > slen);
            if (in_near_window) {
                protected_near[idx] = 1u;
            } else if (near_states_[idx].tier == KvBlockTier::Near) {
                auto& ci = candidates[entry];
                if (blk_start_tok < ci.min_logical_pos) {
                    ci.min_logical_pos = blk_start_tok;
                    ci.owner_seq       = sid;
                }
            }
        }
    }

    // Pass 2: filter out protected near-window blocks and pinned blocks, sort oldest-first.
    std::vector<ElasticDownquantOp> eligible;
    eligible.reserve(candidates.size());
    for (const auto& [blk, ci] : candidates) {
        const size_t idx = static_cast<size_t>(blk);
        if (protected_near[idx] != 0u) {
            continue;
        }
        if (near_states_[idx].pin_refs > 0u || mgr.is_block_pinned(blk)) {
            continue;
        }
        ElasticDownquantOp op{};
        op.src_block   = blk;
        op.dst_block   = blk;
        op.logical_pos = ci.min_logical_pos;
        op.owner_seq   = ci.owner_seq;
        op.in_place    = (cfg_.mode == ElasticKvMode::InPlace);
        eligible.push_back(op);
    }

    std::sort(eligible.begin(), eligible.end(), [](const ElasticDownquantOp& a, const ElasticDownquantOp& b) {
        if (a.logical_pos != b.logical_pos) {
            return a.logical_pos < b.logical_pos;
        }
        return a.src_block < b.src_block;
    });

    const float    cur_util    = current_near_utilization(mgr);
    const uint32_t cur_used    = static_cast<uint32_t>(std::lround(cur_util * static_cast<float>(kv_stats.total_full_blocks)));
    const uint32_t target_used = static_cast<uint32_t>(std::floor(cfg_.pressure_target_ratio * static_cast<float>(kv_stats.total_full_blocks)));
    uint32_t       to_compress = (cur_used > target_used) ? (cur_used - target_used) : 1u;
    if (cfg_.max_ops_per_step > 0u) {
        to_compress = std::min<uint32_t>(to_compress, cfg_.max_ops_per_step);
    }
    to_compress = std::min<uint32_t>(to_compress, static_cast<uint32_t>(eligible.size()));

    ops.reserve(to_compress);
    for (uint32_t i = 0u; i < to_compress; ++i) {
        ElasticDownquantOp op = eligible[i];
        if (cfg_.mode == ElasticKvMode::DualTierPool) {
            if (mgr.free_far_full_blocks() == 0u) {
                break;
            }
            auto far_res = mgr.acquire_far_block();
            if (!far_res.ok()) {
                abort_downquant_batch(mgr, ops);
                (void)core::log_diag_warn(
                    "engine",
                    "elastic-kv",
                    "Far-tier block acquisition failed during Elastic KV pressure planning",
                    "error=" + far_res.status().to_string() +
                        " near_util=" + std::to_string(cur_util) +
                        " planned_so_far=" + std::to_string(ops.size()),
                    "Increase far KV block pool capacity or reduce --ctx-size / --parallel.");
                return far_res.status();
            }
            op.dst_block = far_res.value();
            op.in_place  = false;
        }
        ops.push_back(op);
    }

    return ops;
}

core::Status ElasticKvController::commit_downquant_batch(
    PagedKvManager& mgr,
    std::span<const ElasticDownquantOp> ops) {
    auto release_unconsumed_far = [&](size_t start_idx) noexcept {
        for (size_t j = start_idx; j < ops.size(); ++j) {
            const auto& rem = ops[j];
            if (!rem.in_place && rem.dst_block >= 0 &&
                mgr.far_block_ref_count(rem.dst_block) == 1u) {
                (void)mgr.release_far_block(rem.dst_block);
            }
        }
        const float util = current_near_utilization(mgr);
        if (stats_.under_pressure && util <= cfg_.pressure_target_ratio) {
            stats_.under_pressure = false;
        }
        refresh_active_counts(mgr);
    };

    for (size_t i = 0u; i < ops.size(); ++i) {
        const auto& op = ops[i];
        if (op.src_block < 0 || static_cast<size_t>(op.src_block) >= near_states_.size()) {
            release_unconsumed_far(i);
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "ElasticKvController::commit_downquant_batch: src_block out of range");
        }
        if (op.in_place) {
            auto& st     = near_states_[static_cast<size_t>(op.src_block)];
            st.tier      = KvBlockTier::Far;
            st.last_pos  = op.logical_pos;
            st.migrations += 1u;
        } else {
            if (auto st = mgr.migrate_full_block_to_far(op.src_block, op.dst_block); !st.ok()) {
                release_unconsumed_far(i);
                return st;
            }
            auto& nst      = near_states_[static_cast<size_t>(op.src_block)];
            nst.tier       = KvBlockTier::Near;
            nst.last_pos   = 0u;
            nst.migrations += 1u;
        }
        ++stats_.blocks_downquantized;
        stats_.bytes_saved_estimate += bytes_saved_per_block_;
    }

    const float util = current_near_utilization(mgr);
    if (stats_.under_pressure && util <= cfg_.pressure_target_ratio) {
        stats_.under_pressure = false;
    }
    refresh_active_counts(mgr);
    return core::Status::Ok();
}

void ElasticKvController::abort_downquant_batch(
    PagedKvManager& mgr,
    std::span<const ElasticDownquantOp> ops) noexcept {
    for (const auto& op : ops) {
        if (!op.in_place && op.dst_block >= 0) {
            (void)mgr.release_far_block(op.dst_block);
        }
    }
}

void ElasticKvController::build_block_tiers(
    std::span<const int32_t> block_table,
    std::vector<uint8_t>& out_tiers) const {
    out_tiers.resize(block_table.size());
    for (size_t i = 0u; i < block_table.size(); ++i) {
        out_tiers[i] = static_cast<uint8_t>(block_tier(block_table[i]));
    }
}

// ---------------------------------------------------------------------------
// Dispatch Wrappers & Pure CPU Reference
// ---------------------------------------------------------------------------
size_t elastic_kv_attention_required_scratch_bytes(
    uint32_t T,
    uint32_t n_head_q,
    uint32_t head_dim,
    uint32_t n_kv_hint,
    uint32_t num_splits_override) noexcept {
    const uint32_t splits = select_elastic_splits(T, n_head_q, n_kv_hint, num_splits_override);
    if (splits <= 1u) {
        return 0u;
    }
    const uint64_t slot_floats = static_cast<uint64_t>(head_dim) + 4ull;
    const uint64_t total_bytes =
        static_cast<uint64_t>(T) * static_cast<uint64_t>(n_head_q) *
        static_cast<uint64_t>(splits) * slot_floats * sizeof(float);
    return static_cast<size_t>((total_bytes + 255ull) & ~255ull);
}

core::Status launch_elastic_kv_downquant(
    const runtime::HipStream& stream,
    const ElasticKvDownquantParams& params) {
    if (params.num_pairs == 0u) {
        return core::Status::Ok();
    }
    if (params.pairs_dev == nullptr || params.n_head_kv == 0u ||
        params.head_dim == 0u || (params.head_dim % kernels::kKvSubBlock) != 0u || params.head_dim > 256u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_elastic_kv_downquant: invalid geometry or null pairs_dev");
    }
    if (params.near_k_pool == nullptr && params.near_v_pool == nullptr) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_elastic_kv_downquant: at least one of near_k_pool or near_v_pool must be non-null");
    }
    if (params.near_k_pool != nullptr && !is_valid_far_target(params.near_k_dtype, params.far_k_dtype)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_elastic_kv_downquant: invalid near/far K dtype pair");
    }
    if (params.near_v_pool != nullptr && !is_valid_far_target(params.near_v_dtype, params.far_v_dtype)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_elastic_kv_downquant: invalid near/far V dtype pair");
    }
    if (!params.in_place) {
        if (params.near_k_pool != nullptr && params.far_k_pool == nullptr) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "launch_elastic_kv_downquant: null far_k_pool in dual-tier mode");
        }
        if (params.near_v_pool != nullptr && params.far_v_pool == nullptr) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "launch_elastic_kv_downquant: null far_v_pool in dual-tier mode");
        }
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    return detail::hip_launch_elastic_kv_downquant(stream, params);
#else
    (void)stream;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "Elastic KV downquant kernel requires HIP");
#endif
}

core::Status launch_elastic_kv_paged_attention_decode(
    const runtime::HipStream& stream,
    const ElasticKvAttentionParams& params) {
    if (params.T == 0u) {
        return core::Status::Ok();
    }
    if (params.q_f16 == nullptr || params.near_k_pool == nullptr || params.near_v_pool == nullptr ||
        (params.out_f16 == nullptr && params.out_f32 == nullptr)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_elastic_kv_paged_attention_decode: missing required Q/K/V/output buffer");
    }
    if (params.block_table_dev == nullptr && params.step_params_dev == nullptr) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_elastic_kv_paged_attention_decode: missing block_table_dev and step_params_dev");
    }
    if (params.n_head_q == 0u || params.n_head_kv == 0u ||
        params.head_dim == 0u || (params.head_dim % kernels::kKvSubBlock) != 0u || params.head_dim > 256u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_elastic_kv_paged_attention_decode: invalid head geometry");
    }
    if (params.gqa_ratio_override == 0u) {
        if ((params.n_head_q % params.n_head_kv) != 0u) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "launch_elastic_kv_paged_attention_decode: n_head_q not divisible by n_head_kv");
        }
    } else {
        const uint32_t kv_first = params.gqa_q_offset / params.gqa_ratio_override;
        const uint32_t kv_last  = (params.gqa_q_offset + params.n_head_q - 1u) / params.gqa_ratio_override;
        if (kv_first < params.gqa_kv_offset || kv_last >= params.gqa_kv_offset + params.n_head_kv) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "launch_elastic_kv_paged_attention_decode: straddling GQA offset out of range");
        }
    }
    if (!kernels::is_valid_kv_dtype(params.near_k_dtype) || !kernels::is_valid_kv_dtype(params.near_v_dtype) ||
        !kernels::is_valid_kv_dtype(params.far_k_dtype) || !kernels::is_valid_kv_dtype(params.far_v_dtype)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_elastic_kv_paged_attention_decode: invalid near/far KV dtypes");
    }
    const uint32_t hint = (params.max_n_kv_hint > 0u) ? params.max_n_kv_hint : params.n_kv;
    const uint32_t num_splits = select_elastic_splits(
        params.T, params.n_head_q, hint, params.num_splits_override);
    if (num_splits > 1u) {
        const size_t req_b = elastic_kv_attention_required_scratch_bytes(
            params.T, params.n_head_q, params.head_dim, hint, num_splits);
        if (params.scratch == nullptr || params.scratch_bytes < req_b) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "launch_elastic_kv_paged_attention_decode: split-KV scratch buffer too small");
        }
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    return detail::hip_launch_elastic_kv_paged_attention_decode(stream, params, num_splits);
#else
    (void)stream;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "Elastic KV attention kernel requires HIP");
#endif
}

size_t elastic_kv_attention_batched_required_scratch_bytes(
    uint32_t B,
    uint32_t n_head_q,
    uint32_t head_dim,
    uint32_t max_n_kv_hint,
    uint32_t num_splits_override) noexcept {
    const uint32_t splits = select_elastic_batched_splits(B, n_head_q, max_n_kv_hint, num_splits_override);
    if (splits <= 1u) {
        return 0u;
    }
    const uint64_t slot_floats = static_cast<uint64_t>(head_dim) + 4ull;
    const uint64_t total_bytes =
        static_cast<uint64_t>(B) * static_cast<uint64_t>(n_head_q) *
        static_cast<uint64_t>(splits) * slot_floats * sizeof(float);
    return static_cast<size_t>((total_bytes + 255ull) & ~255ull);
}

core::Status launch_elastic_kv_paged_attention_batched(
    const runtime::HipStream& stream,
    const ElasticKvAttentionBatchedParams& params) {
    if (params.B == 0u) {
        return core::Status::Ok();
    }
    if (params.B > runtime::kMaxParallelSlots) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_elastic_kv_paged_attention_batched: B exceeds kMaxParallelSlots");
    }
    if (params.q_f16 == nullptr || params.near_k_pool == nullptr || params.near_v_pool == nullptr ||
        params.batch_params_dev == nullptr || (params.out_f16 == nullptr && params.out_f32 == nullptr)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_elastic_kv_paged_attention_batched: missing required Q/K/V/batch_params/output buffer");
    }
    if (params.n_head_q == 0u || params.n_head_kv == 0u ||
        params.head_dim == 0u || (params.head_dim % kernels::kKvSubBlock) != 0u || params.head_dim > 256u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_elastic_kv_paged_attention_batched: invalid head geometry");
    }
    if (params.gqa_ratio_override == 0u) {
        if ((params.n_head_q % params.n_head_kv) != 0u) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "launch_elastic_kv_paged_attention_batched: n_head_q not divisible by n_head_kv");
        }
    } else {
        const uint32_t kv_first = params.gqa_q_offset / params.gqa_ratio_override;
        const uint32_t kv_last  = (params.gqa_q_offset + params.n_head_q - 1u) / params.gqa_ratio_override;
        if (kv_first < params.gqa_kv_offset || kv_last >= params.gqa_kv_offset + params.n_head_kv) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "launch_elastic_kv_paged_attention_batched: straddling GQA offset out of range");
        }
    }
    if (!kernels::is_valid_kv_dtype(params.near_k_dtype) || !kernels::is_valid_kv_dtype(params.near_v_dtype) ||
        !kernels::is_valid_kv_dtype(params.far_k_dtype) || !kernels::is_valid_kv_dtype(params.far_v_dtype)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_elastic_kv_paged_attention_batched: invalid near/far KV dtypes");
    }
    const uint32_t num_splits = select_elastic_batched_splits(
        params.B, params.n_head_q, params.max_n_kv_hint, params.num_splits_override);
    if (num_splits > 1u) {
        const size_t req_b = elastic_kv_attention_batched_required_scratch_bytes(
            params.B, params.n_head_q, params.head_dim, params.max_n_kv_hint, num_splits);
        if (params.scratch == nullptr || params.scratch_bytes < req_b) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "launch_elastic_kv_paged_attention_batched: split-KV scratch buffer too small");
        }
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    return detail::hip_launch_elastic_kv_paged_attention_batched(stream, params, num_splits);
#else
    (void)stream;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "Elastic KV batched attention kernel requires HIP");
#endif
}

core::Status cpu_reference_elastic_kv_attention(
    std::span<const uint16_t> q_f16,
    std::span<const uint8_t> near_k_pool,
    std::span<const uint8_t> near_v_pool,
    std::span<const uint8_t> far_k_pool,
    std::span<const uint8_t> far_v_pool,
    std::span<const uint16_t> gate_f16_opt,
    std::span<const int32_t> block_table,
    std::span<const uint8_t> block_tiers_opt,
    uint32_t T,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t n_kv,
    uint32_t q_pos_base,
    uint32_t swa_window,
    float scale,
    bool causal,
    kernels::KvDtype near_k_dtype,
    kernels::KvDtype near_v_dtype,
    kernels::KvDtype far_k_dtype,
    kernels::KvDtype far_v_dtype,
    std::span<float> out_f32) {
    if (T == 0u || n_head_q == 0u || n_head_kv == 0u || (n_head_q % n_head_kv) != 0u ||
        head_dim == 0u || (head_dim % kernels::kKvSubBlock) != 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "cpu_reference_elastic_kv_attention: invalid geometry");
    }
    const size_t total_q = static_cast<size_t>(T) * n_head_q * head_dim;
    if (q_f16.size() < total_q || out_f32.size() < total_q) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "cpu_reference_elastic_kv_attention: buffer too small");
    }

    const uint32_t gqa_ratio  = n_head_q / n_head_kv;
    const double   eff_scale  = (scale > 0.0f) ? static_cast<double>(scale) : (1.0 / std::sqrt(static_cast<double>(head_dim)));
    const bool     in_place_k = far_k_pool.empty();
    const bool     in_place_v = far_v_pool.empty();

    std::vector<float> k_vec(head_dim);
    std::vector<float> v_vec(head_dim);
    std::vector<double> scores;
    std::vector<double> probs;

    auto read_kv_vec = [&](
                           bool is_v,
                           uint32_t phys_blk,
                           bool is_far,
                           uint32_t h_kv,
                           uint32_t tok_in_blk,
                           std::span<float> dst) -> core::Status {
        const kernels::KvDtype near_dt = is_v ? near_v_dtype : near_k_dtype;
        const kernels::KvDtype far_dt  = is_v ? far_v_dtype : far_k_dtype;
        const auto near_pool           = is_v ? near_v_pool : near_k_pool;
        const auto far_pool            = is_v ? far_v_pool : far_k_pool;
        const bool in_place            = is_v ? in_place_v : in_place_k;

        if (!is_far) {
            return kernels::kv_dequantize_vec_cpu(
                near_dt, n_head_kv, head_dim, phys_blk, h_kv, tok_in_blk, near_pool, dst);
        }
        if (!in_place) {
            return kernels::kv_dequantize_vec_cpu(
                far_dt, n_head_kv, head_dim, phys_blk, h_kv, tok_in_blk, far_pool, dst);
        }
        // In-place far block stored inside near head-block stride slot
        const uint64_t near_hb = kernels::kv_head_block_bytes(near_dt, head_dim);
        const uint64_t far_hb  = kernels::kv_head_block_bytes(far_dt, head_dim);
        const uint64_t off     = (static_cast<uint64_t>(phys_blk) * n_head_kv + h_kv) * near_hb;
        if (off + far_hb > near_pool.size()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "cpu_reference_elastic_kv_attention: in-place pool OOB");
        }
        return kernels::kv_dequantize_vec_cpu(
            far_dt, 1u, head_dim, 0u, 0u, tok_in_blk, near_pool.subspan(static_cast<size_t>(off), static_cast<size_t>(far_hb)), dst);
    };

    for (uint32_t t = 0u; t < T; ++t) {
        const uint32_t q_pos    = q_pos_base + t;
        const uint32_t kv_end   = causal ? std::min<uint32_t>(q_pos + 1u, n_kv) : n_kv;
        const uint32_t kv_start = (swa_window > 0u && q_pos >= swa_window) ? (q_pos - swa_window + 1u) : 0u;
        const uint32_t n_valid  = (kv_end > kv_start) ? (kv_end - kv_start) : 0u;

        scores.assign(n_valid, -std::numeric_limits<double>::infinity());
        probs.assign(n_valid, 0.0);

        for (uint32_t h_q = 0u; h_q < n_head_q; ++h_q) {
            const uint32_t h_kv  = h_q / gqa_ratio;
            const size_t   q_off = (static_cast<size_t>(t) * n_head_q + h_q) * head_dim;

            double m_val = -std::numeric_limits<double>::infinity();
            for (uint32_t idx = 0u; idx < n_valid; ++idx) {
                const uint32_t pos = kv_start + idx;
                const uint32_t lb  = pos / kernels::kKvBlockSize;
                const uint32_t tok = pos % kernels::kKvBlockSize;
                if (lb >= block_table.size()) {
                    return core::Status::Error(core::ErrorCode::InvalidArgument, "cpu_reference_elastic_kv_attention: block_table OOB");
                }
                const int32_t raw    = block_table[lb];
                const bool    is_far = is_encoded_far_block(raw) ||
                                       (lb < block_tiers_opt.size() && block_tiers_opt[lb] != 0u);
                const uint32_t pblk  = static_cast<uint32_t>(decode_physical_block_id(raw));
                if (auto st = read_kv_vec(false, pblk, is_far, h_kv, tok, k_vec); !st.ok()) {
                    return st;
                }
                double dot = 0.0;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    dot += static_cast<double>(kernels::f16_to_f32(q_f16[q_off + d])) * static_cast<double>(k_vec[d]);
                }
                const double sc = dot * eff_scale;
                scores[idx]     = sc;
                m_val           = std::max(m_val, sc);
            }

            double sum_p = 0.0;
            for (uint32_t idx = 0u; idx < n_valid; ++idx) {
                const double p = std::isfinite(m_val) ? std::exp(scores[idx] - m_val) : 0.0;
                probs[idx]     = p;
                sum_p         += p;
            }

            std::vector<double> acc(head_dim, 0.0);
            for (uint32_t idx = 0u; idx < n_valid; ++idx) {
                const double p = probs[idx];
                if (p <= 0.0) {
                    continue;
                }
                const uint32_t pos   = kv_start + idx;
                const uint32_t lb    = pos / kernels::kKvBlockSize;
                const uint32_t tok   = pos % kernels::kKvBlockSize;
                const int32_t  raw   = block_table[lb];
                const bool     is_far = is_encoded_far_block(raw) ||
                                        (lb < block_tiers_opt.size() && block_tiers_opt[lb] != 0u);
                const uint32_t pblk  = static_cast<uint32_t>(decode_physical_block_id(raw));
                if (auto st = read_kv_vec(true, pblk, is_far, h_kv, tok, v_vec); !st.ok()) {
                    return st;
                }
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    acc[d] += p * static_cast<double>(v_vec[d]);
                }
            }

            const double inv_l = (sum_p > 0.0) ? (1.0 / sum_p) : 0.0;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                double val = acc[d] * inv_l;
                if (!gate_f16_opt.empty()) {
                    const double gx = static_cast<double>(kernels::f16_to_f32(gate_f16_opt[q_off + d]));
                    const double sg = 1.0 / (1.0 + std::exp(-std::clamp(gx, -88.0, 88.0)));
                    val *= sg;
                }
                out_f32[q_off + d] = static_cast<float>(val);
            }
        }
    }

    return core::Status::Ok();
}

} // namespace valinor::engine::kv
