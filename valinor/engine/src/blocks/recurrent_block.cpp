#include "valinor/engine/blocks/recurrent_block.hpp"

#include "valinor/core/diagnostics.hpp"
#include "valinor/core/fault_injector.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
#include <hip/hip_runtime.h>
#endif

namespace valinor::engine::blocks {

namespace {

inline constexpr uint32_t kMaxRecurrentPoolLayers      = 4096u;
inline constexpr uint32_t kMaxRecurrentCheckpointsSeq  = 1024u;

inline constexpr uint64_t align_up_256_u64(uint64_t bytes) noexcept {
    return (bytes + 255ull) & ~255ull;
}

inline constexpr size_t align_up_256_sz(size_t bytes) noexcept {
    return (bytes + 255u) & ~size_t{255u};
}

inline void write_u32_le(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void write_u64_le(uint8_t* dst, uint64_t v) noexcept {
    for (uint32_t i = 0u; i < 8u; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
    }
}

inline uint32_t read_u32_le(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8u) |
           (static_cast<uint32_t>(src[2]) << 16u) |
           (static_cast<uint32_t>(src[3]) << 24u);
}

inline uint64_t read_u64_le(const uint8_t* src) noexcept {
    uint64_t v = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        v |= static_cast<uint64_t>(src[i]) << (i * 8u);
    }
    return v;
}

} // namespace

// ---------------------------------------------------------------------------
// TP Sharding Geometry
// ---------------------------------------------------------------------------

kernels::Mamba2Config Mamba2TpShard::local_config(const kernels::Mamba2Config& global_cfg) const noexcept {
    kernels::Mamba2Config local = global_cfg;
    local.n_groups              = n_groups_local;
    local.n_heads               = n_heads_local;
    return local;
}

core::Result<std::vector<Mamba2TpShard>> compute_mamba2_tp_shards(
    const kernels::Mamba2Config& global_cfg,
    uint32_t world_size) {
    if (auto st = global_cfg.validate(); !st.ok()) {
        return st;
    }
    if (world_size == 0u) {
        core::log_diag_error(
            "engine", "mamba2", "Invalid TP world_size=0",
            "world_size=0",
            "Specify world_size >= 1 for Mamba-2 TP sharding");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "compute_mamba2_tp_shards: world_size must be >= 1");
    }

    const uint32_t hpg  = global_cfg.heads_per_group();
    const uint32_t base = global_cfg.n_groups / world_size;
    const uint32_t rem  = global_cfg.n_groups % world_size;

    std::vector<Mamba2TpShard> shards(world_size);
    uint32_t g_cursor = 0u;
    for (uint32_t r = 0u; r < world_size; ++r) {
        const uint32_t g_cnt = base + (r < rem ? 1u : 0u);
        auto&          s     = shards[r];
        s.rank               = r;
        s.group_start        = g_cursor;
        s.n_groups_local     = g_cnt;
        s.head_start         = g_cursor * hpg;
        s.n_heads_local      = g_cnt * hpg;
        s.d_inner_start      = s.head_start * global_cfg.head_dim;
        s.d_inner_local      = s.n_heads_local * global_cfg.head_dim;
        s.conv_dim_local     = s.d_inner_local + 2u * s.n_groups_local * global_cfg.d_state;
        s.proj_dim_local     = s.d_inner_local + s.conv_dim_local + s.n_heads_local;
        g_cursor            += g_cnt;
    }
    return shards;
}

core::Result<std::vector<LoraIndexSpan>> compute_mamba2_ssm_in_row_spans(
    const kernels::Mamba2Config& global_cfg,
    const Mamba2TpShard& shard) {
    if (auto st = global_cfg.validate(); !st.ok()) {
        return st;
    }
    const uint32_t d_in_g = global_cfg.d_inner();
    const uint32_t d_st   = global_cfg.d_state;
    const uint32_t bc_g   = global_cfg.n_groups * d_st;
    if (static_cast<uint64_t>(shard.d_inner_start) + shard.d_inner_local > d_in_g ||
        static_cast<uint64_t>(shard.group_start) + shard.n_groups_local > global_cfg.n_groups ||
        static_cast<uint64_t>(shard.head_start) + shard.n_heads_local > global_cfg.n_heads) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "compute_mamba2_ssm_in_row_spans: Mamba2TpShard exceeds global Mamba2Config bounds");
    }
    // Exact 5 gathered row slices [z_r, x_r, B_r, C_r, dt_r] matching NemotronHMoeRunner::load():
    std::vector<LoraIndexSpan> spans;
    spans.reserve(5u);
    spans.push_back(LoraIndexSpan{shard.d_inner_start, shard.d_inner_local});                             // z_r
    spans.push_back(LoraIndexSpan{d_in_g + shard.d_inner_start, shard.d_inner_local});                    // x_r
    spans.push_back(LoraIndexSpan{2u * d_in_g + shard.group_start * d_st, shard.n_groups_local * d_st});  // B_r
    spans.push_back(LoraIndexSpan{2u * d_in_g + bc_g + shard.group_start * d_st, shard.n_groups_local * d_st}); // C_r
    spans.push_back(LoraIndexSpan{2u * d_in_g + 2u * bc_g + shard.head_start, shard.n_heads_local});      // dt_r
    return spans;
}

// ---------------------------------------------------------------------------
// RecurrentStatePoolConfig & Layout Planner
// ---------------------------------------------------------------------------

core::Status RecurrentStatePoolConfig::validate() const {
    if (auto st = mamba.validate(); !st.ok()) {
        return st;
    }
    if (n_layers == 0u || n_layers > kMaxRecurrentPoolLayers || max_seqs == 0u) {
        const std::string ctx =
            "n_layers=" + std::to_string(n_layers) + " max_seqs=" + std::to_string(max_seqs);
        core::log_diag_error(
            "engine", "mamba2", "Invalid RecurrentStatePoolConfig",
            ctx, "Set n_layers in [1, 4096] and max_seqs in [1, 32]");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePoolConfig: invalid n_layers or max_seqs");
    }
    if (max_seqs > runtime::kMaxParallelSlots) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePoolConfig: max_seqs exceeds kMaxParallelSlots (32)");
    }
    if (max_checkpoints_per_seq > kMaxRecurrentCheckpointsSeq) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePoolConfig: max_checkpoints_per_seq exceeds 1024");
    }
    if (enable_spec_tail && (max_spec_nodes == 0u || max_spec_nodes > kernels::kMamba2MaxSpecNodes)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePoolConfig: max_spec_nodes must be in [1, 16] when enable_spec_tail=true");
    }
    return core::Status::Ok();
}

core::Result<RecurrentStatePoolLayout> compute_recurrent_state_pool_layout(
    const RecurrentStatePoolConfig& cfg) {
    if (auto st = cfg.validate(); !st.ok()) {
        return st;
    }

    RecurrentStatePoolLayout lay{};
    lay.conv_state_bytes  = align_up_256_u64(cfg.mamba.conv_state_bytes());
    lay.ssm_state_bytes   = align_up_256_u64(cfg.mamba.ssm_state_bytes());
    lay.layer_state_bytes = lay.conv_state_bytes + lay.ssm_state_bytes;
    lay.seq_state_bytes   = lay.layer_state_bytes * static_cast<uint64_t>(cfg.n_layers);
    lay.live_states_bytes = lay.seq_state_bytes * static_cast<uint64_t>(cfg.max_seqs);
    lay.checkpoints_bytes = lay.seq_state_bytes *
                            static_cast<uint64_t>(cfg.max_seqs) *
                            static_cast<uint64_t>(cfg.max_checkpoints_per_seq);

    uint64_t cursor     = 0u;
    lay.live_states_off = cursor;
    cursor             += lay.live_states_bytes;

    lay.checkpoints_off = cursor;
    cursor             += lay.checkpoints_bytes;

    lay.spec_tail_off = cursor;
    if (cfg.enable_spec_tail) {
        lay.spec_tail_conv_stride = kernels::mamba2_spec_tail_conv_bytes(cfg.mamba, cfg.max_spec_nodes);
        lay.spec_tail_dt_stride   = kernels::mamba2_spec_tail_dt_bytes(cfg.mamba, cfg.max_spec_nodes);
        lay.spec_tail_layer_bytes = lay.spec_tail_conv_stride + lay.spec_tail_dt_stride;
        lay.spec_tail_bytes       = lay.spec_tail_layer_bytes * static_cast<uint64_t>(cfg.n_layers);
        cursor                   += lay.spec_tail_bytes;
    }

    lay.commit_scratch_off = cursor;
    if (cfg.enable_spec_tail) {
        lay.commit_scratch_bytes =
            kernels::mamba2_commit_tail_required_scratch_bytes(cfg.mamba, cfg.max_spec_nodes);
        cursor += lay.commit_scratch_bytes;
    }

    lay.commit_slots_dev_off = cursor;
    cursor += align_up_256_u64(
        static_cast<uint64_t>(std::max<uint32_t>(cfg.max_spec_nodes, 1u)) * sizeof(int32_t));

    lay.batched_seq_ids_off = cursor;
    cursor += align_up_256_u64(static_cast<uint64_t>(cfg.max_seqs) * sizeof(uint32_t));

    lay.commit_layer_descs_off = cursor;
    if (cfg.enable_spec_tail) {
        cursor += align_up_256_u64(
            static_cast<uint64_t>(cfg.n_layers) * sizeof(kernels::Mamba2CommitTailLayerDesc));
    }

    lay.total_vram_bytes = cursor;
    return lay;
}

// ---------------------------------------------------------------------------
// RecurrentStatePool Implementation
// ---------------------------------------------------------------------------

core::Result<RecurrentStatePool> RecurrentStatePool::create_in_arena(
    const RecurrentStatePoolConfig& cfg,
    runtime::VramArena& arena,
    const runtime::HipStream* bound_stream) {
    auto lay_res = compute_recurrent_state_pool_layout(cfg);
    if (!lay_res.ok()) {
        return lay_res.status();
    }
    if (!core::FaultInjector::instance().check(kFaultRecurrentStateOom).ok() ||
        !core::FaultInjector::instance().check(runtime::kFaultHipOom).ok()) {
        core::log_diag_error(
            "engine", "mamba2", "RecurrentStatePool VRAM allocation failed (injected fault)",
            "requested_bytes=" + std::to_string(lay_res.value().total_vram_bytes),
            "Reduce max_seqs, max_checkpoints_per_seq, or increase StateAndKv VRAM budget");
        return core::Status::Error(
            core::ErrorCode::OutOfMemory,
            "RecurrentStatePool: injected OOM during StateAndKv allocation");
    }

    auto slice_res = arena.alloc_state_kv(lay_res.value().total_vram_bytes, runtime::kDefaultVramAlignment);
    if (!slice_res.ok()) {
        core::log_diag_error(
            "engine", "mamba2", "Failed to allocate RecurrentStatePool slab from VramArena::StateAndKv",
            "requested_bytes=" + std::to_string(lay_res.value().total_vram_bytes) +
                " err=" + slice_res.status().to_string(),
            "Increase VramZoneBudget::state_and_kv_bytes or lower max_seqs / max_checkpoints_per_seq");
        return slice_res.status();
    }

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    RecurrentStatePool pool{};
    pool.cfg_          = cfg;
    pool.layout_       = lay_res.value();
    pool.base_ptr_     = static_cast<uint8_t*>(slice_res.value().ptr);
    pool.gpu_backed_   = true;
    pool.device_id_    = arena.device_id();
    pool.bound_stream_ = bound_stream;
    pool.seq_active_.assign(cfg.max_seqs, 0u);
    pool.ckpt_valid_.assign(
        static_cast<size_t>(cfg.max_seqs) * cfg.max_checkpoints_per_seq, 0u);
    pool.spec_tail_nodes_.assign(cfg.n_layers, 0u);
    pool.layer_params_.resize(cfg.n_layers);

    if (auto st = pool.zero_bytes_internal(
            bound_stream, pool.base_ptr_, pool.layout_.total_vram_bytes, "RecurrentStatePool::create_in_arena");
        !st.ok()) {
        return st;
    }
    return pool;
#else
    (void)bound_stream;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "RecurrentStatePool::create_in_arena requires HIP");
#endif
}

core::Result<RecurrentStatePool> RecurrentStatePool::create_cpu(
    const RecurrentStatePoolConfig& cfg) {
    auto lay_res = compute_recurrent_state_pool_layout(cfg);
    if (!lay_res.ok()) {
        return lay_res.status();
    }
    if (!core::FaultInjector::instance().check(kFaultRecurrentStateOom).ok()) {
        core::log_diag_error(
            "engine", "mamba2", "RecurrentStatePool CPU allocation failed (injected fault)",
            "requested_bytes=" + std::to_string(lay_res.value().total_vram_bytes),
            "Reduce max_seqs or max_checkpoints_per_seq");
        return core::Status::Error(
            core::ErrorCode::OutOfMemory,
            "RecurrentStatePool: injected OOM during CPU allocation");
    }

    RecurrentStatePool pool{};
    pool.cfg_        = cfg;
    pool.layout_     = lay_res.value();
    pool.cpu_storage_.assign(static_cast<size_t>(pool.layout_.total_vram_bytes), 0u);
    pool.base_ptr_   = pool.cpu_storage_.data();
    pool.gpu_backed_ = false;
    pool.device_id_  = -1;
    pool.seq_active_.assign(cfg.max_seqs, 0u);
    pool.ckpt_valid_.assign(
        static_cast<size_t>(cfg.max_seqs) * cfg.max_checkpoints_per_seq, 0u);
    pool.spec_tail_nodes_.assign(cfg.n_layers, 0u);
    pool.layer_params_.resize(cfg.n_layers);
    return pool;
}

core::Status RecurrentStatePool::register_layer_params(
    uint32_t layer_idx,
    const RecurrentLayerStaticParams& params) {
    if (!valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "RecurrentStatePool: pool is not initialized");
    }
    if (layer_idx >= cfg_.n_layers) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::register_layer_params: layer_idx out of range");
    }
    if (params.conv_w_f32 == nullptr || params.A_f32 == nullptr) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::register_layer_params: conv_w_f32 and A_f32 must be non-null");
    }
    layer_params_[layer_idx] = params;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    commit_descs_dirty_ = true;
#endif
    return core::Status::Ok();
}

uint8_t* RecurrentStatePool::live_seq_ptr(uint32_t seq_id) const noexcept {
    return base_ptr_ + layout_.live_states_off + static_cast<uint64_t>(seq_id) * layout_.seq_state_bytes;
}

uint8_t* RecurrentStatePool::ckpt_seq_ptr(uint32_t seq_id, uint32_t slot_id) const noexcept {
    const uint64_t flat = static_cast<uint64_t>(seq_id) * cfg_.max_checkpoints_per_seq + slot_id;
    return base_ptr_ + layout_.checkpoints_off + flat * layout_.seq_state_bytes;
}

core::Status RecurrentStatePool::validate_active_seq(uint32_t seq_id, std::string_view op) const {
    if (!valid()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            std::string(op) + ": RecurrentStatePool is not initialized");
    }
    if (seq_id >= cfg_.max_seqs) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            std::string(op) + ": seq_id=" + std::to_string(seq_id) +
                " >= max_seqs=" + std::to_string(cfg_.max_seqs));
    }
    if (seq_active_[seq_id] == 0u) {
        return core::Status::Error(
            core::ErrorCode::NotFound,
            std::string(op) + ": seq_id=" + std::to_string(seq_id) + " is not active");
    }
    return core::Status::Ok();
}

core::Status RecurrentStatePool::copy_bytes_internal(
    const runtime::HipStream* stream,
    void* dst,
    const void* src,
    uint64_t bytes,
    std::string_view op) const {
    if (!gpu_backed_) {
        std::memcpy(dst, src, static_cast<size_t>(bytes));
        return core::Status::Ok();
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto guard = runtime::HipDeviceGuard::make(device_id_);
    if (!guard.ok()) {
        return guard.status();
    }
    hipError_t err = hipSuccess;
    if (stream != nullptr && stream->valid()) {
        err = hipMemcpyAsync(
            dst, src, static_cast<size_t>(bytes), hipMemcpyDeviceToDevice, stream->native_handle());
    } else {
        err = hipMemcpy(dst, src, static_cast<size_t>(bytes), hipMemcpyDeviceToDevice);
    }
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, op, device_id_);
    }
    return core::Status::Ok();
#else
    (void)stream;
    (void)dst;
    (void)src;
    (void)bytes;
    (void)op;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "GPU RecurrentStatePool requires HIP");
#endif
}

core::Status RecurrentStatePool::zero_bytes_internal(
    const runtime::HipStream* stream,
    void* dst,
    uint64_t bytes,
    std::string_view op) const {
    if (!gpu_backed_) {
        std::memset(dst, 0, static_cast<size_t>(bytes));
        return core::Status::Ok();
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto guard = runtime::HipDeviceGuard::make(device_id_);
    if (!guard.ok()) {
        return guard.status();
    }
    hipError_t err = hipSuccess;
    if (stream != nullptr && stream->valid()) {
        err = hipMemsetAsync(dst, 0, static_cast<size_t>(bytes), stream->native_handle());
    } else {
        err = hipMemset(dst, 0, static_cast<size_t>(bytes));
    }
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, op, device_id_);
    }
    return core::Status::Ok();
#else
    (void)stream;
    (void)dst;
    (void)bytes;
    (void)op;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "GPU RecurrentStatePool requires HIP");
#endif
}

core::Result<uint32_t> RecurrentStatePool::allocate_seq() {
    if (!valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "RecurrentStatePool::allocate_seq: uninitialized");
    }
    for (uint32_t s = 0u; s < cfg_.max_seqs; ++s) {
        if (seq_active_[s] == 0u) {
            if (auto st = acquire_seq(s); !st.ok()) {
                return st;
            }
            return s;
        }
    }
    core::log_diag_error(
        "engine", "mamba2", "RecurrentStatePool exhausted all sequence slots",
        "max_seqs=" + std::to_string(cfg_.max_seqs),
        "Free an inactive sequence slot or increase max_seqs at load time");
    return core::Status::Error(
        core::ErrorCode::OutOfMemory,
        "RecurrentStatePool::allocate_seq: no free sequence slots");
}

core::Status RecurrentStatePool::acquire_seq(uint32_t seq_id) {
    if (!valid() || seq_id >= cfg_.max_seqs) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::acquire_seq: invalid seq_id");
    }
    const uint8_t prev_active = seq_active_[seq_id];
    seq_active_[seq_id]       = 1u;
    if (auto st = reset_seq_impl(bound_stream_, seq_id); !st.ok()) {
        seq_active_[seq_id] = prev_active;
        return st;
    }
    return core::Status::Ok();
}

core::Status RecurrentStatePool::free_seq(uint32_t seq_id) {
    if (auto st = validate_active_seq(seq_id, "RecurrentStatePool::free_seq"); !st.ok()) {
        return st;
    }
    seq_active_[seq_id] = 0u;
    for (uint32_t slot = 0u; slot < cfg_.max_checkpoints_per_seq; ++slot) {
        ckpt_valid_[static_cast<size_t>(seq_id) * cfg_.max_checkpoints_per_seq + slot] = 0u;
    }
    clear_spec_tail_for_seq(seq_id);
    return core::Status::Ok();
}

core::Status RecurrentStatePool::reset_seq_impl(const runtime::HipStream* stream, uint32_t seq_id) {
    if (auto st = validate_active_seq(seq_id, "RecurrentStatePool::reset_seq"); !st.ok()) {
        return st;
    }
    for (uint32_t slot = 0u; slot < cfg_.max_checkpoints_per_seq; ++slot) {
        ckpt_valid_[static_cast<size_t>(seq_id) * cfg_.max_checkpoints_per_seq + slot] = 0u;
    }
    clear_spec_tail_for_seq(seq_id);
    return zero_bytes_internal(
        stream, live_seq_ptr(seq_id), layout_.seq_state_bytes, "RecurrentStatePool::reset_seq");
}

core::Status RecurrentStatePool::reset_seq(uint32_t seq_id) {
    return reset_seq_impl(bound_stream_, seq_id);
}

core::Status RecurrentStatePool::reset_seq_async(const runtime::HipStream& stream, uint32_t seq_id) {
    return reset_seq_impl(&stream, seq_id);
}

core::Status RecurrentStatePool::fork_seq_impl(
    const runtime::HipStream* stream,
    uint32_t src_seq_id,
    uint32_t dst_seq_id) {
    if (auto st = validate_active_seq(src_seq_id, "RecurrentStatePool::fork_seq(src)"); !st.ok()) {
        return st;
    }
    if (dst_seq_id >= cfg_.max_seqs) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::fork_seq: dst_seq_id out of range");
    }
    const uint8_t prev_active = seq_active_[dst_seq_id];
    seq_active_[dst_seq_id]   = 1u;
    for (uint32_t slot = 0u; slot < cfg_.max_checkpoints_per_seq; ++slot) {
        ckpt_valid_[static_cast<size_t>(dst_seq_id) * cfg_.max_checkpoints_per_seq + slot] = 0u;
    }
    clear_spec_tail_for_seq(dst_seq_id);
    if (src_seq_id == dst_seq_id) {
        return core::Status::Ok();
    }
    if (auto st = copy_bytes_internal(
            stream, live_seq_ptr(dst_seq_id), live_seq_ptr(src_seq_id),
            layout_.seq_state_bytes, "RecurrentStatePool::fork_seq");
        !st.ok()) {
        seq_active_[dst_seq_id] = prev_active;
        return st;
    }
    return core::Status::Ok();
}

core::Status RecurrentStatePool::fork_seq(uint32_t src_seq_id, uint32_t dst_seq_id) {
    return fork_seq_impl(bound_stream_, src_seq_id, dst_seq_id);
}

core::Status RecurrentStatePool::fork_seq_async(
    const runtime::HipStream& stream,
    uint32_t src_seq_id,
    uint32_t dst_seq_id) {
    return fork_seq_impl(&stream, src_seq_id, dst_seq_id);
}

core::Status RecurrentStatePool::clear_all_impl(const runtime::HipStream* stream) {
    if (!valid()) {
        return core::Status::Ok();
    }
    std::fill(seq_active_.begin(), seq_active_.end(), 0u);
    std::fill(ckpt_valid_.begin(), ckpt_valid_.end(), 0u);
    std::fill(spec_tail_nodes_.begin(), spec_tail_nodes_.end(), 0u);
    spec_tail_owner_seq_ = UINT32_MAX;
    return zero_bytes_internal(
        stream, base_ptr_, layout_.live_states_bytes + layout_.checkpoints_bytes,
        "RecurrentStatePool::clear_all");
}

core::Status RecurrentStatePool::clear_all() {
    return clear_all_impl(bound_stream_);
}

core::Status RecurrentStatePool::clear_all_async(const runtime::HipStream& stream) {
    return clear_all_impl(&stream);
}

core::Status RecurrentStatePool::save_checkpoint_impl(
    const runtime::HipStream* stream,
    uint32_t seq_id,
    uint32_t slot_id) {
    if (auto st = validate_active_seq(seq_id, "RecurrentStatePool::save_checkpoint"); !st.ok()) {
        return st;
    }
    if (slot_id >= cfg_.max_checkpoints_per_seq) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::save_checkpoint: slot_id out of range");
    }
    if (auto st = copy_bytes_internal(
            stream, ckpt_seq_ptr(seq_id, slot_id), live_seq_ptr(seq_id),
            layout_.seq_state_bytes, "RecurrentStatePool::save_checkpoint");
        !st.ok()) {
        return st;
    }
    ckpt_valid_[static_cast<size_t>(seq_id) * cfg_.max_checkpoints_per_seq + slot_id] = 1u;
    return core::Status::Ok();
}

core::Status RecurrentStatePool::save_checkpoint(uint32_t seq_id, uint32_t slot_id) {
    return save_checkpoint_impl(bound_stream_, seq_id, slot_id);
}

core::Status RecurrentStatePool::save_checkpoint_async(
    const runtime::HipStream& stream,
    uint32_t seq_id,
    uint32_t slot_id) {
    return save_checkpoint_impl(&stream, seq_id, slot_id);
}

core::Status RecurrentStatePool::save_layer_checkpoint_async(
    const runtime::HipStream& stream,
    uint32_t seq_id,
    uint32_t slot_id,
    uint32_t layer_idx) {
    if (auto st = validate_active_seq(seq_id, "RecurrentStatePool::save_layer_checkpoint"); !st.ok()) {
        return st;
    }
    if (slot_id >= cfg_.max_checkpoints_per_seq || layer_idx >= cfg_.n_layers) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::save_layer_checkpoint: slot_id or layer_idx out of range");
    }
    const uint64_t off = static_cast<uint64_t>(layer_idx) * layout_.layer_state_bytes;
    return copy_bytes_internal(
        &stream,
        ckpt_seq_ptr(seq_id, slot_id) + off,
        live_seq_ptr(seq_id) + off,
        layout_.layer_state_bytes,
        "RecurrentStatePool::save_layer_checkpoint");
}

core::Status RecurrentStatePool::mark_checkpoint_valid(
    uint32_t seq_id,
    uint32_t slot_id) {
    if (auto st = validate_active_seq(seq_id, "RecurrentStatePool::mark_checkpoint_valid"); !st.ok()) {
        return st;
    }
    if (slot_id >= cfg_.max_checkpoints_per_seq) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::mark_checkpoint_valid: slot_id out of range");
    }
    ckpt_valid_[static_cast<size_t>(seq_id) * cfg_.max_checkpoints_per_seq + slot_id] = 1u;
    return core::Status::Ok();
}

core::Status RecurrentStatePool::rollback_to_impl(
    const runtime::HipStream* stream,
    uint32_t seq_id,
    uint32_t slot_id) {
    if (auto st = validate_active_seq(seq_id, "RecurrentStatePool::rollback_to"); !st.ok()) {
        return st;
    }
    if (slot_id >= cfg_.max_checkpoints_per_seq) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::rollback_to: slot_id out of range");
    }
    if (ckpt_valid_[static_cast<size_t>(seq_id) * cfg_.max_checkpoints_per_seq + slot_id] == 0u) {
        return core::Status::Error(
            core::ErrorCode::NotFound,
            "RecurrentStatePool::rollback_to: checkpoint slot has not been saved");
    }
    clear_spec_tail_for_seq(seq_id);
    return copy_bytes_internal(
        stream, live_seq_ptr(seq_id), ckpt_seq_ptr(seq_id, slot_id),
        layout_.seq_state_bytes, "RecurrentStatePool::rollback_to");
}

core::Status RecurrentStatePool::rollback_to(uint32_t seq_id, uint32_t slot_id) {
    return rollback_to_impl(bound_stream_, seq_id, slot_id);
}

core::Status RecurrentStatePool::rollback_to_async(
    const runtime::HipStream& stream,
    uint32_t seq_id,
    uint32_t slot_id) {
    return rollback_to_impl(&stream, seq_id, slot_id);
}

core::Status RecurrentStatePool::mark_spec_tail_recorded(
    uint32_t seq_id,
    uint32_t layer_idx,
    uint32_t n_nodes) {
    if (auto st = validate_active_seq(seq_id, "RecurrentStatePool::mark_spec_tail_recorded"); !st.ok()) {
        return st;
    }
    if (!cfg_.enable_spec_tail) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::mark_spec_tail_recorded: enable_spec_tail is false");
    }
    if (layer_idx >= cfg_.n_layers || n_nodes == 0u || n_nodes > cfg_.max_spec_nodes) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::mark_spec_tail_recorded: invalid layer_idx or n_nodes");
    }
    if (spec_tail_owner_seq_ != seq_id) {
        std::fill(spec_tail_nodes_.begin(), spec_tail_nodes_.end(), 0u);
        spec_tail_owner_seq_ = seq_id;
    }
    spec_tail_nodes_[layer_idx] = n_nodes;
    return core::Status::Ok();
}

void RecurrentStatePool::clear_spec_tail_for_seq(uint32_t seq_id) noexcept {
    if (spec_tail_owner_seq_ == seq_id) {
        std::fill(spec_tail_nodes_.begin(), spec_tail_nodes_.end(), 0u);
        spec_tail_owner_seq_ = UINT32_MAX;
    }
}

core::Status RecurrentStatePool::commit_accepted_impl(
    const runtime::HipStream* stream,
    uint32_t seq_id,
    std::span<const int32_t> accepted_slots,
    void* scratch_override,
    size_t scratch_override_bytes,
    bool clear_spec_tail) {
    if (auto st = validate_active_seq(seq_id, "RecurrentStatePool::commit_accepted"); !st.ok()) {
        return st;
    }
    if (accepted_slots.size() > kernels::kMamba2MaxSpecNodes) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::commit_accepted: accepted_slots exceeds kMamba2MaxSpecNodes (16)");
    }

    const bool has_k_tail = (spec_tail_owner_seq_ == seq_id) &&
                            std::any_of(spec_tail_nodes_.begin(), spec_tail_nodes_.end(),
                                        [](uint32_t n) { return n > 0u; });

    if (accepted_slots.empty()) {
        clear_spec_tail_for_seq(seq_id);
        return core::Status::Ok();
    }

    if (!has_k_tail) {
        // Direct node-checkpoint commit mode (when caller saved per-slot checkpoints instead of K-tail).
        const int32_t final_slot = accepted_slots.back();
        if (final_slot < 0 || static_cast<uint32_t>(final_slot) >= cfg_.max_checkpoints_per_seq) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "RecurrentStatePool::commit_accepted: final accepted slot out of checkpoint range");
        }
        return rollback_to_impl(stream, seq_id, static_cast<uint32_t>(final_slot));
    }

    for (uint32_t l = 0u; l < cfg_.n_layers; ++l) {
        const uint32_t rec_n = spec_tail_nodes_[l];
        if (rec_n == 0u) {
            continue;
        }
        for (int32_t slot : accepted_slots) {
            if (slot < 0 || static_cast<uint32_t>(slot) >= rec_n) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "RecurrentStatePool::commit_accepted: slot index out of recorded K-tail bounds");
            }
        }
        if (layer_params_[l].conv_w_f32 == nullptr || layer_params_[l].A_f32 == nullptr) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "RecurrentStatePool::commit_accepted: layer_params not registered for layer " +
                    std::to_string(l));
        }
    }

    if (!gpu_backed_) {
        const uint32_t conv_dim = cfg_.mamba.conv_dim();
        for (uint32_t l = 0u; l < cfg_.n_layers; ++l) {
            const uint32_t rec_n = spec_tail_nodes_[l];
            if (rec_n == 0u) {
                continue;
            }
            const auto& lp    = layer_params_[l];
            const auto conv_w = std::span<const float>(
                lp.conv_w_f32, static_cast<size_t>(conv_dim) * cfg_.mamba.d_conv);
            const auto conv_b = (lp.conv_bias_f32 != nullptr)
                                    ? std::span<const float>(lp.conv_bias_f32, conv_dim)
                                    : std::span<const float>{};
            const auto A_sp   = std::span<const float>(lp.A_f32, cfg_.mamba.n_heads);
            const auto dt_b   = (lp.dt_bias_f32 != nullptr)
                                    ? std::span<const float>(lp.dt_bias_f32, cfg_.mamba.n_heads)
                                    : std::span<const float>{};
            const auto t_conv = std::span<const uint16_t>(
                layer_spec_tail_conv_f16(l), static_cast<size_t>(rec_n) * conv_dim);
            const auto t_dt   = std::span<const uint16_t>(
                layer_spec_tail_dt_f16(l), static_cast<size_t>(rec_n) * cfg_.mamba.n_heads);
            const auto cst    = std::span<float>(
                layer_conv_state(seq_id, l), static_cast<size_t>(cfg_.mamba.conv_state_elems()));
            const auto sst    = std::span<float>(
                layer_ssm_state(seq_id, l), static_cast<size_t>(cfg_.mamba.ssm_state_elems()));

            if (auto st = kernels::mamba2_commit_tail_reference_cpu(
                    cfg_.mamba, t_conv, t_dt, accepted_slots,
                    conv_w, conv_b, A_sp, dt_b, cst, sst);
                !st.ok()) {
                return st;
            }
        }
        if (clear_spec_tail) {
            clear_spec_tail_for_seq(seq_id);
        }
        return core::Status::Ok();
    }

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (stream == nullptr || !stream->valid()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::commit_accepted: GPU K-tail commit requires a valid HipStream");
    }

    const uint32_t n_acc     = static_cast<uint32_t>(accepted_slots.size());
    const size_t   slot_bank = clear_spec_tail ? 1u : 0u;
    for (uint32_t i = 0u; i < n_acc; ++i) {
        host_commit_slots_[slot_bank][i] = accepted_slots[i];
    }

    auto guard = runtime::HipDeviceGuard::make(stream->device_id());
    if (!guard.ok()) {
        return guard.status();
    }

    auto* slots_dev = reinterpret_cast<int32_t*>(base_ptr_ + layout_.commit_slots_dev_off);
    hipError_t err  = hipMemcpyAsync(
        slots_dev, host_commit_slots_[slot_bank].data(), n_acc * sizeof(int32_t),
        hipMemcpyHostToDevice, stream->native_handle());
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "RecurrentStatePool::commit_accepted: upload slots", stream->device_id());
    }

    const size_t per_layer_b = kernels::mamba2_commit_tail_required_scratch_bytes(cfg_.mamba, n_acc);
    const size_t batch_req_b = static_cast<size_t>(cfg_.n_layers) * per_layer_b;
    bool all_layers_recorded = (cfg_.n_layers > 1u);
    if (all_layers_recorded) {
        for (uint32_t l = 0u; l < cfg_.n_layers; ++l) {
            if (spec_tail_nodes_[l] == 0u) {
                all_layers_recorded = false;
                break;
            }
        }
    }

    if (all_layers_recorded && scratch_override != nullptr && scratch_override_bytes >= batch_req_b) {
        auto* descs_dev = reinterpret_cast<kernels::Mamba2CommitTailLayerDesc*>(
            base_ptr_ + layout_.commit_layer_descs_off);
        if (commit_descs_dirty_) {
            host_commit_descs_.resize(cfg_.n_layers);
            for (uint32_t l = 0u; l < cfg_.n_layers; ++l) {
                auto& d              = host_commit_descs_[l];
                d.spec_tail_conv_f16 = layer_spec_tail_conv_f16(l);
                d.spec_tail_dt_f16   = layer_spec_tail_dt_f16(l);
                d.conv_w_f32         = layer_params_[l].conv_w_f32;
                d.conv_bias_f32      = layer_params_[l].conv_bias_f32;
                d.A_f32              = layer_params_[l].A_f32;
                d.dt_bias_f32        = layer_params_[l].dt_bias_f32;
                d.conv_state_base_f32 = layer_conv_pool_base(l);
                d.ssm_state_base_f32  = layer_ssm_pool_base(l);
            }
            err = hipMemcpyAsync(
                descs_dev, host_commit_descs_.data(),
                static_cast<size_t>(cfg_.n_layers) * sizeof(kernels::Mamba2CommitTailLayerDesc),
                hipMemcpyHostToDevice, stream->native_handle());
            if (err != hipSuccess) {
                return runtime::hip_error_status(err, "RecurrentStatePool::commit_accepted: upload descs", stream->device_id());
            }
            commit_descs_dirty_ = false;
        }
        kernels::Mamba2CommitTailBatchedParams bp{};
        bp.cfg                     = cfg_.mamba;
        bp.layers_dev              = descs_dev;
        bp.accepted_slots_dev      = slots_dev;
        bp.conv_out_scratch        = scratch_override;
        bp.conv_out_scratch_bytes  = scratch_override_bytes;
        bp.state_seq_stride_floats = seq_state_stride_floats();
        bp.seq_id                  = seq_id;
        bp.n_layers                = cfg_.n_layers;
        bp.n_accepted              = n_acc;
        if (auto st = kernels::launch_mamba2_commit_tail_batched(*stream, bp); !st.ok()) {
            return st;
        }
        if (clear_spec_tail) {
            clear_spec_tail_for_seq(seq_id);
        }
        return core::Status::Ok();
    }

    void* const commit_scratch = base_ptr_ + layout_.commit_scratch_off;
    for (uint32_t l = 0u; l < cfg_.n_layers; ++l) {
        if (spec_tail_nodes_[l] == 0u) {
            continue;
        }
        kernels::Mamba2CommitTailParams cp{};
        cp.cfg                = cfg_.mamba;
        cp.spec_tail_conv_f16 = layer_spec_tail_conv_f16(l);
        cp.spec_tail_dt_f16   = layer_spec_tail_dt_f16(l);
        cp.accepted_slots_dev = slots_dev;
        cp.conv_w_f32         = layer_params_[l].conv_w_f32;
        cp.conv_bias_f32      = layer_params_[l].conv_bias_f32;
        cp.A_f32              = layer_params_[l].A_f32;
        cp.dt_bias_f32        = layer_params_[l].dt_bias_f32;
        cp.conv_state_f32     = layer_conv_state(seq_id, l);
        cp.ssm_state_f32      = layer_ssm_state(seq_id, l);
        cp.scratch            = commit_scratch;
        cp.scratch_bytes      = static_cast<size_t>(layout_.commit_scratch_bytes);
        cp.n_accepted         = n_acc;
        if (auto st = kernels::launch_mamba2_commit_tail(*stream, cp); !st.ok()) {
            return st;
        }
    }

    if (clear_spec_tail) {
        clear_spec_tail_for_seq(seq_id);
    }
    return core::Status::Ok();
#else
    (void)stream;
    (void)scratch_override;
    (void)scratch_override_bytes;
    (void)clear_spec_tail;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "RecurrentStatePool::commit_accepted GPU K-tail requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status RecurrentStatePool::commit_accepted(
    uint32_t seq_id,
    std::span<const int32_t> accepted_slots) {
    return commit_accepted_impl(bound_stream_, seq_id, accepted_slots, nullptr, 0u, true);
}

core::Status RecurrentStatePool::commit_accepted_async(
    const runtime::HipStream& stream,
    uint32_t seq_id,
    std::span<const int32_t> accepted_slots,
    void* scratch_override,
    size_t scratch_override_bytes,
    bool clear_spec_tail) {
    return commit_accepted_impl(&stream, seq_id, accepted_slots, scratch_override, scratch_override_bytes, clear_spec_tail);
}

// ---------------------------------------------------------------------------
// Host Serialization (--cache-disk WP 2.2 Integration + Fast Raw In-Memory DMA)
// ---------------------------------------------------------------------------

uint64_t RecurrentStatePool::serialized_seq_state_bytes() const noexcept {
    return valid() ? (kValrecHeaderBytes + layout_.seq_state_bytes) : 0u;
}

core::Status RecurrentStatePool::export_raw_ptr_into_impl(
    const runtime::HipStream* stream,
    const uint8_t* src_ptr,
    void* pinned_stage,
    uint64_t pinned_stage_bytes,
    std::string_view op,
    std::vector<uint8_t>& out) const {
    const size_t nbytes = static_cast<size_t>(layout_.seq_state_bytes);
    if (out.size() != nbytes) {
        out.resize(nbytes);
    }
    if (!gpu_backed_) {
        std::memcpy(out.data(), src_ptr, nbytes);
        return core::Status::Ok();
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    const int dev = (stream != nullptr && stream->valid()) ? stream->device_id() : device_id_;
    auto guard    = runtime::HipDeviceGuard::make(dev);
    if (!guard.ok()) {
        return guard.status();
    }
    const bool use_pinned = (pinned_stage != nullptr && pinned_stage_bytes >= layout_.seq_state_bytes);
    void*      dst_dma    = use_pinned ? pinned_stage : static_cast<void*>(out.data());
    if (stream != nullptr && stream->valid()) {
        hipError_t err = hipMemcpyAsync(
            dst_dma, src_ptr, nbytes, hipMemcpyDeviceToHost, stream->native_handle());
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, op, dev);
        }
        if (auto st = stream->synchronize(); !st.ok()) {
            return st;
        }
    } else {
        hipError_t err = hipMemcpy(dst_dma, src_ptr, nbytes, hipMemcpyDeviceToHost);
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, op, dev);
        }
    }
    if (use_pinned) {
        std::memcpy(out.data(), pinned_stage, nbytes);
    }
    return core::Status::Ok();
#else
    (void)stream;
    (void)src_ptr;
    (void)pinned_stage;
    (void)pinned_stage_bytes;
    (void)op;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "export_seq_state_raw GPU requires HIP");
#endif
}

core::Result<std::vector<uint8_t>> RecurrentStatePool::export_raw_ptr_impl(
    const runtime::HipStream* stream,
    const uint8_t* src_ptr,
    void* pinned_stage,
    uint64_t pinned_stage_bytes,
    std::string_view op) const {
    std::vector<uint8_t> raw;
    if (auto st = export_raw_ptr_into_impl(
            stream, src_ptr, pinned_stage, pinned_stage_bytes, op, raw);
        !st.ok()) {
        return st;
    }
    return raw;
}

core::Status RecurrentStatePool::import_raw_ptr_impl(
    const runtime::HipStream* stream,
    uint32_t seq_id,
    std::span<const uint8_t> raw_bytes,
    void* pinned_stage,
    uint64_t pinned_stage_bytes,
    std::string_view op) {
    if (auto st = validate_active_seq(seq_id, op); !st.ok()) {
        return st;
    }
    if (raw_bytes.size() != static_cast<size_t>(layout_.seq_state_bytes)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::import_seq_state_raw: raw byte length mismatch");
    }
    clear_spec_tail_for_seq(seq_id);
    if (!gpu_backed_) {
        std::memcpy(live_seq_ptr(seq_id), raw_bytes.data(), raw_bytes.size());
        return core::Status::Ok();
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    const int dev = (stream != nullptr && stream->valid()) ? stream->device_id() : device_id_;
    auto guard    = runtime::HipDeviceGuard::make(dev);
    if (!guard.ok()) {
        return guard.status();
    }
    const bool  use_pinned = (pinned_stage != nullptr && pinned_stage_bytes >= layout_.seq_state_bytes);
    const void* src_dma    = raw_bytes.data();
    if (use_pinned) {
        std::memcpy(pinned_stage, raw_bytes.data(), raw_bytes.size());
        src_dma = pinned_stage;
    }
    if (stream != nullptr && stream->valid()) {
        hipError_t err = hipMemcpyAsync(
            live_seq_ptr(seq_id), src_dma, raw_bytes.size(),
            hipMemcpyHostToDevice, stream->native_handle());
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, op, dev);
        }
        return stream->synchronize();
    }
    hipError_t err = hipMemcpy(
        live_seq_ptr(seq_id), src_dma, raw_bytes.size(), hipMemcpyHostToDevice);
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, op, dev);
    }
    return core::Status::Ok();
#else
    (void)stream;
    (void)pinned_stage;
    (void)pinned_stage_bytes;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "import_seq_state_raw GPU requires HIP");
#endif
}

core::Result<std::vector<uint8_t>> RecurrentStatePool::export_seq_state_raw(
    const runtime::HipStream& stream,
    uint32_t seq_id,
    void* pinned_stage,
    uint64_t pinned_stage_bytes) const {
    if (auto st = validate_active_seq(seq_id, "RecurrentStatePool::export_seq_state_raw"); !st.ok()) {
        return st;
    }
    return export_raw_ptr_impl(
        &stream, live_seq_ptr(seq_id), pinned_stage, pinned_stage_bytes,
        "RecurrentStatePool::export_seq_state_raw");
}

core::Result<std::vector<uint8_t>> RecurrentStatePool::export_checkpoint_raw(
    const runtime::HipStream& stream,
    uint32_t seq_id,
    uint32_t slot_id,
    void* pinned_stage,
    uint64_t pinned_stage_bytes) const {
    if (auto st = validate_active_seq(seq_id, "RecurrentStatePool::export_checkpoint_raw"); !st.ok()) {
        return st;
    }
    if (slot_id >= cfg_.max_checkpoints_per_seq) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::export_checkpoint_raw: slot_id out of range");
    }
    if (ckpt_valid_[static_cast<size_t>(seq_id) * cfg_.max_checkpoints_per_seq + slot_id] == 0u) {
        return core::Status::Error(
            core::ErrorCode::NotFound,
            "RecurrentStatePool::export_checkpoint_raw: checkpoint slot has not been saved");
    }
    return export_raw_ptr_impl(
        &stream, ckpt_seq_ptr(seq_id, slot_id), pinned_stage, pinned_stage_bytes,
        "RecurrentStatePool::export_checkpoint_raw");
}

core::Status RecurrentStatePool::export_seq_state_raw_into(
    const runtime::HipStream& stream,
    uint32_t seq_id,
    void* pinned_stage,
    uint64_t pinned_stage_bytes,
    std::vector<uint8_t>& out) const {
    if (auto st = validate_active_seq(seq_id, "RecurrentStatePool::export_seq_state_raw_into"); !st.ok()) {
        return st;
    }
    return export_raw_ptr_into_impl(
        &stream, live_seq_ptr(seq_id), pinned_stage, pinned_stage_bytes,
        "RecurrentStatePool::export_seq_state_raw_into", out);
}

core::Status RecurrentStatePool::export_checkpoint_raw_into(
    const runtime::HipStream& stream,
    uint32_t seq_id,
    uint32_t slot_id,
    void* pinned_stage,
    uint64_t pinned_stage_bytes,
    std::vector<uint8_t>& out) const {
    if (auto st = validate_active_seq(seq_id, "RecurrentStatePool::export_checkpoint_raw_into"); !st.ok()) {
        return st;
    }
    if (slot_id >= cfg_.max_checkpoints_per_seq) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::export_checkpoint_raw_into: slot_id out of range");
    }
    if (ckpt_valid_[static_cast<size_t>(seq_id) * cfg_.max_checkpoints_per_seq + slot_id] == 0u) {
        return core::Status::Error(
            core::ErrorCode::NotFound,
            "RecurrentStatePool::export_checkpoint_raw_into: checkpoint slot has not been saved");
    }
    return export_raw_ptr_into_impl(
        &stream, ckpt_seq_ptr(seq_id, slot_id), pinned_stage, pinned_stage_bytes,
        "RecurrentStatePool::export_checkpoint_raw_into", out);
}

core::Status RecurrentStatePool::export_seq_state_raw_into(
    uint32_t seq_id,
    std::vector<uint8_t>& out) const {
    if (auto st = validate_active_seq(seq_id, "RecurrentStatePool::export_seq_state_raw_into"); !st.ok()) {
        return st;
    }
    return export_raw_ptr_into_impl(
        bound_stream_, live_seq_ptr(seq_id), nullptr, 0u,
        "RecurrentStatePool::export_seq_state_raw_into", out);
}

core::Status RecurrentStatePool::export_checkpoint_raw_into(
    uint32_t seq_id,
    uint32_t slot_id,
    std::vector<uint8_t>& out) const {
    if (auto st = validate_active_seq(seq_id, "RecurrentStatePool::export_checkpoint_raw_into"); !st.ok()) {
        return st;
    }
    if (slot_id >= cfg_.max_checkpoints_per_seq) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::export_checkpoint_raw_into: slot_id out of range");
    }
    if (ckpt_valid_[static_cast<size_t>(seq_id) * cfg_.max_checkpoints_per_seq + slot_id] == 0u) {
        return core::Status::Error(
            core::ErrorCode::NotFound,
            "RecurrentStatePool::export_checkpoint_raw_into: checkpoint slot has not been saved");
    }
    return export_raw_ptr_into_impl(
        bound_stream_, ckpt_seq_ptr(seq_id, slot_id), nullptr, 0u,
        "RecurrentStatePool::export_checkpoint_raw_into", out);
}

core::Status RecurrentStatePool::import_seq_state_raw(
    const runtime::HipStream& stream,
    uint32_t seq_id,
    std::span<const uint8_t> raw_bytes,
    void* pinned_stage,
    uint64_t pinned_stage_bytes) {
    return import_raw_ptr_impl(
        &stream, seq_id, raw_bytes, pinned_stage, pinned_stage_bytes,
        "RecurrentStatePool::import_seq_state_raw");
}

core::Result<std::vector<uint8_t>> RecurrentStatePool::export_seq_state_raw(uint32_t seq_id) const {
    if (auto st = validate_active_seq(seq_id, "RecurrentStatePool::export_seq_state_raw"); !st.ok()) {
        return st;
    }
    return export_raw_ptr_impl(
        bound_stream_, live_seq_ptr(seq_id), nullptr, 0u, "RecurrentStatePool::export_seq_state_raw");
}

core::Result<std::vector<uint8_t>> RecurrentStatePool::export_checkpoint_raw(
    uint32_t seq_id,
    uint32_t slot_id) const {
    if (auto st = validate_active_seq(seq_id, "RecurrentStatePool::export_checkpoint_raw"); !st.ok()) {
        return st;
    }
    if (slot_id >= cfg_.max_checkpoints_per_seq) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::export_checkpoint_raw: slot_id out of range");
    }
    if (ckpt_valid_[static_cast<size_t>(seq_id) * cfg_.max_checkpoints_per_seq + slot_id] == 0u) {
        return core::Status::Error(
            core::ErrorCode::NotFound,
            "RecurrentStatePool::export_checkpoint_raw: checkpoint slot has not been saved");
    }
    return export_raw_ptr_impl(
        bound_stream_, ckpt_seq_ptr(seq_id, slot_id), nullptr, 0u,
        "RecurrentStatePool::export_checkpoint_raw");
}

core::Status RecurrentStatePool::import_seq_state_raw(
    uint32_t seq_id,
    std::span<const uint8_t> raw_bytes) {
    return import_raw_ptr_impl(
        bound_stream_, seq_id, raw_bytes, nullptr, 0u, "RecurrentStatePool::import_seq_state_raw");
}

core::Result<std::vector<uint8_t>> RecurrentStatePool::wrap_raw_state_to_valrec(
    std::span<const uint8_t> raw_bytes) const {
    if (!valid()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::wrap_raw_state_to_valrec: uninitialized");
    }
    if (raw_bytes.size() != static_cast<size_t>(layout_.seq_state_bytes)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::wrap_raw_state_to_valrec: raw payload size mismatch");
    }
    std::vector<uint8_t> blob(static_cast<size_t>(kValrecHeaderBytes + layout_.seq_state_bytes));
    uint8_t* payload = blob.data() + kValrecHeaderBytes;
    std::memcpy(payload, raw_bytes.data(), raw_bytes.size());

    std::memcpy(blob.data(), kValrecMagic.data(), kValrecMagic.size());
    write_u32_le(blob.data() + 8u, kValrecFormatVersion);
    write_u32_le(blob.data() + 12u, cfg_.n_layers);
    write_u32_le(blob.data() + 16u, cfg_.mamba.n_heads);
    write_u32_le(blob.data() + 20u, cfg_.mamba.head_dim);
    write_u32_le(blob.data() + 24u, cfg_.mamba.d_state);
    write_u32_le(blob.data() + 28u, cfg_.mamba.n_groups);
    write_u32_le(blob.data() + 32u, cfg_.mamba.d_conv);
    write_u32_le(blob.data() + 36u, 0u);
    write_u64_le(blob.data() + 40u, layout_.seq_state_bytes);

    const auto digest = core::Sha256::digest(
        std::span<const uint8_t>(payload, static_cast<size_t>(layout_.seq_state_bytes)));
    std::memcpy(blob.data() + 48u, digest.data(), digest.size());
    return blob;
}

core::Result<std::vector<uint8_t>> RecurrentStatePool::unwrap_valrec_to_raw(
    std::span<const uint8_t> blob) const {
    if (!valid()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::unwrap_valrec_to_raw: uninitialized");
    }
    if (blob.size() < kValrecHeaderBytes) {
        core::log_diag_error(
            "engine", "mamba2", "Truncated recurrent state snapshot",
            "blob_bytes=" + std::to_string(blob.size()),
            "Discard corrupt cache entry and re-prefill prompt");
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "RecurrentStatePool::import_seq_state: blob smaller than 80B header");
    }
    if (std::memcmp(blob.data(), kValrecMagic.data(), kValrecMagic.size()) != 0) {
        core::log_diag_error(
            "engine", "mamba2", "Invalid recurrent state snapshot magic",
            "expected=VALREC01",
            "Verify snapshot file was written by Valinor RecurrentStatePool");
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "RecurrentStatePool::import_seq_state: invalid magic header");
    }
    const uint32_t ver      = read_u32_le(blob.data() + 8u);
    const uint32_t n_layers = read_u32_le(blob.data() + 12u);
    const uint32_t n_heads  = read_u32_le(blob.data() + 16u);
    const uint32_t head_dim = read_u32_le(blob.data() + 20u);
    const uint32_t d_state  = read_u32_le(blob.data() + 24u);
    const uint32_t n_groups = read_u32_le(blob.data() + 28u);
    const uint32_t d_conv   = read_u32_le(blob.data() + 32u);
    const uint64_t pay_b    = read_u64_le(blob.data() + 40u);

    if (ver != kValrecFormatVersion ||
        n_layers != cfg_.n_layers ||
        n_heads != cfg_.mamba.n_heads ||
        head_dim != cfg_.mamba.head_dim ||
        d_state != cfg_.mamba.d_state ||
        n_groups != cfg_.mamba.n_groups ||
        d_conv != cfg_.mamba.d_conv ||
        pay_b != layout_.seq_state_bytes ||
        blob.size() != static_cast<size_t>(kValrecHeaderBytes + pay_b)) {
        core::log_diag_error(
            "engine", "mamba2", "Recurrent state snapshot geometry or length mismatch",
            "ver=" + std::to_string(ver) + " layers=" + std::to_string(n_layers) +
                " heads=" + std::to_string(n_heads) + " payload=" + std::to_string(pay_b),
            "Snapshot does not match active model / TP rank layout; re-prefill prompt");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::import_seq_state: snapshot geometry or size mismatch");
    }

    const auto payload_span = blob.subspan(kValrecHeaderBytes, static_cast<size_t>(pay_b));
    const auto actual_hash  = core::Sha256::digest(payload_span);
    if (std::memcmp(actual_hash.data(), blob.data() + 48u, actual_hash.size()) != 0) {
        core::log_diag_error(
            "engine", "mamba2", "Recurrent state snapshot SHA-256 verification failed",
            "payload_bytes=" + std::to_string(pay_b),
            "Delete corrupt disk cache file and re-prefill prompt");
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "RecurrentStatePool::import_seq_state: SHA-256 checksum mismatch");
    }
    return std::vector<uint8_t>(payload_span.begin(), payload_span.end());
}

core::Result<std::vector<uint8_t>> RecurrentStatePool::export_seq_state_impl(
    const runtime::HipStream* stream,
    uint32_t seq_id) const {
    if (auto st = validate_active_seq(seq_id, "RecurrentStatePool::export_seq_state"); !st.ok()) {
        return st;
    }
    auto raw = export_raw_ptr_impl(
        stream, live_seq_ptr(seq_id), nullptr, 0u, "RecurrentStatePool::export_seq_state");
    if (!raw.ok()) {
        return raw.status();
    }
    return wrap_raw_state_to_valrec(raw.value());
}

core::Result<std::vector<uint8_t>> RecurrentStatePool::export_seq_state(uint32_t seq_id) const {
    return export_seq_state_impl(bound_stream_, seq_id);
}

core::Result<std::vector<uint8_t>> RecurrentStatePool::export_seq_state(
    const runtime::HipStream& stream,
    uint32_t seq_id) const {
    return export_seq_state_impl(&stream, seq_id);
}

core::Status RecurrentStatePool::import_seq_state_impl(
    const runtime::HipStream* stream,
    uint32_t seq_id,
    std::span<const uint8_t> blob) {
    if (auto st = validate_active_seq(seq_id, "RecurrentStatePool::import_seq_state"); !st.ok()) {
        return st;
    }
    auto raw = unwrap_valrec_to_raw(blob);
    if (!raw.ok()) {
        return raw.status();
    }
    return import_raw_ptr_impl(
        stream, seq_id, raw.value(), nullptr, 0u, "RecurrentStatePool::import_seq_state");
}

core::Status RecurrentStatePool::import_seq_state(
    uint32_t seq_id,
    std::span<const uint8_t> blob) {
    return import_seq_state_impl(bound_stream_, seq_id, blob);
}

core::Status RecurrentStatePool::import_seq_state(
    const runtime::HipStream& stream,
    uint32_t seq_id,
    std::span<const uint8_t> blob) {
    return import_seq_state_impl(&stream, seq_id, blob);
}

float* RecurrentStatePool::layer_conv_state(uint32_t seq_id, uint32_t layer_idx) const noexcept {
    if (!valid() || seq_id >= cfg_.max_seqs || layer_idx >= cfg_.n_layers) {
        return nullptr;
    }
    uint8_t* ptr = live_seq_ptr(seq_id) + static_cast<uint64_t>(layer_idx) * layout_.layer_state_bytes;
    return reinterpret_cast<float*>(ptr);
}

float* RecurrentStatePool::layer_ssm_state(uint32_t seq_id, uint32_t layer_idx) const noexcept {
    if (!valid() || seq_id >= cfg_.max_seqs || layer_idx >= cfg_.n_layers) {
        return nullptr;
    }
    uint8_t* ptr = live_seq_ptr(seq_id) +
                   static_cast<uint64_t>(layer_idx) * layout_.layer_state_bytes +
                   layout_.conv_state_bytes;
    return reinterpret_cast<float*>(ptr);
}

float* RecurrentStatePool::layer_conv_pool_base(uint32_t layer_idx) const noexcept {
    return layer_conv_state(0u, layer_idx);
}

float* RecurrentStatePool::layer_ssm_pool_base(uint32_t layer_idx) const noexcept {
    return layer_ssm_state(0u, layer_idx);
}

uint64_t RecurrentStatePool::seq_state_stride_floats() const noexcept {
    return layout_.seq_state_bytes / sizeof(float);
}

uint16_t* RecurrentStatePool::layer_spec_tail_conv_f16(uint32_t layer_idx) const noexcept {
    if (!valid() || !cfg_.enable_spec_tail || layer_idx >= cfg_.n_layers) {
        return nullptr;
    }
    uint8_t* ptr = base_ptr_ + layout_.spec_tail_off +
                   static_cast<uint64_t>(layer_idx) * layout_.spec_tail_layer_bytes;
    return reinterpret_cast<uint16_t*>(ptr);
}

uint16_t* RecurrentStatePool::layer_spec_tail_dt_f16(uint32_t layer_idx) const noexcept {
    if (!valid() || !cfg_.enable_spec_tail || layer_idx >= cfg_.n_layers) {
        return nullptr;
    }
    uint8_t* ptr = base_ptr_ + layout_.spec_tail_off +
                   static_cast<uint64_t>(layer_idx) * layout_.spec_tail_layer_bytes +
                   layout_.spec_tail_conv_stride;
    return reinterpret_cast<uint16_t*>(ptr);
}

uint32_t* RecurrentStatePool::batched_seq_ids_dev() const noexcept {
    if (!valid()) {
        return nullptr;
    }
    return reinterpret_cast<uint32_t*>(base_ptr_ + layout_.batched_seq_ids_off);
}

core::Status RecurrentStatePool::upload_batched_seq_ids_async(
    const runtime::HipStream& stream,
    std::span<const uint32_t> seq_ids) {
    if (!valid()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::upload_batched_seq_ids_async: pool is not initialized");
    }
    if (seq_ids.empty()) {
        return core::Status::Ok();
    }
    if (seq_ids.size() > cfg_.max_seqs || seq_ids.size() > runtime::kMaxParallelSlots) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::upload_batched_seq_ids_async: seq_ids size exceeds max_seqs");
    }
    for (size_t i = 0u; i < seq_ids.size(); ++i) {
        if (seq_ids[i] >= cfg_.max_seqs) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "RecurrentStatePool::upload_batched_seq_ids_async: seq_id out of range");
        }
        host_batched_seq_ids_[i] = seq_ids[i];
    }
    if (!gpu_backed_) {
        std::memcpy(batched_seq_ids_dev(), host_batched_seq_ids_.data(), seq_ids.size() * sizeof(uint32_t));
        return core::Status::Ok();
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentStatePool::upload_batched_seq_ids_async: invalid HipStream");
    }
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipError_t err = hipMemcpyAsync(
        batched_seq_ids_dev(), host_batched_seq_ids_.data(),
        seq_ids.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream.native_handle());
    if (err != hipSuccess) {
        return runtime::hip_error_status(
            err, "RecurrentStatePool::upload_batched_seq_ids_async: hipMemcpyAsync", stream.device_id());
    }
    return core::Status::Ok();
#else
    (void)stream;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "upload_batched_seq_ids_async requires HIP");
#endif
}

bool RecurrentStatePool::is_seq_active(uint32_t seq_id) const noexcept {
    return seq_id < seq_active_.size() && seq_active_[seq_id] != 0u;
}

uint32_t RecurrentStatePool::active_seq_count() const noexcept {
    uint32_t cnt = 0u;
    for (uint8_t a : seq_active_) {
        cnt += (a != 0u) ? 1u : 0u;
    }
    return cnt;
}

bool RecurrentStatePool::has_checkpoint(uint32_t seq_id, uint32_t slot_id) const noexcept {
    if (seq_id >= cfg_.max_seqs || slot_id >= cfg_.max_checkpoints_per_seq) {
        return false;
    }
    return ckpt_valid_[static_cast<size_t>(seq_id) * cfg_.max_checkpoints_per_seq + slot_id] != 0u;
}

uint32_t RecurrentStatePool::spec_tail_recorded_nodes(uint32_t seq_id, uint32_t layer_idx) const noexcept {
    if (spec_tail_owner_seq_ != seq_id || layer_idx >= spec_tail_nodes_.size()) {
        return 0u;
    }
    return spec_tail_nodes_[layer_idx];
}

// ---------------------------------------------------------------------------
// RecurrentBlock Implementation
// ---------------------------------------------------------------------------

core::Status RecurrentBlock::validate() const {
    if (cfg_.mamba.d_model == 0u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentBlock: d_model must be > 0");
    }
    if (!has_local_work()) {
        return core::Status::Ok();
    }
    if (auto st = cfg_.mamba.validate(); !st.ok()) {
        return st;
    }
    const uint32_t proj_dim = cfg_.mamba.proj_dim();
    const uint32_t d_inner  = cfg_.mamba.d_inner();
    if (!weights_.W_in.valid() || weights_.W_in.rows != proj_dim || weights_.W_in.cols != cfg_.mamba.d_model) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "RecurrentBlock: invalid W_in");
    }
    if (!weights_.W_out.valid() || weights_.W_out.rows != cfg_.mamba.d_model || weights_.W_out.cols != d_inner) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "RecurrentBlock: invalid W_out");
    }
    if (weights_.conv_w_f32 == nullptr || weights_.A_f32 == nullptr ||
        weights_.D_f32 == nullptr || weights_.norm_w_f32 == nullptr) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentBlock: null conv_w, A, D, or norm_w pointer");
    }
    return core::Status::Ok();
}

size_t RecurrentBlock::required_gemm_scratch_bytes(
    uint32_t T,
    uint32_t split_k_override) const noexcept {
    if (!has_local_work() || T == 0u) {
        return 0u;
    }
    const uint32_t proj_dim   = cfg_.mamba.proj_dim();
    const uint32_t d_inner    = cfg_.mamba.d_inner();
    const uint32_t in_rows[1] = {proj_dim};

    const size_t w_in_single = kernels::gemm_required_scratch_bytes(
        proj_dim, cfg_.mamba.d_model, T, split_k_override);
    const size_t w_in_multi  = kernels::gemm_multi_required_scratch_bytes(
        std::span<const uint32_t>(in_rows, 1u), cfg_.mamba.d_model, T, split_k_override);
    const size_t w_out       = kernels::gemm_required_scratch_bytes(
        cfg_.mamba.d_model, d_inner, T, split_k_override);
    const size_t fp8_in      = kernels::gfx12_act_fp8_required_bytes(T, cfg_.mamba.d_model);
    const size_t fp8_out     = kernels::gfx12_act_fp8_required_bytes(T, d_inner);
    return std::max({w_in_single, w_in_multi, w_out, fp8_in, fp8_out});
}

size_t RecurrentBlock::required_mamba_scratch_bytes(
    uint32_t T,
    uint32_t max_slab_chunks) const noexcept {
    if (!has_local_work() || T == 0u) {
        return 0u;
    }
    return kernels::mamba2_required_scratch_bytes(cfg_.mamba, T, max_slab_chunks);
}

RecurrentScratchRequirements RecurrentBlock::required_scratch_bytes(
    uint32_t T,
    uint32_t split_k_override,
    uint32_t max_slab_chunks) const noexcept {
    RecurrentScratchRequirements req{};
    if (!has_local_work() || T == 0u) {
        return req;
    }
    req.proj_f16_bytes   = align_up_256_sz(static_cast<size_t>(T) * cfg_.mamba.proj_dim() * sizeof(uint16_t));
    req.y_norm_f16_bytes = align_up_256_sz(static_cast<size_t>(T) * cfg_.mamba.d_inner() * sizeof(uint16_t));
    req.gemm_bytes       = align_up_256_sz(required_gemm_scratch_bytes(T, split_k_override));
    req.mamba_bytes      = align_up_256_sz(required_mamba_scratch_bytes(T, max_slab_chunks));
    req.total_bytes      = req.proj_f16_bytes + req.y_norm_f16_bytes + req.gemm_bytes + req.mamba_bytes;
    return req;
}

core::Status RecurrentBlock::forward_local(
    const runtime::HipStream& stream,
    const RecurrentForwardInputs& in,
    const RecurrentScratchBuffers& scratch) const {
    if (auto st = validate(); !st.ok()) {
        return st;
    }
    if (in.T == 0u) {
        return core::Status::Ok();
    }
    if (in.out_partial_f32 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "RecurrentBlock: null out_partial_f32");
    }

    if (!has_local_work()) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
        auto guard = runtime::HipDeviceGuard::make(stream.device_id());
        if (!guard.ok()) {
            return guard.status();
        }
        const size_t bytes = static_cast<size_t>(in.T) * cfg_.mamba.d_model * sizeof(float);
        hipError_t err = hipMemsetAsync(in.out_partial_f32, 0, bytes, stream.native_handle());
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "RecurrentBlock::forward_local: hipMemsetAsync", stream.device_id());
        }
        return core::Status::Ok();
#else
        (void)stream;
        return core::Status::Error(core::ErrorCode::UnsupportedHardware, "RecurrentBlock requires HIP");
#endif
    }

    if (scratch.proj_f16 == nullptr || scratch.y_norm_f16 == nullptr) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentBlock: null proj_f16 or y_norm_f16 scratch buffer");
    }

    float*    conv_state    = in.conv_state_f32;
    float*    ssm_state     = in.ssm_state_f32;
    uint16_t* tail_conv_f16 = nullptr;
    uint16_t* tail_dt_f16   = nullptr;

    if (in.state_pool != nullptr) {
        if (!in.state_pool->is_seq_active(in.seq_id)) {
            return core::Status::Error(
                core::ErrorCode::NotFound,
                "RecurrentBlock: seq_id is not active in RecurrentStatePool");
        }
        if (conv_state == nullptr) {
            conv_state = in.state_pool->layer_conv_state(in.seq_id, cfg_.recurrent_layer_idx);
        }
        if (ssm_state == nullptr) {
            ssm_state = in.state_pool->layer_ssm_state(in.seq_id, cfg_.recurrent_layer_idx);
        }
        if (in.record_spec_tail) {
            tail_conv_f16 = in.state_pool->layer_spec_tail_conv_f16(cfg_.recurrent_layer_idx);
            tail_dt_f16   = in.state_pool->layer_spec_tail_dt_f16(cfg_.recurrent_layer_idx);
            if (tail_conv_f16 == nullptr || tail_dt_f16 == nullptr) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "RecurrentBlock: record_spec_tail requested but state_pool has spec_tail disabled");
            }
        }
    }

    if (conv_state == nullptr || ssm_state == nullptr) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentBlock: missing conv_state or ssm_state");
    }

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    const uint32_t proj_dim = cfg_.mamba.proj_dim();
    const uint32_t d_inner  = cfg_.mamba.d_inner();

    // 1. Input projection W_in: [T, d_model] -> [T, proj_dim] (FP16)
    {
        bench::RooflineProfiler::ScopedGpuPhase prof(
            in.profiler, stream, bench::Phase::Gemm, weights_.W_in.total_bytes());
        if (in.x_fp8_prequant != nullptr && in.sx_tok_prequant != nullptr) {
            const kernels::WeightTensor* ws[1]   = {&weights_.W_in};
            void*                        outs[1] = {scratch.proj_f16};
            if (auto st = kernels::gemm_multi_f16_in_f16_out(
                    stream,
                    std::span<const kernels::WeightTensor* const>(ws, 1u),
                    in.x_norm_f16,
                    std::span<void* const>(outs, 1u),
                    in.T,
                    scratch.gemm_scratch,
                    scratch.gemm_bytes,
                    in.split_k_override,
                    in.x_fp8_prequant,
                    in.sx_tok_prequant);
                !st.ok()) {
                return st;
            }
        } else {
            // Keep Mamba-2 W_in in exact FP16 on gfx12 (dt_raw feeds exp(softplus(dt) * A) with A ~ -1752).
            if (auto st = kernels::gemm_f16_in_f16_out(
                    stream,
                    weights_.W_in,
                    in.x_norm_f16,
                    scratch.proj_f16,
                    in.T,
                    scratch.gemm_scratch,
                    scratch.gemm_bytes,
                    false,
                    in.split_k_override,
                    /*allow_gfx12_fp8=*/false);
                !st.ok()) {
                return st;
            }
        }
    }

    if (in.lora_hook != nullptr) {
        if (auto st = in.lora_hook->apply_delta(
                stream, cfg_.rank, cfg_.layer_idx, cfg_.lora_in_kind,
                in.x_norm_f16, scratch.proj_f16, false, in.T, cfg_.mamba.d_model, proj_dim, 0u);
            !st.ok()) {
            return st;
        }
    }

    // 2. Mamba-2 selective state-space core (Step / DFS Tree vs Chunked SSD Prefill)
    //    Supports zero-extra-GEMM in-layer recurrent checkpointing when 0 < mid_checkpoint_tokens < T.
    {
        const uint64_t state_rw_bytes = 2ull * (cfg_.mamba.conv_state_bytes() + cfg_.mamba.ssm_state_bytes());
        bench::RooflineProfiler::ScopedGpuPhase prof(in.profiler, stream, bench::Phase::Attention, state_rw_bytes);

        auto run_mamba_segment = [&](uint32_t row_off, uint32_t seg_t, bool allow_spec_tail) -> core::Status {
            const bool use_step =
                (!in.force_ssd_prefill && seg_t <= kernels::kMamba2MaxSpecNodes) ||
                (in.tree_parents_dev != nullptr) ||
                !in.update_state ||
                (allow_spec_tail && in.record_spec_tail);

            auto* proj_seg = static_cast<uint16_t*>(scratch.proj_f16) +
                             static_cast<size_t>(row_off) * cfg_.mamba.proj_dim();
            auto* y_seg = static_cast<uint16_t*>(scratch.y_norm_f16) +
                          static_cast<size_t>(row_off) * cfg_.mamba.d_inner();

            if (use_step) {
                kernels::Mamba2StepParams sp{};
                sp.cfg                = cfg_.mamba;
                sp.proj_f16           = proj_seg;
                sp.conv_w_f32         = weights_.conv_w_f32;
                sp.conv_bias_f32      = weights_.conv_bias_f32;
                sp.A_f32              = weights_.A_f32;
                sp.D_f32              = weights_.D_f32;
                sp.dt_bias_f32        = weights_.dt_bias_f32;
                sp.norm_w_f32         = weights_.norm_w_f32;
                sp.conv_state_f32     = conv_state;
                sp.ssm_state_f32      = ssm_state;
                sp.y_norm_f16         = y_seg;
                sp.scratch            = scratch.mamba_scratch;
                sp.scratch_bytes      = scratch.mamba_bytes;
                sp.T                  = seg_t;
                sp.tree_parents_dev   = in.tree_parents_dev;
                sp.update_state       = in.update_state;
                sp.spec_tail_conv_f16 = allow_spec_tail ? tail_conv_f16 : nullptr;
                sp.spec_tail_dt_f16   = allow_spec_tail ? tail_dt_f16 : nullptr;

                if (auto st = kernels::launch_mamba2_decode_step(stream, sp); !st.ok()) {
                    return st;
                }
                if (allow_spec_tail && in.record_spec_tail && in.state_pool != nullptr) {
                    if (auto st = in.state_pool->mark_spec_tail_recorded(
                            in.seq_id, cfg_.recurrent_layer_idx, seg_t);
                        !st.ok()) {
                        return st;
                    }
                }
                return core::Status::Ok();
            }

            kernels::Mamba2PrefillParams pp{};
            pp.cfg             = cfg_.mamba;
            pp.proj_f16        = proj_seg;
            pp.conv_w_f32      = weights_.conv_w_f32;
            pp.conv_bias_f32   = weights_.conv_bias_f32;
            pp.A_f32           = weights_.A_f32;
            pp.D_f32           = weights_.D_f32;
            pp.dt_bias_f32     = weights_.dt_bias_f32;
            pp.norm_w_f32      = weights_.norm_w_f32;
            pp.conv_state_f32  = conv_state;
            pp.ssm_state_f32   = ssm_state;
            pp.y_norm_f16      = y_seg;
            pp.scratch         = scratch.mamba_scratch;
            pp.scratch_bytes   = scratch.mamba_bytes;
            pp.T               = seg_t;
            pp.max_slab_chunks = in.max_slab_chunks;

            return kernels::launch_mamba2_prefill_ssd(stream, pp);
        };

        const bool do_mid_ckpt =
            (in.mid_checkpoint_tokens > 0u) &&
            (in.mid_checkpoint_tokens < in.T) &&
            (in.state_pool != nullptr) &&
            (in.mid_checkpoint_slot != UINT32_MAX) &&
            in.update_state &&
            (in.tree_parents_dev == nullptr) &&
            !in.record_spec_tail;

        if (do_mid_ckpt) {
            if (auto st = run_mamba_segment(0u, in.mid_checkpoint_tokens, false); !st.ok()) {
                return st;
            }
            if (auto st = in.state_pool->save_layer_checkpoint_async(
                    stream, in.seq_id, in.mid_checkpoint_slot, cfg_.recurrent_layer_idx);
                !st.ok()) {
                return st;
            }
            if (auto st = run_mamba_segment(
                    in.mid_checkpoint_tokens, in.T - in.mid_checkpoint_tokens, false);
                !st.ok()) {
                return st;
            }
        } else {
            if (auto st = run_mamba_segment(0u, in.T, true); !st.ok()) {
                return st;
            }
        }
    }

    // 3. Row-parallel output projection W_out -> FP32 partial (with optional fused BAR1 peer push!)
    {
        bench::RooflineProfiler::ScopedGpuPhase prof(
            in.profiler, stream, bench::Phase::Gemm, weights_.W_out.total_bytes());
        if (in.lora_hook == nullptr && in.peer_push_f16 != nullptr) {
            if (auto st = kernels::gemm_f16_in_f32_out_peer_push_f16(
                    stream,
                    weights_.W_out,
                    scratch.y_norm_f16,
                    in.out_partial_f32,
                    in.T,
                    scratch.gemm_scratch,
                    scratch.gemm_bytes,
                    *in.peer_push_f16,
                    false,
                    in.split_k_override);
                !st.ok()) {
                return st;
            }
        } else if (in.lora_hook == nullptr && in.peer_push_q8 != nullptr) {
            if (auto st = kernels::gemm_f16_in_f32_out_peer_push_q8(
                    stream,
                    weights_.W_out,
                    scratch.y_norm_f16,
                    in.out_partial_f32,
                    in.T,
                    scratch.gemm_scratch,
                    scratch.gemm_bytes,
                    *in.peer_push_q8,
                    false,
                    in.split_k_override);
                !st.ok()) {
                return st;
            }
        } else {
            if (auto st = kernels::gemm_f16_in_f32_out(
                    stream,
                    weights_.W_out,
                    scratch.y_norm_f16,
                    in.out_partial_f32,
                    in.T,
                    scratch.gemm_scratch,
                    scratch.gemm_bytes,
                    false,
                    in.split_k_override,
                    /*allow_gfx12_fp8=*/false);
                !st.ok()) {
                return st;
            }
        }
    }

    if (in.lora_hook != nullptr) {
        if (auto st = in.lora_hook->apply_delta(
                stream, cfg_.rank, cfg_.layer_idx, cfg_.lora_out_kind,
                scratch.y_norm_f16, in.out_partial_f32, true, in.T, d_inner, cfg_.mamba.d_model, 0u);
            !st.ok()) {
            return st;
        }
    }

    return core::Status::Ok();
#else
    (void)stream;
    (void)tail_conv_f16;
    (void)tail_dt_f16;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "RecurrentBlock::forward_local requires HIP");
#endif
}

core::Status RecurrentBlock::forward_local_batched(
    const runtime::HipStream& stream,
    const RecurrentBatchedForwardInputs& in,
    const RecurrentScratchBuffers& scratch) const {
    if (auto st = validate(); !st.ok()) {
        return st;
    }
    if (in.B == 0u) {
        return core::Status::Ok();
    }
    if (in.B > runtime::kMaxParallelSlots) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentBlock::forward_local_batched: B exceeds kMaxParallelSlots (32)");
    }
    if (in.out_partial_f32 == nullptr || in.seq_ids_dev == nullptr) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentBlock::forward_local_batched: null out_partial_f32 or seq_ids_dev");
    }

    if (!has_local_work()) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
        auto guard = runtime::HipDeviceGuard::make(stream.device_id());
        if (!guard.ok()) {
            return guard.status();
        }
        const size_t bytes = static_cast<size_t>(in.B) * cfg_.mamba.d_model * sizeof(float);
        hipError_t err = hipMemsetAsync(in.out_partial_f32, 0, bytes, stream.native_handle());
        if (err != hipSuccess) {
            return runtime::hip_error_status(
                err, "RecurrentBlock::forward_local_batched: hipMemsetAsync", stream.device_id());
        }
        return core::Status::Ok();
#else
        (void)stream;
        return core::Status::Error(core::ErrorCode::UnsupportedHardware, "RecurrentBlock requires HIP");
#endif
    }

    if (scratch.proj_f16 == nullptr || scratch.y_norm_f16 == nullptr) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentBlock::forward_local_batched: null proj_f16 or y_norm_f16 scratch buffer");
    }

    float*   conv_pool = in.conv_state_pool_f32;
    float*   ssm_pool  = in.ssm_state_pool_f32;
    uint64_t stride    = in.state_seq_stride_floats;

    if (in.state_pool != nullptr) {
        if (conv_pool == nullptr) {
            conv_pool = in.state_pool->layer_conv_pool_base(cfg_.recurrent_layer_idx);
        }
        if (ssm_pool == nullptr) {
            ssm_pool = in.state_pool->layer_ssm_pool_base(cfg_.recurrent_layer_idx);
        }
        if (stride == 0u) {
            stride = in.state_pool->seq_state_stride_floats();
        }
    }

    if (conv_pool == nullptr || ssm_pool == nullptr) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RecurrentBlock::forward_local_batched: missing state pool pointers");
    }

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    const uint32_t proj_dim = cfg_.mamba.proj_dim();
    const uint32_t d_inner  = cfg_.mamba.d_inner();

    // 1. Batched W_in GEMM across all B decode slots in 1 weight read
    {
        bench::RooflineProfiler::ScopedGpuPhase prof(
            in.profiler, stream, bench::Phase::Gemm, weights_.W_in.total_bytes());
        if (auto st = kernels::gemm_f16_in_f16_out(
                stream,
                weights_.W_in,
                in.x_norm_f16,
                scratch.proj_f16,
                in.B,
                scratch.gemm_scratch,
                scratch.gemm_bytes,
                false,
                in.split_k_override);
            !st.ok()) {
            return st;
        }
    }

    if (in.lora_hook != nullptr) {
        if (auto st = in.lora_hook->apply_delta(
                stream, cfg_.rank, cfg_.layer_idx, cfg_.lora_in_kind,
                in.x_norm_f16, scratch.proj_f16, false, in.B, cfg_.mamba.d_model, proj_dim, 0u);
            !st.ok()) {
            return st;
        }
    }

    // 2. Batched Mamba-2 decode across all B sequences
    {
        const uint64_t state_rw_bytes =
            static_cast<uint64_t>(in.B) * 2ull *
            (cfg_.mamba.conv_state_bytes() + cfg_.mamba.ssm_state_bytes());
        bench::RooflineProfiler::ScopedGpuPhase prof(in.profiler, stream, bench::Phase::Attention, state_rw_bytes);

        kernels::Mamba2BatchedDecodeParams bp{};
        bp.cfg                     = cfg_.mamba;
        bp.proj_f16                = scratch.proj_f16;
        bp.conv_w_f32              = weights_.conv_w_f32;
        bp.conv_bias_f32           = weights_.conv_bias_f32;
        bp.A_f32                   = weights_.A_f32;
        bp.D_f32                   = weights_.D_f32;
        bp.dt_bias_f32             = weights_.dt_bias_f32;
        bp.norm_w_f32              = weights_.norm_w_f32;
        bp.conv_state_pool_f32     = conv_pool;
        bp.ssm_state_pool_f32      = ssm_pool;
        bp.state_seq_stride_floats = stride;
        bp.seq_ids_dev             = in.seq_ids_dev;
        bp.y_norm_f16              = scratch.y_norm_f16;
        bp.scratch                 = scratch.mamba_scratch;
        bp.scratch_bytes           = scratch.mamba_bytes;
        bp.B                       = in.B;

        if (auto st = kernels::launch_mamba2_batched_decode(stream, bp); !st.ok()) {
            return st;
        }
    }

    // 3. Batched row-parallel W_out -> FP32 partial (optional fused BAR1 FP16 push)
    {
        bench::RooflineProfiler::ScopedGpuPhase prof(
            in.profiler, stream, bench::Phase::Gemm, weights_.W_out.total_bytes());
        if (in.lora_hook == nullptr && in.peer_push_f16 != nullptr) {
            if (auto st = kernels::gemm_f16_in_f32_out_peer_push_f16(
                    stream,
                    weights_.W_out,
                    scratch.y_norm_f16,
                    in.out_partial_f32,
                    in.B,
                    scratch.gemm_scratch,
                    scratch.gemm_bytes,
                    *in.peer_push_f16,
                    false,
                    in.split_k_override);
                !st.ok()) {
                return st;
            }
        } else {
            if (auto st = kernels::gemm_f16_in_f32_out(
                    stream,
                    weights_.W_out,
                    scratch.y_norm_f16,
                    in.out_partial_f32,
                    in.B,
                    scratch.gemm_scratch,
                    scratch.gemm_bytes,
                    false,
                    in.split_k_override);
                !st.ok()) {
                return st;
            }
        }
    }

    if (in.lora_hook != nullptr) {
        if (auto st = in.lora_hook->apply_delta(
                stream, cfg_.rank, cfg_.layer_idx, cfg_.lora_out_kind,
                scratch.y_norm_f16, in.out_partial_f32, true, in.B, d_inner, cfg_.mamba.d_model, 0u);
            !st.ok()) {
            return st;
        }
    }

    return core::Status::Ok();
#else
    (void)stream;
    (void)stride;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "RecurrentBlock::forward_local_batched requires HIP");
#endif
}

core::Status RecurrentBlock::allreduce_output(
    runtime::TpWorld& tp_world,
    std::span<float* const> rank_partials_f32,
    uint32_t T,
    uint32_t d_model,
    uint32_t q8_prefill_threshold) {
    if (tp_world.world_size() <= 1u || T == 0u || d_model == 0u) {
        return core::Status::Ok();
    }
    const size_t count = static_cast<size_t>(T) * static_cast<size_t>(d_model);
    if (runtime::should_use_tp_q8_allreduce(tp_world.world_size(), T, q8_prefill_threshold)) {
        return tp_world.allreduce_sum_q8(rank_partials_f32, count, T);
    }
    return tp_world.allreduce_sum_fp32(rank_partials_f32, count, T);
}

} // namespace valinor::engine::blocks
