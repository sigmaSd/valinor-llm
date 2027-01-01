#include "valinor/engine/blocks/moe_block.hpp"

#include "valinor/core/diagnostics.hpp"
#include "valinor/core/fault_injector.hpp"
#include "valinor/engine/kernels/fused_ops.hpp"

#include <algorithm>
#include <numeric>
#include <string>

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
#include <hip/hip_runtime.h>
#endif

namespace valinor::engine::blocks {

namespace {

constexpr size_t align_up_256_sz(size_t bytes) noexcept {
    return (bytes + 255u) & ~size_t{255u};
}

constexpr uint64_t align_up_256_u64(uint64_t bytes) noexcept {
    return (bytes + 255ull) & ~255ull;
}

core::Result<std::vector<std::pair<uint32_t, uint32_t>>> split_dim_aligned(
    uint32_t dim,
    uint32_t world_size,
    uint32_t base_align,
    std::string_view dim_name) {
    if (dim == 0u) {
        return std::vector<std::pair<uint32_t, uint32_t>>(world_size, {0u, 0u});
    }
    if ((dim % base_align) != 0u) {
        const std::string ctx =
            std::string(dim_name) + "=" + std::to_string(dim) +
            " base_align=" + std::to_string(base_align);
        core::log_diag_error(
            "engine", "moe", "MoE dimension is not divisible by required quant block alignment",
            ctx,
            "Ensure MoE intermediate dimension is a multiple of lcm(64, max_quant_block_size)");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "compute_moe_tp_shards: " + ctx);
    }

    // Promote 64 -> 128 alignment when dim is a multiple of 128 with >= world_size 128-row blocks
    // (gives clean 1920/1792 split on Cascade-3 shared_ffn=3712 and zero partial 128-row prefill tiles!).
    uint32_t eff_align = base_align;
    if (base_align == 64u && (dim % 128u) == 0u && (dim / 128u) >= world_size) {
        eff_align = 128u;
    }

    const uint32_t n_blocks = dim / eff_align;
    const uint32_t base_blk = n_blocks / world_size;
    const uint32_t rem_blk  = n_blocks % world_size;

    std::vector<std::pair<uint32_t, uint32_t>> out(world_size);
    uint32_t cursor = 0u;
    for (uint32_t r = 0u; r < world_size; ++r) {
        const uint32_t local = (base_blk + (r < rem_blk ? 1u : 0u)) * eff_align;
        out[r]               = {cursor, local};
        cursor              += local;
    }
    return out;
}

core::Status validate_expert_spans(
    std::span<const kernels::WeightTensor> up_experts,
    std::span<const kernels::WeightTensor> down_experts,
    std::span<const uint8_t> expert_in_host_ram) {
    if (up_experts.empty() || up_experts.size() != down_experts.size() ||
        up_experts.size() > kernels::kMaxMoeExperts) {
        const std::string ctx =
            "up_count=" + std::to_string(up_experts.size()) +
            " down_count=" + std::to_string(down_experts.size());
        core::log_diag_error(
            "engine", "moe", "Invalid expert span count in MoeExpertPointerTable",
            ctx,
            "Provide matching non-empty up/down expert spans with 1 <= E <= 1024");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "MoeExpertPointerTable: invalid expert count (" + ctx + ")");
    }
    if (!expert_in_host_ram.empty() && expert_in_host_ram.size() != up_experts.size()) {
        core::log_diag_error(
            "engine", "moe", "expert_in_host_ram size mismatch",
            "flags=" + std::to_string(expert_in_host_ram.size()) +
                " experts=" + std::to_string(up_experts.size()),
            "Leave expert_in_host_ram empty (all VRAM) or pass one bool per expert");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "MoeExpertPointerTable: expert_in_host_ram length mismatch");
    }

    const auto& u0 = up_experts[0];
    const auto& d0 = down_experts[0];
    if (!u0.valid() || !d0.valid() || u0.rows != d0.cols || u0.cols != d0.rows) {
        core::log_diag_error(
            "engine", "moe", "Invalid expert 0 WeightTensor geometry",
            "up=" + std::to_string(u0.rows) + "x" + std::to_string(u0.cols) +
                " down=" + std::to_string(d0.rows) + "x" + std::to_string(d0.cols),
            "Ensure up[e] is [expert_ffn_local, H] and down[e] is [H, expert_ffn_local]");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "MoeExpertPointerTable: invalid expert 0 geometry");
    }

    for (size_t e = 1u; e < up_experts.size(); ++e) {
        const auto& ue = up_experts[e];
        const auto& de = down_experts[e];
        if (!ue.valid() || !de.valid() ||
            ue.rows != u0.rows || ue.cols != u0.cols || ue.quant != u0.quant ||
            de.rows != d0.rows || de.cols != d0.cols || de.quant != d0.quant) {
            const std::string ctx =
                "expert=" + std::to_string(e) +
                " expected_up=" + std::to_string(u0.rows) + "x" + std::to_string(u0.cols) +
                "(" + std::string(kernels::quant_id_name(u0.quant)) + ")" +
                " expected_down=" + std::to_string(d0.rows) + "x" + std::to_string(d0.cols) +
                "(" + std::string(kernels::quant_id_name(d0.quant)) + ")";
            core::log_diag_error(
                "engine", "moe", "Expert tensor shape/quant inconsistency across MoE bank",
                ctx,
                "Ensure all experts in a layer share uniform up shape/quant and uniform down shape/quant");
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "MoeExpertPointerTable: expert " + std::to_string(e) + " mismatch");
        }
    }
    return core::Status::Ok();
}

} // namespace

// ---------------------------------------------------------------------------
// TP Sharding Helpers
// ---------------------------------------------------------------------------
uint32_t compute_moe_min_col_align(
    kernels::QuantId up_quant,
    kernels::QuantId down_quant,
    kernels::QuantId shared_up_quant,
    kernels::QuantId shared_down_quant) noexcept {
    uint32_t max_blk = 1u;
    const kernels::QuantId qs[4] = {up_quant, down_quant, shared_up_quant, shared_down_quant};
    for (kernels::QuantId q : qs) {
        if (kernels::is_valid_quant_id(q)) {
            max_blk = std::max(max_blk, kernels::gguf_quant_block_size(q));
        }
    }
    return std::lcm(64u, max_blk);
}

core::Result<std::vector<MoeTpShard>> compute_moe_tp_shards(
    uint32_t expert_ffn,
    uint32_t shared_ffn,
    uint32_t world_size,
    uint32_t min_col_align) {
    if (world_size == 0u) {
        core::log_diag_error(
            "engine", "moe", "Invalid TP world_size=0 in compute_moe_tp_shards",
            "world_size=0",
            "Specify world_size >= 1 for MoE TP sharding");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "compute_moe_tp_shards: world_size must be >= 1");
    }
    if (expert_ffn == 0u) {
        core::log_diag_error(
            "engine", "moe", "Invalid expert_ffn=0 in compute_moe_tp_shards",
            "expert_ffn=0",
            "Provide expert_ffn > 0");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "compute_moe_tp_shards: expert_ffn must be > 0");
    }

    const uint32_t base_align = std::lcm(64u, (min_col_align == 0u) ? 1u : min_col_align);
    auto exp_splits = split_dim_aligned(expert_ffn, world_size, base_align, "expert_ffn");
    if (!exp_splits.ok()) {
        return exp_splits.status();
    }
    auto sh_splits = split_dim_aligned(shared_ffn, world_size, base_align, "shared_ffn");
    if (!sh_splits.ok()) {
        return sh_splits.status();
    }

    std::vector<MoeTpShard> shards(world_size);
    for (uint32_t r = 0u; r < world_size; ++r) {
        shards[r].rank              = r;
        shards[r].expert_ffn_offset = exp_splits.value()[r].first;
        shards[r].expert_ffn_local  = exp_splits.value()[r].second;
        shards[r].shared_ffn_offset = sh_splits.value()[r].first;
        shards[r].shared_ffn_local  = sh_splits.value()[r].second;
    }
    return shards;
}

// ---------------------------------------------------------------------------
// MoeExpertPointerTable
// ---------------------------------------------------------------------------
uint64_t MoeExpertPointerTable::required_arena_bytes(uint32_t n_experts) noexcept {
    if (n_experts == 0u || n_experts > kernels::kMaxMoeExperts) {
        return 0ull;
    }
    const uint64_t ptr_slab   = align_up_256_u64(static_cast<uint64_t>(n_experts) * sizeof(const void*));
    const uint64_t scale_slab = align_up_256_u64(static_cast<uint64_t>(n_experts) * sizeof(float));
    return 2ull * ptr_slab + 2ull * scale_slab;
}

core::Result<MoeExpertPointerTable> MoeExpertPointerTable::create_cpu(
    std::span<const kernels::WeightTensor> up_experts,
    std::span<const kernels::WeightTensor> down_experts,
    std::span<const uint8_t> expert_in_host_ram) {
    if (auto st = core::FaultInjector::instance().check(kFaultMoeTableOom); !st.ok()) {
        core::log_diag_error(
            "engine", "moe", "Injected OOM fault while creating MoeExpertPointerTable",
            "fault=moe_table_oom",
            "Increase VramArena::StaticWeights capacity or clear injected fault");
        return st;
    }
    if (auto st = validate_expert_spans(up_experts, down_experts, expert_in_host_ram); !st.ok()) {
        return st;
    }

    const size_t E = up_experts.size();
    MoeExpertPointerTable tbl;
    tbl.up_weights_.assign(up_experts.begin(), up_experts.end());
    tbl.down_weights_.assign(down_experts.begin(), down_experts.end());
    tbl.expert_in_host_ram_.assign(E, uint8_t{0});
    tbl.host_up_ptrs_.resize(E);
    tbl.host_down_ptrs_.resize(E);
    tbl.host_up_scales_.resize(E);
    tbl.host_down_scales_.resize(E);

    for (size_t e = 0u; e < E; ++e) {
        const bool in_host         = !expert_in_host_ram.empty() && (expert_in_host_ram[e] != 0u);
        tbl.expert_in_host_ram_[e] = in_host ? uint8_t{1} : uint8_t{0};
        if (in_host) {
            ++tbl.host_count_;
        } else {
            ++tbl.vram_count_;
        }
        tbl.host_up_ptrs_[e]    = up_experts[e].data;
        tbl.host_down_ptrs_[e]  = down_experts[e].data;
        tbl.host_up_scales_[e]  = (up_experts[e].fp8_w_scale > 0.0f) ? up_experts[e].fp8_w_scale : 1.0f;
        tbl.host_down_scales_[e] = (down_experts[e].fp8_w_scale > 0.0f) ? down_experts[e].fp8_w_scale : 1.0f;
    }

    tbl.dev_table_.up_ptrs_dev        = tbl.host_up_ptrs_.data();
    tbl.dev_table_.down_ptrs_dev      = tbl.host_down_ptrs_.data();
    tbl.dev_table_.up_fp8_scales_dev  = tbl.host_up_scales_.data();
    tbl.dev_table_.down_fp8_scales_dev = tbl.host_down_scales_.data();
    tbl.dev_table_.n_experts            = static_cast<uint32_t>(E);
    tbl.dev_table_.expert_ffn_local     = up_experts[0].rows;
    tbl.dev_table_.hidden_size          = up_experts[0].cols;
    tbl.dev_table_.up_row_tile_stride   = up_experts[0].effective_row_tile_stride();
    tbl.dev_table_.down_row_tile_stride = down_experts[0].effective_row_tile_stride();
    tbl.dev_table_.up_quant             = up_experts[0].quant;
    tbl.dev_table_.down_quant           = down_experts[0].quant;
    return tbl;
}

void MoeExpertPointerTable::set_expert_ptrs_host(
    uint32_t expert_id,
    const void* up_dev_ptr,
    const void* down_dev_ptr,
    bool in_host) noexcept {
    if (expert_id >= host_up_ptrs_.size()) {
        return;
    }
    const bool was_host = (expert_in_host_ram_[expert_id] != 0u);
    if (was_host != in_host) {
        expert_in_host_ram_[expert_id] = in_host ? uint8_t{1} : uint8_t{0};
        if (in_host) {
            if (vram_count_ > 0u) --vram_count_;
            ++host_count_;
        } else {
            if (host_count_ > 0u) --host_count_;
            ++vram_count_;
        }
    }
    host_up_ptrs_[expert_id]   = up_dev_ptr;
    host_down_ptrs_[expert_id] = down_dev_ptr;
}

core::Status MoeExpertPointerTable::sync_pointer_table_async(
    const runtime::HipStream& stream,
    void* pinned_stage_2e_ptrs) const {
    if (!valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MoeExpertPointerTable::sync_pointer_table_async: invalid table");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MoeExpertPointerTable::sync_pointer_table_async: invalid stream");
    }
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const size_t ptr_bytes = host_up_ptrs_.size() * sizeof(const void*);
    const void*  src_up    = host_up_ptrs_.data();
    const void*  src_dn    = host_down_ptrs_.data();
    if (pinned_stage_2e_ptrs != nullptr) {
        auto* p = static_cast<uint8_t*>(pinned_stage_2e_ptrs);
        std::memcpy(p, host_up_ptrs_.data(), ptr_bytes);
        std::memcpy(p + ptr_bytes, host_down_ptrs_.data(), ptr_bytes);
        src_up = p;
        src_dn = p + ptr_bytes;
    }
    void* dst_up = const_cast<void*>(static_cast<const void*>(dev_table_.up_ptrs_dev));
    void* dst_dn = const_cast<void*>(static_cast<const void*>(dev_table_.down_ptrs_dev));
    hipError_t err = hipMemcpyAsync(dst_up, src_up, ptr_bytes, hipMemcpyHostToDevice, stream.native_handle());
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "MoeExpertPointerTable: sync up_ptrs H2D", stream.device_id());
    }
    err = hipMemcpyAsync(dst_dn, src_dn, ptr_bytes, hipMemcpyHostToDevice, stream.native_handle());
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "MoeExpertPointerTable: sync down_ptrs H2D", stream.device_id());
    }
    return core::Status::Ok();
#else
    (void)stream;
    (void)pinned_stage_2e_ptrs;
    return core::Status::Ok();
#endif
}

core::Result<MoeExpertPointerTable> MoeExpertPointerTable::create_in_arena(
    runtime::VramArena& arena,
    const runtime::HipStream& stream,
    std::span<const kernels::WeightTensor> up_experts,
    std::span<const kernels::WeightTensor> down_experts,
    std::span<const uint8_t> expert_in_host_ram) {
    auto cpu_res = create_cpu(up_experts, down_experts, expert_in_host_ram);
    if (!cpu_res.ok()) {
        return cpu_res.status();
    }
    MoeExpertPointerTable tbl = std::move(cpu_res.value());

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "MoeExpertPointerTable::create_in_arena: invalid HipStream");
    }
    const uint32_t E          = tbl.dev_table_.n_experts;
    const uint64_t ptr_slab   = align_up_256_u64(static_cast<uint64_t>(E) * sizeof(const void*));
    const uint64_t scale_slab = align_up_256_u64(static_cast<uint64_t>(E) * sizeof(float));
    const uint64_t total_b    = required_arena_bytes(E);

    auto slice_res = arena.alloc_static_weight(total_b, 256ull);
    if (!slice_res.ok()) {
        core::log_diag_error(
            "engine", "moe", "Failed to allocate StaticWeights slab for MoeExpertPointerTable",
            "required_bytes=" + std::to_string(total_b) + " E=" + std::to_string(E),
            "Increase VramZoneBudget::static_weights_bytes to include MoeExpertPointerTable::required_arena_bytes(E)");
        return slice_res.status();
    }

    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }

    auto* const base      = static_cast<uint8_t*>(slice_res.value().ptr);
    void* const d_up_p    = base;
    void* const d_down_p  = base + ptr_slab;
    void* const d_up_s    = base + 2ull * ptr_slab;
    void* const d_down_s  = base + 2ull * ptr_slab + scale_slab;

    const size_t ptr_bytes   = static_cast<size_t>(E) * sizeof(const void*);
    const size_t scale_bytes = static_cast<size_t>(E) * sizeof(float);

    auto copy_h2d = [&](void* dst, const void* src, size_t n, const char* what) -> core::Status {
        const hipError_t err = hipMemcpyAsync(dst, src, n, hipMemcpyHostToDevice, stream.native_handle());
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, what, stream.device_id());
        }
        return core::Status::Ok();
    };

    if (auto st = copy_h2d(d_up_p, tbl.host_up_ptrs_.data(), ptr_bytes, "MoeTable H2D up_ptrs"); !st.ok()) {
        return st;
    }
    if (auto st = copy_h2d(d_down_p, tbl.host_down_ptrs_.data(), ptr_bytes, "MoeTable H2D down_ptrs"); !st.ok()) {
        return st;
    }
    if (auto st = copy_h2d(d_up_s, tbl.host_up_scales_.data(), scale_bytes, "MoeTable H2D up_scales"); !st.ok()) {
        return st;
    }
    if (auto st = copy_h2d(d_down_s, tbl.host_down_scales_.data(), scale_bytes, "MoeTable H2D down_scales"); !st.ok()) {
        return st;
    }
    if (auto st = stream.synchronize(); !st.ok()) {
        return st;
    }

    tbl.dev_table_.up_ptrs_dev         = static_cast<const void* const*>(d_up_p);
    tbl.dev_table_.down_ptrs_dev       = static_cast<const void* const*>(d_down_p);
    tbl.dev_table_.up_fp8_scales_dev   = static_cast<const float*>(d_up_s);
    tbl.dev_table_.down_fp8_scales_dev = static_cast<const float*>(d_down_s);
    return tbl;
#else
    (void)arena;
    (void)stream;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "MoeExpertPointerTable::create_in_arena requires HIP");
#endif
}

// ---------------------------------------------------------------------------
// MoeBlock
// ---------------------------------------------------------------------------
core::Status MoeBlock::validate() const {
    if (cfg_.hidden_size == 0u) {
        core::log_diag_error(
            "engine", "moe", "MoeBlock hidden_size must be > 0",
            "layer=" + std::to_string(cfg_.layer_idx),
            "Set MoeBlockConfig::hidden_size from model metadata");
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MoeBlock: hidden_size must be > 0");
    }
    if (has_routed_work()) {
        if (auto st = kernels::validate_moe_dispatch_config(cfg_.dispatch_config()); !st.ok()) {
            return st;
        }
        if (weights_.router_w_f32 == nullptr) {
            core::log_diag_error(
                "engine", "moe", "MoeBlock missing router_w_f32 weight",
                "layer=" + std::to_string(cfg_.layer_idx),
                "Upload ffn_gate_inp.weight [E, H] FP32 into StaticWeights");
            return core::Status::Error(core::ErrorCode::InvalidArgument, "MoeBlock: null router_w_f32");
        }
        if (!weights_.experts.valid() ||
            weights_.experts.n_experts != cfg_.n_experts ||
            weights_.experts.expert_ffn_local != cfg_.expert_ffn_local ||
            weights_.experts.hidden_size != cfg_.hidden_size ||
            weights_.experts.up_quant != cfg_.expert_up_quant ||
            weights_.experts.down_quant != cfg_.expert_down_quant) {
            core::log_diag_error(
                "engine", "moe", "MoeBlock expert table does not match MoeBlockConfig",
                "layer=" + std::to_string(cfg_.layer_idx) +
                    " cfg_E=" + std::to_string(cfg_.n_experts) +
                    " tbl_E=" + std::to_string(weights_.experts.n_experts),
                "Construct MoeExpertPointerTable with matching layer geometry and quant IDs");
            return core::Status::Error(core::ErrorCode::InvalidArgument, "MoeBlock: invalid expert table");
        }
    }
    if (has_shared_expert()) {
        if (!weights_.shared_up.valid() ||
            weights_.shared_up.rows != cfg_.shared_ffn_local ||
            weights_.shared_up.cols != cfg_.hidden_size) {
            core::log_diag_error(
                "engine", "moe", "MoeBlock invalid shared_up WeightTensor",
                "layer=" + std::to_string(cfg_.layer_idx) +
                    " expected=" + std::to_string(cfg_.shared_ffn_local) + "x" + std::to_string(cfg_.hidden_size),
                "Upload repacked ffn_up_shexp.weight [shared_ffn_local, H]");
            return core::Status::Error(core::ErrorCode::InvalidArgument, "MoeBlock: invalid shared_up");
        }
        if (!weights_.shared_down.valid() ||
            weights_.shared_down.rows != cfg_.hidden_size ||
            weights_.shared_down.cols != cfg_.shared_ffn_local) {
            core::log_diag_error(
                "engine", "moe", "MoeBlock invalid shared_down WeightTensor",
                "layer=" + std::to_string(cfg_.layer_idx) +
                    " expected=" + std::to_string(cfg_.hidden_size) + "x" + std::to_string(cfg_.shared_ffn_local),
                "Upload repacked ffn_down_shexp.weight [H, shared_ffn_local]");
            return core::Status::Error(core::ErrorCode::InvalidArgument, "MoeBlock: invalid shared_down");
        }
    }
    return core::Status::Ok();
}

size_t MoeBlock::required_scratch_bytes(uint32_t T, uint32_t split_k_override) const noexcept {
    if (T == 0u || !has_local_work()) {
        return 0u;
    }
    size_t routed_bytes = 0u;
    if (has_routed_work()) {
        routed_bytes = align_up_256_sz(kernels::moe_required_scratch_bytes(cfg_.dispatch_config(), T));
    }
    size_t shared_bytes = 0u;
    if (has_shared_expert()) {
        const size_t sh_hid = align_up_256_sz(
            static_cast<size_t>(T) * cfg_.shared_ffn_local * sizeof(uint16_t));
        const size_t sh_up_gemm = kernels::gemm_required_scratch_bytes(
            cfg_.shared_ffn_local, cfg_.hidden_size, T, split_k_override);
        const size_t sh_dn_gemm = kernels::gemm_required_scratch_bytes(
            cfg_.hidden_size, cfg_.shared_ffn_local, T, split_k_override);
        const size_t sh_gemm = align_up_256_sz(std::max(sh_up_gemm, sh_dn_gemm));
        shared_bytes         = sh_hid + sh_gemm;
    }
    // Shared expert finishes completely before routed MoE runs -> scratch regions alias cleanly!
    return std::max(routed_bytes, shared_bytes);
}

core::Status MoeBlock::forward_local(
    const runtime::HipStream& stream,
    const void* x_norm_f16,
    float* out_partial_f32,
    uint32_t T,
    void* scratch_dev,
    size_t scratch_bytes,
    ILoRAHook* lora_hook,
    uint32_t split_k_override,
    bench::RooflineProfiler* profiler,
    const kernels::GemmPeerPushF16* peer_push_f16,
    const kernels::GemmPeerPushQ8* peer_push_q8,
    int32_t* router_ids_mirror_dev) const {
    if (auto st = validate(); !st.ok()) {
        return st;
    }
    if (T == 0u) {
        return core::Status::Ok();
    }
    if (out_partial_f32 == nullptr || (has_local_work() && x_norm_f16 == nullptr)) {
        core::log_diag_error(
            "engine", "moe", "Null activation or output pointer in MoeBlock::forward_local",
            "layer=" + std::to_string(cfg_.layer_idx) + " T=" + std::to_string(T),
            "Provide valid device pointers for x_norm_f16 and out_partial_f32");
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MoeBlock: null I/O pointer");
    }

    const size_t req = required_scratch_bytes(T, split_k_override);
    if (req > 0u && (scratch_dev == nullptr || scratch_bytes < req)) {
        const std::string ctx =
            "layer=" + std::to_string(cfg_.layer_idx) +
            " required=" + std::to_string(req) +
            " provided=" + std::to_string(scratch_bytes);
        core::log_diag_error(
            "engine", "moe", "Insufficient scratch buffer in MoeBlock::forward_local",
            ctx,
            "Allocate at least MoeBlock::required_scratch_bytes(max_T) in ActivationScratch");
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MoeBlock: insufficient scratch (" + ctx + ")");
    }

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!has_local_work()) {
        auto guard = runtime::HipDeviceGuard::make(stream.device_id());
        if (!guard.ok()) {
            return guard.status();
        }
        const size_t bytes = static_cast<size_t>(T) * cfg_.hidden_size * sizeof(float);
        const hipError_t err = hipMemsetAsync(out_partial_f32, 0, bytes, stream.native_handle());
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "MoeBlock::forward_local: hipMemsetAsync", stream.device_id());
        }
        return core::Status::Ok();
    }

    // 1. Optional Shared Expert: ffn_up_shexp -> optional MoeUp LoRA -> ReLU² -> ffn_down_shexp -> optional MoeDown LoRA
    if (has_shared_expert()) {
        auto* const  base_ptr   = static_cast<uint8_t*>(scratch_dev);
        const size_t sh_hid_b   = align_up_256_sz(
            static_cast<size_t>(T) * cfg_.shared_ffn_local * sizeof(uint16_t));
        void* const  sh_hid_f16 = base_ptr;
        void* const  sh_gemm    = base_ptr + sh_hid_b;
        const size_t sh_gemm_b  = scratch_bytes - sh_hid_b;

        const bool fuse_relu2 =
            (lora_hook == nullptr) && (T <= 16u) &&
            (kernels::select_gemm_split_k(
                 weights_.shared_up.rows, weights_.shared_up.cols, T, split_k_override) == 1u);
        {
            bench::RooflineProfiler::ScopedGpuPhase prof(
                profiler, stream, bench::Phase::Gemm, weights_.shared_up.total_bytes());
            // Shared-expert up projection feeds squared-ReLU (ReLU^2) which squares FP8 E4M3 rounding;
            // keep exact FP16 WMMA on gfx12 so wmma=auto matches wmma=off cleanly across 23 MoE layers.
            if (auto st = kernels::gemm_f16_in_f16_out(
                    stream, weights_.shared_up, x_norm_f16, sh_hid_f16,
                    T, sh_gemm, sh_gemm_b, false, split_k_override, /*allow_gfx12_fp8=*/false, fuse_relu2); !st.ok()) {
                return st;
            }
        }
        if (lora_hook != nullptr) {
            if (auto st = lora_hook->apply_delta(
                    stream, cfg_.rank, cfg_.layer_idx, ProjectionKind::MoeUp,
                    x_norm_f16, sh_hid_f16, false, T,
                    cfg_.hidden_size, cfg_.shared_ffn_local, cfg_.shared_ffn_row_offset); !st.ok()) {
                return st;
            }
        }
        if (!fuse_relu2) {
            if (auto st = kernels::launch_relu2_inplace_f16(
                    stream, sh_hid_f16, static_cast<uint64_t>(T) * cfg_.shared_ffn_local); !st.ok()) {
                return st;
            }
        }
        {
            bench::RooflineProfiler::ScopedGpuPhase prof(
                profiler, stream, bench::Phase::Gemm, weights_.shared_down.total_bytes());
            // Shared-expert hidden activation is squared-ReLU (ReLU^2) with extreme intra-row dynamic range;
            // keep full FP16 activations on gfx12 (avoid single-scale FP8 E4M3 quantization underflow).
            if (auto st = kernels::gemm_f16_in_f32_out(
                    stream, weights_.shared_down, sh_hid_f16, out_partial_f32,
                    T, sh_gemm, sh_gemm_b, false, split_k_override, /*allow_gfx12_fp8=*/false); !st.ok()) {
                return st;
            }
        }
        if (lora_hook != nullptr) {
            if (auto st = lora_hook->apply_delta(
                    stream, cfg_.rank, cfg_.layer_idx, ProjectionKind::MoeDown,
                    sh_hid_f16, out_partial_f32, true, T,
                    cfg_.shared_ffn_local, cfg_.hidden_size, 0u); !st.ok()) {
                return st;
            }
        }
    }

    // 2. Routed MoE Experts: router -> bucket -> Up+ReLU² -> Down -> weighted scatter-reduce (+ optional fused BAR1 FP16 peer push!)
    const uint32_t eff_max_slab =
        (cfg_.max_slab_tokens == 0u) ? kernels::kDefaultMoePrefillSlabToks : cfg_.max_slab_tokens;
    const bool fuse_routed_peer_f16 =
        has_routed_work() &&
        (peer_push_f16 != nullptr) &&
        (peer_push_f16->peer_dst_f16 != nullptr) &&
        (T <= eff_max_slab);

    if (has_routed_work()) {
        const uint64_t active_experts = std::min<uint64_t>(
            cfg_.n_experts, static_cast<uint64_t>(T) * cfg_.top_k);
        const uint64_t up_exp_bytes =
            (weights_.experts.up_row_tile_stride > 0u)
                ? (static_cast<uint64_t>(kernels::align_up_32(cfg_.expert_ffn_local) / kernels::kTileRows) *
                   weights_.experts.up_row_tile_stride)
                : kernels::repacked_matrix_bytes(cfg_.expert_up_quant, cfg_.expert_ffn_local, cfg_.hidden_size);
        const uint64_t dn_exp_bytes =
            (weights_.experts.down_row_tile_stride > 0u)
                ? (static_cast<uint64_t>(kernels::align_up_32(cfg_.hidden_size) / kernels::kTileRows) *
                   weights_.experts.down_row_tile_stride)
                : kernels::repacked_matrix_bytes(cfg_.expert_down_quant, cfg_.hidden_size, cfg_.expert_ffn_local);
        const uint64_t routed_bytes = active_experts * (up_exp_bytes + dn_exp_bytes);

        bench::RooflineProfiler::ScopedGpuPhase prof(
            profiler, stream, bench::Phase::Gemm, routed_bytes);
        if (auto st = kernels::moe_routed_forward_f16_in_f32_out(
                stream,
                cfg_.dispatch_config(),
                weights_.experts,
                x_norm_f16,
                weights_.router_w_f32,
                weights_.router_bias_f32,
                out_partial_f32,
                T,
                scratch_dev,
                scratch_bytes,
                /*accumulate_out=*/has_shared_expert(),
                router_ids_mirror_dev,
                fuse_routed_peer_f16 ? peer_push_f16 : nullptr); !st.ok()) {
            return st;
        }
    }

    // 3. Optional TP=2 BAR1 Peer Push (FP16 decode fallback when not fused, or symmetric Q8 prefill)
    const uint64_t out_elems = static_cast<uint64_t>(T) * cfg_.hidden_size;
    if (!fuse_routed_peer_f16 && peer_push_f16 != nullptr && peer_push_f16->peer_dst_f16 != nullptr) {
        if (peer_push_f16->peer_signal_dev != nullptr &&
            peer_push_f16->local_done_counter != nullptr &&
            peer_push_f16->step_params_dev != nullptr) {
            if (auto st = kernels::launch_push_peer_and_signal_f32_to_f16(
                    stream, out_partial_f32, peer_push_f16->peer_dst_f16, out_elems,
                    peer_push_f16->local_done_counter, peer_push_f16->peer_signal_dev,
                    peer_push_f16->step_params_dev, peer_push_f16->phase_id); !st.ok()) {
                return st;
            }
        } else {
            if (auto st = kernels::launch_push_peer_f32_to_f16(
                    stream, out_partial_f32, peer_push_f16->peer_dst_f16, out_elems); !st.ok()) {
                return st;
            }
        }
    } else if (peer_push_q8 != nullptr) {
        kernels::PushPeerQ8Params qp{};
        qp.src_f32          = out_partial_f32;
        qp.local_dst_q      = peer_push_q8->local_dst_q;
        qp.local_dst_scales = peer_push_q8->local_dst_scales;
        qp.peer_dst_q       = peer_push_q8->peer_dst_q;
        qp.peer_dst_scales  = peer_push_q8->peer_dst_scales;
        qp.count            = out_elems;
        if (auto st = kernels::launch_push_peer_q8(stream, qp); !st.ok()) {
            return st;
        }
        if (peer_push_q8->peer_signal_dev != nullptr && peer_push_q8->step_params_dev != nullptr) {
            if (auto st = kernels::launch_signal_peer_u64(
                    stream, peer_push_q8->peer_signal_dev,
                    peer_push_q8->step_params_dev, peer_push_q8->phase_id); !st.ok()) {
                return st;
            }
        }
    }

    return core::Status::Ok();
#else
    (void)stream;
    (void)lora_hook;
    (void)profiler;
    (void)peer_push_f16;
    (void)peer_push_q8;
    (void)router_ids_mirror_dev;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "MoeBlock::forward_local requires HIP");
#endif
}

core::Status MoeBlock::allreduce_output(
    runtime::TpWorld& tp_world,
    std::span<float* const> rank_partials_f32,
    uint32_t T,
    uint32_t hidden_size,
    uint32_t q8_prefill_threshold) {
    if (tp_world.world_size() <= 1u || T == 0u || hidden_size == 0u) {
        return core::Status::Ok();
    }
    const size_t count = static_cast<size_t>(T) * static_cast<size_t>(hidden_size);
    if (runtime::should_use_tp_q8_allreduce(tp_world.world_size(), T, q8_prefill_threshold)) {
        return tp_world.allreduce_sum_q8(rank_partials_f32, count, T);
    }
    return tp_world.allreduce_sum_fp32(rank_partials_f32, count, T);
}

} // namespace valinor::engine::blocks
