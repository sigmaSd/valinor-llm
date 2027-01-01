#include "valinor/engine/kv/paged_kv_manager.hpp"

#include <algorithm>
#include <cstring>

namespace valinor::engine::kv {

core::Result<KvPoolBuffers> KvPoolBuffers::allocate(
    const PagedKvConfig& config,
    uint32_t max_full_blocks_per_seq,
    uint32_t max_write_slots,
    runtime::VramArena& arena,
    uint32_t max_parallel_slots) {
    if (auto st = config.validate(); !st.ok()) {
        return st;
    }
    if (max_write_slots == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "KvPoolBuffers: max_write_slots must be > 0");
    }

    KvPoolBuffers out;
    out.layers_.resize(config.n_layers);
    out.max_full_blocks_per_seq_ = std::max<uint32_t>(1u, max_full_blocks_per_seq);
    out.swa_ring_blocks_         = config.swa_ring_blocks();
    out.max_write_slots_         = max_write_slots;
    out.max_parallel_slots_      = std::clamp<uint32_t>(max_parallel_slots, 1u, 32u);

    for (uint32_t l = 0u; l < config.n_layers; ++l) {
        const bool          is_swa  = config.is_layer_swa(l);
        const KvBackingMode backing = config.backing_for_layer(l);
        const uint64_t      k_bytes     = config.layer_k_pool_bytes(l);
        const uint64_t      v_bytes     = config.layer_v_pool_bytes(l);
        const uint64_t      far_k_bytes = config.layer_far_k_pool_bytes(l);
        const uint64_t      far_v_bytes = config.layer_far_v_pool_bytes(l);

        auto& lp       = out.layers_[l];
        lp.is_swa      = is_swa;
        lp.backing     = backing;
        lp.k_bytes     = k_bytes;
        lp.v_bytes     = v_bytes;
        lp.far_k_bytes = far_k_bytes;
        lp.far_v_bytes = far_v_bytes;

        if (backing == KvBackingMode::HostMappedSparse) {
            auto ks = arena.alloc_host_sparse_kv(k_bytes);
            if (!ks.ok()) return ks.status();
            auto vs = arena.alloc_host_sparse_kv(v_bytes);
            if (!vs.ok()) return vs.status();
            lp.k_pool_dev = ks.value().device_ptr;
            lp.v_pool_dev = vs.value().device_ptr;
            if (far_k_bytes > 0u) {
                auto fks = arena.alloc_host_sparse_kv(far_k_bytes);
                if (!fks.ok()) return fks.status();
                lp.far_k_pool_dev = fks.value().device_ptr;
            }
            if (far_v_bytes > 0u) {
                auto fvs = arena.alloc_host_sparse_kv(far_v_bytes);
                if (!fvs.ok()) return fvs.status();
                lp.far_v_pool_dev = fvs.value().device_ptr;
            }
        } else {
            auto ks = arena.alloc_state_kv(k_bytes);
            if (!ks.ok()) return ks.status();
            auto vs = arena.alloc_state_kv(v_bytes);
            if (!vs.ok()) return vs.status();
            lp.k_pool_dev = ks.value().ptr;
            lp.v_pool_dev = vs.value().ptr;
            if (far_k_bytes > 0u) {
                auto fks = arena.alloc_state_kv(far_k_bytes);
                if (!fks.ok()) return fks.status();
                lp.far_k_pool_dev = fks.value().ptr;
            }
            if (far_v_bytes > 0u) {
                auto fvs = arena.alloc_state_kv(far_v_bytes);
                if (!fvs.ok()) return fvs.status();
                lp.far_v_pool_dev = fvs.value().ptr;
            }
        }
    }

    // Allocate fixed-address device block tables & write slots inside StateAndKv (static HIP Graph safe!)
    const uint64_t full_bt_bytes = static_cast<uint64_t>(out.max_full_blocks_per_seq_) * sizeof(int32_t);
    const uint64_t swa_bt_count  = std::max<uint32_t>(1u, out.swa_ring_blocks_);
    const uint64_t swa_bt_bytes  = swa_bt_count * sizeof(int32_t);
    const uint64_t wslots_bytes  = static_cast<uint64_t>(out.max_write_slots_) * sizeof(int32_t);

    auto fbt = arena.alloc_state_kv(full_bt_bytes);
    if (!fbt.ok()) return fbt.status();
    auto sbt = arena.alloc_state_kv(swa_bt_bytes);
    if (!sbt.ok()) return sbt.status();
    auto ws  = arena.alloc_state_kv(wslots_bytes);
    if (!ws.ok()) return ws.status();

    out.full_bt_dev_     = fbt.value().as<int32_t>();
    out.swa_bt_dev_      = sbt.value().as<int32_t>();
    out.write_slots_dev_ = ws.value().as<int32_t>();

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (arena.device_id() >= 0) {
        auto dg = runtime::HipDeviceGuard::make(arena.device_id());
        if (!dg.ok()) return dg.status();
        hipError_t zerr = hipMemset(out.full_bt_dev_, 0, static_cast<size_t>(full_bt_bytes));
        if (zerr != hipSuccess) return runtime::hip_error_status(zerr, "KvPoolBuffers: zero full_bt_dev_", arena.device_id());
        zerr = hipMemset(out.swa_bt_dev_, 0, static_cast<size_t>(swa_bt_bytes));
        if (zerr != hipSuccess) return runtime::hip_error_status(zerr, "KvPoolBuffers: zero swa_bt_dev_", arena.device_id());
        zerr = hipMemset(out.write_slots_dev_, 0, static_cast<size_t>(wslots_bytes));
        if (zerr != hipSuccess) return runtime::hip_error_status(zerr, "KvPoolBuffers: zero write_slots_dev_", arena.device_id());
    }
#endif

    if (out.max_parallel_slots_ > 1u) {
        const uint64_t bfull_bytes = full_bt_bytes * static_cast<uint64_t>(out.max_parallel_slots_);
        const uint64_t bswa_bytes  = swa_bt_bytes * static_cast<uint64_t>(out.max_parallel_slots_);
        auto bfbt = arena.alloc_state_kv(bfull_bytes);
        if (!bfbt.ok()) return bfbt.status();
        auto bsbt = arena.alloc_state_kv(bswa_bytes);
        if (!bsbt.ok()) return bsbt.status();
        out.batch_full_bt_dev_ = bfbt.value().as<int32_t>();
        out.batch_swa_bt_dev_  = bsbt.value().as<int32_t>();
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
        if (arena.device_id() >= 0) {
            auto dg = runtime::HipDeviceGuard::make(arena.device_id());
            if (!dg.ok()) return dg.status();
            hipError_t zerr = hipMemset(out.batch_full_bt_dev_, 0, static_cast<size_t>(bfull_bytes));
            if (zerr != hipSuccess) return runtime::hip_error_status(zerr, "KvPoolBuffers: zero batch_full_bt_dev_", arena.device_id());
            zerr = hipMemset(out.batch_swa_bt_dev_, 0, static_cast<size_t>(bswa_bytes));
            if (zerr != hipSuccess) return runtime::hip_error_status(zerr, "KvPoolBuffers: zero batch_swa_bt_dev_", arena.device_id());
        }
#endif
    } else {
        out.batch_full_bt_dev_ = out.full_bt_dev_;
        out.batch_swa_bt_dev_  = out.swa_bt_dev_;
    }

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    const size_t staging_bytes = static_cast<size_t>(full_bt_bytes + swa_bt_bytes + wslots_bytes);
    auto pinned = runtime::HipPinnedBuffer::allocate(std::max<size_t>(staging_bytes, 64u));
    if (!pinned.ok()) {
        return pinned.status();
    }
    out.staging_pinned_ = std::move(pinned.value());

    const size_t batch_staging_bytes =
        static_cast<size_t>((full_bt_bytes + swa_bt_bytes) * static_cast<uint64_t>(out.max_parallel_slots_));
    auto bpinned = runtime::HipPinnedBuffer::allocate(std::max<size_t>(batch_staging_bytes, 64u));
    if (!bpinned.ok()) {
        return bpinned.status();
    }
    out.batch_staging_pinned_ = std::move(bpinned.value());
#endif

    return out;
}

core::Status KvPoolBuffers::upload_step_tables_async(
    const runtime::HipStream& stream,
    std::span<const int32_t> full_bt,
    std::span<const int32_t> swa_bt,
    std::span<const int32_t> write_slots) {
    if (full_bt.size() > max_full_blocks_per_seq_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "upload_step_tables_async: full_bt exceeds capacity");
    }
    if (!swa_bt.empty() && swa_bt.size() > std::max<uint32_t>(1u, swa_ring_blocks_)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "upload_step_tables_async: swa_bt exceeds capacity");
    }
    if (write_slots.size() > max_write_slots_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "upload_step_tables_async: write_slots exceeds capacity");
    }

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid() || !staging_pinned_.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "upload_step_tables_async: invalid stream or staging buffer");
    }
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }

    auto* base = staging_pinned_.host_as<int32_t>();
    int32_t* h_full = base;
    int32_t* h_swa  = h_full + max_full_blocks_per_seq_;
    int32_t* h_ws   = h_swa + std::max<uint32_t>(1u, swa_ring_blocks_);

    if (!full_bt.empty()) {
        const size_t bytes = full_bt.size() * sizeof(int32_t);
        const bool   same  = (cached_full_bt_len_ == full_bt.size()) &&
                             (std::memcmp(h_full, full_bt.data(), bytes) == 0);
        if (!same) {
            std::memcpy(h_full, full_bt.data(), bytes);
            hipError_t err = hipMemcpyAsync(
                full_bt_dev_, h_full, bytes,
                hipMemcpyHostToDevice, stream.native_handle());
            if (err != hipSuccess) {
                cached_full_bt_len_ = 0u;
                return runtime::hip_error_status(err, "KvPoolBuffers::upload_step_tables_async(full_bt)", stream.device_id());
            }
            cached_full_bt_len_ = full_bt.size();
        }
    }
    if (!swa_bt.empty()) {
        const size_t bytes = swa_bt.size() * sizeof(int32_t);
        const bool   same  = (cached_swa_bt_len_ == swa_bt.size()) &&
                             (std::memcmp(h_swa, swa_bt.data(), bytes) == 0);
        if (!same) {
            std::memcpy(h_swa, swa_bt.data(), bytes);
            hipError_t err = hipMemcpyAsync(
                swa_bt_dev_, h_swa, bytes,
                hipMemcpyHostToDevice, stream.native_handle());
            if (err != hipSuccess) {
                cached_swa_bt_len_ = 0u;
                return runtime::hip_error_status(err, "KvPoolBuffers::upload_step_tables_async(swa_bt)", stream.device_id());
            }
            cached_swa_bt_len_ = swa_bt.size();
        }
    }
    if (!write_slots.empty()) {
        std::memcpy(h_ws, write_slots.data(), write_slots.size() * sizeof(int32_t));
        hipError_t err = hipMemcpyAsync(
            write_slots_dev_, h_ws, write_slots.size() * sizeof(int32_t),
            hipMemcpyHostToDevice, stream.native_handle());
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "KvPoolBuffers::upload_step_tables_async(write_slots)", stream.device_id());
        }
    }
    return core::Status::Ok();
#else
    (void)stream;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "KvPoolBuffers upload requires HIP");
#endif
}

core::Status KvPoolBuffers::upload_batch_tables_async(
    const runtime::HipStream& stream,
    std::span<const int32_t> packed_full_bt,
    std::span<const int32_t> packed_swa_bt) {
    const size_t full_cap = static_cast<size_t>(max_full_blocks_per_seq_) * static_cast<size_t>(max_parallel_slots_);
    const size_t swa_cap  = static_cast<size_t>(std::max<uint32_t>(1u, swa_ring_blocks_)) *
                            static_cast<size_t>(max_parallel_slots_);
    if (packed_full_bt.size() > full_cap) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "upload_batch_tables_async: full_bt exceeds capacity");
    }
    if (packed_swa_bt.size() > swa_cap) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "upload_batch_tables_async: swa_bt exceeds capacity");
    }

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid() || !batch_staging_pinned_.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "upload_batch_tables_async: invalid stream or staging buffer");
    }
    // Defense-in-depth (LOW-R2-2): unconditionally invalidate single-slot dirty-tracking shadow cache
    // (when max_parallel_slots_ == 1, batch_full_bt_dev_ / batch_swa_bt_dev_ alias full_bt_dev_ / swa_bt_dev_).
    cached_full_bt_len_ = 0u;
    cached_swa_bt_len_  = 0u;
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }

    auto* base      = batch_staging_pinned_.host_as<int32_t>();
    int32_t* h_full = base;
    int32_t* h_swa  = h_full + full_cap;

    if (!packed_full_bt.empty()) {
        std::memcpy(h_full, packed_full_bt.data(), packed_full_bt.size() * sizeof(int32_t));
        hipError_t err = hipMemcpyAsync(
            batch_full_bt_dev_, h_full, packed_full_bt.size() * sizeof(int32_t),
            hipMemcpyHostToDevice, stream.native_handle());
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "KvPoolBuffers::upload_batch_tables_async(full_bt)", stream.device_id());
        }
    }
    if (!packed_swa_bt.empty()) {
        std::memcpy(h_swa, packed_swa_bt.data(), packed_swa_bt.size() * sizeof(int32_t));
        hipError_t err = hipMemcpyAsync(
            batch_swa_bt_dev_, h_swa, packed_swa_bt.size() * sizeof(int32_t),
            hipMemcpyHostToDevice, stream.native_handle());
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "KvPoolBuffers::upload_batch_tables_async(swa_bt)", stream.device_id());
        }
    }
    return core::Status::Ok();
#else
    (void)stream;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "KvPoolBuffers batch upload requires HIP");
#endif
}

} // namespace valinor::engine::kv
