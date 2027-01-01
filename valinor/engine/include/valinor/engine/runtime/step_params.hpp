#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#if !defined(__HIP_DEVICE_COMPILE__)
#include "valinor/core/result.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"

#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif
#endif

namespace valinor::engine::runtime {

inline constexpr uint32_t kMaxParallelSlots = 32u;

// ---------------------------------------------------------------------------
// CoherentMailbox — Cacheline-aligned GPU->Host lock-free completion mailbox
// ---------------------------------------------------------------------------
struct alignas(64) CoherentMailbox {
    static constexpr uint32_t kMaxAcceptedTokens = 16;

    uint64_t completed_seq   = 0;  // Written last by GPU with system-scope release store
    uint32_t accepted_count  = 0;
    int32_t  next_anchor_id  = -1;
    uint32_t flags           = 0;
    uint32_t reserved0       = 0;
    uint64_t reserved1       = 0;
    int32_t  accepted_tokens[kMaxAcceptedTokens] = {};
    int32_t  accepted_slots[kMaxAcceptedTokens]  = {};
};

static_assert(std::is_trivially_copyable_v<CoherentMailbox>,
              "CoherentMailbox must be trivially copyable POD");
static_assert(std::is_standard_layout_v<CoherentMailbox>,
              "CoherentMailbox must have standard layout");
static_assert(alignof(CoherentMailbox) == 64,
              "CoherentMailbox must be 64B cacheline-aligned");
static_assert(sizeof(CoherentMailbox) % 64 == 0,
              "CoherentMailbox size must be a multiple of 64 bytes");

// ---------------------------------------------------------------------------
// StepParams — Static-address 64B-aligned POD metadata updated per step
// ---------------------------------------------------------------------------
struct alignas(64) StepParams {
    uint64_t          step_seq           = 0;
    uint32_t          pos                = 0;
    uint32_t          n_kv               = 0;
    uint32_t          n_tokens           = 0;
    uint32_t          n_slots            = 1;
    uint32_t          seq_id             = 0;
    uint32_t          max_blocks_per_seq = 0;
    uint32_t          swa_window         = 0;
    uint32_t          capture_taps       = 0;
    uint32_t          loop_count         = 1;
    uint32_t          loop_iter          = 0;
    float             temperature        = 0.0f;
    float             top_p              = 1.0f;
    float             min_p              = 0.0f;
    int32_t           top_k              = 0;
    uint64_t          rng_seed           = 0;
    uint64_t          rng_counter        = 0;
    uint32_t          use_grammar_mask   = 0;
    uint32_t          draft_n_nodes      = 0;
    float             typical_p          = 1.0f;
    float             repeat_penalty     = 1.0f;
    float             presence_penalty   = 0.0f;
    float             frequency_penalty  = 0.0f;
    uint32_t          history_len        = 0;
    uint32_t          reserved_pad0      = 0;

    // Device pointers bound once or updated per step
    int32_t*          kv_block_table_dev = nullptr;
    int32_t*          kv_write_slots_dev = nullptr;
    int32_t*          kv_seq_lens_dev    = nullptr;
    int32_t*          active_tokens_dev  = nullptr;
    int32_t*          tree_parent_dev    = nullptr;
    uint32_t*         tree_mask_dev      = nullptr;
    uint32_t*         grammar_mask_dev   = nullptr;
    int32_t*          history_tokens_dev = nullptr;
    CoherentMailbox*  mailbox_dev        = nullptr;
};

static_assert(std::is_trivially_copyable_v<StepParams>,
              "StepParams must be trivially copyable POD");
static_assert(std::is_standard_layout_v<StepParams>,
              "StepParams must have standard layout");
static_assert(alignof(StepParams) == 64,
              "StepParams must be 64B aligned");
static_assert(sizeof(StepParams) % 64 == 0,
              "StepParams size must be a multiple of 64 bytes");
static_assert(sizeof(void*) == 8,
              "Valinor Native requires 64-bit host/device pointer parity");

// ---------------------------------------------------------------------------
// BatchDecodeMailbox — Lock-free GPU->Host completion mailbox for B=1..32 decode
// ---------------------------------------------------------------------------
struct alignas(64) BatchDecodeMailbox {
    uint64_t completed_seq = 0; // Written last by GPU with system-scope release store
    uint32_t batch_size    = 0;
    uint32_t flags         = 0;
    uint64_t reserved0[6]  = {};
    int32_t  sampled_tokens[kMaxParallelSlots] = {};
};

static_assert(std::is_trivially_copyable_v<BatchDecodeMailbox>,
              "BatchDecodeMailbox must be trivially copyable POD");
static_assert(std::is_standard_layout_v<BatchDecodeMailbox>,
              "BatchDecodeMailbox must have standard layout");
static_assert(alignof(BatchDecodeMailbox) == 64,
              "BatchDecodeMailbox must be 64B cacheline-aligned");
static_assert(sizeof(BatchDecodeMailbox) % 64 == 0,
              "BatchDecodeMailbox size must be a multiple of 64 bytes");

// ---------------------------------------------------------------------------
// BatchSlotSampleMeta — Per-slot sampling metadata for GPU batched sampler
// ---------------------------------------------------------------------------
struct alignas(64) BatchSlotSampleMeta {
    float    temperature        = 0.0f;
    float    top_p              = 1.0f;
    float    min_p              = 0.0f;
    int32_t  top_k              = 0;
    float    repeat_penalty     = 1.0f;
    float    frequency_penalty  = 0.0f;
    float    presence_penalty   = 0.0f;
    uint32_t history_offset     = 0u;
    uint32_t history_len        = 0u;
    uint32_t use_grammar_mask   = 0u;
    uint32_t grammar_offset_u32 = 0u;
    float    typical_p          = 1.0f;
    uint64_t rng_seed           = 0u;
    uint64_t rng_counter        = 0u;
};

static_assert(std::is_trivially_copyable_v<BatchSlotSampleMeta>,
              "BatchSlotSampleMeta must be trivially copyable POD");
static_assert(std::is_standard_layout_v<BatchSlotSampleMeta>,
              "BatchSlotSampleMeta must have standard layout");
static_assert(alignof(BatchSlotSampleMeta) == 64,
              "BatchSlotSampleMeta must be 64B aligned");
static_assert(sizeof(BatchSlotSampleMeta) == 64,
              "BatchSlotSampleMeta must be exactly 64 bytes");

// ---------------------------------------------------------------------------
// BatchStepParams — Static-address 64B-aligned POD metadata for B=1..32 decode
// ---------------------------------------------------------------------------
struct alignas(64) BatchStepParams {
    uint64_t step_seq           = 0;
    uint32_t batch_size         = 0;
    uint32_t max_blocks_per_seq = 0;
    uint32_t swa_ring_blocks    = 0;
    uint32_t swa_window         = 0;
    uint32_t full_bt_stride     = 0;
    uint32_t swa_bt_stride      = 0;
    uint32_t max_seq_len        = 0;
    uint32_t num_splits_full    = 1;
    uint32_t num_splits_swa     = 1;
    uint32_t reserved0          = 0;
    uint32_t reserved1[4]       = {};

    uint32_t positions[kMaxParallelSlots]        = {};
    uint32_t seq_lens[kMaxParallelSlots]         = {};
    int32_t  full_write_pages[kMaxParallelSlots] = {};
    int32_t  swa_write_pages[kMaxParallelSlots]  = {};
    uint32_t kv_write_offsets[kMaxParallelSlots] = {};
    uint32_t full_bt_offsets[kMaxParallelSlots]  = {};
    uint32_t swa_bt_offsets[kMaxParallelSlots]   = {};

    int32_t*             full_block_tables_dev = nullptr;
    int32_t*             swa_block_tables_dev  = nullptr;
    int32_t*             active_tokens_dev     = nullptr;
    BatchSlotSampleMeta* sample_meta_dev       = nullptr;
    int32_t*             history_tokens_dev    = nullptr;
    uint32_t*            grammar_masks_dev     = nullptr;
    BatchDecodeMailbox*  mailbox_dev           = nullptr;
    uint64_t             reserved_ptr          = 0;
};

static_assert(std::is_trivially_copyable_v<BatchStepParams>,
              "BatchStepParams must be trivially copyable POD");
static_assert(std::is_standard_layout_v<BatchStepParams>,
              "BatchStepParams must have standard layout");
static_assert(alignof(BatchStepParams) == 64,
              "BatchStepParams must be 64B aligned");
static_assert(sizeof(BatchStepParams) % 64 == 0,
              "BatchStepParams size must be a multiple of 64 bytes");

#if defined(__HIPCC__)

__device__ inline void mailbox_publish_device(
    CoherentMailbox* mailbox,
    uint64_t seq,
    uint32_t accepted_count,
    int32_t next_anchor_id,
    uint32_t flags) {
    mailbox->accepted_count = accepted_count;
    mailbox->next_anchor_id = next_anchor_id;
    mailbox->flags          = flags;
#if defined(__HIP_DEVICE_COMPILE__)
    __hip_atomic_store(
        &mailbox->completed_seq,
        seq,
        __ATOMIC_RELEASE,
        __HIP_MEMORY_SCOPE_SYSTEM);
#else
    mailbox->completed_seq = seq;
#endif
}

__device__ inline void batch_mailbox_publish_device(
    BatchDecodeMailbox* mailbox,
    uint64_t seq,
    uint32_t batch_size,
    uint32_t flags) {
    mailbox->batch_size = batch_size;
    mailbox->flags      = flags;
#if defined(__HIP_DEVICE_COMPILE__)
    __hip_atomic_store(
        &mailbox->completed_seq,
        seq,
        __ATOMIC_RELEASE,
        __HIP_MEMORY_SCOPE_SYSTEM);
#else
    mailbox->completed_seq = seq;
#endif
}

#endif // defined(__HIPCC__)

#if !defined(__HIP_DEVICE_COMPILE__)

inline void cpu_relax_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

[[nodiscard]] inline uint64_t mailbox_load_seq_acquire(CoherentMailbox* mailbox) noexcept {
    if (mailbox == nullptr) {
        return 0;
    }
    return std::atomic_ref<uint64_t>(mailbox->completed_seq).load(std::memory_order_acquire);
}

inline void mailbox_store_seq_release(CoherentMailbox* mailbox, uint64_t seq) noexcept {
    if (mailbox == nullptr) {
        return;
    }
    std::atomic_ref<uint64_t>(mailbox->completed_seq).store(seq, std::memory_order_release);
}

// Host lock-free coherent polling (ZERO hipStreamSynchronize in decode hot loop)
[[nodiscard]] inline core::Status mailbox_wait_for_seq(
    CoherentMailbox* mailbox,
    uint64_t target_seq,
    std::chrono::milliseconds timeout = std::chrono::milliseconds(5000)) noexcept {
    if (mailbox == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "CoherentMailbox pointer is null");
    }

    constexpr uint32_t kFastSpinIters = 1024;
    for (uint32_t i = 0; i < kFastSpinIters; ++i) {
        if (mailbox_load_seq_acquire(mailbox) >= target_seq) {
            return core::Status::Ok();
        }
        cpu_relax_pause();
    }

    const auto deadline = std::chrono::steady_clock::now() + timeout;
    uint32_t spins = 0;
    while (mailbox_load_seq_acquire(mailbox) < target_seq) {
        if ((++spins & 63u) == 0u) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return core::Status::Error(
                    core::ErrorCode::InternalError,
                    "CoherentMailbox wait_for_seq timed out");
            }
        }
        std::this_thread::yield();
    }
    return core::Status::Ok();
}

[[nodiscard]] inline uint64_t batch_mailbox_load_seq_acquire(BatchDecodeMailbox* mailbox) noexcept {
    if (mailbox == nullptr) {
        return 0;
    }
    return std::atomic_ref<uint64_t>(mailbox->completed_seq).load(std::memory_order_acquire);
}

inline void batch_mailbox_store_seq_release(BatchDecodeMailbox* mailbox, uint64_t seq) noexcept {
    if (mailbox == nullptr) {
        return;
    }
    std::atomic_ref<uint64_t>(mailbox->completed_seq).store(seq, std::memory_order_release);
}

[[nodiscard]] inline core::Status batch_mailbox_wait_for_seq(
    BatchDecodeMailbox* mailbox,
    uint64_t target_seq,
    std::chrono::milliseconds timeout = std::chrono::milliseconds(5000)) noexcept {
    if (mailbox == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "BatchDecodeMailbox pointer is null");
    }

    constexpr uint32_t kFastSpinIters = 1024;
    for (uint32_t i = 0; i < kFastSpinIters; ++i) {
        if (batch_mailbox_load_seq_acquire(mailbox) >= target_seq) {
            return core::Status::Ok();
        }
        cpu_relax_pause();
    }

    const auto deadline = std::chrono::steady_clock::now() + timeout;
    uint32_t spins = 0;
    while (batch_mailbox_load_seq_acquire(mailbox) < target_seq) {
        if ((++spins & 63u) == 0u) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return core::Status::Error(
                    core::ErrorCode::InternalError,
                    "BatchDecodeMailbox wait_for_seq timed out");
            }
        }
        std::this_thread::yield();
    }
    return core::Status::Ok();
}

// ---------------------------------------------------------------------------
// RAII CoherentMailboxBuffer (mapped coherent HipPinnedBuffer)
// ---------------------------------------------------------------------------
class CoherentMailboxBuffer {
public:
    CoherentMailboxBuffer() noexcept = default;

    [[nodiscard]] static core::Result<CoherentMailboxBuffer> create();

    [[nodiscard]] bool             valid() const noexcept { return buf_.valid(); }
    [[nodiscard]] CoherentMailbox* host_ptr() const noexcept { return buf_.host_as<CoherentMailbox>(); }
    [[nodiscard]] CoherentMailbox* device_ptr() const noexcept { return buf_.device_as<CoherentMailbox>(); }
    [[nodiscard]] uint64_t         completed_seq() const noexcept { return mailbox_load_seq_acquire(host_ptr()); }
    void                           reset_seq(uint64_t seq = 0) noexcept { mailbox_store_seq_release(host_ptr(), seq); }

    [[nodiscard]] core::Status wait_for_seq(
        uint64_t target_seq,
        std::chrono::milliseconds timeout = std::chrono::milliseconds(5000),
        const HipStream* flush_stream = nullptr) const noexcept;

private:
    HipPinnedBuffer buf_;
};

// ---------------------------------------------------------------------------
// RAII StepParamsBuffer (coherent pinned staging + static device address)
// ---------------------------------------------------------------------------
class StepParamsBuffer {
public:
    StepParamsBuffer() noexcept = default;

    [[nodiscard]] static core::Result<StepParamsBuffer> create(
        int device_id = -1,
        bool allocate_static_device_copy = true);

    [[nodiscard]] core::Status upload_async(const HipStream& stream);

    [[nodiscard]] bool        valid() const noexcept { return pinned_.valid(); }
    [[nodiscard]] StepParams* host_ptr() const noexcept { return pinned_.host_as<StepParams>(); }
    [[nodiscard]] StepParams* mapped_device_ptr() const noexcept { return pinned_.device_as<StepParams>(); }
    [[nodiscard]] StepParams* device_ptr() const noexcept {
        return device_.valid() ? device_.as<StepParams>() : pinned_.device_as<StepParams>();
    }

private:
    HipPinnedBuffer pinned_;
    HipDeviceBuffer device_;
};

// ---------------------------------------------------------------------------
// RAII BatchDecodeMailboxBuffer & BatchStepParamsBuffer
// ---------------------------------------------------------------------------
class BatchDecodeMailboxBuffer {
public:
    BatchDecodeMailboxBuffer() noexcept = default;

    [[nodiscard]] static core::Result<BatchDecodeMailboxBuffer> create();

    [[nodiscard]] bool                valid() const noexcept { return buf_.valid(); }
    [[nodiscard]] BatchDecodeMailbox* host_ptr() const noexcept { return buf_.host_as<BatchDecodeMailbox>(); }
    [[nodiscard]] BatchDecodeMailbox* device_ptr() const noexcept { return buf_.device_as<BatchDecodeMailbox>(); }
    [[nodiscard]] uint64_t            completed_seq() const noexcept { return batch_mailbox_load_seq_acquire(host_ptr()); }
    void                              reset_seq(uint64_t seq = 0) noexcept { batch_mailbox_store_seq_release(host_ptr(), seq); }

    [[nodiscard]] core::Status wait_for_seq(
        uint64_t target_seq,
        std::chrono::milliseconds timeout = std::chrono::milliseconds(5000),
        const HipStream* flush_stream = nullptr) const noexcept;

private:
    HipPinnedBuffer buf_;
};

class BatchStepParamsBuffer {
public:
    BatchStepParamsBuffer() noexcept = default;

    [[nodiscard]] static core::Result<BatchStepParamsBuffer> create(
        int device_id = -1,
        bool allocate_static_device_copy = true);

    [[nodiscard]] core::Status upload_async(const HipStream& stream);

    [[nodiscard]] bool             valid() const noexcept { return pinned_.valid(); }
    [[nodiscard]] BatchStepParams* host_ptr() const noexcept { return pinned_.host_as<BatchStepParams>(); }
    [[nodiscard]] BatchStepParams* mapped_device_ptr() const noexcept { return pinned_.device_as<BatchStepParams>(); }
    [[nodiscard]] BatchStepParams* device_ptr() const noexcept {
        return device_.valid() ? device_.as<BatchStepParams>() : pinned_.device_as<BatchStepParams>();
    }

private:
    HipPinnedBuffer pinned_;
    HipDeviceBuffer device_;
};

#endif // !defined(__HIP_DEVICE_COMPILE__)

} // namespace valinor::engine::runtime
