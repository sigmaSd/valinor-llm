#include "valinor/engine/kernels/reference_cpu.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <vector>

namespace valinor::engine::kernels {

namespace {

inline bool vtopk_better(float val_a, int32_t id_a, float val_b, int32_t id_b) noexcept {
    if (val_a != val_b) {
        return val_a > val_b;
    }
    return id_a < id_b;
}

inline uint32_t resolve_phys_block(
    std::span<const int32_t> block_table,
    uint32_t logical_blk,
    uint32_t swa_ring_blocks) noexcept {
    const uint32_t idx = (swa_ring_blocks > 0u) ? (logical_blk % swa_ring_blocks) : logical_blk;
    return static_cast<uint32_t>(block_table[idx]);
}

inline float safe_sigmoid_f32(float x) noexcept {
    if (x < -88.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        return 1.0f;
    }
    return 1.0f / (1.0f + std::exp(-x));
}

} // namespace

void cpu_reference_m_turn(
    std::span<float> residual_f32,
    std::span<const float> delta_f32,
    std::span<const float> post_norm_w_f32,
    std::span<uint16_t> tap_out_f16,
    std::span<float> tap_out_f32,
    std::span<const float> pre_norm_w_f32,
    std::span<uint16_t> norm_out_f16,
    uint32_t T,
    uint32_t H,
    float rms_eps,
    bool capture_taps) {
    if (T == 0u || H == 0u) {
        return;
    }
    const bool has_delta     = !delta_f32.empty();
    const bool has_post_norm = !post_norm_w_f32.empty();
    const bool has_pre_norm  = !pre_norm_w_f32.empty();
    const bool emit_tap_f16  = capture_taps && !tap_out_f16.empty();
    const bool emit_tap_f32  = capture_taps && !tap_out_f32.empty();
    const bool emit_norm_f16 = !norm_out_f16.empty();

    for (uint32_t t = 0; t < T; ++t) {
        const size_t row_off = static_cast<size_t>(t) * H;
        double inv_rms_post = 1.0;
        if (has_delta && has_post_norm) {
            double ss = 0.0;
            for (uint32_t h = 0; h < H; ++h) {
                const double d = static_cast<double>(delta_f32[row_off + h]);
                ss += d * d;
            }
            inv_rms_post = 1.0 / std::sqrt(ss / static_cast<double>(H) + static_cast<double>(rms_eps));
        }

        double ss_pre = 0.0;
        for (uint32_t h = 0; h < H; ++h) {
            float r = residual_f32[row_off + h];
            if (has_delta) {
                float d = delta_f32[row_off + h];
                if (has_post_norm) {
                    d = static_cast<float>(static_cast<double>(d) * inv_rms_post * static_cast<double>(post_norm_w_f32[h]));
                }
                r += d;
                residual_f32[row_off + h] = r;
            }
            if (emit_tap_f16) {
                tap_out_f16[row_off + h] = f32_to_f16(r);
            }
            if (emit_tap_f32) {
                tap_out_f32[row_off + h] = r;
            }
            if (emit_norm_f16 && has_pre_norm) {
                const double rd = static_cast<double>(r);
                ss_pre += rd * rd;
            }
        }

        if (emit_norm_f16) {
            const double inv_rms_pre =
                has_pre_norm ? (1.0 / std::sqrt(ss_pre / static_cast<double>(H) + static_cast<double>(rms_eps))) : 1.0;
            for (uint32_t h = 0; h < H; ++h) {
                const double r = static_cast<double>(residual_f32[row_off + h]);
                const float  v = has_pre_norm
                                     ? static_cast<float>(r * inv_rms_pre * static_cast<double>(pre_norm_w_f32[h]))
                                     : static_cast<float>(r);
                norm_out_f16[row_off + h] = f32_to_f16(v);
            }
        }
    }
}

void cpu_reference_logit_scale_softcap(
    std::span<float> logits_f32,
    float logit_scale,
    float softcap) {
    for (float& x : logits_f32) {
        x *= logit_scale;
        if (softcap > 0.0f) {
            x = softcap * std::tanh(x / softcap);
        }
    }
}

core::Status cpu_reference_qkv_prep(
    std::span<const uint16_t> q_in_f16,
    std::span<const uint16_t> k_in_f16,
    std::span<const uint16_t> v_in_f16,
    std::span<uint16_t> q_out_f16,
    std::span<uint8_t> k_pool,
    std::span<uint8_t> v_pool,
    std::span<const float> q_norm_w_f32,
    std::span<const float> k_norm_w_f32,
    std::span<const int32_t> block_table,
    std::span<const int32_t> write_slots,
    std::span<const int32_t> positions,
    uint32_t T,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t pos_base,
    uint32_t swa_ring_blocks,
    float rms_eps,
    float freq_base,
    float freq_scale,
    RopeMode rope_mode,
    KvDtype k_dtype,
    KvDtype v_dtype) {
    if (T == 0u) {
        return core::Status::Ok();
    }
    if (n_head_q == 0u || n_head_kv == 0u || head_dim == 0u || (head_dim % kKvSubBlock) != 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "cpu_reference_qkv_prep: invalid dimensions");
    }
    const uint32_t rdim = (rope_dim == 0u) ? head_dim : rope_dim;
    if (rdim > head_dim || (rdim & 1u) != 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "cpu_reference_qkv_prep: invalid rope_dim");
    }

    const double log_base = std::log(static_cast<double>(freq_base));
    std::vector<float> buf(head_dim, 0.0f);

    auto apply_norm_and_rope = [&](std::span<const float> norm_w, int32_t rope_pos) {
        if (!norm_w.empty()) {
            double ss = 0.0;
            for (uint32_t d = 0; d < head_dim; ++d) {
                const double x = static_cast<double>(buf[d]);
                ss += x * x;
            }
            const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(head_dim) + static_cast<double>(rms_eps));
            for (uint32_t d = 0; d < head_dim; ++d) {
                buf[d] = static_cast<float>(static_cast<double>(buf[d]) * inv_rms * static_cast<double>(norm_w[d]));
            }
        }
        if (rope_mode != RopeMode::None) {
            const uint32_t half_r = rdim / 2u;
            for (uint32_t i = 0; i < half_r; ++i) {
                const double inv_freq = std::exp(-2.0 * static_cast<double>(i) / static_cast<double>(rdim) * log_base);
                const double theta    = static_cast<double>(rope_pos) * static_cast<double>(freq_scale) * inv_freq;
                const double c        = std::cos(theta);
                const double s        = std::sin(theta);
                const uint32_t idx0   = (rope_mode == RopeMode::NeoX) ? i : (2u * i);
                const uint32_t idx1   = (rope_mode == RopeMode::NeoX) ? (i + half_r) : (2u * i + 1u);
                const double x0       = static_cast<double>(buf[idx0]);
                const double x1       = static_cast<double>(buf[idx1]);
                buf[idx0] = static_cast<float>(x0 * c - x1 * s);
                buf[idx1] = static_cast<float>(x0 * s + x1 * c);
            }
        }
    };

    for (uint32_t t = 0; t < T; ++t) {
        const int32_t slot = !write_slots.empty() ? write_slots[t] : static_cast<int32_t>(pos_base + t);
        const int32_t rpos = !positions.empty()
                                 ? positions[t]
                                 : ((slot >= 0) ? slot : static_cast<int32_t>(pos_base + t));

        // Process Q heads
        for (uint32_t h = 0; h < n_head_q; ++h) {
            const size_t base = (static_cast<size_t>(t) * n_head_q + h) * head_dim;
            for (uint32_t d = 0; d < head_dim; ++d) {
                buf[d] = f16_to_f32(q_in_f16[base + d]);
            }
            apply_norm_and_rope(q_norm_w_f32, rpos);
            for (uint32_t d = 0; d < head_dim; ++d) {
                q_out_f16[base + d] = f32_to_f16(buf[d]);
            }
        }

        if (slot < 0) {
            continue;
        }
        const uint32_t u_slot      = static_cast<uint32_t>(slot);
        const uint32_t logical_blk = u_slot / kKvBlockSize;
        const uint32_t tok_in_blk  = u_slot % kKvBlockSize;
        const uint32_t phys_blk    = resolve_phys_block(block_table, logical_blk, swa_ring_blocks);

        // Process K & V heads
        for (uint32_t h = 0; h < n_head_kv; ++h) {
            const size_t base = (static_cast<size_t>(t) * n_head_kv + h) * head_dim;
            for (uint32_t d = 0; d < head_dim; ++d) {
                buf[d] = f16_to_f32(k_in_f16[base + d]);
            }
            apply_norm_and_rope(k_norm_w_f32, rpos);
            if (auto st = kv_quantize_vec_cpu(k_dtype, n_head_kv, head_dim, phys_blk, h, tok_in_blk, buf, k_pool);
                !st.ok()) {
                return st;
            }

            for (uint32_t d = 0; d < head_dim; ++d) {
                buf[d] = f16_to_f32(v_in_f16[base + d]);
            }
            if (auto st = kv_quantize_vec_cpu(v_dtype, n_head_kv, head_dim, phys_blk, h, tok_in_blk, buf, v_pool);
                !st.ok()) {
                return st;
            }
        }
    }
    return core::Status::Ok();
}

core::Status cpu_reference_paged_attention(
    std::span<const uint16_t> q_f16,
    std::span<const uint8_t> k_pool,
    std::span<const uint8_t> v_pool,
    std::span<const uint16_t> gate_f16_opt,
    std::span<const int32_t> block_table,
    std::span<const uint32_t> tree_mask,
    uint32_t T,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t n_kv,
    uint32_t q_pos_base,
    uint32_t swa_window,
    uint32_t swa_ring_blocks,
    float scale,
    bool causal,
    KvDtype k_dtype,
    KvDtype v_dtype,
    std::span<float> out_f32) {
    if (T == 0u) {
        return core::Status::Ok();
    }
    if (n_head_q == 0u || n_head_kv == 0u || (n_head_q % n_head_kv) != 0u || head_dim == 0u ||
        (head_dim % kKvSubBlock) != 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "cpu_reference_paged_attention: invalid shape");
    }
    const double eff_scale   = (scale > 0.0f) ? static_cast<double>(scale) : (1.0 / std::sqrt(static_cast<double>(head_dim)));
    const uint32_t gqa_ratio = n_head_q / n_head_kv;
    const bool has_tree      = !tree_mask.empty();
    const bool has_gate      = !gate_f16_opt.empty();
    const uint32_t n_prefix  = (has_tree && n_kv >= T) ? (n_kv - T) : 0u;

    std::vector<float> k_vec(head_dim, 0.0f);
    std::vector<float> v_vec(head_dim, 0.0f);
    std::vector<double> scores(n_kv, -std::numeric_limits<double>::infinity());
    std::vector<double> acc(head_dim, 0.0);

    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t tm      = has_tree ? tree_mask[t] : 0u;
        const uint32_t q_depth = (has_tree && tm != 0u) ? (static_cast<uint32_t>(std::popcount(tm)) - 1u) : t;
        const uint32_t q_pos   = q_pos_base + q_depth;
        for (uint32_t h_q = 0; h_q < n_head_q; ++h_q) {
            const uint32_t h_kv  = h_q / gqa_ratio;
            const size_t   q_off = (static_cast<size_t>(t) * n_head_q + h_q) * head_dim;

            double max_s = -std::numeric_limits<double>::infinity();
            for (uint32_t kv = 0; kv < n_kv; ++kv) {
                bool allowed = true;
                if (swa_window > 0u && (kv + swa_window <= q_pos)) {
                    allowed = false;
                }
                if (allowed) {
                    if (has_tree) {
                        if (kv >= n_prefix) {
                            const uint32_t tree_idx = kv - n_prefix;
                            allowed = (tree_idx < 32u) && (((tree_mask[t] >> tree_idx) & 1u) != 0u);
                        }
                    } else if (causal && kv > q_pos) {
                        allowed = false;
                    }
                }
                if (!allowed) {
                    scores[kv] = -std::numeric_limits<double>::infinity();
                    continue;
                }

                const uint32_t phys_blk = resolve_phys_block(block_table, kv / kKvBlockSize, swa_ring_blocks);
                const uint32_t tok_in   = kv % kKvBlockSize;
                if (auto st = kv_dequantize_vec_cpu(k_dtype, n_head_kv, head_dim, phys_blk, h_kv, tok_in, k_pool, k_vec);
                    !st.ok()) {
                    return st;
                }
                double dot = 0.0;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(f16_to_f32(q_f16[q_off + d])) * static_cast<double>(k_vec[d]);
                }
                const double s = dot * eff_scale;
                scores[kv] = s;
                if (s > max_s) {
                    max_s = s;
                }
            }

            std::fill(acc.begin(), acc.end(), 0.0);
            double sum_w = 0.0;
            if (std::isfinite(max_s)) {
                for (uint32_t kv = 0; kv < n_kv; ++kv) {
                    if (!std::isfinite(scores[kv])) {
                        continue;
                    }
                    const double w = std::exp(scores[kv] - max_s);
                    sum_w += w;
                    const uint32_t phys_blk = resolve_phys_block(block_table, kv / kKvBlockSize, swa_ring_blocks);
                    const uint32_t tok_in   = kv % kKvBlockSize;
                    if (auto st = kv_dequantize_vec_cpu(v_dtype, n_head_kv, head_dim, phys_blk, h_kv, tok_in, v_pool, v_vec);
                        !st.ok()) {
                        return st;
                    }
                    for (uint32_t d = 0; d < head_dim; ++d) {
                        acc[d] += w * static_cast<double>(v_vec[d]);
                    }
                }
            }

            const double inv_l = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
            for (uint32_t d = 0; d < head_dim; ++d) {
                float o = static_cast<float>(acc[d] * inv_l);
                if (has_gate) {
                    o *= safe_sigmoid_f32(f16_to_f32(gate_f16_opt[q_off + d]));
                }
                out_f32[q_off + d] = o;
            }
        }
    }
    return core::Status::Ok();
}

core::Status cpu_reference_kv_compact_tail(
    std::span<uint8_t> k_pool,
    std::span<uint8_t> v_pool,
    std::span<const int32_t> block_table,
    std::span<const int32_t> accepted_slots,
    uint32_t base_slot,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t swa_ring_blocks,
    KvDtype k_dtype,
    KvDtype v_dtype) {
    if (accepted_slots.empty() || kv_compact_tail_is_noop(accepted_slots)) {
        return core::Status::Ok();
    }
    for (uint32_t i = 0; i < static_cast<uint32_t>(accepted_slots.size()); ++i) {
        const uint32_t src_slot = base_slot + static_cast<uint32_t>(accepted_slots[i]);
        const uint32_t dst_slot = base_slot + i;
        if (src_slot == dst_slot) {
            continue;
        }
        const uint32_t src_blk = resolve_phys_block(block_table, src_slot / kKvBlockSize, swa_ring_blocks);
        const uint32_t dst_blk = resolve_phys_block(block_table, dst_slot / kKvBlockSize, swa_ring_blocks);
        const uint32_t src_tok = src_slot % kKvBlockSize;
        const uint32_t dst_tok = dst_slot % kKvBlockSize;
        for (uint32_t h = 0; h < n_head_kv; ++h) {
            if (auto st = kv_copy_slot_cpu(k_dtype, n_head_kv, head_dim, src_blk, src_tok, dst_blk, dst_tok, h, k_pool);
                !st.ok()) {
                return st;
            }
            if (auto st = kv_copy_slot_cpu(v_dtype, n_head_kv, head_dim, src_blk, src_tok, dst_blk, dst_tok, h, v_pool);
                !st.ok()) {
                return st;
            }
        }
    }
    return core::Status::Ok();
}

void cpu_reference_tp_add_peer(
    std::span<const float* const> partials_f32,
    std::span<const uint16_t* const> partials_f16,
    std::span<const float> post_norm_w_f32,
    std::span<float> residual_f32,
    std::span<float> out_f32,
    std::span<uint16_t> out_f16,
    uint32_t T,
    uint32_t H,
    float rms_eps) {
    const bool use_f16       = !partials_f16.empty();
    const size_t world_size  = use_f16 ? partials_f16.size() : partials_f32.size();
    const bool has_post_norm = !post_norm_w_f32.empty();
    const bool has_res       = !residual_f32.empty();
    if (T == 0u || H == 0u || world_size == 0u) {
        return;
    }

    std::vector<float> row_sum(H, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        const size_t row_off = static_cast<size_t>(t) * H;
        double ss = 0.0;
        for (uint32_t h = 0; h < H; ++h) {
            float acc = 0.0f;
            for (size_t r = 0; r < world_size; ++r) {
                acc += use_f16 ? f16_to_f32(partials_f16[r][row_off + h]) : partials_f32[r][row_off + h];
            }
            row_sum[h] = acc;
            if (has_post_norm) {
                ss += static_cast<double>(acc) * static_cast<double>(acc);
            }
        }
        const double inv_rms =
            has_post_norm ? (1.0 / std::sqrt(ss / static_cast<double>(H) + static_cast<double>(rms_eps))) : 1.0;

        for (uint32_t h = 0; h < H; ++h) {
            float v = has_post_norm
                          ? static_cast<float>(static_cast<double>(row_sum[h]) * inv_rms * static_cast<double>(post_norm_w_f32[h]))
                          : row_sum[h];
            if (has_res) {
                v = residual_f32[row_off + h] + v;
                residual_f32[row_off + h] = v;
            }
            if (!out_f32.empty()) {
                out_f32[row_off + h] = v;
            }
            if (!out_f16.empty()) {
                out_f16[row_off + h] = f32_to_f16(v);
            }
        }
    }
}

void cpu_reference_apply_grammar_bitmask(
    std::span<float> logits_f32,
    std::span<const uint32_t> bitmask,
    uint32_t T,
    uint32_t vocab_local,
    uint32_t vocab_offset,
    uint32_t vocab_total,
    uint32_t bitmask_stride_words) {
    if (T == 0u || vocab_local == 0u || bitmask.empty()) {
        return;
    }
    const uint32_t eff_total = (vocab_total > 0u) ? vocab_total : (vocab_offset + vocab_local);
    const uint32_t full_words = eff_total / 32u;
    const uint32_t rem_bits   = eff_total % 32u;

    for (uint32_t t = 0; t < T; ++t) {
        const size_t mask_off = (bitmask_stride_words > 0u) ? (static_cast<size_t>(t) * bitmask_stride_words) : 0u;
        uint32_t any_allowed = 0u;
        for (uint32_t w = 0; w < full_words; ++w) {
            any_allowed |= bitmask[mask_off + w];
        }
        if (rem_bits > 0u) {
            const uint32_t tail_mask = (1u << rem_bits) - 1u;
            any_allowed |= (bitmask[mask_off + full_words] & tail_mask);
        }
        if (any_allowed == 0u) {
            continue; // Degenerate all-zero mask: preserve logits safely without NaN
        }
        const size_t row_off = static_cast<size_t>(t) * vocab_local;
        for (uint32_t v = 0; v < vocab_local; ++v) {
            const uint32_t gtok = vocab_offset + v;
            const uint32_t word = bitmask[mask_off + (gtok >> 5u)];
            if (((word >> (gtok & 31u)) & 1u) == 0u) {
                logits_f32[row_off + v] = -std::numeric_limits<float>::infinity();
            }
        }
    }
}

VTopKRow cpu_reference_vtopk_local_row(
    std::span<const float> logits_row,
    uint32_t vocab_offset,
    uint32_t k) {
    VTopKRow out{};
    const uint32_t eff_k = std::min<uint32_t>(std::max<uint32_t>(1u, k), kVTopKMaxK);
    out.k = std::min<uint32_t>(eff_k, static_cast<uint32_t>(logits_row.size()));
    for (uint32_t i = 0; i < kVTopKMaxK; ++i) {
        out.ids[i]    = -1;
        out.logits[i] = -std::numeric_limits<float>::infinity();
    }
    if (logits_row.empty()) {
        return out;
    }

    double max_l = -std::numeric_limits<double>::infinity();
    struct Entry {
        float   val;
        int32_t id;
    };
    std::vector<Entry> all;
    all.reserve(logits_row.size());
    for (size_t i = 0; i < logits_row.size(); ++i) {
        const float v = std::isnan(logits_row[i]) ? -std::numeric_limits<float>::infinity() : logits_row[i];
        if (static_cast<double>(v) > max_l) {
            max_l = static_cast<double>(v);
        }
        all.push_back({v, static_cast<int32_t>(vocab_offset + i)});
    }

    double sum_e = 0.0;
    if (std::isfinite(max_l)) {
        for (const auto& e : all) {
            if (std::isfinite(e.val)) {
                sum_e += std::exp(static_cast<double>(e.val) - max_l);
            }
        }
    }

    std::partial_sort(
        all.begin(),
        all.begin() + out.k,
        all.end(),
        [](const Entry& a, const Entry& b) { return vtopk_better(a.val, a.id, b.val, b.id); });

    out.max_logit = static_cast<float>(max_l);
    out.sum_exp   = static_cast<float>(sum_e);
    out.lse       = (sum_e > 0.0 && std::isfinite(max_l))
                        ? static_cast<float>(max_l + std::log(sum_e))
                        : -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < out.k; ++i) {
        out.ids[i]    = all[i].id;
        out.logits[i] = all[i].val;
    }
    return out;
}

VTopKRow cpu_reference_vtopk_merge_ranks_row(
    std::span<const VTopKRow> rank_rows,
    uint32_t k) {
    VTopKRow out{};
    const uint32_t eff_k = std::min<uint32_t>(std::max<uint32_t>(1u, k), kVTopKMaxK);
    for (uint32_t i = 0; i < kVTopKMaxK; ++i) {
        out.ids[i]    = -1;
        out.logits[i] = -std::numeric_limits<float>::infinity();
    }
    if (rank_rows.empty()) {
        return out;
    }

    struct Entry {
        float   val;
        int32_t id;
    };
    std::vector<Entry> all;
    double m_acc = -std::numeric_limits<double>::infinity();
    double s_acc = 0.0;

    for (const auto& r : rank_rows) {
        const double mr = static_cast<double>(r.max_logit);
        const double sr = static_cast<double>(r.sum_exp);
        if (sr > 0.0 && std::isfinite(mr)) {
            if (!std::isfinite(m_acc) || s_acc == 0.0) {
                m_acc = mr;
                s_acc = sr;
            } else {
                const double m_new = std::max(m_acc, mr);
                s_acc = s_acc * std::exp(m_acc - m_new) + sr * std::exp(mr - m_new);
                m_acc = m_new;
            }
        }
        const uint32_t rk = std::min<uint32_t>(r.k, kVTopKMaxK);
        for (uint32_t i = 0; i < rk; ++i) {
            if (r.ids[i] >= 0) {
                all.push_back({r.logits[i], r.ids[i]});
            }
        }
    }

    const uint32_t keep = std::min<uint32_t>(eff_k, static_cast<uint32_t>(all.size()));
    std::partial_sort(
        all.begin(),
        all.begin() + keep,
        all.end(),
        [](const Entry& a, const Entry& b) { return vtopk_better(a.val, a.id, b.val, b.id); });

    out.k         = keep;
    out.max_logit = static_cast<float>(m_acc);
    out.sum_exp   = static_cast<float>(s_acc);
    out.lse       = (s_acc > 0.0 && std::isfinite(m_acc))
                        ? static_cast<float>(m_acc + std::log(s_acc))
                        : -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < keep; ++i) {
        out.ids[i]    = all[i].id;
        out.logits[i] = all[i].val;
    }
    return out;
}

runtime::CoherentMailbox cpu_reference_dfs_reject_sample(
    std::span<const VTopKRow> vtopk_rows,
    std::span<const int32_t> draft_tokens,
    std::span<const int32_t> tree_parent,
    std::span<const float> draft_probs,
    std::span<const int32_t> history_tokens,
    const CpuDfsSampleConfig& cfg) {
    runtime::CoherentMailbox mb{};
    if (vtopk_rows.empty()) {
        mb.completed_seq = cfg.step_seq;
        return mb;
    }

    const uint32_t n_nodes = std::min<uint32_t>(
        std::max<uint32_t>(1u, cfg.n_nodes),
        static_cast<uint32_t>(vtopk_rows.size()));
    const bool has_penalties =
        (cfg.repeat_last_n != 0) &&
        ((cfg.repeat_penalty != 1.0f) || (cfg.presence_penalty != 0.0f) || (cfg.frequency_penalty != 0.0f));
    const std::span<const int32_t> eff_history = [&]() -> std::span<const int32_t> {
        if (cfg.repeat_last_n == 0 || history_tokens.empty()) {
            return {};
        }
        if (cfg.repeat_last_n > 0 && static_cast<size_t>(cfg.repeat_last_n) < history_tokens.size()) {
            return history_tokens.subspan(history_tokens.size() - static_cast<size_t>(cfg.repeat_last_n));
        }
        return history_tokens;
    }();

    uint32_t cur            = 0u;
    uint32_t accepted_count = 0u;
    int32_t  next_anchor_id = -1;

    struct Cand {
        float   logit;
        int32_t id;
    };
    std::vector<Cand> cands;
    std::vector<float> probs;
    std::vector<float> p_res;

    while (accepted_count < runtime::CoherentMailbox::kMaxAcceptedTokens) {
        const VTopKRow& row = vtopk_rows[cur];
        const uint32_t  K   = std::min<uint32_t>(row.k, kVTopKMaxK);
        if (K == 0u) {
            break;
        }

        cands.resize(K);
        for (uint32_t i = 0; i < K; ++i) {
            float l = row.logits[i];
            const int32_t tok = row.ids[i];
            if (has_penalties && tok >= 0 && std::isfinite(l)) {
                uint32_t cnt = 0u;
                for (int32_t h : eff_history) {
                    if (h == tok) {
                        ++cnt;
                    }
                }
                for (uint32_t a = 0; a < accepted_count; ++a) {
                    if (mb.accepted_tokens[a] == tok) {
                        ++cnt;
                    }
                }
                if (cnt > 0u) {
                    if (cfg.repeat_penalty != 1.0f) {
                        l = (l > 0.0f) ? (l / cfg.repeat_penalty) : (l * cfg.repeat_penalty);
                    }
                    l -= cfg.presence_penalty + cfg.frequency_penalty * static_cast<float>(cnt);
                }
            }
            cands[i] = {l, tok};
        }

        if (has_penalties) {
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
                return vtopk_better(a.logit, a.id, b.logit, b.id);
            });
        }

        // Greedy path (temp <= 0)
        if (cfg.temperature <= 0.0f) {
            const int32_t target_tok = cands[0].id;
            mb.accepted_tokens[accepted_count] = target_tok;
            mb.accepted_slots[accepted_count]  = static_cast<int32_t>(cur);
            ++accepted_count;
            next_anchor_id = target_tok;

            uint32_t next_node = n_nodes;
            if (!tree_parent.empty() && !draft_tokens.empty()) {
                for (uint32_t c = cur + 1u; c < n_nodes; ++c) {
                    if (c < tree_parent.size() && c < draft_tokens.size() &&
                        tree_parent[c] == static_cast<int32_t>(cur) &&
                        draft_tokens[c] == target_tok) {
                        next_node = c;
                        break;
                    }
                }
            }
            if (next_node < n_nodes) {
                cur = next_node;
                continue;
            }
            break;
        }

        // Stochastic path (temp > 0): top_k -> temperature softmax -> min_p -> top_p -> renormalize
        const uint32_t active_k = (cfg.top_k > 0 && static_cast<uint32_t>(cfg.top_k) < K)
                                      ? static_cast<uint32_t>(cfg.top_k)
                                      : K;
        probs.assign(active_k, 0.0f);
        const bool use_exact_lse =
            !has_penalties && (cfg.temperature == 1.0f) && (cfg.top_k <= 0) &&
            (cfg.top_p >= 1.0f) && (cfg.min_p <= 0.0f) && (cfg.typical_p >= 1.0f) && std::isfinite(row.lse);

        if (use_exact_lse) {
            for (uint32_t i = 0; i < active_k; ++i) {
                probs[i] = std::isfinite(cands[i].logit) ? std::exp(cands[i].logit - row.lse) : 0.0f;
            }
        } else {
            const float inv_t = 1.0f / cfg.temperature;
            const float max_s = cands[0].logit * inv_t;
            float sum_w = 0.0f;
            for (uint32_t i = 0; i < active_k; ++i) {
                const float w = std::isfinite(cands[i].logit) ? std::exp(cands[i].logit * inv_t - max_s) : 0.0f;
                probs[i] = w;
                sum_w += w;
            }
            const float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
            for (uint32_t i = 0; i < active_k; ++i) {
                probs[i] *= inv_sum;
            }
        }

        uint32_t kept = active_k;
        if (cfg.min_p > 0.0f && kept > 1u) {
            const float thresh = cfg.min_p * probs[0];
            uint32_t m = 1u;
            while (m < kept && probs[m] >= thresh) {
                ++m;
            }
            kept = m;
        }
        if (cfg.top_p > 0.0f && cfg.top_p < 1.0f && kept > 1u) {
            float cum = 0.0f;
            uint32_t m = 0u;
            while (m < kept) {
                cum += probs[m];
                ++m;
                if (cum >= cfg.top_p) {
                    break;
                }
            }
            kept = std::max<uint32_t>(1u, m);
        }
        if (cfg.typical_p > 0.0f && cfg.typical_p < 1.0f && kept > 1u) {
            float sum_t = 0.0f;
            for (uint32_t i = 0u; i < kept; ++i) {
                sum_t += probs[i];
            }
            const float inv_t_norm = (sum_t > 0.0f) ? (1.0f / sum_t) : 0.0f;
            float entropy = 0.0f;
            for (uint32_t i = 0u; i < kept; ++i) {
                probs[i] *= inv_t_norm;
                if (probs[i] > 0.0f) {
                    entropy -= probs[i] * std::log(probs[i]);
                }
            }
            struct TypOrder {
                float    neg_shift;
                uint32_t orig_idx;
            };
            std::vector<TypOrder> ord(kept);
            for (uint32_t i = 0u; i < kept; ++i) {
                const float ns = (probs[i] > 0.0f)
                                     ? -std::fabs(-std::log(probs[i]) - entropy)
                                     : -std::numeric_limits<float>::infinity();
                ord[i] = TypOrder{ns, i};
            }
            std::sort(ord.begin(), ord.end(), [](const TypOrder& a, const TypOrder& b) {
                if (a.neg_shift != b.neg_shift) {
                    return a.neg_shift > b.neg_shift;
                }
                return a.orig_idx < b.orig_idx;
            });
            std::vector<Cand>  re_cands(kept);
            std::vector<float> re_probs(kept);
            for (uint32_t i = 0u; i < kept; ++i) {
                re_cands[i] = cands[ord[i].orig_idx];
                re_probs[i] = probs[ord[i].orig_idx];
            }
            for (uint32_t i = 0u; i < kept; ++i) {
                cands[i] = re_cands[i];
                probs[i] = re_probs[i];
            }
            float    cum = 0.0f;
            uint32_t m   = 0u;
            while (m < kept) {
                cum += probs[m];
                ++m;
                if (cum >= cfg.typical_p) {
                    break;
                }
            }
            kept = std::max<uint32_t>(1u, m);
        }

        if (!use_exact_lse) {
            float sum_kept = 0.0f;
            for (uint32_t i = 0; i < kept; ++i) {
                sum_kept += probs[i];
            }
            const float inv_kept = (sum_kept > 0.0f) ? (1.0f / sum_kept) : 0.0f;
            for (uint32_t i = 0; i < kept; ++i) {
                probs[i] *= inv_kept;
            }
        }

        // Speculative DFS tree rejection across direct children of `cur`
        float init_rem_mass = 1.0f;
        if (use_exact_lse) {
            init_rem_mass = 0.0f;
            for (uint32_t i = 0u; i < kept; ++i) {
                init_rem_mass += probs[i];
            }
        }
        p_res.assign(probs.begin(), probs.begin() + kept);
        bool accepted_child = false;
        if (!tree_parent.empty() && !draft_tokens.empty()) {
            uint32_t child_ord = 0u;
            float    rem_mass  = init_rem_mass;
            for (uint32_t c = cur + 1u; c < n_nodes; ++c) {
                if (c >= tree_parent.size() || c >= draft_tokens.size() ||
                    tree_parent[c] != static_cast<int32_t>(cur)) {
                    continue;
                }
                const int32_t dtok = draft_tokens[c];
                int32_t match_idx  = -1;
                for (uint32_t i = 0; i < kept; ++i) {
                    if (cands[i].id == dtok) {
                        match_idx = static_cast<int32_t>(i);
                        break;
                    }
                }
                const float p_tok        = (match_idx >= 0) ? p_res[static_cast<size_t>(match_idx)] : 0.0f;
                const bool  has_q        = (!draft_probs.empty() && c < draft_probs.size() && draft_probs[c] > 0.0f);
                const bool  det_proposal = (!has_q) || (draft_probs[c] == 1.0f);
                const float q_tok        = det_proposal ? 1.0f : draft_probs[c];
                const float u            = philox_uniform_f32_cpu(cfg.rng_seed, cfg.rng_counter, cur * 32u + child_ord);
                ++child_ord;

                const float alpha = det_proposal
                                        ? ((rem_mass > 0.0f) ? std::min(1.0f, p_tok / rem_mass) : 0.0f)
                                        : std::min(1.0f, p_tok / q_tok);
                if (u < alpha) {
                    mb.accepted_tokens[accepted_count] = dtok;
                    mb.accepted_slots[accepted_count]  = static_cast<int32_t>(cur);
                    ++accepted_count;
                    next_anchor_id = dtok;
                    cur            = c;
                    accepted_child = true;
                    break;
                }
                if (match_idx >= 0) {
                    if (det_proposal) {
                        p_res[static_cast<size_t>(match_idx)] = 0.0f;
                        rem_mass = std::max(0.0f, rem_mass - p_tok);
                    } else {
                        p_res[static_cast<size_t>(match_idx)] = std::max(0.0f, p_tok - q_tok);
                    }
                }
            }
        }
        if (accepted_child) {
            continue;
        }

        // Residual Gumbel-Max resampling (fallback to original probs if residual mass == 0)
        float res_sum = 0.0f;
        for (uint32_t i = 0; i < kept; ++i) {
            res_sum += p_res[i];
        }
        const std::vector<float>& dist = (res_sum > 0.0f) ? p_res : probs;

        float   best_score = -std::numeric_limits<float>::infinity();
        int32_t best_id    = cands[0].id;
        for (uint32_t i = 0; i < kept; ++i) {
            if (dist[i] <= 0.0f) {
                continue;
            }
            const float u = philox_uniform_f32_cpu(cfg.rng_seed, cfg.rng_counter, 1024u + cur * 256u + i);
            const float g = -std::log(-std::log(u));
            const float s = std::log(dist[i]) + g;
            if (vtopk_better(s, cands[i].id, best_score, best_id)) {
                best_score = s;
                best_id    = cands[i].id;
            }
        }

        mb.accepted_tokens[accepted_count] = best_id;
        mb.accepted_slots[accepted_count]  = static_cast<int32_t>(cur);
        ++accepted_count;
        next_anchor_id = best_id;
        break;
    }

    mb.accepted_count = accepted_count;
    mb.next_anchor_id = next_anchor_id;
    mb.completed_seq  = cfg.step_seq;
    return mb;
}

void cpu_reference_round_fp16_inplace(std::span<double> vec) noexcept {
    for (double& v : vec) {
        v = static_cast<double>(f16_to_f32(f32_to_f16(static_cast<float>(v))));
    }
}

void cpu_reference_matvec_f64(
    std::span<const float> weights_row_major,
    std::span<const double> x_in,
    std::span<double> y_out,
    uint32_t N,
    uint32_t K,
    bool fp16_wmma_input_rounding) noexcept {
    if (N == 0u || K == 0u ||
        weights_row_major.size() < static_cast<size_t>(N) * K ||
        x_in.size() < K ||
        y_out.size() < N) {
        return;
    }
    if (!fp16_wmma_input_rounding) {
        for (uint32_t n = 0u; n < N; ++n) {
            const float* row = weights_row_major.data() + static_cast<size_t>(n) * K;
            double acc = 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += static_cast<double>(row[k]) * x_in[k];
            }
            y_out[n] = acc;
        }
        return;
    }
    for (uint32_t n = 0u; n < N; ++n) {
        const float* row = weights_row_major.data() + static_cast<size_t>(n) * K;
        double acc = 0.0;
        for (uint32_t k = 0u; k < K; ++k) {
            const double wk = static_cast<double>(f16_to_f32(f32_to_f16(row[k])));
            const double xk = static_cast<double>(f16_to_f32(f32_to_f16(static_cast<float>(x_in[k]))));
            acc += wk * xk;
        }
        y_out[n] = acc;
    }
}

} // namespace valinor::engine::kernels
