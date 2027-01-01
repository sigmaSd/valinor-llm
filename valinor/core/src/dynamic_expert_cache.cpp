#include "valinor/core/dynamic_expert_cache.hpp"

#include <algorithm>
#include <limits>
#include <numeric>

namespace valinor::core {

core::Status DynamicExpertCache::plan_initial_placement(
    uint32_t n_layers,
    uint32_t n_experts,
    std::span<const uint64_t> layer_pair_bytes,
    uint64_t vram_budget_bytes,
    std::span<const std::pair<uint32_t, uint32_t>> priority_order,
    std::vector<uint32_t>& out_layer_vram_slots,
    std::vector<std::vector<uint32_t>>& out_initial_vram_experts) {
    if (n_layers == 0u || n_experts == 0u || layer_pair_bytes.size() != n_layers) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "DynamicExpertCache::plan_initial_placement: invalid layer/expert dimensions");
    }

    out_layer_vram_slots.assign(n_layers, 0u);
    out_initial_vram_experts.assign(n_layers, {});

    uint64_t total_all_bytes = 0u;
    for (uint32_t m = 0u; m < n_layers; ++m) {
        if (layer_pair_bytes[m] == 0u) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "DynamicExpertCache::plan_initial_placement: zero expert pair bytes");
        }
        total_all_bytes += layer_pair_bytes[m] * static_cast<uint64_t>(n_experts);
    }

    // Explicit 0-byte budget -> strictly 0 VRAM experts (100% host-RAM placement).
    if (vram_budget_bytes == 0u) {
        return core::Status::Ok();
    }

    // Unlimited sentinel (kUnlimitedMoeVramBudget) or budget >= full model -> place all experts in VRAM.
    if (vram_budget_bytes == kUnlimitedMoeVramBudget || vram_budget_bytes >= total_all_bytes) {
        for (uint32_t m = 0u; m < n_layers; ++m) {
            out_layer_vram_slots[m] = n_experts;
            out_initial_vram_experts[m].resize(n_experts);
            std::iota(out_initial_vram_experts[m].begin(), out_initial_vram_experts[m].end(), 0u);
        }
        return core::Status::Ok();
    }

    std::vector<std::vector<uint8_t>> placed(n_layers, std::vector<uint8_t>(n_experts, 0u));
    uint64_t used = 0u;

    auto try_place = [&](uint32_t m, uint32_t e) {
        if (m >= n_layers || e >= n_experts || placed[m][e] != 0u) {
            return;
        }
        const uint64_t b = layer_pair_bytes[m];
        if (used + b <= vram_budget_bytes) {
            placed[m][e] = 1u;
            used += b;
            out_initial_vram_experts[m].push_back(e);
            ++out_layer_vram_slots[m];
        }
    };

    if (!priority_order.empty()) {
        for (const auto& [m, e] : priority_order) {
            try_place(m, e);
        }
    }

    // Round-robin fill across layers if budget remains (uniform coverage when no ranking sidecar).
    for (uint32_t e = 0u; e < n_experts; ++e) {
        bool placed_any = false;
        for (uint32_t m = 0u; m < n_layers; ++m) {
            const uint32_t before = out_layer_vram_slots[m];
            try_place(m, e);
            if (out_layer_vram_slots[m] > before) {
                placed_any = true;
            }
        }
        if (!placed_any) {
            break;
        }
    }

    return core::Status::Ok();
}

core::Status DynamicExpertCache::initialize(
    const DynamicExpertCacheConfig& cfg,
    const std::vector<std::vector<uint32_t>>& initial_vram_experts) {
    if (cfg.n_layers == 0u || cfg.n_experts == 0u ||
        cfg.layer_vram_slots.size() != cfg.n_layers ||
        (!initial_vram_experts.empty() && initial_vram_experts.size() != cfg.n_layers)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "DynamicExpertCache::initialize: invalid config dimensions");
    }

    cfg_              = cfg;
    step_counter_     = 0u;
    total_lookups_    = 0u;
    vram_hits_        = 0u;
    host_misses_      = 0u;
    promotions_total_ = 0u;
    total_vram_slots_ = 0u;
    layers_.clear();
    layers_.resize(cfg.n_layers);

    for (uint32_t m = 0u; m < cfg.n_layers; ++m) {
        if (cfg.layer_vram_slots[m] > cfg.n_experts) {
            initialized_ = false;
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "DynamicExpertCache::initialize: layer_vram_slots exceeds n_experts");
        }
        auto& ls = layers_[m];
        ls.n_slots = cfg.layer_vram_slots[m];
        ls.expert_to_slot.assign(cfg.n_experts, -1);
        ls.slot_to_expert.assign(ls.n_slots, -1);
        ls.freq.assign(cfg.n_experts, 0u);
        ls.last_step.assign(cfg.n_experts, 0u);
        ls.seen_step_mark.assign(cfg.n_experts, 0u);
        total_vram_slots_ += ls.n_slots;

        uint32_t cursor = 0u;
        if (!initial_vram_experts.empty()) {
            for (uint32_t e : initial_vram_experts[m]) {
                if (cursor >= ls.n_slots) {
                    break;
                }
                if (e < cfg.n_experts && ls.expert_to_slot[e] < 0) {
                    ls.expert_to_slot[e]      = static_cast<int32_t>(cursor);
                    ls.slot_to_expert[cursor] = static_cast<int32_t>(e);
                    // Small initial prior for pre-ranked warm-start residents
                    ls.freq[e]                = 1u;
                    ++cursor;
                }
            }
        }
        for (uint32_t e = 0u; e < cfg.n_experts && cursor < ls.n_slots; ++e) {
            if (ls.expert_to_slot[e] < 0) {
                ls.expert_to_slot[e]      = static_cast<int32_t>(cursor);
                ls.slot_to_expert[cursor] = static_cast<int32_t>(e);
                ++cursor;
            }
        }
    }

    initialized_ = true;
    return core::Status::Ok();
}

void DynamicExpertCache::record_step_and_plan(
    std::span<const std::span<const int32_t>> layer_routed_ids,
    std::vector<ExpertSwapOp>& out_swaps) {
    out_swaps.clear();
    if (!initialized_ || layer_routed_ids.empty()) {
        return;
    }

    ++step_counter_;
    const uint64_t cur_step = step_counter_;
    const bool do_decay =
        (cfg_.decay_interval_steps > 0u) && ((cur_step % cfg_.decay_interval_steps) == 0u);

    struct MissCandidate {
        uint32_t layer_idx = 0u;
        uint32_t expert_id = 0u;
        uint32_t freq      = 0u;
    };
    std::vector<MissCandidate> misses;

    const uint32_t n_check = std::min<uint32_t>(
        static_cast<uint32_t>(layer_routed_ids.size()), cfg_.n_layers);

    for (uint32_t m = 0u; m < n_check; ++m) {
        auto& ls = layers_[m];
        if (do_decay) {
            for (uint32_t& f : ls.freq) {
                f >>= 1u;
            }
        }

        const auto ids = layer_routed_ids[m];
        for (int32_t raw_id : ids) {
            if (raw_id < 0 || static_cast<uint32_t>(raw_id) >= cfg_.n_experts) {
                continue;
            }
            const uint32_t e = static_cast<uint32_t>(raw_id);
            ++total_lookups_;
            const bool is_hit = (ls.expert_to_slot[e] >= 0);
            if (is_hit) {
                ++vram_hits_;
            } else {
                ++host_misses_;
            }

            // Cap per-step frequency increment to +1 per unique expert so a multi-token
            // verify step doesn't over-weight one transient burst, while still recording LRU.
            if (ls.seen_step_mark[e] != cur_step) {
                ls.seen_step_mark[e] = cur_step;
                ls.last_step[e]      = cur_step;
                if (ls.freq[e] < std::numeric_limits<uint32_t>::max()) {
                    ++ls.freq[e];
                }
                if (!is_hit && ls.n_slots > 0u && ls.n_slots < cfg_.n_experts &&
                    ls.freq[e] >= cfg_.min_admit_freq) {
                    misses.push_back(MissCandidate{m, e, ls.freq[e]});
                }
            }
        }
    }

    if (misses.empty() || cfg_.max_promotions_per_step == 0u) {
        return;
    }

    // Prioritize highest-frequency missed experts across all layers (deterministic tie-break).
    std::stable_sort(misses.begin(), misses.end(), [](const MissCandidate& a, const MissCandidate& b) {
        if (a.freq != b.freq) return a.freq > b.freq;
        if (a.layer_idx != b.layer_idx) return a.layer_idx < b.layer_idx;
        return a.expert_id < b.expert_id;
    });

    out_swaps.reserve(std::min<size_t>(misses.size(), cfg_.max_promotions_per_step));

    for (const auto& mc : misses) {
        if (out_swaps.size() >= cfg_.max_promotions_per_step) {
            break;
        }
        auto& ls = layers_[mc.layer_idx];

        // Find coldest victim slot NOT accessed during cur_step (strict same-step pin guard).
        int32_t  best_slot     = -1;
        uint32_t best_vic_freq = std::numeric_limits<uint32_t>::max();
        uint64_t best_vic_step = std::numeric_limits<uint64_t>::max();
        for (uint32_t s = 0u; s < ls.n_slots; ++s) {
            const uint32_t u_ve = static_cast<uint32_t>(ls.slot_to_expert[s]);
            if (ls.seen_step_mark[u_ve] == cur_step) {
                continue; // Never evict an expert active in the current step
            }
            const uint32_t vf = ls.freq[u_ve];
            const uint64_t vt = ls.last_step[u_ve];
            if (best_slot < 0 || vf < best_vic_freq ||
                (vf == best_vic_freq && vt < best_vic_step)) {
                best_slot     = static_cast<int32_t>(s);
                best_vic_freq = vf;
                best_vic_step = vt;
            }
        }

        if (best_slot < 0) {
            continue;
        }

        const uint32_t slot_u  = static_cast<uint32_t>(best_slot);
        const uint32_t old_e_u = static_cast<uint32_t>(ls.slot_to_expert[slot_u]);
        // Admission guard: prevent thrashing by promoting only when the victim has never been used,
        // has been cold for >= 48 steps, or the missed candidate strictly beats the victim's LFU freq.
        const bool victim_cold = (best_vic_step == 0u) || (cur_step > best_vic_step + 48u);
        if (!victim_cold && mc.freq <= best_vic_freq) {
            continue;
        }
        ls.expert_to_slot[old_e_u]      = -1;
        ls.slot_to_expert[slot_u]       = static_cast<int32_t>(mc.expert_id);
        ls.expert_to_slot[mc.expert_id] = best_slot;
        ls.seen_step_mark[mc.expert_id] = cur_step;
        ++promotions_total_;
        out_swaps.push_back(ExpertSwapOp{mc.layer_idx, slot_u, old_e_u, mc.expert_id});
    }
}

int32_t DynamicExpertCache::expert_vram_slot(uint32_t layer_idx, uint32_t expert_id) const noexcept {
    if (!initialized_ || layer_idx >= layers_.size() || expert_id >= cfg_.n_experts) {
        return -1;
    }
    return layers_[layer_idx].expert_to_slot[expert_id];
}

int32_t DynamicExpertCache::slot_resident_expert(uint32_t layer_idx, uint32_t vram_slot) const noexcept {
    if (!initialized_ || layer_idx >= layers_.size() || vram_slot >= layers_[layer_idx].n_slots) {
        return -1;
    }
    return layers_[layer_idx].slot_to_expert[vram_slot];
}

uint32_t DynamicExpertCache::layer_vram_slots(uint32_t layer_idx) const noexcept {
    if (!initialized_ || layer_idx >= layers_.size()) {
        return 0u;
    }
    return layers_[layer_idx].n_slots;
}

DynamicExpertCacheStats DynamicExpertCache::stats() const noexcept {
    DynamicExpertCacheStats s{};
    s.total_lookups      = total_lookups_;
    s.vram_hits          = vram_hits_;
    s.host_misses        = host_misses_;
    s.promotions_total   = promotions_total_;
    s.steps_recorded     = step_counter_;
    s.total_vram_slots   = total_vram_slots_;
    const uint32_t total_exp = cfg_.n_layers * cfg_.n_experts;
    s.total_host_experts = (total_exp >= total_vram_slots_) ? (total_exp - total_vram_slots_) : 0u;
    s.hit_rate_pct       = (total_lookups_ > 0u)
                               ? (100.0 * static_cast<double>(vram_hits_) / static_cast<double>(total_lookups_))
                               : 100.0;
    return s;
}

void DynamicExpertCache::reset_stats() noexcept {
    total_lookups_    = 0u;
    vram_hits_        = 0u;
    host_misses_      = 0u;
    promotions_total_ = 0u;
}

} // namespace valinor::core
