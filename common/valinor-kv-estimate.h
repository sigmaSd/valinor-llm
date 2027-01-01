#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

// KV cache + recurrent state size estimates, shared by Autopilot and the desktop launcher so the two cannot drift apart.
//
// Header-only on purpose: on Windows the launcher delay-loads llama-common.dll and has to show an estimate before a
// ROCm runtime is found, so it must not need a symbol from that DLL.
//
// Empirically measured on RX 9070 XT (1x) & CT121 2x RX 7900 XT (TP=2) at 262K/512K/1M, ctk=q8_0, ctv=q4_0:
//   NemoChonk (8 MQA layers, 1 KV head replicated per rank + GDN + indexer):
//     262K: 832 MiB sparse KV + 302 MiB indexer/GDN = 1134 MiB/GPU (both 1x and TP=2)
//   Qwen4-35B (10 QSA layers, 2 KV heads split in TP=2 + 30 GDN + indexer):
//     262K: 2080 MiB sparse KV (1040/rank TP=2) + 743 MiB indexer/GDN
//   Qwen3.8-125B (12 QSA layers, 2 KV heads split in TP=2 + 36 GDN + indexer):
//     262K: ~2496 MiB sparse KV (~1248/rank TP=2) + ~890 MiB indexer/GDN

constexpr double VALINOR_KV_BPE_Q8_0 = 34.0 / 32.0;
constexpr double VALINOR_KV_BPE_Q4_0 = 18.0 / 32.0;

inline bool valinor_kv_arch_is_measured(const std::string & arch) {
    return arch == "nemochonk" || arch == "muse-glimmer" || arch == "nemotron_h_moe" || arch == "hy_v4_flash" || arch == "qwen4exp";
}

// VRAM per GPU (MiB). Architectures without a branch of their own are sized like qwen4exp; callers that can meet other
// models should ask valinor_kv_arch_is_measured() first. host_sparse leaves out the part --kv-host-sparse keeps in RAM.
inline double valinor_kv_rank_mib(
        const std::string & arch,
        uint32_t            expert_count,
        int32_t             n_ctx,
        bool                use_tp,
        bool                host_sparse = false,
        double              k_bpe       = VALINOR_KV_BPE_Q8_0,
        double              v_bpe       = VALINOR_KV_BPE_Q4_0,
        int32_t             n_parallel  = 1) {
    const double ctx_scale = std::max(0.0625, (double) n_ctx / 262144.0);
    const double kv_ratio  = (k_bpe + v_bpe) / (VALINOR_KV_BPE_Q8_0 + VALINOR_KV_BPE_Q4_0);
    const double par       = (double) std::max<int32_t>(1, n_parallel);

    if (arch == "nemochonk") {
        const double gdn_idx = 302.0 * ctx_scale + (par - 1.0) * 64.0;
        return gdn_idx + (host_sparse ? 0.0 : 832.0 * ctx_scale * kv_ratio);
    }
    if (arch == "muse-glimmer") {
        // 13 full-attn + 39 SWA(2048) layers, 2 KV heads (1/rank in TP=2), head_dim=128
        return (use_tp ? 768.0 : 1480.0) * ctx_scale * kv_ratio + (use_tp ? 24.0 : 48.0) * par;
    }
    if (arch == "nemotron_h_moe") {
        // 6 dense NoPE GQA-2 attention layers (2 KV heads, 1/rank in TP=2, head_dim=128)
        // + 23 Mamba-2 SSM layers (~92 MiB total state, ~46 MiB/rank in TP=2).
        // Empirically measured on RX 9070 XT: 126 MiB @ 32K ctx (~34 MiB KV + ~92 MiB SSM), ~362 MiB @ 262K ctx.
        return (use_tp ? 135.0 : 270.0) * ctx_scale * kv_ratio + (use_tp ? 46.0 : 92.0) * par;
    }
    if (arch == "hy_v4_flash") {
        // 12 sparse MLA layers (1 latent KV head=576, replicated per rank in TP=2) + 12 k-pool indexer layers (256 dims) + 30 SWA-512 layers
        return 2780.0 * ctx_scale * (k_bpe / VALINOR_KV_BPE_Q8_0) + 80.0 * par;
    }
    const bool   is_qwen38 = (expert_count == 0 || expert_count >= 512);
    const double idx_gdn   = (is_qwen38 ? 890.0 : 743.0) * ctx_scale + (par - 1.0) * 64.0;
    const double sparse_1x = (is_qwen38 ? 2496.0 : 2080.0) * ctx_scale * kv_ratio;
    return idx_gdn + (host_sparse ? 0.0 : (use_tp ? sparse_1x * 0.5 : sparse_1x));
}
