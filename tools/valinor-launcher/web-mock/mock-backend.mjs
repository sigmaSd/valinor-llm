/* Valinor Launcher — fake backend for browser-only UI development.
 *
 * Mirrors the JSON contract of launcher-core.cpp / valinor-launcher.cpp (register_routes) so any
 * frontend that works here works unmodified inside the real exe. No Node imports: pure ES module.
 * All model names, speeds and hardware readings are invented for UI testing.
 */

const GIB = 1024 * 1024 * 1024;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const round = (v, d = 1) => Number(v.toFixed(d));
const base = p => String(p || '').split(/[\\/]/).pop();

/* ---------------------------------------------------------------- Catalog */
const M = 'D:\\Models\\';

const caps = o => ({
  probed: true, arch: '', model_name: '', family_label: '', type_name: '', quant_label: '', quant_detail: '', kind: 'model', block_count: 48, embedding_length: 4096,
  expert_count: 0, context_length: 262144, vocab_size: 151936, vision_proj_dim: 0, projector_type: '',
  has_ple_hint: false, has_builtin_drafter: false, builtin_drafter_label: '', has_builtin_vision: false,
  builtin_vision_label: '', supports_thinking: false, supports_reasoning_effort: false,
  supports_reasoning_preserve: false, reasoning_effort_levels: [], tensor_quants_checked: true,
  native_m1_quants_ok: true, native_unsupported_quants: [], ...o
});

/* sim: dense/expert/ple GiB, KV bytes per token at f16, base speeds with and without a drafter */
const MODELS = [
  { path: M + 'Muse-Glimmer-1.5-30B\\Muse-Glimmer-1.5-30B-Q4_K_M.gguf', display_name: 'Muse-Glimmer-1.5-30B-Q4_K_M', gib: 18.4, shards: 1,
    caps: caps({ arch: 'muse-glimmer', model_name: '4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa', type_name: 'Muse Glimmer 28B', quant_label: 'Q4_K_M', quant_detail: 'Q4_K 87%, Q6_K 13%, 4.8 bits per weight', family_label: 'Muse-Glimmer 1.5', block_count: 52, embedding_length: 6656, context_length: 1048576, supports_thinking: true, supports_reasoning_effort: true, reasoning_effort_levels: ['low', 'medium', 'high'] }),
    sim: { dense: 18.4, expert: 0, ple: 0, pp: 2380, tg: 41, tgD: 104, native: true } },
  { path: M + 'Qwen4-35B-A3B\\Qwen4-35B-A3B-IQ4K.gguf', display_name: 'Qwen4-35B-A3B-IQ4K', gib: 38.9, shards: 1,
    caps: caps({ arch: 'qwen4exp', model_name: 'Qwen4 35B A3B', type_name: 'Qwen4 35B-A3B', quant_label: 'IQ4_K', quant_detail: 'IQ4_K 100%, 4.5 bits per weight', family_label: 'Qwen4 MoE', expert_count: 256, block_count: 41, embedding_length: 2048, context_length: 1048576, has_builtin_drafter: true, builtin_drafter_label: 'Built-in MTP (1L)', supports_thinking: true, supports_reasoning_preserve: true }),
    sim: { dense: 5.2, expert: 33.7, ple: 0, pp: 3150, tg: 88, tgD: 171 } },
  { path: M + 'Nemotron-Labs-Cascade-3\\Nemotron-Labs-Cascade-3-30B-A3B-Q5_K_M.gguf', display_name: 'Nemotron-Labs-Cascade-3-30B-A3B-Q5_K_M', gib: 22.6, shards: 1,
    caps: caps({ arch: 'nemotron_h_moe', model_name: 'Nemotron Labs Cascade 3 30B A3B', type_name: 'Nemotron Labs Cascade 3 30B-A3B', quant_label: 'Q5_K_M', quant_detail: 'Q5_K 86%, Q6_K 14%, 5.7 bits per weight', family_label: 'Cascade 3', expert_count: 128, block_count: 52, context_length: 1048576, supports_thinking: true }),
    sim: { dense: 3.8, expert: 18.8, ple: 0, pp: 4210, tg: 132, tgD: 236, native: true } },
  { path: M + 'NemoChonk-Nano-95B\\NemoChonk-Nano-95B-IQ3_XXS.gguf', display_name: 'NemoChonk-Nano-95B-IQ3_XXS', gib: 36.5, shards: 1,
    caps: caps({ arch: 'nemochonk', model_name: 'NemoChonk Nano 95B', type_name: 'NemoChonk Nano 95B-A7B', quant_label: 'IQ3_XXS mix', quant_detail: 'IQ3_XXS 41%, MXFP4 17%, IQ3_S 14%, 3.5 bits per weight', family_label: 'NemoChonk', expert_count: 512, block_count: 40, embedding_length: 3072, context_length: 1048576, has_builtin_drafter: true, builtin_drafter_label: 'Built-in MTP (1L)', supports_thinking: true }),
    sim: { dense: 6.4, expert: 30.1, ple: 0, pp: 1460, tg: 52, tgD: 109 } },
  { path: M + 'Qwen3.8-Flash-Next-125B\\Qwen3.8-Flash-Next-125B-IQ4_KS-00001-of-00003.gguf', display_name: 'Qwen3.8-Flash-Next-125B-IQ4_KS', gib: 97.4, shards: 3,
    caps: caps({ arch: 'qwen4exp', model_name: 'Qwen3.8 Flash Next 125B', type_name: 'Qwen3.8 Flash Next 125B', quant_label: 'IQ4_KS', quant_detail: 'IQ4_KS 98%, 4.4 bits per weight', family_label: 'Qwen3.8 Flash', expert_count: 512, block_count: 60, context_length: 1048576, has_ple_hint: true, supports_thinking: true, supports_reasoning_effort: true, supports_reasoning_preserve: true, reasoning_effort_levels: ['minimal', 'low', 'medium', 'high'] }),
    sim: { dense: 7.1, expert: 54.3, ple: 36.0, pp: 890, tg: 27, tgD: 58 } },
  { path: M + 'Hy4.1-flash\\Hy4.1-flash-220B-A12B-IQ3_KS-00001-of-00004.gguf', display_name: 'Hy4.1-flash-220B-A12B-IQ3_KS', gib: 112.8, shards: 4,
    caps: caps({ arch: 'hy_v4_flash', model_name: 'Hy4.1 Flash 220B A12B', type_name: 'Hy4.1 Flash 220B-A12B', quant_label: '3.3 bpw', quant_detail: 'IQ3_KS 61%, IQ2_S 22%, Q4_K 12%, 3.3 bits per weight', family_label: 'Hy4.1 Flash', expert_count: 512, block_count: 72, has_ple_hint: true, supports_thinking: true, supports_reasoning_effort: true, reasoning_effort_levels: ['low', 'medium', 'high'] }),
    sim: { dense: 8.9, expert: 70.8, ple: 33.1, pp: 610, tg: 16, tgD: 33 } },
  { path: M + 'Qwen3-8B\\Qwen3-8B-Q6_K.gguf', display_name: 'Qwen3-8B-Q6_K', gib: 6.3, shards: 1,
    caps: caps({ arch: 'qwen3', model_name: 'Qwen3 8B', type_name: 'Qwen3 8B', quant_label: 'Q6_K', quant_detail: 'Q6_K 100%, 6.6 bits per weight', family_label: 'Qwen3', block_count: 36, context_length: 40960, supports_thinking: true }),
    sim: { dense: 6.3, expert: 0, ple: 0, pp: 5200, tg: 96, tgD: 96, native: true } }
];

const file = (kind, path, bytes, arch, family_label, extra = {}) =>
  ({ path: M + path, display_name: base(path).replace(/\.(gguf|bin)$/, ''), kind, total_bytes: Math.round(bytes), shard_count: 1, forArch: arch, forPath: extra.forPath, caps: caps({ kind, family_label, ...extra.caps }) });
const MIB = 1024 * 1024;
const DRAFTERS = [
  file('drafter', 'Muse-Glimmer-1.5-30B\\Muse-Glimmer-1.5-30B-DFlash-Q4_K_M.gguf', 1180 * MIB, 'muse-glimmer', 'DFlash2'),
  file('drafter', 'Qwen4-35B-A3B\\Qwen4-35B-A3B-DFlash2-Q8_0.gguf', 742 * MIB, 'qwen4exp', 'DFlash2', { forPath: 'Qwen4-35B' }),
  file('drafter', 'Qwen4-35B-A3B\\Qwen4-35B-A3B-DSpine2-Q8_0.gguf', 516 * MIB, 'qwen4exp', 'DSpine2', { forPath: 'Qwen4-35B' }),
  file('drafter', 'Nemotron-Labs-Cascade-3\\Cascade-3-30B-A3B-DFlash2-Q4_0.gguf', 545 * MIB, 'nemotron_h_moe', 'DFlash2'),
  file('drafter', 'NemoChonk-Nano-95B\\NemoChonk-Nano-95B-DFlash-Q8_0.gguf', 1260 * MIB, 'nemochonk', 'DFlash2'),
  file('drafter', 'Qwen3.8-Flash-Next-125B\\Qwen3.8-Flash-Next-DFlash-Q8_0.gguf', 980 * MIB, 'qwen4exp', 'DFlash2', { forPath: 'Qwen3.8' }),
  file('drafter', 'Hy4.1-flash\\Hy4.1-flash-DFly2.1-Q4_0.gguf', 463 * MIB, 'hy_v4_flash', 'DFly2.1')
];
const MMPROJS = [
  file('mmproj', 'Muse-Glimmer-1.5-30B\\mmproj-Muse-Glimmer-1.5-30B-F16.gguf', 1640 * MIB, 'muse-glimmer', 'Vision Projector'),
  file('mmproj', 'Hy4.1-flash\\mmproj-Hy4.1-flash-BF16.gguf', 1910 * MIB, 'hy_v4_flash', 'Vision Projector')
];
const VOCABS = [
  file('vocab', 'NemoChonk-Nano-95B\\nemochonk-en65k.bin', 0.26 * MIB, 'nemochonk', 'Draft Vocab'),
  file('vocab', 'Qwen4-35B-A3B\\en-fr.bin', 0.19 * MIB, 'qwen4exp', 'Draft Vocab', { forPath: 'Qwen4-35B' })
];
const LORAS = [
  { path: M + 'LoRAs\\muse-glimmer-coding-r16.gguf', filename: 'muse-glimmer-coding-r16.gguf', display_name: 'muse-glimmer-coding-r16', id: 'muse-glimmer-coding-r16', name: 'Muse-Glimmer Coding Helper (r16)', kind: 'lora', arch: 'muse-glimmer', total_bytes: Math.round(48.4 * MIB), size_bytes: Math.round(48.4 * MIB), alpha: 32, has_alpha: true, tensor_count: 416, lora_tensor_count: 416, shard_count: 1, forArch: 'muse-glimmer', caps: caps({ kind: 'lora', arch: 'muse-glimmer', model_name: 'Muse-Glimmer Coding Helper (r16)', family_label: 'LoRA Adapter', lora_alpha: 32, has_lora_alpha: true, tensor_count: 416, lora_tensor_count: 416 }) },
  { path: M + 'LoRAs\\muse-glimmer-creative-r8.gguf', filename: 'muse-glimmer-creative-r8.gguf', display_name: 'muse-glimmer-creative-r8', id: 'muse-glimmer-creative-r8', name: 'Muse-Glimmer Creative Prose', kind: 'lora', arch: 'muse-glimmer', total_bytes: Math.round(24.1 * MIB), size_bytes: Math.round(24.1 * MIB), alpha: 16, has_alpha: true, tensor_count: 416, lora_tensor_count: 416, shard_count: 1, forArch: 'muse-glimmer', caps: caps({ kind: 'lora', arch: 'muse-glimmer', model_name: 'Muse-Glimmer Creative Prose', family_label: 'LoRA Adapter', lora_alpha: 16, has_lora_alpha: true, tensor_count: 416, lora_tensor_count: 416 }) },
  { path: M + 'LoRAs\\qwen3-sql-specialist.gguf', filename: 'qwen3-sql-specialist.gguf', display_name: 'qwen3-sql-specialist', id: 'qwen3-sql-specialist', name: 'Qwen3 SQL Specialist', kind: 'lora', arch: 'qwen3', total_bytes: Math.round(19.6 * MIB), size_bytes: Math.round(19.6 * MIB), alpha: 16, has_alpha: true, tensor_count: 288, lora_tensor_count: 288, shard_count: 1, forArch: 'qwen3', caps: caps({ kind: 'lora', arch: 'qwen3', model_name: 'Qwen3 SQL Specialist', family_label: 'LoRA Adapter', lora_alpha: 16, has_lora_alpha: true, tensor_count: 288, lora_tensor_count: 288 }) }
];

const DEFAULT_CONFIG = {
  model_path: '', draft_path: '', vocab_path: '', mmproj_path: '', loop_adapter_path: '', loras: [], autopilot: true, ple_ram: 0,
  n_ctx: 65536, cache_disk_mib: 16384, cache_ram: 8192, kv_type_k: 'q8_0', kv_type_v: 'q4_0', topology: 0, draft_nmax: 'Auto',
  host: '127.0.0.1', port: 18480, reasoning: 'auto', reasoning_effort: 'default', reasoning_budget: -1, reasoning_preserve: 'auto',
  n_batch: 4096, n_ubatch: 2048, n_gpu_layers: 99, extra_args: '', flash_attn: 'on', parallel: 0, threads: 0,
  kv_host_sparse: 'auto', ubatch_fit_nkv: 'auto', spec_prefill_evict: -1, spec_skip_taps: 'auto', mmproj_lazy_gpu: 'auto',
  moe_cache: 'auto', moe_tail_skip: -1, cpu_moe: 'auto', decode_deadline_ms: -1, loop_count: 0, loop_start: -1, loop_end: -1,
  loop_kv_mode: 'auto', idle_unload_sec: 0, mlock: false, no_mmap: false, samp_temp: '', samp_top_p: '', samp_top_k: '',
  samp_min_p: '', samp_repeat_penalty: '', samp_repeat_last_n: '', samp_presence_penalty: '', samp_frequency_penalty: '',
  samp_dry_multiplier: '', samp_xtc_probability: '', samp_typical_p: '', samp_seed: '', env_disable_graphs: 'auto',
  env_disable_fusion: 'auto', env_dense_f16: 'auto', env_wres_fuse: 'auto', env_moe_shadow_patch: 'auto'
};

/* Same field labels and hot/cold split as ValinorLauncherCore::compute_diff_locked() */
const COLD = {
  model_path: 'Model', draft_path: 'Drafter', vocab_path: 'Draft Vocab', mmproj_path: 'Vision (mmproj)', loop_adapter_path: 'Loop Adapter', loras: 'LoRA Adapters',
  loop_start: 'Loop Start', loop_end: 'Loop End', loop_kv_mode: 'Loop KV Mode', autopilot: 'Autopilot', ple_ram: 'PLE in RAM',
  n_ctx: 'Context (-c)', cache_disk_mib: 'KV Disk Cache', cache_ram: 'Cache RAM', kv_type_k: 'KV Cache K', kv_type_v: 'KV Cache V',
  topology: 'Topology', host: 'Host', port: 'Port', n_batch: 'Batch (-b)', n_ubatch: 'UBatch (-ub)', n_gpu_layers: 'GPU Layers',
  extra_args: 'Extra Args', flash_attn: 'Flash Attention', parallel: 'Parallel Slots', threads: 'CPU Threads', kv_host_sparse: 'Host Sparse KV',
  ubatch_fit_nkv: 'Dynamic UBatch', spec_prefill_evict: 'Spec Prefill Evict', spec_skip_taps: 'Skip Prefill Taps', mmproj_lazy_gpu: 'Lazy Vision GPU',
  moe_cache: 'MoE Cache Mode', moe_tail_skip: 'MoE Tail Skip', cpu_moe: 'CPU MoE', mlock: 'mlock', no_mmap: 'no-mmap'
};
const HOT = {
  reasoning: 'Thinking', reasoning_effort: 'Reasoning Level', reasoning_budget: 'Thinking Budget', reasoning_preserve: 'Preserve Thinking',
  decode_deadline_ms: 'Decode Deadline', loop_count: 'Loop Count', idle_unload_sec: 'Idle Unload TTL', samp_temp: 'Temperature', samp_top_p: 'Top-P',
  samp_top_k: 'Top-K', samp_min_p: 'Min-P', samp_repeat_penalty: 'Repeat Penalty', samp_repeat_last_n: 'Repeat Last N',
  samp_presence_penalty: 'Presence Penalty', samp_frequency_penalty: 'Frequency Penalty', samp_dry_multiplier: 'DRY Multiplier',
  samp_xtc_probability: 'XTC Probability', samp_typical_p: 'Typical-P', samp_seed: 'Seed', env_disable_graphs: 'HIP Graphs',
  env_disable_fusion: 'Kernel Fusion', env_dense_f16: 'Dense FP16 WMMA', env_wres_fuse: 'WRES Fusion', env_moe_shadow_patch: 'MoE Shadow Patch'
};

const HW = {
  dual:   { gpus: [{ name: 'AMD Radeon RX 7900 XTX', gib: 24 }, { name: 'AMD Radeon RX 7900 XT', gib: 20 }], ram: 96, fam: 'gfx110X' },
  single: { gpus: [{ name: 'AMD Radeon RX 9070 XT', gib: 16 }], ram: 64, fam: 'gfx120X' }
};

export const SCENARIOS = {
  running:        'Server running, live requests',
  idle:           'Server running, idle with history',
  stopped:        'Stopped, model selected',
  'first-run':    'First run, nothing selected',
  loading:        'Model loading (slow)',
  'big-moe':      'Big MoE: arena, PLE, 2 requests at once',
  'single-gpu':   'Single 16 GB GPU, running',
  'over-vram':    'Too much context for the VRAM (stopped)',
  'over-weights': 'Model itself too big for the VRAM (stopped)',
  'busy-gpu':     'Another app holds most of the VRAM (stopped)',
  'busy-changing': 'Another app takes and frees VRAM every 8 seconds',
  'missing-file': 'Model, drafter and vision files gone from disk',
  'missing-part': 'One part of a split model gone from disk',
  'hot-pending':  'Running with hot-reloadable edits pending',
  'cold-pending': 'Running with restart-required edits pending',
  'kv-offload':   'KV cache about to move to RAM (drag Context to the end)',
  lan:            'Open to the network, requests shown by IP',
  'api-keys':     'Open to the network with API keys, requests shown by name',
  'rocm-missing': 'ROCm missing',
  update:         'Update available',
  'disk-wear':    'High disk write warning',
  error:          'Server crashed on load',
  linux:          'Linux host (memd options visible)'
};

/* ---------------------------------------------------------------- Backend */
export function createBackend(opts = {}) {
  let seed = 7;
  const rnd = () => { seed = (seed * 1664525 + 1013904223) % 4294967296; return seed / 4294967296; };
  const jitter = (v, pct) => v * (1 + (rnd() * 2 - 1) * pct);
  const hhmmss = t => new Date(t).toTimeString().slice(0, 8);

  let S;

  function freshState() {
    const now = Date.now();
    return {
      scenario: 'running', platform: 'windows', hw: HW.dual, now, startAt: now,
      cfg: { ...DEFAULT_CONFIG }, launched: null, launchedEngine: '',
      running: false, phase: 'Stopped', loadUntil: 0, loadMs: 0, traffic: 'none', maxActive: 1, error: '',
      active: [], recent: [], nextTask: 100, nextArrival: now + 900,
      lastPp: 0, lastTg: 0, lastDraft: null, moeHit: 0,
      logs: [], seq: 0,
      hist: { cpu: [], ram: [], arena: [], vram: [], gpu: [], disk_r: [], disk_w: [] }, sample: null, lastSample: 0,
      vramRev: 1, vramPendingUntil: 0, modelsRev: 1, scanUntil: 0, noModels: false,
      rocmOk: true, rocmErr: '', rocmErrKind: '', rocmDl: null,
      update: { checked: true, available: false }, updateDl: null, diskWear: false,
      settings: {
        theme: 'classic', engine_mode: 'classic', rocm_dir: '', scan_dirs: ['D:\\Models', 'C:\\Users\\you\\.lmstudio\\models'],
        update_repo: 'chaples55/valinor-llm', auto_check_updates: true, enable_hot_reload: true, log_collapsed: false,
        memd_socket: '/run/valinor-memd.sock', use_memd: false
      },
      profiles: {}, activeProfile: '',
      keys: [
        { id: 'k1', name: 'Cursor IDE', key: 'val_mock_7Qd2nV9xLr4TzK1p', enabled: true, created_at: '2026-12-11 09:14' },
        { id: 'k2', name: 'Home Assistant', key: 'val_mock_c8WfY3hJm6RbE0sN', enabled: true, created_at: '2026-12-18 21:40' },
        { id: 'k3', name: 'Old laptop', key: 'val_mock_u5GaP2tXq9ZoH7iB', enabled: false, created_at: '2026-10-02 17:05' }
      ],
      requireAuth: false
    };
  }

  /* ---- Derived facts ---- */
  const model = (c = S.cfg) => MODELS.find(m => m.path === c.model_path) || null;
  const allModels = () => (S.noModels ? [] : MODELS);
  const fits = (it, m) => !!m && it.forArch === m.caps.arch && (!it.forPath || m.path.includes(it.forPath));
  const hasDraft = c => !!c.draft_path && c.draft_nmax !== '0';
  const worldSize = c => (c.topology === 1 ? 1 : c.topology === 3 ? 2 : S.hw.gpus.length);
  const eligibility = () => {
    const m = model();
    const ok = !!(m && m.sim.native);
    return {
      eligible: ok, binary_present: true, gpu_supported: true, model_supported: ok, quant_supported: true, addons_supported: true,
      lock_reason: ok ? '' : !m
        ? 'Select a supported GGUF model (Muse-Glimmer-1.5, Nemotron-H / Cascade-3, llama, qwen2, qwen3, or mistral) to unlock Valinor Native (Developer Preview).'
        : "Valinor Native (Developer Preview) currently supports Muse-Glimmer-1.5, Nemotron-H / Cascade-3 (nemotron_h_moe), and Standard Dense (llama, qwen2, qwen3, mistral) on RDNA 3/4 GPUs (selected model is '" + m.caps.arch + "')."
    };
  };
  const effEngine = () => (eligibility().eligible && S.settings.engine_mode === 'native' ? 'valinor-native' : 'llama-classic');
  /* KV cache per GPU in MiB, the same measured figures as common/valinor-kv-estimate.h */
  const BPE = { f16: 2, q8_0: 34 / 32, q6_0: 0.875, q4_0: 18 / 32 };
  const KV = {   // at 262,144 tokens: scales with KV type (1 GPU, 2 GPUs), index and state (scales with context only), fixed (1 GPU, 2 GPUs)
    'muse-glimmer': [1480, 768, 0, 48, 24], nemochonk: [832, 832, 302, 0, 0], nemotron_h_moe: [270, 135, 0, 92, 46], hy_v4_flash: [2780, 2780, 0, 80, 80], qwen4exp: [2080, 1040, 743, 0, 0], qwen38: [2496, 1248, 890, 0, 0]
  };
  function kvRank(c, m, ws, native) {
    const b = (t, dflt) => (t === 'q6_0' && !native ? BPE.q8_0 : BPE[t] || dflt), k = b(c.kv_type_k, BPE.q8_0), v = b(c.kv_type_v, BPE.q4_0), par = Math.max(1, c.parallel);
    const s = Math.max(0.0625, c.n_ctx / 262144), a = m.caps.arch, two = ws > 1 ? 1 : 0, t = KV[a === 'qwen4exp' && m.caps.expert_count >= 512 ? 'qwen38' : a];
    if (!t) { const all = c.n_ctx * m.caps.block_count * clamp(m.caps.embedding_length / 4, 256, 1024) * (k + v) / MIB / ws; return { full: all, sparse: 0 }; }
    const typed = t[two] * s * (a === 'hy_v4_flash' ? k / BPE.q8_0 : (k + v) / 1.625), idx = t[2] ? t[2] * s + (par - 1) * 64 : 0;
    return { full: typed + idx + t[3 + two] * par, sparse: t[2] ? typed : 0 };          // only models with an index part can offload the sparse KV
  }

  /* MiB of KV cache that goes to system RAM, all GPUs together, by the rules in valinor-autopilot.cpp */
  function hostKvMib(c, m, ws) {
    const want = c.kv_host_sparse, kv = kvRank(c, m, ws, false);
    if (want === 'off') return 0;
    if (!kv.sparse) return want === 'on' && !m.sim.expert ? (kv.full - 1) * ws : 0;      // dense models move all of it, but only when told to
    const host = kv.sparse * ws;
    if (want === 'on') return host;
    const plain = kvRank({ ...c, kv_type_k: 'q8_0', kv_type_v: 'q4_0' }, m, ws, false).sparse, saved = plain, minFree = Math.min(...S.hw.gpus.map(g => g.gib)) * 1024 - 700, draft = hasDraft(c) ? 1254 : 0;
    const post = Math.max(1024, minFree - m.sim.dense * 1024 * (ws > 1 ? 0.6 : 1) - draft), avail = S.hw.ram * 1024 - 11800;
    const affords = avail >= m.sim.expert * 1024 + plain * ws + clamp(avail * 0.1, 2048, 10240) + 2048, bigPair = ws > 1 && c.topology !== 3 && minFree >= 18432;
    const auto = bigPair ? saved >= 3584 && saved >= 0.22 * post : c.n_ctx > 262144 || (saved >= 1536 && saved >= 0.14 * post);
    return affords && auto ? host : 0;
  }

  /* VRAM that other apps use on GPU i */
  const otherMib = i => (S.scenario === 'busy-gpu' && i === 0 ? 11200 : S.scenario === 'busy-changing' && i === 0 ? (Math.floor(S.now / 8000) % 2 ? 11200 : 780) : 780 - i * 420);
  /* a running server keeps the estimate it was started with until a change needs a restart */
  function shownEstimate() { return S.running && S.launchedEst && !diff().requires_restart ? S.launchedEst : vramEstimate(); }
  function vramEstimate(c = S.cfg) {
    const m = model(c);
    const zero = { available: false, pending: false, fits: true, source: 'classic-plan', total_vram_mib: 0, budget_vram_mib: 0, gpu_total_mib: 0, idle_budget_mib: 0, other_vram_mib: 0, weights_mib: 0, kv_mib: 0, kv_host_mib: 0, scratch_mib: 0, dynamic_mib: 0, vision_mib: 0, world_size: 1, host_stream_ffn_layers: 0, host_embed: false, kv_host_sparse: false, mmproj_lazy_gpu: false, has_mmproj: false, arena_mode: '', summary: '' };
    if (!m) return zero;
    const ws = worldSize(c), gpuMib = Math.min(...S.hw.gpus.map(g => g.gib)) * 1024, idle = Math.round(gpuMib * 0.955), budget = Math.max(1, Math.min(idle, gpuMib - otherMib(0)));
    const weightsAll = m.sim.dense * 1024 / ws * clamp(c.n_gpu_layers / 99, 0, 1);
    const host = hostKvMib(c, m, ws), kvHost = host > 0, kv = kvRank(c, m, ws, effEngine() === 'valinor-native').full - host / ws;
    const scratch = 420 + c.n_ubatch * 0.32;
    const lazy = c.mmproj_lazy_gpu !== 'off';
    const vision = c.mmproj_path && !lazy ? 1720 : 0;
    const draft = hasDraft(c) ? 780 / ws : 0;
    const fixed = weightsAll + kv + scratch + vision + draft;
    const expertMib = m.sim.expert * 1024 / ws;
    const pool = expertMib ? Math.min(expertMib, Math.max(0, budget * 0.94 - fixed)) : 0;
    const total = fixed + pool, ok = total <= budget * 1.0 && (!expertMib || pool > 900);
    return {
      available: true, pending: S.now < S.vramPendingUntil, fits: ok, source: effEngine() === 'valinor-native' ? 'native-dry-run' : 'classic-plan',
      total_vram_mib: Math.round(total), budget_vram_mib: budget, gpu_total_mib: gpuMib, idle_budget_mib: idle, other_vram_mib: otherMib(0), weights_mib: Math.round(weightsAll), kv_mib: Math.round(kv), kv_host_mib: Math.round(host),
      scratch_mib: Math.round(scratch), dynamic_mib: Math.round(draft + pool), vision_mib: vision, world_size: ws, host_stream_ffn_layers: 0,
      host_embed: false, kv_host_sparse: kvHost, mmproj_lazy_gpu: lazy, has_mmproj: !!c.mmproj_path, arena_mode: m.sim.expert ? 'WIN_ARENA' : '',
      summary: ok ? '' : 'Needs ' + (total / 1024).toFixed(1) + ' GiB per GPU but only ' + (budget / 1024).toFixed(1) + ' GiB is usable. Lower Context, use smaller KV types, or pick a smaller quant.'
    };
  }

  function planSummary() {
    if (!S.rocmOk) return 'ROCm runtime not detected — auto-download AMD ROCm 10.2 or select a ROCm folder to enable launch.';
    const m = model(), c = S.cfg;
    const n = S.keys.filter(k => k.enabled).length;
    const auth = S.requireAuth && n ? ' | API Auth: ' + n + (n === 1 ? ' key' : ' keys') : '';
    if (!m) return 'Select a local GGUF model (from dropdown or Browse) to compute hardware-safe defaults.' + auth;
    if (!c.autopilot) return 'Generic Plan: Autopilot disabled' + auth;
    const topo = c.topology === 3 ? 'Same-GPU TP=2 (diag)' : worldSize(c) > 1 ? 'Dual-GPU TP=2 (54/46)' : 'Single-GPU (HIP=0)';
    let s = 'Safe Plan: ' + topo + ' | ' + m.caps.arch + ' (exp ' + Math.round(m.sim.expert) + 'G' + (m.sim.ple ? ', ple ' + Math.round(m.sim.ple) + 'G' : '') + ', dense ' + Math.round(m.sim.dense) + 'G)';
    s += ' | ' + (m.sim.expert > 40 ? 'WIN_ARENA (margin 6144 MiB)' : 'WIN_PAGE_CACHE (margin 3584 MiB)');
    if (m.sim.ple) s += ' | PLE=' + (c.ple_ram === 1 ? 'RAM' : 'disk');
    if (hasDraft(c)) s += ' | draft=dflash';
    if (vramEstimate().kv_host_sparse) s += ' | kv-host';
    if (c.mmproj_path) s += ' | mmproj=lazy';
    return s + auth;
  }

  function diff() {
    const d = { has_changes: false, can_hot_reload: false, requires_restart: false, hot_fields: [], cold_fields: [] };
    if (!S.running || !S.launched) return d;
    const a = S.launched, b = S.cfg;
    if (S.launchedEngine !== effEngine()) d.cold_fields.push('Inference Engine');
    for (const k in COLD) {
      const changed = k === 'loras' ? JSON.stringify(a[k] || []) !== JSON.stringify(b[k] || []) : a[k] !== b[k];
      if (changed) d.cold_fields.push(COLD[k]);
    }
    if (a.draft_nmax !== b.draft_nmax) {
      const want = Number(b.draft_nmax);
      (a.draft_path && (b.draft_nmax === 'Auto' || (want >= 0 && want <= 7)) ? d.hot_fields : d.cold_fields).push('Draft n_max');
    }
    for (const k in HOT) if (String(a[k]).trim() !== String(b[k]).trim()) d.hot_fields.push(HOT[k]);
    d.has_changes = d.hot_fields.length + d.cold_fields.length > 0;
    d.requires_restart = d.cold_fields.length > 0;
    d.can_hot_reload = S.settings.enable_hot_reload && d.hot_fields.length > 0 && !d.requires_restart;
    return d;
  }

  function cli() {
    const c = S.cfg, native = effEngine() === 'valinor-native', win = S.platform === 'windows';
    const exe = win ? 'C:\\Program Files\\Valinor\\bin\\' + (native ? 'valinor-server.exe' : 'llama-server.exe') : '/opt/valinor/bin/' + (native ? 'valinor-server' : 'llama-server');
    const a = [];
    const add = (...x) => a.push(...x.map(String));
    if (c.model_path) add('-m', c.model_path);
    if (c.draft_path === '__model_default__') add('--spec-type', 'draft-mtp'); else if (c.draft_path) add('-md', c.draft_path);
    if (c.vocab_path && c.vocab_path !== '__model_default__') add('--spec-draft-vocab', c.vocab_path);
    if (c.mmproj_path && c.mmproj_path !== '__model_default__') add('--mmproj', c.mmproj_path);
    const usedIds = new Set();
    for (const l of (c.loras || [])) {
      if (!l || !l.enabled || !l.path) continue;
      let baseId = String(l.id || '').replace(/[^a-zA-Z0-9_-]/g, '') || 'lora', id = baseId, n = 2;
      while (usedIds.has(id)) id = baseId + '-' + n++;
      usedIds.add(id);
      const sc = isFinite(Number(l.scale)) ? clamp(Number(l.scale), 0, 100) : 1.0;
      const scStr = String(Number(sc.toFixed(4)));
      if (native) {
        add('--lora', id + '=' + l.path + (Math.abs(sc - 1.0) >= 1e-6 ? ':' + scStr : ''));
        if (l.default_on) add('--lora-default', id);
      } else if (l.default_on) {
        if (Math.abs(sc - 1.0) >= 1e-6) add('--lora-scaled', l.path + ':' + scStr);
        else add('--lora', l.path);
      }
    }
    add('-c', c.n_ctx, '-b', c.n_batch, '-ub', c.n_ubatch, '-ngl', c.n_gpu_layers, '-fa', c.flash_attn);
    if (c.kv_type_k !== 'auto') add('-ctk', c.kv_type_k);
    if (c.kv_type_v !== 'auto') add('-ctv', c.kv_type_v);
    add('--cache-ram', c.cache_ram);
    if (native) add('--cache-disk', c.cache_disk_mib);
    if (c.draft_nmax !== 'Auto') add('--spec-draft-n-max', c.draft_nmax);
    if (c.parallel) add('-np', c.parallel);
    if (c.threads) add('-t', c.threads);
    if (c.reasoning !== 'auto') add('--reasoning', c.reasoning);
    if (c.reasoning_effort !== 'default') add('--reasoning-effort', c.reasoning_effort);
    if (c.reasoning_budget !== -1) add('--reasoning-budget', c.reasoning_budget);
    for (const [k, f] of Object.entries({ samp_temp: '--temp', samp_top_p: '--top-p', samp_top_k: '--top-k', samp_min_p: '--min-p', samp_repeat_penalty: '--repeat-penalty', samp_repeat_last_n: '--repeat-last-n', samp_presence_penalty: '--presence-penalty', samp_frequency_penalty: '--frequency-penalty', samp_dry_multiplier: '--dry-multiplier', samp_xtc_probability: '--xtc-probability', samp_typical_p: '--typical', samp_seed: '--seed' })) if (String(c[k]).trim()) add(f, c[k]);
    if (c.mlock) add('--mlock');
    if (c.no_mmap) add('--no-mmap');
    add('--host', c.host, '--port', c.port);
    if (S.requireAuth) add('--api-key-file', 'C:\\Users\\you\\AppData\\Roaming\\Valinor\\api-keys.active.txt');
    if (c.extra_args.trim()) add(...c.extra_args.trim().split(/\s+/));
    const q = s => (/[\s"]/.test(s) ? '"' + s + '"' : s);
    const env = { VALINOR_AUTO: c.autopilot ? '1' : '0', ...(S.settings.enable_hot_reload ? { VALINOR_DEV_RECONFIGURE: '1' } : {}) };
    const pre = Object.entries(env).map(([k, v]) => (win ? '$env:' + k + '="' + v + '"; ' : k + '=' + v + ' ')).join('');
    return { cli: pre + (win ? '& ' : '') + q(exe) + ' ' + a.map(q).join(' '), server_exe: exe, args: a };
  }

  /* ---- Logs & lifecycle ---- */
  function log(text) {
    S.logs.push({ seq: ++S.seq, text });
    if (S.logs.length > 2000) S.logs.shift();
  }

  function setPhase() {
    if (!S.running) return;
    if (S.loadUntil) S.phase = 'Loading Model...';
    else if (S.active.some(r => r.phase === 'decode')) S.phase = 'Decoding';
    else if (S.active.length) S.phase = 'Prefilling';
    else S.phase = 'Ready (Idle)';
  }

  function start(loadMs, quiet) {
    const m = model();
    if (!S.rocmOk) return { ok: false, error: 'AMD ROCm runtime not detected.' };
    if (S.running) return { ok: false, error: 'Server is already running.' };
    if (!m) return { ok: false, error: 'Select a model first.' };
    S.launchedEst = vramEstimate();
    S.running = true; S.error = ''; S.active = []; S.launched = JSON.parse(JSON.stringify(S.cfg)); S.launchedEngine = effEngine();
    S.loadMs = loadMs ?? 2600 + m.gib * 28; S.loadUntil = S.now + S.loadMs; S.lastPp = 0; S.lastTg = 0; S.lastDraft = null; S.moeHit = 0;
    if (!quiet || !S.logs.length) {
      log('[valinor-launcher] starting ' + base(cli().server_exe));
      log('[valinor-auto] plan: ' + (worldSize(S.cfg) > 1 ? 'dual-GPU TP=2 (ROCm0 54% / ROCm1 46%)' : 'single-GPU (ROCm0)') + ', host=' + (m.sim.expert > 40 ? 'WIN_ARENA (margin 6144 MiB)' : 'WIN_PAGE_CACHE (margin 3584 MiB)'));
      S.hw.gpus.forEach((g, i) => log('ggml_hip_init: ROCm' + i + ' = ' + g.name + ' (' + g.gib * 1024 + ' MiB)'));
      log('llama_model_loader: loaded meta data with 47 key-value pairs and 1129 tensors from ' + m.path);
      log('llama_model_loader: - kv   0: general.architecture str = ' + m.caps.arch);
      log('llama_model_loader: - kv   1: general.name str = ' + m.caps.model_name);
    }
    setPhase();
    return { ok: true };
  }
  function finishLoad() {
    const m = model(S.launched), c = S.launched;
    S.loadUntil = 0;
    if (m.sim.expert > 40) log('[moe-cache] CUDA0 arena (Win Direct I/O): 812 slots (' + Math.round(arenaMib()) + ' MiB committed) in 3.41 s');
    log('llama_context: n_ctx = ' + c.n_ctx + ', n_batch = ' + c.n_batch + ', n_ubatch = ' + c.n_ubatch + ', kv = ' + c.kv_type_k + '/' + c.kv_type_v);
    if (hasDraft(c)) log('common_speculative_init: draft type = dflash, n_max = ' + c.draft_nmax);
    log('srv  load_model: model loaded in ' + (S.loadMs / 1000).toFixed(2) + ' s');
    log('main: server is listening on http://' + c.host + ':' + c.port);
    S.nextArrival = S.now + 1200;
  }
  function stop() {
    if (!S.running) return { ok: true };
    log('[valinor-launcher] stopping server (task tree closed)');
    S.running = false; S.phase = 'Stopped'; S.loadUntil = 0; S.active = []; S.launched = null; S.launchedEst = null; S.vramRev++; S.launchedEngine = '';
    S.lastPp = 0; S.lastTg = 0; S.lastDraft = null; S.moeHit = 0;
    return { ok: true };
  }
  const arenaMib = () => { const m = model(S.launched || S.cfg); return m && m.sim.expert > 40 ? Math.min(m.sim.expert * 1024 * 0.86, S.hw.ram * 1024 * 0.62) : 0; };

  /* ---- Request simulation ---- */
  /* As reported by the server's monitor: the address, a host name if one resolves, and the API key's name if one was used */
  const DEVICES = [['192.168.1.24', 'desk-pc'], ['192.168.1.31', 'homeassistant'], ['127.0.0.1', ''], ['192.168.1.57', '']];
  function sender(c) {
    const keys = S.requireAuth ? S.keys.filter(k => k.enabled) : [], i = Math.floor(rnd() * 4), d = /^(127\.|localhost)/.test(c.host) ? ['127.0.0.1', ''] : DEVICES[keys.length ? i % Math.min(2, keys.length) : i];
    return { client_ip: d[0], client_name: d[1], api_key_name: keys.length ? keys[i % keys.length].name : '' };
  }
  function newRequest(at) {
    const m = model(S.launched), c = S.launched;
    const total = Math.round(Math.exp(5 + rnd() * 5.2)); // ~150 .. 27k tokens
    const vision = !!c.mmproj_path && rnd() < 0.35;
    const speedup = hasDraft(c) ? m.sim.tgD : m.sim.tg;
    const r = {
      timestamp: hhmmss(at), task_id: S.nextTask++, slot_id: S.active.length, phase: 'prefill', started: at, prompt_total: total, prompt_f: 0,
      pp: jitter(m.sim.pp * clamp(0.45 + total / 6000, 0.45, 1), 0.12), tg: jitter(speedup, 0.14), gen_f: 0, gen_target: Math.round(60 + rnd() * rnd() * 1900),
      ...sender(c), vision_images: vision ? 1 + Math.floor(rnd() * 3) : 0, draft: hasDraft(c) ? { pct: jitter(68, 0.2), mean: jitter(3.4, 0.25) } : null
    };
    S.active.push(r);
    return r;
  }
  function doneRow(r, at) {
    return {
      timestamp: hhmmss(at), prompt_tokens: r.prompt_total, pp_tps: round(r.pp, 1), gen_tokens: r.gen_target, tg_tps: round(r.tg, 1),
      total_ms: round((r.prompt_total / r.pp + r.gen_target / r.tg) * 1000, 1), has_draft: !!r.draft, draft_acc_pct: r.draft ? round(clamp(r.draft.pct, 0, 97), 1) : 0,
      client_ip: r.client_ip, client_name: r.client_name, api_key_name: r.api_key_name, draft_mean_len: r.draft ? round(r.draft.mean, 2) : 0, has_vision: r.vision_images > 0, vision_images: r.vision_images
    };
  }
  function finishRequest(r) {
    const d = doneRow(r, S.now), id = 'slot print_timing: id  ' + r.slot_id + ' | task ' + r.task_id + ' | ';
    S.recent.unshift(d);
    if (S.recent.length > 80) S.recent.pop();
    S.lastTg = d.tg_tps; S.lastPp = d.pp_tps;
    if (r.draft) S.lastDraft = { pct: d.draft_acc_pct, mean: d.draft_mean_len };
    log(id + 'prompt eval time = ' + (r.prompt_total / r.pp * 1000).toFixed(2).padStart(9) + ' ms / ' + String(r.prompt_total).padStart(5) + ' tokens (' + (1000 / r.pp).toFixed(2).padStart(8) + ' ms per token, ' + r.pp.toFixed(2).padStart(8) + ' tokens per second)');
    log(id + '       eval time = ' + (r.gen_target / r.tg * 1000).toFixed(2).padStart(9) + ' ms / ' + String(r.gen_target).padStart(5) + ' tokens (' + (1000 / r.tg).toFixed(2).padStart(8) + ' ms per token, ' + r.tg.toFixed(2).padStart(8) + ' tokens per second)');
    if (r.draft) log(id + 'draft acceptance = ' + (d.draft_acc_pct / 100).toFixed(5) + ', mean len = ' + d.draft_mean_len.toFixed(2));
    log('slot      release: id  ' + r.slot_id + ' | task ' + r.task_id + ' | stop processing: n_past = ' + (r.prompt_total + r.gen_target) + ', truncated = 0');
  }
  function seedHistory(n) {
    let at = S.now - 20000;
    for (let i = 0; i < n; i++) {
      const r = newRequest(at);
      S.active.pop();
      S.recent.push(doneRow(r, at));
      at -= 20000 + rnd() * 140000;
    }
    const d = S.recent[0];
    if (d) { S.lastTg = d.tg_tps; S.lastPp = d.pp_tps; if (d.has_draft) S.lastDraft = { pct: d.draft_acc_pct, mean: d.draft_mean_len }; }
  }

  function step(dt) {
    if (S.running) {
      if (S.loadUntil) {
        if (S.now >= S.loadUntil) finishLoad();
      } else {
        if (S.traffic === 'live' && S.now >= S.nextArrival && S.active.length < S.maxActive) {
          const r = newRequest(S.now);
          log('slot launch_slot_: id  ' + r.slot_id + ' | task ' + r.task_id + ' | processing task, is_child = 0' + (r.vision_images ? ', vision_images = ' + r.vision_images : ''));
        }
        for (const r of [...S.active]) {
          if (r.phase === 'prefill') {
            r.prompt_f += r.pp * dt;
            if (r.prompt_f >= r.prompt_total) { r.prompt_f = r.prompt_total; r.phase = 'decode'; S.lastPp = r.pp; }
          } else {
            r.gen_f += jitter(r.tg, 0.08) * dt;
            if (r.gen_f >= r.gen_target) {
              S.active = S.active.filter(x => x !== r);
              finishRequest(r);
              S.nextArrival = S.now + 700 + rnd() * 4200;
            }
          }
        }
        if (model(S.launched).sim.expert) S.moeHit = clamp((S.moeHit || 88) + (rnd() - 0.45) * 1.4, 82, 99.2);
      }
      setPhase();
    }
    if (S.rocmDl) {
      const d = S.rocmDl;
      d.done = Math.min(d.total, d.done + d.total * dt / 14);
      if (d.done >= d.total) { S.rocmDl = { finished: true }; S.rocmOk = true; S.rocmErr = ''; S.rocmErrKind = ''; }
    }
    if (S.updateDl) {
      const d = S.updateDl;
      d.done = Math.min(d.total, d.done + d.total * dt / 12);
      if (d.done >= d.total) {
        d.after = (d.after || 0) + dt;
        if (d.after > 3) { S.updateDl = null; S.update = { checked: true, available: false, applied: true }; }
      }
    }
    if (S.now - S.lastSample >= 1000) sample();
  }

  function sample() {
    S.lastSample = S.now;
    if (S.otherSeen !== otherMib(0)) { S.otherSeen = otherMib(0); S.vramRev++; }
    const busyD = S.active.some(r => r.phase === 'decode'), busyP = S.active.some(r => r.phase === 'prefill'), loading = !!S.loadUntil;
    const m = S.running ? model(S.launched) : null, est = m ? S.launchedEst || vramEstimate(S.launched) : null; // hardware use follows the running config, not pending edits
    const loadF = loading ? 1 - (S.loadUntil - S.now) / S.loadMs : 1;
    const ramTot = S.hw.ram * 1024;
    const arena = m && !loading ? arenaMib() : 0;
    const hostKv = m ? hostKvMib(S.launched, m, worldSize(S.launched)) : 0;
    const engine = m ? ((m.sim.expert ? (arena || m.sim.expert * 1024 * 0.55) + 2600 : 1900) + hostKv) * loadF : 0;
    const ramUsed = clamp(11800 + engine + (rnd() - 0.5) * 240, 0, ramTot * 0.97);
    const cpu = clamp(jitter(loading ? 44 : busyP ? 31 : busyD ? (m.sim.expert > 40 ? 52 : 19) : 4, 0.3), 1, 99);
    const gpus = S.hw.gpus.map((g, i) => {
      const used = i < worldSize(S.launched || S.cfg) && est ? (est.total_vram_mib * loadF) + otherMib(i) : otherMib(i);
      const util = !S.running ? 1 + rnd() * 3 : loading ? 8 + rnd() * 14 : busyP ? 92 + rnd() * 7 : busyD ? 74 + rnd() * 18 : rnd() * 3;
      const u = clamp(used, 200, g.gib * 1024 * 0.985);
      return { name: g.name, vram_used_mib: Math.round(u), vram_total_mib: g.gib * 1024, other_vram_mib: otherMib(i), vram_pct: round(u / (g.gib * 1024) * 100), gpu_util_pct: i < worldSize(S.launched || S.cfg) ? round(util) : round(rnd() * 2), is_discrete: true, is_amd: true };
    });
    gpus.push({ name: 'AMD Radeon(TM) Graphics', vram_used_mib: 210, vram_total_mib: 512, other_vram_mib: 210, vram_pct: 41, gpu_util_pct: 2, is_discrete: false, is_amd: true });
    const dr = (loading ? jitter(3.1e9, 0.2) : m && m.sim.expert > 40 && (busyP || busyD) ? jitter(6.4e8, 0.5) : rnd() * 1.6e6);
    const dw = S.diskWear ? jitter(1.35e8, 0.2) : rnd() < 0.15 ? rnd() * 9e6 : rnd() * 7e5;
    S.sample = {
      cpu_pct: round(cpu), ram_used_mib: Math.round(ramUsed), ram_total_mib: ramTot, ram_avail_mib: Math.round(ramTot - ramUsed), ram_pct: round(ramUsed / ramTot * 100),
      engine_ram_mib: Math.round(engine), has_disk: true, disk_read_bps: Math.round(dr), disk_write_bps: Math.round(dw), disk_hot_write_dev: S.diskWear ? 'C:' : '',
      disk_hot_write_bps: S.diskWear ? Math.round(dw) : 0, has_gpu: true, gpus
    };
    const push = (k, v) => { S.hist[k].push(round(v)); if (S.hist[k].length > 90) S.hist[k].shift(); };
    push('cpu', cpu); push('ram', ramUsed / ramTot * 100); push('arena', arena / ramTot * 100); push('vram', gpus[0].vram_pct); push('gpu', gpus[0].gpu_util_pct);
    push('disk_r', dr / 1e6); push('disk_w', dw / 1e6);
  }

  function advance() {
    const real = Date.now();
    let gap = Math.min(real - S.now, 120000);
    if (real - S.now > gap) S.now = real - gap;
    while (gap > 0) { const ms = Math.min(gap, 200); S.now += ms; gap -= ms; step(ms / 1000); }
  }

  /* ---- Scenarios ---- */
  function useModel(i, extra = {}) {
    const m = MODELS[i], d = DRAFTERS.find(x => fits(x, m)), v = MMPROJS.find(x => fits(x, m));
    Object.assign(S.cfg, { model_path: m.path, draft_path: d ? d.path : '', mmproj_path: v ? v.path : '', vocab_path: VOCABS.some(x => fits(x, m)) ? '__model_default__' : '' }, extra);
  }
  function setScenario(name) {
    const keepSettings = S && S.settings;
    S = freshState();
    if (keepSettings) S.settings.theme = keepSettings.theme;
    if (!SCENARIOS[name]) name = 'running';
    S.scenario = name;
    const back = 95000; // pre-roll so charts and logs are populated on first paint
    useModel(1);
    S.profiles['Coding · Qwen4 35B'] = { ...S.cfg };
    useModel(0); S.profiles['Vision chat · Muse 30B'] = { ...S.cfg };
    useModel(4, { n_ctx: 131072 }); S.profiles['Long context · Qwen3.8 125B'] = { ...S.cfg };
    S.cfg = { ...DEFAULT_CONFIG };
    useModel(0); S.activeProfile = 'Vision chat · Muse 30B';

    const run = (traffic, maxActive = 1) => { S.now -= back; S.lastSample = S.now; S.traffic = 'none'; start(1500); S.now += 1600; step(0); seedHistory(name === 'idle' ? 58 : 34); S.traffic = traffic; S.maxActive = maxActive; };
    switch (name) {
      case 'idle': run('none'); break;
      case 'first-run': S.cfg = { ...DEFAULT_CONFIG }; S.activeProfile = ''; S.profiles = {}; S.keys = []; break;
      case 'stopped': break;
      case 'loading': useModel(4, { n_ctx: 131072 }); S.activeProfile = 'Long context · Qwen3.8 125B'; start(45000); break;
      case 'big-moe': useModel(4, { n_ctx: 131072, parallel: 2 }); S.activeProfile = 'Long context · Qwen3.8 125B'; run('live', 2); break;
      case 'single-gpu': S.hw = HW.single; useModel(1); S.activeProfile = 'Coding · Qwen4 35B'; run('live'); break;
      case 'busy-gpu': case 'busy-changing': S.hw = HW.single; useModel(6); S.activeProfile = ''; break;
      case 'missing-file': case 'missing-part': {
        const dir = 'C:\\Users\\you\\.cache\\huggingface\\hub\\models--unsloth--Qwen4-35B-A3B-GGUF\\snapshots\\3260a77d\\', all = name === 'missing-file';
        S.hw = HW.single; S.activeProfile = 'Coding · Qwen4 35B';
        Object.assign(S.cfg, { model_path: dir + 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf', draft_path: all ? dir + 'dflash-Qwen4-35B-A3B-Q8_0.gguf' : '', mmproj_path: all ? dir + 'mmproj-BF16.gguf' : '', n_ctx: 524288, kv_host_sparse: 'on' });
        S.gone = { [S.cfg.model_path]: 'Qwen4-35B-A3B-UD-Q4_K_XL-0000' + (all ? 1 : 2) + '-of-00002.gguf', [S.cfg.draft_path]: 'dflash-Qwen4-35B-A3B-Q8_0.gguf', [S.cfg.mmproj_path]: 'mmproj-BF16.gguf' };
        break;
      }
      case 'over-weights': S.hw = HW.single; S.activeProfile = ''; break;
      case 'over-vram': S.hw = HW.single; useModel(1); S.cfg.n_ctx = 1048576; S.cfg.kv_host_sparse = 'off'; S.cfg.kv_type_k = 'f16'; S.cfg.kv_type_v = 'f16'; S.activeProfile = ''; break;
      case 'kv-offload': useModel(1, { n_ctx: 786432 }); S.activeProfile = ''; break;
      case 'lan': S.cfg.host = '0.0.0.0'; run('live'); break;
      case 'api-keys': S.cfg.host = '0.0.0.0'; S.requireAuth = true; run('live'); break;
      case 'hot-pending': run('live'); S.cfg.samp_temp = '0.35'; S.cfg.reasoning = 'off'; break;
      case 'cold-pending': run('live'); S.cfg.n_ctx = 131072; S.cfg.kv_type_v = 'q8_0'; break;
      case 'rocm-missing': S.rocmOk = false; S.rocmErr = 'AMD ROCm runtime not detected. amdhip64_7.dll was not found on PATH or in any known ROCm folder.'; S.rocmErrKind = 'rocm'; break;
      case 'update': run('live'); S.update = { checked: true, available: true }; break;
      case 'disk-wear': useModel(5, { n_ctx: 131072 }); S.activeProfile = ''; S.diskWear = true; run('live'); break;
      case 'error': S.phase = 'Error'; S.error = 'OutOfMemory allocating KV cache'; log('[valinor-launcher] starting llama-server.exe'); log('ggml_hip_buffer_type_alloc_buffer: allocating 9216.00 MiB failed: out of memory'); log('llama_init_from_model: failed to initialize the context: failed to allocate buffer for kv cache'); log('srv  load_model: model load failed: OutOfMemory allocating KV cache'); log('[valinor-launcher] server exited with code 1'); break;
      case 'linux': S.platform = 'linux'; run('live'); break;
      default: run('live');
    }
    if (!S.sample) { S.now -= back; S.lastSample = S.now; const lu = S.loadUntil; if (lu) S.loadUntil = 0; const wasRunning = S.running; if (lu) S.running = false; advance(); if (lu) { S.running = wasRunning; S.loadUntil = S.now + S.loadMs; setPhase(); } }
    if (name === 'error') S.phase = 'Error';
    advance();
    return name;
  }

  /* ---- JSON snapshots ---- */
  const upState = d => (!d ? { phase: 'idle', message: '', downloaded_bytes: 0, total_bytes: 0, speed_bps: 0 }
    : d.finished ? { phase: 'done', message: 'ROCm 10.2 installed.', downloaded_bytes: 0, total_bytes: 0, speed_bps: 0 }
    : { phase: d.done >= d.total ? 'applying' : 'downloading', message: d.done >= d.total ? d.applyMsg : d.msg, downloaded_bytes: Math.round(d.done), total_bytes: d.total, speed_bps: d.done >= d.total ? 0 : jitter(d.total / 13, 0.15) });
  const akSummary = () => {
    const n = S.keys.filter(k => k.enabled).length;
    return { require_auth: S.requireAuth, auth_active: S.requireAuth && n > 0, active_count: n, total_count: S.keys.length, active_file_path: 'C:\\Users\\you\\AppData\\Roaming\\Valinor\\api-keys.active.txt' };
  };
  const apiKeys = () => ({ ...akSummary(), keys: S.keys.map(k => ({ ...k, masked_key: k.key.slice(0, 8) + '…' + k.key.slice(-4) })) });
  const activeEngine = () => (S.running ? S.launchedEngine : effEngine());
  const listening = () => (S.running && !S.loadUntil ? 'http://' + S.launched.host + ':' + S.launched.port : '');

  function state() {
    const m = model();
    const vocab = m && S.cfg.draft_path && S.cfg.draft_path !== '__model_default__' ? VOCABS.find(v => fits(v, m)) : null;
    const discrete = S.hw.gpus.map(g => g.name + ' (' + g.gib + ' GiB)').join(' + ');
    return {
      platform: S.platform, build: { commit: 'ad56f27d5c1e4b7aa0', short_commit: 'ad56f27d5', date: '2026-12-29T18:22:41Z', asset_key: 'windows-x64-rocm' },
      rocm: { available: S.rocmOk, detected_dir: S.rocmOk ? 'C:\\Program Files\\AMD\\ROCm\\10.2' : '', error: S.rocmErr, error_kind: S.rocmErrKind, gpu_family: S.hw.fam, download_state: upState(S.rocmDl) },
      hw_banner: discrete + ' · ' + S.hw.ram + ' GiB RAM', plan_summary: planSummary(), vram_estimate: shownEstimate(), vram_estimate_revision: S.vramRev,
      plan_has_ple: !!(m && m.caps.has_ple_hint), server_running: S.running, phase: S.phase, listening_url: listening(),
      engine_mode: S.settings.engine_mode, effective_engine: effEngine(), active_engine: activeEngine(), active_loop_count: 0, active_model_loaded: S.running && !S.loadUntil,
      native_eligibility: eligibility(), config: { ...S.cfg, kv_preset: S.cfg.kv_type_k + ' / ' + S.cfg.kv_type_v }, model_caps: m ? m.caps : caps({ probed: false }),
      missing_files: Object.fromEntries(['model_path', 'draft_path', 'vocab_path', 'mmproj_path'].filter(k => S.cfg[k] && (S.gone || {})[S.cfg[k]]).map(k => [k, S.gone[S.cfg[k]]])),
      default_vocab_path: vocab ? vocab.path : '', active_profile: S.activeProfile, profiles: Object.keys(S.profiles).sort((a, b) => a.toLowerCase().localeCompare(b.toLowerCase())),
      api_keys: akSummary(), diff: diff()
    };
  }

  function telemetry() {
    const live = S.active[0], dec = S.active.filter(r => r.phase === 'decode'), pre = S.active.filter(r => r.phase === 'prefill');
    const lm = S.running && !S.loadUntil ? model(S.launched) : null, arena = lm ? arenaMib() : 0;
    const vis = S.active.reduce((n, r) => n + r.vision_images, 0);
    return {
      server_running: S.running, phase: S.phase, listening_url: listening(), active_engine: activeEngine(), last_error: S.error,
      models_revision: S.modelsRev, models_scanning: S.now < S.scanUntil, vram_estimate: shownEstimate(), vram_estimate_revision: S.vramRev,
      inference: {
        current_pp_tps: pre.length ? round(jitter(pre[0].pp, 0.03)) : round(S.lastPp), current_tg_tps: dec.length ? round(dec.reduce((n, r) => n + jitter(r.tg, 0.05), 0)) : round(S.lastTg),
        is_live_pp: pre.length > 0, is_live_tg: dec.length > 0, live_gen_tokens: dec.length ? Math.round(dec[0].gen_f) : 0, live_prompt_tokens: live ? Math.round(live.prompt_f) : 0,
        live_prompt_progress: pre.length ? pre[0].prompt_f / pre[0].prompt_total : 0, is_live_vision: vis > 0, live_vision_images: vis,
        has_draft_stats: !!S.lastDraft, last_draft_acc_pct: S.lastDraft ? S.lastDraft.pct : 0, last_draft_mean_len: S.lastDraft ? S.lastDraft.mean : 0,
        has_moe_stats: !!(lm && lm.sim.expert), moe_hit_pct: lm && lm.sim.expert ? round(S.moeHit) : 0, moe_pool_used: lm && lm.sim.expert ? 2321 : 0, moe_pool_cap: lm && lm.sim.expert ? 2869 : 0,
        has_arena_info: arena > 0, arena_alloc_mib: Math.round(arena), arena_used_mib: Math.round(arena * 0.81), arena_pinned_mib: Math.round(arena * 0.66), pinned_experts_mib: Math.round(arena * 0.6), arena_slots: arena ? 812 : 0, host_moe_mode: arena ? 'WIN_ARENA' : ''
      },
      hw: { ...S.sample, history: S.hist },
      active_requests: S.active.map(r => ({
        timestamp: r.timestamp, task_id: r.task_id, slot_id: r.slot_id, phase: r.phase, prompt_tokens: Math.round(r.prompt_f), prompt_total: r.prompt_total,
        prompt_progress: r.prompt_f / r.prompt_total, pp_tps: round(r.pp), pp_tps_est: r.phase === 'prefill', gen_tokens: Math.round(r.gen_f), tg_tps: r.gen_f > 1 ? round(r.tg) : 0,
        client_ip: r.client_ip, client_name: r.client_name, api_key_name: r.api_key_name, elapsed_ms: S.now - r.started, has_vision: r.vision_images > 0, vision_images: r.vision_images
      })),
      recent_requests: S.recent
    };
  }

  function models() {
    const m = model(), item = (x, compat) => ({ path: x.path, display_name: x.display_name, folder: x.path.slice(0, x.path.lastIndexOf('\\')), kind: x.kind || 'model', total_bytes: x.total_bytes || Math.round(x.gib * GIB), shard_count: x.shard_count || x.shards || 1, compatible: compat, caps: x.caps });
    if (S.noModels) return { models: [], drafters: [], mmprojs: [], vocabs: [], loras: [] };
    return {
      models: allModels().map(x => item(x, true)),
      drafters: DRAFTERS.map(x => item(x, fits(x, m))),
      mmprojs: MMPROJS.map(x => item(x, fits(x, m))),
      vocabs: VOCABS.map(x => item(x, fits(x, m))),
      loras: LORAS.map(x => ({ ...item(x, !m || !x.arch || x.arch === m.caps.arch), filename: x.filename, id: x.id, name: x.name, arch: x.arch, size_bytes: x.size_bytes, alpha: x.alpha, has_alpha: x.has_alpha, tensor_count: x.tensor_count, lora_tensor_count: x.lora_tensor_count }))
    };
  }
  const settings = () => ({
    ...S.settings, native_eligibility: eligibility(), rocm_detected_dir: S.rocmOk ? 'C:\\Program Files\\AMD\\ROCm\\10.2' : '', rocm_available: S.rocmOk, rocm_error: S.rocmErr,
    rocm_error_kind: S.rocmErrKind, config_dir: 'C:\\Users\\you\\AppData\\Roaming\\Valinor', data_dir: 'C:\\Users\\you\\AppData\\Local\\Valinor', exe_dir: 'C:\\Program Files\\Valinor\\bin'
  });
  function update() {
    const u = S.update, cur = u.applied ? 'b41c09e72' : 'ad56f27d5';
    return {
      info: {
        checked: u.checked, update_available: !!u.available, repo: S.settings.update_repo, current_commit: cur, current_short_commit: cur, current_date: '2026-12-29T18:22:41Z',
        remote_tag: u.available || u.applied ? 'v1.2.1' : 'v1.2.0', remote_commit: u.available || u.applied ? 'b41c09e72' : 'ad56f27d5', remote_short_commit: u.available || u.applied ? 'b41c09e72' : 'ad56f27d5',
        remote_built_at: '2026-12-30T07:10:00Z', notes: u.available ? 'Faster prefill on RDNA 4 and a fix for mixed-VRAM pairs.' : '', asset_filename: 'valinor-windows-x64.zip', asset_url: 'https://example.invalid/valinor.zip',
        asset_sha256: '', asset_size: 412 * MIB, can_rollback: true, error: ''
      },
      state: upState(S.updateDl), rocm_state: upState(S.rocmDl)
    };
  }

  /* ---- Mutations ---- */
  function patchConfig(patch, recompute, overwriteSafe) {
    const prevModel = S.cfg.model_path, prevDraft = S.cfg.draft_path, DEF = '__model_default__';
    for (const [k, v] of Object.entries(patch || {})) {
      if (k === 'loras' && Array.isArray(v)) S.cfg.loras = v.map(x => ({ ...x }));
      else if (k in DEFAULT_CONFIG && typeof v === typeof DEFAULT_CONFIG[k]) S.cfg[k] = v;
    }
    const m = model();
    /* Same order and side effects as ValinorLauncherCore::update_config(): the patch lands first, then a new model resets
       thinking and drops files that do not fit it, then Autopilot overwrites its own fields if the model or drafter changed. */
    const c = S.cfg, gone = (list, p) => p && p !== DEF && !list.some(x => x.path === p && fits(x, m));
    if (c.model_path !== prevModel) {
      Object.assign(c, { reasoning: 'auto', reasoning_effort: 'default', reasoning_budget: -1 });
      if (!c.model_path) Object.assign(c, { draft_path: '', vocab_path: '', mmproj_path: '' });
      else {
        if (gone(DRAFTERS, c.draft_path)) c.draft_path = '';
        if (gone(VOCABS, c.vocab_path)) c.vocab_path = '';
        if (gone(MMPROJS, c.mmproj_path)) c.mmproj_path = '';
        const built = !!(m && m.caps.has_builtin_drafter);
        if (built && !c.draft_path) c.draft_path = DEF; else if (!built && c.draft_path === DEF) c.draft_path = '';
        if (c.mmproj_path === DEF) c.mmproj_path = '';
        if (c.vocab_path === DEF && (!c.draft_path || c.draft_path === DEF)) c.vocab_path = '';
      }
    } else if (c.draft_path !== prevDraft && c.vocab_path === DEF && (!c.draft_path || c.draft_path === DEF)) c.vocab_path = '';
    if (recompute !== false && (overwriteSafe || (c.autopilot && (c.model_path !== prevModel || c.draft_path !== prevDraft)))) {
      const ext = c.draft_path && c.draft_path !== DEF;
      Object.assign(c, { n_ctx: Math.min(65536, m ? m.caps.context_length : 65536), n_batch: 4096, n_ubatch: 2048, cache_ram: 8192, n_gpu_layers: 99, kv_type_k: 'q8_0', kv_type_v: 'q4_0', draft_nmax: ext ? '7' : 'Auto' });
      if (!c.vocab_path && ext && VOCABS.some(x => fits(x, m))) c.vocab_path = DEF;
    }
    if (recompute !== false) { S.vramRev++; S.vramPendingUntil = S.now + 350; }
    S.settledRev = false;
  }
  const keyRand = () => { const a = 'ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz23456789'; let s = 'val_mock_'; for (let i = 0; i < 28; i++) s += a[Math.floor(Math.random() * a.length)]; return s; };
  const keysOut = (x = {}) => ({ ok: true, ...x, api_keys: apiKeys(), state: state() });

  /* Artificial latency per route (ms) so spinners and in-between states are visible */
  const LATENCY = { 'POST /api/server/stop': 900, 'POST /api/server/restart': 1100, 'POST /api/server/start': 250, 'POST /api/server/hot-reload': 60, 'POST /api/models/rescan': 700, 'POST /api/update/check': 900, 'POST /api/rocm/recheck': 500 };

  function handle(method, path, query = {}, body = {}) {
    advance();
    const b = body && typeof body === 'object' ? body : {};
    switch (method + ' ' + path) {
      case 'GET /api/state': return state();
      case 'GET /api/telemetry': return telemetry();
      case 'GET /api/vram-estimate': return { ...shownEstimate(), revision: S.vramRev };
      case 'GET /api/cli': return cli();
      case 'GET /api/models': return models();
      case 'GET /api/profiles': return { active_profile: S.activeProfile, profiles: state().profiles };
      case 'GET /api/api-keys': return apiKeys();
      case 'GET /api/settings': return settings();
      case 'GET /api/update': return update();
      case 'GET /api/logs': { const since = Number(query.since) || 0, lines = S.logs.filter(l => l.seq > since); return { lines, last_seq: lines.length ? lines[lines.length - 1].seq : since, total_kept: S.logs.length }; }
      case 'POST /api/logs/clear': S.logs = []; return { ok: true };
      case 'POST /api/config': patchConfig(b.patch && typeof b.patch === 'object' ? b.patch : b, b.recompute, b.overwrite_safe); return { ok: true, state: state(), models: models() };
      case 'POST /api/reset-defaults': { const { model_path, draft_path, vocab_path, mmproj_path, loras, host, port } = S.cfg; S.cfg = { ...DEFAULT_CONFIG, model_path, draft_path, vocab_path, mmproj_path, loras: JSON.parse(JSON.stringify(loras || [])), host, port }; S.vramRev++; return { ok: true, state: state() }; }
      case 'POST /api/copy-cli': return { ok: true, cli: cli().cli };
      case 'POST /api/models/rescan': S.modelsRev++; return { ok: true, models: models() };
      case 'POST /api/profiles/save': { const n = String(b.name || '').trim(); if (!n) return { ok: false, error: 'Profile name is empty.' }; S.profiles[n] = JSON.parse(JSON.stringify(S.cfg)); S.activeProfile = n; return { ok: true }; }
      case 'POST /api/profiles/load': if (!S.profiles[b.name]) return { ok: false, error: 'Profile not found.' }; S.cfg = JSON.parse(JSON.stringify(S.profiles[b.name])); S.activeProfile = b.name; S.vramRev++; return { ok: true, state: state(), models: models() };
      case 'POST /api/profiles/delete': delete S.profiles[b.name]; if (S.activeProfile === b.name) S.activeProfile = ''; return { ok: true };
      case 'POST /api/api-keys/generate': return { ok: true, key: keyRand() };
      case 'POST /api/api-keys/settings': S.requireAuth = !!b.require_auth; return keysOut();
      case 'POST /api/api-keys/add': {
        const name = String(b.name || '').trim(), key = String(b.key || '').trim();
        if (!name) return { ok: false, error: 'Enter a friendly name for this key.' };
        if (key.length < 8) return { ok: false, error: 'API key must be at least 8 characters.' };
        const e = { id: 'k' + Date.now(), name, key, enabled: true, created_at: new Date().toISOString().slice(0, 16).replace('T', ' ') };
        S.keys.push(e); return keysOut({ entry: e });
      }
      case 'POST /api/api-keys/update': { const k = S.keys.find(x => x.id === b.id); if (!k) return { ok: false, error: 'Key not found.' }; if ('name' in b) { if (!String(b.name).trim()) return { ok: false, error: 'Name cannot be empty.' }; k.name = String(b.name).trim(); } if ('enabled' in b) k.enabled = !!b.enabled; return keysOut(); }
      case 'POST /api/api-keys/delete': S.keys = S.keys.filter(x => x.id !== b.id); return keysOut();
      case 'POST /api/api-keys/copy': { const k = S.keys.find(x => x.id === b.id); return k ? { ok: true, copied_native: false, name: k.name, key: k.key } : { ok: false, error: 'Key not found.' }; }
      case 'POST /api/settings': for (const k in b) if (k in S.settings) S.settings[k] = b[k]; if ('scan_dirs' in b) { S.modelsRev++; S.noModels = !b.scan_dirs.length; } return { ok: true, settings: settings(), state: state() };
      case 'POST /api/dialog/file': return { ok: true, path: (b.filter === 'bin' ? VOCABS[1] : b.filter === 'lora' || /lora/i.test(b.title || '') ? (LORAS.find(x => !model() || x.arch === model().caps.arch) || LORAS[0]) : /draft/.test(b.title || '') ? (DRAFTERS.find(x => fits(x, model())) || DRAFTERS[0]) : /mmproj/.test(b.title || '') ? MMPROJS[0] : MODELS[2]).path, has_gui: true };
      case 'POST /api/dialog/folder': return { ok: true, path: 'E:\\More Models', has_gui: true };
      case 'POST /api/open-url': return { ok: true };
      case 'POST /api/server/start': { const r = start(); if (r.ok) S.traffic = 'live'; return r; }
      case 'POST /api/server/stop': return stop();
      case 'POST /api/server/restart': stop(); { const r = start(); if (r.ok) S.traffic = 'live'; return r; }
      case 'POST /api/server/hot-reload': { if (!diff().can_hot_reload) return { ok: false, error: 'Nothing to hot reload.' }; const f = diff().hot_fields; S.launched = { ...S.cfg }; log('[valinor-dev] reconfigure applied: ' + f.join(', ')); return { ok: true, elapsed_ms: 14 + Math.random() * 18 }; }
      case 'POST /api/rocm/set': S.rocmOk = !!String(b.dir || '').trim() || S.rocmOk; if (S.rocmOk) { S.rocmErr = ''; S.settings.rocm_dir = b.dir || ''; } return { ok: S.rocmOk, rocm_error: S.rocmErr };
      case 'POST /api/rocm/recheck': return { ok: S.rocmOk, rocm_error: S.rocmErr };
      case 'POST /api/rocm/download': S.rocmDl = { done: 0, total: Math.round(2.9 * GIB), msg: 'Downloading AMD ROCm 10.2 (' + S.hw.fam + ')', applyMsg: 'Extracting ROCm 10.2…' }; return { ok: true, gpu_family: S.hw.fam, url: '' };
      case 'POST /api/update/check': S.update = { ...S.update, checked: true, available: !S.update.applied }; return update();
      case 'POST /api/update/apply': if (!S.update.available) return { ok: false, error: 'Check for updates first.' }; S.updateDl = { done: 0, total: 412 * MIB, msg: 'Downloading v1.2.1', applyMsg: 'Applying update…' }; return { ok: true };
      case 'POST /api/update/rollback': S.update = { checked: true, available: true }; return { ok: true, error: '' };
      default: return null;
    }
  }

  setScenario(opts.scenario || 'running');
  return { handle, setScenario, getScenario: () => S.scenario, latency: (method, path) => LATENCY[method + ' ' + path] || 0 };
}
