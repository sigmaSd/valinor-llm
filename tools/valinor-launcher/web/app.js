/* Valinor Launcher UI. Plain JS, no dependencies, talks only to /api/*. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const base = p => String(p || '').split(/[\\/]/).pop();
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const num = v => (Number(v) || 0).toLocaleString('en-US');
  const gib = (mib, d = 1) => ((Number(mib) || 0) / 1024).toFixed(d);
  const trim0 = s => String(s).replace(/\.0$/, '');
  const ico = n => '<svg class="i" aria-hidden="true"><use href="#i-' + n + '"/></svg>';
  const setText = (el, t) => { if (el && el.textContent !== t) el.textContent = t; };
  const fmtBytes = b => {
    if (!b || b <= 0) return '0 B';
    const u = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
    let i = 0, v = b;
    while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
    return (v >= 100 ? v.toFixed(0) : v.toFixed(1)) + ' ' + u[i];
  };
  const fmtMbs = bps => { const m = (bps || 0) / 1e6; return (m < 10 ? m.toFixed(1) : num(Math.round(m))) + ' MB/s'; };
  const list = a => (a.length < 2 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1]);
  const calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

  const UI_TOKEN_STORE = 'valinor-ui-token';
  function readInitialUiToken() {
    const meta = document.querySelector('meta[name="valinor-ui-token"]');
    if (meta && meta.content) return meta.content.trim();
    try { return (sessionStorage.getItem(UI_TOKEN_STORE) || '').trim(); } catch (_) { return ''; }
  }
  let uiToken = readInitialUiToken();
  function setUiToken(tok) {
    uiToken = String(tok || '').trim();
    try {
      if (uiToken) sessionStorage.setItem(UI_TOKEN_STORE, uiToken);
      else sessionStorage.removeItem(UI_TOKEN_STORE);
    } catch (_) {}
  }
  let uiAuthPromise = null;
  function promptUiToken(message) {
    if (uiAuthPromise) return uiAuthPromise;
    uiAuthPromise = new Promise(resolve => {
      document.documentElement.removeAttribute('data-boot');
      let dlg = $('dlg-ui-token');
      if (!dlg) {
        dlg = document.createElement('dialog');
        dlg.className = 'dialog';
        dlg.id = 'dlg-ui-token';
        dlg.setAttribute('aria-labelledby', 'dlg-ui-token-t');
        dlg.innerHTML =
          '<form method="dialog" id="dlg-ui-token-f">' +
            '<h2 id="dlg-ui-token-t">Valinor Launcher Authentication</h2>' +
            '<p id="dlg-ui-token-m"></p>' +
            '<div class="stackf" style="margin:12px 0"><label for="dlg-ui-token-in">UI Access Token</label>' +
            '<input type="password" class="txt mono" id="dlg-ui-token-in" autocomplete="off" spellcheck="false" required></div>' +
            '<div class="acts"><button type="submit" class="btn big solid" value="ok">Unlock</button></div>' +
          '</form>';
        document.body.appendChild(dlg);
      }
      setText($('dlg-ui-token-m'), message || 'Enter the UI access token printed by valinor-launcher on startup (or set via --ui-token).');
      const inp = $('dlg-ui-token-in');
      inp.value = '';
      const onClose = () => {
        dlg.removeEventListener('close', onClose);
        const val = dlg.returnValue === 'ok' ? inp.value.trim() : '';
        if (val) setUiToken(val);
        uiAuthPromise = null;
        resolve(!!val);
      };
      dlg.addEventListener('close', onClose);
      dlg.returnValue = '';
      if (!dlg.open) dlg.showModal();
      inp.focus();
    });
    return uiAuthPromise;
  }

  async function api(url, method = 'GET', body = null) {
    const send = () => {
      const o = { method, headers: {} };
      if (uiToken) o.headers['X-Valinor-Ui-Token'] = uiToken;
      if (method !== 'GET' && method !== 'HEAD') {
        o.headers['Content-Type'] = 'application/json';
        o.body = JSON.stringify(body !== null ? body : {});
      }
      return fetch(url, o);
    };
    let res = await send();
    if (res.status === 401) {
      const ok = await promptUiToken('Enter the UI access token printed by valinor-launcher on startup (or set via --ui-token).');
      if (!ok) throw new Error('Authentication required');
      res = await send();
      if (res.status === 401) {
        setUiToken('');
        const ok2 = await promptUiToken('Invalid UI access token. Please check the token and try again.');
        if (!ok2) throw new Error('Authentication failed');
        res = await send();
      }
    }
    const data = await res.json().catch(() => ({ ok: false, error: 'HTTP ' + res.status }));
    if (!res.ok && data && typeof data === 'object' && data.ok === undefined) {
      data.ok = false;
    }
    return data;
  }

  /* ================================================================ Data */
  let STATE = null, TELE = null, SETTINGS = null, UPDATE = null;
  let MODELS = { models: [], drafters: [], mmprojs: [], vocabs: [], loras: [] };
  let KEYS = { keys: [] };
  let LOGS = [];
  let trans = '';            // 'starting' | 'stopping' | 'restarting' while a request is in flight
  let view = 'overview';
  const other = {};          // MiB used by other apps, per GPU, as the launcher measures it
  const loadHist = {};       // compute load history per GPU, collected here (the API only keeps GPU 0)
  let oom = false;           // the last crash was the GPU running out of memory
  let runTitle = null;       // name of the model that is actually running
  let later = false, lastRun = '', lastSeq = 0, lastModelsRev = -1, patchNo = 0, editKey = null, dropKey = null;

  const AOO = [['auto', 'Auto'], ['on', 'On'], ['off', 'Off']];
  const A10 = [['auto', 'Auto'], ['1', 'On'], ['0', 'Off']];
  const isNative = () => !!STATE && STATE.effective_engine === 'valinor-native';
  const kv = () => [['auto', 'Auto'], ['f16', 'f16'], ['q8_0', 'q8'], ['q6_0', isNative() ? 'q6' : 'q6, Native only', !isNative()], ['q4_0', 'q4']];
  const caps = () => (STATE && STATE.model_caps) || {};
  const samp = (l, flag, ph, step, min, max) => ({ l, flag, t: 'text', ph, step, min, max, samp: true, rc: false });

  /* Every setting in the app, once. l: name, flag: CLI flag, t: control, rc: does it change the memory plan */
  const FIELDS = {
    model_path: { l: 'Model file', flag: '-m', t: 'file', kind: 'model' },
    autopilot: { l: 'Autopilot', t: 'bool', say: 'Pick safe settings for this hardware' },
    engine_mode: { l: 'Engine', t: 'engine' },
    topology: { l: 'GPUs', t: 'sel', n: true, o: [['0', 'Auto'], ['1', 'One GPU'], ['2', 'Two GPUs, split evenly'], ['3', 'One GPU as two (diagnostic)']] },
    n_gpu_layers: { l: 'Layers on GPU', flag: '-ngl', t: 'num', min: 0, max: 999 },
    ple_ram: { l: 'PLE lookup table', t: 'seg', n: true, o: [['0', 'Auto'], ['1', 'In RAM'], ['2', 'On disk']], show: () => !!STATE.plan_has_ple },
    mlock: { l: 'Lock in memory', flag: '--mlock', t: 'bool', rc: false },
    no_mmap: { l: 'Read whole file up front', flag: '--no-mmap', t: 'bool', rc: false },

    draft_path: { l: 'Drafter file', flag: '-md', t: 'file', kind: 'draft' },
    draft_nmax: { l: 'Draft length', flag: '--spec-draft-n-max', t: 'sel', tip: 'draft_nmax', o: [['Auto', 'Auto'], ['7', '7'], ['6', '6'], ['5', '5'], ['4', '4'], ['2', '2'], ['0', '0, drafting paused']] },
    vocab_path: { l: 'Draft vocabulary', flag: '--spec-draft-vocab', t: 'file', kind: 'vocab' },
    spec_prefill_evict: { l: 'Move drafter out on long prompts', flag: '--spec-prefill-evict', t: 'sel', n: true, o: [['-1', 'Auto'], ['0', 'Never'], ['8192', 'From 8,192 tokens'], ['16384', 'From 16,384 tokens'], ['32768', 'From 32,768 tokens']] },
    spec_skip_taps: { l: 'Skip prefill taps', flag: '--spec-skip-prefill-taps', t: 'seg', o: AOO },

    moe_cache: { l: 'Expert cache', flag: '--moe-cache', t: 'seg', o: AOO },
    moe_tail_skip: { l: 'Tail skip', flag: '--moe-tail-skip', t: 'sel', n: true, o: [['-1', 'Auto'], ['0', 'Off, exact output'], ['5', 'Rank 5'], ['6', 'Rank 6'], ['7', 'Rank 7']] },
    cpu_moe: { l: 'Experts in system RAM', flag: '-cmoe', t: 'seg', o: AOO },

    n_ctx: { l: 'Context length', flag: '-c', t: 'ctx', why: () => (!caps().context_length ? '' : STATE.config.n_ctx > ctxMax() ? 'Past the ' + num(ctxMax()) + ' tokens this model supports.' : 'This model supports up to ' + num(ctxMax()) + ' tokens.') },
    kv_type_k: { l: 'KV cache keys', flag: '-ctk', t: 'sel', o: kv },
    kv_type_v: { l: 'KV cache values', flag: '-ctv', t: 'sel', o: kv },
    kv_host_sparse: { l: 'Sparse KV in system RAM', flag: '--kv-host-sparse', t: 'seg', o: AOO },
    cache_ram: { l: 'Prompt cache in RAM', flag: '--cache-ram', t: 'mib' },
    cache_disk_mib: { l: 'KV cache on disk', flag: '--cache-disk', tip: 'cache_disk', t: 'mib', why: () => (isNative() ? '' : 'Only the Native engine uses this.') },

    n_batch: { l: 'Batch', flag: '-b', t: 'sel', n: true, o: ['1024', '2048', '4096', '8192', '16384', '32768'].map(v => [v, num(v)]) },
    n_ubatch: { l: 'Micro-batch', flag: '-ub', t: 'sel', n: true, o: ['512', '1024', '2048', '4096', '8192', '16384'].map(v => [v, num(v)]) },
    ubatch_fit_nkv: { l: 'Size to the conversation', flag: '--ubatch-fit-nkv', t: 'seg', o: AOO },
    flash_attn: { l: 'Flash attention', flag: '-fa', t: 'seg', o: AOO },
    threads: { l: 'CPU threads', flag: '-t', t: 'num', min: 0, max: 256, unit: '0 = auto', rc: false },

    mmproj_path: { l: 'Vision file', flag: '--mmproj', t: 'file', kind: 'mmproj' },
    mmproj_lazy_gpu: { l: 'Load only when needed', flag: '--mmproj-lazy-gpu', t: 'seg', o: AOO },

    loras: { l: 'LoRA adapters', flag: '--lora', t: 'loras' },

    reasoning: { l: 'Thinking', flag: '--reasoning', t: 'seg', o: AOO, rc: false, show: () => !!caps().supports_thinking },
    reasoning_effort: { l: 'Reasoning level', flag: '--reasoning-effort', t: 'sel', rc: false, show: () => !!caps().supports_reasoning_effort,
      o: () => [['default', 'Model default']].concat(((caps().reasoning_effort_levels || []).length ? caps().reasoning_effort_levels : ['low', 'medium', 'high']).map(v => [v, v[0].toUpperCase() + v.slice(1)])) },
    reasoning_budget: { l: 'Thinking token limit', flag: '--reasoning-budget', t: 'sel', n: true, rc: false, show: () => !!caps().supports_thinking, o: [['-1', 'No limit'], ['0', '0, stop at once'], ['1024', '1,024'], ['4096', '4,096'], ['8192', '8,192'], ['16384', '16,384']] },
    reasoning_preserve: { l: 'Keep earlier thinking', t: 'seg', o: AOO, rc: false, show: () => !!caps().supports_reasoning_preserve },

    samp_temp: samp('Temperature', '--temp', '0.70', .05, 0, 5),
    samp_top_p: samp('Top-P', '--top-p', '0.90', .01, 0, 1),
    samp_top_k: samp('Top-K', '--top-k', '40', 1, 0),
    samp_min_p: samp('Min-P', '--min-p', '0.05', .01, 0, 1),
    samp_repeat_penalty: samp('Repeat penalty', '--repeat-penalty', '1.00, off', .05, .01, 5),
    samp_repeat_last_n: samp('Repeat window', '--repeat-last-n', '64', 1, -1),
    samp_presence_penalty: samp('Presence penalty', '--presence-penalty', '0.00', .05, -2, 2),
    samp_frequency_penalty: samp('Frequency penalty', '--frequency-penalty', '0.00', .05, -2, 2),
    samp_dry_multiplier: samp('DRY multiplier', '--dry-multiplier', '0.00, off', .05, 0, 5),
    samp_xtc_probability: samp('XTC probability', '--xtc-probability', '0.00, off', .05, 0, 1),
    samp_typical_p: samp('Typical-P', '--typical', '1.00, off', .05, 0, 1),
    samp_seed: samp('Seed', '--seed', '-1, random', 1, -1),

    host: { l: 'Listen address', flag: '--host', t: 'text', mono: true, rc: false },
    port: { l: 'Port', flag: '--port', t: 'num', min: 1, max: 65535, rc: false, fb: 18480 },
    parallel: { l: 'Requests at once', flag: '-np', t: 'seg', n: true, o: [['0', 'Auto'], ['1', '1'], ['2', '2'], ['4', '4'], ['8', '8']] },
    decode_deadline_ms: { l: 'Pause long prompts every', flag: '--decode-deadline-ms', t: 'sel', n: true, rc: false, o: [['-1', 'Auto'], ['0', 'Never'], ['100', '100 ms'], ['200', '200 ms'], ['500', '500 ms']] },
    idle_unload_sec: { l: 'Unload when idle', flag: '--idle-unload-sec', t: 'num', min: 0, max: 86400, unit: 'seconds, 0 = never', rc: false },

    loop_adapter_path: { l: 'Loop adapter', flag: '--loop-adapter', t: 'text', mono: true, ph: 'Path to a .gguf file', rc: false },
    loop_count: { l: 'Loop count', flag: '--loop-count', t: 'num', min: 0, max: 16, unit: '0 = model default', rc: false },
    loop_start: { l: 'First looped layer', flag: '--loop-start', t: 'num', min: -1, max: 256, unit: '-1 = model default', rc: false },
    loop_end: { l: 'Last looped layer', flag: '--loop-end', t: 'num', min: -1, max: 256, unit: '-1 = model default', rc: false },
    loop_kv_mode: { l: 'Loop KV cache', flag: '--loop-kv-mode', t: 'seg', o: [['auto', 'Auto'], ['shared', 'Shared'], ['per_iter', 'Per loop']], rc: false },

    env_disable_graphs: { l: 'HIP graphs', flag: 'GGML_CUDA_DISABLE_GRAPHS', t: 'seg', o: [['auto', 'Auto'], ['0', 'On'], ['1', 'Off']], rc: false },
    env_disable_fusion: { l: 'Kernel fusion', flag: 'GGML_CUDA_DISABLE_FUSION', t: 'seg', o: [['auto', 'Auto'], ['0', 'On'], ['1', 'Off']], rc: false },
    env_dense_f16: { l: 'Dense FP16', flag: 'GGML_CUDA_DENSE_F16', t: 'seg', o: A10, rc: false },
    env_wres_fuse: { l: 'Activation fusion', flag: 'GGML_CUDA_WRES_FUSE', t: 'seg', o: A10, rc: false },
    env_moe_shadow_patch: { l: 'MoE shadow patch', flag: 'GGML_CUDA_MOE_SHADOW_PATCH', t: 'seg', o: A10, rc: false },
    extra_args: { l: 'Extra arguments', t: 'text', mono: true, ph: '--metrics --slots', rc: false }
  };

  /* Tuning follows the stack from the bottom up, then everything that takes no GPU memory. */
  const SECTIONS = [
    { id: 'model', part: 'weights', t: 'Model', k: ['model_path', 'autopilot', 'engine_mode', 'topology', 'n_gpu_layers', 'ple_ram', 'mlock', 'no_mmap'] },
    { id: 'drafter', part: 'pool', t: 'Drafter', k: ['draft_path', 'draft_nmax', 'vocab_path', 'spec_prefill_evict', 'spec_skip_taps'] },
    { id: 'experts', part: 'pool', t: 'Experts', k: ['moe_cache', 'moe_tail_skip', 'cpu_moe'], why: () => (caps().probed && !caps().expert_count ? 'This model has no experts, so these have no effect on it.' : '') },
    { id: 'context', part: 'context', t: 'Context', k: ['n_ctx', 'kv_type_k', 'kv_type_v', 'kv_host_sparse', 'cache_ram', 'cache_disk_mib'] },
    { id: 'workspace', part: 'work', t: 'Workspace', k: ['n_batch', 'n_ubatch', 'ubatch_fit_nkv', 'flash_attn', 'threads'] },
    { id: 'vision', part: 'vision', t: 'Vision', k: ['mmproj_path', 'mmproj_lazy_gpu'] },
    { id: 'loras', part: 'lora', t: 'LoRA Adapters', k: ['loras'], loras: true, note: 'Attach one or more GGUF LoRA adapters. Enabled adapters register via --lora for per-request API use; Always-on adapters apply automatically via --lora-default unless a request opts out.' },
    { id: 'thinking', t: 'Thinking', k: ['reasoning', 'reasoning_effort', 'reasoning_budget', 'reasoning_preserve'], note: 'Changes here reach a running server without a restart.', show: () => !!(caps().probed && (caps().supports_thinking || caps().supports_reasoning_effort)) },
    { id: 'sampling', t: 'Sampling', k: Object.keys(FIELDS).filter(k => FIELDS[k].samp), note: 'Leave a field empty for the model’s default. Apps can still set their own values per request. Changes reach a running server without a restart.', reset: true },
    { id: 'server', t: 'Server', k: ['host', 'port', 'parallel', 'decode_deadline_ms', 'idle_unload_sec'] },
    { id: 'looping', t: 'Looping', k: ['loop_adapter_path', 'loop_count', 'loop_start', 'loop_end', 'loop_kv_mode'], note: 'Only for models built to run some of their layers more than once.' },
    { id: 'kernels', t: 'Kernels', k: ['env_disable_graphs', 'env_disable_fusion', 'env_dense_f16', 'env_wres_fuse', 'env_moe_shadow_patch'], note: 'Switches for comparing speed or tracking down a GPU fault. Changes reach a running server without a restart.' },
    { id: 'command', t: 'Command', k: ['extra_args'], cli: true }
  ];
  const partCls = p => (p === 'work' ? 'work-b' : p || '');

  /* Names the backend uses in state.diff, mapped back to setting ids */
  const DIFF_KEY = {
    'Model': 'model_path', 'Drafter': 'draft_path', 'Draft Vocab': 'vocab_path', 'Vision (mmproj)': 'mmproj_path', 'Loop Adapter': 'loop_adapter_path', 'LoRA Adapters': 'loras', 'Loop Start': 'loop_start', 'Loop End': 'loop_end',
    'Loop KV Mode': 'loop_kv_mode', 'Autopilot': 'autopilot', 'PLE in RAM': 'ple_ram', 'Context (-c)': 'n_ctx', 'KV Disk Cache': 'cache_disk_mib', 'Cache RAM': 'cache_ram', 'KV Cache K': 'kv_type_k', 'KV Cache V': 'kv_type_v',
    'Topology': 'topology', 'Host': 'host', 'Port': 'port', 'Batch (-b)': 'n_batch', 'UBatch (-ub)': 'n_ubatch', 'GPU Layers': 'n_gpu_layers', 'Extra Args': 'extra_args', 'Flash Attention': 'flash_attn', 'Parallel Slots': 'parallel',
    'CPU Threads': 'threads', 'Host Sparse KV': 'kv_host_sparse', 'Dynamic UBatch': 'ubatch_fit_nkv', 'Spec Prefill Evict': 'spec_prefill_evict', 'Skip Prefill Taps': 'spec_skip_taps', 'Lazy Vision GPU': 'mmproj_lazy_gpu',
    'MoE Cache Mode': 'moe_cache', 'MoE Tail Skip': 'moe_tail_skip', 'CPU MoE': 'cpu_moe', 'mlock': 'mlock', 'no-mmap': 'no_mmap', 'Inference Engine': 'engine_mode', 'Draft n_max': 'draft_nmax',
    'Thinking': 'reasoning', 'Reasoning Level': 'reasoning_effort', 'Thinking Budget': 'reasoning_budget', 'Preserve Thinking': 'reasoning_preserve', 'Decode Deadline': 'decode_deadline_ms', 'Loop Count': 'loop_count',
    'Idle Unload TTL': 'idle_unload_sec', 'Temperature': 'samp_temp', 'Top-P': 'samp_top_p', 'Top-K': 'samp_top_k', 'Min-P': 'samp_min_p', 'Repeat Penalty': 'samp_repeat_penalty', 'Repeat Last N': 'samp_repeat_last_n',
    'Presence Penalty': 'samp_presence_penalty', 'Frequency Penalty': 'samp_frequency_penalty', 'DRY Multiplier': 'samp_dry_multiplier', 'XTC Probability': 'samp_xtc_probability', 'Typical-P': 'samp_typical_p', 'Seed': 'samp_seed',
    'HIP Graphs': 'env_disable_graphs', 'Kernel Fusion': 'env_disable_fusion', 'Dense FP16 WMMA': 'env_dense_f16', 'WRES Fusion': 'env_wres_fuse', 'MoE Shadow Patch': 'env_moe_shadow_patch'
  };

  /* ================================================================ Controls */
  const CTX_STOPS = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536].map(k => k * 1024);
  const ctxMax = () => Math.min(2097152, caps().context_length || 1048576);          // what the selected model was made for
  const ctxStops = () => { const top = ctxMax(), s = CTX_STOPS.filter(v => v < top); return [...(s.length ? s : [Math.round(top / 2)]), top]; };
  const options = f => (typeof f.o === 'function' ? f.o() : f.o);

  function ctlHtml(k, where) {
    const f = FIELDS[k], id = where + '-' + k, al = ' aria-label="' + esc(f.l) + '"';
    switch (f.t) {
      case 'file': return '<button type="button" class="pick" id="' + id + '" data-pick="' + f.kind + '" aria-haspopup="listbox" aria-expanded="false"><span class="pn"></span><span class="ps"></span>' + ico('chev') + '</button>';
      case 'seg': case 'engine': {
        const o = f.t === 'engine' ? [['classic', 'Classic'], ['native', 'Native (preview)']] : options(f);
        return '<div class="seg" role="radiogroup" data-k="' + k + '"' + al + '>' + o.map(([v, l]) => '<label><input type="radio" name="' + id + '" value="' + esc(v) + '"><span>' + esc(l) + '</span></label>').join('') + '</div>';
      }
      case 'sel': return '<select class="' + (where === 'tn' ? 'short' : '') + '" id="' + id + '" data-k="' + k + '"' + al + '></select>';
      case 'bool': return '<label class="sw"><input type="checkbox" data-k="' + k + '"' + al + '>' + (f.say ? '<span>' + esc(f.say) + '</span>' : '') + '</label>';
      case 'ctx': return '<div class="ctx"><div class="slide"><div class="slide-bar"><i></i></div><input type="range" min="0" step="1" data-ctx aria-label="Context length"></div><input type="text" class="txt numin" inputmode="numeric" autocomplete="off" spellcheck="false" data-k="n_ctx" aria-label="Context length in tokens" title="Type a number, or something like 96k"></div>';
      case 'mib': return '<input type="text" class="txt numin short" inputmode="numeric" autocomplete="off" spellcheck="false" data-k="' + k + '"' + al + ' title="MiB, or something like 4g. 0 turns it off."><span class="dim" data-unit="' + k + '"></span>';
      case 'num': return '<input type="number" class="txt numin short" data-k="' + k + '" min="' + f.min + '" max="' + f.max + '"' + al + '>' + (f.unit ? '<span class="dim">' + esc(f.unit) + '</span>' : '');
      default: return '<input type="' + (f.samp ? 'number' : 'text') + '" class="txt ' + (f.samp ? 'numin short' : '') + (f.mono ? ' mono' : '') + '" data-k="' + k + '"' + al + (f.samp ? ' step="' + f.step + '" min="' + f.min + '"' + (f.max !== undefined ? ' max="' + f.max + '"' : '') : '') + ' placeholder="' + esc(f.ph || '') + '" autocomplete="off" spellcheck="false">';
    }
  }
  const rowHtml = (o) => '<div class="row' + (o.stack ? ' stack' : '') + '" data-keys="' + o.keys.join(' ') + '"' + (o.part ? ' data-part="' + o.part + '"' : '') + '>' +
    '<div class="name" data-help="' + o.tip + '">' + (o.sq !== undefined ? '<i class="sq ' + partCls(o.sq) + '"></i>' : '') + '<span class="lbl">' + esc(o.l) + '</span><i class="chg" title="Changed, not applied yet"></i>' + (o.flag ? '<code>' + esc(o.flag) + '</code>' : '') + '</div>' +
    '<div class="ctl' + (o.many ? ' many' : '') + '">' + o.ctl + '</div>' + (o.after || '') + '</div>';

  function buildSetup() {
    const c = (k, extra = '') => ctlHtml(k, 'ov') + extra;
    $('setup-rows').innerHTML = [
      rowHtml({ l: 'Model', keys: ['model_path'], part: 'weights', sq: 'weights', tip: 'model_path', ctl: c('model_path') }),
      rowHtml({ l: 'Drafter', keys: ['draft_path', 'draft_nmax', 'vocab_path'], part: 'pool', sq: 'pool', tip: 'draft_path', ctl: c('draft_path') }),
      rowHtml({ l: 'Vision', keys: ['mmproj_path'], part: 'vision', sq: 'vision', tip: 'mmproj_path', ctl: c('mmproj_path') }),
      rowHtml({ l: 'LoRA', keys: ['loras'], part: 'lora', sq: 'lora', tip: 'loras',
        ctl: '<button type="button" class="pick" id="ov-loras" data-pick="lora-ov" aria-haspopup="listbox" aria-expanded="false"><span class="pn"></span><span class="ps"></span>' + ico('chev') + '</button>' }),
      rowHtml({ l: 'Context', keys: ['n_ctx'], part: 'context', sq: 'context', tip: 'n_ctx', ctl: c('n_ctx') }),
      rowHtml({ l: 'KV cache', keys: ['kv_type_k', 'kv_type_v', 'kv_host_sparse'], part: 'context', sq: 'context', tip: 'kv_preset', many: true,
        ctl: '<div class="pair"><span data-help="kv_type_k">Keys</span>' + c('kv_type_k') + '</div><div class="pair"><span data-help="kv_type_v">Values</span>' + c('kv_type_v') + '</div><div class="pair fit"><span data-help="kv_host_sparse">Sparse</span>' + c('kv_host_sparse') + '</div>',
        after: '<p class="kv-where" id="kv-where"><i class="sq"></i><span></span></p>' }),
      rowHtml({ l: 'GPUs', keys: ['topology'], sq: '', tip: 'topology', ctl: c('topology') }),
      rowHtml({ l: 'Thinking', keys: ['reasoning', 'reasoning_effort'], sq: '', tip: 'reasoning', ctl: c('reasoning') + '<div class="pair" data-only="reasoning_effort"><span data-help="reasoning_effort">Level</span>' + c('reasoning_effort') + '</div>' }),
      rowHtml({ l: 'Autopilot', keys: ['autopilot'], sq: '', tip: 'autopilot', ctl: c('autopilot') })
    ].join('');
  }
  function buildTuning() {
    $('tune-index').innerHTML = SECTIONS.map(s => '<button type="button" data-sec="' + s.id + '"' + (s.part ? ' data-part="' + s.part + '"' : '') + '><i class="sq ' + partCls(s.part) + '"></i>' + esc(s.t) + '</button>').join('');
    $('tune-sheet').innerHTML = SECTIONS.map(s => '<section id="sec-' + s.id + '"' + (s.part ? ' data-part="' + s.part + '"' : '') + '><h2>' + (s.part ? '<i class="sq ' + partCls(s.part) + '"></i>' : '') + esc(s.t) +
      (s.loras ? '<span class="lora-badge" id="lora-summary-badge" data-help="loras"></span>' : '') +
      (s.reset ? '<button type="button" class="btn" data-act="reset-sampling">Clear all</button>' : '') + '</h2>' + (s.note ? '<p class="intro">' + esc(s.note) + '</p>' : '') + (s.why ? '<p class="intro" data-secwhy="' + s.id + '" hidden></p>' : '') +
      (s.loras
        ? '<div class="lora-panel" data-keys="loras">' +
            '<div class="lora-bar">' +
              '<button type="button" class="pick" id="lora-scan-pick" data-pick="lora" aria-haspopup="listbox" aria-expanded="false"><span class="pn"></span><span class="ps"></span>' + ico('chev') + '</button>' +
              '<button type="button" class="btn" id="btn-lora-browse">Browse .gguf…</button>' +
            '</div>' +
            '<form class="inline lora-manual" id="lora-add-form">' +
              '<input type="text" class="txt mono" id="lora-manual-path" placeholder="Or paste path to a LoRA .gguf file" aria-label="LoRA GGUF file path" autocomplete="off" spellcheck="false">' +
              '<button type="submit" class="btn solid">Add</button>' +
            '</form>' +
            '<div class="lora-list" id="lora-list"></div>' +
          '</div>'
        : s.k.map(k => { const f = FIELDS[k]; return rowHtml({ l: f.l, flag: f.flag, keys: [k], tip: f.tip || k, stack: f.t === 'file' || f.t === 'ctx' || k === 'extra_args' || k === 'loop_adapter_path', ctl: ctlHtml(k, 'tn') }).replace(/<\/div>$/, '<p class="why" data-why="' + k + '" hidden></p></div>'); }).join('')) +
      (s.cli ? '<div class="cli-head"><p>Full launch command</p><button type="button" class="btn" data-act="copy-cli">Copy</button></div><div class="cli" id="cli" tabindex="0" aria-label="Full launch command"></div>' : '') + '</section>').join('') + '<p class="none-found" id="find-none" hidden>No setting matches that.</p>';
    $('net-rows').innerHTML = rowHtml({ l: 'Port', keys: ['port'], tip: 'port', ctl: ctlHtml('port', 'app') }) +
      rowHtml({ l: 'Allow other devices on your network', keys: ['host'], tip: 'host', ctl: '<label class="sw"><input type="checkbox" id="net-lan" aria-label="Allow other devices on your network"></label>' });
    $('app-engine').innerHTML = rowHtml({ l: 'Inference engine', keys: ['engine_mode'], tip: 'engine_mode', ctl: ctlHtml('engine_mode', 'app') }).replace(/<\/div>$/, '<p class="why" data-why="engine_mode" hidden></p></div>');
  }

  function valueOf(k) {
    if (k === 'engine_mode') { const e = STATE.native_eligibility || {}; return e.eligible && STATE.engine_mode === 'native' ? 'native' : 'classic'; }
    return STATE.config[k];
  }
  const shown = (k, v) => (FIELDS[k].t === 'ctx' || FIELDS[k].t === 'mib' ? num(v) : String(v ?? ''));
  let ctxDrag = false;

  function syncControls() {
    const elig = STATE.native_eligibility || {};
    for (const n of $$('[data-k]')) {
      const k = n.dataset.k, f = FIELDS[k], v = valueOf(k);
      if (n.matches('.seg')) {
        for (const r of $$('input', n)) {
          const on = r.value === String(v);
          if (r.checked !== on) r.checked = on;
          if (f.t === 'engine' && r.value === 'native') r.disabled = !elig.eligible;
        }
      } else if (n.tagName === 'SELECT') {
        const o = options(f).slice(), sv = String(v);
        if (!o.some(x => x[0] === sv)) o.push([sv, sv]);
        const sig = JSON.stringify(o);
        if (n._sig !== sig) { n._sig = sig; n.innerHTML = o.map(([a, b, dis]) => '<option value="' + esc(a) + '"' + (dis ? ' disabled' : '') + '>' + esc(b) + '</option>').join(''); }
        if (n.value !== sv) n.value = sv;
      } else if (n.type === 'checkbox') { if (n.checked !== !!v) n.checked = !!v; }
      else if (document.activeElement !== n && !(k === 'n_ctx' && ctxDrag)) { const s = shown(k, v); if (n.value !== s) n.value = s; }
    }
    if (!ctxDrag) {
      const stops = ctxStops(), i = nearest(stops, STATE.config.n_ctx);
      for (const r of $$('[data-ctx]')) { r.max = stops.length - 1; r.value = i; paintRange(r); r.setAttribute('aria-valuetext', num(STATE.config.n_ctx) + ' tokens'); r.title = 'Up to ' + kctx(ctxMax()) + ' for this model'; }
    }
    for (const u of $$('[data-unit]')) { const v = STATE.config[u.dataset.unit]; setText(u, v ? 'MiB, ' + trim0(gib(v)) + ' GiB' : 'MiB, off'); }
    for (const w of $$('[data-why]')) {
      const k = w.dataset.why, f = FIELDS[k];
      const t = k === 'engine_mode' ? (elig.eligible ? 'This model and GPU can also run on the Native engine, which is a developer preview.' : elig.lock_reason || '') : f.why ? f.why() : '';
      setText(w, t); w.hidden = !t;
    }
    for (const w of $$('[data-secwhy]')) { const t = SECTIONS.find(s => s.id === w.dataset.secwhy).why(); setText(w, t); w.hidden = !t; }
    for (const r of $$('.row[data-keys]')) { const ks = r.dataset.keys.split(' '); r.hidden = ks.every(k => FIELDS[k].show && !FIELDS[k].show()); }
    for (const r of $$('[data-only]')) r.hidden = !FIELDS[r.dataset.only].show();
    for (const s of SECTIONS) if (s.show) { const on = s.show(); $('sec-' + s.id).hidden = !on; $('tune-index').querySelector('[data-sec="' + s.id + '"]').hidden = !on; }
    syncPicks();
    syncLoras();
  }
  const nearest = (stops, v) => stops.reduce((b, s, i) => (Math.abs(Math.log(s / v)) < Math.abs(Math.log(stops[b] / v)) ? i : b), 0);
  const paintRange = r => r.parentNode.style.setProperty('--p', Number(r.max) ? (Number(r.value) / Number(r.max)).toFixed(4) : '0');

  function parseCtx(raw, fb) {
    const m = /^(\d+(?:\.\d+)?)(k|m)?(?:i?b)?$/.exec(String(raw).trim().toLowerCase().replace(/[,_\s]+/g, ''));
    if (!m || !(Number(m[1]) > 0)) return fb;
    return clamp(Math.round(Number(m[1]) * (m[2] === 'm' ? 1048576 : m[2] === 'k' ? 1024 : 1)), 512, 2097152);
  }
  function parseMib(raw, fb) {
    const s = String(raw).trim().toLowerCase().replace(/[,_\s]+/g, '');
    if (s === 'off' || s === 'none') return 0;
    const m = /^(\d+(?:\.\d+)?)(g|m)?(?:i?b)?$/.exec(s);
    return m ? clamp(Math.round(Number(m[1]) * (m[2] === 'g' ? 1024 : 1)), 0, 1048576) : fb;
  }
  function commit(n, raw) {
    const k = n.dataset.k, f = FIELDS[k], cur = valueOf(k);
    let v;
    if (f.t === 'engine') return raw === cur ? null : setEngine(raw);
    if (f.t === 'bool') v = n.checked;
    else if (f.t === 'ctx') v = parseCtx(n.value, cur);
    else if (f.t === 'mib') v = parseMib(n.value, cur);
    else if (k === 'port' && !(Number(n.value) >= 1 && Number(n.value) <= 65535)) { n.value = shown(k, cur); toast('Ports go from 1 to 65535.', true); return null; }
    else if (f.t === 'num') { const x = Number(n.value); v = n.value.trim() === '' || !isFinite(x) ? (f.fb ?? cur) : clamp(Math.round(x), f.min, f.max); }
    else if (f.t === 'text') v = n.value.trim();
    else v = f.n ? Number(raw) : raw;
    if (n.matches('input.txt')) n.value = shown(k, v);
    if (v === cur) return null;
    return patch({ [k]: v }, { recompute: f.rc !== false, overwrite_safe: k === 'autopilot' && v });
  }
  /* The backend reports which settings differ from the running server but not their old values, so those are remembered
     here whenever nothing is pending. sessionStorage carries them across a page reload. */
  const SNAP = 'valinor-stack-launched';
  let snap = null, saving = 0;
  const same = (a, b) => (Array.isArray(a) || Array.isArray(b) || (a && typeof a === 'object') || (b && typeof b === 'object'))
    ? JSON.stringify(a ?? null) === JSON.stringify(b ?? null)
    : String(a ?? '').trim() === String(b ?? '').trim();
  const drift = () => Object.keys(snap.config).filter(k => k !== 'kv_preset' && !same(snap.config[k], STATE.config[k]));
  function remember() {
    if (saving || trans) return;
    if (!STATE.server_running) snap = null;
    else if (!(STATE.diff || {}).has_changes) snap = { config: JSON.parse(JSON.stringify(STATE.config)), engine: STATE.engine_mode, profile: STATE.active_profile || '' };
    else return;
    try { if (snap) sessionStorage.setItem(SNAP, JSON.stringify(snap)); else sessionStorage.removeItem(SNAP); } catch (_) {}
  }
  /* Only trust the remembered values if they explain exactly the differences the backend reports */
  function canDiscard() {
    if (!snap || !snap.config) return false;
    const d = STATE.diff || {}, want = new Set([...(d.cold_fields || []), ...(d.hot_fields || [])].map(l => DIFF_KEY[l]).filter(k => k !== 'engine_mode')), have = drift();
    return have.length === want.size && have.every(k => want.has(k));
  }
  async function discard() {
    if (!canDiscard()) return;
    const FILES = ['model_path', 'draft_path', 'vocab_path', 'mmproj_path'], to = snap;
    $('btn-discard').disabled = $('btn-apply').disabled = true; saving++; patchNo++;
    try {
      if (STATE.engine_mode !== to.engine) STATE = (await api('/api/settings', 'POST', { engine_mode: to.engine })).state;
      if (to.profile && (STATE.active_profile || '') !== to.profile && (STATE.profiles || []).includes(to.profile)) {
        const r = await api('/api/profiles/load', 'POST', { name: to.profile }); if (r.state) STATE = r.state; if (r.models) MODELS = r.models;
      }
      /* Files go first and alone: changing the model or drafter makes the backend reset thinking and Autopilot's settings
         after it has taken our values. Then restore whatever still differs. */
      for (let i = 0; i < 6; i++) {
        const keys = drift(), files = keys.filter(k => FILES.includes(k)), use = files.length ? files : keys;
        if (!use.length) break;
        const r = await api('/api/config', 'POST', { patch: Object.fromEntries(use.map(k => [k, to.config[k]])), recompute: true, overwrite_safe: false });
        if (r.models) MODELS = r.models;
        if (r.state) STATE = r.state;
      }
    } catch (_) {}
    saving--; $('btn-discard').disabled = $('btn-apply').disabled = false;
    await refresh();
    const d = STATE.diff || {}, left = [...(d.cold_fields || []), ...(d.hot_fields || [])].map(l => (DIFF_KEY[l] ? FIELDS[DIFF_KEY[l]].l : l));
    toast(left.length ? 'Could not put back ' + list(left) + '.' : 'Changes discarded.', !!left.length);
  }
  async function patch(p, o = {}) {
    const my = ++patchNo; saving++;
    Object.assign(STATE.config, p);
    try {
      const r = await api('/api/config', 'POST', { patch: p, recompute: o.recompute !== false, overwrite_safe: !!o.overwrite_safe });
      if (my !== patchNo) return;               // a newer edit is on its way; its answer wins
      if (r.models) MODELS = r.models;
      if (r.state) { STATE = r.state; render(); }
    } catch (_) { toast('That change could not be saved.', true); } finally { saving--; if (!saving && STATE) { remember(); renderPending(); } }
  }
  async function setEngine(mode) {
    const r = await api('/api/settings', 'POST', { engine_mode: mode });
    if (r.settings) SETTINGS = r.settings;
    if (r.state) STATE = r.state;
    render();
  }
  async function refresh() { try { STATE = await api('/api/state'); render(); } catch (_) {} }

  /* ================================================================ Popover: file picker and profiles */
  const pop = $('pop');
  let popFrom = null;
  const KIND = {
    model: { key: 'model_path', items: () => MODELS.models, none: 'No model', title: 'Select model_path', filter: 'gguf' },
    draft: { key: 'draft_path', items: () => MODELS.drafters, none: 'No drafter', title: 'Select draft_path', filter: 'gguf', built: () => caps().has_builtin_drafter && (caps().builtin_drafter_label || 'Built-in drafter') },
    vocab: { key: 'vocab_path', items: () => MODELS.vocabs, none: 'No draft vocabulary', title: 'Select vocab_path', filter: 'bin', built: () => STATE.default_vocab_path && base(STATE.default_vocab_path) },
    mmproj: { key: 'mmproj_path', items: () => MODELS.mmprojs, none: 'No vision, text only', title: 'Select mmproj_path', filter: 'gguf', built: () => caps().has_builtin_vision && (caps().builtin_vision_label || 'Built-in vision') }
  };
  const usable = kd => (kd.items() || []).filter(x => x.compatible !== false);

  /* name of the model's file, or of one of its parts, that is not on disk */
  const goneModel = () => (STATE.missing_files || {}).model_path || '';
  const normArch = a => { const s = String(a || '').toLowerCase(); return s === 'muse_glimmer' ? 'muse-glimmer' : s; };
  const sanitizeLoraId = s => String(s || '').toLowerCase().replace(/[^a-z0-9_-]+/g, '-').replace(/-+/g, '-').replace(/^[-_]+|[-_]+$/g, '').slice(0, 64) || 'lora';
  const cleanLoraUserId = s => String(s || '').replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 64);
  const loraScanned = p => (MODELS.loras || []).find(x => x.path === p) || null;
  const loraArchOf = sc => (sc && (sc.arch || (sc.caps && sc.caps.arch))) || '';
  const loraArchMismatch = sc => { const la = normArch(loraArchOf(sc)), ma = normArch(caps().arch); return !!(la && ma && la !== ma); };
  const fmtScale = v => { const n = Number(v); if (!isFinite(n)) return '1'; return String(Number(clamp(n, 0, 100).toFixed(4))); };

  function loraSummary() {
    const arr = Array.isArray(STATE && STATE.config && STATE.config.loras) ? STATE.config.loras : [];
    const en = arr.filter(x => x && x.enabled && x.path);
    const defs = en.filter(x => x.default_on);
    let warns = 0;
    for (const l of en) {
      if ((STATE.missing_files || {})['lora:' + l.path] || loraArchMismatch(loraScanned(l.path))) warns++;
    }
    const text = en.length ? en.length + (en.length === 1 ? ' LoRA' : ' LoRAs') + ' · ' + defs.length + ' default'
      : arr.length ? arr.length + (arr.length === 1 ? ' LoRA (off)' : ' LoRAs (off)') : 'No LoRA adapters';
    return { total: arr.length, enabled: en.length, defaults: defs.length, warns, text };
  }

  function nextUniqueLoraId(baseId, arr) {
    const used = new Set((arr || []).map(x => String(x.id || '').toLowerCase()));
    let id = baseId || 'lora', n = 2;
    while (used.has(id.toLowerCase())) id = baseId + '-' + n++;
    return id;
  }

  function commitLoras(next) {
    const clean = (next || []).filter(x => x && String(x.path || '').trim()).map(x => {
      const p = String(x.path).trim();
      const id = cleanLoraUserId(x.id) || sanitizeLoraId(base(p).replace(/\.gguf$/i, ''));
      const sc = isFinite(Number(x.scale)) ? clamp(Number(x.scale), 0, 100) : 1.0;
      return { id, path: p, scale: Number(sc.toFixed(4)), enabled: x.enabled !== false, default_on: x.default_on !== false };
    });
    return patch({ loras: clean }, { recompute: true });
  }

  function addLora(rawPath, sc) {
    const p = String(rawPath || '').trim();
    if (!p) return;
    const cur = Array.isArray(STATE.config.loras) ? STATE.config.loras.slice() : [];
    const dup = cur.find(x => x.path === p);
    if (dup) { toast('LoRA “' + dup.id + '” is already in the list.'); return; }
    const stem = base(p).replace(/\.gguf$/i, '');
    const id = nextUniqueLoraId((sc && sc.id) || sanitizeLoraId(stem), cur);
    cur.push({ id, path: p, scale: 1.0, enabled: true, default_on: true });
    commitLoras(cur);
  }

  let loraDrag = false;
  function syncLoras() {
    if (!STATE || !STATE.config) return;
    const arr = Array.isArray(STATE.config.loras) ? STATE.config.loras : [];
    const scanned = MODELS.loras || [];
    const sum = loraSummary();

    const ov = $('ov-loras');
    if (ov) {
      setText(ov.children[0], sum.text);
      const ovSub = sum.warns ? (sum.warns === 1 ? '1 warning' : sum.warns + ' warnings')
        : !arr.length && scanned.length ? scanned.length + ' found' : '';
      setText(ov.children[1], ovSub);
      ov.classList.toggle('none', !sum.enabled);
      ov.classList.toggle('lora-warn', sum.warns > 0);
      ov.title = arr.length ? arr.map(l => l.id + ' (' + fmtScale(l.scale) + (l.enabled ? (l.default_on ? ', default' : ', on-demand') : ', off') + '): ' + l.path).join('\n') : 'Add or manage GGUF LoRA adapters';
      ov.setAttribute('aria-label', 'LoRA adapters: ' + sum.text);
    }

    const badge = $('lora-summary-badge');
    if (badge) {
      setText(badge, sum.enabled ? sum.text : arr.length ? sum.text : 'None');
      badge.classList.toggle('on', sum.enabled > 0);
    }

    const sp = $('lora-scan-pick');
    if (sp) {
      const compatN = scanned.filter(x => !loraArchMismatch(x)).length;
      setText(sp.children[0], scanned.length ? 'Add from scanned LoRAs (' + scanned.length + ' found)' : 'No scanned LoRAs in model folders');
      setText(sp.children[1], scanned.length && caps().arch ? compatN + ' match arch' : '');
      sp.classList.toggle('none', !scanned.length);
    }

    const host = $('lora-list');
    if (!host || loraDrag) return;
    const active = document.activeElement;
    const editingHere = !!(active && host.contains(active) && active.matches('input.txt'));
    const sig = JSON.stringify({
      arr,
      mArch: caps().arch || '',
      nat: isNative(),
      miss: Object.keys(STATE.missing_files || {}).filter(k => k.startsWith('lora:')),
      sc: scanned.map(x => [x.path, x.arch, x.size_bytes || x.total_bytes, x.alpha, x.has_alpha])
    });
    if (host._s === sig) return;
    if (editingHere && host._struct === JSON.stringify(arr.map(x => [x.path, x.enabled, x.default_on]))) return;
    host._s = sig;
    host._struct = JSON.stringify(arr.map(x => [x.path, x.enabled, x.default_on]));

    if (!arr.length) {
      host.innerHTML = '<p class="empty">No LoRA adapters configured. Pick one from your model folders, browse for a .gguf file, or paste a path above.</p>';
      return;
    }
    const ma = caps().arch || '';
    host.innerHTML = arr.map((l, i) => {
      const sc = loraScanned(l.path);
      const lArch = loraArchOf(sc);
      const mismatch = loraArchMismatch(sc);
      const missing = !!(STATE.missing_files || {})['lora:' + l.path];
      const scaleVal = isFinite(Number(l.scale)) ? clamp(Number(l.scale), 0, 100) : 1.0;
      const sliderVal = clamp(scaleVal, 0, 2);
      const pPct = (sliderVal / 2).toFixed(4);
      const sz = sc ? fmtBytes(sc.size_bytes || sc.total_bytes) : '';
      const alphaTxt = sc && sc.has_alpha && sc.alpha > 0 ? 'α=' + trim0(Number(sc.alpha).toFixed(1)) : '';
      const tags = [];
      if (lArch) tags.push('<span class="lora-tag' + (mismatch ? ' bad' : '') + '" title="Detected LoRA architecture">' + esc(lArch) + '</span>');
      if (mismatch) tags.push('<span class="lora-tag bad" title="Adapter architecture differs from selected model (' + esc(ma) + ')">Arch mismatch</span>');
      if (missing) tags.push('<span class="lora-tag bad" title="File was not found on disk">Missing file</span>');
      if (alphaTxt) tags.push('<span class="lora-tag">' + esc(alphaTxt) + '</span>');
      if (sz) tags.push('<span class="lora-tag num">' + esc(sz) + '</span>');
      if (!isNative() && l.enabled && !l.default_on) tags.push('<span class="lora-tag" title="Valinor Classic only loads Always-on adapters at startup">Native only (on-demand)</span>');
      return '<div class="lora-card' + (l.enabled ? '' : ' off') + '" data-lidx="' + i + '">' +
        '<div class="lora-top">' +
          '<label class="sw" data-help="loras"><input type="checkbox" data-la="enabled"' + (l.enabled ? ' checked' : '') + ' aria-label="Enable LoRA ' + esc(l.id) + '"><span>Enabled</span></label>' +
          '<label class="lora-id-wrap" data-help="lora_id"><span>ID</span><input type="text" class="txt mono lora-id-in" data-la="id" value="' + esc(l.id) + '" placeholder="adapter-id" autocomplete="off" spellcheck="false" aria-label="LoRA adapter ID"></label>' +
          '<label class="sw" data-help="lora_default_on"><input type="checkbox" data-la="default_on"' + (l.default_on ? ' checked' : '') + (!l.enabled ? ' disabled' : '') + ' aria-label="Always-on default for ' + esc(l.id) + '"><span>Always-on</span></label>' +
          '<button type="button" class="link lora-rm" data-la="remove" aria-label="Remove LoRA ' + esc(l.id) + '">Remove</button>' +
        '</div>' +
        '<div class="lora-scale-row">' +
          '<span data-help="lora_scale">Scale</span>' +
          '<div class="slide lora-slide" style="--p:' + pPct + '"><div class="slide-bar"><i></i></div><input type="range" min="0" max="2" step="0.05" value="' + sliderVal.toFixed(2) + '" data-la="scale-range" aria-label="Scale slider for ' + esc(l.id) + '"' + (!l.enabled ? ' disabled' : '') + '></div>' +
          '<input type="number" class="txt numin lora-scale-num" min="0" max="10" step="0.05" value="' + esc(fmtScale(scaleVal)) + '" data-la="scale-num" aria-label="Scale value for ' + esc(l.id) + '"' + (!l.enabled ? ' disabled' : '') + '>' +
        '</div>' +
        '<div class="lora-sub"><span class="lora-path" title="' + esc(l.path) + '">' + esc(l.path) + '</span>' + tags.join('') + '</div>' +
      '</div>';
    }).join('');
  }

  function syncPicks() {
    const has = !!STATE.config.model_path;
    for (const b of $$('[data-pick]')) {
      if (b.dataset.pick === 'lora' || b.dataset.pick === 'lora-ov') continue;
      const kd = KIND[b.dataset.pick], v = STATE.config[kd.key], it = (kd.items() || []).find(x => x.path === v);
      const gone = v && has && (STATE.missing_files || {})[kd.key];
      let name, size = '';
      if (!has && kd !== KIND.model) name = 'Choose a model first';
      else if (!v) name = kd === KIND.model ? 'Choose a model' : usable(kd).length || (kd.built && kd.built()) ? kd.none : kd.none + ' (none found for this model)';
      else if (v === '__model_default__') { name = kd.built && kd.built() || 'Model default'; size = 'Model default'; }
      else { name = it ? it.display_name : base(v); size = gone ? 'Missing' : it ? fmtBytes(it.total_bytes) : 'Own file'; }
      setText(b.children[0], name); setText(b.children[1], size);
      b.classList.toggle('none', !v || !has); b.classList.toggle('gone', !!gone); b.disabled = !has && kd !== KIND.model;
      b.title = (gone ? 'Missing: ' + gone + '\n' : '') + (v && v !== '__model_default__' ? v : '');
      b.setAttribute('aria-label', FIELDS[kd.key].l + ': ' + name + (gone ? ', missing' : ''));
    }
  }
  function openPop(from, html, width) {
    closePop();
    popFrom = from; from.setAttribute('aria-expanded', 'true');
    pop.innerHTML = html; pop.hidden = false;
    const r = from.getBoundingClientRect(), w = Math.min(Math.max(r.width, width), innerWidth - 24);
    pop.style.width = w + 'px';
    pop.style.left = clamp(r.left + w > innerWidth - 12 ? r.right - w : r.left, 12, innerWidth - w - 12) + 'px';   // near the right edge, line up with the button's right side
    const below = innerHeight - r.bottom - 18, above = r.top - 18, up = below < Math.min(pop.scrollHeight, 300) && above > below;
    pop.style.maxHeight = Math.min(440, up ? above : below) + 'px';
    pop.style.top = up ? 'auto' : r.bottom + 6 + 'px';
    pop.style.bottom = up ? innerHeight - r.top + 6 + 'px' : 'auto';
    const sel = pop.querySelector('[aria-selected="true"]') || pop.querySelector('.opt, input');
    if (sel) { sel.focus({ preventScroll: true }); sel.scrollIntoView({ block: 'nearest' }); }
  }
  function closePop(refocus) {
    if (!popFrom) return;
    const f = popFrom; popFrom = null;
    f.setAttribute('aria-expanded', 'false'); pop.hidden = true; pop.innerHTML = '';
    if (refocus) f.focus();
  }
  const optHtml = (v, name, meta, size, on) => '<button type="button" class="opt" role="option" aria-selected="' + !!on + '" data-v="' + esc(v) + '">' + ico('check') + '<b>' + esc(name) + '</b><span class="s">' + esc(size || '') + '</span>' + (meta ? '<span class="m">' + esc(meta) + '</span>' : '') + '</button>';
  const metaOf = it => [it.caps && it.caps.family_label, it.caps && it.caps.expert_count > 0 && it.caps.expert_count + ' experts', it.shard_count > 1 && it.shard_count + ' files'].filter(Boolean).join(', ');

  function openLoraPicker(btn, isOverview) {
    const scanned = (MODELS.loras || []).slice().sort((a, b) => Number(loraArchMismatch(a)) - Number(loraArchMismatch(b)) || String(a.name || a.display_name).localeCompare(String(b.name || b.display_name)));
    const cur = Array.isArray(STATE.config.loras) ? STATE.config.loras : [];
    const curPaths = new Set(cur.map(x => x.path));
    let h = '<div class="opts" role="listbox" aria-label="LoRA adapters">';
    if (isOverview && cur.length) {
      h += '<p class="lora-sec-h">Configured (' + cur.length + ')</p>';
      h += cur.map(l => {
        const sc = loraScanned(l.path), arch = loraArchOf(sc), mis = loraArchMismatch(sc);
        const badges = [
          '<span class="lora-tag' + (l.enabled ? ' on' : '') + '">' + (l.enabled ? (l.default_on ? 'Default' : 'On-demand') : 'Disabled') + '</span>',
          '<span class="lora-tag num">×' + esc(fmtScale(l.scale)) + '</span>',
          arch ? '<span class="lora-tag' + (mis ? ' bad' : '') + '">' + esc(arch) + '</span>' : '',
          mis ? '<span class="lora-tag bad">Arch mismatch</span>' : ''
        ].filter(Boolean).join('');
        return '<button type="button" class="opt" role="option" aria-selected="true" data-lora-manage="1">' + ico('check') + '<b>' + esc(l.id) + '</b><span class="s">' + esc(base(l.path)) + '</span><span class="tags">' + badges + '</span></button>';
      }).join('');
    }
    if (scanned.length) {
      if (isOverview) h += '<p class="lora-sec-h">Quick-add scanned LoRA</p>';
      h += scanned.map(it => {
        const arch = loraArchOf(it), mis = loraArchMismatch(it), added = curPaths.has(it.path);
        const badges = [
          arch ? '<span class="lora-tag' + (mis ? ' bad' : '') + '">' + esc(arch) + '</span>' : '<span class="lora-tag">arch unknown</span>',
          mis ? '<span class="lora-tag bad">Arch mismatch</span>' : '',
          it.has_alpha && it.alpha > 0 ? '<span class="lora-tag">α=' + esc(trim0(Number(it.alpha).toFixed(1))) + '</span>' : '',
          it.tensor_count > 0 ? '<span class="lora-tag num">' + num(it.tensor_count) + ' tensors</span>' : '',
          added ? '<span class="lora-tag on">Added</span>' : ''
        ].filter(Boolean).join('');
        return '<button type="button" class="opt" role="option" aria-selected="' + added + '" data-v="' + esc(it.path) + '">' + ico('check') +
          '<b>' + esc(it.name || it.display_name || base(it.path)) + '</b><span class="s">' + esc(fmtBytes(it.size_bytes || it.total_bytes)) + '</span>' +
          '<span class="tags">' + badges + '</span></button>';
      }).join('');
    } else {
      h += '<p class="path" style="font-family:inherit">No LoRA adapter .gguf files found in your model folders.</p>';
    }
    h += '</div><div class="pfoot"><button type="button" class="link" data-pact="browse-lora">Browse .gguf…</button>' +
      (isOverview ? '<button type="button" class="link" data-pact="go-loras">Configure in Tuning…</button>' : '') +
      '<button type="button" class="link" data-pact="rescan">Rescan folders</button></div>';
    openPop(btn, h, 460);
    pop.dataset.kind = isOverview ? 'lora-ov' : 'lora';
  }

  async function browseLora() {
    const r = await api('/api/dialog/file', 'POST', { title: 'Select LoRA Adapter (.gguf)', filter: 'lora' });
    if (r.ok && r.path) addLora(r.path, loraScanned(r.path));
    else if (!r.has_gui) toast('No file dialog is available here. Paste a file path or add its folder under Settings.', true);
  }

  function openPicker(btn) {
    if (btn.dataset.pick === 'lora' || btn.dataset.pick === 'lora-ov') return openLoraPicker(btn, btn.dataset.pick === 'lora-ov');
    const kd = KIND[btn.dataset.pick], v = STATE.config[kd.key], items = usable(kd), built = kd.built && kd.built();
    let h = '<div class="opts" role="listbox" aria-label="' + esc(FIELDS[kd.key].l) + '" data-kind="' + btn.dataset.pick + '">';
    if (built) h += optHtml('__model_default__', built, kd === KIND.vocab ? 'Model default, found next to the model' : 'Model default, built into the model file', '', v === '__model_default__');
    h += items.map(it => optHtml(it.path, it.display_name, metaOf(it), fmtBytes(it.total_bytes), it.path === v)).join('');
    if (v && v !== '__model_default__' && !items.some(x => x.path === v)) h += optHtml(v, base(v), 'Chosen by hand', '', true);
    if (kd !== KIND.model || v) h += optHtml('', kd.none, '', '', !v);
    if (!items.length && !built) h += '<p class="path" style="font-family:inherit">Nothing in your model folders matches' + (kd === KIND.model ? '.' : ' this model.') + '</p>';
    h += '</div>' + (v && v !== '__model_default__' ? '<p class="path">' + esc(v) + '</p>' : '') +
      '<div class="pfoot"><button type="button" class="link" data-pact="browse">Browse…</button><button type="button" class="link" data-pact="rescan">Rescan folders</button></div>';
    openPop(btn, h, 440);
    pop.dataset.kind = btn.dataset.pick;
  }
  async function browse(kind) {
    const kd = KIND[kind], r = await api('/api/dialog/file', 'POST', { title: kd.title, filter: kd.filter });
    if (r.ok && r.path) await patch({ [kd.key]: r.path });
    else if (!r.has_gui) toast('No file dialog is available here. Add the folder under Settings instead.', true);
  }
  async function rescan() {
    toast('Looking through your model folders…');
    const r = await api('/api/models/rescan', 'POST');
    if (r.models) { MODELS = r.models; await refresh(); const nl = (MODELS.loras || []).length; toast(num((MODELS.models || []).length) + ' models' + (nl ? ', ' + num(nl) + (nl === 1 ? ' LoRA' : ' LoRAs') : '') + ' found.'); }
  }

  function openProfiles(btn) {
    const ps = STATE.profiles || [], cur = STATE.active_profile;
    openPop(btn, '<div class="opts" role="listbox" aria-label="Saved profiles">' + (ps.length ? ps.map(p => optHtml(p, p, '', '', p === cur)).join('') : '<h3>No saved profiles</h3><p class="path" style="font-family:inherit;padding:0 10px 6px">A profile keeps the model and every setting, so you can switch back in one click.</p>') + '</div>' +
      '<div class="save"><label for="pf-name">Save the current setup as</label><form id="pf-form"><input type="text" class="txt" id="pf-name" value="' + esc(cur || '') + '" autocomplete="off"><button type="submit" class="btn solid">Save</button></form></div>' +
      '<div class="pfoot flat"><button type="button" class="link" data-pact="reset">Reset to safe defaults</button>' + (cur ? '<button type="button" class="link" data-pact="delprof">Delete this profile</button>' : '') + '</div>', 330);
    pop.dataset.kind = 'profile';
  }
  pop.addEventListener('submit', async e => {
    e.preventDefault();
    const name = $('pf-name').value.trim();
    if (!name) { toast('Give the profile a name first.', true); $('pf-name').focus(); return; }
    const r = await api('/api/profiles/save', 'POST', { name });
    if (!r.ok) { toast(r.error || 'The profile could not be saved.', true); return; }
    closePop(true); await refresh(); toast('Saved “' + name + '”.');
  });
  pop.addEventListener('click', async e => {
    const o = e.target.closest('.opt'), a = e.target.closest('[data-pact]'), kind = pop.dataset.kind;
    if (o && kind === 'profile') {
      const name = o.dataset.v; closePop(true);
      const r = await api('/api/profiles/load', 'POST', { name });
      if (r.models) MODELS = r.models;
      if (r.ok && r.state) { patchNo++; STATE = r.state; render(); toast('Loaded “' + name + '”.'); } else toast(r.error || 'The profile could not be loaded.', true);
    } else if (o && (kind === 'lora' || kind === 'lora-ov')) {
      const manage = o.dataset.loraManage;
      const p = o.dataset.v;
      closePop(true);
      if (manage) goSection('loras');
      else if (p) addLora(p, loraScanned(p));
    } else if (o) { closePop(true); if (o.dataset.v !== STATE.config[KIND[kind].key]) patch({ [KIND[kind].key]: o.dataset.v }); }
    else if (a) {
      const act = a.dataset.pact;
      if (act === 'browse') { closePop(true); browse(kind); }
      else if (act === 'browse-lora') { closePop(true); browseLora(); }
      else if (act === 'go-loras') { closePop(false); goSection('loras'); }
      else if (act === 'rescan') { closePop(true); rescan(); }
      else if (act === 'reset') { closePop(true); const r = await api('/api/reset-defaults', 'POST'); if (r.state) { patchNo++; STATE = r.state; render(); toast('Settings are back to safe defaults. Your files are unchanged.'); } }
      else if (act === 'delprof') {
        if (!a.classList.contains('bad')) { a.classList.add('bad'); a.textContent = 'Click again to delete'; return; }
        const name = STATE.active_profile; closePop(true);
        const r = await api('/api/profiles/delete', 'POST', { name });
        if (r.ok) { await refresh(); toast('Deleted “' + name + '”.'); }
      }
    }
  });
  pop.addEventListener('keydown', e => {
    if (e.target.matches('input')) return;
    const all = $$('.opt', pop), i = all.indexOf(document.activeElement);
    const to = { ArrowDown: i + 1, ArrowUp: i - 1, Home: 0, End: all.length - 1 }[e.key];
    if (to !== undefined && all.length) { e.preventDefault(); all[clamp(to, 0, all.length - 1)].focus(); }
  });
  pop.addEventListener('focusout', e => { if (e.relatedTarget && !pop.contains(e.relatedTarget) && e.relatedTarget !== popFrom) closePop(); });
  document.addEventListener('pointerdown', e => { if (popFrom && !pop.contains(e.target) && !popFrom.contains(e.target)) closePop(); });
  addEventListener('resize', () => { closePop(); draw(); });
  $('views').addEventListener('scroll', () => { closePop(); hideTip(); spy(); }, { passive: true });

  /* ================================================================ Memory stack */
  const gpusOf = hw => { const all = (hw && hw.gpus) || [], d = all.filter(g => g.is_discrete); return d.length ? d : all.filter(g => g.is_amd); };
  const shortGpu = n => String(n || 'GPU').replace(/\(TM\)/g, '').replace(/^AMD\s+/, '').replace(/^Radeon\s+/, '').replace(/^(RX|PRO)\s+/, '').trim() || 'GPU';
  const pendingRestart = () => !!(STATE && STATE.diff && STATE.diff.requires_restart);
  const LABEL_IDS = ['free', 'over', 'limit', 'other', 'rest', 'lora', 'vision', 'work', 'context', 'pool', 'weights'];
  let labelEls = null;

  function planParts(est) {
    if (!est || !est.available) return [];
    const moe = caps().expert_count > 0, drafting = !!STATE.config.draft_path && String(STATE.config.draft_nmax) !== '0';
    const p = [
      { id: 'weights', n: 'Weights', m: est.weights_mib },
      { id: 'pool', n: moe ? (drafting ? 'Experts, draft' : 'Experts') : 'Drafter', m: est.dynamic_mib },
      { id: 'context', n: 'Context', m: est.kv_mib },
      { id: 'work', n: 'Workspace', m: est.scratch_mib },
      { id: 'vision', n: 'Vision', m: est.vision_mib },
      { id: 'lora', n: 'LoRA', m: est.lora_mib }
    ];
    const gap = (est.total_vram_mib || 0) - p.reduce((s, x) => s + (x.m || 0), 0);
    if (gap > 64) p.push({ id: 'rest', n: 'Reserve', m: gap });
    return p.filter(x => x.m > 0);
  }

  /* One-click ways out when a plan does not fit, using only settings the launcher already has */
  const tooBig = est => { const by = (est.total_vram_mib || 0) - (est.budget_vram_mib || 0); return est.budget_vram_mib && by > 50 ? 'Too big by ' + gib(by) + ' GiB' : 'Too big for this GPU'; };
  const kctx = n => (n % 1024 ? num(n) : n >= 1048576 && n % 1048576 === 0 ? n / 1048576 + 'M' : n / 1024 + 'K');
  function fixes() {
    const c = STATE.config, e = STATE.vram_estimate || {}, out = [], other = [['Choose another model', 'model']];
    if (goneModel()) return [...other, ['Check again', 'rescan']];
    if (overByOthers(e) && (e.total_vram_mib || 0) - (e.kv_mib || 0) > e.budget_vram_mib) return [];   // nothing here helps, the other app has to go
    if (e.fits === false && (e.total_vram_mib || 0) - (e.kv_mib || 0) > e.budget_vram_mib) return other;   // too big even with no context at all
    if (c.n_ctx > 8192) { const v = Math.max(8192, Math.floor(c.n_ctx / 2 / 1024) * 1024); out.push(['Context to ' + kctx(v), { n_ctx: v }]); }
    if (c.kv_type_k === 'f16' || c.kv_type_v === 'f16' || c.kv_type_v === 'q8_0') out.push(['KV cache to q8 / q4', { kv_type_k: 'q8_0', kv_type_v: 'q4_0' }]);
    if (c.kv_host_sparse === 'off') out.push(['Sparse KV to Auto', { kv_host_sparse: 'auto' }]);
    return out.length ? out : other;
  }
  function renderFixes(el, on) {
    const list = on ? fixes() : [], sig = JSON.stringify(list);
    el.hidden = !list.length;
    if (el._s === sig) return;
    el._s = sig;
    el.innerHTML = list.map(([l, p]) => '<button type="button" class="btn sm" data-fix="' + esc(JSON.stringify(p)) + '">' + esc(l) + '</button>').join('');
  }

  /* The Classic estimate says how much KV cache moved to RAM (kv_host_mib). The Native dry run only says that some did. VRAM per
     token is constant for a given model and KV setup, so there the rate seen while nothing was offloaded gives the missing part.
     0 means not known yet. */
  const kvRate = {};
  let kvRam = null;
  function trackKv(est) {
    if (saving || est.pending) return;                 // settings and estimate are briefly out of step
    const c = STATE.config, key = [c.model_path, c.kv_type_k, c.kv_type_v, est.world_size, STATE.effective_engine].join('|');
    const was = kvRam;
    if (!est.available || !est.kv_host_sparse) { kvRam = null; if (est.available && c.n_ctx > 0) kvRate[key] = est.kv_mib / c.n_ctx; }
    else kvRam = { model: c.model_path, mib: est.kv_host_mib || Math.max(0, (kvRate[key] || 0) * c.n_ctx - est.kv_mib) * Math.max(1, est.world_size || 1) };
    if (trackKv.seen && kvRam && !was) trackKv.flip = true;
    trackKv.seen = true;
  }
  /* it would fit if no other app used the GPU */
  const overByOthers = est => est.fits === false && est.idle_budget_mib > est.budget_vram_mib && est.total_vram_mib <= est.idle_budget_mib;
  function renderKv(est) {
    const per = est.world_size > 1 && STATE.config.topology !== 3 ? ' GiB per card' : ' GiB', left = (est.kv_mib < 52 ? 'under 0.1' : gib(est.kv_mib)) + per, big = kvRam && kvRam.mib > 50 ? gib(kvRam.mib) + ' GiB' : '';
    const text = !est.available ? '\u00a0'
      : !kvRam ? (STATE.config.kv_host_sparse === 'on' && !est.pending ? 'This model keeps it in VRAM, ' : 'In VRAM, ') + left
      : est.kv_mib <= 1 ? 'All in RAM' + (big ? ', ' + big : '')
      : (big ? big + ' in RAM, ' : 'Partly in RAM, ') + left + ' in VRAM';
    const el = $('kv-where'), why = document.querySelector('[data-why="kv_host_sparse"]');
    setText(el.lastChild, text); el.classList.toggle('inram', !!kvRam);
    setText(why, text); why.hidden = !est.available; why.classList.toggle('inram', !!kvRam);
    for (const s of $$('.seg[data-k="kv_host_sparse"]')) s.classList.toggle('lit', !!kvRam);
    if (trackKv.flip) {                                // one flash at the moment it moves
      trackKv.flip = false;
      for (const n of [el, why]) { n.classList.remove('flip'); void n.offsetWidth; n.classList.add('flip'); }
    }
  }

  let memInfo = null;        // the panel in words, for the hover box while it is collapsed
  let loaded = null;         // GiB per part as the running server was started, so pending edits can show what grows
  function renderMemory() {
    if (!STATE) return;
    const est = STATE.vram_estimate || {}, hw = (TELE && TELE.hw) || {}, gpus = gpusOf(hw), run = runState();
    const live = run === 'ready' || run === 'busy', loading = run === 'loading', hold = pendingRestart();
    const same = STATE.config.topology === 3, ws = est.available ? Math.max(1, est.world_size || 1) : 0, mult = same ? ws : 1;
    const parts = planParts(est).map(p => ({ ...p, m: p.m * mult })); let planned = parts.reduce((s, p) => s + p.m, 0);
    const over = est.available && !est.fits, squeezed = over && overByOthers(est), gone = !live && !loading && goneModel();

    trackKv(est); renderKv(est);

    /* words */
    let t, s;
    const per = ws > 1 && !same ? ' on each card' : '', usableG = gib(est.budget_vram_mib), totG = gib(est.total_vram_mib);
    if (gone) { t = 'Model file missing'; s = gone === base(STATE.config.model_path) ? 'Can’t find ' + gone + '.' : gone + ' is missing. This model needs all of its parts.'; }
    else if (!est.available) { t = STATE.config.model_path ? 'Memory' : 'Empty'; s = STATE.config.model_path ? 'No estimate for this model yet.' : 'Pick a model to see how it fills your GPU memory.'; }
    else {
      const pct = est.budget_vram_mib ? est.total_vram_mib / est.budget_vram_mib * 100 : 0, moe = caps().expert_count > 0;
      const verdict = squeezed ? 'Short by ' + gib(est.total_vram_mib - est.budget_vram_mib) + ' GiB' : over ? tooBig(est) : pct >= 85 && !moe ? 'Fits, but tight' : 'Fits';
      s = totG + (est.budget_vram_mib ? ' of ' + usableG + ' usable GiB' : ' GiB') + per;
      const xs = [];
      if (est.host_stream_ffn_layers > 0) xs.push(est.host_stream_ffn_layers + (est.host_stream_ffn_layers === 1 ? ' layer' : ' layers') + ' streamed from RAM');
      if (est.host_embed) xs.push('embeddings kept in RAM');
      if (est.kv_host_sparse) xs.push('part of the context in RAM');
      if (est.pending) t = 'Checking the fit';
      else if (loading) t = 'Loading';
      else if (live && hold) t = 'After restart: ' + verdict[0].toLowerCase() + verdict.slice(1);
      else if (live) t = over ? verdict : 'Loaded';
      else t = run === 'error' && oom && !over ? 'Should fit, but ran out' : verdict;
      if (squeezed) s = 'Other apps are using ' + gib(est.other_vram_mib) + ' GiB. Without them this fits.';
      else if (over && est.summary) s = est.summary;
      else if (xs.length) s += ', ' + list(xs);
      else if (!over && moe && pct >= 85) s += '. The expert cache takes whatever is left.';
      if (!over && !(live && !hold) && est.idle_budget_mib - est.budget_vram_mib > 500) s += (s.endsWith('.') ? ' ' : '. ') + 'Other apps are using ' + gib(est.other_vram_mib) + ' GiB.';
    }
    setText($('v-title'), t); setText($('v-sub'), s);
    document.querySelector('.verdict').classList.toggle('bad', !!gone || (!!over && !est.pending));
    const help = !!gone || (over && !loading);
    renderFixes($('v-fixes'), help);
    $('n-fit').hidden = !(slim && help); setText($('n-fit-text'), t); renderFixes($('n-fixes'), slim && help);
    memInfo = { t, s, bad: !!gone || (!!over && !est.pending) };

    if (live && !hold && est.available && !est.pending) { loaded = Object.fromEntries(parts.map(p => [p.id, p.m])); loaded.ram = kvRam ? kvRam.mib : 0; }
    else if (!live) loaded = null;

    /* geometry */
    const box = $('towers'), W = box.clientWidth, H = box.clientHeight;
    if (!W || !gpus.length) return;
    const order = gpus.map((g, i) => ({ g, i, on: same ? i === 0 : i < ws })).sort((a, b) => (ws ? a.on - b.on : 0) || a.i - b.i);
    for (const o of order) {
      other[o.i] = Math.min(o.g.other_vram_mib || 0, o.g.vram_used_mib || 0);
    }
    /* a loaded server that uses more than estimated: the difference is its working memory, not another app */
    if (live && !hold) {
      const w = parts.find(p => p.id === 'work'), more = Math.min(...order.filter(o => o.on).map(o => (o.g.vram_used_mib || 0) - other[o.i] - planned));
      if (w && more > 200 && more < Infinity) { w.m += more; planned += more; }
    }
    const maxTot = Math.max(...gpus.map(g => g.vram_total_mib || 1)), top = Math.max(maxTot, ...order.map(o => (o.on ? planned : 0) + (other[o.i] || 0)));
    const head = slim ? 4 : 42, k = (H - head) / top, n = order.length, gapT = slim ? 6 : 10, tw = slim ? Math.min(34, (W - gapT * (n - 1)) / n) : Math.min(150, (W - 142 - gapT * (n - 1)) / n), x0 = slim ? (W - n * tw - (n - 1) * gapT) / 2 : 0;
    const set = $('tower-set');
    while (set.children.length < n) set.insertAdjacentHTML('beforeend', '<div class="tower"><div class="tower-cap"><b></b><span></span></div></div>');
    while (set.children.length > n) set.lastChild.remove();

    let ref = null;
    order.forEach((o, x) => {
      const el = set.children[x], tot = o.g.vram_total_mib || 1, left = x0 + x * (tw + gapT);
      el.style.left = left + 'px'; el.style.width = tw + 'px'; el.style.height = tot * k + 'px';
      el.classList.toggle('idle', ws > 0 && !o.on);
      const cap = el.firstChild;
      setText(cap.children[0], shortGpu(o.g.name)); cap.title = o.g.name;
      setText(cap.children[1], gib(o.g.vram_used_mib) + ' of ' + trim0(gib(tot)));
      const mine = (o.on ? parts : []).concat(other[o.i] > 120 ? [{ id: 'other', n: 'Other apps', m: other[o.i] }] : []);
      const fill = live && !hold ? Math.min(planned, o.g.vram_used_mib) : live || loading ? Math.max(0, (o.g.vram_used_mib || 0) - (other[o.i] || 0)) : 0;
      let at = 0;
      const seen = new Set();
      for (const p of mine) {
        seen.add(p.id);
        let b = el.querySelector('[data-b="' + p.id + '"]');
        if (!b) { b = document.createElement('div'); b.className = 'blk ' + (p.id === 'work' || p.id === 'rest' ? 'work-b' : p.id); b.dataset.b = p.id; b.innerHTML = '<i></i>'; el.appendChild(b); }
        b.style.bottom = at * k + 'px'; b.style.height = Math.max(3, p.m * k - 2) + 'px';
        b.firstChild.style.height = (p.id === 'other' ? 100 : clamp(live && hold && loaded ? (loaded[p.id] || 0) / p.m : (fill - at) / p.m, 0, 1) * 100) + '%';
        b.title = p.n + ' ' + gib(p.m) + ' GiB';
        p.from = at; at += p.m;
      }
      for (const b of $$('.blk', el)) if (!seen.has(b.dataset.b)) b.remove();
      let ov = el.querySelector('.over');
      const lim = est.budget_vram_mib || tot;
      if (over && o.on && planned > lim) {
        if (!ov) { ov = document.createElement('div'); ov.className = 'over'; el.appendChild(ov); }
        ov.style.bottom = lim * k + 'px'; ov.style.height = (planned - lim) * k + 'px';
      } else if (ov) ov.remove();
      el.firstChild.style.bottom = Math.max(tot, at) * k + 'px';
      if (o.on || !ws) ref = { mine: mine.map(p => ({ ...p })), tot, at, right: left + tw, isLimit: Math.abs(tot - (est.gpu_total_mib || 0)) < 64 };
    });
    if (!ref) return;

    /* names beside the stack, joined to it by leader lines */
    if (!labelEls) {
      labelEls = {};
      for (const id of LABEL_IDS) {
        const el = document.createElement(['free', 'over', 'limit', 'other', 'rest'].includes(id) ? 'p' : 'button');
        if (el.tagName === 'BUTTON') { el.type = 'button'; el.dataset.goto = id; el.dataset.part = id; }
        el.innerHTML = '<b></b><span></span>'; el.hidden = true; if (id === 'over') el.className = 'bad';
        labelEls[id] = el;
      }
      LABEL_IDS.slice().reverse().forEach(id => $('tlabels').appendChild(labelEls[id]));
    }
    const Y = m => H - m * k, marks = ref.mine.map(p => ({ id: p.id, n: p.n, v: gib(p.m), y: Y(p.from + p.m / 2) }));
    const free = ref.tot - ref.at, lim = est.budget_vram_mib;
    if (over) marks.push({ id: 'over', n: 'Over the limit', v: gib(planned - lim), y: Y((planned + lim) / 2) });
    else if (free > 200) marks.push({ id: 'free', n: 'Free', v: gib(free), y: Y(ref.at + free / 2) });
    if (est.available && ref.isLimit && (over || est.total_vram_mib / lim > .8)) marks.push({ id: 'limit', n: 'Usable limit', v: gib(lim), y: Y(lim) });
    marks.sort((a, b) => b.y - a.y);
    const step = 20;
    marks.forEach((m, i) => { m.ly = Math.min(m.y, H - 10); if (i) m.ly = Math.min(m.ly, marks[i - 1].ly - step); });
    const lift = marks.length ? 10 - marks[marks.length - 1].ly : 0;
    if (lift > 0) { let lo = 10; for (let i = marks.length - 1; i >= 0; i--) { marks[i].ly = Math.max(marks[i].ly, lo); lo = marks[i].ly + step; } }
    const lx = ref.right + 20;
    let path = '';
    for (const id of LABEL_IDS) {
      const el = labelEls[id], m = marks.find(q => q.id === id);
      el.hidden = !m;
      if (!m) continue;
      setText(el.children[0], m.v); setText(el.children[1], m.n);
      el.style.left = lx + 'px'; el.style.top = m.ly - 10 + 'px';
      if (id === 'limit') path += '<path class="limit" d="M' + (ref.right - tw) + ' ' + m.y.toFixed(1) + 'H' + ref.right + '"/>';
      path += '<path d="M' + (ref.right + 3) + ' ' + m.y.toFixed(1) + 'L' + (ref.right + 9) + ' ' + m.y.toFixed(1) + 'L' + (ref.right + 15) + ' ' + m.ly.toFixed(1) + 'H' + (ref.right + 18) + '"/>';
    }
    if ($('leaders')._p !== path) { $('leaders')._p = path; $('leaders').innerHTML = path; }

    /* compute load under each tower */
    const lo = $('gpu-load');
    if (lo.childElementCount !== n + 1) lo.innerHTML = order.map(() => '<div><b></b><svg aria-hidden="true"></svg></div>').join('') + '<p>GPU load</p>';
    order.forEach((o, x) => {
      const el = lo.children[x], util = Math.round(clamp(o.g.gpu_util_pct || 0, 0, 100));
      el.style.left = x * (tw + gapT) + 'px'; el.style.width = tw + 'px';
      setText(el.firstChild, util + '%');
      spark(el.lastChild, o.i === 0 && hw.history && hw.history.gpu ? hw.history.gpu : loadHist[o.i] || [], 100, 60);
    });
    lo.lastChild.style.left = lx + 'px';

    /* system RAM, on its own scale */
    const rt = hw.ram_total_mib || 1, inf = (TELE && TELE.inference) || {}, arena = TELE && TELE.server_running ? inf.arena_alloc_mib || 0 : 0;
    let own = arena || (TELE && TELE.server_running ? hw.engine_ram_mib || 0 : 0), rest = Math.max(0, (hw.ram_used_mib || 0) - own);
    const ctxRam = kvRam ? kvRam.mib : 0, ctxIn = live && loaded ? Math.min(loaded.ram || 0, ctxRam) : 0, ctxGone = live && loaded ? loaded.ram || 0 : 0;
    if (arena) rest = Math.max(0, rest - ctxGone); else own = Math.max(0, own - ctxGone);          // it is already part of what is in use
    $('ram-ctx').hidden = !(ctxRam > 50); $('ram-ctx').style.width = ctxRam / rt * 100 + '%'; $('ram-ctx').firstChild.style.width = (ctxRam ? ctxIn / ctxRam * 100 : 0) + '%';
    setText($('ram-val'), gib(hw.ram_used_mib) + ' of ' + trim0(gib(rt)) + ' GiB');
    $('ram-own').style.width = own / rt * 100 + '%'; $('ram-own').classList.toggle('experts', arena > 0);
    $('ram-other').style.width = rest / rt * 100 + '%';
    let rs;
    if (arena) {
      rs = 'Expert arena ' + gib(arena) + ': ' + [inf.arena_used_mib && gib(inf.arena_used_mib) + ' used', inf.arena_pinned_mib && gib(inf.arena_pinned_mib) + ' pinned'].filter(Boolean).join(', ');
      $('ram-sub').title = rs + (inf.arena_slots ? ', ' + num(inf.arena_slots) + ' slots' : '');
    } else rs = own > 50 ? 'Server ' + gib(own) + ', other apps ' + gib(rest) : gib(rt - (hw.ram_used_mib || 0)) + ' free';
    if (kvRam) {
      const free = rt - (hw.ram_used_mib || 0) - ctxRam;
      if (!(ctxRam > 50)) rs = 'Holds part of the context';
      else if (ctxIn < ctxRam - 1) rs = 'Context will use ' + gib(ctxRam) + ', leaving ' + gib(free) + ' free';
      else rs = 'Context ' + gib(ctxRam) + (arena ? ', expert arena ' + gib(arena) : ', server ' + gib(own) + ', other apps ' + gib(rest));
    }
    setText($('ram-sub'), rs);
    memInfo.parts = ref.mine.slice().reverse().map(p => [p.id === 'rest' ? 'work-b' : partCls(p.id), p.n, gib(p.m)]);
    if (!over && free > 200) memInfo.parts.unshift(['', 'Free', gib(free)]);
    memInfo.hw = order.map(o => [shortGpu(o.g.name), gib(o.g.vram_used_mib) + ' of ' + trim0(gib(o.g.vram_total_mib)) + ', ' + Math.round(o.g.gpu_util_pct || 0) + '% busy']).concat([['System RAM', gib(hw.ram_used_mib) + ' of ' + trim0(gib(rt))]], ctxRam > 50 ? [['Context in RAM', gib(ctxRam) + ' GiB']] : kvRam ? [['Context', 'partly in RAM']] : []);
    if (tip.on && !tip.on.dataset.help) tip.el.innerHTML = memTip();
  }
  const memTip = () => '<b>' + esc(memInfo.t) + '</b><p>' + esc(memInfo.s) + '</p><dl>' + (memInfo.parts || []).map(([c, n, v]) => (c ? '<i class="sq ' + c + '"></i>' : '') + '<dt>' + esc(n) + '</dt><dd>' + v + ' GiB</dd>').join('') + '</dl><dl>' + (memInfo.hw || []).map(([n, v]) => '<dt>' + esc(n) + '</dt><dd>' + v + '</dd>').join('') + '</dl>';

  function spark(svg, arr, max, slots = 90) {
    const w = svg.clientWidth, h = svg.clientHeight, a = arr.slice(-slots);
    if (!w || a.length < 2) { svg.innerHTML = ''; return; }
    const dx = w / (slots - 1), x0 = w - (a.length - 1) * dx;
    svg.innerHTML = '<path d="' + a.map((v, i) => (i ? 'L' : 'M') + (x0 + i * dx).toFixed(1) + ' ' + (h - 1 - clamp((v || 0) / max, 0, 1) * (h - 2)).toFixed(1)).join('') + '"/>';
  }

  /* ================================================================ Status and hero */
  function runState() {
    if (!STATE) return 'stopped';
    if (!(STATE.rocm && STATE.rocm.available)) return 'rocm';
    const p = STATE.phase || 'Stopped';
    if (trans === 'stopping') return 'stopped';
    if (/^Loading/.test(p) || trans === 'starting' || trans === 'restarting') return 'loading';
    if (p === 'Error') return 'error';
    if (!STATE.server_running) return 'stopped';
    return p === 'Prefilling' || p === 'Decoding' ? 'busy' : 'ready';
  }
  const loopback = u => String(u || '').replace(/^(https?:\/\/)(?:0\.0\.0\.0|\[::\]|::):/i, '$1127.0.0.1:');
  function serverUrl() {
    const c = STATE.config, h = c.host === '0.0.0.0' || c.host === '::' ? '127.0.0.1' : c.host || '127.0.0.1';
    return loopback(STATE.listening_url || 'http://' + h + ':' + c.port).replace(/\/$/, '');
  }
  /* What the launcher detected inside the file: the model's type and size, and the quant its tensors use. The file name is only shown
     when the file can't be read. */
  function niceName(path, c) {
    const file = base(path);
    return c && c.probed && c.type_name ? { n: c.type_name, q: c.quant_label || '', tip: file + (c.quant_detail ? '\n' + c.quant_detail : '') }
      : { n: file.replace(/\.gguf$/i, '').replace(/-\d{4,5}-of-\d{4,5}$/, ''), q: '', tip: file };
  }
  const nameOf = () => niceName(STATE.config.model_path, caps());
  const nameText = x => x.n + (x.q ? ' ' + x.q : '');
  const nameHtml = x => esc(x.n) + (x.q ? '<span class="q">' + esc(x.q) + '</span>' : '');

  function renderHero() {
    const run = runState(), has = !!STATE.config.model_path, rec = (TELE && TELE.recent_requests) || [];
    $('app').dataset.run = run;
    const words = { rocm: STATE.rocm && STATE.rocm.error_kind === 'runtime' ? 'Runtime file missing' : 'ROCm missing', error: 'Error', loading: trans === 'starting' ? 'Starting' : trans === 'restarting' ? 'Restarting' : 'Loading model', stopped: trans === 'stopping' ? 'Stopping' : 'Stopped', ready: 'Ready', busy: STATE.phase };
    setText($('st-text'), words[run] + (STATE.server_running && STATE.active_engine === 'valinor-native' && !trans ? ', Native engine' : ''));
    setText($('st-say'), run === 'busy' || run === 'ready' ? 'Server running' : words[run]);   // announced once, not on every prefill and decode
    const up = (run === 'ready' || run === 'busy') && !trans;
    $('btn-addr').hidden = !up; if (up) setText($('addr-text'), serverUrl().replace(/^https?:\/\//, ''));
    $('btn-chat').hidden = !up;
    const running = STATE.server_running || run === 'loading';
    $('btn-stop').hidden = !(running || trans === 'stopping'); $('btn-stop').disabled = !!trans;
    setText($('btn-stop'), trans === 'stopping' ? 'Stopping…' : run === 'loading' ? 'Cancel' : 'Stop');
    $('btn-start').hidden = running || trans === 'stopping' || !has; $('btn-start').disabled = run === 'rocm' || !!trans;
    const est = STATE.vram_estimate || {}, over = !!est.available && est.fits === false;
    setText($('btn-start'), over ? 'Start anyway' : run === 'error' ? 'Start again' : 'Start server');
    $('btn-start').classList.toggle('solid', !over && !goneModel());

    const cold = (STATE.diff && STATE.diff.cold_fields) || [], swap = running && cold.includes('Model');
    if (running && !swap && has) runTitle = nameOf();
    const title = !has && !running ? { n: 'Choose a model', q: '', tip: '' } : (swap && runTitle) || nameOf();
    const next = swap && runTitle ? 'after restart: ' + nameText(nameOf()) : '';
    const html = nameHtml(title) + (next ? '<small>' + esc(next) + '</small>' : '');
    if ($('title')._h !== html) { $('title')._h = html; $('title').innerHTML = html; }
    if ($('title').title !== title.tip) $('title').title = title.tip;

    /* what the overview leads with */
    $('rocm').hidden = run !== 'rocm'; $('crash').hidden = run !== 'error';
    const first = !has && !running;
    $('first').hidden = !first; $('live').hidden = $('setup').hidden = first; $('cols').classList.toggle('solo', first);
    $('ld-tail').hidden = run !== 'loading'; $('chart').hidden = run === 'loading';
    $('latest').classList.toggle('on', rec.length > 0 && !first);
    if (run === 'rocm') {
      const r = STATE.rocm;
      setText($('rocm-title'), r.error_kind === 'runtime' ? 'A runtime file is missing' : 'AMD ROCm is not installed');
      setText($('rocm-text'), (r.error || 'The AMD ROCm runtime was not found.') + ' The server needs it to use your GPU.');
      setText($('btn-rocm-dl'), 'Download ROCm 10.2' + (r.gpu_family ? ' for ' + r.gpu_family : ''));
    }
    if (run === 'error') {
      const msg = (TELE && TELE.last_error) || 'The server process ended unexpectedly.';
      setText($('crash-text'), msg);
      oom = /memory|alloc/i.test(msg + LOGS.slice(-6).map(l => l.text).join(' '));
      $('crash-hint').hidden = !oom; if (oom) setText($('crash-hint'), 'The GPU ran out of memory. A shorter context or smaller KV cache types will free some up.');
      renderFixes($('crash-fixes'), oom);
    }
    if (first) renderFirst();
  }

  function renderFirst() {
    const ms = MODELS.models || [], gpus = gpusOf(TELE && TELE.hw), vram = gpus.reduce((s, g) => s + (g.vram_total_mib || 0), 0) * 1048576, dirs = SETTINGS ? (SETTINGS.scan_dirs || []).length : 0;
    setText($('first-count'), ms.length ? num(ms.length) + (ms.length === 1 ? ' model' : ' models') + ' found in ' + dirs + (dirs === 1 ? ' folder' : ' folders') : dirs ? 'No models found in your ' + (dirs === 1 ? 'model folder.' : dirs + ' model folders.') : 'No model folders are set up yet.');
    const sig = ms.map(m => m.path).join('|') + vram;
    if ($('first-list')._s === sig) return;
    $('first-list')._s = sig;
    $('first-key').hidden = !(vram && ms.length);
    setText($('first-key'), 'The dashed line is all of your GPU memory, ' + trim0((vram / 1073741824).toFixed(1)) + ' GiB. Models with experts can run past it, using system RAM.');
    const max = Math.max(vram, ...ms.map(m => m.total_bytes || 0)) || 1;
    $('first-list').innerHTML = ms.length ? ms.map(m => '<li><button type="button" data-first="' + esc(m.path) + '" title="' + esc(m.path) + '"><b>' + nameHtml(niceName(m.path, m.caps)) + '</b><span class="sz">' + esc(fmtBytes(m.total_bytes)) + '</span><span class="fam">' + esc(m.display_name) + '</span><span class="extra">' + esc(metaOf(m)) + '</span>' +
      '<span class="scale"><i style="width:' + (m.total_bytes / max * 100).toFixed(2) + '%"></i>' + (vram ? '<u style="left:' + Math.min(99.8, vram / max * 100).toFixed(2) + '%"></u>' : '') + '</span></button></li>').join('')
      : '<li class="empty">Add the folder that holds your .gguf files, or browse for one directly.</li>';
  }

  function renderPending() {
    const d = STATE.diff || {}, run = STATE.server_running && !trans && runState() !== 'loading', on = !!(run && d.has_changes), el = $('pending');
    const labels = [...(d.cold_fields || []), ...(d.hot_fields || [])], keys = labels.map(l => DIFF_KEY[l]);
    if (on) {
      const names = labels.map((l, i) => (keys[i] ? FIELDS[keys[i]].l : l));
      setText($('pend-what'), names.length > 4 ? names.slice(0, 3).join(', ') + ' and ' + (names.length - 3) + ' more' : list(names));
      setText($('pend-why'), d.can_hot_reload ? 'changed. No restart needed.' : 'changed. This needs a restart.');
      setText($('btn-apply'), d.can_hot_reload ? 'Apply now' : (STATE.vram_estimate || {}).fits === false ? 'Restart anyway' : 'Apply and restart');
      $('btn-apply').dataset.how = d.can_hot_reload ? 'hot' : 'restart';
      if (!saving) { const ok = canDiscard(), b = $('btn-discard'); b.disabled = !ok; b.title = ok ? 'Go back to what the server is running' : 'The launcher was opened with these changes already made, so the earlier values are not known'; }
    }
    if (on && el.hidden) el.classList.add('in');
    el.hidden = !on;
    for (const r of $$('.row[data-keys]')) r.classList.toggle('changed', on && r.dataset.keys.split(' ').some(k => keys.includes(k)));
  }

  /* ================================================================ Live numbers */
  const CH = { data: [], hot: -1 };
  function renderLive() {
    if (!TELE || $('live').hidden) return;
    const inf = TELE.inference || {}, hw = TELE.hw || {}, hist = hw.history || {}, act = TELE.active_requests || [], run = runState();
    const ld = run === 'loading';
    const tg = Number(inf.current_tg_tps) || 0, pics = inf.live_vision_images > 0 ? ', ' + inf.live_vision_images + (inf.live_vision_images === 1 ? ' image' : ' images') : '';
    if (ld) {
      const est = STATE.vram_estimate || {}, g = gpusOf(hw)[0] || {}, got = clamp((g.vram_used_mib || 0) - (other[0] || 0), 0, est.total_vram_mib || 0);
      setText($('tg'), gib(got));
      setText($('tg-cap'), est.available ? 'of ' + gib(est.total_vram_mib) + ' GiB loaded' + (est.world_size > 1 ? ' per card' : '') : 'in GPU memory');
      tail($('ld-tail'), 5);
    } else setText($('tg'), tg > 0 ? tg.toFixed(1) : '–');
    setText($('tg-unit'), ld ? 'GiB' : 'tok/s');
    $('tg-big').classList.toggle('old', !ld && !inf.is_live_tg); $('tg-big').classList.toggle('none', !ld && !(tg > 0));
    const dec = act.filter(r => r.phase === 'decode').length, p0 = act.find(r => r.phase !== 'decode');
    if (!ld) setText($('tg-cap'), inf.is_live_tg ? (dec > 1 ? 'Decode, ' + dec + ' requests at once' : 'Decode, ' + num(inf.live_gen_tokens) + ' tokens so far') + pics
      : inf.is_live_pp ? 'Prefill, ' + Math.round((inf.live_prompt_progress || 0) * 100) + '%' + (p0 && p0.prompt_total ? ' of ' + num(p0.prompt_total) + ' tokens' : '') + pics : tg > 0 ? 'Decode, last request' : 'Decode, no requests yet');
    const pp = Number(inf.current_pp_tps) || 0;
    setText($('s-pp'), pp > 0 ? num(Math.round(pp)) + ' tok/s' : '–');
    setText($('s-pp-sub'), inf.is_live_pp ? 'now, ' + Math.round((inf.live_prompt_progress || 0) * 100) + '%' : pp > 0 ? 'last prompt' : '\u00a0');
    setText($('s-draft'), inf.has_draft_stats ? clamp(inf.last_draft_acc_pct || 0, 0, 100).toFixed(1) + '%' : '–');
    setText($('s-draft-sub'), inf.has_draft_stats ? (inf.last_draft_mean_len > 0 ? inf.last_draft_mean_len.toFixed(2) + ' tokens per step' : 'last request') : STATE.config.draft_path ? '\u00a0' : 'no drafter');
    setText($('s-moe'), inf.has_moe_stats ? (inf.moe_hit_pct || 0).toFixed(1) + '%' : '–');
    setText($('s-moe-sub'), inf.has_moe_stats ? num(inf.moe_pool_used) + ' of ' + num(inf.moe_pool_cap) + ' slots' : caps().probed && !caps().expert_count ? 'no experts in this model' : '\u00a0');
    setText($('s-cpu'), Math.round(hw.cpu_pct || 0) + '%');
    const wr = Math.max(hw.disk_write_bps || 0, hw.disk_hot_write_bps || 0);
    setText($('s-dr'), hw.has_disk ? fmtMbs(hw.disk_read_bps) : '–'); setText($('s-dw'), hw.has_disk ? fmtMbs(wr) : '–');
    $('cell-dw').classList.toggle('bad', hw.has_disk && wr >= 50e6);
    spark($('sp-cpu'), hist.cpu || [], 100); spark($('sp-dr'), hist.disk_r || [], Math.max(100, ...(hist.disk_r || [])));
    spark($('sp-dw'), hist.disk_w || [], Math.max(50, ...(hist.disk_w || [])));
    drawChart();
  }

  const niceMax = v => { const p = Math.pow(10, Math.floor(Math.log10(v || 1))); return [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].map(m => m * p).find(x => x >= v) || v; };
  function drawChart() {
    const svg = $('chart-svg'), W = svg.clientWidth, H = svg.clientHeight;
    if (!W || !TELE) return;
    const act = STATE.server_running ? TELE.active_requests || [] : [], bw = W > 520 ? 8 : 5, gap = 3, x0 = 32, slots = Math.floor((W - x0 + gap) / (bw + gap));
    const done = (TELE.recent_requests || []).filter(r => r.tg_tps > 0).slice(0, Math.max(0, slots - act.length));
    CH.data = [...done.slice().reverse().map(r => ({ r })), ...act.slice().reverse().map(r => ({ r, live: true }))];
    const max = niceMax(Math.max(10, ...CH.data.map(d => d.r.tg_tps || 0))), n = CH.data.length, y = v => H - 1 - v / max * (H - 8), xs = i => W - (n - i) * (bw + gap) + gap;
    CH.x = xs; CH.step = bw + gap;
    let h = '<line x1="' + x0 + '" x2="' + W + '" y1="7.5" y2="7.5"/><text x="' + (x0 - 7) + '" y="11.5" text-anchor="end">' + (n ? max : '') + '</text><text x="' + (x0 - 7) + '" y="' + (H - 1) + '" text-anchor="end">' + (n ? 0 : '') + '</text>';
    CH.data.forEach((d, i) => {
      const x = xs(i), v = d.r.tg_tps || 0, on = CH.hot === i;
      if (d.live && d.r.phase !== 'decode') { const q = clamp(d.r.prompt_progress || 0, 0, 1) * (H - 8); h += '<rect class="slot" x="' + x + '" y="7" width="' + bw + '" height="' + (H - 8) + '"/><rect class="old" x="' + x + '" y="' + (H - 1 - q).toFixed(1) + '" width="' + bw + '" height="' + q.toFixed(1) + '"/>'; }
      else if (v > 0) { const yy = y(v), rr = Math.min(2, (H - 1 - yy) / 2); h += '<path class="' + (d.live || on ? 'now' : 'old') + '" d="M' + x + ' ' + (H - 1) + 'V' + (yy + rr).toFixed(1) + 'q0 ' + -rr + ' ' + rr + ' ' + -rr + 'h' + (bw - 2 * rr) + 'q' + rr + ' 0 ' + rr + ' ' + rr + 'V' + (H - 1) + 'Z"/>'; }
    });
    h += '<line class="base" x1="' + x0 + '" x2="' + W + '" y1="' + (H - .5) + '" y2="' + (H - .5) + '"/>';
    svg.innerHTML = h;
    const d = CH.data[CH.hot];
    setText($('chart-cap'), d ? d.r.timestamp + ', ' + num(d.r.prompt_total || d.r.prompt_tokens) + ' in, ' + num(d.r.gen_tokens) + ' out, ' + (d.r.tg_tps || 0).toFixed(1) + ' tok/s'
      : n ? 'Decode speed, last ' + (n === 1 ? 'request' : n + ' requests') : 'Each request will show up here as a bar');
  }
  const hotAt = i => { if (CH.hot !== i) { CH.hot = i; drawChart(); } };
  $('chart').addEventListener('pointermove', e => { const r = $('chart-svg').getBoundingClientRect(), i = Math.floor((e.clientX - r.left - CH.x(0)) / CH.step); hotAt(i >= 0 && i < CH.data.length ? i : -1); });
  $('chart').addEventListener('pointerleave', () => hotAt(-1));
  $('chart').addEventListener('blur', () => hotAt(-1));
  $('chart').addEventListener('click', () => setView('requests'));
  $('chart').addEventListener('keydown', e => {
    if (e.key === 'Enter') return setView('requests');
    const n = CH.data.length; if (!n || !/^Arrow(Left|Right)$/.test(e.key)) return;
    e.preventDefault(); hotAt(clamp((CH.hot < 0 ? n : CH.hot) + (e.key === 'ArrowLeft' ? -1 : 1), 0, n - 1));
  });

  /* ================================================================ Request tables */
  const THEAD = '<thead><tr><th scope="col">Time</th><th scope="col" class="from">From</th><th scope="col">Prompt</th><th scope="col">Prefill<span class="wide"> tok/s</span></th><th scope="col">Output</th><th scope="col">Decode<span class="wide"> tok/s</span></th><th scope="col">Draft</th><th scope="col" class="dur" style="text-align:left"><span class="wide"><i class="key-p"></i>Prefill<i class="key-d"></i>Decode</span><span class="narrow">Duration</span></th></tr></thead>';
  const pics = r => { const n = r.vision_images > 0 ? r.vision_images : r.has_vision ? 1 : 0; return n ? '<span class="pics" title="' + n + (n === 1 ? ' image' : ' images') + '">' + ico('img') + n + '</span>' : ''; };
  /* the API key's name when one was used, otherwise the address it came from */
  const fromCell = r => {
    const ip = r.client_ip || '', key = r.api_key_name || '', host = r.client_name || '';
    return '<td class="from" title="' + esc([key && 'API key: ' + key, ip, host].filter(Boolean).join(', ')) + '">' + (esc(key || ip) || '–') + (key && ip ? '<span class="dim">' + esc(ip) + '</span>' : '') + '</td>';
  };
  const durCell = (p, d, total, max) => { const f = v => 'calc((100% - 52px) * ' + (v / max).toFixed(4) + ')'; return '<td class="dur"><div class="durbar">' + (p > 0 ? '<i class="p" style="width:' + f(p) + '"></i>' : '') + (d > 0 ? '<i class="d" style="width:' + f(d) + '"></i>' : '') + '<span>' + total.toFixed(1) + ' s</span></div></td>'; };
  function renderTable(host, limit) {
    const act = STATE.server_running ? TELE.active_requests || [] : [], rec = (TELE.recent_requests || []).slice(0, Math.max(0, limit - act.length));
    if (!host._t) { host.innerHTML = '<table>' + THEAD + '<tbody></tbody><tbody></tbody></table>'; host._t = host.querySelectorAll('tbody'); }
    const secs = r => [r.pp_tps > 0 ? r.prompt_tokens / r.pp_tps : 0, r.tg_tps > 0 ? r.gen_tokens / r.tg_tps : 0];
    const max = Math.max(1, ...rec.map(r => (r.total_ms || 0) / 1000), ...act.map(r => (r.elapsed_ms || 0) / 1000));
    host._t[0].innerHTML = act.map(r => {
      const pre = r.phase !== 'decode', el = Math.max(0, r.elapsed_ms || 0) / 1000, [p] = secs(r), pt = pre ? el : Math.min(el, p);
      return '<tr class="now"><td title="Started ' + esc(r.timestamp || '') + '"><b>' + (pre ? 'Prefill ' + Math.round((r.prompt_progress || 0) * 100) + '%' : 'Decoding') + '</b></td>' + fromCell(r) + '<td>' + pics(r) + num(r.prompt_total || r.prompt_tokens) + '</td><td>' + (r.pp_tps > 0 ? (r.pp_tps_est ? '~' : '') + num(Math.round(r.pp_tps)) : '–') + '</td><td>' + (pre ? '–' : num(r.gen_tokens)) + '</td><td class="dec">' + (!pre && r.tg_tps > 0 ? r.tg_tps.toFixed(1) : '–') + '</td><td>–</td>' + durCell(pt, el - pt, el, max) + '</tr>';
    }).join('');
    /* the sender can arrive a moment after the request itself */
    const sig = rec.length + '|' + (rec[0] ? rec[0].timestamp + rec[0].total_ms : '') + '|' + max + '|' + rec.filter(r => r.client_ip).length;
    if (host._s === sig) return;
    host._s = sig;
    host._t[1].innerHTML = rec.length ? rec.map(r => {
      const [p, d] = secs(r);
      return '<tr><td>' + esc(r.timestamp) + '</td>' + fromCell(r) + '<td>' + pics(r) + num(r.prompt_tokens) + '</td><td>' + (r.pp_tps > 0 ? num(Math.round(r.pp_tps)) : '–') + '</td><td>' + num(r.gen_tokens) + '</td><td class="dec">' + (r.gen_tokens > 1 && r.tg_tps > 0 ? r.tg_tps.toFixed(1) : '–') + '</td><td>' + (r.has_draft ? Math.round(clamp(r.draft_acc_pct || 0, 0, 100)) + '%' + (r.draft_mean_len > 0 ? '<span class="dim wide"> × ' + r.draft_mean_len.toFixed(1) + '</span>' : '') : '–') + '</td>' + durCell(p, d, (r.total_ms || 0) / 1000, max) + '</tr>';
    }).join('') : act.length ? '' : '<tr><td colspan="8" style="border:0"><p class="empty">No requests yet. They appear here as soon as a chat or app sends one.</p></td></tr>';
  }
  function renderRequests() {
    if (!TELE) return;
    if (view === 'requests') {
      renderTable($('req-host'), 80);
      const a = STATE.server_running ? (TELE.active_requests || []).length : 0, n = (TELE.recent_requests || []).length;
      const note = n || a ? (a ? a + ' running now, ' : '') + n + ' finished' + (n >= 80 ? ' (the last 80 are kept)' : '') + '.<span class="narrow"> Speeds are in tok/s. Bars show time spent on <i class="key-p"></i>prefill and <i class="key-d"></i>decode.</span>' : '', el = $('req-note');
      if (el._h !== note) { el._h = note; el.innerHTML = note; }
    } else if (view === 'overview' && $('latest').classList.contains('on') && $('latest').offsetParent) renderTable($('latest-host'), innerHeight > 1000 ? 14 : 9);
  }

  /* ================================================================ Log */
  const lineCls = t => (/\b(error|fail(ed|ure)?|out of memory|OutOfMemory|exited with code [1-9])/i.test(t) ? 'e' : /^\[valinor|listening on|model loaded/.test(t) ? 'v' : '');
  function tail(el, n) {
    const ls = LOGS.slice(-n), sig = ls.length ? ls[ls.length - 1].seq : 0;
    if (el._s === sig) return;
    el._s = sig;
    el.innerHTML = ls.map(l => '<span class="' + lineCls(l.text) + '" title="' + esc(l.text) + '">' + esc(l.text) + '</span>').join('');
  }
  let logBusy = false;
  async function pollLogs() {
    if (logBusy) return;
    logBusy = true;
    try {
      const r = await api('/api/logs?since=' + lastSeq);
      if (r.lines && r.lines.length) {
        lastSeq = r.last_seq;
        LOGS = LOGS.concat(r.lines).slice(-2000);
        const host = $('log'), frag = document.createDocumentFragment();
        for (const l of r.lines) { const d = document.createElement('div'); d.textContent = l.text; const c = lineCls(l.text); if (c) d.className = c; frag.appendChild(d); }
        host.appendChild(frag);
        while (host.childElementCount > 2000) host.firstChild.remove();
        if ($('log-follow').checked) host.scrollTop = host.scrollHeight;
        setText($('log-count'), num(r.total_kept) + (r.total_kept === 1 ? ' line' : ' lines'));
        tail($('crash-tail'), 5);
      }
    } catch (_) {}
    logBusy = false;
  }

  /* ================================================================ Render and polling */
  function draw() { if (STATE) { const vs = $('views'); if (view !== 'log') vs.style.setProperty('--sb', vs.offsetWidth - vs.clientWidth + 'px'); renderMemory(); renderLive(); renderRequests(); } }
  function render() {
    if (!STATE) return;
    remember(); syncControls();
    setText($('prof-name'), STATE.active_profile || 'None'); $('btn-profile').title = STATE.active_profile || '';
    const plan = (STATE.plan_summary || '').split('|').map(s => s.trim()).filter(Boolean).join(', ').replace(/^(Safe|Generic) Plan: /, '');
    setText($('plan'), STATE.config.model_path && !goneModel() && STATE.rocm && STATE.rocm.available ? plan : '');
    renderHero(); renderPending(); draw();
    if (view === 'app') renderApp();
    renderNet(); refreshCli();
    if (STATE.vram_estimate && STATE.vram_estimate.pending) pollEstimate();
  }
  let cliT = null;
  function refreshCli() { clearTimeout(cliT); cliT = setTimeout(async () => { try { const r = await api('/api/cli'); setText($('cli'), r.cli || ''); } catch (_) {} }, 60); }
  let estT = null, estTries = 0;
  function pollEstimate() {
    if (estT || estTries > 25) return;
    estT = setTimeout(async () => {
      estT = null; estTries++;
      try {
        const v = await api('/api/vram-estimate');
        STATE.vram_estimate = v; renderMemory();
        if (v.pending) pollEstimate(); else estTries = 0;
      } catch (_) {}
    }, 150);
  }

  let telBusy = false;
  async function pollTelemetry() {
    if (telBusy || !STATE) return;
    telBusy = true;
    try {
      const d = await api('/api/telemetry');
      TELE = d;
      STATE.server_running = d.server_running; STATE.phase = d.phase; STATE.listening_url = d.listening_url;
      if (d.active_engine) STATE.active_engine = d.active_engine;
        const replanned = d.vram_estimate && d.vram_estimate_revision !== STATE.vram_estimate_revision && !saving;
        if (d.vram_estimate && d.vram_estimate_revision !== STATE.vram_estimate_revision) { STATE.vram_estimate = d.vram_estimate; STATE.vram_estimate_revision = d.vram_estimate_revision; }
      if (typeof d.models_revision === 'number' && d.models_revision !== lastModelsRev) {
        if (lastModelsRev >= 0) api('/api/models').then(m => { MODELS = m; syncPicks(); syncLoras(); renderHero(); }).catch(() => {});
        lastModelsRev = d.models_revision;
      }
      gpusOf(d.hw).forEach((g, i) => { const a = loadHist[i] || (loadHist[i] = []); a.push(g.gpu_util_pct || 0); if (a.length > 90) a.shift(); });
      const hw = d.hw || {}, wr = Math.max(hw.disk_write_bps || 0, hw.disk_hot_write_bps || 0), hot = hw.has_disk && wr >= 50e6;
      $('n-disk').hidden = !hot;
      if (hot) setText($('n-disk-text'), 'Heavy disk writes' + (hw.disk_hot_write_dev ? ' on ' + hw.disk_hot_write_dev : '') + ', ' + fmtMbs(wr) + '. ' + (STATE.platform === 'linux' ? 'Linux' : 'Windows') + ' may be swapping memory to disk, which wears it out.');
      const now = (d.server_running ? 'on ' : 'off ') + (/Loading|Error|Stopped/.test(d.phase) ? d.phase : 'up');
      const flipped = lastRun && now !== lastRun && !trans;
      lastRun = now;
      renderHero(); draw();
        if (flipped || replanned) await refresh(); else renderPending();   // the plan under Setup is part of the state
    } catch (_) {}
    telBusy = false;
  }

  function progress(box, st, on) {
    box.hidden = !on;
    if (!on) return;
    const pct = st.total_bytes > 0 ? clamp(st.downloaded_bytes / st.total_bytes * 100, 0, 100) : 0;
    box.querySelector('.prog i').style.width = pct + '%';
    const p = box.querySelector('p');
    if (p) setText(p, st.speed_bps > 0 ? fmtBytes(st.downloaded_bytes) + ' of ' + fmtBytes(st.total_bytes) + ', ' + fmtBytes(st.speed_bps) + '/s' : st.message || 'Working…');
  }
  let updT = null;
  async function pollUpdate() {
    clearTimeout(updT);
    let busy = false;
    try {
      UPDATE = await api('/api/update');
      const i = UPDATE.info || {}, st = UPDATE.state || {}, rs = UPDATE.rocm_state || {};
      const act = ['downloading', 'verifying', 'applying', 'restarting'].includes(st.phase), avail = !!(i.checked && i.update_available), ver = i.remote_tag || i.remote_short_commit || '';
      busy = act || ['downloading', 'applying'].includes(rs.phase);
      $('upd-flag').hidden = !avail;
      $('n-update').hidden = !(act || (avail && !later));
      setText($('n-update-text'), act ? st.message || 'Updating…' : 'Version ' + ver + ' is ready to install' + (i.asset_size ? ' (' + fmtBytes(i.asset_size) + ')' : '') + '.');
      $('n-update-prog').hidden = !act;
      $('n-update-prog').firstElementChild.style.width = (st.total_bytes > 0 ? clamp(st.downloaded_bytes / st.total_bytes * 100, 0, 100) : 0) + '%';
      $('btn-n-update').hidden = act; $('btn-n-later').hidden = act;
      progress($('upd-dl'), st, act);
      const cur = (i.current_short_commit || 'unknown') + (i.current_date ? ', built ' + String(i.current_date).slice(0, 10) : '');
      setText($('upd-cur'), cur);
      $('btn-upd-apply').hidden = !avail || act; $('btn-upd-back').disabled = !i.can_rollback || act; $('btn-upd-check').disabled = act;
      const same = i.remote_short_commit && i.current_short_commit && (i.remote_short_commit.startsWith(i.current_short_commit) || i.current_short_commit.startsWith(i.remote_short_commit));
      setText($('upd-status'), i.error ? i.error : act ? st.message || 'Updating…' : avail ? 'Version ' + ver + ' is ready to install. ' + (i.notes || '') : i.checked ? (same || !i.remote_tag ? 'You have the latest version' + (i.remote_tag ? ', ' + i.remote_tag : '') + '.' : 'Your build is newer than the latest release, ' + i.remote_tag + '.') : 'Not checked yet.');
      const ra = ['downloading', 'applying'].includes(rs.phase);
      progress($('rocm-dl'), rs, ra || rs.phase === 'error'); progress($('rs-dl'), rs, ra || rs.phase === 'error');
      $('rocm-act').hidden = ra;
      if (rs.phase === 'done' && STATE && !(STATE.rocm && STATE.rocm.available)) { await refresh(); if (STATE.rocm.available) toast('ROCm is installed. You can start the server.'); if (view === 'app') loadApp(); }
    } catch (_) {}
    updT = setTimeout(pollUpdate, busy ? 1000 : 3000);
  }

  let toastT = null;
  function toast(msg, bad) {
    const t = $('toast');
    t.textContent = msg; t.className = 'toast show' + (bad ? ' err' : '');
    clearTimeout(toastT); toastT = setTimeout(() => t.classList.remove('show'), bad ? 5200 : 3200);
  }
  const copy = t => { if (navigator.clipboard && t) navigator.clipboard.writeText(t).catch(() => {}); };

  /* ================================================================ Pages */
  const scrolls = {};
  function setView(v, keep) {
    hideTip();
    if (v !== view) {
      scrolls[view] = $('views').scrollTop;
      view = v;
    }
    $('app').dataset.view = v;
    for (const s of ['overview', 'tuning', 'requests', 'log', 'app']) $('view-' + s).hidden = s !== v;
    for (const b of $$('.tabs button')) { if (b.dataset.view === v) b.setAttribute('aria-current', 'page'); else b.removeAttribute('aria-current'); }
    if (!keep) $('views').scrollTop = scrolls[v] || 0;
    if (v === 'app') loadApp();
    if (v === 'log' && $('log-follow').checked) $('log').scrollTop = $('log').scrollHeight;
    draw(); spy();
  }
  function goSection(id) {
    setView('tuning', true);
    if ($('find').value) { $('find').value = ''; filterTuning(); }
    const el = $('sec-' + id);
    if (el) $('views').scrollTo({ top: el.offsetTop - $('view-tuning').offsetTop, behavior: calm() ? 'auto' : 'smooth' });
  }
  function spy() {
    if (view !== 'tuning') return;
    const v = $('views'), top = v.scrollTop + 60, end = v.scrollTop + v.clientHeight >= v.scrollHeight - 4;
    const vis = SECTIONS.filter(s => $('sec-' + s.id).offsetParent), o = $('view-tuning').offsetTop;
    let cur = vis[0];
    for (const s of vis) if ($('sec-' + s.id).offsetTop - o <= top) cur = s;
    if (end && v.scrollTop > 0) cur = vis[vis.length - 1];
    for (const b of $$('#tune-index button')) b.setAttribute('aria-current', String(!!cur && b.dataset.sec === cur.id));
  }
  function filterTuning() {
    const q = $('find').value.trim().toLowerCase(), T = window.VALINOR_TOOLTIPS || {};
    let any = false;
    for (const s of SECTIONS) {
      if (s.loras) {
        const t = T.loras || {};
        const hay = (s.t + ' --lora --lora-default adapter lora scale default ' + (t.title || '') + ' ' + (t.eli5 || '')).toLowerCase();
        const ok = !q || hay.includes(q);
        $('sec-' + s.id).style.display = ok ? '' : 'none';
        any = any || ok;
        continue;
      }
      let hit = false;
      for (const r of $$('#sec-' + s.id + ' .row')) {
        const k = r.dataset.keys, f = FIELDS[k]; if (!f) continue; const t = T[f.tip || k] || {};
        const ok = !q || (f.l + ' ' + (f.flag || '') + ' ' + s.t + ' ' + (t.title || '') + ' ' + (t.eli5 || '')).toLowerCase().includes(q);
        r.style.display = ok ? '' : 'none'; hit = hit || (ok && !r.hidden);
      }
      $('sec-' + s.id).style.display = hit ? '' : 'none'; any = any || hit;
    }
    $('find-none').hidden = any;
    $('views').scrollTop = 0; spy();
  }

  /* Help floats next to a setting's name on hover, or beside the control when you tab to it */
  const tip = { el: $('tip'), on: null, next: null, t: null, shut: 0, tab: false };
  function showTip(name) {
    const mem = !name.dataset.help, d = (window.VALINOR_TOOLTIPS || {})[name.dataset.help];
    if ((!d && !(mem && memInfo)) || popFrom || !name.isConnected) return;
    tip.on = name;
    tip.el.className = 'tip' + (mem && memInfo.bad ? ' bad' : '');
    tip.el.innerHTML = mem ? memTip() : '<b>' + esc(d.title || '') + '</b><p>' + esc(d.eli5 || '') + '</p>' + (d.good ? '<p><b>Good for:</b> ' + esc(d.good) + '</p>' : '') + (d.hot && !/hot-?reload/i.test(d.good || '') ? '<p>Can change without a restart.</p>' : '');
    tip.el.hidden = false;
    const r = name.getBoundingClientRect(), w = tip.el.offsetWidth, h = tip.el.offsetHeight, under = r.bottom + 6;
    if (mem) { tip.el.style.left = $('app').querySelector('.mem').getBoundingClientRect().right + 10 + 'px'; tip.el.style.top = clamp(r.top, 10, Math.max(10, innerHeight - h - 10)) + 'px'; return; }
    tip.el.style.left = clamp(r.left - 14, 10, innerWidth - w - 10) + 'px';
    tip.el.style.top = (under + h > innerHeight - 10 && r.top - h - 6 > 10 ? r.top - h - 6 : Math.min(under, Math.max(10, innerHeight - h - 10))) + 'px';
  }
  function hideTip() {
    clearTimeout(tip.t); tip.next = null;
    if (!tip.on) return;
    tip.on = null; tip.shut = Date.now(); tip.el.hidden = true;
  }
  function aimTip(name, wait) {
    if (name && (name === tip.on || name === tip.next)) return;
    const warm = tip.on || Date.now() - tip.shut < 250;   // moving from one name to the next should not wait again
    hideTip();
    if (!name) return;
    tip.next = name; tip.t = setTimeout(() => { tip.next = null; showTip(name); }, warm ? 40 : wait);
  }

  /* ================================================================ Settings */
  const LOOKS = [['auto', 'Match system', 'Follows your desktop'], ['day', 'Day', 'Light'], ['night', 'Night', 'Dark']];
  const lookOf = id => (LOOKS.some(l => l[0] === id) ? id : 'auto');
  let look = 'auto', slim = false;
  /* settings.theme is the one free-form setting the launcher keeps between launches, so it holds both: "auto" or "auto slim" */
  const readTheme = s => { const p = String(s || '').split(' '); return { look: lookOf(p[0]), slim: p.includes('slim') }; };
  const saveTheme = () => api('/api/settings', 'POST', { theme: look + (slim ? ' slim' : '') }).then(r => { if (r.settings) SETTINGS = r.settings; }).catch(() => {});
  function setSlim(on, save) {
    slim = on; hideTip();
    $('app').classList.toggle('slim', on);
    const b = $('btn-mem'), l = on ? 'Expand memory panel' : 'Collapse memory panel';
    b.setAttribute('aria-expanded', String(!on)); b.setAttribute('aria-label', l); b.title = l;
    if (save) saveTheme();
    draw();
  }
  function applyLook(id, save) {
    look = lookOf(id);
    document.documentElement.dataset.theme = look === 'auto' ? (matchMedia('(prefers-color-scheme: dark)').matches ? 'night' : 'day') : look;
    try { localStorage.setItem('valinor-stack-look', look); } catch (_) {}
    if (save) saveTheme();
    draw();
  }
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { if (look === 'auto') applyLook('auto'); });
  function lookSvg(id) {
    const half = (d, x, w) => { const c = d ? ['#10131c', '#181c28', '#222838', '#4f70f5', '#e8709a', '#c98e00', '#f0f2f7', '#30384c'] : ['#e9ecf1', '#ffffff', '#d8dde6', '#2f52e0', '#f2789f', '#ebaa00', '#151922', '#e3e7ee'];
      return '<svg x="' + x + '" width="' + w + '" height="96" viewBox="' + x + ' 0 ' + w + ' 96"><rect width="160" height="96" fill="' + c[1] + '"/><rect width="58" height="96" fill="' + c[0] + '"/><rect x="12" y="14" width="15" height="70" rx="2" fill="' + c[2] + '"/><rect x="31" y="26" width="15" height="58" rx="2" fill="' + c[2] + '"/>' +
        [12, 31].map(q => '<rect x="' + q + '" y="54" width="15" height="30" fill="' + c[3] + '"/><rect x="' + q + '" y="46" width="15" height="7" fill="' + c[4] + '"/><rect x="' + q + '" y="34" width="15" height="11" fill="' + c[5] + '"/>').join('') +
        '<rect x="70" y="16" width="52" height="9" fill="' + c[6] + '"/><rect x="70" y="38" width="78" height="8" rx="2" fill="' + c[7] + '"/><rect x="70" y="52" width="78" height="8" rx="2" fill="' + c[7] + '"/><rect x="70" y="66" width="60" height="8" rx="2" fill="' + c[7] + '"/></svg>'; };
    return '<svg viewBox="0 0 160 96" aria-hidden="true">' + (id === 'auto' ? half(false, 0, 80) + half(true, 80, 80) : half(id === 'night', 0, 160)) + '</svg>';
  }
  async function loadApp() {
    try { [SETTINGS, KEYS] = await Promise.all([api('/api/settings'), api('/api/api-keys')]); } catch (_) { return; }
    renderApp(); renderKeys();
    if (!$('ak-key').value) newKey();
  }
  async function newKey() { const r = await api('/api/api-keys/generate', 'POST'); if (r.ok) $('ak-key').value = r.key; }
  const setInp = (id, v) => { if (document.activeElement !== $(id)) $(id).value = v ?? ''; };
  function renderApp() {
    const s = SETTINGS; if (!s) return;
    for (const r of $$('#looks input')) r.checked = r.value === look;
    $('dirs').innerHTML = (s.scan_dirs || []).map((d, i) => '<li><span class="grow mono" title="' + esc(d) + '">' + esc(d) + '</span><button type="button" class="link" data-rmdir="' + i + '" aria-label="Remove ' + esc(d) + '">Remove</button></li>').join('') || '<li class="empty">No folders yet. Add the one that holds your .gguf files.</li>';
    const n = k => (MODELS[k] || []).length;
    setText($('dir-count'), num(n('models')) + ' models, ' + n('drafters') + ' drafters, ' + n('mmprojs') + ' vision files, ' + n('vocabs') + ' draft vocabularies, ' + n('loras') + ' LoRA adapters');
    $('upd-auto').checked = !!s.auto_check_updates; setInp('upd-repo', s.update_repo);
    setText($('rs-status'), s.rocm_available ? 'ROCm is installed and working.' : s.rocm_error || 'ROCm was not found.');
    setText($('rs-dir'), s.rocm_available ? s.rocm_detected_dir : ''); setInp('rs-path', s.rocm_dir);
    $('set-hot').checked = !!s.enable_hot_reload; $('memd').hidden = !(STATE && STATE.platform === 'linux');
    $('set-memd').checked = !!s.use_memd; setInp('set-sock', s.memd_socket);
    setText($('config-path'), s.config_dir ? 'Settings are stored in ' + s.config_dir : '');
  }
  const isLocal = h => /^(127\.|localhost$|::1$|\[::1\]$|$)/i.test(String(h || '').trim());
  function renderNet() {
    const c = STATE.config, host = String(c.host || '').trim(), open = !isLocal(host), all = host === '0.0.0.0' || host === '::' || host === '[::]';
    $('net-lan').checked = open;
    setText($('net-who'), !open ? 'Only this PC can connect, at 127.0.0.1:' + c.port + '.'
      : all ? 'Other devices connect to this PC’s IP address on port ' + c.port + '.' + (STATE.platform === 'windows' ? ' Windows may ask once whether to let it through the firewall.' : '')
      : 'Listening on ' + host + ' only, as set under Tuning.');
    $('net-warn').hidden = !open || !!(STATE.api_keys && STATE.api_keys.auth_active);
  }
  function renderKeys() {
    const a = KEYS, ks = a.keys || [];
    $('ak-require').checked = !!a.require_auth;
    setText($('ak-status'), a.auth_active ? 'On. Only apps with one of the ' + a.active_count + ' active ' + (a.active_count === 1 ? 'key' : 'keys') + ' can connect.' : a.require_auth ? 'On, but no key is active, so anyone who can reach the server can still use it.' : 'Off. Anyone who can reach the server can use it.');
    setText($('ak-count'), ks.length ? ks.length + (ks.length === 1 ? ' key' : ' keys') : 'No keys yet');
    $('ak-list').innerHTML = ks.map(k => '<li class="' + (k.enabled ? '' : 'off') + '" data-id="' + esc(k.id) + '">' + (editKey === k.id
      ? '<form class="ren"><input type="text" class="txt" maxlength="120" value="' + esc(k.name) + '" aria-label="New name"><button type="submit" class="btn solid">Save</button><button type="button" class="btn" data-ka="cancel">Cancel</button></form>'
      : '<span class="kn" title="' + esc(k.name) + '">' + esc(k.name) + '</span><span class="kacts"><button type="button" class="link" data-ka="copy">Copy</button><button type="button" class="link" data-ka="rename">Rename</button><button type="button" class="link" data-ka="delete">Delete</button><label class="sw"><input type="checkbox" data-ka="toggle"' + (k.enabled ? ' checked' : '') + ' aria-label="' + esc(k.name) + ' can connect"></label></span>') +
      '<span class="kv">' + esc($('ak-show').checked ? k.key : k.masked_key) + '<span>' + (k.enabled ? '' : ', turned off') + (k.created_at ? ', added ' + esc(String(k.created_at).slice(0, 10)) : '') + '</span></span></li>').join('');
    if (editKey) { const i = $('ak-list').querySelector('.ren input'); if (i) { i.focus(); i.select(); } }
  }
  function tookKeys(r, msg) {
    if (!r.ok) { toast(r.error || 'That did not work.', true); return false; }
    if (r.api_keys) KEYS = r.api_keys;
    if (r.state) { STATE = r.state; render(); }
    renderKeys(); if (msg) toast(msg); return true;
  }
  async function saveSettings(p, msg) {
    const r = await api('/api/settings', 'POST', p);
    if (r.ok === false) {
      toast(r.error || 'That setting could not be saved.', true);
      if (view === 'app') renderApp();
      return r;
    }
    if (r.settings) SETTINGS = r.settings;
    if (r.state) STATE = r.state;
    render(); if (view === 'app') renderApp(); if (msg) toast(msg);
    return r;
  }

  /* ================================================================ Actions */
  async function start() {
    if (trans) return;
    trans = 'starting'; renderHero(); renderMemory();
    try { const r = await api('/api/server/start', 'POST'); if (!r.ok) toast(r.error || 'The server did not start.', true); } catch (_) { toast('The server did not start.', true); }
    trans = ''; await refresh(); pollTelemetry();
  }
  async function stop() {
    if (trans) return;
    trans = 'stopping'; renderHero(); renderPending();
    try { const r = await api('/api/server/stop', 'POST'); if (!r.ok) toast(r.error || 'The server did not stop.', true); } catch (_) { toast('The server did not stop.', true); }
    trans = ''; await refresh(); pollTelemetry();
    if (!$('btn-start').hidden && document.activeElement === document.body) $('btn-start').focus({ preventScroll: true });
  }
  async function apply() {
    const how = $('btn-apply').dataset.how;
    $('btn-apply').disabled = $('btn-discard').disabled = true;
    if (how === 'hot') {
      let r = {};
      try { r = await api('/api/server/hot-reload', 'POST', { clear_kv: false, clear_prompt_cache: false }); } catch (_) {}
      toast(r.ok ? 'Applied to the running server' + (r.elapsed_ms >= 1 ? ' in ' + r.elapsed_ms.toFixed(0) + ' ms.' : '.') : r.error || 'The change could not be applied.', !r.ok);
    } else {
      trans = 'restarting'; renderHero(); renderPending(); draw();
      try { const r = await api('/api/server/restart', 'POST'); if (!r.ok) toast(r.error || 'The restart failed.', true); } catch (_) { toast('The restart failed.', true); }
      trans = '';
    }
    $('btn-apply').disabled = false;
    await refresh(); pollTelemetry();
  }
  const ACT = {
    'rocm-download': async () => { const r = await api('/api/rocm/download', 'POST', {}); toast(r.ok ? 'Downloading ROCm 10.2.' : r.error || 'The download could not start.', !r.ok); pollUpdate(); },
    'rocm-folder': async () => { const d = await api('/api/dialog/folder', 'POST', { title: 'Select AMD ROCm Folder' }); if (d.ok && d.path) useRocm(d.path); },
    'rocm-recheck': async () => { const r = await api('/api/rocm/recheck', 'POST'); await refresh(); if (view === 'app') loadApp(); toast(r.ok ? 'ROCm found.' : r.rocm_error || 'ROCm is still missing.', !r.ok); },
    'rocm-guide': () => api('/api/open-url', 'POST', { url: 'https://rocm.docs.amd.com/projects/install-on-' + (STATE && STATE.platform === 'linux' ? 'linux' : 'windows') + '/en/latest/' }),
    'rescan': rescan,
    'browse-model': () => browse('model'),
    'open-folders': () => { setView('app'); showPane('folders'); },
    'open-keys': () => { showPane('keys'); renderKeys(); $('ak-require').focus(); },
    'reset-sampling': () => { patch(Object.fromEntries(Object.keys(FIELDS).filter(k => FIELDS[k].samp).map(k => [k, ''])), { recompute: false }); toast('Sampling is back to the model’s defaults.'); },
    'copy-cli': async () => { const r = await api('/api/copy-cli', 'POST'); copy(r.cli); toast('Command copied.'); }
  };
  async function useRocm(dir) {
    const r = await api('/api/rocm/set', 'POST', { dir });
    await refresh(); if (view === 'app') loadApp();
    toast(r.ok ? 'ROCm found. You can start the server.' : r.rocm_error || 'ROCm is not in that folder.', !r.ok);
  }
  function showPane(id) {
    for (const b of $$('#app-index button')) b.setAttribute('aria-current', String(b.dataset.sec === id));
    for (const p of $$('[data-pane]')) p.hidden = p.dataset.pane !== id;
    $('views').scrollTop = 0;
  }

  function bind() {
    document.addEventListener('click', e => {
      const t = e.target.closest('button'); if (!t) { const blk = e.target.closest('.blk'); if (blk && blk.dataset.b) goPart(blk.dataset.b); return; }
      if (t.dataset.view) setView(t.dataset.view);
      else if (t.dataset.fix) { const f = JSON.parse(t.dataset.fix); if (f === 'model') { setView('overview'); const b = document.querySelector('#setup-rows [data-pick="model"]'); b.scrollIntoView({ block: 'nearest' }); requestAnimationFrame(() => openPicker(b)); } else if (f === 'rescan') rescan(); else patch(f); }
      else if (t.dataset.pick) { if (popFrom === t) closePop(true); else openPicker(t); }
      else if (t.dataset.act) ACT[t.dataset.act]();
      else if (t.dataset.goto) goPart(t.dataset.goto);
      else if (t.dataset.first) patch({ model_path: t.dataset.first }).then(() => { $('views').scrollTop = 0; if (!$('btn-start').hidden) $('btn-start').focus({ preventScroll: true }); });
    });
    const goPart = p => { const m = { weights: 'model', pool: caps().expert_count > 0 ? 'experts' : 'drafter', context: 'context', work: 'workspace', rest: 'workspace', vision: 'vision', lora: 'loras' }[p]; if (m) goSection(m); };
    /* pointing at a setting lights up the part of the stack it changes */
    const hot = e => { const p = e.target.closest && e.target.closest('[data-part]'), v = p ? p.dataset.part : ''; const el = $('towers'); if (v && el.querySelector('.blk.' + partCls(v)) && (view !== 'tuning' || !p.matches('section'))) el.dataset.hot = v; else delete el.dataset.hot; };
    document.addEventListener('pointerover', hot);
    document.addEventListener('pointerover', e => aimTip(e.target.closest ? e.target.closest('[data-help]') || (slim ? e.target.closest('.towers, .ram') : null) : null, 280));
    document.documentElement.addEventListener('pointerleave', hideTip);
    document.addEventListener('pointerdown', () => { tip.tab = false; hideTip(); });
    document.addEventListener('keydown', e => { tip.tab = e.key === 'Tab'; if (e.key !== 'Tab') hideTip(); }, true);
    document.addEventListener('focusin', e => { const r = tip.tab && e.target.closest('.row'); aimTip(r ? (e.target.closest('.pair') || r).querySelector('[data-help]') || r.querySelector('[data-help]') : null, 500); if (r) e.target.setAttribute('aria-describedby', 'tip'); });
    document.addEventListener('focusout', e => { if (e.target.getAttribute && e.target.getAttribute('aria-describedby') === 'tip') e.target.removeAttribute('aria-describedby'); });
    document.addEventListener('pointerleave', () => { delete $('towers').dataset.hot; });

    document.addEventListener('change', e => { const n = e.target.closest('[data-k]'); if (n) commit(n, e.target.value); });
    document.addEventListener('keydown', e => {
      const n = e.target;
      if (e.key === 'Enter' && n.matches && n.matches('input.txt[data-k]')) commit(n, n.value);
      if (e.key !== 'Escape') return;
      if (popFrom) { e.preventDefault(); return closePop(true); }
      if ($('dlg-key').open) return;
      if (editKey) { editKey = null; return renderKeys(); }
      if (n.id === 'find' && n.value) { n.value = ''; return filterTuning(); }
      if (n.matches && n.matches('input.txt[data-k]')) { n.value = shown(n.dataset.k, valueOf(n.dataset.k)); return n.blur(); }
    });

    /* dragging the context slider re-plans as you go, so the stack grows under your hand */
    let ctxT = null;
    document.addEventListener('input', e => {
      const r = e.target;
      if (r.id === 'find') return filterTuning();
      if (!r.matches('[data-ctx]')) return;
      ctxDrag = true; paintRange(r); $('towers').dataset.hot = 'context';
      const v = ctxStops()[Number(r.value)];
      for (const t of $$('[data-k="n_ctx"]')) t.value = num(v);
      clearTimeout(ctxT); ctxT = setTimeout(() => { if (STATE.config.n_ctx !== v) patch({ n_ctx: v }); }, 110);
    });
    document.addEventListener('change', e => {
      if (!e.target.matches('[data-ctx]')) return;
      clearTimeout(ctxT); ctxDrag = false;
      const v = ctxStops()[Number(e.target.value)];
      if (STATE.config.n_ctx !== v) patch({ n_ctx: v }); else syncControls();
    });

    $('btn-mem').addEventListener('click', () => setSlim(!slim, true));
    $('btn-lora-browse').addEventListener('click', browseLora);
    $('lora-add-form').addEventListener('submit', e => {
      e.preventDefault();
      const inp = $('lora-manual-path'), v = inp.value.trim();
      if (!v) return inp.focus();
      inp.value = '';
      addLora(v, loraScanned(v));
    });
    const mutateLora = (idx, fn) => {
      const cur = (STATE.config.loras || []).map(x => ({ ...x }));
      if (idx < 0 || idx >= cur.length) return;
      fn(cur, idx);
      commitLoras(cur);
    };
    let loraScaleT = null;
    $('lora-list').addEventListener('click', e => {
      const b = e.target.closest('[data-la="remove"]');
      if (!b) return;
      const idx = Number(b.closest('.lora-card').dataset.lidx);
      mutateLora(idx, (cur, i) => cur.splice(i, 1));
    });
    $('lora-list').addEventListener('input', e => {
      const t = e.target, act = t.dataset.la;
      if (act !== 'scale-range') return;
      loraDrag = true;
      const card = t.closest('.lora-card'), idx = Number(card.dataset.lidx), v = Number(t.value);
      t.parentNode.style.setProperty('--p', (clamp(v, 0, 2) / 2).toFixed(4));
      const numIn = card.querySelector('[data-la="scale-num"]');
      if (numIn) numIn.value = fmtScale(v);
      clearTimeout(loraScaleT);
      loraScaleT = setTimeout(() => { mutateLora(idx, (cur, i) => { cur[i].scale = v; }); }, 120);
    });
    $('lora-list').addEventListener('change', e => {
      const t = e.target, act = t.dataset.la; if (!act) return;
      const card = t.closest('.lora-card'), idx = Number(card.dataset.lidx);
      if (act === 'enabled') mutateLora(idx, (cur, i) => { cur[i].enabled = t.checked; });
      else if (act === 'default_on') mutateLora(idx, (cur, i) => { cur[i].default_on = t.checked; });
      else if (act === 'id') mutateLora(idx, (cur, i) => { cur[i].id = cleanLoraUserId(t.value) || sanitizeLoraId(base(cur[i].path).replace(/\.gguf$/i, '')); t.value = cur[i].id; });
      else if (act === 'scale-range') { clearTimeout(loraScaleT); loraDrag = false; const v = clamp(Number(t.value) || 0, 0, 2); mutateLora(idx, (cur, i) => { cur[i].scale = v; }); }
      else if (act === 'scale-num') {
        const raw = Number(t.value), v = isFinite(raw) ? clamp(raw, 0, 10) : 1.0;
        t.value = fmtScale(v);
        const rng = card.querySelector('[data-la="scale-range"]');
        if (rng) { rng.value = clamp(v, 0, 2).toFixed(2); rng.parentNode.style.setProperty('--p', (clamp(v, 0, 2) / 2).toFixed(4)); }
        mutateLora(idx, (cur, i) => { cur[i].scale = v; });
      }
    });
    $('lora-list').addEventListener('keydown', e => {
      if (e.key === 'Enter' && e.target.matches('[data-la="id"], [data-la="scale-num"]')) { e.preventDefault(); e.target.blur(); }
    });
    $('btn-discard').addEventListener('click', discard);
    $('btn-start').addEventListener('click', start); $('btn-stop').addEventListener('click', stop); $('btn-apply').addEventListener('click', apply);
    $('btn-chat').addEventListener('click', () => api('/api/open-url', 'POST', { url: serverUrl() + '/' }));
    $('btn-addr').addEventListener('click', () => { copy(serverUrl()); toast('Server address copied.'); });
    $('btn-profile').addEventListener('click', e => { if (popFrom) closePop(true); else openProfiles(e.currentTarget); });
    $('tune-index').addEventListener('click', e => { const b = e.target.closest('[data-sec]'); if (b) goSection(b.dataset.sec); });
    $('app-index').addEventListener('click', e => { const b = e.target.closest('[data-sec]'); if (b) { editKey = null; showPane(b.dataset.sec); if (b.dataset.sec === 'keys') renderKeys(); } });

    $('btn-log-copy').addEventListener('click', () => { copy(LOGS.map(l => l.text).join('\n')); toast('Log copied.'); });
    $('btn-log-clear').addEventListener('click', async () => { await api('/api/logs/clear', 'POST'); LOGS = []; $('log').textContent = ''; $('crash-tail').textContent = ''; setText($('log-count'), '0 lines'); });
    $('log-follow').addEventListener('change', e => { if (e.target.checked) $('log').scrollTop = $('log').scrollHeight; });

    const applyUpdate = async () => { const r = await api('/api/update/apply', 'POST'); if (!r.ok) toast(r.error || 'The update failed.', true); pollUpdate(); };
    $('btn-n-update').addEventListener('click', applyUpdate); $('btn-upd-apply').addEventListener('click', applyUpdate);
    $('btn-n-later').addEventListener('click', () => { later = true; $('n-update').hidden = true; });
    $('btn-upd-check').addEventListener('click', async e => { const b = e.currentTarget; b.disabled = true; setText($('upd-status'), 'Checking GitHub…'); try { await api('/api/update/check', 'POST'); } catch (_) {} b.disabled = false; pollUpdate(); });
    $('btn-upd-back').addEventListener('click', async () => { const r = await api('/api/update/rollback', 'POST'); toast(r.ok ? 'Rolling back and restarting.' : r.error || 'The rollback failed.', !r.ok); pollUpdate(); });
    $('upd-auto').addEventListener('change', e => saveSettings({ auto_check_updates: e.target.checked }));
    $('upd-repo').addEventListener('change', e => saveSettings({ update_repo: e.target.value.trim() }, 'Repository saved.'));

    $('looks').innerHTML = LOOKS.map(([id, n, d]) => '<label><input type="radio" name="look" value="' + id + '">' + lookSvg(id) + '<b>' + n + '</b><span>' + d + '</span></label>').join('');
    $('looks').addEventListener('change', e => applyLook(e.target.value, true));

    const setDirs = async (dirs, msg) => { await saveSettings({ scan_dirs: dirs }); MODELS = await api('/api/models'); render(); renderApp(); toast(msg); };
    $('dirs').addEventListener('click', e => { const b = e.target.closest('[data-rmdir]'); if (b) setDirs(SETTINGS.scan_dirs.filter((_, i) => i !== Number(b.dataset.rmdir)), 'Folder removed. Its files are untouched.'); });
    $('dir-form').addEventListener('submit', e => { e.preventDefault(); const v = $('dir-new').value.trim(); if (!v) return $('dir-new').focus(); $('dir-new').value = ''; setDirs([...(SETTINGS.scan_dirs || []), v], 'Folder added.'); });
    $('btn-dir-browse').addEventListener('click', async () => { const d = await api('/api/dialog/folder', 'POST', { title: 'Add Local Model Folder' }); if (d.ok && d.path) $('dir-new').value = d.path; });

    $('rs-form').addEventListener('submit', e => { e.preventDefault(); useRocm($('rs-path').value.trim()); });
    $('btn-rs-browse').addEventListener('click', async () => { const d = await api('/api/dialog/folder', 'POST', { title: 'Select AMD ROCm Directory' }); if (d.ok && d.path) $('rs-path').value = d.path; });
    $('net-lan').addEventListener('change', e => patch({ host: e.target.checked ? '0.0.0.0' : '127.0.0.1' }, { recompute: false }));
    $('set-hot').addEventListener('change', e => saveSettings({ enable_hot_reload: e.target.checked }));
    $('set-memd').addEventListener('change', e => saveSettings({ use_memd: e.target.checked }));
    $('set-sock').addEventListener('change', e => saveSettings({ memd_socket: e.target.value.trim() }, 'Socket saved.'));

    $('ak-require').addEventListener('change', async e => tookKeys(await api('/api/api-keys/settings', 'POST', { require_auth: e.target.checked })));
    $('ak-show').addEventListener('change', renderKeys);
    $('ak-gen').addEventListener('click', newKey);
    $('ak-form').addEventListener('submit', async e => {
      e.preventDefault();
      const name = $('ak-name').value.trim(), key = $('ak-key').value.trim(), r = await api('/api/api-keys/add', 'POST', { name, key });
      if (!tookKeys(r)) return (name ? $('ak-key') : $('ak-name')).focus();
      if (r.entry) { const c = await api('/api/api-keys/copy', 'POST', { id: r.entry.id }); copy(c.key); }
      toast('Added “' + name + '” and copied its key.'); $('ak-name').value = ''; newKey(); $('ak-name').focus();
    });
    $('ak-list').addEventListener('submit', async e => { e.preventDefault(); const id = e.target.closest('li').dataset.id, name = e.target.querySelector('input').value.trim(); const r = await api('/api/api-keys/update', 'POST', { id, name }); if (r.ok) editKey = null; tookKeys(r, 'Renamed to “' + name + '”.'); });
    $('ak-list').addEventListener('click', async e => {
      const b = e.target.closest('[data-ka]'); if (!b) return;
      const id = b.closest('li').dataset.id, k = KEYS.keys.find(x => x.id === id), a = b.dataset.ka;
      if (a === 'copy') { const r = await api('/api/api-keys/copy', 'POST', { id }); if (r.ok) { copy(r.key); toast('Copied the key for “' + r.name + '”.'); } else toast(r.error, true); }
      else if (a === 'rename') { editKey = id; renderKeys(); }
      else if (a === 'cancel') { editKey = null; renderKeys(); }
      else if (a === 'toggle') tookKeys(await api('/api/api-keys/update', 'POST', { id, enabled: b.checked }), '“' + k.name + '” ' + (b.checked ? 'can connect again.' : 'can no longer connect.'));
      else if (a === 'delete') { dropKey = k; setText($('dlg-key-m'), 'Anything using the key for “' + k.name + '” loses access right away. This cannot be undone.'); $('dlg-key').returnValue = ''; $('dlg-key').showModal(); }
    });
    $('dlg-key').addEventListener('close', async () => {
      const k = dropKey; dropKey = null;
      if ($('dlg-key').returnValue !== 'delete' || !k) return;
      tookKeys(await api('/api/api-keys/delete', 'POST', { id: k.id }), 'Deleted the key for “' + k.name + '”.');
    });
  }

  async function boot() {
    buildSetup(); buildTuning(); bind();
    [STATE, MODELS, SETTINGS] = await Promise.all([api('/api/state'), api('/api/models'), api('/api/settings')]);
    const saved = readTheme(SETTINGS.theme);
    try { snap = JSON.parse(sessionStorage.getItem(SNAP)); } catch (_) {}
    applyLook(saved.look, false); setSlim(saved.slim, false);
    render();
    await pollTelemetry(); render();
    document.documentElement.removeAttribute('data-boot');
    pollLogs().then(() => { renderHero(); renderLive(); });
    pollUpdate();
    setInterval(pollTelemetry, 1000); setInterval(pollLogs, 700);
    if (window.ResizeObserver) { const ro = new ResizeObserver(() => draw()); ro.observe($('towers')); ro.observe(document.querySelector('.work')); }
  }
  boot().catch(e => console.error('Boot failed:', e));
})();
