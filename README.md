# Valinor on an RX 7600 XT 16 GB

Measurements for [valinor-llm issue 30](https://github.com/chaples55/valinor-llm/issues/30), taken on 2026-12-31 with
`feat/valinor-native-m1` at `8a136fc80`. Model: Muse-Glimmer-1.5-30B UD-Q3_K_XL, with its DFlash2 drafter in Q4_K_M.

- `hwcal.log`, `rx7600xt-hw-cal.json`: `--hw-cal`
- `quants.log`, `rx7600xt-quants.json`: `--bench-quants`
- `plan.log`: `--valinor-auto-dry-run`
- `bench.log`, `rx7600xt-bench.json`: `--bench-quick`
- `rx7600xt_kernel_trace.zip`: `rocprofv3 --kernel-trace`, 192 tokens written
