find_package(Python3 COMPONENTS Interpreter REQUIRED)

# ---------------------------------------------------------------------------
# Layer 1 — Pure CPU Host Unit Tests (valinor-test-unit)
# ---------------------------------------------------------------------------
add_executable(valinor-test-unit
    unit/test_main.cpp
    unit/test_log_result_fault.cpp
    unit/test_gguf.cpp
    unit/test_hw_probe.cpp
    unit/test_calibration.cpp
    unit/test_autopilot.cpp
    unit/test_valcache.cpp
    unit/test_runtime_cpu.cpp
    unit/test_quant_repack.cpp
    unit/test_kv_and_sampler_cpu.cpp
    unit/test_kv_and_blocks_cpu.cpp
    unit/test_spec_and_grammar_cpu.cpp
    unit/test_tokenizer_and_server_cpu.cpp
    unit/test_bench_and_autotune_cpu.cpp
    unit/test_concurrency_and_guards.cpp
    unit/test_cache_and_learning.cpp
    unit/test_vision_and_dense_cpu.cpp
    unit/test_mamba2_cpu.cpp
    unit/test_moe_cpu.cpp
    unit/test_elastic_kv_and_lora_cpu.cpp
)

target_link_libraries(valinor-test-unit
    PRIVATE
        valinor::core
        valinor::engine
        valinor::monitor
        valinor::server_core
        valinor::doctest
        valinor::json
        valinor::build_flags
)

add_test(NAME valinor-test-unit COMMAND valinor-test-unit)
if(WIN32 AND VALINOR_ENABLE_HIP AND HIP_BIN_INSTALL_DIR)
    set_tests_properties(valinor-test-unit PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${HIP_BIN_INSTALL_DIR}"
    )
endif()

# ---------------------------------------------------------------------------
# Layer 1 (WP-H1) — Exhaustive Autopilot Hardware Matrix (Mandates #1 & #2)
# ---------------------------------------------------------------------------
add_executable(valinor-test-autopilot-matrix
    unit/test_main.cpp
    unit/test_autopilot_matrix.cpp
)

target_link_libraries(valinor-test-autopilot-matrix
    PRIVATE
        valinor::core
        valinor::doctest
        valinor::json
        valinor::build_flags
)

add_test(NAME valinor-test-autopilot-matrix COMMAND valinor-test-autopilot-matrix)
if(WIN32 AND VALINOR_ENABLE_HIP AND HIP_BIN_INSTALL_DIR)
    set_tests_properties(valinor-test-autopilot-matrix PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${HIP_BIN_INSTALL_DIR}"
    )
endif()

# ---------------------------------------------------------------------------
# Layer 4 (CPU-Only, Unconditional) — Multi-Protocol HTTP/SSE Server,
# Auth Hot-Reload, /dev/reconfigure, XGrammar & 16-Stream Stress (B3)
# Runs under Windows, Linux HIP, llvm-cov, ASan+UBSan, AND TSan!
# ---------------------------------------------------------------------------
add_executable(valinor-test-server-cpu
    server/test_server_cpu.cpp
)

target_include_directories(valinor-test-server-cpu
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(valinor-test-server-cpu
    PRIVATE
        valinor::server_core
        valinor::engine
        valinor::core
        valinor::httplib
        valinor::json
        valinor::doctest
        valinor::build_flags
)

add_test(NAME valinor-test-server-cpu COMMAND valinor-test-server-cpu)
if(WIN32 AND VALINOR_ENABLE_HIP AND HIP_BIN_INSTALL_DIR)
    set_tests_properties(valinor-test-server-cpu PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${HIP_BIN_INSTALL_DIR}"
    )
endif()

# ---------------------------------------------------------------------------
# Layer 1 (WP-H5) — Structured Failure-Mode Diagnostics Fault Matrix (Mandate #6)
# Exercises all 14 Mandatory Failure-Mode Diagnostic Matrix categories on CPU!
# ---------------------------------------------------------------------------
add_executable(valinor-test-failure-diagnostics
    server/test_failure_diagnostics.cpp
)
add_dependencies(valinor-test-failure-diagnostics valinor-server valinor-engine)

target_include_directories(valinor-test-failure-diagnostics
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(valinor-test-failure-diagnostics
    PRIVATE
        valinor::server_core
        valinor::engine
        valinor::core
        valinor::httplib
        valinor::json
        valinor::doctest
        valinor::build_flags
)
target_compile_definitions(valinor-test-failure-diagnostics
    PRIVATE
        VALINOR_SERVER_BIN_PATH="$<TARGET_FILE:valinor-server>"
        VALINOR_ENGINE_BIN_PATH="$<TARGET_FILE:valinor-engine>"
)

add_test(NAME valinor-test-failure-diagnostics COMMAND valinor-test-failure-diagnostics)
if(WIN32 AND VALINOR_ENABLE_HIP AND HIP_BIN_INSTALL_DIR)
    set_tests_properties(valinor-test-failure-diagnostics PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${HIP_BIN_INSTALL_DIR}"
    )
endif()

# ---------------------------------------------------------------------------
# Layer 2 & 3 — GPU Runtime, Kernel Matrix & Synthetic Toy-Model E2E (HIP ON)
# ---------------------------------------------------------------------------
if(VALINOR_ENABLE_HIP)
    set(_test_hsaco_src "${CMAKE_CURRENT_SOURCE_DIR}/gpu/test_hsaco_module.hip")
    set(_test_hsaco_out "${CMAKE_CURRENT_BINARY_DIR}/test_hsaco_module.hsaco")

    set(_hsaco_arch_flags "")
    foreach(_arch IN LISTS VALINOR_GPU_TARGETS)
        list(APPEND _hsaco_arch_flags "--offload-arch=${_arch}")
    endforeach()
    set(_hsaco_bc_flags "")
    if(VALINOR_ROCM_DEVICE_LIB_PATH)
        list(APPEND _hsaco_bc_flags "--rocm-device-lib-path=${VALINOR_ROCM_DEVICE_LIB_PATH}")
    endif()

    add_custom_command(
        OUTPUT "${_test_hsaco_out}"
        COMMAND "${CMAKE_CXX_COMPILER}"
            -x hip
            --offload-device-only
            -O3
            "--rocm-path=${VALINOR_ROCM_ROOT}"
            -isystem "${VALINOR_ROCM_ROOT}/include"
            ${_hsaco_bc_flags}
            ${_hsaco_arch_flags}
            "${_test_hsaco_src}"
            -o "${_test_hsaco_out}"
        DEPENDS "${_test_hsaco_src}"
        COMMENT "[Valinor] Compiling Tier-3 test .hsaco code object (${VALINOR_GPU_TARGETS})"
        VERBATIM
    )
    add_custom_target(valinor_test_hsaco DEPENDS "${_test_hsaco_out}")

    add_executable(valinor-test-runtime
        gpu/test_runtime_gpu.cpp
    )
    valinor_add_hip_sources(valinor-test-runtime PRIVATE
        gpu/test_runtime_gpu_kernels.hip
    )
    add_dependencies(valinor-test-runtime valinor_test_hsaco)

    target_link_libraries(valinor-test-runtime
        PRIVATE
            valinor::engine
            valinor::doctest
            valinor::build_flags
    )
    target_compile_definitions(valinor-test-runtime
        PRIVATE
            VALINOR_TEST_HSACO_PATH="${_test_hsaco_out}"
    )

    add_test(NAME valinor-test-runtime COMMAND valinor-test-runtime)
    set_tests_properties(valinor-test-runtime PROPERTIES RESOURCE_LOCK gpu)
    if(WIN32 AND HIP_BIN_INSTALL_DIR)
        set_tests_properties(valinor-test-runtime PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${HIP_BIN_INSTALL_DIR}"
        )
    endif()

    set(_zspill_llvm_args "")
    if(VALINOR_LLVM_BIN_DIR)
        list(APPEND _zspill_llvm_args --llvm-bin "${VALINOR_LLVM_BIN_DIR}")
    endif()

    # -----------------------------------------------------------------------
    # Layer 2 — Exhaustive QuantTrait<Q> GEMM Kernel Matrix (WP 1.4A / 1B.1)
    # -----------------------------------------------------------------------
    add_executable(valinor-test-kernels-gemm
        gpu/test_kernels_gemm.cpp
    )

    target_link_libraries(valinor-test-kernels-gemm
        PRIVATE
            valinor::engine
            valinor::doctest
            valinor::build_flags
    )

    add_test(NAME valinor-test-kernels-gemm COMMAND valinor-test-kernels-gemm)
    set_tests_properties(valinor-test-kernels-gemm PROPERTIES RESOURCE_LOCK gpu)
    if(WIN32 AND HIP_BIN_INSTALL_DIR)
        set_tests_properties(valinor-test-kernels-gemm PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${HIP_BIN_INSTALL_DIR}"
        )
    endif()

    # -----------------------------------------------------------------------
    # Layer 2 — Exhaustive Attention, Fused Boundary, TP & GPU Sampler Suite (WP 1.4B)
    # -----------------------------------------------------------------------
    add_executable(valinor-test-kernels-attn-sampler
        gpu/test_kernels_attn_sampler.cpp
    )

    target_link_libraries(valinor-test-kernels-attn-sampler
        PRIVATE
            valinor::engine
            valinor::doctest
            valinor::build_flags
    )

    add_test(NAME valinor-test-kernels-attn-sampler COMMAND valinor-test-kernels-attn-sampler)
    set_tests_properties(valinor-test-kernels-attn-sampler PROPERTIES RESOURCE_LOCK gpu)
    if(WIN32 AND HIP_BIN_INSTALL_DIR)
        set_tests_properties(valinor-test-kernels-attn-sampler PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${HIP_BIN_INSTALL_DIR}"
        )
    endif()

    # -----------------------------------------------------------------------
    # Layer 2 — Clean-Room Mamba-2 RecurrentBlock & SSD GPU Suite (WP 2.1)
    # -----------------------------------------------------------------------
    add_executable(valinor-test-mamba2
        gpu/test_mamba2_gpu.cpp
    )

    target_link_libraries(valinor-test-mamba2
        PRIVATE
            valinor::engine
            valinor::core
            valinor::doctest
            valinor::build_flags
    )

    add_test(NAME valinor-test-mamba2 COMMAND valinor-test-mamba2)
    set_tests_properties(valinor-test-mamba2 PROPERTIES RESOURCE_LOCK gpu)
    if(WIN32 AND HIP_BIN_INSTALL_DIR)
        set_tests_properties(valinor-test-mamba2 PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${HIP_BIN_INSTALL_DIR}"
        )
    endif()

    # -----------------------------------------------------------------------
    # Layer 2 — Clean-Room All-33-Quant MoE & MoeBlock GPU Suite (WP 2.2A)
    # -----------------------------------------------------------------------
    add_executable(valinor-test-moe
        gpu/test_moe_gpu.cpp
    )

    target_link_libraries(valinor-test-moe
        PRIVATE
            valinor::engine
            valinor::core
            valinor::doctest
            valinor::build_flags
    )

    add_test(NAME valinor-test-moe COMMAND valinor-test-moe)
    set_tests_properties(valinor-test-moe PROPERTIES RESOURCE_LOCK gpu)
    if(WIN32 AND HIP_BIN_INSTALL_DIR)
        set_tests_properties(valinor-test-moe PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${HIP_BIN_INSTALL_DIR}"
        )
    endif()

    # -----------------------------------------------------------------------
    # Layer 2 — Elastic KV (Near-F16 / Far-Q6/Q4) & Per-Request LoRAHook GPU Suite (M2 WP 2.3)
    # -----------------------------------------------------------------------
    add_executable(valinor-test-elastic-kv-lora
        gpu/test_elastic_kv_and_lora_gpu.cpp
    )

    target_link_libraries(valinor-test-elastic-kv-lora
        PRIVATE
            valinor::engine
            valinor::core
            valinor::doctest
            valinor::build_flags
    )

    add_test(NAME valinor-test-elastic-kv-lora COMMAND valinor-test-elastic-kv-lora)
    set_tests_properties(valinor-test-elastic-kv-lora PROPERTIES RESOURCE_LOCK gpu)
    if(WIN32 AND HIP_BIN_INSTALL_DIR)
        set_tests_properties(valinor-test-elastic-kv-lora PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${HIP_BIN_INSTALL_DIR}"
        )
    endif()

    # -----------------------------------------------------------------------
    # Layer 3 — Synthetic 2 MiB Toy-Model End-to-End Suite (WP 1.6)
    # -----------------------------------------------------------------------
    add_executable(valinor-test-e2e
        e2e/toy_gguf_gen.cpp
        e2e/test_muse_e2e.cpp
    )
    add_dependencies(valinor-test-e2e valinor-engine)

    target_link_libraries(valinor-test-e2e
        PRIVATE
            valinor::engine
            valinor::core
            valinor::doctest
            valinor::build_flags
    )
    target_compile_definitions(valinor-test-e2e
        PRIVATE
            VALINOR_ENGINE_BIN_PATH="$<TARGET_FILE:valinor-engine>"
    )

    add_test(NAME valinor-test-e2e COMMAND valinor-test-e2e)
    set_tests_properties(valinor-test-e2e PROPERTIES RESOURCE_LOCK gpu)
    if(WIN32 AND HIP_BIN_INSTALL_DIR)
        set_tests_properties(valinor-test-e2e PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${HIP_BIN_INSTALL_DIR}"
        )
    endif()

    # -----------------------------------------------------------------------
    # Layer 2 & 3 — Speculative Decoding (DFlash2 + Suffix) & XGrammar E2E (WP 1.7)
    # -----------------------------------------------------------------------
    add_executable(valinor-test-spec-e2e
        e2e/toy_gguf_gen.cpp
        e2e/test_spec_e2e.cpp
    )
    add_dependencies(valinor-test-spec-e2e valinor-engine)

    target_link_libraries(valinor-test-spec-e2e
        PRIVATE
            valinor::engine
            valinor::core
            valinor::json
            valinor::doctest
            valinor::build_flags
    )
    target_compile_definitions(valinor-test-spec-e2e
        PRIVATE
            VALINOR_ENGINE_BIN_PATH="$<TARGET_FILE:valinor-engine>"
    )

    add_test(NAME valinor-test-spec-e2e COMMAND valinor-test-spec-e2e)
    set_tests_properties(valinor-test-spec-e2e PROPERTIES RESOURCE_LOCK gpu)
    if(WIN32 AND HIP_BIN_INSTALL_DIR)
        set_tests_properties(valinor-test-spec-e2e PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${HIP_BIN_INSTALL_DIR}"
        )
    endif()

    # -----------------------------------------------------------------------
    # Layer 4 — Real Multi-Protocol HTTP/SSE Server Integration Suite (WP 1.8)
    # -----------------------------------------------------------------------
    add_executable(valinor-test-server
        e2e/toy_gguf_gen.cpp
        server/test_server_e2e.cpp
    )
    add_dependencies(valinor-test-server valinor-server)

    target_include_directories(valinor-test-server
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}"
    )

    target_link_libraries(valinor-test-server
        PRIVATE
            valinor::server_core
            valinor::engine
            valinor::core
            valinor::httplib
            valinor::json
            valinor::doctest
            valinor::build_flags
    )

    add_test(NAME valinor-test-server COMMAND valinor-test-server)
    set_tests_properties(valinor-test-server PROPERTIES RESOURCE_LOCK gpu)
    if(WIN32 AND HIP_BIN_INSTALL_DIR)
        set_tests_properties(valinor-test-server PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${HIP_BIN_INSTALL_DIR}"
        )
    endif()

    # -----------------------------------------------------------------------
    # Layer 3 — Built-In Benchmark, Roofline Profiler & Live Auto-Tuner E2E (WP 1.9)
    # -----------------------------------------------------------------------
    add_executable(valinor-test-bench-e2e
        e2e/toy_gguf_gen.cpp
        e2e/test_bench_e2e.cpp
    )
    add_dependencies(valinor-test-bench-e2e valinor-engine valinor-server)

    target_link_libraries(valinor-test-bench-e2e
        PRIVATE
            valinor::server_core
            valinor::engine
            valinor::core
            valinor::httplib
            valinor::json
            valinor::doctest
            valinor::build_flags
    )
    target_compile_definitions(valinor-test-bench-e2e
        PRIVATE
            VALINOR_ENGINE_BIN_PATH="$<TARGET_FILE:valinor-engine>"
    )

    add_test(NAME valinor-test-bench-e2e COMMAND valinor-test-bench-e2e)
    set_tests_properties(valinor-test-bench-e2e PROPERTIES RESOURCE_LOCK gpu)
    if(WIN32 AND HIP_BIN_INSTALL_DIR)
        set_tests_properties(valinor-test-bench-e2e PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${HIP_BIN_INSTALL_DIR}"
        )
    endif()

    # -----------------------------------------------------------------------
    # Layer 3 — Synthetic Toy Cascade-3 (nemotron_h_moe) E2E Suite (M2 WP 2.2B)
    # -----------------------------------------------------------------------
    add_executable(valinor-test-cascade3-e2e
        e2e/toy_gguf_gen.cpp
        e2e/test_cascade3_e2e.cpp
    )
    add_dependencies(valinor-test-cascade3-e2e valinor-engine)

    target_link_libraries(valinor-test-cascade3-e2e
        PRIVATE
            valinor::engine
            valinor::core
            valinor::json
            valinor::doctest
            valinor::build_flags
    )
    target_compile_definitions(valinor-test-cascade3-e2e
        PRIVATE
            VALINOR_ENGINE_BIN_PATH="$<TARGET_FILE:valinor-engine>"
    )

    add_test(NAME valinor-test-cascade3-e2e COMMAND valinor-test-cascade3-e2e)
    set_tests_properties(valinor-test-cascade3-e2e PROPERTIES RESOURCE_LOCK gpu)
    if(WIN32 AND HIP_BIN_INSTALL_DIR)
        set_tests_properties(valinor-test-cascade3-e2e PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${HIP_BIN_INSTALL_DIR}"
        )
    endif()

    # Consolidated ADR-0003 Zero-Spill Check across all compiled libraries, binaries, .hsaco, and GPU tests.
    # Deduplicates shared offload bundles across inputs while verifying EVERY unique compiled kernel once.
    add_test(
        NAME check_zero_spill_all
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py"
            ${_zspill_llvm_args}
            --require-non-empty
            --input "$<TARGET_FILE:valinor_engine>"
            --input "$<TARGET_FILE:valinor-engine>"
            --input "$<TARGET_FILE:valinor-server>"
            --input "${_test_hsaco_out}"
            --input "$<TARGET_FILE:valinor-test-runtime>"
            --input "$<TARGET_FILE:valinor-test-kernels-gemm>"
            --input "$<TARGET_FILE:valinor-test-kernels-attn-sampler>"
            --input "$<TARGET_FILE:valinor-test-mamba2>"
            --input "$<TARGET_FILE:valinor-test-moe>"
            --input "$<TARGET_FILE:valinor-test-elastic-kv-lora>"
            --input "$<TARGET_FILE:valinor-test-e2e>"
            --input "$<TARGET_FILE:valinor-test-spec-e2e>"
            --input "$<TARGET_FILE:valinor-test-server>"
            --input "$<TARGET_FILE:valinor-test-bench-e2e>"
            --input "$<TARGET_FILE:valinor-test-cascade3-e2e>"
    )
endif()

# ---------------------------------------------------------------------------
# Third-Party Pinned Dependency Smoke Test (verifies all 6 FetchContent deps)
# ---------------------------------------------------------------------------
add_executable(valinor-test-deps
    unit/test_deps_smoke.cpp
)

target_link_libraries(valinor-test-deps
    PRIVATE
        valinor::doctest
        valinor::json
        valinor::httplib
        valinor::minja
        valinor::stb
        valinor::xgrammar
        valinor::build_flags
)

if(WIN32)
    target_link_libraries(valinor-test-deps PRIVATE ws2_32)
endif()

add_test(NAME valinor-test-deps COMMAND valinor-test-deps)

# ---------------------------------------------------------------------------
# ADR-0002 Firewall, ADR-0003 Zero-Spill & ADR-0011 ISA Hazard / Roofline Gates
# ---------------------------------------------------------------------------
add_test(
    NAME check_firewall
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/scripts/check_firewall.py" --root "${CMAKE_SOURCE_DIR}"
)

add_test(
    NAME check_firewall_selftest
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/scripts/check_firewall.py" --self-test
)

add_test(
    NAME check_zero_spill_selftest
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py" --self-test
)

add_test(
    NAME check_isa_hazards
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/scripts/check_isa_hazards.py" --root "${CMAKE_SOURCE_DIR}"
)

add_test(
    NAME check_isa_hazards_selftest
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/scripts/check_isa_hazards.py" --selftest
)

add_test(
    NAME check_roofline_gate_selftest
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/scripts/check_roofline_gate.py" --selftest
)

get_filename_component(_valinor_parent_dir "${CMAKE_SOURCE_DIR}" DIRECTORY)

set(_cpu_port_extra_args "")
if(EXISTS "${_valinor_parent_dir}/scripts/package-linux.sh")
    list(APPEND _cpu_port_extra_args --repo-root "${_valinor_parent_dir}")
endif()
find_program(_valinor_llvm_objdump
    NAMES llvm-objdump
    PATHS "${VALINOR_LLVM_BIN_DIR}"
    NO_DEFAULT_PATH
)
if(NOT _valinor_llvm_objdump)
    find_program(_valinor_llvm_objdump NAMES llvm-objdump)
endif()
if(_valinor_llvm_objdump)
    get_filename_component(_valinor_objdump_dir "${_valinor_llvm_objdump}" DIRECTORY)
    list(APPEND _cpu_port_extra_args
        --llvm-bin "${_valinor_objdump_dir}"
        --obj-dir "${CMAKE_BINARY_DIR}/core"
        --obj-dir "${CMAKE_BINARY_DIR}/engine"
        --obj-dir "${CMAKE_BINARY_DIR}/server"
        --obj-dir "${CMAKE_BINARY_DIR}/monitor"
    )
endif()

add_test(
    NAME check_cpu_portability
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/scripts/check_cpu_portability.py"
        --root "${CMAKE_SOURCE_DIR}"
        ${_cpu_port_extra_args}
)

add_test(
    NAME check_cpu_portability_selftest
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/scripts/check_cpu_portability.py" --selftest
)

add_test(
    NAME check_error_logging
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/scripts/check_error_logging.py" --root "${CMAKE_SOURCE_DIR}"
)

add_test(
    NAME check_error_logging_selftest
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/scripts/check_error_logging.py" --selftest
)

# Standalone /valinor/ builds (ADR-0002) have no parent monorepo; only register the
# cross-repo ecosystem sync gates when sibling launcher and packaging scripts exist.
if(EXISTS "${_valinor_parent_dir}/tools/valinor-launcher/launcher-core.cpp" AND
   EXISTS "${_valinor_parent_dir}/scripts/package-linux.sh")
    add_test(
        NAME check_ecosystem_sync
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/scripts/check_ecosystem_sync.py"
            --repo-root "${_valinor_parent_dir}"
    )
    add_test(
        NAME check_ecosystem_sync_selftest
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/scripts/check_ecosystem_sync.py"
            --repo-root "${_valinor_parent_dir}" --selftest
    )
endif()

add_test(
    NAME check_quant_parity
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/scripts/check_quant_parity.py" --root "${CMAKE_SOURCE_DIR}"
)

add_test(
    NAME check_quant_parity_selftest
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/scripts/check_quant_parity.py" --selftest
)

add_test(
    NAME test_dev_server_bench
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/tests/python/test_dev_server_bench.py"
)

add_test(
    NAME test_dev_server_bench_hardening
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/scripts/test_dev_server_bench.py"
)

add_test(
    NAME test_check_roofline_gate_dev_proxy
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/tests/python/test_check_roofline_gate_dev_proxy.py"
)
