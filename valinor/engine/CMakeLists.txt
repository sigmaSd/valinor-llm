# valinor/engine — Clean-room GPU & model execution engine (ADR-0002, ADR-0003)
# libvalinor_engine links ONLY valinor::core, header-only valinor::json, and
# (when VALINOR_ENABLE_HIP=ON) valinor::amdhip64 — ZERO HTTP, ZERO UI.

add_library(valinor_engine STATIC
    src/hooks.cpp
    src/hooks/lora_hook.cpp
    src/loop_adapter.cpp
    src/kv/paged_kv_manager.cpp
    src/kv/elastic_kv.cpp
    src/kv/kv_pool_buffers.cpp
    src/kv/kv_snapshot.cpp
    src/kv/radix_prefix_tree.cpp
    src/blocks/norm_block.cpp
    src/blocks/attention_block.cpp
    src/blocks/dense_ffn_block.cpp
    src/blocks/lm_head_block.cpp
    src/blocks/moe_block.cpp
    src/blocks/recurrent_block.cpp
    src/model_runner.cpp
    src/parity.cpp
    src/models/muse_glimmer.cpp
    src/models/nemotron_h_moe.cpp
    src/models/standard_dense.cpp
    src/runtime/hip_raii.cpp
    src/runtime/vram_planner.cpp
    src/runtime/vram_allocator.cpp
    src/runtime/graph_cache.cpp
    src/runtime/tp_planner.cpp
    src/runtime/tp_world.cpp
    src/kernels/weight_tensor.cpp
    src/kernels/quant_repack.cpp
    src/kernels/quants/iq_tables.cpp
    src/kernels/gemm_dispatch.cpp
    src/kernels/kv_layout.cpp
    src/kernels/fused_ops_dispatch.cpp
    src/kernels/mamba2_dispatch.cpp
    src/kernels/moe_dispatch.cpp
    src/kernels/paged_attention_dispatch.cpp
    src/kernels/tp_sampler_dispatch.cpp
    src/kernels/reference_cpu.cpp
    src/spec/tree_builder.cpp
    src/spec/suffix_drafter.cpp
    src/spec/grammar_sampler.cpp
    src/spec/dflash2_drafter.cpp
    src/vocab/tokenizer.cpp
    src/bench/roofline_profiler.cpp
    src/bench/bench_runner.cpp
    src/bench/bench_runner_gpu.cpp
    src/bench/auto_tuner.cpp
    src/bench/auto_tuner_gpu.cpp
    src/vision/image_preprocess.cpp
    src/vision/vision_cache.cpp
    src/vision/muse_vision.cpp
)

add_library(valinor::engine ALIAS valinor_engine)

target_include_directories(valinor_engine
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(valinor_engine
    PUBLIC
        valinor::core
    PRIVATE
        valinor::json
        valinor::xgrammar
        valinor::stb_impl
        valinor::build_flags
)

if(UNIX)
    find_package(Threads REQUIRED)
    target_link_libraries(valinor_engine PRIVATE Threads::Threads)
endif()

if(VALINOR_ENABLE_HIP)
    target_link_libraries(valinor_engine PUBLIC valinor::amdhip64)

    set(_valinor_all_quants "Q4_K;Q5_K;Q6_K;Q8_0;BF16;F16;Q2_K;Q3_K;Q2_0;Q4_0;Q5_0;MXFP4;NVFP4;FP8;IQ2_XXS;IQ2_XS;IQ2_S;IQ2_M;IQ3_XXS;IQ3_XS;IQ3_S;IQ3_K;IQ3_KS;IQ4_NL;IQ4_XS;IQ4_K;IQ4_KS;IQ5_K;IQ6_K;Q4_1;Q5_1;IQ1_S;IQ1_M")
    string(TOUPPER "${VALINOR_QUANTS}" _valinor_quants_upper)
    if(_valinor_quants_upper STREQUAL "ALL")
        set(_valinor_enabled_quants ${_valinor_all_quants})
    else()
        set(_valinor_enabled_quants ${_valinor_quants_upper})
    endif()

    set(_valinor_hip_kernel_sources
        src/runtime/tp_runtime_kernels.hip
        src/kernels/splitk_reduce.hip
        src/kernels/fused_ops.hip
        src/kernels/mamba2.hip
        src/kernels/moe_kernels.hip
        src/kernels/paged_attention_k_f16.hip
        src/kernels/paged_attention_k_fp8.hip
        src/kernels/paged_attention_k_q8.hip
        src/kernels/paged_attention_k_q6.hip
        src/kernels/paged_attention_k_q5.hip
        src/kernels/paged_attention_k_q4.hip
        src/kernels/paged_attention_aux.hip
        src/kernels/elastic_kv_kernels.hip
        src/hooks/lora_kernels.hip
        src/kernels/tp_sampler.hip
        src/spec/dflash2_kernels.hip
        src/vision/muse_vision_kernels.hip
    )

    set(_valinor_enabled_list_msg "")
    foreach(_q IN LISTS _valinor_enabled_quants)
        if(_q STREQUAL "Q4_K")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_Q4_K=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/q4k.hip)
            list(APPEND _valinor_enabled_list_msg Q4_K)
        elseif(_q STREQUAL "Q5_K")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_Q5_K=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/q5k.hip)
            list(APPEND _valinor_enabled_list_msg Q5_K)
        elseif(_q STREQUAL "Q6_K")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_Q6_K=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/q6k.hip)
            list(APPEND _valinor_enabled_list_msg Q6_K)
        elseif(_q STREQUAL "Q8_0")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_Q8_0=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/q8_0.hip)
            list(APPEND _valinor_enabled_list_msg Q8_0)
        elseif(_q STREQUAL "BF16")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_BF16=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/bf16.hip)
            list(APPEND _valinor_enabled_list_msg BF16)
        elseif(_q STREQUAL "F16")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_F16=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/f16.hip)
            list(APPEND _valinor_enabled_list_msg F16)
        elseif(_q STREQUAL "Q2_K")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_Q2_K=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/q2k.hip)
            list(APPEND _valinor_enabled_list_msg Q2_K)
        elseif(_q STREQUAL "Q3_K")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_Q3_K=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/q3k.hip)
            list(APPEND _valinor_enabled_list_msg Q3_K)
        elseif(_q STREQUAL "Q2_0")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_Q2_0=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/q2_0.hip)
            list(APPEND _valinor_enabled_list_msg Q2_0)
        elseif(_q STREQUAL "Q4_0")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_Q4_0=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/q4_0.hip)
            list(APPEND _valinor_enabled_list_msg Q4_0)
        elseif(_q STREQUAL "Q5_0")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_Q5_0=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/q5_0.hip)
            list(APPEND _valinor_enabled_list_msg Q5_0)
        elseif(_q STREQUAL "MXFP4")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_MXFP4=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/mxfp4.hip)
            list(APPEND _valinor_enabled_list_msg MXFP4)
        elseif(_q STREQUAL "NVFP4")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_NVFP4=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/nvfp4.hip)
            list(APPEND _valinor_enabled_list_msg NVFP4)
        elseif(_q STREQUAL "FP8")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_FP8=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/fp8.hip)
            list(APPEND _valinor_enabled_list_msg FP8)
        elseif(_q STREQUAL "IQ2_XXS")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_IQ2_XXS=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/iq2_xxs.hip)
            list(APPEND _valinor_enabled_list_msg IQ2_XXS)
        elseif(_q STREQUAL "IQ2_XS")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_IQ2_XS=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/iq2_xs.hip)
            list(APPEND _valinor_enabled_list_msg IQ2_XS)
        elseif(_q STREQUAL "IQ2_S")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_IQ2_S=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/iq2_s.hip)
            list(APPEND _valinor_enabled_list_msg IQ2_S)
        elseif(_q STREQUAL "IQ2_M")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_IQ2_M=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/iq2_m.hip)
            list(APPEND _valinor_enabled_list_msg IQ2_M)
        elseif(_q STREQUAL "IQ3_XXS")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_IQ3_XXS=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/iq3_xxs.hip)
            list(APPEND _valinor_enabled_list_msg IQ3_XXS)
        elseif(_q STREQUAL "IQ3_XS")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_IQ3_XS=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/iq3_xs.hip)
            list(APPEND _valinor_enabled_list_msg IQ3_XS)
        elseif(_q STREQUAL "IQ3_S")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_IQ3_S=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/iq3_s.hip)
            list(APPEND _valinor_enabled_list_msg IQ3_S)
        elseif(_q STREQUAL "IQ3_K")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_IQ3_K=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/iq3_k.hip)
            list(APPEND _valinor_enabled_list_msg IQ3_K)
        elseif(_q STREQUAL "IQ3_KS")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_IQ3_KS=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/iq3_ks.hip)
            list(APPEND _valinor_enabled_list_msg IQ3_KS)
        elseif(_q STREQUAL "IQ4_NL")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_IQ4_NL=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/iq4_nl.hip)
            list(APPEND _valinor_enabled_list_msg IQ4_NL)
        elseif(_q STREQUAL "IQ4_XS")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_IQ4_XS=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/iq4_xs.hip)
            list(APPEND _valinor_enabled_list_msg IQ4_XS)
        elseif(_q STREQUAL "IQ4_K")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_IQ4_K=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/iq4_k.hip)
            list(APPEND _valinor_enabled_list_msg IQ4_K)
        elseif(_q STREQUAL "IQ4_KS")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_IQ4_KS=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/iq4_ks.hip)
            list(APPEND _valinor_enabled_list_msg IQ4_KS)
        elseif(_q STREQUAL "IQ5_K")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_IQ5_K=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/iq5_k.hip)
            list(APPEND _valinor_enabled_list_msg IQ5_K)
        elseif(_q STREQUAL "IQ6_K")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_IQ6_K=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/iq6_k.hip)
            list(APPEND _valinor_enabled_list_msg IQ6_K)
        elseif(_q STREQUAL "Q4_1")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_Q4_1=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/q4_1.hip)
            list(APPEND _valinor_enabled_list_msg Q4_1)
        elseif(_q STREQUAL "Q5_1")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_Q5_1=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/q5_1.hip)
            list(APPEND _valinor_enabled_list_msg Q5_1)
        elseif(_q STREQUAL "IQ1_S")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_IQ1_S=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/iq1_s.hip)
            list(APPEND _valinor_enabled_list_msg IQ1_S)
        elseif(_q STREQUAL "IQ1_M")
            target_compile_definitions(valinor_engine PRIVATE VALINOR_QUANT_ENABLE_IQ1_M=1)
            list(APPEND _valinor_hip_kernel_sources src/kernels/quants/iq1_m.hip)
            list(APPEND _valinor_enabled_list_msg IQ1_M)
        else()
            message(FATAL_ERROR "Unknown or unimplemented quant '${_q}' in VALINOR_QUANTS (supported: ALL or subset of ${_valinor_all_quants})")
        endif()
    endforeach()

    valinor_add_hip_sources(valinor_engine PRIVATE ${_valinor_hip_kernel_sources})
    message(STATUS "[Valinor] Enabled Tier-A QuantTrait TUs: ${_valinor_enabled_list_msg}")
endif()

# Thin CLI binary (valinor-engine): --valinor-auto-dry-run, greedy/sampling decode, --parity-check
add_executable(valinor-engine
    src/cli/main.cpp
)

target_link_libraries(valinor-engine
    PRIVATE
        valinor::engine
        valinor::core
        valinor::json
        valinor::httplib
        valinor::minja
        valinor::build_flags
)

if(WIN32)
    target_link_libraries(valinor-engine PRIVATE ws2_32 winmm)
    # Match Linux's 8 MiB thread stack reserve (Windows defaults to 1 MiB)
    if(MSVC OR CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        target_link_options(valinor-engine PRIVATE /STACK:8388608)
    else()
        target_link_options(valinor-engine PRIVATE -Wl,/STACK:8388608)
    endif()
endif()
