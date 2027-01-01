add_library(valinor_core STATIC
    src/log.cpp
    src/diagnostics.cpp
    src/fault_injector.cpp
    src/sys_interfaces.cpp
    src/sha256.cpp
    src/gguf.cpp
    src/hw_probe.cpp
    src/health_guard.cpp
    src/calibration.cpp
    src/autopilot.cpp
    src/dynamic_expert_cache.cpp
    src/valcache.cpp
)

if(WIN32)
    target_sources(valinor_core PRIVATE src/hw_probe_win.cpp)
elseif(UNIX AND NOT APPLE)
    target_sources(valinor_core PRIVATE src/hw_probe_linux.cpp)
else()
    target_sources(valinor_core PRIVATE src/hw_probe_linux.cpp)
endif()

add_library(valinor::core ALIAS valinor_core)

target_include_directories(valinor_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

# Zero GPU/HIP link and zero HTTP dependency in valinor_core (ADR-0002)
target_link_libraries(valinor_core
    PRIVATE
        valinor::build_flags
        valinor::json
)

if(UNIX)
    find_package(Threads REQUIRED)
    target_link_libraries(valinor_core PRIVATE Threads::Threads)
endif()
