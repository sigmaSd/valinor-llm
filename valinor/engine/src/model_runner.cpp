#include "valinor/engine/model_runner.hpp"

#include <algorithm>

namespace valinor::engine {

ModelRegistry& ModelRegistry::global() {
    static ModelRegistry reg = []() {
        ModelRegistry r;
        (void)r.register_architecture("muse-glimmer", []() {
            return make_muse_glimmer_runner();
        });
        (void)r.register_architecture("nemotron_h_moe", []() {
            return make_nemotron_h_moe_runner();
        });
        for (const char* dense_arch : {"llama", "qwen2", "qwen3", "mistral"}) {
            (void)r.register_architecture(dense_arch, []() {
                return make_standard_dense_runner();
            });
        }
        return r;
    }();
    return reg;
}

core::Status ModelRegistry::register_architecture(
    std::string architecture,
    RunnerFactory factory) {
    if (architecture.empty() || !factory) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "ModelRegistry::register_architecture requires non-empty architecture and factory");
    }
    factories_.insert_or_assign(std::move(architecture), std::move(factory));
    return core::Status::Ok();
}

bool ModelRegistry::has_architecture(std::string_view architecture) const noexcept {
    return factories_.find(std::string(architecture)) != factories_.end();
}

core::Result<std::unique_ptr<IModelRunner>> ModelRegistry::create_for_architecture(
    std::string_view architecture) const {
    auto it = factories_.find(std::string(architecture));
    if (it == factories_.end()) {
        std::string supported;
        for (const auto& name : supported_architectures()) {
            if (!supported.empty()) supported += ", ";
            supported += name;
        }
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "ModelRegistry: unsupported architecture '" + std::string(architecture) +
                "' for Valinor Native (supported: " + supported +
                "); use a supported model or select Valinor Classic in valinor-launcher");
    }
    auto runner = it->second();
    if (!runner) {
        return core::Status::Error(
            core::ErrorCode::InternalError,
            "ModelRegistry: factory returned null runner for '" + std::string(architecture) + "'");
    }
    return runner;
}

core::Result<std::unique_ptr<IModelRunner>> ModelRegistry::create_for_gguf(
    const std::filesystem::path& model_path,
    const core::IFileSystem* fs) const {
    auto summary = core::read_gguf_summary(model_path, fs);
    if (!summary.ok()) {
        return summary.status();
    }
    if (summary.value().architecture.empty()) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "ModelRegistry: GGUF missing general.architecture metadata");
    }
    return create_for_architecture(summary.value().architecture);
}

std::vector<std::string> ModelRegistry::supported_architectures() const {
    std::vector<std::string> out;
    out.reserve(factories_.size());
    for (const auto& [arch, fn] : factories_) {
        (void)fn;
        out.push_back(arch);
    }
    std::sort(out.begin(), out.end());
    return out;
}

} // namespace valinor::engine
