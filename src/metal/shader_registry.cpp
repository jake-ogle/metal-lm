#include "metal/shader_registry.h"

#include "embedded_shaders.h"

#include <stdexcept>
#include <string>

namespace metal_lm::metal {

ShaderRegistry::ShaderRegistry(const Device& device) : device_(device) {}

ShaderLibrary& ShaderRegistry::get_library(std::string_view shader_filename) {
    std::lock_guard<std::mutex> lock(mu_);
    std::string key(shader_filename);
    if (auto it = libraries_.find(key); it != libraries_.end()) {
        return it->second;
    }

    std::string_view body = shaders::find_shader(shader_filename);
    if (body.empty()) {
        throw std::runtime_error("Embedded shader not found: " + key);
    }

    std::string combined;
    if (shader_filename != "common.metal") {
        std::string_view common = shaders::find_shader("common.metal");
        combined.reserve(common.size() + body.size() + 2);
        combined.append(common);
        combined.push_back('\n');
        combined.append(body);
    } else {
        combined.assign(body);
    }

    ShaderLibrary lib = device_.compile_source(combined, /*fast_math=*/true);
    auto [it, _] = libraries_.emplace(std::move(key), std::move(lib));
    return it->second;
}

const ComputePipeline& ShaderRegistry::get_pipeline(std::string_view shader_filename,
                                                    std::string_view function_name) {
    return get_library(shader_filename).get_pipeline(function_name);
}

} // namespace metal_lm::metal
