#pragma once

#include "metal/metal_context.h"

#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

namespace metal_lm::metal {

// Compiles embedded .metal shader sources on demand (prepending common.metal)
// and caches resulting ShaderLibrary and ComputePipeline objects.
class ShaderRegistry {
public:
    explicit ShaderRegistry(const Device& device);

    ShaderLibrary& get_library(std::string_view shader_filename);
    const ComputePipeline& get_pipeline(std::string_view shader_filename,
                                        std::string_view function_name);

private:
    const Device& device_;
    std::mutex mu_;
    std::unordered_map<std::string, ShaderLibrary> libraries_;
};

} // namespace metal_lm::metal
