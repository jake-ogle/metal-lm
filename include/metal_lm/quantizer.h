#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string_view>

namespace metal_lm {

struct QuantizeResult {
    size_t num_tensors_total = 0;
    size_t num_tensors_quantized = 0;
    size_t num_output_shards = 1;
    size_t input_bytes = 0;
    size_t output_bytes = 0;
    double elapsed_ms = 0.0;
};

using QuantizeProgressCallback =
    std::function<void(size_t done_tensors,
                       size_t total_tensors,
                       size_t bytes_written,
                       std::string_view current_tensor)>;

struct QuantizeOptions {
    uint32_t bits = 4;
    uint32_t group_size = 64;
    bool quantize_embeddings = true;
    // Automatically shard output as model-00001-of-0000N.safetensors + index.json
    // when output exceeds max_shard_bytes (default 4 GiB, safely under Metal maxBufferLength).
    size_t max_shard_bytes = 4ull * 1024 * 1024 * 1024;
    QuantizeProgressCallback on_progress = {};
};

// Two-pass out-of-core streaming quantizer: converts a HuggingFace BF16/FP16 safetensors
// model directory into MLX-compatible affine group-quantized safetensors (Q4 or Q8,
// group_size 32/64/128) using O(largest_tensor) RAM regardless of total model size.
QuantizeResult quantize_model(const std::filesystem::path& input_dir,
                              const std::filesystem::path& output_dir,
                              const QuantizeOptions& options);

// Convenience overload preserving the 5-argument signature.
inline QuantizeResult quantize_model(const std::filesystem::path& input_dir,
                                     const std::filesystem::path& output_dir,
                                     uint32_t bits = 4,
                                     uint32_t group_size = 64,
                                     bool quantize_embeddings = true) {
    QuantizeOptions opts;
    opts.bits = bits;
    opts.group_size = group_size;
    opts.quantize_embeddings = quantize_embeddings;
    return quantize_model(input_dir, output_dir, opts);
}

} // namespace metal_lm
