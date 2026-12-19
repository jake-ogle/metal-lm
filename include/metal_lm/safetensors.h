#pragma once

#include "metal_lm/tensor.h"

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace metal_lm::metal {
class Buffer;
class Device;
}

namespace metal_lm {

// Loads single-file (model.safetensors) or multi-shard (model.safetensors.index.json)
// HuggingFace safetensors checkpoints directly into zero-copy mmap'd Metal buffers.
class SafetensorsModel {
public:
    SafetensorsModel() = default;
    ~SafetensorsModel();

    SafetensorsModel(const SafetensorsModel&) = delete;
    SafetensorsModel& operator=(const SafetensorsModel&) = delete;
    SafetensorsModel(SafetensorsModel&&) noexcept;
    SafetensorsModel& operator=(SafetensorsModel&&) noexcept;

    static SafetensorsModel load_from_dir(const metal::Device& device,
                                          const std::filesystem::path& model_dir);
    static SafetensorsModel load_single_file(const metal::Device& device,
                                             const std::filesystem::path& file_path);

    bool has(std::string_view name) const noexcept;
    const TensorView& get(std::string_view name) const;
    const TensorView* try_get(std::string_view name) const noexcept;

    std::vector<std::string> names() const;
    size_t num_tensors() const noexcept { return tensors_.size(); }
    size_t num_shards() const noexcept { return shards_.size(); }
    size_t total_mapped_bytes() const noexcept { return total_mapped_bytes_; }

private:
    struct Shard {
        std::filesystem::path path;
        std::unique_ptr<metal::Buffer> buffer;
        size_t file_size = 0;
        size_t data_offset = 0;
    };

    void load_shard(const metal::Device& device, const std::filesystem::path& file_path);

    std::vector<Shard> shards_;
    std::vector<std::unique_ptr<metal::Buffer>> aligned_fallbacks_;
    std::unordered_map<std::string, TensorView> tensors_;
    size_t total_mapped_bytes_ = 0;
};

} // namespace metal_lm
