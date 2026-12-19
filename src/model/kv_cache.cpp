#include "metal_lm/model.h"

#include "metal/metal_context.h"

#include <stdexcept>

namespace metal_lm {

struct KVCache::LayerBuffers {
    metal::Buffer k;
    metal::Buffer v;
};

KVCache::KVCache(const metal::Device& device, const ModelConfig& config, uint32_t max_seq_len)
    : max_seq_len_(max_seq_len) {
    if (max_seq_len == 0) {
        throw std::invalid_argument("KVCache max_seq_len must be > 0");
    }

    const size_t elem_bytes = dtype_size(config.dtype);
    const size_t per_buf_bytes =
        static_cast<size_t>(config.num_key_value_heads) * max_seq_len * config.head_dim * elem_bytes;

    layers_.reserve(config.num_hidden_layers);
    for (uint32_t l = 0; l < config.num_hidden_layers; ++l) {
        LayerBuffers lb;
        lb.k = device.create_buffer(per_buf_bytes, metal::StorageMode::Private);
        lb.v = device.create_buffer(per_buf_bytes, metal::StorageMode::Private);
        layers_.push_back(std::move(lb));
    }
    memory_bytes_ = static_cast<size_t>(config.num_hidden_layers) * 2u * per_buf_bytes;
}

KVCache::~KVCache() = default;
KVCache::KVCache(KVCache&&) noexcept = default;
KVCache& KVCache::operator=(KVCache&&) noexcept = default;

void KVCache::truncate(uint32_t new_len) noexcept {
    if (new_len < seq_len_) seq_len_ = new_len;
}

const metal::Buffer& KVCache::k_buffer(uint32_t layer) const {
    return layers_.at(layer).k;
}

const metal::Buffer& KVCache::v_buffer(uint32_t layer) const {
    return layers_.at(layer).v;
}

} // namespace metal_lm
