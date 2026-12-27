#include "metal_lm/model.h"

#include "metal/metal_context.h"

#include <limits>
#include <stdexcept>

namespace metal_lm {

namespace {

size_t checked_mul_size(size_t a, size_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        throw std::overflow_error(std::string("size_t overflow computing ") + what);
    }
    return a * b;
}

} // namespace

struct KVCache::LayerBuffers {
    metal::Buffer k;
    metal::Buffer v;
};

KVCache::KVCache(const metal::Device& device, const ModelConfig& config, uint32_t max_seq_len)
    : max_seq_len_(max_seq_len) {
    if (max_seq_len == 0) {
        throw std::invalid_argument("KVCache max_seq_len must be > 0");
    }
    if (config.num_hidden_layers == 0 || config.num_key_value_heads == 0 || config.head_dim == 0) {
        throw std::invalid_argument("KVCache model dimensions must be > 0");
    }

    const size_t elem_bytes = dtype_size(config.dtype);
    if (elem_bytes == 0) {
        throw std::invalid_argument("KVCache unsupported dtype");
    }
    size_t per_buf_bytes = checked_mul_size(config.num_key_value_heads, max_seq_len, "KV cache size");
    per_buf_bytes = checked_mul_size(per_buf_bytes, config.head_dim, "KV cache size");
    per_buf_bytes = checked_mul_size(per_buf_bytes, elem_bytes, "KV cache size");

    const uint64_t max_buf = device.info().max_buffer_length;
    if (max_buf > 0 && per_buf_bytes > max_buf) {
        throw std::runtime_error("Requested KV cache per-layer buffer (" +
                                 std::to_string(per_buf_bytes) +
                                 " bytes) exceeds device max_buffer_length (" +
                                 std::to_string(max_buf) + ")");
    }

    const size_t total_bytes =
        checked_mul_size(checked_mul_size(config.num_hidden_layers, 2u, "KV cache total bytes"),
                         per_buf_bytes, "KV cache total bytes");

    layers_.reserve(config.num_hidden_layers);
    for (uint32_t l = 0; l < config.num_hidden_layers; ++l) {
        LayerBuffers lb;
        lb.k = device.create_buffer(per_buf_bytes, metal::StorageMode::Private);
        lb.v = device.create_buffer(per_buf_bytes, metal::StorageMode::Private);
        layers_.push_back(std::move(lb));
    }
    memory_bytes_ = total_bytes;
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
