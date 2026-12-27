#pragma once

#include "metal_lm/types.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace metal_lm::metal {
class Buffer;
}

namespace metal_lm {

// Non-owning view into a Metal buffer (typically a zero-copy mmap'd safetensors shard).
struct TensorView {
    const metal::Buffer* buffer = nullptr;
    size_t byte_offset = 0;
    size_t byte_size = 0;
    DType dtype = DType::BF16;
    std::vector<int64_t> shape;

    bool valid() const noexcept { return buffer != nullptr; }
    size_t ndim() const noexcept { return shape.size(); }

    int64_t dim(size_t i) const noexcept { return shape[i]; }

    size_t numel() const noexcept {
        if (shape.empty()) return 0;
        size_t n = 1;
        for (int64_t d : shape) {
            if (d < 0) return 0;
            const size_t ud = static_cast<size_t>(d);
            if (ud == 0) return 0;
            if (n > std::numeric_limits<size_t>::max() / ud) return 0;
            n *= ud;
        }
        return n;
    }

    // Returns CPU-accessible pointer if backing Metal buffer is StorageMode::Shared.
    const uint8_t* host_bytes() const noexcept;

    template <typename T>
    const T* host_data() const noexcept {
        return reinterpret_cast<const T*>(host_bytes());
    }
};

} // namespace metal_lm
