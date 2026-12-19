#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace metal_lm::metal {

struct Dim3 {
    uint32_t x = 1;
    uint32_t y = 1;
    uint32_t z = 1;
};

enum class StorageMode : uint8_t {
    Shared = 0,   // CPU + GPU accessible (unified memory)
    Private = 1,  // GPU-only (enables Apple Silicon lossless compression)
};

struct DeviceInfo {
    std::string name;
    uint64_t recommended_max_working_set_bytes = 0;
    uint64_t max_threadgroup_memory_bytes = 0;
    uint64_t max_buffer_length = 0;
    size_t page_size = 16384;
    bool has_unified_memory = false;
    bool supports_bfloat16 = false;
    bool supports_apple9 = false;
};

class Device;
class CommandBuffer;

// Move-only RAII wrapper around id<MTLBuffer>.
class Buffer {
public:
    Buffer() = default;
    ~Buffer();

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;

    bool valid() const noexcept { return handle_ != nullptr; }
    size_t size() const noexcept { return size_; }
    StorageMode storage_mode() const noexcept { return mode_; }

    // Non-null only for StorageMode::Shared buffers.
    void* data() const noexcept;

    template <typename T>
    T* data_as() const noexcept {
        return static_cast<T*>(data());
    }

    void* native_handle() const noexcept { return handle_; }

private:
    friend class Device;
    Buffer(void* retained_mtl_buffer, size_t size, StorageMode mode) noexcept;
    void reset() noexcept;

    void* handle_ = nullptr;
    size_t size_ = 0;
    StorageMode mode_ = StorageMode::Shared;
};

// Move-only RAII wrapper around id<MTLComputePipelineState>.
class ComputePipeline {
public:
    ComputePipeline() = default;
    ~ComputePipeline();

    ComputePipeline(const ComputePipeline&) = delete;
    ComputePipeline& operator=(const ComputePipeline&) = delete;
    ComputePipeline(ComputePipeline&& other) noexcept;
    ComputePipeline& operator=(ComputePipeline&& other) noexcept;

    bool valid() const noexcept { return handle_ != nullptr; }
    uint32_t max_total_threads_per_threadgroup() const noexcept;
    uint32_t thread_execution_width() const noexcept;
    void* native_handle() const noexcept { return handle_; }

private:
    friend class ShaderLibrary;
    explicit ComputePipeline(void* retained_pso) noexcept;
    void reset() noexcept;

    void* handle_ = nullptr;
};

// Compiles MSL source at runtime and caches compute pipeline states.
class ShaderLibrary {
public:
    ShaderLibrary() = default;
    ~ShaderLibrary();

    ShaderLibrary(const ShaderLibrary&) = delete;
    ShaderLibrary& operator=(const ShaderLibrary&) = delete;
    ShaderLibrary(ShaderLibrary&& other) noexcept;
    ShaderLibrary& operator=(ShaderLibrary&& other) noexcept;

    bool valid() const noexcept { return impl_ != nullptr; }

    // Returns a cached ComputePipeline for the named MSL kernel function.
    const ComputePipeline& get_pipeline(std::string_view function_name);

private:
    friend class Device;
    struct Impl;
    explicit ShaderLibrary(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

// Move-only RAII wrapper around id<MTLComputeCommandEncoder>.
class ComputeEncoder {
public:
    ComputeEncoder() = default;
    ~ComputeEncoder();

    ComputeEncoder(const ComputeEncoder&) = delete;
    ComputeEncoder& operator=(const ComputeEncoder&) = delete;
    ComputeEncoder(ComputeEncoder&& other) noexcept;
    ComputeEncoder& operator=(ComputeEncoder&& other) noexcept;

    void set_pipeline(const ComputePipeline& pipeline);
    void set_buffer(uint32_t index, const Buffer& buffer, size_t offset = 0);
    void set_bytes(uint32_t index, const void* data, size_t length);

    template <typename T>
    void set_value(uint32_t index, const T& value) {
        set_bytes(index, &value, sizeof(T));
    }

    void set_threadgroup_memory(uint32_t index, size_t length);
    void memory_barrier_buffers();

    void dispatch_threads(Dim3 grid, Dim3 threadgroup);
    void dispatch_threadgroups(Dim3 threadgroups_per_grid, Dim3 threads_per_threadgroup);

    void end();

private:
    friend class CommandBuffer;
    explicit ComputeEncoder(void* retained_encoder) noexcept;

    void* handle_ = nullptr;
    bool ended_ = false;
};

// Move-only RAII wrapper around id<MTLCommandBuffer>.
class CommandBuffer {
public:
    CommandBuffer() = default;
    ~CommandBuffer();

    CommandBuffer(const CommandBuffer&) = delete;
    CommandBuffer& operator=(const CommandBuffer&) = delete;
    CommandBuffer(CommandBuffer&& other) noexcept;
    CommandBuffer& operator=(CommandBuffer&& other) noexcept;

    ComputeEncoder begin_compute();

    void blit_copy(const Buffer& src, size_t src_offset,
                   const Buffer& dst, size_t dst_offset,
                   size_t bytes);

    void commit();
    void wait_until_completed();

    // Valid after wait_until_completed(). Returns GPU execution time in milliseconds.
    double gpu_elapsed_ms() const noexcept;

private:
    friend class Device;
    explicit CommandBuffer(void* retained_cb) noexcept;
    void reset() noexcept;

    void* handle_ = nullptr;
};

// Entry point owning id<MTLDevice> and id<MTLCommandQueue>.
class Device {
public:
    static std::unique_ptr<Device> create_default();

    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    const DeviceInfo& info() const noexcept;

    // Live bytes currently allocated on this Metal device ([MTLDevice currentAllocatedSize]).
    uint64_t current_allocated_bytes() const noexcept;

    Buffer create_buffer(size_t bytes, StorageMode mode = StorageMode::Shared) const;

    // Wraps a page-aligned memory region (e.g., mmap) with zero copies.
    // Both ptr and bytes must be multiples of info().page_size.
    Buffer wrap_nocopy(void* ptr, size_t bytes, std::function<void()> on_release = {}) const;

    ShaderLibrary compile_source(std::string_view msl_source, bool fast_math = true) const;

    CommandBuffer create_command_buffer() const;

private:
    struct Impl;
    explicit Device(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

// Returns current process physical memory footprint in bytes (macOS Mach phys_footprint).
uint64_t process_footprint_bytes() noexcept;

} // namespace metal_lm::metal
