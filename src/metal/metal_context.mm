#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal/metal_context.h"

#include <mach/mach.h>
#include <unistd.h>

#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace metal_lm::metal {

namespace {

std::string ns_error_message(NSError* err) {
    if (!err) return "unknown Metal error";
    NSString* desc = [err localizedDescription];
    return desc ? std::string([desc UTF8String]) : "unknown Metal error";
}

} // namespace

// ============================================================================
// Buffer
// ============================================================================

Buffer::Buffer(void* retained_mtl_buffer, size_t size, StorageMode mode) noexcept
    : handle_(retained_mtl_buffer), size_(size), mode_(mode) {}

Buffer::~Buffer() {
    reset();
}

Buffer::Buffer(Buffer&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      mode_(other.mode_) {}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        reset();
        handle_ = std::exchange(other.handle_, nullptr);
        size_ = std::exchange(other.size_, 0);
        mode_ = other.mode_;
    }
    return *this;
}

void Buffer::reset() noexcept {
    if (handle_) {
        CFBridgingRelease(handle_);
        handle_ = nullptr;
        size_ = 0;
    }
}

void* Buffer::data() const noexcept {
    if (!handle_ || mode_ != StorageMode::Shared) return nullptr;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)handle_;
    return [buf contents];
}

// ============================================================================
// ComputePipeline
// ============================================================================

ComputePipeline::ComputePipeline(void* retained_pso) noexcept : handle_(retained_pso) {}

ComputePipeline::~ComputePipeline() {
    reset();
}

ComputePipeline::ComputePipeline(ComputePipeline&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)) {}

ComputePipeline& ComputePipeline::operator=(ComputePipeline&& other) noexcept {
    if (this != &other) {
        reset();
        handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
}

void ComputePipeline::reset() noexcept {
    if (handle_) {
        CFBridgingRelease(handle_);
        handle_ = nullptr;
    }
}

uint32_t ComputePipeline::max_total_threads_per_threadgroup() const noexcept {
    if (!handle_) return 0;
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)handle_;
    return static_cast<uint32_t>([pso maxTotalThreadsPerThreadgroup]);
}

uint32_t ComputePipeline::thread_execution_width() const noexcept {
    if (!handle_) return 0;
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)handle_;
    return static_cast<uint32_t>([pso threadExecutionWidth]);
}

// ============================================================================
// ShaderLibrary
// ============================================================================

struct ShaderLibrary::Impl {
    id<MTLDevice> device = nil;
    id<MTLLibrary> library = nil;
    std::mutex mu;
    std::unordered_map<std::string, std::unique_ptr<ComputePipeline>> pipelines;
};

ShaderLibrary::ShaderLibrary(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
ShaderLibrary::~ShaderLibrary() = default;
ShaderLibrary::ShaderLibrary(ShaderLibrary&&) noexcept = default;
ShaderLibrary& ShaderLibrary::operator=(ShaderLibrary&&) noexcept = default;

const ComputePipeline& ShaderLibrary::get_pipeline(std::string_view function_name) {
    if (!impl_ || !impl_->library) {
        throw std::runtime_error("ShaderLibrary is not initialized");
    }

    std::lock_guard<std::mutex> lock(impl_->mu);
    std::string key(function_name);
    if (auto it = impl_->pipelines.find(key); it != impl_->pipelines.end()) {
        return *(it->second);
    }

    @autoreleasepool {
        NSString* name = [[NSString alloc] initWithBytes:function_name.data()
                                                  length:function_name.size()
                                                encoding:NSUTF8StringEncoding];
        if (!name) {
            throw std::runtime_error("Invalid UTF-8 Metal kernel function name: " + key);
        }
        id<MTLFunction> fn = [impl_->library newFunctionWithName:name];
        if (!fn) {
            throw std::runtime_error("Metal kernel function not found: " + key);
        }

        NSError* err = nil;
        id<MTLComputePipelineState> pso =
            [impl_->device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            throw std::runtime_error("Failed to create pipeline for '" + key + "': " +
                                     ns_error_message(err));
        }

        auto wrapped = std::unique_ptr<ComputePipeline>(
            new ComputePipeline((void*)CFBridgingRetain(pso)));
        auto& ref = *wrapped;
        impl_->pipelines.emplace(std::move(key), std::move(wrapped));
        return ref;
    }
}

// ============================================================================
// ComputeEncoder
// ============================================================================

ComputeEncoder::ComputeEncoder(void* retained_encoder) noexcept
    : handle_(retained_encoder), ended_(false) {}

ComputeEncoder::~ComputeEncoder() {
    end();
    if (handle_) {
        CFBridgingRelease(handle_);
        handle_ = nullptr;
    }
}

ComputeEncoder::ComputeEncoder(ComputeEncoder&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)),
      ended_(std::exchange(other.ended_, true)) {}

ComputeEncoder& ComputeEncoder::operator=(ComputeEncoder&& other) noexcept {
    if (this != &other) {
        end();
        if (handle_) CFBridgingRelease(handle_);
        handle_ = std::exchange(other.handle_, nullptr);
        ended_ = std::exchange(other.ended_, true);
    }
    return *this;
}

void ComputeEncoder::set_pipeline(const ComputePipeline& pipeline) {
    if (!handle_ || ended_) {
        throw std::logic_error("ComputeEncoder is not active");
    }
    if (!pipeline.valid()) {
        throw std::invalid_argument("ComputePipeline is not initialized");
    }
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)handle_;
    id<MTLComputePipelineState> pso =
        (__bridge id<MTLComputePipelineState>)pipeline.native_handle();
    [enc setComputePipelineState:pso];
}

void ComputeEncoder::set_buffer(uint32_t index, const Buffer& buffer, size_t offset) {
    if (!handle_ || ended_) {
        throw std::logic_error("ComputeEncoder is not active");
    }
    if (!buffer.valid()) {
        throw std::invalid_argument("Buffer is not initialized");
    }
    if (offset > buffer.size()) {
        throw std::out_of_range("Buffer offset exceeds buffer size");
    }
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)handle_;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer.native_handle();
    [enc setBuffer:buf offset:static_cast<NSUInteger>(offset) atIndex:index];
}

void ComputeEncoder::set_bytes(uint32_t index, const void* data, size_t length) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)handle_;
    [enc setBytes:data length:static_cast<NSUInteger>(length) atIndex:index];
}

void ComputeEncoder::set_threadgroup_memory(uint32_t index, size_t length) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)handle_;
    [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(length) atIndex:index];
}

void ComputeEncoder::memory_barrier_buffers() {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)handle_;
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void ComputeEncoder::dispatch_threads(Dim3 grid, Dim3 threadgroup) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)handle_;
    MTLSize g = MTLSizeMake(grid.x, grid.y, grid.z);
    MTLSize tg = MTLSizeMake(threadgroup.x, threadgroup.y, threadgroup.z);
    [enc dispatchThreads:g threadsPerThreadgroup:tg];
}

void ComputeEncoder::dispatch_threadgroups(Dim3 threadgroups_per_grid,
                                           Dim3 threads_per_threadgroup) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)handle_;
    MTLSize g = MTLSizeMake(threadgroups_per_grid.x,
                            threadgroups_per_grid.y,
                            threadgroups_per_grid.z);
    MTLSize tg = MTLSizeMake(threads_per_threadgroup.x,
                             threads_per_threadgroup.y,
                             threads_per_threadgroup.z);
    [enc dispatchThreadgroups:g threadsPerThreadgroup:tg];
}

void ComputeEncoder::end() {
    if (handle_ && !ended_) {
        id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)handle_;
        [enc endEncoding];
        ended_ = true;
    }
}

// ============================================================================
// CommandBuffer
// ============================================================================

CommandBuffer::CommandBuffer(void* retained_cb) noexcept : handle_(retained_cb) {}

CommandBuffer::~CommandBuffer() {
    reset();
}

CommandBuffer::CommandBuffer(CommandBuffer&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)) {}

CommandBuffer& CommandBuffer::operator=(CommandBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
}

void CommandBuffer::reset() noexcept {
    if (handle_) {
        CFBridgingRelease(handle_);
        handle_ = nullptr;
    }
}

ComputeEncoder CommandBuffer::begin_compute() {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)handle_;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) {
            throw std::runtime_error("Failed to create MTLComputeCommandEncoder");
        }
        return ComputeEncoder((void*)CFBridgingRetain(enc));
    }
}

void CommandBuffer::blit_copy(const Buffer& src, size_t src_offset,
                              const Buffer& dst, size_t dst_offset,
                              size_t bytes) {
    if (bytes == 0) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)handle_;
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) {
            throw std::runtime_error("Failed to create MTLBlitCommandEncoder");
        }
        id<MTLBuffer> src_buf = (__bridge id<MTLBuffer>)src.native_handle();
        id<MTLBuffer> dst_buf = (__bridge id<MTLBuffer>)dst.native_handle();
        [blit copyFromBuffer:src_buf
                sourceOffset:static_cast<NSUInteger>(src_offset)
                    toBuffer:dst_buf
           destinationOffset:static_cast<NSUInteger>(dst_offset)
                        size:static_cast<NSUInteger>(bytes)];
        [blit endEncoding];
    }
}

void CommandBuffer::commit() {
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)handle_;
    [cb commit];
}

void CommandBuffer::wait_until_completed() {
    if (!handle_) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)handle_;
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) {
            throw std::runtime_error("Metal command buffer execution failed: " +
                                     ns_error_message([cb error]));
        }
    }
}

double CommandBuffer::gpu_elapsed_ms() const noexcept {
    if (!handle_) return 0.0;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)handle_;
    CFTimeInterval start = [cb GPUStartTime];
    CFTimeInterval end = [cb GPUEndTime];
    if (end <= start) return 0.0;
    return (end - start) * 1000.0;
}

// ============================================================================
// Device
// ============================================================================

struct Device::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    DeviceInfo info;
};

Device::Device(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Device::~Device() = default;

std::unique_ptr<Device> Device::create_default() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            throw std::runtime_error("No Metal-capable GPU device found");
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            throw std::runtime_error("Failed to create Metal command queue");
        }

        auto impl = std::make_unique<Impl>();
        impl->device = dev;
        impl->queue = queue;

        const char* dev_name_utf8 = [[dev name] UTF8String];
        impl->info.name = dev_name_utf8 ? std::string(dev_name_utf8) : "Apple GPU";
        impl->info.recommended_max_working_set_bytes =
            static_cast<uint64_t>([dev recommendedMaxWorkingSetSize]);
        impl->info.max_threadgroup_memory_bytes =
            static_cast<uint64_t>([dev maxThreadgroupMemoryLength]);
        impl->info.max_buffer_length = static_cast<uint64_t>([dev maxBufferLength]);
        impl->info.page_size = static_cast<size_t>(getpagesize());
        impl->info.has_unified_memory = [dev hasUnifiedMemory] == YES;
        impl->info.supports_bfloat16 = [dev supportsFamily:MTLGPUFamilyApple7] == YES;
        impl->info.supports_apple9 = [dev supportsFamily:MTLGPUFamilyApple9] == YES;

        return std::unique_ptr<Device>(new Device(std::move(impl)));
    }
}

const DeviceInfo& Device::info() const noexcept {
    return impl_->info;
}

uint64_t Device::current_allocated_bytes() const noexcept {
    if (!impl_ || !impl_->device) return 0;
    return static_cast<uint64_t>([impl_->device currentAllocatedSize]);
}

Buffer Device::create_buffer(size_t bytes, StorageMode mode) const {
    if (bytes == 0) {
        throw std::invalid_argument("Buffer size must be > 0");
    }
    if (impl_->info.max_buffer_length > 0 && bytes > impl_->info.max_buffer_length) {
        throw std::runtime_error("Requested Metal buffer size (" + std::to_string(bytes) +
                                 ") exceeds device max_buffer_length (" +
                                 std::to_string(impl_->info.max_buffer_length) + ")");
    }
    @autoreleasepool {
        MTLResourceOptions opts = (mode == StorageMode::Shared)
                                      ? MTLResourceStorageModeShared
                                      : MTLResourceStorageModePrivate;
        id<MTLBuffer> buf = [impl_->device newBufferWithLength:static_cast<NSUInteger>(bytes)
                                                       options:opts];
        if (!buf) {
            throw std::runtime_error("Failed to allocate Metal buffer of size " +
                                     std::to_string(bytes));
        }
        return Buffer((void*)CFBridgingRetain(buf), bytes, mode);
    }
}

Buffer Device::wrap_nocopy(void* ptr, size_t bytes, std::function<void()> on_release) const {
    const size_t page = impl_->info.page_size;
    if (!ptr || bytes == 0) {
        throw std::invalid_argument("wrap_nocopy requires non-null ptr and bytes > 0");
    }
    if ((reinterpret_cast<uintptr_t>(ptr) % page) != 0 || (bytes % page) != 0) {
        throw std::invalid_argument(
            "wrap_nocopy requires page-aligned pointer and size (page_size=" +
            std::to_string(page) + ")");
    }

    @autoreleasepool {
        void (^dealloc_block)(void*, NSUInteger) = nil;
        if (on_release) {
            auto cb = std::make_shared<std::function<void()>>(std::move(on_release));
            dealloc_block = ^(void*, NSUInteger) {
                (*cb)();
            };
        }

        id<MTLBuffer> buf =
            [impl_->device newBufferWithBytesNoCopy:ptr
                                             length:static_cast<NSUInteger>(bytes)
                                            options:MTLResourceStorageModeShared
                                        deallocator:dealloc_block];
        if (!buf) {
            throw std::runtime_error("newBufferWithBytesNoCopy failed for size " +
                                     std::to_string(bytes));
        }
        return Buffer((void*)CFBridgingRetain(buf), bytes, StorageMode::Shared);
    }
}

ShaderLibrary Device::compile_source(std::string_view msl_source, bool fast_math) const {
    @autoreleasepool {
        NSString* src = [[NSString alloc] initWithBytes:msl_source.data()
                                                 length:msl_source.size()
                                               encoding:NSUTF8StringEncoding];
        if (!src) {
            throw std::runtime_error("MSL shader source is not valid UTF-8");
        }
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_2;
            opts.mathMode = fast_math ? MTLMathModeFast : MTLMathModeSafe;
        } else {
            opts.languageVersion = MTLLanguageVersion3_1;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = fast_math ? YES : NO;
#pragma clang diagnostic pop
        }

        NSError* err = nil;
        id<MTLLibrary> lib = [impl_->device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            throw std::runtime_error("MSL shader compilation failed:\n" + ns_error_message(err));
        }

        auto lib_impl = std::make_unique<ShaderLibrary::Impl>();
        lib_impl->device = impl_->device;
        lib_impl->library = lib;
        return ShaderLibrary(std::move(lib_impl));
    }
}

CommandBuffer Device::create_command_buffer() const {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        if (!cb) {
            throw std::runtime_error("Failed to create MTLCommandBuffer");
        }
        return CommandBuffer((void*)CFBridgingRetain(cb));
    }
}

uint64_t process_footprint_bytes() noexcept {
    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info), &count) ==
        KERN_SUCCESS) {
        return static_cast<uint64_t>(vm_info.phys_footprint);
    }
    return 0;
}

} // namespace metal_lm::metal
