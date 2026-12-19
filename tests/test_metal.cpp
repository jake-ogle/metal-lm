#include "metal/metal_context.h"
#include "metal/shader_registry.h"
#include "metal_lm/types.h"

#include <sys/mman.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

struct GemvParams {
    uint32_t N;
    uint32_t K;
};

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

void test_device_and_buffers(metal_lm::metal::Device& dev) {
    const auto& info = dev.info();
    CHECK(!info.name.empty());
    CHECK(info.has_unified_memory);
    CHECK(info.page_size >= 4096);

    // Shared -> Private -> Shared blit roundtrip
    constexpr size_t kCount = 4096;
    constexpr size_t kBytes = kCount * sizeof(uint32_t);
    auto src = dev.create_buffer(kBytes, metal_lm::metal::StorageMode::Shared);
    auto priv = dev.create_buffer(kBytes, metal_lm::metal::StorageMode::Private);
    auto dst = dev.create_buffer(kBytes, metal_lm::metal::StorageMode::Shared);

    CHECK(src.data() != nullptr);
    CHECK(priv.data() == nullptr);
    CHECK(dst.data() != nullptr);

    auto* sp = src.data_as<uint32_t>();
    for (size_t i = 0; i < kCount; ++i) sp[i] = static_cast<uint32_t>(i * 2654435761u);

    auto cb = dev.create_command_buffer();
    cb.blit_copy(src, 0, priv, 0, kBytes);
    cb.blit_copy(priv, 0, dst, 0, kBytes);
    cb.commit();
    cb.wait_until_completed();

    auto* dp = dst.data_as<uint32_t>();
    for (size_t i = 0; i < kCount; ++i) {
        CHECK(dp[i] == sp[i]);
    }
    std::printf("[PASS] test_device_and_buffers\n");
}

void test_nocopy_mmap_buffer(metal_lm::metal::Device& dev,
                             metal_lm::metal::ShaderRegistry& shaders) {
    const size_t page = dev.info().page_size;
    const size_t bytes = page * 4;
    void* mapped = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    CHECK(mapped != MAP_FAILED);

    auto* fptr = static_cast<float*>(mapped);
    const uint32_t n = static_cast<uint32_t>(bytes / sizeof(float));
    for (uint32_t i = 0; i < n; ++i) fptr[i] = static_cast<float>(i) * 0.5f;

    bool deallocator_called = false;
    {
        auto a = dev.wrap_nocopy(mapped, bytes, [mapped, bytes, &deallocator_called]() {
            munmap(mapped, bytes);
            deallocator_called = true;
        });
        auto b = dev.create_buffer(bytes, metal_lm::metal::StorageMode::Shared);
        auto out = dev.create_buffer(bytes, metal_lm::metal::StorageMode::Shared);

        auto* bp = b.data_as<float>();
        for (uint32_t i = 0; i < n; ++i) bp[i] = 1.5f;

        const auto& pso = shaders.get_pipeline("bench.metal", "vector_add_f32");
        auto cb = dev.create_command_buffer();
        {
            auto enc = cb.begin_compute();
            enc.set_pipeline(pso);
            enc.set_buffer(0, a);
            enc.set_buffer(1, b);
            enc.set_buffer(2, out);
            enc.set_value(3, n);
            enc.dispatch_threads({n, 1, 1}, {256, 1, 1});
        }
        cb.commit();
        cb.wait_until_completed();

        auto* op = out.data_as<float>();
        for (uint32_t i = 0; i < n; ++i) {
            CHECK(std::fabs(op[i] - (static_cast<float>(i) * 0.5f + 1.5f)) < 1e-5f);
        }
    }
    CHECK(deallocator_called);
    std::printf("[PASS] test_nocopy_mmap_buffer\n");
}

void test_gemv_accuracy(metal_lm::metal::Device& dev,
                        metal_lm::metal::ShaderRegistry& shaders,
                        bool is_bf16,
                        uint32_t N,
                        uint32_t K) {
    const char* kernel = is_bf16 ? "gemv_bf16" : "gemv_f16";
    const auto& pso = shaders.get_pipeline("bench.metal", kernel);

    std::mt19937 rng(42 + N + K);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    auto W = dev.create_buffer(static_cast<size_t>(N) * K * 2);
    auto x = dev.create_buffer(static_cast<size_t>(K) * 2);
    auto y = dev.create_buffer(static_cast<size_t>(N) * 2);

    auto* wp = W.data_as<uint16_t>();
    auto* xp = x.data_as<uint16_t>();

    std::vector<float> w_ref(static_cast<size_t>(N) * K);
    std::vector<float> x_ref(K);

    for (uint32_t k = 0; k < K; ++k) {
        float v = dist(rng);
        xp[k] = is_bf16 ? metal_lm::fp32_to_bf16(v) : metal_lm::fp32_to_fp16(v);
        x_ref[k] = is_bf16 ? metal_lm::bf16_to_fp32(xp[k]) : metal_lm::fp16_to_fp32(xp[k]);
    }
    for (size_t i = 0; i < w_ref.size(); ++i) {
        float v = dist(rng);
        wp[i] = is_bf16 ? metal_lm::fp32_to_bf16(v) : metal_lm::fp32_to_fp16(v);
        w_ref[i] = is_bf16 ? metal_lm::bf16_to_fp32(wp[i]) : metal_lm::fp16_to_fp32(wp[i]);
    }

    const GemvParams params{N, K};
    constexpr uint32_t kSgsPerTg = 4;
    constexpr uint32_t kRowsPerSg = 2;
    const uint32_t num_tgs = (N + kSgsPerTg * kRowsPerSg - 1u) / (kSgsPerTg * kRowsPerSg);

    auto cb = dev.create_command_buffer();
    {
        auto enc = cb.begin_compute();
        enc.set_pipeline(pso);
        enc.set_buffer(0, W);
        enc.set_buffer(1, x);
        enc.set_buffer(2, y);
        enc.set_value(3, params);
        enc.dispatch_threadgroups({num_tgs, 1, 1}, {32, kSgsPerTg, 1});
    }
    cb.commit();
    cb.wait_until_completed();

    auto* yp = y.data_as<uint16_t>();
    float max_abs = 0.0f;
    for (uint32_t n = 0; n < N; ++n) {
        float ref = 0.0f;
        const float* row = w_ref.data() + static_cast<size_t>(n) * K;
        for (uint32_t k = 0; k < K; ++k) ref += row[k] * x_ref[k];

        // Round reference to target dtype for exact output-quantization comparison
        uint16_t ref_q = is_bf16 ? metal_lm::fp32_to_bf16(ref) : metal_lm::fp32_to_fp16(ref);
        float ref_d = is_bf16 ? metal_lm::bf16_to_fp32(ref_q) : metal_lm::fp16_to_fp32(ref_q);
        float got = is_bf16 ? metal_lm::bf16_to_fp32(yp[n]) : metal_lm::fp16_to_fp32(yp[n]);

        float err = std::fabs(got - ref_d);
        if (err > max_abs) max_abs = err;
    }

    const float tol = is_bf16 ? 2e-2f : 5e-3f;
    CHECK(max_abs <= tol);
    std::printf("[PASS] test_gemv_accuracy (%s, %ux%u, max_abs=%.6f)\n", kernel, N, K, max_abs);
}

} // namespace

int main() {
    try {
        auto dev = metal_lm::metal::Device::create_default();
        metal_lm::metal::ShaderRegistry shaders(*dev);

        test_device_and_buffers(*dev);
        test_nocopy_mmap_buffer(*dev, shaders);

        // Aligned (K % 4 == 0) and unaligned (odd N, odd K) shapes
        test_gemv_accuracy(*dev, shaders, /*is_bf16=*/false, 512, 896);
        test_gemv_accuracy(*dev, shaders, /*is_bf16=*/false, 137, 259);
        if (dev->info().supports_bfloat16) {
            test_gemv_accuracy(*dev, shaders, /*is_bf16=*/true, 512, 896);
            test_gemv_accuracy(*dev, shaders, /*is_bf16=*/true, 137, 259);
        }

        std::printf("All Phase 0 Metal tests passed!\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "TEST EXCEPTION: " << e.what() << "\n";
        return 1;
    }
}
