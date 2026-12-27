#include "metal/metal_context.h"
#include "metal/shader_registry.h"
#include "metal_lm/model.h"
#include "metal_lm/sampler.h"
#include "metal_lm/types.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct BenchGemvParams {
    uint32_t N;
    uint32_t K;
};

double median_ms(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void bench_memcpy(metal_lm::metal::Device& dev,
                  metal_lm::metal::ShaderRegistry& shaders,
                  size_t bytes,
                  metal_lm::metal::StorageMode mode,
                  const char* label) {
    using namespace metal_lm::metal;
    const auto& pso = shaders.get_pipeline("bench.metal", "memcpy_uint4");

    auto src = dev.create_buffer(bytes, mode);
    auto dst = dev.create_buffer(bytes, mode);

    if (mode == StorageMode::Shared) {
        std::memset(src.data(), 0x5A, bytes);
        std::memset(dst.data(), 0x00, bytes);
    }

    const uint32_t num_vec4 = static_cast<uint32_t>(bytes / 16);
    const uint32_t num_threads = (num_vec4 + 3u) / 4u;
    const uint32_t tg_size = 256u;

    auto run_once = [&]() {
        auto cb = dev.create_command_buffer();
        {
            auto enc = cb.begin_compute();
            enc.set_pipeline(pso);
            enc.set_buffer(0, src);
            enc.set_buffer(1, dst);
            enc.set_value(2, num_vec4);
            enc.dispatch_threads({num_threads, 1, 1}, {tg_size, 1, 1});
        }
        cb.commit();
        cb.wait_until_completed();
        return cb.gpu_elapsed_ms();
    };

    for (int i = 0; i < 5; ++i) run_once();

    constexpr int kIters = 30;
    std::vector<double> times;
    times.reserve(kIters);
    for (int i = 0; i < kIters; ++i) times.push_back(run_once());

    const double ms = median_ms(times);
    const double gb_per_s = (2.0 * static_cast<double>(bytes) / 1e9) / (ms / 1e3);
    std::printf("  %-28s  %6.1f MB   %7.3f ms   %7.2f GB/s\n",
                label, static_cast<double>(bytes) / (1024.0 * 1024.0), ms, gb_per_s);
}

void bench_gemv(metal_lm::metal::Device& dev,
                metal_lm::metal::ShaderRegistry& shaders,
                const char* kernel_name,
                uint32_t N,
                uint32_t K,
                metal_lm::metal::StorageMode mode) {
    using namespace metal_lm::metal;
    const auto& pso = shaders.get_pipeline("bench.metal", kernel_name);

    const size_t w_bytes = static_cast<size_t>(N) * K * 2;
    const size_t x_bytes = static_cast<size_t>(K) * 2;
    const size_t y_bytes = static_cast<size_t>(N) * 2;

    auto W = dev.create_buffer(w_bytes, mode);
    auto x = dev.create_buffer(x_bytes, mode);
    auto y = dev.create_buffer(y_bytes, mode);

    if (mode == StorageMode::Shared) {
        std::memset(W.data(), 0x3C, w_bytes);
        std::memset(x.data(), 0x3C, x_bytes);
    }

    const BenchGemvParams params{N, K};
    constexpr uint32_t kSgsPerTg = 4;
    constexpr uint32_t kRowsPerSg = 2;
    const uint32_t rows_per_tg = kSgsPerTg * kRowsPerSg;
    const uint32_t num_tgs = (N + rows_per_tg - 1u) / rows_per_tg;

    auto run_once = [&]() {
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
        return cb.gpu_elapsed_ms();
    };

    for (int i = 0; i < 5; ++i) run_once();

    constexpr int kIters = 50;
    std::vector<double> times;
    times.reserve(kIters);
    for (int i = 0; i < kIters; ++i) times.push_back(run_once());

    const double ms = median_ms(times);
    const double total_bytes = static_cast<double>(w_bytes + x_bytes + y_bytes);
    const double gb_per_s = (total_bytes / 1e9) / (ms / 1e3);
    const double gflops = (2.0 * static_cast<double>(N) * K / 1e9) / (ms / 1e3);
    std::printf("  %-10s [%5u x %5u] %-7s  %6.1f MB   %7.3f ms   %7.2f GB/s   %6.1f GFLOP/s\n",
                kernel_name, N, K,
                (mode == StorageMode::Shared ? "Shared" : "Private"),
                static_cast<double>(w_bytes) / (1024.0 * 1024.0),
                ms, gb_per_s, gflops);
}

void print_profile(const char* title, const metal_lm::ProfileBreakdown& pb) {
    const double tot = pb.total_gpu_ms > 0.0 ? pb.total_gpu_ms : 1.0;
    auto row = [&](const char* name, double ms) {
        std::printf("    %-18s %7.3f ms  (%5.1f%%)\n", name, ms, 100.0 * ms / tot);
    };
    std::printf("\n  [Profile: %s] (sum=%.2f ms)\n", title, pb.total_gpu_ms);
    row("embedding", pb.embedding_ms);
    row("rmsnorm", pb.rmsnorm_ms);
    row("qkv_proj", pb.qkv_proj_ms);
    row("rope + kv_append", pb.rope_kv_ms);
    row("attention", pb.attention_ms);
    row("o_proj", pb.o_proj_ms);
    row("residual_add", pb.residual_add_ms);
    row("mlp_gate_up", pb.mlp_gate_up_ms);
    row("swiglu", pb.swiglu_ms);
    row("mlp_down", pb.mlp_down_ms);
    row("lm_head", pb.lm_head_ms);
}

void bench_e2e_model(metal_lm::metal::Device& dev,
                     metal_lm::metal::ShaderRegistry& shaders,
                     const std::filesystem::path& model_dir,
                     uint32_t tg_len,
                     bool do_profile) {
    std::printf("\n[3] End-to-End Transformer Benchmark (%s)\n", model_dir.c_str());

    const auto load_t0 = std::chrono::steady_clock::now();
    auto model = metal_lm::TransformerModel::load(dev, shaders, model_dir);
    auto kv = model->create_kv_cache(2048);
    const auto load_t1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(load_t1 - load_t0).count();

    const auto& cfg = model->config();
    std::string dt_label = cfg.quantization.enabled()
                               ? ("Q" + std::to_string(cfg.quantization.bits) + "_G" +
                                  std::to_string(cfg.quantization.group_size) + " (" +
                                  std::string(metal_lm::dtype_name(cfg.dtype)) + ")")
                               : std::string(metal_lm::dtype_name(cfg.dtype));
    std::printf("  Model: %s | %uL H=%u I=%u KV=%u/%u D=%u %s | weights=%.1f MB | load=%.1f ms\n",
                cfg.model_type.c_str(),
                cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size,
                cfg.num_key_value_heads, cfg.num_attention_heads, cfg.head_dim,
                dt_label.c_str(),
                static_cast<double>(model->weight_bytes()) / (1024.0 * 1024.0),
                load_ms);

    // Warmup both prefill (GEMM) and decode (GEMV) paths
    {
        std::vector<uint32_t> warm(16, 100u);
        kv.reset();
        model->forward(warm, kv);
        model->forward_token(101u, kv);
    }

    // Prefill benchmarks across prompt sizes
    const uint32_t pp_sizes[] = {32u, 128u, 512u};
    for (uint32_t pp : pp_sizes) {
        std::vector<uint32_t> prompt(pp);
        for (uint32_t i = 0; i < pp; ++i) prompt[i] = 100u + (i % 1000u);

        constexpr int kRuns = 3;
        std::vector<double> wall_runs, gpu_runs;
        for (int r = 0; r < kRuns; ++r) {
            kv.reset();
            auto st = model->forward(prompt, kv);
            wall_runs.push_back(st.wall_ms);
            gpu_runs.push_back(st.gpu_ms);
        }
        const double w_ms = median_ms(wall_runs);
        const double g_ms = median_ms(gpu_runs);
        const double tps = (w_ms > 0.0) ? (static_cast<double>(pp) / (w_ms / 1e3)) : 0.0;
        std::printf("  pp%-4u   wall=%7.2f ms   gpu=%7.2f ms   %8.1f tok/s\n",
                    pp, w_ms, g_ms, tps);
    }

    // Token generation benchmark (decode)
    if (tg_len > 0u) {
        kv.reset();
        std::vector<uint32_t> seed_prompt = {151644u, 8948u, 198u, 2610u, 525u, 264u, 10950u};
        model->forward(seed_prompt, kv);

        metal_lm::Sampler sampler;
        uint32_t tok = sampler.sample(model->logits());

        double total_wall = 0.0;
        std::vector<double> per_tok_gpu;
        per_tok_gpu.reserve(tg_len);

        for (uint32_t i = 0; i < tg_len; ++i) {
            auto st = model->forward_token(tok, kv);
            total_wall += st.wall_ms;
            per_tok_gpu.push_back(st.gpu_ms);
            tok = sampler.sample(model->logits());
        }

        const double wall_tps =
            (total_wall > 0.0) ? (static_cast<double>(tg_len) / (total_wall / 1e3)) : 0.0;
        std::vector<double> sorted_gpu = per_tok_gpu;
        std::sort(sorted_gpu.begin(), sorted_gpu.end());
        const double gpu_min = sorted_gpu.front();
        const double gpu_p50 = sorted_gpu[sorted_gpu.size() / 2];
        const double gpu_p90 = sorted_gpu[(sorted_gpu.size() * 9) / 10];
        const double eff_gbps =
            (gpu_p50 > 0.0) ? ((static_cast<double>(model->weight_bytes()) / 1e9) / (gpu_p50 / 1e3)) : 0.0;
        std::printf("  tg%-4u   wall=%7.2f ms   gpu(min/p50/p90)=%.2f/%.2f/%.2f ms   %6.1f tok/s   eff BW=%5.1f GB/s\n",
                    tg_len, total_wall, gpu_min, gpu_p50, gpu_p90, wall_tps, eff_gbps);
        if (do_profile && per_tok_gpu.size() >= 16) {
            std::printf("    first 8 tok gpu_ms: ");
            for (int i = 0; i < 8; ++i) std::printf("%.2f ", per_tok_gpu[i]);
            std::printf("\n    last  8 tok gpu_ms: ");
            for (size_t i = per_tok_gpu.size() - 8; i < per_tok_gpu.size(); ++i)
                std::printf("%.2f ", per_tok_gpu[i]);
            std::printf("\n");
        }
    }

    if (do_profile) {
        std::vector<uint32_t> p128(128, 100u);
        kv.reset();
        auto pb_pp = model->profile_forward(p128, kv);
        print_profile("Prefill pp128", pb_pp);

        uint32_t t1 = 101u;
        auto pb_dec = model->profile_forward(std::span<const uint32_t>(&t1, 1), kv);
        print_profile("Decode tg1 @ ctx=128", pb_dec);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string model_dir;
        bool run_micro = true;
        bool do_profile = false;
        uint32_t tg_len = 128;

        for (int i = 1; i < argc; ++i) {
            std::string_view arg(argv[i]);
            if ((arg == "--model" || arg == "-m") && i + 1 < argc) {
                model_dir = argv[++i];
            } else if (arg == "--e2e-only") {
                run_micro = false;
            } else if (arg == "--profile") {
                do_profile = true;
            } else if (arg == "--tg") {
                if (i + 1 >= argc) throw std::invalid_argument("Missing value for --tg");
                const char* s = argv[++i];
                if (!*s || s[0] == '-' || s[0] == '+') {
                    throw std::invalid_argument(std::string("Invalid value for --tg: ") + s);
                }
                errno = 0;
                char* end = nullptr;
                unsigned long long v = std::strtoull(s, &end, 10);
                if (errno != 0 || end == s || *end != '\0' || v > std::numeric_limits<uint32_t>::max()) {
                    throw std::invalid_argument(std::string("Invalid value for --tg: ") + s);
                }
                tg_len = static_cast<uint32_t>(v);
            }
        }

        auto dev = metal_lm::metal::Device::create_default();
        const auto& info = dev->info();

        std::printf("metal-lm-bench — Apple Silicon Metal Benchmarks\n");
        std::printf("=============================================\n");
        std::printf("Device            : %s\n", info.name.c_str());
        std::printf("Unified Memory    : %s\n", info.has_unified_memory ? "yes" : "no");
        std::printf("Max Working Set   : %.2f GB\n",
                    static_cast<double>(info.recommended_max_working_set_bytes) /
                        (1024.0 * 1024.0 * 1024.0));
        std::printf("BFloat16 / Apple9 : %s / %s\n",
                    info.supports_bfloat16 ? "yes" : "no",
                    info.supports_apple9 ? "yes" : "no");

        metal_lm::metal::ShaderRegistry shaders(*dev);

        if (run_micro) {
            std::printf("\n[1] Streaming Memory Bandwidth (memcpy_uint4)\n");
            bench_memcpy(*dev, shaders, 128ull * 1024 * 1024, metal_lm::metal::StorageMode::Shared,
                         "memcpy_uint4 (Shared)");
            bench_memcpy(*dev, shaders, 128ull * 1024 * 1024, metal_lm::metal::StorageMode::Private,
                         "memcpy_uint4 (Private)");

            std::printf("\n[2] Decode GEMV Bandwidth (y = W * x)\n");
            const std::pair<uint32_t, uint32_t> shapes[] = {
                {4864, 896},
                {896, 4864},
                {4096, 4096},
                {14336, 4096},
                {4096, 14336},
            };
            for (auto [N, K] : shapes) {
                bench_gemv(*dev, shaders, "gemv_f16", N, K, metal_lm::metal::StorageMode::Shared);
            }
            std::printf("\n");
            if (info.supports_bfloat16) {
                for (auto [N, K] : shapes) {
                    bench_gemv(*dev, shaders, "gemv_bf16", N, K, metal_lm::metal::StorageMode::Shared);
                }
            }
        }

        if (model_dir.empty() && std::filesystem::exists("models/Qwen2.5-0.5B-Instruct/config.json")) {
            model_dir = "models/Qwen2.5-0.5B-Instruct";
        }
        if (!model_dir.empty()) {
            bench_e2e_model(*dev, shaders, model_dir, tg_len, do_profile);
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
