#include "metal/metal_context.h"
#include "metal/shader_registry.h"
#include "metal_lm/config.h"
#include "metal_lm/safetensors.h"
#include "metal_lm/tokenizer.h"
#include "metal_lm/types.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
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

// Tests loading an odd-sized (non-page-aligned) safetensors file via mmap zero-copy
// and reading it directly from a Metal compute kernel.
void test_synthetic_odd_sized_safetensors(metal_lm::metal::Device& dev,
                                          metal_lm::metal::ShaderRegistry& shaders) {
    const std::filesystem::path tmp_path = "/tmp/metal_lm_test_odd.safetensors";

    // Create a tiny 4-element F32 tensor: [1.5, -2.25, 3.75, 4.0]
    const std::string header =
        R"({"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
    const uint64_t header_len = header.size();
    const float data[4] = {1.5f, -2.25f, 3.75f, 4.0f};

    {
        std::ofstream out(tmp_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
        out.write(header.data(), static_cast<std::streamsize>(header.size()));
        out.write(reinterpret_cast<const char*>(data), sizeof(data));
    }

    auto sf = metal_lm::SafetensorsModel::load_single_file(dev, tmp_path);
    CHECK(sf.num_tensors() == 1);
    CHECK(sf.has("w"));
    const auto& tv = sf.get("w");
    CHECK(tv.dtype == metal_lm::DType::F32);
    CHECK(tv.numel() == 4);
    CHECK(tv.byte_size == 16);

    // Run vector_add_f32 directly on the zero-copy mmap'd safetensors buffer at tv.byte_offset!
    auto ones = dev.create_buffer(16);
    auto out = dev.create_buffer(16);
    auto* op = ones.data_as<float>();
    for (int i = 0; i < 4; ++i) op[i] = 10.0f;

    const auto& pso = shaders.get_pipeline("bench.metal", "vector_add_f32");
    const uint32_t n = 4;
    auto cb = dev.create_command_buffer();
    {
        auto enc = cb.begin_compute();
        enc.set_pipeline(pso);
        enc.set_buffer(0, *tv.buffer, tv.byte_offset);
        enc.set_buffer(1, ones);
        enc.set_buffer(2, out);
        enc.set_value(3, n);
        enc.dispatch_threads({n, 1, 1}, {4, 1, 1});
    }
    cb.commit();
    cb.wait_until_completed();

    const float* res = out.data_as<float>();
    for (int i = 0; i < 4; ++i) {
        CHECK(std::fabs(res[i] - (data[i] + 10.0f)) < 1e-6f);
    }

    std::filesystem::remove(tmp_path);
    std::printf("[PASS] test_synthetic_odd_sized_safetensors\n");
}

void test_qwen25_model_loading(metal_lm::metal::Device& dev,
                               metal_lm::metal::ShaderRegistry& shaders,
                               const std::filesystem::path& model_dir) {
    if (!std::filesystem::exists(model_dir / "config.json")) {
        std::printf("[SKIP] test_qwen25_model_loading (model dir not found: %s)\n",
                    model_dir.c_str());
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    auto cfg = metal_lm::ModelConfig::load_from_dir(model_dir);
    auto sf = metal_lm::SafetensorsModel::load_from_dir(dev, model_dir);
    auto t1 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CHECK(cfg.model_type == "qwen2");
    CHECK(cfg.hidden_size == 896);
    CHECK(cfg.intermediate_size == 4864);
    CHECK(cfg.num_hidden_layers == 24);
    CHECK(cfg.num_attention_heads == 14);
    CHECK(cfg.num_key_value_heads == 2);
    CHECK(cfg.head_dim == 64);
    CHECK(cfg.tie_word_embeddings == true);
    CHECK(cfg.dtype == metal_lm::DType::BF16);

    CHECK(sf.num_shards() == 1);
    CHECK(sf.num_tensors() >= 290);
    CHECK(sf.has("model.embed_tokens.weight"));
    CHECK(sf.has("model.layers.0.self_attn.q_proj.weight"));
    CHECK(sf.has("model.layers.0.self_attn.q_proj.bias"));
    CHECK(sf.has("model.norm.weight"));

    // Run gemv_bf16 directly against zero-copy mmap'd q_proj.weight on GPU!
    const auto& q_w = sf.get("model.layers.0.self_attn.q_proj.weight");
    CHECK(q_w.dtype == metal_lm::DType::BF16);
    CHECK(q_w.ndim() == 2 && q_w.dim(0) == 896 && q_w.dim(1) == 896);

    const uint32_t N = 896, K = 896;
    auto x = dev.create_buffer(K * 2);
    auto y = dev.create_buffer(N * 2);
    auto* xp = x.data_as<uint16_t>();
    for (uint32_t k = 0; k < K; ++k) {
        xp[k] = metal_lm::fp32_to_bf16((k % 7 == 0) ? 0.25f : -0.125f);
    }

    const auto& pso = shaders.get_pipeline("bench.metal", "gemv_bf16");
    const GemvParams params{N, K};
    constexpr uint32_t kSgs = 4;
    const uint32_t num_tgs = (N + kSgs * 2 - 1) / (kSgs * 2);

    auto cb = dev.create_command_buffer();
    {
        auto enc = cb.begin_compute();
        enc.set_pipeline(pso);
        enc.set_buffer(0, *q_w.buffer, q_w.byte_offset);
        enc.set_buffer(1, x);
        enc.set_buffer(2, y);
        enc.set_value(3, params);
        enc.dispatch_threadgroups({num_tgs, 1, 1}, {32, kSgs, 1});
    }
    cb.commit();
    cb.wait_until_completed();

    // Verify against CPU dot product on the first 16 rows
    const uint16_t* wp = q_w.host_data<uint16_t>();
    const uint16_t* yp = y.data_as<uint16_t>();
    float max_err = 0.0f;
    for (uint32_t n = 0; n < 16; ++n) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            acc += metal_lm::bf16_to_fp32(wp[n * K + k]) * metal_lm::bf16_to_fp32(xp[k]);
        }
        float ref = metal_lm::bf16_to_fp32(metal_lm::fp32_to_bf16(acc));
        float got = metal_lm::bf16_to_fp32(yp[n]);
        max_err = std::max(max_err, std::fabs(got - ref));
    }
    CHECK(max_err <= 2e-2f);

    std::printf("[PASS] test_qwen25_model_loading (%.2f ms zero-copy load, %zu tensors, %.1f MB, max_err=%.6f)\n",
                load_ms, sf.num_tensors(),
                static_cast<double>(sf.total_mapped_bytes()) / (1024.0 * 1024.0),
                max_err);
}

void test_qwen25_tokenizer(const std::filesystem::path& model_dir) {
    if (!std::filesystem::exists(model_dir / "tokenizer.json")) {
        std::printf("[SKIP] test_qwen25_tokenizer\n");
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    auto tok = metal_lm::Tokenizer::load_from_dir(model_dir);
    auto t1 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CHECK(tok.vocab_size() >= 151643);
    CHECK(tok.token_to_id("<|im_start|>") == 151644);
    CHECK(tok.token_to_id("<|im_end|>") == 151645);
    CHECK(tok.is_special_token(151644));

    // Roundtrip tests including ChatML, emojis, CJK, whitespace, contractions
    const std::vector<std::string> samples = {
        "Hello, world!",
        "I don't think we've seen 1234567890 before.",
        "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi 🚀你好!<|im_end|>",
        "    indented\n\n\tcode(x, y) -> z;  ",
        "🚀🔥🧠✨",
    };

    for (const auto& s : samples) {
        auto ids = tok.encode(s, /*parse_special=*/true);
        auto dec = tok.decode(ids, /*skip_special_tokens=*/false);
        CHECK(dec == s);

        // Verify StreamDecoder emits identical UTF-8 without splitting multi-byte chars
        metal_lm::Tokenizer::StreamDecoder sd(tok, /*skip_special=*/false);
        std::string streamed;
        for (uint32_t id : ids) streamed += sd.push(id);
        streamed += sd.flush();
        CHECK(streamed == s);
    }

    std::printf("[PASS] test_qwen25_tokenizer (%.2f ms load, %zu vocab, roundtrip + streaming OK)\n",
                load_ms, tok.vocab_size());
}

// Helper mode for Python parity verification:
//   metal_lm_phase1_tests --encode <model_dir>        (reads NUL-delimited texts on stdin, prints space-separated IDs per line)
//   metal_lm_phase1_tests --tensor-stats <model_dir> <tensor_name>
int run_encode_cli(const std::filesystem::path& model_dir) {
    auto tok = metal_lm::Tokenizer::load_from_dir(model_dir);
    std::string input((std::istreambuf_iterator<char>(std::cin)),
                      std::istreambuf_iterator<char>());
    size_t pos = 0;
    while (pos <= input.size()) {
        size_t nul = input.find('\0', pos);
        if (nul == std::string::npos) break;
        std::string_view text(input.data() + pos, nul - pos);
        auto ids = tok.encode(text, /*parse_special=*/true);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i > 0) std::putchar(' ');
            std::printf("%u", ids[i]);
        }
        std::putchar('\n');
        pos = nul + 1;
    }
    return 0;
}

int run_tensor_checksum_cli(const std::filesystem::path& model_dir, const std::string& name) {
    auto dev = metal_lm::metal::Device::create_default();
    auto sf = metal_lm::SafetensorsModel::load_from_dir(*dev, model_dir);
    const auto& tv = sf.get(name);
    // FNV-1a 64-bit hash of raw tensor bytes via zero-copy MTLBuffer shared pointer
    const uint8_t* p = tv.host_bytes();
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < tv.byte_size; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    std::printf("%s %zu %016llx\n",
                std::string(metal_lm::dtype_name(tv.dtype)).c_str(),
                tv.byte_size,
                static_cast<unsigned long long>(h));
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--encode") {
            return run_encode_cli(argv[2]);
        }
        if (argc == 4 && std::string_view(argv[1]) == "--tensor-hash") {
            return run_tensor_checksum_cli(argv[2], argv[3]);
        }

        const std::filesystem::path model_dir =
            (argc >= 2) ? argv[1] : "models/Qwen2.5-0.5B-Instruct";

        auto dev = metal_lm::metal::Device::create_default();
        metal_lm::metal::ShaderRegistry shaders(*dev);

        test_synthetic_odd_sized_safetensors(*dev, shaders);
        test_qwen25_model_loading(*dev, shaders, model_dir);
        test_qwen25_tokenizer(model_dir);

        std::printf("All Phase 1 tests passed!\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "TEST EXCEPTION: " << e.what() << "\n";
        return 1;
    }
}
