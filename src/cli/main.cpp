#include "metal_lm/engine.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

uint64_t parse_u64(const char* s, const char* flag) {
    if (!s || !*s || s[0] == '-' || s[0] == '+') {
        throw std::invalid_argument(std::string("Invalid unsigned integer for ") + flag + ": " +
                                    (s ? s : ""));
    }
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') {
        throw std::invalid_argument(std::string("Invalid unsigned integer for ") + flag + ": " + s);
    }
    return static_cast<uint64_t>(v);
}

uint32_t parse_u32(const char* s, const char* flag) {
    const uint64_t v = parse_u64(s, flag);
    if (v > std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument(std::string("Value out of uint32 range for ") + flag + ": " + s);
    }
    return static_cast<uint32_t>(v);
}

float parse_f32(const char* s, const char* flag) {
    if (!s || !*s) {
        throw std::invalid_argument(std::string("Invalid float for ") + flag);
    }
    errno = 0;
    char* end = nullptr;
    float v = std::strtof(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v)) {
        throw std::invalid_argument(std::string("Invalid finite float for ") + flag + ": " + s);
    }
    return v;
}

struct CliOptions {
    std::string model_dir;
    std::string prompt = "Explain Apple Silicon unified memory in two concise sentences.";
    std::string system_prompt = "You are a helpful assistant.";
    std::vector<std::string> images;
    uint32_t max_ctx = 4096;
    bool raw_prompt = false;
    metal_lm::GenerationOptions gen;
};

void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage: %s --model <model_dir> [options]\n"
                 "Options:\n"
                 "  --model <dir>          HuggingFace model directory (required)\n"
                 "  --prompt <text>        User prompt\n"
                 "  --image <path>         Attach image (repeatable, multimodal models)\n"
                 "  --system <text>        System prompt (used unless --raw)\n"
                 "  --raw                  Pass prompt verbatim without chat template\n"
                 "  --max-tokens <N>       Maximum tokens to generate (default: 128)\n"
                 "  --max-ctx <N>          KV cache max context length (default: 4096)\n"
                 "  --temp <float>         Sampling temperature (0 = greedy, default: 0.0)\n"
                 "  --top-k <N>            Top-K sampling (default: 40)\n"
                 "  --top-p <float>        Top-P nucleus sampling (default: 0.95)\n"
                 "  --min-p <float>        Min-P sampling cutoff (default: 0.0 = off)\n"
                 "  --repeat-penalty <f>   Repetition penalty (default: 1.0)\n"
                 "  --stop <seq>           Stop sequence (repeatable)\n"
                 "  --seed <N>             PRNG seed (default: 42)\n",
                 prog);
}

CliOptions parse_args(int argc, char** argv) {
    CliOptions opt;
    opt.gen.max_tokens = 128;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", argv[i]);
                std::exit(1);
            }
            return argv[++i];
        };

        if (arg == "--model" || arg == "-m") opt.model_dir = next();
        else if (arg == "--prompt" || arg == "-p") opt.prompt = next();
        else if (arg == "--image" || arg == "-i") opt.images.emplace_back(next());
        else if (arg == "--system" || arg == "-s") opt.system_prompt = next();
        else if (arg == "--raw") opt.raw_prompt = true;
        else if (arg == "--max-tokens" || arg == "-n") opt.gen.max_tokens = parse_u32(next(), "--max-tokens");
        else if (arg == "--max-ctx") {
            opt.max_ctx = parse_u32(next(), "--max-ctx");
            if (opt.max_ctx == 0u) throw std::invalid_argument("--max-ctx must be > 0");
        }
        else if (arg == "--temp") {
            opt.gen.sampling.temperature = parse_f32(next(), "--temp");
            if (opt.gen.sampling.temperature < 0.0f) throw std::invalid_argument("--temp must be >= 0");
        }
        else if (arg == "--top-k") opt.gen.sampling.top_k = parse_u32(next(), "--top-k");
        else if (arg == "--top-p") {
            opt.gen.sampling.top_p = parse_f32(next(), "--top-p");
            if (opt.gen.sampling.top_p < 0.0f || opt.gen.sampling.top_p > 1.0f)
                throw std::invalid_argument("--top-p must be in [0, 1]");
        }
        else if (arg == "--min-p") {
            opt.gen.sampling.min_p = parse_f32(next(), "--min-p");
            if (opt.gen.sampling.min_p < 0.0f || opt.gen.sampling.min_p > 1.0f)
                throw std::invalid_argument("--min-p must be in [0, 1]");
        }
        else if (arg == "--repeat-penalty") {
            opt.gen.sampling.repeat_penalty = parse_f32(next(), "--repeat-penalty");
            if (opt.gen.sampling.repeat_penalty <= 0.0f)
                throw std::invalid_argument("--repeat-penalty must be > 0");
        }
        else if (arg == "--stop") opt.gen.stop_sequences.emplace_back(next());
        else if (arg == "--seed") opt.gen.sampling.seed = parse_u64(next(), "--seed");
        else if (arg == "--help" || arg == "-h") { print_usage(argv[0]); std::exit(0); }
        else { std::fprintf(stderr, "Unknown option: %s\n", argv[i]); print_usage(argv[0]); std::exit(1); }
    }
    if (opt.model_dir.empty()) {
        print_usage(argv[0]);
        std::exit(1);
    }
    return opt;
}

} // namespace

int main(int argc, char** argv) {
    try {
        CliOptions opt = parse_args(argc, argv);
        auto engine = metal_lm::Engine::load(opt.model_dir);
        auto session = engine->create_session(opt.max_ctx);
        const auto& info = engine->info();

        std::fprintf(stderr,
                     "[metal-lm] %s | %s (%uL, H=%u, KV=%u/%u, %s, tpl=%s) | load %.0f ms | weights %.1f MB | KV %.1f MB\n",
                     info.device_name.c_str(),
                     info.model_type.c_str(),
                     info.num_hidden_layers,
                     info.hidden_size,
                     info.num_key_value_heads,
                     info.num_attention_heads,
                     info.dtype_str.c_str(),
                     metal_lm::chat_template_name(info.chat_template),
                     info.load_ms,
                     static_cast<double>(info.weight_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(session->kv_memory_bytes()) / (1024.0 * 1024.0));

        std::string prompt = opt.prompt;
        if (!opt.raw_prompt) {
            std::vector<metal_lm::ChatMessage> msgs;
            if (!opt.system_prompt.empty()) msgs.push_back({"system", opt.system_prompt});
            if (!opt.images.empty()) {
                for (size_t i = 0; i < opt.images.size(); ++i) {
                    if (info.chat_template == metal_lm::ChatTemplate::Inkling2) {
                        msgs.push_back({"user", "<|content_image|>"});
                    } else {
                        prompt = "<|content_image|>" + prompt;
                    }
                }
            }
            msgs.push_back({"user", prompt});
            prompt = engine->format_chat(msgs, /*add_generation_prompt=*/true);
            // Fix Inkling-2 exact image marker format: `<|message_user|><|content_image|><|end_message|>`
            // (avoid `<|content_text|><|content_image|>` from generic text message wrapping).
            if (!opt.images.empty() && info.chat_template == metal_lm::ChatTemplate::Inkling2) {
                const std::string bad = "<|content_text|><|content_image|>";
                size_t pos = 0;
                while ((pos = prompt.find(bad, pos)) != std::string::npos) {
                    prompt.replace(pos, bad.size(), "<|content_image|>");
                    pos += std::strlen("<|content_image|>");
                }
            }
        } else if (!opt.images.empty()) {
            if (prompt.find("<|content_image|>") == std::string::npos &&
                prompt.find("<|unused_200054|>") == std::string::npos) {
                std::string pfx;
                for (size_t i = 0; i < opt.images.size(); ++i) pfx += "<|content_image|>";
                prompt = pfx + prompt;
            }
        }

        auto tok_cb = [](std::string_view chunk, uint32_t) {
            std::fwrite(chunk.data(), 1, chunk.size(), stdout);
            std::fflush(stdout);
            return true;
        };
        metal_lm::GenerationStats st;
        if (!opt.images.empty()) {
            std::vector<metal_lm::ImageInput> img_inputs;
            img_inputs.reserve(opt.images.size());
            for (const auto& p : opt.images) {
                metal_lm::ImageInput ii;
                ii.path = p;
                img_inputs.push_back(std::move(ii));
            }
            st = session->generate_mm(prompt, img_inputs, opt.gen, tok_cb);
        } else {
            st = session->generate(prompt, opt.gen, tok_cb);
        }
        std::fputc('\n', stdout);
        std::fflush(stdout);

        const uint32_t steps = (st.generated_tokens > 1) ? (st.generated_tokens - 1) : 0;
        const double eff_gbps =
            (steps > 0 && st.decode_gpu_ms > 0.0)
                ? ((static_cast<double>(info.weight_bytes) * steps / 1e9) / (st.decode_gpu_ms / 1e3))
                : 0.0;

        std::fprintf(stderr,
                     "[stats] prefill: %u/%u tok in %.1f ms (%.1f tok/s, cached=%u) | "
                     "decode: %u tok in %.1f ms (%.1f tok/s, GPU %.2f ms/tok, %.1f GB/s) | stop=%s\n",
                     st.prefill_tokens, st.prompt_tokens, st.prefill_ms, st.prefill_tok_per_s(),
                     st.cached_prefix_tokens,
                     st.generated_tokens, st.decode_ms, st.decode_tok_per_s(),
                     (steps > 0 ? st.decode_gpu_ms / steps : 0.0),
                     eff_gbps, metal_lm::stop_reason_name(st.stop_reason));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
