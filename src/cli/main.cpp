#include "metal_lm/engine.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct CliOptions {
    std::string model_dir;
    std::string prompt = "Explain Apple Silicon unified memory in two concise sentences.";
    std::string system_prompt = "You are a helpful assistant.";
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
                 "  --system <text>        System prompt (used unless --raw)\n"
                 "  --raw                  Pass prompt verbatim without chat template\n"
                 "  --max-tokens <N>       Maximum tokens to generate (default: 128)\n"
                 "  --max-ctx <N>          KV cache max context length (default: 4096)\n"
                 "  --temp <float>         Sampling temperature (0 = greedy, default: 0.0)\n"
                 "  --top-k <N>            Top-K sampling (default: 40)\n"
                 "  --top-p <float>        Top-P nucleus sampling (default: 0.95)\n"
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
        else if (arg == "--system" || arg == "-s") opt.system_prompt = next();
        else if (arg == "--raw") opt.raw_prompt = true;
        else if (arg == "--max-tokens" || arg == "-n") opt.gen.max_tokens = static_cast<uint32_t>(std::stoul(next()));
        else if (arg == "--max-ctx") opt.max_ctx = static_cast<uint32_t>(std::stoul(next()));
        else if (arg == "--temp") opt.gen.sampling.temperature = std::stof(next());
        else if (arg == "--top-k") opt.gen.sampling.top_k = static_cast<uint32_t>(std::stoul(next()));
        else if (arg == "--top-p") opt.gen.sampling.top_p = std::stof(next());
        else if (arg == "--repeat-penalty") opt.gen.sampling.repeat_penalty = std::stof(next());
        else if (arg == "--stop") opt.gen.stop_sequences.emplace_back(next());
        else if (arg == "--seed") opt.gen.sampling.seed = std::stoull(next());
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
            msgs.push_back({"user", opt.prompt});
            prompt = engine->format_chat(msgs, /*add_generation_prompt=*/true);
        }

        auto st = session->generate(prompt, opt.gen, [](std::string_view chunk, uint32_t) {
            std::fwrite(chunk.data(), 1, chunk.size(), stdout);
            std::fflush(stdout);
            return true;
        });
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
