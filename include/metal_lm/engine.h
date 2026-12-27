#pragma once

#include "metal_lm/config.h"
#include "metal_lm/inkling2_model.h"
#include "metal_lm/model.h"
#include "metal_lm/sampler.h"
#include "metal_lm/tokenizer.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace metal_lm::metal {
class Device;
class ShaderRegistry;
}

namespace metal_lm {

enum class ChatTemplate : uint8_t {
    Raw = 0,
    ChatML = 1,   // Qwen2 / Qwen2.5 / Qwen3 / Qwen3-MoE
    Llama3 = 2,   // Llama 3 / 3.1 / 3.2
    Mistral = 3,  // Mistral / Mixtral Instruct
    Gemma = 4,    // Gemma 2 / Gemma 3 Instruct
    Phi = 5,      // Phi-3 / Phi-3.5 / Phi-4
    Inkling2 = 6, // Inkling-2-Mini (<|message_user|><|content_text|>...<|end_message|>)
};

struct ChatMessage {
    std::string role;     // "system", "user", "assistant"
    std::string content;
};

struct EngineInfo {
    std::string device_name;
    std::string model_type;
    std::string architecture;
    DType dtype = DType::BF16;
    std::string dtype_str;
    ChatTemplate chat_template = ChatTemplate::Raw;
    uint32_t vocab_size = 0;
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t num_hidden_layers = 0;
    uint32_t num_attention_heads = 0;
    uint32_t num_key_value_heads = 0;
    uint32_t head_dim = 0;
    uint32_t max_position_embeddings = 0;
    uint32_t quant_bits = 0;
    uint32_t quant_group_size = 0;
    bool is_causal = true;
    bool has_vision = false;
    size_t weight_bytes = 0;
    double load_ms = 0.0;
};

enum class StopReason : uint8_t {
    Eos = 0,
    MaxTokens = 1,
    StopSequence = 2,
    MaxContext = 3,
    Cancelled = 4,
};

const char* stop_reason_name(StopReason r) noexcept;
const char* chat_template_name(ChatTemplate t) noexcept;

struct GenerationOptions {
    uint32_t max_tokens = 256;
    SamplingParams sampling;
    std::vector<std::string> stop_sequences;
    bool skip_special_tokens = true;
};

struct GenerationStats {
    uint32_t prompt_tokens = 0;
    uint32_t cached_prefix_tokens = 0;
    uint32_t prefill_tokens = 0;
    uint32_t generated_tokens = 0;
    double prefill_ms = 0.0;
    double prefill_gpu_ms = 0.0;
    double decode_ms = 0.0;
    double decode_gpu_ms = 0.0;
    double ttft_ms = 0.0;
    StopReason stop_reason = StopReason::MaxTokens;

    double prefill_tok_per_s() const noexcept {
        return (prefill_tokens > 0 && prefill_ms > 0.0)
                   ? (static_cast<double>(prefill_tokens) / (prefill_ms / 1e3))
                   : 0.0;
    }
    double decode_tok_per_s() const noexcept {
        const uint32_t steps = (generated_tokens > 1) ? (generated_tokens - 1) : 0;
        return (steps > 0 && decode_ms > 0.0)
                   ? (static_cast<double>(steps) / (decode_ms / 1e3))
                   : 0.0;
    }
};

struct BenchmarkResult {
    uint32_t pp_tokens = 0;
    uint32_t tg_tokens = 0;
    double pp_wall_ms = 0.0;
    double pp_gpu_ms = 0.0;
    double pp_tok_per_s = 0.0;
    double tg_wall_ms = 0.0;
    double tg_gpu_min_ms = 0.0;
    double tg_gpu_p50_ms = 0.0;
    double tg_gpu_p90_ms = 0.0;
    double tg_tok_per_s = 0.0;
    double tg_peak_tok_per_s = 0.0;
    double tg_eff_gbps_p50 = 0.0;
    double tg_eff_gbps_peak = 0.0;
};

struct TelemetrySnapshot {
    uint32_t turn_index = 0;
    uint32_t token_index = 0;
    uint32_t kv_used_tokens = 0;
    uint32_t kv_max_ctx = 0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_prefix_tokens = 0;
    uint32_t prefill_tokens = 0;

    double ttft_ms = 0.0;
    double prefill_ms = 0.0;
    double prefill_tok_per_s = 0.0;
    double last_token_wall_ms = 0.0;
    double last_token_gpu_ms = 0.0;
    double inst_tok_per_s = 0.0;
    double avg_tok_per_s = 0.0;
    double peak_tok_per_s = 0.0;
    double gpu_min_ms = 0.0;
    double gpu_p50_ms = 0.0;
    double gpu_p90_ms = 0.0;
    double inst_eff_gbps = 0.0;

    uint64_t weight_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t metal_allocated_bytes = 0;
    uint64_t metal_max_working_set_bytes = 0;
    uint64_t process_footprint_bytes = 0;

    uint64_t total_tokens_generated = 0;
    uint64_t total_cached_prefix_tokens = 0;
    uint64_t total_prompt_tokens = 0;
};

class Engine;

// Stateful conversation/generation session with automatic KV-cache prefix reuse.
class Session {
public:
    Session(Engine& engine, uint32_t max_ctx);
    ~Session();

    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    Session(Session&&) noexcept;
    Session& operator=(Session&&) noexcept;

    void reset();
    // Thread-safe cooperative cancellation (interrupts multi-chunk prefill or decode).
    void request_cancel() noexcept;
    bool is_cancel_requested() const noexcept;
    uint32_t cached_token_count() const noexcept {
        return cached_token_count_ ? cached_token_count_->load(std::memory_order_relaxed) : 0u;
    }
    uint32_t max_ctx() const noexcept {
        return inkling2_cache_ ? inkling2_cache_->max_seq_len() : kv_->max_seq_len();
    }
    size_t kv_memory_bytes() const noexcept {
        return inkling2_cache_ ? inkling2_cache_->memory_bytes() : kv_->memory_bytes();
    }

    // Token callback receives streamed UTF-8 delta and token ID; return false to cancel.
    using TokenCallback = std::function<bool(std::string_view text, uint32_t token_id)>;
    // Live telemetry callback emitted after prefill and on every decode step.
    using TelemetryCallback = std::function<void(const TelemetrySnapshot&)>;

    GenerationStats generate(std::string_view prompt,
                             const GenerationOptions& options,
                             const TokenCallback& on_token = {},
                             const TelemetryCallback& on_telemetry = {});

    GenerationStats generate_mm(std::string_view prompt,
                                std::span<const ImageInput> images,
                                const GenerationOptions& options,
                                const TokenCallback& on_token = {},
                                const TelemetryCallback& on_telemetry = {});

    GenerationStats generate_tokens(std::span<const uint32_t> prompt_tokens,
                                    const GenerationOptions& options,
                                    const TokenCallback& on_token = {},
                                    const TelemetryCallback& on_telemetry = {});

    GenerationStats generate_tokens_mm(std::span<const uint32_t> prompt_tokens,
                                       std::span<const PreprocessedImage> images,
                                       std::span<const int32_t> vis_row_idx,
                                       const GenerationOptions& options,
                                       const TokenCallback& on_token = {},
                                       const TelemetryCallback& on_telemetry = {});

    // Single-pass forward evaluation extracting FP32 logits for candidate token IDs at the last token.
    ForwardStats score_candidates(std::span<const uint32_t> token_ids,
                                  std::span<const uint32_t> candidate_token_ids,
                                  std::span<float> out_scores);

    // Returns a fresh telemetry snapshot including live Metal & process memory metrics.
    TelemetrySnapshot telemetry() const;

    // Access raw logits after the most recent forward step.
    std::span<const float> last_logits() const noexcept;

private:
    TelemetrySnapshot make_snapshot(uint32_t token_index,
                                    const GenerationStats* active_stats,
                                    double last_wall_ms,
                                    double last_gpu_ms) const;

    Engine* engine_ = nullptr;
    std::optional<KVCache> kv_;
    std::optional<Inkling2Cache> inkling2_cache_;
    std::vector<uint32_t> cached_tokens_;
    std::unique_ptr<std::atomic<uint32_t>> cached_token_count_;
    std::unique_ptr<std::atomic<uint32_t>> kv_used_tokens_;
    std::unique_ptr<std::atomic<bool>> cancel_requested_;
    mutable std::unique_ptr<std::mutex> telemetry_mu_;

    // Rolling session telemetry state
    uint32_t turn_count_ = 0;
    uint64_t total_tokens_generated_ = 0;
    uint64_t total_cached_prefix_tokens_ = 0;
    uint64_t total_prompt_tokens_ = 0;
    double peak_tok_per_s_ = 0.0;
    std::vector<double> recent_gpu_ms_;
    TelemetrySnapshot last_telemetry_{};
};

// Top-level runtime owning the Metal device, shaders, tokenizer, and transformer model.
class Engine {
public:
    static std::unique_ptr<Engine> load(const std::filesystem::path& model_dir);
    ~Engine();

    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    const EngineInfo& info() const noexcept { return info_; }
    const ModelConfig& config() const noexcept { return model_ ? model_->config() : compat_config_; }
    const Tokenizer& tokenizer() const noexcept { return tokenizer_; }
    bool is_inkling2() const noexcept { return inkling2_model_ != nullptr; }
    TransformerModel& model();
    const TransformerModel& model() const;
    Inkling2Model& inkling2_model();
    const Inkling2Model& inkling2_model() const;
    const metal::Device& device() const noexcept { return *device_; }

    std::unique_ptr<Session> create_session(uint32_t max_ctx = 4096);

    std::string format_chat(const std::vector<ChatMessage>& messages,
                            bool add_generation_prompt = true) const;

    BenchmarkResult benchmark(uint32_t pp_tokens = 128,
                              uint32_t tg_tokens = 64,
                              uint32_t max_ctx = 2048);

private:
    Engine(std::unique_ptr<metal::Device> device,
           std::unique_ptr<metal::ShaderRegistry> shaders,
           Tokenizer tokenizer,
           std::unique_ptr<TransformerModel> model,
           EngineInfo info);
    Engine(std::unique_ptr<metal::Device> device,
           std::unique_ptr<metal::ShaderRegistry> shaders,
           Tokenizer tokenizer,
           std::unique_ptr<Inkling2Model> inkling2_model,
           ModelConfig compat_config,
           EngineInfo info);

    std::unique_ptr<metal::Device> device_;
    std::unique_ptr<metal::ShaderRegistry> shaders_;
    Tokenizer tokenizer_;
    std::unique_ptr<TransformerModel> model_;
    std::unique_ptr<Inkling2Model> inkling2_model_;
    ModelConfig compat_config_;
    EngineInfo info_;
};

} // namespace metal_lm
