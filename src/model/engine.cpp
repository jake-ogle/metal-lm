#include "metal_lm/engine.h"

#include "metal/metal_context.h"
#include "metal/shader_registry.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>

namespace metal_lm {

const char* stop_reason_name(StopReason r) noexcept {
    switch (r) {
        case StopReason::Eos:          return "eos";
        case StopReason::MaxTokens:    return "max_tokens";
        case StopReason::StopSequence: return "stop_sequence";
        case StopReason::MaxContext:   return "max_context";
        case StopReason::Cancelled:    return "cancelled";
    }
    return "unknown";
}

const char* chat_template_name(ChatTemplate t) noexcept {
    switch (t) {
        case ChatTemplate::Raw:     return "raw";
        case ChatTemplate::ChatML:  return "chatml";
        case ChatTemplate::Llama3:  return "llama3";
        case ChatTemplate::Mistral: return "mistral";
        case ChatTemplate::Gemma:   return "gemma";
        case ChatTemplate::Phi:      return "phi";
        case ChatTemplate::Inkling2: return "inkling2";
    }
    return "raw";
}

namespace {

ChatTemplate detect_chat_template(const ModelConfig& cfg, const Tokenizer& tok) {
    if (tok.token_to_id("<|message_user|>") >= 0 && tok.token_to_id("<|end_message|>") >= 0 &&
        tok.token_to_id("<|content_text|>") >= 0) {
        return ChatTemplate::Inkling2;
    }
    if (tok.token_to_id("<|im_start|>") >= 0 && tok.token_to_id("<|im_end|>") >= 0) {
        return ChatTemplate::ChatML;
    }
    if (tok.token_to_id("<|start_header_id|>") >= 0 && tok.token_to_id("<|eot_id|>") >= 0) {
        return ChatTemplate::Llama3;
    }
    if (tok.token_to_id("<start_of_turn>") >= 0 && tok.token_to_id("<end_of_turn>") >= 0) {
        return ChatTemplate::Gemma;
    }
    if (tok.token_to_id("<|user|>") >= 0 && tok.token_to_id("<|assistant|>") >= 0 &&
        tok.token_to_id("<|end|>") >= 0) {
        return ChatTemplate::Phi;
    }
    if (cfg.model_type == "mistral" || cfg.model_type == "mixtral") {
        return ChatTemplate::Mistral;
    }
    return ChatTemplate::Raw;
}

bool is_eos_token(uint32_t tok, const std::vector<int32_t>& eos_ids) {
    const int64_t tok64 = static_cast<int64_t>(tok);
    for (int32_t e : eos_ids) {
        if (e >= 0 && static_cast<int64_t>(e) == tok64) return true;
    }
    return false;
}

// Returns longest suffix of `text` that could be a prefix of any stop sequence.
size_t longest_partial_stop_suffix(std::string_view text,
                                   const std::vector<std::string>& stops) {
    size_t max_hold = 0;
    for (const auto& s : stops) {
        if (s.empty()) continue;
        const size_t max_k = std::min(text.size(), s.size() - 1);
        for (size_t k = max_k; k > max_hold; --k) {
            if (text.substr(text.size() - k) == std::string_view(s).substr(0, k)) {
                max_hold = k;
                break;
            }
        }
    }
    return max_hold;
}

} // namespace

// ============================================================================
// Engine
// ============================================================================

Engine::Engine(std::unique_ptr<metal::Device> device,
               std::unique_ptr<metal::ShaderRegistry> shaders,
               Tokenizer tokenizer,
               std::unique_ptr<TransformerModel> model,
               EngineInfo info)
    : device_(std::move(device)),
      shaders_(std::move(shaders)),
      tokenizer_(std::move(tokenizer)),
      model_(std::move(model)),
      info_(std::move(info)) {}

Engine::Engine(std::unique_ptr<metal::Device> device,
               std::unique_ptr<metal::ShaderRegistry> shaders,
               Tokenizer tokenizer,
               std::unique_ptr<Inkling2Model> inkling2_model,
               ModelConfig compat_config,
               EngineInfo info)
    : device_(std::move(device)),
      shaders_(std::move(shaders)),
      tokenizer_(std::move(tokenizer)),
      inkling2_model_(std::move(inkling2_model)),
      compat_config_(std::move(compat_config)),
      info_(std::move(info)) {}

Engine::~Engine() = default;

TransformerModel& Engine::model() {
    if (!model_) {
        throw std::logic_error("Engine::model() called on non-TransformerModel backend");
    }
    return *model_;
}

const TransformerModel& Engine::model() const {
    if (!model_) {
        throw std::logic_error("Engine::model() called on non-TransformerModel backend");
    }
    return *model_;
}

Inkling2Model& Engine::inkling2_model() {
    if (!inkling2_model_) {
        throw std::logic_error("Engine::inkling2_model() called on non-Inkling2Model backend");
    }
    return *inkling2_model_;
}

const Inkling2Model& Engine::inkling2_model() const {
    if (!inkling2_model_) {
        throw std::logic_error("Engine::inkling2_model() called on non-Inkling2Model backend");
    }
    return *inkling2_model_;
}

std::unique_ptr<Engine> Engine::load(const std::filesystem::path& model_dir) {
    const auto t0 = std::chrono::steady_clock::now();

    auto dev = metal::Device::create_default();
    auto shaders = std::make_unique<metal::ShaderRegistry>(*dev);
    auto tok = Tokenizer::load_from_dir(model_dir);

    if (Inkling2Config::is_inkling2_config(model_dir / "config.json")) {
        auto ink = Inkling2Model::load(*dev, *shaders, model_dir);
        const auto t1 = std::chrono::steady_clock::now();
        const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        const auto& icfg = ink->config();
        ModelConfig compat = icfg.to_model_config();

        EngineInfo info;
        info.device_name = dev->info().name;
        info.model_type = icfg.model_type;
        info.architecture = icfg.architecture;
        info.dtype = icfg.dtype;
        info.quant_bits = icfg.format.empty() ? 0u : 4u;
        info.quant_group_size = icfg.format.empty() ? 0u : 64u;
        info.dtype_str = icfg.format.empty() ? std::string(dtype_name(icfg.dtype)) : icfg.format;
        info.chat_template = detect_chat_template(compat, tok);
        info.vocab_size = icfg.unpadded_vocab_size;
        info.hidden_size = icfg.hidden_size;
        info.intermediate_size = icfg.intermediate_size;
        info.num_hidden_layers = icfg.num_hidden_layers;
        info.num_attention_heads = icfg.num_attention_heads;
        info.num_key_value_heads = icfg.num_key_value_heads;
        info.head_dim = icfg.head_dim;
        info.max_position_embeddings = icfg.max_position_embeddings;
        info.is_causal = true;
        info.has_vision = ink->has_vision();
        info.weight_bytes = ink->weight_bytes();
        info.load_ms = load_ms;

        return std::unique_ptr<Engine>(new Engine(
            std::move(dev), std::move(shaders), std::move(tok),
            std::move(ink), std::move(compat), std::move(info)));
    }

    auto model = TransformerModel::load(*dev, *shaders, model_dir);

    const auto t1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const auto& cfg = model->config();
    EngineInfo info;
    info.device_name = dev->info().name;
    info.model_type = cfg.model_type;
    info.architecture = cfg.architecture;
    info.dtype = cfg.dtype;
    info.quant_bits = cfg.quantization.bits;
    info.quant_group_size = cfg.quantization.enabled() ? cfg.quantization.group_size : 0u;
    if (cfg.quantization.enabled()) {
        info.dtype_str = "Q" + std::to_string(cfg.quantization.bits) + "_G" +
                         std::to_string(cfg.quantization.group_size) + " (" +
                         std::string(dtype_name(cfg.dtype)) + ")";
    } else {
        info.dtype_str = std::string(dtype_name(cfg.dtype));
    }
    info.chat_template = detect_chat_template(cfg, tok);
    info.vocab_size = cfg.vocab_size;
    info.hidden_size = cfg.hidden_size;
    info.intermediate_size = cfg.intermediate_size;
    info.num_hidden_layers = cfg.num_hidden_layers;
    info.num_attention_heads = cfg.num_attention_heads;
    info.num_key_value_heads = cfg.num_key_value_heads;
    info.head_dim = cfg.head_dim;
    info.max_position_embeddings = cfg.max_position_embeddings;
    info.is_causal = cfg.is_causal;
    info.weight_bytes = model->weight_bytes();
    info.load_ms = load_ms;

    return std::unique_ptr<Engine>(new Engine(
        std::move(dev), std::move(shaders), std::move(tok), std::move(model), std::move(info)));
}

std::unique_ptr<Session> Engine::create_session(uint32_t max_ctx) {
    return std::make_unique<Session>(*this, max_ctx);
}

std::string Engine::format_chat(const std::vector<ChatMessage>& messages,
                                bool add_generation_prompt) const {
    std::string out;
    switch (info_.chat_template) {
        case ChatTemplate::ChatML: {
            for (const auto& m : messages) {
                out += "<|im_start|>";
                out += m.role;
                out += "\n";
                out += m.content;
                out += "<|im_end|>\n";
            }
            if (add_generation_prompt) {
                out += "<|im_start|>assistant\n";
            }
            break;
        }
        case ChatTemplate::Llama3: {
            out += "<|begin_of_text|>";
            for (const auto& m : messages) {
                out += "<|start_header_id|>";
                out += m.role;
                out += "<|end_header_id|>\n\n";
                out += m.content;
                out += "<|eot_id|>";
            }
            if (add_generation_prompt) {
                out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            }
            break;
        }
        case ChatTemplate::Mistral: {
            std::string sys_prefix;
            for (const auto& m : messages) {
                if (m.role == "system") {
                    sys_prefix = m.content + "\n\n";
                } else if (m.role == "user") {
                    out += "[INST] " + sys_prefix + m.content + " [/INST]";
                    sys_prefix.clear();
                } else if (m.role == "assistant") {
                    out += " " + m.content + "</s>";
                }
            }
            break;
        }
        case ChatTemplate::Gemma: {
            if (tokenizer_.token_to_id("<bos>") >= 0) {
                out += "<bos>";
            }
            std::string sys_prefix;
            for (const auto& m : messages) {
                if (m.role == "system") {
                    sys_prefix += m.content + "\n\n";
                } else if (m.role == "user") {
                    out += "<start_of_turn>user\n" + sys_prefix + m.content + "<end_of_turn>\n";
                    sys_prefix.clear();
                } else if (m.role == "assistant" || m.role == "model") {
                    out += "<start_of_turn>model\n" + m.content + "<end_of_turn>\n";
                }
            }
            if (add_generation_prompt) {
                out += "<start_of_turn>model\n";
            }
            break;
        }
        case ChatTemplate::Phi: {
            for (const auto& m : messages) {
                out += "<|" + m.role + "|>\n" + m.content + "<|end|>\n";
            }
            if (add_generation_prompt) {
                out += "<|assistant|>\n";
            }
            break;
        }
        case ChatTemplate::Inkling2: {
            bool effort_emitted = false;
            for (const auto& m : messages) {
                if (!effort_emitted && m.role != "system") {
                    out += "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>";
                    effort_emitted = true;
                }
                const std::string_view role_tok =
                    (m.role == "assistant" || m.role == "model") ? "<|message_model|>"
                    : (m.role == "system") ? "<|message_system|>"
                    : (m.role == "tool") ? "<|message_tool|>"
                    : "<|message_user|>";
                out += role_tok;
                out += "<|content_text|>";
                out += m.content;
                out += "<|end_message|>";
                if (m.role == "assistant" || m.role == "model") {
                    out += "<|content_model_end_sampling|>";
                }
            }
            if (!effort_emitted) {
                out += "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>";
            }
            if (add_generation_prompt) {
                out += "<|message_model|>";
            }
            break;
        }
        case ChatTemplate::Raw: {
            for (const auto& m : messages) {
                out += m.content;
                out += "\n";
            }
            break;
        }
    }
    return out;
}

BenchmarkResult Engine::benchmark(uint32_t pp_tokens, uint32_t tg_tokens, uint32_t max_ctx) {
    if (pp_tokens == 0u) {
        throw std::invalid_argument("benchmark pp_tokens must be > 0");
    }
    const uint64_t needed_ctx64 =
        static_cast<uint64_t>(pp_tokens) + static_cast<uint64_t>(tg_tokens) + 16ull;
    if (needed_ctx64 > std::numeric_limits<uint32_t>::max()) {
        throw std::overflow_error("benchmark context length overflows uint32_t");
    }
    const uint32_t needed_ctx = std::max<uint32_t>(max_ctx, static_cast<uint32_t>(needed_ctx64));

    auto run_bench = [&](auto& backend, auto& cache) {
        {
            std::vector<uint32_t> warm(16, 100u);
            cache.reset();
            backend.forward(warm, cache);
            backend.forward_token(101u, cache);
        }

        std::vector<uint32_t> prompt(pp_tokens);
        for (uint32_t i = 0; i < pp_tokens; ++i) prompt[i] = 100u + (i % 1000u);

        std::vector<double> pp_wall_runs, pp_gpu_runs;
        for (int r = 0; r < 3; ++r) {
            cache.reset();
            auto st = backend.forward(prompt, cache);
            pp_wall_runs.push_back(st.wall_ms);
            pp_gpu_runs.push_back(st.gpu_ms);
        }
        std::sort(pp_wall_runs.begin(), pp_wall_runs.end());
        std::sort(pp_gpu_runs.begin(), pp_gpu_runs.end());

        double tg_wall = 0.0;
        std::vector<double> tg_gpu_samples;
        if (tg_tokens > 0u) {
            cache.reset();
            std::vector<uint32_t> seed_prompt = {100u, 101u, 102u, 103u, 104u, 105u, 106u};
            backend.forward(seed_prompt, cache);

            Sampler sampler;
            uint32_t tok = sampler.sample(backend.logits());
            tg_gpu_samples.reserve(tg_tokens);

            for (uint32_t i = 0; i < tg_tokens; ++i) {
                auto st = backend.forward_token(tok, cache);
                tg_wall += st.wall_ms;
                tg_gpu_samples.push_back(st.gpu_ms);
                tok = sampler.sample(backend.logits());
            }
        }

        std::sort(tg_gpu_samples.begin(), tg_gpu_samples.end());
        const double g_min = tg_gpu_samples.empty() ? 0.0 : tg_gpu_samples.front();
        const double g_p50 = tg_gpu_samples.empty() ? 0.0 : tg_gpu_samples[tg_gpu_samples.size() / 2];
        const double g_p90 =
            tg_gpu_samples.empty() ? 0.0 : tg_gpu_samples[(tg_gpu_samples.size() * 9) / 10];

        BenchmarkResult res{};
        res.pp_tokens = pp_tokens;
        res.tg_tokens = tg_tokens;
        res.pp_wall_ms = pp_wall_runs[1];
        res.pp_gpu_ms = pp_gpu_runs[1];
        res.pp_tok_per_s = (res.pp_wall_ms > 0.0)
                               ? (static_cast<double>(pp_tokens) / (res.pp_wall_ms / 1e3))
                               : 0.0;

        res.tg_wall_ms = tg_wall;
        res.tg_gpu_min_ms = g_min;
        res.tg_gpu_p50_ms = g_p50;
        res.tg_gpu_p90_ms = g_p90;
        res.tg_tok_per_s = (tg_wall > 0.0) ? (static_cast<double>(tg_tokens) / (tg_wall / 1e3)) : 0.0;
        res.tg_peak_tok_per_s = (g_min > 0.0) ? (1e3 / g_min) : 0.0;

        const double w_gb = static_cast<double>(info_.weight_bytes) / 1e9;
        res.tg_eff_gbps_p50 = (g_p50 > 0.0) ? (w_gb / (g_p50 / 1e3)) : 0.0;
        res.tg_eff_gbps_peak = (g_min > 0.0) ? (w_gb / (g_min / 1e3)) : 0.0;
        return res;
    };

    if (inkling2_model_) {
        auto cache = inkling2_model_->create_cache(needed_ctx);
        return run_bench(*inkling2_model_, cache);
    }
    auto kv = model_->create_kv_cache(needed_ctx);
    return run_bench(*model_, kv);
}

// ============================================================================
// Session (with automatic KV-cache prefix reuse + stop sequences + telemetry)
// ============================================================================

Session::Session(Engine& engine, uint32_t max_ctx)
    : engine_(&engine),
      cached_token_count_(std::make_unique<std::atomic<uint32_t>>(0u)),
      kv_used_tokens_(std::make_unique<std::atomic<uint32_t>>(0u)),
      cancel_requested_(std::make_unique<std::atomic<bool>>(false)),
      telemetry_mu_(std::make_unique<std::mutex>()) {
    if (engine.is_inkling2()) {
        inkling2_cache_.emplace(engine.inkling2_model().create_cache(max_ctx));
    } else {
        kv_.emplace(engine.model().create_kv_cache(max_ctx));
    }
    recent_gpu_ms_.reserve(128);
    last_telemetry_ = make_snapshot(0u, nullptr, 0.0, 0.0);
}

Session::~Session() = default;
Session::Session(Session&&) noexcept = default;
Session& Session::operator=(Session&&) noexcept = default;

void Session::request_cancel() noexcept {
    if (cancel_requested_) {
        cancel_requested_->store(true, std::memory_order_relaxed);
    }
}

bool Session::is_cancel_requested() const noexcept {
    return cancel_requested_ && cancel_requested_->load(std::memory_order_relaxed);
}

void Session::reset() {
    if (cancel_requested_) {
        cancel_requested_->store(false, std::memory_order_relaxed);
    }
    if (inkling2_cache_) {
        inkling2_cache_->reset();
    } else {
        kv_->reset();
    }
    cached_tokens_.clear();
    if (cached_token_count_) cached_token_count_->store(0u, std::memory_order_relaxed);
    if (kv_used_tokens_) kv_used_tokens_->store(0u, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(*telemetry_mu_);
    turn_count_ = 0;
    total_tokens_generated_ = 0;
    total_cached_prefix_tokens_ = 0;
    total_prompt_tokens_ = 0;
    peak_tok_per_s_ = 0.0;
    recent_gpu_ms_.clear();
    last_telemetry_ = make_snapshot(0u, nullptr, 0.0, 0.0);
}

std::span<const float> Session::last_logits() const noexcept {
    return engine_->is_inkling2() ? engine_->inkling2_model().logits()
                                  : engine_->model().logits();
}

TelemetrySnapshot Session::make_snapshot(uint32_t token_index,
                                         const GenerationStats* active_stats,
                                         double last_wall_ms,
                                         double last_gpu_ms) const {
    TelemetrySnapshot snap = last_telemetry_;
    snap.turn_index = turn_count_;
    snap.token_index = token_index;
    snap.kv_used_tokens = kv_used_tokens_ ? kv_used_tokens_->load(std::memory_order_relaxed) : 0u;
    snap.kv_max_ctx = max_ctx();

    if (active_stats) {
        snap.prompt_tokens = active_stats->prompt_tokens;
        snap.cached_prefix_tokens = active_stats->cached_prefix_tokens;
        snap.prefill_tokens = active_stats->prefill_tokens;
        snap.ttft_ms = active_stats->ttft_ms;
        snap.prefill_ms = active_stats->prefill_ms;
        snap.prefill_tok_per_s = active_stats->prefill_tok_per_s();
        snap.avg_tok_per_s = active_stats->decode_tok_per_s();
    }

    if (last_wall_ms > 0.0) {
        snap.last_token_wall_ms = last_wall_ms;
        snap.inst_tok_per_s = 1000.0 / last_wall_ms;
    } else if (active_stats && token_index == 0) {
        snap.last_token_wall_ms = 0.0;
        snap.inst_tok_per_s = 0.0;
    }

    if (last_gpu_ms > 0.0) {
        snap.last_token_gpu_ms = last_gpu_ms;
        const double w_gb = static_cast<double>(engine_->info().weight_bytes) / 1e9;
        snap.inst_eff_gbps = w_gb / (last_gpu_ms / 1e3);
    } else if (active_stats && token_index == 0) {
        snap.last_token_gpu_ms = 0.0;
        snap.inst_eff_gbps = 0.0;
    }

    snap.peak_tok_per_s = peak_tok_per_s_;

    if (!recent_gpu_ms_.empty()) {
        std::vector<double> sorted = recent_gpu_ms_;
        std::sort(sorted.begin(), sorted.end());
        snap.gpu_min_ms = sorted.front();
        snap.gpu_p50_ms = sorted[sorted.size() / 2];
        snap.gpu_p90_ms = sorted[(sorted.size() * 9) / 10];
    } else {
        snap.gpu_min_ms = 0.0;
        snap.gpu_p50_ms = 0.0;
        snap.gpu_p90_ms = 0.0;
    }

    snap.weight_bytes = static_cast<uint64_t>(engine_->info().weight_bytes);
    snap.kv_bytes = static_cast<uint64_t>(kv_memory_bytes());
    snap.metal_allocated_bytes = engine_->device().current_allocated_bytes();
    snap.metal_max_working_set_bytes = engine_->device().info().recommended_max_working_set_bytes;
    snap.process_footprint_bytes = metal::process_footprint_bytes();

    snap.total_tokens_generated = total_tokens_generated_;
    snap.total_cached_prefix_tokens = total_cached_prefix_tokens_;
    snap.total_prompt_tokens = total_prompt_tokens_;
    return snap;
}

TelemetrySnapshot Session::telemetry() const {
    if (!telemetry_mu_) return TelemetrySnapshot{};
    std::lock_guard<std::mutex> lock(*telemetry_mu_);
    return make_snapshot(last_telemetry_.token_index, nullptr, 0.0, 0.0);
}

GenerationStats Session::generate(std::string_view prompt,
                                  const GenerationOptions& options,
                                  const TokenCallback& on_token,
                                  const TelemetryCallback& on_telemetry) {
    auto ids = engine_->tokenizer().encode(prompt, /*parse_special=*/true);
    return generate_tokens(ids, options, on_token, on_telemetry);
}

GenerationStats Session::generate_mm(std::string_view prompt,
                                     std::span<const ImageInput> images,
                                     const GenerationOptions& options,
                                     const TokenCallback& on_token,
                                     const TelemetryCallback& on_telemetry) {
    if (images.empty()) {
        return generate(prompt, options, on_token, on_telemetry);
    }
    if (!engine_->is_inkling2() || !engine_->inkling2_model().has_vision()) {
        throw std::runtime_error("Loaded model does not support multimodal image input");
    }

    const auto& icfg = engine_->inkling2_model().config();
    const uint32_t img_tok = icfg.image_token_id;
    const uint32_t content_img_tok = icfg.content_image_token_id;

    std::vector<PreprocessedImage> pre_imgs;
    pre_imgs.reserve(images.size());
    size_t total_img_tokens = 0;
    for (const auto& img : images) {
        auto pre = Inkling2Model::preprocess_image(img, icfg.vision);
        total_img_tokens += pre.num_image_tokens();
        pre_imgs.push_back(std::move(pre));
    }

    auto raw_ids = engine_->tokenizer().encode(prompt, /*parse_special=*/true);
    size_t count_pad = 0, count_content = 0;
    for (uint32_t id : raw_ids) {
        if (id == img_tok) ++count_pad;
        if (id == content_img_tok) ++count_content;
    }

    std::vector<uint32_t> expanded;
    expanded.reserve(raw_ids.size() + total_img_tokens);
    std::vector<int32_t> vis_row_idx;
    vis_row_idx.reserve(raw_ids.size() + total_img_tokens);

    size_t img_idx = 0;
    int32_t next_vis_row = 0;

    if (count_pad == total_img_tokens) {
        // Already expanded sequence (e.g., from HF Inkling2Processor).
        for (uint32_t id : raw_ids) {
            expanded.push_back(id);
            vis_row_idx.push_back(id == img_tok ? next_vis_row++ : -1);
        }
    } else if (count_pad == images.size()) {
        // One <|unused_200054|> placeholder per image (chat_template.jinja format).
        for (uint32_t id : raw_ids) {
            if (id == img_tok && img_idx < pre_imgs.size()) {
                const uint32_t n = pre_imgs[img_idx++].num_image_tokens();
                for (uint32_t k = 0; k < n; ++k) {
                    expanded.push_back(img_tok);
                    vis_row_idx.push_back(next_vis_row++);
                }
            } else {
                expanded.push_back(id);
                vis_row_idx.push_back(-1);
            }
        }
    } else if (count_pad == 0 && count_content == images.size()) {
        // One <|content_image|> marker per image (CLI / OpenAI image_url format).
        for (uint32_t id : raw_ids) {
            expanded.push_back(id);
            vis_row_idx.push_back(-1);
            if (id == content_img_tok && img_idx < pre_imgs.size()) {
                const uint32_t n = pre_imgs[img_idx++].num_image_tokens();
                for (uint32_t k = 0; k < n; ++k) {
                    expanded.push_back(img_tok);
                    vis_row_idx.push_back(next_vis_row++);
                }
            }
        }
    } else {
        throw std::invalid_argument(
            "Image placeholder mismatch: got " + std::to_string(images.size()) +
            " images requiring " + std::to_string(total_img_tokens) +
            " tokens, found " + std::to_string(count_pad) + " <|unused_" +
            std::to_string(img_tok) + "|> and " + std::to_string(count_content) +
            " <|content_image|> markers");
    }

    return generate_tokens_mm(expanded, pre_imgs, vis_row_idx, options, on_token, on_telemetry);
}

GenerationStats Session::generate_tokens(std::span<const uint32_t> prompt_tokens,
                                         const GenerationOptions& options,
                                         const TokenCallback& on_token,
                                         const TelemetryCallback& on_telemetry) {
    return generate_tokens_mm(prompt_tokens, {}, {}, options, on_token, on_telemetry);
}

GenerationStats Session::generate_tokens_mm(std::span<const uint32_t> prompt_tokens,
                                            std::span<const PreprocessedImage> images,
                                            std::span<const int32_t> vis_row_idx,
                                            const GenerationOptions& options,
                                            const TokenCallback& on_token,
                                            const TelemetryCallback& on_telemetry) {
    if (prompt_tokens.empty()) {
        throw std::invalid_argument("generate_tokens requires at least 1 prompt token");
    }
    if (prompt_tokens.size() > max_ctx()) {
        throw std::runtime_error("Prompt length (" + std::to_string(prompt_tokens.size()) +
                                 ") exceeds session max_ctx (" +
                                 std::to_string(max_ctx()) + ")");
    }

    if (cancel_requested_) {
        cancel_requested_->store(false, std::memory_order_relaxed);
    }

    const auto gen_t0 = std::chrono::steady_clock::now();

    auto cur_seq_len = [&]() -> uint32_t {
        return inkling2_cache_ ? inkling2_cache_->seq_len() : kv_->seq_len();
    };
    auto cur_logits = [&]() -> std::span<const float> {
        return last_logits();
    };

    // Compute longest common prefix with cached KV tokens (standard causal models only).
    // Inkling-2 uses ring-buffered sliding KV + causal short-conv state, so re-prefill cleanly.
    size_t lcp = 0;
    if (!inkling2_cache_ && engine_->config().is_causal) {
        const size_t max_lcp = std::min(cached_tokens_.size(), prompt_tokens.size());
        while (lcp < max_lcp && cached_tokens_[lcp] == prompt_tokens[lcp]) {
            ++lcp;
        }
        if (lcp == prompt_tokens.size() && lcp > 0) {
            --lcp;
        }
    }

    if (inkling2_cache_) {
        inkling2_cache_->reset();
    } else {
        kv_->truncate(static_cast<uint32_t>(lcp));
    }
    cached_tokens_.resize(lcp);
    if (cached_token_count_) {
        cached_token_count_->store(static_cast<uint32_t>(lcp), std::memory_order_relaxed);
    }
    if (kv_used_tokens_) {
        kv_used_tokens_->store(cur_seq_len(), std::memory_order_relaxed);
    }

    auto suffix = prompt_tokens.subspan(lcp);
    auto prefill_st = inkling2_cache_
                          ? (!images.empty()
                                 ? engine_->inkling2_model().forward_with_images(
                                       suffix, images, vis_row_idx, *inkling2_cache_,
                                       [this]() { return is_cancel_requested(); })
                                 : engine_->inkling2_model().forward(
                                       suffix, *inkling2_cache_,
                                       [this]() { return is_cancel_requested(); }))
                          : engine_->model().forward(
                                suffix, *kv_, [this]() { return is_cancel_requested(); });
    const size_t completed_prefill = std::min<size_t>(suffix.size(), prefill_st.num_tokens);
    cached_tokens_.insert(cached_tokens_.end(),
                          suffix.begin(),
                          suffix.begin() + static_cast<ptrdiff_t>(completed_prefill));
    if (cached_token_count_) {
        cached_token_count_->store(static_cast<uint32_t>(cached_tokens_.size()),
                                   std::memory_order_relaxed);
    }
    if (kv_used_tokens_) {
        kv_used_tokens_->store(cur_seq_len(), std::memory_order_relaxed);
    }

    GenerationStats stats{};
    stats.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());
    stats.cached_prefix_tokens = static_cast<uint32_t>(lcp);
    stats.prefill_tokens = static_cast<uint32_t>(completed_prefill);
    stats.prefill_ms = prefill_st.wall_ms;
    stats.prefill_gpu_ms = prefill_st.gpu_ms;
    stats.stop_reason = StopReason::MaxTokens;

    auto update_telemetry = [&](uint32_t tok_idx, const GenerationStats* st,
                                double wall_ms, double gpu_ms,
                                bool inc_gen, bool inc_turn) -> TelemetrySnapshot {
        std::lock_guard<std::mutex> lock(*telemetry_mu_);
        if (inc_turn) {
            ++turn_count_;
            total_prompt_tokens_ += stats.prompt_tokens;
            total_cached_prefix_tokens_ += stats.cached_prefix_tokens;
        }
        if (inc_gen) {
            ++total_tokens_generated_;
            if (gpu_ms > 0.0) {
                if (recent_gpu_ms_.size() >= 128u) {
                    recent_gpu_ms_.erase(recent_gpu_ms_.begin());
                }
                recent_gpu_ms_.push_back(gpu_ms);
            }
            if (wall_ms > 0.0) {
                const double inst_tps = 1000.0 / wall_ms;
                if (inst_tps > peak_tok_per_s_) peak_tok_per_s_ = inst_tps;
            }
        }
        last_telemetry_ = make_snapshot(tok_idx, st, wall_ms, gpu_ms);
        return last_telemetry_;
    };

    if (is_cancel_requested() || completed_prefill < suffix.size()) {
        stats.stop_reason = StopReason::Cancelled;
        const auto now = std::chrono::steady_clock::now();
        stats.ttft_ms = std::chrono::duration<double, std::milli>(now - gen_t0).count();
        auto snap = update_telemetry(0u, &stats, 0.0, 0.0, false, true);
        if (on_telemetry) on_telemetry(snap);
        return stats;
    }

    update_telemetry(0u, &stats, 0.0, 0.0, false, true);

    Sampler sampler(options.sampling);
    Tokenizer::StreamDecoder stream_dec(engine_->tokenizer(), options.skip_special_tokens);
    const auto& eos_ids = engine_->config().eos_token_ids;

    // Buffer text tail when stop sequences are configured so stop text never leaks.
    std::string pending_out;
    const bool has_stops = !options.stop_sequences.empty();

    uint32_t next_tok = sampler.sample(cur_logits(), cached_tokens_);
    bool first_tok_recorded = false;

    while (stats.generated_tokens < options.max_tokens) {
        if (is_cancel_requested()) {
            stats.stop_reason = StopReason::Cancelled;
            break;
        }
        if (is_eos_token(next_tok, eos_ids)) {
            stats.stop_reason = StopReason::Eos;
            break;
        }

        if (!first_tok_recorded) {
            const auto now = std::chrono::steady_clock::now();
            stats.ttft_ms = std::chrono::duration<double, std::milli>(now - gen_t0).count();
            first_tok_recorded = true;
            auto snap = update_telemetry(0u, &stats, 0.0, 0.0, false, false);
            if (on_telemetry) on_telemetry(snap);
        }

        std::string piece = stream_dec.push(next_tok);
        bool hit_stop = false;

        if (has_stops) {
            pending_out.append(piece);
            // Check if any stop sequence occurred inside pending_out
            size_t earliest = std::string::npos;
            for (const auto& stop : options.stop_sequences) {
                if (stop.empty()) continue;
                size_t pos = pending_out.find(stop);
                if (pos != std::string::npos && pos < earliest) {
                    earliest = pos;
                }
            }

            if (earliest != std::string::npos) {
                if (earliest > 0 && on_token) {
                    on_token(std::string_view(pending_out).substr(0, earliest), next_tok);
                }
                pending_out.clear();
                hit_stop = true;
                stats.stop_reason = StopReason::StopSequence;
            } else {
                const size_t hold = longest_partial_stop_suffix(pending_out, options.stop_sequences);
                const size_t emit_len = pending_out.size() - hold;
                if (emit_len > 0 && on_token) {
                    if (!on_token(std::string_view(pending_out).substr(0, emit_len), next_tok)) {
                        pending_out.clear();
                        stats.stop_reason = StopReason::Cancelled;
                        ++stats.generated_tokens;
                        update_telemetry(stats.generated_tokens, &stats, 0.0, 0.0, true, false);
                        break;
                    }
                    pending_out.erase(0, emit_len);
                }
            }
        } else if (!piece.empty() && on_token) {
            if (!on_token(piece, next_tok)) {
                stats.stop_reason = StopReason::Cancelled;
                ++stats.generated_tokens;
                update_telemetry(stats.generated_tokens, &stats, 0.0, 0.0, true, false);
                break;
            }
        }

        ++stats.generated_tokens;
        if (hit_stop) {
            update_telemetry(stats.generated_tokens, &stats, 0.0, 0.0, true, false);
            break;
        }
        if (stats.generated_tokens >= options.max_tokens) {
            stats.stop_reason = StopReason::MaxTokens;
            update_telemetry(stats.generated_tokens, &stats, 0.0, 0.0, true, false);
            break;
        }
        if (cur_seq_len() >= max_ctx()) {
            stats.stop_reason = StopReason::MaxContext;
            update_telemetry(stats.generated_tokens, &stats, 0.0, 0.0, true, false);
            break;
        }

        auto step = inkling2_cache_
                        ? engine_->inkling2_model().forward_token(next_tok, *inkling2_cache_)
                        : engine_->model().forward_token(next_tok, *kv_);
        cached_tokens_.push_back(next_tok);
        if (cached_token_count_) {
            cached_token_count_->store(static_cast<uint32_t>(cached_tokens_.size()),
                                       std::memory_order_relaxed);
        }
        if (kv_used_tokens_) {
            kv_used_tokens_->store(cur_seq_len(), std::memory_order_relaxed);
        }
        stats.decode_ms += step.wall_ms;
        stats.decode_gpu_ms += step.gpu_ms;

        auto snap = update_telemetry(stats.generated_tokens, &stats, step.wall_ms, step.gpu_ms, true, false);
        if (on_telemetry) on_telemetry(snap);

        next_tok = sampler.sample(cur_logits(), cached_tokens_);
    }

    // Flush any remaining UTF-8 or buffered non-stop text
    std::string tail = stream_dec.flush();
    if (has_stops) {
        pending_out.append(tail);
        if (!pending_out.empty() && stats.stop_reason != StopReason::StopSequence &&
            stats.stop_reason != StopReason::Cancelled && on_token) {
            on_token(pending_out, 0u);
        }
    } else if (!tail.empty() && stats.stop_reason != StopReason::Cancelled && on_token) {
        on_token(tail, 0u);
    }

    if (!first_tok_recorded) {
        const auto now = std::chrono::steady_clock::now();
        stats.ttft_ms = std::chrono::duration<double, std::milli>(now - gen_t0).count();
    }

    double last_wall = 0.0, last_gpu = 0.0;
    {
        std::lock_guard<std::mutex> lock(*telemetry_mu_);
        last_wall = last_telemetry_.last_token_wall_ms;
        last_gpu = last_telemetry_.last_token_gpu_ms;
    }
    auto final_snap = update_telemetry(stats.generated_tokens, &stats, last_wall, last_gpu, false, false);
    if (on_telemetry) on_telemetry(final_snap);

    return stats;
}

ForwardStats Session::score_candidates(std::span<const uint32_t> token_ids,
                                       std::span<const uint32_t> candidate_token_ids,
                                       std::span<float> out_scores) {
    if (token_ids.empty()) {
        throw std::invalid_argument("score_candidates requires at least 1 input token");
    }
    if (candidate_token_ids.empty() || out_scores.size() < candidate_token_ids.size()) {
        throw std::invalid_argument("score_candidates requires non-empty candidates and output buffer");
    }
    if (token_ids.size() > max_ctx()) {
        throw std::runtime_error("Input length (" + std::to_string(token_ids.size()) +
                                 ") exceeds session max_ctx (" +
                                 std::to_string(max_ctx()) + ")");
    }

    if (inkling2_cache_) {
        inkling2_cache_->reset();
    } else {
        kv_->reset();
    }
    cached_tokens_.clear();
    if (cached_token_count_) cached_token_count_->store(0u, std::memory_order_relaxed);
    if (kv_used_tokens_) kv_used_tokens_->store(0u, std::memory_order_relaxed);

    auto st = inkling2_cache_
                  ? engine_->inkling2_model().forward(token_ids, *inkling2_cache_)
                  : engine_->model().forward(token_ids, *kv_);
    cached_tokens_.assign(token_ids.begin(), token_ids.end());
    if (cached_token_count_) {
        cached_token_count_->store(static_cast<uint32_t>(cached_tokens_.size()),
                                   std::memory_order_relaxed);
    }
    if (kv_used_tokens_) {
        kv_used_tokens_->store(inkling2_cache_ ? inkling2_cache_->seq_len() : kv_->seq_len(),
                               std::memory_order_relaxed);
    }

    auto logits = last_logits();
    for (size_t i = 0; i < candidate_token_ids.size(); ++i) {
        const uint32_t cid = candidate_token_ids[i];
        if (cid >= logits.size()) {
            throw std::out_of_range("Candidate token ID " + std::to_string(cid) +
                                    " exceeds vocab_size " + std::to_string(logits.size()));
        }
        out_scores[i] = logits[cid];
    }

    GenerationStats dummy{};
    dummy.prompt_tokens = static_cast<uint32_t>(token_ids.size());
    dummy.prefill_tokens = static_cast<uint32_t>(token_ids.size());
    dummy.prefill_ms = st.wall_ms;
    dummy.prefill_gpu_ms = st.gpu_ms;
    dummy.ttft_ms = st.wall_ms;
    {
        std::lock_guard<std::mutex> lock(*telemetry_mu_);
        ++turn_count_;
        total_prompt_tokens_ += token_ids.size();
        last_telemetry_ = make_snapshot(0u, &dummy, st.wall_ms, st.gpu_ms);
    }
    return st;
}

} // namespace metal_lm
