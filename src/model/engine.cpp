#include "metal_lm/engine.h"

#include "metal/metal_context.h"
#include "metal/shader_registry.h"

#include <algorithm>
#include <chrono>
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
    }
    return "raw";
}

namespace {

ChatTemplate detect_chat_template(const ModelConfig& cfg, const Tokenizer& tok) {
    if (tok.token_to_id("<|im_start|>") >= 0 && tok.token_to_id("<|im_end|>") >= 0) {
        return ChatTemplate::ChatML;
    }
    if (tok.token_to_id("<|start_header_id|>") >= 0 && tok.token_to_id("<|eot_id|>") >= 0) {
        return ChatTemplate::Llama3;
    }
    if (cfg.model_type == "mistral") {
        return ChatTemplate::Mistral;
    }
    return ChatTemplate::Raw;
}

bool is_eos_token(uint32_t tok, const std::vector<int32_t>& eos_ids) {
    return std::find(eos_ids.begin(), eos_ids.end(), static_cast<int32_t>(tok)) != eos_ids.end();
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

Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::load(const std::filesystem::path& model_dir) {
    const auto t0 = std::chrono::steady_clock::now();

    auto dev = metal::Device::create_default();
    auto shaders = std::make_unique<metal::ShaderRegistry>(*dev);
    auto tok = Tokenizer::load_from_dir(model_dir);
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
    auto kv = model_->create_kv_cache(std::max(max_ctx, pp_tokens + tg_tokens + 16u));

    // Warmup both GEMM and GEMV paths
    {
        std::vector<uint32_t> warm(16, 100u);
        kv.reset();
        model_->forward(warm, kv);
        model_->forward_token(101u, kv);
    }

    // Prefill benchmark (median of 3 runs)
    std::vector<uint32_t> prompt(pp_tokens);
    for (uint32_t i = 0; i < pp_tokens; ++i) prompt[i] = 100u + (i % 1000u);

    std::vector<double> pp_wall_runs, pp_gpu_runs;
    for (int r = 0; r < 3; ++r) {
        kv.reset();
        auto st = model_->forward(prompt, kv);
        pp_wall_runs.push_back(st.wall_ms);
        pp_gpu_runs.push_back(st.gpu_ms);
    }
    std::sort(pp_wall_runs.begin(), pp_wall_runs.end());
    std::sort(pp_gpu_runs.begin(), pp_gpu_runs.end());

    // Decode benchmark
    kv.reset();
    std::vector<uint32_t> seed_prompt = {100u, 101u, 102u, 103u, 104u, 105u, 106u};
    model_->forward(seed_prompt, kv);

    Sampler sampler;
    uint32_t tok = sampler.sample(model_->logits());
    double tg_wall = 0.0;
    std::vector<double> tg_gpu_samples;
    tg_gpu_samples.reserve(tg_tokens);

    for (uint32_t i = 0; i < tg_tokens; ++i) {
        auto st = model_->forward_token(tok, kv);
        tg_wall += st.wall_ms;
        tg_gpu_samples.push_back(st.gpu_ms);
        tok = sampler.sample(model_->logits());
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
    res.pp_tok_per_s = static_cast<double>(pp_tokens) / (res.pp_wall_ms / 1e3);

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
}

// ============================================================================
// Session (with automatic KV-cache prefix reuse + stop sequences + telemetry)
// ============================================================================

Session::Session(Engine& engine, uint32_t max_ctx)
    : engine_(&engine), kv_(engine.model().create_kv_cache(max_ctx)) {
    recent_gpu_ms_.reserve(128);
    last_telemetry_ = make_snapshot(0u, nullptr, 0.0, 0.0);
}

Session::~Session() = default;
Session::Session(Session&&) noexcept = default;
Session& Session::operator=(Session&&) noexcept = default;

void Session::reset() {
    kv_.reset();
    cached_tokens_.clear();
    turn_count_ = 0;
    total_tokens_generated_ = 0;
    total_cached_prefix_tokens_ = 0;
    total_prompt_tokens_ = 0;
    peak_tok_per_s_ = 0.0;
    recent_gpu_ms_.clear();
    last_telemetry_ = make_snapshot(0u, nullptr, 0.0, 0.0);
}

std::span<const float> Session::last_logits() const noexcept {
    return engine_->model().logits();
}

TelemetrySnapshot Session::make_snapshot(uint32_t token_index,
                                         const GenerationStats* active_stats,
                                         double last_wall_ms,
                                         double last_gpu_ms) const {
    TelemetrySnapshot snap = last_telemetry_;
    snap.turn_index = turn_count_;
    snap.token_index = token_index;
    snap.kv_used_tokens = kv_.seq_len();
    snap.kv_max_ctx = kv_.max_seq_len();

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
    snap.kv_bytes = static_cast<uint64_t>(kv_.memory_bytes());
    snap.metal_allocated_bytes = engine_->device().current_allocated_bytes();
    snap.metal_max_working_set_bytes = engine_->device().info().recommended_max_working_set_bytes;
    snap.process_footprint_bytes = metal::process_footprint_bytes();

    snap.total_tokens_generated = total_tokens_generated_;
    snap.total_cached_prefix_tokens = total_cached_prefix_tokens_;
    snap.total_prompt_tokens = total_prompt_tokens_;
    return snap;
}

TelemetrySnapshot Session::telemetry() const {
    return make_snapshot(last_telemetry_.token_index, nullptr, 0.0, 0.0);
}

GenerationStats Session::generate(std::string_view prompt,
                                  const GenerationOptions& options,
                                  const TokenCallback& on_token,
                                  const TelemetryCallback& on_telemetry) {
    auto ids = engine_->tokenizer().encode(prompt, /*parse_special=*/true);
    return generate_tokens(ids, options, on_token, on_telemetry);
}

GenerationStats Session::generate_tokens(std::span<const uint32_t> prompt_tokens,
                                         const GenerationOptions& options,
                                         const TokenCallback& on_token,
                                         const TelemetryCallback& on_telemetry) {
    if (prompt_tokens.empty()) {
        throw std::invalid_argument("generate_tokens requires at least 1 prompt token");
    }
    if (prompt_tokens.size() > kv_.max_seq_len()) {
        throw std::runtime_error("Prompt length (" + std::to_string(prompt_tokens.size()) +
                                 ") exceeds session max_ctx (" +
                                 std::to_string(kv_.max_seq_len()) + ")");
    }

    const auto gen_t0 = std::chrono::steady_clock::now();

    // Compute longest common prefix with cached KV tokens (causal models only).
    // Always re-evaluate at least 1 token at the end so `model.logits()` is fresh.
    size_t lcp = 0;
    if (engine_->config().is_causal) {
        const size_t max_lcp = std::min(cached_tokens_.size(), prompt_tokens.size());
        while (lcp < max_lcp && cached_tokens_[lcp] == prompt_tokens[lcp]) {
            ++lcp;
        }
        if (lcp == prompt_tokens.size() && lcp > 0) {
            --lcp;
        }
    }

    kv_.truncate(static_cast<uint32_t>(lcp));
    cached_tokens_.resize(lcp);

    auto suffix = prompt_tokens.subspan(lcp);
    auto prefill_st = engine_->model().forward(suffix, kv_);
    cached_tokens_.insert(cached_tokens_.end(), suffix.begin(), suffix.end());

    ++turn_count_;

    GenerationStats stats{};
    stats.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());
    stats.cached_prefix_tokens = static_cast<uint32_t>(lcp);
    stats.prefill_tokens = static_cast<uint32_t>(suffix.size());
    stats.prefill_ms = prefill_st.wall_ms;
    stats.prefill_gpu_ms = prefill_st.gpu_ms;
    stats.stop_reason = StopReason::MaxTokens;

    total_prompt_tokens_ += stats.prompt_tokens;
    total_cached_prefix_tokens_ += stats.cached_prefix_tokens;

    Sampler sampler(options.sampling);
    Tokenizer::StreamDecoder stream_dec(engine_->tokenizer(), options.skip_special_tokens);
    const auto& eos_ids = engine_->config().eos_token_ids;

    // Buffer text tail when stop sequences are configured so stop text never leaks.
    std::string pending_out;
    const bool has_stops = !options.stop_sequences.empty();

    uint32_t next_tok = sampler.sample(engine_->model().logits(), cached_tokens_);
    bool first_tok_recorded = false;

    while (stats.generated_tokens < options.max_tokens) {
        if (is_eos_token(next_tok, eos_ids)) {
            stats.stop_reason = StopReason::Eos;
            break;
        }

        if (!first_tok_recorded) {
            const auto now = std::chrono::steady_clock::now();
            stats.ttft_ms = std::chrono::duration<double, std::milli>(now - gen_t0).count();
            first_tok_recorded = true;
            last_telemetry_ = make_snapshot(0u, &stats, 0.0, 0.0);
            if (on_telemetry) on_telemetry(last_telemetry_);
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
                        ++total_tokens_generated_;
                        break;
                    }
                    pending_out.erase(0, emit_len);
                }
            }
        } else if (!piece.empty() && on_token) {
            if (!on_token(piece, next_tok)) {
                stats.stop_reason = StopReason::Cancelled;
                ++stats.generated_tokens;
                ++total_tokens_generated_;
                break;
            }
        }

        ++stats.generated_tokens;
        ++total_tokens_generated_;
        if (hit_stop) break;
        if (stats.generated_tokens >= options.max_tokens) {
            stats.stop_reason = StopReason::MaxTokens;
            break;
        }
        if (kv_.seq_len() >= kv_.max_seq_len()) {
            stats.stop_reason = StopReason::MaxContext;
            break;
        }

        auto step = engine_->model().forward_token(next_tok, kv_);
        cached_tokens_.push_back(next_tok);
        stats.decode_ms += step.wall_ms;
        stats.decode_gpu_ms += step.gpu_ms;

        if (step.gpu_ms > 0.0) {
            if (recent_gpu_ms_.size() >= 128u) {
                recent_gpu_ms_.erase(recent_gpu_ms_.begin());
            }
            recent_gpu_ms_.push_back(step.gpu_ms);
        }
        if (step.wall_ms > 0.0) {
            const double inst_tps = 1000.0 / step.wall_ms;
            if (inst_tps > peak_tok_per_s_) peak_tok_per_s_ = inst_tps;
        }

        last_telemetry_ = make_snapshot(stats.generated_tokens, &stats, step.wall_ms, step.gpu_ms);
        if (on_telemetry) on_telemetry(last_telemetry_);

        next_tok = sampler.sample(engine_->model().logits(), cached_tokens_);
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

    last_telemetry_ = make_snapshot(stats.generated_tokens, &stats,
                                    last_telemetry_.last_token_wall_ms,
                                    last_telemetry_.last_token_gpu_ms);
    if (on_telemetry) on_telemetry(last_telemetry_);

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
    if (token_ids.size() > kv_.max_seq_len()) {
        throw std::runtime_error("Input length (" + std::to_string(token_ids.size()) +
                                 ") exceeds session max_ctx (" +
                                 std::to_string(kv_.max_seq_len()) + ")");
    }

    kv_.reset();
    cached_tokens_.clear();

    auto st = engine_->model().forward(token_ids, kv_);
    cached_tokens_.assign(token_ids.begin(), token_ids.end());
    ++turn_count_;
    total_prompt_tokens_ += token_ids.size();

    auto logits = engine_->model().logits();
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
    last_telemetry_ = make_snapshot(0u, &dummy, st.wall_ms, st.gpu_ms);
    return st;
}

} // namespace metal_lm
