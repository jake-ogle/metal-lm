#include "metal_lm/c_api.h"

#include "metal_lm/engine.h"
#include "metal_lm/quantizer.h"
#include "metal/metal_context.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <vector>

struct MetalLMEngine {
    std::unique_ptr<metal_lm::Engine> impl;
};

struct MetalLMSession {
    std::unique_ptr<metal_lm::Session> impl;
};

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) {
    g_last_error = msg;
}

void clear_error() {
    g_last_error.clear();
}

void copy_cstr(char* dst, size_t cap, std::string_view src) {
    if (cap == 0) return;
    const size_t n = std::min(cap - 1, src.size());
    std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

} // namespace

extern "C" {

const char* metal_lm_last_error(void) {
    return g_last_error.c_str();
}

int metal_lm_get_device_info(MetalLMDeviceInfo* out_info) {
    clear_error();
    if (!out_info) {
        set_error("invalid argument to metal_lm_get_device_info");
        return -1;
    }
    try {
        auto dev = metal_lm::metal::Device::create_default();
        const auto& info = dev->info();
        std::memset(out_info, 0, sizeof(*out_info));
        copy_cstr(out_info->device_name, sizeof(out_info->device_name), info.name);
        out_info->recommended_max_working_set_bytes = info.recommended_max_working_set_bytes;
        out_info->max_threadgroup_memory_bytes = info.max_threadgroup_memory_bytes;
        out_info->max_buffer_length = info.max_buffer_length;
        out_info->page_size = static_cast<uint64_t>(info.page_size);
        out_info->process_footprint_bytes = metal_lm::metal::process_footprint_bytes();
        out_info->has_unified_memory = info.has_unified_memory ? 1u : 0u;
        out_info->supports_bfloat16 = info.supports_bfloat16 ? 1u : 0u;
        out_info->supports_apple9 = info.supports_apple9 ? 1u : 0u;
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown internal error");
        return -1;
    }
}

MetalLMEngine* metal_lm_engine_load(const char* model_dir) {
    clear_error();
    if (!model_dir || !*model_dir) {
        set_error("model_dir must be non-empty");
        return nullptr;
    }
    try {
        auto eng = metal_lm::Engine::load(model_dir);
        return new MetalLMEngine{std::move(eng)};
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    } catch (...) {
        set_error("unknown internal error");
        return nullptr;
    }
}

void metal_lm_engine_free(MetalLMEngine* engine) {
    delete engine;
}

int metal_lm_engine_get_info(const MetalLMEngine* engine, MetalLMEngineInfo* out_info) {
    clear_error();
    if (!engine || !engine->impl || !out_info) {
        set_error("invalid argument to metal_lm_engine_get_info");
        return -1;
    }
    const auto& info = engine->impl->info();
    std::memset(out_info, 0, sizeof(*out_info));
    copy_cstr(out_info->device_name, sizeof(out_info->device_name), info.device_name);
    copy_cstr(out_info->model_type, sizeof(out_info->model_type), info.model_type);
    copy_cstr(out_info->architecture, sizeof(out_info->architecture), info.architecture);
    copy_cstr(out_info->dtype, sizeof(out_info->dtype), info.dtype_str);
    copy_cstr(out_info->chat_template, sizeof(out_info->chat_template),
              metal_lm::chat_template_name(info.chat_template));
    out_info->vocab_size = info.vocab_size;
    out_info->hidden_size = info.hidden_size;
    out_info->intermediate_size = info.intermediate_size;
    out_info->num_hidden_layers = info.num_hidden_layers;
    out_info->num_attention_heads = info.num_attention_heads;
    out_info->num_key_value_heads = info.num_key_value_heads;
    out_info->head_dim = info.head_dim;
    out_info->max_position_embeddings = info.max_position_embeddings;
    out_info->quant_bits = info.quant_bits;
    out_info->quant_group_size = info.quant_group_size;
    out_info->weight_bytes = static_cast<uint64_t>(info.weight_bytes);
    out_info->load_ms = info.load_ms;
    out_info->is_causal = info.is_causal ? 1u : 0u;
    out_info->has_vision = info.has_vision ? 1u : 0u;
    return 0;
}

int64_t metal_lm_engine_format_chat(const MetalLMEngine* engine,
                                  const MetalLMChatMessage* messages,
                                  size_t num_messages,
                                  int32_t add_generation_prompt,
                                  char* out_buf,
                                  size_t out_cap) {
    clear_error();
    if (!engine || !engine->impl || (num_messages > 0 && !messages)) {
        set_error("invalid argument to metal_lm_engine_format_chat");
        return -1;
    }
    try {
        std::vector<metal_lm::ChatMessage> msgs;
        msgs.reserve(num_messages);
        for (size_t i = 0; i < num_messages; ++i) {
            msgs.push_back({
                messages[i].role ? std::string(messages[i].role) : std::string(),
                messages[i].content ? std::string(messages[i].content) : std::string(),
            });
        }
        std::string formatted =
            engine->impl->format_chat(msgs, add_generation_prompt != 0);
        if (formatted.size() > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
            set_error("formatted chat length overflows int64_t");
            return -1;
        }
        if (out_buf && out_cap > 0) {
            copy_cstr(out_buf, out_cap, formatted);
        }
        return static_cast<int64_t>(formatted.size());
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown internal error");
        return -1;
    }
}

int64_t metal_lm_engine_encode(const MetalLMEngine* engine,
                             const char* text,
                             int32_t parse_special,
                             uint32_t* out_ids,
                             size_t out_cap) {
    clear_error();
    if (!engine || !engine->impl || !text) {
        set_error("invalid argument to metal_lm_engine_encode");
        return -1;
    }
    try {
        auto ids = engine->impl->tokenizer().encode(text, parse_special != 0);
        if (ids.size() > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
            set_error("encoded token count overflows int64_t");
            return -1;
        }
        if (out_ids && out_cap > 0) {
            const size_t n = std::min(out_cap, ids.size());
            std::memcpy(out_ids, ids.data(), n * sizeof(uint32_t));
        }
        return static_cast<int64_t>(ids.size());
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown internal error");
        return -1;
    }
}

int metal_lm_engine_benchmark(MetalLMEngine* engine,
                            uint32_t pp_tokens,
                            uint32_t tg_tokens,
                            uint32_t max_ctx,
                            MetalLMBenchResult* out_result) {
    clear_error();
    if (!engine || !engine->impl || !out_result) {
        set_error("invalid argument to metal_lm_engine_benchmark");
        return -1;
    }
    try {
        auto r = engine->impl->benchmark(pp_tokens, tg_tokens, max_ctx);
        std::memset(out_result, 0, sizeof(*out_result));
        out_result->pp_tokens = r.pp_tokens;
        out_result->tg_tokens = r.tg_tokens;
        out_result->pp_wall_ms = r.pp_wall_ms;
        out_result->pp_gpu_ms = r.pp_gpu_ms;
        out_result->pp_tok_per_s = r.pp_tok_per_s;
        out_result->tg_wall_ms = r.tg_wall_ms;
        out_result->tg_gpu_min_ms = r.tg_gpu_min_ms;
        out_result->tg_gpu_p50_ms = r.tg_gpu_p50_ms;
        out_result->tg_gpu_p90_ms = r.tg_gpu_p90_ms;
        out_result->tg_tok_per_s = r.tg_tok_per_s;
        out_result->tg_peak_tok_per_s = r.tg_peak_tok_per_s;
        out_result->tg_eff_gbps_p50 = r.tg_eff_gbps_p50;
        out_result->tg_eff_gbps_peak = r.tg_eff_gbps_peak;
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown internal error");
        return -1;
    }
}

MetalLMSession* metal_lm_session_create(MetalLMEngine* engine, uint32_t max_ctx) {
    clear_error();
    if (!engine || !engine->impl) {
        set_error("invalid engine handle");
        return nullptr;
    }
    try {
        auto sess = engine->impl->create_session(max_ctx);
        return new MetalLMSession{std::move(sess)};
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    } catch (...) {
        set_error("unknown internal error");
        return nullptr;
    }
}

void metal_lm_session_free(MetalLMSession* session) {
    delete session;
}

void metal_lm_session_reset(MetalLMSession* session) {
    if (session && session->impl) {
        session->impl->reset();
    }
}

void metal_lm_session_cancel(MetalLMSession* session) {
    if (session && session->impl) {
        session->impl->request_cancel();
    }
}

uint32_t metal_lm_session_cached_tokens(const MetalLMSession* session) {
    if (!session || !session->impl) return 0;
    return session->impl->cached_token_count();
}

uint64_t metal_lm_session_kv_bytes(const MetalLMSession* session) {
    if (!session || !session->impl) return 0;
    return static_cast<uint64_t>(session->impl->kv_memory_bytes());
}

void metal_lm_gen_options_default(MetalLMGenOptions* out_opts) {
    if (!out_opts) return;
    std::memset(out_opts, 0, sizeof(*out_opts));
    out_opts->max_tokens = 256;
    out_opts->temperature = 0.0f;
    out_opts->top_k = 40;
    out_opts->top_p = 0.95f;
    out_opts->repeat_penalty = 1.0f;
    out_opts->repeat_last_n = 64;
    out_opts->seed = 42;
    out_opts->skip_special_tokens = 1;
    out_opts->min_p = 0.0f;
}

static void fill_telemetry(const metal_lm::TelemetrySnapshot& src, MetalLMTelemetry* dst) {
    if (!dst) return;
    std::memset(dst, 0, sizeof(*dst));
    dst->turn_index = src.turn_index;
    dst->token_index = src.token_index;
    dst->kv_used_tokens = src.kv_used_tokens;
    dst->kv_max_ctx = src.kv_max_ctx;
    dst->prompt_tokens = src.prompt_tokens;
    dst->cached_prefix_tokens = src.cached_prefix_tokens;
    dst->prefill_tokens = src.prefill_tokens;
    dst->ttft_ms = src.ttft_ms;
    dst->prefill_ms = src.prefill_ms;
    dst->prefill_tok_per_s = src.prefill_tok_per_s;
    dst->last_token_wall_ms = src.last_token_wall_ms;
    dst->last_token_gpu_ms = src.last_token_gpu_ms;
    dst->inst_tok_per_s = src.inst_tok_per_s;
    dst->avg_tok_per_s = src.avg_tok_per_s;
    dst->peak_tok_per_s = src.peak_tok_per_s;
    dst->gpu_min_ms = src.gpu_min_ms;
    dst->gpu_p50_ms = src.gpu_p50_ms;
    dst->gpu_p90_ms = src.gpu_p90_ms;
    dst->inst_eff_gbps = src.inst_eff_gbps;
    dst->weight_bytes = src.weight_bytes;
    dst->kv_bytes = src.kv_bytes;
    dst->metal_allocated_bytes = src.metal_allocated_bytes;
    dst->metal_max_working_set_bytes = src.metal_max_working_set_bytes;
    dst->process_footprint_bytes = src.process_footprint_bytes;
    dst->total_tokens_generated = src.total_tokens_generated;
    dst->total_cached_prefix_tokens = src.total_cached_prefix_tokens;
    dst->total_prompt_tokens = src.total_prompt_tokens;
}

int metal_lm_session_score_candidates(MetalLMSession* session,
                                    const uint32_t* token_ids,
                                    size_t num_tokens,
                                    const uint32_t* candidate_ids,
                                    size_t num_candidates,
                                    float* out_scores,
                                    double* out_wall_ms,
                                    double* out_gpu_ms) {
    clear_error();
    if (!session || !session->impl || !token_ids || num_tokens == 0 ||
        !candidate_ids || num_candidates == 0 || !out_scores) {
        set_error("invalid argument to metal_lm_session_score_candidates");
        return -1;
    }
    try {
        auto st = session->impl->score_candidates(
            std::span<const uint32_t>(token_ids, num_tokens),
            std::span<const uint32_t>(candidate_ids, num_candidates),
            std::span<float>(out_scores, num_candidates));
        if (out_wall_ms) *out_wall_ms = st.wall_ms;
        if (out_gpu_ms) *out_gpu_ms = st.gpu_ms;
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown internal error");
        return -1;
    }
}

int metal_lm_session_get_telemetry(const MetalLMSession* session,
                                 MetalLMTelemetry* out_telemetry) {
    clear_error();
    if (!session || !session->impl || !out_telemetry) {
        set_error("invalid argument to metal_lm_session_get_telemetry");
        return -1;
    }
    try {
        auto snap = session->impl->telemetry();
        fill_telemetry(snap, out_telemetry);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown internal error");
        return -1;
    }
}

int metal_lm_session_generate_ex(MetalLMSession* session,
                               const char* prompt,
                               const MetalLMGenOptions* options,
                               metal_lm_token_cb cb,
                               metal_lm_telemetry_cb telemetry_cb,
                               void* user_data,
                               MetalLMGenStats* out_stats) {
    clear_error();
    if (!session || !session->impl || !prompt) {
        set_error("invalid argument to metal_lm_session_generate_ex");
        return -1;
    }
    try {
        metal_lm::GenerationOptions opts;
        if (options) {
            if (!std::isfinite(options->temperature) || options->temperature < 0.0f) {
                set_error("invalid temperature: must be finite and >= 0");
                return -1;
            }
            if (!std::isfinite(options->top_p) || options->top_p < 0.0f || options->top_p > 1.0f) {
                set_error("invalid top_p: must be finite and in [0, 1]");
                return -1;
            }
            if (!std::isfinite(options->min_p) || options->min_p < 0.0f || options->min_p > 1.0f) {
                set_error("invalid min_p: must be finite and in [0, 1]");
                return -1;
            }
            if (!std::isfinite(options->repeat_penalty) || options->repeat_penalty <= 0.0f) {
                set_error("invalid repeat_penalty: must be finite and > 0");
                return -1;
            }
            opts.max_tokens = options->max_tokens;
            opts.sampling.temperature = options->temperature;
            opts.sampling.top_k = options->top_k;
            opts.sampling.top_p = options->top_p;
            opts.sampling.min_p = options->min_p;
            opts.sampling.repeat_penalty = options->repeat_penalty;
            opts.sampling.repeat_last_n = options->repeat_last_n;
            opts.sampling.seed = options->seed;
            opts.skip_special_tokens = (options->skip_special_tokens != 0);
            if (options->stop_sequences && options->num_stop_sequences > 0) {
                opts.stop_sequences.reserve(options->num_stop_sequences);
                for (size_t i = 0; i < options->num_stop_sequences; ++i) {
                    if (options->stop_sequences[i]) {
                        opts.stop_sequences.emplace_back(options->stop_sequences[i]);
                    }
                }
            }
        }

        metal_lm::Session::TokenCallback cpp_cb;
        if (cb) {
            cpp_cb = [cb, user_data](std::string_view text, uint32_t token_id) -> bool {
                return cb(text.data(), text.size(), token_id, user_data) != 0;
            };
        }

        metal_lm::Session::TelemetryCallback cpp_tel_cb;
        if (telemetry_cb) {
            cpp_tel_cb = [telemetry_cb, user_data](const metal_lm::TelemetrySnapshot& snap) {
                MetalLMTelemetry c_snap{};
                fill_telemetry(snap, &c_snap);
                telemetry_cb(&c_snap, user_data);
            };
        }

        auto st = session->impl->generate(prompt, opts, cpp_cb, cpp_tel_cb);
        if (out_stats) {
            std::memset(out_stats, 0, sizeof(*out_stats));
            out_stats->prompt_tokens = st.prompt_tokens;
            out_stats->cached_prefix_tokens = st.cached_prefix_tokens;
            out_stats->prefill_tokens = st.prefill_tokens;
            out_stats->generated_tokens = st.generated_tokens;
            out_stats->prefill_ms = st.prefill_ms;
            out_stats->prefill_gpu_ms = st.prefill_gpu_ms;
            out_stats->decode_ms = st.decode_ms;
            out_stats->decode_gpu_ms = st.decode_gpu_ms;
            out_stats->ttft_ms = st.ttft_ms;
            copy_cstr(out_stats->stop_reason, sizeof(out_stats->stop_reason),
                      metal_lm::stop_reason_name(st.stop_reason));
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown internal error");
        return -1;
    }
}

int metal_lm_session_generate(MetalLMSession* session,
                            const char* prompt,
                            const MetalLMGenOptions* options,
                            metal_lm_token_cb cb,
                            void* user_data,
                            MetalLMGenStats* out_stats) {
    return metal_lm_session_generate_ex(session, prompt, options, cb, nullptr, user_data, out_stats);
}

int metal_lm_session_generate_mm(MetalLMSession* session,
                               const char* prompt,
                               const MetalLMImage* images,
                               size_t num_images,
                               const MetalLMGenOptions* options,
                               metal_lm_token_cb cb,
                               metal_lm_telemetry_cb telemetry_cb,
                               void* user_data,
                               MetalLMGenStats* out_stats) {
    if (num_images == 0) {
        return metal_lm_session_generate_ex(session, prompt, options, cb, telemetry_cb,
                                            user_data, out_stats);
    }
    clear_error();
    if (!session || !session->impl || !prompt || !images) {
        set_error("invalid argument to metal_lm_session_generate_mm");
        return -1;
    }
    try {
        metal_lm::GenerationOptions opts;
        if (options) {
            if (!std::isfinite(options->temperature) || options->temperature < 0.0f) {
                set_error("invalid temperature: must be finite and >= 0");
                return -1;
            }
            if (!std::isfinite(options->top_p) || options->top_p < 0.0f || options->top_p > 1.0f) {
                set_error("invalid top_p: must be finite and in [0, 1]");
                return -1;
            }
            if (!std::isfinite(options->min_p) || options->min_p < 0.0f || options->min_p > 1.0f) {
                set_error("invalid min_p: must be finite and in [0, 1]");
                return -1;
            }
            if (!std::isfinite(options->repeat_penalty) || options->repeat_penalty <= 0.0f) {
                set_error("invalid repeat_penalty: must be finite and > 0");
                return -1;
            }
            opts.max_tokens = options->max_tokens;
            opts.sampling.temperature = options->temperature;
            opts.sampling.top_k = options->top_k;
            opts.sampling.top_p = options->top_p;
            opts.sampling.min_p = options->min_p;
            opts.sampling.repeat_penalty = options->repeat_penalty;
            opts.sampling.repeat_last_n = options->repeat_last_n;
            opts.sampling.seed = options->seed;
            opts.skip_special_tokens = (options->skip_special_tokens != 0);
            if (options->stop_sequences && options->num_stop_sequences > 0) {
                opts.stop_sequences.reserve(options->num_stop_sequences);
                for (size_t i = 0; i < options->num_stop_sequences; ++i) {
                    if (options->stop_sequences[i]) {
                        opts.stop_sequences.emplace_back(options->stop_sequences[i]);
                    }
                }
            }
        }

        std::vector<metal_lm::ImageInput> cpp_imgs;
        cpp_imgs.reserve(num_images);
        for (size_t i = 0; i < num_images; ++i) {
            metal_lm::ImageInput img;
            img.data = images[i].data;
            img.data_len = images[i].data_len;
            if (images[i].path) img.path = images[i].path;
            img.width = images[i].width;
            img.height = images[i].height;
            cpp_imgs.push_back(std::move(img));
        }

        metal_lm::Session::TokenCallback cpp_cb;
        if (cb) {
            cpp_cb = [cb, user_data](std::string_view text, uint32_t token_id) -> bool {
                return cb(text.data(), text.size(), token_id, user_data) != 0;
            };
        }

        metal_lm::Session::TelemetryCallback cpp_tel_cb;
        if (telemetry_cb) {
            cpp_tel_cb = [telemetry_cb, user_data](const metal_lm::TelemetrySnapshot& snap) {
                MetalLMTelemetry c_snap{};
                fill_telemetry(snap, &c_snap);
                telemetry_cb(&c_snap, user_data);
            };
        }

        auto st = session->impl->generate_mm(prompt, cpp_imgs, opts, cpp_cb, cpp_tel_cb);
        if (out_stats) {
            std::memset(out_stats, 0, sizeof(*out_stats));
            out_stats->prompt_tokens = st.prompt_tokens;
            out_stats->cached_prefix_tokens = st.cached_prefix_tokens;
            out_stats->prefill_tokens = st.prefill_tokens;
            out_stats->generated_tokens = st.generated_tokens;
            out_stats->prefill_ms = st.prefill_ms;
            out_stats->prefill_gpu_ms = st.prefill_gpu_ms;
            out_stats->decode_ms = st.decode_ms;
            out_stats->decode_gpu_ms = st.decode_gpu_ms;
            out_stats->ttft_ms = st.ttft_ms;
            copy_cstr(out_stats->stop_reason, sizeof(out_stats->stop_reason),
                      metal_lm::stop_reason_name(st.stop_reason));
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown internal error");
        return -1;
    }
}

int metal_lm_quantize_model_ex(const char* input_dir,
                             const char* output_dir,
                             uint32_t bits,
                             uint32_t group_size,
                             int32_t quantize_embeddings,
                             uint64_t max_shard_bytes,
                             metal_lm_quantize_progress_cb progress_cb,
                             void* user_data,
                             MetalLMQuantizeResult* out_result) {
    clear_error();
    if (!input_dir || !*input_dir || !output_dir || !*output_dir) {
        set_error("input_dir and output_dir must be non-empty");
        return -1;
    }
    try {
        metal_lm::QuantizeOptions opts;
        opts.bits = bits;
        opts.group_size = group_size;
        opts.quantize_embeddings = (quantize_embeddings != 0);
        if (max_shard_bytes > 0) {
            opts.max_shard_bytes = static_cast<size_t>(max_shard_bytes);
        }
        if (progress_cb) {
            opts.on_progress = [progress_cb, user_data](size_t done,
                                                        size_t total,
                                                        size_t bytes_written,
                                                        std::string_view name) {
                std::string name_s(name);
                progress_cb(static_cast<uint64_t>(done),
                            static_cast<uint64_t>(total),
                            static_cast<uint64_t>(bytes_written),
                            name_s.c_str(),
                            user_data);
            };
        }

        auto r = metal_lm::quantize_model(input_dir, output_dir, opts);
        if (out_result) {
            std::memset(out_result, 0, sizeof(*out_result));
            out_result->num_tensors_total = static_cast<uint64_t>(r.num_tensors_total);
            out_result->num_tensors_quantized = static_cast<uint64_t>(r.num_tensors_quantized);
            out_result->num_output_shards = static_cast<uint64_t>(r.num_output_shards);
            out_result->input_bytes = static_cast<uint64_t>(r.input_bytes);
            out_result->output_bytes = static_cast<uint64_t>(r.output_bytes);
            out_result->elapsed_ms = r.elapsed_ms;
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown internal error");
        return -1;
    }
}

int metal_lm_quantize_model(const char* input_dir,
                          const char* output_dir,
                          uint32_t bits,
                          uint32_t group_size,
                          int32_t quantize_embeddings,
                          MetalLMQuantizeResult* out_result) {
    return metal_lm_quantize_model_ex(input_dir, output_dir, bits, group_size,
                                    quantize_embeddings, 0, nullptr, nullptr, out_result);
}

} // extern "C"
