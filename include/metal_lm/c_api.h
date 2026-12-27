#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define METAL_LM_API __attribute__((visibility("default")))

typedef struct MetalLMEngine MetalLMEngine;
typedef struct MetalLMSession MetalLMSession;

typedef struct MetalLMDeviceInfo {
    char device_name[128];
    uint64_t recommended_max_working_set_bytes;
    uint64_t max_threadgroup_memory_bytes;
    uint64_t max_buffer_length;
    uint64_t page_size;
    uint64_t process_footprint_bytes;
    uint32_t has_unified_memory;
    uint32_t supports_bfloat16;
    uint32_t supports_apple9;
} MetalLMDeviceInfo;

typedef struct MetalLMEngineInfo {
    char device_name[128];
    char model_type[64];
    char architecture[64];
    char dtype[32];
    char chat_template[32];
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_hidden_layers;
    uint32_t num_attention_heads;
    uint32_t num_key_value_heads;
    uint32_t head_dim;
    uint32_t max_position_embeddings;
    uint32_t quant_bits;
    uint32_t quant_group_size;
    uint64_t weight_bytes;
    double load_ms;
    uint32_t is_causal;
    uint32_t has_vision;
} MetalLMEngineInfo;

typedef struct MetalLMImage {
    const uint8_t* data;   // encoded file bytes (PNG/JPEG/WebP/...) OR packed RGB8 when width>0 && height>0
    size_t data_len;
    const char* path;      // optional file path (used when data == NULL)
    uint32_t width;        // 0 => decode via ImageIO; >0 => raw RGB8 [height, width, 3]
    uint32_t height;
} MetalLMImage;

typedef struct MetalLMQuantizeResult {
    uint64_t num_tensors_total;
    uint64_t num_tensors_quantized;
    uint64_t num_output_shards;
    uint64_t input_bytes;
    uint64_t output_bytes;
    double elapsed_ms;
} MetalLMQuantizeResult;

typedef struct MetalLMChatMessage {
    const char* role;
    const char* content;
} MetalLMChatMessage;

typedef struct MetalLMGenOptions {
    uint32_t max_tokens;
    float temperature;
    uint32_t top_k;
    float top_p;
    float repeat_penalty;
    uint32_t repeat_last_n;
    uint64_t seed;
    int32_t skip_special_tokens;
    const char* const* stop_sequences;
    size_t num_stop_sequences;
    float min_p;
} MetalLMGenOptions;

typedef struct MetalLMGenStats {
    uint32_t prompt_tokens;
    uint32_t cached_prefix_tokens;
    uint32_t prefill_tokens;
    uint32_t generated_tokens;
    double prefill_ms;
    double prefill_gpu_ms;
    double decode_ms;
    double decode_gpu_ms;
    double ttft_ms;
    char stop_reason[32];
} MetalLMGenStats;

typedef struct MetalLMBenchResult {
    uint32_t pp_tokens;
    uint32_t tg_tokens;
    double pp_wall_ms;
    double pp_gpu_ms;
    double pp_tok_per_s;
    double tg_wall_ms;
    double tg_gpu_min_ms;
    double tg_gpu_p50_ms;
    double tg_gpu_p90_ms;
    double tg_tok_per_s;
    double tg_peak_tok_per_s;
    double tg_eff_gbps_p50;
    double tg_eff_gbps_peak;
} MetalLMBenchResult;

typedef struct MetalLMTelemetry {
    uint32_t turn_index;
    uint32_t token_index;
    uint32_t kv_used_tokens;
    uint32_t kv_max_ctx;
    uint32_t prompt_tokens;
    uint32_t cached_prefix_tokens;
    uint32_t prefill_tokens;
    double ttft_ms;
    double prefill_ms;
    double prefill_tok_per_s;
    double last_token_wall_ms;
    double last_token_gpu_ms;
    double inst_tok_per_s;
    double avg_tok_per_s;
    double peak_tok_per_s;
    double gpu_min_ms;
    double gpu_p50_ms;
    double gpu_p90_ms;
    double inst_eff_gbps;
    uint64_t weight_bytes;
    uint64_t kv_bytes;
    uint64_t metal_allocated_bytes;
    uint64_t metal_max_working_set_bytes;
    uint64_t process_footprint_bytes;
    uint64_t total_tokens_generated;
    uint64_t total_cached_prefix_tokens;
    uint64_t total_prompt_tokens;
} MetalLMTelemetry;

// Streaming callback: return non-zero to continue, 0 to cancel generation.
typedef int (*metal_lm_token_cb)(const char* text,
                               size_t text_len,
                               uint32_t token_id,
                               void* user_data);

// Live telemetry callback emitted after prefill and on every decode step.
typedef void (*metal_lm_telemetry_cb)(const MetalLMTelemetry* telemetry, void* user_data);

// Returns thread-local last error message (empty string if none).
METAL_LM_API const char* metal_lm_last_error(void);

// Queries Apple Silicon Metal GPU capabilities without loading a model.
METAL_LM_API int metal_lm_get_device_info(MetalLMDeviceInfo* out_info);

// Engine lifecycle
METAL_LM_API MetalLMEngine* metal_lm_engine_load(const char* model_dir);
METAL_LM_API void metal_lm_engine_free(MetalLMEngine* engine);
METAL_LM_API int metal_lm_engine_get_info(const MetalLMEngine* engine, MetalLMEngineInfo* out_info);

// Formats a chat conversation using the model's detected template.
// Writes NUL-terminated string into `out_buf` if `out_cap` is large enough.
// Returns required byte length (excluding NUL), or -1 on error.
METAL_LM_API int64_t metal_lm_engine_format_chat(const MetalLMEngine* engine,
                                             const MetalLMChatMessage* messages,
                                             size_t num_messages,
                                             int32_t add_generation_prompt,
                                             char* out_buf,
                                             size_t out_cap);

// Encodes UTF-8 text using the engine's native tokenizer.
// Writes token IDs into `out_ids` if `out_cap` is large enough.
// Returns required token count, or -1 on error.
METAL_LM_API int64_t metal_lm_engine_encode(const MetalLMEngine* engine,
                                        const char* text,
                                        int32_t parse_special,
                                        uint32_t* out_ids,
                                        size_t out_cap);

// Runs warmup + prefill + decode benchmark on the loaded engine.
METAL_LM_API int metal_lm_engine_benchmark(MetalLMEngine* engine,
                                       uint32_t pp_tokens,
                                       uint32_t tg_tokens,
                                       uint32_t max_ctx,
                                       MetalLMBenchResult* out_result);

// Session lifecycle (stateful KV cache with automatic prefix reuse)
METAL_LM_API MetalLMSession* metal_lm_session_create(MetalLMEngine* engine, uint32_t max_ctx);
METAL_LM_API void metal_lm_session_free(MetalLMSession* session);
METAL_LM_API void metal_lm_session_reset(MetalLMSession* session);
// Thread-safe cooperative cancellation for an in-flight generation or prefill.
METAL_LM_API void metal_lm_session_cancel(MetalLMSession* session);
METAL_LM_API uint32_t metal_lm_session_cached_tokens(const MetalLMSession* session);
METAL_LM_API uint64_t metal_lm_session_kv_bytes(const MetalLMSession* session);

// Populates default MetalLMGenOptions.
METAL_LM_API void metal_lm_gen_options_default(MetalLMGenOptions* out_opts);

// Generates from a prompt string, streaming decoded UTF-8 chunks to `cb`.
// Returns 0 on success, -1 on error (check metal_lm_last_error()).
METAL_LM_API int metal_lm_session_generate(MetalLMSession* session,
                                       const char* prompt,
                                       const MetalLMGenOptions* options,
                                       metal_lm_token_cb cb,
                                       void* user_data,
                                       MetalLMGenStats* out_stats);

// Generates with an optional live telemetry callback (emitted after prefill and every decode step).
METAL_LM_API int metal_lm_session_generate_ex(MetalLMSession* session,
                                          const char* prompt,
                                          const MetalLMGenOptions* options,
                                          metal_lm_token_cb cb,
                                          metal_lm_telemetry_cb telemetry_cb,
                                          void* user_data,
                                          MetalLMGenStats* out_stats);

// Generates from a multimodal prompt + images (e.g. Inkling-2-Mini vision tower).
// Accepts `<|content_image|>`, `<|content_image|><|unused_200054|>`, or pre-expanded
// `<|unused_200054|>` placeholders matching `num_images`.
METAL_LM_API int metal_lm_session_generate_mm(MetalLMSession* session,
                                          const char* prompt,
                                          const MetalLMImage* images,
                                          size_t num_images,
                                          const MetalLMGenOptions* options,
                                          metal_lm_token_cb cb,
                                          metal_lm_telemetry_cb telemetry_cb,
                                          void* user_data,
                                          MetalLMGenStats* out_stats);

// Runs a single forward pass on `token_ids` and writes FP32 logits for `candidate_ids`
// at the final token position into `out_scores`. Useful for bidirectional decision models.
METAL_LM_API int metal_lm_session_score_candidates(MetalLMSession* session,
                                               const uint32_t* token_ids,
                                               size_t num_tokens,
                                               const uint32_t* candidate_ids,
                                               size_t num_candidates,
                                               float* out_scores,
                                               double* out_wall_ms,
                                               double* out_gpu_ms);

// Queries current session telemetry (KV cache, live Metal GPU memory, process physical footprint).
METAL_LM_API int metal_lm_session_get_telemetry(const MetalLMSession* session,
                                            MetalLMTelemetry* out_telemetry);

// Quantization progress callback emitted after each streamed tensor.
typedef void (*metal_lm_quantize_progress_cb)(uint64_t done_tensors,
                                            uint64_t total_tensors,
                                            uint64_t bytes_written,
                                            const char* tensor_name,
                                            void* user_data);

// Quantizes a BF16/FP16 HuggingFace model directory to MLX-compatible affine group Q4/Q8.
// `out_result` may be NULL. Returns 0 on success, -1 on error.
METAL_LM_API int metal_lm_quantize_model(const char* input_dir,
                                     const char* output_dir,
                                     uint32_t bits,
                                     uint32_t group_size,
                                     int32_t quantize_embeddings,
                                     MetalLMQuantizeResult* out_result);

// Two-pass out-of-core streaming quantizer with configurable shard cap and progress callback.
// `max_shard_bytes == 0` uses default 4 GiB sharding.
METAL_LM_API int metal_lm_quantize_model_ex(const char* input_dir,
                                        const char* output_dir,
                                        uint32_t bits,
                                        uint32_t group_size,
                                        int32_t quantize_embeddings,
                                        uint64_t max_shard_bytes,
                                        metal_lm_quantize_progress_cb progress_cb,
                                        void* user_data,
                                        MetalLMQuantizeResult* out_result);

#ifdef __cplusplus
} // extern "C"
#endif
