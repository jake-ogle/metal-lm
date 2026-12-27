#pragma once

#include "metal_lm/config.h"
#include "metal_lm/model.h"
#include "metal_lm/safetensors.h"
#include "metal_lm/tensor.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace metal_lm::metal {
class Buffer;
class ComputeEncoder;
class ComputePipeline;
class Device;
class ShaderRegistry;
}

namespace metal_lm {

struct Inkling2VisionConfig {
    uint32_t hidden_size = 1024;
    uint32_t num_hidden_layers = 23;
    uint32_t num_attention_heads = 16;
    uint32_t intermediate_size = 4096; // hidden_size * mlp_ratio
    uint32_t projection_hidden_dim = 4096;
    uint32_t text_hidden_size = 2304;
    uint32_t patch_size = 20;
    uint32_t spatial_merge_size = 2;
    uint32_t posemb_grid_size = 32;
    float layer_norm_eps = 1e-5f;
    float rope_theta = 10000.0f;

    uint32_t head_dim() const noexcept {
        return num_attention_heads ? (hidden_size / num_attention_heads) : 0u;
    }
    uint32_t tile_size() const noexcept { return patch_size * spatial_merge_size; }
    uint32_t patch_dim() const noexcept { return patch_size * patch_size * 3u; }
    uint32_t merge_dim() const noexcept {
        return spatial_merge_size * spatial_merge_size * hidden_size;
    }
};

struct ImageInput {
    const uint8_t* data = nullptr; // encoded PNG/JPEG/WebP/... OR raw RGB8 when width>0 && height>0
    size_t data_len = 0;
    std::string path;              // used when data == nullptr
    uint32_t width = 0;            // 0 => decode via ImageIO
    uint32_t height = 0;           // >0 => raw packed RGB8 [height, width, 3]
};

struct PreprocessedImage {
    uint32_t rows = 0;             // ceil(H / tile_size)
    uint32_t cols = 0;             // ceil(W / tile_size)
    uint32_t orig_width = 0;
    uint32_t orig_height = 0;
    std::vector<uint16_t> patches_bf16; // [rows * cols * 4, patch_dim] block-major 2x2

    uint32_t num_image_tokens() const noexcept { return rows * cols; }
    uint32_t num_patches() const noexcept { return rows * cols * 4u; }
};

struct Inkling2Config {
    std::string model_type = "inkling2_loop";
    std::string architecture = "Inkling2LoopForConditionalGeneration";

    uint32_t vocab_size = 201024;
    uint32_t unpadded_vocab_size = 200058;
    uint32_t hidden_size = 2304;
    uint32_t num_hidden_layers = 24;
    uint32_t num_attention_heads = 24;
    uint32_t num_key_value_heads = 8;
    uint32_t head_dim = 128;
    uint32_t d_rel = 16;
    uint32_t rel_extent = 1024;
    uint32_t sliding_window_size = 1024;
    uint32_t sconv_kernel_size = 4;
    uint32_t n_layers_per_attn_res_block = 6;
    uint32_t n_routed_experts = 128;
    uint32_t num_experts_per_tok = 8;
    uint32_t intermediate_size = 1152;
    uint32_t max_position_embeddings = 1048576;

    uint32_t log_scaling_n_floor = 8192;
    float log_scaling_alpha = 0.1f;
    float rms_norm_eps = 1e-6f;
    float qk_l2_clip_threshold = 22.627416997969522f; // 16 * sqrt(2)
    float rel_l2_clip_threshold = 8.0f;
    float mlp_gate_softcap = 4.0f;
    float mlp_up_softcap = 25.0f;
    float route_scale = 8.0f;
    float final_logit_softcapping = 30.0f;

    uint32_t loop_start = 6;
    uint32_t loop_end = 18;
    uint32_t loop_num_passes = 3;
    uint32_t loop_gate_rank = 64;

    std::vector<bool> layer_is_local;
    std::vector<int32_t> eos_token_ids = {200006};
    int32_t bos_token_id = -1;
    uint32_t image_token_id = 200054;
    uint32_t content_image_token_id = 200005;
    DType dtype = DType::BF16;
    std::string format; // e.g. "nvfp4-q4g64-q8g64" or ""
    Inkling2VisionConfig vision;

    uint32_t q_dim() const noexcept { return num_attention_heads * head_dim; }
    uint32_t kv_dim() const noexcept { return num_key_value_heads * head_dim; }
    uint32_t rel_dim() const noexcept { return num_attention_heads * d_rel; }
    uint32_t gqa_ratio() const noexcept {
        return num_key_value_heads ? (num_attention_heads / num_key_value_heads) : 1u;
    }
    uint32_t num_loop_layers() const noexcept {
        return (loop_end > loop_start) ? (loop_end - loop_start) : 0u;
    }
    uint32_t num_logical_layers() const noexcept {
        const uint32_t extra =
            (loop_num_passes > 1u) ? (loop_num_passes - 1u) * num_loop_layers() : 0u;
        return num_hidden_layers + extra;
    }
    bool is_local_layer(uint32_t phys_layer) const noexcept {
        if (phys_layer < layer_is_local.size()) return layer_is_local[phys_layer];
        if (n_layers_per_attn_res_block == 0u) return false;
        return ((phys_layer + 1u) % n_layers_per_attn_res_block) != 0u;
    }
    bool is_loop_layer(uint32_t phys_layer) const noexcept {
        return loop_num_passes > 1u && phys_layer >= loop_start && phys_layer < loop_end;
    }
    bool is_block_boundary(uint32_t phys_layer) const noexcept {
        return n_layers_per_attn_res_block > 0u &&
               (phys_layer % n_layers_per_attn_res_block) == 0u;
    }
    uint32_t logical_slot(uint32_t phys_layer, uint32_t pass_idx) const noexcept {
        if (pass_idx == 0u) return phys_layer;
        return num_hidden_layers + (pass_idx - 1u) * num_loop_layers() +
               (phys_layer - loop_start);
    }
    uint32_t max_attn_res_blocks() const noexcept {
        if (n_layers_per_attn_res_block == 0u) return 1u;
        return (num_hidden_layers + n_layers_per_attn_res_block - 1u) /
               n_layers_per_attn_res_block;
    }
    uint32_t num_pre_loop_blocks() const noexcept {
        uint32_t n = 0;
        for (uint32_t l = 0; l < loop_start && l < num_hidden_layers; ++l) {
            if (is_block_boundary(l)) ++n;
        }
        return n;
    }

    ModelConfig to_model_config() const;

    static bool is_inkling2_config(const std::filesystem::path& config_path);
    static Inkling2Config load_from_file(const std::filesystem::path& config_path);
    static Inkling2Config load_from_dir(const std::filesystem::path& model_dir);
};

// Decoupled 48-slot cache for Inkling-2-Mini:
//   - Sliding-window slots (40/48) use a fixed-capacity ring buffer (min(max_seq_len, window)).
//   - Full-attention slots (8/48) allocate full max_seq_len capacity.
//   - Each logical slot holds 4 FP32 short-conv state buffers:
//       conv_idx 0 = k_sconv (kv_dim), 1 = v_sconv (kv_dim),
//       2 = attn_sconv (hidden_size), 3 = mlp_sconv (hidden_size).
class Inkling2Cache {
public:
    Inkling2Cache(const metal::Device& device, const Inkling2Config& config, uint32_t max_seq_len);
    ~Inkling2Cache();

    Inkling2Cache(const Inkling2Cache&) = delete;
    Inkling2Cache& operator=(const Inkling2Cache&) = delete;
    Inkling2Cache(Inkling2Cache&&) noexcept;
    Inkling2Cache& operator=(Inkling2Cache&&) noexcept;

    uint32_t seq_len() const noexcept { return seq_len_; }
    uint32_t max_seq_len() const noexcept { return max_seq_len_; }
    uint32_t num_slots() const noexcept { return num_slots_; }

    void reset() noexcept;
    void advance(uint32_t delta) noexcept { seq_len_ += delta; }

    size_t memory_bytes() const noexcept { return kv_bytes_ + conv_bytes_; }
    size_t kv_bytes() const noexcept { return kv_bytes_; }
    size_t conv_bytes() const noexcept { return conv_bytes_; }

    uint32_t slot_capacity(uint32_t slot) const;
    bool slot_is_ring(uint32_t slot) const;

    const metal::Buffer& k_buffer(uint32_t slot) const;
    const metal::Buffer& v_buffer(uint32_t slot) const;
    // conv_idx: 0=k, 1=v, 2=attn, 3=mlp
    const metal::Buffer& conv_state(uint32_t slot, uint32_t conv_idx) const;

private:
    struct SlotBuffers;
    std::vector<SlotBuffers> slots_;
    uint32_t num_slots_ = 0;
    uint32_t max_seq_len_ = 0;
    uint32_t seq_len_ = 0;
    size_t kv_bytes_ = 0;
    size_t conv_bytes_ = 0;
};

// Metal-first execution engine for thinkingmachines/Inkling-2-Mini (inkling2_loop).
// Supports mixed native NVFP4 (L0-19 experts) + affine Q4_G64 (L20-23 experts) +
// affine Q8_G64 or dense BF16 linear/embedding projections with FP32 accumulation.
class Inkling2Model {
public:
    static std::unique_ptr<Inkling2Model> load(const metal::Device& device,
                                               metal::ShaderRegistry& shaders,
                                               const std::filesystem::path& model_dir);

    ~Inkling2Model();
    Inkling2Model(const Inkling2Model&) = delete;
    Inkling2Model& operator=(const Inkling2Model&) = delete;

    const Inkling2Config& config() const noexcept { return config_; }
    const Inkling2VisionConfig& vision_config() const noexcept { return config_.vision; }
    bool has_vision() const noexcept { return has_vision_; }
    size_t weight_bytes() const noexcept { return weights_.total_mapped_bytes(); }

    Inkling2Cache create_cache(uint32_t max_seq_len) const;

    // Exact Inkling-2 preprocessing (ImageIO decode + EXIF + 8x8 checkerboard alpha +
    // right/bottom -1.0 pad to 40x40 multiples + block-major 20x20 patchify).
    static PreprocessedImage preprocess_image(const ImageInput& image,
                                              const Inkling2VisionConfig& vc);
    static std::vector<uint16_t> resample_pos_embed(const uint16_t* pos_emb,
                                                    uint32_t side,
                                                    uint32_t dim,
                                                    uint32_t grid_h,
                                                    uint32_t grid_w);

    // Runs the ViT vision tower for one image and returns [rows*cols, hidden_size] BF16.
    std::vector<uint16_t> encode_image(const ImageInput& image) const;
    std::vector<uint16_t> encode_preprocessed_image(const PreprocessedImage& pre) const;

    ForwardStats forward(std::span<const uint32_t> token_ids,
                         Inkling2Cache& cache,
                         const std::function<bool()>& should_cancel = {});

    // Multimodal forward: `vis_embeds` holds [total_vis_tokens, H] BF16 and `vis_row_idx`
    // has length `token_ids.size()` with -1 for text positions or [0..total_vis_tokens) to
    // splice immediately AFTER embed_norm (bypassing embed_norm).
    ForwardStats forward_mm(std::span<const uint32_t> token_ids,
                            const metal::Buffer* vis_embeds,
                            std::span<const int32_t> vis_row_idx,
                            Inkling2Cache& cache,
                            const std::function<bool()>& should_cancel = {});

    // Convenience: encodes `images` into a GPU buffer once and runs forward_mm.
    ForwardStats forward_with_images(std::span<const uint32_t> token_ids,
                                     std::span<const PreprocessedImage> images,
                                     std::span<const int32_t> vis_row_idx,
                                     Inkling2Cache& cache,
                                     const std::function<bool()>& should_cancel = {});

    ForwardStats forward_token(uint32_t token_id, Inkling2Cache& cache) {
        return forward(std::span<const uint32_t>(&token_id, 1), cache);
    }

    // Valid after forward(). Length == config().unpadded_vocab_size.
    std::span<const float> logits() const noexcept;

private:
    enum class ExpertFormat : uint8_t {
        NVFP4 = 0,
        Q4_G64 = 1,
    };

    struct ExpertWeights {
        ExpertFormat format = ExpertFormat::NVFP4;
        uint32_t group_size = 16;
        TensorView w13_weight;
        TensorView w13_scales;
        TensorView w13_biases;            // Q4_G64 only
        TensorView w13_amax;              // NVFP4 only
        TensorView w13_outer_scale_denom; // NVFP4 only
        TensorView w2_weight;
        TensorView w2_scales;
        TensorView w2_biases;             // Q4_G64 only
        TensorView w2_amax;               // NVFP4 only
        TensorView w2_outer_scale_denom;  // NVFP4 only
    };

    struct StaticSconvWeights {
        TensorView weight; // BF16 [C, 1, k]
    };

    struct DynamicSconvWeights {
        TensorView static_w;    // BF16 [k, C]
        TensorView weight_proj; // BF16 [num_kv_heads * k, H]
    };

    struct MessageGateWeights {
        QuantLinearWeight down_proj;   // [gate_rank, 2*H]
        QuantLinearWeight forget_proj; // [H, gate_rank]
        QuantLinearWeight gain_proj;   // [H, gate_rank]
    };

    struct LayerWeights {
        bool is_local = true;
        bool is_loop = false;
        bool is_block_boundary = false;

        // Norms (BF16 [H])
        TensorView attn_norm;    // sliding layers
        TensorView q_input_norm; // full layers
        TensorView k_input_norm; // full layers
        TensorView v_input_norm; // full layers
        TensorView mlp_norm;

        // attn_res queries (F32)
        TensorView attn_res_q; // valid for layer_idx > 0: [H] (sliding) or [3, H] (full)
        TensorView mlp_res_q;  // [H]

        // Attention projections (Q8_G64 or BF16)
        QuantLinearWeight wq_du;
        QuantLinearWeight wk_dv;
        QuantLinearWeight wv_dv;
        QuantLinearWeight wo_ud;
        QuantLinearWeight gate_attn;
        QuantLinearWeight wr_du;
        TensorView attn_sink_proj;  // BF16 [num_heads, H]
        TensorView rel_logits_proj; // BF16 [d_rel, rel_extent]
        TensorView q_l2_clip_scale; // BF16 [num_heads, head_dim]
        TensorView rel_l2_clip_scale; // BF16 [num_heads, d_rel]

        // Short convolutions (BF16)
        StaticSconvWeights k_sconv_static;
        StaticSconvWeights v_sconv_static;
        DynamicSconvWeights k_sconv_dyn;
        DynamicSconvWeights v_sconv_dyn;
        StaticSconvWeights attn_sconv;
        StaticSconvWeights mlp_sconv;

        // Loop message gates (is_loop == true only)
        MessageGateWeights msg_q;
        MessageGateWeights msg_k;
        MessageGateWeights msg_v;
        MessageGateWeights msg_mlp;

        // Sparse MoE MLP
        TensorView router_weight; // BF16 [E, H]
        TensorView router_bias;   // F32 [E]
        ExpertWeights experts;
    };

    struct VisionLayerWeights {
        TensorView ln_1_w;
        TensorView ln_1_b;
        TensorView q_w, q_b;
        TensorView k_w, k_b;
        TensorView v_w, v_b;
        TensorView out_w, out_b;
        TensorView ls_1_gamma;
        TensorView ln_2_w;
        TensorView ln_2_b;
        TensorView fc1_w, fc1_b;
        TensorView fc2_w, fc2_b;
        TensorView ls_2_gamma;
    };

    struct VisionWeights {
        TensorView patch_embedding;        // BF16 [D, 1200]
        TensorView position_embedding;     // BF16 [side*side, D]
        TensorView class_embedding;        // BF16 [D]
        TensorView cls_position_embedding; // BF16 [D]
        TensorView ln_pre_w;
        TensorView ln_pre_b;
        std::vector<VisionLayerWeights> layers;
        TensorView proj_in;                // BF16 [proj_hidden, 4*D]
        TensorView proj_out;               // BF16 [text_H, proj_hidden]
    };

    struct Pipelines;
    struct Scratchpad;

    Inkling2Model(const metal::Device& device,
                  metal::ShaderRegistry& shaders,
                  Inkling2Config config,
                  SafetensorsModel weights);

    QuantLinearWeight load_linear_weight(const std::string& weight_name,
                                         const std::string& sb_prefix,
                                         uint32_t expected_N,
                                         uint32_t expected_K);
    ExpertWeights load_expert_weights(const std::string& pfx, uint32_t layer_idx);
    void init_weights();
    void init_vision_weights();
    void init_pipelines();
    void ensure_scratch(uint32_t seq_len);
    void encode_vision_into(const PreprocessedImage& pre,
                            metal::Buffer& dst_buf,
                            size_t dst_row_offset) const;

    void encode_embedding(metal::ComputeEncoder& enc, uint32_t T) const;
    void encode_linear(metal::ComputeEncoder& enc,
                       const metal::Buffer& X_buf,
                       size_t X_off,
                       const QuantLinearWeight& W,
                       const metal::Buffer& Y_buf,
                       size_t Y_off,
                       uint32_t M,
                       uint32_t N,
                       uint32_t K,
                       bool out_f32) const;
    void encode_rmsnorm(metal::ComputeEncoder& enc,
                        const metal::Buffer& x_buf,
                        size_t x_off,
                        const TensorView& w,
                        const metal::Buffer& out_buf,
                        size_t out_off,
                        uint32_t rows) const;
    void encode_attn_res(metal::ComputeEncoder& enc,
                         const metal::Buffer& block_states,
                         uint32_t num_blocks,
                         const metal::Buffer& partial,
                         size_t partial_off,
                         const metal::Buffer& query_f32,
                         size_t query_off,
                         uint32_t num_queries,
                         const metal::Buffer& out_buf,
                         uint32_t T) const;
    void encode_message_gate(metal::ComputeEncoder& enc,
                             const MessageGateWeights& mg,
                             const metal::Buffer& h_buf,
                             const metal::Buffer& msg_buf,
                             size_t msg_off,
                             const metal::Buffer& out_buf,
                             uint32_t T) const;
    void encode_sconv_static(metal::ComputeEncoder& enc,
                             const metal::Buffer& x_buf,
                             const TensorView& w,
                             const metal::Buffer& state_buf,
                             const metal::Buffer& out_buf,
                             uint32_t T,
                             uint32_t C) const;
    void encode_sconv_dynamic(metal::ComputeEncoder& enc,
                              const metal::Buffer& x_buf,
                              const metal::Buffer& dyn_in_buf,
                              const DynamicSconvWeights& sw,
                              const metal::Buffer& state_buf,
                              const metal::Buffer& out_buf,
                              uint32_t T,
                              uint32_t C) const;
    void encode_layer(metal::ComputeEncoder& enc,
                      uint32_t phys_layer,
                      uint32_t slot,
                      bool has_messages,
                      uint32_t loop_layer_idx,
                      uint32_t num_blocks,
                      uint32_t T,
                      uint32_t pos_offset,
                      Inkling2Cache& cache) const;
    void encode_moe(metal::ComputeEncoder& enc,
                    const LayerWeights& lw,
                    uint32_t T) const;

    ForwardStats forward_chunk(std::span<const uint32_t> chunk,
                               const metal::Buffer* vis_embeds,
                               std::span<const int32_t> vis_row_idx_chunk,
                               Inkling2Cache& cache,
                               bool compute_logits);

    const metal::Device& device_;
    metal::ShaderRegistry& shaders_;
    Inkling2Config config_;
    SafetensorsModel weights_;
    bool has_vision_ = false;
    VisionWeights vision_;

    QuantLinearWeight embed_tokens_;
    TensorView embed_norm_;
    TensorView final_norm_;
    QuantLinearWeight unembed_; // sliced to [unpadded_vocab_size, hidden_size]
    TensorView output_res_q_;   // F32 [hidden_size]

    std::unique_ptr<metal::Buffer> message_queries_buf_; // F32 [num_loop_layers, 4, hidden_size]
    std::vector<LayerWeights> layers_;
    std::unique_ptr<metal::Buffer> dummy_bias_buf_;
    std::unique_ptr<metal::Buffer> logits_buf_;
    std::unique_ptr<Pipelines> pso_;
    std::unique_ptr<Scratchpad> scratch_;
};

} // namespace metal_lm
