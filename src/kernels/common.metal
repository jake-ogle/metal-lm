#include <metal_stdlib>
using namespace metal;

struct GemvParams {
    uint N;
    uint K;
    uint has_bias;
};

struct QkvGemvParams {
    uint q_dim;
    uint kv_dim;
    uint K;
    uint has_q_bias;
    uint has_k_bias;
    uint has_v_bias;
};

struct GemmParams {
    uint M;
    uint N;
    uint K;
    uint has_bias;
};

struct RmsNormParams {
    uint rows;
    uint hidden_size;
    float eps;
};

struct RopeParams {
    uint seq_len;
    uint num_heads;
    uint head_dim;
    uint pos_offset;
};

struct RopeKvParams {
    uint seq_len;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint max_seq_len;
    uint pos_offset;
    float rope_mscale;
    float attn_scale_beta;
    uint orig_max_pos;
};

struct KvAppendParams {
    uint seq_len;
    uint num_kv_heads;
    uint head_dim;
    uint max_seq_len;
    uint pos_offset;
};

struct AttentionParams {
    uint seq_len;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint max_seq_len;
    uint pos_offset;
    float scale;
    uint is_causal;
};

struct AttentionSplitParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint max_seq_len;
    uint kv_len;
    uint num_splits;
    float scale;
};

struct QuantGemvParams {
    uint N;
    uint K;
    uint group_size;
    uint has_bias;
};

struct QuantQkvGemvParams {
    uint q_dim;
    uint kv_dim;
    uint K;
    uint group_size;
    uint has_q_bias;
    uint has_k_bias;
    uint has_v_bias;
};

struct QuantGemmParams {
    uint M;
    uint N;
    uint K;
    uint group_size;
    uint has_bias;
};

struct QuantEmbedParams {
    uint hidden_size;
    uint group_size;
};
