#pragma once

#include "common.h"

#include <cstdint>

namespace cascade {
namespace kernels {

// Step 3 scaffold probe: verifies CUDA sm_86 kernel launch succeeds.
int scaffold_ping();

// Linear / GEMM wrappers (kernels/linear.cu)
void linear_bf16(cublasHandle_t handle, const bf16_t* x, const bf16_t* w, bf16_t* y, int T, int N, int K);
void linear_bf16_ldc(cublasHandle_t handle, const bf16_t* x, const bf16_t* w, bf16_t* y, int T, int N, int K, int ldc);
void linear_bf16_to_f32(cublasHandle_t handle, const bf16_t* x, const bf16_t* w, float* y, int T, int N, int K);
void linear_f32(cublasHandle_t handle, const float* x, const float* w, float* y, int T, int N, int K);
void linear_f32_ldc(cublasHandle_t handle, const float* x, const float* w, float* y, int T, int N, int K, int ldc);
void gemv_bf16_sm86(const bf16_t* x, const bf16_t* w, bf16_t* y, int N, int K,
                    bool fuse_relu2 = false, const bf16_t* residual = nullptr, cudaStream_t stream = nullptr);
void gemv_bf16_to_f32_sm86(const bf16_t* x, const bf16_t* w, float* y, int N, int K, cudaStream_t stream = nullptr);
void gemv_bf16_f32w_to_f32_sm86(const bf16_t* x_bf16, const float* w_f32, float* y_f32,
                                int N, int K, cudaStream_t stream = nullptr);
// Batched B<=5 verify variants with IDENTICAL per-row FP32 reduction order to T=1 (Slice E)
void gemv_bf16_batched_sm86(const bf16_t* x, const bf16_t* w, bf16_t* y, int B, int N, int K,
                            bool fuse_relu2 = false, const bf16_t* residual = nullptr, cudaStream_t stream = nullptr);
void gemv_bf16_to_f32_batched_sm86(const bf16_t* x, const bf16_t* w, float* y, int B, int N, int K,
                                   cudaStream_t stream = nullptr);
void gemv_bf16_f32w_to_f32_batched_sm86(const bf16_t* x_bf16, const float* w_f32, float* y_f32,
                                        int B, int N, int K, cudaStream_t stream = nullptr);

// Custom sm_86 IQ4_NL_SOA32 dequant GEMV & prefill dequantizer (kernels/iq4_nl.cu)
struct MultiIq4ExpertBatch {
    const uint8_t* qs[6];
    const uint16_t* scales[6];
    const bf16_t* x[6]; // per-expert input vector [K] (may all point to same x for up_proj)
    bf16_t* y[6];       // per-expert output vector [N]
    int count;
};

// Batched unique-expert group for Slice E B<=5 verify (reads each cached expert weight ONCE across m<=5 active tokens)
struct MultiIq4BatchedGroup {
    const uint8_t* qs[30];
    const uint16_t* scales[30];
    const bf16_t* x_base;
    bf16_t* y_base;
    uint8_t in_slot[30][5];
    uint8_t out_slot[30][5];
    uint8_t m_count[30];
    int count;
};

void gemv_iq4_nl_bf16(const bf16_t* x, const uint8_t* qs, const uint16_t* scales_u16,
                      bf16_t* y, int M, int N, int K,
                      bool fuse_relu2 = false, cudaStream_t stream = nullptr,
                      const bf16_t* residual = nullptr);
void gemv_iq4_nl_qkv_bf16(const bf16_t* x,
                          const uint8_t* q_qs, const uint16_t* q_sc, bf16_t* q_y, int N_q,
                          const uint8_t* k_qs, const uint16_t* k_sc, bf16_t* k_y, int N_k,
                          const uint8_t* v_qs, const uint16_t* v_sc, bf16_t* v_y, int N_v,
                          int K, cudaStream_t stream = nullptr);
void gemv_iq4_nl_multi_bf16(const MultiIq4ExpertBatch& batch, int N, int K,
                            bool fuse_relu2 = false, cudaStream_t stream = nullptr);
// Batched B<=5 IQ4_NL verify variants (exact T=1 reduction order, 1x weight read across B tokens)
void gemv_iq4_nl_batched_bf16(const bf16_t* x, const uint8_t* qs, const uint16_t* scales_u16,
                              bf16_t* y, int B, int N, int K,
                              bool fuse_relu2 = false, cudaStream_t stream = nullptr,
                              const bf16_t* residual = nullptr);
void gemv_iq4_nl_qkv_batched_bf16(const bf16_t* x,
                                  const uint8_t* q_qs, const uint16_t* q_sc, bf16_t* q_y, int N_q,
                                  const uint8_t* k_qs, const uint16_t* k_sc, bf16_t* k_y, int N_k,
                                  const uint8_t* v_qs, const uint16_t* v_sc, bf16_t* v_y, int N_v,
                                  int B, int K, cudaStream_t stream = nullptr);
void gemv_iq4_nl_multi_batched_bf16(const MultiIq4BatchedGroup& group, int N, int K,
                                    bool fuse_relu2 = false, cudaStream_t stream = nullptr);
void dequant_iq4_nl_to_f32(const uint8_t* qs, const uint16_t* scales_u16,
                           float* out, int N, int K, cudaStream_t stream = nullptr);
void dequant_iq4_nl_to_bf16(const uint8_t* qs, const uint16_t* scales_u16,
                            bf16_t* out, int N, int K, cudaStream_t stream = nullptr,
                            bool streaming_ldcs = true);

// Custom sm_86 Q8_0_SOA32 dequant GEMV (T=1 lm_head -> FP32, Mamba -> BF16 + fused BF16 dt tail) & prefill dequantizers (kernels/iq4_nl.cu)
void init_iq4_q8_kernels();
void gemv_q8_0_to_f32_sm86(const bf16_t* x, const int8_t* qs, const uint16_t* scales_u16,
                           float* y, int N, int K, cudaStream_t stream = nullptr);
void gemv_q8_0_to_bf16_sm86(const bf16_t* x, const int8_t* qs, const uint16_t* scales_u16,
                            bf16_t* y, int N, int K, const bf16_t* residual = nullptr, cudaStream_t stream = nullptr);
void gemv_q8_0_with_bf16_tail_to_bf16_sm86(const bf16_t* x,
                                           const int8_t* qs, const uint16_t* scales_u16, int N_q8,
                                           const bf16_t* tail_bf16, int N_tail,
                                           bf16_t* y, int K, cudaStream_t stream = nullptr);
// Batched B<=5 Q8_0_SOA32 verify variants (exact T=1 reduction order, 1x weight read across B tokens)
void gemv_q8_0_to_f32_batched_sm86(const bf16_t* x, const int8_t* qs, const uint16_t* scales_u16,
                                   float* y, int B, int N, int K, cudaStream_t stream = nullptr);
void gemv_q8_0_to_bf16_batched_sm86(const bf16_t* x, const int8_t* qs, const uint16_t* scales_u16,
                                    bf16_t* y, int B, int N, int K, const bf16_t* residual = nullptr, cudaStream_t stream = nullptr);
void gemv_q8_0_with_bf16_tail_to_bf16_batched_sm86(const bf16_t* x,
                                                   const int8_t* qs, const uint16_t* scales_u16, int N_q8,
                                                   const bf16_t* tail_bf16, int N_tail,
                                                   bf16_t* y, int B, int K, cudaStream_t stream = nullptr);
void dequant_q8_0_to_f32(const int8_t* qs, const uint16_t* scales_u16,
                         float* out, int N, int K, cudaStream_t stream = nullptr);
void dequant_q8_0_to_bf16(const int8_t* qs, const uint16_t* scales_u16,
                          bf16_t* out, int N, int K, cudaStream_t stream = nullptr);

// Elementwise, Embedding, Argmax & RMSNorm kernels (kernels/rmsnorm.cu)
void embedding_lookup_bf16(const bf16_t* table, const int32_t* token_ids, bf16_t* out,
                           int T, int hidden_size, cudaStream_t stream = nullptr);
void rms_norm_bf16(const bf16_t* x, const float* w, bf16_t* out,
                   int T, int hidden_size, float eps, cudaStream_t stream = nullptr);
void add_residual_bf16(const bf16_t* a, const bf16_t* b, bf16_t* out,
                       int64_t n, cudaStream_t stream = nullptr);
void cast_bf16_to_f32(const bf16_t* in, float* out, int64_t n, cudaStream_t stream = nullptr);
void cast_f32_to_bf16(const float* in, bf16_t* out, int64_t n, cudaStream_t stream = nullptr);
void argmax_f32(const float* logits, int n, float* d_block_vals, int32_t* d_block_idx,
                int32_t* d_out_idx, cudaStream_t stream = nullptr,
                unsigned long long* d_nonfinite_count = nullptr);
void argmax_f32_batched(const float* logits, int B, int n, float* d_block_vals, int32_t* d_block_idx,
                        int32_t* d_out_idx, cudaStream_t stream = nullptr,
                        unsigned long long* d_nonfinite_count = nullptr);

// Attention kernels (kernels/attention.cu)
void init_attention_kernels();
void kv_cache_append_bf16(const bf16_t* k_in, const bf16_t* v_in,
                          bf16_t* k_cache, bf16_t* v_cache,
                          int T, int past_len, int max_seq_len, int n_kv_heads, int head_dim,
                          cudaStream_t stream = nullptr);
void gqa_causal_attention_bf16(const bf16_t* q, const bf16_t* k_cache, const bf16_t* v_cache,
                               bf16_t* out, int T, int past_len, int max_seq_len,
                               int n_q_heads, int n_kv_heads, int head_dim, float scale,
                               cudaStream_t stream = nullptr);
void gqa_causal_attention_ref_bf16(const bf16_t* q, const bf16_t* k_cache, const bf16_t* v_cache,
                                   bf16_t* out, int T, int past_len, int max_seq_len,
                                   int n_q_heads, int n_kv_heads, int head_dim, float scale,
                                   cudaStream_t stream = nullptr);
// Graph-capturable T=1 decode variants reading past_len from device memory (*d_past_len).
void kv_cache_append_decode_bf16(const bf16_t* k_in, const bf16_t* v_in,
                                 bf16_t* k_cache, bf16_t* v_cache,
                                 const int32_t* d_past_len, int max_seq_len,
                                 int n_kv_heads, int head_dim, cudaStream_t stream = nullptr);
void gqa_flash_decode_bf16(const bf16_t* q, const bf16_t* k_cache, const bf16_t* v_cache,
                           bf16_t* out, const int32_t* d_past_len, int max_seq_len,
                           int n_q_heads, int n_kv_heads, int head_dim, float scale,
                           float* d_split_m, float* d_split_l, float* d_split_acc, int num_splits,
                           cudaStream_t stream = nullptr);
// Batched B<=5 graph-capturable verify variants (reads KV cache ONCE across all B tokens, strict FP32 P@V).
void kv_cache_append_batched_decode_bf16(const bf16_t* k_in, const bf16_t* v_in,
                                         bf16_t* k_cache, bf16_t* v_cache,
                                         const int32_t* d_past_len, int B, int max_seq_len,
                                         int n_kv_heads, int head_dim, cudaStream_t stream = nullptr);
void gqa_flash_decode_batched_bf16(const bf16_t* q, const bf16_t* k_cache, const bf16_t* v_cache,
                                   bf16_t* out, const int32_t* d_past_len, int B, int max_seq_len,
                                   int n_q_heads, int n_kv_heads, int head_dim, float scale,
                                   float* d_split_m, float* d_split_l, float* d_split_acc, int num_splits,
                                   cudaStream_t stream = nullptr);
// Slice F isolated opt-in INT8 KV + per-token-head FP16 scale kernels (f16 KV kernels above untouched!).
void kv_cache_append_q8_bf16(const bf16_t* k_in, const bf16_t* v_in,
                             int8_t* k_cache_q8, int8_t* v_cache_q8,
                             uint16_t* k_scale_q8, uint16_t* v_scale_q8,
                             int T, int past_len, int max_seq_len, int n_kv_heads, int head_dim,
                             cudaStream_t stream = nullptr);
void kv_cache_append_q8_decode_bf16(const bf16_t* k_in, const bf16_t* v_in,
                                    int8_t* k_cache_q8, int8_t* v_cache_q8,
                                    uint16_t* k_scale_q8, uint16_t* v_scale_q8,
                                    const int32_t* d_past_len, int max_seq_len,
                                    int n_kv_heads, int head_dim, cudaStream_t stream = nullptr);
void gqa_causal_attention_q8_bf16(const bf16_t* q,
                                  const int8_t* k_cache_q8, const int8_t* v_cache_q8,
                                  const uint16_t* k_scale_q8, const uint16_t* v_scale_q8,
                                  bf16_t* out, int T, int past_len, int max_seq_len,
                                  int n_q_heads, int n_kv_heads, int head_dim, float scale,
                                  cudaStream_t stream = nullptr);
void gqa_flash_decode_q8_bf16(const bf16_t* q,
                              const int8_t* k_cache_q8, const int8_t* v_cache_q8,
                              const uint16_t* k_scale_q8, const uint16_t* v_scale_q8,
                              bf16_t* out, const int32_t* d_past_len, int max_seq_len,
                              int n_q_heads, int n_kv_heads, int head_dim, float scale,
                              float* d_split_m, float* d_split_l, float* d_split_acc, int num_splits,
                              cudaStream_t stream = nullptr);

// MoE kernels (kernels/moe.cu)
void moe_router_topk_f32(const float* router_logits, const float* corr_bias,
                         int32_t* topk_indices, float* topk_weights,
                         int T, int n_experts, int top_k, float scale,
                         cudaStream_t stream = nullptr);
void relu2_bf16_inplace(bf16_t* x, int64_t n, cudaStream_t stream = nullptr);
void moe_gather_tokens_bf16(const bf16_t* src, const int32_t* tok_indices, bf16_t* dst,
                            int M, int hidden_size, cudaStream_t stream = nullptr);
void moe_scatter_weighted_add_bf16(const bf16_t* src, const int32_t* tok_indices, const float* tok_weights,
                                   bf16_t* dst_bf16, int M, int hidden_size,
                                   cudaStream_t stream = nullptr);
void moe_combine_6_bf16(const bf16_t* slot_outs, const float* sorted_weights,
                        const bf16_t* shared_out, const bf16_t* x_in,
                        bf16_t* x_out, int hidden_size, cudaStream_t stream = nullptr);
void moe_combine_6_batched_bf16(const bf16_t* slot_outs, const float* sorted_weights,
                                const bf16_t* shared_out, const bf16_t* x_in,
                                bf16_t* x_out, int B, int hidden_size, cudaStream_t stream = nullptr);

// Mamba-2 kernels (kernels/mamba2.cu)
void init_mamba_kernels();
void mamba2_conv1d_silu(const bf16_t* in_proj, const float* conv_w, const float* conv_b,
                        float* conv_state, float* xbc_out,
                        int T, int d_in_proj, int d_inner, int conv_dim, int conv_kernel,
                        cudaStream_t stream = nullptr);
void mamba2_conv1d_silu_ro(const bf16_t* in_proj, const float* conv_w, const float* conv_b,
                           const float* conv_state, float* xbc_out,
                           int T, int d_in_proj, int d_inner, int conv_dim, int conv_kernel,
                           cudaStream_t stream = nullptr);
void mamba2_ssm_scan_f32(const float* xbc, const bf16_t* in_proj,
                         const float* dt_bias, const float* ssm_a, const float* ssm_d,
                         float* ssm_state, float* y_out,
                         int T, int d_in_proj, int d_inner, int conv_dim,
                         int n_heads, int head_dim, int d_state, int n_groups,
                         cudaStream_t stream = nullptr);
void mamba2_ssm_scan_seq_f32(const float* xbc, const bf16_t* in_proj,
                             const float* dt_bias, const float* ssm_a, const float* ssm_d,
                             float* ssm_state, float* y_out,
                             int T, int d_in_proj, int d_inner, int conv_dim,
                             int n_heads, int head_dim, int d_state, int n_groups,
                             cudaStream_t stream = nullptr);
void mamba2_ssm_scan_seq_ro_f32(const float* xbc, const bf16_t* in_proj,
                                const float* dt_bias, const float* ssm_a, const float* ssm_d,
                                const float* ssm_state, float* y_out,
                                int T, int d_in_proj, int d_inner, int conv_dim,
                                int n_heads, int head_dim, int d_state, int n_groups,
                                cudaStream_t stream = nullptr);
void mamba2_ssm_scan_commit_f32(const float* xbc, const bf16_t* in_proj,
                                const float* dt_bias, const float* ssm_a, const float* ssm_d,
                                float* ssm_state,
                                int T, int d_in_proj, int d_inner, int conv_dim,
                                int n_heads, int head_dim, int d_state, int n_groups,
                                cudaStream_t stream = nullptr);
void mamba2_ssm_scan_tc_f32(const float* xbc, const bf16_t* in_proj,
                            const float* dt_bias, const float* ssm_a, const float* ssm_d,
                            float* ssm_state, float* y_out,
                            int T, int d_in_proj, int d_inner, int conv_dim,
                            int n_heads, int head_dim, int d_state, int n_groups,
                            cudaStream_t stream = nullptr);
void mamba2_gated_group_rmsnorm(const float* y_in, const bf16_t* in_proj, const float* norm_w,
                                bf16_t* out, int T, int d_in_proj, int d_inner, int n_groups, float eps,
                                cudaStream_t stream = nullptr);

} // namespace kernels
} // namespace cascade
