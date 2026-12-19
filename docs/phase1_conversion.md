# Phase 1 — GGUF Conversion Audit & Deliberate Metadata Diff

**Generated:** 2026-12-19T09:43:39.810246+00:00
**Upstream llama.cpp commit:** `b1c080690dc313ba9a326cb485c6cfde5f87acc4`
**Metadata Diff Verdict:** **PASS (0 critical mismatches)**

---

## 1. GGUF Artifacts Produced

| File | Tensors | File Size | `general.file_type` | Metadata Verdict |
|---|---:|---:|---:|---|
| `Nemotron-Labs-Cascade-3-30B-A3B-BF16.gguf` | 401 | 58.842 GiB (63.182 GB) | `32` | **PASS** |
| `Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf` | 401 | 18.161 GiB (19.500 GB) | `25` | **PASS** |

## 2. Deliberate Metadata Diff vs Checkpoint `config.json`

Verified against `models/Nemotron-Labs-Cascade-3-30B-A3B/config.json`, `generation_config.json`, `special_tokens_map.json`, and `chat_template.jinja`.

| Field | GGUF Key | Expected (Checkpoint) | Actual (GGUF) | Match | Severity | Notes |
|---|---|---|---|---|---|---|
| `architecture` | `general.architecture` | `'nemotron_h_moe'` | `'nemotron_h_moe'` | PASS | CRITICAL |  |
| `num_hidden_layers` | `nemotron_h_moe.block_count` | `52` | `52` | PASS | CRITICAL |  |
| `max_position_embeddings` | `nemotron_h_moe.context_length` | `1048576` | `1048576` | PASS | CRITICAL | Cascade-3 delta: 1M (not Nano 262k) |
| `hidden_size` | `nemotron_h_moe.embedding_length` | `2688` | `2688` | PASS | CRITICAL |  |
| `hybrid_override_pattern (derived from tensors)` | `blk.* tensors` | `'MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*E...` | `'MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*E...` | PASS | CRITICAL |  |
| `num_attention_heads` | `nemotron_h_moe.attention.head_count` | `32` | `32` | PASS | CRITICAL |  |
| `num_key_value_heads (per-layer)` | `nemotron_h_moe.attention.head_count_kv` | `[0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 2, 0, 0,...` | `[0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 2, 0, 0,...` | PASS | CRITICAL |  |
| `head_dim (K)` | `nemotron_h_moe.attention.key_length` | `128` | `128` | PASS | CRITICAL |  |
| `head_dim (V)` | `nemotron_h_moe.attention.value_length` | `128` | `128` | PASS | CRITICAL |  |
| `layer_norm_epsilon` | `nemotron_h_moe.attention.layer_norm_rms_epsilon` | `1e-05` | `9.999999747378752e-06` | PASS | CRITICAL |  |
| `conv_kernel` | `nemotron_h_moe.ssm.conv_kernel` | `4` | `4` | PASS | CRITICAL |  |
| `mamba_d_inner (heads*head_dim)` | `nemotron_h_moe.ssm.inner_size` | `4096` | `4096` | PASS | CRITICAL |  |
| `ssm_state_size` | `nemotron_h_moe.ssm.state_size` | `128` | `128` | PASS | CRITICAL |  |
| `mamba_num_heads (time_step_rank)` | `nemotron_h_moe.ssm.time_step_rank` | `64` | `64` | PASS | CRITICAL |  |
| `n_groups` | `nemotron_h_moe.ssm.group_count` | `8` | `8` | PASS | CRITICAL |  |
| `feed_forward_length (per-layer)` | `nemotron_h_moe.feed_forward_length` | `[0, 1856, 0, 1856, 0, 0, 1856, 0, 1856, 0, 18...` | `[0, 1856, 0, 1856, 0, 0, 1856, 0, 1856, 0, 18...` | PASS | CRITICAL |  |
| `n_routed_experts` | `nemotron_h_moe.expert_count` | `128` | `128` | PASS | CRITICAL |  |
| `num_experts_per_tok` | `nemotron_h_moe.expert_used_count` | `6` | `6` | PASS | CRITICAL |  |
| `moe_intermediate_size` | `nemotron_h_moe.expert_feed_forward_length` | `1856` | `1856` | PASS | CRITICAL |  |
| `n_shared_experts` | `nemotron_h_moe.expert_shared_count` | `1` | `1` | PASS | CRITICAL |  |
| `moe_shared_expert_intermediate_size` | `nemotron_h_moe.expert_shared_feed_forward_length` | `3712` | `3712` | PASS | CRITICAL |  |
| `norm_topk_prob` | `nemotron_h_moe.expert_weights_norm` | `True` | `True` | PASS | CRITICAL |  |
| `routed_scaling_factor` | `nemotron_h_moe.expert_weights_scale` | `2.5` | `2.5` | PASS | CRITICAL | Cascade-3 delta: 2.5 (not Nano 2.0) |
| `n_group (MoE router groups)` | `nemotron_h_moe.expert_group_count` | `1` | `1` | PASS | CRITICAL |  |
| `vocab_size` | `tokenizer.ggml.tokens.length` | `131072` | `131072` | PASS | CRITICAL |  |
| `bos_token_id` | `tokenizer.ggml.bos_token_id` | `1` | `1` | PASS | CRITICAL |  |
| `eos_token_id` | `tokenizer.ggml.eos_token_id` | `11` | `11` | PASS | CRITICAL | Cascade-3 delta: 11 (generation_config.json lists [2, 11]) |
| `unk_token_id` | `tokenizer.ggml.unknown_token_id` | `0` | `0` | PASS | CRITICAL |  |
| `pad_token_id (config.json vs special_tokens_map.json)` | `tokenizer.ggml.padding_token_id` | `0` | `11` | DIFF (noted) | INFO | config.json has pad_token_id=0 (<unk>), whereas special_tokens_map.json sets pad_token='<|im_end|>' (ID 11); converter follows special_tokens_map |
| `add_bos_token (tokenizer_config vs post_processor)` | `tokenizer.ggml.add_bos_token` | `False` | `True` | DIFF (noted) | INFO | tokenizer_config has add_bos_token=False, tokenizer.json post_processor adds BOS=1; converter opted for True — chat prompts MUST pass --no-bos or chat template handling so BOS is not prepended before <|im_start|> |
| `chat_template exact match` | `tokenizer.chat_template` | `True` | `True` | PASS | CRITICAL | Byte-exact comparison against chat_template.jinja |
| `No MTP tensors/metadata` | `nemotron_h_moe.nextn_predict_layers` | `None` | `None` | PASS | CRITICAL | Cascade-3 ships without MTP head |
| `No RoPE metadata (NoPE attention)` | `nemotron_h_moe.rope.dimension_count` | `None` | `84` | DIFF (noted) | INFO | GraniteHybridModel writes rope.dimension_count=84 (hidden/heads), but verified src/models/nemotron-h.cpp:278-291 (build_attention_layer) does NOT apply RoPE (true NoPE) |

### Cross-GGUF Metadata Consistency

- `Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf`: **100% identical** on all 33 checked metadata fields.

## 3. Special Token ID Verification (GGUF Vocab)

| Token ID | GGUF Token | GGML Token Type |
|---:|---|---:|
| `0` | `'<unk>'` | `3` |
| `1` | `'<s>'` | `3` |
| `2` | `'</s>'` | `3` |
| `10` | `'<|im_start|>'` | `3` |
| `11` | `'<|im_end|>'` | `3` |
| `12` | `'<think>'` | `4` |
| `13` | `'</think>'` | `4` |
| `14` | `'<tool_call>'` | `4` |
| `15` | `'</tool_call>'` | `4` |
| `16` | `'<tool_response>'` | `4` |
| `17` | `'</tool_response>'` | `4` |

## 4. Per-Tensor-Group Quantization & Fallback Breakdown

### `Nemotron-Labs-Cascade-3-30B-A3B-BF16.gguf` (58.842 GiB (63.182 GB), 401 tensors)

| Tensor Group | Count | Shapes | GGML Type(s) | Total Size |
|---|---:|---|---|---:|
| `blk.*.attn_k.weight` | 6 | `[2688, 256]` | `BF16:6` | 0.008 GiB (0.008 GB) |
| `blk.*.attn_norm.weight` | 52 | `[2688]` | `F32:52` | 0.001 GiB (0.001 GB) |
| `blk.*.attn_output.weight` | 6 | `[4096, 2688]` | `BF16:6` | 0.123 GiB (0.132 GB) |
| `blk.*.attn_q.weight` | 6 | `[2688, 4096]` | `BF16:6` | 0.123 GiB (0.132 GB) |
| `blk.*.attn_v.weight` | 6 | `[2688, 256]` | `BF16:6` | 0.008 GiB (0.008 GB) |
| `blk.*.exp_probs_b.bias` | 23 | `[128]` | `F32:23` | 0.000 GiB (0.000 GB) |
| `blk.*.ffn_down_exps.weight` | 23 | `[1856, 2688, 128]` | `BF16:23` | 27.357 GiB (29.375 GB) |
| `blk.*.ffn_down_shexp.weight` | 23 | `[3712, 2688]` | `BF16:23` | 0.427 GiB (0.459 GB) |
| `blk.*.ffn_gate_inp.weight` | 23 | `[2688, 128]` | `F32:23` | 0.029 GiB (0.032 GB) |
| `blk.*.ffn_up_exps.weight` | 23 | `[2688, 1856, 128]` | `BF16:23` | 27.357 GiB (29.375 GB) |
| `blk.*.ffn_up_shexp.weight` | 23 | `[2688, 3712]` | `BF16:23` | 0.427 GiB (0.459 GB) |
| `blk.*.ssm_a` | 23 | `[1, 64]` | `F32:23` | 0.000 GiB (0.000 GB) |
| `blk.*.ssm_conv1d.bias` | 23 | `[6144]` | `F32:23` | 0.001 GiB (0.001 GB) |
| `blk.*.ssm_conv1d.weight` | 23 | `[4, 6144]` | `F32:23` | 0.002 GiB (0.002 GB) |
| `blk.*.ssm_d` | 23 | `[1, 64]` | `F32:23` | 0.000 GiB (0.000 GB) |
| `blk.*.ssm_dt.bias` | 23 | `[64]` | `F32:23` | 0.000 GiB (0.000 GB) |
| `blk.*.ssm_in.weight` | 23 | `[2688, 10304]` | `BF16:23` | 1.187 GiB (1.274 GB) |
| `blk.*.ssm_norm.weight` | 23 | `[512, 8]` | `F32:23` | 0.000 GiB (0.000 GB) |
| `blk.*.ssm_out.weight` | 23 | `[4096, 2688]` | `BF16:23` | 0.472 GiB (0.506 GB) |
| `output.weight` | 1 | `[2688, 131072]` | `BF16:1` | 0.656 GiB (0.705 GB) |
| `output_norm.weight` | 1 | `[2688]` | `F32:1` | 0.000 GiB (0.000 GB) |
| `token_embd.weight` | 1 | `[2688, 131072]` | `BF16:1` | 0.656 GiB (0.705 GB) |

### `Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf` (18.161 GiB (19.500 GB), 401 tensors)

| Tensor Group | Count | Shapes | GGML Type(s) | Total Size |
|---|---:|---|---|---:|
| `blk.*.attn_k.weight` | 6 | `[2688, 256, 1, 1]` | `IQ4_NL:6` | 0.002 GiB (0.002 GB) |
| `blk.*.attn_norm.weight` | 52 | `[2688, 1, 1, 1]` | `F32:52` | 0.001 GiB (0.001 GB) |
| `blk.*.attn_output.weight` | 6 | `[4096, 2688, 1, 1]` | `IQ4_NL:6` | 0.035 GiB (0.037 GB) |
| `blk.*.attn_q.weight` | 6 | `[2688, 4096, 1, 1]` | `IQ4_NL:6` | 0.035 GiB (0.037 GB) |
| `blk.*.attn_v.weight` | 6 | `[2688, 256, 1, 1]` | `IQ4_NL:6` | 0.002 GiB (0.002 GB) |
| `blk.*.exp_probs_b.bias` | 23 | `[128, 1, 1, 1]` | `F32:23` | 0.000 GiB (0.000 GB) |
| `blk.*.ffn_down_exps.weight` | 23 | `[1856, 2688, 128, 1]` | `IQ4_NL:21, Q5_1:2` | 7.917 GiB (8.501 GB) |
| `blk.*.ffn_down_shexp.weight` | 23 | `[3712, 2688, 1, 1]` | `IQ4_NL:21, Q5_1:2` | 0.124 GiB (0.133 GB) |
| `blk.*.ffn_gate_inp.weight` | 23 | `[2688, 128, 1, 1]` | `F32:23` | 0.029 GiB (0.032 GB) |
| `blk.*.ffn_up_exps.weight` | 23 | `[2688, 1856, 128, 1]` | `IQ4_NL:23` | 7.694 GiB (8.262 GB) |
| `blk.*.ffn_up_shexp.weight` | 23 | `[2688, 3712, 1, 1]` | `IQ4_NL:23` | 0.120 GiB (0.129 GB) |
| `blk.*.ssm_a` | 23 | `[1, 64, 1, 1]` | `F32:23` | 0.000 GiB (0.000 GB) |
| `blk.*.ssm_conv1d.bias` | 23 | `[6144, 1, 1, 1]` | `F32:23` | 0.001 GiB (0.001 GB) |
| `blk.*.ssm_conv1d.weight` | 23 | `[4, 6144, 1, 1]` | `F32:23` | 0.002 GiB (0.002 GB) |
| `blk.*.ssm_d` | 23 | `[1, 64, 1, 1]` | `F32:23` | 0.000 GiB (0.000 GB) |
| `blk.*.ssm_dt.bias` | 23 | `[64, 1, 1, 1]` | `F32:23` | 0.000 GiB (0.000 GB) |
| `blk.*.ssm_in.weight` | 23 | `[2688, 10304, 1, 1]` | `BF16:23` | 1.187 GiB (1.274 GB) |
| `blk.*.ssm_norm.weight` | 23 | `[512, 8, 1, 1]` | `F32:23` | 0.000 GiB (0.000 GB) |
| `blk.*.ssm_out.weight` | 23 | `[4096, 2688, 1, 1]` | `BF16:23` | 0.472 GiB (0.506 GB) |
| `output.weight` | 1 | `[2688, 131072, 1, 1]` | `Q8_0:1` | 0.349 GiB (0.374 GB) |
| `output_norm.weight` | 1 | `[2688, 1, 1, 1]` | `F32:1` | 0.000 GiB (0.000 GB) |
| `token_embd.weight` | 1 | `[2688, 131072, 1, 1]` | `IQ4_NL:1` | 0.185 GiB (0.198 GB) |

## 5. Quantizer Fallback / Policy Excerpts

### dryrun_iq4_xs.log

```text
llama_model_loader: Dumping metadata keys/values. Note: KV overrides do not apply in this output.
warning: token_embd.weight                    - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.0.ssm_in.weight                  - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.1.ffn_down_exps.weight           - ncols   1856 not divisible by 256 (required for type    q5_K) -> falling back to    q5_1
warning: blk.1.ffn_down_shexp.weight          - ncols   3712 not divisible by 256 (required for type    q5_K) -> falling back to    q5_1
warning: blk.1.ffn_up_exps.weight             - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.1.ffn_up_shexp.weight            - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.2.ssm_in.weight                  - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.3.ffn_down_exps.weight           - ncols   1856 not divisible by 256 (required for type    q5_K) -> falling back to    q5_1
warning: blk.3.ffn_down_shexp.weight          - ncols   3712 not divisible by 256 (required for type    q5_K) -> falling back to    q5_1
warning: blk.3.ffn_up_exps.weight             - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.3.ffn_up_shexp.weight            - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.4.ssm_in.weight                  - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.5.attn_k.weight                  - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.5.attn_q.weight                  - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.5.attn_v.weight                  - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.6.ffn_down_exps.weight           - ncols   1856 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.6.ffn_down_shexp.weight          - ncols   3712 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.6.ffn_up_exps.weight             - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.6.ffn_up_shexp.weight            - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.7.ssm_in.weight                  - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.8.ffn_down_exps.weight           - ncols   1856 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.8.ffn_down_shexp.weight          - ncols   3712 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.8.ffn_up_exps.weight             - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.8.ffn_up_shexp.weight            - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.9.ssm_in.weight                  - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.10.ffn_down_exps.weight          - ncols   1856 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.10.ffn_down_shexp.weight         - ncols   3712 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.10.ffn_up_exps.weight            - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.10.ffn_up_shexp.weight           - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.11.ssm_in.weight                 - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.12.attn_k.weight                 - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.12.attn_q.weight                 - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.12.attn_v.weight                 - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.13.ffn_down_exps.weight          - ncols   1856 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.13.ffn_down_shexp.weight         - ncols   3712 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.13.ffn_up_exps.weight            - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.13.ffn_up_shexp.weight           - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.14.ssm_in.weight                 - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.15.ffn_down_exps.weight          - ncols   1856 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.15.ffn_down_shexp.weight         - ncols   3712 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.15.ffn_up_exps.weight            - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.15.ffn_up_shexp.weight           - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.16.ssm_in.weight                 - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.17.ffn_down_exps.weight          - ncols   1856 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.17.ffn_down_shexp.weight         - ncols   3712 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.17.ffn_up_exps.weight            - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.17.ffn_up_shexp.weight           - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.18.ssm_in.weight                 - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.19.attn_k.weight                 - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.19.attn_q.weight                 - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.19.attn_v.weight                 - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.20.ffn_down_exps.weight          - ncols   1856 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.20.ffn_down_shexp.weight         - ncols   3712 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.20.ffn_up_exps.weight            - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.20.ffn_up_shexp.weight           - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.21.ssm_in.weight                 - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.22.ffn_down_exps.weight          - ncols   1856 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.22.ffn_down_shexp.weight         - ncols   3712 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.22.ffn_up_exps.weight            - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
```

### dryrun_iq4_xs_ssmbf16.log

```text
llama_model_loader: Dumping metadata keys/values. Note: KV overrides do not apply in this output.
warning: token_embd.weight                    - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
llama_tensor_get_type: blk.0.ssm_in.weight                  - applying manual override: iq4_xs -> bf16
llama_tensor_get_type: blk.0.ssm_out.weight                 - applying manual override: iq4_xs -> bf16
warning: blk.1.ffn_down_exps.weight           - ncols   1856 not divisible by 256 (required for type    q5_K) -> falling back to    q5_1
warning: blk.1.ffn_down_shexp.weight          - ncols   3712 not divisible by 256 (required for type    q5_K) -> falling back to    q5_1
warning: blk.1.ffn_up_exps.weight             - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.1.ffn_up_shexp.weight            - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
llama_tensor_get_type: blk.2.ssm_in.weight                  - applying manual override: iq4_xs -> bf16
llama_tensor_get_type: blk.2.ssm_out.weight                 - applying manual override: iq4_xs -> bf16
warning: blk.3.ffn_down_exps.weight           - ncols   1856 not divisible by 256 (required for type    q5_K) -> falling back to    q5_1
warning: blk.3.ffn_down_shexp.weight          - ncols   3712 not divisible by 256 (required for type    q5_K) -> falling back to    q5_1
warning: blk.3.ffn_up_exps.weight             - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.3.ffn_up_shexp.weight            - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
llama_tensor_get_type: blk.4.ssm_in.weight                  - applying manual override: iq4_xs -> bf16
llama_tensor_get_type: blk.4.ssm_out.weight                 - applying manual override: iq4_xs -> bf16
warning: blk.5.attn_k.weight                  - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.5.attn_q.weight                  - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.5.attn_v.weight                  - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.6.ffn_down_exps.weight           - ncols   1856 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.6.ffn_down_shexp.weight          - ncols   3712 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.6.ffn_up_exps.weight             - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.6.ffn_up_shexp.weight            - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
llama_tensor_get_type: blk.7.ssm_in.weight                  - applying manual override: iq4_xs -> bf16
llama_tensor_get_type: blk.7.ssm_out.weight                 - applying manual override: iq4_xs -> bf16
warning: blk.8.ffn_down_exps.weight           - ncols   1856 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.8.ffn_down_shexp.weight          - ncols   3712 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.8.ffn_up_exps.weight             - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.8.ffn_up_shexp.weight            - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
llama_tensor_get_type: blk.9.ssm_in.weight                  - applying manual override: iq4_xs -> bf16
llama_tensor_get_type: blk.9.ssm_out.weight                 - applying manual override: iq4_xs -> bf16
warning: blk.10.ffn_down_exps.weight          - ncols   1856 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.10.ffn_down_shexp.weight         - ncols   3712 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.10.ffn_up_exps.weight            - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.10.ffn_up_shexp.weight           - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
llama_tensor_get_type: blk.11.ssm_in.weight                 - applying manual override: iq4_xs -> bf16
llama_tensor_get_type: blk.11.ssm_out.weight                - applying manual override: iq4_xs -> bf16
warning: blk.12.attn_k.weight                 - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.12.attn_q.weight                 - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.12.attn_v.weight                 - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.13.ffn_down_exps.weight          - ncols   1856 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.13.ffn_down_shexp.weight         - ncols   3712 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.13.ffn_up_exps.weight            - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.13.ffn_up_shexp.weight           - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
llama_tensor_get_type: blk.14.ssm_in.weight                 - applying manual override: iq4_xs -> bf16
llama_tensor_get_type: blk.14.ssm_out.weight                - applying manual override: iq4_xs -> bf16
warning: blk.15.ffn_down_exps.weight          - ncols   1856 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.15.ffn_down_shexp.weight         - ncols   3712 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.15.ffn_up_exps.weight            - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.15.ffn_up_shexp.weight           - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
llama_tensor_get_type: blk.16.ssm_in.weight                 - applying manual override: iq4_xs -> bf16
llama_tensor_get_type: blk.16.ssm_out.weight                - applying manual override: iq4_xs -> bf16
warning: blk.17.ffn_down_exps.weight          - ncols   1856 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.17.ffn_down_shexp.weight         - ncols   3712 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.17.ffn_up_exps.weight            - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.17.ffn_up_shexp.weight           - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
llama_tensor_get_type: blk.18.ssm_in.weight                 - applying manual override: iq4_xs -> bf16
llama_tensor_get_type: blk.18.ssm_out.weight                - applying manual override: iq4_xs -> bf16
warning: blk.19.attn_k.weight                 - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
warning: blk.19.attn_q.weight                 - ncols   2688 not divisible by 256 (required for type  iq4_xs) -> falling back to  iq4_nl
```

### quant_iq4_nl_ssmbf16.log

```text
llama_model_loader: Dumping metadata keys/values. Note: KV overrides do not apply in this output.
warning: output.weight                        - ncols   2688 not divisible by 256 (required for type    q6_K) -> falling back to    q8_0
llama_tensor_get_type: blk.0.ssm_in.weight                  - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.0.ssm_out.weight                 - applying manual override: iq4_nl -> bf16
warning: blk.1.ffn_down_exps.weight           - ncols   1856 not divisible by 256 (required for type    q5_K) -> falling back to    q5_1
warning: blk.1.ffn_down_shexp.weight          - ncols   3712 not divisible by 256 (required for type    q5_K) -> falling back to    q5_1
llama_tensor_get_type: blk.2.ssm_in.weight                  - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.2.ssm_out.weight                 - applying manual override: iq4_nl -> bf16
warning: blk.3.ffn_down_exps.weight           - ncols   1856 not divisible by 256 (required for type    q5_K) -> falling back to    q5_1
warning: blk.3.ffn_down_shexp.weight          - ncols   3712 not divisible by 256 (required for type    q5_K) -> falling back to    q5_1
llama_tensor_get_type: blk.4.ssm_in.weight                  - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.4.ssm_out.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.7.ssm_in.weight                  - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.7.ssm_out.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.9.ssm_in.weight                  - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.9.ssm_out.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.11.ssm_in.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.11.ssm_out.weight                - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.14.ssm_in.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.14.ssm_out.weight                - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.16.ssm_in.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.16.ssm_out.weight                - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.18.ssm_in.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.18.ssm_out.weight                - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.21.ssm_in.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.21.ssm_out.weight                - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.23.ssm_in.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.23.ssm_out.weight                - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.25.ssm_in.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.25.ssm_out.weight                - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.28.ssm_in.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.28.ssm_out.weight                - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.30.ssm_in.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.30.ssm_out.weight                - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.32.ssm_in.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.32.ssm_out.weight                - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.35.ssm_in.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.35.ssm_out.weight                - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.37.ssm_in.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.37.ssm_out.weight                - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.39.ssm_in.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.39.ssm_out.weight                - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.41.ssm_in.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.41.ssm_out.weight                - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.44.ssm_in.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.44.ssm_out.weight                - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.46.ssm_in.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.46.ssm_out.weight                - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.48.ssm_in.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.48.ssm_out.weight                - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.50.ssm_in.weight                 - applying manual override: iq4_nl -> bf16
llama_tensor_get_type: blk.50.ssm_out.weight                - applying manual override: iq4_nl -> bf16
[   1/ 401] output.weight                        - [  2688, 131072,      1,      1], type =   bf16, converting to    q8_0 size = 672.00 MiB -> 357.00 MiB
[   3/ 401] token_embd.weight                    - [  2688, 131072,      1,      1], type =   bf16, converting to  iq4_nl size = 672.00 MiB -> 189.00 MiB
[   5/ 401] blk.0.ssm_a                          - [     1,     64,      1,      1], type =    f32, size = 0.00 MiB
[   6/ 401] blk.0.ssm_conv1d.bias                - [  6144,      1,      1,      1], type =    f32, size = 0.02 MiB
[   7/ 401] blk.0.ssm_conv1d.weight              - [     4,   6144,      1,      1], type =    f32, size = 0.09 MiB
[   8/ 401] blk.0.ssm_d                          - [     1,     64,      1,      1], type =    f32, size = 0.00 MiB
[   9/ 401] blk.0.ssm_dt.bias                    - [    64,      1,      1,      1], type =    f32, size = 0.00 MiB
[  10/ 401] blk.0.ssm_in.weight                  - [  2688,  10304,      1,      1], type =   bf16, size = 52.83 MiB
```

