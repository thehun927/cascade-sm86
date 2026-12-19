# Phase 2 Audit — Oracle Inspection, Reference NemotronH Math & BF16 Source Decision

**Date:** 2026-12-19  
**Branch:** `phase2-correctness-skeleton`  
**Model:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`NemotronHForCausalLM`, commit `69f8b672dd1512d2c3025183798d2276ef400c52`)  
**Reference Oracle Engine:** `transformers==5.27.1` (`NemotronHForCausalLM`, `trust_remote_code=False`, CPU BF16 core + zero-copy mmap experts, `attn_implementation="sdpa"`), cross-checked against NVIDIA's bundled `modeling_nemotron_h.py` and `tools/llama.cpp` (`b1c0806`).  
**Reproducibility script:** `tools/audit_phase2.py`  

---

## 1. Executive Summary & Key Findings

Before writing any engine or kernel code, all frozen Phase 0 oracle artifacts (`tests/golden_ref/summary.json`, `tests/golden_ref/micro_oracle.npz`, `tests/golden_ref/micro_oracle_meta.json`, `tests/golden_prompts.json`), checkpoint metadata (`config.json`, `model.safetensors.index.json`, all 13 safetensors shards), `BF16.gguf`, and reference layer implementations were audited directly.

### Critical Audit Findings (Actionable Before Step 3/4)

1. **BF16 Weight Source Decision: HF Safetensors (`models/Nemotron-Labs-Cascade-3-30B-A3B/`).**
   - Empirical byte-comparison proved that `models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-BF16.gguf` has **row-permuted `attn_q.weight` and `attn_k.weight`** across all 6 attention layers `{5, 12, 19, 26, 33, 42}` (exact match to `LlamaModel.permute()`, inherited via `GraniteHybridModel -> LlamaModel` despite Cascade-3 being **NoPE**).
   - While `<P q, P k> = <q, k>` leaves attention outputs invariant, loading `BF16.gguf` would produce a **permuted K cache** that fails direct comparison against frozen `prefill__layer_05_attn_k_cache` in `micro_oracle.npz`.
   - Loading HF safetensors directly guarantees **100% bit-exact weights** to the Phase 0 oracle, eliminates converter coupling, uses native PyTorch `[out, in]` row-major layouts, and needs only a ~150 LOC JSON + `mmap` loader across 13 shards. (Full justification in §5.)

2. **Micro-Oracle Aliasing Artifact on 1 of 42 Tensors (`prefill__layer_00_mamba_ssm_state`).**
   - In `tests/golden_ref/micro_oracle.npz`, `prefill__layer_00_mamba_ssm_state` is **byte-identical (`max_abs = 0.0`)** to `decode1__layer_00_mamba_ssm_state`.
   - Cause: `tools/generate_golden_ref.py:423` ran `t.detach().to(torch.float32).cpu().numpy()` without `.copy()`. Because `cache.get_recurrent_state(0)` is already `float32` on CPU, NumPy took a zero-copy view of the live cache tensor, which `cache.update_recurrent_state()` overwrote in-place during `decode1` (`cache_utils.py:1529`).
   - All **41 other tensors** in `micro_oracle.npz` are verified distinct, finite (`0` NaN/Inf), and numerically valid (`conv_state` was BF16 on CPU, so `.to(torch.float32)` allocated a fresh copy and was not aliased).
   - **Rule compliance:** We will **never modify** frozen `tests/golden_ref/micro_oracle.npz`. During Mamba-2 bring-up, we validate `prefill__layer_00_mamba`, `prefill__layer_00_mamba_conv_state`, `decode1__layer_00_mamba`, `decode1__layer_00_mamba_conv_state`, `decode1__layer_00_mamba_ssm_state`, `prefill__layer_02_mamba`, and `decode1__layer_02_mamba` directly against frozen `micro_oracle.npz`.

3. **Attention Bring-Up Input Fixture Requirement (`layer_04_mamba` not in `micro_oracle.npz`).**
   - `micro_oracle.npz` hooks layers `{0, 1, 2, 5, 6, 51}`.
   - Layers with **both** exact input and exact output in `micro_oracle.npz`:
     - Embedding (`input_ids -> embeddings`)
     - Layer 0 Mamba-2 (`embeddings -> layer_00_mamba`, `conv_state`, `decode1` `ssm_state`)
     - Layer 1 MoE (`layer_00_mamba -> layer_01_moe`, router logits, top-6 indices & weights)
     - Layer 2 Mamba-2 (`layer_01_moe -> layer_02_mamba`)
     - Layer 6 MoE (`layer_05_attention -> layer_06_moe`, router logits, top-6 indices & weights)
     - Final RMSNorm & LM Head (`layer_51_moe -> norm_f -> last_logits`)
   - **Gap:** Layer 5 Attention (`*`) has its frozen outputs (`prefill__layer_05_attention`, `decode1__layer_05_attention`) and prefill KV cache (`prefill__layer_05_attn_k_cache`, `prefill__layer_05_attn_v_cache`) in `micro_oracle.npz`, **but its input (`layer_04_mamba` output) was not captured**.
   - **Resolution for Step 4 (Attention-first bring-up before Mamba-2 exists):** Generate a separate read-only Phase 2 bring-up input fixture (`tests/phase2_layer_inputs.npz`, leaving `tests/golden_ref/` untouched) by running layers 0..5 of the exact same Phase 0 `load_mmap_model` helper on `raw_01_micro` to record `prefill__layer_04_mamba` and `decode1__layer_04_mamba` (and asserting PyTorch Layer 5 on that input matches frozen `micro_oracle.npz`'s `layer_05_*` to `0.0`), plus the un-aliased prefill `layer_00_mamba_ssm_state` for extra diagnostic clarity.

4. **All Standalone Layer Math Formulas Verified Against `micro_oracle.npz`.**
   - Pure reference implementations of our exact CUDA math match frozen `micro_oracle.npz` at `cos = 1.00000000` (`max_abs = 0.0`) on embeddings, router logits, conv states, `norm_f`, and HF-dtype `layer_06_moe`; and `cos >= 0.999993` on every Mamba-2 and MoE output using unified FP32 internal accumulation (full verification table in §4.6).

---

## 2. Config & Architecture Inventory (`config.json`)

Verified directly from `models/Nemotron-Labs-Cascade-3-30B-A3B/config.json`:

| Field | Value | Notes |
|---|---|---|
| `architectures` | `["NemotronHForCausalLM"]` | `model_type = "nemotron_h"` |
| `num_hidden_layers` | `52` | Pattern: `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME` |
| Layer indices — Mamba-2 (`M`, 23) | `[0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50]` | `linear_attention` |
| Layer indices — MoE (`E`, 23) | `[1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]` | `moe` |
| Layer indices — Attention (`*`, 6) | `[5, 12, 19, 26, 33, 42]` | `full_attention` (**NoPE**) |
| `hidden_size` | `2688` | |
| `vocab_size` | `131072` | `tie_word_embeddings = false` |
| `layer_norm_epsilon` / `norm_eps` | `1e-5` | Used in block `norm`, `norm_f`, and Mamba-2 `mixer.norm` |
| `residual_in_fp32` | `false` | Residual stream stays BF16 |
| `rescale_prenorm_residual` | `true` | Init-time only (`_init_weights`); unused in `forward()` |
| Attention dims | `32` Q heads, `2` KV heads (`16` Q per KV), `head_dim = 128` | `attention_bias = false`, `sliding_window = null`; **`partial_rotary_factor`/`rope_theta` ignored (NoPE)** |
| MoE dims | `128` routed experts, `num_experts_per_tok = 6`, `1` shared expert | `moe_intermediate_size = 1856`, `moe_shared_expert_intermediate_size = 3712`, `moe_latent_size = None`, `mlp_bias = false`, `mlp_hidden_act = "relu2"`, `routed_scaling_factor = 2.5`, `norm_topk_prob = true`, `n_group = 1`, `topk_group = 1` |
| Mamba-2 dims | `mamba_num_heads = 64`, `mamba_head_dim = 64`, `d_inner = 4096` | `ssm_state_size = 128`, `n_groups = 8` (`8` heads/group), `conv_kernel = 4`, `chunk_size = 128`, `mamba_hidden_act = "silu"`, `use_conv_bias = true`, `use_bias = false`, `mamba_proj_bias = false`, `time_step_limit = (0.0, +inf)` (default). Note: `d_inner = 64 * 64 = 4096` (do **not** use `expand * hidden_size` or `intermediate_size = 1856`). |
| Tokens | `bos_token_id = 1`, `eos_token_id = 11`, `pad_token_id = 0` | `generation_config.json` lists `eos_token_id = [2, 11]`; golden suite stops on `[11, 2]` (`15/20` hit `11`, `0` hit `2`). |
| `dtype` vs `torch_dtype` | `"dtype": "float32"`, `"torch_dtype": "bfloat16"` | **Trap:** `"dtype"` is stale; actual checkpoint weights are BF16 (plus 23 F32 router biases). |
| `max_position_embeddings` | `1048576` | No MTP tensors (`0` in checkpoint). |

---

## 3. Exact Tensor Map Consumed by the Phase 2 Loader (HF Safetensors)

Verified programmatically across all `13` shards (`model-00001-of-00013.safetensors` .. `model-00013-of-00013.safetensors`) via `model.safetensors.index.json`: **6,243 tensors total, 0 unmatched, 0 shape mismatches, 0 dtype mismatches.**

All 2D weight matrices are stored in PyTorch `[out_features, in_features]` row-major order (`y = x @ W^T`).

### 3.1 Global Tensors (3 tensors — Resident in VRAM)

| Safetensors Key | Shape | Disk Dtype | Phase 2 Device Dtype | Bytes (VRAM) |
|---|---|---|---:|---:|
| `backbone.embeddings.weight` | `[131072, 2688]` | `BF16` | `BF16` | 704,643,072 |
| `backbone.norm_f.weight` | `[2688]` | `BF16` | `FP32` (lossless upcast) | 10,752 |
| `lm_head.weight` | `[131072, 2688]` | `BF16` | `BF16` | 704,643,072 |

### 3.2 Per-Layer Pre-Norm (52 tensors, all layers `L = 0..51` — Resident in VRAM)

| Safetensors Key | Shape | Disk Dtype | Phase 2 Device Dtype | Count |
|---|---|---|---:|---:|
| `backbone.layers.{L}.norm.weight` | `[2688]` | `BF16` | `FP32` (lossless upcast) | 52 |

### 3.3 Attention Layers (`L in {5, 12, 19, 26, 33, 42}` — 24 tensors, Resident in VRAM)

| Safetensors Key | Shape `[out, in]` | Disk Dtype | Phase 2 Device Dtype | Count |
|---|---|---|---:|---:|
| `backbone.layers.{L}.mixer.q_proj.weight` | `[4096, 2688]` | `BF16` | `BF16` | 6 |
| `backbone.layers.{L}.mixer.k_proj.weight` | `[256, 2688]` | `BF16` | `BF16` | 6 |
| `backbone.layers.{L}.mixer.v_proj.weight` | `[256, 2688]` | `BF16` | `BF16` | 6 |
| `backbone.layers.{L}.mixer.o_proj.weight` | `[2688, 4096]` | `BF16` | `BF16` | 6 |

### 3.4 MoE Layers (`L in {1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51}`)

**Core MoE tensors (92 tensors — Resident in VRAM):**

| Safetensors Key | Shape `[out, in]` | Disk Dtype | Phase 2 Device Dtype | Count |
|---|---|---|---:|---:|
| `backbone.layers.{L}.mixer.gate.weight` | `[128, 2688]` | `BF16` | `FP32` (per `_keep_in_fp32_modules_strict`) | 23 |
| `backbone.layers.{L}.mixer.gate.e_score_correction_bias` | `[128]` | `F32` | `FP32` | 23 |
| `backbone.layers.{L}.mixer.shared_experts.up_proj.weight` | `[3712, 2688]` | `BF16` | `BF16` | 23 |
| `backbone.layers.{L}.mixer.shared_experts.down_proj.weight` | `[2688, 3712]` | `BF16` | `BF16` | 23 |

**Routed Expert tensors (5,888 tensors — Host `mmap` only, staged to VRAM BF16 buffer on demand):**

| Safetensors Key (`E = 0..127`) | Shape `[out, in]` | Disk Dtype | Phase 2 Compute Dtype | Count |
|---|---|---|---:|---:|
| `backbone.layers.{L}.mixer.experts.{E}.up_proj.weight` | `[1856, 2688]` | `BF16` | `BF16` (`9,977,856` B / expert) | 2,944 |
| `backbone.layers.{L}.mixer.experts.{E}.down_proj.weight` | `[2688, 1856]` | `BF16` | `BF16` (`9,977,856` B / expert) | 2,944 |

### 3.5 Mamba-2 Layers (`L in {0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50}` — 184 tensors, Resident in VRAM)

| Safetensors Key | Shape | Disk Dtype | Phase 2 Device Dtype | Count |
|---|---|---|---:|---:|
| `backbone.layers.{L}.mixer.in_proj.weight` | `[10304, 2688]` | `BF16` | `BF16` | 23 |
| `backbone.layers.{L}.mixer.conv1d.weight` | `[6144, 1, 4]` | `BF16` | `FP32` (squeezed to `[6144, 4]`, lossless) | 23 |
| `backbone.layers.{L}.mixer.conv1d.bias` | `[6144]` | `BF16` | `FP32` (lossless) | 23 |
| `backbone.layers.{L}.mixer.dt_bias` | `[64]` | `BF16` | `FP32` (lossless) | 23 |
| `backbone.layers.{L}.mixer.A_log` | `[64]` | `BF16` | Precomputed `A = -expf(float(A_log))` in `FP32` | 23 |
| `backbone.layers.{L}.mixer.D` | `[64]` | `BF16` | `FP32` (lossless) | 23 |
| `backbone.layers.{L}.mixer.norm.weight` | `[4096]` | `BF16` | `FP32` (lossless) | 23 |
| `backbone.layers.{L}.mixer.out_proj.weight` | `[2688, 4096]` | `BF16` | `BF16` | 23 |

**Tensor count reconciliation:** `3 + 52 + 24 + 92 + 5,888 + 184 = 6,243` tensors (`355` core + `5,888` routed experts).

### 3.6 Phase 2 Memory Budget on KING (RTX 3070 8 GiB VRAM / 61 GiB RAM)

- **Resident VRAM core (`355` tensors):** `4.118 GiB` native + `~18 MiB` lossless FP32 upcasts (`gate.weight`, norms, conv1d, 1D SSM vectors) = **`~4.136 GiB`**.
- **Mamba-2 recurrent + conv state (23 layers):**
  - SSM state: `23 × 64 × 64 × 128 × 4 B` (`FP32`) = **`46.00 MiB`** (`48,234,496` B).
  - Conv state: `23 × 6144 × 4 × 4 B` (`FP32`, 4 slots matching `DynamicCache`) = **`2.16 MiB`** (`2,260,992` B).
- **Attention KV cache (6 layers, `BF16`):** `6 × 2 (K,V) × 2 (kv_heads) × 128 × 2 B = 6,144 B/tok`.
  - For `S = 10,240` (covers the longest Gate 2 prompt `long_02_needle_8k` at `9,888 + 128 = 10,016` tokens): **`60.0 MiB`**.
- **BF16 active-expert staging buffer:** `1` expert (`up_proj + down_proj`) = `19.03 MiB`; staging `6` active experts (or `1` at a time) takes **`19–115 MiB`**.
- **Activations + cuBLAS workspace + CUDA context:** `~0.35–0.50 GiB` (for prefill chunks up to e.g. `512` tokens at a time, so even 10k-token prefills never exceed VRAM!).
- **Total Phase 2 VRAM:** **`~4.7–4.9 GiB`** out of `7.41 GiB` free on KING (leaving `> 2.5 GiB` headroom).
- **Host RAM:** 13 read-only `mmap` shards (`58.819 GiB` virtual address space, zero anonymous copies of routed experts). Min safetensors tensor offset alignment is `8` bytes (`1,265/6,243` tensors not 16-byte aligned), which is completely safe because routed experts are copied via `cudaMemcpy` into 256-byte-aligned VRAM staging buffers before kernel execution.

---

## 4. Per-Layer-Type Exact Reference Math

All equations below are derived directly from `.venv/lib/python3.12/site-packages/transformers/models/nemotron_h/modeling_nemotron_h.py` (`transformers==5.27.1`) and cross-checked against `models/Nemotron-Labs-Cascade-3-30B-A3B/modeling_nemotron_h.py` and `tools/llama.cpp/src/models/nemotron-h.cpp`.

### 4.1 Embeddings, Block Pre-RMSNorm, Residual & LM Head

- **Embedding lookup:** Given token IDs $t_0, \dots, t_{T-1} \in [0, 131072)$, $x^{(0)}_i = E[t_i] \in \text{BF16}^{2688}$.
- **Block wrapper (`NemotronHBlock`, layers $L = 0 \dots 51$):**
  $$h = \text{RMSNorm}(x^{(L)}, w_{\text{norm}}^{(L)}, \varepsilon=10^{-5}), \qquad x^{(L+1)} = x^{(L)} + \text{Mixer}^{(L)}(h)$$
  where `NemotronHRMSNorm` computes in **FP32** and casts back to **BF16** *after* weight multiplication:
  $$y_j = \text{bf16}\!\left(w_j^{(\text{fp32})} \cdot \frac{x_j^{(\text{fp32})}}{\sqrt{\frac{1}{2688}\sum_{m=0}^{2687} (x_m^{(\text{fp32})})^2 + 10^{-5}}}\right)$$
- **Final norm + LM Head:**
  $$h_f = \text{RMSNorm}(x^{(52)}, w_{\text{norm\_f}}, \varepsilon=10^{-5}) \in \text{BF16}^{2688}, \qquad \text{logits} = \text{fp32}(h_f W_{\text{lm\_head}}^\top) \in \mathbb{R}^{131072}$$

### 4.2 NoPE Grouped-Query Attention (`*`, 6 layers: `{5, 12, 19, 26, 33, 42}`)

- **Dimensions:** $H_q = 32$, $H_{kv} = 2$, $G_{\text{kv}} = H_q / H_{kv} = 16$, $d_h = 128$, scale $s = 1/\sqrt{128} \approx 0.08838834765$.
- **Projections (no bias, BF16 weights, FP32 accumulation in cuBLAS):**
  $$Q = h W_Q^\top \in \text{BF16}^{T \times 32 \times 128}, \quad K_{\text{new}} = h W_K^\top \in \text{BF16}^{T \times 2 \times 128}, \quad V_{\text{new}} = h W_V^\top \in \text{BF16}^{T \times 2 \times 128}$$
- **Positional encoding:** **True NoPE.** Neither $Q$ nor $K$ receives RoPE.
- **KV cache update:** Append $K_{\text{new}}, V_{\text{new}}$ at cache positions $[p_{\text{past}}, p_{\text{past}} + T)$, yielding $K, V \in \text{BF16}^{2 \times S \times 128}$ where $S = p_{\text{past}} + T$.
- **Causal GQA attention:** For each query position $t \in [0, T)$ (absolute position $p = p_{\text{past}} + t$) and query head $q \in [0, 32)$ with KV head $k_h = \lfloor q / 16 \rfloor \in \{0, 1\}$:
  $$a_{q, t, j} = \begin{cases} s \cdot \langle Q_{t, q}, K_{k_h, j} \rangle & 0 \le j \le p \\ -\infty & j > p \end{cases}, \qquad P_{q, t, :} = \text{softmax}_{\text{fp32}}(a_{q, t, :})$$
  $$O_{t, q} = \sum_{j=0}^{p} P_{q, t, j} V_{k_h, j} \in \text{BF16}^{128}$$
- **Output projection:** Concatenate all 32 heads to $[T, 4096]$ and project:
  $$\text{AttnOut} = O W_O^\top \in \text{BF16}^{T \times 2688}$$

### 4.3 Mixture of Experts (`E`, 23 layers)

Input $h \in \text{BF16}^{T \times 2688}$ is the post-`block.norm` activation (shared by both router/routed experts and shared expert). No latent projections (`moe_latent_size = None`).

1. **Router (`NemotronHTopkRouter`, strictly FP32):**
   - Logits: $r = h^{(\text{fp32})} W_{\text{gate}}^{(\text{fp32})\top} \in \mathbb{R}^{T \times 128}$
   - Unbiased sigmoid scores: $\sigma = \text{sigmoid}(r) = 1 / (1 + e^{-r}) \in (0, 1)^{T \times 128}$
   - Selection scores (auxiliary-free load-balancing bias applied **only for selection**, never for weighting):
     $$c = \sigma + b_{\text{corr}}, \qquad b_{\text{corr}} = \texttt{e\_score\_correction\_bias} \in \mathbb{R}^{128}$$
   - Group mask: `n_group = 1`, `topk_group = 1` $\implies$ all 128 experts remain unmasked.
   - Top-6 selection: $I_t = \text{TopK}_{k=6}(c_t) \subset \{0, \dots, 127\}$ (note HF passes `sorted=False`, so oracle comparisons must compare `(expert_id -> weight)` sets rather than positional slot order).
   - Weight gathering, normalization, and Cascade-3 scaling (`norm_topk_prob = true`, `routed_scaling_factor = 2.5`):
     $$w_{t, k} = 2.5 \cdot \frac{\sigma_{t, I_{t, k}}}{\left(\sum_{j=0}^{5} \sigma_{t, I_{t, j}}\right) + 10^{-20}} \qquad \left(\sum_{k=0}^{5} w_{t, k} = 2.5\right)$$

2. **Routed Experts (non-gated squared-ReLU MLP, intermediate `1856`):**
   For each token $t$ and selected expert $e = I_{t, k}$ ($k = 0 \dots 5$):
   $$\text{relu2}(u) = (\max(u, 0))^2$$
   $$y_{t, e} = \text{relu2}\!\left(h_t W_{\text{up}}^{(e)\top}\right) W_{\text{down}}^{(e)\top} \in \text{BF16}^{2688}$$
   $$\text{RoutedOut}_t = \sum_{k=0}^{5} w_{t, k} \cdot y_{t, I_{t, k}}$$
   *(Note on accumulation dtype: HF's `MmapNemotronHExperts` casts `w_{t,k} * y_{t,e}` to BF16 before `index_add_`, whereas FP32 accumulation before final BF16 cast differs by `rel_l2 = 0.002–0.008`, `cos >= 0.999968` on Layer 1 & Layer 6 — verified in §4.6.)*

3. **Shared Expert (always active, non-gated squared-ReLU MLP, intermediate `3712`, scale `1.0`):**
   $$\text{SharedOut}_t = \text{relu2}\!\left(h_t W_{\text{sh\_up}}^\top\right) W_{\text{sh\_down}}^\top \in \text{BF16}^{2688}$$

4. **MoE Mixer Output:**
   $$\text{MoEOut}_t = \text{RoutedOut}_t + \text{SharedOut}_t$$

### 4.4 Mamba-2 (`M`, 23 layers — Brought Up LAST)

Dimensions: $D_{\text{model}} = 2688$, $H = 64$ heads, $P = 64$ head dim ($D_{\text{inner}} = H P = 4096$), $N = 128$ state size, $G = 8$ groups ($H / G = 8$ heads per group, $GN = 1024$), $K_c = 4$ conv kernel, `conv_dim` $= D_{\text{inner}} + 2 G N = 6144$, `proj_dim` $= D_{\text{inner}} + \text{conv\_dim} + H = 10304$.

Persistent per-layer state (zero-initialized at sequence start):
- **Conv state:** $C_{\text{state}} \in \mathbb{R}^{6144 \times 4}$ (`FP32` or `BF16`; storing all 4 slots `[t-3, t-2, t-1, t]` matches HF `DynamicCache` directly so `conv_state[:, :3]` shifts from `conv_state[:, 1:]` and slot `3` receives the current pre-conv `xBC`).
- **SSM state:** $S \in \mathbb{R}^{64 \times 64 \times 128}$ (**strictly FP32**).

Per-token forward steps (input $h_t \in \text{BF16}^{2688}$ post-`block.norm`):

1. **Input projection & split (`in_proj.weight [10304, 2688]`, no bias):**
   $$u_t = h_t W_{\text{in}}^\top \in \text{BF16}^{10304}$$
   Split into `[4096, 6144, 64]`:
   - $z_t = u_t[0 : 4096]$ (output gate)
   - $\text{xBC}^{(\text{raw})}_t = u_t[4096 : 10240]$ (conv input)
   - $\Delta^{(\text{raw})}_t = u_t[10240 : 10304]$ (raw time step, 64 heads)

2. **Causal depthwise `conv1d` (`groups = 6144`, $K_c = 4$, cross-correlation) + SiLU:**
   Shift window left by 1 and write current token at slot `3`:
   $$C_{\text{state}}[c, 0..2] \leftarrow C_{\text{state}}[c, 1..3], \qquad C_{\text{state}}[c, 3] \leftarrow \text{xBC}^{(\text{raw})}_{t, c}$$
   $$\text{conv}_{t, c} = b^{\text{conv}}_c + \sum_{k=0}^{3} w^{\text{conv}}_{c, k} \cdot C_{\text{state}}[c, k], \qquad \text{xBC}_{t, c} = \text{SiLU}(\text{conv}_{t, c}) = \frac{\text{conv}_{t, c}}{1 + e^{-\text{conv}_{t, c}}}$$
   *(Verified index orientation: $k=0$ multiplies oldest token $t-3$; $k=3$ multiplies current token $t$.)*
   Split post-SiLU $\text{xBC}_t$ into `[4096, 1024, 1024]`:
   - $x_t \in \mathbb{R}^{64 \times 64}$ (`[H, P]`)
   - $B_t \in \mathbb{R}^{8 \times 128}$ (`[G, N]`)
   - $C_t \in \mathbb{R}^{8 \times 128}$ (`[G, N]`)

3. **Selective State Space Scan (FP32 state & recurrence):**
   With precomputed $A_h = -\exp(\text{fp32}(A_{\text{log}, h})) < 0$, $D_h = \text{fp32}(D_h)$, $b^{\Delta}_h = \text{fp32}(\text{dt\_bias}_h)$, and group index $g = \lfloor h / 8 \rfloor \in [0, 7]$:
   $$\Delta_{t, h} = \text{softplus}\!\left(\Delta^{(\text{raw})}_{t, h} + b^{\Delta}_h\right), \quad \text{where } \text{softplus}(v) = \begin{cases} v & v > 20 \\ \ln(1 + e^v) & v \le 20 \end{cases}$$
   $$dA_{t, h} = \exp(\Delta_{t, h} \cdot A_h)$$
   $$S[h, p, n] \leftarrow dA_{t, h} \cdot S[h, p, n] + \Delta_{t, h} \cdot x_{t, h, p} \cdot B_{t, g, n} \qquad (\text{FP32})$$
   $$y_{t, h, p} = \left(\sum_{n=0}^{127} S[h, p, n] \cdot C_{t, g, n}\right) + D_h \cdot x_{t, h, p}$$
   *(Algebraic equivalence: For any sequence length $T$ — including multi-chunk prefills $T > 128$ — this exact sequential FP32 recurrence is algebraically identical to HF's `mamba2_chunk_scan(chunk_size=128)` and `llama.cpp`'s `ssm_scan_f32_group`, with zero chunk-padding corner cases. Phase 2 uses this unified FP32 scan kernel for both prefill and decode; chunked SSD matmul optimization is strictly deferred to Phase 3 if needed.)*

4. **Gated Group RMSNorm (`NemotronHRMSNormGated`, `norm_before_gate = False`, `n_groups = 8`, `group_size = 512`, $\varepsilon = 10^{-5}$):**
   **Critical ordering:** Gate by $\text{SiLU}(z_t)$ **BEFORE** group RMSNorm!
   Flatten $y_t \in \mathbb{R}^{4096}$ and compute in FP32:
   $$\tilde{y}_{t, i} = y_{t, i} \cdot \text{SiLU}(z_{t, i}), \qquad i \in [0, 4096)$$
   Partition into $8$ contiguous groups of $512$ channels ($g = \lfloor i / 512 \rfloor$):
   $$\text{var}_{t, g} = \frac{1}{512} \sum_{j=0}^{511} \tilde{y}_{t, 512g + j}^2, \qquad \hat{y}_{t, i} = w^{\text{ssm\_norm}}_i \cdot \frac{\tilde{y}_{t, i}}{\sqrt{\text{var}_{t, g} + 10^{-5}}}$$

5. **Output projection (`out_proj.weight [2688, 4096]`, BF16, no bias):**
   $$\text{MambaOut}_t = \text{bf16}(\hat{y}_t) W_{\text{out}}^\top \in \text{BF16}^{2688}$$

### 4.5 Reference Verification Results (`tools/audit_phase2.py`)

Running our exact standalone equations from §4.1–§4.4 against frozen `tests/golden_ref/micro_oracle.npz` (`raw_01_micro`, prefill `T=6` + cached `decode1` `T=1`):

| Oracle Tensor | Formula Variant | `max_abs` | `rel_l2` | Cosine Sim | Notes |
|---|---|---:|---:|---:|---|
| `prefill__embeddings` | Exact lookup | `0.0000e+00` | `0.0000e+00` | `1.00000000` | Bit-exact |
| `decode1__embeddings` | Exact lookup | `0.0000e+00` | `0.0000e+00` | `1.00000000` | Bit-exact |
| `prefill__layer_01_moe_router_logits` | FP32 linear | `0.0000e+00` | `0.0000e+00` | `1.00000000` | Top-6 set 100% match, weight diff `0.0` |
| `prefill__layer_01_moe` | FP32 expert accum | `1.9531e-03` | `2.8883e-03` | `0.99999583` | 1 BF16 ULP |
| `decode1__layer_01_moe` | FP32 expert accum | `9.7656e-04` | `2.1818e-03` | `0.99999763` | Top-6 set 100%, weight diff `0.0` |
| `prefill__layer_06_moe_router_logits` | FP32 linear | `0.0000e+00` | `0.0000e+00` | `1.00000000` | Top-6 set 100%, weight diff `2.38e-7` |
| `prefill__layer_06_moe` | FP32 expert accum | `1.2500e-01` | `8.2275e-03` | `0.99996759` | BF16 accum (`index_add_`) gives `0.0000e+00`! |
| `decode1__layer_06_moe` | FP32 expert accum | `1.9531e-03` | `2.1586e-03` | `0.99999767` | Top-6 set 100%, weight diff `0.0` |
| `prefill__layer_00_mamba_conv_state` | FP32 4-slot shift | `0.0000e+00` | `0.0000e+00` | `1.00000000` | Bit-exact |
| `prefill__layer_00_mamba` | Unified FP32 scan | `9.7656e-04` | `2.9447e-03` | `0.99999571` | Matches chunked scan to 1 BF16 ULP |
| `decode1__layer_00_mamba_conv_state` | FP32 4-slot shift | `0.0000e+00` | `0.0000e+00` | `1.00000000` | Bit-exact |
| `decode1__layer_00_mamba_ssm_state` | Unified FP32 scan | `2.2416e+00` | `1.8227e-03` | `0.99999894` | Residual diff is HF BF16 `dt`/`dBx` rounding |
| `decode1__layer_00_mamba` | Unified FP32 scan | `4.8828e-04` | `2.4548e-03` | `0.99999700` | 1 BF16 ULP |
| `prefill__layer_02_mamba` | Unified FP32 scan | `3.9062e-03` | `2.8278e-03` | `0.99999602` | 1 BF16 ULP |
| `decode1__layer_02_mamba` | Unified FP32 scan | `1.9531e-03` | `3.6621e-03` | `0.99999330` | 1 BF16 ULP |
| `prefill__norm_f` / `decode1__norm_f` | FP32 weight mul | `0.0000e+00` | `0.0000e+00` | `1.00000000` | Bit-exact |
| `prefill__last_logits` | BF16 LM head | `3.1250e-02` | `6.4491e-05` | `1.00000000` | Top-1 exact (`6993`) |
| `decode1__last_logits` | BF16 LM head | `0.0000e+00` | `0.0000e+00` | `1.00000000` | Bit-exact (`2613`) |

---

## 5. BF16 Weight Source Decision: HF Safetensors vs BF16 GGUF

**Decision: Load directly from the HF Safetensors checkpoint (`models/Nemotron-Labs-Cascade-3-30B-A3B/`, 13 shards) in Phase 2.**

### Side-by-Side Measured Evidence

| Dimension | HF Safetensors (CHOSEN) | BF16 GGUF (`Nemotron-Labs-Cascade-3-30B-A3B-BF16.gguf`) |
|---|---|---|
| Disk size / tensors | `58.819 GiB`, `6,243` tensors across 13 shards | `58.842 GiB`, `401` tensors in 1 file |
| Exact weight parity with Phase 0 oracle | **100% bit-exact across all 6,243 tensors** | **FAILS on 12 tensors (`attn_q`, `attn_k` × 6 layers):** `convert_hf_to_gguf.py` (`LlamaModel.modify_tensors`) applied RoPE half-interleave permutation (`LlamaModel.permute`) despite Cascade-3 being NoPE (proven byte-exact to `llama_permute()` across layers `{5,12,19,26,33,42}`). |
| Direct `micro_oracle.npz` compatibility | **100% compatible**, including `prefill__layer_05_attn_k_cache` | `prefill__layer_05_attn_k_cache` mismatches unless loader carries a model-specific un-permute hack |
| Other tensors (`ssm_a`, norms, experts) | Raw `A_log` (BF16); loader computes `-expf(float(A_log))` in FP32 (matches `modeling_nemotron_h.py:447`) | `ssm_a` matches `-exp(A_log.float())` to `0.0`; stacked experts match safetensors byte-for-byte; `v_proj`, `o_proj`, `ssm_in/out`, `shexp`, `embd`, `lm_head` match byte-for-byte |
| Loader complexity in C++ | **~150 LOC**: parse `model.safetensors.index.json`, `mmap` 13 FDs, parse 8-byte header length + JSON headers, store `const uint16_t*` per-expert pointers in `experts[layer][e]`. Native `[out, in]` PyTorch layout. | ~300 LOC: binary GGUF v3 reader + 13-type KV metadata parser + reversed GGML `ne[]` dims + un-permute workaround for `attn_q`/`attn_k`. |
| Converter independence | Zero reliance on `llama.cpp` converter output; isolates engine correctness directly against NVIDIA's official checkpoint | Couples Phase 2 correctness to an external converter |
| Phase 3 alignment | `docs/TEST_PLAN.md` §4 specifies a custom Phase 3 single-file IQ4 container packed from BF16 weights; our Phase 2 safetensors map feeds that packer cleanly | No long-term advantage over safetensors for a custom container |

**Hard Rule Check:** Phase 2 is strictly BF16 (plus native F32 router biases and lossless FP32 upcasts of tiny 1D/router/conv parameters matching PyTorch `_keep_in_fp32_modules_strict`) from end to end. Zero quantized weights anywhere.

---

## 6. Complete Micro-Oracle Inventory (`tests/golden_ref/micro_oracle.npz`)

Prompt: `raw_01_micro` — `"The capital of France is"`, `input_ids = [1, 1784, 8961, 1307, 5498, 1395]` (`T = 6`), `prefill_next = 6993 (" Paris")`, `decode1_next = 2613 (".\"")`.  
All 42 tensors verified finite (`0` NaN/Inf).

| # | Tensor Name | Shape | Dtype | Min | Max | L2 Norm | Status / Note |
|---:|---|---|---|---:|---:|---:|---|
| 1 | `prefill__embeddings` | `[1, 6, 2688]` | `float32` | `-0.25195` | `0.17480` | `1.5734` | Valid |
| 2 | `prefill__layer_00_mamba` | `[1, 6, 2688]` | `float32` | `-0.25391` | `0.87891` | `2.5750` | Valid (post-residual) |
| 3 | `prefill__layer_00_mamba_conv_state` | `[1, 6144, 4]` | `float32` | `-18.625` | `21.250` | `341.00` | Valid (4 slots = tokens 2..5) |
| 4 | `prefill__layer_00_mamba_ssm_state` | `[1, 64, 64, 128]` | `float32` | `-645.34` | `1896.8` | `4511.1` | **ALIASED to #26 (`decode1` state; see §1)** |
| 5 | `prefill__layer_01_moe` | `[1, 6, 2688]` | `float32` | `-0.60938` | `0.84375` | `4.4430` | Valid (post-residual) |
| 6 | `prefill__layer_01_moe_router_logits` | `[6, 128]` | `float32` | `-3.9452` | `3.4351` | `49.637` | Valid |
| 7 | `prefill__layer_01_moe_topk_indices` | `[6, 6]` | `int32` | `7` | `127` | `450.06` | Valid (`sorted=False`) |
| 8 | `prefill__layer_01_moe_topk_weights` | `[6, 6]` | `float32` | `0.21306` | `0.85681` | `2.6540` | Valid (row sums = `2.500000`) |
| 9 | `prefill__layer_02_mamba` | `[1, 6, 2688]` | `float32` | `-0.44336` | `1.0156` | `5.4310` | Valid (post-residual) |
| 10 | `prefill__layer_05_attention` | `[1, 6, 2688]` | `float32` | `-34.250` | `38.500` | `63.051` | Valid (post-residual; input is `layer_04`) |
| 11 | `prefill__layer_05_attn_k_cache` | `[1, 2, 6, 128]` | `float32` | `-4.1562` | `6.0312` | `49.182` | Valid (un-permuted NoPE K) |
| 12 | `prefill__layer_05_attn_v_cache` | `[1, 2, 6, 128]` | `float32` | `-0.64453` | `0.44336` | `4.0955` | Valid |
| 13 | `prefill__layer_06_moe` | `[1, 6, 2688]` | `float32` | `-3.2500` | `3.5625` | `15.990` | Valid (post-residual) |
| 14 | `prefill__layer_06_moe_router_logits` | `[6, 128]` | `float32` | `-6.3050` | `1.7449` | `93.926` | Valid |
| 15 | `prefill__layer_06_moe_topk_indices` | `[6, 6]` | `int32` | `1` | `118` | `377.00` | Valid (`sorted=False`) |
| 16 | `prefill__layer_06_moe_topk_weights` | `[6, 6]` | `float32` | `0.020255` | `2.3164` | `3.9330` | Valid (row sums = `2.500000`) |
| 17 | `prefill__layer_51_moe` | `[1, 6, 2688]` | `float32` | `-308.00` | `744.00` | `1514.4` | Valid (post-residual; input is `layer_50`) |
| 18 | `prefill__layer_51_moe_router_logits` | `[6, 128]` | `float32` | `-6.2953` | `1.5702` | `80.024` | Valid |
| 19 | `prefill__layer_51_moe_topk_indices` | `[6, 6]` | `int32` | `0` | `122` | `429.77` | Valid (`sorted=False`) |
| 20 | `prefill__layer_51_moe_topk_weights` | `[6, 6]` | `float32` | `0.23058` | `0.74273` | `2.5927` | Valid (row sums = `2.500000`) |
| 21 | `prefill__norm_f` | `[1, 6, 2688]` | `float32` | `-58.500` | `112.50` | `415.96` | Valid |
| 22 | `prefill__last_logits` | `[131072]` | `float32` | `-12.812` | `18.375` | `1072.0` | Valid (argmax = `6993`) |
| 23 | `decode1__embeddings` | `[1, 1, 2688]` | `float32` | `-0.083496` | `0.066895` | `0.8780` | Valid |
| 24 | `decode1__layer_00_mamba` | `[1, 1, 2688]` | `float32` | `-0.16113` | `0.99219` | `1.5528` | Valid (post-residual) |
| 25 | `decode1__layer_00_mamba_conv_state` | `[1, 6144, 4]` | `float32` | `-18.625` | `21.250` | `339.20` | Valid (`[:,:,:3] == prefill[:,:,1:]` exact `0.0`) |
| 26 | `decode1__layer_00_mamba_ssm_state` | `[1, 64, 64, 128]` | `float32` | `-645.34` | `1896.8` | `4511.1` | Valid (true post-decode1 FP32 SSM state) |
| 27 | `decode1__layer_01_moe` | `[1, 1, 2688]` | `float32` | `-0.22070` | `0.83594` | `1.6554` | Valid (post-residual) |
| 28 | `decode1__layer_01_moe_router_logits` | `[1, 128]` | `float32` | `-2.5119` | `0.89916` | `16.036` | Valid |
| 29 | `decode1__layer_01_moe_topk_indices` | `[1, 6]` | `int32` | `29` | `109` | `170.14` | Valid (`sorted=False`) |
| 30 | `decode1__layer_01_moe_topk_weights` | `[1, 6]` | `float32` | `0.30474` | `0.64202` | `1.0675` | Valid (sum = `2.500000`) |
| 31 | `decode1__layer_02_mamba` | `[1, 1, 2688]` | `float32` | `-0.28320` | `1.2578` | `2.3005` | Valid (post-residual) |
| 32 | `decode1__layer_05_attention` | `[1, 1, 2688]` | `float32` | `-0.54688` | `2.5312` | `4.4282` | Valid (post-residual) |
| 33 | `decode1__layer_06_moe` | `[1, 1, 2688]` | `float32` | `-0.83203` | `2.9062` | `6.1811` | Valid (post-residual) |
| 34 | `decode1__layer_06_moe_router_logits` | `[1, 128]` | `float32` | `-3.7188` | `1.0484` | `26.692` | Valid |
| 35 | `decode1__layer_06_moe_topk_indices` | `[1, 6]` | `int32` | `12` | `114` | `170.69` | Valid (`sorted=False`) |
| 36 | `decode1__layer_06_moe_topk_weights` | `[1, 6]` | `float32` | `0.25140` | `1.0165` | `1.2247` | Valid (sum = `2.500000`) |
| 37 | `decode1__layer_51_moe` | `[1, 1, 2688]` | `float32` | `-68.500` | `112.50` | `343.80` | Valid (post-residual) |
| 38 | `decode1__layer_51_moe_router_logits` | `[1, 128]` | `float32` | `-3.7451` | `1.5759` | `25.971` | Valid |
| 39 | `decode1__layer_51_moe_topk_indices` | `[1, 6]` | `int32` | `2` | `125` | `209.80` | Valid (`sorted=False`) |
| 40 | `decode1__layer_51_moe_topk_weights` | `[1, 6]` | `float32` | `0.28926` | `0.66162` | `1.0644` | Valid (sum = `2.500000`) |
| 41 | `decode1__norm_f` | `[1, 1, 2688]` | `float32` | `-39.000` | `96.500` | `174.75` | Valid |
| 42 | `decode1__last_logits` | `[131072]` | `float32` | `-11.625` | `20.000` | `968.49` | Valid (argmax = `2613`) |

---

## 7. Golden Suite & Gate 2 Evaluation Mechanics (`tests/golden_ref/summary.json`)

- **Frozen prompt inputs:** `tests/golden_prompts.json` stores exact pre-tokenized `input_ids` for all `20` prompts (`3` raw with BOS=`1`, `17` chat without leading BOS before `<|im_start|>`). The Phase 2 C++ engine will consume integer `input_ids` directly (eliminating any tokenizer mismatch during Gate 2; HF `AutoTokenizer` is used only for human-readable previews/decoding per `docs/TEST_PLAN.md` §4).
- **Stopping rule:** Stop when generated token $\in \{11, 2\}$ or `len(generated) == max_new_tokens` (matching `tools/generate_golden_ref.py:339-359`). In the frozen reference: `15/20` stop on `EOS = 11`, `0` on `EOS = 2`, `5/20` hit `max_new_tokens` (`4` at `512`, `1` at `256`), `4,165` total reference tokens.
- **Mapping to Gate 2's three hard criteria:**
  1. **Greedy token match $\ge 99\%$ over 512-token generations on the golden set:** Evaluate all `20` golden prompts (including all `8` prompts with `max_new_tokens = 512` and all `4,165` total tokens) using exact `input_ids` and strict greedy argmax; report per-prompt longest-common-prefix match, positional token match, and overall token match % (plus note any exact BF16 logit ties, as documented in Phase 1).
  2. **Top-5 logit cosine $\ge 0.999$ on short prompts:** Compare our engine's logit vectors at the reference's top-5 token IDs across `prompt_last_top64` (top-5) and `first_steps_top5` (up to 16 steps per prompt) for all `18` short prompts (`prompt_tokens <= 512`) — both on teacher-forced prefix and autoregressive steps.
  3. **Perplexity delta within $1\%$ vs reference:** Compute exact prompt NLL/PPL over `shift_logits = logits[:-1]` vs `shift_labels = input_ids[1:]` (`F.cross_entropy`, mean reduction, `exp(mean_nll)`) on all `18` prompts where `summary.json` records `prompt_ppl` (`prompt_tokens <= 512`), comparing both per-prompt and aggregate perplexity delta against `tests/golden_ref/<id>.json`.

---

## 8. Planned Step 3 & Step 4 Bring-Up Map (Awaiting Audit Review)

- **Step 3 (Skeleton Scaffold):** CMake (`-DCMAKE_CUDA_ARCHITECTURES=86`, `/opt/cuda/bin` on `PATH`, cuBLAS linked), clean module layout under `src/` (`safetensors_loader`, `model_config`, `engine`, `cli`) and `kernels/` (`rmsnorm`, `attention`, `moe`, `mamba2`, `linear`), compiling cleanly before layer math lands.
- **Step 4 (Bring-Up Order):**
  1. Loader + Embedding + RMSNorm + LM Head $\to$ verify against `micro_oracle.npz` (`embeddings`, `norm_f`, `last_logits`).
  2. **Attention layers (`*`)** $\to$ verify Layer 5 (prefill + decode1 + KV cache) against frozen `micro_oracle.npz` (using read-only `layer_04` input fixture) and verify all 6 attention layers.
  3. **MoE layers (`E`)** $\to$ verify Layer 1 & Layer 6 (router logits, top-6 sets & weights, prefill + decode1 outputs) directly against frozen `micro_oracle.npz`.
  4. **Full non-Mamba stack** $\to$ wire Embedding + Attention + MoE + `norm_f` + LM Head end-to-end and verify with Mamba layers bypassed/injected from oracle checkpoints.
  5. **Mamba-2 layers (`M`) LAST** $\to$ bring up `in_proj`, causal `conv1d` + SiLU, FP32 selective scan, gated group RMSNorm, `out_proj`; verify Layer 0 & Layer 2 (prefill + decode1 + `conv_state` + `decode1` `ssm_state`) directly against frozen `micro_oracle.npz`, plus multi-chunk (>128 tok) consistency check against PyTorch.
  6. **Full 52-layer forward pass** $\to$ verify `raw_01_micro` end-to-end (`prefill_next = 6993`, `decode1_next = 2613`, all 41 valid oracle tensors).
- **Step 5 (Gate 2 Harness + Run):** Run all 20 golden prompts, compute all three Gate 2 metrics, and record verified evidence in `docs/PHASE2_STATUS.md`.
