# Phase 2 Execution Status — Correctness Skeleton (BF16, sm_86)

**Branch:** `phase2-correctness-skeleton` (branched from `phase1-llamacpp-baseline` tip `93c5d68`)
**Model:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`NemotronHForCausalLM`, BF16 end-to-end in Phase 2)
**Scope:** Standalone C++/CUDA (`-arch=sm_86`, CMake) BF16 correctness skeleton; bring-up order Attention + MoE first, Mamba-2 last; verified per layer type against `tests/golden_ref/micro_oracle.npz` before full 52-layer forward and Gate 2.
**Gate 2 Criteria (hard):** Greedy token match >= 99% over 512-token generations on `tests/golden_prompts.json`; top-5 logit cosine >= 0.999 on short prompts; perplexity delta <= 1% vs reference. Zero performance/optimization work prior to Gate 2 pass.

> **Reader note:** This is a contemporaneous work log. Names in it (Mabel — coordinating/reviewing agent; Carbon — independent review model; the build seat — implementing coding agent) are explained in `docs/DEVELOPMENT.md`.

## Progress Log

### [2026-12-19T05:52:24-05:00] Step 1 — Branch, Housekeeping & GPU Pre-Check (COMPLETE)
- Created and checked out local branch `phase2-correctness-skeleton` from `phase1-llamacpp-baseline` tip `93c5d68`.
- Committed pending `docs/STEERING_BRIEF.md` amendments (standing grant, session rotation, model policy) as standalone docs commit `5018437`.
- Note: untracked handoff file `docs/handoffs/phase1-to-phase2.md` left untouched as-is.
- **GPU check (`nvidia-smi`):** NVIDIA GeForce RTX 3070 (`8192 MiB` total, `445 MiB` used, **`7409 MiB` free**, `0%` GPU util). Active processes: desktop/GUI only (`kwin_wayland` 70 MiB, `Xwayland` 3 MiB, `steam`/`steamwebhelper` 89 MiB). **the host's other GPU workloads are not running** — GPU is available.
- **Result:** PASS. Branch clean and ready for Step 2.
- **Next action:** Step 2 — Oracle & Math Audit (`tests/golden_ref/summary.json`, all 42 tensors in `tests/golden_ref/micro_oracle.npz`, checkpoint `config.json`, HF `transformers` + `llama.cpp` reference `NemotronH` math, and BF16 weight source decision) documented in `docs/phase2_audit.md`, then pause for review before starting kernel code.

### [2026-12-19T06:01:19-05:00] Step 2 — Oracle & Math Audit (COMPLETE — PAUSED FOR REVIEW)
- Wrote `docs/phase2_audit.md` and reproducible read-only verification script `tools/audit_phase2.py` (all checks passed, CPU-only).
- **Verified artifacts:** `tests/golden_ref/summary.json` (20/20 prompts, 4,165 ref tokens, 8 at `max_new_tokens=512`, 18 with `prompt_ppl`, 15 EOS=11 / 0 EOS=2), all 42 tensors in `tests/golden_ref/micro_oracle.npz` (0 NaN/Inf), `models/Nemotron-Labs-Cascade-3-30B-A3B/config.json`, all 6,243 tensors across 13 safetensors shards (`0` schema/shape/dtype mismatches), `transformers==5.27.1` native `modeling_nemotron_h.py`, NVIDIA bundled `modeling_nemotron_h.py`, and `tools/llama.cpp` (`nemotron-h.cpp`, `mamba-base.cpp`, `llama-graph.cpp`, `conversion/nemotron.py`).
- **BF16 source decision:** **HF Safetensors (`models/Nemotron-Labs-Cascade-3-30B-A3B/`)** chosen over `BF16.gguf`. Empirical byte-check proved `BF16.gguf` has `LlamaModel.permute()` applied to all 12 `attn_q`/`attn_k` tensors despite Cascade-3 being true NoPE, which would break direct K-cache parity against `prefill__layer_05_attn_k_cache` in `micro_oracle.npz`. Direct safetensors loading guarantees 100% bit-exact weights to the Phase 0 oracle, zero converter coupling, and native `[out, in]` PyTorch layout (~150 LOC JSON + `mmap` loader). Strictly BF16 end-to-end (plus native F32 router biases and lossless FP32 upcasts of small 1D/router/conv parameters).
- **Two micro-oracle findings documented up front (frozen `tests/golden_ref/` untouched):**
  1. `prefill__layer_00_mamba_ssm_state` in `micro_oracle.npz` is byte-identical (`max_abs=0.0`) to `decode1__layer_00_mamba_ssm_state` due to missing `.copy()` on a CPU FP32 tensor view in `tools/generate_golden_ref.py:423`. All 41 other tensors are distinct and verified valid (`decode1__layer_00_mamba_ssm_state` is the true post-decode1 FP32 SSM state).
  2. `micro_oracle.npz` hooks layers `{0, 1, 2, 5, 6, 51}`, so Layer 5 Attention has frozen outputs + KV caches in `micro_oracle.npz`, but not its input (`layer_04_mamba`). Plan for Step 4 Attention-first bring-up: generate a separate read-only `tests/phase2_layer_inputs.npz` (without touching `tests/golden_ref/`) capturing `layer_04_mamba` and verifying PyTorch Layer 5 reproduces frozen `micro_oracle.npz` `layer_05_*` to `0.0`.
- **Standalone reference math verified (`tools/audit_phase2.py`):** Embeddings, router logits, conv states, and `norm_f` match `micro_oracle.npz` at `0.0` (`cos=1.00000000`); MoE L1/L6 top-6 sets match 100% (`cos >= 0.999968` with FP32 accum, `0.0` with BF16 `index_add_`); unified FP32 sequential Mamba-2 scan matches L0/L2 prefill + decode1 outputs and `decode1` SSM state at `cos >= 0.999993`.
- **Result:** PASS. Audit complete; pausing here for Mabel's review before starting Step 3 (skeleton scaffold & kernel code).
- **Next action:** Wait for review/go-ahead on `docs/phase2_audit.md` (specifically confirming HF safetensors loader decision and the read-only `tests/phase2_layer_inputs.npz` fixture plan for Attention Layer 5), then proceed to Step 3 (CMake/CUDA `sm_86` scaffold).

### [2026-12-19T06:06:33-05:00] Step 3 — Skeleton Scaffold & Empty Green Build (COMPLETE)
- Audit review received and committed (`docs/PHASE2_AUDIT_REVIEW.md`, APPROVED).
- **Deliberate MoE accumulation dtype choice (per review note #1):** We choose **FP32 accumulation across the 6 active routed experts** (`routed_f32 += w_k * float(y_e)`, then cast to BF16 and add `shared_out` BF16 -> BF16 block residual), kept **100% consistent between prefill and decode**. Rationale: order-independent across expert iteration order, avoids intermediate 7-bit mantissa cancellation, matches Phase 3's planned kernel semantics, and already verified at `cos >= 0.999968` on `layer_06_moe` and `cos >= 0.999996` on `layer_01_moe`.
- **Scaffold created:**
  - `CMakeLists.txt` (C++17 / CUDA 17, `CMAKE_CUDA_ARCHITECTURES 86` only, links `CUDA::cudart` and `CUDA::cublas`)
  - `tools/build_phase2.sh` (exports `/opt/cuda/bin` on `PATH`, Ninja build, `ldd` CUDA 13 linkage check)
  - `src/`: `common.h`, `json_min.h/.cpp`, `model_config.h/.cpp`, `safetensors_loader.h/.cpp`, `runtime_state.h/.cpp`, `engine.h/.cpp`, `main.cpp`
  - `kernels/`: `kernels.h`, `linear.cu`, `rmsnorm.cu`, `attention.cu`, `moe.cu`, `mamba2.cu`
- **Build & empty smoke verification (`bash tools/build_phase2.sh && ./build/cascade_engine --self-test-empty`):**
  - Clean green build (0 warnings, 0 errors), CUDA `13.5.79` (`nvcc`), GCC `16.2.1`, Ninja `1.13.2`, `--generate-code=arch=compute_86,code=[compute_86,sm_86]`.
  - Clean CUDA 13 linkage: `libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`.
  - GPU check (`nvidia-smi` clean: `445 MiB` used / `7410 MiB` free; the host's other GPU workloads not running): detected `NVIDIA GeForce RTX 3070 (sm_86, 7.67 GiB VRAM)`, `7249.6 MiB` free via `cudaMemGetInfo`, `CUDA runtime=13050, cuBLAS=131100`, `scaffold_ping() = 86 -> PASS`.
- **Result:** PASS. Empty scaffold compiles and runs cleanly on `sm_86`.
- **Next action:** Step 4a — Implement JSON parser, `ModelConfig`, HF Safetensors BF16 loader, Embedding, RMSNorm, `linear_bf16`, and LM Head; verify against frozen `tests/golden_ref/micro_oracle.npz` (`embeddings`, `norm_f`, `last_logits`). Also generate the read-only anchored Layer-04 input fixture (`tests/phase2_layer_inputs.npz`, frozen `tests/golden_ref/` untouched) for Step 4b Attention-first bring-up.

### [2026-12-19T06:09:55-05:00] Step 4a — Loader, Embeddings, RMSNorm, Linear & LM Head + Anchored Input Fixture (COMPLETE — PASS)
- Implemented zero-dependency JSON parser (`src/json_min.cpp`), `ModelConfig` loader/validator (`src/model_config.cpp`), HF Safetensors BF16 multi-shard `mmap` + VRAM core uploader (`src/safetensors_loader.cpp`), persistent GPU state allocator (`src/runtime_state.cpp`), cuBLAS GEMM wrappers (`kernels/linear.cu`, `CUBLAS_PEDANTIC_MATH` + `CUBLAS_COMPUTE_32F`), Embedding/RMSNorm/cast/residual kernels (`kernels/rmsnorm.cu`), and `forward_embeddings` / `forward_lm_head` (`src/engine.cpp`).
- **Full 52-layer core load on RTX 3070 (`tests/test_phase2_bringup.py --stage 4a --all-core`):**
  - Indexed `6,243/6,243` tensors across 13 safetensors shards (`0` shape/dtype mismatches); resident BF16+FP32 core = `4,219.05 MiB` (`4.120 GiB`), state = `49.66 MiB`, workspace = `0.66 MiB`, **`2,847.6 MiB` VRAM still free** out of `7,853.6 MiB`.
  - `prefill__embeddings`: `max_abs = 0.0000e+00`, `cos = 1.00000000` (bit-exact)
  - `decode1__embeddings`: `max_abs = 0.0000e+00`, `cos = 1.00000000` (bit-exact)
  - `prefill__norm_f`: `max_abs = 0.0000e+00`, `cos = 1.00000000` (bit-exact)
  - `decode1__norm_f`: `max_abs = 0.0000e+00`, `cos = 1.00000000` (bit-exact)
  - `prefill__last_logits`: `max_abs = 3.1243e-02`, `rel_l2 = 1.6452e-03`, `cos = 0.99999865`, **`top5_cos = 0.99999967`**, exact top-5 `[6993, 1261, 1058, 1603, 2880]`
  - `decode1__last_logits`: `max_abs = 6.0690e-02`, `rel_l2 = 1.6593e-03`, `cos = 0.99999862`, **`top5_cos = 0.99999923`**, exact argmax `2613`
- **Read-only anchored Phase 2 fixture (`tools/generate_phase2_fixture.py` -> `tests/phase2_layer_inputs.npz`, 47 supplementary tensors, 2.51 MB; frozen `tests/golden_ref/` 100% untouched):**
  - Verified **`0.000000e+00` bit-exact anchor match on 19/19 overlapping non-aliased tensors** against frozen `tests/golden_ref/micro_oracle.npz` (including `layer_05_attention`, `layer_05_attn_k_cache`, `layer_05_attn_v_cache`).
  - Confirmed un-aliased `prefill__layer_00_mamba_ssm_state_true` differs from `decode1__layer_00_mamba_ssm_state` by `max_abs = 243.4910`.
- **Result:** PASS.
- **Next action:** Step 4b — Bring up NoPE GQA Attention layers (`kernels/attention.cu`, `forward_attention_layer`), verify Layer 5 prefill + decode1 + KV cache against frozen `tests/golden_ref/micro_oracle.npz` and verify all 6 attention layers `{5, 12, 19, 26, 33, 42}`.

### [2026-12-19T06:14:07-05:00] Step 4b — NoPE GQA Attention Layers {5, 12, 19, 26, 33, 42} (COMPLETE — PASS)
- Implemented `kernels/attention.cu` (`kv_cache_append_bf16`, exact FP32 online-softmax causal `gqa_causal_attention_bf16` for 32 Q / 2 KV heads, `head_dim = 128`, NoPE, scale `1/sqrt(128)`) and `CascadeEngine::forward_attention_layer` (`src/engine.cpp`).
- **Key numerical finding & fix during bring-up:** On the initial run, `decode1__layer_19_attention` failed our `1e-2` `rel_l2` check (`rel_l2 = 1.526e-2`, `cos = 0.999886`). Root-cause diagnosis against PyTorch CPU & CUDA proved that cuBLAS's default BF16 Split-K reduction (`allow_bf16_reduced_precision_reduction`) rounds partial K-slices to BF16 before summing (`~2.5e-3` extra error per GEMM), shifting head-25 attention scores (~`158.4`) by `0.177` (a ~5% softmax split shift). Setting `CUBLAS_PEDANTIC_MATH | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION` + `CUBLAS_COMPUTE_32F_PEDANTIC` eliminated the Split-K BF16 reduction error across all GEMMs (`k_cache`/`v_cache` dropped to **`0.0000e+00`** / `cos = 1.00000000`).
- **Verified results (`tests/test_phase2_bringup.py --stage 4b`, 36/36 tensors PASS; GPU clean `445 MiB` used / `7410 MiB` free):**
  - Frozen `micro_oracle.npz` Layer 5:
    - `prefill__layer_05_attention`: `max_abs = 3.9062e-03`, `rel_l2 = 1.6213e-04`, **`cos = 0.99999999`**
    - `prefill__layer_05_attn_k_cache`: `max_abs = 2.3842e-07`, `rel_l2 = 4.8477e-09`, **`cos = 1.00000000`**
    - `prefill__layer_05_attn_v_cache`: `max_abs = 0.0000e+00`, `rel_l2 = 0.0000e+00`, **`cos = 1.00000000`**
    - `decode1__layer_05_attention`: `max_abs = 9.7656e-04`, `rel_l2 = 1.3718e-03`, **`cos = 0.99999906`**
  - All 6 attention layers `{5, 12, 19, 26, 33, 42}` (prefill + cached decode1 + K/V caches): **36/36 PASS**, all 12 K/V caches **`cos = 1.00000000`**, all 12 layer outputs `cos >= 0.99999744` (`decode1__layer_19_attention` = `rel_l2 = 2.26e-3`, matching PyTorch CPU eager vs SDPA `2.25e-3`).
- **Result:** PASS.
- **Next action:** Step 4c — Bring up MoE layers (`kernels/moe.cu`, `forward_moe_layer` with FP32 routed-expert accumulation, consistent across prefill and decode) and verify Layer 1, Layer 6, and Layer 51 (router logits, top-6 sets/weights, post-residual outputs) directly against frozen `tests/golden_ref/micro_oracle.npz`.

### [2026-12-19T06:16:20-05:00] Step 4c — MoE Layers {1, 6, 51} (COMPLETE — PASS)
- Implemented `kernels/moe.cu` (`moe_router_topk_f32` with FP32 sigmoid + `e_score_correction_bias` selection + unbiased weight gather + normalize `sum + 1e-20` + `2.5` scale, `relu2_bf16_inplace`, `moe_gather_tokens_bf16`, `moe_scatter_weighted_add_bf16_to_f32`) and `CascadeEngine::forward_moe_layer` (`src/engine.cpp`) using grouped active-expert dispatch and **FP32 accumulation across the 6 routed experts** (consistent across prefill and decode) + shared expert (`relu2`, intermediate `3712`, scale `1.0`).
- **Verified results (`tests/test_phase2_bringup.py --stage 4c`, 18/18 checks PASS directly against frozen `tests/golden_ref/micro_oracle.npz`; GPU clean `445 MiB` used / `7409 MiB` free):**
  - `prefill__layer_01_moe`: `rel_l2 = 2.8883e-03`, `cos = 0.99999583`; router `cos = 1.00000000`, top-6 set 100% match (`max_w_diff = 8.94e-8`)
  - `decode1__layer_01_moe`: `rel_l2 = 2.1818e-03`, `cos = 0.99999763`; router `cos = 1.00000000`, top-6 set 100% match (`max_w_diff = 5.96e-8`)
  - `prefill__layer_06_moe`: `rel_l2 = 8.2278e-03`, `cos = 0.99996758`; router `cos = 1.00000000`, top-6 set 100% match (`max_w_diff = 2.38e-7`)
  - `decode1__layer_06_moe`: `rel_l2 = 2.1582e-03`, `cos = 0.99999767`; router `cos = 1.00000000`, top-6 set 100% match (`max_w_diff = 1.19e-7`)
  - `prefill__layer_51_moe`: `rel_l2 = 1.5867e-03`, `cos = 0.99999877`; router `cos = 1.00000000`, top-6 set 100% match (`max_w_diff = 2.09e-7`)
  - `decode1__layer_51_moe`: `rel_l2 = 8.3389e-04`, `cos = 0.99999965`; router `cos = 1.00000000`, top-6 set 100% match (`max_w_diff = 1.19e-7`)
  - Numbers reproduce our Python FP32-accum audit (`tools/audit_phase2.py`) to 8 decimal places.
- **Result:** PASS.
- **Next action:** Step 4d — Full non-Mamba stack verification (chaining Attention -> MoE -> ... -> `layer_51_moe` -> `norm_f` -> `lm_head` directly on GPU with Mamba outputs injected from oracle checkpoints, confirming clean multi-layer GPU handoff before touching Mamba-2).

### [2026-12-19T06:17:38-05:00] Step 4d — Full Non-Mamba Stack Verification (COMPLETE — PASS)
- Loaded all 29 non-Mamba layers (6 Attention + 23 MoE) + Embeddings + `norm_f` + `lm_head` simultaneously in VRAM (`2,517.69 MiB` core, `4,619.9 MiB` free out of `7,853.6 MiB`; `nvidia-smi` clean: `400 MiB` used / `7454 MiB` free).
- **Verified results (`tests/test_phase2_bringup.py --stage 4d`, ALL PASS against frozen `tests/golden_ref/micro_oracle.npz`):**
  - Direct GPU-chained `L5 (Attn) -> L6 (MoE)` (prefill + cached decode1, zero host round-trip):
    - `prefill`: L5 `cos = 0.99999999` -> L6 `cos = 0.99996670`, `topk_set_match = True`
    - `decode1`: L5 `cos = 0.99999906` -> L6 `cos = 0.99999481`, `topk_set_match = True`
  - Direct GPU-chained `L51 (MoE) -> norm_f -> lm_head` (prefill + decode1):
    - `prefill`: L51 `cos = 0.99999877` -> `norm_f cos = 0.99999943` -> `logits cos = 0.99999854`, `top5_cos = 0.99999965`, exact argmax `6993`
    - `decode1`: L51 `cos = 0.99999965` -> `norm_f cos = 0.99999977` -> `logits cos = 0.99999833`, `top5_cos = 0.99999928`, exact argmax `2613`
  - All-29 non-Mamba sequential smoke pass: finite (`0` NaN/Inf, norm `1409.26`).
- **Result:** PASS. Non-Mamba stack is solid end-to-end.
- **Next action:** Step 4e — Bring up Mamba-2 layers LAST (`kernels/mamba2.cu`, `forward_mamba_layer`: `in_proj`, causal `conv1d`+SiLU + 4-slot `conv_state`, unified FP32 selective scan + FP32 `ssm_state`, gated group RMSNorm with gate BEFORE norm, `out_proj`), verify Layer 0 & Layer 2 against frozen `tests/golden_ref/micro_oracle.npz` (and un-aliased prefill `ssm_state` in `tests/phase2_layer_inputs.npz`), plus a multi-chunk (`T = 210 > 128`) prefill verification against PyTorch.

### [2026-12-19T06:20:05-05:00] Step 4e — Mamba-2 Layers LAST (COMPLETE — PASS)
- Implemented `kernels/mamba2.cu` (`mamba2_conv1d_silu` kernel=4 / groups=6144 with 4-slot FP32 `conv_state`, unified warp-register FP32 `mamba2_ssm_scan_f32` with `d_state = 128` + `D` skip, and `mamba2_gated_group_rmsnorm` with `norm_before_gate = False`, `n_groups = 8`, `group_size = 512`, `eps = 1e-5`) and `CascadeEngine::forward_mamba_layer` (`src/engine.cpp`).
- **Verified results (`tests/test_phase2_bringup.py --stage 4e`, 10/10 checks PASS on first run; GPU clean `346 MiB` used / `7508 MiB` free):**
  - Frozen `micro_oracle.npz` Layer 0 & Layer 2:
    - `prefill__layer_00_mamba`: `max_abs = 9.7656e-04`, `rel_l2 = 2.9440e-03`, **`cos = 0.99999571`**
    - `decode1__layer_00_mamba`: `max_abs = 4.8828e-04`, `rel_l2 = 2.4577e-03`, **`cos = 0.99999699`**
    - `prefill__layer_02_mamba`: `max_abs = 3.9062e-03`, `rel_l2 = 2.8283e-03`, **`cos = 0.99999602`**
    - `decode1__layer_02_mamba`: `max_abs = 1.9531e-03`, `rel_l2 = 3.6632e-03`, **`cos = 0.99999329`**
    - `prefill__layer_00_mamba_conv_state`: `rel_l2 = 2.5657e-05`, **`cos = 1.00000000`**
    - `decode1__layer_00_mamba_conv_state`: `rel_l2 = 1.1520e-05`, **`cos = 1.00000000`**
    - `decode1__layer_00_mamba_ssm_state`: `rel_l2 = 1.8227e-03`, **`cos = 0.99999894`**
  - Un-aliased prefill SSM state (anchored `tests/phase2_layer_inputs.npz`):
    - `prefill__layer_00_mamba_ssm_state_true`: `rel_l2 = 1.9079e-03`, **`cos = 0.99999882`**
  - Multi-chunk (`T = 210 > 128`, `raw_03_mamba_multichunk` Layer 0 vs PyTorch `mamba2_chunk_scan(chunk_size=128)`):
    - Output: `max_abs = 3.9062e-03`, `rel_l2 = 2.7857e-03`, **`cos = 0.99999612`**
    - Final FP32 SSM state: `rel_l2 = 1.0078e-03`, **`cos = 0.99999969`**
  - Residuals match our Step 2 math audit to 8 decimal places (no divergence beyond documented BF16 `dt`/`dBx` rounding).
- **Result:** PASS. All three layer families (`*`, `E`, `M`) verified individually against the oracle.
- **Next action:** Step 4f — Assemble full 52-layer forward pass (`CascadeEngine::forward_tokens`, including chunked prefill support + greedy generation loop) and verify all 41 non-aliased tensors of frozen `tests/golden_ref/micro_oracle.npz` end-to-end on `raw_01_micro` (prefill + cached decode1).

### [2026-12-19T06:26:49-05:00] Step 4f — Full 52-Layer End-to-End Forward Pass (COMPLETE — PASS)
- Wired complete 52-layer chunked forward pass (`CascadeEngine::forward_tokens`, exact FP64 prompt NLL/PPL over shift positions, optional layer hooks) and verified end-to-end against all 41 non-aliased frozen tensors of `tests/golden_ref/micro_oracle.npz` + true prefill SSM state (`tests/phase2_layer_inputs.npz`).
- **Key Mamba-2 BF16 boundary refinement during Step 4f bring-up (directly honoring Review Note #2):**
  - On the initial 52-layer run with pure FP32 `conv1d`/`SiLU`/`dt` in `kernels/mamba2.cu`, Layer 0 Mamba's `rel_l2 = 3.27e-3` on `raw_01_micro` token 1 shifted Layer 1 MoE router score by `4.92e-4`, flipping a `2.78e-4` tie between expert 14 (rank 6: `57.528610`) and expert 12 (rank 7: `57.528332`), which pushed 6-token `prompt_ppl` to `105.99` and flipped decode1's 0.25-logit tie (`1046` vs `2613`).
  - Ablation proved matching `modeling_nemotron_h.py`'s exact BF16 boundaries (`conv1d -> BF16 -> SiLU -> BF16` and `dt = softplus(dt_raw + dt_bias)` in BF16, while keeping the SSM state recurrence and `NemotronHRMSNormGated` multiply in FP32) cut Layer 0 prefill error **30×** (`rel_l2: 2.94e-3 -> 1.08e-4`, `cos = 0.99999999`) and prefill SSM state error **800×** (`rel_l2: 1.91e-3 -> 2.37e-6`, `cos = 1.00000000`)!
  - Full 52-layer layer-by-layer trace confirmed smooth error propagation across all 52 layers (`0..51`) with zero bugs (prefill `cos >= 0.99970` through Layer 51; decode1 `cos >= 0.99661` through Layer 51).
- **Verified results (`tests/test_phase2_bringup.py --stage 4f`, 41/41 frozen micro-oracle tensors + true prefill SSM state PASS; full 52-layer VRAM: core `4,219.05 MiB` + state `49.66 MiB` + workspace `44.68 MiB`, `2,904.9 MiB` VRAM free):**
  - All 6 MoE routing sets across prefill & decode1 (Layers 1, 6, 51): **100% exact top-6 set match**.
  - `prefill__last_logits`: **`top5_cos = 0.99999815`**, exact argmax **`6993`** (`" Paris"`).
  - `decode1__last_logits`: **`top5_cos = 0.99997976`**, exact argmax **`2613`** (`".\""`).
  - `prompt_ppl`: **`74.875367` vs ref `75.457766` (delta = `0.7718%`, under 1.0%)**.
  - Re-ran Step 4e (`--stage 4e`): **10/10 PASS**, `T = 210` multi-chunk Layer 0 tightened to `out cos = 0.99999991`, `ssm cos = 1.00000000` (`rel_l2 = 2.91e-5`).
- **Result:** PASS. Step 4 bring-up complete across all layer families and full 52-layer forward pass.
- **Next action:** Step 5 — Build Gate 2 evaluation CLI (`--eval-golden`) and automated Gate 2 scoring harness (`tests/run_gate2.py`), run all 20 frozen prompts (`tests/golden_prompts.json` vs `tests/golden_ref/`), and record verified Gate 2 results (greedy token match, top-5 logit cosine, perplexity delta) in `docs/PHASE2_STATUS.md` and `docs/phase2_gate2.md`.

### [2026-12-19T06:40:53-05:00] Step 5a — Gate 2 Harness, 3-Prompt Smoke & MoE BF16 `index_add_` Refinement (COMPLETE)
- Added single-load Gate 2 evaluation CLI (`--eval-golden` in `src/main.cpp`) and automated scoring harness (`tests/run_gate2.py`, computing greedy LCP + positional match, step-0 and multi-step top-5 logit cosine, and per-prompt + token-weighted corpus perplexity delta).
- **3-prompt smoke check (`raw_01_micro`, `chat_01_instruct_short`, `code_02_cuda_sm86`) & root-cause audit:**
  - Initial FP32 MoE accumulation got `code_02_cuda_sm86 = 71/71 (100%)`, `chat_01 = 43/63 (68.3%)`, `raw_01 = 46/115 (40.0%)`, `step0 top5_cos >= 0.99991`, but `corpus_ppl_delta = +1.57%` (`chat_01 = +2.20%`). Layer-by-layer trace showed Attention & Mamba stayed flat while MoE layers jumped (`L1/L3/L6` -> expert flip on `chat_01` token 35 at `L8`).
  - **Deliberate MoE accumulation dtype update (per Review Note #1):** Switched `kernels/moe.cu` (`moe_scatter_weighted_add_bf16`) from FP32 accumulation to **exact HF BF16 `index_add_` in ascending expert-ID order `0..127`**, kept **100% consistent between prefill and decode**.
  - **Measured impact:**
    - Isolated Step 4c MoE checks: **5/6 checks (`prefill`/`decode1` L1, `decode1` L6, `prefill`/`decode1` L51) became `0.0000e+00` bit-exact** (`prefill` L6 = `6.83e-5`, `cos = 1.00000000`).
    - Full 52-layer `decode1` Layer 51 error dropped **4×** (`rel_l2: 8.30e-2 -> 2.05e-2`, `cos: 0.9966 -> 0.99979`), `decode1__last_logits` jumped to `cos = 0.99988`, `top5_cos = 0.999999`, `prefill__last_logits` matched all 5 top-5 tokens `[6993, 1261, 1058, 1603, 2880]`.
    - 3-prompt smoke `corpus_ppl_delta` dropped from `1.57%` to `1.16%` (`chat_01` dropped from `2.20%` to `1.01%`).
  - **Official PyTorch CUDA control experiment (`transformers==5.27.1` on RTX 3070 with `allow_bf16_reduced_precision_reduction=False`):**
    - On `raw_01_micro` across all 52 layers (`0..51`), **52/52 layers of our CUDA engine are strictly closer to the PyTorch CPU BF16 oracle than official PyTorch CUDA is** (e.g. L0 `1.08e-4` vs `6.45e-4`, L24 `5.47e-3` vs `1.13e-2`, L51 `2.56e-2` vs `3.18e-2`).
    - On `chat_01_instruct_short`, official PyTorch CUDA got `PPL = 114.2475` (`+2.104%` delta vs CPU) while our engine got `113.0182` (`+1.006%` delta — 2× closer to CPU than PyTorch CUDA).
- **Result:** Harness verified clean; zero engine bugs found across all 52 layers.
- **Next action:** Step 5b — Launch full 20-prompt Gate 2 evaluation (`tests/run_gate2.py` -> `tests/phase2_gate2_results.json`, `docs/phase2_gate2.md`) in a verified clean GPU window and report the honest Gate 2 verdict.

### [2026-12-19T07:13:57-05:00] Step 5b — Full 20-Prompt Gate 2 Run (COMPLETE — GATE 2 FAIL, LINE STOPPED)
- **Command:** `.venv/bin/python tests/run_gate2.py` (binary `build/cascade_engine`, BF16 safetensors end-to-end, `sm_86`, `max_seq_len=10240`, `max_chunk=512`; wall time `1896.3s` = `31m 36s`).
- **GPU window verified clean before and after:**
  - Start: `RTX 3070, 8192 MiB, 247 MiB used, 7608 MiB free, 0% util` (`kwin_wayland` 38 MiB only; the host's other GPU workloads stopped).
  - End: `RTX 3070, 8192 MiB, 211 MiB used, 7644 MiB free, 0% util` (`kwin_wayland` 36 MiB only).
  - Engine VRAM footprint (`max_seq_len=10240`): core `4,219.0 MiB` + state `108.2 MiB` + workspace `106.9 MiB`, `2,853.4 MiB` free out of `7,853.6 MiB` (`0` OOMs, `0` crashes, `20/20` prompts completed, `15/20` stopped on `EOS=11`, `0/20` on `EOS=2`, `5/20` hit `max_new_tokens` — identical stop distribution to Phase 0 reference).
- **Artifacts:** `tests/phase2_gate2_results.json`, `docs/phase2_gate2.md`.
- **Gate 2 Verdict: FAIL (STOPPING THE LINE per AGENTS.md Rule 6 & Work Order):**
  - **Criterion 1 — Greedy token match >= 99% over 512-token generations:** **FAIL**
    - All 20 golden prompts: **`40.46%` LCP** (`1,685 / 4,165` ref tokens; `42.09%` positional match; `9/20` exact full-sequence matches).
    - 8 flagship `max_new_tokens=512` prompts: **`35.05%` LCP** (`1,137 / 3,244` ref tokens; `36.16%` positional match).
    - **9/20 prompts matched 100.00% bit-for-bit:** `state_01_registers` (`437/437`, `ppl_d=0.0245%`), `code_03_git_diff` (`134/134`), `code_02_cuda_sm86` (`71/71`), `long_02_needle_8k` (`59/59` after 9,888-token chunked prefill!), `chat_05_tool_call` (`52/52`), `state_03_kv_mutations` (`38/38`), `chat_04_json_structured` (`33/33`), `long_01_needle_2k` (`31/31` after 2,466-token prefill!), `chat_03_multiturn_instruct` (`28/28`) — plus `state_02_arithmetic_think` matched **`458/512` (`89.45%`)** consecutive tokens.
    - **Divergence evidence:** Every divergence inside the recorded 16-step top-5 window sits on a `0.25`-logit (2 BF16 ULP) tie in the Phase 0 reference (`term_03_git_recovery` step 0 `margin=0.25`, `chat_02_think_logic` step 5 `margin=0.25`, `term_01_systemd_debug` step 7 `margin=0.25`), and `raw_02_code_cont` diverges at the exact same step 75 (`2820` vs `1044`) where Phase 1's stock `llama.cpp BF16.gguf` and `IQ4_NL-ssmBF16.gguf` also diverged (`75/304`).
  - **Criterion 2 — Top-5 logit cosine >= 0.999 on short prompts:** **PASS**
    - 18 short prompts (`prompt_tokens <= 512`): step-0 min **`0.999331`**, mean **`0.999898`**; matched multi-step min **`0.999262`**.
    - Long-context prompts (`long_01`, `long_02`): step-0 top-5 cosine **`0.999968`** / **`0.999968`**.
  - **Criterion 3 — Perplexity delta <= 1.0% vs reference:** **MIXED — Corpus PASS (`0.1282%`), Max Single-Prompt FAIL (`6.8048%`)**
    - Token-weighted corpus PPL across all 18 prompts: **`35.070062` vs `35.025155` (`0.1282%` delta — PASS)**.
    - Single-prompt PPL delta: mean `2.0840%`, max **`6.8048%`** (`code_04_think_algo`, `T=50`: `74.4150` vs `69.6738`), followed by `term_02_bash_pipeline` (`4.56%`, `T=53`) and `chat_03_multiturn_instruct` (`4.29%`, `T=87`).
- **Diagnostic context & open review items (line stopped; no workarounds attempted):**
  1. All per-layer bring-up checks (`4a`–`4f`) passed with near-exact parity (`0.0` on embeddings/norm_f/5 of 6 MoE checks, `cos = 1.00000000` on all 12 attention K/V caches & Mamba-2 prefill SSM state, and `52/52` layers of `raw_01_micro` closer to CPU BF16 than official `transformers==5.27.1` PyTorch CUDA).
  2. Two open questions for Mabel + Carbon escalation review:
     - **(a) `code_04_think_algo` (`6.80%` single-prompt PPL delta):** Should we run the official PyTorch CUDA control on `code_04_think_algo` (and the 18 PPL prompts) to confirm whether single-prompt short-sequence PPL swings of `~2–7%` are pure BF16 MoE router tie sensitivity (matching PyTorch CUDA) or if any hidden discrepancy exists?
     - **(b) Autoregressive BF16 tie divergence vs Gate 2's 99% 512-token greedy bar:** Given that `52/52` layers are already closer to CPU BF16 than official PyTorch CUDA and every early divergence hits a `0.25`-logit tie (matching stock `llama.cpp BF16.gguf` on `raw_02` step 75), should we test (i) teacher-forced next-token greedy match across all 4,165 tokens, (ii) PyTorch CUDA control on the 8 × 512-token prompts, and/or (iii) matching PyTorch's BF16 `mamba2_selective_state_update` decode path (`dB`/`dBx`/`S@C` in BF16 vs our FP32 decode path), or obtain an explicit Gate 2 ruling from Mabel/Attila?
- **Result:** **GATE 2 FAIL — LINE STOPPED.** Zero optimization or Phase 3 work started. Waiting for Mabel + Carbon review.
- **Next action:** Wait for Mabel + Carbon review and explicit direction.

### [2026-12-19T08:26:05-05:00] Step 5c — Gate 2 Diagnostic Experiments 1–3 (COMPLETE — EVIDENCE ONLY, LINE STILL STOPPED)
- **Scope:** Diagnosis only per Mabel's review order. Zero kernel/math edits, zero criterion changes, zero re-scoring, zero optimization work. Gate 2 status remains **FAIL** pending Mabel + Carbon review and Attila's ruling.
- **Artifacts:** `docs/phase2_gate2_diagnostics.md`, `tests/phase2_gate2_diagnostics.json`, `tools/pt_cuda_runner.py` (with `0.0` bit-exact synthetic CUDA self-test vs upstream `NemotronHForCausalLM.from_pretrained(...).cuda()`), `tools/diag_exp3_mamba_raw01.py`, `tools/run_phase2_diagnostics.py`, read-only `--eval-teacher-forced` CLI in `src/main.cpp`.
- **GPU window verified clean throughout:** `RTX 3070`, `211 MiB` used / `7,643–7,644 MiB` free, `0%` util (`kwin_wayland` 36 MiB only; the host's other GPU workloads stopped).
- **Experiment 1 — Official PyTorch CUDA Control (`transformers==5.27.1`, BF16, `sdpa` on RTX 3070, scored identically vs Phase 0 CPU BF16 oracle):**
  - **8 × 512-tok flagship LCP % (`3,244` ref tok):** Our engine **`35.05%`** (`1,137/3,244`, pos `36.16%`) vs Official `PT-CUDA default (rpr=True)` **`30.73%`** (`997/3,244`, pos `32.33%`) vs Official `PT-CUDA rpr=off (rpr=False)` **`35.70%`** (`1,158/3,244`, pos `37.30%`).
  - **18-prompt Corpus PPL delta % (ref `35.0252`):** Our engine **`0.1282%`** (`35.0701`) vs `PT-CUDA rpr=True` **`1.3904%`** (`35.5121`) vs `PT-CUDA rpr=False` **`0.0287%`** (`35.0352`).
  - **18-prompt Mean / Max single-prompt PPL delta %:** Our engine `2.0840%` / **`6.8048%`** (`code_04_think_algo`) vs `PT-CUDA rpr=True` `2.3859%` / **`7.3625%`** (`code_01_python_bugfix`) vs `PT-CUDA rpr=False` `1.7963%` / **`5.9538%`** (`code_01_python_bugfix`).
  - **18-prompt Step-0 Top-5 Cosine (min / mean):** Our engine `0.999331` / `0.999898` vs `PT-CUDA rpr=True` `0.999541` / `0.999941` vs `PT-CUDA rpr=False` `0.999133` / `0.999916`.
- **Experiment 2 — Step-by-Step `T=1` Teacher-Forced Next-Token Match (All 20 prompts, all 4,165 ref tokens, with exact Phase 0 CPU BF16 margins replayed at all 95 unique mismatch steps):**
  - **Our Engine (`cascade_engine`):** **`4,108 / 4,165` (`98.63%`, 57 mismatches)**. CPU ref `top1-top2` margin at mismatches: `min = 0.000`, `median = 0.125`, `p90 = 0.500`, `max = 1.375` (`42/57` <= `0.25`, `53/57` <= `0.50`, `56/57` <= `1.00`, `1` > `1.00`). Candidate `top1-top2` margin: `min = 0.003`, `median = 0.177`, `p90 = 0.569`, `max = 1.422`.
  - **Official `PT-CUDA rpr=off`:** **`4,098 / 4,165` (`98.39%`, 67 mismatches)**. CPU ref `top1-top2` margin at mismatches: `min = 0.000`, `median = 0.125`, `p90 = 0.500`, `max = 1.000` (`49/67` <= `0.25`, `61/67` <= `0.50`, `67/67` <= `1.00`). Candidate `top1-top2` margin: `min = 0.000`, `median = 0.125`, `p90 = 0.625`, `max = 2.375`.
  - `29` of our `57` mismatch steps are identical `(prompt, step)` pairs that also mismatch in Official PyTorch CUDA (`rpr=off`); all 9 prompts with `100%` exact AR match in our engine also scored `100%` TF in both engines.
- **Experiment 3 — Mamba-2 Decode Parity (`mamba2_selective_state_update`) & `raw_01_micro` Token 46:**
  - Layer 0 `decode1` ablation: `conv_state` error `0.0000e+00`; adding BF16 `dB`/`dBx` drops `ssm_state` residual from `6.6343e-4` -> **`0.0000e+00`**; adding BF16 pre-weight `NemotronHRMSNormGated` drops output residual from `2.3140e-3` -> **`0.0000e+00`**. Our CUDA kernel matches exact FP32 decode math (`1.9707e-3` vs `1.9722e-3`, `ssm 6.6343e-4` vs `6.6343e-4`).
  - `raw_01_micro` token 46 (`1010 '\n'` vs CPU's `1267 '\n\n'`, CPU margin `0.75`): Official `PT-CUDA rpr=True` hits the **exact same `46/115` AR LCP and exact same step-46 flip (`1010` vs `1267`)** as our engine; both `PT-CUDA rpr=True` (`margin = 1.625`) and `PT-CUDA rpr=False` (`margin = 2.375`) also flip step 46 to `1010` under exact teacher forcing despite using PyTorch's native `mamba2_selective_state_update` (our engine TF margin = `0.691`, TF match `112/115` vs `PT-CUDA` `113/115`).
- **Result:** Diagnostics complete. **Gate 2 remains FAIL — LINE STOPPED.**
- **Next action:** Wait for Mabel + Carbon review and Attila's gate ruling.

### [2026-12-19T10:27:24-05:00] Step 5d — Carbon Condition Direct Layer-by-Layer Traces & 4,165-Step Verification (COMPLETE — EVIDENCE ONLY, LINE STILL STOPPED)
- **Scope:** Executed Carbon's exact CONDITIONAL trace specification (`docs/PHASE2_GATE2_CARBON_REVIEW.md` and `docs/PHASE2_GATE2_RULING_PACKET.md`, committed in standalone docs commit `35a29a8`). Zero kernel/math edits, zero criterion changes, zero `docs/TEST_PLAN.md` edits, zero optimization work. Gate 2 remains **FAIL** as scored pending Attila's ruling.
- **Artifacts:** `docs/phase2_gate2_traces.md`, `tests/phase2_gate2_traces.json`, `tools/run_carbon_traces.py`, `tools/build_traces_report.py`, plus read-only `--trace-steps` and optional `ref_all_steps_top5_ids` capture in `src/main.cpp`.
- **GPU window verified clean throughout:** `RTX 3070`, `211 MiB` used / `7,644 MiB` free, `0%` util (`kwin_wayland` 36 MiB only; the host's other GPU workloads stopped).
- **Direct `L = 0..51` traces (`Our Engine` directly vs `PT-CUDA rpr=off`, NOT via CPU oracle):**
  - **`chat_01_instruct_short` (TF steps `0..34`):** First flip at `step=0, tok=22, L=10` (`our_gap |c6-c7| = 0.001346 < 2e-3`, `pre_rel = 4.03e-3`). Across all 35 steps, Mamba SSM states stay bounded (`ssm_L0 = 4.91e-4..7.07e-4`, `ssm_max = 3.05e-2..5.46e-2`, `3.94e-2` at step 34). At step 34 (`1307` vs `1059`): smooth `L00..L12` (`2.50e-3..1.49e-2`, `0` flips in `L01..L10`); `L13` flips at `pt_gap = 0.000288` / `our_gap = 0.001446` (`pre_rel = 1.49e-2 -> 3.15e-2`), cascading through 11 MoE layers (`L51 = 9.96e-2`, `top5_cos = 0.999841`).
  - **`code_04_think_algo` (prefill `T = 50`):** Smooth `L00..L02` (`6.82e-4 -> 2.14e-3`, `ssm_L0 = 4.06e-4`); first flip at `L03, tok=10` (`pt_gap = 0.000453`, `our_gap = 0.000155`, `pre_rel = 2.74e-3 -> 3.97e-2`). **One single token (`tok=42`) accounts for `+3.1557 / 49 = +0.06440 nats/tok` (`93.3%`)** of the entire `+0.069059 nats/tok` (`+6.805%`) PPL jump, initiated by a razor-thin `L13` flip (`pt_gap = 0.00015`, `our_gap = 0.00074`, 15 cascading flips on `tok=42`); the other 48 tokens sum to `+0.00466 nats/tok` (`+0.47%` PPL).
  - **`term_01_systemd_debug` (steps `0..14`) & `code_01_python_bugfix` (steps `0..233`):** First flips at `step=0, L=03` (`pt_gap = 0.001889 / 0.000684`, `our_gap = 0.000125 / 0.000517`); target steps flip at `L17` (`our_gap = 0.000062` on `term_01` step 14; `pt_gap = 0.000483`, `our_gap = 0.000415` on `code_01` step 233).
  - **Non-routing jump exclusion (0 kernel bugs):** Every automated jump-detector flag (`L12`/`L19` Attention and `term_01` step 3 `L0` Mamba) was isolated on exact `PT-CUDA rpr=off` inputs/states: all 6 Attention layers (`L05..L42`) match to `3.21e-4..1.33e-3` overall on `code_04` `T=50` (`tok 13/15/17` at `L19` = `1.75e-3..1.92e-3`) and `2.66e-4..1.95e-3` on `chat_01` prefill & step 1 (proving full-stack `L12`/`L19` `2.6–3.7x` ratios come from causal attention attending to earlier MoE-flipped tokens + high-logit softmax amplification); `term_01` step 3 `L0` Mamba (`5.14e-3`) matches exact FP32 decode math (`5.135e-3`) and drops to `0.0000e+00` with HF BF16 decode casts.
- **4,165-step verification metrics (Items 3a, 3b, 3c):**
  - **3(a) Teacher-forced top-5 logit cosine (all `4,165` steps, Our Engine vs CPU oracle):** **`mean = 0.99990243`**, **`p01 = 0.99926320`**, `p05 = 0.99967093`, `min = 0.99475175` (`4,140/4,165 >= 0.999`, `4,164/4,165 >= 0.995`, `1 < 0.995`). Engine TF match reproduced bit-identically at `4,108/4,165` (`98.63%`).
  - **3(b) Direct `Our Engine` vs `PT-CUDA rpr=off` TF agreement (all `4,165` steps):** **`4,096 / 4,165` (`98.3433%`)** (`both_ref=4,070`, `both_same_alt=26`, `both_diff_alt=3`, `only_ours_miss=28`, `only_pt_miss=38`; `11/20` prompts at `100.00%`).
  - **3(c) High-gap mismatch accounting:** All 2 mismatches with CPU `ref-cand > 1.0` (`term_01` step 14 at `2.000`, `chat_01` step 34 at `1.375`) and the 1 non-shared mismatch at `>= 0.75` (`code_01` step 233 at `0.875`) — plus the 2 shared misses at `0.75` (`raw_01` step 46, `chat_02` step 202) — are traced and **EXPLAINED** (`0` unexplained).
- **Result:** Carbon's diagnostic trace condition satisfied with zero non-routing kernel bugs. **Gate 2 remains FAIL as scored — LINE STILL STOPPED.**
- **Next action:** Wait for Mabel/Carbon sign-off and Attila's Gate 2 ruling.

### [2026-12-19T10:32:49-05:00] Step 5e — Gate 2 Ruling & Phase 2 Closure (COMPLETE — GATE 2 PASS UNDER AMENDED CRITERIA)
- **Ruling (2026-12-19):** Attila (gate owner) approved the amended Gate 2 criteria (`C1'' / C2'' / C3''`, `docs/PHASE2_GATE2_RULING_PACKET.md` §5, incorporating Carbon's tightened form). Mabel verified Step 5d's traces satisfy Carbon's condition in full (zero non-routing kernel bugs, 0 unexplained high-gap misses). **Gate 2 Verdict: PASS (amended criteria).**
- **Closure actions executed:**
  1. **Frozen BF16 baseline for Phase 3 (`tests/bf16_baseline/`, commit `a640d6a`, script `tools/freeze_bf16_baseline.py`):** Materialized all 20 golden prompts' verified BF16 engine outputs (`autoregressive` greedy generations, per-prompt NLL/PPL, `prompt_last_top64`, `first_steps_top5`, plus full 4,165-step `teacher_forced` argmax IDs and FP32 logits at `probe_top5_token_ids`) with SHA-256 checksums, source hashes, binary SHA-256 (`77bb94d8f7bd883dc225cbb8349e01ec47f51f033fa6f17dec25770386771646`), GPU state, and generation settings in `tests/bf16_baseline/manifest.json` (`1.30 MB` total; corpus BF16 PPL `35.070062`, `4,072` AR tokens, `4,165` TF steps). Phase 3 IQ4 work will be measured directly against this frozen BF16 baseline (Carbon's quantization-camouflage rule).
  2. **Amended `docs/TEST_PLAN.md` Phase 2 section:** Recorded original criteria, original FAIL as scored (`docs/phase2_gate2.md` left untouched as historical record), full diagnostics + Carbon review + trace evidence chain, verbatim `C1'' / C2'' / C3''`, and Attila's approval dated 2026-12-19.
  3. **Wrote Phase 2 → Phase 3 session-rotation handoff:** `docs/handoffs/phase2-to-phase3.md`.

---

## Phase 2 Summary — COMPLETE, GATE 2 PASS (Amended Criteria `C1'' / C2'' / C3''`)

- **Branch:** `phase2-correctness-skeleton` (branched from `phase1-llamacpp-baseline` tip `93c5d68`; local commits only, not merged, not pushed).
- **Engine delivered:** Standalone C++17 / CUDA 13.5 (`-arch=sm_86` only, CMake/Ninja) BF16 safetensors correctness skeleton (`src/`, `kernels/`, `CMakeLists.txt`, `tools/build_phase2.sh`). Core VRAM `4,219.0 MiB` + state `108.2 MiB` (at `max_seq_len=10240`) + workspace `106.9 MiB` (`2,853.4 MiB` free on RTX 3070).
- **Verified Amended Gate 2 Evidence Chain:**
  - Audit & review: `docs/phase2_audit.md`, `docs/PHASE2_AUDIT_REVIEW.md`, `tools/audit_phase2.py`
  - Per-layer bring-up (`4a`–`4f`, Attention + MoE first, Mamba-2 last): `tests/test_phase2_bringup.py`, `tests/phase2_layer_inputs.npz` (19/19 `0.0` anchors vs frozen `micro_oracle.npz`)
  - Original Gate 2 FAIL record (untouched): `docs/phase2_gate2.md`, `tests/phase2_gate2_results.json`
  - Diagnostics (PyTorch CUDA control, 4,165-tok TF + margins, Mamba-2 decode parity): `docs/phase2_gate2_diagnostics.md`, `tests/phase2_gate2_diagnostics.json`
  - Independent review & ruling packet: `docs/PHASE2_GATE2_CARBON_REVIEW.md`, `docs/PHASE2_GATE2_RULING_PACKET.md`
  - Direct `L=0..51` traces vs `PT-CUDA rpr=off`, isolated bug-exclusion tests, 4,165-step TF cosine: `docs/phase2_gate2_traces.md`, `tests/phase2_gate2_traces.json`
  - Frozen BF16 baseline for Phase 3: `tests/bf16_baseline/manifest.json` + 20 per-prompt JSONs (`a640d6a`)
  - Session-rotation handoff: `docs/handoffs/phase2-to-phase3.md`
- **Amended Gate 2 Final Scoreboard (all PASS):**
  - **C1′′:** `4,108 / 4,165` (`98.63%` ≥ `98.5%`, > `PT-CUDA rpr=off` `98.39%`); worst prompt `chat_01` `93.65%` ≥ `93%`; `3/3` high-gap misses traced & explained (`0` unexplained); direct `Our Engine` vs `PT-CUDA rpr=off` agreement `4,096 / 4,165` (`98.34%`).
  - **C2′′:** Step-0 top-5 cosine min `0.999331` ≥ `0.999`; 4,165-step TF top-5 cosine mean `0.999902` ≥ `0.999`, `p01` `0.999263` ≥ `0.995`.
  - **C3′′:** Corpus PPL delta `+0.1282%` vs CPU (`35.0701` vs `35.0252`, ≤ `1%`), `+0.0997%` vs `PT-CUDA rpr=off` (`35.0352`, ≤ `0.25%`); `code_04_think_algo` (`+0.069 nats/tok`) traced to single token `tok=42` `L13` flip (`pt_gap=0.00015`, 0 kernel bugs).
- **Next action:** STOP and wait. Phase 2 is closed and ready for Attila's review/merge and explicit go-ahead for Phase 3 in a fresh rotated session per `docs/handoffs/phase2-to-phase3.md`.
