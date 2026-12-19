# Phase 0 — Checkpoint Tensor Inventory & Gate 0 Verdict

**Generated:** 2026-12-19T09:05:46.488084+00:00
**Checkpoint:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`models/Nemotron-Labs-Cascade-3-30B-A3B`)
**Gate 0 Verdict:** **PASS**

---

## 1. Gate 0 Verification Checklist

| Check | Result |
|---|---|
| `index_total_params_matches_shards` | PASS |
| `index_total_size_matches_shards` | PASS |
| `layer_pattern_matches_config` | PASS |
| `layer_counts_match_spec` | PASS |
| `no_unknown_tensors` | PASS |
| `no_mtp_tensors` | PASS |
| `config_deltas_verified` | PASS |
| `core_fits_8gb_vram_with_headroom` | PASS |
| `32k_with_hot_cache_fits_gate3_cap` | PASS |
| `128k_with_hot_cache_fits_gate3_cap` | PASS |
| `experts_a1_fits_61gib_ram` | PASS |

## 2. Exact Checkpoint Totals & Architecture Audit

- **Shards:** 13 safetensors files, total on-disk size `63,156,689,416` B (58.819 GiB (63.157 GB))
- **Tensors:** `6,243` (0 missing, 0 extra, 0 unknown)
- **Parameters + Buffers:** `31,577,937,344` (`31.5779 B`) trainable parameters + `2,944` FP32 `e_score_correction_bias` buffer elements = `31,577,940,288` total elements; raw tensor payload `63,155,886,464` B (58.819 GiB (63.156 GB), exact 0-byte diff vs `model.safetensors.index.json`)
- **Layer pattern (verified from shard headers):** `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME` (`23` Mamba-2, `23` MoE, `6` Attention = `52` layers)
- **MTP / speculative head tensors:** **None** (`0` found)
- **Attention positional encoding:** **NoPE** (no RoPE in attention layers; `config.json` `rope_theta`/`partial_rotary_factor` are unused leftovers)
- **Config deltas verified:** `eos_token_id=11` (`generation_config.json` lists `[2, 11]`), `routed_scaling_factor=2.5`, `norm_topk_prob=true`, `max_position_embeddings=1,048,576`, `num_experts_per_tok=6`, `n_routed_experts=128`, `mlp_hidden_act=relu2`
- **Config dtype trap noted:** `config.json` sets `"dtype": "float32"` alongside `"torch_dtype": "bfloat16"`; actual checkpoint tensors are BF16 except `23` native non-BF16 tensors:
  - `23×` `mixer.gate.e_score_correction_bias` (`F32`)

## 3. Exact Component Breakdown (Measured from Shard Headers)

| Bucket | Component Group | Tensors | Parameters | Native Size | Dtypes |
|---|---|---:|---:|---:|---|
| core | `embeddings` | 1 | 352,321,536 (0.3523 B) | 0.656 GiB (0.705 GB) | BF16:1 |
| core | `lm_head` | 1 | 352,321,536 (0.3523 B) | 0.656 GiB (0.705 GB) | BF16:1 |
| core | `mamba_mixers` | 184 | 891,070,784 (0.8911 B) | 1.660 GiB (1.782 GB) | BF16:184 |
| core | `shared_experts` | 46 | 458,981,376 (0.4590 B) | 0.855 GiB (0.918 GB) | BF16:46 |
| core | `attention` | 24 | 140,378,112 (0.1404 B) | 0.261 GiB (0.281 GB) | BF16:24 |
| core | `moe_routers` | 46 | 7,916,416 (0.0079 B) | 0.015 GiB (0.016 GB) | BF16:23, F32:23 |
| core | `layer_norms_M` | 23 | 61,824 (0.0001 B) | 0.000 GiB (0.000 GB) | BF16:23 |
| core | `layer_norms_E` | 23 | 61,824 (0.0001 B) | 0.000 GiB (0.000 GB) | BF16:23 |
| core | `layer_norms_*` | 6 | 16,128 (0.0000 B) | 0.000 GiB (0.000 GB) | BF16:6 |
| core | `final_norm` | 1 | 2,688 (0.0000 B) | 0.000 GiB (0.000 GB) | BF16:1 |
| routed_experts | `routed_experts` | 5,888 | 29,374,808,064 (29.3748 B) | 54.715 GiB (58.750 GB) | BF16:5888 |
| **Subtotal** | **Non-expert core (VRAM resident)** | **355** | **2,203,132,224 (2.2031 B)** | **4.104 GiB (4.406 GB)** | (+15.09 MiB if routers upcast FP32) |
| **Subtotal** | **Routed experts (BF16 raw)** | **5,888** | **29,374,808,064 (29.3748 B)** | **54.715 GiB (58.750 GB)** | quantized to pinned RAM below |

## 4. Amendment A1 — Routed-Expert Quantization & Superblock Alignment

Both expert inner dimensions (`hidden_size = 2688`, `moe_intermediate_size = 1856`) divide evenly by **32** (`84×32`, `58×32`) and **64**, but **NOT by 256** (`2688 % 256 = 128`, `1856 % 256 = 64`). Standard 256-wide superblock K-quants (`IQ4_XS`, `Q4_K`) either require K-padding in our custom container or fall back to 32-wide blocks in `llama.cpp`. Per **Amendment A1**, 32-wide blocks (`IQ4_NL` / `Q4_0` class, 18 B / 32 weights = 4.500 bpw) are the Gate 0 planning base case.

| Quant Format | Block Size | Effective bpw | Routed Experts Footprint | Notes |
|---|---:|---:|---:|---|
| `IQ4_NL_32` **(A1 base)** | 32 | 4.500 | 15.389 GiB (16.523 GB) | 32-wide non-linear 4-bit (A1 base case, exact fit for K=2688 & K=1856) |
| `Q4_0_32` | 32 | 4.500 | 15.389 GiB (16.523 GB) | 32-wide linear 4-bit (same byte footprint as IQ4_NL) |
| `Q5_0_32` | 32 | 5.500 | 18.808 GiB (20.195 GB) | 32-wide 5-bit fallback reference |
| `IQ4_XS_256_padded` | 256 | 4.571 | 15.631 GiB (16.784 GB) | 256-wide superblock with K padded up to multiple of 256 (2688->2816, 1856->2048) |
| `Q4_K_256_padded` | 256 | 4.840 | 16.551 GiB (17.771 GB) | 256-wide Q4_K with K padded up to multiple of 256 |

- **Per-expert size (`IQ4_NL_32`):** `up_proj` `2,806,272` B + `down_proj` `2,806,272` B = **`5,612,544` B (5.35 MiB)**
- **Active routed experts per decode token:** `23 layers × 6 experts = 138` experts
- **PCIe traffic per decode token (A1 `IQ4_NL_32`):**
  - 0% hot-cache hit rate: **774.53 MB/tok** (~31.0 tok/s ceiling at 24 GB/s PCIe Gen4 x16)
  - 50% hit rate: **387.27 MB/tok** (~62.0 tok/s PCIe ceiling)
  - 70% hit rate: **232.36 MB/tok** (~103.3 tok/s PCIe ceiling)
- **Hot-expert cache capacity at 1.25 GiB VRAM:** `239` experts (8.1% of all 2,944 routed experts)

## 5. Re-Issued §3 Memory Closure Table (Measured Values)

| Component | Measured Size | Lives in | Notes |
|---|---:|---|---|
| Routed experts (`29.375 B` params, A1 `IQ4_NL_32`) | **15.389 GiB (16.523 GB)** | **Pinned host RAM** | Streamed over PCIe Gen 4 x16; well inside 61 GiB RAM |
| Non-expert core (`2.203 B` params, BF16 + FP32 routers/SSM scalars) | **4.118 GiB (4.422 GB)** | **VRAM (permanent)** | Embeddings + lm_head + 23 Mamba-2 (BF16) + 23 shared experts + 6 attn + 23 FP32 routers |
| Mamba SSM + conv state (`23` layers, FP32) | **48.16 MiB** | **VRAM** | `46.00 MiB` SSM + `2.16 MiB` conv (FP32 conservative); context-length invariant |
| Attention KV cache — 32k ctx (INT8 + FP16 scales) | **97.50 MiB** | **VRAM** | `3120` B/tok (`6144` B/tok BF16); 128k = `390.00 MiB`, 1M = `3.047 GiB (3.272 GB)` |
| Expert hot cache (32k default) | **1.250 GiB (1.342 GB)** | **VRAM** | Holds `239` hot experts; shrinks to 1.0 GiB at 128k |
| Activations / workspace / CUDA context | **0.700 GiB (0.752 GB)** | **VRAM** | Fixed pre-allocated buffers (estimate carried from §3) |
| **VRAM total @ 32k ctx (with 1.25 GiB hot cache)** | **6.211 GiB (6.669 GB)** | **RTX 3070 (8.0 GiB)** | Under Gate 3 ≤ 7.5 GiB cap (`1320 MiB` headroom below 7.5 GiB; `1832 MiB` below 8 GiB) |
| **VRAM total @ 128k ctx (with 1.00 GiB hot cache)** | **6.246 GiB (6.707 GB)** | **RTX 3070 (8.0 GiB)** | Under Gate 3 ≤ 7.5 GiB cap (`1284 MiB` headroom below 7.5 GiB) |
| **VRAM total @ 1M ctx (stretch, 0 hot cache)** | **7.912 GiB (8.496 GB)** | **RTX 3070 (8.0 GiB)** | Tightly inside 8 GiB (90 MiB left, no hot cache) — stretch goal only |
| **Host RAM working set (A1 `IQ4_NL_32`)** | **16.389 GiB (17.597 GB)** | **KING (61 GiB RAM)** | Leaves `44.6 GiB` free for OS & page cache |

### Gate 0 Conclusion

**PASS.** Every tensor in the 13-shard checkpoint matches `config.json` and `model.safetensors.index.json` with zero unexplained weights and zero MTP tensors. The non-expert core measures **4.118 GiB (4.422 GB)** at native BF16 (with FP32 routers & SSM scalars), closing cleanly inside 8 GiB VRAM at both 32k (**6.211 GiB (6.669 GB)** incl. 1.25 GiB hot-expert cache) and 128k (**6.246 GiB (6.707 GB)** incl. 1.00 GiB hot-expert cache). Under Amendment A1 (32-wide `IQ4_NL`/`Q4_0` blocks), all 2,944 routed experts occupy **15.389 GiB (16.523 GB)** in pinned host RAM (well inside 61 GiB).
