# Tinker Slice C (Expanded) — Step 1: Read-Only 128k Prefill Audit & Upstream Mining

**Date:** 2026-12-20  
**Branch:** `tinker-sandbox` (baseline commit `f2bb0f7`, Slice A shipped build — **zero engine code changes**)  
**Hardware:** KING — NVIDIA GeForce RTX 3070 (`sm_86`, 8 GiB GDDR6, 46 SMs), AMD Ryzen 7 7800X3D, 61 GiB DDR5, PCIe Gen 4 x16, NVMe, CUDA 13.5 (`/opt/cuda`).  
**GPU Window:** Clean (`375 MiB / 8,192 MiB` desktop idle, `0%` GPU util, `0` compute apps, `cascade-serve` down, other GPU workloads `0 MiB`).  
**Artifacts:**
- Read-only CUPTI `LD_PRELOAD` profiler: `bench/tinker/cupti_prof.cpp` (compiled to `/tmp/libcupti_prof.so`, zero engine edits)
- Measured `128k` profile JSON: `bench/tinker/sliceC_audit_128k_cupti.json` (`dropped_records = 0`)
- Baseline Slice A formal numbers: `bench/tinker/sliceA_bench.json`, `bench/tinker/sliceA_kv_integrity.json`

Every numerical claim below is explicitly tagged `[measured]`, `[derived]`, or `[estimated]`.

---

## 1. Executive Summary — Where the 475 s (`128k`) Actually Goes

The unmodified Slice A binary (`build_tinker/cascade_engine`, container `models/cascade3_iq4nl_qcore_mambaq8.c3k`, `f16` KV) was profiled end-to-end on the canonical `128k` benchmark prompt (`130,554` tokens, `--ctx 131072 --gen 1 --chunk 1024 --no-seed-cache`) with CUPTI Activity API (`dropped_records = 0`).

**Exact command (`[measured]`):**
```bash
LD_LIBRARY_PATH=/opt/cuda/targets/x86_64-linux/lib:/opt/cuda/lib64 \
LD_PRELOAD=/tmp/libcupti_prof.so \
CUPTI_PROF_OUT=bench/tinker/sliceC_audit_128k_cupti.json \
./build_tinker/cascade_engine --bench models/cascade3_iq4nl_qcore_mambaq8.c3k \
  $SLUICE_BENCH_PROMPTS_DIR/prompt_128k.bin --ctx 131072 --gen 1 --chunk 1024 --no-seed-cache
```

**Result (`[measured]`):** `475.38 s` prefill (`274.6 tok/s`, matching the non-CUPTI Slice A `128k` median `274.01 tok/s` within `0.2%`, confirming zero profiler distortion; K2 `127,930`-token passkeys ran in `~450 s` / `~284 tok/s`).

### Headline Finding (Amdahl Trap Avoided)

Profiling BEFORE writing code uncovered a decisive bottleneck split that dramatically changes our priority order:

| Rank | Bottleneck Category | Measured GPU Time (`s`) | Share of `475.38 s` Prefill | Root Cause (`file:line`) |
|---:|---|---:|---:|---|
| **1** | **Prefill GQA Attention (`gqa_causal_prefill_grouped_bf16`)** | **`301.487 s`** `[measured]` | **`63.42%`** `[derived]` | `kernels/attention.cu:67-140`: `O(T^2)` scalar FP32 warp-dot kernel (`1` Q token × `16` heads per block, `2.78 TFLOPS` achieved out of `837.8 TFLOPs` at `128k`!). |
| **2** | **MoE / IQ4 FP32 SGEMM + Split-K (`cublasSgemm`)** | **`75.772 s`** `[measured]` | **`15.94%`** `[derived]` | `src/engine.cpp:654-662, 855-865`: per-chunk `M ≈ 48` routed experts (`366,039` expert runs!) running FP32 `cublasSgemm` (`910,254` kernel launches). |
| **3** | **MoE / IQ4 -> FP32 Dequant (`dequant_iq4_nl_to_f32`)** | **`43.162 s`** `[measured]` | **`9.08%`** `[derived]` | `src/engine.cpp:654, 855-861`: `727,280` FP32 dequant launches writing `14.5 TB` `[derived]` to GDDR6 across `128` chunks! |
| **4** | **Mamba-2 BF16 `PEDANTIC` GEMM (`magma_sgemmEx_kernel`)** | **`24.856 s`** `[measured]` | **`5.23%`** `[derived]` | `src/engine.cpp:48` + `kernels/linear.cu:155`: `CUBLAS_COMPUTE_32F_PEDANTIC` disables BF16 Tensor Cores and drops Mamba `in_proj`/`out_proj` (`11,776` calls) onto scalar `magma_sgemmEx` (`9.38 TFLOPS` `[derived]`). |
| **5** | **Launch / Sync / Pageable-H2D GPU Gaps** | **`13.004 s`** `[derived]` | **`2.74%`** `[derived]` | `src/engine.cpp:851-852`: **`732,078` pageable `std::vector` `cudaMemcpyAsync` calls** stall the host thread for `425.5 s` `[measured]` + `4.07M` kernel launches (`40.6 s` host CPU). |
| **6** | **Mamba-2 Sequential FP32 Scan (`mamba2_ssm_scan_f32`)** | **`5.564 s`** `[measured]` | **`1.17%`** `[derived]` | `kernels/mamba2.cu:70-137`: sequential `for (t=0..T)` scan (`2,944` calls × `1.89 ms`). |
| **7** | **BF16 <-> FP32 Activation Casts** | **`5.072 s`** `[measured]` | **`1.07%`** `[derived]` | `src/engine.cpp:655-657, 856-863`: `1,457,504` unnecessary casts feeding `cublasSgemm`. |
| **8** | **MoE Gather / Scatter / ReLU2 / `M=1` GEMV** | **`3.181 s`** `[measured]` | **`0.67%`** `[derived]` | `src/engine.cpp:853, 868`: `1,107,940` tiny per-expert launches (`M ≈ 48`). |
| **9** | **Mamba-2 Conv1d + GatedRMSNorm + Q8 Dequant** | **`2.610 s`** `[measured]` | **`0.55%`** `[derived]` | `conv1d` `1.176 s`, `dequant_q8_0_to_bf16` `1.167 s` (`8,832` calls), `gated_rmsnorm` `0.267 s`. |
| **10** | **Other (RMSNorm, Residual, Router, LM Head, Memset)** | **`0.672 s`** `[measured]` | **`0.14%`** `[derived]` | `add_residual` `0.400 s`, `rms_norm` `0.231 s`, `router_topk` `0.039 s`, `lm_head` `0.002 s`; `cudaMemsetAsync` `0.700 s` (`422,745` calls). |
| — | **Total Prefill Wall Time** | **`475.38 s`** `[measured]` | **`100.00%`** | GPU kernel sum = `462.376 s` (`97.26%`) `[measured]`; gaps = `13.004 s` (`2.74%`) `[derived]`. |
| *(ovlp)* | **PCIe Expert H2D (`h2d_stream_`, overlapped)** | **`77.502 s`** `[measured]` | *(hidden by overlap in this accounting; unhidden, it would be wall-clock time)* | **`366,039` × `5.6125 MB` = `2,054.41 GB` H2D** at **`26.51 GB/s`** `[measured]` (`128` full passes of all `23 × 128` experts!). |

**Critical Insight #1 (Attention):** Without replacing the scalar `gqa_causal_prefill_grouped_bf16_kernel` (`301.48 s`, `63.4%` of `128k` prefill; `~18.4 s` / `30%` at `32k` `[derived]`), the absolute Amdahl ceiling at `128k` is `130,554 / 301.48 = 433 tok/s` even if MoE + Mamba + PCIe took `0 s`. Because the `T == 1` decode kernel (`gqa_flash_decode_bf16` in `kernels/attention.cu:177`) is completely separate from the `T > 1` prefill kernel (`gqa_causal_attention_bf16`), we can replace ONLY the prefill kernel with an `sm_86` BF16 Tensor-Core FlashAttention-2 (`mma.m16n8k16`, FP32 accumulation, identical `f16` KV layout) while leaving the `f16` decode kernel bit-for-bit untouched.

**Critical Insight #2 (PCIe H2D Tsunami):** Today, `77.50 s` of expert H2D (`2.05 TB` over PCIe!) is hidden behind `127.2 s` of slow per-chunk FP32 MoE compute. The instant we switch MoE compute to BF16 Tensor Cores (`~15–20 s` compute `[estimated]`), `77.50 s` of per-chunk H2D would immediately become a hard wall UNLESS multi-chunk span batching cuts the `128` passes down to `4–8` passes (`66–132 GB` = **`2.5–5.0 s` total PCIe**, fully overlapped!).

---

## 2. Detailed `128k` CUPTI Measurement Tables

### 2.1 Top GPU Kernels (`bench/tinker/sliceC_audit_128k_cupti.json`, `[measured]`)

| Kernel | Launches | Total Time (`ms`) | Avg (`us`) | Max (`us`) | Share of Kernel Time |
|---|---:|---:|---:|---:|---:|
| `gqa_causal_prefill_grouped_bf16_kernel` | `768` | `301,483.4` | `392,556.5` | `785,660.2` | `65.20%` |
| `dequant_iq4_nl_to_f32_kernel` | `727,280` | `43,161.6` | `59.3` | `347.7` | `9.33%` |
| `ampere_sgemm_128x64_tn` | `237,355` | `37,513.8` | `158.0` | `1,760.9` | `8.11%` |
| `magma_sgemmEx_kernel<f32, bf16, bf16>` | `11,776` | `24,855.8` | `2,110.7` | `3,221.1` | `5.38%` |
| `ampere_sgemm_128x32_tn` | `237,626` | `20,793.8` | `87.5` | `403.5` | `4.50%` |
| `ampere_sgemm_64x32_sliced1x4_tn` | `136,729` | `8,592.6` | `62.8` | `78.1` | `1.86%` |
| `gemmSN_TN_kernel<float, ...>` (6 variants) | `115,581` | `8,031.2` | `69.5` | `121.7` | `1.74%` |
| `mamba2_ssm_scan_f32_d128_kernel` | `2,944` | `5,564.2` | `1,890.0` | `2,194.7` | `1.20%` |
| `cast_bf16_to_f32_kernel` | `730,224` | `3,044.1` | `4.2` | `215.4` | `0.66%` |
| `cast_f32_to_bf16_kernel` | `727,280` | `2,028.1` | `2.8` | `61.8` | `0.44%` |
| `moe_scatter_weighted_add_bf16_kernel` | `366,039` | `1,236.9` | `3.4` | `48.6` | `0.27%` |
| `mamba2_conv1d_silu_k4_kernel` | `2,944` | `1,176.1` | `399.5` | `410.4` | `0.25%` |
| `dequant_q8_0_to_bf16_kernel` | `8,832` | `1,167.1` | `132.1` | `145.4` | `0.25%` |
| `moe_gather_tokens_bf16_kernel` | `366,039` | `1,020.0` | `2.8` | `37.5` | `0.22%` |
| `relu2_bf16_inplace_kernel` | `362,104` | `775.4` | `2.1` | `42.6` | `0.17%` |
| `cublasLt::splitKreduce_kernel` | `194,963` | `566.1` | `2.9` | `3.7` | `0.12%` |
| `add_residual_bf16_kernel` | `9,600` | `400.2` | `41.7` | `43.9` | `0.09%` |
| `ampere_sgemm_128x128_tn` + `64x64_tn` | `2,933` | `274.4` | `93.6` | `97.8` | `0.06%` |
| `mamba2_gated_group_rmsnorm_kernel` | `2,944` | `267.1` | `90.7` | `92.3` | `0.06%` |
| `rms_norm_bf16_kernel` | `6,784` | `231.2` | `34.1` | `36.1` | `0.05%` |
| `gemv_iq4_nl_2row_bf16_kernel` (`M=1` buckets) | `13,758` | `149.1` | `10.8` | `12.4` | `0.03%` |
| `moe_router_topk_f32_kernel` + `kv_cache_append` + `lm_head` | `3,716` | `44.3` | — | — | `0.01%` |

### 2.2 Memcpy & Host Runtime API (`[measured]`)

| Transfer Bucket | Calls | GPU Time (`s`) | Total Bytes (`GB`) | Effective BW | Purpose |
|---|---:|---:|---:|---:|---|
| `HtoD_stream15_expert5.61MB` (`h2d_stream_`) | `366,039` | `77.502 s` | **`2,054.410 GB`** | **`26.51 GB/s`** | Per-chunk routed expert streaming (`5,612,544 B`/expert) |
| `HtoD_stream13_small` (`compute_stream_`) | `732,078` | `1.475 s` | `0.144 GB` | `0.10 GB/s` | **Pageable** `bucket_tok[e]` & `bucket_w[e]` (`engine.cpp:851-852`)! |
| `HtoD_stream7_large1MB+` (default stream) | `82` | `0.095 s` | `1.430 GB` | `15.10 GB/s` | Startup core model upload |
| `HtoD_stream13_large1MB+` (`compute_stream_`) | `128` | `0.027 s` | `0.702 GB` | `26.34 GB/s` | Pinned host embeddings (`128` chunks) |
| `HtoD_stream7_expert5.61MB` (default stream) | `46` | `0.016 s` | `0.258 GB` | `16.35 GB/s` | Startup shared expert upload |
| `DtoH_stream13_small` (`compute_stream_`) | `5,889` | `0.013 s` | `0.145 GB` | `11.51 GB/s` | Router `topk_idx` + `topk_w` D2H (`2,944 × 2 + 1`) |

| Runtime API Call | Count | Host CPU Time (`s`) | Finding |
|---|---:|---:|---|
| `cudaMemcpyAsync_v3020` | `1,104,134` | **`425.534 s`** | **Host stalls synchronously inside pageable `cudaMemcpyAsync` (`engine.cpp:851-852`)**, starving `h2d_stream_` lookahead! |
| `cudaLaunchKernel_v7000` | `4,073,551` | **`40.633 s`** | `~11` kernel launches per expert × `366k` expert runs. |
| `cudaMemsetAsync_v3020` | `422,627` | `4.243 s` | `~420k` cuBLAS `splitK` workspace clears (`0.700 s` GPU time). |
| `cudaMallocHost_v3020` | `2` | `3.647 s` | Single-threaded pinning of `15.39 GiB` experts + `0.66 GiB` embeddings (`c3k_loader.cpp:257, 290`). |
| `cudaLaunchKernelExC_v11060` | `194,963` | `1.862 s` | `splitKreduce_kernel` launches. |
| `cudaFreeHost_v3020` | `11` | `1.194 s` | Teardown unpinning. |
| `cudaEventRecord` + `cudaStreamWaitEvent` | `2,072,911` | `0.361 s` | Per-expert ping-pong synchronization (`ev_pf_buf_ready_/done_`). |
| `cudaStreamSynchronize_v3020` | `2,954` | `0.003 s` | Artificially tiny only because pageable `cudaMemcpyAsync` already blocked the host! |

### 2.3 FLOP Roofline Reality Check (`[derived]` on RTX 3070 `sm_86`)

- **Dense + MoE GEMM FLOPs at `128k` (`130,554` tok):**
  - Routed MoE (`23 L × 6 × 2 × 2 × 2688 × 1856`): `359.8 TFLOPs`
  - Shared MoE (`23 L × 2 × 2 × 2688 × 3712`): `119.9 TFLOPs`
  - Mamba `in_proj + out_proj` (`23 L × 2 × (2688×10304 + 4096×2688)`): `232.0 TFLOPs`
  - Attention `Q, K, V, O` (`6 L × 2 × (4096+256+256+4096) × 2688`): `36.6 TFLOPs`
  - **Total GEMM FLOPs:** `748.3 TFLOPs`
- **Causal Attention `QK^T + PV` FLOPs (`6 L × 32 Q × T(T+1)/2 × 128 × 4`):**
  - `4k` (`3,835` tok): `0.72 TFLOPs` (`0.250 s` `[measured]`)
  - `32k` (`32,251` tok): `51.13 TFLOPs` (`~18.4 s` `[derived]`, `30%` of `61.42 s` `[measured]`)
  - `128k` (`130,554` tok): `837.77 TFLOPs` (`301.48 s` `[measured]`, **`2.78 TFLOPS` achieved!**)
  - `256k` (`261,627` tok): `3,364.40 TFLOPs` (`~1,210 s` `[derived]`, `68.5%` of `1,767 s` `[measured]`)
- **Grand Total `128k` Compute:** `1,586.1 TFLOPs`. On RTX 3070 (`sm_86`, GA104 BF16→FP32 Tensor Core boost peak `~40.6–44.5 TFLOPS` `[derived]` at `1.73–1.89 GHz`), a well-tuned BF16 Tensor-Core GEMM + FlashAttention-2 prefill achieving `~30–35 TFLOPS` sustained has a compute floor of **`~45–53 s` (`~2,450–2,900 tok/s` at `128k`)** `[estimated]` and **`~7–8 s` (`~4,000–4,600 tok/s` at `32k`)** `[estimated]`.

---

## 3. Current VRAM Accounting & Prefill Loop Audit

### 3.1 Exact VRAM Breakdown at `128k` (`chunk=1024`) and `256k` (`chunk=512`)

Measured from `build_tinker/cascade_engine --bench` (`sliceC_audit_128k_cupti` & `sliceA_bench.json`):

| Region | `128k` (`ctx=131072, chunk=1024`) | `256k` (`ctx=262144, chunk=512`) | Source / Lifetime |
|---|---:|---:|---|
| Desktop / CUDA context overhead | `~709 MiB` `[derived]` (`375 MiB` idle + CUDA ctx) | `~709 MiB` `[derived]` | Shared display + CUDA runtime/cuBLAS |
| Resident Core (`iq4nl_q8lm_mambaq8_dtbf16`) | **`1,618.0 MiB`** `[measured]` | **`1,618.0 MiB`** `[measured]` | Permanent (`c3k_loader.cpp`) |
| `f16` KV Cache (`6 L × 2 KV × 128 × 2 × 2 B`) | **`768.0 MiB`** `[measured]` | **`1,536.0 MiB`** `[measured]` | Permanent (`runtime_state.cpp:16-24`) |
| FP32 Mamba-2 State (`23 L`: SSM `46.0` + conv `2.16`) | **`48.2 MiB`** `[measured]` | **`48.2 MiB`** `[measured]` | Permanent (`runtime_state.cpp:27-34`) |
| Permanent Workspace (`d_hidden`, `d_q/k/v`, `d_ssm_*`, `d_exp_*`, `d_exp_iq4_slab_`) | **`171.7 MiB`** `[measured]` | **`99.8 MiB`** `[measured]` | Permanent (`engine.cpp:104-174`; **captured by decode CUDA Graphs**) |
| Elastic Expert Cache (`ExpertCache::d_pool_`, `5.3525 MiB/slot`) | **`4,212.4 MiB`** (`787` sl) – **`4,233.9 MiB`** (`791` sl) `[measured]` | **`3,527.3 MiB`** (`659` sl) `[measured]` | Allocated via `cudaMalloc` (`expert_cache.cpp:26`); **NOT captured in CUDA Graphs!** |
| *(inside `d_pool_` tail)* Aliased FP32 Prefill Scratch | `74.0 MiB` (`14` slots) `[derived]` | `58.0 MiB` (`11` slots) `[derived]` | Tail-aliased during `T>1` (`engine.cpp:198-203`) |
| Unallocated Free VRAM Reserve | **`310.9 MiB`** `[measured]` | **`~310 MiB`** `[measured]` | `reserve_b = 320 MiB` (`engine.cpp:189`) |
| **Peak `nvidia-smi` Total VRAM** | **`7,539 MiB / 8,192 MiB`** `[measured]` | **`7,531 MiB / 8,192 MiB`** `[measured]` | Strictly under `7,680 MiB` (`7.50 GiB`) cap |
| Pinned Host RAM (`cudaMallocHost`) | **`16.04 GiB`** (`15.39` experts + `0.66` emb) `[measured]` | **`16.04 GiB`** `[measured]` | `c3k_loader.cpp:257, 290` |

**Key Structural Observation for Fixed-VA Borrow:** Inspection of `CascadeEngine::init_decode_graphs()` (`src/engine.cpp:344-500`) confirms that decode CUDA Graphs (`seg_pre_moe_exec_[23]`, `moe_shared_exec_[23]`, `tail_*_exec_`) capture ONLY pointers to resident weights, `RuntimeState` KV/SSM buffers, and permanent workspace (`d_hidden_a_`, `d_hidden_b_`, `d_norm_buf_`, `d_q/k/v_`, `d_ssm_*`, `d_shared_*`, `d_logits_slice_`). **`ExpertCache::d_pool_` is NEVER captured in any CUDA Graph** (routed experts run dynamically outside the graphs in `forward_moe_decode_streaming`). Therefore, backing the elastic `ExpertCache` + prefill span workspace with a CUDA VMM fixed-VA pool (`cuMemAddressReserve` / `cuMemCreate` / `cuMemMap`) — OR draining `ExpertCache` at prefill start and borrowing its `3.5–4.2 GiB` fixed-VA range directly for wide-span hidden buffers + two `685.1 MiB` full-layer expert banks — preserves 100% of decode CUDA Graphs with zero recapturing and zero peak-VRAM growth!

### 3.2 Exact Current Prefill Code Path (`src/engine.cpp`)

1. **Outer loop (`src/engine.cpp:1661-1738`, `forward_tokens`):**
   - Slices the prompt into chunks of `max_chunk_tokens_` (`1024` at `<=128k`, `512` at `256k`).
   - For **each chunk** `offset = 0, 1024, 2048, ...`, loops `lidx = 0..51` sequentially. There is **no multi-chunk span loop**.
2. **MoE prefill (`src/engine.cpp:756-975`, `forward_moe_layer`):**
   - Runs RMSNorm -> `cast_bf16_to_f32` -> `cublasSgemm` router -> `moe_router_topk_f32` -> D2H `h_idx`/`h_w` (`std::vector`, pageable!) -> `cudaStreamSynchronize`.
   - Builds `128` host buckets `bucket_tok[e]`, `bucket_w[e]` (`std::vector`, pageable!). At `chunk=1024`, `~124.3/128` experts are non-empty per layer with mean `M = 48` tokens.
   - Loops `i = 0 .. n_act - 1` (`~124` iterations per layer × `23` layers × `128` chunks = `366,039` iterations):
     - Issues **2 pageable `cudaMemcpyAsync`** (`bucket_tok[e]`, `bucket_w[e]`) on `compute_stream_` (`lines 851-852`), blocking the host thread until `compute_stream_` catches up!
     - Streams `1` expert (`5.6125 MB`) into `d_exp_iq4_slab_[0..1]` (`10.71 MiB` double-buffer) on `h2d_stream_`.
     - Runs `moe_gather` -> `dequant_iq4_nl_to_f32` -> `cast_bf16_to_f32` -> `cublasSgemm` -> `cast_f32_to_bf16` -> `relu2` -> `dequant_iq4_nl_to_f32` -> `cast_bf16_to_f32` -> `cublasSgemm` -> `cast_f32_to_bf16` -> `moe_scatter_weighted_add` (`lines 853-868`).
   - Runs shared expert (`lines 964-972`) AFTER all 128 routed experts via `launch_iq4_linear_bf16` (`lines 650-667`, also FP32 dequant + `cublasSgemm`!).
3. **Mamba-2 prefill (`src/engine.cpp:1399-1459`, `forward_mamba_layer`):**
   - `dequant_q8_0_to_bf16` (`3` tiles/layer/chunk) -> `linear_bf16_ldc` (`CUBLAS_COMPUTE_32F_PEDANTIC` -> slow scalar `magma_sgemmEx_kernel`!) -> `mamba2_conv1d_silu` -> `mamba2_ssm_scan_f32` (sequential `for t=0..T`) -> `mamba2_gated_group_rmsnorm` -> `dequant_q8_0_to_bf16` + `linear_bf16_ldc` (`PEDANTIC`!).
4. **Attention prefill (`src/engine.cpp:690-754`, `forward_attention_layer`):**
   - `Q/K/V/O` run through `launch_iq4_linear_bf16` (FP32 dequant + `cublasSgemm`!).
   - Attention core calls `gqa_causal_prefill_grouped_bf16_kernel` (`kernels/attention.cu:67-140`): scalar FP32 dot product over `16`-token KV tiles for `1` query token per block (`301.48 s` at `128k`).

---

## 4. Read-Only Upstream Mining (`schlambos/ninfer-nemochonk-3090` — Matt Gibbons' NInfer fork; patterns originating in `iamwavecut/ninfer-all`)

Inspected read-only (zero modifications). Crucial architectural & hardware regime contrast:

| Dimension | Upstream (`schlambos/ninfer-nemochonk-3090`, Mistral-5-Nano) | KING (`cascade-sm86`, Cascade-3-30B-A3B) | What Changes When Experts Stream on 8 GiB |
|---|---|---|---|
| **GPU / VRAM** | RTX 3090 (`sm_86`), **24 GiB** (`~15.4 GiB` cache) | RTX 3070 (`sm_86`), **8 GiB** (`3.5–4.2 GiB` cache) | Zero room for permanent extra scratch; **100% of prefill workspace must be borrowed from drained `ExpertCache`**. |
| **Expert Backing Store** | ~`4,369` locked VRAM experts + **NVMe SSD** (`~3–6 GB/s`) for uncached misses | **`0` locked experts**; **100% (`2,944` experts, `15.39 GiB`) in pinned host DDR5 RAM** (`26.51 GB/s` PCIe H2D, `0` NVMe I/O!) | Upstream's NVMe direct-I/O staging, `kRoundFileBytes`, and locked-expert profile preservation do NOT apply. Our `ExpertCache` is completely drainable during cold prefill (`locked = 0`). |
| **Layer Expert Bank Size** | `512` experts/L × `~3.4 MB` MXFP4 (`~1.74 GB`/L) -> partial streaming banks | `128` experts/L × `5.3525 MiB` IQ4_NL = **`685.12 MiB`/L** | **TWO complete MoE layer banks (`1,370.25 MiB`) fit simultaneously inside our drained `3.5–4.2 GiB` cache!** Layer `l+1` prefetches 100% asynchronously while layer `l` computes! |
| **Span Residual Footprint** | Large hidden + GDP/DSA streams (`~392 MiB` for `10,240` tok) | `BF16 [S, 2688]` = `5.25 KiB/tok` (`2` ping-pong + `1` norm = **`15.75 KiB/tok`**) | A **`16,384`-tok span** needs `252 MiB` (`1,623 MiB` incl. 2 banks); a **`32,768`-tok span** needs `504 MiB` (`1,876 MiB` incl. 2 banks) — fits even at `256k` (`3,527 MiB` cache)! |
| **Recurrence Family** | Gated Delta Product (GDP, 3 Householder updates/tok) -> TC-WY (`9a46583d8`) | Mamba-2 SSD (`d_state=128, n_heads=64, headdim=64, n_groups=8`, BF16 `dt` boundaries) | Cannot copy GDP WY math; apply the **same pattern**: chunkwise `sm_86 m16n8k16` Tensor-Core SSD scan with strict FP32 state/carry and exact sequential-decode gate (`b68f55006`). |
| **Attention Family** | DSA (`D=256`, sparse indexer) | Dense NoPE `16:1` GQA (`32 Q / 2 KV, D=128`, `f16` KV) | Prefill attention is `63.4%` of `128k` on KING; needs dedicated `16:1` GQA `mma.m16n8k16` FlashAttention-2 prefill kernel (leaving decode `gqa_flash_decode_bf16` untouched). |

### Extracted Patterns & Invariants by Upstream Commit (`schlambos/ninfer-nemochonk-3090` / `iamwavecut/ninfer-all`)

1. **Borrow-gate double-charge fix (`d85e63059`) & Fixed-VA Workspace (`71648837c`):**
   - *Bug prevented:* `71648837c` checked `kv_backed + borrow <= cache - locked + free - keep`, double-charging KV memory that had already been subtracted from `cache`. On long prompts this silently refused the borrow and collapsed wide spans back to 1-chunk (`2×` I/O regression).
   - *Invariant extracted:*
     - Reserve a single contiguous virtual address range (`cuMemAddressReserve`) covering `ExpertCache` + prefill borrow arena (fixed VAs keep decode CUDA Graphs valid across drain/return).
     - `prompt_span_borrow_fits(borrow_bytes)`: charge **ONLY `borrow_bytes`** against `(cache_bytes - locked_bytes) + (free_bytes - keep_bytes)`.
     - `span_that_fits(...)`: if the target span (e.g. `32,768` or `16,384`) exceeds available borrowable bytes (e.g. under extreme context or VRAM pressure), step down smoothly to the **widest multi-chunk whole-chunk span that fits** — never all-or-nothing collapse to 1-chunk.
2. **Streams-tail without words-tail borrow (`88dbb98c6`):**
   - *Pattern extracted:* Separate **mandatory span buffers** (hidden ping-pong + 2 expert banks + router metadata) from **optional decoded-matrix cache buffers** (e.g., cached dequantized BF16 dense projections across chunks of a span). If total budget fits streams + optional cache, borrow both; if tight (e.g. `256k` tail or explicit `--moe-cache-mib`), borrow the mandatory span buffers alone and re-dequant per chunk instead of dropping back to 1-chunk!
3. **Expert prefetch resume (`c9b24e194` / PR `#1146`, `34f5fc3bd`, `42194a4b2`):**
   - *Pattern extracted:* Layer-ahead prefetch (`h2d_stream_` filling bank `next_bank` for MoE layer `eslot + 1` while `compute_stream_` runs layer `eslot` on `cur_bank`) must track `(bank, target_eslot, next_expert_idx, completion_events[])` cleanly across:
     - short tail spans/chunks (where the current span has few tokens so layer `l` compute finishes before all `128` experts of layer `l+1` have transferred — wait on per-batch/per-expert readiness instead of discarding/restarting the in-flight bank!),
     - prefill -> decode transitions (sync/drain prefetch cleanly before seeding `ExpertCache` for decode, and if another prefill turn arrives later after decode modified the cache, cleanly re-drain and resume prefetch without stale bank tags).
   - Note on `42194a4b2` (3-deep `26 MiB` ahead ring): Issuing layer-ahead H2D in small batches (e.g., `8` experts = `42.8 MiB` per batch, recording a completion event per batch) lets `compute_stream_` begin executing experts `0..7` of layer `l+1` as soon as batch 0 lands, even on short tail spans where compute outruns H2D!
4. **Host huge pages behind translating IOMMU (`cef56b041` / PR `#1058`):**
   - *KING hardware check (`[measured]`):* `/sys/bus/pci/devices/0000:01:00.0/iommu_group/type` = **`DMA-FQ`** (translating IOMMU), `/sys/kernel/mm/transparent_hugepage/enabled` = `[always]`, `defrag` = `[defer+madvise]`.
   - *Measured nuance:* Our single contiguous `15.39 GiB` `cudaMallocHost` slab already achieved **`26.51 GB/s`** `[measured]` on KING (near PCIe Gen 4 x16 practical ceiling) because Linux THP `[always]` collapsed most of it to 2 MiB pages, **but** `cudaMallocHost` took **`3.65 s`** `[measured]` single-threaded at startup (plus `1.19 s` teardown) and relies on global `thp=always` without `MADV_HUGEPAGE` defrag enforcement.
   - *Pattern extracted:* Allocate the host expert slab with `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` + `madvise(MADV_HUGEPAGE)` (when IOMMU is `DMA` / `DMA-FQ`) + parallel OpenMP page touch/read + `cudaHostRegister(cudaHostRegisterDefault)`. Guarantees 2 MiB IOMMU IOTLB coverage regardless of host THP fragmentation and cuts startup pinning latency.
5. **Batched async copies (`3aca3724c`, `88dbb98c6:src/core/memcpy_batch.h`):**
   - *Pattern extracted:* On CUDA `>= 13000` (KING has CUDA 13.5), `cudaMemcpyBatchAsync` with `cudaMemcpySrcAccessOrderStream` submits an entire batch of H2D expert copies (e.g., `8–128` experts into a bank, or `791` cache-seed experts at prefill->decode transition!) in **one driver call** with clean fallback to looped `cudaMemcpyAsync`.
6. **Streaming loads (`__ldcs`) for cold expert weights (`src/models/mistral5/experts.cu:411`, `projection.cu`):**
   - *Pattern extracted:* Cold expert slabs read once during prefill dequantization (`dequant_iq4_nl_to_bf16`) pollute L2 (only `4 MiB` on RTX 3070!), evicting hot activations (`d_norm_buf_`, `d_exp_in_`, cuBLAS tiles). Reading cold expert `qs` and `scales` via `__ldcs` (L1 bypass / L2 evict-first) keeps activations L2-resident. For `T == 1` decode, we must verify `__ldcs` does not regress cached-hit decode (`88.80 tok/s` floor) — apply `__ldcs` strictly to streaming/cold prefill dequant (and test/isolate decode).
7. **Launch `route()` + host doorbell before mixer/shared projections (`5360eb660`):**
   - *Regime nuance:* In Cascade-3 (`NemotronH`), MoE layers have **no** attention/Mamba mixer inside the same layer (Mamba/Attention/MoE are separate layers), **but** every MoE layer DOES have a `shared_expert` (`up_proj [3712, 2688]` + `relu2` + `down_proj [2688, 3712]`)!
   - *Pattern extracted:* In prefill (`forward_moe_layer` / wide-span MoE), launch `rms_norm` -> `router GEMM` -> `moe_router_topk_f32` -> **pinned async D2H of `topk_idx/topk_w` on `d2h_stream_` + event/doorbell** FIRST, and **IMMEDIATELY launch the shared expert GEMMs (`shared_up` + `relu2` + `shared_down`) on `compute_stream_` BEFORE waiting on the router D2H and building CPU buckets!** Today (`src/engine.cpp:780-972`), the engine synchronously blocks on router D2H, builds all 128 buckets on CPU while the GPU sits idle, runs all 128 routed experts, and runs the shared expert LAST! Moving shared expert right after `route()` hides 100% of router D2H + host bucketization latency behind useful Tensor-Core GEMM work (identical to what our decode path already does in `forward_moe_decode_streaming`!).
8. **Recurrence scan reduction-order gotcha (`b68f55006`, `9a46583d8`):**
   - *Named failure mode:* Upstream `iamwavecut/ninfer-all` `#1033` (studied via `schlambos/ninfer-nemochonk-3090`) changed reduction order in the prefill scan; micro-tests passed, yet BF16 rounding drift moved corpus PPL. Fixed in `b68f55006` by preserving exact FP32 carry / BF16 boundary semantics and comparing multi-chunk outputs + nonzero-carry states directly against sequential `T=1` decode.
   - *Hard gate invariant:* Our chunkwise Tensor-Core Mamba-2 SSD scan (`sm_86 m16n8k16`, FP32 state/carry, exact BF16 `dt` boundaries matching `kernels/mamba2.cu:56, 102-103`) must pass a dedicated multi-chunk + nonzero-carry equivalence test against sequential `T=1` decode on captured real Cascade-3 layers BEFORE any corpus run.
9. **Post-decode promotion round cap (`80378330f` / PR `#1088` — ONE authorized A/B):**
   - *Regime nuance:* Upstream (`iamwavecut/ninfer-all`, PR `#1088`, studied via `schlambos/ninfer-nemochonk-3090`) caps background promotion copies to `4 MiB` per decode step (`kRoundBytes = 4 MiB` ≈ `1` expert) to avoid PCIe/GDDR6 contention on decode. For Cascade-3, `1` expert is `5.3525 MiB` (`5,612,544 B`), so upstream's `~4 MiB/step` cap maps cleanly to `max_bg_promos_per_tok = 1` (`1` expert = `5.35 MiB`/step, or `0` = Slice A default). Notice `src/engine.h:39` ALREADY has the `max_bg_promos_per_tok` knob (currently default `0` after Phase 3 `bg={0,4,8,12}` showed `bg >= 4` regressed decode; **`bg = 1` was never tested on Slice A!**). Per brief item 8, we will run exactly ONE clean A/B (`bg=0` vs `bg=1` = `~5.35 MiB`/step post-decode cap) and keep the faster.

---

## 5. Audit Conclusion & Readiness for Step 2 Plan

All `475.38 s` of `128k` prefill are 100% accounted for (`dropped_records = 0`). To move `128k` prefill from `274.6 tok/s` (`475 s`) toward the RTX 3070 hardware ceiling (`~2,000+ tok/s`, `~50–65 s` `[estimated]`), Step 2 must attack ALL four measured pillars together:
1. **Prefill GQA Attention (`301.49 s`, `63.4%`)**: `sm_86` `mma.m16n8k16` BF16 Tensor-Core FlashAttention-2 prefill kernel (leaving `f16` KV layout and `gqa_flash_decode_bf16` decode kernel bit-for-bit untouched).
2. **MoE Compute + PCIe H2D (`127.19 s` GPU + `77.50 s` H2D + `13.0 s` host-stall gaps)**: Elastic fixed-VA cache borrow + multi-chunk span batching (`16k–32k` spans with graceful step-down & streams-only fallback) + 2 full-layer double-buffered expert banks (`1,370 MiB`, batched `cudaMemcpyBatchAsync`, short-tail resume) + BF16 dequant (`__ldcs`) + Tensor-Core `cublasGemmEx(CUBLAS_COMPUTE_32F)` + pinned routing buffers + `route()`-before-shared overlap.
3. **Mamba-2 Projections & Scan (`24.86 s` `magma_sgemmEx` + `5.56 s` scan + `1.17 s` Q8 dequant)**: Replace `CUBLAS_COMPUTE_32F_PEDANTIC` with `CUBLAS_COMPUTE_32F` (strict FP32 accumulation on `sm_86` BF16 Tensor Cores, verified vs `tests/bf16_baseline/`) + wide-span Q8 dequant amortization + gated chunkwise Tensor-Core Mamba-2 SSD prefill scan.
4. **Host Huge Pages & Promotion A/B**: `mmap` + `MADV_HUGEPAGE` + parallel load + `cudaHostRegister` for the `15.39 GiB` expert slab; single `bg=0` vs `bg=1` (`~5.35 MiB`/step) post-decode promotion A/B.
