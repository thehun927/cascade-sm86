# Tinker Slice C (Expanded) — Step 2: Minimal Implementation Plan

**Date:** 2026-12-20  
**Branch:** `tinker-sandbox`  
**Audit Basis:** `docs/tinker_sliceC_audit.md` (`bench/tinker/sliceC_audit_128k_cupti.json`, `dropped_records = 0`)  
**Baseline to Defend (Slice A, `f16` KV):** Decode `102.94 / 92.57 / 88.80 / 69.10 tok/s` (`4k / 32k / 128k / 256k`), Prefill `697.6 / 525.1 / 274.0 / 148.1 tok/s`.  
**Frozen Quality Bar:** Direct comparison vs `tests/bf16_baseline/` (Camouflage Rule).

---

## 1. Non-Negotiable Invariants & Fences

1. **Decode `f16` KV kernel untouched:** `gqa_flash_decode_bf16` / `gqa_flash_decode_splitk_kernel` / `kv_cache_append_decode_bf16` (`kernels/attention.cu:177-543`) and `[kv_h, max_seq_len, 128]` `f16` KV layout are NOT modified.
2. **FP32 SSM/conv states & BF16 `dt[64]` untouched:** Mamba weight quant (`Q8_0_SOA32_DTBF16` + `Q8_0_SOA32`) stays exactly as Slice A shipped.
3. **Decode CUDA Graphs untouched & valid across borrow/return:** Permanent workspace pointers captured in `init_decode_graphs()` never move; prefill span workspace borrows ONLY the drained `ExpertCache` fixed-VA VMM arena (`locked = 0` during cold prefill).
4. **No per-commit benchmark loops:** Phased implementation commits, each unit/sanity-verified green (or reverted), followed by ONE clean validation pass (plus the ONE authorized promotion A/B).
5. **Hard Gate stops the line:** If the chunkwise Tensor-Core Mamba-2 prefill scan fails strict sequential-decode equivalence on real captured multi-chunk layers (with nonzero carry), it does NOT ship — stop, document, report.

---

## 2. Phased Implementation Order (5 Minimal Commits)

### Commit C1 — BF16 Tensor-Core GEMM, Streaming `__ldcs` Dequant, Pinned Routing & `route()`-Before-Shared
- **Targets audited bottlenecks:** `#2` FP32 SGEMM (`75.8 s`), `#3` FP32 dequant (`43.2 s`), `#4` `CUBLAS_COMPUTE_32F_PEDANTIC` `magma_sgemmEx` (`24.9 s`), `#5` `732k` pageable `cudaMemcpyAsync` stalls (`425 s` host / `13.0 s` GPU gaps), `#7` BF16↔FP32 casts (`5.1 s`).
- **Files:**
  - `kernels/linear.cu`, `src/engine.cpp`: Switch cuBLAS math mode to `CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION` (dropping `CUBLAS_PEDANTIC_MATH`) and `linear_bf16_ldc` / `linear_bf16_to_f32` to `CUBLAS_COMPUTE_32F` (enables `sm_86` `mma.m16n8k16` BF16 Tensor Cores with strict FP32 accumulation; `linear_f32` router stays exact FP32).
  - `kernels/iq4_nl.cu`, `kernels/kernels.h`: Add `dequant_iq4_nl_to_bf16` using `__ldcs` (evict-first streaming loads on cold `qs` and `scales`) and vectorized BF16 writes (`2×` less GDDR6 traffic, zero L2 activation thrash). Vectorize `dequant_q8_0_to_bf16` (`uint4` loads + `__ldcs`).
  - `src/engine.cpp`, `src/engine.h`: Switch `launch_iq4_linear_bf16` and prefill MoE routed experts (`M > 1`) to `dequant_iq4_nl_to_bf16` + `linear_bf16` (leaving `M == 1` GEMV untouched). Replace pageable `std::vector` router D2H and bucket H2D with flat pinned host arrays. Reorder MoE prefill to launch `route()` + pinned D2H on `d2h_stream_` BEFORE launching the shared expert on `compute_stream_`, hiding D2H + CPU bucketing behind shared-expert TC GEMMs.
- **Verification:** Existing unit tests (`--test-iq4`, `--test-qcore`) + short prompt logit check vs Slice A.

### Commit C2 — `sm_86` Tensor-Core FlashAttention-2 Prefill Kernel (`16:1` GQA, `D=128`)
- **Targets audited bottleneck:** `#1` scalar `gqa_causal_prefill_grouped_bf16_kernel` (`301.49 s`, `63.4%` of `128k` prefill; `~18.4 s` / `30%` of `32k`).
- **Files:** `kernels/attention.cu` (`gqa_causal_attention_bf16` ONLY — zero edits to `gqa_flash_decode_*`).
- **Kernel geometry (`sm_86`, `16:1` GQA, `D = 128`):**
  - `8` warps (`256` threads/block): each warp owns `1` query token × ALL `16` Q heads (`Br = 8 tok × 16 heads = 128` Q rows sharing ONE KV head `kv_h`). Every row within a warp shares the exact same causal cutoff `past_len + t_q + 1` (zero intra-warp causal divergence).
  - Double-buffered `cp.async.cg` KV tiles `Bc = 32` (`K[32, 128]` + `V[32, 128]` × `2` stages = `~34 KiB` padded SMEM -> `2` blocks/SM inside `100 KiB` carveout, `128 FLOPs/byte` arithmetic intensity -> 100% Tensor-Core compute-bound!).
  - `S[16, 32] = Q @ K^T` via `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (FP32 scores), FP32 online softmax (`m, l, alpha`), `O += P_bf16 @ V` via `mma.m16n8k16` into FP32 accumulators, final `O / l` cast to BF16.
  - Reverse `t_blk` launch order (longest causal rows scheduled first -> eliminates wave-tail load imbalance).
- **Verification:** Dedicated equivalence check vs the scalar prefill kernel across varying `(T, past_len)` including non-multiple-of-8/32 tails (`max_abs < 1e-2`, `cos > 0.99999`), plus K1 KV canary spot-check.

### Commit C3 — Fixed-VA Elastic Cache Borrow, Multi-Chunk Span Batching, Layer-Ahead Prefetch & `cudaMemcpyBatchAsync`
- **Targets audited bottlenecks:** `2,054 GB` (`77.5 s`) per-chunk PCIe expert streaming, `727k` dequant launches, `4.07M` kernel launches, and `0.2 s` cache seeding overhead.
- **Files:** `CMakeLists.txt` (link `CUDA::cuda_driver`), `src/vmm_arena.h`, `src/memcpy_batch.h`, `src/expert_cache.{h,cpp}`, `src/engine.{h,cpp}`.
- **Design & Upstream Invariants Applied:** (all bare commit hashes in this section are upstream commits in `schlambos/ninfer-nemochonk-3090` / `iamwavecut/ninfer-all`)
  - **Fixed-VA VMM backing (`71648837c`):** Back `ExpertCache::d_pool_` via `cuMemAddressReserve` + `cuMemCreate` + `cuMemMap` (2 MiB granules, fixed VA across lifetime). `drain_for_prefill()` clears LRFU mappings (`locked = 0`) and lends the fixed-VA buffer directly to the wide-span workspace; `return_from_prefill()` restores it for decode seeding with zero pointer changes and zero CUDA Graph invalidation.
  - **Single-charge borrow gate & graceful step-down (`d85e63059`, `88dbb98c6`):**
    - `prompt_span_borrow_fits(borrow_bytes)` checks ONLY `borrow_bytes <= (cache_bytes - locked_bytes)` (plus any spare VMM-mappable free bytes above `320 MiB` reserve — never double-charging `RuntimeState` KV/SSM!).
    - `span_that_fits()` picks the widest whole-chunk span `S` in `{32768, 24576, 16384, 12288, 8192, 6144, 4096, 2048}` (capped at `T`).
    - Mandatory span borrow at `S = 32,768`: `2 × 685.1 MiB` full-layer expert banks (`1,370.25 MiB`) + `2` span hidden ping-pong (`336.0 MiB`) + `1` span norm (`168.0 MiB`) + `1` span shared_out (`168.0 MiB`) + BF16 weight scratch (`26.25 MiB`) + tiled `M <= 2048` expert IO (`28.25 MiB`) + router/bucket meta (`3.0 MiB`) = **`2,100 MiB`** (`50%` of `128k` `4,212 MiB` cache; `60%` of `256k` `3,527 MiB` cache!).
    - Optional words-tail (`88dbb98c6`): `+74 MiB` caches dequantized BF16 Mamba `in_proj`/`out_proj` across all chunks of the span; omitted gracefully when tight so the wide span NEVER collapses to 1-chunk!
  - **Double-buffered layer-ahead prefetch with short-tail resume (`#1146`, `34f5fc3bd`, `42194a4b2`, `3aca3724c`):**
    - Fill each `128`-expert bank on `h2d_stream_` in `16` batches of `8` experts (`42.8 MiB`/batch) via `cudaMemcpyBatchAsync` (CUDA 13.5, with looped `cudaMemcpyAsync` fallback), recording `ev_bank_batch_ready_[bank][bi]`.
    - Track `(bank, target_eslot, batches_issued)` so short tail spans consume/resume in-flight prefetches cleanly without discarding or restarting, and `eslot == 22` prefetches `eslot == 0` of the next span.
    - Also use `cudaMemcpyBatchAsync` in `ExpertCache::seed_from_prefill_counts`.
  - **Exact BF16 accumulation order preserved:** Routed experts still accumulate in ascending expert-ID order `0..127` (`moe_scatter_weighted_add_bf16`), then `+ shared_out`, then `+ x_in`.
- **Verification:** Spanned prefill vs 1-chunk prefill equivalence test (`--test-span-eq`), verifying identical logits, KV state, and SSM state across span boundaries.

### Commit C4 — Chunkwise Tensor-Core Mamba-2 Prefill Scan (`sm_86 m16n8k16`) — HARD GATED
- **Targets audited bottleneck:** `#6` sequential `mamba2_ssm_scan_f32_d128_kernel` (`5.56 s` at `128k`, `~1.4 s` at `32k`).
- **Files:** `kernels/mamba2.cu`, `kernels/kernels.h`, `src/engine.cpp`, `src/main.cpp` (`--test-mamba-scan-gate`).
- **Design:**
  - Chunk size `Q = 64` (`n_heads = 64`, `headdim = 64`, `d_state = 128`, `n_groups = 8`).
  - Exact BF16 `dt` boundaries (`dt_sum = bf16(dt_raw + dt_bias)`, `dt = bf16(softplus(dt_sum))`) matching `kernels/mamba2.cu:102-104`.
  - 4-stage Mamba-2 SSD decomposition:
    1. Intra-chunk Gram `CB[64, 64] = C_bf16 @ B_bf16^T` via `mma.m16n8k16.f32.bf16` (zero input rounding since `xbc` is already BF16 after `conv1d+silu`!), causal log-decay mask `G[t,s] = expf(L[t]-L[s])*dt[s]*CB[t,s]` in FP32, `Y_diag = G @ X` via `sm_86` Tensor Cores.
    2. Local chunk state `dH[64, 128] = X^T @ B_decayed` via `sm_86` Tensor Cores -> FP32.
    3. Sequential inter-chunk state carry `H_carry = expf(L[Q-1]) * H_carry + dH` strictly in **FP32** (`64×` fewer sequential steps).
    4. Off-diagonal output `Y_off[t, p] = expf(L[t]) * (C[t] @ H_start^T) + Y_diag[t, p] + D[h] * x[t, p]` -> FP32 `y_out`.
  - **Precision safeguard against Matt Gibbons' gotcha (`b68f55006` in `schlambos/ninfer-nemochonk-3090`):** Evaluate `BF16` vs `TF32` (`mma.m16n8k8.f32.tf32`) for the decay-scaled contractions (`G @ X`, `X^T @ B_decayed`, `C @ H_start^T`) against sequential decode.
- **HARD GATE (before ANY corpus run):** Run `--test-mamba-scan-gate` comparing chunkwise scan outputs AND final FP32 `ssm_state` directly against sequential `T=1` decode on real captured Cascade-3 layers (`L0, L2, L24, L50`) over `4,096` tokens (including nonzero initial carry state across multiple chunks). Gate fails -> STOP, revert/keep gated off, document, report.

### Commit C5 — Host Huge Pages (`MADV_HUGEPAGE`, `iamwavecut/ninfer-all` `#1058` via `schlambos/ninfer-nemochonk-3090`) + Single Promotion Policy A/B (`#1088`)
- **Targets audited items:** `3.65 s` single-threaded `cudaMallocHost` startup stall + guaranteed 2 MiB THP backing behind KING's `DMA-FQ` IOMMU; authorized `bg=0` vs `bg=1` (`~5.35 MiB`/step) post-decode promotion A/B.
- **Files:** `src/c3k_loader.cpp`, `src/safetensors_loader.h`, `src/safetensors_loader.cpp`, `src/engine.h`.
- **Implementation:**
  - Replace `cudaMallocHost` for the `15.39 GiB` expert slab with `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` + `madvise(MADV_HUGEPAGE)` (when IOMMU `DMA`/`DMA-FQ` detected) + OpenMP parallel `pread()` touch + `cudaHostRegister(cudaHostRegisterDefault)` (cleanly freed via `cudaHostUnregister` + `munmap`).
  - Run the ONE authorized clean-window decode A/B (`bg=0` vs `bg=1` = `5.35 MiB`/step post-decode cap) at `4k / 32k / 128k`; set default to the faster arm.

---

## 3. Step 3 Clean Validation Pass (One Pass Against `tests/bf16_baseline/`)

1. **§4.2 Full Correctness Suite:** 20-prompt / `4,165`-step TF + 18-prompt corpus PPL vs frozen `tests/bf16_baseline/` (`0` NaN, TF `>= 95.0%`, cos `>= 0.9990 / 0.9940`, `|ΔPPL| <= 1.0%`).
2. **`128k` K1 KV Canary/Readback & K2 Passkeys:** `0/0/0/0` bit-exact K1 at `128k` + `10/10` exact K2 passkeys (`32k / 128k / 256k`, highlighting `128k` 4/4 and full 10/10).
3. **`128k` M2a SSM Drift Spot-Check:** `--test-ssm-drift --skip-256k` (M1 4k equivalence + M2a `128k+4096` drift bounds).
4. **Clean-Window Benchmark Matrix:** Prefill tok/s at `32k` & `128k` (plus `4k` & `256k`), and decode tok/s at `4k / 32k / 128k / 256k` defending Slice A (`102.94 / 92.57 / 88.80 / 69.10 tok/s`).
5. **Final Doc & Commit:** `docs/tinker_sliceC_prefill.md` with full Slice A vs Slice C tables and `[measured]`/`[derived]`/`[estimated]` labels.
