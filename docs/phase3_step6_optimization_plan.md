# Phase 3 Step 6 — Kernel & Streaming Optimization Design + Gate 3 Run-Sheet

**Date:** 2026-12-19
**Author:** Design Review (Carbon — an independent review model; `sm_86` / KING Architecture Review; see `docs/DEVELOPMENT.md`)
**Branch:** `phase3-king-engine`
**Scope:** Design-only specification for Step 6 optimization levers and the formal Gate 3 qualification protocol. No code or `.c3k` containers modified.
**Target Hardware:** KING — RTX 3070 (`sm_86`, GA104, 46 SMs, 8 GiB GDDR6, `370–374 GB/s` measured sustained bandwidth), Ryzen 7 7800X3D (8c/16t Zen 4 AVX-512, `70.6–75 GB/s` measured sustained DDR5), 61 GiB RAM, PCIe Gen 4 x16 (`~24.5 GB/s` practical pinned H2D, full-duplex, 2 async copy engines).
**Target Container:** `models/cascade3_iq4nl_qcore.c3k` (`Mamba-2 = BF16` per Rule 3, `KV = BF16/f16`, `lm_head = Q8_0_SOA32`, `shared_experts = IQ4_NL_SOA32`, `attention = IQ4_NL_SOA32` un-permuted Q/K, `routed_experts = IQ4_NL_SOA32` contiguous `[up | down]`, `routers/norms/emb = FP32/BF16`).

---

## 0. Baseline Audit & Overlap Accounting (`128k` Headline Tier)

Before designing individual levers, we must account accurately for how Step 5's measured timers combine into wall time—avoiding the common mistake of double-counting overlapped GPU and CPU reductions.

From `bench/phase3_step5_bench.json` at `128k` (`ctx = 131,072`, `prompt_tokens = 130,554`, `255` timed decode steps):

- **Best graphed wall (`128k_cpu75`):** **`54.29 tok/s` (`18.419 ms/tok`)**, `602` cache slots (`3,222 MiB`, `20.45%` of `2,944` total experts), `58.29%` hit rate (`80.44` hits/tok), `14.39` GPU misses/tok (`81.13 MB/tok` PCIe), `43.17` CPU misses/tok, **`3,068` evictions** (`5.10×` full cache turnovers in 255 tokens).
- **Profiled ungraphed components (`128k_cpu85_profile`, `19.360 ms/tok` wall vs `18.671 ms/tok` graphed):**
  - Sequential non-MoE-body components: `embed = 0.007 ms`, `mamba = 5.002 ms` (`1,883 MB/tok` @ `374 GB/s` — **100% of GDDR6 wall, irreducible under Rule 3**), `attn = 5.579 ms` (`0.464 ms` IQ4 Q/K/V/O + `5.115 ms` FlashDecoding on `802.9 MB` [`765.7 MiB`] BF16 KV @ **`157.0 GB/s`**), `moe_router = 0.493 ms` (`~0.28 ms` graphed), `moe_combine = 0.149 ms` (`~0.07 ms` graphed), `lm_head = 1.039 ms` (`374.3 MB` `Q8_0` @ **`361.0 GB/s` — 98% of GDDR6 wall**).
  - Concurrent MoE-body components: `moe_shared = 1.330 ms` + `moe_routed_gpu = 3.014 ms` (`4.344 ms` GPU stream, incl. PCIe `ev_miss_ready_` waits) running **in parallel** with `moe_cpu_wait = 4.132 ms` (`52.84` CPU misses × **`78.19 µs/miss` = `71.8 GB/s` DDR5 — 96% of DDR5 ceiling**). Note `t_cw0` in `src/engine.cpp:1020` begins ~10 µs after `cpu_pool_.submit()` (immediately after async GPU kernel launch enqueueing), so `moe_cpu_wait_ms` measures *total* CPU worker active time, not just unhidden residual wait.
  - **Reconciliation:** Sum of profiled timers = `20.745 ms/tok` vs `19.360 ms/tok` profiled wall (`1.385 ms/tok` already hidden by GPU/CPU overlap) and `18.671 ms/tok` graphed wall (`0.688 ms/tok` saved by CUDA graphs + removing profiling syncs). In `128k_cpu75` (`18.42 ms/tok`), **non-MoE-body graphed time is `~11.62 ms/tok`** and **the 23 MoE bodies occupy `~6.80 ms/tok`** (`~296 µs/layer`).
  - **Unit correction on KV floor:** `768 MiB` at `131,072` tokens (`765.7 MiB` at `130,682` avg tokens) is **`802.9–805.3 MB` decimal**, so at `370.0 GB/s` (`370 MB/ms`) the 100%-bus physical KV read floor is **`2.17–2.18 ms/tok`** (not `2.08 ms/tok`, which divided MiB by decimal GB/s).

---

## 1. Concrete Kernel & Systems Designs for the Three Levers

### Lever 1 — FlashDecoding KV Bandwidth (`kernels/attention.cu`, `src/engine.{h,cpp}`)

#### 1.1 Root-Cause Diagnosis (`157 GB/s` = `42%` of GDDR6 Ceiling)
Inspecting `gqa_flash_decode_splitk_kernel` (`kernels/attention.cu:153-243`) exposes two compounding microarchitectural bottlenecks on `sm_86`:
1. **Zero Memory/Compute Overlap (Synchronous Barrier Drain Every `8 KiB`):** The loop issues `LDG.E.64` (`uint2`, 8B) into `s_k[16][32]` and `s_v[16][32]`, immediately blocks at `__syncthreads()`, executes 16 serial iterations of compute, and hits a second `__syncthreads()`. With `kAttnFlashSplits = 46` (`grid = (2, 46) = 92` blocks = only **2 blocks/SM**, `32` warps/SM = `66.7%` occupancy), each SM has at most `16 KiB` in flight before draining the GDDR6 pipeline completely to zero at `__syncthreads()`. Measured per 16-token tile across 92 blocks: `~2.4 µs` synchronous DRAM load + tail drain followed sequentially by `~2.4 µs` compute/MIO with the GDDR6 bus idle = **`4.78 µs/tile`** (vs the `2.03 µs/tile` `370 GB/s` physical floor).
2. **Excessive MIO `SHFL` & Serial Per-Token Softmax Chain:** Mapping 32 lanes across `head_dim = 128` (`uint2` = 4 BF16s/lane) forces **5 serial `__shfl_xor_sync` instructions** + **1 `__expf` + 4 accumulator rescalings on every single token** (`80` `SHFL` + `32` `LDS.64` + `16` `MUFU.EX2` per warp per 16-token tile), saturating the SM's MIO queue during the compute phase while global memory sits idle. Meanwhile, total Attention math at `128k` is only `12.85 GFLOPs/tok` (`16.0 FLOP/B` vs RTX 3070's `54.9 FLOP/B` FP32 ridge point = `0.63 ms` pure FP32 FMA floor), confirming the kernel is MIO- and pipeline-bubble-bound, not FP32-compute-bound.

#### 1.2 Concrete Implementation Design: 3-Stage `cp.async.cg` Half-Warp GQA Split-K Kernel

- **Data Layout:**
  - **Global KV Cache (Unchanged):** Keep `RuntimeState::d_k_cache[aslot]` and `d_v_cache[aslot]` as `[2, max_seq_len, 128]` BF16 (`256 B` per token row, naturally 16B-aligned for `cp.async`). Zero changes to prefill or `kv_cache_append_*`.
  - **3-Stage Bank-Conflict-Free Shared Memory Ring (`25.5 KiB/block`):**
    ```cuda
    static constexpr int kStages = 3;
    static constexpr int kTileTok = 16;
    static constexpr int kRowStrideU4 = 17; // 16 x uint4 (256B) + 1 x uint4 (16B) pad = 272B (68 words)
    __shared__ alignas(16) uint4 s_k[kStages][kTileTok][kRowStrideU4];
    __shared__ alignas(16) uint4 s_v[kStages][kTileTok][kRowStrideU4];
    ```
    *Bank-conflict proof:* Stride is `17` `uint4`s = `68` 32-bit banks (`68 ≡ 4 mod 32`), preserving 16-byte alignment required by `cp.async.cg.shared.global` and `LDS.128`. In our half-warp layout (`tok = 2*m + (lane >> 4)`, `col = lane & 15`), quarter-warp 0 (`lanes 0..7`) hits banks `(4*tok + 4*col) mod 32` (all 32 banks, **0 conflicts**), quarter-warp 1 (`lanes 8..15`) hits all 32 banks (**0 conflicts**), and quarter-warps 2–3 (`sub = 1`, `tok = 2*m + 1`) likewise hit all 32 banks with **0 bank conflicts**.
  - **Split-K Workspace Expansion:** Increase `kMaxAttnSplits` from `64` to `128` in `attention.cu` (`__shared__ float sm[128], sl[128]`) and allocate `d_attn_split_{m,l,acc}_` for `kAttnFlashSplits = 69` in `CascadeEngine::init()` (`32 × 69 × 128 × 4 B = 1.13 MiB`, adding only `+68 KiB` over Step 5 and remaining **100% resident inside GA104's `4 MiB` L2 cache** between Stage 1 and Stage 2).

- **Parallelism Strategy:**
  - **Grid & Occupancy (`100%` SM Warp Residency, Zero Tail Wave):**
    Launch `grid1(n_kv_heads = 2, kAttnFlashSplits = 69) = 138` blocks of `512` threads (`16` warps = all `16` Q heads sharing `kv_h`), decorated with `__launch_bounds__(512, 3)`.
    - `138` blocks across `46` SMs = **exact `3` blocks/SM (`1,536` threads = `48` warps/SM = `100%` hardware occupancy) in a single co-resident wave (`0` tail-wave stragglers)**.
    - Shared memory per SM = `3 × 25.5 KiB = 76.5 KiB <= 100 KiB` (`sm_86` max SMEM/SM; set `cudaFuncSetAttribute(gqa_flash_decode_splitk_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100)` once in `init()`, since `cp.async.cg` bypasses L1 completely and needs zero L1 capacity).
    - Register budget: `65,536 / 1,536 = 42` -> `__launch_bounds__(512, 3)` enforces `<= 40` regs/thread (`q[8] + acc[8] + m + l + temporaries ≈ 36–38` regs, `0` spills).
  - **1-Instruction Cooperative `cp.async.cg` Tile Fetch:**
    One 16-token KV tile is `16 × 256 B (K) + 16 × 256 B (V) = 8,192 B` = **exact `512 threads × 16 B/thread`**.
    - `tid < 256`: copies `K[j0 + (tid >> 4), (tid & 15) * 8]` -> `s_k[stage][tid >> 4][tid & 15]`.
    - `tid >= 256`: copies `V[j0 + ((tid - 256) >> 4), (tid & 15) * 8]` -> `s_v[stage][(tid - 256) >> 4][tid & 15]`.
    - Use `cp.async.cg.shared.global` (`16` bytes, L2-only cache-global hint so streaming KV never pollutes L1) with hardware zero-fill predication `src_size = (j_pos < j_end) ? 16 : 0` for clean boundary handling without divergent branches. Across `138` active blocks × `2` prefetched stages, **`2.26 MB` of coalesced 128B GDDR6 transactions stay continuously in flight** (`14×` Little's Law requirement).
  - **Independent Dual Half-Warp (`16 lanes × uint4`) Inner Loop:**
    Within each warp (`q_h = kv_h * 16 + warp`), split lanes `0..31` into two independent 16-lane half-warps: `sub = lane >> 4` (`0` or `1`) and `d_lane = lane & 15` (`0..15`).
    - Both half-warps load `Q[q_h, d_lane * 8 .. +7]` (`1 × uint4` -> `float q[8]`, pre-multiplied by `scale`).
    - **Zero intra-loop cross-half-warp communication:** `sub = 0` maintains `(m_sub, l_sub, acc[0..7])` over the **8 even tokens** (`s = 0, 2, ..., 14`) while `sub = 1` independently maintains `(m_sub, l_sub, acc[0..7])` over the **8 odd tokens** (`s = 1, 3, ..., 15`).
    - Each `Q · K` reduction uses only **4 `__shfl_xor_sync` steps** (`offset = 8, 4, 2, 1`) across 2 simultaneous tokens (**`2.0` `SHFL`/token vs `5.0` `SHFL`/token in Step 5 — a `2.5×` MIO reduction**).
    - **2-Token Pair Unroll per Half-Warp (4 Tokens/Warp per Rescale):** On full tiles (`tile_len == 16`), unroll `m = 0..7` by 2 (`tok_a = 2*(2*p) + sub`, `tok_b = 2*(2*p+1) + sub`): compute both `score_a` and `score_b` back-to-back (overlapping `LDS.128` and `SHFL` latency via ILP), compute `m_new = fmaxf(m_sub, fmaxf(score_a, score_b))`, rescale `acc[0..7]` by `alpha = (l_sub > 0.0f) ? __expf(m_sub - m_new) : 0.0f` **once per 2 tokens** (cutting `acc` rescaling FMAs and branches in half), then accumulate `p_a * v_a + p_b * v_b`. Handle any partial final tile (`tile_len < 16`) in a clean scalar-token tail loop (`for (int s = sub; s < tile_len; s += 2)`) so out-of-bounds zero-filled rows are **never** included in `(m_sub, l_sub, acc)`.

- **Synchronization Structure (Single-Barrier 3-Stage Software Pipeline):**
  1. **Prologue:** Issue `cp.async` for tile `0 -> stage 0`, `cp.async.commit_group()`; if `n_tiles > 1`, issue `cp.async` for tile `1 -> stage 1`, `cp.async.commit_group()`.
  2. **Steady-State Loop (`tile t = 0 .. n_tiles - 1`):**
     - If `t + 2 < n_tiles`: issue `cp.async` for tile `t + 2 -> stage (t + 2) % 3`; always `cp.async.commit_group()` (even if empty on last 2 tiles, keeping group count uniform).
     - `cp.async.wait_group<1>()` + **ONE single `__syncthreads()`** (guarantees `stage (t % 3)` is visible; safe to write `(t + 2) % 3` without a second barrier because `(t + 2) % 3` was last consumed in iteration `t - 1`, *before* iteration `t - 1`'s `__syncthreads()`).
     - Consume `s_k[t % 3]` and `s_v[t % 3]`.
  3. **Epilogue Half-Warp Merge & Store:**
     Merge `(m_sub, l_sub, acc[0..7])` between `sub = 0` and `sub = 1` using `__shfl_xor_sync(0xFFFFFFFFu, ..., 16)` in exact FP32 log-sum-exp (`m_tot = fmaxf(m0, m1)`, `w0 = (l0 > 0) ? expf(m0 - m_tot) : 0`, `w1 = (l1 > 0) ? expf(m1 - m_tot) : 0`, `l_tot = l0*w0 + l1*w1`, `acc_tot = acc0*w0 + acc1*w1`). `sub == 0` (`lanes 0..15`) writes `2 × float4` (`acc_tot[0..7]`) coalesced to `split_acc[sl_idx * 128 + d_lane * 8]`, and `lane == 0` writes `split_m[sl_idx]`, `split_l[sl_idx]`.
  4. **Stage-2 Combine (`gqa_flash_decode_combine_kernel`):** Keep `grid(32), block(128)` exact `expf` log-sum-exp combine, updated for `num_splits = 69` (`sm[128]`, `sl[128]`), using warp-parallel `fmaxf` reduction over `sm[0..68]` instead of a serial 69-step loop on every thread.
  5. **Contingency 1B (Only if `ncu` shows MIO > 90% limiting DRAM below `320 GB/s`):** Because `G = 16` Q heads match Ampere's native `m16n8k16` Tensor Core tile height, `S[16, 16] = Q_bf16[16, 128] @ K_bf16[16, 128]^T` can run via `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (eliminating all `SHFL`), while keeping `P` and `P @ V` in FP32. Primary SIMT `cp.async.cg` design already puts MIO (`~2.36 µs`/SM-wave) below DRAM (`3.06 µs`/SM-wave) and is preferred first for strict FP32 SIMT parity.

- **Expected `ms/tok` Recovery:**
  - `802.9 MB` KV reads at `128k` move from `157 GB/s` (`5.12 ms/tok`) to **`330–350 GB/s` (`2.29–2.44 ms/tok`, + `0.03 ms` Stage-2 combine)**, recovering **`2.65 – 2.80 ms/tok` at `128k`** (`~0.75 ms/tok` at `32k`, `~0.08 ms/tok` at `4k`, `~5.4 ms/tok` at `256k`). Because Attention is 100% serial on `compute_stream_`, this recovery translates **1:1** into decode wall time.

- **Risks & Mitigations:**
  - *Register spillover above 40 regs/thread dropping occupancy from 3 to 2 blocks/SM:* Enforce `__launch_bounds__(512, 3)` and gate on `nvcc --ptxas-options=-v` (`<= 40` regs, `0 bytes stack frame`). If compiler needs 42–48 regs, fallback `kAttnFlashSplits = 46` (`2` blocks/SM = `92` blocks) with `kStages = 3` still hides DRAM latency cleanly inside `51 KiB/SM`.
  - *Short-context (`<= 4k`) over-splitting overhead:* At `4k` (`3,835` tok), `69` splits still average `55.6` tokens (`3.5` tiles/split) and `split_acc` fits in L2, adding `< 10 µs`; verify `4k` `attn_ms` does not regress vs `0.730 ms`.

- **Phase 2/3 Numerical Invariants Preserved:**
  - Un-permuted Q/K layout, BF16 (`f16`-class) KV storage, FP32 `q * scale` pre-scaling, FP32 `Q·K` inner product, FP32 online softmax `(m, l)` and FP32 `P·V` accumulation (zero BF16 quantization of attention probabilities `P`), exact FP32 `expf` Stage-2 combine -> RNE BF16 output. Only floating-point addition tree order changes (`even/odd` half-warp split + `69` splits vs `46`).

---

### Lever 2 — `iq4_nl` GEMV Bandwidth (`kernels/iq4_nl.cu`, `kernels/kernels.h`, `src/engine.cpp`)

#### 1.3 Root-Cause Diagnosis (`194–231 GB/s` vs `361 GB/s` on `Q8_0` in the Same File)
Comparing `gemv_iq4_nl_2row_bf16_kernel` (`194–231 GB/s`) against `gemv_q8_0_2row_to_f32_kernel` (`361.0 GB/s`, `iq4_nl.cu:255`) and `gemv_bf16_sm86_kernel` (`374 GB/s`, `linear.cu:29`) pinpoints four bottlenecks:
1. **`64` Shared-Memory `LDS.32` LUT Gather Loads per Warp Iteration:** `dot_word_iq4_nl_smem` executes `32` scalar `s_lut[nib][lane]` loads per row (`64` `LDS.32` + `8` `LDS.128` `s_x` loads per warp step). Even without bank conflicts, `sm_86` has only `16` LSU lanes/SM (`0.5` warp `LDS`/cycle/SM), burning `160+` SM LSU cycles per `1,152 B` of GDDR6 weights. `gemv_q8_0_2row_to_f32_kernel` uses pure in-register bit shifts (`0` `s_lut` loads) and hits `361 GB/s`.
2. **Oversized Stride-36 FP32 `s_x` (`14.1–20.0 KiB/block`) + `kWarpsPerBlock = 4` Crushing Occupancy to `25–33%`:** At `K = 3,712` (`shared_down`, `18.3 KiB/block`) and `K = 4,096` (`attn_o`, `20.0 KiB/block`), only `3` blocks/SM × `4` warps/block = **`12` warps/SM (`25%` occupancy, `3` warps/scheduler)** fit in `64 KiB` SMEM—directly explaining why `K = 3,712` drops to `194.4 GB/s` while `K = 2,688` (`16` warps/SM) reaches `219–231 GB/s`.
3. **Only 2 Rows/Warp Reuse of `s_x`:** Computing 4 rows/warp halves remaining `s_x` `LDS.128` traffic and doubles independent global `LDG.E.128` memory-level parallelism per warp.
4. **Under-Occupied Tiny `N = 256` Launches for `attn_k` and `attn_v`:** `attn_k` and `attn_v` (`[256, 2688]`, `32` blocks `< 46` SMs) run at **`47.5 GB/s`** (`8.15 µs` each = `16.3 µs` for `0.77 MB`), despite sharing the exact same input vector `d_norm_buf_` as `attn_q` (`[4096, 2688]`).

#### 1.4 Concrete Implementation Design: In-Register `PRMT` LUT + BF16 Stride-5 `s_x` + 4-Row/Warp + Fused QKV

- **Data Layout (Zero `.c3k` Container Changes):**
  - Keep `.c3k` `IQ4_NL_SOA32` (`qs[N, K/32, 16]` 256B-aligned + `scales[N, K/32]` FP16) **100% untouched**.
  - **Delete `s_lut[16][32]` from shared memory** (`0` bytes SMEM, `0` `LDS.32` instructions).
  - **Compact Bank-Conflict-Free BF16 `s_x_u4` (`80 B` per 32-element block — `2.0×` smaller than Step 5):**
    Store input vector `x` in shared memory in its native BF16 representation (`4 × uint4` = `64 B` data + `1 × uint4` = `16 B` padding = **stride `5` `uint4`s = `20` 32-bit words per 32-element block `b`**):
    ```cuda
    extern __shared__ uint4 s_x_u4[]; // [nb * 5]: K=2688 -> 6.56 KiB, K=3712 -> 9.06 KiB, K=4096 -> 10.00 KiB
    ```
    *Bank-conflict & bit-exactness proof:* Quarter-warp lanes `0..7` reading `s_x_u4[b * 5 + u]` (`b = b0 + lane`, `u ∈ {0..3}`) access word offsets `(lane * 20 + 4*u) mod 32 ∈ {0, 20, 8, 28, 16, 4, 24, 12}` — 8 disjoint 4-bank groups covering all 32 banks (**0 bank conflicts on `LDS.128`**). Because `x` arrives as `bf16_t*`, loading `uint4` BF16 into `s_x_u4` and unpacking via `__bfloat1622float2` in registers produces the **exact same IEEE-754 FP32 values (`0` ULP diff)** as Step 5's `__bfloat162float` store to `s_x`.

- **In-Register Vectorized 4-Nibble `PRMT` (`__byte_perm`) Codebook Lookup (Bit-Exact, Zero Shared Memory):**
  All 16 entries of `kIq4NlValues` are exact `int8_t` integers `[-127 .. +113]`, fitting in **4 immediate `uint32_t` constants**:
  ```cuda
  static constexpr uint32_t kIq4Lut0 = 0xBFAD9881u; // {-127, -104, -83, -65}
  static constexpr uint32_t kIq4Lut1 = 0xF6EADDCFu; // { -49,  -35, -22, -10}
  static constexpr uint32_t kIq4Lut2 = 0x26190D01u; // {  +1,  +13, +25, +38}
  static constexpr uint32_t kIq4Lut3 = 0x71594535u; // { +53,  +69, +89,+113}
  ```
  In GGML half-split packing (`qs[j] = L[j] | (L[j+16] << 4)`), a 32-bit word `w = qv.x` (`qs[0..3]`) already packs two 16-bit groups of four 4-bit selectors: `sel_lo = w & 0xFFFFu` (`{L[0], L[16], L[1], L[17]}`) and `sel_hi = w >> 16` (`{L[2], L[18], L[3], L[19]}`). Decode 4 signed codebook bytes simultaneously in **5 pure ALU instructions** (note `& 0x7777u` avoids `PRMT` sign-fill mode on bit 3):
  ```cuda
  __device__ __forceinline__ uint32_t decode_iq4nl_4nib(uint32_t sel) {
      const uint32_t idx7 = sel & 0x7777u;
      const uint32_t neg  = __byte_perm(kIq4Lut0, kIq4Lut1, idx7); // entries 0..7
      const uint32_t pos  = __byte_perm(kIq4Lut2, kIq4Lut3, idx7); // entries 8..15
      const uint32_t mux  = 0x3210u | ((sel & 0x8888u) >> 1);      // bit3==0 -> 0..3 (neg), bit3==1 -> 4..7 (pos)
      return __byte_perm(neg, pos, mux);
  }
  ```
  Sign-extend the 4 bytes of `decode_iq4nl_4nib(w & 0xFFFFu)` (`(int32_t)(p << 24) >> 24`, etc.) and multiply-accumulate with `(xb[0], xb[16], xb[1], xb[17])`, then `decode_iq4nl_4nib(w >> 16)` with `(xb[2], xb[18], xb[3], xb[19])` in the **exact same `fmaf` sequence** as `dot_word_iq4_nl_smem`. Every row sum is **bit-for-bit identical** to Step 5 while cutting LSU/MIO shared-memory instructions by **9×**.

- **Parallelism Strategy:**
  - **4 Rows/Warp (`gemv_iq4_nl_4row_bf16_kernel` & `gemv_iq4_nl_multi_4row_bf16_kernel`):**
    Set `kWarpsPerBlock = 4` (`128` threads/block), **`4` rows/warp = `16` rows/block** (`row0 = (blockIdx.x * 4 + warp_id) * 4`).
    - Grid waves across `46` SMs: `N = 1,856 -> 116` blocks (`2.52` waves; `count × 116 = 348–696` blocks in multi-hit batch); `N = 2,688 -> 168` blocks (`3.65` waves); `N = 3,712 -> 232` blocks (`5.04` waves); `N = 4,096 -> 256` blocks (`5.57` waves).
    - Occupancy: `6.56–10.0 KiB` SMEM/block allows **`6–9` blocks/SM = `24–36` warps/SM (`50–75%` occupancy, `2.0–2.5×` Step 5)** inside `64–100 KiB` SMEM. To keep registers `<= 56`/thread (`>= 32` warps/SM), unpack `s_x_u4[b * 5 + 0]` & `s_x_u4[b * 5 + 2]` (`8` floats live) for `qv.x, qv.y`, accumulate across `r = 0..3`, then unpack `s_x_u4[b * 5 + 1]` & `s_x_u4[b * 5 + 3]` for `qv.z, qv.w`.
  - **Fused Attention QKV GEMV (`gemv_iq4_nl_qkv_bf16`):**
    Add a thin descriptor kernel accepting `{q_qs, q_sc, d_q, N_q=4096}`, `{k_qs, k_sc, d_k, N_k=256}`, `{v_qs, v_sc, d_v, N_v=256}` over virtual rows `[0 .. 4608)` (`grid = 288` blocks of `16` rows, `K = 2,688`). Loads `d_norm_buf_` into `s_x_u4` once per block and maps each block (`16` divides `4096` and `256` evenly!) cleanly to Q, K, or V with zero intra-block matrix boundary branches. Replaces the 3 separate launches in `init_decode_graphs()` (`src/engine.cpp:425-427`) and `forward_attention_layer()` (`T == 1`).

- **Synchronization Structure:**
  - Cooperative `uint4` load into `s_x_u4` -> single `__syncthreads()` -> warp-independent global loads + `PRMT` FMA loop -> 4-way `__shfl_down_sync` warp reduction -> `lane == 0` BF16 output write (with optional `FUSE_RELU2` / `FUSE_RESIDUAL`). Zero atomics, zero extra streams, 100% CUDA-graph capturable.

- **Expected `ms/tok` Recovery:**
  - Raises sustained `IQ4_NL` GEMV bandwidth from `194–231 GB/s` (`47.5 GB/s` on K/V) to **`335–355 GB/s`** (`90–96%` of KING's `370 GB/s` ceiling, matching `Q8_0` LM head's `361 GB/s` LSU profile):
    - `MoE Shared (23L, 258.2 MB/tok)`: `1.330 ms` -> **`~0.79 ms`** (`-0.54 ms/tok`).
    - `Attn QKVO (6L, 79.0 MB/tok, fused QKV + O_res)`: `0.464 ms` -> **`~0.25 ms`** (`-0.21 ms/tok`, directly serial).
    - `MoE Routed GPU (~80–105 experts/tok, 450–590 MB/tok)`: GEMV compute time drops by **`~40%` (`27 µs -> 16.3 µs/expert`, saving `~0.9–1.1 ms/tok` of GPU stream time)**.
  - *Net wall-time impact:* **`~0.95 – 1.20 ms/tok` immediate wall savings** in isolation at `cpu_share = 0.75` (and `~1.85 ms/tok` at `cpu_share = 0.00`), plus **essential enablement for Lever 3**: shrinking GPU hit cost to `16.3 µs/expert` allows `shared + 5 GPU hits` (`115.5 µs`) to completely hide `1` concurrent `75 µs` CPU miss with `40 µs` to spare.

- **Risks & Mitigations:**
  - *Register bloat from 4-row pointers & `uint4` loads:* Stage `qv` loads two rows or two `uint32_t` words at a time if `ptxas` exceeds `56` regs/thread (`65,536 / (56 * 128) = 9` blocks/SM = `36` warps/SM). Gate on `--test-qcore-gemv` achieving `>= 325 GB/s` on `[3712, 2688]` and `[2688, 3712]`.

- **Phase 2/3 Numerical Invariants Preserved:**
  - **100% bit-exact (`0` ULP difference)** relative to Step 5 `gemv_iq4_nl_bf16` (identical `kIq4NlValues`, identical `__half2float` scale, identical `fmaf` order, identical intermediate BF16 round before `relu2` and `residual`).

---

### Lever 3 — CPU Miss-Wait via Cache Admission, Seeding, Dual-Stream Background Promotion & Deadline-Aware Overlap (`src/expert_cache.{h,cpp}`, `src/engine.{h,cpp}`, `src/cpu_iq4_worker.{h,cpp}`)

#### 1.5 Root-Cause Diagnosis (`4.13 ms` CPU Active Time, `6.80 ms` MoE Body, `5.1×` Cache Churn)
Code audit of `src/engine.cpp`, `src/expert_cache.cpp`, and `src/cpu_iq4_worker.cpp` uncovered **five concrete defects**:
1. **TinyLFU Admission Disabled Whenever `cpu_miss_share > 0` (`src/engine.cpp:938`):**
   ```cpp
   const bool admit = (opts_.cpu_miss_share > 0.0f) ? true : expert_cache_.should_admit(key);
   ```
   In **every** `cpu75` and `cpu85` benchmark run, `should_admit(key)` was bypassed (`admit = true`)! Combined with `cpu_miss_credit_` blindly forcing `15–25%` of misses onto `gpu_misses`, brand-new `freq == 1` one-hit misses unconditionally evicted warm cached experts—causing **`3,068` evictions (`5.10` full turnovers of all 602 slots!)** in just 255 tokens at `128k_cpu75` (vs only `953` evictions in `128k_gpu_only` where `should_admit` was active).
2. **Cold Empty Cache at Decode Step 0 (`seed_cache = false`):** All Step 5 runs entered decode with `0 / 602` slots populated (`forward_moe_layer` never inserts during prefill), wasting the first `42–65` decode tokens (`17–25%` of the 255-step window) just filling empty slots, while existing `record_prefill_use` weighted token `0` (130k tokens back) equally with the local generation tail.
3. **Synchronous PCIe Promotion Stalls on Low-Miss Layers:** Tying cache promotion exclusively to synchronous `gpu_misses` forced `compute_stream_` to stall **`~224 µs` per `5.61 MB` PCIe H2D DMA** even on layers with $M = 1$ or $M = 2$ misses where 8-core AVX-512 (`75 µs` / `150 µs`) finishes `90–165 µs` faster than PCIe (`241 µs`). Meanwhile, during the **`~8.97 ms/tok` of Mamba-2, Attention, and LM Head**, PCIe H2D sat **100% idle**.
4. **Single `copy_stream_` Head-of-Line Blocking Hazard:** Using one `copy_stream_` for both `5.61 MB` expert H2D DMAs and `5.4 KB` router D2H transfers prevents overlapping background H2D promotions with the next layer's router D2H, even though `sm_86` has **2 hardware async copy engines** (1 H2D + 1 D2H) over full-duplex PCIe Gen 4 x16.
5. **CPU Single-Miss Straggler & `128k` `futex` Sleep Bug (`src/cpu_iq4_worker.cpp:214,235`):**
   - `kChunk = 64` divides `n_tasks = 1` (`I_exp = 1,856 -> 29` chunks, `H = 2,688 -> 42` chunks) unevenly across 8 threads (`3` vs `4` chunks in Phase 1; `5` vs `6` chunks in Phase 2), losing `~10 µs` (`11%`) to barrier stragglers on single-miss layers.
   - `spin < 60000` `_mm_pause()` (`~350 µs` on Zen 4) is **shorter than a `128k` Attention segment (`450–900 µs`)**, causing all 7 background workers to fall into `cv_.wait()` OS `futex` sleep **6 times per token** at `128k`, adding `~15–30 µs × 6 = ~0.10–0.18 ms/tok` of `futex_wake` latency.

#### 1.6 Concrete Implementation Design

- **Data Layout & VRAM Slot Reclamation (`+40 to +48` Slots Inside `<= 7.5 GiB`):**
  - **Prefill-Scratch Aliasing & Tighter Reserve:** `d_exp_w_f32_` (`42.0 MiB`), `d_exp_in_f32_` (`16.0 MiB`), and `d_exp_out_f32_` (`16.0 MiB`) (`74.0 MiB` total, `src/engine.cpp:114-127`) are **only** accessed when `T > 1` (`dequant_*_to_f32 + cublasSgemm`) and never touched during `T == 1` decode. Either (a) keep `reserve_b = 320 MiB` (Step 5 peaked at `7,351 MiB` total vs the `7,680 MiB = 7.50 GiB` cap, leaving `329 MiB` unused headroom; `320 MiB` reserve keeps peak total VRAM at **`~7,530 MiB <= 7,550 MiB`**, `130+ MiB` safely below `7.50 GiB`), freeing **`+192 MiB` = `+35` slots** immediately with zero reallocation, and optionally (b) union/sub-allocate the `74 MiB` `T > 1` FP32 dequant scratch with a dynamic tail of `ExpertCache` (`+13` slots during decode, re-marked empty if `T > 1` prefill runs again), bringing `128k` capacity from `602` -> **`~637–650` slots** (`32k`: `~745–758`; `4k`: `~776–789`; `256k`: `~485–498`).
  - **Reuse `d_exp_iq4_slab_` (`2 × 5.61 MB`, Already Allocated!) as Decode Uncached Staging:** Eliminates the `32 MiB` `d_exp_iq4_uncached_` penalty and supports synchronous `g = 1` (or `2`) PCIe overflow on $M \ge 4$ cold bursts without polluting cached slots.
  - **Scan-Resistant Segmented SLRU + Hysteresis TinyLFU (`ExpertCache`):**
    - Partition `num_slots_` into **Probation (`20%`)** and **Protected (`80%`)** doubly-linked lists (`uint8_t seg_[num_slots]`: `0 = empty/probation`, `1 = protected`). New admissions enter Probation MRU; a hit in Probation promotes to Protected MRU (demoting Protected LRU tail to Probation MRU if Protected exceeds `80%`). Victims are **always** chosen from unpinned Probation LRU tail.
    - **Always enforce `should_admit(key)`:** Remove the `opts_.cpu_miss_share > 0.0f ? true : ...` bug. Once no empty slots remain, require NInfer-proven hysteresis **`2 * freq_[key] >= 3 * freq_[victim] + 4`** (`freq[key] >= 1.5 * freq[victim] + 2`).
    - **Smooth Decay:** Every `128` decode tokens (`17,664` lookups), decay `freq_[k] = (freq_[k] * 15) >> 4` (`0.9375×`), preventing abrupt power-of-2 cliff resets while allowing topic adaptation over long `30-min` soaks.
    - **Default Recency-Weighted Prefill Seeding:** Always record routing counts during `T > 1` prefill (`forward_moe_layer` already copies `h_idx` to host—zero added GPU sync!), weighting tokens in the final `2,048` prompt positions by **`4×`** and earlier positions by **`1×`**. Automatically invoke `seed_cache_from_prefill()` at the prefill -> decode transition (`~140 ms` one-time H2D burst, seeding Protected/Probation in frequency order with initial `freq_` scaled gently to `[2..8]` so decode remains adaptive).

- **Parallelism Strategy (Deadline-Aware Dynamic Miss Split + Decoupled Background Promotion):**
  - **Dual Hardware Copy Streams:** Replace `copy_stream_` with two non-blocking streams created in `init()`:
    - `d2h_stream_` (`high` priority): dedicated exclusively to router `topk` + `d_norm_buf_` D2H (`5.4 KB`, PCIe RX / Copy Engine 0) and `24 B` `d_sorted_w_` / `5.4 KB` CPU output H2D if needed.
    - `h2d_stream_` (`normal` priority): dedicated exclusively to `5.61 MB` expert slab H2D DMAs (PCIe TX / Copy Engine 1).
  - **Deadline-Aware Dynamic Compute Partition (Replaces Fixed `cpu_miss_share` Credit):**
    In each MoE layer, given $H$ hits and $M = 6 - H$ misses (sorted descending by `freq_[key]`):
    With calibrated constants $t_{\text{cpu}} = 73\,\mu\text{s}$, $t_{\text{pcie}} = 224\,\mu\text{s}$, $t_{\text{gemv}} = 16.5\,\mu\text{s}$, $t_{\text{shared}} = 34\,\mu\text{s}$:
    - **$M \in \{1, 2, 3\}$ (`>92%` of seeded layers):** Set **`g = 0, c = M`** (`100%` of misses computed by 8-core AVX-512; zero synchronous `224 µs` PCIe stalls! At $M = 1$, `73 µs` CPU execution is **100% hidden** inside `34 + 5 × 16.5 = 116.5 µs` of GPU `shared + 5 hits`).
    - **$M \in \{4, 5, 6\}$ (rare cold bursts):** Set **`g = 1, c = M - 1`**. The single hottest miss streams synchronously on `h2d_stream_` (`224 + 16.5 = 240.5 µs`, into an admitted victim slot if `should_admit`, else `d_exp_iq4_slab_[0]`) in parallel with `3–5` CPU misses (`219–365 µs`), saving `~73 µs` per burst layer. (Keep CLI `--cpu-share 0.00` as an explicit override forcing `c = 0, g = M` for GPU-only ablation.)
  - **Decoupled Async Background Promotion (`bg_promo`):**
    Whenever $g == 0$ and a CPU-computed miss `key` passes `expert_cache_.should_admit(key)` (capped at `<= 3` promotions/token = `<= 16.8 MB/tok` = `~0.68 ms` background H2D, so `h2d_stream_` always finishes well inside the `~8.97 ms/tok` of Mamba-2 + Attention + LM Head), allocate `vslot = expert_cache_.allocate_victim_slot(key)` and issue `cudaMemcpyAsync(slot_ptr(vslot), lw.h_expert_iq4[e], stride, H2D, h2d_stream_)` **asynchronously in the background**—`compute_stream_` does **not** wait on it during the current token!
  - **CPU AVX-512 Pool Refinements (`src/cpu_iq4_worker.cpp`):**
    - Adaptive chunk size: `const int chunk = (n_tasks_ == 1) ? 16 : 32;` (`1,856 / 16 = 116` chunks; `2,688 / 16 = 168 = 21 × 8` exact chunks/thread -> `0%` Phase-2 straggler waste, shaving `n_tasks = 1` from `~82 µs` to **`~71–73 µs`**).
    - Vectorize scale conversion: convert 8 FP16 scales per outer step via `_mm256_cvtph_ps(_mm_loadu_si128(...))` into a small stack array `float d_f32[8]` instead of `2 × nb` scalar `_cvtsh_ss` calls.
    - Raise active spin count in `worker_loop` from `60,000` to `400,000` (`~2.5 ms`), eliminating `futex` sleep/wake stalls across `128k` / `256k` Attention segments while still sleeping cleanly when generation stops.

- **Synchronization Structure (Race-Free Two-Fence Protocol for Background Promotion):**
  Pre-allocate once in `CascadeEngine::init()` (zero per-token allocations):
  - `cudaEvent_t ev_eslot_hits_done_[23]` (recorded on `compute_stream_` immediately after `gemv_iq4_nl_multi_bf16` finishes reading cached slots in MoE slot `eslot`).
  - `cudaEvent_t ev_bg_promo_done_[8]` (ring of 8 `cudaEventDisableTiming` events for background H2D completions).
  - Per-slot state in `ExpertCache`: `int8_t slot_last_read_eslot_[num_slots]` (init `-1`) and `int8_t slot_inflight_ev_[num_slots]` (init `-1`).
  1. **On Cache Hit (`cslot = lookup_hit(key)` in `eslot`):**
     - **Write-before-Read fence:** If `ev_id = slot_inflight_ev_[cslot]; ev_id >= 0`, call `cudaStreamWaitEvent(compute_stream_, ev_bg_promo_done_[ev_id], 0)` and set `slot_inflight_ev_[cslot] = -1` (an instant hardware no-op on subsequent tokens since the `224 µs` DMA finished milliseconds earlier).
     - Record `slot_last_read_eslot_[cslot] = eslot`. After `gemv_iq4_nl_multi_bf16`, record `cudaEventRecord(ev_eslot_hits_done_[eslot], compute_stream_)`.
  2. **On Background Promotion (`vslot = allocate_victim_slot(key)`):**
     - **Read-before-Overwrite fence:** If `prev_eslot = slot_last_read_eslot_[vslot]; prev_eslot >= 0`, call `cudaStreamWaitEvent(h2d_stream_, ev_eslot_hits_done_[prev_eslot], 0)` *before* `cudaMemcpyAsync` into `slot_ptr(vslot)` so an in-flight earlier layer on `compute_stream_` can never have its weights clobbered mid-GEMV.
     - Queue `cudaMemcpyAsync(slot_ptr(vslot), h_src, stride, H2D, h2d_stream_)`, assign `ev_id = bg_ev_cursor_++ & 7`, `cudaEventRecord(ev_bg_promo_done_[ev_id], h2d_stream_)`, set `slot_inflight_ev_[vslot] = ev_id` and `slot_last_read_eslot_[vslot] = -1`.
  3. **On `reset_state()`:** Synchronize `compute_stream_`, `d2h_stream_`, and `h2d_stream_`, and reset all `slot_last_read_eslot_` / `slot_inflight_ev_` entries to `-1`.

- **Expected `ms/tok` Recovery:**
  - Eliminating `5.1×` cache churn + default recency seeding + `+35–48` reclaimed slots raises `128k` cache hit rate from `55–58%` to **`68–75%`** (cutting misses from `57.6/tok` to **`34.5–44.2/tok`**).
  - Removing synchronous `224 µs` PCIe stalls on $M \le 3$ layers, eliminating `d2h_stream_` head-of-line blocking, and shaving `n_tasks = 1` stragglers + `futex` wakeups cuts the **23-layer MoE body wall time** (stacked with Lever 2's `16.3 µs`/hit GPU GEMV) from **`~6.80 ms/tok` down to `~3.64 – 4.05 ms/tok`** (**`2.75 – 3.15 ms/tok` total MoE-body wall reduction**, representing **`~1.8 – 2.2 ms/tok` of net Lever 3 wall gain** beyond Lever 2's standalone savings).

- **Risks & Mitigations:**
  - *Cross-stream memory hazard if `slot_last_read_eslot_` is missed:* Verify under `compute-sanitizer --tool synccheck` and deterministic dual-run bit-identity check (`gen_ids` and `ExpertCacheStats` must be 100% deterministic across repeated runs because admission and `g/c` partition depend solely on deterministic token routing counts, never wall-clock race conditions!).
  - *Topic drift over 30-min soak:* Avoid permanently freezing >20% of slots; SLRU `80/20` + `0.9375` decay every 128 tokens naturally rotates stale anchors out over ~1,500 tokens without thrashing.

- **Phase 2/3 Numerical Invariants Preserved:**
  - Exact FP32 router + F32 `e_score_correction_bias` top-6 selection, exact ascending expert-ID (`0..5`) BF16 accumulation in `moe_combine_6_bf16`, exact intermediate BF16 `relu2` rounding on both GPU (`iq4_nl.cu`) and CPU (`cpu_iq4_worker.cpp`, verified `cos = 1.00000000`, `rel_l2 <= 1.68e-6`, at most 1 BF16 ULP diff from SIMD tree order), and deterministic cache state transitions.

---

## 2. Ranked Implementation Order & Isolated Measurement Checkpoints

Each slice is committed and measured in a declared clean GPU window (the host's other GPU workloads stopped) **before** stacking the next slice.

| Order | Slice | Why Ranked Here | Isolated Verification & Pass Checkpoint (Before Next Slice) |
|---:|---|---|---|
| **1** | **Step 6a — Lever 1:** 3-Stage `cp.async.cg` Half-Warp `69`-Split FlashDecoding (`kernels/attention.cu`, `src/engine.{h,cpp}`) | Largest single 128k bottleneck (`2.65–2.80 ms/tok`), **100% serial** on `compute_stream_` (zero overlap confounding: every 0.1 ms saved shows up 1:1 in wall `ms/tok`), isolated to one kernel file. | 1. `ptxas -v`: `<= 40` regs/thread, `0` local spills.<br>2. `--test-attention` on `qcore.c3k`: `0` NaN/Inf, `cos >= 0.999999` vs Step 5 decode.<br>3. `128k` `--profile` (holding Step 5 `iq4_nl` & `cpu75/85` fixed): `attn_ms` drops from **`5.58 ms` -> `<= 2.95 ms`** (`>= 320 GB/s` KV BW); `32k` `attn_ms` drops from `1.83 ms` -> `<= 1.10 ms`; `4k` `attn_ms <= 0.73 ms`.<br>4. Graphed `128k_cpu75` drops 1:1 from **`18.42 ms` (`54.29 tok/s`) -> `~15.6–15.8 ms` (`~63.3–64.1 tok/s`, already beating stock `llama.cpp`)**. |
| **2** | **Step 6b — Lever 2:** In-Register `PRMT` `IQ4_NL` 4-Row GEMV + BF16 `s_x_u4` + Fused QKV (`kernels/iq4_nl.cu`, `kernels/kernels.h`, `src/engine.cpp`) | Bit-exact (`0` ULP diff) kernel replacement; **must precede Lever 3** because Lever 3's Deadline-Aware `g/c` partition thresholds depend directly on the upgraded GPU hit (`16.3 µs`) and shared (`34 µs`) timings. | 1. `ptxas -v`: `0` spills across all `iq4_nl` kernels.<br>2. `--test-iq4-gemv` (`20/20`) & `--test-qcore-gemv` (`10/10`): **bit-exact** vs Step 5, `cos = 1.00000000`, resident BW **`>= 325 GB/s`** (target `335–355 GB/s` vs Step 5 `194–231 GB/s`), fused QKV `<= 22 µs` (vs `43.1 µs`).<br>3. Overlap-free check (`128k_gpu_only`, `cpu_share=0.00`) + `128k` `--profile`: `moe_shared_ms` drops **`1.33 ms` -> `<= 0.85 ms`**; `attn_ms` drops another **`~0.18 ms` -> `~2.60–2.75 ms`**; graphed `128k_cpu75` reaches **`~14.5–14.8 ms` (`~67.5–69.0 tok/s`)**. |
| **3** | **Step 6c — Lever 3:** Recency-Seeded SLRU/TinyLFU (`1.5×+2`), Dual Copy Streams, Background Promotion, Deadline-Aware Partition & `kChunk=16` / `400k`-Spin CPU Pool (`src/expert_cache.*`, `src/engine.*`, `src/cpu_iq4_worker.*`) | Highest systems/concurrency surface; harvests the GPU slack unlocked by Step 6b while eliminating `5.1×` cache churn and synchronous PCIe bubbles. | 1. `--test-cpu-iq4 ... 8`: `9/9` `cos = 1.00000000`, `n_tasks=1` `<= 74 µs`, `n_tasks=3` `>= 71 GB/s`.<br>2. `compute-sanitizer --tool synccheck` on seeded `4k` decode: **`0` errors**; back-to-back `128k` runs produce **bit-identical** token IDs and cache stats.<br>3. `128k` counters: `seeded_slots == cache_slots` (`~637–650`), `peak_gpu_total_mib <= 7,550 MiB`, `evictions <= 250` (down from `3,068`), `hit_rate_pct` rises to **`67–75%`**, graphed decode reaches **`12.5–13.1 ms/tok` (`76.3–80.0 tok/s`)**.<br>4. Full Step 5 correctness harness vs `tests/bf16_baseline/`: PASS (`0` NaN, TF match `~95.27%`, PPL delta `<= +0.35%`). |

---

## 3. Bottom-Line Arithmetic Judgment: Is `88.8 tok/s` at `128k` Reachable Under Rule 3 and `f16` KV?

### Verdict: **NO.**

Under **Rule 3 (BF16 Mamba-2 weights)** and **`f16`/BF16 KV cache** inside `<= 7.5 GiB` VRAM on KING (RTX 3070 `370 GB/s` sustained GDDR6 + Ryzen 7 7800X3D `75 GB/s` sustained DDR5), **`88.8 tok/s` (`11.257 ms/tok`) at `128k` is physically closed off by two-bus bandwidth conservation**, falling short by **`~1.2 – 1.8 ms/tok`**.

- **Strict theoretical two-bus ceiling (zero layer variance, optimal integer split $M_l \equiv 1$ in every layer):** **`~84.2 tok/s` (`11.87 ms/tok`)**.
- **Best realistically achievable sustained `128k` throughput after Levers 1–3:** **`76.5 – 80.5 tok/s` (`12.42 – 13.07 ms/tok`, `1.29× – 1.36×` stock `llama.cpp` auto-fit `59.22 tok/s`, `1.21× – 1.27×` tuned `63.18 tok/s`)** — a **`+41% to +48%` speedup** over Step 5's `54.29 tok/s`.
- *(Note on `32k` reference tier: removing `576 MiB` of KV drops non-MoE time by `-1.76 ms/tok` and expands the cache to `~750` slots, placing `32k` at **`89.5 – 93.5 tok/s` (`10.70 – 11.17 ms/tok`, `1.44× – 1.50×` stock `62.19 tok/s`)**—right at the `93.3 tok/s` `32k` Gate 3 boundary.)*

### Exact Proof: Where the Arithmetic Closes the Door at `128k`

#### Step A — Mandatory Sequential Non-MoE-Body Time (`8.72 ms` speed-of-light / `8.97 ms` realistic)
Every token at `128k` (`130,682` average valid KV tokens) must execute the following strictly sequential GPU stages *outside* the 23 MoE expert bodies (`[ev_router_done_ .. moe_combine_6]`):

| Sequential Stage (Outside 23 MoE Bodies) | Exact Bytes / Tok | `370 GB/s` 100%-Bus Floor | Best Realistic (`92–99%` Bus + Graph Launch) | Status |
|---|---:|---:|---:|---|
| **Mamba-2 (`23L`, BF16 weights + FP32 SSM R/W, Rule 3)** | `1,882.8 MB` | `5.00 ms` *(L2-aided `4.94 ms`)* | **`4.95 ms`** | Already measured (`5.002 ms` profiled) |
| **LM Head (`[131072, 2688]` `Q8_0`) + `norm_f` + `argmax` + `embed`** | `374.9 MB` | `1.01 ms` | **`1.04 ms`** | Already measured (`361 GB/s`, `1.039 ms`) |
| **Attention `f16` KV Reads (`6L × 2KV × 2 × 130,682 × 128 × 2B`)** | `802.9 MB` | `2.17 ms` | **`2.38 ms`** | Lever 1 (`~342 GB/s` + `0.03 ms` Stage-2) |
| **Attention `IQ4_NL` Projections (`6L`, fused QKV + `O_res`)** | `79.0 MB` | `0.21 ms` | **`0.25 ms`** | Lever 2 (`~345 GB/s` + `12` launches) |
| **MoE Pre-RMSNorm + FP32 Router + Top-6 (`23L`, graphed)** | `31.7 MB` | `0.26 ms` *(launch-bound)* | **`0.28 ms`** | Measured (`0.49 ms` w/ event syncs) |
| **MoE Fused Combine (`23L`, `moe_combine_6_bf16`)** | `0.9 MB` | `0.07 ms` *(launch-bound)* | **`0.07 ms`** | Measured (`0.15 ms` w/ event syncs) |
| **Subtotal Outside 23 MoE Bodies** | **`3,172.2 MB`** | **`8.72 ms/tok`** | **`8.97 ms/tok`** | **Leaves `2.29 ms/tok` for `88.8 tok/s` (`11.26 ms`)** |

#### Step B — The Simultaneous Two-Bus Inequality Inside the 23 MoE Bodies (`1,032.7 MB/tok` Remaining!)
To reach `88.8 tok/s` (`11.257 ms/tok`), all **23 MoE bodies** must complete in **`<= 2.29 ms/tok` (`99.6 µs/layer`)**. Yet inside those 23 MoE bodies, every token must still read and compute:
- **`23` Shared Experts (`IQ4_NL`):** **`258.2 MB/tok`** on GPU GDDR6 (`0.70 ms` floor; **`0.78 ms`** at `345 GB/s`, `34.0 µs/layer`).
- **`138` Routed Experts (`23 × 6`, `IQ4_NL`):** **`774.5 MB/tok`** (`5.6125 MB` each), partitioned per layer into $6 - M$ GPU VRAM hits (`16.3 µs/hit` at `345 GB/s`) and $M$ misses (`73–75 µs/miss` on 8-core AVX-512 DDR5 at `73–75 GB/s`).

Because Layer $l+1$ depends mathematically on `d_x_out` of MoE Layer $l$ (and MoE Layer $l$'s router depends on Layer $l-1$'s output), **CPU DDR5 bandwidth can ONLY overlap within each MoE layer body—never across Mamba-2, Attention, or LM Head**:

1. **Pure GPU (`100%` Cache Hit Rate, $M = 0$) Cannot Fit on GDDR6 Alone:**
   Even if all `2,944` experts somehow lived in VRAM (`0` misses, `0` CPU wait), reading `258.2 MB` (Shared) + `774.5 MB` (138 Routed) = **`1,032.7 MB/tok` from GDDR6** takes **`2.79 ms/tok` at `370 GB/s`** (`3.15 ms/tok` at `345 GB/s` + launch) -> `8.72 + 2.79 =` **`11.51 ms/tok` (`86.9 tok/s` physical speed-of-light, `82.5 tok/s` realistic)**! Thus *some* misses must run concurrently on CPU DDR5 to relieve GDDR6.
2. **Per-Layer Two-Bus Minimum Over $M \in \{0..6\}$ Misses:**
   With `10 µs/layer` (`0.23 ms/tok`) for `d2h_stream_` router/activation sync + `5.4 KB` output H2D, per-layer wall time $T(M) = 10\,\mu\text{s} + \max\big(T_{\text{CPU}}(M),\, T_{\text{GPU}}(6 - M)\big)$ is:
   - $M = 0$ (`6` GPU hits, `0` CPU): $10 + (34 + 6 \times 16.3) = \mathbf{141.8\,\mu\text{s}}$
   - **$M = 1$ (`5` GPU hits, `1` CPU): $10 + \max(75,\; 34 + 5 \times 16.3) = 10 + 115.5 = \mathbf{125.5\,\mu\text{s}}$ *(Global Minimum!)* **
   - $M = 2$ (`4` GPU hits, `2` CPU): $10 + \max(150,\; 34 + 4 \times 16.3) = \mathbf{160.0\,\mu\text{s}}$
   - $M = 3$ (`3` GPU hits, `3` CPU): $10 + \max(225,\; 34 + 3 \times 16.3) = \mathbf{235.0\,\mu\text{s}}$
   - $M \in \{4, 5, 6\}$ (`1` sync PCIe + `M-1` CPU): **`251 / 310 / 385 µs`**
3. **Why the Door Closes:**
   - **Zero-variance global lower bound:** Even if *every single one* of the 23 MoE layers hit the exact integer optimum $M_l \equiv 1$ (`83.3%` hit rate with zero stochastic variance across layers!), the 23 MoE bodies require $23 \times 125.5\,\mu\text{s} = \mathbf{2.89\text{ ms/tok}}$, giving **`8.97 + 2.89 = 11.86 ms/tok` (`84.3 tok/s`)**—still `0.60 ms/tok` above `11.26 ms/tok` (`88.8 tok/s`)!
   - **Stochastic Binomial + Load-Balanced Router Bound (`645 / 2,944 = 21.9%` of experts in VRAM):** Cascade-3 was trained with `e_score_correction_bias` auxiliary-loss-free load balancing explicitly designed to flatten Zipf skew across all 128 experts. With `21.9%` of experts resident in VRAM at `128k`, seeded SLRU/TinyLFU achieves **`h = 68% – 75%`** (`34.5 – 44.2` misses/tok). Evaluating $\sum_{M=0}^6 \binom{6}{M}(1-h)^M h^{6-M} T(M) \times 23$ yields **`3.64 ms/tok` (at $h=75\%$)** to **`3.95 ms/tok` (at $h=69\%$)**, placing the best achievable `128k` wall time at **`12.49 – 12.92 ms/tok` (`77.4 – 80.1 tok/s`)**.
   - **Structural Amdahl Note (For Attila's Gate 3 Review):** Stock `llama.cpp` (`b1c0806`, `59.22 tok/s = 16.89 ms/tok`) already runs `f16` Tensor-Core FlashAttention, BF16 Mamba, `Q8_0` LM head, pinned host experts, in-graph CUDA MoE cache, and 8-core AVX-512 `0.85` CPU miss sharing. Because `~8.97 ms` (`53%` of stock `llama.cpp`'s `16.89 ms` runtime!) is locked at the physical `370 GB/s` GDDR6 wall in dense BF16 Mamba + `f16` KV + `Q8_0` LM head, Amdahl's Law caps any custom engine that respects Rule 3 and `f16` KV at `~1.29× – 1.36×` at `128k`. Crossing `88.8 tok/s` (`<= 11.26 ms/tok`) on KING would physically require cutting non-MoE GDDR6 traffic—e.g., a separate future Attila-approved `INT8` KV experiment with our `cp.async` kernel (`-401 MB/tok` = `-1.15 ms/tok` KV + `+71` cache slots = `-0.20 ms/tok` MoE -> `~11.15–11.55 ms/tok` = `86.6–89.7 tok/s`), which remains strictly out of scope for Step 6.

---

## 4. Formal Gate 3 Protocol Run-Sheet (Post-Step-6 Execution)

After Steps 6a–6c land and pass their per-lever checkpoints, execute the formal Gate 3 qualification in a **single declared clean GPU window** and write all raw evidence to `bench/phase3_gate3_results.json`, `tests/phase3_gate3_correctness.json`, and `docs/phase3_gate3_report.md`.

### 4.1 Pre-Flight Window & Integrity Verification
1. **Clean GPU Window Check:** Stop the host's other GPU workloads. Query and log `nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks.mem --format=csv` and `--query-compute-apps=pid,process_name,used_memory --format=csv` before *and* after every step (`vram_used < 400 MiB`, `gpu_util == 0%`, only `kwin_wayland` `< 80 MiB` permitted).
2. **Artifact Checksums:**
   - `./build/cascade_pack --verify models/cascade3_iq4nl_qcore.c3k` -> must pass `6,243 / 6,243` SHA-256 checks.
   - Verify all 20 frozen baseline files in `tests/bf16_baseline/manifest.json` match their recorded SHA-256s.
   - Ensure `prompt_256k.bin` (`261,444` tokens) is prepared alongside `prompt_{4k,32k,128k}.bin` from the exact Phase 1 `prompt_256k.txt` corpus via `bench/prepare_bench_prompts.py`.

### 4.2 Correctness Re-Verification vs Frozen `tests/bf16_baseline/` (Carbon's Camouflage Rule)
Compare **directly** against `tests/bf16_baseline/` (never against the CPU oracle `tests/golden_ref/`), with **all Step 6 optimizations enabled** (seeded SLRU/TinyLFU cache, dual-stream background promotion, deadline-aware CPU/GPU partition, CUDA graphs):
1. **Kernel & Worker Unit Suites:**
   - `./build/cascade_engine --test-iq4-gemv models/cascade3_iq4nl_qcore.c3k` -> `20/20` PASS (`cos = 1.00000000`, `0` NaN/Inf).
   - `./build/cascade_engine --test-qcore-gemv models/cascade3_iq4nl_qcore.c3k` -> `10/10` PASS (`cos = 1.00000000`, `0` NaN/Inf).
   - `./build/cascade_engine --test-cpu-iq4 models/cascade3_iq4nl_qcore.c3k 8` -> `9/9` PASS (`cos = 1.00000000`, `rel_l2 <= 2e-6`).
2. **Isolated Layer-Type Invariance vs Phase 2 BF16 Safetensors:**
   - **Mamba-2 (`L00, L02`, `T=210` multichunk, conv & FP32 SSM states — `10/10` tensors):** **`0.00e+00` BIT-EXACT** (Rule 3).
   - **Embeddings, `norm_f`, and MoE FP32 Router (`L01, L06, L51` prefill & decode1 — `6/6` checks):** **`0.00e+00` BIT-EXACT**.
   - **`lm_head` (`Q8_0`), Attention (`IQ4_NL` 6 layers), MoE (`IQ4_NL` shared+routed):** `0` NaN/Inf, cosines matching Step 5 within `±1e-5`.
3. **Full 20-Prompt / `4,165`-Step Teacher-Forced & 18-Prompt (`1,727` Shift-Token) PPL Evaluation:**
   - **Non-finite logits:** **`0 / 545,914,880`** (hard gate).
   - **TF next-token match vs `bf16_argmax_ids`:** **`>= 95.0%`** (non-regression vs Step 5's `3,968 / 4,165 = 95.27%`).
   - **4,165-step TF top-5 logit cosine:** **`mean >= 0.9990`, `p01 >= 0.9940`** (Step 5: `0.999235` / `0.994702`).
   - **Step-0 top-5 / top-64 cosine (20 prompts):** **`mean >= 0.9995` / `>= 0.9985`**.
   - **Corpus PPL vs frozen BF16 (`35.070062`):** **`|ΔPPL| <= 1.0%`** (Step 5: `+0.2736%`, `35.166029`), zero stop-and-escalate signatures.

### 4.3 Multi-Tier Throughput & Counter Matrix (`4k / 32k / 128k / 256k`)
Run on the exact Phase 1 prompt corpus (`--gen 256`, `255` timed greedy decode steps ignoring EOS, `--chunk 1024`, monitored at 250 ms intervals for `nvidia-smi` total/process VRAM and `/proc/<pid>/status` `VmRSS`/`VmHWM`):

| Tier | `--ctx` | Prompt Tokens | Required Configs | Repetitions | Phase 1 Stock `f16` KV | `1.5×` Gate 3 Bar | Expected Step 6 VRAM Cache Slots |
|---|---:|---:|---|---:|---:|---:|---:|
| **`4k`** | `4,096` | `3,835` | `gpu_only`, `optimal`, `optimal_profile` | `1×` (`3×` `optimal`) | `68.58 tok/s` | `102.9 tok/s` | `~775–789` |
| **`32k` (Ref)** | `32,768` | `32,251` | `gpu_only`, `optimal`, `optimal_profile` | `1×` (`3×` `optimal`) | `62.19 tok/s` | **`93.3 tok/s`** | `~745–758` |
| **`128k` (Headline)** | `131,072` | `130,554` | `gpu_only`, `optimal`, `optimal_profile` | `1×` (**`3×` `optimal`**) | **`59.22 / 63.18 tok/s`** | **`88.8 / 94.8 tok/s`** | `~637–650` |
| **`256k` (Supported)** | `262,144` | `261,444` | `optimal`, `optimal_profile` *(use `--chunk 512` if needed for `<= 7.5 GiB`)* | `1×` | `52.18 tok/s` | `78.3 tok/s` | `~485–498` |

Report a four-way comparison table (Phase 1 Stock `llama.cpp` vs Step 4 BF16-Core vs Step 5 QCore vs Step 6 Final) with median + min/max `tok/s`, `ms/tok`, prefill `tok/s`, cache slots, hit rate, evictions, background promotions, PCIe `MB/tok`, peak total/process VRAM, and peak RAM.

### 4.4 30-Minute Continuous Soak Protocol & VRAM/RAM Stability Criteria
- **Single-Process Persistence Rule:** The soak **must** execute inside **one continuous, long-lived `CascadeEngine` OS process** initialized at `--ctx 131072` (`128k` headline tier, maximum steady-state VRAM footprint) for **`>= 1,800.0` wall-clock seconds** (`~100,000–135,000` generated tokens). Multi-process wrapper loops that restart `cascade_engine` are invalid because they mask leaks and fragmentation.
- **Soak Mode (`--soak <c3k> <prompt_manifest_json> --ctx 131072 --duration-sec 1800 --out <soak.json>`):**
  - Cycles continuously through a deterministic schedule of mixed episodes: (a) `124k` prefill + `4,096` greedy decode steps (`past_len` reaching `128,000+`), (b) `reset_state(/*clear_expert_cache=*/false)` keeping the live SLRU cache across domain shifts, followed by `8k–32k` code/reasoning prompts + `2,048`-token decode bursts, repeating until `elapsed >= 1,800 s`.
  - Background monitor samples every **`5.0 s`** (`>= 360` time-series points): rolling 30s decode `tok/s`, GPU total & process VRAM (`MiB`), GPU temp (`°C`), SM/mem clocks (`MHz`), power (`W`), `/proc/self/status` `VmRSS` / `VmHWM` / `VmData` (`MiB`), cumulative cache hit rate, eviction count, background promotions, and non-finite logit checks on every step.
- **Hard VRAM, RAM & Throughput Pass Criteria:**
  1. **Zero Faults:** `0` crashes, `0` CUDA runtime errors, `0 / ~10^10` non-finite (`NaN`/`Inf`) logits.
  2. **VRAM Ceiling (`<= 7.5 GiB`):** Peak total GPU VRAM (`nvidia-smi memory.used`) **`<= 7,680 MiB` (`7.50 GiB`)** across **all** 360+ samples (`0` spikes above `7,680 MiB`), and post-warmup VRAM growth `(VRAM_t30m - VRAM_t2m) == 0 MiB`.
  3. **No RAM Growth:** Post-warmup host memory plateau `(VmRSS_t30m - VmRSS_t2m) <= +16.0 MiB` and OLS linear slope over `t ∈ [2 min, 30 min]` **`<= +0.5 MiB/min`** (confirming zero per-token host allocations or pinned-memory leaks).
  4. **Sustained Speed:** Final 5-minute (`t ∈ [25m, 30m]`) median decode `tok/s` at equivalent KV depth stays **`>= 97.0%`** of first 5-minute steady-state (`t ∈ [1m, 6m]`) decode `tok/s` (no thermal collapse or SLRU lockup).

### 4.5 Long-Horizon Mamba-2 FP32 SSM Drift & `f16` KV Cache Integrity Checks
1. **Mamba-2 FP32 SSM Drift Suite (`--test-ssm-drift`):**
   - **Check M1 — Prefill-vs-Graphed-Decode State Equivalence (`4,096` tokens):** On a `4,096`-token corpus slice, compare all `23` FP32 `d_ssm_state[0..22]` (`[64, 64, 128]` = `12.06M` floats) and `d_conv_state[0..22]` produced by (a) `4 × 1,024` chunked prefill vs (b) `3,072` prefill + `1,024` teacher-forced `T = 1` CUDA-graphed decode steps. **Pass bar:** `0` NaN/Inf, `cos >= 0.999999`, `rel_l2 <= 1e-5` across all 23 layers (proves `T = 1` graphed recurrence never drifts from chunked scan).
   - **Check M2 — Long-Horizon `32k -> 128k -> 256k` Norm & Spectral Boundedness:** Snapshot per-layer FP32 `ssm_state` (`||S||_2`, `max_abs`, `mean_abs`, `non_finite`) at `16k, 32k, 64k, 128k` prefill + every `512` decode steps across a `4,096`-token decode continuation at `128k` (and `1,024` decode steps at `256k`). **Pass bar:** `0` NaN/Inf, `max_abs < 1.0e4` in all 23 layers, steady-state `||S_{128k+4096}||_2 / ||S_{128k}||_2 ∈ [0.50, 2.00]` with zero exponential growth trend.
2. **KV Cache Integrity & Long-Range Retrieval Suite (`--test-kv-integrity`):**
   - **Check K1 — Canary & Bit-Exact Slot Readback at `128k` & `256k`:** Pre-fill unused tail KV slots `[past_len .. max_seq_len - 1]` with bit pattern `0x7BFF` (finite BF16 sentinel) before running `512` graphed decode steps via `*d_past_len`. Verify after decode: (a) `0` NaN/Inf in `[0 .. past_len + 511]`, (b) all canary slots `[past_len + 512 .. max_seq_len - 1]` across all `6` layers × `2` KV heads are `100%` unmodified (zero out-of-bounds write), and (c) K/V vectors read back at boundary indices `{0, 1023, 32767, 130553, 130554, 131065}` match recomputed single-token `K_t, V_t` projections **bit-exactly (`0.00e+00`)**.
   - **Check K2 — Multi-Split `32k / 128k / 256k` Passkey Needle Retrieval:** Run greedy needle retrieval with a unique 6-character alphanumeric passkey planted at context depths `{10%, 50%, 90%, 99%}` at `32k` and `128k` (and `{25%, 75%}` at `256k`), explicitly straddling `69`-split `j_start / j_end` boundaries and `> 64M`-element `int64_t` KV pointer offsets. **Pass bar:** **`10 / 10` exact greedy passkey matches** (`0` split-boundary blind spots).

### 4.6 Gate 3 Go / No-Go Reporting Discipline (`AGENTS.md` Rule 6)
- Record all results unmodified. If Step 6 reaches the predicted `~76.5 – 80.5 tok/s` (`1.29× – 1.36×` stock auto-fit) at `128k` while passing `32k` (`~90–93.5 tok/s`), soak, drift, KV integrity, VRAM (`<= 7.5 GiB`), and `bf16_baseline` correctness: **report Gate 3 strictly as scored (`< 1.50×` at the `128k` headline tier under Rule 3 + `f16` KV — line stopped per Rule 6)**, and escalate the verified evidence packet to Mabel and Attila for the owner's Gate 3 decision.
