# Tinker Slice C (Expanded) — Prefill Program Validation Report

**Date:** 2026-12-21  
**Branch:** `tinker-sandbox` (building on Slice A `f2bb0f7`; audit `e80cbe9`, plan `1cd8c3a`, implementation commits `39933bf`, `c291ccf`, `0431493`, `7114bfa`, `36a3ac5`)  
**Container:** `models/cascade3_iq4nl_qcore_mambaq8.c3k` (`iq4nl_q8lm_mambaq8_dtbf16`, `f16` KV default — shipped `.c3k` files untouched)  
**Hardware:** KING — NVIDIA GeForce RTX 3070 (`sm_86`, 8 GiB GDDR6, 46 SMs), AMD Ryzen 7 7800X3D, 61 GiB DDR5, PCIe Gen 4 x16 (`DMA-FQ` IOMMU), NVMe, CUDA 13.5 (`/opt/cuda`).  
**GPU Window:** Clean (`367 MiB / 8,192 MiB` idle, `0%` GPU util, `kwin_wayland` `101 MiB`, `cascade-serve` down, `mabel-voice` `0 MiB`).

Every numerical claim below is explicitly labeled `[measured]`, `[derived]`, or `[estimated]`. All correctness checks compare directly against frozen `tests/bf16_baseline/` (Camouflage Rule).

---

## 1. Executive Summary — Headline Results vs Slice A Baseline

Expanded Slice C attacked all four measured prefill pillars identified in [docs/tinker_sliceC_audit.md](tinker_sliceC_audit.md) while keeping `f16` KV decode (`gqa_flash_decode_bf16`), FP32 SSM/conv states, BF16 `dt[64]` rows, and decode CUDA Graphs intact:

| Tier (`ctx`) | Prompt Tok | Slice A Prefill (`[measured]`) | Slice C Prefill (`[measured]`) | Prefill Speedup (`[derived]`) | Slice A Decode (`[measured]`) | Slice C Decode (`bg=1`, `[measured]`) | Decode Delta (`[derived]`) | Peak VRAM (`[measured]`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`4k`** (`4096`) | `3,835` | `697.6 tok/s` (`5.50 s`) | **`2,813.2 tok/s`** (`1.36 s`) | **`4.03×`** | `102.94 tok/s` | **`103.86 tok/s`** `[103.77..103.88]` | **`+0.92 tok/s`** (`+0.9%`) | `7,529 MiB` |
| **`32k`** (`32768`) | `32,251` | `525.1 tok/s` (`61.42 s`) | **`3,816.6 tok/s`** (`8.45 s`) | **`7.27×`** | `92.57 tok/s` | `91.95 tok/s` `[91.88..91.96]` | `-0.62 tok/s` (`-0.7%`) | `7,531 MiB` |
| **`128k`** (`131072`) | `130,554` | `274.0 tok/s` (`476.5 s`) | **`2,459.2 tok/s`** (`53.09 s`) | **`8.97×`** | `88.80 tok/s` | **`89.27 tok/s`** `[89.14..89.30]` | **`+0.47 tok/s`** (`+0.5%`) | `7,529 MiB` |
| **`256k`** (`262144`) | `261,627` | `148.1 tok/s` (`1,767.2 s`) | **`1,604.3 tok/s`** (`163.08 s`) | **`10.84×`** | `69.10 tok/s` | **`69.29 tok/s`** | **`+0.19 tok/s`** (`+0.3%`) | `7,529 MiB` |

- **All Frozen Gates PASSED:**
  - **§4.2 Correctness vs `tests/bf16_baseline/`:** `0 / 545,914,880` non-finite logits, TF **`3,976 / 4,165` (`95.46%` >= 95.0%)**, TF top-5 cos **`0.999234`** (`p01 = 0.994742`), step-0 cos **`0.999550 / 0.998636`**, corpus PPL **`35.3063` (`+0.6737%` vs BF16 `35.0701` — `0.10%` closer to BF16 than Slice A's `+0.7731%`!)**.
  - **Mamba-2 TC Scan HARD GATE (`--test-mamba-scan-gate`):** **`23/23` real captured layers PASS** (`3,349` tokens with nonzero carry) at **`cos = 1.000000000`** (`y rel = 2.95e-7..7.86e-6`, `carry rel = 1.46e-7..2.73e-6`, `2.87×` avg speedup).
  - **M1 + M2a (`128k+4096`) SSM Drift:** `0` non-finite, M1 `iso_min_cos = 0.999997`, `e2e_min_cos = 0.998621`, M2a `global_max_abs = 5,805.44` (identical to Slice A), `128k` ratios `[0.7795, 1.2735]` (inside `[0.50, 2.00]`).
  - **K1 KV Canary/Readback (`128k` & `256k`):** `0/0/0/0` bit-exact (`PASS`).
  - **K2 Passkey Retrieval:** **`10/10` exact token sequence match** (`32k` 4/4 in `8.53 s` vs `59.15–59.42 s`, `128k` 4/4 in `51.42–51.45 s` vs `449.34–450.46 s`, `256k` 2/2 in `156.89–156.98 s` vs `1,667.56–1,680.58 s`; full KV-integrity wall `7,653.1 s -> 786.7 s` = `9.73×`).
  - **Decode Floor Defended:** `128k` decode `89.27 tok/s` beats Slice A's `88.80 tok/s` floor (`+0.47 tok/s`); `4k` (`103.86` vs `102.94`) and `256k` (`69.29` vs `69.10`) also improve; peak VRAM `7,529–7,531 MiB <= 7,680 MiB` (at or below Slice A's `7,529–7,539 MiB`).

---

## 2. Implementation Summary (Phased Commits on `tinker-sandbox`)

| Commit | Scope | Key Engineering Detail |
|---|---|---|
| `e80cbe9` | Step 1 Audit | Read-only CUPTI profiler (`bench/tinker/cupti_prof.cpp`), `128k` profile (`dropped=0`), upstream mining (`docs/tinker_sliceC_audit.md`). |
| `1cd8c3a` | Step 2 Plan | Minimal implementation plan (`docs/tinker_sliceC_plan.md`) committed before any engine code. |
| `39933bf` | **C1** BF16 TC GEMM + `__ldcs` + Routing | Switched cuBLAS to `CUBLAS_COMPUTE_32F` (strict FP32 accumulation on `sm_86` BF16 TCs; drops scalar `magma_sgemmEx`), added `dequant_iq4_nl_to_bf16` (`__ldcs` streaming loads) & vectorized `dequant_q8_0_to_bf16`, eliminated `732k` pageable H2D stalls with flat pinned routing arrays, launched `route()` + pinned D2H doorbell on `d2h_stream_` BEFORE shared expert. |
| `c291ccf` | **C2** `sm_86` TC FA2 Prefill | New prefill-only `gqa_flash_prefill_tc_bf16_kernel` (`8` warps = `8 tok × 16 Q heads`, `Bc = 32` double-buffered `cp.async.cg`, `mma.m16n8k16`, `REG:128, STACK:32, LOCAL:0`, `34.1 TFLOPS`, `11.8×` speedup). `gqa_flash_decode_bf16` decode kernel untouched. |
| `0431493` | **C3** VMM Borrow + Spans + Layer-Ahead | Fixed-VA `VmmPool` (`cuMemAddressReserve/Create/Map`) backing `ExpertCache`, single-charge borrow gate (`d85e63059`), graceful step-down to widest fitting span up to `32,768` tok, streams-without-words fallback (`88dbb98c6`) — all upstream `schlambos/ninfer-nemochonk-3090` / `iamwavecut/ninfer-all` patterns, two `685.1 MiB` full-layer banks prefetched in `16×8` batches via CUDA 13.5 `cudaMemcpyBatchAsync` surviving short tail spans (`#1146`/`34f5fc3bd`). |
| `7114bfa` | **C4** TC Mamba-2 Prefill Scan | `mamba2_ssm_scan_tc_f32_d128_kernel` (`Q = 32`, `sm_86` `mma.m16n8k16` BF16 `CB` + `2x-TF32` `mma.m16n8k8` `Y_off`/`Y_diag`/`dH`, FP64 log-decay prefix sum, zero-initialized `dh[4]` + IEEE-754 `RN` `fmaf` carry update avoiding Ampere `mma` `RZ` truncation on persistent `h_reg`). Passed `23/23` real-layer HARD GATE before shipping. |
| `36a3ac5` | **C5** Huge Pages + Promo A/B | `mmap` + `MADV_HUGEPAGE` (on `DMA`/`DMA-FQ` IOMMU) + OpenMP parallel `pread()` + `cudaHostRegister` (`iamwavecut/ninfer-all` `#1058` via `schlambos/ninfer-nemochonk-3090`); clean A/B (`bg=0` vs `bg=1` = `5.35 MiB`/step, `#1088`), keeping winning `bg=1` default. |

### Notable Technical Catch During Implementation (Ampere `mma` `RZ` Carry Truncation)
During the C4 hard-gate validation on all `23` real Mamba-2 layers, initial chunkwise TC scans showed a systematic `-1.0e-4` carry-norm shrinkage specifically on slow-decay pre-attention layers (`L11, L18, L25, L32`, `ratio = 0.99990`), even after widening `s_cs` to FP64 and contractions to 2-term TF32. Comparing against an exact FP64 CPU recurrence isolated the exact hardware cause: Ampere `mma.sync.aligned` truncates (`RZ`) its FP32 `C` accumulator, so accumulating `dH` directly into persistent `h_reg` across `105` chunks caused `~7e-7/chunk` round-toward-zero shrinkage. Accumulating `dH` into a zero-initialized local `dh[4]` and updating persistent state via IEEE-754 round-to-nearest-even `fmaf(h_reg, chunk_decay, dh)` dropped error **`30–69×`** across all `23/23` layers (`y rel <= 7.86e-6`, `carry rel <= 2.73e-6`, `cos = 1.000000000`).

---

## 3. Before vs After `128k` CUPTI Prefill Breakdown (`130,554` tok, `dropped = 0`)

Both runs measured with `bench/tinker/cupti_prof.cpp` (`LD_PRELOAD=/tmp/libcupti_prof.so`, `--ctx 131072 --gen 1 --chunk 1024 --no-seed-cache`, `dropped_records = 0`):

| Category / Metric | Slice A Before (`sliceC_audit_128k_cupti.json`, `[measured]`) | Slice C After (`sliceC_after_128k_cupti.json`, `[measured]`) | Change (`[derived]`) |
|---|---:|---:|---:|
| **Prefill Wall Time (`130,554` tok)** | **`475.38 s`** (`274.6 tok/s`) | **`53.24 s`** (`2,452.4 tok/s`) | **`8.93×` faster** (`-422.14 s`) |
| **GPU Active Kernel Sum / Utilization** | `462.376 s` (`97.26%`) | **`52.979 s` (`99.51%`)** | Gaps `13.004 s -> 0.261 s` (`49.8×` less idle) |
| **GQA Prefill Attention** | `301.487 s` (`63.4%`) | **`25.152 s`** (`47.2%`, `33.3 TFLOPS` `[derived]`) | **`11.99×` faster** (`-276.34 s`) |
| **MoE + Core GEMMs (TC BF16 + FP32 Router)** | `100.628 s` (`75.77` SGEMM + `24.86` PEDANTIC) | **`20.851 s`** (`20.56` BF16 TC + `0.29` router) | **`4.83×` faster** (`-79.78 s`) |
| **Weight Dequant (`IQ4` + `Q8`)** | `44.329 s` (`736,112` calls) | **`0.816 s`** (`23,988` calls: `23,804` IQ4 + `184` Q8) | **`54.3×` faster** (`-43.51 s`) |
| **Mamba-2 SSM Scan** | `5.564 s` (`seq`) | **`1.924 s`** (`tc`, `23/23` `cos=1.0`) | **`2.89×` faster** (`-3.64 s`) |
| **BF16 <-> FP32 Casts** | `5.072 s` (`1,457,504` calls) | **`0.119 s`** (router only) | **`42.6×` faster** (`-4.95 s`) |
| **MoE Gather / Scatter / ReLU2 / `M=1` GEMV** | `3.181 s` | **`1.995 s`** | **`1.59×` faster** |
| **Mamba-2 Conv1d + GatedRMSNorm + Other** | `2.115 s` | `2.123 s` | Unchanged (exact FP32/BF16 boundaries) |
| **PCIe Expert H2D (`h2d_stream_`, overlapped)** | **`2,054.41 GB`** (`77.50 s`, `366,039` calls, `26.51 GB/s`) | **`66.09 GB`** (`2.468 s`, `1,472` batched calls, **`26.78 GB/s`**) | **`31.08×` fewer bytes** (100% hidden!) |
| **Host Routing Small H2D** | `732,078` pageable (`1.475 s` GPU / `425.5 s` CPU stall) | **`184` pinned** (`0.006 s` GPU / `0` stalls) | **`246×` faster** |
| **Total Kernel Launches (`cudaLaunchKernel` + `ExC`)** | `4,073,551` + `194,963` (`4,268,514`) | **`115,207`** + `3,711` (**`118,918`**) | **`35.9×` fewer launches** |
| **Host Expert Pinning API** | `cudaMallocHost` `3.647 s` | **`cudaHostRegister` `0.211 s`** (`load_s = 1.32 s` warm) | **`17.3×` faster pin** |

At `1,586.1 TFLOPs` `[derived]` total `128k` compute (`748.3` GEMM + `837.8` Attention), `53.24 s` corresponds to **`29.8 TFLOPS` `[derived]` sustained end-to-end** on RTX 3070 (`sm_86`, ~`40.6–44.5 TFLOPS` GA104 BF16→FP32 Tensor Core boost peak) at `99.51%` GPU kernel occupancy.

---

## 4. Promotion Policy A/B (`bench/tinker/sliceC_promo_ab.json`, `[measured]`)

Single authorized clean-window interleaved A/B (`2` reps/arm, `--gen 256`, `f16` KV, `cpu_share=1.0`, `t=8`):
- **Arm A (`bg=0`):** `--max-bg-promos 0` (Slice A default).
- **Arm B (`bg=1`):** `--max-bg-promos 1` (at most `1` expert = `5.35 MiB`/step in the `1.3 ms` end-of-token LM-Head/L0-Mamba idle window; closest Cascade-3 equivalent to upstream `iamwavecut/ninfer-all` `#1088`'s `4 MiB`/step cap (studied via `schlambos/ninfer-nemochonk-3090`)).

| Tier | `bg=0` Decode (`[measured]`) | `bg=0` Hit Rate | `bg=1` Decode (`[measured]`) | `bg=1` Hit Rate | `bg=1` PCIe/tok | Winner |
|---|---:|---:|---:|---:|---:|---|
| **`4k`** | `102.32 tok/s` (`102.26 / 102.38`) | `66.00%` | **`104.21 tok/s`** (`104.17 / 104.25`) | `69.15%` (`+3.15%`) | `42.14 MB/t` (`-1.22`) | **`bg=1` (`+1.89 tok/s`)** |
| **`32k`** | **`92.46 tok/s`** (`92.45 / 92.48`) | `59.01%` | `92.09 tok/s` (`92.05 / 92.13`) | `59.56%` (`+0.55%`) | `65.32 MB/t` (`+4.69`) | `bg=0` (`+0.37 tok/s`) |
| **`128k`** | `87.83 tok/s` (`87.81 / 87.86`) | `69.50%` | **`89.37 tok/s`** (`89.41 / 89.33`) | `73.48%` (`+3.98%`) | `33.62 MB/t` (`-1.30`) | **`bg=1` (`+1.54 tok/s`)** |

**Decision:** Kept **`bg=1`** (`max_bg_promos_per_tok = 1`) as the new default — it wins decisively at `4k` (`+1.89 tok/s`) and `128k` (`+1.54 tok/s`, raising hit rate `+3.98%` and lowering PCIe/tok), beating Slice A's `88.80 tok/s` `128k` floor (`89.27 tok/s` in the 3-rep formal pass).

---

## 5. Step 3 Clean Validation Pass — Complete Gate Summary (`[measured]`)

### 5.1 Unit & Hard-Gate Checks (`bench/tinker/sliceC_unit.json`)

| Check | Exact Result | Verdict |
|---|---|---|
| `--test-iq4-gemv` | `20/20 PASS` (`up 7.88 us / 357.4 GB/s`, `down 7.34 us / 383.7 GB/s`) | **PASS** |
| `--test-qcore-gemv` | `13/13 PASS` (`L00_mamba_in 84.13 us / 351.7 GB/s, dt_ex=64/64`, `L00_mamba_out 36.46 us`) | **PASS** |
| `--test-fa2-prefill` | `8/8 PASS` (`cos >= 0.999996`, `T=1024@64k: 383.17 -> 32.47 ms = 11.80×, 34.1 TFLOPS`) | **PASS** |
| `--test-mamba-scan-gate` | **`23/23` real layers PASS** (`T=3,349`, `cos=1.000000000`, `y rel <= 7.86e-6`, `carry rel <= 2.73e-6`, `2.87×`) | **PASS** |
| `--test-span-eq` | `VMM backed=1`, `2048+452` tail vs `1-chunk`: `SSM L0 max=0.00000`, `argmax` & `decode1` exact match | **PASS** |

### 5.2 Gate 3 §4.2 Full Correctness vs `tests/bf16_baseline/` (`bench/tinker/sliceC_correctness.json`)

| Metric | Gate 3 Bar | Slice A Shipped (`[measured]`) | Slice C Final (`[measured]`) | Verdict |
|---|---|---:|---:|---|
| Non-finite logits (`545.9M` checked) | `== 0` | `0` | **`0`** | **PASS** |
| Teacher-forced greedy match (`4,165` steps) | `>= 95.00%` | `3,980 / 4,165` (`95.56%`) | **`3,976 / 4,165` (`95.46%`)** | **PASS** |
| TF Top-5 logit cosine (mean / p01) | `>= 0.9990 / >= 0.9940` | `0.999221 / 0.994539` | **`0.999234 / 0.994742`** | **PASS** |
| Step-0 Top-5 / Top-64 cosine | `>= 0.9995 / >= 0.9985` | `0.999534 / 0.998607` | **`0.999550 / 0.998636`** | **PASS** |
| Corpus PPL (`18` prompts vs BF16 `35.0701`) | `|ΔPPL| <= 1.00%` | `35.3412` (`+0.7731%`) | **`35.3063` (`+0.6737%`)** | **PASS** |

### 5.3 SSM Drift Spot-Check — M1 (`4k`) + M2a (`128k+4096`) (`bench/tinker/sliceC_ssm_drift.json`)

| Check | Gate Bar | Slice A (`[measured]`) | Slice C (`[measured]`) | Verdict |
|---|---|---:|---:|---|
| M1 isolated `23`-layer min cosine | `0` NaN, tight | `0.99999801` | **`0.99999700`** (`0` NaN) | **PASS** |
| M1 end-to-end 52-layer min cosine | `0` NaN | `0.997893` | **`0.998621`** (`0` NaN) | **PASS** |
| M2a `128k+4096` non-finite / `global_max_abs` | `0` / `< 10,000` | `0` / `5,805.44` | **`0` / `5,805.44`** | **PASS** |
| M2a `128k+4096` per-layer norm ratio `[min, max]` | `[0.50, 2.00]` | `[0.8331, 1.2584]` | **`[0.7795, 1.2735]`** | **PASS** |

### 5.4 KV Integrity — K1 Canary/Readback & K2 Passkeys (`bench/tinker/sliceC_kv_integrity.json`)

- **K1 (`128k` & `256k`):** `valid_non_finite = 0`, `canary_corrupted = 0`, `boundary_mismatches = 0`, `recompute_mismatches = 0` on BOTH `128k` and `256k` (`PASS`).
- **K2 Passkey Retrieval (`10/10` EXACT TOKEN SEQUENCE MATCH, `PASS`):**

| Case | Tier | Tokens | Depth | Passkey | Exact Match | Slice A Prefill (`s`) | Slice C Prefill (`s`) | Speedup (`[derived]`) |
|---|---|---:|---:|---|---|---:|---:|---:|
| `k2_32k_10`..`99` (4 cases) | `32k` | `31,947–31,970` | `10.1–98.7%` | 4/4 exact | **4/4** | `59.15–59.42 s` | **`8.53 s`** | **`6.95×`** |
| `k2_128k_10`..`99` (4 cases) | `128k` | `127,930–127,980` | `10.1–98.6%` | 4/4 exact | **4/4** | `449.34–450.46 s` | **`51.42–51.45 s`** | **`8.75×`** |
| `k2_256k_25`..`75` (2 cases) | `256k` | `255,968–255,994` | `24.6–75.4%` | 2/2 exact | **2/2** | `1,667.56–1,680.58 s` | **`156.89–156.98 s`** | **`10.67×`** |

### 5.5 Clean-Window Benchmark Matrix Details (`bench/tinker/sliceC_bench.json`)

Exact command family (`--gen 256`, default `bg=1`, `cpu_share=1.0`, `t=8`, `graphs=1`, `pin_emb=1`, `seed=1`):
```bash
./build_tinker/cascade_engine --bench models/cascade3_iq4nl_qcore_mambaq8.c3k \
  $SLUICE_BENCH_PROMPTS_DIR/prompt_<tier>.bin --ctx <ctx> --gen 256 --chunk <chunk>
```

| Tier | Prefill Med (`tok/s` / `s`) | Decode Med `[min..max]` (`tok/s`) | GPU-Only Decode | Slots | Hit Rate | PCIe/tok | Profile `mamba / attn / lm` (`ms`) | Peak VRAM / RSS |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`4k`** (`chunk=1024`, 3 reps) | **`2,813.2`** / `1.36 s` | **`103.86`** `[103.77..103.88]` | `68.03 tok/s` | `930` | `69.15%` | `42.14 MB/t` | `3.311 / 0.441 / 1.006` | `7,529 MiB` / `17.45 GiB` |
| **`32k`** (`chunk=1024`, 3 reps) | **`3,816.6`** / `8.45 s` | **`91.95`** `[91.88..91.96]` | `60.88 tok/s` | `899` | `59.56%` | `65.32 MB/t` | `3.308 / 0.868 / 1.006` | `7,531 MiB` / `17.45 GiB` |
| **`128k`** (`chunk=1024`, 3 reps) | **`2,459.2`** / `53.09 s` | **`89.27`** `[89.14..89.30]` | `63.91 tok/s` | `791` | `73.48%` | `33.62 MB/t` | `3.315 / 2.322 / 1.007` | `7,529 MiB` / `17.45 GiB` |
| **`256k`** (`chunk=512`, 1 rep) | **`1,604.3`** / `163.08 s` | **`69.29`** | — | `660` | `57.69%` | `69.14 MB/t` | `3.323 / 4.262 / 1.010` | `7,529 MiB` / `17.45 GiB` |

---

## 6. Invariants & Fences Verified

- `f16` KV decode kernel (`gqa_flash_decode_bf16`) and KV layout `[kv_h, max_seq_len, 128]`: **untouched** (`attn` decode profile `0.441 / 0.868 / 2.322 / 4.262 ms` at `4k/32k/128k/256k` vs Slice A `0.442 / 0.873 / 2.272 / 4.260 ms`).
- FP32 SSM/conv states & BF16 `dt[64]` slice: **untouched** (`dt_ex = 64/64`, `M2a global_max_abs = 5,805.44`).
- Shipped `.c3k` containers, `phase3-king-engine`, `build/cascade_engine`, and the read-only sibling `cascade-mabel-3070` checkout: **untouched**.
- Local commits only on `tinker-sandbox`; no pushes, no downloads, no spend.
