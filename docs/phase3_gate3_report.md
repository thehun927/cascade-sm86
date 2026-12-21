# Phase 3 Formal Gate 3 Qualification Report (`cascade-sm86`)

**Generated:** 2026-12-20T06:34:14.819808+00:00
**Branch:** `phase3-king-engine`
**Hardware (KING):** RTX 3070 (`sm_86`, 8 GiB VRAM, `~370 GB/s` sustained GDDR6), Ryzen 7 7800X3D (8c/16t AVX-512, 96 MiB L3, `~61.3 GB/s` cold single-CCD FCLK/DDR5), 61 GiB RAM, PCIe Gen 4 x16, NVMe
**Container:** `models/cascade3_iq4nl_qcore.c3k` (`shared_experts=IQ4_NL_SOA32`, `attention=IQ4_NL_SOA32` un-permuted Q/K, `lm_head=Q8_0_SOA32`, `Mamba-2=BF16` Rule 3, `KV=BF16/f16`, `routed_experts=IQ4_NL_SOA32`; BF16-core v1 intact alongside)
**Final Engine Configuration (`bg=0`, Attila-approved `2026-12-19`):** FlashDecoding 69-split 3-stage `cp.async.cg` + Tensor-Core `mma.m16n8k16` (`kernels/attention.cu`), zero-`I2F` in-register `PRMT` `IQ4_NL` GEMV + fused QKV (`kernels/iq4_nl.cu`), Continuous Exponential LRFU (`gamma=0.96/tok`, zero-lockout `0.0f` sync margin), Tail-2048 normalized prefill seeding, `M<=2->g=0 / M>=3->g=1` miss split, prefill-only FP32 scratch tail aliasing, dual copy streams, CUDA graphs, `max_bg_promos_per_tok=0` default (async promotion machinery retained behind `--max-bg-promos N`).
**GPU Window:** the host's other GPU workloads stopped throughout (`0%` idle GPU util, `kwin_wayland` `69 MiB` only; desktop baseline VRAM was `433 MiB` during the formal Gate 3 matrix/soak vs `344 MiB` during the earlier Step 6c sweep, reported transparently below).

---

## 1. Strict Gate 3 Verdict (`docs/TEST_PLAN.md` & `AGENTS.md` Rule 6)

> **GATE 3 SCORECARD: NOT MET AT THE HEADLINE `128k` THROUGHPUT BAR (`68.70 tok/s` formal matrix / `71.44 tok/s` `344 MiB` window vs `88.8 tok/s` `1.5x` stock / `94.8 tok/s` tuned bar).**
> **ALL engineering qualification gates PASSED:** `0` non-finite logits across `6.99+ billion` checked logits (`545.9M` TF + `6.44B` soak), Mamba-2 Rule 3 `10/10` bit-exact (`0.00e+00`), `95.32%` TF match & `+0.2736%` corpus PPL vs frozen `tests/bf16_baseline/`, `31.6`-min single-process `128k` soak PASS (`7,554 MiB <= 7,680 MiB`, `+0 MiB` VRAM growth, `+12.67 MiB` / `+0.379 MiB/min` RSS, `99.71%` speed retention), Mamba-2 FP32 SSM drift M1/M2 bounded (`0` NaN, `min_cos=0.9999999992` isolated 23L), and `f16` KV integrity K1 (`0.00e+00` bit-exact canary/readback at `128k`/`256k`) + K2 (**`10/10`** exact 6-char passkey retrieval across `32k/128k/256k`).
>
> Per `AGENTS.md` Rule 6, the gate is scored strictly as written without re-scoping or softening and escalated to Mabel and Attila for the owner's Gate 3 ruling.

| Gate 3 Protocol Criterion | Target Bar | Measured Result | Verdict |
|---|---|---|---|
| **Headline `128k` Decode Throughput** (`docs/TEST_PLAN.md`) | `>= 88.8 tok/s` (`1.50x` stock `59.22`) / `>= 94.8` (`1.50x` tuned `63.18`) | **`68.70 tok/s`** (`1.16x` / `1.09x`, `635` slots @ `433 MiB` desk) / **`71.44 tok/s`** (`1.21x` / `1.13x`, `652` slots @ `344 MiB` desk) | **NOT MET** |
| **Reference `32k` Decode Throughput** (`docs/TEST_PLAN.md`) | `>= 93.3 tok/s` (`1.50x` stock `62.19`) | **`83.23 tok/s`** (`1.34x`, `743` slots) | **NOT MET** |
| **§4.1 Pre-Flight Checksums** | `6,243/6,243` `.c3k` + `20/20` `bf16_baseline` SHA-256 | `6,243/6,243` PASS (`5.94s`) + `20/20` PASS | **PASS** |
| **§4.2 Correctness vs Frozen `tests/bf16_baseline/`** | `0` NaN, Rule 3 bit-exact, TF `>= 95.0%`, cos `>= 0.9990`, `|dPPL| <= 1.0%` | `0 / 545.9M` NaN, Mamba `10/10` bit-exact, TF **`95.32%`** (`3970/4165`), cos **`0.999240`** (`p01 0.994536`), PPL **`+0.2736%`** | **PASS** |
| **§4.3 Peak VRAM (`4k / 32k / 128k / 256k`)** | `<= 7,680 MiB` (`7.50 GiB`) across all tiers | **`7,542 / 7,544 / 7,550 / 7,554 MiB`** (`0` spikes) | **PASS** |
| **§4.4 30-Min Single-Process `128k` Soak** | `>= 1800s`, `0` faults/NaN, VRAM `<= 7680` & `+0 MiB`, RSS `<= +16 MiB` & `<= +0.5 MiB/m`, speed `>= 97%` | **`1,897.4s`**, `0 / 6.44B` NaN, VRAM **`7,554 MiB`** (`+0 MiB`), RSS **`+12.67 MiB`** (`+0.3790 MiB/min`), speed **`99.71%`** | **PASS** |
| **§4.5 Mamba-2 FP32 SSM Drift (M1 & M2)** | `0` NaN, M1 `cos >= 0.999999`, M2 `max_abs < 1e4`, ratio `in [0.50, 2.00]` | `0` NaN, M1 isolated 23L **`min_cos=0.9999999992`** (L00 E2E `2.29e-6`), M2 `max_abs=5805.2`, `128k` ratio **`[0.769, 1.386]`**, `256k` **`[0.811, 1.057]`** | **PASS** |
| **§4.5 `f16` KV Integrity (K1 & K2)** | K1 `0` NaN/canary/readback mm at `128k`/`256k`; K2 `10/10` exact passkeys | K1 `128k` & `256k`: **`0 / 0 / 0 / 0`** (`0.00e+00`); K2: **`10 / 10`** exact passkeys (`32k / 128k / 256k`) | **PASS** |

---

## 2. Four-Way Performance Comparison (`4k / 32k / 128k / 256k`)

All custom-engine runs executed on the exact Phase 1 prompt corpus (`--gen 256`, `255` timed greedy decode steps ignoring EOS, finalized `bg=0` default). The formal Gate 3 matrix (`3x` reps per tier at `4k/32k/128k`, `1x` at `256k`) ran at `433 MiB` desktop VRAM (`774 / 743 / 635 / 505` auto-fit cache slots); the `344 MiB` desktop window Step 6c `bg=0` runs (`791 / 760 / 652` slots, `+17` slots) are shown alongside for completeness.

| Context Tier (prompt tok) | Phase 1 Stock `llama.cpp` (`f16` KV) | Step 4 BF16-Core | Step 5 QCore | **Gate 3 Final (`bg=0`, 3-rep median `[min..max]`)** | Step 6c `344 MiB` Window (`bg=0`) | Final vs Phase 1 (`344 MiB` win) | Final vs Step 5 | Gate 3 `1.5x` Bar | Slots | Hit% | PCIe MB/tok | Peak VRAM (tot/proc) | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4k** (`3,835`) | 68.58 | 65.25 | 74.76 | **83.66** `[83.63..83.67]` | 85.99 (`791`) | **1.22x** (1.25x) | 1.12x | `102.9` | `774` | `63.22%` | `51.30` | `7542 / 7072 MiB` | `18.43 GiB` |
| **32k** (`32,251`) | 62.19 | 54.90 | 65.65 | **83.23** `[83.10..83.30]` | 81.65 (`760`) | **1.34x** (1.31x) | 1.27x | `93.3` | `743` | `65.86%` | `39.21` | `7544 / 7074 MiB` | `18.43 GiB` |
| **128k** (`130,554`) | 59.22 / 63.18 | 46.42 | 54.29 | **68.70** `[68.69..68.83]` | 71.44 (`652`) | **1.16x** (1.21x) / 1.09x (1.13x) | 1.26x | `88.8`–`94.8` | `635` | `56.00%` | `67.74` | `7550 / 7072 MiB` | `19.23 GiB` |
| **256k** (`261,627`) | 52.18 | — | — | **60.06** | — | **1.15x** | — | `78.3` | `505` | `54.32%` | `70.30` | `7547 / 7076 MiB` | `18.15 GiB` |

### GPU-Only Ablation & Prefill Throughput (`--chunk 1024`, `--chunk 512` @ `256k`)

| Tier | `gpu_only` (`cpu_share=0.0`) Decode | `optimal` (`bg=0`) Decode | Prefill Median (`tok/s`) | `ms/tok` Median | Evictions (med) | `bg_promotions` |
|---|---:|---:|---:|---:|---:|---:|
| **4k** | `55.18` tok/s | **`83.66` tok/s** | `715.5` | `11.95` | `2315` | `0` |
| **32k** | `48.69` tok/s | **`83.23` tok/s** | `535.8` | `12.02` | `1763` | `0` |
| **128k** | `48.65` tok/s | **`68.70` tok/s** | `276.2` | `14.56` | `3013` | `0` |
| **256k** | — | **`60.06` tok/s** | `148.2` | `16.65` | `3050` | `0` |

### Per-Stage Profiled Breakdown (`ms/tok`, `--profile` ungraphed vs graphed wall)

| Tier | Embed | Mamba-2 (23L) | Attn (6L) | MoE Router | MoE Shared | MoE Routed GPU | MoE CPU Wait | MoE Combine | LM Head | Profiled Wall | Graphed Median Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4k** | 0.007 | 4.995 | 0.443 | 0.490 | 0.876 | 2.863 | 3.315 | 0.141 | 1.037 | `12.59` | **`11.95`** |
| **32k** | 0.007 | 5.008 | 0.875 | 0.491 | 0.858 | 2.586 | 2.988 | 0.130 | 1.040 | `12.69` | **`12.02`** |
| **128k** | 0.007 | 5.002 | 2.333 | 0.498 | 0.895 | 3.224 | 3.994 | 0.159 | 1.039 | `15.17` | **`14.56`** |
| **256k** | 0.007 | 5.003 | 4.279 | 0.496 | 0.898 | 3.273 | 4.103 | 0.156 | 1.041 | `17.24` | **`16.65`** |

### Deviation Analysis vs Carbon's Predicted Bands (`docs/phase3_step6c_redesign.md` §3.2)

1. **Desktop VRAM delta (`433 MiB` vs `344 MiB`):** During the formal Gate 3 matrix, Wayland/desktop held `+89 MiB` more baseline VRAM (`433 MiB` vs `344 MiB`), causing VRAM auto-fit (`320 MiB` reserve) to allocate `-17` fewer cache slots (`774 / 743 / 635` vs `791 / 760 / 652`). At `128k`, losing `17` slots flipped a razor-thin greedy argmax margin onto a higher-entropy trajectory (`56.00%` hit -> `68.70 tok/s` across all 3 reps `[68.69..68.83]`), whereas at `652` slots (`344 MiB` window) the identical finalized `bg=0` binary hit **`71.44 tok/s`** (`60.72%` hit, inside Carbon's revised `71.0–74.0 tok/s` causal band). Conversely at `32k`, `743` slots landed on a `65.86%`-hit continuation reaching **`83.23 tok/s`** (`+4.7 tok/s` above Carbon's `75.5–78.5 tok/s` band and **`1.34x`** Phase 1 `llama.cpp`!).
2. **Why `bg=0` beat `bg > 0` (`4 / 8 / 12`) at every tier:** Carbon's redesign assumed async H2D background promotions during inter-MoE and LM-head gaps would cost only `~18 us` GDDR6 write steal. Live hardware profiling proved `bg=12` stole `+0.351 ms/tok` across `98%`-saturated GDDR6 dense stages (`mamba +0.152`, `attn +0.088`, `combine +0.059`, `lm_head +0.038`, `shared +0.014`) plus `h2d_stream_` head-of-line queuing ahead of sync `g=1` misses (`~90–134 us` net penalty per promo). Even when `bg=8` lifted `128k` hit rate to `64.23%`, throughput regressed to `69.34 tok/s` vs `71.44 tok/s` at `bg=0`. Disabling background promotions (`bg=0`) trades `-2.3%` to `-3.5%` hit rate for strictly higher wall-clock `tok/s` across all tiers.
3. **Physical hardware roofline at `128k`:** Under Rule 3 (`BF16` Mamba-2 = `5.00 ms`), `f16` KV (`Attn 6L = 2.33 ms`, `345+ GB/s`), `Q8_0` LM Head (`1.04 ms`, `365 GB/s`), and router/combine/embed (`~0.50 ms`), **`8.87 ms/tok`** is locked at the RTX 3070's `370 GB/s` GDDR6 wall before a single routed expert runs. Serving `~55–61` `5.61 MB` `IQ4_NL` expert misses/tok over KING's measured `61.3 GB/s` single-CCD FCLK/DDR5 ceiling (`~91.5 us/miss`) plus `258 MB` shared experts (`0.78–0.89 ms`) closes the physical door well below the `88.8 tok/s` (`11.26 ms/tok`) Gate 3 headline bar.

---

## 3. Correctness Re-Verification Direct vs Frozen `tests/bf16_baseline/` (§4.1 & §4.2)

Full report in `tests/phase3_gate3_correctness.json`. Honors Carbon's Camouflage Rule (direct comparison against frozen `tests/bf16_baseline/`; CPU oracle `tests/golden_ref/` NOT used).

- **§4.1 Pre-flight checksums:** `./build/cascade_pack --verify models/cascade3_iq4nl_qcore.c3k` -> **`6,243 / 6,243` SHA-256 PASS** (`5.94s`); `tests/bf16_baseline/manifest.json` -> **`20 / 20` SHA-256 PASS**.
- **Unit suites:** `--test-iq4-gemv` **`20/20` PASS**, `--test-qcore-gemv` **`11/11` PASS**, `--test-cpu-iq4 8` **`9/9` PASS**.
- **Isolated layer-type invariance vs Phase 2 BF16 safetensors:** Mamba-2 **`10/10` BIT-EXACT (`0.00e+00`, Rule 3)**; Embeddings & `norm_f` **BIT-EXACT**; MoE Router **`6/6` BIT-EXACT**; `lm_head` Q8_0 `cos >= 0.99998305`; Attention IQ4_NL `12/12` `out_cos_min = 0.993721`, `0` NaN.
- **Full 20-prompt / `4,165`-step TF + 18-prompt (`1727` shift tok) PPL (finalized `bg=0` streaming + graphs + seeded LRFU):**
  - Non-finite logits: **`0 / 545,914,880`** (PASS)
  - TF next-token match vs `bf16_argmax_ids`: **`3970 / 4165` (`95.32%`)** (non-regression vs Step 5's `95.27%`, `>= 95.0%` PASS)
  - 4,165-step TF top-5 logit cosine: **`mean = 0.999240`**, `median = 0.999573`, **`p01 = 0.994536`**, `min = 0.974124` (`>= 0.9990 / 0.9940` PASS)
  - Step-0 top-5 / top-64 cosine: **`0.999570` / `0.998589`** (`>= 0.9995 / 0.9985` PASS)
  - Corpus PPL vs frozen BF16 (`35.070062`): **`35.166029` (`+0.2736%`, `+0.002733` nats/tok)** (`<= 1.0%` PASS, bit-identical to Step 5).

---

## 4. Single-Process 30-Minute Continuous `128k` Soak (§4.4) — PASS

Executed inside **one continuous `cascade_engine --soak` OS process** initialized at `--ctx 131072 --chunk 1024` (`636` cache slots, `bg=0` default, live LRFU cache preserved across `reset_state(false)` domain shifts) for **`1897.4 s` (`31.62 min`)**, collecting **`377`** telemetry samples at `5.0 s` cadence across **`14`** continuous episodes (`491,175` prefill tokens, **`49,138`** decode tokens).

| Soak Criterion (§4.4) | Hard Bar | Measured Result | Verdict |
|---|---|---|---|
| Zero faults & non-finite logits | `0` crashes/CUDA errs, `0` NaN/Inf | `0` faults, **`0 / 6,442,450,944`** (`6.44B` logits) | **PASS** |
| Peak total VRAM (`<= 7.50 GiB`) | `<= 7,680 MiB` (`0` spikes) | **`7554 MiB`** (`7,548–7,554 MiB` across all `377` samples) | **PASS** |
| Post-warmup VRAM growth `[2m, end]` | `== 0 MiB` | **`+0 MiB`** (`7548 -> 7548 MiB`) | **PASS** |
| Host RAM `VmRSS` delta `[2m, end]` | `<= +16.0 MiB` | **`+12.67 MiB`** (`17245.3 -> 17258.0 MiB`) | **PASS** |
| Host RAM OLS slope `[2m, end]` | `<= +0.50 MiB/min` | **`+0.3790 MiB/min`** | **PASS** |
| Sustained decode speed (final 5m vs `[1m, 6m]`) | `>= 97.0%` | **`99.71%`** (`79.50 -> 79.27 tok/s` rolling 30s median) | **PASS** |

- **Thermal & clock stability (`377` samples):** GPU temp `61.6–85.6 °C`, SM clock `1755–1905 MHz`, power `67.4–259.2 W`.
- **Per-KV-depth first-vs-last episode speed retention:** `8k_code` **`99.88%`** (`99.49 -> 99.37 tok/s`, `4` eps), `16k_reason` **`99.72%`** (`79.57 -> 79.35 tok/s`, `3` eps), `124k_head` (`end_ctx=128,095`) **`99.83%`** (`67.91 -> 67.8 tok/s`, `2` eps).

---

## 5. Long-Horizon Mamba-2 FP32 SSM Drift & `f16` KV Integrity (§4.5) — PASS

### 5.1 Mamba-2 FP32 SSM Drift (`--test-ssm-drift`)
- **Check M1 (`4,096` tok: `4x1024` prefill vs `3072` prefill + `1024` `T=1` decode, all 23 Mamba-2 layers):**
  - Non-finite elements: **`0`** (PASS).
  - Isolated 23-layer Mamba-2 recurrence (`4x1024` vs `3072 + 1024x1` on identical BF16 inputs): **`min_cos = 1.0000000000`** (`>= 0.999999` across all 23/23 layers!), `rel_l2` median **`5.705e-06`**, max `4.000e-05` (tiny `~1e-5` tail solely from `cublasGemmEx` `T=1024` vs `gemv_bf16_sm86` `T=1` 1-BF16-ULP rounding on `in_proj`; note a legacy-stream `cudaMemset`/`cudaMemcpy` vs `cudaStreamNonBlocking` race caught during M1 diagnostics was fixed in `src/runtime_state.cpp` and `src/main.cpp`).
  - Full 52-layer end-to-end (`4x1024` vs `3072 + 1024` graphed `decode_step_greedy`): **`L00` `cos = 1.0000000000`, `rel_l2 = 2.294e-06`** (`<= 1e-5` PASS); deeper layers `L02..L50` `min_cos = 0.998157`, `max_rel_l2 = 6.184e-02` (reflecting upstream `T=1024` cuBLAS SGEMM vs `T=1` IQ4 GEMV/CPU-worker + FlashDecoding BF16 rounding across 52 nonlinear layers, not SSM recurrence drift).
- **Check M2 (Long-Horizon `16k -> 32k -> 64k -> 128k + 4,096` decode & `256k + 1,024` decode across all 23 FP32 `ssm_state` tensors):**
  - Non-finite elements across all 15 snapshots (`~181M` FP32 state values): **`0`** (PASS).
  - Global `max_abs`: **`5805.1600`** (`< 1.0e4` PASS; stabilizes at `3,213.8` across `128k+2048..+4096`).
  - Steady-state `||S_{128k+4096}||_2 / ||S_{128k}||_2` across all 23 layers: **`[0.7690, 1.3855]`** (strictly inside `[0.50, 2.00]` PASS).
  - Steady-state `||S_{256k+1024}||_2 / ||S_{256k}||_2` across all 23 layers: **`[0.8113, 1.0570]`** (strictly inside `[0.50, 2.00]` PASS).

### 5.2 `f16` (BF16) KV Cache Integrity & Multi-Split Passkey Retrieval (`--test-kv-integrity`)
- **Check K1 (Canary `0x7BFF` & Bit-Exact Slot Readback at `128k` and `256k` after `512` graphed decode steps):**
  - **`128k`** (`ctx=131,072`, `pf=130,554`, `dec=512`, `canary_slots=6`, positions `[0, 1023, 32767, 130553, 130554, 131065]`): `valid_non_finite=0`, `canary_corrupted=0`, `boundary_mismatches=0`, `recompute_mismatches=0` (`0.00e+00` bit-exact) -> **PASS**.
  - **`256k`** (`ctx=262,144`, `pf=261,627`, `dec=512`, `canary_slots=5`, positions `[0, 1023, 32767, 131071, 261626, 261627, 262138]`): `valid_non_finite=0`, `canary_corrupted=0`, `boundary_mismatches=0`, `recompute_mismatches=0` (`0.00e+00` bit-exact) -> **PASS**.
- **Check K2 (Multi-Split 6-Char Alphanumeric Passkey Retrieval across `32k / 128k / 256k`):** **`10 / 10` EXACT MATCHES — PASS**

| Case ID | Tier | Depth | Prompt Toks | Needle Pos | Expected Passkey | Decoded Output | Exact Match | Prefill (s) |
|---|---|---:|---:|---:|---|---|---|---:|
| `k2_32k_10` | `32k` | `10.1%` | `31,970` | `3,225` | `K7M9Q2` | `K7M9Q2<|im_end|>` | **PASS** | `59.1` |
| `k2_32k_50` | `32k` | `49.3%` | `31,947` | `15,753` | `R4X8T5` | `R4X8T5<|im_end|>` | **PASS** | `59.2` |
| `k2_32k_90` | `32k` | `89.9%` | `31,961` | `28,745` | `V2N6W9` | `V2N6W9<|im_end|>` | **PASS** | `59.2` |
| `k2_32k_99` | `32k` | `98.7%` | `31,962` | `31,529` | `P8D3J7` | `P8D3J7<|im_end|>` | **PASS** | `59.2` |
| `k2_128k_10` | `128k` | `10.1%` | `127,930` | `12,969` | `H5B9C4` | `H5B9C4<|im_end|>` | **PASS** | `451.0` |
| `k2_128k_50` | `128k` | `49.3%` | `127,980` | `63,081` | `Z3L7F2` | `Z3L7F2<|im_end|>` | **PASS** | `451.3` |
| `k2_128k_90` | `128k` | `89.9%` | `127,961` | `115,049` | `M6G4Y8` | `M6G4Y8<|im_end|>` | **PASS** | `453.2` |
| `k2_128k_99` | `128k` | `98.6%` | `127,973` | `126,185` | `T9W2K5` | `T9W2K5<|im_end|>` | **PASS** | `456.6` |
| `k2_256k_25` | `256k` | `24.6%` | `255,968` | `63,064` | `N4Q8R6` | `N4Q8R6<|im_end|>` | **PASS** | `1690.6` |
| `k2_256k_75` | `256k` | `75.4%` | `255,994` | `192,949` | `D7J3X9` | `D7J3X9<|im_end|>` | **PASS** | `1685.4` |
