# Tinker Slice A — Production `Mamba-2 Q8_0_SOA32` + Fused BF16 `dt[64]` Qualification Report

**Date:** 2026-12-20 (executed 2026-12-20 17:30–22:52 EST on KING)
**Branch:** `tinker-sandbox` (shipped `phase3-king-engine`, `build/cascade_engine`, and shipped `models/cascade3_iq4nl_{bf16core,qcore}.c3k` untouched)
**Rule 3 Waiver:** Attila's 2026-12-20 ruling granting weight-only `Q8_0_SOA32` on Mamba-2 `in_proj`/`out_proj` with FP32 SSM/conv states and bit-exact BF16 `dt[64]` preserved (plus fused `dt[64]` launch).
**Container:** `models/cascade3_iq4nl_qcore_mambaq8.c3k` (`17.612 GiB`: `core = 2.220 GiB`, `experts = 15.389 GiB`, `6,243` tensors, profile `iq4nl_q8lm_mambaq8_dtbf16`)
**Binary:** `build_tinker/cascade_engine` (compiled `-arch=sm_86` only, CUDA 13.5, `f16` KV primary path untouched, `K=6` default routing, `bg=0`)
**GPU Window Declaration:** `cascade-serve` down throughout, `mabel-voice` idle (`0 MiB` VRAM, `0%` GPU/CPU), ComfyUI stopped. Clean-window `nvidia-smi` for the formal benchmark matrix (`sliceA_bench.json`) and 30-min soak (`sliceA_soak.json`): `NVIDIA GeForce RTX 3070, 8192 MiB, 369–377 MiB used (kwin_wayland 101–109 MiB + Xwayland 3 MiB only), 0% idle GPU util, CPU idle (max proc <= 4.1%)`.
*(Note: Earlier quick-sanity unit/corr runs saw transient Firefox video playback in the background; correctness is deterministic and unaffected, and Firefox was closed before the formal benchmark matrix and 30-min soak.)*

**Evidence Tag Legend:**
- **`[measured]`** — directly recorded on KING in a committed JSON artifact under `bench/tinker/sliceA_*.json`.
- **`[derived]`** — arithmetic directly from `[measured]` numbers.

---

## 1. Executive Scorecard — Slice A vs Gate 3 Shipped (`phase3-king-engine`)

> **SLICE A VERDICT: FULL PASS ACROSS EVERY QUALIFICATION & THROUGHPUT GATE (`[measured]`).**
> With **`f16` KV strictly untouched**, **full `K=6` routing**, and **zero speculative decoding**, Slice A lifts headline `128k` decode from `68.70` → **`88.80 tok/s` (`+20.10 tok/s` / `+29.3%`, `1.500×` Phase 1 stock `59.22` — clearing Gate 3's `88.8` bar!)**, lifts `4k` from `83.66` → **`102.94 tok/s` (`+19.28` / `+23.0%`, `1.501×` Phase 1 `68.58`)**, lifts `32k` from `83.23` → **`92.57 tok/s` (`+9.34` / `+11.2%`)**, and lifts `256k` from `60.06` → **`69.10 tok/s` (`+9.04` / `+15.1%`, exceeding Gate 3's `128k` speed at `256k`!)**.
> Every single Gate 3 qualification bar passed cleanly against frozen `tests/bf16_baseline/`: `6,243/6,243` SHA-256 checksums, `0` non-finite logits across **`7.525 billion`** checked logits (`545.9M` TF + `6.98B` soak), **`95.56%`** TF match (`+10` tokens *above* Gate 3 BF16 Mamba's `95.32%`!), **`+0.7731%`** corpus PPL, bounded M1 + M2a (`128k+4096`) + M2b (`256k+1024`) FP32 SSM drift, bit-exact K1 (`0/0/0/0`) + **`10/10`** K2 passkey retrieval across `32k/128k/256k`, and a zero-fault `30.79`-min continuous `128k` soak (`7,533 MiB` flat VRAM, `+0 MiB` growth, `+2.78 MiB` RSS / `+0.0139 MiB/min`, `100.04%` sustained speed retention).

| Qualification Criterion | Target Bar | Gate 3 Shipped (`BF16` Mamba) `[measured]` | **Slice A (`Mamba Q8_0` + Fused BF16 `dt`) `[measured]`** | Verdict |
|---|---|---|---|---|
| **Pre-flight Integrity (§4.1)** | `6,243/6,243` `.c3k` + `20/20` `bf16_baseline` SHA-256 | `6,243/6,243` (`5.94s`) + `20/20` | **`6,243/6,243` (`5.96s`) + `20/20`** | **PASS** |
| **Kernel & CPU Units** | All unit checks PASS | `20/20` IQ4, `11/11` qcore, `9/9` CPU | **`20/20` IQ4, `13/13` qcore (+Mamba Q8+dt), `9/9` CPU** | **PASS** |
| **§4.2 Non-Finite Logits (`545.9M`)** | `0` | `0 / 545,914,880` | **`0 / 545,914,880`** | **PASS** |
| **§4.2 TF Match vs `bf16_baseline`** | `>= 95.0%` | `3,970 / 4,165` (`95.32%`) | **`3,980 / 4,165` (`95.56%`)** *(+10 tok)* | **PASS** |
| **§4.2 4,165-Step Top-5 Cos (Mean / `p01`)** | `>= 0.9990 / 0.9940` | `0.999240 / 0.994536` | **`0.999221 / 0.994539`** | **PASS** |
| **§4.2 Step-0 Top-5 / Top-64 Cos** | `>= 0.9995 / 0.9985` | `0.999570 / 0.998589` | **`0.999534 / 0.998607`** | **PASS** |
| **§4.2 Corpus PPL vs BF16 (`35.0701`)** | `|ΔPPL| <= 1.0%` | `35.1660` (`+0.2736%`) | **`35.3412` (`+0.7731%`)** | **PASS** |
| **§4.5 M1 (`4k`) SSM Drift** | `0` NaN, bounded | `0` NaN, iso `1.000000`, e2e `0.998157` | **`0` NaN, iso `0.99999801`, e2e `0.997893` (L00 `0.99999987`)** | **PASS** |
| **§4.5 M2a (`128k+4096`) SSM Drift** | `0` NaN, `max_abs < 1e4`, ratio `[0.50, 2.00]` | `0` NaN, `5,805.16`, `[0.7690, 1.3855]` | **`0` NaN, `5,805.44`, `[0.8331, 1.2584]`** *(tighter!)* | **PASS** |
| **§4.5 M2b (`256k+1024`) SSM Drift** | `0` NaN, `max_abs < 1e4`, ratio `[0.50, 2.00]` | `0` NaN, `[0.8113, 1.0570]` | **`0` NaN, `5,629.84`, `[0.8481, 1.1098]`** | **PASS** |
| **§4.5 K1 (`128k` & `256k` KV Canary/Readback)** | `0/0/0/0` bit-exact | `0/0/0/0` (`0.00e+00`) | **`0/0/0/0` (`0.00e+00`) at both `128k` & `256k`** | **PASS** |
| **§4.5 K2 Passkey Retrieval (`32k/128k/256k`)** | `10 / 10` exact | `10 / 10` | **`10 / 10` exact (`PASSKEY<|im_end|>`)** | **PASS** |
| **§4.3 Peak VRAM (`4k/32k/128k/256k`)** | `<= 7,680 MiB` | `7,542 / 7,544 / 7,550 / 7,547 MiB` | **`7,531 / 7,529 / 7,539 / 7,531 MiB`** (`0` spikes) | **PASS** |
| **§4.4 30-Min `128k` Continuous Soak** | `>=1800s`, `0` NaN, VRAM `<=7680` & `+0`, RSS `<=+16`/`<=+0.5/m`, ret `>=97%` | `1,897.4s`, `0/6.44B` NaN, `7,554` (`+0`), `+12.67` (`+0.379/m`), `99.71%` | **`1,847.6s`, `0/6.98B` NaN, `7,533` (`+0`), `+2.78` (`+0.0139/m`), `100.04%`** | **PASS** |
| **Headline `128k` Decode Throughput** | Gate 3 `88.8` (`1.50×` stock `59.22`) | `68.70` (`433 MiB`) / `71.44` (`344 MiB`) | **`88.80 tok/s`** `[88.60..88.97]` (`1.500×` stock, `+29.3%` vs Gate 3!) | **PASS** |

---

## 2. Implementation Summary (`dt[64]` Fusion & Container Format)

1. **Production Container (`tools/pack_c3k.cpp`, `src/c3k_format.h`, `src/c3k_loader.cpp`):**
   - Added `--pack-mambaq8` producing `models/cascade3_iq4nl_qcore_mambaq8.c3k` (`profile = iq4nl_q8lm_mambaq8_dtbf16`, preserving exact `6,243` tensor count and per-tensor SHA-256 verification).
   - **Hybrid `Q8_0_SOA32_DTBF16` layout for `mixer.in_proj.weight` (`[10304, 2688]`):** stores rows `0..10239` as `Q8_0_SOA32` (`27,525,120 B` `int8` + `1,720,320 B` FP16 scales) immediately followed by rows `10240..10303` (`dt[64]`) as exact raw `BF16` (`344,064 B`, total `29,589,504 B`, all three sub-arrays 256B-aligned). Keeps exact BF16 `dt[64]` precision (avoiding kurtosis `37.94` quantization noise in deep `dt` gates) with zero redundant row storage.
   - `mixer.out_proj.weight` (`[2688, 4096]`) packed as `Q8_0_SOA32` (`11,698,176 B`). All other Mamba-2 tensors (`conv1d.weight/bias`, `dt_bias`, `A_log`, `D`, `norm.weight`) remain strictly `BF16`; runtime `d_ssm_state` and `d_conv_state` remain strictly `FP32`.
   - Core VRAM dropped from `2,410.4 MiB` → **`1,618.0 MiB` (`-792.4 MiB` freed)**, adding **`+148..+156` extra `IQ4_NL` hot-expert cache slots** across all tiers (`774→930` @ 4k, `743→898` @ 32k, `635→791` @ 128k, `505→659` @ 256k).
   - `src/c3k_loader.cpp` natively loads `Q8_0_SOA32_DTBF16` and `Q8_0_SOA32` Mamba projections only for the approved `iq4nl_q8lm_mambaq8_dtbf16` profile (still hard-refusing unapproved Mamba quant profiles and keeping full compatibility with both shipped `.c3k` containers).

2. **Fused Single-Launch `Q8_0_SOA32` + BF16 `dt[64]` `sm_86` Kernel (`kernels/iq4_nl.cu`, `src/engine.cpp`):**
   - Eliminated all **23 separate BF16 `dt[64]` kernel launches** by fusing the 64 BF16 `dt` tail rows directly into `gemv_q8_0_2row_smem_kernel<8, true, false, true>` (`gemv_q8_0_with_bf16_tail_to_bf16_sm86`). Because `N_q8 = 10240` is divisible by 16 (`kRowsPerBlock`), no warp or block ever straddles the Q8/BF16 boundary (`0` warp divergence, `64/64` bit-exact `dt` rows verified against `gemv_bf16_sm86`).
   - Added `__launch_bounds__(256, 5)` (holding all 4 Q8 GEMV instantiations to **`REG: 48, STACK: 0`**, verified via `cuobjdump --dump-resource-usage`, down from `REG: 54` unconstrained) and initialized `cudaFuncAttributePreferredSharedMemoryCarveout = 100` once in `kernels::init_iq4_q8_kernels()` (outside CUDA graph capture) so `K = 4096` `out_proj` (`18.4 KB` stride-36 SMEM) sustains 5 blocks/SM (`40 warps/SM`) instead of 2 blocks/SM.
   - **Measured kernel impact (`[measured]`):** `L00_mamba_in` (`10304×2688` Q8+BF16 `dt`) dropped from `98.86 us` → **`85.18 us` (`347.4 GB/s`)**; `L00_mamba_out` (`2688×4096` Q8+res) hit **`37.30 us` (`313.6 GB/s`, `2688/2688` exact)**; sustained 23-layer Mamba-2 time at `128k` dropped from `5.002 ms` (Gate 3 BF16) → `3.441 ms` (tinker unfused `dt`) → **`3.235 ms`** (`-1.767 ms/tok` vs Gate 3, `-0.206 ms/tok` vs unfused tinker probe); `lm_head` also improved from `1.039 ms` → **`0.977 ms`** (`-0.062 ms/tok`, **`383.2 GB/s`** effective).
   - Prefill (`T > 1`) uses exact strided `ldc = mamba_in_proj_dim` (`10304`) tiled Q8→BF16 dequant + cuBLAS pedantic BF16 Tensor-Core GEMM for rows `0..10239` and exact BF16 GEMM for `dt[64]`.

---

## 3. Formal Multi-Tier Throughput & Counter Matrix (`4k / 32k / 128k / 256k`, `[measured]`)

**Artifact:** [bench/tinker/sliceA_bench.json](../bench/tinker/sliceA_bench.json)
**Command shape:** `LD_LIBRARY_PATH=/opt/cuda/lib64 build_tinker/cascade_engine --bench models/cascade3_iq4nl_qcore_mambaq8.c3k /tmp/opencode/phase3_bench_prompts/prompt_<tier>.bin --ctx <ctx> --gen 256 --chunk <1024|512> [--cpu-share 0.0|--profile] --out ...`
**Window:** `369–377 MiB` desktop (`kwin_wayland` 101–109 MiB only), `0%` idle GPU util, CPU idle, `f16` KV untouched, `bg=0` default.

| Context Tier (prompt tok) | Phase 1 `llama.cpp` (`f16` KV) | Gate 3 Shipped (`BF16` Mamba, `433 MiB`) | Gate 3 `344 MiB` Win | **Slice A (`Mamba Q8+dt`, 3-rep med `[min..max]`)** | Slice A vs Gate 3 (`433 MiB`) | Slice A vs Phase 1 Stock (Tuned) | Slots (`Δ` vs G3) | Hit% | PCIe MB/tok | Peak VRAM (tot/proc) | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`4k`** (`3,835`) | `68.58` | `83.66` (`774`) | `85.99` (`791`) | **`102.94`** `[102.77..103.11]` | **`+19.28` (`+23.0%`)** | **`1.501×`** | `930` (`+156`) | `68.49%` | `38.09` | `7531 / 7124 MiB` | `17.66 GiB` |
| **`32k`** (`32,251`) | `62.19` | `83.23` (`743`) | `81.65` (`760`) | **`92.57`** `[92.41..92.81]` | **`+9.34` (`+11.2%`)** | **`1.488×`** | `898` (`+155`) | `61.20%` | `54.72` | `7529 / 7122 MiB` | `17.65 GiB` |
| **`128k`** (`130,554`) | `59.22` / `63.18` | `68.70` (`635`) | `71.44` (`652`) | **`88.80`** `[88.60..88.97]` | **`+20.10` (`+29.3%`)** | **`1.500×`** (`1.406×`) | `791` (`+156`) | `72.17%` | `26.80` | `7539 / 7124 MiB` | `17.65 GiB` |
| **`256k`** (`261,627`) | `52.18` | `60.06` (`505`) | — | **`69.10`** (`1` rep) | **`+9.04` (`+15.1%`)** | **`1.324×`** | `659` (`+154`) | `58.85%` | `59.71` | `7531 / 7118 MiB` | `17.45 GiB` |

### GPU-Only Ablation, Prefill & Per-Stage Profiled Breakdown (`ms/tok`, `--profile` ungraphed vs graphed wall)

| Tier | `gpu_only` (`tok/s`) | Prefill (`tok/s`) | Embed | **Mamba-2 (23L)** | Attn (6L) | MoE Router | MoE Shared | MoE Routed GPU | MoE CPU Wait | MoE Combine | **LM Head** | Profiled Wall | **Graphed Wall** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`4k`** | `65.94` *(G3: `55.18`)* | `697.6` | `0.013` | **`3.275`** *(G3: `4.995`)* | `0.442` | `0.499` | `0.870` | `2.576` | `2.786` | `0.146` | **`1.002`** | `10.38` | **`9.71`** |
| **`32k`** | `58.60` *(G3: `48.69`)* | `525.1` | `0.013` | **`3.275`** *(G3: `5.008`)* | `0.873` | `0.499` | `0.885` | `2.933` | `3.431` | `0.168` | **`0.998`** | `11.44` | **`10.80`** |
| **`128k`** | `55.90` *(G3: `48.65`)* | `274.0` | `0.012` | **`3.235`** *(G3: `5.002`)* | `2.272` | `0.487` | `0.834` | `2.307` | `2.524` | `0.132` | **`0.977`** | `11.77` | **`11.26`** |
| **`256k`** | — | `148.1` | `0.010` | **`3.310`** *(G3: `5.003`)* | `4.260` | `0.496` | `0.887` | `3.042` | `3.663` | `0.165` | **`1.005`** | `15.08` | **`14.47`** |

---

## 4. Correctness Verification Direct vs Frozen `tests/bf16_baseline/` (§4.1 & §4.2, `[measured]`)

**Artifacts:** [bench/tinker/sliceA_unit.json](../bench/tinker/sliceA_unit.json), [bench/tinker/sliceA_correctness.json](../bench/tinker/sliceA_correctness.json)
**Camouflage Rule honored:** Direct evaluation against frozen `tests/bf16_baseline/` (`20/20` SHA-256 verified); CPU oracle `tests/golden_ref/` NOT used.

- **Pre-flight & Units:**
  - `./build_tinker/cascade_pack --verify models/cascade3_iq4nl_qcore_mambaq8.c3k`: **`6,243 / 6,243` SHA-256 PASS** (`5.96s`).
  - `--test-iq4-gemv`: **`20/20` PASS** (`up_proj` `7.87 us` / `357.5 GB/s`, `down_proj` `7.35 us` / `383.2 GB/s`).
  - `--test-qcore-gemv`: **`13/13` PASS**, including `L00_mamba_in` Q8+BF16 `dt` (`cos = 0.99999999`, `dt_ex = 64/64`, `85.18 us` / `347.4 GB/s`) and `L00_mamba_out` Q8+res (`cos = 1.00000000`, `exact = 2688/2688`, `37.30 us` / `313.6 GB/s`).
  - `--test-cpu-iq4 8`: **`9/9` PASS**.
- **Isolated Layer-Type Invariance vs Phase 2 BF16 Safetensors:**
  - Embeddings & `norm_f`: **100% BIT-EXACT** (`0.00e+00`).
  - MoE Routers (`L01, L06, L51` prefill & decode1): **`6/6` BIT-EXACT**.
  - `lm_head` (`Q8_0_SOA32`): `cos = 0.99998764` (prefill), `0.99998305` (decode1), `0` NaN.
  - Mamba-2 (`Q8_0_SOA32_DTBF16` + `Q8_0_SOA32` across `L00`, `L02`, `T=210` multichunk `L00`): `0` NaN, `min_out_cos = 0.99998244` (`rel_l2 = 0.006032`), `min_ssm_cos = 0.99999766`, `T=210` multichunk `ssm_state cos = 0.99999945` (`rel_l2 = 0.001056`).
- **Full 20-Prompt / `4,165`-Step TF + 18-Prompt Corpus PPL (`build_tinker/cascade_engine --eval-teacher-forced ...`):**
  - Non-finite logits: **`0 / 545,914,880`** (PASS).
  - TF Next-Token Match vs `bf16_argmax_ids`: **`3,980 / 4,165` (`95.56%`)** vs Gate 3's `3,970 / 4,165` (`95.32%`, `+10` matches; `>= 95.0%` PASS).
  - 4,165-Step Top-5 Logit Cosine: **`mean = 0.999221`**, `median = 0.999565`, **`p01 = 0.994539`**, `min = 0.963936` (`>= 0.9990 / 0.9940` PASS).
  - Step-0 Top-5 / Top-64 Cosine: **`0.999534 / 0.998607`** (`>= 0.9995 / 0.9985` PASS).
  - Corpus PPL vs BF16 (`35.070062`): **`35.341176` (`+0.7731%`)** (`|ΔPPL| <= 1.0%` PASS).

---

## 5. Long-Horizon FP32 SSM Drift (`128k` & `256k`) & KV Integrity (`10/10` Passkeys) (§4.5, `[measured]`)

### 5.1 Mamba-2 FP32 SSM Drift ([bench/tinker/sliceA_ssm_drift.json](../bench/tinker/sliceA_ssm_drift.json))
**Command:** `build_tinker/cascade_engine --test-ssm-drift models/cascade3_iq4nl_qcore_mambaq8.c3k /tmp/opencode/phase3_bench_prompts/prompt_128k.bin /tmp/opencode/phase3_bench_prompts/prompt_256k.bin --out bench/tinker/sliceA_ssm_drift.json` (`wall = 2,349.0 s`)

- **M1 (`4,096` tok: `4×1024` prefill vs `3072 + 1024` graphed decode):**
  - Non-finite: **`0`**.
  - Isolated 23L Mamba-2 recurrence: **`min_cos = 0.99999801`**, `max_rel_l2 = 1.998e-03` (Q8→BF16 cuBLAS prefill vs Q8→FP32 GEMV decode 1-BF16-ULP rounding; zero recurrence divergence).
  - Full-52L E2E: `L00` **`cos = 0.99999987`** (`rel_l2 = 5.335e-04`), all 23L **`min_cos = 0.997893`** (matching Gate 3 BF16's `0.998157`).
- **M2a (`16k → 32k → 64k → 128k + 4,096` decode, 12 snapshots):**
  - Non-finite: **`0`**. Global `max_abs`: **`5,805.44`** (vs Gate 3 BF16 `5,805.16`; `< 1e4` PASS; stabilizes at `4,161.1–4,187.6` across `+512..+4096`).
  - Steady-state 23L norm ratio `||S_{128k+4096}||_2 / ||S_{128k}||_2`: **`[0.8331, 1.2584]`** (tighter than Gate 3 BF16's `[0.7690, 1.3855]`, strictly inside `[0.50, 2.00]` PASS).
- **M2b (`256k + 1,024` decode, 3 snapshots):**
  - Non-finite: **`0`**. `max_abs`: `5,522.14` (`pf_256k`) → `5,182.24` (`+512`) → `5,629.84` (`+1024`).
  - Steady-state 23L norm ratio `||S_{256k+1024}||_2 / ||S_{256k}||_2`: **`[0.8481, 1.1098]`** (vs Gate 3 BF16 `[0.8113, 1.0570]`, strictly inside `[0.50, 2.00]` PASS).

### 5.2 `f16` KV Integrity K1 & `10/10` K2 Passkey Retrieval ([bench/tinker/sliceA_kv_integrity.json](../bench/tinker/sliceA_kv_integrity.json))
**Command:** `build_tinker/cascade_engine --test-kv-integrity models/cascade3_iq4nl_qcore_mambaq8.c3k /tmp/opencode/phase3_bench_prompts/prompt_128k.bin /tmp/opencode/phase3_bench_prompts/prompt_256k.bin /tmp/opencode/phase3_gate3/needle_spec.json --out bench/tinker/sliceA_kv_integrity.json` (`wall = 7,653.1 s`)

- **K1 (`128k` & `256k` canary `0x7BFF` + bit-exact readback after `512` graphed decode steps):**
  - `128k`: `valid_non_finite = 0`, `canary_corrupted = 0` (`6` slots), `boundary_mismatches = 0`, `recompute_mismatches = 0` (`0.00e+00`) → **PASS**.
  - `256k`: `valid_non_finite = 0`, `canary_corrupted = 0` (`5` slots), `boundary_mismatches = 0`, `recompute_mismatches = 0` (`0.00e+00`) → **PASS**.
- **K2 (`32k / 128k / 256k` Multi-Split 6-Char Passkey Retrieval): `10 / 10` EXACT — PASS**

| Case ID | Tier | Depth | Prompt Toks | Needle Pos | Expected | Decoded Output | Match | Prefill (s) |
|---|---|---:|---:|---:|---|---|---|---:|
| `k2_32k_10` | `32k` | `10.1%` | `31,970` | `3,225` | `K7M9Q2` | `K7M9Q2<\|im_end\|>` | **PASS** | `59.1` |
| `k2_32k_50` | `32k` | `49.3%` | `31,947` | `15,753` | `R4X8T5` | `R4X8T5<\|im_end\|>` | **PASS** | `59.3` |
| `k2_32k_90` | `32k` | `89.9%` | `31,961` | `28,745` | `V2N6W9` | `V2N6W9<\|im_end\|>` | **PASS** | `59.4` |
| `k2_32k_99` | `32k` | `98.7%` | `31,962` | `31,529` | `P8D3J7` | `P8D3J7<\|im_end\|>` | **PASS** | `59.4` |
| `k2_128k_10` | `128k` | `10.1%` | `127,930` | `12,969` | `H5B9C4` | `H5B9C4<\|im_end\|>` | **PASS** | `449.9` |
| `k2_128k_50` | `128k` | `49.3%` | `127,980` | `63,081` | `Z3L7F2` | `Z3L7F2<\|im_end\|>` | **PASS** | `450.5` |
| `k2_128k_90` | `128k` | `89.9%` | `127,961` | `115,049` | `M6G4Y8` | `M6G4Y8<\|im_end\|>` | **PASS** | `449.6` |
| `k2_128k_99` | `128k` | `98.6%` | `127,973` | `126,185` | `T9W2K5` | `T9W2K5<\|im_end\|>` | **PASS** | `449.3` |
| `k2_256k_25` | `256k` | `24.6%` | `255,968` | `63,064` | `N4Q8R6` | `N4Q8R6<\|im_end\|>` | **PASS** | `1667.6` |
| `k2_256k_75` | `256k` | `75.4%` | `255,994` | `192,949` | `D7J3X9` | `D7J3X9<\|im_end\|>` | **PASS** | `1680.6` |

---

## 6. Single-Process 30-Minute Continuous `128k` Soak (§4.4, `[measured]`) — PASS

**Artifact:** [bench/tinker/sliceA_soak.json](../bench/tinker/sliceA_soak.json)
**Command:** `build_tinker/cascade_engine --soak models/cascade3_iq4nl_qcore_mambaq8.c3k /tmp/opencode/phase3_gate3/soak_manifest.json --ctx 131072 --chunk 1024 --duration-sec 1800 --out bench/tinker/sliceA_soak.json`
**Window:** `375 MiB` desktop only (`kwin_wayland` 108 MiB + `Xwayland` 3 MiB), `0%` GPU util, `790` cache slots (`+154` vs Gate 3's `636`), `15` continuous episodes (`532,330` prefill tok, **`53,233`** decode tok, `368` telemetry samples at `5.0 s` cadence).

| Soak Criterion (§4.4) | Hard Bar | Gate 3 Shipped (`BF16` Mamba) | **Slice A (`Mamba Q8+dt`)** | Verdict |
|---|---|---|---|---|
| Duration | `>= 1,800 s` | `1,897.4 s` (`14` eps) | **`1,847.6 s` (`30.79 min`, `15` eps)** | **PASS** |
| Faults & non-finite logits | `0` faults, `0` NaN/Inf | `0 / 6.44B` logits | **`0 / 6,979,321,856` (`6.98B` logits)** | **PASS** |
| Peak total VRAM (`<= 7.50 GiB`) | `<= 7,680 MiB` (`0` spikes) | `7,554 MiB` (`7,548–7,554`) | **`7,533 MiB` (`7,533–7,533` flat across all 368 samples!)** | **PASS** |
| Post-warmup VRAM growth `[2m, end]` | `== 0 MiB` | `+0 MiB` | **`+0 MiB`** (`7,533 → 7,533 MiB`) | **PASS** |
| Host RAM `VmRSS` delta `[2m, end]` | `<= +16.0 MiB` | `+12.67 MiB` | **`+2.78 MiB`** (`17,255.9 → 17,258.7 MiB`) | **PASS** |
| Host RAM OLS slope `[2m, end]` | `<= +0.50 MiB/min` | `+0.3790 MiB/min` | **`+0.0139 MiB/min`** *(27× flatter!)* | **PASS** |
| Sustained decode speed (final 5m vs `[1m, 6m]`, `phase==1` roll30 med) | `>= 97.0%` | `99.71%` (`79.50 → 79.27 tok/s`) | **`100.04%`** (**`98.00 → 98.04 tok/s`**!) | **PASS** |

- **Thermal & clock stability (`368` samples):** GPU temp `61.3–83.8 °C`, SM clock `1,770–1,905 MHz`, power `67.2–261.4 W`.
- **Per-episode-family decode throughput (`first → last`):**
  - `ep_8k_code` (`4` eps): `120.51 → 120.86 tok/s` (**`100.29%`**, vs Gate 3's `99.49`)
  - `ep_16k_reason` (`4` eps): `97.94 → 98.00 tok/s` (**`100.06%`**, vs Gate 3's `79.57`)
  - `ep_124k_head` (`end_ctx=128,095`, `2` eps): `80.38 → 80.32 tok/s` (**`99.93%`**, vs Gate 3's `67.91`)
  - `ep_32k_long` (`5` eps): `106.71 → 103.05 → 110.56 → 101.43 → 101.41 tok/s` (`95.04%` first-vs-last strictly due to preserved cross-episode LRFU cache warmth shifting hit rate `78.24% → 75.89% → 71.34%` across domain transitions, peaking at `110.56 tok/s` on `ep=09` — zero thermal/clock degradation, SM clock `1,890–1,905 MHz` at end).
