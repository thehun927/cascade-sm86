# Tinker Slice E — In-Engine N-Gram Speculative Decoding (`--spec-ngram`)

**Date:** 2026-12-21  
**Branch:** `tinker-bdef` (off `phase3-king-engine` `bba6eac`, after Slice B park `b3ddf0a`)  
**Container:** `models/cascade3_iq4nl_qcore_mambaq8.c3k` (`f16` KV default, `bg=1` promotions default)  
**Machine / GPU Window:** KING — RTX 3070 (`sm_86`, 8 GiB), Ryzen 7 7800X3D, 61 GiB DDR5. Clean GPU window verified before every run (`nvidia-smi`: `367 MiB / 8,192 MiB`, `0%` GPU util, `cascade-serve` stood down).  
**Verdict:** **PASS (ALL GATES CLEARED — 100% TOKEN-FOR-TOKEN LOSSLESS)**

---

## 1. Executive Summary

Slice E implements opt-in, zero-training, lossless in-engine n-gram/prompt-lookup speculative decoding (`--spec-ngram`, default **OFF**) inside Sluice, honoring both of Carbon's hard design invariants:

1. **Invariant (a) — Identical Per-Row FP32 Reduction Order (No cuBLAS GEMM verify):** Every `B = 5` batched verify kernel (`Q8_0` Mamba `in_proj + dt[64]`, `Q8_0` Mamba `out_proj + res`, `Q8_0` `lm_head -> FP32`, `IQ4_NL` shared/attention/multi-expert, FP32 MoE router, Mamba-2 `conv1d`/`ssm_scan`, Split-K Batched FlashDecoding `num_splits=69`, MoE combine, and argmax) extends our `T = 1` kernels across `B = 5` rows reading each weight/KV row **ONCE** while preserving **literal `0.000e+00` (0-ULP)** bit-exact parity vs `5 × T=1`.
2. **Invariant (b) — Lazy Spec Allocation + Read-Only Verify Cache + Measured `T_verify(5)/T_verify(1)`:**
   - `--spec-ngram OFF` allocates **`0 B`** of speculative scratch and `0` speculative graphs (`0` cache slots lost: `943 / 907 / 804 / 660` slots at `4k / 32k / 128k / 256k`).
   - `--spec-ngram ON` lazily allocates only **`~8.0 MiB`** (`-2` cache slots total — using zero-copy **ReplaySSM** `[23, 5, 10304]` `2.26 MiB` instead of a `50.5 MiB` Mamba state snapshot!).
   - `ExpertCache` stays strictly **READ-ONLY** during `B = 5` verify (`peek_slot()` only; misses bypass via 2-slot ping-pong `d_exp_iq4_slab_[0..1]` + batched AVX-512 CPU workers); LRFU decay, hit accounting, and `bg` promotions commit **only** for the `a ∈ {1..5}` accepted tokens.
   - **Measured `T_verify(5) / T_verify(1)` directly on Sluice (`[measured]`):** `2.288×` at `4k`, `2.420×` at `32k`, and **`2.930×` at `128k`** (vs stock llama.cpp's `2.24×` — higher ratio on Sluice because Sluice's `T(1)` is already much faster at `11.23 ms`, shrinking the fixed dense floor relative to cold DDR5 expert-union misses).

### Headline Results (`[measured]`)

- **Hard Gate — Token-for-Token Losslessness:**
  - **20/20 golden prompts (`tests/golden_prompts.json`, greedy `temperature=0.0`, `ctx=16384`):** **`4,166 / 4,166` generated tokens 100% TOKEN-FOR-TOKEN IDENTICAL** (`OFF` vs `ON`).
  - **Long-context `4k / 32k / 128k` (`256` tokens each):** **`768 / 768` generated tokens (`256/256`, `256/256`, `256/256`) 100% TOKEN-FOR-TOKEN IDENTICAL** (`OFF` vs `ON`).
  - **Total verified lossless tokens:** **`4,934 / 4,934` (`0` divergences)**.
- **§4.2 Correctness vs Frozen `tests/bf16_baseline/` (`--cpu-share 1.0` & `--cpu-share 0.0`):**
  - **7/7 PASS** (`TF 3,970/4,165 = 95.32% >= 95.0%`, `0` non-finite, `tf_cos = 0.999229 / p01 = 0.994557`, `Step-0 = 0.999550 / 0.998636`, `corpus PPL = 35.306334`, `+0.6737%`).
  - **Bonus engine-wide determinism win:** Aligning `CpuIq4WorkerPool` (`src/cpu_iq4_worker.cpp`) via AVX-512 VBMI (`vpermb` + `vpmovsxbd`) to GPU `iq4_nl_2row_warp_reduce_l1`'s exact 4-word + 32-lane warp reduction tree made hybrid `--cpu-share 1.0` **literal `0.000000e+00` (0-ULP) bit-identical to 100%-GPU `--cpu-share 0.0` across all `4,165 / 4,165` teacher-forced steps**!
- **Measured Workload Speedups (`--spec-ngram` OFF -> ON, `[measured]`):**
  - **`128k` document summarization (`prompt_128k.bin`, `130,554` tok, `ctx=131072`):** `90.19 ->` **`100.90 tok/s`** (**`1.119×`**, `+10.71 tok/s`, crossing 100 tok/s at 128k context; `75.8%` draft accept, `1.614 tok/round`, evictions `-34%`).
  - **`32k` archive (`prompt_32k.bin`, `32,251` tok, `ctx=36864`):** `103.45 ->` **`144.21 tok/s`** (**`1.394×`**, `+40.76 tok/s`; `86.1%` accept, `2.550 tok/round`).
  - **`code_03_git_diff` (golden):** `105.48 ->` **`124.72 tok/s`** (**`1.182×`**, `62.0%` accept, `1.69 tok/round`).
  - **`raw_03_mamba_multichunk` (golden):** `106.05 ->` **`146.16 tok/s`** (**`1.378×`**, `82.2%` accept, `1.96 tok/round`).
  - **`state_02_arithmetic_think` (golden):** `109.11 ->` **`123.55 tok/s`** (**`1.132×`**, `58.1%` accept, `1.48 tok/round`).
  - **Neutral chat controls (`chat_01_instruct_short`, `chat_03_multiturn_instruct`, `chat_02_think_logic`):** `103.64 -> 103.77` (`1.001×`), `102.34 -> 102.51` (`1.002×`), `108.94 -> 110.56` (`1.015×`) — zero regression!
  - **20-prompt golden corpus aggregate decode wall:** `39.52 s -> 36.52 s` (**`1.082×`** overall).

---

## 2. Architecture & Root-Cause Engineering Notes

### 2.1 Why Two Subtle 1-ULP Sources Had to Be Eliminated for True 20/20 Losslessness
During bring-up on the 20-prompt golden set, our initial build achieved `13/20` exact and immediately isolated two exact 1-ULP sources — zero bugs in `NgramDrafter`, ReplaySSM, or MoE batching:

1. **Split-K Attention Boundary Shift (`num_splits=46` vs `69`, `past_len+B` vs `past_len+b+1`):**
   - Initially `gqa_flash_decode_batched_splitk_kernel` used `46` splits over `[0, past_len+5)`, producing `20,477 / 20,480` exact BF16 elements (`max_abs = 6.104e-05`), which flipped `6/7` long prompts even with `--cpu-share 0.0`.
   - **Fix (`kernels/attention.cu`):** Switched to `num_splits = 69` with a 3-stage `cp.async.cg` lookahead ring over `[j_min, j_max)` (`j_min = ((past_len+1)*s)/69`, `j_max = ((past_len+5)*(s+1))/69`) where each warp `b ∈ 0..4` indexes its exact `T=1` window `[j_start_b, j_end_b)` (`off_b = j_start_b - j_min ∈ [0..4]`) across `(s_k[st0], s_k[st1])` and `(s_v[st0], s_v[st1])` while still reading KV **ONCE** from GDDR6.
   - **Result:** `flash_dec_B5_512` jumped to **`20,480 / 20,480` (`max_abs = 0.000e+00`)**, and `--cpu-share 0.0` jumped immediately to **`7/7` (100% exact)**.
2. **Legacy 16-Lane AVX-512 CPU IQ4 vs 32-Lane GPU Warp IQ4 (`1–2 / 2688` BF16 1-ULP diff):**
   - Pre-E `cpu_iq4_worker.cpp` accumulated IQ4_NL blocks in 16 AVX-512 lanes (`rel_l2 = 1.68e-6` vs GPU `iq4_nl_2row_warp_reduce_l1`). Because read-only verify + `-2` cache slots change which experts hit VRAM (GPU) vs miss to host (CPU), that `1.68e-6` CPU-vs-GPU mismatch flipped `6/20` long greedy runs at `--cpu-share 1.0`.
   - **Fix (`src/cpu_iq4_worker.{h,cpp}`):** Implemented 4-block (`64 B` cache-line) AVX-512 VBMI (`vpermb` + `vpmovsxbd`) IQ4_NL kernels (`iq4_nl_dot_2rows_gpu_exact_avx512` and batched `iq4_nl_dot_2rows_m_gpu_exact_avx512<M>`) matching GPU's exact 4-word `((s0+s1)+s2)+s3` + 32-lane warp butterfly tree (`--test-cpu-iq4 8`: **`9/9` experts `2,688 / 2,688` exact, `rel_l2 = 0.00e+00`**, `67.7 GB/s > 61.3 GB/s` cold DDR5 wall).
   - **Result:** `--cpu-share 1.0` matches 100%-GPU `--cpu-share 0.0` at **`4,165 / 4,165` TF steps (`max_logit_diff = 0.000000e+00`)**, and `--spec-ngram` ON vs OFF jumped to **`20 / 20` (`4,166 / 4,166` tokens)** + **`4k/32k/128k` (`768 / 768` tokens)** exact!
   - *Transparent baseline note:* Because pre-E `bba6eac` at `--cpu-share 1.0` carried that legacy `1.68e-6` CPU-vs-GPU discrepancy, pre-E `--cpu-share 1.0` scored `3,976/4,165` on TF while canonical 100%-GPU `--cpu-share 0.0` scores `3,970/4,165` (`95.32%`, identical `PPL = 35.306334` and `Step-0 = 0.999550 / 0.998636`). With 0-ULP CPU-GPU alignment, both `--cpu-share 0.0` and `--cpu-share 1.0` now deterministically produce the exact canonical GPU math (`3,970/4,165`, `7/7 §4.2 PASS`) independent of cache slot count or context length.

### 2.2 ReplaySSM Zero-Copy Rollback & Read-Only MoE Verify
- **Mamba-2 (`kernels/mamba2.cu`):** Templated `mamba2_conv1d_silu_k4_kernel<WRITE_STATE, WRITE_Y>` and `mamba2_ssm_scan_f32_d128_kernel<WRITE_STATE, WRITE_Y>` (existing `T=1` & prefill paths instantiate `<true, true>` untouched). During verify, `in_proj` writes into `d_spec_in_proj_[23][5][10304]` (`2.26 MiB`), and `conv1d`/`ssm_scan` execute `<false, true>` reading committed FP32 state read-only. On commit of `a ∈ {1..5}` accepted tokens, pre-captured `spec_mamba_commit_exec_[a - 1]` runs `<true, true>` `conv1d(T=a)` + `<true, false>` `ssm_scan(T=a)` in **`0.656 ms`** total across all 23 layers (`L0_ssm_diff = 0.00e+00`, saving `48 MiB` / `9` cache slots vs a full state snapshot!).
- **MoE Expert-Union Batching (`src/engine.cpp`, `kernels/iq4_nl.cu`, `src/cpu_iq4_worker.cpp`):** Deduplicates all `B × 6 = 30` routed `(token, slot)` pairs into `U <= 30` unique experts. VRAM hits run in ONE `gemv_iq4_nl_multi_batched_bf16` up+relu2 and ONE down launch reading each cached slab once; misses split between double-buffered GPU bypass (`d_exp_iq4_slab_[0..1]`, read-only wrt `ExpertCache`) and `CpuIq4WorkerPool::submit_batched()` reading each missed DDR5 slab once across its `m ∈ [1..5]` active tokens.
- **N-Gram Drafter (`NgramDrafter` in `src/engine.{h,cpp}`):** Linked-list 4-gram recency hash table (`2^19` buckets = `2 MiB` host RAM, `0 B` VRAM, allocated only inside `generate()`/`--bench` when `--spec-ngram` is enabled). Searches longest exact trailing match up to `16` tokens with `min_n = 4` (`ctx < 16384`) or `min_n = 6` (`ctx >= 16384`, overridable via `--spec-ngram-n N`) and proposes `k = 4` draft tokens (`B = 5`); falls back to untouched `T = 1` `decode_step_greedy` when no match exists.

---

## 3. Verification & Gate Evidence (`[measured]`)

### 3.1 Unit Kernel & ReplaySSM Parity (`--test-spec-verify`, `--test-cpu-iq4`)
Command: `./build/cascade_engine --test-spec-verify models/cascade3_iq4nl_qcore_mambaq8.c3k`

| Check | Exact Elements | `max_abs` | Verdict |
|---|---:|---:|---|
| `q8_mamba_in+dt` (`B=5` vs `5×T=1`) | `51,520 / 51,520` | `0.000e+00` | **PASS** |
| `q8_mamba_out+res` (`B=5` vs `5×T=1`) | `13,440 / 13,440` | `0.000e+00` | **PASS** |
| `q8_lm_head_f32` (`B=5` vs `5×T=1`) | `655,360 / 655,360` | `0.000e+00` | **PASS** |
| `iq4_shared_up` (`B=5` vs `5×T=1`) | `18,560 / 18,560` | `0.000e+00` | **PASS** |
| `router_f32w` (`B=5` vs `5×T=1`) | `640 / 640` | `0.000e+00` | **PASS** |
| `iq4_attn_o+res` (`B=5` vs `5×T=1`) | `13,440 / 13,440` | `0.000e+00` | **PASS** |
| `flash_dec_B5_512` (`69` splits vs `5×T=1`) | `20,480 / 20,480` | `0.000e+00` | **PASS** |
| `cpu-iq4` (`--test-cpu-iq4 8`, 9 experts vs GPU) | `9× 2,688 / 2,688` | `0.000e+00` (`67.7 GB/s`) | **PASS** |
| Full 52L `partial(a=2) + full(a=5) + 7×T1` | `15 / 15` tokens | `L0_ssm_diff = 0.00e+00` | **PASS** |

### 3.2 Gate 3 §4.2 Correctness vs Frozen `tests/bf16_baseline/` (`bench/tinker/sliceE_tf_off_scored.json`)
Commands:
- `./build/cascade_engine --eval-teacher-forced models/cascade3_iq4nl_qcore_mambaq8.c3k $SLUICE_WORK_DIR/sliceB_val/tasks_vs_bf16_baseline.json $SLUICE_WORK_DIR/sliceE_tf_off --pin-experts --pin-emb --moe-cache-mib -1 --cpu-share 1.0 --cpu-threads 8`
- `./build/cascade_engine --eval-teacher-forced models/cascade3_iq4nl_qcore_mambaq8.c3k $SLUICE_WORK_DIR/sliceB_val/tasks_vs_bf16_baseline.json $SLUICE_WORK_DIR/sliceE_tf_gpu0 --pin-experts --pin-emb --moe-cache-mib -1 --cpu-share 0.0 --cpu-threads 8`

| Metric | Gate 3 Bar | Slice C (`bba6eac`, legacy CPU) | Slice E Flag-OFF (`--cpu-share 1.0`) | Slice E Flag-OFF (`--cpu-share 0.0`) | Verdict |
|---|---|---:|---:|---:|---|
| Non-finite logits (`545.9M`) | `0` | `0` | **`0`** | **`0`** | **PASS** |
| TF Match (`4,165` steps) | `>= 95.00%` | `3,976` (`95.46%`) | **`3,970` (`95.32%`)** | **`3,970` (`95.32%`)** | **PASS** |
| TF Top-5 Cos Mean / p01 | `>= 0.9990 / 0.9940` | `0.999234 / 0.994742` | **`0.999229 / 0.994557`** | **`0.999229 / 0.994557`** | **PASS** |
| Step-0 Top-5 / Top-64 Cos | `>= 0.9995 / 0.9985` | `0.999550 / 0.998636` | **`0.999550 / 0.998636`** | **`0.999550 / 0.998636`** | **PASS** |
| Corpus PPL (`18` prompts) | `|Δ| <= 1.00%` | `35.306334` (`+0.6737%`) | **`35.306334` (`+0.6737%`)** | **`35.306334` (`+0.6737%`)** | **PASS** |
| CPU+GPU vs 100%-GPU Diff | — | `1.68e-6` / step-5 router flip | **`0.000000e+00` (`4,165/4,165` exact)** | reference | **0-ULP** |

### 3.3 Measured `T_verify(5) / T_verify(1)` on Sluice (`[measured]`, `30` iters each)
Commands: `./build/cascade_engine --test-spec-verify models/cascade3_iq4nl_qcore_mambaq8.c3k --prompt $SLUICE_BENCH_PROMPTS_DIR/prompt_{4k,32k,128k}.bin --ctx {8192,36864,131072} --iters 30`

| Context Tier (`--ctx`) | Prompt Tokens | Cache Slots (ON) | `T_verify(1)` | `T_verify(5)` | ReplaySSM Commit (`a=3`) | Total `B=5` Round | **`T_verify(5)/T_verify(1)`** | Break-Even `E[tok]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`4k`** (`8192`) | `3,835` | `936` | `9.524 ms` | `21.132 ms` | `0.656 ms` | `21.788 ms` | **`2.288×`** | `2.288` |
| **`32k`** (`36864`) | `32,251` | `905` | `10.941 ms` | `25.812 ms` | `0.661 ms` | `26.473 ms` | **`2.420×`** | `2.420` |
| **`128k`** (`131072`) | `130,554` | `802` | `11.227 ms` | `32.241 ms` | `0.656 ms` | `32.897 ms` | **`2.930×`** | `2.930` |

---

## 4. Clean-Window Benchmarks & Acceptance Rates (`[measured]`)

### 4.1 Long-Context Benchmarks (`--bench`, `chunk=512`, `bg=1`, `f16` KV, `bench/tinker/sliceE_bench_*.json`)

| Tier (`--ctx`, `prompt`, `gen`) | Flag-OFF Slots / Hit% / Decode | Flag-ON Slots / Hit% / Decode | Speedup | Trigger% | Draft Accept | `tok/round` | Token Parity |
|---|---|---|---:|---:|---:|---:|---|
| **`4k`** (`4096`, `3,835`, `256`) | `943` / `66.70%` / `101.02 tok/s`¹ | — | — | — | — | — | — |
| **`4k`** (`8192`, `3,835`, `256`) | `938` / `66.54%` / `101.08 tok/s` | `936` / `65.67%` / `100.12 tok/s` | `0.991×` | `6.9%` | `23/64` (`35.9%`) | `1.099` | **`256/256` EXACT** |
| **`32k`** (`36864`, `32,251`, `256`) | `907` / `75.71%` / **`103.45 tok/s`** | `905` / `69.07%` / **`144.21 tok/s`** | **`1.394×`** (`+40.76`) | `45.0%` | `155/180` (`86.1%`) | **`2.550`** | **`256/256` EXACT** |
| **`128k`** (`131072`, `130,554`, `256`) | `804` / `75.54%` / **`90.19 tok/s`** | `802` / `73.21%` / **`100.90 tok/s`** | **`1.119×`** (`+10.71`) | `20.3%` | `97/128` (`75.8%`) | **`1.614`** | **`256/256` EXACT** |
| **`256k`** (`262144`, `261,627`, `128`) | `660` / `57.30%` / `68.59 tok/s` | — | — | — | — | — | — |

*(¹ Trajectory note: at `4k` `ctx=4096`, the canonical GPU-exact token trajectory happens to exhibit `66.70%` cache hit rate vs legacy CPU-rounding's `69.15%` in Slice C [`103.86 tok/s`]; conversely at `32k` the canonical trajectory exhibits `75.71%` hit rate vs Slice C's `59.56%` [`103.45` vs `91.95 tok/s`], and at `128k` `90.19 tok/s` beats Slice C's `89.27 tok/s` / `88.80` floor.)*

### 4.2 Full 20-Prompt Golden Set (`--generate`, `ctx=16384`, `temperature=0.0`, `bench/tinker/sliceE_golden_{off,on}.json`)

| Prompt ID | Prompt | Gen | OFF (`tok/s`) | ON (`tok/s`) | Speedup | Trigger% | Accept% | `tok/r` | Token Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `raw_01_micro` | 6 | 83 | 99.36 | **122.73** | **1.235×** | 12.7% | 96.4% | 1.49 | **EXACT** |
| `raw_02_code_cont` | 37 | 440 | 100.44 | **112.51** | **1.120×** | 9.1% | 79.8% | 1.29 | **EXACT** |
| `raw_03_mamba_multichunk` | 210 | 512 | 106.05 | **146.16** | **1.378×** | 29.1% | 82.2% | 1.96 | **EXACT** |
| `chat_01_instruct_short` *(control)* | 40 | 83 | 103.64 | **103.77** | **1.001×** | 0.0% | 0.0% | 1.00 | **EXACT** |
| `chat_02_think_logic` *(control)* | 67 | 512 | 108.94 | **110.56** | **1.015×** | 13.8% | 39.2% | 1.22 | **EXACT** |
| `chat_03_multiturn_instruct` *(control)* | 87 | 28 | 102.34 | **102.51** | **1.002×** | 0.0% | 0.0% | 1.00 | **EXACT** |
| `chat_04_json_structured` | 79 | 33 | 103.99 | 101.10 | 0.972× | 6.7% | 25.0% | 1.07 | **EXACT** |
| `chat_05_tool_call` | 381 | 52 | 103.96 | 103.10 | 0.992× | 20.0% | 34.4% | 1.27 | **EXACT** |
| `code_01_python_bugfix` | 89 | 271 | 97.27 | **99.75** | **1.025×** | 6.2% | 48.3% | 1.12 | **EXACT** |
| `code_02_cuda_sm86` | 62 | 71 | 101.71 | **104.92** | **1.032×** | 4.8% | 58.3% | 1.11 | **EXACT** |
| **`code_03_git_diff`** *(headline)* | 118 | 141 | 105.48 | **124.72** | **1.182×** | 27.7% | 62.0% | 1.69 | **EXACT** |
| `code_04_think_algo` | 50 | 512 | 104.08 | 100.93 | 0.970× | 6.0% | 22.4% | 1.05 | **EXACT** |
| `term_01_systemd_debug` | 76 | 74 | 104.30 | **106.80** | **1.024×** | 7.8% | 45.0% | 1.14 | **EXACT** |
| `term_02_bash_pipeline` | 53 | 43 | 101.54 | **102.18** | **1.006×** | 0.0% | 0.0% | 1.00 | **EXACT** |
| `term_03_git_recovery` | 66 | 256 | 102.15 | 101.02 | 0.989× | 1.6% | 12.5% | 1.01 | **EXACT** |
| `state_01_registers` | 155 | 414 | 111.35 | **121.44** | **1.091×** | 25.4% | 51.1% | 1.52 | **EXACT** |
| `state_02_arithmetic_think` | 84 | 512 | 109.11 | **123.55** | **1.132×** | 20.5% | 58.1% | 1.48 | **EXACT** |
| `state_03_kv_mutations` | 85 | 38 | 100.65 | **101.21** | **1.006×** | 0.0% | 0.0% | 1.00 | **EXACT** |
| `long_01_needle_2k` | 2466 | 31 | 98.34 | **106.21** | **1.080×** | 13.0% | 58.3% | 1.30 | **EXACT** |
| `long_02_needle_8k` | 9888 | 60 | 100.12 | 97.21 | 0.971× | 19.6% | 36.1% | 1.28 | **EXACT** |
| **ALL 20 PROMPTS TOTAL** | — | **4,166** | `39.52 s` | **`36.52 s`** | **`1.082×`** | — | — | — | **20/20 (4,166/4,166)** |

---

## 5. Files Changed & CLI Usage

- **Batched `B<=5` 0-ULP Verify Kernels:** `kernels/kernels.h`, `kernels/iq4_nl.cu`, `kernels/linear.cu`, `kernels/mamba2.cu`, `kernels/attention.cu`, `kernels/moe.cu`, `kernels/rmsnorm.cu`.
- **0-ULP GPU-Exact AVX-512 VBMI CPU IQ4 Worker + Batched Miss Path:** `src/cpu_iq4_worker.h`, `src/cpu_iq4_worker.cpp`.
- **Lazy Spec Buffers, `B=5` Verify & ReplaySSM Commit Graphs, Read-Only MoE Verify, `NgramDrafter`:** `src/engine.h`, `src/engine.cpp`.
- **CLI / Server Opt-In Flag (`--spec-ngram`, `--spec-ngram-n N`, default OFF):** `src/main.cpp` (`--bench`, `--test-spec-verify`), `src/server_worker.cpp` (`--generate`, `--serve-worker`), `tools/cascade_server.py` (`--serve`).
- **Scoring & Artifacts:** `bench/tinker/score_tf_vs_bf16.py`, `bench/tinker/sliceE_tf_off_scored.json`, `bench/tinker/sliceE_golden_{off,on}.json`, `bench/tinker/sliceE_bench_{4k,32k,128k}_{off,on}.json`, `bench/tinker/sliceE_bench_{4k_ctx4096,256k}_off.json`.
