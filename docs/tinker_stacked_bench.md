# Stacked Bench — Slice E (`--spec-ngram`) + Slice F (`--kv-int8`) Composition Status

**Date:** 2026-12-21  
**Branch / Binary:** `tinker-bdef` / `phase3-king-engine` at `83e188f` (BENCH ONLY — zero code changes)  
**Container:** `models/cascade3_iq4nl_qcore_mambaq8.c3k` (`bg=1` promotions default)  
**Machine / GPU Window:** KING — RTX 3070 (`sm_86`, 8 GiB), Ryzen 7 7800X3D, 61 GiB DDR5. Clean GPU window verified before the run (`nvidia-smi`: `367 MiB / 8,192 MiB`, `0%` GPU util, `cascade-serve` stood down).

---

## 1. Status Finding — Stacked E+F (`--spec-ngram --kv-int8`) Blocked by Explicit Guard

Attempting to run both flags together on the merged `83e188f` binary fails immediately at initialization (verified live):

```text
Command: ./build/cascade_engine --bench models/cascade3_iq4nl_qcore_mambaq8.c3k \
  /tmp/opencode/phase3_bench_prompts/prompt_4k.bin --ctx 8192 --gen 256 \
  --chunk 512 --max-bg-promos 1 --spec-ngram --kv-int8
Output:  FATAL: CascadeEngine::init: --kv-int8 cannot currently be combined with --spec-ngram
```

- **Cause (`src/engine.cpp:92-94`, documented in `docs/tinker_sliceF_int8kv.md` §1):** Slice F intentionally left Slice E's `B = 5` batched verify kernels untouched (`kv_cache_append_batched_decode_bf16` and `gqa_flash_decode_batched_bf16` operate only on `f16`/`BF16` KV caches). No `kv_cache_append_batched_decode_q8_bf16` or `gqa_flash_decode_batched_q8_bf16` kernel exists yet.
- **Compliance:** Per "BENCH ONLY: no code changes. If anything looks defective, stop and report — do not fix," no code edits were made. All four stacked cells (`4k / 32k / 128k / 256k`) are reported as **BLOCKED (`mutual-exclusion guard`)** below.

---

## 2. Missing Cell Measured (`[measured]`): `256k` E-Only (`--spec-ngram` + `f16` KV)

Run solo in a clean GPU window matching the exact shape of `bench/tinker/sliceF_bench_256k_{off,on}.json` and `bench/tinker/sliceE_bench_256k_off.json`:

```text
./build/cascade_engine --bench models/cascade3_iq4nl_qcore_mambaq8.c3k \
  /tmp/opencode/phase3_bench_prompts/prompt_256k.bin \
  --ctx 262144 --gen 128 --chunk 512 --max-bg-promos 1 --spec-ngram \
  --out bench/tinker/stacked_e_only_256k.json
```

- **Decode (`[measured]`):** **`63.23 tok/s`** (`2.009 s / 127` steps = `15.82 ms/tok`), vs `f16` OFF `68.59 tok/s` (`sliceE_bench_256k_off.json`) / `68.44 tok/s` (`sliceF_bench_256k_off.json`) -> **`0.922×` (`-5.36 tok/s`)**.
- **Prefill (`[measured]`):** `1,615.5 tok/s` (`161.95 s / 261,627` tok).
- **VRAM / Cache (`[measured]`):** `state = 1,584.2 MiB`, `ws = 107.8 MiB`, `cache = 658` slots (`-2` vs `660`), `hit_rate = 57.16%` (`10,018 / 17,526`), `PCIe = 65.63 MB/tok`.
- **N-gram Speculation Stats (`[measured]`):** `rounds = 123`, `triggered = 6` (`4.9%`), **`draft accept = 4 / 24` (`16.7%`)**, `tok/round = 1.033`.
- **Losslessness (`[measured]`):** **`128 / 128` generated tokens 100% token-for-token identical** to both `sliceE_bench_256k_off.json` and `sliceF_bench_256k_off.json`.
- **Why `256k` E-only is `-5.36 tok/s` on `prompt_256k.bin`:** Unlike `prompt_32k.bin` (`86.1%` accept -> `144.21 tok/s`) and `prompt_128k.bin` (`75.8%` accept -> `100.90 tok/s`), `prompt_256k.bin`'s 128-token continuation barely matched trailing 6-grams (`6` triggers, `16.7%` acceptance -> `1.033 tok/round`, well below the `~3.2×` break-even at `256k`), so those `6` `B=5` verify rounds added `+153 ms` over `127` decode steps (`2.009 s` vs `1.856 s`).

---

## 3. Combined Matrix (`[measured]` on KING, RTX 3070 8 GiB, `bg=1`, `chunk=512`, `1` rep per artifact)

| Tier | Exact Shape (`prompt` / `ctx` / `gen` / `chunk` / `bg`) | C Baseline (`bba6eac`, legacy CPU)¹ | `83e188f` `f16` OFF (0-ULP GPU-exact CPU) | E-Only (`--spec-ngram`, `f16` KV) | F-Only (`--kv-int8`, spec OFF) | Stacked (`--spec-ngram --kv-int8`) |
|---|---|---:|---:|---:|---:|---|
| **`4k`** | `prompt_4k.bin` (`3,835` tok), `ctx=8192` (`4096` for C), `gen=256`, `chunk=512`, `bg=1` | `103.86 tok/s` (`ctx=4096`) | `101.08 tok/s` (`938` slots; `101.02` at `ctx=4096`) | **`100.12 tok/s`** (`0.991×`, `936` slots, trig `6.9%`, **acc `35.9%`** `23/64`, `1.099 tok/r`) | *(not run)* | **BLOCKED** (`CascadeEngine::init` guard) |
| **`32k`** | `prompt_32k.bin` (`32,251` tok), `ctx=36864` (`32768` for C), `gen=256`, `chunk=512`, `bg=1` | `91.95 tok/s` (`ctx=32768`) | `103.45 tok/s` (`907` slots) | **`144.21 tok/s`** (`1.394×`, `905` slots, trig `45.0%`, **acc `86.1%`** `155/180`, `2.550 tok/r`) | *(not run)* | **BLOCKED** (`CascadeEngine::init` guard) |
| **`128k`** | `prompt_128k.bin` (`130,554` tok), `ctx=131072`, `gen=256`, `chunk=512`, `bg=1` | `89.27 tok/s` | `90.19 tok/s` (`sliceE`) / `90.17 tok/s` (`sliceF`, `804` slots) | **`100.90 tok/s`** (`1.119×`, `802` slots, trig `20.3%`, **acc `75.8%`** `97/128`, `1.614 tok/r`) | **`90.92 tok/s`** (`1.008×`, `875` slots, `67.25%` hit vs `75.54%`) | **BLOCKED** (`CascadeEngine::init` guard) |
| **`256k`** | `prompt_256k.bin` (`261,627` tok), `ctx=262144`, `gen=128`, `chunk=512`, `bg=1` | `69.29 tok/s` | `68.59 tok/s` (`sliceE`) / `68.44 tok/s` (`sliceF`, `660` slots) | **`63.23 tok/s`** (`0.922×`, `658` slots, trig `4.9%`, **acc `16.7%`** `4/24`, `1.033 tok/r`, **`128/128` exact**) | **`78.19 tok/s`** (`1.142×`, `801` slots, `60.42%` hit vs `57.30%`) | **BLOCKED** (`CascadeEngine::init` guard) |

*(¹ Reference artifacts on disk: Slice C baseline from `docs/tinker_sliceC_prefill.md`; E-only `4k/32k/128k` from `bench/tinker/sliceE_bench_{4k,32k,128k}_{off,on}.json`; E-only `256k` from **`bench/tinker/stacked_e_only_256k.json`** (new); F-only `128k/256k` from `bench/tinker/sliceF_bench_{128k,256k}_{off,on}.json`.)*

---

## 4. What Enabling Stacked E+F Would Require (If Commissioned)

To lift the mutual-exclusion guard cleanly while keeping `f16` KV and Slice E `f16` verify 100% untouched:
1. Two isolated kernels in `kernels/attention.cu` (+ declarations in `kernels/kernels.h`):
   - `kv_cache_append_batched_decode_q8_bf16` (`B <= 5` quantize+append into `d_k_cache_q8`/`d_v_cache_q8` + FP16 scales)
   - `gqa_flash_decode_batched_q8_bf16` (3-stage `cp.async.cg` lookahead over `num_splits=69` matching `gqa_flash_decode_q8_splitk_kernel`'s exact 8-token-aligned split boundaries & `mma.m16n8k16` reduction order so `B=5` Q8 verify stays **0-ULP lossless** vs `5 × T=1` Q8 decode!)
2. Two `if (opts_.kv_int8)` dispatch branches in `src/engine.cpp` (`init_spec_graphs` & `decode_verify_batch_greedy`) and removal of the guard at `src/engine.cpp:92-94`.
3. Losslessness re-verification (`--spec-ngram --kv-int8` vs `--kv-int8` OFF on golden set + `128k/256k`) before benchmarking the 4 stacked cells.
