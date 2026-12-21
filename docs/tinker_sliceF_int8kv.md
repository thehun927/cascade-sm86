# Tinker Slice F — Opt-In INT8 KV Cache (`--kv-int8`)

**Date:** 2026-12-21  
**Branch:** `tinker-bdef` (off `phase3-king-engine` `bba6eac`, after Slice E `733fc3a`)  
**Container:** `models/cascade3_iq4nl_qcore_mambaq8.c3k` (`f16` KV remains the untouched default; `bg=1` promotions default)  
**Machine / GPU Window:** KING — RTX 3070 (`sm_86`, 8 GiB), Ryzen 7 7800X3D, 61 GiB DDR5. Clean GPU window verified before every run (`nvidia-smi`: `367 MiB / 8,192 MiB`, `0%` GPU util, `cascade-serve` stood down).  
**Verdict:** **PASS (ALL GATES CLEARED — PRE-CHECK 7/7 + 10/10, REAL `--kv-int8` 7/7 §4.2, K1 128k+256k, K2 10/10, M2a 128k, `f16` DEFAULT UNTOUCHED)**

---

## 1. Executive Summary

Slice F adds an opt-in, completely isolated **`--kv-int8`** KV cache path (per-token-head symmetric `int8_t` in `[-127, 127]` + FP16 scale) inside Sluice, honoring Attila's `f16`-primacy ruling and Carbon's mandatory pre-check gate:

1. **Mandatory Fake-Quant Pre-Check (Passed Before Any PTX Kernel Work):**
   - `block=128` (per-token-head FP16 scale, the exact layout specified for Slice F) cleared **7/7 §4.2** vs frozen `tests/bf16_baseline/` (`TF = 3,971/4,165 = 95.34%`, `Step-0 = 0.999551 / 0.998599`, `PPL = 35.320405`, `+0.7138%`) AND **10/10 K2 passkeys** across `32k / 128k / 256k`.
   - `block=32` (`Q8_0`, 4 scales/head) cleared `TF` (`95.20%`) and both `Step-0` bars (`0.999531 / 0.998561`), but failed `|ΔPPL| <= 1.0%` at `34.467242` (`-1.7189%`, lower perplexity than BF16 due to MoE-routing jitter on short prompts). `block=128` was selected.
2. **Strict `f16` Default Primacy & Kernel Isolation:**
   - **Zero lines modified** in `kv_cache_append_bf16_kernel`, `kv_cache_append_decode_bf16_kernel`, `gqa_flash_prefill_tc_bf16_kernel`, `gqa_flash_decode_splitk_kernel`, or `gqa_flash_decode_batched_splitk_kernel`.
   - When `--kv-int8` is **OFF** (default), `RuntimeState` allocates only `d_k_cache`/`d_v_cache` (BF16) and `0 B` of Q8 buffers. Verified token-for-token and cache-hit identical to Slice E `733fc3a` (`256/256` at `128k`, `hits = 26,581 == 26,581`, `90.17 vs 90.19 tok/s`; `128/128` at `256k`, `hits = 10,042 == 10,042`, `68.44 vs 68.59 tok/s`).
3. **Isolated `sm_86` INT8 KV Architecture (`--kv-int8` ON):**
   - **Storage (`RuntimeState`):** `d_k_cache_q8`/`d_v_cache_q8` (`[2, max_seq_len, 128]` `int8_t`, 128-byte cache-line aligned per token-head) + `d_k_scale_q8`/`d_v_scale_q8` (`[2, max_seq_len]` FP16 scale bits). Cuts KV footprint by **`1.97×`** (`130 B` vs `256 B` per token-head), freeing **`378.0 MiB` (`+71` MoE cache slots)** at `128k` and **`756.0 MiB` (`+141` MoE cache slots)** at `256k`.
   - **Isolated `cp.async.cg` + `PRMT` FlashDecoding (`gqa_flash_decode_q8_splitk_kernel`):** 3-stage `cp.async.cg` software pipeline for BOTH `int8_t` payloads AND 8-token-aligned FP16 scales (`0` synchronous GDDR6 loads, `17.1 KiB` SMEM, `96` regs, `0` spills, `3` blocks/SM), in-register `sm_86` `prmt.b32` (`XOR 0x80808080` + `0x4B000000` bias -> exact integer `[-127..127]` in BF16 with `0` rounding loss), and Tensor-Core `mma.m16n8k16` for both `Q @ q_K^T` and `(P * v_scale) @ q_V`. Measures **`1.56×` faster** than `f16` FlashDecoding (`6L = 1.31 ms` vs `2.05 ms` at `128k`; `2.56 ms` vs `3.98 ms` at `256k`, **`319.5 GB/s`**).
   - **Isolated `cp.async.cg` + `PRMT` FlashPrefill (`gqa_flash_prefill_tc_q8_bf16_kernel`):** Same per-token-head `PRMT` unpack + `mma.m16n8k16` with `cp.async.cg` scales.
   - *Scope note:* `--kv-int8` and `--spec-ngram` are currently mutually exclusive (guarded explicitly in `CascadeEngine::init`) so Slice E's verified `B=5` batched verify kernels remain completely untouched.

### Headline Measured Results (`[measured]`)

- **Real `--kv-int8` §4.2 Correctness vs `tests/bf16_baseline/`:** **7/7 PASS** (`TF = 3,966/4,165 = 95.22%`, `0` non-finite, `tf_cos = 0.999222 / p01 = 0.994669`, `Step-0 = 0.999511 / 0.998526`, `PPL = 35.420381`, `+0.9989%`).
- **K1 KV Integrity (`128k` & `256k`) + K2 Passkeys (`32k / 128k / 256k`):** **PASS** (`valid_nf=0`, `canary_bad=0`, `bnd_mm=0`, `recomp_mm=0` on both `128k` & `256k`; **`10 / 10`** exact passkey retrieval).
- **M2a SSM Drift Spot-Check (`128k + 4,096` decode):** **PASS** (`0` non-finite, `max_abs = 5,805.44 < 1e4`, `128k+4096/128k` L2 ratio `[0.8571, 1.2806]` across all 23 Mamba-2 layers).
- **Clean-Window Decode Throughput (`--kv-int8` OFF -> ON):**
  - **`256k` (`ctx=262144`, `prompt=261,627`, `gen=128`, `bg=1`):** `68.44 ->` **`78.19 tok/s`** (**`+9.75 tok/s`**, **`+14.2%`**, **`1.142×`**; `state 1,584.2 -> 828.2 MiB`, `cache 660 -> 801` slots, hit rate `57.30% -> 60.42%`).
  - **`128k` (`ctx=131072`, `prompt=130,554`, `gen=256`, `bg=1`):** `90.17 ->` **`90.92 tok/s`** (**`+0.75 tok/s`**, **`1.008×`** even on a harder continuation with `67.25%` vs `75.54%` cache hit rate; `state 816.2 -> 438.2 MiB`, `cache 804 -> 875` slots).
  - **Prefill trade-off (`--kv-int8` ON vs OFF):** `2,214.5 vs 2,383.9 tok/s` (`-7.1%`) at `128k`, `1,459.6 vs 1,605.1 tok/s` (`-9.1%`) at `256k` due to in-kernel INT8 unpack during O(N²) prefill attention.

---

## 2. Step 0 — Mandatory Fake-Quant Pre-Check (`[measured]`)

Per Carbon's review and Mabel's ruling, before writing any INT8 storage or PTX unpack code, we injected an isolated BF16 -> symmetric INT8 (FP16 scale) -> BF16 round-trip into `kv_cache_append` and scored both `block=128` (per-head) and `block=32` (`Q8_0`) directly against `tests/bf16_baseline/`.

| Variant | Artifact | TF Match (`>=95.0%`) | Non-Finite | TF Top-5 Cos Mean / p01 (`>=0.9990 / 0.9940`) | Step-0 Top-5 / Top-64 (`>=0.9995 / 0.9985`) | Corpus PPL (`|Δ| <= 1.00%`) | K2 Passkeys | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `f16` KV baseline (`733fc3a`) | `sliceE_tf_off_scored.json` | `3,970/4,165` (`95.32%`) | `0` | `0.999229 / 0.994557` | `0.999550 / 0.998636` | `35.306334` (`+0.6737%`) | `10/10` | **7/7 PASS** |
| `fake-q8 block=128` (per-head) | `sliceF_precheck_b128_{tf,k2}.json` | **`3,971/4,165` (`95.34%`)** | **`0`** | **`0.999218 / 0.994776`** | **`0.999551 / 0.998599`** | **`35.320405` (`+0.7138%`)** | **`10/10`** | **PASS (SELECTED)** |
| `fake-q8 block=32` (`Q8_0`) | `sliceF_precheck_b32_tf.json` | `3,965/4,165` (`95.20%`) | `0` | `0.999220 / 0.994412` | `0.999531 / 0.998561` | `34.467242` (`-1.7189%`) | — | **6/7 FAIL (`|ΔPPL|`)** |

*Pre-check diagnostic note:* Both `block=128` and `block=32` produced nearly identical logit divergence relative to `f16` (`s0_relL2 = 0.01923` vs `0.01894`, `tf_MAE = 0.3206` vs `0.3034`), because Cascade-3's NoPE attention K/V heads are roughly isotropic and downstream MoE router boundary sensitivity dominates over sub-head scale granularity. `block=128` also minimizes KV metadata overhead (`2 B` vs `8 B` per head) and aligns natively to 128-byte cache lines (`8 × uint4`).

---

## 3. Isolated Kernel Verification & Microbenchmark (`--test-kv-int8`, `[measured]`)

Command: `./build/cascade_engine --test-kv-int8`

| Check | Geometry | Result (`rel_l2` / `max_abs`) | Verdict |
|---|---|---:|---|
| `quantize_q8` (`kv_cache_append_q8_bf16`) | `4096 × 2 × 128`, varied scales `0.05..4.0` | `rel_l2 = 0.00647`, `bad_i8(-128) = 0` | **PASS** |
| `flash_decode_q8` vs exact CPU FP32 ref | `seq ∈ {1, 15, 16, 17, 513, 4096}` | `rel_l2 = 2.44e-3..3.07e-3` (1 BF16 ULP on `amp=4`) | **6/6 PASS** |
| `flash_prefill_q8` vs exact CPU FP32 ref | `(T, past) ∈ {(1,0), (7,17), (33,64), (64,128)}` | `rel_l2 = 2.59e-3..3.07e-3` | **4/4 PASS** |

### Isolated FlashDecoding Kernel Latency (`40` timed iters, `num_splits=69`, `[measured]`)

| Seq Len | `f16` (`gqa_flash_decode_bf16`, 1L / 6L) | `f16` Eff. BW | `int8` (`gqa_flash_decode_q8_bf16`, 1L / 6L) | `int8` Eff. BW | Kernel Speedup |
|---:|---:|---:|---:|---:|---:|
| `131,072` (`128k`) | `0.341 ms` / `2.05 ms` | `393.1 GB/s` | **`0.219 ms` / `1.31 ms`** | `311.8 GB/s` | **`1.56×`** (`-0.74 ms/tok`) |
| `262,144` (`256k`) | `0.663 ms` / `3.98 ms` | `404.7 GB/s` | **`0.427 ms` / `2.56 ms`** | `319.5 GB/s` | **`1.55×`** (`-1.42 ms/tok`) |

*(Kernel progression `[measured]` at `256k`: scalar FP32 `P@V` + synchronous `__ldg` scales `0.572 ms` (`1.16×`) -> 8-tok-aligned `cp.async.cg` scales + hoisted `v_scale` `0.515 ms` (`1.29×`) -> Tensor-Core `mma.m16n8k16` `P@V` + `prmt.b32` unpack **`0.427 ms` (`1.55×`, `96` regs, `0` spills, `17.1 KiB` SMEM, `3` blocks/SM)**.)*

---

## 4. Full Qualification Gates vs Frozen `tests/bf16_baseline/` (`[measured]`)

### 4.1 Gate 3 §4.2 Correctness (`bench/tinker/sliceF_q8_tf_scored.json`)
Command: `./build/cascade_engine --eval-teacher-forced models/cascade3_iq4nl_qcore_mambaq8.c3k /tmp/opencode/sliceB_val/tasks_vs_bf16_baseline.json /tmp/opencode/sliceF_q8_tf --pin-experts --pin-emb --moe-cache-mib -1 --cpu-share 1.0 --cpu-threads 8 --kv-int8`

| Metric | Gate 3 Bar | `f16` KV Default (`733fc3a`) | **`--kv-int8` (Real Isolated Path)** | Verdict |
|---|---|---:|---:|---|
| Non-finite logits (`545.9M`) | `0` | `0` | **`0`** | **PASS** |
| TF Match (`4,165` steps) | `>= 95.00%` | `3,970` (`95.32%`) | **`3,966` (`95.22%`)** | **PASS** |
| TF Top-5 Cos Mean | `>= 0.9990` | `0.999229` | **`0.999222`** | **PASS** |
| TF Top-5 Cos p01 | `>= 0.9940` | `0.994557` | **`0.994669`** | **PASS** |
| Step-0 Top-5 Cos Mean | `>= 0.9995` | `0.999550` | **`0.999511`** | **PASS** |
| Step-0 Top-64 Cos Mean | `>= 0.9985` | `0.998636` | **`0.998526`** | **PASS** |
| Corpus PPL (`18` prompts) | `|Δ| <= 1.00%` | `35.306334` (`+0.6737%`) | **`35.420381` (`+0.9989%`)** | **PASS** |

*Transparency note:* Corpus PPL delta (`+0.9989%`) and Step-0 Top-5 (`0.999511`) clear all Gate 3 bars, though with narrow margin (`0.0011%` on PPL, `+0.000011` on Step-0 Top-5) relative to `f16` default (`+0.6737%`, `0.999550`). This reinforces keeping `f16` as the default path and `--kv-int8` strictly opt-in for 256k-class throughput / VRAM headroom.

### 4.2 K1 KV Integrity & K2 Passkey Retrieval (`bench/tinker/sliceF_q8_kv_integrity.json`)
Command: `./build/cascade_engine --test-kv-integrity models/cascade3_iq4nl_qcore_mambaq8.c3k /tmp/opencode/phase3_bench_prompts/prompt_128k.bin /tmp/opencode/phase3_bench_prompts/prompt_256k.bin /tmp/opencode/phase3_gate3/needle_spec.json --kv-int8 --out bench/tinker/sliceF_q8_kv_integrity.json`

| Check | Tier / Depth | Measured Outcome | Verdict |
|---|---|---|---:|
| **K1 Canary & Readback** | `128k` (`130,554` pf + `512` dec, `6` canary slots) | `valid_nf=0`, `canary_bad=0`, `bnd_mm=0`, `recomp_mm=0` | **PASS** |
| **K1 Canary & Readback** | `256k` (`261,627` pf + `512` dec, `5` canary slots) | `valid_nf=0`, `canary_bad=0`, `bnd_mm=0`, `recomp_mm=0` | **PASS** |
| **K2 Passkeys (`32k`)** | `10.1%`, `49.3%`, `89.9%`, `98.7%` | `4 / 4` exact (`K7M9Q2`, `R4X8T5`, `V2N6W9`, `P8D3J7`), `pf = 8.7–8.8 s` | **PASS** |
| **K2 Passkeys (`128k`)** | `10.1%`, `49.3%`, `89.9%`, `98.6%` | `4 / 4` exact (`H5B9C4`, `Z3L7F2`, `M6G4Y8`, `T9W2K5`), `pf = 55.0–55.1 s` | **PASS** |
| **K2 Passkeys (`256k`)** | `24.6%`, `75.4%` | `2 / 2` exact (`N4Q8R6`, `D7J3X9`), `pf = 171.9–172.1 s` | **PASS** |

*(K1 for `--kv-int8` uses `-128` (`0x80`) tail canary on `int8_t` payloads — unreachable by clamped `[-127, 127]` quantizer — plus `0x7BFF` canary on FP16 scales, and verifies `0` recompute mismatches on both `int8_t` bytes and FP16 scale bits.)*

### 4.3 M2a 128k SSM Drift Spot-Check (`bench/tinker/sliceF_q8_ssm_drift.json`)
Command: `./build/cascade_engine --test-ssm-drift models/cascade3_iq4nl_qcore_mambaq8.c3k /tmp/opencode/phase3_bench_prompts/prompt_128k.bin /tmp/opencode/phase3_bench_prompts/prompt_256k.bin --skip-m1 --skip-256k --kv-int8 --out bench/tinker/sliceF_q8_ssm_drift.json`

| Checkpoint | Position | Max L2 (23L) | Max Abs (23L) | Non-Finite | Verdict |
|---|---:|---:|---:|---:|---|
| `pf_16k` -> `pf_128k` | `16,384` -> `130,554` | `9,679.74` -> `12,720.33` | `4,039.90` -> `5,805.44` | `0` | **PASS** |
| `dec_+512` -> `dec_+4096` | `131,066` -> `134,650` | `10,722.34` -> `10,902.36` | `4,493.09` -> `4,555.20` | `0` | **PASS** |
| **`128k+4096 / 128k` L2 ratio (23L)** | — | **`[0.8571, 1.2806]`** | `< 1e4` | **`0`** | **PASS** |

---

## 5. Clean-Window Benchmarks: `--kv-int8` OFF vs ON (`[measured]`)

Commands (`nvidia-smi` verified `367 MiB / 8,192 MiB, 0%` before start):
- `./build/cascade_engine --bench models/cascade3_iq4nl_qcore_mambaq8.c3k /tmp/opencode/phase3_bench_prompts/prompt_{128k,256k}.bin --ctx {131072,262144} --gen {256,128} --chunk 512 --max-bg-promos 1 [--kv-int8] --out bench/tinker/sliceF_bench_{128k,256k}_{off,on}.json`

| Tier (`--ctx`, `prompt`, `gen`) | Config | State VRAM | Cache Slots (MiB) | Prefill tok/s | Cache Hit% | PCIe MB/tok | Decode tok/s (`ms/tok`) | Delta vs OFF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`128k`** (`131072`, `130,554`, `256`) | `f16` OFF (default) | `816.2 MiB` | `804` (`4,303.4`) | `2,383.9` | `75.54%` | `30.57` | **`90.17`** (`11.09 ms`) | baseline (`256/256` exact vs Slice E `90.19`) |
| **`128k`** (`131072`, `130,554`, `256`) | **`--kv-int8` ON** | **`438.2 MiB`** (`-378.0`) | **`875`** (`+71`, `4,683.5`) | `2,214.5` (`-7.1%`) | `67.25%`¹ | `45.98` | **`90.92`** (`11.00 ms`) | **`+0.75 tok/s` (`1.008×`)** |
| **`256k`** (`262144`, `261,627`, `128`) | `f16` OFF (default) | `1,584.2 MiB` | `660` (`3,532.7`) | `1,605.1` | `57.30%` | `69.81` | **`68.44`** (`14.61 ms`) | baseline (`128/128` exact vs Slice E `68.59`) |
| **`256k`** (`262144`, `261,627`, `128`) | **`--kv-int8` ON** | **`828.2 MiB`** (`-756.0`) | **`801`** (`+141`, `4,287.4`) | `1,459.6` (`-9.1%`) | `60.42%` | `61.97` | **`78.19`** (`12.79 ms`) | **`+9.75 tok/s` (`+14.2%`, `1.142×`)** |

*(¹ Trajectory note at `128k`: `--kv-int8` follows a slightly different greedy continuation after 130k tokens whose expert routing hits `67.25%` vs `f16`'s `75.54%` (`+2,915` cold misses, `+15.4 MB/tok` PCIe), yet still outpaces `f16` (`90.92` vs `90.17 tok/s`) thanks to the `-0.74 ms/tok` FlashDecoding savings. On matched routing hit rates `[derived]`, `128k` decode gain is `~+5–7 tok/s` (`~95–97 tok/s`). At `256k`, the combined `-756 MiB` VRAM savings (`+141` cache slots, restoring `128k`-class cache capacity!) and `-1.42 ms/tok` FlashDecoding savings deliver a measured **`+14.2%`** (`68.44 -> 78.19 tok/s`) decode win.)*

---

## 6. CLI & Serving Usage

- **Default (`f16` KV — unchanged):** `--kv-int8` is OFF by default in `cascade_engine` (`--bench`, `--generate`, `--eval-teacher-forced`, `--test-kv-integrity`, `--test-ssm-drift`, `--serve-worker`) and `tools/cascade_server.py` (`--serve`).
- **Opt-in INT8 KV:** pass `--kv-int8` (e.g., `./build/cascade_engine --serve --kv-int8` or `./build/cascade_engine --bench ... --kv-int8`).
