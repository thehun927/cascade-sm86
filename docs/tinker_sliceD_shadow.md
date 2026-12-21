# Tinker Slice D — Dual-Resolution Host Shadow (`Q3_NL` VNNI) — PARKED ON QUALITY PRE-CHECK

**Date:** 2026-12-21  
**Branch:** `tinker-bdef` (off `phase3-king-engine` `bba6eac`, after Slice E `733fc3a` and Slice F `d82fc22`)  
**Container:** `models/cascade3_iq4nl_qcore_mambaq8.c3k` (`f16` KV default, `bg=1` promotions default)  
**Machine / GPU Window:** KING — RTX 3070 (`sm_86`, 8 GiB), Ryzen 7 7800X3D (`AVX-512F/BW/VL/VBMI/VNNI`), 61 GiB DDR5. Clean GPU window (`367 MiB / 8,192 MiB`, `0%` GPU util, `cascade-serve` stood down).  
**Verdict:** **PARKED — FAILED MANDATORY §4.2 QUALITY PRE-CHECK (`tf_top5_cos_p01 < 0.9940` AT BOTH CACHE GEOMETRIES; ZERO VNNI KERNEL-TUNING HOURS BURNED)**

---

## 1. Executive Summary & Ruling Compliance

Per Carbon's review and Mabel's Dec 21 ~06:47 EST ruling:
> *"SLICE D — when reached, it starts with the quality pre-check, not the build: prototype the VNNI Q8_0-activation math and run §4.2 at BOTH cache geometries (`--moe-cache-mib -1` and 4230 MiB / 791 slots). The archived Q3 shadow probe already fails p01 (0.993727 < 0.9940) — if the pre-check confirms failure, park D immediately and document; do not burn kernel-tuning hours. The 55 GB/s microbench kill criterion still applies after the quality pre-check passes."*

We prototyped exact AVX-512 VNNI (`_mm256_dpbusd_epi32`) `Q8_0`-activation × `Q3_NL_SOA32` math in `src/cpu_iq4_worker.cpp` (Phase 1 `up_proj`: per-32-element symmetric `int8_t` `[-127, 127]` activations × unsigned-offset `Q3_NL` codebook `{1, 51, 86, 114, 142, 170, 205, 255}` with exact `-128 * sum(qx)` bias compensation; Phase 2 `down_proj`: ReLU² non-negative activations quantized to full 8-bit unsigned `uint8_t` `[0, 255]` × signed `kQ3NlValues` `{-127, -77, -42, -14, 14, 42, 77, 127}` with zero bias error) and ran Gate 3 §4.2 directly against frozen `tests/bf16_baseline/` at **both** required cache geometries.

**Result (`[measured]`):** Both geometries confirmed the exact Gate 3 §4.2 tail-cosine failure (`tf_top5_cos_p01 < 0.9940`), reproducing and reinforcing the archived Lever 1c failure:

- **`--moe-cache-mib -1` (`934` cache slots, `4,999.3 MiB`):** `tf_top5_cos_p01 =` **`0.993604 < 0.9940`** (**6/7 FAIL**, `TF = 3,963/4,165 = 95.15%`, `tf_cos_mean = 0.999108`).
- **`--moe-cache-mib 4230` (`790` cache slots, `4,228.5 MiB` — 128k geometry):** `tf_top5_cos_p01 =` **`0.993893 < 0.9940`** (**6/7 FAIL**, `TF = 3,966/4,165 = 95.22%`, `tf_cos_mean = 0.999128`).

Per the ruling, **Slice D is parked immediately**, the temporary VNNI probe code in `src/cpu_iq4_worker.{h,cpp}` has been reverted cleanly to `d82fc22` parity, and no VNNI throughput microbenchmarking or engine integration was performed.

---

## 2. Measured §4.2 Quality Pre-Check Table (`[measured]`)

Commands run on `models/cascade3_iq4nl_qcore_mambaq8.c3k` (`__AVX512VNNI__ = 1`):
- `SLICE_D_VNNI_PROTO=1 ./build/cascade_engine --eval-teacher-forced models/cascade3_iq4nl_qcore_mambaq8.c3k $SLUICE_WORK_DIR/sliceB_val/tasks_vs_bf16_baseline.json $SLUICE_WORK_DIR/sliceD_vnni_auto --pin-experts --pin-emb --moe-cache-mib -1 --cpu-share 1.0 --cpu-threads 8 --tinker-cpu-shadow-bits 3`
- `SLICE_D_VNNI_PROTO=1 ./build/cascade_engine --eval-teacher-forced models/cascade3_iq4nl_qcore_mambaq8.c3k $SLUICE_WORK_DIR/sliceB_val/tasks_vs_bf16_baseline.json $SLUICE_WORK_DIR/sliceD_vnni_4230 --pin-experts --pin-emb --moe-cache-mib 4230 --cpu-share 1.0 --cpu-threads 8 --tinker-cpu-shadow-bits 3`
- Scored with `python3 bench/tinker/score_tf_vs_bf16.py` against frozen `tests/bf16_baseline/`.

| Config | Container | Cache Slots | Artifact | TF Match (`>=95.0%`) | Non-Finite | TF Top-5 Cos Mean (`>=0.9990`) | **TF Top-5 Cos p01 (`>=0.9940`)** | Step-0 Top-5 / Top-64 (`>=0.9995 / 0.9985`) | Corpus PPL (`|Δ| <= 1.0%`) | Verdict |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `IQ4_NL` baseline (`733fc3a`) | `mambaq8` | `934` | `sliceE_tf_off_scored.json` | `3,970/4,165` (`95.32%`) | `0` | `0.999229` | **`0.994557`** | `0.999550 / 0.998636` | `35.3063` (`+0.6737%`) | **7/7 PASS** |
| Archived FP32-act `Q3_NL` (Lever 1c) | `bf16 mamba` | auto | `gpu_lever1c_shadow.json` | `3,968/4,165` (`95.27%`) | `0` | `0.999105` | **`0.993727`** (FAIL) | `0.999591 / —` | `35.1660` (`+0.2736%`) | **FAIL (p01)** |
| **VNNI `Q8_0` × `Q3_NL` (`-1` auto)** | **`mambaq8`** | **`934`** | `sliceD_precheck_auto_tf.json` | `3,963/4,165` (`95.15%`) | `0` | `0.999108` | **`0.993604`** (**FAIL**) | `0.999550 / 0.998636`¹ | `35.3063` (`+0.6737%`)¹ | **6/7 FAIL** |
| **VNNI `Q8_0` × `Q3_NL` (`4230 MiB`)** | **`mambaq8`** | **`790`** | `sliceD_precheck_4230_tf.json` | `3,966/4,165` (`95.22%`) | `0` | `0.999128` | **`0.993893`** (**FAIL**) | `0.999550 / 0.998636`¹ | `35.3063` (`+0.6737%`)¹ | **6/7 FAIL** |

*(¹ Step-0 and prompt PPL run on the GPU prefill path using full `IQ4_NL` experts, so they remain unchanged; the degradation occurs strictly during decode on cold CPU-missed `Q3_NL` experts.)*

### Worst-Tail Prompts (`tf_top5_cos_min`, `[measured]`)

| Geometry | Worst 5 Prompts (`tf_top5_cos_min` / `tf_top5_cos_mean`, TF matches) |
|---|---|
| `auto` (`934` slots) | `raw_02_code_cont` (`0.973640` / `0.999161`, `296/304`), `raw_03_mamba_multichunk` (`0.974304` / `0.998791`, `467/512`), `state_02_arithmetic_think` (`0.979972` / `0.999278`, `503/512`), `term_01_systemd_debug` (`0.985037` / `0.998707`, `154/166`), `raw_01_micro` (`0.986424` / `0.998352`, `111/115`) |
| `4230 MiB` (`790` slots) | `raw_03_mamba_multichunk` (`0.977166` / `0.998830`, `467/512`), `raw_01_micro` (`0.980924` / `0.998327`, `110/115`), `term_02_bash_pipeline` (`0.982890` / `0.998681`, `38/41`), `term_01_systemd_debug` (`0.985977` / `0.998730`, `153/166`), `chat_02_think_logic` (`0.986285` / `0.999198`, `477/512`) |

---

## 3. Root-Cause Diagnosis

1. **Intrinsic 3-bit expert quantization noise (`Q3_NL`, 8 codebook centroids):** Single-expert cosine against `IQ4_NL` is `0.965–0.984` (`rel_l2 = 0.19–0.26`). On decode steps where 2–4 routed experts miss VRAM simultaneously and evaluate through `Q3_NL`, the logit vector develops occasional tail outliers (`min cos = 0.974`), pulling the 1st percentile (`p01`) from `0.994557` (`IQ4_NL`) down to `0.993604–0.993893` (below Gate 3's `0.9940` floor).
2. **Compound with `Q8_0` activations:** Quantizing activations to 8-bit (`Q8_0`) for `vpdpbusd` slightly compounds the 3-bit weight error (`0.993604` vs archived FP32-activation `0.993727` at `-1` auto).
3. **Also breaks Slice E 0-ULP CPU/GPU invariance:** Slice E proved that exact CPU-vs-GPU `IQ4_NL` parity (`0.000000e+00`) is required for lossless n-gram speculation; asymmetric 3-bit CPU shadows inherently introduce cache-state-dependent divergence.

---

## 4. Tree State

- Temporary VNNI probe code in `src/cpu_iq4_worker.{h,cpp}` reverted cleanly (`tinker-bdef` code remains at Slice F `d82fc22` parity).
- Preserved artifacts: `docs/tinker_sliceD_shadow.md`, `bench/tinker/sliceD_precheck_auto_tf.json`, `bench/tinker/sliceD_precheck_4230_tf.json`.
- Slice D remains **PARKED** pending owner review.
