# Phase 3 Step 5 — Quantized-Core Throughput Table & Counter Profile

**Updated:** 2026-12-19T20:06:02.327385+00:00
**Hardware:** KING — RTX 3070 (`sm_86`, 8 GiB VRAM, `~370 GB/s` sustained GDDR6), Ryzen 7 7800X3D (8c/16t AVX-512, `~75 GB/s` DDR5), 61 GiB RAM, PCIe Gen 4 x16, NVMe
**Container:** `models/cascade3_iq4nl_qcore.c3k` (`shared_experts=IQ4_NL_SOA32`, `attention=IQ4_NL_SOA32` un-permuted Q/K, `lm_head=Q8_0_SOA32`, `Mamba-2=BF16` Rule 3, `KV=BF16/f16`; BF16-core v1 intact alongside)
**Measurement Shape:** Exact Phase 1 prompt corpus (`3,835` / `32,251` / `130,554` tokens), `256` greedy generated tokens (`--ignore-eos`, `255` timed decode steps), declared clean GPU window (`mabel-voice` and `ComfyUI` stopped).
**Note:** Step 5 progress readout for Mabel's review — formal Gate 3 protocol (30-min soak, Mamba drift checks) comes after.

## 1. Three-Way Headline Comparison (`4k / 32k / 128k`): Phase 1 `llama.cpp` vs Phase 3 BF16-Core vs Phase 3 Step 5 Quantized-Core

| Context Tier (prompt tok) | Phase 1 Stock `llama.cpp` (`f16` KV) | Phase 3 Step 4 BF16-Core Best | Phase 3 Step 5 Quantized-Core Best | Step 5 vs Step 4 | Step 5 vs Phase 1 | Gate 3 Bar (`1.5x`) | Cache Slots (Step 4 -> Step 5) | Hit Rate | PCIe MB/tok | Peak VRAM (total / proc) | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4k** (`3,835`) | **68.58** tok/s | 65.25 tok/s (`15.32` ms) | **74.76 tok/s** (`13.38` ms, `4k_cpu85`) | **1.15x** | **1.09x** | `102.9` tok/s | 482 -> **741** (`+259`) | `61.62%` | `44.96` | 7354 / 6970 MiB | 18.13 GiB |
| **32k** (`32,251`) | **62.19** tok/s | 54.90 tok/s (`18.22` ms) | **65.65 tok/s** (`15.23` ms, `32k_cpu75`) | **1.20x** | **1.06x** | `93.3` tok/s | 410 -> **710** (`+300`) | `51.75%` | `93.82` | 7356 / 6972 MiB | 18.44 GiB |
| **128k** (`130,554`) | **59.22** / **63.18** tok/s | 46.42 tok/s (`21.54` ms) | **54.29 tok/s** (`18.42` ms, `128k_cpu75`) | **1.17x** | **0.92x / 0.86x** | `88.8–94.8` tok/s | 343 -> **602** (`+259`) | `58.29%` | `81.13` | 7351 / 6970 MiB | 18.44 GiB |

## 2. All Step 5 Runs (`4k / 32k / 128k`)

| Run Label | Context | Config | Prefill (tok/s) | Decode (tok/s) | ms/tok | Cache Slots (MiB) | Hit Rate | GPU / CPU Misses | PCIe (MB/tok) | Peak VRAM (total / proc) | Peak RAM (GiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4k_gpu_only` | `4096` | cpu_share=0.00, graphs=1, seed=0 | 704.2 | **45.86** | `21.80` | 735 (3934) | `54.91%` | 15866 / 0 | `349.21` | 7356 / 6972 MiB | 18.44 |
| `4k_cpu75` | `4096` | cpu_share=0.75, graphs=1, seed=0 | 704.0 | **74.50** | `13.42` | 741 (3966) | `61.55%` | 3383 / 10147 | `74.80` | 7354 / 6970 MiB | 17.54 |
| `4k_cpu85` | `4096` | cpu_share=0.85, graphs=1, seed=0 | 703.3 | **74.76** | `13.38` | 741 (3966) | `61.62%` | 2026 / 11479 | `44.96` | 7354 / 6970 MiB | 18.13 |
| `4k_cpu85_profile` | `4096` | cpu_share=0.85, graphs=1, seed=0, profile=1 | 703.5 | **71.01** | `14.08` | 741 (3966) | `61.62%` | 2026 / 11479 | `44.96` | 7354 / 6970 MiB | 17.52 |
| `32k_gpu_only` | `32768` | cpu_share=0.00, graphs=1, seed=0 | 532.7 | **40.80** | `24.51` | 704 (3768) | `49.14%` | 17896 / 0 | `393.89` | 7358 / 6974 MiB | 18.44 |
| `32k_cpu75` | `32768` | cpu_share=0.75, graphs=1, seed=0 | 530.7 | **65.65** | `15.23` | 710 (3800) | `51.75%` | 4245 / 12733 | `93.82` | 7356 / 6972 MiB | 18.44 |
| `32k_cpu85` | `32768` | cpu_share=0.85, graphs=1, seed=0 | 527.6 | **65.38** | `15.30` | 710 (3800) | `50.79%` | 2598 / 14718 | `57.62` | 7356 / 6972 MiB | 18.44 |
| `32k_cpu85_profile` | `32768` | cpu_share=0.85, graphs=1, seed=0, profile=1 | 529.7 | **62.64** | `15.97` | 709 (3795) | `50.80%` | 2597 / 14715 | `57.59` | 7350 / 6966 MiB | 18.44 |
| `128k_gpu_only` | `131072` | cpu_share=0.00, graphs=1, seed=0 | 276.4 | **37.48** | `26.68` | 596 (3190) | `54.50%` | 16011 / 0 | `352.40` | 7524 / 6972 MiB | 18.44 |
| `128k_cpu75` | `131072` | cpu_share=0.75, graphs=1, seed=0 | 276.7 | **54.29** | `18.42` | 602 (3222) | `58.29%` | 3670 / 11009 | `81.13` | 7351 / 6970 MiB | 18.44 |
| `128k_cpu85` | `131072` | cpu_share=0.85, graphs=1, seed=0 | 276.3 | **53.56** | `18.67` | 602 (3222) | `54.95%` | 2378 / 13475 | `52.75` | 7351 / 6970 MiB | 18.45 |
| `128k_cpu85_profile` | `131072` | cpu_share=0.85, graphs=1, seed=0, profile=1 | 276.2 | **51.65** | `19.36` | 602 (3222) | `54.95%` | 2378 / 13475 | `52.75` | 7351 / 6970 MiB | 18.44 |

## 3. Per-Layer-Family Decode Profile Comparison (`ms/tok`, `--profile`): Step 4 BF16-Core vs Step 5 Quantized-Core

| Tier | Engine | Embed | Mamba-2 (23L) | Attn (6L) | MoE Router | MoE Shared | MoE Routed GPU | MoE CPU Wait | MoE Combine | LM Head | Profiled Wall | Graphed Wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4k** | Step 4 BF16-Core | 0.008 | 5.062 | 1.043 | 0.488 | 2.486 | 2.583 | 3.284 | 0.130 | 1.723 | `15.79` | `15.32` |
| **4k** | **Step 5 QCore** | 0.007 | **5.067** | **0.730** | 0.490 | **1.317** | 3.005 | 3.402 | 0.134 | **1.051** | `14.08` | **`13.38`** |
| **32k** | Step 4 BF16-Core | 0.170 | 5.114 | 2.135 | 0.513 | 2.492 | 2.838 | 3.167 | 0.179 | 1.725 | `19.09` | `18.22` |
| **32k** | **Step 5 QCore** | 0.007 | **5.079** | **1.828** | 0.490 | **1.323** | 3.056 | 4.500 | 0.156 | **1.057** | `15.97` | **`15.23`** |
| **128k** | Step 4 BF16-Core | 0.183 | 5.106 | 5.900 | 0.512 | 2.555 | 2.674 | 5.157 | 0.244 | 1.727 | `24.42` | `21.54` |
| **128k** | **Step 5 QCore** | 0.007 | **5.002** | **5.579** | 0.493 | **1.330** | 3.014 | 4.132 | 0.149 | **1.039** | `19.36` | **`18.42`** |

## 4. Measured Post-Step-5 Bottleneck Breakdown & Roofline Accounting

- **What core quantization delivered (Step 5 vs Step 4 BF16-core):**
  - Core VRAM dropped by **`1.11 GiB`** (`2,410 MiB` resident vs `~3,547 MiB`), expanding the auto-fit LRU hot-expert cache by **`+259` to `+300` slots** (`482 -> 741` at `4k`, `410 -> 710` at `32k`, `343 -> 602` at `128k`) while staying strictly under `7.5 GiB` total VRAM (`7,351–7,356 MiB` peak total, `6,970–6,972 MiB` proc).
  - Cache hit rate jumped `+5.3` pts at `4k` (`61.62%`), `+15.3` pts at `32k` (`51.75%`), and **`+17.1` pts at `128k` (`58.29%`)**.
  - Decode speed improved `1.15x–1.20x` across all tiers, **surpassing Phase 1 stock `llama.cpp` at `4k` (`74.76` vs `68.58 tok/s`, `1.09x`) and `32k` (`65.65` vs `62.19 tok/s`, `1.06x`)**, and closing `128k` to `54.29 tok/s` (`0.92x` vs default `59.22`, `0.86x` vs tuned `63.18`).
- **Remaining `18.42 ms/tok` at `128k` vs RTX 3070 `370 GB/s` GDDR6 roofline:**
  1. **`Mamba-2 (23L)` = `5.002 ms`** (`1,872 MB` BF16 weights + FP32 SSM state -> **`374 GB/s`**, saturated at hardware ceiling under Rule 3).
  2. **`LM Head` = `1.039 ms`** (`374 MB` `Q8_0_SOA32` -> **`361 GB/s`**, saturated at 98% of hardware ceiling).
  3. **`Attn (6L)` = `5.579 ms`** (`~5.15 ms` on `768 MiB` BF16 KV = **`~149 GB/s`**, vs `2.08 ms` theoretical floor at `370 GB/s` -> **`~3.0 ms/tok` FlashDecoding kernel optimization headroom**).
  4. **`MoE Shared` (`1.330 ms`) + `MoE Routed GPU` (`3.014 ms`) = `4.344 ms`:** `iq4_nl.cu` currently runs at **`194–231 GB/s`** (`52–62%` of GDDR6 wall) -> optimizing `iq4_nl.cu` toward `350+ GB/s` recovers **`~1.8 ms/tok`**.
  5. **`MoE CPU Wait` = `4.132 ms`:** `cpu_share=0.75–0.85` runs `~43–49` misses/tok synchronously inside each MoE layer on 8-core DDR5 (`~75 GB/s`). Better cache admission/seeding + deeper overlap attack this directly.
  6. **Tight Gate 3 roofline check at `128k`:** Irreducible GDDR6 floor with BF16 Mamba (`5.00 ms`) + Q8_0 LM head (`1.04 ms`) + IQ4 Shared (`0.70 ms`) + IQ4 Attn weights (`0.22 ms`) + BF16 KV (`2.08 ms` at `370 GB/s`) + Router/Combine (`0.50 ms`) = **`~9.54 ms/tok` before routed experts** (vs Gate 3 `1.5x` target `<= 10.55–11.26 ms/tok` = `88.8–94.8 tok/s`). Reaching `>= 88.8 tok/s` at `128k` with BF16 Mamba + `f16` KV requires saturating FlashDecoding KV bandwidth, saturating `iq4_nl` GEMV bandwidth, AND keeping net unhidden MoE miss wait under `~1.0–1.5 ms/tok`.

## 5. Exact Commands & GPU Window Declarations

- **`4k_gpu_only`** (`wall=33.77s`, GPU before `346/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 47}]` -> after `346/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_qcore.c3k /tmp/opencode/phase3_bench_prompts/prompt_4k.bin --ctx 4096 --gen 256 --chunk 1024 --cpu-share 0.00 --out /tmp/opencode/phase3_step5_raw/4k_gpu_only.json
  ```
- **`4k_cpu75`** (`wall=31.97s`, GPU before `346/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 47}]` -> after `346/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_qcore.c3k /tmp/opencode/phase3_bench_prompts/prompt_4k.bin --ctx 4096 --gen 256 --chunk 1024 --cpu-share 0.75 --out /tmp/opencode/phase3_step5_raw/4k_cpu75.json
  ```
- **`4k_cpu85`** (`wall=31.6s`, GPU before `346/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 47}]` -> after `346/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_qcore.c3k /tmp/opencode/phase3_bench_prompts/prompt_4k.bin --ctx 4096 --gen 256 --chunk 1024 --cpu-share 0.85 --out /tmp/opencode/phase3_step5_raw/4k_cpu85.json
  ```
- **`4k_cpu85_profile`** (`wall=31.94s`, GPU before `346/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 47}]` -> after `346/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_qcore.c3k /tmp/opencode/phase3_bench_prompts/prompt_4k.bin --ctx 4096 --gen 256 --chunk 1024 --cpu-share 0.85 --profile --out /tmp/opencode/phase3_step5_raw/4k_cpu85_profile.json
  ```
- **`32k_gpu_only`** (`wall=89.44s`, GPU before `346/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 47}]` -> after `346/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_qcore.c3k /tmp/opencode/phase3_bench_prompts/prompt_32k.bin --ctx 32768 --gen 256 --chunk 1024 --cpu-share 0.00 --out /tmp/opencode/phase3_step5_raw/32k_gpu_only.json
  ```
- **`32k_cpu75`** (`wall=87.29s`, GPU before `346/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 47}]` -> after `346/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_qcore.c3k /tmp/opencode/phase3_bench_prompts/prompt_32k.bin --ctx 32768 --gen 256 --chunk 1024 --cpu-share 0.75 --out /tmp/opencode/phase3_step5_raw/32k_cpu75.json
  ```
- **`32k_cpu85`** (`wall=87.65s`, GPU before `346/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 47}]` -> after `347/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_qcore.c3k /tmp/opencode/phase3_bench_prompts/prompt_32k.bin --ctx 32768 --gen 256 --chunk 1024 --cpu-share 0.85 --out /tmp/opencode/phase3_step5_raw/32k_cpu85.json
  ```
- **`32k_cpu85_profile`** (`wall=87.53s`, GPU before `347/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 48}]` -> after `347/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_qcore.c3k /tmp/opencode/phase3_bench_prompts/prompt_32k.bin --ctx 32768 --gen 256 --chunk 1024 --cpu-share 0.85 --profile --out /tmp/opencode/phase3_step5_raw/32k_cpu85_profile.json
  ```
- **`128k_gpu_only`** (`wall=501.82s`, GPU before `347/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 48}]` -> after `343/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_qcore.c3k /tmp/opencode/phase3_bench_prompts/prompt_128k.bin --ctx 131072 --gen 256 --chunk 1024 --cpu-share 0.00 --out /tmp/opencode/phase3_step5_raw/128k_gpu_only.json
  ```
- **`128k_cpu75`** (`wall=499.13s`, GPU before `343/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 46}]` -> after `343/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_qcore.c3k /tmp/opencode/phase3_bench_prompts/prompt_128k.bin --ctx 131072 --gen 256 --chunk 1024 --cpu-share 0.75 --out /tmp/opencode/phase3_step5_raw/128k_cpu75.json
  ```
- **`128k_cpu85`** (`wall=499.97s`, GPU before `343/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 46}]` -> after `343/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_qcore.c3k /tmp/opencode/phase3_bench_prompts/prompt_128k.bin --ctx 131072 --gen 256 --chunk 1024 --cpu-share 0.85 --out /tmp/opencode/phase3_step5_raw/128k_cpu85.json
  ```
- **`128k_cpu85_profile`** (`wall=500.12s`, GPU before `343/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 46}]` -> after `343/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_qcore.c3k /tmp/opencode/phase3_bench_prompts/prompt_128k.bin --ctx 131072 --gen 256 --chunk 1024 --cpu-share 0.85 --profile --out /tmp/opencode/phase3_step5_raw/128k_cpu85_profile.json
  ```
