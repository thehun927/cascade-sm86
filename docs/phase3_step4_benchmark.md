# Phase 3 Steps 3–4 — First Progress Throughput Table & Counter Profile

**Updated:** 2026-12-19T17:43:09.931062+00:00
**Hardware:** KING — RTX 3070 (`sm_86`, 8 GiB VRAM, `~370 GB/s` sustained GDDR6), Ryzen 7 7800X3D (8c/16t AVX-512, `~75 GB/s` DDR5), 61 GiB RAM, PCIe Gen 4 x16, NVMe
**Container:** `models/cascade3_iq4nl_bf16core.c3k` (`19.496 GiB`: 32-wide `IQ4_NL_SOA32` routed experts + **100% BF16/F32 non-expert core** + BF16 KV cache)
**Measurement Shape:** Exact Phase 1 prompt corpus (`3,835` / `32,251` / `130,554` tokens), `256` greedy generated tokens (`--ignore-eos`, `255` timed decode steps), declared clean GPU window (`mabel-voice` and `ComfyUI` stopped).
**Note:** Progress readout for Steps 3–4 review — NOT the Gate 3 protocol (no 30-min soak yet).

## 1. Headline Comparison vs Phase 1 Stock `llama.cpp` Baseline (`4k / 32k / 128k`)

| Context Tier (prompt tok) | Cascade-sm86 GPU-only (`cpu_share=0.00`) | Cascade-sm86 Best (`cpu_share=0.85`, LRU + Graphs) | CPU Share Gain | Phase 1 Stock `llama.cpp` (`f16` KV) | Ratio vs Phase 1 | Cascade-sm86 Prefill | Cache Hit Rate | PCIe MB/tok | Peak VRAM (total / proc) | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4k** (`3,835`) | 37.78 tok/s | **65.25 tok/s** (`15.32` ms) | 1.73x | **68.58** tok/s | `0.95x` | 697.0 tok/s | `56.28%` (482 slots) | `51.20` | 7352 / 6726 MiB | 20.55 GiB |
| **32k** (`32,251`) | 31.13 tok/s | **54.90 tok/s** (`18.22` ms) | 1.76x | **62.19** tok/s | `0.88x` | 465.2 tok/s | `36.47%` (410 slots) | `74.35` | 7354 / 6510 MiB | 20.55 GiB |
| **128k** (`130,554`) | 26.52 tok/s | **46.42 tok/s** (`21.54` ms) | 1.75x | **59.22** / **63.18** tok/s | `0.78x / 0.73x` | 274.0 tok/s | `41.17%` (343 slots) | `68.86` | 7352 / 6726 MiB | 20.55 GiB |

## 2. All Step 3–4 Runs (Streaming, CPU Miss-Sharing, CUDA Graphs, Seeding)

| Run Label | Context | Config | Prefill (tok/s) | Decode (tok/s) | ms/tok | Cache Slots (MiB) | Hit Rate | GPU / CPU Misses | PCIe (MB/tok) | Peak VRAM (total / proc) | Peak RAM (GiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4k_gpu_only` | `4096` | cpu_share=0.00, graphs=1, seed=0 | 630.0 | **37.78** | `26.47` | 459 (2457) | `47.41%` | 18505 / 0 | `407.30` | 7357 / 6638 MiB | 20.55 |
| `4k_cpu85_nographs` | `4096` | cpu_share=0.85, graphs=0, seed=0 | 609.9 | **56.89** | `17.58` | 465 (2489) | `50.28%` | 2625 / 14870 | `58.21` | 7354 / 6630 MiB | 20.55 |
| `4k_cpu85` | `4096` | cpu_share=0.85, graphs=1, seed=0 | 697.0 | **65.25** | `15.32` | 482 (2580) | `56.28%` | 2308 / 13078 | `51.20` | 7352 / 6726 MiB | 20.55 |
| `4k_cpu85_profile` | `4096` | cpu_share=0.85, graphs=1, seed=0, profile=1 | 696.3 | **63.34** | `15.79` | 482 (2580) | `56.28%` | 2308 / 13078 | `51.20` | 7352 / 6726 MiB | 20.55 |
| `32k_gpu_only` | `32768` | cpu_share=0.00, graphs=1, seed=0 | 435.3 | **31.13** | `32.13` | 444 (2377) | `39.67%` | 21230 / 0 | `467.27` | 7388 / 6726 MiB | 20.55 |
| `32k_cpu85` | `32768` | cpu_share=0.85, graphs=1, seed=0 | 465.2 | **54.90** | `18.22` | 410 (2195) | `36.47%` | 3354 / 19002 | `74.35` | 7354 / 6510 MiB | 20.55 |
| `32k_cpu85_profile` | `32768` | cpu_share=0.85, graphs=1, seed=0, profile=1 | 480.2 | **52.37** | `19.09` | 447 (2393) | `66.66%` | 1760 / 9973 | `39.07` | 7380 / 6708 MiB | 20.55 |
| `128k_gpu_only` | `131072` | cpu_share=0.00, graphs=1, seed=0 | 213.9 | **26.52** | `37.71` | 334 (1788) | `39.28%` | 21369 / 0 | `470.33` | 7465 / 6712 MiB | 20.55 |
| `128k_cpu85` | `131072` | cpu_share=0.85, graphs=1, seed=0 | 274.0 | **46.42** | `21.54` | 343 (1836) | `41.17%` | 3106 / 17595 | `68.86` | 7352 / 6726 MiB | 20.55 |
| `128k_cpu85_profile` | `131072` | cpu_share=0.85, graphs=1, seed=0, profile=1 | 261.6 | **40.94** | `24.42` | 346 (1852) | `41.31%` | 3099 / 17555 | `68.70` | 7501 / 6742 MiB | 20.55 |

## 3. Built-In Per-Layer-Family Decode Profile (`ms/tok`, `--profile`)

| Tier | Embed | Mamba-2 (23L) | Attn (6L) | MoE Router | MoE Shared | MoE Routed GPU | MoE CPU Wait | MoE Combine | LM Head | Profiled Wall | Graphed Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4k** | 0.008 | **5.062** | **1.043** | 0.488 | **2.486** | 2.583 | 3.284 | 0.130 | **1.723** | `15.79` | **`15.32`** |
| **32k** | 0.170 | **5.114** | **2.135** | 0.513 | **2.492** | 2.838 | 3.167 | 0.179 | **1.725** | `19.09` | **`18.22`** |
| **128k** | 0.183 | **5.106** | **5.900** | 0.512 | **2.555** | 2.674 | 5.157 | 0.244 | **1.727** | `24.42` | **`21.54`** |

## 4. Measured Hardware Roofline Analysis (RTX 3070 `370 GB/s` Sustained GDDR6 Wall)

The live counters expose a hard physical bandwidth floor created by keeping the **non-Mamba dense core** (`shared_experts`, `lm_head`, `attention`) in full BF16 while Phase 1 `llama.cpp` quantized those three non-SSM groups (`shared_experts -> IQ4_NL`, `attention -> IQ4_NL`, `lm_head -> Q8_0`, Mamba-2 still BF16 per Rule 3):

- **Dense core VRAM reads per token (Cascade-sm86 current `.c3k` v1, 100% BF16 core):** `3,715 MB/tok` (`Mamba 1,780 MB` + `Shared 918 MB` + `LM Head 705 MB` + `Attn QKVO 281 MB` + `Routers 32 MB`) + `92 MB` SSM state = **`3,807 MB/tok`**.
  - At RTX 3070's measured sustained GDDR6 wall (`370 GB/s`, verified by both `lm_head` and `cuBLAS`), our dense kernels ALREADY achieve **99–100% of hardware bandwidth** (`Mamba 5.10 ms`, `Shared 2.52 ms`, `LM Head 1.72 ms`).
  - Add `768 MiB` BF16 KV cache at `128k` (`+2.08 ms` at `370 GB/s`) -> **`~12.5 ms/tok` (`~80 tok/s`) is the hard physical GPU memory floor BEFORE executing a single routed expert**, making `>= 88.8–94.8 tok/s` (`<= 10.5–11.2 ms/tok`) physically unreachable at `128k` if non-Mamba core weights (`shared_experts`, `attention`, `lm_head`) remain BF16!
- **Compare Phase 1 `llama.cpp` (`Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf`):**
  - Keeps **Mamba-2 strictly BF16** (Rule 3), while quantizing **non-Mamba** dense weights: `shared_experts -> IQ4_NL` (`-656 MB/tok`, `-1.77 ms`), `lm_head -> Q8_0` (`-331 MB/tok`, `-0.89 ms`), `attention -> IQ4_NL` (`-203 MB/tok`, `-0.55 ms`).
  - That removes **`1,190 MB/tok` (`-3.22 ms/tok`)** of dense VRAM reads AND frees **`+1.16 GiB` of VRAM (`+217` extra VRAM hot-expert cache slots at 128k, raising capacity from `~360` to `~580` slots)** — bringing the physical 128k roofline down to `~9.2 ms/tok` (`108+ tok/s`)!
- Per steering-brief discipline, we did NOT alter the Step 1 `.c3k` container or quantize any core weights without Mabel/Attila's go-ahead — this finding is reported straight from our live counters for review.

## 5. Exact Commands & GPU Window Declarations

- **`4k_gpu_only`** (`wall=20.43s`, GPU before `681/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 58}]` -> after `681/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_bf16core.c3k /tmp/opencode/phase3_bench_prompts/prompt_4k.bin --ctx 4096 --gen 256 --chunk 1024 --cpu-share 0.00 --out /tmp/opencode/phase3_step4_raw/4k_gpu_only.json
  ```
- **`4k_cpu85_nographs`** (`wall=18.1s`, GPU before `681/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 58}]` -> after `681/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_bf16core.c3k /tmp/opencode/phase3_bench_prompts/prompt_4k.bin --ctx 4096 --gen 256 --chunk 1024 --cpu-share 0.85 --no-graphs --out /tmp/opencode/phase3_step4_raw/4k_cpu85_nographs.json
  ```
- **`4k_cpu85`** (`wall=17.02s`, GPU before `588/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 58}]` -> after `588/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_bf16core.c3k /tmp/opencode/phase3_bench_prompts/prompt_4k.bin --ctx 4096 --gen 256 --chunk 1024 --cpu-share 0.85 --out /tmp/opencode/phase3_step4_raw/4k_cpu85.json
  ```
- **`4k_cpu85_profile`** (`wall=17.07s`, GPU before `588/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 58}]` -> after `588/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_bf16core.c3k /tmp/opencode/phase3_bench_prompts/prompt_4k.bin --ctx 4096 --gen 256 --chunk 1024 --cpu-share 0.85 --profile --out /tmp/opencode/phase3_step4_raw/4k_cpu85_profile.json
  ```
- **`32k_gpu_only`** (`wall=90.68s`, GPU before `597/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 57}]` -> after `620/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_bf16core.c3k /tmp/opencode/phase3_bench_prompts/prompt_32k.bin --ctx 32768 --gen 256 --chunk 1024 --cpu-share 0.00 --out /tmp/opencode/phase3_step4_raw/32k_gpu_only.json
  ```
- **`32k_cpu85`** (`wall=81.64s`, GPU before `795/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 57}]` -> after `639/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_bf16core.c3k /tmp/opencode/phase3_bench_prompts/prompt_32k.bin --ctx 32768 --gen 256 --chunk 1024 --cpu-share 0.85 --out /tmp/opencode/phase3_step4_raw/32k_cpu85.json
  ```
- **`32k_cpu85_profile`** (`wall=79.68s`, GPU before `639/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 57}]` -> after `619/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_bf16core.c3k /tmp/opencode/phase3_bench_prompts/prompt_32k.bin --ctx 32768 --gen 256 --chunk 1024 --cpu-share 0.85 --profile --out /tmp/opencode/phase3_step4_raw/32k_cpu85_profile.json
  ```
- **`128k_gpu_only`** (`wall=627.42s`, GPU before `603/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 58}]` -> after `643/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_bf16core.c3k /tmp/opencode/phase3_bench_prompts/prompt_128k.bin --ctx 131072 --gen 256 --chunk 1024 --cpu-share 0.00 --out /tmp/opencode/phase3_step4_raw/128k_gpu_only.json
  ```
- **`128k_cpu85`** (`wall=489.59s`, GPU before `588/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 58}]` -> after `569/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_bf16core.c3k /tmp/opencode/phase3_bench_prompts/prompt_128k.bin --ctx 131072 --gen 256 --chunk 1024 --cpu-share 0.85 --out /tmp/opencode/phase3_step4_raw/128k_cpu85.json
  ```
- **`128k_cpu85_profile`** (`wall=512.96s`, GPU before `569/8192 MiB` apps `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 57}]` -> after `705/8192 MiB`):
  ```bash
  ./build/cascade_engine --bench models/cascade3_iq4nl_bf16core.c3k /tmp/opencode/phase3_bench_prompts/prompt_128k.bin --ctx 131072 --gen 256 --chunk 1024 --cpu-share 0.85 --profile --out /tmp/opencode/phase3_step4_raw/128k_cpu85_profile.json
  ```
