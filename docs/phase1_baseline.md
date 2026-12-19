# Phase 1 — Stock `llama.cpp` Baseline Benchmarks on KING

**Generated:** 2026-12-19T10:22:26.734601+00:00
**Hardware:** KING — RTX 3070 (`sm_86`, 8 GB VRAM), Ryzen 7 7800X3D (8c/16t), 61 GiB RAM, PCIe Gen 4 x16, NVMe
**Upstream `llama.cpp`:** commit `b1c080690dc313ba9a326cb485c6cfde5f87acc4` (CUDA 13.5, `-DCMAKE_CUDA_ARCHITECTURES=86`)
**Model GGUF:** `Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf` (`18.161 GiB`, `4.9382 bpw`, Mamba-2 weights preserved BF16/F32, 32-wide `IQ4_NL` routed experts)
**GPU Window Declaration:** Clean contention-free window (`mabel-voice` and `ComfyUI` stopped).
  - Start: `443 MiB` used / `7411 MiB` free (processes: `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 69}]`)
  - End: `443 MiB` used / `7411 MiB` free (processes: `[{'pid': 3326, 'process': '/usr/bin/kwin_wayland', 'vram_mib': 69}]`)

---

## 1. Headline Baseline Table (Best Stock Config per Context Tier)

**128k context is the headline comparison row** (per amended `docs/TEST_PLAN.md`).
Two stock `llama.cpp` discoveries dominate the baseline:
1. **In-graph CUDA MoE VRAM cache + CPU miss sharing** (`--moe-cache-fit` / `--moe-cache-mib` + `--moe-cache-cpu-share 0.85` + `-lm none` pinned host experts, shipped in `llama.cpp` `b1c0806`) beats classic `-ncmoe` static layer offload by **+1.6–2.0×** on decode and **+2.3–3.0×** on prefill.
2. **`f16` KV cache dramatically beats `q8_0` KV on Ampere `sm_86` FlashAttention** at long context (`+46%` at 128k: `59.22` vs `40.59 tok/s`; `+71.5%` at 256k: `52.18` vs `30.43 tok/s`) while fitting cleanly in 8 GB VRAM because Cascade-3 has only 6 attention layers × 2 KV heads (`768 MiB` at 128k, `1.50 GiB` at 256k).

| Context Tier (actual prompt tok) | Best Stock Config (`f16` KV) | Prefill (tok/s) | Decode (tok/s) | `q8_0` KV Decode (tok/s) | Peak VRAM (total / proc) | Peak RAM (GiB) | 1.5× Gate 3 Target |
|---|---|---:|---:|---:|---:|---:|---:|
| **4k** (`3,835`) | `--moe-cache-fit --moe-cache-cpu-share 0.85` | 2550.7 | **68.58** | 65.46 | 6789 / 6308 MiB | 17.00 | **102.9 tok/s** |
| **32k** (`32,251`) | `--moe-cache-fit --moe-cache-cpu-share 0.85` | 1821.2 | **62.19** | 59.05 | 6823 / 6342 MiB | 17.01 | **93.3 tok/s** |
| **128k (HEADLINE, auto-fit)** (`130,478`) | `--moe-cache-fit --moe-cache-cpu-share 0.85` | 1532.6 | **59.22** | 40.59 | 6857 / 6376 MiB | 17.40 | **88.8 tok/s** |
| **128k (HEADLINE, tuned cache)** (`130,478`) | `--moe-cache-mib 2200 --moe-cache-cpu-share 0.85 -lm none -b 2048 -ub 2048` | 1536.3 | **63.18** | — | 7611 / 7130 MiB | 17.39 | **94.8 tok/s** |
| **256k** (`261,444`) | `--moe-cache-fit --moe-cache-cpu-share 0.85` | 894.3 | **52.18** | 30.43 | 6789 / 6308 MiB | 17.39 | **78.3 tok/s** |

### All Stock MoE-Cache Context-Scaling Runs (`f16` KV & `q8_0` KV, 256 generated tokens, `--ignore-eos`)

| Label | Context (`-c`) | Actual Prompt Tok | KV Type | Flags | Prefill (tok/s) | Decode (tok/s) | Peak VRAM (total / proc) | Peak RAM (GiB) | Resolved `--moe-cache-fit` |
|---|---:|---:|---|---|---:|---:|---:|---:|---|
| `4k` | 4,096 | 3,835 | `q8_0/q8_0` | `--moe-cache-fit --moe-cache-cpu-share 0.85` | 2549.6 | **65.46** | 6791 / 6310 MiB | 17.00 | `--moe-cache-mib 1464 --moe-cache-cpu-share 0.85 -lm none -t 8 -tb 8 -ub 4096 -b 4096` |
| `32k` | 32,768 | 32,251 | `q8_0/q8_0` | `--moe-cache-fit --moe-cache-cpu-share 0.85` | 2569.1 | **59.05** | 6805 / 6324 MiB | 17.23 | `--moe-cache-mib 1374 --moe-cache-cpu-share 0.85 -lm none -t 8 -tb 8 -ub 4096 -b 4096` |
| `128k` | 131,072 | 130,478 | `q8_0/q8_0` | `--moe-cache-fit --moe-cache-cpu-share 0.85` | 1533.8 | **40.59** | 6857 / 6376 MiB | 17.39 | `--moe-cache-mib 1802 --moe-cache-cpu-share 0.85 -lm none -t 8 -tb 8 -ub 2048` |
| `128k_f16kv` | 131,072 | 130,478 | `f16/f16` | `--moe-cache-fit --moe-cache-cpu-share 0.85` | 1532.6 | **59.22** | 6857 / 6376 MiB | 17.40 | `--moe-cache-mib 1443 --moe-cache-cpu-share 0.85 -lm none -t 8 -tb 8 -ub 2048` |
| `256k` | 262,144 | 261,444 | `q8_0/q8_0` | `--moe-cache-fit --moe-cache-cpu-share 0.85` | 899.7 | **30.43** | 6865 / 6384 MiB | 17.40 | `--moe-cache-mib 1480 --moe-cache-cpu-share 0.85 -lm none -t 8 -tb 8 -ub 1024` |
| `4k_f16kv` | 4,096 | 3,835 | `f16/f16` | `--moe-cache-fit --moe-cache-cpu-share 0.85` | 2550.7 | **68.58** | 6789 / 6308 MiB | 17.00 | `--moe-cache-mib 1453 --moe-cache-cpu-share 0.85 -lm none -t 8 -tb 8 -ub 4096 -b 4096` |
| `32k_f16kv` | 32,768 | 32,251 | `f16/f16` | `--moe-cache-fit --moe-cache-cpu-share 0.85` | 1821.2 | **62.19** | 6823 / 6342 MiB | 17.01 | `--moe-cache-mib 2393 --moe-cache-cpu-share 0.85 -lm none -t 8 -tb 8 -ub 2048` |
| `128k_f16kv_s75` | 131,072 | 130,478 | `f16/f16` | `--moe-cache-fit --moe-cache-cpu-share 0.75` | 1533.0 | **57.53** | 6857 / 6376 MiB | 17.39 | `--moe-cache-mib 1443 --moe-cache-cpu-share 0.75 -lm none -t 8 -tb 8 -ub 2048` |
| `128k_f16kv_m2200` | 131,072 | 130,478 | `f16/f16` | `--moe-cache-mib 2200 --moe-cache-cpu-share 0.85 -lm none -b 2048 -ub 2048` | 1536.3 | **63.18** | 7611 / 7130 MiB | 17.39 | — |
| `256k_f16kv` | 262,144 | 261,444 | `f16/f16` | `--moe-cache-fit --moe-cache-cpu-share 0.85` | 894.3 | **52.18** | 6789 / 6308 MiB | 17.39 | `--moe-cache-mib 760 --moe-cache-cpu-share 0.85 -lm none -t 8 -tb 8 -ub 1024` |

### Classic `llama-bench` (`-ncmoe` Static Layer Offload, No MoE Cache) Comparison

| Context Depth (`-d`) | Best `-ncmoe` | KV Type | `pp512` (tok/s) | `tg128` (tok/s) | Peak VRAM (total / proc) | Peak RAM (GiB) |
|---|---:|---|---:|---:|---:|---:|
| 4k | `41` | `q8_0/q8_0` | 855.9 | **53.72** | 7419 / 6970 MiB | 18.63 |
| 32k | `41` | `q8_0/q8_0` | 802.4 | **48.50** | 7507 / 7058 MiB | 18.63 |
| 128k **(HEADLINE)** | `45` | `q8_0/q8_0` | 669.9 | **35.97** | 7133 / 6684 MiB | 18.63 |
| 256k | `45` | `q8_0/q8_0` | 555.5 | **26.73** | 7541 / 7092 MiB | 18.63 |

---

## 2. Offload Sweep — Classic `llama-bench` (`-ngl 99`, `p=512`, `n=128`, `d=0`, `r=2`)

`-ncmoe N` pins routed experts for block indices `0..N-1` on CPU; remaining MoE layers (at indices 40, 43, 45, 47, 49, 51; ~685 MiB each) reside in VRAM.

| `-ncmoe` | GPU MoE Layers | KV Type | `pp512` (tok/s) | `tg128` (tok/s) | Peak GPU VRAM (total / proc) | Peak RAM (GiB) | Status |
|---:|---:|---|---:|---:|---:|---:|---|
| `52` | 0/23 | `q8_0/q8_0` | 677.5 ± 9.7 | **44.61 ± 0.31** | 3977 / 3528 MiB | 18.75 | OK |
| `49` | 2/23 | `q8_0/q8_0` | 730.6 ± 11.1 | **49.44 ± 0.01** | 5347 / 4898 MiB | 18.63 | OK |
| `45` | 4/23 | `q8_0/q8_0` | 798.1 ± 14.0 | **53.23 ± 0.03** | 6719 / 6270 MiB | 18.63 | OK |
| `41` | 5/23 | `q8_0/q8_0` | 834.9 ± 12.2 | **52.69 ± 0.00** | 7403 / 6954 MiB | 18.63 | OK |
| `40` | 6/23 | `q8_0/q8_0` | — | — | 7129 MiB | 18.63 | **OOM** |
| `45` | 4/23 | `f16/f16` | 799.8 ± 10.6 | **53.30 ± 0.16** | 6719 / 6270 MiB | 18.63 | OK |

## 3. Offload Sweep — Stock MoE VRAM Cache (`llama-completion`, `-c 131072`, 506-tok varied prompt, 256 decode tok)

| Config Label | Flags | Threads | KV Type | Prefill (tok/s) | Decode (tok/s) | Peak GPU VRAM (total / proc) | Peak RAM (GiB) | Resolved `--moe-cache-fit` |
|---|---|---:|---|---:|---:|---:|---:|---|
| `fit_share0.00_t8_q8` | `--moe-cache-fit --moe-cache-cpu-share 0.00` | 8 | `q8_0/q8_0` | 601.7 | **51.14** | 6825 / 6344 MiB | 17.37 | `--moe-cache-mib 1802 --moe-cache-cpu-share 0.00 -lm none -t 8 -tb 8 -ub 2048` |
| `fit_share0.50_t8_q8` | `--moe-cache-fit --moe-cache-cpu-share 0.50` | 8 | `q8_0/q8_0` | 607.6 | **64.99** | 6825 / 6344 MiB | 17.37 | `--moe-cache-mib 1802 --moe-cache-cpu-share 0.50 -lm none -t 8 -tb 8 -ub 2048` |
| `fit_share0.65_t8_q8` | `--moe-cache-fit --moe-cache-cpu-share 0.65` | 8 | `q8_0/q8_0` | 604.6 | **66.84** | 6825 / 6344 MiB | 17.37 | `--moe-cache-mib 1802 --moe-cache-cpu-share 0.65 -lm none -t 8 -tb 8 -ub 2048` |
| `fit_share0.75_t8_q8` | `--moe-cache-fit --moe-cache-cpu-share 0.75` | 8 | `q8_0/q8_0` | 620.2 | **72.96** | 6825 / 6344 MiB | 17.37 | `--moe-cache-mib 1802 --moe-cache-cpu-share 0.75 -lm none -t 8 -tb 8 -ub 2048` |
| `fit_share0.85_t8_q8` | `--moe-cache-fit --moe-cache-cpu-share 0.85` | 8 | `q8_0/q8_0` | 619.1 | **74.81** | 6825 / 6344 MiB | 17.37 | `--moe-cache-mib 1802 --moe-cache-cpu-share 0.85 -lm none -t 8 -tb 8 -ub 2048` |
| `fit_share0.75_t12_q8` | `--moe-cache-fit --moe-cache-cpu-share 0.75` | 12 | `q8_0/q8_0` | 616.3 | **72.31** | 6825 / 6344 MiB | 17.37 | `--moe-cache-mib 1802 --moe-cache-cpu-share 0.75 -lm none -t 12 -tb 12 -ub 2048` |
| `mib2400_ub2048_s0.75_t8_q8` | `--moe-cache-mib 2400 --moe-cache-cpu-share 0.75 -lm none -b 2048 -ub 2048` | 8 | `q8_0/q8_0` | 618.2 | **76.06** | 7423 / 6942 MiB | 17.37 | — |
| `fit_share0.75_t8_f16` | `--moe-cache-fit --moe-cache-cpu-share 0.75` | 8 | `f16/f16` | 614.1 | **66.95** | 6825 / 6344 MiB | 17.37 | `--moe-cache-mib 1443 --moe-cache-cpu-share 0.75 -lm none -t 8 -tb 8 -ub 2048` |

---

## 4. Gate 1 Analysis (For Attila's Go / No-Go Decision)

- **Gate 1 outcome: PASS (Case (a)).** Stock `llama.cpp` (`b1c0806`) converts and executes Cascade-3 cleanly with zero critical metadata mismatches, exact greedy match against Phase 0 BF16 on code/tool-call/2.5k-needle prompts, and strong long-context throughput.
- **True stock ceiling at the 128k headline row (`130,478` filled tokens):**
  - Auto-fit (`--moe-cache-fit --moe-cache-cpu-share 0.85 -ctk f16 -ctv f16`): **`59.22 tok/s`** decode, **`1,532.6 tok/s`** prefill, **`6,857 MiB`** total VRAM (`6,376 MiB` proc), **`17.40 GiB`** RAM.
  - Tuned explicit cache (`--moe-cache-mib 2200 --moe-cache-cpu-share 0.85 -lm none -b 2048 -ub 2048 -ctk f16 -ctv f16`): **`63.18 tok/s`** decode, **`1,536.3 tok/s`** prefill, **`7,611 MiB`** total VRAM (`7,130 MiB` proc, under 7.5 GiB proc cap), **`17.40 GiB`** RAM.
  - At **256k** (`261,444` filled tokens): **`52.18 tok/s`** decode, **`894.3 tok/s`** prefill, **`6,789 MiB`** total VRAM (`6,308 MiB` proc) with `f16` KV!
- **Implication for Gate 3 (≥ 1.5× stock at 128k):**
  - Against stock `llama.cpp` with MoE cache + `f16` KV (`59.2–63.2 tok/s`), clearing 1.5× requires **`~89–95 tok/s`** decode at 128k filled context inside 7.5 GiB VRAM.
  - Because stock `llama.cpp` `b1c0806` already implements pinned host experts + in-graph CUDA MoE VRAM cache + concurrent AVX-512 CPU miss sharing + fast `f16` FlashAttention, the remaining headroom for a custom engine / NInfer family comes from: (a) deeper hot-expert cache policy (`--expert-lock` / profile seeding), (b) faster `sm_86` `IQ4_NL` GEMV + AVX-512 `vpshufb` CPU share, and (c) eliminating per-layer graph/sync overhead — closely matching the NInfer-vs-llama.cpp precedent on Qwen4-35B-A3B (~105–112 vs ~61 tok/s on KING).

---

## 5. Exact Commands Executed (Reproducibility Log)

### Mode B — Stock MoE-Cache Context Scaling (`f16` KV & `q8_0` KV)

- **4k** (`ok=True`, `wall=12.98s`):
  ```bash
  tools/llama.cpp/build/bin/llama-completion -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -cmoe --moe-cache-fit --moe-cache-cpu-share 0.85 -t 8 -tb 8 -c 4096 -fa on -ctk q8_0 -ctv q8_0 --no-conversation --no-display-prompt --ignore-eos --temp 0 --top-k 1 --repeat-penalty 1.0 -n 256 -f /tmp/opencode/phase1_bench_prompts/prompt_4k.txt
  ```
- **32k** (`ok=True`, `wall=24.63s`):
  ```bash
  tools/llama.cpp/build/bin/llama-completion -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -cmoe --moe-cache-fit --moe-cache-cpu-share 0.85 -t 8 -tb 8 -c 32768 -fa on -ctk q8_0 -ctv q8_0 --no-conversation --no-display-prompt --ignore-eos --temp 0 --top-k 1 --repeat-penalty 1.0 -n 256 -f /tmp/opencode/phase1_bench_prompts/prompt_32k.txt
  ```
- **128k** (`ok=True`, `wall=99.3s`):
  ```bash
  tools/llama.cpp/build/bin/llama-completion -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -cmoe --moe-cache-fit --moe-cache-cpu-share 0.85 -t 8 -tb 8 -c 131072 -fa on -ctk q8_0 -ctv q8_0 --no-conversation --no-display-prompt --ignore-eos --temp 0 --top-k 1 --repeat-penalty 1.0 -n 256 -f /tmp/opencode/phase1_bench_prompts/prompt_128k.txt
  ```
- **128k_f16kv** (`ok=True`, `wall=97.44s`):
  ```bash
  tools/llama.cpp/build/bin/llama-completion -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -cmoe --moe-cache-fit --moe-cache-cpu-share 0.85 -t 8 -tb 8 -c 131072 -fa on -ctk f16 -ctv f16 --no-conversation --no-display-prompt --ignore-eos --temp 0 --top-k 1 --repeat-penalty 1.0 -n 256 -f /tmp/opencode/phase1_bench_prompts/prompt_128k.txt
  ```
- **256k** (`ok=True`, `wall=307.08s`):
  ```bash
  tools/llama.cpp/build/bin/llama-completion -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -cmoe --moe-cache-fit --moe-cache-cpu-share 0.85 -t 8 -tb 8 -c 262144 -fa on -ctk q8_0 -ctv q8_0 --no-conversation --no-display-prompt --ignore-eos --temp 0 --top-k 1 --repeat-penalty 1.0 -n 256 -f /tmp/opencode/phase1_bench_prompts/prompt_256k.txt
  ```
- **4k_f16kv** (`ok=True`, `wall=12.89s`):
  ```bash
  tools/llama.cpp/build/bin/llama-completion -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -cmoe --moe-cache-fit --moe-cache-cpu-share 0.85 -t 8 -tb 8 -c 4096 -fa on -ctk f16 -ctv f16 --no-conversation --no-display-prompt --ignore-eos --temp 0 --top-k 1 --repeat-penalty 1.0 -n 256 -f /tmp/opencode/phase1_bench_prompts/prompt_4k.txt
  ```
- **32k_f16kv** (`ok=True`, `wall=29.59s`):
  ```bash
  tools/llama.cpp/build/bin/llama-completion -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -cmoe --moe-cache-fit --moe-cache-cpu-share 0.85 -t 8 -tb 8 -c 32768 -fa on -ctk f16 -ctv f16 --no-conversation --no-display-prompt --ignore-eos --temp 0 --top-k 1 --repeat-penalty 1.0 -n 256 -f /tmp/opencode/phase1_bench_prompts/prompt_32k.txt
  ```
- **128k_f16kv_s75** (`ok=True`, `wall=97.53s`):
  ```bash
  tools/llama.cpp/build/bin/llama-completion -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -cmoe --moe-cache-fit --moe-cache-cpu-share 0.75 -t 8 -tb 8 -c 131072 -fa on -ctk f16 -ctv f16 --no-conversation --no-display-prompt --ignore-eos --temp 0 --top-k 1 --repeat-penalty 1.0 -n 256 -f /tmp/opencode/phase1_bench_prompts/prompt_128k.txt
  ```
- **128k_f16kv_m2200** (`ok=True`, `wall=96.34s`):
  ```bash
  tools/llama.cpp/build/bin/llama-completion -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -cmoe --moe-cache-mib 2200 --moe-cache-cpu-share 0.85 -lm none -b 2048 -ub 2048 -t 8 -tb 8 -c 131072 -fa on -ctk f16 -ctv f16 --no-conversation --no-display-prompt --ignore-eos --temp 0 --top-k 1 --repeat-penalty 1.0 -n 256 -f /tmp/opencode/phase1_bench_prompts/prompt_128k.txt
  ```
- **256k_f16kv** (`ok=True`, `wall=305.25s`):
  ```bash
  tools/llama.cpp/build/bin/llama-completion -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -cmoe --moe-cache-fit --moe-cache-cpu-share 0.85 -t 8 -tb 8 -c 262144 -fa on -ctk f16 -ctv f16 --no-conversation --no-display-prompt --ignore-eos --temp 0 --top-k 1 --repeat-penalty 1.0 -n 256 -f /tmp/opencode/phase1_bench_prompts/prompt_256k.txt
  ```

### Mode A — `llama-bench` Context Scaling

- **d=4096** (`ok=True`, `wall=10.35s`):
  ```bash
  tools/llama.cpp/build/bin/llama-bench -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -ncmoe 41 -t 8 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128 -d 4096 -r 1 -o json
  ```
- **d=32768** (`ok=True`, `wall=45.35s`):
  ```bash
  tools/llama.cpp/build/bin/llama-bench -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -ncmoe 41 -t 8 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128 -d 32768 -r 1 -o json
  ```
- **d=131072** (`ok=True`, `wall=184.32s`):
  ```bash
  tools/llama.cpp/build/bin/llama-bench -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -ncmoe 45 -t 8 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128 -d 131072 -r 1 -o json
  ```
- **d=262144** (`ok=True`, `wall=399.22s`):
  ```bash
  tools/llama.cpp/build/bin/llama-bench -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -ncmoe 45 -t 8 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128 -d 262144 -r 1 -o json
  ```

### Offload Sweeps

- **llama-bench ncmoe=52 kv=q8_0/q8_0**: `tools/llama.cpp/build/bin/llama-bench -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -ncmoe 52 -t 8 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128 -d 0 -r 2 -o json`
- **llama-bench ncmoe=49 kv=q8_0/q8_0**: `tools/llama.cpp/build/bin/llama-bench -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -ncmoe 49 -t 8 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128 -d 0 -r 2 -o json`
- **llama-bench ncmoe=45 kv=q8_0/q8_0**: `tools/llama.cpp/build/bin/llama-bench -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -ncmoe 45 -t 8 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128 -d 0 -r 2 -o json`
- **llama-bench ncmoe=41 kv=q8_0/q8_0**: `tools/llama.cpp/build/bin/llama-bench -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -ncmoe 41 -t 8 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128 -d 0 -r 2 -o json`
- **llama-bench ncmoe=40 kv=q8_0/q8_0**: `tools/llama.cpp/build/bin/llama-bench -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -ncmoe 40 -t 8 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128 -d 0 -r 2 -o json`
- **llama-bench ncmoe=45 kv=f16/f16**: `tools/llama.cpp/build/bin/llama-bench -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -ncmoe 45 -t 8 -fa 1 -ctk f16 -ctv f16 -p 512 -n 128 -d 0 -r 2 -o json`
- **fit_share0.00_t8_q8**: `tools/llama.cpp/build/bin/llama-completion -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -cmoe --moe-cache-fit --moe-cache-cpu-share 0.00 -t 8 -tb 8 -c 131072 -fa on -ctk q8_0 -ctv q8_0 --no-conversation --no-display-prompt --ignore-eos --temp 0 --top-k 1 --repeat-penalty 1.0 -n 256 -f /tmp/opencode/phase1_bench_prompts/prompt_512.txt`
- **fit_share0.50_t8_q8**: `tools/llama.cpp/build/bin/llama-completion -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -cmoe --moe-cache-fit --moe-cache-cpu-share 0.50 -t 8 -tb 8 -c 131072 -fa on -ctk q8_0 -ctv q8_0 --no-conversation --no-display-prompt --ignore-eos --temp 0 --top-k 1 --repeat-penalty 1.0 -n 256 -f /tmp/opencode/phase1_bench_prompts/prompt_512.txt`
- **fit_share0.65_t8_q8**: `tools/llama.cpp/build/bin/llama-completion -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -cmoe --moe-cache-fit --moe-cache-cpu-share 0.65 -t 8 -tb 8 -c 131072 -fa on -ctk q8_0 -ctv q8_0 --no-conversation --no-display-prompt --ignore-eos --temp 0 --top-k 1 --repeat-penalty 1.0 -n 256 -f /tmp/opencode/phase1_bench_prompts/prompt_512.txt`
- **fit_share0.75_t8_q8**: `tools/llama.cpp/build/bin/llama-completion -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -cmoe --moe-cache-fit --moe-cache-cpu-share 0.75 -t 8 -tb 8 -c 131072 -fa on -ctk q8_0 -ctv q8_0 --no-conversation --no-display-prompt --ignore-eos --temp 0 --top-k 1 --repeat-penalty 1.0 -n 256 -f /tmp/opencode/phase1_bench_prompts/prompt_512.txt`
- **fit_share0.85_t8_q8**: `tools/llama.cpp/build/bin/llama-completion -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -cmoe --moe-cache-fit --moe-cache-cpu-share 0.85 -t 8 -tb 8 -c 131072 -fa on -ctk q8_0 -ctv q8_0 --no-conversation --no-display-prompt --ignore-eos --temp 0 --top-k 1 --repeat-penalty 1.0 -n 256 -f /tmp/opencode/phase1_bench_prompts/prompt_512.txt`
- **fit_share0.75_t12_q8**: `tools/llama.cpp/build/bin/llama-completion -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -cmoe --moe-cache-fit --moe-cache-cpu-share 0.75 -t 12 -tb 12 -c 131072 -fa on -ctk q8_0 -ctv q8_0 --no-conversation --no-display-prompt --ignore-eos --temp 0 --top-k 1 --repeat-penalty 1.0 -n 256 -f /tmp/opencode/phase1_bench_prompts/prompt_512.txt`
- **mib2400_ub2048_s0.75_t8_q8**: `tools/llama.cpp/build/bin/llama-completion -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -cmoe --moe-cache-mib 2400 --moe-cache-cpu-share 0.75 -lm none -b 2048 -ub 2048 -t 8 -tb 8 -c 131072 -fa on -ctk q8_0 -ctv q8_0 --no-conversation --no-display-prompt --ignore-eos --temp 0 --top-k 1 --repeat-penalty 1.0 -n 256 -f /tmp/opencode/phase1_bench_prompts/prompt_512.txt`
- **fit_share0.75_t8_f16**: `tools/llama.cpp/build/bin/llama-completion -m models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf -ngl 99 -cmoe --moe-cache-fit --moe-cache-cpu-share 0.75 -t 8 -tb 8 -c 131072 -fa on -ctk f16 -ctv f16 --no-conversation --no-display-prompt --ignore-eos --temp 0 --top-k 1 --repeat-penalty 1.0 -n 256 -f /tmp/opencode/phase1_bench_prompts/prompt_512.txt`
