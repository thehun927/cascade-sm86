# Phase 3 Step 4 — Streaming + Optimization Numerical Transparency Report

**Evaluated:** 2026-12-19T17:22:57.272741+00:00
**Config:** `pinned RAM + LRU VRAM cache + async PCIe + 8-core AVX-512 cpu_share=0.85 + CUDA graphs + FlashDecoding + sm_86 GEMVs`
**Baseline (Carbon's camouflage rule — see `docs/DEVELOPMENT.md`):** Direct comparison vs frozen `tests/bf16_baseline/` (commit `a640d6a`), verified side-by-side against Step 2 uncached baseline (`tests/phase3_step2_correctness.json`).
**GPU Window:** Start `NVIDIA GeForce RTX 3070, 8192 MiB, 603 MiB, 7251 MiB, 0 %` (['3326, /usr/bin/kwin_wayland, 58 MiB']) -> End `NVIDIA GeForce RTX 3070, 8192 MiB, 610 MiB, 7245 MiB, 0 %` (['3326, /usr/bin/kwin_wayland, 58 MiB']); the host's other GPU workloads stopped.

## 1. Side-by-Side Parity: Step 4 Streaming Engine vs Step 2 Uncached Engine (Both vs Frozen `tests/bf16_baseline/`)

| Metric | Step 2 (Uncached Sync mmap) | Step 4 (Pinned + LRU Cache + Async PCIe + CPU AVX-512 0.85 + Graphs + Opts) | Delta (Step 4 - Step 2) |
|---|---:|---:|---:|
| Non-finite logits (`545.9M` checked) | `0` | **`0`** | `0` |
| TF match vs `bf16_argmax_ids` | `4050/4165` (`97.24%`) | **`4056/4165` (`97.38%`)** | `+6` tok (`12/20` prompts exact same count) |
| 4,165-step TF top-5 cosine (mean) | `0.999674` | **`0.999666`** | `-0.000008` |
| 4,165-step TF top-5 cosine (`p01`) | `0.997543` | **`0.997624`** | `+0.000081` |
| Corpus PPL vs frozen BF16 (`35.070062`) | `35.973993` (`+2.5775%`) | **`35.740477` (`+1.9116%`)** | `-0.233516` |
| Eval wall time (20 prompts, 4,165 steps) | `357.3s` | **`120.6s`** | **`2.96x` faster** |

## 2. Per-Prompt Delta Check (Step 4 vs Step 2)

| Prompt | TF Match Step 4 | TF Match Step 2 | Diff | TF Cos Mean | IQ4 PPL Step 4 | IQ4 PPL Step 2 | NaN |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw_01_micro` | `112/115` (97.39%) | `112/115` | `+0` | `0.999563` | 65.0396 | 64.2852 | 0 |
| `raw_02_code_cont` | `303/304` (99.67%) | `303/304` | `+0` | `0.999611` | 2.4261 | 2.4378 | 0 |
| `raw_03_mamba_multichunk` | `485/512` (94.73%) | `485/512` | `+0` | `0.999538` | 24.7644 | 24.0944 | 0 |
| `chat_01_instruct_short` | `58/63` (92.06%) | `56/63` | `+2` | `0.999658` | 111.2066 | 109.5651 | 0 |
| `chat_02_think_logic` | `492/512` (96.09%) | `491/512` | `+1` | `0.999773` | 25.2242 | 24.8604 | 0 |
| `chat_03_multiturn_instruct` | `28/28` (100.00%) | `28/28` | `+0` | `0.999833` | 30.7377 | 30.9043 | 0 |
| `chat_04_json_structured` | `33/33` (100.00%) | `33/33` | `+0` | `0.999694` | 48.3290 | 47.2589 | 0 |
| `chat_05_tool_call` | `52/52` (100.00%) | `52/52` | `+0` | `0.999690` | 107.2172 | 111.9239 | 0 |
| `code_01_python_bugfix` | `283/289` (97.92%) | `286/289` | `-3` | `0.999666` | 21.5310 | 22.5385 | 0 |
| `code_02_cuda_sm86` | `71/71` (100.00%) | `71/71` | `+0` | `0.999645` | 60.2710 | 58.6587 | 0 |
| `code_03_git_diff` | `134/134` (100.00%) | `134/134` | `+0` | `0.999763` | 9.4502 | 9.6021 | 0 |
| `code_04_think_algo` | `490/512` (95.70%) | `491/512` | `-1` | `0.999623` | 70.1039 | 67.7925 | 0 |
| `term_01_systemd_debug` | `155/166` (93.37%) | `153/166` | `+2` | `0.999626` | 73.7115 | 73.1411 | 0 |
| `term_02_bash_pipeline` | `39/41` (95.12%) | `39/41` | `+0` | `0.999364` | 69.6260 | 66.4868 | 0 |
| `term_03_git_recovery` | `249/256` (97.27%) | `247/256` | `+2` | `0.999782` | 50.8471 | 50.6459 | 0 |
| `state_01_registers` | `437/437` (100.00%) | `435/437` | `+2` | `0.999808` | 5.7677 | 5.8999 | 0 |
| `state_02_arithmetic_think` | `508/512` (99.22%) | `507/512` | `+1` | `0.999597` | 57.3577 | 56.7479 | 0 |
| `state_03_kv_mutations` | `37/38` (97.37%) | `37/38` | `+0` | `0.999530` | 30.3729 | 30.8844 | 0 |
| `long_01_needle_2k` | `31/31` (100.00%) | `31/31` | `+0` | `0.999837` | null | null | 0 |
| `long_02_needle_8k` | `59/59` (100.00%) | `59/59` | `+0` | `0.999789` | null | null | 0 |
