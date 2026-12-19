# Phase 2 — Gate 2 Verification Report (BF16 sm_86 Correctness Skeleton)

**Generated:** 2026-12-19T12:13:09.218372+00:00  
**Binary:** `build/cascade_engine` (`sm_86`, BF16 safetensors end-to-end)  
**Wall time:** `1896.3s` (`20` prompts)  
**GPU start:** `NVIDIA GeForce RTX 3070, 8192 MiB, 247 MiB, 7608 MiB, 0 %` (`compute_apps=['3326, /usr/bin/kwin_wayland, 38 MiB']`)  
**GPU end:** `NVIDIA GeForce RTX 3070, 8192 MiB, 211 MiB, 7644 MiB, 0 %` (`compute_apps=['3326, /usr/bin/kwin_wayland, 36 MiB']`)  

## Gate 2 Verdict: **FAIL**

| Criterion | Threshold | Measured | Status |
|---|---|---|---|
| 1. Greedy token match (all 20 golden prompts, LCP / total ref tok) | >= 99.0% | **40.46%** (1685/4165; pos-match 42.09%) | **FAIL** |
| 1b. Greedy token match (8 x 512-token flagship prompts, LCP / ref tok) | >= 99.0% | **35.05%** (1137/3244; pos-match 36.16%) | **FAIL** |
| 2. Top-5 logit cosine (18 short prompts, step-0 min / mean) | >= 0.999 | min **0.999331** / mean **0.999898** (matched multi-step min **0.999262**) | **PASS** |
| 3. Perplexity delta vs reference (18 short prompts, corpus / max-prompt) | <= 1.0% | corpus **0.1282%** (cand `35.070062` vs ref `35.025155`); max single-prompt **6.8048%** (code_04_think_algo) | **FAIL** |

## Per-Prompt Results

| Prompt ID | Prompt Tok | Max New | Ref / Cand Len | Exact | LCP (%) | Step-0 Top-5 Cos | Ref PPL | Cand PPL | PPL Delta (%) | First Diff |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `raw_01_micro` | 6 | 256 | 115 / 83 | no | 46 (40.0%) | 0.999997 | 75.4578 | 76.4081 | 1.2594% | step 46: 1010 vs 1267 |
| `raw_02_code_cont` | 37 | 512 | 304 / 279 | no | 75 (24.7%) | 0.999980 | 2.3814 | 2.4212 | 1.6726% | step 75: 2820 vs 1044 |
| `raw_03_mamba_multichunk` | 210 | 512 | 512 / 512 | no | 21 (4.1%) | 0.999782 | 24.4837 | 24.0362 | 1.8280% | step 21: 68582 vs 19186 |
| `chat_01_instruct_short` | 40 | 256 | 63 / 65 | no | 34 (54.0%) | 0.999647 | 111.8928 | 113.0182 | 1.0058% | step 34: 1307 vs 1059 |
| `chat_02_think_logic` | 67 | 512 | 512 / 512 | no | 5 (1.0%) | 0.999990 | 25.2177 | 25.8591 | 2.5437% | step 5: 7043 vs 1429, margin=0.25 |
| `chat_03_multiturn_instruct` | 87 | 256 | 28 / 28 | YES | 28 (100.0%) | 0.999920 | 33.6387 | 32.1962 | 4.2880% | — |
| `chat_04_json_structured` | 79 | 256 | 33 / 33 | YES | 33 (100.0%) | 0.999970 | 46.6123 | 45.2140 | 2.9998% | — |
| `chat_05_tool_call` | 381 | 256 | 52 / 52 | YES | 52 (100.0%) | 0.999841 | 98.9208 | 100.0004 | 1.0914% | — |
| `code_01_python_bugfix` | 89 | 512 | 289 / 292 | no | 70 (24.2%) | 0.999969 | 19.7683 | 20.1088 | 1.7225% | step 70: 1562 vs 1455 |
| `code_02_cuda_sm86` | 62 | 256 | 71 / 71 | YES | 71 (100.0%) | 0.999983 | 58.5361 | 59.2654 | 1.2460% | — |
| `code_03_git_diff` | 118 | 256 | 134 / 134 | YES | 134 (100.0%) | 0.999986 | 9.6082 | 9.7770 | 1.7566% | — |
| `code_04_think_algo` | 50 | 512 | 512 / 512 | no | 64 (12.5%) | 0.999996 | 69.6738 | 74.4150 | 6.8048% | step 64: 10551 vs 1278 |
| `term_01_systemd_debug` | 76 | 512 | 166 / 123 | no | 7 (4.2%) | 0.999954 | 68.3403 | 69.0897 | 1.0966% | step 7: 1256 vs 1784, margin=0.25 |
| `term_02_bash_pipeline` | 53 | 256 | 41 / 43 | no | 22 (53.7%) | 0.999331 | 73.3923 | 70.0445 | 4.5616% | step 22: 2460 vs 5186 |
| `term_03_git_recovery` | 66 | 256 | 256 / 256 | no | 0 (0.0%) | 0.999961 | 53.3947 | 52.3719 | 1.9155% | step 0: 2892 vs 11745, margin=0.25 |
| `state_01_registers` | 155 | 512 | 437 / 437 | YES | 437 (100.0%) | 0.999876 | 5.9623 | 5.9638 | 0.0245% | — |
| `state_02_arithmetic_think` | 84 | 512 | 512 / 512 | no | 458 (89.5%) | 0.999991 | 52.6497 | 53.3181 | 1.2696% | step 458: 16372 vs 1010 |
| `state_03_kv_mutations` | 85 | 256 | 38 / 38 | YES | 38 (100.0%) | 0.999984 | 31.1996 | 31.0666 | 0.4261% | — |
| `long_01_needle_2k` | 2466 | 128 | 31 / 31 | YES | 31 (100.0%) | 0.999968 | — | — | — | — |
| `long_02_needle_8k` | 9888 | 128 | 59 / 59 | YES | 59 (100.0%) | 0.999968 | — | — | — | — |
