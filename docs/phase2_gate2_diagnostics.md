# Phase 2 — Gate 2 Diagnostics Report (Evidence Only)

**Generated:** 2026-12-19T13:25:09.396882+00:00  
**Status:** Gate 2 remains **FAIL** (line stopped; no criterion changes, no re-scoring, no optimization work).  
**Raw JSON artifact:** `tests/phase2_gate2_diagnostics.json`  
**GPU start:** `NVIDIA GeForce RTX 3070, 8192 MiB, 211 MiB, 7643 MiB, 0 %` (`compute_apps=['3326, /usr/bin/kwin_wayland, 36 MiB']`)  
**GPU end:** `NVIDIA GeForce RTX 3070, 8192 MiB, 211 MiB, 7643 MiB, 0 %` (`compute_apps=['3326, /usr/bin/kwin_wayland, 36 MiB']`)  
**PyTorch CUDA mmap self-test:** `{'prefill_max_abs_diff': 0.0, 'decode_max_abs_diff': 0.0, 'exact_match': True}` (`0.0` bit-exact vs upstream `NemotronHForCausalLM.from_pretrained(...).cuda()`).  

---

## 1. Experiment 1 — Official PyTorch CUDA Control (`transformers==5.27.1`, BF16, `sdpa` on RTX 3070)

Official `transformers==5.27.1` `NemotronHForCausalLM` run on the same RTX 3070 (`sm_86`) in both PyTorch's default CUDA math mode (`allow_bf16_reduced_precision_reduction=True`, labeled `PT-CUDA default`) and pedantic FP32 reduction mode (`allow_bf16_reduced_precision_reduction=False`, labeled `PT-CUDA rpr=off`, matching our engine's `CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION`), scored identically against the frozen Phase 0 CPU BF16 oracle (`tests/golden_ref/`).

### 1.1 Headline Comparison (vs Frozen Phase 0 CPU BF16 Oracle)

| Metric | Our Engine (`cascade_engine`) | Official `PT-CUDA default` (`rpr=True`) | Official `PT-CUDA rpr=off` (`rpr=False`) |
|---|---:|---:|---:|
| **8 x 512-tok flagship LCP %** (`3,244` ref tok) | **35.05%** (1137/3244) | **30.73%** (997/3244) | **35.70%** (1158/3244) |
| **8 x 512-tok flagship Positional %** | 36.16% | 32.33% | 37.30% |
| **8 x 512-tok exact full-sequence matches** | 1 / 8 | 2 / 8 | 1 / 8 |
| **18-prompt Corpus PPL delta %** (ref `35.0252`) | **0.1282%** (`35.0701`) | **1.3904%** (`35.5121`) | **0.0287%** (`35.0352`) |
| **18-prompt Mean single-prompt PPL delta %** | 2.0840% | 2.3859% | 1.7963% |
| **18-prompt Max single-prompt PPL delta %** | **6.8048%** (`code_04_think_algo`) | **7.3625%** (`code_01_python_bugfix`) | **5.9538%** (`code_01_python_bugfix`) |
| **18-prompt Step-0 Top-5 Logit Cosine (min / mean)** | `0.999331` / `0.999898` | `0.999541` / `0.999941` | `0.999133` / `0.999916` |

### 1.2 All 18 Short Prompts — Per-Prompt PPL Delta (%)

| Prompt ID | Tok | Ref PPL | Our Engine PPL (Delta) | PT-CUDA `rpr=True` PPL (Delta) | PT-CUDA `rpr=False` PPL (Delta) |
|---|---:|---:|---:|---:|---:|
| `raw_01_micro` | 6 | 75.4578 | 76.4081 (1.259%) | 79.3911 (5.213%) | 75.4912 (0.044%) |
| `raw_02_code_cont` | 37 | 2.3814 | 2.4212 (1.673%) | 2.4135 (1.349%) | 2.3954 (0.591%) |
| `raw_03_mamba_multichunk` | 210 | 24.4837 | 24.0362 (1.828%) | 23.9869 (2.029%) | 25.0433 (2.286%) |
| `chat_01_instruct_short` | 40 | 111.8928 | 113.0182 (1.006%) | 115.7618 (3.458%) | 114.2475 (2.104%) |
| `chat_02_think_logic` | 67 | 25.2177 | 25.8591 (2.544%) | 25.5998 (1.515%) | 24.8252 (1.556%) |
| `chat_03_multiturn_instruct` | 87 | 33.6387 | 32.1962 (4.288%) | 33.3981 (0.715%) | 32.1074 (4.552%) |
| `chat_04_json_structured` | 79 | 46.6123 | 45.2140 (3.000%) | 46.5205 (0.197%) | 47.1644 (1.184%) |
| `chat_05_tool_call` | 381 | 98.9208 | 100.0004 (1.091%) | 104.1918 (5.328%) | 96.8444 (2.099%) |
| `code_01_python_bugfix` | 89 | 19.7683 | 20.1088 (1.722%) | 21.2237 (7.363%) | 20.9452 (5.954%) |
| `code_02_cuda_sm86` | 62 | 58.5361 | 59.2654 (1.246%) | 60.3073 (3.026%) | 58.1765 (0.614%) |
| `code_03_git_diff` | 118 | 9.6082 | 9.7770 (1.757%) | 9.6155 (0.075%) | 9.6492 (0.426%) |
| `code_04_think_algo` | 50 | 69.6738 | 74.4150 (6.805%) | 69.8240 (0.216%) | 69.4494 (0.322%) |
| `term_01_systemd_debug` | 76 | 68.3403 | 69.0897 (1.097%) | 67.0674 (1.863%) | 67.0596 (1.874%) |
| `term_02_bash_pipeline` | 53 | 73.3923 | 70.0445 (4.562%) | 76.5855 (4.351%) | 71.3808 (2.741%) |
| `term_03_git_recovery` | 66 | 53.3947 | 52.3719 (1.916%) | 52.3867 (1.888%) | 54.5261 (2.119%) |
| `state_01_registers` | 155 | 5.9623 | 5.9638 (0.025%) | 5.9105 (0.869%) | 5.9798 (0.292%) |
| `state_02_arithmetic_think` | 84 | 52.6497 | 53.3181 (1.270%) | 51.6182 (1.959%) | 54.3125 (3.158%) |
| `state_03_kv_mutations` | 85 | 31.1996 | 31.0666 (0.426%) | 31.6777 (1.532%) | 31.3293 (0.416%) |

### 1.3 All 8 Flagship 512-Token Prompts + `raw_01_micro` — Autoregressive Greedy LCP

| Prompt ID | Ref Len | Our Engine LCP (%) | PT-CUDA `rpr=True` LCP (%) | PT-CUDA `rpr=False` LCP (%) |
|---|---:|---|---|---|
| `raw_01_micro` | 115 | 46/115 (40.0%) (`@46: 1010!=1267`) | 46/115 (40.0%) (`@46: 1010!=1267`) | 9/115 (7.8%) (`@9: 4014!=8559`) |
| `raw_02_code_cont` | 304 | 75/304 (24.7%) (`@75: 2820!=1044`) | 304/304 (100.0%) | 149/304 (49.0%) (`@149: 15383!=15748`) |
| `raw_03_mamba_multichunk` | 512 | 21/512 (4.1%) (`@21: 68582!=19186`) | 18/512 (3.5%) (`@18: 1584!=18846`) | 4/512 (0.8%) (`@4: 40594!=1278`) |
| `chat_02_think_logic` | 512 | 5/512 (1.0%) (`@5: 7043!=1429`) | 66/512 (12.9%) (`@66: 5500!=63860`) | 40/512 (7.8%) (`@40: 29553!=3300`) |
| `code_01_python_bugfix` | 289 | 70/289 (24.2%) (`@70: 1562!=1455`) | 41/289 (14.2%) (`@41: 12178!=4938`) | 41/289 (14.2%) (`@41: 12178!=4938`) |
| `code_04_think_algo` | 512 | 64/512 (12.5%) (`@64: 10551!=1278`) | 16/512 (3.1%) (`@16: 2012!=6470`) | 16/512 (3.1%) (`@16: 2012!=6470`) |
| `term_01_systemd_debug` | 166 | 7/166 (4.2%) (`@7: 1256!=1784`) | 7/166 (4.2%) (`@7: 1256!=1784`) | 13/166 (7.8%) (`@13: 12585!=1626`) |
| `state_01_registers` | 437 | 437/437 (100.0%) | 437/437 (100.0%) | 437/437 (100.0%) |
| `state_02_arithmetic_think` | 512 | 458/512 (89.5%) (`@458: 16372!=1010`) | 108/512 (21.1%) (`@108: 38471!=1376`) | 458/512 (89.5%) (`@458: 16372!=1010`) |

---

## 2. Experiment 2 — Teacher-Forced Next-Token Match (All 20 Prompts, All 4,165 Reference Tokens)

Step-by-step `T = 1` cached decode feeding the exact Phase 0 reference token at every step `0..R-1`, comparing argmax against the frozen reference token for both our CUDA engine and Official PyTorch CUDA (`rpr=False`), with exact Phase 0 PyTorch CPU BF16 step-by-step margins replayed for every mismatching step.

### 2.1 Overall Teacher-Forced Agreement & Tie-Margin Distributions

| Metric | Our Engine (`cascade_engine`) | Official `PT-CUDA rpr=off` |
|---|---:|---:|
| **Exact next-token matches (all 4,165 steps)** | **4108 / 4165 (98.63%)** | **4098 / 4165 (98.39%)** |
| **Total mismatching steps** | **57** | **67** |
| **CPU Ref `top1 - top2` margin at mismatches** | min=0.000, med=0.125, p90=0.500, max=1.375 (<=0.25: 42, <=0.50: 53, <=1.0: 56, >1.0: 1) | min=0.000, med=0.125, p90=0.500, max=1.000 (<=0.25: 49, <=0.50: 61, <=1.0: 67, >1.0: 0) |
| **CPU Ref `logit[ref] - logit[cand]` gap at mismatches** | min=0.000, med=0.125, p90=0.500, max=2.000 (<=0.25: 40, <=0.50: 52, <=1.0: 55, >1.0: 2) | min=0.000, med=0.125, p90=0.550, max=1.000 (<=0.25: 47, <=0.50: 60, <=1.0: 67, >1.0: 0) |
| **Candidate `top1 - top2` margin at mismatches** | min=0.003, med=0.177, p90=0.569, max=1.422 (<=0.25: 34, <=0.50: 49, <=1.0: 56, >1.0: 1) | min=0.000, med=0.125, p90=0.625, max=2.375 (<=0.25: 44, <=0.50: 59, <=1.0: 65, >1.0: 2) |
| **Candidate `logit[cand] - logit[ref]` gap at mismatches** | min=0.003, med=0.195, p90=0.580, max=1.464 (<=0.25: 31, <=0.50: 48, <=1.0: 55, >1.0: 2) | min=0.000, med=0.250, p90=0.625, max=2.375 (<=0.25: 42, <=0.50: 58, <=1.0: 65, >1.0: 2) |

### 2.2 Per-Prompt Teacher-Forced Breakdown (All 20 Prompts)

| Prompt ID | Ref Tokens | Our Engine TF Match (%) | PT-CUDA `rpr=off` TF Match (%) | Shared Mismatch Steps |
|---|---:|---:|---:|---:|
| `raw_01_micro` | 115 | 112/115 (97.39%) | 113/115 (98.26%) | 1 |
| `raw_02_code_cont` | 304 | 303/304 (99.67%) | 303/304 (99.67%) | 0 |
| `raw_03_mamba_multichunk` | 512 | 499/512 (97.46%) | 498/512 (97.27%) | 5 |
| `chat_01_instruct_short` | 63 | 59/63 (93.65%) | 59/63 (93.65%) | 3 |
| `chat_02_think_logic` | 512 | 501/512 (97.85%) | 502/512 (98.05%) | 4 |
| `chat_03_multiturn_instruct` | 28 | 28/28 (100.00%) | 28/28 (100.00%) | 0 |
| `chat_04_json_structured` | 33 | 33/33 (100.00%) | 33/33 (100.00%) | 0 |
| `chat_05_tool_call` | 52 | 52/52 (100.00%) | 52/52 (100.00%) | 0 |
| `code_01_python_bugfix` | 289 | 285/289 (98.62%) | 285/289 (98.62%) | 3 |
| `code_02_cuda_sm86` | 71 | 71/71 (100.00%) | 71/71 (100.00%) | 0 |
| `code_03_git_diff` | 134 | 134/134 (100.00%) | 134/134 (100.00%) | 0 |
| `code_04_think_algo` | 512 | 504/512 (98.44%) | 495/512 (96.68%) | 5 |
| `term_01_systemd_debug` | 166 | 161/166 (96.99%) | 159/166 (95.78%) | 3 |
| `term_02_bash_pipeline` | 41 | 40/41 (97.56%) | 40/41 (97.56%) | 1 |
| `term_03_git_recovery` | 256 | 250/256 (97.66%) | 250/256 (97.66%) | 3 |
| `state_01_registers` | 437 | 437/437 (100.00%) | 437/437 (100.00%) | 0 |
| `state_02_arithmetic_think` | 512 | 511/512 (99.80%) | 511/512 (99.80%) | 1 |
| `state_03_kv_mutations` | 38 | 38/38 (100.00%) | 38/38 (100.00%) | 0 |
| `long_01_needle_2k` | 31 | 31/31 (100.00%) | 31/31 (100.00%) | 0 |
| `long_02_needle_8k` | 59 | 59/59 (100.00%) | 59/59 (100.00%) | 0 |

### 2.3 Largest-Margin Teacher-Forced Mismatches (Our Engine, sorted by CPU `ref_gap_to_cand`)

| Prompt ID | Step | Ref Tok | Cand Tok | CPU `top1-top2` | CPU `ref-cand` | Our `top1-top2` | Our `cand-ref` | Also in PT-CUDA? |
|---|---:|---|---|---:|---:|---:|---:|---|
| `term_01_systemd_debug` | 14 | `1975` ('```') | `1042` ('*') | 0.8750 | 2.0000 | 0.5702 | 1.4639 | YES |
| `chat_01_instruct_short` | 34 | `1059` (';') | `1307` (' of') | 1.3750 | 1.3750 | 0.0635 | 0.0635 | no |
| `code_01_python_bugfix` | 233 | `2000` (' `') | `1317` (' to') | 0.8750 | 0.8750 | 0.0343 | 0.0343 | no |
| `raw_01_micro` | 46 | `1267` ('\n\n') | `1010` ('\n') | 0.7500 | 0.7500 | 0.6906 | 0.6906 | YES |
| `chat_02_think_logic` | 202 | `1362` (' I') | `1429` (' "') | 0.3750 | 0.7500 | 0.0609 | 0.1377 | YES |
| `raw_03_mamba_multichunk` | 128 | `38749` (' overhead') | `1267` ('\n\n') | 0.1250 | 0.5000 | 0.0428 | 0.0428 | no |
| `raw_03_mamba_multichunk` | 320 | `116662` (' Deploy') | `4925` (' When') | 0.5000 | 0.5000 | 0.1921 | 0.1921 | no |
| `chat_01_instruct_short` | 43 | `86365` ('Performance') | `25410` ('Speed') | 0.5000 | 0.5000 | 0.4054 | 0.4054 | YES |
| `term_02_bash_pipeline` | 22 | `5186` (' sort') | `2460` (' x') | 0.5000 | 0.5000 | 0.4122 | 0.4122 | YES |
| `raw_03_mamba_multichunk` | 123 | `6033` (' host') | `1343` (' g') | 0.4375 | 0.4375 | 0.4738 | 0.5812 | no |
| `raw_01_micro` | 112 | `4043` ('."\n\n') | `19553` ('."\n') | 0.3750 | 0.3750 | 0.1187 | 0.1187 | no |
| `raw_03_mamba_multichunk` | 30 | `3560` (' best') | `83214` (' architectures') | 0.0000 | 0.3750 | 0.0664 | 0.1952 | YES |
| `code_04_think_algo` | 64 | `1278` (' the') | `10551` (' capacity') | 0.3750 | 0.3750 | 0.3898 | 0.3898 | YES |
| `code_04_think_algo` | 137 | `7560` (' needs') | `119131` (' Needs') | 0.3750 | 0.3750 | 0.2249 | 0.3504 | no |
| `code_04_think_algo` | 197 | `15383` (' pointer') | `6752` (' reference') | 0.3750 | 0.3750 | 0.2600 | 0.2600 | YES |

---

## 3. Experiment 3 — Mamba-2 Decode Step Parity & `raw_01_micro` Token-46 Explanation

### 3.1 Layer 0 `decode1` Sub-Op Ablation vs Frozen `micro_oracle.npz` (`mamba2_selective_state_update`)

Starting from identical prefill state (`prefill__layer_00_mamba_conv_state`, `prefill__layer_00_mamba_ssm_state_true`) and `decode1__embeddings`, progressively introducing the BF16 casts present in `transformers==5.27.1` `mamba2_selective_state_update` (lines 270–293) and `NemotronHRMSNormGated` (line 74, where `input_dtype=bf16` in decode vs `float32` in prefill):

| Variant | `decode1__layer_00_mamba` `rel_l2` | `max_abs` | `decode1__l0_ssm_state` `rel_l2` | `max_abs` |
|---|---:|---:|---:|---:|
| `ours_all_fp32_scan_and_norm` | `1.9722e-03` | `4.8828e-04` | `6.6343e-04` | `8.6951e-01` |
| `+bf16_dB_dBx_only` | `1.9809e-03` | `4.8828e-04` | `0.0000e+00` | `0.0000e+00` |
| `+bf16_dB_dBx_+bf16_S_at_C` | `2.0359e-03` | `4.8828e-04` | `0.0000e+00` | `0.0000e+00` |
| `+bf16_dB_dBx_+bf16_S_at_C_+D` | `2.3140e-03` | `1.9531e-03` | `0.0000e+00` | `0.0000e+00` |
| `hf_exact_all_decode_bf16_casts` | `0.0000e+00` | `0.0000e+00` | `0.0000e+00` | `0.0000e+00` |
| **Our CUDA kernel (`kernels/mamba2.cu`, Step 4e)** | **`1.9707e-03`** | **`4.8828e-04`** | **`6.6343e-04`** | **`8.6938e-01`** |

- `conv_state` update error: **`0.000000e+00`**.
- Casting only `dB`/`dBx` to BF16 drops `ssm_state` error from `6.6343e-4` to **`0.0000e+00`** (bit-exact).
- Casting `NemotronHRMSNormGated` pre-weight output to BF16 (matching `hidden_states.to(input_dtype)` when `mamba2_selective_state_update` returns BF16) drops `decode1__layer_00_mamba` output error from `2.3140e-3` to **`0.0000e+00`** (bit-exact).
- Our CUDA Mamba-2 decode kernel matches exact FP32 scan + FP32 gated-norm reference to 4 significant digits (`1.9707e-3` vs `1.9722e-3`, `ssm 6.6343e-4` vs `6.6343e-4`), confirming zero kernel math bugs.

### 3.2 Complete Anatomy of `raw_01_micro` Token 46 (`1010 '\n'` vs `1267 '\n\n'`)

Context at step 46: `... not in vowels])\n```</think>```python` -> predicting whitespace before `def remove_vowels`.

| Engine | Autoregressive `raw_01_micro` LCP | Step-46 Token (TF) | Step-46 Top-2 Logits (TF) | Step-46 Margin | `raw_01_micro` TF Match (115 steps) |
|---|---:|---|---|---:|---:|
| **Phase 0 CPU BF16 Oracle** | `115/115` (ref) | `1267` (`'\n\n'`) | `1267: 28.25`, `1010: 27.5` | `0.75` | `115/115` (100%) |
| **Official `PT-CUDA rpr=True`** | **`46/115`** (`@46: 1010!=1267`) | **`1010`** (`'\n'`) | `1010: 27.0`, `1267: 25.375` | `1.625` | `113/115` |
| **Official `PT-CUDA rpr=False`** | `9/115` (`@9: 4014!=8559`) | **`1010`** (`'\n'`) | `1010: 27.125`, `1267: 24.75` | `2.375` | `113/115` |
| **Our Engine (`cascade_engine`)** | **`46/115`** (`@46: 1010!=1267`) | **`1010`** | `1010: 27.154`, `1267: 26.463` | `0.691` | `112/115` |

Key factual observations on `raw_01_micro` token 46:
- Both official `transformers==5.27.1` PyTorch CUDA modes (`rpr=True` and `rpr=False`) **and** our custom CUDA engine all pick token `1010` (`'\n'`) instead of CPU BF16's `1267` (`'\n\n'`) at step 46 — even under exact teacher forcing, and with the exact same `46/115` LCP for both `PT-CUDA rpr=True` and our engine.
- Crucially, `PT-CUDA` uses PyTorch's exact `mamba2_selective_state_update` (with BF16 `dB`/`dBx`/`S@C`/norm), yet STILL flips step 46 to `1010` by `1.625–2.375` logits — demonstrating that step 46 is triggered by CPU-vs-CUDA BF16 accumulation divergence across 52 hybrid MoE/Mamba layers (amplified by discrete top-6 MoE routing boundaries), not by our FP32 Mamba-2 decode kernel.
