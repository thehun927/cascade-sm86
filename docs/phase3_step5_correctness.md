# Phase 3 Step 5 — Quantized-Core `.c3k` Engine Correctness Report

**Evaluated:** 2026-12-19T19:23:23.781771+00:00
**Container:** `models/cascade3_iq4nl_qcore.c3k` (`shared_experts=IQ4_NL_SOA32`, `attention=IQ4_NL_SOA32` un-permuted Q/K, `lm_head=Q8_0_SOA32`, `Mamba-2=BF16`, `routers/norms/emb=BF16/F32`, `KV=BF16`)
**Baseline (Carbon's camouflage rule — see `docs/DEVELOPMENT.md`):** Direct comparison against frozen `tests/bf16_baseline/` (`manifest.json`, commit `a640d6a`, corpus BF16 PPL `35.070062`, `4,165` TF steps). **CPU oracle NOT used.**
**GPU Window (verified clean):** Start `NVIDIA GeForce RTX 3070, 8192 MiB, 346 MiB, 7509 MiB, 0 %` (['3326, /usr/bin/kwin_wayland, 47 MiB']) -> End `NVIDIA GeForce RTX 3070, 8192 MiB, 346 MiB, 7509 MiB, 0 %` (['3326, /usr/bin/kwin_wayland, 47 MiB']); the host's other GPU workloads stopped.

## 1. Kernel Unit Test & Isolated Layer-Type Invariance (Pre-Flight)

### Quantized-Core Kernel Unit Check (`--test-qcore-gemv`)
```text
[qcore lm_head       ] [131072,2688] Q8_0   cos=1.00000000 rel=2.52e-07 max=8.05e-07 | 1036.94 us (361.0 GB/s) | PASS
  [qcore L01_shared_up ] [  3712,2688] IQ4_NL cos=1.00000000 rel=8.72e-10 exact=3711/3712 |  25.75 us (218.0 GB/s) | PASS
  [qcore L01_shared_down] [  2688,3712] IQ4_NL cos=1.00000000 rel=0.00e+00 exact=2688/2688 |  28.97 us (193.7 GB/s) | PASS
  [qcore L20_shared_up ] [  3712,2688] IQ4_NL cos=1.00000000 rel=0.00e+00 exact=3712/3712 |  25.63 us (219.0 GB/s) | PASS
  [qcore L20_shared_down] [  2688,3712] IQ4_NL cos=1.00000000 rel=0.00e+00 exact=2688/2688 |  28.87 us (194.4 GB/s) | PASS
  [qcore L05_attn_q    ] [  4096,2688] IQ4_NL cos=1.00000000 rel=9.84e-06 exact=4095/4096 |  26.76 us (231.4 GB/s) | PASS
  [qcore L05_attn_k    ] [   256,2688] IQ4_NL cos=1.00000000 rel=0.00e+00 exact= 256/ 256 |   8.15 us ( 47.5 GB/s) | PASS
  [qcore L05_attn_v    ] [   256,2688] IQ4_NL cos=1.00000000 rel=0.00e+00 exact= 256/ 256 |   8.15 us ( 47.5 GB/s) | PASS
  [qcore L05_attn_o_res] [  2688,4096] IQ4_NL cos=1.00000000 rel=0.00e+00 exact=2688/2688 |  29.83 us (207.6 GB/s) | PASS
  [qcore L42_attn_o_res] [  2688,4096] IQ4_NL cos=1.00000000 rel=0.00e+00 exact=2688/2688 |  29.76 us (208.1 GB/s) | PASS
[qcore-gemv] Summary: 10/10 unit checks PASS
```

### Isolated Layer-Type Invariance & Quantization Delta (Step 5 `.c3k` vs Phase 2 BF16 Safetensors)

| Layer Family | Checked | Parity vs BF16 Safetensors | Notes |
|---|---:|---|---|
| Mamba-2 (Rule 3: `L00, L02` + `T=210` + states) | 10 tensors | **PASS (0.0 BIT-EXACT)** | Rule 3 BF16 weights & FP32 SSM scan strictly preserved (`max_abs = 0.00e+00`) |
| Embeddings & `norm_f` | 4 tensors (prefill & decode1) | **PASS (0.0 BIT-EXACT)** | Unquantized BF16/FP32 |
| MoE Router (`L01, L06, L51` prefill & decode1) | 6 checks (logits, top-6 idx/weights) | **PASS (0.0 BIT-EXACT)** | FP32 router + F32 bias preserved |
| `lm_head` (`Q8_0_SOA32` vs BF16) | 2 checks (prefill & decode1) | `cos = 0.99998305` (min) | `rel_l2 = 5.82e-03` (max), `0` NaN/Inf |
| Attention (`IQ4_NL`, 6 layers prefill & decode1) | 12 checks | `out_cos_min = 0.993722`, `mean = 0.998157` | `k_cos_min = 0.998606`, `v_cos_min = 0.991567` (Q/K un-permuted), `0` NaN/Inf |

| Isolated MoE Check (IQ4 Routed + IQ4 Shared vs BF16 Safetensors) | Router Exact | Output Cosine | Output Rel L2 | Output Max Abs | Non-Finite |
|---|---:|---:|---:|---:|---:|
| `prefill_L01` | `True` | `0.99817370` | `6.0518e-02` | `1.9531e-02` | `0` |
| `decode1_L01` | `True` | `0.99944826` | `3.3221e-02` | `8.7890e-03` | `0` |
| `prefill_L06` | `True` | `0.99287597` | `1.2112e-01` | `2.5000e-01` | `0` |
| `decode1_L06` | `True` | `0.99918542` | `4.0486e-02` | `1.8311e-02` | `0` |
| `prefill_L51` | `True` | `0.99928691` | `3.8402e-02` | `1.6000e+01` | `0` |
| `decode1_L51` | `True` | `0.99848764` | `5.4982e-02` | `4.0000e+00` | `0` |

## 2. Full 20-Prompt / 4,165-Step Correctness Summary (Direct vs Frozen `tests/bf16_baseline/`)

| Metric | Step 4 BF16-Core | Step 5 Quantized-Core | Notes |
|---|---:|---:|---|
| Non-finite logits (`545.9M` checked) | `0` | **`0`** | Zero NaN/Inf across entire suite |
| Teacher-forced next-token match vs `bf16_argmax_ids` | `4056/4165` (`97.38%`) | **`3968/4165` (`95.27%`)** | `197` mismatches; worst `chat_01_instruct_short` (`55/63` = `87.30%`) |
| 4,165-step TF top-5 cosine (mean / median / p05 / p01 / min) | `0.999666` / — / — / `0.997624` / `0.958451` | **`0.999235`** / `0.999565` / `0.997579` / **`0.994702`** / `0.974829` | Mean probe logit MAE = `0.8736` |
| Step-0 top-5 / top-64 cosine vs `bf16_baseline` (mean / min) | `0.999754` / `0.998089` | **`0.999570`** / `0.998119` | Top-64: mean `0.998589`, min `0.997216` |
| Corpus PPL (`18` prompts, `1727` shift tok) vs BF16 `35.070062` | `35.740477` (`+1.9116%`) | **`35.166029` (`+0.2736%`)** | `+0.002733` nats/tok |
| Single-prompt PPL delta (`|delta %|`, mean / median / max) | `4.56%` | `5.83%` / `4.28%` / **`+19.56%`** | Max on `state_02_arithmetic_think` (`63.7484` vs `53.3181`) |
| Mismatch margins (`cand_gap` median / p90 / max) | — | `0.5482` / `1.7942` / `4.9568` | BF16 margin at mismatches: median `0.4811`, p90 `1.6301` |
| Eval wall time (20 prompts, 4,165 steps) | `120.6s` | **`114.9s`** | Full streaming + graphs + enlarged cache |

## 3. Per-Prompt Breakdown (Direct vs Frozen `tests/bf16_baseline/`)

| Prompt | Cat | Prompt Toks | TF Match Step 5 | TF Match Step 4 | Step-0 Top-5 Cos | TF Top-5 Cos (Mean / Min) | BF16 PPL | Step 4 PPL | Step 5 PPL | PPL Delta (%) | NLL Delta | NaN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw_01_micro` | raw | 6 | `108/115` (93.91%) | `112/115` | `0.999864` | `0.998864` / `0.993199` | 76.4081 | 65.0396 | 73.1871 | -4.22% | -0.0431 | 0 |
| `raw_02_code_cont` | raw | 37 | `297/304` (97.70%) | `303/304` | `0.999882` | `0.999298` / `0.992285` | 2.4212 | 2.4261 | 2.4568 | +1.47% | +0.0146 | 0 |
| `raw_03_mamba_multichunk` | raw | 210 | `464/512` (90.62%) | `485/512` | `0.999840` | `0.998825` / `0.974829` | 24.0362 | 24.7644 | 26.5741 | +10.56% | +0.1004 | 0 |
| `chat_01_instruct_short` | chat | 40 | `55/63` (87.30%) | `58/63` | `0.999128` | `0.999201` / `0.996783` | 113.0182 | 111.2066 | 104.8884 | -7.19% | -0.0747 | 0 |
| `chat_02_think_logic` | chat | 67 | `476/512` (92.97%) | `492/512` | `0.999989` | `0.999297` / `0.989657` | 25.8591 | 25.2242 | 28.3770 | +9.74% | +0.0929 | 0 |
| `chat_03_multiturn_instruct` | chat | 87 | `28/28` (100.00%) | `28/28` | `0.999744` | `0.999178` / `0.996977` | 32.1962 | 30.7377 | 31.4369 | -2.36% | -0.0239 | 0 |
| `chat_04_json_structured` | chat | 79 | `33/33` (100.00%) | `33/33` | `0.999067` | `0.999302` / `0.995766` | 45.2140 | 48.3290 | 49.8897 | +10.34% | +0.0984 | 0 |
| `chat_05_tool_call` | chat | 381 | `52/52` (100.00%) | `52/52` | `0.999374` | `0.999262` / `0.993226` | 100.0004 | 107.2172 | 88.4552 | -11.55% | -0.1227 | 0 |
| `code_01_python_bugfix` | code | 89 | `280/289` (96.89%) | `283/289` | `0.999845` | `0.999240` / `0.995269` | 20.1088 | 21.5310 | 20.0909 | -0.09% | -0.0009 | 0 |
| `code_02_cuda_sm86` | code | 62 | `71/71` (100.00%) | `71/71` | `0.999934` | `0.999424` / `0.995837` | 59.2654 | 60.2710 | 55.1004 | -7.03% | -0.0729 | 0 |
| `code_03_git_diff` | code | 118 | `133/134` (99.25%) | `134/134` | `0.998119` | `0.999394` / `0.989770` | 9.7770 | 9.4502 | 10.2013 | +4.34% | +0.0425 | 0 |
| `code_04_think_algo` | code | 50 | `485/512` (94.73%) | `490/512` | `0.999965` | `0.999104` / `0.986678` | 74.4150 | 70.1039 | 73.6734 | -1.00% | -0.0100 | 0 |
| `term_01_systemd_debug` | terminal | 76 | `154/166` (92.77%) | `155/166` | `0.999604` | `0.999101` / `0.988547` | 69.0897 | 73.7115 | 67.3076 | -2.58% | -0.0261 | 0 |
| `term_02_bash_pipeline` | terminal | 53 | `38/41` (92.68%) | `39/41` | `0.999937` | `0.998922` / `0.990471` | 70.0445 | 69.6260 | 67.5487 | -3.56% | -0.0363 | 0 |
| `term_03_git_recovery` | terminal | 66 | `228/256` (89.06%) | `249/256` | `0.999984` | `0.999448` / `0.996034` | 52.3719 | 50.8471 | 53.8757 | +2.87% | +0.0283 | 0 |
| `state_01_registers` | state | 155 | `435/437` (99.54%) | `437/437` | `0.999660` | `0.999510` / `0.993375` | 5.9638 | 5.7677 | 6.2244 | +4.37% | +0.0428 | 0 |
| `state_02_arithmetic_think` | state | 84 | `504/512` (98.44%) | `508/512` | `0.999993` | `0.999364` / `0.992001` | 53.3181 | 57.3577 | 63.7484 | +19.56% | +0.1787 | 0 |
| `state_03_kv_mutations` | state | 85 | `38/38` (100.00%) | `37/38` | `0.999488` | `0.999379` / `0.997697` | 31.0666 | 30.3729 | 31.7538 | +2.21% | +0.0219 | 0 |
| `long_01_needle_2k` | long_context | 2466 | `31/31` (100.00%) | `31/31` | `0.998872` | `0.999434` / `0.996835` | null | null | null | null | null | 0 |
| `long_02_needle_8k` | long_context | 9888 | `58/59` (98.31%) | `59/59` | `0.999107` | `0.999493` / `0.994921` | null | null | null | null | null | 0 |
