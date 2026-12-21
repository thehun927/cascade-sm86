# Phase 3 Step 2 — IQ4_NL Dequant GEMV & `.c3k` Engine Correctness Report

**Evaluated:** 2026-12-19T16:06:55.858211+00:00
**Container:** `models/cascade3_iq4nl_bf16core.c3k` (`19.496 GiB`, 32-wide `IQ4_NL_SOA32` routed experts + bit-exact BF16/F32 core)
**Baseline (Carbon's camouflage rule — see `docs/DEVELOPMENT.md`):** Direct comparison against frozen `tests/bf16_baseline/` (`manifest.json`, commit `a640d6a`, corpus BF16 PPL `35.070062`, `4,165` TF steps). **CPU oracle NOT used.**
**GPU Window (verified clean):** Start `NVIDIA GeForce RTX 3070, 8192 MiB, 244 MiB, 7611 MiB, 0 %` (['3326, /usr/bin/kwin_wayland, 36 MiB']) -> End `NVIDIA GeForce RTX 3070, 8192 MiB, 243 MiB, 7612 MiB, 0 %` (['3326, /usr/bin/kwin_wayland, 36 MiB']); the host's other GPU workloads stopped.

## 1. Kernel Unit Test & Layer-Type Invariance (Pre-Flight)

### Custom `sm_86` `gemv_iq4_nl_bf16` Unit Check (`--test-iq4-gemv`)
```text
[L01 E000 up_M1  ] vs_CPU64: cos=1.00000000 rel_l2=0.00e+00 exact=1856/1856 | vs_deqSGEMM: cos=1.00000000 rel_l2=0.00e+00 exact=1856/1856 | PASS
  [L01 E000 down_M1] vs_CPU64: cos=1.00000000 rel_l2=8.90e-05 exact=2687/2688 | vs_deqSGEMM: cos=1.00000000 rel_l2=0.00e+00 exact=2688/2688 | PASS
  [L01 E042 up_M1  ] vs_CPU64: cos=1.00000000 rel_l2=0.00e+00 exact=1856/1856 | vs_deqSGEMM: cos=1.00000000 rel_l2=0.00e+00 exact=1856/1856 | PASS
  [L01 E042 down_M1] vs_CPU64: cos=1.00000000 rel_l2=0.00e+00 exact=2688/2688 | vs_deqSGEMM: cos=1.00000000 rel_l2=1.05e-05 exact=2685/2688 | PASS
  [L01 E127 up_M1  ] vs_CPU64: cos=1.00000000 rel_l2=0.00e+00 exact=1856/1856 | vs_deqSGEMM: cos=1.00000000 rel_l2=0.00e+00 exact=1856/1856 | PASS
  [L01 E127 down_M1] vs_CPU64: cos=1.00000000 rel_l2=0.00e+00 exact=2688/2688 | vs_deqSGEMM: cos=1.00000000 rel_l2=0.00e+00 exact=2688/2688 | PASS
  [L20 E000 up_M1  ] vs_CPU64: cos=1.00000000 rel_l2=5.68e-05 exact=1854/1856 | vs_deqSGEMM: cos=1.00000000 rel_l2=0.00e+00 exact=1856/1856 | PASS
  [L20 E000 down_M1] vs_CPU64: cos=1.00000000 rel_l2=5.42e-06 exact=2687/2688 | vs_deqSGEMM: cos=1.00000000 rel_l2=0.00e+00 exact=2688/2688 | PASS
  [L20 E042 up_M1  ] vs_CPU64: cos=1.00000000 rel_l2=0.00e+00 exact=1856/1856 | vs_deqSGEMM: cos=1.00000000 rel_l2=4.89e-06 exact=1853/1856 | PASS
  [L20 E042 down_M1] vs_CPU64: cos=1.00000000 rel_l2=0.00e+00 exact=2688/2688 | vs_deqSGEMM: cos=1.00000000 rel_l2=8.36e-08 exact=2686/2688 | PASS
  [L20 E042 up_M4  ] vs_CPU64: cos=1.00000000 rel_l2=0.00e+00 exact=7424/7424 | vs_deqSGEMM: cos=1.00000000 rel_l2=1.95e-05 exact=7422/7424 | PASS
  [L20 E042 down_M4] vs_CPU64: cos=1.00000000 rel_l2=1.03e-05 exact=10750/10752 | vs_deqSGEMM: cos=1.00000000 rel_l2=2.05e-05 exact=10749/10752 | PASS
  [L20 E127 up_M1  ] vs_CPU64: cos=1.00000000 rel_l2=0.00e+00 exact=1856/1856 | vs_deqSGEMM: cos=1.00000000 rel_l2=0.00e+00 exact=1856/1856 | PASS
  [L20 E127 down_M1] vs_CPU64: cos=1.00000000 rel_l2=3.92e-08 exact=2687/2688 | vs_deqSGEMM: cos=1.00000000 rel_l2=8.82e-08 exact=2685/2688 | PASS
  [L51 E000 up_M1  ] vs_CPU64: cos=1.00000000 rel_l2=0.00e+00 exact=1856/1856 | vs_deqSGEMM: cos=1.00000000 rel_l2=0.00e+00 exact=1856/1856 | PASS
  [L51 E000 down_M1] vs_CPU64: cos=1.00000000 rel_l2=0.00e+00 exact=2688/2688 | vs_deqSGEMM: cos=1.00000000 rel_l2=0.00e+00 exact=2688/2688 | PASS
  [L51 E042 up_M1  ] vs_CPU64: cos=1.00000000 rel_l2=0.00e+00 exact=1856/1856 | vs_deqSGEMM: cos=1.00000000 rel_l2=0.00e+00 exact=1856/1856 | PASS
  [L51 E042 down_M1] vs_CPU64: cos=1.00000000 rel_l2=2.45e-06 exact=2686/2688 | vs_deqSGEMM: cos=1.00000000 rel_l2=2.45e-06 exact=2686/2688 | PASS
  [L51 E127 up_M1  ] vs_CPU64: cos=1.00000000 rel_l2=0.00e+00 exact=1856/1856 | vs_deqSGEMM: cos=1.00000000 rel_l2=0.00e+00 exact=1856/1856 | PASS
  [L51 E127 down_M1] vs_CPU64: cos=1.00000000 rel_l2=0.00e+00 exact=2688/2688 | vs_deqSGEMM: cos=1.00000000 rel_l2=0.00e+00 exact=2688/2688 | PASS
[iq4-bench] up_proj    [1, 2688] x [1856, 2688]: 14.16 us/call (198.8 GB/s effective VRAM/L2)
[iq4-bench] down_proj  [1, 1856] x [2688, 1856]: 12.74 us/call (221.0 GB/s effective VRAM/L2)
[iq4-gemv] Summary: 20/20 unit checks PASS
```

### Isolated Layer-Type Invariance (`.c3k` vs Phase 2 BF16 Safetensors)

| Layer Family | Checked | Bit-Exact vs BF16 Safetensors | Notes |
|---|---:|---|---|
| Attention (`L05, L12, L19, L26, L33, L42`) | 36 tensors (out + K/V caches) | **PASS (0.0)** | Un-permuted Q/K & cuBLAS pedantic preserved (`max_abs = 0.00e+00`) |
| Mamba-2 (`L00, L02` + `T=210` multichunk + states) | 10 tensors | **PASS (0.0)** | Rule 3 BF16 weights & FP32 SSM scan preserved (`max_abs = 0.00e+00`) |
| MoE Router (`L01, L06, L51` prefill & decode1) | 6 checks (logits, top-6 idx/weights) | **PASS (0.0)** | FP32 router + F32 correction bias bit-exact |

| Isolated MoE Check (`.c3k` IQ4 vs BF16 Safetensors) | Router Exact | Output Cosine | Output Rel L2 | Output Max Abs | Non-Finite |
|---|---:|---:|---:|---:|---:|
| `prefill_L01` | `True` | `0.99870280` | `5.1166e-02` | `1.6113e-02` | `0` |
| `decode1_L01` | `True` | `0.99966586` | `2.5884e-02` | `2.9300e-03` | `0` |
| `prefill_L06` | `True` | `0.99571156` | `9.2585e-02` | `7.5000e-01` | `0` |
| `decode1_L06` | `True` | `0.99928548` | `3.7799e-02` | `1.4893e-02` | `0` |
| `prefill_L51` | `True` | `0.99996283` | `8.7150e-03` | `4.0000e+00` | `0` |
| `decode1_L51` | `True` | `0.99994767` | `1.0288e-02` | `2.0000e+00` | `0` |

## 2. Full 20-Prompt / 4,165-Step Correctness Summary (Direct vs Frozen `tests/bf16_baseline/`)

| Metric | Measured Value | Notes |
|---|---:|---|
| Non-finite logits (`4,165 x 131,072 = 545.9M` logits) | **`0`** | Zero NaN/Inf across entire suite |
| Teacher-forced next-token match vs `bf16_argmax_ids` | **`4050 / 4165` (`97.24%`)** | `115` mismatches; worst prompt `chat_01_instruct_short` (`56/63` = `88.89%`) |
| 4,165-step TF top-5 logit cosine (mean / median / p05 / p01 / min) | **`0.999674`** / `0.999833` / `0.998957` / **`0.997543`** / `0.977920` | Mean probe logit MAE = `0.5490` |
| Step-0 top-5 cosine vs `bf16_baseline` (mean / min, 20 prompts) | **`0.999744`** / `0.998042` | Step-0 top-64 cosine: mean `0.999352`, min `0.998202` |
| Corpus PPL (`18` PPL prompts, `1727` shift tokens) | **`35.973993`** vs BF16 `35.070062` | Signed delta **`+2.5775%`** (`+0.025448` nats/tok) |
| Single-prompt PPL delta (`|delta %|`, mean / median / max) | `5.02%` / `3.94%` / **`-15.87%`** | Max on `raw_01_micro` (`64.2852` vs `76.4081`, `-0.1728` nats/tok) |
| Mismatch margin diagnostics (`cand_gap` median / p90 / max) | `0.2897` / `0.9030` / `2.8828` | BF16 probe top1-top2 margin at mismatches: median `0.2821`, p90 `1.0345` |
| Eval runtime (unoptimized synchronous mmap copy, zero cache) | `357.3s` | No streaming/cache/graphs yet (Step 3+) |

## 3. Per-Prompt Breakdown (Direct vs Frozen `tests/bf16_baseline/`)

| Prompt | Cat | Prompt Toks | TF Match vs BF16 | Step-0 Top-5 Cos | Step-0 Top-64 Cos | TF Top-5 Cos (Mean / Min) | BF16 PPL | IQ4 PPL | PPL Delta (%) | NLL Delta (nats) | NaN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw_01_micro` | raw | 6 | `112/115` (97.39%) | `0.999960` | `0.999408` | `0.999604` / `0.992524` | 76.4081 | 64.2852 | -15.87% | -0.1728 | 0 |
| `raw_02_code_cont` | raw | 37 | `303/304` (99.67%) | `0.999765` | `0.999573` | `0.999579` / `0.994618` | 2.4212 | 2.4378 | +0.69% | +0.0068 | 0 |
| `raw_03_mamba_multichunk` | raw | 210 | `485/512` (94.73%) | `0.999842` | `0.999254` | `0.999554` / `0.989349` | 24.0362 | 24.0944 | +0.24% | +0.0024 | 0 |
| `chat_01_instruct_short` | chat | 40 | `56/63` (88.89%) | `0.999909` | `0.999563` | `0.999621` / `0.998109` | 113.0182 | 109.5651 | -3.06% | -0.0310 | 0 |
| `chat_02_think_logic` | chat | 67 | `491/512` (95.90%) | `0.999993` | `0.999895` | `0.999780` / `0.995197` | 25.8591 | 24.8604 | -3.86% | -0.0394 | 0 |
| `chat_03_multiturn_instruct` | chat | 87 | `28/28` (100.00%) | `0.999817` | `0.999694` | `0.999830` / `0.999068` | 32.1962 | 30.9043 | -4.01% | -0.0410 | 0 |
| `chat_04_json_structured` | chat | 79 | `33/33` (100.00%) | `0.998042` | `0.998202` | `0.999668` / `0.998042` | 45.2140 | 47.2589 | +4.52% | +0.0442 | 0 |
| `chat_05_tool_call` | chat | 381 | `52/52` (100.00%) | `0.999168` | `0.999089` | `0.999674` / `0.997985` | 100.0004 | 111.9239 | +11.92% | +0.1126 | 0 |
| `code_01_python_bugfix` | code | 89 | `286/289` (98.96%) | `0.999960` | `0.999804` | `0.999629` / `0.995570` | 20.1088 | 22.5385 | +12.08% | +0.1141 | 0 |
| `code_02_cuda_sm86` | code | 62 | `71/71` (100.00%) | `0.999964` | `0.999469` | `0.999606` / `0.997167` | 59.2654 | 58.6587 | -1.02% | -0.0103 | 0 |
| `code_03_git_diff` | code | 118 | `134/134` (100.00%) | `0.999780` | `0.999018` | `0.999755` / `0.998769` | 9.7770 | 9.6021 | -1.79% | -0.0181 | 0 |
| `code_04_think_algo` | code | 50 | `491/512` (95.90%) | `0.999984` | `0.999842` | `0.999646` / `0.995651` | 74.4150 | 67.7925 | -8.90% | -0.0932 | 0 |
| `term_01_systemd_debug` | terminal | 76 | `153/166` (92.17%) | `0.999676` | `0.999326` | `0.999606` / `0.993570` | 69.0897 | 73.1411 | +5.86% | +0.0570 | 0 |
| `term_02_bash_pipeline` | terminal | 53 | `39/41` (95.12%) | `0.999855` | `0.998549` | `0.999302` / `0.992119` | 70.0445 | 66.4868 | -5.08% | -0.0521 | 0 |
| `term_03_git_recovery` | terminal | 66 | `247/256` (96.48%) | `0.999951` | `0.999452` | `0.999789` / `0.997844` | 52.3719 | 50.6459 | -3.30% | -0.0335 | 0 |
| `state_01_registers` | state | 155 | `435/437` (99.54%) | `0.999697` | `0.999014` | `0.999827` / `0.997655` | 5.9638 | 5.8999 | -1.07% | -0.0108 | 0 |
| `state_02_arithmetic_think` | state | 84 | `507/512` (99.02%) | `0.999972` | `0.999721` | `0.999654` / `0.977920` | 53.3181 | 56.7479 | +6.43% | +0.0623 | 0 |
| `state_03_kv_mutations` | state | 85 | `37/38` (97.37%) | `0.999922` | `0.999234` | `0.999537` / `0.997268` | 31.0666 | 30.8844 | -0.59% | -0.0059 | 0 |
| `long_01_needle_2k` | long_context | 2466 | `31/31` (100.00%) | `0.999980` | `0.999634` | `0.999793` / `0.999206` | null | null | null | null | 0 |
| `long_02_needle_8k` | long_context | 9888 | `59/59` (100.00%) | `0.999645` | `0.999292` | `0.999823` / `0.999279` | null | null | null | null | 0 |

## 4. Stop-and-Escalate Signature Audit

| Signature | Check Result | Evidence |
|---|---|---|
| NaN / Inf anywhere | **CLEAN (`0`)** | `0` non-finite logits across all `4,165 x 131,072 = 545,914,880` logits; `0` in kernel unit tests & isolated layer checks. |
| Single layer blowing up disproportionately | **CLEAN** | Attention (`36/36` tensors) and Mamba-2 (`10/10` tensors) are `0.00e+00` bit-exact vs BF16 safetensors; MoE routers (`6/6`) are `0.00e+00` bit-exact; isolated MoE IQ4 outputs are smooth across `L01, L06, L51` (`cos = 0.9957..0.99996`, `decode1 cos = 0.99929..0.99995`). |
| Single prompt blowing up disproportionately | **CLEAN** | Across 20 prompts, `7/20` hit `100.00%` TF match (incl. `long_01_needle_2k` `31/31` and `long_02_needle_8k` `59/59`), worst TF prompt is `chat_01_instruct_short` (`56/63 = 88.89%`, `TF cos mean = 0.999621`). Single-prompt PPL deltas are balanced (`11` negative, `7` positive, mean abs `5.02%`, corpus `+2.58%` / `+0.0254 nats/tok`): largest `|delta|` (`raw_01_micro -15.87%`) is a 5-shift-token prompt whose PPL improved (`64.29` vs `76.41`, `step0 top5 cos = 0.999960`); largest positive deltas (`code_01_python_bugfix +12.08%`, `chat_05_tool_call +11.92%`) still achieve `98.96%` and `100.00%` TF match (`TF cos mean = 0.99963` / `0.99967`). Even on the single lowest-cosine step (`state_02_arithmetic_think` step `92`, `cos = 0.977920`), `match = True` (top-3 order preserved; `9/10` lowest-cosine steps match BF16 argmax). |
| Layout / tiling bug vs quantization noise | **CLEAN** | `20/20` `--test-iq4-gemv` unit checks match CPU FP64 and GPU `dequant+SGEMM` at `cos = 1.00000000` (predominantly bit-exact `1856/1856` & `2688/2688`); all `115/4165` TF mismatches occur on tight margins (BF16 probe top1-top2 median `0.2821`, IQ4 gap median `0.2897`). |

