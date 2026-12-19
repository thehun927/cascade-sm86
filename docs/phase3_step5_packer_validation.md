# Phase 3 Step 5 — Quantized-Core `.c3k` Container Mechanical Validation

**Validated:** 2026-12-19T19:20:01.638468+00:00
**Container:** `models/cascade3_iq4nl_qcore.c3k` (`19,741,925,376` B = `18.386 GiB`, core `2.994 GiB` vs v1 `4.104 GiB`, saved `1136.66 MiB`)
**BF16-core v1 intact alongside:** `models/cascade3_iq4nl_bf16core.c3k` (`20,933,804,032` B = `19.496 GiB`, untouched)
**Verdict:** **PASS** (284/284 unquantized core tensors bit-exact incl. 184/184 Mamba-2 BF16; 71/71 quantized core tensors dequant-verified vs HF BF16, 0 NaN/Inf, Q/K strictly un-permuted)

## 1. Core Tensor-Group Precision & Verification Summary

| Tensor Group | Count | Packed Dtype | Weights Checked | Rel L2 (mean / max) | Cosine (min / mean) | SNR dB (min / mean) | Verification |
|---|---:|---|---:|---:|---:|---:|---|
| Mamba-2 Mixers (Rule 3) | 184 | `BF16` | all | `0.0` | `1.00000000` | inf | **184/184 bit-exact vs HF** |
| Embeddings, Norms, MoE Routers | 100 | `BF16` / `F32` | all | `0.0` | `1.00000000` | inf | **100/100 bit-exact vs HF** |
| Attention Q/K/V/O (un-permuted) | 24 | `IQ4_NL_SOA32` | 140,378,112 | `0.07818` / `0.08383` | `0.996491` / `0.996944` | `21.53` / `22.14` | **24/24 PASS (Q/K un-permuted)** |
| Shared Experts (`up`/`down`) | 46 | `IQ4_NL_SOA32` | 458,981,376 | `0.07979` / `0.08664` | `0.996253` / `0.996817` | `21.25` / `21.96` | **46/46 PASS** |
| `lm_head.weight` | 1 | `Q8_0_SOA32` | 352,321,536 | `0.005420` | `0.99998531` | `45.32` | **PASS (`357.00 MiB`)** |
| Routed Experts (`23 x 128`) | 5,888 | `IQ4_NL_SOA32` | all | — | — | — | **2,944/2,944 routing-order contiguous** |
