# Phase 3 Step 1 — Weight Container (`.c3k`) & Mechanical Packer Validation

**Validated:** 2026-12-19T15:54:06.623802+00:00
**Container:** `models/cascade3_iq4nl_bf16core.c3k` (`20,933,804,032` B = `19.496 GiB`)
**Manifest:** Embedded at offset `64` (`1,553,893` B) + standalone `models/cascade3_iq4nl_bf16core.c3k.manifest.json` (byte-identical)
**Verdict:** **PASS** (6,243/6,243 SHA-256 checksums, 355/355 core tensors bit-exact vs HF safetensors, 56/56 sampled IQ4_NL tensors smooth & bounded, 0 NaN/Inf)

## 1. Container Layout & Invariants

| Section / Invariant | Value | Verification |
|---|---|---|
| Magic / Version / Header | `C3KPACK\0` / v1 / `64` B | PASS |
| Embedded JSON Manifest | offset `64`, `1,553,893` B (`1517.5 KiB`) | Byte-exact vs standalone manifest |
| Core Data Section (`355` tensors, BF16 + 23 F32 router biases) | offset `4,194,304` (4 KiB aligned), `4,406,279,168` B (`4.104 GiB`) | **355/355 bit-exact** vs HF safetensors + SHA-256 PASS |
| Un-permuted Q/K (`attn_q`, `attn_k`) | `q_k_permuted = false`, `12/12` tensors checked | **12/12 bit-exact** vs HF safetensors |
| Mamba-2 Rule 3 (`BF16` only, zero quant) | `mamba_quantized = false`, all 23 layers BF16 | **100% BF16 bit-exact** vs HF safetensors |
| Routed Experts Slab (`5,888` tensors -> `2,944` contiguous experts) | offset `4,410,474,496` (4 KiB aligned), `16,523,329,536` B (`15.389 GiB`) | Routing-order contiguous, stride `5,612,544` B (`up_proj` `2,806,272` B + `down_proj` `2,806,272` B), 256B-aligned SoA `qs` & `scales` |
| Full-File SHA-256 Verification (`cascade_pack --verify`) | `6,243 / 6,243` tensors | **PASS** (independent Python `hashlib.sha256` matched on all 355 core + 56 sampled experts) |

## 2. Mechanical IQ4_NL Dequantization Validation (56 Sampled Expert Tensors vs BF16 Sources)

Sampled layers: `[1, 3, 10, 20, 31, 40, 51]` x experts `[0, 42, 85, 127]` x `{up_proj, down_proj}` = **`56` tensors** (`279,379,968` weights), independently dequantized in pure NumPy.

### Per-Tensor-Class Summary

| Tensor Class | Sampled | Weights Checked | Mean Abs Error (mean / max) | Max Abs Error (mean / max) | RMSE (mean) | Rel L2 (mean / max) | Cosine (min / mean) | SNR dB (min / mean) | Max Err / Src Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `routed_expert_up_proj` | 28 | 139,689,984 | `0.001201` / `0.001411` | `0.008152` / `0.014446` | `0.001437` | `0.07672` / `0.07798` | `0.996961` / `0.997058` | `22.16` / `22.30` | `0.05908` |
| `routed_expert_down_proj` | 28 | 139,689,984 | `0.001200` / `0.001297` | `0.009441` / `0.030666` | `0.001430` | `0.07645` / `0.07681` | `0.997051` / `0.997078` | `22.29` / `22.33` | `0.06849` |

### Per-Layer Breakdown (Averaged Across 4 Sampled Experts per Layer)

| Layer | Class | Src RMS | Mean Abs Err | Max Abs Err | Rel L2 | Cosine | SNR dB |
|---:|---|---:|---:|---:|---:|---:|---:|
| L01 | `up_proj` | `0.015471` | `0.000997` | `0.006887` | `0.07776` | `0.996961` | `22.18` |
| L01 | `down_proj` | `0.018141` | `0.001162` | `0.009478` | `0.07632` | `0.997087` | `22.35` |
| L03 | `up_proj` | `0.017183` | `0.001091` | `0.006872` | `0.07666` | `0.997054` | `22.31` |
| L03 | `down_proj` | `0.018349` | `0.001167` | `0.007957` | `0.07618` | `0.997090` | `22.36` |
| L10 | `up_proj` | `0.018638` | `0.001194` | `0.007085` | `0.07644` | `0.997074` | `22.33` |
| L10 | `down_proj` | `0.018373` | `0.001181` | `0.006551` | `0.07648` | `0.997067` | `22.33` |
| L20 | `up_proj` | `0.019340` | `0.001241` | `0.012238` | `0.07662` | `0.997043` | `22.31` |
| L20 | `down_proj` | `0.018476` | `0.001187` | `0.007562` | `0.07656` | `0.997051` | `22.32` |
| L31 | `up_proj` | `0.019569` | `0.001258` | `0.013845` | `0.07670` | `0.996990` | `22.30` |
| L31 | `down_proj` | `0.019049` | `0.001225` | `0.009305` | `0.07655` | `0.997060` | `22.32` |
| L40 | `up_proj` | `0.019744` | `0.001267` | `0.012629` | `0.07651` | `0.997049` | `22.33` |
| L40 | `down_proj` | `0.019195` | `0.001233` | `0.011368` | `0.07654` | `0.997059` | `22.32` |
| L51 | `up_proj` | `0.021224` | `0.001359` | `0.014446` | `0.07633` | `0.997082` | `22.35` |
| L51 | `down_proj` | `0.019359` | `0.001245` | `0.030666` | `0.07656` | `0.997051` | `22.32` |
