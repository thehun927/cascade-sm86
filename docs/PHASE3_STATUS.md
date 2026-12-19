# Phase 3 Execution Status — KING-Specific Engine (`sm_86`, IQ4_NL Experts + BF16 Core)

**Branch:** `phase3-king-engine` (branched from `phase2-correctness-skeleton` tip `c92cb32`)
**Model:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`NemotronHForCausalLM`, 52 layers: 23 Mamba-2 + 23 MoE + 6 NoPE GQA Attention)
**Target Hardware:** KING — RTX 3070 (`sm_86`, 8 GiB VRAM), Ryzen 7 7800X3D, 61 GiB RAM, PCIe Gen 4 x16, NVMe
**Frozen Correctness Baseline (Carbon's Camouflage Rule):** `tests/bf16_baseline/` (`manifest.json`, commit `a640d6a`; corpus BF16 PPL `35.070062`, `4,165` TF steps, `4,072` AR tokens). All Phase 3 IQ4/kernel correctness checks compare DIRECTLY against `tests/bf16_baseline/` (never against the CPU oracle).
**Gate 3 Bar (Go / No-Go):**
- Decode `>= 1.5x` Phase 1 stock `llama.cpp` baseline at `128k` headline context (`59.22–63.18 tok/s` -> **`88.8–94.8 tok/s`**, stretch `2x` `~118–126 tok/s`; `32k` reference `>= 93.3 tok/s`; report `4k / 32k / 128k / 256k`).
- Stable over a **30-minute soak**, VRAM `<= 7.5 GiB`, no RAM growth, clean GPU window (`mabel-voice` and `ComfyUI` stopped), plus long-horizon Mamba-2 FP32 SSM drift and KV integrity checks + IQ4 quality parity vs `tests/bf16_baseline/`.

## Active Work Order (Steps 0–2)
- **Step 0:** Create branch `phase3-king-engine`, initialize `docs/PHASE3_STATUS.md`, declare GPU window state.
- **Step 1:** Weight container & packer (`tools/`): single `.c3k` container from verified HF BF16 checkpoint; routed experts -> 32-wide `IQ4_NL` in routing order for sequential reads; non-expert core BF16/F32; un-permuted Q/K; per-tensor SHA-256 checksums + manifest; mechanical dequant validation against BF16 sources.
- **Step 2:** Custom `sm_86` `IQ4_NL` dequant GEMV + engine integration with `.c3k` container (all Phase 2 invariants intact) + full correctness check directly against `tests/bf16_baseline/` (TF match, TF top-5 cosine, per-prompt + corpus PPL deltas). Stop after Step 2 correctness report for Mabel's review before streaming/cache work.

## Progress Log

### [2026-12-19T10:45:15-05:00] Step 0 — Branch Setup, Status Init & GPU Pre-Check (COMPLETE)
- Created and checked out local branch `phase3-king-engine` from `phase2-correctness-skeleton` tip `c92cb32`.
- Untracked handoff file `docs/handoffs/phase1-to-phase2.md` left untouched as-is.
- **GPU window check (`nvidia-smi`):** `NVIDIA GeForce RTX 3070, 8192 MiB total, 211 MiB used, 7644 MiB free, 0 % util`. Active GPU processes: `3326, /usr/bin/kwin_wayland, 36 MiB` only. **`mabel-voice` and `ComfyUI` are stopped** — clean GPU window confirmed.
- **Disk check (`df -h .`):** `593G` available on `/dev/nvme0n1p2` (plenty of headroom for the `~19.5 GiB` `.c3k` container in gitignored `models/`).
- **Result:** PASS. Ready for Step 1 (Weight container & packer).
- **Next action:** Implement single-file `.c3k` container format, multi-threaded C++17 `IQ4_NL` packer + SHA-256 checksums (`src/sha256.h`, `src/c3k_format.h`, `tools/pack_c3k.cpp`), pack `models/cascade3_iq4nl_bf16core.c3k`, and run mechanical dequantization validation (`tools/validate_c3k_packer.py`).

### [2026-12-19T10:54:16-05:00] Step 1 — Weight Container (`.c3k`) & Mechanical Packer Validation (COMPLETE — PASS)
- **Implementation:**
  - `src/sha256.h`: zero-dependency FIPS 180-4 SHA-256 with NIST self-test vectors.
  - `src/c3k_format.h`: single-file `.c3k` v1 container format (64B header + embedded UTF-8 JSON manifest + 4 KiB-aligned core section + 4 KiB-aligned routing-order routed-experts slab). Exact 32-wide GGML `IQ4_NL` (`ntry=7` scale search, `kvalues_iq4nl`, FP16 scales) packed in 256B-aligned SoA per matrix (`qs[N, K/32, 16]` then `scales[N, K/32]` FP16) with `[up_proj | down_proj]` contiguous per expert (`5,612,544` B stride, zero padding).
  - `tools/pack_c3k.cpp` (`build/cascade_pack`, C++17 + OpenMP, `-O3 -march=native`): packs and verifies `.c3k` containers directly from HF safetensors.
  - `tools/validate_c3k_packer.py`: independent pure Python/NumPy validator (zero shared C++ code).
- **Packing & full-file checksum verification (CPU-only + NVMe):**
  - `./build/cascade_pack --pack models/Nemotron-Labs-Cascade-3-30B-A3B models/cascade3_iq4nl_bf16core.c3k`: completed in `195.21s` -> `20,933,804,032` B (`19.496 GiB`: core `4.104 GiB`, experts `15.389 GiB`, manifest `1,517.5 KiB`) + standalone `models/cascade3_iq4nl_bf16core.c3k.manifest.json`.
  - `./build/cascade_pack --verify models/cascade3_iq4nl_bf16core.c3k`: **PASS — `6,243 / 6,243` SHA-256 checksums verified bit-exact in `7.04s`**.
- **Independent mechanical validation (`.venv/bin/python tools/validate_c3k_packer.py`, `11.95s`):**
  - Artifacts: `docs/phase3_packer_validation.md`, `tests/phase3_packer_validation.json`.
  - **Core bit-exactness:** `355 / 355` core tensors match HF safetensors bit-for-bit (`0` byte diffs, Python `hashlib.sha256` matches manifest), including `12/12` **un-permuted** `attn_q`/`attn_k` and `184/184` Mamba-2 mixer tensors strictly **BF16** (Rule 3).
  - **Routing-order layout:** `2,944 / 2,944` routed experts strictly contiguous (`stride = 5,612,544` B, `up_proj = 2,806,272` B, `down_proj = 2,806,272` B, `0` gaps).
  - **Sampled IQ4_NL dequantization vs BF16 sources (`56` tensors across layers `{1, 3, 10, 20, 31, 40, 51}` x experts `{0, 42, 85, 127}`, `279.38M` weights, `0` NaN/Inf):**
    - `routed_expert_up_proj` (28 tensors): `mean_abs_err = 0.001201` (max `0.001411`), `max_abs_err = 0.008152` (worst `0.014446`), `rmse = 0.001437`, `rel_l2 = 0.07672` (worst `0.07798`), `cosine_min = 0.996961`, `SNR = 22.30 dB`.
    - `routed_expert_down_proj` (28 tensors): `mean_abs_err = 0.001200` (max `0.001297`), `max_abs_err = 0.009441` (worst `0.030666`), `rmse = 0.001430`, `rel_l2 = 0.07645` (worst `0.07681`), `cosine_min = 0.997051`, `SNR = 22.33 dB`.
    - Smooth and tightly bounded across all layers (`L01..L51`), zero outliers.
- **Result:** **PASS.**
- **Next action:** Step 2 — Implement custom `sm_86` `IQ4_NL` dequant GEMV (`kernels/iq4_nl.cu`), integrate `.c3k` container loader into `ModelWeights` and `CascadeEngine` (keeping all Phase 2 invariants intact), unit-test the kernel bit-precisely against FP64/FP32 reference, and run full correctness evaluation DIRECTLY against frozen `tests/bf16_baseline/`.
