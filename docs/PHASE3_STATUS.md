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
