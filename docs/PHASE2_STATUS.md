# Phase 2 Execution Status — Correctness Skeleton (BF16, sm_86)

**Branch:** `phase2-correctness-skeleton` (branched from `phase1-llamacpp-baseline` tip `93c5d68`)
**Model:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`NemotronHForCausalLM`, BF16 end-to-end in Phase 2)
**Scope:** Standalone C++/CUDA (`-arch=sm_86`, CMake) BF16 correctness skeleton; bring-up order Attention + MoE first, Mamba-2 last; verified per layer type against `tests/golden_ref/micro_oracle.npz` before full 52-layer forward and Gate 2.
**Gate 2 Criteria (hard):** Greedy token match >= 99% over 512-token generations on `tests/golden_prompts.json`; top-5 logit cosine >= 0.999 on short prompts; perplexity delta <= 1% vs reference. Zero performance/optimization work prior to Gate 2 pass.

## Progress Log

### [2026-12-19T05:52:24-05:00] Step 1 — Branch, Housekeeping & GPU Pre-Check (COMPLETE)
- Created and checked out local branch `phase2-correctness-skeleton` from `phase1-llamacpp-baseline` tip `93c5d68`.
- Committed pending `docs/STEERING_BRIEF.md` amendments (standing grant, session rotation, model policy) as standalone docs commit `5018437`.
- Note: untracked handoff file `docs/handoffs/phase1-to-phase2.md` left untouched as-is.
- **GPU check (`nvidia-smi`):** NVIDIA GeForce RTX 3070 (`8192 MiB` total, `445 MiB` used, **`7409 MiB` free**, `0%` GPU util). Active processes: desktop/GUI only (`kwin_wayland` 70 MiB, `Xwayland` 3 MiB, `steam`/`steamwebhelper` 89 MiB). **`mabel-voice` and `ComfyUI` are not running** — GPU is available.
- **Result:** PASS. Branch clean and ready for Step 2.
- **Next action:** Step 2 — Oracle & Math Audit (`tests/golden_ref/summary.json`, all 42 tensors in `tests/golden_ref/micro_oracle.npz`, checkpoint `config.json`, HF `transformers` + `llama.cpp` reference `NemotronH` math, and BF16 weight source decision) documented in `docs/phase2_audit.md`, then pause for review before starting kernel code.
