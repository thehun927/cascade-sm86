# AGENTS.md — Sluice (cascade-sm86) working rules

This is a personal research project on the owner's own machine (KING). Sluice is the canonical name of the engine in this repo (developed under the project name Cascade-Mabel).
Work carefully; this file is the contract.

## The machine

- RTX 3070, sm_86, 8 GB VRAM. Ryzen 7 7800X3D. 61 GiB RAM. PCIe Gen 4 x16. NVMe.
- Compile for `-arch=sm_86` only. No portability work for other GPUs.
- The GPU is shared with other services (a voice service, ComfyUI). Benchmarks are
  only valid in a declared window with those stopped — if you benchmark, say what
  else was running, or the number doesn't count.

## The model

- nvidia/Nemotron-Labs-Cascade-3-30B-A3B, architecture `NemotronHForCausalLM`.
- 52 layers: 23 Mamba-2, 23 MoE, 6 attention. Pattern, dims, and deltas from the
  Nano base (EOS 11, routed_scaling_factor 2.5, 1M max positions) are in
  `docs/TEST_PLAN.md` §2. Trust config.json over any converter's defaults.
- Same architecture family as Nemotron-3-Nano-30B-A3B: llama.cpp `nemotron_h_moe`
  support and the GGUF converter already exist and are the reference.

## Hard rules

1. **Correctness before performance.** No optimization work until Gate 2 in the
   plan passes (≥99% greedy token match vs the reference on the golden set).
2. **Measured or it didn't happen.** Every performance claim carries: the exact
   command, context length, quant, and tok/s from this machine. No vendor
   numbers, no other people's benchmarks presented as ours.
3. **Mamba stays BF16.** Do not quantize SSM/Mamba weights below BF16 without
   explicit instruction — low-bit SSM quant causes state divergence.
4. **Downloads need a named go-ahead.** The BF16 checkpoint is ~63 GB. Do not
   start large downloads, install system packages, or change anything outside
   this project folder without the owner explicitly approving that step.
5. **Stay in the project.** All work lives in this folder (plus the model store
   the owner designates). No edits elsewhere on the system.
6. **Gates stop the line.** A failed gate is a finding to report, not a problem
   to argue around or silently re-scope.
7. Commit locally when the owner asks; never push anywhere.

## Layout

- `docs/` — plan and design notes (`docs/TEST_PLAN.md` is canonical)
- `src/` — engine source
- `kernels/` — CUDA kernels
- `tools/` — converters, inventory scripts
- `tests/` — correctness/golden-set tests
- `bench/` — benchmark scripts and recorded results
