# Handoff — Phase 2 → Phase 3 (Cascade-Mabel)

> **Historical document:** this is the session handoff that briefed the Phase 3 implementation session, preserved as written. The people/agents it names (Mabel — coordinating/reviewing agent; Carbon — independent review model; Neon — implementing coding model) are explained in `docs/DEVELOPMENT.md`.

Written from verified Phase 2 closure artifacts, 2026-12-19. You are a FRESH rotated session with no memory of prior turns. Everything below is verified state on disk, not recollection. Read `AGENTS.md` and the Phase 3 section of `docs/TEST_PLAN.md` before proposing or running anything. **Do NOT begin Phase 3 execution until Attila's explicit go and Mabel's work order arrive.**

---

## Where the project stands (verified end state)

**Project:** Cascade-Mabel — custom `sm_86` (RTX 3070, 8 GiB VRAM, Ryzen 7 7800X3D, 61 GiB RAM, PCIe Gen 4 x16, NVMe) inference engine for `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`NemotronHForCausalLM`: 52 layers = 23 Mamba-2 + 23 MoE + 6 NoPE GQA attention; hidden 2,688; 128 routed experts top-6 + 1 shared; `moe_intermediate` 1,856; `shared_intermediate` 3,712; `relu2`; `routed_scaling_factor` 2.5; EOS 11; 1M config context, 128k default / 256k supported targets).

**Phase 0 — COMPLETE, Gate 0 PASS.**
- Exact checkpoint inventory (`docs/phase0_inventory.json`): 6,243 tensors across 13 safetensors shards, 31,577,937,344 BF16 params + 23 F32 router biases, 0 MTP tensors.
- Non-expert core `4.118 GiB` BF16; routed experts `15.389 GiB` at 32-wide `IQ4_NL` (256-wide superblocks do NOT tile `hidden=2688` or `moe_intermediate=1856` — established fact, do not re-derive). VRAM closure `6.211 GiB` @ 32k / `6.246 GiB` @ 128k.
- Frozen CPU BF16 golden oracle (`transformers==5.27.1`): `tests/golden_prompts.json` (20 prompts), `tests/golden_ref/` (20 outputs, 4,165 ref tokens, `summary.json`, `micro_oracle.npz`).

**Phase 1 — COMPLETE, Gate 1 PASS (Case a).** Branch `phase1-llamacpp-baseline` (`93c5d68`).
- Stock `llama.cpp` `b1c0806` (`sm_86`, CUDA 13.5) baseline on `models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf` (`18.161 GiB`, `4.9382 bpw`, Mamba BF16/F32, `f16` KV, `--moe-cache-fit --moe-cache-cpu-share 0.85`):
  - `4k`: `68.58 tok/s` decode (`2,550.7` prefill)
  - `32k`: `62.19 tok/s` decode (`1,821.2` prefill)
  - **`128k` (HEADLINE):** **`59.22 tok/s`** auto-fit (`1,532.6` prefill, `6,857/6,376 MiB` VRAM, `17.40 GiB` RAM) / **`63.18 tok/s`** tuned `--moe-cache-mib 2200` (`1,536.3` prefill, `7,611/7,130 MiB` VRAM, `17.39 GiB` RAM)
  - `256k`: `52.18 tok/s` decode (`894.3` prefill)
- Key Phase 1 findings: in-graph MoE VRAM cache + CPU miss sharing beats classic static `-ncmoe` offload by `1.6–2.0×`; **`f16` KV beats `q8_0` KV by `+46%` at 128k (`59.22` vs `40.59`) and `+71.5%` at 256k (`52.18` vs `30.43`)** on `sm_86` (only 6 attention layers × 2 KV heads = `768 MiB` at 128k).
- **Gate 3 1.5× bar at 128k:** **`88.8–94.8 tok/s`** (stretch 2×: `~118–126 tok/s`; at 32k: `93.3 tok/s`).

**Phase 2 — COMPLETE, Gate 2 PASS (Amended Criteria `C1'' / C2'' / C3''`, Attila-approved 2026-12-19).**
- Branch: `phase2-correctness-skeleton` (branched from `93c5d68`; local commits only, not merged, not pushed).
- Standalone C++17 / CUDA 13.5 (`CMAKE_CUDA_ARCHITECTURES 86` only, CMake/Ninja, `tools/build_phase2.sh`) BF16 correctness engine:
  - `src/`: `common.h`, `json_min.{h,cpp}`, `model_config.{h,cpp}`, `safetensors_loader.{h,cpp}`, `runtime_state.{h,cpp}`, `engine.{h,cpp}`, `main.cpp`
  - `kernels/`: `kernels.h`, `linear.cu`, `rmsnorm.cu`, `attention.cu`, `moe.cu`, `mamba2.cu`
  - Loads directly from HF safetensors (`models/Nemotron-Labs-Cascade-3-30B-A3B/`, 13 `mmap` shards, 6,243 tensors). VRAM at `max_seq_len=10240`: `4,219.0 MiB` resident BF16+FP32 core + `108.2 MiB` state + `106.9 MiB` workspace (`2,853.4 MiB` free on RTX 3070).
- **Verified numerical invariants & lessons from Phase 2 (preserve in Phase 3):**
  1. **GGUF Q/K permutation warning:** `models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-{BF16,IQ4_NL-ssmBF16}.gguf` have `LlamaModel.permute()` applied to all 12 `attn_q`/`attn_k` tensors despite NoPE (`docs/phase2_audit.md`). Our HF safetensors loader uses un-permuted weights (`prefill__layer_05_attn_k_cache` matches oracle `cos = 1.00000000`). If Phase 3 builds a custom IQ4 container from HF safetensors, keep un-permuted Q/K; if ever reading GGUF, account for Q/K layout explicitly.
  2. **cuBLAS BF16 Split-K reduction trap:** Always keep `CUBLAS_PEDANTIC_MATH | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION` + `CUBLAS_COMPUTE_32F_PEDANTIC` for BF16 GEMMs; default cuBLAS Split-K BF16 reduction injected `~2.5e-3` error per GEMM and shifted Layer 19 attention softmax by 5%.
  3. **MoE & Mamba-2 precision boundaries:** MoE router is strictly FP32 (`sigmoid` + F32 `e_score_correction_bias` for selection only, unbiased top-6 normalized by `sum + 1e-20`, scaled `2.5`); routed experts use HF-exact ascending expert-ID BF16 `index_add_` (5/6 isolated MoE checks `0.0000e+00`). Mamba-2 uses BF16 `conv1d+SiLU` & `dt` softplus boundaries, unified **FP32 selective scan & FP32 SSM state `[64, 64, 128]`**, and FP32 gated group RMSNorm (`norm_before_gate = False`, 8 groups × 512, `eps = 1e-5`). Zero non-routing kernel bugs confirmed across direct `L=0..51` traces vs `PT-CUDA rpr=off` (`docs/phase2_gate2_traces.md`).
- **Gate 2 history & amended verdict (`docs/TEST_PLAN.md` §5, `docs/PHASE2_STATUS.md`):**
  - Original Gate 2 run (`docs/phase2_gate2.md`, commit `01c4a32`, untouched historical FAIL): AR LCP `40.46%` all-20 / `35.05%` flagship-512 (9/20 bit-exact full sequences including `state_01_registers` `437/437`, `long_01_needle_2k` `31/31`, `long_02_needle_8k` `59/59`), step-0 top-5 cosine min `0.999331`, corpus PPL `+0.1282%`, max single-prompt PPL `+6.805%` (`code_04_think_algo`).
  - Diagnostics (`docs/phase2_gate2_diagnostics.md` `67e00af`), independent Carbon review & ruling packet (`docs/PHASE2_GATE2_CARBON_REVIEW.md`, `docs/PHASE2_GATE2_RULING_PACKET.md` `35a29a8`), and direct `L=0..51` traces (`docs/phase2_gate2_traces.md` `7a7ff15`) proved official `transformers==5.27.1` PyTorch CUDA on the same RTX 3070 fails the original criteria identically (`30.73%`/`35.70%` flagship LCP, `+7.36%`/`+5.95%` max PPL, `98.39%` TF vs our `98.63%`) and confirmed zero kernel bugs across all traced layers/operators.
  - **Amended Gate 2 (`C1'' / C2'' / C3''`, Attila-approved 2026-12-19) — PASS:**
    - **C1′′:** TF next-token match `4,108 / 4,165` (`98.63%` ≥ `98.5%`, beats `PT-CUDA rpr=off` `98.39%`); worst prompt `chat_01` `93.65%` ≥ `93%`; `3/3` high-gap misses traced & explained (`0` unexplained); direct engine-vs-`PT-CUDA rpr=off` agreement `4,096 / 4,165` (`98.34%`).
    - **C2′′:** Step-0 top-5 cosine min `0.999331` ≥ `0.999`; 4,165-step TF top-5 cosine mean `0.999902` ≥ `0.999`, `p01` `0.999263` ≥ `0.995`.
    - **C3′′:** Corpus PPL delta `+0.1282%` vs CPU (`35.0701` vs `35.0252`, ≤ `1%`) and `+0.0997%` vs `PT-CUDA rpr=off` (`35.0352`, ≤ `0.25%`); `code_04_think_algo` traced to single token `tok=42` `L13` flip (`pt_gap = 0.00015`, 0 kernel bugs).

---

## Frozen BF16 Baseline for Phase 3 (Carbon's Camouflage Rule — MANDATORY)

- **Location:** `tests/bf16_baseline/` (`manifest.json` + 20 per-prompt JSONs, `1.30 MB` total, commit `a640d6a`, generated by `tools/freeze_bf16_baseline.py`).
- **Provenance:** Built from `phase2-correctness-skeleton` `7a7ff15`, binary `build/cascade_engine` SHA-256 `77bb94d8f7bd883dc225cbb8349e01ec47f51f033fa6f17dec25770386771646`, corpus BF16 PPL `35.070062`, `4,072` AR generated tokens (`15` EOS-11 / `0` EOS-2 / `5` cap), `4,165` teacher-forced steps with exact `bf16_argmax_ids` and FP32 `bf16_logits_at_probe_top5` for every single step.
- **Hard rule for Phase 3:** Every IQ4 quantization step, weight packer, dequant GEMV kernel, hot-expert cache, async prefetcher, and CUDA graph MUST be correctness-checked directly against **`tests/bf16_baseline/`** (NEVER against the CPU BF16 oracle directly — CPU-vs-CUDA BF16 MoE tie noise would otherwise camouflage real IQ4/kernel bugs!).

---

## Phase 3 Scope (`docs/TEST_PLAN.md` §4 & §5)

1. **Weight container & packer (`tools/`):** Single file packed from the verified HF BF16 checkpoint; routed experts quantized to **32-wide `IQ4_NL`** (`~15.39 GiB`, exact fit for `K = 2688` and `K = 1856`) laid out in routing order for sequential RAM/PCIe reads; **non-expert core stays BF16 (Mamba-2 strictly BF16/F32 per AGENTS.md Rule 3)**; per-tensor SHA-256 checksums.
2. **Expert streaming, async prefetch & hot cache (`src/`, `kernels/`):**
   - Pinned host RAM residency (`cudaHostRegister` / `cudaMallocHost`) for the `~15.39 GiB` IQ4_NL routed experts (zero unpinned `mmap` staging copy overhead).
   - VRAM hot-expert cache sized to fill remaining headroom inside `<= 7.5 GiB` VRAM (with hit-rate counters and optional profile seeding / LRU/LFU policy).
   - Async PCIe prefetch on a dedicated copy stream overlapping expert transfers with compute (and evaluate concurrent AVX-512 CPU miss sharing on the 7800X3D, given Phase 1's finding that `llama.cpp`'s in-graph cache + `--moe-cache-cpu-share 0.85` beat static offload by `1.6–2.0×`).
3. **Custom `sm_86` `IQ4_NL` dequant GEMV kernel (`kernels/`):** Bandwidth-bound decode kernel — this kernel IS decode throughput. Verify numerically against `tests/bf16_baseline/` before optimizing.
4. **Attention KV cache & Mamba-2 prefill/decode kernels:**
   - Start with **BF16/FP16 KV** as default (Phase 1 proved `f16` KV beats `q8_0` KV by `+46%` at 128k on `sm_86` while using only `768 MiB` at 128k). Treat INT8 KV / asymmetric `k8v4` as an experiment (mainly for 1M stretch), NOT a default assumption.
   - Optimize Mamba-2 decode/prefill and GQA decode kernels as needed for the 128k latency budget.
5. **CUDA-graphed decode & full instrumentation:**
   - Single-slot runtime, zero per-token host allocations, CUDA graphs for the decode step.
   - Built-in counters: expert cache hit rate, PCIe bytes/token, per-layer time breakdown. Every performance claim comes from measured counters on KING in a declared clean GPU window.
6. **Gate 3 (Project Go / No-Go) & Long-Horizon Soak (including Carbon's flagged items):**
   - **Throughput bar:** Decode **`>= 1.5×` the Phase 1 stock `llama.cpp` baseline at 128k context** (`59.22–63.18 tok/s` → **`88.8–94.8 tok/s`**; stretch target **2×** = `~118–126 tok/s`). Report `4k / 32k / 128k (headline) / 256k` (`32k` 1.5× reference = `93.3 tok/s`).
   - **Stability bar:** Stable over a **30-minute soak**, VRAM **`<= 7.5 GiB`**, **no RAM growth**, in a declared clean GPU window (the host's other GPU workloads stopped).
   - **Long-horizon drift soak (Carbon review risk #2):** Phase 2's longest decode was 512 tokens and longest prefill 9,888 tokens (`long_02_needle_8k`). Phase 3's soak test must explicitly monitor multi-thousand-step Mamba-2 FP32 SSM state norms / NaN-Inf / drift and KV cache integrity at 32k, 128k, and 256k contexts, plus IQ4-vs-`tests/bf16_baseline/` quality parity (TF match, TF top-5 cosine, corpus PPL delta).
   - **Honest stop rule:** If custom decode lands below 1.5× stock `llama.cpp` at Gate 3, the honest outcome is "stock `llama.cpp` + our converter" and the custom engine stops there.

---

## Working Rules & Stop Conditions

- **Wait for go-ahead:** Do NOT start Phase 3 code, downloads, or branch creation until Attila gives explicit go and Mabel issues the Phase 3 work order.
- **Branch & git:** When Phase 3 starts, branch from the reviewed Phase 2 tip (e.g. `phase3-king-engine`); local commits per slice only; **NEVER merge to `master` and NEVER push `cascade-sm86`**.
- **Status file:** Maintain `docs/PHASE3_STATUS.md` at every step (timestamp, GPU state, measured results, artifact paths, next action).
- **Environment gotchas on KING:**
  - Interactive shell is fish: write multi-line bash/python to script files, never inline complex `$` expansions.
  - CUDA 13.5 lives at `/opt/cuda/bin` (NOT on default SSH `PATH` — always export `PATH="/opt/cuda/bin:${PATH}"` in build scripts).
  - Always check `nvidia-smi` before GPU runs; benchmarks are ONLY valid in a declared window with the host's other GPU workloads stopped.
  - Compile `-arch=sm_86` only; keep Mamba weights BF16 (Rule 3).
- **Model policy:** Default is Gemini 4 Neon xhigh. Escalation to Mabel + Carbon only on gate fail, defect surviving two fix attempts, unexplained baseline mismatch, or looping.
- **Stop conditions:** Any gate/regression failure; anything outside `~/Projects/cascade-sm86`; new package installs beyond existing toolchain; destructive actions (never mutate `tests/golden_ref/` or `tests/bf16_baseline/`).

---

## Key Files

- Plan & rules: `AGENTS.md`, `docs/TEST_PLAN.md`
- Phase 1 baseline (the numbers to beat): `docs/phase1_baseline.md`, `bench/phase1_baseline.json`, `docs/phase1_conversion.md`
- Phase 2 closure & evidence: `docs/PHASE2_STATUS.md`, `docs/phase2_audit.md`, `docs/phase2_gate2.md` (historical FAIL), `docs/phase2_gate2_diagnostics.md`, `docs/PHASE2_GATE2_CARBON_REVIEW.md`, `docs/PHASE2_GATE2_RULING_PACKET.md`, `docs/phase2_gate2_traces.md`
- Engine & build: `CMakeLists.txt`, `tools/build_phase2.sh`, `src/`, `kernels/`
- Frozen baselines & tests: `tests/bf16_baseline/manifest.json` (Phase 3 target baseline), `tests/golden_prompts.json`, `tests/golden_ref/` (frozen Phase 0 oracle), `tests/test_phase2_bringup.py`, `tests/run_gate2.py`
- Weights on NVMe (gitignored): `models/Nemotron-Labs-Cascade-3-30B-A3B/`, `models/gguf/`
