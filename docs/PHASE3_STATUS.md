# Phase 3 Execution Status — KING-Specific Engine (`sm_86`, IQ4_NL Experts + Quantized Non-Mamba Core) — **PHASE 3 COMPLETE (AWAITING ATTILA'S GATE 3 RULING)**

> **Current state (2026-12-21) — this document is a historical record, not the current summary.**
> Sluice has since shipped Slice A (Mamba-2 Q8 core), Slice C (128k prefill 2,459 tok/s;
> decode 103.86 / 91.95 / 89.27 / 69.29 tok/s at 4k / 32k / 128k / 256k), Slice E (opt-in
> `--spec-ngram`) and Slice F (opt-in `--kv-int8`, 256k only). The formal Gate 3 report
> (`docs/phase3_gate3_report.md`) stands as written: **NOT MET** (68.70 tok/s vs the
> 88.8 tok/s bar at 128k). Attila accepted the score on 2026-12-20 and work continued.
> See `README.md` for the current state of the engine.
>

**Branch:** `phase3-king-engine` (branched from `phase2-correctness-skeleton` tip `c92cb32`)
**Status:** **PHASE 3 COMPLETE** — All Steps 0–6c and the full formal Gate 3 qualification protocol (§4.1–§4.6) are complete and committed; stopped for Mabel's review and Attila's Gate 3 ruling.
**Model:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`NemotronHForCausalLM`, 52 layers: 23 Mamba-2 + 23 MoE + 6 NoPE GQA Attention)
**Target Hardware:** KING — RTX 3070 (`sm_86`, 8 GiB VRAM), Ryzen 7 7800X3D, 61 GiB RAM, PCIe Gen 4 x16, NVMe
**Frozen Correctness Baseline (Carbon's Camouflage Rule):** `tests/bf16_baseline/` (`manifest.json`, commit `a640d6a`; corpus BF16 PPL `35.070062`, `4,165` TF steps, `4,072` AR tokens). All Phase 3 IQ4/kernel correctness checks compare DIRECTLY against `tests/bf16_baseline/` (never against the CPU oracle).
**Gate 3 Bar (Go / No-Go):**
- Decode `>= 1.5x` Phase 1 stock `llama.cpp` baseline at `128k` headline context (`59.22–63.18 tok/s` -> **`88.8–94.8 tok/s`**, stretch `2x` `~118–126 tok/s`; `32k` reference `>= 93.3 tok/s`; report `4k / 32k / 128k / 256k`).
- Stable over a **30-minute soak**, VRAM `<= 7.5 GiB`, no RAM growth, clean GPU window (the host's other GPU workloads stopped), plus long-horizon Mamba-2 FP32 SSM drift and KV integrity checks + IQ4 quality parity vs `tests/bf16_baseline/`.

> **Reader note:** Names in this log (Mabel — coordinating/reviewing agent; Carbon — independent review model; the build seat — implementing coding agent) are explained in `docs/DEVELOPMENT.md`.

## Active Work Order — COMPLETE (Stopped for Mabel's Review & Attila's Gate 3 Ruling)
- **Step 6c Finalization (`f232845`):** `max_bg_promos_per_tok = 0` set as default (async promotion machinery retained behind `--max-bg-promos N`), verified, and committed.
- **Formal Gate 3 Qualification Protocol (`docs/phase3_gate3_report.md`, `bench/phase3_gate3_results.json`, `tests/phase3_gate3_correctness.json`):** Completed in full (`§4.1` pre-flight, `§4.2` correctness vs `tests/bf16_baseline/`, `§4.3` `4k/32k/128k/256k` matrix, `§4.4` single-process 31.6-min continuous `128k` soak, `§4.5` Mamba-2 FP32 SSM drift + `f16` KV integrity & `10/10` passkey retrieval). Scored strictly per `docs/TEST_PLAN.md`: **NOT MET at the `128k` headline throughput bar (`68.70 tok/s` formal matrix / `71.44 tok/s` `344 MiB` window vs `88.8 tok/s` `1.5x` stock / `94.8 tok/s` tuned bar; `32k` `83.23 tok/s` vs `93.3 tok/s`); ALL correctness, Rule 3 bit-exact, VRAM/RAM, 30-min soak, Mamba drift, and KV integrity checks PASS.** Stopped per `AGENTS.md` Rule 6 for Mabel's review and Attila's ruling.

## Progress Log

### [2026-12-19T10:45:15-05:00] Step 0 — Branch Setup, Status Init & GPU Pre-Check (COMPLETE)
- Created and checked out local branch `phase3-king-engine` from `phase2-correctness-skeleton` tip `c92cb32`.
- Untracked handoff file `docs/handoffs/phase1-to-phase2.md` left untouched as-is.
- **GPU window check (`nvidia-smi`):** `NVIDIA GeForce RTX 3070, 8192 MiB total, 211 MiB used, 7644 MiB free, 0 % util`. Active GPU processes: `3326, /usr/bin/kwin_wayland, 36 MiB` only. **the host's other GPU workloads are stopped** — clean GPU window confirmed.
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

### [2026-12-19T11:07:48-05:00] Step 2 — `sm_86` `IQ4_NL` Dequant GEMV, `.c3k` Integration & Direct Correctness vs `tests/bf16_baseline/` (COMPLETE — STOPPING FOR REVIEW)
- **Implementation:**
  - `kernels/iq4_nl.cu` (+ `kernels/kernels.h`): custom `sm_86` `gemv_iq4_nl_bf16` (4 warps/block, 1 warp/row, coalesced `LDG.E.128` on 256B-aligned `qs`, coalesced FP16 `scales`, stride-36 shared `s_x` with zero bank conflicts on `LDS.128`, warp-register `__shfl_sync` codebook lookup, strict FP32 accumulation -> BF16) + coalesced `dequant_iq4_nl_to_f32` for `M > 1` prefill `cublasSgemm` (exact same FP32 weight reconstruction as `M = 1` GEMV).
  - `src/c3k_loader.cpp` (+ `src/safetensors_loader.h`, `src/model_config.h/.cpp`, `src/engine.h/.cpp`, `src/main.cpp`, `CMakeLists.txt`): loads `.c3k` containers with manifest invariant checks (`q_k_permuted == false`, `mamba_quantized == false`), per-tensor SHA-256 verification on loaded core tensors, and routing-order contiguous `h_expert_iq4[128]` binding; keeps Phase 2 BF16 safetensors path intact.
  - `tests/run_phase3_step2_eval.py`: automated Step 2 correctness & invariance harness comparing DIRECTLY against frozen `tests/bf16_baseline/` (Carbon's camouflage rule; CPU oracle not used).
- **Build (`bash tools/build_phase2.sh`):** Clean green build on `sm_86`, CUDA `13.5.79`, GCC `16.2.1`, 0 warnings, 0 errors, clean CUDA 13 linkage (`libcudart.so.13`, `libcublas.so.13`).
- **GPU window verified clean before and after:**
  - Start: `NVIDIA GeForce RTX 3070, 8192 MiB, 244 MiB used, 7611 MiB free, 0 % util` (`kwin_wayland` 36 MiB only; the host's other GPU workloads stopped).
  - End: `NVIDIA GeForce RTX 3070, 8192 MiB, 243 MiB used, 7612 MiB free, 0 % util` (`kwin_wayland` 36 MiB only).
  - Engine VRAM footprint (`max_seq_len=10240`, `.c3k` mode): core `4,219.0 MiB` + state `108.2 MiB` + workspace `122.8 MiB`, `2,838.2 MiB` free out of `7,853.6 MiB`.
- **Kernel unit test (`./build/cascade_engine --test-iq4-gemv models/cascade3_iq4nl_bf16core.c3k`):**
  - **20/20 PASS** across `L01, L20, L51` x `E0, E42, E127` x `{up_M1, down_M1, up_M4, down_M4}`: **`cos = 1.00000000`** vs both CPU FP64 dequantized matvec and GPU `dequant_iq4_nl_to_f32 + cublasSgemm`, predominantly bit-exact BF16 (`1856/1856`, `2688/2688`), `rel_l2 <= 8.90e-5`, `0` NaN/Inf.
  - Raw resident `M=1` kernel timing (200 timed iters, unoptimized first pass): `up_proj` `14.16 us` (`198.8 GB/s`), `down_proj` `12.74 us` (`221.0 GB/s`).
- **Isolated layer-type invariance (`.c3k` vs Phase 2 BF16 safetensors):**
  - Attention (all 6 layers, `36/36` tensors incl. K/V caches): **`0.00e+00` BIT-EXACT** (un-permuted Q/K & cuBLAS pedantic preserved).
  - Mamba-2 (`L0, L2` + `T=210` multichunk + conv/SSM states, `10/10` tensors): **`0.00e+00` BIT-EXACT** (Rule 3 BF16 weights & FP32 scan preserved).
  - MoE router (`L01, L06, L51`, prefill & decode1): **`0.00e+00` BIT-EXACT**; isolated MoE IQ4 outputs smooth (`decode1` `cos = 0.999285..0.999948`, `prefill` `cos = 0.995712..0.999963`).
- **Full 20-prompt / 4,165-step correctness DIRECTLY against frozen `tests/bf16_baseline/` (`.venv/bin/python tests/run_phase3_step2_eval.py`, `357.3s` eval wall time, synchronous unpinned mmap / 0% cache):**
  - **Artifacts:** `docs/phase3_step2_correctness.md`, `tests/phase3_step2_correctness.json`.
  - **Non-finite logits:** **`0 / 545,914,880`** (`0` NaN/Inf).
  - **Teacher-forced next-token match vs `bf16_argmax_ids`:** **`4,050 / 4,165` (`97.24%`)**, `115` mismatches (`7/20` prompts `100.00%`, incl. `long_01_needle_2k` `31/31` and `long_02_needle_8k` `59/59`; worst prompt `chat_01_instruct_short` `56/63 = 88.89%`). Mismatch BF16 probe top1-top2 margin median `0.2821` (IQ4 gap median `0.2897`).
  - **4,165-step TF top-5 logit cosine vs `bf16_logits_at_probe_top5`:** **`mean = 0.999674`**, `median = 0.999833`, `p05 = 0.998957`, **`p01 = 0.997543`**, `min = 0.977920` (`state_02_arithmetic_think` step `92`, which still matched argmax `True`).
  - **Step-0 cosine vs `bf16_baseline` (20 prompts):** top-5 `mean = 0.999744` (`min = 0.998042`), top-64 `mean = 0.999352` (`min = 0.998202`).
  - **Corpus PPL vs frozen BF16 (`18` PPL prompts, `1,727` shift tokens):** **`35.973993` vs `35.070062` (`+2.5775%`, `+0.025448` nats/tok)**. Single-prompt `|delta|` mean `5.02%`, median `3.94%`, signed range `-15.87%` (`raw_01_micro`, 5 shift tokens) to `+12.08%` (`code_01_python_bugfix`, `98.96%` TF match) / `+11.92%` (`chat_05_tool_call`, `100.00%` TF match).
  - **Stop-and-escalate signatures:** All 4 checks CLEAN (0 NaN/Inf, 0 layer blowups, 0 prompt blowups, 0 layout/tiling bug signatures).
- **Result:** **PASS — STOPPING HERE FOR MABEL'S REVIEW** before starting Step 3 (pinned host RAM, VRAM hot-expert cache, async PCIe prefetch, and AVX-512 miss sharing).
- **Next action:** Wait for Mabel's review of Steps 1–2 (`docs/phase3_packer_validation.md`, `docs/phase3_step2_correctness.md`, `docs/PHASE3_STATUS.md`) and Step 3 work order.

### [2026-12-19T11:26:47-05:00] Steps 3a & 4a — Streaming Stack, AVX-512 CPU Miss Sharing, CUDA Graphs & Live Profiler Bring-Up (COMPLETE — PRE-OPTIMIZATION PROFILE)
- **Review received:** Mabel accepted Steps 1–2 (`90998f4`, `06ba4be`) and issued Work Order for Steps 3–4 (streaming stack + CPU miss-sharing experiment + CUDA-graphed single-slot decode + live counters -> profile first, then optimize where time actually is -> `4k / 32k / 128k` table next to Phase 1 + Step 2 correctness re-verification vs `tests/bf16_baseline/`).
- **Implemented:**
  - **Pinned host-RAM residency (`src/c3k_loader.cpp`, `src/safetensors_loader.h/.cpp`):** `15.389 GiB` IQ4_NL routed experts loaded sequentially via `pread()` into `cudaMallocHost` pinned RAM (mmap released after load to avoid RSS double-counting); `672 MiB` embeddings optionally pinned on host RAM (`0.3 us` decode lookup, frees `+125` VRAM cache slots with `0.0` bit-exact parity).
  - **VRAM hot-expert LRU cache (`src/expert_cache.{h,cpp}`):** Global O(1) doubly-linked LRU pool auto-sized strictly inside `<= 7.5 GiB` VRAM (`~473–495` slots = `2.53–2.65 GiB` at `4k` ctx), active-step pinning preventing intra-layer victim collision, optional prefill-frequency seeding, live counters (`lookups`, `hits`, `gpu_misses`, `cpu_misses`, `evictions`, `pcie_mb_per_tok`).
  - **Async PCIe prefetch & dedicated copy stream (`src/engine.{h,cpp}`):** Non-blocking `copy_stream_` overlaps router D2H + async expert H2D DMA with `compute_stream_` (`moe_shared` + GPU cache hits), zero per-token host allocations (all control/staging buffers pinned once in `init()`), fused ascending-ID `moe_combine_6_bf16` + fused `up_proj+relu2` (bit-exact BF16 boundary).
  - **Concurrent AVX-512 CPU miss-sharing worker pool (`src/cpu_iq4_worker.{h,cpp}`, `-O3 -march=native`):** Persistent 8-thread AVX-512 `vpshufb` `IQ4_NL_SOA32` pool matching GPU `gemv_iq4_nl_bf16` at **`9/9` checks `cos = 1.00000000`** (`2686–2688/2688` bit-exact BF16, `rel_l2 <= 1.68e-6`); standalone DDR5 throughput **`79.5 us/expert` (`70.6 GB/s` at batch=3)** vs `~224 us/expert` over PCIe Gen4 x16.
  - **CUDA-graphed single-slot decode (`src/engine.cpp`, `kernels/`):** 23 inter-MoE pre-router segment graphs + 23 shared-expert graphs + tail LM-head+GPU-argmax graph (device-side `*d_past_len` for Attention so graphs never recapture).
- **Pre-optimization live profile (`prompt_512.bin`, `507` prompt tok, `128` gen tok, `ctx=4096`, clean GPU window `kwin_wayland` 58 MiB only):**
  - `cpu_share = 0.00`: **`36.32 tok/s`** (`27.54 ms/tok`, hit rate `56.83%`, PCIe `334.37 MB/tok`)
  - `cpu_share = 0.50`: **`49.00 tok/s`** (`20.41 ms/tok`, hit rate `63.14%`, PCIe `143.00 MB/tok`)
  - `cpu_share = 0.75`: **`50.59 tok/s`** (`19.77 ms/tok`, hit rate `64.25%`, PCIe `69.57 MB/tok`)
  - `cpu_share = 0.85`: **`45.88 tok/s`** (`21.80 ms/tok`, hit rate `60.50%`, PCIe `46.29 MB/tok`)
  - **Per-layer-family breakdown (`--profile`, `cpu_share=0.85`, `21.66 ms/tok`):** `embed=0.048`, `mamba=5.212`, **`attn=3.815`** (serial Phase 2 loop even at only 507 tok — would be `~600 ms` at 128k!), `moe_router=0.537`, `moe_shared=2.633`, `moe_routed_gpu=3.325`, **`moe_cpu_wait=4.725`** (9 spinning threads on 8 physical cores!), `moe_combine=0.079`, `lm_head=1.729`.
- **Result:** PASS. Streaming stack & CUDA graphs live; live counters pinpointed the exact hotspots for Slice 4b optimization.
- **Next action:** Slice 4b — Profile-driven optimizations: (1) FlashDecoding Split-K Grouped-GQA decode kernel (`16x` less KV traffic for 128k), (2) eliminate 9-on-8-cores CPU worker contention (main thread participates as tid=0 + 7 background workers), (3) faster `sm_86` `IQ4_NL` GEMV (8 warps/block + multi-row/smem tuning from 200 GB/s toward 380+ GB/s), (4) custom coalesced `sm_86` BF16 GEMV + fused router GEMV where measurably faster than cuBLAS pedantic. Then produce `4k / 32k / 128k` throughput table and re-verify full Step 2 correctness vs `tests/bf16_baseline/`.

### [2026-12-19T14:09:00-05:00] Step 4b Close-Out, Seat Handoff & Attila Core-Quantization Approval (COMPLETE)
- **Commits:** `f08d1a7` (FlashDecoding Split-K Grouped-GQA, `sm_86` BF16/IQ4 GEMVs, 8-core AVX-512 pool, double-buffered prefill) + `53415e3` (46-split FlashDecoding matching `2x46` SMs, online-softmax fast branch, ping-pong uncached prefill clobber fix, plus Step 4 benchmark & correctness harnesses, JSON artifacts, and reports).
- **Step 4b numerical transparency (`docs/phase3_step4_correctness.md`, `tests/phase3_step4_correctness.json`, direct vs frozen `tests/bf16_baseline/`):**
  - Clean GPU window (`kwin_wayland` 58 MiB only; the host's other GPU workloads stopped).
  - `0` non-finite logits across `545.9M` checked; TF match **`4,056 / 4,165` (`97.38%`, `+6` vs Step 2)**; 4,165-step TF top-5 cosine mean **`0.999666`**, `p01 = 0.997624`; corpus PPL **`35.740477`** (`+1.9116%` vs frozen BF16 `35.070062`, improved from Step 2 `+2.5775%`); eval wall time `120.6s` (`2.96x` faster than Step 2).
- **Step 4b `4k / 32k / 128k` throughput (`docs/phase3_step4_benchmark.md`, `bench/phase3_step4_bench.json`, BF16 core + BF16 KV, `256` greedy gen tok, clean GPU window):**
  - **4k** (`3,835` prompt tok): **`65.25 tok/s`** (`15.32 ms/tok`, `cpu_share=0.85`, 482 cache slots, `56.28%` hit, `51.20 MB/tok` PCIe, peak VRAM `7352/6726 MiB`) vs Phase 1 `68.58 tok/s` (`0.95x`).
  - **32k** (`32,251` prompt tok): **`54.90 tok/s`** (`18.22 ms/tok`, 410 slots, `36.47%` hit, `74.35 MB/tok` PCIe, peak VRAM `7354/6510 MiB`) vs Phase 1 `62.19 tok/s` (`0.88x`).
  - **128k** (`130,554` prompt tok): **`46.42 tok/s`** (`21.54 ms/tok`, 343 slots, `41.17%` hit, `68.86 MB/tok` PCIe, peak VRAM `7352/6726 MiB`) vs Phase 1 `59.22 / 63.18 tok/s` (`0.78x / 0.73x`).
- **Measured roofline finding:** Under `.c3k` v1 (100% BF16 dense core), dense weight + SSM state VRAM reads total `3,807 MB/tok`. Our kernels already hit 99–100% of the RTX 3070's sustained `370 GB/s` GDDR6 wall (`Mamba 5.10 ms`, `Shared 2.52 ms`, `LM Head 1.72 ms`). Adding `768 MiB` BF16 KV at `128k` (`+2.08 ms`) sets a hard physical floor of `~12.5 ms/tok` (`~80 tok/s`) before a single routed expert runs — placing the `128k` Gate 3 bar (`88.8–94.8 tok/s`) below the physical BF16-core floor.
- **Operational & plan amendments recorded (`2026-12-19`, mirrored in `docs/TEST_PLAN.md`):**
  1. **Build seat handoff:** Build seat (the implementing coding agent) moved from OpenCode to Antigravity CLI on `2026-12-19`.
  2. **Attila's core-quantization approval:** On `2026-12-19`, Attila approved quantizing the **non-Mamba** dense core per the Phase 1 GGUF tensor-type map (`shared_experts -> IQ4_NL` 32-wide, `attention -> IQ4_NL` 32-wide with Q/K un-permuted, `lm_head -> Q8_0`; Mamba-2 strictly BF16 per Rule 3; routers/norms/embeddings BF16/F32) on the measured roofline rationale (`-1,190 MB/tok` / `-3.22 ms/tok` dense reads and `+~1.16 GiB` VRAM freed for hot-expert cache slots).
  3. **KV precision retained (`f16` / BF16):** INT8 KV is **NOT** approved; Phase 1 measured `f16` KV beating `q8_0` KV by `+46%` at `128k` on KING. KV stays `f16` unless new measured evidence is presented as a separate proposal.
- **Next action:** Step 5 — Implement quantized-core `.c3k` container variant (keeping BF16-core `.c3k` v1 intact alongside), add `Q8_0` LM head + quantized-core engine support, mechanically validate the new container, run full Step-2-style correctness vs `tests/bf16_baseline/`, and benchmark `4k / 32k / 128k` alongside Phase 1 and Phase 3 BF16-core tables.

### [2026-12-19T15:06:00-05:00] Step 5 — Quantized Non-Mamba Dense Core (`.c3k`, `Q8_0` LM Head, Correctness & `4k/32k/128k` Benchmarks) (COMPLETE — STOPPING FOR REVIEW)
- **Step 5a — Container, Kernels & Mechanical Validation (commit `6e7e1f5`):**
  - Added `Q8_0_SOA32` (32-wide symmetric `[-127..127]`, FP16 scales, 256B-aligned SoA) to `src/c3k_format.h` and `--pack-qcore` to `tools/pack_c3k.cpp`.
  - Packed **`models/cascade3_iq4nl_qcore.c3k`** (`18.386 GiB` total: core **`2.994 GiB`** vs v1 `4.104 GiB`, experts `15.389 GiB`, `-1.110 GiB` saved) in `206.28s`; BF16-core v1 (`models/cascade3_iq4nl_bf16core.c3k`, `19.496 GiB`) kept intact alongside untouched.
  - `./build/cascade_pack --verify models/cascade3_iq4nl_qcore.c3k`: **PASS — `6,243 / 6,243` SHA-256 checksums verified bit-exact in `6.09s`**.
  - Independent Python/NumPy validator (`tools/validate_c3k_qcore_packer.py` -> `docs/phase3_step5_packer_validation.md`, `tests/phase3_step5_packer_validation.json`): **PASS** — `284/284` unquantized core tensors **bit-exact** vs HF safetensors (`184/184` Mamba-2 BF16 Rule 3 + `100/100` embeddings/norms/routers); `24/24` Attention `IQ4_NL_SOA32` (Q/K strictly un-permuted, `cos_min = 0.996491`); `46/46` Shared Experts `IQ4_NL_SOA32` (`cos_min = 0.996253`); `lm_head` `Q8_0_SOA32` (`352.3M` weights, `cos = 0.99998531`, `SNR = 45.32 dB`, `357.00 MiB`); `2,944/2,944` routed experts contiguous.
  - Engine & kernel support (`kernels/iq4_nl.cu`, `kernels/linear.cu`, `src/c3k_loader.cpp`, `src/engine.cpp`, `src/main.cpp`): custom `sm_86` `gemv_q8_0_to_f32_sm86` (`1.037 ms`, **`361.0 GB/s`** on `lm_head`), tiled `dequant_q8_0_to_f32 + cublasSgemm` for `T > 1` NLL/PPL, residual-fused `gemv_iq4_nl_bf16` for `attn_o_proj`, and full CUDA-graph support for both BF16-core and quantized-core `.c3k` containers. KV cache stays strictly `f16` (BF16).
- **Step 5b — Full Correctness Directly vs Frozen `tests/bf16_baseline/` (commit `8a8a367`, `docs/phase3_step5_correctness.md`, `tests/phase3_step5_correctness.json`):**
  - Clean GPU window (`346 MiB` baseline, `kwin_wayland` `47 MiB` only; the host's other GPU workloads stopped).
  - `--test-qcore-gemv`: **`10/10` PASS** (`cos = 1.00000000` across `lm_head` Q8_0 + `shared_up/down` + `attn_q/k/v/o_res` IQ4_NL vs GPU dequant+SGEMM).
  - Isolated layer-type invariance vs Phase 2 BF16 safetensors: **Mamba-2 `10/10` BIT-EXACT (`0.00e+00`, Rule 3)**; **Embeddings & `norm_f` BIT-EXACT**; **MoE Router `6/6` BIT-EXACT**; `lm_head` Q8_0 `cos >= 0.999983`; Attention IQ4_NL `12/12` `out_cos_min = 0.993722`, `k_cos_min = 0.998606`, `0` NaN; MoE IQ4 (routed+shared) `decode1` `cos = 0.998488–0.999448`, `0` NaN.
  - Full 20-prompt / `4,165`-step TF + 18-prompt PPL (direct vs frozen `tests/bf16_baseline/`, streaming + graphs + `cpu_share=0.85`, `748` cache slots at 10k ctx):
    - **Non-finite logits:** **`0 / 545,914,880`**.
    - **TF next-token match:** **`3,968 / 4,165` (`95.27%`)** (vs Step 4 BF16-core `97.38%`); `6/20` prompts `100.00%` (incl. `long_01_needle_2k` `31/31`), `long_02_needle_8k` `58/59` (`98.31%`), worst `chat_01_instruct_short` `55/63` (`87.30%`).
    - **4,165-step TF top-5 cosine:** **`mean = 0.999235`**, `median = 0.999565`, `p01 = 0.994702`, `min = 0.974829`.
    - **Corpus PPL vs frozen BF16 (`35.070062`):** **`35.166029` (`+0.2736%`, `+0.002733` nats/tok)**; single-prompt `|delta|` mean `5.83%`, median `4.28%`, max `+19.56%` (`state_02_arithmetic_think`, `98.44%` TF match).
    - All stop-and-escalate checks CLEAN (`0` NaN/Inf, `0` layer blowups, `0` prompt collapse, `0` layout/tiling bug signatures).
- **Step 5c — `4k / 32k / 128k` Benchmarks vs Phase 1 & Step 4 (`docs/phase3_step5_benchmark.md`, `bench/phase3_step5_bench.json`, clean GPU window `kwin_wayland` `46–48 MiB` only):**
  - **4k** (`3,835` prompt tok): **`74.76 tok/s`** (`13.38 ms/tok`, `4k_cpu85`, `741` cache slots `+259`, `61.62%` hit, `44.96 MB/tok` PCIe, VRAM `7354/6970 MiB`, RAM `18.13 GiB`) — **`1.15x` Step 4** (`65.25`), **`1.09x` Phase 1** (`68.58`).
  - **32k** (`32,251` prompt tok): **`65.65 tok/s`** (`15.23 ms/tok`, `32k_cpu75`, `710` cache slots `+300`, `51.75%` hit, `93.82 MB/tok` PCIe, VRAM `7356/6972 MiB`, RAM `18.44 GiB`) — **`1.20x` Step 4** (`54.90`), **`1.06x` Phase 1** (`62.19`).
  - **128k** (`130,554` prompt tok): **`54.29 tok/s`** (`18.42 ms/tok`, `128k_cpu75`, `602` cache slots `+259`, `58.29%` hit, `81.13 MB/tok` PCIe, VRAM `7351/6970 MiB`, RAM `18.44 GiB`; `gpu_only` `37.48 tok/s` `+41.3%` vs Step 4) — **`1.17x` Step 4** (`46.42`), **`0.92x / 0.86x` Phase 1** (`59.22 / 63.18`).
  - **`128k` `--profile` breakdown (`19.36 ms` profiled / `18.42 ms` graphed):** `Mamba 5.002 ms` (100% BW), `LM Head 1.039 ms` (98% BW), `Attn 5.579 ms` (`~149 GB/s` on `768 MiB` BF16 KV -> `~3.0 ms` FlashDecoding headroom), `MoE Shared 1.330 ms` + `MoE Routed GPU 3.014 ms` (`~200 GB/s` `iq4_nl.cu` -> `~1.8 ms` headroom), `MoE CPU Wait 4.132 ms`.
- **Result:** **COMPLETE — STOPPING HERE FOR MABEL'S REVIEW.**
- **Next action:** Wait for Mabel's review of Step 5 (`docs/phase3_step5_packer_validation.md`, `docs/phase3_step5_correctness.md`, `docs/phase3_step5_benchmark.md`, `docs/PHASE3_STATUS.md`) and next work order (kernel/overlap optimizations toward Gate 3 vs formal Gate 3 protocol).

### [2026-12-19T16:18:00-05:00] Step 6a (Lever 1) — 3-Stage `cp.async.cg` + Tensor-Core `Q@K^T` FlashDecoding (`kernels/attention.cu`) (COMPLETE — CHECKPOINT PASS)
- **Work order received:** Implement Carbon's optimization plan (`docs/phase3_step6_optimization_plan.md`, commit `1bd2b36`) in exact ranked order (6a -> 6b -> 6c) with isolated checkpoints before stacking each lever, then execute the formal Gate 3 protocol (§4).
- **Root-cause & Contingency 1B trigger:** Initial SIMT half-warp `cp.async.cg` FlashDecoding (`512` thr, `69` splits, `40` regs, `0` spills) hit `245.4 GB/s` at `128k` (`32k` `attn_ms = 1.401 ms` vs `<= 1.10 ms` bar). SASS inspection confirmed Carbon's Contingency 1B trigger (`244 PRMT` + `80 SHFL.BFLY` + `35 LDS.128` saturating the SM MIO queue).
- **Implementation (`kernels/attention.cu`, `kernels/kernels.h`, `src/engine.{h,cpp}`):**
  - 4-warp (`128` thr) 3-stage `cp.async.cg.shared.global` pipeline (`29,376 B` SMEM/block, `100%` SMEM carveout via `init_attention_kernels()`, `kAttnFlashSplits = 69` = `138` blocks = `3` blocks/SM).
  - Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` for `Q_bf16[16, 128] @ K_bf16[16, 128]^T -> FP32 S[16, 16]` (`0` `SHFL`, `0` `PRMT` on Q/K) + parallel tile softmax (`1` `MUFU.EX2`/head/16-tok tile) + strict-FP32 4-Q-head/warp `P @ V` (zero BF16 quant of `P`, `4x` less V `LDS`/`PRMT`, `16x` fewer `acc` rescalings) + warp-parallel Stage-2 exact `expf` combine (`num_splits <= 128`).
  - `ptxas -v`: **`0 bytes stack frame, 0 spill stores, 0 spill loads`**, `96` regs (`3` blocks/SM = `36,864 <= 65,536` regs), `0` compiler warnings.
- **Verification & Isolated Checkpoint (clean GPU window `343 MiB`, `kwin_wayland` `46 MiB` only):**
  - `--test-attention` on `qcore.c3k`: **`12/12` PASS** (`cos = 0.99999986..1.00000000`, `0` NaN/Inf vs Step 5).
  - 12-length standalone FP64 reference (`past_len = 0..4999` across split boundaries): **`12/12` PASS** (`cos = 0.99999999..1.00000000`, `0` NaN).
  - Standalone `128k` microbenchmark: **`6L = 2.052 ms` (`391.3 GB/s` effective KV BW)** at `69` splits.
  - Full-engine isolated checkpoint (`models/cascade3_iq4nl_qcore.c3k`, `256` gen tok):
    - `4k` `--profile`: `attn = 0.650 ms` (checkpoint `<= 0.73 ms`, PASS).
    - `32k` `--profile`: `attn = 1.087 ms` (down from `1.828 ms`, checkpoint `<= 1.10 ms`, PASS).
    - `128k` `--profile` (`cpu_share=0.85`): **`attn = 2.552 ms`** (down from **`5.579 ms`**, **`-3.027 ms/tok`**, checkpoint `<= 2.95 ms`, **PASS**; `63.67 tok/s` even profiled!).
    - `128k_cpu75` (graphed): **`63.92 tok/s` (`15.64 ms/tok`)** (down from `18.42 ms` / `54.29 tok/s`, dead-center in Carbon's `63.3–64.1 tok/s` band, **already beating both stock `59.22` and tuned `63.18` Phase 1 `llama.cpp` at `128k`**!).
- **Next action:** Step 6b (Lever 2) — In-register `PRMT` `IQ4_NL` GEMV + fused QKV (`kernels/iq4_nl.cu`, `kernels/kernels.h`, `src/engine.cpp`).

### [2026-12-19T17:20:00-05:00] Step 6b (Lever 2) — Zero-`I2F` In-Register `PRMT` `IQ4_NL` GEMV + Fused QKV (`kernels/iq4_nl.cu`) (COMPLETE — CHECKPOINT PASS)
- **Implementation (`kernels/iq4_nl.cu`, `kernels/kernels.h`, `src/engine.cpp`, `src/main.cpp`):**
  - Replaced SMEM `s_lut[16][32]` + `s_x` with pure in-register 4-nibble `PRMT` lookup (`decode_iq4nl_4nib_u8`, biased `+128` unsigned bytes `kIq4LutU0..3`) + IEEE-754 `0x4B000000u` `PRMT + FADD` (`u8_byte_to_iq4_f32`: **0 slow MIO `I2F`/`I2FP`**, **0 `SHF` sign-extends**, **0 ULP diff**) + 0-SMEM direct L1 `__ldg(x_u4)` (`0` barriers, `0` SMEM).
  - Exact Step-5 4-word partial-sum order `((s0 + s1) + s2) + s3` (`100%` bit-exact vs Step 5's `iq4_nl.cu`), `kWarpsPerBlock = 2` (`2` rows/warp = `4` rows/block, `64` thr/block) across single-matrix, multi-expert batched, and new fused Attention `gemv_iq4_nl_qkv_bf16` (`Q+K+V` sharing L1-cached `d_norm_buf_`, wired into both `init_decode_graphs()` and `forward_attention_layer()`).
  - `ptxas -v`: **`0 bytes stack frame, 0 spill stores, 0 spill loads`**, `55–56` registers, `0` barriers, `0` SMEM across all `iq4_nl` kernels.
- **Verification & Isolated Checkpoint (clean GPU window `343 MiB`, `0%` util, the host's other GPU workloads stopped):**
  - `--test-iq4-gemv models/cascade3_iq4nl_qcore.c3k`: **`20/20` PASS** (`cos = 1.00000000`); `up_proj = 7.89 us (356.8 GB/s)`, `down_proj = 7.35 us (383.2 GB/s)` -> **`15.24 us/expert`** (beats `16.3 us` target).
  - `--test-qcore-gemv models/cascade3_iq4nl_qcore.c3k`: **`11/11` PASS** (`cos = 1.00000000`, fused QKV `4608/4608` bit-exact): `shared_up = 16.77–16.91 us (334.6–331.9 GB/s)`, `shared_down = 16.06–16.08 us (349.5–349.1 GB/s)`, `attn_o_res = 17.88–17.91 us (346.4–345.7 GB/s)`, **`attn_qkv = 21.13 us (329.7 GB/s)`** (`<= 22 us` bar); all shapes `>= 325 GB/s`.
  - Standalone cold 23-layer `moe_shared` (`258.2 MB`, 100% L2-cold): **`0.780 ms` graphed (`33.91 us/L`, `331.0 GB/s`)** / `0.833 ms` ungraphed.
  - Full-engine isolated `128k` checkpoint (`models/cascade3_iq4nl_qcore.c3k`, `256` gen tok, bit-identical cache routing to Step 6a):
    - `128k_cpu85_profile` (ungraphed `--profile`, bit-identical `22,146/35,190 = 62.93%` hit): **`attn = 2.345 ms`** (down `-0.207 ms` from `2.552 ms`, beats `2.60–2.75 ms` band), **`moe_shared = 0.876 ms`** ungraphed (down `-0.444 ms` from `1.320 ms`; cold graphed `0.780 ms`, `+0.026 ms` above `0.85 ms` in ungraphed `--profile` due to 46 ungraphed launches + concurrent PCIe H2D write), **`moe_routed_gpu = 2.592 ms`** (down `-0.394 ms` from `2.986 ms`), profiled **`66.63 tok/s` (`15.01 ms/tok`)**.
    - **`128k_cpu85` (graphed):** **`69.48 tok/s` (`14.39 ms/tok`)** — **BEATS Carbon's `14.5–14.8 ms` (`67.5–69.0 tok/s`) band!**
    - `128k_cpu75` (graphed, bit-identical `18,748/35,190 = 53.28%` hit, `3,509` evictions): `65.59 tok/s` (`15.25 ms/tok`, `-0.39 ms` vs Step 6a's `15.64 ms`, with GPU MoE savings mostly masked behind `16.1` GPU PCIe misses + `48.4` CPU misses on the lower-hit trajectory).
    - `128k_gpu_only` (`cpu_share=0.00`, overlap-free): `41.05 tok/s` (`24.36 ms/tok` vs Step 5's `26.68 ms`, despite `50.76%` vs `54.50%` hit rate / `+29 MB/tok` extra PCIe).
- **Next action:** Step 6c (Lever 3) — Cache admission, VRAM slot reclamation, dual copy streams, CPU worker tuning, and deadline-aware miss split.

### [2026-12-19T20:01:00-05:00] Step 6c (Lever 3) — Continuous Exponential LRFU, Tail-2048 Seeding, `M>=3` Split, FP32 Scratch Aliasing & `bg=0` Finalization (COMPLETE — ACCEPTED BY ATTILA)
- **Initial Step 6c attempt (SLRU + `1.5x+2` TinyLFU, `docs/phase3_step6_optimization_plan.md` §1.6) — CHECKPOINT MISS (stopped & escalated):**
  - Hit only `65.53 tok/s` (`50.29%` hit) at `128k` (`80.11` @ `4k`, `70.32` @ `32k`), failing the original `76.3–80.0 tok/s` band due to: (a) full-prompt `4x/1x` prefill seeding drowned by `94%` haystack noise at `128k`; (b) `1.5x+2` TinyLFU hysteresis rejecting `98.03%` of decode misses and discarding `92.0%` of paid sync PCIe transfers; (c) Layer-0-reset `3/tok` promotion cap starving deep layers; (d) pre-`wait()` background DMA colliding with `cpu_pool_` on DDR5; and (e) KING's true cold dual-channel DDR5 / single-CCD FCLK ceiling measured at `61.0–61.9 GB/s` (`~91.5 us/miss`), not `75 GB/s`.
  - Carbon audited the diagnostic packet and committed the redesign spec (`docs/phase3_step6c_redesign.md`, commit `08544d8`, revised causal envelope `71.0–74.0 tok/s` @ `128k`, checkpoint floors `4k >= 82.5`, `32k >= 74.5`, `128k >= 70.5 tok/s` with `63.5–67.0%` hit rate).
- **Step 6c Redesign Implementation (`src/cpu_iq4_worker.{h,cpp}`, `src/expert_cache.{h,cpp}`, `src/engine.{h,cpp}`, `src/main.cpp`):**
  - **Kept from initial 6c:** `CpuIq4WorkerPool` (`alignas(64)` atomics, `_mm256_cvtph_ps` 8-scale F16C, `400,000` spin, `chunk_up=16/32`, `chunk_dn=32`), dual copy streams (`d2h_stream_` high-prio + `h2d_stream_` normal-prio), two-fence async promotion safety protocol (`ev_eslot_hits_done_[23]`, `ev_bg_promo_done_[64]`, `bg_ev_seq_[64]`), `320 MiB` VRAM reserve, 2-slot `d_exp_iq4_slab_` bypass ping-pong, and CLI/JSON telemetry (`--max-bg-promos`, `--no-seed-cache`, `--no-dynamic-split`, `bg_promotions`, `gen_ids`).
  - **Replaced per redesign spec:** Deleted 80/20 SLRU two-list machinery and integer `1.5x+2` TinyLFU; implemented Continuous Exponential LRFU (`score_[2944]`, `kLrfuGamma = 0.96f`/tok, `+1.0f`/lookup, `kAdmitMarginSync = 0.00f` zero-lockout sync admission, `kAdmitMarginBg = 0.05f`), Tail-2048-only prefill counting (`0x` `< T-2048`, `1x` `[T-2048..T-513]`, `4x` `[T-512..T-1]`) with per-layer `[0.25, 1.00]` normalized seeding, recalibrated `M<=2 -> g=0,c=M` / `M>=3 -> g=1,c=M-1` miss partitioning, post-`cpu_pool_.wait()` global Top-B CPU-idle drip/LM-head promotion machinery (retained behind `--max-bg-promos N`), and prefill-only FP32 scratch tail aliasing (`-74.0 MiB` workspace at `--chunk 1024`, `+14` cache slots: `791 / 760 / 652` slots at `4k / 32k / 128k` inside `7,544–7,546 MiB` peak total VRAM).
- **Verification & Redesign Checkpoint Results (clean GPU window `344 MiB` baseline, `kwin_wayland` `46 MiB` only; `--chunk 1024 --gen 256`):**
  - Unit suites: `--test-iq4-gemv` **`20/20` PASS**, `--test-qcore-gemv` **`11/11` PASS**, `--test-cpu-iq4` **`9/9` PASS**.
  - `compute-sanitizer --tool synccheck` (`4k --gen 32 --chunk 1024`, exercising aliased prefill scratch + seeding + inter-MoE drips + 4-slot LM-head bursts): **`0 errors`** (PASS).
  - Dual-run determinism (`4k --gen 128`): **`100%` bit-identical** (`gen_ids`, `hits`, `gpu_misses`, `cpu_misses`, `evictions`, `bg_promotions`) on both `bg=12` and finalized `bg=0` default (PASS).
  - VRAM ceiling at `128k`: **`7,544 MiB` peak total** (`7,162 MiB` process, `310.2 MiB` free, **`652` cache slots `>= 645`**) — strictly `<= 7,600 MiB` (`7.50 GiB`) (PASS).
  - **Initial `bg=12` default checkpoint — MISS:** `4k` `83.11 tok/s` (`67.06%` hit), `32k` `74.71 tok/s` (`57.62%` hit — below `58.0%`), **`128k` `67.71 tok/s` (`60.23%` hit — below both `70.5 tok/s` and `63.0%` bars)**; `128k` `--profile` showed `120.25 MB/tok` PCIe driving `+0.420 ms` on `moe_routed_gpu` and GDDR6 write-steal across dense stages.
  - **Permitted §3.3 #5 `--max-bg-promos {0, 4, 8, 12}` Sweep Evidence (same clean GPU window):**
    - `bg=0` (`0` bg promos): **`4k` `85.99 tok/s` (`65.91%`, `45.2 MB/tok`)**, **`32k` `81.65 tok/s` (`64.40%`, `46.9 MB/tok`)**, **`128k` `71.44 tok/s` (`60.72%`, `55.4 MB/tok`)** — **fastest at every single tier**.
    - `bg=4` (LM-head gap only): `4k` `85.19` (`67.44%`), `32k` `76.46` (`58.33%`), `128k` `68.52` (`59.18%`).
    - `bg=8`: `4k` `84.71` (`67.96%`), `32k` `80.12` (`67.48%`), `128k` `69.34` (`64.23%`).
    - `bg=12`: `4k` `83.11` (`67.06%`), `32k` `74.71` (`57.62%`), `128k` `67.71` (`60.23%`).
    - Per-stage `--profile` comparison (`bg=0` vs `bg=12` at `128k`) confirmed `-0.351 ms/tok` pure GDDR6 write-steal eliminated across `mamba` (`-0.152 ms`), `attn` (`-0.088 ms`), `moe_combine` (`-0.059 ms`), `lm_head` (`-0.038 ms`), and `moe_shared` (`-0.014 ms`), proving every non-zero `bg` regresses `128k` throughput through GDDR6/PCIe/HoL contention even when lifting hit rate (`bg=8` hit `64.23%` yet dropped to `69.34 tok/s`).
  - **Final `bg=0` Default Verdict (Attila's ruling, `2026-12-19`):**
    - `max_bg_promos_per_tok = 0` set as the default in `src/engine.h` (promotion machinery retained intact behind `--max-bg-promos N`).
    - **Throughput checkpoint MET across all three tiers:** **`4k` `85.99 tok/s`** (`>= 82.5`), **`32k` `81.65 tok/s`** (`>= 74.5`), **`128k` `71.44 tok/s`** (`>= 70.5`, inside Carbon's revised `71–74 tok/s` causal band and `+1.96 tok/s` over Step 6b `69.48 tok/s`).
    - **Sub-bar metric recorded honestly as MISSED:** `128k` hit rate **`60.72%`** vs the `63.5–67.0%` predicted band (`>= 63.0%` floor; `4k` `65.91% >= 65.0%` and `32k` `64.40% >= 58.0%` passed). The sweep proved hit rate and throughput conflict through GDDR6/PCIe bus contention at `128k`, and Attila explicitly accepted `bg=0` on the throughput result.
- **Next action:** Execute the formal Gate 3 qualification protocol (`docs/phase3_step6_optimization_plan.md` §4) on the finalized `bg=0` build.

### [2026-12-20T01:35:00-05:00] Formal Gate 3 Qualification Protocol (`docs/phase3_step6_optimization_plan.md` §4) — **PHASE 3 COMPLETE (STOPPED FOR MABEL'S REVIEW & ATTILA'S RULING)**
- **Evidence packet:** `docs/phase3_gate3_report.md`, `bench/phase3_gate3_results.json`, `tests/phase3_gate3_correctness.json`.
- **Clean GPU window:** the host's other GPU workloads stopped throughout (`0%` idle GPU util, `kwin_wayland` `69 MiB` only; desktop baseline VRAM `433 MiB`, logged before and after every stage).
- **§4.1 Pre-Flight Integrity — PASS:**
  - `./build/cascade_pack --verify models/cascade3_iq4nl_qcore.c3k`: **`6,243 / 6,243` SHA-256 PASS** (`5.94s`); BF16-core `.c3k` v1 and QCore `.c3k` untouched.
  - `tests/bf16_baseline/manifest.json`: **`20 / 20` SHA-256 PASS**.
  - Phase 1 prompt bins verified: `prompt_4k.bin` (`3,835`), `prompt_32k.bin` (`32,251`), `prompt_128k.bin` (`130,554`), `prompt_256k.bin` (`261,627`).
- **§4.2 Full Correctness Directly vs Frozen `tests/bf16_baseline/` (Carbon's Camouflage Rule; CPU oracle NOT used) — PASS (9/9):**
  - Unit suites: `--test-iq4-gemv` `20/20` PASS, `--test-qcore-gemv` `11/11` PASS, `--test-cpu-iq4 8` `9/9` PASS.
  - Isolated layer invariance vs Phase 2 BF16 safetensors: **Mamba-2 `10/10` BIT-EXACT (`0.00e+00`, Rule 3)**; **Embeddings & `norm_f` BIT-EXACT**; **MoE Router `6/6` BIT-EXACT**; `lm_head` Q8_0 `cos >= 0.999983`; Attention IQ4_NL `12/12` `out_cos_min = 0.993721`, `0` NaN.
  - Full 20-prompt / `4,165`-step TF + 18-prompt (`1,727` shift tok) PPL on finalized `bg=0` streaming/graphed build:
    - Non-finite logits: **`0 / 545,914,880`**.
    - TF next-token match vs `bf16_argmax_ids`: **`3,970 / 4,165` (`95.32%`)** (`>= 95.0%` PASS; `+2` tokens over Step 5's `95.27%`).
    - 4,165-step TF top-5 cosine: **`mean = 0.999240`**, **`p01 = 0.994536`** (`>= 0.9990 / 0.9940` PASS); Step-0 top-5 / top-64: **`0.999570 / 0.998589`** (`>= 0.9995 / 0.9985` PASS).
    - Corpus PPL vs frozen BF16 (`35.070062`): **`35.166029` (`+0.2736%`)** (`<= 1.0%` PASS, bit-identical to Step 5).
- **§4.3 Multi-Tier Throughput Matrix (`4k / 32k / 128k / 256k`, `--gen 256`, finalized `bg=0`, 3-rep medians at `4k/32k/128k`):**
  - **`4k`** (`774` slots, `chunk=1024`): **`83.66 tok/s`** (`[83.63..83.67]`, `11.95 ms`, `63.22%` hit, `gpu_only 55.18`, peak VRAM `7,542 MiB`) — **`1.22x`** Phase 1 (`68.58`); `344 MiB` desktop window (`791` slots): **`85.99 tok/s` (`1.25x`)**.
  - **`32k`** (`743` slots, `chunk=1024`): **`83.23 tok/s`** (`[83.10..83.30]`, `12.02 ms`, `65.86%` hit, `gpu_only 48.69`, peak VRAM `7,544 MiB`) — **`1.34x`** Phase 1 (`62.19`, vs `1.5x` `93.3` bar).
  - **`128k` (Headline)** (`635` slots, `chunk=1024`): **`68.70 tok/s`** (`[68.69..68.83]`, `14.56 ms`, `56.00%` hit, `gpu_only 48.65`, peak VRAM `7,550 MiB`) — **`1.16x`** stock (`59.22`) / **`1.09x`** tuned (`63.18`); `344 MiB` desktop window (`652` slots): **`71.44 tok/s` (`1.21x` stock / `1.13x` tuned)** vs `1.5x` Gate 3 bar **`88.8 / 94.8 tok/s`**.
  - **`256k`** (`505` slots, `chunk=512`): **`60.06 tok/s`** (`16.65 ms`, `54.32%` hit, `attn=4.279 ms`, peak VRAM `7,547 MiB`, `7,554 MiB` profiled) — **`1.15x`** Phase 1 (`52.18`).
- **§4.4 Single-Process 30-Minute Continuous `128k` Soak (`--soak --ctx 131072`) — PASS (all 4 criteria):**
  - Duration **`1,897.4s` (`31.6 min`)**, `14` continuous mixed episodes (`8k / 16k / 32k / 124k->128,095`, live LRFU preserved via `reset_state(false)`), `49,138` decode tokens, `377` telemetry samples (`5s` cadence).
  - Faults / non-finite: **`0` faults**, **`0 / 6,442,450,944` non-finite logits**.
  - VRAM: peak **`7,554 MiB <= 7,680 MiB`** (`7.50 GiB`, `0` spikes), post-warmup growth `[2m, end]` **`+0 MiB`**.
  - Host RAM: `VmRSS` delta `[2m, end]` **`+12.67 MiB <= +16.0 MiB`**, OLS slope **`+0.3790 MiB/min <= +0.50 MiB/min`**.
  - Sustained speed: **`99.71%`** retention (`79.50 -> 79.27 tok/s` rolling 30s median `[1m, 6m]` vs final 5m, `>= 97.0%`; per-depth retention `99.88%` @ `8k`, `99.72%` @ `16k`, `99.84%` @ `124k->128k`).
- **§4.5 Mamba-2 FP32 SSM Drift & `f16` KV Integrity — PASS:**
  - **SSM Drift M1 (`4,096` tok):** `0` NaN/Inf; isolated 23-layer Mamba-2 recurrence **`min_cos = 0.9999999992`** (`rel_l2` median `5.21e-6`, max `4.00e-5`); full-52L E2E `L00` **`cos = 1.0000000000`, `rel_l2 = 2.294e-6`** (also caught & fixed a legacy-stream `cudaMemset` vs `cudaStreamNonBlocking` sync hazard in `src/runtime_state.cpp`).
  - **SSM Drift M2 (`16k..128k+4096` & `256k+1024`):** `0` NaN/Inf across all 15 snapshots (`~181M` FP32 state elements), `global_max_abs = 5,805.16 < 1.0e4`, steady-state norm ratios **`[0.7690, 1.3855]`** at `128k+4096` and **`[0.8113, 1.0570]`** at `256k+1024` (strictly inside `[0.50, 2.00]`).
  - **KV Integrity K1 (`128k` & `256k`, `0x7BFF` canary + `512` graphed decode steps):** **`valid_nf=0`, `canary_bad=0`, `boundary_mm=0`, `recompute_mm=0`** (`0.00e+00` bit-exact across all `6L x 2H x 128D` through `262,138` positions).
  - **KV Integrity K2 (multi-split 6-char passkey retrieval across `32k / 128k / 256k`):** **`10 / 10` exact greedy matches** (`K7M9Q2`, `R4X8T5`, `V2N6W9`, `P8D3J7`, `H5B9C4`, `Z3L7F2`, `M6G4Y8`, `T9W2K5`, `N4Q8R6`, `D7J3X9`, each followed directly by EOS `<|im_end|>`).
- **Strict Gate 3 Ruling Escalation (`AGENTS.md` Rule 6):**
  - **Headline Gate 3 throughput bar (`>= 1.5x` Phase 1 at `128k` = `88.8 tok/s` stock / `94.8 tok/s` tuned; `32k` `>= 93.3 tok/s`) is NOT MET** (`68.70 tok/s` formal matrix / `71.44 tok/s` `344 MiB` window at `128k`, `83.23 tok/s` at `32k`) due to KING's physical GDDR6 (`370 GB/s`) + single-CCD FCLK/DDR5 (`61.3 GB/s`) roofline under BF16 Mamba-2 (Rule 3), `f16` KV, and `4.5 bpw` `IQ4_NL` routed experts.
  - **All other Gate 3 protocol checks (correctness vs `bf16_baseline`, Rule 3 bit-exactness, `<= 7.5 GiB` VRAM, no RAM growth, 30-min soak, Mamba drift, KV canary/readback, `10/10` passkey retrieval through `256k`) PASS cleanly.**
- **Status:** **PHASE 3 COMPLETE — STOPPING HERE FOR MABEL'S REVIEW AND ATTILA'S GATE 3 RULING.**
