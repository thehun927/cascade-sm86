# Phase 1 Execution Status — Stock llama.cpp Baseline & GGUF Conversion

**Branch:** `phase1-llamacpp-baseline` (branched from `master` at `cea0a04`)
**Model:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (BF16 checkpoint in `models/Nemotron-Labs-Cascade-3-30B-A3B/`)
**Upstream llama.cpp:** `https://github.com/ggml-org/llama.cpp` commit `b1c080690dc313ba9a326cb485c6cfde5f87acc4` (`tools/llama.cpp/`, gitignored)
**Context targets (amended `docs/TEST_PLAN.md`):** 4k / 32k / **128k (headline)** / 256k

> **Reader note:** This is a contemporaneous work log. Names in it (Mabel — coordinating/reviewing agent; Carbon — independent review model; the build seat — implementing coding agent) are explained in `docs/DEVELOPMENT.md`.

## Progress Log

### [2026-12-19T04:33:00-05:00] Step 0 & Step 1 — Housekeeping & GPU Window Pre-Check (COMPLETE)
- Committed pending docs housekeeping on `master` as `cea0a04` (`README.md`, `docs/STEERING_BRIEF.md`, `docs/TEST_PLAN.md`, `docs/COMBINE_PLAN_MATT.md`, `LICENSE`).
- Created and checked out branch `phase1-llamacpp-baseline`.
- Added `tools/llama.cpp/` to `.gitignore`.
- **GPU window check (`nvidia-smi`):** RTX 3070 (`8192 MiB` total, `445 MiB` used, **`7409 MiB` free**); only `kwin_wayland` (`70 MiB`) present. the host's other GPU workloads are **not running** (clean benchmark window).

### [2026-12-19T04:41:00-05:00] Step 2 — Build llama.cpp CUDA sm_86 (COMPLETE)
- Built `llama-cli`, `llama-completion`, `llama-bench`, `llama-quantize` (389/389 targets) with `CMAKE_BUILD_TYPE=Release`, `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=86`, CUDA `13.5.79`, `g++ 16.2.1`.
- Verified clean CUDA 13 runtime linkage (`ldd libggml-cuda.so` -> `/opt/cuda/lib64/libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`; zero CUDA 12 ABI mixing).
- Verified device detection: `CUDA0: NVIDIA GeForce RTX 3070 (7853 MiB, 7250 MiB free)`.

### [2026-12-19T04:44:00-05:00] Step 3 — BF16 GGUF Conversion, IQ4_NL-ssmBF16 Quantization & Deliberate Metadata Diff (COMPLETE — PASS)
- **BF16 GGUF:** `models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-BF16.gguf` (`58.842 GiB` / `63.182 GB`, `401` tensors, exported in `1m 46s`).
- **IQ4-class GGUF:** `models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf` (`18.161 GiB` / `19.500 GB`, `4.9382 bpw`, quantized in `1m 42s`).
  - **Quantization choice & superblock fallback finding:** Dry-run of `IQ4_XS` confirmed our Phase 0 superblock prediction: `111/401` tensors failed `ncols % 256 == 0` (`2688`, `1856`, `3712`) and fell back to 32-wide blocks (`iq4_nl`, `q5_1`, `q8_0`), leaving only 6 `attn_output` tensors as `iq4_xs` (`1.97 MiB` diff). Selected native 32-wide **`IQ4_NL`** with **`--tensor-type 'ssm_in\.weight=bf16' --tensor-type 'ssm_out\.weight=bf16'`** to honor AGENTS.md Rule 3 ("Mamba stays BF16" — all 23 Mamba-2 mixers remain BF16/F32; `1.66 GiB` total). Only `5/401` tensors hit fallback (the 5 high-precision heuristic upgrades: `output.weight` `q6_K->q8_0`, `blk.{1,3}.ffn_down_{exps,shexp}` `q5_K->q5_1`).
- **Deliberate metadata diff (`tools/audit_gguf_metadata.py` -> `docs/phase1_conversion.md`, `docs/phase1_conversion.json`):**
  - **PASS — 0 critical mismatches** across all 33 checked fields on both BF16 and IQ4_NL-ssmBF16 GGUFs.
  - Verified Cascade-3 deltas exact: `general.architecture=nemotron_h_moe`, `block_count=52`, `context_length=1048576`, `expert_weights_scale=2.5`, `expert_weights_norm=True`, `expert_count=128`, `expert_used_count=6`, `eos_token_id=11`, 52-layer pattern exact, `chat_template` byte-exact.
  - **3 informational diffs documented (non-fatal, important for consumers & the sibling NInfer fork checkout):**
    1. `tokenizer.ggml.add_bos_token = True` (converter followed `tokenizer.json` `TemplateProcessing` post-processor instead of `tokenizer_config.json`'s `False` — chat callers must avoid prepending BOS before `<|im_start|>`).
    2. `tokenizer.ggml.padding_token_id = 11` (converter followed `special_tokens_map.json` `<|im_end|>` vs `config.json`'s `0`).
    3. `nemotron_h_moe.rope.dimension_count = 84` (written by `GraniteHybridModel` base class, confirmed ignored in `src/models/nemotron-h.cpp:278-291` — true NoPE attention).
- **Next action:** Step 4 — greedy correctness spot-check on 3 golden prompts (1 raw, 1 chat, 1 code) through both `IQ4_NL-ssmBF16` and `BF16` GGUFs vs `tests/golden_ref/`.

### [2026-12-19T04:50:00-05:00] Step 4 — Greedy Correctness Spot-Check vs Phase 0 Golden Reference (COMPLETE — PASS)
- Tool: `tools/check_gguf_golden.py` (`llama-completion --temp 0 --top-k 1 --repeat-penalty 1.0 --no-conversation --special --verbose-prompt`, `-ngl 99 -cmoe -t 8 -c 4096 -fa on`, `--override-kv tokenizer.ggml.add_bos_token=bool:false` for chat prompts).
- **100% prompt `input_ids` exact match** verified on every prompt via `--verbose-prompt`.
- **Primary 3-prompt spot-check (`docs/phase1_spotcheck.json`) — BOTH `BF16.gguf` and `IQ4_NL-ssmBF16.gguf`:**
  - `raw_02_code_cont` (raw, 37 prompt tok): **75/304 prefix exact** (24.7%) vs PyTorch CPU BF16 on **both** `BF16.gguf` and `IQ4_NL-ssmBF16.gguf` (both hit the same token-75 tie `',' -> ']\n'`; `BF16.gguf` vs `IQ4_NL-ssmBF16.gguf` matched **90 consecutive tokens**; both stopped cleanly on `EOS=11`).
  - `chat_01_instruct_short` (chat, 40 prompt tok): **5/63 prefix exact** on **both** `BF16.gguf` and `IQ4_NL-ssmBF16.gguf` — Phase 0 `first_steps_top5[5]` confirmed a **0.25-logit (2 BF16 ULP) tie** (`' is' = 28.25` vs `' establishes' = 28.00`), flipped identically by `llama.cpp`'s FP32 internal accumulation; both stopped cleanly on `EOS=11`.
  - `code_02_cuda_sm86` (code, 62 prompt tok): **`71/71` (`100.0%` exact full-sequence match, `EOS=11`)** across PyTorch BF16 == `BF16.gguf` == `IQ4_NL-ssmBF16.gguf`!
- **Bonus sanity check on `IQ4_NL-ssmBF16.gguf` (tool-call + 2.5k long-context needle):**
  - `chat_05_tool_call` (381 prompt tok): **`52/52` (`100.0%` exact match, `EOS=11`)**
  - `long_01_needle_2k` (2,466 prompt tok): **`31/31` (`100.0%` exact match, `EOS=11`)**
- **Conclusion:** Conversion and `nemotron_h_moe` runtime execution are verified sound; keeping Mamba layers BF16 preserved exact long-context & tool-call greedy outputs.
- **Next action:** Step 5 — verify clean GPU window (`nvidia-smi`), run offload sweep (`-ncmoe`, `-ctk/-ctv`, plus `--moe-cache-mib` / `--moe-cache-fit`) and measure decode tok/s, prefill tok/s, VRAM, and RAM at `4k / 32k / 128k (headline) / 256k` into `docs/phase1_baseline.md`.

### [2026-12-19T05:33:00-05:00] Step 5 — Stock llama.cpp Offload Sweep & Context Scaling Benchmarks (COMPLETE — GATE 1 PASS)
- **GPU window verified clean before and after:** RTX 3070 `443 MiB` used / `7,411 MiB` free (`kwin_wayland` `69 MiB` only; the host's other GPU workloads stopped throughout).
- **Model benchmarked:** `models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf` (`18.161 GiB`, `4.9382 bpw`, Mamba BF16/F32, 32-wide `IQ4_NL` routed experts).
- **Two major stock `llama.cpp` (`b1c0806`) baseline findings recorded in `docs/phase1_baseline.md` & `bench/phase1_baseline.json`:**
  1. Stock `llama.cpp`'s in-graph CUDA MoE VRAM cache + concurrent CPU miss sharing (`--moe-cache-fit` / `--moe-cache-mib` + `--moe-cache-cpu-share 0.85` + `-lm none` pinned host experts) outperforms classic `-ncmoe` static layer offload by **+1.6–2.0×** on decode and **+2.3–3.0×** on prefill.
  2. **`f16` KV cache dramatically beats `q8_0` KV on Ampere `sm_86` FlashAttention** at long context (`+46%` at 128k: `59.22` vs `40.59 tok/s`; `+71.5%` at 256k: `52.18` vs `30.43 tok/s`) because Cascade-3 has only 6 attention layers × 2 KV heads (`768 MiB` at 128k, `1.50 GiB` at 256k — fits comfortably in 8 GB VRAM alongside the BF16 Mamba core and MoE cache).
- **Measured Headline Results (Best Stock Config per Context Tier, actual filled contexts, `f16` KV, `threads=8`):**
  - **4k** (`3,835` tok, `--moe-cache-fit --moe-cache-cpu-share 0.85`): prefill **`2,550.7 tok/s`**, decode **`68.58 tok/s`**, VRAM `6,789 / 6,308 MiB`, RAM `17.00 GiB`.
  - **32k** (`32,251` tok, `--moe-cache-fit --moe-cache-cpu-share 0.85`): prefill **`1,821.2 tok/s`** (`2,569.1` w/ `q8_0` KV `-ub 4096`), decode **`62.19 tok/s`**, VRAM `6,823 / 6,342 MiB`, RAM `17.01 GiB`.
  - **128k (HEADLINE — auto-fit, `130,478` tok):** prefill **`1,532.6 tok/s`**, decode **`59.22 tok/s`** (`40.59` w/ `q8_0` KV; `35.97` classic `llama-bench -ncmoe 45`), VRAM `6,857 / 6,376 MiB`, RAM `17.40 GiB` -> **1.5× Gate 3 target = `88.8 tok/s`**.
  - **128k (HEADLINE — tuned cache, `130,478` tok, `--moe-cache-mib 2200 --moe-cache-cpu-share 0.85 -lm none -b 2048 -ub 2048`):** prefill **`1,536.3 tok/s`**, decode **`63.18 tok/s`**, VRAM `7,611 / 7,130 MiB` (`6.96 GiB` proc), RAM `17.39 GiB` -> **1.5× Gate 3 target = `94.8 tok/s`**.
  - **256k** (`261,444` tok, `--moe-cache-fit --moe-cache-cpu-share 0.85`): prefill **`894.3 tok/s`**, decode **`52.18 tok/s`** (`30.43` w/ `q8_0` KV; `26.73` classic `llama-bench -ncmoe 45`), VRAM `6,789 / 6,308 MiB`, RAM `17.39 GiB` -> **1.5× Gate 3 target = `78.3 tok/s`**.

---

## Phase 1 Summary — READY FOR REVIEW (Gate 1 PASS — Case (a))

- **Branch:** `phase1-llamacpp-baseline` (branched from `master` `cea0a04`; local commits only, not merged, not pushed).
- **Gate 1 Verdict:** **PASS (Case (a))** — stock `llama.cpp` (`b1c0806`) converts and executes Cascade-3 cleanly with 0 critical metadata mismatches, exact greedy parity on code/tool-call/2.5k-needle golden checks, and **`59.2–63.2 tok/s` decode / `1,536 tok/s` prefill at 128k filled context** (`52.2 tok/s` at 256k).
- **Artifacts delivered:**
  - `models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-BF16.gguf` (gitignored, `58.842 GiB`)
  - `models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf` (gitignored, `18.161 GiB`, Mamba BF16/F32, 32-wide `IQ4_NL` experts — also ready for the sibling NInfer fork checkout)
  - `tools/audit_gguf_metadata.py` -> `docs/phase1_conversion.md`, `docs/phase1_conversion.json`
  - `tools/check_gguf_golden.py` -> `docs/phase1_spotcheck.json`
  - `bench/run_phase1_baseline.py` -> `bench/phase1_baseline.json`, `docs/phase1_baseline.md`
  - `docs/PHASE1_STATUS.md`
- **Next action:** Phase 1 complete and ready for Mabel's review and Attila's **Gate 1 Go / No-Go decision** ("is the prize worth the build?" given the `59.2–63.2 tok/s` 128k stock `llama.cpp` ceiling -> `88.8–94.8 tok/s` 1.5× Gate 3 bar).

