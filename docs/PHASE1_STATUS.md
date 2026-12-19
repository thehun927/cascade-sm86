# Phase 1 Execution Status — Stock llama.cpp Baseline & GGUF Conversion

**Branch:** `phase1-llamacpp-baseline` (branched from `master` at `cea0a04`)
**Model:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (BF16 checkpoint in `models/Nemotron-Labs-Cascade-3-30B-A3B/`)
**Upstream llama.cpp:** `https://github.com/ggml-org/llama.cpp` commit `b1c080690dc313ba9a326cb485c6cfde5f87acc4` (`tools/llama.cpp/`, gitignored)
**Context targets (amended `docs/TEST_PLAN.md`):** 4k / 32k / **128k (headline)** / 256k

## Progress Log

### [2026-12-19T04:33:00-05:00] Step 0 & Step 1 — Housekeeping & GPU Window Pre-Check (COMPLETE)
- Committed pending docs housekeeping on `master` as `cea0a04` (`README.md`, `docs/STEERING_BRIEF.md`, `docs/TEST_PLAN.md`, `docs/COMBINE_PLAN_MATT.md`, `LICENSE`).
- Created and checked out branch `phase1-llamacpp-baseline`.
- Added `tools/llama.cpp/` to `.gitignore`.
- **GPU window check (`nvidia-smi`):** RTX 3070 (`8192 MiB` total, `445 MiB` used, **`7409 MiB` free**); only `kwin_wayland` (`70 MiB`) present. `mabel-voice` and `ComfyUI` are **not running** (clean benchmark window).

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
  - **3 informational diffs documented (non-fatal, important for consumers & `cascade-mabel-3070`):**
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
