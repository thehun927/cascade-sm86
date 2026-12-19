# Phase 0 Execution Status

**Model:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (HF commit `69f8b672dd1512d2c3025183798d2276ef400c52`)
**Target directory:** `/home/user/Projects/cascade-sm86/models/Nemotron-Labs-Cascade-3-30B-A3B`

## Progress Log

### [2026-12-19T03:58:15-05:00] Step 0 — Pre-flight Check (COMPLETE)
- **Storage:** `/dev/nvme0n1p2` (`/home`) has **724 GiB free** of 1.9 TiB (plenty for ~63 GB BF16 checkpoint + future Phase 1 GGUFs).
- **Memory:** 61 GiB physical RAM (46 GiB available), 61 GiB swap configured (2.6 MiB used).
- **GPU state:** RTX 3070 (`8192 MiB` total, `1149 MiB` currently in use by background desktop/services, `6705 MiB` free). Per Amendment A3, Phase 0 reference generation targets CPU-only `mmap` as base case, avoiding GPU contention.
- **Python / Tooling:** System Python is 3.14.10 (no global ML packages); `uv` has local `cpython-3.12.15` installed. `.gitignore` updated to exclude `.venv/` and `__pycache__/`.
- **HF Repository Check:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` is publicly accessible (no auth gate), containing 13 safetensors shards (`model-00001-of-00013.safetensors` .. `00013`) plus custom `configuration_nemotron_h.py`, `modeling_nemotron_h.py`, `chat_template.jinja`, `scripts/nano_v3_reasoning_parser.py`, `config.json`, `model.safetensors.index.json`, and tokenizer files.
- **Next action:** Fetch all non-shard metadata and Python modeling files into `models/Nemotron-Labs-Cascade-3-30B-A3B/` and inspect `config.json`, `model.safetensors.index.json`, and `modeling_nemotron_h.py` before pulling the 13 weight shards.

### [2026-12-19T04:04:00-05:00] Step 1a — Metadata Fetch & Modeling Code Audit (COMPLETE)
- **Downloaded metadata (17 non-shard files)** at HF revision `69f8b672dd1512d2c3025183798d2276ef400c52` into `models/Nemotron-Labs-Cascade-3-30B-A3B/`.
- **Isolated `.venv` created** (CPython 3.12.15 via `uv`): `torch==2.16.0`, `transformers==5.27.1`, `safetensors==0.8.0`, `huggingface-hub==2.8.0`, `hf-xet==1.8.2`, `tokenizers==0.23.3`.
- **Index pre-check (`model.safetensors.index.json`):**
  - `total_parameters`: `31,577,937,344`
  - `total_size`: `63,155,886,464` bytes (`58.82 GiB`, `63.16 GB`) across 13 shards, **6,243 tensors**.
  - Note: `total_size - 2 * total_parameters = 11,776 bytes` (`5,888` FP32 params; exact per-tensor dtypes will be verified from shard headers in Step 2).
  - Layer pattern derived from tensor names matches `config.json` exactly: `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME` (`23 M`, `23 E`, `6 *`).
  - **MTP / speculative head:** Confirmed **ABSENT** (0 MTP/draft tensors in the index).
- **Critical Architecture & Modeling Code Findings:**
  1. **NoPE (No Positional Embeddings) in Attention:** Confirmed across `modeling_nemotron_h.py`, NVIDIA's Nemotron-3-Nano report/FAQ, `llama.cpp` `nemotron-h-moe.cpp`, and `transformers==5.27.1` native `NemotronHAttention`. Although `config.json` contains leftover `"partial_rotary_factor": 1.0` and `"rope_theta": 10000`, the 6 GQA attention layers apply **no RoPE**; positional order comes exclusively from the 23 Mamba-2 layers.
  2. **All-128-experts evaluation risk (CLEAR — top-6 gated):** Both the checkpoint's `modeling_nemotron_h.py` (`NemotronHMOE.moe`, lines 842–852: `if token_indices.numel() > 0:`) and `transformers==5.27.1`'s native `NemotronHExperts.forward` (lines 798–810: `for expert_idx in expert_hit:`) evaluate **only active experts** (at most 6 per layer during batch-1 decode, NOT all 128).
  3. **Shipped `modeling_nemotron_h.py` is broken for CPU & HF generation — use native `transformers==5.27.1` instead:**
     - Checkpoint `modeling_nemotron_h.py` unconditionally imports `mamba_ssm.ops.triton.layernorm_gated.rmsnorm_fn` (hard `ImportError` without CUDA `mamba_ssm`), wraps every block in `torch.cuda.stream(...)` (crashes on CPU), drops `past_key_value` & `attention_mask` in `NemotronHBlock` attention dispatch (line 781), has `list.device` / `list.zero_()` bugs in `HybridMambaAttentionDynamicCache`, and has a shape bug in `NemotronHSdpaAttention` line 1188 (`view(..., hidden_size)` instead of `num_heads * head_dim = 4096`).
     - By contrast, `transformers==5.27.1` has a clean, maintained **native** `transformers.models.nemotron_h` (`trust_remote_code=False`) with pure-PyTorch `NemotronHRMSNormGated`, fixed multi-chunk CPU `mamba2_chunk_scan` (verified on synthetic `seq_len=50 > 3×chunk_size`: cosine `0.999989` vs token-by-token), FP32 SSM recurrent state cache (`mamba_ssm_cache_dtype='float32'`), and proper attention KV caching.
  4. **Memory / OOM traps caught before loading:**
     - `config.json` has `"dtype": "float32"` alongside `"torch_dtype": "bfloat16"`; `AutoConfig` reads `cfg.dtype = torch.float32`, which would upcast to 126 GB FP32 under `dtype="auto"`. Must force BF16 explicitly (keeping only router `gate.weight` and `e_score_correction_bias` + checkpoint-native FP32 scalars in FP32).
     - `transformers==5.27.1` `conversion_mapping` uses `MergeModulelist(dim=0)` to stack 128 2D expert tensors into 3D tensors on load — allocating ~58 GB of anonymous RAM (which would exceed KING's 46 GiB available RAM and swap/OOM). Reference generator will instead keep the ~4.4 GB non-expert core resident in RAM and back `NemotronHExperts` with zero-copy `safetensors` `mmap` handles (`MmapNemotronHExperts`), evaluated bit-exact against native `NemotronHExperts` on a synthetic self-test.
  5. **Tokenizer / EOS notes:** `config.json` has `eos_token_id: 11` (`<|im_end|>`), `generation_config.json` has `eos_token_id: [2, 11]` (`2 = </s>`), `<think> = 12`, `</think> = 13`. `apply_chat_template(..., tokenize=True)` does **not** prepend BOS (`1`), whereas `encode(..., add_special_tokens=True)` does. Golden suite will freeze exact `input_ids` and stop on `[11, 2]` (recording which stop token fired).
- **Next action:** Complete resumable download of the 13 BF16 `.safetensors` shards (`~63.16 GB`) into `models/Nemotron-Labs-Cascade-3-30B-A3B/` (in progress in background, `HF_HOME`/`HF_XET_CACHE` isolated inside `models/.hf_cache`). While downloading, prepare `tools/inventory_checkpoint.py`, `tests/golden_prompts.json`, and `tools/generate_golden_ref.py`.

### [2026-12-19T04:05:00-05:00] Step 1b — 13-Shard BF16 Download (COMPLETE)
- All 13 `.safetensors` shards downloaded to `models/Nemotron-Labs-Cascade-3-30B-A3B/` in **187.9s** (`~336 MB/s`, total on disk `59 GiB` / `63.16 GB`; `models/.hf_cache` is only `1.5 MiB`).

### [2026-12-19T04:08:00-05:00] Step 2 — Exact Tensor Inventory & Gate 0 (PASS)
- Created and ran `tools/inventory_checkpoint.py` -> emitted `docs/phase0_inventory.json` and `docs/phase0_inventory.md`.
- **Gate 0 Verdict: PASS.**
  - **Shards / Tensors:** 13 shards, `6,243` tensors, `0` missing, `0` extra, `0` unknown, `0` MTP/draft tensors.
  - **Exact accounting:** `31,577,937,344` trainable parameters (all BF16) + `2,944` FP32 `e_score_correction_bias` buffer elements (`23 × 128`, the ONLY non-BF16 tensors in the entire checkpoint) = `63,155,886,464` raw tensor bytes (**0-byte diff** vs `model.safetensors.index.json`).
  - **Non-expert core (VRAM resident):** `2.2031 B` params = **`4.104 GiB` (`4.406 GB`) native**, or **`4.118 GiB` (`4.422 GB`)** with 23 router `gate.weight` tensors kept in FP32.
  - **Routed experts (Amendment A1, 32-wide `IQ4_NL_32` / `Q4_0_32`):** **`15.389 GiB` (`16.523 GB`)** in pinned host RAM (`5.35 MiB`/expert; `774.53 MB/tok` at 0% cache hit, `387.27 MB/tok` at 50% hit, `232.36 MB/tok` at 70% hit). Notably, unpadded 32-wide `IQ4_NL_32` (`4.500 bpw`, `15.389 GiB`) is *smaller* than K-padded 256-wide `IQ4_XS_256_padded` (`4.571 eff. bpw`, `15.631 GiB`).
  - **VRAM closure (RTX 3070 8 GiB, Gate 3 cap 7.5 GiB):**
    - **32k ctx (default, +1.25 GiB hot cache = 239 experts / 8.1%):** **`6.211 GiB`** (`1,320 MiB` headroom below 7.5 GiB cap).
    - **128k ctx (supported, +1.00 GiB hot cache):** **`6.246 GiB`** (`1,284 MiB` headroom below 7.5 GiB cap).
    - **1M ctx (stretch, 0 hot cache):** **`7.912 GiB`** (90 MiB below 8 GiB; confirms stretch-only).
  - **Host RAM closure (61 GiB):** **`16.389 GiB`** working set (`44.6 GiB` free).

### [2026-12-19T04:09:00-05:00] Step 3 — Freeze 20 Golden Prompts (COMPLETE)
- Created `tools/build_golden_prompts.py` and froze `tests/golden_prompts.json` (**20 prompts**: 3 raw, 5 chat/reasoning/tool-call, 4 code/SWE, 3 terminal, 3 state-tracking/arithmetic, 2 long-context needle retrieval at ~2.5k and ~9.9k tokens).
- Verified every chat prompt's `input_ids` matches `tokenizer.apply_chat_template(..., tokenize=True)` identically (no spurious BOS before `<|im_start|>`).
- **Next action:** Write `tools/generate_golden_ref.py` (CPU-only zero-copy `safetensors` `mmap` for routed experts + ~4.4 GB resident non-expert core, per Amendment A3), run bit-exact synthetic self-test + 16-token CPU/mmap smoke test to measure real latency, finalize `max_new_tokens` per Amendment A2, and run full golden reference + micro-oracle generation.

### [2026-12-19T04:13:00-05:00] Step 4a — Reference Generator Self-Test, Smoke Test, Micro-Oracle & Amendment A2 Lengths (COMPLETE)
- Created `tools/generate_golden_ref.py` (CPU-only BF16 resident core + zero-copy read-only `safetensors` mmap for all 2,944 routed experts via `MmapNemotronHExperts`, `threads=8`, per Amendment A3).
- **Mandatory synthetic self-test:** **PASS — exact bit-for-bit match** (`prefill_max_abs_diff = 0.0`, `decode_max_abs_diff = 0.0`, identical token IDs over 50-tok multi-chunk prefill + 8 decode steps vs `NemotronHForCausalLM.from_pretrained(..., dtype=torch.bfloat16, experts_implementation="eager")`).
- **Smoke benchmark (`tests/golden_ref/smoke_report.json`, CPU-only BF16 mmap, Ryzen 7 7800X3D, 8 threads):**
  - Model load: **`0.74s`** (`RssAnon: 4,745 MiB`, `VmSwap: 0 MiB`).
  - `raw_01_micro` (6 prompt tok, 16 decode tok, cold page cache): `prefill = 4.36s`, `decode = 1.96 tok/s` (`0.489s/tok` median); completes `" Paris."`.
  - `raw_03_mamba_multichunk` (210 prompt tok > 128 chunk, 16 decode tok): `prefill = 29.12s` (warming page cache), **warm decode = `4.21 tok/s` (`0.208s/tok` median)**.
  - `long_01_needle_2k` (2,466 prompt tok, 16 decode tok): **warm prefill = `29.47s` (`83.68 tok/s`)**, **warm decode = `3.58 tok/s` (`0.232s/tok` median)**; accurately retrieved `COBALT-MERIDIAN-4...` needle!
  - Memory footprint stayed safe throughout (`RssAnon ~4.2–4.8 GiB`, `RssFile ~47–50 GiB` evictable page cache, `VmSwap <= 1.45 GiB`).
- **Phase 2 Bring-Up Micro-Oracle (`--mode oracle`):**
  - Generated `tests/golden_ref/micro_oracle.npz` (4.86 MiB, 42 FP32/INT32 tensors) + `tests/golden_ref/micro_oracle_meta.json` on `raw_01_micro`, capturing **both prefill and cached decode step 1** activations across `embeddings`, `layer_00_mamba` (+ FP32 SSM state & conv state), `layer_01_moe` (+ router logits, top-6 indices & weights), `layer_02_mamba`, `layer_05_attention` (+ NoPE KV cache), `layer_06_moe`, `layer_51_moe`, `norm_f`, and full 131,072-vocab FP32 `last_logits`.
- **Amendment A2 Finalized Generation Lengths (`tests/golden_prompts.json`):**
  - Based on measured `3.58–4.21 tok/s` warm CPU/mmap decode (~2.1 min per 512 tokens):
    - **`512` tokens (8 flagship prompts):** `raw_02_code_cont`, `raw_03_mamba_multichunk`, `chat_02_think_logic`, `code_01_python_bugfix`, `code_04_think_algo`, `term_01_systemd_debug`, `state_01_registers`, `state_02_arithmetic_think` — directly meets Gate 2's 512-token long-horizon greedy parity criterion across all categories and modes.
    - **`256` tokens (10 concise/structured prompts):** `raw_01_micro`, `chat_01_instruct_short`, `chat_03_multiturn_instruct`, `chat_04_json_structured`, `chat_05_tool_call`, `code_02_cuda_sm86`, `code_03_git_diff`, `term_02_bash_pipeline`, `term_03_git_recovery`, `state_03_kv_mutations` — most instruct prompts terminate early on `EOS=11`.
    - **`128` tokens (2 long-context needle prompts):** `long_01_needle_2k`, `long_02_needle_8k` — concise exact retrieval answers.
  - Estimated total wall-clock time: `~12–18 min` (worst-case cap ~29 min if zero prompts hit EOS).
- **Next action:** Execute full 20-prompt golden reference generation (`tools/generate_golden_ref.py --mode full --threads 8 --skip-self-test`) into `tests/golden_ref/`.

### [2026-12-19T04:26:31-05:00] Step 4b — Full 20-Prompt Golden Reference Generation (COMPLETE)
- **Command:** `.venv/bin/python -u tools/generate_golden_ref.py --mode full --threads 8 --skip-self-test`
- **Environment:** KING CPU-only BF16 resident core + zero-copy read-only `safetensors` mmap for routed experts (`transformers==5.27.1`, `torch==2.16.0`, Ryzen 7 7800X3D, `threads=8`, zero GPU usage — no contention impact).
- **Wall-clock time:** **`826.74 s` (`13m 47s`)** for all **20/20** prompts (`4,165` total generated tokens; model load `0.29 s`; `RssAnon` stayed `3.86–4.85 GiB` throughout).
- **Measured CPU/mmap BF16 performance:**
  - Short/medium prompts warm decode: **`6.07 – 6.68 tok/s`**
  - `long_01_needle_2k` (2,466 prompt tok): prefill `25.37 s` (`97.2 tok/s`), decode `5.38 tok/s`
  - `long_02_needle_8k` (9,888 prompt tok): prefill `91.77 s` (`107.7 tok/s`), decode `4.24 tok/s`
- **Verification & Sanity Audit (20/20 PASS):**
  - All 20 JSON files + `tests/golden_ref/summary.json` written and verified (`5.1 MiB` total including `micro_oracle.npz`).
  - Zero NaN/Inf logits across all 20 prompts.
  - **EOS verification:** All `15/15` naturally-terminating prompts stopped cleanly on **`EOS = 11` (`<|im_end|>`)** (`0` stopped on `2`), confirming the §2 config delta. Remaining `5/20` hit their `max_new_tokens` cap (`4× 512`, `1× 256`).
  - **Exactness spot-checks:**
    - `long_01_needle_2k` (2.5k ctx): exact retrieval (`COBALT-MERIDIAN-4917`, `Dr. Elena Vance`).
    - `long_02_needle_8k` (9.9k ctx, 78 Mamba chunks + 6 NoPE attention layers): exact dual-needle retrieval (`NMX-8842-K`, `+0.0173 rad`, `QUARTZ-FALCON-309`, `04:15 UTC`).
    - `chat_05_tool_call`: exact `<tool_call><function=read_file>...` XML format matching `chat_template.jinja`.
    - `state_01_registers`, `chat_03_multiturn_instruct`, `chat_04_json_structured`, `code_02_cuda_sm86`, `code_03_git_diff`: all verified accurate.
  - **Gate 2 oracle metrics captured:**
    - Exact greedy `generated_ids` across all 20 prompts (`4,165` tokens, including `512`-token horizons on flagship prompts).
    - Last-prompt-token FP32 top-64 logits + first-16-step top-5 logits for all 20 prompts.
    - Exact BF16 teacher-forced prompt mean NLL & perplexity for all 18 prompts ≤ 512 tokens.
    - 42-tensor per-layer intermediate prefill + decode-1 micro-oracle (`tests/golden_ref/micro_oracle.npz`).

---

## Phase 0 Summary — READY FOR REVIEW

- **Gate 0 Verdict:** **PASS** (`docs/phase0_inventory.md`, `docs/phase0_inventory.json`).
- **Artifacts delivered:**
  - `models/Nemotron-Labs-Cascade-3-30B-A3B/` (gitignored; verified 13 BF16 shards + metadata, HF revision `69f8b672dd1512d2c3025183798d2276ef400c52`)
  - `tools/inventory_checkpoint.py`
  - `docs/phase0_inventory.json` & `docs/phase0_inventory.md`
  - `tools/build_golden_prompts.py` & `tests/golden_prompts.json`
  - `tools/generate_golden_ref.py`
  - `tests/golden_ref/` (`20` prompt JSONs, `summary.json`, `smoke_report.json`, `micro_oracle.npz`, `micro_oracle_meta.json`)
  - `docs/PHASE0_STATUS.md`
- **Next action:** Phase 0 complete. Waiting for Attila's review and Phase 1 (`llama.cpp` conversion & baseline benchmark) go-ahead.



