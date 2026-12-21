# Cascade-3 on KING — Custom sm_86 Engine: Test Plan & Spec

> **Current state (2026-12-21) — this document is a historical record, not the current summary.**
> Sluice has since shipped Slice A (Mamba-2 Q8 core), Slice C (128k prefill 2,459 tok/s;
> decode 103.86 / 91.95 / 89.27 / 69.29 tok/s at 4k / 32k / 128k / 256k), Slice E (opt-in
> `--spec-ngram`) and Slice F (opt-in `--kv-int8`, 256k only). The formal Gate 3 report
> (`docs/phase3_gate3_report.md`) stands as written: **NOT MET** (68.70 tok/s vs the
> 88.8 tok/s bar at 128k). Attila accepted the score on 2026-12-20 and work continued.
> See `README.md` for the current state of the engine.
>

**Status:** Plan only — nothing downloaded, installed, or changed on KING. Every phase that touches KING waits for Attila's go.
**Date:** 2026-12-19
**Target hardware (only):** KING — CachyOS, RTX 3070 (Ampere sm_86, 8 GB VRAM), Ryzen 7 7800X3D, 61 GiB RAM, PCIe Gen 4 x16, NVMe.
**Target model (only):** nvidia/Nemotron-Labs-Cascade-3-30B-A3B (released 2026-12-18, OpenMDW-1.1)
**Non-goals:** No other models, no other GPUs, no batching/multi-user serving, no public exposure. Batch = 1, serialized — same posture as ProjectTilde.

---

## 1. Why this model, why a custom engine

- Cascade-3 ships BF16 only (~63 GB) with a vLLM recipe tested on H100/H200/GB200. No GGUF, no FP8/NVFP4 build, no NInfer support at release.
- It is post-trained from the **Nemotron-3-Nano-30B-A3B base** — the *same* `NemotronH` architecture as Nano / Cascade-2. That is the de-risking fact: reference implementations, a GGUF converter, and llama.cpp `nemotron_h_moe` support already exist for this architecture family (llama.cpp PR #18058, merged Dec 2025). We are specialising an engine for a known architecture on one GPU, not inventing an architecture port from zero.
- KING's shape — small VRAM, large RAM, fast PCIe — is exactly what a bespoke MoE engine can exploit and what general engines compromise away. Precedent: NInfer on this same box, ~105–112 tok/s vs llama.cpp ~61 on Qwen4-35B-A3B.

## 2. Model facts (from the released config.json, verified 2026-12-19)

| Property | Value |
|---|---|
| Architecture | `NemotronHForCausalLM` (`nemotron_h`) |
| Total / active params | 31.58 B / ~3 B |
| Layers | 52 — pattern `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME` (M = Mamba-2 ×23, E = MoE ×23, * = Attention ×6) |
| Hidden size | 2688 |
| Attention | 32 Q heads / 2 KV heads, head_dim 128, partial_rotary_factor 1.0, rope_theta 10000, no sliding window |
| Mamba-2 | 64 heads, head_dim 64, ssm_state_size 128, n_groups 8, chunk_size 128, conv_kernel 4, expand 2, SiLU |
| MoE | 128 routed experts, top-6 per token, 1 shared expert; moe_intermediate 1856, shared intermediate 3712, activation `relu2` (squared ReLU), routed_scaling_factor **2.5**, norm_topk_prob true |
| Vocab | 131,072, untied embeddings |
| Context | max_position_embeddings 1,048,576 |
| Tokens | BOS 1, EOS **11**, PAD 0 |
| MTP / speculative head | **None present in config** — no MTP block listed. Phase 0 must confirm against the checkpoint index; plan assumes no draft head ships. |

Differences from the Nano base config that a converter/engine must not silently inherit: EOS 11 (not 2), routed_scaling_factor 2.5 (not 2.0), context 1M (not 262k).

## 3. Memory design — the whole engine in one table

Estimates below are arithmetic from the config, to be replaced by measured values in Phase 0.

| Component | Size (est.) | Lives in | Why |
|---|---|---|---|
| Routed experts (~29 B params, the bulk of the model) | ~16 GB at IQ4-class (~4.3 bpw) | **Pinned host RAM**, streamed over PCIe Gen 4 | Only 6 of 128 experts fire per layer per token; residency in VRAM is impossible and unnecessary |
| Non-expert core (embeddings + lm_head ~0.70 B, Mamba mixers ~0.89 B, shared experts ~0.46 B, attention + routers ~0.15 B) | ~2.2 B params ≈ 4.4 GB at BF16 | **VRAM, permanently resident** | Touched by every token; Mamba weights stay BF16 (see §6 risk: SSM quant sensitivity) |
| Mamba SSM state | 64 heads × 64 head_dim × 128 state × FP32 ≈ 2 MB/layer × 23 ≈ **48 MB** (+ small conv state) | VRAM | Fixed size regardless of context length — the hybrid architecture's gift |
| Attention KV cache | 6 layers × 2 KV heads × 128 dim = 6 KB/token at BF16, 3 KB/token at INT8 | VRAM | 32k ctx ≈ 96 MB (INT8); 128k ≈ 384 MB; 1M ≈ 3 GB (INT8) — 1M is a stretch goal, not the default |
| Expert hot cache | 1.0–1.5 GB | VRAM | Cache most-routed experts; sized by what's left |
| Activations / workspace / CUDA context | ~0.7 GB | VRAM | Fixed buffers, no per-token allocation |
| **VRAM total** | **≈ 6.2–7.0 GB of 8 GB** | | Leaves desktop headroom; tests run with mabel-voice stopped (GPU contention rule) |
| **RAM total** | ~16 GB experts + core staging, well inside 61 GiB | | NVMe holds the container; RAM is the working set (NInfer rule: NVMe only, serialized) |

**Context targets (amended 2026-12-19, Attila's directive — 128k+ is a first-class requirement, not a stretch):** default **128k**, supported 256k, stretch 1M (INT8 KV + vision-free text only). Gate 0 already verified VRAM closure at 128k (6.246 GiB, only ~35 MB above the 32k figure — the hybrid topology makes long context nearly free until KV dominates). For the 1M tier, evaluate asymmetric k8v4-style KV (K INT8 / V INT4, per Basalt-Ada) which cuts KV to ~2.3 KB/token. Marketing context is not a gate; measured context is.

## 4. Engine spec (v1)

- **Language/stack:** C++ / CUDA, sm_86 only (`-arch=sm_86`), CMake. No portability layer.
- **Borrowed, not rewritten:** tokenizer (HF `tokenizers`), cuBLAS for dense GEMM in prefill, the chat template + `nano_v3` reasoning-parser behaviour from the model card.
- **Written by us (the parts that are the point):**
  1. Weight container: one file, experts IQ4-block-quantised and laid out in routing order for sequential RAM reads; core BF16; per-tensor checksums (exact-payload discipline).
  2. Expert subsystem: pinned-RAM residency, per-layer router → async prefetch of the next layer's experts on a copy stream while the current layer computes, VRAM hot-expert cache with hit-rate counters.
  3. Mamba-2 kernels: causal conv1d (kernel 4), decode step with SSM state kept in registers/shared memory, chunked scan (chunk 128) for prefill.
  4. Attention: fused GQA decode for 2 KV heads; prefill via cuBLAS + flash-style tiling sized for sm_86 shared memory.
  5. IQ4 dequant GEMV for expert matmuls (decode is bandwidth-bound; this kernel *is* the decode speed).
  6. Runtime: single-slot, greedy + temperature/top-p sampling, CUDA graphs for the decode step, no per-token host allocation.
- **Server shape (v1.1, after correctness):** OpenAI-compatible HTTP on a test port (18081, never 8081), loopback only. ProjectTilde `/slots` dialect compatibility is a later, separate decision — not in this plan's critical path.

## 5. Phases, tests, and gates

Each phase ends at a gate. A failed gate stops the plan; it does not get argued around.

### Phase 0 — Inventory & reference (no engine code)
- Download the BF16 checkpoint (~63 GB) to NVMe on KING — **only on Attila's explicit go** (large download, KING change).
- Parse `model.safetensors.index.json`: exact per-group tensor inventory (experts vs core), confirm/deny any MTP tensors, verify the §3 estimates with real numbers.
- Freeze a golden set: ~20 fixed prompts (chat, code, terminal, long-context), greedy decoding, reference outputs/logits from the most trustworthy runnable source available (Transformers on CPU for short prompts; if a community/official GGUF of Cascade-3 appears, that becomes an additional reference).
- **Gate 0:** tensor inventory matches config; §3 memory table re-issued with measured numbers and still closes within 8 GB VRAM / 61 GiB RAM. If the core doesn't fit VRAM at BF16, the plan re-opens before any kernel work.

### Phase 1 — Stock baseline on KING (the number we have to beat)
- Convert Cascade-3 to GGUF with llama.cpp's `convert_hf_to_gguf.py` (`nemotron_h_moe`), watching for the §2 differences (EOS, scaling factor, pattern). Produce Q4_K_M and IQ4_XS builds.
- Run stock llama.cpp CUDA on KING: measure decode tok/s, prefill tok/s, VRAM/RAM, at ctx 4k / 32k / 128k / 256k, best offload settings found by sweep. The 128k row is the headline comparison, per the amended context targets.
- **Gate 1:** llama.cpp either (a) runs correctly → its numbers and outputs become the baseline + correctness oracle, or (b) fails/mis-converts → that failure is itself the finding, and Phase 2's correctness bar is the Phase 0 golden set alone. Either way the result is recorded before engine work starts.

### Phase 2 — Correctness skeleton
- Loader + forward pass, layer by layer, compared against the oracle after *each* layer type (embedding → Mamba → attention → MoE → head).
- Order: attention and MoE first (known quantities), Mamba-2 last (the hard kernel — conv + selective scan + FP32 state).
- **Gate 2 (original criteria):** greedy token-match ≥ 99% over 512-token generations on the golden set; top-5 logit cosine ≥ 0.999 on short prompts; perplexity delta vs reference within 1%. No performance work before this gate passes.
- **Gate 2 history & amendment (approved by Attila, gate owner, 2026-12-19):**
  - **Original scoring (FAIL — stands untouched as history in `docs/phase2_gate2.md`, commit `01c4a32`):** Autoregressive LCP 40.46% all-20 / 35.05% flagship-512 (9/20 exact full-sequence matches, including `state_01_registers` 437/437 and `long_02_needle_8k` 59/59) → FAIL; step-0 top-5 cosine min 0.999331 / mean 0.999898 → PASS; corpus PPL delta +0.1282% (PASS) / max single-prompt +6.8048% on `code_04_think_algo` → FAIL per-prompt.
  - **Diagnostic & independent review evidence (`docs/phase2_gate2_diagnostics.md` `67e00af`, `docs/PHASE2_GATE2_CARBON_REVIEW.md` & `docs/PHASE2_GATE2_RULING_PACKET.md` `35a29a8`, `docs/phase2_gate2_traces.md` `7a7ff15`):** Official `transformers==5.27.1` PyTorch CUDA on the same RTX 3070 fails the original criteria by the same margin against the CPU BF16 oracle (flagship LCP 30.73% `rpr=True` / 35.70% `rpr=False`; max single-prompt PPL +7.36% / +5.95% on `code_01_python_bugfix`; teacher-forced next-token match 98.39% vs our engine's 98.63%). Direct `L=0..51` traces of our engine against `PT-CUDA rpr=off` on `chat_01_instruct_short` (steps `0..34`), `code_04_think_algo` (prefill `T=50`), `term_01_systemd_debug` (steps `0..14`), and `code_01_python_bugfix` (steps `0..233`), plus isolated bug-exclusion checks on all 6 Attention layers and Mamba-2 `L0`, established zero non-routing kernel bugs: every first divergence is a tight MoE router rank-6/7 flip (`|c6 - c7| < 2e-3`) with smooth pre-flip residuals (`~1e-3`) or documented FP32-vs-BF16 Mamba decode precision casts (`0.0` bit-exact when HF's BF16 casts are injected).
  - **Amended Gate 2 criteria (verbatim from `docs/PHASE2_GATE2_RULING_PACKET.md` §5, approved by Attila 2026-12-19):**
    - **C1′′ (replaces greedy-LCP ≥ 99%):** Teacher-forced next-token match ≥ 98.5% across all 4,165 tokens **and** ≥ PT-CUDA rpr=off's match, **and** a per-prompt teacher-forced floor of 93% (worst current prompt: `chat_01` at 93.65%). Every mismatch with CPU `logit[ref] − logit[cand]` gap > 1.0, and every mismatch not shared with the control at gap ≥ 0.75, must be traced to a verified router flip or documented precision cast. Autoregressive LCP is reported as a regression metric, never a pass/fail bar against the CPU oracle. Direct engine-vs-control teacher-forced agreement is reported alongside.
    - **C2′′ (extends cosine):** Step-0 top-5 cosine ≥ 0.999 (already PASS) **plus** teacher-forced top-5 logit cosine across all 4,165 steps: mean ≥ 0.999, p01 ≥ 0.995.
    - **C3′′ (replaces per-prompt PPL ≤ 1%):** Corpus PPL delta ≤ 1% vs CPU **and** ≤ 0.25% vs PT-CUDA rpr=off (current: +0.128% vs CPU, +0.0997% vs rpr=off); any prompt with |NLL difference| > 0.02 nats/token vs rpr=off requires a verified router-flip trace — `code_04_think_algo` is the named case Step 1 must close.
  - **Amended Gate 2 verdict: PASS (2026-12-19).** C1′′ PASS (`4,108/4,165 = 98.63%` ≥ `98.5%` and > `PT-CUDA rpr=off` `98.39%`; worst prompt `chat_01` `93.65%` ≥ `93%`; 3/3 high-gap misses traced & explained, `0` unexplained; direct control TF agreement `4,096/4,165 = 98.34%`). C2′′ PASS (step-0 min `0.999331` ≥ `0.999`; 4,165-step TF mean `0.999902` ≥ `0.999`, p01 `0.999263` ≥ `0.995`). C3′′ PASS (corpus PPL `+0.1282%` vs CPU ≤ `1%`, `+0.0997%` vs `PT-CUDA rpr=off` ≤ `0.25%`; `code_04_think_algo` traced to single token `tok=42` `L13` flip `pt_gap=0.00015`, 0 kernel bugs). Verified BF16 engine outputs frozen in `tests/bf16_baseline/` (`manifest.json`, commit `a640d6a`) as the Phase 3 quantization baseline.

### Phase 3 — The KING-specific parts
- Expert RAM residency + prefetch + hot cache; IQ4 expert GEMV; CUDA-graphed decode.
- Instrument everything: expert cache hit rate, PCIe bytes/token, per-layer time. The engine's claims come from its own counters.
- **Phase 3 amendments (2026-12-19):**
  - **Build seat handoff:** The implementation build seat moved from OpenCode to Antigravity CLI on 2026-12-19 after the Google AI Ultra third-party allowance was exhausted.
  - **Non-Mamba dense core quantization (approved by Attila, 2026-12-19):** Step 4 live counter profiling (`docs/phase3_step4_benchmark.md`) established that keeping the full non-expert core in BF16 forces `3,807 MB/tok` of dense VRAM reads (plus `768 MiB` BF16 KV at `128k`), hitting a hard physical floor of `~12.5 ms/tok` (`~80 tok/s`) on KING's sustained `370 GB/s` GDDR6 wall before executing a single routed expert — making the `128k` Gate 3 bar (`88.8–94.8 tok/s`) physically unreachable. Attila approved quantizing the **non-Mamba** dense core to match the Phase 1 GGUF tensor-type map (`docs/phase1_conversion.md`): `shared_experts -> IQ4_NL` (32-wide), `attention -> IQ4_NL` (32-wide, Q/K un-permuted), `lm_head -> Q8_0`, while keeping **all Mamba-2 tensors strictly BF16** (Rule 3), and routers/norms BF16/F32. This removes `~1,190 MB/tok` (`-3.22 ms/tok`) of dense reads and frees `~1.16 GiB` of VRAM for hot-expert cache slots.
  - **KV cache stays `f16` (BF16) — INT8 KV NOT approved:** Phase 1 measured `f16` KV outperforming `q8_0` KV by `+46%` at `128k` on KING; KV stays `f16` unless future measured evidence supports a separate proposal.
- **Gate 3 (the go/no-go for the whole project):** decode ≥ **1.5× the Phase 1 llama.cpp baseline** at 32k context (and 128k headline context per the amended context targets), stable over a 30-minute soak, VRAM ≤ 7.5 GB, no RAM growth. Stretch target 2×. Below 1.5×, the honest outcome is "stock llama.cpp + our converter" and the custom engine stops here.

### Phase 4 — Usability & evaluation
- HTTP server on 18081 (loopback), chat template + reasoning parser verified against the model card's examples.
- Spot evals (our own runs, labelled as such): a handful of SWE/terminal tasks in the style of the vendor table (DeepSWE / Terminal-Bench formats) vs the vendor-claimed 55.4 / 85.3 — not a replication claim, a smoke check that the quantised engine didn't break the model.
- Long-context probe: needle retrieval at 32k, 128k, and 256k. Needle failure at 128k is a Phase 4 defect, not a footnote — 128k is the default tier.
- **Gate 4:** evals within a few points of the Phase 1 baseline build's own scores on the same tasks (engine vs engine, not engine vs NVIDIA's H100 numbers).

## 6. Known risks, stated up front

1. **Mamba quant sensitivity.** Community quant work on this family excludes Mamba layers from low-bit quantisation — INT4 on SSM weights is reported to cause state divergence over long sequences. Our design already keeps Mamba BF16; if Phase 2 shows divergence anyway, suspect the scan kernel's FP32 handling before the weights.
2. **No speculative head.** Config shows no MTP block. Decode speed must come from bandwidth engineering (expert streaming, dequant GEMV), not drafting. An n-gram/self-draft trick is explicitly out of v1 scope.
3. **Prefill will be the weak side.** Chunked Mamba scan + MoE prefill over PCIe-streamed experts; expect prefill well below NInfer-Qwen's ~2.5k tok/s. Gate 3 measures decode; prefill is reported, not gated, in v1.
4. **Converter drift.** Cascade-3's deltas from Nano (EOS 11, scaling 2.5, 1M positions) are exactly the kind of thing a converter silently gets wrong. Phase 1 includes a deliberate diff of converted metadata against config.json.
5. **GPU contention.** KING's card is shared with mabel-voice and ComfyUI. All benchmark phases run in a declared window with voice stopped, like ProjectTilde windows — results from a contended card are not results.

## 7. What Attila decides, and when

| Decision | Needed at |
|---|---|
| Approve the ~63 GB BF16 download + GGUF workspace on KING's NVMe | Before Phase 0 |
| Approve llama.cpp build/conversion work on KING | Before Phase 1 |
| Go / no-go after Gate 1 baseline (is the prize worth the build?) | End of Phase 1 |
| Go / no-go at Gate 3 (custom engine vs stock) | End of Phase 3 |

Nothing in this plan authorises any of those steps by itself. Recommend-only until each is given.
