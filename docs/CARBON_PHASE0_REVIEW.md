# Carbon Phase 0 review (Mabel, 2026-12-19)

*Carbon is an independent review model; Mabel is the coordinating/reviewing agent. See `docs/DEVELOPMENT.md` for who is who.*

Source: OpenCode session "Phase 0 test plan execution" (Gemini 4 Carbon), KING ~/Projects/cascade-sm86. Runtime 1m 40s, ~21K context.

## Verdict
Comprehension: PASS. Carbon restated the architecture, config deltas (EOS 11, routed_scaling_factor 2.5, 1M positions, no MTP in config), both hard gates, and the design centre accurately. Its Phase 0 plan is executable as written, with two amendments below.

## What Carbon caught that the plan missed
1. **Quant superblock alignment (real, plan-changing):** hidden_size 2688 and moe_intermediate 1856 are divisible by 32/64 but NOT 256. ggml 256-wide superblock K-quants (IQ4_XS, Q4_K) cannot tile those K-dimensions cleanly; expect fallback to 32-wide blocks (IQ4_NL / Q4_0 / Q5_0) or padded-256 in our own container. Gate 0 expert-footprint math must use 32-wide block sizes as the planning assumption; Phase 1 must record what llama.cpp actually falls back to.
2. **Naive HF MoE evaluation risk:** if the reference modeling code evaluates all 128 experts per token instead of top-6, golden generation faults ~63 GB from NVMe per token (~21x slower). Inspect modeling code before any generation run.
3. Bonus bring-up oracle (per-layer intermediate dumps on one micro-prompt) — adopted; makes Phase 2 layer-by-layer validation much cheaper.

## Amendments to Phase 0 before execution
- A1: Gate 0 math uses 32-wide quant blocks as the base case (see catch 1).
- A2: Golden-set generation lengths are set AFTER the 16-token smoke test measures CPU/mmap per-token latency. 512 tokens x 20 prompts on CPU BF16 may be many hours; rescope lengths (e.g. 512 for a few prompts, shorter for the rest) rather than discovering it mid-run.
- A3 (minor): The "core on GPU, experts on CPU/mmap" split for reference generation is a hope, not a verified transformers capability for this custom modeling code. Treat CPU-only mmap as the base case in time estimates.

## Standing gates unchanged
- 63 GB checkpoint download still requires Attila's named go-ahead with exact target path.
- Metadata-first fetch (config/index/tokenizer, a few MB) is Step 1 and can proceed independently once approved.
