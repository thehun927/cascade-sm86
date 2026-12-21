# Phase 2 Audit — Mabel's Review

*Mabel is the project's coordinating/reviewing agent (see `docs/DEVELOPMENT.md`).*

**Date:** 2026-12-19
**Reviewed:** `docs/phase2_audit.md` (commit `f0e034d`, branch `phase2-correctness-skeleton`)
**Verdict: APPROVED. Proceed to Step 3 (scaffold) and Step 4 (bring-up).**

## What was verified in review

- Config inventory matches the Phase 0 exact config pull on every field checked (52 layers and pattern, attention layers {5,12,19,26,33,42}, hidden 2688, 128 experts top-6 + 1 shared, routed_scaling_factor 2.5, norm_topk_prob, BOS 1 / EOS 11 / PAD 0, Mamba 64 heads x 64 head_dim, ssm_state_size 128, chunk 128, conv 4, NoPE, untied embeddings, no MTP tensors).
- Tensor reconciliation closes: 3 + 52 + 24 + 92 + 5,888 + 184 = 6,243, matching the Phase 0 inventory exactly.
- Memory budget (~4.7–4.9 GiB total) is consistent with Gate 0's 4.118 GiB non-expert core and leaves >2.5 GiB headroom on KING.
- Gate 2 mechanics in §7 map correctly onto summary.json (frozen input_ids, stop set {11, 2}, 15/20 EOS-11 / 0 EOS-2 / 5 cap, 4,165 tokens).

## Findings endorsed

1. **BF16 source = HF safetensors.** The byte-level evidence is decisive: the BF16 GGUF's attn_q/attn_k are row-permuted in all 6 attention layers (the llama.cpp converter's LlamaModel.permute applied to a NoPE model). Attention outputs are invariant under the joint permutation, so no Phase 1 result is invalidated — but the frozen K-cache oracle tensor would never match a GGUF-loaded engine, and the safetensors loader is simpler and bit-exact. Correct call.
2. **Oracle aliasing artifact handled correctly.** The frozen prefill layer_00 ssm_state is a zero-copy view overwritten by decode1 (a Phase 0 harness bug, honestly surfaced). Never modify tests/golden_ref; the validation plan routes around the aliased tensor and the read-only phase2 fixture regenerates the true prefill state for diagnostics.
3. **Layer-04 input fixture plan is sound.** The fixture is anchored by asserting PyTorch layer 5 on the generated input reproduces the frozen oracle outputs to 0.0 before the fixture is trusted.

## Notes carried forward (not blockers)

- **Fork-spike flag:** the GGUF Q/K permutation also rides the IQ4_NL GGUF. When the sibling NInfer fork spike uses the GGUF converter route, check whether the target loader expects llama.cpp's permuted layout or the HF layout before comparing tensors.
- **MoE accumulation dtype:** §4.5 shows HF's BF16 index_add_ accumulation is bit-exact on prefill layer_06 while FP32 accumulation sits at cos 0.999968. Either passes Gate 2 tolerances; pick deliberately, document the choice in PHASE2_STATUS.md, and stay consistent between prefill and decode.
- The decode1 ssm_state residual (rel_l2 0.0018) attributed to HF BF16 dt/dBx rounding is plausible and bounded; if Mamba bring-up shows a larger divergence, that attribution is the first hypothesis to re-test, not the last.
