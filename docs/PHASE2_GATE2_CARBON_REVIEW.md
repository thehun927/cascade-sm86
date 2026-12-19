### 1. Does the evidence establish math correctness and CPU-vs-CUDA BF16 divergence? Where is it weakest?

**Mostly yes for core architectural correctness; incomplete for full engine-vs-CUDA equivalence.**

The diagnostics decisively prove that **Gate 2 as originally written is ill-posed against a CPU BF16 oracle** on a 52-layer hybrid architecture with 23 discrete top-6-of-128 MoE routers and a BF16 residual stream. Official `transformers==5.27.1` on the same RTX 3070 (`0.0` bit-exact self-test vs upstream `.cuda()`) fails the exact same gate:
- **Flagship 8×512 greedy LCP:** Our engine’s **35.05%** (`1,137/3,244`; **40.46%** across all 20 prompts, with 9/20 bit-exact full sequences including `long_01_needle_2k` `31/31` and `long_02_needle_8k` `59/59`) sits right between `PT-CUDA default` (**30.73%**) and `PT-CUDA rpr=off` (**35.70%**).
- **Teacher-forced (TF) parity (4,165 steps):** Our engine (**98.63%**, 57 misses) slightly outperforms `PT-CUDA rpr=off` (**98.39%**, 67 misses). Of our 57 misses, **42 (73.7%)** occur at CPU `top1-top2` margins $\le 0.25$ (1–2 BF16 ULPs at logit magnitude ~20–30, where 1 BF16 ULP = `0.125`) and **53 (93.0%)** at $\le 0.50$.
- **Corpus PPL & Mamba-2 math:** Corpus PPL delta is **+0.1282%** (`35.0701` vs `35.0252`; `PT-CUDA default` fails even corpus PPL at **+1.3904%**). Experiment 3 proves Layer-0 `decode1` Mamba-2 `conv_state` error is `0.0`, our CUDA kernel matches exact FP32 scan+norm (`1.9707e-3` vs `1.9722e-3`), and the remaining residual vanishes to **`0.0`** when HF’s own BF16 `dB`/`dBx` and pre-weight `NemotronHRMSNormGated` casts are injected. Meanwhile, both `PT-CUDA` modes still flip `raw_01_micro` step 46 (`1010` vs `1267`) by `1.625–2.375` logits.

**Where the evidence is weakest:**
1. **No direct `Our Engine` vs `PT-CUDA rpr=off` head-to-head scoring.** Comparing both separately against CPU proves CPU-vs-CUDA divergence exists, *not* that our engine and `PT-CUDA rpr=off` (same GPU, same pedantic FP32 GEMM reductions) diverge for the same reasons. Only **29 of our 57 TF misses** overlap with `PT-CUDA rpr=off`’s 67 misses (**28 unique to us**).
2. **Unexplained `code_04_think_algo` prefill PPL outlier (+6.805%).** On `code_04_think_algo` (`T=50`, CPU PPL `69.6738`), *both* `PT-CUDA` modes stay flat against CPU (**0.216%** and **0.322%**), whereas our engine jumps to **`74.4150` (+6.805% vs CPU; +7.15% / +0.069 nats/tok vs `PT-CUDA rpr=off`)**. That divergence is *our engine vs CUDA*, not CPU vs CUDA, and was never traced.
3. **Intentional math differences vs HF are conflated with GEMM accumulation.** Unlike HF `PT-CUDA`, our engine keeps Mamba-2 `dBx`, `S@C`, `+D*x`, and pre-weight gated RMSNorm in **FP32** (prefill sequential scan + decode), uses custom online-softmax GQA vs PyTorch `sdpa`, and outputs **FP32 `lm_head` logits** instead of BF16-quantized (`0.125`-step) logits. Those cleaner FP32 choices legitimately shift tight MoE router boundaries relative to *both* PT-CPU and PT-CUDA, but that attribution is only proven on Layer 0 `decode1`, not across the 28 unique TF misses or `code_04`.

---

### 2. Proposed Gate 2 amendment: principled or goalpost-moving? What to change?

**Principled in structure; slightly post-hoc and porous in the exact thresholds.**

Demoting 512-token autoregressive LCP from pass/fail to reported is **principled**: free-running greedy argmax through 23 discrete top-6 MoE routers in BF16 is chaotic under 1-ULP perturbations, rejecting official PyTorch CUDA at `30.73–35.70%`. Replacing AR LCP with teacher-forced match + corpus PPL + control-envelope checks tests local operator correctness without Lyapunov amplification.

However, four loopholes look tailored to current numbers and should be tightened:
1. **Fix the margin metric in C1 (`ref-cand`, not `top1-top2`) and add a per-prompt TF floor.** Setting `98.5%` right below our `98.63%` (a 5-token buffer over 4,165 tokens) lets long prompts mask short-prompt drops like `chat_01_instruct_short` (`59/63 = 93.65%`). Also, Table 2.1/2.3 shows **`2` misses** with CPU `logit[ref] - logit[cand] > 1.0` (`term_01` step 14 has `top1-top2 = 0.875` but `ref-cand = 2.000`, plus `chat_01` step 34 at `1.375`). Gate on **`CPU logit[ref] - logit[cand] > 1.0`** (and any **non-PT-CUDA-shared** miss $\ge 0.75$, which also covers `code_01` step 233 at `0.875`), and define "explained" strictly as *traced to a verified MoE router top-6 boundary flip or documented FP32-vs-BF16 precision cast with smooth pre-flip layer residuals*.
2. **Lock C3’s control to the matched math mode (`PT-CUDA rpr=off`) and gate engine-vs-CUDA PPL gaps.** Pooling `rpr=True` (`7.36%` max) to excuse our `6.80%` max when our engine runs `rpr=off` (`PT-CUDA rpr=off` max is `5.95%`) is goalpost-smoothing. Require corpus PPL $\le 1.0\%$ vs CPU *and* $\le 0.25\%$ vs `PT-CUDA rpr=off`, plus require any prompt where **`|NLL_ours - NLL_pt_cuda_rpr_off| > 0.02` nats (~2% PPL, specifically `code_04_think_algo`)** to have a verified MoE router-flip trace.
3. **Extend C2 cosine beyond step 0.** Step-0 top-5 cosine (`min 0.999331`) barely exercises cached decode. Add teacher-forced top-5 logit cosine across all 4,165 steps (`mean >= 0.999`, `p01 >= 0.995`).
4. **Report direct `Our Engine` vs `PT-CUDA rpr=off` TF agreement.**

---

### 3. `chat_01_instruct_short` step 34: investigate before PASS, or acceptable residual?

**Investigate before a PASS.**

At `chat_01` step 34 (74 total tokens in, also our exact AR divergence point), CPU prefers `1059 ';'` (`28.625`) over `1307 ' of'` (`27.25`) by **`+1.375` logits (11 BF16 ULPs)**. `PT-CUDA rpr=off` on the exact same GPU **agrees with CPU**, whereas our engine shifts the pair by **`1.438` logits** to `[27.524, 27.461]` (margin `-0.0635`). Because `PT-CUDA rpr=off` shares our GPU, pedantic FP32 GEMM mode, and ascending-expert BF16 `index_add_`, this is **not** generic CPU-vs-CUDA GEMM rounding—and leaving it unexamined violates even the proposed amendment’s own `>1.0` explanation rule.

**Exact read-only diagnostic to run (together with `code_04_think_algo` prefill):**
1. **Layer-by-layer trace (`L = 0..51`) on `chat_01` TF steps `0..34` and `code_04` prefill (`T = 50`), comparing `Our Engine` directly against `PT-CUDA rpr=off`:** Record per-layer output `rel_l2`, Mamba `ssm_state` `rel_l2`, and all 23 MoE top-6 expert sets.
2. **Pass/fail criterion on the trace:** Locate the *first* `(step, layer)` where `Our Engine` and `PT-CUDA rpr=off` diverge. If pre-router hidden states match smoothly (`rel_l2 ~ 1e-3` from our FP32 Mamba scan/norm) and flip a tight rank-6/rank-7 MoE router score (`|c_6 - c_7| < 2e-3`), the discrepancy is benign and proven. If *any* Attention, Mamba, or MoE layer jumps without a top-6 routing flip, stop and fix the kernel bug.

---

### 4. Residual risk of proceeding to Phase 3 performance work on this evidence?

1. **Quantization camouflage (primary risk):** Phase 3 replaces BF16 routed experts (~29B/31.6B params) with custom IQ4 dequant GEMV, async PCIe prefetch, hot-expert caching, and CUDA graphs. Once 4-bit noise is present, a `1.4`-logit shift or `+6.8%` single-prompt PPL spike will be indistinguishable from IQ4 quantization error. Phase 2 is the last clean BF16-vs-BF16 isolation boundary.
2. **Long-horizon recurrent/KV drift at 32k–256k:** Phase 2’s longest decode is 512 tokens and longest prefill is `9,888` tokens (`long_02_needle_8k`, `59/59` exact—encouraging), whereas Gate 3/4 require a 30-minute soak at 32k and needle retrieval at 128k–256k. While keeping Mamba scan/state in FP32 is numerically *safer* than HF’s BF16 decode casts, multi-thousand-step state stability remains unprobed until Phase 3/4.
3. **Reference baseline variance:** Freezing `Our BF16 Engine`’s verified outputs alongside CPU/PT-CUDA will be needed in Phase 3 so CPU-vs-CUDA MoE tie noise does not pollute BF16-to-IQ4 degradation measurements.

VERDICT: CONDITIONAL (run direct layer-by-layer traces vs PT-CUDA rpr=off on chat_01 step 34 and code_04_think_algo prefill to prove MoE router-tie/FP32-Mamba attribution with zero non-routing layer jumps, then PASS under the tightened amended criteria).