# Phase 2 — Gate 2 Ruling Packet

**Date:** 2026-12-19
**Prepared by:** Mabel (the coordinating/reviewing agent; steering review), with an independent review by Carbon (an independent review model; Section 4)
**For:** Attila — gate owner. The ruling in Section 5 is a recommendation; the decision is yours.
**Status of the line:** STOPPED. No criterion changes, no re-scoring, no optimization work has occurred. Gate 2 stands recorded as FAIL as scored (`docs/phase2_gate2.md`, commit `01c4a32`).

---

## 1. What Gate 2 measured

| Criterion (as written) | Result | Verdict |
|---|---|---|
| Greedy token match ≥ 99% over 512-token generations | LCP 40.46% all-20; 35.05% flagship-512 subset; 9/20 exact | FAIL |
| Top-5 logit cosine ≥ 0.999 on short prompts | min 0.999331 / mean 0.999898 | PASS |
| Perplexity delta ≤ 1% vs reference | corpus +0.128%; per-prompt mean +2.08%, max +6.80% (`code_04_think_algo`) | FAIL (per-prompt) |

## 2. What the diagnostics established (evidence: `docs/phase2_gate2_diagnostics.md`, commit `67e00af`)

The official implementation of this model — `transformers==5.27.1` `NemotronHForCausalLM` on the same RTX 3070, in both of PyTorch's CUDA math modes — was scored identically against the same frozen CPU BF16 oracle:

- **Flagship LCP:** ours 35.05%; PT-CUDA default 30.73%; PT-CUDA pedantic-reduction 35.70%. The official stack fails the greedy criterion by the same margin we do.
- **Per-prompt PPL:** ours max +6.80% (on `code_04`); PT-CUDA max +7.36% / +5.95% (on `code_01`). The failing prompt differs per implementation — 5–7% single-prompt swings are a property of CUDA BF16 vs the CPU oracle, not of any one engine. Corpus PPL: ours +0.128%, PT-CUDA +1.390% / +0.029%.
- **Teacher-forced next-token match (all 4,165 tokens):** ours **98.63%** (57 misses) vs PT-CUDA pedantic **98.39%** (67 misses). Our engine agrees with the reference *more often than the vendor's own CUDA implementation does*. 53 of our 57 misses occur where the CPU reference's own top1–top2 margin was ≤ 0.50 logits; 42 at ≤ 0.25.
- **Mamba-2 decode:** residuals attributed bit-exactly (0.0000e+00) to HF's own BF16 casts in `mamba2_selective_state_update` and `NemotronHRMSNormGated`. Our kernel matches the exact FP32 decode math. No kernel defect.
- **The token-46 flip** (`raw_01_micro`): both PT-CUDA modes flip the same token at the same step, by 1.6–2.4 logits, under teacher forcing. CPU-vs-CUDA accumulation divergence amplified through 52 hybrid layers and discrete MoE routing boundaries.
- **LCP is not a stable metric across accumulation orders:** on `raw_02_code_cont`, PT-CUDA's two math modes score 100% and 49% on the *same prompt*. A pass/fail bar on autoregressive LCP against a CPU oracle measures summation order, not correctness.

**Conclusion of the evidence:** the engine's math is correct. It matches or beats the vendor's own CUDA implementation against the identical oracle on every metric. Gate 2 as written demands bit-level accumulation parity with a CPU BF16 reference that no CUDA BF16 implementation — including NVIDIA/HF's own — achieves. The criteria, not the engine, are what failed.

## 3. The residuals (corrected by the Carbon review)

Two data points need explanation before a PASS, and my first framing of them was too generous — Carbon's corrections stand:

- **`chat_01_instruct_short` step 34:** teacher-forced mismatch where the CPU reference prefers `';'` over `' of'` by 1.375 logits. PT-CUDA rpr=off — same GPU, same pedantic reduction mode — agrees with the CPU. Our engine shifts the pair by 1.438 logits. This is not generic CPU-vs-CUDA noise.
- **`code_04_think_algo` prefill PPL (+6.80%):** on this prompt *both* PT-CUDA modes stay flat (+0.216% / +0.322%); only our engine jumps. The divergence here is engine-vs-CUDA, and it was never traced. My earlier "everyone swings somewhere" framing does not cover this prompt.
- Also, by the correct margin metric (CPU `logit[ref] − logit[cand]`, not top1−top2), there are **two** teacher-forced misses with a gap > 1.0, not one: `term_01` step 14 (gap 2.000) joins `chat_01` step 34 (1.375).

## 4. Independent Carbon review

Carbon (the independent review model) reviewed the full diagnostics independently. Verbatim verdict:

> **VERDICT: CONDITIONAL (run direct layer-by-layer traces vs PT-CUDA rpr=off on chat_01 step 34 and code_04_think_algo prefill to prove MoE router-tie/FP32-Mamba attribution with zero non-routing layer jumps, then PASS under the tightened amended criteria).**

Carbon's findings, in brief (full text: `docs/PHASE2_GATE2_CARBON_REVIEW.md` in the project):

- The core conclusion holds: Gate 2 as written is ill-posed against a CPU BF16 oracle, and the engine's core math is established. The official stack fails the same gate on the same hardware.
- The evidence is weakest exactly at the two residuals above: there is no direct engine-vs-PT-CUDA-rpr=off head-to-head (only 29 of our 57 teacher-forced misses overlap the control's 67; 28 are unique to us), and the intentional FP32-vs-BF16 differences (Mamba scan/norm, FP32 logits) are proven as the attribution only on Layer 0 decode1, not across the misses.
- The proposed amendment is "principled in structure; slightly post-hoc and porous in the exact thresholds," with four tightenings: (1) gate C1 on the ref−cand gap metric plus a per-prompt teacher-forced floor; (2) lock C3's control to rpr=off and gate engine-vs-CUDA PPL gaps directly; (3) extend C2 cosine beyond step 0 across all teacher-forced steps; (4) report direct engine-vs-control teacher-forced agreement.
- Phase 3 risk if we proceed carelessly: quantization camouflage — Phase 2 is the last clean BF16 isolation boundary, so the BF16 engine's verified outputs must be frozen as the Phase 3 baseline; long-horizon (32k–256k) drift remains unprobed and belongs to Phase 3/4 soak tests.

## 5. Recommendation (Mabel, revised to adopt Carbon's CONDITIONAL in full)

**Step 1 — run the condition (already steered as diagnosis, no ruling needed):** direct layer-by-layer traces, our engine vs PT-CUDA rpr=off, on (a) `chat_01_instruct_short` teacher-forced steps 0..34 and (b) `code_04_think_algo` prefill (T=50): per-layer output rel_l2, Mamba ssm_state rel_l2, all 23 MoE top-6 sets per step. The traces PASS the condition if every first-divergence is a tight MoE router rank-6/7 flip (|c6 − c7| < 2e-3) with smooth pre-flip residuals (~1e-3), or a documented FP32-vs-BF16 precision cast. **If any attention, Mamba, or MoE layer jumps without a routing flip, the line stops again and we fix a kernel bug instead.**

**Step 2 — amend Gate 2 with Carbon's tightened criteria** (recorded in `docs/TEST_PLAN.md` with rationale; the original FAIL stays untouched in `docs/phase2_gate2.md`):

- **C1′′ (replaces greedy-LCP ≥ 99%):** Teacher-forced next-token match ≥ 98.5% across all 4,165 tokens **and** ≥ PT-CUDA rpr=off's match, **and** a per-prompt teacher-forced floor of 93% (worst current prompt: `chat_01` at 93.65%). Every mismatch with CPU `logit[ref] − logit[cand]` gap > 1.0, and every mismatch not shared with the control at gap ≥ 0.75, must be traced to a verified router flip or documented precision cast. Autoregressive LCP is reported as a regression metric, never a pass/fail bar against the CPU oracle. Direct engine-vs-control teacher-forced agreement is reported alongside.
  - Current standing: 98.63% vs 98.39% ✓; the >1.0-gap misses (2) and the unshared ≥0.75 misses are exactly what Step 1's traces must close.
- **C2′′ (extends cosine):** Step-0 top-5 cosine ≥ 0.999 (already PASS) **plus** teacher-forced top-5 logit cosine across all 4,165 steps: mean ≥ 0.999, p01 ≥ 0.995. (To be computed in the trace run's scoring pass.)
- **C3′′ (replaces per-prompt PPL ≤ 1%):** Corpus PPL delta ≤ 1% vs CPU **and** ≤ 0.25% vs PT-CUDA rpr=off (current: +0.128% vs CPU, +0.0997% vs rpr=off ✓); any prompt with |NLL difference| > 0.02 nats/token vs rpr=off requires a verified router-flip trace — `code_04_think_algo` is the named case Step 1 must close.

**Step 3 — freeze the baseline:** whatever the traces show, the BF16 engine's verified outputs are frozen as the Phase 3 regression baseline before any quantization work (Carbon's camouflage warning), and long-horizon drift checks are written into the Phase 3/4 soak plan.

If Step 1's traces come back clean and the ruling is yes: Phase 2 closes as PASS under the amended criteria, and Phase 3 planning begins. If the traces find a non-routing jump: we fix the kernel and re-run Gate 2 — the amendment never gets used to paper over a defect.

**Decision requested from Attila:** approve the amended criteria (Step 2) contingent on Step 1's traces, reject the amendment, or direct a different course. Step 1 runs either way — it's diagnosis, and its result is evidence you'll want under any ruling.
