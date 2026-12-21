# Carbon Escalation Review — Tinker Slice B (`--k4-midlate`) Gate Failure

**Date:** 2026-12-21 ~06:35 EST  
**Reviewer:** Carbon (an independent review model, acting as advisory escalation reviewer under Attila's standing ladder; Mabel — the coordinating/reviewing agent — rules within the approved envelope; frozen-gate waivers belong solely to Attila)  
**Branch / Commit Reviewed:** `tinker-bdef` @ `3b90ef9` (`sliceB(k4): implement --k4-midlate (0x7ef202, no renorm); STOP LINE on Step-0 §4.2 cosine fail`)  
**Primary Artifacts Audited:** `bench/tinker/sliceB_correctness.json`, `bench/tinker/run_sliceB_val.py`, `docs/tinker_sliceB_k4.md`, `bench/tinker/gpu_lever1_2_routing_topk.json`, `bench/tinker/gpu_lever1c_shadow.json`, `bench/tinker/gpu_lever3_mamba_q8.json`, `bench/tinker/gpu_lever4_spec.json`, `bench/tinker/run_gpu_engine_probes.py`, `bench/tinker/sliceC_correctness.json`, `bench/tinker/sliceC_bench.json`, `docs/TINKER_FINDINGS.md`, and `$SLUICE_WORK_DIR/sliceB_val/tf_raw_{flag_off,k4_midlate}/`.

---

## Executive Verdict

1. **Concurrence on Root Cause (Q1):** **CONCUR.** Commit `3b90ef9` is a clean, faithful implementation of `--k4-midlate` (`mask 0x7ef202`, 12 MoE layers at `K=4`, no renormalization), and `flag_off` is bit-identical to Slice C across all `4,165` steps (`545.9M` logits). The §4.2 Step-0 failure (`step0_top5_cos_mean = 0.999228 < 0.9995`, `step0_top64_cos_mean = 0.998113 < 0.9985`) is **intrinsic to static prefill+decode `K=6 → K=4` pruning** and was already present in the Dec 20 probes (`0.999286` on `qcore`, `0.999332` on composed `Mamba Q8 + k4_12L`). Neon (the implementing coding agent) stopped the line properly per `AGENTS.md` Rule 6.
2. **Recommended Action (Q2):** **OPTION 1 — Park/drop Slice B (`--k4-midlate`) in this session, preserve the failed-gate evidence, restore `tinker-bdef`'s engine code to Slice C (`bba6eac`), and resume the queue.** Do **not** spend clean-window GPU hours on Option 2 (decode-only `k4`) or Option 3 (`dyn_tau = 0.08`) in this session, and advise Attila **against** Option 4 (waiving Step-0 for static `--k4-midlate`) in any case: per-prompt inspection shows `--k4-midlate` actually flips `chat_05_tool_call`'s Step-0 first token from `<tool_call>` (`14`) to `\n` (`1010`) across a `+2.01`-logit BF16 (`+1.29`-logit Slice C) margin.
3. **Impeachment of Downstream Findings Claims (Q3):** **YES — `TINKER_FINDINGS.md` has the exact same omitted-column problem on Slice D (`Q3_NL` host shadow), plus an unprobed Step-0 cliff on Slice F (`INT8` KV):**
   - **Slice D (`Q3_NL` VNNI shadow) is directly impeached:** `TINKER_FINDINGS.md` §8.3 reported `Q3_NL` shadow as `"Quality PASS"` / `"QUALITY PROVEN (95.27%)"`, omitting `tf_top5_cos_p01 = 0.993727` from `gpu_lever1c_shadow.json` — **already below Gate 3 §4.2's `>= 0.9940` bar (`-0.000273`)** even before VNNI `Q8` activation quantization. In addition, post-Slice-C `128k` hit rate (`73.48%`, `moe_cpu_wait = 2.29 ms` overlapping `moe_routed_gpu = 2.38 ms`) shrinks Slice D's `128k` upside from the Findings' `+8.0 tok/s` to **`~+2.5–4.5 tok/s`**.
   - **Slice F (`INT8` KV) has zero prior quality probe (`P6: NOT RUN`) and faces a `+0.000050` Step-0 margin:** Because prefill causal attention (`src/engine.cpp:761-775, 1985-1991`) reads directly from `k_cache`/`v_cache` after `kv_cache_append`, `INT8` KV directly perturbs Step-0 logits (where `flag_off` sits at `0.99954956`, only `5.0e-5` above `0.9995`!). A **3-minute fake-quant (`BF16 → INT8 → BF16` in `kv_cache_append`) §4.2 pre-check** (comparing per-head `128`-wide vs block-`32` `Q8_0` KV scales) must run *before* writing custom `sm_86` PTX `cp.async + mma` kernels.
   - **Queue Priority Advice (within Mabel's steering envelope):** Consider running **`E → F` ahead of `D`** (or gating `D` on a 3-minute §4.2 `p01` check with direct-from-BF16 `Q3_NL` + block-32 `Q8_0` activation quant before VNNI kernel engineering) so a foreseeable `p01 < 0.9940` stop on `D` does not block `E` (strictly lossless N-gram speculation) and `F` (`INT8` KV, explicitly requested by Attila).

---

## 0. Three Corrections / Tightenings to the Escalation Framing

Mabel's core summary of the numbers and governance is accurate. Three points in the framing need sharpening first:

1. **`--k4-midlate` would NOT pass Gate 2's amended `C2′′` criteria as written:**
   - The prompt notes that `C2′′` had a `>= 0.999` Step-0 cosine bar that `0.999228` would clear. In `docs/TEST_PLAN.md` (§5 Phase 2) and `tests/bf16_baseline/manifest.json` (`verified_gate2_amended_metrics`), `C2′′` gated **per-prompt Step-0 top-5 cosine `min >= 0.999`** (our BF16 engine scored `min = 0.999331`, `mean = 0.999898`) **plus** `4,165`-step TF `p01 >= 0.995`.
   - Under `--k4-midlate`, `step0_top5_cos_min` drops to **`0.996768`** (`chat_04_json_structured`, `-0.002976` vs `flag_off`), **7 of 20 prompts fall below `0.9990`** (vs `2/20` on `flag_off`), and `tf_4165_top5_cos_p01` is `0.994149 < 0.9950`.
2. **The Step-0 failure is not just fifth-decimal threshold friction — `--k4-midlate` broke a structural `<tool_call>` first token:**
   - Comparing `$SLUICE_WORK_DIR/sliceB_val/tf_raw_flag_off/` vs `tf_raw_k4_midlate/` at `s = 0` across all 20 golden prompts: `flag_off` (like Slice C, Slice A, and Gate 3) matches **`20 / 20` (`100%`) Step-0 argmaxes** against `tests/bf16_baseline/`.
   - `--k4-midlate` drops to **`19 / 20`**, flipping **`chat_05_tool_call`** (`381` prompt tokens) at `s = 0` from token **`14` (`<tool_call>`)** to token **`1010` (`\n`)**:
     - `bf16_baseline` Step-0 top-2: `14 (<tool_call>) = 25.472` vs `1010 (\n) = 23.464` (**`+2.008` logit margin**)
     - `flag_off` Step-0 top-2: `14 (<tool_call>) = 25.062` vs `1010 (\n) = 23.771` (**`+1.291` logit margin**, ~10 BF16 ULPs)
     - `k4_midlate` Step-0 top-2: `14 (<tool_call>) = 24.919` vs `1010 (\n) = 25.096` (**`-0.177` inverted margin** — the *only* TF miss on all 52 steps of `chat_05_tool_call`)
   - The Step-0 bar did its exact job: catching prompt-ingestion / control-token distortion (`<tool_call>` suppression and `-0.00298` cosine drop on `chat_04_json_structured`).
3. **The Dec 20 probe runner defect was structural, and `k4_12L` sits on a razor's edge on non-Step-0 bars too:**
   - `bench/tinker/run_gpu_engine_probes.py` (`run_eval_and_score`, lines 183–227) had **no `checks` pass/fail dictionary**, omitted `step0_top5_cos_mean` from its console `[score:...]` banner, **never computed `step0_top64_cos_mean` at all** (ignoring `got_logits_at_bf16_step0_top64`), and computed `step0_top5_cos_mean` at `probe_top5_token_ids[0]` (CPU-reference top-5) rather than §4.2's `bf16_step0_top64[:5]`.
   - Furthermore, on Dec 20, the composed stack `composed_mq8_k4_12L` in `bench/tinker/gpu_lever3_mamba_q8.json` **also failed `tf_top5_cos_p01 >= 0.9940` (`0.993953`)** — glossed over in `docs/TINKER_FINDINGS.md` §8.4 via the parenthetical `">= 0.9990 / 0.9940 (PASS standalone)"` while §0.2 still advertised the composed stack. This session's Slice B run cleared `p01` by only `+0.000149` (`0.994149`) and cleared `tf_match >= 95.00%` by only **`+2.25` tokens (`3,959` vs `3,957`, `95.054%`)**.

---

## 1. Question 1 — Implementation Audit & Root-Cause Verification

Every file in commit `3b90ef9` was audited against `kernels/moe.cu`, `src/engine.cpp`, and the archived Dec 20 JSONs:

- **Bitmask & Layer Selection (`src/engine.h:20`):** `kK4MidLateMask = 0x7ef202u` matches `gpu_lever1_2_routing_topk.json`'s `sharpest_12_midlate_eslots` (`[22, 20, 19, 21, 18, 12, 14, 15, 1, 13, 17, 9]` = layers `L51, L47, L45, L49, L43, L29, L34, L36, L03, L31, L40, L22`) bit-for-bit. *(Note: `eslot 1` is `L03` — the second MoE layer in the network — which entered the mask only because `run_gpu_engine_probes.py:350` filtered `eslot > 0` rather than `lidx >= 20`.)*
- **Router Top-K Ordering & No-Renorm Math (`kernels/moe.cu:38-86, 145-152`):** `moe_router_topk_f32_kernel` emits `out_idx[0..5]` in strict descending order of biased selection score `sigmoid(logit) + corr_bias[e]`, with `out_w[k] = 2.5 * sigmoid(logit_k) / sum6`. Keeping indices `0..3` selects the exact top-4 experts without renormalizing `out_w[0..3]`. In `T=1` decode, `h_sorted_w_pinned_[4..5] = 0.0f`, and `if (w == 0.0f) continue;` in `moe_combine_6_bf16_kernel` prevents reading unpopulated `slot_outs[4..5]` while remaining bit-exact for `K=6` (`w > 0`).
- **Prefill & Decode Consistency (`src/engine.cpp:859-943, 1084-1122, 2064-2119`):** Single-chunk prefill, spanned prefill, Tail-2048 prefill cache-seed tracking (`k_track`), and `T=1` streaming decode all apply `k4_mask` identically without renormalization; `tinker_k4_renorm` is removed. *(Trivial cosmetic nit: `--k4-midlate` is parsed twice in `run_bench` at `src/main.cpp:1643` and `1648`; dead duplicate branch, zero effect.)*
- **Cross-Container Reproducibility (`[measured]`):**
  - Dec 20 `qcore` (`BF16` Mamba) `k4_12L_no_renorm`: `TF = 95.08%`, `p01 = 0.994163`, `step0_top5 (probe_top5) = 0.999286`.
  - Dec 20 `mambaq8` `composed_mq8_k4_12L`: `TF = 95.22%`, `p01 = 0.993953`, `step0_top5 (probe_top5) = 0.999332`.
  - Dec 21 Slice B `mambaq8 + Slice C` `--k4-midlate`: `TF = 95.05%`, `p01 = 0.994149`, `step0_top5 (probe_top5) = 0.999306`, `step0_top5 (§4.2 bf16_top64[:5]) = 0.999228`, `step0_top64 = 0.998113`.

**Conclusion (Q1):** Implementation is 100% faithful; the failure is mathematical and variant-intrinsic. Across masked layers, ranks 5 and 6 still carry `22.06%–24.13%` of router weight mass (`gpu_lever1_2_routing_topk.json`). Dropping ~23% of routed MoE residual energy across all prompt tokens in 12 layers (starting at `L03`) shifts prompt KV representations and final prompt-last logits enough to miss both Step-0 bars and flip `chat_05_tool_call`'s `<tool_call>` token.

---

## 2. Question 2 — Option Analysis & Recommendation

### Why `k4`'s Expected Value Has Shrunk Since `TINKER_FINDINGS.md`
- **Gate 3's headline `128k` bar is already cleared without `k4`:** Slice A + Slice C deliver **`89.27 tok/s` at `128k`** (`>= 88.8` stock `1.50×` bar) and **`103.86 tok/s` at `4k`** (`>= 102.9` `1.50×` bar) with `8.97×` faster `128k` prefill (`53.1 s`), full `K=6` routing, and `f16` KV (`docs/tinker_sliceC_prefill.md`).
- **Diminishing MoE-miss returns at `128k`:** Slice A (`+156` slots → `791` slots) + Slice C (`bg=1`) already raised `128k` hit rate from `56.0%` → **`73.48%`** and shrank `moe_cpu_wait` from `3.99 ms` → **`2.29 ms/tok`**. Even on an identical token trajectory, cutting `17.4%` of routed lookups saves only `~0.4–0.5 ms/tok` (`+3–4.5 tok/s`), and in the actual Dec 20 composed `128k` run, trajectory shift dropped hit rate `72.1% → 61.2%` and **regressed `128k` speed (`87.60 → 85.44 tok/s`)**.

### Weighing Neon's Four Options (and a Potential Additional Fifth)

| Option | Technical & Governance Assessment | GPU Time Cost (this session) | Verdict |
|---|---|---:|---|
| **1. Park/drop `--k4-midlate`; proceed to remaining queue** | Preserves strict §4.2 compliance, zero quality compromise, zero wasted GPU window, keeps `flag_off` Slice C (`89.27 tok/s` @ `128k`) intact, frees the entire remaining clean window for lossless Slice E and Attila-requested Slice F. | **`0 min`** | **RECOMMENDED** |
| **2. Decode-only `--k4-midlate` (`K=6` prefill, `K=4` `T=1` decode)** | **Best variant *if* Lever 2 is ever revisited:** keeping `K=6` in `T > 1` prefill makes Step-0 cosines (`0.999550 / 0.998636`), `20/20` Step-0 argmaxes (`<tool_call>` intact!), and Corpus PPL (`+0.6737%`) **bit-identical to `flag_off` by construction**, while keeping ~100% of decode speedup (Slice C prefill is already `53 s` @ `128k` and doesn't need `K=4`). **Why NOT in this session:** on `s >= 1` (`4,145` decode steps), static `k4` scored `95.054%` TF (`+2` tokens margin!) and `p01 = 0.994149` (and Dec 20 composed `mambaq8+k4` failed `p01` at `0.993953`). Re-running §4.2 + 4-tier interleaved benches costs **~25–30 min** and risks a *second* thin gate fail on `tf_match` or `p01` for `+3–5 tok/s` (`4k/32k`) and `~0` reliable `128k` gain. *(If revisited later, also drop early `L03` `eslot 1` → 11-layer mask `0x7ef200`.)* | `~25–30 min` (+ 2nd-fail risk) | **Defer / optional follow-up experiment only** |
| **3. Dynamic tail-drop (`tau = 0.08`, no renorm)** | **Trap on both ends:** (a) In `gpu_lever1_2_routing_topk.json`, `w6_mean` is `10.4%–13.2%` across all 23 layers, so `w / sum6 < 0.08` rarely fires (`eval` wall `115.97 s` vs `116.28 s` base; `< +1.5 tok/s` upside, never speed-benched); (b) even that tiny perturbation cost `-0.000070` on `step0_top5` (`0.999591 → 0.999521`), which on Slice C (`0.999550`, `+0.000050` headroom) projects to **`~0.999480 < 0.9995` (FAIL)**. | `~25–30 min` (likely Step-0 FAIL) | **REJECT** |
| **4. Waive Step-0 bars for opt-in `--k4-midlate`** | Outside Mabel/Carbon authority (Attila only). Advise **against** waiving in any case: flipping `chat_05_tool_call` from `<tool_call>` to `\n` across a `+2.01`-logit BF16 margin is a real functional regression, not metric pedantry. | N/A (blocked) | **DO NOT RECOMMEND** |

**Concrete Git Handling for Option 1:** Do not erase failed-gate history (`AGENTS.md` Rule 6). Keep `bench/tinker/sliceB_correctness.json`, `docs/tinker_sliceB_k4.md`, and this review committed in repo history (or tag/branch `tinker-sliceB-parked` at `3b90ef9`), revert only the `--k4-midlate` code hunks (`kernels/moe.cu`, `src/`, `tools/cascade_server.py`) back to `bba6eac` parity, verify `build/cascade_engine` matches `bba6eac`, and continue the remaining queue.

---

## 3. Question 3 — Full Audit of `TINKER_FINDINGS.md` Claims for Slices D, E, and F

Auditing every correctness record in `bench/tinker/*.json` against all **7** frozen Gate 3 §4.2 checks exposes **one direct impeachment (Slice D)**, **one unprobed razor-thin Step-0 hazard (Slice F)**, and **two integration invariants (Slice E)** that must be checked *before* full slice implementation.

### Complete Audit of Archived Dec 20 Probe JSONs vs Frozen Gate 3 §4.2 Bars

| Probe Artifact | Variant | Recorded §4.2 Failures in Raw JSON | Unrecorded §4.2 Metric | `TINKER_FINDINGS.md` Claim |
|---|---|---|---|---|
| `gpu_lever1_2_routing_topk.json` | `k4_6L_no_renorm` (`0x7c1000`) | **`step0_top5 = 0.999456 < 0.9995`** | `step0_top64` not computed | `"PASS ALL §4.2 BARS"` (**FALSE**) |
| `gpu_lever1_2_routing_topk.json` | `k4_12L_no_renorm` (`0x7ef202`) | **`step0_top5 = 0.999286 < 0.9995`** | `step0_top64` not computed | `"PASS ALL §4.2 BARS!"` (**FALSE** — caused Slice B fail) |
| `gpu_lever3_mamba_q8.json` | `composed_mq8_k4_12L` | **`tf_cos_p01 = 0.993953 < 0.9940`**, **`step0_top5 = 0.999332 < 0.9995`** | `step0_top64` not computed | §0.2 pitched stacked numbers; §8.4 noted `"PASS standalone"` |
| **`gpu_lever1c_shadow.json`** | **`dual_res_q3_realistic_cache` (Slice D basis!)** | **`tf_cos_p01 = 0.993727 < 0.9940`** (`-0.000273`) | `step0_top64` not computed | §0.4 / §6 / §8.3: `"QUALITY PROVEN (95.27%)"`, `"Quality PASS"` (**FALSE under §4.2!**) |
| `gpu_lever1c_shadow.json` | `dual_res_q3_worstcase_0slots` | `TF = 94.29% < 95%`, `mean = 0.998819`, `p01 = 0.991606` | `step0_top64` not computed | Cold ablation (disclosed as `94.29%`) |
| `gpu_lever1c_shadow.json` | `dual_res_q2_realistic_cache` | `TF = 94.19% < 95%`, `mean = 0.998765`, `p01 = 0.992260` | `step0_top64` not computed | Disclosed as `94.19%` |
| `gpu_lever3_mamba_q8.json` | `mamba_q8_only` (Slice A) | **None (`0` fails)** | Verified `7/7` in `sliceA_correctness.json` & `sliceC_correctness.json` | **TRUE (independently re-verified)** |
| *(No artifact — P6 not run)* | **Custom `INT8` KV (Slice F basis)** | **NEVER PROBED (`0` quality data on disk)** | All `7/7` §4.2 + `K1/K2` unprobed | Correctly labeled `UNAPPROVED / NOT RUN` |

---

### Specific Claims to Re-Verify Before Building Slices D, E, and F

#### A. Slice D — AVX-512 VNNI Dual-Resolution `Q3_NL` Host Shadow (**HIGH GATE-FAIL RISK**)
1. **Omitted `tf_top5_cos_p01` failure (`0.993727 < 0.9940`):** `TINKER_FINDINGS.md` §8.3 dropped the `p01` column just as §8.2 dropped Step-0. Because prefill never calls the CPU miss worker, `Q3_NL` shadow leaves Step-0 (`0.999550 / 0.998636`) and Corpus PPL (`+0.6737%`) untouched, **but** perturbs `T=1` decode tails enough to fail `p01 >= 0.9940` on `qcore`.
2. **Three compounding factors in the current codebase (`src/c3k_loader.cpp:581`, `src/cpu_iq4_worker.cpp:82-135`):**
   - **Double quantization (`BF16 → IQ4_NL → Q3_NL`):** `requantize_iq4_matrix_to_qnl` quantized `Q3_NL` from `IQ4_NL` rather than BF16 safetensors, yielding only `cos = 0.965–0.984` (`rel_l2 = 0.189–0.263`) vs `IQ4_NL` (`gpu_lever1c_shadow.json`) and adding `70.1 s` to startup.
   - **VNNI `vpdpbusd` adds activation quantization (`x → Q8` and `relu2(up) → Q8`):** The Dec 20 probe used exact FP32 activations (`_mm512_fmadd_ps`). `relu2` intermediates (`max(0, x)^2`) have squared outlier tails; quantizing `down_proj` activations coarsely for `vpdpbusd` will degrade `p01` further unless quantized per-32-element block (`Q8_0` block-32) with FP32 block scale accumulation.
   - **Inflated cache slots in `--eval-teacher-forced` & smaller post-Slice-C upside:** `tasks_vs_bf16_baseline.json` uses `max_seq_len = 10,240` (`~920` auto-fit slots on `mambaq8`, **not** `128k`'s `791` slots or `256k`'s `660` slots!). Meanwhile, Slice C's `73.48%` `128k` hit rate (`moe_cpu_wait = 2.29 ms` overlapping `moe_routed_gpu = 2.38 ms`) cuts Slice D's realistic `128k` gain from `+8.0 tok/s` to **`~+2.5–4.5 tok/s`** (`+4–6 tok/s` at `32k`/`256k`).
3. **Mandatory Pre-Verification Gate for Slice D (~3 min before full slice build):**
   - Prototype the exact VNNI integer dot-product math (`block-32 Q8_0 activation × Q3_NL`) and run `--eval-teacher-forced` against `tests/bf16_baseline/` at **both** `--moe-cache-mib -1` and `128k`-equivalent `--moe-cache-mib 4230` (`791` slots). If `BF16 → IQ4_NL → Q3_NL` fails `tf_top5_cos_p01 >= 0.9940`, either quantize the shadow from BF16 / widen to `~3.75–4.0 bpw` (or 4-bit VNNI if faster than `61.3 GB/s` FCLK allows, though `IQ4_NL` is already FCLK-bound at `91.5 us`), **or park Slice D immediately** without burning kernel-tuning hours.

#### B. Slice F — Custom `sm_86` `INT8` KV Cache (**UNPROBED + `+0.000050` STEP-0 HEADROOM**)
1. **Why Slice F Can Hit the Exact Same Step-0 Stop Rule as Slice B:**
   - In `src/engine.cpp:761-775` and `1985-1991`, prefill appends `K, V` to `k_cache, v_cache` first and `gqa_flash_prefill_tc_bf16_kernel` reads `k_cache, v_cache` directly across chunks/tokens.
   - Therefore, storing KV in `INT8` perturbs **prefill attention outputs, Step-0 logits, and Corpus PPL** — and `flag_off` sits at **`step0_top5_cos_mean = 0.99954956` (`+0.000050` margin above `0.9995`)** and `step0_top64_cos_mean = 0.99863614` (`+0.000136` margin above `0.9985`).
   - Also note: both **decode** (`gqa_flash_decode_bf16`) **and prefill FA2** (`gqa_flash_prefill_tc_bf16_kernel`) read `k_cache, v_cache`, so both kernels must support the `INT8` KV layout.
2. **Mandatory 3-Minute Fake-Quant Pre-Check BEFORE Writing PTX (`cp.async + PRMT + mma`):**
   - Before writing custom `sm_86` Tensor-Core `INT8` KV kernels, inject a 10-line round-trip fake quantizer (`BF16 → INT8 + scale → BF16`) inside `kv_cache_append_bf16_kernel` and run `--eval-teacher-forced` (`60 s`) + `--test-kv-integrity` K2 `10/10` passkeys (`~13 min` post-Slice-C).
   - Test **(i) per-head-token scale** (`1` FP16 scale per `128` dims = `1.0156 B/elem`, `TINKER_FINDINGS.md` §5.3's proposal) vs **(ii) block-32 `Q8_0` scale** (`4` FP16 scales per `128` dims = `1.0625 B/elem`, costing only `+18 MiB` = `3` cache slots out of `+71` freed at `128k` while providing `~6–10 dB` better protection against channel outliers). Lock the quantization granularity that clears `step0_top5 >= 0.9995` and `10/10` K2 passkeys *before* writing PTX.

#### C. Slice E — N-Gram / Prompt-Lookup Speculative Decoding (**HIGHEST CONFIDENCE ON §4.2, TWO ENGINEERING INVARIANTS**)
1. **Why Slice E is safest against §4.2:** Greedy rejection verification is distributionally lossless, and `s = 0` prefill is untouched (`0.999550 / 0.998636`).
2. **Two specific claims / invariants to enforce so Slice E stays lossless and zero-regression when OFF:**
   - **Multi-row decode-equivalent `B <= 5` verify kernels (avoid cuBLAS GEMM reduction drift):** Phase 2 proved that switching `T = 1` GEMV reduction order to `T > 1` cuBLAS BF16 GEMM flips tight MoE router rank-6/7 boundaries. Because `B <= 5` (`5 FLOP/B` << `sm_86`'s `~110 FLOP/B` ridge) is still strictly GDDR6/DDR5 bandwidth-bound, extending our `T = 1` `IQ4_NL` / `Q8_0+dt` / FlashDecode kernels to `B = 1..5` rows (reading weights/KV once across `B` vectors with identical per-row FP32 reduction order!) keeps `B > 1` verification **bit-exact (`0.00e+00`) to `T = 1` decode** and avoids `20 MB` BF16 dequant scratch overhead.
   - **Lazy VRAM snapshot allocation & read-only `ExpertCache` verify:** Allocate the `50.5 MiB` Mamba state snapshot + `B = 5` scratch (`~14` cache slots) **only when `--spec-ngram` is enabled** (so `flag_off` loses `0` slots and remains bit-identical to Slice C), and keep `ExpertCache` read-only during draft verification (committing LRFU decay/admissions only for the `a` accepted tokens, per `TINKER_FINDINGS.md` §4.5). Re-measure `T_verify(B)/T_verify(1)` directly on Slice C (`Mamba Q8_0`), since `gpu_lever4_spec.json`'s `2.24×` ratio was measured on stock `llama.cpp` (`BF16` Mamba).

---

## 4. Summary Recommendation to Mabel

1. **Rule Option 1 on Slice B:** Park `--k4-midlate` (`3b90ef9` preserved in branch/doc history; revert code hunks on `tinker-bdef` back to `bba6eac` Slice C parity). Do not run Option 2 or Option 3 in this session; recommend against an Option 4 Step-0 waiver when it is put to Attila (citing the `chat_05_tool_call` `<tool_call> → \n` Step-0 flip).
2. **Protect the rest of the session's GPU window from repeat gate stops:**
   - Prefer re-sequencing **`E → F` ahead of `D`** (if within your steering brief), because `E` is lossless and `F` is explicitly requested by Attila, whereas `D` (`Q3_NL` shadow) has a pre-existing `tf_top5_cos_p01 = 0.993727 < 0.9940` failure in `gpu_lever1c_shadow.json` and only `~+2.5–4.5 tok/s` post-Slice-C `128k` upside.
   - Require the **3-minute §4.2 math pre-check** before full kernel engineering on **Slice F** (`kv_cache_append` fake-quant `block-128` vs `block-32` `Q8_0` to clear the `+0.000050` Step-0 margin + K2 passkeys) and on **Slice D** (testing `p01 >= 0.9940` with VNNI `Q8_0` activation quant at `791` slots).
