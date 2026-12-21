# Phase 3 Step 6c Redesign — MoE Cache Admission, Seeding, Paced Promotion & Revised Envelope

**Date:** 2026-12-19
**Branch:** `phase3-king-engine` (frozen base: `ce794e4`, Step 6a + Step 6b; uncommitted Step 6c in working tree)
**Target Hardware:** KING — RTX 3070 (`sm_86`, 8 GB VRAM, 370 GB/s GDDR6), Ryzen 7 7800X3D (8C/16T AVX-512, 96 MiB L3, dual-channel DDR5), PCIe Gen 4 x16 (~24.5 GB/s pinned H2D)
**Scope:** Design-only root-cause post-mortem and replacement specification for Lever 3 (Step 6c). No code, builds, or `.c3k` containers modified in this commit.
**Author:** Carbon (an independent review model); implementation counter-evidence by Neon (the implementing coding model). See `docs/DEVELOPMENT.md`.

---

## Executive Summary

Step 6a (`4bedc69`, `54.29 → 63.92 tok/s` @ `128k`) and Step 6b (`ce794e4`, `63.92 → 69.48 tok/s` @ `128k`) hit their predicted kernel checkpoints. Step 6c (Lever 3 in `docs/phase3_step6_optimization_plan.md` §3), as implemented cleanly to spec in the uncommitted working tree, **regressed** `128k` decode from **`69.48 tok/s` (`14.39 ms/tok`, `62.93%` hit rate)** down to **`65.53 tok/s` (`15.26 ms/tok`, `50.29%` hit rate)**, with `32k` at **`70.32 tok/s` (`48.25%` hit rate)** and `4k` at **`80.11 tok/s` (`58.84%` hit rate)**.

Replaying a bit-exact replica of the uncommitted 6c `ExpertCache` + `CascadeEngine` logic against the exact dumped `255`-step decode routing traces (`/tmp/route_{4k,32k,128k}.bin`, `35,190` expert lookups each) and prefill frequency vectors (`/tmp/pf_{4k,32k,128k}.bin`) reproduces every counter from the measured 6c runs to the exact integer (`17,696` hits, `2,153` GPU misses, `15,341` CPU misses, `345` evictions, `173` background promotions at `128k`) and cleanly separates **two independent classes of error — both mine**:

1. **Five admission, seeding, and scheduling defects in my Step 6c specification** froze the VRAM cache around a haystack-polluted prefill seed (`98.03%` of misses rejected at `128k`), threw away `92.0%` (`1,981 / 2,153`) of already-paid synchronous `5.61 MB` PCIe transfers into the 2-slot bypass slab, starved layers `eslot = 8..22` behind a Layer-0-reset `3/tok` promotion cap, and launched background H2D DMAs *concurrently* with `cpu_pool_` AVX-512 misses against the same DDR5 memory controller.
2. **Three optimistic assumptions in my original prediction and physical envelope** made the original `128k` Step 6c band (`76.3–80.0 tok/s`, assuming `67–75%` causal hit rate and `75 µs/miss` at `73–75 GB/s` DDR5) **physically unreachable by any causal policy**:
   - Cascade-3's `e_score_correction_bias` router spreads activations across `88%–94%` of all `2,944` experts within 255 tokens; the **omniscient Static Top-K ceiling is `63.44%` at `128k` (`60.73%` at `32k`, `66.76%` at `4k`)** and the **causal online ceiling is `65.1%–66.5%` at `128k`** (the `+16` percentage-point gap to Belady's `80.4%–81.3%` is strictly non-causal lookahead at the *end* of 2–4 token bursts).
   - True L3-cold DDR5 bandwidth across the `15.39 GiB` (`4.03M` 4-KiB page) pinned expert pool is **`61.0–62.0 GB/s` (`91.5 µs` per CPU miss)**, not the partially L3/DTLB-warm `73–75 GB/s` (`75 µs`) measured on a `30`-expert (`160.6 MiB`) microbenchmark.
   - PCIe H2D DMAs share the 7800X3D IOD's `61.3 GB/s` DDR5 memory controller when overlapped with `cpu_pool_` (`+82 µs` DDR5 contention per concurrent slab) and cost `~18 µs` of GDDR6 write-steal even when the CPU is idle.

**Bottom line upfront (§4):** Under KING's measured `61.3 GB/s` cold DDR5 + `8.62 ms` `128k` non-MoE floor, **even the non-causal Offline Belady Future-Oracle (`81.32%` hit rate) peaks at `79.12 tok/s` (`12.64 ms/tok`)**, and Omniscient Static Top-K (`63.44%`, zero churn) reaches **`71.87 tok/s` (`13.91 ms/tok`)**. **No causal admission policy recovers the original `76.3–80.0 tok/s` `128k` band.** Replacing the broken SLRU + `1.5×+2` TinyLFU policy with **Continuous Exponential LRFU (`γ = 0.96`, zero lockout on sync PCIe misses, `+0.05` margin on background promotions), Tail-2048 Prefill Seeding, `M ≥ 3 → g = 1` Miss Partitioning, Global End-of-Token Top-12 Candidate Ranking with Deterministic Post-`wait()` CPU-Idle Drip, and Zero-VRAM `+11`-Slot Prefill-Scratch Aliasing** recovers **`64%–67%` `128k` hit rate** and reaches the true causal hardware envelope of **`71.0 – 74.0 tok/s` at `128k`** (`75.5 – 78.5 tok/s` at `32k`, `83.0 – 86.0 tok/s` at `4k`), while preserving **100%** of the race-free dual-stream fence infrastructure and AVX-512 worker optimizations already built in uncommitted 6c.

---

## 1. Root Cause Analysis — Policy Defects vs. Envelope & Prediction Errors

### 1.1 Measured Baseline Comparison (`ce794e4` Step 6b vs. Uncommitted Step 6c)

All measurements below were recorded on KING in a declared benchmark window (the host's other GPU workloads stopped, `255` greedy decode steps after full prompt prefill):

| Run / Configuration | Cache Slots | Hit Rate | `gpu_misses` (`/tok`) | `cpu_misses` (`/tok`) | Evictions (`/tok`) | `bg_promo` (`/tok`) | PCIe MB/tok | Decode `tok/s` (`ms/tok`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Step 6b `128k_cpu85`** (`ce794e4`, unseeded LRU, `admit=true`) | `602` | **`62.93%`** | `1,957` (`7.67`) | `11,087` (`43.48`) | `1,355` (`5.31`) | `0` | `43.43` | **`69.48`** (`14.393`) |
| Step 6b `128k_cpu75` (`ce794e4`, unseeded LRU, `admit=true`) | `602` | `53.28%` | `4,111` (`16.12`) | `12,331` (`48.36`) | `3,509` (`13.76`) | `0` | `90.82` | `65.59` (`15.246`) |
| **Uncommitted 6c `128k_optimal`** (seeded SLRU + `1.5×+2` TinyLFU) | `638` | **`50.29%`** | `2,153` (`8.44`) | `15,341` (`60.16`) | **`345` (`1.35`)** | **`173` (`0.68`)** | `51.64` | **`65.53`** (`15.260`) |
| **Uncommitted 6c `32k_optimal`** (seeded SLRU + `1.5×+2` TinyLFU) | `746` | **`48.25%`** | `2,280` (`8.94`) | `15,931` (`62.47`) | `379` (`1.49`) | `163` (`0.64`) | `54.23` | **`70.32`** (`14.220`) |
| **Uncommitted 6c `4k_optimal`** (seeded SLRU + `1.5×+2` TinyLFU) | `777` | **`58.84%`** | `1,326` (`5.20`) | `13,158` (`51.60`) | `225` (`0.88`) | `154` (`0.60`) | `32.98` | **`80.11`** (`12.483`) |
| Uncommitted 6c `4k_prob_seed` (`100%` Probation seed ablation) | `777` | `57.51%` | `1,390` (`5.45`) | `13,562` (`53.18`) | `314` (`1.23`) | `219` (`0.86`) | `35.84` | `79.61` (`12.561`) |
| Uncommitted 6c `4k_noseed` (`--no-seed-cache` ablation) | `777` | `50.56%` | `1,923` (`7.54`) | `15,474` (`60.68`) | `160` (`0.63`) | `321` (`1.26`) | `49.79` | `74.97` (`13.338`) |

*(Note on greedy trajectory divergence at `128k`: 1-ULP BF16 FMA reduction-order differences between CPU and GPU expert paths caused `6b_cpu85` and `6b_cpu75`/`6c_optimal` to flip a near-tied greedy token mid-generation. Replaying `ce794e4`'s exact unseeded LRU `cpu85` policy on `6c_optimal`'s exact `route_128k.bin` trace yields **`56.25%` hit rate (`67.30 tok/s`, `14.86 ms/tok`)** — still `+6.0` percentage points and `+1.8 tok/s` ahead of uncommitted 6c despite having `36` fewer cache slots.)*

---

### 1.2 Part A — What My Step 6c Admission, Seeding & Promotion Policy Got Wrong

#### Defect 1: Unnormalized `4× / 1×` Prefill Seeding Was Drowned by Haystack Noise at `32k` and `128k`
In `docs/phase3_step6_optimization_plan.md` §3.2 (`src/engine.cpp:730-738`), I specified accumulating prefill expert counts with weight `4×` on the final `2,048` prompt positions and `1×` on all earlier prompt positions — **without normalizing for prompt length**:
- At **`4k`** (`3,784` prompt tokens): the final `2,048` tokens contributed `2,048 × 4 = 8,192` weight units vs. `1,736 × 1 = 1,736` earlier units (**`82.5%` local tail weight**). Static decode hit rate of the prefill-seeded `777` slots (`PF_Static`) was **`55.68%`**.
- At **`32k`** (`32,126` prompt tokens): `30,078` earlier haystack tokens (`78.7%` of total weight) drowned the `8,192`-unit tail (`21.3%`), dropping `PF_Static` (`746` slots) to **`43.86%`**.
- At **`128k`** (`130,554` prompt tokens): `128,506` earlier haystack tokens contributed **`94.0%` of total score weight** vs. **`6.0%`** from the local `2,048`-token tail, collapsing `PF_Static` (`638` slots) to **`39.51%`**.

At `128k`, prefill seeding filled `638` VRAM slots with globally average haystack experts rather than the active local context at the end of the prompt.

#### Defect 2: `1.5× + 2` Hysteresis + `[2..8]` Seeded Counts Froze the Cache (`98.03%` Miss Rejection)
My Step 6c design assumed a classic Zipfian + 1-hit-wonder scan workload and imposed **both** segmented SLRU **and** `2 * freq[cand] >= 3 * freq[victim] + 4` (`freq[cand] >= 1.5 * freq[victim] + 2`) TinyLFU hysteresis on top of prefill-seeded initial frequencies `freq ∈ [2..8]` (`src/expert_cache.cpp:207, 293-297`).

Direct inspection of Cascade-3's exact decode routing traces (`/tmp/route_{4k,32k,128k}.bin`, `35,190` lookups across `2,944` total `(eslot, expert)` keys) proves that **Cascade-3 does not have a 1-hit scan problem — it has a short-horizon burst workload across nearly all `2,944` experts**:

| Trace Metric (`255` decode tokens = `35,190` lookups) | `4k` (`route_4k.bin`) | `32k` (`route_32k.bin`) | `128k` (`route_128k.bin`) |
|---|---:|---:|---:|
| Unique experts activated out of `2,944` total | `2,591` (**`88.0%`**) | `2,766` (**`94.0%`**) | `2,670` (**`90.7%`**) |
| Singleton ("1-hit wonder") experts (`count == 1`) | `188` (**`0.53%`** of lookups) | `249` (**`0.71%`** of lookups) | `223` (**`0.63%`** of lookups) |
| Inter-arrival reuse gap `Δt = 1` token (immediate back-to-back) | `27.3%` of reuses | `24.1%` of reuses | **`30.2%`** of reuses |
| Inter-arrival reuse gap `Δt ≤ 4` tokens | `52.0%` of reuses | `46.5%` of reuses | **`53.9%`** of reuses |
| Inter-arrival reuse gap `Δt ≤ 8` tokens | `66.1%` of reuses | `60.2%` of reuses | **`67.6%`** of reuses |
| Inter-arrival reuse gap `Δt ≤ 16` tokens | `78.5%` of reuses | `73.7%` of reuses | **`79.0%`** of reuses |

Because `e_score_correction_bias` actively load-balances expert usage globally while local token phrases trigger **intense 2-to-8-token bursts**, an online cache wins on Cascade-3 *only* if it admits burst experts on their **1st or 2nd miss** so it captures hits `2..6` of the burst. Under `2 * f_cand >= 3 * f_vic + 4` against a seeded Probation tail with `f_vic ≥ 2` (and `3..5` after early victims are replaced):
- Even against the minimum seeded victim (`f_vic = 2`), a newly active decode expert needed `2 * f_cand ≥ 10 → f_cand ≥ 5` (**5 separate misses** before admission).
- Against `f_vic = 4`, it needed `f_cand ≥ 8` (**8 misses**); against `f_vic = 8`, **`14` misses**.
- By the time an expert accumulated `5–8` misses, its `2–6`-token local burst had already ended. Consequently, at `128k`, `should_admit()` rejected **`17,149` of `17,494` misses (`98.03%`)** — allowing only **`1.35` evictions/tok** (`345` total over `255` tokens, barely half the `638`-slot cache!) and locking the cache near its `39.51%`-accurate prefill seed (`50.29%` achieved). Even with `--no-seed-cache` (`4k_noseed`), once initial empty slots filled with `freq = 1..2`, hysteresis immediately froze turnover (`160` evictions across `255` tokens = `0.63/tok`, `50.56%` hit rate).

#### Defect 3: `92.0%` of Already-Paid Synchronous PCIe Transfers Were Thrown Away
In `src/engine.cpp:977-1005`, when `n_total_miss >= 4` triggered `target_gpu = 1`, the engine streamed `5.61 MB` across PCIe (`229 µs` already paid on the critical path of that MoE layer) — and then gated cache insertion on the same `1.5× + 2` `should_admit(key)` check:
- At `128k`, `36.8%` of MoE layer calls (`2,153 / 5,865`) had `M ≥ 4` misses and paid for a synchronous `5.61 MB` H2D transfer.
- Only **`172` of those `2,153` transfers (`8.0%`)** were admitted into `ExpertCache` (`345` total evictions − `173` `bg_promotions` = `172` sync admissions).
- The remaining **`1,981` synchronous transfers (`92.0%`, `11.12 GB` of PCIe traffic)** were DMA'd into the 2-slot `d_exp_iq4_slab_` bypass buffer, multiplied once, and **immediately discarded** — the exact opposite of what Step 6b (`ce794e4`) did when `admit = true` cached every synchronous `gpu_miss` (`62.93%` hit rate).

#### Defect 4: Layer-0 Reset of `max_bg_promos_per_tok = 3` Starved Deeper MoE Layers
Resetting `bg_promos_this_token_ = 0` at the top of `decode_step_greedy` (`src/engine.cpp:1257`) and scanning greedily from `eslot = 0` (`L1`) upward with a tiny cap of `3` (`0.68 ms/tok` of PCIe capacity vs. `8.62 ms/tok` of CPU-idle non-MoE GPU time at `128k`) meant early layers (`eslot = 0..4`) monopolized background promotion slots whenever any candidate cleared hysteresis, starving deeper layers (`eslot = 8..22`) where burst locality is strongest.

#### Defect 5: Launching `bg_promo` Before `cpu_pool_.wait()` Collided PCIe DMA with CPU DDR5 Reads
In `src/engine.cpp:1072-1097` (Step 7b), `bg_promo` queued `5.61 MB` `cudaMemcpyAsync` H2D transfers onto `h2d_stream_` **immediately after `cpu_pool_.submit()` and before `cpu_pool_.wait()`** when `target_gpu == 0`. Because `h2d_stream_` was idle when `target_gpu == 0`, the 7800X3D PCIe Root Complex began DMA-reading `5.61 MB` from pinned DDR5 **at the exact same microsecond** that all 8 Zen 4 cores were streaming `1..3` uncached `5.61 MB` experts from the same dual-channel DDR5 controller, directly inflating `moe_cpu_wait_ms`.

---

### 1.3 Part B — What My Original Prediction & Physical Envelope Got Wrong

Neon's counter-evidence in its Step 6c analysis is right on both counts: even had the admission bug not occurred, my `docs/phase3_step6_optimization_plan.md` §3.4/§5 prediction (`67–75%` causal hit rate at `128k` yielding `76.3–80.0 tok/s`) overestimated **both** the causal hit-rate ceiling of Cascade-3 **and** KING's cold DDR5 memory bandwidth. I own all three prediction errors below.

#### Error 1: Overestimating Cascade-3's Causal Hit-Rate Ceiling (`67–75%` Predicted vs. `63.4%` Static / `~65.5%` Causal Ceiling at `128k`)
Evaluating exact offline and online cache policies on the dumped `255`-token routing traces establishes the true hit-rate hierarchy of Cascade-3 at KING's VRAM slot capacities:

| Cache Policy (exact replay on `route_{4k,32k,128k}.bin`) | `4k` (`777` slots = `26.4%`) | `32k` (`746` slots = `25.3%`) | `128k` (`638` slots = `21.7%`) |
|---|---:|---:|---:|
| Prefill-only Static Top-K (`PF_Static`, uncommitted 6c weights) | `55.68%` | `43.86%` | `39.51%` |
| Uncommitted Step 6c (SLRU + `1.5×+2` TinyLFU) | `58.84%` | `48.25%` | `50.29%` |
| **Omniscient Decode Static Top-K (`Dec_StaticTopK`, 0 churn, knows full decode distribution)** | **`66.76%`** | **`60.73%`** | **`63.44%`** |
| Unseeded Plain LRU (`ce794e4` `cpu85`, `g=1` admission only) | `61.48%` | `55.12%` | `56.25%` *(602 slots)* |
| **Best Causal Online Policies (Continuous LRFU `γ=0.96` / Unfiltered SLRU + Tail-2048 seed)** | **`67.1% – 68.5%`** | **`59.8% – 61.2%`** | **`65.1% – 66.5%`** |
| **Non-Causal Offline Belady MIN Oracle (knows exact future reuse step of every expert)** | **`81.5% – 83.7%`** | **`77.3% – 79.4%`** | **`80.4% – 81.3%`** |

Why is there a permanent `~15–17` percentage-point gap between *every* causal online policy (`~65.5%` at `128k`) and Offline Belady (`81.3%`)? Because `67.6%` of reuses occur in short `1–8` token bursts across `90.7%` of all experts:
- On the **final** token of a 3-token burst, **Belady sees the future** (`next_use = +45 tokens`) and immediately evicts that just-hit expert on the very next token to make room for an incoming burst.
- **No causal policy** can distinguish the *middle* of a 3-token burst from the *end* of a 3-token burst until several tokens pass without a hit. Beating Omniscient Static Top-K (`63.44% → 65.5%` at `128k`) is already the maximum extractable causal locality.

#### Error 2: Overestimating L3-Cold DDR5 Bandwidth (`73–75 GB/s` / `75 µs` Assumed vs. `61–62 GB/s` / `91.5 µs` True Cold DDR5)
My `75 µs/expert` (`74.8 GB/s`) assumption came from two measurements that masked L3-cold DDR5 latency:
1. `--test-cpu-iq4` (`src/main.cpp:1475-1492`) loops over only **`30` expert slabs (`160.6 MiB`)** — small enough that the 7800X3D's **`96 MiB` 3D V-Cache L3** and L2 DTLB (`160.6 MiB = 80` 2-MiB pages / `41k` 4-KiB pages) serve ~20–25% of cache lines at L3 speed, inflating effective throughput to `75–85 GB/s`. During real decode across all **`2,944` experts (`15.39 GiB` pinned pool = `4,033,792` 4-KiB pages)**, L3 hit rate on `5.61 MB` random expert slabs is `< 0.6%` and every uncached expert incurs cold 4-KiB DTLB page walks + DRAM row-buffer misses.
2. In `--profile` mode (`src/engine.cpp:1020-1114`), `t_cw0` (`moe_cpu_wait_ms`) does **not** start when `cpu_pool_.submit()` launches the 7 background Zen 4 threads at Step 5; it starts *after* `cudaEventSynchronize(ev_prof_b_)` for `moe_shared_ms`, GPU hit batch setup, and `ev_eslot_hits_done_`, hiding the first `~24–30 µs/layer` (`~0.55–0.68 ms/tok`) of CPU execution inside `moe_shared_ms` / host dispatch!

Across all 5 measured 6c runs (`51–62` CPU misses/tok over the full `15.39 GiB` slab), **true L3-cold 8-core AVX-512 throughput on KING's dual-channel DDR5 is `61.0 – 62.0 GB/s` (`91.5 µs` per `5.6125 MB` expert — `+22%` slower per miss than my `75 µs` assumption)**.

#### Error 3: Ignoring Shared DDR5 Root-Complex Contention & GDDR6 Write-Steal
On the Ryzen 7 7800X3D client platform, the IOD PCIe Gen 4 x16 Root Complex and the 8 Zen 4 CCD cores share **one dual-channel DDR5 memory controller (`~61.5 GB/s` cold ceiling)**:
- **Intra-MoE DDR5 contention:** When `h2d_stream_` reads `5.61 MB` from pinned DDR5 concurrently with `cpu_pool_` (`g = 1` sync GPU miss or intra-MoE `bg_promo`), PCIe DMA steals `~24.5 GB/s` of DDR5 read bandwidth from the CPU workers for `229 µs`, adding **`~82 µs` of effective DDR5 service time per concurrent intra-MoE slab** (`5.6125 MB / 61.3 GB/s × ~0.90`).
- **CPU-idle GDDR6 write-steal:** Even when a `5.61 MB` H2D promotion runs while the CPU is completely idle (during Mamba, Attention, or LM head GPU kernels), writing `5.6125 MB` into VRAM over RTX 3070's half-duplex GDDR6 bus steals **`~18 µs` of `370 GB/s` memory-controller time** (`5.6125 MB / 370 GB/s = 15.2 µs` + GDDR6 R/W turnaround).

Fitting this exact two-bus physical timing model (`t_non_moe` from `ce794e4` + per-layer `max(t_gpu_moe, t_ddr5_moe)` at **`61.3 GB/s` (`91.56 µs/miss`)** + `+82.0 µs` per intra-MoE concurrent DMA + `18 µs` GDDR6 write-steal on CPU-idle promotions) against all 5 measured uncommitted 6c runs reproduces every tier to within **`0.02 – 0.14 ms/tok` (`< 1.0%` error)**:

| Uncommitted 6c Run | Fixed Non-MoE (`ms/tok`) | Measured `ms/tok` (`tok/s`) | `61.3 GB/s` Physical Model `ms/tok` (`tok/s`) | Residual Error |
|---|---:|---:|---:|---:|
| `4k_optimal` (`h = 58.84%`) | `6.74` | `12.483` (`80.11`) | `12.39` (`80.71`) | `-0.09 ms` (`-0.7%`) |
| `4k_prob_seed` (`h = 57.51%`) | `6.74` | `12.561` (`79.61`) | `12.58` (`79.49`) | `+0.02 ms` (`+0.1%`) |
| `4k_noseed` (`h = 50.56%`) | `6.74` | `13.338` (`74.97`) | `13.48` (`74.18`) | `+0.14 ms` (`+1.0%`) |
| `32k_optimal` (`h = 48.25%`) | `7.18` | `14.220` (`70.32`) | `14.25` (`70.18`) | `+0.03 ms` (`+0.2%`) |
| `128k_optimal` (`h = 50.29%`) | `8.62` | `15.260` (`65.53`) | `15.32` (`65.27`) | `+0.06 ms` (`+0.4%`) |

This calibrated physical model is used unchanged for all redesigned policy evaluations and §3/§4 predictions below.

---

## 2. The Redesigned Admission, Seeding & Paced-Promotion Specification

### 2.1 Five Design Principles Derived from the Trace & Envelope Forensics

1. **Continuous Exponential LRFU (`float score_[2944]`, `γ = 0.96`/token) with Zero Hysteresis Lockout:**
   With only `2,944` total keys (`11.5 KiB` in L1 cache) and `≤ 790` VRAM slots (`3.1 KiB`), replacing **both** the 80/20 SLRU linked lists and `1.5× + 2` integer TinyLFU with a single continuous recency-frequency score `score_[k] = γ * score_[k] + 1.0f` (`γ = 0.96f` once per decode token, half-life `ln(2) / (1 - 0.96) = 17.0` tokens) captures `1–16` token local bursts immediately while protecting recurring anchor experts — with **zero doubly-linked list pointer surgery** and **zero scan-filter lockout**.
   - **Asymmetric admission margin (`should_admit(key, margin)`):**
     - **Already-paid synchronous PCIe miss (`g = 1` when `M ≥ 3`): `margin = 0.0f`** (`score_[key] >= score_[victim]`). Never throw away an already-paid `229 µs` PCIe transfer unless its score is strictly lower than *every* unpinned resident expert (`< 4%` of sync transfers vs. `92.0%` wasted in uncommitted 6c).
     - **Background promotion (`bg_promo`): `margin = 0.05f`** (`score_[key] >= score_[victim] + 0.05f`). Prevents zero-value tie churn while admitting *any* expert on its 2nd hit within `~30` tokens (`score ≥ 1.30..1.96` vs. decayed cold tail `0.25..0.85`), or even on its 1st hit against stale prefill-seeded tail entries (`score = 1.00 ≥ 0.25 + 0.05`).
2. **Tail-2048-Only Prefill Seeding + Per-Layer `[0.25f, 1.00f]` Score Normalization:**
   During `T > 1` prefill, **completely ignore (`w = 0`) all prompt tokens earlier than `total_prompt_tokens - 2048`**, eliminating `128k` haystack dilution (`94%` stale weight → `0%` stale weight). Within the final `2,048` prompt tokens, weight `[T - 512 .. T - 1]` by `4u` and `[T - 2048 .. T - 513]` by `1u`. At `seed_from_prefill_counts()`, normalize seeded initial LRFU scores **per MoE layer** into **`[0.25f, 1.00f]`**:
   $$\text{score}_{\text{seed}}[k] = 0.25 + 0.75 \cdot \frac{\text{pf}[k]}{\max_{e \in [0, 128)} \text{pf}[\text{eslot} \cdot 128 + e]}$$
   Because a single decode touch adds `+1.0f` (`score ≥ 1.00f`), active decode experts immediately outrank cold seeded tail slots (`0.25f + 0.05f = 0.30f`) on **token 1**, while genuinely hot tail-prompt experts touched again in decode jump to `≥ 1.70..2.00f` and stay resident.
3. **Recalibrated Deadline-Aware Miss Split (`M ≤ 2 → g = 0, c = M`; `M ≥ 3 → g = 1, c = M - 1`):**
   Under `91.5 µs/miss` cold DDR5 (`61.3 GB/s`) vs. `244 µs` PCIe + GPU GEMV (`229 µs` H2D + `15.3 µs` GEMV):
   - **`M = 1` (`g = 0, c = 1`):** `91.5 µs` CPU execution is **100% hidden** behind `101.5 µs` GPU (`shared 38 µs + 5 hits 63.5 µs`). Zero exposed MoE wait, zero PCIe traffic.
   - **`M = 2` (`g = 0, c = 2`):** `183.1 µs` CPU vs. `88.8 µs` GPU (`~94 µs` exposed CPU wait), strictly faster than paying `244 µs` PCIe + DDR5 contention (`173.6 µs` contended CPU + `244 µs` PCIe = `244 µs` exposed).
   - **`M ∈ {3, 4, 5, 6}` (`g = 1, c = M - 1`):** Pure CPU would take `3 × 91.56 = 274.7 µs > 244 µs` (`366 µs` at `M = 4`, `458 µs` at `M = 5`). Streaming the **1 highest-`score_`** miss over `h2d_stream_` directly into its admitted `ExpertCache` victim slot overlaps PCIe DMA with `M - 1` CPU misses (`max(244 µs, (M-1)×91.56 + 82 µs)`) **and** delivers an immediate in-token cache promotion at `M = 3` (`~20%` of layers) instead of waiting until `M ≥ 4`.
4. **Global End-of-Token Top-12 Promotion Queue + Deterministic Post-`wait()` CPU-Idle Drip:**
   - **Never** launch background promotions between `cpu_pool_.submit()` and `cpu_pool_.wait()`.
   - Record all CPU-served miss keys across all 23 MoE layers into a fixed stack/member array `int16_t tok_cpu_misses_[138]` (`n_tok_misses_`).
   - At the end of `eslot == 22` (`L51`), **after `cpu_pool_.wait()`**, deduplicate and rank all `tok_cpu_misses_` globally across all 23 layers by descending `score_[key]` (ending early-layer starvation!), select up to `B = opts_.max_bg_promos_per_tok` (**default `12`**), immediately burst **`4`** promotions (`3` if `eslot == 22` used `target_gpu == 1`) onto `h2d_stream_` during the **`1.31 ms` `LM Head + L0 Mamba` CPU-idle window** (`4 × 229 µs = 916 µs < 1,315 µs`), and place the remaining `≤ 8` keys into `drip_queue_[0..7]` ordered by ascending `eslot` so Token `t + 1` drips **at most `1` promotion (`229 µs`)** per `target_gpu == 0` MoE layer **right after `cpu_pool_.wait()`** during the **`256 – 647 µs` `combine + Mamba/(Attention) + router` CPU-idle window**.
   - **Why this schedule is superior to `cudaEventQuery` polling:** Every single drip fits strictly inside its deterministic CPU-idle window (`229 µs < 256 µs` across every inter-MoE gap at `4k`, `32k`, and `128k`; `916 µs < 1,315 µs` across the LM-head gap) with **zero wall-clock polling** — guaranteeing **100% deterministic bit-identical cache state and `gen_ids` across repeated runs** and **zero DDR5 contention with `cpu_pool_`**.
5. **Zero-VRAM-Increase `+11` Slot Reclamation via Prefill-Only FP32 Scratch Aliasing (`58.0 MiB` @ `--chunk 512`):**
   In `src/engine.cpp:142-154`, `d_exp_w_f32_` (`42.00 MiB`), `d_exp_in_f32_` (`8.00 MiB` @ `chunk=512`), and `d_exp_out_f32_` (`8.00 MiB` @ `chunk=512`) consume **`58.00 MiB` (`10.84` expert slots)** of dedicated VRAM workspace that is **never touched during `T == 1` decode** (`launch_iq4_linear_bf16`, `launch_q8_lm_head_f32`, and `forward_moe_decode_streaming` all bypass FP32 dequant buffers when `T == 1`).
   - Allocating `ExpertCache::d_pool_` first (using all VRAM above `reserve_b = 320 MiB`) and aliasing `d_exp_w_f32_`, `d_exp_in_f32_`, and `d_exp_out_f32_` onto the tail `n_scratch_slots_ = ceil(f32_scratch_bytes / slot_b)` slots (`11` slots = `58.88 MiB ≥ 58.00 MiB` at `chunk=512`; `14` slots = `74.94 MiB ≥ 74.00 MiB` at `chunk=1024`) expands decode cache capacity by **`+11` slots at `0 B` peak VRAM increase** (`638 → 649` @ `128k`, `746 → 757` @ `32k`, `777 → 788` @ `4k`, keeping `free_vram_mib ≈ 311 MiB` and total VRAM `~7,543 MiB < 7,680 MiB`).

---

### 2.2 Exact `ExpertCache` Specification (`src/expert_cache.h`, `src/expert_cache.cpp`)

#### Constants & State
```cpp
static constexpr float kLrfuGamma         = 0.96f; // Per-token decay (half-life ~17.0 decode tokens)
static constexpr float kAdmitMarginSync   = 0.00f; // Paid sync PCIe miss (g=1): admit whenever score >= victim
static constexpr float kAdmitMarginBg     = 0.05f; // Async bg_promo: admit whenever score >= victim + 0.05f
static constexpr float kSeedScoreMin      = 0.25f; // Coldest seeded slot score (1 decode touch = 1.00f beats it)
static constexpr float kSeedScoreSpan     = 0.75f; // Hottest per-layer seeded slot score = 0.25f + 0.75f = 1.00f
```

Replace `prot_cap_`, `prev_`, `next_`, `seg_`, `prob_head_/tail_/size_`, `prot_head_/tail_/size_`, `freq_`, and `freq_ops_` with:
```cpp
std::vector<float> score_; // [num_total_keys_], continuous LRFU score (11.5 KiB for 2,944 keys)
```
Keep `key_to_slot_`, `slot_to_key_`, `pinned_`, `pinned_list_`, `slot_last_read_eslot_`, `slot_inflight_ev_`, `slot_inflight_seq_`, `prefill_counts_`, and `stats_`.

#### Exact Method Semantics
1. **`void begin_decode_token()`** *(called once at the top of `CascadeEngine::decode_step_greedy`)*:
   ```cpp
   void ExpertCache::begin_decode_token() {
       float* __restrict__ s = score_.data();
       const int n = num_total_keys_;
       for (int i = 0; i < n; ++i) {
           s[i] *= kLrfuGamma;
       }
   }
   ```
   *(Auto-vectorizes under `-O3 -march=znver4` to `184` `vmulps` instructions over L1-resident `11.5 KiB` — `< 0.25 µs/tok`.)*

2. **`int lookup_hit(int key)`**:
   - `++stats_.lookups;`
   - If `key >= 0 && key < num_total_keys_`: `score_[key] += 1.0f;`
   - If `!enabled() || key < 0 || key >= num_total_keys_`, return `-1`.
   - `const int slot = key_to_slot_[key];` If `slot < 0`, return `-1`.
   - `++stats_.hits;`
   - If `!pinned_[slot]`: `pinned_[slot] = 1; pinned_list_.push_back(slot);`
   - Return `slot`.

3. **`int find_victim(float* out_victim_score = nullptr) const`**:
   - Scan `slot = 0 .. num_slots_ - 1`:
     - Skip if `pinned_[slot] != 0`.
     - `const int k = slot_to_key_[slot];`
     - If `k < 0` (empty slot): if `out_victim_score` set `*out_victim_score = -1.0f;`, and **return `slot` immediately**.
     - Track minimum `score_[k]` across unpinned occupied slots (strict `<` keeps the lowest slot index on exact float ties for 100% determinism).
   - Write `best_score` to `*out_victim_score` (if non-null) and return `best_slot` (`-1` if all slots pinned).
   *(Scanning `649–788` `int32_t` + `float` entries takes `< 0.25 µs` and fires only `1–15` times per token, not on hits.)*

4. **`bool should_admit(int key, float margin) const`**:
   - Return `false` if `!enabled() || key < 0 || key >= num_total_keys_ || key_to_slot_[key] >= 0`.
   - `float vscore = 0.0f; const int vslot = find_victim(&vscore);`
   - If `vslot < 0`, return `false`.
   - If `vscore < 0.0f` (empty slot), return `true`.
   - Return `score_[key] >= (vscore + margin)`.

5. **`int allocate_victim_slot(int key)`**:
   - Call `find_victim()`. Throw if `< 0`.
   - If `old_key = slot_to_key_[victim]; old_key >= 0`: `key_to_slot_[old_key] = -1; ++stats_.evictions;` else `++cached_count_;`.
   - `slot_to_key_[victim] = key; key_to_slot_[key] = victim;`
   - If `!pinned_[victim]`: `pinned_[victim] = 1; pinned_list_.push_back(victim);`
   - Return `victim`.

6. **`void evict_tail_slots(int n_tail)`** *(for `T > 1` FP32 scratch tail aliasing)*:
   - Clamp `first = std::max(0, num_slots_ - n_tail)`.
   - For `s = first .. num_slots_ - 1`:
     - `const int old_k = slot_to_key_[s];`
     - If `old_k >= 0`: `key_to_slot_[old_k] = -1; slot_to_key_[s] = -1; --cached_count_;`
     - `slot_last_read_eslot_[s] = -1; slot_inflight_ev_[s] = -1; slot_inflight_seq_[s] = 0ULL;`

7. **`int seed_from_prefill_counts(const std::vector<const uint8_t*>& h_key_ptrs, int experts_per_layer, cudaStream_t stream)`**:
   - Compute per-MoE-layer max prefill count `layer_max[eslot] = max_{e in 0..E-1} prefill_counts_[eslot * E + e]` (`E = experts_per_layer = 128`).
   - Compute normalized score `norm_pf[key] = (layer_max[eslot] > 0 && prefill_counts_[key] > 0) ? (static_cast<float>(prefill_counts_[key]) / static_cast<float>(layer_max[eslot])) : 0.0f` for all `2,944` keys.
   - `std::stable_sort` keys `0 .. num_total_keys_ - 1` descending by `norm_pf[key]` (tie-breaking by descending raw `prefill_counts_[key]`, then ascending `key`). *(Sorting by per-layer normalized `norm_pf` prevents early high-skew layers from starving layers with flatter router distributions during seeding.)*
   - Call `clear()`, then for `i = 0 .. n_seed - 1` (`n_seed <= num_slots_` with `prefill_counts_[key] > 0`):
     - `slot_to_key_[i] = key; key_to_slot_[key] = i; ++cached_count_;`
     - `score_[key] = kSeedScoreMin + kSeedScoreSpan * norm_pf[key];` (`∈ [0.25f, 1.00f]`; unseeded keys remain `0.0f`).
     - `cudaMemcpyAsync(slot_ptr(i), h_key_ptrs[key], slot_bytes_, cudaMemcpyHostToDevice, stream);`
   - `cudaStreamSynchronize(stream); reset_fence_metadata(); reset_stats(); return n_seed;`

---

### 2.3 Exact `CascadeEngine` Specification (`src/engine.h`, `src/engine.cpp`)

#### 1. Tail-2048 Prefill Counting (`src/engine.cpp:730-738` in `forward_moe_layer`)
```cpp
// Tail-2048 prefill frequency tracking:
//   - Ignore haystack positions < T_total - 2048 (0x weight -> prevents 128k/32k haystack dilution!).
//   - Weight [T_total - 2048 .. T_total - 513] by 1u, and final 512 tokens [T_total - 512 .. T_total - 1] by 4u.
if (opts_.track_prefill_counts && T > 1 && expert_cache_.enabled()) {
    const int tot = (total_prompt_tokens > 0) ? total_prompt_tokens : (chunk_offset + T);
    const int tail_start = std::max(0, tot - 2048);
    const int hot_start  = std::max(0, tot - 512);
    if (chunk_offset + T > tail_start) {
        const int t0 = std::max(0, tail_start - chunk_offset);
        for (int t = t0; t < T; ++t) {
            const uint32_t w = ((chunk_offset + t) >= hot_start) ? 4u : 1u;
            for (int k = 0; k < K; ++k) {
                expert_cache_.record_prefill_use(eslot * E + h_idx[t * K + k], w);
            }
        }
    }
}
```

#### 2. Prefill-Only FP32 Scratch Tail Aliasing (`src/engine.cpp:138-205`, `1408-1416`, `480-485`)
- In `CascadeEngine::init`:
  - Compute `max_w_f32` and `max_io_cols` as in lines `142-151`, and `const size_t f32_scratch_bytes = (max_w_f32 + 2ULL * static_cast<size_t>(max_chunk_tokens_) * max_io_cols) * sizeof(float);` (`58.00 MiB` at default `max_chunk_tokens_ = 512`; `74.00 MiB` at `1024`).
  - Defer `d_exp_w_f32_`, `d_exp_in_f32_`, `d_exp_out_f32_` allocation until after `ExpertCache` sizing:
    - `const int n_scratch_slots = static_cast<int>((f32_scratch_bytes + slot_b - 1ULL) / slot_b);` (`11` slots at `chunk = 512`).
    - When `weights_->experts_are_iq4() && has_all_layers`, size `num_slots` from `free_b - 320 MiB` **before** allocating those three FP32 buffers!
    - If `num_slots >= 12 + n_scratch_slots`: allocate `expert_cache_.allocate(..., num_slots, slot_b)` and alias:
      ```cpp
      f32_scratch_aliased_ = true;
      n_scratch_slots_ = n_scratch_slots;
      float* alias_base = reinterpret_cast<float*>(expert_cache_.slot_ptr(num_slots - n_scratch_slots));
      d_exp_w_f32_   = alias_base;
      d_exp_in_f32_  = d_exp_w_f32_  + max_w_f32;
      d_exp_out_f32_ = d_exp_in_f32_ + static_cast<size_t>(max_chunk_tokens_) * max_io_cols;
      ```
      (`slot_b = 5,612,544 B` is a multiple of `256 B` (`21,924 × 256`), so `alias_base` is 256-byte aligned for cuBLAS!)
    - Otherwise (`--moe-cache-mib 0`, tiny explicit `--moe-cache-mib`, or partial-layer unit tests): `f32_scratch_aliased_ = false; alloc(&d_exp_w_f32_, ...); alloc(&d_exp_in_f32_, ...); alloc(&d_exp_out_f32_, ...);`.
  - In `CascadeEngine::release()`: only call `free_ptr(d_exp_w_f32_)`, `free_ptr(d_exp_in_f32_)`, `free_ptr(d_exp_out_f32_)` when `!f32_scratch_aliased_` (otherwise null them out before `expert_cache_.release()`).
  - At the top of `CascadeEngine::forward_tokens` (`T > 1` path, lines `1408-1414`): after `cudaStreamSynchronize(compute_stream_)` and `cudaStreamSynchronize(h2d_stream_)`, if `f32_scratch_aliased_ && expert_cache_.enabled()`, call `expert_cache_.evict_tail_slots(n_scratch_slots_);` so `peek_slot()` during `T > 1` prefill never reads the tail `11` slots while cuBLAS FP32 prefill uses them. Then `seed_cache_from_prefill()` at the end of prefill populates all `num_slots_` for `T == 1` decode.

#### 3. Miss Split, Zero-Lockout Sync Admission & Deterministic CPU-Idle Promotion Queue (`src/engine.h`, `src/engine.cpp`)
- **`EngineOptions` update (`src/engine.h:39`):**
  - Change default `int max_bg_promos_per_tok = 12;` (`--max-bg-promos N` CLI flag overrides as before; `0` disables background promotions cleanly for ablation).
- **Fixed zero-allocation engine members (`src/engine.h`):**
  ```cpp
  int16_t tok_cpu_misses_[138] = {}; // CPU-served miss keys collected across eslot=0..22 in current token
  int n_tok_cpu_misses_ = 0;
  int16_t drip_queue_[32] = {};      // End-of-token globally ranked bg_promo keys for next token's CPU-idle gaps
  int drip_head_ = 0;
  int drip_count_ = 0;
  ```
  *(Reset `n_tok_cpu_misses_ = 0; drip_head_ = 0; drip_count_ = 0;` in `reset_state()` and `seed_cache_from_prefill()`.)*
- **At top of `decode_step_greedy` (`src/engine.cpp:1257`):**
  - Call `expert_cache_.begin_decode_token();` and `n_tok_cpu_misses_ = 0;`.
- **Inside `forward_moe_decode_streaming` (`src/engine.cpp:932-1125`):**
  1. **Sort misses descending by `expert_cache_.key_score(key)`** (stable insertion sort on `float` score).
  2. **Recalibrated dynamic miss split (`line 950`):**
     ```cpp
     if (opts_.dynamic_miss_partition) {
         // Cold DDR5 = 91.5 us/miss vs 244 us PCIe+GEMV: M in {1,2} -> g=0,c=M; M in {3,4,5,6} -> g=1,c=M-1
         target_cpu = (n_total_miss <= 2) ? n_total_miss : (n_total_miss - 1);
     }
     ```
  3. **Record CPU misses & enforce zero-lockout `kAdmitMarginSync = 0.0f` on paid `g = 1` PCIe misses (`lines 964-1007`):**
     - On the CPU branch (`m >= target_gpu`): append `if (n_tok_cpu_misses_ < 138) tok_cpu_misses_[n_tok_cpu_misses_++] = static_cast<int16_t>(key);`.
     - On the GPU branch (`m < target_gpu`):
       `const bool admit = (opts_.cpu_miss_share > 0.0f) ? (expert_cache_.enabled() && expert_cache_.should_admit(key, ExpertCache::kAdmitMarginSync)) : (expert_cache_.enabled() && expert_cache_.should_admit(key, ExpertCache::kAdmitMarginSync));`
       *(Unified `should_admit(key, 0.0f)`: caches every paid synchronous PCIe transfer whose score `>=` the coldest unpinned slot, falling back to the 2-slot `d_exp_iq4_slab_` bypass ping-pong only when strictly colder than the entire cache or when `--moe-cache-mib 0`.)*
  4. **Helper `issue_async_bg_promo(int key)`** *(uses the exact `compute-sanitizer`-verified two-fence protocol from lines `1078-1095`)*:
     ```cpp
     auto issue_async_bg_promo = [&](int promo_key) -> bool {
         if (!expert_cache_.should_admit(promo_key, ExpertCache::kAdmitMarginBg)) return false;
         const int p_eslot = promo_key / E;
         const int p_e     = promo_key % E;
         const int p_lidx  = moe_eslot_to_lidx_[p_eslot]; // or weights_->all_h_expert_iq4[promo_key]
         const int vslot   = expert_cache_.allocate_victim_slot(promo_key);
         const int8_t prev_eslot = expert_cache_.slot_last_read_eslot(vslot);
         if (prev_eslot >= 0) {
             CUDA_CHECK(cudaStreamWaitEvent(h2d_stream_, ev_eslot_hits_done_[prev_eslot], 0));
         }
         CUDA_CHECK(cudaMemcpyAsync(expert_cache_.slot_ptr(vslot), weights_->all_h_expert_iq4[promo_key],
                                    stride, cudaMemcpyHostToDevice, h2d_stream_));
         const uint64_t seq = ++bg_promo_seq_;
         const int ev_id = static_cast<int>(seq & (kBgPromoEventRing - 1));
         CUDA_CHECK(cudaEventRecord(ev_bg_promo_done_[ev_id], h2d_stream_));
         bg_ev_seq_[ev_id] = seq;
         expert_cache_.set_slot_inflight_ev(vslot, static_cast<int8_t>(ev_id));
         expert_cache_.set_slot_inflight_seq(vslot, seq);
         expert_cache_.set_slot_last_read_eslot(vslot, -1);
         ++expert_cache_.stats().bg_promotions;
         expert_cache_.stats().pcie_expert_bytes += stride;
         return true;
     };
     ```
     *(Note: `weights_->all_h_expert_iq4[promo_key]` is already populated for all `2,944` keys and used by `seed_cache_from_prefill()`, so cross-layer promotion from `drip_queue_` requires zero extra lookup tables!)*
  5. **Post-`cpu_pool_.wait()` CPU-Idle Drip & End-of-Token Global Top-`B` Burst (AFTER Step 8 `cpu_pool_.wait()`, BEFORE `unpin_all_active()` and Step 9 `moe_combine_6_bf16`):**
     - **Remove** the pre-`wait()` Step 7b block (`lines 1072-1097`).
     - Immediately **after** Step 8 (`cpu_pool_.wait()` and the `5.3 KB × n_cpu` result uploads on `compute_stream_`):
       - **Case `eslot < 22` (Inter-MoE CPU-idle gap `256 – 647 µs`):**
         If `target_gpu == 0 && opts_.cpu_miss_share > 0.0f && expert_cache_.enabled()`:
         pop keys from `drip_queue_[drip_head_++]` until `drip_head_ == drip_count_` or **1** call to `issue_async_bg_promo(key)` returns `true`.
       - **Case `eslot == 22` (End-of-token `1,315 µs` `LM Head + L0 Mamba` CPU-idle gap):**
         1. Drain any remaining valid keys in `drip_queue_`? No — rebuild fresh from `tok_cpu_misses_[0 .. n_tok_cpu_misses_ - 1]` (which reflects the latest scores at the end of the token):
         2. Filter `tok_cpu_misses_` to uncached keys (`expert_cache_.peek_slot(k) < 0`; keys are already unique within a token since each `eslot` selects 6 distinct experts!), and sort descending by `expert_cache_.key_score(k)` (tie-breaking by ascending `k`).
         3. Take top `B = std::min(n_cand, std::min(32, std::max(0, opts_.max_bg_promos_per_tok)))` keys.
         4. Partition/sort those `B` chosen keys so any key belonging to `eslot == 0` comes first (so it finishes during `LM Head` before Token `t + 1` reaches `eslot == 0`), followed by highest-score keys for the immediate LM-head burst (`n_burst = (target_gpu == 0) ? 4 : 3`), and sort the remaining `B - issued` keys by **ascending `eslot`** into `drip_queue_[0 .. drip_count_ - 1]` (`drip_head_ = 0`) so Token `t + 1` drips each layer's promotion *ahead* of that layer's execution.
     - Then call `expert_cache_.unpin_all_active();` (keeping current-layer hits + any newly promoted burst slots pinned against colliding with each other during the burst, then unpinning cleanly before `moe_combine_6_bf16`).

---

### 2.4 Explicit Uncommitted 6c Working-Tree Disposition (`KEEP` vs. `REVERT` vs. `REPLACE`)

Base reference is commit `ce794e4`. The table below covers **every** modified file in `git diff ce794e4`:

| File & Component in Uncommitted Working Tree | Action | Exact Engineering Disposition |
|---|---|---|
| **`src/cpu_iq4_worker.h` & `src/cpu_iq4_worker.cpp`** (entire diff: `alignas(64)` atomics, `_mm256_cvtph_ps` 8-scale F16C vectorization, `400,000` `_mm_pause()` spin preventing `128k` `futex` sleeps, `chunk_up = 16/32`, `chunk_dn = 32`) | **KEEP 100%** | Verified clean, deterministic, exact BF16 `relu2` parity, and eliminates OS futex wake latency across `128k` Attention gaps. Touch nothing in `cpu_iq4_worker.*`. |
| **`src/engine.h` & `src/engine.cpp` — Dual Copy Streams & Priority Split** (`d2h_stream_` `prio_hi` + `h2d_stream_` `prio_lo`, decoupling `8 µs` router/norm D2H + `24 B` `sorted_w` H2D from `5.61 MB` slab H2Ds) | **KEEP 100%** | Eliminates head-of-line blocking of router D2H behind background slab H2Ds. |
| **`src/engine.h` & `src/engine.cpp` — Two-Fence Async Promotion Safety Protocol** (`ev_eslot_hits_done_[23]`, `ev_bg_promo_done_[16]`, `bg_ev_seq_[16]`, `bg_promo_seq_`, `slot_last_read_eslot_`, `slot_inflight_ev_`, `slot_inflight_seq_`, Write-before-Read wait at `engine.cpp:913-923`, Read-before-Overwrite wait at `980-983` / `1082-1085`) | **KEEP 100%** | Passed `compute-sanitizer --tool synccheck` (`4k_synccheck.json`) with **0 hazard errors**. Reuse identically inside `issue_async_bg_promo()`. |
| **`src/engine.cpp` — VRAM Auto-Fit Reserve (`320 MiB`) & 2-Slot `d_exp_iq4_slab_` Ping-Pong Bypass** (`reserve_b = 320 MiB` at `line 185`; `ev_bypass_done_[2]` / `bypass_used_[2]` eliminating `32 MiB` `d_exp_iq4_uncached_`; prefill `uncached_pos` ping-pong fix at `lines 742-787`) | **KEEP + EXTEND** | Keep `320 MiB` reserve, 2-slot `d_exp_iq4_slab_` bypass, and prefill `uncached_pos` fix. **Extend** `init()`/`forward_tokens()`/`release()` with tail-slot aliasing of `d_exp_w_f32_`, `d_exp_in_f32_`, `d_exp_out_f32_` (`+11` slots at `chunk=512`, `0 B` extra peak VRAM; §2.3.2). |
| **`src/expert_cache.h` & `src/expert_cache.cpp` — `peek_slot()`, `bg_promotions` counter, `pinned_`/`unpin_all_active()`, per-slot fence metadata** | **KEEP** | Keep all read-only prefill lookup, pinning, counter, and fence-metadata fields/methods; add `evict_tail_slots(int n_tail)` and `begin_decode_token()`. |
| **`src/expert_cache.h` & `src/expert_cache.cpp` — 80/20 SLRU Two-List Machinery & Integer `1.5×+2` Hysteresis TinyLFU** (`prot_cap_`, `prev_`, `next_`, `seg_`, `prob_*`, `prot_*`, `unlink_slot`, `push_prob_front`, `push_prot_front`, `freq_`, `freq_ops_`, `maybe_decay_freq`, `2*freq >= 3*vic + 4`, `[2..8]` `scaled_freq` seeding) | **DELETE & REPLACE** | Root cause of the `98.03%` miss rejection and `92.0%` wasted sync PCIe transfers. **Replace** with Continuous Exponential LRFU `std::vector<float> score_` (`kLrfuGamma = 0.96f`/tok, `+1.0f`/lookup, min-score unpinned `find_victim`, `should_admit(key, margin)` with `0.0f` sync / `0.05f` bg, per-layer `[0.25f, 1.00f]` normalized seeding; §2.2). |
| **`src/engine.cpp:730-738` — Full-Prompt `4× / 1×` Prefill Frequency Accumulation** (`w = 1u` on tokens `< total_prompt_tokens - 2048`) | **REPLACE** | Root cause of `128k` (`94%` noise) and `32k` (`79%` noise) prefill haystack dilution. **Replace** with Tail-2048-only accumulation (`w = 4u` on final `512`, `w = 1u` on `[T-2048 .. T-513]`, **`0u` / skip** on `< T-2048`; §2.3.1). |
| **`src/engine.cpp:950` — `n_total_miss <= 3` Miss Split Threshold** | **REPLACE** | Tuned for `75 µs/miss`; under measured `91.5 µs/miss` cold DDR5, `3 × 91.5 = 274.5 µs > 244 µs` PCIe+GEMV. **Replace** with `(n_total_miss <= 2) ? n_total_miss : (n_total_miss - 1)` (`M ≤ 2 → g=0`, `M ≥ 3 → g=1`; §2.3.3). |
| **`src/engine.cpp:1072-1097` & `1257` — Pre-`wait()` Step 7b `bg_promo` & Layer-0-Reset `max_bg_promos_per_tok = 3`** | **DELETE & REPLACE** | Root cause of DDR5 DMA contention with `cpu_pool_` and early-layer promotion starvation. **Delete** Step 7b pre-`wait()` block and `bg_promos_this_token_` counter; **replace** with `tok_cpu_misses_[138]` + post-`cpu_pool_.wait()` 1-slot CPU-idle drip (`eslot < 22`, `target_gpu == 0`) + end-of-token (`eslot == 22`) global top-`12` ranking and `4`-slot (`3` if `g>0`) LM-head CPU-idle burst (§2.3.3). |
| **`src/main.cpp` — Step 6c CLI Flags & JSON Telemetry** (`--seed-cache|--no-seed-cache`, `--no-dynamic-split`, `--max-bg-promos`, `seeded_slots`, `seed_s`, `bg_promotions`, `gen_ids`) | **KEEP** | Keep all new CLI flags and JSON outputs (`EngineOptions::max_bg_promos_per_tok` default updates from `3 → 12` automatically). |

---

## 3. Revised Predicted Bands (`4k / 32k / 128k`) & Re-Implementation Checkpoint Criteria

### 3.1 Trace-Replayed Policy Comparison Under the Measured `61.3 GB/s` Cold DDR5 Envelope

Replaying the exact `route_{4k,32k,128k}.bin` traces through the calibrated `61.3 GB/s` cold DDR5 + DDR5-contention + `18 µs` GDDR6-write-steal model (replacing the `128k`/`32k` haystack-polluted `pf_*.bin` seed impact separately in §3.2) quantifies each policy head-to-head on identical token sequences:

| Policy (exact simulation on `route_{4k,32k,128k}.bin`, `61.3 GB/s` DDR5) | `4k` Hit% / `tok/s` (`ms`) | `32k` Hit% / `tok/s` (`ms`) | `128k` Hit% / `tok/s` (`ms`) |
|---|---:|---:|---:|
| Uncommitted Step 6c (measured: `58.84% / 48.25% / 50.29%`) | `58.84%` / `80.11` (`12.48`) | `48.25%` / `70.32` (`14.22`) | `50.29%` / `65.53` (`15.26`) |
| Step 6b (`ce794e4` `cpu85`, unseeded LRU, `602` slots @ `128k`, same trace) | `61.48%` / `80.6` (`12.41`) | `55.12%` / `74.4` (`13.44`) | `56.25%` / `67.3` (`14.86`) *(measured `69.48` @ `62.93%`)* |
| **Redesigned 6c (LRFU `γ=0.96` + `M≥3→g=1` + Top-12 CPU-idle drip + `+11` slots)** | **`67.4%` / `84.8` (`11.79`)** | **`60.6%` / `77.4` (`12.92`)** | **`65.8%` / `72.3` (`13.83`)** |
| Omniscient Decode Static Top-K (`0` PCIe churn, non-causal static oracle) | `66.76%` / `85.5` (`11.70`) | `60.73%` / `78.4` (`12.75`) | `63.44%` / `71.9` (`13.91`) |
| **Offline Belady MIN Future-Oracle (`0` causal realizability — physical upper bound)** | **`83.71%` / `94.2` (`10.62`)** | **`79.40%` / `87.4` (`11.44`)** | **`81.32%` / `79.1` (`12.64`)** |

*(Note: on the `128k` trace, Redesigned 6c **exceeds** Omniscient Static Top-K in both hit rate (`65.8%` vs. `63.44%`) and wall-clock throughput (`72.3` vs. `71.9 tok/s`) because CPU-idle paced promotions capture local multi-token phrase bursts without contending with `cpu_pool_` DDR5 reads. With Tail-2048 prefill seeding replacing the `39.51%` haystack seed on steps `0..40`, initial transient misses drop further at both `32k` and `128k`.)*

### 3.2 Revised Predicted Performance Bands Per Tier (`4k / 32k / 128k`)

Grounded in `ce794e4` measured non-MoE floors (`6.74 ms` @ `4k`, `7.18 ms` @ `32k`, `8.62 ms` @ `128k`), `61.0–62.0 GB/s` cold DDR5, and `+11` aliased cache slots (`788 / 757 / 649` slots at `--chunk 512`):

| Context Tier | Phase 1 Stock `llama.cpp` (`tok/s`) | Step 5 Baseline (`tok/s`) | Step 6b `ce794e4` (`tok/s`) | Uncommitted 6c (`tok/s` / Hit%) | **Redesigned 6c Predicted Hit Rate** | **Redesigned 6c Predicted `tok/s` (`ms/tok`)** | Speedup vs. Stock `llama.cpp` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`4k` (`788` slots)** | `68.58` | `74.76` | *(not re-run in 6b)* | `80.11` (`58.84%`) | **`66.0% – 69.0%`** | **`83.0 – 86.0 tok/s`** (`11.63 – 12.05 ms`) | **`1.21× – 1.25×`** |
| **`32k` (`757` slots)** | `62.19` | `66.15` | *(not re-run in 6b)* | `70.32` (`48.25%`) | **`59.0% – 62.5%`** | **`75.5 – 78.5 tok/s`** (`12.74 – 13.25 ms`) | **`1.21× – 1.26×`** |
| **`128k` (`649` slots)** | **`59.22`** *(tuned `63.18`)* | `54.29` | **`69.48`** (`62.93%`) | `65.53` (`50.29%`) | **`63.5% – 67.0%`** | **`71.0 – 74.0 tok/s`** (`13.51 – 14.08 ms`) | **`1.20× – 1.25×`** |

**`128k` Per-Stage Budget Closure (`13.51 – 14.08 ms/tok` graphed):**
- **Mamba-2 (23 layers, BF16 per Rule 3):** `5.00 ms` (`370 GB/s` GDDR6 wall)
- **Attention (6 layers, `69`-split FlashDecoding + fused `IQ4_NL` QKV):** `2.34 ms`
- **MoE Routers + Combine + Embed + CUDA Graph Launch:** `0.49 ms`
- **LM Head (`Q8_0`, `[131072, 2688]`):** `1.04 ms` (`98%` of GDDR6 wall)
- **MoE Shared + Batched Hits + Overlapped `g=1` Sync PCIe / `61.3 GB/s` AVX-512 CPU Misses + CPU-Idle Paced Drip (`h ≈ 65%`, `~48` total misses/tok = `~4.5` sync `g=1` + `~43.5` CPU + `~8–11` CPU-idle `bg_promo`):** `4.64 – 5.21 ms`
- **Total Graphed `128k` Decode:** **`13.51 – 14.08 ms/tok` (`71.0 – 74.0 tok/s`)**

### 3.3 Mandatory Re-Implementation Checkpoint Criteria (Before Gate 3 Protocol Proceeds)

All benchmark runs must execute in a declared window (the host's other GPU workloads stopped, logged via `nvidia-smi`). The redesigned Step 6c implementation **must pass all 6 criteria below** before committing Step 6c and starting the Gate 3 run-sheet (`docs/phase3_step6_optimization_plan.md` §6):

1. **CUDA Stream/Fence Race Verification (`0` errors):**
   `compute-sanitizer --tool synccheck ./build/cascade_engine --bench models/cascade3-iq4nl-core.c3k bench/prompts/4k.bin --ctx 4096 --gen 32` reports **`0` errors** across both post-`wait()` inter-MoE drips and end-of-token 4-slot LM-head bursts (and exercises `T > 1` aliased FP32 scratch → seeding → `T == 1` decode).
2. **Bit-Identical Dual-Run Determinism:**
   Two consecutive invocations of `./build/cascade_engine --bench ... --ctx 4096 --gen 128` produce **100% identical `gen_ids` arrays and identical `hits / gpu_misses / cpu_misses / evictions / bg_promotions` integers**.
3. **Strict VRAM Ceiling Compliance (`≤ 7.50 GiB` = `7,680 MiB`):**
   At `--ctx 131072`, total occupied GPU VRAM (`total_mib - free_vram_mib`, or `nvidia-smi` peak) stays **`≤ 7,600 MiB`** (`≥ 240 MiB` free on 8 GiB RTX 3070) while achieving **`≥ 645` cache slots** via FP32 prefill-scratch tail aliasing.
4. **Admission & Hit-Rate Recovery Across All Three Tiers:**
   - `4k` (`--ctx 4096 --gen 256`): hit rate **`≥ 65.0%`** (vs. `58.84%` uncommitted 6c), with `evictions + bg_promotions` active throughout decode (`< 50%` rejection of repeated burst misses) and `< 10%` bypass discard rate on synchronous `gpu_misses`.
   - `32k` (`--ctx 32768 --gen 256`): hit rate **`≥ 58.0%`** (vs. `48.25%` uncommitted 6c — verifying Tail-2048 prefill seeding cure).
   - `128k` (`--ctx 131072 --gen 256`): hit rate **`≥ 63.0%`** (matching/exceeding Omniscient Static Top-K `63.44%` within `±0.5%`, vs. `50.29%` uncommitted 6c).
5. **Wall-Clock Throughput Floor Across All Three Tiers (Strictly Forward Progress Over `ce794e4`):**
   - `4k` graphed decode: **`≥ 82.5 tok/s`** (vs. `80.11` uncommitted 6c, `74.76` Step 5).
   - `32k` graphed decode: **`≥ 74.5 tok/s`** (vs. `70.32` uncommitted 6c, `66.15` Step 5).
   - `128k` graphed decode: **`≥ 70.5 tok/s`** (must strictly beat frozen `ce794e4` `69.48 tok/s` by `≥ +1.0 tok/s` and uncommitted 6c `65.53 tok/s` by `≥ +5.0 tok/s`).
   *(Fallback safeguard: if `--max-bg-promos 12` exhibits residual PCIe/GDDR6 interference above model prediction at `128k`, sweep `--max-bg-promos {0, 4, 8, 12}` in the same window — `--max-bg-promos 4` confines 100% of background promotions to the `1.31 ms` `LM Head + L0 Mamba` gap and is guaranteed zero-interference.)*
6. **Numerical Invariant & Phase 3 Correctness Preservation (`AGENTS.md` Rule 1):**
   `--test-qcore-gemv`, `--test-iq4-gemv`, `--test-cpu-iq4`, and the teacher-forced / golden-set check against `tests/bf16_baseline/` pass every Step 5 parity bar (`TF match ≥ 93.49%`, `mean top-5 cos ≥ 0.9985`, `corpus PPL Δ ≤ 1.0%`, `0` NaN/Inf).

---

## 4. Honest Bottom-Line Judgment on the `128k` Envelope & Gate 3

Per Deliverable 4 and `AGENTS.md` Rules 2 & 6 (**Measured or it didn't happen**; **Gates stop the line**):

1. **No causal admission policy recovers the original `76.3 – 80.0 tok/s` `128k` Step 6c band.**
   My original `76.3 – 80.0 tok/s` prediction required **both** `67–75%` causal hit rate at `638` slots **and** `75 µs/miss` (`75 GB/s`) L3-cold DDR5 bandwidth without shared memory-controller contention. On KING's actual hardware and Cascade-3's actual `128k` routing distribution:
   - Replacing every causal restriction with the **non-causal Offline Belady Future-Oracle (`81.32%` hit rate)** reaches **`79.12 tok/s` (`12.64 ms/tok`)** under `61.3 GB/s` cold DDR5 — barely inside my old band even with perfect knowledge of future tokens.
   - Replacing dynamic churn with **Omniscient Decode Static Top-K (`63.44%` hit rate, `0` evictions, `0` background PCIe traffic)** reaches **`71.87 tok/s` (`13.91 ms/tok`)**.
2. **Best achievable `128k` decode throughput under Rule 3 (`BF16` Mamba), `BF16/FP16` KV, `≤ 7.50 GiB` VRAM, and `IQ4_NL` (`4.50 bpw`) routed experts:**
   **`71.0 – 74.0 tok/s` (`13.51 – 14.08 ms/tok`)**, representing **`1.20× – 1.25×`** over stock `llama.cpp` (`59.22 tok/s`, or `1.12× – 1.17×` over `llama.cpp` tuned `63.18 tok/s`) and **`+16.7 – 19.7 tok/s` (`+31% – 36%`)** over our Step 5 engine (`54.29 tok/s`).
3. **Implication for Gate 3 (`88.8 – 94.8 tok/s` = `1.5×` stock `llama.cpp`):**
   This reinforces — and lowers by `~6 tok/s` — the bottom-line arithmetic already reported in `docs/phase3_step6_optimization_plan.md` §5: `88.8 tok/s` (`11.26 ms/tok`) at `128k` is **closed by physical memory bandwidth** under `BF16` Mamba (`5.00 ms`), `Q8_0` LM head (`1.04 ms`), `f16/bf16` `128k` KV (`2.34 ms`), and `61.3 GB/s` dual-channel DDR5 serving `~48` `5.61 MB` `IQ4_NL` expert misses/tok. Once Neon lands this redesigned Step 6c (`71–74 tok/s` @ `128k`, `75.5–78.5 tok/s` @ `32k`, `83–86 tok/s` @ `4k`) and executes the Gate 3 run-sheet (`docs/phase3_step6_optimization_plan.md` §6), the resulting `docs/phase3_gate3.md` packet will present Attila with clean, fully optimized hardware-ceiling measurements for a formal Gate 3 ruling (whether to accept `~1.22×` lossless-tier `IQ4_NL` or authorize an explicit post-Gate-3 sub-4-bit routed-expert + quantized-KV experiment).
