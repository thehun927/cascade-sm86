# Tinker Slice B — `--k4-midlate` Opt-In Flag — **HARD GATE FAIL (LINE STOPPED)**

**Date:** 2026-12-21  
**Branch:** `tinker-bdef` (branched off `phase3-king-engine` at `bba6eac`)  
**Container:** `models/cascade3_iq4nl_qcore_mambaq8.c3k` (Slice A Mamba Q8 + Slice C prefill, `f16` KV default, `bg=1`)  
**Hardware / Window:** KING — RTX 3070 (`sm_86`, 8 GiB VRAM), `cascade-serve` down, clean GPU window (`367 MiB / 8,192 MiB` idle, `0%` GPU util).

> **SLICE B VERDICT: STOP THE LINE — §4.2 STEP-0 LOGIT COSINE GATE FAILED ON `--k4-midlate` (`mask 0x7ef202`, NO RENORM).**
> - **Flag OFF (`K=6` default):** **7/7 §4.2 PASS, bit-identical to Slice C** (`TF 3,976/4,165`, `PPL 35.306334`, `Step-0 0.999550 / 0.998636`, `0` non-finite).
> - **Flag ON (`--k4-midlate`, `mask 0x7ef202`, no renorm):** Passes `5/7` §4.2 checks (`0` NaN, `TF 3,959/4,165 = 95.05% >= 95.0%`, `TF Top-5 cos 0.999129 / p01 0.994149`, `Corpus PPL 35.351990 / +0.8039%`), **but FAILS both frozen Step-0 prompt-last cosine bars**:
>   - `step0_top5_cos_mean`: **`0.999228` < `0.9995`** (`-0.000272` below bar)
>   - `step0_top64_cos_mean`: **`0.998113` < `0.9985`** (`-0.000387` below bar)
> - Per `AGENTS.md` Rule 6 and the steering stop rules, benchmarks were NOT run and the queue (`D -> E -> F`) is **STOPPED** pending Mabel / Carbon review.

---

## 1. Implementation Summary (On `tinker-bdef`)

- `src/engine.h`: Defined `kK4MidLateMask = 0x7ef202u` (12 mid/late MoE `eslot`s: `[1, 9, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22]` = layers `L03, L22, L29, L31, L34, L36, L40, L43, L45, L47, L49, L51`); replaced `tinker_k4_mask` with `uint32_t k4_mask = 0;` (default `0` = `K=6` everywhere); **removed `tinker_k4_renorm`** completely so the proven-poison renorm variant cannot be invoked.
- `src/engine.cpp`: Applied `k4_mask` across single-chunk prefill, multi-chunk span prefill, and `T=1` decode strictly without renormalization; scoped prefill cache-seed tracking (`record_prefill_use`) to the kept `k_track = layer_k4 ? 4 : 6` experts when masked.
- `kernels/moe.cu`: Added `if (w == 0.0f) continue;` inside `moe_combine_6_bf16_kernel` (bit-exact on `K=6` where all 6 sigmoid weights `> 0`, guards unused `k=4, 5` slots on `K=4`).
- `src/main.cpp`, `src/server_worker.cpp`, `tools/cascade_server.py`: Wired `--k4-midlate` opt-in CLI flag across `--eval-teacher-forced`, `--bench`, `--soak`, `--generate`, `--serve-worker`, and `--serve` (default OFF); removed `--tinker-k4-renorm`.

---

## 2. §4.2 Correctness Gate Results vs Frozen `tests/bf16_baseline/` (`[measured]`)

Artifact: [bench/tinker/sliceB_correctness.json](../bench/tinker/sliceB_correctness.json)  
Runner: [bench/tinker/run_sliceB_val.py](../bench/tinker/run_sliceB_val.py)  
Command (Flag ON): `build/cascade_engine --eval-teacher-forced models/cascade3_iq4nl_qcore_mambaq8.c3k $SLUICE_WORK_DIR/sliceB_val/tasks_vs_bf16_baseline.json $SLUICE_WORK_DIR/sliceB_val/tf_raw_k4_midlate --pin-experts --pin-emb --moe-cache-mib -1 --cpu-share 1.0 --cpu-threads 8 --k4-midlate`

| Gate 3 §4.2 Metric | Frozen Bar | Slice C Baseline (`[measured]`) | Slice B Flag OFF (`[measured]`) | **Slice B `--k4-midlate` ON (`[measured]`)** | Verdict (Flag ON) |
|---|---|---:|---:|---:|---|
| Non-finite logits (`545.9M`) | `== 0` | `0` | `0` | **`0`** | **PASS** |
| TF Match vs `bf16_baseline` | `>= 95.00%` | `3,976 / 4,165` (`95.46%`) | `3,976 / 4,165` (`95.46%`) | **`3,959 / 4,165` (`95.05%`)** | **PASS** (`+0.05%` margin) |
| TF Top-5 Cos Mean (`4,165` steps) | `>= 0.9990` | `0.999234` | `0.999234` | **`0.999129`** | **PASS** |
| TF Top-5 Cos `p01` (`4,165` steps) | `>= 0.9940` | `0.994742` | `0.994742` | **`0.994149`** | **PASS** |
| **Step-0 Top-5 Cos Mean (`20` prompts)** | **`>= 0.9995`** | `0.999550` | `0.999550` | **`0.999228`** *(min `0.996768`)* | **FAIL (`-0.000272`)** |
| **Step-0 Top-64 Cos Mean (`20` prompts)** | **`>= 0.9985`** | `0.998636` | `0.998636` | **`0.998113`** *(min `0.996675`)* | **FAIL (`-0.000387`)** |
| Corpus PPL vs BF16 (`35.070062`) | `|ΔPPL| <= 1.00%` | `35.306334` (`+0.6737%`) | `35.306334` (`+0.6737%`) | **`35.351990` (`+0.8039%`)** | **PASS** |

- **Default Flag-OFF Bit-Identity Check:** **PASS** — reproduces `sliceC_correctness.json` identically (`3,976 / 4,165`, `35.306334`, `0.999234`, `0.999550`, `0.998636`).

---

## 3. Root-Cause Diagnosis — Not an Implementation Bug (Reconciled Against Prior Tinker Probes)

Inspecting the archived tinker probe JSONs proves this failure is **intrinsic to static 12-layer `K=6 -> K=4` pruning (`mask 0x7ef202`)**, not a regression in Slice B or Slice C:

| Prior Archived Probe (`[measured]`, on disk in `bench/tinker/`) | Base Container | `TF Match` | `TF Top-5 p01` | **`step0_top5_cos_mean`** (bar `>= 0.9995`) | `Corpus PPL Δ%` |
|---|---|---:|---:|---:|---:|
| `gpu_lever1_2_routing_topk.json` → `k4_12L_no_renorm` (`0x7ef202`) | `iq4nl_qcore` (BF16 Mamba) | `3,960 / 4,165` (`95.08%`) | `0.994163` | **`0.999286`** *(already `< 0.9995`)* | `-0.2552%` |
| `gpu_lever1_2_routing_topk.json` → `k4_6L_no_renorm` (`0x7c1000`) | `iq4nl_qcore` (BF16 Mamba) | `3,962 / 4,165` (`95.13%`) | `0.994628` | **`0.999456`** *(already `< 0.9995`)* | `+0.4336%` |
| `gpu_lever3_mamba_q8.json` → `composed_mq8_k4_12L` (`0x7ef202`) | Mamba Q8 + `0x7ef202` | `3,966 / 4,165` (`95.22%`) | **`0.993953`** *(`< 0.9940`)* | **`0.999332`** *(already `< 0.9995`)* | `+0.7480%` |
| `gpu_lever1_2_routing_topk.json` → `dyn_tau_008_no_renorm` (`tau=0.08`) | `iq4nl_qcore` (BF16 Mamba) | `3,971 / 4,165` (`95.34%`) | `0.994674` | **`0.999521`** *(passed `>= 0.9995`)* | `-0.8923%` |
| **Slice B `sliceB_correctness.json` → `--k4-midlate` (`0x7ef202`)** | **Slice A+C Mamba Q8** | `3,959 / 4,165` (`95.05%`) | `0.994149` | **`0.999228`** *(top-64 `0.998113`)* | `+0.8039%` |

**Why it slipped past `TINKER_FINDINGS.md` §8.2:** The summary table in `docs/TINKER_FINDINGS.md` §8.2 reported only `TF Match`, `TF Top-5 Cos (Mean/p01)`, `Corpus PPL`, and `NaN` — omitting the two Step-0 prompt-last cosine checks (`step0_top5_cos >= 0.9995`, `step0_top64_cos >= 0.9985`) that `run_sliceA_qual.py` and `run_sliceC_val.py` enforce in §4.2. Dropping ranks 5–6 across 12 layers during prefill directly perturbs the step-0 prompt-last logits below both Step-0 bars (`-0.000272` on top-5, `-0.000387` on top-64).

---

## 4. Steering Options for Mabel / Carbon Review

1. **Drop/park static `--k4-midlate` (`0x7ef202`)** (revert or keep unmerged) and **resume queue at Slice D → E → F** — cleanest strict-gate path since static 12L `K=4` fails frozen Step-0 §4.2 bars on both BF16 Mamba (`0.999286`) and Mamba Q8 (`0.999228`).
2. **Switch Slice B to decode-only `--k4-midlate`** (keep full `K=6` during prefill so Step-0 logits & corpus PPL stay bit-identical `0.999550 / 0.998636 / +0.6737%`, apply `K=4` on mask `0x7ef202` only during `T=1` decode where the speed win actually lives — still verify all 4,165 TF decode steps pass `>= 95.0%` & `0.9990 / 0.9940`!).
3. **Switch Slice B to dynamic tail-drop (`--k4-dynamic-tau 0.08`, no renorm)** — cleared `step0_top5_cos = 0.999521` and `TF 3,971/4,165 (95.34%)` on BF16 Mamba in `gpu_lever1_2_routing_topk.json`, though untested on Mamba Q8 or `step0_top64_cos`.
4. **Accept opt-in `--k4-midlate` as-is with explicit owner/Mabel waiver on the Step-0 cosine bars** (since 4,165-step TF match `95.05%`, 4,165-step top-5 cos `0.999129 / 0.994149`, and PPL `+0.8039%` all pass, and default K=6 is bit-identical) and proceed to Slice B benchmarks + D → E → F.

Awaiting Mabel's (the coordinating reviewer's) ruling before any further edits or Slice D work.

---

## 5. Escalation Ruling Addendum (2026-12-21 ~06:47 EST — Mabel, with Carbon Review)

*Mabel is the coordinating/reviewing agent; Carbon is an independent review model (see `docs/DEVELOPMENT.md`).*

- **Review artifact:** [docs/tinker_sliceB_carbon_review.md](tinker_sliceB_carbon_review.md) — Carbon concurred on root cause and traced the Step-0 failure directly to a first-token control flip on `chat_05_tool_call` (`<tool_call>` id `14` → `\n` id `1010`, inverting a `+1.291` Slice C logit margin to `-0.177`), confirming `--k4-midlate` also fails Gate 2's amended `C2′′` (`step0_top5_cos_min = 0.996768 < 0.9990`, 7/20 prompts `< 0.9990`).
- **Ruling (Option 1 — PARK SLICE B):** Engine code hunks from `3b90ef9` (`src/engine.h`, `src/engine.cpp`, `kernels/moe.cu`, `src/main.cpp`, `src/server_worker.cpp`, `tools/cascade_server.py`) are reverted back to `bba6eac` Slice C parity on `tinker-bdef`. All failure artifacts (`docs/tinker_sliceB_k4.md`, `docs/tinker_sliceB_carbon_review.md`, `bench/tinker/sliceB_correctness.json`, `bench/tinker/run_sliceB_val.py`) are preserved in git. No Slice B benchmarks run; Options 2 and 3 are not authorized in this session; Option 4 (Step-0 waiver) belongs solely to Attila (with both Carbon and Mabel recommending against it) and is deferred to the follow-up report.
- **Re-sequenced queue:** **`E → F → D`** (with mandatory quality pre-checks on F and D per Carbon's review).

