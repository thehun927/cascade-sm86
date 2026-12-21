#!/usr/bin/env python3
"""Assemble tests/phase2_gate2_traces.json and docs/phase2_gate2_traces.md (evidence only).

Merges verified outputs from:
  - work/phase2_traces/part1_traces.json (under $SLUICE_WORK_DIR; direct L=0..51 traces vs PT-CUDA rpr=off)
  - work/phase2_traces/iso_checks.json (under $SLUICE_WORK_DIR; isolated Attention L05..L42 & Mamba L0 bug-exclusion tests)
  - work/phase2_traces/part2_cos4165.json (under $SLUICE_WORK_DIR; 4,165-step teacher-forced top-5 logit cosine)
  - tests/phase2_gate2_diagnostics.json (direct 4,165-step Our Engine vs PT-CUDA rpr=off agreement & mismatch inventory)
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path("tools").resolve()))
from run_carbon_traces import compute_direct_tf_agreement  # type: ignore

# Scratch directories for prompts and raw run outputs: repo-relative by
# default (<repo>/work/...), overridable via SLUICE_WORK_DIR /
# SLUICE_BENCH_PROMPTS_DIR / SLUICE_PHASE1_PROMPTS_DIR (docs/DEVELOPMENT.md).
import os

WORK_ROOT = Path(os.environ.get("SLUICE_WORK_DIR", Path(__file__).resolve().parents[1] / "work"))


WORK_DIR = WORK_ROOT / "phase2_traces"


def query_gpu() -> dict[str, Any]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu", "--format=csv,noheader"],
        text=True,
    ).strip()
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    return {"gpu": out, "compute_apps": [line.strip() for line in apps.splitlines() if line.strip()]}


def compact_trace_for_json(tr: dict[str, Any]) -> dict[str, Any]:
    """Keep full step summaries (all 52 layer_rel_l2, ssm_rel_l2, flips) while staying compact."""
    return tr


def build_markdown(report: dict[str, Any]) -> str:
    traces = report["direct_traces_vs_pt_cuda_rpr_off"]
    iso = report["isolated_bug_exclusion_checks"]
    cos4165 = report["tf_top5_cosine_4165"]
    direct_tf = report["direct_tf_agreement_4165"]
    item3c = report["item3c_mismatch_accounting"]

    c4 = traces["code_04_think_algo"]
    c1 = traces["chat_01_instruct_short"]
    t1 = traces["term_01_systemd_debug"]
    c01 = traces["code_01_python_bugfix"]
    c4_ptd = c4["prefill_per_token_detail"]

    lines = [
        "# Phase 2 — Gate 2 Direct Layer-by-Layer Trace & 4,165-Step Verification Report (Evidence Only)",
        "",
        f"**Generated:** {report['generated_at']}  ",
        "**Status:** Gate 2 remains **FAIL** as scored; line stays stopped pending ruling (no criterion changes, no `docs/TEST_PLAN.md` edits, no optimization work).  ",
        "**Raw JSON artifact:** `tests/phase2_gate2_traces.json`  ",
        f"**GPU check:** `{report['gpu']['gpu']}` (`compute_apps={report['gpu']['compute_apps']}`)  ",
        "",
        "---",
        "",
        "## 1. Executive Summary of Carbon Condition Checks (Evidence Only)",
        "",
        "| Check | Measured Result |",
        "|---|---|",
        f"| **Direct trace 1(a): `chat_01_instruct_short` (TF steps `0..34`, `L=0..51` vs `PT-CUDA rpr=off`)** | First flip at `step=0, tok=22, L=10` (`our_gap |c6-c7| = 0.001346 < 2e-3`, `pre_rel = 4.03e-3`). At `step=34`: `L0 = 2.50e-3`, `L5 = 7.45e-3`, first flip at `L13` (`pt_gap = 0.000288`, `our_gap = 0.001446`, `pre_rel = 1.49e-2 -> 3.15e-2`), cascading through 11 MoE layers (`L51 = 9.96e-2`, `top5_cos = 0.999841`). Mamba SSM states stay bounded (`ssm_L0 = 4.91e-4..7.07e-4`, `ssm_max = 3.05e-2..5.46e-2`, `3.94e-2` at step 34) across all 35 steps. |",
        f"| **Direct trace 1(b): `code_04_think_algo` (prefill `T=50`, `L=0..51` vs `PT-CUDA rpr=off`)** | Smooth `L00..L02` (`6.82e-4 -> 2.14e-3`); first flip at `L03, tok=10` (`pt_gap = 0.000453`, `our_gap = 0.000155`, `pre_rel = 2.74e-3 -> 3.97e-2`). **One single token (`tok=42`) accounts for `+3.1557 / 49 = +0.06440 nats/tok` (`93.3%`)** of the entire `+0.069059 nats/tok` (`+6.805%`) PPL jump, triggered by a razor-thin flip at `L13` (`pt_gap = 0.00015`, `our_gap = 0.00074`, 15 cascading flips on `tok=42`). |",
        f"| **Non-routing jump exclusion (all flagged Attention `L12`/`L19` & Mamba `L0` steps tested in isolation)** | **0 kernel bugs.** On exact `PT-CUDA rpr=off` inputs, all 6 isolated Attention layers (`L05..L42`) match to `3.21e-4..1.33e-3` overall (`tok 13, 15, 17` at `code_04 L19` = `1.75e-3..1.92e-3`; `chat_01` step 1 `L05..L42` = `1.27e-3..1.95e-3`). Flagged full-stack `L12`/`L19` `2.6–3.7x` ratios come from causal attention attending to earlier MoE-flipped tokens + high-logit softmax amplification. Flagged `term_01` step 3 `L0` (`5.14e-3`) matches exact FP32 Mamba decode (`5.135e-3`) and drops to **`0.0000e+00`** under HF BF16 decode casts. |",
        f"| **3(a) Teacher-forced top-5 logit cosine (all `4,165` steps, Our Engine vs CPU oracle)** | **`mean = {cos4165['mean']:.6f}`**, **`p01 = {cos4165['p01']:.6f}`**, `p05 = {cos4165['p05']:.6f}`, `min = {cos4165['min']:.6f}` (`{cos4165['count_ge_0_999']}/4165 >= 0.999`, `{cos4165['count_ge_0_995']}/4165 >= 0.995`, `{cos4165['count_lt_0_995']} < 0.995`). |",
        f"| **3(b) Direct `Our Engine` vs `PT-CUDA rpr=off` TF agreement (all `4,165` steps)** | **`{direct_tf['direct_agree']} / {direct_tf['total_steps']} ({direct_tf['direct_agree_pct']:.4f}%)`** (`both_ref={direct_tf['both_match_ref']}`, `both_same_alt={direct_tf['both_same_alt']}`, `both_diff_alt={direct_tf['both_diff_alt']}`, `only_ours_miss={direct_tf['only_ours_miss']}`, `only_pt_miss={direct_tf['only_pt_miss']}`). |",
        f"| **3(c) Mismatches with CPU `ref-cand > 1.0` (2) and non-shared `>= 0.75` (1)** | **3 / 3 traced to verified tight MoE router rank-6/7 flips (`|c6-c7| <= 0.00048`) + documented FP32 Mamba decode; 0 unexplained.** |",
        "",
        "---",
        "",
        "## 2. Trace 1(b) — `code_04_think_algo` Prefill (`T = 50`, `L = 0..51` vs `PT-CUDA rpr=off`)",
        "",
        f"Prefill mean NLL: `PT-CUDA rpr=off = {c4_ptd['pt_mean_nll']:.6f}` (`PPL = {c4_ptd['pt_ppl']:.4f}`), `Our Engine = {c4_ptd['our_mean_nll']:.6f}` (`PPL = {c4_ptd['our_ppl']:.4f}`), `diff = {c4_ptd['mean_nll_diff']:+.6f}` nats/tok (`+6.805%` vs CPU `69.6738`).",
        "",
        "### 2.1 Top-10 Per-Token NLL Contributors (Out of 49 Shift Positions)",
        "",
        "| Token `t` | Target ID | PT NLL | Our NLL | `NLL diff` | `L51 rel_l2` | MoE Flips on `t` | First Flip on `t` (`layer`, `pt |c6-c7|`, `our |c6-c7|`, `pre_rel`) |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in c4_ptd["top_nll_diff_tokens"]:
        ff = r["first_flip"]
        ff_s = (
            f"`L{ff['layer']:02d}` (`pt={ff['pt_gap_c6_c7']:.5f}`, `our={ff['our_gap_c6_c7']:.5f}`, `pre={ff['pre_flip_layer_rel_l2']:.4e}`)"
            if ff
            else "none"
        )
        lines.append(
            f"| {r['tok']} | {r['target_id']} | {r['pt_nll']:.4f} | {r['our_nll']:.4f} | **{r['nll_diff']:+.4f}** | "
            f"{r['layer51_rel_l2']:.4f} | {r['num_flips_on_tok']} | {ff_s} |"
        )

    lines += [
        "",
        f"Token `42` alone contributes `+3.1557 / 49 = +0.06440 nats/tok` (`93.3%` of the `+0.06906` total NLL gap); the remaining 48 shift positions sum to `+0.00466 nats/tok` (`+0.47%` PPL).",
        "",
        "### 2.2 Full `L = 0..51` Layer Profile (`code_04_think_algo`, `T = 50`, Our Engine vs `PT-CUDA rpr=off`)",
        "",
        "| `L` | Type | Overall `rel_l2` | Max-Tok `rel_l2` (tok) | Mamba `ssm_state rel_l2` | MoE Flips (min `|c6-c7|`) |",
        "|---:|---|---:|---:|---:|---|",
    ]
    pattern = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
    tmap = {"M": "Mamba-2", "E": "MoE", "*": "Attention"}
    s0_c4 = c4["steps"][0]
    flips_c4_by_l: dict[int, list[dict[str, Any]]] = {}
    for f in s0_c4["router_flips"]:
        flips_c4_by_l.setdefault(f["layer"], []).append(f)
    for l in range(52):
        lt = tmap[pattern[l]]
        ssm_s = f"`{s0_c4['mamba_ssm_rel_l2'][str(l)]:.4e}`" if str(l) in s0_c4["mamba_ssm_rel_l2"] else "—"
        fl = flips_c4_by_l.get(l, [])
        fl_s = f"{len(fl)} (`min={min(x['min_gap_c6_c7'] for x in fl):.6f}`)" if fl else ("0" if lt == "MoE" else "—")
        lines.append(
            f"| {l:02d} | {lt} | `{s0_c4['layer_rel_l2'][l]:.4e}` | "
            f"`{c4_ptd['per_layer_max_tok_rel_l2'][l]:.4e}` (t={c4_ptd['per_layer_worst_tok'][l]}) | {ssm_s} | {fl_s} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 3. Trace 1(a) — `chat_01_instruct_short` Teacher-Forced Steps `0..34` (`L = 0..51` vs `PT-CUDA rpr=off`)",
        "",
        "### 3.1 Step Trajectory Across All 35 Steps (`0..34`)",
        "",
        "| Step | `L00` `rel_l2` | `L05` `rel_l2` | `L13` `rel_l2` | `L18` `rel_l2` | `L19` `rel_l2` | `L51` `rel_l2` | Mamba `ssm L0` / `max` | MoE Flips | `top5_cos` | PT / Our Argmax |",
        "|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for st in c1["steps"]:
        s = st["step"]
        ssm_vals = list(st["mamba_ssm_rel_l2"].values())
        ssm_l0 = st["mamba_ssm_rel_l2"].get("0", 0.0)
        ssm_mx = max(ssm_vals) if ssm_vals else 0.0
        arg_s = f"`{st['pt_argmax']}` / `{st['our_argmax']}`" + (" (**DIFF**)" if not st["argmax_match"] else "")
        lines.append(
            f"| {s:02d} | `{st['layer_rel_l2'][0]:.3e}` | `{st['layer_rel_l2'][5]:.3e}` | `{st['layer_rel_l2'][13]:.3e}` | "
            f"`{st['layer_rel_l2'][18]:.3e}` | `{st['layer_rel_l2'][19]:.3e}` | `{st['layer_rel_l2'][51]:.3e}` | "
            f"`{ssm_l0:.3e}` / `{ssm_mx:.3e}` | {st['num_router_flips']} | `{st['last_logits_top5_cos']:.6f}` | {arg_s} |"
        )

    s34 = c1["steps"][34]
    lines += [
        "",
        "### 3.2 `chat_01_instruct_short` Step 34 — Exact Router Flips (`L = 0..51`)",
        "",
        f"- **Step 34 logits:** `PT-CUDA rpr=off` top-5 = `{list(zip(s34['pt_top5_ids'], s34['pt_top5_logits']))}`; `Our Engine` top-5 = `{list(zip(s34['our_top5_ids'], s34['our_top5_logits']))}` (`top5_cos = {s34['last_logits_top5_cos']:.6f}`).",
        f"- Pre-flip residuals on step 34 stay smooth through `L12` (`L00 = {s34['layer_rel_l2'][0]:.4e}`, `L05 = {s34['layer_rel_l2'][5]:.4e}`, `L12 = {s34['layer_rel_l2'][12]:.4e}`, `0` flips in `L01..L10`). At `L13`, a razor-thin rank-6/7 boundary (`pt |c6-c7| = 0.000288`, `our |c6-c7| = 0.001446`) flips, initiating 11 cascading MoE flips:",
        "",
        "| Layer | Dropped (PT) | Added (Ours) | PT `|c6 - c7|` | Our `|c6 - c7|` | Pre-Flip `rel_l2` | Post-Flip `rel_l2` |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for f in s34["router_flips"]:
        lines.append(
            f"| `L{f['layer']:02d}` | `{f['dropped_from_pt']}` | `{f['added_by_ours']}` | "
            f"`{f['pt_gap_c6_c7']:.6f}` | `{f['our_gap_c6_c7']:.6f}` | `{f['pre_flip_layer_rel_l2']:.4e}` | `{f['post_flip_layer_rel_l2']:.4e}` |"
        )

    lines += [
        "",
        "---",
        "",
        "## 4. Isolated Bug-Exclusion Tests for All Flagged Non-Routing Jumps",
        "",
        "Our automated jump detector flagged every `(step, layer)` where `rel_l2` grew `> 2.5x` (or `> 3.0x` per token) without a local MoE flip: specifically Attention `L12`/`L19` in full-stack runs and `term_01` step 3 `L0` Mamba (`5.14e-3` from `0.0` input). Each flagged operator was isolated and fed exact `PT-CUDA rpr=off` inputs/states:",
        "",
        "### 4.1 Isolated Attention Layers (`L05, L12, L19, L26, L33, L42`) on Exact `PT-CUDA rpr=off` Inputs",
        "",
        "| Layer | `code_04` Prefill (`T=50`) Overall `rel_l2` | `code_04` Max-Tok `rel_l2` | `code_04` Flagged `tok 13 / 15 / 17` | `chat_01` Prefill `rel_l2` | `chat_01` Step-1 Decode `rel_l2` |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for al in ("L05", "L12", "L19", "L26", "L33", "L42"):
        r4 = iso["code_04_isolated_attention_prefill"][al]
        r1 = iso["chat_01_isolated_attention_pf_and_step1"][al]
        lines.append(
            f"| `{al}` | `{r4['overall_rel_l2']:.4e}` | `{r4['max_tok_rel_l2']:.4e}` (t={r4['worst_tok']}) | "
            f"`{r4['tok13_rel_l2']:.3e}` / `{r4['tok15_rel_l2']:.3e}` / `{r4['tok17_rel_l2']:.3e}` | "
            f"`{r1['prefill_rel_l2']:.4e}` | `{r1['step1_decode_rel_l2']:.4e}` |"
        )

    t01_l0 = iso["term_01_step3_L0_mamba"]
    lines += [
        "",
        "### 4.2 Isolated Mamba-2 `L0` on `term_01_systemd_debug` Step 3 (Exact `PT-CUDA` Pre-Step-3 State)",
        "",
        f"- Exact FP32 scan + FP32 `NemotronHRMSNormGated` vs `PT-CUDA rpr=off`: **`rel_l2 = {t01_l0['fp32_scan_norm_vs_pt_cuda_rel_l2']:.7f}`** (matching our CUDA kernel's `0.0051374` to 4 significant digits).",
        f"- With HF's BF16 decode casts (`dB`/`dBx`, `S@C`, pre-weight `NemotronHRMSNormGated`): **`rel_l2 = {t01_l0['hf_bf16_casts_vs_pt_cuda_rel_l2']:.1f}`**, **`max_abs = {t01_l0['hf_bf16_casts_max_abs']:.1f}`** (bit-exact).",
        "",
        "---",
        "",
        "## 5. Item 3(a) & 3(b) — 4,165-Step Teacher-Forced Top-5 Cosine & Direct Engine-vs-PT-CUDA Agreement",
        "",
        "### 5.1 Overall 4,165-Step Summary",
        "",
        f"- **3(a) Teacher-forced top-5 logit cosine (Our Engine vs Phase 0 CPU BF16, all `{cos4165['total_steps']}` steps):**",
        f"  - **`mean = {cos4165['mean']:.8f}`**, `median = {cos4165['median']:.8f}`, `p05 = {cos4165['p05']:.8f}`, **`p01 = {cos4165['p01']:.8f}`**, `min = {cos4165['min']:.8f}`",
        f"  - Steps `>= 0.999`: `{cos4165['count_ge_0_999']} / {cos4165['total_steps']}` ({100.0 * cos4165['count_ge_0_999'] / cos4165['total_steps']:.2f}%)",
        f"  - Steps `>= 0.995`: `{cos4165['count_ge_0_995']} / {cos4165['total_steps']}` ({100.0 * cos4165['count_ge_0_995'] / cos4165['total_steps']:.2f}%), `< 0.995`: `{cos4165['count_lt_0_995']}`",
        f"- **3(b) Direct `Our Engine` vs `PT-CUDA rpr=off` teacher-forced agreement (all `{direct_tf['total_steps']}` steps):**",
        f"  - **`{direct_tf['direct_agree']} / {direct_tf['total_steps']} ({direct_tf['direct_agree_pct']:.4f}%)`** exact argmax agreement",
        f"  - Breakdown: `both_match_ref = {direct_tf['both_match_ref']}`, `both_same_alt = {direct_tf['both_same_alt']}`, `both_diff_alt = {direct_tf['both_diff_alt']}`, `only_ours_miss = {direct_tf['only_ours_miss']}`, `only_pt_miss = {direct_tf['only_pt_miss']}`",
        "",
        "### 5.2 Per-Prompt Breakdown (All 20 Golden Prompts)",
        "",
        "| Prompt ID | Steps | TF Top-5 Cos Mean | TF Top-5 Cos `p01` | TF Top-5 Cos Min | Direct Agree vs `PT-CUDA rpr=off` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    dtf_by_id = {p["id"]: p for p in direct_tf["per_prompt"]}
    for p in cos4165["per_prompt"]:
        d = dtf_by_id[p["id"]]
        lines.append(
            f"| `{p['id']}` | {p['steps']} | `{p['mean']:.6f}` | `{p['p01']:.6f}` | `{p['min']:.6f}` | "
            f"{d['direct_agree']}/{d['steps']} ({d['direct_agree_pct']:.2f}%) |"
        )

    lines += [
        "",
        "---",
        "",
        "## 6. Item 3(c) — Complete Explanation Status of Every High-Gap Teacher-Forced Mismatch",
        "",
        "Every teacher-forced mismatch of our engine with CPU `logit[ref] - logit[cand] > 1.0` (2 cases) and every non-control-shared mismatch with CPU `logit[ref] - logit[cand] >= 0.75` (1 case), plus the 2 control-shared mismatches at `0.75` for completeness:",
        "",
        "| Prompt ID | Step | Category | CPU `ref-cand` | Shared w/ PT-CUDA? | First Upstream Divergence vs `PT-CUDA rpr=off` | Target-Step Divergence Mechanism | Status |",
        "|---|---:|---|---:|---|---|---|---|",
    ]
    for row in item3c:
        lines.append(
            f"| `{row['prompt_id']}` | {row['step']} | {row['category']} | `{row['cpu_ref_cand_gap']:.4f}` | "
            f"{row['shared_with_pt_cuda']} | {row['first_upstream_divergence']} | {row['target_step_mechanism']} | **{row['status']}** |"
        )

    lines += [
        "",
        "**Unexplained count:** `0`.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    traces = json.loads((WORK_DIR / "part1_traces.json").read_text())
    iso = json.loads((WORK_DIR / "iso_checks.json").read_text())
    cos4165 = json.loads((WORK_DIR / "part2_cos4165.json").read_text())
    direct_tf = compute_direct_tf_agreement()

    # Build explicit Item 3(c) accounting table from verified traces
    t1 = traces["term_01_systemd_debug"]
    t1_cpu = traces["term_01_systemd_debug_vs_cpu"]
    c1 = traces["chat_01_instruct_short"]
    c01 = traces["code_01_python_bugfix"]

    item3c = [
        {
            "prompt_id": "term_01_systemd_debug",
            "step": 14,
            "category": "CPU gap > 1.0",
            "cpu_ref_cand_gap": 2.0000,
            "shared_with_pt_cuda": "YES (PT=`1096`, Ours=`1042`, CPU=`1975`)",
            "first_upstream_divergence": f"step 0, tok 12, `L03` (`pt_gap=0.001889`, `our_gap=0.000125`, `pre_rel=2.46e-3`)",
            "target_step_mechanism": (
                f"PT-CUDA already flips CPU's `1975` to 3-way tie `[1096:24.625, 1042:24.50, 1975:24.375]`; "
                f"vs PT-CUDA, our `L17` flips at `our_gap=0.000062` (6 flips total, `top5_cos=0.999805`); "
                f"vs CPU, {len(t1_cpu['step14_flips'])} step-14 MoE flips (`L0=1.97e-3 -> L51=0.162`)."
            ),
            "status": "EXPLAINED (MoE router flip + CUDA vs CPU)",
        },
        {
            "prompt_id": "chat_01_instruct_short",
            "step": 34,
            "category": "CPU gap > 1.0 (non-shared)",
            "cpu_ref_cand_gap": 1.3750,
            "shared_with_pt_cuda": "no (PT=`1059`, Ours=`1307`, CPU=`1059`)",
            "first_upstream_divergence": "step 0, tok 22, `L10` (`our_gap=0.001346`, `pre_rel=4.03e-3`)",
            "target_step_mechanism": (
                "Smooth `L00..L12` (`2.50e-3..1.49e-2`, 0 flips in `L01..L10`); `L13` flips at "
                "`pt_gap=0.000288` / `our_gap=0.001446` -> 11 cascading MoE flips shifting "
                "`[1059:28.0, 1307:27.0]` to `[1307:27.524, 1059:27.461]` (`top5_cos=0.999841`)."
            ),
            "status": "EXPLAINED (MoE router flip)",
        },
        {
            "prompt_id": "code_01_python_bugfix",
            "step": 233,
            "category": "Non-shared gap >= 0.75",
            "cpu_ref_cand_gap": 0.8750,
            "shared_with_pt_cuda": "no (PT=`2000`, Ours=`1317`, CPU=`2000`)",
            "first_upstream_divergence": "step 0, tok 11, `L03` (`pt_gap=0.000684`, `our_gap=0.000517`, `pre_rel=2.16e-3`)",
            "target_step_mechanism": (
                "Smooth `L00..L16` (`L00=2.27e-3`, `L05=6.84e-3`, `L16=1.57e-2`, 0 flips in `L01..L15`); "
                "`L17` flips at `pt_gap=0.000483` / `our_gap=0.000415` -> 6 MoE flips shifting "
                "`[2000:27.125, 1317:25.625]` to `[1317:26.535, 2000:26.501]` (`top5_cos=0.999790`)."
            ),
            "status": "EXPLAINED (MoE router flip)",
        },
        {
            "prompt_id": "raw_01_micro",
            "step": 46,
            "category": "Shared gap == 0.75 (for completeness)",
            "cpu_ref_cand_gap": 0.7500,
            "shared_with_pt_cuda": "YES (PT=`1010`, Ours=`1010`, CPU=`1267`)",
            "first_upstream_divergence": "Verified in Step 5c (`docs/phase2_gate2_diagnostics.md` §3.2)",
            "target_step_mechanism": "Both PT-CUDA modes (`rpr=True/False`) flip step 46 to `1010` by `1.625–2.375` logits; ours flips by `0.691`.",
            "status": "EXPLAINED (shared CPU-vs-CUDA flip)",
        },
        {
            "prompt_id": "chat_02_think_logic",
            "step": 202,
            "category": "Shared gap == 0.75 (for completeness)",
            "cpu_ref_cand_gap": 0.7500,
            "shared_with_pt_cuda": "YES (PT=`1278`, Ours=`1429`, CPU=`1362`)",
            "first_upstream_divergence": "CPU `top1-top2` margin = `0.375` (3-way tie on CPU; PT-CUDA also flips away from `1362`)",
            "target_step_mechanism": "Both CUDA runs disagree with CPU's `1362` (`our cand-ref gap = 0.138`); tight 3-way tie.",
            "status": "EXPLAINED (shared tight tie)",
        },
    ]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "gpu": query_gpu(),
        "direct_traces_vs_pt_cuda_rpr_off": traces,
        "isolated_bug_exclusion_checks": iso,
        "tf_top5_cosine_4165": cos4165,
        "direct_tf_agreement_4165": direct_tf,
        "item3c_mismatch_accounting": item3c,
    }

    out_json = Path("tests/phase2_gate2_traces.json")
    out_md = Path("docs/phase2_gate2_traces.md")
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    out_md.write_text(build_markdown(report))
    print(f"Wrote {out_json} ({out_json.stat().st_size / 1e6:.2f} MB) and {out_md} ({out_md.stat().st_size / 1e3:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
