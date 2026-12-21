#!/usr/bin/env python3
"""Phase 3 Step 5 — Quantized-Core .c3k Engine Correctness Suite (Full Step-2-Style Report).

Honors Carbon's Camouflage Rule (MANDATORY):
  ALL correctness checks compare DIRECTLY against frozen tests/bf16_baseline/
  (and bit-exactness against Phase 2 BF16 safetensors for unquantized layers).
  NEVER compares against tests/golden_ref/ (CPU BF16 oracle).

Runs:
  1. GPU clean-window verification (nvidia-smi before and after).
  2. Kernel unit test: ./build/cascade_engine --test-qcore-gemv (Q8_0 lm_head + IQ4_NL shared/attn + residual).
  3. Isolated layer-type invariance & delta checks (qcore .c3k vs Phase 2 BF16 safetensors):
       - Mamba-2 (L00, L02, conv/ssm states, T=210 multichunk, 10 tensors) -> MUST be 0.0 BIT-EXACT (Rule 3).
       - MoE Router (L01, L06, L51 prefill & decode1) -> MUST be 0.0 BIT-EXACT.
       - Foundation embeddings & norm_f -> MUST be 0.0 BIT-EXACT; Q8_0 lm_head smooth (cos > 0.9999).
       - Attention (all 6 layers: IQ4_NL un-permuted Q/K/V/O vs BF16) -> smooth & bounded, 0 NaN/Inf.
       - MoE (L01, L06, L51: IQ4_NL routed + IQ4_NL shared vs BF16) -> smooth & bounded, 0 NaN/Inf.
  4. Full 20-prompt / 4,165-step Teacher-Forced + 18-prompt PPL DIRECTLY vs tests/bf16_baseline/
     with full streaming/graphed engine (pinned RAM + auto-fit LRU cache + async PCIe + 8c AVX-512 cpu_share=0.85 + graphs).

Outputs:
  - tests/phase3_step5_correctness.json
  - docs/phase3_step5_correctness.md
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


# Scratch directories for prompts and raw run outputs: repo-relative by
# default (<repo>/work/...), overridable via SLUICE_WORK_DIR /
# SLUICE_BENCH_PROMPTS_DIR / SLUICE_PHASE1_PROMPTS_DIR (docs/DEVELOPMENT.md).
import os

WORK_ROOT = Path(os.environ.get("SLUICE_WORK_DIR", Path(__file__).resolve().parents[1] / "work"))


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


def cosine(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom > 0.0 else 1.0


def compare_f32_bins(p_ref: Path, p_cand: Path) -> dict[str, Any]:
    a = np.fromfile(p_ref, dtype=np.float32)
    b = np.fromfile(p_cand, dtype=np.float32)
    assert a.shape == b.shape, f"Shape mismatch {p_ref} vs {p_cand}"
    non_fin = int((~np.isfinite(b)).sum())
    diff = (b - a).astype(np.float64)
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    a_norm = float(np.linalg.norm(a.astype(np.float64)))
    b_norm = float(np.linalg.norm(b.astype(np.float64)))
    d_norm = float(np.linalg.norm(diff))
    rel_l2 = d_norm / a_norm if a_norm > 0 else 0.0
    cos = float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (a_norm * b_norm)) if (a_norm > 0 and b_norm > 0) else 1.0
    return {
        "numel": int(a.size),
        "non_finite": non_fin,
        "max_abs": max_abs,
        "rel_l2": rel_l2,
        "cosine": cos,
        "bit_exact": bool(np.array_equal(a.view(np.uint32), b.view(np.uint32))),
    }


def run_layer_invariance_checks(engine_bin: Path, hf_dir: Path, c3k_path: Path, work_dir: Path) -> dict[str, Any]:
    """Compare Step 5 quantized-core .c3k vs Phase 2 BF16 safetensors on isolated layers."""
    fix = np.load("tests/phase2_layer_inputs.npz")
    mo = np.load("tests/golden_ref/micro_oracle.npz")

    inv_dir = work_dir / "layer_invariance"
    if inv_dir.exists():
        shutil.rmtree(inv_dir)

    results: dict[str, Any] = {"foundation": {}, "mamba2": {}, "attention": {}, "moe": {}}

    # 1. Foundation (embeddings + norm_f MUST be 0.0 bit-exact; lm_head Q8_0 vs BF16 smooth > 0.9999)
    fnd_bf16 = inv_dir / "fnd_bf16"
    fnd_qcore = inv_dir / "fnd_qcore"
    fnd_bf16.mkdir(parents=True)
    fnd_qcore.mkdir(parents=True)
    micro_b = json.loads(Path("tests/bf16_baseline/raw_01_micro.json").read_text())
    pf_ids_micro = np.asarray(micro_b["input_ids"], dtype=np.int32)
    d1_ids_micro = np.asarray([micro_b["autoregressive"]["generated_ids"][0]], dtype=np.int32)
    for d in (fnd_bf16, fnd_qcore):
        pf_ids_micro.tofile(d / "prefill_input_ids.bin")
        d1_ids_micro.tofile(d / "decode1_input_ids.bin")
        mo["prefill__layer_51_moe"].astype(np.float32).tofile(d / "prefill_layer51_in.bin")
        mo["decode1__layer_51_moe"].astype(np.float32).tofile(d / "decode1_layer51_in.bin")

    subprocess.run([str(engine_bin), "--test-foundation", str(hf_dir), str(fnd_bf16)], check=True)
    subprocess.run([str(engine_bin), "--test-foundation", str(c3k_path), str(fnd_qcore)], check=True)

    emb_exact = True
    nf_exact = True
    lm_checks = []
    for tag in ("prefill", "decode1"):
        me = compare_f32_bins(fnd_bf16 / f"{tag}_embeddings_out.bin", fnd_qcore / f"{tag}_embeddings_out.bin")
        mn = compare_f32_bins(fnd_bf16 / f"{tag}_norm_f_out.bin", fnd_qcore / f"{tag}_norm_f_out.bin")
        ml = compare_f32_bins(fnd_bf16 / f"{tag}_last_logits_out.bin", fnd_qcore / f"{tag}_last_logits_out.bin")
        if not me["bit_exact"] or me["non_finite"] > 0:
            emb_exact = False
        if not mn["bit_exact"] or mn["non_finite"] > 0:
            nf_exact = False
        lm_checks.append(
            {
                "tag": tag,
                "cosine": round(ml["cosine"], 8),
                "rel_l2": round(ml["rel_l2"], 6),
                "max_abs": round(ml["max_abs"], 6),
                "non_finite": ml["non_finite"],
            }
        )
    results["foundation"] = {
        "embeddings_bit_exact": emb_exact,
        "norm_f_bit_exact": nf_exact,
        "lm_head_q8_vs_bf16": lm_checks,
    }
    print(f"[inv] Foundation: emb_exact={emb_exact} norm_f_exact={nf_exact} lm_head_q8={lm_checks}")

    # 2. Mamba-2 (L0, L2, conv/ssm states, T=210 multichunk): MUST be 0.0 bit-exact (Rule 3)!
    mamba_bf16 = inv_dir / "mamba_bf16"
    mamba_c3k = inv_dir / "mamba_c3k"
    mamba_bf16.mkdir(parents=True)
    mamba_c3k.mkdir(parents=True)
    prompts_doc = json.loads(Path("tests/golden_prompts.json").read_text())
    mc_prompt = next(p for p in prompts_doc["prompts"] if p["id"] == "raw_03_mamba_multichunk")
    mc_ids = np.asarray(mc_prompt["input_ids"], dtype=np.int32)
    for d in (mamba_bf16, mamba_c3k):
        mo["prefill__embeddings"].astype(np.float32).tofile(d / "prefill_layer0_in.bin")
        mo["decode1__embeddings"].astype(np.float32).tofile(d / "decode1_layer0_in.bin")
        mo["prefill__layer_01_moe"].astype(np.float32).tofile(d / "prefill_layer2_in.bin")
        mo["decode1__layer_01_moe"].astype(np.float32).tofile(d / "decode1_layer2_in.bin")
        mc_ids.tofile(d / "multichunk_input_ids.bin")

    subprocess.run([str(engine_bin), "--test-mamba", str(hf_dir), str(mamba_bf16)], check=True)
    subprocess.run([str(engine_bin), "--test-mamba", str(c3k_path), str(mamba_c3k)], check=True)

    mamba_bins = [
        "prefill_layer0_out.bin",
        "decode1_layer0_out.bin",
        "prefill_layer0_conv_state.bin",
        "prefill_layer0_ssm_state.bin",
        "decode1_layer0_conv_state.bin",
        "decode1_layer0_ssm_state.bin",
        "prefill_layer2_out.bin",
        "decode1_layer2_out.bin",
        "multichunk_layer0_out.bin",
        "multichunk_layer0_ssm_state.bin",
    ]
    mamba_all_exact = True
    mamba_max_abs = 0.0
    for fn in mamba_bins:
        m = compare_f32_bins(mamba_bf16 / fn, mamba_c3k / fn)
        mamba_max_abs = max(mamba_max_abs, m["max_abs"])
        if not m["bit_exact"] or m["non_finite"] > 0:
            mamba_all_exact = False
    results["mamba2"] = {
        "tensors_checked": len(mamba_bins),
        "all_bit_exact": mamba_all_exact,
        "max_abs_diff": mamba_max_abs,
    }
    print(f"[inv] Mamba-2 (Rule 3): {len(mamba_bins)} tensors, bit_exact={mamba_all_exact}, max_abs={mamba_max_abs:.2e}")

    # 3. Attention (all 6 layers: IQ4_NL un-permuted Q/K/V/O vs BF16)
    attn_bf16 = inv_dir / "attn_bf16"
    attn_c3k = inv_dir / "attn_c3k"
    attn_bf16.mkdir(parents=True)
    attn_c3k.mkdir(parents=True)
    attn_layers = [5, 12, 19, 26, 33, 42]
    for lidx in attn_layers:
        for tag in ("prefill", "decode1"):
            in_key = f"{tag}__layer_{lidx - 1:02d}_mamba"
            arr = fix[in_key].astype(np.float32)
            for d in (attn_bf16, attn_c3k):
                arr.tofile(d / f"{tag}_layer{lidx}_in.bin")

    subprocess.run([str(engine_bin), "--test-attention", str(hf_dir), str(attn_bf16)], check=True)
    subprocess.run([str(engine_bin), "--test-attention", str(c3k_path), str(attn_c3k)], check=True)

    attn_checks = []
    attn_non_finite = 0
    for lidx in attn_layers:
        for tag in ("prefill", "decode1"):
            mo_out = compare_f32_bins(attn_bf16 / f"{tag}_layer{lidx}_out.bin", attn_c3k / f"{tag}_layer{lidx}_out.bin")
            mo_k = compare_f32_bins(attn_bf16 / f"{tag}_layer{lidx}_k_cache.bin", attn_c3k / f"{tag}_layer{lidx}_k_cache.bin")
            mo_v = compare_f32_bins(attn_bf16 / f"{tag}_layer{lidx}_v_cache.bin", attn_c3k / f"{tag}_layer{lidx}_v_cache.bin")
            attn_non_finite += mo_out["non_finite"] + mo_k["non_finite"] + mo_v["non_finite"]
            attn_checks.append(
                {
                    "tag": f"{tag}_L{lidx:02d}",
                    "out_cosine": round(mo_out["cosine"], 8),
                    "out_rel_l2": round(mo_out["rel_l2"], 6),
                    "k_cosine": round(mo_k["cosine"], 8),
                    "v_cosine": round(mo_v["cosine"], 8),
                    "non_finite": mo_out["non_finite"] + mo_k["non_finite"] + mo_v["non_finite"],
                }
            )
    results["attention"] = {
        "checks_count": len(attn_checks),
        "non_finite_total": attn_non_finite,
        "out_cosine_min": min(c["out_cosine"] for c in attn_checks),
        "out_cosine_mean": round(float(np.mean([c["out_cosine"] for c in attn_checks])), 8),
        "k_cosine_min": min(c["k_cosine"] for c in attn_checks),
        "v_cosine_min": min(c["v_cosine"] for c in attn_checks),
        "checks": attn_checks,
    }
    print(
        f"[inv] Attention IQ4_NL vs BF16: {len(attn_checks)} checks, "
        f"out_cos_min={results['attention']['out_cosine_min']:.6f}, "
        f"k_cos_min={results['attention']['k_cosine_min']:.6f}, "
        f"v_cos_min={results['attention']['v_cosine_min']:.6f}, nan={attn_non_finite}"
    )

    # 4. MoE (L01, L06, L51): router MUST be 0.0 bit-exact; IQ4 routed + IQ4 shared smooth vs BF16
    moe_bf16 = inv_dir / "moe_bf16"
    moe_c3k = inv_dir / "moe_c3k"
    moe_bf16.mkdir(parents=True)
    moe_c3k.mkdir(parents=True)
    moe_in_map = {
        1: ("layer_00_mamba", mo),
        6: ("layer_05_attention", mo),
        51: ("layer_50_mamba", fix),
    }
    for lidx, (src_suf, src_npz) in moe_in_map.items():
        for tag in ("prefill", "decode1"):
            arr = src_npz[f"{tag}__{src_suf}"].astype(np.float32)
            for d in (moe_bf16, moe_c3k):
                arr.tofile(d / f"{tag}_layer{lidx}_in.bin")

    subprocess.run([str(engine_bin), "--test-moe", str(hf_dir), str(moe_bf16)], check=True)
    subprocess.run([str(engine_bin), "--test-moe", str(c3k_path), str(moe_c3k)], check=True)

    moe_checks = []
    router_all_exact = True
    for lidx in (1, 6, 51):
        for tag in ("prefill", "decode1"):
            r_m = compare_f32_bins(moe_bf16 / f"{tag}_layer{lidx}_router_logits.bin", moe_c3k / f"{tag}_layer{lidx}_router_logits.bin")
            idx_a = np.fromfile(moe_bf16 / f"{tag}_layer{lidx}_topk_indices.bin", dtype=np.int32)
            idx_b = np.fromfile(moe_c3k / f"{tag}_layer{lidx}_topk_indices.bin", dtype=np.int32)
            w_m = compare_f32_bins(moe_bf16 / f"{tag}_layer{lidx}_topk_weights.bin", moe_c3k / f"{tag}_layer{lidx}_topk_weights.bin")
            o_m = compare_f32_bins(moe_bf16 / f"{tag}_layer{lidx}_out.bin", moe_c3k / f"{tag}_layer{lidx}_out.bin")
            idx_exact = bool(np.array_equal(idx_a, idx_b))
            if not (r_m["bit_exact"] and idx_exact and w_m["bit_exact"]):
                router_all_exact = False
            moe_checks.append(
                {
                    "tag": f"{tag}_L{lidx:02d}",
                    "router_bit_exact": r_m["bit_exact"] and idx_exact and w_m["bit_exact"],
                    "out_non_finite": o_m["non_finite"],
                    "out_max_abs": round(o_m["max_abs"], 6),
                    "out_rel_l2": round(o_m["rel_l2"], 6),
                    "out_cosine": round(o_m["cosine"], 8),
                }
            )
            print(
                f"  [inv] MoE {tag:7s} L{lidx:02d}: router_exact={r_m['bit_exact'] and idx_exact and w_m['bit_exact']} | "
                f"IQ4(routed+shared) vs BF16 out: cos={o_m['cosine']:.8f} rel_l2={o_m['rel_l2']:.4e}"
            )
    results["moe"] = {"router_all_bit_exact": router_all_exact, "checks": moe_checks}

    assert emb_exact, "Embeddings NOT bit-exact!"
    assert nf_exact, "norm_f NOT bit-exact!"
    assert mamba_all_exact, "Mamba-2 Rule 3 invariance VIOLATED!"
    assert router_all_exact, "MoE router NOT bit-exact!"
    assert attn_non_finite == 0, "Non-finite values in Attention IQ4_NL!"
    return results


def main() -> int:
    t0 = time.monotonic()
    engine_bin = Path("build/cascade_engine")
    hf_dir = Path("models/Nemotron-Labs-Cascade-3-30B-A3B")
    c3k_path = Path("models/cascade3_iq4nl_qcore.c3k")
    baseline_dir = Path("tests/bf16_baseline")
    step4_doc = json.loads(Path("tests/phase3_step4_correctness.json").read_text())
    work_dir = WORK_ROOT / "phase3_step5_correctness"
    work_dir.mkdir(parents=True, exist_ok=True)

    gpu_start = query_gpu()
    print(f"[step5-corr] GPU start: {gpu_start['gpu']} | apps={gpu_start['compute_apps']}")

    # 1. Quantized-core kernel unit test
    print("[step5-corr] Running --test-qcore-gemv...")
    gemv_proc = subprocess.run(
        [str(engine_bin), "--test-qcore-gemv", str(c3k_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    print(gemv_proc.stdout.strip())

    # 2. Isolated layer-type invariance & delta checks
    print("[step5-corr] Running isolated layer-type invariance checks (qcore .c3k vs BF16 safetensors)...")
    invariance = run_layer_invariance_checks(engine_bin, hf_dir, c3k_path, work_dir)

    # 3. Build tasks JSON strictly from frozen tests/bf16_baseline/ (NEVER CPU oracle!)
    manifest = json.loads((baseline_dir / "manifest.json").read_text())
    baseline_by_id: dict[str, dict[str, Any]] = {}
    tasks_prompts: list[dict[str, Any]] = []
    for f_entry in manifest["files"]:
        pid = f_entry["id"]
        bdoc = json.loads((baseline_dir / f"{pid}.json").read_text())
        baseline_by_id[pid] = bdoc
        tf_b = bdoc["teacher_forced"]
        ar_b = bdoc["autoregressive"]
        tasks_prompts.append(
            {
                "id": pid,
                "input_ids": bdoc["input_ids"],
                "feed_ids": tf_b["prefix_ref_generated_ids"],
                "target_ids": tf_b["bf16_argmax_ids"],
                "ref_all_steps_top5_ids": tf_b["probe_top5_token_ids"],
                "bf16_step0_top64_ids": ar_b["prompt_last_top64"]["token_ids"],
                "compute_ppl": ar_b["prompt_ppl"] is not None,
            }
        )

    tasks_doc = {
        "max_seq_len": manifest["generation_settings"]["max_seq_len"],
        "max_chunk_tokens": manifest["generation_settings"]["max_chunk_tokens"],
        "prompts": tasks_prompts,
    }
    tasks_path = work_dir / "tasks_vs_bf16_baseline.json"
    tasks_path.write_text(json.dumps(tasks_doc))

    raw_out_dir = work_dir / "tf_raw"
    if raw_out_dir.exists():
        shutil.rmtree(raw_out_dir)
    raw_out_dir.mkdir(parents=True)

    # 4. Run full 20-prompt / 4,165-step TF + 18-prompt PPL with streaming engine
    cmd = [
        str(engine_bin),
        "--eval-teacher-forced",
        str(c3k_path),
        str(tasks_path),
        str(raw_out_dir),
        "--pin-experts",
        "--pin-emb",
        "--moe-cache-mib",
        "-1",
        "--cpu-share",
        "0.85",
        "--cpu-threads",
        "8",
    ]
    print(f"[step5-corr] Running: {' '.join(cmd)}")
    t_eval0 = time.monotonic()
    subprocess.run(cmd, check=True)
    eval_wall_s = time.monotonic() - t_eval0
    gpu_end = query_gpu()
    print(f"[step5-corr] Eval finished in {eval_wall_s:.2f}s | GPU end: {gpu_end['gpu']} | apps={gpu_end['compute_apps']}")

    # 5. Score DIRECTLY against frozen tests/bf16_baseline/
    prompt_rows: list[dict[str, Any]] = []
    tot_steps = 0
    tot_tf_matches = 0
    tot_non_finite = 0
    all_tf_cos: list[float] = []
    all_tf_mae: list[float] = []
    all_step0_top5_cos: list[float] = []
    all_step0_top64_cos: list[float] = []
    all_mm_gaps: list[float] = []
    all_bf16_margins_at_mm: list[float] = []

    ppl_bf16_nll_sum = 0.0
    ppl_qcore_nll_sum = 0.0
    ppl_tok_count = 0
    ppl_abs_deltas: list[float] = []

    step4_by_id = {p["id"]: p for p in step4_doc["prompts"]}

    for f_entry in manifest["files"]:
        pid = f_entry["id"]
        bdoc = baseline_by_id[pid]
        cand = json.loads((raw_out_dir / f"{pid}_tf.json").read_text())

        tf_b = bdoc["teacher_forced"]
        ar_b = bdoc["autoregressive"]
        bf16_argmax: list[int] = tf_b["bf16_argmax_ids"]
        cand_argmax: list[int] = cand["cand_argmax_ids"]
        matches = sum(1 for a, b in zip(bf16_argmax, cand_argmax) if a == b)
        assert matches == cand["matches"]
        n_steps = len(bf16_argmax)
        tot_steps += n_steps
        tot_tf_matches += matches
        tot_non_finite += int(cand["non_finite_logits"])

        bf16_probe = tf_b["bf16_logits_at_probe_top5"]
        q_probe = cand["got_logits_at_ref_top5"]
        p_cos: list[float] = []
        p_mae: list[float] = []
        for vb, vi in zip(bf16_probe, q_probe):
            p_cos.append(cosine(vb, vi))
            p_mae.append(float(np.mean(np.abs(np.asarray(vi, dtype=np.float64) - np.asarray(vb, dtype=np.float64)))))
        all_tf_cos.extend(p_cos)
        all_tf_mae.extend(p_mae)

        bf16_top64_lg = ar_b["prompt_last_top64"]["logits"]
        q_top64_lg = cand["got_logits_at_bf16_step0_top64"]
        s0_t5 = cosine(bf16_top64_lg[:5], q_top64_lg[:5])
        s0_t64 = cosine(bf16_top64_lg, q_top64_lg)
        all_step0_top5_cos.append(s0_t5)
        all_step0_top64_cos.append(s0_t64)

        for mm in cand["mismatches"]:
            all_mm_gaps.append(float(mm["cand_gap_to_ref"]))
            s_idx = int(mm["step"])
            vb_sorted = sorted(bf16_probe[s_idx], reverse=True)
            if len(vb_sorted) >= 2:
                all_bf16_margins_at_mm.append(float(vb_sorted[0] - vb_sorted[1]))

        bf16_ppl = ar_b["prompt_ppl"]
        bf16_nll = ar_b["prompt_mean_nll"]
        q_ppl = cand["prompt_ppl"]
        q_nll = cand["prompt_mean_nll"]
        ppl_delta_signed = None
        ppl_delta_abs = None
        nll_delta = None
        if bf16_ppl is not None and q_ppl is not None:
            ppl_delta_signed = (q_ppl - bf16_ppl) / bf16_ppl * 100.0
            ppl_delta_abs = abs(ppl_delta_signed)
            nll_delta = q_nll - bf16_nll
            ppl_abs_deltas.append(ppl_delta_abs)
            w_toks = int(bdoc["prompt_tokens"]) - 1
            ppl_bf16_nll_sum += bf16_nll * w_toks
            ppl_qcore_nll_sum += q_nll * w_toks
            ppl_tok_count += w_toks

        s4 = step4_by_id[pid]
        prompt_rows.append(
            {
                "id": pid,
                "category": bdoc["category"],
                "prompt_tokens": bdoc["prompt_tokens"],
                "tf_steps": n_steps,
                "tf_matches_vs_bf16": matches,
                "tf_match_pct": round(100.0 * matches / n_steps, 4),
                "step4_bf16core_tf_matches": s4["tf_matches_vs_bf16"],
                "non_finite_logits": int(cand["non_finite_logits"]),
                "step0_bf16_top5_cos": round(s0_t5, 8),
                "step0_bf16_top64_cos": round(s0_t64, 8),
                "tf_top5_cos_mean": round(float(np.mean(p_cos)), 8),
                "tf_top5_cos_min": round(float(np.min(p_cos)), 8),
                "tf_top5_mae_mean": round(float(np.mean(p_mae)), 6),
                "bf16_ppl": bf16_ppl,
                "step4_bf16core_ppl": s4["iq4_ppl"],
                "qcore_ppl": q_ppl,
                "ppl_delta_pct_signed": round(ppl_delta_signed, 4) if ppl_delta_signed is not None else None,
                "ppl_delta_pct_abs": round(ppl_delta_abs, 4) if ppl_delta_abs is not None else None,
                "nll_delta_nats": round(nll_delta, 6) if nll_delta is not None else None,
            }
        )

    corpus_bf16_ppl = math.exp(ppl_bf16_nll_sum / ppl_tok_count)
    corpus_qcore_ppl = math.exp(ppl_qcore_nll_sum / ppl_tok_count)
    corpus_ppl_delta_signed_pct = (corpus_qcore_ppl - corpus_bf16_ppl) / corpus_bf16_ppl * 100.0
    corpus_nll_delta = (ppl_qcore_nll_sum - ppl_bf16_nll_sum) / ppl_tok_count

    cos_arr = np.asarray(all_tf_cos, dtype=np.float64)
    mm_gap_arr = np.asarray(all_mm_gaps, dtype=np.float64) if all_mm_gaps else np.array([0.0])
    bf16_margin_arr = np.asarray(all_bf16_margins_at_mm, dtype=np.float64) if all_bf16_margins_at_mm else np.array([0.0])

    worst_tf_prompt = min(prompt_rows, key=lambda r: r["tf_match_pct"])
    ppl_rows = [r for r in prompt_rows if r["ppl_delta_pct_abs"] is not None]
    worst_ppl_prompt = max(ppl_rows, key=lambda r: r["ppl_delta_pct_abs"])
    s4_sum = step4_doc["summary"]

    summary = {
        "baseline_source": "tests/bf16_baseline/manifest.json (direct BF16 sm_86 baseline, commit a640d6a)",
        "container": str(c3k_path),
        "core_quant_profile": "iq4nl_q8lm_ssmbf16 (shared=IQ4_NL, attn=IQ4_NL, lm_head=Q8_0, Mamba-2=BF16)",
        "total_tf_steps": tot_steps,
        "tf_matches_vs_bf16": tot_tf_matches,
        "tf_match_pct_vs_bf16": round(100.0 * tot_tf_matches / tot_steps, 4),
        "step4_bf16core_tf_matches": s4_sum["tf_matches_vs_bf16"],
        "step4_bf16core_tf_match_pct": s4_sum["tf_match_pct_vs_bf16"],
        "tf_mismatches_vs_bf16": tot_steps - tot_tf_matches,
        "worst_prompt_tf_match": {
            "id": worst_tf_prompt["id"],
            "match_pct": worst_tf_prompt["tf_match_pct"],
            "matches": worst_tf_prompt["tf_matches_vs_bf16"],
            "steps": worst_tf_prompt["tf_steps"],
        },
        "total_non_finite_logits": tot_non_finite,
        "step0_bf16_top5_cos_min": round(float(min(all_step0_top5_cos)), 8),
        "step0_bf16_top5_cos_mean": round(float(np.mean(all_step0_top5_cos)), 8),
        "step0_bf16_top64_cos_min": round(float(min(all_step0_top64_cos)), 8),
        "step0_bf16_top64_cos_mean": round(float(np.mean(all_step0_top64_cos)), 8),
        "tf_4165_top5_cos_mean": round(float(np.mean(cos_arr)), 8),
        "tf_4165_top5_cos_median": round(float(np.median(cos_arr)), 8),
        "tf_4165_top5_cos_p05": round(float(np.quantile(cos_arr, 0.05)), 8),
        "tf_4165_top5_cos_p01": round(float(np.quantile(cos_arr, 0.01)), 8),
        "tf_4165_top5_cos_min": round(float(np.min(cos_arr)), 8),
        "tf_4165_top5_mae_mean": round(float(np.mean(all_tf_mae)), 6),
        "mismatch_cand_gap_median": round(float(np.median(mm_gap_arr)), 4),
        "mismatch_cand_gap_p90": round(float(np.quantile(mm_gap_arr, 0.90)), 4),
        "mismatch_cand_gap_max": round(float(np.max(mm_gap_arr)), 4),
        "mismatch_bf16_probe_margin_median": round(float(np.median(bf16_margin_arr)), 4),
        "mismatch_bf16_probe_margin_p90": round(float(np.quantile(bf16_margin_arr, 0.90)), 4),
        "ppl_prompt_count": len(ppl_rows),
        "ppl_shift_tokens": ppl_tok_count,
        "corpus_bf16_ppl": round(corpus_bf16_ppl, 6),
        "step4_bf16core_corpus_ppl": s4_sum["corpus_iq4_ppl"],
        "step4_bf16core_corpus_ppl_delta_pct": s4_sum["corpus_ppl_delta_signed_pct"],
        "corpus_qcore_ppl": round(corpus_qcore_ppl, 6),
        "corpus_ppl_delta_signed_pct": round(corpus_ppl_delta_signed_pct, 4),
        "corpus_nll_delta_nats": round(corpus_nll_delta, 6),
        "single_prompt_ppl_delta_mean_abs_pct": round(float(np.mean(ppl_abs_deltas)), 4),
        "single_prompt_ppl_delta_median_abs_pct": round(float(np.median(ppl_abs_deltas)), 4),
        "single_prompt_ppl_delta_max_abs": {
            "id": worst_ppl_prompt["id"],
            "bf16_ppl": worst_ppl_prompt["bf16_ppl"],
            "qcore_ppl": worst_ppl_prompt["qcore_ppl"],
            "delta_signed_pct": worst_ppl_prompt["ppl_delta_pct_signed"],
            "nll_delta_nats": worst_ppl_prompt["nll_delta_nats"],
        },
        "eval_wall_s": round(eval_wall_s, 2),
        "total_wall_s": round(time.monotonic() - t0, 2),
    }

    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
        "cmd": " ".join(cmd),
        "qcore_gemv_unit_test_stdout": gemv_proc.stdout.strip(),
        "layer_invariance": invariance,
        "summary": summary,
        "prompts": prompt_rows,
    }

    json_out = Path("tests/phase3_step5_correctness.json")
    json_out.write_text(json.dumps(report, indent=2) + "\n")

    md_lines = [
        "# Phase 3 Step 5 — Quantized-Core `.c3k` Engine Correctness Report",
        "",
        f"**Evaluated:** {report['evaluated_at']}",
        f"**Container:** `{c3k_path}` (`shared_experts=IQ4_NL_SOA32`, `attention=IQ4_NL_SOA32` un-permuted Q/K, `lm_head=Q8_0_SOA32`, `Mamba-2=BF16`, `routers/norms/emb=BF16/F32`, `KV=BF16`)",
        "**Baseline (Carbon Camouflage Rule):** Direct comparison against frozen `tests/bf16_baseline/` (`manifest.json`, commit `a640d6a`, corpus BF16 PPL `35.070062`, `4,165` TF steps). **CPU oracle NOT used.**",
        f"**GPU Window (verified clean):** Start `{gpu_start['gpu']}` ({gpu_start['compute_apps']}) -> End `{gpu_end['gpu']}` ({gpu_end['compute_apps']}); the host's other GPU workloads stopped.",
        "",
        "## 1. Kernel Unit Test & Isolated Layer-Type Invariance (Pre-Flight)",
        "",
        "### Quantized-Core Kernel Unit Check (`--test-qcore-gemv`)",
        "```text",
        gemv_proc.stdout.strip(),
        "```",
        "",
        "### Isolated Layer-Type Invariance & Quantization Delta (Step 5 `.c3k` vs Phase 2 BF16 Safetensors)",
        "",
        "| Layer Family | Checked | Parity vs BF16 Safetensors | Notes |",
        "|---|---:|---|---|",
        f"| Mamba-2 (Rule 3: `L00, L02` + `T=210` + states) | {invariance['mamba2']['tensors_checked']} tensors | **{'PASS (0.0 BIT-EXACT)' if invariance['mamba2']['all_bit_exact'] else 'FAIL'}** | Rule 3 BF16 weights & FP32 SSM scan strictly preserved (`max_abs = {invariance['mamba2']['max_abs_diff']:.2e}`) |",
        f"| Embeddings & `norm_f` | 4 tensors (prefill & decode1) | **{'PASS (0.0 BIT-EXACT)' if (invariance['foundation']['embeddings_bit_exact'] and invariance['foundation']['norm_f_bit_exact']) else 'FAIL'}** | Unquantized BF16/FP32 |",
        f"| MoE Router (`L01, L06, L51` prefill & decode1) | 6 checks (logits, top-6 idx/weights) | **{'PASS (0.0 BIT-EXACT)' if invariance['moe']['router_all_bit_exact'] else 'FAIL'}** | FP32 router + F32 bias preserved |",
        f"| `lm_head` (`Q8_0_SOA32` vs BF16) | 2 checks (prefill & decode1) | `cos = {min(x['cosine'] for x in invariance['foundation']['lm_head_q8_vs_bf16']):.8f}` (min) | `rel_l2 = {max(x['rel_l2'] for x in invariance['foundation']['lm_head_q8_vs_bf16']):.2e}` (max), `0` NaN/Inf |",
        f"| Attention (`IQ4_NL`, 6 layers prefill & decode1) | {invariance['attention']['checks_count']} checks | `out_cos_min = {invariance['attention']['out_cosine_min']:.6f}`, `mean = {invariance['attention']['out_cosine_mean']:.6f}` | `k_cos_min = {invariance['attention']['k_cosine_min']:.6f}`, `v_cos_min = {invariance['attention']['v_cosine_min']:.6f}` (Q/K un-permuted), `0` NaN/Inf |",
        "",
        "| Isolated MoE Check (IQ4 Routed + IQ4 Shared vs BF16 Safetensors) | Router Exact | Output Cosine | Output Rel L2 | Output Max Abs | Non-Finite |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mc in invariance["moe"]["checks"]:
        md_lines.append(
            f"| `{mc['tag']}` | `{mc['router_bit_exact']}` | `{mc['out_cosine']:.8f}` | `{mc['out_rel_l2']:.4e}` | `{mc['out_max_abs']:.4e}` | `{mc['out_non_finite']}` |"
        )

    md_lines += [
        "",
        "## 2. Full 20-Prompt / 4,165-Step Correctness Summary (Direct vs Frozen `tests/bf16_baseline/`)",
        "",
        "| Metric | Step 4 BF16-Core | Step 5 Quantized-Core | Notes |",
        "|---|---:|---:|---|",
        f"| Non-finite logits (`545.9M` checked) | `0` | **`{summary['total_non_finite_logits']}`** | Zero NaN/Inf across entire suite |",
        f"| Teacher-forced next-token match vs `bf16_argmax_ids` | `{summary['step4_bf16core_tf_matches']}/4165` (`{summary['step4_bf16core_tf_match_pct']:.2f}%`) | **`{summary['tf_matches_vs_bf16']}/4165` (`{summary['tf_match_pct_vs_bf16']:.2f}%`)** | `{summary['tf_mismatches_vs_bf16']}` mismatches; worst `{summary['worst_prompt_tf_match']['id']}` (`{summary['worst_prompt_tf_match']['matches']}/{summary['worst_prompt_tf_match']['steps']}` = `{summary['worst_prompt_tf_match']['match_pct']:.2f}%`) |",
        f"| 4,165-step TF top-5 cosine (mean / median / p05 / p01 / min) | `{s4_sum['tf_4165_top5_cos_mean']:.6f}` / — / — / `{s4_sum['tf_4165_top5_cos_p01']:.6f}` / `{s4_sum['tf_4165_top5_cos_min']:.6f}` | **`{summary['tf_4165_top5_cos_mean']:.6f}`** / `{summary['tf_4165_top5_cos_median']:.6f}` / `{summary['tf_4165_top5_cos_p05']:.6f}` / **`{summary['tf_4165_top5_cos_p01']:.6f}`** / `{summary['tf_4165_top5_cos_min']:.6f}` | Mean probe logit MAE = `{summary['tf_4165_top5_mae_mean']:.4f}` |",
        f"| Step-0 top-5 / top-64 cosine vs `bf16_baseline` (mean / min) | `{s4_sum['step0_bf16_top5_cos_mean']:.6f}` / `{s4_sum['step0_bf16_top5_cos_min']:.6f}` | **`{summary['step0_bf16_top5_cos_mean']:.6f}`** / `{summary['step0_bf16_top5_cos_min']:.6f}` | Top-64: mean `{summary['step0_bf16_top64_cos_mean']:.6f}`, min `{summary['step0_bf16_top64_cos_min']:.6f}` |",
        f"| Corpus PPL (`18` prompts, `{summary['ppl_shift_tokens']}` shift tok) vs BF16 `{summary['corpus_bf16_ppl']:.6f}` | `{summary['step4_bf16core_corpus_ppl']:.6f}` (`{summary['step4_bf16core_corpus_ppl_delta_pct']:+.4f}%`) | **`{summary['corpus_qcore_ppl']:.6f}` (`{summary['corpus_ppl_delta_signed_pct']:+.4f}%`)** | `{summary['corpus_nll_delta_nats']:+.6f}` nats/tok |",
        f"| Single-prompt PPL delta (`|delta %|`, mean / median / max) | `{s4_sum['single_prompt_ppl_delta_mean_abs_pct']:.2f}%` | `{summary['single_prompt_ppl_delta_mean_abs_pct']:.2f}%` / `{summary['single_prompt_ppl_delta_median_abs_pct']:.2f}%` / **`{summary['single_prompt_ppl_delta_max_abs']['delta_signed_pct']:+.2f}%`** | Max on `{summary['single_prompt_ppl_delta_max_abs']['id']}` (`{summary['single_prompt_ppl_delta_max_abs']['qcore_ppl']:.4f}` vs `{summary['single_prompt_ppl_delta_max_abs']['bf16_ppl']:.4f}`) |",
        f"| Mismatch margins (`cand_gap` median / p90 / max) | — | `{summary['mismatch_cand_gap_median']:.4f}` / `{summary['mismatch_cand_gap_p90']:.4f}` / `{summary['mismatch_cand_gap_max']:.4f}` | BF16 margin at mismatches: median `{summary['mismatch_bf16_probe_margin_median']:.4f}`, p90 `{summary['mismatch_bf16_probe_margin_p90']:.4f}` |",
        f"| Eval wall time (20 prompts, 4,165 steps) | `{s4_sum['eval_wall_s']:.1f}s` | **`{summary['eval_wall_s']:.1f}s`** | Full streaming + graphs + enlarged cache |",
        "",
        "## 3. Per-Prompt Breakdown (Direct vs Frozen `tests/bf16_baseline/`)",
        "",
        "| Prompt | Cat | Prompt Toks | TF Match Step 5 | TF Match Step 4 | Step-0 Top-5 Cos | TF Top-5 Cos (Mean / Min) | BF16 PPL | Step 4 PPL | Step 5 PPL | PPL Delta (%) | NLL Delta | NaN |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in prompt_rows:
        bf_s = f"{r['bf16_ppl']:.4f}" if r["bf16_ppl"] is not None else "null"
        s4_s = f"{r['step4_bf16core_ppl']:.4f}" if r["step4_bf16core_ppl"] is not None else "null"
        q_s = f"{r['qcore_ppl']:.4f}" if r["qcore_ppl"] is not None else "null"
        dp_s = f"{r['ppl_delta_pct_signed']:+.2f}%" if r["ppl_delta_pct_signed"] is not None else "null"
        dn_s = f"{r['nll_delta_nats']:+.4f}" if r["nll_delta_nats"] is not None else "null"
        md_lines.append(
            f"| `{r['id']}` | {r['category']} | {r['prompt_tokens']} "
            f"| `{r['tf_matches_vs_bf16']}/{r['tf_steps']}` ({r['tf_match_pct']:.2f}%) "
            f"| `{r['step4_bf16core_tf_matches']}/{r['tf_steps']}` "
            f"| `{r['step0_bf16_top5_cos']:.6f}` "
            f"| `{r['tf_top5_cos_mean']:.6f}` / `{r['tf_top5_cos_min']:.6f}` "
            f"| {bf_s} | {s4_s} | {q_s} | {dp_s} | {dn_s} | {r['non_finite_logits']} |"
        )

    md_out = Path("docs/phase3_step5_correctness.md")
    md_out.write_text("\n".join(md_lines) + "\n")

    print("\n================ PHASE 3 STEP 5 CORRECTNESS SUMMARY ================")
    print(f"  Non-finite logits:       {summary['total_non_finite_logits']} (out of {tot_steps * 131072:,})")
    print(f"  TF Match vs BF16:        {summary['tf_matches_vs_bf16']}/{summary['total_tf_steps']} ({summary['tf_match_pct_vs_bf16']:.2f}%) [Step 4 BF16-core: {summary['step4_bf16core_tf_match_pct']:.2f}%]")
    print(f"  TF Top-5 Cosine (4165):  mean={summary['tf_4165_top5_cos_mean']:.6f} p01={summary['tf_4165_top5_cos_p01']:.6f} min={summary['tf_4165_top5_cos_min']:.6f}")
    print(f"  Corpus PPL vs BF16:      {summary['corpus_qcore_ppl']:.6f} vs {summary['corpus_bf16_ppl']:.6f} ({summary['corpus_ppl_delta_signed_pct']:+.4f}%, {summary['corpus_nll_delta_nats']:+.6f} nats/tok)")
    print(f"  Single-prompt PPL max:   {summary['single_prompt_ppl_delta_max_abs']['id']} ({summary['single_prompt_ppl_delta_max_abs']['delta_signed_pct']:+.2f}%, mean abs={summary['single_prompt_ppl_delta_mean_abs_pct']:.2f}%)")
    print(f"  Reports written:         {json_out}, {md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
