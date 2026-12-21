#!/usr/bin/env python3
"""
Tinker Slice C (Expanded Prefill Program) — Step 3 Clean Validation Runner.
Runs against frozen tests/bf16_baseline/ (Camouflage Rule in force):
  1. unit  : IQ4 GEMV, qcore GEMV, FA2 TC prefill, Mamba-2 TC scan gate (23/23), span-eq
  2. corr  : §4.2 full 20-prompt / 4,165-step TF + 18-prompt corpus PPL vs tests/bf16_baseline/
  3. ssm   : M1 4k equivalence + M2a 128k+4096 SSM drift spot-check (--skip-256k)
  4. kv    : 128k & 256k K1 KV canary/readback + full 10/10 K2 passkeys
  5. bench : Clean-window prefill & decode matrix at 4k / 32k / 128k / 256k (bg=1 default)
  6. cupti : Post-optimization 128k CUPTI profile (before vs after audit comparison)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# Scratch directories for prompts and raw run outputs: repo-relative by
# default (<repo>/work/...), overridable via SLUICE_WORK_DIR /
# SLUICE_BENCH_PROMPTS_DIR / SLUICE_PHASE1_PROMPTS_DIR (docs/DEVELOPMENT.md).
WORK_ROOT = Path(os.environ.get("SLUICE_WORK_DIR", Path(__file__).resolve().parents[2] / "work"))
BENCH_PROMPTS_DIR = Path(os.environ.get("SLUICE_BENCH_PROMPTS_DIR", WORK_ROOT / "phase3_bench_prompts"))


ROOT = Path("/home/user/Projects/cascade-sm86")
ENGINE_BIN = ROOT / "build_tinker/cascade_engine"
C3K_PATH = ROOT / "models/cascade3_iq4nl_qcore_mambaq8.c3k"
BASELINE_DIR = ROOT / "tests/bf16_baseline"
PROMPT_DIR = BENCH_PROMPTS_DIR
GATE3_DIR = WORK_ROOT / "phase3_gate3"
WORK_DIR = WORK_ROOT / "sliceC_val"
OUT_DIR = ROOT / "bench/tinker"


def env_cuda() -> dict[str, str]:
    env = os.environ.copy()
    cuda_libs = "/opt/cuda/targets/x86_64-linux/lib:/opt/cuda/lib64"
    env["LD_LIBRARY_PATH"] = f"{cuda_libs}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    return env


def query_gpu() -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks.mem",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    return {"gpu": out, "compute_apps": [a.strip() for a in apps.splitlines() if a.strip()]}


def cosine(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def read_rss_mib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def query_gpu_mem_mib(pid: int) -> tuple[int, int]:
    tot = 0
    proc = 0
    try:
        t = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
        ).strip()
        tot = int(t.splitlines()[0].strip())
    except Exception:
        pass
    try:
        a = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], text=True
        ).strip()
        for line in a.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and int(parts[0]) == pid:
                proc = int(parts[1])
    except Exception:
        pass
    return tot, proc


def run_monitored(label: str, cmd: list[str], out_json: Path) -> dict[str, Any]:
    if out_json.exists():
        out_json.unlink()
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, env=env_cuda(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    peak_tot = 0
    peak_proc = 0
    peak_rss = 0.0
    while p.poll() is None:
        gt, gp = query_gpu_mem_mib(p.pid)
        rr = read_rss_mib(p.pid)
        if gt > peak_tot:
            peak_tot = gt
        if gp > peak_proc:
            peak_proc = gp
        if rr > peak_rss:
            peak_rss = rr
        time.sleep(0.25)
    out, _ = p.communicate()
    wall = time.monotonic() - t0
    if p.returncode != 0:
        print(f"[sliceC:{label}] FAILED rc={p.returncode}:\n{out}", flush=True)
        raise RuntimeError(f"{label} failed with rc={p.returncode}")
    d = json.loads(out_json.read_text())
    d["peak_gpu_total_mib"] = peak_tot
    d["peak_gpu_proc_mib"] = peak_proc
    d["peak_rss_mib"] = round(peak_rss, 1)
    d["wall_s"] = round(wall, 2)
    print(
        f"  [{label:16s}] pf={d['prefill_tps']:7.1f} t/s ({d['prefill_s']:6.2f}s) | "
        f"dec={d['decode_tps']:6.2f} t/s ({d['ms_per_tok']:5.2f} ms) | "
        f"slots={d['cache_slots']:3d} hit={d['hit_rate_pct']:5.2f}% bg_p={d['bg_promotions']:3d} | "
        f"vram={peak_tot} MiB rss={peak_rss:.0f} MiB",
        flush=True,
    )
    return d


def stage_unit() -> int:
    t0 = time.monotonic()
    gpu_start = query_gpu()
    checks = [
        ("iq4_gemv", [str(ENGINE_BIN), "--test-iq4-gemv", str(C3K_PATH)]),
        ("qcore_gemv", [str(ENGINE_BIN), "--test-qcore-gemv", str(C3K_PATH)]),
        ("fa2_prefill", [str(ENGINE_BIN), "--test-fa2-prefill"]),
        ("mamba_scan_gate", [str(ENGINE_BIN), "--test-mamba-scan-gate", str(C3K_PATH)]),
        ("span_eq", [str(ENGINE_BIN), "--test-span-eq", str(C3K_PATH)]),
    ]
    results = {}
    all_ok = True
    for name, cmd in checks:
        print(f"[sliceC:unit] Running {name}...", flush=True)
        r = subprocess.run(cmd, env=env_cuda(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        ok = r.returncode == 0
        all_ok = all_ok and ok
        tail = "\n".join(r.stdout.strip().splitlines()[-8:])
        results[name] = {"cmd": " ".join(cmd), "rc": r.returncode, "pass": ok, "stdout": r.stdout}
        print(f"[sliceC:unit] {name}: {'PASS' if ok else 'FAIL'}\n{tail}\n", flush=True)
    doc = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.monotonic() - t0, 2),
        "gpu_start": gpu_start,
        "gpu_end": query_gpu(),
        "all_pass": all_ok,
        "checks": {k: {"cmd": v["cmd"], "rc": v["rc"], "pass": v["pass"], "tail": v["stdout"].strip().splitlines()[-6:]} for k, v in results.items()},
    }
    (OUT_DIR / "sliceC_unit.json").write_text(json.dumps(doc, indent=2) + "\n")
    return 0 if all_ok else 1


def stage_corr() -> int:
    t0 = time.monotonic()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    gpu_start = query_gpu()
    manifest = json.loads((BASELINE_DIR / "manifest.json").read_text())
    baseline_by_id: dict[str, Any] = {}
    tasks_prompts = []
    for f_entry in manifest["files"]:
        pid = f_entry["id"]
        bdoc = json.loads((BASELINE_DIR / f"{pid}.json").read_text())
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
    tasks_path = WORK_DIR / "tasks_vs_bf16_baseline.json"
    tasks_path.write_text(
        json.dumps(
            {
                "max_seq_len": manifest["generation_settings"]["max_seq_len"],
                "max_chunk_tokens": manifest["generation_settings"]["max_chunk_tokens"],
                "prompts": tasks_prompts,
            }
        )
    )
    raw_dir = WORK_DIR / "tf_raw"
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(parents=True)

    cmd = [
        str(ENGINE_BIN),
        "--eval-teacher-forced",
        str(C3K_PATH),
        str(tasks_path),
        str(raw_dir),
        "--pin-experts",
        "--pin-emb",
        "--moe-cache-mib", "-1",
        "--cpu-share", "1.0",
        "--cpu-threads", "8",
    ]
    print(f"[sliceC:corr] Running: {' '.join(cmd)}", flush=True)
    te0 = time.monotonic()
    subprocess.run(cmd, env=env_cuda(), check=True)
    eval_wall_s = time.monotonic() - te0
    gpu_end = query_gpu()

    prompt_rows = []
    tot_steps = tot_matches = tot_nf = ppl_toks = 0
    all_tf_cos: list[float] = []
    all_step0_t5: list[float] = []
    all_step0_t64: list[float] = []
    ppl_bf16_nll = ppl_cand_nll = 0.0
    ppl_abs_deltas: list[float] = []

    for f_entry in manifest["files"]:
        pid = f_entry["id"]
        bdoc = baseline_by_id[pid]
        cand = json.loads((raw_dir / f"{pid}_tf.json").read_text())
        tf_b = bdoc["teacher_forced"]
        ar_b = bdoc["autoregressive"]
        bf16_argmax = tf_b["bf16_argmax_ids"]
        cand_argmax = cand["cand_argmax_ids"]
        matches = sum(1 for a, b in zip(bf16_argmax, cand_argmax) if a == b)
        n_steps = len(bf16_argmax)
        tot_steps += n_steps
        tot_matches += matches
        tot_nf += int(cand["non_finite_logits"])

        p_cos = [cosine(vb, vi) for vb, vi in zip(tf_b["bf16_logits_at_probe_top5"], cand["got_logits_at_ref_top5"])]
        all_tf_cos.extend(p_cos)

        bf16_t64 = ar_b["prompt_last_top64"]["logits"]
        q_t64 = cand["got_logits_at_bf16_step0_top64"]
        s0_t5 = cosine(bf16_t64[:5], q_t64[:5])
        s0_t64 = cosine(bf16_t64, q_t64)
        all_step0_t5.append(s0_t5)
        all_step0_t64.append(s0_t64)

        bf16_ppl = ar_b["prompt_ppl"]
        q_ppl = cand["prompt_ppl"]
        ppl_delta_signed = None
        if bf16_ppl is not None and q_ppl is not None:
            ppl_delta_signed = (q_ppl - bf16_ppl) / bf16_ppl * 100.0
            ppl_abs_deltas.append(abs(ppl_delta_signed))
            w_toks = int(bdoc["prompt_tokens"]) - 1
            ppl_bf16_nll += float(ar_b["prompt_mean_nll"]) * w_toks
            ppl_cand_nll += float(cand["prompt_mean_nll"]) * w_toks
            ppl_toks += w_toks

        prompt_rows.append(
            {
                "id": pid,
                "category": bdoc["category"],
                "prompt_tokens": bdoc["prompt_tokens"],
                "tf_steps": n_steps,
                "tf_matches": matches,
                "tf_match_pct": round(100.0 * matches / n_steps, 4),
                "non_finite_logits": int(cand["non_finite_logits"]),
                "step0_top5_cos": round(s0_t5, 8),
                "step0_top64_cos": round(s0_t64, 8),
                "tf_top5_cos_mean": round(float(np.mean(p_cos)), 8),
                "bf16_ppl": bf16_ppl,
                "cand_ppl": q_ppl,
                "ppl_delta_signed_pct": round(ppl_delta_signed, 4) if ppl_delta_signed is not None else None,
            }
        )

    corpus_bf16_ppl = math.exp(ppl_bf16_nll / ppl_toks)
    corpus_cand_ppl = math.exp(ppl_cand_nll / ppl_toks)
    corpus_delta_pct = (corpus_cand_ppl - corpus_bf16_ppl) / corpus_bf16_ppl * 100.0
    cos_arr = np.asarray(all_tf_cos, dtype=np.float64)

    checks = {
        "non_finite_zero": tot_nf == 0,
        "tf_match_ge_95pct": (100.0 * tot_matches / tot_steps) >= 95.0,
        "tf_top5_cos_mean_ge_09990": float(np.mean(cos_arr)) >= 0.9990,
        "tf_top5_cos_p01_ge_09940": float(np.quantile(cos_arr, 0.01)) >= 0.9940,
        "step0_top5_cos_mean_ge_09995": float(np.mean(all_step0_t5)) >= 0.9995,
        "step0_top64_cos_mean_ge_09985": float(np.mean(all_step0_t64)) >= 0.9985,
        "corpus_ppl_abs_delta_le_1pct": abs(corpus_delta_pct) <= 1.0,
    }
    all_pass = all(checks.values())
    summary = {
        "container": str(C3K_PATH),
        "cmd": " ".join(cmd),
        "total_tf_steps": tot_steps,
        "tf_matches": tot_matches,
        "tf_match_pct": round(100.0 * tot_matches / tot_steps, 4),
        "total_non_finite_logits": tot_nf,
        "total_logits_checked": tot_steps * 131072,
        "step0_top5_cos_mean": round(float(np.mean(all_step0_t5)), 8),
        "step0_top5_cos_min": round(float(min(all_step0_t5)), 8),
        "step0_top64_cos_mean": round(float(np.mean(all_step0_t64)), 8),
        "step0_top64_cos_min": round(float(min(all_step0_t64)), 8),
        "tf_4165_top5_cos_mean": round(float(np.mean(cos_arr)), 8),
        "tf_4165_top5_cos_median": round(float(np.median(cos_arr)), 8),
        "tf_4165_top5_cos_p01": round(float(np.quantile(cos_arr, 0.01)), 8),
        "tf_4165_top5_cos_min": round(float(np.min(cos_arr)), 8),
        "corpus_bf16_ppl": round(corpus_bf16_ppl, 6),
        "corpus_cand_ppl": round(corpus_cand_ppl, 6),
        "corpus_ppl_delta_signed_pct": round(corpus_delta_pct, 4),
        "single_prompt_ppl_mean_abs_pct": round(float(np.mean(ppl_abs_deltas)), 4),
        "eval_wall_s": round(eval_wall_s, 2),
        "total_wall_s": round(time.monotonic() - t0, 2),
        "checks": checks,
        "all_pass": all_pass,
    }
    out_p = OUT_DIR / "sliceC_correctness.json"
    out_p.write_text(
        json.dumps(
            {
                "evaluated_at": datetime.now(timezone.utc).isoformat(),
                "gpu_start": gpu_start,
                "gpu_end": gpu_end,
                "summary": summary,
                "prompts": prompt_rows,
            },
            indent=2,
        )
        + "\n"
    )
    print("\n================ SLICE C (§4.2) CORRECTNESS SUMMARY ================", flush=True)
    print(f"  Non-finite logits:       {tot_nf} / {tot_steps * 131072:,}", flush=True)
    print(f"  TF Match vs BF16:        {tot_matches}/{tot_steps} ({summary['tf_match_pct']:.2f}%)", flush=True)
    print(f"  TF Top-5 Cosine (4165):  mean={summary['tf_4165_top5_cos_mean']:.6f} p01={summary['tf_4165_top5_cos_p01']:.6f} min={summary['tf_4165_top5_cos_min']:.6f}", flush=True)
    print(f"  Step-0 Top-5 / Top-64:   {summary['step0_top5_cos_mean']:.6f} / {summary['step0_top64_cos_mean']:.6f}", flush=True)
    print(f"  Corpus PPL vs BF16:      {summary['corpus_cand_ppl']:.6f} vs {summary['corpus_bf16_ppl']:.6f} ({summary['corpus_ppl_delta_signed_pct']:+.4f}%)", flush=True)
    print(f"  Checks:                  {checks}", flush=True)
    print(f"  Overall §4.2 Verdict:    {'PASS' if all_pass else 'FAIL'} -> {out_p}\n", flush=True)
    return 0 if all_pass else 1


def stage_ssm() -> int:
    t0 = time.monotonic()
    out_p = OUT_DIR / "sliceC_ssm_drift.json"
    cmd = [
        str(ENGINE_BIN),
        "--test-ssm-drift",
        str(C3K_PATH),
        str(PROMPT_DIR / "prompt_128k.bin"),
        str(PROMPT_DIR / "prompt_256k.bin"),
        "--skip-256k",
        "--out", str(out_p),
    ]
    print(f"[sliceC:ssm] Running: {' '.join(cmd)}", flush=True)
    gpu_start = query_gpu()
    subprocess.run(cmd, env=env_cuda(), check=True)
    gpu_end = query_gpu()
    d = json.loads(out_p.read_text())
    m1_iso_min_cos = min(x["ssm_cos"] for x in d["m1_isolated_23l"])
    m1_e2e_min_cos = min(x["ssm_cos"] for x in d["m1_full52_e2e_23l"])
    m1_nf = sum(x["non_finite"] for x in d["m1_isolated_23l"]) + sum(x["non_finite"] for x in d["m1_full52_e2e_23l"])
    m2 = d["m2_summary"]
    ok = (
        m1_nf == 0
        and m2["total_non_finite"] == 0
        and m2["global_max_abs"] < 1.0e4
        and 0.50 <= m2["ratio_128k_min"]
        and m2["ratio_128k_max"] <= 2.00
    )
    d["meta"] = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.monotonic() - t0, 2),
        "cmd": " ".join(cmd),
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
        "m1_iso_min_cos": m1_iso_min_cos,
        "m1_e2e_min_cos": m1_e2e_min_cos,
        "m1_non_finite": m1_nf,
        "all_pass": ok,
    }
    out_p.write_text(json.dumps(d, indent=2) + "\n")
    print(
        f"[sliceC:ssm] DONE in {d['meta']['wall_s']}s | M1 iso_min_cos={m1_iso_min_cos:.8f} e2e_min_cos={m1_e2e_min_cos:.6f} nf={m1_nf} | "
        f"M2a(128k) nf={m2['total_non_finite']} max_abs={m2['global_max_abs']:.2f} "
        f"r128=[{m2['ratio_128k_min']:.4f},{m2['ratio_128k_max']:.4f}] | PASS={ok}\n",
        flush=True,
    )
    return 0 if ok else 1


def stage_kv() -> int:
    t0 = time.monotonic()
    out_p = OUT_DIR / "sliceC_kv_integrity.json"
    cmd = [
        str(ENGINE_BIN),
        "--test-kv-integrity",
        str(C3K_PATH),
        str(PROMPT_DIR / "prompt_128k.bin"),
        str(PROMPT_DIR / "prompt_256k.bin"),
        str(GATE3_DIR / "needle_spec.json"),
        "--out", str(out_p),
    ]
    print(f"[sliceC:kv] Running: {' '.join(cmd)}", flush=True)
    gpu_start = query_gpu()
    subprocess.run(cmd, env=env_cuda(), check=True)
    gpu_end = query_gpu()
    d = json.loads(out_p.read_text())
    k1_pass = all(r["pass"] for r in d["k1_canary_and_readback"])
    k2_hits = sum(1 for r in d["k2_passkey_retrieval"] if r["exact_token_seq_match"])
    k2_tot = len(d["k2_passkey_retrieval"])
    ok = k1_pass and (k2_hits == k2_tot == 10)
    d["meta"] = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.monotonic() - t0, 2),
        "cmd": " ".join(cmd),
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
        "k1_all_pass": k1_pass,
        "k2_exact_matches": k2_hits,
        "k2_total": k2_tot,
        "all_pass": ok,
    }
    out_p.write_text(json.dumps(d, indent=2) + "\n")
    print(f"[sliceC:kv] DONE in {d['meta']['wall_s']}s | K1={k1_pass} | K2={k2_hits}/{k2_tot} | PASS={ok}\n", flush=True)
    return 0 if ok else 1


def stage_bench() -> int:
    t0 = time.monotonic()
    raw_dir = WORK_DIR / "bench_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tier_specs = [
        ("4k",   4096,   1024, PROMPT_DIR / "prompt_4k.bin",   True,  3),
        ("32k",  32768,  1024, PROMPT_DIR / "prompt_32k.bin",  True,  3),
        ("128k", 131072, 1024, PROMPT_DIR / "prompt_128k.bin", True,  3),
        ("256k", 262144, 512,  PROMPT_DIR / "prompt_256k.bin", False, 1),
    ]
    gpu_start = query_gpu()
    runs: dict[str, Any] = {}
    tier_summary: dict[str, Any] = {}

    for tier, ctx, chunk, ppath, do_gpu_only, n_opt in tier_specs:
        t_runs: dict[str, Any] = {}
        if do_gpu_only:
            lbl = f"{tier}_gpu_only"
            oj = raw_dir / f"{lbl}.json"
            cmd = [str(ENGINE_BIN), "--bench", str(C3K_PATH), str(ppath), "--ctx", str(ctx), "--gen", "256", "--chunk", str(chunk), "--cpu-share", "0.0", "--out", str(oj)]
            t_runs["gpu_only"] = run_monitored(lbl, cmd, oj)

        opt_reps = []
        for rep in range(1, n_opt + 1):
            lbl = f"{tier}_opt_r{rep}"
            oj = raw_dir / f"{lbl}.json"
            cmd = [str(ENGINE_BIN), "--bench", str(C3K_PATH), str(ppath), "--ctx", str(ctx), "--gen", "256", "--chunk", str(chunk), "--out", str(oj)]
            opt_reps.append(run_monitored(lbl, cmd, oj))
        t_runs["optimal_reps"] = opt_reps

        lbl = f"{tier}_opt_profile"
        oj = raw_dir / f"{lbl}.json"
        cmd = [str(ENGINE_BIN), "--bench", str(C3K_PATH), str(ppath), "--ctx", str(ctx), "--gen", "256", "--chunk", str(chunk), "--profile", "--out", str(oj)]
        t_runs["optimal_profile"] = run_monitored(lbl, cmd, oj)
        runs[tier] = t_runs

        tps_list = [r["decode_tps"] for r in opt_reps]
        ms_list = [r["ms_per_tok"] for r in opt_reps]
        pf_list = [r["prefill_tps"] for r in opt_reps]
        pfs_list = [r["prefill_s"] for r in opt_reps]
        tier_summary[tier] = {
            "ctx": ctx,
            "chunk": chunk,
            "prompt_tokens": opt_reps[0]["prompt_tokens"],
            "reps": len(opt_reps),
            "decode_tps_median": round(statistics.median(tps_list), 3),
            "decode_tps_min": round(min(tps_list), 3),
            "decode_tps_max": round(max(tps_list), 3),
            "ms_per_tok_median": round(statistics.median(ms_list), 3),
            "prefill_tps_median": round(statistics.median(pf_list), 2),
            "prefill_s_median": round(statistics.median(pfs_list), 2),
            "gpu_only_decode_tps": round(t_runs["gpu_only"]["decode_tps"], 3) if do_gpu_only else None,
            "cache_slots": opt_reps[0]["cache_slots"],
            "hit_rate_pct_median": round(statistics.median([r["hit_rate_pct"] for r in opt_reps]), 2),
            "evictions_median": int(statistics.median([r["evictions"] for r in opt_reps])),
            "bg_promotions_median": int(statistics.median([r["bg_promotions"] for r in opt_reps])),
            "pcie_mb_per_tok_median": round(statistics.median([r["pcie_mb_per_tok"] for r in opt_reps]), 2),
            "peak_gpu_total_mib": max(r["peak_gpu_total_mib"] for r in opt_reps),
            "peak_gpu_proc_mib": max(r["peak_gpu_proc_mib"] for r in opt_reps),
            "peak_rss_mib": max(r["peak_rss_mib"] for r in opt_reps),
            "profile_ms_per_tok": t_runs["optimal_profile"]["profile_ms_per_tok"],
        }

    doc = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.monotonic() - t0, 2),
        "container": str(C3K_PATH),
        "gpu_start": gpu_start,
        "gpu_end": query_gpu(),
        "tier_summary": tier_summary,
        "runs": runs,
    }
    out_p = OUT_DIR / "sliceC_bench.json"
    out_p.write_text(json.dumps(doc, indent=2) + "\n")
    print("\n================ SLICE C CLEAN-WINDOW BENCHMARK MATRIX ================", flush=True)
    for tier, s in tier_summary.items():
        pm = s["profile_ms_per_tok"]
        print(
            f"  {tier:4s}: pf={s['prefill_tps_median']:7.1f} t/s ({s['prefill_s_median']:6.2f}s) | "
            f"dec={s['decode_tps_median']:6.2f} [{s['decode_tps_min']:.2f}..{s['decode_tps_max']:.2f}] t/s "
            f"({s['ms_per_tok_median']:5.2f} ms) | mamba={pm['mamba']:.3f} ms | "
            f"slots={s['cache_slots']:3d} hit={s['hit_rate_pct_median']:5.2f}% bg_p={s['bg_promotions_median']:3d} | "
            f"vram={s['peak_gpu_total_mib']} MiB rss={s['peak_rss_mib']} MiB",
            flush=True,
        )
    vram_ok = all(s["peak_gpu_total_mib"] <= 7680 for s in tier_summary.values())
    print(f"  Peak VRAM <= 7,680 MiB: {'PASS' if vram_ok else 'FAIL'} -> {out_p}\n", flush=True)
    return 0 if vram_ok else 1


def stage_cupti() -> int:
    out_p = OUT_DIR / "sliceC_after_128k_cupti.json"
    env = env_cuda()
    env["LD_PRELOAD"] = "/tmp/libcupti_prof.so"
    env["CUPTI_PROF_OUT"] = str(out_p)
    cmd = [
        str(ENGINE_BIN),
        "--bench",
        str(C3K_PATH),
        str(PROMPT_DIR / "prompt_128k.bin"),
        "--ctx", "131072",
        "--gen", "1",
        "--chunk", "1024",
        "--no-seed-cache",
    ]
    print(f"[sliceC:cupti] Running post-opt 128k CUPTI profile -> {out_p}", flush=True)
    subprocess.run(cmd, env=env, check=True)
    d = json.loads(out_p.read_text())
    print(f"[sliceC:cupti] DONE: wall_s={d['wall_s']:.2f}s dropped={d['dropped_records']}\n", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["unit", "corr", "ssm", "kv", "bench", "cupti", "all"])
    args = ap.parse_args()
    order = ["unit", "corr", "ssm", "kv", "bench", "cupti"] if args.stage == "all" else [args.stage]
    fns = {"unit": stage_unit, "corr": stage_corr, "ssm": stage_ssm, "kv": stage_kv, "bench": stage_bench, "cupti": stage_cupti}
    for st in order:
        rc = fns[st]()
        if rc != 0:
            print(f"[sliceC] STOPPED AT FAILED STAGE: {st} (rc={rc})", flush=True)
            return rc
    print("[sliceC] ALL VALIDATION STAGES PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
