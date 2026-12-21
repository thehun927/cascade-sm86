#!/usr/bin/env python3
"""
Tinker Slice B (--k4-midlate, mask 0x7ef202, NO renormalization) Validation & Benchmark Runner.
  1. corr : Flag OFF (bit-identity vs Slice C 3,976/4,165) + Flag ON (--k4-midlate) §4.2 full suite vs tests/bf16_baseline/
  2. bench: Clean-window 4k / 32k / 128k / 256k benchmarks flag OFF vs flag ON (bg=1 default, f16 KV)
Stops before bench if §4.2 gate fails!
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
ENGINE_BIN = ROOT / "build/cascade_engine"
C3K_PATH = ROOT / "models/cascade3_iq4nl_qcore_mambaq8.c3k"
BASELINE_DIR = ROOT / "tests/bf16_baseline"
PROMPT_DIR = BENCH_PROMPTS_DIR
WORK_DIR = WORK_ROOT / "sliceB_val"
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
    tot = proc = 0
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


def run_tf_eval(label: str, extra_args: list[str]) -> dict[str, Any]:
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
    raw_dir = WORK_DIR / f"tf_raw_{label}"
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
    ] + extra_args
    print(f"[sliceB:corr:{label}] Running: {' '.join(cmd)}", flush=True)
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
        "label": label,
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
    print(f"\n================ SLICE B (§4.2) [{label}] ================", flush=True)
    print(f"  Non-finite logits:       {tot_nf} / {tot_steps * 131072:,}", flush=True)
    print(f"  TF Match vs BF16:        {tot_matches}/{tot_steps} ({summary['tf_match_pct']:.2f}%)", flush=True)
    print(f"  TF Top-5 Cosine (4165):  mean={summary['tf_4165_top5_cos_mean']:.6f} p01={summary['tf_4165_top5_cos_p01']:.6f} min={summary['tf_4165_top5_cos_min']:.6f}", flush=True)
    print(f"  Step-0 Top-5 / Top-64:   {summary['step0_top5_cos_mean']:.6f} / {summary['step0_top64_cos_mean']:.6f}", flush=True)
    print(f"  Corpus PPL vs BF16:      {summary['corpus_cand_ppl']:.6f} vs {summary['corpus_bf16_ppl']:.6f} ({summary['corpus_ppl_delta_signed_pct']:+.4f}%)", flush=True)
    print(f"  Checks:                  {checks}", flush=True)
    print(f"  Overall §4.2 Verdict:    {'PASS' if all_pass else 'FAIL'}\n", flush=True)
    return {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
        "summary": summary,
        "prompts": prompt_rows,
    }


def stage_corr() -> int:
    off_doc = run_tf_eval("flag_off", [])
    on_doc = run_tf_eval("k4_midlate", ["--k4-midlate"])

    # Check strict bit-identity of flag_off vs Slice C shipped baseline
    sliceC_corr = json.loads((OUT_DIR / "sliceC_correctness.json").read_text())["summary"]
    s_off = off_doc["summary"]
    bit_identical_off = (
        s_off["tf_matches"] == sliceC_corr["tf_matches"]
        and s_off["total_non_finite_logits"] == 0
        and abs(s_off["corpus_cand_ppl"] - sliceC_corr["corpus_cand_ppl"]) < 1e-6
        and abs(s_off["tf_4165_top5_cos_mean"] - sliceC_corr["tf_4165_top5_cos_mean"]) < 1e-8
    )
    print(
        f"[sliceB:corr] Flag OFF vs Slice C bit-identity: {'PASS' if bit_identical_off else 'FAIL'} "
        f"(TF {s_off['tf_matches']} vs {sliceC_corr['tf_matches']}, PPL {s_off['corpus_cand_ppl']} vs {sliceC_corr['corpus_cand_ppl']})",
        flush=True,
    )

    out_p = OUT_DIR / "sliceB_correctness.json"
    out_p.write_text(
        json.dumps(
            {
                "evaluated_at": datetime.now(timezone.utc).isoformat(),
                "bit_identical_flag_off_vs_sliceC": bit_identical_off,
                "flag_off": off_doc,
                "k4_midlate": on_doc,
                "all_pass": bit_identical_off and off_doc["summary"]["all_pass"] and on_doc["summary"]["all_pass"],
            },
            indent=2,
        )
        + "\n"
    )
    print(f"[sliceB:corr] Wrote {out_p}", flush=True)
    return 0 if (bit_identical_off and on_doc["summary"]["all_pass"]) else 1


def run_monitored(label: str, cmd: list[str], out_json: Path) -> dict[str, Any]:
    if out_json.exists():
        out_json.unlink()
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, env=env_cuda(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    peak_tot = peak_proc = 0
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
        print(f"[sliceB:{label}] FAILED rc={p.returncode}:\n{out}", flush=True)
        raise RuntimeError(f"{label} failed with rc={p.returncode}")
    d = json.loads(out_json.read_text())
    d["peak_gpu_total_mib"] = peak_tot
    d["peak_gpu_proc_mib"] = peak_proc
    d["peak_rss_mib"] = round(peak_rss, 1)
    d["wall_s"] = round(wall, 2)
    print(
        f"  [{label:18s}] pf={d['prefill_tps']:7.1f} t/s ({d['prefill_s']:6.2f}s) | "
        f"dec={d['decode_tps']:6.2f} t/s ({d['ms_per_tok']:5.2f} ms) | "
        f"slots={d['cache_slots']:3d} hit={d['hit_rate_pct']:5.2f}% pcie={d['pcie_mb_per_tok']:5.2f} MB/t | "
        f"vram={peak_tot} MiB",
        flush=True,
    )
    return d


def stage_bench() -> int:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    gpu_start = query_gpu()
    print(f"[sliceB:bench] GPU start: {gpu_start['gpu']}", flush=True)
    tiers = [
        ("4k", 4096, 1024, PROMPT_DIR / "prompt_4k.bin", 3),
        ("32k", 32768, 1024, PROMPT_DIR / "prompt_32k.bin", 3),
        ("128k", 131072, 1024, PROMPT_DIR / "prompt_128k.bin", 3),
        ("256k", 262144, 512, PROMPT_DIR / "prompt_256k.bin", 1),
    ]
    results: dict[str, Any] = {}
    for tier, ctx, chunk, pbin, reps in tiers:
        off_runs = []
        on_runs = []
        # Interleave OFF and ON per rep for thermal/clock parity
        for r in range(reps):
            base_cmd = [
                str(ENGINE_BIN),
                "--bench",
                str(C3K_PATH),
                str(pbin),
                "--ctx", str(ctx),
                "--gen", "256",
                "--chunk", str(chunk),
            ]
            oj_off = WORK_DIR / f"bench_{tier}_off_r{r}.json"
            off_runs.append(run_monitored(f"{tier}_off_r{r}", base_cmd + ["--out", str(oj_off)], oj_off))
            oj_on = WORK_DIR / f"bench_{tier}_on_r{r}.json"
            on_runs.append(run_monitored(f"{tier}_on_r{r}", base_cmd + ["--k4-midlate", "--out", str(oj_on)], oj_on))

        def agg(runs: list[dict[str, Any]]) -> dict[str, Any]:
            decs = [x["decode_tps"] for x in runs]
            pfs = [x["prefill_tps"] for x in runs]
            return {
                "reps": len(runs),
                "decode_tps_median": round(statistics.median(decs), 2),
                "decode_tps_min": round(min(decs), 2),
                "decode_tps_max": round(max(decs), 2),
                "prefill_tps_median": round(statistics.median(pfs), 1),
                "hit_rate_pct_median": round(statistics.median([x["hit_rate_pct"] for x in runs]), 2),
                "pcie_mb_per_tok_median": round(statistics.median([x["pcie_mb_per_tok"] for x in runs]), 2),
                "cache_slots": runs[0]["cache_slots"],
                "peak_gpu_total_mib": max(x["peak_gpu_total_mib"] for x in runs),
                "peak_rss_mib": max(x["peak_rss_mib"] for x in runs),
                "runs": runs,
            }

        a_off = agg(off_runs)
        a_on = agg(on_runs)
        delta_dec = round(a_on["decode_tps_median"] - a_off["decode_tps_median"], 2)
        delta_pct = round(100.0 * delta_dec / a_off["decode_tps_median"], 2)
        results[tier] = {
            "ctx": ctx,
            "prompt_tokens": off_runs[0]["prompt_tokens"],
            "flag_off": a_off,
            "k4_midlate": a_on,
            "decode_delta_tps": delta_dec,
            "decode_delta_pct": delta_pct,
        }
        print(
            f"[sliceB:bench] {tier:4s}: OFF={a_off['decode_tps_median']:.2f} vs ON={a_on['decode_tps_median']:.2f} tok/s "
            f"({delta_dec:+.2f} / {delta_pct:+.2f}%) | prefill OFF={a_off['prefill_tps_median']:.1f} ON={a_on['prefill_tps_median']:.1f}",
            flush=True,
        )

    out_p = OUT_DIR / "sliceB_bench.json"
    out_p.write_text(
        json.dumps(
            {
                "evaluated_at": datetime.now(timezone.utc).isoformat(),
                "gpu_start": gpu_start,
                "gpu_end": query_gpu(),
                "container": str(C3K_PATH),
                "k4_mask": "0x7ef202",
                "tiers": results,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"[sliceB:bench] Wrote {out_p}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["corr", "bench", "all"], default="all")
    args = ap.parse_args()
    if args.stage in ("corr", "all"):
        rc = stage_corr()
        if rc != 0:
            print("[sliceB] HARD GATE FAILED in §4.2 correctness — stopping before bench!", flush=True)
            return rc
    if args.stage in ("bench", "all"):
        return stage_bench()
    return 0


if __name__ == "__main__":
    sys.exit(main())
