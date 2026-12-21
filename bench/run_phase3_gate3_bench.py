#!/usr/bin/env python3
"""Phase 3 Gate 3 (§4.3) — Multi-Tier Throughput & Counter Matrix (4k / 32k / 128k / 256k).

Runs on the exact Phase 1 prompt corpus (--gen 256, 255 timed greedy decode steps ignoring EOS,
finalized Step 6c bg=0 defaults) with 250ms nvidia-smi VRAM and /proc/<pid>/status RAM monitoring:
  - 4k   (ctx=4096,   chunk=1024): 1x gpu_only, 3x optimal, 1x optimal_profile
  - 32k  (ctx=32768,  chunk=1024): 1x gpu_only, 3x optimal, 1x optimal_profile
  - 128k (ctx=131072, chunk=1024): 1x gpu_only, 3x optimal, 1x optimal_profile
  - 256k (ctx=262144, chunk=512 ): 1x optimal,  1x optimal_profile

Writes:
  - work/phase3_gate3/bench_matrix.json (under $SLUICE_WORK_DIR)
"""

from __future__ import annotations

import json
import statistics
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# Scratch directories for prompts and raw run outputs: repo-relative by
# default (<repo>/work/...), overridable via SLUICE_WORK_DIR /
# SLUICE_BENCH_PROMPTS_DIR / SLUICE_PHASE1_PROMPTS_DIR (docs/DEVELOPMENT.md).
import os

WORK_ROOT = Path(os.environ.get("SLUICE_WORK_DIR", Path(__file__).resolve().parents[1] / "work"))
BENCH_PROMPTS_DIR = Path(os.environ.get("SLUICE_BENCH_PROMPTS_DIR", WORK_ROOT / "phase3_bench_prompts"))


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
    return {"gpu": out, "compute_apps": [x.strip() for x in apps.splitlines() if x.strip()]}


def sample_proc_ram_mib(pid: int) -> tuple[float, float]:
    rss = 0.0
    hwm = 0.0
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / 1024.0
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return rss, hwm


def run_monitored(label: str, cmd: list[str], out_json: Path) -> dict[str, Any]:
    print(f"\n=== [{label}] {' '.join(cmd)} ===", flush=True)
    before = query_gpu()
    print(f"[gpu before] {before['gpu']} | apps={before['compute_apps']}", flush=True)

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    peak_total_vram = 0
    peak_proc_vram = 0
    peak_rss = 0.0
    peak_hwm = 0.0
    stop_ev = threading.Event()

    def monitor():
        nonlocal peak_total_vram, peak_proc_vram, peak_rss, peak_hwm
        while not stop_ev.is_set():
            try:
                tot = int(
                    subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                        text=True,
                    ).strip()
                )
                peak_total_vram = max(peak_total_vram, tot)
                apps = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip()
                for line in apps.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == proc.pid:
                        peak_proc_vram = max(peak_proc_vram, int(parts[1]))
            except Exception:
                pass
            r, h = sample_proc_ram_mib(proc.pid)
            peak_rss = max(peak_rss, r)
            peak_hwm = max(peak_hwm, h)
            stop_ev.wait(0.25)

    t = threading.Thread(target=monitor, daemon=True)
    t.start()
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    stop_ev.set()
    t.join(timeout=2.0)
    if rc != 0:
        raise RuntimeError(f"{label} exited with code {rc}")

    after = query_gpu()
    print(
        f"[mon {label}] peak_gpu_total={peak_total_vram} MiB | peak_gpu_proc={peak_proc_vram} MiB | "
        f"peak_rss={peak_rss:.1f} MiB (hwm={peak_hwm:.1f} MiB)",
        flush=True,
    )
    print(f"[gpu after ] {after['gpu']} | apps={after['compute_apps']}", flush=True)

    data = json.loads(out_json.read_text())
    data["label"] = label
    data["cmd"] = " ".join(cmd)
    data["peak_gpu_total_mib"] = peak_total_vram
    data["peak_gpu_proc_mib"] = peak_proc_vram
    data["peak_rss_mib"] = round(peak_rss, 1)
    data["peak_hwm_mib"] = round(peak_hwm, 1)
    data["gpu_before"] = before
    data["gpu_after"] = after
    return data


def main() -> int:
    t0 = time.monotonic()
    out_dir = WORK_ROOT / "phase3_gate3" / "bench_raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    c3k = "models/cascade3_iq4nl_qcore.c3k"
    pdir = BENCH_PROMPTS_DIR

    tier_specs = [
        ("4k",   4096,   1024, pdir / "prompt_4k.bin",   True,  3),
        ("32k",  32768,  1024, pdir / "prompt_32k.bin",  True,  3),
        ("128k", 131072, 1024, pdir / "prompt_128k.bin", True,  3),
        ("256k", 262144, 512,  pdir / "prompt_256k.bin", False, 1),
    ]

    gpu_start = query_gpu()
    runs: dict[str, Any] = {}
    tier_summary: dict[str, Any] = {}

    for tier, ctx, chunk, ppath, do_gpu_only, n_opt in tier_specs:
        t_runs: dict[str, Any] = {}
        if do_gpu_only:
            lbl = f"{tier}_gpu_only"
            oj = out_dir / f"{lbl}.json"
            cmd = [
                "./build/cascade_engine", "--bench", c3k, str(ppath),
                "--ctx", str(ctx), "--gen", "256", "--chunk", str(chunk),
                "--cpu-share", "0.0", "--out", str(oj),
            ]
            t_runs["gpu_only"] = run_monitored(lbl, cmd, oj)

        opt_reps = []
        for rep in range(1, n_opt + 1):
            lbl = f"{tier}_opt_r{rep}"
            oj = out_dir / f"{lbl}.json"
            cmd = [
                "./build/cascade_engine", "--bench", c3k, str(ppath),
                "--ctx", str(ctx), "--gen", "256", "--chunk", str(chunk),
                "--out", str(oj),
            ]
            opt_reps.append(run_monitored(lbl, cmd, oj))
        t_runs["optimal_reps"] = opt_reps

        lbl = f"{tier}_opt_profile"
        oj = out_dir / f"{lbl}.json"
        cmd = [
            "./build/cascade_engine", "--bench", c3k, str(ppath),
            "--ctx", str(ctx), "--gen", "256", "--chunk", str(chunk),
            "--profile", "--out", str(oj),
        ]
        t_runs["optimal_profile"] = run_monitored(lbl, cmd, oj)
        runs[tier] = t_runs

        tps_list = [r["decode_tps"] for r in opt_reps]
        ms_list = [r["ms_per_tok"] for r in opt_reps]
        pf_list = [r["prefill_tps"] for r in opt_reps]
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
            "gpu_only_decode_tps": round(t_runs["gpu_only"]["decode_tps"], 3) if do_gpu_only else None,
            "cache_slots": opt_reps[0]["cache_slots"],
            "hit_rate_pct_median": round(statistics.median([r["hit_rate_pct"] for r in opt_reps]), 2),
            "evictions_median": int(statistics.median([r["evictions"] for r in opt_reps])),
            "bg_promotions": opt_reps[0]["bg_promotions"],
            "pcie_mb_per_tok_median": round(statistics.median([r["pcie_mb_per_tok"] for r in opt_reps]), 2),
            "peak_gpu_total_mib": max(r["peak_gpu_total_mib"] for r in opt_reps),
            "peak_gpu_proc_mib": max(r["peak_gpu_proc_mib"] for r in opt_reps),
            "peak_rss_mib": max(r["peak_rss_mib"] for r in opt_reps),
            "profile_ms_per_tok": t_runs["optimal_profile"]["profile_ms_per_tok"],
        }

    gpu_end = query_gpu()
    doc = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.monotonic() - t0, 2),
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
        "tier_summary": tier_summary,
        "runs": runs,
    }
    out_path = WORK_ROOT / "phase3_gate3" / "bench_matrix.json"
    out_path.write_text(json.dumps(doc, indent=2) + "\n")

    print("\n================ GATE 3 (§4.3) MULTI-TIER MATRIX SUMMARY ================", flush=True)
    for tier, s in tier_summary.items():
        print(
            f"  {tier:4s}: opt={s['decode_tps_median']:6.2f} [{s['decode_tps_min']:.2f}..{s['decode_tps_max']:.2f}] tok/s "
            f"({s['ms_per_tok_median']:5.2f} ms) | gpu_only={s['gpu_only_decode_tps']} | "
            f"pf={s['prefill_tps_median']:6.1f} t/s | slots={s['cache_slots']:3d} hit={s['hit_rate_pct_median']:5.2f}% "
            f"pcie={s['pcie_mb_per_tok_median']:5.2f} MB/tok | vram_peak={s['peak_gpu_total_mib']} MiB rss={s['peak_rss_mib']} MiB",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
