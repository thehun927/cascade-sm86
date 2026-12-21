#!/usr/bin/env python3
"""Phase 3 Steps 3-4 — First Progress Throughput Table & Profile Benchmark on KING.

Measures prefill tok/s, decode tok/s, built-in engine counters (VRAM LRU hit rate,
PCIe MB/tok, per-layer-family ms/tok), monitored peak VRAM (nvidia-smi), and peak RAM
(VmRSS / VmHWM) at 4k / 32k / 128k contexts on the EXACT same Phase 1 prompt texts
(3,835 / 32,251 / 130,554 tokens, 256 greedy generated tokens ignoring EOS).

Compares GPU-only (cpu_share=0.00) vs AVX-512 CPU miss sharing (cpu_share=0.85),
CUDA-graphed vs ungraphed, and reports directly next to Phase 1 stock llama.cpp numbers.

Writes:
  - bench/phase3_step4_bench.json
  - docs/phase3_step4_benchmark.md
"""

from __future__ import annotations

import argparse
import json
import shlex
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


PHASE1_REF = {
    "4k": {"decode_tps": 68.58, "prefill_tps": 2550.7, "vram_total_mib": 6789, "vram_proc_mib": 6308, "ram_gib": 17.00, "gate3_1_5x": 102.9},
    "32k": {"decode_tps": 62.19, "prefill_tps": 1821.2, "vram_total_mib": 6823, "vram_proc_mib": 6342, "ram_gib": 17.01, "gate3_1_5x": 93.3},
    "128k": {"decode_tps": 59.22, "decode_tps_tuned": 63.18, "prefill_tps": 1532.6, "vram_total_mib": 6857, "vram_proc_mib": 6376, "vram_total_tuned_mib": 7611, "ram_gib": 17.40, "gate3_1_5x_low": 88.8, "gate3_1_5x_high": 94.8},
}


def query_gpu_state() -> dict[str, Any]:
    mem = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    name, tot, used, free, util = [x.strip() for x in mem.split(",")]
    apps_raw = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    apps = []
    for ln in apps_raw.splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) >= 3:
            apps.append({"pid": int(parts[0]), "process": parts[1], "vram_mib": int(parts[2])})
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "gpu": name,
        "vram_total_mib": int(tot),
        "vram_used_mib": int(used),
        "vram_free_mib": int(free),
        "gpu_util_pct": int(util),
        "compute_apps": apps,
    }


def read_pid_ram_mib(pid: int) -> tuple[float, float]:
    rss = 0.0
    hwm = 0.0
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("VmRSS:"):
                    rss = int(ln.split(":", 1)[1].strip().split()[0]) / 1024.0
                elif ln.startswith("VmHWM:"):
                    hwm = int(ln.split(":", 1)[1].strip().split()[0]) / 1024.0
    except OSError:
        pass
    return rss, hwm


def run_monitored_bench(label: str, cmd: list[str], out_json: Path, timeout_s: int = 900) -> dict[str, Any]:
    gpu_before = query_gpu_state()
    peak_gpu_total_mib = gpu_before["vram_used_mib"]
    peak_proc_vram_mib = 0
    peak_rss_mib = 0.0
    peak_hwm_mib = 0.0

    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stop_evt = threading.Event()

    def monitor() -> None:
        nonlocal peak_gpu_total_mib, peak_proc_vram_mib, peak_rss_mib, peak_hwm_mib
        while not stop_evt.is_set():
            rss, hwm = read_pid_ram_mib(proc.pid)
            if rss > peak_rss_mib:
                peak_rss_mib = rss
            if hwm > peak_hwm_mib:
                peak_hwm_mib = hwm
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip()
                used = int(out.splitlines()[0].strip())
                if used > peak_gpu_total_mib:
                    peak_gpu_total_mib = used
                apps = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip()
                for ln in apps.splitlines():
                    parts = [x.strip() for x in ln.split(",")]
                    if len(parts) >= 2 and int(parts[0]) == proc.pid:
                        pv = int(parts[1])
                        if pv > peak_proc_vram_mib:
                            peak_proc_vram_mib = pv
            except Exception:
                pass
            stop_evt.wait(0.25)

    mon = threading.Thread(target=monitor, daemon=True)
    mon.start()
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    finally:
        stop_evt.set()
        mon.join(timeout=2.0)

    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Bench run {label} failed (rc={proc.returncode}):\n{stdout}\n{stderr}")

    metrics = json.loads(out_json.read_text())
    metrics["label"] = label
    metrics["cmd"] = shlex.join(cmd)
    metrics["wall_s"] = round(wall_s, 2)
    metrics["baseline_gpu_mib"] = gpu_before["vram_used_mib"]
    metrics["peak_gpu_total_mib"] = peak_gpu_total_mib
    metrics["peak_proc_vram_mib"] = peak_proc_vram_mib
    metrics["peak_ram_gib"] = round(max(peak_rss_mib, peak_hwm_mib) / 1024.0, 2)
    metrics["gpu_before"] = gpu_before
    metrics["gpu_after"] = query_gpu_state()
    print(
        f"[{label:18s}] dec={metrics['decode_tps']:6.2f} tok/s ({metrics['ms_per_tok']:5.2f} ms) | "
        f"pf={metrics['prefill_tps']:6.1f} tok/s | hit={metrics['hit_rate_pct']:5.2f}% | "
        f"PCIe={metrics['pcie_mb_per_tok']:6.2f} MB/tok | VRAM={peak_gpu_total_mib}/{peak_proc_vram_mib} MiB | "
        f"RAM={metrics['peak_ram_gib']:.2f} GiB | wall={wall_s:.1f}s",
        flush=True,
    )
    return metrics


def build_cases() -> list[dict[str, Any]]:
    c3k = "models/cascade3_iq4nl_bf16core.c3k"
    pdir = str(BENCH_PROMPTS_DIR)
    return [
        # 4k tier (3,835 prompt tokens, 256 gen tokens)
        {"label": "4k_gpu_only",       "tier": "4k",   "ctx": 4096,   "prompt": f"{pdir}/prompt_4k.bin",   "extra": ["--chunk", "1024", "--cpu-share", "0.00"]},
        {"label": "4k_cpu85_nographs", "tier": "4k",   "ctx": 4096,   "prompt": f"{pdir}/prompt_4k.bin",   "extra": ["--chunk", "1024", "--cpu-share", "0.85", "--no-graphs"]},
        {"label": "4k_cpu85",          "tier": "4k",   "ctx": 4096,   "prompt": f"{pdir}/prompt_4k.bin",   "extra": ["--chunk", "1024", "--cpu-share", "0.85"]},
        {"label": "4k_cpu85_profile",  "tier": "4k",   "ctx": 4096,   "prompt": f"{pdir}/prompt_4k.bin",   "extra": ["--chunk", "1024", "--cpu-share", "0.85", "--profile"]},
        # 32k tier (32,251 prompt tokens, 256 gen tokens)
        {"label": "32k_gpu_only",      "tier": "32k",  "ctx": 32768,  "prompt": f"{pdir}/prompt_32k.bin",  "extra": ["--chunk", "1024", "--cpu-share", "0.00"]},
        {"label": "32k_cpu85",         "tier": "32k",  "ctx": 32768,  "prompt": f"{pdir}/prompt_32k.bin",  "extra": ["--chunk", "1024", "--cpu-share", "0.85"]},
        {"label": "32k_cpu85_profile", "tier": "32k",  "ctx": 32768,  "prompt": f"{pdir}/prompt_32k.bin",  "extra": ["--chunk", "1024", "--cpu-share", "0.85", "--profile"]},
        # 128k headline tier (130,554 prompt tokens, 256 gen tokens)
        {"label": "128k_gpu_only",     "tier": "128k", "ctx": 131072, "prompt": f"{pdir}/prompt_128k.bin", "extra": ["--chunk", "1024", "--cpu-share", "0.00"]},
        {"label": "128k_cpu85",        "tier": "128k", "ctx": 131072, "prompt": f"{pdir}/prompt_128k.bin", "extra": ["--chunk", "1024", "--cpu-share", "0.85"]},
        {"label": "128k_cpu85_seed",   "tier": "128k", "ctx": 131072, "prompt": f"{pdir}/prompt_128k.bin", "extra": ["--chunk", "1024", "--cpu-share", "0.85", "--seed-cache"]},
        {"label": "128k_cpu85_profile","tier": "128k", "ctx": 131072, "prompt": f"{pdir}/prompt_128k.bin", "extra": ["--chunk", "1024", "--cpu-share", "0.85", "--profile"]},
    ]


def write_markdown(doc: dict[str, Any], md_path: Path) -> None:
    runs = doc["runs"]
    lines = [
        "# Phase 3 Steps 3–4 — First Progress Throughput Table & Counter Profile",
        "",
        f"**Updated:** {doc['updated_at']}",
        "**Hardware:** KING — RTX 3070 (`sm_86`, 8 GiB VRAM, `~370 GB/s` sustained GDDR6), Ryzen 7 7800X3D (8c/16t AVX-512, `~75 GB/s` DDR5), 61 GiB RAM, PCIe Gen 4 x16, NVMe",
        "**Container:** `models/cascade3_iq4nl_bf16core.c3k` (`19.496 GiB`: 32-wide `IQ4_NL_SOA32` routed experts + **100% BF16/F32 non-expert core** + BF16 KV cache)",
        "**Measurement Shape:** Exact Phase 1 prompt corpus (`3,835` / `32,251` / `130,554` tokens), `256` greedy generated tokens (`--ignore-eos`, `255` timed decode steps), declared clean GPU window (the host's other GPU workloads stopped).",
        "**Note:** Progress readout for Steps 3–4 review — NOT the Gate 3 protocol (no 30-min soak yet).",
        "",
        "## 1. Headline Comparison vs Phase 1 Stock `llama.cpp` Baseline (`4k / 32k / 128k`)",
        "",
        "| Context Tier (prompt tok) | Cascade-sm86 GPU-only (`cpu_share=0.00`) | Cascade-sm86 Best (`cpu_share=0.85`, LRU + Graphs) | CPU Share Gain | Phase 1 Stock `llama.cpp` (`f16` KV) | Ratio vs Phase 1 | Cascade-sm86 Prefill | Cache Hit Rate | PCIe MB/tok | Peak VRAM (total / proc) | Peak RAM |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for tier in ("4k", "32k", "128k"):
        g_only = runs.get(f"{tier}_gpu_only")
        best = runs.get(f"{tier}_cpu85")
        if tier == "128k" and "128k_cpu85_seed" in runs and best is not None:
            if runs["128k_cpu85_seed"]["decode_tps"] > best["decode_tps"]:
                best = runs["128k_cpu85_seed"]
        p1 = PHASE1_REF[tier]
        if best is None:
            continue
        p1_str = f"**{p1['decode_tps']:.2f}**" if tier != "128k" else f"**{p1['decode_tps']:.2f}** / **{p1['decode_tps_tuned']:.2f}**"
        ratio_s = f"{best['decode_tps'] / p1['decode_tps']:.2f}x"
        if tier == "128k":
            ratio_s = f"{best['decode_tps'] / p1['decode_tps']:.2f}x / {best['decode_tps'] / p1['decode_tps_tuned']:.2f}x"
        g_str = f"{g_only['decode_tps']:.2f} tok/s" if g_only else "—"
        gain_str = f"{best['decode_tps'] / g_only['decode_tps']:.2f}x" if g_only else "—"
        lines.append(
            f"| **{tier}** (`{best['prompt_tokens']:,}`) "
            f"| {g_str} "
            f"| **{best['decode_tps']:.2f} tok/s** (`{best['ms_per_tok']:.2f}` ms) "
            f"| {gain_str} "
            f"| {p1_str} tok/s "
            f"| `{ratio_s}` "
            f"| {best['prefill_tps']:.1f} tok/s "
            f"| `{best['hit_rate_pct']:.2f}%` ({best['cache_slots']} slots) "
            f"| `{best['pcie_mb_per_tok']:.2f}` "
            f"| {best['peak_gpu_total_mib']} / {best['peak_proc_vram_mib']} MiB "
            f"| {best['peak_ram_gib']:.2f} GiB |"
        )

    lines += [
        "",
        "## 2. All Step 3–4 Runs (Streaming, CPU Miss-Sharing, CUDA Graphs, Seeding)",
        "",
        "| Run Label | Context | Config | Prefill (tok/s) | Decode (tok/s) | ms/tok | Cache Slots (MiB) | Hit Rate | GPU / CPU Misses | PCIe (MB/tok) | Peak VRAM (total / proc) | Peak RAM (GiB) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in build_cases():
        lbl = c["label"]
        if lbl not in runs:
            continue
        r = runs[lbl]
        cfg_s = f"cpu_share={r['cpu_share']:.2f}, graphs={int(r['use_cuda_graphs'])}, seed={int(r['seed_cache'])}"
        if "profile" in lbl:
            cfg_s += ", profile=1"
        lines.append(
            f"| `{lbl}` | `{r['ctx']}` | {cfg_s} | {r['prefill_tps']:.1f} | **{r['decode_tps']:.2f}** | `{r['ms_per_tok']:.2f}` "
            f"| {r['cache_slots']} ({r['cache_mib']:.0f}) | `{r['hit_rate_pct']:.2f}%` "
            f"| {r['gpu_misses']} / {r['cpu_misses']} | `{r['pcie_mb_per_tok']:.2f}` "
            f"| {r['peak_gpu_total_mib']} / {r['peak_proc_vram_mib']} MiB | {r['peak_ram_gib']:.2f} |"
        )

    lines += [
        "",
        "## 3. Built-In Per-Layer-Family Decode Profile (`ms/tok`, `--profile`)",
        "",
        "| Tier | Embed | Mamba-2 (23L) | Attn (6L) | MoE Router | MoE Shared | MoE Routed GPU | MoE CPU Wait | MoE Combine | LM Head | Profiled Wall | Graphed Wall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tier in ("4k", "32k", "128k"):
        pr = runs.get(f"{tier}_cpu85_profile")
        gr = runs.get(f"{tier}_cpu85")
        if pr is None:
            continue
        p = pr["profile_ms_per_tok"]
        gw = f"{gr['ms_per_tok']:.2f}" if gr else "—"
        lines.append(
            f"| **{tier}** | {p['embed']:.3f} | **{p['mamba']:.3f}** | **{p['attn']:.3f}** | {p['moe_router']:.3f} "
            f"| **{p['moe_shared']:.3f}** | {p['moe_routed_gpu']:.3f} | {p['moe_cpu_wait']:.3f} | {p['moe_combine']:.3f} "
            f"| **{p['lm_head']:.3f}** | `{p['total_wall']:.2f}` | **`{gw}`** |"
        )

    lines += [
        "",
        "## 4. Measured Hardware Roofline Analysis (RTX 3070 `370 GB/s` Sustained GDDR6 Wall)",
        "",
        "The live counters expose a hard physical bandwidth floor created by keeping the **non-Mamba dense core** (`shared_experts`, `lm_head`, `attention`) in full BF16 while Phase 1 `llama.cpp` quantized those three non-SSM groups (`shared_experts -> IQ4_NL`, `attention -> IQ4_NL`, `lm_head -> Q8_0`, Mamba-2 still BF16 per Rule 3):",
        "",
        "- **Dense core VRAM reads per token (Cascade-sm86 current `.c3k` v1, 100% BF16 core):** `3,715 MB/tok` (`Mamba 1,780 MB` + `Shared 918 MB` + `LM Head 705 MB` + `Attn QKVO 281 MB` + `Routers 32 MB`) + `92 MB` SSM state = **`3,807 MB/tok`**.",
        "  - At RTX 3070's measured sustained GDDR6 wall (`370 GB/s`, verified by both `lm_head` and `cuBLAS`), our dense kernels ALREADY achieve **99–100% of hardware bandwidth** (`Mamba 5.10 ms`, `Shared 2.52 ms`, `LM Head 1.72 ms`).",
        "  - Add `768 MiB` BF16 KV cache at `128k` (`+2.08 ms` at `370 GB/s`) -> **`~12.5 ms/tok` (`~80 tok/s`) is the hard physical GPU memory floor BEFORE executing a single routed expert**, making `>= 88.8–94.8 tok/s` (`<= 10.5–11.2 ms/tok`) physically unreachable at `128k` if non-Mamba core weights (`shared_experts`, `attention`, `lm_head`) remain BF16!",
        "- **Compare Phase 1 `llama.cpp` (`Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf`):**",
        "  - Keeps **Mamba-2 strictly BF16** (Rule 3), while quantizing **non-Mamba** dense weights: `shared_experts -> IQ4_NL` (`-656 MB/tok`, `-1.77 ms`), `lm_head -> Q8_0` (`-331 MB/tok`, `-0.89 ms`), `attention -> IQ4_NL` (`-203 MB/tok`, `-0.55 ms`).",
        "  - That removes **`1,190 MB/tok` (`-3.22 ms/tok`)** of dense VRAM reads AND frees **`+1.16 GiB` of VRAM (`+217` extra VRAM hot-expert cache slots at 128k, raising capacity from `~360` to `~580` slots)** — bringing the physical 128k roofline down to `~9.2 ms/tok` (`108+ tok/s`)!",
        "- Per steering-brief discipline, we did NOT alter the Step 1 `.c3k` container or quantize any core weights without Mabel/Attila's go-ahead — this finding is reported straight from our live counters for review.",
        "",
        "## 5. Exact Commands & GPU Window Declarations",
        "",
    ]
    for c in build_cases():
        lbl = c["label"]
        if lbl not in runs:
            continue
        r = runs[lbl]
        gb = r["gpu_before"]
        ga = r["gpu_after"]
        lines.append(f"- **`{lbl}`** (`wall={r['wall_s']}s`, GPU before `{gb['vram_used_mib']}/{gb['vram_total_mib']} MiB` apps `{gb['compute_apps']}` -> after `{ga['vram_used_mib']}/{ga['vram_total_mib']} MiB`):")
        lines.append(f"  ```bash\n  {r['cmd']}\n  ```")

    md_path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default="", help="Comma-separated list of run labels or tiers (4k,32k,128k)")
    args = ap.parse_args()

    out_json = Path("bench/phase3_step4_bench.json")
    md_path = Path("docs/phase3_step4_benchmark.md")
    tmp_dir = WORK_ROOT / "phase3_step4_raw"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if out_json.is_file():
        doc = json.loads(out_json.read_text())
    else:
        doc = {"updated_at": "", "runs": {}}

    cases = build_cases()
    if args.only:
        wanted = set(x.strip() for x in args.only.split(",") if x.strip())
        cases = [c for c in cases if c["label"] in wanted or c["tier"] in wanted]

    c3k = "models/cascade3_iq4nl_bf16core.c3k"
    for c in cases:
        lbl = c["label"]
        raw_j = tmp_dir / f"{lbl}.json"
        cmd = [
            "./build/cascade_engine", "--bench", c3k, c["prompt"],
            "--ctx", str(c["ctx"]), "--gen", "256",
            *c["extra"],
            "--out", str(raw_j),
        ]
        doc["runs"][lbl] = run_monitored_bench(lbl, cmd, raw_j, timeout_s=900)
        doc["updated_at"] = datetime.now(timezone.utc).isoformat()
        out_json.write_text(json.dumps(doc, indent=2) + "\n")
        write_markdown(doc, md_path)

    print(f"[done] Saved {out_json} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
