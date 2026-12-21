#!/usr/bin/env python3
"""Tinker Sandbox — Live GPU Experiment (Lever 4): Stock llama.cpp Speculative Verification & N-Gram Proofs.

Runs stock tools/llama.cpp/build/bin/llama-cli on models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf
with f16 KV + MoE VRAM cache + CPU share 0.85 in a verified clean GPU window.

Measures:
  1. Exact live T_verify(B) scaling at 4k (B=1..5) and 128k (B=1,3,5) via --spec-synth-rates 1.0^k
     (0 rollbacks -> isolates exact batch verification + checkpoint cost without replay).
  2. Partial-acceptance replay penalty in stock llama.cpp (alpha=0.75 at k=4, verifying our
     source finding on need_n_rs_seq() == 0 -> use_ckpt_tgt replay!).
  3. Real lossless ngram-simple (n=4, m=4) on prompt_4k.txt, code_03_git_diff, and prompt_128k.txt.

Writes: bench/tinker/gpu_lever4_spec.json
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

# Scratch directories for prompts and raw run outputs: repo-relative by
# default (<repo>/work/...), overridable via SLUICE_WORK_DIR /
# SLUICE_BENCH_PROMPTS_DIR / SLUICE_PHASE1_PROMPTS_DIR (docs/DEVELOPMENT.md).
WORK_ROOT = Path(os.environ.get("SLUICE_WORK_DIR", Path(__file__).resolve().parents[2] / "work"))
PHASE1_PROMPTS_DIR = Path(os.environ.get("SLUICE_PHASE1_PROMPTS_DIR", WORK_ROOT / "phase1_bench_prompts"))


MODEL_GGUF = "models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-ssmBF16.gguf"
LLAMA_CLI = "tools/llama.cpp/build/bin/llama-cli"


def query_gpu() -> dict:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    return {"gpu": out, "compute_apps": [l.strip() for l in apps.splitlines() if l.strip()]}


def run_case(label: str, ctx: int, cache_mib: int, prompt_file: str, n_pred: int, extra_args: list[str]) -> dict:
    cmd = [
        LLAMA_CLI,
        "-m", MODEL_GGUF,
        "-ngl", "99",
        "-cmoe",
        "--moe-cache-mib", str(cache_mib),
        "--moe-cache-cpu-share", "0.85",
        "-lm", "none",
        "-t", "8", "-tb", "8",
        "-b", "2048", "-ub", "2048",
        "-c", str(ctx),
        "-fa", "on",
        "-ctk", "f16", "-ctv", "f16",
        "--single-turn",
        "--no-display-prompt",
        "--temp", "0", "--top-k", "1", "--repeat-penalty", "1.0",
        "-n", str(n_pred),
        "-f", prompt_file,
        "--perf", "-v",
    ] + extra_args

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = "/opt/cuda/lib64:" + env.get("LD_LIBRARY_PATH", "")
    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace")
    wall_s = time.monotonic() - t0
    txt = proc.stdout + "\n" + proc.stderr

    # Parse last streamed JSON timings block
    timings = None
    for m in re.finditer(r'"timings":(\{[^}]+\})', txt):
        try:
            timings = json.loads(m.group(1))
        except Exception:
            pass

    # Count checkpoint restores & created checkpoints in verbose log
    n_ckpt_create = len(re.findall(r"created speculative checkpoint", txt))
    n_ckpt_restore = len(re.findall(r"restoring speculative checkpoint", txt))
    n_rounds = len(re.findall(r"add accepted tokens:", txt))
    # Fallback parse for [ Prompt: X t/s | Generation: Y t/s ]
    m_gen = re.search(r"Prompt:\s*([\d.]+)\s*t/s\s*\|\s*Generation:\s*([\d.]+)\s*t/s", txt)
    gen_tps_banner = float(m_gen.group(2)) if m_gen else None
    pf_tps_banner = float(m_gen.group(1)) if m_gen else None

    # Extract n_rs_seq and seq_rm type from log
    m_rs = re.search(r"n_rs_seq\s*=\s*(\d+)", txt)
    n_rs_seq = int(m_rs.group(1)) if m_rs else None

    res = {
        "label": label,
        "returncode": proc.returncode,
        "wall_s": round(wall_s, 2),
        "ctx": ctx,
        "cache_mib": cache_mib,
        "n_predict": n_pred,
        "extra_args": extra_args,
        "cmd": " ".join(cmd),
        "n_rs_seq": n_rs_seq,
        "n_ckpt_created": n_ckpt_create,
        "n_ckpt_restored": n_ckpt_restore,
        "n_verify_rounds_logged": n_rounds,
        "prompt_tps_banner": pf_tps_banner,
        "gen_tps_banner": gen_tps_banner,
        "timings": timings,
    }
    if timings and n_rounds > 0:
        res["ms_per_verify_round"] = round(timings["predicted_ms"] / n_rounds, 3)
        res["toks_per_round"] = round(timings["predicted_n"] / n_rounds, 3)
    t_tps = f"{timings['predicted_per_second']:.2f}" if timings and "predicted_per_second" in timings else "None"
    print(
        f"[{label}] rc={proc.returncode} wall={wall_s:.1f}s gen={gen_tps_banner} t/s "
        f"timings_tps={t_tps} "
        f"draft={timings.get('draft_n_accepted') if timings else None}/{timings.get('draft_n') if timings else None} "
        f"rounds={n_rounds} ckpt_cr/rs={n_ckpt_create}/{n_ckpt_restore}",
        flush=True,
    )
    return res


def main():
    out_dir = Path("/tmp/tinker_gpu_l4")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Extract real code_03_git_diff prompt text from tests/golden_prompts.json
    gp = json.loads(Path("tests/golden_prompts.json").read_text())
    code_diff = next(p for p in gp["prompts"] if p["id"] == "code_03_git_diff")
    code_diff_file = out_dir / "code_03_git_diff.txt"
    code_diff_file.write_text(code_diff["messages"][-1]["content"])

    gpu_start = query_gpu()
    print(f"[lever4-gpu] Start GPU: {gpu_start}", flush=True)

    results = []

    # --- 1. 4k Verification Scaling (B=1..5) + Partial Accept + Live N-Gram ---
    p4k = str(PHASE1_PROMPTS_DIR / "prompt_4k.txt")
    cases_4k = [
        ("4k_none_B1", 4096, 1450, p4k, 256, ["--spec-type", "none"]),
        ("4k_synth_k1_a100_B2", 4096, 1450, p4k, 256, [
            "--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "1", "--spec-ngram-simple-size-m", "1",
            "--spec-draft-n-max", "1", "--spec-synth-rates", "1.0",
        ]),
        ("4k_synth_k2_a100_B3", 4096, 1450, p4k, 256, [
            "--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "1", "--spec-ngram-simple-size-m", "2",
            "--spec-draft-n-max", "2", "--spec-synth-rates", "1.0,1.0",
        ]),
        ("4k_synth_k3_a100_B4", 4096, 1450, p4k, 256, [
            "--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "1", "--spec-ngram-simple-size-m", "3",
            "--spec-draft-n-max", "3", "--spec-synth-rates", "1.0,1.0,1.0",
        ]),
        ("4k_synth_k4_a100_B5", 4096, 1450, p4k, 256, [
            "--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "1", "--spec-ngram-simple-size-m", "4",
            "--spec-draft-n-max", "4", "--spec-synth-rates", "1.0,1.0,1.0,1.0",
        ]),
        ("4k_synth_k4_a075_replay", 4096, 1450, p4k, 256, [
            "--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "1", "--spec-ngram-simple-size-m", "4",
            "--spec-draft-n-max", "4", "--spec-synth-rates", "0.75,0.5625,0.4219,0.3164",
        ]),
        ("4k_live_ngram_n4_m4", 4096, 1450, p4k, 256, [
            "--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "4", "--spec-ngram-simple-size-m", "4",
            "--spec-draft-n-max", "4",
        ]),
        ("code_diff_none", 4096, 1450, str(code_diff_file), 200, ["--spec-type", "none"]),
        ("code_diff_live_ngram_n4_m4", 4096, 1450, str(code_diff_file), 200, [
            "--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "4", "--spec-ngram-simple-size-m", "4",
            "--spec-draft-n-max", "4",
        ]),
    ]
    for c in cases_4k:
        results.append(run_case(*c))

    # --- 2. 128k Headline Verification Scaling (B=1,3,5) + Partial Accept + Live N-Gram ---
    p128k = str(PHASE1_PROMPTS_DIR / "prompt_128k.txt")
    cases_128k = [
        ("128k_none_B1", 131072, 2200, p128k, 256, ["--spec-type", "none"]),
        ("128k_synth_k2_a100_B3", 131072, 2200, p128k, 256, [
            "--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "1", "--spec-ngram-simple-size-m", "2",
            "--spec-draft-n-max", "2", "--spec-synth-rates", "1.0,1.0",
        ]),
        ("128k_synth_k4_a100_B5", 131072, 2200, p128k, 256, [
            "--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "1", "--spec-ngram-simple-size-m", "4",
            "--spec-draft-n-max", "4", "--spec-synth-rates", "1.0,1.0,1.0,1.0",
        ]),
        ("128k_synth_k4_a075_replay", 131072, 2200, p128k, 256, [
            "--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "1", "--spec-ngram-simple-size-m", "4",
            "--spec-draft-n-max", "4", "--spec-synth-rates", "0.75,0.5625,0.4219,0.3164",
        ]),
        ("128k_live_ngram_n4_m4", 131072, 2200, p128k, 256, [
            "--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "4", "--spec-ngram-simple-size-m", "4",
            "--spec-draft-n-max", "4",
        ]),
    ]
    for c in cases_128k:
        results.append(run_case(*c))

    gpu_end = query_gpu()
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_GGUF,
        "binary": LLAMA_CLI,
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
        "runs": results,
    }
    Path("bench/tinker/gpu_lever4_spec.json").write_text(json.dumps(out, indent=2))
    print("[lever4-gpu] Saved bench/tinker/gpu_lever4_spec.json", flush=True)


if __name__ == "__main__":
    main()
