#!/usr/bin/env python3
"""Slice A — Full Gate 3 Qualification & Benchmark Runner for Mamba-2 Q8_0_SOA32 + Fused BF16 dt[64].

Container: models/cascade3_iq4nl_qcore_mambaq8.c3k (shipped .c3k files untouched)
Binary:    build_tinker/cascade_engine (shipped build/cascade_engine untouched)
Baseline:  tests/bf16_baseline/ (Camouflage Rule — direct comparison only)

Stages:
  --stage unit  : Pre-flight SHA-256 verify + kernel unit tests + isolated layer invariance
  --stage corr  : Gate 3 §4.2 full 20-prompt / 4,165-step TF + 18-prompt PPL vs tests/bf16_baseline/
  --stage bench : Formal 4k/32k/128k/256k throughput & counter matrix (250ms VRAM/RAM monitor)
  --stage ssm   : Gate 3 §4.5 M1 (4k) + M2a (128k+4096) + M2b (256k+1024) FP32 SSM drift
  --stage kv    : Gate 3 §4.5 K1 (128k & 256k canary/readback) + K2 (10/10 passkey at 32k/128k/256k)
  --stage soak  : Gate 3 §4.4 30-min continuous single-process 128k soak
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ENGINE_BIN = Path("build_tinker/cascade_engine")
PACK_BIN = Path("build_tinker/cascade_pack")
HF_DIR = Path("models/Nemotron-Labs-Cascade-3-30B-A3B")
C3K_PATH = Path("models/cascade3_iq4nl_qcore_mambaq8.c3k")
BASELINE_DIR = Path("tests/bf16_baseline")
# Scratch directories for prompts and raw run outputs: repo-relative by
# default (<repo>/work/...), overridable via SLUICE_WORK_DIR /
# SLUICE_BENCH_PROMPTS_DIR / SLUICE_PHASE1_PROMPTS_DIR (docs/DEVELOPMENT.md).
WORK_ROOT = Path(os.environ.get("SLUICE_WORK_DIR", Path(__file__).resolve().parents[2] / "work"))
BENCH_PROMPTS_DIR = Path(os.environ.get("SLUICE_BENCH_PROMPTS_DIR", WORK_ROOT / "phase3_bench_prompts"))


PROMPT_DIR = BENCH_PROMPTS_DIR
GATE3_DIR = WORK_ROOT / "phase3_gate3"
WORK_DIR = WORK_ROOT / "tinker_sliceA"
OUT_DIR = Path("bench/tinker")


def env_cuda() -> dict[str, str]:
    e = os.environ.copy()
    e["LD_LIBRARY_PATH"] = "/opt/cuda/lib64:" + e.get("LD_LIBRARY_PATH", "")
    return e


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cosine(a, b) -> float:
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


def run_monitored(label: str, cmd: list[str], out_json: Path) -> dict[str, Any]:
    print(f"\n=== [{label}] {' '.join(cmd)} ===", flush=True)
    before = query_gpu()
    print(f"[gpu before] {before['gpu']} | apps={before['compute_apps']}", flush=True)

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env_cuda())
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


def stage_unit() -> int:
    t0 = time.monotonic()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    gpu_start = query_gpu()
    print(f"[sliceA:unit] GPU start: {gpu_start['gpu']} | apps={gpu_start['compute_apps']}", flush=True)

    # 1. Verify container checksums & frozen bf16_baseline SHA-256s
    v_proc = subprocess.run([str(PACK_BIN), "--verify", str(C3K_PATH)], check=True, capture_output=True, text=True)
    print(v_proc.stdout.strip(), flush=True)

    manifest = json.loads((BASELINE_DIR / "manifest.json").read_text())
    mismatches = []
    for entry in manifest["files"]:
        got = sha256_file(Path(entry["path"]))
        if got != entry["sha256"]:
            mismatches.append(entry["id"])
    assert not mismatches, f"bf16_baseline mismatch: {mismatches}"
    print(f"[sliceA:unit] Verified {len(manifest['files'])}/{len(manifest['files'])} bf16_baseline SHA-256s PASS", flush=True)

    # 2. Kernel & CPU unit tests
    iq4_out = subprocess.run([str(ENGINE_BIN), "--test-iq4-gemv", str(C3K_PATH)], env=env_cuda(), check=True, capture_output=True, text=True).stdout.strip()
    print(iq4_out, flush=True)
    qcore_out = subprocess.run([str(ENGINE_BIN), "--test-qcore-gemv", str(C3K_PATH)], env=env_cuda(), check=True, capture_output=True, text=True).stdout.strip()
    print(qcore_out, flush=True)
    cpu_out = subprocess.run([str(ENGINE_BIN), "--test-cpu-iq4", str(C3K_PATH), "8"], env=env_cuda(), check=True, capture_output=True, text=True).stdout.strip()
    print(cpu_out.splitlines()[-1], flush=True)

    # 3. Isolated layer invariance vs BF16 safetensors (embeddings/norm_f/router bit-exact, Mamba Q8 smooth >=0.9999)
    inv_dir = WORK_DIR / "layer_invariance"
    if inv_dir.exists():
        shutil.rmtree(inv_dir)

    fix = np.load("tests/phase2_layer_inputs.npz")
    mo = np.load("tests/golden_ref/micro_oracle.npz")
    inv: dict[str, Any] = {}

    # Foundation
    fnd_bf16 = inv_dir / "fnd_bf16"
    fnd_mq8 = inv_dir / "fnd_mq8"
    fnd_bf16.mkdir(parents=True)
    fnd_mq8.mkdir(parents=True)
    micro_b = json.loads((BASELINE_DIR / "raw_01_micro.json").read_text())
    pf_ids_micro = np.asarray(micro_b["input_ids"], dtype=np.int32)
    d1_ids_micro = np.asarray([micro_b["autoregressive"]["generated_ids"][0]], dtype=np.int32)
    for d in (fnd_bf16, fnd_mq8):
        pf_ids_micro.tofile(d / "prefill_input_ids.bin")
        d1_ids_micro.tofile(d / "decode1_input_ids.bin")
        mo["prefill__layer_51_moe"].astype(np.float32).tofile(d / "prefill_layer51_in.bin")
        mo["decode1__layer_51_moe"].astype(np.float32).tofile(d / "decode1_layer51_in.bin")
    subprocess.run([str(ENGINE_BIN), "--test-foundation", str(HF_DIR), str(fnd_bf16)], env=env_cuda(), check=True)
    subprocess.run([str(ENGINE_BIN), "--test-foundation", str(C3K_PATH), str(fnd_mq8)], env=env_cuda(), check=True)
    emb_exact = True
    nf_exact = True
    lm_checks = []
    for tag in ("prefill", "decode1"):
        me = compare_f32_bins(fnd_bf16 / f"{tag}_embeddings_out.bin", fnd_mq8 / f"{tag}_embeddings_out.bin")
        mn = compare_f32_bins(fnd_bf16 / f"{tag}_norm_f_out.bin", fnd_mq8 / f"{tag}_norm_f_out.bin")
        ml = compare_f32_bins(fnd_bf16 / f"{tag}_last_logits_out.bin", fnd_mq8 / f"{tag}_last_logits_out.bin")
        if not me["bit_exact"] or me["non_finite"] > 0:
            emb_exact = False
        if not mn["bit_exact"] or mn["non_finite"] > 0:
            nf_exact = False
        lm_checks.append({"tag": tag, "cosine": round(ml["cosine"], 8), "rel_l2": round(ml["rel_l2"], 6), "non_finite": ml["non_finite"]})
    inv["foundation"] = {"embeddings_bit_exact": emb_exact, "norm_f_bit_exact": nf_exact, "lm_head_q8_vs_bf16": lm_checks}

    # Isolated Mamba-2 Q8_0 + BF16 dt[64] vs BF16 safetensors (L0, L2, T=210 multichunk L0)
    m_bf16 = inv_dir / "mamba_bf16"
    m_mq8 = inv_dir / "mamba_mq8"
    m_bf16.mkdir(parents=True)
    m_mq8.mkdir(parents=True)
    prompts_doc = json.loads(Path("tests/golden_prompts.json").read_text())
    mc_prompt = next(p for p in prompts_doc["prompts"] if p["id"] == "raw_03_mamba_multichunk")
    mc_ids = np.asarray(mc_prompt["input_ids"], dtype=np.int32)
    for d in (m_bf16, m_mq8):
        mo["prefill__embeddings"].astype(np.float32).tofile(d / "prefill_layer0_in.bin")
        mo["decode1__embeddings"].astype(np.float32).tofile(d / "decode1_layer0_in.bin")
        mo["prefill__layer_01_moe"].astype(np.float32).tofile(d / "prefill_layer2_in.bin")
        mo["decode1__layer_01_moe"].astype(np.float32).tofile(d / "decode1_layer2_in.bin")
        mc_ids.tofile(d / "multichunk_input_ids.bin")
    subprocess.run([str(ENGINE_BIN), "--test-mamba", str(HF_DIR), str(m_bf16)], env=env_cuda(), check=True)
    subprocess.run([str(ENGINE_BIN), "--test-mamba", str(C3K_PATH), str(m_mq8)], env=env_cuda(), check=True)
    mamba_bins = [
        "prefill_layer0_out.bin", "decode1_layer0_out.bin",
        "prefill_layer0_conv_state.bin", "prefill_layer0_ssm_state.bin",
        "decode1_layer0_conv_state.bin", "decode1_layer0_ssm_state.bin",
        "prefill_layer2_out.bin", "decode1_layer2_out.bin",
        "multichunk_layer0_out.bin", "multichunk_layer0_ssm_state.bin",
    ]
    m_checks = []
    m_nf = 0
    for fn in mamba_bins:
        r = compare_f32_bins(m_bf16 / fn, m_mq8 / fn)
        m_nf += r["non_finite"]
        m_checks.append({"file": fn, "cosine": round(r["cosine"], 8), "rel_l2": round(r["rel_l2"], 6), "max_abs": round(r["max_abs"], 6), "non_finite": r["non_finite"]})
    inv["mamba2_q8_vs_bf16"] = {
        "non_finite_total": m_nf,
        "min_out_cos": min(c["cosine"] for c in m_checks if "out.bin" in c["file"]),
        "min_ssm_cos": min(c["cosine"] for c in m_checks if "ssm_state.bin" in c["file"]),
        "checks": m_checks,
    }
    print(f"[inv] Mamba-2 Q8+dtBF16 vs BF16: min_out_cos={inv['mamba2_q8_vs_bf16']['min_out_cos']:.8f} min_ssm_cos={inv['mamba2_q8_vs_bf16']['min_ssm_cos']:.8f} nf={m_nf}", flush=True)

    # MoE router invariance (must stay 6/6 bit-exact)
    moe_bf16 = inv_dir / "moe_bf16"
    moe_mq8 = inv_dir / "moe_mq8"
    moe_bf16.mkdir(parents=True)
    moe_mq8.mkdir(parents=True)
    moe_in_map = {1: ("layer_00_mamba", mo), 6: ("layer_05_attention", mo), 51: ("layer_50_mamba", fix)}
    for lidx, (src_suf, src_npz) in moe_in_map.items():
        for tag in ("prefill", "decode1"):
            arr = src_npz[f"{tag}__{src_suf}"].astype(np.float32)
            for d in (moe_bf16, moe_mq8):
                arr.tofile(d / f"{tag}_layer{lidx}_in.bin")
    subprocess.run([str(ENGINE_BIN), "--test-moe", str(HF_DIR), str(moe_bf16)], env=env_cuda(), check=True)
    subprocess.run([str(ENGINE_BIN), "--test-moe", str(C3K_PATH), str(moe_mq8)], env=env_cuda(), check=True)
    router_exact = True
    for lidx in (1, 6, 51):
        for tag in ("prefill", "decode1"):
            rm = compare_f32_bins(moe_bf16 / f"{tag}_layer{lidx}_router_logits.bin", moe_mq8 / f"{tag}_layer{lidx}_router_logits.bin")
            ia = np.fromfile(moe_bf16 / f"{tag}_layer{lidx}_topk_indices.bin", dtype=np.int32)
            ib = np.fromfile(moe_mq8 / f"{tag}_layer{lidx}_topk_indices.bin", dtype=np.int32)
            wm = compare_f32_bins(moe_bf16 / f"{tag}_layer{lidx}_topk_weights.bin", moe_mq8 / f"{tag}_layer{lidx}_topk_weights.bin")
            if not (rm["bit_exact"] and bool(np.array_equal(ia, ib)) and wm["bit_exact"]):
                router_exact = False
    inv["moe_router_bit_exact"] = router_exact

    ok = (
        emb_exact and nf_exact and router_exact and m_nf == 0
        and inv["mamba2_q8_vs_bf16"]["min_ssm_cos"] >= 0.9999
        and inv["mamba2_q8_vs_bf16"]["min_out_cos"] >= 0.9995
    )
    doc = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.monotonic() - t0, 2),
        "container": str(C3K_PATH),
        "gpu_start": gpu_start,
        "gpu_end": query_gpu(),
        "c3k_verify": v_proc.stdout.strip(),
        "bf16_baseline_verified": len(manifest["files"]),
        "unit_tests": {"iq4_gemv": iq4_out, "qcore_gemv": qcore_out, "cpu_iq4": cpu_out},
        "layer_invariance": inv,
        "all_pass": ok,
    }
    out_p = OUT_DIR / "sliceA_unit.json"
    out_p.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"[sliceA:unit] DONE -> {out_p} | PASS={ok}", flush=True)
    return 0 if ok else 1


def stage_corr() -> int:
    t0 = time.monotonic()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    gpu_start = query_gpu()
    print(f"[sliceA:corr] GPU start: {gpu_start['gpu']} | apps={gpu_start['compute_apps']}", flush=True)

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
    tasks_doc = {
        "max_seq_len": manifest["generation_settings"]["max_seq_len"],
        "max_chunk_tokens": manifest["generation_settings"]["max_chunk_tokens"],
        "prompts": tasks_prompts,
    }
    tasks_path = WORK_DIR / "tasks_vs_bf16_baseline.json"
    tasks_path.write_text(json.dumps(tasks_doc))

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
    print(f"[sliceA:corr] Running: {' '.join(cmd)}", flush=True)
    te0 = time.monotonic()
    subprocess.run(cmd, env=env_cuda(), check=True)
    eval_wall_s = time.monotonic() - te0
    gpu_end = query_gpu()

    prompt_rows = []
    tot_steps = 0
    tot_matches = 0
    tot_nf = 0
    all_tf_cos = []
    all_step0_t5 = []
    all_step0_t64 = []
    ppl_bf16_nll = 0.0
    ppl_cand_nll = 0.0
    ppl_toks = 0
    ppl_abs_deltas = []

    for f_entry in manifest["files"]:
        pid = f_entry["id"]
        bdoc = baseline_by_id[pid]
        cand = json.loads((raw_dir / f"{pid}_tf.json").read_text())
        tf_b = bdoc["teacher_forced"]
        ar_b = bdoc["autoregressive"]
        bf16_argmax = tf_b["bf16_argmax_ids"]
        cand_argmax = cand["cand_argmax_ids"]
        matches = sum(1 for a, b in zip(bf16_argmax, cand_argmax) if a == b)
        assert matches == cand["matches"]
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
    out_p = OUT_DIR / "sliceA_correctness.json"
    out_p.write_text(json.dumps({"evaluated_at": datetime.now(timezone.utc).isoformat(), "gpu_start": gpu_start, "gpu_end": gpu_end, "summary": summary, "prompts": prompt_rows}, indent=2) + "\n")
    print("\n================ SLICE A (§4.2) CORRECTNESS SUMMARY ================", flush=True)
    print(f"  Non-finite logits:       {tot_nf} / {tot_steps * 131072:,}", flush=True)
    print(f"  TF Match vs BF16:        {tot_matches}/{tot_steps} ({summary['tf_match_pct']:.2f}%)", flush=True)
    print(f"  TF Top-5 Cosine (4165):  mean={summary['tf_4165_top5_cos_mean']:.6f} p01={summary['tf_4165_top5_cos_p01']:.6f} min={summary['tf_4165_top5_cos_min']:.6f}", flush=True)
    print(f"  Step-0 Top-5 / Top-64:   {summary['step0_top5_cos_mean']:.6f} / {summary['step0_top64_cos_mean']:.6f}", flush=True)
    print(f"  Corpus PPL vs BF16:      {summary['corpus_cand_ppl']:.6f} vs {summary['corpus_bf16_ppl']:.6f} ({summary['corpus_ppl_delta_signed_pct']:+.4f}%)", flush=True)
    print(f"  Checks:                  {checks}", flush=True)
    print(f"  Overall §4.2 Verdict:    {'PASS' if all_pass else 'FAIL'} -> {out_p}", flush=True)
    return 0 if all_pass else 1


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
    out_p = OUT_DIR / "sliceA_bench.json"
    out_p.write_text(json.dumps(doc, indent=2) + "\n")
    print("\n================ SLICE A (§4.3) FORMAL BENCHMARK MATRIX ================", flush=True)
    for tier, s in tier_summary.items():
        pm = s["profile_ms_per_tok"]
        print(
            f"  {tier:4s}: opt={s['decode_tps_median']:6.2f} [{s['decode_tps_min']:.2f}..{s['decode_tps_max']:.2f}] tok/s "
            f"({s['ms_per_tok_median']:5.2f} ms) | mamba={pm['mamba']:.3f} ms | gpu_only={s['gpu_only_decode_tps']} | "
            f"pf={s['prefill_tps_median']:6.1f} t/s | slots={s['cache_slots']:3d} hit={s['hit_rate_pct_median']:5.2f}% "
            f"pcie={s['pcie_mb_per_tok_median']:5.2f} MB/tok | vram={s['peak_gpu_total_mib']} MiB rss={s['peak_rss_mib']} MiB",
            flush=True,
        )
    vram_ok = all(s["peak_gpu_total_mib"] <= 7680 for s in tier_summary.values())
    print(f"  Peak VRAM <= 7,680 MiB: {'PASS' if vram_ok else 'FAIL'} -> {out_p}", flush=True)
    return 0 if vram_ok else 1


def stage_ssm() -> int:
    t0 = time.monotonic()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "sliceA_ssm_drift.json"
    cmd = [
        str(ENGINE_BIN),
        "--test-ssm-drift",
        str(C3K_PATH),
        str(PROMPT_DIR / "prompt_128k.bin"),
        str(PROMPT_DIR / "prompt_256k.bin"),
        "--out", str(out_p),
    ]
    print(f"[sliceA:ssm] Running: {' '.join(cmd)}", flush=True)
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
        and 0.50 <= m2["ratio_128k_min"] and m2["ratio_128k_max"] <= 2.00
        and 0.50 <= m2["ratio_256k_min"] and m2["ratio_256k_max"] <= 2.00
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
        f"[sliceA:ssm] DONE in {d['meta']['wall_s']}s | M1 iso_min_cos={m1_iso_min_cos:.8f} e2e_min_cos={m1_e2e_min_cos:.6f} nf={m1_nf} | "
        f"M2 nf={m2['total_non_finite']} max_abs={m2['global_max_abs']:.2f} "
        f"r128=[{m2['ratio_128k_min']:.4f},{m2['ratio_128k_max']:.4f}] "
        f"r256=[{m2['ratio_256k_min']:.4f},{m2['ratio_256k_max']:.4f}] | PASS={ok}",
        flush=True,
    )
    return 0 if ok else 1


def stage_kv() -> int:
    t0 = time.monotonic()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "sliceA_kv_integrity.json"
    cmd = [
        str(ENGINE_BIN),
        "--test-kv-integrity",
        str(C3K_PATH),
        str(PROMPT_DIR / "prompt_128k.bin"),
        str(PROMPT_DIR / "prompt_256k.bin"),
        str(GATE3_DIR / "needle_spec.json"),
        "--out", str(out_p),
    ]
    print(f"[sliceA:kv] Running: {' '.join(cmd)}", flush=True)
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
    print(f"[sliceA:kv] DONE in {d['meta']['wall_s']}s | K1={k1_pass} | K2={k2_hits}/{k2_tot} | PASS={ok}", flush=True)
    return 0 if ok else 1


def stage_soak() -> int:
    t0 = time.monotonic()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "sliceA_soak.json"
    cmd = [
        str(ENGINE_BIN),
        "--soak",
        str(C3K_PATH),
        str(GATE3_DIR / "soak_manifest.json"),
        "--ctx", "131072",
        "--chunk", "1024",
        "--duration-sec", "1800",
        "--out", str(out_p),
    ]
    print(f"[sliceA:soak] Running: {' '.join(cmd)}", flush=True)
    gpu_start = query_gpu()
    subprocess.run(cmd, env=env_cuda(), check=True)
    gpu_end = query_gpu()
    d = json.loads(out_p.read_text())

    # Compute speed retention using exact Gate 3 §4.4 formula: final 5 min vs [1m, 6m] rolling 30s median during decode (phase==1)
    samples = d["samples"]
    t_end = samples[-1]["t"]
    early_tps = [s["roll30_tps"] for s in samples if 60.0 <= s["t"] <= 360.0 and s["phase"] == 1 and s["roll30_tps"] > 0.0]
    late_tps = [s["roll30_tps"] for s in samples if (t_end - 300.0) <= s["t"] <= t_end and s["phase"] == 1 and s["roll30_tps"] > 0.0]
    early_med = statistics.median(early_tps) if early_tps else 0.0
    late_med = statistics.median(late_tps) if late_tps else 0.0
    ret_pct = (100.0 * late_med / early_med) if early_med > 0.0 else 0.0

    # Also compute per-episode-family first vs last speed retention
    ep_groups: dict[str, list[float]] = {}
    for ep in d["episodes"]:
        base_id = ep["id"].rsplit("_", 1)[0] if ep["id"].endswith(("_b", "_c", "_d")) else ep["id"]
        ep_groups.setdefault(base_id, []).append(ep["decode_tps"])
    ep_ret = {k: round(100.0 * v[-1] / v[0], 2) for k, v in ep_groups.items() if len(v) >= 2 and v[0] > 0}

    checks = {
        "duration_ge_1800s": d["total_elapsed_s"] >= 1800.0,
        "zero_faults_and_nonfinite": d["total_nonfinite_logits"] == 0,
        "peak_vram_le_7680_mib": d["peak_gpu_total_vram_mib"] <= 7680,
        "vram_growth_zero": d["vram_growth_t2m_to_end_mib"] == 0,
        "rss_delta_le_16_mib": d["rss_delta_t2m_to_end_mib"] <= 16.0,
        "rss_slope_le_0_5_mib_per_min": d["rss_ols_slope_mib_per_min"] <= 0.50,
        "sustained_speed_ge_97pct": ret_pct >= 97.0,
    }
    ok = all(checks.values())
    d["meta"] = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.monotonic() - t0, 2),
        "cmd": " ".join(cmd),
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
        "early_roll30_med": round(early_med, 2),
        "late_roll30_med": round(late_med, 2),
        "roll30_retention_pct": round(ret_pct, 2),
        "ep_first_vs_last_retention_pct": ep_ret,
        "checks": checks,
        "all_pass": ok,
    }
    out_p.write_text(json.dumps(d, indent=2) + "\n")
    print(
        f"[sliceA:soak] DONE in {d['total_elapsed_s']:.1f}s | nf={d['total_nonfinite_logits']} | "
        f"vram_peak={d['peak_gpu_total_vram_mib']} MiB (growth={d['vram_growth_t2m_to_end_mib']:+d}) | "
        f"rss_delta={d['rss_delta_t2m_to_end_mib']:+.2f} MiB (slope={d['rss_ols_slope_mib_per_min']:+.4f}) | "
        f"ep_ret={ep_ret} | checks={checks} | PASS={ok}",
        flush=True,
    )
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["unit", "corr", "bench", "ssm", "kv", "soak"])
    args = ap.parse_args()
    fn = {
        "unit": stage_unit,
        "corr": stage_corr,
        "bench": stage_bench,
        "ssm": stage_ssm,
        "kv": stage_kv,
        "soak": stage_soak,
    }[args.stage]
    return fn()


if __name__ == "__main__":
    raise SystemExit(main())
