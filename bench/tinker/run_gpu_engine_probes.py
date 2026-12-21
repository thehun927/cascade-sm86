#!/usr/bin/env python3
"""Tinker Sandbox — Live GPU Probes on build_tinker/cascade_engine (Direct vs tests/bf16_baseline/).

Honors Carbon's Camouflage Rule: ALL correctness comparisons run DIRECTLY against frozen
tests/bf16_baseline/ (never CPU oracle). Shipped build/cascade_engine & models/*.c3k untouched.

Stages:
  --stage lever1_2 :
    (a) 20-prompt / 4,165-step multi-domain expert hotness & router top-6 weight dump
    (b) True 4,165-step per-layer sharpness ranking + live K=6->4 (12 sharpest mid/late no-renorm
        and renorm, plus dynamic tail-drop tau=0.08 no-renorm) correctness vs tests/bf16_baseline/
        + 4k/32k speed check
    -> bench/tinker/gpu_lever1_2_routing_topk.json

  --stage lever1c :
    (a) CPU-only AVX-512 accuracy & cold-DDR5 bandwidth check for Q3_NL (3.50 bpw) & Q2_NL (2.50 bpw)
    (b) Full 4,165-step TF + 18-prompt PPL vs tests/bf16_baseline/ for:
        - Dual-Res Q3_NL shadow (realistic 635-slot VRAM cache)
        - Dual-Res Q3_NL shadow (worst-case 0-slot 100% CPU cold ablation)
        - Dual-Res Q2_NL shadow (realistic 635-slot VRAM cache)
    (c) Live 4k/32k/128k --bench throughput with Dual-Res Q3_NL (and Q2_NL at 4k/32k)
    -> bench/tinker/gpu_lever1c_shadow.json

  --stage lever3 :
    (a) Bounded Mamba-2 Q8_0_SOA32 (+ BF16 dt[64]) full 4,165-step TF + 18-prompt PPL vs tests/bf16_baseline/
    (b) Gate 3 §4.5 --test-ssm-drift --skip-256k (M1 4,096 tok + M2 16k..128k+4096 FP32 SSM drift!)
    (c) Live 4k/32k/128k --bench for standalone Mamba Q8_0 AND Composed Stack (Mamba Q8_0 + Dual-Res Q3_NL!)
    -> bench/tinker/gpu_lever3_mamba_q8.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ENGINE_BIN = Path("build_tinker/cascade_engine")
C3K_PATH = Path("models/cascade3_iq4nl_qcore.c3k")
BASELINE_DIR = Path("tests/bf16_baseline")
# Scratch directories for prompts and raw run outputs: repo-relative by
# default (<repo>/work/...), overridable via SLUICE_WORK_DIR /
# SLUICE_BENCH_PROMPTS_DIR / SLUICE_PHASE1_PROMPTS_DIR (docs/DEVELOPMENT.md).
WORK_ROOT = Path(os.environ.get("SLUICE_WORK_DIR", Path(__file__).resolve().parents[2] / "work"))
BENCH_PROMPTS_DIR = Path(os.environ.get("SLUICE_BENCH_PROMPTS_DIR", WORK_ROOT / "phase3_bench_prompts"))


PROMPT_DIR = BENCH_PROMPTS_DIR


def env_cuda() -> dict[str, str]:
    e = os.environ.copy()
    e["LD_LIBRARY_PATH"] = "/opt/cuda/lib64:" + e.get("LD_LIBRARY_PATH", "")
    return e


def query_gpu() -> dict[str, Any]:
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


def cosine(a, b) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    den = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / den) if den > 0.0 else 1.0


def gini(x: np.ndarray) -> float:
    a = np.sort(np.asarray(x, dtype=np.float64))
    s = a.sum()
    if a.size == 0 or s <= 0:
        return 0.0
    idx = np.arange(1, a.size + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * a) / (a.size * s)) - (a.size + 1.0) / a.size)


def norm_entropy_eff(x: np.ndarray) -> tuple[float, float]:
    a = np.asarray(x, dtype=np.float64)
    s = a.sum()
    if s <= 0:
        return 0.0, 0.0
    p = a[a > 0] / s
    h = float(-np.sum(p * np.log2(p)))
    return h / math.log2(len(a)), float(2.0 ** h)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    den = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    return float(np.dot(ra, rb) / den) if den > 0 else 0.0


def build_tasks_json(work_dir: Path) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    manifest = json.loads((BASELINE_DIR / "manifest.json").read_text())
    baseline_by_id = {}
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
    tasks_path = work_dir / "tasks_vs_bf16_baseline.json"
    tasks_path.write_text(json.dumps(tasks_doc))
    return tasks_path, manifest, baseline_by_id


def run_eval_and_score(label: str, tasks_path: Path, manifest: dict, baseline_by_id: dict,
                       work_dir: Path, extra_args: list[str], cache_mib: int = -1,
                       cpu_share: float = 1.0) -> dict[str, Any]:
    raw_dir = work_dir / f"tf_{label}"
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
        "--moe-cache-mib", str(cache_mib),
        "--cpu-share", str(cpu_share),
        "--cpu-threads", "8",
    ] + extra_args
    print(f"\n[eval:{label}] {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    subprocess.run(cmd, env=env_cuda(), check=True)
    wall_s = time.monotonic() - t0

    tot_steps = 0
    tot_matches = 0
    tot_nf = 0
    all_tf_cos = []
    all_step0_cos = []
    ppl_bf16_nll = 0.0
    ppl_cand_nll = 0.0
    ppl_toks = 0
    ppl_abs_deltas = []
    worst_prompt = None

    for f_entry in manifest["files"]:
        pid = f_entry["id"]
        bdoc = baseline_by_id[pid]
        cand = json.loads((raw_dir / f"{pid}_tf.json").read_text())
        tf_b = bdoc["teacher_forced"]
        ar_b = bdoc["autoregressive"]
        n_steps = len(tf_b["bf16_argmax_ids"])
        matches = int(cand["matches"])
        tot_steps += n_steps
        tot_matches += matches
        tot_nf += int(cand["non_finite_logits"])
        mpct = 100.0 * matches / n_steps
        if worst_prompt is None or mpct < worst_prompt["match_pct"]:
            worst_prompt = {"id": pid, "match_pct": round(mpct, 2), "matches": matches, "steps": n_steps}

        bf16_probe = tf_b["bf16_logits_at_probe_top5"]
        cand_probe = cand["got_logits_at_ref_top5"]
        for s in range(n_steps):
            c = cosine(bf16_probe[s], cand_probe[s])
            all_tf_cos.append(c)
            if s == 0:
                all_step0_cos.append(c)

        if ar_b["prompt_ppl"] is not None and cand["prompt_mean_nll"] is not None:
            shift_n = len(bdoc["input_ids"]) - 1
            ppl_bf16_nll += float(ar_b["prompt_mean_nll"]) * shift_n
            ppl_cand_nll += float(cand["prompt_mean_nll"]) * shift_n
            ppl_toks += shift_n
            dp = 100.0 * (float(cand["prompt_ppl"]) - float(ar_b["prompt_ppl"])) / float(ar_b["prompt_ppl"])
            ppl_abs_deltas.append(abs(dp))

    bf16_corpus_ppl = math.exp(ppl_bf16_nll / ppl_toks)
    cand_corpus_ppl = math.exp(ppl_cand_nll / ppl_toks)
    corpus_delta_pct = 100.0 * (cand_corpus_ppl - bf16_corpus_ppl) / bf16_corpus_ppl
    cos_arr = np.asarray(all_tf_cos, dtype=np.float64)

    res = {
        "label": label,
        "cmd": " ".join(cmd),
        "wall_s": round(wall_s, 2),
        "total_tf_steps": tot_steps,
        "tf_matches": tot_matches,
        "tf_match_pct": round(100.0 * tot_matches / tot_steps, 4),
        "worst_prompt": worst_prompt,
        "non_finite_logits": tot_nf,
        "tf_top5_cos_mean": round(float(cos_arr.mean()), 6),
        "tf_top5_cos_p01": round(float(np.percentile(cos_arr, 1)), 6),
        "tf_top5_cos_min": round(float(cos_arr.min()), 6),
        "step0_top5_cos_mean": round(float(np.mean(all_step0_cos)), 6),
        "corpus_bf16_ppl": round(bf16_corpus_ppl, 6),
        "corpus_cand_ppl": round(cand_corpus_ppl, 6),
        "corpus_ppl_delta_pct": round(corpus_delta_pct, 4),
        "single_prompt_ppl_mean_abs_pct": round(float(np.mean(ppl_abs_deltas)), 3),
    }
    print(
        f"[score:{label}] TF={res['tf_matches']}/{tot_steps} ({res['tf_match_pct']:.2f}%) "
        f"cos={res['tf_top5_cos_mean']:.6f} (p01={res['tf_top5_cos_p01']:.6f}) "
        f"PPL={res['corpus_cand_ppl']:.4f} ({res['corpus_ppl_delta_pct']:+.4f}%) "
        f"nan={tot_nf} wall={wall_s:.1f}s",
        flush=True,
    )
    return res


def run_bench_case(label: str, tier: str, work_dir: Path, extra_args: list[str],
                   gen: int = 256, chunk: int = 1024) -> dict[str, Any]:
    ctx_map = {"4k": 4096, "32k": 32768, "128k": 131072}
    out_json = work_dir / f"bench_{label}.json"
    cmd = [
        str(ENGINE_BIN),
        "--bench",
        str(C3K_PATH),
        str(PROMPT_DIR / f"prompt_{tier}.bin"),
        "--ctx", str(ctx_map[tier]),
        "--gen", str(gen),
        "--chunk", str(chunk),
        "--out", str(out_json),
    ] + extra_args
    print(f"\n[bench:{label}] {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env_cuda(), check=True, capture_output=True, text=True)
    wall_s = time.monotonic() - t0
    for ln in proc.stdout.splitlines():
        if ln.startswith("[bench]"):
            print("  " + ln, flush=True)
    data = json.loads(out_json.read_text())
    # Strip verbose gen_ids to keep summary JSON tidy
    data_compact = {k: v for k, v in data.items() if k != "gen_ids"}
    data_compact["label"] = label
    data_compact["tier"] = tier
    data_compact["cmd"] = " ".join(cmd)
    data_compact["wall_s"] = round(wall_s, 2)
    return data_compact


def stage_lever1_2():
    work_dir = Path("/tmp/tinker_gpu_l12")
    work_dir.mkdir(parents=True, exist_ok=True)
    dump_dir = work_dir / "routing_dump"
    if dump_dir.exists():
        shutil.rmtree(dump_dir)
    dump_dir.mkdir(parents=True)

    tasks_path, manifest, baseline_by_id = build_tasks_json(work_dir)
    gpu_start = query_gpu()

    # 1. Baseline eval WITH multi-domain routing & 4,165-step top-6 weight dump
    base_eval = run_eval_and_score(
        "base_dump", tasks_path, manifest, baseline_by_id, work_dir,
        ["--tinker-dump-routing", str(dump_dir)]
    )

    # Analyze multi-domain expert utilization across the 6 prompt categories + all 4,165 steps!
    cat_counts: dict[str, np.ndarray] = {}
    all_counts = np.zeros(2944, dtype=np.uint64)
    all_dec_counts = np.zeros(2944, dtype=np.uint64)
    all_weights = []

    for f_entry in manifest["files"]:
        pid = f_entry["id"]
        cat = baseline_by_id[pid]["category"]
        pfc = np.fromfile(dump_dir / f"{pid}_pf_counts.bin", dtype=np.uint64)
        dec = np.fromfile(dump_dir / f"{pid}_dec_counts.bin", dtype=np.uint64)
        tw = np.fromfile(dump_dir / f"{pid}_top6_weights.bin", dtype=np.float32)
        if tw.size > 0:
            all_weights.append(tw.reshape(-1, 23, 6))
        tot = pfc + dec
        all_counts += tot
        all_dec_counts += dec
        cat_counts[cat] = cat_counts.get(cat, np.zeros(2944, dtype=np.uint64)) + tot

    W_all = np.concatenate(all_weights, axis=0)  # [N_decode_steps, 23, 6]
    # Normalize each step's top-6 weights to share of top-6 sum
    W_norm = W_all / np.maximum(W_all.sum(axis=-1, keepdims=True), 1e-12)
    top4_share_per_layer = (W_norm[:, :, :4].sum(axis=-1).mean(axis=0) * 100.0)  # [23]
    rank56_share_per_layer = (W_norm[:, :, 4:].sum(axis=-1).mean(axis=0) * 100.0)  # [23]
    w1_share_per_layer = (W_norm[:, :, 0].mean(axis=0) * 100.0)

    # Map eslot 0..22 -> layer idx
    cfg = json.loads(Path("models/Nemotron-Labs-Cascade-3-30B-A3B/config.json").read_text())
    moe_lidx = [i for i, ch in enumerate(cfg["hybrid_override_pattern"]) if ch == "E"]

    per_layer_4165 = []
    for eslot in range(23):
        per_layer_4165.append({
            "eslot": eslot,
            "lidx": moe_lidx[eslot],
            "top4_mass_pct": round(float(top4_share_per_layer[eslot]), 2),
            "rank5_6_mass_pct": round(float(rank56_share_per_layer[eslot]), 2),
            "w1_mass_pct": round(float(w1_share_per_layer[eslot]), 2),
            "w5_mean_pct": round(float(W_norm[:, eslot, 4].mean() * 100.0), 2),
            "w6_mean_pct": round(float(W_norm[:, eslot, 5].mean() * 100.0), 2),
        })

    # Per-category utilization stats & cross-domain rank stability
    domain_stats = {}
    for cat, arr in sorted(cat_counts.items()) + [("ALL_20_PROMPTS", all_counts), ("ALL_20_DECODE_ONLY", all_dec_counts)]:
        mat = arr.reshape(23, 128)
        ginis = [gini(mat[e]) for e in range(23)]
        effs = [norm_entropy_eff(mat[e])[1] for e in range(23)]
        cov28 = float(np.mean([np.sort(mat[e])[::-1][:28].sum() / max(1, mat[e].sum()) for e in range(23)])) * 100.0
        cov64 = float(np.mean([np.sort(mat[e])[::-1][:64].sum() / max(1, mat[e].sum()) for e in range(23)])) * 100.0
        domain_stats[cat] = {
            "total_activations": int(arr.sum()),
            "zero_experts": int((arr == 0).sum()),
            "gini_min_med_max": [round(min(ginis), 4), round(float(np.median(ginis)), 4), round(max(ginis), 4)],
            "eff_experts_min_med_max": [round(min(effs), 1), round(float(np.median(effs)), 1), round(max(effs), 1)],
            "top28_cov_pct": round(cov28, 2),
            "top64_cov_pct": round(cov64, 2),
        }

    # Cross-domain stability pairs (code vs chat, code vs state, chat vs state, code vs terminal, etc.)
    cross_domain = {}
    cats = sorted(cat_counts.keys())
    for i in range(len(cats)):
        for j in range(i + 1, len(cats)):
            c1, c2 = cats[i], cats[j]
            m1, m2 = cat_counts[c1].reshape(23, 128), cat_counts[c2].reshape(23, 128)
            rhos = [spearman(m1[e], m2[e]) for e in range(23)]
            c25_leak = []
            for e in range(23):
                cold25 = np.argsort(m1[e])[:32]
                c25_leak.append(m2[e][cold25].sum() / max(1, m2[e].sum()))
            cross_domain[f"{c1}_vs_{c2}"] = {
                "spearman_med_23l": round(float(np.median(rhos)), 4),
                "c1_cold25_share_in_c2_pct": round(100.0 * float(np.mean(c25_leak)), 2),
            }

    # Pick the TRUE 12 sharpest mid/late layers (excluding eslot=0 L01!) from the 4,165-step dump!
    ranked_midlate = sorted([r for r in per_layer_4165 if r["eslot"] > 0], key=lambda x: -x["top4_mass_pct"])
    top6_eslots = [r["eslot"] for r in ranked_midlate[:6]]
    top12_eslots = [r["eslot"] for r in ranked_midlate[:12]]
    mask6 = sum(1 << e for e in top6_eslots)
    mask12 = sum(1 << e for e in top12_eslots)
    print(f"[lever2] True 4,165-step sharpest 12 mid/late eslots: {top12_eslots} (mask=0x{mask12:x})", flush=True)

    # 2. Live K=6->4 correctness sweeps vs tests/bf16_baseline/
    k4_evals = {
        "k4_6L_no_renorm": run_eval_and_score(
            "k4_6L_noren", tasks_path, manifest, baseline_by_id, work_dir,
            ["--tinker-k4-mask", f"0x{mask6:x}"]
        ),
        "k4_12L_no_renorm": run_eval_and_score(
            "k4_12L_noren", tasks_path, manifest, baseline_by_id, work_dir,
            ["--tinker-k4-mask", f"0x{mask12:x}"]
        ),
        "k4_12L_renorm": run_eval_and_score(
            "k4_12L_ren", tasks_path, manifest, baseline_by_id, work_dir,
            ["--tinker-k4-mask", f"0x{mask12:x}", "--tinker-k4-renorm"]
        ),
        "dyn_tau_008_no_renorm": run_eval_and_score(
            "dyn_tau008", tasks_path, manifest, baseline_by_id, work_dir,
            ["--tinker-dynamic-tau", "0.08"]
        ),
    }

    # 3. Quick 4k & 32k speed verification on k4_12L_no_renorm vs baseline
    benches = {
        "4k_base": run_bench_case("l2_4k_base", "4k", work_dir, []),
        "4k_k4_12L": run_bench_case("l2_4k_k4_12L", "4k", work_dir, ["--tinker-k4-mask", f"0x{mask12:x}"]),
        "32k_base": run_bench_case("l2_32k_base", "32k", work_dir, []),
        "32k_k4_12L": run_bench_case("l2_32k_k4_12L", "32k", work_dir, ["--tinker-k4-mask", f"0x{mask12:x}"]),
    }

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "gpu_start": gpu_start,
        "gpu_end": query_gpu(),
        "baseline_eval_with_dump": base_eval,
        "decode_steps_in_weight_dump": int(W_all.shape[0]),
        "multi_domain_utilization": domain_stats,
        "cross_domain_stability": cross_domain,
        "per_layer_4165_router_sharpness": per_layer_4165,
        "sharpest_6_midlate_eslots": top6_eslots,
        "sharpest_12_midlate_eslots": top12_eslots,
        "k4_correctness_sweeps_vs_bf16": k4_evals,
        "k4_speed_benches": benches,
    }
    Path("bench/tinker/gpu_lever1_2_routing_topk.json").write_text(json.dumps(out, indent=2))
    print("[lever1_2] Saved bench/tinker/gpu_lever1_2_routing_topk.json", flush=True)


def stage_lever1c():
    work_dir = Path("/tmp/tinker_gpu_l1c")
    work_dir.mkdir(parents=True, exist_ok=True)
    tasks_path, manifest, baseline_by_id = build_tasks_json(work_dir)
    gpu_start = query_gpu()

    # 1. Pure CPU AVX-512 accuracy + cold DDR5 bandwidth check for Q3_NL (3.50 bpw) and Q2_NL (2.50 bpw)
    cpu_checks = {}
    for bits in (3, 2):
        proc = subprocess.run(
            [str(ENGINE_BIN), "--test-cpu-shadow", str(C3K_PATH), str(bits), "8"],
            env=env_cuda(), check=True, capture_output=True, text=True,
        )
        print(proc.stdout.strip(), flush=True)
        cpu_checks[f"q{bits}_nl"] = proc.stdout.strip().splitlines()

    # 2. Full 4,165-step TF + 18-prompt PPL vs tests/bf16_baseline/
    evals = {
        "dual_res_q3_realistic_cache": run_eval_and_score(
            "shadow_q3_cache", tasks_path, manifest, baseline_by_id, work_dir,
            ["--tinker-cpu-shadow-bits", "3"], cache_mib=-1, cpu_share=1.0
        ),
        "dual_res_q3_worstcase_0slots_100pct_cpu": run_eval_and_score(
            "shadow_q3_0slots", tasks_path, manifest, baseline_by_id, work_dir,
            ["--tinker-cpu-shadow-bits", "3"], cache_mib=0, cpu_share=1.0
        ),
        "dual_res_q2_realistic_cache": run_eval_and_score(
            "shadow_q2_cache", tasks_path, manifest, baseline_by_id, work_dir,
            ["--tinker-cpu-shadow-bits", "2"], cache_mib=-1, cpu_share=1.0
        ),
    }

    # 3. Live 4k / 32k / 128k speed benchmarks!
    benches = {
        "4k_q3_shadow": run_bench_case("l1c_4k_q3", "4k", work_dir, ["--tinker-cpu-shadow-bits", "3"]),
        "32k_q3_shadow": run_bench_case("l1c_32k_q3", "32k", work_dir, ["--tinker-cpu-shadow-bits", "3"]),
        "128k_q3_shadow": run_bench_case("l1c_128k_q3", "128k", work_dir, ["--tinker-cpu-shadow-bits", "3"]),
        "4k_q2_shadow": run_bench_case("l1c_4k_q2", "4k", work_dir, ["--tinker-cpu-shadow-bits", "2"]),
        "32k_q2_shadow": run_bench_case("l1c_32k_q2", "32k", work_dir, ["--tinker-cpu-shadow-bits", "2"]),
    }

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "gpu_start": gpu_start,
        "gpu_end": query_gpu(),
        "cpu_avx512_microbench": cpu_checks,
        "correctness_vs_bf16_baseline": evals,
        "speed_benches": benches,
    }
    Path("bench/tinker/gpu_lever1c_shadow.json").write_text(json.dumps(out, indent=2))
    print("[lever1c] Saved bench/tinker/gpu_lever1c_shadow.json", flush=True)


def stage_lever3():
    work_dir = Path("/tmp/tinker_gpu_l3")
    work_dir.mkdir(parents=True, exist_ok=True)
    tasks_path, manifest, baseline_by_id = build_tasks_json(work_dir)
    gpu_start = query_gpu()

    # 1. Full 4,165-step TF + 18-prompt PPL vs tests/bf16_baseline/ for bounded Mamba-2 Q8_0 (+ BF16 dt[64])
    eval_mamba_q8 = run_eval_and_score(
        "mamba_q8_only", tasks_path, manifest, baseline_by_id, work_dir,
        ["--tinker-mamba-q8"]
    )
    # Also check composed stack correctness: Mamba Q8_0 + k4_12L_no_renorm (true 4,165-step sharpest 12 mid/late mask 0x7ef202)!
    eval_composed = run_eval_and_score(
        "composed_mq8_k4_12L", tasks_path, manifest, baseline_by_id, work_dir,
        ["--tinker-mamba-q8", "--tinker-k4-mask", "0x7ef202"]
    )

    # 2. Gate 3 §4.5 SSM drift check (M1 4,096 tok + M2 16k..128k+4096 FP32 SSM state boundedness!)
    drift_json = work_dir / "ssm_drift_mamba_q8.json"
    drift_cmd = [
        str(ENGINE_BIN),
        "--test-ssm-drift",
        str(C3K_PATH),
        str(PROMPT_DIR / "prompt_128k.bin"),
        str(PROMPT_DIR / "prompt_256k.bin"),
        "--skip-256k",
        "--tinker-mamba-q8",
        "--out", str(drift_json),
    ]
    print(f"\n[ssm-drift] {' '.join(drift_cmd)}", flush=True)
    t0 = time.monotonic()
    subprocess.run(drift_cmd, env=env_cuda(), check=True)
    drift_s = time.monotonic() - t0
    drift_data = json.loads(drift_json.read_text())
    drift_data["wall_s"] = round(drift_s, 2)

    # 3. Live 4k / 32k / 128k speed benchmarks: standalone Mamba Q8_0 AND Composed Stack (Mamba Q8_0 + k4_12L no-renorm)!
    benches = {
        "4k_mamba_q8": run_bench_case("l3_4k_mq8", "4k", work_dir, ["--tinker-mamba-q8"]),
        "4k_mamba_q8_profile": run_bench_case("l3_4k_mq8_prof", "4k", work_dir, ["--tinker-mamba-q8", "--profile"]),
        "32k_mamba_q8": run_bench_case("l3_32k_mq8", "32k", work_dir, ["--tinker-mamba-q8"]),
        "128k_mamba_q8": run_bench_case("l3_128k_mq8", "128k", work_dir, ["--tinker-mamba-q8"]),
        "4k_composed_mq8_k4_12L": run_bench_case("l3_4k_comp_k4", "4k", work_dir, ["--tinker-mamba-q8", "--tinker-k4-mask", "0x7ef202"]),
        "32k_composed_mq8_k4_12L": run_bench_case("l3_32k_comp_k4", "32k", work_dir, ["--tinker-mamba-q8", "--tinker-k4-mask", "0x7ef202"]),
        "128k_composed_mq8_k4_12L": run_bench_case("l3_128k_comp_k4", "128k", work_dir, ["--tinker-mamba-q8", "--tinker-k4-mask", "0x7ef202"]),
    }

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "gpu_start": gpu_start,
        "gpu_end": query_gpu(),
        "correctness_mamba_q8_vs_bf16": eval_mamba_q8,
        "correctness_composed_mq8_k4_12L_vs_bf16": eval_composed,
        "ssm_drift_m1_m2_128k": drift_data,
        "speed_benches": benches,
    }
    Path("bench/tinker/gpu_lever3_mamba_q8.json").write_text(json.dumps(out, indent=2))
    print("[lever3] Saved bench/tinker/gpu_lever3_mamba_q8.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["lever1_2", "lever1c", "lever3"])
    args = ap.parse_args()
    if args.stage == "lever1_2":
        stage_lever1_2()
    elif args.stage == "lever1c":
        stage_lever1c()
    elif args.stage == "lever3":
        stage_lever3()


if __name__ == "__main__":
    main()
