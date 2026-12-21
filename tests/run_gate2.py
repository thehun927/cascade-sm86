#!/usr/bin/env python3
"""Phase 2 Step 5 — Automated Gate 2 Evaluation & Scoring Harness.

Evaluates build/cascade_engine (BF16 sm_86) against frozen Phase 0 golden reference
(tests/golden_prompts.json + tests/golden_ref/) across all three hard Gate 2 criteria:
  1. Greedy token match >= 99% over 512-token generations on the golden set.
  2. Top-5 logit cosine >= 0.999 on short prompts (prompt_tokens <= 512).
  3. Perplexity delta within 1% vs reference.

Reports every prompt honestly and writes full structured evidence to
tests/phase2_gate2_results.json and docs/phase2_gate2.md.
"""

from __future__ import annotations

import argparse
import json
import math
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


def cosine(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom > 0.0 else 1.0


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


def score_prompt(ref: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    ref_ids: list[int] = ref["generated_ids"]
    cand_ids: list[int] = cand["generated_ids"]

    lcp = 0
    for a, b in zip(ref_ids, cand_ids):
        if a == b:
            lcp += 1
        else:
            break

    pos_matches = sum(1 for a, b in zip(ref_ids, cand_ids) if a == b)
    max_len = max(len(ref_ids), len(cand_ids))
    min_len = min(len(ref_ids), len(cand_ids))

    first_diff = None
    if lcp < max_len:
        fd: dict[str, Any] = {
            "step": lcp,
            "ref_id": ref_ids[lcp] if lcp < len(ref_ids) else None,
            "cand_id": cand_ids[lcp] if lcp < len(cand_ids) else None,
        }
        # If first diff falls inside first_steps_top5, record reference top-1/top-2 margin!
        if lcp < len(ref["first_steps_top5"]):
            r_top = ref["first_steps_top5"][lcp]
            fd["ref_top5_ids"] = r_top["token_ids"]
            fd["ref_top5_logits"] = r_top["logits"]
            fd["ref_top1_top2_margin"] = round(r_top["logits"][0] - r_top["logits"][1], 6)
        if lcp < len(cand["first_steps_top5"]):
            c_top = cand["first_steps_top5"][lcp]
            fd["cand_top5_ids"] = c_top["token_ids"]
            fd["cand_top5_logits"] = c_top["logits"]
        first_diff = fd

    # Top-5 logit cosine at reference top-5 token IDs
    step0_top5_cos = None
    matched_steps_top5_cos: list[float] = []
    all_steps_top5_cos: list[float] = []
    ref_steps = ref.get("first_steps_top5", [])
    got_at_ref = cand.get("got_logits_at_ref_top5", [])
    for s_idx in range(min(len(ref_steps), len(got_at_ref))):
        c_val = cosine(got_at_ref[s_idx], ref_steps[s_idx]["logits"])
        all_steps_top5_cos.append(c_val)
        if s_idx == 0:
            step0_top5_cos = c_val
        if s_idx <= lcp:
            matched_steps_top5_cos.append(c_val)

    # Perplexity delta
    ref_ppl = ref.get("prompt_ppl")
    cand_ppl = cand.get("prompt_ppl")
    ppl_delta_pct = None
    if ref_ppl is not None and cand_ppl is not None:
        ppl_delta_pct = abs(cand_ppl - ref_ppl) / ref_ppl * 100.0

    return {
        "id": ref["id"],
        "category": ref["category"],
        "prompt_tokens": ref["prompt_tokens"],
        "max_new_tokens": ref["max_new_tokens"],
        "ref_len": len(ref_ids),
        "cand_len": len(cand_ids),
        "exact_full_match": ref_ids == cand_ids,
        "lcp": lcp,
        "lcp_pct_of_ref": round(100.0 * lcp / len(ref_ids), 4) if ref_ids else 100.0,
        "pos_matches": pos_matches,
        "pos_match_pct_max": round(100.0 * pos_matches / max_len, 4) if max_len else 100.0,
        "pos_match_pct_min": round(100.0 * pos_matches / min_len, 4) if min_len else 100.0,
        "ref_stop_reason": ref["stop_reason"],
        "cand_stop_reason": cand["stop_reason"],
        "ref_eos_hit": ref["eos_token_hit"],
        "cand_eos_hit": cand["eos_token_hit"],
        "step0_top5_cos": round(step0_top5_cos, 8) if step0_top5_cos is not None else None,
        "matched_steps_top5_cos_min": round(min(matched_steps_top5_cos), 8) if matched_steps_top5_cos else None,
        "matched_steps_top5_cos_mean": round(float(np.mean(matched_steps_top5_cos)), 8) if matched_steps_top5_cos else None,
        "matched_steps_count": len(matched_steps_top5_cos),
        "ref_mean_nll": ref.get("prompt_mean_nll"),
        "cand_mean_nll": cand.get("prompt_mean_nll"),
        "ref_ppl": ref_ppl,
        "cand_ppl": cand_ppl,
        "ppl_delta_pct": round(ppl_delta_pct, 6) if ppl_delta_pct is not None else None,
        "prefill_s": round(float(cand["prefill_s"]), 4),
        "decode_s": round(float(cand["decode_s"]), 4),
        "decode_tok_per_s": round(float(cand["decode_tok_per_s"]), 3),
        "first_diff": first_diff,
    }


def write_markdown_report(report: dict[str, Any], md_path: Path) -> None:
    s = report["summary"]
    g = report["gate2_verdict"]
    lines = [
        "# Phase 2 — Gate 2 Verification Report (BF16 sm_86 Correctness Skeleton)",
        "",
        f"**Generated:** {report['generated_at']}  ",
        f"**Binary:** `{report['binary']}` (`sm_86`, BF16 safetensors end-to-end)  ",
        f"**Wall time:** `{report['wall_s']:.1f}s` (`{len(report['prompts'])}` prompts)  ",
        f"**GPU start:** `{report['gpu_start']['gpu']}` (`compute_apps={report['gpu_start']['compute_apps']}`)  ",
        f"**GPU end:** `{report['gpu_end']['gpu']}` (`compute_apps={report['gpu_end']['compute_apps']}`)  ",
        "",
        f"## Gate 2 Verdict: **{g['overall']}**",
        "",
        "| Criterion | Threshold | Measured | Status |",
        "|---|---|---|---|",
        f"| 1. Greedy token match (all 20 golden prompts, LCP / total ref tok) | >= 99.0% | **{s['all20_lcp_pct']:.2f}%** ({s['all20_lcp']}/{s['all20_ref_tokens']}; pos-match {s['all20_pos_pct']:.2f}%) | **{g['criterion1_greedy_all20']}** |",
        f"| 1b. Greedy token match (8 x 512-token flagship prompts, LCP / ref tok) | >= 99.0% | **{s['cap512_lcp_pct']:.2f}%** ({s['cap512_lcp']}/{s['cap512_ref_tokens']}; pos-match {s['cap512_pos_pct']:.2f}%) | **{g['criterion1_greedy_512']}** |",
        f"| 2. Top-5 logit cosine (18 short prompts, step-0 min / mean) | >= 0.999 | min **{s['short_step0_top5_cos_min']:.6f}** / mean **{s['short_step0_top5_cos_mean']:.6f}** (matched multi-step min **{s['short_matched_top5_cos_min']:.6f}**) | **{g['criterion2_top5_cos']}** |",
        f"| 3. Perplexity delta vs reference (18 short prompts, corpus / max-prompt) | <= 1.0% | corpus **{s['corpus_ppl_delta_pct']:.4f}%** (cand `{s['corpus_cand_ppl']:.6f}` vs ref `{s['corpus_ref_ppl']:.6f}`); max single-prompt **{s['max_prompt_ppl_delta_pct']:.4f}%** ({s['max_prompt_ppl_delta_id']}) | **{g['criterion3_ppl']}** |",
        "",
        "## Per-Prompt Results",
        "",
        "| Prompt ID | Prompt Tok | Max New | Ref / Cand Len | Exact | LCP (%) | Step-0 Top-5 Cos | Ref PPL | Cand PPL | PPL Delta (%) | First Diff |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in report["prompts"]:
        fd_str = "—"
        if r["first_diff"]:
            fd = r["first_diff"]
            m_str = f", margin={fd['ref_top1_top2_margin']}" if "ref_top1_top2_margin" in fd else ""
            fd_str = f"step {fd['step']}: {fd['cand_id']} vs {fd['ref_id']}{m_str}"
        ppl_r = f"{r['ref_ppl']:.4f}" if r["ref_ppl"] is not None else "—"
        ppl_c = f"{r['cand_ppl']:.4f}" if r["cand_ppl"] is not None else "—"
        ppl_d = f"{r['ppl_delta_pct']:.4f}%" if r["ppl_delta_pct"] is not None else "—"
        c0 = f"{r['step0_top5_cos']:.6f}" if r["step0_top5_cos"] is not None else "—"
        lines.append(
            f"| `{r['id']}` | {r['prompt_tokens']} | {r['max_new_tokens']} | {r['ref_len']} / {r['cand_len']} | "
            f"{'YES' if r['exact_full_match'] else 'no'} | {r['lcp']} ({r['lcp_pct_of_ref']:.1f}%) | {c0} | "
            f"{ppl_r} | {ppl_c} | {ppl_d} | {fd_str} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2 Step 5 Gate 2 evaluation harness")
    parser.add_argument("--bin", type=Path, default=Path("build/cascade_engine"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/Nemotron-Labs-Cascade-3-30B-A3B"))
    parser.add_argument("--prompts-file", type=Path, default=Path("tests/golden_prompts.json"))
    parser.add_argument("--ref-dir", type=Path, default=Path("tests/golden_ref"))
    parser.add_argument("--out-dir", type=Path, default=WORK_ROOT / "phase2_gate2_raw")
    parser.add_argument("--out-json", type=Path, default=Path("tests/phase2_gate2_results.json"))
    parser.add_argument("--out-md", type=Path, default=Path("docs/phase2_gate2.md"))
    parser.add_argument("--prompt-ids", nargs="*", default=None, help="Optional subset for quick smoke checks")
    parser.add_argument("--max-chunk", type=int, default=512)
    args = parser.parse_args()

    prompts_doc = json.loads(args.prompts_file.read_text())
    selected = prompts_doc["prompts"]
    if args.prompt_ids:
        wanted = set(args.prompt_ids)
        selected = [p for p in selected if p["id"] in wanted]

    max_needed_seq = max(p["prompt_tokens"] + p["max_new_tokens"] for p in selected)
    max_seq_len = ((max_needed_seq + 255) // 256) * 256

    tasks = {
        "max_seq_len": max_seq_len,
        "max_chunk_tokens": args.max_chunk,
        "eos_token_ids": prompts_doc["eos_token_ids"],
        "prompts": [],
    }
    refs_by_id: dict[str, dict[str, Any]] = {}
    for p in selected:
        ref = json.loads((args.ref_dir / f"{p['id']}.json").read_text())
        refs_by_id[p["id"]] = ref
        tasks["prompts"].append(
            {
                "id": p["id"],
                "input_ids": p["input_ids"],
                "max_new_tokens": p["max_new_tokens"],
                "compute_ppl": ref["prompt_ppl"] is not None,
                "ref_first_steps_top5_ids": [s["token_ids"] for s in ref["first_steps_top5"]],
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks_path = args.out_dir / "tasks.json"
    tasks_path.write_text(json.dumps(tasks))

    gpu_start = query_gpu()
    print(f"[gate2] Starting {len(selected)} prompts (max_seq_len={max_seq_len}, max_chunk={args.max_chunk})", flush=True)
    print(f"[gate2] GPU start: {gpu_start['gpu']} | apps={gpu_start['compute_apps']}", flush=True)

    t0 = time.perf_counter()
    subprocess.run([str(args.bin), "--eval-golden", str(args.model_dir), str(tasks_path), str(args.out_dir)], check=True)
    wall_s = time.perf_counter() - t0
    gpu_end = query_gpu()

    scored: list[dict[str, Any]] = []
    for p in selected:
        pid = p["id"]
        cand = json.loads((args.out_dir / f"{pid}.json").read_text())
        scored.append(score_prompt(refs_by_id[pid], cand))

    # Aggregates
    all_ref_tok = sum(r["ref_len"] for r in scored)
    all_max_tok = sum(max(r["ref_len"], r["cand_len"]) for r in scored)
    all_lcp = sum(r["lcp"] for r in scored)
    all_pos = sum(r["pos_matches"] for r in scored)

    p512 = [r for r in scored if r["max_new_tokens"] == 512]
    p512_ref_tok = sum(r["ref_len"] for r in p512)
    p512_max_tok = sum(max(r["ref_len"], r["cand_len"]) for r in p512)
    p512_lcp = sum(r["lcp"] for r in p512)
    p512_pos = sum(r["pos_matches"] for r in p512)

    short = [r for r in scored if r["prompt_tokens"] <= 512]
    short_s0_cos = [r["step0_top5_cos"] for r in short if r["step0_top5_cos"] is not None]
    short_m_cos = [r["matched_steps_top5_cos_min"] for r in short if r["matched_steps_top5_cos_min"] is not None]

    ppl_rows = [r for r in scored if r["ppl_delta_pct"] is not None]
    # Token-weighted corpus NLL/PPL
    ref_nll_tot = sum(r["ref_mean_nll"] * (r["prompt_tokens"] - 1) for r in ppl_rows)
    cand_nll_tot = sum(r["cand_mean_nll"] * (r["prompt_tokens"] - 1) for r in ppl_rows)
    nll_tok_tot = sum(r["prompt_tokens"] - 1 for r in ppl_rows)
    corpus_ref_ppl = math.exp(ref_nll_tot / nll_tok_tot) if nll_tok_tot > 0 else 0.0
    corpus_cand_ppl = math.exp(cand_nll_tot / nll_tok_tot) if nll_tok_tot > 0 else 0.0
    corpus_ppl_delta_pct = abs(corpus_cand_ppl - corpus_ref_ppl) / corpus_ref_ppl * 100.0 if corpus_ref_ppl > 0 else 0.0
    max_ppl_row = max(ppl_rows, key=lambda r: r["ppl_delta_pct"]) if ppl_rows else None

    summary = {
        "n_prompts": len(scored),
        "exact_full_match_count": sum(1 for r in scored if r["exact_full_match"]),
        "all20_ref_tokens": all_ref_tok,
        "all20_lcp": all_lcp,
        "all20_lcp_pct": round(100.0 * all_lcp / all_ref_tok, 4) if all_ref_tok else 0.0,
        "all20_pos_matches": all_pos,
        "all20_pos_pct": round(100.0 * all_pos / all_max_tok, 4) if all_max_tok else 0.0,
        "cap512_count": len(p512),
        "cap512_ref_tokens": p512_ref_tok,
        "cap512_lcp": p512_lcp,
        "cap512_lcp_pct": round(100.0 * p512_lcp / p512_ref_tok, 4) if p512_ref_tok else 0.0,
        "cap512_pos_matches": p512_pos,
        "cap512_pos_pct": round(100.0 * p512_pos / p512_max_tok, 4) if p512_max_tok else 0.0,
        "short_count": len(short),
        "short_step0_top5_cos_min": round(min(short_s0_cos), 8) if short_s0_cos else 0.0,
        "short_step0_top5_cos_mean": round(float(np.mean(short_s0_cos)), 8) if short_s0_cos else 0.0,
        "short_matched_top5_cos_min": round(min(short_m_cos), 8) if short_m_cos else 0.0,
        "ppl_prompt_count": len(ppl_rows),
        "corpus_ref_ppl": round(corpus_ref_ppl, 6),
        "corpus_cand_ppl": round(corpus_cand_ppl, 6),
        "corpus_ppl_delta_pct": round(corpus_ppl_delta_pct, 6),
        "max_prompt_ppl_delta_pct": max_ppl_row["ppl_delta_pct"] if max_ppl_row else 0.0,
        "max_prompt_ppl_delta_id": max_ppl_row["id"] if max_ppl_row else None,
        "mean_prompt_ppl_delta_pct": round(float(np.mean([r["ppl_delta_pct"] for r in ppl_rows])), 6) if ppl_rows else 0.0,
    }

    c1_all = "PASS" if summary["all20_lcp_pct"] >= 99.0 else "FAIL"
    c1_512 = "PASS" if (not p512 or summary["cap512_lcp_pct"] >= 99.0) else "FAIL"
    c2_cos = "PASS" if (short_s0_cos and summary["short_step0_top5_cos_min"] >= 0.999 and summary["short_matched_top5_cos_min"] >= 0.999) else "FAIL"
    c3_ppl = "PASS" if (ppl_rows and summary["corpus_ppl_delta_pct"] <= 1.0 and summary["max_prompt_ppl_delta_pct"] <= 1.0) else "FAIL"
    overall = "PASS" if all(x == "PASS" for x in (c1_all, c1_512, c2_cos, c3_ppl)) else "FAIL"

    verdict = {
        "criterion1_greedy_all20": c1_all,
        "criterion1_greedy_512": c1_512,
        "criterion2_top5_cos": c2_cos,
        "criterion3_ppl": c3_ppl,
        "overall": overall,
    }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "binary": str(args.bin),
        "model_dir": str(args.model_dir),
        "wall_s": round(wall_s, 2),
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
        "summary": summary,
        "gate2_verdict": verdict,
        "prompts": scored,
    }

    if not args.prompt_ids:
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")
        write_markdown_report(report, args.out_md)
        print(f"\n[gate2] Wrote {args.out_json} and {args.out_md}", flush=True)

    print("\n=== GATE 2 SUMMARY ===")
    print(json.dumps({"summary": summary, "gate2_verdict": verdict}, indent=2))
    for r in scored:
        fd_str = f" diff@{r['first_diff']['step']}({r['first_diff']['cand_id']}!={r['first_diff']['ref_id']})" if r["first_diff"] else ""
        print(
            f"  {r['id']:26s} exact={str(r['exact_full_match']):5s} "
            f"lcp={r['lcp']:3d}/{r['ref_len']:3d} ({r['lcp_pct_of_ref']:6.2f}%) "
            f"cos0={str(r['step0_top5_cos']):>10s} ppl_d={str(r['ppl_delta_pct']):>8s}%{fd_str}"
        )

    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
