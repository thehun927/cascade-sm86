#!/usr/bin/env python3
"""Freeze the verified Phase 2 BF16 sm_86 baseline into tests/bf16_baseline/ for Phase 3.

Honors Carbon's quantization-camouflage rule: Phase 3 IQ4 work will be measured directly
against this frozen BF16 engine baseline (never against the CPU oracle directly).

Materializes from verified Phase 2 Step 5b (Gate 2 AR/PPL) and Step 5d (4,165-step TF)
artifacts, asserting 100% consistency with tests/phase2_gate2_results.json and
tests/phase2_gate2_traces.json before writing.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from transformers import AutoTokenizer


# Scratch directories for prompts and raw run outputs: repo-relative by
# default (<repo>/work/...), overridable via SLUICE_WORK_DIR /
# SLUICE_BENCH_PROMPTS_DIR / SLUICE_PHASE1_PROMPTS_DIR (docs/DEVELOPMENT.md).
import os

WORK_ROOT = Path(os.environ.get("SLUICE_WORK_DIR", Path(__file__).resolve().parents[1] / "work"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def main() -> int:
    model_dir = Path("models/Nemotron-Labs-Cascade-3-30B-A3B")
    prompts_doc = json.loads(Path("tests/golden_prompts.json").read_text())
    ref_dir = Path("tests/golden_ref")
    ar_raw_dir = WORK_ROOT / "phase2_gate2_raw"
    tf_raw_dir = WORK_ROOT / "phase2_traces" / "ours_tf_cos_raw"
    cpu_top5_all = json.loads((WORK_ROOT / "phase2_traces" / "cpu_all4165_top5.json").read_text())
    gate2_doc = json.loads(Path("tests/phase2_gate2_results.json").read_text())
    traces_doc = json.loads(Path("tests/phase2_gate2_traces.json").read_text())
    bin_path = Path("build/cascade_engine")
    out_dir = Path("tests/bf16_baseline")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(model_dir)
    gate2_by_id = {p["id"]: p for p in gate2_doc["prompts"]}

    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    git_branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    bin_sha256 = sha256_file(bin_path)

    source_hashes = {}
    for p in sorted(list(Path("src").glob("*")) + list(Path("kernels").glob("*")) + [Path("CMakeLists.txt")]):
        if p.is_file():
            source_hashes[str(p)] = sha256_file(p)

    file_manifest: list[dict[str, Any]] = []
    tot_ar_gen = 0
    tot_tf_steps = 0
    tot_tf_matches_vs_cpu = 0
    eos11_cnt = 0
    eos2_cnt = 0
    cap_cnt = 0
    ppl_nll_weighted = 0.0
    ppl_tok_count = 0

    for p in prompts_doc["prompts"]:
        pid = p["id"]
        ref = json.loads((ref_dir / f"{pid}.json").read_text())
        ar = json.loads((ar_raw_dir / f"{pid}.json").read_text())
        tf = json.loads((tf_raw_dir / f"{pid}_tf.json").read_text())
        g2 = gate2_by_id[pid]

        # Hard consistency assertions against committed Gate 2 & trace evidence
        assert ar["generated_tokens"] == g2["cand_len"], f"AR len mismatch on {pid}"
        assert ar["stop_reason"] == g2["cand_stop_reason"], f"stop_reason mismatch on {pid}"
        assert ar["eos_token_hit"] == g2["cand_eos_hit"], f"eos mismatch on {pid}"
        if g2["cand_ppl"] is not None:
            assert abs(ar["prompt_ppl"] - g2["cand_ppl"]) < 1e-5, f"PPL mismatch on {pid}"

        ref_gen: list[int] = ref["generated_ids"]
        assert tf["total_steps"] == len(ref_gen), f"TF step count mismatch on {pid}"
        probe_ids: list[list[int]] = cpu_top5_all[pid]["ids"]
        bf16_probe_logits: list[list[float]] = tf["got_logits_at_ref_top5"]
        assert len(probe_ids) == len(ref_gen) == len(bf16_probe_logits), f"Probe length mismatch on {pid}"

        # Reconstruct our BF16 engine's exact teacher-forced argmax at every step 0..R-1
        mm_by_step = {int(m["step"]): m for m in tf["mismatches"]}
        tf_bf16_argmax = [
            int(mm_by_step[s]["cand_id"]) if s in mm_by_step else int(ref_gen[s])
            for s in range(len(ref_gen))
        ]
        assert sum(1 for a, b in zip(tf_bf16_argmax, ref_gen) if a == b) == tf["matches"]

        tot_ar_gen += ar["generated_tokens"]
        tot_tf_steps += tf["total_steps"]
        tot_tf_matches_vs_cpu += tf["matches"]
        if ar["eos_token_hit"] == 11:
            eos11_cnt += 1
        elif ar["eos_token_hit"] == 2:
            eos2_cnt += 1
        else:
            cap_cnt += 1
        if ar["prompt_mean_nll"] is not None:
            ppl_nll_weighted += ar["prompt_mean_nll"] * (p["prompt_tokens"] - 1)
            ppl_tok_count += p["prompt_tokens"] - 1

        rec = {
            "schema_version": 1,
            "id": pid,
            "category": p["category"],
            "mode": p["mode"],
            "prompt_tokens": p["prompt_tokens"],
            "max_new_tokens": p["max_new_tokens"],
            "input_ids": p["input_ids"],
            "autoregressive": {
                "generated_tokens": ar["generated_tokens"],
                "generated_ids": ar["generated_ids"],
                "decoded_text": tok.decode(ar["generated_ids"], skip_special_tokens=False),
                "stop_reason": ar["stop_reason"],
                "eos_token_hit": ar["eos_token_hit"],
                "prompt_mean_nll": ar["prompt_mean_nll"],
                "prompt_ppl": ar["prompt_ppl"],
                "prompt_last_top64": ar["prompt_last_top64"],
                "first_steps_top5": ar["first_steps_top5"],
            },
            "teacher_forced": {
                "total_steps": tf["total_steps"],
                "matches_vs_cpu_oracle": tf["matches"],
                "match_pct_vs_cpu_oracle": round(float(tf["match_pct"]), 4),
                "prefix_ref_generated_ids": ref_gen,
                "bf16_argmax_ids": tf_bf16_argmax,
                "probe_top5_token_ids": probe_ids,
                "bf16_logits_at_probe_top5": bf16_probe_logits,
                "mismatches_vs_cpu_oracle": tf["mismatches"],
            },
        }

        pf_path = out_dir / f"{pid}.json"
        pf_path.write_text(json.dumps(rec, indent=2) + "\n")
        file_manifest.append({
            "id": pid,
            "path": str(pf_path),
            "bytes": pf_path.stat().st_size,
            "sha256": sha256_file(pf_path),
            "ar_generated_tokens": ar["generated_tokens"],
            "prompt_ppl": ar["prompt_ppl"],
            "tf_steps": tf["total_steps"],
            "tf_matches_vs_cpu": tf["matches"],
        })

    corpus_bf16_ppl = round(math.exp(ppl_nll_weighted / ppl_tok_count), 6)
    assert abs(corpus_bf16_ppl - gate2_doc["summary"]["corpus_cand_ppl"]) < 1e-4
    assert tot_tf_steps == 4165 and tot_tf_matches_vs_cpu == 4108

    manifest = {
        "schema_version": 1,
        "purpose": "Frozen Phase 2 BF16 sm_86 engine baseline for Phase 3 IQ4 quantization regression testing (Carbon camouflage rule).",
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "git_branch": git_branch,
        "engine_commit": git_head,
        "binary_path": str(bin_path),
        "binary_sha256": bin_sha256,
        "source_sha256": source_hashes,
        "model": {
            "model_id": prompts_doc["model_id"],
            "model_revision": prompts_doc["model_revision"],
            "weight_source": "models/Nemotron-Labs-Cascade-3-30B-A3B (HF safetensors, 13 shards, 6,243 tensors, BF16 + F32 router bias)",
        },
        "build_and_precision": {
            "cuda_arch": "sm_86",
            "cuda_toolkit": "13.5.79",
            "compiler": "g++ 16.2.1",
            "cublas_math_mode": "CUBLAS_PEDANTIC_MATH | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION (CUBLAS_COMPUTE_32F_PEDANTIC)",
            "residual_stream": "BF16",
            "rmsnorm": "FP32 variance and weight multiply -> BF16",
            "attention": "NoPE GQA (32Q/2KV, head_dim=128), BF16 KV cache, FP32 online softmax",
            "moe": "FP32 router linear + sigmoid + F32 e_score_correction_bias top-6, unbiased norm (sum+1e-20), scale 2.5, HF-exact BF16 index_add_ ascending expert-ID 0..127, shared relu2 scale 1.0",
            "mamba2": "BF16 conv1d+SiLU and dt softplus boundaries, FP32 selective scan and FP32 SSM state [64,64,128], FP32 gated group RMSNorm (norm_before_gate=False)",
            "lm_head": "BF16 weights -> FP32 logits",
        },
        "generation_settings": {
            "decoding": "strict greedy argmax",
            "max_seq_len": 10240,
            "max_chunk_tokens": 512,
            "eos_token_ids": prompts_doc["eos_token_ids"],
            "primary_eos_token_id": prompts_doc["primary_eos_token_id"],
            "prompts_file": "tests/golden_prompts.json",
        },
        "gpu_state": {
            "gate2_ar_run_start": gate2_doc["gpu_start"],
            "gate2_ar_run_end": gate2_doc["gpu_end"],
            "tf_4165_run": traces_doc["gpu"],
            "freeze_time": query_gpu(),
        },
        "verified_gate2_amended_metrics": {
            "gate2_ruling": "PASS (amended criteria C1''/C2''/C3'', Attila-approved 2026-12-19)",
            "c1_tf_match_vs_cpu": f"{tot_tf_matches_vs_cpu}/{tot_tf_steps} ({100.0 * tot_tf_matches_vs_cpu / tot_tf_steps:.4f}%)",
            "c1_direct_tf_agree_vs_pt_cuda_rpr_off": f"{traces_doc['direct_tf_agreement_4165']['direct_agree']}/{traces_doc['direct_tf_agreement_4165']['total_steps']} ({traces_doc['direct_tf_agreement_4165']['direct_agree_pct']:.4f}%)",
            "c1_unexplained_high_gap_mismatches": 0,
            "c2_step0_top5_cos_min": gate2_doc["summary"]["short_step0_top5_cos_min"],
            "c2_tf_4165_top5_cos_mean": traces_doc["tf_top5_cosine_4165"]["mean"],
            "c2_tf_4165_top5_cos_p01": traces_doc["tf_top5_cosine_4165"]["p01"],
            "c3_corpus_bf16_ppl": corpus_bf16_ppl,
            "c3_corpus_ppl_delta_vs_cpu_pct": gate2_doc["summary"]["corpus_ppl_delta_pct"],
            "c3_corpus_ppl_delta_vs_pt_cuda_rpr_off_pct": 0.0997,
        },
        "baseline_summary": {
            "num_prompts": len(file_manifest),
            "total_ar_generated_tokens": tot_ar_gen,
            "ar_stop_eos_11": eos11_cnt,
            "ar_stop_eos_2": eos2_cnt,
            "ar_stop_max_new_tokens": cap_cnt,
            "ppl_prompt_count": 18,
            "corpus_bf16_ppl": corpus_bf16_ppl,
            "total_tf_steps": tot_tf_steps,
            "total_baseline_bytes": sum(f["bytes"] for f in file_manifest),
        },
        "files": file_manifest,
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    total_mb = sum(f["bytes"] for f in file_manifest) / 1e6
    print(f"[freeze] Froze {len(file_manifest)} BF16 baseline prompt files ({total_mb:.2f} MB) + {manifest_path}")
    print(f"[freeze] Binary SHA-256: {bin_sha256}")
    print(f"[freeze] Corpus BF16 PPL: {corpus_bf16_ppl}, TF steps: {tot_tf_steps}, AR tokens: {tot_ar_gen}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
