#!/usr/bin/env python3
"""Carbon Condition Diagnostic Runner — Direct Our Engine vs PT-CUDA rpr=off Traces + 4,165-Step Cosine.

Strict specification (from docs/PHASE2_GATE2_CARBON_REVIEW.md):
  Part 1 (--part traces):
    Direct L=0..51 layer-by-layer trace, Our Engine vs PT-CUDA rpr=off (NOT via CPU oracle):
      (a) code_04_think_algo prefill (T=50)
      (b) chat_01_instruct_short teacher-forced steps 0..34
      (c) term_01_systemd_debug teacher-forced steps 0..14 (CPU ref-cand=2.000 > 1.0, plus PT-CPU check)
      (d) code_01_python_bugfix teacher-forced steps 0..233 (CPU ref-cand=0.875 >= 0.75, non-shared)
    Records per-layer output rel_l2, Mamba ssm_state rel_l2, all 23 MoE top-6 expert sets,
    exact router selection score rank-6/7 gap |c6 - c7| on BOTH PT-CUDA and Our Engine at every flip,
    and flags ANY non-routing layer jump.

  Part 2 (--part cos4165):
    Computes exact teacher-forced top-5 logit cosine across all 4,165 steps (mean, p01, min, per-prompt)
    for Our Engine vs Phase 0 CPU BF16 reference, plus direct Our Engine vs PT-CUDA rpr=off
    4,165-step TF agreement, and generates tests/phase2_gate2_traces.json + docs/phase2_gate2_traces.md.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer, DynamicCache

sys.path.insert(0, str(Path("tools").resolve()))
from generate_golden_ref import load_mmap_model  # type: ignore
from pt_cuda_runner import load_cuda_mmap_model  # type: ignore


# Scratch directories for prompts and raw run outputs: repo-relative by
# default (<repo>/work/...), overridable via SLUICE_WORK_DIR /
# SLUICE_BENCH_PROMPTS_DIR / SLUICE_PHASE1_PROMPTS_DIR (docs/DEVELOPMENT.md).
import os

WORK_ROOT = Path(os.environ.get("SLUICE_WORK_DIR", Path(__file__).resolve().parents[1] / "work"))


WORK_DIR = WORK_ROOT / "phase2_traces"
MODEL_DIR = Path("models/Nemotron-Labs-Cascade-3-30B-A3B")
PROMPTS_FILE = Path("tests/golden_prompts.json")
REF_DIR = Path("tests/golden_ref")
ENGINE_BIN = Path("build/cascade_engine")


def cosine_vec(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / denom) if denom > 0.0 else 1.0


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a.astype(np.float64) - b.astype(np.float64)) / (np.linalg.norm(b.astype(np.float64)) + 1e-12))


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


def load_moe_biases() -> dict[int, np.ndarray]:
    wmap = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {s: safe_open(MODEL_DIR / s, framework="pt", device="cpu") for s in sorted(set(wmap.values()))}
    biases: dict[int, np.ndarray] = {}
    for k, sh in wmap.items():
        if k.endswith("e_score_correction_bias"):
            lidx = int(k.split(".")[2])
            biases[lidx] = shards[sh].get_tensor(k).float().numpy()
    return biases


def router_rank67_gap(rlogits_1d: np.ndarray, bias_1d: np.ndarray) -> dict[str, Any]:
    """Compute exact selection scores c = sigmoid(router_logits) + e_score_correction_bias and |c6 - c7|."""
    rl = rlogits_1d.astype(np.float64)
    sig = 1.0 / (1.0 + np.exp(-rl))
    c = sig + bias_1d.astype(np.float64)
    order = np.argsort(c)[::-1]
    top8_ids = [int(x) for x in order[:8]]
    top8_c = [round(float(c[x]), 7) for x in order[:8]]
    return {
        "top6_set": sorted(top8_ids[:6]),
        "rank6_id": top8_ids[5],
        "rank7_id": top8_ids[6],
        "c6": top8_c[5],
        "c7": top8_c[6],
        "gap_c6_c7": round(float(c[order[5]] - c[order[6]]), 7),
        "top8_ids": top8_ids,
        "top8_c": top8_c,
    }


def trace_one_prompt_vs_pt_cuda(
    pid: str,
    input_ids: list[int],
    feed_tokens: list[int],
    pt_model: Any,
    moe_biases: dict[int, np.ndarray],
    dump_ssm_all: bool = True,
    ssm_steps: list[int] | None = None,
    per_token_prefill_analysis: bool = False,
) -> dict[str, Any]:
    """Run our CUDA engine --trace-steps and PT-CUDA rpr=off with L=0..51 hooks, comparing directly."""
    n_steps = 1 + len(feed_tokens)
    T_prompt = len(input_ids)
    max_seq = ((T_prompt + len(feed_tokens) + 255) // 256) * 256
    ssm_step_set = set(range(n_steps)) if dump_ssm_all else set(ssm_steps or [0, n_steps - 1])

    case_dir = WORK_DIR / f"raw_{pid}_{n_steps}"
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)

    spec = {
        "id": pid,
        "max_seq_len": max_seq,
        "input_ids": input_ids,
        "feed_tokens": feed_tokens,
        "dump_ssm_all_steps": dump_ssm_all,
        "ssm_steps": sorted(ssm_step_set),
    }
    spec_path = case_dir / "spec.json"
    spec_path.write_text(json.dumps(spec))

    # 1. Run OUR CUDA engine (wait: PT-CUDA model is NOT loaded during our engine run?
    #    No, pass pt_model=None when running engine first, or unload/run engine before loading PT-CUDA!)
    raise RuntimeError("Call trace_batch_direct instead so GPU memory never overlaps!")


def run_engine_trace(pid: str, input_ids: list[int], feed_tokens: list[int],
                     dump_ssm_all: bool, ssm_steps: list[int], case_dir: Path) -> None:
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    max_seq = ((len(input_ids) + len(feed_tokens) + 255) // 256) * 256
    spec = {
        "id": pid,
        "max_seq_len": max_seq,
        "input_ids": input_ids,
        "feed_tokens": feed_tokens,
        "dump_ssm_all_steps": dump_ssm_all,
        "ssm_steps": sorted(set(ssm_steps)),
    }
    spec_path = case_dir / "spec.json"
    spec_path.write_text(json.dumps(spec))
    subprocess.run([str(ENGINE_BIN), "--trace-steps", str(MODEL_DIR), str(spec_path), str(case_dir)], check=True)


def compare_with_pt_cuda(
    pid: str,
    input_ids: list[int],
    feed_tokens: list[int],
    pt_model: Any,
    moe_biases: dict[int, np.ndarray],
    case_dir: Path,
    ssm_step_set: set[int],
    per_token_prefill: bool = False,
) -> dict[str, Any]:
    """Replay the exact same steps on PT-CUDA rpr=off with L=0..51 hooks and compare directly against case_dir."""
    n_steps = 1 + len(feed_tokens)
    T_prompt = len(input_ids)
    dev = torch.device("cuda")
    layer_types = [lay.block_type for lay in pt_model.model.layers]
    moe_layer_ids = [i for i, t in enumerate(layer_types) if t == "moe"]
    mamba_layer_ids = [i for i, t in enumerate(layer_types) if t == "linear_attention"]
    attn_layer_ids = [i for i, t in enumerate(layer_types) if t == "full_attention"]

    # Per-step hook capture buffers (overwritten each step to keep RAM tiny!)
    step_layer_out: dict[int, np.ndarray] = {}
    step_rlogits: dict[int, np.ndarray] = {}
    step_topk_idx: dict[int, np.ndarray] = {}
    step_norm_f: list[np.ndarray] = []

    handles = []
    for lidx, lay in enumerate(pt_model.model.layers):
        handles.append(
            lay.register_forward_hook(
                lambda _m, _i, o, li=lidx: step_layer_out.__setitem__(li, o.detach().float().cpu().numpy())
            )
        )
        if lay.block_type == "moe":
            def make_g_hook(li: int):
                def _h(_m, _i, o):
                    r_lg, _tw, tidx = o
                    step_rlogits[li] = r_lg.detach().float().cpu().numpy()
                    step_topk_idx[li] = tidx.detach().to(torch.int32).cpu().numpy()
                return _h
            handles.append(lay.mixer.gate.register_forward_hook(make_g_hook(lidx)))
    handles.append(
        pt_model.model.norm_f.register_forward_hook(
            lambda _m, _i, o: step_norm_f.append(o.detach().float().cpu().numpy())
        )
    )

    steps_summary = []
    all_router_flips = []
    suspicious_non_routing_jumps = []
    prefill_per_token_detail = None

    try:
        cache = DynamicCache(config=pt_model.config)
        with torch.inference_mode():
            for s in range(n_steps):
                step_layer_out.clear()
                step_rlogits.clear()
                step_topk_idx.clear()
                step_norm_f.clear()

                if s == 0:
                    t_in = torch.tensor([input_ids], dtype=torch.long, device=dev)
                    out = pt_model(t_in, cache=cache, use_cache=True, logits_to_keep=(0 if per_token_prefill else 1))
                    pt_last_logits = out.logits[0, -1, :].float().cpu().numpy()
                    pt_all_logits = out.logits[0].float().cpu().numpy() if per_token_prefill else None
                    T = T_prompt
                else:
                    t_in = torch.tensor([[feed_tokens[s - 1]]], dtype=torch.long, device=dev)
                    out = pt_model(t_in, cache=cache, use_cache=True, logits_to_keep=1)
                    pt_last_logits = out.logits[0, -1, :].float().cpu().numpy()
                    pt_all_logits = None
                    T = 1
                del out

                our_last_logits = np.fromfile(case_dir / f"s{s:03d}_last_logits.bin", dtype=np.float32)
                our_nf = np.fromfile(case_dir / f"s{s:03d}_norm_f.bin", dtype=np.float32).reshape(1, T, 2688)
                pt_nf = step_norm_f[0]

                layer_rel_l2: list[float] = []
                mamba_ssm_rel_l2: dict[str, float] = {}
                step_flips: list[dict[str, Any]] = []
                prev_rel = 0.0

                # For per-token prefill analysis (code_04_think_algo), track per-token rel_l2 across L=0..51
                tok_rel_matrix = np.zeros((52, T), dtype=np.float64) if (per_token_prefill and s == 0) else None
                tok_flip_events = [] if (per_token_prefill and s == 0) else None

                for lidx in range(52):
                    pt_o = step_layer_out[lidx]  # [1, T, 2688]
                    our_o = np.fromfile(case_dir / f"s{s:03d}_L{lidx:02d}_out.bin", dtype=np.float32).reshape(pt_o.shape)
                    rl2 = rel_l2(our_o, pt_o)
                    layer_rel_l2.append(round(rl2, 7))

                    if tok_rel_matrix is not None:
                        for ti in range(T):
                            tok_rel_matrix[lidx, ti] = rel_l2(our_o[0, ti], pt_o[0, ti])

                    ltype = layer_types[lidx]
                    layer_had_flip = False
                    if ltype == "moe":
                        pt_rl = step_rlogits[lidx]  # [T, 128]
                        our_rl = np.fromfile(case_dir / f"s{s:03d}_L{lidx:02d}_rlogits.bin", dtype=np.float32).reshape(pt_rl.shape)
                        pt_idx = step_topk_idx[lidx]  # [T, 6]
                        our_idx = np.fromfile(case_dir / f"s{s:03d}_L{lidx:02d}_topk_idx.bin", dtype=np.int32).reshape(pt_idx.shape)
                        bias = moe_biases[lidx]
                        for ti in range(T):
                            pset = sorted(int(x) for x in pt_idx[ti].tolist())
                            oset = sorted(int(x) for x in our_idx[ti].tolist())
                            if pset != oset:
                                layer_had_flip = True
                                pt_r = router_rank67_gap(pt_rl[ti], bias)
                                our_r = router_rank67_gap(our_rl[ti], bias)
                                pre_tok_rel = (
                                    float(tok_rel_matrix[lidx - 1, ti])
                                    if (tok_rel_matrix is not None and lidx > 0)
                                    else prev_rel
                                )
                                ev = {
                                    "step": s,
                                    "tok_in_step": ti,
                                    "layer": lidx,
                                    "pt_set": pset,
                                    "our_set": oset,
                                    "dropped_from_pt": sorted(set(pset) - set(oset)),
                                    "added_by_ours": sorted(set(oset) - set(pset)),
                                    "pt_gap_c6_c7": pt_r["gap_c6_c7"],
                                    "our_gap_c6_c7": our_r["gap_c6_c7"],
                                    "min_gap_c6_c7": min(pt_r["gap_c6_c7"], our_r["gap_c6_c7"]),
                                    "pre_flip_layer_rel_l2": round(pre_tok_rel, 7),
                                    "post_flip_layer_rel_l2": round(
                                        float(tok_rel_matrix[lidx, ti]) if tok_rel_matrix is not None else rl2, 7
                                    ),
                                    "rlogits_rel_l2": round(rel_l2(our_rl[ti], pt_rl[ti]), 7),
                                }
                                step_flips.append(ev)
                                all_router_flips.append(ev)
                                if tok_flip_events is not None:
                                    tok_flip_events.append(ev)

                    elif ltype == "linear_attention" and s in ssm_step_set:
                        pt_ssm = cache.get_recurrent_state(lidx).detach().float().cpu().numpy()
                        our_ssm = np.fromfile(case_dir / f"s{s:03d}_L{lidx:02d}_ssm.bin", dtype=np.float32).reshape(pt_ssm.shape)
                        mamba_ssm_rel_l2[str(lidx)] = round(rel_l2(our_ssm, pt_ssm), 7)

                    # Jump detector: flag any layer jumping sharply WITHOUT a routing flip!
                    # Criteria: jump > 5e-3 absolute AND > 2.5x previous layer's rel_l2 (with no MoE flip at this layer)
                    if not layer_had_flip and (rl2 - prev_rel > 5e-3) and (rl2 > 2.5 * max(prev_rel, 1e-4)):
                        suspicious_non_routing_jumps.append({
                            "step": s,
                            "layer": lidx,
                            "layer_type": ltype,
                            "prev_rel_l2": round(prev_rel, 7),
                            "cur_rel_l2": round(rl2, 7),
                            "ratio": round(rl2 / max(prev_rel, 1e-9), 3),
                        })

                    # Also check per-token non-routing jumps during prefill (code_04_think_algo)!
                    if tok_rel_matrix is not None and lidx > 0:
                        flipped_toks_here = {ev["tok_in_step"] for ev in step_flips if ev["layer"] == lidx}
                        for ti in range(T):
                            if ti in flipped_toks_here:
                                continue
                            pr_t = float(tok_rel_matrix[lidx - 1, ti])
                            cr_t = float(tok_rel_matrix[lidx, ti])
                            if (cr_t - pr_t > 1e-2) and (cr_t > 3.0 * max(pr_t, 5e-4)):
                                suspicious_non_routing_jumps.append({
                                    "step": s,
                                    "tok_in_step": ti,
                                    "layer": lidx,
                                    "layer_type": ltype,
                                    "prev_rel_l2": round(pr_t, 7),
                                    "cur_rel_l2": round(cr_t, 7),
                                    "ratio": round(cr_t / max(pr_t, 1e-9), 3),
                                })

                    prev_rel = rl2

                # Top-5 logit comparison at this step
                pt_order = np.argsort(pt_last_logits)[::-1][:5]
                our_order = np.argsort(our_last_logits)[::-1][:5]
                steps_summary.append({
                    "step": s,
                    "T": T,
                    "layer_rel_l2": layer_rel_l2,
                    "layer_51_rel_l2": layer_rel_l2[-1],
                    "norm_f_rel_l2": round(rel_l2(our_nf, pt_nf), 7),
                    "last_logits_rel_l2": round(rel_l2(our_last_logits, pt_last_logits), 7),
                    "last_logits_top5_cos": round(cosine_vec(our_last_logits[pt_order], pt_last_logits[pt_order]), 8),
                    "pt_argmax": int(pt_order[0]),
                    "our_argmax": int(our_order[0]),
                    "argmax_match": int(pt_order[0]) == int(our_order[0]),
                    "pt_top5_ids": [int(x) for x in pt_order],
                    "pt_top5_logits": [round(float(pt_last_logits[x]), 5) for x in pt_order],
                    "our_top5_ids": [int(x) for x in our_order],
                    "our_top5_logits": [round(float(our_last_logits[x]), 5) for x in our_order],
                    "mamba_ssm_rel_l2": mamba_ssm_rel_l2,
                    "num_router_flips": len(step_flips),
                    "router_flips": step_flips,
                })

                # Per-token NLL breakdown on prefill (for code_04_think_algo!)
                if per_token_prefill and s == 0 and pt_all_logits is not None and tok_rel_matrix is not None:
                    # Compute our engine's per-token logits via lm_head on our_nf (FP32) to match engine's exact NLL
                    w_lm = pt_model.lm_head.weight.detach()
                    our_nf_gpu = torch.from_numpy(our_nf[0]).to(device=dev, dtype=torch.bfloat16)
                    # Exact FP32 matmul (matches linear_bf16_to_f32!)
                    our_all_logits = F.linear(our_nf_gpu.float(), w_lm.float()).cpu().numpy()
                    pt_nlls = []
                    our_nlls = []
                    for ti in range(T - 1):
                        tgt = input_ids[ti + 1]
                        pn = float(F.cross_entropy(torch.from_numpy(pt_all_logits[ti : ti + 1]), torch.tensor([tgt])).item())
                        on = float(F.cross_entropy(torch.from_numpy(our_all_logits[ti : ti + 1]), torch.tensor([tgt])).item())
                        pt_nlls.append(pn)
                        our_nlls.append(on)
                    nll_diffs = [on - pn for on, pn in zip(our_nlls, pt_nlls)]
                    # Rank tokens by |nll_diff|
                    top_nll_toks = []
                    flips_by_tok: dict[int, list[dict[str, Any]]] = {}
                    for ev in (tok_flip_events or []):
                        flips_by_tok.setdefault(ev["tok_in_step"], []).append(ev)
                    for ti in np.argsort(np.abs(nll_diffs))[::-1][:10]:
                        ti = int(ti)
                        t_flips = flips_by_tok.get(ti, [])
                        first_f = t_flips[0] if t_flips else None
                        top_nll_toks.append({
                            "tok": ti,
                            "target_id": input_ids[ti + 1],
                            "pt_nll": round(pt_nlls[ti], 5),
                            "our_nll": round(our_nlls[ti], 5),
                            "nll_diff": round(nll_diffs[ti], 5),
                            "layer51_rel_l2": round(float(tok_rel_matrix[51, ti]), 6),
                            "num_flips_on_tok": len(t_flips),
                            "first_flip": first_f,
                        })
                    prefill_per_token_detail = {
                        "T": T,
                        "pt_mean_nll": round(float(np.mean(pt_nlls)), 6),
                        "our_mean_nll": round(float(np.mean(our_nlls)), 6),
                        "mean_nll_diff": round(float(np.mean(our_nlls) - np.mean(pt_nlls)), 6),
                        "pt_ppl": round(math.exp(float(np.mean(pt_nlls))), 6),
                        "our_ppl": round(math.exp(float(np.mean(our_nlls))), 6),
                        "top_nll_diff_tokens": top_nll_toks,
                        "per_layer_max_tok_rel_l2": [round(float(tok_rel_matrix[l].max()), 6) for l in range(52)],
                        "per_layer_worst_tok": [int(tok_rel_matrix[l].argmax()) for l in range(52)],
                    }
    finally:
        for h in handles:
            h.remove()
        del cache
        torch.cuda.empty_cache()

    return {
        "prompt_id": pid,
        "n_steps": n_steps,
        "T_prompt": T_prompt,
        "total_router_flips": len(all_router_flips),
        "first_router_flip": all_router_flips[0] if all_router_flips else None,
        "suspicious_non_routing_jumps_count": len(suspicious_non_routing_jumps),
        "suspicious_non_routing_jumps": suspicious_non_routing_jumps[:50],
        "prefill_per_token_detail": prefill_per_token_detail,
        "steps": steps_summary,
    }


def run_part_traces(prompts_doc: dict[str, Any], refs_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out_file = WORK_DIR / "part1_traces.json"
    by_id = {p["id"]: p for p in prompts_doc["prompts"]}
    moe_biases = load_moe_biases()

    # Exact trace plan covering Carbon's required cases + all Item 3(c) cases:
    # 1. code_04_think_algo prefill (T=50, step 0)
    # 2. chat_01_instruct_short TF steps 0..34 (all 35 steps + all 23 SSM states every step)
    # 3. term_01_systemd_debug TF steps 0..14 (all 15 steps + all 23 SSM states every step)
    # 4. code_01_python_bugfix TF steps 0..233 (all 234 steps; SSM states at 0, every 25, and 228..233)
    cases = [
        ("code_04_think_algo", [], True, [0], True),
        ("chat_01_instruct_short", refs_by_id["chat_01_instruct_short"]["generated_ids"][:34], True, list(range(35)), False),
        ("term_01_systemd_debug", refs_by_id["term_01_systemd_debug"]["generated_ids"][:14], True, list(range(15)), False),
        (
            "code_01_python_bugfix",
            refs_by_id["code_01_python_bugfix"]["generated_ids"][:233],
            False,
            sorted(set([0] + list(range(25, 234, 25)) + list(range(228, 234)))),
            False,
        ),
    ]

    # Step A: run OUR CUDA engine --trace-steps for all 4 cases FIRST (clean VRAM, zero overlap with PyTorch!)
    case_dirs: dict[str, Path] = {}
    for pid, feed, dump_ssm_all, ssm_steps, _ in cases:
        cdir = WORK_DIR / f"ours_{pid}"
        case_dirs[pid] = cdir
        print(f"\n[traces-ours] Tracing {pid} (prompt={len(by_id[pid]['input_ids'])}, decode_steps={len(feed)})...", flush=True)
        run_engine_trace(pid, by_id[pid]["input_ids"], feed, dump_ssm_all, ssm_steps, cdir)

    # Step B: load PT-CUDA rpr=off ONCE and compare all 4 cases directly L=0..51!
    print("\n[traces-pt] Loading Official PT-CUDA rpr=off once for direct L=0..51 comparison...", flush=True)
    pt_model, pt_info = load_cuda_mmap_model(MODEL_DIR, attn_implementation="sdpa", allow_bf16_rpr=False)
    print(f"[traces-pt] Loaded in {pt_info['load_seconds']}s, VRAM free={pt_info['vram_free_mib']} MiB", flush=True)

    trace_results: dict[str, Any] = {}
    for pid, feed, dump_ssm_all, ssm_steps, per_tok in cases:
        t0 = time.perf_counter()
        print(f"\n[traces-cmp] Comparing {pid} directly vs PT-CUDA rpr=off...", flush=True)
        res = compare_with_pt_cuda(
            pid,
            by_id[pid]["input_ids"],
            feed,
            pt_model,
            moe_biases,
            case_dirs[pid],
            set(ssm_steps),
            per_token_prefill=per_tok,
        )
        trace_results[pid] = res
        last_s = res["steps"][-1]
        ff = res["first_router_flip"]
        print(
            f"  [{pid}] done in {time.perf_counter()-t0:.1f}s | steps={res['n_steps']} | "
            f"total_router_flips={res['total_router_flips']} | "
            f"suspicious_non_routing_jumps={res['suspicious_non_routing_jumps_count']} | "
            f"final_step L51_rel={last_s['layer_51_rel_l2']:.4e} logits_rel={last_s['last_logits_rel_l2']:.4e} "
            f"top5_cos={last_s['last_logits_top5_cos']:.6f} pt_arg={last_s['pt_argmax']} our_arg={last_s['our_argmax']}",
            flush=True,
        )
        if ff:
            print(
                f"    FIRST router flip: step={ff['step']} tok={ff['tok_in_step']} L={ff['layer']} "
                f"pt_gap={ff['pt_gap_c6_c7']:.6f} our_gap={ff['our_gap_c6_c7']:.6f} "
                f"pre_rel={ff['pre_flip_layer_rel_l2']:.4e} -> post_rel={ff['post_flip_layer_rel_l2']:.4e}",
                flush=True,
            )
        if res["suspicious_non_routing_jumps_count"] > 0:
            print(f"    WARNING: NON-ROUTING JUMPS DETECTED: {res['suspicious_non_routing_jumps'][:5]}", flush=True)
        # Clean up large raw .bin files immediately after comparison!
        shutil.rmtree(case_dirs[pid], ignore_errors=True)

    del pt_model
    gc.collect()
    torch.cuda.empty_cache()

    # Step C: For term_01_systemd_debug step 14 (shared mismatch vs CPU at gap=2.000!),
    # also run a quick PT-CUDA rpr=off vs PT-CPU layer trace at steps 0..14 to confirm router flip vs CPU!
    print("\n[traces-cpu] Checking term_01_systemd_debug steps 0..14 (PT-CUDA rpr=off vs PT-CPU BF16)...", flush=True)
    # Run PT-CPU on term_01 steps 0..14 and record all 23 MoE top-6 sets + L=0..51 outputs
    cpu_model, _ = load_mmap_model(MODEL_DIR, num_threads=8, attn_implementation="sdpa")
    t1_in = by_id["term_01_systemd_debug"]["input_ids"]
    t1_feed = refs_by_id["term_01_systemd_debug"]["generated_ids"][:14]
    cpu_rlogits: dict[tuple[int, int], np.ndarray] = {}
    cpu_topk: dict[tuple[int, int], np.ndarray] = {}
    cpu_outs: dict[tuple[int, int], np.ndarray] = {}
    cur_s = {"s": 0}
    hs = []
    for li, lay in enumerate(cpu_model.model.layers):
        hs.append(lay.register_forward_hook(lambda _m, _i, o, l=li: cpu_outs.__setitem__((cur_s["s"], l), o.detach().float().cpu().numpy().copy())))
        if lay.block_type == "moe":
            def mk(l: int):
                def _h(_m, _i, o):
                    cpu_rlogits[(cur_s["s"], l)] = o[0].detach().float().cpu().numpy().copy()
                    cpu_topk[(cur_s["s"], l)] = o[2].detach().to(torch.int32).cpu().numpy().copy()
                return _h
            hs.append(lay.mixer.gate.register_forward_hook(mk(li)))
    with torch.inference_mode():
        cc = DynamicCache(config=cpu_model.config)
        for s in range(15):
            cur_s["s"] = s
            if s == 0:
                _ = cpu_model(torch.tensor([t1_in], dtype=torch.long), cache=cc, use_cache=True, logits_to_keep=1)
            else:
                _ = cpu_model(torch.tensor([[t1_feed[s - 1]]], dtype=torch.long), cache=cc, use_cache=True, logits_to_keep=1)
    for h in hs:
        h.remove()
    del cpu_model, cc
    gc.collect()

    # Re-run our engine on term_01 steps 0..14 (takes 4s) and compare against PT-CPU!
    t1_cdir = WORK_DIR / "ours_term01_vs_cpu"
    run_engine_trace("term_01_systemd_debug", t1_in, t1_feed, False, [0, 14], t1_cdir)
    t1_vs_cpu_flips = []
    t1_vs_cpu_s14_layers = []
    for s in range(15):
        T = len(t1_in) if s == 0 else 1
        prev_r = 0.0
        for lidx in range(52):
            co = cpu_outs[(s, lidx)]
            oo = np.fromfile(t1_cdir / f"s{s:03d}_L{lidx:02d}_out.bin", dtype=np.float32).reshape(co.shape)
            r = rel_l2(oo, co)
            if s == 14:
                t1_vs_cpu_s14_layers.append(round(r, 7))
            if (s, lidx) in cpu_topk:
                c_idx = cpu_topk[(s, lidx)]
                o_idx = np.fromfile(t1_cdir / f"s{s:03d}_L{lidx:02d}_topk_idx.bin", dtype=np.int32).reshape(c_idx.shape)
                c_rl = cpu_rlogits[(s, lidx)]
                o_rl = np.fromfile(t1_cdir / f"s{s:03d}_L{lidx:02d}_rlogits.bin", dtype=np.float32).reshape(c_rl.shape)
                bias = moe_biases[lidx]
                for ti in range(T):
                    cs = sorted(int(x) for x in c_idx[ti].tolist())
                    os_ = sorted(int(x) for x in o_idx[ti].tolist())
                    if cs != os_:
                        cr = router_rank67_gap(c_rl[ti], bias)
                        orr = router_rank67_gap(o_rl[ti], bias)
                        t1_vs_cpu_flips.append({
                            "step": s, "tok": ti, "layer": lidx,
                            "cpu_gap_c6_c7": cr["gap_c6_c7"], "our_gap_c6_c7": orr["gap_c6_c7"],
                            "pre_rel": round(prev_r, 6), "post_rel": round(r, 6),
                        })
            prev_r = r
    shutil.rmtree(t1_cdir, ignore_errors=True)
    trace_results["term_01_systemd_debug_vs_cpu"] = {
        "total_flips_steps_0_to_14": len(t1_vs_cpu_flips),
        "step14_flips": [f for f in t1_vs_cpu_flips if f["step"] == 14],
        "first_flip_overall": t1_vs_cpu_flips[0] if t1_vs_cpu_flips else None,
        "step14_layer_rel_l2": t1_vs_cpu_s14_layers,
    }
    print(
        f"  [term_01 vs CPU] total_flips={len(t1_vs_cpu_flips)}, "
        f"step14_flips={len(trace_results['term_01_systemd_debug_vs_cpu']['step14_flips'])}, "
        f"step14 L0={t1_vs_cpu_s14_layers[0]:.4e} -> L51={t1_vs_cpu_s14_layers[-1]:.4e}",
        flush=True,
    )

    out_file.write_text(json.dumps(trace_results, indent=2) + "\n")
    print(f"\n[traces] Saved {out_file}", flush=True)
    return trace_results


def run_part_cos4165(prompts_doc: dict[str, Any], refs_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out_file = WORK_DIR / "part2_cos4165.json"
    if out_file.exists():
        print(f"[cos4165] Loading cached {out_file}", flush=True)
        return json.loads(out_file.read_text())

    all_prompts = prompts_doc["prompts"]

    # Step 1: Replay CPU BF16 across all 20 prompts to capture exact ref_top5 (ids + logits) at ALL 4,165 steps
    cpu_top5_file = WORK_DIR / "cpu_all4165_top5.json"
    if cpu_top5_file.exists():
        print(f"[cos4165] Loading cached {cpu_top5_file}", flush=True)
        cpu_top5 = json.loads(cpu_top5_file.read_text())
    else:
        print("\n=== Part 2a: Capturing CPU BF16 top-5 logits across ALL 20 prompts (4,165 steps) ===", flush=True)
        cpu_model, _ = load_mmap_model(MODEL_DIR, num_threads=8, attn_implementation="sdpa")
        cpu_top5 = {}
        for idx, p in enumerate(all_prompts, 1):
            pid = p["id"]
            ref_gen = refs_by_id[pid]["generated_ids"]
            t0 = time.perf_counter()
            step_ids = []
            step_vals = []
            with torch.inference_mode():
                cache = DynamicCache(config=cpu_model.config)
                out = cpu_model(torch.tensor([p["input_ids"]], dtype=torch.long), cache=cache, use_cache=True, logits_to_keep=1)
                lg = out.logits[0, -1, :].float()
                for s in range(len(ref_gen)):
                    if s > 0:
                        out = cpu_model(torch.tensor([[ref_gen[s - 1]]], dtype=torch.long), cache=cache, use_cache=True, logits_to_keep=1)
                        lg = out.logits[0, -1, :].float()
                    vals, idxs = torch.topk(lg, k=5)
                    step_ids.append([int(x) for x in idxs.tolist()])
                    step_vals.append([round(float(x), 6) for x in vals.tolist()])
            del cache
            gc.collect()
            cpu_top5[pid] = {"ids": step_ids, "logits": step_vals}
            print(f"  [CPU-TOP5 {idx:02d}/20] {pid:26s} {len(ref_gen):3d} steps ({time.perf_counter()-t0:.1f}s)", flush=True)
        del cpu_model
        gc.collect()
        cpu_top5_file.write_text(json.dumps(cpu_top5))

    # Step 2: Run Our CUDA Engine --eval-teacher-forced with ref_all_steps_top5_ids across ALL 20 prompts!
    print("\n=== Part 2b: Running Our CUDA Engine TF top-5 logit capture (all 4,165 steps) ===", flush=True)
    raw_dir = WORK_DIR / "ours_tf_cos_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    max_needed = max(p["prompt_tokens"] + len(refs_by_id[p["id"]]["generated_ids"]) for p in all_prompts)
    max_seq_len = ((max_needed + 255) // 256) * 256
    tasks = {
        "max_seq_len": max_seq_len,
        "max_chunk_tokens": 512,
        "prompts": [
            {
                "id": p["id"],
                "input_ids": p["input_ids"],
                "ref_generated_ids": refs_by_id[p["id"]]["generated_ids"],
                "ref_all_steps_top5_ids": cpu_top5[p["id"]]["ids"],
            }
            for p in all_prompts
        ],
    }
    tasks_path = raw_dir / "tasks.json"
    tasks_path.write_text(json.dumps(tasks))
    subprocess.run([str(ENGINE_BIN), "--eval-teacher-forced", str(MODEL_DIR), str(tasks_path), str(raw_dir)], check=True)

    # Step 3: Score all 4,165 top-5 cosines
    all_cos: list[float] = []
    per_prompt_cos = []
    worst_steps = []
    for p in all_prompts:
        pid = p["id"]
        ours_p = json.loads((raw_dir / f"{pid}_tf.json").read_text())
        ref_vals = cpu_top5[pid]["logits"]
        got_vals = ours_p["got_logits_at_ref_top5"]
        assert len(ref_vals) == len(got_vals)
        p_cos = []
        for s in range(len(ref_vals)):
            c = cosine_vec(np.asarray(got_vals[s]), np.asarray(ref_vals[s]))
            p_cos.append(c)
            all_cos.append(c)
            if c < 0.999:
                worst_steps.append({"prompt_id": pid, "step": s, "top5_cos": round(c, 8)})
        arr = np.asarray(p_cos, dtype=np.float64)
        per_prompt_cos.append({
            "id": pid,
            "steps": len(p_cos),
            "mean": round(float(arr.mean()), 8),
            "p01": round(float(np.percentile(arr, 1)), 8),
            "min": round(float(arr.min()), 8),
            "below_0_995": int((arr < 0.995).sum()),
            "below_0_999": int((arr < 0.999).sum()),
        })

    arr_all = np.asarray(all_cos, dtype=np.float64)
    worst_steps.sort(key=lambda x: x["top5_cos"])
    res = {
        "total_steps": len(all_cos),
        "mean": round(float(arr_all.mean()), 8),
        "median": round(float(np.median(arr_all)), 8),
        "p05": round(float(np.percentile(arr_all, 5)), 8),
        "p01": round(float(np.percentile(arr_all, 1)), 8),
        "min": round(float(arr_all.min()), 8),
        "count_ge_0_999": int((arr_all >= 0.999).sum()),
        "count_ge_0_995": int((arr_all >= 0.995).sum()),
        "count_lt_0_995": int((arr_all < 0.995).sum()),
        "per_prompt": per_prompt_cos,
        "worst_10_steps": worst_steps[:10],
    }
    out_file.write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"\n[cos4165] ALL 4,165 STEPS: mean={res['mean']:.8f}, p01={res['p01']:.8f}, "
        f"min={res['min']:.8f}, <0.995 count={res['count_lt_0_995']}",
        flush=True,
    )
    return res


def compute_direct_tf_agreement() -> dict[str, Any]:
    diag = json.loads(Path("tests/phase2_gate2_diagnostics.json").read_text())
    ours_raw = {p["id"]: p for p in diag["exp2_raw_ours"]["prompts"]}
    pt_raw = {p["id"]: p for p in diag["exp2_raw_pt"]["prompts"]}
    tot_steps = 0
    agree_exact = 0
    both_ref = 0
    both_same_alt = 0
    both_diff_alt = 0
    only_ours_miss = 0
    only_pt_miss = 0
    per_prompt = []
    for pid, op in ours_raw.items():
        n = op["total_steps"]
        om = {m["step"]: m["cand_id"] for m in op["mismatches"]}
        pm = {m["step"]: m["cand_id"] for m in pt_raw[pid]["mismatches"]}
        pa = 0
        for s in range(n):
            tot_steps += 1
            ino, inp = s in om, s in pm
            if not ino and not inp:
                both_ref += 1
                agree_exact += 1
                pa += 1
            elif ino and inp:
                if om[s] == pm[s]:
                    both_same_alt += 1
                    agree_exact += 1
                    pa += 1
                else:
                    both_diff_alt += 1
            elif ino:
                only_ours_miss += 1
            else:
                only_pt_miss += 1
        per_prompt.append({"id": pid, "steps": n, "direct_agree": pa, "direct_agree_pct": round(100.0 * pa / n, 4)})
    return {
        "total_steps": tot_steps,
        "direct_agree": agree_exact,
        "direct_agree_pct": round(100.0 * agree_exact / tot_steps, 4),
        "both_match_ref": both_ref,
        "both_same_alt": both_same_alt,
        "both_diff_alt": both_diff_alt,
        "only_ours_miss": only_ours_miss,
        "only_pt_miss": only_pt_miss,
        "per_prompt": per_prompt,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Carbon's direct L=0..51 trace condition + 4,165-step cosine")
    parser.add_argument("--part", choices=["traces", "cos4165", "all"], required=True)
    args = parser.parse_args()

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    prompts_doc = json.loads(PROMPTS_FILE.read_text())
    refs_by_id = {p["id"]: json.loads((REF_DIR / f"{p['id']}.json").read_text()) for p in prompts_doc["prompts"]}

    gpu_start = query_gpu()
    print(f"[carbon-trace] GPU start: {gpu_start['gpu']} | apps={gpu_start['compute_apps']}", flush=True)

    if args.part in ("traces", "all"):
        run_part_traces(prompts_doc, refs_by_id)
    if args.part in ("cos4165", "all"):
        run_part_cos4165(prompts_doc, refs_by_id)

    gpu_end = query_gpu()
    print(f"[carbon-trace] GPU end: {gpu_end['gpu']} | apps={gpu_end['compute_apps']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
