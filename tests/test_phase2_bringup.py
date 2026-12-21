#!/usr/bin/env python3
"""Phase 2 Step 4 per-layer bring-up test driver against frozen micro_oracle.npz."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


# Scratch directories for prompts and raw run outputs: repo-relative by
# default (<repo>/work/...), overridable via SLUICE_WORK_DIR /
# SLUICE_BENCH_PROMPTS_DIR / SLUICE_PHASE1_PROMPTS_DIR (docs/DEVELOPMENT.md).
import os

WORK_ROOT = Path(os.environ.get("SLUICE_WORK_DIR", Path(__file__).resolve().parents[1] / "work"))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    return float(np.dot(af, bf) / denom) if denom > 0 else 1.0


def topk_cosine(got: np.ndarray, ref: np.ndarray, k: int = 5) -> tuple[float, list[int], list[int]]:
    ref_top = np.argsort(ref)[::-1][:k]
    got_top = np.argsort(got)[::-1][:k]
    return cosine(got[ref_top], ref[ref_top]), [int(x) for x in got_top], [int(x) for x in ref_top]


def check_tensor(label: str, got: np.ndarray, ref: np.ndarray, min_cos: float, max_rel_l2: float) -> bool:
    assert got.shape == ref.shape, f"{label}: shape mismatch got={got.shape} ref={ref.shape}"
    max_abs = float(np.abs(got - ref).max())
    rel_l2 = float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-12))
    cos = cosine(got, ref)
    ok = (cos >= min_cos) and (rel_l2 <= max_rel_l2) and np.all(np.isfinite(got))
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {label:36s} max_abs={max_abs:10.4e} rel_l2={rel_l2:10.4e} cos={cos:.8f}")
    return ok


def run_foundation(bin_path: Path, model_dir: Path, all_core: bool) -> bool:
    print("=== Step 4a: Loader + Embeddings + RMSNorm + LM Head ===")
    oracle = np.load("tests/golden_ref/micro_oracle.npz")
    meta = json.loads(Path("tests/golden_ref/micro_oracle_meta.json").read_text())

    io_dir = WORK_ROOT / "phase2_4a"
    io_dir.mkdir(parents=True, exist_ok=True)

    np.array(meta["input_ids"], dtype=np.int32).tofile(io_dir / "prefill_input_ids.bin")
    np.array([meta["prefill_next_token_id"]], dtype=np.int32).tofile(io_dir / "decode1_input_ids.bin")
    oracle["prefill__layer_51_moe"].astype(np.float32).tofile(io_dir / "prefill_layer51_in.bin")
    oracle["decode1__layer_51_moe"].astype(np.float32).tofile(io_dir / "decode1_layer51_in.bin")

    cmd = [str(bin_path), "--test-foundation", str(model_dir), str(io_dir)]
    if all_core:
        cmd.append("--all-core")
    subprocess.run(cmd, check=True)

    ok = True
    for tag in ("prefill", "decode1"):
        ref_emb = oracle[f"{tag}__embeddings"]
        got_emb = np.fromfile(io_dir / f"{tag}_embeddings_out.bin", dtype=np.float32).reshape(ref_emb.shape)
        ok &= check_tensor(f"{tag}__embeddings", got_emb, ref_emb, min_cos=0.9999999, max_rel_l2=1e-6)

        ref_nf = oracle[f"{tag}__norm_f"]
        got_nf = np.fromfile(io_dir / f"{tag}_norm_f_out.bin", dtype=np.float32).reshape(ref_nf.shape)
        ok &= check_tensor(f"{tag}__norm_f", got_nf, ref_nf, min_cos=0.999999, max_rel_l2=1e-3)

        ref_lg = oracle[f"{tag}__last_logits"]
        got_lg = np.fromfile(io_dir / f"{tag}_last_logits_out.bin", dtype=np.float32).reshape(ref_lg.shape)
        ok &= check_tensor(f"{tag}__last_logits", got_lg, ref_lg, min_cos=0.99999, max_rel_l2=5e-3)
        t5_cos, got_top5, ref_top5 = topk_cosine(got_lg, ref_lg, k=5)
        arg_ok = got_top5[0] == ref_top5[0]
        print(f"       {tag} top5_cos={t5_cos:.8f} argmax={got_top5[0]} (ref={ref_top5[0]}) top5={got_top5} (ref={ref_top5})")
        ok &= arg_ok and (t5_cos >= 0.9999)

    print(f"Step 4a verdict: {'PASS' if ok else 'FAIL'}")
    return ok


def run_attention(bin_path: Path, model_dir: Path) -> bool:
    print("=== Step 4b: NoPE GQA Attention Layers {5, 12, 19, 26, 33, 42} ===")
    frozen = np.load("tests/golden_ref/micro_oracle.npz")
    fixture = np.load("tests/phase2_layer_inputs.npz")
    attn_layers = [5, 12, 19, 26, 33, 42]

    io_dir = WORK_ROOT / "phase2_4b"
    io_dir.mkdir(parents=True, exist_ok=True)

    for lidx in attn_layers:
        in_idx = lidx - 1
        for tag in ("prefill", "decode1"):
            in_key = f"{tag}__layer_{in_idx:02d}_mamba"
            fixture[in_key].astype(np.float32).tofile(io_dir / f"{tag}_layer{lidx}_in.bin")

    subprocess.run([str(bin_path), "--test-attention", str(model_dir), str(io_dir)], check=True)

    ok = True
    for lidx in attn_layers:
        for tag in ("prefill", "decode1"):
            out_key = f"{tag}__layer_{lidx:02d}_attention"
            # Layer 5 compares directly against FROZEN micro_oracle.npz!
            ref_src = frozen if out_key in frozen.files else fixture
            ref_out = ref_src[out_key]
            got_out = np.fromfile(io_dir / f"{tag}_layer{lidx}_out.bin", dtype=np.float32).reshape(ref_out.shape)
            tag_src = "FROZEN" if ref_src is frozen else "fixture"
            ok &= check_tensor(f"{out_key} ({tag_src})", got_out, ref_out, min_cos=0.9999, max_rel_l2=1e-2)

            for kv in ("k_cache", "v_cache"):
                kv_key = f"{tag}__layer_{lidx:02d}_attn_{kv}"
                kv_src = frozen if kv_key in frozen.files else fixture
                ref_kv = kv_src[kv_key]
                got_kv = np.fromfile(io_dir / f"{tag}_layer{lidx}_{kv}.bin", dtype=np.float32).reshape(ref_kv.shape)
                tag_kv = "FROZEN" if kv_src is frozen else "fixture"
                ok &= check_tensor(f"{kv_key} ({tag_kv})", got_kv, ref_kv, min_cos=0.9999, max_rel_l2=1e-2)

    print(f"Step 4b verdict: {'PASS' if ok else 'FAIL'}")
    return ok


def run_moe(bin_path: Path, model_dir: Path) -> bool:
    print("=== Step 4c: MoE Layers {1, 6, 51} (HF-exact BF16 index_add_ routed-expert accumulation) ===")
    frozen = np.load("tests/golden_ref/micro_oracle.npz")
    fixture = np.load("tests/phase2_layer_inputs.npz")

    io_dir = WORK_ROOT / "phase2_4c"
    io_dir.mkdir(parents=True, exist_ok=True)

    # Layer 1 input = frozen layer_00_mamba; Layer 6 input = frozen layer_05_attention; Layer 51 input = fixture layer_50_mamba
    inputs = {
        1: (frozen, "layer_00_mamba"),
        6: (frozen, "layer_05_attention"),
        51: (fixture, "layer_50_mamba"),
    }
    for lidx, (src, suffix) in inputs.items():
        for tag in ("prefill", "decode1"):
            src[f"{tag}__{suffix}"].astype(np.float32).tofile(io_dir / f"{tag}_layer{lidx}_in.bin")

    subprocess.run([str(bin_path), "--test-moe", str(model_dir), str(io_dir)], check=True)

    ok = True
    for lidx in (1, 6, 51):
        for tag in ("prefill", "decode1"):
            pfx = f"{tag}__layer_{lidx:02d}_moe"
            ref_out = frozen[pfx]
            got_out = np.fromfile(io_dir / f"{tag}_layer{lidx}_out.bin", dtype=np.float32).reshape(ref_out.shape)
            ok &= check_tensor(f"{pfx} (FROZEN)", got_out, ref_out, min_cos=0.9999, max_rel_l2=1e-2)

            ref_rl = frozen[f"{pfx}_router_logits"]
            got_rl = np.fromfile(io_dir / f"{tag}_layer{lidx}_router_logits.bin", dtype=np.float32).reshape(ref_rl.shape)
            ok &= check_tensor(f"{pfx}_router_logits", got_rl, ref_rl, min_cos=0.9999999, max_rel_l2=1e-5)

            ref_idx = frozen[f"{pfx}_topk_indices"]
            ref_w = frozen[f"{pfx}_topk_weights"]
            got_idx = np.fromfile(io_dir / f"{tag}_layer{lidx}_topk_indices.bin", dtype=np.int32).reshape(ref_idx.shape)
            got_w = np.fromfile(io_dir / f"{tag}_layer{lidx}_topk_weights.bin", dtype=np.float32).reshape(ref_w.shape)

            set_match = all(set(got_idx[t].tolist()) == set(ref_idx[t].tolist()) for t in range(ref_idx.shape[0]))
            max_w_diff = 0.0
            for t in range(ref_idx.shape[0]):
                gm = {int(got_idx[t, k]): float(got_w[t, k]) for k in range(6)}
                rm = {int(ref_idx[t, k]): float(ref_w[t, k]) for k in range(6)}
                for e, rv in rm.items():
                    max_w_diff = max(max_w_diff, abs(gm.get(e, -1.0) - rv))
            sum_err = float(np.abs(got_w.sum(axis=-1) - 2.5).max())
            tok_ok = set_match and (max_w_diff <= 1e-5) and (sum_err <= 1e-5)
            status = "PASS" if tok_ok else "FAIL"
            print(f"  [{status}] {pfx}_topk        set_match={set_match} max_w_diff={max_w_diff:.3e} sum_err={sum_err:.3e}")
            ok &= tok_ok

    print(f"Step 4c verdict: {'PASS' if ok else 'FAIL'}")
    return ok


def run_non_mamba(bin_path: Path, model_dir: Path) -> bool:
    print("=== Step 4d: Full Non-Mamba Stack (Chained L5->L6, L51->norm_f->lm_head, all 29 non-Mamba layers) ===")
    frozen = np.load("tests/golden_ref/micro_oracle.npz")
    fixture = np.load("tests/phase2_layer_inputs.npz")
    meta = json.loads(Path("tests/golden_ref/micro_oracle_meta.json").read_text())

    io_dir = WORK_ROOT / "phase2_4d"
    io_dir.mkdir(parents=True, exist_ok=True)

    np.array(meta["input_ids"], dtype=np.int32).tofile(io_dir / "prefill_input_ids.bin")
    for tag in ("prefill", "decode1"):
        fixture[f"{tag}__layer_04_mamba"].astype(np.float32).tofile(io_dir / f"{tag}_layer04_in.bin")
        fixture[f"{tag}__layer_50_mamba"].astype(np.float32).tofile(io_dir / f"{tag}_layer50_in.bin")

    subprocess.run([str(bin_path), "--test-non-mamba", str(model_dir), str(io_dir)], check=True)

    ok = True
    for tag in ("prefill", "decode1"):
        ref5 = frozen[f"{tag}__layer_05_attention"]
        got5 = np.fromfile(io_dir / f"{tag}_chain_l5_out.bin", dtype=np.float32).reshape(ref5.shape)
        ok &= check_tensor(f"{tag} chain L5 (Attn)", got5, ref5, min_cos=0.9999, max_rel_l2=1e-2)

        ref6 = frozen[f"{tag}__layer_06_moe"]
        got6 = np.fromfile(io_dir / f"{tag}_chain_l6_out.bin", dtype=np.float32).reshape(ref6.shape)
        ok &= check_tensor(f"{tag} chain L5->L6 (MoE)", got6, ref6, min_cos=0.9999, max_rel_l2=1e-2)
        ref_idx6 = frozen[f"{tag}__layer_06_moe_topk_indices"]
        got_idx6 = np.fromfile(io_dir / f"{tag}_chain_l6_topk_indices.bin", dtype=np.int32).reshape(ref_idx6.shape)
        set_ok = all(set(got_idx6[t].tolist()) == set(ref_idx6[t].tolist()) for t in range(ref_idx6.shape[0]))
        print(f"       {tag} chain L5->L6 topk_set_match={set_ok}")
        ok &= set_ok

        ref51 = frozen[f"{tag}__layer_51_moe"]
        got51 = np.fromfile(io_dir / f"{tag}_chain_l51_out.bin", dtype=np.float32).reshape(ref51.shape)
        ok &= check_tensor(f"{tag} chain L51 (MoE)", got51, ref51, min_cos=0.9999, max_rel_l2=1e-2)

        ref_nf = frozen[f"{tag}__norm_f"]
        got_nf = np.fromfile(io_dir / f"{tag}_chain_norm_f_out.bin", dtype=np.float32).reshape(ref_nf.shape)
        ok &= check_tensor(f"{tag} chain L51->norm_f", got_nf, ref_nf, min_cos=0.9999, max_rel_l2=1e-2)

        ref_lg = frozen[f"{tag}__last_logits"]
        got_lg = np.fromfile(io_dir / f"{tag}_chain_logits_out.bin", dtype=np.float32).reshape(ref_lg.shape)
        ok &= check_tensor(f"{tag} chain L51->logits", got_lg, ref_lg, min_cos=0.9999, max_rel_l2=1e-2)
        t5_cos, got_top5, ref_top5 = topk_cosine(got_lg, ref_lg, k=5)
        arg_ok = got_top5[0] == ref_top5[0]
        print(f"       {tag} chain L51->logits top5_cos={t5_cos:.8f} argmax={got_top5[0]} (ref={ref_top5[0]})")
        ok &= arg_ok and (t5_cos >= 0.9999)

    smoke = np.fromfile(io_dir / "smoke_all29_logits.bin", dtype=np.float32)
    smoke_ok = (smoke.size == 131072) and bool(np.all(np.isfinite(smoke))) and (float(np.linalg.norm(smoke)) > 0.0)
    print(f"  [{'PASS' if smoke_ok else 'FAIL'}] all-29 non-Mamba smoke pass: finite={np.all(np.isfinite(smoke))}, norm={np.linalg.norm(smoke):.2f}")
    ok &= smoke_ok

    print(f"Step 4d verdict: {'PASS' if ok else 'FAIL'}")
    return ok


def run_mamba(bin_path: Path, model_dir: Path) -> bool:
    print("=== Step 4e: Mamba-2 Layers {0, 2} + Multi-Chunk (T=210 > 128) Verification ===")
    frozen = np.load("tests/golden_ref/micro_oracle.npz")
    fixture = np.load("tests/phase2_layer_inputs.npz")
    prompts_doc = json.loads(Path("tests/golden_prompts.json").read_text())
    mc_prompt = next(p for p in prompts_doc["prompts"] if p["id"] == "raw_03_mamba_multichunk")

    io_dir = WORK_ROOT / "phase2_4e"
    io_dir.mkdir(parents=True, exist_ok=True)

    for tag in ("prefill", "decode1"):
        frozen[f"{tag}__embeddings"].astype(np.float32).tofile(io_dir / f"{tag}_layer0_in.bin")
        frozen[f"{tag}__layer_01_moe"].astype(np.float32).tofile(io_dir / f"{tag}_layer2_in.bin")
    np.array(mc_prompt["input_ids"], dtype=np.int32).tofile(io_dir / "multichunk_input_ids.bin")

    subprocess.run([str(bin_path), "--test-mamba", str(model_dir), str(io_dir)], check=True)

    ok = True
    for lidx in (0, 2):
        for tag in ("prefill", "decode1"):
            k = f"{tag}__layer_{lidx:02d}_mamba"
            ref = frozen[k]
            got = np.fromfile(io_dir / f"{tag}_layer{lidx}_out.bin", dtype=np.float32).reshape(ref.shape)
            ok &= check_tensor(f"{k} (FROZEN)", got, ref, min_cos=0.9999, max_rel_l2=1e-2)

    # Conv states (frozen prefill & decode1)
    for tag in ("prefill", "decode1"):
        k = f"{tag}__layer_00_mamba_conv_state"
        ref = frozen[k]
        got = np.fromfile(io_dir / f"{tag}_layer0_conv_state.bin", dtype=np.float32).reshape(ref.shape)
        ok &= check_tensor(f"{k} (FROZEN)", got, ref, min_cos=0.999999, max_rel_l2=1e-4)

    # SSM states: true prefill vs anchored fixture, decode1 vs FROZEN micro_oracle.npz
    ref_ssm_pf = fixture["prefill__layer_00_mamba_ssm_state_true"]
    got_ssm_pf = np.fromfile(io_dir / "prefill_layer0_ssm_state.bin", dtype=np.float32).reshape(ref_ssm_pf.shape)
    ok &= check_tensor("prefill__l0_ssm_state_true (fixture)", got_ssm_pf, ref_ssm_pf, min_cos=0.9999, max_rel_l2=5e-3)

    ref_ssm_d1 = frozen["decode1__layer_00_mamba_ssm_state"]
    got_ssm_d1 = np.fromfile(io_dir / "decode1_layer0_ssm_state.bin", dtype=np.float32).reshape(ref_ssm_d1.shape)
    ok &= check_tensor("decode1__l0_ssm_state (FROZEN)", got_ssm_d1, ref_ssm_d1, min_cos=0.9999, max_rel_l2=5e-3)

    # Multi-chunk (>128 tok, T=210) verification vs PyTorch transformers chunked scan on Layer 0
    import torch
    from transformers import AutoConfig, DynamicCache, NemotronHForCausalLM
    from safetensors import safe_open

    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=False)
    cfg.dtype = torch.bfloat16
    wmap = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    s0_name = wmap["backbone.embeddings.weight"]
    with safe_open(model_dir / s0_name, framework="pt", device="cpu") as sf:
        with torch.device("meta"):
            tmp = NemotronHForCausalLM(cfg)
        emb = tmp.model.embeddings
        blk0 = tmp.model.layers[0]
        emb_sd = {"weight": sf.get_tensor("backbone.embeddings.weight").to(torch.bfloat16).clone()}
        emb.load_state_dict(emb_sd, assign=True)
        blk_sd = {}
        for k in wmap:
            if k.startswith("backbone.layers.0."):
                sub = k[len("backbone.layers.0."):]
                with safe_open(model_dir / wmap[k], framework="pt", device="cpu") as sfk:
                    blk_sd[sub] = sfk.get_tensor(k).to(torch.bfloat16).clone()
        blk0.load_state_dict(blk_sd, assign=True)
        emb.eval()
        blk0.eval()

    with torch.inference_mode():
        cache = DynamicCache(config=cfg)
        ids_t = torch.tensor([mc_prompt["input_ids"]], dtype=torch.long)
        x0 = emb(ids_t)
        ref_mc_out = blk0(x0, cache=cache, use_cache=True).float().numpy()
        ref_mc_ssm = cache.get_recurrent_state(0).float().numpy().copy()

    got_mc_out = np.fromfile(io_dir / "multichunk_layer0_out.bin", dtype=np.float32).reshape(ref_mc_out.shape)
    got_mc_ssm = np.fromfile(io_dir / "multichunk_layer0_ssm_state.bin", dtype=np.float32).reshape(ref_mc_ssm.shape)
    ok &= check_tensor("multichunk T=210 L0 out (vs HF chunk128)", got_mc_out, ref_mc_out, min_cos=0.9999, max_rel_l2=1e-2)
    ok &= check_tensor("multichunk T=210 L0 ssm (vs HF chunk128)", got_mc_ssm, ref_mc_ssm, min_cos=0.9999, max_rel_l2=1e-2)

    print(f"Step 4e verdict: {'PASS' if ok else 'FAIL'}")
    return ok


def run_full52(bin_path: Path, model_dir: Path) -> bool:
    print("=== Step 4f: Full 52-Layer End-to-End Forward Pass (all 41 non-aliased micro-oracle tensors) ===")
    frozen = np.load("tests/golden_ref/micro_oracle.npz")
    fixture = np.load("tests/phase2_layer_inputs.npz")
    meta = json.loads(Path("tests/golden_ref/micro_oracle_meta.json").read_text())
    ref_raw01 = json.loads(Path("tests/golden_ref/raw_01_micro.json").read_text())

    io_dir = WORK_ROOT / "phase2_4f"
    io_dir.mkdir(parents=True, exist_ok=True)
    np.array(meta["input_ids"], dtype=np.int32).tofile(io_dir / "prefill_input_ids.bin")

    subprocess.run([str(bin_path), "--test-full52", str(model_dir), str(io_dir)], check=True)

    ok = True
    checked = 0
    for k in sorted(frozen.files):
        if k == "prefill__layer_00_mamba_ssm_state":
            # Known aliased tensor in frozen NPZ; verify true prefill state against anchored fixture instead.
            ref = fixture["prefill__layer_00_mamba_ssm_state_true"]
            got = np.fromfile(io_dir / "prefill__layer_00_mamba_ssm_state_true.bin", dtype=np.float32).reshape(ref.shape)
            ok &= check_tensor("prefill__l0_ssm_state_true (fixture)", got, ref, min_cos=0.9999, max_rel_l2=5e-3)
            continue

        ref = frozen[k]
        if k.endswith("_topk_indices"):
            got_idx = np.fromfile(io_dir / f"{k}.bin", dtype=np.int32).reshape(ref.shape)
            set_ok = all(set(got_idx[t].tolist()) == set(ref[t].tolist()) for t in range(ref.shape[0]))
            print(f"  [{'PASS' if set_ok else 'FAIL'}] {k:36s} topk_set_match={set_ok}")
            ok &= set_ok
            checked += 1
        elif k.endswith("_topk_weights"):
            idx_k = k.replace("_topk_weights", "_topk_indices")
            got_idx = np.fromfile(io_dir / f"{idx_k}.bin", dtype=np.int32).reshape(ref.shape)
            ref_idx = frozen[idx_k]
            got_w = np.fromfile(io_dir / f"{k}.bin", dtype=np.float32).reshape(ref.shape)
            max_wd = 0.0
            for t in range(ref.shape[0]):
                gm = {int(got_idx[t, j]): float(got_w[t, j]) for j in range(6)}
                rm = {int(ref_idx[t, j]): float(ref[t, j]) for j in range(6)}
                for e, rv in rm.items():
                    max_wd = max(max_wd, abs(gm.get(e, -1.0) - rv))
            w_ok = max_wd <= (1e-2 if "layer_51" not in k else 5e-2)
            print(f"  [{'PASS' if w_ok else 'FAIL'}] {k:36s} max_weight_diff={max_wd:.4e}")
            ok &= w_ok
            checked += 1
        else:
            got = np.fromfile(io_dir / f"{k}.bin", dtype=np.float32).reshape(ref.shape)
            is_deep = any(s in k for s in ("layer_51", "norm_f", "last_logits"))
            min_c = 0.995 if is_deep else 0.9999
            max_r = 0.10 if is_deep else 2e-2
            ok &= check_tensor(k, got, ref, min_cos=min_c, max_rel_l2=max_r)
            checked += 1
            if k.endswith("__last_logits"):
                t5_cos, got_top5, ref_top5 = topk_cosine(got, ref, k=5)
                arg_ok = got_top5[0] == ref_top5[0]
                print(f"       {k} top5_cos={t5_cos:.8f} argmax={got_top5[0]} (ref={ref_top5[0]}) top5={got_top5} (ref={ref_top5})")
                ok &= arg_ok and (t5_cos >= 0.999)

    stats = np.fromfile(io_dir / "summary_stats.bin", dtype=np.float64)
    tok0, tok1, pf_nll, pf_ppl = int(stats[0]), int(stats[1]), float(stats[2]), float(stats[3])
    ref_ppl = float(ref_raw01["prompt_ppl"])
    ppl_delta_pct = abs(pf_ppl - ref_ppl) / ref_ppl * 100.0
    ppl_ok = ppl_delta_pct <= 1.0
    tok_ok = (tok0 == meta["prefill_next_token_id"]) and (tok1 == meta["decode1_next_token_id"])
    print(
        f"  [{'PASS' if tok_ok else 'FAIL'}] End-to-end greedy tokens: tok0={tok0} (ref={meta['prefill_next_token_id']}), "
        f"tok1={tok1} (ref={meta['decode1_next_token_id']})"
    )
    print(
        f"  [{'PASS' if ppl_ok else 'FAIL'}] End-to-end prompt_ppl: {pf_ppl:.6f} vs ref {ref_ppl:.6f} "
        f"(delta={ppl_delta_pct:.4f}%)"
    )
    ok &= tok_ok and ppl_ok
    print(f"Checked {checked}/41 non-aliased frozen micro-oracle tensors + true prefill SSM state.")
    print(f"Step 4f verdict: {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2 Step 4 bring-up tests")
    parser.add_argument("--stage", choices=["4a", "4b", "4c", "4d", "4e", "4f"], required=True)
    parser.add_argument("--bin", type=Path, default=Path("build/cascade_engine"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/Nemotron-Labs-Cascade-3-30B-A3B"))
    parser.add_argument("--all-core", action="store_true")
    args = parser.parse_args()

    if args.stage == "4a":
        return 0 if run_foundation(args.bin, args.model_dir, args.all_core) else 1
    if args.stage == "4b":
        return 0 if run_attention(args.bin, args.model_dir) else 1
    if args.stage == "4c":
        return 0 if run_moe(args.bin, args.model_dir) else 1
    if args.stage == "4d":
        return 0 if run_non_mamba(args.bin, args.model_dir) else 1
    if args.stage == "4e":
        return 0 if run_mamba(args.bin, args.model_dir) else 1
    if args.stage == "4f":
        return 0 if run_full52(args.bin, args.model_dir) else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
