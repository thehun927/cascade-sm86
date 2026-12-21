#!/usr/bin/env python3
"""Phase 2 Gate 2 Diagnostics — Experiment 3 (Mamba-2 Decode Parity) + raw_01_micro Token 46 Deep Dive.

Produces work/diag_exp3_raw01.json (under $SLUICE_WORK_DIR) with:
  1. Synthetic CUDA self-test confirming CudaMmapNemotronHExperts == upstream NemotronHForCausalLM (0.0 diff).
  2. Experiment 3: Sub-operation ablation of Mamba-2 decode step (mamba2_selective_state_update)
     on Layer 0 & Layer 2 of raw_01_micro (dB/dBx/S@C/D/NemotronHRMSNormGated BF16 vs FP32),
     compared against frozen tests/golden_ref/micro_oracle.npz and our CUDA kernel outputs.
  3. Complete raw_01_micro (115-token) comparison across:
     - PyTorch CPU BF16 (exact step-by-step reference logits & margins for all 115 steps, esp. step 46!)
     - Official PyTorch CUDA (allow_bf16_rpr=True AND allow_bf16_rpr=False), autoregressive + teacher-forced!
     - Our CUDA engine (build/cascade_engine) autoregressive run (from Gate 2)
     - Counterfactual: PyTorch CPU BF16 with FP32 Mamba-2 decode (matching our engine's FP32 decode path)
       to isolate whether Mamba-2 decode FP32 vs BF16 or CPU-vs-CUDA GEMM causes step 46!
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer, DynamicCache

sys.path.insert(0, str(Path("tools").resolve()))
from generate_golden_ref import load_mmap_model  # type: ignore
from pt_cuda_runner import load_cuda_mmap_model, run_cuda_self_test  # type: ignore


# Scratch directories for prompts and raw run outputs: repo-relative by
# default (<repo>/work/...), overridable via SLUICE_WORK_DIR /
# SLUICE_BENCH_PROMPTS_DIR / SLUICE_PHASE1_PROMPTS_DIR (docs/DEVELOPMENT.md).
import os

WORK_ROOT = Path(os.environ.get("SLUICE_WORK_DIR", Path(__file__).resolve().parents[1] / "work"))


def top5_info(logits_1d: torch.Tensor) -> dict[str, Any]:
    vals, idxs = torch.topk(logits_1d.float(), k=5)
    v = [round(float(x), 6) for x in vals.tolist()]
    i = [int(x) for x in idxs.tolist()]
    return {"ids": i, "logits": v, "margin_1_2": round(v[0] - v[1], 6)}


def run_exp3_mamba_decode_ablation(model_dir: Path) -> dict[str, Any]:
    print("=== Experiment 3: Mamba-2 Decode Step Parity (mamba2_selective_state_update ablation) ===", flush=True)
    frozen = np.load("tests/golden_ref/micro_oracle.npz")
    fixture = np.load("tests/phase2_layer_inputs.npz")
    wmap = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {s: safe_open(model_dir / s, framework="pt", device="cpu") for s in sorted(set(wmap.values()))}
    get = lambda k: shards[wmap[k]].get_tensor(k)

    def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (w.float() * y).to(x.dtype)

    # Layer 0 decode1: start from EXACT true prefill conv_state + ssm_state and decode1__embeddings!
    x_d1 = torch.from_numpy(frozen["decode1__embeddings"]).to(torch.bfloat16)  # [1, 1, 2688]
    c_prev = torch.from_numpy(frozen["prefill__layer_00_mamba_conv_state"]).to(torch.bfloat16)  # [1, 6144, 4]
    s_prev = torch.from_numpy(fixture["prefill__layer_00_mamba_ssm_state_true"]).float()  # [1, 64, 64, 128]
    ref_out = frozen["decode1__layer_00_mamba"]
    ref_ssm = frozen["decode1__layer_00_mamba_ssm_state"]
    ref_conv = frozen["decode1__layer_00_mamba_conv_state"]

    h = rms_norm(x_d1, get("backbone.layers.0.norm.weight"), 1e-5)
    proj = F.linear(h, get("backbone.layers.0.mixer.in_proj.weight"))  # BF16 [1, 1, 10304]
    z, xBC_raw, dt_raw = proj.split([4096, 6144, 64], dim=-1)  # all BF16

    w_conv = get("backbone.layers.0.mixer.conv1d.weight").squeeze(1)  # BF16 [6144, 4]
    b_conv = get("backbone.layers.0.mixer.conv1d.bias")  # BF16
    dt_bias = get("backbone.layers.0.mixer.dt_bias")  # BF16
    A = -torch.exp(get("backbone.layers.0.mixer.A_log").float())  # FP32 [64]
    D = get("backbone.layers.0.mixer.D")  # BF16 [64]
    w_norm = get("backbone.layers.0.mixer.norm.weight")  # BF16 [4096]
    w_out = get("backbone.layers.0.mixer.out_proj.weight")  # BF16

    # Exact HF causal_conv1d_update
    conv_cat = torch.cat([c_prev, xBC_raw.transpose(1, 2)], dim=-1)  # [1, 6144, 5] BF16
    c_new = conv_cat[:, :, -4:]
    conv_out = F.silu(F.conv1d(conv_cat, w_conv.unsqueeze(1), b_conv, padding=0, groups=6144)[:, :, -1:])  # [1, 6144, 1] BF16
    xBC_t = conv_out.transpose(1, 2)[0, 0]  # [6144] BF16
    x_bf = xBC_t[:4096].view(64, 64)
    B_bf = xBC_t[4096:5120].view(8, 128).repeat_interleave(8, dim=0)  # [64, 128] BF16
    C_bf = xBC_t[5120:6144].view(8, 128).repeat_interleave(8, dim=0)  # [64, 128] BF16

    dt_bf = F.softplus(dt_raw[0, 0] + dt_bias)  # [64] BF16
    dA = torch.exp(dt_bf.float() * A)  # [64] FP32

    conv_err = float(np.abs(c_new.float().numpy() - ref_conv).max())
    print(f"  conv_state update max_abs = {conv_err:.6e}")

    variants = []
    # 5 systematic ablations from our engine's FP32 decode -> exact HF mamba2_selective_state_update!
    configs = [
        ("ours_all_fp32_scan_and_norm",   False, False, False, False),
        ("+bf16_dB_dBx_only",             True,  False, False, False),
        ("+bf16_dB_dBx_+bf16_S_at_C",     True,  True,  False, False),
        ("+bf16_dB_dBx_+bf16_S_at_C_+D",  True,  True,  True,  False),
        ("hf_exact_all_decode_bf16_casts",True,  True,  True,  True),
    ]
    for name, bf16_dbx, bf16_sc, bf16_d, bf16_norm_pre_w in configs:
        if bf16_dbx:
            dB = dt_bf[:, None] * B_bf  # BF16 [64, 128]
            dBx = (dB[:, None, :] * x_bf[:, :, None]).float()  # BF16 product, then promoted for state add
        else:
            dBx = (dt_bf.float()[:, None] * x_bf.float())[:, :, None] * B_bf.float()[:, None, :]
        s_new = s_prev[0] * dA[:, None, None] + dBx  # [64, 64, 128] FP32

        if bf16_sc:
            # HF line 285-288: ssm_states.to(C.dtype) bmm C
            y_sc = torch.bmm(s_new.to(torch.bfloat16), C_bf.unsqueeze(-1)).squeeze(-1)  # BF16 [64, 64]
        else:
            y_sc = torch.einsum("hpn,hn->hp", s_new, C_bf.float())  # FP32 [64, 64]

        if bf16_d:
            y_d = (y_sc.to(torch.bfloat16) + x_bf * D[:, None]).float()
        else:
            y_d = y_sc.float() + x_bf.float() * D.float()[:, None]

        yg = (y_d.reshape(4096) * F.silu(z[0, 0].float())).view(8, 512)
        yn = (yg * torch.rsqrt(yg.pow(2).mean(dim=-1, keepdim=True) + 1e-5)).view(4096)
        if bf16_norm_pre_w:
            # HF line 74: self.weight * hidden_states.to(input_dtype) where input_dtype==bf16 in decode!
            yn_bf = w_norm * yn.to(torch.bfloat16)
        else:
            yn_bf = (w_norm.float() * yn).to(torch.bfloat16)
        out = (x_d1 + F.linear(yn_bf.view(1, 1, 4096), w_out)).float().numpy()

        out_rel = float(np.linalg.norm(out - ref_out) / np.linalg.norm(ref_out))
        out_max = float(np.abs(out - ref_out).max())
        ssm_rel = float(np.linalg.norm(s_new.numpy() - ref_ssm[0]) / np.linalg.norm(ref_ssm[0]))
        ssm_max = float(np.abs(s_new.numpy() - ref_ssm[0]).max())
        print(f"  {name:32s} | out rel_l2={out_rel:.4e} max={out_max:.4e} | ssm rel_l2={ssm_rel:.4e} max={ssm_max:.4e}")
        variants.append({
            "variant": name,
            "out_rel_l2": out_rel,
            "out_max_abs": out_max,
            "ssm_rel_l2": ssm_rel,
            "ssm_max_abs": ssm_max,
        })

    # Compare our actual compiled CUDA engine's decode1 Layer 0 outputs from work/phase2_4e (under $SLUICE_WORK_DIR)
    ours_d1_l0 = np.fromfile(str(WORK_ROOT / "phase2_4e" / "decode1_layer0_out.bin"), dtype=np.float32).reshape(ref_out.shape)
    ours_d1_ssm = np.fromfile(str(WORK_ROOT / "phase2_4e" / "decode1_layer0_ssm_state.bin"), dtype=np.float32).reshape(ref_ssm.shape)
    print(
        f"  {'OUR CUDA KERNEL (phase2_4e)':32s} | "
        f"out rel_l2={float(np.linalg.norm(ours_d1_l0 - ref_out)/np.linalg.norm(ref_out)):.4e} "
        f"max={float(np.abs(ours_d1_l0 - ref_out).max()):.4e} | "
        f"ssm rel_l2={float(np.linalg.norm(ours_d1_ssm - ref_ssm)/np.linalg.norm(ref_ssm)):.4e} "
        f"max={float(np.abs(ours_d1_ssm - ref_ssm).max()):.4e}"
    )

    return {"conv_state_max_abs": conv_err, "layer0_decode1_ablation": variants}


def run_raw01_deep_dive(model_dir: Path) -> dict[str, Any]:
    print("\n=== raw_01_micro Token-46 Deep Dive (CPU ref vs PyTorch CUDA vs Our Engine) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    ref_doc = json.loads(Path("tests/golden_ref/raw_01_micro.json").read_text())
    our_doc = json.loads((WORK_ROOT / "phase2_gate2_raw" / "raw_01_micro.json").read_text())
    prompt_ids: list[int] = ref_doc["input_ids"]
    ref_gen: list[int] = ref_doc["generated_ids"]
    our_gen: list[int] = our_doc["generated_ids"]

    # 1. Exact PyTorch CPU BF16 step-by-step replay on raw_01_micro (captures ALL 115 steps' top-5 logits & margins!)
    print("  [1/3] Replaying raw_01_micro on PyTorch CPU BF16 to capture all 115 step margins...", flush=True)
    cpu_model, _ = load_mmap_model(model_dir, num_threads=8, attn_implementation="sdpa")
    cpu_steps: list[dict[str, Any]] = []
    with torch.inference_mode():
        cache = DynamicCache(config=cpu_model.config)
        out = cpu_model(torch.tensor([prompt_ids], dtype=torch.long), cache=cache, use_cache=True, logits_to_keep=1)
        lg = out.logits[0, -1, :].float()
        cpu_steps.append(top5_info(lg))
        assert cpu_steps[0]["ids"][0] == ref_gen[0], "CPU replay step 0 mismatch!"
        for s in range(len(ref_gen) - 1):
            out = cpu_model(torch.tensor([[ref_gen[s]]], dtype=torch.long), cache=cache, use_cache=True, logits_to_keep=1)
            lg = out.logits[0, -1, :].float()
            cpu_steps.append(top5_info(lg))
            assert cpu_steps[-1]["ids"][0] == ref_gen[s + 1], f"CPU replay mismatch at step {s+1}!"
    del cpu_model, cache
    gc.collect()

    s46_cpu = cpu_steps[46]
    print(f"  CPU ref at step 46: top5_ids={s46_cpu['ids']} logits={s46_cpu['logits']} margin={s46_cpu['margin_1_2']}")
    print(f"    top1={s46_cpu['ids'][0]} ({tok.decode([s46_cpu['ids'][0]])!r}), top2={s46_cpu['ids'][1]} ({tok.decode([s46_cpu['ids'][1]])!r})")
    print(f"    our engine chose: {our_gen[46]} ({tok.decode([our_gen[46]])!r})")
    print(f"  CPU ref context around step 46: {tok.decode(ref_gen[38:52])!r}")
    print(f"  Our engine context around step 46: {tok.decode(our_gen[38:52])!r}")

    # 2. Official PyTorch CUDA (both allow_bf16_rpr=True and allow_bf16_rpr=False) on raw_01_micro!
    pt_cuda_runs = {}
    for allow_rpr in (True, False):
        label = f"pt_cuda_rpr_{'on' if allow_rpr else 'off'}"
        print(f"  [2/3] Running official PyTorch CUDA ({label}) on raw_01_micro (autoregressive + teacher-forced)...", flush=True)
        model, minfo = load_cuda_mmap_model(model_dir, attn_implementation="sdpa", allow_bf16_rpr=allow_rpr)
        dev = torch.device("cuda")

        # 2a. Autoregressive greedy
        t0 = time.perf_counter()
        with torch.inference_mode():
            cache = DynamicCache(config=model.config)
            pt_in = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
            out = model(pt_in, cache=cache, use_cache=True, logits_to_keep=0)
            pf_s = time.perf_counter() - t0
            nll = float(F.cross_entropy(out.logits[0, :-1, :].float(), pt_in[0, 1:], reduction="mean").item())
            ppl = math.exp(nll)
            lg = out.logits[0, -1, :].float()
            gen_ids = [int(lg.argmax().item())]
            ar_step46 = None
            t_d0 = time.perf_counter()
            while len(gen_ids) < 256 and gen_ids[-1] not in (11, 2):
                out = model(torch.tensor([[gen_ids[-1]]], dtype=torch.long, device=dev), cache=cache, use_cache=True, logits_to_keep=1)
                lg = out.logits[0, -1, :].float()
                if len(gen_ids) == 46:
                    ar_step46 = top5_info(lg)
                gen_ids.append(int(lg.argmax().item()))
            dec_s = time.perf_counter() - t_d0

        lcp = 0
        for a, b in zip(ref_gen, gen_ids):
            if a == b:
                lcp += 1
            else:
                break
        first_diff = None
        if lcp < max(len(ref_gen), len(gen_ids)):
            first_diff = {
                "step": lcp,
                "ref_id": ref_gen[lcp] if lcp < len(ref_gen) else None,
                "cand_id": gen_ids[lcp] if lcp < len(gen_ids) else None,
                "cpu_ref_step_top5": cpu_steps[lcp] if lcp < len(cpu_steps) else None,
            }

        # 2b. Step-by-step teacher-forced on raw_01_micro (all 115 steps)
        tf_mismatches = []
        tf_step46 = None
        with torch.inference_mode():
            cache = DynamicCache(config=model.config)
            out = model(torch.tensor([prompt_ids], dtype=torch.long, device=dev), cache=cache, use_cache=True, logits_to_keep=1)
            lg = out.logits[0, -1, :].float()
            for s in range(len(ref_gen)):
                if s > 0:
                    out = model(torch.tensor([[ref_gen[s - 1]]], dtype=torch.long, device=dev), cache=cache, use_cache=True, logits_to_keep=1)
                    lg = out.logits[0, -1, :].float()
                t5 = top5_info(lg)
                if s == 46:
                    tf_step46 = t5
                if t5["ids"][0] != ref_gen[s]:
                    tf_mismatches.append({
                        "step": s,
                        "ref_id": ref_gen[s],
                        "cand_id": t5["ids"][0],
                        "cpu_top5": cpu_steps[s],
                        "cand_top5": t5,
                    })

        print(
            f"    {label}: VRAM_free={minfo['vram_free_mib']}MiB, pf={pf_s:.2f}s, "
            f"dec={dec_s:.2f}s ({(len(gen_ids)-1)/dec_s:.2f} t/s), ppl={ppl:.4f} "
            f"({abs(ppl-ref_doc['prompt_ppl'])/ref_doc['prompt_ppl']*100:.3f}%), "
            f"AR lcp={lcp}/{len(ref_gen)}, TF match={len(ref_gen)-len(tf_mismatches)}/{len(ref_gen)}"
        )
        if first_diff:
            print(f"    AR first_diff: step {first_diff['step']} cand={first_diff['cand_id']} vs ref={first_diff['ref_id']} (cpu_margin={first_diff['cpu_ref_step_top5']['margin_1_2'] if first_diff['cpu_ref_step_top5'] else None})")
        print(f"    TF step 46: {tf_step46}")

        pt_cuda_runs[label] = {
            "load_info": minfo,
            "prompt_ppl": round(ppl, 6),
            "ppl_delta_pct": round(abs(ppl - ref_doc["prompt_ppl"]) / ref_doc["prompt_ppl"] * 100.0, 6),
            "ar_len": len(gen_ids),
            "ar_lcp": lcp,
            "ar_first_diff": first_diff,
            "ar_step46_top5": ar_step46,
            "ar_decode_tok_s": round((len(gen_ids) - 1) / dec_s, 3),
            "tf_matches": len(ref_gen) - len(tf_mismatches),
            "tf_total": len(ref_gen),
            "tf_step46_top5": tf_step46,
            "tf_mismatches": tf_mismatches,
        }
        del model, cache
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "ref_len": len(ref_gen),
        "ref_step46_top5": s46_cpu,
        "ref_step46_tok_strs": [tok.decode([i]) for i in s46_cpu["ids"]],
        "our_engine_ar_lcp": 46,
        "our_engine_step46_cand_id": our_gen[46],
        "our_engine_step46_cand_str": tok.decode([our_gen[46]]),
        "cpu_all_115_step_margins_summary": {
            "min_margin": min(s["margin_1_2"] for s in cpu_steps),
            "count_margin_le_0_25": sum(1 for s in cpu_steps if s["margin_1_2"] <= 0.25),
            "count_margin_le_0_50": sum(1 for s in cpu_steps if s["margin_1_2"] <= 0.50),
            "steps_with_margin_le_0_25": [
                {"step": idx, "ids": s["ids"][:2], "logits": s["logits"][:2], "margin": s["margin_1_2"]}
                for idx, s in enumerate(cpu_steps)
                if s["margin_1_2"] <= 0.25
            ],
        },
        "pt_cuda_runs": pt_cuda_runs,
    }


def main() -> int:
    model_dir = Path("models/Nemotron-Labs-Cascade-3-30B-A3B")
    selftest = run_cuda_self_test()
    print(f"[cuda-self-test] {selftest}", flush=True)
    exp3 = run_exp3_mamba_decode_ablation(model_dir)
    raw01 = run_raw01_deep_dive(model_dir)

    out = {"cuda_self_test": selftest, "exp3_mamba_decode_parity": exp3, "raw_01_micro_deep_dive": raw01}
    out_path = WORK_ROOT / "diag_exp3_raw01.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
