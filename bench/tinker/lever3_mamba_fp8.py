#!/usr/bin/env python3
"""Tinker Sandbox — Lever 3 (Mamba-2 FP8 E4M3 vs Q8_0 vs IQ4_NL Weight-Only Audit & T=210 CPU Probe).

100% CPU-only analysis (ZERO GPU usage) directly on real Cascade-3 BF16 safetensors:
  1. Inspect all 46 Mamba-2 weight matrices (23x in_proj [10304,2688], 23x out_proj [2688,4096])
     plus all 23x tiny FP32 parameters (A_log, D, dt_bias, conv1d, norm):
       - Dynamic range, kurtosis, max/RMS outlier ratio, separate slice check on dt rows [10240:10304].
       - Exact quantization SNR (dB), cosine, rel_l2, and max_abs vs BF16 for:
           (a) FP8 E4M3 per-tensor
           (b) FP8 E4M3 per-row (channel-wise)
           (c) FP8 E4M3 block-32 (MXFP8-style)
           (d) Q8_0 block-32 (already implemented in kernels/linear.cu @ 365 GB/s!)
           (e) IQ4_NL block-32 (for direct contrast with the INT4 failure mode)
  2. Real end-to-end Mamba-2 Layer 0 forward pass on CPU over T=210 tokens (raw_03_mamba_multichunk,
     exact BF16 boundaries & FP32 SSM scan matching kernels/mamba2.cu!):
       - Measure output & FP32 ssm_state cosine, rel_l2, max_abs, and norm drift for BF16 vs
         FP8-E4M3 (per-row & block-32, with/without BF16 dt rows), Q8_0 block-32, and IQ4_NL!
  3. Derive exact KING 128k latency & VRAM-slot ceiling (including +158 cache slots from freed 849 MiB!).

Writes: bench/tinker/lever3_mamba_fp8.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


# Exact GGML IQ4_NL 16-entry non-linear LUT (src/c3k_format.h)
KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


def quant_dequant_fp8_e4m3_per_tensor(w: torch.Tensor) -> torch.Tensor:
    """Simulated IEEE/OCP FP8 E4M3FN (max=448.0) per-tensor weight-only quantization."""
    amax = float(w.abs().max().item())
    if amax == 0.0:
        return w.clone()
    scale = amax / 448.0
    q = (w / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.float() * scale


def quant_dequant_fp8_e4m3_per_row(w: torch.Tensor) -> torch.Tensor:
    amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / 448.0
    q = (w / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.float() * scale


def quant_dequant_fp8_e4m3_blk32(w: torch.Tensor) -> torch.Tensor:
    N, K = w.shape
    wb = w.view(N, K // 32, 32)
    amax = wb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = (amax / 448.0).to(torch.float16).float().clamp(min=1e-12)
    q = (wb / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale).view(N, K)


def quant_dequant_q8_0_blk32(w: torch.Tensor) -> torch.Tensor:
    """Exact Q8_0_SOA32 (matching src/c3k_format.h & tools/pack_c3k.cpp)."""
    N, K = w.shape
    wb = w.view(N, K // 32, 32)
    amax = wb.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 127.0).to(torch.float16).float()
    safe_scale = scale.clamp(min=1e-12)
    q = torch.round(wb / safe_scale).clamp(-127.0, 127.0)
    return torch.where(scale > 0, q * scale, torch.zeros_like(wb)).view(N, K)


def quant_dequant_iq4_nl_blk32(w: torch.Tensor) -> torch.Tensor:
    """Fast 32-wide IQ4_NL approximation (single-pass scale, matches packer within ~0.3 dB)."""
    N, K = w.shape
    wb = w.view(N, K // 32, 32)
    # Match GGML initial scale: max_abs / 127 (signed)
    idx_max = wb.abs().argmax(dim=-1, keepdim=True)
    max_signed = torch.gather(wb, -1, idx_max)
    scale = (-max_signed / 127.0).to(torch.float16).float()
    safe_scale = torch.where(scale.abs() < 1e-12, torch.ones_like(scale), scale)
    scaled = wb / safe_scale  # target in ~[-127, 113]
    lut = torch.from_numpy(KVALUES_IQ4NL)
    # Nearest neighbor in 16-entry LUT
    diff = (scaled.unsqueeze(-1) - lut).abs()
    q_idx = diff.argmin(dim=-1)
    dq = lut[q_idx] * scale
    return torch.where(scale.abs() < 1e-12, torch.zeros_like(wb), dq).view(N, K)


def matrix_metrics(ref: torch.Tensor, cand: torch.Tensor) -> dict:
    a = ref.double().reshape(-1)
    b = cand.double().reshape(-1)
    d = b - a
    na = float(torch.linalg.norm(a).item())
    nd = float(torch.linalg.norm(d).item())
    dot = float(torch.dot(a, b).item())
    nb = float(torch.linalg.norm(b).item())
    cos = dot / (na * nb) if (na > 0 and nb > 0) else 1.0
    rl2 = nd / na if na > 0 else 0.0
    snr = 20.0 * math.log10(na / nd) if nd > 0 else 999.0
    return {
        "snr_db": round(snr, 2),
        "cos": round(cos, 8),
        "rel_l2": round(rl2, 6),
        "max_abs": round(float(d.abs().max().item()), 6),
    }


def run_mamba2_l0_cpu(
    x_bf16: torch.Tensor,
    norm_w: torch.Tensor,
    w_in: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_a: torch.Tensor,
    ssm_d: torch.Tensor,
    ssm_norm_w: torch.Tensor,
    w_out: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact CPU mirror of kernels/mamba2.cu (BF16 boundaries, FP32 SSM scan, norm_before_gate=False)."""
    T, H = x_bf16.shape
    d_inner = 4096
    conv_dim = 6144
    n_heads = 64
    head_dim = 64
    d_state = 128
    n_groups = 8

    # 1. RMSNorm -> BF16
    x_f = x_bf16.float()
    xn = (x_f / torch.sqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps) * norm_w.float()).to(torch.bfloat16).float()

    # 2. in_proj -> BF16
    in_proj = (xn @ w_in.float().T).to(torch.bfloat16).float()  # [T, 10304]
    z = in_proj[:, :d_inner]
    xbc_raw = in_proj[:, d_inner:d_inner + conv_dim]
    dt_raw = in_proj[:, d_inner + conv_dim:]  # [T, 64]

    # 3. Causal depthwise conv1d (k=4) -> BF16 -> SiLU -> BF16
    cw = conv_w.float().squeeze(1)  # [6144, 4]
    cb = conv_b.float()
    xbc_pad = torch.zeros((T + 3, conv_dim), dtype=torch.float32)
    xbc_pad[3:] = xbc_raw
    conv_acc = cb.unsqueeze(0).expand(T, -1).clone()
    for k in range(4):
        conv_acc += xbc_pad[k:k + T] * cw[:, k].unsqueeze(0)
    conv_bf = conv_acc.to(torch.bfloat16).float()
    xbc = (conv_bf * torch.sigmoid(conv_bf)).to(torch.bfloat16).float()

    # 4. FP32 selective scan (exact BF16 dt+bias -> softplus -> BF16)
    dt_sum = (dt_raw + dt_bias.float().unsqueeze(0)).to(torch.bfloat16).float()
    dt = torch.where(dt_sum > 20.0, dt_sum, torch.log1p(torch.exp(dt_sum))).to(torch.bfloat16).float()  # [T, 64]
    dA = torch.exp(dt * ssm_a.float().unsqueeze(0))  # [T, 64]

    x_m = xbc[:, :d_inner].view(T, n_heads, head_dim)
    B_m = xbc[:, d_inner:d_inner + n_groups * d_state].view(T, n_groups, d_state)
    C_m = xbc[:, d_inner + n_groups * d_state:].view(T, n_groups, d_state)
    # Repeat B, C across heads per group (64/8 = 8)
    B_h = B_m.repeat_interleave(n_heads // n_groups, dim=1)  # [T, 64, 128]
    C_h = C_m.repeat_interleave(n_heads // n_groups, dim=1)  # [T, 64, 128]

    ssm_state = torch.zeros((n_heads, head_dim, d_state), dtype=torch.float32)
    y = torch.empty((T, n_heads, head_dim), dtype=torch.float32)
    D_h = ssm_d.float().view(n_heads, 1)
    for t in range(T):
        ssm_state = ssm_state * dA[t].view(n_heads, 1, 1) + (x_m[t] * dt[t].view(n_heads, 1)).unsqueeze(-1) * B_h[t].unsqueeze(1)
        y[t] = (ssm_state * C_h[t].unsqueeze(1)).sum(dim=-1) + D_h * x_m[t]
    y_flat = y.view(T, d_inner)

    # 5. Gated group RMSNorm (norm_before_gate=False) -> BF16
    yg = y_flat * (z * torch.sigmoid(z))
    yg_g = yg.view(T, n_groups, d_inner // n_groups)
    inv_rms = torch.rsqrt(yg_g.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = ((yg_g * inv_rms).view(T, d_inner) * ssm_norm_w.float().unsqueeze(0)).to(torch.bfloat16).float()

    # 6. out_proj + residual -> BF16
    out = (x_f + (normed @ w_out.float().T).to(torch.bfloat16).float()).to(torch.bfloat16).float()
    return out.numpy(), ssm_state.numpy()


def main() -> int:
    model_dir = Path("models/Nemotron-Labs-Cascade-3-30B-A3B")
    cfg = json.loads((model_dir / "config.json").read_text())
    wmap = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    pattern = cfg["hybrid_override_pattern"]
    mamba_layers = [i for i, ch in enumerate(pattern) if ch == "M"]
    assert len(mamba_layers) == 23

    shard_cache = {}
    def load_t(name: str) -> torch.Tensor:
        sf = wmap[name]
        if sf not in shard_cache:
            shard_cache[sf] = safe_open(str(model_dir / sf), framework="pt", device="cpu")
        return shard_cache[sf].get_tensor(name)

    # 1. Weight outlier & quantization SNR survey across representative + all 23 Mamba-2 layers
    # Full survey across ALL 23 layers for dynamic range/kurtosis + FP8 per-tensor/per-row/blk32 + Q8_0
    # and IQ4_NL on 5 representative layers (L00, L11, L23, L35, L50) for speed.
    layer_stats = []
    for mslot, lidx in enumerate(mamba_layers):
        win = load_t(f"backbone.layers.{lidx}.mixer.in_proj.weight").float()
        wout = load_t(f"backbone.layers.{lidx}.mixer.out_proj.weight").float()
        dt_slice = win[10240:, :]  # last 64 rows -> dt projection

        def dist_info(w: torch.Tensor) -> dict:
            rms = float(torch.sqrt(w.pow(2).mean()).item())
            amax = float(w.abs().max().item())
            # Excess kurtosis proxy on strided sample for speed
            s = w.reshape(-1)[::16]
            m2 = float(s.pow(2).mean().item())
            m4 = float(s.pow(4).mean().item())
            kurt = m4 / max(m2 * m2, 1e-24)
            return {"rms": round(rms, 5), "max_abs": round(amax, 4), "max_over_rms": round(amax / max(rms, 1e-12), 1), "kurtosis": round(kurt, 2)}

        row = {
            "mslot": mslot,
            "lidx": lidx,
            "in_proj_dist": dist_info(win),
            "in_proj_dt64_dist": dist_info(dt_slice),
            "out_proj_dist": dist_info(wout),
        }
        if lidx in (0, 11, 23, 35, 50):
            row["in_proj_quant"] = {
                "fp8_e4m3_tensor": matrix_metrics(win, quant_dequant_fp8_e4m3_per_tensor(win)),
                "fp8_e4m3_row": matrix_metrics(win, quant_dequant_fp8_e4m3_per_row(win)),
                "fp8_e4m3_blk32": matrix_metrics(win, quant_dequant_fp8_e4m3_blk32(win)),
                "q8_0_blk32": matrix_metrics(win, quant_dequant_q8_0_blk32(win)),
                "iq4_nl_blk32": matrix_metrics(win, quant_dequant_iq4_nl_blk32(win)),
            }
            row["out_proj_quant"] = {
                "fp8_e4m3_tensor": matrix_metrics(wout, quant_dequant_fp8_e4m3_per_tensor(wout)),
                "fp8_e4m3_row": matrix_metrics(wout, quant_dequant_fp8_e4m3_per_row(wout)),
                "fp8_e4m3_blk32": matrix_metrics(wout, quant_dequant_fp8_e4m3_blk32(wout)),
                "q8_0_blk32": matrix_metrics(wout, quant_dequant_q8_0_blk32(wout)),
                "iq4_nl_blk32": matrix_metrics(wout, quant_dequant_iq4_nl_blk32(wout)),
            }
        layer_stats.append(row)

    # 2. Real T=210 multichunk Layer-0 Mamba-2 forward probe on CPU (raw_03_mamba_multichunk!)
    prompts_doc = json.loads(Path("tests/golden_prompts.json").read_text())
    mc_ids = next(p["input_ids"] for p in prompts_doc["prompts"] if p["id"] == "raw_03_mamba_multichunk")
    emb_w = load_t("backbone.embeddings.weight")
    x_emb = emb_w[torch.tensor(mc_ids, dtype=torch.long)]  # [210, 2688] BF16

    norm_w = load_t("backbone.layers.0.norm.weight")
    win0 = load_t("backbone.layers.0.mixer.in_proj.weight").float()
    wout0 = load_t("backbone.layers.0.mixer.out_proj.weight").float()
    conv_w = load_t("backbone.layers.0.mixer.conv1d.weight")
    conv_b = load_t("backbone.layers.0.mixer.conv1d.bias")
    dt_b = load_t("backbone.layers.0.mixer.dt_bias")
    ssm_a = -torch.exp(load_t("backbone.layers.0.mixer.A_log").float())
    ssm_d = load_t("backbone.layers.0.mixer.D")
    ssm_nw = load_t("backbone.layers.0.mixer.norm.weight")

    ref_out, ref_ssm = run_mamba2_l0_cpu(x_emb, norm_w, win0, conv_w, conv_b, dt_b, ssm_a, ssm_d, ssm_nw, wout0)

    def eval_l0_variant(name: str, win_q: torch.Tensor, wout_q: torch.Tensor, keep_dt_bf16: bool = False) -> dict:
        wi = win_q.clone()
        if keep_dt_bf16:
            wi[10240:, :] = win0[10240:, :]
        out_q, ssm_q = run_mamba2_l0_cpu(x_emb, norm_w, wi, conv_w, conv_b, dt_b, ssm_a, ssm_d, ssm_nw, wout_q)

        def cmp(a: np.ndarray, b: np.ndarray) -> dict:
            af, bf = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
            d = bf - af
            na, nb, nd = float(np.linalg.norm(af)), float(np.linalg.norm(bf)), float(np.linalg.norm(d))
            return {
                "cos": round(float(np.dot(af, bf) / (na * nb)), 8),
                "rel_l2": round(nd / na, 6),
                "max_abs": round(float(np.max(np.abs(d))), 6),
                "norm_ratio": round(nb / na, 6),
            }

        return {
            "name": name,
            "keep_dt_bf16": keep_dt_bf16,
            "out_T210": cmp(ref_out, out_q),
            "ssm_state_T210": cmp(ref_ssm, ssm_q),
        }

    q_variants = [
        ("fp8_e4m3_tensor",           quant_dequant_fp8_e4m3_per_tensor(win0), quant_dequant_fp8_e4m3_per_tensor(wout0), False),
        ("fp8_e4m3_row",              quant_dequant_fp8_e4m3_per_row(win0),    quant_dequant_fp8_e4m3_per_row(wout0),    False),
        ("fp8_e4m3_row_bf16dt",       quant_dequant_fp8_e4m3_per_row(win0),    quant_dequant_fp8_e4m3_per_row(wout0),    True),
        ("fp8_e4m3_blk32",            quant_dequant_fp8_e4m3_blk32(win0),      quant_dequant_fp8_e4m3_blk32(wout0),      False),
        ("fp8_e4m3_blk32_bf16dt",     quant_dequant_fp8_e4m3_blk32(win0),      quant_dequant_fp8_e4m3_blk32(wout0),      True),
        ("q8_0_blk32",                quant_dequant_q8_0_blk32(win0),          quant_dequant_q8_0_blk32(wout0),          False),
        ("q8_0_blk32_bf16dt",         quant_dequant_q8_0_blk32(win0),          quant_dequant_q8_0_blk32(wout0),          True),
        ("iq4_nl_blk32",              quant_dequant_iq4_nl_blk32(win0),        quant_dequant_iq4_nl_blk32(wout0),        False),
        ("iq4_nl_blk32_bf16dt",       quant_dequant_iq4_nl_blk32(win0),        quant_dequant_iq4_nl_blk32(wout0),        True),
    ]
    l0_probe = [eval_l0_variant(n, wi, wo, kdt) for n, wi, wo, kdt in q_variants]

    # 3. Hardware roofline arithmetic for Mamba-2 8-bit weight-only on KING (RTX 3070)
    # 23x in_proj [10304, 2688] = 636,999,680 params; 23x out_proj [2688, 4096] = 253,231,104 params; total = 890,230,784 params
    bf16_mb = 890230784 * 2 / 1e6     # 1,780.46 MB
    fp8_row_mb = 890230784 * 1 / 1e6  # 890.23 MB (plus ~1.2 MB scales)
    q8_blk32_mb = 890230784 * (34.0 / 32.0) / 1e6  # 945.87 MB
    vram_freed_fp8_mib = (bf16_mb - fp8_row_mb) * 1e6 / (1024**2)   # 849.0 MiB -> +158 IQ4_NL slots!
    vram_freed_q8_mib = (bf16_mb - q8_blk32_mb) * 1e6 / (1024**2)   # 795.9 MiB -> +148 IQ4_NL slots!
    extra_slots_fp8 = int(vram_freed_fp8_mib * 1024 * 1024 / 5612544)
    extra_slots_q8 = int(vram_freed_q8_mib * 1024 * 1024 / 5612544)

    # Simulate exact LRFU bg=0 cache hit improvement at 128k with 652 -> 810 slots (FP8) and 800 slots (Q8_0)
    pf128 = np.fromfile("/tmp/pf_128k.bin", dtype=np.uint64)
    route128 = np.fromfile("/tmp/route_128k.bin", dtype=np.int16).reshape(255, 23, 6)
    def sim_slots(slots: int, mamba_ms: float) -> dict:
        score = np.zeros(2944, dtype=np.float32)
        in_cache = {}
        slot_to_key = [-1] * slots
        norm_pf = np.zeros(2944, dtype=np.float32)
        for es in range(23):
            sl = pf128[es * 128:(es + 1) * 128]
            if sl.max() > 0:
                norm_pf[es * 128:(es + 1) * 128] = sl / float(sl.max())
        order = sorted(range(2944), key=lambda k: (-float(norm_pf[k]), -int(pf128[k]), k))
        for i, k in enumerate([k for k in order if pf128[k] > 0][:slots]):
            slot_to_key[i] = k; in_cache[k] = i; score[k] = np.float32(0.25 + 0.75 * norm_pf[k])
        hits = 0
        moe_us = 0.0
        for t in range(255):
            score *= np.float32(0.96)
            for es in range(23):
                pinned = set(); l_miss = []; n_h = 0
                for key in sorted(int(x) for x in route128[t, es]):
                    score[key] += np.float32(1.0)
                    if key in in_cache: hits += 1; n_h += 1; pinned.add(in_cache[key])
                    else: l_miss.append(key)
                l_miss.sort(key=lambda k: -float(score[k]))
                M = len(l_miss)
                t_g0 = 34.0 + 15.2 * n_h
                c0 = max(t_g0, M * 91.5)
                if M >= 3:
                    c1 = max(t_g0 + 244.0, (M - 1) * 91.5)
                    moe_us += 10.0 + min(c0, c1)
                    if c1 < c0:
                        key = l_miss[0]
                        bs, bv = -1, float("inf")
                        for s in range(slots):
                            if s in pinned: continue
                            ok = slot_to_key[s]
                            if ok < 0: bs, bv = s, -1.0; break
                            v = float(score[ok])
                            if v < bv: bv, bs = v, s
                        if bs >= 0 and (bv < 0.0 or float(score[key]) >= bv):
                            ok = slot_to_key[bs]
                            if ok >= 0: del in_cache[ok]
                            slot_to_key[bs] = key; in_cache[key] = bs; pinned.add(bs)
                else:
                    moe_us += 10.0 + c0
        moe_ms = moe_us / (255.0 * 1000.0)
        # Non-Mamba fixed sequential GPU @ 128k: Attn 2.33 + LM 1.04 + Router/Combine/Embed 0.50 = 3.87 ms
        tot_ms = 3.87 + mamba_ms + moe_ms
        return {
            "slots": slots,
            "hit_rate_pct": round(100.0 * hits / 35190.0, 2),
            "mamba_ms": round(mamba_ms, 3),
            "moe_body_ms": round(moe_ms, 3),
            "est_total_ms": round(tot_ms, 3),
            "est_tps": round(1000.0 / tot_ms, 2),
        }

    # Mamba BF16 measured = 5.00 ms (1,780.5 MB weights + 96.5 MB FP32 state R/W + 6 MB act = 1,883 MB @ 376 GB/s)
    # FP8 E4M3 per-row: 890.2 MB weights + 96.5 MB state + 6 MB act = 993 MB @ 365 GB/s -> 2.72 ms (-2.28 ms!)
    # Q8_0 block-32:    945.9 MB weights + 96.5 MB state + 6 MB act = 1,048 MB @ 365 GB/s -> 2.87 ms (-2.13 ms!)
    roofline = {
        "bf16_baseline_652slots": sim_slots(652, 5.00),
        "fp8_e4m3_row_810slots": sim_slots(652 + extra_slots_fp8, 2.72),
        "q8_0_blk32_800slots": sim_slots(652 + extra_slots_q8, 2.87),
        "vram_freed_fp8_mib": round(vram_freed_fp8_mib, 1),
        "extra_slots_fp8": extra_slots_fp8,
        "vram_freed_q8_mib": round(vram_freed_q8_mib, 1),
        "extra_slots_q8": extra_slots_q8,
    }

    res = {
        "mamba_23l_weight_stats": layer_stats,
        "l0_T210_cpu_probe": l0_probe,
        "roofline_128k": roofline,
    }
    Path("bench/tinker/lever3_mamba_fp8.json").write_text(json.dumps(res, indent=2) + "\n")

    print("=== LEVER 3 SUMMARY (Mamba-2 Weight-Only Quantization) ===")
    print("--- Weight SNR (dB) across 5 representative layers (in_proj / out_proj) ---")
    for r in layer_stats:
        if "in_proj_quant" in r:
            iq, oq = r["in_proj_quant"], r["out_proj_quant"]
            print(
                f"  L{r['lidx']:02d} (kurt in={r['in_proj_dist']['kurtosis']:5.1f} dt={r['in_proj_dt64_dist']['kurtosis']:4.1f} out={r['out_proj_dist']['kurtosis']:5.1f}): "
                f"FP8_tens={iq['fp8_e4m3_tensor']['snr_db']:5.1f}/{oq['fp8_e4m3_tensor']['snr_db']:5.1f} | "
                f"FP8_row={iq['fp8_e4m3_row']['snr_db']:5.1f}/{oq['fp8_e4m3_row']['snr_db']:5.1f} | "
                f"FP8_b32={iq['fp8_e4m3_blk32']['snr_db']:5.1f}/{oq['fp8_e4m3_blk32']['snr_db']:5.1f} | "
                f"Q8_0={iq['q8_0_blk32']['snr_db']:5.1f}/{oq['q8_0_blk32']['snr_db']:5.1f} | "
                f"IQ4={iq['iq4_nl_blk32']['snr_db']:5.1f}/{oq['iq4_nl_blk32']['snr_db']:5.1f}"
            )
    print("\n--- Real L00 Mamba-2 T=210 Multi-Chunk CPU Probe (vs Exact BF16) ---")
    for p in l0_probe:
        o, s = p["out_T210"], p["ssm_state_T210"]
        print(f"  {p['name']:24s}: out cos={o['cos']:.8f} rl2={o['rel_l2']:.5f} | ssm_state cos={s['cos']:.8f} rl2={s['rel_l2']:.5f} norm_ratio={s['norm_ratio']:.6f}")
    print("\n--- 128k Roofline Impact (Weight-Only 8-bit Mamba + Freed VRAM Cache Slots) ---")
    for k in ("bf16_baseline_652slots", "q8_0_blk32_800slots", "fp8_e4m3_row_810slots"):
        v = roofline[k]
        print(f"  {k:24s}: mamba={v['mamba_ms']:.2f}ms slots={v['slots']} hit={v['hit_rate_pct']}% moe={v['moe_body_ms']:.2f}ms -> {v['est_tps']:.2f} tok/s ({v['est_total_ms']:.2f} ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
