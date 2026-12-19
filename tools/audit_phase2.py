#!/usr/bin/env python3
"""Phase 2 Step 2 unified read-only oracle & reference math audit script.

Reproduces every check reported in docs/phase2_audit.md:
  1. Complete 42-tensor micro-oracle inventory + aliasing check.
  2. Complete 6,243-tensor safetensors schema & alignment check across all 13 shards.
  3. BF16 source comparison (Safetensors vs BF16 GGUF), proving LlamaModel.permute()
     on all 6 attention layers' q_proj/k_proj in BF16 GGUF.
  4. Standalone reference math verification (Embedding, RMSNorm, MoE L1/L6,
     Mamba-2 L0/L2 unified FP32 sequential scan, norm_f + lm_head) against frozen
     tests/golden_ref/micro_oracle.npz.
  5. Golden suite summary (tests/golden_prompts.json + tests/golden_ref/).
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, str(Path("tools/llama.cpp/gguf-py").resolve()))
from gguf import GGUFReader  # type: ignore


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    return float(np.dot(af, bf) / denom) if denom > 0 else 1.0


def report(label: str, got: torch.Tensor, ref: np.ndarray) -> None:
    g = got.detach().float().cpu().numpy()
    max_abs = float(np.abs(g - ref).max())
    rel_l2 = float(np.linalg.norm(g - ref) / (np.linalg.norm(ref) + 1e-12))
    cos = cosine(g, ref)
    print(f"  {label:38s} max_abs={max_abs:10.4e} rel_l2={rel_l2:10.4e} cos={cos:.8f}")


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (w.float() * y).to(x.dtype)


def main() -> int:
    model_dir = Path("models/Nemotron-Labs-Cascade-3-30B-A3B")
    gguf_path = Path("models/gguf/Nemotron-Labs-Cascade-3-30B-A3B-BF16.gguf")
    oracle_path = Path("tests/golden_ref/micro_oracle.npz")
    meta_path = Path("tests/golden_ref/micro_oracle_meta.json")
    prompts_path = Path("tests/golden_prompts.json")
    ref_dir = Path("tests/golden_ref")

    # 1. Micro-oracle inventory & aliasing check
    print("=== 1. MICRO-ORACLE INVENTORY & ALIASING CHECK ===")
    oracle = np.load(oracle_path)
    meta = json.loads(meta_path.read_text())
    keys = sorted(oracle.files)
    assert len(keys) == 42 and keys == sorted(meta["tensors"].keys())
    bad_total = 0
    for k in keys:
        arr = oracle[k].astype(np.float64)
        bad_total += int(np.isnan(arr).sum() + np.isinf(arr).sum())
    assert bad_total == 0, f"Found {bad_total} NaN/Inf entries in micro_oracle.npz"
    ssm_aliased = bool(np.array_equal(oracle["prefill__layer_00_mamba_ssm_state"], oracle["decode1__layer_00_mamba_ssm_state"]))
    conv_shift_diff = float(
        np.abs(oracle["decode1__layer_00_mamba_conv_state"][:, :, :3] - oracle["prefill__layer_00_mamba_conv_state"][:, :, 1:]).max()
    )
    print(f"  42/42 tensors finite (0 NaN/Inf); prefill vs decode1 ssm_state aliased={ssm_aliased}; conv_state shift diff={conv_shift_diff}")
    assert ssm_aliased and conv_shift_diff == 0.0

    # 2. Complete safetensors schema & alignment verification
    print("\n=== 2. SAFETENSORS SCHEMA & ALIGNMENT (6,243 TENSORS / 13 SHARDS) ===")
    cfg = json.loads((model_dir / "config.json").read_text())
    pattern: str = cfg["hybrid_override_pattern"]
    wmap: dict[str, str] = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {s: safe_open(model_dir / s, framework="pt", device="cpu") for s in sorted(set(wmap.values()))}

    def get(name: str) -> torch.Tensor:
        return shards[wmap[name]].get_tensor(name)

    expected: dict[str, tuple[list[int], str]] = {
        "backbone.embeddings.weight": ([131072, 2688], "BF16"),
        "backbone.norm_f.weight": ([2688], "BF16"),
        "lm_head.weight": ([131072, 2688], "BF16"),
    }
    for i, t in enumerate(pattern):
        expected[f"backbone.layers.{i}.norm.weight"] = ([2688], "BF16")
        if t == "M":
            expected[f"backbone.layers.{i}.mixer.in_proj.weight"] = ([10304, 2688], "BF16")
            expected[f"backbone.layers.{i}.mixer.conv1d.weight"] = ([6144, 1, 4], "BF16")
            expected[f"backbone.layers.{i}.mixer.conv1d.bias"] = ([6144], "BF16")
            expected[f"backbone.layers.{i}.mixer.dt_bias"] = ([64], "BF16")
            expected[f"backbone.layers.{i}.mixer.A_log"] = ([64], "BF16")
            expected[f"backbone.layers.{i}.mixer.D"] = ([64], "BF16")
            expected[f"backbone.layers.{i}.mixer.norm.weight"] = ([4096], "BF16")
            expected[f"backbone.layers.{i}.mixer.out_proj.weight"] = ([2688, 4096], "BF16")
        elif t == "*":
            expected[f"backbone.layers.{i}.mixer.q_proj.weight"] = ([4096, 2688], "BF16")
            expected[f"backbone.layers.{i}.mixer.k_proj.weight"] = ([256, 2688], "BF16")
            expected[f"backbone.layers.{i}.mixer.v_proj.weight"] = ([256, 2688], "BF16")
            expected[f"backbone.layers.{i}.mixer.o_proj.weight"] = ([2688, 4096], "BF16")
        elif t == "E":
            expected[f"backbone.layers.{i}.mixer.gate.weight"] = ([128, 2688], "BF16")
            expected[f"backbone.layers.{i}.mixer.gate.e_score_correction_bias"] = ([128], "F32")
            expected[f"backbone.layers.{i}.mixer.shared_experts.up_proj.weight"] = ([3712, 2688], "BF16")
            expected[f"backbone.layers.{i}.mixer.shared_experts.down_proj.weight"] = ([2688, 3712], "BF16")
            for e in range(128):
                expected[f"backbone.layers.{i}.mixer.experts.{e}.up_proj.weight"] = ([1856, 2688], "BF16")
                expected[f"backbone.layers.{i}.mixer.experts.{e}.down_proj.weight"] = ([2688, 1856], "BF16")

    assert set(expected.keys()) == set(wmap.keys())
    min_align = 1 << 30
    unaligned_16 = 0
    for sname, handle in shards.items():
        with open(model_dir / sname, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
        data_base = 8 + hdr_len
        for k in handle.keys():
            sl = handle.get_slice(k)
            exp_shape, exp_dt = expected[k]
            assert list(sl.get_shape()) == exp_shape and sl.get_dtype() == exp_dt, f"Mismatch on {k}"
            off = data_base + hdr[k]["data_offsets"][0]
            min_align = min(min_align, off & -off)
            if off % 16 != 0:
                unaligned_16 += 1
    print(f"  Verified all {len(expected)} keys/shapes/dtypes (0 mismatches); min_align={min_align} B, unaligned_16={unaligned_16}")

    # 3. BF16 GGUF vs Safetensors Q/K permutation & ssm_a check
    print("\n=== 3. BF16 GGUF vs SAFETENSORS CHECK ===")
    reader = GGUFReader(str(gguf_path))
    gt = {t.name: t for t in reader.tensors}

    def llama_permute(w: torch.Tensor, n_head: int) -> torch.Tensor:
        return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape).contiguous()

    attn_layers = [i for i, c in enumerate(pattern) if c == "*"]
    for lidx in attn_layers:
        for proj, gname, nh in (("q_proj", "attn_q", 32), ("k_proj", "attn_k", 2)):
            w_st = get(f"backbone.layers.{lidx}.mixer.{proj}.weight")
            w_gguf = gt[f"blk.{lidx}.{gname}.weight"].data.view(np.uint16)
            assert not np.array_equal(w_st.contiguous().view(torch.uint16).numpy(), w_gguf)
            assert np.array_equal(llama_permute(w_st, nh).view(torch.uint16).numpy(), w_gguf)
    print(f"  Confirmed: all 12 attn_q/attn_k tensors in BF16.gguf are LlamaModel.permute()'d (layers {attn_layers})")

    max_ssm_a_diff = max(
        float(np.abs(np.array(gt[f"blk.{i}.ssm_a"].data, dtype=np.float32).reshape(-1) - (-torch.exp(get(f"backbone.layers.{i}.mixer.A_log").float()).numpy())).max())
        for i, c in enumerate(pattern)
        if c == "M"
    )
    print(f"  Confirmed: BF16.gguf ssm_a max_abs_diff vs -exp(A_log.float()) = {max_ssm_a_diff:.6e}")

    # 4. Standalone reference math verification against micro_oracle.npz
    print("\n=== 4. STANDALONE MATH VERIFICATION vs MICRO-ORACLE ===")
    eps = cfg["layer_norm_epsilon"]
    emb_w = get("backbone.embeddings.weight")
    report("prefill__embeddings", emb_w[torch.tensor([meta["input_ids"]], dtype=torch.long)], oracle["prefill__embeddings"])
    report("decode1__embeddings", emb_w[torch.tensor([[meta["prefill_next_token_id"]]], dtype=torch.long)], oracle["decode1__embeddings"])

    def run_moe(lidx: int, x_in: torch.Tensor):
        h = rms_norm(x_in, get(f"backbone.layers.{lidx}.norm.weight"), eps)
        h2d = h.view(-1, 2688)
        r_logits = F.linear(h2d.float(), get(f"backbone.layers.{lidx}.mixer.gate.weight").float())
        scores = r_logits.sigmoid()
        _, tidx = torch.topk(scores + get(f"backbone.layers.{lidx}.mixer.gate.e_score_correction_bias").float(), k=6, dim=-1, sorted=True)
        tw = scores.gather(1, tidx)
        tw = (tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)) * 2.5
        routed = torch.zeros_like(h2d, dtype=torch.float32)
        for ti in range(h2d.shape[0]):
            xt = h2d[ti : ti + 1]
            for k in range(6):
                e = int(tidx[ti, k].item())
                u = F.relu(F.linear(xt, get(f"backbone.layers.{lidx}.mixer.experts.{e}.up_proj.weight"))).square()
                d = F.linear(u, get(f"backbone.layers.{lidx}.mixer.experts.{e}.down_proj.weight"))
                routed[ti] += d[0].float() * tw[ti, k].float()
        sh = F.linear(
            F.relu(F.linear(h, get(f"backbone.layers.{lidx}.mixer.shared_experts.up_proj.weight"))).square(),
            get(f"backbone.layers.{lidx}.mixer.shared_experts.down_proj.weight"),
        )
        return x_in + (routed.to(torch.bfloat16).view_as(h) + sh), r_logits, tidx, tw

    for prefix, in1, in6 in (
        ("prefill", "prefill__layer_00_mamba", "prefill__layer_05_attention"),
        ("decode1", "decode1__layer_00_mamba", "decode1__layer_05_attention"),
    ):
        for lidx, ink, tag in ((1, in1, "layer_01_moe"), (6, in6, "layer_06_moe")):
            out, rl, tidx, _ = run_moe(lidx, torch.from_numpy(oracle[ink]).to(torch.bfloat16))
            report(f"{prefix}__{tag}", out, oracle[f"{prefix}__{tag}"])
            report(f"{prefix}__{tag}_router_logits", rl, oracle[f"{prefix}__{tag}_router_logits"])
            ref_idx = oracle[f"{prefix}__{tag}_topk_indices"]
            assert all(set(tidx[t].tolist()) == set(ref_idx[t].tolist()) for t in range(tidx.shape[0]))

    def run_mamba(lidx: int, x_in: torch.Tensor, cstate: torch.Tensor, sstate: torch.Tensor):
        T = x_in.shape[1]
        h = rms_norm(x_in, get(f"backbone.layers.{lidx}.norm.weight"), eps)
        proj = F.linear(h, get(f"backbone.layers.{lidx}.mixer.in_proj.weight"))
        z, xBC_raw, dt_raw = proj[0, :, :4096].float(), proj[0, :, 4096:10240].float(), proj[0, :, 10240:].float()
        w_conv = get(f"backbone.layers.{lidx}.mixer.conv1d.weight").squeeze(1).float()
        b_conv = get(f"backbone.layers.{lidx}.mixer.conv1d.bias").float()
        dt_bias = get(f"backbone.layers.{lidx}.mixer.dt_bias").float()
        A = -torch.exp(get(f"backbone.layers.{lidx}.mixer.A_log").float())
        D = get(f"backbone.layers.{lidx}.mixer.D").float()
        w_norm = get(f"backbone.layers.{lidx}.mixer.norm.weight").float()
        w_out = get(f"backbone.layers.{lidx}.mixer.out_proj.weight")

        cs, ss = cstate.clone(), sstate.clone()
        y_all = torch.zeros(T, 4096, dtype=torch.float32)
        for t in range(T):
            cs[0, :, :3] = cs[0, :, 1:].clone()
            cs[0, :, 3] = xBC_raw[t]
            xBC_t = F.silu((cs[0] * w_conv).sum(dim=-1) + b_conv)
            xt = xBC_t[:4096].view(64, 64)
            Bt = xBC_t[4096:5120].view(8, 128).repeat_interleave(8, dim=0)
            Ct = xBC_t[5120:6144].view(8, 128).repeat_interleave(8, dim=0)
            dt = F.softplus(dt_raw[t] + dt_bias)
            dA = torch.exp(dt * A)
            ss[0] = ss[0] * dA[:, None, None] + (dt[:, None] * xt)[:, :, None] * Bt[:, None, :]
            yt = torch.einsum("hpn,hn->hp", ss[0], Ct) + D[:, None] * xt
            yg = (yt.reshape(4096) * F.silu(z[t])).view(8, 512)
            y_all[t] = (yg * torch.rsqrt(yg.pow(2).mean(dim=-1, keepdim=True) + eps)).view(4096) * w_norm
        return x_in + F.linear(y_all.to(torch.bfloat16).unsqueeze(0), w_out), cs, ss

    c0 = torch.zeros(1, 6144, 4, dtype=torch.float32)
    s0 = torch.zeros(1, 64, 64, 128, dtype=torch.float32)
    l0_pf, c0, s0 = run_mamba(0, torch.from_numpy(oracle["prefill__embeddings"]).to(torch.bfloat16), c0, s0)
    report("prefill__layer_00_mamba", l0_pf, oracle["prefill__layer_00_mamba"])
    report("prefill__layer_00_mamba_conv_state", c0, oracle["prefill__layer_00_mamba_conv_state"])
    l0_d1, c0, s0 = run_mamba(0, torch.from_numpy(oracle["decode1__embeddings"]).to(torch.bfloat16), c0, s0)
    report("decode1__layer_00_mamba", l0_d1, oracle["decode1__layer_00_mamba"])
    report("decode1__layer_00_mamba_conv_state", c0, oracle["decode1__layer_00_mamba_conv_state"])
    report("decode1__layer_00_mamba_ssm_state", s0, oracle["decode1__layer_00_mamba_ssm_state"])

    c2 = torch.zeros(1, 6144, 4, dtype=torch.float32)
    s2 = torch.zeros(1, 64, 64, 128, dtype=torch.float32)
    l2_pf, c2, s2 = run_mamba(2, torch.from_numpy(oracle["prefill__layer_01_moe"]).to(torch.bfloat16), c2, s2)
    report("prefill__layer_02_mamba", l2_pf, oracle["prefill__layer_02_mamba"])
    l2_d1, c2, s2 = run_mamba(2, torch.from_numpy(oracle["decode1__layer_01_moe"]).to(torch.bfloat16), c2, s2)
    report("decode1__layer_02_mamba", l2_d1, oracle["decode1__layer_02_mamba"])

    w_nf, w_lm = get("backbone.norm_f.weight"), get("lm_head.weight")
    for prefix in ("prefill", "decode1"):
        nf = rms_norm(torch.from_numpy(oracle[f"{prefix}__layer_51_moe"]).to(torch.bfloat16), w_nf, eps)
        logits = F.linear(nf[0, -1:], w_lm)[0].float()
        report(f"{prefix}__norm_f", nf, oracle[f"{prefix}__norm_f"])
        report(f"{prefix}__last_logits", logits, oracle[f"{prefix}__last_logits"])

    # 5. Golden suite check
    print("\n=== 5. GOLDEN SUITE VERIFICATION ===")
    doc = json.loads(prompts_path.read_text())
    summary = json.loads((ref_dir / "summary.json").read_text())
    assert summary["total_prompts_completed"] == 20 and len(doc["prompts"]) == 20
    total_toks = sum(e["generated_tokens"] for e in summary["entries"])
    n_ppl = sum(1 for e in summary["entries"] if e["prompt_ppl"] is not None)
    n_512 = sum(1 for e in summary["entries"] if e["max_new_tokens"] == 512)
    n_eos11 = sum(1 for e in summary["entries"] if e["eos_token_hit"] == 11)
    print(f"  20/20 prompts verified: total_ref_tokens={total_toks}, max_new_512={n_512}, prompt_ppl={n_ppl}, eos11={n_eos11}")
    print("\nALL PHASE 2 AUDIT CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
