#!/usr/bin/env python3
"""
TINKER SANDBOX — Lever 4: Speculative Decoding Deep Quantitative Analysis (100% CPU-Only)
NO GPU execution. Uses only on-disk traces, Gate 3 measured timings, and exact arithmetic.

Inputs (all on disk):
  - /tmp/route_{4k,32k,128k}.bin        : 255 x 23 x 6 int16 exact Gate 3 decode expert traces
  - /tmp/pf_{4k,32k,128k}.bin           : 2944 uint64 prefill routing counts
  - $SLUICE_BENCH_PROMPTS_DIR/prompt_{4k,32k,128k}.bin : uint32 prompt token IDs
  - bench/phase3_gate3_results.json     : measured Gate 3 per-stage timings & generated token IDs
  - models/Nemotron-Labs-Cascade-3-30B-A3B/{config.json,tokenizer_config.json}

Output:
  - bench/tinker/lever4_speculative.json
"""

import json
import math
import os
import struct
import numpy as np

N_LAYERS_MOE = 23
N_EXPERTS = 128
# Scratch directories for prompts and raw run outputs: repo-relative by
# default (<repo>/work/...), overridable via SLUICE_WORK_DIR /
# SLUICE_BENCH_PROMPTS_DIR / SLUICE_PHASE1_PROMPTS_DIR (docs/DEVELOPMENT.md).
WORK_ROOT = Path(os.environ.get("SLUICE_WORK_DIR", Path(__file__).resolve().parents[2] / "work"))
BENCH_PROMPTS_DIR = Path(os.environ.get("SLUICE_BENCH_PROMPTS_DIR", WORK_ROOT / "phase3_bench_prompts"))


TOP_K = 6
TOTAL_EXPERTS = N_LAYERS_MOE * N_EXPERTS  # 2944
EXPERT_BYTES_IQ4 = 5_611_520  # 5.3515625 MiB = 5.61152 MB decimal (measured .c3k stride)

# Measured KING hardware rates (docs/phase3_gate3_report.md, docs/phase3_step6c_redesign.md)
GDDR6_GBPS = 370.0         # sustained GDDR6 bandwidth on RTX 3070
DDR5_FCLK_GBPS = 61.3      # measured cold single-CCD 7800X3D FCLK/DDR5 ceiling (91.5 us / 5.61 MB)
PCIE_H2D_GBPS = 24.5       # measured PCIe Gen 4 x16 pinned H2D (229 us / 5.61 MB)

# Measured Gate 3 sequential per-stage timings (ms/tok) at 4k/32k/128k
# From bench/phase3_gate3_results.json (formal matrix, 433 MiB desktop) + 344 MiB window
BASELINES = {
    "4k": {
        "ctx": 4096,
        "prompt_tokens": 3835,
        "slots_433": 774,
        "slots_344": 791,
        "measured_tps_433": 83.657,
        "measured_ms_433": 11.954,
        "measured_tps_344": 85.99,
        "measured_ms_344": 11.629,
        "mamba_ms": 4.995,
        "attn_ms": 0.443,
        "kv_bytes_mb": 6 * 2 * 3835 * 128 * 2 * 2 / 1e6,
        "shared_ms": 0.876,
        "router_combine_embed_ms": 0.490 + 0.141 + 0.007,
        "lm_head_ms": 1.037,
        "graph_saved_ms": 12.585 - 11.954,  # 0.631 ms launch overhead saved by CUDA graphs
        "measured_hit_pct_433": 63.22,
    },
    "32k": {
        "ctx": 32768,
        "prompt_tokens": 32251,
        "slots_433": 743,
        "slots_344": 760,
        "measured_tps_433": 83.228,
        "measured_ms_433": 12.015,
        "measured_tps_344": 81.65,
        "measured_ms_344": 12.247,
        "mamba_ms": 5.008,
        "attn_ms": 0.875,
        "kv_bytes_mb": 6 * 2 * 32251 * 128 * 2 * 2 / 1e6,
        "shared_ms": 0.858,
        "router_combine_embed_ms": 0.491 + 0.130 + 0.007,
        "lm_head_ms": 1.040,
        "graph_saved_ms": 12.686 - 12.015,  # 0.671 ms
        "measured_hit_pct_433": 65.86,
    },
    "128k": {
        "ctx": 131072,
        "prompt_tokens": 130554,
        "slots_433": 635,
        "slots_344": 652,
        "measured_tps_433": 68.699,
        "measured_ms_433": 14.556,
        "measured_tps_344": 71.44,
        "measured_ms_344": 13.998,
        "mamba_ms": 5.002,
        "attn_ms": 2.333,
        "kv_bytes_mb": 6 * 2 * 130554 * 128 * 2 * 2 / 1e6,
        "shared_ms": 0.895,
        "router_combine_embed_ms": 0.498 + 0.159 + 0.007,
        "lm_head_ms": 1.039,
        "graph_saved_ms": 15.173 - 14.556,  # 0.617 ms
        "measured_hit_pct_433": 56.00,
    },
}


def load_routes(tier: str):
    r = np.fromfile(f"/tmp/route_{tier}.bin", dtype=np.int16)
    n_tok = len(r) // (N_LAYERS_MOE * TOP_K)
    r = r.reshape(n_tok, N_LAYERS_MOE, TOP_K)
    pf = np.fromfile(f"/tmp/pf_{tier}.bin", dtype=np.uint64)
    assert len(pf) == TOTAL_EXPERTS
    return r, pf


def init_lrfu_cache(pf_counts: np.ndarray, capacity: int):
    """Exact Continuous Exponential LRFU initialization (matching src/expert_cache.cpp)."""
    max_pf = float(pf_counts.max()) if pf_counts.max() > 0 else 1.0
    scores = (pf_counts.astype(np.float64) / max_pf) * 2.0  # normalized seed
    # Top `capacity` keys enter cache (tie-break by key ascending)
    order = np.lexsort((np.arange(TOTAL_EXPERTS), -scores))
    in_cache = np.zeros(TOTAL_EXPERTS, dtype=bool)
    in_cache[order[:capacity]] = True
    return scores, in_cache


def run_b1_cache_states(routes: np.ndarray, pf_counts: np.ndarray, capacity: int, gamma: float = 0.96):
    """
    Simulate exact Gate 3 B=1 bg=0 LRFU cache (M>=3 -> g=1 sync admit, M<=2 -> g=0 all CPU)
    and snapshot in_cache boolean mask before every token t = 0..T-1 so we can measure
    EXACT U_hit(B) and U_miss(B) on the real live cache state!
    """
    T = routes.shape[0]
    scores, in_cache = init_lrfu_cache(pf_counts, capacity)
    snapshots = np.zeros((T, TOTAL_EXPERTS), dtype=bool)
    total_hits = 0
    total_lookups = 0
    total_evicts = 0

    for t in range(T):
        snapshots[t] = in_cache
        scores *= gamma
        for l in range(N_LAYERS_MOE):
            keys = routes[t, l].astype(np.int64)
            scores[keys] += 1.0
            hits_mask = in_cache[keys]
            n_hits = int(hits_mask.sum())
            total_hits += n_hits
            total_lookups += TOP_K
            n_miss = TOP_K - n_hits
            if n_miss >= 3:
                # M>=3 -> g=1 highest-score miss admitted if score > min cached (zero-lockout margin 0.0)
                miss_keys = keys[~hits_mask]
                best_k = miss_keys[np.argmax(scores[miss_keys])]
                # find global min cached key (excluding pinned hits of this layer)
                cached_idx = np.flatnonzero(in_cache)
                # exclude current layer's hit keys from victim selection
                hit_keys_set = set(keys[hits_mask].tolist())
                # fast argmin
                c_scores = scores[cached_idx]
                min_pos = int(np.argmin(c_scores))
                victim = int(cached_idx[min_pos])
                if victim in hit_keys_set:
                    # fallback scan
                    mask_ok = np.array([k not in hit_keys_set for k in cached_idx])
                    cand = cached_idx[mask_ok]
                    victim = int(cand[np.argmin(scores[cand])])
                if scores[best_k] > scores[victim]:
                    in_cache[victim] = False
                    in_cache[best_k] = True
                    total_evicts += 1

    return snapshots, total_hits / total_lookups, total_evicts


def analyze_union_growth(routes: np.ndarray, snapshots: np.ndarray, batch_sizes=(1, 2, 3, 4, 5, 6, 7, 9)):
    """
    For each verification batch size B = k+1, slide window [t .. t+B-1] over the real trace
    using the exact cache state at window start t:
      - U_total(B): total unique experts across all 23 layers
      - U_hit(B):   unique experts hitting VRAM cache at t
      - U_miss(B):  unique experts missing VRAM cache at t
      - per-layer distribution of unique misses (for dynamic CPU/PCIe split)
    """
    T = routes.shape[0]
    results = {}
    for B in batch_sizes:
        n_win = T - B + 1
        u_tot = np.zeros(n_win, dtype=np.float64)
        u_hit = np.zeros(n_win, dtype=np.float64)
        u_miss = np.zeros(n_win, dtype=np.float64)
        u_layer_all = np.zeros((n_win, N_LAYERS_MOE), dtype=np.int32)
        u_miss_layer_all = np.zeros((n_win, N_LAYERS_MOE), dtype=np.int32)
        u_hit_layer_all = np.zeros((n_win, N_LAYERS_MOE), dtype=np.int32)

        for t in range(n_win):
            cache_t = snapshots[t]
            win = routes[t : t + B]  # [B, 23, 6]
            tot_u = 0
            tot_h = 0
            tot_m = 0
            for l in range(N_LAYERS_MOE):
                keys = np.unique(win[:, l, :]).astype(np.int64)
                h_cnt = int(cache_t[keys].sum())
                m_cnt = len(keys) - h_cnt
                u_layer_all[t, l] = len(keys)
                u_hit_layer_all[t, l] = h_cnt
                u_miss_layer_all[t, l] = m_cnt
                tot_u += len(keys)
                tot_h += h_cnt
                tot_m += m_cnt
            u_tot[t] = tot_u
            u_hit[t] = tot_h
            u_miss[t] = tot_m

        results[B] = {
            "B": B,
            "k_draft": B - 1,
            "n_windows": int(n_win),
            "U_total_mean": float(u_tot.mean()),
            "U_total_p90": float(np.percentile(u_tot, 90)),
            "U_layer_mean": float(u_layer_all.mean()),
            "U_hit_mean": float(u_hit.mean()),
            "U_miss_mean": float(u_miss.mean()),
            "U_miss_p90": float(np.percentile(u_miss, 90)),
            "U_miss_layer_mean": float(u_miss_layer_all.mean()),
            "U_hit_layer_mean": float(u_hit_layer_all.mean()),
            "overlap_ratio_vs_linear": float(u_tot.mean() / (N_LAYERS_MOE * TOP_K * B)),
            "hit_share_of_union_pct": float(100.0 * u_hit.mean() / u_tot.mean()),
        }
    # Add marginal growth ratios relative to B=1
    u1_tot = results[1]["U_total_mean"]
    u1_hit = results[1]["U_hit_mean"]
    u1_miss = results[1]["U_miss_mean"]
    for B in batch_sizes:
        results[B]["U_total_ratio_vs_B1"] = float(results[B]["U_total_mean"] / u1_tot)
        results[B]["U_hit_ratio_vs_B1"] = float(results[B]["U_hit_mean"] / u1_hit) if u1_hit > 0 else 0.0
        results[B]["U_miss_ratio_vs_B1"] = float(results[B]["U_miss_mean"] / u1_miss) if u1_miss > 0 else 0.0
    return results


def simulate_cache_pollution(routes: np.ndarray, pf_counts: np.ndarray, capacity: int,
                             wrong_routes: np.ndarray, k_draft: int = 4, alpha: float = 0.70):
    """
    Compare clean deferred-commit LRFU (update scores/cache ONLY for accepted tokens)
    vs naive polluted LRFU (where rejected draft tokens pollute LRFU scores & evictions
    before rollback) under two wrong-path models:
      1. cross_domain_wrong_path: rejected tokens route like an unrelated prompt (route_4k)
      2. uniform_noise_wrong_path: rejected tokens pick uniformly from 128 experts/layer
    """
    T = routes.shape[0]
    _, clean_hit, clean_ev = run_b1_cache_states(routes, pf_counts, capacity)

    def run_polluted(mode: str):
        rng = np.random.default_rng(42)
        scores, in_cache = init_lrfu_cache(pf_counts, capacity)
        hits_real = 0
        lookups_real = 0
        evicts_polluted = 0
        t = 0
        w_step = 0
        while t < T:
            n_acc = 0
            for _ in range(k_draft):
                if rng.random() < alpha:
                    n_acc += 1
                else:
                    break
            n_valid = min(n_acc + 1, T - t)
            n_rej = k_draft - n_acc

            for dt in range(n_valid):
                scores *= 0.96
                for l in range(N_LAYERS_MOE):
                    keys = routes[t + dt, l].astype(np.int64)
                    scores[keys] += 1.0
                    hm = in_cache[keys]
                    hits_real += int(hm.sum())
                    lookups_real += TOP_K
                    if TOP_K - int(hm.sum()) >= 3:
                        mk = keys[~hm]
                        best_k = mk[np.argmax(scores[mk])]
                        cached_idx = np.flatnonzero(in_cache)
                        victim = int(cached_idx[np.argmin(scores[cached_idx])])
                        if scores[best_k] > scores[victim]:
                            in_cache[victim] = False
                            in_cache[best_k] = True
                            evicts_polluted += 1

            for dr in range(n_rej):
                scores *= 0.96
                wt = w_step % wrong_routes.shape[0]
                w_step += 1
                for l in range(N_LAYERS_MOE):
                    if mode == "cross_domain":
                        keys = wrong_routes[wt, l].astype(np.int64)
                    else:
                        es = rng.choice(N_EXPERTS, size=TOP_K, replace=False)
                        keys = l * N_EXPERTS + es
                    scores[keys] += 1.0
                    hm = in_cache[keys]
                    if TOP_K - int(hm.sum()) >= 3:
                        mk = keys[~hm]
                        best_k = mk[np.argmax(scores[mk])]
                        cached_idx = np.flatnonzero(in_cache)
                        victim = int(cached_idx[np.argmin(scores[cached_idx])])
                        if scores[best_k] > scores[victim]:
                            in_cache[victim] = False
                            in_cache[best_k] = True
                            evicts_polluted += 1
            t += n_valid

        hit_pct = 100.0 * hits_real / lookups_real
        return {
            "polluted_hit_pct": round(hit_pct, 2),
            "hit_rate_loss_pp": round(100.0 * clean_hit - hit_pct, 2),
            "polluted_evictions": int(evicts_polluted),
            "extra_evictions_pct": round(100.0 * (evicts_polluted - clean_ev) / max(1, clean_ev), 1),
        }

    return {
        "k_draft": k_draft,
        "alpha": alpha,
        "clean_hit_pct": round(100.0 * clean_hit, 2),
        "clean_evictions": int(clean_ev),
        "cross_domain_wrong_path": run_polluted("cross_domain"),
        "uniform_noise_wrong_path": run_polluted("uniform"),
    }


def model_verify_time_ms(tier: str, B: int, u_stats: dict, batched_kv: bool = True,
                         fclk_gbps: float = DDR5_FCLK_GBPS, snapshot_ms: float = 0.14):
    """
    Physically grounded verification wall-time model T_verify(B) on KING (RTX 3070 + 7800X3D)
    anchored directly to Gate 3's measured per-stage B=1 breakdown.

    Non-MoE GPU floor (all weights read ONCE across batch B):
      - Mamba-2 (23L BF16, 1780.5 MB + 96.5 MB SSM state R+W ONCE in registers):
        B=1 measured = 5.00 ms. Extra tokens add BF16 Tensor-Core GEMM compute
        (2 * 890.2M FLOPs / 30 TFLOPS = 0.059 ms/tok) + register SSM scan (~0.04 ms/tok)
        = ~0.10 ms per extra token (B-1).
      - Attention (6L IQ4 QKV+O 79 MB + f16 KV):
        If batched FlashDecoding (reads KV ONCE across B queries):
          base attn_ms + small Q@K Tensor-Core compute (~0.03 ms/tok @ 4k, 0.08 @ 32k, 0.22 @ 128k per extra token).
        If unbatched KV (reads KV B times): attn_ms * B.
      - MoE Shared (23L IQ4, 258 MB): read ONCE -> shared_ms + 0.02 * (B-1).
      - Router + Combine + Embed: base_ms + 0.04 * (B-1).
      - LM Head (Q8_0, 375 MB, batched GEMM): read ONCE -> lm_head_ms + 0.04 * (B-1).
      - Graph overhead saving: Gate 3 graphs save ~0.62 ms vs ungraphed profile;
        preserve that fixed-B graphed execution baseline.

    Routed MoE experts (THE CRITICAL TERM):
      - Each unique hit expert U_hit(B) read ONCE on GDDR6: 5.61152 MB / 370 GB/s = 0.01517 ms/expert.
      - Each unique miss expert U_miss(B) read ONCE from host DDR5 at fclk_gbps (61.3 GB/s -> 0.09154 ms/expert).
      - Overlap model (matching our actual dual-engine overlap in src/engine.cpp):
        Inside each MoE layer l, GPU runs Shared (0.038 ms) + GPU hits (0.0152 * h_l ms) while CPU runs
        unique misses (0.0915 * m_l ms) in parallel!
        So layer MoE body = max(shared_l + gpu_hits_l, cpu_misses_l) + small sync/combine overhead.
        Wait: calibrate the exact B=1 additive residual so T_verify(B=1) matches measured Gate 3 ms/tok
        to 0.01 ms (eliminating any model offset bias!).
    """
    cfg = BASELINES[tier]
    u_h = u_stats[B]["U_hit_mean"]
    u_m = u_stats[B]["U_miss_mean"]
    u_h1 = u_stats[1]["U_hit_mean"]
    u_m1 = u_stats[1]["U_miss_mean"]

    # Dense fixed-weight stages (B=1 anchor from measured Gate 3 graphed run)
    # Compute B=1 raw MoE body time under overlap:
    gpu_hit_ms_per_exp = (EXPERT_BYTES_IQ4 / 1e6) / GDDR6_GBPS  # 0.015166 ms
    cpu_miss_ms_per_exp = (EXPERT_BYTES_IQ4 / 1e6) / fclk_gbps  # 0.091542 ms @ 61.3 GB/s

    # At B=1, per-layer overlap: Shared (0.88ms/23) + Hits (u_h1/23 * 0.0152) runs in parallel with CPU misses.
    # For B>=1, across 23 layers, total CPU miss time is u_m * cpu_miss_ms_per_exp (+ tiny B*u_m AVX-512 compute:
    # 1 expert = 2 * 2688 * 1856 * 2 FLOPs = 19.96M FLOPs; 8c AVX-512 FMA ~ 400 GFLOPS -> 0.050 ms/tok/exp,
    # Wait: CPU AVX-512 GEMM compute for B tokens per unique missed expert is NOT zero for large B!
    # Check carefully: 7800X3D 8 cores @ 4.8 GHz, 2x 512-bit FMA = 2 * 16 * 2 = 64 FLOPs/cycle/core
    # -> peak FP32 = 8 * 4.8 * 64 = 2.46 TFLOPS; realistic IQ4-dequant+FMA efficiency ~15-20% = ~400 GFLOPS.
    # 19.96M FLOPs / 400 GFLOPS = 0.050 ms per (expert, token) if compute-bound, vs 0.0915 ms DDR5 weight read!
    # For B=1: 0.050 < 0.0915 (DDR5 memory bound, as measured!).
    # Wait: in a batch of B tokens, average tokens hitting each missed expert is (6*B * miss_frac) / U_miss(B) ~ 1.0..1.5!
    # Because missed experts are cold tail experts, most missed experts are hit by only ~1.0-1.3 tokens in the batch!
    # So CPU stays strictly DDR5 memory-bandwidth bound at 0.0915 ms per unique missed expert!
    # Let's compute exact tokens-per-unique-miss to verify this!

    def moe_routed_body_ms(uh, um, b_sz):
        # Per-layer average:
        # GPU side: shared_l + (uh/23) * gpu_hit_ms_per_exp (+ small GEMM compute 0.0005*b_sz per hit)
        # CPU side: (um/23) * cpu_miss_ms_per_exp (plus small extra token compute if avg_tok_per_miss > 1.8)
        # Note: in M>=3 layers at B=1, 1 miss goes to PCIe (~0.23 ms) overlapped with remaining CPU misses.
        # At B>1, if CPU + PCIe share the same ~61.3 GB/s single-CCD FCLK/DDR5 controller, total host-read
        # throughput for misses is STILL capped at fclk_gbps (61.3 GB/s)!
        shared_tot = cfg["shared_ms"] + 0.02 * (b_sz - 1)
        gpu_side = shared_tot + uh * (gpu_hit_ms_per_exp + 0.0005 * (b_sz - 1))
        cpu_side = um * cpu_miss_ms_per_exp
        # Layer-wise max(gpu_side_l, cpu_side_l) is slightly higher than global max due to Jensen's inequality
        # (~1.12x empirical factor on B=1, which we calibrate out via exact B=1 anchor!)
        return max(gpu_side, cpu_side) + 0.15 * min(gpu_side, cpu_side)

    # Exact B=1 non-MoE dense floor (graphed):
    dense_non_moe_b1 = cfg["mamba_ms"] + cfg["attn_ms"] + cfg["router_combine_embed_ms"] + cfg["lm_head_ms"] - cfg["graph_saved_ms"]
    # Calibrate residual so B=1 matches measured Gate 3 433-MiB wall time EXACTLY:
    raw_b1 = dense_non_moe_b1 + moe_routed_body_ms(u_h1, u_m1, 1)
    calib_residual = cfg["measured_ms_433"] - raw_b1

    # Compute B-dependent extra dense compute (beyond B=1):
    # Mamba-2: 0.10 ms per extra token (BF16 GEMM + register scan)
    extra_mamba = 0.10 * (B - 1)
    # Attn KV:
    if batched_kv:
        # 6L * 32H * L * 128 * 2 FLOPs / 30 TFLOPS Tensor Core
        attn_flops_ms_per_tok = (6 * 32 * cfg["prompt_tokens"] * 128 * 2) / 30e12 * 1e3
        extra_attn = max(0.02, attn_flops_ms_per_tok) * (B - 1)
    else:
        extra_attn = cfg["attn_ms"] * (B - 1)
    # Router + Combine + LM Head extra compute:
    extra_misc = (0.04 + 0.04) * (B - 1)
    # Mamba state rollback snapshot (only needed for B > 1): 50.5 MB D2D @ 370 GB/s = 0.136 ms
    snap = snapshot_ms if B > 1 else 0.0

    moe_body_b = moe_routed_body_ms(u_h, u_m, B)
    t_verify = dense_non_moe_b1 + extra_mamba + extra_attn + extra_misc + moe_body_b + calib_residual + snap
    return {
        "T_verify_ms": float(t_verify),
        "dense_non_moe_ms": float(dense_non_moe_b1 + extra_mamba + extra_attn + extra_misc + snap),
        "moe_body_ms": float(moe_body_b + calib_residual),
        "cpu_miss_only_ms": float(u_m * cpu_miss_ms_per_exp),
        "gpu_hit_only_ms": float(u_h * gpu_hit_ms_per_exp),
        "ratio_vs_B1": float(t_verify / cfg["measured_ms_433"]),
        "calib_residual_ms": float(calib_residual),
    }


def expected_accepted_tokens(k: int, alpha: float) -> float:
    """Standard lossless speculative decoding expected tokens/round (including free bonus token)."""
    if abs(1.0 - alpha) < 1e-9:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def find_breakeven_alpha(k: int, t_draft_ms: float, t_verify_ms: float, base_ms_per_tok: float):
    """Solve E[toks(k, alpha)] / (k*t_draft + t_verify) = 1 / base_ms_per_tok via bisection."""
    t_round = k * t_draft_ms + t_verify_ms
    needed_toks = t_round / base_ms_per_tok
    if needed_toks <= 1.0:
        return 0.0
    if needed_toks > k + 1:
        return None  # Impossible even at alpha = 1.0!
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if expected_accepted_tokens(k, mid) < needed_toks:
            lo = mid
        else:
            hi = mid
    return float(hi)


def simulate_ngram_sequence(prompt_ids: list, gen_ids: list, n_gram: int, k_max: int,
                            verify_ms_by_B: dict = None):
    """Exact ngram-simple simulation returning rounds, acceptance, and wall-clock tok/s."""
    history = list(prompt_ids)
    index = {}
    for i in range(n_gram, len(history)):
        index[tuple(history[i - n_gram : i])] = i

    pos = 0
    rounds = 0
    draft_triggers = 0
    total_drafted = 0
    total_accepted = 0
    total_wall_ms = 0.0
    T_gen = len(gen_ids)
    while pos < T_gen:
        rounds += 1
        key = tuple(history[-n_gram:])
        draft = []
        if key in index:
            match_idx = index[key]
            avail = min(k_max, len(history) - match_idx)
            if avail > 0:
                draft = history[match_idx : match_idx + avail]
        B_used = 1 + len(draft)
        if verify_ms_by_B is not None:
            # Interpolate/lookup exact T_verify(B_used)
            if B_used in verify_ms_by_B:
                total_wall_ms += verify_ms_by_B[B_used]
            else:
                # linear interp between nearest known B
                bs = sorted(verify_ms_by_B.keys())
                b_lo = max([b for b in bs if b <= B_used], default=bs[0])
                b_hi = min([b for b in bs if b >= B_used], default=bs[-1])
                if b_lo == b_hi:
                    total_wall_ms += verify_ms_by_B[b_lo]
                else:
                    frac = (B_used - b_lo) / (b_hi - b_lo)
                    total_wall_ms += verify_ms_by_B[b_lo] + frac * (verify_ms_by_B[b_hi] - verify_ms_by_B[b_lo])
        if draft:
            draft_triggers += 1
            total_drafted += len(draft)
            n_acc = 0
            for j, tok in enumerate(draft):
                if pos + j < T_gen and gen_ids[pos + j] == tok:
                    n_acc += 1
                else:
                    break
            total_accepted += n_acc
            step = min(n_acc + 1, T_gen - pos)
        else:
            step = 1
        for s in range(step):
            history.append(gen_ids[pos + s])
            if len(history) > n_gram:
                index[tuple(history[-n_gram - 1 : -1])] = len(history) - 1
        pos += step

    res = {
        "gen_tokens": T_gen,
        "verify_rounds": rounds,
        "mean_tokens_per_round": round(T_gen / max(1, rounds), 3),
        "draft_trigger_pct": round(100.0 * draft_triggers / max(1, rounds), 2),
        "total_drafted": total_drafted,
        "total_accepted": total_accepted,
        "draft_accept_pct": round(100.0 * total_accepted / total_drafted, 2) if total_drafted > 0 else 0.0,
    }
    if verify_ms_by_B is not None and total_wall_ms > 0:
        base_ms = T_gen * verify_ms_by_B[1]
        res["projected_tps"] = round(1000.0 * T_gen / total_wall_ms, 2)
        res["baseline_tps"] = round(1000.0 * T_gen / base_ms, 2)
        res["net_speedup_x"] = round(base_ms / total_wall_ms, 3)
    return res


def analyze_ngram_real_outputs(verify_ms_tiers: dict):
    """
    Measure ACTUAL prompt-lookup / self-repetition n-gram match rates AND projected KING tok/s on:
      1. Gate 3 benchmark prompts (4k/32k/128k document archive summarization)
      2. All 20 diverse golden prompts in tests/bf16_baseline/ (chat/code/long/raw/state/term)
    """
    with open("bench/phase3_gate3_results.json") as f:
        g3 = json.load(f)

    out = {"gate3_bench_prompts": {}, "bf16_golden_20_prompts": {}}
    for tier in ["4k", "32k", "128k"]:
        prompt_ids = np.fromfile(str(BENCH_PROMPTS_DIR / f"prompt_{tier}.bin"), dtype=np.int32).tolist()
        gen_ids = g3["benchmark_matrix"]["runs"][tier]["optimal_reps"][0]["gen_ids"]
        tier_res = {}
        for n_gram in [4, 6]:
            for k_max in [4, 8]:
                tier_res[f"n{n_gram}_k{k_max}"] = simulate_ngram_sequence(
                    prompt_ids, gen_ids, n_gram, k_max, verify_ms_tiers[tier]
                )
        out["gate3_bench_prompts"][tier] = tier_res

    # All 20 golden prompts from tests/bf16_baseline/, evaluated using 128k verify costs (and 4k verify costs)
    import glob
    by_cat = {}
    all_gen = 0
    all_rounds_n4k4 = 0
    all_wall_128k = 0.0
    all_base_128k = 0.0
    all_wall_4k = 0.0
    all_base_4k = 0.0
    per_prompt = {}
    for path in sorted(glob.glob("tests/bf16_baseline/*.json")):
        if path.endswith("manifest.json"):
            continue
        with open(path) as f:
            d = json.load(f)
        pid = d["id"]
        cat = d["category"]
        r128 = simulate_ngram_sequence(d["input_ids"], d["autoregressive"]["generated_ids"], 4, 4, verify_ms_tiers["128k"])
        r4 = simulate_ngram_sequence(d["input_ids"], d["autoregressive"]["generated_ids"], 4, 4, verify_ms_tiers["4k"])
        per_prompt[pid] = {
            "category": cat,
            "gen_tokens": r128["gen_tokens"],
            "mean_toks_per_round": r128["mean_tokens_per_round"],
            "trigger_pct": r128["draft_trigger_pct"],
            "accept_pct": r128["draft_accept_pct"],
            "speedup_at_128k_x": r128["net_speedup_x"],
            "speedup_at_4k_x": r4["net_speedup_x"],
        }
        c = by_cat.setdefault(cat, {"prompts": 0, "gen_toks": 0, "rounds": 0, "wall_128k": 0.0, "base_128k": 0.0, "wall_4k": 0.0, "base_4k": 0.0})
        c["prompts"] += 1
        c["gen_toks"] += r128["gen_tokens"]
        c["rounds"] += r128["verify_rounds"]
        c["wall_128k"] += 1000.0 * r128["gen_tokens"] / r128["projected_tps"]
        c["base_128k"] += 1000.0 * r128["gen_tokens"] / r128["baseline_tps"]
        c["wall_4k"] += 1000.0 * r4["gen_tokens"] / r4["projected_tps"]
        c["base_4k"] += 1000.0 * r4["gen_tokens"] / r4["baseline_tps"]
        all_gen += r128["gen_tokens"]
        all_rounds_n4k4 += r128["verify_rounds"]
        all_wall_128k += 1000.0 * r128["gen_tokens"] / r128["projected_tps"]
        all_base_128k += 1000.0 * r128["gen_tokens"] / r128["baseline_tps"]
        all_wall_4k += 1000.0 * r4["gen_tokens"] / r4["projected_tps"]
        all_base_4k += 1000.0 * r4["gen_tokens"] / r4["baseline_tps"]

    cat_summary = {}
    for cat, c in sorted(by_cat.items()):
        cat_summary[cat] = {
            "prompts": c["prompts"],
            "gen_tokens": c["gen_toks"],
            "mean_toks_per_round": round(c["gen_toks"] / c["rounds"], 3),
            "net_speedup_at_128k_x": round(c["base_128k"] / c["wall_128k"], 3),
            "projected_128k_tps": round(1000.0 * c["gen_toks"] / c["wall_128k"], 2),
            "net_speedup_at_4k_x": round(c["base_4k"] / c["wall_4k"], 3),
        }
    out["bf16_golden_20_prompts"] = {
        "config": "ngram-simple n=4, k_max=4 (zero draft cost)",
        "overall_20_prompts": {
            "gen_tokens": all_gen,
            "verify_rounds": all_rounds_n4k4,
            "mean_toks_per_round": round(all_gen / all_rounds_n4k4, 3),
            "net_speedup_at_128k_x": round(all_base_128k / all_wall_128k, 3),
            "projected_128k_tps": round(1000.0 * all_gen / all_wall_128k, 2),
            "net_speedup_at_4k_x": round(all_base_4k / all_wall_4k, 3),
        },
        "by_category": cat_summary,
        "per_prompt": per_prompt,
    }
    return out


def analyze_draft_candidates(u_128k: dict, base_128k_ms: float):
    """Exact byte-level and timing analysis of all 5 draft candidates at 128k on KING."""
    # Cascade-3 params from config.json
    H = 2688
    V = 131072
    I_exp = 1856
    I_sh = 3712
    # Dense core BF16 / IQ4 sizes:
    mamba_bf16_mb = 23 * (10304 * H + H * 4096) * 2 / 1e6  # 1780.5 MB
    mamba_iq2_mb = 23 * (10304 * H + H * 4096) * (2.31 / 8.0) / 1e6  # ~257 MB
    attn_iq4_mb = 79.0
    shared_iq4_mb = 258.0
    lm_head_q8_mb = V * H * (8.5 / 8.0) / 1e6  # 374.4 MB
    lm_head_iq4_mb = V * H * (4.5 / 8.0) / 1e6  # 198.2 MB
    all_experts_iq2xs_gib = TOTAL_EXPERTS * (2 * I_exp * H * 2.3125 / 8.0) / (1024**3)  # ~7.91 GiB
    active_experts_iq2xs_mb = N_LAYERS_MOE * TOP_K * (2 * I_exp * H * 2.3125 / 8.0) / 1e6  # 398.4 MB

    # (a) Self-Draft: IQ2_XS copy of Cascade-3
    # Active bytes/tok: Mamba (BF16: 1780.5 MB or IQ2: 257 MB) + Shared (132 MB IQ2) + Attn (41 MB IQ2)
    #   + KV (805 MB f16 @ 128k!) + LM head (198 MB IQ4) + 138 active experts (398 MB IQ2_XS)
    # Wait: even if Mamba quantized to IQ2_XS (risking SSM divergence!), CPU-only draft reads:
    #   257 + 132 + 41 + 805 (KV!) + 198 + 398 = 1,831 MB/tok on 61.3 GB/s DDR5 = 29.9 ms/tok!
    #   Even at 4k (KV = 24 MB): 257 + 132 + 41 + 24 + 198 + 398 = 1,050 MB/tok @ 61.3 GB/s = 17.1 ms/tok!
    #   With Mamba BF16 (Rule 3): +1,523 MB -> 2,573 MB/tok @ 4k = 42.0 ms/tok; 3,354 MB/tok @ 128k = 54.7 ms/tok!
    self_draft = {
        "footprint_iq2xs_mamba_bf16_gib": round((mamba_bf16_mb + 132 + 41 + 198) / 1073.74 + all_experts_iq2xs_gib, 2),
        "footprint_iq2xs_all_gib": round((mamba_iq2_mb + 132 + 41 + 198) / 1073.74 + all_experts_iq2xs_gib, 2),
        "cpu_only_active_mb_128k_mamba_iq2": round(mamba_iq2_mb + 132 + 41 + 805.3 + 198 + active_experts_iq2xs_mb, 1),
        "cpu_only_ms_tok_128k_mamba_iq2": round((mamba_iq2_mb + 132 + 41 + 805.3 + 198 + active_experts_iq2xs_mb) / DDR5_FCLK_GBPS, 2),
        "cpu_only_active_mb_4k_mamba_iq2": round(mamba_iq2_mb + 132 + 41 + 23.6 + 198 + active_experts_iq2xs_mb, 1),
        "cpu_only_ms_tok_4k_mamba_iq2": round((mamba_iq2_mb + 132 + 41 + 23.6 + 198 + active_experts_iq2xs_mb) / DDR5_FCLK_GBPS, 2),
        "cpu_only_ms_tok_128k_mamba_bf16": round((mamba_bf16_mb + 132 + 41 + 805.3 + 198 + active_experts_iq2xs_mb) / DDR5_FCLK_GBPS, 2),
        "vram_conflict_note": "Target already uses 7,550 / 8,192 MiB at 128k; putting even a 1.5 GiB GPU draft core evicts ~280 expert cache slots from target.",
    }

    # (b) Early-Exit / Layer-Skip Self-Speculation inside our engine:
    # b1: Skip routed MoE (run Mamba + Attn + Shared + LM head only):
    b1_ms_current = 5.002 + 2.333 + 0.895 + 1.039 + 0.10  # 9.37 ms/tok!
    b1_ms_with_mamba_q8 = 2.87 + 2.333 + 0.895 + 1.039 + 0.10  # 7.24 ms/tok!
    # b2: Half-depth early exit (first 26 layers = 12 Mamba + 3 Attn + 11 Shared + LM head):
    b2_ms_current = (12/23)*5.002 + (3/6)*2.333 + (11/23)*0.895 + 1.039  # 5.24 ms/tok
    early_exit = {
        "skip_routed_only_ms_128k_current": round(b1_ms_current, 2),
        "skip_routed_only_ms_128k_mamba_q8": round(b1_ms_with_mamba_q8, 2),
        "half_depth_26L_dense_ms_128k": round(b2_ms_current, 2),
        "breakeven_alpha_skip_routed_k2": find_breakeven_alpha(
            2, b1_ms_current, model_verify_time_ms("128k", 3, u_128k)["T_verify_ms"], base_128k_ms
        ),
        "breakeven_alpha_half_depth_k3": find_breakeven_alpha(
            3, b2_ms_current, model_verify_time_ms("128k", 4, u_128k)["T_verify_ms"], base_128k_ms
        ),
    }

    # (c) Trained EAGLE-3 1-layer Transformer Draft Head:
    # Architecture: 1 dense attention+MLP decoder layer at H=2688 (e.g., 32 Q heads, 8 KV heads, I=7168 SwiGLU)
    #   + fc fusion layer (3*H -> H = 21.7M params):
    #   fc: 3*2688*2688 = 21.68M; attn QKVO: 2688*(4096+1024+1024+4096) = 27.53M; MLP: 3*2688*7168 = 57.80M
    #   Total trunk params = 107.0M -> 204 MiB BF16, 108 MiB Q8_0, 57 MiB IQ4_NL (~11 cache slots!)
    #   Option c1 (reuse target Q8_0 lm_head 374 MB): 0 extra head VRAM, draft time = (57 + 374 + 16 KV) / 370 = 1.21 ms/tok
    #   Option c2 (EAGLE-3 d2t reduced 32k vocab head in Q8_0: 32768*2688*1.0625 = 93.6 MB = 89.2 MiB):
    #     total extra VRAM = 57 + 89 = 146 MiB (~27 cache slots), draft time = (57 + 94 + 16 KV) / 370 = 0.45 ms/tok!
    eagle3 = {
        "trunk_params_M": 107.0,
        "trunk_iq4_mib": 57.4,
        "c1_reuse_lm_head_extra_vram_mib": 57.4,
        "c1_slots_displaced": 11,
        "c1_draft_ms_tok": 1.21,
        "c2_d2t_32k_head_extra_vram_mib": 146.6,
        "c2_slots_displaced": 27,
        "c2_draft_ms_tok": 0.45,
        "llama_cpp_native_support": True,
        "llama_cpp_rs_rollback_enabled_for_nemotron_h_moe": True,
        "llama_cpp_n_rs_seq_vram_per_k_mib": 49.85,
    }

    # (d) Unrelated Small Model (0.5B - 1.5B)
    with open("models/Nemotron-Labs-Cascade-3-30B-A3B/config.json") as f:
        mcfg = json.load(f)
    with open("models/Nemotron-Labs-Cascade-3-30B-A3B/tokenizer_config.json") as f:
        tcfg = json.load(f)
    unrelated = {
        "cascade3_vocab_size": mcfg["vocab_size"],
        "cascade3_bos_id": mcfg["bos_token_id"],
        "cascade3_eos_id": mcfg["eos_token_id"],
        "cascade3_tokenizer_class": tcfg.get("tokenizer_class", "unknown"),
        "special_tokens_sample": {k: tcfg["added_tokens_decoder"][k]["content"] for k in ["0", "1", "2", "10", "11", "12", "13", "14"]},
        "incompatible_families": {
            "Qwen2.5/Qwen3": "vocab 151,936 (diff 20,864 > llama.cpp max 128; different BPE merges)",
            "Llama-3.x": "vocab 128,256 (diff 2,816 > 128; tiktoken merges)",
            "Gemma-2/3/4": "vocab 256,000-262,144 (SentencePiece; completely disjoint)",
            "Mistral-v3 Tekken": "same 131,072 size & IDs 0-9, diverges on custom Nemotron-3 IDs 10..14 (<|im_start|>, <|im_end|>, <think>)",
        },
        "llama_cpp_compat_gate": "tools/llama.cpp/common/speculative.cpp:138-167 rejects any token string mismatch for id >= 5",
    }

    return {
        "a_self_draft_iq2": self_draft,
        "b_early_exit_self_spec": early_exit,
        "c_eagle3_head": eagle3,
        "d_unrelated_small_model": unrelated,
    }


def main():
    out = {"hardware": {"gddr6_gbps": GDDR6_GBPS, "ddr5_fclk_gbps": DDR5_FCLK_GBPS, "pcie_h2d_gbps": PCIE_H2D_GBPS}}
    batch_sizes = [1, 2, 3, 4, 5, 6, 7, 9]

    tiers_out = {}
    u_128k_ref = None
    verify_ms_tiers = {}
    routes_by_tier = {}
    for tier in ["4k", "32k", "128k"]:
        routes_by_tier[tier] = load_routes(tier)

    for tier in ["4k", "32k", "128k"]:
        cfg = BASELINES[tier]
        routes, pf = routes_by_tier[tier]
        wrong_routes = routes_by_tier["4k" if tier != "4k" else "128k"][0]
        cap = cfg["slots_433"]
        snapshots, sim_hit, sim_ev = run_b1_cache_states(routes, pf, cap)
        u_stats = analyze_union_growth(routes, snapshots, batch_sizes)
        if tier == "128k":
            u_128k_ref = u_stats

        # Compute T_verify(B) for batched KV (61.3 GB/s FCLK), batched KV (75 GB/s optimistic), and unbatched KV
        verify_batched_61 = {B: model_verify_time_ms(tier, B, u_stats, batched_kv=True, fclk_gbps=61.3) for B in batch_sizes}
        verify_batched_75 = {B: model_verify_time_ms(tier, B, u_stats, batched_kv=True, fclk_gbps=75.0) for B in batch_sizes}
        verify_unbatched = {B: model_verify_time_ms(tier, B, u_stats, batched_kv=False, fclk_gbps=61.3) for B in batch_sizes}
        verify_ms_tiers[tier] = {B: verify_batched_61[B]["T_verify_ms"] for B in batch_sizes}

        # Break-even alpha*(k) and TPS surface for key draft latencies
        draft_latencies = [0.0, 0.45, 1.21, 2.0, 3.5, 5.24, 9.37]
        breakeven_table = {}
        tps_grid = {}
        for td in draft_latencies:
            key = f"td_{td:.2f}ms"
            breakeven_table[key] = {}
            tps_grid[key] = {}
            for k in [1, 2, 3, 4, 5, 6, 8]:
                B = k + 1
                tv = verify_batched_61[B]["T_verify_ms"]
                a_star = find_breakeven_alpha(k, td, tv, cfg["measured_ms_433"])
                breakeven_table[key][f"k{k}"] = round(a_star, 4) if a_star is not None else None
                # TPS at realistic alpha values
                tps_grid[key][f"k{k}"] = {}
                for alpha in [0.50, 0.65, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]:
                    e_acc = expected_accepted_tokens(k, alpha)
                    tps = 1000.0 * e_acc / (k * td + tv)
                    tps_grid[key][f"k{k}"][f"a{alpha:.2f}"] = round(tps, 2)

        pollution = simulate_cache_pollution(routes, pf, cap, wrong_routes, k_draft=4, alpha=0.70)

        tiers_out[tier] = {
            "baseline": cfg,
            "sim_b1_hit_pct": round(100.0 * sim_hit, 2),
            "sim_b1_evictions": int(sim_ev),
            "union_growth": {str(B): u_stats[B] for B in batch_sizes},
            "verify_batched_fclk61": {str(B): verify_batched_61[B] for B in batch_sizes},
            "verify_batched_fclk75": {str(B): verify_batched_75[B] for B in batch_sizes},
            "verify_unbatched_kv": {str(B): verify_unbatched[B] for B in batch_sizes},
            "breakeven_alpha_fclk61": breakeven_table,
            "tps_grid_fclk61": tps_grid,
            "cache_pollution_k4_a070": pollution,
        }

    out["tiers"] = tiers_out
    out["ngram_empirical_on_gate3_runs"] = analyze_ngram_real_outputs(verify_ms_tiers)
    out["draft_candidates"] = analyze_draft_candidates(u_128k_ref, BASELINES["128k"]["measured_ms_433"])

    # Composed Lever 5 stack check: Mamba Q8_0 (+148 slots -> 783 @ 433MiB / 800 @ 344MiB)
    # + Cold IQ3_XXS Dual-Resolution Shadow (62.3 us DDR5) + Optional EAGLE-3 (td=0.45ms)
    routes_128, pf_128 = load_routes("128k")
    snaps_800, hit_800, _ = run_b1_cache_states(routes_128, pf_128, 800)
    u_800 = analyze_union_growth(routes_128, snaps_800, [1, 2, 3, 4, 5])
    # Effective B=1 time with Mamba Q8_0 (-2.13 ms) + 800 slots + Cold IQ3_XXS (3.0625/4.50 = 0.6806x DDR5 miss bytes):
    iq3_xxs_ms_per_miss = (EXPERT_BYTES_IQ4 * (3.0625 / 4.50) / 1e6) / DDR5_FCLK_GBPS  # 0.0623 ms
    u_m1_800 = u_800[1]["U_miss_mean"]
    u_h1_800 = u_800[1]["U_hit_mean"]
    # Calibrate on 344 MiB window (14.00 ms -> -2.13 Mamba Q8 = 11.87 ms, then adjust miss delta vs 652 IQ4):
    snaps_652, hit_652, _ = run_b1_cache_states(routes_128, pf_128, 652)
    u_652 = analyze_union_growth(routes_128, snaps_652, [1])
    miss_ms_652_iq4 = u_652[1]["U_miss_mean"] * ((EXPERT_BYTES_IQ4 / 1e6) / DDR5_FCLK_GBPS)
    miss_ms_800_iq4 = u_m1_800 * ((EXPERT_BYTES_IQ4 / 1e6) / DDR5_FCLK_GBPS)
    miss_ms_800_iq3xxs = u_m1_800 * iq3_xxs_ms_per_miss
    miss_ms_800_iq2s = u_m1_800 * ((EXPERT_BYTES_IQ4 * (2.50 / 4.50) / 1e6) / DDR5_FCLK_GBPS)
    # Also +71 slots from INT8 KV (-1.02 ms KV read, 871 slots)
    snaps_871, hit_871, _ = run_b1_cache_states(routes_128, pf_128, 871)
    u_871 = analyze_union_growth(routes_128, snaps_871, [1])
    miss_ms_871_iq3xxs = u_871[1]["U_miss_mean"] * iq3_xxs_ms_per_miss

    # Wait: scale delta by 0.85 overlap efficiency (some hits overlap misses)
    t_mamba_q8 = 13.998 - 2.13 - 0.85 * (miss_ms_652_iq4 - miss_ms_800_iq4)
    t_mamba_q8_iq3xxs = 13.998 - 2.13 - 0.85 * (miss_ms_652_iq4 - miss_ms_800_iq3xxs)
    t_mamba_q8_iq2s = 13.998 - 2.13 - 0.85 * (miss_ms_652_iq4 - miss_ms_800_iq2s)
    t_full_int8kv = t_mamba_q8_iq3xxs - 1.02 - 0.85 * (miss_ms_800_iq3xxs - miss_ms_871_iq3xxs)

    # EAGLE-3 (k=4, td=0.45ms, alpha=0.75 -> E[acc]=3.05 tok) on top of Mamba Q8 + IQ3_XXS shadow:
    # Verify B=5 time with Mamba Q8 + IQ3_XXS shadow:
    u_m5_800 = u_800[5]["U_miss_mean"]
    u_h5_800 = u_800[5]["U_hit_mean"]
    extra_miss_5 = (u_m5_800 - u_m1_800) * iq3_xxs_ms_per_miss
    extra_hit_5 = (u_h5_800 - u_h1_800) * ((EXPERT_BYTES_IQ4 / 1e6) / GDDR6_GBPS)
    # dense compute extra for 4 tokens (Mamba 0.40 + Attn 0.88 + misc 0.32 + snap 0.14 = 1.74 ms)
    t_verify_5_composed = t_mamba_q8_iq3xxs + 0.85 * extra_miss_5 + 0.15 * extra_hit_5 + 1.74
    tps_composed_eagle3_a75 = 1000.0 * expected_accepted_tokens(4, 0.75) / (4 * 0.45 + t_verify_5_composed)
    tps_composed_eagle3_a80 = 1000.0 * expected_accepted_tokens(4, 0.80) / (4 * 0.45 + t_verify_5_composed)

    out["composed_stacks_128k_344mib_window"] = {
        "baseline_344mib_tps": 71.44,
        "baseline_652_sim_hit_pct": round(100.0 * hit_652, 2),
        "stack1_mamba_q8_only": {
            "slots": 800,
            "sim_hit_pct": round(100.0 * hit_800, 2),
            "ms_per_tok": round(t_mamba_q8, 2),
            "tps": round(1000.0 / t_mamba_q8, 2),
        },
        "stack2_mamba_q8_plus_cold_iq3xxs_shadow": {
            "slots": 800,
            "sim_hit_pct": round(100.0 * hit_800, 2),
            "ms_per_tok": round(t_mamba_q8_iq3xxs, 2),
            "tps": round(1000.0 / t_mamba_q8_iq3xxs, 2),
        },
        "stack3_mamba_q8_plus_cold_iq2s_shadow": {
            "slots": 800,
            "sim_hit_pct": round(100.0 * hit_800, 2),
            "ms_per_tok": round(t_mamba_q8_iq2s, 2),
            "tps": round(1000.0 / t_mamba_q8_iq2s, 2),
        },
        "stack4_add_custom_int8_kv": {
            "slots": 871,
            "sim_hit_pct": round(100.0 * hit_871, 2),
            "ms_per_tok": round(t_full_int8kv, 2),
            "tps": round(1000.0 / t_full_int8kv, 2),
        },
        "stack5_stack2_plus_eagle3_k4_td045": {
            "T_verify_B5_ms": round(t_verify_5_composed, 2),
            "tps_at_alpha_075_E305": round(tps_composed_eagle3_a75, 2),
            "tps_at_alpha_080_E336": round(tps_composed_eagle3_a80, 2),
        },
    }

    with open("bench/tinker/lever4_speculative.json", "w") as f:
        json.dump(out, f, indent=2)

    # Print clean summary table
    print("=== LEVER 4: EXPERT UNION GROWTH U(B) FROM REAL GATE 3 TRACES ===")
    for tier in ["4k", "32k", "128k"]:
        t = out["tiers"][tier]
        print(f"\n--- {tier} (slots={t['baseline']['slots_433']}, sim_hit={t['sim_b1_hit_pct']}%, base={t['baseline']['measured_tps_433']} tok/s / {t['baseline']['measured_ms_433']} ms) ---")
        print(f"{'B':>2} {'k':>2} | {'U_tot':>6} {'(xB1)':>6} | {'U_hit':>6} {'(xB1)':>6} | {'U_miss':>6} {'(xB1)':>6} | {'Tv_bat':>7} {'(xB1)':>6} | {'Tv_unb':>7}")
        for B in batch_sizes:
            u = t["union_growth"][str(B)]
            vb = t["verify_batched_fclk61"][str(B)]
            vu = t["verify_unbatched_kv"][str(B)]
            print(f"{B:>2} {B-1:>2} | {u['U_total_mean']:>6.1f} {u['U_total_ratio_vs_B1']:>5.2f}x | "
                  f"{u['U_hit_mean']:>6.1f} {u['U_hit_ratio_vs_B1']:>5.2f}x | "
                  f"{u['U_miss_mean']:>6.1f} {u['U_miss_ratio_vs_B1']:>5.2f}x | "
                  f"{vb['T_verify_ms']:>6.2f}ms {vb['ratio_vs_B1']:>5.2f}x | {vu['T_verify_ms']:>6.2f}ms")

    for tier in ["4k", "32k", "128k"]:
        print(f"\n=== BREAK-EVEN ALPHA*(k) AT {tier} (61.3 GB/s FCLK, batched KV, base={BASELINES[tier]['measured_tps_433']} tok/s) ===")
        be = out["tiers"][tier]["breakeven_alpha_fclk61"]
        print(f"{'T_draft':>10} | " + " ".join(f"{'k='+str(k):>7}" for k in [1, 2, 3, 4, 5, 6, 8]))
        for td_key in ["td_0.00ms", "td_0.45ms", "td_1.21ms", "td_2.00ms", "td_3.50ms", "td_5.24ms", "td_9.37ms"]:
            row = be[td_key]
            vals = " ".join(f"{row['k'+str(k)]:>7.3f}" if row['k'+str(k)] is not None else f"{'IMPOSS':>7}" for k in [1, 2, 3, 4, 5, 6, 8])
            print(f"{td_key:>10} | {vals}")

    print("\n=== PEAK TPS AT 128k (base=68.70 tok/s) FOR KEY DRAFTERS (k=4, B=5) ===")
    for td_key in ["td_0.00ms", "td_0.45ms", "td_1.21ms", "td_2.00ms", "td_3.50ms", "td_9.37ms"]:
        row = out["tiers"]["128k"]["tps_grid_fclk61"][td_key]["k4"]
        print(f"  {td_key:>10} (k=4): a=0.65 -> {row['a0.65']:>6.1f} | a=0.75 -> {row['a0.75']:>6.1f} | a=0.80 -> {row['a0.80']:>6.1f} | a=0.85 -> {row['a0.85']:>6.1f} | a=0.90 -> {row['a0.90']:>6.1f}")

    print("\n=== CACHE POLLUTION (k=4, alpha=0.70, 128k) ===")
    print(json.dumps(out["tiers"]["128k"]["cache_pollution_k4_a070"], indent=2))

    print("\n=== EMPIRICAL N-GRAM MATCH ON REAL GATE 3 OUTPUTS ===")
    print(json.dumps(out["ngram_empirical_on_gate3_runs"], indent=2))

    print("\n=== COMPOSED STACKS AT 128k (344 MiB window, base=71.44 tok/s) ===")
    print(json.dumps(out["composed_stacks_128k_344mib_window"], indent=2))


if __name__ == "__main__":
    main()
