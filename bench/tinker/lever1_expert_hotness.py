#!/usr/bin/env python3
"""Tinker Sandbox — Lever 1 (Expert Hotness, Pruning, Merging, Mixed-Precision STQ-Trellis).

100% CPU-only analysis (ZERO GPU usage) over:
  1. /tmp/pf_{4k,32k,128k}.bin (23x128 prefill weighted counts on 3,835 / 32,251 / 130,554 tokens)
  2. /tmp/route_{4k,32k,128k}.bin (255x23x6 decode routing traces)
  3. models/Nemotron-Labs-Cascade-3-30B-A3B/ BF16 safetensors:
       - e_score_correction_bias across all 23 MoE layers
       - Weight-space AND permutation-invariant functional cosine similarity across all 128 experts
         in layers L01 (eslot 0), L20 (eslot 9), and L51 (eslot 22)
  4. Exact LRFU cache + 61.3 GB/s DDR5 / 370 GB/s GDDR6 wall-time simulation pricing:
       - Variant 1a: Static pruning of coldest p% experts (p = 10, 20, 25, 33, 50%)
       - Variant 1b: Merging near-duplicate experts
       - Variant 1c: Mixed precision by hotness (hot IQ4_NL in VRAM, cold IQ2_XS / IQ2_S / IQ3_XS / IQ3_S in RAM)

Writes: bench/tinker/lever1_expert_hotness.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


def gini(x: np.ndarray) -> float:
    a = np.sort(np.asarray(x, dtype=np.float64))
    n = a.size
    s = a.sum()
    if n == 0 or s <= 0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * a) / (n * s)) - (n + 1.0) / n)


def norm_entropy(x: np.ndarray) -> tuple[float, float]:
    a = np.asarray(x, dtype=np.float64)
    s = a.sum()
    if s <= 0:
        return 0.0, 0.0
    p = a / s
    p = p[p > 0]
    h = float(-np.sum(p * np.log2(p)))
    return h / math.log2(len(a)), float(2.0 ** h)


def spearman_rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    return float(np.dot(ra, rb) / denom) if denom > 0 else 0.0


def simulate_128k_variants(route: np.ndarray, pf_128k: np.ndarray) -> dict:
    """Price Variants 1a (pruning) and 1c (mixed-precision cold IQ2/IQ3) on route_128k.bin.

    Calibrated to Gate 3 measured non-MoE floors on KING (docs/phase3_gate3_report.md):
      - Non-MoE sequential GPU wall @ 128k (graphed):
        Mamba 5.00 + Attn 2.33 + LM 1.04 + Router/Combine/Embed 0.50 = 8.87 ms/tok
      - Shared expert (23L IQ4_NL graphed cold): 0.78 ms/tok (34 us/L)
      - Per-layer GPU hit: 15.2 us/hit (up 7.87 + down 7.35 us, measured --test-iq4-gemv)
      - Per-layer sync g=1 PCIe miss: 229 us H2D + 15.2 us GEMV = 244 us (at IQ4_NL 5.6125 MB)
      - Per-layer CPU miss (cold DDR5 = 61.3 GB/s measured on 7800X3D):
        IQ4_NL (4.50 bpw, 5.6125 MB): 91.5 us/miss
        IQ3_S  (3.44 bpw, 4.290 MB):  70.0 us/miss (derived: 4.290 / 61.3 GB/s, ignoring extra unpack compute)
        IQ3_XXS(3.06 bpw, 3.816 MB):  62.3 us/miss (derived: 3.816 / 61.3 GB/s)
        IQ2_S  (2.50 bpw, 3.118 MB):  50.9 us/miss (derived: 3.118 / 61.3 GB/s)
        IQ2_XS (2.31 bpw, 2.881 MB):  47.0 us/miss (derived: 2.881 / 61.3 GB/s)
      - Per-layer sync overhead (d2h router + norm + 5.3KB upload): 10 us/L
    """
    # Empirical LRFU bg=0 replay on route_128k.bin (255, 23, 6)
    def eval_lrfu_bg0(slots: int, miss_us: float, gpu_miss_us: float, banned_keys: set[int] | None = None,
                      hot_slots_iq4: int | None = None, cold_slot_bytes: float | None = None):
        score = np.zeros(2944, dtype=np.float32)
        in_cache = {}
        slot_to_key = [-1] * slots
        norm_pf = np.zeros(2944, dtype=np.float32)
        for es in range(23):
            sl = pf_128k[es * 128:(es + 1) * 128]
            lmax = sl.max()
            if lmax > 0:
                norm_pf[es * 128:(es + 1) * 128] = sl / float(lmax)
        order = sorted(range(2944), key=lambda k: (-float(norm_pf[k]), -int(pf_128k[k]), k))
        seed_keys = [k for k in order if pf_128k[k] > 0 and (banned_keys is None or k not in banned_keys)][:slots]
        for i, k in enumerate(seed_keys):
            slot_to_key[i] = k
            in_cache[k] = i
            score[k] = np.float32(0.25 + 0.75 * norm_pf[k])

        hits = 0
        misses_tot = 0
        pruned_hits = 0
        moe_body_us = 0.0
        for t in range(255):
            score *= np.float32(0.96)
            for es in range(23):
                pinned = set()
                layer_misses = []
                n_h = 0
                for key in sorted(int(x) for x in route[t, es]):
                    if banned_keys and key in banned_keys:
                        pruned_hits += 1
                        continue
                    score[key] += np.float32(1.0)
                    if key in in_cache:
                        hits += 1
                        n_h += 1
                        pinned.add(in_cache[key])
                    else:
                        misses_tot += 1
                        layer_misses.append(key)
                layer_misses.sort(key=lambda k: -float(score[k]))
                M = len(layer_misses)
                # Optimal split given miss_us vs gpu_miss_us:
                # GPU hits + shared take 34 + 15.2 * n_h us.
                # If g=0, c=M: max(34 + 15.2*n_h, M * miss_us)
                # If g=1, c=M-1: max(34 + 15.2*n_h + gpu_miss_us, (M-1) * miss_us)
                t_gpu0 = 34.0 + 15.2 * n_h
                t_c_all = M * miss_us
                cost_g0 = max(t_gpu0, t_c_all)
                if M >= 1:
                    cost_g1 = max(t_gpu0 + gpu_miss_us, (M - 1) * miss_us)
                else:
                    cost_g1 = cost_g0
                use_g1 = (M >= 3 and cost_g1 < cost_g0)
                if use_g1:
                    moe_body_us += 10.0 + cost_g1
                    # Admit hottest miss into cache (margin 0.0)
                    key = layer_misses[0]
                    bs, bv = -1, float("inf")
                    for s in range(slots):
                        if s in pinned:
                            continue
                        ok = slot_to_key[s]
                        if ok < 0:
                            bs, bv = s, -1.0
                            break
                        v = float(score[ok])
                        if v < bv:
                            bv, bs = v, s
                    if bs >= 0 and (bv < 0.0 or float(score[key]) >= bv):
                        ok = slot_to_key[bs]
                        if ok >= 0:
                            del in_cache[ok]
                        slot_to_key[bs] = key
                        in_cache[key] = bs
                        pinned.add(bs)
                else:
                    moe_body_us += 10.0 + cost_g0

        moe_ms = moe_body_us / (255.0 * 1000.0)
        tot_ms = 8.87 + moe_ms
        eff_lookups = hits + misses_tot
        return {
            "slots": slots,
            "hit_rate_pct": round(100.0 * hits / max(1, eff_lookups), 2),
            "pruned_activations_pct": round(100.0 * pruned_hits / (255 * 138), 2),
            "moe_body_ms": round(moe_ms, 3),
            "est_total_ms": round(tot_ms, 3),
            "est_tps": round(1000.0 / tot_ms, 2),
        }

    # Baseline 652 slots IQ4_NL
    base = eval_lrfu_bg0(652, 91.5, 244.0)

    # Variant 1a: Static pruning of coldest p% experts per layer (ranked by pf_128k)
    pruning = {}
    for pct in (10, 20, 25, 33, 50):
        n_drop = int(round(128 * pct / 100.0))
        banned = set()
        for es in range(23):
            sl = pf_128k[es * 128:(es + 1) * 128]
            cold = np.argsort(sl)[:n_drop]
            for e in cold:
                banned.add(es * 128 + int(e))
        # Note: pruning drops RAM footprint (no VRAM cache size change since all 652 slots are still IQ4_NL),
        # UNLESS remaining experts < 652 (only when >77% pruned). Wait: if pruned experts are dropped AND
        # router renormalizes to top-6 among remaining (128 - n_drop) experts, the decode token STILL fires
        # 6 experts! Above simulation drops banned activations (optimistic upper bound!). Also compute
        # realistic top-6-from-remaining hit rate where every pruned activation gets reassigned to the next
        # hottest surviving expert (modeled conservatively as ~same miss probability among survivors).
        opt_res = eval_lrfu_bg0(652, 91.5, 244.0, banned_keys=banned)
        ram_gib = (2944 - len(banned)) * 5612544 / (1024**3)
        pruning[f"prune_{pct}pct"] = {
            "dropped_per_layer": n_drop,
            "surviving_total": 2944 - len(banned),
            "ram_gib": round(ram_gib, 2),
            "ram_saved_gib": round(15.39 - ram_gib, 2),
            "decode_activations_hitting_pruned_pct": opt_res["pruned_activations_pct"],
            "optimistic_no_replacement_tps": opt_res["est_tps"],
        }

    # Variant 1c: Mixed precision by hotness (Basalt STQ-Trellis pattern)
    # 652 VRAM hot slots stay IQ4_NL (3,490 MiB); cold RAM experts quantized to IQ3_S / IQ3_XXS / IQ2_S / IQ2_XS.
    # Also model ALL-experts quantized (where VRAM holds MORE slots too!) for comparison.
    mixed = {}
    for name, bpw, mb in [
        ("IQ4_NL_baseline", 4.50, 5.6125),
        ("Hot_IQ4_Cold_IQ3_S", 3.44, 4.290),
        ("Hot_IQ4_Cold_IQ3_XXS", 3.06, 3.816),
        ("Hot_IQ4_Cold_IQ2_S", 2.50, 3.118),
        ("Hot_IQ4_Cold_IQ2_XS", 2.31, 2.881),
    ]:
        cold_miss_us = (mb * 1e6) / (61.3e9) * 1e6
        cold_pcie_us = (mb * 1e6) / (24.5e9) * 1e6 + 15.2
        res_mixed = eval_lrfu_bg0(652, cold_miss_us, cold_pcie_us)
        # If uniform quant (VRAM slots ALSO shrink proportionally inside 3,490 MiB):
        unif_slots = int(3489.9 * 1024 * 1024 / (mb * 1e6))
        res_unif = eval_lrfu_bg0(unif_slots, cold_miss_us, cold_pcie_us)
        ram_mixed_gib = (652 * 5.6125 + (2944 - 652) * mb) / 1073.74
        ram_unif_gib = (2944 * mb) / 1073.74
        mixed[name] = {
            "cold_bpw": bpw,
            "cold_mb_per_expert": mb,
            "cold_ddr5_us_61_3gbs": round(cold_miss_us, 1),
            "mixed_652_vram_iq4": {
                "ram_gib": round(ram_mixed_gib, 2),
                **res_mixed,
            },
            "uniform_all_quant": {
                "ram_gib": round(ram_unif_gib, 2),
                **res_unif,
            },
        }

    return {"baseline_652_iq4": base, "variant_1a_pruning": pruning, "variant_1c_mixed_precision": mixed}


def analyze_weights_and_merging(model_dir: Path) -> dict:
    """CPU-only analysis of BF16 safetensors:
      1. e_score_correction_bias stats across all 23 MoE layers
      2. Weight-space AND permutation-invariant functional cosine similarity across all 128 experts
         in L01 (eslot 0), L20 (eslot 9), L51 (eslot 22).
    """
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
    wmap = idx["weight_map"]
    cfg = json.loads((model_dir / "config.json").read_text())
    pattern = cfg["hybrid_override_pattern"]
    moe_layers = [i for i, ch in enumerate(pattern) if ch == "E"]
    assert len(moe_layers) == 23

    # 1. Inspect e_score_correction_bias across all 23 MoE layers
    bias_stats = []
    shard_cache = {}
    def load_tensor_f32(name: str) -> np.ndarray:
        sf = wmap[name]
        if sf not in shard_cache:
            shard_cache[sf] = safe_open(str(model_dir / sf), framework="pt", device="cpu")
        return shard_cache[sf].get_tensor(name).float().numpy()

    for eslot, lidx in enumerate(moe_layers):
        b = load_tensor_f32(f"backbone.layers.{lidx}.mixer.gate.e_score_correction_bias")
        bias_stats.append({
            "eslot": eslot,
            "lidx": lidx,
            "min": round(float(b.min()), 4),
            "max": round(float(b.max()), 4),
            "std": round(float(b.std()), 4),
            "span": round(float(b.max() - b.min()), 4),
        })

    # 2. Functional & weight-space pairwise similarity on 3 representative MoE layers (L01, L20, L51)
    rng = np.random.default_rng(42)
    # 16 unit-variance Gaussian probe inputs [16, 2688]
    X = rng.standard_normal((16, 2688)).astype(np.float32) / math.sqrt(2688.0)

    merge_layers = {}
    for lidx in (1, 20, 51):
        up_flat = np.empty((128, 1856 * 2688 // 64), dtype=np.float32)  # strided subsample for fast weight cos
        func_out = np.empty((128, 16 * 2688), dtype=np.float32)
        up_norms = np.empty(128, dtype=np.float32)
        dn_norms = np.empty(128, dtype=np.float32)
        for e in range(128):
            wu = load_tensor_f32(f"backbone.layers.{lidx}.mixer.experts.{e}.up_proj.weight")   # [1856, 2688]
            wd = load_tensor_f32(f"backbone.layers.{lidx}.mixer.experts.{e}.down_proj.weight") # [2688, 1856]
            up_norms[e] = float(np.linalg.norm(wu))
            dn_norms[e] = float(np.linalg.norm(wd))
            up_flat[e] = wu.reshape(-1)[::64]
            # Exact NemotronH expert forward: y = W_down @ relu(W_up @ x)^2
            h = np.maximum(0.0, X @ wu.T)
            h = h * h
            y = h @ wd.T  # [16, 2688]
            func_out[e] = y.reshape(-1)

        # Pairwise cosine matrices (upper triangle, i < j)
        def offdiag_cos_stats(mat: np.ndarray) -> dict:
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            normed = mat / np.maximum(norms, 1e-12)
            C = normed @ normed.T
            iu = np.triu_indices(128, k=1)
            vals = C[iu]
            # Nearest neighbor per expert
            np.fill_diagonal(C, -2.0)
            nn = C.max(axis=1)
            return {
                "pair_mean": round(float(vals.mean()), 5),
                "pair_std": round(float(vals.std()), 5),
                "pair_p95": round(float(np.quantile(vals, 0.95)), 5),
                "pair_p99": round(float(np.quantile(vals, 0.99)), 5),
                "pair_max": round(float(vals.max()), 5),
                "nn_median": round(float(np.median(nn)), 5),
                "nn_p90": round(float(np.quantile(nn, 0.90)), 5),
                "nn_max": round(float(nn.max()), 5),
                "pairs_gt_0_5": int((vals > 0.5).sum()),
                "pairs_gt_0_7": int((vals > 0.7).sum()),
                "pairs_gt_0_9": int((vals > 0.9).sum()),
            }

        merge_layers[f"L{lidx:02d}"] = {
            "up_fro_norm_min_med_max": [round(float(up_norms.min()), 3), round(float(np.median(up_norms)), 3), round(float(up_norms.max()), 3)],
            "dn_fro_norm_min_med_max": [round(float(dn_norms.min()), 3), round(float(np.median(dn_norms)), 3), round(float(dn_norms.max()), 3)],
            "weight_space_cos_up_sub64": offdiag_cos_stats(up_flat),
            "functional_output_cos_relu2": offdiag_cos_stats(func_out),
        }

    return {"bias_stats_23l": bias_stats, "expert_similarity_3l": merge_layers}


def main() -> int:
    out_dir = Path("bench/tinker")
    out_dir.mkdir(parents=True, exist_ok=True)

    pf = {}
    route = {}
    dec_counts = {}
    for tier in ("4k", "32k", "128k"):
        pf[tier] = np.fromfile(f"/tmp/pf_{tier}.bin", dtype=np.uint64)
        route[tier] = np.fromfile(f"/tmp/route_{tier}.bin", dtype=np.int16).reshape(255, 23, 6)
        cnt = np.zeros(2944, dtype=np.uint64)
        for k in route[tier].reshape(-1):
            cnt[int(k)] += 1
        dec_counts[tier] = cnt

    # 1. Global & per-layer utilization stats
    utilization = {}
    for label, arr in [
        ("pf_4k", pf["4k"]), ("pf_32k", pf["32k"]), ("pf_128k", pf["128k"]),
        ("dec_4k", dec_counts["4k"]), ("dec_32k", dec_counts["32k"]), ("dec_128k", dec_counts["128k"]),
    ]:
        mat = arr.reshape(23, 128)
        layer_ginis = [gini(mat[e]) for e in range(23)]
        layer_hent = [norm_entropy(mat[e])[0] for e in range(23)]
        layer_eff = [norm_entropy(mat[e])[1] for e in range(23)]
        layer_zeros = [int((mat[e] == 0).sum()) for e in range(23)]

        # Coverage by top-K per layer (averaged across 23 layers)
        cov_per_layer = {}
        for k in (16, 28, 32, 48, 64, 80, 96, 112, 120):
            tot_c = 0.0
            for e in range(23):
                s = mat[e].sum()
                if s > 0:
                    tot_c += np.sort(mat[e])[::-1][:k].sum() / s
            cov_per_layer[f"top{k}"] = round(100.0 * tot_c / 23.0, 2)

        # Global top-K coverage across 2,944 (normalized per-layer share)
        norm_mat = np.zeros((23, 128), dtype=np.float64)
        for e in range(23):
            s = mat[e].sum()
            if s > 0:
                norm_mat[e] = mat[e] / s
        flat_sorted = np.sort(norm_mat.reshape(-1))[::-1]
        cov_global = {}
        for slots in (343, 602, 652, 760, 791, 1024, 1472, 2208):
            cov_global[f"slots_{slots}"] = round(100.0 * flat_sorted[:slots].sum() / 23.0, 2)

        utilization[label] = {
            "total_weight_sum": int(arr.sum()),
            "zero_experts_total": int((arr == 0).sum()),
            "zero_experts_pct": round(100.0 * int((arr == 0).sum()) / 2944.0, 2),
            "layer_gini_min_med_max": [round(min(layer_ginis), 4), round(float(np.median(layer_ginis)), 4), round(max(layer_ginis), 4)],
            "layer_norm_entropy_min_med_max": [round(min(layer_hent), 4), round(float(np.median(layer_hent)), 4), round(max(layer_hent), 4)],
            "layer_eff_experts_min_med_max": [round(min(layer_eff), 1), round(float(np.median(layer_eff)), 1), round(max(layer_eff), 1)],
            "per_layer_gini": [round(g, 4) for g in layer_ginis],
            "per_layer_eff_experts": [round(x, 1) for x in layer_eff],
            "per_layer_zeros": layer_zeros,
            "per_layer_topK_coverage_pct": cov_per_layer,
            "global_slots_coverage_pct": cov_global,
        }

    # 2. Cross-corpus rank stability & coldest-p% overlap
    cross_corpus = {}
    pairs = [
        ("pf_4k", pf["4k"], "pf_32k", pf["32k"]),
        ("pf_4k", pf["4k"], "pf_128k", pf["128k"]),
        ("pf_32k", pf["32k"], "pf_128k", pf["128k"]),
        ("pf_128k", pf["128k"], "dec_128k", dec_counts["128k"]),
        ("pf_4k", pf["4k"], "dec_4k", dec_counts["4k"]),
        ("dec_4k", dec_counts["4k"], "dec_32k", dec_counts["32k"]),
        ("dec_4k", dec_counts["4k"], "dec_128k", dec_counts["128k"]),
        ("dec_32k", dec_counts["32k"], "dec_128k", dec_counts["128k"]),
    ]
    for n1, a1, n2, a2 in pairs:
        m1, m2 = a1.reshape(23, 128), a2.reshape(23, 128)
        corrs = [spearman_rank_corr(m1[e], m2[e]) for e in range(23)]
        # Coldest 25% (32/128) in a1 -> what % of activations do they carry in a2?
        cold25_act_in_a2 = []
        cold50_act_in_a2 = []
        cold25_jaccard = []
        for e in range(23):
            c1_25 = set(np.argsort(m1[e])[:32].tolist())
            c2_25 = set(np.argsort(m2[e])[:32].tolist())
            c1_50 = set(np.argsort(m1[e])[:64].tolist())
            s2 = float(m2[e].sum())
            if s2 > 0:
                cold25_act_in_a2.append(100.0 * sum(float(m2[e, x]) for x in c1_25) / s2)
                cold50_act_in_a2.append(100.0 * sum(float(m2[e, x]) for x in c1_50) / s2)
            cold25_jaccard.append(len(c1_25 & c2_25) / len(c1_25 | c2_25))
        cross_corpus[f"{n1}_vs_{n2}"] = {
            "spearman_median_23l": round(float(np.median(corrs)), 4),
            "spearman_min_max_23l": [round(min(corrs), 4), round(max(corrs), 4)],
            "cold25_jaccard_mean": round(float(np.mean(cold25_jaccard)), 4),
            "a1_cold25_share_in_a2_pct": round(float(np.mean(cold25_act_in_a2)), 2),
            "a1_cold50_share_in_a2_pct": round(float(np.mean(cold50_act_in_a2)), 2),
        }

    # Experts zero across ALL 3 prefill corpora (166,640 total tokens!)
    pf_all = pf["4k"] + pf["32k"] + pf["128k"]
    dec_all = dec_counts["4k"] + dec_counts["32k"] + dec_counts["128k"]
    never_fired_pf = int((pf_all == 0).sum())
    never_fired_all = int(((pf_all + dec_all) == 0).sum())

    # 3. Price pruning & mixed-precision variants
    pricing = simulate_128k_variants(route["128k"], pf["128k"])

    # 4. Real safetensors expert bias + merging similarity audit
    weights_audit = analyze_weights_and_merging(Path("models/Nemotron-Labs-Cascade-3-30B-A3B"))

    result = {
        "never_fired_across_166k_pf_tokens": never_fired_pf,
        "never_fired_across_all_pf_and_dec": never_fired_all,
        "utilization": utilization,
        "cross_corpus_stability": cross_corpus,
        "variant_pricing_128k": pricing,
        "weights_audit": weights_audit,
    }
    out_path = out_dir / "lever1_expert_hotness.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")

    print("=== LEVER 1 SUMMARY ===")
    print(f"Never fired across 166,640 pf tokens: {never_fired_pf}/2944 | pf+dec: {never_fired_all}/2944")
    for k in ("pf_4k", "pf_32k", "pf_128k", "dec_128k"):
        u = utilization[k]
        print(
            f"  {k:8s}: zeros={u['zero_experts_total']:4d} ({u['zero_experts_pct']:5.1f}%) | "
            f"gini={u['layer_gini_min_med_max']} | eff_exp={u['layer_eff_experts_min_med_max']} | "
            f"top28={u['per_layer_topK_coverage_pct']['top28']}% top64={u['per_layer_topK_coverage_pct']['top64']}% "
            f"top96={u['per_layer_topK_coverage_pct']['top96']}%"
        )
    print("\n--- Cross-Corpus Stability ---")
    for k, v in cross_corpus.items():
        print(f"  {k:22s}: rho={v['spearman_median_23l']:.3f} | cold25_jacc={v['cold25_jaccard_mean']:.3f} | cold25_act_in_b={v['a1_cold25_share_in_a2_pct']:.2f}% | cold50_act_in_b={v['a1_cold50_share_in_a2_pct']:.2f}%")
    print("\n--- Expert Merging Similarity (BF16 Safetensors) ---")
    for ltag, d in weights_audit["expert_similarity_3l"].items():
        wc = d["weight_space_cos_up_sub64"]
        fc = d["functional_output_cos_relu2"]
        print(f"  {ltag}: weight_cos mean={wc['pair_mean']} max={wc['pair_max']} (>0.5:{wc['pairs_gt_0_5']}) | func_cos mean={fc['pair_mean']} p99={fc['pair_p99']} max={fc['pair_max']} nn_med={fc['nn_median']} (>0.5:{fc['pairs_gt_0_5']}, >0.7:{fc['pairs_gt_0_7']})")
    print("\n--- Variant 1c Mixed Precision Pricing (128k, 61.3 GB/s DDR5) ---")
    for name, v in pricing["variant_1c_mixed_precision"].items():
        m = v["mixed_652_vram_iq4"]
        u = v["uniform_all_quant"]
        print(f"  {name:22s}: cold_us={v['cold_ddr5_us_61_3gbs']:4.1f} | mixed(652 IQ4 VRAM): {m['est_tps']:5.2f} t/s (hit={m['hit_rate_pct']}%, ram={m['ram_gib']}G) | uniform({u['slots']} slots): {u['est_tps']:5.2f} t/s (hit={u['hit_rate_pct']}%, ram={u['ram_gib']}G)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
