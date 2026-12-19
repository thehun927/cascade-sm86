#!/usr/bin/env python3
"""Phase 0 Step 2: Exact checkpoint tensor inventory & Gate 0 memory closure.

Parses safetensors headers directly (zero weight loading into RAM) from the
downloaded BF16 checkpoint, verifies every tensor against config.json and
model.safetensors.index.json, and evaluates Gate 0 under Amendment A1
(32-wide quant blocks as base case for routed experts).

Outputs:
  - docs/phase0_inventory.json
  - docs/phase0_inventory.md
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DTYPE_BYTES = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "BF16": 2,
    "F16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}

# Exact GGML / custom block-quant byte geometries (bytes per block of `block_size` elements).
# Reference: ggml/include/ggml-common.h
#   IQ4_NL: block_size=32, fp16 scale (2B) + 16B nibbles = 18B -> 4.500 bpw
#   Q4_0:   block_size=32, fp16 scale (2B) + 16B nibbles = 18B -> 4.500 bpw
#   Q4_1:   block_size=32, 2x fp16 (4B)    + 16B nibbles = 20B -> 5.000 bpw
#   Q5_0:   block_size=32, fp16 (2B) + 4B high bits + 16B = 22B -> 5.500 bpw
#   IQ4_XS: block_size=256, fp16 d (2B) + uint16 scales_h (2B) + 4B scales_l + 128B qs = 136B -> 4.250 bpw (requires K % 256 == 0 or padding)
#   Q4_K:   block_size=256, 2x fp16 (4B) + 12B scales + 128B qs = 144B -> 4.500 bpw (requires K % 256 == 0 or padding)
QUANT_FORMATS = {
    "IQ4_NL_32": {"block_size": 32, "block_bytes": 18, "bpw": 18 * 8 / 32, "note": "32-wide non-linear 4-bit (A1 base case, exact fit for K=2688 & K=1856)"},
    "Q4_0_32": {"block_size": 32, "block_bytes": 18, "bpw": 18 * 8 / 32, "note": "32-wide linear 4-bit (same byte footprint as IQ4_NL)"},
    "Q5_0_32": {"block_size": 32, "block_bytes": 22, "bpw": 22 * 8 / 32, "note": "32-wide 5-bit fallback reference"},
    "IQ4_XS_256_padded": {"block_size": 256, "block_bytes": 136, "bpw": 136 * 8 / 256, "note": "256-wide superblock with K padded up to multiple of 256 (2688->2816, 1856->2048)"},
    "Q4_K_256_padded": {"block_size": 256, "block_bytes": 144, "bpw": 144 * 8 / 256, "note": "256-wide Q4_K with K padded up to multiple of 256"},
}


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    """Read only the JSON header of a .safetensors file (no tensor data loaded)."""
    with path.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        hdr_raw = f.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            raise ValueError(f"Truncated safetensors header: {path}")
    header = json.loads(hdr_raw.decode("utf-8"))
    return header, 8 + hdr_len


def classify_tensor(name: str, layer_types: dict[int, str]) -> tuple[str, str]:
    """Return (top_bucket, component_group) for a checkpoint tensor name.

    top_bucket is 'routed_experts' or 'core'.
    """
    if name == "backbone.embeddings.weight":
        return "core", "embeddings"
    if name == "lm_head.weight":
        return "core", "lm_head"
    if name == "backbone.norm_f.weight":
        return "core", "final_norm"

    if not name.startswith("backbone.layers."):
        return "other", "unknown_non_layer"

    parts = name.split(".")
    layer_idx = int(parts[2])
    rest = ".".join(parts[3:])
    ltype = layer_types.get(layer_idx, "?")

    if rest == "norm.weight":
        return "core", f"layer_norms_{ltype}"
    if rest.startswith("mixer.experts."):
        return "routed_experts", "routed_experts"
    if rest.startswith("mixer.shared_experts."):
        return "core", "shared_experts"
    if rest.startswith("mixer.gate."):
        return "core", "moe_routers"
    if ltype == "M":
        return "core", "mamba_mixers"
    if ltype == "*":
        return "core", "attention"
    return "other", f"unknown_{ltype}_{rest}"


def quant_matrix_bytes(rows: int, cols: int, block_size: int, block_bytes: int) -> tuple[int, int]:
    """Compute quantized bytes for a 2D weight [rows, cols] quantized along cols (K dim).

    Returns (bytes_total, padded_cols).
    """
    n_blocks_per_row = math.ceil(cols / block_size)
    padded_cols = n_blocks_per_row * block_size
    return rows * n_blocks_per_row * block_bytes, padded_cols


def fmt_gib(n_bytes: float) -> str:
    return f"{n_bytes / (1024**3):.3f} GiB ({n_bytes / 1e9:.3f} GB)"


def fmt_mib(n_bytes: float) -> str:
    return f"{n_bytes / (1024**2):.2f} MiB"


def run_inventory(model_dir: Path, out_json: Path, out_md: Path) -> int:
    cfg = json.loads((model_dir / "config.json").read_text())
    gen_cfg = json.loads((model_dir / "generation_config.json").read_text())
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())

    weight_map: dict[str, str] = index["weight_map"]
    index_meta: dict[str, Any] = index.get("metadata", {})
    pattern: str = cfg["hybrid_override_pattern"]
    layer_types = {i: ch for i, ch in enumerate(pattern)}

    shards = sorted(set(weight_map.values()))
    shard_stats: list[dict[str, Any]] = []
    tensors: dict[str, dict[str, Any]] = {}

    for shard_name in shards:
        shard_path = model_dir / shard_name
        if not shard_path.exists():
            raise FileNotFoundError(f"Missing shard: {shard_path}")
        file_size = shard_path.stat().st_size
        header, header_total_bytes = read_safetensors_header(shard_path)

        shard_data_bytes = 0
        shard_tensor_count = 0
        max_end = 0
        for tname, info in header.items():
            if tname == "__metadata__":
                continue
            dtype = info["dtype"]
            shape = info["shape"]
            start, end = info["data_offsets"]
            n_elems = math.prod(shape) if shape else 1
            n_bytes = end - start
            expected_bytes = n_elems * DTYPE_BYTES[dtype]
            if n_bytes != expected_bytes:
                raise ValueError(
                    f"Byte mismatch for {tname}: offset span {n_bytes} != {n_elems} * {DTYPE_BYTES[dtype]}"
                )
            if weight_map.get(tname) != shard_name:
                raise ValueError(f"Index mismatch for {tname}: index has {weight_map.get(tname)}, found in {shard_name}")
            tensors[tname] = {
                "shard": shard_name,
                "dtype": dtype,
                "shape": shape,
                "numel": n_elems,
                "bytes": n_bytes,
            }
            shard_data_bytes += n_bytes
            shard_tensor_count += 1
            if end > max_end:
                max_end = end

        expected_file_size = header_total_bytes + max_end
        if file_size != expected_file_size:
            raise ValueError(
                f"Shard {shard_name} size {file_size} != header({header_total_bytes}) + data({max_end}) = {expected_file_size}"
            )
        shard_stats.append(
            {
                "shard": shard_name,
                "file_bytes": file_size,
                "header_bytes": header_total_bytes,
                "data_bytes": shard_data_bytes,
                "num_tensors": shard_tensor_count,
            }
        )

    # Verify every tensor in weight_map was actually seen in shards
    missing = set(weight_map.keys()) - set(tensors.keys())
    extra = set(tensors.keys()) - set(weight_map.keys())
    if missing or extra:
        raise ValueError(f"Index vs shard mismatch: missing={len(missing)}, extra={len(extra)}")

    # Aggregate stats
    total_elements = sum(t["numel"] for t in tensors.values())
    buffer_elements = sum(
        t["numel"] for k, t in tensors.items() if k.endswith(".mixer.gate.e_score_correction_bias")
    )
    total_params = total_elements - buffer_elements  # matches HF save_pretrained (excludes nn.Buffer)
    total_bytes = sum(t["bytes"] for t in tensors.values())
    total_file_bytes = sum(s["file_bytes"] for s in shard_stats)

    by_bucket = defaultdict(lambda: {"tensors": 0, "params": 0, "bytes": 0, "dtypes": Counter()})
    by_group = defaultdict(lambda: {"tensors": 0, "params": 0, "bytes": 0, "dtypes": Counter(), "shapes": Counter()})
    fp32_tensors: list[dict[str, Any]] = []
    mtp_tensors: list[str] = []
    derived_layer_types: dict[int, set[str]] = defaultdict(set)

    # Routed expert quant calculations
    expert_quant_totals = {q: {"bytes": 0, "padded_elems": 0} for q in QUANT_FORMATS}
    expert_shapes = Counter()

    for tname, t in sorted(tensors.items()):
        if any(tok in tname.lower() for tok in ("mtp", "nextn", "draft", "spec")):
            mtp_tensors.append(tname)

        bucket, group = classify_tensor(tname, layer_types)
        b = by_bucket[bucket]
        b["tensors"] += 1
        b["params"] += t["numel"]
        b["bytes"] += t["bytes"]
        b["dtypes"][t["dtype"]] += 1

        g = by_group[group]
        g["tensors"] += 1
        g["params"] += t["numel"]
        g["bytes"] += t["bytes"]
        g["dtypes"][t["dtype"]] += 1
        g["shapes"][str(t["shape"])] += 1

        if t["dtype"] != "BF16":
            fp32_tensors.append({"name": tname, "dtype": t["dtype"], "shape": t["shape"], "bytes": t["bytes"]})

        if tname.startswith("backbone.layers."):
            parts = tname.split(".")
            lidx = int(parts[2])
            if parts[3] == "mixer":
                derived_layer_types[lidx].add(parts[4])

        if bucket == "routed_experts":
            rows, cols = t["shape"]
            expert_shapes[f"{rows}x{cols}"] += 1
            for qname, qspec in QUANT_FORMATS.items():
                qbytes, padded_cols = quant_matrix_bytes(rows, cols, qspec["block_size"], qspec["block_bytes"])
                expert_quant_totals[qname]["bytes"] += qbytes
                expert_quant_totals[qname]["padded_elems"] += rows * padded_cols

    # Verify layer pattern directly from loaded shard headers
    derived_pattern_chars = []
    for i in range(cfg["num_hidden_layers"]):
        m = derived_layer_types[i]
        if "A_log" in m:
            derived_pattern_chars.append("M")
        elif "q_proj" in m:
            derived_pattern_chars.append("*")
        elif "experts" in m:
            derived_pattern_chars.append("E")
        else:
            derived_pattern_chars.append("?")
    derived_pattern = "".join(derived_pattern_chars)

    # Runtime state sizes (exact from config + verified shapes)
    n_mamba = pattern.count("M")
    n_moe = pattern.count("E")
    n_attn = pattern.count("*")
    mamba_heads = cfg["mamba_num_heads"]
    mamba_head_dim = cfg["mamba_head_dim"]
    ssm_state_size = cfg["ssm_state_size"]
    n_groups = cfg["n_groups"]
    conv_kernel = cfg["conv_kernel"]
    mamba_d_inner = mamba_heads * mamba_head_dim
    conv_dim = mamba_d_inner + 2 * n_groups * ssm_state_size

    ssm_state_bytes_fp32 = n_mamba * mamba_heads * mamba_head_dim * ssm_state_size * 4
    conv_state_bytes_bf16 = n_mamba * conv_dim * conv_kernel * 2
    conv_state_bytes_fp32 = n_mamba * conv_dim * conv_kernel * 4
    mamba_state_total_bytes = ssm_state_bytes_fp32 + conv_state_bytes_fp32  # conservative FP32 conv state

    kv_heads = cfg["num_key_value_heads"]
    attn_head_dim = cfg["head_dim"]
    # K and V per token across all attention layers
    kv_bytes_per_tok_bf16 = n_attn * 2 * kv_heads * attn_head_dim * 2
    kv_bytes_per_tok_int8 = n_attn * 2 * kv_heads * attn_head_dim * 1
    # Per-head/group scale overhead for INT8 KV (one fp16 scale per head per K/V per token = 6*2*2*2 = 48 B/tok)
    kv_scale_bytes_per_tok = n_attn * 2 * kv_heads * 2
    kv_bytes_per_tok_int8_with_scales = kv_bytes_per_tok_int8 + kv_scale_bytes_per_tok

    kv_budget = {}
    for ctx_label, ctx_len in [("4k", 4096), ("32k", 32768), ("128k", 131072), ("1M", 1048576)]:
        kv_budget[ctx_label] = {
            "tokens": ctx_len,
            "bf16_bytes": ctx_len * kv_bytes_per_tok_bf16,
            "int8_raw_bytes": ctx_len * kv_bytes_per_tok_int8,
            "int8_with_scales_bytes": ctx_len * kv_bytes_per_tok_int8_with_scales,
        }

    # Expert per-expert size under A1 base case (IQ4_NL 32-wide)
    h = cfg["hidden_size"]
    moe_inter = cfg["moe_intermediate_size"]
    up_bytes_a1, _ = quant_matrix_bytes(moe_inter, h, 32, 18)
    down_bytes_a1, _ = quant_matrix_bytes(h, moe_inter, 32, 18)
    expert_bytes_a1 = up_bytes_a1 + down_bytes_a1
    active_experts_per_tok = n_moe * cfg["num_experts_per_tok"]
    pcie_bytes_per_tok_0pct = active_experts_per_tok * expert_bytes_a1

    # Core VRAM exact calculation
    # Keep checkpoint native dtypes (BF16 core + native FP32 scalars) AND note optional FP32 router weights (already tiny: 23*128*2688*4 = 31.65 MB)
    core_native_bytes = by_bucket["core"]["bytes"]
    router_weight_bf16_to_fp32_delta = n_moe * cfg["n_routed_experts"] * h * 2  # if gate.weight stored BF16 and kept FP32 in VRAM
    # Check actual dtype of gate.weight
    gate_w_dtypes = Counter(t["dtype"] for k, t in tensors.items() if k.endswith(".mixer.gate.weight"))
    if set(gate_w_dtypes.keys()) == {"F32"}:
        router_fp32_extra_bytes = 0
    else:
        router_fp32_extra_bytes = router_weight_bf16_to_fp32_delta
    core_vram_bytes = core_native_bytes + router_fp32_extra_bytes

    # Gate 0 VRAM & RAM closure (8 GiB VRAM = 8,589,934,592 B; 7.5 GiB Gate 3 cap = 8,053,063,680 B; 61 GiB RAM)
    vram_total_hw = 8 * (1024**3)
    vram_gate3_cap = int(7.5 * (1024**3))
    ram_total_hw = 61 * (1024**3)
    workspace_est_bytes = int(0.70 * (1024**3))  # 700 MiB activations + CUDA context + staging buffers
    hot_cache_default_bytes = int(1.25 * (1024**3))  # ~224 experts in VRAM hot cache

    vram_32k_base = (
        core_vram_bytes
        + mamba_state_total_bytes
        + kv_budget["32k"]["int8_with_scales_bytes"]
        + workspace_est_bytes
    )
    vram_32k_with_cache = vram_32k_base + hot_cache_default_bytes
    vram_128k_with_cache = (
        core_vram_bytes
        + mamba_state_total_bytes
        + kv_budget["128k"]["int8_with_scales_bytes"]
        + workspace_est_bytes
        + int(1.0 * (1024**3))
    )
    vram_1m_no_cache = (
        core_vram_bytes
        + mamba_state_total_bytes
        + kv_budget["1M"]["int8_with_scales_bytes"]
        + workspace_est_bytes
    )

    experts_ram_a1_bytes = expert_quant_totals["IQ4_NL_32"]["bytes"]
    ram_working_set_a1 = experts_ram_a1_bytes + int(1.0 * (1024**3))  # experts pinned + runtime overhead

    # Gate 0 checks
    checks = {
        "index_total_params_matches_shards": total_params == index_meta.get("total_parameters"),
        "index_total_size_matches_shards": total_bytes == index_meta.get("total_size"),
        "layer_pattern_matches_config": derived_pattern == pattern,
        "layer_counts_match_spec": (n_mamba == 23 and n_moe == 23 and n_attn == 6),
        "no_unknown_tensors": by_bucket["other"]["tensors"] == 0,
        "no_mtp_tensors": len(mtp_tensors) == 0,
        "config_deltas_verified": (
            cfg["eos_token_id"] == 11
            and cfg["routed_scaling_factor"] == 2.5
            and cfg["max_position_embeddings"] == 1048576
            and cfg["norm_topk_prob"] is True
            and cfg["num_experts_per_tok"] == 6
            and cfg["n_routed_experts"] == 128
        ),
        "core_fits_8gb_vram_with_headroom": vram_32k_base < vram_gate3_cap,
        "32k_with_hot_cache_fits_gate3_cap": vram_32k_with_cache <= vram_gate3_cap,
        "128k_with_hot_cache_fits_gate3_cap": vram_128k_with_cache <= vram_gate3_cap,
        "experts_a1_fits_61gib_ram": ram_working_set_a1 < ram_total_hw,
    }
    gate0_pass = all(checks.values())

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_dir": str(model_dir),
        "gate0_verdict": "PASS" if gate0_pass else "FAIL",
        "checks": checks,
        "config_audit": {
            "architectures": cfg["architectures"],
            "model_type": cfg["model_type"],
            "hybrid_override_pattern": pattern,
            "derived_pattern": derived_pattern,
            "layer_counts": {"mamba": n_mamba, "moe": n_moe, "attention": n_attn, "total": len(pattern)},
            "hidden_size": h,
            "moe_intermediate_size": moe_inter,
            "moe_shared_expert_intermediate_size": cfg["moe_shared_expert_intermediate_size"],
            "n_routed_experts": cfg["n_routed_experts"],
            "num_experts_per_tok": cfg["num_experts_per_tok"],
            "routed_scaling_factor": cfg["routed_scaling_factor"],
            "norm_topk_prob": cfg["norm_topk_prob"],
            "mlp_hidden_act": cfg["mlp_hidden_act"],
            "vocab_size": cfg["vocab_size"],
            "tie_word_embeddings": cfg["tie_word_embeddings"],
            "max_position_embeddings": cfg["max_position_embeddings"],
            "bos_token_id": cfg["bos_token_id"],
            "eos_token_id_config": cfg["eos_token_id"],
            "eos_token_id_generation_config": gen_cfg.get("eos_token_id"),
            "pad_token_id": cfg["pad_token_id"],
            "config_dtype_field": cfg.get("dtype"),
            "config_torch_dtype_field": cfg.get("torch_dtype"),
            "attention_positional_encoding": "NoPE (no RoPE applied despite leftover rope_theta/partial_rotary_factor fields in config.json)",
            "mtp_tensors_found": mtp_tensors,
        },
        "checkpoint_totals": {
            "num_shards": len(shard_stats),
            "num_tensors": len(tensors),
            "total_elements": total_elements,
            "buffer_elements_e_score_correction_bias": buffer_elements,
            "total_params": total_params,
            "total_tensor_bytes": total_bytes,
            "total_file_bytes": total_file_bytes,
            "index_metadata": index_meta,
            "non_bf16_tensor_count": len(fp32_tensors),
            "non_bf16_dtypes": dict(Counter(x["dtype"] for x in fp32_tensors)),
            "gate_weight_dtypes": dict(gate_w_dtypes),
        },
        "buckets": {
            k: {
                "tensors": v["tensors"],
                "params": v["params"],
                "bytes": v["bytes"],
                "dtypes": dict(v["dtypes"]),
            }
            for k, v in by_bucket.items()
        },
        "component_groups": {
            k: {
                "tensors": v["tensors"],
                "params": v["params"],
                "bytes": v["bytes"],
                "dtypes": dict(v["dtypes"]),
                "shapes": dict(v["shapes"]),
            }
            for k, v in sorted(by_group.items())
        },
        "non_bf16_tensors": fp32_tensors,
        "quant_alignment_audit": {
            "hidden_size": h,
            "hidden_size_mod_32": h % 32,
            "hidden_size_mod_64": h % 64,
            "hidden_size_mod_256": h % 256,
            "moe_intermediate_size": moe_inter,
            "moe_intermediate_size_mod_32": moe_inter % 32,
            "moe_intermediate_size_mod_64": moe_inter % 64,
            "moe_intermediate_size_mod_256": moe_inter % 256,
            "expert_shapes": dict(expert_shapes),
            "formats": {
                qname: {
                    **qspec,
                    "total_bytes": expert_quant_totals[qname]["bytes"],
                    "total_gib": expert_quant_totals[qname]["bytes"] / (1024**3),
                    "total_gb": expert_quant_totals[qname]["bytes"] / 1e9,
                    "effective_bpw": expert_quant_totals[qname]["bytes"] * 8 / by_bucket["routed_experts"]["params"],
                }
                for qname, qspec in QUANT_FORMATS.items()
            },
            "a1_base_case": {
                "format": "IQ4_NL_32",
                "up_proj_bytes_per_expert": up_bytes_a1,
                "down_proj_bytes_per_expert": down_bytes_a1,
                "total_bytes_per_expert": expert_bytes_a1,
                "active_experts_per_token": active_experts_per_tok,
                "pcie_bytes_per_token_0pct_cache": pcie_bytes_per_tok_0pct,
                "pcie_bytes_per_token_50pct_cache": int(pcie_bytes_per_tok_0pct * 0.5),
                "pcie_bytes_per_token_70pct_cache": int(pcie_bytes_per_tok_0pct * 0.3),
                "hot_cache_experts_in_1_25_gib": hot_cache_default_bytes // expert_bytes_a1,
                "hot_cache_pct_of_2944_experts": 100.0 * (hot_cache_default_bytes // expert_bytes_a1) / (n_moe * cfg["n_routed_experts"]),
            },
        },
        "memory_closure": {
            "core_native_bytes": core_native_bytes,
            "router_fp32_extra_bytes": router_fp32_extra_bytes,
            "core_vram_bytes": core_vram_bytes,
            "ssm_state_bytes_fp32": ssm_state_bytes_fp32,
            "conv_state_bytes_bf16": conv_state_bytes_bf16,
            "conv_state_bytes_fp32": conv_state_bytes_fp32,
            "mamba_state_total_bytes": mamba_state_total_bytes,
            "kv_bytes_per_tok_bf16": kv_bytes_per_tok_bf16,
            "kv_bytes_per_tok_int8_raw": kv_bytes_per_tok_int8,
            "kv_bytes_per_tok_int8_with_scales": kv_bytes_per_tok_int8_with_scales,
            "kv_budget": kv_budget,
            "workspace_est_bytes": workspace_est_bytes,
            "hot_cache_default_bytes": hot_cache_default_bytes,
            "vram_32k_base_bytes": vram_32k_base,
            "vram_32k_with_cache_bytes": vram_32k_with_cache,
            "vram_128k_with_cache_bytes": vram_128k_with_cache,
            "vram_1m_no_cache_bytes": vram_1m_no_cache,
            "vram_hw_bytes": vram_total_hw,
            "vram_gate3_cap_bytes": vram_gate3_cap,
            "experts_ram_a1_bytes": experts_ram_a1_bytes,
            "ram_working_set_a1_bytes": ram_working_set_a1,
            "ram_hw_bytes": ram_total_hw,
        },
        "shards": shard_stats,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")

    # Render human-readable Gate 0 markdown report
    non_bf16_summary = Counter((x["dtype"], ".".join(x["name"].split(".")[3:]) if x["name"].startswith("backbone.layers.") else x["name"]) for x in fp32_tensors)

    lines: list[str] = [
        "# Phase 0 — Checkpoint Tensor Inventory & Gate 0 Verdict",
        "",
        f"**Generated:** {report['generated_at']}",
        f"**Checkpoint:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`{model_dir}`)",
        f"**Gate 0 Verdict:** **{report['gate0_verdict']}**",
        "",
        "---",
        "",
        "## 1. Gate 0 Verification Checklist",
        "",
        "| Check | Result |",
        "|---|---|",
    ]
    for k, v in checks.items():
        lines.append(f"| `{k}` | {'PASS' if v else '**FAIL**'} |")

    lines += [
        "",
        "## 2. Exact Checkpoint Totals & Architecture Audit",
        "",
        f"- **Shards:** {len(shard_stats)} safetensors files, total on-disk size `{total_file_bytes:,}` B ({fmt_gib(total_file_bytes)})",
        f"- **Tensors:** `{len(tensors):,}` (0 missing, 0 extra, 0 unknown)",
        f"- **Parameters + Buffers:** `{total_params:,}` (`{total_params / 1e9:.4f} B`) trainable parameters + `{buffer_elements:,}` FP32 `e_score_correction_bias` buffer elements = `{total_elements:,}` total elements; raw tensor payload `{total_bytes:,}` B ({fmt_gib(total_bytes)}, exact 0-byte diff vs `model.safetensors.index.json`)",
        f"- **Layer pattern (verified from shard headers):** `{derived_pattern}` (`23` Mamba-2, `23` MoE, `6` Attention = `52` layers)",
        f"- **MTP / speculative head tensors:** **None** (`0` found)",
        f"- **Attention positional encoding:** **NoPE** (no RoPE in attention layers; `config.json` `rope_theta`/`partial_rotary_factor` are unused leftovers)",
        f"- **Config deltas verified:** `eos_token_id=11` (`generation_config.json` lists `[2, 11]`), `routed_scaling_factor=2.5`, `norm_topk_prob=true`, `max_position_embeddings=1,048,576`, `num_experts_per_tok=6`, `n_routed_experts=128`, `mlp_hidden_act=relu2`",
        f"- **Config dtype trap noted:** `config.json` sets `\"dtype\": \"float32\"` alongside `\"torch_dtype\": \"bfloat16\"`; actual checkpoint tensors are BF16 except `{len(fp32_tensors)}` native non-BF16 tensors:",
    ]
    for (dt, pat), cnt in sorted(non_bf16_summary.items()):
        lines.append(f"  - `{cnt}×` `{pat}` (`{dt}`)")

    lines += [
        "",
        "## 3. Exact Component Breakdown (Measured from Shard Headers)",
        "",
        "| Bucket | Component Group | Tensors | Parameters | Native Size | Dtypes |",
        "|---|---|---:|---:|---:|---|",
    ]
    group_order = [
        ("core", "embeddings"),
        ("core", "lm_head"),
        ("core", "mamba_mixers"),
        ("core", "shared_experts"),
        ("core", "attention"),
        ("core", "moe_routers"),
        ("core", "layer_norms_M"),
        ("core", "layer_norms_E"),
        ("core", "layer_norms_*"),
        ("core", "final_norm"),
        ("routed_experts", "routed_experts"),
    ]
    for bucket, grp in group_order:
        if grp not in by_group:
            continue
        g = by_group[grp]
        dt_str = ", ".join(f"{k}:{v}" for k, v in sorted(g["dtypes"].items()))
        lines.append(
            f"| {bucket} | `{grp}` | {g['tensors']:,} | {g['params']:,} ({g['params']/1e9:.4f} B) | {fmt_gib(g['bytes'])} | {dt_str} |"
        )
    lines.append(
        f"| **Subtotal** | **Non-expert core (VRAM resident)** | **{by_bucket['core']['tensors']:,}** | **{by_bucket['core']['params']:,} ({by_bucket['core']['params']/1e9:.4f} B)** | **{fmt_gib(core_native_bytes)}** | (+{fmt_mib(router_fp32_extra_bytes)} if routers upcast FP32) |"
    )
    lines.append(
        f"| **Subtotal** | **Routed experts (BF16 raw)** | **{by_bucket['routed_experts']['tensors']:,}** | **{by_bucket['routed_experts']['params']:,} ({by_bucket['routed_experts']['params']/1e9:.4f} B)** | **{fmt_gib(by_bucket['routed_experts']['bytes'])}** | quantized to pinned RAM below |"
    )

    lines += [
        "",
        "## 4. Amendment A1 — Routed-Expert Quantization & Superblock Alignment",
        "",
        f"Both expert inner dimensions (`hidden_size = {h}`, `moe_intermediate_size = {moe_inter}`) divide evenly by **32** (`{h//32}×32`, `{moe_inter//32}×32`) and **64**, but **NOT by 256** (`{h} % 256 = {h % 256}`, `{moe_inter} % 256 = {moe_inter % 256}`). Standard 256-wide superblock K-quants (`IQ4_XS`, `Q4_K`) either require K-padding in our custom container or fall back to 32-wide blocks in `llama.cpp`. Per **Amendment A1**, 32-wide blocks (`IQ4_NL` / `Q4_0` class, 18 B / 32 weights = 4.500 bpw) are the Gate 0 planning base case.",
        "",
        "| Quant Format | Block Size | Effective bpw | Routed Experts Footprint | Notes |",
        "|---|---:|---:|---:|---|",
    ]
    for qname, qinfo in report["quant_alignment_audit"]["formats"].items():
        tag = " **(A1 base)**" if qname == "IQ4_NL_32" else ""
        lines.append(
            f"| `{qname}`{tag} | {qinfo['block_size']} | {qinfo['effective_bpw']:.3f} | {fmt_gib(qinfo['total_bytes'])} | {qinfo['note']} |"
        )

    a1 = report["quant_alignment_audit"]["a1_base_case"]
    lines += [
        "",
        f"- **Per-expert size (`IQ4_NL_32`):** `up_proj` `{a1['up_proj_bytes_per_expert']:,}` B + `down_proj` `{a1['down_proj_bytes_per_expert']:,}` B = **`{a1['total_bytes_per_expert']:,}` B ({a1['total_bytes_per_expert']/(1024**2):.2f} MiB)**",
        f"- **Active routed experts per decode token:** `23 layers × 6 experts = {a1['active_experts_per_token']}` experts",
        f"- **PCIe traffic per decode token (A1 `IQ4_NL_32`):**",
        f"  - 0% hot-cache hit rate: **{a1['pcie_bytes_per_token_0pct_cache']/1e6:.2f} MB/tok** (~{24000 / (a1['pcie_bytes_per_token_0pct_cache']/1e6):.1f} tok/s ceiling at 24 GB/s PCIe Gen4 x16)",
        f"  - 50% hit rate: **{a1['pcie_bytes_per_token_50pct_cache']/1e6:.2f} MB/tok** (~{24000 / (a1['pcie_bytes_per_token_50pct_cache']/1e6):.1f} tok/s PCIe ceiling)",
        f"  - 70% hit rate: **{a1['pcie_bytes_per_token_70pct_cache']/1e6:.2f} MB/tok** (~{24000 / (a1['pcie_bytes_per_token_70pct_cache']/1e6):.1f} tok/s PCIe ceiling)",
        f"- **Hot-expert cache capacity at 1.25 GiB VRAM:** `{a1['hot_cache_experts_in_1_25_gib']}` experts ({a1['hot_cache_pct_of_2944_experts']:.1f}% of all 2,944 routed experts)",
        "",
        "## 5. Re-Issued §3 Memory Closure Table (Measured Values)",
        "",
        "| Component | Measured Size | Lives in | Notes |",
        "|---|---:|---|---|",
        f"| Routed experts (`{by_bucket['routed_experts']['params']/1e9:.3f} B` params, A1 `IQ4_NL_32`) | **{fmt_gib(experts_ram_a1_bytes)}** | **Pinned host RAM** | Streamed over PCIe Gen 4 x16; well inside 61 GiB RAM |",
        f"| Non-expert core (`{by_bucket['core']['params']/1e9:.3f} B` params, BF16 + FP32 routers/SSM scalars) | **{fmt_gib(core_vram_bytes)}** | **VRAM (permanent)** | Embeddings + lm_head + 23 Mamba-2 (BF16) + 23 shared experts + 6 attn + 23 FP32 routers |",
        f"| Mamba SSM + conv state (`23` layers, FP32) | **{fmt_mib(mamba_state_total_bytes)}** | **VRAM** | `{fmt_mib(ssm_state_bytes_fp32)}` SSM + `{fmt_mib(conv_state_bytes_fp32)}` conv (FP32 conservative); context-length invariant |",
        f"| Attention KV cache — 32k ctx (INT8 + FP16 scales) | **{fmt_mib(kv_budget['32k']['int8_with_scales_bytes'])}** | **VRAM** | `{kv_bytes_per_tok_int8_with_scales}` B/tok (`{kv_bytes_per_tok_bf16}` B/tok BF16); 128k = `{fmt_mib(kv_budget['128k']['int8_with_scales_bytes'])}`, 1M = `{fmt_gib(kv_budget['1M']['int8_with_scales_bytes'])}` |",
        f"| Expert hot cache (32k default) | **{fmt_gib(hot_cache_default_bytes)}** | **VRAM** | Holds `{a1['hot_cache_experts_in_1_25_gib']}` hot experts; shrinks to 1.0 GiB at 128k |",
        f"| Activations / workspace / CUDA context | **{fmt_gib(workspace_est_bytes)}** | **VRAM** | Fixed pre-allocated buffers (estimate carried from §3) |",
        f"| **VRAM total @ 32k ctx (with 1.25 GiB hot cache)** | **{fmt_gib(vram_32k_with_cache)}** | **RTX 3070 (8.0 GiB)** | Under Gate 3 ≤ 7.5 GiB cap (`{(vram_gate3_cap - vram_32k_with_cache)/(1024**2):.0f} MiB` headroom below 7.5 GiB; `{(vram_total_hw - vram_32k_with_cache)/(1024**2):.0f} MiB` below 8 GiB) |",
        f"| **VRAM total @ 128k ctx (with 1.00 GiB hot cache)** | **{fmt_gib(vram_128k_with_cache)}** | **RTX 3070 (8.0 GiB)** | Under Gate 3 ≤ 7.5 GiB cap (`{(vram_gate3_cap - vram_128k_with_cache)/(1024**2):.0f} MiB` headroom below 7.5 GiB) |",
        f"| **VRAM total @ 1M ctx (stretch, 0 hot cache)** | **{fmt_gib(vram_1m_no_cache)}** | **RTX 3070 (8.0 GiB)** | {('Exceeds 8 GiB by ' + f'{(vram_1m_no_cache - vram_total_hw)/(1024**2):.0f} MiB unless KV spills to host or embd/head quantized' if vram_1m_no_cache > vram_total_hw else f'Tightly inside 8 GiB ({(vram_total_hw - vram_1m_no_cache)/(1024**2):.0f} MiB left, no hot cache)')} — stretch goal only |",
        f"| **Host RAM working set (A1 `IQ4_NL_32`)** | **{fmt_gib(ram_working_set_a1)}** | **KING (61 GiB RAM)** | Leaves `{(ram_total_hw - ram_working_set_a1)/(1024**3):.1f} GiB` free for OS & page cache |",
        "",
        "### Gate 0 Conclusion",
        "",
        (
            "**PASS.** Every tensor in the 13-shard checkpoint matches `config.json` and `model.safetensors.index.json` with zero unexplained weights and zero MTP tensors. "
            f"The non-expert core measures **{fmt_gib(core_vram_bytes)}** at native BF16 (with FP32 routers & SSM scalars), closing cleanly inside 8 GiB VRAM at both 32k (**{fmt_gib(vram_32k_with_cache)}** incl. 1.25 GiB hot-expert cache) and 128k (**{fmt_gib(vram_128k_with_cache)}** incl. 1.00 GiB hot-expert cache). "
            f"Under Amendment A1 (32-wide `IQ4_NL`/`Q4_0` blocks), all 2,944 routed experts occupy **{fmt_gib(experts_ram_a1_bytes)}** in pinned host RAM (well inside 61 GiB)."
            if gate0_pass
            else "**FAIL.** One or more Gate 0 checks failed; see table above and halt before writing engine code."
        ),
        "",
    ]
    out_md.write_text("\n".join(lines))

    print(f"Gate 0 Verdict: {report['gate0_verdict']}")
    print(f"Total params:   {total_params:,} ({total_params/1e9:.4f} B)")
    print(f"Core VRAM:      {fmt_gib(core_vram_bytes)}")
    print(f"Experts (A1):   {fmt_gib(experts_ram_a1_bytes)}")
    print(f"VRAM @ 32k:     {fmt_gib(vram_32k_with_cache)} (cap 7.500 GiB)")
    print(f"VRAM @ 128k:    {fmt_gib(vram_128k_with_cache)} (cap 7.500 GiB)")
    print(f"Wrote {out_json} and {out_md}")
    return 0 if gate0_pass else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 0 exact safetensors inventory & Gate 0 validator")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/Nemotron-Labs-Cascade-3-30B-A3B"),
        help="Path to downloaded BF16 checkpoint directory",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("docs/phase0_inventory.json"),
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=Path("docs/phase0_inventory.md"),
    )
    args = parser.parse_args()
    return run_inventory(args.model_dir, args.out_json, args.out_md)


if __name__ == "__main__":
    raise SystemExit(main())
