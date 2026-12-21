#!/usr/bin/env python3
"""Prepare deterministic Gate 3 inputs:
  1. Verify prompt_{4k,32k,128k,256k}.bin exist under $SLUICE_BENCH_PROMPTS_DIR.
  2. Build work/phase3_gate3/soak_manifest.json (under $SLUICE_WORK_DIR) + mixed 8k/16k code & reasoning prompt bins
     for single-process 30-min continuous soak at --ctx 131072.
  3. Build work/phase3_gate3/needle_spec.json (under $SLUICE_WORK_DIR) with 10 multi-split 6-char alphanumeric
     passkey needle cases across 32k {10%,50%,90%,99%}, 128k {10%,50%,90%,99%}, 256k {25%,75%}.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


# Scratch directories for prompts and raw run outputs: repo-relative by
# default (<repo>/work/...), overridable via SLUICE_WORK_DIR /
# SLUICE_BENCH_PROMPTS_DIR / SLUICE_PHASE1_PROMPTS_DIR (docs/DEVELOPMENT.md).
import os

WORK_ROOT = Path(os.environ.get("SLUICE_WORK_DIR", Path(__file__).resolve().parents[1] / "work"))
BENCH_PROMPTS_DIR = Path(os.environ.get("SLUICE_BENCH_PROMPTS_DIR", WORK_ROOT / "phase3_bench_prompts"))


def build_needle_case(
    tok,
    case_id: str,
    tier: str,
    ctx: int,
    target_tokens: int,
    depth_pct: float,
    passkey: str,
) -> dict:
    """Build exact telemetry-log passkey needle prompt straddling a 69-split boundary."""
    header = (
        "<|im_start|>system\n"
        "Answer strictly from the provided telemetry log. Output ONLY the exact 6-character passkey.<|im_end|>\n"
        "<|im_start|>user\nTelemetry log:\n"
    )
    footer = (
        "\nQuestion: What is the exact 6-character emergency vault passkey recorded in the telemetry log?"
        "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    needle_line = (
        f"[ALERT-VAULT] CRITICAL OVERRIDE RECORD: The exact 6-character emergency vault passkey is {passkey}. "
        f"Verify passkey {passkey} before opening vault door.\n"
    )

    hdr_ids = tok.encode(header, add_special_tokens=True)
    ftr_ids = tok.encode(footer, add_special_tokens=False)
    ndl_ids = tok.encode(needle_line, add_special_tokens=False)

    # Pre-tokenize 64 distinct filler telemetry lines so we can assemble arbitrary 32k..256k prompts fast
    filler_lines = [
        tok.encode(
            f"[LOG-{i:04d}] Subsystem telemetry sweep completed on node rack-{(i % 16) + 1:02d}, "
            f"sensor group {i % 10:02d}: thermal margin nominal at {36.0 + (i % 13) * 0.7:.1f}C, "
            f"PCIe link gen4 x16 CRC errors 0, NVMe queue depth {(i % 12) + 2}, "
            f"ring buffer occupancy {10 + (i * 7) % 75}%, heartbeat drift {i % 3}us.\n",
            add_special_tokens=False,
        )
        for i in range(64)
    ]

    budget = target_tokens - len(hdr_ids) - len(ftr_ids) - len(ndl_ids)
    assert budget > 1000
    pre_budget = int(round(budget * (depth_pct / 100.0)))

    # Place needle so it explicitly straddles the exact nearest 69-split boundary
    split_w = (target_tokens + 68) // 69
    raw_pos = len(hdr_ids) + pre_budget
    nearest_split = max(1, min(68, round(raw_pos / split_w)))
    boundary_pos = nearest_split * split_w
    desired_pre = max(64, boundary_pos - len(hdr_ids) - len(ndl_ids) // 2)

    pre_ids: list[int] = []
    idx = 0
    while len(pre_ids) + len(filler_lines[idx % 64]) <= desired_pre:
        pre_ids.extend(filler_lines[idx % 64])
        idx += 1
    # Top up with neutral tokens from next filler line so needle strictly straddles boundary_pos
    pad_needed = desired_pre - len(pre_ids)
    if pad_needed > 0:
        pad_toks = tok.encode(" " + "." * max(1, pad_needed) + "\n", add_special_tokens=False)
        # Use exact token count from filler line prefix + newline
        fl = filler_lines[idx % 64]
        nl = tok.encode("\n", add_special_tokens=False)
        if pad_needed > len(nl):
            pre_ids.extend(fl[: pad_needed - len(nl)] + nl)
        else:
            pre_ids.extend(nl[:pad_needed])
        idx += 1

    post_budget = budget - len(pre_ids)
    post_ids: list[int] = []
    while len(post_ids) + len(filler_lines[idx % 64]) <= post_budget:
        post_ids.extend(filler_lines[idx % 64])
        idx += 1

    input_ids = hdr_ids + pre_ids + ndl_ids + post_ids + ftr_ids
    needle_pos = len(hdr_ids) + len(pre_ids)
    actual_depth = 100.0 * needle_pos / len(input_ids)
    pk_toks = tok.encode(passkey, add_special_tokens=False)
    actual_split_w = (len(input_ids) + 68) // 69
    s0 = needle_pos // actual_split_w
    s1 = (needle_pos + len(ndl_ids) - 1) // actual_split_w

    assert len(input_ids) + 48 <= ctx, f"{case_id}: {len(input_ids)} exceeds ctx {ctx}"
    return {
        "id": case_id,
        "tier": tier,
        "ctx": ctx,
        "chunk": 512 if ctx > 131072 else 1024,
        "depth_pct": round(actual_depth, 2),
        "requested_depth_pct": depth_pct,
        "prompt_tokens": len(input_ids),
        "needle_token_pos": needle_pos,
        "needle_token_end": needle_pos + len(ndl_ids),
        "split_width_69": actual_split_w,
        "straddles_split_idx": s0 if s0 != s1 else -1,
        "passkey": passkey,
        "passkey_token_ids": pk_toks,
        "max_new_tokens": 32,
        "input_ids": input_ids,
    }


def main() -> int:
    model_dir = Path("models/Nemotron-Labs-Cascade-3-30B-A3B")
    tok = AutoTokenizer.from_pretrained(model_dir)

    bench_dir = BENCH_PROMPTS_DIR
    for label in ("4k", "32k", "128k", "256k"):
        p = bench_dir / f"prompt_{label}.bin"
        assert p.is_file(), f"Missing {p}"
        n = p.stat().st_size // 4
        print(f"[check] {p.name}: {n:,d} tokens")

    out_dir = WORK_ROOT / "phase3_gate3"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build mixed code/reasoning 8k & 16k prompt bins + soak manifest for 30-min soak at --ctx 131072
    golden = json.loads(Path("tests/golden_prompts.json").read_text())
    code_ids: list[int] = []
    reason_ids: list[int] = []
    for p in golden["prompts"]:
        if p["category"] in ("code", "terminal"):
            code_ids.extend(p["input_ids"])
        else:
            reason_ids.extend(p["input_ids"])
    # Repeat deterministically to build 8,192-tok code prompt and 16,384-tok reasoning prompt
    p8k_code = (code_ids * ((8192 // len(code_ids)) + 2))[:8192]
    p16k_reason = (reason_ids * ((16384 // len(reason_ids)) + 2))[:16384]
    np.asarray(p8k_code, dtype=np.int32).tofile(out_dir / "soak_8k_code.bin")
    np.asarray(p16k_reason, dtype=np.int32).tofile(out_dir / "soak_16k_reason.bin")

    # Episode schedule:
    #   Cycle runs ~670s (~11.2 min):
    #     8k_code (12s pf + 25s dec) -> 32k_long (60s pf + 26s dec) -> 16k_reason (25s pf + 25s dec) -> 124k_headline (445s pf + 58s dec, reaches 128,096!)
    #   Cycle 1: 8k + 32k + 16k decode inside [0m, 4m], 124k+4096 reaches 128,096 at ~11m.
    #   Cycle 2: 8k + 32k + 16k + 124k+4096 reaches 128,096 at ~22m.
    #   Cycle 3: 8k + 32k + 16k decode inside [22m, 25.5m] -> 124k+4096 finishes at ~33.5m (>= 1,800s!)
    #   Plus to guarantee rich decode samples inside [25m, 30m] at equivalent 8k/16k/32k KV depths,
    #   put TWO short/medium bursts around the 124k episodes!
    soak_manifest = {
        "description": "Gate 3 §4.4 continuous 30-min soak at --ctx 131072 (bg=0 finalized defaults, cache preserved across reset_state(false))",
        "episodes": [
            {"id": "ep_8k_code",      "prompt_bin": str(out_dir / "soak_8k_code.bin"),      "max_prompt_tokens": 8192,   "gen_tokens": 2048},
            {"id": "ep_32k_long",     "prompt_bin": str(bench_dir / "prompt_32k.bin"),      "max_prompt_tokens": 32251,  "gen_tokens": 4096},
            {"id": "ep_16k_reason",   "prompt_bin": str(out_dir / "soak_16k_reason.bin"),   "max_prompt_tokens": 16384,  "gen_tokens": 4096},
            {"id": "ep_124k_head",    "prompt_bin": str(bench_dir / "prompt_128k.bin"),     "max_prompt_tokens": 124000, "gen_tokens": 4096},
            {"id": "ep_8k_code_b",    "prompt_bin": str(out_dir / "soak_8k_code.bin"),      "max_prompt_tokens": 8192,   "gen_tokens": 2048},
            {"id": "ep_32k_long_b",   "prompt_bin": str(bench_dir / "prompt_32k.bin"),      "max_prompt_tokens": 32251,  "gen_tokens": 4096},
            {"id": "ep_16k_reason_b", "prompt_bin": str(out_dir / "soak_16k_reason.bin"),   "max_prompt_tokens": 16384,  "gen_tokens": 4096},
            {"id": "ep_124k_head_b",  "prompt_bin": str(bench_dir / "prompt_128k.bin"),     "max_prompt_tokens": 124000, "gen_tokens": 4096},
            {"id": "ep_8k_code_c",    "prompt_bin": str(out_dir / "soak_8k_code.bin"),      "max_prompt_tokens": 8192,   "gen_tokens": 2048},
            {"id": "ep_32k_long_c",   "prompt_bin": str(bench_dir / "prompt_32k.bin"),      "max_prompt_tokens": 32251,  "gen_tokens": 4096},
            {"id": "ep_16k_reason_c", "prompt_bin": str(out_dir / "soak_16k_reason.bin"),   "max_prompt_tokens": 16384,  "gen_tokens": 4096},
            {"id": "ep_32k_long_d",   "prompt_bin": str(bench_dir / "prompt_32k.bin"),      "max_prompt_tokens": 32251,  "gen_tokens": 4096},
        ],
    }
    (out_dir / "soak_manifest.json").write_text(json.dumps(soak_manifest, indent=2) + "\n")
    print(f"[prep] Wrote {out_dir / 'soak_manifest.json'} ({len(soak_manifest['episodes'])} episodes)")

    # 2. Build 10 multi-split 6-char alphanumeric passkey needle retrieval cases (Gate 3 §4.5 K2)
    specs = [
        ("k2_32k_10",  "32k",  32768,  32000,  10.0, "K7M9Q2"),
        ("k2_32k_50",  "32k",  32768,  32000,  50.0, "R4X8T5"),
        ("k2_32k_90",  "32k",  32768,  32000,  90.0, "V2N6W9"),
        ("k2_32k_99",  "32k",  32768,  32000,  99.0, "P8D3J7"),
        ("k2_128k_10", "128k", 131072, 128000, 10.0, "H5B9C4"),
        ("k2_128k_50", "128k", 131072, 128000, 50.0, "Z3L7F2"),
        ("k2_128k_90", "128k", 131072, 128000, 90.0, "M6G4Y8"),
        ("k2_128k_99", "128k", 131072, 128000, 99.0, "T9W2K5"),
        ("k2_256k_25", "256k", 262144, 256000, 25.0, "N4Q8R6"),
        ("k2_256k_75", "256k", 262144, 256000, 75.0, "D7J3X9"),
    ]
    cases = []
    for cid, tier, ctx, target_tok, depth, pk in specs:
        c = build_needle_case(tok, cid, tier, ctx, target_tok, depth, pk)
        print(
            f"[needle] {cid:10s}: tier={tier:4s} toks={c['prompt_tokens']:6d} "
            f"pos={c['needle_token_pos']:6d}..{c['needle_token_end']:6d} "
            f"({c['depth_pct']:5.2f}%, straddle_split={c['straddles_split_idx']:2d}) passkey={pk} pk_toks={c['passkey_token_ids']}"
        )
        cases.append(c)

    (out_dir / "needle_spec.json").write_text(json.dumps({"cases": cases}) + "\n")
    print(f"[prep] Wrote {out_dir / 'needle_spec.json'} ({len(cases)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
