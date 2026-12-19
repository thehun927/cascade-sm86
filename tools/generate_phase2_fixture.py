#!/usr/bin/env python3
"""Generate read-only Phase 2 bring-up input fixture (tests/phase2_layer_inputs.npz).

Leaves frozen tests/golden_ref/ 100% untouched.
Captures exact prefill + decode1 inputs/outputs on raw_01_micro for:
  - All 6 Attention layers' inputs (layers 4, 11, 18, 25, 32, 41) & outputs (5, 12, 19, 26, 33, 42)
  - Layer 5 Attention decode1 K/V cache (prefill K/V cache is already in micro_oracle.npz)
  - Layer 50 Mamba output (input to Layer 51 MoE)
  - Un-aliased prefill__layer_00_mamba_ssm_state (copied before decode1 overwrites it)

Hard anchor assertion: verifies 0.0 bit-exact match on EVERY overlapping tensor
against frozen tests/golden_ref/micro_oracle.npz before writing the fixture.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path("tools").resolve()))
from generate_golden_ref import load_mmap_model  # type: ignore


def main() -> int:
    model_dir = Path("models/Nemotron-Labs-Cascade-3-30B-A3B")
    frozen = np.load("tests/golden_ref/micro_oracle.npz")
    meta = json.loads(Path("tests/golden_ref/micro_oracle_meta.json").read_text())
    out_path = Path("tests/phase2_layer_inputs.npz")

    model, info = load_mmap_model(model_dir, num_threads=8, attn_implementation="sdpa")
    print(f"[fixture] Loaded reference mmap model in {info['load_seconds']}s", flush=True)

    attn_layers = [5, 12, 19, 26, 33, 42]
    attn_inputs = [l - 1 for l in attn_layers]  # [4, 11, 18, 25, 32, 41]
    extra_layers = [0, 1, 2, 6, 50, 51]
    hook_indices = sorted(set(attn_layers + attn_inputs + extra_layers))

    captured: dict[str, np.ndarray] = {}
    phase_tag = {"name": "prefill"}
    handles = []

    def save_copy(name: str, t: torch.Tensor) -> None:
        # CRITICAL: .copy() prevents aliasing on CPU FP32 cache tensors!
        captured[f"{phase_tag['name']}__{name}"] = t.detach().to(torch.float32).cpu().numpy().copy()

    for lidx in hook_indices:
        btype = model.model.layers[lidx].block_type
        short = {"linear_attention": "mamba", "moe": "moe", "full_attention": "attention"}[btype]
        label = f"layer_{lidx:02d}_{short}"
        handles.append(
            model.model.layers[lidx].register_forward_hook(
                lambda _m, _i, o, lbl=label: save_copy(lbl, o)
            )
        )

    try:
        cache = DynamicCache(config=model.config)
        prompt_t = torch.tensor([meta["input_ids"]], dtype=torch.long)
        with torch.inference_mode():
            phase_tag["name"] = "prefill"
            out_pf = model(prompt_t, cache=cache, use_cache=True, logits_to_keep=0)
            pf_logits = out_pf.logits[0, -1, :].float()
            save_copy("last_logits", pf_logits)
            tok0 = int(pf_logits.argmax().item())
            assert tok0 == meta["prefill_next_token_id"], f"tok0 mismatch: {tok0}"

            # Un-aliased prefill layer 0 SSM state + conv state
            save_copy("layer_00_mamba_ssm_state_true", cache.get_recurrent_state(0))
            save_copy("layer_00_mamba_conv_state", cache.get_conv_state(0))
            for al in attn_layers:
                save_copy(f"layer_{al:02d}_attn_k_cache", cache.layers[al].keys)
                save_copy(f"layer_{al:02d}_attn_v_cache", cache.layers[al].values)

            phase_tag["name"] = "decode1"
            out_d1 = model(torch.tensor([[tok0]], dtype=torch.long), cache=cache, use_cache=True, logits_to_keep=1)
            d1_logits = out_d1.logits[0, -1, :].float()
            save_copy("last_logits", d1_logits)
            tok1 = int(d1_logits.argmax().item())
            assert tok1 == meta["decode1_next_token_id"], f"tok1 mismatch: {tok1}"

            save_copy("layer_00_mamba_ssm_state", cache.get_recurrent_state(0))
            save_copy("layer_00_mamba_conv_state", cache.get_conv_state(0))
            for al in attn_layers:
                save_copy(f"layer_{al:02d}_attn_k_cache", cache.layers[al].keys)
                save_copy(f"layer_{al:02d}_attn_v_cache", cache.layers[al].values)
    finally:
        for h in handles:
            h.remove()

    # Anchor assertions: EVERY overlapping non-aliased tensor must match frozen micro_oracle.npz to 0.0!
    anchor_keys = [
        "prefill__layer_00_mamba",
        "prefill__layer_00_mamba_conv_state",
        "prefill__layer_01_moe",
        "prefill__layer_02_mamba",
        "prefill__layer_05_attention",
        "prefill__layer_05_attn_k_cache",
        "prefill__layer_05_attn_v_cache",
        "prefill__layer_06_moe",
        "prefill__layer_51_moe",
        "prefill__last_logits",
        "decode1__layer_00_mamba",
        "decode1__layer_00_mamba_conv_state",
        "decode1__layer_00_mamba_ssm_state",
        "decode1__layer_01_moe",
        "decode1__layer_02_mamba",
        "decode1__layer_05_attention",
        "decode1__layer_06_moe",
        "decode1__layer_51_moe",
        "decode1__last_logits",
    ]
    print("[fixture] Anchor check vs frozen tests/golden_ref/micro_oracle.npz:")
    for k in anchor_keys:
        diff = float(np.abs(captured[k] - frozen[k]).max())
        print(f"  anchor {k:36s} max_abs_diff = {diff:.6e}")
        assert diff == 0.0, f"ANCHOR FAILED on {k}: max_abs_diff={diff}"

    # Verify true prefill SSM state is indeed DIFFERENT from decode1 SSM state!
    ssm_diff = float(np.abs(captured["prefill__layer_00_mamba_ssm_state_true"] - captured["decode1__layer_00_mamba_ssm_state"]).max())
    print(f"[fixture] True prefill vs decode1 layer_00 ssm_state max_abs_diff = {ssm_diff:.4f}")
    assert ssm_diff > 1.0

    # Save only the supplementary tensors not in frozen micro_oracle.npz (keeps fixture compact!)
    to_save: dict[str, np.ndarray] = {}
    for k, v in sorted(captured.items()):
        if k not in frozen.files:
            to_save[k] = v

    np.savez_compressed(out_path, **to_save)
    print(f"[fixture] Wrote {len(to_save)} supplementary tensors -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
