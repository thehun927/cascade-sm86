#!/usr/bin/env python3
"""Phase 0 Step 4: CPU/mmap BF16 golden reference & Phase 2 micro-oracle generator.

Design (honoring Amendments A2 and A3):
  - Uses transformers>=5.15 native NemotronHForCausalLM (trust_remote_code=False)
    because the checkpoint's bundled modeling_nemotron_h.py crashes on CPU and has
    broken KV-cache / SDPA / cache-device handling.
  - Forces BF16 weights explicitly (bypassing config.json's stale "dtype": "float32"
    field that would otherwise upcast the 63 GB checkpoint to 126 GB FP32).
  - Keeps only the ~4.12 GiB non-expert core resident in RAM (native BF16 + FP32
    router weights/biases) and backs all 2,944 routed experts (~54.7 GiB BF16) with
    zero-copy read-only safetensors mmap handles (MmapNemotronHExperts), evaluating
    ONLY active top-k experts per step. Total anonymous RAM stays ~5 GiB with zero
    swap risk on KING's 61 GiB RAM.
  - Includes a mandatory bit-exact synthetic self-test comparing MmapNemotronHExperts
    against upstream NemotronHForCausalLM.from_pretrained.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer, DynamicCache, NemotronHConfig, NemotronHForCausalLM
from transformers.activations import ACT2FN


# Scratch directories for prompts and raw run outputs: repo-relative by
# default (<repo>/work/...), overridable via SLUICE_WORK_DIR /
# SLUICE_BENCH_PROMPTS_DIR / SLUICE_PHASE1_PROMPTS_DIR (docs/DEVELOPMENT.md).
WORK_ROOT = Path(os.environ.get("SLUICE_WORK_DIR", Path(__file__).resolve().parents[1] / "work"))


def read_proc_mem_mib() -> dict[str, float]:
    out: dict[str, float] = {}
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            for key in ("VmRSS", "RssAnon", "RssFile", "VmSwap"):
                if line.startswith(key + ":"):
                    out[key] = round(int(line.split(":", 1)[1].strip().split()[0]) / 1024.0, 2)
    return out


class MmapNemotronHExperts(nn.Module):
    """Drop-in zero-copy mmap replacement for transformers.models.nemotron_h.NemotronHExperts.

    Mathematically bit-identical to NemotronHExperts.forward (same op order, same
    dtypes, same active-expert-only dispatch), while reading each active expert's
    2D up_proj / down_proj tensor directly from safetensors mmap without stacking
    all 128 experts into anonymous RAM.
    """

    def __init__(
        self,
        config: NemotronHConfig,
        layer_idx: int,
        shard_handles: dict[str, Any],
        weight_map: dict[str, str],
        key_prefix: str = "backbone",
    ):
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.layer_idx = layer_idx
        self.shard_handles = shard_handles
        self.act_fn = ACT2FN[config.mlp_hidden_act]
        self.up_loc: list[tuple[str, str]] = []
        self.down_loc: list[tuple[str, str]] = []
        for e in range(self.num_experts):
            up_k = f"{key_prefix}.layers.{layer_idx}.mixer.experts.{e}.up_proj.weight"
            dn_k = f"{key_prefix}.layers.{layer_idx}.mixer.experts.{e}.down_proj.weight"
            self.up_loc.append((weight_map[up_k], up_k))
            self.down_loc.append((weight_map[dn_k], dn_k))

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx_t in expert_hit:
            expert_idx = int(expert_idx_t[0].item())
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            up_shard, up_k = self.up_loc[expert_idx]
            dn_shard, dn_k = self.down_loc[expert_idx]
            w_up = self.shard_handles[up_shard].get_tensor(up_k)
            w_dn = self.shard_handles[dn_shard].get_tensor(dn_k)
            gate = F.linear(current_state, w_up)
            current_hidden_states = self.act_fn(gate)
            current_hidden_states = F.linear(current_hidden_states, w_dn)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

        return final_hidden_states


def load_mmap_model(
    model_dir: Path,
    num_threads: int = 8,
    attn_implementation: str = "sdpa",
) -> tuple[NemotronHForCausalLM, dict[str, Any]]:
    """Load NemotronHForCausalLM with resident BF16 core + zero-copy mmap routed experts."""
    torch.set_num_threads(num_threads)

    t0 = time.perf_counter()
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=False)
    # CRITICAL: override stale "dtype": "float32" in config.json!
    cfg.dtype = torch.bfloat16
    cfg._attn_implementation = attn_implementation

    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.exists():
        weight_map: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
    else:
        single = "model.safetensors"
        with safe_open(model_dir / single, framework="pt", device="cpu") as f:
            weight_map = {k: single for k in f.keys()}

    shards = sorted(set(weight_map.values()))
    shard_handles = {s: safe_open(model_dir / s, framework="pt", device="cpu") for s in shards}

    # Build full module tree on meta device (0 bytes RAM)
    with torch.device("meta"):
        model = NemotronHForCausalLM(cfg)

    # Swap every MoE layer's 3D NemotronHExperts for zero-copy MmapNemotronHExperts
    key_prefix = "backbone" if any(k.startswith("backbone.") for k in weight_map) else "model"
    moe_layers = 0
    for layer_idx, layer in enumerate(model.model.layers):
        if layer.block_type == "moe":
            layer.mixer.experts = MmapNemotronHExperts(
                cfg, layer_idx, shard_handles, weight_map, key_prefix=key_prefix
            )
            moe_layers += 1

    # Load all non-expert core weights into resident CPU RAM with exact dtypes
    core_state: dict[str, torch.Tensor] = {}
    fp32_strict_suffixes = ("e_score_correction_bias", "gate.weight")
    loaded_expert_keys = 0
    for ckpt_key, shard_name in weight_map.items():
        if ".mixer.experts." in ckpt_key:
            loaded_expert_keys += 1
            continue
        model_key = ckpt_key.replace("backbone.", "model.", 1) if ckpt_key.startswith("backbone.") else ckpt_key
        t = shard_handles[shard_name].get_tensor(ckpt_key)
        if any(model_key.endswith(suf) for suf in fp32_strict_suffixes):
            t = t.to(dtype=torch.float32).clone()
        else:
            t = t.to(dtype=torch.bfloat16).clone()
        core_state[model_key] = t

    missing, unexpected = model.load_state_dict(core_state, strict=False, assign=True)
    # Only expert parameters would be absent if not replaced; since replaced, missing must be empty!
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={missing[:10]} ({len(missing)}), unexpected={unexpected[:10]} ({len(unexpected)})")

    # Verify zero meta tensors remain
    meta_left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    if meta_left:
        raise RuntimeError(f"Meta tensors left after load: {meta_left[:10]}")

    model.eval()
    # Keep handles alive on the model object
    model._mmap_shard_handles = shard_handles  # type: ignore[attr-defined]
    load_s = time.perf_counter() - t0
    info = {
        "load_seconds": round(load_s, 3),
        "core_tensors_loaded": len(core_state),
        "expert_tensors_mmapped": loaded_expert_keys,
        "moe_layers_swapped": moe_layers,
        "num_threads": num_threads,
        "attn_implementation": attn_implementation,
        "mem_after_load_mib": read_proc_mem_mib(),
    }
    return model, info


def run_self_test() -> dict[str, Any]:
    """Verify MmapNemotronHExperts is bit-identical to upstream NemotronHForCausalLM.from_pretrained."""
    test_dir = WORK_ROOT / "nemotron_h_selftest"
    test_dir.mkdir(parents=True, exist_ok=True)

    cfg = NemotronHConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=64,
        hybrid_override_pattern="MEM*E",
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        mamba_num_heads=4,
        mamba_head_dim=32,
        ssm_state_size=16,
        n_groups=2,
        conv_kernel=4,
        chunk_size=16,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        moe_shared_expert_intermediate_size=128,
        routed_scaling_factor=2.5,
        norm_topk_prob=True,
        mamba_ssm_cache_dtype="float32",
        tie_word_embeddings=False,
    )
    torch.manual_seed(42)
    ref_init = NemotronHForCausalLM(cfg).to(torch.bfloat16)

    # Export in exact Cascade-3 checkpoint layout: backbone.* + 2D experts + F32 e_score_correction_bias + BF16 gate.weight
    ckpt_tensors: dict[str, torch.Tensor] = {}
    for k, v in ref_init.state_dict().items():
        if ".mixer.experts.up_proj" in k:
            base = k.replace("model.", "backbone.", 1).replace(".up_proj", "")
            for e in range(cfg.n_routed_experts):
                ckpt_tensors[f"{base}.{e}.up_proj.weight"] = v[e].to(torch.bfloat16).contiguous()
        elif ".mixer.experts.down_proj" in k:
            base = k.replace("model.", "backbone.", 1).replace(".down_proj", "")
            for e in range(cfg.n_routed_experts):
                ckpt_tensors[f"{base}.{e}.down_proj.weight"] = v[e].to(torch.bfloat16).contiguous()
        else:
            bk = k.replace("model.", "backbone.", 1) if k.startswith("model.") else k
            if bk.endswith("e_score_correction_bias"):
                ckpt_tensors[bk] = v.to(torch.float32).contiguous()
            else:
                ckpt_tensors[bk] = v.to(torch.bfloat16).contiguous()

    save_file(ckpt_tensors, test_dir / "model.safetensors")
    # Save config with Cascade-3's exact dtype trap ("dtype": "float32" + "torch_dtype": "bfloat16")
    cfg_dict = cfg.to_dict()
    cfg_dict["hybrid_override_pattern"] = "MEM*E"
    cfg_dict["dtype"] = "float32"
    cfg_dict["torch_dtype"] = "bfloat16"
    cfg_dict.pop("layers_block_type", None)
    (test_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2))

    # Load (a) standard HF from_pretrained (eager experts = NemotronHExperts.forward) and (b) our load_mmap_model
    torch.set_num_threads(4)
    hf_model = NemotronHForCausalLM.from_pretrained(
        test_dir, dtype=torch.bfloat16, attn_implementation="sdpa", experts_implementation="eager"
    )
    hf_model.eval()
    mmap_model, load_info = load_mmap_model(test_dir, num_threads=4, attn_implementation="sdpa")

    torch.manual_seed(123)
    prompt = torch.randint(0, 256, (1, 50))
    with torch.inference_mode():
        c_hf = DynamicCache(config=hf_model.config)
        out_hf = hf_model(prompt, cache=c_hf, use_cache=True, logits_to_keep=0)
        c_mm = DynamicCache(config=mmap_model.config)
        out_mm = mmap_model(prompt, cache=c_mm, use_cache=True, logits_to_keep=0)

        prefill_max_diff = float((out_hf.logits - out_mm.logits).abs().max().item())

        hf_toks = [int(out_hf.logits[0, -1].argmax().item())]
        mm_toks = [int(out_mm.logits[0, -1].argmax().item())]
        decode_max_diff = 0.0
        for _ in range(7):
            oh = hf_model(torch.tensor([[hf_toks[-1]]]), cache=c_hf, use_cache=True, logits_to_keep=1)
            om = mmap_model(torch.tensor([[mm_toks[-1]]]), cache=c_mm, use_cache=True, logits_to_keep=1)
            decode_max_diff = max(decode_max_diff, float((oh.logits - om.logits).abs().max().item()))
            hf_toks.append(int(oh.logits[0, -1].argmax().item()))
            mm_toks.append(int(om.logits[0, -1].argmax().item()))

    res = {
        "prefill_max_abs_diff": prefill_max_diff,
        "decode_max_abs_diff": decode_max_diff,
        "hf_tokens": hf_toks,
        "mmap_tokens": mm_toks,
        "exact_match": prefill_max_diff == 0.0 and decode_max_diff == 0.0 and hf_toks == mm_toks,
    }
    print(f"[self-test] prefill_max_diff={prefill_max_diff}, decode_max_diff={decode_max_diff}, exact_match={res['exact_match']}")
    if not res["exact_match"]:
        raise AssertionError(f"Self-test FAILED: {res}")
    return res


def topk_logits_record(logits_1d: torch.Tensor, k: int = 64) -> dict[str, Any]:
    vals, idxs = torch.topk(logits_1d.float(), k=k)
    return {
        "token_ids": [int(i) for i in idxs.tolist()],
        "logits": [round(float(v), 6) for v in vals.tolist()],
    }


def greedy_generate_one(
    model: NemotronHForCausalLM,
    tok: Any,
    input_ids: list[int],
    max_new_tokens: int,
    eos_token_ids: list[int],
    compute_prompt_ppl: bool = True,
    record_step_top5: int = 16,
) -> dict[str, Any]:
    """Run deterministic greedy decoding + record logits, NLL/PPL, and detailed timings."""
    prompt_tensor = torch.tensor([input_ids], dtype=torch.long)
    cache = DynamicCache(config=model.config)
    logits_to_keep = 0 if compute_prompt_ppl else 1

    with torch.inference_mode():
        t_pf0 = time.perf_counter()
        out = model(prompt_tensor, cache=cache, use_cache=True, logits_to_keep=logits_to_keep)
        prefill_s = time.perf_counter() - t_pf0

        prompt_nll: float | None = None
        prompt_ppl: float | None = None
        if compute_prompt_ppl and len(input_ids) > 1:
            shift_logits = out.logits[0, :-1, :].float()
            shift_labels = prompt_tensor[0, 1:]
            loss = F.cross_entropy(shift_logits, shift_labels, reduction="mean")
            prompt_nll = float(loss.item())
            prompt_ppl = float(math.exp(prompt_nll))

        last_logits = out.logits[0, -1, :].float()
        prompt_last_top64 = topk_logits_record(last_logits, k=64)
        next_tok = int(last_logits.argmax().item())

        generated_ids: list[int] = [next_tok]
        step_top5: list[dict[str, Any]] = [topk_logits_record(last_logits, k=5)]
        step_latencies_s: list[float] = []

        stop_reason = "max_new_tokens"
        eos_hit: int | None = None
        if next_tok in eos_token_ids:
            stop_reason = "eos"
            eos_hit = next_tok

        t_dec0 = time.perf_counter()
        while len(generated_ids) < max_new_tokens and stop_reason != "eos":
            t_s0 = time.perf_counter()
            step_in = torch.tensor([[next_tok]], dtype=torch.long)
            step_out = model(step_in, cache=cache, use_cache=True, logits_to_keep=1)
            step_dt = time.perf_counter() - t_s0
            step_latencies_s.append(step_dt)

            step_logits = step_out.logits[0, -1, :].float()
            next_tok = int(step_logits.argmax().item())
            generated_ids.append(next_tok)
            if len(step_top5) < record_step_top5:
                step_top5.append(topk_logits_record(step_logits, k=5))
            if next_tok in eos_token_ids:
                stop_reason = "eos"
                eos_hit = next_tok
                break

        decode_s = time.perf_counter() - t_dec0

    # Release cache immediately
    del cache, out
    gc.collect()

    decoded_text = tok.decode(generated_ids, skip_special_tokens=False)
    decoded_text_clean = tok.decode(generated_ids, skip_special_tokens=True)
    n_decode_steps = len(step_latencies_s)
    decode_tok_s = (n_decode_steps / decode_s) if (n_decode_steps > 0 and decode_s > 0) else 0.0

    return {
        "prompt_tokens": len(input_ids),
        "max_new_tokens": max_new_tokens,
        "generated_tokens": len(generated_ids),
        "generated_ids": generated_ids,
        "decoded_text": decoded_text,
        "decoded_text_clean": decoded_text_clean,
        "stop_reason": stop_reason,
        "eos_token_hit": eos_hit,
        "prompt_mean_nll": round(prompt_nll, 6) if prompt_nll is not None else None,
        "prompt_ppl": round(prompt_ppl, 6) if prompt_ppl is not None else None,
        "prompt_last_top64": prompt_last_top64,
        "first_steps_top5": step_top5,
        "timing": {
            "prefill_s": round(prefill_s, 4),
            "prefill_tok_per_s": round(len(input_ids) / prefill_s, 3) if prefill_s > 0 else 0.0,
            "decode_steps": n_decode_steps,
            "decode_s": round(decode_s, 4),
            "decode_tok_per_s": round(decode_tok_s, 3),
            "decode_step_median_s": round(statistics.median(step_latencies_s), 4) if step_latencies_s else None,
            "decode_step_p90_s": round(sorted(step_latencies_s)[int(0.9 * (len(step_latencies_s) - 1))], 4)
            if step_latencies_s
            else None,
            "decode_step_latencies_s": [round(x, 4) for x in step_latencies_s[:32]],
        },
        "mem_after_mib": read_proc_mem_mib(),
    }


def run_micro_oracle(
    model: NemotronHForCausalLM,
    tok: Any,
    prompt_entry: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Capture per-layer intermediate activations (prefill + 1 cached decode step) for Phase 2 bring-up."""
    input_ids = prompt_entry["input_ids"]
    hook_layers = {
        0: "layer_00_mamba",
        1: "layer_01_moe",
        2: "layer_02_mamba",
        5: "layer_05_attention",
        6: "layer_06_moe",
        51: "layer_51_moe",
    }

    captured: dict[str, np.ndarray] = {}
    phase_tag = {"name": "prefill"}
    handles = []

    def save_tensor(name: str, t: torch.Tensor) -> None:
        captured[f"{phase_tag['name']}__{name}"] = t.detach().to(torch.float32).cpu().numpy()

    handles.append(model.model.embeddings.register_forward_hook(lambda _m, _i, o: save_tensor("embeddings", o)))
    handles.append(model.model.norm_f.register_forward_hook(lambda _m, _i, o: save_tensor("norm_f", o)))
    for lidx, label in hook_layers.items():
        layer_mod = model.model.layers[lidx]
        handles.append(layer_mod.register_forward_hook(lambda _m, _i, o, lbl=label: save_tensor(lbl, o)))
        if layer_mod.block_type == "moe":
            def make_gate_hook(lbl: str):
                def _hook(_m, _i, o):
                    r_logits, topk_w, topk_idx = o
                    save_tensor(f"{lbl}_router_logits", r_logits)
                    save_tensor(f"{lbl}_topk_weights", topk_w)
                    captured[f"{phase_tag['name']}__{lbl}_topk_indices"] = topk_idx.detach().to(torch.int32).cpu().numpy()
                return _hook
            handles.append(layer_mod.mixer.gate.register_forward_hook(make_gate_hook(label)))

    try:
        cache = DynamicCache(config=model.config)
        prompt_t = torch.tensor([input_ids], dtype=torch.long)
        with torch.inference_mode():
            phase_tag["name"] = "prefill"
            out_pf = model(prompt_t, cache=cache, use_cache=True, logits_to_keep=0)
            pf_logits = out_pf.logits[0, -1, :].float()
            save_tensor("last_logits", pf_logits)
            tok0 = int(pf_logits.argmax().item())

            # Also snapshot Mamba-2 layer 0 SSM & conv state after prefill!
            save_tensor("layer_00_mamba_ssm_state", cache.get_recurrent_state(0))
            save_tensor("layer_00_mamba_conv_state", cache.get_conv_state(0))
            # Snapshot Attention layer 5 KV cache after prefill!
            save_tensor("layer_05_attn_k_cache", cache.layers[5].keys)
            save_tensor("layer_05_attn_v_cache", cache.layers[5].values)

            phase_tag["name"] = "decode1"
            out_d1 = model(torch.tensor([[tok0]], dtype=torch.long), cache=cache, use_cache=True, logits_to_keep=1)
            d1_logits = out_d1.logits[0, -1, :].float()
            save_tensor("last_logits", d1_logits)
            tok1 = int(d1_logits.argmax().item())
            save_tensor("layer_00_mamba_ssm_state", cache.get_recurrent_state(0))
            save_tensor("layer_00_mamba_conv_state", cache.get_conv_state(0))
    finally:
        for h in handles:
            h.remove()

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "micro_oracle.npz"
    np.savez_compressed(npz_path, **captured)

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "prompt_id": prompt_entry["id"],
        "input_ids": input_ids,
        "prompt_text": prompt_entry["rendered_prompt"],
        "prefill_next_token_id": tok0,
        "prefill_next_token_str": tok.decode([tok0]),
        "decode1_next_token_id": tok1,
        "decode1_next_token_str": tok.decode([tok1]),
        "prefill_top10": topk_logits_record(pf_logits, k=10),
        "decode1_top10": topk_logits_record(d1_logits, k=10),
        "tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in sorted(captured.items())},
        "npz_path": str(npz_path),
        "npz_bytes": npz_path.stat().st_size,
    }
    (out_dir / "micro_oracle_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[oracle] Saved {len(captured)} tensors -> {npz_path} ({npz_path.stat().st_size / 1e6:.2f} MB)")
    print(f"[oracle] Next tokens: {tok0} ({tok.decode([tok0])!r}) -> {tok1} ({tok.decode([tok1])!r})")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 0 CPU/mmap BF16 golden reference generator")
    parser.add_argument("--model-dir", type=Path, default=Path("models/Nemotron-Labs-Cascade-3-30B-A3B"))
    parser.add_argument("--prompts-file", type=Path, default=Path("tests/golden_prompts.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("tests/golden_ref"))
    parser.add_argument("--mode", choices=["self-test", "smoke", "oracle", "full"], required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--prompt-ids", nargs="*", default=None, help="Optional subset of prompt IDs in full mode")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-self-test", action="store_true")
    args = parser.parse_args()

    self_test_res = None
    if args.mode == "self-test" or not args.skip_self_test:
        self_test_res = run_self_test()
        if args.mode == "self-test":
            return 0

    prompts_doc = json.loads(args.prompts_file.read_text())
    prompts_by_id = {p["id"]: p for p in prompts_doc["prompts"]}
    eos_ids = prompts_doc["eos_token_ids"]

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    print(f"[load] Loading Cascade-3 core (BF16) + mmap routed experts (threads={args.threads})...", flush=True)
    model, load_info = load_mmap_model(args.model_dir, num_threads=args.threads)
    print(f"[load] Ready in {load_info['load_seconds']}s | mem={load_info['mem_after_load_mib']}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "smoke":
        # 1) 16-token smoke test on raw_01_micro (cold-ish)
        p_micro = prompts_by_id["raw_01_micro"]
        print("[smoke] Running raw_01_micro (6 prompt tok, 16 decode tok)...", flush=True)
        r_micro = greedy_generate_one(model, tok, p_micro["input_ids"], max_new_tokens=16, eos_token_ids=eos_ids, compute_prompt_ppl=True)
        print(f"[smoke] raw_01_micro -> {r_micro['decoded_text']!r}", flush=True)
        print(f"[smoke] timing={r_micro['timing']} mem={r_micro['mem_after_mib']}", flush=True)

        # 2) Multi-chunk prefill + 16-token decode probe on raw_03_mamba_multichunk (210 tok > 128 chunk)
        p_mc = prompts_by_id["raw_03_mamba_multichunk"]
        print("[smoke] Running raw_03_mamba_multichunk (210 prompt tok, 16 decode tok)...", flush=True)
        r_mc = greedy_generate_one(model, tok, p_mc["input_ids"], max_new_tokens=16, eos_token_ids=eos_ids, compute_prompt_ppl=True)
        print(f"[smoke] raw_03_mamba_multichunk -> {r_mc['decoded_text']!r}", flush=True)
        print(f"[smoke] timing={r_mc['timing']} mem={r_mc['mem_after_mib']}", flush=True)

        # 3) Long-context 2.5k prefill timing probe on long_01_needle_2k (4 decode tokens just to time prefill + check needle)
        p_2k = prompts_by_id["long_01_needle_2k"]
        print("[smoke] Running long_01_needle_2k (2466 prompt tok, 16 decode tok)...", flush=True)
        r_2k = greedy_generate_one(model, tok, p_2k["input_ids"], max_new_tokens=16, eos_token_ids=eos_ids, compute_prompt_ppl=False)
        print(f"[smoke] long_01_needle_2k -> {r_2k['decoded_text']!r}", flush=True)
        print(f"[smoke] timing={r_2k['timing']} mem={r_2k['mem_after_mib']}", flush=True)

        smoke_report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "self_test": self_test_res,
            "load_info": load_info,
            "probes": {
                "raw_01_micro": r_micro,
                "raw_03_mamba_multichunk": r_mc,
                "long_01_needle_2k": r_2k,
            },
        }
        (args.out_dir / "smoke_report.json").write_text(json.dumps(smoke_report, indent=2) + "\n")
        print(f"[smoke] Wrote {args.out_dir / 'smoke_report.json'}", flush=True)
        return 0

    if args.mode == "oracle":
        p_micro = prompts_by_id["raw_01_micro"]
        run_micro_oracle(model, tok, p_micro, args.out_dir)
        return 0

    if args.mode == "full":
        selected = prompts_doc["prompts"]
        if args.prompt_ids:
            wanted = set(args.prompt_ids)
            selected = [p for p in selected if p["id"] in wanted]

        t_all0 = time.perf_counter()
        results_index = []
        for idx, p in enumerate(selected, 1):
            pid = p["id"]
            out_file = args.out_dir / f"{pid}.json"
            max_new = p.get("max_new_tokens")
            if max_new is None:
                raise ValueError(f"Prompt {pid} has max_new_tokens=None; finalize lengths in tests/golden_prompts.json first (Amendment A2).")

            if out_file.exists() and not args.overwrite:
                prev = json.loads(out_file.read_text())
                if prev.get("max_new_tokens") == max_new and prev.get("prompt_tokens") == p["prompt_tokens"]:
                    print(f"[{idx:02d}/{len(selected):02d}] {pid}: SKIP (already exists, gen={prev['generated_tokens']} tok)", flush=True)
                    results_index.append(prev)
                    continue

            compute_ppl = p["prompt_tokens"] <= 512
            print(
                f"[{idx:02d}/{len(selected):02d}] {pid} (prompt={p['prompt_tokens']} tok, max_new={max_new}, ppl={compute_ppl})...",
                flush=True,
            )
            res = greedy_generate_one(
                model,
                tok,
                p["input_ids"],
                max_new_tokens=max_new,
                eos_token_ids=eos_ids,
                compute_prompt_ppl=compute_ppl,
            )
            full_rec = {
                "schema_version": 1,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "model_id": prompts_doc["model_id"],
                "model_revision": prompts_doc["model_revision"],
                "reference_engine": f"transformers=={__import__('transformers').__version__} torch=={torch.__version__} cpu_bf16_mmap",
                "id": pid,
                "category": p["category"],
                "mode": p["mode"],
                "enable_thinking": p.get("enable_thinking"),
                "input_ids": p["input_ids"],
                **res,
            }
            out_file.write_text(json.dumps(full_rec, indent=2) + "\n")
            results_index.append(full_rec)
            print(
                f"    done: gen={res['generated_tokens']} tok ({res['stop_reason']}), "
                f"pf={res['timing']['prefill_s']}s, dec={res['timing']['decode_s']}s "
                f"({res['timing']['decode_tok_per_s']} tok/s), ppl={res['prompt_ppl']}, "
                f"anon={res['mem_after_mib'].get('RssAnon')}MiB file={res['mem_after_mib'].get('RssFile')}MiB",
                flush=True,
            )

        # Write/refresh summary across all existing prompt files in tests/golden_ref/
        summary_entries = []
        for p in prompts_doc["prompts"]:
            f = args.out_dir / f"{p['id']}.json"
            if f.exists():
                r = json.loads(f.read_text())
                summary_entries.append(
                    {
                        "id": r["id"],
                        "category": r["category"],
                        "prompt_tokens": r["prompt_tokens"],
                        "max_new_tokens": r["max_new_tokens"],
                        "generated_tokens": r["generated_tokens"],
                        "stop_reason": r["stop_reason"],
                        "eos_token_hit": r["eos_token_hit"],
                        "prompt_ppl": r["prompt_ppl"],
                        "prefill_s": r["timing"]["prefill_s"],
                        "decode_s": r["timing"]["decode_s"],
                        "decode_tok_per_s": r["timing"]["decode_tok_per_s"],
                        "preview": r["decoded_text_clean"][:120],
                    }
                )
        summary = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model_id": prompts_doc["model_id"],
            "model_revision": prompts_doc["model_revision"],
            "self_test": self_test_res,
            "load_info": load_info,
            "total_prompts_completed": len(summary_entries),
            "total_prompts_in_suite": len(prompts_doc["prompts"]),
            "run_wall_s": round(time.perf_counter() - t_all0, 2),
            "entries": summary_entries,
        }
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"[full] Completed {len(summary_entries)}/{len(prompts_doc['prompts'])} prompts in {summary['run_wall_s']}s", flush=True)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
