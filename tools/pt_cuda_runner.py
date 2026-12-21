#!/usr/bin/env python3
"""Official transformers==5.27.1 NemotronHForCausalLM CUDA control runner for Phase 2 diagnostics.

Keeps the 355 non-expert core tensors (~4.12 GiB BF16 + FP32 routers) permanently resident
in RTX 3070 VRAM and streams ONLY the active top-6 BF16 routed experts per MoE layer from
zero-copy safetensors mmap to CUDA inside CudaMmapNemotronHExperts.

Includes a mandatory synthetic CUDA self-test verifying 0.0 bit-exact identity against
upstream NemotronHForCausalLM.from_pretrained(...).cuda().
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, DynamicCache, NemotronHConfig, NemotronHForCausalLM
from transformers.activations import ACT2FN


# Scratch directories for prompts and raw run outputs: repo-relative by
# default (<repo>/work/...), overridable via SLUICE_WORK_DIR /
# SLUICE_BENCH_PROMPTS_DIR / SLUICE_PHASE1_PROMPTS_DIR (docs/DEVELOPMENT.md).
import os

WORK_ROOT = Path(os.environ.get("SLUICE_WORK_DIR", Path(__file__).resolve().parents[1] / "work"))


class CudaMmapNemotronHExperts(nn.Module):
    """Exact CUDA equivalent of transformers NemotronHExperts.forward using mmap expert streaming."""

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
        dev = hidden_states.device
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
            w_up = self.shard_handles[up_shard].get_tensor(up_k).to(device=dev, non_blocking=False)
            w_dn = self.shard_handles[dn_shard].get_tensor(dn_k).to(device=dev, non_blocking=False)
            gate = F.linear(current_state, w_up)
            current_hidden_states = self.act_fn(gate)
            current_hidden_states = F.linear(current_hidden_states, w_dn)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

        return final_hidden_states


def load_cuda_mmap_model(
    model_dir: Path,
    attn_implementation: str = "sdpa",
    allow_bf16_rpr: bool = True,
) -> tuple[NemotronHForCausalLM, dict[str, Any]]:
    """Load official transformers NemotronHForCausalLM with BF16 core on CUDA + mmap experts."""
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = allow_bf16_rpr
    dev = torch.device("cuda")

    t0 = time.perf_counter()
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=False)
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

    with torch.device("meta"):
        model = NemotronHForCausalLM(cfg)

    key_prefix = "backbone" if any(k.startswith("backbone.") for k in weight_map) else "model"
    moe_layers = 0
    for layer_idx, layer in enumerate(model.model.layers):
        if layer.block_type == "moe":
            layer.mixer.experts = CudaMmapNemotronHExperts(
                cfg, layer_idx, shard_handles, weight_map, key_prefix=key_prefix
            )
            moe_layers += 1

    core_state: dict[str, torch.Tensor] = {}
    fp32_strict_suffixes = ("e_score_correction_bias", "gate.weight")
    expert_count = 0
    for ckpt_key, shard_name in weight_map.items():
        if ".mixer.experts." in ckpt_key:
            expert_count += 1
            continue
        model_key = ckpt_key.replace("backbone.", "model.", 1) if ckpt_key.startswith("backbone.") else ckpt_key
        t = shard_handles[shard_name].get_tensor(ckpt_key)
        if any(model_key.endswith(suf) for suf in fp32_strict_suffixes):
            t = t.to(device=dev, dtype=torch.float32).clone()
        else:
            t = t.to(device=dev, dtype=torch.bfloat16).clone()
        core_state[model_key] = t

    missing, unexpected = model.load_state_dict(core_state, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={missing[:5]} ({len(missing)}), unexpected={unexpected[:5]} ({len(unexpected)})")

    meta_left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    if meta_left:
        raise RuntimeError(f"Meta tensors left after load: {meta_left[:5]}")

    model.eval()
    model._mmap_shard_handles = shard_handles  # type: ignore[attr-defined]
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    free_b, total_b = torch.cuda.mem_get_info()
    info = {
        "load_seconds": round(load_s, 3),
        "core_tensors_cuda": len(core_state),
        "expert_tensors_mmapped": expert_count,
        "moe_layers_swapped": moe_layers,
        "allow_bf16_rpr": allow_bf16_rpr,
        "attn_implementation": attn_implementation,
        "vram_free_mib": round(free_b / (1024**2), 1),
        "vram_total_mib": round(total_b / (1024**2), 1),
    }
    return model, info


def run_cuda_self_test() -> dict[str, Any]:
    """Verify CudaMmapNemotronHExperts is 0.0 bit-identical to upstream NemotronHForCausalLM on CUDA."""
    test_dir = WORK_ROOT / "nemotron_h_cuda_selftest"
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
            ckpt_tensors[bk] = v.to(torch.float32 if bk.endswith("e_score_correction_bias") else torch.bfloat16).contiguous()

    save_file(ckpt_tensors, test_dir / "model.safetensors")
    cfg_dict = cfg.to_dict()
    cfg_dict["hybrid_override_pattern"] = "MEM*E"
    cfg_dict["dtype"] = "float32"
    cfg_dict["torch_dtype"] = "bfloat16"
    cfg_dict.pop("layers_block_type", None)
    (test_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2))

    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    hf_model = NemotronHForCausalLM.from_pretrained(
        test_dir, dtype=torch.bfloat16, attn_implementation="sdpa", experts_implementation="eager"
    ).cuda().eval()
    mmap_model, _ = load_cuda_mmap_model(test_dir, attn_implementation="sdpa", allow_bf16_rpr=True)

    torch.manual_seed(123)
    prompt = torch.randint(0, 256, (1, 50), device="cuda")
    with torch.inference_mode():
        c_hf = DynamicCache(config=hf_model.config)
        out_hf = hf_model(prompt, cache=c_hf, use_cache=True, logits_to_keep=0)
        c_mm = DynamicCache(config=mmap_model.config)
        out_mm = mmap_model(prompt, cache=c_mm, use_cache=True, logits_to_keep=0)
        pf_diff = float((out_hf.logits - out_mm.logits).abs().max().item())

        hf_toks = [int(out_hf.logits[0, -1].argmax().item())]
        mm_toks = [int(out_mm.logits[0, -1].argmax().item())]
        dec_diff = 0.0
        for _ in range(7):
            oh = hf_model(torch.tensor([[hf_toks[-1]]], device="cuda"), cache=c_hf, use_cache=True, logits_to_keep=1)
            om = mmap_model(torch.tensor([[mm_toks[-1]]], device="cuda"), cache=c_mm, use_cache=True, logits_to_keep=1)
            dec_diff = max(dec_diff, float((oh.logits - om.logits).abs().max().item()))
            hf_toks.append(int(oh.logits[0, -1].argmax().item()))
            mm_toks.append(int(om.logits[0, -1].argmax().item()))

    del hf_model, mmap_model
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "prefill_max_abs_diff": pf_diff,
        "decode_max_abs_diff": dec_diff,
        "exact_match": pf_diff == 0.0 and dec_diff == 0.0 and hf_toks == mm_toks,
    }
    if not res["exact_match"]:
        raise AssertionError(f"CUDA mmap self-test FAILED: {res}")
    return res


if __name__ == "__main__":
    print("[cuda-self-test]", run_cuda_self_test())
