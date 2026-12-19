# Cascade-Mabel

A custom CUDA inference engine for **NVIDIA Nemotron-Labs-Cascade-3-30B-A3B**,
built for exactly one machine: KING.

## Hardware (the whole point)

| | |
|---|---|
| GPU | RTX 3070, Ampere **sm_86**, 8 GB VRAM |
| CPU | Ryzen 7 7800X3D, 8c/16t |
| RAM | 61 GiB |
| Bus | PCIe Gen 4 x16 |
| Storage | NVMe |

## Design centre

- **Batch 1, serialized.** One request at a time, like every serious local stack on this box.
- **Experts live in pinned host RAM** (~16 GB at IQ4-class quant) and stream over PCIe;
  only 6 of 128 routed experts fire per layer per token.
- **Non-expert core stays BF16 and permanently resident in VRAM** (~4.4 GB):
  embeddings, Mamba-2 mixers, shared experts, attention. Mamba weights are never
  low-bit quantized (SSM state divergence risk).
- **Mamba SSM state is ~48 MB total**, fixed regardless of context length.
- **INT8 KV cache**, only 6 attention layers: 32k context default, 128k supported, 1M stretch.
- No MTP/speculative head exists in this checkpoint — decode speed comes from
  bandwidth engineering (expert prefetch, hot-expert VRAM cache, IQ4 dequant GEMV,
  CUDA-graphed decode), not drafting.

## Status

Phase 0 (checkpoint inventory + golden reference set) is the first job.
The full plan, gates, and memory math live in `docs/TEST_PLAN.md`.
**Read it before writing code.**

## Rules

See `AGENTS.md`. Short version: correctness before performance, every claim
measured on this machine, and the go/no-go gate is 1.5× the stock llama.cpp
baseline at 32k context — below that, we keep stock and stop.
