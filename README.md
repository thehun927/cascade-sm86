<p align="center">
  <img src="assets/sluice-logo.png" alt="Sluice logo — the Gate Mark" width="180">
</p>

# Sluice

A standalone CUDA inference engine for **NVIDIA Nemotron-Labs-Cascade-3-30B-A3B**,
built from scratch for exactly one GPU architecture: Ampere **sm_86**, as found
in the RTX 3070 (8 GB VRAM).

Sluice is **not a llama.cpp fork** and contains no llama.cpp code. It is a
greenfield C++/CUDA engine specialised for one hybrid model — 52 layers of
Mamba-2 (×23), MoE (×23), and attention (×6) — on a machine with small VRAM,
large host RAM, and a fast PCIe bus. Routed experts live in pinned host RAM and
stream over PCIe; the non-expert core stays resident in VRAM; batch is 1,
serialized.

## Headline results (measured, RTX 3070 8 GB)

Decode throughput, f16 KV, `bg=1` promotion policy (Slice C configuration):

| Context | Sluice | Stock llama.cpp | Speedup |
|---|---:|---:|---:|
| 4k | **103.86 tok/s** | 68.58 tok/s | 1.51× |
| 32k | **91.95 tok/s** | 62.19 tok/s | 1.48× |
| 128k | **89.27 tok/s** | 59.22 tok/s | 1.51× |
| 256k | **69.29 tok/s** | 52.18 tok/s | 1.33× |

- **128k prefill: 2,459 tok/s** (Slice C — chunkwise Tensor-Core Mamba-2 scan,
  Tensor-Core FlashAttention-style prefill, wide-span expert streaming).
- Full evidence: `docs/tinker_sliceC_prefill.md`, `docs/tinker_sliceA_mambaq8.md`,
  `docs/phase3_gate3_report.md`.

### Opt-in paths

| Flag | What it does | Measured effect |
|---|---|---|
| `--spec-ngram` (Slice E) | Lossless in-engine n-gram / prompt-lookup speculative decoding (ReplaySSM rollback) | **+39% at 32k** (144.21 vs 103.45 tok/s in the stacked bench). Recommended at **≤128k** contexts; at 256k it regresses (0.92×) and is not recommended there. |
| `--kv-int8` (Slice F) | INT8 KV cache with per-token-head FP16 scales (6 attention layers) | **256k only:** 78.19 vs 68.44 tok/s (+14.2%), +141 expert-cache slots. No benefit worth the prefill cost at shorter contexts. |

- **f16 KV is the default.** Both flags above are opt-in.
- **`--spec-ngram` and `--kv-int8` do not compose** — the engine refuses the
  combination with an explicit guard in `CascadeEngine::init`
  (see `docs/tinker_stacked_bench.md`).

### An honest note on Gate 3

The Phase 3 engine was formally scored against a 1.5×-of-stock bar at 128k and
**did not meet it**: 68.70 tok/s vs the 88.8 tok/s bar, with every correctness,
soak, drift, and KV-integrity check passing. That report stands unedited at
`docs/phase3_gate3_report.md`. The numbers above are from the later tinker
slices (A, C, E, F) built on top of that qualified engine.

## Hardware (the whole point)

| | |
|---|---|
| GPU | RTX 3070, Ampere **sm_86**, 8 GB VRAM |
| CPU | Ryzen 7 7800X3D, 8c/16t |
| RAM | 61 GiB |
| Bus | PCIe Gen 4 x16 |
| Storage | NVMe |

Compile target is `-arch=sm_86` only. No portability work for other GPUs.

## The model

| Property | Value |
|---|---|
| Checkpoint | `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (~63 GB BF16, not included in this repo) |
| Architecture | `NemotronHForCausalLM` — 52 layers: 23 Mamba-2, 23 MoE, 6 attention |
| Params | 31.58 B total / ~3 B active |
| MoE | 128 routed experts, top-6 per token, 1 shared expert |
| Context | Up to 256k served; SSM state is fixed-size (~48 MB) regardless of context |

Weights are packed into a single `.c3k` container (IQ4_NL routed experts in
pinned host RAM, quantized non-Mamba core + Mamba-2 Q8_0 core resident in VRAM,
BF16 `dt[64]` boundaries, FP32 SSM state) by `cascade_pack`.

## Build

Requires a CUDA toolkit (developed against CUDA 13.5), CMake ≥ 3.24, Ninja,
and OpenMP.

```bash
tools/build_phase2.sh            # configure + build into build/ (Release)
# or manually:
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build -j
```

This produces `build/cascade_engine` and `build/cascade_pack`.

## Pack a checkpoint

Download the checkpoint from NVIDIA (license: OpenMDW-1.1, see below), then:

```bash
build/cascade_pack --pack-mambaq8 <hf_model_dir> models/cascade3_iq4nl_qcore_mambaq8.c3k
build/cascade_pack --verify models/cascade3_iq4nl_qcore_mambaq8.c3k
```

## Run

Benchmark decode on a tokenised prompt:

```bash
build/cascade_engine --bench models/cascade3_iq4nl_qcore_mambaq8.c3k prompt_128k.bin \
  --ctx 131072 --gen 256 --chunk 512 --max-bg-promos 1 [--spec-ngram | --kv-int8]
```

## Serve (OpenAI-compatible)

```bash
build/cascade_engine --serve models/cascade3_iq4nl_qcore_mambaq8.c3k \
  --ctx 262144 --chunk 512 --host 127.0.0.1 --port 8091 \
  --max-bg-promos 1 --cpu-share 1.0 --cpu-threads 8
```

`--serve` has two prerequisites beyond the engine binary:

- **A Python virtualenv at the repo root.** The launcher
  (`src/server_worker.cpp`) execs `.venv/bin/python3` (repo-root
  relative) and throws `Cannot find .venv/bin/python3` if it is not
  there - there is no system-`python3` fallback. Create it once:

  ```bash
  python3 -m venv .venv
  .venv/bin/pip install transformers tokenizers jinja2
  ```

  `tools/cascade_server.py` uses `transformers` (`AutoTokenizer` and
  chat-template rendering); `tokenizers` and `jinja2` are its
  dependencies for that.
- **A tokenizer directory.** `tools/cascade_server.py` takes
  `--tokenizer-dir <hf_model_dir>` for the HF tokenizer / chat-template
  directory, defaulting to `models/Nemotron-Labs-Cascade-3-30B-A3B`
  (the downloaded checkpoint directory). Remaining `--serve` arguments
  are forwarded to `tools/cascade_server.py`, so pass
  `--tokenizer-dir <hf_model_dir>` on the `--serve` command line to
  override the default.

`--serve` launches `tools/cascade_server.py`, a single-slot sequential
OpenAI-compatible front-end (requests queue FIFO up to `--max-queue-depth`,
default 64, returning HTTP 429 when full):

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness + queue telemetry (never blocks on generation) |
| `GET /v1/models` | Single model, id `cascade-3`, `max_model_len: 262144` |
| `GET /slots` | llama-server-compatible single-slot status shim |
| `POST /v1/chat/completions` | Chat completions, incl. streaming, tools, `reasoning_content` |
| `POST /v1/completions` | Legacy completions |

Serving details and qualification evidence: `docs/tinker_server.md`.

```bash
curl -s http://127.0.0.1:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"cascade-3","messages":[{"role":"user","content":"Say hello in 5 words."}],"max_tokens":32,"temperature":0}'
```

Bind it to localhost and put your own gateway in front of it if you need it
reachable from elsewhere; Sluice itself ships no authentication. Default HTTP
hardening disables CORS (`--cors-origin` is opt-in), rejects custom
`chat_template_kwargs.chat_template` overrides (unless
`--allow-custom-chat-template` is passed), caps request bodies at 32 MiB
(`--max-body-mib`), bounds the FIFO queue (`--max-queue-depth 64`), and applies
a 30 s socket timeout (`--read-timeout`) to HTTP header/body reads only (cleared
during generation).

## Design centre

- **Batch 1, serialized.** One request at a time.
- **Experts live in pinned host RAM** (~16 GB at IQ4-class quant) and stream
  over PCIe; only 6 of 128 routed experts fire per layer per token. A VRAM
  hot-expert cache with background promotion (`bg=1` won the Slice C A/B)
  hides most miss latency.
- **Non-expert core is resident in VRAM**: embeddings, Mamba-2 mixers, shared
  experts, attention. Mamba-2 weights run Q8_0 under an explicit Rule 3 waiver
  with BF16 `dt[64]` slices and FP32 SSM state (Slice A, correctness-gated
  against the frozen BF16 baseline).
- **Correctness before performance.** Every optimisation slice was gated
  against the frozen BF16 reference (`tests/bf16_baseline/`); failed gates are
  documented, not argued around (see `docs/TINKER_FINDINGS.md` and the Slice B/D
  reversals).

## Documentation

- `docs/TEST_PLAN.md` — original plan and spec (historical; banner points to current state)
- `docs/phase3_gate3_report.md` — formal Gate 3 qualification report (**NOT MET**, stands as written)
- `docs/tinker_sliceC_prefill.md` — Slice C: 9× 128k prefill, final decode matrix
- `docs/tinker_sliceE_ngram.md` — Slice E: `--spec-ngram`
- `docs/tinker_sliceF_int8kv.md` — Slice F: `--kv-int8`
- `docs/tinker_stacked_bench.md` — why E + F do not compose
- `docs/tinker_server.md` — serving front-end
- `docs/DEVELOPMENT.md` — how Sluice was built: who (and what) did the work, evidence labels, naming
- `AGENTS.md` — working rules for contributors/agents in this repo

## Credits

Sluice is a standalone implementation, but it did not start from a blank page.
Concrete systems patterns were mined and adapted from:

- **Matt Gibbons** — [`schlambos/ninfer-nemochonk-3090`](https://github.com/schlambos/ninfer-nemochonk-3090):
  VMM fixed-VA borrow, single-charge borrow gate, streams-without-words
  fallback, `MADV_HUGEPAGE` IOMMU pinning, `cudaMemcpyBatchAsync`, the
  route-before-shared ordering, and the promotion round cap.
- **iamwavecut** — [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all):
  upstream origin of several of those patterns, and of the **ReplaySSM**
  rollback design used by Slice E. (ReplaySSM is iamwavecut's design, not
  Matt's — an earlier draft of our findings doc had that backwards.)
- **llama.cpp** — the stock baseline above, and the reference for the
  NemotronH architecture family. No llama.cpp code is in this repo.

Full attribution: `NOTICE`.

## License

- **Code:** Apache License, Version 2.0 — see `LICENSE`.
- **Model checkpoint:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` is NVIDIA's,
  distributed under the **OpenMDW-1.1** license. No weights are included here.

## History

Developed in December 2026 under the project name **Cascade-Mabel**; the
engine was named **Sluice** on 2026-12-21, and Sluice is the canonical name
throughout this repo. Internal phase/slice documents keep their historical
wording where they record what happened at the time.
