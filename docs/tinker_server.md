# Sluice Serving Front-End — Cascade-3 at 256k Context

**Date:** 2026-12-21  
**Project / Engine:** Cascade-Mabel / **Sluice** engine (`sm_86`), serving `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`cascade-3`)  
**Branch:** `tinker-server` (branched off `phase3-king-engine` at `0f40ea0`; local commits only, no push)  
**Hardware:** KING — NVIDIA GeForce RTX 3070 (`sm_86`, 8 GiB VRAM), Ryzen 7 7800X3D, 61 GiB DDR5, PCIe Gen 4 x16, CUDA 13.5 (`/opt/cuda`).

Every numerical claim below is explicitly labeled `[measured]` or `[derived]`. All correctness checks compare directly against frozen `tests/bf16_baseline/` (Camouflage Rule) and direct `cascade_engine` CLI outputs.

---

## 1. Architecture & Serving Configuration

Sluice's OpenAI-compatible serving layer wraps the qualified engine without touching any math, kernel, prefill, decode, or quantization path:

1. **Engine Core (`src/engine.h`, `src/engine.cpp`, `src/server_worker.{h,cpp}`, `src/main.cpp`):**
   - Added surgical `CascadeEngine::generate(...)` over the untouched `forward_tokens` + `decode_step_greedy` entry points.
   - Greedy (`temperature <= 0` or absent) stays on the zero-allocation CUDA-graphed `decode_step_greedy(tok, nullptr)` fast path (`tail_argmax_exec_`).
   - Stochastic sampling (`temperature > 0`, `top_p` nucleus filtering, optional `seed`) uses `decode_step_greedy(tok, &logits)` (`tail_logits_exec_`) with IEEE-safe softmax + nucleus sampling.
   - Added `--generate` (CLI golden-prompt batch generator), `--serve-worker` (persistent stdin/stdout JSON-lines worker with `PR_SET_PDEATHSIG(SIGTERM)` and isolated `dup()` protocol FD so stdout stays pure JSON-lines), and `--serve` (convenience launcher that `execv`s `.venv/bin/python3 tools/cascade_server.py --engine <self>`).
2. **HTTP / OpenAI Front-End (`tools/cascade_server.py`):**
   - Uses `.venv/bin/python3` (`transformers 5.27.1`, `tokenizers 0.23.3`, `jinja2 3.1.6`) + `AutoTokenizer.from_pretrained("models/Nemotron-Labs-Cascade-3-30B-A3B")` with the **exact same tokenization, BOS, and `chat_template.jinja` path** as `tools/build_golden_prompts.py` (verified `20/20` bit-exact `input_ids` across `tests/golden_prompts.json`).
   - Single-slot sequential execution backed by an unbounded FIFO `queue.Queue` inside `ThreadingHTTPServer`: concurrent requests queue cleanly and are never rejected; `/health`, `/v1/models`, and `/slots` never block on active generation.
   - Parses Cascade-3 `<think>...</think>` into `reasoning_content` and `<tool_call><function=...><parameter=...>` XML into standard OpenAI `tool_calls` (with JSON-schema type coercion and `finish_reason: "tool_calls"`), plus multi-turn `tool_calls` normalization back into `chat_template.jinja`.
   - Supports both non-streaming JSON and SSE streaming (`stream: true`, `stream_options.include_usage`).

### Fixed Stand-Up Serving Config (KING)

| Parameter | Value |
|---|---|
| Binary | `build/cascade_engine` (`--serve`, `-arch=sm_86`, CUDA 13.5) |
| Container | `models/cascade3_iq4nl_qcore_mambaq8.c3k` (`iq4nl_q8lm_mambaq8_dtbf16`, `f16` KV default) |
| Tokenizer / Chat Template | `models/Nemotron-Labs-Cascade-3-30B-A3B` (`AutoTokenizer`, `chat_template.jinja`) |
| Context / Prefill Chunk | `262144` (`256k`) / `512` (`660` VRAM expert cache slots, `7,530 MiB / 8,192 MiB` VRAM `[measured]`) |
| Promotion Policy / CPU Misses | `bg=1` (`max_bg_promos_per_tok=1`), `cpu_share=1.0`, `cpu_threads=8`, CUDA Graphs ON |
| Bind / Tailscale Mapping | `127.0.0.1:8091` ← Tailscale `tcp 8092 -> 127.0.0.1:8091` (`sluice-host:8092`) |
| EOS Token IDs | `[11, 2]` (`11 = <|im_end|>`, `2 = </s>`) |
| Sampling Default | Greedy when `temperature` is `0` or omitted; honors `max_tokens`/`max_completion_tokens`, `temperature`, `top_p`, `seed`, `stop`, `stream` |

---

## 2. Endpoints

| Method & Path | Purpose | Notes |
|---|---|---|
| `GET /health` | Liveness & queue telemetry | Never blocks on generation (`0.54 ms` under load `[measured]`); returns `status`, `model`, `ctx`, `cache_slots`, `max_bg_promos`, `busy`, `queue_depth`, `requests_served`. |
| `GET /v1/models` | OpenAI model list | Single model `id: "cascade-3"`, `max_model_len: 262144` (also `GET /v1/models/cascade-3`). |
| `GET /slots` (and `/v1/slots`) | Single-slot status shim | Non-blocking llama-server-compatible slot status (`[{"id": 0, "id_task": 0, "n_ctx": 262144, "is_processing": bool}]`) for local KING pollers. |
| `POST /v1/chat/completions` | OpenAI Chat Completions | Supports `messages`, `tools`, `tool_choice`, `max_tokens`/`max_completion_tokens`, `temperature`, `top_p`, `seed`, `stop`, `stream`, `stream_options`, `chat_template_kwargs` (`enable_thinking`, default `true` per `chat_template.jinja`), and optional `return_token_ids` (gate audit). |
| `POST /v1/completions` | OpenAI Legacy Completions | Raw prompt string (or token ID list), `add_special_tokens` (default `true`, matching raw golden prompts with `BOS=1`), `echo`, `max_tokens`, `temperature`, `top_p`, `seed`, `stop`, `stream`. |

---

## 3. Qualification & Hard-Gate Evidence

### 3.1 Eval Path Invariance Proof (`bench/tinker/server_eval_invariance.json`, `[measured]`)

Re-ran `--eval-teacher-forced` on the rebuilt `build/cascade_engine` against frozen `tests/bf16_baseline/` (`61.92 s` wall):

| Metric | Slice C Qualified (`0f40ea0`, `[measured]`) | `tinker-server` (`build/cascade_engine`, `[measured]`) | Verdict |
|---|---:|---:|---|
| Teacher-forced match (`4,165` steps) | `3,976 / 4,165` (`95.4622%`) | **`3,976 / 4,165` (`95.4622%`)** | **EXACT MATCH** |
| Non-finite logits (`545.9M` checked) | `0` | **`0`** | **EXACT MATCH** |
| TF Top-5 logit cosine (mean / `p01`) | `0.99923354 / 0.99474228` | **`0.99923354 / 0.99474228`** | **EXACT MATCH** |
| Step-0 Top-5 / Top-64 cosine | `0.99954956 / 0.99863614` | **`0.99954956 / 0.99863614`** | **EXACT MATCH** |
| Corpus PPL (`18` prompts vs BF16 `35.070062`) | `35.306334` (`+0.6737%`) | **`35.306334` (`+0.6737%`)** | **EXACT MATCH** |

### 3.2 HARD GATE — Wrapper Losslessness (`tests/test_server_losslessness.py`, `bench/tinker/server_losslessness_gate.json`, `[measured]`)

Tested **7 golden prompts** (`raw`, instruct chat, thinking chat, multi-turn chat, tool-calling chat, code chat, and `long_02_needle_8k` at `9,888` tokens) at the exact production serving config (`ctx=262144`, `chunk=512`, `bg=1`, `f16` KV) — sending raw text/messages/tools through HTTP on `127.0.0.1:8091` and comparing both `prompt_token_ids` against frozen `tests/golden_prompts.json` and `generated_ids` token-for-token against direct `./build/cascade_engine --generate` CLI output:

| Golden Prompt ID | Mode (`temp`) | Prompt Tok | Prompt IDs Exact | Gen Tok (Srv / CLI) | Gen IDs Exact | Finish Reason | CLI Decode (`tok/s`) | Server Decode (`tok/s`) | Verdict |
|---|---|---:|---|---:|---|---|---:|---:|---|
| `raw_01_micro` | `raw` (`0.0`) | `6` | **YES** | `83 / 83` | **YES (`83/83`)** | `stop` | `94.23` | `93.93` | **PASS** |
| `chat_01_instruct_short` | `chat` (`absent`) | `40` | **YES** | `86 / 86` | **YES (`86/86`)** | `stop` | `97.96` | `98.18` | **PASS** |
| `chat_02_think_logic` | `chat` (`0.0`, think) | `67` | **YES** | `512 / 512` | **YES (`512/512`)** | `length` | `100.48` | `100.23` | **PASS** |
| `chat_03_multiturn_instruct` | `chat` (`absent`) | `87` | **YES** | `28 / 28` | **YES (`28/28`)** | `stop` | `95.99` | `96.13` | **PASS** |
| `chat_05_tool_call` | `chat` (`0.0`, tools) | `381` | **YES** | `52 / 52` | **YES (`52/52`)** | `tool_calls` | `97.18` | `97.89` | **PASS** |
| `code_02_cuda_sm86` | `chat` (`absent`) | `62` | **YES** | `71 / 71` | **YES (`71/71`)** | `stop` | `95.47` | `95.95` | **PASS** |
| `long_02_needle_8k` | `chat` (`0.0`, `8k`) | `9,888` | **YES** | `60 / 60` | **YES (`60/60`)** | `stop` | `95.29` | `95.16` (`pf 3,715.7 t/s`) | **PASS** |

- **Total greedy tokens verified:** **`892 / 892` (`100.00%` exact token-for-token match, `0` divergences)**.
- **`chat_05_tool_call` structured output:** `finish_reason = "tool_calls"`, `read_file({"path": "docs/TEST_PLAN.md", "start_line": 1, "end_line": 40})`.
- **Protocol checks:**
  - `GET /health` & `GET /v1/models`: **PASS** (`cascade-3`, `ctx=262144`, `660` cache slots).
  - Concurrent FIFO queue (`2` simultaneous POSTs): **PASS** (`[200, 200]`, identical outputs, `GET /health` responded in `0.54 ms` with `busy=true, queue_depth=1`).
  - Stochastic sampling (`temperature=0.7, top_p=0.9, seed=42`): **PASS** (seeded bit-exact reproducibility, `90.65 tok/s`).
  - SSE streaming (`stream=true, stream_options.include_usage=true`): **PASS** (`67` chunks, `[DONE]`, bit-exact match vs non-streaming greedy text).

---

## 4. Live Stand-Up Verification (`bench/tinker/server_live_smoke.json`, `[measured]`)

Verified against the live tmux session `cascade-serve` on `http://127.0.0.1:8091` (startup ready in `1.34 s`, VRAM `7,530 / 8,192 MiB`, Tailscale `tcp 8092 -> 127.0.0.1:8091` active):

- **Short chat completion** (`40` prompt tok → `44` completion tok, `enable_thinking=False`, greedy): **`93.61 tok/s`** (`0.46 s` decode, `1.024 s` HTTP wall, `finish_reason: "stop"`).
- **Tools-shaped request (instruct mode, `tools` array present):** `351` prompt tok → `38` completion tok at **`96.50 tok/s`**, `finish_reason: "tool_calls"`, `content: null`, emitted standard OpenAI `tool_calls`: `get_gpu_status({"host": "KING", "include_processes": true})`.
- **Tools-shaped request (default thinking mode, no `chat_template_kwargs`):** `350` prompt tok → `107` completion tok at **`94.43 tok/s`**, `finish_reason: "tool_calls"`, `content: null`, populated both `reasoning_content` and standard OpenAI `tool_calls`: `get_gpu_status({"host": "KING", "include_processes": true})`.

---

## 5. Launch, Health-Check & Restart Commands (KING)

### Start / Restart in `tmux` session `cascade-serve`

```bash
tmux kill-session -t cascade-serve 2>/dev/null || true
tmux new-session -d -s cascade-serve \
  "cd /home/user/Projects/cascade-sm86 && \
   LD_LIBRARY_PATH=/opt/cuda/targets/x86_64-linux/lib:/opt/cuda/lib64 \
   ./build/cascade_engine --serve models/cascade3_iq4nl_qcore_mambaq8.c3k \
     --ctx 262144 --chunk 512 --host 127.0.0.1 --port 8091 \
     --max-bg-promos 1 --cpu-share 1.0 --cpu-threads 8"
```

### Inspect Logs / Stop

```bash
tmux capture-pane -pt cascade-serve -S -50   # view recent logs
tmux attach -t cascade-serve                 # attach interactively (Ctrl-b d to detach)
tmux kill-session -t cascade-serve           # clean SIGTERM shutdown (frees VRAM immediately)
```

### Tailscale Mapping Check (if ever missing)

```bash
tailscale serve status | grep -A3 8092
# Re-add only if missing:
# tailscale serve --bg --tcp 8092 tcp://127.0.0.1:8091
```

### Quick Health & Chat Smoke Test

```bash
curl -s http://127.0.0.1:8091/health | jq .
curl -s http://127.0.0.1:8091/v1/models | jq .
curl -s http://127.0.0.1:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"cascade-3","messages":[{"role":"user","content":"Say hello in 5 words."}],"max_tokens":32,"temperature":0}' | jq .
```

### Re-Run Wrapper Losslessness Hard Gate (requires stopping `cascade-serve` first)

```bash
.venv/bin/python3 tests/test_server_losslessness.py
```
