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
  "cd <repo-root> && \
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

---

## 6. Addendum — Server Guardrails (`tinker-server-guardrails`, 2026-12-21)

Added six production guardrails after live downstream stress runs surfaced two operational failure modes (a ~5-sentence verbatim repetition attractor under reasoning with an uncapped token budget, and client-aborted subagent fan-out continuing to run server-side after UI stop). No wall-clock timeouts or auto-kill timers were added — cancellation is strictly content-based (`repeat_breaker`) or client-driven (TCP disconnect).

### Guardrails Summary
1. **Live `/health` progress visibility:** When idle, `GET /health` omits `current`. When busy, `GET /health` includes:
   ```json
   "current": {
     "prompt_tokens": 64,
     "completion_tokens_so_far": 4128,
     "elapsed_s": 35.01,
     "max_tokens": 8192
   }
   ```
   Updated live on every token when streaming (`tok` events) and on step 0 + every 16 tokens when non-streaming (`progress` events from `--serve-worker`).
2. **Sane default cap (`8192`):** If `max_tokens` / `max_completion_tokens` is omitted, `null`, or `0`, Sluice applies `--default-max-tokens` (default **`8192`**, clamped to remaining context). Explicit larger `max_tokens` values are honored unchanged. Applied caps are logged per request (`[sluice-req] ... max_tokens=<N> (default|explicit)` and `[serve-worker] ... gen=<done>/<cap>`).
3. **No time-based auto-kill:** No wall-clock timeouts or automatic request abortion by duration.
4. **Verbatim repetition circuit-breaker (`repeat_breaker`):** Deterministic 64-bit rolling hash (`RepeatCycleDetector`, `<0.5 us/tok`) with exact token-by-token verification inside `CascadeEngine::generate()`. Fires when the trailing `W = 64`-token window repeats verbatim `K = 3` consecutive times at any cycle period `P ∈ [1, 1024]` (with contiguous full-period equality for `P > 64`). Force-stops cleanly with OpenAI `finish_reason: "stop"` and logs `[serve-worker] repeat_breaker fired: ...` / `[sluice-req] repeat_breaker fired: ...`.
5. **OpenAI `frequency_penalty` & `presence_penalty` (`[-2.0, 2.0]`, default `0.0`):** Applied to logits over seen completion tokens pre-softmax (stochastic) and pre-argmax at `temperature = 0` (greedy). Defaults `0.0 / 0.0` stay on the untouched CUDA-graphed `decode_step_greedy(..., nullptr)` fast path (bit-exact). **Client advisory:** Long-form reasoning workloads are advised to send **`frequency_penalty: 0.4`** (or `~0.4`) to suppress verbatim repetition attractors before the circuit-breaker is needed.
6. **Client disconnect cancellation:** Non-blocking TCP disconnect polling (`POLLIN | POLLERR | POLLHUP | POLLRDHUP` + `MSG_PEEK | MSG_DONTWAIT`, `0.15 s` interval) on non-streaming requests and SSE queues, plus immediate abort on SSE `BrokenPipeError`/`ConnectionResetError`. In-flight requests send `{"cmd":"cancel","id":"..."}` to a background `stdin` reader thread in `--serve-worker`, aborting cleanly at the next decode token (`~10 ms`) and logging `cancelled_disconnected`. Queued requests whose clients have already disconnected decrement `queue_depth` immediately and are dropped on dequeue without generating (`dropped_disconnected`).

### Guardrails Qualification Evidence (`[measured]`, `build_tinker/cascade_engine`, port `8095`)
- **CPU Core & Mock HTTP Units (`0` VRAM):** `./build_tinker/cascade_engine --test-guardrails` **`5/5 PASS`** (`P=64` fires at `192`, `P=110` at `319`, `P=10` at `84`, `P=1` at `66`, `0` false fires, exact penalty logit math); `tests/test_server_guardrails_unit.py` **`11/11 PASS`**.
- **Teacher-Forced Eval Invariance ([server_guardrails_eval_invariance.json](../bench/tinker/server_guardrails_eval_invariance.json)):** **`3,976 / 4,165` (`95.4622%`)**, **`0`** non-finite logits, TF top-5 cos **`0.99923354`** (`p01 = 0.99474228`), corpus PPL **`35.306334` (`+0.6737%`)** — bit-for-bit identical to Slice C (`0f40ea0`).
- **Wrapper Losslessness Hard Gate ([server_guardrails_losslessness.json](../bench/tinker/server_guardrails_losslessness.json)):** **`7/7` PASS** (`892 / 892` exact greedy tokens, `0` divergences across `raw_01_micro` through `long_02_needle_8k`, `0.50 ms` `/health` under load showing `current`, concurrent queue + sampling + SSE all PASS).
- **Live GPU Guardrails Smoke on Port `8095` ([server_guardrails_smoke.json](../bench/tinker/server_guardrails_smoke.json), `ctx=262144`):**
  - *Synthetic greedy loop → `repeat_breaker`:* **PASS** — fired at `153` tokens (`2.45 s`, `109.07 tok/s`), `finish_reason: "stop"`, `repeat_breaker: {fired: true, period: 1, window: 64, repeats: 3}`.
  - *Greedy penalty (`frequency_penalty=0.4, presence_penalty=0.1, temperature=0.0`):* **PASS** — diverged from loop at `100.03 tok/s`.
  - *Uncapped request (`max_tokens` omitted) + `/health` `current`:* **PASS** — `69` live `/health` samples tracked `completion_tokens_so_far`: `32 (0.98 s)` → `4,128 (35.01 s)` → `8,144 (69.04 s)` (`max_tokens: 8192`); stopped cleanly at **`8,192`** tokens (`finish_reason: "length"`, `119.08 tok/s`); returned to idle without `current`.
  - *Disconnect cancellation (in-flight non-streaming + queued client):* **PASS** — queued client dropped (`dropped_disconnected`, `requests_served` `3 -> 4`, never generated); killed in-flight client aborted at token `70/8192` (`cancelled_disconnected`) and freed the slot in **`0.101 s`**; follow-up chat request immediately returned `200 OK` (`"OK"`).

### Post-Merge Rollout Command (for the coordinating reviewer, after fast-forward merge to `phase3-king-engine`)

```bash
bash tools/build_phase2.sh Release
tmux kill-session -t cascade-serve 2>/dev/null || true
tmux new-session -d -s cascade-serve \
  "cd <repo-root> && \
   LD_LIBRARY_PATH=/opt/cuda/targets/x86_64-linux/lib:/opt/cuda/lib64 \
   ./build/cascade_engine --serve models/cascade3_iq4nl_qcore_mambaq8.c3k \
     --ctx 262144 --chunk 512 --host 127.0.0.1 --port 8091 \
     --max-bg-promos 1 --cpu-share 1.0 --cpu-threads 8"
```

---

## 7. Addendum — Server Robustness Hardening (`server-robustness-fixes`, 2026-12-21)

Implemented seven serving-layer robustness fixes (`SF-1` through `SF-7`) without altering engine math, quantization, or recorded qualification numbers:

1. **Streaming & stop-sequence cancellation (`SF-1`):** Both SSE handlers poll `is_socket_disconnected` every 16 tokens (including while buffering `<tool_call>...</tool_call>`), and `stop` matches immediately cancel `--serve-worker` on both streaming and non-streaming `/v1/chat/completions` and `/v1/completions` paths rather than draining `max_tokens` on the GPU.
2. **Structural tag preservation under `stop` (`SF-2`):** Chat SSE tracks `</think>` and `<tool_call>` boundaries on the full decoded prefix before applying the `max_stop_len` holdback within each segment, preventing character holdback from bisecting structural tags.
3. **Mid-stream error surfacing (`SF-3`):** Worker errors or unexpected worker exit during SSE emit an explicit `data: {"error": {"message": ..., "type": "server_error"}}` frame and close without emitting a fake `finish_reason: "length"` chunk or `[DONE]`.
4. **Prefill cancellation & `/health` prefill progress (`SF-4`):** `CascadeEngine::forward_tokens` / `forward_tokens_spanned` poll `cancel_flag` between chunks/layers/spans with RAII `expert_cache_.return_from_prefill()` cleanup, and emit throttled `phase: "prefill"` progress events so `GET /health` `current` exposes `phase` (`"prefill"` / `"decode"`) and `prefill_tokens_done`.
5. **HTTP & template surface hardening (`SF-5`):**
   - `--max-body-mib` (default `32.0`) caps `Content-Length` and chunked bodies (`413`); negative/malformed chunk lengths return `400`.
   - `--read-timeout` (default `30.0` s) applies to HTTP header/body reads (`408` on stall) and is cleared before queueing/generation so long requests are unaffected.
   - `--max-queue-depth` (default `64`, `0` = unbounded) bounds queued requests (`429` with `Retry-After: 1`).
   - `chat_template_kwargs` is restricted to `{"enable_thinking", "truncate_history_thinking", "render_tool_as_user"}`; `chat_template` overrides return `400` unless `--allow-custom-chat-template` is explicitly passed.
   - Wildcard `Access-Control-Allow-Origin: *` is disabled by default and opt-in via `--cors-origin`.
6. **Strict input validation (`SF-6`):** Non-finite floats (`NaN`/`±Inf`), booleans/wrong-typed parameters, malformed messages/tool_calls, and out-of-range raw token IDs return `400` before reaching `--serve-worker`; worker IPC serialization enforces `allow_nan=False`.
7. **Non-finite logit abort & sticky CUDA fail-closed (`SF-7`):** `CascadeEngine::generate()` resets and checks `d_nonfinite_count_` on both GPU argmax/spec-verify (via piggybacked 8-byte pinned D2H) and `sample_next_token_f32` host paths, throwing on any non-finite logit instead of emitting token `0`. On sticky/fatal CUDA/cuBLAS errors, `--serve-worker` flushes the error event and exits non-zero (`_Exit(2)`) so `GET /health`, `GET /slots`, and subsequent `POST` requests immediately return `503`.


