# Tinker Slice P — Cross-Request Prefix Cache (`--prefix-cache`)

**Date:** 2026-12-26  
**Branch:** `slice-p3-gate` (off `slice-p2-serving` @ `7cac3c9`, atop `slice-p1-checkpoints` @ `a89e558` and `2607232`)  
**Container:** `models/cascade3_iq4nl_qcore_mambaq8.c3k` (`--prefix-cache` OFF by default; `f16` KV default; `bg=1`)  
**Machine:** KING — RTX 3070 (`sm_86`, 8,192 MiB), Ryzen 7 7800X3D, 61 GiB DDR5.  
**Artifact:** [`bench/tinker/sliceP_prefix_cache_gate.json`](../bench/tinker/sliceP_prefix_cache_gate.json)  
**Gate Script:** [`tests/test_server_prefix_cache_gate.py`](../tests/test_server_prefix_cache_gate.py)  
**Verdict:** **PASS (`all_pass: true`, `57/57` cases, `7,412/7,412` tokens matched, `0` divergences, `57/57` `cached_tokens` assertions passed; non-clean GPU window disclosed below)**

---

## 1. Executive Summary

Slice P adds an opt-in, exact-token-ID, single-slot cross-request prefix cache to Sluice (`--prefix-cache`, default OFF) with `0 B` extra VRAM (`Attention KV` rewound in-place via `set_attn_seq_len`; fixed-size Mamba-2 checkpoints stored in hugepage-backed pinned host RAM). Across the full P3 HTTP hard gate (5 sequential server configurations, Matrices A–E, and 6 negative/isolation checks), every warm run matched its cold reference **100.00% token-for-token (`0` divergences across `7,412` compared tokens)** with exact `usage.prompt_tokens_details.cached_tokens` accounting matching `timings.cached_tokens`.

Headline measured numbers (`[measured]`, see §5 GPU-window caveat):
- **Matrix A (20/20 golden prompts, exact-repeat):** `4,166 / 4,166` tokens exact (`0` divergences), `20/20` `cached_tokens == prompt_tokens`, Mamba restore `1.921–1.938 ms`; `long_02_needle_8k` (`9,888` tok) cold `4.086 s` -> exact-repeat `0.611 s`.
- **Matrix B (`long_02_needle_8k` suffix continuation + Turn 2):** `74 / 74` tokens exact (`60/60` + `14/14`), `cached_tokens == 8,192`.
- **Matrix C (shared 8,192 preamble + 7 core chat prompts + `k ∈ {1, 31, 32, 64}`):** `1,100 / 1,100` tokens exact (`11/11` cases), `cached_tokens == 8,192`.
- **Matrix D (`68,500 -> 69,012`, `65,536` cached = `95.0%`, `256` decode tokens, constructed stream):**
  - `WARM-8192`: `prefill+seed` `25.3835 s` cold -> `prefill+seed+restore` `2.1205 s` warm (**`11.97×`**); wall `28.512 s -> 5.252 s` (**`5.43×`**); `256/256` exact; `restore_s = 1.912 ms`.
- **Matrix E (flag orthogonality):** `WARM-KV8` (`330/330`), `WARM-SPEC` (`330/330`), and `WARM-32768 vs unflagged OFF` (`256/256`) all passed with `0` divergences.
- **Negative & isolation suite:** `6/6` groups (`16/16` cases, `900/900` tokens exact, `0` divergences).

---

## 2. What Was Built (P0–P2 Summary)

- **Slice P0 (`--keep-expert-cache`):** *Not present in this branch's commit history* (`slice-p1-checkpoints` branched directly from `2607232`). The gate therefore ran with default `clear_expert_cache` semantics.
- **Slice P1 — Engine checkpoint pool, restore & suffix-prefill parity (`b475af5..a89e558`):**
  - `b475af5`: Generalized `src/memcpy_batch.h` (`memcpy_batch_async` for both D2H and H2D) and extracted `src/pinned_slab.h` from `src/c3k_loader.cpp`.
  - `a782566`: Added `src/prefix_cache.{h,cpp}` — single-slot exact `int32_t` LCP matching + chained SHA-256 integrity binding, hugepage-backed pinned host slab pool (`32` span slots + `1` exact-repeat slot default), lineage/supersession/eviction/cancel state machine, and `CMakeLists.txt` wiring.
  - `81468c5`: Wired span-boundary and `exact_ckpt` capture/restore into `src/engine.{h,cpp}` plus the 5 suffix-prefill parity fixes (shared `prefix_cache_span`, `eff_total < 128` bailout check, `eff_total == 1` fast-decode guard, `use_words_cache` span calculation, and global token positions).
  - `ec36dc0`, `a89e558`: Added `--test-prefix-cache-unit` and `--test-prefix-cache` in `src/main.cpp`.
- **Slice P2 — Worker IPC, HTTP opt-in API & usage reporting (`0e2451a..7cac3c9`):**
  - `0e2451a`: Added optional `on_cache_event` callback before token 0 in `CascadeEngine::generate()`.
  - `54664bc`: Wired `--prefix-cache`, `--prefix-cache-span`, `--prefix-cache-max-checkpoints` (strict integer validation), boolean `cache_prompt` validation, early `"cache"` event, and `"done"` cache fields in `src/server_worker.cpp`.
  - `a666313`: Added CLI flags, `parse_cache_prompt_param` (HTTP `400` on non-boolean), `usage.prompt_tokens_details.cached_tokens`, `timings.{cached_tokens,restore_s}`, and `/health` `prefix_cache*` fields in `tools/cascade_server.py`.
  - `7cac3c9`: Added 12/12 zero-VRAM mock-worker unit suite in `tests/test_server_prefix_cache_unit.py`.

---

## 3. Gate Protocol & Disclosures

### 3.1 Command & Base Configuration
```bash
.venv/bin/python tests/test_server_prefix_cache_gate.py --out bench/tinker/sliceP_prefix_cache_gate.json
```
- Binary: `build/cascade_engine` (model `models/cascade3_iq4nl_qcore_mambaq8.c3k`, tokenizer `models/Nemotron-Labs-Cascade-3-30B-A3B`)
- Base flags on all 5 sequential servers (`127.0.0.1:8091`): `--ctx 262144 --chunk 512 --max-bg-promos 1 --cpu-share 1.0 --cpu-threads 8`, `f16` KV unless noted.
- All generations: `temperature=0.0`, `return_token_ids=True`. Every response verified `usage.prompt_tokens_details.cached_tokens == timings.cached_tokens == expected_cached` and `0 <= cached_tokens <= prompt_tokens`.
- Cold baselines for Matrices A–D (and Matrix E on `WARM-KV8`/`WARM-SPEC`) ran on the same server with `"cache_prompt": false` (plan §5.2). The unflagged `OFF` server served as the unmodified cold reference for `WARM-32768` and Neg 4.
- Total gate wall time: `770.01 s` (`12m 50s`), `evaluated_at`: `2026-12-26T06:07:40.800328+00:00`.

### 3.2 Disclosures
1. **Constructed Matrix D stream (`"matrix_d_stream": "constructed-in-gate"`):** `prompt_128k.bin` does not exist on KING. The gate constructs a deterministic `69,072`-token telemetry-filler stream (968 lines, style of `tests/prepare_gate3_inputs.py`) via `AutoTokenizer.from_pretrained("models/Nemotron-Labs-Cascade-3-30B-A3B")`:
   - Full constructed stream SHA-256 (LE32 `int32_t`): `efd9c6e7a46214ec8422d9c9dbfd9416e828adb69cff97b9bada3177b5bb8d11` (`69,072` tokens)
   - Matrix D slice `[:69012]` SHA-256 (LE32 `int32_t`): `625e0864dea59f449016f8fecaca1041f05e7b7a637a81becc687af1fe5e3ce8` (`69,012` tokens)
   - Alternate Neg 3 stream `ALT` SHA-256 (LE32 `int32_t`): `1cabdfd61ac910141bfeb3c6692227f441279c76d789e4aa36906b164b4fe7d0` (`12,522` tokens, 261 lines, `lcp=2` vs Matrix D)
   - This stream is the gate's own fixture, not the original bench binary.
2. **Negative Test 6 adaptation (plan §8.4.6):** Plan §8.4.6 specifies worker error / non-finite logit injection. On the live HTTP server, this gate adapts it to a mid-suffix TCP disconnect cancel on `WARM-8192` (using the `test_server_cancel_parity.py` technique): prime `25,000` tokens (captures `8,192 / 16,384 / 24,576`), start continuation to `57,344`, disconnect mid-prefill, confirm zero-gen cancel and span-aligned surviving cache boundary, then run normal continuation to parity.
3. **Non-clean GPU window (`AGENTS.md` benchmark rule):** Other local GPU processes remained active during the gate run (`nvidia-smi`):
   - `gpu_start`: `751 MiB` used / `7,104 MiB` free — `llama-server` PID 1038 (`212 MiB`), `kwin_wayland` PID 3591 (`103 MiB`).
   - Mid-run (from `WARM-SPEC` through `OFF`, `WARM-32768`, `gpu_end`): `DayZLauncher.exe` PID 476379 also appeared (`129–205 MiB`); `gpu_end` showed `989 MiB` used / `6,865 MiB` free.
   - Because `cascade_engine` auto-sizes its expert cache from free VRAM, `cache_slots` was `530–592` (`f16` KV) and `686` (`--kv-int8`) instead of the clean-window `660` / `801` baseline. Timing numbers below are valid for this run's relative warm-vs-cold comparisons and should not be cited as clean-window peak throughput numbers.
4. **Test-bug fix before final pass:** An initial run already achieved `0` token divergences and `100%` `cached_tokens` exactness across all 57 cases, but failed two payload checks (`A:chat_05_tool_call` and `C:preamble_chat_05_tool_call`) because the test compared raw `choice["message"]` dicts including the ephemeral UUID `tool_calls[i]["id"] = f"call_{uuid.uuid4().hex[:24]}"` (`tools/cascade_server.py:165`). Adding `messages_equal_ignore_call_id()` (still requiring non-empty `call_*` IDs plus exact equality on `type`, `function.name`, `function.arguments`, and all other fields) resolved the test bug; no production code was changed.

---

## 4. Per-Matrix Gate Results (`[measured]`)

| Matrix / Group | Server | Cases | Tokens Compared | Divergences | `cached_tokens` Assertions | Verdict |
|---|---|---:|---:|---:|---:|---|
| **A** — Exact-repeat golden suite (20 prompts) | `WARM-8192` | `20/20` | `4,166` | `0` | `20/20` | **PASS** |
| **B** — `long_02_needle_8k` suffix + Turn 2 | `WARM-8192` | `2/2` | `74` | `0` | `2/2` | **PASS** |
| **C** — Shared `8,192` preamble (7 chat) + `k ∈ {1,31,32,64}` | `WARM-8192` | `11/11` | `1,100` | `0` | `11/11` | **PASS** |
| **D** — `68,500 -> 69,012` constructed stream (`256` tok) | `WARM-8192` | `1/1` | `256` | `0` | `1/1` | **PASS** |
| **E** — `WARM-KV8` (`--kv-int8`) Matrix B | `WARM-KV8` | `2/2` | `74` | `0` | `2/2` | **PASS** |
| **E** — `WARM-KV8` (`--kv-int8`) Matrix D | `WARM-KV8` | `1/1` | `256` | `0` | `1/1` | **PASS** |
| **E** — `WARM-SPEC` (`--spec-ngram`) Matrix B | `WARM-SPEC` | `2/2` | `74` | `0` | `2/2` | **PASS** |
| **E** — `WARM-SPEC` (`--spec-ngram`) Matrix D | `WARM-SPEC` | `1/1` | `256` | `0` | `1/1` | **PASS** |
| **E** — `WARM-32768` vs unflagged `OFF` Matrix D | `WARM-32768` / `OFF` | `1/1` | `256` | `0` | `1/1` | **PASS** |
| **Negatives 1–6** (isolation & invariance) | `WARM-8192` / `OFF` | `16/16` | `900` | `0` | `16/16` | **PASS** |
| **Grand Total** | 5 servers | **`57/57`** | **`7,412`** | **`0`** | **`57/57`** | **ALL PASS** |

Notes on specific matrices:
- **Matrix A:** Every prompt ran cold (`cache_prompt: false`, `cached=0`), warm Turn 1 (`cached=0`, exact match), warm Turn 2 (`cached=prompt_tokens`, exact match). `restore_s` ranged `1.921–1.938 ms`. `raw_01_micro` cold `1.157 s` -> warm T2 `0.871 s`; `long_02_needle_8k` cold `4.086 s` -> warm T2 `0.611 s` (`prefill_s=0.0`, `seed_s=0.0`, `decode_s=0.598 s`, `restore_s=1.923 ms`).
- **Matrix B (`WARM-8192`):** Primed with frozen `input_ids[:8500]`; Turn 1 (`9,888` tok, `60/60`) cold `4.082 s` -> warm `1.882 s` (`restore_s=1.916 ms`); Turn 2 (`9,975` tok, `14/14`) cold `3.609 s` -> warm `1.408 s` (`restore_s=1.926 ms`).
- **Matrix C:** Fixed preamble (`115` repeats) produced combined prompts `8,895–9,236` tokens with identical `P[:8192]` across all 7 core chat prompts (`shared_prefix_8192_identical: true`), plus synthetic suffixes `k ∈ {1, 31, 32, 64}` (`P = 8,193..8,256`, `64/64` each). All `11/11` hit `cached_tokens == 8,192` with `restore_s = 1.907–1.937 ms`.

---

## 5. Matrix D Measured TTFT Comparison (`68,500 -> 69,012`, `65,536` Cached, `[measured]`)

*Caveat: non-clean GPU window (§3.2 item 3); `prefill+seed` excludes decode time (`256` tokens), while `wall` is end-to-end HTTP wall time.*

| Configuration | Cold Source | Cold `pf+seed` | Warm T2 `pf+seed+rst` | TTFT Speedup | Cold Wall | Warm T2 Wall | Wall Speedup | `restore_s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`WARM-8192`** (`f16`, span `8192`) | same server (`cache_prompt: false`) | `25.3835 s` | `2.1205 s` | **`11.97×`** | `28.512 s` | `5.252 s` | **`5.43×`** | `1.912 ms` |
| **`WARM-KV8`** (`--kv-int8`, span `8192`) | same server (`cache_prompt: false`) | `29.9633 s` | `2.2698 s` | **`13.20×`** | `33.096 s` | `5.254 s` | **`6.30×`** | `1.916 ms` |
| **`WARM-SPEC`** (`--spec-ngram`, span `8192`) | same server (`cache_prompt: false`) | `25.6038 s` | `2.1464 s` | **`11.93×`** | `28.314 s` | `4.945 s` | **`5.73×`** | `1.914 ms` |
| **`WARM-32768`** (`f16`, span `32768`) | unflagged `OFF` server | `23.8674 s` | `2.1670 s` | **`11.01×`** | `27.384 s` | `5.615 s` | **`4.88×`** | `1.923 ms` |

On `WARM-8192`, warm Turn 2 recomputed `3,476` uncached suffix tokens in `1.994 s` (`1,743.0 tok/s`) + `0.124 s` cache re-seed + `0.0019 s` Mamba restore (`2.1205 s` total), vs `25.259 s` cold prefill + `0.124 s` seed (`25.3835 s`). Comparing `WARM-8192` cold (`25.38 s`) vs unflagged `OFF` cold (`23.87 s`), `span=8192` added `+1.52 s` (`+6.4%` `[derived]`) on this non-clean run's `69,012`-token cold prefill.

---

## 6. Negative & Isolation Suite (`6/6` Groups, `16/16` Cases PASS)

| # | Test | Result | Evidence |
|---|---|---|---|
| **1** | Divergence points (20k stream, 1-token edits) | **PASS** (`3/3`, `192/192`) | `idx=0 -> cached=0`; `idx=10 -> cached=0`; `idx=10,000 -> cached=8,192`; all `64/64` exact vs cold |
| **2** | History/template mutations (chat) | **PASS** (`3/3`, `113/113`) | (a) edit `messages[1].content`: `8,942 -> 8,192` (`lcp=8,875`, `52/52`); (b) `truncate_history_thinking: true` (with `reasoning_content` on `messages[2]`): prompt mutated (`lcp=8,894`), `cached=8,192` (`51/51`); (c) `tool_choice: "none"` after tools (long user filler, `P_tools=8,841`, `lcp=18`): `cached=0` (`10/10`) |
| **3** | `A -> B -> A` single-slot eviction | **PASS** (`3/3`, `192/192`) | `A1 (16.5k) -> 0`, `B (12k, ALT) -> 0`, `A2 -> 0` (evicted); all `64/64` exact |
| **4** | `OFF` invariance (`cache_prompt: true`) | **PASS** (`3/3`, `211/211`) | `chat_01` (`83/83`) and `raw 9k × 2` (`64/64` each) all `cached=0`; `/health` stayed `prefix_cache=false`, `tokens=0`, `checkpoints=0` |
| **5** | `cache_prompt: false` eviction | **PASS** (`3/3`, `128/128`) | `health.prefix_cache_tokens`: `16,500 -> 0` after opt-out probe; returning `A2` got `cached=0` (`64/64` exact) |
| **6** | Mid-suffix cancel (adapted §8.4.6) | **PASS** (`1/1`, `64/64`) | Primed `25,000` (`3` ckpts); cancelled `57,344` at `prefill_tokens_done=25,836`; freed in `0.164 s` (`cancelled_disconnected`, `gen=0/`); survived `c_done=24,576` (`3` ckpts); next continuation hit `cached=24,576`, `64/64` exact |

---

## 7. Resource Observations (`/health` & `/proc/<worker_pid>/status`, `[measured]`)

| Server | `cache_slots` | `prefix_cache` / `span` | Worker RSS (Startup) | Worker RSS (Post-Matrix D) | Total GPU Used (Startup) | Co-Resident GPU Apps (MiB) |
|---|---:|---|---:|---:|---:|---|
| **`WARM-8192`** | `592` | `true` / `8192` | `18,796.78 MiB` | `18,900.73 MiB` (`8` ckpts) | `7,548 MiB` | `llama-server` (212), `kwin_wayland` (103) |
| **`WARM-KV8`** | `686` | `true` / `8192` | `18,795.72 MiB` | — | `7,532 MiB` | `llama-server` (212), `kwin_wayland` (78) |
| **`WARM-SPEC`** | `530` | `true` / `8192` | `18,800.12 MiB` | — | `7,551 MiB` | `llama-server` (212), `kwin_wayland` (78), `DayZLauncher` (129) |
| **`OFF`** | `531` | `false` / `8192` | `17,206.66 MiB` | `17,270.48 MiB` | `7,545 MiB` | `llama-server` (212), `kwin_wayland` (79), `DayZLauncher` (129) |
| **`WARM-32768`** | `544` | `true` / `32768` | `18,795.71 MiB` | — | `7,541 MiB` | `llama-server` (212), `kwin_wayland` (40), `DayZLauncher` (205) |

- **Host RSS delta (`WARM-8192` vs `OFF` at startup):** `18,796.78 - 17,206.66 = +1,590.12 MiB` (`1.55 GiB` `[derived]`), matching plan §1.1's `1,590.7 MiB` derived budget (`32` span + `1` exact-repeat slot + `last_logits` + token ledger).
- **VRAM / `cache_slots` note:** Because `DayZLauncher.exe` entered the GPU mid-run (between `WARM-KV8` and `WARM-SPEC`), `WARM-8192` (`592`) and `OFF` (`531`) were not measured at identical background VRAM. In the earlier first run (before `DayZLauncher.exe` started, with constant `llama-server` + `kwin_wayland`), `OFF` and `WARM-32768` both reported `592` slots and `WARM-8192` reported `591` (`0` to `-1` slot fluctuation, `0 B` prefix-cache VRAM overhead).

---

## 8. Unverified Items

- Full `--prefix-cache OFF` re-runs of `tests/test_server_losslessness.py`, `tests/test_server_cancel_parity.py`, and `--eval-teacher-forced` were outside this gate script (driver's responsibility per Slice P3 brief).
- Clean-window (all co-resident GPU apps stopped) measurement of absolute Matrix D TTFT and `cache_slots` parity (`660` ON vs `660` OFF at `f16` KV).
- Slice P0 (`--keep-expert-cache`) is not included on this branch.
