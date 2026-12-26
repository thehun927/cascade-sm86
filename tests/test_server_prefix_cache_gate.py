#!/usr/bin/env python3
"""HARD GATE: Sluice Slice P3 Cross-Request Prefix Cache Bit-Exactness Gate.

Tests the live HTTP server (--serve at ctx=262144, chunk=512, max_bg_promos=1,
cpu_share=1.0, cpu_threads=8, temperature=0.0, return_token_ids=True) across
five sequential server configurations:
  1. WARM-8192  (--prefix-cache --prefix-cache-span 8192)
       - Matrix A: exact-repeat full golden suite (20 prompts)
       - Matrix B: suffix continuation on long_02_needle_8k (9,888 tok) + Turn 2
       - Matrix C: shared 8,192 preamble + 7 core golden chat prompts + k in {1,31,32,64}
       - Matrix D: constructed 69,012-token telemetry stream (68,500 -> 69,012, 256 tok)
       - Negatives 1, 2, 3, 5, 6
  2. WARM-KV8   (--prefix-cache --kv-int8)            -> Matrix E (B + D)
  3. WARM-SPEC  (--prefix-cache --spec-ngram)         -> Matrix E (B + D)
  4. WARM-32768 (--prefix-cache --prefix-cache-span 32768) -> Matrix E span-32768 check vs OFF
  5. OFF        (no prefix-cache flags)               -> cold ref for WARM-32768 + Neg 4

Cold baselines for Matrices A-D (and E on KV8/SPEC) run on the same server with
"cache_prompt": false (plan §5.2). The unflagged OFF server provides the unmodified
cold reference for the span-32768 check and OFF-invariance checks (§5.2/§8.4).

Hard bar (plan §5.3): 100.00% exact token-for-token equality (0 divergences) and
exact usage.prompt_tokens_details.cached_tokens accounting on every case.
Exits non-zero if any case fails.

Disclosures:
  - Matrix D stream is constructed deterministically in-gate (prompt_128k.bin is
    not present on this machine); its SHA-256 over LE32 token IDs is recorded.
  - Negative test 6 adapts plan §8.4.6 (worker error/non-finite injection) to a
    mid-suffix TCP disconnect cancel on WARM-8192 (cancel-parity technique).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENGINE = ROOT / "build/cascade_engine"
MODEL = ROOT / "models/cascade3_iq4nl_qcore_mambaq8.c3k"
TOKENIZER_DIR = ROOT / "models/Nemotron-Labs-Cascade-3-30B-A3B"
GOLDEN_PATH = ROOT / "tests/golden_prompts.json"
DEFAULT_OUT = ROOT / "bench/tinker/sliceP_prefix_cache_gate.json"

HOST = "127.0.0.1"
DEFAULT_PORT = 8091
CTX = 262144
CHUNK = 512
SPAN_DEFAULT = 8192
SPAN_LARGE = 32768
MAX_BG_PROMOS = 1
CPU_SHARE = 1.0
CPU_THREADS = 8
VOCAB_SIZE = 131072

CORE_CHAT_IDS = [
    "chat_01_instruct_short",
    "chat_02_think_logic",
    "chat_03_multiturn_instruct",
    "chat_04_json_structured",
    "chat_05_tool_call",
    "code_02_cuda_sm86",
    "state_01_registers",
]
SYNTH_SUFFIX_KS = [1, 31, 32, 64]

MATRIX_D_PRIME_LEN = 68500
MATRIX_D_FULL_LEN = 69012
MATRIX_D_EXPECTED_CACHED = 65536
MATRIX_D_MAX_TOKENS = 256

PREAMBLE_PARAGRAPH = (
    "Shared agent workspace context block: all downstream reasoning steps must preserve "
    "strict numerical fidelity, exact symbolic citations, and deterministic formatting. "
    "Subsystem invariants include sm_86 Tensor-Core execution, BF16 Mamba-2 state retention, "
    "append-only attention KV caches, and zero-tolerance regression verification across "
    "multi-turn tool-using conversations. Follow repository contracts exactly and report "
    "verified measurements only."
)

USER_FILLER_PARAGRAPH = (
    "Telemetry archive entry for long-context tool-call isolation testing: node rack-04 "
    "reported nominal thermal margins, zero PCIe Gen4 CRC faults, stable NVMe queue depth, "
    "and balanced ring-buffer occupancy throughout the diagnostic sweep window."
)


def env_cuda() -> dict[str, str]:
    env = os.environ.copy()
    cuda_libs = "/opt/cuda/targets/x86_64-linux/lib:/opt/cuda/lib64"
    env["LD_LIBRARY_PATH"] = f"{cuda_libs}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    return env


def query_gpu() -> dict[str, Any]:
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    return {"gpu": gpu, "compute_apps": [a.strip() for a in apps.splitlines() if a.strip()]}


def read_proc_rss_mib(pid: int) -> float | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 2)
    except Exception:
        return None
    return None


def find_worker_pid(srv_pid: int) -> int | None:
    try:
        out = subprocess.check_output(["pgrep", "-P", str(srv_pid)], text=True).strip()
        pids = [int(x) for x in out.splitlines() if x.strip()]
        return pids[0] if pids else None
    except Exception:
        return None


def sample_server_resources(srv_pid: int) -> dict[str, Any]:
    w_pid = find_worker_pid(srv_pid)
    return {
        "server_rss_mib": read_proc_rss_mib(srv_pid),
        "worker_pid": w_pid,
        "worker_rss_mib": read_proc_rss_mib(w_pid) if w_pid is not None else None,
        "gpu": query_gpu(),
    }


def http_get_json(base: str, path: str, timeout: float = 10.0) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(f"{base}{path}", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def http_post_json(base: str, path: str, body: dict[str, Any], timeout: float = 600.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{base}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def open_raw_post(port: int, path: str, body: dict[str, Any]) -> socket.socket:
    raw = json.dumps(body).encode("utf-8")
    hdr = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: {HOST}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(raw)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8")
    s = socket.create_connection((HOST, port), timeout=10.0)
    s.sendall(hdr + raw)
    return s


def wait_port_free(port: int, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((HOST, port))
                return
            except OSError:
                time.sleep(0.1)
    raise RuntimeError(f"Port {HOST}:{port} still in use after {timeout_s}s")


def launch_server(
    engine: Path,
    port: int,
    extra_flags: list[str],
    log_path: Path,
    label: str,
    timeout_s: float = 120.0,
) -> tuple[subprocess.Popen[str], dict[str, Any], list[str], Any]:
    wait_port_free(port)
    cmd = [
        str(engine),
        "--serve",
        str(MODEL),
        "--ctx", str(CTX),
        "--chunk", str(CHUNK),
        "--host", HOST,
        "--port", str(port),
        "--max-bg-promos", str(MAX_BG_PROMOS),
        "--cpu-share", str(CPU_SHARE),
        "--cpu-threads", str(CPU_THREADS),
        *extra_flags,
    ]
    print(f"\n[p3-gate] === Launching {label}: {' '.join(cmd)} ===", flush=True)
    lf = log_path.open("w+", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env_cuda(), stdout=lf, stderr=lf, text=True)
    base = f"http://{HOST}:{port}"
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            lf.flush()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            lf.close()
            raise RuntimeError(f"Server {label} exited prematurely rc={proc.returncode}:\n{tail}")
        try:
            code, data = http_get_json(base, "/health", timeout=2.0)
            if code == 200 and data.get("status") == "ok":
                print(f"[p3-gate] {label} healthy: {data}", flush=True)
                return proc, data, cmd, lf
            last_err = f"HTTP {code}: {data}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.3)
    stop_server(proc, lf, label)
    raise RuntimeError(f"Server {label} did not become healthy within {timeout_s}s: {last_err}")


def stop_server(proc: subprocess.Popen[str], lf: Any, label: str) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10.0)
    try:
        lf.flush()
        lf.close()
    except Exception:
        pass
    print(f"[p3-gate] === Stopped {label} (rc={proc.returncode}) ===", flush=True)


def sha256_le32(ids: list[int]) -> str:
    raw = struct.pack(f"<{len(ids)}i", *ids)
    return hashlib.sha256(raw).hexdigest()


def lcp_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def first_diff_index(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return -1 if len(a) == len(b) else n


def messages_equal_ignore_call_id(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if set(a.keys()) != set(b.keys()):
        return False
    for k in a:
        if k == "tool_calls":
            ta, tb = a[k], b[k]
            if not isinstance(ta, list) or not isinstance(tb, list) or len(ta) != len(tb):
                return False
            for ca, cb in zip(ta, tb):
                if not isinstance(ca, dict) or not isinstance(cb, dict):
                    return False
                if set(ca.keys()) != set(cb.keys()):
                    return False
                for tk in ca:
                    if tk == "id":
                        if not (
                            isinstance(ca[tk], str)
                            and isinstance(cb[tk], str)
                            and ca[tk].startswith("call_")
                            and cb[tk].startswith("call_")
                            and len(ca[tk]) > 5
                            and len(cb[tk]) > 5
                        ):
                            return False
                    elif ca[tk] != cb[tk]:
                        return False
        elif a[k] != b[k]:
            return False
    return True


def count_token_matches(a: list[int], b: list[int]) -> int:
    return sum(1 for x, y in zip(a, b) if x == y)


def extract_cached_tokens(resp: dict[str, Any]) -> tuple[int, bool, str]:
    usage = resp.get("usage", {})
    ptd = usage.get("prompt_tokens_details")
    timings = resp.get("timings", {})
    if not isinstance(ptd, dict) or "cached_tokens" not in ptd:
        return -1, False, "missing usage.prompt_tokens_details.cached_tokens"
    u_ct = ptd["cached_tokens"]
    if not isinstance(u_ct, int) or isinstance(u_ct, bool):
        return -1, False, f"usage cached_tokens not int: {u_ct!r}"
    t_ct = timings.get("cached_tokens")
    if not isinstance(t_ct, int) or isinstance(t_ct, bool):
        return u_ct, False, f"timings cached_tokens not int: {t_ct!r}"
    if u_ct != t_ct:
        return u_ct, False, f"usage cached_tokens ({u_ct}) != timings cached_tokens ({t_ct})"
    pt = usage.get("prompt_tokens", -1)
    if u_ct < 0 or u_ct > pt:
        return u_ct, False, f"cached_tokens ({u_ct}) outside [0, prompt_tokens={pt}]"
    return u_ct, True, ""


def post_checked(
    base: str,
    path: str,
    body: dict[str, Any],
    label: str,
    timeout: float = 600.0,
) -> tuple[dict[str, Any], float, int, bool, str]:
    t0 = time.monotonic()
    code, resp = http_post_json(base, path, body, timeout=timeout)
    wall_s = time.monotonic() - t0
    if code != 200:
        raise RuntimeError(f"[{label}] HTTP {code} on {path}: {resp}")
    ct, ct_schema_ok, ct_err = extract_cached_tokens(resp)
    return resp, wall_s, ct, ct_schema_ok, ct_err


def compare_gen(
    expected_ids: list[int],
    actual_ids: list[int],
    expected_cached: int,
    actual_cached: int,
    ct_schema_ok: bool,
    ct_err: str,
) -> dict[str, Any]:
    exact = (actual_ids == expected_ids)
    diff_idx = first_diff_index(expected_ids, actual_ids)
    matched = count_token_matches(expected_ids, actual_ids)
    cached_ok = ct_schema_ok and (actual_cached == expected_cached)
    out: dict[str, Any] = {
        "expected_cached_tokens": expected_cached,
        "actual_cached_tokens": actual_cached,
        "cached_tokens_ok": cached_ok,
        "cached_tokens_error": ct_err if not ct_schema_ok else (
            "" if actual_cached == expected_cached else f"expected {expected_cached}, got {actual_cached}"
        ),
        "tokens_compared": len(expected_ids),
        "actual_gen_tokens": len(actual_ids),
        "matched_tokens": matched,
        "divergences": 0 if exact else (max(len(expected_ids), len(actual_ids)) - matched),
        "gen_ids_exact": exact,
        "first_diff_step": diff_idx,
        "pass": bool(exact and cached_ok),
    }
    if not exact:
        out["expected_at_diff"] = expected_ids[diff_idx] if 0 <= diff_idx < len(expected_ids) else None
        out["actual_at_diff"] = actual_ids[diff_idx] if 0 <= diff_idx < len(actual_ids) else None
        out["expected_head"] = expected_ids[:16]
        out["actual_head"] = actual_ids[:16]
    return out


def build_constructed_stream(
    tok: Any,
    min_tokens: int,
    tag: str,
    header_text: str,
    offset: int = 0,
) -> tuple[list[int], int]:
    ids: list[int] = list(tok.encode(header_text, add_special_tokens=True))
    i = 1
    while len(ids) < min_tokens:
        j = i + offset
        if tag == "LOG":
            line = (
                f"[LOG-{j:04d}] Subsystem telemetry sweep completed on node rack-{(j % 16) + 1:02d}, "
                f"sensor group {j % 10:02d}: thermal margin nominal at {36.0 + (j % 13) * 0.7:.1f}C, "
                f"PCIe link gen4 x16 CRC errors 0, NVMe queue depth {(j % 12) + 2}, "
                f"ring buffer occupancy {10 + (j * 7) % 75}%, heartbeat drift {j % 3}us.\n"
            )
        else:
            line = (
                f"[ALT-{j:04d}] Alternate workload trace on cluster pod-{(j % 8) + 1:02d}, "
                f"batch {j * 3 + 7}, queue latency {12 + (j * 5) % 40}ms, "
                f"memory pressure {(j * 11) % 80}%, shard {(j * 13) % 32:02d} nominal.\n"
            )
        ids.extend(tok.encode(line, add_special_tokens=False))
        i += 1
    for pos, tid in enumerate(ids):
        if tid < 0 or tid >= VOCAB_SIZE:
            raise ValueError(f"Constructed {tag} token out of range at {pos}: {tid}")
    return ids, i - 1


def encode_chat_local(
    tok: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    enable_thinking: bool = True,
    truncate_history_thinking: bool = False,
) -> list[int]:
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": enable_thinking,
    }
    if truncate_history_thinking:
        kwargs["truncate_history_thinking"] = True
    if tools:
        kwargs["tools"] = tools
    rendered = tok.apply_chat_template(messages, **kwargs)
    return list(tok.encode(rendered, add_special_tokens=False))


def make_preamble_messages(orig_messages: list[dict[str, Any]], preamble_text: str) -> list[dict[str, Any]]:
    msgs = [dict(m) for m in orig_messages]
    if msgs and msgs[0].get("role") == "system":
        msgs[0]["content"] = preamble_text + "\n\n" + str(msgs[0].get("content", ""))
    else:
        msgs.insert(0, {"role": "system", "content": preamble_text})
    return msgs


def build_shared_preamble(tok: Any, prompts_by_id: dict[str, dict[str, Any]], target_min: int = 8600) -> tuple[str, int]:
    # Find repeat count such that every core prompt reaches >= target_min rendered tokens.
    reps = 80
    while True:
        preamble = "\n\n".join([PREAMBLE_PARAGRAPH] * reps)
        min_len = min(
            len(
                encode_chat_local(
                    tok,
                    make_preamble_messages(prompts_by_id[pid]["messages"], preamble),
                    tools=prompts_by_id[pid].get("tools"),
                    enable_thinking=prompts_by_id[pid].get("enable_thinking", True),
                )
            )
            for pid in CORE_CHAT_IDS
        )
        if min_len >= target_min:
            return preamble, reps
        reps += 5
        if reps > 400:
            raise RuntimeError(f"Failed to reach {target_min} tokens for shared preamble (min_len={min_len})")


def build_long_user_filler(tok: Any, tool_prompt: dict[str, Any], target_min: int = 8600) -> str:
    reps = 100
    orig_user = str(tool_prompt["messages"][1]["content"])
    while True:
        filler = "\n".join([USER_FILLER_PARAGRAPH] * reps)
        msgs = [
            dict(tool_prompt["messages"][0]),
            {"role": "user", "content": filler + "\n\n" + orig_user},
        ]
        n = len(
            encode_chat_local(
                tok,
                msgs,
                tools=tool_prompt.get("tools"),
                enable_thinking=tool_prompt.get("enable_thinking", True),
            )
        )
        if n >= target_min:
            return filler
        reps += 10
        if reps > 500:
            raise RuntimeError(f"Failed to reach {target_min} tokens for user filler (n={n})")


def build_golden_request(p: dict[str, Any], cache_prompt: bool | None) -> tuple[str, dict[str, Any]]:
    if p["mode"] == "raw":
        path = "/v1/completions"
        body: dict[str, Any] = {
            "model": "cascade-3",
            "prompt": p["text"],
            "max_tokens": p["max_new_tokens"],
            "add_special_tokens": p.get("add_special_tokens", True),
            "temperature": 0.0,
            "return_token_ids": True,
        }
    else:
        path = "/v1/chat/completions"
        body = {
            "model": "cascade-3",
            "messages": p["messages"],
            "max_tokens": p["max_new_tokens"],
            "chat_template_kwargs": {"enable_thinking": p.get("enable_thinking", True)},
            "temperature": 0.0,
            "return_token_ids": True,
        }
        if "tools" in p:
            body["tools"] = p["tools"]
    if cache_prompt is not None:
        body["cache_prompt"] = cache_prompt
    return path, body


def summarize_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(cases)
    passed = sum(1 for c in cases if c.get("pass"))
    toks = sum(int(c.get("tokens_compared", 0)) for c in cases)
    matched = sum(int(c.get("matched_tokens", 0)) for c in cases)
    divs = sum(int(c.get("divergences", 0)) for c in cases)
    cached_ok = sum(1 for c in cases if c.get("cached_tokens_ok"))
    return {
        "cases": n,
        "cases_passed": passed,
        "tokens_compared": toks,
        "matched_tokens": matched,
        "divergences": divs,
        "cached_tokens_assertions_passed": cached_ok,
        "pass": (passed == n and divs == 0 and cached_ok == n),
    }


def run_matrix_a(base: str, golden: dict[str, Any]) -> dict[str, Any]:
    print("\n[p3-gate] --- Matrix A: Exact-repeat full golden suite (20 prompts) ---", flush=True)
    cases: list[dict[str, Any]] = []
    for p in golden["prompts"]:
        pid = p["id"]
        expected_in = list(p["input_ids"])
        path, cold_body = build_golden_request(p, cache_prompt=False)
        _, warm_body = build_golden_request(p, cache_prompt=None)

        r_cold, w_cold, ct_cold, ok_cold, err_cold = post_checked(base, path, cold_body, f"A:{pid}:cold")
        r_t1, w_t1, ct_t1, ok_t1, err_t1 = post_checked(base, path, warm_body, f"A:{pid}:warm1")
        r_t2, w_t2, ct_t2, ok_t2, err_t2 = post_checked(base, path, warm_body, f"A:{pid}:warm2")

        cold_in = list(r_cold.get("prompt_token_ids", []))
        cold_gen = list(r_cold["choices"][0].get("token_ids", []))
        t1_gen = list(r_t1["choices"][0].get("token_ids", []))
        t2_gen = list(r_t2["choices"][0].get("token_ids", []))

        in_exact = (cold_in == expected_in and list(r_t2.get("prompt_token_ids", [])) == expected_in)
        cold_ct_ok = ok_cold and (ct_cold == 0)
        t1_cmp = compare_gen(cold_gen, t1_gen, 0, ct_t1, ok_t1, err_t1)
        t2_cmp = compare_gen(cold_gen, t2_gen, len(expected_in), ct_t2, ok_t2, err_t2)

        cold_ch = r_cold["choices"][0]
        t2_ch = r_t2["choices"][0]
        finish_exact = (cold_ch.get("finish_reason") == t2_ch.get("finish_reason"))
        payload_exact = True
        if p["mode"] == "chat":
            payload_exact = messages_equal_ignore_call_id(cold_ch.get("message", {}), t2_ch.get("message", {}))
        else:
            payload_exact = (cold_ch.get("text") == t2_ch.get("text"))

        row_pass = bool(in_exact and cold_ct_ok and t1_cmp["pass"] and t2_cmp["pass"] and finish_exact and payload_exact)
        rec: dict[str, Any] = {
            "id": pid,
            "mode": p["mode"],
            "prompt_tokens": len(expected_in),
            "prompt_ids_exact": in_exact,
            "cold_cached_tokens": ct_cold,
            "cold_cached_ok": cold_ct_ok,
            "cold_cached_error": err_cold if not ok_cold else ("" if ct_cold == 0 else f"expected 0, got {ct_cold}"),
            "warm_t1": {
                "expected_cached_tokens": 0,
                "actual_cached_tokens": ct_t1,
                "cached_tokens_ok": t1_cmp["cached_tokens_ok"],
                "gen_ids_exact": t1_cmp["gen_ids_exact"],
                "first_diff_step": t1_cmp["first_diff_step"],
                "wall_s": round(w_t1, 3),
                "timings": r_t1.get("timings"),
            },
            "warm_t2": {
                **t2_cmp,
                "finish_reason_exact": finish_exact,
                "payload_exact": payload_exact,
                "wall_s": round(w_t2, 3),
                "timings": r_t2.get("timings"),
                "usage": r_t2.get("usage"),
            },
            "cold_wall_s": round(w_cold, 3),
            "tokens_compared": t2_cmp["tokens_compared"],
            "matched_tokens": t2_cmp["matched_tokens"],
            "divergences": t2_cmp["divergences"] + t1_cmp["divergences"],
            "cached_tokens_ok": bool(cold_ct_ok and t1_cmp["cached_tokens_ok"] and t2_cmp["cached_tokens_ok"]),
            "pass": row_pass,
        }
        cases.append(rec)
        print(
            f"[p3-gate] A {pid:26s} P={len(expected_in):5d} cold_ct={ct_cold} t1_ct={ct_t1} "
            f"t2_ct={ct_t2} gen={t2_cmp['matched_tokens']}/{t2_cmp['tokens_compared']} "
            f"t1_exact={t1_cmp['gen_ids_exact']} t2_exact={t2_cmp['gen_ids_exact']} | "
            f"{'PASS' if row_pass else 'FAIL'}",
            flush=True,
        )
    summary = summarize_cases(cases)
    print(f"[p3-gate] Matrix A summary: {summary}", flush=True)
    return {"summary": summary, "cases": cases}


def run_matrix_b(base: str, long_02: dict[str, Any], label: str) -> dict[str, Any]:
    print(f"\n[p3-gate] --- Matrix B ({label}): long_02_needle_8k suffix continuation + Turn 2 ---", flush=True)
    expected_in = list(long_02["input_ids"])
    enable_thinking = long_02.get("enable_thinking", True)
    max_tok = int(long_02["max_new_tokens"])

    cold1_body: dict[str, Any] = {
        "model": "cascade-3",
        "messages": long_02["messages"],
        "max_tokens": max_tok,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "temperature": 0.0,
        "return_token_ids": True,
        "cache_prompt": False,
    }
    r_cold1, w_cold1, ct_cold1, ok_cold1, err_cold1 = post_checked(base, "/v1/chat/completions", cold1_body, f"B:{label}:cold1")
    cold1_in = list(r_cold1.get("prompt_token_ids", []))
    cold1_gen = list(r_cold1["choices"][0].get("token_ids", []))
    cold1_msg = r_cold1["choices"][0]["message"]
    cold1_finish = r_cold1["choices"][0].get("finish_reason")
    reply1_text = cold1_msg.get("content") or ""

    t2_messages = list(long_02["messages"]) + [
        {"role": "assistant", "content": reply1_text},
        {"role": "user", "content": "What was the passkey you found? Answer with only the passkey."},
    ]
    cold2_body: dict[str, Any] = {
        "model": "cascade-3",
        "messages": t2_messages,
        "max_tokens": max_tok,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "temperature": 0.0,
        "return_token_ids": True,
        "cache_prompt": False,
    }
    r_cold2, w_cold2, ct_cold2, ok_cold2, err_cold2 = post_checked(base, "/v1/chat/completions", cold2_body, f"B:{label}:cold2")
    cold2_in = list(r_cold2.get("prompt_token_ids", []))
    cold2_gen = list(r_cold2["choices"][0].get("token_ids", []))
    cold2_msg = r_cold2["choices"][0]["message"]
    cold2_finish = r_cold2["choices"][0].get("finish_reason")

    # Prime via /v1/completions with frozen input_ids[:8500] (captures 8192 checkpoint).
    prime_body = {
        "model": "cascade-3",
        "prompt": expected_in[:8500],
        "max_tokens": 1,
        "temperature": 0.0,
        "return_token_ids": True,
    }
    r_prime, w_prime, ct_prime, ok_prime, err_prime = post_checked(base, "/v1/completions", prime_body, f"B:{label}:prime")

    warm1_body = dict(cold1_body)
    warm1_body.pop("cache_prompt", None)
    r_warm1, w_warm1, ct_warm1, ok_warm1, err_warm1 = post_checked(base, "/v1/chat/completions", warm1_body, f"B:{label}:warm1")
    warm1_in = list(r_warm1.get("prompt_token_ids", []))
    warm1_gen = list(r_warm1["choices"][0].get("token_ids", []))
    cmp1 = compare_gen(cold1_gen, warm1_gen, SPAN_DEFAULT, ct_warm1, ok_warm1, err_warm1)
    msg1_exact = (
        messages_equal_ignore_call_id(r_warm1["choices"][0]["message"], cold1_msg)
        and r_warm1["choices"][0].get("finish_reason") == cold1_finish
    )

    warm2_body = dict(cold2_body)
    warm2_body.pop("cache_prompt", None)
    r_warm2, w_warm2, ct_warm2, ok_warm2, err_warm2 = post_checked(base, "/v1/chat/completions", warm2_body, f"B:{label}:warm2")
    warm2_in = list(r_warm2.get("prompt_token_ids", []))
    warm2_gen = list(r_warm2["choices"][0].get("token_ids", []))
    cmp2 = compare_gen(cold2_gen, warm2_gen, SPAN_DEFAULT, ct_warm2, ok_warm2, err_warm2)
    msg2_exact = (
        messages_equal_ignore_call_id(r_warm2["choices"][0]["message"], cold2_msg)
        and r_warm2["choices"][0].get("finish_reason") == cold2_finish
    )

    cold1_ok = ok_cold1 and ct_cold1 == 0 and cold1_in == expected_in
    cold2_ok = ok_cold2 and ct_cold2 == 0
    prime_ok = ok_prime and ct_prime == 0
    case1_pass = bool(cold1_ok and prime_ok and warm1_in == expected_in and cmp1["pass"] and msg1_exact)
    case2_pass = bool(cold2_ok and prime_ok and warm2_in == cold2_in and cmp2["pass"] and msg2_exact)

    cases = [
        {
            "id": "long_02_needle_8k_turn1",
            "prompt_tokens": len(expected_in),
            "prime_tokens": 8500,
            "prime_cached_tokens": ct_prime,
            "cold_cached_tokens": ct_cold1,
            "prompt_ids_exact": (cold1_in == expected_in and warm1_in == expected_in),
            "msg_and_finish_exact": msg1_exact,
            "cold_wall_s": round(w_cold1, 3),
            "warm_wall_s": round(w_warm1, 3),
            "prime_wall_s": round(w_prime, 3),
            "warm_timings": r_warm1.get("timings"),
            "cold_timings": r_cold1.get("timings"),
            **cmp1,
            "cached_tokens_ok": bool(cold1_ok and prime_ok and cmp1["cached_tokens_ok"]),
            "pass": case1_pass,
        },
        {
            "id": "long_02_needle_8k_turn2",
            "prompt_tokens": len(cold2_in),
            "cold_cached_tokens": ct_cold2,
            "prompt_ids_exact": (warm2_in == cold2_in),
            "msg_and_finish_exact": msg2_exact,
            "cold_reply_text": cold2_msg.get("content"),
            "cold_wall_s": round(w_cold2, 3),
            "warm_wall_s": round(w_warm2, 3),
            "warm_timings": r_warm2.get("timings"),
            "cold_timings": r_cold2.get("timings"),
            **cmp2,
            "cached_tokens_ok": bool(cold2_ok and prime_ok and cmp2["cached_tokens_ok"]),
            "pass": case2_pass,
        },
    ]
    summary = summarize_cases(cases)
    for c in cases:
        print(
            f"[p3-gate] B({label}) {c['id']:26s} P={c['prompt_tokens']} "
            f"cached={c['actual_cached_tokens']}/{c['expected_cached_tokens']} "
            f"gen={c['matched_tokens']}/{c['tokens_compared']} | {'PASS' if c['pass'] else 'FAIL'}",
            flush=True,
        )
    return {"summary": summary, "cases": cases}


def run_matrix_c(
    base: str,
    prompts_by_id: dict[str, dict[str, Any]],
    preamble_text: str,
    preamble_reps: int,
    d_ids: list[int],
) -> dict[str, Any]:
    print("\n[p3-gate] --- Matrix C: Shared 8,192 preamble + 7 core prompts + synthetic short suffixes ---", flush=True)
    cases: list[dict[str, Any]] = []
    shared_prefix_ref: list[int] | None = None
    shared_prefix_ok = True

    for pid in CORE_CHAT_IDS:
        p = prompts_by_id[pid]
        msgs = make_preamble_messages(p["messages"], preamble_text)
        cold_body: dict[str, Any] = {
            "model": "cascade-3",
            "messages": msgs,
            "max_tokens": p["max_new_tokens"],
            "chat_template_kwargs": {"enable_thinking": p.get("enable_thinking", True)},
            "temperature": 0.0,
            "return_token_ids": True,
            "cache_prompt": False,
        }
        if "tools" in p:
            cold_body["tools"] = p["tools"]

        r_cold, w_cold, ct_cold, ok_cold, err_cold = post_checked(base, "/v1/chat/completions", cold_body, f"C:{pid}:cold")
        p_ids = list(r_cold.get("prompt_token_ids", []))
        cold_gen = list(r_cold["choices"][0].get("token_ids", []))
        if shared_prefix_ref is None:
            shared_prefix_ref = p_ids[:SPAN_DEFAULT]
        elif p_ids[:SPAN_DEFAULT] != shared_prefix_ref:
            shared_prefix_ok = False

        # Prime exact 8,192-token prefix.
        r_prime, w_prime, ct_prime, ok_prime, err_prime = post_checked(
            base,
            "/v1/completions",
            {
                "model": "cascade-3",
                "prompt": p_ids[:SPAN_DEFAULT],
                "max_tokens": 1,
                "temperature": 0.0,
                "return_token_ids": True,
            },
            f"C:{pid}:prime",
        )

        warm_body = dict(cold_body)
        warm_body.pop("cache_prompt", None)
        r_warm, w_warm, ct_warm, ok_warm, err_warm = post_checked(base, "/v1/chat/completions", warm_body, f"C:{pid}:warm")
        warm_in = list(r_warm.get("prompt_token_ids", []))
        warm_gen = list(r_warm["choices"][0].get("token_ids", []))
        cmp_r = compare_gen(cold_gen, warm_gen, SPAN_DEFAULT, ct_warm, ok_warm, err_warm)
        msg_exact = (
            messages_equal_ignore_call_id(r_warm["choices"][0]["message"], r_cold["choices"][0]["message"])
            and r_warm["choices"][0].get("finish_reason") == r_cold["choices"][0].get("finish_reason")
        )
        gt_8192 = len(p_ids) > SPAN_DEFAULT
        cold_ok = ok_cold and ct_cold == 0
        prime_ok = ok_prime and ct_prime == 0
        row_pass = bool(gt_8192 and cold_ok and prime_ok and warm_in == p_ids and cmp_r["pass"] and msg_exact)
        cases.append({
            "id": f"preamble_{pid}",
            "kind": "chat_preamble",
            "prompt_tokens": len(p_ids),
            "suffix_tokens": len(p_ids) - SPAN_DEFAULT,
            "cold_cached_tokens": ct_cold,
            "prime_cached_tokens": ct_prime,
            "prompt_ids_exact": (warm_in == p_ids),
            "msg_and_finish_exact": msg_exact,
            "cold_wall_s": round(w_cold, 3),
            "prime_wall_s": round(w_prime, 3),
            "warm_wall_s": round(w_warm, 3),
            "warm_timings": r_warm.get("timings"),
            **cmp_r,
            "cached_tokens_ok": bool(cold_ok and prime_ok and cmp_r["cached_tokens_ok"]),
            "pass": row_pass,
        })
        print(
            f"[p3-gate] C preamble_{pid:26s} P={len(p_ids)} suf={len(p_ids)-SPAN_DEFAULT} "
            f"cached={ct_warm}/{SPAN_DEFAULT} gen={cmp_r['matched_tokens']}/{cmp_r['tokens_compared']} | "
            f"{'PASS' if row_pass else 'FAIL'}",
            flush=True,
        )

    # Synthetic short suffixes k in {1, 31, 32, 64}
    s_stream = d_ids[: SPAN_DEFAULT + 64]
    for k in SYNTH_SUFFIX_KS:
        full_s = s_stream[: SPAN_DEFAULT + k]
        r_cold, w_cold, ct_cold, ok_cold, err_cold = post_checked(
            base,
            "/v1/completions",
            {
                "model": "cascade-3",
                "prompt": full_s,
                "max_tokens": 64,
                "temperature": 0.0,
                "return_token_ids": True,
                "cache_prompt": False,
            },
            f"C:synth_k{k}:cold",
        )
        cold_gen = list(r_cold["choices"][0].get("token_ids", []))
        r_prime, w_prime, ct_prime, ok_prime, err_prime = post_checked(
            base,
            "/v1/completions",
            {
                "model": "cascade-3",
                "prompt": s_stream[:SPAN_DEFAULT],
                "max_tokens": 1,
                "temperature": 0.0,
                "return_token_ids": True,
            },
            f"C:synth_k{k}:prime",
        )
        r_warm, w_warm, ct_warm, ok_warm, err_warm = post_checked(
            base,
            "/v1/completions",
            {
                "model": "cascade-3",
                "prompt": full_s,
                "max_tokens": 64,
                "temperature": 0.0,
                "return_token_ids": True,
            },
            f"C:synth_k{k}:warm",
        )
        warm_gen = list(r_warm["choices"][0].get("token_ids", []))
        cmp_r = compare_gen(cold_gen, warm_gen, SPAN_DEFAULT, ct_warm, ok_warm, err_warm)
        cold_ok = ok_cold and ct_cold == 0
        prime_ok = ok_prime and ct_prime == 0
        row_pass = bool(cold_ok and prime_ok and cmp_r["pass"])
        cases.append({
            "id": f"synth_suffix_k{k}",
            "kind": "synthetic_short_suffix",
            "prompt_tokens": len(full_s),
            "suffix_tokens": k,
            "cold_cached_tokens": ct_cold,
            "prime_cached_tokens": ct_prime,
            "cold_wall_s": round(w_cold, 3),
            "prime_wall_s": round(w_prime, 3),
            "warm_wall_s": round(w_warm, 3),
            "warm_timings": r_warm.get("timings"),
            **cmp_r,
            "cached_tokens_ok": bool(cold_ok and prime_ok and cmp_r["cached_tokens_ok"]),
            "pass": row_pass,
        })
        print(
            f"[p3-gate] C synth_suffix_k{k:<3d}                P={len(full_s)} suf={k} "
            f"cached={ct_warm}/{SPAN_DEFAULT} gen={cmp_r['matched_tokens']}/{cmp_r['tokens_compared']} | "
            f"{'PASS' if row_pass else 'FAIL'}",
            flush=True,
        )

    summary = summarize_cases(cases)
    summary["shared_prefix_8192_identical"] = shared_prefix_ok
    if not shared_prefix_ok:
        summary["pass"] = False
    print(f"[p3-gate] Matrix C summary: {summary}", flush=True)
    return {"preamble_repeats": preamble_reps, "shared_prefix_8192_identical": shared_prefix_ok, "summary": summary, "cases": cases}


def run_matrix_d(
    base: str,
    d_ids: list[int],
    label: str,
    cold_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    print(f"\n[p3-gate] --- Matrix D ({label}): 68.5k -> 69,012 continuation ({MATRIX_D_MAX_TOKENS} tok) ---", flush=True)
    full_ids = d_ids[:MATRIX_D_FULL_LEN]
    prime_ids = d_ids[:MATRIX_D_PRIME_LEN]

    if cold_override is None:
        r_cold, w_cold, ct_cold, ok_cold, err_cold = post_checked(
            base,
            "/v1/completions",
            {
                "model": "cascade-3",
                "prompt": full_ids,
                "max_tokens": MATRIX_D_MAX_TOKENS,
                "temperature": 0.0,
                "return_token_ids": True,
                "cache_prompt": False,
            },
            f"D:{label}:cold",
        )
        cold_gen = list(r_cold["choices"][0].get("token_ids", []))
        cold_timings = r_cold.get("timings", {})
        cold_ok = ok_cold and ct_cold == 0
    else:
        r_cold = cold_override["resp"]
        w_cold = cold_override["wall_s"]
        ct_cold = cold_override["cached_tokens"]
        cold_gen = list(cold_override["gen_ids"])
        cold_timings = r_cold.get("timings", {})
        cold_ok = cold_override["ok"]

    r_t1, w_t1, ct_t1, ok_t1, err_t1 = post_checked(
        base,
        "/v1/completions",
        {
            "model": "cascade-3",
            "prompt": prime_ids,
            "max_tokens": 1,
            "temperature": 0.0,
            "return_token_ids": True,
        },
        f"D:{label}:warm_t1",
    )
    r_t2, w_t2, ct_t2, ok_t2, err_t2 = post_checked(
        base,
        "/v1/completions",
        {
            "model": "cascade-3",
            "prompt": full_ids,
            "max_tokens": MATRIX_D_MAX_TOKENS,
            "temperature": 0.0,
            "return_token_ids": True,
        },
        f"D:{label}:warm_t2",
    )
    warm_gen = list(r_t2["choices"][0].get("token_ids", []))
    cmp_r = compare_gen(cold_gen, warm_gen, MATRIX_D_EXPECTED_CACHED, ct_t2, ok_t2, err_t2)
    t1_ok = ok_t1 and ct_t1 == 0
    row_pass = bool(cold_ok and t1_ok and cmp_r["pass"])

    cold_pf_s = float(cold_timings.get("prefill_s", 0.0)) + float(cold_timings.get("seed_s", 0.0))
    warm_timings = r_t2.get("timings", {})
    warm_pf_s = (
        float(warm_timings.get("prefill_s", 0.0))
        + float(warm_timings.get("seed_s", 0.0))
        + float(warm_timings.get("restore_s", 0.0))
    )
    ttft_speedup = round(cold_pf_s / warm_pf_s, 2) if warm_pf_s > 0 else None
    wall_speedup = round(w_cold / w_t2, 2) if w_t2 > 0 else None

    case = {
        "id": f"matrix_d_{label}",
        "prompt_tokens": MATRIX_D_FULL_LEN,
        "prime_tokens": MATRIX_D_PRIME_LEN,
        "cold_source": "OFF server (unflagged)" if cold_override is not None else "same server (cache_prompt=false)",
        "cold_cached_tokens": ct_cold,
        "warm_t1_cached_tokens": ct_t1,
        "cold_wall_s": round(w_cold, 3),
        "warm_t1_wall_s": round(w_t1, 3),
        "warm_t2_wall_s": round(w_t2, 3),
        "cold_timings": cold_timings,
        "warm_t1_timings": r_t1.get("timings"),
        "warm_t2_timings": warm_timings,
        "warm_t2_usage": r_t2.get("usage"),
        "cold_prefill_plus_seed_s": round(cold_pf_s, 4),
        "warm_prefill_plus_seed_plus_restore_s": round(warm_pf_s, 4),
        "ttft_speedup_x": ttft_speedup,
        "wall_speedup_x": wall_speedup,
        **cmp_r,
        "cached_tokens_ok": bool(cold_ok and t1_ok and cmp_r["cached_tokens_ok"]),
        "pass": row_pass,
    }
    print(
        f"[p3-gate] D({label}) cached={ct_t2}/{MATRIX_D_EXPECTED_CACHED} "
        f"gen={cmp_r['matched_tokens']}/{cmp_r['tokens_compared']} "
        f"cold_wall={w_cold:.2f}s warm_t2_wall={w_t2:.2f}s "
        f"cold_pf={cold_pf_s:.2f}s warm_pf+rst={warm_pf_s:.2f}s ({ttft_speedup}x) | "
        f"{'PASS' if row_pass else 'FAIL'}",
        flush=True,
    )
    return {"summary": summarize_cases([case]), "cases": [case], "cold_gen_ids": cold_gen}


def run_negatives_warm(
    base: str,
    port: int,
    log_path: Path,
    d_ids: list[int],
    alt_ids: list[int],
    prompts_by_id: dict[str, dict[str, Any]],
    preamble_text: str,
    long_user_filler: str,
) -> dict[str, Any]:
    print("\n[p3-gate] --- Negative & isolation tests on WARM-8192 (1, 2, 3, 5, 6) ---", flush=True)
    results: dict[str, Any] = {}

    # Neg 1: Divergence points on 20k prompt from D stream (idx 0 -> 0, idx 10 -> 0, idx 10000 -> 8192)
    base_20k = d_ids[:20000]
    neg1_cases: list[dict[str, Any]] = []
    for edit_idx, exp_cached in [(0, 0), (10, 0), (10000, SPAN_DEFAULT)]:
        var = list(base_20k)
        var[edit_idx] = 1000 if var[edit_idx] != 1000 else 1001
        assert var[edit_idx] != base_20k[edit_idx]

        r_cold, _, ct_cold, ok_cold, _ = post_checked(
            base,
            "/v1/completions",
            {"model": "cascade-3", "prompt": var, "max_tokens": 64, "temperature": 0.0, "return_token_ids": True, "cache_prompt": False},
            f"Neg1:idx{edit_idx}:cold",
        )
        cold_gen = list(r_cold["choices"][0].get("token_ids", []))

        # Prime full unedited 20k prompt (cold evicted slot so prime is a fresh cold fill).
        r_prime, _, ct_prime, ok_prime, _ = post_checked(
            base,
            "/v1/completions",
            {"model": "cascade-3", "prompt": base_20k, "max_tokens": 1, "temperature": 0.0, "return_token_ids": True},
            f"Neg1:idx{edit_idx}:prime",
        )
        r_warm, _, ct_warm, ok_warm, err_warm = post_checked(
            base,
            "/v1/completions",
            {"model": "cascade-3", "prompt": var, "max_tokens": 64, "temperature": 0.0, "return_token_ids": True},
            f"Neg1:idx{edit_idx}:warm",
        )
        warm_gen = list(r_warm["choices"][0].get("token_ids", []))
        cmp_r = compare_gen(cold_gen, warm_gen, exp_cached, ct_warm, ok_warm, err_warm)
        row_pass = bool(ok_cold and ct_cold == 0 and ok_prime and ct_prime == 0 and cmp_r["pass"])
        neg1_cases.append({
            "id": f"diverge_idx_{edit_idx}",
            "edit_index": edit_idx,
            "cold_cached_tokens": ct_cold,
            "prime_cached_tokens": ct_prime,
            **cmp_r,
            "cached_tokens_ok": bool(ok_cold and ct_cold == 0 and ok_prime and ct_prime == 0 and cmp_r["cached_tokens_ok"]),
            "pass": row_pass,
        })
        print(
            f"[p3-gate] Neg1 diverge@{edit_idx:5d} cached={ct_warm}/{exp_cached} "
            f"gen={cmp_r['matched_tokens']}/{cmp_r['tokens_compared']} | {'PASS' if row_pass else 'FAIL'}",
            flush=True,
        )
    results["neg1_divergence_points"] = {"summary": summarize_cases(neg1_cases), "cases": neg1_cases}

    # Neg 2: History / template mutations (chat)
    chat03 = prompts_by_id["chat_03_multiturn_instruct"]
    chat03_msgs = make_preamble_messages(chat03["messages"], preamble_text)
    neg2_cases: list[dict[str, Any]] = []

    # 2(a): Edit messages[1].content on Turn 2
    chat03_edited_msgs = [dict(m) for m in chat03_msgs]
    chat03_edited_msgs[1] = {
        "role": "user",
        "content": "Remember three numbers: alpha=23, beta=51, gamma=11.",
    }
    r_2a_cold, _, ct_2a_cold, ok_2a_cold, _ = post_checked(
        base,
        "/v1/chat/completions",
        {
            "model": "cascade-3",
            "messages": chat03_edited_msgs,
            "max_tokens": chat03["max_new_tokens"],
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0.0,
            "return_token_ids": True,
            "cache_prompt": False,
        },
        "Neg2a:cold_edited",
    )
    cold_2a_gen = list(r_2a_cold["choices"][0].get("token_ids", []))
    # Prime unedited, verify unedited Turn-2 exact repeat hits full prompt_tokens
    r_2a_prime, _, ct_2a_prime, ok_2a_prime, _ = post_checked(
        base,
        "/v1/chat/completions",
        {
            "model": "cascade-3",
            "messages": chat03_msgs,
            "max_tokens": 1,
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0.0,
            "return_token_ids": True,
        },
        "Neg2a:prime_unedited",
    )
    unedited_len = len(r_2a_prime["prompt_token_ids"])
    r_2a_repeat, _, ct_2a_repeat, ok_2a_repeat, _ = post_checked(
        base,
        "/v1/chat/completions",
        {
            "model": "cascade-3",
            "messages": chat03_msgs,
            "max_tokens": 1,
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0.0,
            "return_token_ids": True,
        },
        "Neg2a:repeat_unedited",
    )
    # Now send edited messages[1].content
    r_2a_warm, _, ct_2a_warm, ok_2a_warm, err_2a_warm = post_checked(
        base,
        "/v1/chat/completions",
        {
            "model": "cascade-3",
            "messages": chat03_edited_msgs,
            "max_tokens": chat03["max_new_tokens"],
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0.0,
            "return_token_ids": True,
        },
        "Neg2a:warm_edited",
    )
    warm_2a_gen = list(r_2a_warm["choices"][0].get("token_ids", []))
    cmp_2a = compare_gen(cold_2a_gen, warm_2a_gen, SPAN_DEFAULT, ct_2a_warm, ok_2a_warm, err_2a_warm)
    dropped_2a = (ct_2a_warm < ct_2a_repeat)
    pass_2a = bool(
        ok_2a_cold and ct_2a_cold == 0 and ok_2a_prime and ct_2a_prime == 0
        and ok_2a_repeat and ct_2a_repeat == unedited_len and dropped_2a and cmp_2a["pass"]
    )
    neg2_cases.append({
        "id": "edit_messages_1_content",
        "unedited_prompt_tokens": unedited_len,
        "unedited_turn2_cached": ct_2a_repeat,
        "dropped_below_unedited": dropped_2a,
        "edited_lcp_vs_unedited": lcp_len(r_2a_prime["prompt_token_ids"], r_2a_cold["prompt_token_ids"]),
        **cmp_2a,
        "cached_tokens_ok": bool(ok_2a_repeat and ct_2a_repeat == unedited_len and dropped_2a and cmp_2a["cached_tokens_ok"]),
        "pass": pass_2a,
    })
    print(
        f"[p3-gate] Neg2a edit_msg1   unedited_cached={ct_2a_repeat} -> edited_cached={ct_2a_warm} "
        f"gen={cmp_2a['matched_tokens']}/{cmp_2a['tokens_compared']} | {'PASS' if pass_2a else 'FAIL'}",
        flush=True,
    )

    # 2(b): truncate_history_thinking: true on Turn 2 (include reasoning_content in messages[2] so template rewrites it)
    chat03_think_msgs = [dict(m) for m in chat03_msgs]
    chat03_think_msgs[2] = {
        "role": "assistant",
        "reasoning_content": "Let me record alpha=17, beta=42, and gamma=9 carefully before replying.",
        "content": chat03_msgs[2]["content"],
    }
    r_2b_cold, _, ct_2b_cold, ok_2b_cold, _ = post_checked(
        base,
        "/v1/chat/completions",
        {
            "model": "cascade-3",
            "messages": chat03_think_msgs,
            "max_tokens": chat03["max_new_tokens"],
            "chat_template_kwargs": {"enable_thinking": False, "truncate_history_thinking": True},
            "temperature": 0.0,
            "return_token_ids": True,
            "cache_prompt": False,
        },
        "Neg2b:cold_trunc",
    )
    cold_2b_in = list(r_2b_cold["prompt_token_ids"])
    cold_2b_gen = list(r_2b_cold["choices"][0].get("token_ids", []))
    # Prime with truncate_history_thinking: false (default)
    r_2b_prime, _, ct_2b_prime, ok_2b_prime, _ = post_checked(
        base,
        "/v1/chat/completions",
        {
            "model": "cascade-3",
            "messages": chat03_think_msgs,
            "max_tokens": 1,
            "chat_template_kwargs": {"enable_thinking": False, "truncate_history_thinking": False},
            "temperature": 0.0,
            "return_token_ids": True,
        },
        "Neg2b:prime_untrunc",
    )
    prime_2b_in = list(r_2b_prime["prompt_token_ids"])
    prompt_mutated_2b = (prime_2b_in != cold_2b_in)
    r_2b_warm, _, ct_2b_warm, ok_2b_warm, err_2b_warm = post_checked(
        base,
        "/v1/chat/completions",
        {
            "model": "cascade-3",
            "messages": chat03_think_msgs,
            "max_tokens": chat03["max_new_tokens"],
            "chat_template_kwargs": {"enable_thinking": False, "truncate_history_thinking": True},
            "temperature": 0.0,
            "return_token_ids": True,
        },
        "Neg2b:warm_trunc",
    )
    warm_2b_gen = list(r_2b_warm["choices"][0].get("token_ids", []))
    cmp_2b = compare_gen(cold_2b_gen, warm_2b_gen, SPAN_DEFAULT, ct_2b_warm, ok_2b_warm, err_2b_warm)
    pass_2b = bool(ok_2b_cold and ct_2b_cold == 0 and ok_2b_prime and ct_2b_prime == 0 and prompt_mutated_2b and cmp_2b["pass"])
    neg2_cases.append({
        "id": "truncate_history_thinking_true",
        "prime_prompt_tokens": len(prime_2b_in),
        "trunc_prompt_tokens": len(cold_2b_in),
        "prompt_mutated": prompt_mutated_2b,
        "lcp_vs_prime": lcp_len(prime_2b_in, cold_2b_in),
        **cmp_2b,
        "cached_tokens_ok": bool(ok_2b_cold and ct_2b_cold == 0 and ok_2b_prime and ct_2b_prime == 0 and cmp_2b["cached_tokens_ok"]),
        "pass": pass_2b,
    })
    print(
        f"[p3-gate] Neg2b trunc_think mutated={prompt_mutated_2b} cached={ct_2b_warm}/{SPAN_DEFAULT} "
        f"gen={cmp_2b['matched_tokens']}/{cmp_2b['tokens_compared']} | {'PASS' if pass_2b else 'FAIL'}",
        flush=True,
    )

    # 2(c): tool_choice: "none" after tools-bearing Turn 1 (long user filler so # Tools sits before token 8192!)
    chat05 = prompts_by_id["chat_05_tool_call"]
    chat05_long_msgs = [
        dict(chat05["messages"][0]),
        {"role": "user", "content": long_user_filler + "\n\n" + str(chat05["messages"][1]["content"])},
    ]
    r_2c_cold, _, ct_2c_cold, ok_2c_cold, _ = post_checked(
        base,
        "/v1/chat/completions",
        {
            "model": "cascade-3",
            "messages": chat05_long_msgs,
            "tools": chat05["tools"],
            "tool_choice": "none",
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0.0,
            "return_token_ids": True,
            "cache_prompt": False,
        },
        "Neg2c:cold_notools",
    )
    cold_2c_in = list(r_2c_cold["prompt_token_ids"])
    cold_2c_gen = list(r_2c_cold["choices"][0].get("token_ids", []))

    r_2c_prime, _, ct_2c_prime, ok_2c_prime, _ = post_checked(
        base,
        "/v1/chat/completions",
        {
            "model": "cascade-3",
            "messages": chat05_long_msgs,
            "tools": chat05["tools"],
            "max_tokens": 1,
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0.0,
            "return_token_ids": True,
        },
        "Neg2c:prime_tools",
    )
    prime_2c_in = list(r_2c_prime["prompt_token_ids"])
    lcp_2c = lcp_len(prime_2c_in, cold_2c_in)

    r_2c_warm, _, ct_2c_warm, ok_2c_warm, err_2c_warm = post_checked(
        base,
        "/v1/chat/completions",
        {
            "model": "cascade-3",
            "messages": chat05_long_msgs,
            "tools": chat05["tools"],
            "tool_choice": "none",
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0.0,
            "return_token_ids": True,
        },
        "Neg2c:warm_notools",
    )
    warm_2c_gen = list(r_2c_warm["choices"][0].get("token_ids", []))
    cmp_2c = compare_gen(cold_2c_gen, warm_2c_gen, 0, ct_2c_warm, ok_2c_warm, err_2c_warm)
    pass_2c = bool(
        ok_2c_cold and ct_2c_cold == 0 and ok_2c_prime and ct_2c_prime == 0
        and len(prime_2c_in) > SPAN_DEFAULT and lcp_2c < SPAN_DEFAULT and cmp_2c["pass"]
    )
    neg2_cases.append({
        "id": "tool_choice_none_after_tools",
        "prime_prompt_tokens": len(prime_2c_in),
        "notools_prompt_tokens": len(cold_2c_in),
        "lcp_vs_prime": lcp_2c,
        **cmp_2c,
        "cached_tokens_ok": bool(ok_2c_cold and ct_2c_cold == 0 and ok_2c_prime and ct_2c_prime == 0 and cmp_2c["cached_tokens_ok"]),
        "pass": pass_2c,
    })
    print(
        f"[p3-gate] Neg2c tool_none   P_tools={len(prime_2c_in)} lcp={lcp_2c} cached={ct_2c_warm}/0 "
        f"gen={cmp_2c['matched_tokens']}/{cmp_2c['tokens_compared']} | {'PASS' if pass_2c else 'FAIL'}",
        flush=True,
    )
    results["neg2_history_template_mutations"] = {"summary": summarize_cases(neg2_cases), "cases": neg2_cases}

    # Neg 3: A -> B -> A eviction
    conv_a = d_ids[:16500]
    conv_b = alt_ids[:12000]
    assert lcp_len(conv_a, conv_b) < SPAN_DEFAULT, "A and B must diverge before 8192"
    r_a_cold, _, ct_ac, ok_ac, _ = post_checked(
        base, "/v1/completions",
        {"model": "cascade-3", "prompt": conv_a, "max_tokens": 64, "temperature": 0.0, "return_token_ids": True, "cache_prompt": False},
        "Neg3:A:cold",
    )
    cold_a_gen = list(r_a_cold["choices"][0].get("token_ids", []))
    r_b_cold, _, ct_bc, ok_bc, _ = post_checked(
        base, "/v1/completions",
        {"model": "cascade-3", "prompt": conv_b, "max_tokens": 64, "temperature": 0.0, "return_token_ids": True, "cache_prompt": False},
        "Neg3:B:cold",
    )
    cold_b_gen = list(r_b_cold["choices"][0].get("token_ids", []))

    r_a1, _, ct_a1, ok_a1, err_a1 = post_checked(
        base, "/v1/completions",
        {"model": "cascade-3", "prompt": conv_a, "max_tokens": 64, "temperature": 0.0, "return_token_ids": True},
        "Neg3:A1",
    )
    r_b, _, ct_b, ok_b, err_b = post_checked(
        base, "/v1/completions",
        {"model": "cascade-3", "prompt": conv_b, "max_tokens": 64, "temperature": 0.0, "return_token_ids": True},
        "Neg3:B",
    )
    r_a2, _, ct_a2, ok_a2, err_a2 = post_checked(
        base, "/v1/completions",
        {"model": "cascade-3", "prompt": conv_a, "max_tokens": 64, "temperature": 0.0, "return_token_ids": True},
        "Neg3:A2",
    )
    cmp_a1 = compare_gen(cold_a_gen, list(r_a1["choices"][0].get("token_ids", [])), 0, ct_a1, ok_a1, err_a1)
    cmp_b = compare_gen(cold_b_gen, list(r_b["choices"][0].get("token_ids", [])), 0, ct_b, ok_b, err_b)
    cmp_a2 = compare_gen(cold_a_gen, list(r_a2["choices"][0].get("token_ids", [])), 0, ct_a2, ok_a2, err_a2)
    neg3_pass = bool(ok_ac and ct_ac == 0 and ok_bc and ct_bc == 0 and cmp_a1["pass"] and cmp_b["pass"] and cmp_a2["pass"])
    neg3_cases = [
        {"id": "aba_A1", "prompt_tokens": len(conv_a), **cmp_a1},
        {"id": "aba_B", "prompt_tokens": len(conv_b), **cmp_b},
        {"id": "aba_A2_evicted", "prompt_tokens": len(conv_a), **cmp_a2},
    ]
    results["neg3_aba_eviction"] = {
        "lcp_a_b": lcp_len(conv_a, conv_b),
        "summary": summarize_cases(neg3_cases),
        "cases": neg3_cases,
    }
    print(
        f"[p3-gate] Neg3 A->B->A      A1={ct_a1}/0 B={ct_b}/0 A2={ct_a2}/0 | {'PASS' if neg3_pass else 'FAIL'}",
        flush=True,
    )

    # Neg 5: cache_prompt: false eviction
    probe = d_ids[500:1000]
    r_5_cold, _, ct_5c, ok_5c, _ = post_checked(
        base, "/v1/completions",
        {"model": "cascade-3", "prompt": conv_a, "max_tokens": 64, "temperature": 0.0, "return_token_ids": True, "cache_prompt": False},
        "Neg5:A:cold",
    )
    cold_5_gen = list(r_5_cold["choices"][0].get("token_ids", []))
    r_5_warm1, _, ct_5w1, ok_5w1, err_5w1 = post_checked(
        base, "/v1/completions",
        {"model": "cascade-3", "prompt": conv_a, "max_tokens": 64, "temperature": 0.0, "return_token_ids": True},
        "Neg5:A:warm1",
    )
    _, h_5_before = http_get_json(base, "/health", timeout=5.0)
    r_5_optout, _, ct_5o, ok_5o, err_5o = post_checked(
        base, "/v1/completions",
        {"model": "cascade-3", "prompt": probe, "max_tokens": 8, "temperature": 0.0, "return_token_ids": True, "cache_prompt": False},
        "Neg5:optout",
    )
    _, h_5_after = http_get_json(base, "/health", timeout=5.0)
    r_5_warm2, _, ct_5w2, ok_5w2, err_5w2 = post_checked(
        base, "/v1/completions",
        {"model": "cascade-3", "prompt": conv_a, "max_tokens": 64, "temperature": 0.0, "return_token_ids": True},
        "Neg5:A:warm2",
    )
    cmp_5w1 = compare_gen(cold_5_gen, list(r_5_warm1["choices"][0].get("token_ids", [])), 0, ct_5w1, ok_5w1, err_5w1)
    cmp_5w2 = compare_gen(cold_5_gen, list(r_5_warm2["choices"][0].get("token_ids", [])), 0, ct_5w2, ok_5w2, err_5w2)
    optout_ok = bool(ok_5o and ct_5o == 0 and h_5_before.get("prefix_cache_tokens") == len(conv_a) and h_5_after.get("prefix_cache_tokens") == 0)
    neg5_cases = [
        {"id": "optout_warm_A1", "prompt_tokens": len(conv_a), **cmp_5w1},
        {
            "id": "optout_evict",
            "prompt_tokens": len(probe),
            "expected_cached_tokens": 0,
            "actual_cached_tokens": ct_5o,
            "cached_tokens_ok": optout_ok,
            "health_tokens_before": h_5_before.get("prefix_cache_tokens"),
            "health_tokens_after": h_5_after.get("prefix_cache_tokens"),
            "tokens_compared": 0,
            "matched_tokens": 0,
            "divergences": 0,
            "pass": optout_ok,
        },
        {"id": "optout_warm_A2_evicted", "prompt_tokens": len(conv_a), **cmp_5w2},
    ]
    neg5_summary = summarize_cases(neg5_cases)
    results["neg5_cache_prompt_false_eviction"] = {"summary": neg5_summary, "cases": neg5_cases}
    print(
        f"[p3-gate] Neg5 optout_evict before={h_5_before.get('prefix_cache_tokens')} "
        f"after={h_5_after.get('prefix_cache_tokens')} A2={ct_5w2}/0 | {'PASS' if neg5_summary['pass'] else 'FAIL'}",
        flush=True,
    )

    # Neg 6: Mid-suffix cancel (adapted §8.4.6)
    prime_6 = d_ids[:25000]   # captures 8192, 16384, 24576
    cont_6 = d_ids[:57344]    # suffix 32,768 tokens past 24,576 (4 spans)
    r_6_cold, _, ct_6c, ok_6c, _ = post_checked(
        base, "/v1/completions",
        {"model": "cascade-3", "prompt": cont_6, "max_tokens": 64, "temperature": 0.0, "return_token_ids": True, "cache_prompt": False},
        "Neg6:cont:cold",
    )
    cold_6_gen = list(r_6_cold["choices"][0].get("token_ids", []))
    r_6_prime, _, ct_6p, ok_6p, _ = post_checked(
        base, "/v1/completions",
        {"model": "cascade-3", "prompt": prime_6, "max_tokens": 1, "temperature": 0.0, "return_token_ids": True},
        "Neg6:prime",
    )
    _, h_6_primed = http_get_json(base, "/health", timeout=5.0)
    log_offset = log_path.stat().st_size if log_path.exists() else 0

    sock = open_raw_post(
        port,
        "/v1/completions",
        {"model": "cascade-3", "prompt": cont_6, "max_tokens": 16, "temperature": 0.0},
    )
    mid_cur: dict[str, Any] | None = None
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        _, hc = http_get_json(base, "/health", timeout=2.0)
        cur = hc.get("current")
        if (
            hc.get("busy")
            and cur is not None
            and cur.get("phase") == "prefill"
            and cur.get("prefill_tokens_done", 0) >= 24576 + 1024
            and cur.get("prefill_tokens_done", 0) < len(cont_6)
        ):
            mid_cur = dict(cur)
            break
        if hc.get("busy") and cur is not None and cur.get("phase") == "decode":
            sock.close()
            raise RuntimeError(f"Neg6 prefill finished before cancel: {cur}")
        time.sleep(0.02)
    if mid_cur is None:
        sock.close()
        raise RuntimeError("Neg6 never observed mid-suffix prefill on /health")

    t_c0 = time.monotonic()
    sock.close()
    freed_s = -1.0
    h_6_after: dict[str, Any] = {}
    for _ in range(500):
        _, h_6_after = http_get_json(base, "/health", timeout=2.0)
        if not h_6_after.get("busy") and h_6_after.get("queue_depth", 0) == 0 and "current" not in h_6_after:
            freed_s = time.monotonic() - t_c0
            break
        time.sleep(0.02)
    if freed_s < 0.0 or freed_s > 10.0:
        raise RuntimeError(f"Neg6 worker did not free slot promptly: freed_s={freed_s}, health={h_6_after}")
    time.sleep(0.05)
    with log_path.open("r", encoding="utf-8", errors="replace") as lf:
        lf.seek(log_offset)
        cancel_log_tail = lf.read()
    logged_cancel_zero = (
        "cancelled_disconnected:" in cancel_log_tail
        and f"prompt={len(cont_6)} gen=0/" in cancel_log_tail
    )
    c_done = int(h_6_after.get("prefix_cache_tokens", -1))
    ckpt_after = int(h_6_after.get("prefix_cache_checkpoints", -1))
    span_boundary_ok = (
        24576 <= c_done < len(cont_6)
        and (c_done % SPAN_DEFAULT) == 0
        and ckpt_after == (c_done // SPAN_DEFAULT)
    )

    # Immediately send normal continuation and verify cached_tokens == c_done and bit-exact IDs
    r_6_cont, w_6_cont, ct_6_cont, ok_6_cont, err_6_cont = post_checked(
        base, "/v1/completions",
        {"model": "cascade-3", "prompt": cont_6, "max_tokens": 64, "temperature": 0.0, "return_token_ids": True},
        "Neg6:cont:warm_after_cancel",
    )
    cont_gen = list(r_6_cont["choices"][0].get("token_ids", []))
    cmp_6 = compare_gen(cold_6_gen, cont_gen, c_done, ct_6_cont, ok_6_cont, err_6_cont)
    neg6_pass = bool(
        ok_6c and ct_6c == 0 and ok_6p and ct_6p == 0
        and h_6_primed.get("prefix_cache_tokens") == len(prime_6)
        and h_6_primed.get("prefix_cache_checkpoints") == 3
        and logged_cancel_zero and span_boundary_ok and cmp_6["pass"]
    )
    neg6_case = {
        "id": "mid_suffix_cancel_adapted_8_4_6",
        "prime_tokens": len(prime_6),
        "continuation_tokens": len(cont_6),
        "mid_prefill_observed": mid_cur,
        "slot_freed_s": round(freed_s, 3),
        "worker_logged_cancelled_zero_gen": logged_cancel_zero,
        "health_after_cancel_tokens": c_done,
        "health_after_cancel_checkpoints": ckpt_after,
        "span_boundary_valid": span_boundary_ok,
        "warm_wall_s": round(w_6_cont, 3),
        **cmp_6,
        "cached_tokens_ok": bool(span_boundary_ok and cmp_6["cached_tokens_ok"]),
        "pass": neg6_pass,
    }
    results["neg6_mid_suffix_cancel"] = {
        "disclosure": "Adapted from plan §8.4.6 (worker error/non-finite injection) to mid-suffix TCP disconnect cancel.",
        "summary": summarize_cases([neg6_case]),
        "cases": [neg6_case],
    }
    print(
        f"[p3-gate] Neg6 mid_cancel   done_at={mid_cur['prefill_tokens_done']} c_done={c_done} "
        f"cached={ct_6_cont}/{c_done} logged_zero={logged_cancel_zero} "
        f"gen={cmp_6['matched_tokens']}/{cmp_6['tokens_compared']} | {'PASS' if neg6_pass else 'FAIL'}",
        flush=True,
    )
    return results


def run_neg4_off_invariance(base: str, chat01: dict[str, Any], d_ids: list[int]) -> dict[str, Any]:
    print("\n[p3-gate] --- Neg 4: OFF invariance (cache_prompt=true on unflagged server) ---", flush=True)
    _, h0 = http_get_json(base, "/health", timeout=5.0)

    # Chat case
    _, c_cold_body = build_golden_request(chat01, cache_prompt=False)
    _, c_true_body = build_golden_request(chat01, cache_prompt=True)
    r_cc, _, ct_cc, ok_cc, _ = post_checked(base, "/v1/chat/completions", c_cold_body, "Neg4:chat:cold")
    r_ct, _, ct_ct, ok_ct, err_ct = post_checked(base, "/v1/chat/completions", c_true_body, "Neg4:chat:true")
    cmp_c = compare_gen(
        list(r_cc["choices"][0].get("token_ids", [])),
        list(r_ct["choices"][0].get("token_ids", [])),
        0, ct_ct, ok_ct, err_ct,
    )

    # Long raw case (> 8192)
    raw_9k = d_ids[:9000]
    r_rc, _, ct_rc, ok_rc, _ = post_checked(
        base, "/v1/completions",
        {"model": "cascade-3", "prompt": raw_9k, "max_tokens": 64, "temperature": 0.0, "return_token_ids": True, "cache_prompt": False},
        "Neg4:raw9k:cold",
    )
    r_rt1, _, ct_rt1, ok_rt1, err_rt1 = post_checked(
        base, "/v1/completions",
        {"model": "cascade-3", "prompt": raw_9k, "max_tokens": 64, "temperature": 0.0, "return_token_ids": True, "cache_prompt": True},
        "Neg4:raw9k:true1",
    )
    r_rt2, _, ct_rt2, ok_rt2, err_rt2 = post_checked(
        base, "/v1/completions",
        {"model": "cascade-3", "prompt": raw_9k, "max_tokens": 64, "temperature": 0.0, "return_token_ids": True, "cache_prompt": True},
        "Neg4:raw9k:true2",
    )
    cold_r_gen = list(r_rc["choices"][0].get("token_ids", []))
    cmp_r1 = compare_gen(cold_r_gen, list(r_rt1["choices"][0].get("token_ids", [])), 0, ct_rt1, ok_rt1, err_rt1)
    cmp_r2 = compare_gen(cold_r_gen, list(r_rt2["choices"][0].get("token_ids", [])), 0, ct_rt2, ok_rt2, err_rt2)
    _, h1 = http_get_json(base, "/health", timeout=5.0)
    health_ok = (
        h0.get("prefix_cache") is False
        and h1.get("prefix_cache") is False
        and h1.get("prefix_cache_tokens") == 0
        and h1.get("prefix_cache_checkpoints") == 0
    )
    cases = [
        {"id": "off_chat_01_cache_prompt_true", "prompt_tokens": len(chat01["input_ids"]), "cold_cached_tokens": ct_cc, **cmp_c,
         "pass": bool(ok_cc and ct_cc == 0 and cmp_c["pass"] and health_ok)},
        {"id": "off_raw_9k_cache_prompt_true_1", "prompt_tokens": len(raw_9k), "cold_cached_tokens": ct_rc, **cmp_r1,
         "pass": bool(ok_rc and ct_rc == 0 and cmp_r1["pass"] and health_ok)},
        {"id": "off_raw_9k_cache_prompt_true_2", "prompt_tokens": len(raw_9k), "cold_cached_tokens": ct_rc, **cmp_r2,
         "pass": bool(ok_rc and ct_rc == 0 and cmp_r2["pass"] and health_ok)},
    ]
    summary = summarize_cases(cases)
    summary["health_off_ok"] = health_ok
    if not health_ok:
        summary["pass"] = False
    print(f"[p3-gate] Neg4 OFF_invar    health_ok={health_ok} chat={ct_cc}/{ct_ct} raw={ct_rc}/{ct_rt1}/{ct_rt2} | {'PASS' if summary['pass'] else 'FAIL'}", flush=True)
    return {"health_before": h0, "health_after": h1, "summary": summary, "cases": cases}


def main() -> int:
    ap = argparse.ArgumentParser(description="Sluice Slice P3 prefix-cache hard bit-exactness gate")
    ap.add_argument("--engine", default=str(DEFAULT_ENGINE), help="Path to cascade_engine binary")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="Local port for sequential gate servers")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Output JSON report path")
    args = ap.parse_args()

    engine = Path(args.engine).resolve()
    port = int(args.port)
    out_path = Path(args.out)
    base = f"http://{HOST}:{port}"

    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    prompts_by_id = {p["id"]: p for p in golden["prompts"]}
    tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR)

    # Deterministic fixtures
    d_ids, d_lines = build_constructed_stream(
        tok,
        min_tokens=MATRIX_D_FULL_LEN,
        tag="LOG",
        header_text="[LOG-0000] Telemetry stream initialized for Slice P3 constructed Matrix D fixture.\n",
    )
    alt_ids, alt_lines = build_constructed_stream(
        tok,
        min_tokens=12500,
        tag="ALT",
        header_text="[ALT-0000] Alternate session stream initialized for Slice P3 A-B-A eviction check.\n",
        offset=10000,
    )
    d_full = d_ids[:MATRIX_D_FULL_LEN]
    preamble_text, preamble_reps = build_shared_preamble(tok, prompts_by_id, target_min=8600)
    long_user_filler = build_long_user_filler(tok, prompts_by_id["chat_05_tool_call"], target_min=8600)

    report: dict[str, Any] = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "engine": str(engine),
        "model": str(MODEL),
        "tokenizer": str(TOKENIZER_DIR),
        "config": {
            "host": HOST,
            "port": port,
            "ctx": CTX,
            "chunk": CHUNK,
            "max_bg_promos": MAX_BG_PROMOS,
            "cpu_share": CPU_SHARE,
            "cpu_threads": CPU_THREADS,
            "temperature": 0.0,
            "return_token_ids": True,
            "default_kv": "f16",
            "prefix_cache_span_default": SPAN_DEFAULT,
            "prefix_cache_span_large": SPAN_LARGE,
        },
        "matrix_d_stream": "constructed-in-gate",
        "disclosures": {
            "matrix_d_stream": (
                "prompt_128k.bin is absent on this machine; Matrix D constructs a deterministic "
                "telemetry-filler token stream in-gate using models/Nemotron-Labs-Cascade-3-30B-A3B "
                "AutoTokenizer (style of tests/prepare_gate3_inputs.py)."
            ),
            "neg6_adaptation": (
                "Negative test 6 adapts plan §8.4.6 (worker error/non-finite injection) to a "
                "mid-suffix TCP disconnect cancel on WARM-8192 using the cancel-parity technique."
            ),
        },
        "fixtures": {
            "matrix_d_lines": d_lines,
            "matrix_d_constructed_len": len(d_ids),
            "matrix_d_constructed_sha256_le32": sha256_le32(d_ids),
            "matrix_d_slice_69012_sha256_le32": sha256_le32(d_full),
            "alt_stream_lines": alt_lines,
            "alt_stream_len": len(alt_ids),
            "alt_stream_sha256_le32": sha256_le32(alt_ids),
            "matrix_c_preamble_repeats": preamble_reps,
        },
        "gpu_start": query_gpu(),
        "servers": {},
        "matrices": {},
        "negatives": {},
        "all_pass": False,
    }

    t_gate0 = time.monotonic()
    off_cold_d: dict[str, Any] | None = None

    with tempfile.TemporaryDirectory(prefix="sluice_p3_gate_") as td:
        td_path = Path(td)
        try:
            # 1. WARM-8192
            log_w8 = td_path / "warm_8192.log"
            p, h, cmd, lf = launch_server(
                engine, port, ["--prefix-cache", "--prefix-cache-span", str(SPAN_DEFAULT)], log_w8, "WARM-8192"
            )
            try:
                res_idle = sample_server_resources(p.pid)
                report["servers"]["WARM-8192"] = {"cmd": " ".join(cmd), "health_startup": h, "resources_startup": res_idle}
                report["matrices"]["A_exact_repeat_golden20"] = run_matrix_a(base, golden)
                report["matrices"]["B_long02_suffix_8192"] = run_matrix_b(base, prompts_by_id["long_02_needle_8k"], "WARM-8192")
                report["matrices"]["C_shared_preamble_and_short"] = run_matrix_c(
                    base, prompts_by_id, preamble_text, preamble_reps, d_ids
                )
                report["matrices"]["D_68k_constructed_8192"] = run_matrix_d(base, d_ids, "WARM-8192")
                _, h_after_d = http_get_json(base, "/health", timeout=5.0)
                report["servers"]["WARM-8192"]["health_after_matrix_d"] = h_after_d
                report["servers"]["WARM-8192"]["resources_after_matrix_d"] = sample_server_resources(p.pid)
                negs_w = run_negatives_warm(
                    base, port, log_w8, d_ids, alt_ids, prompts_by_id, preamble_text, long_user_filler
                )
                report["negatives"].update(negs_w)
            finally:
                stop_server(p, lf, "WARM-8192")

            # 2. WARM-KV8
            log_kv8 = td_path / "warm_kv8.log"
            p, h, cmd, lf = launch_server(engine, port, ["--prefix-cache", "--kv-int8"], log_kv8, "WARM-KV8")
            try:
                report["servers"]["WARM-KV8"] = {"cmd": " ".join(cmd), "health_startup": h, "resources_startup": sample_server_resources(p.pid)}
                b_kv8 = run_matrix_b(base, prompts_by_id["long_02_needle_8k"], "WARM-KV8")
                d_kv8 = run_matrix_d(base, d_ids, "WARM-KV8")
                report["matrices"]["E_kv_int8_B"] = b_kv8
                report["matrices"]["E_kv_int8_D"] = d_kv8
            finally:
                stop_server(p, lf, "WARM-KV8")

            # 3. WARM-SPEC
            log_spec = td_path / "warm_spec.log"
            p, h, cmd, lf = launch_server(engine, port, ["--prefix-cache", "--spec-ngram"], log_spec, "WARM-SPEC")
            try:
                report["servers"]["WARM-SPEC"] = {"cmd": " ".join(cmd), "health_startup": h, "resources_startup": sample_server_resources(p.pid)}
                b_spec = run_matrix_b(base, prompts_by_id["long_02_needle_8k"], "WARM-SPEC")
                d_spec = run_matrix_d(base, d_ids, "WARM-SPEC")
                report["matrices"]["E_spec_ngram_B"] = b_spec
                report["matrices"]["E_spec_ngram_D"] = d_spec
            finally:
                stop_server(p, lf, "WARM-SPEC")

            # 4. OFF (cold reference for span-32768 check + Neg 4 OFF invariance)
            log_off = td_path / "off.log"
            p, h, cmd, lf = launch_server(engine, port, [], log_off, "OFF")
            try:
                report["servers"]["OFF"] = {"cmd": " ".join(cmd), "health_startup": h, "resources_startup": sample_server_resources(p.pid)}
                report["negatives"]["neg4_off_invariance"] = run_neg4_off_invariance(
                    base, prompts_by_id["chat_01_instruct_short"], d_ids
                )
                # Unflagged OFF Matrix D cold baseline (omit cache_prompt -> exact unmodified default path)
                print("\n[p3-gate] --- OFF Matrix D cold reference (unflagged default path) ---", flush=True)
                r_off_d, w_off_d, ct_off_d, ok_off_d, err_off_d = post_checked(
                    base,
                    "/v1/completions",
                    {
                        "model": "cascade-3",
                        "prompt": d_full,
                        "max_tokens": MATRIX_D_MAX_TOKENS,
                        "temperature": 0.0,
                        "return_token_ids": True,
                    },
                    "OFF:D:cold",
                )
                off_cold_d = {
                    "resp": r_off_d,
                    "wall_s": w_off_d,
                    "cached_tokens": ct_off_d,
                    "gen_ids": list(r_off_d["choices"][0].get("token_ids", [])),
                    "ok": bool(ok_off_d and ct_off_d == 0),
                    "error": err_off_d,
                }
                report["servers"]["OFF"]["matrix_d_cold_wall_s"] = round(w_off_d, 3)
                report["servers"]["OFF"]["matrix_d_cold_timings"] = r_off_d.get("timings")
                report["servers"]["OFF"]["matrix_d_cold_cached_tokens"] = ct_off_d
                report["servers"]["OFF"]["resources_after_matrix_d"] = sample_server_resources(p.pid)
                print(
                    f"[p3-gate] OFF D cold        cached={ct_off_d}/0 gen={len(off_cold_d['gen_ids'])} "
                    f"wall={w_off_d:.2f}s",
                    flush=True,
                )
            finally:
                stop_server(p, lf, "OFF")

            # 5. WARM-32768 (Matrix E span-32768 identity vs OFF cold)
            log_w32 = td_path / "warm_32768.log"
            p, h, cmd, lf = launch_server(
                engine, port, ["--prefix-cache", "--prefix-cache-span", str(SPAN_LARGE)], log_w32, "WARM-32768"
            )
            try:
                report["servers"]["WARM-32768"] = {"cmd": " ".join(cmd), "health_startup": h, "resources_startup": sample_server_resources(p.pid)}
                assert off_cold_d is not None
                d_32k = run_matrix_d(base, d_ids, "WARM-32768_vs_OFF", cold_override=off_cold_d)
                report["matrices"]["E_span_32768_vs_OFF"] = d_32k
            finally:
                stop_server(p, lf, "WARM-32768")

            # Strip raw cold_gen_ids helper field from Matrix D entries for compact JSON
            for m in report["matrices"].values():
                m.pop("cold_gen_ids", None)

            matrix_pass = all(m["summary"]["pass"] for m in report["matrices"].values())
            neg_pass = all(n["summary"]["pass"] for n in report["negatives"].values())
            expected_negs = {
                "neg1_divergence_points",
                "neg2_history_template_mutations",
                "neg3_aba_eviction",
                "neg4_off_invariance",
                "neg5_cache_prompt_false_eviction",
                "neg6_mid_suffix_cancel",
            }
            report["all_pass"] = bool(matrix_pass and neg_pass and expected_negs.issubset(report["negatives"].keys()))
        except Exception as exc:
            report["fatal_error"] = repr(exc)
            report["all_pass"] = False
            print(f"\n[p3-gate] FATAL ERROR: {exc!r}", file=sys.stderr, flush=True)

    wait_port_free(port)
    report["gpu_end"] = query_gpu()
    report["total_wall_s"] = round(time.monotonic() - t_gate0, 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[p3-gate] Wrote {out_path} | wall={report['total_wall_s']:.1f}s | ALL_PASS={report['all_pass']}", flush=True)
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
