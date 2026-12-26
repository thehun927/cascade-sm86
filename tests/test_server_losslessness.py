#!/usr/bin/env python3
"""HARD GATE: Wrapper Losslessness Verification for Cascade-Mabel OpenAI Server.

Proves that the HTTP server (--serve at ctx=262144, chunk=512, f16 KV, bg=1):
  1. Produces 100% bit-exact prompt_token_ids vs frozen tests/golden_prompts.json
     (same AutoTokenizer + BOS + chat_template.jinja path as qualified eval).
  2. Produces 100% token-for-token identical greedy outputs vs direct engine CLI
     (--generate) across 7 golden prompts spanning raw, instruct, thinking,
     multi-turn, tool-calling, code, and 8k long-context needle retrieval.
  3. Passes /health, /v1/models, concurrent FIFO queueing (no rejection),
     tool_calls XML->OpenAI parsing, temperature/top_p sampling, and SSE streaming.

Any token divergence on any golden prompt FAILS the gate (exit non-zero).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Scratch directories for prompts and raw run outputs: repo-relative by
# default (<repo>/work/...), overridable via SLUICE_WORK_DIR /
# SLUICE_BENCH_PROMPTS_DIR / SLUICE_PHASE1_PROMPTS_DIR (docs/DEVELOPMENT.md).
WORK_ROOT = Path(os.environ.get("SLUICE_WORK_DIR", Path(__file__).resolve().parents[1] / "work"))


ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "build/cascade_engine"
MODEL = ROOT / "models/cascade3_iq4nl_qcore_mambaq8.c3k"
GOLDEN_PATH = ROOT / "tests/golden_prompts.json"
CLI_OUT = WORK_ROOT / "server_gate_cli.json"
GATE_OUT = ROOT / "bench/tinker/server_losslessness_gate.json"

GATE_IDS = [
    "raw_01_micro",
    "chat_01_instruct_short",
    "chat_02_think_logic",
    "chat_03_multiturn_instruct",
    "chat_05_tool_call",
    "code_02_cuda_sm86",
    "long_02_needle_8k",
]

HOST = "127.0.0.1"
PORT = 8091
BASE_URL = f"http://{HOST}:{PORT}"
CTX = 262144
CHUNK = 512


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


def http_get_json(path: str, timeout: float = 10.0) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(f"{BASE_URL}{path}", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def http_post_json(path: str, body: dict[str, Any], timeout: float = 300.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def http_post_sse(path: str, body: dict[str, Any], timeout: float = 120.0) -> tuple[int, list[dict[str, Any]], bool]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks: list[dict[str, Any]] = []
    saw_done = False
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = resp.status
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line or not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                saw_done = True
                break
            chunks.append(json.loads(payload))
    return status, chunks, saw_done


def wait_for_health(proc: subprocess.Popen[str], timeout_s: float = 90.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server process exited prematurely with rc={proc.returncode}")
        try:
            code, data = http_get_json("/health", timeout=2.0)
            if code == 200 and data.get("status") == "ok":
                return data
            last_err = f"HTTP {code}: {data}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.5)
    raise RuntimeError(f"Server did not become healthy within {timeout_s}s: {last_err}")


def main() -> int:
    global ENGINE, PORT, BASE_URL, GATE_OUT
    ap = argparse.ArgumentParser(description="Cascade-Mabel wrapper losslessness hard gate")
    ap.add_argument("--engine", default=str(ENGINE), help="Path to cascade_engine binary")
    ap.add_argument("--port", type=int, default=PORT, help="Local port for gate server")
    ap.add_argument("--out", default=str(GATE_OUT), help="Output JSON report path")
    ap.add_argument("--keep-expert-cache", action="store_true", help="Pass --keep-expert-cache to server")
    args = ap.parse_args()
    ENGINE = Path(args.engine)
    PORT = int(args.port)
    BASE_URL = f"http://{HOST}:{PORT}"
    GATE_OUT = Path(args.out)

    CLI_OUT.parent.mkdir(parents=True, exist_ok=True)
    golden = json.loads(GOLDEN_PATH.read_text())
    prompts_by_id = {p["id"]: p for p in golden["prompts"]}
    gpu_start = query_gpu()

    # Stage 1: Direct CLI reference generation at exact serving config (256k, chunk=512, bg=1)
    cli_cmd = [
        str(ENGINE),
        "--generate",
        str(MODEL),
        str(GOLDEN_PATH),
        str(CLI_OUT),
        "--ids", ",".join(GATE_IDS),
        "--ctx", str(CTX),
        "--chunk", str(CHUNK),
        "--max-bg-promos", "1",
        "--cpu-share", "1.0",
        "--cpu-threads", "8",
    ]
    print(f"[gate] Stage 1 CLI: {' '.join(cli_cmd)}", flush=True)
    t_cli0 = time.monotonic()
    subprocess.run(cli_cmd, env=env_cuda(), check=True)
    cli_wall_s = time.monotonic() - t_cli0
    cli_data = json.loads(CLI_OUT.read_text())
    cli_by_id = {r["id"]: r for r in cli_data["results"]}

    # Stage 2: Launch production --serve command and test through HTTP
    srv_cmd = [
        str(ENGINE),
        "--serve",
        str(MODEL),
        "--ctx", str(CTX),
        "--chunk", str(CHUNK),
        "--host", HOST,
        "--port", str(PORT),
        "--max-bg-promos", "1",
        "--cpu-share", "1.0",
        "--cpu-threads", "8",
    ]
    if args.keep_expert_cache:
        srv_cmd.append("--keep-expert-cache")
    print(f"[gate] Stage 2 Server: {' '.join(srv_cmd)}", flush=True)
    srv_proc = subprocess.Popen(srv_cmd, env=env_cuda(), stdout=sys.stderr, stderr=sys.stderr, text=True)

    report: dict[str, Any] = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "gpu_start": gpu_start,
        "cli_cmd": " ".join(cli_cmd),
        "srv_cmd": " ".join(srv_cmd),
        "cli_wall_s": round(cli_wall_s, 2),
        "ctx": CTX,
        "chunk": CHUNK,
        "max_bg_promos": 1,
        "prompts": [],
        "extra_checks": {},
        "all_pass": False,
    }

    try:
        health = wait_for_health(srv_proc, timeout_s=90.0)
        print(f"[gate] /health OK: {health}", flush=True)
        m_code, m_data = http_get_json("/v1/models")
        models_ok = (
            m_code == 200
            and m_data.get("object") == "list"
            and len(m_data.get("data", [])) == 1
            and m_data["data"][0].get("id") == "cascade-3"
            and m_data["data"][0].get("max_model_len") == CTX
        )
        report["extra_checks"]["health"] = {"pass": True, "payload": health}
        report["extra_checks"]["models"] = {"pass": models_ok, "http_code": m_code, "payload": m_data}
        if not models_ok:
            raise RuntimeError(f"/v1/models failed: {m_code} {m_data}")

        all_prompts_exact = True
        for idx, pid in enumerate(GATE_IDS):
            p = prompts_by_id[pid]
            cli_rec = cli_by_id[pid]
            expected_in = p["input_ids"]
            expected_gen = cli_rec["generated_ids"]

            # Test both omitted temperature (absent -> greedy) and explicit temperature=0.0
            omit_temp = (idx % 2 == 1)
            t0 = time.monotonic()
            if p["mode"] == "raw":
                req_body: dict[str, Any] = {
                    "model": "cascade-3",
                    "prompt": p["text"],
                    "max_tokens": p["max_new_tokens"],
                    "add_special_tokens": p.get("add_special_tokens", True),
                    "return_token_ids": True,
                }
                if not omit_temp:
                    req_body["temperature"] = 0.0
                code, resp = http_post_json("/v1/completions", req_body)
            else:
                req_body = {
                    "model": "cascade-3",
                    "messages": p["messages"],
                    "max_tokens": p["max_new_tokens"],
                    "chat_template_kwargs": {"enable_thinking": p.get("enable_thinking", True)},
                    "return_token_ids": True,
                }
                if "tools" in p:
                    req_body["tools"] = p["tools"]
                if not omit_temp:
                    req_body["temperature"] = 0.0
                code, resp = http_post_json("/v1/chat/completions", req_body)
            wall_s = time.monotonic() - t0

            if code != 200:
                raise RuntimeError(f"HTTP {code} on {pid}: {resp}")

            got_in = resp.get("prompt_token_ids", [])
            choice = resp["choices"][0]
            got_gen = choice.get("token_ids", [])
            in_exact = (got_in == expected_in)
            gen_exact = (got_gen == expected_gen)

            first_diff = -1
            if not gen_exact:
                for k in range(min(len(got_gen), len(expected_gen))):
                    if got_gen[k] != expected_gen[k]:
                        first_diff = k
                        break
                if first_diff == -1:
                    first_diff = min(len(got_gen), len(expected_gen))

            extra_ok = True
            extra_note = ""
            if pid == "chat_05_tool_call":
                msg = choice["message"]
                tcs = msg.get("tool_calls", [])
                tc_ok = (
                    choice.get("finish_reason") == "tool_calls"
                    and len(tcs) == 1
                    and tcs[0]["type"] == "function"
                    and tcs[0]["function"]["name"] == "read_file"
                    and json.loads(tcs[0]["function"]["arguments"])
                    == {"path": "docs/TEST_PLAN.md", "start_line": 1, "end_line": 40}
                )
                extra_ok = tc_ok
                extra_note = f"tool_calls={tcs}"
            elif pid == "chat_02_think_logic":
                msg = choice["message"]
                extra_ok = bool(msg.get("reasoning_content"))
                extra_note = f"reasoning_len={len(msg.get('reasoning_content') or '')}"

            row_pass = in_exact and gen_exact and extra_ok
            if not row_pass:
                all_prompts_exact = False

            rec = {
                "id": pid,
                "mode": p["mode"],
                "temperature_mode": "absent" if omit_temp else "0.0",
                "prompt_tokens": len(expected_in),
                "prompt_ids_exact": in_exact,
                "cli_gen_tokens": len(expected_gen),
                "srv_gen_tokens": len(got_gen),
                "gen_ids_exact": gen_exact,
                "first_diff_step": first_diff,
                "finish_reason": choice.get("finish_reason"),
                "extra_ok": extra_ok,
                "extra_note": extra_note,
                "cli_decode_tps": round(cli_rec["decode_tps"], 2),
                "srv_decode_tps": round(resp["timings"]["decode_tok_per_s"], 2),
                "srv_prefill_tps": round(resp["timings"]["prefill_tok_per_s"], 2),
                "http_wall_s": round(wall_s, 3),
                "pass": row_pass,
            }
            report["prompts"].append(rec)
            print(
                f"[gate] {pid:26s} in_exact={in_exact} gen_exact={gen_exact} ({len(got_gen)}/{len(expected_gen)} tok) "
                f"extra={extra_ok} dec={rec['srv_decode_tps']:.2f} t/s | {'PASS' if row_pass else 'FAIL'}",
                flush=True,
            )

        # Extra check 1: Concurrent FIFO queueing (2 simultaneous requests, zero rejections) + non-blocking /health
        q_body = {
            "model": "cascade-3",
            "messages": [{"role": "user", "content": "Count from 1 to 15 separated by commas."}],
            "max_tokens": 64,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            f1 = ex.submit(http_post_json, "/v1/chat/completions", q_body)
            time.sleep(0.05)
            f2 = ex.submit(http_post_json, "/v1/chat/completions", q_body)
            time.sleep(0.05)
            th0 = time.monotonic()
            h_code, h_busy = http_get_json("/health", timeout=2.0)
            h_ms = (time.monotonic() - th0) * 1000.0
            c1, r1 = f1.result()
            c2, r2 = f2.result()
        queue_ok = (
            c1 == 200
            and c2 == 200
            and h_code == 200
            and h_ms < 500.0
            and r1["choices"][0]["message"]["content"] == r2["choices"][0]["message"]["content"]
        )
        report["extra_checks"]["concurrent_queue"] = {
            "pass": queue_ok,
            "http_codes": [c1, c2],
            "health_during_load_ms": round(h_ms, 2),
            "health_during_load": h_busy,
        }
        print(f"[gate] concurrent_queue: codes={[c1, c2]} health_ms={h_ms:.1f}ms | {'PASS' if queue_ok else 'FAIL'}", flush=True)

        # Extra check 2: Sampling (temperature=0.7, top_p=0.9, seeded reproducibility)
        samp_body = {
            "model": "cascade-3",
            "messages": [{"role": "user", "content": "Write one short sentence about stars."}],
            "max_tokens": 32,
            "temperature": 0.7,
            "top_p": 0.9,
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
            "return_token_ids": True,
        }
        sc1, sr1 = http_post_json("/v1/chat/completions", samp_body)
        sc2, sr2 = http_post_json("/v1/chat/completions", samp_body)
        samp_ok = (
            sc1 == 200
            and sc2 == 200
            and sr1["choices"][0]["token_ids"] == sr2["choices"][0]["token_ids"]
            and len(sr1["choices"][0]["token_ids"]) > 0
        )
        report["extra_checks"]["sampling_temp_top_p"] = {
            "pass": samp_ok,
            "seeded_repro": sr1["choices"][0]["token_ids"] == sr2["choices"][0]["token_ids"],
            "tokens": len(sr1["choices"][0]["token_ids"]),
            "decode_tps": round(sr1["timings"]["decode_tok_per_s"], 2),
            "sample_text": sr1["choices"][0]["message"]["content"],
        }
        print(f"[gate] sampling (T=0.7, p=0.9, seed=42): repro={samp_ok} dec={sr1['timings']['decode_tok_per_s']:.2f} t/s | {'PASS' if samp_ok else 'FAIL'}", flush=True)

        # Extra check 3: SSE streaming matches non-streaming greedy content bit-for-bit
        p1 = prompts_by_id["chat_01_instruct_short"]
        non_stream_code, non_stream_resp = http_post_json(
            "/v1/chat/completions",
            {
                "model": "cascade-3",
                "messages": p1["messages"],
                "max_tokens": 64,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        sse_code, sse_chunks, saw_done = http_post_sse(
            "/v1/chat/completions",
            {
                "model": "cascade-3",
                "messages": p1["messages"],
                "max_tokens": 64,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        sse_text = "".join(
            ch["choices"][0]["delta"].get("content", "")
            for ch in sse_chunks
            if ch.get("choices")
        )
        ns_text = non_stream_resp["choices"][0]["message"]["content"]
        sse_ok = (non_stream_code == 200 and sse_code == 200 and saw_done and sse_text == ns_text)
        report["extra_checks"]["sse_streaming"] = {
            "pass": sse_ok,
            "n_chunks": len(sse_chunks),
            "saw_done": saw_done,
            "exact_text_match": (sse_text == ns_text),
        }
        print(f"[gate] sse_streaming: chunks={len(sse_chunks)} done={saw_done} match={sse_text == ns_text} | {'PASS' if sse_ok else 'FAIL'}", flush=True)

        report["gpu_end"] = query_gpu()
        report["all_pass"] = bool(all_prompts_exact and models_ok and queue_ok and samp_ok and sse_ok)
    finally:
        srv_proc.send_signal(signal.SIGTERM)
        try:
            srv_proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            srv_proc.kill()
            srv_proc.wait()

    GATE_OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[gate] Wrote {GATE_OUT} | ALL_PASS={report['all_pass']}", flush=True)
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
