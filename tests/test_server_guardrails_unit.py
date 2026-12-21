#!/usr/bin/env python3
"""Zero-VRAM end-to-end HTTP unit tests for Sluice server guardrails.

Spawns tools/cascade_server.py with a fast mock --serve-worker script on an
ephemeral localhost port (never touches GPU or production port 8091) to verify:
  1. /health omits 'current' when idle and reports live-updating
     current.{prompt_tokens, completion_tokens_so_far, elapsed_s, max_tokens}
     during BOTH non-streaming (progress events) and streaming (tok events).
  2. Default max_tokens=8192 is applied when max_tokens is omitted, null, or 0
     (and logged in [sluice-req]), stopping an uncapped generation at 8192
     tokens with finish_reason="length".
  3. Explicit max_tokens > 8192 (e.g., 16384) is preserved unchanged.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER_PY = ROOT / "tools/cascade_server.py"
PY_BIN = ROOT / ".venv/bin/python3"

MOCK_WORKER_CODE = r"""#!/usr/bin/env python3
import json, sys, time

# Emit ready event matching cascade_engine --serve-worker
sys.stdout.write(json.dumps({
    "event": "ready",
    "ctx": 262144,
    "chunk": 512,
    "vocab_size": 131072,
    "cache_slots": 660,
    "max_bg_promos": 1,
    "load_s": 0.01,
    "vram_free_mib": 310.0,
    "vram_total_mib": 8192.0,
}) + "\n")
sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("cmd") == "shutdown":
        break
    req_id = req.get("id", "")
    input_ids = req["input_ids"]
    max_tokens = int(req.get("max_tokens", 8192))
    stream = bool(req.get("stream", False))

    # For small slow test (seed=777), sleep slightly so /health observes mid-flight progress
    slow = (req.get("has_seed") and int(req.get("seed", 0)) == 777)
    # For synthetic repeat_breaker mock test (seed=888), emit repeat_breaker done event at 192 tokens
    mock_loop = (req.get("has_seed") and int(req.get("seed", 0)) == 888)
    fp = float(req.get("frequency_penalty", 0.0))
    pp = float(req.get("presence_penalty", 0.0))
    tok_id = 1049  # "1"
    if fp > 0.0 or pp > 0.0:
        tok_id = 1050  # "2" to prove penalties reached worker cleanly
    gen_ids = []
    t0 = time.monotonic()
    limit = 192 if mock_loop else max_tokens
    for step in range(limit):
        gen_ids.append(tok_id)
        if slow:
            time.sleep(0.015)
        if stream:
            sys.stdout.write(json.dumps({"event": "tok", "id": req_id, "tok": tok_id, "step": step}) + "\n")
            sys.stdout.flush()
        else:
            done_n = step + 1
            if step == 0 or (done_n & 15) == 0:
                sys.stdout.write(json.dumps({"event": "progress", "id": req_id, "completion_tokens": done_n}) + "\n")
                sys.stdout.flush()
    dec_s = max(1e-6, time.monotonic() - t0)
    sys.stdout.write(json.dumps({
        "event": "done",
        "id": req_id,
        "generated_ids": gen_ids,
        "stop_reason": "repeat_breaker" if mock_loop else "length",
        "eos_token_hit": -1,
        "repeat_breaker": mock_loop,
        "repeat_period": 64 if mock_loop else 0,
        "repeat_window": 64 if mock_loop else 0,
        "repeat_count": 3 if mock_loop else 0,
        "prompt_tokens": len(input_ids),
        "completion_tokens": len(gen_ids),
        "prefill_s": 0.001,
        "seed_s": 0.0,
        "decode_s": dec_s,
        "prefill_tps": len(input_ids) / 0.001,
        "decode_tps": len(gen_ids) / dec_s,
    }) + "\n")
    sys.stdout.flush()
"""


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def get_json(base: str, path: str) -> dict:
    with urllib.request.urlopen(f"{base}{path}", timeout=5) as r:
        assert r.status == 200
        return json.loads(r.read().decode("utf-8"))


def post_json(base: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(
        f"{base}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        assert r.status == 200
        return json.loads(r.read().decode("utf-8"))


def post_sse(base: str, path: str, body: dict) -> list[dict]:
    req = urllib.request.Request(
        f"{base}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks = []
    with urllib.request.urlopen(req, timeout=60) as r:
        assert r.status == 200
        for raw in r:
            s = raw.decode("utf-8").strip()
            if s.startswith("data: ") and s[6:] != "[DONE]":
                chunks.append(json.loads(s[6:]))
    return chunks


def main() -> int:
    port = find_free_port()
    base = f"http://127.0.0.1:{port}"

    with tempfile.TemporaryDirectory() as td:
        mock_bin = Path(td) / "mock_engine.py"
        mock_bin.write_text(MOCK_WORKER_CODE)
        mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)
        stderr_log = Path(td) / "server.stderr.log"

        with stderr_log.open("w+") as log_f:
            proc = subprocess.Popen(
                [
                    str(PY_BIN),
                    str(SERVER_PY),
                    "--engine", str(mock_bin),
                    "--model", "mock.c3k",
                    "--host", "127.0.0.1",
                    "--port", str(port),
                ],
                stdout=subprocess.DEVNULL,
                stderr=log_f,
                text=True,
            )
            try:
                deadline = time.monotonic() + 20.0
                while time.monotonic() < deadline:
                    try:
                        h = get_json(base, "/health")
                        if h.get("status") == "ok":
                            break
                    except Exception:
                        time.sleep(0.1)
                else:
                    raise RuntimeError("Mock server failed to start")

                # 1. Idle /health must not include 'current'
                h_idle = get_json(base, "/health")
                assert h_idle["busy"] is False and "current" not in h_idle, f"Unexpected idle health: {h_idle}"
                print("[unit] 1. idle /health (no current): PASS")

                # 2. Live progress visibility on non-streaming request
                seen_ns = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                    fut = ex.submit(
                        post_json,
                        base,
                        "/v1/chat/completions",
                        {
                            "model": "cascade-3",
                            "messages": [{"role": "user", "content": "Slow non-streaming test"}],
                            "max_tokens": 48,
                            "temperature": 0.0,
                            "seed": 777,
                            "chat_template_kwargs": {"enable_thinking": False},
                        },
                    )
                    for _ in range(40):
                        if fut.done():
                            break
                        hs = get_json(base, "/health")
                        if hs.get("busy") and "current" in hs:
                            seen_ns.append(hs["current"])
                        time.sleep(0.03)
                    r_ns = fut.result()
                assert r_ns["usage"]["completion_tokens"] == 48
                assert seen_ns, "Never observed 'current' during non-streaming request"
                prog_vals = [c["completion_tokens_so_far"] for c in seen_ns]
                assert max(prog_vals) >= 16, f"Expected progress >= 16, got {prog_vals}"
                assert all(c["max_tokens"] == 48 and c["prompt_tokens"] == r_ns["usage"]["prompt_tokens"] for c in seen_ns)
                assert any(c["elapsed_s"] > 0 for c in seen_ns)
                print(f"[unit] 2. non-streaming /health current progress {prog_vals[:6]}..max={max(prog_vals)}: PASS")

                # 3. Live progress visibility on streaming request
                seen_st = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                    fut = ex.submit(
                        post_sse,
                        base,
                        "/v1/chat/completions",
                        {
                            "model": "cascade-3",
                            "messages": [{"role": "user", "content": "Slow streaming test"}],
                            "max_tokens": 32,
                            "temperature": 0.0,
                            "seed": 777,
                            "stream": True,
                            "chat_template_kwargs": {"enable_thinking": False},
                        },
                    )
                    for _ in range(30):
                        if fut.done():
                            break
                        hs = get_json(base, "/health")
                        if hs.get("busy") and "current" in hs:
                            seen_st.append(hs["current"])
                        time.sleep(0.025)
                    chunks = fut.result()
                assert len(chunks) >= 30
                assert seen_st and max(c["completion_tokens_so_far"] for c in seen_st) >= 5
                print(f"[unit] 3. streaming /health current progress max={max(c['completion_tokens_so_far'] for c in seen_st)}: PASS")

                # 4. Uncapped requests (omitted, null, 0) default to 8192 and stop cleanly at 8192
                for label, extra in [
                    ("omitted", {}),
                    ("null", {"max_tokens": None}),
                    ("zero", {"max_tokens": 0}),
                    ("zero_mct", {"max_completion_tokens": 0}),
                ]:
                    r_cap = post_json(
                        base,
                        "/v1/chat/completions",
                        {
                            "model": "cascade-3",
                            "messages": [{"role": "user", "content": f"Uncapped test {label}"}],
                            "temperature": 0.0,
                            "chat_template_kwargs": {"enable_thinking": False},
                            **extra,
                        },
                    )
                    assert r_cap["usage"]["completion_tokens"] == 8192, (label, r_cap["usage"])
                    assert r_cap["choices"][0]["finish_reason"] == "length"
                r_raw = post_json(base, "/v1/completions", {"model": "cascade-3", "prompt": "Hello", "max_tokens": 0})
                assert r_raw["usage"]["completion_tokens"] == 8192
                print("[unit] 4. unset/null/0 max_tokens -> 8192 cap (chat & completions): PASS")

                # 5. Explicit max_tokens > 8192 is preserved (not clamped to 8192!)
                r_big = post_json(
                    base,
                    "/v1/chat/completions",
                    {
                        "model": "cascade-3",
                        "messages": [{"role": "user", "content": "Explicit big cap"}],
                        "max_tokens": 12000,
                        "temperature": 0.0,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                assert r_big["usage"]["completion_tokens"] == 12000
                print("[unit] 5. explicit max_tokens=12000 preserved: PASS")

                # 6. repeat_breaker maps cleanly to finish_reason="stop" and logs repeat_breaker fired
                r_loop = post_json(
                    base,
                    "/v1/chat/completions",
                    {
                        "model": "cascade-3",
                        "messages": [{"role": "user", "content": "Loop breaker mapping test"}],
                        "temperature": 0.0,
                        "seed": 888,
                        "return_token_ids": True,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                assert r_loop["choices"][0]["finish_reason"] == "stop"
                assert r_loop["choices"][0]["repeat_breaker"]["fired"] is True
                assert r_loop["usage"]["completion_tokens"] == 192
                print("[unit] 6. repeat_breaker -> finish_reason='stop' & metadata: PASS")

                # 7. frequency_penalty & presence_penalty forwarded & range-validated
                r_pen = post_json(
                    base,
                    "/v1/chat/completions",
                    {
                        "model": "cascade-3",
                        "messages": [{"role": "user", "content": "Penalty test"}],
                        "max_tokens": 8,
                        "temperature": 0.0,
                        "frequency_penalty": 0.4,
                        "presence_penalty": 0.2,
                        "return_token_ids": True,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                assert r_pen["choices"][0]["token_ids"] == [1050] * 8
                # Out-of-range penalty returns 400
                try:
                    post_json(
                        base,
                        "/v1/chat/completions",
                        {
                            "model": "cascade-3",
                            "messages": [{"role": "user", "content": "Bad penalty"}],
                            "frequency_penalty": 3.5,
                        },
                    )
                    raise AssertionError("Expected HTTP 400 on out-of-range frequency_penalty")
                except urllib.error.HTTPError as he:
                    assert he.code == 400
                print("[unit] 7. frequency_penalty/presence_penalty forwarding & 400 validation: PASS")

                # 8. Returned to idle (no current)
                h_end = get_json(base, "/health")
                assert h_end["busy"] is False and "current" not in h_end
                print("[unit] 8. post-request idle /health clean: PASS")
            finally:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=5)

        logs = stderr_log.read_text()
        assert "max_tokens=8192 (default)" in logs, f"Missing default cap log line:\n{logs}"
        assert "max_tokens=12000 (explicit)" in logs, f"Missing explicit cap log line:\n{logs}"
        assert "repeat_breaker fired:" in logs, f"Missing repeat_breaker log line:\n{logs}"
        assert "fp=0.40 pp=0.20" in logs, f"Missing penalty log fields:\n{logs}"
        print("[unit] 9. applied cap, penalties & repeat_breaker logged in [sluice-req] lines: PASS")
        print("[unit] ALL GUARDRAIL UNIT TESTS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
