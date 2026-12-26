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
import collections, json, os, sys, threading, time

EVENTS_LOG = os.environ.get("MOCK_EVENTS_LOG", "")

def log_event(obj):
    if not EVENTS_LOG:
        return
    with open(EVENTS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")

_ready_event = {
    "event": "ready",
    "ctx": 262144,
    "chunk": 512,
    "vocab_size": 131072,
    "cache_slots": 660,
    "max_bg_promos": 1,
    "load_s": 0.01,
    "vram_free_mib": 310.0,
    "vram_total_mib": 8192.0,
}
_ready_extra = os.environ.get("MOCK_READY_EXTRA_JSON", "")
if _ready_extra:
    _ready_event.update(json.loads(_ready_extra))
sys.stdout.write(json.dumps(_ready_event) + "\n")
sys.stdout.flush()

mtx = threading.Lock()
cv = threading.Condition(mtx)
pending = collections.deque()
active_id = ""
cancel_active = False
cancelled_ids = set()
eof = False

def reader():
    global cancel_active, eof
    for raw in sys.stdin:
        s = raw.strip()
        if not s:
            continue
        msg = json.loads(s)
        cmd = msg.get("cmd", "generate")
        if cmd == "cancel":
            cid = msg.get("id", "")
            with cv:
                if not cid or active_id == cid:
                    cancel_active = True
                else:
                    cancelled_ids.add(cid)
            continue
        if cmd == "shutdown":
            with cv:
                cancel_active = True
                pending.append(msg)
                cv.notify()
            return
        with cv:
            pending.append(msg)
            cv.notify()
    with cv:
        eof = True
        cancel_active = True
        cv.notify()

threading.Thread(target=reader, daemon=True).start()

# Real Cascade-3 token sequences for structural SSE/tool/stop tests
STOP_PREFIX_TOKS = [22177, 4304, 1033, 8553, 14748]  # "Hello world! STOP"
STOP_SPAM_TOK = 99690                                # " spam"
TOOL_OPEN_TOKS = [14, 1010, 1060, 5165, 1061, 16539, 10289, 1561, 1060, 31960, 1061, 5431, 1561]
TOOL_LINE_TOKS = [2839, 1307, 3475, 1010]            # "line of code\n"
THINK_TOOL_TOKS = [
    2438, 34053, 5966, 1046, 13, 1010, 128782, 9519, 1046, 14, 1010, 1060,
    5165, 94314, 1095, 45629, 1561, 1060, 31960, 1061, 29363, 1561, 79986,
    1010, 1885, 31960, 1561, 1885, 5165, 1561, 15,
]
# Round 2 Finding 1 token sequences (real Cascade-3 tokenizer IDs):
# 907: "Thinking step.</think>\nCalling tool.<tool_call>\n<function=get_weather>\n<parameter=city>Boston</parameter>\n</function>\n</tool_call>END"
THINK_TOOL_END_TOKS = [
    2438, 34053, 5966, 1046, 13, 1010, 128782, 9519, 1046, 14, 1010, 1060,
    5165, 94314, 1095, 45629, 1561, 1060, 31960, 1061, 29363, 1062, 79986,
    1885, 31960, 1561, 1885, 5165, 1561, 15, 20378,
]
# 908: "Calling tool.<tool_call>\n<function=get_weather>\n<parameter=city>Boston</parameter>\n</function>\n</tool_call>END"
TOOL_END_TOKS = [
    128782, 9519, 1046, 14, 1010, 1060, 5165, 94314, 1095, 45629, 1561,
    1060, 31960, 1061, 29363, 1062, 79986, 1885, 31960, 1561, 1885, 5165,
    1561, 15, 20378,
]
# 909: Two consecutive tool blocks followed by END (Boston then Paris)
TWO_TOOLS_END_TOKS = [
    128782, 9519, 1046, 14, 1010, 1060, 5165, 94314, 1095, 45629, 1561,
    1060, 31960, 1061, 29363, 1062, 79986, 1885, 31960, 1561, 1885, 5165,
    1561, 15, 14, 1010, 1060, 5165, 94314, 1095, 45629, 1561, 1060, 31960,
    1061, 29363, 1062, 42572, 1885, 31960, 1561, 1885, 5165, 1561, 15, 20378,
]

while True:
    with cv:
        while not pending and not eof:
            cv.wait()
        if not pending:
            break
        req = pending.popleft()
    if req.get("cmd") == "shutdown":
        break
    req_id = req.get("id", "")
    with cv:
        if req_id and req_id in cancelled_ids:
            cancelled_ids.discard(req_id)
            active_id = ""
            cancel_active = False
            already_cancelled = True
        else:
            active_id = req_id
            cancel_active = False
            already_cancelled = False
    input_ids = req["input_ids"]
    max_tokens = int(req.get("max_tokens", 8192))
    stream = bool(req.get("stream", False))
    seed = int(req.get("seed", 0)) if req.get("has_seed") else 0

    if already_cancelled:
        log_event({"id": req_id, "seed": seed, "steps": 0, "cancelled": True})
        sys.stdout.write(json.dumps({
            "event": "done", "id": req_id, "generated_ids": [],
            "stop_reason": "cancelled", "eos_token_hit": -1, "cancelled": True,
            "repeat_breaker": False, "repeat_period": 0, "repeat_window": 0, "repeat_count": 0,
            "prompt_tokens": len(input_ids), "completion_tokens": 0,
            "prefill_s": 0.0, "seed_s": 0.0, "decode_s": 0.0, "prefill_tps": 0.0, "decode_tps": 0.0,
        }) + "\n")
        sys.stdout.flush()
        continue

    # SF-7: Simulate sticky CUDA error followed by non-zero worker exit
    if seed == 906:
        sys.stdout.write(json.dumps({
            "event": "error", "id": req_id, "message": "CUDA error: simulated sticky device fault",
        }) + "\n")
        sys.stdout.flush()
        sys.exit(2)

    # SF-3: Simulate mid-stream worker error after emitting 3 tokens
    if seed == 902:
        for step, tok in enumerate([22177, 4304, 1033]):
            if stream:
                sys.stdout.write(json.dumps({"event": "tok", "id": req_id, "tok": tok, "step": step}) + "\n")
                sys.stdout.flush()
        with cv:
            active_id = ""
            cancel_active = False
        sys.stdout.write(json.dumps({
            "event": "error", "id": req_id, "message": "Simulated mid-stream engine error",
        }) + "\n")
        sys.stdout.flush()
        continue

    # SF-4: Simulate multi-step prefill progress + prefill cancellation
    if seed == 905:
        pf_cancelled = False
        total_pf = 51200
        for chunk_i in range(1, 101):
            with cv:
                if cancel_active:
                    pf_cancelled = True
                    break
            sys.stdout.write(json.dumps({
                "event": "progress", "id": req_id, "phase": "prefill",
                "prefill_tokens_done": chunk_i * 512, "prompt_tokens": total_pf,
            }) + "\n")
            sys.stdout.flush()
            time.sleep(0.02)
        with cv:
            active_id = ""
            if cancel_active:
                pf_cancelled = True
            cancel_active = False
        log_event({"id": req_id, "seed": seed, "steps": 0, "cancelled": pf_cancelled, "phase": "prefill"})
        if pf_cancelled:
            sys.stdout.write(json.dumps({
                "event": "done", "id": req_id, "generated_ids": [],
                "stop_reason": "cancelled", "eos_token_hit": -1, "cancelled": True,
                "repeat_breaker": False, "repeat_period": 0, "repeat_window": 0, "repeat_count": 0,
                "prompt_tokens": len(input_ids), "completion_tokens": 0,
                "prefill_s": 0.1, "seed_s": 0.0, "decode_s": 0.0, "prefill_tps": 1000.0, "decode_tps": 0.0,
            }) + "\n")
            sys.stdout.flush()
            continue

    slow = (seed == 777)
    mock_loop = (seed == 888)
    fp = float(req.get("frequency_penalty", 0.0))
    pp = float(req.get("presence_penalty", 0.0))
    tok_id = 1049
    if fp > 0.0 or pp > 0.0:
        tok_id = 1050
    gen_ids = []
    t0 = time.monotonic()
    if seed == 904:
        limit = min(len(THINK_TOOL_TOKS), max_tokens)
    elif seed == 907:
        limit = min(len(THINK_TOOL_END_TOKS), max_tokens)
    elif seed == 908:
        limit = min(len(TOOL_END_TOKS), max_tokens)
    elif seed == 909:
        limit = min(len(TWO_TOOLS_END_TOKS), max_tokens)
    else:
        limit = 192 if mock_loop else max_tokens
    cancelled = False
    for step in range(limit):
        with cv:
            if cancel_active:
                cancelled = True
                break
        if seed == 901:
            cur_tok = STOP_PREFIX_TOKS[step] if step < len(STOP_PREFIX_TOKS) else STOP_SPAM_TOK
            time.sleep(0.01)
        elif seed == 903:
            if step < len(TOOL_OPEN_TOKS):
                cur_tok = TOOL_OPEN_TOKS[step]
            else:
                cur_tok = TOOL_LINE_TOKS[(step - len(TOOL_OPEN_TOKS)) % len(TOOL_LINE_TOKS)]
            time.sleep(0.005)
        elif seed == 904:
            cur_tok = THINK_TOOL_TOKS[step]
        elif seed == 907:
            cur_tok = THINK_TOOL_END_TOKS[step]
        elif seed == 908:
            cur_tok = TOOL_END_TOKS[step]
        elif seed == 909:
            cur_tok = TWO_TOOLS_END_TOKS[step]
        else:
            cur_tok = tok_id
            if slow:
                time.sleep(0.015)
        gen_ids.append(cur_tok)
        if stream:
            sys.stdout.write(json.dumps({"event": "tok", "id": req_id, "tok": cur_tok, "step": step}) + "\n")
            sys.stdout.flush()
        else:
            done_n = step + 1
            if step == 0 or (done_n & 15) == 0:
                sys.stdout.write(json.dumps({"event": "progress", "id": req_id, "completion_tokens": done_n}) + "\n")
                sys.stdout.flush()
    with cv:
        active_id = ""
        if cancel_active:
            cancelled = True
        cancel_active = False
    dec_s = max(1e-6, time.monotonic() - t0)
    if cancelled:
        stop_reason = "cancelled"
    elif mock_loop:
        stop_reason = "repeat_breaker"
    elif seed in (904, 907, 908, 909):
        stop_reason = "eos"
    else:
        stop_reason = "length"
    log_event({"id": req_id, "seed": seed, "steps": len(gen_ids), "cancelled": cancelled, "stop_reason": stop_reason, "clear_expert_cache": req.get("clear_expert_cache")})
    sys.stdout.write(json.dumps({
        "event": "done",
        "id": req_id,
        "generated_ids": gen_ids,
        "stop_reason": stop_reason,
        "eos_token_hit": 11 if stop_reason == "eos" else -1,
        "cancelled": cancelled,
        "repeat_breaker": mock_loop and not cancelled,
        "repeat_period": 64 if (mock_loop and not cancelled) else 0,
        "repeat_window": 64 if (mock_loop and not cancelled) else 0,
        "repeat_count": 3 if (mock_loop and not cancelled) else 0,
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


def post_sse_raw(base: str, path: str, body: dict) -> tuple[list[dict], bool]:
    req = urllib.request.Request(
        f"{base}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks = []
    saw_done = False
    with urllib.request.urlopen(req, timeout=60) as r:
        assert r.status == 200
        for raw in r:
            s = raw.decode("utf-8").strip()
            if s.startswith("data: "):
                if s[6:] == "[DONE]":
                    saw_done = True
                else:
                    chunks.append(json.loads(s[6:]))
    return chunks, saw_done


def post_raw_bytes(base: str, path: str, raw_bytes: bytes) -> int:
    req = urllib.request.Request(
        f"{base}{path}",
        data=raw_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            r.read()
            return r.status
    except urllib.error.HTTPError as he:
        he.read()
        return he.code


def send_raw_http(port: int, raw_req: bytes, timeout: float = 5.0) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
        s.settimeout(timeout)
        s.sendall(raw_req)
        chunks = []
        while True:
            try:
                data = s.recv(4096)
                if not data:
                    break
                chunks.append(data)
            except socket.timeout:
                break
            except OSError:
                break
        return b"".join(chunks)


def read_mock_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def main() -> int:
    port = find_free_port()
    base = f"http://127.0.0.1:{port}"

    with tempfile.TemporaryDirectory() as td:
        mock_bin = Path(td) / "mock_engine.py"
        mock_bin.write_text(MOCK_WORKER_CODE)
        mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)
        stderr_log = Path(td) / "server.stderr.log"
        events_log = Path(td) / "mock_events.jsonl"
        env = os.environ.copy()
        env["MOCK_EVENTS_LOG"] = str(events_log)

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
                env=env,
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

                # 8. Disconnect cancellation: in-flight non-streaming + queued client disconnect
                def open_raw_post(body: dict) -> socket.socket:
                    raw = json.dumps(body).encode("utf-8")
                    hdr = (
                        f"POST /v1/chat/completions HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{port}\r\n"
                        f"Content-Type: application/json\r\n"
                        f"Content-Length: {len(raw)}\r\n"
                        f"Connection: close\r\n\r\n"
                    ).encode("utf-8")
                    s = socket.create_connection(("127.0.0.1", port), timeout=5.0)
                    s.sendall(hdr + raw)
                    return s

                served_before = get_json(base, "/health")["requests_served"]
                # Start a very long slow non-streaming request (2000 tokens * 15ms = 30s if not cancelled!)
                s1 = open_raw_post({
                    "model": "cascade-3",
                    "messages": [{"role": "user", "content": "Long cancel test req 1"}],
                    "max_tokens": 2000,
                    "temperature": 0.0,
                    "seed": 777,
                    "chat_template_kwargs": {"enable_thinking": False},
                })
                # Wait for s1 to be in-flight
                for _ in range(30):
                    h_b = get_json(base, "/health")
                    if h_b.get("busy"):
                        break
                    time.sleep(0.05)
                assert get_json(base, "/health")["busy"] is True

                # Queue s2 behind s1
                s2 = open_raw_post({
                    "model": "cascade-3",
                    "messages": [{"role": "user", "content": "Queued cancel test req 2"}],
                    "max_tokens": 2000,
                    "temperature": 0.0,
                    "seed": 777,
                    "chat_template_kwargs": {"enable_thinking": False},
                })
                for _ in range(30):
                    h_q = get_json(base, "/health")
                    if h_q.get("queue_depth", 0) >= 1:
                        break
                    time.sleep(0.05)
                assert get_json(base, "/health")["queue_depth"] == 1

                # Disconnect queued s2 while waiting, then disconnect in-flight s1
                s2.close()
                for _ in range(20):
                    if get_json(base, "/health")["queue_depth"] == 0:
                        break
                    time.sleep(0.05)
                assert get_json(base, "/health")["queue_depth"] == 0

                t_c0 = time.monotonic()
                s1.close()
                freed = False
                for _ in range(40):
                    h_after = get_json(base, "/health")
                    if not h_after["busy"] and h_after["queue_depth"] == 0 and "current" not in h_after:
                        freed = True
                        break
                    time.sleep(0.05)
                cancel_s = time.monotonic() - t_c0
                assert freed and cancel_s < 2.0, f"Slot did not free promptly: freed={freed} dt={cancel_s:.2f}s"
                served_after = get_json(base, "/health")["requests_served"]
                assert served_after == served_before + 1, (
                    f"Queued disconnected request must NOT generate! before={served_before} after={served_after}"
                )
                print(f"[unit] 8. disconnect cancel (in-flight freed in {cancel_s:.2f}s, queued dropped): PASS")

                # 9. Disconnect cancellation on streaming request + healthy follow-up request
                s3 = open_raw_post({
                    "model": "cascade-3",
                    "messages": [{"role": "user", "content": "Streaming cancel test"}],
                    "max_tokens": 2000,
                    "temperature": 0.0,
                    "seed": 777,
                    "stream": True,
                    "chat_template_kwargs": {"enable_thinking": False},
                })
                _ = s3.recv(512)  # receive initial SSE chunk(s)
                t_sc0 = time.monotonic()
                s3.close()
                freed_s = False
                for _ in range(40):
                    if not get_json(base, "/health")["busy"]:
                        freed_s = True
                        break
                    time.sleep(0.05)
                assert freed_s and (time.monotonic() - t_sc0) < 2.0
                r_ok = post_json(
                    base,
                    "/v1/chat/completions",
                    {
                        "model": "cascade-3",
                        "messages": [{"role": "user", "content": "Post-cancel sanity"}],
                        "max_tokens": 8,
                        "temperature": 0.0,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                assert r_ok["usage"]["completion_tokens"] == 8
                print("[unit] 9. streaming disconnect cancel + post-cancel healthy request: PASS")

                # 10. Returned to idle (no current)
                h_end = get_json(base, "/health")
                assert h_end["busy"] is False and "current" not in h_end
                print("[unit] 10. post-request idle /health clean: PASS")

                # 11. SF-6: Malformed inputs -> 400 (never 500)
                bad_chat_payloads: list[tuple[str, bytes]] = [
                    ("nan_temp_literal", b'{"messages":[{"role":"user","content":"hi"}],"temperature":NaN}'),
                    ("inf_temp_literal", b'{"messages":[{"role":"user","content":"hi"}],"temperature":Infinity}'),
                    ("ninf_fp_literal", b'{"messages":[{"role":"user","content":"hi"}],"frequency_penalty":-Infinity}'),
                    ("nan_top_p_str", json.dumps({"messages": [{"role": "user", "content": "hi"}], "top_p": "nan"}).encode()),
                    ("inf_pp_str", json.dumps({"messages": [{"role": "user", "content": "hi"}], "presence_penalty": "inf"}).encode()),
                    ("max_tokens_list", json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": []}).encode()),
                    ("max_tokens_bool", json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": False}).encode()),
                    ("max_tokens_float", json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0.5}).encode()),
                    ("temp_dict", json.dumps({"messages": [{"role": "user", "content": "hi"}], "temperature": {}}).encode()),
                    ("seed_list", json.dumps({"messages": [{"role": "user", "content": "hi"}], "seed": []}).encode()),
                    ("system_content_null", json.dumps({"messages": [{"role": "system", "content": None}, {"role": "user", "content": "hi"}]}).encode()),
                    ("user_content_null", json.dumps({"messages": [{"role": "user", "content": None}]}).encode()),
                    ("bad_tool_args_json", json.dumps({"messages": [
                        {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "f", "arguments": "{bad"}}]},
                        {"role": "user", "content": "ok"},
                    ]}).encode()),
                    ("bad_stop_type", json.dumps({"messages": [{"role": "user", "content": "hi"}], "stop": 123}).encode()),
                    ("bad_utf8", b'\xff\xfe\xfd'),
                    ("non_object_root", b'[1, 2, 3]'),
                    ("empty_body", b''),
                ]
                for label, payload in bad_chat_payloads:
                    rc = post_raw_bytes(base, "/v1/chat/completions", payload)
                    assert rc == 400, f"Expected 400 for {label}, got {rc}"

                bad_cmpl_payloads: list[tuple[str, bytes]] = [
                    ("neg_token_id", json.dumps({"prompt": [-1], "max_tokens": 4}).encode()),
                    ("oob_token_id_200k", json.dumps({"prompt": [200000], "max_tokens": 4}).encode()),
                    ("oob_token_id_exact", json.dumps({"prompt": [131072], "max_tokens": 4}).encode()),
                    ("bool_token_id", json.dumps({"prompt": [True], "max_tokens": 4}).encode()),
                    ("nan_cmpl_temp", b'{"prompt":"hi","temperature":NaN}'),
                    ("max_tokens_list_cmpl", json.dumps({"prompt": "hi", "max_tokens": []}).encode()),
                ]
                for label, payload in bad_cmpl_payloads:
                    rc = post_raw_bytes(base, "/v1/completions", payload)
                    assert rc == 400, f"Expected 400 for {label}, got {rc}"
                print(f"[unit] 11. SF-6 malformed inputs ({len(bad_chat_payloads) + len(bad_cmpl_payloads)} cases -> 400): PASS")

                # 12. SF-5(a): Oversized Content-Length -> 413; negative chunked size -> 400 (no hang); valid chunked -> 200
                over_hdr = (
                    f"POST /v1/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: 40000000\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode("utf-8")
                resp_413 = send_raw_http(port, over_hdr, timeout=3.0)
                assert b" 413 " in resp_413.splitlines()[0], f"Expected 413, got: {resp_413[:200]!r}"

                t_neg0 = time.monotonic()
                neg_chunk_req = (
                    f"POST /v1/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Transfer-Encoding: chunked\r\n"
                    f"Connection: close\r\n\r\n"
                    f"-1\r\nhello\r\n0\r\n\r\n"
                ).encode("utf-8")
                resp_neg = send_raw_http(port, neg_chunk_req, timeout=3.0)
                neg_dt = time.monotonic() - t_neg0
                assert neg_dt < 1.5 and b" 400 " in resp_neg.splitlines()[0], (
                    f"Expected fast 400 on negative chunk size, dt={neg_dt:.2f}s resp={resp_neg[:200]!r}"
                )

                valid_body = json.dumps({"prompt": "Hi", "max_tokens": 2}).encode("utf-8")
                valid_chunk_req = (
                    f"POST /v1/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Transfer-Encoding: chunked\r\n"
                    f"Connection: close\r\n\r\n"
                    f"{len(valid_body):x}\r\n"
                ).encode("utf-8") + valid_body + b"\r\n0\r\n\r\n"
                resp_ok_chunk = send_raw_http(port, valid_chunk_req, timeout=5.0)
                assert b" 200 " in resp_ok_chunk.splitlines()[0], f"Valid chunked failed: {resp_ok_chunk[:200]!r}"
                print("[unit] 12. SF-5(a) oversized Content-Length -> 413, negative chunk -> 400, valid chunk -> 200: PASS")

                # 13. SF-5(c): chat_template override rejected by default (400), safe kwargs accepted (200)
                rc_tpl = post_raw_bytes(
                    base,
                    "/v1/chat/completions",
                    json.dumps({
                        "messages": [{"role": "user", "content": "hi"}],
                        "chat_template_kwargs": {"chat_template": "{% for i in range(10) %}x{% endfor %}"},
                        "max_tokens": 4,
                    }).encode("utf-8"),
                )
                assert rc_tpl == 400, f"Expected 400 on chat_template override, got {rc_tpl}"
                r_safe_tpl = post_json(
                    base,
                    "/v1/chat/completions",
                    {
                        "messages": [{"role": "user", "content": "hi"}],
                        "chat_template_kwargs": {
                            "enable_thinking": False,
                            "truncate_history_thinking": True,
                            "render_tool_as_user": False,
                        },
                        "max_tokens": 4,
                    },
                )
                assert r_safe_tpl["usage"]["completion_tokens"] == 4
                print("[unit] 13. SF-5(c) chat_template override -> 400, safe template kwargs -> 200: PASS")

                # 14. SF-1B: Stop-sequence termination cancels worker promptly (streaming & non-streaming, chat & completions)
                for mode_name, path, is_stream, req_payload in [
                    ("chat_stream", "/v1/chat/completions", True, {
                        "messages": [{"role": "user", "content": "stop test"}],
                        "max_tokens": 2000, "temperature": 0.0, "seed": 901,
                        "stop": ["STOP"], "stream": True,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }),
                    ("chat_nonstream", "/v1/chat/completions", False, {
                        "messages": [{"role": "user", "content": "stop test"}],
                        "max_tokens": 2000, "temperature": 0.0, "seed": 901,
                        "stop": ["STOP"], "stream": False,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }),
                    ("cmpl_stream", "/v1/completions", True, {
                        "prompt": "stop test",
                        "max_tokens": 2000, "temperature": 0.0, "seed": 901,
                        "stop": ["STOP"], "stream": True,
                    }),
                    ("cmpl_nonstream", "/v1/completions", False, {
                        "prompt": "stop test",
                        "max_tokens": 2000, "temperature": 0.0, "seed": 901,
                        "stop": ["STOP"], "stream": False,
                    }),
                ]:
                    ev_before = len(read_mock_events(events_log))
                    t_s0 = time.monotonic()
                    if is_stream:
                        sc, saw_done = post_sse_raw(base, path, req_payload)
                        dt_s = time.monotonic() - t_s0
                        assert saw_done, f"{mode_name}: missing [DONE]"
                        if "chat" in mode_name:
                            txt = "".join(c["choices"][0]["delta"].get("content", "") for c in sc if c.get("choices"))
                        else:
                            txt = "".join(c["choices"][0].get("text", "") for c in sc if c.get("choices"))
                        fin = [c["choices"][0]["finish_reason"] for c in sc if c.get("choices") and c["choices"][0].get("finish_reason")]
                        assert fin == ["stop"], f"{mode_name}: expected finish_reason ['stop'], got {fin}"
                    else:
                        rj = post_json(base, path, req_payload)
                        dt_s = time.monotonic() - t_s0
                        txt = rj["choices"][0]["message"]["content"] if "chat" in mode_name else rj["choices"][0]["text"]
                        assert rj["choices"][0]["finish_reason"] == "stop", f"{mode_name}: {rj['choices'][0]}"
                    assert txt == "Hello world! ", f"{mode_name}: unexpected pre-stop text {txt!r}"
                    assert dt_s < 2.0, f"{mode_name}: took {dt_s:.2f}s (did not cancel worker on stop match!)"
                    # Wait briefly for mock event flush if needed
                    for _ in range(20):
                        evs = read_mock_events(events_log)[ev_before:]
                        if evs:
                            break
                        time.sleep(0.02)
                    evs = read_mock_events(events_log)[ev_before:]
                    assert evs and evs[-1]["cancelled"] is True and evs[-1]["steps"] < 100, (
                        f"{mode_name}: mock worker did not cancel promptly: {evs}"
                    )
                print("[unit] 14. SF-1B stop-sequence early cancel (stream & non-stream, chat & completions): PASS")

                # 15. SF-2: Non-empty stop sequences must NOT bisect </think> or <tool_call> in chat SSE
                weather_tools = [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                    },
                }]
                for stop_label, stop_val in [("short_stop_len3", ["ZZZ"]), ("long_stop_len18", ["NEVER_MATCHES_STOP"])]:
                    sc, saw_done = post_sse_raw(
                        base,
                        "/v1/chat/completions",
                        {
                            "messages": [{"role": "user", "content": "Weather in Boston?"}],
                            "tools": weather_tools,
                            "max_tokens": 128,
                            "temperature": 0.0,
                            "seed": 904,
                            "stop": stop_val,
                            "stream": True,
                            "chat_template_kwargs": {"enable_thinking": True},
                        },
                    )
                    assert saw_done, f"{stop_label}: missing [DONE]"
                    reasoning = "".join(
                        c["choices"][0]["delta"].get("reasoning_content", "") for c in sc if c.get("choices")
                    )
                    content = "".join(
                        c["choices"][0]["delta"].get("content", "") for c in sc if c.get("choices")
                    )
                    tc_deltas = [
                        tc
                        for c in sc if c.get("choices")
                        for tc in c["choices"][0]["delta"].get("tool_calls", [])
                    ]
                    fin = [c["choices"][0]["finish_reason"] for c in sc if c.get("choices") and c["choices"][0].get("finish_reason")]
                    assert reasoning == "Thinking step.", f"{stop_label}: bad reasoning {reasoning!r}"
                    assert content == "Calling tool.", f"{stop_label}: bad content {content!r}"
                    assert len(tc_deltas) == 1 and tc_deltas[0]["function"]["name"] == "get_weather", (
                        f"{stop_label}: bad tool_calls {tc_deltas}"
                    )
                    assert json.loads(tc_deltas[0]["function"]["arguments"]) == {"city": "Boston"}
                    assert fin == ["tool_calls"], f"{stop_label}: expected ['tool_calls'], got {fin}"
                print("[unit] 15. SF-2 non-empty stop preserves </think> & <tool_call> in chat SSE: PASS")

                # 16. SF-3: Mid-stream worker error emits SSE error frame, NOT fake finish_reason="length" + [DONE]
                for ep, body in [
                    ("/v1/chat/completions", {
                        "messages": [{"role": "user", "content": "error mid stream"}],
                        "max_tokens": 32, "temperature": 0.0, "seed": 902, "stream": True,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }),
                    ("/v1/completions", {
                        "prompt": "error mid stream",
                        "max_tokens": 32, "temperature": 0.0, "seed": 902, "stream": True,
                    }),
                ]:
                    sc, saw_done = post_sse_raw(base, ep, body)
                    err_frames = [c for c in sc if "error" in c]
                    fin_reasons = [
                        c["choices"][0].get("finish_reason")
                        for c in sc if c.get("choices") and c["choices"][0].get("finish_reason") is not None
                    ]
                    assert len(err_frames) == 1, f"{ep}: expected 1 SSE error frame, got {sc}"
                    assert "Simulated mid-stream engine error" in err_frames[0]["error"]["message"]
                    assert err_frames[0]["error"]["type"] == "server_error"
                    assert not fin_reasons, f"{ep}: must not emit fake finish_reason {fin_reasons}"
                    assert not saw_done, f"{ep}: must not emit [DONE] after mid-stream error"
                print("[unit] 16. SF-3 mid-stream worker error -> SSE error frame (no length/[DONE]): PASS")

                # 17. SF-1A: Streaming disconnect during fast <tool_call> buffering cancels mock worker promptly
                ev_before = len(read_mock_events(events_log))
                s_tool = open_raw_post({
                    "model": "cascade-3",
                    "messages": [{"role": "user", "content": "write big file"}],
                    "max_tokens": 4000,
                    "temperature": 0.0,
                    "seed": 903,
                    "stream": True,
                    "chat_template_kwargs": {"enable_thinking": False},
                })
                _ = s_tool.recv(512)  # initial role chunk
                time.sleep(0.20)      # now ~40 tokens into buffered <tool_call> (0 SSE writes during buffering!)
                t_tc0 = time.monotonic()
                s_tool.close()
                freed_tc = False
                for _ in range(40):
                    if not get_json(base, "/health")["busy"]:
                        freed_tc = True
                        break
                    time.sleep(0.05)
                dt_tc = time.monotonic() - t_tc0
                assert freed_tc and dt_tc < 1.5, f"Tool-call streaming disconnect not cancelled promptly: freed={freed_tc} dt={dt_tc:.2f}s"
                evs_tc = read_mock_events(events_log)[ev_before:]
                assert evs_tc and evs_tc[-1]["cancelled"] is True and evs_tc[-1]["steps"] < 400, (
                    f"Mock worker did not cancel during tool_call buffering: {evs_tc}"
                )
                print(f"[unit] 17. SF-1A streaming disconnect during <tool_call> buffering freed in {dt_tc:.2f}s (steps={evs_tc[-1]['steps']}): PASS")

                # 18. SF-4: Prefill phase/progress on /health + disconnect cancellation during prefill
                ev_before = len(read_mock_events(events_log))
                s_pf = open_raw_post({
                    "model": "cascade-3",
                    "messages": [{"role": "user", "content": "long prefill"}],
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "seed": 905,
                    "chat_template_kwargs": {"enable_thinking": False},
                })
                pf_seen = []
                for _ in range(40):
                    hp = get_json(base, "/health")
                    cur = hp.get("current")
                    if cur and cur.get("phase") == "prefill" and cur.get("prefill_tokens_done", 0) > 0:
                        pf_seen.append(cur)
                        if len(pf_seen) >= 2:
                            break
                    time.sleep(0.04)
                assert pf_seen, "Never observed phase='prefill' with advancing prefill_tokens_done on /health"
                t_pf0 = time.monotonic()
                s_pf.close()
                freed_pf = False
                for _ in range(40):
                    if not get_json(base, "/health")["busy"]:
                        freed_pf = True
                        break
                    time.sleep(0.05)
                dt_pf = time.monotonic() - t_pf0
                assert freed_pf and dt_pf < 1.5, f"Prefill disconnect not cancelled promptly: freed={freed_pf} dt={dt_pf:.2f}s"
                evs_pf = read_mock_events(events_log)[ev_before:]
                assert evs_pf and evs_pf[-1]["cancelled"] is True and evs_pf[-1]["steps"] == 0, f"Unexpected prefill cancel event: {evs_pf}"
                print(f"[unit] 18. SF-4 /health prefill progress ({[c['prefill_tokens_done'] for c in pf_seen]}) & prefill cancel ({dt_pf:.2f}s): PASS")

                # 20a. SF-5(d): Default server omits Access-Control-Allow-Origin
                with urllib.request.urlopen(f"{base}/health", timeout=5) as r_def:
                    assert r_def.headers.get("Access-Control-Allow-Origin") is None, (
                        f"Expected no default CORS header, got {r_def.headers.get('Access-Control-Allow-Origin')!r}"
                    )
                opt_req = urllib.request.Request(f"{base}/v1/chat/completions", method="OPTIONS")
                with urllib.request.urlopen(opt_req, timeout=5) as r_opt:
                    assert r_opt.status == 204
                    assert r_opt.headers.get("Access-Control-Allow-Origin") is None

                logs = stderr_log.read_text()
                assert "max_tokens=8192 (default)" in logs, f"Missing default cap log line:\n{logs}"
                assert "max_tokens=12000 (explicit)" in logs, f"Missing explicit cap log line:\n{logs}"
                assert "repeat_breaker fired:" in logs, f"Missing repeat_breaker log line:\n{logs}"
                assert "fp=0.40 pp=0.20" in logs, f"Missing penalty log fields:\n{logs}"
                assert "dropped_disconnected:" in logs, f"Missing dropped_disconnected log line:\n{logs}"
                assert "cancelled_disconnected:" in logs, f"Missing cancelled_disconnected log line:\n{logs}"
                assert "cancelled_stop_sequence:" in logs, f"Missing cancelled_stop_sequence log line:\n{logs}"
                assert "stream_error:" in logs, f"Missing stream_error log line:\n{logs}"
                print("[unit] 19. cap, penalties, repeat_breaker, disconnect/stop cancel & stream_error logged: PASS")

                # 20b. SF-5(a)/(b)/(d): Secondary ephemeral server testing small body cap (chunked 413),
                #      bounded queue (--max-queue-depth 2 -> 429), --read-timeout 0.5 (slow-loris 408 vs >0.7s gen 200),
                #      and opt-in --cors-origin
                port2 = find_free_port()
                base2 = f"http://127.0.0.1:{port2}"
                proc2 = subprocess.Popen(
                    [
                        str(PY_BIN), str(SERVER_PY),
                        "--engine", str(mock_bin),
                        "--model", "mock.c3k",
                        "--host", "127.0.0.1",
                        "--port", str(port2),
                        "--max-body-mib", "0.01",
                        "--max-queue-depth", "2",
                        "--read-timeout", "0.5",
                        "--cors-origin", "http://localhost:3000",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    env=env,
                )
                try:
                    deadline2 = time.monotonic() + 20.0
                    while time.monotonic() < deadline2:
                        try:
                            if get_json(base2, "/health").get("status") == "ok":
                                break
                        except Exception:
                            time.sleep(0.1)
                    else:
                        raise RuntimeError("Hardening mock server failed to start")

                    # Opt-in CORS header present on GET and OPTIONS
                    with urllib.request.urlopen(f"{base2}/health", timeout=5) as r_cors:
                        assert r_cors.headers.get("Access-Control-Allow-Origin") == "http://localhost:3000"
                    opt_req2 = urllib.request.Request(f"{base2}/v1/chat/completions", method="OPTIONS")
                    with urllib.request.urlopen(opt_req2, timeout=5) as r_opt2:
                        assert r_opt2.headers.get("Access-Control-Allow-Origin") == "http://localhost:3000"

                    # Chunked oversized body (>10 KiB) -> 413
                    big_chunk = b"x" * 12000
                    over_chunk_req = (
                        f"POST /v1/completions HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{port2}\r\n"
                        f"Content-Type: application/json\r\n"
                        f"Transfer-Encoding: chunked\r\n"
                        f"Connection: close\r\n\r\n"
                        f"{len(big_chunk):x}\r\n"
                    ).encode("utf-8") + big_chunk + b"\r\n0\r\n\r\n"
                    r_413_chunk = send_raw_http(port2, over_chunk_req, timeout=3.0)
                    assert b" 413 " in r_413_chunk.splitlines()[0], f"Expected chunked 413, got {r_413_chunk[:200]!r}"

                    # Slow-loris stalled body read -> 408 within ~1s
                    t_sl0 = time.monotonic()
                    with socket.create_connection(("127.0.0.1", port2), timeout=3.0) as sl:
                        sl.settimeout(3.0)
                        sl.sendall(
                            f"POST /v1/completions HTTP/1.1\r\n"
                            f"Host: 127.0.0.1:{port2}\r\n"
                            f"Content-Type: application/json\r\n"
                            f"Content-Length: 100\r\n"
                            f"Connection: close\r\n\r\n"
                            f"{{\"pro".encode("utf-8")
                        )
                        sl_resp = sl.recv(4096)
                    sl_dt = time.monotonic() - t_sl0
                    assert sl_dt < 2.0 and b" 408 " in sl_resp.splitlines()[0], (
                        f"Expected slow-loris 408, dt={sl_dt:.2f}s resp={sl_resp[:200]!r}"
                    )

                    # Long generation (>0.7s > 0.5s read_timeout) MUST still succeed (read timeout cleared after body read!)
                    r_long_ok = post_json(
                        base2,
                        "/v1/completions",
                        {"prompt": "hi", "max_tokens": 50, "temperature": 0.0, "seed": 777},
                    )
                    assert r_long_ok["usage"]["completion_tokens"] == 50

                    # Bounded queue (--max-queue-depth 2): 1 active + 2 queued -> 4th gets 429
                    def open_slow2() -> socket.socket:
                        raw = json.dumps({"prompt": "hi", "max_tokens": 400, "temperature": 0.0, "seed": 777}).encode("utf-8")
                        hdr = (
                            f"POST /v1/completions HTTP/1.1\r\n"
                            f"Host: 127.0.0.1:{port2}\r\n"
                            f"Content-Type: application/json\r\n"
                            f"Content-Length: {len(raw)}\r\n"
                            f"Connection: close\r\n\r\n"
                        ).encode("utf-8")
                        s = socket.create_connection(("127.0.0.1", port2), timeout=5.0)
                        s.sendall(hdr + raw)
                        return s

                    qsocks = [open_slow2()]
                    for _ in range(30):
                        if get_json(base2, "/health")["busy"]:
                            break
                        time.sleep(0.03)
                    qsocks.append(open_slow2())
                    qsocks.append(open_slow2())
                    for _ in range(30):
                        if get_json(base2, "/health")["queue_depth"] >= 2:
                            break
                        time.sleep(0.03)
                    assert get_json(base2, "/health")["queue_depth"] == 2
                    rc_429 = post_raw_bytes(base2, "/v1/completions", json.dumps({"prompt": "overflow", "max_tokens": 4}).encode())
                    assert rc_429 == 429, f"Expected 429 when queue full, got {rc_429}"
                    for s in qsocks:
                        s.close()
                    for _ in range(40):
                        h2 = get_json(base2, "/health")
                        if not h2["busy"] and h2["queue_depth"] == 0:
                            break
                        time.sleep(0.05)
                    print("[unit] 20. SF-5(a/b/d) default no-CORS, opt-in CORS, chunked 413, slow-loris 408 vs long gen 200, queue 429: PASS")
                finally:
                    proc2.send_signal(signal.SIGTERM)
                    proc2.wait(timeout=5)

                # 21. SF-7: Sticky CUDA error -> worker exits non-zero -> /health & /slots flip to 503
                port3 = find_free_port()
                base3 = f"http://127.0.0.1:{port3}"
                proc3 = subprocess.Popen(
                    [
                        str(PY_BIN), str(SERVER_PY),
                        "--engine", str(mock_bin),
                        "--model", "mock.c3k",
                        "--host", "127.0.0.1",
                        "--port", str(port3),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    env=env,
                )
                try:
                    deadline3 = time.monotonic() + 20.0
                    while time.monotonic() < deadline3:
                        try:
                            if get_json(base3, "/health").get("status") == "ok":
                                break
                        except Exception:
                            time.sleep(0.1)
                    else:
                        raise RuntimeError("Sticky-CUDA mock server failed to start")

                    rc_cuda = post_raw_bytes(
                        base3,
                        "/v1/completions",
                        json.dumps({"prompt": "boom", "max_tokens": 8, "seed": 906}).encode("utf-8"),
                    )
                    assert rc_cuda == 500, f"Expected 500 on simulated sticky CUDA fault, got {rc_cuda}"

                    # /health and /slots must promptly flip to 503 (never stay 200 "ok"!)
                    health_503 = False
                    for _ in range(30):
                        try:
                            urllib.request.urlopen(f"{base3}/health", timeout=2).read()
                        except urllib.error.HTTPError as he:
                            body_h = json.loads(he.read().decode("utf-8"))
                            if he.code == 503 and body_h.get("status") == "unavailable":
                                health_503 = True
                                break
                        time.sleep(0.05)
                    assert health_503, "/health did not flip to 503 after fatal worker exit"

                    try:
                        urllib.request.urlopen(f"{base3}/slots", timeout=2).read()
                        raise AssertionError("Expected 503 on /slots after worker exit")
                    except urllib.error.HTTPError as he:
                        assert he.code == 503

                    rc_post_dead = post_raw_bytes(base3, "/v1/completions", json.dumps({"prompt": "after", "max_tokens": 4}).encode())
                    assert rc_post_dead == 503, f"Expected 503 on POST after worker exit, got {rc_post_dead}"
                    print("[unit] 21. SF-7 fatal CUDA worker exit -> failing req 500, /health & /slots & POST flip to 503: PASS")
                finally:
                    proc3.send_signal(signal.SIGTERM)
                    proc3.wait(timeout=5)

                # 22. Round 2 Finding 1 (part A): stop="<tool_call>\n" (reproduced case 1) and stops overlapping
                #     opening <tool_call> tag (before, inside, and across </think>) must never leak <tool_call> or emit tool_calls.
                def run_chat_stream_and_check(
                    label: str,
                    seed_val: int,
                    enable_thinking: bool,
                    stop_list: list[str],
                    exp_reasoning: str,
                    exp_content: str,
                    exp_tool_cities: list[str],
                    exp_finish: str,
                ) -> None:
                    sc, saw_done = post_sse_raw(
                        base,
                        "/v1/chat/completions",
                        {
                            "messages": [{"role": "user", "content": f"f1 {label}"}],
                            "tools": weather_tools,
                            "max_tokens": 128,
                            "temperature": 0.0,
                            "seed": seed_val,
                            "stop": stop_list,
                            "stream": True,
                            "chat_template_kwargs": {"enable_thinking": enable_thinking},
                        },
                    )
                    assert saw_done, f"{label}: missing [DONE]"
                    got_r = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in sc if c.get("choices"))
                    got_c = "".join(c["choices"][0]["delta"].get("content", "") for c in sc if c.get("choices"))
                    got_tcs = [
                        tc
                        for c in sc if c.get("choices")
                        for tc in c["choices"][0]["delta"].get("tool_calls", [])
                    ]
                    got_fin = [
                        c["choices"][0]["finish_reason"]
                        for c in sc if c.get("choices") and c["choices"][0].get("finish_reason")
                    ]
                    got_cities = [json.loads(tc["function"]["arguments"]).get("city") for tc in got_tcs]
                    assert got_r == exp_reasoning, f"{label} (stream): reasoning={got_r!r} expected={exp_reasoning!r}"
                    assert got_c == exp_content, f"{label} (stream): content={got_c!r} expected={exp_content!r}"
                    assert got_cities == exp_tool_cities, f"{label} (stream): tool_cities={got_cities!r} expected={exp_tool_cities!r}"
                    assert got_fin == [exp_finish], f"{label} (stream): finish={got_fin!r} expected={[exp_finish]!r}"

                    # Verify non-streaming matches streaming on the exact same stop/tool scenario
                    ns = post_json(
                        base,
                        "/v1/chat/completions",
                        {
                            "messages": [{"role": "user", "content": f"f1 {label}"}],
                            "tools": weather_tools,
                            "max_tokens": 128,
                            "temperature": 0.0,
                            "seed": seed_val,
                            "stop": stop_list,
                            "stream": False,
                            "chat_template_kwargs": {"enable_thinking": enable_thinking},
                        },
                    )
                    ns_ch = ns["choices"][0]
                    ns_msg = ns_ch["message"]
                    ns_r = ns_msg.get("reasoning_content") or ""
                    ns_c = ns_msg.get("content") or ""
                    ns_cities = [json.loads(tc["function"]["arguments"]).get("city") for tc in ns_msg.get("tool_calls", [])]
                    assert ns_r == exp_reasoning, f"{label} (nonstream): reasoning={ns_r!r} expected={exp_reasoning!r}"
                    assert ns_c == exp_content, f"{label} (nonstream): content={ns_c!r} expected={exp_content!r}"
                    assert ns_cities == exp_tool_cities, f"{label} (nonstream): tool_cities={ns_cities!r} expected={exp_tool_cities!r}"
                    assert ns_ch["finish_reason"] == exp_finish, f"{label} (nonstream): finish={ns_ch['finish_reason']!r} expected={exp_finish!r}"

                # Reproduced case 1: stop="<tool_call>\n" must NOT leak "<tool_call>" into content
                run_chat_stream_and_check(
                    "repro1_no_think", 908, False, ["<tool_call>\n"],
                    exp_reasoning="", exp_content="Calling tool.", exp_tool_cities=[], exp_finish="stop",
                )
                run_chat_stream_and_check(
                    "repro1_with_think", 907, True, ["<tool_call>\n"],
                    exp_reasoning="Thinking step.", exp_content="Calling tool.", exp_tool_cities=[], exp_finish="stop",
                )
                # Stop overlapping opening <tool_call> tag from BEFORE, INSIDE, and across </think>
                run_chat_stream_and_check(
                    "overlap_before_open_tag", 908, False, ["tool.<tool_call>\n"],
                    exp_reasoning="", exp_content="Calling ", exp_tool_cities=[], exp_finish="stop",
                )
                run_chat_stream_and_check(
                    "overlap_inside_open_tag", 908, False, ["call>\n"],
                    exp_reasoning="", exp_content="Calling tool.<tool_", exp_tool_cities=[], exp_finish="stop",
                )
                run_chat_stream_and_check(
                    "overlap_across_think_and_tool", 907, True, ["</think>\nCalling tool.<tool_call>\n"],
                    exp_reasoning="Thinking step.", exp_content="", exp_tool_cities=[], exp_finish="stop",
                )
                print("[unit] 22. Round 2 F1(A) stop='<tool_call>\\n' & opening-tag overlaps -> zero tag leak: PASS")

                # 23. Round 2 Finding 1 (part B): complete tool block + END inside stop sequence (reproduced case 2),
                #     closing-tag truncation, stop after tool block, and 2-tool-block stop removing 2nd tool only.
                full_boston_tool = (
                    "<tool_call>\n<function=get_weather>\n<parameter=city>Boston</parameter>\n</function>\n</tool_call>"
                )
                full_paris_tool = (
                    "<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</tool_call>"
                )
                # Reproduced case 2: complete tool block followed by END, whole thing inside stop sequence
                run_chat_stream_and_check(
                    "repro2_full_block_stop_no_think", 908, False, [full_boston_tool + "END"],
                    exp_reasoning="", exp_content="Calling tool.", exp_tool_cities=[], exp_finish="stop",
                )
                run_chat_stream_and_check(
                    "repro2_full_block_stop_with_think", 907, True, [full_boston_tool + "END"],
                    exp_reasoning="Thinking step.", exp_content="Calling tool.", exp_tool_cities=[], exp_finish="stop",
                )
                # Stop overlapping closing </tool_call> tag invalidates the truncated tool block (matches non-streaming)
                run_chat_stream_and_check(
                    "overlap_closing_tag", 908, False, ["</tool_call>END"],
                    exp_reasoning="",
                    exp_content="Calling tool.<tool_call>\n<function=get_weather>\n<parameter=city>Boston</parameter>\n</function>\n",
                    exp_tool_cities=[],
                    exp_finish="stop",
                )
                # Stop strictly AFTER complete tool block preserves the structured tool call without leaking END
                run_chat_stream_and_check(
                    "stop_after_complete_block", 908, False, ["END"],
                    exp_reasoning="", exp_content="Calling tool.", exp_tool_cities=["Boston"], exp_finish="tool_calls",
                )
                # Two tool blocks where stop swallows the 2nd complete tool block + END -> only 1st tool emitted
                run_chat_stream_and_check(
                    "two_tools_stop_second", 909, False, [full_paris_tool + "END"],
                    exp_reasoning="", exp_content="Calling tool.", exp_tool_cities=["Boston"], exp_finish="tool_calls",
                )
                print("[unit] 23. Round 2 F1(B) full-tool-block stop, closing-tag overlap & 2nd-tool truncation: PASS")

                # 24. Round 2 Finding 2: Python numeric validation rejects FP32/int32/int64 overflow/underflow
                #     with 400 BEFORE worker submission (zero worker invocations on bad inputs).
                ev_before_f2 = len(read_mock_events(events_log))
                f2_bad_chat: list[tuple[str, bytes]] = [
                    ("temp_1e40", b'{"messages":[{"role":"user","content":"hi"}],"temperature":1e40}'),
                    ("temp_neg_1e40", b'{"messages":[{"role":"user","content":"hi"}],"temperature":-1e40}'),
                    ("temp_1e39", b'{"messages":[{"role":"user","content":"hi"}],"temperature":1e39}'),
                    ("temp_2_5", json.dumps({"messages": [{"role": "user", "content": "hi"}], "temperature": 2.5}).encode()),
                    ("temp_neg", json.dumps({"messages": [{"role": "user", "content": "hi"}], "temperature": -0.01}).encode()),
                    ("top_p_1e40", b'{"messages":[{"role":"user","content":"hi"}],"top_p":1e40}'),
                    ("top_p_underflow_f32", b'{"messages":[{"role":"user","content":"hi"}],"top_p":1e-300}'),
                    ("top_p_zero", json.dumps({"messages": [{"role": "user", "content": "hi"}], "top_p": 0.0}).encode()),
                    ("top_p_gt1", json.dumps({"messages": [{"role": "user", "content": "hi"}], "top_p": 1.1}).encode()),
                    ("fp_1e40", b'{"messages":[{"role":"user","content":"hi"}],"frequency_penalty":1e40}'),
                    ("pp_neg_1e40", b'{"messages":[{"role":"user","content":"hi"}],"presence_penalty":-1e40}'),
                    ("max_tokens_1e40", b'{"messages":[{"role":"user","content":"hi"}],"max_tokens":1e40}'),
                    ("max_tokens_gt_i32", json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": (1 << 31)}).encode()),
                    ("max_tokens_neg", json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": -1}).encode()),
                    ("mct_1e40", b'{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":1e40}'),
                    ("mct_gt_i32", json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": (1 << 31)}).encode()),
                    ("seed_1e40", b'{"messages":[{"role":"user","content":"hi"}],"seed":1e40}'),
                    ("seed_gt_i64", json.dumps({"messages": [{"role": "user", "content": "hi"}], "seed": (1 << 63)}).encode()),
                    ("seed_lt_i64", json.dumps({"messages": [{"role": "user", "content": "hi"}], "seed": -(1 << 63) - 1}).encode()),
                    ("repeat_window_1e40", b'{"messages":[{"role":"user","content":"hi"}],"repeat_window":1e40}'),
                    ("repeat_window_neg", json.dumps({"messages": [{"role": "user", "content": "hi"}], "repeat_window": -1}).encode()),
                    ("repeat_window_huge", json.dumps({"messages": [{"role": "user", "content": "hi"}], "repeat_window": 100000}).encode()),
                    ("repeat_count_huge", json.dumps({"messages": [{"role": "user", "content": "hi"}], "repeat_count": 5000}).encode()),
                    ("repeat_max_period_huge", json.dumps({"messages": [{"role": "user", "content": "hi"}], "repeat_max_period": 100000}).encode()),
                ]
                for label, payload in f2_bad_chat:
                    rc = post_raw_bytes(base, "/v1/chat/completions", payload)
                    assert rc == 400, f"F2 chat expected 400 for {label}, got {rc}"
                f2_bad_cmpl: list[tuple[str, bytes]] = [
                    ("cmpl_temp_1e40", b'{"prompt":"hi","temperature":1e40}'),
                    ("cmpl_top_p_1e_300", b'{"prompt":"hi","top_p":1e-300}'),
                    ("cmpl_max_tokens_1e40", b'{"prompt":"hi","max_tokens":1e40}'),
                    ("cmpl_seed_1e40", b'{"prompt":"hi","seed":1e40}'),
                    ("cmpl_repeat_window_1e40", b'{"prompt":"hi","repeat_window":1e40}'),
                ]
                for label, payload in f2_bad_cmpl:
                    rc = post_raw_bytes(base, "/v1/completions", payload)
                    assert rc == 400, f"F2 cmpl expected 400 for {label}, got {rc}"
                ev_after_f2 = len(read_mock_events(events_log))
                assert ev_after_f2 == ev_before_f2, (
                    f"F2 invalid numeric params must be rejected BEFORE worker submission: {ev_before_f2} -> {ev_after_f2}"
                )
                # Valid boundary values must still succeed with 200
                r_valid_bounds = post_json(
                    base,
                    "/v1/chat/completions",
                    {
                        "messages": [{"role": "user", "content": "boundary ok"}],
                        "max_tokens": 4,
                        "temperature": 2.0,
                        "top_p": 1.0,
                        "frequency_penalty": -2.0,
                        "presence_penalty": 2.0,
                        "seed": (1 << 63) - 1,
                        "repeat_window": 64,
                        "repeat_count": 3,
                        "repeat_max_period": 1024,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                assert r_valid_bounds["usage"]["completion_tokens"] == 4
                print(
                    f"[unit] 24. Round 2 F2 numeric bounds ({len(f2_bad_chat) + len(f2_bad_cmpl)} invalid -> 400 pre-worker, valid bounds -> 200): PASS"
                )
            finally:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=5)

        # 25. Round 2 Finding 3: Cancelled queued requests must be removed from physical queue & release payload immediately.
        #     Reviewer's exact reproduction: max_queue_depth=1, stalled dispatcher, 10 submit+cancel cycles ->
        #     assert on the physical queue (len(mgr._queue) == 0), not just queued_count, and payload released.
        import argparse as _argparse
        import types as _types
        sys.path.insert(0, str(ROOT / "tools"))
        import cascade_server as _cs  # noqa: E402

        mgr = _cs.EngineWorkerManager(_argparse.Namespace(max_queue_depth=1))
        # Simulate a live worker process with a stalled dispatcher (no _dispatch_thread started)
        mgr._proc = _types.SimpleNamespace(poll=lambda: None, stdin=None)
        submitted_items = []
        for cycle in range(10):
            big_payload = {
                "cmd": "generate",
                "id": f"cancel-mem-{cycle}",
                "input_ids": list(range(4096)),
                "max_tokens": 16,
            }
            wi = mgr.submit(f"cancel-mem-{cycle}", big_payload, stream=False, endpoint="/v1/completions")
            submitted_items.append(wi)
            assert len(mgr._queue) == 1 and mgr.queued_count == 1, (
                f"cycle {cycle}: expected physical len=1, queued_count=1; got {len(mgr._queue)}, {mgr.queued_count}"
            )
            # Confirm 2nd concurrent submit is rejected while slot is occupied
            try:
                mgr.submit(f"overflow-{cycle}", {"input_ids": [1]}, stream=False)
                raise AssertionError("Expected QueueFullError while 1 item is queued")
            except _cs.QueueFullError:
                pass
            assert len(mgr._queue) == 1
            mgr.request_cancel(wi, reason="disconnected")
            assert len(mgr._queue) == 0, f"cycle {cycle}: physical queue still retained {len(mgr._queue)} entries!"
            assert mgr.queued_count == 0, f"cycle {cycle}: queued_count={mgr.queued_count} != 0"
            assert wi.payload == {}, f"cycle {cycle}: cancelled item payload was not released!"
            assert wi.done_event.is_set(), f"cycle {cycle}: cancelled item done_event not set"
        assert len(mgr._queue) == 0 and mgr.queued_count == 0
        assert all(it.payload == {} for it in submitted_items)
        print("[unit] 25. Round 2 F3 stalled dispatcher 10 submit+cancel cycles -> physical queue len=0 & payloads released: PASS")

        # Helpers for SF-8 /health spec_ngram & kv_int8 checks (tests 26 and 27)
        def check_health_spec_kv(cli_flags: list[str], ready_extra: dict | None, exp_spec: bool, exp_kv: bool) -> None:
            hp = find_free_port()
            hb = f"http://127.0.0.1:{hp}"
            henv = os.environ.copy()
            henv["MOCK_EVENTS_LOG"] = str(events_log)
            if ready_extra is not None:
                henv["MOCK_READY_EXTRA_JSON"] = json.dumps(ready_extra)
            else:
                henv.pop("MOCK_READY_EXTRA_JSON", None)
            hproc = subprocess.Popen(
                [
                    str(PY_BIN),
                    str(SERVER_PY),
                    "--engine", str(mock_bin),
                    "--model", "mock.c3k",
                    "--host", "127.0.0.1",
                    "--port", str(hp),
                    *cli_flags,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                env=henv,
            )
            try:
                dl = time.monotonic() + 20.0
                while time.monotonic() < dl:
                    try:
                        hh = get_json(hb, "/health")
                        if hh.get("status") == "ok":
                            break
                    except Exception:
                        time.sleep(0.05)
                else:
                    raise RuntimeError(f"SF-8 mock server failed to start for flags={cli_flags} extra={ready_extra}")
                assert "spec_ngram" in hh and "kv_int8" in hh, f"Missing spec/kv fields in /health: {hh}"
                assert hh["spec_ngram"] is exp_spec, (
                    f"flags={cli_flags} extra={ready_extra}: spec_ngram={hh['spec_ngram']!r} expected={exp_spec!r}"
                )
                assert hh["kv_int8"] is exp_kv, (
                    f"flags={cli_flags} extra={ready_extra}: kv_int8={hh['kv_int8']!r} expected={exp_kv!r}"
                )
            finally:
                hproc.send_signal(signal.SIGTERM)
                hproc.wait(timeout=5)

        # 26. SF-8: /health reports spec_ngram & kv_int8 from worker ready event (on & off, overriding CLI args)
        check_health_spec_kv([], {"spec_ngram": False, "kv_int8": False}, False, False)
        check_health_spec_kv(["--spec-ngram"], {"spec_ngram": True, "kv_int8": False}, True, False)
        check_health_spec_kv(["--kv-int8"], {"spec_ngram": False, "kv_int8": True}, False, True)
        check_health_spec_kv([], {"spec_ngram": True, "kv_int8": True}, True, True)
        # Falsy False from ready event must not be overwritten by truthy CLI fallback
        check_health_spec_kv(["--spec-ngram", "--kv-int8"], {"spec_ngram": False, "kv_int8": False}, False, False)
        print("[unit] 26. SF-8 /health spec_ngram & kv_int8 from ready event (on/off + precedence): PASS")

        # 27. SF-8: /health falls back to ctx.args.{spec_ngram,kv_int8} when ready event omits them
        check_health_spec_kv([], None, False, False)
        check_health_spec_kv(["--spec-ngram"], None, True, False)
        check_health_spec_kv(["--kv-int8"], None, False, True)
        check_health_spec_kv(["--spec-ngram", "--kv-int8"], None, True, True)
        print("[unit] 27. SF-8 /health spec_ngram & kv_int8 fallback to ctx.args (on/off): PASS")

        # Helper for Slice P0 --keep-expert-cache forwarding and /health checks (tests 28 and 29)
        def check_keep_expert_cache(cli_flags: list[str], exp_keep: bool, exp_clear: bool) -> None:
            kp = find_free_port()
            kb = f"http://127.0.0.1:{kp}"
            kenv = os.environ.copy()
            kenv["MOCK_EVENTS_LOG"] = str(events_log)
            kenv.pop("MOCK_READY_EXTRA_JSON", None)
            kproc = subprocess.Popen(
                [
                    str(PY_BIN),
                    str(SERVER_PY),
                    "--engine", str(mock_bin),
                    "--model", "mock.c3k",
                    "--host", "127.0.0.1",
                    "--port", str(kp),
                    *cli_flags,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                env=kenv,
            )
            try:
                dl = time.monotonic() + 20.0
                while time.monotonic() < dl:
                    try:
                        kh = get_json(kb, "/health")
                        if kh.get("status") == "ok":
                            break
                    except Exception:
                        time.sleep(0.05)
                else:
                    raise RuntimeError(f"P0 mock server failed to start for flags={cli_flags}")
                assert "keep_expert_cache" in kh, f"Missing keep_expert_cache in /health: {kh}"
                assert kh["keep_expert_cache"] is exp_keep, (
                    f"flags={cli_flags}: /health keep_expert_cache={kh['keep_expert_cache']!r} expected={exp_keep!r}"
                )
                ev_before = len(read_mock_events(events_log))
                r_chat = post_json(
                    kb,
                    "/v1/chat/completions",
                    {
                        "model": "cascade-3",
                        "messages": [{"role": "user", "content": "p0 chat check"}],
                        "max_tokens": 4,
                        "temperature": 0.0,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                assert r_chat["usage"]["completion_tokens"] == 4
                r_cmpl = post_json(
                    kb,
                    "/v1/completions",
                    {"model": "cascade-3", "prompt": "p0 cmpl check", "max_tokens": 4, "temperature": 0.0},
                )
                assert r_cmpl["usage"]["completion_tokens"] == 4
                evs = read_mock_events(events_log)[ev_before:]
                assert len(evs) == 2, f"Expected 2 worker events for flags={cli_flags}, got {evs}"
                for ev in evs:
                    assert ev.get("clear_expert_cache") is exp_clear, (
                        f"flags={cli_flags}: forwarded clear_expert_cache={ev.get('clear_expert_cache')!r} expected={exp_clear!r}"
                    )
            finally:
                kproc.send_signal(signal.SIGTERM)
                kproc.wait(timeout=5)

        # 28. Slice P0: default forwards clear_expert_cache=true and /health reports keep_expert_cache=false
        check_keep_expert_cache([], False, True)
        print("[unit] 28. Slice P0 default clear_expert_cache=true & /health keep_expert_cache=false: PASS")

        # 29. Slice P0: --keep-expert-cache forwards clear_expert_cache=false and /health reports keep_expert_cache=true
        check_keep_expert_cache(["--keep-expert-cache"], True, False)
        print("[unit] 29. Slice P0 --keep-expert-cache clear_expert_cache=false & /health keep_expert_cache=true: PASS")

        print("[unit] ALL 29 GUARDRAIL & ROBUSTNESS UNIT TESTS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
