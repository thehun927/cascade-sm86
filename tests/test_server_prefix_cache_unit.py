#!/usr/bin/env python3
"""Zero-VRAM end-to-end HTTP unit tests for Sluice Slice P2 prefix-cache serving.

Spawns tools/cascade_server.py with a fast mock --serve-worker script on ephemeral
localhost ports (never touches GPU or production port 8091) to verify:
  - Opt-in matrix (--prefix-cache OFF/ON x cache_prompt omitted/true/false/non-boolean)
  - Worker CLI flag forwarding (--prefix-cache, --prefix-cache-span, --prefix-cache-max-checkpoints)
  - usage.prompt_tokens_details.cached_tokens on all 4 HTTP paths (chat & completions x non-stream & stream)
  - stream_options.include_usage on both /v1/chat/completions and /v1/completions
  - Stop-sequence early cancel with done-event timeout (uses confirmed 'cache' event or 0 if absent)
  - Defensive clamping (<= prompt_tokens) and 'done' refresh of 'cache' event values
  - /health prefix_cache* fields, ready-event precedence, and CLI fallback without regressing existing fields
  - Python startup validation and C++ --serve-worker fail-fast flag validation
"""

from __future__ import annotations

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
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SERVER_PY = ROOT / "tools/cascade_server.py"
PY_BIN = ROOT / ".venv/bin/python3"
ENGINE_BIN = ROOT / "build/cascade_engine"

MOCK_WORKER_CODE = r"""#!/usr/bin/env python3
import collections, json, os, sys, threading, time

EVENTS_LOG = os.environ.get("MOCK_EVENTS_LOG", "")
ARGV_FILE = os.environ.get("MOCK_ARGV_FILE", "")
if ARGV_FILE:
    with open(ARGV_FILE, "w", encoding="utf-8") as f:
        json.dump(sys.argv[1:], f)

def log_event(obj):
    if not EVENTS_LOG:
        return
    with open(EVENTS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")

def get_flag_val(flag, default):
    if flag in sys.argv:
        idx = sys.argv.index(flag)
        if idx + 1 < len(sys.argv):
            return int(sys.argv[idx + 1])
    return default

pc_on = "--prefix-cache" in sys.argv
pc_span = get_flag_val("--prefix-cache-span", 8192)
pc_max_ck = get_flag_val("--prefix-cache-max-checkpoints", 32)

_ready_event = {
    "event": "ready",
    "ctx": 262144,
    "chunk": 512,
    "vocab_size": 131072,
    "cache_slots": 660,
    "max_bg_promos": 1,
    "spec_ngram": False,
    "kv_int8": False,
    "prefix_cache": pc_on,
    "prefix_cache_span": pc_span,
    "prefix_cache_max_checkpoints": pc_max_ck,
    "load_s": 0.01,
    "vram_free_mib": 310.0,
    "vram_total_mib": 8192.0,
}
if os.environ.get("MOCK_OMIT_READY_PC") == "1":
    _ready_event.pop("prefix_cache", None)
    _ready_event.pop("prefix_cache_span", None)
    _ready_event.pop("prefix_cache_max_checkpoints", None)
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

# Real Cascade-3 token sequences: "Hello world! STOP" + " spam"
STOP_PREFIX_TOKS = [22177, 4304, 1033, 8553, 14748]
STOP_SPAM_TOK = 99690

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
        active_id = req_id
        cancel_active = False
    input_ids = req["input_ids"]
    prompt_len = len(input_ids)
    max_tokens = int(req.get("max_tokens", 16))
    stream = bool(req.get("stream", False))
    seed = int(req.get("seed", 0)) if req.get("has_seed") else 0
    cache_prompt = req.get("cache_prompt")

    log_event({
        "id": req_id,
        "seed": seed,
        "prompt_len": prompt_len,
        "has_cache_prompt": "cache_prompt" in req,
        "cache_prompt": cache_prompt,
        "pc_on": pc_on,
    })

    if not pc_on or cache_prompt is False:
        cached_n = 0
        restore_s = 0.0
        pc_toks = 0 if not pc_on else 0
        pc_ck = 0
    elif seed == 913:
        # Deliberately over-report > prompt_tokens to verify defensive clamping
        cached_n = 999999
        restore_s = 0.0025
        pc_toks = prompt_len
        pc_ck = 2
    elif seed == 914:
        # Early cache event differs from done event to verify done refreshes state
        cached_n = max(1, prompt_len - 1)
        restore_s = 0.0042
        pc_toks = prompt_len
        pc_ck = 3
    elif seed in (911, 912):
        cached_n = min(3, prompt_len) if seed == 911 else 0
        restore_s = 0.0021 if seed == 911 else 0.0
        pc_toks = cached_n
        pc_ck = 1 if cached_n > 0 else 0
    else:
        cached_n = max(0, prompt_len - 1)
        restore_s = 0.0019 if cached_n > 0 else 0.0
        pc_toks = prompt_len
        pc_ck = 2

    # Emit early 'cache' event strictly before first 'tok' (except seed 912: simulate missing cache event)
    if seed != 912:
        sys.stdout.write(json.dumps({
            "event": "cache",
            "id": req_id,
            "cached_tokens": cached_n,
            "restore_s": restore_s,
        }) + "\n")
        sys.stdout.flush()

    gen_ids = []
    cancelled = False
    for step in range(max_tokens):
        with cv:
            if cancel_active:
                cancelled = True
                break
        if seed in (911, 912):
            cur_tok = STOP_PREFIX_TOKS[step] if step < len(STOP_PREFIX_TOKS) else STOP_SPAM_TOK
            time.sleep(0.01)
        else:
            cur_tok = 1049
        gen_ids.append(cur_tok)
        if stream:
            sys.stdout.write(json.dumps({"event": "tok", "id": req_id, "tok": cur_tok, "step": step}) + "\n")
            sys.stdout.flush()

    with cv:
        active_id = ""
        if cancel_active:
            cancelled = True
        cancel_active = False

    # For seeds 911/912, delay 'done' beyond Python's 2.0s stop-truncation wait timeout
    if seed in (911, 912) and cancelled:
        time.sleep(2.4)

    done_cached = max(0, cached_n - 2) if seed == 914 else cached_n
    done_restore = 0.0033 if seed == 914 else restore_s
    sys.stdout.write(json.dumps({
        "event": "done",
        "id": req_id,
        "generated_ids": gen_ids,
        "stop_reason": "cancelled" if cancelled else "length",
        "eos_token_hit": -1,
        "cancelled": cancelled,
        "repeat_breaker": False,
        "repeat_period": 0,
        "repeat_window": 0,
        "repeat_count": 0,
        "prompt_tokens": prompt_len,
        "completion_tokens": len(gen_ids),
        "cached_tokens": done_cached,
        "restore_s": done_restore,
        "prefix_cache_tokens": pc_toks,
        "prefix_cache_checkpoints": pc_ck,
        "prefill_s": 0.001,
        "seed_s": 0.0,
        "decode_s": 0.001,
        "prefill_tps": prompt_len / 0.001,
        "decode_tps": len(gen_ids) / 0.001,
    }) + "\n")
    sys.stdout.flush()
"""


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def get_json(base: str, path: str) -> dict[str, Any]:
    with urllib.request.urlopen(f"{base}{path}", timeout=5) as r:
        assert r.status == 200
        return json.loads(r.read().decode("utf-8"))


def post_json(base: str, path: str, body: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{base}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        assert r.status == 200
        return json.loads(r.read().decode("utf-8"))


def post_status(base: str, path: str, body: dict[str, Any]) -> tuple[int, str]:
    req = urllib.request.Request(
        f"{base}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode("utf-8")
    except urllib.error.HTTPError as he:
        return he.code, he.read().decode("utf-8")


def post_sse_raw(base: str, path: str, body: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    req = urllib.request.Request(
        f"{base}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks: list[dict[str, Any]] = []
    saw_done = False
    with urllib.request.urlopen(req, timeout=30) as r:
        assert r.status == 200
        for raw in r:
            s = raw.decode("utf-8").strip()
            if s.startswith("data: "):
                if s[6:] == "[DONE]":
                    saw_done = True
                else:
                    chunks.append(json.loads(s[6:]))
    return chunks, saw_done


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def start_mock_server(
    mock_bin: Path,
    cli_flags: list[str],
    extra_env: dict[str, str] | None = None,
) -> tuple[subprocess.Popen[str], str, Path, Path]:
    port = find_free_port()
    base = f"http://127.0.0.1:{port}"
    td = mock_bin.parent
    events_log = td / f"events_{port}.jsonl"
    argv_file = td / f"argv_{port}.json"
    env = os.environ.copy()
    env["MOCK_EVENTS_LOG"] = str(events_log)
    env["MOCK_ARGV_FILE"] = str(argv_file)
    if extra_env:
        env.update(extra_env)
    proc = subprocess.Popen(
        [
            str(PY_BIN),
            str(SERVER_PY),
            "--engine", str(mock_bin),
            "--model", "mock.c3k",
            "--host", "127.0.0.1",
            "--port", str(port),
            *cli_flags,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
        env=env,
    )
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Mock server exited early (rc={proc.returncode})")
        try:
            if get_json(base, "/health").get("status") == "ok":
                return proc, base, events_log, argv_file
        except Exception:
            time.sleep(0.05)
    proc.terminate()
    proc.wait(timeout=5)
    raise RuntimeError(f"Mock server failed to become ready for flags={cli_flags}")


def stop_mock_server(proc: subprocess.Popen[str]) -> None:
    proc.send_signal(signal.SIGTERM)
    proc.wait(timeout=5)


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        mock_bin = Path(td) / "mock_engine.py"
        mock_bin.write_text(MOCK_WORKER_CODE, encoding="utf-8")
        mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)

        # --- Server OFF (default) ---
        proc_off, base_off, ev_off, argv_off = start_mock_server(mock_bin, [])
        try:
            # 1. Worker CLI forwarding (OFF) & idle /health schema without regressions
            spawn_argv = json.loads(argv_off.read_text(encoding="utf-8"))
            assert "--prefix-cache" not in spawn_argv, f"OFF server must not pass --prefix-cache: {spawn_argv}"
            assert "--prefix-cache-span" in spawn_argv and spawn_argv[spawn_argv.index("--prefix-cache-span") + 1] == "8192", spawn_argv
            assert (
                "--prefix-cache-max-checkpoints" in spawn_argv
                and spawn_argv[spawn_argv.index("--prefix-cache-max-checkpoints") + 1] == "32"
            ), spawn_argv
            h_off = get_json(base_off, "/health")
            for k in (
                "status", "model", "ctx", "cache_slots", "max_bg_promos",
                "spec_ngram", "kv_int8", "busy", "queue_depth", "requests_served",
                "prefix_cache", "prefix_cache_span", "prefix_cache_tokens", "prefix_cache_checkpoints",
            ):
                assert k in h_off, f"Missing /health key {k!r}: {h_off}"
            assert h_off["prefix_cache"] is False
            assert h_off["prefix_cache_span"] == 8192
            assert h_off["prefix_cache_tokens"] == 0
            assert h_off["prefix_cache_checkpoints"] == 0
            assert "current" not in h_off
            print("[pc-unit] 1. server OFF CLI forwarding + /health schema (no regressions): PASS")

            # 2. Server OFF + cache_prompt: true -> runs cleanly, cached_tokens == 0 on both endpoints
            r_chat_off = post_json(
                base_off,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "cache off chat"}],
                    "max_tokens": 4,
                    "temperature": 0.0,
                    "cache_prompt": True,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            assert r_chat_off["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}
            assert r_chat_off["timings"]["cached_tokens"] == 0
            assert r_chat_off["timings"]["restore_s"] == 0.0

            r_cmpl_off = post_json(
                base_off,
                "/v1/completions",
                {"prompt": "cache off raw", "max_tokens": 4, "temperature": 0.0, "cache_prompt": True},
            )
            assert r_cmpl_off["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}
            assert r_cmpl_off["timings"]["cached_tokens"] == 0
            assert r_cmpl_off["timings"]["restore_s"] == 0.0
            evs = read_jsonl(ev_off)
            assert len(evs) == 2 and all(e["has_cache_prompt"] and e["cache_prompt"] is True for e in evs)
            print("[pc-unit] 2. server OFF + cache_prompt=true -> 200, cached_tokens==0 (chat & completions): PASS")

            # 3. Non-boolean cache_prompt -> HTTP 400 pre-worker on both endpoints (stream & non-stream)
            ev_count_before = len(read_jsonl(ev_off))
            bad_values: list[Any] = ["true", "false", 1, 0, None, [], {}]
            for val in bad_values:
                for stream_flag in (False, True):
                    rc_c, body_c = post_status(
                        base_off,
                        "/v1/chat/completions",
                        {
                            "messages": [{"role": "user", "content": "bad cache_prompt"}],
                            "max_tokens": 4,
                            "cache_prompt": val,
                            "stream": stream_flag,
                        },
                    )
                    assert rc_c == 400 and "cache_prompt" in body_c, f"chat val={val!r} stream={stream_flag}: {rc_c} {body_c}"
                    rc_r, body_r = post_status(
                        base_off,
                        "/v1/completions",
                        {
                            "prompt": "bad cache_prompt",
                            "max_tokens": 4,
                            "cache_prompt": val,
                            "stream": stream_flag,
                        },
                    )
                    assert rc_r == 400 and "cache_prompt" in body_r, f"cmpl val={val!r} stream={stream_flag}: {rc_r} {body_r}"
            assert len(read_jsonl(ev_off)) == ev_count_before, "Invalid cache_prompt must fail before worker submit"
            print("[pc-unit] 3. non-boolean cache_prompt -> HTTP 400 pre-worker (both endpoints, stream & non-stream): PASS")
        finally:
            stop_mock_server(proc_off)

        # --- Server ON ---
        proc_on, base_on, ev_on, argv_on = start_mock_server(
            mock_bin,
            ["--prefix-cache", "--prefix-cache-span", "4096", "--prefix-cache-max-checkpoints", "16"],
        )
        try:
            # 4. Worker CLI forwarding (ON) & initial /health values before first request
            spawn_argv_on = json.loads(argv_on.read_text(encoding="utf-8"))
            assert "--prefix-cache" in spawn_argv_on, spawn_argv_on
            assert spawn_argv_on[spawn_argv_on.index("--prefix-cache-span") + 1] == "4096", spawn_argv_on
            assert spawn_argv_on[spawn_argv_on.index("--prefix-cache-max-checkpoints") + 1] == "16", spawn_argv_on
            h_on0 = get_json(base_on, "/health")
            assert h_on0["prefix_cache"] is True
            assert h_on0["prefix_cache_span"] == 4096
            assert h_on0["prefix_cache_tokens"] == 0
            assert h_on0["prefix_cache_checkpoints"] == 0
            print("[pc-unit] 4. server ON CLI forwarding + initial /health fields: PASS")

            # 5. Server ON opt-in matrix: omitted -> true; false -> false & cached_tokens == 0
            ev_b = len(read_jsonl(ev_on))
            r_omit_chat = post_json(
                base_on,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "default cache_prompt chat"}],
                    "max_tokens": 4,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            r_false_chat = post_json(
                base_on,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "opt out cache_prompt chat"}],
                    "max_tokens": 4,
                    "temperature": 0.0,
                    "cache_prompt": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            r_omit_cmpl = post_json(
                base_on,
                "/v1/completions",
                {"prompt": "default cache_prompt raw", "max_tokens": 4, "temperature": 0.0},
            )
            r_false_cmpl = post_json(
                base_on,
                "/v1/completions",
                {"prompt": "opt out cache_prompt raw", "max_tokens": 4, "temperature": 0.0, "cache_prompt": False},
            )
            evs_m = read_jsonl(ev_on)[ev_b:]
            assert [e["cache_prompt"] for e in evs_m] == [True, False, True, False], evs_m
            assert all(e["has_cache_prompt"] for e in evs_m), evs_m
            assert r_omit_chat["usage"]["prompt_tokens_details"]["cached_tokens"] == r_omit_chat["usage"]["prompt_tokens"] - 1
            assert r_false_chat["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}
            assert r_omit_cmpl["usage"]["prompt_tokens_details"]["cached_tokens"] == r_omit_cmpl["usage"]["prompt_tokens"] - 1
            assert r_false_cmpl["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}
            print("[pc-unit] 5. server ON opt-in matrix (omitted->true, false->false/0 on both endpoints): PASS")

            # 6. All 4 HTTP paths usage.prompt_tokens_details.cached_tokens + timings + /health update
            #    (a) non-stream chat (already checked above; check timings fields)
            assert r_omit_chat["timings"]["cached_tokens"] == r_omit_chat["usage"]["prompt_tokens"] - 1
            assert r_omit_chat["timings"]["restore_s"] == 0.0019
            #    (b) non-stream completions
            assert r_omit_cmpl["timings"]["cached_tokens"] == r_omit_cmpl["usage"]["prompt_tokens"] - 1
            assert r_omit_cmpl["timings"]["restore_s"] == 0.0019
            #    (c) stream chat with include_usage=True
            sc_chat, done_c = post_sse_raw(
                base_on,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "stream usage chat"}],
                    "max_tokens": 4,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            assert done_c and sc_chat[-1]["choices"] == []
            u_sc_chat = sc_chat[-1]["usage"]
            assert u_sc_chat["prompt_tokens_details"] == {"cached_tokens": u_sc_chat["prompt_tokens"] - 1}
            assert u_sc_chat["total_tokens"] == u_sc_chat["prompt_tokens"] + u_sc_chat["completion_tokens"]
            #    (d) stream completions with include_usage=True
            sc_cmpl, done_r = post_sse_raw(
                base_on,
                "/v1/completions",
                {
                    "prompt": "stream usage completions",
                    "max_tokens": 4,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
            assert done_r and sc_cmpl[-1]["choices"] == []
            assert sc_cmpl[-1]["object"] == "text_completion"
            u_sc_cmpl = sc_cmpl[-1]["usage"]
            assert u_sc_cmpl["prompt_tokens_details"] == {"cached_tokens": u_sc_cmpl["prompt_tokens"] - 1}
            assert u_sc_cmpl["total_tokens"] == u_sc_cmpl["prompt_tokens"] + u_sc_cmpl["completion_tokens"]
            #    Verify /health updated prefix_cache_tokens & prefix_cache_checkpoints from worker 'done'
            h_on1 = get_json(base_on, "/health")
            assert h_on1["prefix_cache_tokens"] == u_sc_cmpl["prompt_tokens"], (h_on1, u_sc_cmpl)
            assert h_on1["prefix_cache_checkpoints"] == 2, h_on1
            #    Verify streaming completions WITHOUT include_usage omits usage chunk
            sc_cmpl_nou, done_r_nou = post_sse_raw(
                base_on,
                "/v1/completions",
                {"prompt": "stream no usage", "max_tokens": 4, "temperature": 0.0, "stream": True},
            )
            assert done_r_nou and all("usage" not in c for c in sc_cmpl_nou)
            print("[pc-unit] 6. usage schema on all 4 paths + timings + /health live cache counts: PASS")

            # 7. Stop-sequence early cancel with done timeout (>2.0s) preserves confirmed early 'cache' event
            for ep, payload in [
                (
                    "/v1/chat/completions",
                    {
                        "messages": [{"role": "user", "content": "stop cache hit"}],
                        "max_tokens": 200,
                        "temperature": 0.0,
                        "seed": 911,
                        "stop": ["STOP"],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                ),
                (
                    "/v1/completions",
                    {
                        "prompt": "stop cache hit raw",
                        "max_tokens": 200,
                        "temperature": 0.0,
                        "seed": 911,
                        "stop": ["STOP"],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                ),
            ]:
                sc, saw_done = post_sse_raw(base_on, ep, payload)
                assert saw_done and sc[-1]["choices"] == [], f"{ep}: {sc}"
                u = sc[-1]["usage"]
                assert u["prompt_tokens_details"] == {"cached_tokens": 3}, f"{ep}: expected confirmed 3, got {u}"
                # Wait briefly so mock worker finishes its 2.4s delayed done before next request
                for _ in range(30):
                    if not get_json(base_on, "/health")["busy"]:
                        break
                    time.sleep(0.05)
            print("[pc-unit] 7. stop-cancel with done timeout uses confirmed early 'cache' event (chat & completions): PASS")

            # 8. Stop-sequence early cancel with done timeout and NO 'cache' event -> cached_tokens == 0
            for ep, payload in [
                (
                    "/v1/chat/completions",
                    {
                        "messages": [{"role": "user", "content": "stop no cache event"}],
                        "max_tokens": 200,
                        "temperature": 0.0,
                        "seed": 912,
                        "stop": ["STOP"],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                ),
                (
                    "/v1/completions",
                    {
                        "prompt": "stop no cache event raw",
                        "max_tokens": 200,
                        "temperature": 0.0,
                        "seed": 912,
                        "stop": ["STOP"],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                ),
            ]:
                sc, saw_done = post_sse_raw(base_on, ep, payload)
                assert saw_done and sc[-1]["choices"] == [], f"{ep}: {sc}"
                u = sc[-1]["usage"]
                assert u["prompt_tokens_details"] == {"cached_tokens": 0}, f"{ep}: expected 0, got {u}"
                for _ in range(30):
                    if not get_json(base_on, "/health")["busy"]:
                        break
                    time.sleep(0.05)
            print("[pc-unit] 8. stop-cancel with done timeout and missing 'cache' event -> 0 (chat & completions): PASS")

            # 9. Defensive clamp (<= prompt_tokens) & 'done' refresh of 'cache' event values
            r_clamp = post_json(
                base_on,
                "/v1/completions",
                {"prompt": "clamp test prompt", "max_tokens": 4, "temperature": 0.0, "seed": 913},
            )
            p_clamp = r_clamp["usage"]["prompt_tokens"]
            assert r_clamp["usage"]["prompt_tokens_details"] == {"cached_tokens": p_clamp}
            assert r_clamp["timings"]["cached_tokens"] == p_clamp

            r_refresh = post_json(
                base_on,
                "/v1/completions",
                {"prompt": "refresh from done test", "max_tokens": 4, "temperature": 0.0, "seed": 914},
            )
            exp_ref = max(0, max(1, r_refresh["usage"]["prompt_tokens"] - 1) - 2)
            assert r_refresh["usage"]["prompt_tokens_details"] == {"cached_tokens": exp_ref}
            assert r_refresh["timings"]["cached_tokens"] == exp_ref
            assert r_refresh["timings"]["restore_s"] == 0.0033
            print("[pc-unit] 9. defensive clamp (<= prompt_tokens) + 'done' refresh of cache values: PASS")
        finally:
            stop_mock_server(proc_on)

        # 10. /health SF-8 precedence (ready False overrides CLI --prefix-cache) & fallback when omitted
        proc_prec, base_prec, _, _ = start_mock_server(
            mock_bin,
            ["--prefix-cache", "--prefix-cache-span", "4096"],
            extra_env={"MOCK_READY_EXTRA_JSON": json.dumps({"prefix_cache": False, "prefix_cache_span": 8192})},
        )
        try:
            hp = get_json(base_prec, "/health")
            assert hp["prefix_cache"] is False and hp["prefix_cache_span"] == 8192, hp
        finally:
            stop_mock_server(proc_prec)

        proc_fb, base_fb, _, _ = start_mock_server(
            mock_bin,
            ["--prefix-cache", "--prefix-cache-span", "2048"],
            extra_env={"MOCK_OMIT_READY_PC": "1"},
        )
        try:
            hf = get_json(base_fb, "/health")
            assert hf["prefix_cache"] is True and hf["prefix_cache_span"] == 2048, hf
        finally:
            stop_mock_server(proc_fb)
        print("[pc-unit] 10. /health ready-event precedence (incl. falsy False) + CLI fallback: PASS")

        # 11. Python startup validation for invalid span / max-checkpoints
        for bad_flags, expected_tok in [
            (["--prefix-cache-span", "1000"], "--prefix-cache-span"),
            (["--prefix-cache-span", "65536"], "--prefix-cache-span"),
            (["--prefix-cache-span", "256"], "--prefix-cache-span"),
            (["--prefix-cache-max-checkpoints", "0"], "--prefix-cache-max-checkpoints"),
            (["--prefix-cache-max-checkpoints", "-2"], "--prefix-cache-max-checkpoints"),
        ]:
            res = subprocess.run(
                [str(PY_BIN), str(SERVER_PY), "--engine", str(mock_bin), "--model", "mock.c3k", *bad_flags],
                capture_output=True,
                text=True,
                timeout=10,
            )
            assert res.returncode != 0, f"Expected startup failure for {bad_flags}"
            assert expected_tok in res.stderr, f"Missing {expected_tok!r} in stderr for {bad_flags}: {res.stderr!r}"
        print("[pc-unit] 11. Python startup validation rejects bad span/max-checkpoints: PASS")

        # 12. C++ --serve-worker fail-fast flag validation (0 VRAM, fails before model load)
        if ENGINE_BIN.exists():
            for bad_flags, expected_tok in [
                (["--prefix-cache-span", "1000"], "--prefix-cache-span"),
                (["--prefix-cache-span", "65536"], "--prefix-cache-span"),
                (["--prefix-cache-span", "256"], "--prefix-cache-span"),
                (["--prefix-cache-span", "abc"], "--prefix-cache-span"),
                (["--prefix-cache-span"], "--prefix-cache-span"),
                (["--prefix-cache-max-checkpoints", "0"], "--prefix-cache-max-checkpoints"),
                (["--prefix-cache-max-checkpoints", "-1"], "--prefix-cache-max-checkpoints"),
                (["--prefix-cache-max-checkpoints", "xyz"], "--prefix-cache-max-checkpoints"),
                (["--prefix-cache-max-checkpoints"], "--prefix-cache-max-checkpoints"),
            ]:
                res = subprocess.run(
                    [str(ENGINE_BIN), "--serve-worker", "nonexistent_should_not_load.c3k", *bad_flags],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                assert res.returncode != 0, f"Expected C++ worker failure for {bad_flags}"
                assert expected_tok in res.stderr, f"Missing {expected_tok!r} in stderr for {bad_flags}: {res.stderr!r}"
            print("[pc-unit] 12. C++ --serve-worker fail-fast flag validation (pre-model-load): PASS")
        else:
            print(f"[pc-unit] 12. SKIPPED ({ENGINE_BIN} missing)")

        print("[pc-unit] ALL 12 PREFIX-CACHE UNIT TESTS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
