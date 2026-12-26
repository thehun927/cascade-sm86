#!/usr/bin/env python3
"""Minimal OpenAI-compatible HTTP server wrapping Cascade-Mabel's qualified sm_86 engine.

Design invariants:
  - Tokenization, BOS, and chat_template.jinja use the exact AutoTokenizer path
    from tools/build_golden_prompts.py (no tokenizer/template reimplementation).
  - Single persistent cascade_engine --serve-worker child process holds the
    qualified .c3k container at fixed 256k context (f16 KV default, bg=1).
  - Sequential single-slot execution backed by an unbounded FIFO queue:
    concurrent requests queue cleanly and are never rejected.
  - GET /health and GET /v1/models never block on active generation.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import queue
import re
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from transformers import AutoTokenizer

try:
    from jinja2 import TemplateError
except ImportError:
    TemplateError = ValueError  # type: ignore[misc,assignment]

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENGINE = ROOT / "build/cascade_engine"
DEFAULT_MODEL = ROOT / "models/cascade3_iq4nl_qcore_mambaq8.c3k"
DEFAULT_TOKENIZER = ROOT / "models/Nemotron-Labs-Cascade-3-30B-A3B"
DEFAULT_EOS_IDS = [11, 2]
ALLOWED_CHAT_TEMPLATE_KWARGS = frozenset({"enable_thinking", "truncate_history_thinking", "render_tool_as_user"})
INT32_MAX = (1 << 31) - 1
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
TEMP_MIN = 0.0
TEMP_MAX = 2.0
PENALTY_MIN = -2.0
PENALTY_MAX = 2.0
REPEAT_WINDOW_MAX = 65536
REPEAT_COUNT_MAX = 1024
REPEAT_MAX_PERIOD_MAX = 65536


class PayloadTooLargeError(Exception):
    """Raised when an HTTP request body exceeds --max-body-mib."""


class QueueFullError(Exception):
    """Raised when the single-slot worker FIFO queue reaches --max-queue-depth."""

TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([^>\s]+)\s*>(.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
PARAM_RE = re.compile(
    r"<parameter=([^>\s]+)\s*>(.*?)</parameter>",
    re.DOTALL,
)


def _strip_single_edge_newline(val: str) -> str:
    if val.startswith("\r\n"):
        val = val[2:]
    elif val.startswith("\n"):
        val = val[1:]
    if val.endswith("\r\n"):
        val = val[:-2]
    elif val.endswith("\n"):
        val = val[:-1]
    return val


def _build_tool_param_types(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, str]]:
    """Map tool_name -> {param_name -> json_schema_type} for typed argument coercion."""
    out: dict[str, dict[str, str]] = {}
    if not tools:
        return out
    for t in tools:
        fn = t.get("function", t) if isinstance(t, dict) else None
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        params = fn.get("parameters")
        if not isinstance(name, str) or not isinstance(params, dict):
            continue
        props = params.get("properties")
        if not isinstance(props, dict):
            continue
        pmap: dict[str, str] = {}
        for pname, pspec in props.items():
            if isinstance(pspec, dict) and isinstance(pspec.get("type"), str):
                pmap[pname] = pspec["type"].lower()
        out[name] = pmap
    return out


def _coerce_param_value(raw_val: str, schema_type: str | None) -> Any:
    if schema_type == "integer":
        try:
            return int(raw_val.strip())
        except ValueError:
            return raw_val
    if schema_type == "number":
        s = raw_val.strip()
        try:
            f = float(s)
            return int(s) if (s.lstrip("+-").isdigit()) else f
        except ValueError:
            return raw_val
    if schema_type == "boolean":
        s = raw_val.strip().lower()
        if s == "true":
            return True
        if s == "false":
            return False
        return raw_val
    if schema_type in ("object", "array"):
        try:
            return json.loads(raw_val.strip())
        except json.JSONDecodeError:
            return raw_val
    return raw_val


def parse_tool_calls(
    text: str, tools: list[dict[str, Any]] | None
) -> tuple[str | None, list[dict[str, Any]]]:
    """Parse Cascade-3 XML <tool_call><function=...> blocks into OpenAI tool_calls."""
    matches = list(TOOL_CALL_RE.finditer(text))
    if not matches:
        return text, []

    type_map = _build_tool_param_types(tools)
    tool_calls: list[dict[str, Any]] = []
    for m in matches:
        fn_name = m.group(1).strip()
        body = m.group(2)
        param_types = type_map.get(fn_name, {})
        args: dict[str, Any] = {}
        for pm in PARAM_RE.finditer(body):
            pname = pm.group(1).strip()
            pval = _strip_single_edge_newline(pm.group(2))
            args[pname] = _coerce_param_value(pval, param_types.get(pname))
        tool_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        )

    # Keep any natural-language text outside the tool_call blocks; OpenAI convention is null if empty.
    cleaned = TOOL_CALL_RE.sub("", text).strip()
    return (cleaned if cleaned else None), tool_calls


def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is not allowed: {val}")


def _parse_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite number, not boolean")
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(f):
        raise ValueError(f"{name} must be a finite number")
    return f


def _parse_finite_f32(
    val: Any,
    name: str,
    lo: float,
    hi: float,
    *,
    lo_exclusive: bool = False,
) -> float:
    f = _parse_finite_float(val, name)
    try:
        f32 = struct.unpack("!f", struct.pack("!f", f))[0]
    except OverflowError as exc:
        raise ValueError(f"{name} out of float32 range") from exc
    if not math.isfinite(f32):
        raise ValueError(f"{name} must be finite in float32")
    if lo_exclusive:
        if not (f > lo and f <= hi and f32 > lo and f32 <= hi):
            raise ValueError(f"{name} must be in ({lo}, {hi}] (float32)")
    else:
        if not (lo <= f <= hi and lo <= f32 <= hi):
            raise ValueError(f"{name} must be in [{lo}, {hi}] (float32)")
    return f


def _parse_int_param(
    val: Any,
    name: str,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be an integer, not boolean")
    if isinstance(val, int):
        out = val
    elif isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            raise ValueError(f"{name} must be an integer")
        out = int(val)
    elif isinstance(val, str):
        try:
            out = int(val.strip())
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer") from exc
    else:
        raise ValueError(f"{name} must be an integer")
    if min_val is not None and out < min_val:
        raise ValueError(f"{name} must be >= {min_val}")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val}")
    return out


def normalize_messages_for_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize OpenAI chat messages for chat_template.jinja without changing standard messages.

    - Joins OpenAI multi-part text arrays [{"type": "text", "text": "..."}] into a string.
    - Parses JSON-string tool_calls[*].function.arguments into dicts (chat_template.jinja uses |items).
    - Converts assistant content=None to "".
    """
    out: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("Each message must be a JSON object")
        m = dict(msg)
        role = m.get("role")
        if not isinstance(role, str) or not role:
            raise ValueError("Each message must have a non-empty string role")
        content = m.get("content")
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text_val = part.get("text", "")
                    if text_val is None or not isinstance(text_val, str):
                        raise ValueError("Message content text part must be a string")
                    parts.append(text_val)
                elif isinstance(part, str):
                    parts.append(part)
                else:
                    raise ValueError("Unsupported message content part format")
            m["content"] = "".join(parts)
        elif content is None:
            if role == "assistant":
                m["content"] = ""
            else:
                raise ValueError(f"Message with role '{role}' cannot have null content")
        elif not isinstance(content, str):
            raise ValueError(f"Message content must be a string or list, got {type(content).__name__}")

        if role == "assistant" and m.get("tool_calls") is not None:
            if not isinstance(m["tool_calls"], list):
                raise ValueError("tool_calls must be a list")
            norm_tcs = []
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    raise ValueError("Each tool_call must be a JSON object")
                tc_copy = dict(tc)
                fn = tc_copy.get("function")
                if fn is not None:
                    if not isinstance(fn, dict):
                        raise ValueError("tool_call.function must be a JSON object")
                    fn_copy = dict(fn)
                    if not isinstance(fn_copy.get("name"), str) or not fn_copy["name"]:
                        raise ValueError("tool_call.function.name must be a non-empty string")
                    args = fn_copy.get("arguments")
                    if isinstance(args, str):
                        try:
                            parsed = json.loads(args, parse_constant=_reject_json_constant)
                        except json.JSONDecodeError as exc:
                            raise ValueError(f"tool_call.function.arguments is not valid JSON: {exc}") from exc
                        if not isinstance(parsed, dict):
                            raise ValueError("tool_call.function.arguments must decode to a JSON object")
                        fn_copy["arguments"] = parsed
                    elif args is not None and not isinstance(args, dict):
                        raise ValueError("tool_call.function.arguments must be a JSON object or JSON object string")
                    tc_copy["function"] = fn_copy
                else:
                    if not isinstance(tc_copy.get("name"), str) or not tc_copy["name"]:
                        raise ValueError("tool_call.name must be a non-empty string")
                    args = tc_copy.get("arguments")
                    if isinstance(args, str):
                        try:
                            parsed = json.loads(args, parse_constant=_reject_json_constant)
                        except json.JSONDecodeError as exc:
                            raise ValueError(f"tool_call.arguments is not valid JSON: {exc}") from exc
                        if not isinstance(parsed, dict):
                            raise ValueError("tool_call.arguments must decode to a JSON object")
                        tc_copy["arguments"] = parsed
                    elif args is not None and not isinstance(args, dict):
                        raise ValueError("tool_call.arguments must be a JSON object or JSON object string")
                norm_tcs.append(tc_copy)
            m["tool_calls"] = norm_tcs
        out.append(m)
    return out


def apply_stop_strings(text: str, stop_seqs: list[str]) -> tuple[str, bool]:
    if not stop_seqs:
        return text, False
    earliest = -1
    for s in stop_seqs:
        if not s:
            continue
        idx = text.find(s)
        if idx != -1 and (earliest == -1 or idx < earliest):
            earliest = idx
    if earliest != -1:
        return text[:earliest], True
    return text, False


def _partial_tag_holdback(text: str, tag: str) -> int:
    """Return length of the longest non-empty proper prefix of `tag` matching the end of `text`."""
    max_k = min(len(text), len(tag) - 1)
    for k in range(max_k, 0, -1):
        if text.endswith(tag[:k]):
            return k
    return 0


def parse_stop_param(stop_val: Any) -> list[str]:
    if stop_val is None:
        return []
    if isinstance(stop_val, str):
        return [stop_val] if stop_val else []
    if isinstance(stop_val, list):
        if not all(isinstance(s, str) for s in stop_val):
            raise ValueError("stop list elements must be strings")
        return [s for s in stop_val if s]
    raise ValueError("stop must be a string or list of strings")


def parse_cache_prompt_param(body: dict[str, Any]) -> bool:
    if "cache_prompt" not in body:
        return True
    val = body["cache_prompt"]
    if not isinstance(val, bool):
        raise ValueError("cache_prompt must be a boolean")
    return val


def _confirmed_cached_tokens(item: WorkItem, prompt_n: int, res: dict[str, Any] | None = None) -> int:
    if res is not None and "cached_tokens" in res:
        raw: Any = res["cached_tokens"]
    else:
        with item._cache_lock:
            raw = item.cached_tokens if item.cache_event_seen else 0
    if not isinstance(raw, int) or isinstance(raw, bool) or raw < 0:
        return 0
    return min(raw, max(0, prompt_n))


def _confirmed_restore_s(item: WorkItem, res: dict[str, Any] | None = None) -> float:
    if res is not None and "restore_s" in res:
        raw: Any = res["restore_s"]
    else:
        with item._cache_lock:
            raw = item.restore_s if item.cache_event_seen else 0.0
    if not isinstance(raw, (int, float)) or isinstance(raw, bool):
        return 0.0
    val = float(raw)
    return val if (math.isfinite(val) and val >= 0.0) else 0.0


def is_socket_disconnected(sock: socket.socket | None) -> bool:
    """Non-blocking Linux check for whether the peer closed/reset this TCP socket."""
    if sock is None:
        return False
    try:
        fd = sock.fileno()
        if fd < 0:
            return True
        poller = select.poll()
        rdhup = getattr(select, "POLLRDHUP", 0)
        poller.register(fd, select.POLLIN | select.POLLERR | select.POLLHUP | rdhup)
        events = poller.poll(0)
        if not events:
            return False
        ev = events[0][1]
        if ev & (select.POLLERR | select.POLLHUP | rdhup):
            return True
        if ev & select.POLLIN:
            try:
                peeked = sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
                return len(peeked) == 0
            except BlockingIOError:
                return False
            except OSError:
                return True
        return False
    except OSError:
        return True


@dataclass(eq=False)
class WorkItem:
    req_id: str
    payload: dict[str, Any]
    stream: bool
    endpoint: str = ""
    conn: socket.socket | None = None
    enqueued_at: float = field(default_factory=time.monotonic)
    tok_queue: queue.Queue[int | None] = field(default_factory=queue.Queue)
    done_event: threading.Event = field(default_factory=threading.Event)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    cancel_reason: str = ""
    dequeued: bool = False
    cancelled_while_queued: bool = False
    cached_tokens: int = 0
    restore_s: float = 0.0
    cache_event_seen: bool = False
    _cache_lock: threading.Lock = field(default_factory=threading.Lock)
    result: dict[str, Any] | None = None
    error: str | None = None


class EngineWorkerManager:
    """Owns the single persistent cascade_engine --serve-worker child and FIFO request queue."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.max_queue_depth = int(getattr(args, "max_queue_depth", 64))
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._stdin_lock = threading.Lock()
        self._queue: collections.deque[WorkItem] = collections.deque()
        self._proc: subprocess.Popen[str] | None = None
        self._dispatch_thread: threading.Thread | None = None
        self._shutdown = False
        self.ready = False
        self.busy = False
        self.queued_count = 0
        self.requests_served = 0
        self.ready_info: dict[str, Any] = {}
        self.prefix_cache_tokens = 0
        self.prefix_cache_checkpoints = 0
        self.startup_error: str | None = None
        self._current: dict[str, Any] | None = None
        self._active_req_id: str | None = None

    def start(self) -> None:
        env = os.environ.copy()
        cuda_libs = "/opt/cuda/targets/x86_64-linux/lib:/opt/cuda/lib64"
        env["LD_LIBRARY_PATH"] = f"{cuda_libs}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

        cmd = [
            str(self.args.engine),
            "--serve-worker",
            str(self.args.model),
            "--ctx", str(self.args.ctx),
            "--chunk", str(self.args.chunk),
            "--max-bg-promos", str(self.args.max_bg_promos),
            "--cpu-share", str(self.args.cpu_share),
            "--cpu-threads", str(self.args.cpu_threads),
            "--prefix-cache-span", str(self.args.prefix_cache_span),
            "--prefix-cache-max-checkpoints", str(self.args.prefix_cache_max_checkpoints),
        ]
        if self.args.no_graphs:
            cmd.append("--no-graphs")
        if self.args.spec_ngram:
            cmd.append("--spec-ngram")
            if self.args.spec_ngram_n > 0:
                cmd.extend(["--spec-ngram-n", str(self.args.spec_ngram_n)])
        if self.args.kv_int8:
            cmd.append("--kv-int8")
        if self.args.prefix_cache:
            cmd.append("--prefix-cache")

        print(f"[cascade-server] Starting engine worker: {' '.join(cmd)}", file=sys.stderr, flush=True)
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,  # inherit stderr so worker logs show live in tmux
            text=True,
            bufsize=1,
            env=env,
        )

        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            rc = self._proc.wait()
            self.startup_error = f"Engine worker exited during startup (rc={rc})"
            raise RuntimeError(self.startup_error)
        info = json.loads(ready_line)
        if info.get("event") != "ready":
            self.startup_error = f"Unexpected startup event from worker: {info}"
            raise RuntimeError(self.startup_error)
        with self._lock:
            self.ready_info = info
            self.ready = True

        self._dispatch_thread = threading.Thread(target=self._dispatch_loop, name="engine-fifo", daemon=True)
        self._dispatch_thread.start()

    def status(self) -> dict[str, Any]:
        with self._lock:
            alive = self._proc is not None and self._proc.poll() is None
            cur = None
            if self.busy and self._current is not None:
                cur = {
                    "phase": self._current["phase"],
                    "prompt_tokens": self._current["prompt_tokens"],
                    "prefill_tokens_done": self._current["prefill_tokens_done"],
                    "completion_tokens_so_far": self._current["completion_tokens_so_far"],
                    "elapsed_s": round(time.monotonic() - self._current["started_monotonic"], 2),
                    "max_tokens": self._current["max_tokens"],
                }
            return {
                "ready": self.ready and alive,
                "busy": self.busy,
                "queue_depth": self.queued_count,
                "requests_served": self.requests_served,
                "worker_alive": alive,
                "info": dict(self.ready_info),
                "prefix_cache_tokens": self.prefix_cache_tokens,
                "prefix_cache_checkpoints": self.prefix_cache_checkpoints,
                "current": cur,
            }

    def submit(
        self,
        req_id: str,
        payload: dict[str, Any],
        stream: bool,
        conn: socket.socket | None = None,
        endpoint: str = "",
    ) -> WorkItem:
        item = WorkItem(req_id=req_id, payload=payload, stream=stream, endpoint=endpoint, conn=conn)
        with self._cv:
            if self._shutdown or self._proc is None or self._proc.poll() is not None:
                raise RuntimeError("Engine worker is not running")
            if self.max_queue_depth > 0 and len(self._queue) >= self.max_queue_depth:
                raise QueueFullError(f"Server queue full ({len(self._queue)}/{self.max_queue_depth})")
            self._queue.append(item)
            self.queued_count = len(self._queue)
            self._cv.notify()
        return item

    def _write_worker_cmd(self, obj: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
            return
        line = json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n"
        with self._stdin_lock:
            if self._proc is not None and self._proc.stdin is not None and self._proc.poll() is None:
                self._proc.stdin.write(line)
                self._proc.stdin.flush()

    def request_cancel(self, item: WorkItem, reason: str = "disconnected") -> None:
        """Mark request cancelled; remove immediately if queued or send cancel command if in-flight."""
        if not item.cancel_reason:
            item.cancel_reason = reason
        item.cancel_event.set()
        send_worker_cancel = False
        removed_from_queue = False
        dropped_prompt_tokens = 0
        with self._cv:
            if not item.dequeued and not item.cancelled_while_queued:
                item.cancelled_while_queued = True
                for idx, q_item in enumerate(self._queue):
                    if q_item is item:
                        del self._queue[idx]
                        removed_from_queue = True
                        break
                self.queued_count = len(self._queue)
                dropped_prompt_tokens = len(item.payload.get("input_ids", []))
                item.payload = {}
                item.conn = None
            elif self._active_req_id == item.req_id:
                send_worker_cancel = True
        if removed_from_queue:
            queued_s = time.monotonic() - item.enqueued_at
            print(
                f"[sluice-req] dropped_disconnected: id={item.req_id} endpoint={item.endpoint} "
                f"prompt_tokens={dropped_prompt_tokens} queued_s={queued_s:.2f}",
                file=sys.stderr,
                flush=True,
            )
            item.error = "Client disconnected while queued"
            item.tok_queue.put(None)
            item.done_event.set()
        if send_worker_cancel:
            try:
                self._write_worker_cmd({"cmd": "cancel", "id": item.req_id})
            except OSError:
                pass

    def _dispatch_loop(self) -> None:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        while True:
            dropped = False
            dropped_prompt_tokens = 0
            with self._cv:
                while not self._queue and not self._shutdown:
                    self._cv.wait()
                if self._shutdown and not self._queue:
                    return
                if self._shutdown:
                    item = self._queue.popleft()
                    self.queued_count = len(self._queue)
                    item.dequeued = True
                    item.payload = {}
                    item.conn = None
                    item.error = "Server shutting down"
                    item.tok_queue.put(None)
                    item.done_event.set()
                    continue
                item = self._queue.popleft()
                self.queued_count = len(self._queue)
                item.dequeued = True
                if item.cancel_event.is_set() or is_socket_disconnected(item.conn):
                    item.cancel_event.set()
                    dropped = True
                    dropped_prompt_tokens = len(item.payload.get("input_ids", []))
                    item.payload = {}
                    item.conn = None
                else:
                    self.busy = True
                    self._active_req_id = item.req_id
                    self._current = {
                        "phase": "prefill",
                        "prompt_tokens": len(item.payload.get("input_ids", [])),
                        "prefill_tokens_done": 0,
                        "completion_tokens_so_far": 0,
                        "started_monotonic": time.monotonic(),
                        "max_tokens": int(item.payload.get("max_tokens", 0)),
                    }
            if dropped:
                queued_s = time.monotonic() - item.enqueued_at
                print(
                    f"[sluice-req] dropped_disconnected: id={item.req_id} endpoint={item.endpoint} "
                    f"prompt_tokens={dropped_prompt_tokens} queued_s={queued_s:.2f}",
                    file=sys.stderr,
                    flush=True,
                )
                item.error = "Client disconnected while queued"
                item.tok_queue.put(None)
                item.done_event.set()
                continue
            try:
                self._write_worker_cmd(item.payload)

                while True:
                    resp_line = self._proc.stdout.readline()
                    if not resp_line:
                        item.error = "Engine worker terminated unexpectedly"
                        break
                    msg = json.loads(resp_line)
                    ev = msg.get("event")
                    if ev == "tok":
                        step = int(msg.get("step", -1))
                        with self._lock:
                            if self._current is not None:
                                self._current["phase"] = "decode"
                                self._current["prefill_tokens_done"] = self._current["prompt_tokens"]
                                self._current["completion_tokens_so_far"] = (
                                    step + 1 if step >= 0 else self._current["completion_tokens_so_far"] + 1
                                )
                        item.tok_queue.put(int(msg["tok"]))
                    elif ev == "progress":
                        with self._lock:
                            if self._current is not None:
                                if msg.get("phase") == "prefill":
                                    self._current["phase"] = "prefill"
                                    self._current["prefill_tokens_done"] = int(msg.get("prefill_tokens_done", 0))
                                else:
                                    done_n = int(msg.get("completion_tokens", 0))
                                    self._current["phase"] = "decode"
                                    self._current["prefill_tokens_done"] = self._current["prompt_tokens"]
                                    self._current["completion_tokens_so_far"] = done_n
                    elif ev == "cache":
                        ct_raw = msg.get("cached_tokens", 0)
                        rs_raw = msg.get("restore_s", 0.0)
                        with item._cache_lock:
                            if isinstance(ct_raw, int) and not isinstance(ct_raw, bool) and ct_raw >= 0:
                                item.cached_tokens = ct_raw
                            if (
                                isinstance(rs_raw, (int, float))
                                and not isinstance(rs_raw, bool)
                                and math.isfinite(float(rs_raw))
                                and float(rs_raw) >= 0.0
                            ):
                                item.restore_s = float(rs_raw)
                            item.cache_event_seen = True
                    elif ev == "done":
                        item.result = msg
                        if "cached_tokens" in msg or "restore_s" in msg:
                            with item._cache_lock:
                                if "cached_tokens" in msg:
                                    ct_raw = msg["cached_tokens"]
                                    if isinstance(ct_raw, int) and not isinstance(ct_raw, bool) and ct_raw >= 0:
                                        item.cached_tokens = ct_raw
                                        item.cache_event_seen = True
                                if "restore_s" in msg:
                                    rs_raw = msg["restore_s"]
                                    if (
                                        isinstance(rs_raw, (int, float))
                                        and not isinstance(rs_raw, bool)
                                        and math.isfinite(float(rs_raw))
                                        and float(rs_raw) >= 0.0
                                    ):
                                        item.restore_s = float(rs_raw)
                        with self._lock:
                            if "prefix_cache_tokens" in msg:
                                pct = msg["prefix_cache_tokens"]
                                if isinstance(pct, int) and not isinstance(pct, bool) and pct >= 0:
                                    self.prefix_cache_tokens = pct
                            if "prefix_cache_checkpoints" in msg:
                                pcc = msg["prefix_cache_checkpoints"]
                                if isinstance(pcc, int) and not isinstance(pcc, bool) and pcc >= 0:
                                    self.prefix_cache_checkpoints = pcc
                        if msg.get("cancelled") or msg.get("stop_reason") == "cancelled":
                            tag = (
                                "cancelled_stop_sequence"
                                if item.cancel_reason == "stop_sequence"
                                else "cancelled_disconnected"
                            )
                            print(
                                f"[sluice-req] {tag}: id={item.req_id} endpoint={item.endpoint} "
                                f"completion_tokens={msg.get('completion_tokens', 0)}",
                                file=sys.stderr,
                                flush=True,
                            )
                        break
                    elif ev == "error":
                        item.error = str(msg.get("message", "Unknown engine error"))
                        break
            except Exception as exc:
                item.error = f"Worker IPC failure: {exc}"
            finally:
                item.tok_queue.put(None)
                item.done_event.set()
                with self._lock:
                    self.busy = False
                    self._active_req_id = None
                    self._current = None
                    self.requests_served += 1

    def stop(self) -> None:
        with self._cv:
            self._shutdown = True
            self.ready = False
            self._cv.notify_all()
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._write_worker_cmd({"cmd": "shutdown"})
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=5.0)
            except Exception:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5.0)
                except Exception:
                    self._proc.kill()


class CascadeServerContext:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.model_id: str = args.model_id
        self.created_ts: int = int(time.time())
        max_body_mib = float(getattr(args, "max_body_mib", 32.0))
        if max_body_mib <= 0.0:
            raise ValueError("--max-body-mib must be > 0")
        self.max_body_bytes: int = max(1, int(max_body_mib * 1024 * 1024))
        rt = float(getattr(args, "read_timeout", 30.0))
        self.read_timeout: float | None = rt if rt > 0.0 else None
        self.cors_origin: str | None = getattr(args, "cors_origin", None) or None
        self.allow_custom_chat_template: bool = bool(getattr(args, "allow_custom_chat_template", False))
        t0 = time.monotonic()
        print(f"[cascade-server] Loading AutoTokenizer from {args.tokenizer_dir} ...", file=sys.stderr, flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_dir))
        print(f"[cascade-server] Tokenizer loaded in {time.monotonic() - t0:.2f}s", file=sys.stderr, flush=True)
        self.worker = EngineWorkerManager(args)
        self.worker.start()

    def encode_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        enable_thinking: bool,
        extra_tpl_kwargs: dict[str, Any] | None = None,
    ) -> list[int]:
        """Exact same chat template + tokenization path as tools/build_golden_prompts.py."""
        norm_msgs = normalize_messages_for_template(messages)
        tpl_kwargs: dict[str, Any] = {}
        if extra_tpl_kwargs:
            if "chat_template" in extra_tpl_kwargs and not self.allow_custom_chat_template:
                raise ValueError("Custom chat_template override is disabled")
            for k, v in extra_tpl_kwargs.items():
                if k in ALLOWED_CHAT_TEMPLATE_KWARGS:
                    tpl_kwargs[k] = bool(v)
                elif k == "chat_template" and self.allow_custom_chat_template:
                    tpl_kwargs[k] = v
        tpl_kwargs["tokenize"] = False
        tpl_kwargs["add_generation_prompt"] = True
        tpl_kwargs["enable_thinking"] = enable_thinking
        if tools:
            tpl_kwargs["tools"] = tools
        rendered = self.tokenizer.apply_chat_template(norm_msgs, **tpl_kwargs)
        # Exact match to apply_chat_template(tokenize=True): do NOT prepend extra BOS
        return list(self.tokenizer.encode(rendered, add_special_tokens=False))

    def encode_raw(self, prompt: Any, add_special_tokens: bool = True) -> list[int]:
        """Exact same raw tokenization path as tools/build_golden_prompts.py."""
        if isinstance(prompt, list):
            if not prompt:
                return []
            if len(prompt) == 1 and isinstance(prompt[0], str):
                prompt = prompt[0]
            elif all(isinstance(x, int) and not isinstance(x, bool) for x in prompt):
                vocab_size = int(
                    self.worker.ready_info.get("vocab_size")
                    or getattr(self.tokenizer, "vocab_size", 0)
                    or len(self.tokenizer)
                )
                ids: list[int] = []
                for x in prompt:
                    tok = int(x)
                    if tok < 0 or tok >= vocab_size:
                        raise ValueError(f"Token ID {tok} out of range [0, {vocab_size})")
                    ids.append(tok)
                return ids
            elif any(isinstance(x, bool) for x in prompt):
                raise ValueError("Token IDs must be integers, not booleans")
            else:
                raise ValueError("Batch prompts are not supported; pass a single string or token ID list")
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string or list of integer token IDs")
        return list(self.tokenizer.encode(prompt, add_special_tokens=add_special_tokens))

    def decode_tokens(self, token_ids: list[int]) -> str:
        # Strip EOS tokens (11=<|im_end|>, 2=</s>) while preserving <think>/<tool_call> (special=False).
        trimmed = [t for t in token_ids if t not in DEFAULT_EOS_IDS]
        return self.tokenizer.decode(trimmed, skip_special_tokens=True)


class CascadeHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, server_address: tuple[str, int], ctx: CascadeServerContext) -> None:
        self.ctx = ctx
        super().__init__(server_address, CascadeRequestHandler)


class CascadeRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        ctx: CascadeServerContext = self.server.ctx  # type: ignore[attr-defined]
        self.timeout = ctx.read_timeout
        super().setup()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        msg = format % args
        if '"GET /slots ' in msg or '"GET /v1/slots ' in msg:
            return
        print(
            f"[cascade-http] {self.address_string()} {msg}",
            file=sys.stderr,
            flush=True,
        )

    def _send_cors_headers(self, preflight: bool = False) -> None:
        cors_origin = self.server.ctx.cors_origin  # type: ignore[attr-defined]
        if cors_origin:
            self.send_header("Access-Control-Allow-Origin", cors_origin)
            if preflight:
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send_json(
        self,
        status_code: int,
        payload: Any,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self._send_cors_headers()
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _send_error_json(
        self,
        status_code: int,
        message: str,
        err_type: str = "invalid_request_error",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self._send_json(
            status_code,
            {"error": {"message": message, "type": err_type, "code": status_code}},
            extra_headers=extra_headers,
        )

    def _read_json_body(self) -> dict[str, Any]:
        ctx: CascadeServerContext = self.server.ctx  # type: ignore[attr-defined]
        max_bytes = ctx.max_body_bytes
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            chunks: list[bytes] = []
            total = 0
            while True:
                size_line_raw = self.rfile.readline(65536)
                if not size_line_raw:
                    raise ValueError("Truncated chunked request body")
                if len(size_line_raw) >= 65536 and not size_line_raw.endswith(b"\n"):
                    raise ValueError("Chunk size line too long")
                size_tok = size_line_raw.strip().split(b";", 1)[0].strip()
                if not size_tok or size_tok.startswith((b"-", b"+")):
                    raise ValueError("Invalid chunk size")
                chunk_len = int(size_tok, 16)
                if chunk_len < 0:
                    raise ValueError("Negative chunk size")
                if chunk_len == 0:
                    for _ in range(64):
                        trailer = self.rfile.readline(65536)
                        if not trailer or trailer in (b"\r\n", b"\n"):
                            break
                    break
                if total + chunk_len > max_bytes:
                    raise PayloadTooLargeError(f"Request body exceeds limit of {max_bytes} bytes")
                chunk = self.rfile.read(chunk_len)
                if len(chunk) != chunk_len:
                    raise ValueError("Truncated chunked request body")
                crlf = self.rfile.readline(65536)
                if crlf not in (b"\r\n", b"\n"):
                    raise ValueError("Malformed chunked encoding")
                chunks.append(chunk)
                total += chunk_len
            raw = b"".join(chunks)
        else:
            cl_hdr = self.headers.get("Content-Length")
            if cl_hdr is None:
                raw = b""
            else:
                cl = int(cl_hdr.strip())
                if cl < 0:
                    raise ValueError("Negative Content-Length")
                if cl > max_bytes:
                    raise PayloadTooLargeError(f"Request body exceeds limit of {max_bytes} bytes")
                raw = self.rfile.read(cl) if cl > 0 else b""
                if len(raw) != cl:
                    raise ValueError("Truncated request body")
        # Request body read finished; clear read timeout so queueing/prefill/generation are unaffected.
        try:
            self.connection.settimeout(None)
        except OSError:
            pass
        if not raw:
            raise ValueError("Empty request body")
        obj = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
        if not isinstance(obj, dict):
            raise ValueError("Request body must be a JSON object")
        return obj

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._send_cors_headers(preflight=True)
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        ctx: CascadeServerContext = self.server.ctx  # type: ignore[attr-defined]

        if path == "/health":
            st = ctx.worker.status()
            code = 200 if st["ready"] else 503
            health_payload: dict[str, Any] = {
                "status": "ok" if st["ready"] else "unavailable",
                "model": ctx.model_id,
                "ctx": st["info"].get("ctx", ctx.args.ctx),
                "cache_slots": st["info"].get("cache_slots"),
                "max_bg_promos": st["info"].get("max_bg_promos", ctx.args.max_bg_promos),
                "spec_ngram": st["info"].get("spec_ngram", ctx.args.spec_ngram),
                "kv_int8": st["info"].get("kv_int8", ctx.args.kv_int8),
                "prefix_cache": st["info"].get("prefix_cache", ctx.args.prefix_cache),
                "prefix_cache_span": st["info"].get("prefix_cache_span", ctx.args.prefix_cache_span),
                "prefix_cache_tokens": st["prefix_cache_tokens"],
                "prefix_cache_checkpoints": st["prefix_cache_checkpoints"],
                "keep_expert_cache": bool(ctx.args.keep_expert_cache),
                "busy": st["busy"],
                "queue_depth": st["queue_depth"],
                "requests_served": st["requests_served"],
            }
            if st["current"] is not None:
                health_payload["current"] = st["current"]
            self._send_json(code, health_payload)
            return

        if path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": ctx.model_id,
                            "object": "model",
                            "created": ctx.created_ts,
                            "owned_by": "cascade-sm86",
                            "max_model_len": ctx.args.ctx,
                        }
                    ],
                },
            )
            return

        if path == f"/v1/models/{ctx.model_id}":
            self._send_json(
                200,
                {
                    "id": ctx.model_id,
                    "object": "model",
                    "created": ctx.created_ts,
                    "owned_by": "cascade-sm86",
                    "max_model_len": ctx.args.ctx,
                },
            )
            return

        if path in ("/slots", "/v1/slots"):
            st = ctx.worker.status()
            code = 200 if st["ready"] else 503
            self._send_json(
                code,
                [
                    {
                        "id": 0,
                        "id_task": 0,
                        "n_ctx": st["info"].get("ctx", ctx.args.ctx),
                        "is_processing": st["busy"],
                    }
                ],
            )
            return

        self._send_error_json(404, f"Unknown endpoint: {path}", "not_found_error")

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/")
        if path == "/v1/chat/completions":
            self._handle_chat_completions()
        elif path == "/v1/completions":
            self._handle_completions()
        else:
            self._send_error_json(404, f"Unknown endpoint: {path}", "not_found_error")

    def _extract_gen_params(self, body: dict[str, Any], prompt_len: int) -> tuple[dict[str, Any], str]:
        ctx: CascadeServerContext = self.server.ctx  # type: ignore[attr-defined]
        max_ctx = ctx.args.ctx
        if prompt_len <= 0:
            raise ValueError("Encoded prompt is empty")
        if prompt_len >= max_ctx:
            raise ValueError(f"Prompt length ({prompt_len}) >= context limit ({max_ctx})")

        raw_mct = body.get("max_completion_tokens")
        raw_mt = body.get("max_tokens")
        req_max: int | None = None
        if raw_mct is not None:
            val_mct = _parse_int_param(raw_mct, "max_completion_tokens", 0, INT32_MAX)
            if val_mct > 0:
                req_max = val_mct
        if req_max is None and raw_mt is not None:
            val_mt = _parse_int_param(raw_mt, "max_tokens", 0, INT32_MAX)
            if val_mt > 0:
                req_max = val_mt
        if req_max is None:
            max_tokens = min(ctx.args.default_max_tokens, max_ctx - prompt_len)
            cap_source = "default"
        else:
            max_tokens = min(req_max, max_ctx - prompt_len)
            cap_source = "explicit"

        # Greedy when temperature is 0 or absent (owner directive)
        temp_val = body.get("temperature")
        temperature = 0.0 if temp_val is None else _parse_finite_f32(temp_val, "temperature", TEMP_MIN, TEMP_MAX)

        top_p_val = body.get("top_p")
        top_p = 1.0 if top_p_val is None else _parse_finite_f32(top_p_val, "top_p", 0.0, 1.0, lo_exclusive=True)

        has_seed = body.get("seed") is not None
        seed = _parse_int_param(body["seed"], "seed", INT64_MIN, INT64_MAX) if has_seed else 0

        fp_val = body.get("frequency_penalty")
        frequency_penalty = (
            0.0 if fp_val is None else _parse_finite_f32(fp_val, "frequency_penalty", PENALTY_MIN, PENALTY_MAX)
        )

        pp_val = body.get("presence_penalty")
        presence_penalty = (
            0.0 if pp_val is None else _parse_finite_f32(pp_val, "presence_penalty", PENALTY_MIN, PENALTY_MAX)
        )

        params_out: dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "has_seed": has_seed,
            "seed": seed,
            "eos_ids": DEFAULT_EOS_IDS,
            "clear_expert_cache": not ctx.args.keep_expert_cache,
        }
        if body.get("repeat_window") is not None:
            params_out["repeat_window"] = _parse_int_param(body["repeat_window"], "repeat_window", 0, REPEAT_WINDOW_MAX)
        if body.get("repeat_count") is not None:
            params_out["repeat_count"] = _parse_int_param(body["repeat_count"], "repeat_count", 0, REPEAT_COUNT_MAX)
        if body.get("repeat_max_period") is not None:
            params_out["repeat_max_period"] = _parse_int_param(
                body["repeat_max_period"], "repeat_max_period", 0, REPEAT_MAX_PERIOD_MAX
            )

        return params_out, cap_source

    def _handle_chat_completions(self) -> None:
        ctx: CascadeServerContext = self.server.ctx  # type: ignore[attr-defined]
        try:
            body = self._read_json_body()
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError("messages must be a non-empty list")

            ct_kwargs = body.get("chat_template_kwargs")
            if ct_kwargs is not None and not isinstance(ct_kwargs, dict):
                raise ValueError("chat_template_kwargs must be an object")
            if isinstance(ct_kwargs, dict) and "enable_thinking" in ct_kwargs:
                enable_thinking = bool(ct_kwargs["enable_thinking"])
            elif "enable_thinking" in body:
                enable_thinking = bool(body["enable_thinking"])
            else:
                enable_thinking = True  # chat_template.jinja default

            tools = body.get("tools")
            tool_choice = body.get("tool_choice")
            if tool_choice == "none":
                tools = None
            if tools is not None:
                if not isinstance(tools, list):
                    raise ValueError("tools must be a list")
                for t in tools:
                    if not isinstance(t, dict):
                        raise ValueError("Each tool entry must be a JSON object")
                    fn = t.get("function", t)
                    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
                        raise ValueError("Each tool must define a non-empty string function name")

            input_ids = ctx.encode_chat(messages, tools, enable_thinking, ct_kwargs)
            gparams, cap_source = self._extract_gen_params(body, len(input_ids))
            cache_prompt = parse_cache_prompt_param(body)
            stop_seqs = parse_stop_param(body.get("stop"))
            stream = bool(body.get("stream", False))
            return_token_ids = bool(body.get("return_token_ids", False))
            stream_options = body.get("stream_options") if isinstance(body.get("stream_options"), dict) else {}
            include_usage = bool(stream_options.get("include_usage", False))
        except PayloadTooLargeError as exc:
            self._send_error_json(413, str(exc))
            return
        except (TimeoutError, socket.timeout):
            self._send_error_json(408, "Request body read timed out")
            return
        except (ValueError, TypeError, OverflowError, KeyError, json.JSONDecodeError, TemplateError) as exc:
            self._send_error_json(400, str(exc))
            return
        except Exception as exc:
            self._send_error_json(500, f"Template/tokenization error: {exc}", "server_error")
            return

        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        print(
            f"[sluice-req] id={req_id} endpoint=/v1/chat/completions prompt_tokens={len(input_ids)} "
            f"max_tokens={gparams['max_tokens']} ({cap_source}) temp={gparams['temperature']:.2f} "
            f"fp={gparams['frequency_penalty']:.2f} pp={gparams['presence_penalty']:.2f} stream={stream}",
            file=sys.stderr,
            flush=True,
        )
        worker_stream = bool(stream or stop_seqs)
        worker_req = {
            "cmd": "generate",
            "id": req_id,
            "input_ids": input_ids,
            "stream": worker_stream,
            "cache_prompt": cache_prompt,
            **gparams,
        }

        try:
            item = ctx.worker.submit(
                req_id, worker_req, stream=worker_stream, conn=self.connection, endpoint="/v1/chat/completions"
            )
        except QueueFullError as exc:
            self._send_error_json(429, str(exc), "rate_limit_error", extra_headers={"Retry-After": "1"})
            return
        except Exception as exc:
            self._send_error_json(503, str(exc), "server_error")
            return

        if stream:
            self._stream_chat_response(
                item, req_id, created, len(input_ids), tools, enable_thinking, stop_seqs, include_usage
            )
            return

        disconnected, stop_hit_early = self._wait_non_streaming_item(item, stop_seqs)
        if disconnected:
            return
        if item.error or item.result is None:
            self._send_error_json(500, item.error or "Generation failed", "server_error")
            return

        res = item.result
        gen_ids: list[int] = [int(t) for t in res["generated_ids"]]
        raw_text = ctx.decode_tokens(gen_ids)
        raw_text, stop_hit = apply_stop_strings(raw_text, stop_seqs)
        stop_hit = stop_hit or stop_hit_early

        reasoning_content: str | None = None
        if enable_thinking:
            if "</think>" in raw_text:
                r_part, after_think = raw_text.split("</think>", 1)
                reasoning_content = r_part.strip()
                after_think = after_think.lstrip("\n")
            else:
                reasoning_content = raw_text
                after_think = ""
        else:
            if raw_text.startswith("<think>") and "</think>" in raw_text:
                r_part, after_think = raw_text[len("<think>"):].split("</think>", 1)
                reasoning_content = r_part.strip()
                after_think = after_think.lstrip("\n")
            else:
                after_think = raw_text

        content, tool_calls = parse_tool_calls(after_think, tools)
        w_stop = res.get("stop_reason", "length")
        if res.get("repeat_breaker"):
            print(
                f"[sluice-req] repeat_breaker fired: id={req_id} period={res.get('repeat_period')} "
                f"window={res.get('repeat_window')} repeats={res.get('repeat_count')} "
                f"completion_tokens={res.get('completion_tokens')}",
                file=sys.stderr,
                flush=True,
            )
        if tool_calls:
            finish_reason = "tool_calls"
        elif stop_hit or w_stop in ("eos", "stop", "repeat_breaker"):
            finish_reason = "stop"
        else:
            finish_reason = "length"

        message: dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning_content is not None:
            message["reasoning_content"] = reasoning_content
        if tool_calls:
            message["tool_calls"] = tool_calls

        choice: dict[str, Any] = {
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
        }
        if return_token_ids:
            choice["token_ids"] = gen_ids
            if res.get("repeat_breaker"):
                choice["repeat_breaker"] = {
                    "fired": True,
                    "period": res.get("repeat_period"),
                    "window": res.get("repeat_window"),
                    "repeats": res.get("repeat_count"),
                }

        prompt_n = int(res["prompt_tokens"])
        comp_n = int(res["completion_tokens"])
        cached_n = _confirmed_cached_tokens(item, prompt_n, res)
        restore_s = _confirmed_restore_s(item, res)
        resp: dict[str, Any] = {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": ctx.model_id,
            "choices": [choice],
            "usage": {
                "prompt_tokens": prompt_n,
                "completion_tokens": comp_n,
                "total_tokens": prompt_n + comp_n,
                "prompt_tokens_details": {
                    "cached_tokens": cached_n,
                },
            },
            "timings": {
                "prefill_s": res["prefill_s"],
                "seed_s": res["seed_s"],
                "decode_s": res["decode_s"],
                "prefill_tok_per_s": res["prefill_tps"],
                "decode_tok_per_s": res["decode_tps"],
                "cached_tokens": cached_n,
                "restore_s": restore_s,
            },
        }
        if return_token_ids:
            resp["prompt_token_ids"] = input_ids
        self._send_json(200, resp)

    def _wait_non_streaming_item(self, item: WorkItem, stop_seqs: list[str]) -> tuple[bool, bool]:
        """Wait for a non-streaming WorkItem, cancelling promptly on disconnect or stop match."""
        ctx: CascadeServerContext = self.server.ctx  # type: ignore[attr-defined]
        if not stop_seqs:
            while not item.done_event.wait(timeout=0.15):
                if is_socket_disconnected(self.connection):
                    ctx.worker.request_cancel(item, reason="disconnected")
                    return True, False
            return item.cancel_event.is_set(), False

        max_stop_len = max((len(s) for s in stop_seqs), default=0)
        tail_n = max(64, max_stop_len + 32)
        so_far: list[int] = []
        toks_seen = 0
        stop_hit_early = False
        while True:
            try:
                tok = item.tok_queue.get(timeout=0.15)
            except queue.Empty:
                if is_socket_disconnected(self.connection):
                    ctx.worker.request_cancel(item, reason="disconnected")
                    return True, False
                continue
            if tok is None:
                break
            so_far.append(tok)
            toks_seen += 1
            if (toks_seen & 15) == 0 and is_socket_disconnected(self.connection):
                ctx.worker.request_cancel(item, reason="disconnected")
                return True, False
            window = so_far if len(so_far) <= tail_n else so_far[-tail_n:]
            tail_text = ctx.tokenizer.decode(window, skip_special_tokens=True)
            if tail_text.endswith("\ufffd"):
                continue
            if apply_stop_strings(tail_text, stop_seqs)[1]:
                full_text = tail_text if len(so_far) <= tail_n else ctx.tokenizer.decode(so_far, skip_special_tokens=True)
                if apply_stop_strings(full_text, stop_seqs)[1]:
                    stop_hit_early = True
                    ctx.worker.request_cancel(item, reason="stop_sequence")
                    break
        item.done_event.wait()
        if item.cancel_event.is_set() and not stop_hit_early:
            return True, False
        return False, stop_hit_early

    def _write_sse(self, obj: dict[str, Any] | str) -> bool:
        try:
            payload = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
            self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False

    def _stream_chat_response(
        self,
        item: WorkItem,
        req_id: str,
        created: int,
        prompt_tokens: int,
        tools: list[dict[str, Any]] | None,
        enable_thinking: bool,
        stop_seqs: list[str],
        include_usage: bool,
    ) -> None:
        ctx: CascadeServerContext = self.server.ctx  # type: ignore[attr-defined]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self._send_cors_headers()
        self.send_header("Connection", "close")
        self.end_headers()

        def make_chunk(delta: dict[str, Any], finish_reason: str | None = None, usage: dict[str, Any] | None = None) -> dict[str, Any]:
            c: dict[str, Any] = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": ctx.model_id,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            }
            if usage is not None:
                c["usage"] = usage
            return c

        if not self._write_sse(make_chunk({"role": "assistant", "content": ""})):
            ctx.worker.request_cancel(item)
            return

        so_far: list[int] = []
        reasoning_emitted = 0
        content_emitted = 0
        final_text = ""
        stop_triggered = False
        max_stop_len = max((len(s) for s in stop_seqs), default=0)
        toks_seen = 0

        def extract_after_think(text: str) -> str:
            if enable_thinking:
                think_end = text.find("</think>")
                if think_end == -1:
                    return ""
                return text[think_end + len("</think>"):].lstrip("\n")
            return text

        def emit_chat_progress(effective_text: str, final: bool) -> bool:
            nonlocal reasoning_emitted, content_emitted
            holdback = 0 if final else max_stop_len
            global_safe_end = len(effective_text) if holdback == 0 else max(0, len(effective_text) - holdback)

            if enable_thinking:
                think_end = effective_text.find("</think>")
                if think_end == -1:
                    tag_hold = 0 if final else _partial_tag_holdback(effective_text, "</think>")
                    safe_r_end = min(global_safe_end, len(effective_text) - tag_hold)
                    if safe_r_end > reasoning_emitted:
                        chunk_r = effective_text[reasoning_emitted:safe_r_end]
                        reasoning_emitted = safe_r_end
                        if not self._write_sse(make_chunk({"reasoning_content": chunk_r})):
                            return False
                    return True

                safe_r_end = min(think_end, global_safe_end)
                if safe_r_end > reasoning_emitted:
                    chunk_r = effective_text[reasoning_emitted:safe_r_end]
                    reasoning_emitted = safe_r_end
                    if not self._write_sse(make_chunk({"reasoning_content": chunk_r})):
                        return False

                think_after = think_end + len("</think>")
                raw_after = effective_text[think_after:]
                stripped = raw_after.lstrip("\n")
                content_start = think_after + (len(raw_after) - len(stripped))
                after_think = stripped
            else:
                content_start = 0
                after_think = effective_text

            if not after_think:
                return True

            tc_rel = after_think.find("<tool_call>")
            if tc_rel == -1:
                tag_hold = 0 if final else _partial_tag_holdback(after_think, "<tool_call>")
                safe_c_end = min(max(0, global_safe_end - content_start), len(after_think) - tag_hold)
                if safe_c_end > content_emitted:
                    chunk_c = after_think[content_emitted:safe_c_end]
                    content_emitted = safe_c_end
                    if not self._write_sse(make_chunk({"content": chunk_c})):
                        return False
                return True

            safe_pre_end = min(tc_rel, max(0, global_safe_end - content_start))
            if safe_pre_end > content_emitted:
                chunk_c = after_think[content_emitted:safe_pre_end]
                content_emitted = safe_pre_end
                if not self._write_sse(make_chunk({"content": chunk_c})):
                    return False
            return True

        while True:
            try:
                tok = item.tok_queue.get(timeout=0.15)
            except queue.Empty:
                if is_socket_disconnected(self.connection):
                    ctx.worker.request_cancel(item, reason="disconnected")
                    return
                continue
            if tok is None:
                break
            so_far.append(tok)
            toks_seen += 1
            if (toks_seen & 15) == 0 and is_socket_disconnected(self.connection):
                ctx.worker.request_cancel(item, reason="disconnected")
                return
            decoded = ctx.tokenizer.decode(so_far, skip_special_tokens=True)
            if decoded.endswith("\ufffd"):
                continue

            if stop_seqs:
                cut_text, hit = apply_stop_strings(decoded, stop_seqs)
                if hit:
                    stop_triggered = True
                    final_text = cut_text
                    if not emit_chat_progress(cut_text, final=True):
                        ctx.worker.request_cancel(item, reason="disconnected")
                        return
                    ctx.worker.request_cancel(item, reason="stop_sequence")
                    break

            if not emit_chat_progress(decoded, final=False):
                ctx.worker.request_cancel(item, reason="disconnected")
                return

        if stop_triggered:
            item.done_event.wait(timeout=2.0)
        else:
            item.done_event.wait()
        if item.cancel_event.is_set() and not stop_triggered:
            return
        if (item.error or item.result is None) and not stop_triggered:
            err_msg = item.error or "Generation failed"
            print(
                f"[sluice-req] stream_error: id={req_id} endpoint=/v1/chat/completions error={err_msg}",
                file=sys.stderr,
                flush=True,
            )
            self._write_sse({"error": {"message": err_msg, "type": "server_error"}})
            return
        # Flush any trailing buffered characters (from stop-string lookahead, partial tags, or incomplete UTF-8)
        if not stop_triggered and so_far:
            decoded = ctx.tokenizer.decode(so_far, skip_special_tokens=True)
            decoded, hit = apply_stop_strings(decoded, stop_seqs)
            if hit:
                stop_triggered = True
            final_text = decoded
            emit_chat_progress(decoded, final=True)

        # Reconstruct final tool-call state exclusively from stop-truncated final_text
        # so no tool state can ever leak from text removed by a stop match.
        tool_calls: list[dict[str, Any]] = []
        final_after_think = extract_after_think(final_text)
        if final_after_think:
            tc_rel = final_after_think.find("<tool_call>")
            if tc_rel != -1:
                tool_buf = final_after_think[tc_rel:]
                leftover, tool_calls = parse_tool_calls(tool_buf, tools)
                if leftover:
                    self._write_sse(make_chunk({"content": leftover}))
                if tool_calls:
                    delta_tcs = [
                        {
                            "index": idx,
                            "id": tc["id"],
                            "type": tc["type"],
                            "function": tc["function"],
                        }
                        for idx, tc in enumerate(tool_calls)
                    ]
                    self._write_sse(make_chunk({"tool_calls": delta_tcs}))

        res = item.result or {}
        w_stop = res.get("stop_reason", "length")
        if res.get("repeat_breaker"):
            print(
                f"[sluice-req] repeat_breaker fired: id={req_id} period={res.get('repeat_period')} "
                f"window={res.get('repeat_window')} repeats={res.get('repeat_count')} "
                f"completion_tokens={res.get('completion_tokens')}",
                file=sys.stderr,
                flush=True,
            )
        if tool_calls:
            finish_reason = "tool_calls"
        elif stop_triggered or w_stop in ("eos", "stop", "repeat_breaker"):
            finish_reason = "stop"
        else:
            finish_reason = "length"

        self._write_sse(make_chunk({}, finish_reason=finish_reason))
        if include_usage and (res or stop_triggered):
            comp_n = len(so_far) if stop_triggered else int(res.get("completion_tokens", len(so_far)))
            prompt_n = int(res.get("prompt_tokens", prompt_tokens)) if res else prompt_tokens
            cached_n = _confirmed_cached_tokens(item, prompt_n, res if res else None)
            u = {
                "prompt_tokens": prompt_n,
                "completion_tokens": comp_n,
                "total_tokens": prompt_n + comp_n,
                "prompt_tokens_details": {
                    "cached_tokens": cached_n,
                },
            }
            self._write_sse(
                {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": ctx.model_id,
                    "choices": [],
                    "usage": u,
                }
            )
        self._write_sse("[DONE]")

    def _handle_completions(self) -> None:
        ctx: CascadeServerContext = self.server.ctx  # type: ignore[attr-defined]
        try:
            body = self._read_json_body()
            if "prompt" not in body:
                raise ValueError("prompt is required")
            add_special = bool(body.get("add_special_tokens", True))
            input_ids = ctx.encode_raw(body["prompt"], add_special_tokens=add_special)
            gparams, cap_source = self._extract_gen_params(body, len(input_ids))
            cache_prompt = parse_cache_prompt_param(body)
            stop_seqs = parse_stop_param(body.get("stop"))
            stream = bool(body.get("stream", False))
            echo = bool(body.get("echo", False))
            return_token_ids = bool(body.get("return_token_ids", False))
            stream_options = body.get("stream_options") if isinstance(body.get("stream_options"), dict) else {}
            include_usage = bool(stream_options.get("include_usage", False))
        except PayloadTooLargeError as exc:
            self._send_error_json(413, str(exc))
            return
        except (TimeoutError, socket.timeout):
            self._send_error_json(408, "Request body read timed out")
            return
        except (ValueError, TypeError, OverflowError, KeyError, json.JSONDecodeError, TemplateError) as exc:
            self._send_error_json(400, str(exc))
            return
        except Exception as exc:
            self._send_error_json(500, f"Tokenization error: {exc}", "server_error")
            return

        req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        print(
            f"[sluice-req] id={req_id} endpoint=/v1/completions prompt_tokens={len(input_ids)} "
            f"max_tokens={gparams['max_tokens']} ({cap_source}) temp={gparams['temperature']:.2f} "
            f"fp={gparams['frequency_penalty']:.2f} pp={gparams['presence_penalty']:.2f} stream={stream}",
            file=sys.stderr,
            flush=True,
        )
        worker_stream = bool(stream or stop_seqs)
        worker_req = {
            "cmd": "generate",
            "id": req_id,
            "input_ids": input_ids,
            "stream": worker_stream,
            "cache_prompt": cache_prompt,
            **gparams,
        }

        try:
            item = ctx.worker.submit(
                req_id, worker_req, stream=worker_stream, conn=self.connection, endpoint="/v1/completions"
            )
        except QueueFullError as exc:
            self._send_error_json(429, str(exc), "rate_limit_error", extra_headers={"Retry-After": "1"})
            return
        except Exception as exc:
            self._send_error_json(503, str(exc), "server_error")
            return

        if stream:
            self._stream_completion_response(item, req_id, created, len(input_ids), stop_seqs, include_usage)
            return

        disconnected, stop_hit_early = self._wait_non_streaming_item(item, stop_seqs)
        if disconnected:
            return
        if item.error or item.result is None:
            self._send_error_json(500, item.error or "Generation failed", "server_error")
            return

        res = item.result
        gen_ids: list[int] = [int(t) for t in res["generated_ids"]]
        text = ctx.decode_tokens(gen_ids)
        text, stop_hit = apply_stop_strings(text, stop_seqs)
        stop_hit = stop_hit or stop_hit_early
        if echo and isinstance(body["prompt"], str):
            text = body["prompt"] + text

        w_stop = res.get("stop_reason", "length")
        if res.get("repeat_breaker"):
            print(
                f"[sluice-req] repeat_breaker fired: id={req_id} period={res.get('repeat_period')} "
                f"window={res.get('repeat_window')} repeats={res.get('repeat_count')} "
                f"completion_tokens={res.get('completion_tokens')}",
                file=sys.stderr,
                flush=True,
            )
        finish_reason = "stop" if (stop_hit or w_stop in ("eos", "stop", "repeat_breaker")) else "length"

        choice: dict[str, Any] = {
            "index": 0,
            "text": text,
            "finish_reason": finish_reason,
        }
        if return_token_ids:
            choice["token_ids"] = gen_ids
            if res.get("repeat_breaker"):
                choice["repeat_breaker"] = {
                    "fired": True,
                    "period": res.get("repeat_period"),
                    "window": res.get("repeat_window"),
                    "repeats": res.get("repeat_count"),
                }

        prompt_n = int(res["prompt_tokens"])
        comp_n = int(res["completion_tokens"])
        cached_n = _confirmed_cached_tokens(item, prompt_n, res)
        restore_s = _confirmed_restore_s(item, res)
        resp: dict[str, Any] = {
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": ctx.model_id,
            "choices": [choice],
            "usage": {
                "prompt_tokens": prompt_n,
                "completion_tokens": comp_n,
                "total_tokens": prompt_n + comp_n,
                "prompt_tokens_details": {
                    "cached_tokens": cached_n,
                },
            },
            "timings": {
                "prefill_s": res["prefill_s"],
                "seed_s": res["seed_s"],
                "decode_s": res["decode_s"],
                "prefill_tok_per_s": res["prefill_tps"],
                "decode_tok_per_s": res["decode_tps"],
                "cached_tokens": cached_n,
                "restore_s": restore_s,
            },
        }
        if return_token_ids:
            resp["prompt_token_ids"] = input_ids
        self._send_json(200, resp)

    def _stream_completion_response(
        self,
        item: WorkItem,
        req_id: str,
        created: int,
        prompt_tokens: int,
        stop_seqs: list[str],
        include_usage: bool = False,
    ) -> None:
        ctx: CascadeServerContext = self.server.ctx  # type: ignore[attr-defined]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self._send_cors_headers()
        self.send_header("Connection", "close")
        self.end_headers()

        def make_chunk(text: str, finish_reason: str | None = None) -> dict[str, Any]:
            return {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": ctx.model_id,
                "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
            }

        so_far: list[int] = []
        emitted_len = 0
        stop_triggered = False
        max_stop_len = max((len(s) for s in stop_seqs), default=0)
        toks_seen = 0

        while True:
            try:
                tok = item.tok_queue.get(timeout=0.15)
            except queue.Empty:
                if is_socket_disconnected(self.connection):
                    ctx.worker.request_cancel(item, reason="disconnected")
                    return
                continue
            if tok is None:
                break
            so_far.append(tok)
            toks_seen += 1
            if (toks_seen & 15) == 0 and is_socket_disconnected(self.connection):
                ctx.worker.request_cancel(item, reason="disconnected")
                return
            decoded = ctx.tokenizer.decode(so_far, skip_special_tokens=True)
            if decoded.endswith("\ufffd"):
                continue
            if stop_seqs:
                cut, hit = apply_stop_strings(decoded, stop_seqs)
                if hit:
                    stop_triggered = True
                    decoded = cut
                    safe_end = len(decoded)
                else:
                    safe_end = max(emitted_len, len(decoded) - max_stop_len)
            else:
                safe_end = len(decoded)
            delta = decoded[emitted_len:safe_end]
            if delta:
                emitted_len = safe_end
                if not self._write_sse(make_chunk(delta)):
                    ctx.worker.request_cancel(item, reason="disconnected")
                    return
            if stop_triggered:
                ctx.worker.request_cancel(item, reason="stop_sequence")
                break

        if stop_triggered:
            item.done_event.wait(timeout=2.0)
        else:
            item.done_event.wait()
        if item.cancel_event.is_set() and not stop_triggered:
            return
        if (item.error or item.result is None) and not stop_triggered:
            err_msg = item.error or "Generation failed"
            print(
                f"[sluice-req] stream_error: id={req_id} endpoint=/v1/completions error={err_msg}",
                file=sys.stderr,
                flush=True,
            )
            self._write_sse({"error": {"message": err_msg, "type": "server_error"}})
            return
        if not stop_triggered and so_far:
            decoded = ctx.tokenizer.decode(so_far, skip_special_tokens=True)
            decoded, hit = apply_stop_strings(decoded, stop_seqs)
            if hit:
                stop_triggered = True
            tail = decoded[emitted_len:]
            if tail:
                self._write_sse(make_chunk(tail))

        res = item.result or {}
        w_stop = res.get("stop_reason", "length")
        if res.get("repeat_breaker"):
            print(
                f"[sluice-req] repeat_breaker fired: id={req_id} period={res.get('repeat_period')} "
                f"window={res.get('repeat_window')} repeats={res.get('repeat_count')} "
                f"completion_tokens={res.get('completion_tokens')}",
                file=sys.stderr,
                flush=True,
            )
        finish_reason = "stop" if (stop_triggered or w_stop in ("eos", "stop", "repeat_breaker")) else "length"
        self._write_sse(make_chunk("", finish_reason=finish_reason))
        if include_usage and (res or stop_triggered):
            comp_n = len(so_far) if stop_triggered else int(res.get("completion_tokens", len(so_far)))
            prompt_n = int(res.get("prompt_tokens", prompt_tokens)) if res else prompt_tokens
            cached_n = _confirmed_cached_tokens(item, prompt_n, res if res else None)
            u = {
                "prompt_tokens": prompt_n,
                "completion_tokens": comp_n,
                "total_tokens": prompt_n + comp_n,
                "prompt_tokens_details": {
                    "cached_tokens": cached_n,
                },
            }
            self._write_sse(
                {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": ctx.model_id,
                    "choices": [],
                    "usage": u,
                }
            )
        self._write_sse("[DONE]")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cascade-Mabel minimal OpenAI-compatible server")
    p.add_argument("--engine", default=str(DEFAULT_ENGINE), help="Path to cascade_engine binary")
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to .c3k model container")
    p.add_argument("--tokenizer-dir", default=str(DEFAULT_TOKENIZER), help="HF tokenizer directory")
    p.add_argument("--model-id", default="cascade-3", help="Model ID advertised by /v1/models")
    p.add_argument("--host", default="127.0.0.1", help="Bind host")
    p.add_argument("--port", type=int, default=8091, help="Bind port")
    p.add_argument("--ctx", type=int, default=262144, help="Fixed context length (default 262144 = 256k)")
    p.add_argument("--chunk", type=int, default=512, help="Prefill max chunk tokens (default 512 at 256k)")
    p.add_argument("--max-bg-promos", type=int, default=1, help="Background expert promotions per token (default 1)")
    p.add_argument("--cpu-share", type=float, default=1.0, help="CPU miss worker share (default 1.0)")
    p.add_argument("--cpu-threads", type=int, default=8, help="CPU miss worker threads (default 8)")
    p.add_argument("--default-max-tokens", type=int, default=8192, help="Default max_tokens if omitted or 0 (default 8192)")
    p.add_argument("--max-body-mib", type=float, default=32.0, help="Maximum HTTP request body size in MiB (default 32.0)")
    p.add_argument("--max-queue-depth", type=int, default=64, help="Maximum queued requests waiting for the slot (default 64; 0 = unbounded)")
    p.add_argument("--read-timeout", type=float, default=30.0, help="Socket timeout in seconds for HTTP header/body reads (default 30.0)")
    p.add_argument("--cors-origin", default=None, help="Optional Access-Control-Allow-Origin header value (disabled by default)")
    p.add_argument("--allow-custom-chat-template", action="store_true", help="Allow caller-supplied chat_template_kwargs.chat_template overrides (default: disabled)")
    p.add_argument("--no-graphs", action="store_true", help="Disable CUDA decode graphs")
    p.add_argument("--spec-ngram", action="store_true", help="Enable lossless in-engine n-gram speculative decoding")
    p.add_argument("--spec-ngram-n", type=int, default=0, help="Override minimum n-gram match length (0 = auto)")
    p.add_argument("--kv-int8", action="store_true", help="Enable opt-in INT8 + per-token-head FP16 scale KV cache (default: f16 KV)")
    p.add_argument("--prefix-cache", action="store_true", help="Enable opt-in single-slot cross-request prefix cache (default: off)")
    p.add_argument("--prefix-cache-span", type=int, default=8192, help="Checkpoint-aligned outer span size in [chunk, 32768], multiple of --chunk (default: 8192)")
    p.add_argument("--prefix-cache-max-checkpoints", type=int, default=32, help="Maximum host span checkpoint slots (default: 32)")
    p.add_argument("--keep-expert-cache", action="store_true", help="Keep the VRAM expert cache warm across requests (default: flush per request)")
    args = p.parse_args()
    if args.chunk <= 0:
        p.error("--chunk must be >= 1")
    if (
        args.prefix_cache_span < args.chunk
        or (args.prefix_cache_span % args.chunk) != 0
        or args.prefix_cache_span > 32768
    ):
        p.error(
            f"--prefix-cache-span ({args.prefix_cache_span}) must be a multiple of --chunk ({args.chunk}) "
            f"in [{args.chunk}, 32768]"
        )
    if args.prefix_cache_max_checkpoints < 1:
        p.error(f"--prefix-cache-max-checkpoints ({args.prefix_cache_max_checkpoints}) must be >= 1")
    return args


def main() -> int:
    args = parse_args()
    ctx = CascadeServerContext(args)
    httpd = CascadeHTTPServer((args.host, args.port), ctx)

    def _shutdown_handler(signum: int, _frame: Any) -> None:
        print(f"[cascade-server] Signal {signum} received; shutting down...", file=sys.stderr, flush=True)
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown_handler)
    signal.signal(signal.SIGTERM, _shutdown_handler)

    print(
        f"[sluice] Sluice engine serving {args.model_id} on http://{args.host}:{args.port} "
        f"(ctx={args.ctx}, chunk={args.chunk}, bg={args.max_bg_promos})",
        file=sys.stderr,
        flush=True,
    )
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        ctx.worker.stop()
        print("[cascade-server] Clean shutdown complete.", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
