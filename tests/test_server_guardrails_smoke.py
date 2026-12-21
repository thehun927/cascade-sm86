#!/usr/bin/env python3
"""Live GPU smoke for Sluice server guardrails on an alternate port (default 8095).

Verifies on the real 256k Sluice engine:
  1. /health reports `current` ({prompt_tokens, completion_tokens_so_far,
     elapsed_s, max_tokens}) updating live during a long generation.
  2. An uncapped request (max_tokens omitted) stops cleanly at the default
     8192-token cap with finish_reason == "length" and completion_tokens == 8192.
  3. Server returns to idle (/health omits `current`) and stands down cleanly.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path("/home/user/Projects/cascade-sm86")
DEFAULT_ENGINE = ROOT / "build_tinker/cascade_engine"
MODEL = ROOT / "models/cascade3_iq4nl_qcore_mambaq8.c3k"
DEFAULT_OUT = ROOT / "bench/tinker/server_guardrails_smoke.json"


def env_cuda() -> dict[str, str]:
    env = os.environ.copy()
    cuda_libs = "/opt/cuda/targets/x86_64-linux/lib:/opt/cuda/lib64"
    env["LD_LIBRARY_PATH"] = f"{cuda_libs}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    return env


def get_json(base: str, path: str, timeout: float = 5.0) -> tuple[int, dict[str, Any]]:
    with urllib.request.urlopen(f"{base}{path}", timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def post_json(base: str, path: str, body: dict[str, Any], timeout: float = 300.0) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        f"{base}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Live GPU smoke for Sluice server guardrails")
    ap.add_argument("--engine", default=str(DEFAULT_ENGINE))
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    base = f"http://127.0.0.1:{args.port}"
    srv_cmd = [
        args.engine,
        "--serve",
        str(MODEL),
        "--ctx", str(args.ctx),
        "--chunk", str(args.chunk),
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--max-bg-promos", "1",
        "--cpu-share", "1.0",
        "--cpu-threads", "8",
    ]
    print(f"[guardrails-smoke] Launching: {' '.join(srv_cmd)}", flush=True)
    proc = subprocess.Popen(srv_cmd, env=env_cuda(), stdout=sys.stderr, stderr=sys.stderr, text=True)

    try:
        deadline = time.monotonic() + 60.0
        health0 = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited during startup (rc={proc.returncode})")
            try:
                c, d = get_json(base, "/health", timeout=2.0)
                if c == 200 and d.get("status") == "ok":
                    health0 = d
                    break
            except Exception:
                pass
            time.sleep(0.5)
        if health0 is None:
            raise RuntimeError("Server did not become healthy")
        assert health0["busy"] is False and "current" not in health0
        print(f"[guardrails-smoke] Idle /health OK: {health0}", flush=True)

        # 1. Synthetic looping test (greedy, engineered looping prompt -> must terminate via repeat_breaker!)
        loop_block = (
            "The archive record confirms that sector alpha completed its scheduled checksum sweep "
            "with zero anomalies reported across all sixteen mirrored storage bays, while telemetry "
            "channel seven maintained steady voltage regulation, nominal thermal headroom, and clean "
            "packet framing through the entire midnight verification window.\n"
        )
        loop_prompt = (
            "Continue the following verbatim log archive exactly as formatted:\n\n"
            + loop_block
            + loop_block
            + loop_block
        )
        t_lp0 = time.monotonic()
        lp_code, lp_resp = post_json(
            base,
            "/v1/completions",
            {
                "model": "cascade-3",
                "prompt": loop_prompt,
                "temperature": 0.0,
                "return_token_ids": True,
            },
            timeout=120.0,
        )
        lp_wall = time.monotonic() - t_lp0
        assert lp_code == 200, f"Loop test HTTP {lp_code}: {lp_resp}"
        lp_choice = lp_resp["choices"][0]
        lp_rb = lp_choice.get("repeat_breaker", {})
        lp_ok = (
            lp_choice.get("finish_reason") == "stop"
            and lp_rb.get("fired") is True
            and lp_resp["usage"]["completion_tokens"] < 1000
        )
        print(
            f"[guardrails-smoke] Synthetic loop test: tokens={lp_resp['usage']['completion_tokens']} "
            f"finish={lp_choice.get('finish_reason')} breaker={lp_rb} wall={lp_wall:.2f}s | "
            f"{'PASS' if lp_ok else 'FAIL'}",
            flush=True,
        )

        # 2. Greedy penalty test (frequency_penalty=0.4 at temperature=0.0 alters/breaks greedy output vs 0.0)
        pen_code, pen_resp = post_json(
            base,
            "/v1/completions",
            {
                "model": "cascade-3",
                "prompt": loop_prompt,
                "max_tokens": 128,
                "temperature": 0.0,
                "frequency_penalty": 0.4,
                "presence_penalty": 0.1,
                "return_token_ids": True,
            },
            timeout=120.0,
        )
        assert pen_code == 200, f"Penalty test HTTP {pen_code}: {pen_resp}"
        pen_toks = pen_resp["choices"][0]["token_ids"]
        lp_toks = lp_choice["token_ids"]
        pen_ok = (
            len(pen_toks) > 0
            and pen_toks[: min(len(pen_toks), len(lp_toks))] != lp_toks[: min(len(pen_toks), len(lp_toks))]
        )
        print(
            f"[guardrails-smoke] Greedy penalty test (fp=0.4, pp=0.1, T=0): tokens={len(pen_toks)} "
            f"diverged_from_loop={pen_ok} dec={pen_resp['timings']['decode_tok_per_s']:.2f} t/s | "
            f"{'PASS' if pen_ok else 'FAIL'}",
            flush=True,
        )

        # 3. Uncapped prompt designed to run past 8192 non-repeating tokens so we verify BOTH:
        #   - live /health `current` updates during long non-streaming generation
        #   - exact stop at default max_tokens=8192 with finish_reason=="length"
        uncapped_body = {
            "model": "cascade-3",
            "messages": [
                {
                    "role": "system",
                    "content": "Follow the user's instructions strictly without stopping early or summarizing.",
                },
                {
                    "role": "user",
                    "content": (
                        "Count upward from 1 to 20000, printing one integer per line "
                        "(1, 2, 3, ...) with no commentary and no skipping."
                    ),
                },
            ],
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }

        samples: list[dict[str, Any]] = []
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            fut = ex.submit(post_json, base, "/v1/chat/completions", uncapped_body, 300.0)
            while not fut.done():
                try:
                    hc, hd = get_json(base, "/health", timeout=2.0)
                    if hc == 200 and hd.get("busy") and "current" in hd:
                        cur = hd["current"]
                        samples.append(cur)
                        if len(samples) <= 5 or len(samples) % 10 == 0:
                            print(f"[guardrails-smoke] /health current: {cur}", flush=True)
                except Exception:
                    pass
                time.sleep(1.0)
            code, resp = fut.result()
        wall_s = time.monotonic() - t0

        h_after_c, h_after = get_json(base, "/health", timeout=2.0)
        assert code == 200, f"HTTP {code}: {resp}"
        comp_toks = resp["usage"]["completion_tokens"]
        finish = resp["choices"][0]["finish_reason"]
        prog_vals = [s["completion_tokens_so_far"] for s in samples]

        cap_ok = (
            comp_toks == 8192
            and finish == "length"
            and len(samples) >= 3
            and max(prog_vals) > min(prog_vals)
            and all(s["max_tokens"] == 8192 for s in samples)
            and h_after_c == 200
            and h_after["busy"] is False
            and "current" not in h_after
        )

        # 4. Live GPU disconnect cancellation test:
        #    Start long non-streaming request, queue a 2nd request behind it, disconnect the queued client
        #    while waiting, then kill the in-flight client mid-generation. Verify slot frees within a few
        #    seconds, /health returns to idle, queued request NEVER generates, and a follow-up request works.
        def open_raw_chat(body: dict[str, Any]) -> socket.socket:
            raw = json.dumps(body).encode("utf-8")
            hdr = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{args.port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(raw)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("utf-8")
            s = socket.create_connection(("127.0.0.1", args.port), timeout=5.0)
            s.sendall(hdr + raw)
            return s

        _, h_pre_dc = get_json(base, "/health", timeout=2.0)
        served_pre_dc = int(h_pre_dc["requests_served"])

        s_inflight = open_raw_chat(uncapped_body)
        inflight_seen = None
        for _ in range(60):
            _, h_now = get_json(base, "/health", timeout=2.0)
            if h_now.get("busy") and h_now.get("current", {}).get("completion_tokens_so_far", 0) >= 16:
                inflight_seen = h_now["current"]
                break
            time.sleep(0.1)

        s_queued = open_raw_chat(uncapped_body)
        queued_seen = False
        for _ in range(30):
            _, h_now = get_json(base, "/health", timeout=2.0)
            if h_now.get("queue_depth", 0) >= 1:
                queued_seen = True
                break
            time.sleep(0.05)

        # Disconnect queued client first, then kill in-flight client mid-generation
        s_queued.close()
        time.sleep(0.3)
        t_dc0 = time.monotonic()
        s_inflight.close()
        freed_s = -1.0
        h_post_dc: dict[str, Any] = {}
        for _ in range(100):
            _, h_post_dc = get_json(base, "/health", timeout=2.0)
            if not h_post_dc.get("busy") and h_post_dc.get("queue_depth", 0) == 0 and "current" not in h_post_dc:
                freed_s = time.monotonic() - t_dc0
                break
            time.sleep(0.1)

        served_post_dc = int(h_post_dc.get("requests_served", -1))
        # Verify clean follow-up request succeeds after abort
        fu_code, fu_resp = post_json(
            base,
            "/v1/chat/completions",
            {
                "model": "cascade-3",
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 16,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=30.0,
        )
        dc_ok = (
            inflight_seen is not None
            and queued_seen
            and 0.0 <= freed_s <= 5.0
            and served_post_dc == served_pre_dc + 1
            and fu_code == 200
        )
        print(
            f"[guardrails-smoke] Disconnect cancel: inflight={inflight_seen} queued={queued_seen} "
            f"freed_in={freed_s:.2f}s served={served_pre_dc}->{served_post_dc} followup={fu_code} | "
            f"{'PASS' if dc_ok else 'FAIL'}",
            flush=True,
        )

        ok = lp_ok and pen_ok and cap_ok and dc_ok

        out = {
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "cmd": " ".join(srv_cmd),
            "port": args.port,
            "ctx": args.ctx,
            "synthetic_loop_breaker": {
                "pass": lp_ok,
                "wall_s": round(lp_wall, 2),
                "usage": lp_resp["usage"],
                "timings": lp_resp["timings"],
                "finish_reason": lp_choice.get("finish_reason"),
                "repeat_breaker": lp_rb,
            },
            "greedy_penalty_test": {
                "pass": pen_ok,
                "frequency_penalty": 0.4,
                "presence_penalty": 0.1,
                "usage": pen_resp["usage"],
                "timings": pen_resp["timings"],
                "diverged_from_loop": pen_ok,
            },
            "uncapped_8192_and_health": {
                "pass": cap_ok,
                "wall_s": round(wall_s, 2),
                "usage": resp["usage"],
                "timings": resp["timings"],
                "finish_reason": finish,
                "health_idle_before": health0,
                "health_busy_samples_count": len(samples),
                "health_busy_first": samples[0] if samples else None,
                "health_busy_mid": samples[len(samples) // 2] if samples else None,
                "health_busy_last": samples[-1] if samples else None,
                "health_idle_after": h_after,
            },
            "disconnect_cancellation": {
                "pass": dc_ok,
                "inflight_current_before_kill": inflight_seen,
                "queued_observed": queued_seen,
                "slot_freed_s": round(freed_s, 3),
                "requests_served_before": served_pre_dc,
                "requests_served_after": served_post_dc,
                "queued_never_generated": (served_post_dc == served_pre_dc + 1),
                "followup_http_code": fu_code,
                "followup_content": fu_resp["choices"][0]["message"]["content"],
            },
            "all_pass": ok,
        }
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2), flush=True)
        return 0 if ok else 1
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    raise SystemExit(main())
