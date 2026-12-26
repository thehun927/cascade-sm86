#!/usr/bin/env python3
"""GPU hardware test: Mid-spanned-prefill cancellation bit-exactness parity.

Verifies on KING's RTX 3070 (sm_86) that interrupting/cancelling a long prompt
mid-spanned-prefill leaves zero corrupted Mamba/KV/ExpertCache/CUDA state for
subsequent inference:
  1. Phase 1 (Clean baseline): launch a fresh Sluice server, run a deterministic
     greedy request (fixed golden prompt, temperature=0.0, max_tokens=256), record
     prompt_token_ids and generated token_ids, and shut down cleanly.
  2. Phase 2 (Mid-prefill cancel + immediate parity check): launch a second fresh
     Sluice server with identical flags, submit a long prompt (default 24,576 tokens,
     guaranteed to enter forward_tokens_spanned), wait until /health reports
     phase == "prefill" with 0 < prefill_tokens_done < prompt_tokens, close the
     TCP socket mid-prefill to cancel, verify the slot frees promptly with 0
     generated tokens, and IMMEDIATELY submit the exact same deterministic greedy
     request.
  3. Assert 100% bit-exact token-for-token equality against the clean-worker baseline.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = Path(os.environ.get("SLUICE_WORK_DIR", "/tmp/sluice_r2_work"))
DEFAULT_ENGINE = ROOT / "build_tinker/cascade_engine"
MODEL = ROOT / "models/cascade3_iq4nl_qcore_mambaq8.c3k"
GOLDEN_PATH = ROOT / "tests/golden_prompts.json"
DEFAULT_OUT = WORK_ROOT / "server_cancel_parity.json"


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


def open_raw_post(port: int, path: str, body: dict[str, Any]) -> socket.socket:
    raw = json.dumps(body).encode("utf-8")
    hdr = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(raw)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8")
    s = socket.create_connection(("127.0.0.1", port), timeout=10.0)
    s.sendall(hdr + raw)
    return s


def launch_server(cmd: list[str], base: str, stderr_file: Any) -> tuple[subprocess.Popen[str], dict[str, Any]]:
    proc = subprocess.Popen(cmd, env=env_cuda(), stdout=stderr_file, stderr=stderr_file, text=True)
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited during startup (rc={proc.returncode})")
        try:
            c, d = get_json(base, "/health", timeout=2.0)
            if c == 200 and d.get("status") == "ok":
                return proc, d
        except Exception:
            pass
        time.sleep(0.3)
    proc.terminate()
    raise RuntimeError("Server did not become healthy within 90s")


def stop_server(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=15.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def build_long_prompt_ids(golden: dict[str, Any], target_len: int) -> list[int]:
    by_id = {p["id"]: p for p in golden["prompts"]}
    src = list(by_id["long_02_needle_8k"]["input_ids"])
    # Repeat real Cascade-3 prompt token IDs to reach target_len (guaranteed spanned prefill).
    out: list[int] = []
    while len(out) < target_len:
        need = target_len - len(out)
        out.extend(src[:need])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="GPU mid-spanned-prefill cancellation bit-exact parity test")
    ap.add_argument("--engine", default=str(DEFAULT_ENGINE))
    ap.add_argument("--port", type=int, default=8096)
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--prefill-tokens", type=int, default=24576)
    ap.add_argument("--followup-prompt-id", default="chat_02_think_logic")
    ap.add_argument("--followup-max-tokens", type=int, default=256)
    ap.add_argument("--spec-ngram", action="store_true")
    ap.add_argument("--keep-expert-cache", action="store_true")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    golden = json.loads(GOLDEN_PATH.read_text())
    prompts_by_id = {p["id"]: p for p in golden["prompts"]}
    followup_p = prompts_by_id[args.followup_prompt_id]
    long_ids = build_long_prompt_ids(golden, args.prefill_tokens)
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
    if args.spec_ngram:
        srv_cmd.append("--spec-ngram")
    if args.keep_expert_cache:
        srv_cmd.append("--keep-expert-cache")

    followup_body: dict[str, Any] = {
        "model": "cascade-3",
        "messages": followup_p["messages"],
        "max_tokens": args.followup_max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": followup_p.get("enable_thinking", True)},
        "return_token_ids": True,
    }

    with tempfile.TemporaryDirectory() as td:
        base_log = Path(td) / "baseline_server.log"
        cancel_log = Path(td) / "cancel_server.log"

        # Phase 1: Fresh clean-worker baseline
        print(f"[cancel-parity] Phase 1 (clean baseline): {' '.join(srv_cmd)}", flush=True)
        with base_log.open("w+") as lf:
            proc1, h1 = launch_server(srv_cmd, base, lf)
            try:
                assert h1["requests_served"] == 0 and h1["busy"] is False
                t0 = time.monotonic()
                b_code, b_resp = post_json(base, "/v1/chat/completions", followup_body)
                b_wall = time.monotonic() - t0
                assert b_code == 200, f"Baseline HTTP {b_code}: {b_resp}"
            finally:
                stop_server(proc1)

        base_prompt_ids: list[int] = list(b_resp["prompt_token_ids"])
        base_gen_ids: list[int] = list(b_resp["choices"][0]["token_ids"])
        base_finish: str = str(b_resp["choices"][0]["finish_reason"])
        base_msg = b_resp["choices"][0]["message"]
        print(
            f"[cancel-parity] Baseline done: prompt_id={args.followup_prompt_id} "
            f"prompt_toks={len(base_prompt_ids)} gen_toks={len(base_gen_ids)} "
            f"finish={base_finish} dec={b_resp['timings']['decode_tok_per_s']:.2f} t/s wall={b_wall:.2f}s",
            flush=True,
        )
        assert len(base_gen_ids) >= 64, f"Expected >= 64 baseline tokens, got {len(base_gen_ids)}"

        # Phase 2: Fresh worker -> spanned prefill -> cancel mid-prefill -> immediate deterministic request
        print(f"[cancel-parity] Phase 2 (mid-spanned-prefill cancel + immediate parity): prompt_toks={len(long_ids)}", flush=True)
        with cancel_log.open("w+") as lf2:
            proc2, h2 = launch_server(srv_cmd, base, lf2)
            try:
                assert h2["requests_served"] == 0 and h2["busy"] is False
                sock = open_raw_post(
                    args.port,
                    "/v1/completions",
                    {
                        "model": "cascade-3",
                        "prompt": long_ids,
                        "max_tokens": 16,
                        "temperature": 0.0,
                    },
                )
                mid_prefill_cur: dict[str, Any] | None = None
                poll_deadline = time.monotonic() + 30.0
                while time.monotonic() < poll_deadline:
                    _, hc = get_json(base, "/health", timeout=2.0)
                    cur = hc.get("current")
                    if (
                        hc.get("busy")
                        and cur is not None
                        and cur.get("phase") == "prefill"
                        and cur.get("prefill_tokens_done", 0) >= 1024
                        and cur.get("prefill_tokens_done", 0) < cur.get("prompt_tokens", 0)
                    ):
                        mid_prefill_cur = dict(cur)
                        break
                    if hc.get("busy") and cur is not None and cur.get("phase") == "decode":
                        raise RuntimeError(f"Prefill finished before we could cancel mid-prefill: {cur}")
                    time.sleep(0.02)

                if mid_prefill_cur is None:
                    sock.close()
                    raise RuntimeError("Never observed mid-prefill progress on /health before timeout")

                print(f"[cancel-parity] Observed mid-spanned-prefill: {mid_prefill_cur} -> cancelling socket", flush=True)
                t_cancel0 = time.monotonic()
                sock.close()

                freed_s = -1.0
                h_after_cancel: dict[str, Any] = {}
                for _ in range(250):
                    _, h_after_cancel = get_json(base, "/health", timeout=2.0)
                    if (
                        not h_after_cancel.get("busy")
                        and h_after_cancel.get("queue_depth", 0) == 0
                        and "current" not in h_after_cancel
                    ):
                        freed_s = time.monotonic() - t_cancel0
                        break
                    time.sleep(0.02)
                if freed_s < 0.0 or freed_s > 10.0:
                    raise RuntimeError(f"Worker did not abort mid-prefill promptly: freed_s={freed_s}, health={h_after_cancel}")

                # IMMEDIATELY submit the deterministic greedy request on the same worker
                t_fu0 = time.monotonic()
                f_code, f_resp = post_json(base, "/v1/chat/completions", followup_body)
                f_wall = time.monotonic() - t_fu0
                assert f_code == 200, f"Post-cancel follow-up HTTP {f_code}: {f_resp}"
            finally:
                stop_server(proc2)

        cancel_logs = cancel_log.read_text(encoding="utf-8", errors="replace")
        worker_cancelled_zero_gen = (
            "cancelled_disconnected:" in cancel_logs
            and f"prompt={len(long_ids)} gen=0/" in cancel_logs
        )

        post_prompt_ids: list[int] = list(f_resp["prompt_token_ids"])
        post_gen_ids: list[int] = list(f_resp["choices"][0]["token_ids"])
        post_finish: str = str(f_resp["choices"][0]["finish_reason"])
        post_msg = f_resp["choices"][0]["message"]

        prompt_exact = (post_prompt_ids == base_prompt_ids)
        gen_exact = (post_gen_ids == base_gen_ids)
        msg_exact = (post_msg == base_msg and post_finish == base_finish)

        first_diff = -1
        if not gen_exact:
            for i in range(min(len(post_gen_ids), len(base_gen_ids))):
                if post_gen_ids[i] != base_gen_ids[i]:
                    first_diff = i
                    break
            if first_diff == -1:
                first_diff = min(len(post_gen_ids), len(base_gen_ids))

        matched_tokens = sum(1 for a, b in zip(base_gen_ids, post_gen_ids) if a == b)
        all_pass = bool(
            worker_cancelled_zero_gen
            and prompt_exact
            and gen_exact
            and msg_exact
            and len(base_gen_ids) == len(post_gen_ids)
        )

        out = {
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "srv_cmd": " ".join(srv_cmd),
            "ctx": args.ctx,
            "chunk": args.chunk,
            "spec_ngram": args.spec_ngram,
            "cancelled_prefill": {
                "prompt_tokens": len(long_ids),
                "mid_prefill_observed": mid_prefill_cur,
                "slot_freed_s": round(freed_s, 3),
                "worker_logged_cancelled_zero_gen": worker_cancelled_zero_gen,
            },
            "parity_check": {
                "prompt_id": args.followup_prompt_id,
                "prompt_tokens": len(base_prompt_ids),
                "prompt_ids_exact": prompt_exact,
                "baseline_gen_tokens": len(base_gen_ids),
                "post_cancel_gen_tokens": len(post_gen_ids),
                "matched_tokens": matched_tokens,
                "gen_ids_exact": gen_exact,
                "first_diff_step": first_diff,
                "message_and_finish_exact": msg_exact,
                "baseline_decode_tps": round(b_resp["timings"]["decode_tok_per_s"], 2),
                "post_cancel_decode_tps": round(f_resp["timings"]["decode_tok_per_s"], 2),
                "post_cancel_wall_s": round(f_wall, 3),
            },
            "all_pass": all_pass,
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2), flush=True)
        print(
            f"[cancel-parity] RESULT: matched={matched_tokens}/{len(base_gen_ids)} "
            f"bit_exact={gen_exact} cancelled_zero_gen={worker_cancelled_zero_gen} "
            f"ALL_PASS={all_pass}",
            flush=True,
        )
        return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
