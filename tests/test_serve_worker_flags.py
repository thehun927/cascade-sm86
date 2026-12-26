#!/usr/bin/env python3
"""Zero-VRAM binary-level tests for strict --serve-worker flag parsing (SF-8).

Verifies that build_tinker/cascade_engine --serve-worker rejects:
  1. Unknown flags (e.g. --bogus-flag-xyz) and unknown positional tokens
  2. Known value-taking flags missing their value at end-of-argv
with a nonzero exit code and a stderr message naming the offending token,
BEFORE attempting any model load, while leaving stdout empty and keeping valid
flag combinations reaching model load.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE_BIN = ROOT / "build_tinker/cascade_engine"
NONEXISTENT_MODEL = "/nonexistent-model.c3k"

VALUE_FLAGS = [
    "--ctx",
    "--chunk",
    "--max-bg-promos",
    "--cpu-share",
    "--cpu-threads",
    "--spec-ngram-n",
]


def run_worker(*extra_args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    cuda_libs = "/opt/cuda/targets/x86_64-linux/lib:/opt/cuda/lib64"
    env["LD_LIBRARY_PATH"] = f"{cuda_libs}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    return subprocess.run(
        [str(ENGINE_BIN), "--serve-worker", NONEXISTENT_MODEL, *extra_args],
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
    )


def assert_rejected_before_load(args: tuple[str, ...], offending_token: str) -> None:
    res = run_worker(*args)
    assert res.returncode != 0, (
        f"Expected nonzero exit for {args}, got 0 (stdout={res.stdout!r}, stderr={res.stderr!r})"
    )
    assert offending_token in res.stderr, (
        f"Expected stderr to name {offending_token!r} for {args}, got stderr={res.stderr!r}"
    )
    assert "Failed to open .c3k" not in res.stderr, (
        f"Worker attempted model load before rejecting {args}: stderr={res.stderr!r}"
    )
    assert res.stdout == "", f"Expected empty stdout on flag error for {args}, got stdout={res.stdout!r}"


def main() -> int:
    assert ENGINE_BIN.is_file(), f"Engine binary not found: {ENGINE_BIN}"
    count = 0

    # 1. Unknown flag and unknown positional token
    for tok in ("--bogus-flag-xyz", "unexpected_positional_token"):
        assert_rejected_before_load((tok,), tok)
        count += 1
    print("[flags] 1. unknown flag & positional token rejected pre-load (2/2): PASS")

    # 2. Known value flags missing their trailing value
    for flag in VALUE_FLAGS:
        assert_rejected_before_load((flag,), flag)
        count += 1
    print(f"[flags] 2. missing value for all {len(VALUE_FLAGS)} value flags rejected pre-load: PASS")

    # 3. Unknown flag after valid flags is still rejected before model load
    assert_rejected_before_load(("--ctx", "131072", "--spec-ngram", "--bogus-tail"), "--bogus-tail")
    count += 1
    print("[flags] 3. trailing unknown flag after valid flags rejected pre-load: PASS")

    # 4. Valid flag combinations pass parsing and fail only at model open
    for label, valid_args in (
        (
            "spec_ngram_on",
            (
                "--ctx", "131072",
                "--chunk", "512",
                "--max-bg-promos", "1",
                "--cpu-share", "1.0",
                "--cpu-threads", "8",
                "--no-graphs",
                "--spec-ngram",
                "--spec-ngram-n", "4",
            ),
        ),
        ("kv_int8_on", ("--ctx", "131072", "--kv-int8")),
    ):
        res = run_worker(*valid_args)
        assert res.returncode != 0, f"Expected model-open failure for {label}, got 0"
        assert "Failed to open .c3k" in res.stderr, (
            f"Expected valid flags ({label}) to reach model open, got stderr={res.stderr!r}"
        )
        assert res.stdout == "", f"Expected empty stdout for {label}, got stdout={res.stdout!r}"
        count += 1
    print("[flags] 4. valid flag combinations reach model open cleanly (2/2): PASS")

    print(f"[flags] ALL {count} SERVE-WORKER FLAG TESTS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
