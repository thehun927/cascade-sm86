#!/usr/bin/env python3
"""Tokenize Phase 1 benchmark prompt texts into int32 .bin files for cascade_engine --bench."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from transformers import AutoTokenizer


def main() -> int:
    model_dir = Path("models/Nemotron-Labs-Cascade-3-30B-A3B")
    in_dir = Path("/tmp/opencode/phase1_bench_prompts")
    out_dir = Path("/tmp/opencode/phase3_bench_prompts")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(model_dir)
    for label in ("512", "4k", "32k", "128k", "256k"):
        src = in_dir / f"prompt_{label}.txt"
        assert src.is_file(), f"Missing Phase 1 prompt file: {src}"
        text = src.read_text(encoding="utf-8")
        # Match llama-completion's add_bos=True (BOS=1) on raw text prompts
        ids = tok.encode(text, add_special_tokens=True)
        arr = np.asarray(ids, dtype=np.int32)
        dst = out_dir / f"prompt_{label}.bin"
        arr.tofile(dst)
        print(f"[prep] {label:4s}: {len(arr):7,d} tokens (first={arr[0]}, last={arr[-1]}) -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
