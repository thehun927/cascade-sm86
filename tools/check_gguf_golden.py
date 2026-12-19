#!/usr/bin/env python3
"""Phase 1 Step 4: Greedy correctness spot-check of GGUF builds vs Phase 0 golden_ref.

Runs selected golden prompts (default: 1 raw, 1 chat, 1 code) through llama-completion
with strict greedy decoding (--temp 0 --top-k 1 --repeat-penalty 1.0 --no-conversation),
verifies 100% prompt input_ids parity via --verbose-prompt, and compares generated token
IDs against tests/golden_ref/<id>.json.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


PROMPT_TOK_RE = re.compile(r"^\d+\.\d+\.\d+\.\d+\s+I\s+(\d+)\s+->\s+'")
PERF_EVAL_RE = re.compile(r"eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs.*,\s*([\d.]+)\s*tokens per second")
PERF_PROMPT_RE = re.compile(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*,\s*([\d.]+)\s*tokens per second")


def run_llama_completion(
    llama_bin: Path,
    gguf_path: Path,
    prompt_entry: dict[str, Any],
    max_new_tokens: int,
    ngl: int,
    threads: int,
    ctx_size: int,
    extra_args: list[str],
) -> dict[str, Any]:
    """Execute llama-completion and capture exact prompt token IDs + generated output."""
    cmd = [
        str(llama_bin),
        "-m", str(gguf_path),
        "-ngl", str(ngl),
        "-t", str(threads),
        "-c", str(ctx_size),
        "-fa", "on",
        "--no-conversation",
        "--no-display-prompt",
        "--special",
        "--verbose-prompt",
        "--temp", "0",
        "--top-k", "1",
        "--repeat-penalty", "1.0",
        "-n", str(max_new_tokens),
    ]
    # Chat prompts in golden_prompts.json do NOT prepend BOS=1; raw prompts DO prepend BOS=1.
    if prompt_entry["mode"] == "chat":
        cmd += ["--override-kv", "tokenizer.ggml.add_bos_token=bool:false"]
    cmd += extra_args
    cmd += ["-p", prompt_entry["rendered_prompt"]]

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"llama-completion failed (rc={proc.returncode}):\n{proc.stderr[-2000:]}")

    # Parse verbose prompt token IDs from stderr
    parsed_prompt_ids: list[int] = []
    in_prompt_dump = False
    for line in proc.stderr.splitlines():
        if "llama_completion: number of tokens in prompt =" in line:
            in_prompt_dump = True
            continue
        if in_prompt_dump:
            m = PROMPT_TOK_RE.match(line)
            if m:
                parsed_prompt_ids.append(int(m.group(1)))
            elif "sampler seed:" in line:
                in_prompt_dump = False

    # Parse perf lines from stderr
    prompt_tps = None
    decode_tps = None
    eval_runs = None
    for line in proc.stderr.splitlines():
        mp = PERF_PROMPT_RE.search(line)
        if mp:
            prompt_tps = float(mp.group(3))
        me = PERF_EVAL_RE.search(line)
        if me:
            eval_runs = int(me.group(2))
            decode_tps = float(me.group(3))

    # Strip trailing llama-completion marker " [end of text]" (which may be followed by 1+ newlines)
    raw_stdout = proc.stdout
    hit_eot_marker = False
    m_eot = re.search(r" ?\[end of text\]\n*$", raw_stdout)
    if m_eot:
        raw_stdout = raw_stdout[: m_eot.start()]
        hit_eot_marker = True

    return {
        "cmd": cmd,
        "wall_s": round(wall_s, 3),
        "parsed_prompt_ids": parsed_prompt_ids,
        "raw_output": raw_stdout,
        "hit_eot_marker": hit_eot_marker,
        "prompt_tok_per_s": prompt_tps,
        "decode_tok_per_s": decode_tps,
        "eval_runs": eval_runs,
    }


def compare_tokens(ref_ids: list[int], cand_ids: list[int]) -> dict[str, Any]:
    lcp = 0
    for a, b in zip(ref_ids, cand_ids):
        if a == b:
            lcp += 1
        else:
            break
    min_len = min(len(ref_ids), len(cand_ids))
    max_len = max(len(ref_ids), len(cand_ids))
    pos_matches = sum(1 for a, b in zip(ref_ids, cand_ids) if a == b)
    first_diff = None
    if lcp < max_len:
        first_diff = {
            "index": lcp,
            "ref_id": ref_ids[lcp] if lcp < len(ref_ids) else None,
            "cand_id": cand_ids[lcp] if lcp < len(cand_ids) else None,
        }
    return {
        "ref_len": len(ref_ids),
        "cand_len": len(cand_ids),
        "exact_full_match": ref_ids == cand_ids,
        "longest_common_prefix": lcp,
        "prefix_match_pct_of_ref": round(100.0 * lcp / len(ref_ids), 2) if ref_ids else 100.0,
        "positional_matches": pos_matches,
        "positional_match_pct_min": round(100.0 * pos_matches / min_len, 2) if min_len else 100.0,
        "positional_match_pct_max": round(100.0 * pos_matches / max_len, 2) if max_len else 100.0,
        "first_diff": first_diff,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 greedy correctness spot-check of GGUF vs Phase 0 golden_ref")
    parser.add_argument("--llama-bin", type=Path, default=Path("tools/llama.cpp/build/bin/llama-completion"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/Nemotron-Labs-Cascade-3-30B-A3B"))
    parser.add_argument("--prompts-file", type=Path, default=Path("tests/golden_prompts.json"))
    parser.add_argument("--ref-dir", type=Path, default=Path("tests/golden_ref"))
    parser.add_argument("--gguf", type=Path, nargs="+", required=True)
    parser.add_argument("--prompt-ids", nargs="+", default=["raw_02_code_cont", "chat_01_instruct_short", "code_02_cuda_sm86"])
    parser.add_argument("--ngl", type=int, default=99)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--extra-args", nargs="*", default=["-cmoe"])
    parser.add_argument("--out-json", type=Path, default=Path("docs/phase1_spotcheck.json"))
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    prompts_doc = json.loads(args.prompts_file.read_text())
    prompts_by_id = {p["id"]: p for p in prompts_doc["prompts"]}

    all_results: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "prompt_ids": args.prompt_ids,
        "ngl": args.ngl,
        "threads": args.threads,
        "ctx_size": args.ctx_size,
        "extra_args": args.extra_args,
        "models": [],
    }

    for gguf_path in args.gguf:
        m_entry: dict[str, Any] = {"gguf": gguf_path.name, "path": str(gguf_path), "prompts": []}
        print(f"\n=== Spot-check: {gguf_path.name} (ngl={args.ngl}, extra={args.extra_args}) ===", flush=True)
        for pid in args.prompt_ids:
            p = prompts_by_id[pid]
            ref = json.loads((args.ref_dir / f"{pid}.json").read_text())
            ref_ids: list[int] = ref["generated_ids"]
            max_new = p["max_new_tokens"]

            run = run_llama_completion(
                args.llama_bin,
                gguf_path,
                p,
                max_new_tokens=max_new,
                ngl=args.ngl,
                threads=args.threads,
                ctx_size=args.ctx_size,
                extra_args=args.extra_args,
            )

            prompt_ids_exact = run["parsed_prompt_ids"] == p["input_ids"]
            # Re-tokenize generated text without adding special tokens
            cand_text = run["raw_output"]
            # If llama-completion printed trailing newline after max_new_tokens, check both
            cand_ids = tok.encode(cand_text, add_special_tokens=False)
            if not run["hit_eot_marker"] and cand_text.endswith("\n"):
                cand_ids_trim = tok.encode(cand_text[:-1], add_special_tokens=False)
                if len(cand_ids_trim) == max_new:
                    cand_ids = cand_ids_trim
                    cand_text = cand_text[:-1]
            # Note: llama-completion prints <|im_end|> when --special is set; if EOS=11 fired and wasn't printed, note it
            if run["hit_eot_marker"] and (not cand_ids or cand_ids[-1] != 11):
                # Check if EOS token was printed or omitted
                pass

            cmp = compare_tokens(ref_ids, cand_ids)
            if cmp["first_diff"] is not None:
                fd = cmp["first_diff"]
                fd["ref_tok"] = tok.decode([fd["ref_id"]]) if fd["ref_id"] is not None else None
                fd["cand_tok"] = tok.decode([fd["cand_id"]]) if fd["cand_id"] is not None else None

            rec = {
                "id": pid,
                "category": p["category"],
                "prompt_ids_exact_match": prompt_ids_exact,
                "prompt_tokens_expected": len(p["input_ids"]),
                "prompt_tokens_llama": len(run["parsed_prompt_ids"]),
                "hit_eot_marker": run["hit_eot_marker"],
                "ref_eos_hit": ref["eos_token_hit"],
                "cand_last_token_id": cand_ids[-1] if cand_ids else None,
                "prompt_tok_per_s": run["prompt_tok_per_s"],
                "decode_tok_per_s": run["decode_tok_per_s"],
                "wall_s": run["wall_s"],
                "comparison": cmp,
                "cand_preview": cand_text[:300],
                "ref_preview": ref["decoded_text"][:300],
                "cand_ids": cand_ids,
            }
            m_entry["prompts"].append(rec)
            print(
                f"  [{pid:24s}] prompt_exact={prompt_ids_exact} | "
                f"lcp={cmp['longest_common_prefix']}/{cmp['ref_len']} ({cmp['prefix_match_pct_of_ref']}%) | "
                f"pos_match={cmp['positional_matches']}/{min(cmp['ref_len'], cmp['cand_len'])} ({cmp['positional_match_pct_min']}%) | "
                f"exact={cmp['exact_full_match']} | eos={rec['cand_last_token_id']} (ref={ref['eos_token_hit']}) | "
                f"dec={run['decode_tok_per_s']} t/s",
                flush=True,
            )
            if cmp["first_diff"]:
                print(f"      first_diff: {cmp['first_diff']}", flush=True)
        all_results["models"].append(m_entry)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(all_results, indent=2) + "\n")
    print(f"\nWrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
