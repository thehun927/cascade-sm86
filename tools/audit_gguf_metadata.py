#!/usr/bin/env python3
"""Phase 1 deliberate metadata & tensor-type diff: GGUF vs checkpoint config.json.

Reads GGUF headers via gguf-py (zero tensor payload load) and checks every
architectural, MoE, SSM, attention, and tokenizer metadata field against
models/Nemotron-Labs-Cascade-3-30B-A3B/config.json (+ generation_config.json,
special_tokens_map.json, chat_template.jinja).

Also tabulates exact per-tensor-group GGML quantization types and byte sizes for
each GGUF file inspected (BF16 and quantized builds).

Exits non-zero if any critical architectural/config mismatch is detected.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Allow importing gguf directly from tools/llama.cpp/gguf-py
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools" / "llama.cpp" / "gguf-py"))

import gguf  # noqa: E402
from gguf import GGUFReader  # noqa: E402


def extract_kv(reader: GGUFReader) -> dict[str, Any]:
    """Decode all GGUF metadata fields into native Python values (skipping giant token/merge arrays)."""
    skip_full = {"tokenizer.ggml.tokens", "tokenizer.ggml.scores", "tokenizer.ggml.token_type", "tokenizer.ggml.merges"}
    kv: dict[str, Any] = {}
    for key, field in reader.fields.items():
        if key in skip_full:
            kv[key] = f"<array len={len(field.data)}>"
            continue
        kv[key] = field.contents()
    return kv


def extract_vocab_sample(reader: GGUFReader, indices: list[int]) -> dict[int, tuple[str, int]]:
    tok_field = reader.fields["tokenizer.ggml.tokens"]
    typ_field = reader.fields.get("tokenizer.ggml.token_type")
    tokens = tok_field.contents()
    types = typ_field.contents() if typ_field is not None else [None] * len(tokens)
    return {i: (tokens[i], int(types[i]) if types[i] is not None else -1) for i in indices if i < len(tokens)}


def tensor_group_name(tname: str) -> str:
    if not tname.startswith("blk."):
        return tname
    parts = tname.split(".", 2)
    return f"blk.*.{parts[2]}"


def summarize_tensors(reader: GGUFReader) -> tuple[dict[str, dict[str, Any]], int, dict[int, set[str]]]:
    groups: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "bytes": 0, "elements": 0, "types": Counter(), "shapes": Counter()}
    )
    layer_tensors: dict[int, set[str]] = defaultdict(set)
    total_bytes = 0
    for t in reader.tensors:
        grp = tensor_group_name(t.name)
        g = groups[grp]
        g["count"] += 1
        g["bytes"] += int(t.n_bytes)
        g["elements"] += int(t.n_elements)
        g["types"][t.tensor_type.name] += 1
        g["shapes"][str([int(x) for x in t.shape])] += 1
        total_bytes += int(t.n_bytes)
        if t.name.startswith("blk."):
            parts = t.name.split(".", 2)
            layer_tensors[int(parts[1])].add(parts[2])
    return dict(groups), total_bytes, dict(layer_tensors)


def derive_pattern_from_gguf(layer_tensors: dict[int, set[str]], n_layers: int) -> str:
    chars = []
    for i in range(n_layers):
        s = layer_tensors.get(i, set())
        if "ssm_in.weight" in s:
            chars.append("M")
        elif "attn_q.weight" in s:
            chars.append("*")
        elif "ffn_up_exps.weight" in s:
            chars.append("E")
        else:
            chars.append("?")
    return "".join(chars)


def fmt_gib(n_bytes: int) -> str:
    return f"{n_bytes / (1024**3):.3f} GiB ({n_bytes / 1e9:.3f} GB)"


def audit_one(gguf_path: Path, model_dir: Path) -> dict[str, Any]:
    cfg = json.loads((model_dir / "config.json").read_text())
    gen_cfg = json.loads((model_dir / "generation_config.json").read_text())
    special_map = json.loads((model_dir / "special_tokens_map.json").read_text())
    chat_tmpl_src = (model_dir / "chat_template.jinja").read_text()

    reader = GGUFReader(str(gguf_path), "r")
    kv = extract_kv(reader)
    groups, total_tensor_bytes, layer_tensors = summarize_tensors(reader)
    file_bytes = gguf_path.stat().st_size

    arch = kv.get("general.architecture")
    p = f"{arch}." if arch else "nemotron_h_moe."

    pattern = cfg["hybrid_override_pattern"]
    n_layers = cfg["num_hidden_layers"]
    expected_kv_heads = [cfg["num_key_value_heads"] if ch == "*" else 0 for ch in pattern]
    expected_ffn_len = [cfg["moe_intermediate_size"] if ch == "E" else 0 for ch in pattern]
    derived_pattern = derive_pattern_from_gguf(layer_tensors, n_layers)

    vocab_len = len(reader.fields["tokenizer.ggml.tokens"].data)
    vocab_sample = extract_vocab_sample(reader, [0, 1, 2, 10, 11, 12, 13, 14, 15, 16, 17])

    # Deliberate field-by-field checks (critical vs informational)
    checks: list[dict[str, Any]] = []

    def add_check(
        field: str,
        gguf_key: str,
        expected: Any,
        actual: Any,
        *,
        critical: bool = True,
        tol: float | None = None,
        note: str = "",
    ) -> None:
        if tol is not None and isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            ok = math.isclose(float(expected), float(actual), rel_tol=0.0, abs_tol=tol)
        else:
            ok = expected == actual
        checks.append(
            {
                "field": field,
                "gguf_key": gguf_key,
                "expected": expected,
                "actual": actual,
                "match": ok,
                "severity": "CRITICAL" if critical else "INFO",
                "note": note,
            }
        )

    add_check("architecture", "general.architecture", "nemotron_h_moe", arch)
    add_check("num_hidden_layers", f"{p}block_count", n_layers, kv.get(f"{p}block_count"))
    add_check("max_position_embeddings", f"{p}context_length", cfg["max_position_embeddings"], kv.get(f"{p}context_length"), note="Cascade-3 delta: 1M (not Nano 262k)")
    add_check("hidden_size", f"{p}embedding_length", cfg["hidden_size"], kv.get(f"{p}embedding_length"))
    add_check("hybrid_override_pattern (derived from tensors)", "blk.* tensors", pattern, derived_pattern)
    add_check("num_attention_heads", f"{p}attention.head_count", cfg["num_attention_heads"], kv.get(f"{p}attention.head_count"))
    add_check("num_key_value_heads (per-layer)", f"{p}attention.head_count_kv", expected_kv_heads, kv.get(f"{p}attention.head_count_kv"))
    add_check("head_dim (K)", f"{p}attention.key_length", cfg["head_dim"], kv.get(f"{p}attention.key_length"))
    add_check("head_dim (V)", f"{p}attention.value_length", cfg["head_dim"], kv.get(f"{p}attention.value_length"))
    add_check("layer_norm_epsilon", f"{p}attention.layer_norm_rms_epsilon", cfg["layer_norm_epsilon"], kv.get(f"{p}attention.layer_norm_rms_epsilon"), tol=1e-9)

    # Mamba-2 SSM
    add_check("conv_kernel", f"{p}ssm.conv_kernel", cfg["conv_kernel"], kv.get(f"{p}ssm.conv_kernel"))
    add_check("mamba_d_inner (heads*head_dim)", f"{p}ssm.inner_size", cfg["mamba_num_heads"] * cfg["mamba_head_dim"], kv.get(f"{p}ssm.inner_size"))
    add_check("ssm_state_size", f"{p}ssm.state_size", cfg["ssm_state_size"], kv.get(f"{p}ssm.state_size"))
    add_check("mamba_num_heads (time_step_rank)", f"{p}ssm.time_step_rank", cfg["mamba_num_heads"], kv.get(f"{p}ssm.time_step_rank"))
    add_check("n_groups", f"{p}ssm.group_count", cfg["n_groups"], kv.get(f"{p}ssm.group_count"))

    # MoE deltas
    add_check("feed_forward_length (per-layer)", f"{p}feed_forward_length", expected_ffn_len, kv.get(f"{p}feed_forward_length"))
    add_check("n_routed_experts", f"{p}expert_count", cfg["n_routed_experts"], kv.get(f"{p}expert_count"))
    add_check("num_experts_per_tok", f"{p}expert_used_count", cfg["num_experts_per_tok"], kv.get(f"{p}expert_used_count"))
    add_check("moe_intermediate_size", f"{p}expert_feed_forward_length", cfg["moe_intermediate_size"], kv.get(f"{p}expert_feed_forward_length"))
    add_check("n_shared_experts", f"{p}expert_shared_count", cfg["n_shared_experts"], kv.get(f"{p}expert_shared_count"))
    add_check("moe_shared_expert_intermediate_size", f"{p}expert_shared_feed_forward_length", cfg["moe_shared_expert_intermediate_size"], kv.get(f"{p}expert_shared_feed_forward_length"))
    add_check("norm_topk_prob", f"{p}expert_weights_norm", cfg["norm_topk_prob"], kv.get(f"{p}expert_weights_norm"))
    add_check("routed_scaling_factor", f"{p}expert_weights_scale", cfg["routed_scaling_factor"], kv.get(f"{p}expert_weights_scale"), tol=1e-6, note="Cascade-3 delta: 2.5 (not Nano 2.0)")
    add_check("n_group (MoE router groups)", f"{p}expert_group_count", cfg["n_group"], kv.get(f"{p}expert_group_count"))

    # Vocab / Tokenizer / Special tokens
    add_check("vocab_size", "tokenizer.ggml.tokens.length", cfg["vocab_size"], vocab_len)
    add_check("bos_token_id", "tokenizer.ggml.bos_token_id", cfg["bos_token_id"], kv.get("tokenizer.ggml.bos_token_id"))
    add_check("eos_token_id", "tokenizer.ggml.eos_token_id", cfg["eos_token_id"], kv.get("tokenizer.ggml.eos_token_id"), note=f"Cascade-3 delta: 11 (generation_config.json lists {gen_cfg.get('eos_token_id')})")
    add_check("unk_token_id", "tokenizer.ggml.unknown_token_id", 0, kv.get("tokenizer.ggml.unknown_token_id"))
    add_check(
        "pad_token_id (config.json vs special_tokens_map.json)",
        "tokenizer.ggml.padding_token_id",
        cfg["pad_token_id"],
        kv.get("tokenizer.ggml.padding_token_id"),
        critical=False,
        note=f"config.json has pad_token_id=0 (<unk>), whereas special_tokens_map.json sets pad_token={special_map.get('pad_token')!r} (ID 11); converter follows special_tokens_map",
    )
    add_check(
        "add_bos_token (tokenizer_config vs post_processor)",
        "tokenizer.ggml.add_bos_token",
        False,
        kv.get("tokenizer.ggml.add_bos_token"),
        critical=False,
        note="tokenizer_config has add_bos_token=False, tokenizer.json post_processor adds BOS=1; converter opted for True — chat prompts MUST pass --no-bos or chat template handling so BOS is not prepended before <|im_start|>",
    )
    add_check(
        "chat_template exact match",
        "tokenizer.chat_template",
        True,
        kv.get("tokenizer.chat_template") == chat_tmpl_src,
        note="Byte-exact comparison against chat_template.jinja",
    )
    add_check(
        "No MTP tensors/metadata",
        f"{p}nextn_predict_layers",
        None,
        kv.get(f"{p}nextn_predict_layers"),
        note="Cascade-3 ships without MTP head",
    )
    add_check(
        "No RoPE metadata (NoPE attention)",
        f"{p}rope.dimension_count",
        None,
        kv.get(f"{p}rope.dimension_count"),
        critical=False,
        note="GraniteHybridModel writes rope.dimension_count=84 (hidden/heads), but verified src/models/nemotron-h.cpp:278-291 (build_attention_layer) does NOT apply RoPE (true NoPE)",
    )

    critical_failures = [c for c in checks if c["severity"] == "CRITICAL" and not c["match"]]
    info_diffs = [c for c in checks if c["severity"] != "CRITICAL" and not c["match"]]

    return {
        "path": str(gguf_path),
        "file_bytes": file_bytes,
        "total_tensor_bytes": total_tensor_bytes,
        "num_tensors": len(reader.tensors),
        "file_type_kv": kv.get("general.file_type"),
        "quantization_version": kv.get("general.quantization_version"),
        "all_kv": {k: (f"<str len={len(v)}>" if isinstance(v, str) and len(v) > 200 else v) for k, v in kv.items()},
        "vocab_sample": {str(k): {"token": v[0], "type": v[1]} for k, v in vocab_sample.items()},
        "tensor_groups": {
            k: {
                "count": v["count"],
                "elements": v["elements"],
                "bytes": v["bytes"],
                "types": dict(v["types"]),
                "shapes": dict(v["shapes"]),
            }
            for k, v in sorted(groups.items())
        },
        "checks": checks,
        "critical_failures": critical_failures,
        "info_diffs": info_diffs,
        "verdict": "PASS" if not critical_failures else "FAIL",
    }


def render_markdown(audits: list[dict[str, Any]], llama_commit: str, quant_logs: dict[str, str]) -> str:
    overall_pass = all(a["verdict"] == "PASS" for a in audits)
    primary = audits[0]

    lines: list[str] = [
        "# Phase 1 — GGUF Conversion Audit & Deliberate Metadata Diff",
        "",
        f"**Generated:** {datetime.now(timezone.utc).isoformat()}",
        f"**Upstream llama.cpp commit:** `{llama_commit}`",
        f"**Metadata Diff Verdict:** **{'PASS (0 critical mismatches)' if overall_pass else 'FAIL (CRITICAL MISMATCH — STOP)'}**",
        "",
        "---",
        "",
        "## 1. GGUF Artifacts Produced",
        "",
        "| File | Tensors | File Size | `general.file_type` | Metadata Verdict |",
        "|---|---:|---:|---:|---|",
    ]
    for a in audits:
        lines.append(
            f"| `{Path(a['path']).name}` | {a['num_tensors']} | {fmt_gib(a['file_bytes'])} | `{a['file_type_kv']}` | **{a['verdict']}** |"
        )

    lines += [
        "",
        "## 2. Deliberate Metadata Diff vs Checkpoint `config.json`",
        "",
        "Verified against `models/Nemotron-Labs-Cascade-3-30B-A3B/config.json`, `generation_config.json`, `special_tokens_map.json`, and `chat_template.jinja`.",
        "",
        "| Field | GGUF Key | Expected (Checkpoint) | Actual (GGUF) | Match | Severity | Notes |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in primary["checks"]:
        exp_s = repr(c["expected"])
        act_s = repr(c["actual"])
        if len(exp_s) > 48:
            exp_s = exp_s[:45] + "..."
        if len(act_s) > 48:
            act_s = act_s[:45] + "..."
        status = "PASS" if c["match"] else ("**FAIL**" if c["severity"] == "CRITICAL" else "DIFF (noted)")
        lines.append(
            f"| `{c['field']}` | `{c['gguf_key']}` | `{exp_s}` | `{act_s}` | {status} | {c['severity']} | {c['note']} |"
        )

    # Confirm all audited GGUFs share identical metadata checks
    if len(audits) > 1:
        lines += [
            "",
            "### Cross-GGUF Metadata Consistency",
            "",
        ]
        for a in audits[1:]:
            diffs = [
                c["field"]
                for c0, c in zip(primary["checks"], a["checks"])
                if c0["actual"] != c["actual"]
            ]
            if not diffs:
                lines.append(f"- `{Path(a['path']).name}`: **100% identical** on all {len(a['checks'])} checked metadata fields.")
            else:
                lines.append(f"- `{Path(a['path']).name}`: **DIFFERS** on {diffs}")

    lines += [
        "",
        "## 3. Special Token ID Verification (GGUF Vocab)",
        "",
        "| Token ID | GGUF Token | GGML Token Type |",
        "|---:|---|---:|",
    ]
    for tid, info in primary["vocab_sample"].items():
        lines.append(f"| `{tid}` | `{info['token']!r}` | `{info['type']}` |")

    lines += [
        "",
        "## 4. Per-Tensor-Group Quantization & Fallback Breakdown",
        "",
    ]
    for a in audits:
        fname = Path(a["path"]).name
        lines += [
            f"### `{fname}` ({fmt_gib(a['file_bytes'])}, {a['num_tensors']} tensors)",
            "",
            "| Tensor Group | Count | Shapes | GGML Type(s) | Total Size |",
            "|---|---:|---|---|---:|",
        ]
        for grp, g in sorted(a["tensor_groups"].items()):
            tstr = ", ".join(f"{k}:{v}" for k, v in sorted(g["types"].items()))
            sstr = ", ".join(sorted(g["shapes"].keys()))
            lines.append(f"| `{grp}` | {g['count']} | `{sstr}` | `{tstr}` | {fmt_gib(g['bytes'])} |")
        lines.append("")

    if quant_logs:
        lines += ["## 5. Quantizer Fallback / Policy Excerpts", ""]
        for label, excerpt in quant_logs.items():
            lines += [f"### {label}", "", "```text", excerpt.strip(), "```", ""]

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit GGUF metadata and tensor types vs checkpoint config.json")
    parser.add_argument("--model-dir", type=Path, default=Path("models/Nemotron-Labs-Cascade-3-30B-A3B"))
    parser.add_argument("--gguf", type=Path, nargs="+", required=True, help="One or more GGUF files to audit (BF16 first)")
    parser.add_argument("--llama-commit", type=str, required=True)
    parser.add_argument("--out-md", type=Path, default=Path("docs/phase1_conversion.md"))
    parser.add_argument("--out-json", type=Path, default=Path("docs/phase1_conversion.json"))
    parser.add_argument("--quant-log", type=Path, nargs="*", default=[])
    args = parser.parse_args()

    audits = [audit_one(p, args.model_dir) for p in args.gguf]
    quant_logs = {}
    for lp in args.quant_log:
        if lp.exists():
            txt = lp.read_text(encoding="utf-8", errors="replace")
            interesting = [
                ln for ln in txt.splitlines()
                if any(k in ln.lower() for k in ("warning:", "fallback", "override", "quant size", "model size", "not divisible", "blk.0.ssm_", "blk.1.ffn_", "blk.5.attn_", "blk.6.ffn_", "token_embd", "output.weight"))
            ]
            quant_logs[lp.name] = "\n".join(interesting[:60])

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"llama_commit": args.llama_commit, "audits": audits}, indent=2) + "\n")
    args.out_md.write_text(render_markdown(audits, args.llama_commit, quant_logs))

    any_fail = False
    for a in audits:
        print(f"[audit] {Path(a['path']).name}: {a['verdict']} | critical_failures={len(a['critical_failures'])} | info_diffs={len(a['info_diffs'])} | size={fmt_gib(a['file_bytes'])}")
        for cf in a["critical_failures"]:
            print(f"  CRITICAL FAIL: {cf['field']} ({cf['gguf_key']}): expected={cf['expected']!r} actual={cf['actual']!r}")
            any_fail = True
        for idf in a["info_diffs"]:
            print(f"  INFO DIFF: {idf['field']} ({idf['gguf_key']}): expected={idf['expected']!r} actual={idf['actual']!r} -- {idf['note']}")
    print(f"Wrote {args.out_md} and {args.out_json}")
    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
