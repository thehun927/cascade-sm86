#!/usr/bin/env python3
"""Build and freeze tests/golden_prompts.json with exact Cascade-3 token IDs.

Uses the checkpoint's local tokenizer and chat_template.jinja so Phases 0, 1,
and 2 all feed identical input_ids. Generation lengths (max_new_tokens) are
initialized as placeholders and finalized per Amendment A2 after the 16-token
CPU/mmap smoke benchmark.
"""

from __future__ import annotations

import json
from pathlib import Path
from transformers import AutoTokenizer


def make_haystack(target_chunks: int, needles: list[tuple[int, str]]) -> str:
    """Deterministic technical log haystack with needles inserted at specific paragraph indices."""
    needle_map = dict(needles)
    paragraphs = []
    for i in range(target_chunks):
        if i in needle_map:
            paragraphs.append(needle_map[i])
        else:
            paragraphs.append(
                f"[LOG-{i:04d}] Subsystem telemetry sweep completed on node rack-{(i % 12) + 1:02d}, "
                f"sensor group {(i * 7) % 19:02d}: thermal margin nominal at {38 + (i % 9)}.{(i * 3) % 10}C, "
                f"PCIe link gen4 x16 CRC errors 0, NVMe queue depth {4 + (i % 16)}, "
                f"ring buffer occupancy {12 + (i * 5) % 70}%, heartbeat drift {i % 4}us."
            )
    return "\n".join(paragraphs)


def main() -> None:
    model_dir = Path("models/Nemotron-Labs-Cascade-3-30B-A3B")
    tok = AutoTokenizer.from_pretrained(model_dir)

    tool_spec = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a line range from a local file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative path to file."},
                        "start_line": {"type": "integer", "description": "1-based starting line."},
                        "end_line": {"type": "integer", "description": "1-based ending line."},
                    },
                    "required": ["path", "start_line", "end_line"],
                },
            },
        }
    ]

    long_2k_text = make_haystack(
        34,
        [
            (
                12,
                "[LOG-0012] AUDIT RECORD: The emergency override passphrase for sector-7 is "
                "'COBALT-MERIDIAN-4917' and the assigned custodian is Dr. Elena Vance.",
            )
        ],
    )
    long_8k_text = make_haystack(
        138,
        [
            (
                28,
                "[LOG-0028] CALIBRATION CHECKPOINT ALPHA: Primary mirror serial number is "
                "'NMX-8842-K' with baseline offset +0.0173 rad.",
            ),
            (
                104,
                "[LOG-0104] CALIBRATION CHECKPOINT BETA: Secondary relay verification code is "
                "'QUARTZ-FALCON-309' scheduled for maintenance window 04:15 UTC.",
            ),
        ],
    )

    raw_specs = [
        # --- Category A: Raw untemplated completions (3) ---
        {
            "id": "raw_01_micro",
            "category": "raw",
            "mode": "raw",
            "add_special_tokens": True,
            "is_micro_oracle": True,
            "text": "The capital of France is",
            "notes": "Short raw completion; also used for Phase 0 16-token smoke test and Phase 2 per-layer intermediate oracle.",
        },
        {
            "id": "raw_02_code_cont",
            "category": "raw",
            "mode": "raw",
            "add_special_tokens": True,
            "text": (
                "def binary_search(arr: list[int], target: int) -> int:\n"
                "    lo, hi = 0, len(arr) - 1\n"
                "    while lo <= hi:\n"
            ),
            "notes": "Raw Python code continuation without chat template.",
        },
        {
            "id": "raw_03_mamba_multichunk",
            "category": "raw",
            "mode": "raw",
            "add_special_tokens": True,
            "text": (
                "In hybrid state-space and transformer language models, Mamba-2 layers maintain a fixed-size "
                "recurrent state across arbitrary sequence lengths while grouped-query attention layers provide "
                "direct content-based retrieval across tokens. During prefill, the selective scan is factored into "
                "chunks of 128 tokens so that intra-chunk interactions can be computed via dense matrix multiplications "
                "and inter-chunk state transitions propagate across chunk boundaries in float32 precision. "
                "Unlike standard transformers, Nemotron-H omits rotary positional embeddings in its attention blocks "
                "and relies on the causal convolution and selective state decay of the Mamba-2 mixers to encode token "
                "order. Each Mixture-of-Experts layer routes every token through a sigmoid gating network with an "
                "auxiliary-free load-balancing bias, selecting the top six of one hundred twenty-eight non-gated "
                "squared-ReLU experts alongside a permanently active shared expert. When deploying such a model on "
                "memory-constrained desktop GPUs with large pinned host memory and fast PCIe links, the primary "
                "bottleneck during batch-one decoding is"
            ),
            "notes": "Multi-chunk (>128 tokens) raw technical continuation; stresses Mamba-2 chunk-boundary handoff and perplexity.",
        },
        # --- Category B: Chat & Reasoning (5) ---
        {
            "id": "chat_01_instruct_short",
            "category": "chat",
            "mode": "chat",
            "enable_thinking": False,
            "messages": [
                {"role": "system", "content": "You are a concise, accurate technical assistant."},
                {"role": "user", "content": "List the three primary differences between TCP and UDP in three short bullet points."},
            ],
            "notes": "Instruct mode (enable_thinking=False); should terminate cleanly on EOS=11.",
        },
        {
            "id": "chat_02_think_logic",
            "category": "chat",
            "mode": "chat",
            "enable_thinking": True,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        "Three boxes are labeled Apples, Oranges, and Mixed. Every label is wrong. "
                        "You may pick one fruit from one box without looking inside. "
                        "Which box do you pick from, and how do you relabel all three?"
                    ),
                },
            ],
            "notes": "Thinking mode (enable_thinking=True); tests <think>...</think> reasoning block.",
        },
        {
            "id": "chat_03_multiturn_instruct",
            "category": "chat",
            "mode": "chat",
            "enable_thinking": False,
            "messages": [
                {"role": "system", "content": "You are a precise assistant."},
                {"role": "user", "content": "Remember three numbers: alpha=17, beta=42, gamma=9."},
                {"role": "assistant", "content": "Noted: alpha=17, beta=42, gamma=9."},
                {"role": "user", "content": "Compute (alpha * gamma) - beta and state only the steps and final integer."},
            ],
            "notes": "Multi-turn ChatML with empty-think history handling.",
        },
        {
            "id": "chat_04_json_structured",
            "category": "chat",
            "mode": "chat",
            "enable_thinking": False,
            "messages": [
                {"role": "system", "content": "Respond with valid minified JSON only, no markdown fences."},
                {
                    "role": "user",
                    "content": (
                        "Extract fields {hostname, gpu, vram_gb, pcie_gen} from: "
                        "'Workstation KING runs an RTX 3070 with 8 GB VRAM over PCIe Gen 4 x16.'"
                    ),
                },
            ],
            "notes": "Structured JSON output; tests clean EOS termination.",
        },
        {
            "id": "chat_05_tool_call",
            "category": "chat",
            "mode": "chat",
            "enable_thinking": False,
            "tools": tool_spec,
            "messages": [
                {"role": "system", "content": "You are a coding agent. Use the provided tools when asked to inspect files."},
                {"role": "user", "content": "Read lines 1 through 40 of docs/TEST_PLAN.md."},
            ],
            "notes": "Exercises Cascade-3 tool-call template (<tool_call><function=...>).",
        },
        # --- Category C: Code & SWE (4) ---
        {
            "id": "code_01_python_bugfix",
            "category": "code",
            "mode": "chat",
            "enable_thinking": False,
            "messages": [
                {"role": "system", "content": "You are an expert Python engineer."},
                {
                    "role": "user",
                    "content": (
                        "Identify both bugs in this function and provide the corrected version:\n"
                        "```python\n"
                        "def collect_unique(items, seen=[]):\n"
                        "    out = []\n"
                        "    for i in range(1, len(items)):\n"
                        "        if items[i] not in seen:\n"
                        "            seen.append(items[i])\n"
                        "            out.append(items[i])\n"
                        "    return out\n"
                        "```"
                    ),
                },
            ],
            "notes": "Python bug diagnosis + fix.",
        },
        {
            "id": "code_02_cuda_sm86",
            "category": "code",
            "mode": "chat",
            "enable_thinking": False,
            "messages": [
                {"role": "system", "content": "You are a CUDA C++ kernel engineer targeting sm_86."},
                {
                    "role": "user",
                    "content": (
                        "Write a concise __device__ inline float warp_reduce_sum(float val) function "
                        "using __shfl_down_sync for a full 32-thread warp."
                    ),
                },
            ],
            "notes": "Domain-relevant CUDA sm_86 snippet.",
        },
        {
            "id": "code_03_git_diff",
            "category": "code",
            "mode": "chat",
            "enable_thinking": False,
            "messages": [
                {"role": "system", "content": "Output a minimal unified diff only."},
                {
                    "role": "user",
                    "content": (
                        "Fix the file descriptor leak on error in buffer.c:\n"
                        "```c\n"
                        "int read_header(const char *path, char *buf, size_t n) {\n"
                        "    int fd = open(path, O_RDONLY);\n"
                        "    if (fd < 0) return -1;\n"
                        "    ssize_t r = read(fd, buf, n);\n"
                        "    if (r != (ssize_t)n) return -1;\n"
                        "    close(fd);\n"
                        "    return 0;\n"
                        "}\n"
                        "```"
                    ),
                },
            ],
            "notes": "SWE unified diff generation.",
        },
        {
            "id": "code_04_think_algo",
            "category": "code",
            "mode": "chat",
            "enable_thinking": True,
            "messages": [
                {"role": "system", "content": "You are a senior systems programmer."},
                {
                    "role": "user",
                    "content": "Explain the data structures needed for an O(1) get/put LRU cache and why a singly linked list is insufficient.",
                },
            ],
            "notes": "Thinking mode technical explanation.",
        },
        # --- Category D: Terminal & Shell (3) ---
        {
            "id": "term_01_systemd_debug",
            "category": "terminal",
            "mode": "chat",
            "enable_thinking": False,
            "messages": [
                {"role": "system", "content": "You are a Linux systems administrator. Be direct and practical."},
                {
                    "role": "user",
                    "content": (
                        "A systemd unit fails with:\n"
                        "status=203/EXEC (Failed at step EXEC spawning /opt/app/run.sh: Permission denied)\n"
                        "Give the 3 most likely root causes and the exact commands to verify each."
                    ),
                },
            ],
            "notes": "Terminal-Bench style systemd troubleshooting.",
        },
        {
            "id": "term_02_bash_pipeline",
            "category": "terminal",
            "mode": "chat",
            "enable_thinking": False,
            "messages": [
                {"role": "system", "content": "Respond with a single bash command and a one-sentence explanation."},
                {
                    "role": "user",
                    "content": "Find the 10 largest regular files under the current directory, excluding .git, printing human-readable sizes.",
                },
            ],
            "notes": "Concise shell pipeline.",
        },
        {
            "id": "term_03_git_recovery",
            "category": "terminal",
            "mode": "chat",
            "enable_thinking": False,
            "messages": [
                {"role": "system", "content": "You are a git expert. Give exact commands."},
                {
                    "role": "user",
                    "content": (
                        "I committed work while in detached HEAD state, then checked out main and lost track of the commit hash. "
                        "How do I find that commit and attach a new branch named 'rescue' to it?"
                    ),
                },
            ],
            "notes": "Terminal git reflog recovery.",
        },
        # --- Category E: State Tracking & Arithmetic (3) ---
        {
            "id": "state_01_registers",
            "category": "state",
            "mode": "chat",
            "enable_thinking": False,
            "messages": [
                {"role": "system", "content": "Trace the instructions accurately and report the final values of R0, R1, R2, R3."},
                {
                    "role": "user",
                    "content": (
                        "Start: R0=3, R1=5, R2=0, R3=10\n"
                        "1. R2 = R0 + R1\n"
                        "2. R3 = R3 - R0\n"
                        "3. R0 = R2 * 2\n"
                        "4. R1 = R1 + R3\n"
                        "5. SWAP(R0, R1)\n"
                        "6. R2 = R0 - R1\n"
                        "7. R3 = R3 + R2\n"
                        "What are the final values of R0, R1, R2, R3?"
                    ),
                },
            ],
            "notes": "Deterministic register trace; sensitive to routing/SSM numerical fidelity.",
        },
        {
            "id": "state_02_arithmetic_think",
            "category": "state",
            "mode": "chat",
            "enable_thinking": True,
            "messages": [
                {"role": "system", "content": "Solve carefully and give the exact final number."},
                {
                    "role": "user",
                    "content": (
                        "A GPU transfers 138 experts per token. Each expert is 5,627,904 bytes. "
                        "How many total bytes are transferred per token, and if a VRAM cache achieves a 50% hit rate, "
                        "how many bytes cross PCIe per token?"
                    ),
                },
            ],
            "notes": "Thinking-mode exact arithmetic.",
        },
        {
            "id": "state_03_kv_mutations",
            "category": "state",
            "mode": "chat",
            "enable_thinking": False,
            "messages": [
                {"role": "system", "content": "Apply each operation in order and output the final dictionary as JSON."},
                {
                    "role": "user",
                    "content": (
                        "Initial: {}\n"
                        "SET a=4\nSET b=9\nSET c=2\nINC a BY 3\nSET d=a+b\n"
                        "DEL c\nDEC b BY 5\nSET e=d*2\nDEC e BY a\n"
                        "Final dictionary?"
                    ),
                },
            ],
            "notes": "Sequential key-value state mutation tracking.",
        },
        # --- Category F: Long-Context Needle Retrieval (2) ---
        {
            "id": "long_01_needle_2k",
            "category": "long_context",
            "mode": "chat",
            "enable_thinking": False,
            "messages": [
                {"role": "system", "content": "Answer strictly from the provided telemetry log. Be concise."},
                {
                    "role": "user",
                    "content": (
                        f"Telemetry log:\n{long_2k_text}\n\n"
                        "Question: What is the emergency override passphrase for sector-7, and who is the assigned custodian?"
                    ),
                },
            ],
            "notes": "~2k-token needle retrieval across ~16 Mamba-2 chunks and 6 NoPE attention layers.",
        },
        {
            "id": "long_02_needle_8k",
            "category": "long_context",
            "mode": "chat",
            "enable_thinking": False,
            "messages": [
                {"role": "system", "content": "Answer strictly from the provided telemetry log. Be concise."},
                {
                    "role": "user",
                    "content": (
                        f"Telemetry log:\n{long_8k_text}\n\n"
                        "Question: Report (1) the primary mirror serial number and baseline offset, and "
                        "(2) the secondary relay verification code and maintenance window."
                    ),
                },
            ],
            "notes": "~8k-token dual-needle retrieval across ~64 Mamba-2 chunks and 6 NoPE attention layers.",
        },
    ]

    # Finalized per Amendment A2 after measuring CPU/mmap BF16 latency on KING:
    # warm decode = 3.58-4.21 tok/s (0.21-0.23 s/tok), warm prefill @ 2.5k = 83.7 tok/s.
    # - 512 tok on 8 flagship prompts across all categories (direct Gate 2 512-token bar)
    # - 256 tok on 10 concise/structured prompts (most terminate earlier on EOS=11)
    # - 128 tok on 2 long-context needle retrieval prompts (short exact answers)
    max_new_by_id = {
        "raw_01_micro": 256,
        "raw_02_code_cont": 512,
        "raw_03_mamba_multichunk": 512,
        "chat_01_instruct_short": 256,
        "chat_02_think_logic": 512,
        "chat_03_multiturn_instruct": 256,
        "chat_04_json_structured": 256,
        "chat_05_tool_call": 256,
        "code_01_python_bugfix": 512,
        "code_02_cuda_sm86": 256,
        "code_03_git_diff": 256,
        "code_04_think_algo": 512,
        "term_01_systemd_debug": 512,
        "term_02_bash_pipeline": 256,
        "term_03_git_recovery": 256,
        "state_01_registers": 512,
        "state_02_arithmetic_think": 512,
        "state_03_kv_mutations": 256,
        "long_01_needle_2k": 128,
        "long_02_needle_8k": 128,
    }

    prompts = []
    for spec in raw_specs:
        entry = dict(spec)
        if spec["mode"] == "raw":
            rendered = spec["text"]
            input_ids = tok.encode(rendered, add_special_tokens=spec.get("add_special_tokens", True))
        else:
            kwargs = {
                "tokenize": False,
                "add_generation_prompt": True,
                "enable_thinking": spec.get("enable_thinking", True),
            }
            if "tools" in spec:
                kwargs["tools"] = spec["tools"]
            rendered = tok.apply_chat_template(spec["messages"], **kwargs)
            # Match apply_chat_template(tokenize=True): do NOT prepend extra BOS
            input_ids = tok.encode(rendered, add_special_tokens=False)
            # Sanity verify against apply_chat_template(tokenize=True)
            check_kwargs = dict(kwargs)
            check_kwargs["tokenize"] = True
            tok_out = tok.apply_chat_template(spec["messages"], **check_kwargs)
            check_ids = list(tok_out["input_ids"]) if not isinstance(tok_out, list) else list(tok_out)
            assert input_ids == check_ids, f"Tokenization mismatch on {spec['id']}: {len(input_ids)} vs {len(check_ids)}"

        entry["rendered_prompt"] = rendered
        entry["input_ids"] = input_ids
        entry["prompt_tokens"] = len(input_ids)
        entry["max_new_tokens"] = max_new_by_id[spec["id"]]
        prompts.append(entry)

    out_path = Path("tests/golden_prompts.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "model_id": "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
        "model_revision": "69f8b672dd1512d2c3025183798d2276ef400c52",
        "eos_token_ids": [11, 2],
        "primary_eos_token_id": 11,
        "bos_token_id": 1,
        "pad_token_id": 0,
        "amendment_a2_rationale": (
            "Measured CPU/mmap BF16 smoke benchmark on KING (Ryzen 7 7800X3D, threads=8): "
            "warm decode 3.58-4.21 tok/s (0.21-0.23 s/tok median), warm 2.5k prefill 83.7 tok/s. "
            "Assigned max_new_tokens=512 to 8 flagship prompts across all categories (direct Gate 2 512-token coverage), "
            "256 to 10 concise/structured prompts (most terminate earlier on EOS=11), and 128 to 2 long-context needle prompts "
            "(estimated full-suite wall clock ~12-18 min, worst-case cap ~29 min)."
        ),
        "notes": (
            "Frozen 20-prompt golden suite for Phase 0/1/2 correctness validation. "
            "Exact input_ids and max_new_tokens are frozen so tokenizer differences cannot confound kernel validation."
        ),
        "prompts": prompts,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {out_path} with {len(prompts)} prompts (total max_new_tokens cap={sum(p['max_new_tokens'] for p in prompts)}):")
    for p in prompts:
        print(f"  {p['id']:28s} cat={p['category']:12s} mode={p['mode']:4s} prompt_tok={p['prompt_tokens']:5d} max_new={p['max_new_tokens']:3d}")


if __name__ == "__main__":
    main()
