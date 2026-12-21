# Development — how Sluice was built

Sluice was developed in December 2026 by **Attila Gyurovszky** (project
owner: design decisions, gate rulings, hardware) with AI assistance
throughout:

- **Mabel** — the coordinating/reviewing agent: work orders, steering,
  verification of results against artifacts, and gate ruling packets.
- **The build seat** — the implementing coding agent (a Gemini coding
  model — "Neon" — driven first through OpenCode and later through the
  Antigravity CLI).
- **Carbon** — an independent review model: design reviews
  (`docs/phase3_step6_optimization_plan.md`,
  `docs/phase3_step6c_redesign.md`), gate escalation reviews (Phase 0,
  Gate 2, Tinker Slice B), and predicted performance bands that the
  implementation was then measured against.

Historical documents in `docs/` (status logs, gate reviews, ruling
packets) retain these names as authorship and workflow records; file
names such as `docs/CARBON_PHASE0_REVIEW.md` and
`tools/run_carbon_traces.py` are unchanged. Where a name appears without
explanation, this page is the key.

## Names

- **Sluice** — the engine (canonical name).
- **Cascade-Mabel** — the project name used during development
  (December 2026); it survives in historical documents and in the
  serving model id `cascade-3`.
- **cascade-sm86** — the repository / directory name (`sm_86` is the
  RTX 3070's CUDA compute capability).
- **KING** — the development machine (RTX 3070, Ryzen 7 7800X3D).

## Evidence labels

Claims in the design and benchmark documents are tagged:

- **`[measured]`** — directly recorded on the development machine in a
  committed artifact or a live run.
- **`[derived]`** — computed from measured values.
- **`[estimated]`** — projected, not yet measured.

## The camouflage rule

Gate correctness checks compare the quantized engine **directly against
the frozen BF16 baseline** (`tests/bf16_baseline/`), never against a
weaker intermediate oracle — so quantization error cannot hide behind a
reference that shares it. In the historical documents this is "Carbon's
Camouflage Rule", after the reviewer who imposed it.

## Scratch directories

Benchmark and test scripts read and write prompts and raw run outputs
under a scratch tree: `$SLUICE_WORK_DIR` (default `<repo>/work/`), with
`$SLUICE_BENCH_PROMPTS_DIR` (default `work/phase3_bench_prompts`) and
`$SLUICE_PHASE1_PROMPTS_DIR` (default `work/phase1_bench_prompts`) for
the prompt corpora produced by `bench/run_phase1_baseline.py` and
`bench/prepare_bench_prompts.py`. Committed JSON result files still
record the scratch paths of the original runs; they are historical run
records and are left as written.

## GPU windows

Benchmarks were run in declared "GPU windows" on the development
machine: the machine's other GPU tenants (a voice service, `mabel-voice`,
and ComfyUI) were stopped, and `nvidia-smi` state was logged before and
after each run. Status documents record those window checks verbatim.
