#pragma once

namespace cascade {

// Batch CLI greedy/sampling generation from a golden_prompts.json or tasks JSON file.
int run_generate_cli(int argc, char** argv);

// Persistent stdin/stdout JSON-lines worker wrapping CascadeEngine::generate() at fixed ctx (default 256k).
int run_serve_worker(int argc, char** argv);

// Convenience --serve entry on cascade_engine: execs .venv/bin/python3 tools/cascade_server.py --engine <self>.
int run_serve_launcher(int argc, char** argv);

// Pure-CPU (0 VRAM) unit test for RepeatCycleDetector and OpenAI frequency/presence logit penalties.
int run_test_guardrails();

} // namespace cascade
