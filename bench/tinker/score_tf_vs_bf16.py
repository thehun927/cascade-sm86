#!/usr/bin/env python3
"""Score any --eval-teacher-forced raw output directory directly vs frozen tests/bf16_baseline/."""
import json
import math
import sys
from pathlib import Path
import numpy as np


def cosine(a, b) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    d = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / d) if d > 0.0 else 1.0


def score_dir(cand_dir: Path, base_dir: Path = Path("tests/bf16_baseline")) -> dict:
    manifest = json.loads((base_dir / "manifest.json").read_text())
    tot_steps = tot_matches = tot_nf = 0
    all_tf_cos = []
    s0_t5 = []
    s0_t64 = []
    bf16_nll_sum = cand_nll_sum = 0.0
    ppl_toks = 0
    per_prompt = []

    for f_entry in manifest["files"]:
        pid = f_entry["id"]
        bdoc = json.loads((base_dir / f"{pid}.json").read_text())
        cand = json.loads((cand_dir / f"{pid}_tf.json").read_text())
        tf_b = bdoc["teacher_forced"]
        ar_b = bdoc["autoregressive"]

        bf16_argmax = tf_b["bf16_argmax_ids"]
        cand_argmax = cand["cand_argmax_ids"]
        n_steps = len(bf16_argmax)
        matches = sum(1 for a, b in zip(bf16_argmax, cand_argmax) if a == b)
        assert matches == int(cand["matches"])
        tot_steps += n_steps
        tot_matches += matches
        tot_nf += int(cand["non_finite_logits"])

        p_cos = [cosine(vb, vi) for vb, vi in zip(tf_b["bf16_logits_at_probe_top5"], cand["got_logits_at_ref_top5"])]
        all_tf_cos.extend(p_cos)

        b64 = ar_b["prompt_last_top64"]["logits"]
        q64 = cand["got_logits_at_bf16_step0_top64"]
        c5 = cosine(b64[:5], q64[:5])
        c64 = cosine(b64, q64)
        s0_t5.append(c5)
        s0_t64.append(c64)

        if ar_b["prompt_ppl"] is not None and cand["prompt_ppl"] is not None:
            w = int(bdoc["prompt_tokens"]) - 1
            bf16_nll_sum += ar_b["prompt_mean_nll"] * w
            cand_nll_sum += cand["prompt_mean_nll"] * w
            ppl_toks += w

        per_prompt.append({
            "id": pid,
            "matches": matches,
            "steps": n_steps,
            "step0_top5_cos": round(c5, 8),
            "step0_top64_cos": round(c64, 8),
            "tf_top5_cos_mean": round(float(np.mean(p_cos)), 8),
            "tf_top5_cos_min": round(float(np.min(p_cos)), 8),
            "ppl": cand["prompt_ppl"],
            "bf16_ppl": ar_b["prompt_ppl"],
        })

    cos_arr = np.asarray(all_tf_cos, dtype=np.float64)
    bf16_ppl = math.exp(bf16_nll_sum / ppl_toks)
    cand_ppl = math.exp(cand_nll_sum / ppl_toks)
    dppl = (cand_ppl - bf16_ppl) / bf16_ppl * 100.0
    summary = {
        "cand_dir": str(cand_dir),
        "total_tf_steps": tot_steps,
        "tf_matches": tot_matches,
        "tf_match_pct": round(100.0 * tot_matches / tot_steps, 4),
        "non_finite_logits": tot_nf,
        "tf_top5_cos_mean": round(float(np.mean(cos_arr)), 6),
        "tf_top5_cos_p01": round(float(np.quantile(cos_arr, 0.01)), 6),
        "step0_top5_cos_mean": round(float(np.mean(s0_t5)), 6),
        "step0_top64_cos_mean": round(float(np.mean(s0_t64)), 6),
        "corpus_bf16_ppl": round(bf16_ppl, 6),
        "corpus_cand_ppl": round(cand_ppl, 6),
        "corpus_ppl_delta_pct": round(dppl, 4),
    }
    checks = {
        "non_finite_zero": tot_nf == 0,
        "tf_match_ge_95pct": (100.0 * tot_matches / tot_steps) >= 95.0,
        "tf_top5_cos_mean_ge_09990": float(np.mean(cos_arr)) >= 0.9990,
        "tf_top5_cos_p01_ge_09940": float(np.quantile(cos_arr, 0.01)) >= 0.9940,
        "step0_top5_cos_mean_ge_09995": float(np.mean(s0_t5)) >= 0.9995,
        "step0_top64_cos_mean_ge_09985": float(np.mean(s0_t64)) >= 0.9985,
        "corpus_ppl_abs_delta_le_1pct": abs(dppl) <= 1.0,
    }
    return {"summary": summary, "checks": checks, "all_pass": all(checks.values()), "per_prompt": per_prompt}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: score_tf_vs_bf16.py <raw_tf_dir> [out.json]", file=sys.stderr)
        sys.exit(2)
    res = score_dir(Path(sys.argv[1]))
    s = res["summary"]
    print(f"[{s['cand_dir']}] TF={s['tf_matches']}/{s['total_tf_steps']} ({s['tf_match_pct']:.2f}%) | nan={s['non_finite_logits']} | "
          f"tf_cos={s['tf_top5_cos_mean']:.6f} (p01={s['tf_top5_cos_p01']:.6f}) | "
          f"s0_cos={s['step0_top5_cos_mean']:.6f}/{s['step0_top64_cos_mean']:.6f} | "
          f"PPL={s['corpus_cand_ppl']:.6f} ({s['corpus_ppl_delta_pct']:+.4f}%) | "
          f"{sum(res['checks'].values())}/7 {'PASS' if res['all_pass'] else 'FAIL'}")
    for k, v in res["checks"].items():
        if not v:
            print(f"  FAIL: {k}")
    if len(sys.argv) >= 3:
        Path(sys.argv[2]).write_text(json.dumps(res, indent=2) + "\n")
