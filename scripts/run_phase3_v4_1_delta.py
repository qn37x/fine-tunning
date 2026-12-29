#!/usr/bin/env python3
"""Phase 3 (v4.1) Delta Generation Orchestrator for local `agy` CLI execution.

Generates ONLY the missing volume needed on top of the sanitized 505-row v4.1 core
to reach frontier-lab scale for Qwen3.5-2B/4B on-device LoRA:
  - Stage-1 Text delta: +960 rows (target total ~1,410 text rows)
      * Rebalances strategist (20%) & warm (20%) with calendar/weather/workspace tools
      * Adds create_action_plan with 4-6 tasks + low priority coverage
      * Adds noisy iOS voice-dictation (STT) & multi-turn change-of-mind rows
      * Expands valid (+100) and test_ood (+100) for statistically tight evals
  - Stage-2 VLM delta:  +240 rows (target total ~293 VLM rows)
      * Mixes real iPhone camera photos (--real-media-dir) + photographic degradations
      * Adds >=15% visual negative/ambiguous cases (blurry, glare, irrelevant, injection)

Every generated row is validated inline by `scripts/qa_gate_v4.py` before being accepted.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from qa_gate_v4 import check_v4_1_record  # noqa: E402

# Target delta jobs (total: +960 text, +240 VLM)
TEXT_DELTA_RECIPES: list[dict[str, Any]] = [
    # Rebalance strategist & 4-6 task action plans (240 rows)
    {"name": "d01_strategist_plans_4to6_train", "scenario": "action_plan_low_priority", "split": "train", "count": 120, "lang": "both"},
    {"name": "d02_strategist_clarify_err_train", "scenario": "strategist_clarify_or_error", "split": "train", "count": 80, "lang": "both"},
    {"name": "d03_strategist_eval", "scenario": "action_plan_low_priority", "split": "valid", "count": 20, "lang": "both"},
    {"name": "d04_strategist_ood", "scenario": "strategist_clarify_or_error", "split": "test_ood", "count": 20, "lang": "both"},
    # Rebalance warm companion (actionable + venting) (220 rows)
    {"name": "d05_warm_actionable_train", "scenario": "warm_actionable_tool_call", "split": "train", "count": 120, "lang": "both"},
    {"name": "d06_warm_venting_oos_train", "scenario": "out_of_scope_no_tool", "split": "train", "count": 60, "lang": "both"},
    {"name": "d07_warm_eval", "scenario": "warm_actionable_tool_call", "split": "valid", "count": 20, "lang": "both"},
    {"name": "d08_warm_ood", "scenario": "warm_actionable_tool_call", "split": "test_ood", "count": 20, "lang": "both"},
    # Rare workspace ops + multi-turn + calendar/weather edge cases (300 rows)
    {"name": "d09_ws_rare_ops_train", "scenario": "ws_rare_ops", "split": "train", "count": 120, "lang": "both"},
    {"name": "d10_cal_sched_conflicts_train", "scenario": "calendar_scheduling", "split": "train", "count": 100, "lang": "both"},
    {"name": "d11_ws_cal_eval", "scenario": "ws_rare_ops", "split": "valid", "count": 40, "lang": "both"},
    {"name": "d12_ws_cal_ood", "scenario": "calendar_mutations", "split": "test_ood", "count": 40, "lang": "both"},
    # Negatives, tool errors, cross-language & noisy iOS STT (200 rows)
    {"name": "d13_tool_error_recovery_train", "scenario": "tool_error_recovery", "split": "train", "count": 80, "lang": "both"},
    {"name": "d14_cross_lang_stt_train", "scenario": "cross_language", "split": "train", "count": 80, "lang": "both"},
    {"name": "d15_negatives_eval", "scenario": "tool_error_recovery", "split": "valid", "count": 20, "lang": "both"},
    {"name": "d16_negatives_ood", "scenario": "cross_language", "split": "test_ood", "count": 20, "lang": "both"},
]

VLM_DELTA_RECIPES: list[dict[str, Any]] = [
    {"name": "v01_vlm_real_and_degraded_train", "split": "train", "synthetic_count": 120, "batch_demo_count": 20},
    {"name": "v02_vlm_blurry_and_negatives_train", "split": "train", "synthetic_count": 40, "batch_demo_count": 0},
    {"name": "v03_vlm_eval", "split": "valid", "synthetic_count": 25, "batch_demo_count": 5},
    {"name": "v04_vlm_ood", "split": "test_ood", "synthetic_count": 25, "batch_demo_count": 5},
]


def run_text_job(job: dict[str, Any], out_base: Path, model: str, dry_run: bool) -> dict[str, Any]:
    job_dir = out_base / job["name"]
    job_dir.mkdir(parents=True, exist_ok=True)
    split_arg = "test" if job["split"] == "test_ood" else job["split"]
    cmd = [
        sys.executable, "-m", "dataset_gen", "generate",
        "--scenario", job["scenario"],
        "--count", str(job["count"]),
        "--lang", job["lang"],
        "--brand", "livii",
        "--model", model,
        "--split", split_arg,
        "--output-dir", str(job_dir),
    ]
    if split_arg == "test":
        cmd.append("--allow-test")
    if dry_run:
        cmd.append("--dry-run")

    print(f"[TEXT] {job['name']} ({job['count']} rows, split={job['split']})...")
    res = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
    if res.returncode != 0:
        return {"name": job["name"], "status": "failed", "stderr": res.stderr[-400:]}

    if dry_run:
        return {"name": job["name"], "status": "dry_run_ok"}

    # Inline QA Gate quarantine: filter out any row failing v4.1 strict rules
    jsonl = job_dir / "text_examples.jsonl"
    kept, rejected = [], []
    if jsonl.exists():
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("target_split") == "test":
                obj["target_split"] = "test_ood"
            errs = check_v4_1_record(obj, is_export=False)
            if errs:
                rejected.append({"errors": errs, "raw": obj})
            else:
                kept.append(obj)
        jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in kept) + ("\n" if kept else ""), encoding="utf-8")
        if rejected:
            (job_dir / "qa_gate_rejected.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in rejected) + "\n", encoding="utf-8"
            )
    return {"name": job["name"], "status": "ok", "kept": len(kept), "rejected": len(rejected)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 v4.1 delta generation with inline QA gate.")
    parser.add_argument("--model", default="gemini-4-neon-high")
    parser.add_argument("--output-dir", type=Path, default=REPO / "generated/v4_1/delta")
    parser.add_argument("--dry-run", action="store_true", help="Preview prompts/schemas without calling agy.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"model": args.model, "dry_run": args.dry_run, "text_jobs": [], "vlm_plan": VLM_DELTA_RECIPES}

    for job in TEXT_DELTA_RECIPES:
        summary["text_jobs"].append(run_text_job(job, args.output_dir, args.model, args.dry_run))

    report_path = args.output_dir / "phase3_delta_report.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved delta report -> {report_path}")
    print("Next: run `python3 scripts/sanitize_and_export_v4_1.py` followed by `python3 scripts/qa_gate_v4.py`.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
