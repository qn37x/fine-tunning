#!/usr/bin/env python3
"""Resumable Phase 2 orchestrator for generating the full frontier-grade Livii v4 dataset on CachyOS.

Runs `python3 -m dataset_gen generate` and `generate-media` across the full v4 quota matrix
(train >= 2,500, valid >= 300, test_ood >= 300), then runs `scripts/assemble_v4.py` and writes
`generated/v4/v4_audit_report.md`.

Usage:
  python3 scripts/run_phase2_v4.py --dry-run
  python3 scripts/run_phase2_v4.py --model gemini-4-neon-high
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

# (batch_name, scenario, split, count_per_run, runs, lang)
TEXT_QUOTA_PLAN: list[tuple[str, str, str, int, int, str]] = [
    # Core single-turn & scheduling (diverse dates/tz/durations, zero call_ORB)
    ("t_dynamic_dates", "dynamic_dates", "train", 25, 18, "both"),           # ~450
    ("t_action_plan_prio", "action_plan_low_priority", "train", 25, 16, "both"),  # ~400
    ("t_ws_rare_ops", "ws_rare_ops", "train", 20, 20, "both"),               # ~400 (>=40 per rare op)
    ("t_avoid_dup", "avoid_duplicate_existing_task", "train", 20, 12, "both"),    # ~240
    ("t_sched_conflict", "schedule_conflict_no_fit", "train", 20, 12, "both"),    # ~240
    ("t_out_of_scope", "out_of_scope_no_tool", "train", 20, 14, "both"),     # ~280
    # Break persona->tool shortcuts
    ("t_strat_clarify", "strategist_clarify_or_error", "train", 20, 8, "both"),   # ~160 (15-20% strategist no-plan)
    ("t_warm_tools", "warm_actionable_tool_call", "train", 20, 8, "both"),        # ~160 (20-25% warm actionable)
    # Cross-language & tool error recovery
    ("t_cross_lang", "cross_language", "train", 20, 12, "both"),             # ~240 (5-8%)
    ("t_tool_errors", "tool_error_recovery", "train", 20, 10, "both"),       # ~200
    # Validation split (>= 300 stratified)
    ("v_dynamic_dates", "dynamic_dates", "valid", 20, 3, "both"),
    ("v_action_plan", "action_plan_low_priority", "valid", 20, 3, "both"),
    ("v_ws_rare_ops", "ws_rare_ops", "valid", 20, 3, "both"),
    ("v_strat_clarify", "strategist_clarify_or_error", "valid", 15, 2, "both"),
    ("v_warm_tools", "warm_actionable_tool_call", "valid", 15, 2, "both"),
    ("v_cross_lang", "cross_language", "valid", 15, 2, "both"),
    ("v_tool_errors", "tool_error_recovery", "valid", 15, 2, "both"),
    ("v_out_of_scope", "out_of_scope_no_tool", "valid", 15, 2, "both"),
    # Disjoint OOD Test split (>= 300 stratified, --allow-test)
    ("o_dynamic_dates", "dynamic_dates", "test", 20, 3, "both"),
    ("o_action_plan", "action_plan_low_priority", "test", 20, 3, "both"),
    ("o_ws_rare_ops", "ws_rare_ops", "test", 20, 3, "both"),
    ("o_avoid_dup", "avoid_duplicate_existing_task", "test", 15, 2, "both"),
    ("o_sched_conflict", "schedule_conflict_no_fit", "test", 15, 2, "both"),
    ("o_strat_clarify", "strategist_clarify_or_error", "test", 15, 2, "both"),
    ("o_warm_tools", "warm_actionable_tool_call", "test", 15, 2, "both"),
    ("o_cross_lang", "cross_language", "test", 15, 2, "both"),
    ("o_tool_errors", "tool_error_recovery", "test", 15, 2, "both"),
    ("o_out_of_scope", "out_of_scope_no_tool", "test", 15, 2, "both"),
]


def _run(cmd: list[str], *, dry_run: bool) -> None:
    print("+", " ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=True)


def write_audit_markdown(v4_dir: Path, report: dict[str, Any]) -> Path:
    counts = report["counts"]
    lines = [
        "# Livii v4 Dataset Audit Report",
        "",
        "## Split Counts",
        f"- `train_v4.jsonl`: **{counts.get('train', 0)}**",
        f"- `valid_v4.jsonl`: **{counts.get('valid', 0)}**",
        f"- `test_ood_v4.jsonl`: **{counts.get('test_ood', 0)}**",
        "",
        "## Schema & Quality Gates",
        f"- Opener cap (`<= 1%`) dropped: `{report.get('opener_cap_dropped', {})}`",
        f"- Tool errors normalized: **{report.get('tool_errors_normalized', 0)}**",
        "",
        "### Exported MLX PyArrow / Datasets Schema Checks",
    ]
    for chk in report.get("schema_checks", []):
        lines.append(
            f"- `{chk['path']}`: rows={chk['rows']}, pyarrow_ok={chk['pyarrow_ok']}, datasets_ok={chk['datasets_ok']}"
        )
    out = v4_dir / "v4_audit_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Orchestrate full Phase 2 v4 generation + assembly on CachyOS.")
    parser.add_argument("--v4-dir", default="generated/v4")
    parser.add_argument("--model", default="gemini-4-neon-high")
    parser.add_argument("--media-dir", default="", help="Optional directory of real camera photos to ingest.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--use-sentence-transformers", action="store_true")
    args = parser.parse_args()

    v4_dir = Path(args.v4_dir)
    v4_dir.mkdir(parents=True, exist_ok=True)

    for batch_name, scenario, split, count, runs, lang in TEXT_QUOTA_PLAN:
        for r in range(1, runs + 1):
            out_dir = v4_dir / f"{batch_name}_r{r:02d}"
            if (out_dir / "text_examples.jsonl").exists():
                print(f"SKIP (exists): {out_dir}")
                continue
            cmd = [
                sys.executable, "-m", "dataset_gen", "generate",
                "--scenario", scenario,
                "--count", str(count),
                "--lang", lang,
                "--brand", "livii",
                "--model", args.model,
                "--split", split,
                "--output-dir", str(out_dir),
            ]
            if split == "test":
                cmd.append("--allow-test")
            _run(cmd, dry_run=args.dry_run)

    # Multimodal batches distributed across train, valid, and test_ood
    media_jobs = [
        ("m_train_01", "train", 12, 3),
        ("m_train_02", "train", 12, 3),
        ("m_valid_01", "valid", 6, 1),
        ("m_test_01", "test", 6, 1),
    ]
    for idx, (m_name, split, synth_cnt, batch_cnt) in enumerate(media_jobs):
        out_dir = v4_dir / m_name
        if (out_dir / "media_examples.jsonl").exists():
            print(f"SKIP (exists): {out_dir}")
            continue
        cmd = [
            sys.executable, "-m", "dataset_gen", "generate-media",
            "--synthetic-count", str(synth_cnt),
            "--batch-demo-count", str(batch_cnt),
            "--scene-offset", str(idx * 5),
            "--lang", "both",
            "--brand", "livii",
            "--model", args.model,
            "--split", split,
            "--output-dir", str(out_dir),
        ]
        if args.media_dir and split == "train" and idx == 0:
            cmd.extend(["--media-dir", args.media_dir])
        if split == "test":
            cmd.append("--allow-test")
        _run(cmd, dry_run=args.dry_run)

    assemble_cmd = [sys.executable, "scripts/assemble_v4.py", "--v4-dir", str(v4_dir)]
    if args.use_sentence_transformers:
        assemble_cmd.append("--use-sentence-transformers")
    _run(assemble_cmd, dry_run=args.dry_run)

    report_json = v4_dir / "v4_assembly_report.json"
    if not args.dry_run and report_json.exists():
        report = json.loads(report_json.read_text(encoding="utf-8"))
        md = write_audit_markdown(v4_dir, report)
        print("Wrote audit report:", md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
