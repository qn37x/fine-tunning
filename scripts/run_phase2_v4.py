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
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

# (batch_name, scenario, split, target_total_rows, lang)
TEXT_QUOTA_PLAN: list[tuple[str, str, str, int, str]] = [
    # Core single-turn & scheduling (diverse dates/tz/durations, zero call_ORB)
    ("t_dynamic_dates", "dynamic_dates", "train", 450, "both"),
    ("t_action_plan_prio", "action_plan_low_priority", "train", 400, "both"),
    ("t_ws_rare_ops", "ws_rare_ops", "train", 400, "both"),
    ("t_avoid_dup", "avoid_duplicate_existing_task", "train", 240, "both"),
    ("t_sched_conflict", "schedule_conflict_no_fit", "train", 240, "both"),
    ("t_out_of_scope", "out_of_scope_no_tool", "train", 280, "both"),
    # Break persona->tool shortcuts
    ("t_strat_clarify", "strategist_clarify_or_error", "train", 160, "both"),
    ("t_warm_tools", "warm_actionable_tool_call", "train", 160, "both"),
    # Cross-language & tool error recovery
    ("t_cross_lang", "cross_language", "train", 240, "both"),
    ("t_tool_errors", "tool_error_recovery", "train", 200, "both"),
    # Validation split (>= 300 stratified)
    ("v_dynamic_dates", "dynamic_dates", "valid", 60, "both"),
    ("v_action_plan", "action_plan_low_priority", "valid", 60, "both"),
    ("v_ws_rare_ops", "ws_rare_ops", "valid", 60, "both"),
    ("v_strat_clarify", "strategist_clarify_or_error", "valid", 30, "both"),
    ("v_warm_tools", "warm_actionable_tool_call", "valid", 30, "both"),
    ("v_cross_lang", "cross_language", "valid", 30, "both"),
    ("v_tool_errors", "tool_error_recovery", "valid", 30, "both"),
    ("v_out_of_scope", "out_of_scope_no_tool", "valid", 30, "both"),
    # Disjoint OOD Test split (>= 300 stratified, --allow-test)
    ("o_dynamic_dates", "dynamic_dates", "test", 60, "both"),
    ("o_action_plan", "action_plan_low_priority", "test", 60, "both"),
    ("o_ws_rare_ops", "ws_rare_ops", "test", 60, "both"),
    ("o_avoid_dup", "avoid_duplicate_existing_task", "test", 30, "both"),
    ("o_sched_conflict", "schedule_conflict_no_fit", "test", 30, "both"),
    ("o_strat_clarify", "strategist_clarify_or_error", "test", 30, "both"),
    ("o_warm_tools", "warm_actionable_tool_call", "test", 30, "both"),
    ("o_cross_lang", "cross_language", "test", 30, "both"),
    ("o_tool_errors", "tool_error_recovery", "test", 30, "both"),
    ("o_out_of_scope", "out_of_scope_no_tool", "test", 30, "both"),
]


_PRINT_LOCK = threading.Lock()


def _log(msg: str) -> None:
    with _PRINT_LOCK:
        print(msg, flush=True)


def _has_nonempty_file(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def _split_batches(total_rows: int, batch_size: int) -> list[int]:
    if total_rows <= 0:
        return []
    runs = math.ceil(total_rows / batch_size)
    base, rem = divmod(total_rows, runs)
    return [base + (1 if i < rem else 0) for i in range(runs)]


def _build_jobs(
    v4_dir: Path,
    *,
    model: str,
    media_dir: str,
    batch_size: int,
    timeout_seconds: float,
    max_retries: int,
    backend: str = "auto",
) -> tuple[list[dict[str, Any]], list[str]]:
    jobs: list[dict[str, Any]] = []
    skipped: list[str] = []

    for batch_name, scenario, split, total_rows, lang in TEXT_QUOTA_PLAN:
        counts = _split_batches(total_rows, batch_size)
        for r, count in enumerate(counts, start=1):
            name = f"{batch_name}_r{r:02d}"
            out_dir = v4_dir / name
            marker = out_dir / "text_examples.jsonl"
            if _has_nonempty_file(marker):
                skipped.append(name)
                continue
            cmd = [
                sys.executable, "-m", "dataset_gen", "generate",
                "--scenario", scenario,
                "--count", str(count),
                "--lang", lang,
                "--brand", "livii",
                "--model", model,
                "--backend", backend,
                "--split", split,
                "--timeout-seconds", str(timeout_seconds),
                "--max-retries", str(max_retries),
                "--output-dir", str(out_dir),
            ]
            if split == "test":
                cmd.append("--allow-test")
            jobs.append({"name": name, "kind": "text", "split": split, "target_rows": count, "marker": marker, "cmd": cmd})

    # Multimodal batches distributed across train, valid, and test_ood (smaller batches too)
    media_jobs = [
        ("m_train_01", "train", 6, 2),
        ("m_train_02", "train", 6, 2),
        ("m_train_03", "train", 6, 1),
        ("m_train_04", "train", 6, 1),
        ("m_valid_01", "valid", 6, 1),
        ("m_test_01", "test", 6, 1),
    ]
    for idx, (m_name, split, synth_cnt, batch_cnt) in enumerate(media_jobs):
        out_dir = v4_dir / m_name
        marker = out_dir / "media_examples.jsonl"
        if _has_nonempty_file(marker):
            skipped.append(m_name)
            continue
        cmd = [
            sys.executable, "-m", "dataset_gen", "generate-media",
            "--synthetic-count", str(synth_cnt),
            "--batch-demo-count", str(batch_cnt),
            "--scene-offset", str(idx * 4),
            "--lang", "both",
            "--brand", "livii",
            "--model", model,
            "--backend", backend,
            "--split", split,
            "--timeout-seconds", str(timeout_seconds),
            "--max-retries", str(max_retries),
            "--output-dir", str(out_dir),
        ]
        if media_dir and split == "train" and idx == 0:
            cmd.extend(["--media-dir", media_dir])
        if split == "test":
            cmd.append("--allow-test")
        jobs.append({"name": m_name, "kind": "media", "split": split, "target_rows": synth_cnt + batch_cnt, "marker": marker, "cmd": cmd})

    return jobs, skipped


def _run_job(job: dict[str, Any]) -> dict[str, Any]:
    name = job["name"]
    t0 = time.time()
    _log(f"[START] {name} (target={job['target_rows']}, split={job['split']})")
    proc = subprocess.run(job["cmd"], capture_output=True, text=True)
    elapsed = round(time.time() - t0, 1)
    marker: Path = job["marker"]
    rows = 0
    if _has_nonempty_file(marker):
        rows = sum(1 for line in marker.read_text(encoding="utf-8").splitlines() if line.strip())
    if proc.returncode == 0 and rows > 0:
        _log(f"[OK]    {name}: {rows} rows in {elapsed}s")
        return {"name": name, "status": "ok", "rows": rows, "seconds": elapsed}
    err_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
    _log(f"[FAIL]  {name}: rc={proc.returncode} rows={rows} in {elapsed}s | {err_tail.splitlines()[-1] if err_tail else 'no output'}")
    return {
        "name": name,
        "status": f"failed({proc.returncode})",
        "rows": rows,
        "seconds": elapsed,
        "err": err_tail,
    }



def _git_checkpoint_push(v4_dir: Path, label: str) -> None:
    try:
        subprocess.run(["git", "add", str(v4_dir)], check=True, capture_output=True, text=True)
        diff = subprocess.run(["git", "diff", "--cached", "--quiet"])
        if diff.returncode == 0:
            return
        subprocess.run(
            ["git", "commit", "-m", f"data(v4): checkpoint {label}"],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(["git", "push", "origin", "main"], check=True, capture_output=True, text=True)
        _log(f"[GIT]   pushed checkpoint: {label}")
    except subprocess.CalledProcessError as exc:
        _log(f"[GIT]   checkpoint push skipped/failed ({label}): {exc}")


def _save_progress(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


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
    parser.add_argument("--batch-size", type=int, default=10, help="Max target rows per text batch (smaller avoids timeouts).")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel worker threads.")
    parser.add_argument("--timeout-seconds", type=float, default=360.0, help="Per-call agy CLI timeout in seconds.")
    parser.add_argument("--max-retries", type=int, default=2, help="Retries per agy CLI call.")
    parser.add_argument("--backend", choices=["auto", "agy", "gemini-api", "vertex-ai"], default="auto", help="Generation backend (agy CLI on CachyOS or gemini-api via GEMINI_API_KEY).")
    parser.add_argument("--auto-push", action="store_true", help="Automatically git add/commit/push progress checkpoints to origin main.")
    parser.add_argument("--push-every", type=int, default=20, help="Commit and push every N completed jobs when --auto-push is enabled.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--use-sentence-transformers", action="store_true")
    args = parser.parse_args()

    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")

    v4_dir = Path(args.v4_dir)
    v4_dir.mkdir(parents=True, exist_ok=True)

    jobs, skipped = _build_jobs(
        v4_dir,
        model=args.model,
        media_dir=args.media_dir,
        batch_size=args.batch_size,
        timeout_seconds=args.timeout_seconds,
        max_retries=args.max_retries,
        backend=args.backend,
    )
    total_target = sum(j["target_rows"] for j in jobs)
    _log(
        f"Plan: {len(jobs)} jobs to run ({total_target} target rows), "
        f"{len(skipped)} skipped (already exist), batch_size={args.batch_size}, "
        f"workers={args.workers}, timeout={args.timeout_seconds}s, model={args.model}"
    )

    if args.dry_run:
        for j in jobs[:15]:
            _log("+ " + " ".join(j["cmd"]))
        if len(jobs) > 15:
            _log(f"... ({len(jobs) - 15} more jobs)")
        assemble_cmd = [sys.executable, "scripts/assemble_v4.py", "--v4-dir", str(v4_dir)]
        if args.use_sentence_transformers:
            assemble_cmd.append("--use-sentence-transformers")
        _log("+ " + " ".join(assemble_cmd))
        return 0

    progress_path = v4_dir / "phase2_progress.json"
    t0 = time.time()
    results: list[dict[str, Any]] = []
    ok_count = 0
    fail_count = 0
    total_rows = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run_job, job): job for job in jobs}
        for idx, fut in enumerate(as_completed(futures), start=1):
            res = fut.result()
            results.append(res)
            if res["status"] == "ok":
                ok_count += 1
            else:
                fail_count += 1
            total_rows += res.get("rows", 0)
            elapsed = round(time.time() - t0, 1)
            _save_progress(
                progress_path,
                {
                    "model": args.model,
                    "batch_size": args.batch_size,
                    "workers": args.workers,
                    "timeout_seconds": args.timeout_seconds,
                    "completed": idx,
                    "total_jobs": len(jobs),
                    "skipped": len(skipped),
                    "ok": ok_count,
                    "failed": fail_count,
                    "rows_generated": total_rows,
                    "elapsed_s": elapsed,
                    "jobs": results,
                },
            )
            if idx % 10 == 0 or idx == len(jobs):
                _log(
                    f"[PROGRESS] {idx}/{len(jobs)} done | ok={ok_count} fail={fail_count} "
                    f"| rows={total_rows} | elapsed={elapsed}s"
                )
            if args.auto_push and args.push_every > 0 and idx % args.push_every == 0:
                _git_checkpoint_push(v4_dir, f"{idx}/{len(jobs)} jobs ({total_rows} rows)")

    assemble_cmd = [sys.executable, "scripts/assemble_v4.py", "--v4-dir", str(v4_dir)]
    if args.use_sentence_transformers:
        assemble_cmd.append("--use-sentence-transformers")
    _log("+ " + " ".join(assemble_cmd))
    subprocess.run(assemble_cmd, check=True)

    report_json = v4_dir / "v4_assembly_report.json"
    if report_json.exists():
        report = json.loads(report_json.read_text(encoding="utf-8"))
        md = write_audit_markdown(v4_dir, report)
        _log(f"Wrote audit report: {md}")
    if args.auto_push:
        _git_checkpoint_push(v4_dir, f"final assembly ({total_rows} rows)")
    _log(f"Phase 2 finished: ok={ok_count}, failed={fail_count}, skipped={len(skipped)}, rows_generated={total_rows}")
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
