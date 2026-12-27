#!/usr/bin/env python3
"""Assemble generated/v3/{train,valid,test_ood}_v3.jsonl + MLX exports from Phase A + live batches.

Does NOT touch original *_clean.jsonl files. Enforces strict validation,
zero Neblii leaks, zero cross-split >=0.65 near-duplicates, and unified image paths.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_gen.validator import (  # noqa: E402
    DedupeIndex,
    convert_arguments_format,
    messages_hash,
    record_hash,
    validate_record,
)

_ISO_RE = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})([+-]\d{2}:\d{2}|Z)")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _ensure_current_time_line(rec: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(rec)
    if out.get("modality") == "vlm_map_reduce_batch":
        return out
    sys_msg = out["messages"][0]["content"]
    if "CURRENT TIME:" in sys_msg:
        return out
    # Derive grounded date from first ISO timestamp in row, else neutral deterministic date
    anchor_date = "2026-06-15"
    anchor_tz = "Z"
    for m in out["messages"]:
        txt = json.dumps(m, ensure_ascii=False)
        match = _ISO_RE.search(txt)
        if match:
            anchor_date, anchor_tz = match.group(1), match.group(3)
            break
    out["messages"][0]["content"] = f"{sys_msg}\nCURRENT TIME: {anchor_date}T08:00:00{anchor_tz} (Monday)."
    return out


def _copy_media_for_record(wrapped: dict[str, Any], src_dir: Path, dst_root: Path) -> dict[str, Any]:
    rec = copy.deepcopy(wrapped["record"])
    new_imgs: list[str] = []
    batch_tag = src_dir.name
    for rel in rec.get("images", []):
        src = src_dir / rel
        if not src.exists():
            continue
        # Namespace under media_images/<batch_tag>/... to avoid filename collisions!
        dest_rel = f"media_images/{batch_tag}/{Path(rel).parent.name}_{Path(rel).name}"
        dest = dst_root / dest_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        new_imgs.append(dest_rel)
    if new_imgs:
        rec["images"] = new_imgs
        for m in rec["messages"]:
            if isinstance(m.get("images"), list):
                m["images"] = list(new_imgs)
    return rec


def main() -> int:
    parser = argparse.ArgumentParser(description="Assemble v3 curated splits and MLX exports.")
    parser.add_argument("--v3-dir", default="generated/v3")
    args = parser.parse_args()

    v3 = Path(args.v3_dir)
    train_rows = _load_jsonl(v3 / "train_v3_base.jsonl")
    valid_rows = _load_jsonl(v3 / "valid_v3_base.jsonl")
    test_ood_rows: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []
    skipped = Counter()

    # Track exact/near-dup across assembled splits (never overwrite base rows!)
    train_idx = DedupeIndex(ngram_size=3, track_ngrams=True)
    valid_idx = DedupeIndex(ngram_size=3, track_ngrams=True)
    test_idx = DedupeIndex(ngram_size=3, track_ngrams=True)
    batch_hashes: set[str] = set()

    for i, r in enumerate(train_rows):
        train_idx.add_record(r, source=f"train_base:{i}")
    for i, r in enumerate(valid_rows):
        valid_idx.add_record(r, source=f"valid_base:{i}")

    def _ingest_dir(folder: Path, filename: str, *, is_media: bool) -> None:
        src_file = folder / filename
        if not src_file.exists():
            return
        for row in _load_jsonl(src_file):
            split = row.get("target_split", "train")
            rec = _copy_media_for_record(row, folder, v3) if is_media else copy.deepcopy(row["record"])
            rec = _ensure_current_time_line(rec)
            # Check strict brand & contract validation
            mod = rec.get("modality") or row.get("modality")
            res = validate_record(
                rec,
                allow_media=is_media,
                media_root=v3 if is_media else None,
                expected_brand="livii",
                require_standard_tools=(mod != "vlm_map_reduce_batch"),
            )
            if not res.ok:
                skipped[f"{folder.name}:invalid:{res.errors[0][:40]}"] += 1
                continue
            if mod == "vlm_map_reduce_batch":
                rh, mh = record_hash(rec), messages_hash(rec)
                if rh in batch_hashes or mh in batch_hashes:
                    skipped[f"{folder.name}:dup_batch"] += 1
                    continue
                batch_hashes.add(rh)
                batch_hashes.add(mh)
            else:
                # Check cross-split anti-leakage against ALL 3 splits!
                for idx_name, idx_obj in (("train", train_idx), ("valid", valid_idx), ("test_ood", test_idx)):
                    is_dup, reason, _ = idx_obj.check(rec, near_dup_threshold=0.65)
                    if is_dup:
                        skipped[f"{folder.name}:dup_vs_{idx_name}:{reason}"] += 1
                        rec = None  # type: ignore[assignment]
                        break
                if rec is None:
                    continue
            if split == "train":
                train_rows.append(rec)
                if mod != "vlm_map_reduce_batch":
                    train_idx.add_record(rec, source=folder.name)
            elif split == "valid":
                valid_rows.append(rec)
                if mod != "vlm_map_reduce_batch":
                    valid_idx.add_record(rec, source=folder.name)
            else:
                test_ood_rows.append(rec)
                if mod != "vlm_map_reduce_batch":
                    test_idx.add_record(rec, source=folder.name)
            provenance_rows.append({**row, "record": rec})

    for folder in sorted(v3.iterdir()):
        if not folder.is_dir():
            continue
        if (folder / "text_examples.jsonl").exists():
            _ingest_dir(folder, "text_examples.jsonl", is_media=False)
        if (folder / "media_examples.jsonl").exists():
            _ingest_dir(folder, "media_examples.jsonl", is_media=True)

    _write_jsonl(v3 / "train_v3.jsonl", train_rows)
    _write_jsonl(v3 / "valid_v3.jsonl", valid_rows)
    _write_jsonl(v3 / "test_ood_v3.jsonl", test_ood_rows)
    _write_jsonl(v3 / "provenance_v3_added.jsonl", provenance_rows)

    # Export trainer-ready JSONL (arguments serialized as JSON string, nested JSON untouched!)
    exports_dir = v3 / "exports"
    for sp_name, rows in (("train_v3", train_rows), ("valid_v3", valid_rows), ("test_ood_v3", test_ood_rows)):
        converted = [convert_arguments_format(r, mode="json_string") for r in rows]
        _write_jsonl(exports_dir / f"{sp_name}_mlx.jsonl", converted)

    # Compute rich distribution metrics
    ws_ops = Counter()
    plan_prios = Counter()
    plan_tasks = Counter()
    personas = Counter()
    modalities = Counter()
    tool_errs = 0
    neblii_leaks = 0
    for r in train_rows + valid_rows + test_ood_rows:
        txt = json.dumps(r, ensure_ascii=False)
        if "neblii" in txt.lower():
            neblii_leaks += 1
        modalities[r.get("modality", "text")] += 1
        s0 = r["messages"][0]["content"]
        if "strategist" in s0:
            personas["strategist"] += 1
        elif "warm and grounded" in s0:
            personas["warm"] += 1
        elif "visual observations" in s0:
            personas["vision_batch"] += 1
        else:
            personas["companion"] += 1
        for m in r["messages"]:
            if m["role"] == "tool" and '"error"' in m.get("content", ""):
                tool_errs += 1
            for tc in m.get("tool_calls") or []:
                fn = tc["function"]
                if fn["name"] == "propose_workspace_changes":
                    for op in json.loads(fn["arguments"]["operations_json"]):
                        ws_ops[op.get("op")] += 1
                elif fn["name"] == "create_action_plan":
                    tasks = json.loads(fn["arguments"]["tasksJSON"])
                    plan_tasks[len(tasks)] += 1
                    for t in tasks:
                        plan_prios[t.get("priority")] += 1

    report = {
        "counts": {
            "train_v3": len(train_rows),
            "valid_v3": len(valid_rows),
            "test_ood_v3": len(test_ood_rows),
            "added_v3_total": len(provenance_rows),
        },
        "skipped": dict(skipped),
        "neblii_leaks": neblii_leaks,
        "modalities": dict(modalities),
        "personas": dict(personas),
        "tool_error_rows": tool_errs,
        "ws_ops_total": dict(ws_ops.most_common()),
        "action_plan_task_counts": dict(sorted(plan_tasks.items())),
        "action_plan_priorities": dict(plan_prios.most_common()),
    }
    (v3 / "v3_assembly_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if neblii_leaks == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
