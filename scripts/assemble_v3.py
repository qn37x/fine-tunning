#!/usr/bin/env python3
"""Assemble generated/v3/{train,valid,test_ood}_v3.jsonl + Qwen 3.5 MLX exports.

Round 2 upgrades:
- Real calendar weekday calculation for CURRENT TIME: (fixes hardcoded Monday bug).
- Same-day anchor time strictly before earliest scheduledStartISO (fixes past-scheduling bug).
- Seeded diverse fallback CURRENT TIME: dates across 2025-2028 & 9 global timezones.
- Canonical single tool-error JSON schema: {"error": "<localizedDescription>"}.
- Consistent vlm_map_reduce_batch (omits "tools") and vlm_map_reduce_consolidate (omits "images").
- Rejects create_task with < 3 subtasks and drops semantic cross-split leaks (<0.50 Jaccard vs test_ood).
- Qwen 3.5 MLX export adds chat_template_kwargs (enable_thinking) and Qwen3.5-VL
  structured content arrays [{"type":"image","image":...}, ..., {"type":"text","text":...}].
- NEVER modifies original *_clean.jsonl files.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
from datetime import datetime, timedelta
import json
from pathlib import Path
import random
import re
import shutil
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_gen.contracts import TOOL_ERROR_MESSAGES  # noqa: E402
from dataset_gen.validator import (  # noqa: E402
    DedupeIndex,
    convert_arguments_format,
    messages_hash,
    record_hash,
    validate_record,
)

_ISO_RE = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})([+-]\d{2}:\d{2}|Z)")
_WEEKDAYS_EN = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_TIMEZONES = ("Z", "-08:00", "-07:00", "-06:00", "-05:00", "-04:00", "-03:00", "+01:00", "+02:00")
_LIVII_ERRORS = TOOL_ERROR_MESSAGES["livii"]
_RNG_SEED = 20261228

# Explicit banned semantic cross-split duplicates identified in Carbon Round 2 Audit
_BANNED_TEST_OOD_PHRASES = (
    "dry cleaning and drop off the library books",
)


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


def _detect_persona(sys_msg: str) -> str:
    if "productivity and planning strategist" in sys_msg:
        return "strategist"
    if "warm and grounded companion" in sys_msg:
        return "warm"
    if "visual observations" in sys_msg:
        return "vision_batch"
    return "companion"


def _ensure_current_time_line(rec: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    out = copy.deepcopy(rec)
    if out.get("modality") == "vlm_map_reduce_batch":
        return out
    sys_msg = out["messages"][0]["content"]
    if "CURRENT TIME:" in sys_msg:
        return out

    # Find earliest ISO timestamp inside row so anchor is strictly BEFORE it on the same day.
    earliest_dt: datetime | None = None
    earliest_tz = "Z"
    for m in out["messages"]:
        txt = json.dumps(m, ensure_ascii=False)
        for match in _ISO_RE.finditer(txt):
            dt = datetime.strptime(f"{match.group(1)}T{match.group(2)}", "%Y-%m-%dT%H:%M:%S")
            if earliest_dt is None or dt < earliest_dt:
                earliest_dt = dt
                earliest_tz = match.group(3)

    if earliest_dt is not None:
        anchor_hour = max(5, min(earliest_dt.hour - 1, 8))
        anchor_minute = 30 if earliest_dt.hour <= 8 else rng.choice((0, 15, 30))
        anchor_dt = earliest_dt.replace(hour=anchor_hour, minute=anchor_minute, second=0)
        tz_label = earliest_tz
    else:
        day_offset = rng.randint(0, 1400)
        anchor_dt = (datetime(2025, 1, 15) + timedelta(days=day_offset)).replace(
            hour=rng.randint(6, 21),
            minute=rng.choice((0, 15, 30, 45)),
            second=0,
        )
        tz_label = rng.choice(_TIMEZONES)

    weekday = _WEEKDAYS_EN[anchor_dt.weekday()]
    out["messages"][0]["content"] = f"{sys_msg}\nCURRENT TIME: {anchor_dt.strftime('%Y-%m-%dT%H:%M:%S')}{tz_label} ({weekday})."
    return out


def _normalize_tool_error_payloads(rec: dict[str, Any]) -> int:
    """Normalize drifting tool-error JSON payloads to canonical {"error": "<localizedDescription>"}."""
    fixed = 0
    for m in rec["messages"]:
        if m["role"] != "tool":
            continue
        try:
            payload = json.loads(m["content"])
        except (ValueError, TypeError):
            continue
        if not isinstance(payload, dict):
            continue
        is_error = (
            payload.get("status") == "error"
            or "error" in payload
            or "errorCode" in payload
        )
        if not is_error:
            continue
        keys = set(payload.keys())
        if keys == {"error"} and isinstance(payload["error"], str) and payload["error"] not in _LIVII_ERRORS:
            continue
        # Map code -> canonical LiviiTaskToolError description
        code_or_err = payload.get("errorCode") or payload.get("error") or ""
        msg = payload.get("message") or ""
        if code_or_err in _LIVII_ERRORS:
            canon_msg = _LIVII_ERRORS[code_or_err]
        elif isinstance(msg, str) and msg.strip():
            canon_msg = msg.strip()
        elif isinstance(code_or_err, str) and code_or_err.strip():
            canon_msg = code_or_err.strip()
        else:
            canon_msg = _LIVII_ERRORS["persistenceFailed"]
        m["content"] = json.dumps({"error": canon_msg}, ensure_ascii=False)
        fixed += 1
    return fixed


def _has_too_few_subtasks(rec: dict[str, Any]) -> bool:
    for m in rec["messages"]:
        for tc in m.get("tool_calls") or []:
            if tc["function"]["name"] == "create_task":
                sub = tc["function"]["arguments"].get("subtasks")
                if isinstance(sub, list) and len(sub) < 3:
                    return True
    return False


def _copy_media_for_record(wrapped: dict[str, Any], src_dir: Path, dst_root: Path) -> dict[str, Any]:
    rec = copy.deepcopy(wrapped["record"])
    mod = rec.get("modality") or wrapped.get("modality")
    if mod == "vlm_map_reduce_consolidate":
        # Orbitoa runs map-reduce consolidation as a pure text turn (images: []).
        rec.pop("images", None)
        for m in rec["messages"]:
            m.pop("images", None)
        return rec
    if mod == "vlm_map_reduce_batch":
        rec.pop("tools", None)

    new_imgs: list[str] = []
    batch_tag = src_dir.name
    for rel in rec.get("images", []):
        src = src_dir / rel
        if not src.exists():
            continue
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


def _to_mlx_qwen35_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Convert record to Qwen 3.5 MLX/VLM trainer-ready JSONL (no double-encoding)."""
    out = convert_arguments_format(rec, mode="json_string")
    mod = out.get("modality", "text")
    persona = _detect_persona(out["messages"][0]["content"])

    # Default enable_thinking=False for Stage-1 SFT rows without reasoning_content
    # so Qwen 3.5's Jinja template never learns empty <think>\n\n</think> blocks.
    has_reasoning = any(isinstance(m.get("reasoning_content"), str) and m["reasoning_content"].strip() for m in out["messages"])
    enable_thinking = persona == "strategist" and mod == "text" and has_reasoning
    out["chat_template_kwargs"] = {"enable_thinking": enable_thinking}

    # For Qwen3.5-VL image turns, format user content as [{"type":"image","image":...}, ..., {"type":"text","text":...}]
    if mod in ("vlm_direct", "vlm_map_reduce_batch") and isinstance(out.get("images"), list) and out["images"]:
        for m in out["messages"]:
            if m["role"] == "user" and isinstance(m.get("content"), str):
                parts: list[dict[str, Any]] = [{"type": "image", "image": p} for p in out["images"]]
                parts.append({"type": "text", "text": m["content"]})
                m["content"] = parts
                m.pop("images", None)
                break
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Assemble v3 curated splits and Qwen 3.5 MLX exports.")
    parser.add_argument("--v3-dir", default="generated/v3")
    args = parser.parse_args()

    rng = random.Random(_RNG_SEED)
    v3 = Path(args.v3_dir)
    train_rows = _load_jsonl(v3 / "train_v3_base.jsonl")
    valid_rows = _load_jsonl(v3 / "valid_v3_base.jsonl")
    test_ood_rows: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []
    skipped = Counter()
    tool_errors_normalized = 0

    train_idx = DedupeIndex(ngram_size=3, track_ngrams=True)
    valid_idx = DedupeIndex(ngram_size=3, track_ngrams=True)
    test_idx = DedupeIndex(ngram_size=3, track_ngrams=True)
    batch_hashes: set[str] = set()

    for i, r in enumerate(train_rows):
        tool_errors_normalized += _normalize_tool_error_payloads(r)
        train_idx.add_record(r, source=f"train_base:{i}")
    for i, r in enumerate(valid_rows):
        tool_errors_normalized += _normalize_tool_error_payloads(r)
        valid_idx.add_record(r, source=f"valid_base:{i}")

    def _ingest_dir(folder: Path, filename: str, *, is_media: bool) -> None:
        nonlocal tool_errors_normalized
        src_file = folder / filename
        if not src_file.exists():
            return
        for row in _load_jsonl(src_file):
            split = row.get("target_split", "train")
            rec = _copy_media_for_record(row, folder, v3) if is_media else copy.deepcopy(row["record"])
            mod = rec.get("modality") or row.get("modality")
            if mod == "vlm_map_reduce_batch":
                rec.pop("tools", None)
            if mod == "vlm_map_reduce_consolidate":
                rec.pop("images", None)
            rec = _ensure_current_time_line(rec, rng)
            tool_errors_normalized += _normalize_tool_error_payloads(rec)

            if _has_too_few_subtasks(rec):
                skipped[f"{folder.name}:create_task_too_few_subtasks"] += 1
                continue

            if split == "test":
                user_blob = " ".join(
                    m.get("content", "") for m in rec["messages"] if m["role"] == "user" and isinstance(m.get("content"), str)
                ).lower()
                if any(phrase in user_blob for phrase in _BANNED_TEST_OOD_PHRASES):
                    skipped[f"{folder.name}:banned_semantic_leak"] += 1
                    continue

            allow_img_val = is_media and mod != "vlm_map_reduce_consolidate"
            res = validate_record(
                rec,
                allow_media=allow_img_val,
                media_root=v3 if allow_img_val else None,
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
                # Stricter 0.50 cross-split Jaccard threshold vs test_ood!
                for idx_name, idx_obj in (("train", train_idx), ("valid", valid_idx), ("test_ood", test_idx)):
                    thresh = 0.50 if (split == "test" or idx_name == "test_ood") else 0.65
                    is_dup, reason, _ = idx_obj.check(rec, near_dup_threshold=thresh)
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

    exports_dir = v3 / "exports"
    for sp_name, rows in (("train_v3", train_rows), ("valid_v3", valid_rows), ("test_ood_v3", test_ood_rows)):
        converted = [_to_mlx_qwen35_record(r) for r in rows]
        _write_jsonl(exports_dir / f"{sp_name}_mlx.jsonl", converted)

    ws_ops = Counter()
    plan_prios = Counter()
    plan_tasks = Counter()
    personas = Counter()
    modalities = Counter()
    tool_errs = 0
    neblii_leaks = 0
    wrong_weekdays = 0
    for r in train_rows + valid_rows + test_ood_rows:
        txt = json.dumps(r, ensure_ascii=False)
        if "neblii" in txt.lower():
            neblii_leaks += 1
        modalities[r.get("modality", "text")] += 1
        s0 = r["messages"][0]["content"]
        personas[_detect_persona(s0)] += 1
        wm = re.search(r"CURRENT TIME: (\d{4}-\d{2}-\d{2})T\d{2}:\d{2}:\d{2}(?:[+-]\d{2}:\d{2}|Z) \((\w+)\)\.", s0)
        if wm:
            actual_wd = _WEEKDAYS_EN[datetime.strptime(wm.group(1), "%Y-%m-%d").weekday()]
            if actual_wd != wm.group(2):
                wrong_weekdays += 1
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
        "wrong_weekdays": wrong_weekdays,
        "tool_errors_normalized": tool_errors_normalized,
        "modalities": dict(modalities),
        "personas": dict(personas),
        "tool_error_rows": tool_errs,
        "ws_ops_total": dict(ws_ops.most_common()),
        "action_plan_task_counts": dict(sorted(plan_tasks.items())),
        "action_plan_priorities": dict(plan_prios.most_common()),
    }
    (v3 / "v3_assembly_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if (neblii_leaks == 0 and wrong_weekdays == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
