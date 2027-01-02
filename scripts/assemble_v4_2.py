#!/usr/bin/env python3
"""Assemble and export Livii v4.2 (Stage-1 Text) under generated/v4_2/ without touching v4.1 or *_clean.jsonl.

Key upgrades over v4.1:
  1. Uses TOOL_SPECS_V4_2 and V4_2_SYSTEM_PROMPTS with explicit deterministic READ ORDER:
       get_workspace_snapshot -> list_today_tasks -> list_calendar_events -> get_weather
  2. Deterministically reorders any contiguous read-tool block within a user turn across
     train, valid, and test_ood so 100% of multi-read trajectories follow CANONICAL_READ_ORDER.
  3. Combines all existing Stage-1 text batches under generated/v4/ with targeted v4.2
     expansion batches under generated/v4_2/sources/.
  4. Preserves all v4.1 sanitization, schema homogeneity (PyArrow), enable_thinking=False,
     and exports a comprehensive v4_2_assembly_report.json.
"""

from __future__ import annotations

import copy
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from contracts_v4_2 import (  # noqa: E402
    CANONICAL_READ_ORDER,
    CANONICAL_READ_RANK,
    TOOL_SPECS_V4_2,
    build_v4_2_system_prompt,
)
from sanitize_and_export_v4_1 import (  # noqa: E402
    SYS_TIME_LINE_RE,
    _canonicalize_tool_response,
    _detect_device_lang,
    _detect_persona,
    _ensure_snapshot_for_ws_proposals,
    _fix_calendar_naming_and_conciseness,
    _fix_snapshot_id_to_ref,
    _infer_current_time_line,
    _norm_lang,
    _norm_split,
    _repair_scheduling_checks,
    _to_mlx_export,
)

RARE_WS_OPS = (
    "delete_list",
    "merge_tasks",
    "delete_task",
    "convert_to_routine",
    "reorder_tasks",
    "update_list",
)
NESTED_TOOLS = ("create_action_plan", "propose_workspace_changes", "propose_calendar_changes")


def canonicalize_read_order(msgs: list[dict[str, Any]]) -> bool:
    """Sort contiguous read-tool (assistant_call, tool_response) units within each user turn.

    All four read tools (`get_workspace_snapshot`, `list_today_tasks`,
    `list_calendar_events`, `get_weather`) have mutually independent inputs, so sorting
    contiguous read blocks within a user turn by `CANONICAL_READ_RANK` is lossless.
    Returns True if any reordering occurred.
    """
    changed = False
    n = len(msgs)
    out: list[dict[str, Any]] = []
    i = 0

    while i < n:
        m = msgs[i]
        # Detect start of a read-tool block: assistant with tool_calls where ALL calls are read tools
        if (
            m.get("role") == "assistant"
            and m.get("tool_calls")
            and all(tc["function"]["name"] in CANONICAL_READ_RANK for tc in m["tool_calls"])
        ):
            # Collect contiguous read units: each unit is (rank, orig_idx, [assistant_msg, tool_msgs...])
            units: list[tuple[int, int, list[dict[str, Any]]]] = []
            j = i
            unit_idx = 0
            while j < n:
                mj = msgs[j]
                if not (
                    mj.get("role") == "assistant"
                    and mj.get("tool_calls")
                    and all(tc["function"]["name"] in CANONICAL_READ_RANK for tc in mj["tool_calls"])
                ):
                    break
                tcs = mj["tool_calls"]
                # Collect immediately following tool messages matching this assistant's tool_calls
                k = j + 1
                tool_msgs: list[dict[str, Any]] = []
                expected_ids = {tc.get("id", "") for tc in tcs}
                while k < n and msgs[k].get("role") == "tool" and len(tool_msgs) < len(tcs):
                    if msgs[k].get("tool_call_id", "") in expected_ids or not expected_ids:
                        tool_msgs.append(msgs[k])
                        k += 1
                    else:
                        break
                # If a single assistant message issued multiple read calls, sort inside it too
                if len(tcs) > 1:
                    ranks_in = [CANONICAL_READ_RANK[tc["function"]["name"]] for tc in tcs]
                    if ranks_in != sorted(ranks_in):
                        order = sorted(range(len(tcs)), key=lambda idx: (CANONICAL_READ_RANK[tcs[idx]["function"]["name"]], idx))
                        mj = copy.deepcopy(mj)
                        mj["tool_calls"] = [tcs[idx] for idx in order]
                        by_id = {tm.get("tool_call_id", ""): tm for tm in tool_msgs}
                        if all(tc.get("id", "") in by_id for tc in mj["tool_calls"]):
                            tool_msgs = [by_id[tc["id"]] for tc in mj["tool_calls"]]
                        changed = True
                rank = min(CANONICAL_READ_RANK[tc["function"]["name"]] for tc in mj["tool_calls"])
                units.append((rank, unit_idx, [mj] + tool_msgs))
                unit_idx += 1
                j = k

            orig_ranks = [u[0] for u in units]
            if orig_ranks != sorted(orig_ranks):
                units.sort(key=lambda u: (u[0], u[1]))
                changed = True
            for _, _, chunk in units:
                out.extend(chunk)
            i = j
        else:
            out.append(m)
            i += 1

    if changed:
        msgs[:] = out
    return changed


def _collect_split_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    first_tools: Counter[str] = Counter()
    read_seqs: Counter[str] = Counter()
    langs: Counter[str] = Counter()
    ws_ops: Counter[str] = Counter()
    cal_ops: Counter[str] = Counter()
    nested_turn1: Counter[str] = Counter()
    nested_all: Counter[str] = Counter()
    multi_read_total = 0
    multi_read_canonical = 0
    toks: list[float] = []

    for rec in rows:
        blob = json.dumps(rec, ensure_ascii=False)
        toks.append(len(blob) / 3.8)
        user_txt = " ".join(
            m["content"] for m in rec["messages"] if m["role"] == "user" and isinstance(m.get("content"), str)
        )
        is_es = bool(
            re.search(
                r"[áéíóúñ¿¡]|\b(hola|tengo|puedes|quiero|mañana|hoy|lista|tarea|calendario|clima|agenda|crea|arma|plan)\b",
                user_txt.lower(),
            )
        )
        langs["es-MX" if is_es else "en-US"] += 1

        first_tool: str | None = None
        block_reads: list[str] = []

        def _flush_block() -> None:
            nonlocal multi_read_total, multi_read_canonical
            if len(block_reads) >= 2:
                multi_read_total += 1
                ranks = [CANONICAL_READ_RANK[t] for t in block_reads]
                if ranks == sorted(ranks):
                    multi_read_canonical += 1
                read_seqs[" -> ".join(block_reads)] += 1
            block_reads.clear()

        for m in rec["messages"][1:]:
            role = m.get("role")
            if role == "user":
                _flush_block()
            elif role == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    fn = tc["function"]["name"]
                    raw_args = tc["function"]["arguments"]
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    if first_tool is None:
                        first_tool = fn
                        if fn in NESTED_TOOLS:
                            nested_turn1[fn] += 1
                    if fn in NESTED_TOOLS:
                        nested_all[fn] += 1
                    if fn in CANONICAL_READ_RANK:
                        block_reads.append(fn)
                    else:
                        _flush_block()
                    if fn == "propose_workspace_changes" and isinstance(args, dict):
                        for o in json.loads(args.get("operations_json", "[]")):
                            if isinstance(o, dict) and o.get("op"):
                                ws_ops[o["op"]] += 1
                    if fn == "propose_calendar_changes" and isinstance(args, dict):
                        for o in json.loads(args.get("operations_json", "[]")):
                            if isinstance(o, dict) and o.get("op"):
                                cal_ops[o["op"]] += 1
            elif role == "assistant":
                _flush_block()
        _flush_block()
        first_tools[first_tool or "NO_TOOL"] += 1

    toks_sorted = sorted(toks) if toks else [0.0]
    n = len(rows) or 1
    return {
        "rows": len(rows),
        "language_counts": dict(langs),
        "es_pct": round(100.0 * langs["es-MX"] / n, 1),
        "en_pct": round(100.0 * langs["en-US"] / n, 1),
        "first_tool_counts": dict(first_tools.most_common()),
        "multi_read_blocks": multi_read_total,
        "canonical_read_order_pct": round(
            (100.0 * multi_read_canonical / multi_read_total) if multi_read_total else 100.0, 2
        ),
        "top_read_sequences": dict(read_seqs.most_common(12)),
        "nested_json_turn1": dict(nested_turn1),
        "nested_json_turn1_total": sum(nested_turn1.values()),
        "nested_json_all_turns": dict(nested_all),
        "nested_json_all_turns_total": sum(nested_all.values()),
        "rare_ws_ops": {op: ws_ops.get(op, 0) for op in RARE_WS_OPS},
        "all_ws_ops": dict(ws_ops.most_common()),
        "cal_ops": dict(cal_ops.most_common()),
        "token_stats": {
            "avg": round(sum(toks) / n, 1),
            "p95": round(toks_sorted[min(len(toks_sorted) - 1, int(len(toks_sorted) * 0.95))], 1),
            "max": round(toks_sorted[-1], 1),
            "trunc_ge_4096": sum(1 for t in toks if t >= 4096),
        },
    }


def main() -> int:
    v4_root = REPO / "generated/v4"
    v42_sources = REPO / "generated/v4_2/sources"
    out_root = REPO / "generated/v4_2"
    staged_dir = out_root / "staged"
    exports_dir = out_root / "exports"

    for d in (staged_dir, exports_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    source_files: list[tuple[str, Path]] = []
    for p in sorted(v4_root.rglob("text_examples.jsonl")):
        source_files.append((p.parent.name, p))
    if v42_sources.exists():
        for p in sorted(v42_sources.glob("*.jsonl")):
            source_files.append((p.stem, p))

    stats: Counter[str] = Counter()
    stage1_splits: dict[str, list[dict[str, Any]]] = {"train": [], "valid": [], "test_ood": []}
    row_idx = 0

    for rel_batch, p in source_files:
        out_rows: list[dict[str, Any]] = []
        for ln, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row_idx += 1
            raw = json.loads(line)
            rec = copy.deepcopy(raw.get("record", raw))
            meta = raw if "record" in raw else {}

            sys_txt_old = rec["messages"][0].get("content", "")
            persona = _detect_persona(sys_txt_old)
            if persona == "vision_batch":
                continue
            dev_lang = _detect_device_lang(sys_txt_old, meta)
            lang = _norm_lang(meta, dev_lang)
            split = _norm_split(meta)
            sid = str(meta.get("synthetic_id") or f"V42_{rel_batch}_{ln:03d}")
            btag = str(meta.get("behavior_tag") or meta.get("scenario_tag") or rel_batch)

            for m in rec["messages"]:
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    m.pop("content", None)
                    for tc in m["tool_calls"]:
                        if isinstance(tc["function"]["arguments"], str):
                            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
                            stats["normalized_str_args_to_dict"] += 1

            ct_line, f_date, f_tz = _infer_current_time_line(rec, row_idx)
            if not SYS_TIME_LINE_RE.search(sys_txt_old):
                stats["injected_current_time"] += 1
            rec["messages"][0]["content"] = build_v4_2_system_prompt(persona, dev_lang, ct_line)
            rec["tools"] = copy.deepcopy(TOOL_SPECS_V4_2)

            if _fix_snapshot_id_to_ref(rec["messages"]):
                stats["fixed_snapshot_id_to_ref"] += 1
            stats["fixed_ungrounded_ws_refs"] += _ensure_snapshot_for_ws_proposals(rec["messages"], sid)
            stats["repaired_scheduling_checks"] += _repair_scheduling_checks(
                rec["messages"], f_date, f_tz, sid, lang
            )

            # v4.2 core upgrade: canonicalize multi-read tool order across 100% of rows
            if canonicalize_read_order(rec["messages"]):
                stats["canonicalized_read_order"] += 1

            last_call_args: dict[str, dict[str, Any]] = {}
            for m in rec["messages"]:
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    for tc in m["tool_calls"]:
                        last_call_args[tc["id"]] = tc["function"]["arguments"]
                elif m.get("role") == "tool":
                    tname = m.get("name", "")
                    resp_obj = json.loads(m.get("content", "{}"))
                    c_args = last_call_args.get(m.get("tool_call_id", ""), {})
                    canon = _canonicalize_tool_response(tname, resp_obj, c_args, f_date, f_tz)
                    if canon != resp_obj:
                        stats["canonicalized_tool_responses"] += 1
                    m["content"] = json.dumps(canon, ensure_ascii=False)

            cf, sf = _fix_calendar_naming_and_conciseness(rec["messages"], persona, lang)
            stats["fixed_omitted_calRef_replies"] += cf
            stats["trimmed_gt3_sentence_replies"] += sf

            wrapped = {
                "synthetic_id": sid,
                "target_split": split,
                "behavior_tag": btag,
                "language": lang,
                "modality": "text",
                "provenance": str(meta.get("provenance") or f"v4_2_sanitized:{rel_batch}"),
                "record": rec,
            }
            out_rows.append(wrapped)
            stage1_splits[split].append(_to_mlx_export(rec, is_vlm=False))
            stats["total_rows"] += 1

        out_file = staged_dir / f"{rel_batch}.jsonl"
        with out_file.open("w", encoding="utf-8", newline="\n") as fh:
            for r in out_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    for sp, rows in stage1_splits.items():
        fp = exports_dir / f"stage1_text_{sp}_mlx.jsonl"
        with fp.open("w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "version": "v4.2",
        "canonical_read_order": list(CANONICAL_READ_ORDER),
        "sanitization_stats": dict(stats),
        "stage1_text_counts": {k: len(v) for k, v in stage1_splits.items()},
        "tool_specs_chars": len(json.dumps(TOOL_SPECS_V4_2)),
        "splits": {sp: _collect_split_metrics(rows) for sp, rows in stage1_splits.items()},
    }
    (out_root / "v4_2_assembly_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
