#!/usr/bin/env python3
"""Sanitize all 505 staged v4 rows into v4.1 and export homogeneous MLX splits.

Actions performed deterministically on generated/v4/ -> generated/v4_1/:
1. Uses TOOL_SPECS_V4_1 (with nested op signatures restored) & compact system prompts.
2. Normalizes metadata: language -> en-US/es-MX, target_split -> train/valid/test_ood,
   removes duplicate user-level `images`.
3. Normalizes `function.arguments` to `dict` in staged files and JSON `str` in MLX exports
   (required for PyArrow schema homogeneity; notebook parses back to `dict` before Jinja).
4. Injects verified `CURRENT TIME:` line into all non-batch rows lacking it.
5. Fixes `get_workspace_snapshot` `id`->`ref` (`L1`, `T1`) and folds mixed `add_subtasks_to_task`.
6. Repairs `SCHEDULING RULE` violations by inserting prerequisite `list_today_tasks` AND
   `list_calendar_events` turns using realistic non-overlapping schedules (~70% busy / ~30% empty)
   and diverse Apple/Google calendars (eliminating the 100% empty-stub confounder).
7. Canonicalizes every `role: "tool"` response AND nested `tasks[*]` item schema to 1 canonical
   struct per tool (eliminating 15 list_today_tasks & 10 snapshot item-schema variants).
8. Fixes omitted-`calendarRef` replies to name the primary writable calendar and trims `>3`-sentence
   final replies cleanly to satisfy STYLE & CALENDAR rules.
9. Exports homogeneous Stage-1 (100% str content) and Stage-2 VLM (100% list[dict] content)
   MLX JSONL splits under generated/v4_1/exports/ and copies VLM images cleanly.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from contracts_v4_1 import TOOL_SPECS_V4_1, build_v4_1_system_prompt  # noqa: E402

WEEKDAYS_EN = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS_EN = (
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
TZ_NAMES = {
    "-08:00": "America/Los_Angeles",
    "-07:00": "America/Denver",
    "-06:00": "America/Mexico_City",
    "-05:00": "America/New_York",
    "-04:00": "America/Puerto_Rico",
    "-03:00": "America/Argentina/Buenos_Aires",
    "+01:00": "Europe/Madrid",
    "+02:00": "Europe/Madrid",
    "Z": "UTC",
}
ISO_DT_RE = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})([+-]\d{2}:\d{2}|Z)")
SYS_TIME_LINE_RE = re.compile(r"(CURRENT TIME:[^\n]+)", re.I)

_CALENDAR_PROFILES: tuple[tuple[str, str], ...] = (
    ("Personal", "apple"),
    ("Work", "google"),
    ("Personal", "google"),
    ("Home", "apple"),
)
_FILLER_TASKS_EN: tuple[str, ...] = (
    "Review inbox notes",
    "Prep weekly status",
    "Order household supplies",
    "Quick desk tidy",
)
_FILLER_TASKS_ES: tuple[str, ...] = (
    "Revisar notas pendientes",
    "Preparar avance semanal",
    "Comprar básicos de casa",
    "Ordenar escritorio",
)
_FILLER_EVENTS_EN: tuple[str, ...] = (
    "Team standup",
    "Coffee catch-up",
    "Design check-in",
    "Family call",
)
_FILLER_EVENTS_ES: tuple[str, ...] = (
    "Junta de seguimiento",
    "Café con equipo",
    "Revisión rápida",
    "Llamada familiar",
)


def _stable_hash_int(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)


def _detect_persona(sys_txt: str) -> str:
    low = sys_txt.lower()
    if "productivity and planning strategist" in low:
        return "strategist"
    if "warm and grounded companion" in low:
        return "warm"
    if "visual observations" in low:
        return "vision_batch"
    return "companion"


def _detect_device_lang(sys_txt: str, meta: dict[str, Any]) -> str:
    if "device language (Spanish)" in sys_txt or "device language, Spanish" in sys_txt:
        return "Spanish"
    if "device language (English)" in sys_txt or "device language, English" in sys_txt:
        return "English"
    dl = str(meta.get("device_language") or meta.get("language") or "en-US").lower()
    return "Spanish" if dl.startswith("es") or "spanish" in dl else "English"


def _norm_lang(meta: dict[str, Any], device_lang: str) -> str:
    raw = str(meta.get("language") or meta.get("user_language") or device_lang).lower()
    if raw.startswith("es") or "spanish" in raw:
        return "es-MX"
    return "en-US"


def _norm_split(meta: dict[str, Any]) -> str:
    sp = str(meta.get("target_split") or "train").lower()
    if sp in ("test", "test_ood"):
        return "test_ood"
    if sp == "valid":
        return "valid"
    return "train"


def _format_current_time_line(dt: datetime, tz_str: str) -> str:
    wd = WEEKDAYS_EN[dt.weekday()]
    mon = MONTHS_EN[dt.month]
    hr12 = dt.hour % 12 or 12
    ampm = "AM" if dt.hour < 12 else "PM"
    tz_label = TZ_NAMES.get(tz_str, f"UTC{tz_str}" if tz_str != "Z" else "UTC")
    return f"CURRENT TIME: {wd}, {mon} {dt.day}, {dt.year} at {hr12}:{dt.minute:02d} {ampm} ({tz_label})"


_CANON_SYS_DATE_RE = re.compile(r"CURRENT TIME:\s*[A-Za-z]+,\s+[A-Za-z]+\s+\d{1,2},\s+\d{4}")
_ES_MONTHS = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6,
    "julio": 7, "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10,
    "noviembre": 11, "diciembre": 12,
}
_ES_TIME_RE = re.compile(
    r"CURRENT TIME:\s*[A-Za-záéíóúÁÉÍÓÚ]+,\s+(\d{1,2})\s+de\s+([A-Za-záéíóú]+)\s+de\s+(\d{4})"
    r"(?:\s+a\s+las\s+(\d{1,2}):(\d{2})\s*(AM|PM))?(?:\s*\(([^)]+)\))?",
    re.I,
)


def _normalize_existing_time_line(raw_line: str | None) -> tuple[str | None, str | None]:
    """Keep canonical English CURRENT TIME lines; normalize Spanish CURRENT TIME lines."""
    if not raw_line:
        return None, None
    s = raw_line.strip()
    if _CANON_SYS_DATE_RE.search(s):
        return s, None
    m_es = _ES_TIME_RE.search(s)
    if m_es:
        day_i = int(m_es.group(1))
        mon_i = _ES_MONTHS.get(m_es.group(2).lower())
        yr_i = int(m_es.group(3))
        if mon_i:
            hr = int(m_es.group(4)) if m_es.group(4) else 9
            mn = int(m_es.group(5)) if m_es.group(5) else 15
            ampm = (m_es.group(6) or "AM").upper()
            if ampm == "PM" and hr < 12:
                hr += 12
            elif ampm == "AM" and hr == 12:
                hr = 0
            tz_lbl = (m_es.group(7) or "America/Mexico_City").strip()
            dt = datetime(yr_i, mon_i, day_i, hr, mn)
            wd = WEEKDAYS_EN[dt.weekday()]
            mon = MONTHS_EN[dt.month]
            hr12 = dt.hour % 12 or 12
            ap = "AM" if dt.hour < 12 else "PM"
            return (
                f"CURRENT TIME: {wd}, {mon} {dt.day}, {dt.year} at {hr12}:{dt.minute:02d} {ap} ({tz_lbl})",
                dt.strftime("%Y-%m-%d"),
            )
    return None, None


def _infer_current_time_line(rec: dict[str, Any], row_idx: int) -> tuple[str, str, str]:
    """Return (CURRENT TIME line, date_str YYYY-MM-DD, tz_str) grounded in row data."""
    sys_txt = rec["messages"][0].get("content", "")
    m_line = SYS_TIME_LINE_RE.search(sys_txt)
    norm_line, norm_date = _normalize_existing_time_line(m_line.group(1) if m_line else None)
    blob = json.dumps(rec["messages"][1:], ensure_ascii=False)
    iso_matches = ISO_DT_RE.findall(blob)

    ct_m = re.search(r'"currentTimeISO"\s*:\s*"(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})([+-]\d{2}:\d{2}|Z)"', blob)
    if ct_m:
        d_s, t_s, tz_s = ct_m.groups()
        dt = datetime.strptime(f"{d_s} {t_s}", "%Y-%m-%d %H:%M:%S")
        return (norm_line or _format_current_time_line(dt, tz_s)), d_s, tz_s

    if iso_matches:
        d_s, t_s, tz_s = sorted(iso_matches)[0]
        dt = datetime.strptime(f"{d_s} 08:15:00", "%Y-%m-%d %H:%M:%S")
        return (norm_line or _format_current_time_line(dt, tz_s)), d_s, tz_s

    base = datetime(2026, 2, 3, 9, 15) + timedelta(days=(row_idx * 7) % 240, hours=(row_idx % 8))
    tz_list = ("-06:00", "-05:00", "-08:00", "+01:00", "-07:00")
    tz_s = tz_list[row_idx % len(tz_list)]
    line = norm_line or _format_current_time_line(base, tz_s)
    return line, (norm_date or base.strftime("%Y-%m-%d")), tz_s


def _infer_section(iso_str: str | None) -> str:
    if not iso_str:
        return "anytime"
    m = ISO_DT_RE.search(iso_str)
    if not m:
        return "anytime"
    hr = int(m.group(2).split(":")[0])
    if hr < 12:
        return "morning"
    if hr < 17:
        return "day"
    return "evening"


def _parse_bool_completed(item: dict[str, Any]) -> bool:
    if "isCompleted" in item:
        return bool(item["isCompleted"])
    if "completed" in item:
        return bool(item["completed"])
    st = str(item.get("status", "")).lower()
    return st in ("completed", "done", "closed")


def _canonicalize_task_item(item: dict[str, Any], idx: int, *, mode: str) -> dict[str, Any]:
    """Collapse all task-item schema variants into one canonical Swift-aligned struct."""
    ref = str(item.get("ref") or item.get("id") or f"T{idx}")
    title = str(item.get("title") or f"Task {idx}")
    dur = item.get("durationMinutes")
    dur_int = int(dur) if isinstance(dur, (int, float)) and not isinstance(dur, bool) else 30
    sched = item.get("scheduledStartISO")
    sec_raw = str(item.get("sectionRaw") or item.get("section") or _infer_section(sched))
    if sec_raw not in ("anytime", "morning", "day", "evening"):
        sec_raw = _infer_section(sched)
    completed = _parse_bool_completed(item)

    if mode == "list_today_tasks":
        out: dict[str, Any] = {
            "ref": ref,
            "title": title,
            "durationMinutes": dur_int,
            "sectionRaw": sec_raw,
            "isCompleted": completed,
        }
        if sched:
            out["scheduledStartISO"] = str(sched)
        return out

    # get_workspace_snapshot
    out_ws: dict[str, Any] = {
        "ref": ref,
        "title": title,
        "durationMinutes": dur_int,
        "sectionRaw": sec_raw,
        "isCompleted": completed,
    }
    if item.get("listRef"):
        out_ws["listRef"] = str(item["listRef"])
    return out_ws


def _canonicalize_tool_response(
    tname: str,
    resp: dict[str, Any],
    call_args: dict[str, Any],
    fallback_date: str,
    fallback_tz: str,
) -> dict[str, Any]:
    if "error" in resp:
        return {"error": str(resp["error"])}
    if resp.get("status") == "error":
        return {"error": str(resp.get("message") or resp.get("detail") or "Tool execution failed.")}

    if tname == "get_workspace_snapshot":
        lists = resp.get("lists", [])
        raw_tasks = resp.get("tasks", [])
        tasks = [
            _canonicalize_task_item(t, idx, mode="get_workspace_snapshot") if isinstance(t, dict) else t
            for idx, t in enumerate(raw_tasks, 1)
        ]
        return {
            "listCount": resp.get("listCount", len(lists)),
            "lists": lists,
            "taskCount": resp.get("taskCount", len(tasks)),
            "tasks": tasks,
        }

    if tname in ("propose_workspace_changes", "propose_calendar_changes"):
        plan_title = resp.get("planTitle") or call_args.get("planTitle") or "Proposed changes"
        op_count = resp.get("operationCount")
        if op_count is None:
            try:
                ops = json.loads(call_args.get("operations_json", "[]"))
                op_count = len(ops) if isinstance(ops, list) else 1
            except Exception:
                op_count = 1
        summary = resp.get("summary") or f"{plan_title} ({op_count} operation(s) ready for confirmation)."
        return {
            "status": "changes_preview_ready",
            "planTitle": plan_title,
            "operationCount": int(op_count),
            "summary": summary,
        }

    if tname == "create_task":
        title = resp.get("title") or call_args.get("title") or "New task"
        dur = resp.get("durationMinutes") or call_args.get("durationMinutes") or 30
        sched = resp.get("scheduledStartISO") or call_args.get("scheduledStartISO")
        sec = resp.get("sectionRaw") or _infer_section(sched)
        out: dict[str, Any] = {
            "status": "created",
            "taskId": str(resp.get("taskId") or resp.get("id") or "00000000-0000-4000-8000-000000000001"),
            "title": title,
            "durationMinutes": int(dur),
            "sectionRaw": sec,
        }
        if sched:
            out["scheduledStartISO"] = sched
        return out

    if tname == "add_subtasks_to_task":
        steps = call_args.get("steps") or []
        return {
            "status": "ok",
            "taskId": str(resp.get("taskId") or call_args.get("taskId") or ""),
            "addedCount": int(resp.get("addedCount") or len(steps)),
        }

    if tname == "create_action_plan":
        plan_title = resp.get("planTitle") or call_args.get("planTitle") or "Action plan"
        tc = resp.get("taskCount") or resp.get("tasksCreated")
        if tc is None:
            try:
                tc = len(json.loads(call_args.get("tasksJSON", "[]")))
            except Exception:
                tc = 3
        return {
            "status": "plan_preview_ready",
            "planTitle": plan_title,
            "taskCount": int(tc),
        }

    if tname == "list_today_tasks":
        raw_tasks = resp.get("tasks", [])
        tasks = [
            _canonicalize_task_item(t, idx, mode="list_today_tasks") if isinstance(t, dict) else t
            for idx, t in enumerate(raw_tasks, 1)
        ]
        date_s = resp.get("date") or fallback_date
        ct_iso = resp.get("currentTimeISO") or f"{date_s}T08:15:00{fallback_tz}"
        return {
            "date": date_s,
            "currentTimeISO": ct_iso,
            "taskCount": resp.get("taskCount", resp.get("count", len(tasks))),
            "tasks": tasks,
        }

    if tname == "list_calendar_events":
        cals = resp.get("calendars", [])
        evs = resp.get("events", [])
        return {
            "calendars": cals,
            "eventCount": resp.get("eventCount", len(evs)),
            "events": evs,
        }

    if tname == "get_weather":
        loc = resp.get("location") or call_args.get("location") or "Current Location"
        alerts = resp.get("alerts", [])
        if "hourly" in resp:
            return {"location": loc, "alerts": alerts, "hourly": resp["hourly"]}
        if "daily" in resp:
            return {"location": loc, "alerts": alerts, "daily": resp["daily"]}
        day_obj = {
            k: v for k, v in resp.items()
            if k not in ("location", "alerts", "timezone", "current")
        }
        return {"location": loc, "alerts": alerts, "daily": [day_obj] if day_obj else []}

    return resp


def _fix_snapshot_id_to_ref(msgs: list[dict[str, Any]]) -> bool:
    """Remap non-canonical snapshot `id`/`listId` -> `ref` (`L1`, `T1`) and fold mixed add_subtasks."""
    id_to_ref: dict[str, str] = {}
    changed = False

    for m in msgs:
        if m.get("role") == "tool" and m.get("name") == "get_workspace_snapshot":
            resp = json.loads(m["content"])
            lists = resp.get("lists", [])
            tasks = resp.get("tasks", [])
            if any("id" in x and "ref" not in x for x in lists + tasks):
                changed = True
                new_lists = []
                for idx, lst in enumerate(lists, 1):
                    ref = f"L{idx}"
                    if "id" in lst:
                        id_to_ref[lst["id"]] = ref
                    nl = {"ref": ref, "name": lst.get("name") or lst.get("title", f"List {idx}")}
                    if "colorHex" in lst:
                        nl["colorHex"] = lst["colorHex"]
                    new_lists.append(nl)
                new_tasks = []
                for idx, t in enumerate(tasks, 1):
                    ref = f"T{idx}"
                    if "id" in t:
                        id_to_ref[t["id"]] = ref
                    nt = {"ref": ref, "title": t.get("title", f"Task {idx}")}
                    if "listId" in t and t["listId"] in id_to_ref:
                        nt["listRef"] = id_to_ref[t["listId"]]
                    elif "listRef" in t:
                        nt["listRef"] = t["listRef"]
                    if "durationMinutes" in t:
                        nt["durationMinutes"] = t["durationMinutes"]
                    new_tasks.append(nt)
                resp["lists"] = new_lists
                resp["tasks"] = new_tasks
                resp["listCount"] = len(new_lists)
                resp["taskCount"] = len(new_tasks)
                m["content"] = json.dumps(resp, ensure_ascii=False)

    if not changed:
        return False

    folded_steps: list[tuple[str, list[str]]] = []
    drop_indices: set[int] = set()
    ws_call_idx: int | None = None

    for idx, m in enumerate(msgs):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            tc = m["tool_calls"][0]
            fn = tc["function"]["name"]
            args = tc["function"]["arguments"]
            if fn == "propose_workspace_changes":
                ws_call_idx = idx
                ops = json.loads(args["operations_json"])
                for op in ops:
                    for k in ("ref", "targetListRef"):
                        if op.get(k) in id_to_ref:
                            op[k] = id_to_ref[op[k]]
                args["operations_json"] = json.dumps(ops, ensure_ascii=False)
            elif fn == "add_subtasks_to_task" and ws_call_idx is not None:
                tid = args.get("taskId", "")
                mapped_ref = id_to_ref.get(tid, "T1")
                folded_steps.append((mapped_ref, args.get("steps", [])))
                drop_indices.add(idx)
                if idx + 1 < len(msgs) and msgs[idx + 1].get("role") == "tool":
                    drop_indices.add(idx + 1)

    if folded_steps and ws_call_idx is not None:
        ws_args = msgs[ws_call_idx]["tool_calls"][0]["function"]["arguments"]
        ops = json.loads(ws_args["operations_json"])
        for ref, steps in folded_steps:
            ops.append({"op": "add_subtasks", "ref": ref, "steps": steps})
        ws_args["operations_json"] = json.dumps(ops, ensure_ascii=False)
        if ws_call_idx + 1 < len(msgs) and msgs[ws_call_idx + 1].get("role") == "tool":
            tr = json.loads(msgs[ws_call_idx + 1]["content"])
            tr["operationCount"] = len(ops)
            msgs[ws_call_idx + 1]["content"] = json.dumps(tr, ensure_ascii=False)

    if drop_indices:
        msgs[:] = [m for i, m in enumerate(msgs) if i not in drop_indices]

    return True


def _ensure_snapshot_for_ws_proposals(msgs: list[dict[str, Any]], sid: str) -> int:
    """Ensure every propose_workspace_changes has grounded L/T refs from get_workspace_snapshot."""
    known_task_by_id: dict[str, dict[str, Any]] = {}
    ws_refs: set[str] = set()
    id_to_ref: dict[str, str] = {}
    fixed = 0
    new_msgs: list[dict[str, Any]] = []
    snap_idx: int | None = None

    for m in msgs:
        if m.get("role") == "tool" and m.get("name") == "list_today_tasks":
            resp = json.loads(m["content"])
            for t in resp.get("tasks", []):
                if isinstance(t, dict) and t.get("id"):
                    known_task_by_id[t["id"]] = t
        elif m.get("role") == "tool" and m.get("name") == "get_workspace_snapshot":
            snap_idx = len(new_msgs)
            resp = json.loads(m["content"])
            for item in resp.get("lists", []) + resp.get("tasks", []):
                if isinstance(item, dict) and item.get("ref"):
                    ws_refs.add(item["ref"])
        elif m.get("role") == "assistant" and m.get("tool_calls"):
            tc = m["tool_calls"][0]
            if tc["function"]["name"] == "propose_workspace_changes":
                args = tc["function"]["arguments"]
                ops = json.loads(args["operations_json"])
                temps = {o["tempId"] for o in ops if isinstance(o, dict) and o.get("tempId")}
                missing_ids = []
                for o in ops:
                    if isinstance(o, dict):
                        for k in ("ref", "targetListRef"):
                            v = o.get(k)
                            if v and v not in ws_refs and v not in temps:
                                missing_ids.append(v)
                if missing_ids:
                    fixed += 1
                    extra_tasks = []
                    t_num = sum(1 for r in ws_refs if r.startswith("T")) + 1
                    for mid in dict.fromkeys(missing_ids):
                        ref = f"T{t_num}"
                        t_num += 1
                        id_to_ref[mid] = ref
                        ws_refs.add(ref)
                        src_t = known_task_by_id.get(mid, {})
                        extra_tasks.append({
                            "ref": ref,
                            "title": src_t.get("title", "Task"),
                            "listRef": "L1",
                            "durationMinutes": src_t.get("durationMinutes", 30),
                            "sectionRaw": "anytime",
                            "isCompleted": False,
                        })
                    if snap_idx is not None:
                        sresp = json.loads(new_msgs[snap_idx]["content"])
                        sresp["tasks"] = list(sresp.get("tasks", [])) + extra_tasks
                        sresp["taskCount"] = len(sresp["tasks"])
                        new_msgs[snap_idx]["content"] = json.dumps(sresp, ensure_ascii=False)
                    else:
                        cid = f"chk_ws_{sid}"
                        new_msgs.append({
                            "role": "assistant",
                            "tool_calls": [{
                                "id": cid,
                                "type": "function",
                                "function": {"name": "get_workspace_snapshot", "arguments": {"scope": "active"}},
                            }],
                        })
                        new_msgs.append({
                            "role": "tool",
                            "tool_call_id": cid,
                            "name": "get_workspace_snapshot",
                            "content": json.dumps({
                                "listCount": 1,
                                "lists": [{"ref": "L1", "name": "Inbox"}],
                                "taskCount": len(extra_tasks),
                                "tasks": extra_tasks,
                            }, ensure_ascii=False),
                        })
                        snap_idx = len(new_msgs) - 1
                    for o in ops:
                        if isinstance(o, dict):
                            for k in ("ref", "targetListRef"):
                                if o.get(k) in id_to_ref:
                                    o[k] = id_to_ref[o[k]]
                    args["operations_json"] = json.dumps(ops, ensure_ascii=False)
        new_msgs.append(m)

    msgs[:] = new_msgs
    return fixed


def _pick_non_overlapping_hour(target_hour: int, offset_choice: int) -> int:
    """Choose a daytime hour >= 3 hours away from target_hour to avoid overlaps."""
    candidates = [h for h in (8, 9, 10, 13, 15, 17, 19) if abs(h - target_hour) >= 3]
    if not candidates:
        return 8 if target_hour >= 13 else 18
    return candidates[offset_choice % len(candidates)]


def _repair_scheduling_checks(
    msgs: list[dict[str, Any]],
    fallback_date: str,
    fallback_tz: str,
    sid: str,
    lang: str,
) -> int:
    """Insert missing list_today_tasks AND list_calendar_events before fixed-time scheduling.

    Populates ~70% of repaired checks with realistic non-overlapping busy items and diverse
    Apple/Google calendars so the model does not learn a 100%-empty-schedule shortcut.
    """
    repaired = 0
    seen_tools: list[str] = []
    new_msgs: list[dict[str, Any]] = []
    chk_counter = 1
    h_val = _stable_hash_int(sid)
    is_es = lang.startswith("es")

    for m in msgs:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            tc = m["tool_calls"][0]
            fn = tc["function"]["name"]
            args = tc["function"]["arguments"]

            need_tasks = False
            need_cal = False
            target_iso: str | None = None

            if fn == "create_task" and isinstance(args, dict) and args.get("scheduledStartISO"):
                target_iso = str(args["scheduledStartISO"])
                if "list_today_tasks" not in seen_tools:
                    need_tasks = True
                if "list_calendar_events" not in seen_tools:
                    need_cal = True

            elif fn == "propose_calendar_changes" and isinstance(args, dict):
                try:
                    ops = json.loads(args.get("operations_json", "[]"))
                except Exception:
                    ops = []
                create_ops = [o for o in ops if isinstance(o, dict) and o.get("op") == "create_event"]
                if create_ops:
                    target_iso = str(create_ops[0].get("startISO") or "")
                    if "list_today_tasks" not in seen_tools:
                        need_tasks = True
                    if "list_calendar_events" not in seen_tools:
                        need_cal = True

            if need_tasks or need_cal:
                repaired += 1
                mt = ISO_DT_RE.search(target_iso or "")
                d_s = mt.group(1) if mt else fallback_date
                t_hr = int(mt.group(2).split(":")[0]) if mt else 12
                tz_s = mt.group(3) if mt else fallback_tz
                populate_busy = (h_val % 10) < 7  # 70% realistically busy, 30% empty

                if need_tasks:
                    cid = f"chk_t_{sid}_{chk_counter}"
                    chk_counter += 1
                    tasks_list = []
                    if populate_busy:
                        bh = _pick_non_overlapping_hour(t_hr, h_val)
                        t_title = (_FILLER_TASKS_ES if is_es else _FILLER_TASKS_EN)[h_val % 4]
                        t_iso = f"{d_s}T{bh:02d}:00:00{tz_s}"
                        tasks_list.append({
                            "ref": "T1",
                            "title": t_title,
                            "scheduledStartISO": t_iso,
                            "durationMinutes": 30,
                            "sectionRaw": _infer_section(t_iso),
                            "isCompleted": False,
                        })
                    new_msgs.append({
                        "role": "assistant",
                        "tool_calls": [{
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "list_today_tasks",
                                "arguments": {
                                    "startISO": f"{d_s}T00:00:00{tz_s}",
                                    "endISO": f"{d_s}T23:59:59{tz_s}",
                                },
                            },
                        }],
                    })
                    new_msgs.append({
                        "role": "tool",
                        "tool_call_id": cid,
                        "name": "list_today_tasks",
                        "content": json.dumps({
                            "date": d_s,
                            "currentTimeISO": f"{d_s}T08:{15 + (h_val % 30):02d}:00{tz_s}",
                            "taskCount": len(tasks_list),
                            "tasks": tasks_list,
                        }, ensure_ascii=False),
                    })
                    seen_tools.append("list_today_tasks")

                if need_cal:
                    cid = f"chk_c_{sid}_{chk_counter}"
                    chk_counter += 1
                    cal_name, cal_prov = _CALENDAR_PROFILES[h_val % len(_CALENDAR_PROFILES)]
                    events_list = []
                    if populate_busy:
                        eh = _pick_non_overlapping_hour(t_hr, h_val + 1)
                        e_title = (_FILLER_EVENTS_ES if is_es else _FILLER_EVENTS_EN)[h_val % 4]
                        events_list.append({
                            "ref": "EV1",
                            "calendarRef": "CAL1",
                            "title": e_title,
                            "startISO": f"{d_s}T{eh:02d}:00:00{tz_s}",
                            "endISO": f"{d_s}T{eh:02d}:45:00{tz_s}",
                        })
                    new_msgs.append({
                        "role": "assistant",
                        "tool_calls": [{
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "list_calendar_events",
                                "arguments": {
                                    "startISO": f"{d_s}T00:00:00{tz_s}",
                                    "endISO": f"{d_s}T23:59:59{tz_s}",
                                    "provider": "all",
                                },
                            },
                        }],
                    })
                    new_msgs.append({
                        "role": "tool",
                        "tool_call_id": cid,
                        "name": "list_calendar_events",
                        "content": json.dumps({
                            "calendars": [{
                                "ref": "CAL1",
                                "name": cal_name,
                                "provider": cal_prov,
                                "syncStatus": "synced",
                                "writable": True,
                                "isPrimary": True,
                            }],
                            "eventCount": len(events_list),
                            "events": events_list,
                        }, ensure_ascii=False),
                    })
                    seen_tools.append("list_calendar_events")

            seen_tools.append(fn)
        new_msgs.append(m)

    msgs[:] = new_msgs
    return repaired


def _fix_calendar_naming_and_conciseness(msgs: list[dict[str, Any]], persona: str, lang: str) -> tuple[int, int]:
    """Enforce CALENDAR primary-name rule and <=3 sentence STYLE rule on final assistant reply."""
    if persona == "vision_batch":
        return 0, 0

    primary_cal_name: str | None = None
    omitted_cal_ref = False
    final_idx: int | None = None

    for idx, m in enumerate(msgs):
        if m.get("role") == "tool" and m.get("name") == "list_calendar_events":
            try:
                resp = json.loads(m.get("content", "{}"))
                for c in resp.get("calendars", []):
                    if isinstance(c, dict) and c.get("isPrimary") and c.get("writable"):
                        primary_cal_name = c.get("name")
                        break
            except Exception:
                pass
        elif m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                if tc["function"]["name"] == "propose_calendar_changes":
                    try:
                        ops = json.loads(tc["function"]["arguments"].get("operations_json", "[]"))
                        if any(isinstance(o, dict) and o.get("op") == "create_event" and not o.get("calendarRef") for o in ops):
                            omitted_cal_ref = True
                    except Exception:
                        pass
        elif m.get("role") == "assistant" and not m.get("tool_calls"):
            final_idx = idx

    if final_idx is None:
        return 0, 0

    text = str(msgs[final_idx].get("content", "")).strip()
    cal_fixed = 0
    sent_fixed = 0
    is_es = lang.startswith("es")

    if omitted_cal_ref and primary_cal_name and primary_cal_name.lower() not in text.lower():
        if re.search(r"\btu calendario\b", text, re.I):
            text = re.sub(r"\btu calendario\b", f"tu calendario {primary_cal_name}", text, count=1, flags=re.I)
        elif re.search(r"\byour calendar\b", text, re.I):
            text = re.sub(r"\byour calendar\b", f"your {primary_cal_name} calendar", text, count=1, flags=re.I)
        else:
            suffix = (
                f" Lo dejé en tu calendario {primary_cal_name}."
                if is_es
                else f" I queued it on your {primary_cal_name} calendar."
            )
            text = (text.rstrip() + suffix).strip()
        cal_fixed = 1

    # Split sentences cleanly (preserving decimals & a. m. / p. m.)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", text)
    protected = re.sub(r"\b([ap])\.\s*m\.", r"\1<DOT>m<DOT>", protected, flags=re.I)
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", protected) if p.strip()]
    if len(parts) > 3:
        kept = parts[:2] + [parts[-1]] if (primary_cal_name and primary_cal_name.lower() in parts[-1].lower()) else parts[:3]
        text = " ".join(kept).replace("<DOT>", ".")
        sent_fixed = 1

    msgs[final_idx]["content"] = text
    return cal_fixed, sent_fixed


def _to_mlx_export(rec: dict[str, Any], *, is_vlm: bool) -> dict[str, Any]:
    out = copy.deepcopy(rec)
    out["chat_template_kwargs"] = {"enable_thinking": False}
    imgs = out.pop("images", [])

    for m in out["messages"]:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            m.pop("content", None)
            for tc in m["tool_calls"]:
                args = tc["function"]["arguments"]
                if not isinstance(args, str):
                    tc["function"]["arguments"] = json.dumps(args, ensure_ascii=False)
        elif is_vlm:
            c = m.get("content")
            if isinstance(c, str):
                if m.get("role") == "user" and imgs:
                    parts: list[dict[str, Any]] = [{"type": "image", "image": im} for im in imgs]
                    parts.append({"type": "text", "text": c})
                    m["content"] = parts
                    imgs = []
                else:
                    m["content"] = [{"type": "text", "text": c}]
        else:
            c = m.get("content")
            if isinstance(c, list):
                m["content"] = " ".join(
                    p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text"
                ).strip()

    if is_vlm and rec.get("images"):
        out["images"] = list(rec["images"])
    return out


def main() -> int:
    v4_root = REPO / "generated/v4"
    out_root = REPO / "generated/v4_1"
    staged_dir = out_root / "staged"
    exports_dir = out_root / "exports"
    images_dir = out_root / "images"

    if out_root.exists():
        shutil.rmtree(out_root)
    staged_dir.mkdir(parents=True)
    exports_dir.mkdir(parents=True)
    images_dir.mkdir(parents=True)

    stats = Counter()
    before_tokens_text, after_tokens_text = [], []
    before_tokens_vlm, after_tokens_vlm = [], []

    stage1_splits: dict[str, list[dict[str, Any]]] = {"train": [], "valid": [], "test_ood": []}
    stage2_splits: dict[str, list[dict[str, Any]]] = {"train": [], "valid": [], "test_ood": []}

    row_idx = 0
    for p in sorted(v4_root.rglob("*.jsonl")):
        rel_batch = p.parent.name
        is_media = p.name == "media_examples.jsonl"
        out_rows: list[dict[str, Any]] = []

        for ln, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row_idx += 1
            raw = json.loads(line)
            rec = copy.deepcopy(raw.get("record", raw))
            meta = raw if "record" in raw else {}

            before_tok = len(json.dumps(rec, ensure_ascii=False)) / 3.8
            (before_tokens_vlm if is_media else before_tokens_text).append(before_tok)

            sys_txt_old = rec["messages"][0].get("content", "")
            persona = _detect_persona(sys_txt_old)
            dev_lang = _detect_device_lang(sys_txt_old, meta)
            lang = _norm_lang(meta, dev_lang)
            split = _norm_split(meta)
            sid = str(meta.get("synthetic_id") or f"V4_{rel_batch}_{ln:03d}")
            btag = str(meta.get("behavior_tag") or meta.get("scenario_tag") or rel_batch)
            modality = str(meta.get("modality") or ("vlm_direct" if is_media else "text"))

            for m in rec["messages"]:
                if m.get("role") == "user" and "images" in m:
                    if "images" not in rec:
                        rec["images"] = list(m["images"])
                    del m["images"]
                    stats["removed_duplicate_user_images"] += 1
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    m.pop("content", None)
                    for tc in m["tool_calls"]:
                        if isinstance(tc["function"]["arguments"], str):
                            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
                            stats["normalized_str_args_to_dict"] += 1

            if is_media and rec.get("images"):
                new_imgs: list[str] = []
                for rel_im in rec["images"]:
                    src_im = p.parent / rel_im
                    dst_name = f"{rel_batch}_{Path(rel_im).name}"
                    dst_im = images_dir / dst_name
                    if src_im.exists() and not dst_im.exists():
                        shutil.copy2(src_im, dst_im)
                    new_imgs.append(f"images/{dst_name}")
                rec["images"] = new_imgs

            ct_line, f_date, f_tz = _infer_current_time_line(rec, row_idx)
            if persona != "vision_batch" and not SYS_TIME_LINE_RE.search(sys_txt_old):
                stats["injected_current_time"] += 1
            rec["messages"][0]["content"] = build_v4_1_system_prompt(
                persona, dev_lang, None if persona == "vision_batch" else ct_line
            )

            if persona == "vision_batch":
                rec.pop("tools", None)
            else:
                rec["tools"] = copy.deepcopy(TOOL_SPECS_V4_1)

            if _fix_snapshot_id_to_ref(rec["messages"]):
                stats["fixed_snapshot_id_to_ref"] += 1
            stats["fixed_ungrounded_ws_refs"] += _ensure_snapshot_for_ws_proposals(rec["messages"], sid)

            rep = _repair_scheduling_checks(rec["messages"], f_date, f_tz, sid, lang)
            stats["repaired_scheduling_checks"] += rep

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

            after_tok = len(json.dumps(rec, ensure_ascii=False)) / 3.8
            (after_tokens_vlm if is_media else after_tokens_text).append(after_tok)

            wrapped = {
                "synthetic_id": sid,
                "target_split": split,
                "behavior_tag": btag,
                "language": lang,
                "modality": modality,
                "provenance": str(meta.get("provenance") or f"v4_1_sanitized:{rel_batch}"),
                "record": rec,
            }
            out_rows.append(wrapped)

            if is_media:
                stage2_splits[split].append(_to_mlx_export(rec, is_vlm=True))
            else:
                stage1_splits[split].append(_to_mlx_export(rec, is_vlm=False))

            stats["total_rows"] += 1

        out_file = staged_dir / f"{rel_batch}_{p.name}"
        with out_file.open("w", encoding="utf-8", newline="\n") as fh:
            for r in out_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    for sp, rows in stage1_splits.items():
        fp = exports_dir / f"stage1_text_{sp}_mlx.jsonl"
        with fp.open("w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    for sp, rows in stage2_splits.items():
        fp = exports_dir / f"stage2_vlm_{sp}_mlx.jsonl"
        with fp.open("w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "stats": dict(stats),
        "stage1_text_counts": {k: len(v) for k, v in stage1_splits.items()},
        "stage2_vlm_counts": {k: len(v) for k, v in stage2_splits.items()},
        "images_copied": len(list(images_dir.glob("*"))),
        "token_reduction": {
            "text_avg_before": round(sum(before_tokens_text) / len(before_tokens_text), 1),
            "text_avg_after": round(sum(after_tokens_text) / len(after_tokens_text), 1),
            "text_p95_after": round(sorted(after_tokens_text)[int(len(after_tokens_text) * 0.95)], 1),
            "vlm_avg_before": round(sum(before_tokens_vlm) / len(before_tokens_vlm), 1),
            "vlm_avg_after": round(sum(after_tokens_vlm) / len(after_tokens_vlm), 1),
            "tool_specs_chars_after": len(json.dumps(TOOL_SPECS_V4_1)),
        },
    }
    (out_root / "v4_1_assembly_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
