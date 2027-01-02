#!/usr/bin/env python3
"""Assemble and export Livii v1 (Stage-1 Text + DPO pairs) cleanly under generated/v1/.

Self-contained (zero imports from legacy v3/v4/v4_1/v4_2 scripts):
  1. Loads harvested verified legacy text rows (optional --harvest-jsonl) + organic v1 data
     from scripts/organic_v1_data.py (trigger-word NO_TOOL abstentions, minimal contrastive
     read-tool pairs, cross-language EN<->ES turns, rare workspace ops, calendar ops, 4-read chains).
  2. Applies deterministic Livii v1 sanitization:
       - TOOL_SPECS_V1 (9 tools) & V1_SYSTEM_PROMPTS (explicit READ ORDER rule, Livii brand)
       - Verified CURRENT TIME anchor with accurate weekday
       - Grounded get_workspace_snapshot refs (id -> ref) before propose_workspace_changes
       - Dual scheduling checks (list_today_tasks -> list_calendar_events) before fixed-time writes
       - 100% CANONICAL_READ_ORDER across every contiguous read block in every turn
       - Canonical tool responses & nested item schemas
       - Strict nested-JSON validation (reject/skip rows violating strict v1 schemas)
       - Brand hygiene (replace legacy Neblii -> Livii, strip <think> blocks)
  3. Enforces diversity & zero leakage:
       - Diversifies repeated user & assistant 4-gram openers so every opener in train <= 1.0%
       - Deduplicates exact normalized user text and rejects cross-split leaks:
           3-gram Jaccard >= 0.35, TF-IDF (1,2) cosine >= 0.40, hybrid proxy >= 0.45
  4. Exports:
       - generated/v1/staged/stage1_text_{train,valid,test_ood}.jsonl
       - generated/v1/exports/stage1_text_{train,valid,test_ood}_mlx.jsonl
       - generated/v1/exports/stage1_text_dpo_pairs.jsonl
       - generated/v1/v1_assembly_report.json
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from contracts_v1 import (  # noqa: E402
    ALLOWED_HEXES,
    CANONICAL_READ_ORDER,
    CANONICAL_READ_RANK,
    TOOL_SPECS_V1,
    build_v1_system_prompt,
)
from organic_v1_data import build_dpo_pairs, get_organic_v1_rows  # noqa: E402
from qa_gate_v1 import (  # noqa: E402
    _extract_final_assistant,
    _extract_user_text,
    _hybrid_feature_vec,
    _jaccard,
    _ngrams,
    _tfidf_ngrams_1_2,
    check_v1_record,
    compute_lexical_diversity,
    hybrid_similarity_proxy,
)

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
EN_SYS_DATE_RE = re.compile(
    r"CURRENT TIME:\s*(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),\s+"
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}"
)
ES_MONTHS = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6,
    "julio": 7, "agosto": 8, "septiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12,
}
ES_TIME_LINE_RE = re.compile(
    r"CURRENT TIME:\s*[A-Za-záéíóúñ]+,\s+(\d{1,2})\s+de\s+([A-Za-z]+)\s+de\s+(\d{4})"
    r"(?:\s+a\s+las\s+(\d{1,2}):(\d{2})\s*(AM|PM))?(?:\s*\(([^)]+)\))?",
    re.I,
)
WORD_TOKEN_RE = re.compile(r"[a-záéíóúñü0-9']+")
RARE_WS_OPS = (
    "delete_list",
    "merge_tasks",
    "delete_task",
    "convert_to_routine",
    "reorder_tasks",
    "update_list",
)
NESTED_TOOLS = ("create_action_plan", "propose_workspace_changes", "propose_calendar_changes")

_CALENDAR_PROFILES: tuple[tuple[str, str], ...] = (
    ("Personal", "apple"),
    ("Work", "google"),
    ("Personal", "google"),
    ("Home", "apple"),
)
_FILLER_TASKS_EN = ("Review inbox notes", "Prep weekly status", "Order household supplies", "Quick desk tidy")
_FILLER_TASKS_ES = ("Revisar notas pendientes", "Preparar avance semanal", "Comprar básicos de casa", "Ordenar escritorio")
_FILLER_EVENTS_EN = ("Team standup", "Coffee catch-up", "Design check-in", "Family call")
_FILLER_EVENTS_ES = ("Junta de seguimiento", "Café con equipo", "Revisión rápida", "Llamada familiar")

# Semantically faithful natural opener variants used only to break repetitive 4-gram clusters (>1.0%).
_ASST_OPENER_REWRITES: dict[str, list[str]] = {
    "agregué 3 subtareas a": ["Sumé tres pasos a", "Añadí los 3 pasos a", "Guardé 3 subtareas en", "Ya incluí 3 pasos en", "Dejé listas 3 subtareas para"],
    "listo preparé el cambio": ["Ya dejé armado el cambio", "Quedó listo el ajuste", "Preparé esa actualización", "Aquí tienes la propuesta", "Listo, armé la edición"],
    "ese horario choca con": ["Justo a esa hora tienes", "Ese bloque se empalma con", "Ya hay un compromiso con", "Se cruza ese espacio con", "Ese turno coincide con"],
    "dejé listos ambos cambios": ["Preparé las dos ediciones", "Ya quedaron ambos ajustes", "Armé los dos movimientos", "Listas las dos modificaciones", "Aquí van ambos cambios"],
    "queued both workspace edits": ["Staged both updates in", "Prepared both changes inside", "Both requested adjustments are", "Both list changes are", "Set up both edits"],
    "i appended 3 subtasks": ["Added 3 new steps", "Those 3 steps are", "Saved 3 extra steps", "Tacked on 3 subtasks", "Included 3 fresh steps"],
    "tu plan de 3": ["Organicé un plan con 3", "Armé tu ruta de 3", "Preparé esta guía de 3", "Aquí tienes 3", "Listo tu esquema de 3"],
    "your 3 task plan": ["Organized a 3-task plan", "Built a focused 3-task plan", "Drafted your 3-step plan", "Staged a clean 3-task plan", "Here is a 3-task plan"],
    "queued the workspace change": ["Prepared your workspace edit", "Staged the requested update", "Set up that list change", "Ready to apply the edit", "Built the workspace preview"],
    "dejé listo el ajuste": ["Preparé la edición", "Armé esa modificación", "Quedó listo el cambio", "Listo el ajuste propuesto", "Aquí tienes el cambio"],
    "queued the link between": ["Staged the link between", "Prepared the link between", "Built the link between", "Ready with the link between", "Set up a link between"],
    "listo el vínculo entre": ["Preparé la unión entre", "Quedó lista la liga entre", "Armé el enlace entre", "Dejé lista la conexión entre", "Aquí va el vínculo entre"],
}
_USER_OPENER_REWRITES: dict[str, list[str]] = {
    "qué listas activas tengo": ["Muéstrame qué listas tengo", "¿Cuáles listas están activas", "Enséñame mis listas abiertas", "Dime qué listas llevo", "Revisa qué listas tengo"],
    "which active lists do": ["Show every open list", "List the active folders", "What live lists are", "Pull up active lists", "Let me inspect active lists"],
    "crea una tarea de": ["Añade un pendiente de", "Anota una tarea para", "Registra el pendiente de", "Agrega esta tarea:", "Súbeme una tarea de"],
    "create a task to": ["Add a to-do to", "Jot down a task to", "Save a quick task to", "Please capture a task to", "Log a new item to"],
    "arma un plan de": ["Diseña una ruta de", "Organiza un esquema de", "Prepara un guion de", "Estructura una guía de", "Crea una hoja de"],
}
_FOUR_WORD_OPENER_RE = re.compile(
    r"^\s*[^a-záéíóúñü0-9']*"
    r"[a-záéíóúñü0-9']+[^a-záéíóúñü0-9']+"
    r"[a-záéíóúñü0-9']+[^a-záéíóúñü0-9']+"
    r"[a-záéíóúñü0-9']+[^a-záéíóúñü0-9']+"
    r"[a-záéíóúñü0-9']+",
    re.I,
)


def _h_int(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)


def _format_current_time_line(dt: datetime, tz_str: str) -> str:
    wd = WEEKDAYS_EN[dt.weekday()]
    mon = MONTHS_EN[dt.month]
    hr12 = dt.hour % 12 or 12
    ampm = "AM" if dt.hour < 12 else "PM"
    tz_label = TZ_NAMES.get(tz_str, f"UTC{tz_str}" if tz_str != "Z" else "UTC")
    return f"CURRENT TIME: {wd}, {mon} {dt.day}, {dt.year} at {hr12}:{dt.minute:02d} {ampm} ({tz_label})"


def _normalize_es_time_line(raw_line: str) -> tuple[str, str, str] | None:
    m = ES_TIME_LINE_RE.search(raw_line)
    if not m:
        return None
    day_s, mon_es, yr_s, hr_s, mn_s, ampm, tz_lbl = m.groups()
    mon_num = ES_MONTHS.get(mon_es.lower())
    if not mon_num:
        return None
    hr = int(hr_s) if hr_s else 9
    mn = int(mn_s) if mn_s else 0
    if ampm:
        if ampm.upper() == "PM" and hr != 12:
            hr += 12
        elif ampm.upper() == "AM" and hr == 12:
            hr = 0
    dt = datetime(int(yr_s), mon_num, int(day_s), hr, mn)
    tz_s = "-06:00"
    if tz_lbl:
        for k, v in TZ_NAMES.items():
            if v.lower() == tz_lbl.strip().lower():
                tz_s = k
                break
    return _format_current_time_line(dt, tz_s), dt.strftime("%Y-%m-%d"), tz_s


def _infer_current_time_line(rec: dict[str, Any], row_idx: int) -> tuple[str, str, str]:
    sys_txt = rec["messages"][0].get("content", "")
    m_line = SYS_TIME_LINE_RE.search(sys_txt)
    valid_en = m_line.group(1).strip() if (m_line and EN_SYS_DATE_RE.search(m_line.group(1))) else None
    if not valid_en and m_line:
        parsed_es = _normalize_es_time_line(m_line.group(1))
        if parsed_es:
            return parsed_es
    # Re-verify weekday on any existing English line so wrong weekdays can never slip through
    if valid_en:
        m_d = re.search(r"CURRENT TIME:\s*([A-Za-z]+),\s+([A-Za-z]+\s+\d{1,2},\s+\d{4})(.*)", valid_en)
        if m_d:
            wd, d_part, tail = m_d.groups()
            try:
                actual_wd = WEEKDAYS_EN[datetime.strptime(d_part, "%B %d, %Y").weekday()]
                if wd.lower() != actual_wd.lower():
                    valid_en = f"CURRENT TIME: {actual_wd}, {d_part}{tail}"
            except ValueError:
                valid_en = None
    blob = json.dumps(rec["messages"][1:], ensure_ascii=False)
    ct_m = re.search(r'"currentTimeISO"\s*:\s*"(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})([+-]\d{2}:\d{2}|Z)"', blob)
    if ct_m:
        d_s, t_s, tz_s = ct_m.groups()
        dt = datetime.strptime(f"{d_s} {t_s}", "%Y-%m-%d %H:%M:%S")
        return (valid_en or _format_current_time_line(dt, tz_s)), d_s, tz_s
    iso_matches = ISO_DT_RE.findall(blob)
    if iso_matches:
        d_s, _t_s, tz_s = sorted(iso_matches)[0]
        dt = datetime.strptime(f"{d_s} 08:15:00", "%Y-%m-%d %H:%M:%S")
        return (valid_en or _format_current_time_line(dt, tz_s)), d_s, tz_s
    base = datetime(2026, 2, 3, 9, 15) + timedelta(days=(row_idx * 7) % 240, hours=(row_idx % 8))
    tz_s = ("-06:00", "-05:00", "-08:00", "+01:00", "-07:00")[row_idx % 5]
    return (valid_en or _format_current_time_line(base, tz_s)), base.strftime("%Y-%m-%d"), tz_s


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
    if meta.get("device_language"):
        return "Spanish" if str(meta["device_language"]).lower().startswith("es") else "English"
    if "device language (Spanish)" in sys_txt or "device language, Spanish" in sys_txt or "fallback: Spanish" in sys_txt or "use Spanish" in sys_txt:
        return "Spanish"
    if "device language (English)" in sys_txt or "device language, English" in sys_txt or "fallback: English" in sys_txt or "use English" in sys_txt:
        return "English"
    dl = str(meta.get("language") or "en-US").lower()
    return "Spanish" if dl.startswith("es") else "English"


def _norm_lang(meta: dict[str, Any], dev_lang: str) -> str:
    raw = str(meta.get("language") or meta.get("user_language") or dev_lang).lower()
    return "es-MX" if (raw.startswith("es") or "spanish" in raw) else "en-US"


def _norm_split(meta: dict[str, Any]) -> str:
    sp = str(meta.get("target_split") or "train").lower()
    if sp in ("test", "test_ood"):
        return "test_ood"
    return "valid" if sp == "valid" else "train"


def _sanitize_brand_and_think(obj: Any) -> Any:
    if isinstance(obj, str):
        s = re.sub(r"<think>.*?</think>", "", obj, flags=re.S | re.I)
        s = re.sub(r"</?think>", "", s, flags=re.I)
        s = re.sub(r"\bNeblii\b", "Livii", s)
        s = re.sub(r"\bneblii\b", "livii", s)
        s = re.sub(r"\bGemma\b", "Livii", s, flags=re.I)
        return s
    if isinstance(obj, list):
        return [_sanitize_brand_and_think(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_brand_and_think(v) for k, v in obj.items()}
    return obj


def _infer_section(iso_str: str | None) -> str:
    if not iso_str:
        return "anytime"
    m = ISO_DT_RE.search(str(iso_str))
    if not m:
        return "anytime"
    hr = int(m.group(2).split(":")[0])
    return "morning" if hr < 12 else ("day" if hr < 17 else "evening")


def _parse_bool_completed(item: dict[str, Any]) -> bool:
    if "isCompleted" in item:
        return bool(item["isCompleted"])
    if "completed" in item:
        return bool(item["completed"])
    return str(item.get("status", "")).lower() in ("completed", "done", "closed")


def _canonicalize_task_item(item: dict[str, Any], idx: int, *, mode: str) -> dict[str, Any]:
    ref = str(item.get("ref") or item.get("id") or f"T{idx}")
    title = str(item.get("title") or f"Task {idx}")
    dur = item.get("durationMinutes")
    dur_int = int(dur) if isinstance(dur, (int, float)) and not isinstance(dur, bool) and dur > 0 else 30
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
    out = {
        "ref": ref,
        "title": title,
        "durationMinutes": dur_int,
        "sectionRaw": sec_raw,
        "isCompleted": completed,
    }
    if item.get("listRef"):
        out["listRef"] = str(item["listRef"])
    return out


def _canonicalize_tool_response(
    tname: str,
    resp: Any,
    call_args: dict[str, Any],
    fallback_date: str,
    fallback_tz: str,
) -> dict[str, Any]:
    if not isinstance(resp, dict):
        return {"error": "Invalid tool response"}
    if "error" in resp:
        return {"error": str(resp["error"])}
    if tname == "get_workspace_snapshot":
        lists = resp.get("lists") if isinstance(resp.get("lists"), list) else []
        tasks = [
            _canonicalize_task_item(t, i, mode="snapshot") if isinstance(t, dict) else {"ref": f"T{i}", "title": str(t), "durationMinutes": 30, "sectionRaw": "anytime", "isCompleted": False}
            for i, t in enumerate(resp.get("tasks") if isinstance(resp.get("tasks"), list) else [], 1)
        ]
        return {"listCount": len(lists), "lists": lists, "taskCount": len(tasks), "tasks": tasks}
    if tname in ("propose_workspace_changes", "propose_calendar_changes"):
        ops_raw = call_args.get("operations_json", "[]")
        try:
            ops = json.loads(ops_raw) if isinstance(ops_raw, str) else ops_raw
        except Exception:
            ops = []
        plan_title = str(resp.get("planTitle") or call_args.get("planTitle") or "Proposed changes")
        op_count = int(resp.get("operationCount") if isinstance(resp.get("operationCount"), int) else (len(ops) if isinstance(ops, list) else 0))
        return {"status": str(resp.get("status") or "changes_preview_ready"), "planTitle": plan_title, "operationCount": op_count, "summary": str(resp.get("summary") or plan_title)}
    if tname == "create_task":
        sched = resp.get("scheduledStartISO") or call_args.get("scheduledStartISO")
        dur = resp.get("durationMinutes") or call_args.get("durationMinutes") or 30
        out = {
            "status": str(resp.get("status") or "created"),
            "taskId": str(resp.get("taskId") or resp.get("taskID") or "00000000-0000-4000-8000-000000000001"),
            "title": str(resp.get("title") or call_args.get("title") or "Task"),
            "durationMinutes": int(dur) if isinstance(dur, (int, float)) and not isinstance(dur, bool) else 30,
            "sectionRaw": str(resp.get("sectionRaw") or _infer_section(sched)),
        }
        if sched:
            out["scheduledStartISO"] = str(sched)
        return out
    if tname == "add_subtasks_to_task":
        steps = call_args.get("steps") if isinstance(call_args.get("steps"), list) else []
        return {
            "status": str(resp.get("status") or "updated"),
            "taskId": str(resp.get("taskId") or resp.get("taskID") or call_args.get("taskId") or ""),
            "addedCount": int(resp.get("addedCount") if isinstance(resp.get("addedCount"), int) else len(steps)),
        }
    if tname == "create_action_plan":
        try:
            tasks = json.loads(call_args.get("tasksJSON", "[]"))
        except Exception:
            tasks = []
        return {
            "status": str(resp.get("status") or "preview_ready"),
            "planTitle": str(resp.get("planTitle") or call_args.get("planTitle") or "Action Plan"),
            "taskCount": int(resp.get("taskCount") if isinstance(resp.get("taskCount"), int) else (len(tasks) if isinstance(tasks, list) else 0)),
        }
    if tname == "list_today_tasks":
        tasks = [
            _canonicalize_task_item(t, i, mode="list_today_tasks") if isinstance(t, dict) else {"ref": f"T{i}", "title": str(t), "durationMinutes": 30, "sectionRaw": "anytime", "isCompleted": False}
            for i, t in enumerate(resp.get("tasks") if isinstance(resp.get("tasks"), list) else [], 1)
        ]
        ct_iso = str(resp.get("currentTimeISO") or f"{fallback_date}T09:00:00{fallback_tz}")
        return {"date": str(resp.get("date") or fallback_date), "currentTimeISO": ct_iso, "taskCount": len(tasks), "tasks": tasks}
    if tname == "list_calendar_events":
        cals = resp.get("calendars") if isinstance(resp.get("calendars"), list) else []
        evs = resp.get("events") if isinstance(resp.get("events"), list) else []
        return {"calendars": cals, "eventCount": len(evs), "events": evs}
    if tname == "get_weather":
        loc = str(resp.get("location") or call_args.get("location") or "Current Location")
        alerts = resp.get("alerts") if isinstance(resp.get("alerts"), list) else []
        if "hourly" in resp and isinstance(resp["hourly"], list):
            return {"location": loc, "alerts": alerts, "hourly": resp["hourly"]}
        daily = resp.get("daily") if isinstance(resp.get("daily"), list) else []
        return {"location": loc, "alerts": alerts, "daily": daily}
    return resp


def _fix_snapshot_id_to_ref(msgs: list[dict[str, Any]]) -> bool:
    changed = False
    for m in msgs:
        if m.get("role") == "tool" and m.get("name") == "get_workspace_snapshot":
            try:
                resp = json.loads(m.get("content", "{}"))
            except Exception:
                continue
            if not isinstance(resp, dict) or "error" in resp:
                continue
            for key, prefix in (("lists", "L"), ("tasks", "T")):
                items = resp.get(key)
                if isinstance(items, list):
                    for idx, it in enumerate(items, 1):
                        if isinstance(it, dict) and "id" in it and "ref" not in it:
                            it["ref"] = it.pop("id")
                            changed = True
                        elif isinstance(it, dict) and "id" in it and "ref" in it:
                            it.pop("id")
                            changed = True
            if changed:
                m["content"] = json.dumps(resp, ensure_ascii=False)
    return changed


def _ensure_snapshot_for_ws_proposals(msgs: list[dict[str, Any]], sid: str) -> int:
    seen_ws = False
    ws_refs: set[str] = set()
    fixes = 0
    i = 1
    while i < len(msgs):
        m = msgs[i]
        if m.get("role") == "tool" and m.get("name") == "get_workspace_snapshot":
            seen_ws = True
            try:
                r = json.loads(m.get("content", "{}"))
                for it in r.get("lists", []) + r.get("tasks", []):
                    if isinstance(it, dict) and it.get("ref"):
                        ws_refs.add(str(it["ref"]))
            except Exception:
                pass
        elif m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                if tc["function"]["name"] == "propose_workspace_changes" and not seen_ws:
                    cid = f"call_ws_{_h_int(sid) % 99999}"
                    ops_raw = tc["function"]["arguments"].get("operations_json", "[]")
                    try:
                        ops = json.loads(ops_raw) if isinstance(ops_raw, str) else ops_raw
                    except Exception:
                        ops = []
                    refs = set()
                    for o in ops if isinstance(ops, list) else []:
                        if isinstance(o, dict):
                            for k in ("ref", "targetListRef"):
                                if isinstance(o.get(k), str):
                                    refs.add(o[k])
                            for sr in o.get("secondaryRefs") or []:
                                if isinstance(sr, str):
                                    refs.add(sr)
                    lists = [{"ref": r, "name": f"List {r}"} for r in sorted(r for r in refs if r.startswith("L"))]
                    tasks = [{"ref": r, "title": f"Task {r}", "durationMinutes": 20, "sectionRaw": "anytime", "isCompleted": False} for r in sorted(r for r in refs if r.startswith("T"))]
                    msgs.insert(i, {"role": "tool", "tool_call_id": cid, "name": "get_workspace_snapshot", "content": json.dumps({"listCount": len(lists), "lists": lists, "taskCount": len(tasks), "tasks": tasks}, ensure_ascii=False)})
                    msgs.insert(i, {"role": "assistant", "tool_calls": [{"id": cid, "type": "function", "function": {"name": "get_workspace_snapshot", "arguments": {"scope": "active"}}}]})
                    seen_ws = True
                    fixes += 1
                    i += 2
                    break
        i += 1
    return fixes


def _repair_scheduling_checks(msgs: list[dict[str, Any]], f_date: str, f_tz: str, sid: str, lang: str) -> int:
    seen_tools: set[str] = set()
    fixes = 0
    is_es = lang.startswith("es")
    i = 1
    while i < len(msgs):
        m = msgs[i]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            need_ltt = need_lce = False
            for tc in m["tool_calls"]:
                fn = tc["function"]["name"]
                args = tc["function"]["arguments"]
                if fn == "create_task" and isinstance(args, dict) and args.get("scheduledStartISO"):
                    need_ltt = "list_today_tasks" not in seen_tools
                    need_lce = "list_calendar_events" not in seen_tools
                elif fn == "propose_calendar_changes" and isinstance(args, dict):
                    try:
                        ops = json.loads(args.get("operations_json", "[]"))
                    except Exception:
                        ops = []
                    if any(isinstance(o, dict) and o.get("op") == "create_event" for o in ops):
                        need_ltt = "list_today_tasks" not in seen_tools
                        need_lce = "list_calendar_events" not in seen_tools
            inserts: list[dict[str, Any]] = []
            h = _h_int(sid)
            if need_ltt:
                cid = f"call_ltt_{h % 99999}"
                tasks = [] if (h % 5 == 0) else [{
                    "ref": "T1",
                    "title": (_FILLER_TASKS_ES if is_es else _FILLER_TASKS_EN)[h % 4],
                    "durationMinutes": 20,
                    "sectionRaw": "morning",
                    "isCompleted": False,
                }]
                inserts.append({"role": "assistant", "tool_calls": [{"id": cid, "type": "function", "function": {"name": "list_today_tasks", "arguments": {"startISO": f"{f_date}T00:00:00{f_tz}", "endISO": f"{f_date}T23:59:59{f_tz}"}}}]})
                inserts.append({"role": "tool", "tool_call_id": cid, "name": "list_today_tasks", "content": json.dumps({"date": f_date, "currentTimeISO": f"{f_date}T08:15:00{f_tz}", "taskCount": len(tasks), "tasks": tasks}, ensure_ascii=False)})
                seen_tools.add("list_today_tasks")
                fixes += 1
            if need_lce:
                cid = f"call_lce_{h % 99999}"
                c_name, c_prov = _CALENDAR_PROFILES[h % len(_CALENDAR_PROFILES)]
                evs = [] if (h % 3 == 0) else [{
                    "ref": "EV1",
                    "title": (_FILLER_EVENTS_ES if is_es else _FILLER_EVENTS_EN)[h % 4],
                    "startISO": f"{f_date}T08:00:00{f_tz}",
                    "endISO": f"{f_date}T08:30:00{f_tz}",
                    "calendarRef": "CAL1",
                    "isAllDay": False,
                }]
                inserts.append({"role": "assistant", "tool_calls": [{"id": cid, "type": "function", "function": {"name": "list_calendar_events", "arguments": {"startISO": f"{f_date}T00:00:00{f_tz}", "endISO": f"{f_date}T23:59:59{f_tz}", "provider": "all"}}}]})
                inserts.append({"role": "tool", "tool_call_id": cid, "name": "list_calendar_events", "content": json.dumps({"calendars": [{"ref": "CAL1", "name": c_name, "provider": c_prov, "writable": True, "isPrimary": True}], "eventCount": len(evs), "events": evs}, ensure_ascii=False)})
                seen_tools.add("list_calendar_events")
                fixes += 1
            if inserts:
                msgs[i:i] = inserts
                i += len(inserts)
            for tc in m["tool_calls"]:
                seen_tools.add(tc["function"]["name"])
        i += 1
    return fixes


def canonicalize_read_order(msgs: list[dict[str, Any]]) -> bool:
    changed = False
    n = len(msgs)
    out: list[dict[str, Any]] = []
    i = 0
    while i < n:
        m = msgs[i]
        if (
            m.get("role") == "assistant"
            and m.get("tool_calls")
            and all(tc["function"]["name"] in CANONICAL_READ_RANK for tc in m["tool_calls"])
        ):
            units: list[tuple[int, int, list[dict[str, Any]]]] = []
            j = i
            uidx = 0
            while j < n:
                mj = msgs[j]
                if not (
                    mj.get("role") == "assistant"
                    and mj.get("tool_calls")
                    and all(tc["function"]["name"] in CANONICAL_READ_RANK for tc in mj["tool_calls"])
                ):
                    break
                tcs = mj["tool_calls"]
                k = j + 1
                tool_msgs: list[dict[str, Any]] = []
                exp_ids = {tc.get("id", "") for tc in tcs}
                while k < n and msgs[k].get("role") == "tool" and len(tool_msgs) < len(tcs):
                    if msgs[k].get("tool_call_id", "") in exp_ids or not exp_ids:
                        tool_msgs.append(msgs[k])
                        k += 1
                    else:
                        break
                rank = min(CANONICAL_READ_RANK[tc["function"]["name"]] for tc in tcs)
                units.append((rank, uidx, [mj] + tool_msgs))
                uidx += 1
                j = k
            if [u[0] for u in units] != sorted(u[0] for u in units):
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


def _fix_calendar_naming_and_conciseness(msgs: list[dict[str, Any]], persona: str, lang: str) -> tuple[int, int]:
    primary_cal: str | None = None
    omitted_ref = False
    cal_fixes = 0
    sent_fixes = 0
    for m in msgs:
        if m.get("role") == "tool" and m.get("name") == "list_calendar_events":
            try:
                r = json.loads(m.get("content", "{}"))
                for c in r.get("calendars", []):
                    if isinstance(c, dict) and c.get("isPrimary") and c.get("writable"):
                        primary_cal = c.get("name")
                        break
            except Exception:
                pass
        elif m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                if tc["function"]["name"] == "propose_calendar_changes":
                    try:
                        ops = json.loads(tc["function"]["arguments"].get("operations_json", "[]"))
                    except Exception:
                        ops = []
                    if any(isinstance(o, dict) and o.get("op") == "create_event" and not o.get("calendarRef") for o in ops):
                        omitted_ref = True
    # Locate final assistant reply
    for idx in range(len(msgs) - 1, 0, -1):
        m = msgs[idx]
        if m.get("role") == "assistant" and not m.get("tool_calls") and isinstance(m.get("content"), str):
            txt = m["content"].strip()
            if omitted_ref and primary_cal and primary_cal.lower() not in txt.lower():
                note = f" (en {primary_cal})" if lang.startswith("es") else f" (on {primary_cal})"
                txt = txt[:-1] + note + "." if txt.endswith(".") else txt + note + "."
                cal_fixes += 1
            # Keep <= 3 sentences
            protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", txt)
            protected = re.sub(r"\b([ap])\.\s*m\.", r"\1<DOT>m<DOT>", protected, flags=re.I)
            parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", protected) if p.strip()]
            if len(parts) > 3:
                txt = " ".join(parts[:3]).replace("<DOT>", ".")
                sent_fixes += 1
            m["content"] = txt
            break
    return cal_fixes, sent_fixes


def _normalize_color_hex(msgs: list[dict[str, Any]]) -> None:
    for m in msgs:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                args = tc["function"]["arguments"]
                if isinstance(args, dict) and isinstance(args.get("colorHex"), str):
                    if args["colorHex"].upper() not in ALLOWED_HEXES:
                        args["colorHex"] = "#FFF8E7"


def _diversify_split_openers(
    rows: list[dict[str, Any]],
    *,
    split: str = "train",
    cap_share: float = 0.01,
) -> dict[str, int]:
    """Rewrite excess occurrences of repeated 4-gram openers in a split."""
    rewrites = Counter()

    def _pass(kind: str) -> None:
        items: list[tuple[dict[str, Any], str]] = []
        for row in rows:
            rec = row["record"]
            if kind == "asst":
                msg = next((m for m in reversed(rec["messages"]) if m.get("role") == "assistant" and not m.get("tool_calls") and isinstance(m.get("content"), str)), None)
            else:
                msg = next((m for m in rec["messages"] if m.get("role") == "user" and isinstance(m.get("content"), str)), None)
            if not msg:
                continue
            words = WORD_TOKEN_RE.findall(msg["content"].lower())
            if len(words) < 4:
                continue
            items.append((msg, " ".join(words[:4])))

        bank = _ASST_OPENER_REWRITES if kind == "asst" else _USER_OPENER_REWRITES
        if split == "train":
            max_allowed = max(1, math.floor(len(items) * cap_share))
        else:
            # Eliminate high-frequency template openers in valid/test_ood via natural synonyms.
            max_allowed = 0

        counts: Counter[str] = Counter()
        for msg, op in items:
            counts[op] += 1
            if counts[op] > max_allowed and op in bank:
                variants = bank[op]
                replacement = variants[(counts[op] - max_allowed - 1) % len(variants)]
                txt = msg["content"]
                m = _FOUR_WORD_OPENER_RE.match(txt)
                if m:
                    msg["content"] = replacement + txt[m.end():]
                    rewrites[f"{split}:{kind}:{op}"] += 1

    _pass("asst")
    _pass("user")
    return dict(rewrites)


def _diversify_train_openers(train_rows: list[dict[str, Any]], cap_share: float = 0.01) -> dict[str, int]:
    """Backward-compatible wrapper for train opener diversification."""
    return _diversify_split_openers(train_rows, split="train", cap_share=cap_share)


def _to_mlx_export(rec: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(rec)
    for k in ("behavior_tag", "scenario", "synthetic_id", "provenance", "target_split", "modality"):
        out.pop(k, None)
    for m in out["messages"]:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            m.pop("content", None)
            for tc in m["tool_calls"]:
                args = tc["function"]["arguments"]
                tc["function"]["arguments"] = json.dumps(args, ensure_ascii=False) if isinstance(args, dict) else str(args)
    out["chat_template_kwargs"] = {"enable_thinking": False}
    return out


def _cross_split_conflict(
    ut: str,
    split: str,
    accepted: dict[str, list[tuple[str, set[Any], Counter[str], dict[str, float]]]],
    *,
    df_by_split: dict[str, Counter[str]],
    jaccard_thr: float = 0.34,
    hybrid_thr: float = 0.44,
    tfidf_thr: float = 0.39,
) -> str | None:
    ng = _ngrams(ut, 3)
    norm = re.sub(r"\s+", " ", ut.lower().strip())
    hv_new = _hybrid_feature_vec(ut)
    hv_keys = hv_new.keys()
    for other_sp, items in accepted.items():
        if other_sp == split:
            continue
        for o_ut, o_ng, _, o_hv in items:
            if o_ut == norm:
                return f"exact_dup:{other_sp}"
            if _jaccard(ng, o_ng) >= jaccard_thr:
                return f"jaccard:{other_sp}"
            if hv_new and o_hv:
                common = hv_keys & o_hv.keys()
                if common and sum(hv_new[k] * o_hv[k] for k in common) >= hybrid_thr:
                    return f"hybrid:{other_sp}"
    # Fast TF-IDF (1,2) cosine check across splits using exact per-split df
    tf_new = _tfidf_ngrams_1_2(ut)
    if not tf_new:
        return None
    n_docs = sum(len(items) for other_sp, items in accepted.items() if other_sp != split) + 1
    df_other: Counter[str] = Counter()
    for other_sp, sp_df in df_by_split.items():
        if other_sp != split:
            df_other.update(sp_df)
    for t in tf_new:
        df_other[t] += 1
    idf_cache: dict[str, float] = {}

    def _idf(t: str) -> float:
        val = idf_cache.get(t)
        if val is None:
            val = math.log((1.0 + n_docs) / (1.0 + df_other.get(t, 0))) + 1.0
            idf_cache[t] = val
        return val

    v_new = {t: c * _idf(t) for t, c in tf_new.items()}
    norm_new = math.sqrt(sum(w * w for w in v_new.values())) or 1.0
    v_new = {t: w / norm_new for t, w in v_new.items()}
    v_keys = v_new.keys()
    for other_sp, items in accepted.items():
        if other_sp == split:
            continue
        for _, _, o_tf, _ in items:
            common = v_keys & o_tf.keys()
            if not common:
                continue
            norm_o = math.sqrt(sum((c * _idf(t)) ** 2 for t, c in o_tf.items())) or 1.0
            sim = sum(v_new[t] * (o_tf[t] * _idf(t) / norm_o) for t in common)
            if sim >= tfidf_thr:
                return f"tfidf:{other_sp}:{sim:.3f}"
    return None


def _collect_split_metrics(rows: list[dict[str, Any]], *, split: str = "train") -> dict[str, Any]:
    first_tools: Counter[str] = Counter()
    langs: Counter[str] = Counter()
    ws_ops: Counter[str] = Counter()
    cal_ops: Counter[str] = Counter()
    nested_all: Counter[str] = Counter()
    multi_tot = multi_ok = 0
    ltt_tot = ltt_empty = 0
    ap_low = 0
    for rec in rows:
        ut = _extract_user_text(rec)
        is_es = bool(re.search(r"[áéíóúñ¿¡]|\b(hola|tengo|puedes|quiero|mañana|hoy|lista|tarea|calendario|clima|agenda|crea|arma|plan|pon|mueve|agrega|borra|elimina)\b", ut.lower()))
        langs["es-MX" if is_es else "en-US"] += 1
        first = None
        block: list[str] = []

        def _flush() -> None:
            nonlocal multi_tot, multi_ok
            if len(block) >= 2:
                multi_tot += 1
                if [CANONICAL_READ_RANK[t] for t in block] == sorted(CANONICAL_READ_RANK[t] for t in block):
                    multi_ok += 1
            block.clear()

        for m in rec["messages"][1:]:
            role = m.get("role")
            if role == "user":
                _flush()
            elif role == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    fn = tc["function"]["name"]
                    raw_a = tc["function"]["arguments"]
                    args = json.loads(raw_a) if isinstance(raw_a, str) else raw_a
                    if first is None:
                        first = fn
                    if fn in NESTED_TOOLS:
                        nested_all[fn] += 1
                    if fn in CANONICAL_READ_RANK:
                        block.append(fn)
                    else:
                        _flush()
                    if fn == "propose_workspace_changes" and isinstance(args, dict):
                        for o in json.loads(args.get("operations_json", "[]")):
                            if isinstance(o, dict) and o.get("op"):
                                ws_ops[o["op"]] += 1
                    elif fn == "propose_calendar_changes" and isinstance(args, dict):
                        for o in json.loads(args.get("operations_json", "[]")):
                            if isinstance(o, dict) and o.get("op"):
                                cal_ops[o["op"]] += 1
                    elif fn == "create_action_plan" and isinstance(args, dict):
                        for t in json.loads(args.get("tasksJSON", "[]")):
                            if isinstance(t, dict) and str(t.get("priority", "")).lower() == "low":
                                ap_low += 1
            elif role == "assistant":
                _flush()
            elif role == "tool" and m.get("name") == "list_today_tasks":
                try:
                    resp = json.loads(m.get("content", "{}"))
                    if "error" not in resp:
                        ltt_tot += 1
                        if resp.get("taskCount", len(resp.get("tasks", []))) == 0:
                            ltt_empty += 1
                except Exception:
                    pass
        _flush()
        first_tools[first or "NO_TOOL"] += 1

    div = compute_lexical_diversity(rows, min_opener_cap=1 if split == "train" else 2)
    n = max(1, len(rows))
    return {
        "rows": len(rows),
        "language_counts": dict(langs),
        "es_pct": round(100.0 * langs["es-MX"] / n, 1),
        "en_pct": round(100.0 * langs["en-US"] / n, 1),
        "first_tool_counts": dict(first_tools.most_common()),
        "multi_read_blocks": multi_tot,
        "canonical_read_order_pct": round((100.0 * multi_ok / multi_tot) if multi_tot else 100.0, 2),
        "p_empty_list_today_tasks": round((ltt_empty / ltt_tot) if ltt_tot else 0.0, 4),
        "nested_json_all_turns": dict(nested_all),
        "nested_json_all_turns_total": sum(nested_all.values()),
        "create_action_plan_low_priority": ap_low,
        "rare_ws_ops": {op: ws_ops.get(op, 0) for op in RARE_WS_OPS},
        "cal_ops": dict(cal_ops.most_common()),
        "lexical_diversity": div,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assemble Livii v1 (Stage-1 Text + DPO pairs).")
    parser.add_argument("--harvest-jsonl", type=Path, default=None, help="Harvested legacy text JSONL file.")
    parser.add_argument("--base-staged-dir", type=Path, default=None, help="Existing staged directory to preserve non-organic rows from when --harvest-jsonl is omitted.")
    parser.add_argument("--baseline-json", type=Path, default=None, help="Optional baseline diagnostics JSON to copy into generated/v1/.")
    parser.add_argument("--out-dir", type=Path, default=REPO / "generated/v1")
    args = parser.parse_args(argv)

    out_root: Path = args.out_dir
    staged_dir = out_root / "staged"
    exports_dir = out_root / "exports"

    # Pre-load harvested/base rows BEFORE rmtree(staged_dir) when --harvest-jsonl is not passed.
    base_rows: list[dict[str, Any]] = []
    if args.harvest_jsonl and args.harvest_jsonl.is_file():
        for line in args.harvest_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                base_rows.append(json.loads(line))
    else:
        base_staged = args.base_staged_dir if args.base_staged_dir is not None else staged_dir
        if base_staged.is_dir():
            canonical_files = [
                base_staged / f"stage1_text_{sp}.jsonl"
                for sp in ("train", "valid", "test_ood")
                if (base_staged / f"stage1_text_{sp}.jsonl").is_file()
            ]
            seen_files = set(canonical_files)
            for extra in sorted(base_staged.glob("stage1_text_*.jsonl")):
                if extra not in seen_files:
                    canonical_files.append(extra)
            for sp_file in canonical_files:
                for line in sp_file.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if obj.get("provenance") == "livii_v1_organic_authored":
                        continue
                    base_rows.append(obj)

    for d in (staged_dir, exports_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    raw_items: list[dict[str, Any]] = []
    # Put fresh organic v1 rows FIRST so they always win dedupe priority over harvested rows!
    for item in get_organic_v1_rows():
        raw_items.append({
            "synthetic_id": item["synthetic_id"],
            "target_split": item["target_split"],
            "behavior_tag": item["behavior_tag"],
            "language": item["language"],
            "device_language": item["device_language"],
            "persona": item["persona"],
            "time_line": item["time_line"],
            "provenance": item["provenance"],
            "record": {"messages": [{"role": "system", "content": build_v1_system_prompt(item["persona"], item["device_language"], item["time_line"])}] + copy.deepcopy(item["messages"]), "tools": copy.deepcopy(TOOL_SPECS_V1)},
        })

    raw_items.extend(base_rows)

    stats: Counter[str] = Counter()
    staged_splits: dict[str, list[dict[str, Any]]] = {"train": [], "valid": [], "test_ood": []}
    seen_exact_same: set[str] = set()
    accepted_idx: dict[str, list[tuple[str, set[Any], Counter[str], dict[str, float]]]] = {"train": [], "valid": [], "test_ood": []}
    df_by_split: dict[str, Counter[str]] = {"train": Counter(), "valid": Counter(), "test_ood": Counter()}
    dropped_reasons: Counter[str] = Counter()

    for row_idx, raw in enumerate(raw_items, 1):
        rec = copy.deepcopy(raw.get("record", raw))
        meta = raw if "record" in raw else {}
        sys_txt_old = rec["messages"][0].get("content", "")
        if isinstance(sys_txt_old, list):
            sys_txt_old = " ".join(p.get("text", "") for p in sys_txt_old if isinstance(p, dict))
        persona = meta.get("persona") or _detect_persona(sys_txt_old)
        if persona == "vision_batch":
            continue

        rec = _sanitize_brand_and_think(rec)
        dev_lang = _detect_device_lang(sys_txt_old, meta)
        lang = _norm_lang(meta, dev_lang)
        split = _norm_split(meta)
        sid = str(meta.get("synthetic_id") or f"V1_{row_idx:04d}")
        btag = str(meta.get("behavior_tag") or "general")

        # Normalize tool_calls args to dict, omit content on tool-calling assistant turns
        for m in rec["messages"]:
            if m.get("role") == "assistant" and m.get("tool_calls"):
                m.pop("content", None)
                for tc in m["tool_calls"]:
                    if isinstance(tc["function"]["arguments"], str):
                        try:
                            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
                        except Exception:
                            tc["function"]["arguments"] = {}

        if meta.get("time_line"):
            ct_line = meta["time_line"]
            m_d = re.search(r"([A-Za-z]+\s+\d{1,2},\s+\d{4})", ct_line)
            f_date = datetime.strptime(m_d.group(1), "%B %d, %Y").strftime("%Y-%m-%d") if m_d else "2026-05-01"
            f_tz = "-06:00"
        else:
            ct_line, f_date, f_tz = _infer_current_time_line(rec, row_idx)

        rec["messages"][0]["content"] = build_v1_system_prompt(persona, dev_lang, ct_line)
        rec["tools"] = copy.deepcopy(TOOL_SPECS_V1)

        if _fix_snapshot_id_to_ref(rec["messages"]):
            stats["fixed_snapshot_id_to_ref"] += 1
        stats["fixed_ungrounded_ws_refs"] += _ensure_snapshot_for_ws_proposals(rec["messages"], sid)
        stats["repaired_scheduling_checks"] += _repair_scheduling_checks(rec["messages"], f_date, f_tz, sid, lang)
        if canonicalize_read_order(rec["messages"]):
            stats["canonicalized_read_order"] += 1
        _normalize_color_hex(rec["messages"])

        last_args: dict[str, dict[str, Any]] = {}
        for m in rec["messages"]:
            if m.get("role") == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    last_args[tc["id"]] = tc["function"]["arguments"] if isinstance(tc["function"]["arguments"], dict) else {}
            elif m.get("role") == "tool":
                tname = m.get("name", "")
                try:
                    resp_obj = json.loads(m.get("content", "{}"))
                except Exception:
                    resp_obj = {}
                canon = _canonicalize_tool_response(tname, resp_obj, last_args.get(m.get("tool_call_id", ""), {}), f_date, f_tz)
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
            "provenance": str(meta.get("provenance") or "livii_v1"),
            "record": rec,
        }

        # Strict v1 single-record validation BEFORE accepting!
        rec_errs = check_v1_record(wrapped, is_export=False, check_read_order=True)
        if rec_errs:
            dropped_reasons[rec_errs[0].split(":")[0]] += 1
            continue

        ut = _extract_user_text(rec)
        norm_ut = re.sub(r"\s+", " ", ut.lower().strip())
        if not norm_ut or norm_ut in seen_exact_same:
            dropped_reasons["exact_user_dup"] += 1
            continue

        # Cross-split leakage prevention
        conflict = _cross_split_conflict(ut, split, accepted_idx, df_by_split=df_by_split)
        if conflict:
            dropped_reasons[f"leak_{conflict.split(':')[0]}"] += 1
            continue

        seen_exact_same.add(norm_ut)
        tf_ut = _tfidf_ngrams_1_2(ut)
        df_by_split[split].update(tf_ut.keys())
        accepted_idx[split].append((norm_ut, _ngrams(ut, 3), tf_ut, _hybrid_feature_vec(ut)))
        staged_splits[split].append(wrapped)
        stats["accepted_rows"] += 1

    # Diversify repeated 4-gram openers across all 3 splits (train, valid, test_ood)
    opener_rewrites: dict[str, int] = {}
    for sp in ("train", "valid", "test_ood"):
        opener_rewrites.update(_diversify_split_openers(staged_splits[sp], split=sp, cap_share=0.01))

    # Write staged + MLX exports
    export_splits: dict[str, list[dict[str, Any]]] = {}
    for sp, items in staged_splits.items():
        sp_path = staged_dir / f"stage1_text_{sp}.jsonl"
        with sp_path.open("w", encoding="utf-8", newline="\n") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        mlx_rows = [_to_mlx_export(item["record"]) for item in items]
        export_splits[sp] = mlx_rows
        ex_path = exports_dir / f"stage1_text_{sp}_mlx.jsonl"
        with ex_path.open("w", encoding="utf-8", newline="\n") as fh:
            for r in mlx_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Build & write DPO pairs
    dpo_pairs = build_dpo_pairs(build_v1_system_prompt, copy.deepcopy(TOOL_SPECS_V1))
    dpo_path = exports_dir / "stage1_text_dpo_pairs.jsonl"
    with dpo_path.open("w", encoding="utf-8", newline="\n") as fh:
        for pair in dpo_pairs:
            fh.write(json.dumps(pair, ensure_ascii=False) + "\n")

    if args.baseline_json and args.baseline_json.is_file():
        shutil.copy2(args.baseline_json, out_root / "baseline_diagnostics.json")

    report = {
        "version": "v1",
        "canonical_read_order": list(CANONICAL_READ_ORDER),
        "sanitization_stats": dict(stats),
        "dropped_reasons": dict(dropped_reasons),
        "opener_rewrites": opener_rewrites,
        "stage1_text_counts": {k: len(v) for k, v in export_splits.items()},
        "dpo_pairs_count": len(dpo_pairs),
        "dpo_categories": dict(Counter(p["category"] for p in dpo_pairs)),
        "tool_specs_chars": len(json.dumps(TOOL_SPECS_V1)),
        "splits": {sp: _collect_split_metrics(rows, split=sp) for sp, rows in export_splits.items()},
    }
    (out_root / "v1_assembly_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "counts": report["stage1_text_counts"],
        "dpo_pairs": report["dpo_pairs_count"],
        "dropped": report["dropped_reasons"],
        "opener_rewrites": len(opener_rewrites),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
