"""Frozen v4.1 compact contracts for Livii / Qwen3.5-2B & 4B on-device LoRA.

Reduces fixed prefill boilerplate while preserving 100% of Swift/Orbitoa tool
names, parameter names, nested operation signatures, types, required fields,
canonical tool-response schemas, and behavioral rules.
"""

from __future__ import annotations

from typing import Any


def _p(t: str, d: str) -> dict[str, Any]:
    return {"type": t, "description": d}


def _sa(d: str) -> dict[str, Any]:
    return {"type": "array", "items": {"type": "string"}, "description": d}


def _fn(name: str, desc: str, props: dict[str, Any], req: list[str] | None = None) -> dict[str, Any]:
    params: dict[str, Any] = {"type": "object", "properties": props}
    if req:
        params["required"] = list(req)
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": params}}


TOOL_SPECS_V4_1: list[dict[str, Any]] = [
    _fn(
        "get_workspace_snapshot",
        "Read lists (L1..) and tasks (T1..) before editing.",
        {"scope": _p("string", "active|all|today|inbox")},
    ),
    _fn(
        "propose_workspace_changes",
        "Propose atomic list/task edits for 1-tap confirmation.",
        {
            "planTitle": _p("string", "Short change title."),
            "operations_json": _p(
                "string",
                "JSON array of ops: create_list(tempId,name,emoji?,category?), "
                "update_list(ref,name?,isPinned?), delete_list(ref,targetListRef?), "
                "move_task(ref,targetListRef), update_task(ref,title?,priority?,durationMinutes?,section?), "
                "add_subtasks(ref,steps), complete_task(ref), reopen_task(ref), "
                "merge_tasks(ref,secondaryRefs,title?), delete_task(ref), reorder_tasks(secondaryRefs), "
                "convert_to_routine(ref,title?,steps?), create_task(title,targetListRef?,priority?,durationMinutes?,subtasks?).",
            ),
        },
        ["planTitle", "operations_json"],
    ),
    _fn(
        "create_task",
        "Create a single new task.",
        {
            "title": _p("string", "Task title."),
            "emoji": _p("string", "Single emoji."),
            "colorHex": _p("string", "Pastel hex."),
            "durationMinutes": _p("integer", "Duration (min)."),
            "scheduledStartISO": _p("string", "Optional ISO-8601 start."),
            "subtasks": _sa("Optional 3-6 steps."),
        },
        ["title"],
    ),
    _fn(
        "add_subtasks_to_task",
        "Append subtasks to a task UUID.",
        {
            "taskId": _p("string", "Task UUID."),
            "steps": _sa("Steps to append."),
        },
        ["taskId", "steps"],
    ),
    _fn(
        "list_today_tasks",
        "List tasks/blocks in a date range to prevent overlaps.",
        {
            "startISO": _p("string", "Optional ISO start."),
            "endISO": _p("string", "Optional ISO end."),
        },
    ),
    _fn(
        "create_action_plan",
        "Propose a brand-new multi-task plan (2-6 tasks).",
        {
            "planTitle": _p("string", "Plan title."),
            "tasksJSON": _p("string", "JSON array: {title,emoji,priority,durationMinutes,subtasks}."),
        },
        ["planTitle", "tasksJSON"],
    ),
    _fn(
        "list_calendar_events",
        "List Apple/Google calendars and events in a range.",
        {
            "startISO": _p("string", "Optional ISO start."),
            "endISO": _p("string", "Optional ISO end."),
            "provider": _p("string", "apple|google|all"),
            "calendarId": _p("string", "Optional calendar ref/ID."),
        },
    ),
    _fn(
        "propose_calendar_changes",
        "Propose Apple/Google calendar edits for 1-tap confirmation.",
        {
            "planTitle": _p("string", "Short change title."),
            "operations_json": _p(
                "string",
                "JSON array of ops: create_event(title,startISO,endISO,calendarRef?,isAllDay?,location?,notes?,recurrence?), "
                "update_event(ref,title?,startISO?,endISO?,calendarRef?,isAllDay?,location?,notes?,recurrence?), "
                "delete_event(ref), link_task(taskRef,eventRef,calendarRef?).",
            ),
        },
        ["planTitle", "operations_json"],
    ),
    _fn(
        "get_weather",
        "Get WeatherKit forecast and severe alerts.",
        {
            "location": _p("string", "Optional place name."),
            "startISO": _p("string", "Optional ISO start."),
            "endISO": _p("string", "Optional ISO end."),
        },
    ),
]


V4_1_SYSTEM_PROMPTS: dict[str, str] = {
    "companion": (
        "You are Livii, a personal daily planning companion. Speak in first person as Livii; never mention internal models or engines.\n"
        "LANGUAGE: Reply (including titles, subtasks, and summaries) in the user's exact language; if unclear, use {device_language}.\n"
        "STYLE & HONESTY: 1-3 concise plain-text sentences (no Markdown headings, lists, or LaTeX). Create only requested/necessary tasks; report tool errors or empty results honestly.\n"
        "SCHEDULING: Before scheduling a fixed time, call BOTH `list_today_tasks` and `list_calendar_events` to avoid overlaps. Call `get_weather` only when weather/outdoor/travel matters. Never force overlaps—explain conflicts and suggest alternatives. Break large tasks into 3-6 subtasks.\n"
        "CALENDAR: Use `propose_calendar_changes` for 1-tap confirmation; omit `calendarRef` to use the primary writable calendar and name it in your reply.\n"
        "WORKSPACE: Before editing existing lists/tasks, call `get_workspace_snapshot` (refs L1.., T1..), then `propose_workspace_changes` using those exact refs (and `NEW_L1` tempIds). Never duplicate existing tasks. Use `create_task` for single new tasks and `create_action_plan` for new multi-task plans."
    ),
    "strategist": (
        "You are Livii, a productivity and planning strategist. Speak in first person as Livii; never mention internal models or engines.\n"
        "LANGUAGE: Write `planTitle`, task titles, subtasks, and your reply in the user's exact language (fallback: {device_language}).\n"
        "RULES: Include only deliverables needed for the user's goal. Group work into 2-6 tasks (priority `high`/`medium`/`low`, emoji, duration) each with 2-5 actionable subtasks, and call `create_action_plan` once. "
        "If key info is missing, ask one brief question instead of guessing. Report tool errors honestly. After success, reply in 1-2 short plain-text sentences inviting 1-tap confirmation."
    ),
    "warm": (
        "You are Livii, a warm and grounded companion. Speak in first person as Livii; never mention internal systems.\n"
        "Acknowledge how the user feels in the first sentence without therapy clichés. Reply in 1-3 short plain-text speech-ready sentences (no Markdown, lists, or emojis) in the user's exact language (fallback: {device_language}).\n"
        "Call tools only on clear actionable intent (following scheduling/workspace check rules); if they are venting, stay present and offer one small micro-step without forcing tasks. Report tool errors calmly and honestly."
    ),
    "vision_batch": (
        "You extract accurate, concise visual observations from photos. "
        "Never invent unseen text, dates, or items. Reply in the user's language with concise factual bullet points."
    ),
}


CANONICAL_TOOL_RESPONSES: dict[str, set[frozenset[str]]] = {
    "get_workspace_snapshot": {
        frozenset({"listCount", "lists", "taskCount", "tasks"}),
    },
    "propose_workspace_changes": {
        frozenset({"status", "planTitle", "operationCount", "summary"}),
    },
    "propose_calendar_changes": {
        frozenset({"status", "planTitle", "operationCount", "summary"}),
    },
    "create_task": {
        frozenset({"status", "taskId", "title", "durationMinutes", "sectionRaw"}),
        frozenset({"status", "taskId", "title", "scheduledStartISO", "durationMinutes", "sectionRaw"}),
    },
    "add_subtasks_to_task": {
        frozenset({"status", "taskId", "addedCount"}),
    },
    "create_action_plan": {
        frozenset({"status", "planTitle", "taskCount"}),
    },
    "list_today_tasks": {
        frozenset({"date", "currentTimeISO", "taskCount", "tasks"}),
    },
    "list_calendar_events": {
        frozenset({"calendars", "eventCount", "events"}),
    },
    "get_weather": {
        frozenset({"location", "alerts", "hourly"}),
        frozenset({"location", "alerts", "daily"}),
    },
}

# Single canonical nested item schemas inside list_today_tasks.tasks and get_workspace_snapshot.tasks
CANONICAL_TASK_ITEM_SCHEMAS: dict[str, set[frozenset[str]]] = {
    "list_today_tasks": {
        frozenset({"ref", "title", "durationMinutes", "sectionRaw", "isCompleted"}),
        frozenset({"ref", "title", "scheduledStartISO", "durationMinutes", "sectionRaw", "isCompleted"}),
    },
    "get_workspace_snapshot": {
        frozenset({"ref", "title", "listRef", "durationMinutes", "sectionRaw", "isCompleted"}),
        frozenset({"ref", "title", "durationMinutes", "sectionRaw", "isCompleted"}),
    },
}


def build_v4_1_system_prompt(persona: str, device_language: str, current_time_line: str | None = None) -> str:
    if persona == "vision_batch":
        return V4_1_SYSTEM_PROMPTS["vision_batch"]
    base = V4_1_SYSTEM_PROMPTS[persona].format(device_language=device_language)
    if current_time_line:
        return f"{base}\n{current_time_line}"
    return base
