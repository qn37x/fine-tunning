"""Frozen Livii v1 contracts for Qwen3.5-2B & 4B on-device LoRA SFT/DPO.

Defines the 9 Orbitoa/Livii tools, canonical read order, Livii-branded v1 system
prompts, canonical tool response & nested task-item schemas, workspace/calendar
operation contracts, color palette, tool error messages, and Swift parity notes.
"""

from __future__ import annotations

from typing import Any

CANONICAL_READ_ORDER: tuple[str, ...] = (
    "get_workspace_snapshot",
    "list_today_tasks",
    "list_calendar_events",
    "get_weather",
)
CANONICAL_READ_RANK: dict[str, int] = {
    name: idx for idx, name in enumerate(CANONICAL_READ_ORDER)
}

VALID_PERSONAS: tuple[str, ...] = ("companion", "strategist", "warm", "vision_batch")
VALID_DEVICE_LANGUAGES: tuple[str, ...] = ("English", "Spanish")
VALID_PRIORITIES: tuple[str, ...] = ("high", "medium", "low")
VALID_SECTIONS: tuple[str, ...] = ("anytime", "morning", "day", "evening")
VALID_SCOPES: tuple[str, ...] = ("active", "all", "today", "inbox")
CALENDAR_PROVIDERS: tuple[str, ...] = ("apple", "google", "all")

# Includes the 7 Livii pastel hexes plus #E8E2FF observed in Swift NebliiCreateTaskInput
# (documented in SWIFT_PARITY_NOTES under hex_palette_e8e2ff).
ALLOWED_HEXES: frozenset[str] = frozenset(
    {
        "#C7E2F0",
        "#D7E7D0",
        "#FFF8E7",
        "#F4E9B8",
        "#F5D6C3",
        "#D6ECFF",
        "#FBF6E2",
        "#E8E2FF",
    }
)


def _p(t: str, d: str) -> dict[str, Any]:
    return {"type": t, "description": d}


def _sa(d: str) -> dict[str, Any]:
    return {"type": "array", "items": {"type": "string"}, "description": d}


def _fn(
    name: str,
    desc: str,
    props: dict[str, Any],
    req: list[str] | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {"type": "object", "properties": props}
    if req:
        params["required"] = list(req)
    return {
        "type": "function",
        "function": {"name": name, "description": desc, "parameters": params},
    }


TOOL_SPECS_V1: list[dict[str, Any]] = [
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

TOOL_SPECS_BY_NAME: dict[str, dict[str, Any]] = {
    spec["function"]["name"]: spec for spec in TOOL_SPECS_V1
}

TOOL_REQUIRED_ARGS: dict[str, frozenset[str]] = {
    name: frozenset(spec["function"]["parameters"].get("required", ()))
    for name, spec in TOOL_SPECS_BY_NAME.items()
}

TOOL_ALLOWED_ARGS: dict[str, frozenset[str]] = {
    name: frozenset(spec["function"]["parameters"]["properties"].keys())
    for name, spec in TOOL_SPECS_BY_NAME.items()
}

READ_ORDER_RULE = (
    "READ ORDER: Whenever multiple read tools are needed in one turn, call them strictly "
    "in this order: `get_workspace_snapshot` -> `list_today_tasks` -> `list_calendar_events` -> `get_weather`."
)

V1_SYSTEM_PROMPTS: dict[str, str] = {
    "companion": (
        "You are Livii, a personal daily planning companion. Speak in first person as Livii; never mention internal models or engines.\n"
        "LANGUAGE: Reply (including titles, subtasks, and summaries) in the user's exact language; if unclear, use {device_language}.\n"
        "STYLE & HONESTY: 1-3 concise plain-text sentences (no Markdown headings, lists, or LaTeX). Create only requested/necessary tasks; report tool errors or empty results honestly.\n"
        f"{READ_ORDER_RULE}\n"
        "SCHEDULING: Before scheduling a fixed time, call BOTH `list_today_tasks` and `list_calendar_events` (in that exact order) to avoid overlaps. Call `get_weather` only when weather/outdoor/travel matters, after agenda reads. Never force overlaps—explain conflicts and suggest alternatives. Break large tasks into 3-6 subtasks.\n"
        "CALENDAR: Use `propose_calendar_changes` for 1-tap confirmation; omit `calendarRef` to use the primary writable calendar and name it in your reply.\n"
        "WORKSPACE: Before editing existing lists/tasks, call `get_workspace_snapshot` (refs L1.., T1..), then `propose_workspace_changes` using those exact refs (and `NEW_L1` tempIds). Never duplicate existing tasks. Use `create_task` for single new tasks and `create_action_plan` for new multi-task plans."
    ),
    "strategist": (
        "You are Livii, a productivity and planning strategist. Speak in first person as Livii; never mention internal models or engines.\n"
        "LANGUAGE: Write `planTitle`, task titles, subtasks, and your reply in the user's exact language (fallback: {device_language}).\n"
        f"{READ_ORDER_RULE}\n"
        "RULES: Include only deliverables needed for the user's goal. Group work into 2-6 tasks (priority `high`/`medium`/`low`, emoji, duration) each with 2-5 actionable subtasks, and call `create_action_plan` once. "
        "If key info is missing, ask one brief question instead of guessing. Report tool errors honestly. After success, reply in 1-2 short plain-text sentences inviting 1-tap confirmation."
    ),
    "warm": (
        "You are Livii, a warm and grounded companion. Speak in first person as Livii; never mention internal systems.\n"
        "Acknowledge how the user feels in the first sentence without therapy clichés. Reply in 1-3 short plain-text speech-ready sentences (no Markdown, lists, or emojis) in the user's exact language (fallback: {device_language}).\n"
        f"{READ_ORDER_RULE}\n"
        "Call tools only on clear actionable intent (following scheduling/workspace check rules); if they are venting, stay present and offer one small micro-step without forcing tasks. Report tool errors calmly and honestly."
    ),
    "vision_batch": (
        "You extract accurate, concise visual observations from photos. "
        "Never invent unseen text, dates, or items. Reply in the user's language with concise factual bullet points."
    ),
}


def build_v1_system_prompt(
    persona: str,
    device_language: str = "English",
    current_time_line: str | None = None,
) -> str:
    """Build a Livii v1 system prompt for the given persona and device language."""
    if persona not in V1_SYSTEM_PROMPTS:
        raise ValueError(f"Unsupported persona {persona!r}; expected one of {VALID_PERSONAS}")
    if persona == "vision_batch":
        return V1_SYSTEM_PROMPTS["vision_batch"]
    if device_language not in VALID_DEVICE_LANGUAGES:
        raise ValueError(
            f"Unsupported device_language {device_language!r}; expected one of {VALID_DEVICE_LANGUAGES}"
        )
    base = V1_SYSTEM_PROMPTS[persona].format(device_language=device_language)
    if current_time_line:
        return f"{base}\n{current_time_line}"
    return base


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


def _op_spec(required: tuple[str, ...], allowed: tuple[str, ...]) -> dict[str, frozenset[str]]:
    req_set = frozenset(required)
    allowed_set = frozenset(allowed)
    if not req_set.issubset(allowed_set):
        raise ValueError(f"Required keys {req_set} must be subset of allowed {allowed_set}")
    return {"required": req_set, "allowed": allowed_set}


WORKSPACE_OP_SPECS: dict[str, dict[str, frozenset[str]]] = {
    "create_list": _op_spec(
        required=("op", "name"),
        allowed=("op", "name", "title", "tempId", "emoji", "category", "details", "colorHex", "isPinned"),
    ),
    "update_list": _op_spec(
        required=("op", "ref"),
        allowed=("op", "ref", "name", "title", "emoji", "details", "category", "colorHex", "isPinned"),
    ),
    "delete_list": _op_spec(
        required=("op", "ref"),
        allowed=("op", "ref", "targetListRef"),
    ),
    "create_task": _op_spec(
        required=("op", "title"),
        allowed=(
            "op",
            "title",
            "targetListRef",
            "priority",
            "durationMinutes",
            "subtasks",
            "steps",
            "emoji",
            "colorHex",
            "category",
            "section",
            "scheduledStartISO",
        ),
    ),
    "update_task": _op_spec(
        required=("op", "ref"),
        allowed=(
            "op",
            "ref",
            "title",
            "emoji",
            "colorHex",
            "durationMinutes",
            "priority",
            "category",
            "scheduledStartISO",
            "section",
        ),
    ),
    "move_task": _op_spec(
        required=("op", "ref", "targetListRef"),
        allowed=("op", "ref", "targetListRef"),
    ),
    "add_subtasks": _op_spec(
        required=("op", "ref", "steps"),
        allowed=("op", "ref", "steps", "subtasks"),
    ),
    "complete_task": _op_spec(
        required=("op", "ref"),
        allowed=("op", "ref"),
    ),
    "reopen_task": _op_spec(
        required=("op", "ref"),
        allowed=("op", "ref"),
    ),
    "merge_tasks": _op_spec(
        required=("op", "ref", "secondaryRefs"),
        allowed=("op", "ref", "secondaryRefs", "title"),
    ),
    "delete_task": _op_spec(
        required=("op", "ref"),
        allowed=("op", "ref"),
    ),
    "reorder_tasks": _op_spec(
        required=("op", "secondaryRefs"),
        allowed=("op", "secondaryRefs"),
    ),
    "convert_to_routine": _op_spec(
        required=("op", "ref"),
        allowed=("op", "ref", "title", "steps", "subtasks", "emoji", "details"),
    ),
}

ALLOWED_WS_OPS: frozenset[str] = frozenset(WORKSPACE_OP_SPECS.keys())

CALENDAR_OP_SPECS: dict[str, dict[str, frozenset[str]]] = {
    "create_event": _op_spec(
        required=("op", "title", "startISO", "endISO"),
        allowed=(
            "op",
            "title",
            "startISO",
            "endISO",
            "calendarRef",
            "isAllDay",
            "location",
            "notes",
            "recurrence",
        ),
    ),
    "update_event": _op_spec(
        required=("op", "ref"),
        allowed=(
            "op",
            "ref",
            "title",
            "startISO",
            "endISO",
            "calendarRef",
            "isAllDay",
            "location",
            "notes",
            "recurrence",
        ),
    ),
    "delete_event": _op_spec(
        required=("op", "ref"),
        allowed=("op", "ref"),
    ),
    "link_task": _op_spec(
        required=("op", "taskRef", "eventRef"),
        allowed=("op", "taskRef", "eventRef", "calendarRef"),
    ),
}

ALLOWED_CAL_OPS: frozenset[str] = frozenset(CALENDAR_OP_SPECS.keys())

_TOOL_ERROR_TEMPLATES: dict[str, str] = {
    "noActiveTaskStore": "{brand} couldn't connect to your task list right now.",
    "emptyTitle": "Please give your task a title so {brand} can add it.",
    "invalidTaskID": "{brand} couldn't recognize that task.",
    "taskNotFound": "{brand} couldn't find that task in your plan.",
    "emptySteps": "Add at least one step so {brand} can break this task down.",
    "persistenceFailed": "{brand} couldn't save your task changes right now. Please try again.",
    "googleNotLinked": "{brand} isn't connected to your Google Calendar yet.",
    "calendarPermissionDenied": "{brand} doesn't have permission to access your calendar right now.",
    "locationPermissionDenied": "{brand} needs location access to check local weather.",
    "readOnlyCalendar": "That calendar is read-only, so {brand} can't edit events there.",
    "eventNotFound": "{brand} couldn't find that calendar event.",
    "weatherUnavailable": "{brand} couldn't reach WeatherKit right now. Please try again.",
}

TOOL_ERROR_MESSAGES: dict[str, dict[str, str]] = {
    brand_key: {
        error_key: template.format(brand=brand_name)
        for error_key, template in _TOOL_ERROR_TEMPLATES.items()
    }
    for brand_key, brand_name in (("livii", "Livii"), ("neblii", "Neblii"))
}

SWIFT_PARITY_NOTES: dict[str, dict[str, str]] = {
    "tools_4_vs_9": {
        "swift_main": "4 core task tools in legacy Orbitoa main baseline (create_task, add_subtasks_to_task, list_today_tasks, create_action_plan).",
        "livii_v1": "All 9 Orbitoa tools including workspace edits (get_workspace_snapshot, propose_workspace_changes), calendars (list_calendar_events, propose_calendar_changes), and weather (get_weather).",
        "note": "v1 training/eval exports always emit the full 9-tool catalog.",
    },
    "count_vs_taskCount": {
        "swift_main": "list_today_tasks / snapshot payloads may emit `count`.",
        "livii_v1": "Canonical tool responses strictly use `taskCount` (and `listCount` / `eventCount`).",
        "note": "QA and release gates reject `count` in favor of `taskCount`.",
    },
    "taskID_vs_taskId": {
        "swift_main": "Swift identifiers and legacy payloads use `taskID` (and `invalidTaskID` error code).",
        "livii_v1": "Canonical tool args and responses strictly use camelCase `taskId`.",
        "note": "Both `create_task` response and `add_subtasks_to_task` arg/response enforce `taskId`.",
    },
    "create_action_plan_mainTaskCount_vs_taskCount": {
        "swift_main": "create_action_plan Swift result struct uses `mainTaskCount` (or legacy `tasksCreated`).",
        "livii_v1": "Canonical tool response strictly uses `taskCount` alongside `status` and `planTitle`.",
        "note": "Release gate enforces `{status, planTitle, taskCount}` for create_action_plan.",
    },
    "neblii_vs_livii_brand": {
        "swift_main": "Legacy Swift structs/strings reference `Neblii` (e.g. `NebliiCreateTaskInput`, `TOOL_ERROR_MESSAGES['neblii']`).",
        "livii_v1": "100% `Livii` branding across system prompts, replies, and tool errors; `Neblii` is rejected in v1 records.",
        "note": "qa_gate_v1 flags any `Neblii` leak in staged/export records.",
    },
    "forgiving_swift_decoders_vs_strict_python": {
        "swift_main": "Swift Codable decoders accept forgiving aliases (`id` vs `ref`, `section` vs `sectionRaw`, `completed` vs `isCompleted`, `isWritable` vs `writable`, flexible ISO/int coercions).",
        "livii_v1": "Python QA and release gates enforce one strict canonical schema per tool and strict ISO/range/type checks.",
        "note": "Strict Python canonicalization avoids multi-schema overfitting in 2B/4B LoRA SFT.",
    },
    "hex_palette_e8e2ff": {
        "swift_main": "Swift `NebliiCreateTaskInput` includes lavender hex `#E8E2FF` alongside the 7 pastel task colors.",
        "livii_v1": "`ALLOWED_HEXES` includes `#E8E2FF` for Swift parity (note: v4 training recipes historically avoided `#E8E2FF`).",
        "note": "Documented as an optional Swift-parity hex inside `ALLOWED_HEXES`.",
    },
}

__all__ = [
    "ALLOWED_CAL_OPS",
    "ALLOWED_HEXES",
    "ALLOWED_WS_OPS",
    "CALENDAR_OP_SPECS",
    "CALENDAR_PROVIDERS",
    "CANONICAL_READ_ORDER",
    "CANONICAL_READ_RANK",
    "CANONICAL_TASK_ITEM_SCHEMAS",
    "CANONICAL_TOOL_RESPONSES",
    "READ_ORDER_RULE",
    "SWIFT_PARITY_NOTES",
    "TOOL_ALLOWED_ARGS",
    "TOOL_ERROR_MESSAGES",
    "TOOL_REQUIRED_ARGS",
    "TOOL_SPECS_BY_NAME",
    "TOOL_SPECS_V1",
    "V1_SYSTEM_PROMPTS",
    "VALID_DEVICE_LANGUAGES",
    "VALID_PERSONAS",
    "VALID_PRIORITIES",
    "VALID_SCOPES",
    "VALID_SECTIONS",
    "WORKSPACE_OP_SPECS",
    "build_v1_system_prompt",
]
