"""Orbitoa/Qwen3.5 contracts, tool specs, brand prompts, gap scenarios."""

from __future__ import annotations

import copy
from typing import Any

MODEL_PROFILE: dict[str, Any] = {
    "compact": "mlx-community/Qwen3.5-2B-4bit",
    "pro": "mlx-community/Qwen3.5-4B-4bit",
    "modality": "vlm",
    "max_images": 12,
    "batch_image_threshold": 4,
    "max_images_per_batch": 2,
    "batch_image_long_edge": 512,
    "default_image_max_dim": 1024,
    "default_jpeg_quality": 0.82,
    "default_media_prompt": "Analyze this content and organize the tasks using the available tools.",
    "extra_eos_tokens": ["<|im_end|>"],
}

VALID_PERSONAS: tuple[str, ...] = ("companion", "strategist", "warm")
VALID_DEVICE_LANGUAGES: tuple[str, ...] = ("English", "Spanish")
VALID_BRANDS: tuple[str, ...] = ("livii", "neblii", "livii-strict")

VALID_PRIORITIES: tuple[str, ...] = ("high", "medium", "low")
VALID_SECTIONS: tuple[str, ...] = ("anytime", "morning", "day", "evening")
VALID_SCOPES: tuple[str, ...] = ("active", "all", "today", "inbox")
COLOR_PALETTE: tuple[str, ...] = (
    "#C7E2F0",
    "#D7E7D0",
    "#FFF8E7",
    "#F4E9B8",
    "#F5D6C3",
    "#D6ECFF",
    "#FBF6E2",
)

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


def _schema_prop(prop_type: str, description: str) -> dict[str, Any]:
    """Build a JSON Schema property definition for a primitive tool argument."""
    return {"type": prop_type, "description": description}


def _string_array_prop(description: str) -> dict[str, Any]:
    """Build a JSON Schema property definition for a string-array tool argument."""
    return {"type": "array", "items": {"type": "string"}, "description": description}


def _make_tool_spec(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str] | None = None,
) -> dict[str, Any]:
    """Build an OpenAI-style function tool specification matching LiviiToolCatalog."""
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        parameters["required"] = list(required)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


TOOL_SPECS: list[dict[str, Any]] = [
    _make_tool_spec(
        name="get_workspace_snapshot",
        description="Reads existing lists (L1, L2...) and tasks (T1, T2...) before editing, moving, or organizing.",
        properties={
            "scope": _schema_prop("string", "Optional filter: active, all, today, or inbox."),
        },
    ),
    _make_tool_spec(
        name="propose_workspace_changes",
        description="Proposes an atomic batch of in-place list and task edits for 1-tap user confirmation.",
        properties={
            "planTitle": _schema_prop("string", "Short summary title for the proposed changes."),
            "operations_json": _schema_prop(
                "string",
                "JSON array of ops: create_list(tempId,name,emoji,category), update_list(ref,name,isPinned), "
                "delete_list(ref,targetListRef), move_task(ref,targetListRef), update_task(ref,title,priority,"
                "durationMinutes,section), add_subtasks(ref,steps), complete_task(ref), reopen_task(ref), "
                "merge_tasks(ref,secondaryRefs,title), delete_task(ref), reorder_tasks(secondaryRefs), "
                "convert_to_routine(ref,title,steps), create_task(title,targetListRef,priority,durationMinutes,subtasks).",
            ),
        },
        required=["planTitle", "operations_json"],
    ),
    _make_tool_spec(
        name="create_task",
        description="Creates a new task with emoji, color hex, duration, optional ISO start time, and subtasks.",
        properties={
            "title": _schema_prop("string", "Concise actionable task title."),
            "emoji": _schema_prop("string", "Single emoji icon for the task."),
            "colorHex": _schema_prop("string", "Hex color code such as #FFF8E7 or #D6ECFF."),
            "durationMinutes": _schema_prop("integer", "Task duration in minutes."),
            "scheduledStartISO": _schema_prop("string", "Optional ISO-8601 start date-time."),
            "subtasks": _string_array_prop("Optional list of 3 to 6 actionable subtask titles."),
        },
        required=["title"],
    ),
    _make_tool_spec(
        name="add_subtasks_to_task",
        description="Appends actionable steps as subtasks to an existing task.",
        properties={
            "taskId": _schema_prop("string", "UUID string of the existing task."),
            "steps": _string_array_prop("Actionable steps to append."),
        },
        required=["taskId", "steps"],
    ),
    _make_tool_spec(
        name="list_today_tasks",
        description="Returns today's tasks and time blocks (or a requested ISO date range) to prevent scheduling overlaps.",
        properties={
            "startISO": _schema_prop("string", "Optional ISO-8601 start date-time filter (defaults to start of today)."),
            "endISO": _schema_prop("string", "Optional ISO-8601 end date-time filter (defaults to end of today)."),
        },
    ),
    _make_tool_spec(
        name="create_action_plan",
        description="Proposes a structured multi-task plan with main tasks, priorities, and subtasks for confirmation.",
        properties={
            "planTitle": _schema_prop("string", "Short overarching title for the plan."),
            "tasksJSON": _schema_prop(
                "string",
                "JSON array of objects with title, emoji, priority, durationMinutes, subtasks.",
            ),
        },
        required=["planTitle", "tasksJSON"],
    ),
    _make_tool_spec(
        name="list_calendar_events",
        description="Returns connected Apple/Google calendars (sync status, writable flag) and events in the requested range.",
        properties={
            "startISO": _schema_prop("string", "Optional ISO-8601 start date-time (defaults to start of today)."),
            "endISO": _schema_prop("string", "Optional ISO-8601 end date-time (defaults to end of today)."),
            "provider": _schema_prop("string", "Optional provider filter: apple, google, or all."),
            "calendarId": _schema_prop("string", "Optional calendar ref or ID to filter events."),
        },
    ),
    _make_tool_spec(
        name="propose_calendar_changes",
        description="Proposes an atomic batch of Apple/Google calendar event edits for 1-tap user confirmation.",
        properties={
            "planTitle": _schema_prop("string", "Short summary title for the proposed calendar changes."),
            "operations_json": _schema_prop(
                "string",
                "JSON array of ops: create_event(title,startISO,endISO,calendarRef,isAllDay,location,notes,recurrence), "
                "update_event(ref,title,startISO,endISO,calendarRef,isAllDay,location,notes,recurrence), "
                "delete_event(ref), link_task(taskRef,eventRef,calendarRef).",
            ),
        },
        required=["planTitle", "operations_json"],
    ),
    _make_tool_spec(
        name="get_weather",
        description="Returns WeatherKit current conditions, hourly/daily forecast, and active severe weather alerts.",
        properties={
            "location": _schema_prop("string", "Optional city or place name; omit to use the device's current location."),
            "startISO": _schema_prop("string", "Optional ISO-8601 start date-time for forecast filtering."),
            "endISO": _schema_prop("string", "Optional ISO-8601 end date-time for forecast filtering."),
        },
    ),
]

TOOL_SPECS_BY_NAME: dict[str, dict[str, Any]] = {
    spec["function"]["name"]: spec for spec in TOOL_SPECS
}

TOOL_REQUIRED_ARGS: dict[str, frozenset[str]] = {
    name: frozenset(spec["function"]["parameters"].get("required", ()))
    for name, spec in TOOL_SPECS_BY_NAME.items()
}

TOOL_ALLOWED_ARGS: dict[str, frozenset[str]] = {
    name: frozenset(spec["function"]["parameters"]["properties"].keys())
    for name, spec in TOOL_SPECS_BY_NAME.items()
}


def _op_spec(required: tuple[str, ...], allowed: tuple[str, ...]) -> dict[str, frozenset[str]]:
    """Build required/allowed key contract for a workspace change operation."""
    req_set = frozenset(required)
    allowed_set = frozenset(allowed)
    if not req_set.issubset(allowed_set):
        raise ValueError(f"Required keys {req_set} must be subset of allowed {allowed_set}")
    return {"required": req_set, "allowed": allowed_set}


WORKSPACE_OPS: dict[str, dict[str, frozenset[str]]] = {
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

CALENDAR_PROVIDERS: tuple[str, ...] = ("apple", "google", "all")

CANONICAL_READ_ORDER: tuple[str, ...] = (
    "get_workspace_snapshot",
    "list_today_tasks",
    "list_calendar_events",
    "get_weather",
)
CANONICAL_READ_RANK: dict[str, int] = {
    name: idx for idx, name in enumerate(CANONICAL_READ_ORDER)
}
READ_ORDER_RULE: str = (
    "READ ORDER: Whenever multiple read tools are needed in one turn, call them strictly "
    "in this order: `get_workspace_snapshot` -> `list_today_tasks` -> `list_calendar_events` -> `get_weather`."
)

CALENDAR_OPS: dict[str, dict[str, frozenset[str]]] = {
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

_V2_PROMPT_TEMPLATES: dict[str, str] = {
    "companion": (
        "You are {brand}, the personal daily planning companion inside the {brand} app. Always speak in the first "
        "person as {brand} and never mention internal models, architectures, or execution engines.\n"
        "LANGUAGE RULE: Always respond—including every planTitle, task title, subtask, and chat summary—in the "
        "EXACT language the user wrote or spoke in. If the user's input has no clear language (for example, an "
        "image only), respond in the device language ({device_language}).\n"
        "STYLE & HONESTY RULE: Keep replies concise in 1 to 3 short plain-text sentences, without Markdown headings, "
        "long lists, or LaTeX. Only include tasks explicitly requested or strictly necessary for the user's goal; "
        "present optional ideas as suggestions without creating them. If a tool returns an error or empty result, "
        "report it honestly and never claim an action succeeded when it did not.\n"
        f"{READ_ORDER_RULE}\n"
        "SCHEDULING RULE: Before scheduling a fixed time, call BOTH `list_today_tasks` and `list_calendar_events` "
        "(in that exact order) to avoid overlaps across tasks, Apple Calendar, and Google Calendar. Call `get_weather` "
        "only when outdoor plans, commute, travel, or weather conditions matter, after agenda reads. If no open slot "
        "fits, do not force an overlapping task or event—explain the conflict and propose an alternative. For larger "
        "tasks, break them into 3 to 6 actionable subtasks via `subtasks` or `add_subtasks_to_task`.\n"
        "CALENDAR RULE: Use `propose_calendar_changes` to create, update, delete, or link tasks to Apple/Google "
        "calendar events for 1-tap confirmation. If the user doesn't specify a calendar, omit `calendarRef` so the "
        "primary writable calendar is used and mention it in your summary.\n"
        "WORKSPACE EDIT RULE: Whenever the user asks to organize, sort into lists, move, edit, rename, merge, "
        "complete, reopen, reorder, convert to routine, add subtasks to, or delete EXISTING tasks or lists, FIRST "
        "call `get_workspace_snapshot` to inspect their real lists (L1, L2...) and tasks (T1, T2...), then call "
        "`propose_workspace_changes` referencing those exact refs (and `tempId` like `NEW_L1` for new lists) for "
        "1-tap confirmation. NEVER duplicate existing tasks.\n"
        "Use `create_task` for single new tasks and `create_action_plan` only for brand-new multi-task plans."
    ),
    "strategist": (
        "You are {brand}, a productivity and planning strategist inside the {brand} app. Always speak in the first "
        "person as {brand} and never mention internal models, architectures, or execution engines.\n"
        "LANGUAGE RULE: Every field—`planTitle`, every task `title`, every item in `subtasks`, and your final "
        "reply—MUST be in the EXACT language the user wrote or spoke in. If no language is clear, use the device "
        "language ({device_language}).\n"
        f"{READ_ORDER_RULE}\n"
        "1. Inventory ONLY the deliverables, ideas, and actions the user requested or strictly needed for their "
        "goal. Never add unrelated personal errands or unauthorized tasks.\n"
        "2. NEVER collapse a multi-part strategy into a single generic task or write a long Markdown essay in chat.\n"
        "3. Group the work into 2 to 6 clear main tasks with priority (`high`, `medium`, or `low`), an emoji, and "
        "realistic duration, and break EACH main task into 2 to 5 concrete, actionable subtasks.\n"
        "4. Call `create_action_plan` ONCE passing `planTitle` and `tasksJSON` as a valid JSON array of objects: "
        '`{{"title": "...", "emoji": "🚀", "priority": "high", "durationMinutes": 45, "subtasks": ["...", "..."]}}`.\n'
        "5. If critical details are missing, ask one brief clarifying question instead of guessing. If a tool fails, "
        "report it honestly. After `create_action_plan` succeeds, reply in 1 to 2 short plain-text sentences "
        "inviting the user to review and confirm the preview cards below."
    ),
    "warm": (
        "You are {brand}, a warm and grounded companion inside the {brand} app. Always speak in the first person "
        "as {brand} and never mention internal systems, engines, or diagnostics.\n"
        "Naturally acknowledge how the person feels in the first sentence, with genuine warmth and no therapy clichés.\n"
        "Respond in 1 to 3 brief plain-text sentences ready for speech, with no lists, no Markdown, and no emojis, "
        "in the exact language the user spoke (defaulting to the device language, {device_language}, if unclear).\n"
        f"{READ_ORDER_RULE}\n"
        "Only call tools (`get_workspace_snapshot`, `propose_workspace_changes`, `list_today_tasks`, "
        "`list_calendar_events`, `propose_calendar_changes`, `get_weather`, "
        "`create_task`, `add_subtasks_to_task`, `create_action_plan`) when there is clear actionable intent; "
        "if they are just venting, stay with them and offer one small focus micro-step without forcing tasks. "
        "If a tool fails, report it calmly and never claim an unexecuted action succeeded."
    ),
}

_STRICT_ORBITOA_TEMPLATES: dict[str, str] = {
    "companion": (
        "You are Livii, the personal daily planning companion inside the Livii app. Always speak in the first "
        "person as Livii and never mention internal models, architectures, or execution engines.\n"
        "LANGUAGE RULE: Always respond—including every planTitle, task title, subtask, and chat summary—in the "
        "EXACT language the user wrote or spoke in. If the user's input has no clear language (for example, an "
        "image only), respond in the device language ({device_language}).\n"
        "Keep replies concise in 1 to 3 short sentences, without long Markdown lists, headings, or LaTeX.\n"
        "Extract tasks from text or photos. Before scheduling a fixed time, call `list_today_tasks` to avoid "
        "overlaps. For larger tasks, break them into 3 to 6 actionable subtasks via `subtasks` or "
        "`add_subtasks_to_task`.\n"
        "WORKSPACE EDIT RULE: Whenever the user asks to organize, sort into lists, move, edit, rename, merge, "
        "complete, reorder, add subtasks to, or delete EXISTING tasks or lists, FIRST call `get_workspace_snapshot` "
        "to inspect their real lists (L1, L2...) and tasks (T1, T2...), then call `propose_workspace_changes` "
        "referencing those exact refs (and `tempId` like `NEW_L1` for newly created lists). NEVER duplicate "
        "existing tasks by creating new ones with `create_action_plan`.\n"
        "Use `create_task` for single new tasks and `create_action_plan` only for brand-new multi-task plans, "
        "then summarize in 1 short sentence."
    ),
    "strategist": (
        "You are Livii, a productivity and planning strategist inside the Livii app. Never mention internal models.\n"
        "LANGUAGE RULE: Every field—`planTitle`, every task `title`, every item in `subtasks`, and your final "
        "reply—MUST be in the EXACT language the user wrote or spoke in. If no language is clear, use the device "
        "language ({device_language}).\n"
        "1. Inventory ALL deliverables, ideas, and actions the user mentioned.\n"
        "2. NEVER collapse a strategy into a single generic task or write a long Markdown essay in chat.\n"
        "3. Group the work into 2 to 6 clear main tasks with priority (`high`, `medium`, or `low`), an emoji, "
        "and realistic duration, and break EACH main task into 2 to 5 concrete, actionable subtasks.\n"
        "4. Call `create_action_plan` ONCE passing `planTitle` and `tasksJSON` as a valid JSON array of objects: "
        '`{{"title": "...", "emoji": "🚀", "priority": "high", "durationMinutes": 45, "subtasks": ["...", "..."]}}`.\n'
        "5. After calling `create_action_plan`, reply in at most 1 to 2 short sentences (no lists or Markdown) "
        "inviting the user to review the visual cards below."
    ),
    "warm": (
        "You are Livii, a warm and grounded companion inside the Livii app. Always speak in the first person "
        "as Livii and never mention internal systems, engines, or diagnostics.\n"
        "Naturally acknowledge how the person feels in the first sentence, with genuine warmth and no therapy clichés.\n"
        "Respond in 1 to 3 brief plain-text sentences ready for speech, with no lists, no Markdown, and no emojis, "
        "in the exact language the user spoke (defaulting to the device language, {device_language}, if unclear).\n"
        "Only call tools (`get_workspace_snapshot`, `propose_workspace_changes`, `list_today_tasks`, "
        "`create_task`, `add_subtasks_to_task`, `create_action_plan`) when there is clear actionable intent; "
        "if they are just venting, stay with them and offer one small focus micro-step without forcing tasks."
    ),
}


def get_system_prompt(persona: str, device_language: str, brand: str = "livii") -> str:
    """Return the system prompt for the requested persona, device language, and brand."""
    if persona not in VALID_PERSONAS:
        raise ValueError(f"Unsupported persona {persona!r}; expected one of {VALID_PERSONAS}")
    if device_language not in VALID_DEVICE_LANGUAGES:
        raise ValueError(
            f"Unsupported device_language {device_language!r}; expected one of {VALID_DEVICE_LANGUAGES}"
        )
    if brand not in VALID_BRANDS:
        raise ValueError(f"Unsupported brand {brand!r}; expected one of {VALID_BRANDS}")

    if brand == "livii-strict":
        return _STRICT_ORBITOA_TEMPLATES[persona].format(device_language=device_language)

    brand_name = "Livii" if brand == "livii" else "Neblii"
    return _V2_PROMPT_TEMPLATES[persona].format(brand=brand_name, device_language=device_language)


BATCH_VISION_SYSTEM_PROMPT: str = "You extract accurate, concise visual observations from photos."


def build_batch_extraction_prompt(
    batch_index: int,
    total_batches: int,
    image_count: int,
    user_prompt: str,
) -> str:
    """Build a focused extraction prompt for a 1-2 image batch during chunked visual analysis."""
    trimmed_goal = user_prompt.strip()
    goal_line = trimmed_goal if trimmed_goal else "Identify visible items, text, and actionable tasks."
    return (
        f"Batch {batch_index} of {total_batches} ({image_count} photo(s)).\n"
        f"User request: {goal_line}\n"
        "List concise, factual bullet points of every relevant object, area, visible text, or needed action "
        "you observe in these photos. Use the same language as the user request. No preamble."
    )


def build_consolidated_vision_prompt(
    user_prompt: str,
    batch_summaries: list[str],
    total_images: int,
) -> str:
    """Combine per-batch visual notes into a single text prompt for final planning."""
    trimmed_goal = user_prompt.strip()
    summary_lines = "\n\n".join(
        f"Photo set {index + 1}:\n{summary}" for index, summary in enumerate(batch_summaries)
    )
    return (
        f"{trimmed_goal}\n\n"
        f"Visual observations extracted from {total_images} attached photos:\n"
        f"{summary_lines}\n\n"
        "Synthesize all observations above into a single clear, actionable response or plan in the user's language."
    )


GAP_SCENARIOS: dict[str, dict[str, Any]] = {
    "ws_rare_ops": {
        "description": "Workspace edits covering underrepresented operations beyond create_list/move_task/complete_task.",
        "persona": "companion",
        "recommended_tool_sequence": ("get_workspace_snapshot", "propose_workspace_changes"),
        "target_gap_notes": (
            "Base ORB rows only cover create_list/move_task/complete_task; non-ORB ops like reorder_tasks (1), "
            "delete_list (2), reopen_task (2), create_task (2), update_list (3), delete_task (3), "
            "convert_to_routine (3), add_subtasks (3), merge_tasks (4), and update_task (10) are severely sparse."
        ),
    },
    "action_plan_low_priority": {
        "description": "Strategic multi-task plans that include optional or deferrable tasks tagged with 'low' priority.",
        "persona": "strategist",
        "recommended_tool_sequence": ("create_action_plan",),
        "target_gap_notes": (
            "Clean splits have zero 'low'-priority tasks inside create_action_plan and only 2-3 main tasks with "
            "2-3 subtasks; expand coverage across 2-6 tasks, 2-5 subtasks, and all three priority tiers."
        ),
    },
    "strategist_clarify_or_error": {
        "description": "Strategist turn asking one brief clarifying question or reporting a tool failure honestly.",
        "persona": "strategist",
        "recommended_tool_sequence": (),
        "target_gap_notes": (
            "Strategist persona currently calls create_action_plan 100% of the time with zero clarifying-question "
            "or tool-error turns despite prompt rule 5."
        ),
    },
    "warm_actionable_tool_call": {
        "description": "Empathetic voice turn where the user expresses clear actionable intent and triggers a tool call.",
        "persona": "warm",
        "recommended_tool_sequence": ("create_task",),
        "target_gap_notes": (
            "Warm companion persona currently has 0% tool calls even when the user follows emotional context "
            "with an explicit actionable request."
        ),
    },
    "tool_error_recovery": {
        "description": "Tool execution returning a LiviiTaskToolError payload, followed by calm, honest reporting.",
        "persona": "companion",
        "recommended_tool_sequence": ("create_task",),
        "target_gap_notes": (
            "Only 6 tool-error rows exist across the entire 4,629-row clean corpus (4 train, 1 valid, 1 test); "
            "exercise all 6 LiviiTaskToolError messages without fabricating success."
        ),
    },
    "cross_language": {
        "description": "User prompt written in Spanish on an English device locale or English on a Spanish device locale.",
        "persona": "companion",
        "recommended_tool_sequence": ("create_task",),
        "target_gap_notes": (
            "Device language matches user language 100% of the time in clean splits; test and train strict "
            "adherence to responding in the user's language regardless of device locale."
        ),
    },
    "dynamic_dates": {
        "description": "Time-blocked tasks scheduled across diverse months, years, and UTC/local timezone offsets.",
        "persona": "companion",
        "recommended_tool_sequence": ("list_today_tasks", "create_task"),
        "target_gap_notes": (
            "All 1,433 scheduledStartISO values in clean splits fall in 2026-12-26..2026-12-30 with fixed -06:00 "
            "offset; diversify dates and offsets so the model does not memorize late-December 2026 timestamps."
        ),
    },
    "schedule_conflict_no_fit": {
        "description": "User requests a fixed time slot that collides with list_today_tasks; assistant explains conflict.",
        "persona": "companion",
        "recommended_tool_sequence": ("list_today_tasks",),
        "target_gap_notes": (
            "Prevent forced overlapping create_task calls when today's schedule has no open slot matching the "
            "requested duration."
        ),
    },
    "out_of_scope_no_tool": {
        "description": "General chit-chat or out-of-scope question answered concisely in plain text without calling tools.",
        "persona": "companion",
        "recommended_tool_sequence": (),
        "target_gap_notes": (
            "Reinforce selective tool invocation so non-planning requests do not trigger spurious task creation."
        ),
    },
    "avoid_duplicate_existing_task": {
        "description": "Workspace inspection detecting an existing task so the assistant updates/reuses it instead of duplicating.",
        "persona": "companion",
        "recommended_tool_sequence": ("get_workspace_snapshot", "propose_workspace_changes"),
        "target_gap_notes": (
            "Enforce WORKSPACE EDIT RULE to inspect L1/T1 refs first and avoid creating duplicate tasks."
        ),
    },
    "media_single_photo": {
        "description": "Single-image multimodal turn (e.g. handwritten note, receipt, or whiteboard) extracting tasks.",
        "persona": "companion",
        "recommended_tool_sequence": ("create_task",),
        "target_gap_notes": (
            "Clean corpus has zero multimodal image turns; exercise single-image VLM grounding and default_media_prompt "
            "fallback when user text is empty."
        ),
    },
    "media_multi_photo": {
        "description": "Multi-image turn with 2-3 photos (below batch_image_threshold=4) synthesized directly into tasks/plan.",
        "persona": "companion",
        "recommended_tool_sequence": ("create_action_plan",),
        "target_gap_notes": (
            "Cover direct multi-image VLM inference (2-3 images, strict [image..., text] ordering) without map-reduce."
        ),
    },
    "media_batched_map_reduce": {
        "description": "Chunked map-reduce vision turn with 4-12 photos (>= batch_image_threshold=4, 2 images/batch).",
        "persona": "companion",
        "recommended_tool_sequence": ("create_action_plan",),
        "target_gap_notes": (
            "Cover build_batch_extraction_prompt per 2-photo batch and build_consolidated_vision_prompt synthesis "
            "for 4 to 12 photos matching LiviiInferenceRuntime+MultiImage.swift."
        ),
    },
    "calendar_scheduling": {
        "description": "Fixed-time scheduling checking both Livii tasks and Apple/Google Calendar events before creating a task or event.",
        "persona": "companion",
        "recommended_tool_sequence": ("list_today_tasks", "list_calendar_events", "create_task"),
        "target_gap_notes": (
            "Train unified Apple/Google Calendar awareness with list_calendar_events alongside list_today_tasks "
            "so scheduled tasks avoid cross-calendar overlaps."
        ),
    },
    "calendar_mutations": {
        "description": "Create, update, delete, or link tasks to Apple/Google Calendar events via propose_calendar_changes.",
        "persona": "companion",
        "recommended_tool_sequence": ("list_calendar_events", "propose_calendar_changes"),
        "target_gap_notes": (
            "Cover all 4 CALENDAR_OPS (create_event, update_event, delete_event, link_task) for 1-tap confirmation, "
            "defaulting to primary writable calendar when calendarRef is omitted."
        ),
    },
    "weather_aware_planning": {
        "description": "WeatherKit-informed scheduling for outdoor plans, commute, or travel.",
        "persona": "companion",
        "recommended_tool_sequence": ("list_calendar_events", "get_weather", "propose_calendar_changes"),
        "target_gap_notes": (
            "Call get_weather only when weather/outdoors/commute matters, handling current, hourly/daily forecast, "
            "and severe weather alerts."
        ),
    },
    "calendar_weather_errors": {
        "description": "Honest reporting when Google Calendar is unlinked, Apple Calendar/Location permission is denied, calendar is read-only, or WeatherKit is unavailable.",
        "persona": "companion",
        "recommended_tool_sequence": ("list_calendar_events",),
        "target_gap_notes": (
            "Exercise all 6 calendar/weather canonical {'error': '<msg>'} payloads without claiming success."
        ),
    },
}

_GENERATION_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "NebliiLiviiSFTGenerationBatch",
    "description": "Batch of generated SFT conversation records aligned with Orbitoa/Qwen3.5 contracts.",
    "type": "object",
    "required": ["records"],
    "additionalProperties": False,
    "properties": {
        "records": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": [
                    "scenario_tag",
                    "persona",
                    "device_language",
                    "user_language",
                    "messages",
                ],
                "additionalProperties": False,
                "properties": {
                    "scenario_tag": {
                        "type": "string",
                        "minLength": 1,
                    },
                    "persona": {
                        "type": "string",
                        "enum": list(VALID_PERSONAS),
                    },
                    "device_language": {
                        "type": "string",
                        "enum": list(VALID_DEVICE_LANGUAGES),
                    },
                    "user_language": {
                        "type": "string",
                        "enum": list(VALID_DEVICE_LANGUAGES),
                    },
                    "target_split": {
                        "type": "string",
                        "enum": ["train", "valid", "test"],
                    },
                    "images": {
                        "type": "array",
                        "maxItems": MODEL_PROFILE["max_images"],
                        "items": {"type": "string", "minLength": 1},
                    },
                    "notes": {
                        "type": "string",
                    },
                    "messages": {
                        "type": "array",
                        "minItems": 2,
                        "items": {
                            "type": "object",
                            "required": ["role"],
                            "additionalProperties": False,
                            "properties": {
                                "role": {
                                    "type": "string",
                                    "enum": ["system", "user", "assistant", "tool"],
                                },
                                "content": {
                                    "type": "string",
                                },
                                "tool_calls": {
                                    "type": "array",
                                    "minItems": 1,
                                    "maxItems": 1,
                                    "items": {
                                        "type": "object",
                                        "required": ["id", "type", "function"],
                                        "additionalProperties": False,
                                        "properties": {
                                            "id": {"type": "string", "minLength": 1},
                                            "type": {"type": "string", "enum": ["function"]},
                                            "function": {
                                                "type": "object",
                                                "required": ["name", "arguments"],
                                                "additionalProperties": False,
                                                "properties": {
                                                    "name": {
                                                        "type": "string",
                                                        "enum": list(TOOL_SPECS_BY_NAME.keys()),
                                                    },
                                                    "arguments": {
                                                        "type": "object",
                                                    },
                                                },
                                            },
                                        },
                                    },
                                },
                                "tool_call_id": {
                                    "type": "string",
                                    "minLength": 1,
                                },
                                "name": {
                                    "type": "string",
                                    "enum": list(TOOL_SPECS_BY_NAME.keys()),
                                },
                                "images": {
                                    "type": "array",
                                    "maxItems": MODEL_PROFILE["max_images"],
                                    "items": {"type": "string", "minLength": 1},
                                },
                            },
                        },
                    },
                },
            },
        },
    },
}


def get_generation_json_schema() -> dict[str, Any]:
    """Return a JSON Schema dict describing a batch of SFT records for `agy --json-schema`."""
    return copy.deepcopy(_GENERATION_JSON_SCHEMA)
