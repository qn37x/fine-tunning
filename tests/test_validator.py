"""Unit tests for dataset_gen.validator (SFT validation, deduplication, and arg conversion)."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path

from dataset_gen.contracts import (
    BATCH_VISION_SYSTEM_PROMPT,
    TOOL_SPECS,
    get_system_prompt,
)
from dataset_gen.validator import (
    DedupeIndex,
    ValidationResult,
    char_ngrams,
    check_canonical_read_order,
    convert_arguments_format,
    jaccard_similarity,
    messages_hash,
    record_hash,
    unwrap_record,
    user_text_hash,
    validate_jsonl_file,
    validate_record,
)


def _make_clean_record(
    *,
    persona: str = "companion",
    device_language: str = "English",
    brand: str = "neblii",
    user_text: str = "Add buy groceries to my plan for 20 minutes.",
    assistant_text: str = "I added Buy groceries to your plan for 20 minutes.",
    tool_calls: list[dict] | None = None,
    tool_messages: list[dict] | None = None,
    tools: list[dict] | None = None,
    wrapped: bool = False,
) -> dict:
    """Build a valid v2 record for tests."""
    sys_prompt = get_system_prompt(persona, device_language, brand)
    if tool_calls is None and tool_messages is None:
        if persona == "companion":
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_text},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_001",
                            "type": "function",
                            "function": {
                                "name": "create_task",
                                "arguments": {
                                    "title": "Buy groceries",
                                    "emoji": "🛒",
                                    "colorHex": "#D7E7D0",
                                    "durationMinutes": 20,
                                },
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_001",
                    "name": "create_task",
                    "content": json.dumps({"status": "created", "taskId": "uuid-1", "sectionRaw": "anytime"}),
                },
                {"role": "assistant", "content": assistant_text},
            ]
        else:
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": assistant_text},
            ]
    else:
        messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_text}]
        if tool_calls:
            messages.append({"role": "assistant", "tool_calls": tool_calls})
        if tool_messages:
            messages.extend(tool_messages)
        messages.append({"role": "assistant", "content": assistant_text})

    rec = {
        "messages": messages,
        "tools": copy.deepcopy(TOOL_SPECS) if tools is None else tools,
    }
    if wrapped:
        return {"synthetic_id": "SYN-TEST-1", "target_split": "train", "record": rec}
    return rec


def _make_action_plan_record(*, priority: str = "low", tasks_override: str | None = None) -> dict:
    tasks = [
        {
            "title": "Draft launch checklist",
            "emoji": "📋",
            "priority": priority,
            "durationMinutes": 30,
            "subtasks": ["List milestones", "Assign owners"],
        },
        {
            "title": "Prepare announcement post",
            "emoji": "📣",
            "priority": "medium",
            "durationMinutes": 25,
            "subtasks": ["Write copy", "Pick screenshots"],
        },
    ]
    tasks_json = tasks_override if tasks_override is not None else json.dumps(tasks)
    return _make_clean_record(
        persona="strategist",
        user_text="Help me plan a small product launch.",
        assistant_text="Review and confirm the launch plan cards below.",
        tool_calls=[
            {
                "id": "call_plan_1",
                "type": "function",
                "function": {
                    "name": "create_action_plan",
                    "arguments": {
                        "planTitle": "Product Launch Plan",
                        "tasksJSON": tasks_json,
                    },
                },
            }
        ],
        tool_messages=[
            {
                "role": "tool",
                "tool_call_id": "call_plan_1",
                "name": "create_action_plan",
                "content": json.dumps({"status": "preview_ready", "taskCount": 2}),
            }
        ],
    )


def _make_workspace_record(ops: list[dict] | str) -> dict:
    ops_json = ops if isinstance(ops, str) else json.dumps(ops)
    return {
        "messages": [
            {"role": "system", "content": get_system_prompt("companion", "English", "livii")},
            {"role": "user", "content": "Clean up my workspace tasks."},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_ws_1",
                        "type": "function",
                        "function": {"name": "get_workspace_snapshot", "arguments": {"scope": "active"}},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_ws_1",
                "name": "get_workspace_snapshot",
                "content": json.dumps({"listCount": 1, "lists": [{"ref": "L1", "name": "Inbox"}], "taskCount": 1, "tasks": [{"ref": "T1", "title": "Old task"}]}),
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_ws_2",
                        "type": "function",
                        "function": {
                            "name": "propose_workspace_changes",
                            "arguments": {"planTitle": "Workspace Cleanup", "operations_json": ops_json},
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_ws_2",
                "name": "propose_workspace_changes",
                "content": json.dumps({"status": "changes_preview_ready", "operationCount": 1}),
            },
            {"role": "assistant", "content": "I prepared the workspace updates for your confirmation."},
        ],
        "tools": copy.deepcopy(TOOL_SPECS),
    }


class TestUnwrapRecord(unittest.TestCase):
    def test_unwrap_bare_and_wrapped(self) -> None:
        bare = _make_clean_record()
        self.assertIs(unwrap_record(bare), bare)

        wrapped = {"synthetic_id": "SYN-1", "record": bare}
        self.assertIs(unwrap_record(wrapped), bare)

        empty = {}
        self.assertIs(unwrap_record(empty), empty)
        both = {"messages": [], "record": "ignored"}
        self.assertIs(unwrap_record(both), both)

    def test_unwrap_invalid_types(self) -> None:
        with self.assertRaises(TypeError):
            unwrap_record(["not", "a", "dict"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            unwrap_record({"synthetic_id": "x", "record": "invalid"})


class TestValidateRecordStructureAndTools(unittest.TestCase):
    def test_valid_clean_records_pass(self) -> None:
        for persona in ("companion", "strategist", "warm"):
            for lang in ("English", "Spanish"):
                for brand in ("livii", "neblii", "livii-strict"):
                    text = (
                        "Entiendo lo pesado que fue tu día. Respira un momento."
                        if persona == "warm"
                        else "Everything is set for your plan ✨."
                    )
                    rec = _make_clean_record(
                        persona=persona,
                        device_language=lang,
                        brand=brand,
                        assistant_text=text,
                    )
                    res = validate_record(rec, expected_brand=brand)
                    self.assertIsInstance(res, ValidationResult)
                    self.assertTrue(res.ok, f"Expected ok for {(persona, lang, brand)}: {res.errors}")
                    self.assertEqual(res.errors, [])

    def test_wrapped_record_passes(self) -> None:
        wrapped = _make_clean_record(wrapped=True)
        self.assertIn("record", wrapped)
        res = validate_record(wrapped)
        self.assertTrue(res.ok, res.errors)

    def test_non_dict_and_bad_messages_fail(self) -> None:
        self.assertFalse(validate_record("bad").ok)  # type: ignore[arg-type]
        self.assertFalse(validate_record({"messages": [], "tools": copy.deepcopy(TOOL_SPECS)}).ok)
        self.assertFalse(validate_record({"messages": "nope", "tools": copy.deepcopy(TOOL_SPECS)}).ok)

    def test_tools_validation_and_returns_rejected(self) -> None:
        rec = _make_clean_record()
        rec["tools"][0]["returns"] = {"type": "object"}
        res = validate_record(rec)
        self.assertFalse(res.ok)
        self.assertTrue(any("returns" in e for e in res.errors))

        # returns inside function, extra top key, non-dict tool entry
        rec_fn_ret = _make_clean_record()
        rec_fn_ret["tools"][0]["function"]["returns"] = {"type": "object"}
        rec_fn_ret["tools"][1]["extraKey"] = 1
        rec_fn_ret["tools"][2] = "not-a-dict"
        self.assertFalse(validate_record(rec_fn_ret).ok)

        # Malformed property schema (non-dict property, wrong type, wrong items)
        rec_prop = _make_clean_record()
        rec_prop["tools"][2]["function"]["parameters"]["properties"]["subtasks"] = "not-a-dict"
        rec_prop["tools"][2]["function"]["parameters"]["properties"]["title"] = {"type": "integer"}
        rec_prop["tools"][3]["function"]["parameters"]["properties"]["steps"] = {
            "type": "array",
            "items": {"type": "integer"},
        }
        res_prop = validate_record(rec_prop)
        self.assertFalse(res_prop.ok)
        self.assertTrue(any("must be a dict" in e for e in res_prop.errors))

        # Malformed required args: unhashable dict, duplicate, non-str, non-list
        for bad_req in ([{}], ["title", "title"], [123], "title"):
            rec_req = _make_clean_record()
            rec_req["tools"][2]["function"]["parameters"]["required"] = bad_req
            self.assertFalse(validate_record(rec_req).ok, f"Should reject required={bad_req!r}")

        # Missing a tool / non-list tools / non-function type / bad description & parameters
        rec2 = _make_clean_record()
        rec2["tools"] = rec2["tools"][:5]
        self.assertFalse(validate_record(rec2).ok)
        self.assertFalse(validate_record(_make_clean_record(tools="bad")).ok)  # type: ignore[arg-type]

        rec_bad_fn = _make_clean_record()
        rec_bad_fn["tools"][0]["type"] = "other"
        rec_bad_fn["tools"][0]["function"]["description"] = "  "
        rec_bad_fn["tools"][1]["function"]["parameters"] = {"type": "array"}
        rec_bad_fn["tools"][3]["function"] = "bad"
        self.assertFalse(validate_record(rec_bad_fn).ok)

        # Disabled tools check allows omitted/custom tools
        rec3 = _make_clean_record(tools=[])
        self.assertTrue(validate_record(rec3, require_standard_tools=False).ok)

    def test_system_message_and_roles(self) -> None:
        # First message not system
        rec = _make_clean_record(persona="warm", assistant_text="I hear you.")
        rec["messages"][0]["role"] = "user"
        self.assertFalse(validate_record(rec).ok)

        # Duplicate system message
        rec2 = _make_clean_record(persona="warm", assistant_text="I hear you.")
        rec2["messages"].insert(1, {"role": "system", "content": "Extra"})
        self.assertFalse(validate_record(rec2).ok)

        # Invalid role
        rec3 = _make_clean_record(persona="warm", assistant_text="I hear you.")
        rec3["messages"].insert(1, {"role": "developer", "content": "Hi"})
        self.assertFalse(validate_record(rec3).ok)

        # Ends on user message
        rec4 = _make_clean_record(persona="warm", assistant_text="I hear you.")
        rec4["messages"].pop()
        self.assertFalse(validate_record(rec4).ok)


class TestToolCallValidation(unittest.TestCase):
    def test_content_key_forbidden_on_tool_calling_assistant(self) -> None:
        for bad_content in (None, "", "thinking"):
            rec = _make_clean_record()
            rec["messages"][2]["content"] = bad_content
            res = validate_record(rec)
            self.assertFalse(res.ok, f"Should fail when content={bad_content!r}")

    def test_tool_calls_count_and_shape(self) -> None:
        # Empty tool_calls
        rec = _make_clean_record()
        rec["messages"][2]["tool_calls"] = []
        self.assertFalse(validate_record(rec).ok)

        # Parallel tool_calls (>1)
        rec2 = _make_clean_record()
        tc = copy.deepcopy(rec2["messages"][2]["tool_calls"][0])
        tc2 = copy.deepcopy(tc)
        tc2["id"] = "call_002"
        rec2["messages"][2]["tool_calls"].append(tc2)
        self.assertFalse(validate_record(rec2).ok)

        # Bad id (empty/whitespace) / non-dict tool_call / non-dict function / type / name / arguments type
        rec3 = _make_clean_record()
        rec3["messages"][2]["tool_calls"][0]["id"] = "   "
        self.assertFalse(validate_record(rec3).ok)

        rec_nondict_tc = _make_clean_record()
        rec_nondict_tc["messages"][2]["tool_calls"] = ["not-a-dict"]
        self.assertFalse(validate_record(rec_nondict_tc).ok)

        rec_nondict_fn = _make_clean_record()
        rec_nondict_fn["messages"][2]["tool_calls"][0]["function"] = "not-a-dict"
        self.assertFalse(validate_record(rec_nondict_fn).ok)

        rec4 = _make_clean_record()
        rec4["messages"][2]["tool_calls"][0]["type"] = "tool"
        self.assertFalse(validate_record(rec4).ok)

        rec5 = _make_clean_record()
        rec5["messages"][2]["tool_calls"][0]["function"]["name"] = "nonexistent_tool"
        self.assertFalse(validate_record(rec5).ok)

        rec6 = _make_clean_record()
        rec6["messages"][2]["tool_calls"][0]["function"]["arguments"] = ["bad"]
        self.assertFalse(validate_record(rec6).ok)

        # JSON string arguments decoding to non-dict
        rec7 = _make_clean_record()
        rec7["messages"][2]["tool_calls"][0]["function"]["arguments"] = "[1, 2]"
        self.assertFalse(validate_record(rec7).ok)

    def test_arguments_json_string_and_arg_keys(self) -> None:
        # Valid JSON string arguments
        rec = _make_clean_record()
        rec["messages"][2]["tool_calls"][0]["function"]["arguments"] = json.dumps(
            rec["messages"][2]["tool_calls"][0]["function"]["arguments"]
        )
        self.assertTrue(validate_record(rec).ok)

        # Invalid JSON string arguments
        rec_bad_json = _make_clean_record()
        rec_bad_json["messages"][2]["tool_calls"][0]["function"]["arguments"] = "{bad"
        self.assertFalse(validate_record(rec_bad_json).ok)

        # Missing required arg (title)
        rec_missing = _make_clean_record()
        rec_missing["messages"][2]["tool_calls"][0]["function"]["arguments"] = {"emoji": "🛒"}
        self.assertFalse(validate_record(rec_missing).ok)

        # Unexpected arg key
        rec_extra = _make_clean_record()
        rec_extra["messages"][2]["tool_calls"][0]["function"]["arguments"]["bogus"] = 1
        self.assertFalse(validate_record(rec_extra).ok)

    def test_create_action_plan_tasks_json(self) -> None:
        self.assertTrue(validate_record(_make_action_plan_record(priority="low")).ok)
        self.assertFalse(validate_record(_make_action_plan_record(priority="urgent")).ok)

        # Missing required field in task item
        bad_tasks = json.dumps([{"title": "Only title", "emoji": "📌", "priority": "high"}])
        self.assertFalse(validate_record(_make_action_plan_record(tasks_override=bad_tasks)).ok)

        # Double-encoded tasksJSON
        double_encoded = json.dumps(json.dumps([
            {
                "title": "Draft",
                "emoji": "📋",
                "priority": "high",
                "durationMinutes": 20,
                "subtasks": ["Step 1"],
            }
        ]))
        self.assertFalse(validate_record(_make_action_plan_record(tasks_override=double_encoded)).ok)

        # Non-string tasksJSON
        rec = _make_action_plan_record()
        rec["messages"][2]["tool_calls"][0]["function"]["arguments"]["tasksJSON"] = []
        self.assertFalse(validate_record(rec).ok)

        # Invalid JSON, empty list, non-dict task item
        for bad in ("{not-json", "[]", "[123]"):
            self.assertFalse(validate_record(_make_action_plan_record(tasks_override=bad)).ok)

        # Empty title/emoji, bool or <=0 durationMinutes, empty or non-str subtasks
        bad_variants = [
            {"title": " ", "emoji": "📋", "priority": "high", "durationMinutes": 10, "subtasks": ["s1"]},
            {"title": "T", "emoji": "", "priority": "high", "durationMinutes": 10, "subtasks": ["s1"]},
            {"title": "T", "emoji": "📋", "priority": "high", "durationMinutes": True, "subtasks": ["s1"]},
            {"title": "T", "emoji": "📋", "priority": "high", "durationMinutes": 0, "subtasks": ["s1"]},
            {"title": "T", "emoji": "📋", "priority": "high", "durationMinutes": 10, "subtasks": []},
            {"title": "T", "emoji": "📋", "priority": "high", "durationMinutes": 10, "subtasks": [1]},
        ]
        for variant in bad_variants:
            self.assertFalse(
                validate_record(_make_action_plan_record(tasks_override=json.dumps([variant]))).ok
            )

    def test_propose_workspace_changes_operations_json(self) -> None:
        valid_ops = [
            {"op": "create_list", "tempId": "NEW_L1", "name": "Errands", "emoji": "🛍️"},
            {"op": "move_task", "ref": "T1", "targetListRef": "NEW_L1"},
            {"op": "reorder_tasks", "secondaryRefs": ["T2", "T1"]},
            {"op": "convert_to_routine", "ref": "T1", "title": "Morning stretch", "steps": ["Stretch 5m"]},
        ]
        self.assertTrue(validate_record(_make_workspace_record(valid_ops), expected_brand="livii").ok)

        # Unknown op
        self.assertFalse(validate_record(_make_workspace_record([{"op": "nuke_all", "ref": "T1"}])).ok)

        # Missing required op key
        self.assertFalse(validate_record(_make_workspace_record([{"op": "move_task", "ref": "T1"}])).ok)

        # Unexpected op key
        self.assertFalse(
            validate_record(_make_workspace_record([{"op": "complete_task", "ref": "T1", "extra": 1}])).ok
        )

        # Double-encoded operations_json, invalid JSON, empty list, non-dict item, non-str
        double_ops = json.dumps(json.dumps([{"op": "complete_task", "ref": "T1"}]))
        for bad_ops in (double_ops, "{bad", "[]", "[123]"):
            self.assertFalse(validate_record(_make_workspace_record(bad_ops)).ok)
        rec_non_str = _make_workspace_record([])
        rec_non_str["messages"][4]["tool_calls"][0]["function"]["arguments"]["operations_json"] = []
        self.assertFalse(validate_record(rec_non_str).ok)

    def test_workspace_create_and_update_task_priority_enum(self) -> None:
        for prio in ("high", "medium", "low"):
            self.assertTrue(
                validate_record(
                    _make_workspace_record([{"op": "create_task", "title": "Pay rent", "priority": prio}]),
                    expected_brand="livii",
                ).ok
            )
            self.assertTrue(
                validate_record(
                    _make_workspace_record([{"op": "update_task", "ref": "T1", "priority": prio}]),
                    expected_brand="livii",
                ).ok
            )

        for bad_prio in ("urgent", "HIGH", "", 123, None):
            res_create = validate_record(
                _make_workspace_record([{"op": "create_task", "title": "Pay rent", "priority": bad_prio}]),
                expected_brand="livii",
            )
            self.assertFalse(res_create.ok, f"Should reject create_task priority={bad_prio!r}")
            res_update = validate_record(
                _make_workspace_record([{"op": "update_task", "ref": "T1", "priority": bad_prio}]),
                expected_brand="livii",
            )
            self.assertFalse(res_update.ok, f"Should reject update_task priority={bad_prio!r}")

    def test_calendar_create_and_update_event_start_before_end_iso(self) -> None:
        def _make_cal_record(ops: list[dict]) -> dict:
            return _make_clean_record(
                brand="livii",
                user_text="Put team sync on my calendar.",
                assistant_text="Staged the calendar update for your confirmation.",
                tool_calls=[
                    {
                        "id": "call_cal_1",
                        "type": "function",
                        "function": {
                            "name": "propose_calendar_changes",
                            "arguments": {
                                "planTitle": "Team sync",
                                "operations_json": json.dumps(ops),
                            },
                        },
                    }
                ],
                tool_messages=[
                    {
                        "role": "tool",
                        "tool_call_id": "call_cal_1",
                        "name": "propose_calendar_changes",
                        "content": json.dumps({"status": "changes_preview_ready", "operationCount": len(ops)}),
                    }
                ],
            )

        # Valid create_event (same tz and cross-tz UTC)
        self.assertTrue(
            validate_record(
                _make_cal_record([
                    {
                        "op": "create_event",
                        "title": "Team sync",
                        "startISO": "2026-06-10T10:00:00-06:00",
                        "endISO": "2026-06-10T11:00:00-06:00",
                    }
                ]),
                expected_brand="livii",
            ).ok
        )
        self.assertTrue(
            validate_record(
                _make_cal_record([
                    {
                        "op": "create_event",
                        "title": "Team sync",
                        "startISO": "2026-06-10T16:00:00Z",
                        "endISO": "2026-06-10T11:30:00-06:00",
                    }
                ]),
                expected_brand="livii",
            ).ok
        )

        # Invalid create_event: startISO == endISO, startISO > endISO, invalid ISO, mixed tz
        bad_create_ops = [
            {
                "op": "create_event",
                "title": "Equal times",
                "startISO": "2026-06-10T10:00:00-06:00",
                "endISO": "2026-06-10T10:00:00-06:00",
            },
            {
                "op": "create_event",
                "title": "Reversed times",
                "startISO": "2026-06-10T12:00:00-06:00",
                "endISO": "2026-06-10T11:00:00-06:00",
            },
            {
                "op": "create_event",
                "title": "Cross-tz reversed",
                "startISO": "2026-06-10T18:00:00-06:00",
                "endISO": "2026-06-10T23:30:00Z",
            },
            {
                "op": "create_event",
                "title": "Bad ISO",
                "startISO": "not-an-iso",
                "endISO": "2026-06-10T11:00:00-06:00",
            },
            {
                "op": "create_event",
                "title": "Mixed tz",
                "startISO": "2026-06-10T10:00:00Z",
                "endISO": "2026-06-10T11:00:00",
            },
        ]
        for op in bad_create_ops:
            res = validate_record(_make_cal_record([op]), expected_brand="livii")
            self.assertFalse(res.ok, f"Expected failure for create_event op={op!r}")

        # Valid update_event cases
        for op in (
            {"op": "update_event", "ref": "EV1", "location": "Zoom"},
            {"op": "update_event", "ref": "EV1", "endISO": "2026-06-10T12:30:00-06:00"},
            {
                "op": "update_event",
                "ref": "EV1",
                "startISO": "2026-06-10T11:00:00-06:00",
                "endISO": "2026-06-10T12:00:00-06:00",
            },
        ):
            self.assertTrue(validate_record(_make_cal_record([op]), expected_brand="livii").ok, f"Expected ok for {op!r}")

        # Invalid update_event cases
        for op in (
            {
                "op": "update_event",
                "ref": "EV1",
                "startISO": "2026-06-10T12:00:00-06:00",
                "endISO": "2026-06-10T12:00:00-06:00",
            },
            {
                "op": "update_event",
                "ref": "EV1",
                "startISO": "2026-06-10T13:00:00-06:00",
                "endISO": "2026-06-10T12:00:00-06:00",
            },
            {"op": "update_event", "ref": "EV1", "startISO": "invalid-iso"},
            {"op": "update_event", "ref": "EV1", "endISO": ""},
            {
                "op": "update_event",
                "ref": "EV1",
                "startISO": "2026-06-10T10:00:00",
                "endISO": "2026-06-10T11:00:00-06:00",
            },
        ):
            res = validate_record(_make_cal_record([op]), expected_brand="livii")
            self.assertFalse(res.ok, f"Expected failure for update_event op={op!r}")

    def test_canonical_read_order_validation(self) -> None:
        def _make_multi_read_record(read_sequence: list[str], *, insert_write_before_last: bool = False) -> dict:
            sys_prompt = get_system_prompt("companion", "English", "livii")
            msgs: list[dict] = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "Check my schedule and weather for an outdoor run at 5 PM."},
            ]
            call_num = 1
            for idx, tool_name in enumerate(read_sequence):
                if insert_write_before_last and idx == len(read_sequence) - 1:
                    cid_w = f"call_w_{call_num}"
                    call_num += 1
                    msgs.append({
                        "role": "assistant",
                        "tool_calls": [{"id": cid_w, "type": "function", "function": {"name": "create_task", "arguments": {"title": "Run"}}}],
                    })
                    msgs.append({
                        "role": "tool",
                        "tool_call_id": cid_w,
                        "name": "create_task",
                        "content": json.dumps({"status": "created"}),
                    })
                cid = f"call_r_{call_num}"
                call_num += 1
                msgs.append({
                    "role": "assistant",
                    "tool_calls": [{"id": cid, "type": "function", "function": {"name": tool_name, "arguments": {}}}],
                })
                msgs.append({
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": tool_name,
                    "content": json.dumps({"ok": True}),
                })
            msgs.append({"role": "assistant", "content": "Checked your schedule and weather."})
            return {"messages": msgs, "tools": copy.deepcopy(TOOL_SPECS)}

        # Valid canonical sequences
        for seq in (
            ["get_workspace_snapshot", "list_today_tasks", "list_calendar_events", "get_weather"],
            ["list_today_tasks", "list_calendar_events"],
            ["list_calendar_events", "get_weather"],
            ["list_calendar_events", "list_calendar_events", "get_weather"],
        ):
            rec = _make_multi_read_record(seq)
            self.assertEqual(check_canonical_read_order(rec["messages"]), [])
            self.assertTrue(validate_record(rec, expected_brand="livii").ok)

        # Read separated by write tool starts a fresh read block
        separated = _make_multi_read_record(["get_weather", "list_today_tasks"], insert_write_before_last=True)
        self.assertEqual(check_canonical_read_order(separated["messages"]), [])
        self.assertTrue(validate_record(separated, expected_brand="livii").ok)

        # Out-of-order contiguous read sequences must fail
        for bad_seq in (
            ["list_calendar_events", "list_today_tasks"],
            ["get_weather", "list_calendar_events"],
            ["list_today_tasks", "get_workspace_snapshot"],
            ["get_weather", "list_today_tasks"],
        ):
            bad_rec = _make_multi_read_record(bad_seq)
            self.assertGreater(len(check_canonical_read_order(bad_rec["messages"])), 0)
            res = validate_record(bad_rec, expected_brand="livii")
            self.assertFalse(res.ok, f"Should reject non-canonical read order {bad_seq}")

    def test_tool_call_pairing_and_tool_message_validation(self) -> None:
        # Mismatched tool_call_id
        rec = _make_clean_record()
        rec["messages"][3]["tool_call_id"] = "wrong_id"
        self.assertFalse(validate_record(rec).ok)

        # Mismatched tool name
        rec2 = _make_clean_record()
        rec2["messages"][3]["name"] = "list_today_tasks"
        self.assertFalse(validate_record(rec2).ok)

        # Invalid JSON in tool.content
        rec3 = _make_clean_record()
        rec3["messages"][3]["content"] = "not json"
        self.assertFalse(validate_record(rec3).ok)

        # Unanswered tool call (tool_calls without tool_messages)
        rec4 = _make_clean_record(
            tool_calls=[
                {
                    "id": "call_orphan",
                    "type": "function",
                    "function": {"name": "list_today_tasks", "arguments": {}},
                }
            ]
        )
        res4 = validate_record(rec4)
        self.assertFalse(res4.ok)
        self.assertTrue(any("Unanswered tool_call_id" in e for e in res4.errors))

        # Orphan tool message (tool_messages without tool_calls)
        rec5 = _make_clean_record(
            tool_messages=[
                {"role": "tool", "tool_call_id": "call_x", "name": "create_task", "content": "{}"}
            ]
        )
        res5 = validate_record(rec5)
        self.assertFalse(res5.ok)
        self.assertTrue(any("without preceding tool_call" in e for e in res5.errors))


        # Duplicate tool_call_id across two tool calls in same conversation
        dup_id_rec = _make_workspace_record([{"op": "complete_task", "ref": "T1"}])
        dup_id_rec["messages"][4]["tool_calls"][0]["id"] = "call_ws_1"
        dup_id_rec["messages"][5]["tool_call_id"] = "call_ws_1"
        res_dup_id = validate_record(dup_id_rec)
        self.assertFalse(res_dup_id.ok)
        self.assertTrue(any("duplicated in conversation" in e for e in res_dup_id.errors))


class TestFormattingBrandAndCollisions(unittest.TestCase):
    def test_forbidden_assistant_formatting(self) -> None:
        bad_texts = [
            "",
            "   ",
            "<think>internal",
            "<think id=\"1\">internal",
            "Done!</think>",
            "<thought>hmm",
            "Here is your plan:\n- Task one\n- Task two",
            "Here is your plan:\n* Task one",
            "Here is your plan:\n+ Task one",
            "Here is your plan:\n• Task one",
            "Here is your plan:\n1. Task one",
            "Here is your plan:\n1) Task one",
            "# Daily Plan\nAll done.",
            "Budget is $$x^2 + y^2$$ today.",
            "Formula: \\[a + b\\]",
            "Inline: \\(a + b\\)",
            "Env: \\begin{itemize}\\item a\\end{itemize}",
            "```json\n{}\n```",
            "~~~\ncode\n~~~",
        ]
        for txt in bad_texts:
            rec_simple = _make_clean_record(persona="warm", assistant_text=txt)
            res = validate_record(rec_simple)
            self.assertFalse(res.ok, f"Should reject formatting in {txt!r}")

        # Currency dollar sign is fine (not LaTeX block)
        ok_rec = _make_clean_record(persona="warm", assistant_text="Saving $50 today is a solid first step.")
        self.assertTrue(validate_record(ok_rec).ok)

    def test_warm_persona_forbids_emojis(self) -> None:
        bad_warm = _make_clean_record(persona="warm", assistant_text="Take a deep breath today 💙")
        self.assertFalse(validate_record(bad_warm).ok)

        bad_warm_sparkle = _make_clean_record(persona="warm", assistant_text="You got this ✨")
        self.assertFalse(validate_record(bad_warm_sparkle).ok)

        # Companion can use emojis
        ok_comp = _make_clean_record(assistant_text="Added Buy groceries 🛒 to your plan!")
        self.assertTrue(validate_record(ok_comp).ok)

    def test_expected_brand_and_persona_enforcement(self) -> None:
        rec_neblii = _make_clean_record(brand="neblii")
        self.assertTrue(validate_record(rec_neblii, expected_brand="neblii").ok)
        self.assertFalse(validate_record(rec_neblii, expected_brand="livii").ok)

        # Wrong brand in assistant text independent of system prompt
        bad_reply_neblii = _make_clean_record(brand="neblii", assistant_text="Livii added that for you.")
        self.assertFalse(validate_record(bad_reply_neblii, expected_brand="neblii").ok)
        bad_reply_strict = _make_clean_record(brand="livii-strict", assistant_text="Neblii added that for you.")
        self.assertFalse(validate_record(bad_reply_strict, expected_brand="livii-strict").ok)

        # Persona metadata cannot bypass warm no-emoji rule or conflict with system prompt
        warm_bypass = _make_clean_record(persona="warm", assistant_text="Take a breath 💙")
        warm_bypass["persona"] = "companion"
        res_bypass = validate_record(warm_bypass)
        self.assertFalse(res_bypass.ok)
        self.assertTrue(any("emoji" in e for e in res_bypass.errors))
        self.assertTrue(any("conflicts" in e for e in res_bypass.errors))

        bad_meta = _make_clean_record(persona="warm", assistant_text="Take a breath.")
        bad_meta["persona"] = "robot"
        self.assertFalse(validate_record(bad_meta).ok)

        with self.assertRaises(ValueError):
            validate_record(rec_neblii, expected_brand="unknown-brand")

    def test_awkward_template_verb_collisions(self) -> None:
        collisions = [
            "Porfa organiza organizar mi tarde",
            "anota anotar comprar pan",
            "Please Add Plan for tomorrow",
            "Can you add create a task",
            "Help me add organize my week",
        ]
        for prompt in collisions:
            rec = _make_clean_record(user_text=prompt)
            res = validate_record(rec)
            self.assertFalse(res.ok, f"Should reject collision in {prompt!r}")


class TestMediaAndModalities(unittest.TestCase):
    def test_images_rejected_when_allow_media_false(self) -> None:
        rec = _make_clean_record()
        rec["images"] = ["photo.jpg"]
        self.assertFalse(validate_record(rec, allow_media=False).ok)

    def test_media_validation_and_path_traversal_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "media"
            root.mkdir()
            img_file = root / "note.jpg"
            img_file.write_bytes(b"\xff\xd8\xff\xe0fakejpeg")
            empty_file = root / "empty.jpg"
            empty_file.write_bytes(b"")

            outside = Path(tmpdir) / "secret.jpg"
            outside.write_bytes(b"secret")
            symlink_escape = root / "escape.jpg"
            symlink_escape.symlink_to(outside)

            # Valid image
            rec = _make_clean_record()
            rec["modality"] = "vlm_direct"
            rec["images"] = ["note.jpg"]
            self.assertTrue(validate_record(rec, allow_media=True, media_root=root).ok)

            # Message-level images also validated
            rec_msg = _make_clean_record()
            rec_msg["messages"][1]["images"] = ["note.jpg"]
            self.assertTrue(validate_record(rec_msg, allow_media=True, media_root=root).ok)

            # Empty images list or >12 images
            rec_empty = _make_clean_record()
            rec_empty["images"] = []
            res_empty = validate_record(rec_empty, allow_media=True, media_root=root)
            self.assertFalse(res_empty.ok)
            self.assertTrue(any("between 1 and 12" in e for e in res_empty.errors))

            rec_too_many = _make_clean_record()
            rec_too_many["images"] = ["note.jpg"] * 13
            res_too_many = validate_record(rec_too_many, allow_media=True, media_root=root)
            self.assertFalse(res_too_many.ok)
            self.assertTrue(any("between 1 and 12" in e for e in res_too_many.errors))

            # Path traversal '..', backslash traversal, NUL byte, non-list, non-user images
            rec_trav = _make_clean_record()
            rec_trav["images"] = ["../secret.jpg"]
            self.assertFalse(validate_record(rec_trav, allow_media=True, media_root=root).ok)
            self.assertFalse(validate_record(rec_trav, allow_media=True, media_root=None).ok)

            rec_btrav = _make_clean_record()
            rec_btrav["images"] = ["..\\secret.jpg"]
            self.assertFalse(validate_record(rec_btrav, allow_media=True, media_root=root).ok)
            self.assertFalse(validate_record(rec_btrav, allow_media=True, media_root=None).ok)

            # Absolute path rejected when media_root=None and when outside media_root
            rec_abs_no_root = _make_clean_record()
            rec_abs_no_root["images"] = ["/etc/passwd"]
            self.assertFalse(validate_record(rec_abs_no_root, allow_media=True, media_root=None).ok)

            rec_abs = _make_clean_record()
            rec_abs["images"] = [str(outside)]
            self.assertFalse(validate_record(rec_abs, allow_media=True, media_root=root).ok)

            # Non-list images, NUL byte, non-user message images, combined >12
            rec_nonlist = _make_clean_record()
            rec_nonlist["images"] = "note.jpg"
            self.assertFalse(validate_record(rec_nonlist, allow_media=True, media_root=root).ok)

            rec_nul = _make_clean_record()
            rec_nul["images"] = ["note.jpg\x00.png"]
            self.assertFalse(validate_record(rec_nul, allow_media=True, media_root=root).ok)

            rec_asst_img = _make_clean_record(persona="warm", assistant_text="Here.")
            rec_asst_img["messages"][2]["images"] = ["note.jpg"]
            self.assertFalse(validate_record(rec_asst_img, allow_media=True, media_root=root).ok)

            rec_combined = _make_clean_record()
            rec_combined["images"] = ["note.jpg"] * 7
            rec_combined["messages"][1]["images"] = ["note.jpg"] * 6
            self.assertFalse(validate_record(rec_combined, allow_media=True, media_root=root).ok)

            # Empty user text allowed only when media is attached with allow_media=True
            rec_empty_user_media = _make_clean_record(user_text="")
            rec_empty_user_media["images"] = ["note.jpg"]
            self.assertTrue(validate_record(rec_empty_user_media, allow_media=True, media_root=root).ok)
            rec_empty_user_no_media = _make_clean_record(user_text="   ")
            self.assertFalse(validate_record(rec_empty_user_no_media, allow_media=True).ok)

            # Symlink escaping media_root
            rec_sym = _make_clean_record()
            rec_sym["images"] = ["escape.jpg"]
            self.assertFalse(validate_record(rec_sym, allow_media=True, media_root=root).ok)

            # Missing or empty file
            rec_missing = _make_clean_record()
            rec_missing["images"] = ["does_not_exist.jpg"]
            self.assertFalse(validate_record(rec_missing, allow_media=True, media_root=root).ok)

            rec_zero = _make_clean_record()
            rec_zero["images"] = ["empty.jpg"]
            self.assertFalse(validate_record(rec_zero, allow_media=True, media_root=root).ok)

    def test_vlm_map_reduce_batch_allows_bullets_and_omits_tools(self) -> None:
        batch_rec = {
            "modality": "vlm_map_reduce_batch",
            "images": ["img1.jpg", "img2.jpg"],
            "messages": [
                {"role": "system", "content": BATCH_VISION_SYSTEM_PROMPT},
                {"role": "user", "content": "Batch 1 of 2 (2 photo(s)).\nUser request: Organize desk"},
                {"role": "assistant", "content": "- Sticky note: Call dentist\n- Receipt: Pharmacy pickup"},
            ],
        }
        res = validate_record(batch_rec, allow_media=True)
        self.assertTrue(res.ok, res.errors)

        consolidate_rec = _make_clean_record(
            user_text="Photo set 1:\n- Call dentist\nSynthesize into plan.",
            assistant_text="I added Call dentist to your plan.",
        )
        consolidate_rec["modality"] = "vlm_map_reduce_consolidate"
        self.assertTrue(validate_record(consolidate_rec, allow_media=True).ok)

        bad_mod = _make_clean_record()
        bad_mod["modality"] = "audio_only"
        self.assertFalse(validate_record(bad_mod, allow_media=True).ok)


class TestDedupeIndex(unittest.TestCase):
    def test_hashing_and_ngram_helpers(self) -> None:
        r1 = _make_clean_record(user_text="Schedule dentist tomorrow at 10am")
        r1_wrapped = {"synthetic_id": "X", "record": r1}
        self.assertEqual(record_hash(r1), record_hash(r1_wrapped))
        self.assertEqual(messages_hash(r1), messages_hash(r1_wrapped))
        self.assertEqual(user_text_hash(r1), user_text_hash(r1_wrapped))

        # Whitespace & case normalization in user_text_hash
        r2 = _make_clean_record(user_text="  schedule   dentist  TOMORROW at 10am ")
        self.assertEqual(user_text_hash(r1), user_text_hash(r2))

        # Canonical key ordering and UTF-8 preservation in record_hash
        self.assertEqual(record_hash({"b": 2, "a": "ñ"}), record_hash({"a": "ñ", "b": 2}))
        import hashlib
        self.assertEqual(
            record_hash({"a": "ñ"}),
            hashlib.sha256('{"a":"ñ"}'.encode("utf-8")).hexdigest(),
        )

        self.assertEqual(char_ngrams("abcd", n=3), {"abc", "bcd"})
        self.assertEqual(char_ngrams("ab", n=3), {"ab"})
        self.assertEqual(char_ngrams("", n=3), set())
        self.assertAlmostEqual(jaccard_similarity({"a", "b"}, {"b", "c"}), 1 / 3)
        self.assertEqual(jaccard_similarity(set(), {"a"}), 0.0)
        self.assertEqual(jaccard_similarity(set(), set()), 0.0)

    def test_dedupe_index_exact_and_near_duplicates(self) -> None:
        idx = DedupeIndex()
        base = _make_clean_record(
            user_text="Today I feel tired after work and still need to send feedback to candidates from round two.",
            assistant_text="I can help break that down gently.",
        )
        idx.add_record(base, source="train:0")

        # 1. Exact record duplicate (also wrapped)
        is_dup, reason, _ = idx.check({"record": copy.deepcopy(base)})
        self.assertTrue(is_dup)
        self.assertEqual(reason, "exact_record_duplicate")

        # 2. Exact messages duplicate (different tools)
        diff_tools = copy.deepcopy(base)
        diff_tools["tools"] = []
        is_dup, reason, _ = idx.check(diff_tools)
        self.assertTrue(is_dup)
        self.assertEqual(reason, "exact_messages_duplicate")

        # 3. Exact user text duplicate (different assistant reply)
        diff_reply = _make_clean_record(
            user_text="  Today I feel tired after work and still need to send feedback to candidates from round two. ",
            assistant_text="Different assistant summary text here.",
        )
        is_dup, reason, _ = idx.check(diff_reply)
        self.assertTrue(is_dup)
        self.assertEqual(reason, "exact_user_duplicate")

        # 4. Cross-split near duplicate (>= 0.65)
        near_dup = _make_clean_record(
            user_text="Today I feel tired after work and still need to send feedback to candidates before dinner.",
            assistant_text="Another summary.",
        )
        is_dup, reason, detail = idx.check(near_dup, near_dup_threshold=0.65)
        self.assertTrue(is_dup)
        self.assertEqual(reason, "cross_split_near_duplicate")
        self.assertIsNotNone(detail)

        # 5. Distinct record passes
        distinct = _make_clean_record(
            user_text="Buy fresh strawberries and milk at the farmers market on Saturday morning.",
            assistant_text="Added grocery shopping for Saturday.",
        )
        self.assertEqual(idx.check(distinct, near_dup_threshold=0.65), (False, None, None))

        # 6. Best-match near-dup selection & empty user text handling & invalid params
        idx.add_record(near_dup, source="train:1")
        closer = _make_clean_record(
            user_text="Today I feel tired after work and still need to send feedback to candidates before dinner tonight.",
            assistant_text="Ok.",
        )
        is_dup, reason, detail = idx.check(closer, near_dup_threshold=0.65)
        self.assertTrue(is_dup)
        self.assertEqual(reason, "cross_split_near_duplicate")
        self.assertIn("train:1", detail or "")

        empty_user_rec = _make_clean_record(user_text="")
        self.assertEqual(idx.check(empty_user_rec), (False, None, None))
        with self.assertRaises(ValueError):
            char_ngrams("abc", n=0)
        with self.assertRaises(ValueError):
            DedupeIndex(ngram_size=0)
        with self.assertRaises(ValueError):
            idx.check(distinct, near_dup_threshold=1.5)

    def test_add_jsonl_auto_unwraps(self) -> None:
        r1 = _make_clean_record(user_text="Plan my Sunday meal prep.", wrapped=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "syn.jsonl"
            p.write_text(json.dumps(r1) + "\n", encoding="utf-8")
            idx = DedupeIndex()
            added = idx.add_jsonl(p, source="syn")
            self.assertEqual(added, 1)
            is_dup, reason, _ = idx.check(r1["record"])
            self.assertTrue(is_dup)
            self.assertEqual(reason, "exact_record_duplicate")


class TestConvertArgumentsFormat(unittest.TestCase):
    def test_round_trip_without_mutation_or_double_encoding(self) -> None:
        ws_dict = _make_workspace_record([{"op": "complete_task", "ref": "T1"}])
        orig_snapshot = copy.deepcopy(ws_dict)

        as_str = convert_arguments_format(ws_dict, mode="json_string")
        # Original untouched
        self.assertEqual(ws_dict, orig_snapshot)
        # Outer arguments converted to JSON string
        fn_args_str = as_str["messages"][4]["tool_calls"][0]["function"]["arguments"]
        self.assertIsInstance(fn_args_str, str)
        decoded = json.loads(fn_args_str)
        # Nested operations_json must still be a single JSON-encoded string (not double-encoded)
        self.assertIsInstance(decoded["operations_json"], str)
        self.assertEqual(json.loads(decoded["operations_json"]), [{"op": "complete_task", "ref": "T1"}])
        self.assertTrue(validate_record(as_str).ok)

        # Idempotent if already json_string
        as_str_again = convert_arguments_format(as_str, mode="json_string")
        self.assertEqual(
            json.loads(as_str_again["messages"][4]["tool_calls"][0]["function"]["arguments"]),
            decoded,
        )

        # Convert back to dict
        back_to_dict = convert_arguments_format(as_str, mode="dict")
        self.assertIsInstance(back_to_dict["messages"][4]["tool_calls"][0]["function"]["arguments"], dict)
        self.assertIsInstance(
            back_to_dict["messages"][4]["tool_calls"][0]["function"]["arguments"]["operations_json"],
            str,
        )
        self.assertEqual(back_to_dict, orig_snapshot)
        self.assertTrue(validate_record(back_to_dict).ok)

    def test_action_plan_and_wrapped_and_invalid_mode(self) -> None:
        plan = _make_action_plan_record(priority="low")
        wrapped = {"synthetic_id": "S1", "record": plan}
        converted = convert_arguments_format(wrapped, mode="json_string")
        args_str = converted["record"]["messages"][2]["tool_calls"][0]["function"]["arguments"]
        self.assertIsInstance(args_str, str)
        self.assertIsInstance(json.loads(args_str)["tasksJSON"], str)

        with self.assertRaises(ValueError):
            convert_arguments_format(plan, mode="xml")

        bad_str_args = copy.deepcopy(plan)
        bad_str_args["messages"][2]["tool_calls"][0]["function"]["arguments"] = "[1]"
        with self.assertRaises(ValueError):
            convert_arguments_format(bad_str_args, mode="json_string")
        with self.assertRaises(ValueError):
            convert_arguments_format(bad_str_args, mode="dict")

        bad_type_args = copy.deepcopy(plan)
        bad_type_args["messages"][2]["tool_calls"][0]["function"]["arguments"] = 123
        with self.assertRaises(ValueError):
            convert_arguments_format(bad_type_args, mode="json_string")
        with self.assertRaises(ValueError):
            convert_arguments_format(bad_type_args, mode="dict")


class TestValidateJsonlFile(unittest.TestCase):
    def test_validate_jsonl_file_clean_and_errors(self) -> None:
        r1 = _make_clean_record(user_text="Task alpha for morning.")
        r2 = _make_clean_record(user_text="Task beta for afternoon.")
        with tempfile.TemporaryDirectory() as tmpdir:
            clean_path = Path(tmpdir) / "clean.jsonl"
            clean_path.write_text(
                json.dumps(r1) + "\n" + json.dumps(r2) + "\n",
                encoding="utf-8",
            )
            summary = validate_jsonl_file(clean_path)
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["total_rows"], 2)
            self.assertEqual(summary["valid_rows"], 2)
            self.assertEqual(summary["invalid_rows"], 0)

            # Against dedupe index containing r1
            idx = DedupeIndex()
            idx.add_record(r1, source="train:0")
            dup_summary = validate_jsonl_file(clean_path, dedupe_index=idx)
            self.assertFalse(dup_summary["ok"])
            self.assertEqual(dup_summary["duplicate_rows"], 1)

            # File with BOM and invalid JSON line and non-dict JSON line
            bad_path = Path(tmpdir) / "bad.jsonl"
            bad_path.write_bytes(b"\xef\xbb\xbf{not json}\n[1, 2, 3]\n\n")
            bad_summary = validate_jsonl_file(bad_path)
            self.assertFalse(bad_summary["ok"])
            self.assertGreater(len(bad_summary["file_errors"]), 0)
            self.assertEqual(bad_summary["invalid_rows"], 2)

            # CRLF, NUL, U+FFFD, missing trailing newline warning, intra-file duplicate
            crlf_path = Path(tmpdir) / "crlf.jsonl"
            crlf_path.write_bytes((json.dumps(r1) + "\r\n" + json.dumps(r1)).encode("utf-8"))
            crlf_summary = validate_jsonl_file(crlf_path)
            self.assertFalse(crlf_summary["ok"])
            self.assertEqual(crlf_summary["duplicate_rows"], 1)
            self.assertTrue(any("CRLF" in e for e in crlf_summary["file_errors"]))
            self.assertTrue(any("trailing newline" in w for w in crlf_summary["warnings"]))

            nul_path = Path(tmpdir) / "nul.jsonl"
            nul_path.write_text(json.dumps(r1) + "\x00\n\ufffd\n", encoding="utf-8")
            nul_summary = validate_jsonl_file(nul_path)
            self.assertFalse(nul_summary["ok"])
            self.assertTrue(any("NUL" in e for e in nul_summary["file_errors"]))
            self.assertTrue(any("U+FFFD" in e for e in nul_summary["file_errors"]))

            # Invalid UTF-8 bytes
            bad_utf8 = Path(tmpdir) / "bad_utf8.jsonl"
            bad_utf8.write_bytes(b"\xff\xfe\n")
            self.assertFalse(validate_jsonl_file(bad_utf8)["ok"])

            # Empty file
            empty_path = Path(tmpdir) / "empty.jsonl"
            empty_path.write_text("", encoding="utf-8")
            empty_summary = validate_jsonl_file(empty_path)
            self.assertTrue(empty_summary["ok"])
            self.assertEqual(empty_summary["total_rows"], 0)

            # Unescaped U+2028 inside JSON string must stay a single JSONL line
            u2028_rec = _make_clean_record(user_text="Line one\u2028line two")
            u2028_path = Path(tmpdir) / "u2028.jsonl"
            u2028_path.write_text(
                json.dumps(u2028_rec, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            u2028_summary = validate_jsonl_file(u2028_path)
            self.assertTrue(u2028_summary["ok"], u2028_summary)
            self.assertEqual(u2028_summary["total_rows"], 1)


if __name__ == "__main__":
    unittest.main()
