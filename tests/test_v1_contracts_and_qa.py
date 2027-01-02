"""Comprehensive TDD tests for Livii v1 contracts, strict QA gate, and release gate.

Covers:
  - scripts/contracts_v1.py
  - scripts/qa_gate_v1.py
  - scripts/verify_v1_release_gate.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import contracts_v1  # noqa: E402
import qa_gate_v1  # noqa: E402
import verify_v1_release_gate as release_gate_v1  # noqa: E402


class _DummyEncoding:
    def __init__(self, n: int) -> None:
        self.ids = list(range(n))


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> _DummyEncoding:
        return _DummyEncoding(len(text.split()))


MINIMAL_QWEN_TEMPLATE = """{%- set ns = namespace(last_query_index=0) -%}
{%- for message in messages -%}
{%- if message.role == 'system' -%}<|im_start|>system
{{ message.content }}<|im_end|>
{%- elif message.role == 'user' -%}<|im_start|>user
{{ message.content }}<|im_end|>
{%- elif message.role == 'assistant' -%}
{%- if loop.index0 > ns.last_query_index %}
<|im_start|>assistant
<think>

</think>

{{ message.content or '' }}
{%- else -%}
<|im_start|>assistant
{{ message.content or '' }}
{%- endif -%}
{%- if message.tool_calls -%}
{%- for tc in message.tool_calls -%}
<tool_call><function={{ tc.function.name }}>{% for k, v in tc.function.arguments|items %}<parameter={{ k }}>{{ v }}</parameter>{% endfor %}</function></tool_call>
{%- endfor -%}
{%- endif -%}<|im_end|>
{%- elif message.role == 'tool' -%}<|im_start|>user
<tool_response>{{ message.content }}</tool_response><|im_end|>
{%- endif -%}
{%- endfor -%}"""


def _tc(cid: str, name: str, args: dict | str) -> dict:
    return {
        "role": "assistant",
        "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": args}}],
    }


def _tr(cid: str, name: str, payload: dict) -> dict:
    return {
        "role": "tool",
        "tool_call_id": cid,
        "name": name,
        "content": json.dumps(payload, ensure_ascii=False),
    }


def _sys_prompt(persona: str = "companion", lang: str = "English") -> str:
    return contracts_v1.build_v1_system_prompt(
        persona,
        lang,
        "CURRENT TIME: Tuesday, March 10, 2026 at 9:00 AM (America/Mexico_City)",
    )


def _make_staged_record(
    user_text: str,
    *,
    split: str = "train",
    language: str = "en-US",
    persona: str = "companion",
    assistant_reply: str = "All set, I checked your tasks and scheduled that.",
    extra_messages: list[dict] | None = None,
) -> dict:
    msgs = [
        {"role": "system", "content": _sys_prompt(persona, "Spanish" if language == "es-MX" else "English")},
        {"role": "user", "content": user_text},
    ]
    if extra_messages is not None:
        msgs.extend(extra_messages)
    else:
        msgs.append({"role": "assistant", "content": assistant_reply})
    return {
        "target_split": split,
        "language": language,
        "record": {
            "tools": contracts_v1.TOOL_SPECS_V1,
            "messages": msgs,
        },
    }


def _make_export_row(
    user_text: str,
    *,
    assistant_reply: str = "Listo, revisé tus tareas de hoy.",
    empty_tasks: bool = False,
) -> dict:
    tasks = [] if empty_tasks else [
        {
            "ref": "T1",
            "title": "Standup",
            "durationMinutes": 20,
            "sectionRaw": "morning",
            "isCompleted": False,
        }
    ]
    return {
        "tools": contracts_v1.TOOL_SPECS_V1,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": _sys_prompt("companion", "Spanish")},
            {"role": "user", "content": user_text},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "list_today_tasks",
                            "arguments": json.dumps({"startISO": "2026-03-10T00:00:00-06:00"}),
                        },
                    }
                ],
            },
            _tr(
                "call_1",
                "list_today_tasks",
                {
                    "date": "2026-03-10",
                    "currentTimeISO": "2026-03-10T09:00:00-06:00",
                    "taskCount": len(tasks),
                    "tasks": tasks,
                },
            ),
            {"role": "assistant", "content": assistant_reply},
        ],
    }


class TestContractsV1(unittest.TestCase):
    def test_canonical_read_order_and_ranks(self) -> None:
        self.assertEqual(
            contracts_v1.CANONICAL_READ_ORDER,
            ("get_workspace_snapshot", "list_today_tasks", "list_calendar_events", "get_weather"),
        )
        self.assertEqual(
            contracts_v1.CANONICAL_READ_RANK,
            {
                "get_workspace_snapshot": 0,
                "list_today_tasks": 1,
                "list_calendar_events": 2,
                "get_weather": 3,
            },
        )

    def test_all_nine_orbitoa_tools_and_ops_exported(self) -> None:
        names = [spec["function"]["name"] for spec in contracts_v1.TOOL_SPECS_V1]
        self.assertEqual(len(names), 9)
        self.assertEqual(
            set(names),
            {
                "get_workspace_snapshot",
                "propose_workspace_changes",
                "create_task",
                "add_subtasks_to_task",
                "list_today_tasks",
                "create_action_plan",
                "list_calendar_events",
                "propose_calendar_changes",
                "get_weather",
            },
        )
        self.assertEqual(len(contracts_v1.ALLOWED_WS_OPS), 13)
        self.assertEqual(len(contracts_v1.ALLOWED_CAL_OPS), 4)
        self.assertEqual(
            set(contracts_v1.ALLOWED_CAL_OPS),
            {"create_event", "update_event", "delete_event", "link_task"},
        )
        self.assertIn("#E8E2FF", contracts_v1.ALLOWED_HEXES)
        self.assertIn("#C7E2F0", contracts_v1.ALLOWED_HEXES)
        self.assertIn("livii", contracts_v1.TOOL_ERROR_MESSAGES)

    def test_v1_system_prompts_have_read_order_and_livii_branding(self) -> None:
        for persona in ("companion", "strategist", "warm"):
            prompt = contracts_v1.build_v1_system_prompt(
                persona, "English", "CURRENT TIME: Tuesday, March 10, 2026 at 9:00 AM (UTC)"
            )
            self.assertIn("Livii", prompt)
            self.assertNotIn("Neblii", prompt)
            self.assertIn("READ ORDER:", prompt)
            self.assertIn("get_workspace_snapshot", prompt)
            self.assertIn("list_today_tasks", prompt)
            self.assertIn("list_calendar_events", prompt)
            self.assertIn("get_weather", prompt)
            self.assertIn("CURRENT TIME:", prompt)

        vb = contracts_v1.build_v1_system_prompt("vision_batch", "English")
        self.assertIn("visual observations", vb.lower())

    def test_canonical_schemas_and_swift_parity_notes(self) -> None:
        self.assertEqual(
            set(contracts_v1.CANONICAL_TOOL_RESPONSES.keys()),
            {spec["function"]["name"] for spec in contracts_v1.TOOL_SPECS_V1},
        )
        self.assertEqual(
            set(contracts_v1.CANONICAL_TASK_ITEM_SCHEMAS.keys()),
            {"list_today_tasks", "get_workspace_snapshot"},
        )
        notes_blob = json.dumps(contracts_v1.SWIFT_PARITY_NOTES, ensure_ascii=False).lower()
        for expected_fragment in (
            "4",
            "9",
            "count",
            "taskcount",
            "taskid",
            "maintaskcount",
            "neblii",
            "livii",
            "decoder",
            "e8e2ff",
        ):
            self.assertIn(expected_fragment, notes_blob)


class TestQaGateV1NestedAndFuzz(unittest.TestCase):
    def test_calendar_ops_strict_validation(self) -> None:
        # Valid create_event, update_event, delete_event, link_task
        valid_ops = [
            {
                "op": "create_event",
                "title": "Dentist",
                "startISO": "2026-03-10T10:00:00-06:00",
                "endISO": "2026-03-10T11:00:00-06:00",
            },
            {
                "op": "update_event",
                "ref": "EV1",
                "startISO": "2026-03-10T12:00:00-06:00",
                "endISO": "2026-03-10T13:00:00-06:00",
            },
            {"op": "delete_event", "ref": "EV2"},
            {"op": "link_task", "taskRef": "T1", "eventRef": "EV1"},
        ]
        parsed, errs = qa_gate_v1.validate_calendar_operations_json(json.dumps(valid_ops))
        self.assertEqual(errs, [])
        self.assertEqual(len(parsed), 4)

        # Reject naive timestamp and inverted range
        bad_cases = [
            [{"op": "create_event", "title": "Dentist", "startISO": "2026-03-10T10:00:00", "endISO": "2026-03-10T11:00:00-06:00"}],
            [{"op": "create_event", "title": "Dentist", "startISO": "2026-03-10T11:00:00-06:00", "endISO": "2026-03-10T10:00:00-06:00"}],
            [{"op": "create_event", "title": "Dentist", "startISO": "2026-03-10T10:00:00-06:00", "endISO": "2026-03-10T10:00:00-06:00"}],
            [{"op": "update_event", "startISO": "2026-03-10T10:00:00-06:00"}],
            [{"op": "update_event", "ref": "EV1", "startISO": "2026-03-10T14:00:00-06:00", "endISO": "2026-03-10T13:00:00-06:00"}],
            [{"op": "delete_event"}],
            [{"op": "link_task", "taskRef": "T1"}],
        ]
        for case in bad_cases:
            _, c_errs = qa_gate_v1.validate_calendar_operations_json(json.dumps(case))
            self.assertTrue(c_errs, f"Expected errors for {case}")

    def test_all_13_workspace_ops_and_grounding(self) -> None:
        ws_refs = {"L1", "L2", "T1", "T2", "T3"}
        valid_ops = [
            {"op": "create_list", "tempId": "NEW_L1", "name": "Errands"},
            {"op": "update_list", "ref": "L1", "isPinned": True},
            {"op": "delete_list", "ref": "L2", "targetListRef": "NEW_L1"},
            {"op": "create_task", "title": "Buy milk", "targetListRef": "NEW_L1", "priority": "low", "durationMinutes": 15},
            {"op": "update_task", "ref": "T1", "priority": "high", "durationMinutes": 30},
            {"op": "move_task", "ref": "T1", "targetListRef": "NEW_L1"},
            {"op": "add_subtasks", "ref": "T2", "steps": ["Step A", "Step B"]},
            {"op": "complete_task", "ref": "T3"},
            {"op": "reopen_task", "ref": "T2"},
            {"op": "merge_tasks", "ref": "T1", "secondaryRefs": ["T2"], "title": "Combined"},
            {"op": "delete_task", "ref": "T3"},
            {"op": "reorder_tasks", "secondaryRefs": ["T2", "T1"]},
            {"op": "convert_to_routine", "ref": "T1", "steps": ["Warmup"]},
        ]
        parsed, errs = qa_gate_v1.validate_workspace_operations_json(json.dumps(valid_ops), ws_refs=ws_refs)
        self.assertEqual(errs, [])
        self.assertEqual({o["op"] for o in parsed}, set(contracts_v1.ALLOWED_WS_OPS))

        # Ungrounded secondaryRefs and missing required keys must fail
        _, bad_ref_errs = qa_gate_v1.validate_workspace_operations_json(
            json.dumps([{"op": "merge_tasks", "ref": "T1", "secondaryRefs": ["T999"]}]),
            ws_refs=ws_refs,
        )
        self.assertTrue(bad_ref_errs)

        _, missing_steps_errs = qa_gate_v1.validate_workspace_operations_json(
            json.dumps([{"op": "add_subtasks", "ref": "T1", "steps": []}]),
            ws_refs=ws_refs,
        )
        self.assertTrue(missing_steps_errs)

    def test_create_action_plan_strict_validation(self) -> None:
        valid_tasks = [
            {
                "title": "Draft proposal",
                "emoji": "📝",
                "priority": "high",
                "durationMinutes": 45,
                "subtasks": ["Outline scope", "Write summary"],
            },
            {
                "title": "Archive notes",
                "emoji": "🗂️",
                "priority": "low",
                "durationMinutes": 15,
                "subtasks": ["Tag files", "Move folder"],
            },
        ]
        _, errs = qa_gate_v1.validate_action_plan_tasks_json(json.dumps(valid_tasks))
        self.assertEqual(errs, [])

        # Out-of-bounds tasks count, priority, durationMinutes, subtasks count
        bad_plans = [
            [valid_tasks[0]],  # 1 task < 2
            valid_tasks * 4,   # 8 tasks > 6
            [{**valid_tasks[0], "priority": "urgent"}, valid_tasks[1]],
            [{**valid_tasks[0], "durationMinutes": 4}, valid_tasks[1]],
            [{**valid_tasks[0], "durationMinutes": 481}, valid_tasks[1]],
            [{**valid_tasks[0], "durationMinutes": True}, valid_tasks[1]],
            [{**valid_tasks[0], "subtasks": ["Only one"]}, valid_tasks[1]],
            [{**valid_tasks[0], "subtasks": ["a", "b", "c", "d", "e", "f"]}, valid_tasks[1]],
        ]
        for plan in bad_plans:
            _, p_errs = qa_gate_v1.validate_action_plan_tasks_json(json.dumps(plan))
            self.assertTrue(p_errs, f"Expected errors for plan: {plan}")

    def test_nested_json_fuzz_suite_passes(self) -> None:
        fuzz_failures = qa_gate_v1.run_nested_json_fuzz_checks(seed=42)
        self.assertEqual(fuzz_failures, [])

    def test_canonical_read_order_enforced(self) -> None:
        bad_rec = _make_staged_record(
            "Check weather and my tasks at 5 PM",
            extra_messages=[
                _tc("c1", "get_weather", {"location": "Austin"}),
                _tr("c1", "get_weather", {"location": "Austin", "alerts": [], "daily": []}),
                _tc("c2", "list_today_tasks", {}),
                _tr("c2", "list_today_tasks", {"date": "2026-03-10", "currentTimeISO": "2026-03-10T09:00:00-06:00", "taskCount": 0, "tasks": []}),
                {"role": "assistant", "content": "Checked both."},
            ],
        )
        errs = qa_gate_v1.check_v1_record(bad_rec, check_read_order=True)
        self.assertTrue(any(e.startswith("non_canonical_read_order:") for e in errs), errs)


class TestQaGateV1DiversityLeakageDpoAndExports(unittest.TestCase):
    def test_diversity_opener_cap_distinct_and_cluster_concentration(self) -> None:
        # 120 rows sharing the same user & assistant 4-word opener -> exceeds 1.0% cap
        rows = [
            _make_staged_record(
                f"Please help me organize item {i} for Friday",
                assistant_reply=f"Here is your organized plan for item {i}.",
            )
            for i in range(120)
        ]
        div = qa_gate_v1.compute_lexical_diversity(rows)
        self.assertGreater(div["user_opener_max_share"], 0.01)
        self.assertGreater(div["assistant_opener_max_share"], 0.01)
        self.assertGreater(div["max_template_cluster_share"], 0.05)
        self.assertTrue(any("user_opener_cap_exceeded" in e for e in div["errors"]))
        self.assertTrue(any("assistant_opener_cap_exceeded" in e for e in div["errors"]))
        self.assertTrue(any("template_cluster_concentration_exceeded" in e for e in div["errors"]))

        # Low distinct-1 / distinct-2 detection on repetitive corpus
        low_div_rows = [
            _make_staged_record(
                "Plan my morning routine today please",
                assistant_reply="Morning routine planned for today.",
            )
            for _ in range(15)
        ]
        low_div = qa_gate_v1.compute_lexical_diversity(
            low_div_rows, min_distinct_1=0.25, min_distinct_2=0.40
        )
        self.assertTrue(any("low_user_distinct_1" in e for e in low_div["errors"]))
        self.assertTrue(any("low_assistant_distinct_1" in e for e in low_div["errors"]))

    def test_qa_gate_cli_fuzz_and_record_policy_violations(self) -> None:
        self.assertEqual(qa_gate_v1.main(["--fuzz"]), 0)

        # Scheduling fixed time without list_calendar_events, omitted calendarRef missing name,
        # > 3 sentences, and tools entry with unexpected 'returns' key
        bad_rec = _make_staged_record(
            "Schedule yoga at 5 PM",
            extra_messages=[
                _tc("c1", "list_today_tasks", {}),
                _tr("c1", "list_today_tasks", {"date": "2026-03-10", "currentTimeISO": "2026-03-10T09:00:00-06:00", "taskCount": 0, "tasks": []}),
                _tc("c2", "create_task", {"title": "Yoga", "scheduledStartISO": "2026-03-10T17:00:00-06:00", "colorHex": "#FFFFFF"}),
                _tr("c2", "create_task", {"status": "created", "taskId": "id-1", "title": "Yoga", "scheduledStartISO": "2026-03-10T17:00:00-06:00", "durationMinutes": 30, "sectionRaw": "evening"}),
                {"role": "assistant", "content": "One. Two. Three. Four."},
            ],
        )
        bad_rec["record"]["tools"] = [{**contracts_v1.TOOL_SPECS_V1[0], "returns": {"type": "object"}}]
        errs = qa_gate_v1.check_v1_record(bad_rec)
        self.assertIn("tool_entry_has_returns:0", errs)
        self.assertIn("invalid_colorHex:#FFFFFF", errs)
        self.assertIn("policy_violation:create_task_fixed_time_without_checks", errs)
        self.assertIn("policy_violation:reply_gt_3_sentences", errs)

    def test_cross_split_leakage_catches_jaccard_tfidf_and_hybrid_proxy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            train_p = root / "train.jsonl"
            valid_p = root / "valid.jsonl"

            train_rows = [
                _make_staged_record(
                    "Schedule my dentist appointment tomorrow morning around 10 AM in downtown Austin",
                    split="train",
                    assistant_reply="I scheduled your dentist appointment for tomorrow morning.",
                ),
            ]
            # Slight paraphrase: hits hybrid char 4-gram / word proxy (>= 0.45) or TF-IDF (>= 0.40) or 3-gram Jaccard (>= 0.35)
            valid_rows = [
                _make_staged_record(
                    "Schedule my dentist appointment tomorrow morning around 11 AM in downtown Austin",
                    split="valid",
                    assistant_reply="Done, your dentist visit is on the calendar.",
                ),
            ]
            train_p.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
            valid_p.write_text("\n".join(json.dumps(r) for r in valid_rows) + "\n", encoding="utf-8")

            rc = qa_gate_v1.main([str(train_p), str(valid_p), "--check-leakage", "--check-read-order"])
            self.assertEqual(rc, 1)

    def test_hybrid_similarity_proxy_separates_unrelated_vs_paraphrase(self) -> None:
        sim_same = qa_gate_v1.hybrid_similarity_proxy(
            "Agenda mi cita de fisioterapia el martes por la mañana",
            "Programa mi sesión de fisioterapia el martes en la mañana",
        )
        sim_diff = qa_gate_v1.hybrid_similarity_proxy(
            "Agenda mi cita de fisioterapia el martes por la mañana",
            "Build a grocery checklist for weekend brunch with friends",
        )
        self.assertGreaterEqual(sim_same, 0.45)
        self.assertLess(sim_diff, 0.45)

    def test_dpo_pairs_validation_and_pyarrow_exports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dpo_p = root / "dpo_pairs.jsonl"
            export_p = root / "stage1_text_train_mlx.jsonl"

            good_dpo = {
                "prompt": [
                    {"role": "system", "content": _sys_prompt("companion", "English")},
                    {"role": "user", "content": "Check my weather and today's tasks before scheduling a run at 5 PM."},
                ],
                "chosen": [
                    _tc("c1", "list_today_tasks", json.dumps({})),
                    _tr("c1", "list_today_tasks", {"date": "2026-03-10", "currentTimeISO": "2026-03-10T09:00:00-06:00", "taskCount": 0, "tasks": []}),
                    _tc("c2", "list_calendar_events", json.dumps({"provider": "all"})),
                    _tr("c2", "list_calendar_events", {"calendars": [], "eventCount": 0, "events": []}),
                    _tc("c3", "get_weather", json.dumps({"location": "Austin"})),
                    _tr("c3", "get_weather", {"location": "Austin", "alerts": [], "daily": []}),
                    {"role": "assistant", "content": "Your 5 PM slot is clear and weather looks great."},
                ],
                "rejected": [
                    _tc("r1", "get_weather", json.dumps({"location": "Austin"})),
                    _tr("r1", "get_weather", {"location": "Austin", "alerts": [], "daily": []}),
                    _tc("r2", "list_today_tasks", json.dumps({})),
                    _tr("r2", "list_today_tasks", {"date": "2026-03-10", "currentTimeISO": "2026-03-10T09:00:00-06:00", "taskCount": 0, "tasks": []}),
                    {"role": "assistant", "content": "Sure, I checked the weather first."},
                ],
            }
            dpo_p.write_text(json.dumps(good_dpo) + "\n", encoding="utf-8")
            self.assertEqual(qa_gate_v1.check_dpo_pair_record(good_dpo, is_export=True, check_read_order=True), [])

            bad_dpo = {**good_dpo, "rejected": good_dpo["chosen"]}
            self.assertIn("dpo_chosen_equals_rejected", qa_gate_v1.check_dpo_pair_record(bad_dpo, is_export=True))

            export_row = _make_export_row("Organiza mis pendientes de diseño para mañana")
            export_p.write_text(json.dumps(export_row) + "\n", encoding="utf-8")

            rc_ok = qa_gate_v1.main([str(export_p), "--exports", "--dpo-pairs", str(dpo_p), "--check-read-order"])
            self.assertEqual(rc_ok, 0)


class TestVerifyV1ReleaseGate(unittest.TestCase):
    def test_release_gate_passes_and_reports_p50_p95_p99_max_and_dpo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tpl_p = root / "chat_template.jinja"
            tpl_p.write_text(MINIMAL_QWEN_TEMPLATE, encoding="utf-8")
            tok_p = root / "tokenizer.json"
            tok_p.write_text("{}", encoding="utf-8")

            train_p = root / "stage1_text_train_mlx.jsonl"
            test_p = root / "stage1_text_test_ood_mlx.jsonl"
            dpo_p = root / "dpo_pairs_mlx.jsonl"

            train_rows = [
                _make_export_row("Agenda mi cita de fisioterapia el martes por la mañana", empty_tasks=False),
                _make_export_row("Organiza mis pendientes de diseño de interfaz", empty_tasks=False),
                _make_export_row("Revisa qué tengo programado antes del mediodía", empty_tasks=True),
            ]
            test_rows = [
                _make_export_row("Need a quick grocery checklist for Sunday dinner", empty_tasks=False),
            ]
            dpo_rows = [
                {
                    "prompt": [
                        {"role": "system", "content": _sys_prompt("companion", "English")},
                        {"role": "user", "content": "Add a task to buy coffee beans tomorrow morning."},
                    ],
                    "chosen": [
                        _tc("c1", "create_task", json.dumps({"title": "Buy coffee beans"})),
                        _tr("c1", "create_task", {"status": "created", "taskId": "11111111-1111-4111-8111-111111111111", "title": "Buy coffee beans", "durationMinutes": 15, "sectionRaw": "morning"}),
                        {"role": "assistant", "content": "Added Buy coffee beans for tomorrow morning."},
                    ],
                    "rejected": [
                        {"role": "assistant", "content": "Okay, I added it without calling the tool."},
                    ],
                }
            ]
            train_p.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
            test_p.write_text("\n".join(json.dumps(r) for r in test_rows) + "\n", encoding="utf-8")
            dpo_p.write_text("\n".join(json.dumps(r) for r in dpo_rows) + "\n", encoding="utf-8")

            with mock.patch.object(release_gate_v1, "load_tokenizer_encoder", return_value=_DummyTokenizer()):
                report = release_gate_v1.run_release_gate(
                    [train_p, test_p],
                    dpo_pairs=[dpo_p],
                    tokenizer_json=tok_p,
                    chat_template=tpl_p,
                )

            self.assertTrue(report.passed, report.errors)
            self.assertEqual(report.jinja_crashes, 0)
            self.assertEqual(report.think_leaks, 0)
            self.assertEqual(report.truncations, 0)
            self.assertGreater(report.p50_tokens, 0)
            self.assertGreaterEqual(report.p95_tokens, report.p50_tokens)
            self.assertGreaterEqual(report.p99_tokens, report.p95_tokens)
            self.assertGreaterEqual(report.max_tokens_observed, report.p99_tokens)
            self.assertLess(report.max_tokens_observed, 4096)
            self.assertEqual(report.pyarrow_failures, 0)
            self.assertEqual(report.canonical_tool_def_violations, 0)
            self.assertEqual(report.canonical_tool_resp_violations, 0)
            self.assertLess(report.max_cross_split_cosine, 0.40)
            self.assertLessEqual(report.p_empty_given_list_today_tasks, 0.35)
            self.assertEqual(report.dpo_rows_checked, 1)
            self.assertEqual(report.dpo_failures, 0)
            summary = release_gate_v1.format_report_summary(report)
            self.assertIn("p50=", summary)
            self.assertIn("p95=", summary)
            self.assertIn("p99=", summary)
            self.assertIn("trunc=0", summary)

            with mock.patch.object(release_gate_v1, "load_tokenizer_encoder", return_value=_DummyTokenizer()):
                json_out = root / "gate_report.json"
                rc = release_gate_v1.main(
                    [
                        str(train_p),
                        str(test_p),
                        "--dpo-pairs",
                        str(dpo_p),
                        "--tokenizer-json",
                        str(tok_p),
                        "--chat-template",
                        str(tpl_p),
                        "--json-out",
                        str(json_out),
                    ]
                )
            self.assertEqual(rc, 0)
            written = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertTrue(written["passed"])
            self.assertIn("p50_tokens", written)
            self.assertEqual(written["dpo_rows_checked"], 1)

    def test_release_gate_catches_think_leak_truncation_and_bad_dpo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tpl_p = root / "chat_template.jinja"
            tpl_p.write_text(MINIMAL_QWEN_TEMPLATE, encoding="utf-8")
            tok_p = root / "tokenizer.json"
            tok_p.write_text("{}", encoding="utf-8")

            train_p = root / "stage1_text_train_mlx.jsonl"
            test_p = root / "stage1_text_test_ood_mlx.jsonl"
            dpo_p = root / "dpo_pairs_mlx.jsonl"

            train_rows = [
                _make_export_row("Queremos hacer un picnic familiar de dos horas en Chapultepec el 14 de marzo", empty_tasks=True),
            ]
            test_rows = [
                _make_export_row("Queremos hacer un picnic familiar de dos horas en el Retiro el 14 de marzo", empty_tasks=True),
            ]
            bad_dpo = {
                "prompt": [{"role": "user", "content": "Help me plan"}],
                "chosen": [{"role": "assistant", "content": "Same text."}],
                "rejected": [{"role": "assistant", "content": "Same text."}],
            }
            train_p.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
            test_p.write_text("\n".join(json.dumps(r) for r in test_rows) + "\n", encoding="utf-8")
            dpo_p.write_text(json.dumps(bad_dpo) + "\n", encoding="utf-8")

            with mock.patch.object(release_gate_v1, "load_tokenizer_encoder", return_value=_DummyTokenizer()):
                report = release_gate_v1.run_release_gate(
                    [train_p, test_p],
                    dpo_pairs=[dpo_p],
                    tokenizer_json=tok_p,
                    chat_template=tpl_p,
                    patch_no_think=False,
                    max_tokens=100,
                )

            self.assertFalse(report.passed)
            self.assertFalse(report.checks["think_leaks_zero"])
            self.assertFalse(report.checks["truncations_zero"])
            self.assertFalse(report.checks["cosine_leakage_below_threshold"])
            self.assertFalse(report.checks["p_empty_list_today_tasks_ok"])
            self.assertFalse(report.checks["dpo_pairs_ok"])

    def test_collect_jsonl_files_excludes_dpo_when_scanning_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            train_p = root / "stage1_text_train_mlx.jsonl"
            valid_p = root / "stage1_text_valid_mlx.jsonl"
            dpo_p = root / "stage1_text_dpo_pairs.jsonl"
            sub_dpo_p = root / "nested" / "custom_dpo_eval.jsonl"
            sub_dpo_p.parent.mkdir(parents=True, exist_ok=True)
            for p in (train_p, valid_p, dpo_p, sub_dpo_p):
                p.write_text("{}\n", encoding="utf-8")

            scanned = release_gate_v1.collect_jsonl_files([root])
            self.assertEqual(scanned, [train_p, valid_p])

            # Explicit DPO file path or exclude_dpo=False includes DPO files
            explicit = release_gate_v1.collect_jsonl_files([dpo_p])
            self.assertEqual(explicit, [dpo_p])
            all_files = release_gate_v1.collect_jsonl_files([root], exclude_dpo=False)
            self.assertEqual(all_files, [sub_dpo_p, dpo_p, train_p, valid_p])

    def test_release_gate_rejects_dpo_with_equal_first_assistant_turn(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tpl_p = root / "chat_template.jinja"
            tpl_p.write_text(MINIMAL_QWEN_TEMPLATE, encoding="utf-8")
            tok_p = root / "tokenizer.json"
            tok_p.write_text("{}", encoding="utf-8")

            train_p = root / "stage1_text_train_mlx.jsonl"
            dpo_p = root / "stage1_text_dpo_pairs.jsonl"
            train_p.write_text(
                json.dumps(_make_export_row("Organiza mis pendientes de hoy")) + "\n",
                encoding="utf-8",
            )

            # chosen != rejected overall, but chosen[0] == rejected[0] (both assistant turns)
            shared_first_tc = _tc("c1", "list_today_tasks", json.dumps({}))
            shared_first_tr = _tr(
                "c1",
                "list_today_tasks",
                {"date": "2026-03-10", "currentTimeISO": "2026-03-10T09:00:00-06:00", "taskCount": 0, "tasks": []},
            )
            bad_dpo_same_first = {
                "prompt": [
                    {"role": "system", "content": _sys_prompt("companion", "English")},
                    {"role": "user", "content": "Check my tasks today."},
                ],
                "chosen": [
                    shared_first_tc,
                    shared_first_tr,
                    {"role": "assistant", "content": "You have no tasks today."},
                ],
                "rejected": [
                    shared_first_tc,
                    shared_first_tr,
                    {"role": "assistant", "content": "You have five tasks today."},
                ],
            }
            dpo_p.write_text(json.dumps(bad_dpo_same_first) + "\n", encoding="utf-8")

            with mock.patch.object(release_gate_v1, "load_tokenizer_encoder", return_value=_DummyTokenizer()):
                # Default directory scan must NOT ingest stage1_text_dpo_pairs.jsonl as SFT
                scanned_sft = release_gate_v1.collect_jsonl_files([root])
                self.assertEqual(scanned_sft, [train_p])

                report = release_gate_v1.run_release_gate(
                    scanned_sft,
                    dpo_pairs=[dpo_p],
                    tokenizer_json=tok_p,
                    chat_template=tpl_p,
                )

            self.assertFalse(report.passed)
            self.assertFalse(report.checks["dpo_pairs_ok"])
            self.assertEqual(report.dpo_failures, 1)
            self.assertTrue(
                any("dpo_chosen_first_turn_equals_rejected" in e for e in report.errors),
                report.errors,
            )

            # Full-conversation sides starting with shared system turn must NOT trigger first-turn rejection
            self.assertFalse(
                release_gate_v1._has_equal_first_assistant_turn(
                    [{"role": "system", "content": "S"}, {"role": "assistant", "content": "A"}],
                    [{"role": "system", "content": "S"}, {"role": "assistant", "content": "B"}],
                )
            )


if __name__ == "__main__":
    unittest.main()
