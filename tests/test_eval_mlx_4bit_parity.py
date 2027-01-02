"""Unit tests for Livii v1 upgrades in scripts/eval_mlx_4bit_parity.py."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_mlx_4bit_parity as mlx_parity  # noqa: E402


class _FakeTokenizer:
    chat_template = "{%- if loop.index0 > ns.last_query_index %}..."

    def apply_chat_template(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        return json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False)


class _FakeProcessor:
    def __init__(self) -> None:
        self.tokenizer = _FakeTokenizer()


def _tc_msg(cid: str, name: str, args: dict) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            }
        ],
    }


def _tr_msg(cid: str, name: str, payload: dict) -> dict:
    return {
        "role": "tool",
        "tool_call_id": cid,
        "name": name,
        "content": json.dumps(payload, ensure_ascii=False),
    }


def _multiturn_calendar_row() -> dict:
    return {
        "tools": [],
        "messages": [
            {"role": "system", "content": "You are Livii."},
            {"role": "user", "content": "Schedule team sync tomorrow at 3 PM if free."},
            _tc_msg("c1", "list_today_tasks", {}),
            _tr_msg("c1", "list_today_tasks", {"date": "2026-03-10", "currentTimeISO": "2026-03-10T09:00:00-06:00", "taskCount": 0, "tasks": []}),
            _tc_msg("c2", "list_calendar_events", {"provider": "all"}),
            _tr_msg("c2", "list_calendar_events", {"calendars": [], "eventCount": 0, "events": []}),
            _tc_msg(
                "c3",
                "propose_calendar_changes",
                {
                    "planTitle": "Team sync",
                    "operations_json": json.dumps(
                        [
                            {
                                "op": "create_event",
                                "title": "Team sync",
                                "startISO": "2026-03-11T15:00:00-06:00",
                                "endISO": "2026-03-11T16:00:00-06:00",
                            }
                        ]
                    ),
                },
            ),
            _tr_msg(
                "c3",
                "propose_calendar_changes",
                {
                    "status": "changes_preview_ready",
                    "planTitle": "Team sync",
                    "operationCount": 1,
                    "summary": "Team sync",
                },
            ),
            {"role": "assistant", "content": "Ready to confirm Team sync tomorrow at 3 PM."},
        ],
    }


class TestDefaultsAndContractsFallback(unittest.TestCase):
    def test_default_eval_jsonl_is_livii_v1(self) -> None:
        parser = mlx_parity.build_arg_parser()
        args = parser.parse_args(["--mlx-model-path", "/tmp/fake-mlx"])
        self.assertEqual(
            args.eval_jsonl,
            Path("generated/v1/exports/stage1_text_test_ood_mlx.jsonl"),
        )

    def test_standalone_import_without_contracts_v1_and_with_contracts_v1(self) -> None:
        # Standalone import already succeeded in this environment without contracts_v1.
        self.assertIn("propose_calendar_changes", mlx_parity.ALLOWED_TOOLS)
        self.assertIn("high", mlx_parity.VALID_PRIORITIES)

        # Simulate contracts_v1 module presence via load_contracts_v1_or_fallback
        fake_mod = types.ModuleType("contracts_v1")
        fake_mod.VALID_PRIORITIES = ("high", "medium", "low")
        fake_mod.WORKSPACE_OPS = {
            "move_task": {"required": frozenset({"op", "ref", "targetListRef"})},
        }
        fake_mod.CALENDAR_OPS = {
            "create_event": {"required": frozenset({"op", "title", "startISO", "endISO"})},
        }
        loaded = mlx_parity.resolve_contracts(fake_mod)
        self.assertEqual(loaded["valid_priorities"], frozenset({"high", "medium", "low"}))
        self.assertIn("move_task", loaded["workspace_ops"])
        self.assertIn("create_event", loaded["calendar_ops"])

    def test_resolve_contracts_prefers_op_specs_over_legacy_ops_and_matches_contracts_v1(self) -> None:
        import contracts_v1  # type: ignore[import-not-found]

        loaded_real = mlx_parity.resolve_contracts(contracts_v1)
        self.assertEqual(loaded_real["workspace_ops"], contracts_v1.WORKSPACE_OP_SPECS)
        self.assertEqual(loaded_real["calendar_ops"], contracts_v1.CALENDAR_OP_SPECS)
        self.assertEqual(mlx_parity.WORKSPACE_OPS, contracts_v1.WORKSPACE_OP_SPECS)
        self.assertEqual(mlx_parity.CALENDAR_OPS, contracts_v1.CALENDAR_OP_SPECS)

        fake_both = types.ModuleType("contracts_v1")
        fake_both.WORKSPACE_OP_SPECS = {
            "custom_ws_op": {
                "required": frozenset({"op", "customKey"}),
                "allowed": frozenset({"op", "customKey"}),
            },
        }
        fake_both.WORKSPACE_OPS = {
            "legacy_ws_op": {"required": frozenset({"op", "ref"})},
        }
        fake_both.CALENDAR_OP_SPECS = {
            "custom_cal_op": {
                "required": frozenset({"op", "eventRef"}),
                "allowed": frozenset({"op", "eventRef"}),
            },
        }
        fake_both.CALENDAR_OPS = {
            "legacy_cal_op": {"required": frozenset({"op", "ref"})},
        }
        loaded_both = mlx_parity.resolve_contracts(fake_both)
        self.assertEqual(set(loaded_both["workspace_ops"].keys()), {"custom_ws_op"})
        self.assertEqual(set(loaded_both["calendar_ops"].keys()), {"custom_cal_op"})

        # Empty WORKSPACE_OP_SPECS (present, not absent) should fall back to standalone defaults, not WORKSPACE_OPS.
        fake_empty_specs = types.ModuleType("contracts_v1")
        fake_empty_specs.WORKSPACE_OP_SPECS = {}
        fake_empty_specs.WORKSPACE_OPS = {
            "legacy_only": {"required": frozenset({"op"})},
        }
        fake_empty_specs.CALENDAR_OP_SPECS = {}
        fake_empty_specs.CALENDAR_OPS = {
            "legacy_cal_only": {"required": frozenset({"op"})},
        }
        loaded_empty = mlx_parity.resolve_contracts(fake_empty_specs)
        self.assertEqual(loaded_empty["workspace_ops"], mlx_parity._DEFAULT_WORKSPACE_OPS)
        self.assertEqual(loaded_empty["calendar_ops"], mlx_parity._DEFAULT_CALENDAR_OPS)


class TestStrictNestedJsonValidation(unittest.TestCase):
    def test_calendar_iso_ordering_enforcement(self) -> None:
        # Valid: startISO < endISO
        ok_args = {
            "planTitle": "Sync",
            "operations_json": json.dumps(
                [
                    {
                        "op": "create_event",
                        "title": "Sync",
                        "startISO": "2026-03-11T15:00:00-06:00",
                        "endISO": "2026-03-11T16:00:00-06:00",
                    }
                ]
            ),
        }
        self.assertTrue(mlx_parity.validate_nested_json_payload("propose_calendar_changes", ok_args))

        # Invalid: startISO > endISO
        reversed_args = {
            "planTitle": "Sync",
            "operations_json": json.dumps(
                [
                    {
                        "op": "create_event",
                        "title": "Sync",
                        "startISO": "2026-03-11T17:00:00-06:00",
                        "endISO": "2026-03-11T16:00:00-06:00",
                    }
                ]
            ),
        }
        self.assertFalse(mlx_parity.validate_nested_json_payload("propose_calendar_changes", reversed_args))

        # Invalid: startISO == endISO (must be strictly <)
        equal_args = {
            "planTitle": "Sync",
            "operations_json": json.dumps(
                [
                    {
                        "op": "create_event",
                        "title": "Sync",
                        "startISO": "2026-03-11T16:00:00-06:00",
                        "endISO": "2026-03-11T16:00:00-06:00",
                    }
                ]
            ),
        }
        self.assertFalse(mlx_parity.validate_nested_json_payload("propose_calendar_changes", equal_args))

        # Invalid: update_event with startISO > endISO
        bad_update = {
            "planTitle": "Reschedule",
            "operations_json": json.dumps(
                [
                    {
                        "op": "update_event",
                        "ref": "EV1",
                        "startISO": "2026-03-11T18:00:00-06:00",
                        "endISO": "2026-03-11T17:00:00-06:00",
                    }
                ]
            ),
        }
        self.assertFalse(mlx_parity.validate_nested_json_payload("propose_calendar_changes", bad_update))

        # Invalid: unparseable ISO string
        bad_iso = {
            "planTitle": "Sync",
            "operations_json": json.dumps(
                [
                    {
                        "op": "create_event",
                        "title": "Sync",
                        "startISO": "not-a-date",
                        "endISO": "2026-03-11T16:00:00-06:00",
                    }
                ]
            ),
        }
        self.assertFalse(mlx_parity.validate_nested_json_payload("propose_calendar_changes", bad_iso))

    def test_required_op_fields_and_priority_enum(self) -> None:
        # Missing required targetListRef on move_task
        missing_ws_field = {
            "planTitle": "Move",
            "operations_json": json.dumps([{"op": "move_task", "ref": "T1"}]),
        }
        self.assertFalse(mlx_parity.validate_nested_json_payload("propose_workspace_changes", missing_ws_field))

        # Missing required secondaryRefs on merge_tasks
        missing_merge_refs = {
            "planTitle": "Merge",
            "operations_json": json.dumps([{"op": "merge_tasks", "ref": "T1"}]),
        }
        self.assertFalse(mlx_parity.validate_nested_json_payload("propose_workspace_changes", missing_merge_refs))

        # Invalid priority enum on workspace create_task
        bad_ws_priority = {
            "planTitle": "Add task",
            "operations_json": json.dumps(
                [{"op": "create_task", "title": "Pay rent", "priority": "urgent"}]
            ),
        }
        self.assertFalse(mlx_parity.validate_nested_json_payload("propose_workspace_changes", bad_ws_priority))

        # Missing required ref on calendar delete_event
        missing_cal_ref = {
            "planTitle": "Delete",
            "operations_json": json.dumps([{"op": "delete_event"}]),
        }
        self.assertFalse(mlx_parity.validate_nested_json_payload("propose_calendar_changes", missing_cal_ref))

        # Invalid priority enum on create_action_plan
        bad_plan_priority = {
            "planTitle": "Trip",
            "tasksJSON": json.dumps(
                [
                    {
                        "title": "Book hotel",
                        "emoji": "🏨",
                        "priority": "critical",
                        "durationMinutes": 30,
                        "subtasks": ["Compare rates"],
                    }
                ]
            ),
        }
        self.assertFalse(mlx_parity.validate_nested_json_payload("create_action_plan", bad_plan_priority))

        # Missing required subtasks on create_action_plan
        missing_plan_subtasks = {
            "planTitle": "Trip",
            "tasksJSON": json.dumps(
                [
                    {
                        "title": "Book hotel",
                        "emoji": "🏨",
                        "priority": "low",
                        "durationMinutes": 30,
                    }
                ]
            ),
        }
        self.assertFalse(mlx_parity.validate_nested_json_payload("create_action_plan", missing_plan_subtasks))


class TestTeacherForcedMultiTurnAndSavePredictions(unittest.TestCase):
    def test_full_teacher_forced_multiturn_and_save_predictions_format(self) -> None:
        row0 = _multiturn_calendar_row()
        row1 = {
            "tools": [],
            "messages": [
                {"role": "system", "content": "You are Livii."},
                {"role": "user", "content": "Make a plan to clean the garage."},
                _tc_msg(
                    "p1",
                    "create_action_plan",
                    {
                        "planTitle": "Garage cleanup",
                        "tasksJSON": json.dumps(
                            [
                                {
                                    "title": "Sort tools",
                                    "emoji": "🧰",
                                    "priority": "medium",
                                    "durationMinutes": 30,
                                    "subtasks": ["Group wrenches", "Box nails"],
                                }
                            ]
                        ),
                    },
                ),
                _tr_msg("p1", "create_action_plan", {"status": "plan_ready", "planTitle": "Garage cleanup", "taskCount": 1}),
                {"role": "assistant", "content": "Tap to confirm your garage cleanup plan."},
            ],
        }

        prompts_seen: list[str] = []

        def _fake_generate(model, processor, prompt: str, **kwargs) -> str:
            prompts_seen.append(prompt)
            # Row 0 has 3 turns: list_today_tasks -> list_calendar_events -> propose_calendar_changes
            idx = len(prompts_seen)
            if idx == 1:
                # Predict list_calendar_events on turn 1 (order-agnostic hit, strict 1st miss)
                return "<tool_call><function=list_calendar_events><parameter=provider>all</parameter></function></tool_call>"
            if idx == 2:
                # Turn 2: predict list_today_tasks (completes the read set!)
                return "<tool_call><function=list_today_tasks></function></tool_call>"
            if idx == 3:
                # Turn 3: invalid ISO ordering (startISO > endISO)
                return (
                    "<tool_call><function=propose_calendar_changes>"
                    "<parameter=planTitle>Team sync</parameter>"
                    '<parameter=operations_json>[{"op":"create_event","title":"Team sync","startISO":"2026-03-11T17:00:00-06:00","endISO":"2026-03-11T16:00:00-06:00"}]</parameter>'
                    "</function></tool_call>"
                )
            # Row 1 turn 1: valid create_action_plan
            return (
                "<tool_call><function=create_action_plan>"
                "<parameter=planTitle>Garage cleanup</parameter>"
                '<parameter=tasksJSON>[{"title":"Sort tools","emoji":"🧰","priority":"medium","durationMinutes":30,"subtasks":["Group wrenches","Box nails"]}]</parameter>'
                "</function></tool_call>"
            )

        fake_mlx_vlm = types.ModuleType("mlx_vlm")
        fake_mlx_vlm.load = lambda path: ("MODEL", _FakeProcessor())
        fake_mlx_vlm.generate = _fake_generate

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eval_path = root / "ood.jsonl"
            eval_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in (row0, row1)) + "\n",
                encoding="utf-8",
            )
            preds_path = root / "preds.jsonl"
            preds_list: list[dict] = []

            with mock.patch.dict(sys.modules, {"mlx_vlm": fake_mlx_vlm}):
                metrics = mlx_parity.run_mlx_greedy_eval(
                    root / "model",
                    eval_path,
                    eval_all_tool_turns=True,
                    save_predictions=preds_path,
                    predictions_out=preds_list,
                )

            # Row 0 had 3 turns + Row 1 had 1 turn = 4 teacher-forced turns!
            self.assertEqual(len(prompts_seen), 4)
            # Ensure turn 2 and turn 3 received teacher-forced tool responses in prompt
            self.assertIn("tool_call_id", prompts_seen[1])
            self.assertIn("list_calendar_events", prompts_seen[2])

            self.assertEqual(metrics.rows, 2)
            self.assertEqual(metrics.eval_turns_total, 4)
            self.assertEqual(metrics.first_tool_pct, 50.0)
            self.assertEqual(metrics.order_agnostic_first_tool_pct, 100.0)
            self.assertEqual(metrics.set_match_pct, 100.0)
            # 1 invalid nested JSON (row0 turn 3) + 1 valid nested JSON (row1) = 50%
            self.assertEqual(metrics.nested_json_total, 2)
            self.assertEqual(metrics.nested_json_ok, 1)
            self.assertEqual(metrics.nested_json_pct, 50.0)
            self.assertTrue(len(metrics.top_errors) >= 1)

            # Validate --save-predictions JSONL transcript format
            lines = [json.loads(line) for line in preds_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(len(preds_list), 2)
            required_keys = {
                "row_idx",
                "target_tools",
                "pred_tools",
                "nested_ok",
                "nested_total",
                "schema_ok",
                "raw_generation",
                "latency_s",
            }
            for idx, rec in enumerate(lines):
                self.assertTrue(required_keys.issubset(rec.keys()))
                self.assertEqual(rec["row_idx"], idx)
                self.assertIsInstance(rec["target_tools"], list)
                self.assertIsInstance(rec["pred_tools"], list)
                self.assertIsInstance(rec["nested_ok"], int)
                self.assertIsInstance(rec["nested_total"], int)
                self.assertIsInstance(rec["schema_ok"], bool)
                self.assertIsInstance(rec["raw_generation"], str)
                self.assertIsInstance(rec["latency_s"], float)
                self.assertGreaterEqual(rec["latency_s"], 0.0)

            self.assertEqual(lines[0]["target_tools"], ["list_today_tasks", "list_calendar_events", "propose_calendar_changes"])
            self.assertEqual(lines[0]["pred_tools"], ["list_calendar_events", "list_today_tasks", "propose_calendar_changes"])
            self.assertEqual(lines[0]["nested_ok"], 0)
            self.assertEqual(lines[0]["nested_total"], 1)
            self.assertFalse(lines[0]["schema_ok"])

            self.assertEqual(lines[1]["nested_ok"], 1)
            self.assertEqual(lines[1]["nested_total"], 1)
            self.assertTrue(lines[1]["schema_ok"])

    def test_nested_json_total_min_60_warning_check(self) -> None:
        bf16 = {"schema_pct": 98.0, "first_tool_pct": 95.0, "nested_json_pct": 96.0}
        low_sample_metrics = mlx_parity.ParityMetrics(
            rows=30,
            schema_pct=98.0,
            first_tool_pct=95.0,
            nested_json_pct=96.0,
            schema_ok=29,
            first_tool_ok=28,
            first_tool_total=29,
            nested_json_ok=24,
            nested_json_total=25,
            concise_pct=100.0,
            no_tool_fp_pct=0.0,
            avg_latency_s=0.1,
        )
        res_low = mlx_parity.check_parity_gate(low_sample_metrics, bf16)
        self.assertTrue(res_low.passed)
        self.assertTrue(any("nested_json_total" in w and "60" in w for w in res_low.warnings))
        summary_low = mlx_parity.format_parity_summary(res_low, "test-model")
        self.assertIn("60", summary_low)

        high_sample_metrics = mlx_parity.ParityMetrics(
            rows=100,
            schema_pct=98.0,
            first_tool_pct=95.0,
            nested_json_pct=96.0,
            schema_ok=98,
            first_tool_ok=95,
            first_tool_total=100,
            nested_json_ok=60,
            nested_json_total=62,
            concise_pct=100.0,
            no_tool_fp_pct=0.0,
            avg_latency_s=0.1,
        )
        res_ok = mlx_parity.check_parity_gate(high_sample_metrics, bf16)
        self.assertTrue(res_ok.passed)
        self.assertEqual(res_ok.warnings, [])


class TestFlipDiffsAndCliIntegration(unittest.TestCase):
    def test_compute_flip_diffs(self) -> None:
        bf16_preds = [
            # Row 0: both pass
            {
                "row_idx": 0,
                "target_tools": ["create_task"],
                "pred_tools": ["create_task"],
                "nested_ok": 0,
                "nested_total": 0,
                "schema_ok": True,
                "raw_generation": "<tool_call>...</tool_call>",
                "latency_s": 0.2,
            },
            # Row 1: regression in first_tool (create_task -> NO_TOOL)
            {
                "row_idx": 1,
                "target_tools": ["create_task"],
                "pred_tools": ["create_task"],
                "nested_ok": 0,
                "nested_total": 0,
                "schema_ok": True,
                "raw_generation": "<tool_call>...</tool_call>",
                "latency_s": 0.2,
            },
            # Row 2: regression in nested_json
            {
                "row_idx": 2,
                "target_tools": ["propose_calendar_changes"],
                "pred_tools": ["propose_calendar_changes"],
                "nested_ok": 1,
                "nested_total": 1,
                "schema_ok": True,
                "raw_generation": "<tool_call>...</tool_call>",
                "latency_s": 0.3,
            },
            # Row 3: improvement (BF16 failed first_tool, MLX4 passed)
            {
                "row_idx": 3,
                "target_tools": ["list_today_tasks"],
                "pred_tools": ["get_weather"],
                "nested_ok": 0,
                "nested_total": 0,
                "schema_ok": True,
                "raw_generation": "<tool_call>...</tool_call>",
                "latency_s": 0.2,
            },
            # Row 4: both fail
            {
                "row_idx": 4,
                "target_tools": [],
                "pred_tools": ["create_task"],
                "nested_ok": 0,
                "nested_total": 0,
                "schema_ok": True,
                "raw_generation": "<tool_call>...</tool_call>",
                "latency_s": 0.2,
            },
        ]
        mlx_preds = [
            bf16_preds[0],
            {
                "row_idx": 1,
                "target_tools": ["create_task"],
                "pred_tools": [],
                "nested_ok": 0,
                "nested_total": 0,
                "schema_ok": True,
                "raw_generation": "Sure, noted.",
                "latency_s": 0.1,
            },
            {
                "row_idx": 2,
                "target_tools": ["propose_calendar_changes"],
                "pred_tools": ["propose_calendar_changes"],
                "nested_ok": 0,
                "nested_total": 1,
                "schema_ok": False,
                "raw_generation": "<tool_call>...</tool_call>",
                "latency_s": 0.2,
            },
            {
                "row_idx": 3,
                "target_tools": ["list_today_tasks"],
                "pred_tools": ["list_today_tasks"],
                "nested_ok": 0,
                "nested_total": 0,
                "schema_ok": True,
                "raw_generation": "<tool_call>...</tool_call>",
                "latency_s": 0.1,
            },
            bf16_preds[4],
        ]

        diffs = mlx_parity.compute_flip_diffs(bf16_preds, mlx_preds)
        self.assertEqual(diffs["compared_rows"], 5)
        self.assertEqual(diffs["both_pass"], 1)
        self.assertEqual(diffs["both_fail"], 1)
        self.assertEqual(diffs["regression_count"], 2)
        self.assertEqual(diffs["improvement_count"], 1)
        self.assertEqual([r["row_idx"] for r in diffs["regressions"]], [1, 2])
        self.assertEqual([r["row_idx"] for r in diffs["improvements"]], [3])
        self.assertIsInstance(diffs["flip_buckets"], dict)
        self.assertEqual(sum(diffs["flip_buckets"].values()), 3)

    def test_main_with_bf16_predictions_and_save_predictions(self) -> None:
        row = _multiturn_calendar_row()
        bf16_pred = {
            "row_idx": 0,
            "target_tools": ["list_today_tasks", "list_calendar_events", "propose_calendar_changes"],
            "pred_tools": ["list_today_tasks", "list_calendar_events", "propose_calendar_changes"],
            "nested_ok": 1,
            "nested_total": 1,
            "schema_ok": True,
            "raw_generation": "<tool_call><function=list_today_tasks></function></tool_call>",
            "latency_s": 0.3,
        }

        call_count = {"n": 0}

        def _fake_generate(model, processor, prompt: str, **kwargs) -> str:
            call_count["n"] += 1
            if call_count["n"] == 1:
                return "<tool_call><function=list_today_tasks></function></tool_call>"
            if call_count["n"] == 2:
                return "<tool_call><function=list_calendar_events><parameter=provider>all</parameter></function></tool_call>"
            return (
                "<tool_call><function=propose_calendar_changes>"
                "<parameter=planTitle>Team sync</parameter>"
                '<parameter=operations_json>[{"op":"create_event","title":"Team sync","startISO":"2026-03-11T15:00:00-06:00","endISO":"2026-03-11T16:00:00-06:00"}]</parameter>'
                "</function></tool_call>"
            )

        fake_mlx_vlm = types.ModuleType("mlx_vlm")
        fake_mlx_vlm.load = lambda path: ("MODEL", _FakeProcessor())
        fake_mlx_vlm.generate = _fake_generate

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eval_path = root / "ood.jsonl"
            eval_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            bf16_preds_path = root / "bf16_preds.jsonl"
            bf16_preds_path.write_text(json.dumps(bf16_pred) + "\n", encoding="utf-8")
            save_preds_path = root / "mlx_preds.jsonl"
            report_path = root / "report.json"

            with mock.patch.dict(sys.modules, {"mlx_vlm": fake_mlx_vlm}):
                rc = mlx_parity.main(
                    [
                        "--mlx-model-path",
                        str(root / "mlx_model"),
                        "--eval-jsonl",
                        str(eval_path),
                        "--bf16-predictions",
                        str(bf16_preds_path),
                        "--save-predictions",
                        str(save_preds_path),
                        "--report-out",
                        str(report_path),
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertTrue(save_preds_path.is_file())
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertIn("flip_diffs", report)
            self.assertEqual(report["flip_diffs"]["regression_count"], 0)
            self.assertEqual(report["flip_diffs"]["both_pass"], 1)

    def test_first_turn_only_flag_skips_followup_turns(self) -> None:
        row = _multiturn_calendar_row()
        prompts_seen: list[str] = []

        def _fake_generate(model, processor, prompt: str, **kwargs) -> str:
            prompts_seen.append(prompt)
            return "<tool_call><function=list_today_tasks></function></tool_call>"

        fake_mlx_vlm = types.ModuleType("mlx_vlm")
        fake_mlx_vlm.load = lambda path: ("MODEL", _FakeProcessor())
        fake_mlx_vlm.generate = _fake_generate

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eval_path = root / "ood.jsonl"
            eval_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with mock.patch.dict(sys.modules, {"mlx_vlm": fake_mlx_vlm}):
                metrics = mlx_parity.run_mlx_greedy_eval(
                    root / "model",
                    eval_path,
                    eval_all_tool_turns=False,
                )
        self.assertEqual(len(prompts_seen), 1)
        self.assertEqual(metrics.eval_turns_total, 1)


class TestQualityFloorsAndWorkflowYaml(unittest.TestCase):
    def _sample_metrics(
        self,
        *,
        nested_json_pct: float = 97.0,
        no_tool_fp_pct: float = 1.5,
        order_agnostic_first_tool_pct: float = 96.0,
    ) -> mlx_parity.ParityMetrics:
        return mlx_parity.ParityMetrics(
            rows=100,
            schema_pct=98.0,
            first_tool_pct=95.0,
            nested_json_pct=nested_json_pct,
            schema_ok=98,
            first_tool_ok=95,
            first_tool_total=100,
            nested_json_ok=63,
            nested_json_total=65,
            concise_pct=99.0,
            no_tool_fp_pct=no_tool_fp_pct,
            avg_latency_s=0.1,
            order_agnostic_first_tool_pct=order_agnostic_first_tool_pct,
            set_match_pct=95.0,
            eval_turns_total=120,
        )

    def test_quality_floor_cli_flags_default_none_and_parse(self) -> None:
        parser = mlx_parity.build_arg_parser()
        defaults = parser.parse_args(["--mlx-model-path", "/tmp/fake-mlx"])
        self.assertIsNone(defaults.min_nested_json_pct)
        self.assertIsNone(defaults.max_no_tool_fp_pct)
        self.assertIsNone(defaults.min_order_agnostic_first_tool_pct)

        parsed = parser.parse_args(
            [
                "--mlx-model-path",
                "/tmp/fake-mlx",
                "--min-nested-json-pct",
                "95.0",
                "--max-no-tool-fp-pct",
                "3.0",
                "--min-order-agnostic-first-tool-pct",
                "92.5",
            ]
        )
        self.assertEqual(parsed.min_nested_json_pct, 95.0)
        self.assertEqual(parsed.max_no_tool_fp_pct, 3.0)
        self.assertEqual(parsed.min_order_agnostic_first_tool_pct, 92.5)

    def test_check_parity_gate_enforces_quality_floors(self) -> None:
        bf16 = {"schema_pct": 98.0, "first_tool_pct": 95.0, "nested_json_pct": 95.0}

        # Exact boundary values pass
        boundary_metrics = self._sample_metrics(
            nested_json_pct=95.0,
            no_tool_fp_pct=3.0,
            order_agnostic_first_tool_pct=92.0,
        )
        res_ok = mlx_parity.check_parity_gate(
            boundary_metrics,
            bf16,
            min_nested_json_pct=95.0,
            max_no_tool_fp_pct=3.0,
            min_order_agnostic_first_tool_pct=92.0,
        )
        self.assertTrue(res_ok.passed)
        self.assertEqual(res_ok.failures, [])

        # Fail on min_nested_json_pct (even with 0pp drop vs BF16!)
        res_nested_fail = mlx_parity.check_parity_gate(
            self._sample_metrics(nested_json_pct=94.9),
            {"schema_pct": 98.0, "first_tool_pct": 95.0, "nested_json_pct": 94.9},
            min_nested_json_pct=95.0,
        )
        self.assertFalse(res_nested_fail.passed)
        self.assertTrue(any("95.00%" in f and "94.90%" in f for f in res_nested_fail.failures))

        # Fail on max_no_tool_fp_pct
        res_fp_fail = mlx_parity.check_parity_gate(
            self._sample_metrics(no_tool_fp_pct=3.1),
            bf16,
            max_no_tool_fp_pct=3.0,
        )
        self.assertFalse(res_fp_fail.passed)
        self.assertTrue(any("3.00%" in f and "3.10%" in f for f in res_fp_fail.failures))

        # Fail on min_order_agnostic_first_tool_pct
        res_order_fail = mlx_parity.check_parity_gate(
            self._sample_metrics(order_agnostic_first_tool_pct=89.5),
            bf16,
            min_order_agnostic_first_tool_pct=90.0,
        )
        self.assertFalse(res_order_fail.passed)
        self.assertTrue(any("90.00%" in f and "89.50%" in f for f in res_order_fail.failures))

    def test_main_fails_exit_1_when_quality_floor_violated(self) -> None:
        row = {
            "tools": [],
            "messages": [
                {"role": "system", "content": "You are Livii."},
                {"role": "user", "content": "I feel overwhelmed today."},
                {"role": "assistant", "content": "Take a breath, we can take it one small step at a time."},
            ],
        }
        fake_mlx_vlm = types.ModuleType("mlx_vlm")
        fake_mlx_vlm.load = lambda path: ("MODEL", _FakeProcessor())
        # Trigger a false-positive tool call on a NO_TOOL row -> no_tool_fp_pct = 100.0%
        fake_mlx_vlm.generate = (
            lambda model, processor, prompt, **kwargs: "<tool_call><function=list_today_tasks></function></tool_call>"
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eval_path = root / "ood.jsonl"
            eval_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            report_path = root / "report.json"

            with mock.patch.dict(sys.modules, {"mlx_vlm": fake_mlx_vlm}):
                rc = mlx_parity.main(
                    [
                        "--mlx-model-path",
                        str(root / "mlx_model"),
                        "--eval-jsonl",
                        str(eval_path),
                        "--bf16-baseline-json",
                        json.dumps({"schema_pct": 100.0, "first_tool_pct": 100.0, "nested_json_pct": 100.0}),
                        "--max-no-tool-fp-pct",
                        "3.0",
                        "--report-out",
                        str(report_path),
                    ]
                )

            self.assertEqual(rc, 1)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertFalse(report["passed"])
            self.assertTrue(report["failures"])

    def test_convert_to_mlx_workflow_matrix_and_fallback_g32(self) -> None:
        wf_path = REPO_ROOT / ".github" / "workflows" / "convert_to_mlx.yml"
        wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        jobs = wf["jobs"]

        self.assertIn("convert-g64", jobs)
        self.assertIn("collect-failed", jobs)
        self.assertIn("fallback-g32", jobs)
        self.assertNotIn("convert-mlx", jobs)

        g64 = jobs["convert-g64"]
        self.assertEqual(g64["runs-on"], "macos-15")
        self.assertEqual(g64["timeout-minutes"], 300)
        self.assertFalse(g64["strategy"]["fail-fast"])
        size_expr = str(g64["strategy"]["matrix"]["size"])
        self.assertIn("inputs.model_size", size_expr)
        self.assertIn("both", size_expr)
        self.assertNotIn("outputs", g64)  # matrix outputs are race-prone; use collect-failed job

        g64_steps = g64["steps"]
        g64_script = "\n".join(str(s.get("run", "")) for s in g64_steps)
        self.assertIn("mx.set_default_device(mx.cpu)", g64_script)
        self.assertIn("snapshot_download", g64_script)
        self.assertIn("README.md", g64_script)
        self.assertIn("bf16_predictions.jsonl", g64_script)
        self.assertIn("--bf16-predictions", g64_script)
        self.assertIn("--min-nested-json-pct 95.0", g64_script)
        self.assertIn("--max-no-tool-fp-pct 3.0", g64_script)
        self.assertIn("parity_failed_markers", g64_script)
        # Ensure progress logging is present
        self.assertIn("===", g64_script)

        # HF upload step must be fail-closed (not if: always())
        g64_hf_upload_steps = [s for s in g64_steps if "upload_folder" in str(s.get("run", ""))]
        self.assertEqual(len(g64_hf_upload_steps), 1)
        self.assertNotIn("always()", str(g64_hf_upload_steps[0].get("if", "")))

        collect = jobs["collect-failed"]
        self.assertEqual(collect["runs-on"], "ubuntu-latest")
        self.assertIn("failed_sizes", collect.get("outputs", {}))
        self.assertIn("convert-g64", collect["needs"])

        g32 = jobs["fallback-g32"]
        needs = g32["needs"]
        self.assertIn("convert-g64", needs)
        self.assertIn("collect-failed", needs)
        self.assertEqual(
            g32["if"],
            "always() && inputs.q_group_size == '64' && needs.collect-failed.outputs.failed_sizes != '[]' && needs.collect-failed.outputs.failed_sizes != ''",
        )
        self.assertEqual(g32["runs-on"], "macos-15")
        self.assertEqual(g32["timeout-minutes"], 300)
        self.assertIn("needs.collect-failed.outputs.failed_sizes", str(g32["strategy"]["matrix"]["size"]))

        g32_steps = g32["steps"]
        g32_script = "\n".join(str(s.get("run", "")) for s in g32_steps)
        g32_env = g32.get("env", {})
        self.assertTrue(
            str(g32_env.get("Q_GROUP_SIZE", "")) == "32" or "--q-group-size" in g32_script
        )
        self.assertIn("mx.set_default_device(mx.cpu)", g32_script)
        self.assertIn("snapshot_download", g32_script)
        self.assertIn("README.md", g32_script)
        self.assertIn("bf16_predictions.jsonl", g32_script)
        self.assertIn("--bf16-predictions", g32_script)
        self.assertIn("--min-nested-json-pct 95.0", g32_script)
        self.assertIn("--max-no-tool-fp-pct 3.0", g32_script)

        g32_hf_upload_steps = [s for s in g32_steps if "upload_folder" in str(s.get("run", ""))]
        self.assertEqual(len(g32_hf_upload_steps), 1)
        self.assertNotIn("always()", str(g32_hf_upload_steps[0].get("if", "")))


if __name__ == "__main__":
    unittest.main()
