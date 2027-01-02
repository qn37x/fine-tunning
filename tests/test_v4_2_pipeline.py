"""Unit tests for Livii v4.2 contracts, canonical read-order enforcement, and MLX parity upgrades."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import assemble_v4_2  # noqa: E402
import contracts_v4_2  # noqa: E402
import eval_mlx_4bit_parity as mlx_parity  # noqa: E402
import qa_gate_v4  # noqa: E402


def _tc(cid: str, name: str, args: dict) -> dict:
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


class TestV42ContractsAndReadOrder(unittest.TestCase):
    def test_v4_2_system_prompts_include_read_order_rule(self) -> None:
        for persona in ("companion", "strategist", "warm"):
            txt = contracts_v4_2.build_v4_2_system_prompt(
                persona, "English", "CURRENT TIME: Tuesday, March 10, 2026 at 9:00 AM (America/Mexico_City)"
            )
            self.assertIn("READ ORDER:", txt)
            self.assertIn("get_workspace_snapshot", txt)
            self.assertIn("list_today_tasks", txt)
            self.assertIn("list_calendar_events", txt)
            self.assertIn("get_weather", txt)

    def test_canonicalize_read_order_fixes_all_inversions(self) -> None:
        msgs = [
            {"role": "system", "content": contracts_v4_2.build_v4_2_system_prompt("companion", "English", "CURRENT TIME: Tuesday, March 10, 2026 at 9:00 AM (America/Mexico_City)")},
            {"role": "user", "content": "Schedule an outdoor jog at 5 PM if weather is clear."},
            _tc("c_w", "get_weather", {"location": "Austin"}),
            _tr("c_w", "get_weather", {"location": "Austin", "alerts": [], "daily": []}),
            _tc("c_c", "list_calendar_events", {"provider": "all"}),
            _tr("c_c", "list_calendar_events", {"calendars": [], "eventCount": 0, "events": []}),
            _tc("c_t", "list_today_tasks", {}),
            _tr("c_t", "list_today_tasks", {"date": "2026-03-10", "currentTimeISO": "2026-03-10T09:00:00-06:00", "taskCount": 0, "tasks": []}),
            {"role": "assistant", "content": "All clear for 5 PM."},
        ]
        # Before canonicalization, QA gate flags non-canonical read order
        errs_before = qa_gate_v4.check_canonical_read_order(msgs)
        self.assertEqual(len(errs_before), 1)
        self.assertTrue(errs_before[0].startswith("non_canonical_read_order:"))

        changed = assemble_v4_2.canonicalize_read_order(msgs)
        self.assertTrue(changed)
        tool_order = [
            m["tool_calls"][0]["function"]["name"]
            for m in msgs
            if m.get("role") == "assistant" and m.get("tool_calls")
        ]
        self.assertEqual(tool_order, ["list_today_tasks", "list_calendar_events", "get_weather"])
        # Verify tool_call_id pairing remains intact
        resp_ids = [m["tool_call_id"] for m in msgs if m.get("role") == "tool"]
        self.assertEqual(resp_ids, ["c_t", "c_c", "c_w"])
        self.assertEqual(qa_gate_v4.check_canonical_read_order(msgs), [])

    def test_qa_gate_rejects_invalid_calendar_nested_ops(self) -> None:
        rec = {
            "tools": contracts_v4_2.TOOL_SPECS_V4_2,
            "messages": [
                {"role": "system", "content": contracts_v4_2.build_v4_2_system_prompt("companion", "English", "CURRENT TIME: Tuesday, March 10, 2026 at 9:00 AM (America/Mexico_City)")},
                {"role": "user", "content": "Delete event EV1"},
                _tc("c1", "propose_calendar_changes", {"planTitle": "Bad", "operations_json": json.dumps([{"op": "delete_event"}])}),
                _tr("c1", "propose_calendar_changes", {"status": "changes_preview_ready", "planTitle": "Bad", "operationCount": 1, "summary": "Bad"}),
                {"role": "assistant", "content": "Done."},
            ],
        }
        errs = qa_gate_v4.check_v4_1_record({"target_split": "train", "language": "en-US", "record": rec})
        self.assertIn("calendar_delete_event_missing_ref", errs)


class TestMlxParityMultiturnAndDiagnostics(unittest.TestCase):
    def test_multiturn_prefixes_and_auxiliary_metrics(self) -> None:
        row = {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Schedule gym at 6 PM"},
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "list_today_tasks", "arguments": "{}"}}],
                },
                {"role": "tool", "tool_call_id": "c1", "name": "list_today_tasks", "content": "{}"},
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "list_calendar_events", "arguments": "{}"}}],
                },
                {"role": "tool", "tool_call_id": "c2", "name": "list_calendar_events", "content": "{}"},
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "propose_calendar_changes", "arguments": "{}"}}],
                },
                {"role": "tool", "tool_call_id": "c3", "name": "propose_calendar_changes", "content": "{}"},
                {"role": "assistant", "content": "Queued."},
            ]
        }
        items = mlx_parity.extract_all_tool_turn_prefixes(row)
        self.assertEqual(len(items), 3)
        self.assertTrue(items[0][2])
        self.assertEqual(items[2][1], ["propose_calendar_changes"])

        # Turn 1 predicts list_calendar_events (wrong strict first_tool, right order_agnostic)
        # Follow-up turn predicts valid propose_calendar_changes nested JSON
        gen_turn1 = '<tool_call><function=list_calendar_events><parameter=provider>all</parameter></function></tool_call>'
        gen_nested = (
            '<tool_call><function=propose_calendar_changes>'
            '<parameter=planTitle>Gym</parameter>'
            '<parameter=operations_json>[{"op":"create_event","title":"Gym","startISO":"2026-03-10T18:00:00-06:00","endISO":"2026-03-10T19:00:00-06:00"}]</parameter>'
            '</function></tool_call>'
        )
        metrics = mlx_parity.evaluate_predictions(
            [row],
            [gen_turn1],
            followup_targets=[["propose_calendar_changes"]],
            followup_generations=[gen_nested],
        )
        self.assertEqual(metrics.first_tool_pct, 0.0)
        self.assertEqual(metrics.order_agnostic_first_tool_pct, 100.0)
        self.assertEqual(metrics.nested_json_total, 1)
        self.assertEqual(metrics.nested_json_pct, 100.0)
        self.assertEqual(metrics.eval_turns_total, 2)
        self.assertEqual(metrics.top_errors[0]["error"], "first_tool:list_today_tasks->list_calendar_events")


class TestV42ReportInvariants(unittest.TestCase):
    def test_v4_2_report_meets_all_release_targets(self) -> None:
        rp = REPO_ROOT / "generated/v4_2/v4_2_assembly_report.json"
        if not rp.exists():
            self.skipTest("generated/v4_2/v4_2_assembly_report.json not present")
        rep = json.loads(rp.read_text(encoding="utf-8"))
        self.assertGreaterEqual(rep["stage1_text_counts"]["train"], 1400)
        self.assertLessEqual(rep["stage1_text_counts"]["train"], 1800)
        self.assertGreaterEqual(rep["stage1_text_counts"]["valid"], 180)
        self.assertLessEqual(rep["stage1_text_counts"]["valid"], 240)
        self.assertGreaterEqual(rep["stage1_text_counts"]["test_ood"], 380)
        self.assertLessEqual(rep["stage1_text_counts"]["test_ood"], 450)
        for sp in ("train", "valid", "test_ood"):
            self.assertEqual(rep["splits"][sp]["canonical_read_order_pct"], 100.0)
            self.assertEqual(rep["splits"][sp]["token_stats"]["trunc_ge_4096"], 0)
        self.assertGreaterEqual(rep["splits"]["test_ood"]["nested_json_all_turns_total"], 60)


if __name__ == "__main__":
    unittest.main()
