"""Unit tests for scripts/verify_v4_1_release_gate.py, scripts/eval_mlx_4bit_parity.py,
and .github/workflows/convert_to_mlx.yml.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import contracts_v4_1  # noqa: E402
import eval_mlx_4bit_parity as mlx_parity  # noqa: E402
import verify_v4_1_release_gate as release_gate  # noqa: E402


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


def _make_valid_row(user_text: str, *, empty_tasks: bool = False) -> dict:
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
        "tools": contracts_v4_1.TOOL_SPECS_V4_1,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": "You are Livii. CURRENT TIME: Tuesday, March 10, 2026"},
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
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "list_today_tasks",
                "content": json.dumps(
                    {
                        "date": "2026-03-10",
                        "currentTimeISO": "2026-03-10T09:00:00-06:00",
                        "taskCount": len(tasks),
                        "tasks": tasks,
                    }
                ),
            },
            {"role": "assistant", "content": "Listo, revisé tus tareas de hoy."},
        ],
    }


class TestVerifyV41ReleaseGate(unittest.TestCase):
    def test_release_gate_passes_on_clean_exports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tpl_p = root / "chat_template.jinja"
            tpl_p.write_text(MINIMAL_QWEN_TEMPLATE, encoding="utf-8")
            tok_p = root / "tokenizer.json"
            tok_p.write_text("{}", encoding="utf-8")

            train_p = root / "stage1_text_train_mlx.jsonl"
            test_p = root / "stage1_text_test_ood_mlx.jsonl"
            train_rows = [
                _make_valid_row("Agenda mi cita de fisioterapia el martes por la mañana", empty_tasks=False),
                _make_valid_row("Organiza mis pendientes de diseño de interfaz", empty_tasks=False),
                _make_valid_row("Revisa qué tengo programado antes del mediodía", empty_tasks=True),
            ]
            test_rows = [
                _make_valid_row("Need a quick grocery checklist for Sunday dinner", empty_tasks=False),
            ]
            train_p.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
            test_p.write_text("\n".join(json.dumps(r) for r in test_rows) + "\n", encoding="utf-8")

            with mock.patch.object(
                release_gate, "load_tokenizer_encoder", return_value=_DummyTokenizer()
            ):
                report = release_gate.run_release_gate(
                    [train_p, test_p],
                    tokenizer_json=tok_p,
                    chat_template=tpl_p,
                )

            self.assertTrue(report.passed, report.errors)
            self.assertEqual(report.jinja_crashes, 0)
            self.assertEqual(report.empty_think_count, 0)
            self.assertEqual(report.truncations_gt_max, 0)
            self.assertEqual(report.pyarrow_failures, 0)
            self.assertEqual(report.canonical_tool_def_violations, 0)
            self.assertEqual(report.canonical_tool_resp_violations, 0)
            self.assertLess(report.max_cross_split_cosine, 0.40)
            self.assertLessEqual(report.p_empty_given_list_today_tasks, 0.35)

    def test_release_gate_catches_unpatched_empty_think_and_cosine_leak_and_empty_prob(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tpl_p = root / "chat_template.jinja"
            tpl_p.write_text(MINIMAL_QWEN_TEMPLATE, encoding="utf-8")
            tok_p = root / "tokenizer.json"
            tok_p.write_text("{}", encoding="utf-8")

            train_p = root / "stage1_text_train_mlx.jsonl"
            test_p = root / "stage1_text_test_ood_mlx.jsonl"
            train_rows = [
                _make_valid_row("Queremos hacer un picnic familiar de dos horas en Chapultepec el 14 de marzo", empty_tasks=True),
            ]
            test_rows = [
                _make_valid_row("Queremos hacer un picnic familiar de dos horas en el Retiro el 14 de marzo", empty_tasks=True),
            ]
            train_p.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
            test_p.write_text("\n".join(json.dumps(r) for r in test_rows) + "\n", encoding="utf-8")

            with mock.patch.object(
                release_gate, "load_tokenizer_encoder", return_value=_DummyTokenizer()
            ):
                report = release_gate.run_release_gate(
                    [train_p, test_p],
                    tokenizer_json=tok_p,
                    chat_template=tpl_p,
                    patch_no_think=False,
                )

            self.assertFalse(report.passed)
            self.assertFalse(report.checks["empty_think_zero"])
            self.assertFalse(report.checks["cosine_leakage_below_threshold"])
            self.assertFalse(report.checks["p_empty_list_today_tasks_ok"])


class TestEvalMlx4BitParity(unittest.TestCase):
    def test_xml_and_nested_json_evaluation(self) -> None:
        rows = [
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "move task"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "propose_workspace_changes", "arguments": "{}"}}
                        ],
                    },
                ]
            },
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "plan trip"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "create_action_plan", "arguments": "{}"}}
                        ],
                    },
                ]
            },
        ]
        good_gens = [
            '<tool_call><function=propose_workspace_changes>'
            '<parameter=planTitle>Mover tarea</parameter>'
            '<parameter=operations_json>[{"op":"move_task","ref":"T1","targetListRef":"L2"}]</parameter>'
            '</function></tool_call>',
            '<tool_call><function=create_action_plan>'
            '<parameter=planTitle>Viaje</parameter>'
            '<parameter=tasksJSON>[{"title":"Reservar vuelo","emoji":"✈️","priority":"high","durationMinutes":45,"subtasks":["Comparar"]}]</parameter>'
            '</function></tool_call>',
        ]
        metrics = mlx_parity.evaluate_predictions(rows, good_gens)
        self.assertEqual(metrics.schema_pct, 100.0)
        self.assertEqual(metrics.first_tool_pct, 100.0)
        self.assertEqual(metrics.nested_json_pct, 100.0)

        bad_gens = [
            '<tool_call><function=propose_workspace_changes>'
            '<parameter=planTitle>Mover tarea</parameter>'
            '<parameter=operations_json>[{"op":"move_task", BROKEN</parameter>'
            '</function></tool_call>',
            good_gens[1],
        ]
        bad_metrics = mlx_parity.evaluate_predictions(rows, bad_gens)
        self.assertEqual(bad_metrics.schema_pct, 50.0)
        self.assertEqual(bad_metrics.first_tool_pct, 100.0)
        self.assertEqual(bad_metrics.nested_json_pct, 50.0)

    def test_parity_gate_thresholds(self) -> None:
        bf16 = {"schema_pct": 99.0, "first_tool_pct": 95.0, "nested_json_pct": 98.0}
        passing_mlx = mlx_parity.ParityMetrics(
            rows=89,
            schema_pct=97.5,       # -1.5pp (exactly at threshold -> PASS)
            first_tool_pct=93.0,   # -2.0pp (exactly at threshold -> PASS)
            nested_json_pct=95.5,  # -2.5pp (exactly at threshold -> PASS)
            schema_ok=87,
            first_tool_ok=74,
            first_tool_total=80,
            nested_json_ok=21,
            nested_json_total=22,
            concise_pct=98.0,
            no_tool_fp_pct=0.0,
            avg_latency_s=0.45,
        )
        res_ok = mlx_parity.check_parity_gate(passing_mlx, bf16)
        self.assertTrue(res_ok.passed, res_ok.failures)

        failing_mlx = mlx_parity.ParityMetrics(
            rows=89,
            schema_pct=97.4,       # -1.6pp > 1.5pp -> FAIL
            first_tool_pct=92.9,   # -2.1pp > 2.0pp -> FAIL
            nested_json_pct=95.4,  # -2.6pp > 2.5pp -> FAIL
            schema_ok=86,
            first_tool_ok=74,
            first_tool_total=80,
            nested_json_ok=21,
            nested_json_total=22,
            concise_pct=98.0,
            no_tool_fp_pct=0.0,
            avg_latency_s=0.45,
        )
        res_fail = mlx_parity.check_parity_gate(failing_mlx, bf16)
        self.assertFalse(res_fail.passed)
        self.assertEqual(len(res_fail.failures), 3)

    def test_convert_to_mlx_workflow_structure(self) -> None:
        wf_path = REPO_ROOT / ".github" / "workflows" / "convert_to_mlx.yml"
        wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        # PyYAML parses unquoted 'on' key as True in YAML 1.1
        on_cfg = wf.get("on") or wf.get(True)
        inputs = on_cfg["workflow_dispatch"]["inputs"]
        self.assertIn("q_group_size", inputs)
        self.assertIn("32", inputs["q_group_size"]["options"])
        self.assertIn("64", inputs["q_group_size"]["options"])
        self.assertEqual(
            inputs["eval_dataset"]["default"],
            "generated/v4_1/exports/stage1_text_test_ood_mlx.jsonl",
        )

        job = wf["jobs"]["convert-mlx"]
        self.assertEqual(job["runs-on"], "macos-15")
        run_scripts = "\n".join(step.get("run", "") for step in job["steps"])
        self.assertIn("eval_mlx_4bit_parity.py", run_scripts)
        self.assertIn("--max-drop-schema-pp 1.5", run_scripts)
        self.assertIn("--max-drop-first-tool-pp 2.0", run_scripts)
        self.assertIn("--max-drop-nested-json-pp 2.5", run_scripts)
        self.assertTrue(
            '--q-group-size "${Q_GROUP_SIZE}"' in run_scripts
            or '"--q-group-size", "${Q_GROUP_SIZE}"' in run_scripts
        )
        # Parity gate must run before HF upload
        self.assertLess(
            run_scripts.index("eval_mlx_4bit_parity.py"),
            run_scripts.index("api.upload_folder"),
        )


if __name__ == "__main__":
    unittest.main()
