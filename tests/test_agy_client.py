from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dataset_gen.agy_client import (
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT_GRACE_SECONDS,
    AgyClient,
    AgyClientError,
    AgyResponse,
    UsageTotals,
    build_agy_command,
    extract_json_payload,
    strip_code_fences,
)


def _make_envelope(
    response_text: str,
    *,
    status: str = "SUCCESS",
    conversation_id: str = "conv-123",
    duration_seconds: float = 1.25,
    num_turns: int = 1,
    usage: dict | None = None,
) -> str:
    payload = {
        "conversation_id": conversation_id,
        "status": status,
        "response": response_text,
        "duration_seconds": duration_seconds,
        "num_turns": num_turns,
        "usage": usage
        if usage is not None
        else {
            "input_tokens": 100,
            "output_tokens": 40,
            "thinking_tokens": 15,
            "cache_read_tokens": 25,
            "total_tokens": 180,
        },
    }
    return json.dumps(payload)


class TestHelpersAndDataclasses(unittest.TestCase):
    def test_constants_and_exception(self) -> None:
        self.assertEqual(DEFAULT_MODEL, "gemini-4-neon-high")
        self.assertEqual(DEFAULT_TIMEOUT_GRACE_SECONDS, 5.0)
        self.assertTrue(issubclass(AgyClientError, RuntimeError))

    def test_usage_totals_accumulation_and_to_dict(self) -> None:
        totals = UsageTotals()
        self.assertEqual(
            totals.to_dict(),
            {
                "calls": 0,
                "failures": 0,
                "duration_seconds": 0.0,
                "input_tokens": 0,
                "output_tokens": 0,
                "thinking_tokens": 0,
                "cache_read_tokens": 0,
                "total_tokens": 0,
            },
        )

        totals.add(
            {
                "input_tokens": 10,
                "output_tokens": 20,
                "thinking_tokens": 5,
                "cache_read_tokens": 3,
                "total_tokens": 38,
            },
            1.5,
        )
        totals.add(
            {
                "input_tokens": 7,
                "output_tokens": None,
                "total_tokens": 7,
            },
            0.25,
        )
        totals.add_failure({"input_tokens": 2, "total_tokens": 2}, 0.5)
        totals.add(None, 0.25)

        self.assertEqual(totals.calls, 3)
        self.assertEqual(totals.failures, 1)
        self.assertAlmostEqual(totals.duration_seconds, 2.5)
        self.assertEqual(totals.input_tokens, 19)
        self.assertEqual(totals.output_tokens, 20)
        self.assertEqual(totals.thinking_tokens, 5)
        self.assertEqual(totals.cache_read_tokens, 3)
        self.assertEqual(totals.total_tokens, 47)
        self.assertEqual(totals.to_dict()["calls"], 3)

    def test_usage_totals_rejects_invalid_values(self) -> None:
        totals = UsageTotals()
        for bad_usage in (
            {"input_tokens": True},
            {"output_tokens": "10"},
            {"total_tokens": 1.5},
            {"input_tokens": -1},
            "invalid",
        ):
            with self.subTest(bad_usage=bad_usage):
                with self.assertRaises(ValueError):
                    totals.add(bad_usage, 1.0)  # type: ignore[arg-type]

        for bad_duration in (True, "1.0", -0.1, float("nan"), float("inf")):
            with self.subTest(bad_duration=bad_duration):
                with self.assertRaises(ValueError):
                    totals.add({}, bad_duration)  # type: ignore[arg-type]

    def test_strip_code_fences(self) -> None:
        self.assertEqual(strip_code_fences('  {"a": 1}  '), '{"a": 1}')
        self.assertEqual(
            strip_code_fences('```json\n{"a": 1}\n```'),
            '{"a": 1}',
        )
        self.assertEqual(
            strip_code_fences('```\r\n[1, 2, 3]\r\n```'),
            "[1, 2, 3]",
        )
        self.assertEqual(
            strip_code_fences('```JSON\n{"code": "```hi```"}\n```'),
            '{"code": "```hi```"}',
        )
        self.assertEqual(strip_code_fences("```123```"), "123")
        self.assertEqual(strip_code_fences('```json {"a": 1} ```'), '{"a": 1}')
        self.assertEqual(strip_code_fences('  ```json\n{"a": 1}  '), '```json\n{"a": 1}')
        multi_block = '```json\n{"a": 1}\n```\n```json\n{"b": 2}\n```'
        self.assertEqual(strip_code_fences(multi_block), multi_block)

        with self.assertRaises(AgyClientError):
            strip_code_fences(123)  # type: ignore[arg-type]

    def test_extract_json_payload_valid_and_invalid(self) -> None:
        self.assertEqual(extract_json_payload('{"ok": true}'), {"ok": True})
        self.assertEqual(
            extract_json_payload('```json\n{"items": [1, 2]}\n```'),
            {"items": [1, 2]},
        )
        for bad in (
            "",
            "   ",
            "not json",
            'Here is JSON: {"a": 1}',
            "{unclosed",
            '{"x": NaN}',
            '{"x": Infinity}',
            '{"x": -Infinity}',
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(AgyClientError):
                    extract_json_payload(bad)

        with patch(
            "dataset_gen.agy_client.json.loads",
            side_effect=RecursionError("maximum recursion depth exceeded"),
        ):
            with self.assertRaises(AgyClientError):
                extract_json_payload('{"deep": true}')

    def test_build_agy_command_defaults_and_flags(self) -> None:
        cmd = build_agy_command("Hello world")
        self.assertEqual(cmd[0], "agy")
        self.assertIn("-p", cmd)
        self.assertEqual(cmd[cmd.index("-p") + 1], "Hello world")
        self.assertEqual(cmd[cmd.index("--model") + 1], DEFAULT_MODEL)
        self.assertEqual(cmd[cmd.index("--output-format") + 1], "json")
        self.assertEqual(cmd[cmd.index("--print-timeout") + 1], "120s")
        self.assertIn("--no-server", cmd)
        self.assertIn("--disable-slash-commands", cmd)
        self.assertNotIn("--effort", cmd)
        self.assertNotIn("--json-schema", cmd)
        self.assertNotIn("--add-dir", cmd)

    def test_build_agy_command_custom_options_and_fixed_point_timeouts(self) -> None:
        cmd = build_agy_command(
            "Generate row",
            agy_bin="/usr/local/bin/agy",
            model="gemini-4-flash",
            effort="medium",
            schema_path="/tmp/schema.json",
            add_dirs=["/tmp/dir1", Path("/tmp/dir2")],
            no_server=False,
            disable_slash_commands=False,
            timeout_seconds=1.5,
        )
        self.assertEqual(cmd[0], "/usr/local/bin/agy")
        self.assertEqual(cmd[cmd.index("--model") + 1], "gemini-4-flash")
        self.assertEqual(cmd[cmd.index("--effort") + 1], "medium")
        self.assertEqual(cmd[cmd.index("--json-schema") + 1], "/tmp/schema.json")
        self.assertEqual(cmd[cmd.index("--print-timeout") + 1], "1.5s")
        self.assertNotIn("--no-server", cmd)
        self.assertNotIn("--disable-slash-commands", cmd)
        add_dir_values = [
            cmd[i + 1] for i, token in enumerate(cmd) if token == "--add-dir"
        ]
        self.assertEqual(add_dir_values, ["/tmp/dir1", "/tmp/dir2"])

        small_cmd = build_agy_command("Ping", timeout_seconds=0.00001)
        self.assertEqual(small_cmd[small_cmd.index("--print-timeout") + 1], "0.00001s")

        large_cmd = build_agy_command("Ping", timeout_seconds=1000000.5)
        self.assertEqual(large_cmd[large_cmd.index("--print-timeout") + 1], "1000000.5s")

    def test_build_agy_command_validation(self) -> None:
        invalid_kwargs_list = [
            {"prompt": ""},
            {"prompt": "   "},
            {"prompt": "bad\x00prompt"},
            {"prompt": "hi", "agy_bin": ""},
            {"prompt": "hi", "agy_bin": "   "},
            {"prompt": "hi", "agy_bin": "agy\x00"},
            {"prompt": "hi", "model": ""},
            {"prompt": "hi", "model": "   "},
            {"prompt": "hi", "model": "gemini\x00"},
            {"prompt": "hi", "effort": ""},
            {"prompt": "hi", "effort": "   "},
            {"prompt": "hi", "effort": "high\x00"},
            {"prompt": "hi", "schema_path": ""},
            {"prompt": "hi", "schema_path": "   "},
            {"prompt": "hi", "schema_path": "bad\x00.json"},
            {"prompt": "hi", "add_dirs": [""]},
            {"prompt": "hi", "add_dirs": ["   "]},
            {"prompt": "hi", "add_dirs": ["/tmp/\x00dir"]},
            {"prompt": "hi", "add_dirs": "/tmp/dir"},
            {"prompt": "hi", "add_dirs": b"/tmp/dir"},
            {"prompt": "hi", "timeout_seconds": 0},
            {"prompt": "hi", "timeout_seconds": -5},
            {"prompt": "hi", "timeout_seconds": True},
            {"prompt": "hi", "timeout_seconds": float("nan")},
            {"prompt": "hi", "timeout_seconds": float("inf")},
            {"prompt": "hi", "timeout_seconds": 1e-12},
        ]
        for kwargs in invalid_kwargs_list:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    build_agy_command(**kwargs)  # type: ignore[arg-type]


class TestAgyClient(unittest.TestCase):
    def test_init_validation_and_usage_totals_alias(self) -> None:
        client = AgyClient()
        self.assertIs(client.usage_totals, client.usage)

        for kwargs in (
            {"agy_bin": ""},
            {"model": "   "},
            {"effort": ""},
            {"timeout_seconds": float("nan")},
            {"timeout_seconds": float("inf")},
            {"timeout_grace_seconds": -1},
            {"timeout_grace_seconds": True},
            {"timeout_grace_seconds": float("nan")},
            {"default_add_dirs": ["   "]},
            {"default_add_dirs": ["/tmp/bad\x00"]},
            {"default_add_dirs": "/tmp/dir"},
            {"default_add_dirs": b"/tmp/dir"},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    AgyClient(**kwargs)  # type: ignore[arg-type]

    def test_generate_json_without_schema(self) -> None:
        seen_cmds: list[list[str]] = []

        def ok_runner(cmd: list[str], timeout: float):
            seen_cmds.append(cmd)
            return SimpleNamespace(
                returncode=0,
                stdout=_make_envelope('{"answer": 42}'),
                stderr="",
            )

        client = AgyClient(runner=ok_runner)
        resp = client.generate_json("Answer", json_schema=None)
        self.assertEqual(resp.parsed_json, {"answer": 42})
        self.assertNotIn("--json-schema", seen_cmds[0])

    def test_generate_json_rejects_non_mapping_schema(self) -> None:
        client = AgyClient(runner=lambda cmd, timeout: None)
        with self.assertRaises(ValueError):
            client.generate_json("Hi", json_schema=["not", "mapping"])  # type: ignore[arg-type]

    def test_generate_json_success_with_fences_and_schema_cleanup(self) -> None:
        seen_cmds: list[list[str]] = []
        seen_timeouts: list[float] = []
        seen_schema_contents: list[dict] = []
        captured_schema_paths: list[str] = []

        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        }

        def fake_runner(cmd: list[str], timeout: float):
            seen_cmds.append(cmd)
            seen_timeouts.append(timeout)
            schema_idx = cmd.index("--json-schema")
            schema_path = cmd[schema_idx + 1]
            captured_schema_paths.append(schema_path)
            self.assertTrue(os.path.exists(schema_path))
            with open(schema_path, "r", encoding="utf-8") as fh:
                seen_schema_contents.append(json.load(fh))
            return SimpleNamespace(
                returncode=0,
                stdout=_make_envelope('```json\n{"name": "Neblii"}\n```'),
                stderr="",
            )

        client = AgyClient(
            model="gemini-4-neon-high",
            effort="high",
            timeout_seconds=90,
            runner=fake_runner,
        )
        resp = client.generate_json(
            "Return name",
            json_schema=schema,
            add_dirs=["/tmp/workspace"],
        )

        self.assertIsInstance(resp, AgyResponse)
        self.assertEqual(resp.status, "SUCCESS")
        self.assertEqual(resp.parsed_json, {"name": "Neblii"})
        self.assertEqual(resp.conversation_id, "conv-123")
        self.assertAlmostEqual(resp.duration_seconds, 1.25)
        self.assertEqual(resp.num_turns, 1)
        self.assertEqual(resp.usage["total_tokens"], 180)
        self.assertEqual(resp.raw_envelope["status"], "SUCCESS")

        self.assertEqual(len(seen_cmds), 1)
        self.assertEqual(seen_timeouts, [90 + DEFAULT_TIMEOUT_GRACE_SECONDS])
        self.assertEqual(seen_schema_contents, [schema])
        self.assertIn("--add-dir", seen_cmds[0])
        self.assertFalse(os.path.exists(captured_schema_paths[0]))

        self.assertEqual(client.usage.calls, 1)
        self.assertEqual(client.usage.failures, 0)
        self.assertEqual(client.usage.total_tokens, 180)

    def test_generate_json_cleans_schema_on_failure_and_invalid_dump(self) -> None:
        captured_paths: list[str] = []

        def failing_runner(cmd: list[str], timeout: float):
            schema_path = cmd[cmd.index("--json-schema") + 1]
            captured_paths.append(schema_path)
            self.assertTrue(os.path.exists(schema_path))
            return SimpleNamespace(returncode=1, stdout="", stderr="boom")

        client = AgyClient(runner=failing_runner)
        with self.assertRaises(AgyClientError):
            client.generate_json(
                "Fail",
                json_schema={"type": "object"},
                max_retries=1,
            )

        self.assertEqual(len(captured_paths), 2)
        for path in captured_paths:
            self.assertFalse(os.path.exists(path))
        self.assertEqual(client.usage.calls, 0)
        self.assertEqual(client.usage.failures, 2)

        for bad_schema, expected_exc in (
            ({"bad": object()}, TypeError),
            ({"bad": float("nan")}, ValueError),
            ({"bad": float("inf")}, ValueError),
        ):
            with self.subTest(expected_exc=expected_exc.__name__):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    created_paths: list[Path] = []
                    real_ntf = tempfile.NamedTemporaryFile

                    def tracking_ntf(*args, **kwargs):
                        kwargs["dir"] = tmp_dir
                        fh = real_ntf(*args, **kwargs)
                        created_paths.append(Path(fh.name))
                        return fh

                    with patch(
                        "dataset_gen.agy_client.tempfile.NamedTemporaryFile",
                        side_effect=tracking_ntf,
                    ):
                        with self.assertRaises(expected_exc):
                            client.generate_json("Bad schema", json_schema=bad_schema)

                    self.assertEqual(len(created_paths), 1)
                    self.assertFalse(created_paths[0].exists())

    def test_generate_json_retries_transient_errors_and_accounts_burned_usage(self) -> None:
        responses = [
            SimpleNamespace(
                returncode=0,
                stdout=_make_envelope(
                    "not json",
                    duration_seconds=1.5,
                    usage={"input_tokens": 50, "total_tokens": 60},
                ),
                stderr="",
            ),
            SimpleNamespace(
                returncode=0,
                stdout=_make_envelope(
                    '{"ok": true}',
                    duration_seconds=2.0,
                    usage={"input_tokens": 100, "total_tokens": 120},
                ),
                stderr="",
            ),
        ]

        def flaky_runner(cmd: list[str], timeout: float):
            return responses.pop(0)

        client = AgyClient(runner=flaky_runner)
        resp = client.generate_json("Retry please", max_retries=1)

        self.assertEqual(resp.parsed_json, {"ok": True})
        self.assertEqual(client.usage.calls, 1)
        self.assertEqual(client.usage.failures, 1)
        self.assertEqual(client.usage.input_tokens, 150)
        self.assertEqual(client.usage.total_tokens, 180)
        self.assertAlmostEqual(client.usage.duration_seconds, 3.5)

    def test_non_transient_errors_do_not_retry(self) -> None:
        for exc in (FileNotFoundError("agy missing"), PermissionError("denied")):
            with self.subTest(exc=type(exc).__name__):
                calls = 0

                def perm_fail_runner(cmd: list[str], timeout: float, err=exc):
                    nonlocal calls
                    calls += 1
                    raise err

                client = AgyClient(runner=perm_fail_runner)
                with self.assertRaises(AgyClientError) as ctx:
                    client.generate_text("Hi", max_retries=3)
                self.assertFalse(ctx.exception.retryable)
                self.assertEqual(calls, 1)
                self.assertEqual(client.usage.failures, 1)

        exit_127_calls = 0

        def exit_127_runner(cmd: list[str], timeout: float):
            nonlocal exit_127_calls
            exit_127_calls += 1
            return SimpleNamespace(returncode=127, stdout="command not found", stderr="")

        client_127 = AgyClient(runner=exit_127_runner)
        with self.assertRaises(AgyClientError) as ctx:
            client_127.generate_text("Hi", max_retries=3)
        self.assertIn("command not found", str(ctx.exception))
        self.assertEqual(exit_127_calls, 1)

        exit_126_calls = 0

        def exit_126_runner(cmd: list[str], timeout: float):
            nonlocal exit_126_calls
            exit_126_calls += 1
            return SimpleNamespace(returncode=126, stdout="", stderr="not executable")

        client_126 = AgyClient(runner=exit_126_runner)
        with self.assertRaises(AgyClientError) as ctx:
            client_126.generate_text("Hi", max_retries=3)
        self.assertFalse(ctx.exception.retryable)
        self.assertEqual(exit_126_calls, 1)

    def test_generate_json_error_cases(self) -> None:
        cases = [
            (
                "non_zero_exit_stderr",
                SimpleNamespace(returncode=1, stdout="", stderr="cli failed"),
            ),
            (
                "non_zero_exit_stdout_fallback",
                SimpleNamespace(returncode=1, stdout="stdout failure detail", stderr=""),
            ),
            (
                "invalid_outer_json",
                SimpleNamespace(returncode=0, stdout="not-json", stderr=""),
            ),
            (
                "outer_json_nan_constant",
                SimpleNamespace(
                    returncode=0,
                    stdout='{"status":"SUCCESS","response":"{}","duration_seconds":NaN}',
                    stderr="",
                ),
            ),
            (
                "outer_json_infinity_constant",
                SimpleNamespace(
                    returncode=0,
                    stdout='{"status":"SUCCESS","response":"{}","duration_seconds":Infinity}',
                    stderr="",
                ),
            ),
            (
                "non_object_outer_json",
                SimpleNamespace(returncode=0, stdout="[1, 2, 3]", stderr=""),
            ),
            (
                "missing_response_field",
                SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({"status": "SUCCESS"}),
                    stderr="",
                ),
            ),
            (
                "non_string_response_field",
                SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({"status": "SUCCESS", "response": 123}),
                    stderr="",
                ),
            ),
            (
                "non_success_status",
                SimpleNamespace(
                    returncode=0,
                    stdout=_make_envelope("error happened", status="ERROR"),
                    stderr="",
                ),
            ),
            (
                "invalid_inner_json",
                SimpleNamespace(
                    returncode=0,
                    stdout=_make_envelope("not valid inner json"),
                    stderr="",
                ),
            ),
            (
                "inner_json_nan",
                SimpleNamespace(
                    returncode=0,
                    stdout=_make_envelope('{"value": NaN}'),
                    stderr="",
                ),
            ),
            (
                "malformed_num_turns_str",
                SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps(
                        {"status": "SUCCESS", "response": "{}", "num_turns": "bad"}
                    ),
                    stderr="",
                ),
            ),
            (
                "malformed_num_turns_negative",
                SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps(
                        {"status": "SUCCESS", "response": "{}", "num_turns": -1}
                    ),
                    stderr="",
                ),
            ),
            (
                "malformed_num_turns_bool",
                SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps(
                        {"status": "SUCCESS", "response": "{}", "num_turns": True}
                    ),
                    stderr="",
                ),
            ),
            (
                "malformed_usage_token_str",
                SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps(
                        {
                            "status": "SUCCESS",
                            "response": "{}",
                            "usage": {"input_tokens": "abc"},
                        }
                    ),
                    stderr="",
                ),
            ),
            (
                "malformed_usage_token_negative",
                SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps(
                        {
                            "status": "SUCCESS",
                            "response": "{}",
                            "usage": {"output_tokens": -5},
                        }
                    ),
                    stderr="",
                ),
            ),
            (
                "malformed_usage_token_bool",
                SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps(
                        {
                            "status": "SUCCESS",
                            "response": "{}",
                            "usage": {"total_tokens": False},
                        }
                    ),
                    stderr="",
                ),
            ),
        ]

        for name, fake_proc in cases:
            with self.subTest(case=name):
                client = AgyClient(runner=lambda cmd, timeout, p=fake_proc: p)
                with self.assertRaises(AgyClientError) as ctx:
                    client.generate_json("Test", max_retries=0)
                if name == "non_zero_exit_stdout_fallback":
                    self.assertIn("stdout failure detail", str(ctx.exception))
                self.assertEqual(client.usage.failures, 1)
                self.assertEqual(client.usage.calls, 0)

    def test_duration_and_non_mapping_usage_fallbacks(self) -> None:
        for bad_duration in (None, True, "fast", -1.5):
            with self.subTest(bad_duration=bad_duration):
                envelope = json.dumps(
                    {
                        "status": "SUCCESS",
                        "response": "plain",
                        "duration_seconds": bad_duration,
                        "usage": ["unexpected", "list"],
                    }
                )
                with patch(
                    "dataset_gen.agy_client.time.monotonic",
                    side_effect=[10.0, 10.42],
                ):
                    client = AgyClient(
                        runner=lambda cmd, timeout, out=envelope: SimpleNamespace(
                            returncode=0, stdout=out, stderr=""
                        )
                    )
                    resp = client.generate_text("Hi")

                self.assertAlmostEqual(resp.duration_seconds, 0.42)
                self.assertEqual(resp.usage, {})
                self.assertAlmostEqual(client.usage.duration_seconds, 0.42)
                self.assertEqual(client.usage.total_tokens, 0)

    def test_generate_json_handles_runner_timeout_exception(self) -> None:
        def timeout_runner(cmd: list[str], timeout: float):
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)

        client = AgyClient(timeout_seconds=10, runner=timeout_runner)
        with patch("dataset_gen.agy_client.time.monotonic", side_effect=[1.0, 2.5, 3.0, 4.25]):
            with self.assertRaises(AgyClientError):
                client.generate_json("Timeout", max_retries=1)
        self.assertEqual(client.usage.failures, 2)
        self.assertAlmostEqual(client.usage.duration_seconds, 2.75)

    def test_failure_duration_recorded_on_non_zero_exit(self) -> None:
        client = AgyClient(
            runner=lambda cmd, timeout: SimpleNamespace(returncode=1, stdout="", stderr="")
        )
        with patch("dataset_gen.agy_client.time.monotonic", side_effect=[5.0, 5.75]):
            with self.assertRaises(AgyClientError) as ctx:
                client.generate_text("Fail", max_retries=0)
        self.assertIn("no output", str(ctx.exception))
        self.assertAlmostEqual(client.usage.duration_seconds, 0.75)

    def test_generate_json_accepts_single_use_add_dirs_iterable(self) -> None:
        seen_cmds: list[list[str]] = []

        def ok_runner(cmd: list[str], timeout: float):
            seen_cmds.append(cmd)
            return SimpleNamespace(returncode=0, stdout=_make_envelope('{"ok": true}'), stderr="")

        client = AgyClient(runner=ok_runner)
        with self.assertRaises(ValueError):
            client.generate_json("Hi", add_dirs="/tmp/bare")  # type: ignore[arg-type]
        client.generate_json("Hi", add_dirs=(p for p in ["/tmp/one", "/tmp/two"]))
        add_dir_values = [seen_cmds[0][i + 1] for i, tok in enumerate(seen_cmds[0]) if tok == "--add-dir"]
        self.assertEqual(add_dir_values, ["/tmp/one", "/tmp/two"])

    def test_generate_text_success_and_usage(self) -> None:
        def text_runner(cmd: list[str], timeout: float):
            self.assertNotIn("--json-schema", cmd)
            return SimpleNamespace(
                returncode=0,
                stdout=_make_envelope("Plain text reply", duration_seconds=0.75),
                stderr="",
            )

        client = AgyClient(runner=text_runner)
        resp = client.generate_text("Say hi", add_dirs=["/tmp/a"])

        self.assertEqual(resp.text, "Plain text reply")
        self.assertIsNone(resp.parsed_json)
        self.assertEqual(resp.status, "SUCCESS")
        self.assertEqual(client.usage.calls, 1)
        self.assertAlmostEqual(client.usage.duration_seconds, 0.75)

    def test_default_runner_uses_subprocess_run(self) -> None:
        fake_completed = SimpleNamespace(
            returncode=0,
            stdout=_make_envelope("Hello from subprocess"),
            stderr="",
        )
        with patch("dataset_gen.agy_client.subprocess.run", return_value=fake_completed) as mock_run:
            client = AgyClient(timeout_seconds=30, timeout_grace_seconds=0)
            resp = client.generate_text("Ping")

        self.assertEqual(resp.text, "Hello from subprocess")
        mock_run.assert_called_once()
        _, kwargs = mock_run.call_args
        self.assertIs(kwargs["stdin"], subprocess.DEVNULL)
        self.assertTrue(kwargs["capture_output"])
        self.assertTrue(kwargs["text"])
        self.assertEqual(kwargs["encoding"], "utf-8")
        self.assertEqual(kwargs["errors"], "replace")
        self.assertFalse(kwargs["check"])
        self.assertEqual(kwargs["timeout"], 30)

    def test_list_models_parses_ids_and_skips_spinners_cr_and_prose(self) -> None:
        raw_stdout = (
            "Fetching available models...\n"
            "Available models:\n"
            "No models found\n"
            "no models found\n"
            "v1.2.3 available\n"
            "2026-12-27 error\n"
            "done\n"
            "gemini-4-old\r\x1b[Kgemini-4-new   Gemini 4 New\n"
            "\r⠋ Loading models...\r\x1b[K"
            "gemini-4-neon-high   Gemini 4 Neon (High)\n"
            "\r⠙ Fetching...\n"
            "gemini-4-flash\tGemini 4 Flash\r\n"
            "   \n"
            "gemini-4-pro\n"
        )
        seen_cmds: list[list[str]] = []

        def models_runner(cmd: list[str], timeout: float):
            seen_cmds.append(cmd)
            return SimpleNamespace(returncode=0, stdout=raw_stdout, stderr="")

        client = AgyClient(agy_bin="/opt/bin/agy", runner=models_runner)
        models = client.list_models()

        self.assertEqual(seen_cmds, [["/opt/bin/agy", "models"]])
        self.assertEqual(
            models,
            [
                "gemini-4-new",
                "gemini-4-neon-high",
                "gemini-4-flash",
                "gemini-4-pro",
            ],
        )

    def test_list_models_error_and_exceptions_raise_agy_client_error(self) -> None:
        client = AgyClient(
            runner=lambda cmd, timeout: SimpleNamespace(
                returncode=1, stdout="stdout err", stderr=""
            )
        )
        with self.assertRaises(AgyClientError) as ctx:
            client.list_models()
        self.assertIn("stdout err", str(ctx.exception))

        for code in (126, 127):
            with self.subTest(code=code):
                empty_client = AgyClient(
                    runner=lambda cmd, timeout, c=code: SimpleNamespace(
                        returncode=c, stdout="", stderr=""
                    )
                )
                with self.assertRaises(AgyClientError) as ctx:
                    empty_client.list_models()
                self.assertFalse(ctx.exception.retryable)
                self.assertIn("no output", str(ctx.exception))

        for exc in (
            OSError("not found"),
            FileNotFoundError("no binary"),
            PermissionError("denied"),
            UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad"),
            subprocess.TimeoutExpired(cmd=["agy", "models"], timeout=5),
        ):
            with self.subTest(exc=type(exc).__name__):
                def raising_runner(cmd: list[str], timeout: float, err=exc):
                    raise err

                err_client = AgyClient(runner=raising_runner)
                with self.assertRaises(AgyClientError):
                    err_client.list_models()

    def test_default_add_dirs_and_invalid_max_retries(self) -> None:
        seen_cmds: list[list[str]] = []

        def ok_runner(cmd: list[str], timeout: float):
            seen_cmds.append(cmd)
            return SimpleNamespace(
                returncode=0,
                stdout=_make_envelope("ok"),
                stderr="",
            )

        client = AgyClient(default_add_dirs=["/tmp/base"], runner=ok_runner)
        for bad_retries in (-1, 1.5, True, False):
            with self.subTest(bad_retries=bad_retries):
                with self.assertRaises(ValueError):
                    client.generate_text("Hi", max_retries=bad_retries)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    client.generate_json(
                        "Hi",
                        json_schema={"type": "object"},
                        max_retries=bad_retries,  # type: ignore[arg-type]
                    )

        client.generate_text("Hi", add_dirs=["/tmp/extra"])
        add_dir_values = [
            seen_cmds[0][i + 1]
            for i, tok in enumerate(seen_cmds[0])
            if tok == "--add-dir"
        ]
        self.assertEqual(add_dir_values, ["/tmp/base", "/tmp/extra"])


if __name__ == "__main__":
    unittest.main()
