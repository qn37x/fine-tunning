"""Unit tests for dataset_gen.cli and python3 -m dataset_gen (TDD)."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from dataset_gen.contracts import TOOL_SPECS
from tests.test_generator import FakeAgyClient, _make_text_candidate


class TestCLI(unittest.TestCase):
    def test_python_m_dataset_gen_help(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "dataset_gen", "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("generate", proc.stdout)
        self.assertIn("generate-media", proc.stdout)
        self.assertIn("validate", proc.stdout)
        self.assertIn("export", proc.stdout)
        self.assertIn("merge", proc.stdout)
        self.assertIn("models", proc.stdout)

    def test_cli_generate_dry_run_and_test_guard(self) -> None:
        from dataset_gen.cli import main

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "gen"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(
                    [
                        "generate",
                        "--dry-run",
                        "--brand",
                        "neblii",
                        "--scenario",
                        "out_of_scope_no_tool",
                        "--count",
                        "2",
                        "--lang",
                        "es",
                        "--split",
                        "train",
                        "--output-dir",
                        str(out_dir),
                        "--corpus-dir",
                        tmpdir,
                    ]
                )
            self.assertEqual(rc, 0)
            raw_out = buf.getvalue()
            self.assertIn("—", raw_out)
            self.assertNotIn("\\u2014", raw_out)
            payload = json.loads(raw_out)
            self.assertTrue(payload["dry_run"])
            self.assertEqual(payload["brand"], "neblii")

            err = io.StringIO()
            with redirect_stderr(err):
                rc_test = main(
                    [
                        "generate",
                        "--dry-run",
                        "--scenario",
                        "out_of_scope_no_tool",
                        "--split",
                        "test",
                        "--output-dir",
                        str(out_dir),
                        "--corpus-dir",
                        tmpdir,
                    ]
                )
            self.assertNotEqual(rc_test, 0)

    def test_cli_validate_export_merge_and_models(self) -> None:
        from dataset_gen.cli import main

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            corpus = root / "corpus"
            corpus.mkdir()
            out_dir = root / "gen"

            rec = _make_text_candidate(
                user_text="What is 2 + 2?",
                assistant_text="2 + 2 equals 4. Let me know if you want to schedule any study blocks.",
                brand="livii",
            )
            rec["tools"] = copy.deepcopy(TOOL_SPECS)
            fake_client = FakeAgyClient(responses=[{"records": [rec]}])

            # Live generate with fake client factory
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_gen = main(
                    [
                        "generate",
                        "--scenario",
                        "out_of_scope_no_tool",
                        "--count",
                        "1",
                        "--lang",
                        "en",
                        "--brand",
                        "livii",
                        "--output-dir",
                        str(out_dir),
                        "--corpus-dir",
                        str(corpus),
                    ],
                    client_factory=lambda **kwargs: fake_client,
                )
            self.assertEqual(rc_gen, 0)
            gen_jsonl = out_dir / "text_examples.jsonl"
            self.assertTrue(gen_jsonl.exists())

            # Validate
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_val = main(["validate", "--input", str(gen_jsonl), "--brand", "livii"])
            self.assertEqual(rc_val, 0)

            # Export
            exported_path = root / "exported.jsonl"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_exp = main(
                    [
                        "export",
                        "--input",
                        str(gen_jsonl),
                        "--output",
                        str(exported_path),
                        "--arguments-format",
                        "json_string",
                    ]
                )
            self.assertEqual(rc_exp, 0)
            self.assertTrue(exported_path.exists())

            # Merge dry-run then --apply
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_merge_dry = main(["merge", "--input", str(gen_jsonl), "--target-dir", str(corpus)])
            self.assertEqual(rc_merge_dry, 0)
            self.assertFalse((corpus / "train_clean.jsonl").exists())

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_merge_apply = main(
                    ["merge", "--input", str(gen_jsonl), "--target-dir", str(corpus), "--apply"]
                )
            self.assertEqual(rc_merge_apply, 0)
            self.assertTrue((corpus / "train_clean.jsonl").exists())

            # Models
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_models = main(["models"], client_factory=lambda **kwargs: fake_client)
            self.assertEqual(rc_models, 0)
            self.assertIn("gemini-4-neon-high", buf.getvalue())

    def test_cli_generate_media_dry_run(self) -> None:
        from dataset_gen.cli import main

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "gen"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(
                    [
                        "generate-media",
                        "--dry-run",
                        "--synthetic-count",
                        "2",
                        "--batch-demo-count",
                        "1",
                        "--lang",
                        "es",
                        "--output-dir",
                        str(out_dir),
                        "--corpus-dir",
                        tmpdir,
                    ]
                )
            self.assertEqual(rc, 0)
            raw_media_out = buf.getvalue()
            self.assertIn("—", raw_media_out)
            self.assertNotIn("\\u2014", raw_media_out)
            report = json.loads(raw_media_out)
            self.assertTrue(report["dry_run"])
            self.assertTrue((out_dir / "media_run_report.json").exists())

    def test_cli_required_arguments_and_subcommand_enforced(self) -> None:
        from dataset_gen.cli import main

        required_cases = [
            [],
            ["generate"],
            ["validate"],
            ["export", "--output", "out.jsonl"],
            ["export", "--input", "in.jsonl"],
            ["merge"],
        ]
        for argv in required_cases:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                main(argv)
            self.assertNotEqual(ctx.exception.code, 0, f"Expected SystemExit!=0 for {argv!r}")

    def test_cli_error_exit_codes(self) -> None:
        from dataset_gen.agy_client import AgyClientError
        from dataset_gen.cli import main

        class FailingClient:
            def list_models(self) -> list[str]:
                raise AgyClientError("agy missing")

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_jsonl = Path(tmpdir) / "bad.jsonl"
            bad_jsonl.write_text('{"messages": []}\n', encoding="utf-8")

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_val = main(["validate", "--input", str(bad_jsonl)])
            self.assertNotEqual(rc_val, 0)

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_mrg = main(["merge", "--input", str(bad_jsonl), "--target-dir", tmpdir])
            self.assertNotEqual(rc_mrg, 0)

            with redirect_stderr(io.StringIO()):
                rc_mod = main(["models"], client_factory=lambda **kwargs: FailingClient())
            self.assertNotEqual(rc_mod, 0)

    def test_cli_multi_file_validate_cross_dup_no_unwrap_backup_and_forwarding(self) -> None:
        from dataset_gen.cli import main

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            corpus = root / "corpus"
            corpus.mkdir()

            r1 = _make_text_candidate(user_text="Organize desk tomorrow", assistant_text="Scheduled desk cleanup.")
            r1["tools"] = copy.deepcopy(TOOL_SPECS)
            r2 = _make_text_candidate(user_text="Call mom at noon", assistant_text="Added call mom reminder.")
            r2["tools"] = copy.deepcopy(TOOL_SPECS)

            (corpus / "train_clean.jsonl").write_text(
                json.dumps({"messages": r1["messages"], "tools": r1["tools"]}) + "\n", encoding="utf-8"
            )
            f_a = root / "a.jsonl"
            f_b = root / "b.jsonl"
            wrapped_a = {
                "synthetic_id": "CLI-1",
                "target_split": "train",
                "behavior_tag": "out_of_scope_no_tool",
                "language": "en-US",
                "provenance": "seed",
                "record": {"messages": r2["messages"], "tools": r2["tools"]},
            }
            f_a.write_text(json.dumps(wrapped_a) + "\n", encoding="utf-8")
            f_b.write_text(json.dumps(wrapped_a) + "\n", encoding="utf-8")

            # Validating train_clean.jsonl with --corpus-dir does not self-collide
            buf_self = io.StringIO()
            with redirect_stdout(buf_self):
                rc_self = main(
                    ["validate", "--input", str(corpus / "train_clean.jsonl"), "--corpus-dir", str(corpus)]
                )
            self.assertEqual(rc_self, 0)

            # Multi-file validate catches cross-file duplicate between f_a and f_b
            buf_multi = io.StringIO()
            with redirect_stdout(buf_multi):
                rc_multi = main(["validate", "--input", str(f_a), str(f_b)])
            self.assertNotEqual(rc_multi, 0)
            multi_payload = json.loads(buf_multi.getvalue())
            self.assertFalse(multi_payload["ok"])

            # export --no-unwrap preserves wrapper
            exp_wrapped = root / "exp_wrapped.jsonl"
            with redirect_stdout(io.StringIO()):
                rc_nowrap = main(
                    ["export", "--input", str(f_a), "--output", str(exp_wrapped), "--no-unwrap"]
                )
            self.assertEqual(rc_nowrap, 0)
            self.assertIn("record", json.loads(exp_wrapped.read_text(encoding="utf-8").splitlines()[0]))

            # merge --backup-dir --allow-test --apply
            test_row = copy.deepcopy(wrapped_a)
            test_row["target_split"] = "test"
            test_file = root / "test_row.jsonl"
            test_file.write_text(json.dumps(test_row) + "\n", encoding="utf-8")
            bkp = root / "cli_backups"
            buf_mrg = io.StringIO()
            with redirect_stdout(buf_mrg):
                rc_mrg = main(
                    [
                        "merge",
                        "--input",
                        str(test_file),
                        "--target-dir",
                        str(corpus),
                        "--backup-dir",
                        str(bkp),
                        "--allow-test",
                        "--apply",
                    ]
                )
            self.assertEqual(rc_mrg, 0)
            mrg_rep = json.loads(buf_mrg.getvalue())
            self.assertTrue(Path(mrg_rep["backup_dir"]).is_relative_to(bkp))

            # Argument forwarding & validation before make_client on invalid split
            seen_kwargs: list[dict] = []

            def recording_factory(**kwargs):
                seen_kwargs.append(kwargs)
                return FakeAgyClient(responses=[{"records": [r2]}])

            with redirect_stderr(io.StringIO()):
                rc_early_fail = main(
                    [
                        "generate",
                        "--scenario",
                        "out_of_scope_no_tool",
                        "--split",
                        "test",
                        "--output-dir",
                        str(root / "g_early"),
                    ],
                    client_factory=recording_factory,
                )
            self.assertNotEqual(rc_early_fail, 0)
            self.assertEqual(seen_kwargs, [])

            r3 = _make_text_candidate(user_text="Water balcony plants", assistant_text="Scheduled plant care.")
            with redirect_stdout(io.StringIO()):
                rc_fwd = main(
                    [
                        "generate",
                        "--scenario",
                        "out_of_scope_no_tool",
                        "--count",
                        "1",
                        "--lang",
                        "en",
                        "--model",
                        "gemini-4-flash",
                        "--effort",
                        "high",
                        "--timeout-seconds",
                        "45",
                        "--output-dir",
                        str(root / "g_fwd"),
                        "--corpus-dir",
                        str(corpus),
                    ],
                    client_factory=lambda **kw: (seen_kwargs.append(kw) or FakeAgyClient(responses=[{"records": [r3]}])),
                )
            self.assertEqual(rc_fwd, 0)
            self.assertEqual(seen_kwargs[0]["model"], "gemini-4-flash")
            self.assertEqual(seen_kwargs[0]["effort"], "high")
            self.assertEqual(seen_kwargs[0]["timeout_seconds"], 45.0)

            # --count 0 pre-client guard
            with redirect_stderr(io.StringIO()):
                rc_cnt0 = main(
                    ["generate", "--scenario", "out_of_scope_no_tool", "--count", "0"],
                    client_factory=recording_factory,
                )
            self.assertNotEqual(rc_cnt0, 0)
            self.assertEqual(len(seen_kwargs), 1)

            # Live generate-media via CLI with --max-retries & validate --allow-media --media-root --brand
            media_dir = root / "cli_media"
            media_dir.mkdir()
            from dataset_gen.media import generate_synthetic_image
            generate_synthetic_image(media_dir / "note.png", scene_type="sticky_note", title="Note", items=["Buy tea"], language="en", rasterizer="fallback")
            live_media_out = root / "cli_media_out"
            real_cand = {
                "records": [
                    {
                        "scenario_tag": "media_single_photo",
                        "persona": "companion",
                        "device_language": "English",
                        "user_language": "English",
                        "images": ["media_images/real/note.png"],
                        "messages": [
                            {"role": "system", "content": r2["messages"][0]["content"]},
                            {"role": "user", "content": "Extract note tasks."},
                            {"role": "assistant", "content": "Added Buy tea to your tasks."},
                        ],
                    }
                ]
            }
            media_client = FakeAgyClient(responses=[real_cand])
            with redirect_stdout(io.StringIO()):
                rc_gm = main(
                    [
                        "generate-media",
                        "--media-dir",
                        str(media_dir),
                        "--synthetic-count",
                        "0",
                        "--batch-demo-count",
                        "0",
                        "--lang",
                        "en",
                        "--brand",
                        "livii",
                        "--max-retries",
                        "2",
                        "--output-dir",
                        str(live_media_out),
                        "--corpus-dir",
                        str(corpus),
                    ],
                    client_factory=lambda **kw: media_client,
                )
            self.assertEqual(rc_gm, 0)
            self.assertEqual(media_client.calls[0]["max_retries"], 2)

            with redirect_stdout(io.StringIO()):
                rc_val_med = main(
                    [
                        "validate",
                        "--input",
                        str(live_media_out / "media_examples.jsonl"),
                        "--allow-media",
                        "--media-root",
                        str(live_media_out),
                        "--brand",
                        "livii",
                    ]
                )
            self.assertEqual(rc_val_med, 0)

            # merge --corpus-dir alias & models --agy-bin --timeout-seconds forwarding
            with redirect_stdout(io.StringIO()):
                rc_mrg_alias = main(
                    ["merge", "--input", str(live_media_out / "media_examples.jsonl"), "--corpus-dir", str(corpus)]
                )
            self.assertEqual(rc_mrg_alias, 0)

            mod_kwargs: list[dict] = []
            with redirect_stdout(io.StringIO()):
                rc_mod_opts = main(
                    ["models", "--agy-bin", "/usr/bin/agy", "--timeout-seconds", "12"],
                    client_factory=lambda **kw: (mod_kwargs.append(kw) or FakeAgyClient()),
                )
            self.assertEqual(rc_mod_opts, 0)
            self.assertEqual(mod_kwargs[0]["agy_bin"], "/usr/bin/agy")
            self.assertEqual(mod_kwargs[0]["timeout_seconds"], 12.0)


if __name__ == "__main__":
    unittest.main()
