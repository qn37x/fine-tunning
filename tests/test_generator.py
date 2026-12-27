"""Unit tests for dataset_gen.generator (TDD)."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import tempfile
import unittest

from dataset_gen.agy_client import AgyClientError, AgyResponse, UsageTotals
from dataset_gen.contracts import (
    BATCH_VISION_SYSTEM_PROMPT,
    GAP_SCENARIOS,
    MODEL_PROFILE,
    TOOL_SPECS,
    WORKSPACE_OPS,
    get_system_prompt,
)
from dataset_gen.media import MediaAsset, generate_synthetic_image
from dataset_gen.validator import validate_jsonl_file, validate_record


def _make_text_candidate(
    *,
    user_text: str,
    assistant_text: str,
    brand: str = "livii",
    persona: str = "companion",
    device_language: str = "English",
    user_language: str = "English",
    scenario_tag: str = "out_of_scope_no_tool",
    tool_calls: list[dict] | None = None,
    tool_response: str | None = None,
) -> dict:
    messages: list[dict] = [
        {"role": "system", "content": get_system_prompt(persona, device_language, brand=brand)},
        {"role": "user", "content": user_text},
    ]
    if tool_calls:
        messages.append({"role": "assistant", "tool_calls": tool_calls})
        tc = tool_calls[0]
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tc["id"],
                "name": tc["function"]["name"],
                "content": tool_response or json.dumps({"status": "ok"}),
            }
        )
    messages.append({"role": "assistant", "content": assistant_text})
    return {
        "scenario_tag": scenario_tag,
        "persona": persona,
        "device_language": device_language,
        "user_language": user_language,
        "messages": messages,
    }


class FakeAgyClient:
    """Deterministic fake AgyClient recording prompts, schemas, and add_dirs."""

    def __init__(
        self,
        responses: list[dict] | None = None,
        *,
        models: list[str] | None = None,
    ) -> None:
        self.responses = list(responses or [])
        self.models = list(models or ["gemini-4-neon-high", "gemini-4-flash"])
        self.calls: list[dict] = []
        self.usage = UsageTotals()

    def generate_json(
        self,
        prompt: str,
        *,
        json_schema=None,
        add_dirs=(),
        max_retries: int = 1,
    ) -> AgyResponse:
        self.calls.append(
            {
                "prompt": prompt,
                "json_schema": json_schema,
                "add_dirs": list(add_dirs),
                "max_retries": max_retries,
            }
        )
        if not self.responses:
            raise AgyClientError("No fake responses left", retryable=False)
        payload = self.responses.pop(0)
        usage = {"input_tokens": 120, "output_tokens": 80, "total_tokens": 200}
        self.usage.add(usage, 0.25)
        return AgyResponse(
            status="SUCCESS",
            text=json.dumps(payload),
            parsed_json=payload,
            conversation_id="conv-fake-1",
            duration_seconds=0.25,
            num_turns=1,
            usage=usage,
            raw_envelope={"status": "SUCCESS"},
        )

    def list_models(self) -> list[str]:
        return list(self.models)


class TestPromptBuilders(unittest.TestCase):
    def test_build_text_generation_prompt_embeds_contracts_and_guards(self) -> None:
        from dataset_gen.generator import build_text_generation_prompt

        prompt = build_text_generation_prompt(
            scenario="ws_rare_ops",
            count=4,
            language="both",
            brand="livii",
            persona="companion",
            existing_examples_note="Avoid overlapping with invoice merge examples.",
        )
        # System prompts for both English and Spanish
        self.assertIn(get_system_prompt("companion", "English", brand="livii"), prompt)
        self.assertIn(get_system_prompt("companion", "Spanish", brand="livii"), prompt)
        # All 6 tool specs and required args
        for spec in TOOL_SPECS:
            self.assertIn(spec["function"]["name"], prompt)
        self.assertIn("operations_json", prompt)
        self.assertIn("tasksJSON", prompt)
        # All 13 workspace ops
        for op_name in WORKSPACE_OPS:
            self.assertIn(op_name, prompt)
        # Scenario objective, note, anti-collision, brand rules
        self.assertIn(GAP_SCENARIOS["ws_rare_ops"]["target_gap_notes"], prompt)
        self.assertIn("Avoid overlapping with invoice merge examples.", prompt)
        self.assertIn("Neblii", prompt)  # Brand exclusion / rule mention
        self.assertIn("porfa organiza organizar", prompt.lower())

    def test_build_text_generation_prompt_validates_inputs(self) -> None:
        from dataset_gen.generator import build_text_generation_prompt

        with self.assertRaises(ValueError):
            build_text_generation_prompt(
                scenario="unknown_scenario",
                count=2,
                language="en",
                brand="livii",
                persona="companion",
            )
        with self.assertRaises(ValueError):
            build_text_generation_prompt(
                scenario="ws_rare_ops",
                count=0,
                language="en",
                brand="livii",
                persona="companion",
            )
        with self.assertRaises(ValueError):
            build_text_generation_prompt(
                scenario="ws_rare_ops",
                count=2,
                language="fr",
                brand="livii",
                persona="companion",
            )

    def test_build_media_generation_prompt_direct_and_map_reduce(self) -> None:
        from dataset_gen.generator import build_media_generation_prompt

        assets_2 = [
            MediaAsset(
                filename="a.png",
                relative_path="media_images/synthetic/a.png",
                abs_path="/tmp/a.png",
                source_kind="synthetic",
                scene_type="sticky_note",
                language="en",
                description="Sticky note",
                expected_items=["Buy milk"],
                width=512,
                height=512,
            ),
            MediaAsset(
                filename="b.png",
                relative_path="media_images/synthetic/b.png",
                abs_path="/tmp/b.png",
                source_kind="synthetic",
                scene_type="errand_receipt",
                language="en",
                description="Receipt",
                expected_items=["Pick up parcel"],
                width=512,
                height=512,
            ),
        ]
        direct_prompt = build_media_generation_prompt(
            assets=assets_2,
            language="en",
            brand="livii",
            persona="companion",
            mode="vlm_direct",
        )
        self.assertIn(MODEL_PROFILE["default_media_prompt"], direct_prompt)
        self.assertIn("media_images/synthetic/a.png", direct_prompt)

        assets_4 = assets_2 + [
            MediaAsset(
                filename="c.png",
                relative_path="media_images/synthetic/c.png",
                abs_path="/tmp/c.png",
                source_kind="synthetic",
                scene_type="notebook_list",
                language="en",
                description="Notebook",
                expected_items=["Call dentist"],
                width=512,
                height=512,
            ),
            MediaAsset(
                filename="d.png",
                relative_path="media_images/synthetic/d.png",
                abs_path="/tmp/d.png",
                source_kind="synthetic",
                scene_type="whiteboard_plan",
                language="en",
                description="Whiteboard",
                expected_items=["Launch deck"],
                width=512,
                height=512,
            ),
        ]
        batch_prompt = build_media_generation_prompt(
            assets=assets_4,
            language="en",
            brand="livii",
            persona="companion",
            mode="vlm_map_reduce_batch",
            user_hint="Organize my week from these four photos.",
        )
        self.assertIn(BATCH_VISION_SYSTEM_PROMPT, batch_prompt)
        self.assertIn("Batch 1 of 2 (2 photo(s)).", batch_prompt)
        self.assertIn("Batch 2 of 2 (2 photo(s)).", batch_prompt)

        consolidate_prompt = build_media_generation_prompt(
            assets=assets_4,
            language="en",
            brand="livii",
            persona="companion",
            mode="vlm_map_reduce_consolidate",
            user_hint="Organize my week from these four photos.",
        )
        self.assertIn("Visual observations extracted from 4 attached photos:", consolidate_prompt)
        self.assertIn("Photo set 1:", consolidate_prompt)
        self.assertIn("Photo set 2:", consolidate_prompt)

        with self.assertRaises(ValueError):
            build_media_generation_prompt(
                assets="not-a-list",  # type: ignore[arg-type]
                language="en",
                brand="livii",
                persona="companion",
            )


class TestGenerateTextExamples(unittest.TestCase):
    def test_refuses_test_split_unless_allow_test(self) -> None:
        from dataset_gen.generator import generate_text_examples

        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError) as ctx:
                generate_text_examples(
                    count=2,
                    scenario="out_of_scope_no_tool",
                    language="en",
                    split="test",
                    output_dir=Path(tmpdir) / "generated",
                    corpus_dir=tmpdir,
                    dry_run=True,
                )
            self.assertIn("allow_test=True", str(ctx.exception))

            with self.assertRaises(ValueError) as count_ctx:
                generate_text_examples(
                    count=0,
                    scenario="out_of_scope_no_tool",
                    language="en",
                    split="train",
                    output_dir=Path(tmpdir) / "generated",
                    corpus_dir=tmpdir,
                    dry_run=True,
                )
            self.assertIn(">= 1", str(count_ctx.exception))

    def test_dry_run_writes_report_without_calling_client(self) -> None:
        from dataset_gen.generator import generate_text_examples

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "generated"
            fake = FakeAgyClient()
            report = generate_text_examples(
                count=2,
                scenario="out_of_scope_no_tool",
                language="en",
                brand="livii",
                split="train",
                output_dir=out_dir,
                corpus_dir=tmpdir,
                client=fake,
                dry_run=True,
            )
            self.assertTrue(report["dry_run"])
            self.assertEqual(len(fake.calls), 0)
            self.assertTrue((out_dir / "run_report.json").exists())
            saved = json.loads((out_dir / "run_report.json").read_text(encoding="utf-8"))
            self.assertIn("prompt", saved)
            self.assertIn("json_schema", saved)
            self.assertFalse((out_dir / "text_examples.jsonl").exists())

    def test_live_generation_validates_dedupes_and_writes_atomically(self) -> None:
        from dataset_gen.generator import generate_text_examples

        with tempfile.TemporaryDirectory() as tmpdir:
            corpus = Path(tmpdir) / "corpus"
            corpus.mkdir()
            out_dir = Path(tmpdir) / "generated"

            # Pre-existing train_clean.jsonl & rejected_examples.jsonl for dedupe check
            existing_rec = _make_text_candidate(
                user_text="What is the capital of France?",
                assistant_text="Paris is the capital of France. Let me know if you want to plan anything today.",
            )
            existing_rec["tools"] = copy.deepcopy(TOOL_SPECS)
            (corpus / "train_clean.jsonl").write_text(
                json.dumps({"messages": existing_rec["messages"], "tools": existing_rec["tools"]}) + "\n",
                encoding="utf-8",
            )
            rejected_rec = _make_text_candidate(
                user_text="Tell me a joke about bananas.",
                assistant_text="Why did the banana go to the doctor? Because it wasn't peeling well!",
            )
            rejected_rec["tools"] = copy.deepcopy(TOOL_SPECS)
            (corpus / "rejected_examples.jsonl").write_text(
                json.dumps(
                    {
                        "original_split": "train",
                        "original_index": 0,
                        "reason_code": "test_seed",
                        "detail": "seed",
                        "record": {"messages": rejected_rec["messages"], "tools": rejected_rec["tools"]},
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            valid_c1 = _make_text_candidate(
                user_text="Schedule a 30-minute dentist checkup tomorrow at 2 PM.",
                assistant_text="I checked your schedule and added your dentist checkup for tomorrow at 2 PM.",
                scenario_tag="dynamic_dates",
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "list_today_tasks",
                            "arguments": {},
                        },
                    }
                ],
                tool_response=json.dumps({"tasks": []}),
            )
            dup_corpus = _make_text_candidate(
                user_text="What is the capital of France?",
                assistant_text="The capital is Paris.",
            )
            dup_rejected = _make_text_candidate(
                user_text="Tell me a joke about bananas.",
                assistant_text="Bananas are yellow.",
            )
            bad_think = _make_text_candidate(
                user_text="Explain quantum tunneling in one sentence.",
                assistant_text="<think>Thinking...</think>Quantum tunneling lets particles cross barriers.",
            )
            wrong_brand = _make_text_candidate(
                user_text="How should I focus today?",
                assistant_text="I am Neblii and I can help you focus today.",
                brand="livii",
            )

            fake = FakeAgyClient(
                responses=[{"records": [valid_c1, dup_corpus, dup_rejected, bad_think, wrong_brand]}]
            )
            report = generate_text_examples(
                count=5,
                scenario="dynamic_dates",
                language="en",
                brand="livii",
                split="train",
                output_dir=out_dir,
                corpus_dir=corpus,
                client=fake,
            )

            self.assertEqual(report["accepted_count"], 1)
            self.assertEqual(report["rejected_count"], 4)
            self.assertEqual(report["usage"]["total_tokens"], 200)

            accepted_lines = (out_dir / "text_examples.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(accepted_lines), 1)
            accepted_obj = json.loads(accepted_lines[0])
            self.assertIn("synthetic_id", accepted_obj)
            self.assertEqual(accepted_obj["target_split"], "train")
            self.assertEqual(accepted_obj["behavior_tag"], "dynamic_dates")
            self.assertIn("record", accepted_obj)
            self.assertTrue(validate_record(accepted_obj, expected_brand="livii").ok)

            rejected_lines = (out_dir / "rejected_generated.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(rejected_lines), 4)

            # Verify no leftover temp files
            leftovers = [p.name for p in out_dir.iterdir() if p.name.startswith(".tmp")]
            self.assertEqual(leftovers, [])

    def test_subsequent_run_dedupes_against_prior_generated_and_supports_allow_test(self) -> None:
        from dataset_gen.generator import generate_text_examples

        with tempfile.TemporaryDirectory() as tmpdir:
            corpus = Path(tmpdir) / "corpus"
            corpus.mkdir()
            out_dir = Path(tmpdir) / "generated"

            c1 = _make_text_candidate(
                user_text="Organize my morning routine with three steps.",
                assistant_text="I created your morning routine task with three steps.",
            )
            c2 = _make_text_candidate(
                user_text="Book a 45-minute dentist appointment next Thursday.",
                assistant_text="Done, I scheduled your 45-minute dentist appointment for next Thursday.",
            )
            fake = FakeAgyClient(responses=[{"records": [c1]}, {"records": [c1, c2]}])

            r1 = generate_text_examples(
                count=1,
                scenario="out_of_scope_no_tool",
                language="en",
                split="train",
                output_dir=out_dir,
                corpus_dir=corpus,
                client=fake,
            )
            self.assertEqual(r1["accepted_count"], 1)

            r2 = generate_text_examples(
                count=2,
                scenario="out_of_scope_no_tool",
                language="en",
                split="test",
                allow_test=True,
                output_dir=out_dir,
                corpus_dir=corpus,
                client=fake,
            )
            self.assertEqual(r2["accepted_count"], 1)
            self.assertEqual(r2["rejected_count"], 1)
            lines = (out_dir / "text_examples.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[1])["target_split"], "test")


class TestGenerateMediaExamples(unittest.TestCase):
    def test_synthetic_direct_and_batched_map_reduce_and_real_media(self) -> None:
        from dataset_gen.generator import generate_media_examples

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            corpus = root / "corpus"
            corpus.mkdir()
            real_dir = root / "real_photos"
            real_dir.mkdir()
            generate_synthetic_image(
                real_dir / "desk_note.png",
                scene_type="sticky_note",
                title="Desk Note",
                items=["Pay water bill", "Email Alex"],
                language="en",
                rasterizer="fallback",
            )
            out_dir = root / "generated"

            # Prepare fake responses in call order:
            # 1) real_dir (1 image -> vlm_direct)
            # 2) synthetic direct #1 (1-photo)
            # 3) synthetic direct #2 (image-only default prompt)
            # 4) synthetic direct #3 (2-3 photo multi-image)
            # 5) batch_demo #1 batch 1 (vlm_map_reduce_batch)
            # 6) batch_demo #1 batch 2 (vlm_map_reduce_batch)
            # 7) batch_demo #1 consolidate (vlm_map_reduce_consolidate)
            real_resp = {
                "records": [
                    {
                        "scenario_tag": "media_single_photo",
                        "persona": "companion",
                        "device_language": "English",
                        "user_language": "English",
                        "images": ["media_images/real/desk_note.png"],
                        "messages": [
                            {"role": "system", "content": get_system_prompt("companion", "English", brand="livii")},
                            {"role": "user", "content": "Turn this desk note into tasks."},
                            {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": "call_real_1",
                                        "type": "function",
                                        "function": {
                                            "name": "create_task",
                                            "arguments": {"title": "Pay water bill"},
                                        },
                                    }
                                ],
                            },
                            {
                                "role": "tool",
                                "tool_call_id": "call_real_1",
                                "name": "create_task",
                                "content": json.dumps({"status": "created", "title": "Pay water bill"}),
                            },
                            {"role": "assistant", "content": "I added Pay water bill from your desk note."},
                        ],
                    }
                ]
            }

            def _synth_direct_resp(idx: int, empty_user: bool = False) -> dict:
                prompts = {
                    1: "Pull the grocery errands from this handwritten sticky note.",
                    2: "",
                    3: "Combine my notebook checklist and today's calendar blocks into a focused afternoon.",
                }
                return {
                    "records": [
                        {
                            "scenario_tag": "media_single_photo" if idx < 3 else "media_multi_photo",
                            "persona": "companion",
                            "device_language": "English",
                            "user_language": "English",
                            "messages": [
                                {"role": "system", "content": get_system_prompt("companion", "English", brand="livii")},
                                {
                                    "role": "user",
                                    "content": "" if empty_user else prompts[idx],
                                },
                                {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "id": f"call_syn_{idx}",
                                            "type": "function",
                                            "function": {
                                                "name": "create_task",
                                                "arguments": {"title": f"Task from photo {idx}"},
                                            },
                                        }
                                    ],
                                },
                                {
                                    "role": "tool",
                                    "tool_call_id": f"call_syn_{idx}",
                                    "name": "create_task",
                                    "content": json.dumps({"status": "created"}),
                                },
                                {"role": "assistant", "content": f"Added Task from photo {idx} to your day."},
                            ],
                        }
                    ]
                }

            batch_1_resp = {
                "records": [
                    {
                        "scenario_tag": "media_batched_map_reduce",
                        "persona": "companion",
                        "device_language": "English",
                        "user_language": "English",
                        "messages": [
                            {"role": "system", "content": BATCH_VISION_SYSTEM_PROMPT},
                            {"role": "user", "content": "Batch 1 of 2 (2 photo(s)).\nUser request: Plan weekend"},
                            {"role": "assistant", "content": "- Buy groceries\n- Clean kitchen"},
                        ],
                    }
                ]
            }
            batch_2_resp = {
                "records": [
                    {
                        "scenario_tag": "media_batched_map_reduce",
                        "persona": "companion",
                        "device_language": "English",
                        "user_language": "English",
                        "messages": [
                            {"role": "system", "content": BATCH_VISION_SYSTEM_PROMPT},
                            {"role": "user", "content": "Batch 2 of 2 (2 photo(s)).\nUser request: Plan weekend"},
                            {"role": "assistant", "content": "- Call plumber\n- Water plants"},
                        ],
                    }
                ]
            }
            consolidate_resp = {
                "records": [
                    {
                        "scenario_tag": "media_batched_map_reduce",
                        "persona": "companion",
                        "device_language": "English",
                        "user_language": "English",
                        "messages": [
                            {"role": "system", "content": get_system_prompt("companion", "English", brand="livii")},
                            {
                                "role": "user",
                                "content": "Plan weekend\n\nVisual observations extracted from 4 attached photos:\nPhoto set 1:\n- Buy groceries\n- Clean kitchen\n\nPhoto set 2:\n- Call plumber\n- Water plants\n\nSynthesize all observations above into a single clear, actionable response or plan in the user's language.",
                            },
                            {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": "call_cons_1",
                                        "type": "function",
                                        "function": {
                                            "name": "create_action_plan",
                                            "arguments": {
                                                "planTitle": "Weekend Home Plan",
                                                "tasksJSON": json.dumps(
                                                    [
                                                        {
                                                            "title": "Errands and Groceries",
                                                            "emoji": "🛒",
                                                            "priority": "high",
                                                            "durationMinutes": 45,
                                                            "subtasks": ["Buy groceries", "Call plumber"],
                                                        },
                                                        {
                                                            "title": "Home Reset",
                                                            "emoji": "🧹",
                                                            "priority": "medium",
                                                            "durationMinutes": 35,
                                                            "subtasks": ["Clean kitchen", "Water plants"],
                                                        },
                                                    ]
                                                ),
                                            },
                                        },
                                    }
                                ],
                            },
                            {
                                "role": "tool",
                                "tool_call_id": "call_cons_1",
                                "name": "create_action_plan",
                                "content": json.dumps({"status": "preview_ready"}),
                            },
                            {"role": "assistant", "content": "I synthesized all four photos into your Weekend Home Plan below."},
                        ],
                    }
                ]
            }

            fake = FakeAgyClient(
                responses=[
                    real_resp,
                    _synth_direct_resp(1),
                    _synth_direct_resp(2, empty_user=True),
                    _synth_direct_resp(3),
                    batch_1_resp,
                    batch_2_resp,
                    consolidate_resp,
                ]
            )
            report = generate_media_examples(
                media_dir=real_dir,
                synthetic_count=3,
                batch_demo_count=1,
                language="en",
                brand="livii",
                split="train",
                output_dir=out_dir,
                corpus_dir=corpus,
                client=fake,
            )

            self.assertEqual(report["accepted_count"], 7)
            self.assertEqual(report["rejected_count"], 0)
            expected_ingested_dir = str((out_dir / "media_images" / "real").resolve())
            self.assertIn(expected_ingested_dir, fake.calls[0]["add_dirs"])
            self.assertNotIn(str(real_dir.resolve()), fake.calls[0]["add_dirs"])
            # Map-reduce batch prompts emit accurate Batch 1 of 2 / Batch 2 of 2 numbering
            self.assertIn("Batch 1 of 2 (2 photo(s)).", fake.calls[4]["prompt"])
            self.assertIn("Batch 2 of 2 (2 photo(s)).", fake.calls[5]["prompt"])
            self.assertTrue((out_dir / "media_run_report.json").exists())

            media_file = out_dir / "media_examples.jsonl"
            val_report = validate_jsonl_file(
                media_file,
                allow_media=True,
                media_root=report["media_root"],
                expected_brand="livii",
            )
            self.assertTrue(val_report["ok"], val_report)

            modalities = [json.loads(line)["record"]["modality"] for line in media_file.read_text(encoding="utf-8").splitlines()]
            self.assertIn("vlm_direct", modalities)
            self.assertIn("vlm_map_reduce_batch", modalities)
            self.assertIn("vlm_map_reduce_consolidate", modalities)
            user_texts = [
                json.loads(line)["record"]["messages"][1]["content"]
                for line in media_file.read_text(encoding="utf-8").splitlines()
            ]
            self.assertIn("Pull the grocery errands from this handwritten sticky note.", user_texts)
            self.assertIn("", user_texts)
            self.assertIn("Combine my notebook checklist and today's calendar blocks into a focused afternoon.", user_texts)


class TestExportAndMerge(unittest.TestCase):
    def test_export_dataset_converts_arguments_without_double_encoding(self) -> None:
        from dataset_gen.generator import export_dataset

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            in_path = root / "in.jsonl"
            out_path = root / "out.jsonl"

            ops_str = json.dumps([{"op": "complete_task", "ref": "T1"}])
            rec = _make_text_candidate(
                user_text="Mark T1 complete.",
                assistant_text="Done, I marked it complete.",
                tool_calls=[
                    {
                        "id": "call_ws_1",
                        "type": "function",
                        "function": {
                            "name": "propose_workspace_changes",
                            "arguments": {"planTitle": "Complete task", "operations_json": ops_str},
                        },
                    }
                ],
            )
            rec["tools"] = copy.deepcopy(TOOL_SPECS)
            wrapped = {
                "synthetic_id": "GEN-1",
                "target_split": "train",
                "behavior_tag": "ws_rare_ops",
                "language": "en-US",
                "provenance": "agy_generated",
                "record": {"messages": rec["messages"], "tools": rec["tools"]},
            }
            in_path.write_text(json.dumps(wrapped) + "\n", encoding="utf-8")

            with self.assertRaises(ValueError):
                export_dataset(str(in_path), out_path)  # bare str rejected

            stats = export_dataset([in_path], out_path, arguments_format="json_string", unwrap=True)
            self.assertEqual(stats["total_rows"], 1)
            exported = json.loads(out_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("messages", exported)
            self.assertNotIn("record", exported)
            raw_args = exported["messages"][2]["tool_calls"][0]["function"]["arguments"]
            self.assertIsInstance(raw_args, str)
            decoded_args = json.loads(raw_args)
            self.assertEqual(decoded_args["operations_json"], ops_str)
            # Not double-encoded!
            self.assertIsInstance(json.loads(decoded_args["operations_json"]), list)

            # Round-trip back to dict into nested non-existent directory and keep wrapper when unwrap=False
            dict_out = root / "nested_export" / "sub" / "out_dict.jsonl"
            stats_dict = export_dataset(
                [out_path], dict_out, arguments_format="dict", unwrap=False
            )
            self.assertEqual(stats_dict["total_rows"], 1)
            round_tripped = json.loads(dict_out.read_text(encoding="utf-8").splitlines()[0])
            self.assertIsInstance(
                round_tripped["messages"][2]["tool_calls"][0]["function"]["arguments"], dict
            )

    def test_merge_generated_dry_run_apply_backups_and_guards(self) -> None:
        from dataset_gen.generator import merge_generated

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "corpus"
            target.mkdir()

            seed_rec = _make_text_candidate(
                user_text="Remind me to stretch at 4pm.",
                assistant_text="I set a reminder to stretch at 4pm.",
            )
            seed_rec["tools"] = copy.deepcopy(TOOL_SPECS)
            (target / "train_clean.jsonl").write_text(
                json.dumps({"messages": seed_rec["messages"], "tools": seed_rec["tools"]}) + "\n",
                encoding="utf-8",
            )
            (target / "synthetic_examples.jsonl").write_text("", encoding="utf-8")

            new_rec = _make_text_candidate(
                user_text="Plan a short 20-minute reading break tonight.",
                assistant_text="I added a 20-minute reading break for tonight.",
            )
            new_rec["tools"] = copy.deepcopy(TOOL_SPECS)
            wrapped_new = {
                "synthetic_id": "GEN-NEW-1",
                "target_split": "train",
                "behavior_tag": "out_of_scope_no_tool",
                "language": "en-US",
                "provenance": "agy_generated_livii",
                "record": {"messages": new_rec["messages"], "tools": new_rec["tools"]},
            }
            incoming = root / "incoming.jsonl"
            incoming.write_text(json.dumps(wrapped_new) + "\n", encoding="utf-8")

            # Dry run (default apply=False) leaves target untouched
            dry_report = merge_generated(incoming, target_dir=target)
            self.assertTrue(dry_report["ok"])
            self.assertFalse(dry_report["applied"])
            self.assertEqual(len((target / "train_clean.jsonl").read_text(encoding="utf-8").splitlines()), 1)

            # Test split guard
            test_row = copy.deepcopy(wrapped_new)
            test_row["target_split"] = "test"
            test_incoming = root / "test_incoming.jsonl"
            test_incoming.write_text(json.dumps(test_row) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                merge_generated(test_incoming, target_dir=target, apply=True)

            # Path traversal guard
            with self.assertRaises(ValueError):
                merge_generated(Path("../escape.jsonl"), target_dir=target)

            # Apply=True creates backups and appends atomically
            apply_report = merge_generated(incoming, target_dir=target, apply=True)
            self.assertTrue(apply_report["ok"])
            self.assertTrue(apply_report["applied"])
            self.assertTrue(Path(apply_report["backup_dir"]).exists())
            self.assertEqual(len((target / "train_clean.jsonl").read_text(encoding="utf-8").splitlines()), 2)
            self.assertEqual(len((target / "synthetic_examples.jsonl").read_text(encoding="utf-8").splitlines()), 1)

            # Merging same batch again fails duplicate guard and does NOT duplicate
            dup_report = merge_generated(incoming, target_dir=target, apply=True)
            self.assertFalse(dup_report["ok"])
            self.assertFalse(dup_report["applied"])
            self.assertEqual(len((target / "train_clean.jsonl").read_text(encoding="utf-8").splitlines()), 2)

            # Bare str where list expected inside record fails validation cleanly
            bad_list_row = copy.deepcopy(wrapped_new)
            bad_list_row["synthetic_id"] = "GEN-BAD-LIST"
            bad_list_row["record"]["messages"][1]["content"] = "Create task with bare string subtasks."
            bad_list_row["record"]["messages"] = [
                bad_list_row["record"]["messages"][0],
                bad_list_row["record"]["messages"][1],
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_bad_1",
                            "type": "function",
                            "function": {
                                "name": "create_task",
                                "arguments": {"title": "Bad task", "subtasks": "not-a-list"},
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_bad_1",
                    "name": "create_task",
                    "content": json.dumps({"status": "ok"}),
                },
                {"role": "assistant", "content": "Done."},
            ]
            bad_incoming = root / "bad_incoming.jsonl"
            bad_incoming.write_text(json.dumps(bad_list_row) + "\n", encoding="utf-8")
            bad_report = merge_generated(bad_incoming, target_dir=target, apply=True)
            self.assertFalse(bad_report["ok"])
            self.assertFalse(bad_report["applied"])

            # Intra-batch duplicate rejected without partial merge
            dup_a = copy.deepcopy(wrapped_new)
            dup_a["synthetic_id"] = "GEN-INTRA-1"
            dup_a["record"]["messages"][1]["content"] = "Schedule piano practice at 6pm."
            dup_b = copy.deepcopy(dup_a)
            dup_b["synthetic_id"] = "GEN-INTRA-2"
            intra_file = root / "intra_dup.jsonl"
            intra_file.write_text(
                json.dumps(dup_a) + "\n" + json.dumps(dup_b) + "\n", encoding="utf-8"
            )
            intra_report = merge_generated(intra_file, target_dir=target, apply=True)
            self.assertFalse(intra_report["ok"])
            self.assertFalse(intra_report["applied"])
            self.assertEqual(intra_report["duplicate_rows"], 1)
            self.assertEqual(len((target / "train_clean.jsonl").read_text(encoding="utf-8").splitlines()), 2)

            # allow_test=True merges test row cleanly when unique
            allow_test_report = merge_generated(
                test_incoming, target_dir=target, apply=True, allow_test=True
            )
            self.assertFalse(allow_test_report["ok"])
            unique_test = copy.deepcopy(test_row)
            unique_test["synthetic_id"] = "GEN-TEST-UNIQ"
            unique_test["record"]["messages"][1]["content"] = "Review quarterly budget tomorrow morning."
            unique_test_file = root / "unique_test.jsonl"
            unique_test_file.write_text(json.dumps(unique_test) + "\n", encoding="utf-8")
            ok_test_report = merge_generated(
                unique_test_file, target_dir=target, apply=True, allow_test=True
            )
            self.assertTrue(ok_test_report["ok"])
            self.assertTrue(ok_test_report["applied"])
            self.assertEqual(len((target / "test_clean.jsonl").read_text(encoding="utf-8").splitlines()), 1)


class TestReviewGuardsAndEdgeCases(unittest.TestCase):
    def test_internal_validators_and_list_fields(self) -> None:
        from dataset_gen.generator import (
            _format_provenance_language,
            _normalize_candidate,
            _validate_common_options,
            _validate_list_typed_fields,
            _validate_positive_int,
            _validate_safe_path,
        )

        # _validate_safe_path
        for bad in (123, "", "   ", "foo\x00bar", "../etc", "a\\..\\b"):
            with self.assertRaises(ValueError):
                _validate_safe_path(bad, "p")  # type: ignore[arg-type]

        # _validate_positive_int
        for bad_int in (True, False, -1):
            with self.assertRaises(ValueError):
                _validate_positive_int(bad_int, "n", minimum=0)
        self.assertEqual(_validate_positive_int(0, "n", minimum=0), 0)

        # _validate_common_options
        with self.assertRaises(ValueError):
            _validate_common_options(language="fr", brand="livii", split="train", allow_test=False)
        with self.assertRaises(ValueError):
            _validate_common_options(language="en", brand="other", split="train", allow_test=False)
        with self.assertRaises(ValueError):
            _validate_common_options(language="en", brand="livii", split="dev", allow_test=False)

        # _format_provenance_language: explicit user_language overrides fallback_lang
        self.assertEqual(_format_provenance_language("English", "es"), "en-US")
        self.assertEqual(_format_provenance_language("Spanish", "en"), "es-MX")
        self.assertEqual(_format_provenance_language("", "es"), "es-MX")
        self.assertEqual(_format_provenance_language("", "en"), "en-US")

        # _validate_list_typed_fields
        self.assertTrue(_validate_list_typed_fields({"images": "bare.png", "messages": []}))
        self.assertTrue(_validate_list_typed_fields({"images": ["../bad.png"], "messages": []}))
        self.assertTrue(
            _validate_list_typed_fields({"messages": [{"role": "user", "images": "bare.png"}]})
        )
        self.assertTrue(
            _validate_list_typed_fields(
                {
                    "messages": [
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "1",
                                    "type": "function",
                                    "function": {
                                        "name": "add_subtasks_to_task",
                                        "arguments": {"taskId": "uuid", "steps": "single"},
                                    },
                                }
                            ],
                        }
                    ]
                }
            )
        )
        self.assertTrue(
            _validate_list_typed_fields(
                {
                    "messages": [
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "2",
                                    "type": "function",
                                    "function": {
                                        "name": "propose_workspace_changes",
                                        "arguments": {
                                            "planTitle": "Fix",
                                            "operations_json": json.dumps(
                                                [{"op": "merge_tasks", "ref": "T1", "secondaryRefs": "T2"}]
                                            ),
                                        },
                                    },
                                }
                            ],
                        }
                    ]
                }
            )
        )

        # _normalize_candidate: non-dict, pops persona, rejects modality mismatch, maps basenames, preserves msg images
        rec_none, _, errs_none = _normalize_candidate("not-a-dict")
        self.assertIsNone(rec_none)
        self.assertTrue(errs_none)

        cand = _make_text_candidate(user_text="Hi", assistant_text="Hello!")
        cand["modality"] = "vlm_map_reduce_batch"
        norm_rec, meta, norm_errs = _normalize_candidate(cand, default_modality="text")
        self.assertIsNotNone(norm_rec)
        self.assertNotIn("persona", norm_rec)  # popped!
        self.assertEqual(meta["persona"], "companion")
        self.assertTrue(any("modality" in e for e in norm_errs))

        msg_img_cand = _make_text_candidate(user_text="Check", assistant_text="Checked.")
        msg_img_cand["messages"][1]["images"] = ["media_images/real/p.png"]
        norm_msg_img, _, _ = _normalize_candidate(
            msg_img_cand,
            default_modality="vlm_direct",
            default_images=["media_images/real/other.png"],
        )
        self.assertNotIn("images", norm_msg_img)

        mapped_cand = _make_text_candidate(user_text="Check2", assistant_text="Done.")
        mapped_cand["images"] = ["photo.png"]
        norm_mapped, _, _ = _normalize_candidate(
            mapped_cand,
            default_modality="vlm_direct",
            default_images=["media_images/real/photo.png"],
            asset_basename_map={"photo.png": "media_images/real/photo.png"},
        )
        self.assertEqual(norm_mapped["images"], ["media_images/real/photo.png"])

    def test_prompt_builders_additional_variants_and_guards(self) -> None:
        from dataset_gen.generator import build_media_generation_prompt, build_text_generation_prompt

        # Single locale en/es, neblii, livii-strict, cross_language embeds both locales, empty note
        p_es = build_text_generation_prompt(
            scenario="out_of_scope_no_tool",
            count=1,
            language="es",
            brand="neblii",
            persona="warm",
            existing_examples_note="",
        )
        self.assertIn(get_system_prompt("warm", "Spanish", brand="neblii"), p_es)
        self.assertNotIn("device_language='English'", p_es)
        self.assertNotIn("EXISTING EXAMPLES / DEDUPE NOTE:", p_es)

        p_cross = build_text_generation_prompt(
            scenario="cross_language",
            count=2,
            language="en",
            brand="livii-strict",
            persona="companion",
        )
        self.assertIn(get_system_prompt("companion", "English", brand="livii-strict"), p_cross)
        self.assertIn(get_system_prompt("companion", "Spanish", brand="livii-strict"), p_cross)

        sample_asset = MediaAsset(
            filename="a.png",
            relative_path="media_images/synthetic/a.png",
            abs_path="/tmp/a.png",
            source_kind="synthetic",
            scene_type="sticky_note",
            language="en",
            description="Note",
            expected_items=["Call bank"],
            width=512,
            height=512,
        )
        with self.assertRaises(ValueError):
            build_media_generation_prompt(assets=[], language="en", brand="livii", persona="companion")
        with self.assertRaises(ValueError):
            build_media_generation_prompt(
                assets=[sample_asset] * (int(MODEL_PROFILE["max_images"]) + 1),
                language="en",
                brand="livii",
                persona="companion",
            )
        with self.assertRaises(ValueError):
            build_media_generation_prompt(
                assets=[sample_asset],
                language="en",
                brand="livii",
                persona="companion",
                mode="vlm_map_reduce_consolidate",
                batch_summaries="bare-string",  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            build_media_generation_prompt(
                assets=[sample_asset],
                language="en",
                brand="livii",
                persona="companion",
                mode="vlm_map_reduce_batch",
                batch_index=3,
                total_batches=2,
            )

        p_direct_4 = build_media_generation_prompt(
            assets=[sample_asset] * 4,
            language="en",
            brand="livii",
            persona="companion",
            mode="vlm_direct",
        )
        self.assertIn("CHUNKED MAP-REDUCE PIPELINE", p_direct_4)

        p_cons_explicit = build_media_generation_prompt(
            assets=[sample_asset] * 4,
            language="en",
            brand="livii",
            persona="companion",
            mode="vlm_map_reduce_consolidate",
            batch_summaries=["- First batch note", "- Second batch note"],
        )
        self.assertIn("- First batch note", p_cons_explicit)
        self.assertIn("- Second batch note", p_cons_explicit)

    def test_media_dry_run_no_disk_writes_real_batched_and_usage_fallback(self) -> None:
        from dataset_gen.generator import generate_media_examples

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            corpus = root / "corpus"
            corpus.mkdir()
            real_dir = root / "real_4"
            real_dir.mkdir()
            for idx in range(4):
                generate_synthetic_image(
                    real_dir / f"real_{idx + 1}.png",
                    scene_type="sticky_note",
                    title=f"Note {idx + 1}",
                    items=[f"Item {idx + 1}"],
                    language="en",
                    rasterizer="fallback",
                )

            with self.assertRaises(ValueError):
                generate_media_examples(
                    media_dir=None, synthetic_count=0, batch_demo_count=0, output_dir=root / "g0", corpus_dir=corpus
                )
            with self.assertRaises(ValueError):
                generate_media_examples(
                    media_dir=None, synthetic_count=1, batch_demo_count=0, split="test", output_dir=root / "gt", corpus_dir=corpus
                )

            # Dry run creates NO media_images files on disk
            dry_out = root / "dry_media"
            dry_rep = generate_media_examples(
                media_dir=real_dir,
                synthetic_count=1,
                batch_demo_count=1,
                language="both",
                output_dir=dry_out,
                corpus_dir=corpus,
                dry_run=True,
            )
            self.assertTrue(dry_rep["dry_run"])
            self.assertFalse((dry_out / "media_images").exists())
            batch_previews = [p for p in dry_rep["prompts_preview"] if p["mode"] == "vlm_map_reduce_batch"]
            self.assertIn("Batch 1 of 2", batch_previews[0]["prompt"])
            self.assertIn("Batch 2 of 2", batch_previews[1]["prompt"])

            # Live run with 4 real photos + client without `.usage` + rejected batch summary fallback + modality spoof rejection
            class NoUsageClient:
                def __init__(self, resps: list[dict]) -> None:
                    self.resps = list(resps)
                    self.calls: list[dict] = []

                def generate_json(self, prompt: str, *, json_schema=None, add_dirs=(), max_retries: int = 1):
                    self.calls.append({"prompt": prompt, "add_dirs": list(add_dirs)})
                    payload = self.resps.pop(0)
                    return AgyResponse(
                        status="SUCCESS",
                        text=json.dumps(payload),
                        parsed_json=payload,
                        conversation_id="c1",
                        duration_seconds=0.5,
                        num_turns=1,
                        usage={"input_tokens": 50, "output_tokens": 25, "total_tokens": 75},
                        raw_envelope={"status": "SUCCESS"},
                    )

            bad_batch = {
                "records": [
                    {
                        "scenario_tag": "media_batched_map_reduce",
                        "persona": "companion",
                        "device_language": "English",
                        "user_language": "English",
                        "modality": "vlm_direct",  # mismatched modality rejected!
                        "messages": [
                            {"role": "system", "content": BATCH_VISION_SYSTEM_PROMPT},
                            {"role": "user", "content": "Batch 1 of 2"},
                            {"role": "assistant", "content": "- Item 1"},
                        ],
                    }
                ]
            }
            good_batch_2 = {
                "records": [
                    {
                        "scenario_tag": "media_batched_map_reduce",
                        "persona": "companion",
                        "device_language": "Spanish",
                        "user_language": "Spanish",
                        "messages": [
                            {"role": "system", "content": BATCH_VISION_SYSTEM_PROMPT},
                            {"role": "user", "content": "Batch 2 of 2 (2 photo(s)).\nUser request: Organiza"},
                            {"role": "assistant", "content": "- Item 3\n- Item 4"},
                        ],
                    }
                ]
            }
            cons_ok = {
                "records": [
                    {
                        "scenario_tag": "media_batched_map_reduce",
                        "persona": "companion",
                        "device_language": "Spanish",
                        "user_language": "English",
                        "messages": [
                            {"role": "system", "content": get_system_prompt("companion", "Spanish", brand="livii")},
                            {"role": "user", "content": "Organize all four real photos into tasks."},
                            {"role": "assistant", "content": "I organized all four photos into your daily tasks."},
                        ],
                    }
                ]
            }
            no_usage_client = NoUsageClient([bad_batch, good_batch_2, cons_ok])
            live_out = root / "live_real_4"
            live_rep = generate_media_examples(
                media_dir=real_dir,
                synthetic_count=0,
                batch_demo_count=0,
                language="both",
                brand="livii",
                output_dir=live_out,
                corpus_dir=corpus,
                client=no_usage_client,
            )
            self.assertEqual(live_rep["accepted_count"], 2)
            self.assertEqual(live_rep["rejected_count"], 1)
            self.assertEqual(live_rep["usage"]["total_tokens"], 225)
            self.assertEqual(live_rep["usage"]["calls"], 3)
            # language="both" propagated to real media prompt (embeds both English and Spanish)
            self.assertIn("device_language='English'", no_usage_client.calls[2]["prompt"])
            self.assertIn("device_language='Spanish'", no_usage_client.calls[2]["prompt"])
            # Batch 1 failed on real media with no expected_items -> fallback skipped, Batch 2 summary included in consolidation
            cons_template_part = no_usage_client.calls[2]["prompt"].split("ASSETS SYNTHESIZED:")[0]
            self.assertIn("- Item 3\n- Item 4", cons_template_part)
            self.assertNotIn("Real media asset ingested from", cons_template_part)

    def test_export_and_merge_additional_edge_cases(self) -> None:
        from dataset_gen.generator import export_dataset, merge_generated

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            with self.assertRaises(ValueError):
                export_dataset([], root / "o.jsonl")
            with self.assertRaises(ValueError):
                export_dataset([root / "a.jsonl"], root / "o.jsonl", arguments_format="xml")
            with self.assertRaises(ValueError):
                export_dataset([Path("../a.jsonl")], root / "o.jsonl")

            f1 = root / "f1.jsonl"
            f2 = root / "f2.jsonl"
            r1 = _make_text_candidate(user_text="Task one", assistant_text="Added task one.")
            r1["tools"] = copy.deepcopy(TOOL_SPECS)
            r2 = _make_text_candidate(user_text="Task two", assistant_text="Added task two.")
            r2["tools"] = copy.deepcopy(TOOL_SPECS)
            f1.write_text(json.dumps({"messages": r1["messages"], "tools": r1["tools"]}) + "\n", encoding="utf-8")
            f2.write_text(json.dumps({"messages": r2["messages"], "tools": r2["tools"]}) + "\n", encoding="utf-8")
            out_multi = root / "multi.jsonl"
            multi_stats = export_dataset([f1, f2], out_multi, arguments_format="dict")
            self.assertEqual(multi_stats["total_rows"], 2)

            # merge_generated missing file, colliding synthetic_id, conflicting modality, explicit backup_dir non-overwrite
            with self.assertRaises(FileNotFoundError):
                merge_generated(root / "missing.jsonl", target_dir=root)

            target = root / "corpus"
            target.mkdir()
            (target / "train_clean.jsonl").write_text(
                json.dumps({"messages": r1["messages"], "tools": r1["tools"]}) + "\n", encoding="utf-8"
            )
            (target / "synthetic_examples.jsonl").write_text(
                json.dumps(
                    {
                        "synthetic_id": "COLLIDE-1",
                        "target_split": "train",
                        "behavior_tag": "test",
                        "language": "en-US",
                        "provenance": "seed",
                        "record": {"messages": r1["messages"], "tools": r1["tools"]},
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            explicit_backup = root / "my_backups"
            inc_ok = root / "inc_ok.jsonl"
            inc_ok.write_text(
                json.dumps(
                    {
                        "synthetic_id": "COLLIDE-1",
                        "target_split": "train",
                        "behavior_tag": "test",
                        "language": "en-US",
                        "provenance": "seed",
                        "record": {"messages": r2["messages"], "tools": r2["tools"]},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            rep_b1 = merge_generated(inc_ok, target_dir=target, apply=True, backup_dir=explicit_backup)
            self.assertTrue(rep_b1["ok"])
            b1_dir = Path(rep_b1["backup_dir"])
            self.assertTrue(b1_dir.is_relative_to(explicit_backup))
            self.assertTrue((b1_dir / "train_clean.jsonl").exists())
            # Colliding synthetic_id was reassigned to a fresh GEN-MRG-* ID
            prov_lines = [json.loads(l) for l in (target / "synthetic_examples.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len({p["synthetic_id"] for p in prov_lines}), 2)

            # Second merge into same explicit_backup creates distinct timestamped subdir (does not overwrite b1_dir)
            r3 = _make_text_candidate(user_text="Task three", assistant_text="Added task three.")
            r3["tools"] = copy.deepcopy(TOOL_SPECS)
            inc_ok_2 = root / "inc_ok_2.jsonl"
            inc_ok_2.write_text(
                json.dumps(
                    {
                        "synthetic_id": "UNIQ-3",
                        "target_split": "train",
                        "behavior_tag": "test",
                        "language": "en-US",
                        "provenance": "seed",
                        "record": {"messages": r3["messages"], "tools": r3["tools"]},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            rep_b2 = merge_generated(inc_ok_2, target_dir=target, apply=True, backup_dir=explicit_backup)
            self.assertNotEqual(rep_b1["backup_dir"], rep_b2["backup_dir"])

            # Invalid target_split & outer/inner modality conflict
            bad_inc = root / "bad_inc.jsonl"
            bad_inc.write_text(
                json.dumps(
                    {
                        "synthetic_id": "BAD-SPLIT",
                        "target_split": "staging",
                        "modality": "text",
                        "record": {"modality": "vlm_direct", "messages": r3["messages"], "tools": r3["tools"]},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            bad_mrg = merge_generated(bad_inc, target_dir=target)
            self.assertFalse(bad_mrg["ok"])
            self.assertTrue(any("Invalid target_split" in str(e) for e in bad_mrg["errors"]))
            self.assertTrue(any("Conflicting outer modality" in str(e) for e in bad_mrg["errors"]))

    def test_critical_and_high_review_fixes_and_mutation_kills(self) -> None:
        import stat
        from unittest.mock import patch
        from dataset_gen.generator import (
            _atomic_append_jsonl,
            _atomic_write_text,
            _build_unique_basename_map,
            _evaluate_and_partition_candidates,
            _extract_candidates_from_response,
            _preview_real_media_assets,
            _read_jsonl_records,
            build_media_generation_prompt,
            export_dataset,
            generate_media_examples,
            generate_text_examples,
            merge_generated,
            validate_jsonl_files,
        )
        from dataset_gen.validator import DedupeIndex

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # 1. U+2028 / U+2029 inside JSON strings must NOT split JSONL records
            ls_rec = _make_text_candidate(
                user_text="Organize\u2028morning\u2029tasks",
                assistant_text="Organized\u2028morning\u2029tasks.",
            )
            ls_rec["tools"] = copy.deepcopy(TOOL_SPECS)
            ls_file = root / "ls.jsonl"
            _atomic_append_jsonl(ls_file, [ls_rec, ls_rec])
            self.assertEqual(len(_read_jsonl_records(ls_file)), 2)

            # 2. _atomic_write_text preserves existing file mode & cleans temp file on os.replace error
            mode_file = root / "mode.jsonl"
            mode_file.write_text("seed\n", encoding="utf-8")
            os.chmod(mode_file, 0o644)
            _atomic_write_text(mode_file, "updated\n")
            self.assertEqual(stat.S_IMODE(mode_file.stat().st_mode), 0o644)

            with patch("dataset_gen.generator.os.replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    _atomic_write_text(mode_file, "fail\n")
            self.assertEqual([p.name for p in root.iterdir() if p.name.startswith(".tmp_")], [])

            # 3. _read_jsonl_records malformed JSON / non-dict & _extract_candidates_from_response invalid
            bad_json = root / "bad_json.jsonl"
            bad_json.write_text("{bad\n", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                _read_jsonl_records(bad_json)
            non_dict_jsonl = root / "non_dict.jsonl"
            non_dict_jsonl.write_text("[1, 2]\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                _read_jsonl_records(non_dict_jsonl)
            for bad_resp in ("not-dict", {}, {"records": "nope"}):
                with self.assertRaises(ValueError):
                    _extract_candidates_from_response(bad_resp)

            # 4. _evaluate_and_partition_candidates: non-image path, persona conflict, lang mismatch, test target_split
            idx = DedupeIndex(track_ngrams=True)
            b_hashes: set[str] = set()
            ids: set[str] = {"GEN-TXT-0001"}
            gen_dir = root / "gen_sec"
            gen_dir.mkdir()
            (gen_dir / "run_report.json").write_text("{}", encoding="utf-8")
            img_ok = gen_dir / "media_images" / "synthetic" / "ok.png"
            generate_synthetic_image(img_ok, scene_type="sticky_note", title="T", items=["A"], language="en", rasterizer="fallback")

            spoof_non_img = _make_text_candidate(user_text="Photo 1", assistant_text="Done.")
            spoof_non_img["images"] = ["run_report.json"]
            spoof_persona = _make_text_candidate(user_text="Photo 2", assistant_text="Done.", persona="companion")
            spoof_persona["persona"] = "warm"
            spoof_lang = _make_text_candidate(user_text="Photo 3", assistant_text="Done.")
            spoof_lang["user_language"] = "Spanish"
            spoof_split = _make_text_candidate(user_text="Photo 4", assistant_text="Done.")
            spoof_split["target_split"] = "test"
            good_one = _make_text_candidate(user_text="Photo 5", assistant_text="Done.")

            acc_sec, rej_sec = _evaluate_and_partition_candidates(
                [spoof_non_img, spoof_persona, spoof_lang, spoof_split, good_one],
                dedupe_index=idx,
                batch_hashes=b_hashes,
                existing_ids=ids,
                id_prefix="GEN-TXT",
                split="train",
                allow_test=False,
                default_behavior_tag="out_of_scope_no_tool",
                brand="livii",
                provenance="test",
                allow_media=True,
                media_root=gen_dir,
                default_modality="vlm_direct",
                default_images=["media_images/synthetic/ok.png"],
                expected_persona="companion",
                requested_language="en",
            )
            self.assertEqual(len(acc_sec), 1)
            self.assertEqual(acc_sec[0]["synthetic_id"], "GEN-TXT-0002")  # sequential continuation
            self.assertEqual(len(rej_sec), 4)

            # 5. _build_unique_basename_map omits colliding filenames
            a1 = MediaAsset("dup.png", "a/dup.png", "/tmp/a/dup.png", "real", "real_photo", "en", "d1")
            a2 = MediaAsset("dup.png", "b/dup.png", "/tmp/b/dup.png", "real", "real_photo", "en", "d2")
            a3 = MediaAsset("uniq.png", "b/uniq.png", "/tmp/b/uniq.png", "real", "real_photo", "en", "d3")
            self.assertEqual(_build_unique_basename_map([a1, a2, a3]), {"uniq.png": "b/uniq.png"})

            # 6. _preview_real_media_assets skips out_root, rejects escaping symlinks, caps max_images
            with self.assertRaises(FileNotFoundError):
                _preview_real_media_assets(root / "no_dir", out_root=root)
            not_dir = root / "file.txt"
            not_dir.write_text("x", encoding="utf-8")
            with self.assertRaises(NotADirectoryError):
                _preview_real_media_assets(not_dir, out_root=root)

            scan_dir = root / "scan"
            scan_dir.mkdir()
            nested_out = scan_dir / "nested_out"
            generate_synthetic_image(nested_out / "media_images" / "synthetic" / "skip.png", scene_type="sticky_note", title="S", items=["X"], language="en", rasterizer="fallback")
            for k in range(int(MODEL_PROFILE["max_images"]) + 2):
                generate_synthetic_image(scan_dir / f"img_{k:02d}.png", scene_type="sticky_note", title="K", items=["Y"], language="en", rasterizer="fallback")
            previewed = _preview_real_media_assets(scan_dir, out_root=nested_out)
            self.assertEqual(len(previewed), int(MODEL_PROFILE["max_images"]))
            self.assertFalse(any("skip.png" in a.relative_path for a in previewed))

            outside_dir = root / "outside"
            outside_dir.mkdir()
            (scan_dir / "escape_dir").symlink_to(outside_dir)
            with self.assertRaises(ValueError):
                _preview_real_media_assets(scan_dir, out_root=nested_out)

            # 7. Spanish media batch prompt & real media zero-accepted-batch aborts consolidation
            es_batch_p = build_media_generation_prompt(
                assets=[a3], language="es", brand="livii", persona="companion", mode="vlm_map_reduce_batch"
            )
            self.assertIn("Spanish", es_batch_p)
            self.assertIn("Analiza este contenido", es_batch_p)

            real_only = root / "real_4_fail"
            real_only.mkdir()
            for k in range(4):
                generate_synthetic_image(real_only / f"r{k}.png", scene_type="sticky_note", title="R", items=["I"], language="es", rasterizer="fallback")
            bad_real_batch = {"records": [{"scenario_tag": "x", "persona": "warm", "device_language": "Spanish", "user_language": "Spanish", "messages": [{"role": "system", "content": "Wrong batch system prompt"}, {"role": "user", "content": "B"}, {"role": "assistant", "content": "- a"}]}]}
            fail_client = FakeAgyClient(responses=[bad_real_batch, bad_real_batch])
            fail_rep = generate_media_examples(
                media_dir=real_only, synthetic_count=0, batch_demo_count=0, language="es", output_dir=root / "fail_mr", corpus_dir=root, client=fail_client
            )
            self.assertEqual(fail_rep["accepted_count"], 0)
            self.assertEqual(len(fail_client.calls), 2)  # Consolidation skipped when 0 batches succeeded!
            self.assertIn("español", fail_client.calls[0]["prompt"])

            # 8. validate_jsonl_files: bare str/Path rejected, batch_hashes cross-file dedupe
            with self.assertRaises(ValueError):
                validate_jsonl_files("a.jsonl")  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                validate_jsonl_files(Path("a.jsonl"))  # type: ignore[arg-type]
            b_rec = {
                "modality": "vlm_map_reduce_batch",
                "images": ["media_images/synthetic/ok.png"],
                "messages": [
                    {"role": "system", "content": BATCH_VISION_SYSTEM_PROMPT},
                    {"role": "user", "content": "Batch 1 of 2 (1 photo(s)).\nUser request: Plan"},
                    {"role": "assistant", "content": "- Call bank"},
                ],
            }
            bf1 = gen_dir / "b1.jsonl"
            bf2 = gen_dir / "b2.jsonl"
            bf1.write_text(json.dumps(b_rec) + "\n", encoding="utf-8")
            bf2.write_text(json.dumps(b_rec) + "\n", encoding="utf-8")
            ok_b, reps_b = validate_jsonl_files([bf1, bf2], allow_media=True, media_root=gen_dir)
            self.assertFalse(ok_b)
            self.assertTrue(reps_b[0]["ok"])
            self.assertFalse(reps_b[1]["ok"])

            # 9. merge_generated: missing PNG fails even when media_images absent; copies media_images on apply; rejected_examples & valid split; tasksJSON export
            missing_media_jsonl = root / "missing_media.jsonl"
            missing_media_rec = _make_text_candidate(user_text="See missing photo", assistant_text="Checked.")
            missing_media_rec["tools"] = copy.deepcopy(TOOL_SPECS)
            missing_media_rec["modality"] = "vlm_direct"
            missing_media_rec["images"] = ["media_images/synthetic/does_not_exist.png"]
            missing_media_jsonl.write_text(
                json.dumps({"synthetic_id": "M-MISS", "target_split": "valid", "record": missing_media_rec}) + "\n",
                encoding="utf-8",
            )
            miss_mrg = merge_generated(missing_media_jsonl, target_dir=root / "t_miss")
            self.assertFalse(miss_mrg["ok"])

            # Copy media_images into different target_dir on apply=True + valid split + pre-merge backup + rejected_examples dedupe
            src_media_jsonl = gen_dir / "media_valid.jsonl"
            valid_media_rec = _make_text_candidate(user_text="See real ok photo", assistant_text="Checked ok photo.", device_language="Spanish")
            valid_media_rec["tools"] = copy.deepcopy(TOOL_SPECS)
            valid_media_rec["modality"] = "vlm_direct"
            valid_media_rec["images"] = ["media_images/synthetic/ok.png"]
            src_media_jsonl.write_text(
                json.dumps({"synthetic_id": "M-OK", "target_split": "valid", "record": valid_media_rec}) + "\n",
                encoding="utf-8",
            )
            dst_corpus = root / "dst_corpus"
            dst_corpus.mkdir()
            (dst_corpus / "valid_clean.jsonl").write_text(
                json.dumps({"messages": ls_rec["messages"], "tools": ls_rec["tools"]}) + "\n", encoding="utf-8"
            )
            rej_seed = _make_text_candidate(user_text="Rejected prompt seed", assistant_text="No.")
            rej_seed["tools"] = copy.deepcopy(TOOL_SPECS)
            (dst_corpus / "rejected_examples.jsonl").write_text(
                json.dumps({"original_split": "train", "original_index": 0, "reason_code": "seed", "detail": "x", "record": {"messages": rej_seed["messages"], "tools": rej_seed["tools"]}}) + "\n",
                encoding="utf-8",
            )

            mrg_ok = merge_generated(src_media_jsonl, target_dir=dst_corpus, apply=True)
            self.assertTrue(mrg_ok["ok"], mrg_ok)
            self.assertTrue((dst_corpus / "media_images" / "synthetic" / "ok.png").exists())
            self.assertEqual(len((Path(mrg_ok["backup_dir"]) / "valid_clean.jsonl").read_text(encoding="utf-8").splitlines()), 1)
            prov_merged = json.loads((dst_corpus / "synthetic_examples.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(prov_merged["language"], "es-MX")

            # Post-merge validate against dst_corpus passes!
            post_ok, _ = validate_jsonl_files([dst_corpus / "valid_clean.jsonl"], allow_media=True, media_root=dst_corpus)
            self.assertTrue(post_ok)

            # tasksJSON not double-encoded on export_dataset(..., unwrap=False)
            tasks_str = json.dumps([{"title": "T", "emoji": "📌", "priority": "low", "durationMinutes": 15, "subtasks": ["S1"]}])
            ap_rec = _make_text_candidate(
                user_text="Plan it",
                assistant_text="Review cards below.",
                persona="strategist",
                tool_calls=[{"id": "c1", "type": "function", "function": {"name": "create_action_plan", "arguments": {"planTitle": "P", "tasksJSON": tasks_str}}}],
            )
            ap_rec["tools"] = copy.deepcopy(TOOL_SPECS)
            ap_in = root / "ap.jsonl"
            ap_out = root / "ap_out.jsonl"
            ap_in.write_text(json.dumps({"synthetic_id": "AP-1", "record": {"messages": ap_rec["messages"], "tools": ap_rec["tools"]}}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                export_dataset(ap_in, ap_out)  # bare Path rejected
            export_dataset([ap_in], ap_out, arguments_format="json_string", unwrap=False)
            ap_exp = json.loads(ap_out.read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("record", ap_exp)
            self.assertIsInstance(json.loads(json.loads(ap_exp["record"]["messages"][2]["tool_calls"][0]["function"]["arguments"])["tasksJSON"]), list)


if __name__ == "__main__":
    unittest.main()
