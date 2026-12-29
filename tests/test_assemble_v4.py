"""Unit tests for scripts/assemble_v4.py frontier v4 pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from dataset_gen.contracts import TOOL_SPECS, get_system_prompt
from scripts.assemble_v4 import (
    HybridDedupeIndex,
    check_grammar_and_brand_defects,
    degrade_image_photorealistic,
    enforce_opener_cap,
    is_legacy_orb_record,
    to_stage1_text_mlx_record,
    to_stage2_vlm_mlx_record,
    validate_exported_jsonl_schema,
)


def _sample_text_record(
    user_text: str = "Agrega revisar el contrato del estudio mañana a las 10.",
    assistant_text: str = "Listo, agendé revisar el contrato del estudio mañana a las 10:00.",
    call_id: str = "call_v4_001",
    color_hex: str = "#FFF8E7",
) -> dict:
    return {
        "behavior_tag": "should_be_stripped_on_export",
        "messages": [
            {"role": "system", "content": get_system_prompt("companion", "Spanish", brand="livii")},
            {"role": "user", "content": user_text},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "create_task",
                            "arguments": {"title": "Revisar contrato", "colorHex": color_hex, "durationMinutes": 35},
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "name": "create_task", "content": '{"status":"created"}'},
            {"role": "assistant", "content": assistant_text},
        ],
        "tools": TOOL_SPECS,
    }


def _sample_vlm_record(image_rel: str = "media_images/sample.png") -> dict:
    return {
        "behavior_tag": "media_batched_map_reduce",
        "modality": "vlm_direct",
        "images": [image_rel],
        "messages": [
            {"role": "system", "content": get_system_prompt("companion", "English", brand="livii")},
            {"role": "user", "content": "Extract tasks from this sticky note."},
            {"role": "assistant", "content": "I captured the tasks from your note."},
        ],
        "tools": TOOL_SPECS,
    }


class AssembleV4Tests(unittest.TestCase):
    def test_strips_behavior_tag_and_exports_homogeneous_stage1_and_stage2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            s1_path = tmp_dir / "stage1_text_train_mlx.jsonl"
            s2_path = tmp_dir / "stage2_vlm_train_mlx.jsonl"

            s1 = to_stage1_text_mlx_record(_sample_text_record())
            s2 = to_stage2_vlm_mlx_record(_sample_vlm_record())

            self.assertNotIn("behavior_tag", s1)
            self.assertNotIn("images", s1)
            self.assertNotIn("behavior_tag", s2)
            self.assertNotIn("modality", s2)

            s1_path.write_text(json.dumps(s1, ensure_ascii=False) + "\n", encoding="utf-8")
            s2_path.write_text(json.dumps(s2, ensure_ascii=False) + "\n", encoding="utf-8")

            res1 = validate_exported_jsonl_schema(s1_path, expected_stage="stage1_text")
            res2 = validate_exported_jsonl_schema(s2_path, expected_stage="stage2_vlm")
            self.assertTrue(res1["pyarrow_ok"])
            self.assertTrue(res2["pyarrow_ok"])
            self.assertEqual(res1["rows"], 1)
            self.assertEqual(res2["rows"], 1)

    def test_grammar_and_brand_defect_filters(self) -> None:
        clean = _sample_text_record()
        self.assertEqual(check_grammar_and_brand_defects(clean), [])

        purple = _sample_text_record(color_hex="#E8E2FF")
        self.assertIn("forbidden_color:#E8E2FF", check_grammar_and_brand_defects(purple))

        double_verb = _sample_text_record(user_text="Add a task to add a task to buy coffee.")
        self.assertIn("en_double_add_task", check_grammar_and_brand_defects(double_verb))

        de_el = _sample_text_record(user_text="Organiza el plan de el mostrador para hoy.")
        self.assertIn("es_de_el", check_grammar_and_brand_defects(de_el))

        brand_leak = _sample_text_record(assistant_text="Soy Neblii y ya guardé tu tarea.")
        self.assertIn("forbidden_brand_leak", check_grammar_and_brand_defects(brand_leak))

        gemma_leak = _sample_text_record(assistant_text="Powered by Gemma on your device.")
        self.assertIn("forbidden_brand_leak", check_grammar_and_brand_defects(gemma_leak))

    def test_legacy_orb_detection(self) -> None:
        self.assertTrue(is_legacy_orb_record(_sample_text_record(call_id="call_ORB-00123")))
        self.assertFalse(is_legacy_orb_record(_sample_text_record(call_id="call_v4_00123")))

    def test_hybrid_dedupe_blocks_near_duplicates(self) -> None:
        idx = HybridDedupeIndex(jaccard_threshold=0.35, cosine_threshold=0.85)
        r1 = _sample_text_record(user_text="Help me add count daily cash box and set tomorrow's change at the farmers market")
        r2 = _sample_text_record(user_text="Help me add count daily cash box and set tomorrow's change at the tent")
        r3 = _sample_text_record(user_text="Planifica mi ruta de entregas médicas del jueves por la mañana")

        idx.add(r1, source="train:0")
        is_dup_2, reason_2, _ = idx.check(r2)
        is_dup_3, _, _ = idx.check(r3)
        self.assertTrue(is_dup_2, f"Expected near duplicate to be blocked, got {reason_2}")
        self.assertFalse(is_dup_3)

    def test_opener_cap_enforces_one_percent(self) -> None:
        rows = [
            _sample_text_record(assistant_text=f"Listo dividí todo en {i} pasos simples.")
            for i in range(10)
        ] + [
            _sample_text_record(assistant_text=f"Opción única número {i} para tu agenda de hoy.")
            for i in range(90)
        ]
        kept, dropped = enforce_opener_cap(rows, max_share=0.01, min_cap=1)
        self.assertEqual(dropped, 9)
        self.assertEqual(len(kept), 91)

    def test_photorealistic_degradation_produces_valid_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "clean.png"
            dst = Path(tmp) / "degraded.jpg"
            Image.new("RGB", (256, 256), color=(250, 246, 232)).save(src)
            out = degrade_image_photorealistic(src, dst, seed=7)
            self.assertTrue(out.exists())
            with Image.open(out) as im:
                self.assertEqual(im.size, (256, 256))


if __name__ == "__main__":
    unittest.main()


class V4ContractAndBackendTests(unittest.TestCase):
    def test_b01_and_b02_pass_canonical_9tool_contract(self) -> None:
        from dataset_gen.validator import validate_record

        for rel in (
            "generated/v4/b01_tool_error_recovery/text_examples.jsonl",
            "generated/v4/b02_tool_self_recovery/text_examples.jsonl",
        ):
            path = Path(rel)
            if not path.exists():
                continue
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertGreater(len(rows), 0)
            for idx, row in enumerate(rows):
                rec = row.get("record", row)
                res = validate_record(rec)
                self.assertTrue(res.ok, f"{rel} row {idx} failed validation: {res.errors}")
                self.assertEqual(res.errors, [])

    def test_agy_client_gemini_api_backend_parses_json(self) -> None:
        from unittest.mock import patch
        from dataset_gen.agy_client import AgyClient

        class _FakeHTTPResp:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self) -> bytes:
                return json.dumps({
                    "candidates": [{"content": {"parts": [{"text": "{\"ok\": true, \"records\": []}"}]}}],
                    "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 8, "totalTokenCount": 20},
                }).encode("utf-8")

        client = AgyClient(model="gemini-2.5-pro", backend="gemini-api", api_key="test-key")
        self.assertEqual(client.resolved_backend, "gemini-api")
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResp()):
            resp = client.generate_json("Return JSON")
        self.assertEqual(resp.status, "SUCCESS")
        self.assertEqual(resp.parsed_json, {"ok": True, "records": []})
        self.assertEqual(resp.usage["total_tokens"], 20)

    def test_agy_client_vertex_ai_backend(self) -> None:
        from unittest.mock import patch
        from dataset_gen.agy_client import AgyClient

        class _FakeHTTPResp:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self) -> bytes:
                return json.dumps({
                    "candidates": [{"content": {"parts": [{"text": "{\"records\": [{\"id\": 1}]}"}]}}],
                    "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
                }).encode("utf-8")

        client = AgyClient(model="gemini-4-neon-high", backend="vertex-ai", api_key="vx-test-key")
        self.assertEqual(client.resolved_backend, "vertex-ai")
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResp()) as mocked:
            resp = client.generate_json("Return JSON")
            req = mocked.call_args[0][0]
            self.assertIn("aiplatform.googleapis.com/v1/publishers/google/models/gemini-4-neon-high:generateContent", req.full_url)
        self.assertEqual(resp.status, "SUCCESS")
        self.assertEqual(resp.parsed_json, {"records": [{"id": 1}]})

