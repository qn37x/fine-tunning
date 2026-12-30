"""Tests for b30_real_iphone_vlm ingestion pipeline and Stage-2 VLM notebook cell."""

from __future__ import annotations

import ast
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
INGEST_PATH = REPO_ROOT / "generated/v4/b30_real_iphone_vlm/ingest_real_iphone_vlm.py"
NOTEBOOK_PATH = REPO_ROOT / "notebooks/livii_v4_lora_bf16_colab.ipynb"


def _load_ingest_module():
    spec = importlib.util.spec_from_file_location("ingest_real_iphone_vlm", INGEST_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestB30RealIphoneVLM(unittest.TestCase):
    def test_preprocess_iphone_photo_exact_1024_direct_and_512_batch(self) -> None:
        mod = _load_ingest_module()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "sample_iphone.png"
            # Simulate a 3024x4032 portrait iPhone photo
            Image.new("RGB", (3024, 4032), (120, 110, 100)).save(src, format="PNG")

            dst_direct = tmp / "out_direct.jpg"
            meta_direct = mod.preprocess_iphone_photo(src, dst_direct, modality="vlm_direct")
            self.assertEqual(max(meta_direct["width"], meta_direct["height"]), 1024)
            self.assertEqual(meta_direct["jpeg_quality"], 82)
            with Image.open(dst_direct) as im_d:
                self.assertEqual(im_d.format, "JPEG")
                self.assertEqual(max(im_d.size), 1024)
                self.assertEqual(len(im_d.getexif()), 0)

            dst_batch = tmp / "out_batch.jpg"
            meta_batch = mod.preprocess_iphone_photo(src, dst_batch, modality="vlm_map_reduce_batch")
            self.assertEqual(max(meta_batch["width"], meta_batch["height"]), 512)
            self.assertEqual(meta_batch["jpeg_quality"], 82)
            with Image.open(dst_batch) as im_b:
                self.assertEqual(im_b.format, "JPEG")
                self.assertEqual(max(im_b.size), 512)

    def test_ingest_manifest_end_to_end_honest_abstention(self) -> None:
        mod = _load_ingest_module()
        with tempfile.TemporaryDirectory() as td:
            batch_dir = Path(td)
            raw_dir = batch_dir / "raw_photos"
            raw_dir.mkdir(parents=True)
            Image.new("RGB", (2000, 1500), (60, 55, 50)).save(raw_dir / "IMG_9999.jpg", format="JPEG")

            manifest = {
                "schema_version": "1.0",
                "entries": [
                    {
                        "synthetic_id": "V4-B30-TEST-REAL-01",
                        "raw_photo": "IMG_9999.jpg",
                        "image_filename": "test_real_512.jpg",
                        "target_split": "test_ood",
                        "language": "es-MX",
                        "modality": "vlm_map_reduce_batch",
                        "category": "illegible_512px_honest",
                        "behavior_tag": "real_iphone_illegible_512px_honest_es",
                        "anchor_date": "2026-07-15",
                        "user_prompt": (
                            "Batch 1 of 2 (1 photo(s)).\n"
                            "User request: Lee la hora exacta de este recibo.\n"
                            "List concise, factual bullet points of every relevant object, area, visible text, "
                            "or needed action you observe in these photos. Use the same language as the user request. No preamble."
                        ),
                        "action": "abstain_illegible",
                        "assistant_reply": "- Foto borrosa con reflejo.\n- La hora es ilegible en 512px; requiere confirmación sin adivinar.",
                    }
                ],
            }
            manifest_path = batch_dir / "real_photos_manifest.json"
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

            count = mod.ingest_manifest(manifest_path, batch_dir=batch_dir)
            self.assertEqual(count, 1)
            out_img = batch_dir / "images/test_real_512.jpg"
            self.assertTrue(out_img.exists())
            with Image.open(out_img) as im:
                self.assertEqual(max(im.size), 512)
            rows = [json.loads(l) for l in (batch_dir / "media_examples.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["provenance"], "real_iphone_photo:b30_real_iphone_vlm")

    def test_stage2_vlm_test_ood_reaches_at_least_60_rows(self) -> None:
        ood_path = REPO_ROOT / "generated/v4_1/exports/stage2_vlm_test_ood_mlx.jsonl"
        rows = [json.loads(l) for l in ood_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertGreaterEqual(len(rows), 60)

        # Verify honest abstention rows exist without hallucinated tool calls
        abstention_rows = [
            r for r in rows
            if any(any(k in str(m.get("content", "")).lower() for k in ("ilegible", "unreadable", "illegible", "borros", "too blurry", "washes out", "impiden leer", "specular glare hides")) for m in r["messages"] if m.get("role") == "assistant")
        ]
        self.assertGreaterEqual(len(abstention_rows), 7)
        for r in abstention_rows:
            for m in r["messages"]:
                self.assertFalse(m.get("tool_calls"), "Illegible abstention row must not hallucinate tool calls.")

    def test_colab_notebook_stage2_vlm_cell_contracts(self) -> None:
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        code_cells = [
            "".join(line for line in c["source"] if not line.lstrip().startswith("!"))
            for c in nb["cells"]
            if c["cell_type"] == "code"
        ]
        for src in code_cells:
            ast.parse(src)

        stage2_cells = [s for s in code_cells if "RUN_STAGE2_VLM" in s]
        self.assertEqual(len(stage2_cells), 1)
        s2 = stage2_cells[0]
        for expected in (
            "AutoProcessor",
            "DIRECT_MAX_SIDE = 1024",
            "BATCH_MAX_SIDE = 512",
            "JPEG_QUALITY = 82",
            "<|image_pad|>",
            "stage2_vlm_train_mlx.jsonl",
            "stage2_vlm_valid_mlx.jsonl",
            "stage2_vlm_test_ood_mlx.jsonl",
            "labels = [-100]",
        ):
            self.assertIn(expected, s2)


if __name__ == "__main__":
    unittest.main()
