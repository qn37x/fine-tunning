"""Unit tests for Orbitoa-aligned media preprocessing, ingestion, and synthetic scenes."""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dataset_gen.media import (
    DEFAULT_SUBPROCESS_TIMEOUT_SECONDS,
    MAX_IMAGE_PIXELS,
    MIN_SVG_DIMENSION,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_SCENE_TYPES,
    MediaAsset,
    _escape_xml,
    _truncate_line,
    build_synthetic_svg,
    effective_image_long_edge,
    encode_rgb_png,
    generate_synthetic_image,
    image_batches,
    ingest_media_directory,
    probe_image_dimensions,
    should_use_batched_vision,
    target_dimensions,
)


def _parse_png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise AssertionError("Missing PNG signature")
    offset = 8
    chunks: list[tuple[bytes, bytes]] = []
    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        chunk_type = data[offset + 4 : offset + 8]
        chunk_data = data[offset + 8 : offset + 8 + length]
        expected_crc = struct.unpack(
            ">I", data[offset + 8 + length : offset + 12 + length]
        )[0]
        actual_crc = zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise AssertionError(f"CRC mismatch on chunk {chunk_type!r}")
        chunks.append((chunk_type, chunk_data))
        offset += 12 + length
    return chunks


class TestMediaPolicyAndGeometry(unittest.TestCase):
    def test_supported_extensions_match_orbitoa_contract(self) -> None:
        self.assertEqual(
            SUPPORTED_IMAGE_EXTENSIONS,
            (".png", ".jpg", ".jpeg", ".webp", ".heic"),
        )

    def test_target_dimensions_math(self) -> None:
        # Non-positive inputs return (0, 0)
        for dims in (
            (0, 100, 512),
            (100, 0, 512),
            (100, 100, 0),
            (-10, 100, 512),
            (100, -5, 512),
            (100, 100, -1),
        ):
            with self.subTest(dims=dims):
                self.assertEqual(target_dimensions(*dims), (0, 0))

        # No upscaling
        self.assertEqual(target_dimensions(640, 480, 1024), (640, 480))
        self.assertEqual(target_dimensions(1024, 1024, 1024), (1024, 1024))

        # Aspect-preserving downscaling
        self.assertEqual(target_dimensions(2048, 1024, 1024), (1024, 512))
        self.assertEqual(target_dimensions(1000, 3000, 600), (200, 600))
        self.assertEqual(target_dimensions(4000, 3000, 1024), (1024, 768))

        # Rounding (not truncation) and square > cap
        self.assertEqual(target_dimensions(300, 100, 200), (200, 67))
        self.assertEqual(target_dimensions(2000, 2000, 512), (512, 512))

        # Extreme aspect ratio clamps short edge to >= 1
        self.assertEqual(target_dimensions(10000, 1, 100), (100, 1))
        self.assertEqual(target_dimensions(1, 10000, 100), (1, 100))

        for bad_bool in (True, False):
            with self.assertRaises(ValueError):
                target_dimensions(bad_bool, 100, 512)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                target_dimensions(100, bad_bool, 512)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                target_dimensions(100, 100, bad_bool)  # type: ignore[arg-type]
        for bad_float in (100.5, 512.5):
            with self.assertRaises(ValueError):
                target_dimensions(100, bad_float, 512)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                target_dimensions(100, 100, bad_float)  # type: ignore[arg-type]

    def test_effective_image_long_edge_caps(self) -> None:
        # <= 1 image: safe_base >= 256 (including negative count and exact 256 boundary)
        self.assertEqual(effective_image_long_edge(128, -5), 256)
        self.assertEqual(effective_image_long_edge(128, 0), 256)
        self.assertEqual(effective_image_long_edge(255, 1), 256)
        self.assertEqual(effective_image_long_edge(256, 1), 256)
        self.assertEqual(effective_image_long_edge(257, 1), 257)
        self.assertEqual(effective_image_long_edge(1024, 1), 1024)

        # 2 images: min(safe_base, 512)
        self.assertEqual(effective_image_long_edge(1024, 2), 512)
        self.assertEqual(effective_image_long_edge(400, 2), 400)
        self.assertEqual(effective_image_long_edge(128, 2), 256)

        # 3..4 images: min(safe_base, 384)
        self.assertEqual(effective_image_long_edge(1024, 3), 384)
        self.assertEqual(effective_image_long_edge(1024, 4), 384)
        self.assertEqual(effective_image_long_edge(300, 3), 300)
        self.assertEqual(effective_image_long_edge(128, 4), 256)

        # >= 5 images: min(safe_base, 336)
        self.assertEqual(effective_image_long_edge(1024, 5), 336)
        self.assertEqual(effective_image_long_edge(1024, 12), 336)
        self.assertEqual(effective_image_long_edge(300, 6), 300)
        self.assertEqual(effective_image_long_edge(128, 8), 256)

        for bad_bool in (True, False):
            with self.assertRaises(ValueError):
                effective_image_long_edge(bad_bool, 1)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                effective_image_long_edge(512, bad_bool)  # type: ignore[arg-type]

    def test_should_use_batched_vision(self) -> None:
        for count in (0, 1, 2, 3):
            self.assertFalse(should_use_batched_vision(count))
        for count in (4, 5, 12):
            self.assertTrue(should_use_batched_vision(count))
        for bad_bool in (True, False):
            with self.assertRaises(ValueError):
                should_use_batched_vision(bad_bool)  # type: ignore[arg-type]

    def test_image_batches_and_guards(self) -> None:
        self.assertEqual(image_batches([]), [])
        self.assertEqual(image_batches(["a", "b", "c"], batch_size=1), [["a"], ["b"], ["c"]])
        self.assertEqual(image_batches(["a", "b", "c"], batch_size=2), [["a", "b"], ["c"]])
        self.assertEqual(
            image_batches((f"img{i}" for i in range(5)), batch_size=2),
            [["img0", "img1"], ["img2", "img3"], ["img4"]],
        )
        for bad_items in ("abc.png", b"abc.png", bytearray(b"abc.png")):
            with self.assertRaises(ValueError):
                image_batches(bad_items)  # type: ignore[arg-type]
        for bad_size in (0, -2, True, False):
            with self.assertRaisesRegex(ValueError, r"> 0|integer"):
                image_batches(["a"], batch_size=bad_size)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, r"> 0"):
            image_batches(["a"], batch_size=0)

    def test_media_asset_dataclass(self) -> None:
        asset = MediaAsset(
            filename="note.png",
            relative_path="note.png",
            abs_path="/tmp/note.png",
            source_kind="synthetic",
            scene_type="sticky_note",
            language="en",
            description="Sticky note",
            expected_items=["Buy milk", "Call mom"],
            width=800,
            height=800,
        )
        self.assertEqual(asset.filename, "note.png")
        self.assertEqual(asset.expected_items, ["Buy milk", "Call mom"])
        with self.assertRaises(ValueError):
            MediaAsset(
                filename="x.png",
                relative_path="x.png",
                abs_path="/tmp/x.png",
                source_kind="generated",
                scene_type="sticky_note",
                language="en",
                description="bad",
                expected_items=[],
                width=10,
                height=10,
            )
        with self.assertRaises(ValueError):
            MediaAsset(
                filename="x.png",
                relative_path="x.png",
                abs_path="/tmp/x.png",
                source_kind="real",
                scene_type="real_photo",
                language="en",
                description="bad items",
                expected_items="milk",  # type: ignore[arg-type]
                width=10,
                height=10,
            )


class TestSyntheticSvgAndImages(unittest.TestCase):
    def test_all_five_bilingual_scenes_are_valid_xml_and_escaped(self) -> None:
        self.assertEqual(
            SUPPORTED_SCENE_TYPES,
            (
                "sticky_note",
                "notebook_list",
                "whiteboard_plan",
                "calendar_schedule",
                "errand_receipt",
            ),
        )
        dangerous_title = 'Q4 <Sprint> & "Ops" \'Plan\''
        dangerous_items = [
            "Review <script>alert(1)</script> & logs",
            'Buy "coffee" & oat milk',
            "Fix bug's edge-case > 10ms",
        ]
        for scene in SUPPORTED_SCENE_TYPES:
            for lang in ("en", "es"):
                with self.subTest(scene=scene, lang=lang):
                    svg = build_synthetic_svg(
                        scene_type=scene,
                        title=dangerous_title,
                        items=dangerous_items,
                        language=lang,
                    )
                    self.assertIn("&lt;Sprint&gt;", svg)
                    self.assertIn("&amp;", svg)
                    self.assertIn("&quot;Ops&quot;", svg)
                    self.assertIn("&#x27;Plan&#x27;", svg)
                    self.assertIn("&lt;script&gt;", svg)
                    self.assertIn("&gt;", svg)
                    self.assertNotIn("<script>", svg)
                    root = ET.fromstring(svg)
                    self.assertTrue(root.tag.endswith("svg"))

    def test_calendar_schedule_occupied_vs_free_labels_and_spanish_labels(self) -> None:
        cal_en = build_synthetic_svg(
            "calendar_schedule",
            "Day Plan",
            ["09:00 Meeting", "11:00 Dentist"],
            language="en",
        )
        self.assertIn("Busy / Conflict", cal_en)
        self.assertIn("Scheduled / Flexible", cal_en)
        self.assertIn("Free slot", cal_en)
        # Odd-indexed occupied slot ('11:00 Dentist') must NOT be labeled Free slot
        dentist_idx = cal_en.index("11:00 Dentist")
        next_free_idx = cal_en.index("Free slot")
        self.assertLess(cal_en.index("Scheduled / Flexible"), next_free_idx)
        self.assertGreater(cal_en.index("Scheduled / Flexible"), dentist_idx)

        cal_es = build_synthetic_svg(
            "calendar_schedule",
            "Plan del Día",
            ["09:00 Junta", "11:00 Dentista"],
            language="es",
        )
        self.assertIn("Horario de Hoy", cal_es)
        self.assertIn("Ocupado / Conflicto", cal_es)
        self.assertIn("Programado / Flexible", cal_es)
        self.assertIn("Espacio libre", cal_es)

        self.assertIn("Notas Rápidas", build_synthetic_svg("sticky_note", "Notas", ["A"], language="es"))
        self.assertIn("LISTA DIARIA", build_synthetic_svg("notebook_list", "Lista", ["A"], language="es"))
        self.assertIn("Por Hacer", build_synthetic_svg("whiteboard_plan", "Tablero", ["A"], language="es"))
        receipt_es = build_synthetic_svg("errand_receipt", "Compras", ["Pan"], language="es")
        self.assertIn("LISTA DE MANDADOS", receipt_es)
        self.assertIn("ARTÍCULOS: 1", receipt_es)

    def test_escape_truncate_empty_items_caps_and_dimension_overrides(self) -> None:
        # Control char, DEL, BOM-like/noncharacter, and UTF-16 surrogate stripping
        escaped = _escape_xml("A\x00B\x07C\x1f\x7f\ufffe\uffff\ud800 & 'q' <t>\n\tok")
        self.assertEqual(escaped, "ABC &amp; &#x27;q&#x27; &lt;t&gt;\n\tok")

        # Truncation happens before escaping, and exact length == max_chars is not truncated
        self.assertEqual(_truncate_line("exactly_12ch", max_chars=12), "exactly_12ch")
        truncated = _truncate_line("1234567890 & more", max_chars=12)
        self.assertEqual(truncated, "123456789...")
        self.assertEqual(_escape_xml(_truncate_line("1234567890 & more", max_chars=14)), "1234567890 ...")

        # Language aliases normalize consistently
        for alias, expected_prefix in (("en-US", "Quick Notes"), ("es-MX", "Notas Rápidas"), ("Spanish", "Notas Rápidas")):
            self.assertIn(expected_prefix, build_synthetic_svg("sticky_note", "Note", ["A"], language=alias))

        # Whiteboard headers and milestone markers
        wb_svg = build_synthetic_svg("whiteboard_plan", "Roadmap", ["One", "Two", "Three"], language="en")
        for col in ("To Do", "In Progress", "Milestones", "#1", "#2", "M3"):
            self.assertIn(col, wb_svg)

        # Errand receipt clips footer count at MIN_SVG_DIMENSION=256 when height limits drawing
        clipped_receipt = build_synthetic_svg(
            "errand_receipt",
            "Shop",
            ["Item 1", "Item 2", "Item 3"],
            language="en",
            width=MIN_SVG_DIMENSION,
            height=MIN_SVG_DIMENSION,
        )
        self.assertIn("TOTAL ITEMS: 0", clipped_receipt)

        # Empty items and oversized item lists render valid XML for all scenes
        many_items = [f"Task & item #{i}" for i in range(20)]
        for scene in SUPPORTED_SCENE_TYPES:
            empty_svg = build_synthetic_svg(scene, "Empty", [], language="en")
            ET.fromstring(empty_svg)
            capped_svg = build_synthetic_svg(
                scene,
                "Capped",
                many_items,
                language="en",
                width=MIN_SVG_DIMENSION,
                height=MIN_SVG_DIMENSION,
            )
            root = ET.fromstring(capped_svg)
            self.assertEqual(root.attrib["width"], str(MIN_SVG_DIMENSION))
            self.assertEqual(root.attrib["height"], str(MIN_SVG_DIMENSION))
            for elem in root.iter():
                if elem.tag.endswith("rect"):
                    self.assertGreaterEqual(int(elem.attrib["width"]), 0)
                    self.assertGreaterEqual(int(elem.attrib["height"]), 0)

        for bad_w, bad_h in ((50, 50), (MIN_SVG_DIMENSION - 1, 300), (300, MIN_SVG_DIMENSION - 1)):
            with self.assertRaises(ValueError):
                build_synthetic_svg("sticky_note", "Too small", ["A"], width=bad_w, height=bad_h)

    def test_build_synthetic_svg_validation(self) -> None:
        with self.assertRaises(ValueError):
            build_synthetic_svg("unknown_scene", "Title", ["Item 1"], language="en")
        for bad_title in ("", "   ", 123):
            with self.assertRaises(ValueError):
                build_synthetic_svg("sticky_note", bad_title, ["Item 1"], language="en")  # type: ignore[arg-type]
        for bad_lang in ("fr", "", "   ", 123):
            with self.assertRaises(ValueError):
                build_synthetic_svg("sticky_note", "Title", ["Item 1"], language=bad_lang)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_synthetic_svg("sticky_note", "Title", "bare string", language="en")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_synthetic_svg("sticky_note", "Title", b"bytes", language="en")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_synthetic_svg("sticky_note", "Title", [123], language="en")  # type: ignore[list-item]

    def test_fallback_png_encoder_validity(self) -> None:
        png_bytes = encode_rgb_png(64, 48, fill_rgb=(255, 248, 231))
        self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
        chunks = _parse_png_chunks(png_bytes)
        chunk_types = [t for t, _ in chunks]
        self.assertEqual(chunk_types[0], b"IHDR")
        self.assertEqual(chunk_types[-1], b"IEND")
        self.assertIn(b"IDAT", chunk_types)

        ihdr_w, ihdr_h, depth, color_type, comp, filt, interlace = struct.unpack(
            ">IIBBBBB", chunks[0][1]
        )
        self.assertEqual((ihdr_w, ihdr_h), (64, 48))
        self.assertEqual((depth, color_type, comp, filt, interlace), (8, 2, 0, 0, 0))

        idat_data = b"".join(data for ctype, data in chunks if ctype == b"IDAT")
        raw_scanlines = zlib.decompress(idat_data)
        self.assertEqual(len(raw_scanlines), (1 + 64 * 3) * 48)

        custom_rgb = bytes((10, 20, 30)) * (4 * 3)
        custom_png = encode_rgb_png(4, 3, rgb_bytes=custom_rgb)
        custom_chunks = _parse_png_chunks(custom_png)
        custom_raw = zlib.decompress(custom_chunks[1][1])
        self.assertEqual(len(custom_raw), (1 + 4 * 3) * 3)
        self.assertEqual(custom_raw[0], 0)
        self.assertEqual(custom_raw[1:4], b"\x0a\x14\x1e")

        # Default patterned PNG header row clamps c - 28 / c - 24 at 0 while body row preserves fill_rgb
        clamped_png = encode_rgb_png(4, 8, fill_rgb=(10, 20, 30))
        clamped_raw = zlib.decompress(_parse_png_chunks(clamped_png)[1][1])
        row_stride = 1 + 4 * 3
        self.assertEqual(clamped_raw[1:4], b"\x00\x00\x06")
        self.assertEqual(clamped_raw[row_stride + 1 : row_stride + 4], b"\x0a\x14\x1e")

        with self.assertRaises(ValueError):
            encode_rgb_png(4, 3, rgb_bytes=b"\x00\x01\x02")
        for bad_rgb in ((-1, 0, 0), (0, 256, 0), (True, 0, 0), (0, 0)):
            with self.assertRaises(ValueError):
                encode_rgb_png(4, 3, fill_rgb=bad_rgb)  # type: ignore[arg-type]

    def test_probe_image_dimensions_formats_and_corrupt_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # JPEG SOF0 and SOF2 with APP1 segment, 0xFF padding, and SOS marker
            sof0 = b"\xff\xd8" + b"\xff\xe1\x00\x06abcd" + b"\xff\xff\xc0\x00\x0b\x08\x01\x90\x02\x80\x01\x01\x11\x00" + b"\xff\xda\x00\x04\x00\x00\xff\xd9"
            jpg_sof0 = tmp_dir / "sof0.jpg"
            jpg_sof0.write_bytes(sof0)
            self.assertEqual(probe_image_dimensions(jpg_sof0), (640, 400))

            sof2 = b"\xff\xd8\xff\xc2\x00\x0b\x08\x00\xf0\x01\x40\x01\x01\x11\x00\xff\xd9"
            jpg_sof2 = tmp_dir / "sof2.jpg"
            jpg_sof2.write_bytes(sof2)
            self.assertEqual(probe_image_dimensions(jpg_sof2), (320, 240))

            # JPEG edge/corrupt guards: seg_len < 2, seg_len < 7 SOF, seg_len overflow, fake SOF after SOS, w==0/h==0, bad 3rd byte
            jpeg_corrupts = (
                b"\xff\xd8\xff\xe0\x00",
                b"\xff\xd8\xff\x00\x00",
                b"\xff\xd8\xff\xe0\x00\x01\xff\xd9",
                b"\xff\xd8\xff\xc0\x00\x05\x08\x01\x02",
                b"\xff\xd8\xff\xe1\x00\x50abcd",
                b"\xff\xd8\xff\xda\x00\x04\x00\x00\xff\xc0\x00\x0b\x08\x00\x64\x00\x64\x01\x01\x11\x00",
                b"\xff\xd8\xff\xc0\x00\x0b\x08\x00\x00\x00\x64\x01\x01\x11\x00\xff\xd9",
                b"\xff\xd8\xff\xc0\x00\x0b\x08\x00\x64\x00\x00\x01\x01\x11\x00\xff\xd9",
            )
            for idx, raw_jpg in enumerate(jpeg_corrupts):
                p = tmp_dir / f"corrupt_{idx}.jpg"
                p.write_bytes(raw_jpg)
                self.assertEqual(probe_image_dimensions(p), (0, 0))

            # WebP VP8X, VP8 (including scale bits masked by & 0x3FFF), VP8L, and corrupt headers
            vp8x = b"RIFF\x1e\x00\x00\x00WEBPVP8X\x0a\x00\x00\x00\x00\x00\x00\x00" + (799).to_bytes(3, "little") + (599).to_bytes(3, "little")
            p_vp8x = tmp_dir / "x.webp"
            p_vp8x.write_bytes(vp8x)
            self.assertEqual(probe_image_dimensions(p_vp8x), (800, 600))

            vp8 = b"RIFF\x1e\x00\x00\x00WEBPVP8 \x0a\x00\x00\x00\x00\x00\x00\x9d\x01\x2a" + struct.pack("<HH", 320 | 0xC000, 240 | 0x8000)
            p_vp8 = tmp_dir / "lossy.webp"
            p_vp8.write_bytes(vp8)
            self.assertEqual(probe_image_dimensions(p_vp8), (320, 240))

            bits = (640 - 1) | ((480 - 1) << 14)
            vp8l = b"RIFF\x1a\x00\x00\x00WEBPVP8L\x05\x00\x00\x00\x2f" + bits.to_bytes(4, "little")
            p_vp8l = tmp_dir / "lossless.webp"
            p_vp8l.write_bytes(vp8l)
            self.assertEqual(probe_image_dimensions(p_vp8l), (640, 480))

            for idx, raw_webp in enumerate((
                b"RIFF\x0c\x00\x00\x00WEBPVP8X",
                b"RIFF\x1e\x00\x00\x00WEBPVP8 \x0a\x00\x00\x00\x00\x00\x00\x00\x00\x00" + struct.pack("<HH", 320, 240),
                b"RIFF\x1e\x00\x00\x00WEBPVP8 \x0a\x00\x00\x00\x00\x00\x00\x9d\x01\x2a" + struct.pack("<HH", 0, 240),
                b"RIFF\x1a\x00\x00\x00WEBPVP8L\x05\x00\x00\x00\x00" + bits.to_bytes(4, "little"),
            )):
                p = tmp_dir / f"bad_webp_{idx}.webp"
                p.write_bytes(raw_webp)
                self.assertEqual(probe_image_dimensions(p), (0, 0))

            # Corrupt PNG with zero width
            bad_ihdr = struct.pack(">IIBBBBB", 0, 100, 8, 2, 0, 0, 0)
            bad_png = tmp_dir / "zero_w.png"
            bad_png.write_bytes(b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(bad_ihdr)) + b"IHDR" + bad_ihdr + b"\x00\x00\x00\x00")
            self.assertEqual(probe_image_dimensions(bad_png), (0, 0))

            # Non-image, HEIC, and missing file return (0, 0)
            txt = tmp_dir / "note.txt"
            txt.write_text("hello", encoding="utf-8")
            self.assertEqual(probe_image_dimensions(txt), (0, 0))
            heic = tmp_dir / "photo.heic"
            heic.write_bytes(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1")
            self.assertEqual(probe_image_dimensions(heic), (0, 0))
            self.assertEqual(probe_image_dimensions(tmp_dir / "missing.png"), (0, 0))

            with self.assertRaises(ValueError):
                probe_image_dimensions(b"/tmp/x.png")  # type: ignore[arg-type]

    def test_generate_synthetic_image_png_and_jpeg_and_temp_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            png_path = tmp_dir / "out" / "sticky_es.png"
            asset_png = generate_synthetic_image(
                png_path,
                scene_type="sticky_note",
                title="Pendientes de hoy",
                items=["Comprar café", "Llamar al dentista", "Enviar reporte"],
                language="es",
                max_dimension=512,
            )
            self.assertTrue(png_path.exists())
            self.assertGreater(png_path.stat().st_size, 100)
            self.assertEqual(png_path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(asset_png.source_kind, "synthetic")
            self.assertEqual(asset_png.scene_type, "sticky_note")
            self.assertEqual(asset_png.language, "es")
            self.assertEqual(asset_png.filename, "sticky_es.png")
            self.assertLessEqual(max(asset_png.width, asset_png.height), 512)
            self.assertGreater(min(asset_png.width, asset_png.height), 0)

            jpg_path = tmp_dir / "out" / "whiteboard_en.jpg"
            asset_jpg = generate_synthetic_image(
                jpg_path,
                scene_type="whiteboard_plan",
                title="Sprint 12 Launch",
                items=["Finalize API", "QA smoke test", "Write release notes"],
                language="en",
                max_dimension=640,
            )
            actual_jpg_path = Path(asset_jpg.abs_path)
            self.assertTrue(actual_jpg_path.exists())
            self.assertGreater(actual_jpg_path.stat().st_size, 100)
            # If magick/convert is installed, JPEG magic bytes are present; otherwise fallback PNG
            if shutil.which("magick") or shutil.which("convert"):
                self.assertEqual(actual_jpg_path.suffix, ".jpg")
                self.assertEqual(actual_jpg_path.read_bytes()[:3], b"\xff\xd8\xff")
            else:
                self.assertEqual(actual_jpg_path.suffix, ".png")
                self.assertEqual(actual_jpg_path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertLessEqual(max(asset_jpg.width, asset_jpg.height), 640)

            # Verify no leftover SVG files in output directory
            self.assertEqual(list((tmp_dir / "out").glob("*.svg")), [])

    def test_generate_synthetic_image_fallback_when_no_rasterizer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "fallback_note.png"
            with patch("dataset_gen.media.shutil.which", return_value=None):
                asset = generate_synthetic_image(
                    out_png,
                    scene_type="calendar_schedule",
                    title="Daily Blocks",
                    items=["09:00 Standup", "14:00 Deep work"],
                    language="en",
                    max_dimension=384,
                )
            self.assertTrue(out_png.exists())
            raw = out_png.read_bytes()
            self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
            _parse_png_chunks(raw)
            self.assertEqual(probe_image_dimensions(out_png), (asset.width, asset.height))
            self.assertLessEqual(max(asset.width, asset.height), 384)

            explicit_fb = Path(tmp) / "explicit_fb.png"
            fb_asset = generate_synthetic_image(
                explicit_fb,
                scene_type="notebook_list",
                title="Checklist",
                items=["Task 1"],
                language="en",
                max_dimension=256,
                rasterizer="stdlib",
            )
            self.assertTrue(explicit_fb.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertLessEqual(max(fb_asset.width, fb_asset.height), 256)

            # Fallback on .jpg normalizes output to .png so ingest_media_directory accepts it cleanly
            with patch("dataset_gen.media.shutil.which", return_value=None):
                fb_jpg_dir = Path(tmp) / "fb_interop"
                fb_jpg_asset = generate_synthetic_image(
                    fb_jpg_dir / "note.jpg",
                    scene_type="sticky_note",
                    title="Interop",
                    items=["Task 1", "Task 2"],
                    max_dimension=320,
                )
            self.assertEqual(fb_jpg_asset.filename, "note.png")
            self.assertTrue(Path(fb_jpg_asset.abs_path).exists())
            self.assertFalse((fb_jpg_dir / "note.jpg").exists())
            with patch("dataset_gen.media.shutil.which", return_value=None):
                re_ingested = ingest_media_directory(fb_jpg_dir, Path(tmp) / "fb_ingested")
            self.assertEqual(len(re_ingested), 1)
            self.assertEqual(re_ingested[0].filename, "note.png")

            # Relative vs absolute output_path relative_path behavior and expected_items capping
            prev_cwd = os.getcwd()
            try:
                os.chdir(tmp)
                rel_asset = generate_synthetic_image(
                    Path("rel_dir") / "rel_note.png",
                    scene_type="sticky_note",
                    title="Rel",
                    items=[f"Item {i}" for i in range(10)],
                    rasterizer="fallback",
                )
            finally:
                os.chdir(prev_cwd)
            self.assertEqual(rel_asset.relative_path, "rel_dir/rel_note.png")
            self.assertEqual(len(rel_asset.expected_items), 6)
            self.assertEqual(asset.relative_path, "fallback_note.png")

            with self.assertRaises(ValueError):
                generate_synthetic_image(
                    Path(tmp) / "bad.jpg",
                    scene_type="sticky_note",
                    title="Test",
                    items=["A"],
                    rasterizer="rsvg-convert",
                )

    def test_generate_synthetic_image_subprocess_uses_safe_argv(self) -> None:
        recorded: list[tuple[list[str], dict[str, object]]] = []

        def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            recorded.append((cmd, kwargs))
            # Create the expected output file so probe succeeds
            out_file = Path(cmd[-1]) if cmd[0].endswith(("magick", "convert")) else Path(cmd[cmd.index("-o") + 1])
            out_file.write_bytes(encode_rgb_png(320, 240))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "safe.png"
            with (
                patch("dataset_gen.media.shutil.which", side_effect=lambda name: f"/usr/bin/{name}" if name == "rsvg-convert" else None),
                patch("dataset_gen.media.subprocess.run", side_effect=fake_run),
            ):
                generate_synthetic_image(
                    out_png,
                    scene_type="errand_receipt",
                    title="Groceries",
                    items=["Apples", "Bread"],
                    language="en",
                    max_dimension=512,
                )
        self.assertEqual(len(recorded), 1)
        cmd, kwargs = recorded[0]
        self.assertIsInstance(cmd, list)
        self.assertFalse(kwargs.get("shell", False))
        self.assertIs(kwargs.get("stdin"), subprocess.DEVNULL)
        self.assertEqual(kwargs.get("timeout"), DEFAULT_SUBPROCESS_TIMEOUT_SECONDS)
        # Output path must be resolved to absolute (even for '-lead' filenames) and SVG cleaned up
        out_arg = cmd[cmd.index("-o") + 1]
        self.assertTrue(Path(out_arg).is_absolute())
        svg_arg = Path(cmd[-1])
        self.assertFalse(svg_arg.exists())

    def test_generate_synthetic_image_magick_argv_validation_and_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Filename starting with '-' or containing '%d' must use safe temp filename & coder prefixes
            recorded: list[list[str]] = []

            def fake_magick(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                recorded.append(cmd)
                self.assertEqual(kwargs.get("timeout"), DEFAULT_SUBPROCESS_TIMEOUT_SECONDS)
                self.assertFalse(kwargs.get("shell", False))
                self.assertIs(kwargs.get("stdin"), subprocess.DEVNULL)
                target = Path(cmd[-1].split(":", 1)[1])
                target.write_bytes(b"\xff\xd8\xff\xc0\x00\x0b\x08\x00\xc8\x01\x2c\x01\x01\x11\x00\xff\xd9")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            prev_cwd = os.getcwd()
            try:
                os.chdir(tmp_dir)
                with (
                    patch("dataset_gen.media.shutil.which", side_effect=lambda n: f"/usr/bin/{n}" if n == "magick" else None),
                    patch("dataset_gen.media.subprocess.run", side_effect=fake_magick),
                ):
                    asset = generate_synthetic_image(
                        "-leading-dash.jpg",
                        scene_type="sticky_note",
                        title="Test\ufffe\ud800",
                        items=["Task A\uffff"],
                        max_dimension=400,
                        rasterizer="magick",
                    )
            finally:
                os.chdir(prev_cwd)

            self.assertEqual(len(recorded), 1)
            self.assertIn("-limit", recorded[0])
            svg_arg = next(tok for tok in recorded[0] if tok.startswith("svg:"))
            jpg_arg = recorded[0][-1]
            self.assertTrue(svg_arg.startswith("svg:/"))
            self.assertTrue(jpg_arg.startswith("jpeg:/"))
            self.assertNotIn("-leading-dash", jpg_arg)
            self.assertIn("400x400>", recorded[0])
            self.assertEqual((asset.width, asset.height), (300, 200))

            # Real magick with '%d' in destination filename must not emit stray scene files
            if shutil.which("magick"):
                pct_path = tmp_dir / "real%d.jpg"
                pct_asset = generate_synthetic_image(
                    pct_path,
                    scene_type="sticky_note",
                    title="Percent test",
                    items=["Task 1"],
                    max_dimension=320,
                    rasterizer="magick",
                )
                self.assertEqual(pct_asset.filename, "real%d.jpg")
                self.assertEqual(pct_path.read_bytes()[:3], b"\xff\xd8\xff")
                self.assertFalse((tmp_dir / "real0.jpg").exists())
                self.assertFalse((tmp_dir / "real.jpg").exists())

            # Rasterizer #1 fails (or produces wrong-format bytes), #2 succeeds
            calls_order: list[str] = []

            def fake_fail_then_succeed(cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
                calls_order.append(Path(cmd[0]).name)
                if Path(cmd[0]).name == "rsvg-convert":
                    # Write invalid/corrupt bytes with rc=0 to ensure magic-byte verification rejects it
                    Path(cmd[cmd.index("-o") + 1]).write_bytes(b"NOT_A_PNG")
                    return subprocess.CompletedProcess(cmd, 0)
                Path(cmd[-1].split(":", 1)[1]).write_bytes(encode_rgb_png(250, 250))
                return subprocess.CompletedProcess(cmd, 0)

            chain_out = tmp_dir / "chain.png"
            with (
                patch("dataset_gen.media.shutil.which", side_effect=lambda n: f"/usr/bin/{n}" if n in ("rsvg-convert", "magick") else None),
                patch("dataset_gen.media.subprocess.run", side_effect=fake_fail_then_succeed),
            ):
                chain_asset = generate_synthetic_image(
                    chain_out,
                    scene_type="sticky_note",
                    title="Fallback chain",
                    items=["A"],
                    max_dimension=300,
                )
            self.assertEqual(calls_order, ["rsvg-convert", "magick"])
            self.assertEqual((chain_asset.width, chain_asset.height), (250, 250))

            # Fallback triggers cleanly on TimeoutExpired, non-zero exit, 0-byte output, or stale pre-existing file
            for side_effect in (
                subprocess.TimeoutExpired(["rsvg-convert"], 30),
                lambda cmd, **_: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="err"),
                lambda cmd, **_: (Path(cmd[cmd.index("-o") + 1]).write_bytes(b""), subprocess.CompletedProcess(cmd, 0))[1],
            ):
                out_fb = tmp_dir / "fb.png"
                out_fb.write_bytes(b"STALE_CORRUPT_BYTES")
                with (
                    patch("dataset_gen.media.shutil.which", side_effect=lambda n: "/usr/bin/rsvg-convert" if n == "rsvg-convert" else None),
                    patch("dataset_gen.media.subprocess.run", side_effect=side_effect),
                ):
                    fb_asset = generate_synthetic_image(
                        out_fb,
                        scene_type="sticky_note",
                        title="Timeout test",
                        items=["Task"],
                        max_dimension=300,
                    )
                self.assertTrue(out_fb.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertEqual((fb_asset.width, fb_asset.height), (300, 300))

            # Unsupported extension, scene_type, rasterizer, and missing requested rasterizer
            with self.assertRaises(ValueError):
                generate_synthetic_image(tmp_dir / "x.bmp", scene_type="sticky_note", title="T", items=["A"])
            with self.assertRaises(ValueError):
                generate_synthetic_image(tmp_dir / "x.png", scene_type="bad_scene", title="T", items=["A"])
            with self.assertRaises(ValueError):
                generate_synthetic_image(tmp_dir / "x.png", scene_type="sticky_note", title="T", items=["A"], rasterizer="bad_tool")
            with patch("dataset_gen.media.shutil.which", return_value=None):
                with self.assertRaises(RuntimeError):
                    generate_synthetic_image(tmp_dir / "x.png", scene_type="sticky_note", title="T", items=["A"], rasterizer="magick")


class TestIngestMediaDirectory(unittest.TestCase):
    def test_missing_or_non_dir_and_empty_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_dir = tmp_dir / "out"
            with self.assertRaises(FileNotFoundError):
                ingest_media_directory(tmp_dir / "does_not_exist", out_dir)

            not_a_dir = tmp_dir / "file.txt"
            not_a_dir.write_text("hello", encoding="utf-8")
            with self.assertRaises(NotADirectoryError):
                ingest_media_directory(not_a_dir, out_dir)

            empty_dir = tmp_dir / "empty"
            empty_dir.mkdir()
            with self.assertRaises(NotADirectoryError):
                ingest_media_directory(empty_dir, not_a_dir)
            with self.assertRaises(ValueError):
                ingest_media_directory(empty_dir, empty_dir)
            with self.assertRaises(ValueError):
                ingest_media_directory(empty_dir, b"/tmp/out")  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                ingest_media_directory(empty_dir, "")
            self.assertEqual(ingest_media_directory(empty_dir, out_dir), [])

            # Bare bytes / empty str guards
            with self.assertRaisesRegex(ValueError, r"str or Path"):
                ingest_media_directory(b"/tmp/dir", out_dir)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                ingest_media_directory("", out_dir)
            with self.assertRaisesRegex(ValueError, r"or float"):
                ingest_media_directory(empty_dir, out_dir, jpeg_quality=True)  # type: ignore[arg-type]
            for bad_kwargs in (
                {"max_dimension": 0},
                {"max_images": 0},
                {"jpeg_quality": 0},
                {"jpeg_quality": 0.0},
                {"jpeg_quality": 101},
                {"jpeg_quality": 1.01},
                {"jpeg_quality": 100.0},
                {"jpeg_quality": -0.5},
                {"jpeg_quality": float("nan")},
                {"jpeg_quality": float("inf")},
                {"jpeg_quality": True},
            ):
                with self.subTest(bad_kwargs=bad_kwargs):
                    with self.assertRaises(ValueError):
                        ingest_media_directory(empty_dir, out_dir, **bad_kwargs)  # type: ignore[arg-type]

    def test_filtering_hidden_unsupported_and_max_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "media"
            out_dir = Path(tmp) / "out"
            src_dir.mkdir()
            (src_dir / "nested").mkdir()
            (src_dir / ".hidden_dir").mkdir()

            png_bytes = encode_rgb_png(120, 90)
            (src_dir / ".DS_Store").write_bytes(b"junk")
            (src_dir / ".hidden.png").write_bytes(png_bytes)
            (src_dir / ".hidden_dir" / "secret.png").write_bytes(png_bytes)
            (src_dir / "notes.txt").write_text("not an image", encoding="utf-8")
            (src_dir / "a.png").write_bytes(png_bytes)
            (src_dir / "nested" / "b.PNG").write_bytes(png_bytes)
            (src_dir / "c.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 32)
            (src_dir / "d.heic").write_bytes(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1")
            # Symlink to hidden file must also be filtered out
            os.symlink(src_dir / ".hidden.png", src_dir / "visible_hidden_link.png")

            with patch("dataset_gen.media.shutil.which", return_value=None):
                assets = ingest_media_directory(src_dir, out_dir, max_images=4)

            self.assertEqual(len(assets), 4)
            self.assertEqual(
                [a.relative_path for a in assets],
                ["a.png", "c.jpg", "d.heic", "nested/b.PNG"],
            )
            self.assertTrue((out_dir / "a.png").exists())
            self.assertTrue((out_dir / "c.jpg").exists())
            self.assertTrue((out_dir / "d.heic").exists())
            self.assertTrue((out_dir / "nested" / "b.PNG").exists())
            self.assertFalse((out_dir / ".hidden.png").exists())
            self.assertFalse((out_dir / "visible_hidden_link.png").exists())
            self.assertFalse((out_dir / "notes.txt").exists())
            self.assertEqual((assets[0].width, assets[0].height), (120, 90))
            self.assertEqual((assets[2].width, assets[2].height), (0, 0))
            self.assertEqual((assets[3].width, assets[3].height), (120, 90))

            # Capping at max_images=2 enforces deterministic sorted limit
            with patch("dataset_gen.media.shutil.which", return_value=None):
                capped = ingest_media_directory(src_dir, Path(tmp) / "out_cap", max_images=2)
            self.assertEqual([a.relative_path for a in capped], ["a.png", "c.jpg"])

    def test_rejects_empty_files_and_escaping_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            media_dir = root / "media"
            out_dir = root / "out"
            outside = root / "outside.png"
            outside.write_bytes(encode_rgb_png(64, 64))
            media_dir.mkdir()

            # 0-byte image file must be rejected
            (media_dir / "zero.png").write_bytes(b"")
            with self.assertRaises(ValueError):
                ingest_media_directory(media_dir, out_dir)
            (media_dir / "zero.png").unlink()

            # Escaping file symlink must be rejected
            escape_link = media_dir / "escape.png"
            os.symlink(outside, escape_link)
            with self.assertRaises(ValueError):
                ingest_media_directory(media_dir, out_dir)
            escape_link.unlink()

            # Escaping directory symlink must be rejected
            outside_dir = root / "outside_dir"
            outside_dir.mkdir()
            (outside_dir / "leak.png").write_bytes(encode_rgb_png(32, 32))
            dir_link = media_dir / "dir_link"
            os.symlink(outside_dir, dir_link)
            with self.assertRaises(ValueError):
                ingest_media_directory(media_dir, out_dir)
            dir_link.unlink()

            # Broken symlink must be rejected
            broken_link = media_dir / "broken.png"
            os.symlink(media_dir / "does_not_exist.png", broken_link)
            with self.assertRaises(ValueError):
                ingest_media_directory(media_dir, out_dir)
            broken_link.unlink()

            # Symlink pointing to non-image file inside media_dir must be rejected
            notes = media_dir / "notes.txt"
            notes.write_text("plain text", encoding="utf-8")
            fake_link = media_dir / "fake.png"
            os.symlink(notes, fake_link)
            with self.assertRaises(ValueError):
                ingest_media_directory(media_dir, out_dir)
            fake_link.unlink()
            notes.unlink()

            # Non-image polyglot, mismatched valid magic bytes, non-HEIC ftyp, and bad JPEG 3rd byte must be rejected
            for bad_name, bad_payload in (
                ("masquerade.png", b"<svg>not a png</svg>"),
                ("png_in_jpg.jpg", encode_rgb_png(16, 16)),
                ("mp4_in_heic.heic", b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42"),
                ("bad_jpg.jpg", b"\xff\xd8\x00\xe0" + b"\x00" * 16),
            ):
                bad_file = media_dir / bad_name
                bad_file.write_bytes(bad_payload)
                with self.assertRaises(ValueError):
                    ingest_media_directory(media_dir, out_dir)
                bad_file.unlink()

            # Decompression bomb exceeding MAX_IMAGE_PIXELS must be rejected
            bomb_ihdr = struct.pack(">IIBBBBB", 10000, 10000, 8, 2, 0, 0, 0)
            self.assertGreater(10000 * 10000, MAX_IMAGE_PIXELS)
            bomb_png = media_dir / "bomb.png"
            bomb_png.write_bytes(
                b"\x89PNG\r\n\x1a\n"
                + struct.pack(">I", len(bomb_ihdr))
                + b"IHDR"
                + bomb_ihdr
                + struct.pack(">I", zlib.crc32(b"IHDR" + bomb_ihdr) & 0xFFFFFFFF)
            )
            with self.assertRaises(ValueError):
                ingest_media_directory(media_dir, out_dir)
            bomb_png.unlink()

            # Internal directory symlink inside media_dir does not cause cycles
            real_sub = media_dir / "sub"
            real_sub.mkdir()
            loop_link = real_sub / "loop"
            os.symlink(media_dir, loop_link)

            # Internal file symlink staying inside media_dir is allowed
            real_img = media_dir / "real.png"
            real_img.write_bytes(encode_rgb_png(80, 60))
            safe_link = media_dir / "alias.png"
            os.symlink(real_img, safe_link)
            with patch("dataset_gen.media.shutil.which", return_value=None):
                assets = ingest_media_directory(media_dir, out_dir)
            self.assertEqual([a.filename for a in assets], ["alias.png", "real.png"])

            # Escaping symlink inside output_images_dir must be rejected
            evil_out = root / "evil_out"
            evil_out.mkdir()
            os.symlink(outside, evil_out / "real.png")
            with self.assertRaises(ValueError):
                ingest_media_directory(media_dir, evil_out)

    def test_ingest_downscales_with_magick_or_runner_and_copy_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            media_dir = root / "media"
            out_dir = root / "out"
            media_dir.mkdir()

            # Large 1600x800 PNG (exceeds max_dimension=512)
            src_png = media_dir / "big.png"
            src_png.write_bytes(encode_rgb_png(1600, 800))

            if shutil.which("magick") or shutil.which("convert"):
                assets = ingest_media_directory(
                    media_dir, out_dir, max_dimension=512, jpeg_quality=82
                )
                self.assertEqual(len(assets), 1)
                self.assertEqual((assets[0].width, assets[0].height), (512, 256))
                self.assertEqual(probe_image_dimensions(out_dir / "big.png"), (512, 256))

            # Custom runner receives safe temp paths, resource limits, coder prefixes (even if magick not on PATH)
            seen_cmds: list[list[str]] = []

            def fake_runner(cmd: list[str]) -> SimpleNamespace:
                seen_cmds.append(cmd)
                src_raw = next(a for a in cmd if a.startswith("png:/") and a.endswith("[0]"))
                src_arg = src_raw.split(":", 1)[1].removesuffix("[0]")
                dst_arg = cmd[-1].split(":", 1)[1]
                shutil.copy2(src_arg, dst_arg)
                return SimpleNamespace(returncode=0)

            out_dir_2 = root / "out2"
            with patch("dataset_gen.media.shutil.which", return_value=None):
                assets_2 = ingest_media_directory(
                    media_dir,
                    out_dir_2,
                    max_dimension=384,
                    jpeg_quality=0.82,
                    runner=fake_runner,
                )
            self.assertEqual(len(assets_2), 1)
            self.assertEqual(len(seen_cmds), 1)
            self.assertIn("-limit", seen_cmds[0])
            self.assertIn("area", seen_cmds[0])
            self.assertIn("-strip", seen_cmds[0])
            input_arg = next(a for a in seen_cmds[0] if a.startswith("png:/") and a.endswith("[0]"))
            self.assertTrue(input_arg.startswith("png:/"))
            self.assertTrue(seen_cmds[0][-1].startswith("png:/"))
            self.assertIn("384x384>", seen_cmds[0])
            self.assertEqual(seen_cmds[0][seen_cmds[0].index("-quality") + 1], "82")

            # jpeg_quality boundaries (1, 1.0->100, 100->100) and fallback on rc!=0, 0-byte, corrupt-magic, or TimeoutExpired
            for q_val, expected_q in ((1, "1"), (1.0, "100"), (100, "100")):
                q_cmds: list[list[str]] = []
                out_q = root / f"out_q_{expected_q}_{type(q_val).__name__}"
                with patch("dataset_gen.media.shutil.which", side_effect=lambda n: "/usr/bin/convert" if n == "convert" else None):
                    ingest_media_directory(
                        media_dir,
                        out_q,
                        jpeg_quality=q_val,
                        runner=lambda c, acc=q_cmds: (acc.append(c), SimpleNamespace(returncode=1))[1],
                    )
                self.assertEqual(q_cmds[0][q_cmds[0].index("-quality") + 1], expected_q)
                self.assertTrue((out_q / "big.png").exists())
                self.assertEqual(probe_image_dimensions(out_q / "big.png"), (1600, 800))

            for bad_runner in (
                lambda c: (Path(c[-1].split(":", 1)[1]).write_bytes(b""), SimpleNamespace(returncode=0))[1],
                lambda c: (Path(c[-1].split(":", 1)[1]).write_bytes(b"CORRUPT"), SimpleNamespace(returncode=0))[1],
                lambda c: (_ for _ in ()).throw(subprocess.TimeoutExpired(c, 30)),
            ):
                out_fb = root / "out_runner_fb"
                ingest_media_directory(media_dir, out_fb, runner=bad_runner)
                self.assertEqual(probe_image_dimensions(out_fb / "big.png"), (1600, 800))

            # Filename with '%d' must not trigger ImageMagick scene expansion
            if shutil.which("magick"):
                pct_media = root / "pct_media"
                pct_out = root / "pct_out"
                pct_media.mkdir()
                (pct_media / "a%d.png").write_bytes(encode_rgb_png(1200, 600))
                pct_assets = ingest_media_directory(pct_media, pct_out, max_dimension=400)
                self.assertEqual(len(pct_assets), 1)
                self.assertEqual((pct_assets[0].width, pct_assets[0].height), (400, 200))
                self.assertFalse((pct_out / "a0.png").exists())
                self.assertFalse((pct_media / "a0.png").exists())

            # Nested output_images_dir inside media_dir is excluded from re-ingestion
            nested_out = media_dir / "processed"
            with patch("dataset_gen.media.shutil.which", return_value=None):
                first_pass = ingest_media_directory(media_dir, nested_out)
                second_pass = ingest_media_directory(media_dir, nested_out)
            self.assertEqual(len(first_pass), 1)
            self.assertEqual(len(second_pass), 1)

    def test_large_metadata_jpeg_stream_probe_and_pixel_ceiling(self) -> None:
        import struct

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Construct a valid JPEG with >1.1 MiB of COM segments before SOF0 (8000x8001 > MAX_IMAGE_PIXELS)
            chunks = [b"\xff\xd8"]
            com_payload = b"A" * 65000
            for _ in range(18):
                chunks.append(b"\xff\xfe" + struct.pack(">H", len(com_payload) + 2) + com_payload)
            sof_body = struct.pack(">BHHB", 8, 8001, 8000, 1) + b"\x01\x11\x00"
            chunks.append(b"\xff\xc0" + struct.pack(">H", len(sof_body) + 2) + sof_body)
            chunks.append(b"\xff\xd9")

            bomb_jpg = root / "bomb.jpg"
            bomb_jpg.write_bytes(b"".join(chunks))
            self.assertEqual(probe_image_dimensions(bomb_jpg), (8000, 8001))

            out_dir = root / "out"
            with self.assertRaisesRegex(ValueError, "pixel ceiling"):
                ingest_media_directory(root, out_dir)

            with self.assertRaisesRegex(ValueError, "MAX_IMAGE_PIXELS"):
                encode_rgb_png(8001, 8000)

            from dataset_gen.media import MediaAsset

            with self.assertRaises(ValueError):
                MediaAsset("a.png", "a.png", "/tmp/a.png", "synthetic", "sticky_note", "en", "d", [123])  # type: ignore[list-item]
            with self.assertRaises(ValueError):
                MediaAsset("a.png", "a.png", "/tmp/a.png", "synthetic", "sticky_note", "en", "d", [], width=-1)


if __name__ == "__main__":
    unittest.main()
