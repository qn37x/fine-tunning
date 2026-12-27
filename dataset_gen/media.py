"""Orbitoa-aligned media preprocessing, real media ingestion, and synthetic scenes."""

from __future__ import annotations

from dataclasses import dataclass, field
import html
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
from typing import Any, Callable, Iterable, Sequence, TypeVar
import zlib

from dataset_gen.contracts import MODEL_PROFILE

T = TypeVar("T")

SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".heic")
SUPPORTED_SCENE_TYPES: tuple[str, ...] = (
    "sticky_note",
    "notebook_list",
    "whiteboard_plan",
    "calendar_schedule",
    "errand_receipt",
)

_SCENE_BASE_DIMENSIONS: dict[str, tuple[int, int]] = {
    "sticky_note": (800, 800),
    "notebook_list": (768, 1024),
    "whiteboard_plan": (1024, 680),
    "calendar_schedule": (800, 1024),
    "errand_receipt": (640, 1024),
}

_SCENE_FALLBACK_COLORS: dict[str, tuple[int, int, int]] = {
    "sticky_note": (255, 244, 184),
    "notebook_list": (255, 253, 247),
    "whiteboard_plan": (248, 250, 252),
    "calendar_schedule": (244, 248, 255),
    "errand_receipt": (250, 249, 245),
}

_LANGUAGE_ALIASES: dict[str, str] = {
    "en": "en",
    "en-us": "en",
    "en-gb": "en",
    "english": "en",
    "es": "es",
    "es-mx": "es",
    "es-es": "es",
    "spanish": "es",
}

_VALID_SOURCE_KINDS: frozenset[str] = frozenset(("real", "synthetic"))
_VALID_RASTERIZERS: frozenset[str] = frozenset(
    ("rsvg-convert", "magick", "convert", "fallback", "stdlib")
)
DEFAULT_SUBPROCESS_TIMEOUT_SECONDS = 30.0
MIN_SVG_DIMENSION = 256
MAX_IMAGE_PIXELS = 64_000_000
_IMAGEMAGICK_LIMIT_ARGS: tuple[str, ...] = (
    "-limit",
    "memory",
    "256MiB",
    "-limit",
    "map",
    "512MiB",
    "-limit",
    "disk",
    "512MiB",
    "-limit",
    "width",
    "16384",
    "-limit",
    "height",
    "16384",
    "-limit",
    "area",
    "64MP",
    "-limit",
    "time",
    "30",
)
_SCENE_ITEM_CAPS: dict[str, int] = {
    "sticky_note": 6,
    "notebook_list": 10,
    "whiteboard_plan": 9,
    "calendar_schedule": 7,
    "errand_receipt": 12,
}
_EXT_TO_CODER: dict[str, str] = {
    ".png": "png",
    ".jpg": "jpeg",
    ".jpeg": "jpeg",
    ".webp": "webp",
    ".heic": "heic",
}
_HEIC_BRANDS: frozenset[bytes] = frozenset(
    (
        b"heic",
        b"heix",
        b"hevc",
        b"hevx",
        b"mif1",
        b"msf1",
        b"heim",
        b"heis",
        b"hevm",
        b"hevs",
    )
)
_XML_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff\ufffe\uffff]")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_JPEG_SOF_MARKERS: frozenset[int] = frozenset(
    (
        0xC0,
        0xC1,
        0xC2,
        0xC3,
        0xC5,
        0xC6,
        0xC7,
        0xC9,
        0xCA,
        0xCB,
        0xCD,
        0xCE,
        0xCF,
    )
)


@dataclass
class MediaAsset:
    """Metadata and dimensions describing an ingested or synthetic visual asset."""

    filename: str
    relative_path: str
    abs_path: str
    source_kind: str
    scene_type: str
    language: str
    description: str
    expected_items: list[str] = field(default_factory=list)
    width: int = 0
    height: int = 0

    def __post_init__(self) -> None:
        if self.source_kind not in _VALID_SOURCE_KINDS:
            raise ValueError(
                f"source_kind must be one of {sorted(_VALID_SOURCE_KINDS)}, got {self.source_kind!r}"
            )
        if isinstance(self.expected_items, (str, bytes, bytearray)):
            raise ValueError("expected_items must be a list of strings, not bare str/bytes")
        validated_items: list[str] = []
        for item in self.expected_items:
            if not isinstance(item, str):
                raise ValueError(f"expected_items entries must be strings, got {type(item).__name__}")
            validated_items.append(item)
        self.expected_items = validated_items
        if isinstance(self.width, bool) or not isinstance(self.width, int) or self.width < 0:
            raise ValueError(f"width must be a non-negative int, got {self.width!r}")
        if isinstance(self.height, bool) or not isinstance(self.height, int) or self.height < 0:
            raise ValueError(f"height must be a non-negative int, got {self.height!r}")


def _validate_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    return value


def _validate_positive_int(value: Any, name: str) -> int:
    parsed = _validate_int(value, name)
    if parsed <= 0:
        raise ValueError(f"{name} must be > 0, got {parsed}")
    return parsed


def _validate_path_arg(value: str | Path, name: str) -> Path:
    if isinstance(value, Path):
        text = str(value)
    elif isinstance(value, str):
        text = value
    else:
        raise ValueError(f"{name} must be a str or Path, got {type(value).__name__}")
    if "\x00" in text or not text.strip():
        raise ValueError(f"{name} must be a non-empty path without NUL bytes")
    return Path(text)


def _validate_jpeg_quality(quality: int | float) -> int:
    if isinstance(quality, bool) or not isinstance(quality, (int, float)):
        raise ValueError("jpeg_quality must be an int in 1..100 or float in (0.0, 1.0]")
    if isinstance(quality, float):
        if not math.isfinite(quality) or not (0.0 < quality <= 1.0):
            raise ValueError(
                f"jpeg_quality float must be in (0.0, 1.0], got {quality}"
            )
        return max(1, min(100, round(quality * 100)))
    if not (1 <= quality <= 100):
        raise ValueError(f"jpeg_quality must be in 1..100, got {quality}")
    return quality


def _normalize_language(language: str) -> str:
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language must be a non-empty string")
    normalized = _LANGUAGE_ALIASES.get(language.strip().lower())
    if normalized is None:
        raise ValueError(f"Unsupported language {language!r}; expected English or Spanish")
    return normalized


def _coerce_items(items: Sequence[str] | Iterable[str]) -> list[str]:
    if isinstance(items, (str, bytes, bytearray)):
        raise ValueError("items must be a sequence of strings, not bare str/bytes")
    result: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise ValueError(f"Each item must be a string, got {type(item).__name__}")
        result.append(item)
    return result


def target_dimensions(width: int, height: int, max_dimension: int) -> tuple[int, int]:
    """Return aspect-preserving dimensions capped at `max_dimension` without upscaling."""
    w = _validate_int(width, "width")
    h = _validate_int(height, "height")
    cap = _validate_int(max_dimension, "max_dimension")
    if w <= 0 or h <= 0 or cap <= 0:
        return (0, 0)
    if max(w, h) <= cap:
        return (w, h)
    if w >= h:
        return (cap, max(1, round(h * cap / w)))
    return (max(1, round(w * cap / h)), cap)


def effective_image_long_edge(base_long_edge: int, image_count: int) -> int:
    """Mirror LiviiInferenceResourcePolicy thermal/multi-image long-edge caps."""
    safe_base = max(256, _validate_int(base_long_edge, "base_long_edge"))
    count = _validate_int(image_count, "image_count")
    if count <= 1:
        return safe_base
    if count == 2:
        return min(safe_base, 512)
    if count <= 4:
        return min(safe_base, 384)
    return min(safe_base, 336)


def should_use_batched_vision(image_count: int) -> bool:
    """Return True when image count meets or exceeds the batched map-reduce threshold."""
    count = _validate_int(image_count, "image_count")
    return count >= int(MODEL_PROFILE["batch_image_threshold"])


def image_batches(items: Iterable[T], batch_size: int = 2) -> list[list[T]]:
    """Split an iterable of media items into fixed-size batches."""
    if isinstance(items, (str, bytes, bytearray)):
        raise ValueError("items must be an iterable of media items, not bare str/bytes")
    size = _validate_positive_int(batch_size, "batch_size")
    materialized = list(items)
    return [materialized[i : i + size] for i in range(0, len(materialized), size)]


def _escape_xml(text: str) -> str:
    cleaned = _XML_CONTROL_RE.sub("", text)
    return html.escape(cleaned, quote=True)


def _truncate_line(text: str, max_chars: int = 44) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[: max_chars - 3]}..."


def _svg_wrap(width: int, height: int, body: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
        f"{body}\n"
        "</svg>"
    )


def _render_sticky_note_svg(
    title: str, items: list[str], lang: str, width: int, height: int
) -> str:
    subtitle = "Notas Rápidas" if lang == "es" else "Quick Notes"
    safe_title = _escape_xml(_truncate_line(title, 34))
    note_items = items[:6]
    lines: list[str] = [
        f'<rect width="{width}" height="{height}" fill="#EDEAE4"/>',
        f'<rect x="70" y="74" width="{width - 130}" height="{height - 130}" rx="12" fill="#D5CFC4"/>',
        f'<rect x="60" y="64" width="{width - 130}" height="{height - 130}" rx="10" fill="#FFF4B8" stroke="#E6D27A" stroke-width="2"/>',
        f'<rect x="{width // 2 - 70}" y="42" width="140" height="34" rx="4" fill="#E8DFCA" opacity="0.9"/>',
        f'<text x="96" y="122" font-family="sans-serif" font-size="16" font-weight="bold" fill="#8C7326">{_escape_xml(subtitle)}</text>',
        f'<text x="96" y="164" font-family="Comic Sans MS, Bradley Hand, sans-serif" font-size="30" font-weight="bold" fill="#2E2A1F">{safe_title}</text>',
        f'<line x1="96" y1="184" x2="{width - 106}" y2="184" stroke="#E2CA69" stroke-width="2"/>',
    ]
    start_y = 240
    step_y = min(84, max(52, (height - 290) // max(1, len(note_items))))
    for idx, item in enumerate(note_items):
        y = start_y + idx * step_y
        safe_item = _escape_xml(_truncate_line(item, 40))
        lines.append(
            f'<circle cx="108" cy="{y - 8}" r="5" fill="#C97A2B"/>'
        )
        lines.append(
            f'<text x="128" y="{y}" font-family="Comic Sans MS, Bradley Hand, sans-serif" '
            f'font-size="24" fill="#2B2820">{safe_item}</text>'
        )
    return _svg_wrap(width, height, "\n".join(lines))


def _render_notebook_list_svg(
    title: str, items: list[str], lang: str, width: int, height: int
) -> str:
    header_label = "LISTA DIARIA" if lang == "es" else "DAILY CHECKLIST"
    prio_labels = ("ALTA", "MEDIA", "BAJA") if lang == "es" else ("HIGH", "MED", "LOW")
    durations = ("30m", "20m", "45m", "15m", "25m")
    safe_title = _escape_xml(_truncate_line(title, 34))
    lines: list[str] = [
        f'<rect width="{width}" height="{height}" fill="#F3EFE6"/>',
        f'<rect x="36" y="36" width="{width - 72}" height="{height - 72}" rx="12" fill="#FFFDF7" stroke="#D8D2C5" stroke-width="2"/>',
        f'<line x1="126" y1="36" x2="126" y2="{height - 36}" stroke="#E57373" stroke-width="2"/>',
    ]
    for ring_y in range(88, height - 60, 74):
        lines.append(f'<circle cx="58" cy="{ring_y}" r="10" fill="#E2DDD2" stroke="#B6B0A3" stroke-width="2"/>')
    for rule_y in range(180, height - 60, 56):
        lines.append(f'<line x1="36" y1="{rule_y}" x2="{width - 36}" y2="{rule_y}" stroke="#C5D9EC" stroke-width="1.5"/>')
    lines.append(
        f'<text x="148" y="96" font-family="sans-serif" font-size="15" font-weight="bold" fill="#5D738A">{_escape_xml(header_label)}</text>'
    )
    lines.append(
        f'<text x="148" y="140" font-family="sans-serif" font-size="28" font-weight="bold" fill="#1F2937">{safe_title}</text>'
    )
    list_items = items[:10]
    y = 216
    for idx, item in enumerate(list_items):
        if y > height - 80:
            break
        prio = prio_labels[idx % len(prio_labels)]
        dur = durations[idx % len(durations)]
        safe_item = _escape_xml(_truncate_line(item, 32))
        lines.append(
            f'<rect x="148" y="{y - 20}" width="22" height="22" rx="4" fill="none" stroke="#3B5B7A" stroke-width="2"/>'
        )
        lines.append(
            f'<text x="184" y="{y}" font-family="sans-serif" font-size="21" fill="#1E293B">{safe_item}</text>'
        )
        lines.append(
            f'<rect x="{width - 178}" y="{y - 21}" width="58" height="24" rx="6" fill="#E0ECF8"/>'
        )
        lines.append(
            f'<text x="{width - 149}" y="{y - 4}" text-anchor="middle" font-family="monospace" font-size="13" fill="#1D4ED8">{_escape_xml(dur)}</text>'
        )
        lines.append(
            f'<rect x="{width - 112}" y="{y - 21}" width="58" height="24" rx="6" fill="#FDE8D8"/>'
        )
        lines.append(
            f'<text x="{width - 83}" y="{y - 4}" text-anchor="middle" font-family="sans-serif" font-size="12" font-weight="bold" fill="#B45309">{_escape_xml(prio)}</text>'
        )
        y += 66
    return _svg_wrap(width, height, "\n".join(lines))


def _render_whiteboard_plan_svg(
    title: str, items: list[str], lang: str, width: int, height: int
) -> str:
    cols = (
        ("Por Hacer", "En Progreso", "Hitos")
        if lang == "es"
        else ("To Do", "In Progress", "Milestones")
    )
    safe_title = _escape_xml(_truncate_line(title, 46))
    lines: list[str] = [
        f'<rect width="{width}" height="{height}" fill="#CBD5E1"/>',
        f'<rect x="20" y="20" width="{width - 40}" height="{height - 40}" rx="12" fill="#F8FAFC" stroke="#94A3B8" stroke-width="3"/>',
        f'<text x="48" y="72" font-family="sans-serif" font-size="28" font-weight="bold" fill="#0F172A">{safe_title}</text>',
        f'<line x1="44" y1="92" x2="{width - 44}" y2="92" stroke="#CBD5E1" stroke-width="2"/>',
    ]
    col_w = (width - 112) // 3
    col_colors = ("#DBEAFE", "#FEF3C7", "#DCFCE7")
    for col_idx, col_name in enumerate(cols):
        cx = 44 + col_idx * (col_w + 12)
        lines.append(
            f'<rect x="{cx}" y="110" width="{col_w}" height="{height - 154}" rx="8" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="1.5"/>'
        )
        lines.append(
            f'<rect x="{cx}" y="110" width="{col_w}" height="42" rx="8" fill="{col_colors[col_idx]}"/>'
        )
        lines.append(
            f'<text x="{cx + col_w // 2}" y="137" text-anchor="middle" font-family="sans-serif" font-size="18" font-weight="bold" fill="#1E293B">{_escape_xml(col_name)}</text>'
        )

    for idx, item in enumerate(items[:9]):
        col_idx = idx % 3
        row_idx = idx // 3
        cx = 56 + col_idx * (col_w + 12)
        cy = 170 + row_idx * 124
        if cy + 96 > height - 48:
            break
        safe_item = _escape_xml(_truncate_line(item, 24))
        marker = f"M{idx + 1}" if col_idx == 2 else f"#{idx + 1}"
        lines.append(
            f'<rect x="{cx}" y="{cy}" width="{col_w - 24}" height="96" rx="8" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.5"/>'
        )
        lines.append(
            f'<text x="{cx + 14}" y="{cy + 28}" font-family="monospace" font-size="14" font-weight="bold" fill="#2563EB">{_escape_xml(marker)}</text>'
        )
        lines.append(
            f'<text x="{cx + 14}" y="{cy + 60}" font-family="sans-serif" font-size="17" fill="#0F172A">{safe_item}</text>'
        )
    return _svg_wrap(width, height, "\n".join(lines))


def _render_calendar_schedule_svg(
    title: str, items: list[str], lang: str, width: int, height: int
) -> str:
    header = "Horario de Hoy" if lang == "es" else "Today's Schedule"
    conflict_tag = "Ocupado / Conflicto" if lang == "es" else "Busy / Conflict"
    scheduled_tag = "Programado / Flexible" if lang == "es" else "Scheduled / Flexible"
    free_tag = "Espacio libre" if lang == "es" else "Free slot"
    safe_title = _escape_xml(_truncate_line(title, 36))
    lines: list[str] = [
        f'<rect width="{width}" height="{height}" fill="#F4F7FB"/>',
        f'<rect x="32" y="32" width="{max(1, width - 64)}" height="{max(1, height - 64)}" rx="14" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="2"/>',
        f'<text x="64" y="80" font-family="sans-serif" font-size="15" font-weight="bold" fill="#3B82F6">{_escape_xml(header)}</text>',
        f'<text x="64" y="118" font-family="sans-serif" font-size="27" font-weight="bold" fill="#0F172A">{safe_title}</text>',
    ]
    hours = ["08:00", "09:30", "11:00", "12:30", "14:00", "15:30", "17:00"]
    slot_h = 104
    block_w = max(1, width - 226)
    for idx, hour in enumerate(hours):
        y = 152 + idx * slot_h
        lines.append(
            f'<text x="64" y="{y + 28}" font-family="monospace" font-size="17" font-weight="bold" fill="#64748B">{hour}</text>'
        )
        lines.append(
            f'<line x1="140" y1="{y}" x2="{max(140, width - 64)}" y2="{y}" stroke="#E2E8F0" stroke-width="1.5"/>'
        )
        if idx < len(items):
            is_conflict = idx % 2 == 0
            fill = "#FEE2E2" if is_conflict else "#E0F2FE"
            stroke = "#F87171" if is_conflict else "#38BDF8"
            badge = conflict_tag if is_conflict else scheduled_tag
            safe_item = _escape_xml(_truncate_line(items[idx], 34))
            lines.append(
                f'<rect x="150" y="{y + 10}" width="{block_w}" height="78" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
            )
            lines.append(
                f'<text x="170" y="{y + 40}" font-family="sans-serif" font-size="19" font-weight="bold" fill="#1E293B">{safe_item}</text>'
            )
            lines.append(
                f'<text x="170" y="{y + 68}" font-family="sans-serif" font-size="14" fill="#475569">{_escape_xml(badge)}</text>'
            )
        else:
            lines.append(
                f'<rect x="150" y="{y + 10}" width="{block_w}" height="78" rx="8" fill="#F0FDF4" stroke="#86EFAC" stroke-dasharray="6,4" stroke-width="1.5"/>'
            )
            lines.append(
                f'<text x="170" y="{y + 52}" font-family="sans-serif" font-size="16" fill="#166534">{_escape_xml(free_tag)}</text>'
            )
    return _svg_wrap(width, height, "\n".join(lines))


def _render_errand_receipt_svg(
    title: str, items: list[str], lang: str, width: int, height: int
) -> str:
    header = "LISTA DE MANDADOS" if lang == "es" else "ERRAND &amp; SHOPPING LIST"
    footer_lbl = "ARTÍCULOS" if lang == "es" else "TOTAL ITEMS"
    safe_title = _escape_xml(_truncate_line(title, 28))
    receipt_items = items[:12]
    lines: list[str] = [
        f'<rect width="{width}" height="{height}" fill="#E2E8F0"/>',
        f'<rect x="64" y="40" width="{width - 128}" height="{height - 80}" fill="#FAF9F5" stroke="#CBD5E1" stroke-width="2"/>',
        f'<text x="{width // 2}" y="102" text-anchor="middle" font-family="monospace" font-size="16" font-weight="bold" fill="#475569">{header}</text>',
        f'<text x="{width // 2}" y="144" text-anchor="middle" font-family="monospace" font-size="24" font-weight="bold" fill="#0F172A">{safe_title}</text>',
        f'<line x1="92" y1="168" x2="{width - 92}" y2="168" stroke="#64748B" stroke-dasharray="6,6" stroke-width="2"/>',
    ]
    y = 220
    drawn_count = 0
    for idx, item in enumerate(receipt_items, start=1):
        if y > height - 150:
            break
        safe_item = _escape_xml(_truncate_line(item, 28))
        lines.append(
            f'<text x="96" y="{y}" font-family="monospace" font-size="19" fill="#1E293B">{idx:02d}. [ ] {safe_item}</text>'
        )
        y += 54
        drawn_count += 1
    lines.append(
        f'<line x1="92" y1="{height - 130}" x2="{width - 92}" y2="{height - 130}" stroke="#64748B" stroke-dasharray="6,6" stroke-width="2"/>'
    )
    lines.append(
        f'<text x="96" y="{height - 84}" font-family="monospace" font-size="18" font-weight="bold" fill="#0F172A">{_escape_xml(footer_lbl)}: {drawn_count}</text>'
    )
    return _svg_wrap(width, height, "\n".join(lines))


_SCENE_RENDERERS: dict[str, Callable[[str, list[str], str, int, int], str]] = {
    "sticky_note": _render_sticky_note_svg,
    "notebook_list": _render_notebook_list_svg,
    "whiteboard_plan": _render_whiteboard_plan_svg,
    "calendar_schedule": _render_calendar_schedule_svg,
    "errand_receipt": _render_errand_receipt_svg,
}


def build_synthetic_svg(
    scene_type: str,
    title: str,
    items: Sequence[str],
    language: str = "en",
    *,
    width: int | None = None,
    height: int | None = None,
) -> str:
    """Build a valid, XML-escaped bilingual SVG string for one of the 5 scene types."""
    if scene_type not in _SCENE_RENDERERS:
        raise ValueError(
            f"Unsupported scene_type {scene_type!r}; expected one of {SUPPORTED_SCENE_TYPES}"
        )
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string")
    lang = _normalize_language(language)
    coerced_items = _coerce_items(items)
    default_w, default_h = _SCENE_BASE_DIMENSIONS[scene_type]
    svg_w = _validate_positive_int(width if width is not None else default_w, "width")
    svg_h = _validate_positive_int(height if height is not None else default_h, "height")
    if svg_w < MIN_SVG_DIMENSION or svg_h < MIN_SVG_DIMENSION:
        raise ValueError(
            f"SVG width and height must be >= {MIN_SVG_DIMENSION}, got ({svg_w}, {svg_h})"
        )
    return _SCENE_RENDERERS[scene_type](title.strip(), coerced_items, lang, svg_w, svg_h)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + chunk_type
        + data
        + struct.pack(">I", zlib.crc32(chunk_type + data) & 0xFFFFFFFF)
    )


def encode_rgb_png(
    width: int,
    height: int,
    rgb_bytes: bytes | None = None,
    *,
    fill_rgb: tuple[int, int, int] = (255, 248, 231),
) -> bytes:
    """Encode an 8-bit RGB PNG using pure Python stdlib (`zlib` + `struct`)."""
    w = _validate_positive_int(width, "width")
    h = _validate_positive_int(height, "height")
    if w * h > MAX_IMAGE_PIXELS:
        raise ValueError(f"PNG dimensions exceed MAX_IMAGE_PIXELS ({w}x{h})")
    if rgb_bytes is not None:
        expected_len = w * h * 3
        if not isinstance(rgb_bytes, (bytes, bytearray)) or len(rgb_bytes) != expected_len:
            raise ValueError(f"rgb_bytes must contain exactly {expected_len} bytes")
        scanlines = b"".join(
            b"\x00" + bytes(rgb_bytes[row * w * 3 : (row + 1) * w * 3])
            for row in range(h)
        )
    else:
        if not isinstance(fill_rgb, Sequence) or len(fill_rgb) != 3:
            raise ValueError("fill_rgb must be a 3-element (r, g, b) tuple")
        channels: list[int] = []
        for channel in fill_rgb:
            val = _validate_int(channel, "fill_rgb channel")
            if not (0 <= val <= 255):
                raise ValueError(f"fill_rgb channel must be in 0..255, got {val}")
            channels.append(val)
        r, g, b = channels
        pixel = bytes((r, g, b))
        accent = bytes((max(0, r - 28), max(0, g - 28), max(0, b - 24)))
        bg_row = b"\x00" + (pixel * w)
        accent_row = b"\x00" + (accent * w)
        header_rows = max(1, h // 8)
        scanlines = b"".join(
            accent_row if row < header_rows else bg_row for row in range(h)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(scanlines, level=6)
    return (
        _PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def _probe_png_dimensions(header: bytes) -> tuple[int, int]:
    if len(header) >= 24 and header.startswith(_PNG_SIGNATURE) and header[12:16] == b"IHDR":
        w, h = struct.unpack(">II", header[16:24])
        if w > 0 and h > 0:
            return (w, h)
    return (0, 0)


def _probe_jpeg_stream_dimensions(handle: Any, *, max_segments: int = 4096) -> tuple[int, int]:
    """Stream JPEG segments from a seekable binary handle without reading large metadata into RAM."""
    if handle.read(2) != b"\xff\xd8":
        return (0, 0)
    for _ in range(max_segments):
        byte = handle.read(1)
        if not byte:
            break
        if byte != b"\xff":
            continue
        marker_byte = handle.read(1)
        while marker_byte == b"\xff":
            marker_byte = handle.read(1)
        if not marker_byte:
            break
        marker = marker_byte[0]
        if marker in (0x00, 0x01) or 0xD0 <= marker <= 0xD8:
            continue
        if marker in (0xD9, 0xDA):  # End of Image or Start of Scan
            break
        length_bytes = handle.read(2)
        if len(length_bytes) < 2:
            break
        seg_len = struct.unpack(">H", length_bytes)[0]
        if seg_len < 2:
            break
        if marker in _JPEG_SOF_MARKERS and seg_len >= 7:
            sof_payload = handle.read(5)
            if len(sof_payload) < 5:
                break
            h, w = struct.unpack(">HH", sof_payload[1:5])
            if w > 0 and h > 0:
                return (w, h)
            return (0, 0)
        handle.seek(seg_len - 2, os.SEEK_CUR)
    return (0, 0)


def _probe_jpeg_dimensions(data: bytes) -> tuple[int, int]:
    import io

    return _probe_jpeg_stream_dimensions(io.BytesIO(data))


def _probe_webp_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 25 or data[0:4] != b"RIFF" or data[8:12] != b"WEBP":
        return (0, 0)
    chunk = data[12:16]
    if chunk == b"VP8X" and len(data) >= 30:
        w = 1 + int.from_bytes(data[24:27], "little")
        h = 1 + int.from_bytes(data[27:30], "little")
        return (w, h) if w > 0 and h > 0 else (0, 0)
    if chunk == b"VP8 " and len(data) >= 30 and data[23:26] == b"\x9d\x01\x2a":
        w, h = struct.unpack("<HH", data[26:30])
        w &= 0x3FFF
        h &= 0x3FFF
        return (w, h) if w > 0 and h > 0 else (0, 0)
    if chunk == b"VP8L" and len(data) >= 25 and data[20] == 0x2F:
        bits = int.from_bytes(data[21:25], "little")
        w = (bits & 0x3FFF) + 1
        h = ((bits >> 14) & 0x3FFF) + 1
        return (w, h) if w > 0 and h > 0 else (0, 0)
    return (0, 0)


def _detect_image_format(path: Path) -> str | None:
    """Detect image container format from magic bytes (`png`, `jpeg`, `webp`, `heic`)."""
    try:
        with path.open("rb") as handle:
            head = handle.read(32)
    except OSError:
        return None
    if head.startswith(_PNG_SIGNATURE):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if len(head) >= 12 and head[4:8] == b"ftyp" and head[8:12] in _HEIC_BRANDS:
        return "heic"
    return None


def probe_image_dimensions(path: str | Path) -> tuple[int, int]:
    """Read image (width, height) from PNG, JPEG, or WEBP headers using stdlib only.

    Streams JPEG segments so large APP/COM metadata blocks cannot bypass pixel-limit checks.
    HEIC containers and unrecognized/corrupt headers return ``(0, 0)``.
    """
    target = _validate_path_arg(path, "path")
    try:
        with target.open("rb") as handle:
            head = handle.read(32)
            if head.startswith(_PNG_SIGNATURE):
                return _probe_png_dimensions(head)
            if head.startswith(b"\xff\xd8\xff"):
                handle.seek(0)
                return _probe_jpeg_stream_dimensions(handle)
            if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
                return _probe_webp_dimensions(head)
    except OSError:
        return (0, 0)
    return (0, 0)


def _run_subprocess(
    cmd: list[str],
    *,
    timeout: float = DEFAULT_SUBPROCESS_TIMEOUT_SECONDS,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return subprocess.CompletedProcess(cmd, 124, stdout="", stderr=str(exc))


def _atomic_install_file(src_file: Path, dest_path: Path) -> None:
    """Atomically install `src_file` onto `dest_path` (`os.replace` replaces symlinks directly)."""
    if dest_path.exists() and not dest_path.is_symlink() and dest_path.is_dir():
        raise IsADirectoryError(f"Destination path is a directory: {dest_path}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dest_path.parent), prefix=".tmp_media_", suffix=dest_path.suffix
    )
    os.close(fd)
    tmp_dest = Path(tmp_name)
    try:
        shutil.copyfile(src_file, tmp_dest)
        os.replace(tmp_dest, dest_path)
    finally:
        if tmp_dest.exists():
            tmp_dest.unlink()


def _atomic_write_bytes(dest_path: Path, payload: bytes) -> None:
    if dest_path.exists() and not dest_path.is_symlink() and dest_path.is_dir():
        raise IsADirectoryError(f"Destination path is a directory: {dest_path}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dest_path.parent), prefix=".tmp_media_", suffix=dest_path.suffix
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp_name, dest_path)
    finally:
        tmp_dest = Path(tmp_name)
        if tmp_dest.exists():
            tmp_dest.unlink()


def _build_rasterize_command(
    tool_name: str,
    tool_bin: str,
    svg_path: Path,
    tmp_out_path: Path,
    target_w: int,
    target_h: int,
    max_dimension: int,
    quality: int,
) -> list[str]:
    abs_svg = str(svg_path.resolve())
    abs_out = str(tmp_out_path.resolve(strict=False))
    if tool_name == "rsvg-convert":
        return [
            tool_bin,
            "-w",
            str(target_w),
            "-h",
            str(target_h),
            "-o",
            abs_out,
            abs_svg,
        ]
    out_coder = _EXT_TO_CODER[tmp_out_path.suffix.lower()]
    return [
        tool_bin,
        *_IMAGEMAGICK_LIMIT_ARGS,
        f"svg:{abs_svg}",
        "-resize",
        f"{max_dimension}x{max_dimension}>",
        "-quality",
        str(quality),
        f"{out_coder}:{abs_out}",
    ]


def _select_rasterizer_candidates(ext: str, rasterizer: str | None) -> list[tuple[str, str]]:
    if rasterizer is not None:
        if not isinstance(rasterizer, str) or rasterizer not in _VALID_RASTERIZERS:
            raise ValueError(
                f"Unsupported rasterizer {rasterizer!r}; expected one of {sorted(_VALID_RASTERIZERS)}"
            )
        if rasterizer in ("fallback", "stdlib"):
            return []
        if rasterizer == "rsvg-convert" and ext != ".png":
            raise ValueError("rsvg-convert only supports .png output paths")
        found = shutil.which(rasterizer)
        if not found:
            raise RuntimeError(f"Requested rasterizer {rasterizer!r} was not found on PATH")
        return [(rasterizer, found)]

    preferred: tuple[str, ...] = (
        ("rsvg-convert", "magick", "convert") if ext == ".png" else ("magick", "convert")
    )
    candidates: list[tuple[str, str]] = []
    for name in preferred:
        found = shutil.which(name)
        if found:
            candidates.append((name, found))
    return candidates


def generate_synthetic_image(
    output_path: str | Path,
    *,
    scene_type: str,
    title: str,
    items: Sequence[str],
    language: str = "en",
    max_dimension: int = int(MODEL_PROFILE["default_image_max_dim"]),
    rasterizer: str | None = None,
) -> MediaAsset:
    """Render a bilingual synthetic SVG scene to PNG/JPEG with pure-stdlib PNG fallback.

    When no external rasterizer succeeds (or ``rasterizer='fallback'``), the pure-stdlib
    encoder writes valid RGB PNG bytes and normalizes the emitted asset path suffix to
    ``.png`` so extension and container magic bytes always match.
    """
    out_path = _validate_path_arg(output_path, "output_path")
    ext = out_path.suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported output extension {ext!r}; expected one of {SUPPORTED_IMAGE_EXTENSIONS}"
        )
    max_dim = _validate_positive_int(max_dimension, "max_dimension")
    lang = _normalize_language(language)
    coerced_items = _coerce_items(items)
    base_w, base_h = _SCENE_BASE_DIMENSIONS.get(scene_type, (0, 0))
    if base_w == 0:
        raise ValueError(
            f"Unsupported scene_type {scene_type!r}; expected one of {SUPPORTED_SCENE_TYPES}"
        )
    target_w, target_h = target_dimensions(base_w, base_h, max_dim)
    rendered_items = coerced_items[: _SCENE_ITEM_CAPS[scene_type]]
    svg_xml = build_synthetic_svg(
        scene_type=scene_type,
        title=title,
        items=rendered_items,
        language=lang,
        width=base_w,
        height=base_h,
    )

    quality_int = _validate_jpeg_quality(float(MODEL_PROFILE["default_jpeg_quality"]))
    candidates = _select_rasterizer_candidates(ext, rasterizer)
    expected_coder = _EXT_TO_CODER[ext]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rasterized = False
    if candidates:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            svg_path = tmp_root / "scene.svg"
            svg_path.write_text(svg_xml, encoding="utf-8", errors="replace")
            for idx, (tool_name, tool_bin) in enumerate(candidates):
                tmp_out = tmp_root / f"out_{idx}{ext}"
                cmd = _build_rasterize_command(
                    tool_name,
                    tool_bin,
                    svg_path,
                    tmp_out,
                    target_w,
                    target_h,
                    max_dim,
                    quality_int,
                )
                result = _run_subprocess(cmd)
                if (
                    result.returncode == 0
                    and tmp_out.exists()
                    and tmp_out.stat().st_size > 0
                    and _detect_image_format(tmp_out) == expected_coder
                ):
                    _atomic_install_file(tmp_out, out_path)
                    rasterized = True
                    break

    final_path = out_path
    if not rasterized:
        final_path = out_path if ext == ".png" else out_path.with_suffix(".png")
        fill_rgb = _SCENE_FALLBACK_COLORS.get(scene_type, (255, 248, 231))
        _atomic_write_bytes(final_path, encode_rgb_png(target_w, target_h, fill_rgb=fill_rgb))

    probed_w, probed_h = probe_image_dimensions(final_path)
    final_w = probed_w if probed_w > 0 else target_w
    final_h = probed_h if probed_h > 0 else target_h
    rel_path = final_path.name if final_path.is_absolute() else final_path.as_posix()

    return MediaAsset(
        filename=final_path.name,
        relative_path=rel_path,
        abs_path=str(final_path.resolve()),
        source_kind="synthetic",
        scene_type=scene_type,
        language=lang,
        description=f"Synthetic {scene_type} ({lang}) scene: {title.strip()}",
        expected_items=rendered_items,
        width=final_w,
        height=final_h,
    )


def _validate_resolved_inside(candidate: Path, root_resolved: Path, label: str) -> Path:
    resolved = candidate.resolve(strict=False)
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"{label} escapes root directory: {candidate}")
    return resolved


def _collect_media_candidates(
    media_root: Path,
    media_root_resolved: Path,
    output_root_resolved: Path,
) -> list[tuple[Path, Path, str]]:
    candidates: list[tuple[Path, Path, str]] = []
    for raw_dir, dirnames, filenames in os.walk(media_root, topdown=True, followlinks=False):
        current_dir = Path(raw_dir)
        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            if dirname.startswith("."):
                continue
            dir_entry = current_dir / dirname
            if dir_entry.is_symlink():
                # Reject escaping directory symlinks; do not descend internal symlinks to avoid cycles.
                _validate_resolved_inside(
                    dir_entry, media_root_resolved, "Directory symlink"
                )
                continue
            if dir_entry.resolve(strict=False) == output_root_resolved:
                continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            if filename.startswith("."):
                continue
            src_path = current_dir / filename
            ext = src_path.suffix.lower()
            if ext not in SUPPORTED_IMAGE_EXTENSIONS:
                continue
            rel_path = src_path.relative_to(media_root)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                raise ValueError(f"Unsafe relative path: {rel_path}")
            resolved_file = _validate_resolved_inside(
                src_path, media_root_resolved, "Symlink"
            )
            resolved_rel = resolved_file.relative_to(media_root_resolved)
            if any(part.startswith(".") for part in resolved_rel.parts):
                continue
            if src_path.is_symlink() and resolved_file.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                raise ValueError(f"Symlink points to non-image target: {rel_path}")
            if not resolved_file.exists() or not resolved_file.is_file():
                raise ValueError(f"Invalid or broken media file: {rel_path}")
            if resolved_file.stat().st_size == 0:
                raise ValueError(f"Empty image file rejected: {rel_path}")
            detected_fmt = _detect_image_format(resolved_file)
            expected_fmt = _EXT_TO_CODER[ext]
            if detected_fmt is None or detected_fmt != expected_fmt:
                raise ValueError(
                    f"Invalid or mismatched image header for {rel_path} "
                    f"(expected {expected_fmt}, got {detected_fmt})"
                )
            src_w, src_h = probe_image_dimensions(resolved_file)
            if src_w * src_h > MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"Image exceeds maximum pixel ceiling ({src_w}x{src_h}): {rel_path}"
                )
            candidates.append((rel_path, resolved_file, detected_fmt))

    candidates.sort(key=lambda item: item[0].as_posix())
    return candidates


def ingest_media_directory(
    media_dir: str | Path,
    output_images_dir: str | Path,
    *,
    max_dimension: int = int(MODEL_PROFILE["default_image_max_dim"]),
    jpeg_quality: int | float = round(float(MODEL_PROFILE["default_jpeg_quality"]) * 100),
    max_images: int = int(MODEL_PROFILE["max_images"]),
    runner: Callable[[list[str]], Any] | None = None,
) -> list[MediaAsset]:
    """Validate, filter, downscale/copy real media assets from `media_dir`."""
    media_root = _validate_path_arg(media_dir, "media_dir")
    output_root = _validate_path_arg(output_images_dir, "output_images_dir")
    max_dim = _validate_positive_int(max_dimension, "max_dimension")
    quality_int = _validate_jpeg_quality(jpeg_quality)
    cap = _validate_positive_int(max_images, "max_images")

    if not media_root.exists():
        raise FileNotFoundError(f"media_dir does not exist: {media_root}")
    if not media_root.is_dir():
        raise NotADirectoryError(f"media_dir is not a directory: {media_root}")
    if output_root.exists() and not output_root.is_dir():
        raise NotADirectoryError(f"output_images_dir is not a directory: {output_root}")

    media_root_resolved = media_root.resolve()
    output_root_resolved = output_root.resolve(strict=False)
    if media_root_resolved == output_root_resolved:
        raise ValueError("media_dir and output_images_dir must be different directories")

    candidates = _collect_media_candidates(
        media_root, media_root_resolved, output_root_resolved
    )

    output_root.mkdir(parents=True, exist_ok=True)
    output_root_resolved = output_root.resolve()

    magick_bin = shutil.which("magick") or shutil.which("convert")
    cli_bin = magick_bin or ("magick" if runner is not None else None)
    exec_runner = runner if runner is not None else _run_subprocess

    assets: list[MediaAsset] = []
    for rel_path, resolved_src, coder in candidates[:cap]:
        dest_path = output_root / rel_path
        _validate_resolved_inside(dest_path, output_root_resolved, "Destination path")
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        copied_via_cli = False
        if cli_bin:
            ext = resolved_src.suffix.lower()
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_root = Path(tmp_dir)
                tmp_in = tmp_root / f"in{ext}"
                tmp_out = tmp_root / f"out{ext}"
                shutil.copyfile(resolved_src, tmp_in)
                cmd = [
                    cli_bin,
                    *_IMAGEMAGICK_LIMIT_ARGS,
                    f"{coder}:{tmp_in}[0]",
                    "-auto-orient",
                    "-strip",
                    "-resize",
                    f"{max_dim}x{max_dim}>",
                    "-quality",
                    str(quality_int),
                    f"{coder}:{tmp_out}",
                ]
                try:
                    result = exec_runner(cmd)
                except (subprocess.TimeoutExpired, OSError):
                    result = subprocess.CompletedProcess(cmd, 124, stdout="", stderr="")
                if (
                    getattr(result, "returncode", 1) == 0
                    and tmp_out.exists()
                    and tmp_out.stat().st_size > 0
                    and _detect_image_format(tmp_out) == coder
                ):
                    _atomic_install_file(tmp_out, dest_path)
                    copied_via_cli = True

        if not copied_via_cli:
            _atomic_install_file(resolved_src, dest_path)

        width, height = probe_image_dimensions(dest_path)
        rel_posix = rel_path.as_posix()
        assets.append(
            MediaAsset(
                filename=dest_path.name,
                relative_path=rel_posix,
                abs_path=str(dest_path.resolve()),
                source_kind="real",
                scene_type="real_photo",
                language="unknown",
                description=f"Real media asset ingested from {rel_posix}",
                expected_items=[],
                width=width,
                height=height,
            )
        )

    return assets
