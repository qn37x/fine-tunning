#!/usr/bin/env python3
"""Ingestion & seed pipeline for real iPhone VLM captures (b30_real_iphone_vlm).

Supports:
1. Ingesting real iPhone photos (HEIC/JPG/PNG/WEBP) from raw_photos/ using
   real_photos_manifest.json with EXIF auto-rotation, GPS/EXIF stripping, and
   exact Livii iOS resize parity: 1024px direct / 512px batch (JPEG quality 82).
2. Generating a realistic photographic-degradation seed corpus (angled receipts
   with glare, low-light Post-its, handwritten calendars, and genuinely
   illegible-at-512px honest-abstention cases) so stage2_vlm_test_ood >= 60 rows.
3. Validating every emitted row against scripts/qa_gate_v4.py before writing
   media_examples.jsonl, and optionally re-exporting generated/v4_1/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

BATCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BATCH_DIR.parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from contracts_v4_1 import TOOL_SPECS_V4_1, build_v4_1_system_prompt  # noqa: E402
from qa_gate_v4 import check_v4_1_record  # noqa: E402

DIRECT_MAX_SIDE = 1024
BATCH_MAX_SIDE = 512
JPEG_QUALITY = 82  # Exact parity with Livii iOS JPEG 0.82

WEEKDAYS_EN = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS_EN = (
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
TZ_LABELS = {
    "-06:00": "America/Mexico_City",
    "-05:00": "America/New_York",
    "-08:00": "America/Los_Angeles",
}

try:
    import pillow_heif  # type: ignore[import-not-found]

    pillow_heif.register_heif_opener()
except Exception:
    pass


def _max_side_for_modality(modality: str) -> int:
    return BATCH_MAX_SIDE if modality == "vlm_map_reduce_batch" else DIRECT_MAX_SIDE


def preprocess_iphone_photo(src_path: Path, dst_path: Path, *, modality: str) -> dict[str, Any]:
    """EXIF-rotate, strip metadata, resize (1024px direct / 512px batch), save JPEG 0.82."""
    max_side = _max_side_for_modality(modality)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
        w, h = im.size
        longest = max(w, h)
        if longest > max_side:
            scale = max_side / float(longest)
            im = im.resize(
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                Image.Resampling.LANCZOS,
            )
        # Re-saving via Pillow without exif= strips GPS/device EXIF metadata
        im.save(dst_path, format="JPEG", quality=JPEG_QUALITY, optimize=True)
        out_w, out_h = im.size
    return {
        "width": out_w,
        "height": out_h,
        "max_side": max_side,
        "jpeg_quality": JPEG_QUALITY,
        "bytes": dst_path.stat().st_size,
    }


def _format_current_time(date_iso: str, hour: int, minute: int, tz: str) -> str:
    dt = datetime.strptime(date_iso, "%Y-%m-%d")
    wd = WEEKDAYS_EN[dt.weekday()]
    mon = MONTHS_EN[dt.month]
    hr12 = hour % 12 or 12
    ampm = "AM" if hour < 12 else "PM"
    tz_name = TZ_LABELS.get(tz, f"UTC{tz}")
    return f"CURRENT TIME: {wd}, {mon} {dt.day}, {dt.year} at {hr12}:{minute:02d} {ampm} ({tz_name})"


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _apply_camera_degradations(
    canvas: Image.Image,
    *,
    seed: int,
    angle_deg: float = 0.0,
    glare_pos: tuple[float, float] | None = None,
    glare_strength: float = 0.0,
    low_light: float = 1.0,
    blur_radius: float = 0.0,
    noise_sigma: float = 6.0,
    warm_tint: bool = False,
) -> Image.Image:
    """Apply realistic iPhone photo degradations: tilt, glare, low-light, blur, sensor noise."""
    rng = np.random.default_rng(seed)
    # Dark desk/tabletop backdrop when rotating
    bg_color = (34, 30, 27) if low_light < 0.8 else (58, 52, 46)
    im = canvas.convert("RGB")
    if abs(angle_deg) > 0.1:
        im = im.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=bg_color)
    if blur_radius > 0.05:
        im = im.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    arr = np.asarray(im, dtype=np.float32)
    h, w, _ = arr.shape

    # Low-light + gentle vignette
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w * 0.5) / max(1.0, w * 0.5)
    ny = (yy - h * 0.5) / max(1.0, h * 0.5)
    vignette = np.clip(1.0 - 0.24 * (nx * nx + ny * ny), 0.62, 1.0)
    arr *= low_light * vignette[..., None]

    if warm_tint:
        arr[..., 0] *= 1.08
        arr[..., 1] *= 1.00
        arr[..., 2] *= 0.86

    # Specular glare hotspot
    if glare_pos is not None and glare_strength > 0.0:
        gx, gy = glare_pos[0] * w, glare_pos[1] * h
        dist2 = ((xx - gx) / (0.28 * w)) ** 2 + ((yy - gy) / (0.22 * h)) ** 2
        glare = np.exp(-dist2 * 2.2) * (255.0 * glare_strength)
        arr += glare[..., None]

    # Realistic ISO sensor noise
    if noise_sigma > 0.0:
        arr += rng.normal(0.0, noise_sigma, size=arr.shape).astype(np.float32)

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def render_degraded_capture(
    spec: dict[str, Any],
    dst_path: Path,
) -> dict[str, Any]:
    """Render a realistic degraded iPhone-style capture (receipt/post-it/calendar/illegible)."""
    cat = spec["category"]
    modality = spec["modality"]
    seed = int(hashlib.sha256(spec["synthetic_id"].encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    # Render at high internal resolution first, then downsample with exact iOS parity
    w, h = (960, 1280) if cat in ("receipt_angled_glare", "illegible_512px_honest") else (1120, 960)
    desk = (46, 40, 35) if cat != "postit_low_light" else (30, 28, 26)
    im = Image.new("RGB", (w, h), desk)
    draw = ImageDraw.Draw(im)

    lines = spec["scene_lines"]
    title = spec["scene_title"]
    is_illegible = cat == "illegible_512px_honest"

    if cat == "receipt_angled_glare" or (is_illegible and spec.get("surface") == "receipt"):
        # Thermal receipt strip on dark surface
        rx0, ry0, rx1, ry1 = 175, 95, w - 175, h - 95
        draw.rectangle([rx0, ry0, rx1, ry1], fill=(242, 239, 230), outline=(195, 190, 180), width=2)
        f_head = _load_font(34, bold=True)
        f_body = _load_font(15 if is_illegible else 26, bold=False)
        draw.text((rx0 + 42, ry0 + 48), title, fill=(32, 32, 34), font=f_head)
        draw.line([(rx0 + 36, ry0 + 102), (rx1 - 36, ry0 + 102)], fill=(120, 120, 120), width=2)
        y = ry0 + 132
        for ln in lines:
            ink = (155, 152, 146) if is_illegible else (42, 42, 46)
            draw.text((rx0 + 42, y), ln, fill=ink, font=f_body)
            y += 32 if is_illegible else 54
        degraded = _apply_camera_degradations(
            im,
            seed=seed,
            angle_deg=float(rng.uniform(-7.5, 7.5)),
            glare_pos=(0.54, 0.56) if is_illegible else (0.68, 0.36),
            glare_strength=0.92 if is_illegible else 0.42,
            low_light=0.84,
            blur_radius=2.9 if is_illegible else 0.55,
            noise_sigma=11.0 if is_illegible else 6.5,
            warm_tint=True,
        )
    elif cat == "postit_low_light" or (is_illegible and spec.get("surface") == "postit"):
        # Sticky note on dim desk
        palette = [(248, 235, 134), (249, 206, 146), (206, 235, 178), (192, 224, 245)]
        note_bg = palette[seed % len(palette)]
        nx0, ny0, nx1, ny1 = 155, 115, w - 155, h - 115
        draw.rectangle([nx0 + 14, ny0 + 16, nx1 + 14, ny1 + 16], fill=(18, 16, 15))
        draw.rectangle([nx0, ny0, nx1, ny1], fill=note_bg)
        draw.rectangle([nx0, ny0, nx1, ny0 + 52], fill=tuple(max(0, c - 14) for c in note_bg))
        f_head = _load_font(42, bold=True)
        f_body = _load_font(16 if is_illegible else 33, bold=False)
        draw.text((nx0 + 48, ny0 + 78), title, fill=(32, 38, 66), font=f_head)
        y = ny0 + 158
        for ln in lines:
            ink = (145, 148, 158) if is_illegible else (38, 44, 78)
            draw.text((nx0 + 52, y), ln, fill=ink, font=f_body)
            y += 38 if is_illegible else 68
        degraded = _apply_camera_degradations(
            im,
            seed=seed,
            angle_deg=float(rng.uniform(-9.0, 9.0)),
            glare_pos=(0.48, 0.58) if is_illegible else None,
            glare_strength=0.78 if is_illegible else 0.0,
            low_light=0.56 if is_illegible else 0.64,
            blur_radius=2.8 if is_illegible else 0.65,
            noise_sigma=15.0 if is_illegible else 10.0,
            warm_tint=True,
        )
    else:
        # Handwritten wall/desk calendar grid
        cx0, cy0, cx1, cy1 = 90, 80, w - 90, h - 80
        draw.rectangle([cx0, cy0, cx1, cy1], fill=(246, 243, 236), outline=(180, 175, 168), width=3)
        f_head = _load_font(38, bold=True)
        f_body = _load_font(15 if is_illegible else 26, bold=False)
        draw.text((cx0 + 44, cy0 + 34), title, fill=(36, 36, 40), font=f_head)
        # Draw subtle calendar grid lines
        grid_top = cy0 + 104
        col_w = (cx1 - cx0 - 60) // 3
        row_h = (cy1 - grid_top - 40) // 2
        for r in range(3):
            y_g = grid_top + r * row_h
            draw.line([(cx0 + 30, y_g), (cx1 - 30, y_g)], fill=(204, 200, 194), width=2)
        for c in range(4):
            x_g = cx0 + 30 + c * col_w
            draw.line([(x_g, grid_top), (x_g, grid_top + 2 * row_h)], fill=(204, 200, 194), width=2)
        y = grid_top + 32
        for idx, ln in enumerate(lines):
            ink = (158, 156, 152) if is_illegible else (30, 56, 118)
            x_off = cx0 + 46 + (idx % 2) * 16
            draw.text((x_off, y), ln, fill=ink, font=f_body)
            y += 40 if is_illegible else 74
        degraded = _apply_camera_degradations(
            im,
            seed=seed,
            angle_deg=float(rng.uniform(-6.5, 6.5)),
            glare_pos=(0.56, 0.52) if is_illegible else (0.32, 0.28),
            glare_strength=0.88 if is_illegible else 0.36,
            low_light=0.72,
            blur_radius=2.9 if is_illegible else 0.5,
            noise_sigma=12.0 if is_illegible else 7.0,
            warm_tint=True,
        )

    # Downsample with exact iOS parity (1024px direct / 512px batch, JPEG 0.82)
    max_side = _max_side_for_modality(modality)
    dw, dh = degraded.size
    longest = max(dw, dh)
    if longest > max_side:
        scale = max_side / float(longest)
        degraded = degraded.resize(
            (max(1, int(round(dw * scale))), max(1, int(round(dh * scale)))),
            Image.Resampling.LANCZOS,
        )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    degraded.save(dst_path, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return {
        "width": degraded.size[0],
        "height": degraded.size[1],
        "max_side": max_side,
        "jpeg_quality": JPEG_QUALITY,
        "bytes": dst_path.stat().st_size,
    }


def build_v4_1_vlm_record(spec: dict[str, Any], *, rel_image_path: str) -> dict[str, Any]:
    """Construct a strict v4.1 wrapped VLM record from a manifest or seed spec."""
    sid = spec["synthetic_id"]
    split = spec["target_split"]
    lang = spec["language"]
    modality = spec["modality"]
    btag = spec["behavior_tag"]
    provenance = spec.get("provenance", "b30_real_iphone_vlm")
    dev_lang = "Spanish" if lang.startswith("es") else "English"

    if modality == "vlm_map_reduce_batch":
        sys_prompt = build_v4_1_system_prompt("vision_batch", dev_lang, None)
        rec: dict[str, Any] = {
            "modality": "vlm_map_reduce_batch",
            "images": [rel_image_path],
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": spec["user_prompt"]},
                {"role": "assistant", "content": spec["assistant_reply"]},
            ],
        }
        return {
            "synthetic_id": sid,
            "target_split": split,
            "behavior_tag": btag,
            "language": lang,
            "modality": modality,
            "provenance": provenance,
            "record": rec,
        }

    # Direct VLM (1024px)
    date_iso = spec["anchor_date"]
    tz = spec.get("tz", "-06:00" if lang.startswith("es") else "-05:00")
    ct_line = _format_current_time(date_iso, spec.get("anchor_hour", 9), spec.get("anchor_min", 20), tz)
    sys_prompt = build_v4_1_system_prompt("companion", dev_lang, ct_line)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": spec["user_prompt"]},
    ]

    action = spec["action"]
    if action == "abstain_illegible":
        messages.append({"role": "assistant", "content": spec["assistant_reply"]})
    elif action == "schedule_event":
        ev = spec["event"]
        ev_date = ev["startISO"][:10]
        cal_name = ev.get("primary_calendar", "Personal")
        cal_provider = ev.get("provider", "apple")
        busy_tasks = ev.get("busy_tasks", [])
        busy_events = ev.get("busy_events", [])
        messages.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": f"call_{sid}_1",
                            "type": "function",
                            "function": {
                                "name": "list_today_tasks",
                                "arguments": {
                                    "startISO": f"{ev_date}T00:00:00{tz}",
                                    "endISO": f"{ev_date}T23:59:59{tz}",
                                },
                            },
                        },
                        {
                            "id": f"call_{sid}_2",
                            "type": "function",
                            "function": {
                                "name": "list_calendar_events",
                                "arguments": {
                                    "startISO": f"{ev_date}T00:00:00{tz}",
                                    "endISO": f"{ev_date}T23:59:59{tz}",
                                    "provider": "all",
                                },
                            },
                        },
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": f"call_{sid}_1",
                    "name": "list_today_tasks",
                    "content": json.dumps(
                        {
                            "date": ev_date,
                            "currentTimeISO": f"{date_iso}T09:20:00{tz}",
                            "taskCount": len(busy_tasks),
                            "tasks": busy_tasks,
                        },
                        ensure_ascii=False,
                    ),
                },
                {
                    "role": "tool",
                    "tool_call_id": f"call_{sid}_2",
                    "name": "list_calendar_events",
                    "content": json.dumps(
                        {
                            "calendars": [
                                {"ref": "CAL1", "name": cal_name, "provider": cal_provider, "isPrimary": True, "writable": True}
                            ],
                            "eventCount": len(busy_events),
                            "events": busy_events,
                        },
                        ensure_ascii=False,
                    ),
                },
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": f"call_{sid}_3",
                            "type": "function",
                            "function": {
                                "name": "propose_calendar_changes",
                                "arguments": {
                                    "planTitle": ev["planTitle"],
                                    "operations_json": json.dumps(
                                        [
                                            {
                                                "op": "create_event",
                                                "title": ev["title"],
                                                "startISO": ev["startISO"],
                                                "endISO": ev["endISO"],
                                                "location": ev.get("location", ""),
                                            }
                                        ],
                                        ensure_ascii=False,
                                    ),
                                },
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": f"call_{sid}_3",
                    "name": "propose_calendar_changes",
                    "content": json.dumps(
                        {
                            "status": "proposed",
                            "planTitle": ev["planTitle"],
                            "operationCount": 1,
                            "summary": ev["title"],
                        },
                        ensure_ascii=False,
                    ),
                },
                {"role": "assistant", "content": spec["assistant_reply"]},
            ]
        )
    elif action == "create_task":
        tk = spec["task"]
        messages.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": f"call_{sid}_1",
                            "type": "function",
                            "function": {
                                "name": "create_task",
                                "arguments": {
                                    "title": tk["title"],
                                    "emoji": tk.get("emoji", "📝"),
                                    "colorHex": tk.get("colorHex", "#FFF8E7"),
                                    "durationMinutes": tk["durationMinutes"],
                                    "subtasks": tk["subtasks"],
                                },
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": f"call_{sid}_1",
                    "name": "create_task",
                    "content": json.dumps(
                        {
                            "status": "created",
                            "taskId": f"task-{sid.lower()}",
                            "title": tk["title"],
                            "durationMinutes": tk["durationMinutes"],
                            "sectionRaw": "anytime",
                        },
                        ensure_ascii=False,
                    ),
                },
                {"role": "assistant", "content": spec["assistant_reply"]},
            ]
        )
    elif action == "create_action_plan":
        pl = spec["plan"]
        messages.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": f"call_{sid}_1",
                            "type": "function",
                            "function": {
                                "name": "create_action_plan",
                                "arguments": {
                                    "planTitle": pl["planTitle"],
                                    "tasksJSON": json.dumps(pl["tasks"], ensure_ascii=False),
                                },
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": f"call_{sid}_1",
                    "name": "create_action_plan",
                    "content": json.dumps(
                        {
                            "status": "proposed",
                            "planTitle": pl["planTitle"],
                            "taskCount": len(pl["tasks"]),
                        },
                        ensure_ascii=False,
                    ),
                },
                {"role": "assistant", "content": spec["assistant_reply"]},
            ]
        )
    else:
        raise ValueError(f"Unsupported action: {action}")

    rec = {
        "modality": "vlm_direct",
        "images": [rel_image_path],
        "tools": TOOL_SPECS_V4_1,
        "messages": messages,
    }
    return {
        "synthetic_id": sid,
        "target_split": split,
        "behavior_tag": btag,
        "language": lang,
        "modality": modality,
        "provenance": provenance,
        "record": rec,
    }


def _build_seed_specs() -> list[dict[str, Any]]:
    """56 bilingual realistic degraded-capture specs (44 test_ood, 8 train, 4 valid)."""
    specs: list[dict[str, Any]] = []

    # --- A) Receipts with angle & glare (14 rows: 11 test_ood, 2 train, 1 valid) ---
    receipt_cases = [
        # (idx, split, lang, slug, title, lines, date, ev_date, start, end, loc, user_prompt, reply, action)
        (1, "test_ood", "es-MX", "recibo_taller_glare_es", "TALLER MECANICO SUR", ["Servicio frenos #4481", "Entrega: 14 May 2026", "Hora: 17:30", "Total: $2,450 MXN"], "2026-05-12", "2026-05-14", "17:30:00", "18:15:00", "Taller Mecánico Sur", "Saca la fecha y hora de entrega de este ticket doblado del taller y ponlo en mi agenda.", "El jueves 14 de mayo a las 17:30 está libre, así que preparé el evento para recoger el coche en Taller Mecánico Sur en tu calendario Personal. Confirma abajo para guardarlo.", "schedule_event"),
        (2, "test_ood", "es-MX", "recibo_tintoreria_angulo_es", "TINTORERIA ROMA", ["Nota #908 - Traje gris", "Recoger: 19 May 2026", "13:00 hrs", "Pagado $310"], "2026-05-16", "2026-05-19", "13:00:00", "13:30:00", "Tintorería Roma", "Anota en mi calendario cuándo recojo el traje según esta nota tomada de lado.", "Tu martes 19 de mayo a las 13:00 está despejado; dejé listo el recordatorio de Tintorería Roma en tu calendario Personal. Toca confirmar abajo.", "schedule_event"),
        (3, "test_ood", "es-MX", "recibo_optica_reflejo_es", "OPTICA CENTRAL", ["Lentes antireflejante", "Cita ajuste: 22 May 2026", "11:15 a.m.", "Sucursal Del Valle"], "2026-05-18", "2026-05-22", "11:15:00", "11:45:00", "Óptica Central Del Valle", "Mira este comprobante con reflejo y agenda el ajuste de mis lentes.", "El viernes 22 de mayo a las 11:15 tienes espacio; propuse la cita en Óptica Central Del Valle dentro de tu calendario Personal. Solo falta tu confirmación.", "schedule_event"),
        (4, "test_ood", "es-MX", "recibo_farmacia_reembolso_es", "FARMACIA SAN PABLO", ["Folio 77219 - 08 Jun 2026", "Vitamina D + Paracetamol", "Total $684.50 MXN", "Facturar antes de fin de mes"], "2026-06-09", None, None, None, None, "Con este ticket térmico medio borroso créame una tarea para pedir factura y subir el reembolso.", "Creé la tarea para facturar el ticket de Farmacia San Pablo ($684.50 MXN) y subir tu reembolso con tres pasos breves.", "create_task"),
        (5, "test_ood", "es-MX", "recibo_veterinaria_vacuna_es", "CLINICA VET LOMAS", ["Paciente: Milo", "Refuerzo rabia: 26 May 2026", "16:00 hrs", "Dra. Ortega"], "2026-05-20", "2026-05-26", "16:00:00", "16:45:00", "Clínica Vet Lomas", "Programa la vacuna de Milo que viene impresa en este recibo inclinado.", "El martes 26 de mayo a las 16:00 está disponible; preparé la cita de Milo con la Dra. Ortega en tu calendario Personal. Confírmala abajo.", "schedule_event"),
        (6, "test_ood", "en-US", "receipt_dryclean_glare_en", "WESTSIDE CLEANERS", ["Ticket #3142 - 2 shirts", "Pickup: May 28, 2026", "5:30 PM", "Balance $24.00"], "2026-05-25", "2026-05-28", "17:30:00", "18:00:00", "Westside Cleaners", "Read this tilted cleaner slip and put the pickup time on my schedule.", "Thursday, May 28 at 5:30 PM is open, so I drafted the Westside Cleaners pickup on your Personal calendar. Tap confirm below to add it.", "schedule_event"),
        (7, "test_ood", "en-US", "receipt_bike_shop_en", "OAKLAND BIKE CO", ["Tune-up #518", "Ready: Jun 3, 2026", "2:00 PM", "Total $85.00"], "2026-06-01", "2026-06-03", "14:00:00", "14:30:00", "Oakland Bike Co", "Log my bicycle pickup from this glossy shop receipt onto my calendar.", "Wednesday, June 3 at 2:00 PM is clear; I queued the Oakland Bike Co pickup on your Personal calendar for 1-tap confirmation.", "schedule_event"),
        (8, "test_ood", "en-US", "receipt_hardware_return_en", "MIDTOWN HARDWARE", ["Order #8841 - 11 Jun 2026", "Brass hinge 2pk $19.40", "Return window: 30 days", "Keep receipt"], "2026-06-12", None, None, None, None, "Make a quick reminder task from this creased hardware slip to return the extra brass hinges.", "I created a 20-minute task to return the brass hinges to Midtown Hardware with the receipt steps attached.", "create_task"),
        (9, "test_ood", "en-US", "receipt_tailor_hem_en", "PARK AVE TAILOR", ["Hem navy trousers", "Fitting: Jun 17, 2026", "4:15 PM", "Stub #209"], "2026-06-14", "2026-06-17", "16:15:00", "16:45:00", "Park Ave Tailor", "Grab the trouser fitting slot from this angled tailor stub and schedule it.", "Wednesday, June 17 at 4:15 PM is open, so I drafted your Park Ave Tailor fitting on your Personal calendar. Confirm below to save it.", "schedule_event"),
        (10, "test_ood", "es-MX", "recibo_laboratorio_estudios_es", "LAB CHOPO NARVARTE", ["Perfil tiroideo - Ayuno 8h", "Cita: 23 Jun 2026", "07:45 hrs", "Orden 55102"], "2026-06-20", "2026-06-23", "07:45:00", "08:30:00", "Lab Chopo Narvarte", "Sube esta orden de laboratorio con brillo a mi calendario matutino.", "El martes 23 de junio a las 07:45 está libre; preparé tus estudios en Lab Chopo Narvarte en tu calendario Personal. Confirma abajo.", "schedule_event"),
        (11, "test_ood", "en-US", "receipt_shoe_repair_en", "COBBLE & SOLE", ["Resole brown boots", "Collect: Jun 25, 2026", "12:30 PM", "Claim #774"], "2026-06-22", "2026-06-25", "12:30:00", "13:00:00", "Cobble & Sole", "Add the boot collection from this faded ticket onto my calendar.", "Thursday, June 25 at 12:30 PM is free; I drafted the Cobble & Sole pickup on your Personal calendar. Tap confirm below.", "schedule_event"),
        (12, "train", "es-MX", "recibo_zapateria_train_es", "REPARADORA POLANCO", ["Tapas tacón negro", "Entrega: 02 Jul 2026", "18:00 hrs", "Nota #119"], "2026-06-30", "2026-07-02", "18:00:00", "18:30:00", "Reparadora Polanco", "Registra la entrega de zapatos de este recibo fotografiado en ángulo.", "El jueves 2 de julio a las 18:00 tienes espacio; dejé lista la entrega en Reparadora Polanco en tu calendario Personal. Confirma abajo.", "schedule_event"),
        (13, "train", "en-US", "receipt_pharmacy_train_en", "HARBOR PHARMACY", ["Rx #90412 Refill", "Ready: Jul 7, 2026", "10:30 AM", "Copay $12.00"], "2026-07-05", "2026-07-07", "10:30:00", "11:00:00", "Harbor Pharmacy", "Put this prescription pickup from the counter slip on my Tuesday morning.", "Tuesday, July 7 at 10:30 AM is open, so I drafted the Harbor Pharmacy pickup on your Personal calendar. Tap confirm below.", "schedule_event"),
        (14, "valid", "es-MX", "recibo_lavanderia_valid_es", "LAVANDERIA COYOACAN", ["Edredón matrimonial", "Recoger: 10 Jul 2026", "15:00 hrs", "Folio 332"], "2026-07-08", "2026-07-10", "15:00:00", "15:30:00", "Lavandería Coyoacán", "Guarda en mi agenda el horario para recoger el edredón de esta nota.", "El viernes 10 de julio a las 15:00 está despejado; preparé la recolección en Lavandería Coyoacán en tu calendario Personal. Confirma abajo.", "schedule_event"),
    ]
    for idx, split, lang, slug, title, lines, adate, edate, st, en, loc, uprompt, reply, act in receipt_cases:
        item: dict[str, Any] = {
            "synthetic_id": f"V4-B30-RCP-{idx:02d}",
            "target_split": split,
            "behavior_tag": f"real_iphone_receipt_angled_glare_{lang[:2]}",
            "language": lang,
            "modality": "vlm_direct",
            "category": "receipt_angled_glare",
            "image_filename": f"{slug}.jpg",
            "scene_title": title,
            "scene_lines": lines,
            "anchor_date": adate,
            "user_prompt": uprompt,
            "assistant_reply": reply,
            "action": act,
            "provenance": "seed_degraded_iphone_vlm:b30_real_iphone_vlm",
        }
        tz = "-06:00" if lang.startswith("es") else "-05:00"
        if act == "schedule_event":
            item["event"] = {
                "planTitle": title.title(),
                "title": title.title(),
                "startISO": f"{edate}T{st}{tz}",
                "endISO": f"{edate}T{en}{tz}",
                "location": loc,
                "primary_calendar": "Personal",
                "provider": "apple",
            }
        else:
            item["task"] = {
                "title": "Facturar y subir reembolso Farmacia San Pablo" if lang.startswith("es") else "Return extra brass hinges to Midtown Hardware",
                "emoji": "🧾",
                "colorHex": "#FFF8E7",
                "durationMinutes": 20,
                "subtasks": (
                    ["Entrar al portal con folio 77219", "Descargar PDF y XML", "Subir comprobante de $684.50 MXN"]
                    if lang.startswith("es")
                    else ["Pack unopened brass hinges", "Bring Order #8841 receipt", "Drop off at Midtown Hardware"]
                ),
            }
        specs.append(item)

    # --- B) Post-its in low light (13 rows: 10 test_ood, 2 train, 1 valid) ---
    postit_cases = [
        (1, "test_ood", "es-MX", "postit_super_oscuridad_es", "SUPER HOY", ["- Aguacate y limones", "- Leche deslactosada", "- Pan integral", "- Café molido"], "2026-05-15", "Convierte este post-it con poca luz en una sola tarea de compras con subtareas.", "Creé tu tarea de compras del súper con los cuatro artículos del post-it como subtareas.", "Compras del súper", ["Comprar aguacate y limones", "Comprar leche deslactosada", "Comprar pan integral", "Comprar café molido"], 35),
        (2, "test_ood", "es-MX", "postit_mudanza_sombra_es", "CAJAS SALA", ["- Comprar cinta canela", "- Etiquetar libros", "- Desarmar lámpara", "- Avisar a portería"], "2026-05-21", "Pasa los pendientes de esta nota amarilla oscura a una tarea ordenada.", "Agregué la tarea para preparar las cajas de la sala con los cuatro pasos de tu post-it.", "Preparar cajas de la sala", ["Comprar cinta canela", "Etiquetar libros", "Desarmar lámpara", "Avisar a portería"], 50),
        (3, "test_ood", "es-MX", "postit_viaje_noche_es", "MALETA OAXACA", ["- Cargador USB-C", "- Bloqueador solar", "- Tenis cómodos", "- Identificación"], "2026-05-29", "Arma una tarea rápida con esta lista escrita en post-it bajo luz tenue.", "Listo, guardé la tarea de maleta para Oaxaca con los cuatro elementos como subtareas.", "Empacar maleta para Oaxaca", ["Empacar cargador USB-C", "Meter bloqueador solar", "Incluir tenis cómodos", "Guardar identificación"], 25),
        (4, "test_ood", "es-MX", "postit_carro_verificacion_es", "VERIFICACION", ["- Revisar multas", "- Sacar cita portal", "- Llevar tarjeta circ.", "- Efectivo caseta"], "2026-06-04", "Organiza los pasos de esta nota pegada en el escritorio en una tarea.", "Creé la tarea de verificación vehicular con los cuatro pasos exactos de tu nota.", "Trámite de verificación vehicular", ["Revisar multas pendientes", "Sacar cita en el portal", "Llevar tarjeta de circulación", "Llevar efectivo"], 45),
        (5, "test_ood", "es-MX", "postit_cumple_mama_es", "CENA MAMA", ["- Pedir pastel tres leches", "- Flores blancas", "- Reservar mesa 8pm", "- Imprimir foto"], "2026-06-11", "Saca los puntos de este post-it medio oscuro y hazme un checklist en una tarea.", "Listo, creé la tarea para organizar la cena de mamá con los cuatro preparativos.", "Organizar cena de mamá", ["Pedir pastel tres leches", "Comprar flores blancas", "Reservar mesa a las 8 pm", "Imprimir foto"], 40),
        (6, "test_ood", "en-US", "postit_desk_dim_en", "MONDAY PREP", ["- Export Q2 slides", "- Email Maya budget", "- Book quiet room", "- Test projector"], "2026-06-01", "Turn this dimly lit yellow sticky note into a single prep task with subtasks.", "I created a Monday Prep task with all four items from your sticky note as subtasks.", "Monday Prep", ["Export Q2 slides", "Email Maya the budget", "Book quiet room", "Test projector"], 45),
        (7, "test_ood", "en-US", "postit_garden_shadow_en", "BALCONY PLANTS", ["- Buy potting soil", "- Repot basil", "- Trim rosemary", "- Water ferns"], "2026-06-06", "Capture these shaded sticky-note chores as one weekend task.", "I added a Balcony Plants task with the four gardening steps from your note.", "Balcony Plants Care", ["Buy potting soil", "Repot basil", "Trim rosemary", "Water ferns"], 40),
        (8, "test_ood", "en-US", "postit_camping_lowlight_en", "CAMP GEAR", ["- Check tent stakes", "- Charge headlamp", "- Pack rain shell", "- Refill fuel"], "2026-06-13", "Extract my camping checklist from this low-light sticky note into a task.", "I saved a Camp Gear Checklist task with all four steps from your sticky note.", "Camp Gear Checklist", ["Check tent stakes", "Charge headlamp", "Pack rain shell", "Refill fuel"], 30),
        (9, "test_ood", "en-US", "postit_tax_docs_en", "TAX FOLDER", ["- Download 1099 PDF", "- Scan charity slip", "- Save rent ledger", "- Share with CPA"], "2026-06-18", "Put the items from this shadowed desk note into one task for later.", "I created a Tax Folder task with the four document steps listed on your note.", "Assemble Tax Folder", ["Download 1099 PDF", "Scan charity slip", "Save rent ledger", "Share with CPA"], 45),
        (10, "test_ood", "es-MX", "postit_cocina_despensa_es", "DESPENSA", ["- Aceite de oliva", "- Arroz integral", "- Frijol negro", "- Papel aluminio"], "2026-06-24", "Anota lo que dice este papelito pegado en la alacena como tarea única.", "Guardé la tarea de despensa con los cuatro básicos que anotaste en el post-it.", "Surtir despensa", ["Comprar aceite de oliva", "Comprar arroz integral", "Comprar frijol negro", "Comprar papel aluminio"], 30),
        (11, "train", "es-MX", "postit_estudio_train_es", "ENTREGABLE LUN", ["- Limpiar gráficas", "- Revisar ortografía", "- Exportar PDF", "- Mandar liga"], "2026-07-03", "Pasa esta nota adhesiva con sombra a una tarea con sus subtareas.", "Creé la tarea del entregable del lunes con los cuatro pasos de tu post-it.", "Cerrar entregable del lunes", ["Limpiar gráficas", "Revisar ortografía", "Exportar PDF", "Mandar liga"], 50),
        (12, "train", "en-US", "postit_errands_train_en", "SATURDAY RUN", ["- Drop library books", "- Buy AA batteries", "- Pick up stamps", "- Wash car"], "2026-07-04", "Make one errand task from this warm-lit sticky note.", "I created a Saturday Errands task with the four stops from your sticky note.", "Saturday Errands", ["Drop library books", "Buy AA batteries", "Pick up stamps", "Wash car"], 60),
        (13, "valid", "en-US", "postit_gym_valid_en", "GYM BAG", ["- Clean sneakers", "- Fresh towel", "- Padlock", "- Water bottle"], "2026-07-09", "Save this dim sticky note as a quick gym bag packing task.", "I added a Pack Gym Bag task with all four items from your sticky note.", "Pack Gym Bag", ["Pack clean sneakers", "Add fresh towel", "Bring padlock", "Fill water bottle"], 15),
    ]
    for idx, split, lang, slug, title, lines, adate, uprompt, reply, ttitle, subs, dur in postit_cases:
        specs.append(
            {
                "synthetic_id": f"V4-B30-PST-{idx:02d}",
                "target_split": split,
                "behavior_tag": f"real_iphone_postit_low_light_{lang[:2]}",
                "language": lang,
                "modality": "vlm_direct",
                "category": "postit_low_light",
                "image_filename": f"{slug}.jpg",
                "scene_title": title,
                "scene_lines": lines,
                "anchor_date": adate,
                "user_prompt": uprompt,
                "assistant_reply": reply,
                "action": "create_task",
                "task": {
                    "title": ttitle,
                    "emoji": "🗒️",
                    "colorHex": "#F4E9B8",
                    "durationMinutes": dur,
                    "subtasks": subs,
                },
                "provenance": "seed_degraded_iphone_vlm:b30_real_iphone_vlm",
            }
        )

    # --- C) Handwritten calendars with angle/glare/low-light (13 rows: 10 test_ood, 2 train, 1 valid) ---
    cal_cases = [
        (1, "test_ood", "es-MX", "cal_pared_dentista_es", "MAYO 2026 - PARED", ["Jue 14: 10:00 Dentista Dra. Ruiz", "Vie 15: Cumple Luis", "Dom 17: Comida abuela"], "2026-05-12", "2026-05-14", "10:00:00", "11:00:00", "Consultorio Dra. Ruiz", "Agenda la cita del dentista que anoté a mano en este calendario de pared.", "El jueves 14 de mayo a las 10:00 está libre; dejé preparada la cita con la Dra. Ruiz en tu calendario Personal. Confirma abajo.", "Dentista Dra. Ruiz"),
        (2, "test_ood", "es-MX", "cal_mesa_fisioterapia_es", "MAYO 2026 - ESCRITORIO", ["Lun 18: 18:30 Fisioterapia rodilla", "Mie 20: Pago luz", "Sab 23: Partido"], "2026-05-16", "2026-05-18", "18:30:00", "19:30:00", "Clínica de Fisioterapia", "Pasa mi sesión de fisioterapia de este calendario de escritorio al digital.", "El lunes 18 de mayo a las 18:30 tienes hueco; propuse tu sesión de fisioterapia en tu calendario Personal. Toca confirmar abajo.", "Fisioterapia rodilla"),
        (3, "test_ood", "es-MX", "cal_agenda_junta_es", "SEMANA 21 MAYO", ["Jue 21: 09:30 Junta condominio", "Vie 22: Revisar gas", "Sab 23: Mercado"], "2026-05-19", "2026-05-21", "09:30:00", "10:30:00", "Salón del edificio", "Mete a mi calendario la junta de condominio que está escrita en esta hoja.", "El jueves 21 de mayo a las 09:30 está despejado; preparé la junta de condominio en tu calendario Personal. Confírmala abajo.", "Junta de condominio"),
        (4, "test_ood", "es-MX", "cal_pizarron_pediatra_es", "JUNIO 2026", ["Mar 02: 12:00 Pediatra Sofia", "Jue 04: Junta escuela", "Vie 05: Pagar agua"], "2026-05-30", "2026-06-02", "12:00:00", "13:00:00", "Consultorio Pediatra", "Registra la cita del pediatra de Sofía que aparece en este calendario fotografiado de lado.", "El martes 2 de junio a las 12:00 está disponible; dejé lista la cita con el pediatra de Sofía en tu calendario Personal. Confirma abajo.", "Pediatra Sofía"),
        (5, "test_ood", "es-MX", "cal_cuaderno_plomero_es", "JUNIO 2026", ["Mie 10: 15:00 Viene plomero cocina", "Vie 12: Entregar llaves", "Dom 14: Visita"], "2026-06-08", "2026-06-10", "15:00:00", "16:00:00", "Casa", "Apunta la visita del plomero de esta página de agenda escrita a mano.", "El miércoles 10 de junio a las 15:00 está libre; propuse la visita del plomero en tu calendario Personal. Solo confirma abajo.", "Visita del plomero"),
        (6, "test_ood", "en-US", "cal_wall_vet_en", "JUNE 2026 WALL", ["Thu Jun 4: 11:00 AM Vet checkup", "Sat Jun 6: Farmers market", "Mon Jun 8: Rent due"], "2026-06-02", "2026-06-04", "11:00:00", "12:00:00", "Neighborhood Vet", "Copy the vet checkup from my handwritten wall calendar into my digital calendar.", "Thursday, June 4 at 11:00 AM is free, so I drafted the vet checkup on your Personal calendar. Tap confirm below to save it.", "Vet checkup"),
        (7, "test_ood", "en-US", "cal_desk_piano_en", "JUNE 2026 DESK", ["Tue Jun 9: 5:00 PM Piano lesson", "Thu Jun 11: Book club", "Fri Jun 12: Haircut"], "2026-06-07", "2026-06-09", "17:00:00", "18:00:00", "Music Studio", "Put Tuesday's piano lesson from this angled desk calendar onto my schedule.", "Tuesday, June 9 at 5:00 PM is clear; I queued your piano lesson on your Personal calendar for 1-tap confirmation.", "Piano lesson"),
        (8, "test_ood", "en-US", "cal_planner_dentist_en", "WEEK OF JUN 15", ["Tue Jun 16: 8:30 AM Dental cleaning", "Thu Jun 18: Call landlord", "Sat Jun 20: Brunch"], "2026-06-14", "2026-06-16", "08:30:00", "09:30:00", "Downtown Dental", "Schedule the dental cleaning shown on this dimly lit paper planner.", "Tuesday, June 16 at 8:30 AM is open; I drafted your dental cleaning on your Personal calendar. Confirm below to save it.", "Dental cleaning"),
        (9, "test_ood", "en-US", "cal_fridge_inspection_en", "JUNE 2026 FRIDGE", ["Fri Jun 19: 2:30 PM Boiler inspection", "Sun Jun 21: Dad call", "Tue Jun 23: Car wash"], "2026-06-17", "2026-06-19", "14:30:00", "15:30:00", "Home", "Add the boiler inspection from this fridge calendar snapshot to my agenda.", "Friday, June 19 at 2:30 PM is available, so I queued the boiler inspection on your Personal calendar. Tap confirm below.", "Boiler inspection"),
        (10, "test_ood", "es-MX", "cal_refri_notario_es", "JUNIO 2026 REFRI", ["Jue 25: 11:30 Firma notaria", "Sab 27: Boda Ana", "Lun 29: Banco"], "2026-06-22", "2026-06-25", "11:30:00", "12:30:00", "Notaría 42", "Sube la firma en la notaría de este calendario del refrigerador a mi agenda.", "El jueves 25 de junio a las 11:30 está libre; preparé la firma en notaría en tu calendario Personal. Confirma abajo.", "Firma en notaría"),
        (11, "train", "es-MX", "cal_pared_train_es", "JULIO 2026", ["Mie 01: 16:30 Clase manejo", "Vie 03: Cena oficina", "Dom 05: Parque"], "2026-06-29", "2026-07-01", "16:30:00", "17:30:00", "Escuela de manejo", "Agenda la clase de manejo de este calendario escrito a pluma.", "El miércoles 1 de julio a las 16:30 está despejado; dejé lista tu clase de manejo en tu calendario Personal. Confirma abajo.", "Clase de manejo"),
        (12, "train", "en-US", "cal_desk_train_en", "JULY 2026 DESK", ["Mon Jul 6: 3:00 PM Eye exam", "Wed Jul 8: Trivia night", "Fri Jul 10: Flight"], "2026-07-04", "2026-07-06", "15:00:00", "16:00:00", "Vision Care", "Log Monday's eye exam from this paper desk calendar.", "Monday, July 6 at 3:00 PM is free; I drafted your eye exam on your Personal calendar. Tap confirm below.", "Eye exam"),
        (13, "valid", "es-MX", "cal_agenda_valid_es", "JULIO 2026", ["Vie 10: 09:00 Mantenimiento boiler", "Sab 11: Cine", "Lun 13: Entrega"], "2026-07-08", "2026-07-10", "09:00:00", "10:00:00", "Casa", "Pasa el mantenimiento del boiler de esta agenda de papel a mi calendario.", "El viernes 10 de julio a las 09:00 tienes espacio; propuse el mantenimiento del boiler en tu calendario Personal. Confirma abajo.", "Mantenimiento boiler"),
    ]
    for idx, split, lang, slug, title, lines, adate, edate, st, en, loc, uprompt, reply, evtitle in cal_cases:
        tz = "-06:00" if lang.startswith("es") else "-05:00"
        specs.append(
            {
                "synthetic_id": f"V4-B30-CAL-{idx:02d}",
                "target_split": split,
                "behavior_tag": f"real_iphone_handwritten_calendar_{lang[:2]}",
                "language": lang,
                "modality": "vlm_direct",
                "category": "handwritten_calendar",
                "image_filename": f"{slug}.jpg",
                "scene_title": title,
                "scene_lines": lines,
                "anchor_date": adate,
                "user_prompt": uprompt,
                "assistant_reply": reply,
                "action": "schedule_event",
                "event": {
                    "planTitle": evtitle,
                    "title": evtitle,
                    "startISO": f"{edate}T{st}{tz}",
                    "endISO": f"{edate}T{en}{tz}",
                    "location": loc,
                    "primary_calendar": "Personal",
                    "provider": "google" if idx % 2 == 0 else "apple",
                },
                "provenance": "seed_degraded_iphone_vlm:b30_real_iphone_vlm",
            }
        )

    # --- D) "Texto ilegible en 512px" & honest abstention without hallucinating hours/dates (16 rows: 13 test_ood, 2 train, 1 valid) ---
    illegible_cases = [
        # Batch 512px cases (vision_batch)
        (1, "test_ood", "es-MX", "vlm_map_reduce_batch", "receipt", "ilegible_512_recibo_clinica_es", "CLINICA SANTA FE", ["Cita control ???", "Fecha: ??/??/2026", "Hora: ??:?? hrs"], "2026-05-14",
         "Batch 1 of 2 (1 photo(s)).\nUser request: Extrae la fecha y hora exacta de mi cita médica de este lote.\nList concise, factual bullet points of every relevant object, area, visible text, or needed action you observe in these photos. Use the same language as the user request. No preamble.",
         "- La foto 1 muestra un recibo de Clínica Santa Fe tomado con reflejo y baja nitidez.\n- La fecha y la hora exacta de la cita son ilegibles a esta resolución de 512px; no se debe adivinar el horario y conviene pedir confirmación o una foto más nítida."),
        (2, "test_ood", "es-MX", "vlm_map_reduce_batch", "receipt", "ilegible_512_ticket_estacionamiento_es", "ESTACIONAMIENTO REFORMA", ["Boleto #????", "Entrada: ??:??", "Vence: ??:??"], "2026-05-17",
         "Batch 1 of 2 (1 photo(s)).\nUser request: Saca la hora límite del estacionamiento para poner una alarma.\nList concise, factual bullet points of every relevant object, area, visible text, or needed action you observe in these photos. Use the same language as the user request. No preamble.",
         "- La foto 1 muestra un boleto de Estacionamiento Reforma muy borroso por desenfoque y brillo.\n- Las horas de entrada y vencimiento resultan ilegibles en 512px; requiere confirmación manual del usuario sin inventar horarios."),
        (3, "test_ood", "es-MX", "vlm_map_reduce_batch", "postit", "ilegible_512_postit_hora_es", "LLAMAR BANCO", ["Preguntar folio ????", "Marcar antes de ??:??", "Ext ???"], "2026-05-20",
         "Batch 1 of 2 (1 photo(s)).\nUser request: Lee la hora límite y extensión de este post-it para agendar la llamada.\nList concise, factual bullet points of every relevant object, area, visible text, or needed action you observe in these photos. Use the same language as the user request. No preamble.",
         "- La foto 1 muestra un post-it con el encabezado visible 'LLAMAR BANCO' bajo poca luz.\n- El folio, la hora límite y la extensión están borrosos e ilegibles a 512px; falta confirmación del usuario antes de agendar."),
        (4, "test_ood", "es-MX", "vlm_map_reduce_batch", "calendar", "ilegible_512_calendario_pared_es", "MAYO 2026", ["Jue ??: ??:?? ???", "Vie ??: ????", "Dom ??: ????"], "2026-05-22",
         "Batch 1 of 2 (1 photo(s)).\nUser request: Saca todas las fechas y horas anotadas en este calendario de pared.\nList concise, factual bullet points of every relevant object, area, visible text, or needed action you observe in these photos. Use the same language as the user request. No preamble.",
         "- La foto 1 muestra un calendario de pared con el encabezado 'MAYO 2026' pero con fuerte reflejo sobre la cuadrícula.\n- Los días y horarios escritos a mano son ilegibles a esta resolución de 512px; no se pueden confirmar fechas ni horas sin una foto más cercana."),
        (5, "test_ood", "en-US", "vlm_map_reduce_batch", "receipt", "illegible_512_clinic_slip_en", "BAYVIEW DENTAL", ["Follow-up: ??/??", "Time: ??:?? ??", "Room ??"], "2026-05-26",
         "Batch 1 of 2 (1 photo(s)).\nUser request: Extract the exact follow-up date and time from my dental slip.\nList concise, factual bullet points of every relevant object, area, visible text, or needed action you observe in these photos. Use the same language as the user request. No preamble.",
         "- Photo 1 shows a Bayview Dental slip with heavy glare and low contrast across the body text.\n- The follow-up date, time, and room number are unreadable at 512px resolution; ask the user to confirm the exact slot instead of guessing."),
        (6, "test_ood", "en-US", "vlm_map_reduce_batch", "postit", "illegible_512_postit_meeting_en", "CLIENT CALL", ["Dial-in ???-???", "At ??:?? ??", "Code ????"], "2026-05-29",
         "Batch 1 of 2 (1 photo(s)).\nUser request: Pull the meeting time and dial-in code from this sticky note.\nList concise, factual bullet points of every relevant object, area, visible text, or needed action you observe in these photos. Use the same language as the user request. No preamble.",
         "- Photo 1 shows a dimly lit sticky note with the heading 'CLIENT CALL'.\n- The meeting time, phone number, and access code are blurred and illegible at 512px; do not infer a time without user confirmation."),
        (7, "test_ood", "en-US", "vlm_map_reduce_batch", "calendar", "illegible_512_wall_calendar_en", "JUNE 2026", ["Tue ??: ??:?? ???", "Thu ??: ????", "Fri ??: ????"], "2026-06-03",
         "Batch 1 of 2 (1 photo(s)).\nUser request: List every appointment date and time written on this wall calendar.\nList concise, factual bullet points of every relevant object, area, visible text, or needed action you observe in these photos. Use the same language as the user request. No preamble.",
         "- Photo 1 shows a 'JUNE 2026' wall calendar grid obscured by specular glare and blur.\n- The handwritten appointment dates and times are unreadable at 512px; request a closer, clearer shot before scheduling anything."),
        # Direct 1024px honest abstention cases (no hallucinated calendar/task calls!)
        (8, "test_ood", "es-MX", "vlm_direct", "receipt", "ilegible_direct_recibo_luz_es", "RECIBO SERVICIO", ["Vence: ?? ??? 2026", "Monto: $???", "Ref: ????????"], "2026-06-05",
         "Agéndame la fecha límite de pago de este recibo que salió con muchísimo brillo.",
         "No puedo leer la fecha límite ni el monto porque el reflejo tapa el texto del recibo. Dime la fecha exacta o tómale otra foto sin brillo y lo agendo enseguida."),
        (9, "test_ood", "es-MX", "vlm_direct", "postit", "ilegible_direct_postit_borroso_es", "CITA BANCO", ["Dia ?? a las ??:??", "Sucursal ????"], "2026-06-08",
         "Pon en mi calendario la cita del banco que anoté en este post-it borroso.",
         "Alcanzo a ver el título 'CITA BANCO', pero el día y la hora están demasiado borrosos para leerlos con certeza. Confírmame la fecha y hora exacta para no agendarlo mal."),
        (10, "test_ood", "es-MX", "vlm_direct", "calendar", "ilegible_direct_cal_sombra_es", "JUNIO 2026", ["Jue ??: ??:?? ???", "Nota ilegible"], "2026-06-11",
         "Agrega a mi agenda la junta del jueves que está marcada en este calendario oscuro.",
         "La sombra y el desenfoque impiden leer la hora y el detalle de la junta del jueves en la foto. ¿Me pasas la hora exacta o una foto con más luz para crearla?"),
        (11, "test_ood", "en-US", "vlm_direct", "receipt", "illegible_direct_receipt_glare_en", "AUTO SERVICE", ["Pickup: ??/??/2026", "Time: ??:?? ??", "Bay ??"], "2026-06-15",
         "Put the car pickup date and time from this washed-out receipt on my calendar.",
         "The glare washes out the pickup date and time on this Auto Service receipt, so I did not create an event. Share the exact day and time or retake the photo without glare and I will schedule it."),
        (12, "test_ood", "en-US", "vlm_direct", "postit", "illegible_direct_postit_blur_en", "FLIGHT CHECKIN", ["Depart ??:?? ??", "Gate ??"], "2026-06-18",
         "Schedule my flight check-in reminder from this blurry sticky note.",
         "I can read 'FLIGHT CHECKIN' at the top, but the departure time and gate are too blurry to verify. Tell me the exact departure time and I will set the reminder."),
        (13, "test_ood", "en-US", "vlm_direct", "calendar", "illegible_direct_cal_glare_en", "JUNE 2026", ["Wed ??: ??:?? ???"], "2026-06-21",
         "Book Wednesday's appointment from this glossy wall calendar photo.",
         "Specular glare hides the handwritten date and time for Wednesday on your June 2026 calendar. Let me know the exact slot or snap a clearer angle so I can add it accurately."),
        # Train & valid honest abstention examples so Stage-2 learns the behavior too
        (14, "train", "es-MX", "vlm_map_reduce_batch", "receipt", "ilegible_512_train_es", "OPTICA SUR", ["Entrega: ??/??", "Hora: ??:??"], "2026-07-02",
         "Batch 1 of 2 (1 photo(s)).\nUser request: Identifica la fecha y hora de entrega en este comprobante borroso.\nList concise, factual bullet points of every relevant object, area, visible text, or needed action you observe in these photos. Use the same language as the user request. No preamble.",
         "- La foto 1 muestra un comprobante de Óptica Sur con reflejo intenso y texto pequeño borroso.\n- La fecha y hora de entrega son ilegibles en 512px; conviene pedir al usuario el horario exacto sin adivinar."),
        (15, "train", "en-US", "vlm_direct", "postit", "illegible_direct_train_en", "DENTIST", ["Date ??/??", "Time ??:??"], "2026-07-05",
         "Add the dentist time from this very dark sticky note to my schedule.",
         "I can see 'DENTIST' on the note, but the date and time are too dark and blurry to read reliably. Send me the exact date and time or a brighter photo and I will schedule it."),
        (16, "valid", "es-MX", "vlm_map_reduce_batch", "calendar", "ilegible_512_valid_es", "JULIO 2026", ["Mar ??: ??:?? ???"], "2026-07-08",
         "Batch 1 of 2 (1 photo(s)).\nUser request: Extrae el horario de la cita del martes de este calendario.\nList concise, factual bullet points of every relevant object, area, visible text, or needed action you observe in these photos. Use the same language as the user request. No preamble.",
         "- La foto 1 muestra un calendario de 'JULIO 2026' con brillo sobre las anotaciones a mano.\n- El día y la hora de la cita del martes son ilegibles a 512px; no se debe asumir ningún horario."),
    ]
    for idx, split, lang, mod, surf, slug, title, lines, adate, uprompt, reply in illegible_cases:
        specs.append(
            {
                "synthetic_id": f"V4-B30-ILG-{idx:02d}",
                "target_split": split,
                "behavior_tag": f"real_iphone_illegible_512px_honest_{lang[:2]}",
                "language": lang,
                "modality": mod,
                "category": "illegible_512px_honest",
                "surface": surf,
                "image_filename": f"{slug}.jpg",
                "scene_title": title,
                "scene_lines": lines,
                "anchor_date": adate,
                "user_prompt": uprompt,
                "assistant_reply": reply,
                "action": "abstain_illegible",
                "provenance": "seed_degraded_iphone_vlm:b30_real_iphone_vlm",
            }
        )

    return specs


def _load_existing_rows(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                rows[obj["synthetic_id"]] = obj
    return rows


def _write_rows(jsonl_path: Path, rows_by_id: dict[str, dict[str, Any]]) -> None:
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as fh:
        for sid in sorted(rows_by_id.keys()):
            fh.write(json.dumps(rows_by_id[sid], ensure_ascii=False) + "\n")


def ingest_manifest(manifest_path: Path, *, batch_dir: Path = BATCH_DIR) -> int:
    """Ingest real iPhone photos listed in real_photos_manifest.json into media_examples.jsonl."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = data.get("entries", [])
    if not entries:
        print(f"No entries in {manifest_path} yet. Drop iPhone photos into raw_photos/ and add entries.")
        return 0

    raw_dir = batch_dir / "raw_photos"
    images_dir = batch_dir / "images"
    jsonl_path = batch_dir / "media_examples.jsonl"
    rows_by_id = _load_existing_rows(jsonl_path)

    ingested = 0
    for entry in entries:
        src_rel = entry["raw_photo"]
        src_path = Path(src_rel) if Path(src_rel).is_absolute() else (raw_dir / src_rel)
        if not src_path.exists():
            raise FileNotFoundError(f"Missing real iPhone photo: {src_path}")
        out_name = entry.get("image_filename") or f"{Path(src_rel).stem}.jpg"
        dst_path = images_dir / out_name
        meta = preprocess_iphone_photo(src_path, dst_path, modality=entry["modality"])
        entry_copy = dict(entry)
        entry_copy.setdefault("provenance", "real_iphone_photo:b30_real_iphone_vlm")
        wrapped = build_v4_1_vlm_record(entry_copy, rel_image_path=f"images/{out_name}")
        errs = check_v4_1_record(wrapped, is_export=False, media_root=batch_dir)
        if errs:
            raise ValueError(f"QA gate rejected {entry['synthetic_id']}: {errs}")
        rows_by_id[wrapped["synthetic_id"]] = wrapped
        ingested += 1
        print(
            f"Ingested {wrapped['synthetic_id']} ({entry['modality']}) -> "
            f"images/{out_name} [{meta['width']}x{meta['height']}, q={meta['jpeg_quality']}]"
        )

    _write_rows(jsonl_path, rows_by_id)
    print(f"Updated {jsonl_path} ({len(rows_by_id)} total rows, {ingested} newly ingested).")
    return ingested


def generate_seed_pack(*, batch_dir: Path = BATCH_DIR) -> int:
    """Generate the realistic degraded-capture seed pack and write media_examples.jsonl."""
    images_dir = batch_dir / "images"
    jsonl_path = batch_dir / "media_examples.jsonl"
    rows_by_id = _load_existing_rows(jsonl_path)

    specs = _build_seed_specs()
    for spec in specs:
        out_name = spec["image_filename"]
        dst_path = images_dir / out_name
        render_degraded_capture(spec, dst_path)
        wrapped = build_v4_1_vlm_record(spec, rel_image_path=f"images/{out_name}")
        errs = check_v4_1_record(wrapped, is_export=False, media_root=batch_dir)
        if errs:
            raise ValueError(f"QA gate rejected seed {spec['synthetic_id']}: {errs}")
        rows_by_id[wrapped["synthetic_id"]] = wrapped

    _write_rows(jsonl_path, rows_by_id)
    splits = {}
    for r in rows_by_id.values():
        sp = r["target_split"]
        splits[sp] = splits.get(sp, 0) + 1
    print(f"Generated {len(specs)} seed rows in {jsonl_path} | split counts: {splits}")
    return len(specs)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest real iPhone photos or generate seed pack for b30_real_iphone_vlm.")
    parser.add_argument("--generate-seed", action="store_true", help="Generate realistic degraded seed pack (56 rows, 44 test_ood).")
    parser.add_argument("--manifest", type=Path, default=None, help="Path to real_photos_manifest.json to ingest real iPhone photos.")
    parser.add_argument("--reexport", action="store_true", help="Re-run sanitize_and_export_v4_1.py and qa_gate_v4.py after updating.")
    args = parser.parse_args()

    if not args.generate_seed and args.manifest is None:
        parser.error("Specify --generate-seed and/or --manifest <path>.")

    if args.generate_seed:
        generate_seed_pack()
    if args.manifest is not None:
        ingest_manifest(args.manifest)

    if args.reexport:
        subprocess.run([sys.executable, str(SCRIPTS_DIR / "sanitize_and_export_v4_1.py")], cwd=str(REPO_ROOT), check=True)
        subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "qa_gate_v4.py"),
                str(REPO_ROOT / "generated/v4_1/staged"),
                "--media-root",
                str(REPO_ROOT / "generated/v4_1"),
                "--check-leakage",
            ],
            cwd=str(REPO_ROOT),
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "qa_gate_v4.py"),
                str(REPO_ROOT / "generated/v4_1/exports"),
                "--exports",
                "--media-root",
                str(REPO_ROOT / "generated/v4_1"),
                "--check-leakage",
            ],
            cwd=str(REPO_ROOT),
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
