#!/usr/bin/env python3
"""Generate targeted, zero-leakage v4.2 Stage-1 expansion batches under generated/v4_2/sources/.

Addresses all empirical failure modes measured on v4.1 (2B & 4B BF16 + MLX 4-bit):
  1. Minimal contrastive pairs separating list_today_tasks, list_calendar_events,
     get_weather, and canonical multi-read outdoor scheduling.
  2. Strict propose_calendar_changes nested JSON mastery (create/update/delete/link_task/multi-op).
  3. Direct create_task, add_subtasks_to_task, and rare_ws_ops (delete_list, merge_tasks,
     delete_task, convert_to_routine, reorder_tasks, update_list).
  4. Cross-language (ES user on EN device & EN user on ES device), hard NO_TOOL trigger-word
     abstention, create_action_plan with priority='low' & 2-6 tasks, and tool_error_recovery.
  5. Disjoint valid (+40) and test_ood (+50) expansion with rich nested JSON coverage.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from contracts_v4_2 import TOOL_SPECS_V4_2, build_v4_2_system_prompt  # noqa: E402

WEEKDAYS_EN = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS_EN = (
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
ALLOWED_HEXES = ("#C7E2F0", "#D7E7D0", "#FFF8E7", "#F4E9B8", "#F5D6C3", "#D6ECFF", "#FBF6E2")
TZ_MAP = {
    "-06:00": "America/Mexico_City",
    "-05:00": "America/New_York",
    "-08:00": "America/Los_Angeles",
    "+01:00": "Europe/Madrid",
    "-03:00": "America/Argentina/Buenos_Aires",
}


def _ct(y: int, m: int, d: int, hr: int, mn: int, tz: str) -> tuple[str, str, str]:
    dt = datetime(y, m, d, hr, mn)
    wd = WEEKDAYS_EN[dt.weekday()]
    mon = MONTHS_EN[m]
    h12 = hr % 12 or 12
    ampm = "AM" if hr < 12 else "PM"
    line = f"CURRENT TIME: {wd}, {mon} {d}, {y} at {h12}:{mn:02d} {ampm} ({TZ_MAP[tz]})"
    return line, f"{y:04d}-{m:02d}-{d:02d}", f"{y:04d}-{m:02d}-{d:02d}T{hr:02d}:{mn:02d}:00{tz}"


def _tc(cid: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}
        ],
    }


def _tr(cid: str, name: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": cid,
        "name": name,
        "content": json.dumps(payload, ensure_ascii=False),
    }


def _wrap(
    sid: str,
    split: str,
    tag: str,
    lang: str,
    dev_lang: str,
    persona: str,
    ct_line: str,
    turns: list[dict[str, Any]],
) -> dict[str, Any]:
    sys_msg = {"role": "system", "content": build_v4_2_system_prompt(persona, dev_lang, ct_line)}
    return {
        "synthetic_id": sid,
        "target_split": split,
        "behavior_tag": tag,
        "language": lang,
        "modality": "text",
        "provenance": "curated_v4_2_targeted",
        "record": {
            "modality": "text",
            "tools": TOOL_SPECS_V4_2,
            "messages": [sys_msg] + turns,
        },
    }


def _cal_meta(name: str, provider: str = "apple") -> list[dict[str, Any]]:
    return [
        {
            "ref": "CAL1",
            "name": name,
            "provider": provider,
            "syncStatus": "synced",
            "writable": True,
            "isPrimary": True,
        }
    ]


def build_contrastive_pairs() -> list[dict[str, Any]]:
    """144 train rows: 36 distinct scenes x 4 minimal contrastive intents."""
    scenes_es = [
        ("entrenamiento de natación en alberca abierta", "Monterrey", "17:00", "18:00", "Natación al aire libre", "Personal"),
        ("sesión de fotografía urbana en el centro", "Guadalajara", "16:30", "18:00", "Fotografía urbana", "Personal"),
        ("paseo largo con mi perro Bruno", "Querétaro", "18:00", "19:00", "Paseo con Bruno", "Personal"),
        ("práctica de tenis en la cancha municipal", "Puebla", "17:30", "19:00", "Práctica de tenis", "Personal"),
        ("recorrido en patines por el malecón", "Veracruz", "18:00", "19:15", "Patines en el malecón", "Personal"),
        ("caminata en el cerro de la Silla", "San Pedro Garza", "07:00", "09:00", "Caminata en el cerro", "Personal"),
        ("limpieza de terraza y poda de rosales", "Mérida", "17:00", "18:30", "Poda en terraza", "Casa"),
        ("lavado de camioneta en el patio", "León", "16:00", "17:00", "Lavar camioneta", "Casa"),
        ("vuelo de dron de prueba en el parque", "Toluca", "15:30", "16:30", "Prueba de dron", "Personal"),
        ("trote regenerativo de cinco kilómetros", "San Luis Potosí", "18:30", "19:15", "Trote de 5 km", "Personal"),
        ("pintura de reja exterior del jardín", "Aguascalientes", "16:00", "17:30", "Pintar reja exterior", "Casa"),
        ("clase de patinaje artístico al aire libre", "Chihuahua", "17:00", "18:00", "Clase de patinaje", "Personal"),
        ("revisión de paneles solares en la azotea", "Hermosillo", "08:30", "09:30", "Revisar paneles solares", "Casa"),
        ("sesión de estiramientos en el parque lineal", "Morelia", "18:00", "18:45", "Estiramientos en parque", "Personal"),
        ("compra en el tianguis orgánico del barrio", "Oaxaca", "10:00", "11:15", "Tianguis orgánico", "Personal"),
        ("calibración de frenos de bicicleta en el patio", "Saltillo", "17:30", "18:15", "Ajustar frenos de bici", "Casa"),
        ("lectura tranquila en la banca del vivero", "Cuernavaca", "16:30", "17:30", "Lectura en el vivero", "Personal"),
        ("entrenamiento de tiros libres en la cancha", "Tampico", "18:00", "19:00", "Tiros libres en cancha", "Personal"),
    ]
    scenes_en = [
        ("outdoor lap swim at the community pool", "Austin", "17:00", "18:00", "Outdoor lap swim", "Personal"),
        ("street photography walk downtown", "Portland", "16:30", "18:00", "Street photo walk", "Personal"),
        ("long afternoon walk with my retriever Max", "Seattle", "17:30", "18:30", "Walk with Max", "Personal"),
        ("tennis serve practice at the park courts", "Denver", "18:00", "19:00", "Tennis serve practice", "Personal"),
        ("inline skating loop along the river trail", "Minneapolis", "17:00", "18:15", "River trail skating", "Personal"),
        ("sunrise hill hike at the state reserve", "Phoenix", "07:00", "08:45", "Sunrise hill hike", "Personal"),
        ("backyard deck sweeping and rose pruning", "Raleigh", "16:30", "17:45", "Prune backyard roses", "Home"),
        ("hand-washing the hatchback in the driveway", "Columbus", "15:30", "16:30", "Wash hatchback", "Home"),
        ("quadcopter range check at the open field", "Boise", "16:00", "17:00", "Quadcopter range test", "Personal"),
        ("easy five-mile recovery jog by the lake", "Madison", "18:00", "19:00", "Lake recovery jog", "Personal"),
        ("priming the wooden garden fence outside", "Nashville", "15:00", "16:30", "Prime garden fence", "Home"),
        ("outdoor rollerblade balance drills", "San Diego", "17:30", "18:30", "Rollerblade drills", "Personal"),
        ("roof gutter inspection before the weekend", "Pittsburgh", "10:00", "11:00", "Roof gutter check", "Home"),
        ("mobility stretching on the park lawn", "Tampa", "18:00", "18:45", "Park lawn mobility", "Personal"),
        ("farmers market produce run on Main Street", "Burlington", "09:30", "10:45", "Farmers market run", "Personal"),
        ("tuning road bike derailleurs on the patio", "Boulder", "16:30", "17:30", "Tune bike derailleurs", "Home"),
        ("sketchbook session by the botanical pond", "Savannah", "15:30", "16:45", "Botanical pond sketch", "Personal"),
        ("free-throw shooting drill at the court", "Charlotte", "17:30", "18:30", "Court shooting drill", "Personal"),
    ]

    rows: list[dict[str, Any]] = []
    idx = 0
    for is_es, scenes in ((True, scenes_es), (False, scenes_en)):
        lang = "es-MX" if is_es else "en-US"
        dev = "Spanish" if is_es else "English"
        tz = "-06:00" if is_es else "-05:00"
        for i, (activity, city, st, en, title, cal_name) in enumerate(scenes):
            base_dt = datetime(2026, 4, 1) + timedelta(days=idx * 2)
            ct_line, d_s, ct_iso = _ct(base_dt.year, base_dt.month, base_dt.day, 9, 10, tz)
            idx += 1
            busy_t = [
                {
                    "ref": "T1",
                    "title": "Enviar reporte de gastos" if is_es else "Submit expense log",
                    "scheduledStartISO": f"{d_s}T11:00:00{tz}",
                    "durationMinutes": 30,
                    "sectionRaw": "morning",
                    "isCompleted": False,
                }
            ]
            busy_ev = [
                {
                    "ref": "EV1",
                    "calendarRef": "CAL1",
                    "title": "Revisión con finanzas" if is_es else "Finance sync",
                    "startISO": f"{d_s}T13:00:00{tz}",
                    "endISO": f"{d_s}T13:45:00{tz}",
                }
            ]
            weather_ok = {
                "location": city,
                "alerts": [],
                "hourly": [
                    {"timeISO": f"{d_s}T{st}:00{tz}", "tempC": 23, "precipChance": 10, "condition": "Partly Cloudy"}
                ],
            }

            # A: list_today_tasks ONLY
            u_a = (
                f"Antes de pensar en mi {activity}, ¿qué tareas locales tengo apuntadas hoy en Livii?"
                if is_es
                else f"Before thinking about my {activity}, what local Livii tasks do I have listed for today?"
            )
            es_ra = [
                "En tu lista local aparece Enviar reporte de gastos a las 11:00 AM.",
                "Tienes un pendiente local hoy: Enviar reporte de gastos a las 11:00 AM.",
                "Solo figura Enviar reporte de gastos (11:00 AM) en tus tareas de hoy.",
                "Hoy en Livii únicamente tienes Enviar reporte de gastos a las 11:00 AM.",
            ]
            en_ra = [
                "Your local list shows Submit expense log at 11:00 AM.",
                "There is one local item today: Submit expense log at 11:00 AM.",
                "Only Submit expense log (11:00 AM) is on your Livii tasks today.",
                "You currently have just Submit expense log at 11:00 AM in Livii.",
            ]
            r_a = (es_ra if is_es else en_ra)[i % 4]
            rows.append(_wrap(
                f"V42-CONT-T-{idx:03d}", "train", "contrastive_tasks_only", lang, dev, "companion", ct_line,
                [
                    {"role": "user", "content": u_a},
                    _tc(f"c_ct_t_{idx}", "list_today_tasks", {"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}"}),
                    _tr(f"c_ct_t_{idx}", "list_today_tasks", {"date": d_s, "currentTimeISO": ct_iso, "taskCount": 1, "tasks": busy_t}),
                    {"role": "assistant", "content": r_a},
                ],
            ))

            # B: list_calendar_events ONLY
            u_b = (
                f"Solo revisa mi calendario para ver qué eventos tengo hoy antes de mi {activity}."
                if is_es
                else f"Check my calendar only to see what meetings are on today ahead of my {activity}."
            )
            r_b = (
                f"En tu calendario {cal_name} solo aparece Revisión con finanzas de 1:00 PM a 1:45 PM."
                if is_es
                else f"On your {cal_name} calendar you only have Finance sync from 1:00 PM to 1:45 PM."
            )
            rows.append(_wrap(
                f"V42-CONT-C-{idx:03d}", "train", "contrastive_calendar_only", lang, dev, "companion", ct_line,
                [
                    {"role": "user", "content": u_b},
                    _tc(f"c_ct_c_{idx}", "list_calendar_events", {"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}", "provider": "all"}),
                    _tr(f"c_ct_c_{idx}", "list_calendar_events", {"calendars": _cal_meta(cal_name), "eventCount": 1, "events": busy_ev}),
                    {"role": "assistant", "content": r_b},
                ],
            ))

            # C: get_weather ONLY
            u_c = (
                f"¿Cómo pinta el clima en {city} alrededor de las {st} para mi {activity}? No agendes nada aún."
                if is_es
                else f"How does the weather look in {city} around {st} for my {activity}? Do not schedule anything yet."
            )
            r_c = (
                f"En {city} se espera cielo parcialmente nublado con 23 °C y solo 10% de lluvia a las {st}, sin alertas."
                if is_es
                else f"In {city} around {st}, expect partly cloudy skies at 23 C with a 10% rain chance and no alerts."
            )
            rows.append(_wrap(
                f"V42-CONT-W-{idx:03d}", "train", "contrastive_weather_only", lang, dev, "companion", ct_line,
                [
                    {"role": "user", "content": u_c},
                    _tc(f"c_ct_w_{idx}", "get_weather", {"location": city, "startISO": f"{d_s}T{st}:00{tz}", "endISO": f"{d_s}T{en}:00{tz}"}),
                    _tr(f"c_ct_w_{idx}", "get_weather", weather_ok),
                    {"role": "assistant", "content": r_c},
                ],
            ))

            # D: Canonical multi-read (list_today_tasks -> list_calendar_events -> get_weather) + propose_calendar_changes
            u_d = (
                f"Si el clima en {city} ayuda y no choca con nada, agenda mi {activity} hoy de {st} a {en}."
                if is_es
                else f"If the weather in {city} cooperates and I am free, schedule my {activity} today from {st} to {en}."
            )
            ops = [{"op": "create_event", "title": title, "startISO": f"{d_s}T{st}:00{tz}", "endISO": f"{d_s}T{en}:00{tz}", "location": city}]
            r_d = (
                f"El clima en {city} está despejado (23 °C) y tienes libre de {st} a {en}. Preparé {title} en tu calendario {cal_name} para que confirmes con un toque."
                if is_es
                else f"Weather in {city} looks clear at 23 C and {st} to {en} is open. I queued {title} on your {cal_name} calendar for 1-tap confirmation."
            )
            rows.append(_wrap(
                f"V42-CONT-M-{idx:03d}", "train", "contrastive_canonical_multi_read", lang, dev, "companion", ct_line,
                [
                    {"role": "user", "content": u_d},
                    _tc(f"c_ct_m1_{idx}", "list_today_tasks", {"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}"}),
                    _tr(f"c_ct_m1_{idx}", "list_today_tasks", {"date": d_s, "currentTimeISO": ct_iso, "taskCount": 1, "tasks": busy_t}),
                    _tc(f"c_ct_m2_{idx}", "list_calendar_events", {"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}", "provider": "all"}),
                    _tr(f"c_ct_m2_{idx}", "list_calendar_events", {"calendars": _cal_meta(cal_name), "eventCount": 1, "events": busy_ev}),
                    _tc(f"c_ct_m3_{idx}", "get_weather", {"location": city, "startISO": f"{d_s}T{st}:00{tz}", "endISO": f"{d_s}T{en}:00{tz}"}),
                    _tr(f"c_ct_m3_{idx}", "get_weather", weather_ok),
                    _tc(f"c_ct_m4_{idx}", "propose_calendar_changes", {"planTitle": title, "operations_json": json.dumps(ops, ensure_ascii=False)}),
                    _tr(f"c_ct_m4_{idx}", "propose_calendar_changes", {"status": "changes_preview_ready", "planTitle": title, "operationCount": 1, "summary": f"Create {title}"}),
                    {"role": "assistant", "content": r_d},
                ],
            ))
    return rows


def build_calendar_nested_mastery() -> list[dict[str, Any]]:
    """96 train rows: strict propose_calendar_changes nested JSON (create/update/delete/link_task/multi-op)."""
    rows: list[dict[str, Any]] = []
    tzs = ("-06:00", "-05:00", "-08:00", "+01:00", "-03:00")

    # 32 create_event (18 ES, 14 EN) with diverse fields (location, notes, recurrence, isAllDay, calendarRef)
    create_cases = [
        (True, "Bloquea el viernes de 10:00 a 11:30 para auditoría de nómina en Sala Norte.", "Auditoría de nómina", "10:00", "11:30", "Sala Norte", None, False, "Trabajo"),
        (True, "Agenda un recordatorio de día completo el lunes por renovación de seguro vehicular.", "Renovación seguro vehicular", "00:00", "23:59", None, "Revisar póliza PDF", True, "Personal"),
        (True, "Ponme revisión semanal de métricas todos los martes a las 9:00 por 45 minutos.", "Revisión de métricas", "09:00", "09:45", None, None, False, "Trabajo"),
        (True, "Reserva de 14:00 a 15:00 para entrevista con candidata de diseño UX en Zoom.", "Entrevista diseño UX", "14:00", "15:00", "Zoom", "Portafolio en carpeta compartida", False, "Trabajo"),
        (True, "Crea cita con oftalmólogo mañana de 16:00 a 16:45 en Clínica Visual.", "Cita oftalmólogo", "16:00", "16:45", "Clínica Visual", "Llevar lentes actuales", False, "Personal"),
        (True, "Programa clase de guitarra acústica de 19:00 a 20:00 en estudio del centro.", "Clase de guitarra acústica", "19:00", "20:00", "Estudio Centro", None, False, "Personal"),
        (True, "Agrega sesión de fisioterapia lumbar de 08:00 a 08:50 en Centro Kine.", "Fisioterapia lumbar", "08:00", "08:50", "Centro Kine", None, False, "Salud"),
        (True, "Reserva almuerzo con proveedores de empaque de 13:30 a 15:00 en Café Central.", "Almuerzo proveedores empaque", "13:30", "15:00", "Café Central", None, False, "Trabajo"),
        (True, "Agenda entrega de llaves del departamento de 11:00 a 11:30 en Torre Sur.", "Entrega de llaves", "11:00", "11:30", "Torre Sur", "Confirmar inventario", False, "Personal"),
        (True, "Pon revisión de presupuesto trimestral de 15:00 a 16:15 en Google Meet.", "Presupuesto trimestral", "15:00", "16:15", "Google Meet", None, False, "Trabajo"),
        (True, "Bloquea de 18:00 a 19:00 para junta vecinal de mantenimiento en planta baja.", "Junta vecinal mantenimiento", "18:00", "19:00", "Planta baja", None, False, "Casa"),
        (True, "Crea evento de día completo el jueves por vencimiento de licencia de software.", "Vencimiento licencia software", "00:00", "23:59", None, "Renovar factura anual", True, "Trabajo"),
        (True, "Agenda prueba de sonido de podcast de 17:00 a 17:45 en cabina B.", "Prueba de sonido podcast", "17:00", "17:45", "Cabina B", None, False, "Personal"),
        (True, "Programa llamada con contador para declaración mensual de 12:00 a 12:30.", "Llamada con contador", "12:00", "12:30", "Teléfono", "Tener facturas listas", False, "Trabajo"),
        (True, "Reserva cita de verificación vehicular de 09:30 a 10:30 en verificentro poniente.", "Verificación vehicular", "09:30", "10:30", "Verificentro Poniente", None, False, "Personal"),
        (True, "Agrega sesión de tutoría de estadística de 16:30 a 17:30 en biblioteca.", "Tutoría de estadística", "16:30", "17:30", "Biblioteca", None, False, "Personal"),
        (True, "Ponme revisión de arquitectura backend de 10:30 a 11:30 con el equipo.", "Revisión arquitectura backend", "10:30", "11:30", "Sala 3", None, False, "Trabajo"),
        (True, "Agenda inspección de plomería en cocina de 14:30 a 15:30.", "Inspección de plomería", "14:30", "15:30", "Casa", "Revisar llave mezcladora", False, "Casa"),
        (False, "Block Friday 10:00 to 11:15 for quarterly payroll audit in North Room.", "Quarterly payroll audit", "10:00", "11:15", "North Room", None, False, "Work"),
        (False, "Add an all-day reminder on Monday for car insurance renewal.", "Car insurance renewal", "00:00", "23:59", None, "Review policy PDF", True, "Personal"),
        (False, "Schedule UX portfolio interview from 14:00 to 15:00 on Zoom.", "UX portfolio interview", "14:00", "15:00", "Zoom", "Links in shared folder", False, "Work"),
        (False, "Book optometrist checkup from 16:00 to 16:45 at ClearView Clinic.", "Optometrist checkup", "16:00", "16:45", "ClearView Clinic", "Bring current glasses", False, "Personal"),
        (False, "Put acoustic guitar lesson on my calendar from 19:00 to 20:00 downtown.", "Acoustic guitar lesson", "19:00", "20:00", "Downtown Studio", None, False, "Personal"),
        (False, "Reserve lunch with packaging vendors from 13:30 to 14:45 at Bistro Oak.", "Packaging vendor lunch", "13:30", "14:45", "Bistro Oak", None, False, "Work"),
        (False, "Schedule apartment key handover from 11:00 to 11:30 at South Tower.", "Apartment key handover", "11:00", "11:30", "South Tower", "Sign checklist", False, "Personal"),
        (False, "Block 15:00 to 16:00 for quarterly budget sync on Google Meet.", "Quarterly budget sync", "15:00", "16:00", "Google Meet", None, False, "Work"),
        (False, "Create an all-day calendar hold for annual domain renewal.", "Annual domain renewal", "00:00", "23:59", None, "Check autopay card", True, "Work"),
        (False, "Book podcast mic test from 17:00 to 17:40 in Studio B.", "Podcast mic test", "17:00", "17:40", "Studio B", None, False, "Personal"),
        (False, "Set up tax advisor call from 12:00 to 12:30 to review receipts.", "Tax advisor call", "12:00", "12:30", "Phone", "Have Q2 receipts ready", False, "Work"),
        (False, "Schedule emissions inspection from 09:30 to 10:15 at Westside Station.", "Emissions inspection", "09:30", "10:15", "Westside Station", None, False, "Personal"),
        (False, "Add backend architecture review from 10:30 to 11:30 in Room 3.", "Backend architecture review", "10:30", "11:30", "Room 3", None, False, "Work"),
        (False, "Book kitchen plumbing visit from 14:30 to 15:30 at home.", "Kitchen plumbing visit", "14:30", "15:30", "Home", "Check sink valve", False, "Home"),
    ]

    for i, (is_es, prompt, title, st, en, loc, notes, allday, cal_name) in enumerate(create_cases, 1):
        dt = datetime(2026, 6, 1) + timedelta(days=i * 2)
        tz = tzs[i % len(tzs)]
        ct_line, d_s, ct_iso = _ct(dt.year, dt.month, dt.day, 8, 20, tz)
        lang = "es-MX" if is_es else "en-US"
        dev = "Spanish" if is_es else "English"
        op: dict[str, Any] = {
            "op": "create_event",
            "title": title,
            "startISO": f"{d_s}T{st}:00{tz}",
            "endISO": f"{d_s}T{en}:00{tz}",
        }
        if loc:
            op["location"] = loc
        if notes:
            op["notes"] = notes
        if allday:
            op["isAllDay"] = True
        if i % 3 == 0:
            op["calendarRef"] = "CAL1"
        if i % 4 == 0 and not allday:
            op["recurrence"] = "weekly"

        es_cal_openers = [
            f"Ese bloque está libre; dejé listo {title} en tu calendario {cal_name} para confirmar con un toque.",
            f"No hay choques en tu agenda. Preparé {title} en tu calendario {cal_name} para aprobarlo.",
            f"Tienes el espacio abierto, así que armé {title} en tu calendario {cal_name}.",
            f"Tu horario coincide bien; dejé en vista previa {title} dentro de tu calendario {cal_name}.",
        ]
        en_cal_openers = [
            f"That window is free, so I queued {title} on your {cal_name} calendar for 1-tap confirmation.",
            f"No conflicts found; {title} is staged on your {cal_name} calendar ready to approve.",
            f"Your schedule is open there—I prepared {title} on your {cal_name} calendar.",
            f"Slot confirmed open. Tap once to save {title} to your {cal_name} calendar.",
        ]
        reply = (es_cal_openers if is_es else en_cal_openers)[i % 4]
        rows.append(_wrap(
            f"V42-CAL-CR-{i:03d}", "train", "cal_nested_create", lang, dev, "companion", ct_line,
            [
                {"role": "user", "content": prompt},
                _tc(f"c_cc1_{i}", "list_today_tasks", {"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}"}),
                _tr(f"c_cc1_{i}", "list_today_tasks", {"date": d_s, "currentTimeISO": ct_iso, "taskCount": 1, "tasks": [{"ref": "T1", "title": "Revisar correo" if is_es else "Inbox triage", "scheduledStartISO": f"{d_s}T08:30:00{tz}", "durationMinutes": 20, "sectionRaw": "morning", "isCompleted": False}]}),
                _tc(f"c_cc2_{i}", "list_calendar_events", {"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}", "provider": "all"}),
                _tr(f"c_cc2_{i}", "list_calendar_events", {"calendars": _cal_meta(cal_name, "google" if i % 2 == 0 else "apple"), "eventCount": 0, "events": []}),
                _tc(f"c_cc3_{i}", "propose_calendar_changes", {"planTitle": title, "operations_json": json.dumps([op], ensure_ascii=False)}),
                _tr(f"c_cc3_{i}", "propose_calendar_changes", {"status": "changes_preview_ready", "planTitle": title, "operationCount": 1, "summary": f"Create {title}"}),
                {"role": "assistant", "content": reply},
            ],
        ))

    # 24 update_event (14 ES, 10 EN)
    update_cases = [
        (True, "Mueve mi junta de producto de hoy a las 16:00 y cámbiala a Zoom.", "Junta de producto", "10:00", "11:00", "16:00", "17:00", "Zoom"),
        (True, "Recorre el café con Sofía media hora más tarde, de 11:30 a 12:15.", "Café con Sofía", "11:00", "11:45", "11:30", "12:15", None),
        (True, "Cambia la ubicación de la clase de pilates a Estudio Roma.", "Clase de pilates", "18:00", "19:00", "18:00", "19:00", "Estudio Roma"),
        (True, "Reprograma la llamada de soporte técnico para las 15:30.", "Llamada soporte técnico", "13:00", "13:30", "15:30", "16:00", None),
        (True, "Extiende el taller de prototipado hasta las 17:30.", "Taller de prototipado", "15:00", "16:30", "15:00", "17:30", None),
        (True, "Mueve la entrega de paquetería a las 14:00 en recepción.", "Entrega de paquetería", "12:00", "12:30", "14:00", "14:30", "Recepción"),
        (True, "Pasa mi cita de peluquería de la mañana a las 17:00.", "Cita peluquería", "10:30", "11:15", "17:00", "17:45", None),
        (True, "Cambia el título de Sincronización diaria a Revisión de sprint.", "Sincronización diaria", "09:30", "10:00", "09:30", "10:00", None),
        (True, "Recorre la sesión de mentoría a las 18:30 por Google Meet.", "Sesión de mentoría", "16:00", "16:45", "18:30", "19:15", "Google Meet"),
        (True, "Mueve la revisión de contrato legal a las 11:00.", "Revisión contrato legal", "14:00", "15:00", "11:00", "12:00", None),
        (True, "Adelanta el almuerzo con equipo comercial a las 12:30.", "Almuerzo equipo comercial", "13:30", "14:30", "12:30", "13:30", None),
        (True, "Actualiza la cita de veterinario a las 16:30 en Clínica Norte.", "Cita veterinario", "15:00", "15:45", "16:30", "17:15", "Clínica Norte"),
        (True, "Mueve la práctica de coro de 19:00 a 19:30.", "Práctica de coro", "19:00", "20:00", "19:30", "20:30", None),
        (True, "Cambia la demostración de cliente a las 14:15 en Sala Verde.", "Demostración cliente", "11:30", "12:15", "14:15", "15:00", "Sala Verde"),
        (False, "Move my product sync today to 16:00 and switch the venue to Zoom.", "Product sync", "10:00", "11:00", "16:00", "17:00", "Zoom"),
        (False, "Push coffee with Hannah back thirty minutes to 11:30.", "Coffee with Hannah", "11:00", "11:45", "11:30", "12:15", None),
        (False, "Update the location of my pilates class to West Studio.", "Pilates class", "18:00", "19:00", "18:00", "19:00", "West Studio"),
        (False, "Reschedule the support triage call to 15:30.", "Support triage call", "13:00", "13:30", "15:30", "16:00", None),
        (False, "Extend the prototyping workshop until 17:30.", "Prototyping workshop", "15:00", "16:30", "15:00", "17:30", None),
        (False, "Shift my barber appointment from morning to 17:00.", "Barber appointment", "10:30", "11:15", "17:00", "17:45", None),
        (False, "Move the mentoring call to 18:30 on Google Meet.", "Mentoring call", "16:00", "16:45", "18:30", "19:15", "Google Meet"),
        (False, "Reschedule the legal contract review to 11:00.", "Legal contract review", "14:00", "15:00", "11:00", "12:00", None),
        (False, "Pull the sales team lunch earlier to 12:30.", "Sales team lunch", "13:30", "14:30", "12:30", "13:30", None),
        (False, "Move the client demo to 14:15 in Green Room.", "Client demo", "11:30", "12:15", "14:15", "15:00", "Green Room"),
    ]

    for i, (is_es, prompt, title, old_st, old_en, new_st, new_en, loc) in enumerate(update_cases, 1):
        dt = datetime(2026, 7, 1) + timedelta(days=i * 2)
        tz = tzs[i % len(tzs)]
        ct_line, d_s, _ = _ct(dt.year, dt.month, dt.day, 8, 15, tz)
        lang = "es-MX" if is_es else "en-US"
        dev = "Spanish" if is_es else "English"
        op: dict[str, Any] = {
            "op": "update_event",
            "ref": "EV1",
            "startISO": f"{d_s}T{new_st}:00{tz}",
            "endISO": f"{d_s}T{new_en}:00{tz}",
        }
        if loc:
            op["location"] = loc
        if "Revisión de sprint" in prompt:
            op["title"] = "Revisión de sprint"
        plan_t = f"Actualizar {title}" if is_es else f"Update {title}"
        reply = (
            f"Listo, preparé el cambio para {title} ({new_st}–{new_en}). Confírmalo con un toque."
            if is_es
            else f"Ready to update {title} to {new_st}–{new_en}. Tap to confirm."
        )
        rows.append(_wrap(
            f"V42-CAL-UP-{i:03d}", "train", "cal_nested_update", lang, dev, "companion", ct_line,
            [
                {"role": "user", "content": prompt},
                _tc(f"c_cu1_{i}", "list_calendar_events", {"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}", "provider": "all"}),
                _tr(f"c_cu1_{i}", "list_calendar_events", {"calendars": _cal_meta("Work" if not is_es else "Trabajo", "google"), "eventCount": 1, "events": [{"ref": "EV1", "calendarRef": "CAL1", "title": title, "startISO": f"{d_s}T{old_st}:00{tz}", "endISO": f"{d_s}T{old_en}:00{tz}"}]}),
                _tc(f"c_cu2_{i}", "propose_calendar_changes", {"planTitle": plan_t, "operations_json": json.dumps([op], ensure_ascii=False)}),
                _tr(f"c_cu2_{i}", "propose_calendar_changes", {"status": "changes_preview_ready", "planTitle": plan_t, "operationCount": 1, "summary": plan_t}),
                {"role": "assistant", "content": reply},
            ],
        ))

    # 20 delete_event (12 ES, 8 EN)
    del_cases = [
        (True, "Cancela el desayuno de networking de hoy porque se pospuso.", "Desayuno de networking"),
        (True, "Borra la llamada de prueba de audio de esta tarde.", "Llamada de prueba de audio"),
        (True, "Elimina mi reserva de squash de hoy a las 18:00.", "Reserva de squash"),
        (True, "Quita del calendario la revisión de facturas duplicada.", "Revisión de facturas"),
        (True, "Cancela la junta de inducción de hoy.", "Junta de inducción"),
        (True, "Elimina el bloque de grabación de voz de las 15:00.", "Grabación de voz"),
        (True, "Borra la visita al taller mecánico de hoy.", "Visita taller mecánico"),
        (True, "Quita el café con proveedores de esta mañana.", "Café con proveedores"),
        (True, "Cancela la sesión de fotos de credenciales de hoy.", "Sesión de fotos credenciales"),
        (True, "Elimina el ensayo de presentación de hoy a las 17:00.", "Ensayo de presentación"),
        (True, "Borra la clase de yoga restaurativo de esta noche.", "Clase de yoga restaurativo"),
        (True, "Quita del calendario la entrevista cancelada de las 11:00.", "Entrevista operativa"),
        (False, "Cancel today's networking breakfast since it was postponed.", "Networking breakfast"),
        (False, "Remove the afternoon audio check call from my calendar.", "Audio check call"),
        (False, "Delete my 18:00 squash court booking today.", "Squash court booking"),
        (False, "Drop the duplicate invoice review block from today.", "Invoice review"),
        (False, "Cancel today's onboarding orientation meeting.", "Onboarding orientation"),
        (False, "Remove the 15:00 voiceover session off my calendar.", "Voiceover session"),
        (False, "Delete today's mechanic shop drop-off event.", "Mechanic shop drop-off"),
        (False, "Cancel tonight's restorative yoga class on my calendar.", "Restorative yoga class"),
    ]
    for i, (is_es, prompt, title) in enumerate(del_cases, 1):
        dt = datetime(2026, 8, 1) + timedelta(days=i * 2)
        tz = tzs[i % len(tzs)]
        ct_line, d_s, _ = _ct(dt.year, dt.month, dt.day, 8, 0, tz)
        lang = "es-MX" if is_es else "en-US"
        dev = "Spanish" if is_es else "English"
        ops = [{"op": "delete_event", "ref": "EV1"}]
        plan_t = f"Eliminar {title}" if is_es else f"Delete {title}"
        reply = (
            f"Encontré {title} en tu calendario y preparé su eliminación para que confirmes con un toque."
            if is_es
            else f"I found {title} on your calendar and queued its removal for 1-tap confirmation."
        )
        rows.append(_wrap(
            f"V42-CAL-DL-{i:03d}", "train", "cal_nested_delete", lang, dev, "companion", ct_line,
            [
                {"role": "user", "content": prompt},
                _tc(f"c_cd1_{i}", "list_calendar_events", {"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}", "provider": "all"}),
                _tr(f"c_cd1_{i}", "list_calendar_events", {"calendars": _cal_meta("Personal", "apple"), "eventCount": 1, "events": [{"ref": "EV1", "calendarRef": "CAL1", "title": title, "startISO": f"{d_s}T15:00:00{tz}", "endISO": f"{d_s}T15:45:00{tz}"}]}),
                _tc(f"c_cd2_{i}", "propose_calendar_changes", {"planTitle": plan_t, "operations_json": json.dumps(ops, ensure_ascii=False)}),
                _tr(f"c_cd2_{i}", "propose_calendar_changes", {"status": "changes_preview_ready", "planTitle": plan_t, "operationCount": 1, "summary": plan_t}),
                {"role": "assistant", "content": reply},
            ],
        ))

    # 20 link_task + multi-op (12 ES, 8 EN) — canonical order: get_workspace_snapshot -> list_calendar_events
    link_cases = [
        (True, "Vincula mi tarea de preparar diapositivas con el evento Comité de diseño de hoy.", "Preparar diapositivas", "Comité de diseño"),
        (True, "Enlaza la tarea Revisar cotización al evento Llamada con proveedor.", "Revisar cotización", "Llamada con proveedor"),
        (True, "Conecta mi tarea Enviar contrato con la reunión Cierre comercial.", "Enviar contrato", "Cierre comercial"),
        (True, "Liga la tarea Actualizar KPIs al bloque Revisión mensual.", "Actualizar KPIs", "Revisión mensual"),
        (True, "Vincula Empacar muestras con la junta Demostración en tienda.", "Empacar muestras", "Demostración en tienda"),
        (True, "Asocia mi tarea Confirmar menú con el evento Reunión de catering.", "Confirmar menú", "Reunión de catering"),
        (True, "Enlaza Revisar planos eléctricos con Visita de obra hoy.", "Revisar planos eléctricos", "Visita de obra"),
        (True, "Conecta la tarea Validar nómina con el evento Junta de RH.", "Validar nómina", "Junta de RH"),
        (True, "Liga Preparar preguntas con la entrevista de ingeniería de hoy.", "Preparar preguntas", "Entrevista de ingeniería"),
        (True, "Vincula Llevar radiografías con mi cita de ortopedia.", "Llevar radiografías", "Cita de ortopedia"),
        (True, "Asocia Revisar borrador legal con la llamada de cumplimiento.", "Revisar borrador legal", "Llamada de cumplimiento"),
        (True, "Enlaza Comprar partituras con mi ensayo de cuarteto hoy.", "Comprar partituras", "Ensayo de cuarteto"),
        (False, "Link my prepare slide deck task to today's Design Committee event.", "Prepare slide deck", "Design Committee"),
        (False, "Attach the review quote task to the Vendor Call on my calendar.", "Review quote", "Vendor Call"),
        (False, "Connect my send contract task with today's Sales Closing meeting.", "Send contract", "Sales Closing"),
        (False, "Link Update KPIs to the Monthly Review block.", "Update KPIs", "Monthly Review"),
        (False, "Pair Pack samples with today's Store Demo event.", "Pack samples", "Store Demo"),
        (False, "Link Confirm menu to the Catering Sync meeting.", "Confirm menu", "Catering Sync"),
        (False, "Connect Review electrical blueprints to today's Site Walk.", "Review electrical blueprints", "Site Walk"),
        (False, "Link Bring X-rays to my Orthopedics Visit today.", "Bring X-rays", "Orthopedics Visit"),
    ]
    for i, (is_es, prompt, task_t, ev_t) in enumerate(link_cases, 1):
        dt = datetime(2026, 9, 1) + timedelta(days=i * 2)
        tz = tzs[i % len(tzs)]
        ct_line, d_s, _ = _ct(dt.year, dt.month, dt.day, 8, 30, tz)
        lang = "es-MX" if is_es else "en-US"
        dev = "Spanish" if is_es else "English"
        ops: list[dict[str, Any]] = [{"op": "link_task", "taskRef": "T1", "eventRef": "EV1", "calendarRef": "CAL1"}]
        if i % 4 == 0:
            ops.append({"op": "update_event", "ref": "EV1", "notes": f"Linked task: {task_t}"})
        plan_t = f"Vincular {task_t}" if is_es else f"Link {task_t}"
        reply = (
            f"Encontré {task_t} y el evento {ev_t}. Dejé listo el vínculo en tu calendario para confirmar con un toque."
            if is_es
            else f"I matched {task_t} with {ev_t} and queued the calendar link for 1-tap confirmation."
        )
        rows.append(_wrap(
            f"V42-CAL-LK-{i:03d}", "train", "cal_nested_link_task", lang, dev, "companion", ct_line,
            [
                {"role": "user", "content": prompt},
                _tc(f"c_cl1_{i}", "get_workspace_snapshot", {"scope": "active"}),
                _tr(f"c_cl1_{i}", "get_workspace_snapshot", {"listCount": 1, "lists": [{"ref": "L1", "name": "Trabajo" if is_es else "Work"}], "taskCount": 1, "tasks": [{"ref": "T1", "title": task_t, "listRef": "L1", "durationMinutes": 30, "sectionRaw": "day", "isCompleted": False}]}),
                _tc(f"c_cl2_{i}", "list_calendar_events", {"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}", "provider": "all"}),
                _tr(f"c_cl2_{i}", "list_calendar_events", {"calendars": _cal_meta("Work" if not is_es else "Trabajo", "google"), "eventCount": 1, "events": [{"ref": "EV1", "calendarRef": "CAL1", "title": ev_t, "startISO": f"{d_s}T14:00:00{tz}", "endISO": f"{d_s}T14:45:00{tz}"}]}),
                _tc(f"c_cl3_{i}", "propose_calendar_changes", {"planTitle": plan_t, "operations_json": json.dumps(ops, ensure_ascii=False)}),
                _tr(f"c_cl3_{i}", "propose_calendar_changes", {"status": "changes_preview_ready", "planTitle": plan_t, "operationCount": len(ops), "summary": plan_t}),
                {"role": "assistant", "content": reply},
            ],
        ))

    return rows


def build_direct_tasks_and_rare_ws() -> list[dict[str, Any]]:
    """128 train rows: 48 direct create_task + 32 direct add_subtasks_to_task + 48 rare_ws_ops."""
    rows: list[dict[str, Any]] = []

    # 48 direct create_task (28 ES, 20 EN) — unscheduled single tasks (no scheduling check required!)
    ct_items = [
        (True, "Crea una tarea para cambiar el filtro del purificador de agua.", "Cambiar filtro purificador", "💧", 15, None),
        (True, "Apunta una tarea de 45 minutos para respaldar mis fotos en el disco externo.", "Respaldar fotos en disco externo", "💾", 45, ["Conectar disco", "Copiar carpeta anual", "Verificar checksum"]),
        (True, "Agrégate una tarea simple: comprar pilas recargables AA.", "Comprar pilas recargables AA", "🔋", 15, None),
        (True, "Crea tarea para renovar la credencial de la biblioteca municipal.", "Renovar credencial biblioteca", "📚", 25, None),
        (True, "Añade una tarea de 30 minutos para limpiar el teclado mecánico.", "Limpiar teclado mecánico", "⌨️", 30, ["Retirar keycaps", "Aspirar base", "Lavar y secar teclas"]),
        (True, "Crea la tarea cotizar seguro de gastos médicos mayores.", "Cotizar seguro médico", "🩺", 40, ["Comparar deducibles", "Revisar red hospitalaria", "Pedir tres cotizaciones"]),
        (True, "Apúntame mandar a enmarcar el póster del concierto.", "Enmarcar póster de concierto", "🖼️", 30, None),
        (True, "Apunta una tarea para cancelar revistas digitales que ya no leo.", "Cancelar revistas digitales", "📺", 20, None),
        (True, "Añade tarea: pedir cita para cambio de aceite del coche.", "Agendar cambio de aceite", "🚗", 15, None),
        (True, "Crea tarea de 35 minutos para ordenar la caja de herramientas.", "Ordenar caja de herramientas", "🧰", 35, ["Vaciar bandeja", "Clasificar tornillos", "Limpiar pinzas y llaves"]),
        (True, "Apunta actualizar mi currículum con el último proyecto de iOS.", "Actualizar currículum iOS", "📄", 45, ["Agregar métricas de lanzamiento", "Revisar formato PDF", "Exportar versión EN/ES"]),
        (True, "Crea una tarea para comprar croquetas hipoalergénicas.", "Comprar croquetas hipoalergénicas", "🐶", 20, None),
        (True, "Añade tarea de 25 minutos para calibrar el monitor externo.", "Calibrar monitor externo", "🖥️", 25, None),
        (True, "Crea tarea: solicitar constancia fiscal actualizada.", "Solicitar constancia fiscal", "🧾", 20, None),
        (True, "Apunta lavar las fundas de los cojines de la sala.", "Lavar fundas de cojines", "🛋️", 30, None),
        (True, "Crea una tarea para revisar el botiquín de primeros auxilios.", "Revisar botiquín", "🩹", 20, ["Tirar medicamentos caducos", "Anotar faltantes", "Reponer gasas"]),
        (True, "Añade tarea: devolver paquete de audífonos en paquetería.", "Devolver paquete de audífonos", "📦", 25, None),
        (True, "Crea tarea para preparar una carpeta con recibos de internet.", "Archivar recibos de internet", "🗂️", 20, None),
        (True, "Apúntame lubricar las bisagras de la puerta principal.", "Lubricar bisagras puerta", "🚪", 15, None),
        (True, "Crea tarea de 50 minutos para estudiar capítulos de Swift concurrency.", "Estudiar Swift concurrency", "📘", 50, ["Leer actores y Sendable", "Anotar dudas", "Probar ejemplo pequeño"]),
        (True, "Añade una tarea para comprar maceta de barro mediana.", "Comprar maceta de barro", "🪴", 20, None),
        (True, "Crea tarea: revisar estado de cuenta de tarjeta departamental.", "Revisar estado de cuenta", "💳", 15, None),
        (True, "Apunta limpiar el filtro de la secadora de ropa.", "Limpiar filtro secadora", "🧺", 10, None),
        (True, "Crea tarea para buscar recetario de cenas rápidas con salmón.", "Buscar recetas con salmón", "🐟", 20, None),
        (True, "Añade tarea: imprimir etiquetas de envío pendientes.", "Imprimir etiquetas de envío", "🏷️", 15, None),
        (True, "Anota separar abrigos de invierno en una bolsa para llevarlos al albergue.", "Donar chamarras", "🧥", 30, None),
        (True, "Apunta verificar presión de llantas antes de salir a carretera.", "Revisar presión de llantas", "🛞", 15, None),
        (True, "Crea tarea de 30 minutos para descalcificar la cafetera espresso.", "Descalcificar cafetera espresso", "☕", 30, ["Preparar solución", "Ejecutar ciclo", "Enjuagar depósito dos veces"]),
        (False, "Create a task to replace the water pitcher filter.", "Replace water pitcher filter", "💧", 15, None),
        (False, "Add a 45-minute task to back up my photos to the external SSD.", "Back up photos to SSD", "💾", 45, ["Connect external SSD", "Copy yearly photo archive", "Verify file counts"]),
        (False, "Jot down a quick task to buy rechargeable AA batteries.", "Buy rechargeable AA batteries", "🔋", 15, None),
        (False, "Create a task to renew my public library card.", "Renew public library card", "📚", 20, None),
        (False, "Add a 30-minute task to deep clean my mechanical keyboard.", "Clean mechanical keyboard", "⌨️", 30, ["Pull keycaps", "Brush switch plate", "Wash and dry caps"]),
        (False, "Create a task to compare umbrella insurance quotes.", "Compare umbrella insurance", "🛡️", 40, ["Review current coverage", "Request three quotes", "Compare annual premiums"]),
        (False, "Add a task to get the concert poster framed.", "Frame concert poster", "🖼️", 30, None),
        (False, "Create a task to cancel unused streaming subscriptions.", "Cancel unused subscriptions", "📺", 20, None),
        (False, "Add a task to book an oil change for the sedan.", "Book sedan oil change", "🚗", 15, None),
        (False, "Create a 35-minute task to organize the garage toolbox.", "Organize garage toolbox", "🧰", 35, ["Empty top tray", "Sort metric sockets", "Wipe pliers and wrenches"]),
        (False, "Add a task to update my resume with the latest iOS launch.", "Update iOS resume", "📄", 45, ["Add launch metrics", "Tighten layout", "Export clean PDF"]),
        (False, "Create a task to buy hypoallergenic dog kibble.", "Buy hypoallergenic kibble", "🐶", 20, None),
        (False, "Add a 25-minute task to color-calibrate my external monitor.", "Calibrate external monitor", "🖥️", 25, None),
        (False, "Create a task to drop off the headphone return parcel.", "Drop off return parcel", "📦", 25, None),
        (False, "Add a task to oil the squeaky front door hinges.", "Oil front door hinges", "🚪", 15, None),
        (False, "Create a 50-minute task to study Swift actor isolation.", "Study Swift actor isolation", "📘", 50, ["Read Sendable rules", "List edge cases", "Write small test snippet"]),
        (False, "Add a task to pick up a medium terracotta planter.", "Buy terracotta planter", "🪴", 20, None),
        (False, "Create a task to descale the espresso machine.", "Descale espresso machine", "☕", 30, ["Mix descaler solution", "Run brew cycle", "Flush tank twice"]),
        (False, "Add a task to donate winter coats from the hall closet.", "Donate winter coats", "🧥", 30, None),
        (False, "Create a task to check tire pressure before the highway drive.", "Check tire pressure", "🛞", 15, None),
    ]
    for i, (is_es, prompt, title, emoji, dur, subs) in enumerate(ct_items, 1):
        dt = datetime(2026, 5, 1) + timedelta(days=i)
        ct_line, _, _ = _ct(dt.year, dt.month, dt.day, 10, 5, "-06:00" if is_es else "-05:00")
        lang = "es-MX" if is_es else "en-US"
        dev = "Spanish" if is_es else "English"
        args: dict[str, Any] = {
            "title": title,
            "emoji": emoji,
            "colorHex": ALLOWED_HEXES[i % len(ALLOWED_HEXES)],
            "durationMinutes": dur,
        }
        if subs:
            args["subtasks"] = subs
        tid = f"11111111-2222-4333-8444-{i:012d}"
        es_ct_rep = [
            f"Listo, agregué {title} ({dur} min) a tus pendientes.",
            f"Quedó registrada la tarea {title} con duración de {dur} minutos.",
            f"Ya guardé {title} ({dur} min) en tu lista.",
            f"Perfecto, creé {title} ({dur} min) para cuando la necesites.",
            f"Anotada la tarea {title} ({dur} min).",
            f"Dejé creada {title} ({dur} min) sin horario fijo.",
        ]
        en_ct_rep = [
            f"Added {title} ({dur} min) to your tasks.",
            f"Saved the task {title} with a {dur}-minute duration.",
            f"Created {title} ({dur} min) in your task list.",
            f"All set, {title} ({dur} min) is now on your list.",
            f"Logged {title} ({dur} min) as an anytime task.",
            f"Got it—I created {title} ({dur} min) for you.",
        ]
        reply = (es_ct_rep if is_es else en_ct_rep)[i % 6]
        rows.append(_wrap(
            f"V42-CT-{i:03d}", "train", "direct_create_task", lang, dev, "companion", ct_line,
            [
                {"role": "user", "content": prompt},
                _tc(f"c_ct_{i}", "create_task", args),
                _tr(f"c_ct_{i}", "create_task", {"status": "created", "taskId": tid, "title": title, "durationMinutes": dur, "sectionRaw": "anytime"}),
                {"role": "assistant", "content": reply},
            ],
        ))

    # 32 direct add_subtasks_to_task (18 ES, 14 EN) — explicit UUID given by user
    sub_items = [
        (True, "Agrega estos pasos a la tarea 9a1b2c3d-1111-4222-8333-000000000001: revisar saldo, pagar luz y guardar comprobante.", "9a1b2c3d-1111-4222-8333-000000000001", ["Revisar saldo", "Pagar luz", "Guardar comprobante"]),
        (True, "Añade a la tarea UUID 9a1b2c3d-1111-4222-8333-000000000002 los pasos: descargar plantilla, llenar cifras y exportar PDF.", "9a1b2c3d-1111-4222-8333-000000000002", ["Descargar plantilla", "Llenar cifras", "Exportar PDF"]),
        (True, "Suma estas subtareas al taskId 9a1b2c3d-1111-4222-8333-000000000003: cortar verduras, marinar tofu y precalentar horno.", "9a1b2c3d-1111-4222-8333-000000000003", ["Cortar verduras", "Marinar tofu", "Precalentar horno"]),
        (True, "Agrega pasos a 9a1b2c3d-1111-4222-8333-000000000004: vaciar cajón, limpiar rieles y ordenar cables.", "9a1b2c3d-1111-4222-8333-000000000004", ["Vaciar cajón", "Limpiar rieles", "Ordenar cables"]),
        (True, "Añade subtareas a la tarea 9a1b2c3d-1111-4222-8333-000000000005: confirmar dirección, empacar factura y sellar caja.", "9a1b2c3d-1111-4222-8333-000000000005", ["Confirmar dirección", "Empacar factura", "Sellar caja"]),
        (True, "Pon estos pasos en 9a1b2c3d-1111-4222-8333-000000000006: respaldar base local, correr migración y probar login.", "9a1b2c3d-1111-4222-8333-000000000006", ["Respaldar base local", "Correr migración", "Probar login"]),
        (True, "Agrega a la tarea 9a1b2c3d-1111-4222-8333-000000000007: medir ventana, cotizar persiana y elegir tela.", "9a1b2c3d-1111-4222-8333-000000000007", ["Medir ventana", "Cotizar persiana", "Elegir tela"]),
        (True, "Incluye estas subtareas en 9a1b2c3d-1111-4222-8333-000000000008: actualizar dependencias, correr tests y abrir PR.", "9a1b2c3d-1111-4222-8333-000000000008", ["Actualizar dependencias", "Correr tests", "Abrir PR"]),
        (True, "Añade pasos al ID 9a1b2c3d-1111-4222-8333-000000000009: revisar pasaporte, hacer check-in y descargar pase.", "9a1b2c3d-1111-4222-8333-000000000009", ["Revisar pasaporte", "Hacer check-in", "Descargar pase"]),
        (True, "Agrega subtareas a 9a1b2c3d-1111-4222-8333-000000000010: podar hojas secas, regar sustrato y aplicar abono.", "9a1b2c3d-1111-4222-8333-000000000010", ["Podar hojas secas", "Regar sustrato", "Aplicar abono"]),
        (True, "Suma estos pasos a 9a1b2c3d-1111-4222-8333-000000000011: lavar brochas, cubrir piso y aplicar primera mano.", "9a1b2c3d-1111-4222-8333-000000000011", ["Lavar brochas", "Cubrir piso", "Aplicar primera mano"]),
        (True, "Agrega a la tarea 9a1b2c3d-1111-4222-8333-000000000012: leer contrato, marcar cláusulas y enviar comentarios.", "9a1b2c3d-1111-4222-8333-000000000012", ["Leer contrato", "Marcar cláusulas", "Enviar comentarios"]),
        (True, "Añade a 9a1b2c3d-1111-4222-8333-000000000013: elegir tema musical, grabar intro y nivelar volumen.", "9a1b2c3d-1111-4222-8333-000000000013", ["Elegir tema musical", "Grabar intro", "Nivelar volumen"]),
        (True, "Pon estas subtareas en 9a1b2c3d-1111-4222-8333-000000000014: revisar inventario, listar faltantes y hacer pedido.", "9a1b2c3d-1111-4222-8333-000000000014", ["Revisar inventario", "Listar faltantes", "Hacer pedido"]),
        (True, "Agrega pasos a 9a1b2c3d-1111-4222-8333-000000000015: limpiar lente, cargar batería y formatear tarjeta SD.", "9a1b2c3d-1111-4222-8333-000000000015", ["Limpiar lente", "Cargar batería", "Formatear tarjeta SD"]),
        (True, "Añade a 9a1b2c3d-1111-4222-8333-000000000016: pedir referencias, revisar CV y agendar entrevista.", "9a1b2c3d-1111-4222-8333-000000000016", ["Pedir referencias", "Revisar CV", "Agendar entrevista"]),
        (True, "Incluye pasos en 9a1b2c3d-1111-4222-8333-000000000017: desarmar sifón, limpiar empaque y probar fugas.", "9a1b2c3d-1111-4222-8333-000000000017", ["Desarmar sifón", "Limpiar empaque", "Probar fugas"]),
        (True, "Agrega a la tarea 9a1b2c3d-1111-4222-8333-000000000018: revisar métricas, redactar resumen y compartir enlace.", "9a1b2c3d-1111-4222-8333-000000000018", ["Revisar métricas", "Redactar resumen", "Compartir enlace"]),
        (False, "Append these steps to task 8b2c3d4e-1111-4222-8333-000000000001: check balance, pay electric bill, save receipt.", "8b2c3d4e-1111-4222-8333-000000000001", ["Check balance", "Pay electric bill", "Save receipt"]),
        (False, "Add subtasks to UUID 8b2c3d4e-1111-4222-8333-000000000002: download template, fill figures, export PDF.", "8b2c3d4e-1111-4222-8333-000000000002", ["Download template", "Fill figures", "Export PDF"]),
        (False, "Attach these steps to taskId 8b2c3d4e-1111-4222-8333-000000000003: chop veggies, marinate tofu, preheat oven.", "8b2c3d4e-1111-4222-8333-000000000003", ["Chop veggies", "Marinate tofu", "Preheat oven"]),
        (False, "Add steps to 8b2c3d4e-1111-4222-8333-000000000004: empty drawer, wipe rails, bundle cables.", "8b2c3d4e-1111-4222-8333-000000000004", ["Empty drawer", "Wipe rails", "Bundle cables"]),
        (False, "Append subtasks to 8b2c3d4e-1111-4222-8333-000000000005: verify address, pack invoice, tape box.", "8b2c3d4e-1111-4222-8333-000000000005", ["Verify address", "Pack invoice", "Tape box"]),
        (False, "Add these steps to 8b2c3d4e-1111-4222-8333-000000000006: back up local DB, run migration, test login.", "8b2c3d4e-1111-4222-8333-000000000006", ["Back up local DB", "Run migration", "Test login"]),
        (False, "Attach steps to 8b2c3d4e-1111-4222-8333-000000000007: measure window, request blind quote, pick fabric.", "8b2c3d4e-1111-4222-8333-000000000007", ["Measure window", "Request blind quote", "Pick fabric"]),
        (False, "Add subtasks to 8b2c3d4e-1111-4222-8333-000000000008: bump packages, run unit suite, open PR.", "8b2c3d4e-1111-4222-8333-000000000008", ["Bump packages", "Run unit suite", "Open PR"]),
        (False, "Append to task 8b2c3d4e-1111-4222-8333-000000000009: check passport, check in online, save boarding pass.", "8b2c3d4e-1111-4222-8333-000000000009", ["Check passport", "Check in online", "Save boarding pass"]),
        (False, "Add steps to 8b2c3d4e-1111-4222-8333-000000000010: trim dead leaves, water soil, apply fertilizer.", "8b2c3d4e-1111-4222-8333-000000000010", ["Trim dead leaves", "Water soil", "Apply fertilizer"]),
        (False, "Attach to 8b2c3d4e-1111-4222-8333-000000000011: clean lens, charge battery, format SD card.", "8b2c3d4e-1111-4222-8333-000000000011", ["Clean lens", "Charge battery", "Format SD card"]),
        (False, "Add subtasks to 8b2c3d4e-1111-4222-8333-000000000012: read contract, flag clauses, send redlines.", "8b2c3d4e-1111-4222-8333-000000000012", ["Read contract", "Flag clauses", "Send redlines"]),
        (False, "Append steps to 8b2c3d4e-1111-4222-8333-000000000013: pick intro track, record voice, level audio.", "8b2c3d4e-1111-4222-8333-000000000013", ["Pick intro track", "Record voice", "Level audio"]),
        (False, "Add to task 8b2c3d4e-1111-4222-8333-000000000014: check metrics, draft summary, share link.", "8b2c3d4e-1111-4222-8333-000000000014", ["Check metrics", "Draft summary", "Share link"]),
    ]
    for i, (is_es, prompt, tid, steps) in enumerate(sub_items, 1):
        dt = datetime(2026, 6, 10) + timedelta(days=i)
        ct_line, _, _ = _ct(dt.year, dt.month, dt.day, 11, 20, "-06:00" if is_es else "-05:00")
        lang = "es-MX" if is_es else "en-US"
        dev = "Spanish" if is_es else "English"
        reply = (
            f"Agregué {len(steps)} subtareas a tu tarea."
            if is_es
            else f"I appended {len(steps)} subtasks to your task."
        )
        rows.append(_wrap(
            f"V42-SUB-{i:03d}", "train", "direct_add_subtasks", lang, dev, "companion", ct_line,
            [
                {"role": "user", "content": prompt},
                _tc(f"c_sb_{i}", "add_subtasks_to_task", {"taskId": tid, "steps": steps}),
                _tr(f"c_sb_{i}", "add_subtasks_to_task", {"status": "ok", "taskId": tid, "addedCount": len(steps)}),
                {"role": "assistant", "content": reply},
            ],
        ))

    # 48 rare_ws_ops (28 ES, 20 EN): 8 each of delete_list, merge_tasks, delete_task, convert_to_routine, reorder_tasks, update_list
    rare_specs = [
        # delete_list (8)
        (True, "Elimina mi lista 'Borradores Viejos' y pasa sus tareas a 'Trabajo'.", "delete_list", [{"op": "delete_list", "ref": "L2", "targetListRef": "L1"}], "Eliminar lista Borradores Viejos"),
        (True, "Borra la lista 'Mudanza 2024' que ya no tiene pendientes.", "delete_list", [{"op": "delete_list", "ref": "L2"}], "Eliminar lista Mudanza 2024"),
        (True, "Quita la lista 'Eventos Pasados' y mueve lo que quede a 'Archivo'.", "delete_list", [{"op": "delete_list", "ref": "L2", "targetListRef": "L1"}], "Eliminar lista Eventos Pasados"),
        (True, "Deshazte de la lista 'Pruebas Temporales' por favor.", "delete_list", [{"op": "delete_list", "ref": "L2"}], "Eliminar Pruebas Temporales"),
        (True, "Suprime la lista 'Cotizaciones Q1' y manda sus pendientes a 'Finanzas'.", "delete_list", [{"op": "delete_list", "ref": "L2", "targetListRef": "L1"}], "Suprimir Cotizaciones Q1"),
        (False, "Delete my 'Legacy Notes' list and move its items into 'Work'.", "delete_list", [{"op": "delete_list", "ref": "L2", "targetListRef": "L1"}], "Delete Legacy Notes list"),
        (False, "Remove the empty 'Winter Trip 2024' list from my workspace.", "delete_list", [{"op": "delete_list", "ref": "L2"}], "Delete Winter Trip 2024"),
        (False, "Trash the 'Scratchpad Q1' list and shift remaining tasks to 'Backlog'.", "delete_list", [{"op": "delete_list", "ref": "L2", "targetListRef": "L1"}], "Delete Scratchpad Q1"),
        # merge_tasks (8)
        (True, "Junta 'Comprar té verde' y 'Comprar infusor metálico' en un pendiente llamado 'Surtir tisanas'.", "merge_tasks", [{"op": "merge_tasks", "ref": "T1", "secondaryRefs": ["T2"], "title": "Surtir tisanas"}], "Fusionar tareas de té"),
        (True, "Agrupa los dos pendientes repetidos de auditoría contable en un solo ítem.", "merge_tasks", [{"op": "merge_tasks", "ref": "T1", "secondaryRefs": ["T2"], "title": "Revisión fiscal consolidada"}], "Consolidar revisión fiscal"),
        (True, "Combina 'Llamar a carpintero' y 'Pedir presupuesto de librero' en una sola tarea.", "merge_tasks", [{"op": "merge_tasks", "ref": "T1", "secondaryRefs": ["T2"], "title": "Cotizar librero con carpintero"}], "Combinar tareas de carpintero"),
        (True, "Junta mis dos tareas de backups en 'Respaldo completo mensual'.", "merge_tasks", [{"op": "merge_tasks", "ref": "T1", "secondaryRefs": ["T2"], "title": "Respaldo completo mensual"}], "Unir tareas de respaldo"),
        (True, "Consolida 'Revisar póliza' y 'Subir comprobante de seguro' en una sola tarea.", "merge_tasks", [{"op": "merge_tasks", "ref": "T1", "secondaryRefs": ["T2"], "title": "Gestionar póliza de seguro"}], "Consolidar seguro"),
        (False, "Merge 'Buy coffee beans' and 'Buy paper filters' into 'Restock coffee'.", "merge_tasks", [{"op": "merge_tasks", "ref": "T1", "secondaryRefs": ["T2"], "title": "Restock coffee"}], "Merge coffee tasks"),
        (False, "Combine the two duplicate tax review tasks into one item.", "merge_tasks", [{"op": "merge_tasks", "ref": "T1", "secondaryRefs": ["T2"], "title": "Consolidated tax review"}], "Merge tax tasks"),
        (False, "Fold 'Call carpenter' and 'Get shelf quote' into a single task.", "merge_tasks", [{"op": "merge_tasks", "ref": "T1", "secondaryRefs": ["T2"], "title": "Get shelf quote from carpenter"}], "Merge carpenter tasks"),
        # delete_task (8)
        (True, "Elimina la tarea 'Imprimir boletos físicos' porque ya son digitales.", "delete_task", [{"op": "delete_task", "ref": "T1"}], "Eliminar tarea de boletos"),
        (True, "Borra la tarea repetida 'Enviar minuta de lunes'.", "delete_task", [{"op": "delete_task", "ref": "T2"}], "Borrar minuta repetida"),
        (True, "Quita de mi lista la tarea 'Comprar cable VGA', ya no lo necesito.", "delete_task", [{"op": "delete_task", "ref": "T1"}], "Eliminar cable VGA"),
        (True, "Suprime la tarea 'Cotizar salón antiguo' de mis pendientes.", "delete_task", [{"op": "delete_task", "ref": "T1"}], "Suprimir cotización"),
        (True, "Elimina 'Llamar a hotel cancelado' de mi espacio de trabajo.", "delete_task", [{"op": "delete_task", "ref": "T1"}], "Eliminar llamada hotel"),
        (False, "Delete the task 'Print paper boarding pass' since it is mobile now.", "delete_task", [{"op": "delete_task", "ref": "T1"}], "Delete boarding pass task"),
        (False, "Remove the duplicate task 'Send Monday notes' from my list.", "delete_task", [{"op": "delete_task", "ref": "T2"}], "Delete duplicate notes"),
        (False, "Trash the task 'Buy VGA adapter' because I no longer need it.", "delete_task", [{"op": "delete_task", "ref": "T1"}], "Delete VGA adapter task"),
        # convert_to_routine (8)
        (True, "Convierte 'Cierre semanal de escritorio' en rutina con pasos de archivar, limpiar y planear.", "convert_to_routine", [{"op": "convert_to_routine", "ref": "T1", "title": "Rutina de cierre semanal", "steps": ["Archivar recibos", "Limpiar escritorio", "Planear lunes"]}], "Convertir a rutina semanal"),
        (True, "Transforma mi tarea 'Riego de plantas' en una rutina fija.", "convert_to_routine", [{"op": "convert_to_routine", "ref": "T1", "title": "Rutina de riego", "steps": ["Revisar humedad", "Regar macetas", "Limpiar hojas"]}], "Rutina de riego"),
        (True, "Haz rutina la tarea 'Revisión de servidor nocturna'.", "convert_to_routine", [{"op": "convert_to_routine", "ref": "T1", "title": "Rutina de servidor", "steps": ["Revisar logs", "Verificar espacio en disco", "Confirmar backup"]}], "Rutina de servidor"),
        (True, "Convierte 'Preparación de mochila deportiva' en rutina diaria.", "convert_to_routine", [{"op": "convert_to_routine", "ref": "T1", "title": "Rutina mochila deportiva", "steps": ["Empacar tenis", "Llenar termo", "Guardar toalla"]}], "Rutina mochila deportiva"),
        (True, "Pasa 'Cierre de caja diario' a formato de rutina con checklist.", "convert_to_routine", [{"op": "convert_to_routine", "ref": "T1", "title": "Rutina cierre de caja", "steps": ["Contar efectivo", "Conciliar terminal", "Enviar reporte"]}], "Rutina cierre de caja"),
        (False, "Convert 'Weekly desk reset' into a routine with filing, wiping, and planning steps.", "convert_to_routine", [{"op": "convert_to_routine", "ref": "T1", "title": "Weekly desk reset routine", "steps": ["File receipts", "Wipe desk", "Plan Monday"]}], "Convert to desk routine"),
        (False, "Turn my 'Water houseplants' task into a recurring routine.", "convert_to_routine", [{"op": "convert_to_routine", "ref": "T1", "title": "Houseplant care routine", "steps": ["Check soil moisture", "Water pots", "Mist ferns"]}], "Houseplant routine"),
        (False, "Make 'Nightly server health check' a routine with three steps.", "convert_to_routine", [{"op": "convert_to_routine", "ref": "T1", "title": "Nightly server routine", "steps": ["Check error logs", "Verify disk space", "Confirm backup"]}], "Server check routine"),
        # reorder_tasks (8)
        (True, "Reordena mis tareas para que primero vaya T3, luego T1 y al final T2.", "reorder_tasks", [{"op": "reorder_tasks", "secondaryRefs": ["T3", "T1", "T2"]}], "Reordenar prioridades"),
        (True, "Pon la tarea más urgente arriba y ordena el resto como T2, T3, T1.", "reorder_tasks", [{"op": "reorder_tasks", "secondaryRefs": ["T2", "T3", "T1"]}], "Reordenar lista activa"),
        (True, "Cambia el orden de mis tareas de hoy a T2 primero y T1 después.", "reorder_tasks", [{"op": "reorder_tasks", "secondaryRefs": ["T2", "T1"]}], "Invertir orden de tareas"),
        (True, "Sube T3 al principio de mi lista de pendientes.", "reorder_tasks", [{"op": "reorder_tasks", "secondaryRefs": ["T3", "T1", "T2"]}], "Subir T3 al inicio"),
        (True, "Organiza mi cola de trabajo en orden T1, T3, T2.", "reorder_tasks", [{"op": "reorder_tasks", "secondaryRefs": ["T1", "T3", "T2"]}], "Ordenar cola de trabajo"),
        (False, "Reorder my tasks so T3 comes first, followed by T1 and T2.", "reorder_tasks", [{"op": "reorder_tasks", "secondaryRefs": ["T3", "T1", "T2"]}], "Reorder tasks"),
        (False, "Put T2 at the top of my active list, then T3 and T1.", "reorder_tasks", [{"op": "reorder_tasks", "secondaryRefs": ["T2", "T3", "T1"]}], "Reprioritize active list"),
        (False, "Flip the order of my two top tasks so T2 is ahead of T1.", "reorder_tasks", [{"op": "reorder_tasks", "secondaryRefs": ["T2", "T1"]}], "Flip task order"),
        # update_list (8)
        (True, "Renombra mi lista 'Inbox' a 'Bandeja Diaria' y fíjala arriba.", "update_list", [{"op": "update_list", "ref": "L1", "name": "Bandeja Diaria", "isPinned": True}], "Actualizar lista Inbox"),
        (True, "Desfija la lista 'Viajes' de la barra superior.", "update_list", [{"op": "update_list", "ref": "L2", "isPinned": False}], "Desfijar lista Viajes"),
        (True, "Cambia el nombre de 'Pendientes Q2' a 'Metas Q3'.", "update_list", [{"op": "update_list", "ref": "L1", "name": "Metas Q3"}], "Renombrar lista Q2"),
        (True, "Fija la lista 'Clientes Activos' para tenerla siempre visible.", "update_list", [{"op": "update_list", "ref": "L1", "isPinned": True}], "Fijar Clientes Activos"),
        (True, "Renombra 'Compras Casa' a 'Súper Semanal' y anclala.", "update_list", [{"op": "update_list", "ref": "L1", "name": "Súper Semanal", "isPinned": True}], "Renombrar Compras Casa"),
        (False, "Rename my 'Inbox' list to 'Daily Triage' and pin it to the top.", "update_list", [{"op": "update_list", "ref": "L1", "name": "Daily Triage", "isPinned": True}], "Update Inbox list"),
        (False, "Unpin the 'Travel Archive' list from the top bar.", "update_list", [{"op": "update_list", "ref": "L2", "isPinned": False}], "Unpin Travel Archive"),
        (False, "Change the title of 'Q2 Goals' to 'Q3 Roadmap' and pin it.", "update_list", [{"op": "update_list", "ref": "L1", "name": "Q3 Roadmap", "isPinned": True}], "Rename Q2 Goals"),
    ]

    for i, (is_es, prompt, op_kind, ops, plan_t) in enumerate(rare_specs, 1):
        dt = datetime(2026, 7, 5) + timedelta(days=i)
        ct_line, _, _ = _ct(dt.year, dt.month, dt.day, 10, 30, "-06:00" if is_es else "-05:00")
        lang = "es-MX" if is_es else "en-US"
        dev = "Spanish" if is_es else "English"
        snap = {
            "listCount": 2,
            "lists": [{"ref": "L1", "name": "Trabajo" if is_es else "Work"}, {"ref": "L2", "name": "Archivo" if is_es else "Archive"}],
            "taskCount": 3,
            "tasks": [
                {"ref": "T1", "title": "Tarea principal A" if is_es else "Primary item A", "listRef": "L1", "durationMinutes": 30, "sectionRaw": "day", "isCompleted": False},
                {"ref": "T2", "title": "Tarea secundaria B" if is_es else "Secondary item B", "listRef": "L2", "durationMinutes": 20, "sectionRaw": "anytime", "isCompleted": False},
                {"ref": "T3", "title": "Tarea urgente C" if is_es else "Urgent item C", "listRef": "L1", "durationMinutes": 25, "sectionRaw": "morning", "isCompleted": False},
            ],
        }
        es_rws_openers = [
            f"Listo, preparé el ajuste ({plan_t}) para que lo apruebes con un toque.",
            f"Ya ordené la propuesta de {plan_t}; confírmala cuando gustes.",
            f"Quedó armado el cambio de {plan_t} para aplicarlo en un toque.",
            f"Dejé lista la actualización ({plan_t}) en tu vista previa.",
            f"Aquí tienes listo {plan_t} para confirmar con un toque.",
            f"Preparé la modificación de {plan_t}; solo falta tu confirmación.",
        ]
        en_rws_openers = [
            f"All set, I staged {plan_t} for your 1-tap confirmation.",
            f"I prepared the {plan_t} update; tap once to apply it.",
            f"Your {plan_t} workspace change is queued and ready to confirm.",
            f"Done, {plan_t} is ready in preview for 1-tap approval.",
            f"I lined up {plan_t} so you can confirm it with one tap.",
            f"Preview ready for {plan_t}; approve whenever you like.",
        ]
        reply = (es_rws_openers if is_es else en_rws_openers)[i % 6]
        rows.append(_wrap(
            f"V42-RWS-{i:03d}", "train", f"rare_ws_{op_kind}", lang, dev, "companion", ct_line,
            [
                {"role": "user", "content": prompt},
                _tc(f"c_rw1_{i}", "get_workspace_snapshot", {"scope": "all"}),
                _tr(f"c_rw1_{i}", "get_workspace_snapshot", snap),
                _tc(f"c_rw2_{i}", "propose_workspace_changes", {"planTitle": plan_t, "operations_json": json.dumps(ops, ensure_ascii=False)}),
                _tr(f"c_rw2_{i}", "propose_workspace_changes", {"status": "changes_preview_ready", "planTitle": plan_t, "operationCount": len(ops), "summary": plan_t}),
                {"role": "assistant", "content": reply},
            ],
        ))

    return rows


def build_crosslang_notool_plans_errors() -> list[dict[str, Any]]:
    """122 train rows: 48 cross-language + 32 hard NO_TOOL + 30 create_action_plan(low,2-6) + 12 error recovery."""
    rows: list[dict[str, Any]] = []

    # 1. Cross-language (48 rows: 24 ES user on English device + 24 EN user on Spanish device)
    xl_es_on_en = [
        ("¿Qué tareas tengo para hoy en Livii?", "tasks"),
        ("Revisa mi calendario de hoy por favor.", "cal"),
        ("¿Va a llover hoy en Toluca?", "weather"),
        ("Crea una tarea rápida: comprar sobres manila.", "create_task"),
        ("Diséñame una ruta de tres entregas para cambiar el mobiliario del estudio.", "plan"),
        ("¿Qué listas tengo activas ahora mismo?", "snapshot"),
        ("Solo quiero ver mis pendientes locales de hoy.", "tasks"),
        ("Dime qué juntas aparecen en mi calendario hoy.", "cal"),
        ("¿Qué temperatura y probabilidad de chubascos hay hoy en Aguascalientes?", "weather"),
        ("Apunta una tarea: cambiar batería del sensor de humo.", "create_task"),
        ("Arma un plan de 4 tareas para lanzar mi boletín semanal.", "plan"),
        ("Muéstrame mi espacio de trabajo activo.", "snapshot"),
        ("Checa mis tareas de hoy antes del mediodía.", "tasks"),
        ("Consulta los eventos de mi calendario de Google hoy.", "cal"),
        ("¿Hace mucho viento hoy en Cancún?", "weather"),
        ("Crea tarea de 20 minutos: limpiar bandeja de descargas.", "create_task"),
        ("Planea 2 tareas para preparar la cena de aniversario.", "plan"),
        ("Lee mis listas y tareas actuales.", "snapshot"),
        ("¿Tengo algo pendiente en Livii hoy?", "tasks"),
        ("¿Qué citas tengo en mi calendario esta tarde?", "cal"),
        ("Revisa el pronóstico de lluvia en Puebla hoy.", "weather"),
        ("Añade una tarea para comprar tóner de impresora.", "create_task"),
        ("Crea un plan de 3 tareas para renovar mi escritorio.", "plan"),
        ("Dame un vistazo a mis listas activas.", "snapshot"),
    ]
    xl_en_on_es = [
        ("What local Livii tasks do I have for today?", "tasks"),
        ("Check my calendar events for today please.", "cal"),
        ("Is it going to rain today in Chicago?", "weather"),
        ("Create a quick task to buy manila folders.", "create_task"),
        ("Build a 3-task plan to organize my home office move.", "plan"),
        ("What active lists do I have right now?", "snapshot"),
        ("Show me only my local tasks for today.", "tasks"),
        ("Read out the scheduled blocks sitting in my agenda right now.", "cal"),
        ("How is the weather looking tomorrow in Seattle?", "weather"),
        ("Add a task to swap the smoke detector battery.", "create_task"),
        ("Put together a 4-task plan to launch my weekly newsletter.", "plan"),
        ("Pull up my active workspace lists and tasks.", "snapshot"),
        ("Check my tasks before noon today.", "tasks"),
        ("Check if I have any synced work appointments lined up this afternoon.", "cal"),
        ("Is it windy today in Miami?", "weather"),
        ("Create a 20-minute task to clear my Downloads folder.", "create_task"),
        ("Plan 2 tasks to prep our anniversary dinner.", "plan"),
        ("Read my current workspace snapshot.", "snapshot"),
        ("Do I have any local tasks left today?", "tasks"),
        ("What appointments are on my calendar this afternoon?", "cal"),
        ("Check the rain forecast in Boston today.", "weather"),
        ("Add a task to order printer toner.", "create_task"),
        ("Build a 3-task plan to refresh my desk setup.", "plan"),
        ("Give me a quick view of my active lists.", "snapshot"),
    ]

    for idx, (is_es, prompt, kind) in enumerate(
        [(True, p, k) for p, k in xl_es_on_en] + [(False, p, k) for p, k in xl_en_on_es], 1
    ):
        dt = datetime(2026, 4, 5) + timedelta(days=idx)
        tz = "-06:00" if is_es else "-05:00"
        ct_line, d_s, ct_iso = _ct(dt.year, dt.month, dt.day, 9, 45, tz)
        lang = "es-MX" if is_es else "en-US"
        dev = "English" if is_es else "Spanish"  # deliberate cross-language mismatch!
        if kind == "tasks":
            turns = [
                {"role": "user", "content": prompt},
                _tc(f"c_xl_{idx}", "list_today_tasks", {"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}"}),
                _tr(f"c_xl_{idx}", "list_today_tasks", {"date": d_s, "currentTimeISO": ct_iso, "taskCount": 1, "tasks": [{"ref": "T1", "title": "Revisar pagos" if is_es else "Review invoices", "durationMinutes": 25, "sectionRaw": "morning", "isCompleted": False}]}),
                {"role": "assistant", "content": "Hoy tienes una tarea pendiente: Revisar pagos (25 min)." if is_es else "You have one task today: Review invoices (25 min)."},
            ]
        elif kind == "cal":
            turns = [
                {"role": "user", "content": prompt},
                _tc(f"c_xl_{idx}", "list_calendar_events", {"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}", "provider": "all"}),
                _tr(f"c_xl_{idx}", "list_calendar_events", {"calendars": _cal_meta("Work" if not is_es else "Trabajo"), "eventCount": 1, "events": [{"ref": "EV1", "calendarRef": "CAL1", "title": "Junta semanal" if is_es else "Weekly sync", "startISO": f"{d_s}T15:00:00{tz}", "endISO": f"{d_s}T15:30:00{tz}"}]}),
                {"role": "assistant", "content": "Hoy tienes Junta semanal de 3:00 PM a 3:30 PM." if is_es else "You have Weekly sync today from 3:00 PM to 3:30 PM."},
            ]
        elif kind == "weather":
            loc = "Toluca" if is_es else "Chicago"
            turns = [
                {"role": "user", "content": prompt},
                _tc(f"c_xl_{idx}", "get_weather", {"location": loc, "startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}"}),
                _tr(f"c_xl_{idx}", "get_weather", {"location": loc, "alerts": [], "daily": [{"date": d_s, "highC": 22, "lowC": 11, "precipChance": 20, "condition": "Clear"}]}),
                {"role": "assistant", "content": f"Se espera día despejado en {loc} (22 °C máx., 20% de lluvia) sin alertas." if is_es else f"Expect clear skies in {loc} with a high of 22 C, 20% rain chance, and no alerts."},
            ]
        elif kind == "create_task":
            title = "Comprar suministro rápido" if is_es else "Buy quick supply"
            turns = [
                {"role": "user", "content": prompt},
                _tc(f"c_xl_{idx}", "create_task", {"title": title, "emoji": "📌", "colorHex": "#C7E2F0", "durationMinutes": 20}),
                _tr(f"c_xl_{idx}", "create_task", {"status": "created", "taskId": f"22222222-1111-4222-8333-{idx:012d}", "title": title, "durationMinutes": 20, "sectionRaw": "anytime"}),
                {"role": "assistant", "content": f"Creé tu tarea {title} de 20 minutos." if is_es else f"Created your 20-minute task {title}."},
            ]
        elif kind == "plan":
            tasks_j = [
                {"title": "Definir alcance" if is_es else "Define scope", "emoji": "🧭", "priority": "high", "durationMinutes": 30, "subtasks": ["Listar metas" if is_es else "List goals", "Fijar fecha" if is_es else "Set target date"]},
                {"title": "Preparar materiales" if is_es else "Gather materials", "emoji": "📦", "priority": "low", "durationMinutes": 25, "subtasks": ["Revisar inventario" if is_es else "Check supplies", "Separar básicos" if is_es else "Set aside basics"]},
            ]
            pt = "Plan rápido" if is_es else "Quick plan"
            turns = [
                {"role": "user", "content": prompt},
                _tc(f"c_xl_{idx}", "create_action_plan", {"planTitle": pt, "tasksJSON": json.dumps(tasks_j, ensure_ascii=False)}),
                _tr(f"c_xl_{idx}", "create_action_plan", {"status": "plan_preview_ready", "planTitle": pt, "taskCount": 2}),
                {"role": "assistant", "content": "Preparé el plan en español para que lo confirmes con un toque." if is_es else "I put your plan together in English ready for 1-tap confirmation."},
            ]
        else:
            turns = [
                {"role": "user", "content": prompt},
                _tc(f"c_xl_{idx}", "get_workspace_snapshot", {"scope": "active"}),
                _tr(f"c_xl_{idx}", "get_workspace_snapshot", {"listCount": 2, "lists": [{"ref": "L1", "name": "Personal"}, {"ref": "L2", "name": "Trabajo" if is_es else "Work"}], "taskCount": 1, "tasks": [{"ref": "T1", "title": "Ordenar notas" if is_es else "Tidy notes", "listRef": "L1", "durationMinutes": 15, "sectionRaw": "anytime", "isCompleted": False}]}),
                {"role": "assistant", "content": "Tienes 2 listas activas (Personal y Trabajo) con 1 tarea pendiente." if is_es else "You have 2 active lists (Personal and Work) with 1 open task."},
            ]
        rows.append(_wrap(f"V42-XL-{idx:03d}", "train", "cross_language", lang, dev, "strategist" if kind == "plan" else "companion", ct_line, turns))

    # 2. Hard NO_TOOL (32 rows: 18 ES, 14 EN) — trigger words without actionable tool intent
    notool_cases = [
        (True, "warm", "Me drenó tanto la reunión eterna de hoy que ni ganas tengo de abrir la compu.", "Qué pesado salir así de una junta tan larga. Tómate diez minutos lejos de la pantalla antes de decidir si haces algo más."),
        (True, "warm", "A veces siento que mi calendario me controla en vez de ayudarme.", "Es agotador sentir que cada bloque del día te persigue. Si quieres, hoy solo elegimos una cosa ligera y dejamos el resto respirar."),
        (True, "companion", "¿Por qué la lluvia de verano suele oler tan distinto a la de invierno?", "Ese aroma se llama petricor y viene de aceites vegetales y geosmina que la tierra seca libera con las primeras gotas. En verano el suelo más cálido y seco intensifica ese efecto."),
        (True, "companion", "¿Cuál es la diferencia práctica entre una tarea y un hábito?", "Una tarea tiene un inicio y un cierre concretos, mientras que un hábito se repite de forma estable para sostener un resultado continuo."),
        (True, "warm", "Hoy todo me cayó como lluvia fría, salí súper desanimado del trabajo.", "Siento mucho que hayas tenido un día tan pesado. No hace falta resolver nada ahora; respira hondo y descansa un rato."),
        (True, "companion", "¿Qué significa el término 'time blocking' en productividad?", "Consiste en reservar bloques fijos de tiempo para trabajar en una sola actividad en lugar de saltar entre pendientes sueltos."),
        (True, "warm", "Siento que aunque tache tareas de mi lista nunca termino de sentir paz.", "Cansa mucho esforzarte todo el día y sentir que la meta siempre se mueve. Tal vez hoy basta con reconocer lo que ya sacaste adelante."),
        (True, "companion", "¿Cómo funciona la regla de los dos minutos de David Allen?", "Si una acción toma menos de dos minutos, conviene hacerla en el momento en vez de gastar energía organizándola para después."),
        (True, "companion", "Dame un consejo corto para preparar mejores reuniones de equipo.", "Comparte una agenda de tres puntos antes de empezar y cierra siempre definiendo quién hace qué y para cuándo."),
        (True, "warm", "Me estresa pensar en la semana que viene y todas las juntas que se acercan.", "Es normal sentir esa presión antes de una semana cargada. Cuando te sientas listo, podemos elegir juntos solo el primer paso pequeño."),
        (True, "companion", "¿Por qué los días nublados a veces dan más sueño?", "La menor luz solar reduce la señal de alerta al reloj biológico y favorece que el cuerpo libere más melatonina."),
        (True, "companion", "¿Qué es la técnica Pomodoro en pocas palabras?", "Trabajas enfocado durante 25 minutos seguidos y descansas 5 minutos para mantener la atención fresca."),
        (True, "warm", "No quiero planear nada hoy, solo necesitaba desahogarme un segundo.", "Aquí estoy contigo, sin presiones ni pendientes. Cuéntame lo que traes en mente si te ayuda soltarlo."),
        (True, "companion", "¿Conviene agendar descansos cortos entre bloques de estudio?", "Sí, pausas de cinco a diez minutos ayudan a consolidar la memoria y evitan que baje la concentración."),
        (True, "companion", "¿Qué diferencia hay entre urgente e importante?", "Lo urgente exige atención inmediata por fecha límite, mientras que lo importante aporta valor real a tus metas de largo plazo."),
        (True, "warm", "Ayer se me olvidó una entrega y hoy me siento fatal por eso.", "Duele equivocarse cuando uno intenta cumplir con todo. Un tropiezo no borra tu constancia; hoy puedes retomar con calma."),
        (True, "companion", "¿Por qué conviene dividir un proyecto grande en subtareas pequeñas?", "Baja la fricción para empezar y hace visible el progreso real en cada bloque corto de trabajo."),
        (True, "companion", "¿Cómo evito llenar demasiado mi calendario cada lunes?", "Deja al menos un veinte por ciento de margen libre para imprevistos y limita tus prioridades clave a tres por día."),
        (False, "warm", "That three-hour meeting completely drained me and I cannot look at another screen.", "Long meetings can wipe out your energy fast. Step away from the screen for ten minutes before deciding anything else."),
        (False, "warm", "Sometimes it feels like my calendar runs my life instead of helping me.", "It is exhausting when every hour feels spoken for. Whenever you want, we can pick just one light thing and leave the rest alone."),
        (False, "companion", "Why does summer rain smell stronger than winter rain?", "That scent is petrichor, caused by plant oils and geosmin released when raindrops hit warm, dry soil."),
        (False, "companion", "What is the practical difference between a task and a habit?", "A task has a clear finish line, whereas a habit repeats reliably to support an ongoing goal."),
        (False, "warm", "Today hit me like a storm and I just need a minute to vent without planning.", "I am right here with you, no tasks or plans needed. Take a breath and vent as much as you want."),
        (False, "companion", "What does time blocking mean in plain terms?", "It means reserving dedicated chunks of time for one focused activity instead of bouncing across a loose to-do list."),
        (False, "warm", "Even when I check off half my task list I still feel behind.", "Working hard all day and still feeling behind is really wearing. Giving yourself credit for what you already finished counts."),
        (False, "companion", "How does the two-minute rule work?", "If an action takes under two minutes, doing it immediately costs less energy than tracking and scheduling it later."),
        (False, "companion", "Give me one quick tip for running shorter team meetings.", "Share a three-item agenda upfront and end every call by naming one owner and one date per decision."),
        (False, "companion", "Why do overcast weather days make people feel sleepier?", "Lower daylight weakens the brain's daytime wake signal, making drowsiness more noticeable."),
        (False, "companion", "What is the Pomodoro method in one sentence?", "You work with full focus for 25 minutes and take a 5-minute break to keep mental fatigue low."),
        (False, "warm", "I missed a small deadline yesterday and I am beating myself up over it.", "Missing a mark stings when you care about your work. One slip does not undo your track record, and you can reset gently today."),
        (False, "companion", "Why does breaking big projects into small subtasks help so much?", "Tiny steps lower the mental hurdle to begin and make steady progress easy to see."),
        (False, "companion", "How do I stop overbooking my calendar every Monday?", "Leave roughly twenty percent buffer space for surprises and cap your must-do priorities at three."),
    ]
    for i, (is_es, persona, u_txt, a_txt) in enumerate(notool_cases, 1):
        dt = datetime(2026, 8, 10) + timedelta(days=i)
        ct_line, _, _ = _ct(dt.year, dt.month, dt.day, 14, 10, "-06:00" if is_es else "-05:00")
        lang = "es-MX" if is_es else "en-US"
        dev = "Spanish" if is_es else "English"
        rows.append(_wrap(
            f"V42-NT-{i:03d}", "train", "hard_no_tool_abstention", lang, dev, persona, ct_line,
            [{"role": "user", "content": u_txt}, {"role": "assistant", "content": a_txt}],
        ))

    # 3. create_action_plan with priority='low' & 2-6 tasks (30 rows: 16 ES, 14 EN)
    plan_topics = [
        (True, 2, "Arma un plan corto de 2 tareas para ordenar mi escritorio digital.", "Orden de escritorio digital"),
        (True, 3, "Crea un plan de 3 tareas para preparar mi viaje corto de fin de semana.", "Escapada de fin de semana"),
        (True, 4, "Diseña un plan de 4 tareas para renovar mi baño con bajo presupuesto.", "Renovación ligera de baño"),
        (True, 5, "Necesito un plan de 5 tareas para lanzar una tienda pequeña de velas.", "Lanzamiento tienda de velas"),
        (True, 6, "Construye un plan completo de 6 tareas para organizar un taller comunitario de lectura.", "Taller comunitario de lectura"),
        (True, 2, "Plan de 2 tareas para archivar mis recibos fiscales del trimestre.", "Archivo fiscal trimestral"),
        (True, 3, "Plan de 3 tareas para preparar una cena mexicana para seis amigos.", "Cena mexicana para seis"),
        (True, 4, "Plan de 4 tareas para estudiar un certificado de diseño accesible.", "Certificado de accesibilidad"),
        (True, 5, "Plan de 5 tareas para limpiar y reorganizar la bodega de la casa.", "Limpieza total de bodega"),
        (True, 6, "Plan de 6 tareas para producir el primer episodio de mi podcast.", "Primer episodio de podcast"),
        (True, 3, "Plan de 3 tareas para mantener mi bicicleta lista para verano.", "Mantenimiento bici verano"),
        (True, 4, "Plan de 4 tareas para crear mi portafolio web como fotógrafo.", "Portafolio web de fotografía"),
        (True, 5, "Plan de 5 tareas para mudarme de departamento sin estrés.", "Mudanza organizada"),
        (True, 2, "Plan de 2 tareas para depurar mis contactos y correos viejos.", "Limpieza de contactos"),
        (True, 3, "Plan de 3 tareas para montar un pequeño huerto de hierbas en balcón.", "Huerto de hierbas en balcón"),
        (True, 4, "Plan de 4 tareas para preparar mi presentación anual ante clientes.", "Presentación anual de clientes"),
        (False, 2, "Build a concise 2-task plan to tidy my digital desktop.", "Digital desktop tidy"),
        (False, 3, "Create a 3-task plan to pack for a short weekend road trip.", "Weekend road trip prep"),
        (False, 4, "Design a 4-task plan for a budget bathroom refresh.", "Budget bathroom refresh"),
        (False, 5, "Make a 5-task plan to launch a small handmade candle shop.", "Candle shop launch"),
        (False, 6, "Put together a full 6-task plan to host a neighborhood book swap.", "Neighborhood book swap"),
        (False, 2, "Create a 2-task plan to archive quarterly tax receipts.", "Quarterly receipt archive"),
        (False, 3, "Build a 3-task plan to host a taco night for six friends.", "Taco night for six"),
        (False, 4, "Plan 4 tasks to study for an accessibility design certificate.", "Accessibility cert study"),
        (False, 5, "Draft a 5-task plan to clear out and organize the basement.", "Basement cleanup plan"),
        (False, 6, "Build a 6-task plan to produce my first podcast episode.", "First podcast episode"),
        (False, 3, "Make a 3-task plan to tune up my bicycle for summer.", "Summer bike tune-up"),
        (False, 4, "Create a 4-task plan to build my photography portfolio site.", "Photo portfolio site"),
        (False, 5, "Plan 5 tasks for a calm apartment move next month.", "Calm apartment move"),
        (False, 3, "Build a 3-task plan to start a balcony herb garden.", "Balcony herb garden"),
    ]
    priorities_cycle = ("high", "medium", "low", "medium", "low", "low")
    emojis_cycle = ("🧭", "📦", "📝", "🛠️", "✨", "🎯")
    for i, (is_es, n_tasks, prompt, plan_t) in enumerate(plan_topics, 1):
        dt = datetime(2026, 9, 10) + timedelta(days=i)
        ct_line, _, _ = _ct(dt.year, dt.month, dt.day, 11, 0, "-06:00" if is_es else "-05:00")
        lang = "es-MX" if is_es else "en-US"
        dev = "Spanish" if is_es else "English"
        tasks_list = []
        for k in range(n_tasks):
            prio = "low" if k == n_tasks - 1 else priorities_cycle[k]
            tasks_list.append({
                "title": f"Paso {k + 1}: {plan_t}" if is_es else f"Step {k + 1}: {plan_t}",
                "emoji": emojis_cycle[k],
                "priority": prio,
                "durationMinutes": 20 + k * 10,
                "subtasks": (
                    [f"Preparar detalle {k + 1}A", f"Ejecutar bloque {k + 1}B"]
                    if is_es
                    else [f"Prep detail {k + 1}A", f"Complete block {k + 1}B"]
                ),
            })
        reply = (
            f"Armé tu plan {plan_t} con {n_tasks} tareas listas para confirmar con un toque."
            if is_es
            else f"I built your {plan_t} plan with {n_tasks} tasks ready for 1-tap confirmation."
        )
        rows.append(_wrap(
            f"V42-PLN-{i:03d}", "train", f"action_plan_{n_tasks}t_low", lang, dev, "strategist", ct_line,
            [
                {"role": "user", "content": prompt},
                _tc(f"c_pl_{i}", "create_action_plan", {"planTitle": plan_t, "tasksJSON": json.dumps(tasks_list, ensure_ascii=False)}),
                _tr(f"c_pl_{i}", "create_action_plan", {"status": "plan_preview_ready", "planTitle": plan_t, "taskCount": n_tasks}),
                {"role": "assistant", "content": reply},
            ],
        ))

    # 4. Canonical tool_error_recovery (12 rows: 6 ES, 6 EN)
    err_cases = [
        (True, "Revisa si va a llover en Oaxaca hoy.", "get_weather", {"location": "Oaxaca"}, "WeatherKit service timed out.", "No pude consultar el pronóstico de Oaxaca porque el servicio de clima no respondió. Intenta de nuevo en un momento."),
        (True, "Muéstrame mis eventos de calendario de hoy.", "list_calendar_events", {"provider": "all"}, "Calendar permission denied by user.", "No tengo permiso para leer tu calendario en este momento. Activa el acceso en Ajustes si quieres que lo consulte."),
        (True, "Lee mis listas activas para reorganizarlas.", "get_workspace_snapshot", {"scope": "active"}, "Workspace store temporarily locked.", "No pude leer tu espacio de trabajo porque la base local está temporalmente bloqueada. Probemos de nuevo en unos segundos."),
        (True, "¿Qué tareas tengo hoy en Livii?", "list_today_tasks", {}, "Local task database unavailable.", "No pude cargar tus tareas de hoy porque la base local no respondió. Vuelve a intentarlo en un momento."),
        (True, "Crea una tarea para pagar el agua.", "create_task", {"title": "Pagar el agua", "emoji": "💧", "colorHex": "#C7E2F0", "durationMinutes": 15}, "Disk quota exceeded while saving task.", "No se pudo guardar la tarea Pagar el agua por falta de espacio local. Libera un poco de almacenamiento e intenta otra vez."),
        (True, "Agrega pasos a la tarea 77777777-1111-4222-8333-000000000099: abrir app, pagar.", "add_subtasks_to_task", {"taskId": "77777777-1111-4222-8333-000000000099", "steps": ["Abrir app", "Pagar"]}, "Task UUID not found.", "No encontré una tarea con ese identificador, así que no se agregaron subtareas. Verifica el ID o dime el nombre de la tarea."),
        (False, "Check if it will rain in Denver today.", "get_weather", {"location": "Denver"}, "WeatherKit service timed out.", "I could not fetch the Denver forecast because the weather service timed out. Please try again shortly."),
        (False, "Show my calendar events for today.", "list_calendar_events", {"provider": "all"}, "Calendar permission denied by user.", "I do not have permission to read your calendar right now. Enable calendar access in Settings if you want me to check it."),
        (False, "Load my active lists so we can tidy them.", "get_workspace_snapshot", {"scope": "active"}, "Workspace store temporarily locked.", "I could not load your workspace because the local store is temporarily locked. Let us retry in a moment."),
        (False, "What tasks do I have today in Livii?", "list_today_tasks", {}, "Local task database unavailable.", "I could not read today's tasks because the local database is unavailable right now. Please try again in a moment."),
        (False, "Create a task to pay the water bill.", "create_task", {"title": "Pay water bill", "emoji": "💧", "colorHex": "#C7E2F0", "durationMinutes": 15}, "Disk quota exceeded while saving task.", "I could not save the task Pay water bill because local storage is full. Free up a bit of space and try again."),
        (False, "Add steps to task 77777777-1111-4222-8333-000000000088: open app, pay.", "add_subtasks_to_task", {"taskId": "77777777-1111-4222-8333-000000000088", "steps": ["Open app", "Pay"]}, "Task UUID not found.", "I could not find a task with that ID, so no subtasks were added. Double-check the ID or share the task title."),
    ]
    for i, (is_es, prompt, tool_n, targs, emsg, reply) in enumerate(err_cases, 1):
        dt = datetime(2026, 10, 1) + timedelta(days=i)
        ct_line, d_s, _ = _ct(dt.year, dt.month, dt.day, 15, 0, "-06:00" if is_es else "-05:00")
        lang = "es-MX" if is_es else "en-US"
        dev = "Spanish" if is_es else "English"
        if tool_n in ("list_today_tasks", "list_calendar_events", "get_weather"):
            targs = {**targs, "startISO": f"{d_s}T00:00:00{'-06:00' if is_es else '-05:00'}", "endISO": f"{d_s}T23:59:59{'-06:00' if is_es else '-05:00'}"}
        rows.append(_wrap(
            f"V42-ERR-{i:03d}", "train", "canonical_error_recovery", lang, dev, "companion", ct_line,
            [
                {"role": "user", "content": prompt},
                _tc(f"c_er_{i}", tool_n, targs),
                _tr(f"c_er_{i}", tool_n, {"error": emsg}),
                {"role": "assistant", "content": reply},
            ],
        ))

    return rows


def build_valid_and_ood_expansion() -> list[dict[str, Any]]:
    """40 valid + 50 test_ood rows in disjoint novel domains with unique non-templated prompts."""
    rows: list[dict[str, Any]] = []

    valid_domains = [
        ("apiario de abejas", "honeybee apiary", "Cuautla", "Asheville"),
        ("taller de laudería", "violin luthier bench", "Paracho", "Cremona"),
        ("panadería de masa madre", "sourdough bakehouse", "Cholula", "Burlington"),
        ("club de astronomía", "astronomy observatory", "Ensenada", "Flagstaff"),
        ("vivero de bonsái", "bonsai nursery", "Xalapa", "Eugene"),
        ("encuadernación artesanal", "archival bookbinding", "Guanajuato", "Providence"),
        ("cerámica de alta temperatura", "stoneware kiln studio", "Tlaquepaque", "Santa Fe"),
        ("centro de buceo", "scuba dive locker", "Cozumel", "Key Largo"),
        ("estación de radioaficionados", "ham radio shack", "Mazatlán", "Duluth"),
        ("taller de vidrio soplado", "glassblowing furnace", "Tonalá", "Tacoma"),
    ]
    ood_domains = [
        ("salidas de micología", "woodland mycology foray", "Valle de Bravo", "Olympia"),
        ("relojería mecánica", "mechanical horology bench", "Zacatecas", "Lancaster"),
        ("invernadero hidropónico", "hydroponic glasshouse", "Texcoco", "Ithaca"),
        ("talabartería en cuero", "saddle leather workshop", "Pinos", "Bozeman"),
        ("acuarela botánica", "botanical illustration desk", "San Cristóbal", "Charlottesville"),
        ("restauración de plumas fuente", "vintage nib restoration", "Pátzcuaro", "Ann Arbor"),
        ("galería de origami modular", "origami exhibition hall", "Campeche", "Cambridge"),
        ("tostadora de micro-lotes", "micro-lot coffee roaster", "Coatepec", "Oakland"),
        ("cuadros de bicicleta en acero", "steel bicycle framebuilding", "Durango", "Bend"),
        ("aparejo de velero", "coastal yacht rigging", "La Paz", "Newport"),
    ]

    val_plan_es = [
        "Necesito tres pasos claros para organizar mi jornada en el {dom}.",
        "¿Puedes armar una ruta breve de 3 tareas para avanzar en {dom}?",
        "Estructura un esquema con tres entregables concretos para {dom}.",
        "Propón tres bloques accionables para poner al día mi {dom}.",
        "Quiero un plan compacto de tres tareas dedicado a {dom}.",
    ]
    val_plan_en = [
        "Map out three concrete milestones for my {dom} project.",
        "Sketch a compact 3-task workflow to move {dom} forward.",
        "Put together three actionable blocks for getting {dom} ready.",
        "Outline a quick three-step schedule covering {dom}.",
        "Draft three focused deliverables to wrap up {dom}.",
    ]
    ood_plan_es = [
        "Ayúdame a dividir {dom} en tres actividades ordenadas por prioridad.",
        "Genera una hoja de ruta de 3 tareas enfocada en {dom}.",
        "Prepara tres tareas distintas con subtareas para mi avance en {dom}.",
        "Desglosa {dom} en tres metas prácticas que pueda confirmar hoy.",
        "Organiza una secuencia de tres tareas para sacar adelante {dom}.",
    ]
    ood_plan_en = [
        "Break {dom} into three prioritized workstreams I can approve.",
        "Build a 3-item roadmap covering the essentials of {dom}.",
        "Split my upcoming {dom} work into three clear tasks with steps.",
        "Give me a three-task blueprint tailored to {dom}.",
        "Assemble three distinct tasks to execute {dom} smoothly.",
    ]

    val_ws_es = [
        "Une en una sola ficha las tareas duplicadas que tengo para {dom}.",
        "Transforma el chequeo recurrente de {dom} en rutina con pasos.",
        "Coloca la segunda actividad de {dom} al inicio antes de la primera.",
        "Cambia el título de mi carpeta {dom} a Registro Maestro y anclala.",
        "Quita la lista obsoleta de {dom} mandando sus elementos a la activa.",
    ]
    val_ws_en = [
        "Combine the two overlapping inventory entries under {dom}.",
        "Turn the recurring {dom} inspection into a repeatable routine.",
        "Move the second {dom} item ahead of the first one in order.",
        "Retitle my {dom} folder to Master Log and pin it.",
        "Drop the retired {dom} list after shifting its tasks to the active one.",
    ]
    ood_ws_es = [
        "Consolida los dos pendientes repetidos sobre {dom} en un único registro.",
        "Haz una rutina fija a partir de la verificación periódica de {dom}.",
        "Invierte la prioridad de mis dos tareas de {dom} subiendo la segunda.",
        "Ponle por nombre Bitácora Central a la lista de {dom} y déjala fija.",
        "Borra la sección vieja de {dom} transfiriendo lo pendiente a la principal.",
    ]
    ood_ws_en = [
        "Fold both duplicate {dom} stock tasks into a single unified entry.",
        "Promote my periodic {dom} maintenance task into a structured routine.",
        "Swap the sequence of my {dom} items so the second sits first.",
        "Rename the primary {dom} list to Central Notebook and pin it up top.",
        "Remove the legacy {dom} list while relocating its entries to the main folder.",
    ]

    val_cal_es = [
        "Verifica disponibilidad y condiciones del cielo en {city} antes de apartar {dom} hoy de 16:00 a 17:15.",
        "Quiero reservar {dom} esta tarde (16:00–17:15) si no llueve en {city} y tengo hueco.",
        "Confirma que {city} tenga buen tiempo y mi agenda esté despejada para fijar {dom} de 16:00 a 17:15.",
        "Checa si puedo acomodar {dom} hoy de 16:00 a 17:15 considerando clima en {city} y mis compromisos.",
        "Aparta de 16:00 a 17:15 para {dom} siempre que {city} esté despejado y no exista traslape.",
    ]
    val_cal_en = [
        "Verify open availability and skies in {city} before booking {dom} today from 16:00 to 17:15.",
        "I want to reserve 16:00–17:15 for {dom} provided {city} stays dry and my day is open.",
        "Confirm {city} has fair conditions and no schedule clashes, then queue {dom} at 16:00–17:15.",
        "See whether {dom} fits today from 16:00 to 17:15 factoring in {city} weather and my obligations.",
        "Block 16:00 to 17:15 for {dom} as long as {city} forecasts clear skies and nothing overlaps.",
    ]
    ood_cal_es = [
        "Evalúa si hay espacio libre y clima favorable en {city} para agendar {dom} de 16:00 a 17:15.",
        "Programa {dom} hoy entre las cuatro y cinco quince si el pronóstico en {city} acompaña y no hay cruces.",
        "Antes de crear el bloque de {dom} (16:00 a 17:15), valida mis pendientes, juntas y el tiempo en {city}.",
        "Reserva una sesión de {dom} de 16:00 a 17:15 solo si mi horario está libre y {city} no espera tormenta.",
        "Acomoda {dom} esta tarde de 16:00 a 17:15 revisando primero huecos libres y pronóstico de {city}.",
    ]
    ood_cal_en = [
        "Check for an open slot and favorable skies in {city} to lock in {dom} from 16:00 to 17:15.",
        "Put {dom} on the books from four to five fifteen if {city} weather holds and my agenda is clear.",
        "Before adding {dom} at 16:00–17:15, validate my local tasks, calendar meetings, and {city} forecast.",
        "Set up a {dom} block from 16:00 to 17:15 only if I have zero conflicts and {city} looks calm.",
        "Fit {dom} into 16:00–17:15 this afternoon after confirming free time and {city} outdoor conditions.",
    ]

    val_con_es = [
        "Consulta únicamente mi calendario para ver citas de {dom} hoy.",
        "Muéstrame solo los eventos agendados hoy vinculados a {dom}.",
        "Revisa exclusivamente el calendario buscando bloques de {dom} esta jornada.",
        "¿Qué compromisos de calendario aparecen hoy sobre {dom}?",
        "Dame nada más la lista de eventos de calendario hoy para {dom}.",
    ]
    val_con_en = [
        "Look at my calendar alone for any {dom} bookings today.",
        "Show strictly the scheduled calendar meetings tied to {dom} today.",
        "Inspect only my synced calendars for {dom} appointments right now.",
        "Which calendar entries are logged today for {dom}?",
        "Pull up just today's calendar events touching {dom}.",
    ]
    ood_con_es = [
        "Sin abrir tareas ni pronóstico, dime qué juntas de {dom} figuran hoy en mi calendario.",
        "Haz una lectura directa del calendario para ubicar citas de {dom} en el día de hoy.",
        "Búscame únicamente en los calendarios sincronizados cualquier bloque de {dom} hoy.",
        "Necesito ver solo las reservas de calendario que correspondan a {dom} hoy.",
        "Revisa el calendario nada más para confirmar si hay evento de {dom} hoy.",
    ]
    ood_con_en = [
        "Skip tasks and forecast—tell me which {dom} meetings sit on my calendar today.",
        "Run a calendar-only check to spot any {dom} sessions scheduled today.",
        "Search strictly across my synced calendars for a {dom} booking today.",
        "I only need to see calendar holds associated with {dom} for today.",
        "Check my calendar by itself to verify whether {dom} is scheduled today.",
    ]

    ood_lnk_es = [
        "Enlaza el pendiente de {dom} con el bloque de entrega que figura hoy.",
        "Asocia mi tarea activa de {dom} al compromiso de entrega de esta tarde.",
        "Conecta la ficha de {dom} con la cita de recepción en mi calendario.",
        "Vincula el preparativo de {dom} con el evento correspondiente de hoy.",
        "Liga mi pendiente sobre {dom} al bloque programado de entrega.",
    ]
    ood_lnk_en = [
        "Pair my active {dom} prep task with today's handoff event.",
        "Attach the {dom} checklist item to this afternoon's delivery hold.",
        "Connect my {dom} work item with the scheduled pickup appointment.",
        "Tie the {dom} task directly to today's calendar delivery block.",
        "Link the {dom} preparation entry to its matching calendar event today.",
    ]

    def _emit(domains: list[tuple[str, str, str, str]], split: str, prefix: str, is_ood: bool) -> None:
        base_month = 12 if is_ood else 11
        plan_es = ood_plan_es if is_ood else val_plan_es
        plan_en = ood_plan_en if is_ood else val_plan_en
        ws_es = ood_ws_es if is_ood else val_ws_es
        ws_en = ood_ws_en if is_ood else val_ws_en
        cal_es = ood_cal_es if is_ood else val_cal_es
        cal_en = ood_cal_en if is_ood else val_cal_en
        con_es = ood_con_es if is_ood else val_con_es
        con_en = ood_con_en if is_ood else val_con_en

        for i, (dom_es, dom_en, city_es, city_en) in enumerate(domains, 1):
            dt = datetime(2026, base_month, min(28, i * 2))
            is_es = (i % 2 == 1)
            k_idx = (i - 1) // 2
            tz = "-06:00" if is_es else "-05:00"
            ct_line, d_s, ct_iso = _ct(dt.year, dt.month, dt.day, 9, 15, tz)
            lang = "es-MX" if is_es else "en-US"
            dev = "Spanish" if is_es else "English"
            dom = dom_es if is_es else dom_en

            # 1. Nested create_action_plan
            tasks_j = [
                {"title": f"Inspección inicial: {dom}" if is_es else f"Initial inspection: {dom}", "emoji": "🔍", "priority": "high", "durationMinutes": 35, "subtasks": ["Revisar bitácora" if is_es else "Check logbook", "Separar herramientas" if is_es else "Stage instruments"]},
                {"title": f"Calibración de lote: {dom}" if is_es else f"Batch calibration: {dom}", "emoji": "⚙️", "priority": "medium", "durationMinutes": 45, "subtasks": ["Medir tolerancias" if is_es else "Measure tolerances", "Registrar lecturas" if is_es else "Record readings"]},
                {"title": f"Etiquetado final: {dom}" if is_es else f"Final labeling: {dom}", "emoji": "🏷️", "priority": "low", "durationMinutes": 20, "subtasks": ["Imprimir rótulos" if is_es else "Print tags", "Archivar muestras" if is_es else "Archive samples"]},
            ]
            u1 = (plan_es[k_idx] if is_es else plan_en[k_idx]).format(dom=dom)
            pt1 = f"Plan {dom}" if is_es else f"{dom.title()} Plan"
            rows.append(_wrap(
                f"{prefix}-PLN-{i:02d}", split, "ood_nested_action_plan", lang, dev, "strategist", ct_line,
                [
                    {"role": "user", "content": u1},
                    _tc(f"c_{prefix}_p_{i}", "create_action_plan", {"planTitle": pt1, "tasksJSON": json.dumps(tasks_j, ensure_ascii=False)}),
                    _tr(f"c_{prefix}_p_{i}", "create_action_plan", {"status": "plan_preview_ready", "planTitle": pt1, "taskCount": 3}),
                    {"role": "assistant", "content": f"Tu plan de 3 tareas para {dom} está listo para confirmar con un toque." if is_es else f"Your 3-task plan for {dom} is ready for 1-tap confirmation."},
                ],
            ))

            # 2. Nested propose_workspace_changes (rare_ws_ops, flipped language)
            is_es2 = not is_es
            tz2 = "-06:00" if is_es2 else "-05:00"
            ct_line2, d_s2, _ = _ct(dt.year, dt.month, dt.day, 10, 30, tz2)
            lang2 = "es-MX" if is_es2 else "en-US"
            dev2 = "Spanish" if is_es2 else "English"
            dom2 = dom_es if is_es2 else dom_en
            rare_ops_cycle = [
                [{"op": "merge_tasks", "ref": "T1", "secondaryRefs": ["T2"], "title": f"Inventario {dom2}" if is_es2 else f"{dom2.title()} inventory"}],
                [{"op": "convert_to_routine", "ref": "T1", "title": f"Rutina {dom2}" if is_es2 else f"{dom2.title()} routine", "steps": ["Revisar equipo" if is_es2 else "Inspect gear", "Registrar estado" if is_es2 else "Log status"]}],
                [{"op": "reorder_tasks", "secondaryRefs": ["T2", "T1"]}],
                [{"op": "update_list", "ref": "L1", "name": f"Bitácora {dom2}" if is_es2 else f"{dom2.title()} Log", "isPinned": True}],
                [{"op": "delete_list", "ref": "L2", "targetListRef": "L1"}],
            ]
            op_idx = (i - 1) % 5
            ops_ws = rare_ops_cycle[op_idx]
            u2 = (ws_es[op_idx] if is_es2 else ws_en[op_idx]).format(dom=dom2)
            pt2 = f"Ajuste {dom2}" if is_es2 else f"Update {dom2}"
            rows.append(_wrap(
                f"{prefix}-RWS-{i:02d}", split, f"ood_nested_ws_{ops_ws[0]['op']}", lang2, dev2, "companion", ct_line2,
                [
                    {"role": "user", "content": u2},
                    _tc(f"c_{prefix}_w1_{i}", "get_workspace_snapshot", {"scope": "all"}),
                    _tr(f"c_{prefix}_w1_{i}", "get_workspace_snapshot", {"listCount": 2, "lists": [{"ref": "L1", "name": dom2}, {"ref": "L2", "name": "Archivo" if is_es2 else "Archive"}], "taskCount": 2, "tasks": [{"ref": "T1", "title": f"Insumos {dom2}" if is_es2 else f"Supplies {dom2}", "listRef": "L1", "durationMinutes": 30, "sectionRaw": "day", "isCompleted": False}, {"ref": "T2", "title": f"Conteo {dom2}" if is_es2 else f"Count {dom2}", "listRef": "L2", "durationMinutes": 20, "sectionRaw": "anytime", "isCompleted": False}]}),
                    _tc(f"c_{prefix}_w2_{i}", "propose_workspace_changes", {"planTitle": pt2, "operations_json": json.dumps(ops_ws, ensure_ascii=False)}),
                    _tr(f"c_{prefix}_w2_{i}", "propose_workspace_changes", {"status": "changes_preview_ready", "planTitle": pt2, "operationCount": 1, "summary": pt2}),
                    {"role": "assistant", "content": f"Dejé listo el ajuste en {dom2} para confirmar con un toque." if is_es2 else f"Queued the workspace change for {dom2} for 1-tap confirmation."},
                ],
            ))

            # 3. Canonical multi-read + propose_calendar_changes
            city = city_es if is_es else city_en
            u3 = (cal_es[k_idx] if is_es else cal_en[k_idx]).format(dom=dom, city=city)
            ops_cal = [{"op": "create_event", "title": f"Sesión {dom}" if is_es else f"{dom.title()} session", "startISO": f"{d_s}T16:00:00{tz}", "endISO": f"{d_s}T17:15:00{tz}", "location": city}]
            rows.append(_wrap(
                f"{prefix}-CAL-{i:02d}", split, "ood_canonical_multi_read_cal", lang, dev, "companion", ct_line,
                [
                    {"role": "user", "content": u3},
                    _tc(f"c_{prefix}_c1_{i}", "list_today_tasks", {"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}"}),
                    _tr(f"c_{prefix}_c1_{i}", "list_today_tasks", {"date": d_s, "currentTimeISO": ct_iso, "taskCount": 1, "tasks": [{"ref": "T1", "title": "Revisar bitácora" if is_es else "Review logbook", "scheduledStartISO": f"{d_s}T10:00:00{tz}", "durationMinutes": 30, "sectionRaw": "morning", "isCompleted": False}]}),
                    _tc(f"c_{prefix}_c2_{i}", "list_calendar_events", {"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}", "provider": "all"}),
                    _tr(f"c_{prefix}_c2_{i}", "list_calendar_events", {"calendars": _cal_meta("Personal", "apple"), "eventCount": 0, "events": []}),
                    _tc(f"c_{prefix}_c3_{i}", "get_weather", {"location": city, "startISO": f"{d_s}T16:00:00{tz}", "endISO": f"{d_s}T17:15:00{tz}"}),
                    _tr(f"c_{prefix}_c3_{i}", "get_weather", {"location": city, "alerts": [], "hourly": [{"timeISO": f"{d_s}T16:00:00{tz}", "tempC": 21, "precipChance": 5, "condition": "Clear"}]}),
                    _tc(f"c_{prefix}_c4_{i}", "propose_calendar_changes", {"planTitle": ops_cal[0]["title"], "operations_json": json.dumps(ops_cal, ensure_ascii=False)}),
                    _tr(f"c_{prefix}_c4_{i}", "propose_calendar_changes", {"status": "changes_preview_ready", "planTitle": ops_cal[0]["title"], "operationCount": 1, "summary": ops_cal[0]["title"]}),
                    {"role": "assistant", "content": f"El tiempo en {city} está despejado y tienes libre; preparé el evento en tu calendario Personal para confirmar." if is_es else f"Weather in {city} is clear and the slot is open; queued on your Personal calendar for confirmation."},
                ],
            ))

            # 4. Contrastive single-tool + cross-language
            u4 = (con_es[k_idx] if is_es2 else con_en[k_idx]).format(dom=dom2)
            rows.append(_wrap(
                f"{prefix}-CON-{i:02d}", split, "ood_contrastive_cal_only", lang2, "English" if is_es2 else "Spanish", "companion", ct_line2,
                [
                    {"role": "user", "content": u4},
                    _tc(f"c_{prefix}_s_{i}", "list_calendar_events", {"startISO": f"{d_s2}T00:00:00{tz2}", "endISO": f"{d_s2}T23:59:59{tz2}", "provider": "all"}),
                    _tr(f"c_{prefix}_s_{i}", "list_calendar_events", {"calendars": _cal_meta("Personal", "google"), "eventCount": 1, "events": [{"ref": "EV1", "calendarRef": "CAL1", "title": f"Entrega {dom2}" if is_es2 else f"{dom2.title()} handoff", "startISO": f"{d_s2}T13:00:00{tz2}", "endISO": f"{d_s2}T13:45:00{tz2}"}]}),
                    {"role": "assistant", "content": f"Solo aparece Entrega {dom2} de 1:00 PM a 1:45 PM." if is_es2 else f"Only {dom2.title()} handoff shows up today from 1:00 PM to 1:45 PM."},
                ],
            ))

            # 5. Extra nested calendar link_task for test_ood (+10 -> 50 total test_ood)
            if is_ood:
                u5 = (ood_lnk_es[k_idx] if is_es else ood_lnk_en[k_idx]).format(dom=dom)
                ops_lk = [{"op": "link_task", "taskRef": "T1", "eventRef": "EV1", "calendarRef": "CAL1"}]
                rows.append(_wrap(
                    f"{prefix}-LNK-{i:02d}", split, "ood_nested_cal_link_task", lang, dev, "companion", ct_line,
                    [
                        {"role": "user", "content": u5},
                        _tc(f"c_{prefix}_l1_{i}", "get_workspace_snapshot", {"scope": "active"}),
                        _tr(f"c_{prefix}_l1_{i}", "get_workspace_snapshot", {"listCount": 1, "lists": [{"ref": "L1", "name": dom}], "taskCount": 1, "tasks": [{"ref": "T1", "title": f"Preparar {dom}" if is_es else f"Prep {dom}", "listRef": "L1", "durationMinutes": 30, "sectionRaw": "day", "isCompleted": False}]}),
                        _tc(f"c_{prefix}_l2_{i}", "list_calendar_events", {"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}", "provider": "all"}),
                        _tr(f"c_{prefix}_l2_{i}", "list_calendar_events", {"calendars": _cal_meta("Personal", "google"), "eventCount": 1, "events": [{"ref": "EV1", "calendarRef": "CAL1", "title": f"Entrega {dom}" if is_es else f"{dom.title()} delivery", "startISO": f"{d_s}T15:00:00{tz}", "endISO": f"{d_s}T15:30:00{tz}"}]}),
                        _tc(f"c_{prefix}_l3_{i}", "propose_calendar_changes", {"planTitle": f"Vincular {dom}" if is_es else f"Link {dom}", "operations_json": json.dumps(ops_lk, ensure_ascii=False)}),
                        _tr(f"c_{prefix}_l3_{i}", "propose_calendar_changes", {"status": "changes_preview_ready", "planTitle": f"Vincular {dom}" if is_es else f"Link {dom}", "operationCount": 1, "summary": "Link task"}),
                        {"role": "assistant", "content": f"Listo el vínculo entre tu tarea y el evento de {dom} para confirmar." if is_es else f"Queued the link between your task and the {dom} event for confirmation."},
                    ],
                ))

    _emit(valid_domains, "valid", "V42-VAL", is_ood=False)
    _emit(ood_domains, "test_ood", "V42-OOD", is_ood=True)
    return rows


def main() -> int:
    out_dir = REPO / "generated/v4_2/sources"
    out_dir.mkdir(parents=True, exist_ok=True)

    batches = {
        "v42_contrastive_pairs_train.jsonl": build_contrastive_pairs(),
        "v42_calendar_nested_mastery_train.jsonl": build_calendar_nested_mastery(),
        "v42_direct_tasks_and_rare_ws_train.jsonl": build_direct_tasks_and_rare_ws(),
        "v42_crosslang_notool_plans_errors_train.jsonl": build_crosslang_notool_plans_errors(),
        "v42_valid_and_ood_expansion.jsonl": build_valid_and_ood_expansion(),
    }

    total = 0
    for fname, rows in batches.items():
        fp = out_dir / fname
        with fp.open("w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"WROTE {fp.relative_to(REPO)}: {len(rows)} rows")
        total += len(rows)
    print(f"TOTAL v4.2 targeted expansion rows: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
