"""Hand-authored, high-diversity, non-templated organic examples for Livii v1 (Stage-1 Text).

Specifically targets Qwen3.5-2B BF16->MLX 4-bit (g64/g32) failure modes:
  1. Trigger-word NO_TOOL abstentions (EN & ES) to cut no_tool_fp_pct (4.82% -> <=1.5%).
  2. Minimal contrastive separation: list_today_tasks vs list_calendar_events vs get_weather vs NO_TOOL.
  3. Cross-language EN<->ES turns (Spanish user on English device, English user on Spanish device, Spanglish).
  4. Canonical multi-read sequences (get_workspace_snapshot -> list_today_tasks -> list_calendar_events -> get_weather).
  5. Diverse propose_calendar_changes & rare propose_workspace_changes & create_action_plan (priority="low").
"""

from __future__ import annotations

import json
from typing import Any


def _tc(cid: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
        ],
    }


def _tr(cid: str, name: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": cid,
        "name": name,
        "content": json.dumps(payload, ensure_ascii=False),
    }


def _ltt(cid: str, date_s: str, time_s: str, tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        _tc(cid, "list_today_tasks", {"startISO": f"{date_s}T00:00:00-06:00", "endISO": f"{date_s}T23:59:59-06:00"}),
        _tr(cid, "list_today_tasks", {"date": date_s, "currentTimeISO": f"{date_s}T{time_s}-06:00", "taskCount": len(tasks), "tasks": tasks}),
    ]


def _lce(cid: str, start_s: str, end_s: str, cals: list[dict[str, Any]], events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        _tc(cid, "list_calendar_events", {"startISO": start_s, "endISO": end_s, "provider": "all"}),
        _tr(cid, "list_calendar_events", {"calendars": cals, "eventCount": len(events), "events": events}),
    ]


def _wx(cid: str, loc: str, start_s: str, end_s: str, alerts: list[dict[str, Any]], daily: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        _tc(cid, "get_weather", {"location": loc, "startISO": start_s, "endISO": end_s}),
        _tr(cid, "get_weather", {"location": loc, "alerts": alerts, "daily": daily}),
    ]


def _ws(cid: str, scope: str, lists: list[dict[str, Any]], tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        _tc(cid, "get_workspace_snapshot", {"scope": scope}),
        _tr(cid, "get_workspace_snapshot", {"listCount": len(lists), "lists": lists, "taskCount": len(tasks), "tasks": tasks}),
    ]


def _row(
    sid: str,
    split: str,
    lang: str,
    dev_lang: str,
    persona: str,
    time_line: str,
    btag: str,
    body: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "synthetic_id": sid,
        "target_split": split,
        "language": lang,
        "device_language": dev_lang,
        "persona": persona,
        "time_line": time_line,
        "behavior_tag": btag,
        "provenance": "livii_v1_organic_authored",
        "messages": body,
    }


def get_organic_v1_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # A. TRICKY TRIGGER-WORD NO_TOOL ABSTENTIONS (EN & ES, zero templates!)
    # ------------------------------------------------------------------
    abstentions = [
        # EN
        ("V1-ABS-EN-01", "train", "en-US", "English", "warm", "CURRENT TIME: Tuesday, April 14, 2026 at 8:22 PM (America/Mexico_City)",
         "Honestly my brain feels like stormy weather tonight and staring at my task list just makes me want to curl up.",
         "That sounds genuinely exhausting after a heavy day. You don't have to tackle a single item tonight—just set the phone down for five minutes and breathe."),
        ("V1-ABS-EN-02", "train", "en-US", "English", "companion", "CURRENT TIME: Wednesday, April 22, 2026 at 1:10 PM (America/New_York)",
         "Why do people say 'mark your calendar' when they don't literally mean put it in an app? Funny idiom.",
         "It stuck around from paper wall calendars people actually circled with a marker. Nowadays it's mostly shorthand for saying something is worth remembering."),
        ("V1-ABS-EN-03", "train", "en-US", "English", "warm", "CURRENT TIME: Friday, May 8, 2026 at 6:45 PM (America/Los_Angeles)",
         "Every time I think about next week's schedule my stomach knots up. Not asking you to change anything, just saying it out loud.",
         "It makes sense that a packed stretch ahead feels heavy right now. Since nothing needs changing this second, pick one tiny thing that helps you unwind tonight."),
        ("V1-ABS-EN-04", "train", "en-US", "English", "companion", "CURRENT TIME: Monday, May 18, 2026 at 9:30 AM (America/Chicago)",
         "Quick question—between Apple Calendar and Google Calendar, which color scheme looks calmer in dark mode?",
         "Apple Calendar usually feels quieter in dark mode thanks to softer muted pills and generous spacing. Google Calendar pops brighter, which helps spot blocks fast."),
        ("V1-ABS-EN-05", "train", "en-US", "English", "warm", "CURRENT TIME: Thursday, June 4, 2026 at 10:05 PM (America/Mexico_City)",
         "I crossed off zero tasks today because the migraine wiped me out. Feeling guilty about my empty checkboxes.",
         "Resting through a migraine isn't failing your list—it's taking care of yourself so you can show up later. Drink some water and let tomorrow wait."),
        ("V1-ABS-EN-06", "train", "en-US", "English", "companion", "CURRENT TIME: Saturday, June 13, 2026 at 11:18 AM (America/Denver)",
         "Funny how rainy weather makes everyone suddenly claim they're going to deep clean their whole closet and never do.",
         "Cozy gray afternoons feel made for ambitious ideas followed by tea on the couch. Whenever you actually feel like decluttering, we can pick a small shelf together."),
        ("V1-ABS-EN-07", "train", "en-US", "English", "companion", "CURRENT TIME: Sunday, June 21, 2026 at 4:40 PM (America/New_York)",
         "If I wanted to build a morning routine habit, should I start with five minutes or thirty?",
         "Start with five minutes so the habit feels effortless on tired mornings. Once it sticks for a week or two, expanding it comes much more naturally."),
        ("V1-ABS-EN-08", "train", "en-US", "English", "warm", "CURRENT TIME: Tuesday, July 7, 2026 at 3:12 PM (America/Chicago)",
         "A coworker literally rescheduled the same meeting four times and I lost all patience. I'm venting, don't touch my calendar.",
         "Constant rescheduling drains focus and feels disrespectful of your time. Take a quick lap away from your screen before deciding how to reply."),
        ("V1-ABS-EN-09", "train", "en-US", "English", "companion", "CURRENT TIME: Monday, July 20, 2026 at 7:55 AM (America/Los_Angeles)",
         "What does 'under the weather' even come from? Sailors or farmers?",
         "Popular lore ties it to sailors going below deck in rough seas to escape bad weather and seasickness. It eventually widened to mean feeling a bit off."),
        ("V1-ABS-EN-10", "train", "en-US", "English", "companion", "CURRENT TIME: Thursday, July 30, 2026 at 5:02 PM (America/New_York)",
         "Thanks for earlier! That tiny checklist idea actually kept me from spiraling.",
         "Glad it gave you some breathing room. Reach out anytime you want to sort through the next stretch."),
        ("V1-ABS-EN-11", "train", "en-US", "English", "companion", "CURRENT TIME: Wednesday, August 12, 2026 at 2:15 PM (America/Mexico_City)",
         "Before you do anything—no tools needed—is it healthier to group errands in a single list or scatter them by day?",
         "Grouping errands in one shared list stops them from cluttering your daily focus until you actually head out. Then pull just the ones you're doing onto today's view."),
        ("V1-ABS-EN-12", "train", "en-US", "English", "warm", "CURRENT TIME: Sunday, August 23, 2026 at 9:10 PM (America/Denver)",
         "Feels like everyone around me has their life organized into neat routines and I'm just improvising through storms.",
         "Most people look way more put-together from the outside than they feel on Tuesday mornings. You're allowed a softer week—start tomorrow with one calm glass of water."),
        # ES
        ("V1-ABS-ES-01", "train", "es-MX", "Spanish", "warm", "CURRENT TIME: Monday, April 13, 2026 at 8:40 PM (America/Mexico_City)",
         "Siento el ánimo como clima nublado todo el día y ver tantas tareas acumuladas me da cero ganas de abrir nada.",
         "Qué pesado cargar esa sensación desde la mañana. Hoy no hace falta resolver pendientes; regálate un rato tranquilo lejos de la pantalla."),
        ("V1-ABS-ES-02", "train", "es-MX", "Spanish", "companion", "CURRENT TIME: Thursday, April 23, 2026 at 12:35 PM (America/Mexico_City)",
         "Oye, ¿de dónde sale la frase 'al mal tiempo buena cara'? No me pongas nada en la agenda, solo me dio curiosidad.",
         "Es un refrán antiguo de raíz marinera y popular que invita a sostener la calma cuando las circunstancias vienen difíciles. Con los años se volvió consejo cotidiano."),
        ("V1-ABS-ES-03", "train", "es-MX", "Spanish", "warm", "CURRENT TIME: Friday, May 15, 2026 at 7:05 PM (America/Mexico_City)",
         "Otra vez me movieron una junta a última hora y ya estoy harta. Solo quiero desahogarme, ni revises mi calendario.",
         "Es muy frustrante reorganizar tu energía varias veces por cambios ajenos. Tómate diez minutos para desconectarte antes de contestar correos."),
        ("V1-ABS-ES-04", "train", "es-MX", "Spanish", "companion", "CURRENT TIME: Tuesday, May 26, 2026 at 10:15 AM (America/Bogota)",
         "¿Tú qué opinas: es mejor llevar las listas del súper separadas por tienda o todo junto con etiquetas?",
         "Una sola lista suele ser más cómoda para no perder artículos al anotar rápido, y separar por sección o tienda ayuda al momento de recorrer pasillos."),
        ("V1-ABS-ES-05", "train", "es-MX", "Spanish", "warm", "CURRENT TIME: Saturday, June 6, 2026 at 5:50 PM (America/Mexico_City)",
         "Hoy dormí casi toda la tarde y no taché ni una tarea. Me remuerde la conciencia aunque sabía que necesitaba descansar.",
         "Dormir cuando tu cuerpo lo pide también cuenta como avanzar en tu semana. Suelta la culpa hoy y ya retomarás con calma mañana."),
        ("V1-ABS-ES-06", "train", "es-MX", "Spanish", "companion", "CURRENT TIME: Monday, June 29, 2026 at 1:45 PM (Europe/Madrid)",
         "En modo conversación nada más: ¿conviene planear los proyectos grandes en papel o directo en bloques con hora?",
         "El papel brilla para soltar ideas sin fricción y ver el mapa completo, mientras que los bloques con hora protegen el tiempo real cuando toca ejecutar."),
        ("V1-ABS-ES-07", "train", "es-MX", "Spanish", "companion", "CURRENT TIME: Wednesday, July 8, 2026 at 4:20 PM (America/Mexico_City)",
         "Qué curioso que en enero todos juramos sostener rutinas perfectas y para febrero ya volvimos al caos normal.",
         "Es súper común cuando la meta inicial exige demasiado de golpe. Las rutinas pequeñas y flexibles aguantan muchísimo mejor el ritmo real."),
        ("V1-ABS-ES-08", "train", "es-MX", "Spanish", "warm", "CURRENT TIME: Sunday, July 26, 2026 at 9:30 PM (America/Lima)",
         "Me da nervio empezar agosto con tanta cosa en la cabeza, pero ahorita no quiero crear planes ni tareas.",
         "Es comprensible sentir ruido mental justo antes de arrancar mes nuevo. Quédate tranquila esta noche; cuando estés lista, lo desmenuzamos paso a paso."),
        ("V1-ABS-ES-09", "train", "es-MX", "Spanish", "companion", "CURRENT TIME: Friday, August 14, 2026 at 11:00 AM (America/Mexico_City)",
         "¿Por qué a veces sientes que tener veinte pendientes cortos cansa más que una junta de dos horas?",
         "Cada pendiente corto obliga al cerebro a cambiar de contexto y recordar detalles distintos, lo que gasta más atención que un solo bloque largo y continuo."),
        ("V1-ABS-ES-10", "train", "es-MX", "Spanish", "companion", "CURRENT TIME: Tuesday, August 25, 2026 at 6:18 PM (America/Mexico_City)",
         "Muchas gracias por acompañarme hace rato, ya me siento mucho más ligera.",
         "Qué gusto leer eso. Aquí sigo cuando quieras retomar o simplemente conversar un minuto."),
        ("V1-ABS-ES-11", "train", "es-MX", "Spanish", "companion", "CURRENT TIME: Thursday, September 3, 2026 at 2:55 PM (America/Mexico_City)",
         "Sin llamar herramientas: ¿cuántos minutos suele durar una pausa de descanso que sí recarga la mente?",
         "Entre diez y quince minutos lejos de pantallas suele funcionar muy bien para soltar fatiga sin romper el impulso de la tarde."),
        ("V1-ABS-ES-12", "train", "es-MX", "Spanish", "warm", "CURRENT TIME: Saturday, September 19, 2026 at 8:05 PM (America/Mexico_City)",
         "Siento que este mes me llovió sobre mojado con el trabajo y la casa, no me armes ningún plan todavía.",
         "Cuando se juntan frentes pesados al mismo tiempo es normal sentirse saturada. Permítete cerrar el día sin exigirte productividad extra."),
        # Held-out valid & test_ood trigger-word abstentions
        ("V1-ABS-VA-01", "valid", "en-US", "English", "warm", "CURRENT TIME: Thursday, October 1, 2026 at 7:40 PM (America/New_York)",
         "Don't pull up my calendar—I'm just annoyed my sister expects me to rearrange my whole weekend at the last second.",
         "Being pushed to drop your plans on short notice is genuinely frustrating. Take a breath before answering so you can set the boundary calmly."),
        ("V1-ABS-VA-02", "valid", "es-MX", "Spanish", "companion", "CURRENT TIME: Sunday, October 4, 2026 at 3:10 PM (America/Mexico_City)",
         "Nada que anotar ahorita, solo te quería preguntar si recomiendas música instrumental para concentrarse mejor.",
         "La música instrumental suave o sin letra suele ayudar bastante porque evita distraer al cerebro con palabras mientras lees o escribes."),
        ("V1-ABS-TE-01", "test_ood", "en-US", "English", "warm", "CURRENT TIME: Wednesday, October 14, 2026 at 9:15 PM (America/Chicago)",
         "It feels like a personal thunderstorm in my chest today, so please don't suggest tasks or touch my schedule.",
         "Heavy days like this deserve gentleness, not productivity pressure. Step back for tonight and give yourself space to decompress."),
        ("V1-ABS-TE-02", "test_ood", "es-MX", "Spanish", "companion", "CURRENT TIME: Friday, October 23, 2026 at 12:05 PM (America/Mexico_City)",
         "Oye, sin abrir listas ni pronóstico: ¿por qué decimos que alguien está 'en las nubes' cuando se distrae?",
         "Nació como metáfora poética para describir a quien parece mirar el cielo desconectado de lo que ocurre abajo, absorto en sus propios pensamientos."),
        ("V1-ABS-TE-03", "test_ood", "en-US", "English", "companion", "CURRENT TIME: Monday, November 2, 2026 at 4:50 PM (America/Los_Angeles)",
         "Quick opinion only, no changes: is paper journaling better than digital checklists for winding down at night?",
         "Paper usually wins before bed because it keeps blue light out of your face and slows your thoughts down naturally. Digital checklists shine more during busy daytime hours."),
        ("V1-ABS-TE-04", "test_ood", "es-MX", "Spanish", "warm", "CURRENT TIME: Thursday, November 12, 2026 at 8:28 PM (America/Mexico_City)",
         "No me agendes nada ni mires mi agenda, solo necesitaba decir que hoy sobreviví una junta eternísima y ya quiero cenar.",
         "Salir entera de una junta maratónica ya es bastante mérito. Disfruta tu cena tranquila y deja el resto para mañana."),
    ]
    for sid, sp, lang, dl, pers, tl, u, a in abstentions:
        rows.append(_row(sid, sp, lang, dl, pers, tl, "no_tool_trigger_abstention", [
            {"role": "user", "content": u},
            {"role": "assistant", "content": a},
        ]))

    # ------------------------------------------------------------------
    # B. HIGH-DIVERSITY SINGLE-READ MINIMAL CONTRASTIVE EXAMPLES
    #    Each prompt cleanly maps to EXACTLY ONE read tool (no templates!)
    # ------------------------------------------------------------------
    ltt_only = [
        ("V1-LTT-EN-01", "train", "en-US", "English", "2026-04-16", "09:10:00",
         "What checkboxes are still sitting on my daily plate?",
         [{"ref": "T1", "title": "Submit expense report", "durationMinutes": 25, "sectionRaw": "morning", "isCompleted": False},
          {"ref": "T2", "title": "Pick up dry cleaning", "durationMinutes": 20, "sectionRaw": "day", "isCompleted": False}],
         "You still have two open items today: submitting your expense report this morning and picking up dry cleaning during the day."),
        ("V1-LTT-EN-02", "train", "en-US", "English", "2026-04-27", "14:20:00",
         "Did I knock out my morning errands yet or are they still pending?",
         [{"ref": "T1", "title": "Drop off library books", "durationMinutes": 15, "sectionRaw": "morning", "isCompleted": True},
          {"ref": "T2", "title": "Call pharmacy", "durationMinutes": 10, "sectionRaw": "morning", "isCompleted": False}],
         "You finished dropping off library books, while calling the pharmacy is still open from this morning."),
        ("V1-LTT-EN-03", "train", "en-US", "English", "2026-05-11", "08:05:00",
         "Pull up my in-app to-dos for today—skip external calendars.",
         [{"ref": "T1", "title": "Draft quarterly notes", "durationMinutes": 45, "sectionRaw": "morning", "isCompleted": False},
          {"ref": "T2", "title": "Water patio herbs", "durationMinutes": 10, "sectionRaw": "evening", "isCompleted": False}],
         "Inside Livii you have drafting quarterly notes this morning and watering patio herbs in the evening."),
        ("V1-LTT-EN-04", "train", "en-US", "English", "2026-06-02", "16:30:00",
         "Anything left unfinished before I wrap up my work items tonight?",
         [{"ref": "T1", "title": "Send invoice PDF", "durationMinutes": 15, "sectionRaw": "day", "isCompleted": False}],
         "Only one task remains open right now: sending the invoice PDF."),
        ("V1-LTT-ES-01", "train", "es-MX", "Spanish", "2026-04-17", "10:15:00",
         "Enséñame qué pendientes internos tengo cargados para hoy, sin abrir calendarios.",
         [{"ref": "T1", "title": "Mandar cotización", "durationMinutes": 30, "sectionRaw": "morning", "isCompleted": False},
          {"ref": "T2", "title": "Comprar café molido", "durationMinutes": 15, "sectionRaw": "day", "isCompleted": False}],
         "Tienes dos tareas pendientes hoy: mandar la cotización en la mañana y comprar café molido durante el día."),
        ("V1-LTT-ES-02", "train", "es-MX", "Spanish", "2026-05-06", "15:40:00",
         "¿Ya completé las cosas de la mañana o me quedó alguna colgada?",
         [{"ref": "T1", "title": "Llevar paquete a paquetería", "durationMinutes": 20, "sectionRaw": "morning", "isCompleted": True},
          {"ref": "T2", "title": "Confirmar cita dental", "durationMinutes": 10, "sectionRaw": "morning", "isCompleted": False}],
         "Ya dejaste lista la entrega del paquete, pero todavía falta confirmar tu cita dental."),
        ("V1-LTT-ES-03", "train", "es-MX", "Spanish", "2026-06-18", "08:50:00",
         "Dime qué bloques internos traigo en Livii esta jornada.",
         [{"ref": "T1", "title": "Revisar póliza del coche", "durationMinutes": 25, "sectionRaw": "day", "isCompleted": False}],
         "Por hoy solo tienes registrada la revisión de la póliza del coche durante el día."),
        ("V1-LTT-ES-04", "train", "es-MX", "Spanish", "2026-07-09", "19:05:00",
         "¿Me queda alguna tarea abierta para esta noche?",
         [{"ref": "T1", "title": "Preparar lonche de mañana", "durationMinutes": 20, "sectionRaw": "evening", "isCompleted": False}],
         "Sí, te queda preparar el lonche de mañana en tu bloque nocturno."),
    ]
    for sid, sp, lang, dl, d_s, t_s, u, tasks, a in ltt_only:
        rows.append(_row(sid, sp, lang, dl, "companion", f"CURRENT TIME: Thursday, {d_s} at {t_s}", "contrastive_ltt_only", [
            {"role": "user", "content": u},
            *_ltt(f"c_{sid}", d_s, t_s, tasks),
            {"role": "assistant", "content": a},
        ]))

    # Fix human-readable weekday+month time lines cleanly
    import datetime as _dt
    _wds = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    _mons = ("", "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
    for r in rows:
        if r["behavior_tag"] == "contrastive_ltt_only":
            d_s, t_s = r["time_line"].split(": Thursday, ")[1].split(" at ")
            dt = _dt.datetime.strptime(f"{d_s} {t_s}", "%Y-%m-%d %H:%M:%S")
            h12 = dt.hour % 12 or 12
            ampm = "AM" if dt.hour < 12 else "PM"
            r["time_line"] = f"CURRENT TIME: {_wds[dt.weekday()]}, {_mons[dt.month]} {dt.day}, {dt.year} at {h12}:{dt.minute:02d} {ampm} (America/Mexico_City)"

    lce_only = [
        ("V1-LCE-EN-01", "train", "en-US", "English", "CURRENT TIME: Tuesday, April 21, 2026 at 8:30 AM (America/New_York)",
         "2026-04-21T00:00:00-04:00", "2026-04-21T23:59:59-04:00",
         "Look strictly at my Google and Apple meetings today—no need to read my to-do list.",
         [{"ref": "CAL1", "name": "Work", "provider": "google", "writable": True, "isPrimary": True}],
         [{"ref": "EV1", "title": "Q2 budget sync", "startISO": "2026-04-21T10:30:00-04:00", "endISO": "2026-04-21T11:15:00-04:00", "calendarRef": "CAL1", "isAllDay": False}],
         "You have one synced meeting today: Q2 budget sync from 10:30 to 11:15 AM on your Google Work calendar."),
        ("V1-LCE-EN-02", "train", "en-US", "English", "CURRENT TIME: Thursday, May 7, 2026 at 2:10 PM (America/Chicago)",
         "2026-05-08T00:00:00-05:00", "2026-05-08T23:59:59-05:00",
         "Which appointments show up on Apple Calendar tomorrow?",
         [{"ref": "CAL1", "name": "Personal", "provider": "apple", "writable": True, "isPrimary": True}],
         [{"ref": "EV1", "title": "Pediatrician checkup", "startISO": "2026-05-08T09:00:00-05:00", "endISO": "2026-05-08T09:45:00-05:00", "calendarRef": "CAL1", "isAllDay": False}],
         "Tomorrow's Apple Personal calendar shows a pediatrician checkup from 9:00 to 9:45 AM."),
        ("V1-LCE-EN-03", "train", "en-US", "English", "CURRENT TIME: Monday, June 8, 2026 at 7:45 AM (America/Los_Angeles)",
         "2026-06-08T00:00:00-07:00", "2026-06-14T23:59:59-07:00",
         "List every writable calendar connected right now so I know where invites can land.",
         [{"ref": "CAL1", "name": "Personal", "provider": "apple", "writable": True, "isPrimary": True},
          {"ref": "CAL2", "name": "Team Holidays", "provider": "google", "writable": False, "isPrimary": False}],
         [],
         "Only your Apple Personal calendar is writable right now; Google Team Holidays is read-only."),
        ("V1-LCE-EN-04", "train", "en-US", "English", "CURRENT TIME: Wednesday, July 15, 2026 at 11:00 AM (America/Denver)",
         "2026-07-16T00:00:00-06:00", "2026-07-16T23:59:59-06:00",
         "Are there any all-day blocks sitting on my external calendars tomorrow?",
         [{"ref": "CAL1", "name": "Family", "provider": "apple", "writable": True, "isPrimary": True}],
         [{"ref": "EV1", "title": "Mom's birthday", "startISO": "2026-07-16T00:00:00-06:00", "endISO": "2026-07-16T23:59:59-06:00", "calendarRef": "CAL1", "isAllDay": True}],
         "Yes, your Family calendar marks Mom's birthday as an all-day event tomorrow."),
        ("V1-LCE-ES-01", "train", "es-MX", "Spanish", "CURRENT TIME: Wednesday, April 29, 2026 at 9:20 AM (America/Mexico_City)",
         "2026-04-29T00:00:00-06:00", "2026-04-29T23:59:59-06:00",
         "Muéstrame únicamente los eventos de Google y Apple de hoy, sin checar pendientes.",
         [{"ref": "CAL1", "name": "Trabajo", "provider": "google", "writable": True, "isPrimary": True}],
         [{"ref": "EV1", "title": "Presentación con cliente", "startISO": "2026-04-29T13:00:00-06:00", "endISO": "2026-04-29T14:00:00-06:00", "calendarRef": "CAL1", "isAllDay": False}],
         "Hoy solo aparece una presentación con cliente de 1:00 a 2:00 PM en tu calendario Trabajo de Google."),
        ("V1-LCE-ES-02", "train", "es-MX", "Spanish", "CURRENT TIME: Friday, May 22, 2026 at 4:05 PM (America/Mexico_City)",
         "2026-05-23T00:00:00-06:00", "2026-05-23T23:59:59-06:00",
         "¿Qué citas aparecen en mis calendarios externos mañana sábado?",
         [{"ref": "CAL1", "name": "Personal", "provider": "apple", "writable": True, "isPrimary": True}],
         [{"ref": "EV1", "title": "Brunch con Ana", "startISO": "2026-05-23T11:00:00-06:00", "endISO": "2026-05-23T12:30:00-06:00", "calendarRef": "CAL1", "isAllDay": False}],
         "Mañana sábado tienes un brunch con Ana de 11:00 AM a 12:30 PM en Personal."),
        ("V1-LCE-ES-03", "train", "es-MX", "Spanish", "CURRENT TIME: Monday, June 15, 2026 at 10:30 AM (America/Mexico_City)",
         "2026-06-15T00:00:00-06:00", "2026-06-21T23:59:59-06:00",
         "Quiero saber qué calendarios tengo conectados y cuáles permiten escribir eventos.",
         [{"ref": "CAL1", "name": "Personal", "provider": "apple", "writable": True, "isPrimary": True},
          {"ref": "CAL2", "name": "Feriados", "provider": "apple", "writable": False, "isPrimary": False}],
         [],
         "Personal de Apple sí permite editar eventos, mientras que Feriados es solo de lectura."),
        ("V1-LCE-ES-04", "train", "es-MX", "Spanish", "CURRENT TIME: Thursday, July 23, 2026 at 5:15 PM (America/Mexico_City)",
         "2026-07-24T00:00:00-06:00", "2026-07-24T23:59:59-06:00",
         "¿Hay algún evento de día completo registrado mañana en Apple o Google?",
         [{"ref": "CAL1", "name": "Familia", "provider": "google", "writable": True, "isPrimary": True}],
         [],
         "No aparece ningún evento de día completo para mañana en tus calendarios conectados."),
    ]
    for sid, sp, lang, dl, tl, s_iso, e_iso, u, cals, evs, a in lce_only:
        rows.append(_row(sid, sp, lang, dl, "companion", tl, "contrastive_lce_only", [
            {"role": "user", "content": u},
            *_lce(f"c_{sid}", s_iso, e_iso, cals, evs),
            {"role": "assistant", "content": a},
        ]))

    wx_only = [
        ("V1-WX-EN-01", "train", "en-US", "English", "CURRENT TIME: Saturday, April 18, 2026 at 7:20 AM (America/Chicago)",
         "Chicago", "2026-04-18T07:00:00-05:00", "2026-04-18T20:00:00-05:00",
         "Should I bring a rain shell for the lakefront walk this morning in Chicago?",
         [], [{"date": "2026-04-18", "condition": "Scattered showers", "highC": 14, "lowC": 7, "precipChancePct": 70}],
         "Packing a rain shell makes sense—Chicago shows scattered showers and a 70% rain chance today with highs near 14°C."),
        ("V1-WX-EN-02", "train", "en-US", "English", "CURRENT TIME: Tuesday, May 19, 2026 at 12:15 PM (America/Phoenix)",
         "Phoenix", "2026-05-19T12:00:00-07:00", "2026-05-19T22:00:00-07:00",
         "Any severe heat warnings out for Phoenix before I drive across town?",
         [{"title": "Excessive Heat Warning", "severity": "severe"}],
         [{"date": "2026-05-19", "condition": "Hot and sunny", "highC": 43, "lowC": 27, "precipChancePct": 0}],
         "There's an active Excessive Heat Warning in Phoenix today, with temperatures climbing near 43°C. Keep extra water in the car."),
        ("V1-WX-EN-03", "train", "en-US", "English", "CURRENT TIME: Friday, June 19, 2026 at 3:40 PM (America/New_York)",
         "Boston", "2026-06-20T08:00:00-04:00", "2026-06-20T18:00:00-04:00",
         "Forecast check for Boston tomorrow—no scheduling, just want to dress right for the ferry.",
         [], [{"date": "2026-06-20", "condition": "Partly cloudy and breezy", "highC": 22, "lowC": 15, "precipChancePct": 15}],
         "Tomorrow in Boston looks partly cloudy and breezy near 22°C with only a 15% rain chance, so a light layer for the ferry will help."),
        ("V1-WX-ES-01", "train", "es-MX", "Spanish", "CURRENT TIME: Friday, April 24, 2026 at 8:05 AM (America/Mexico_City)",
         "Guadalajara", "2026-04-24T08:00:00-06:00", "2026-04-24T21:00:00-06:00",
         "¿Necesito chamarra o paraguas para salir en Guadalajara hoy por la tarde?",
         [], [{"date": "2026-04-24", "condition": "Tormentas aisladas", "highC": 27, "lowC": 14, "precipChancePct": 65}],
         "Conviene llevar paraguas: Guadalajara marca tormentas aisladas con 65% de probabilidad de lluvia y máxima de 27°C."),
        ("V1-WX-ES-02", "train", "es-MX", "Spanish", "CURRENT TIME: Monday, May 25, 2026 at 11:30 AM (America/Monterrey)",
         "Monterrey", "2026-05-25T11:00:00-06:00", "2026-05-25T23:00:00-06:00",
         "¿Existe alguna alerta meteorológica fuerte activa en Monterrey ahorita?",
         [{"title": "Aviso por calor extremo", "severity": "severe"}],
         [{"date": "2026-05-25", "condition": "Soleado muy caluroso", "highC": 40, "lowC": 24, "precipChancePct": 5}],
         "Sí, hay un aviso por calor extremo activo en Monterrey con máxima cercana a 40°C; procura hidratarte y evitar el sol al mediodía."),
        ("V1-WX-ES-03", "train", "es-MX", "Spanish", "CURRENT TIME: Thursday, July 2, 2026 at 5:20 PM (America/Mexico_City)",
         "Puebla", "2026-07-03T08:00:00-06:00", "2026-07-03T19:00:00-06:00",
         "Solo checa el pronóstico de Puebla para mañana viernes, no me agendes nada.",
         [], [{"date": "2026-07-03", "condition": "Lluvia ligera vespertina", "highC": 21, "lowC": 12, "precipChancePct": 55}],
         "Mañana en Puebla pinta fresco con lluvia ligera por la tarde (55% de probabilidad) y máxima de 21°C."),
    ]
    for sid, sp, lang, dl, tl, loc, s_iso, e_iso, u, alerts, daily, a in wx_only:
        rows.append(_row(sid, sp, lang, dl, "companion", tl, "contrastive_wx_only", [
            {"role": "user", "content": u},
            *_wx(f"c_{sid}", loc, s_iso, e_iso, alerts, daily),
            {"role": "assistant", "content": a},
        ]))

    # ------------------------------------------------------------------
    # C. CROSS-LANGUAGE EN<->ES & SPANGLISH TURNS (device locale != user lang!)
    # ------------------------------------------------------------------
    cross_lang = [
        ("V1-XL-01", "train", "es-MX", "English", "CURRENT TIME: Wednesday, April 15, 2026 at 10:00 AM (America/Mexico_City)",
         "Oye, agenda mi cita de fisio mañana jueves a las 11 de la mañana porfa, una hora.",
         "2026-04-16", "10:00:00",
         [{"ref": "T1", "title": "Review sprint notes", "durationMinutes": 30, "sectionRaw": "morning", "isCompleted": False}],
         [{"ref": "CAL1", "name": "Personal", "provider": "apple", "writable": True, "isPrimary": True}],
         [],
         {"op": "create_event", "title": "Cita de fisioterapia", "startISO": "2026-04-16T11:00:00-06:00", "endISO": "2026-04-16T12:00:00-06:00"},
         "No encontré choques mañana a las 11:00 AM. Preparé el evento \"Cita de fisioterapia\" en tu calendario Personal para que lo confirmes con un toque."),
        ("V1-XL-02", "train", "en-US", "Spanish", "CURRENT TIME: Friday, May 1, 2026 at 9:15 AM (America/New_York)",
         "Could you slot a 45-minute dentist checkup next Monday at 2:30 PM? Check both tasks and calendars first.",
         "2026-05-04", "09:15:00",
         [{"ref": "T1", "title": "Pay rent", "durationMinutes": 15, "sectionRaw": "morning", "isCompleted": False}],
         [{"ref": "CAL1", "name": "Health", "provider": "google", "writable": True, "isPrimary": True}],
         [],
         {"op": "create_event", "title": "Dentist checkup", "startISO": "2026-05-04T14:30:00-04:00", "endISO": "2026-05-04T15:15:00-04:00"},
         "Monday at 2:30 PM is wide open. I staged \"Dentist checkup\" on your Health calendar for quick one-tap confirmation."),
        ("V1-XL-03", "train", "es-MX", "English", "CURRENT TIME: Monday, June 1, 2026 at 3:00 PM (America/Mexico_City)",
         "Porfa crea un plan cortito para cambiar las llantas y alinear el coche esta semana.",
         None, None, None, None, None, None,
         None),
        ("V1-XL-04", "test_ood", "en-US", "Spanish", "CURRENT TIME: Tuesday, October 20, 2026 at 11:05 AM (America/Chicago)",
         "Drop a 30-minute coffee chat with Sam tomorrow at 10 AM if my schedule is free.",
         "2026-10-21", "11:05:00",
         [{"ref": "T1", "title": "Draft onboarding doc", "durationMinutes": 45, "sectionRaw": "day", "isCompleted": False}],
         [{"ref": "CAL1", "name": "Personal", "provider": "apple", "writable": True, "isPrimary": True}],
         [],
         {"op": "create_event", "title": "Coffee chat with Sam", "startISO": "2026-10-21T10:00:00-05:00", "endISO": "2026-10-21T10:30:00-05:00"},
         "Tomorrow at 10:00 AM looks completely clear. I prepared \"Coffee chat with Sam\" on your Personal calendar for confirmation."),
        ("V1-XL-05", "test_ood", "es-MX", "English", "CURRENT TIME: Wednesday, November 18, 2026 at 1:40 PM (America/Mexico_City)",
         "¿Puedes revisar mi agenda y poner una comida con Diego este viernes de 2 a 3:30 PM?",
         "2026-11-20", "13:40:00",
         [],
         [{"ref": "CAL1", "name": "Personal", "provider": "google", "writable": True, "isPrimary": True}],
         [],
         {"op": "create_event", "title": "Comida con Diego", "startISO": "2026-11-20T14:00:00-06:00", "endISO": "2026-11-20T15:30:00-06:00"},
         "Este viernes de 2:00 a 3:30 PM está libre. Dejé lista la propuesta \"Comida con Diego\" en tu calendario Personal para aprobarla."),
    ]
    for sid, sp, lang, dl, tl, u, d_s, t_s, tasks, cals, evs, cal_op, a in cross_lang:
        if cal_op is None:
            # Strategist cross-language with priority="low"
            plan_tasks = [
                {"title": "Cotizar llantas compatibles", "emoji": "🛞", "priority": "high", "durationMinutes": 25, "subtasks": ["Revisar medida en la puerta", "Comparar dos talleres"]},
                {"title": "Agendar montaje y alineación", "emoji": "🔧", "priority": "medium", "durationMinutes": 15, "subtasks": ["Confirmar horario matutino", "Apartar método de pago"]},
                {"title": "Guardar recibo y garantía", "emoji": "🧾", "priority": "low", "durationMinutes": 10, "subtasks": ["Tomar foto al comprobante", "Anotar kilometraje actual"]},
            ]
            rows.append(_row(sid, sp, lang, dl, "strategist", tl, "cross_lang_action_plan", [
                {"role": "user", "content": u},
                _tc(f"c_{sid}", "create_action_plan", {"planTitle": "Cambio de llantas", "tasksJSON": json.dumps(plan_tasks, ensure_ascii=False)}),
                _tr(f"c_{sid}", "create_action_plan", {"status": "preview_ready", "planTitle": "Cambio de llantas", "taskCount": 3}),
                {"role": "assistant", "content": "Organicé \"Cambio de llantas\" en tres pasos claros con prioridades de alta a baja. Revísalo abajo para confirmarlo."},
            ]))
        else:
            tz = cal_op["startISO"][-6:]
            rows.append(_row(sid, sp, lang, dl, "companion", tl, "cross_lang_scheduling", [
                {"role": "user", "content": u},
                _tc(f"c_{sid}_1", "list_today_tasks", {"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}"}),
                _tr(f"c_{sid}_1", "list_today_tasks", {"date": d_s, "currentTimeISO": f"{d_s}T{t_s}{tz}", "taskCount": len(tasks), "tasks": tasks}),
                *_lce(f"c_{sid}_2", f"{d_s}T00:00:00{tz}", f"{d_s}T23:59:59{tz}", cals, evs),
                _tc(f"c_{sid}_3", "propose_calendar_changes", {"planTitle": cal_op["title"], "operations_json": json.dumps([cal_op], ensure_ascii=False)}),
                _tr(f"c_{sid}_3", "propose_calendar_changes", {"status": "changes_preview_ready", "planTitle": cal_op["title"], "operationCount": 1, "summary": cal_op["title"]}),
                {"role": "assistant", "content": a},
            ]))

    # ------------------------------------------------------------------
    # D. DIVERSE NESTED CALENDAR + RARE WS OPS (HEAVY ON TEST_OOD & TRAIN)
    # ------------------------------------------------------------------
    # Add 12 fresh propose_calendar_changes (train: 6, valid: 2, test_ood: 4) with unique ops & phrasing
    cal_cases = [
        ("V1-CAL-TR-01", "train", "en-US", "English", "CURRENT TIME: Tuesday, April 28, 2026 at 10:00 AM (America/New_York)",
         "2026-04-29", "10:00:00", "-04:00",
         "Shift my 1:1 with Elena (EV2) tomorrow to 3:30–4:00 PM on Google Work.",
         [{"ref": "CAL1", "name": "Work", "provider": "google", "writable": True, "isPrimary": True}],
         [{"ref": "EV2", "title": "1:1 with Elena", "startISO": "2026-04-29T11:00:00-04:00", "endISO": "2026-04-29T11:30:00-04:00", "calendarRef": "CAL1", "isAllDay": False}],
         [{"op": "update_event", "ref": "EV2", "startISO": "2026-04-29T15:30:00-04:00", "endISO": "2026-04-29T16:00:00-04:00", "calendarRef": "CAL1"}],
         "Prepared moving \"1:1 with Elena\" to 3:30–4:00 PM tomorrow on Work. Tap to approve."),
        ("V1-CAL-TR-02", "train", "es-MX", "Spanish", "CURRENT TIME: Thursday, May 14, 2026 at 1:15 PM (America/Mexico_City)",
         "2026-05-15", "13:15:00", "-06:00",
         "Cancela la sesión de fotos EV4 del viernes porque el estudio cerró.",
         [{"ref": "CAL1", "name": "Proyectos", "provider": "apple", "writable": True, "isPrimary": True}],
         [{"ref": "EV4", "title": "Sesión de fotos", "startISO": "2026-05-15T16:00:00-06:00", "endISO": "2026-05-15T18:00:00-06:00", "calendarRef": "CAL1", "isAllDay": False}],
         [{"op": "delete_event", "ref": "EV4"}],
         "Dejé lista la eliminación de \"Sesión de fotos\" del viernes para que la confirmes."),
        ("V1-CAL-TR-03", "train", "en-US", "English", "CURRENT TIME: Monday, June 22, 2026 at 9:40 AM (America/Chicago)",
         "2026-06-23", "09:40:00", "-05:00",
         "Tie my prep task T3 to tomorrow's architecture review EV1 so they stay synced.",
         [{"ref": "CAL1", "name": "Engineering", "provider": "google", "writable": True, "isPrimary": True}],
         [{"ref": "EV1", "title": "Architecture review", "startISO": "2026-06-23T14:00:00-05:00", "endISO": "2026-06-23T15:00:00-05:00", "calendarRef": "CAL1", "isAllDay": False}],
         [{"op": "link_task", "taskRef": "T3", "eventRef": "EV1", "calendarRef": "CAL1"}],
         "Ready to connect task T3 with tomorrow's architecture review EV1 on Engineering."),
        ("V1-CAL-TR-04", "train", "es-MX", "Spanish", "CURRENT TIME: Wednesday, July 1, 2026 at 8:30 AM (America/Mexico_City)",
         "2026-07-02", "08:30:00", "-06:00",
         "Aparta una clase de cerámica el jueves de 6 a 8 PM en mi calendario por defecto; ubica el estudio en Colonia Roma.",
         [{"ref": "CAL1", "name": "Vida", "provider": "apple", "writable": True, "isPrimary": True}],
         [],
         [{"op": "create_event", "title": "Clase de cerámica", "startISO": "2026-07-02T18:00:00-06:00", "endISO": "2026-07-02T20:00:00-06:00", "location": "Colonia Roma"}],
         "El jueves de 6:00 a 8:00 PM no tiene conflictos. Preparé \"Clase de cerámica\" en tu calendario Vida para aprobar."),
        ("V1-CAL-TE-01", "test_ood", "en-US", "English", "CURRENT TIME: Friday, November 6, 2026 at 10:25 AM (America/Los_Angeles)",
         "2026-11-09", "10:25:00", "-08:00",
         "Drop a 50-minute piano lesson next Monday at 5 PM after verifying nothing collides.",
         [{"ref": "CAL1", "name": "Personal", "provider": "apple", "writable": True, "isPrimary": True}],
         [],
         [{"op": "create_event", "title": "Piano lesson", "startISO": "2026-11-09T17:00:00-08:00", "endISO": "2026-11-09T17:50:00-08:00"}],
         "Monday from 5:00 to 5:50 PM is clear across your tasks and calendar. Staged \"Piano lesson\" on Personal for approval."),
        ("V1-CAL-TE-02", "test_ood", "es-MX", "Spanish", "CURRENT TIME: Tuesday, December 1, 2026 at 2:50 PM (America/Mexico_City)",
         "2026-12-03", "14:50:00", "-06:00",
         "Reprograma la entrega del prototipo EV7 del jueves para que sea de 4 a 5:15 PM.",
         [{"ref": "CAL1", "name": "Producto", "provider": "google", "writable": True, "isPrimary": True}],
         [{"ref": "EV7", "title": "Entrega del prototipo", "startISO": "2026-12-03T11:00:00-06:00", "endISO": "2026-12-03T12:15:00-06:00", "calendarRef": "CAL1", "isAllDay": False}],
         [{"op": "update_event", "ref": "EV7", "startISO": "2026-12-03T16:00:00-06:00", "endISO": "2026-12-03T17:15:00-06:00"}],
         "Propuse mover \"Entrega del prototipo\" al jueves de 4:00 a 5:15 PM en Producto."),
    ]
    for sid, sp, lang, dl, tl, d_s, t_s, tz, u, cals, evs, ops, a in cal_cases:
        needs_dual = any(o["op"] == "create_event" for o in ops)
        mid: list[dict[str, Any]] = []
        if needs_dual:
            mid.append(_tc(f"c_{sid}_t", "list_today_tasks", {"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}"}))
            mid.append(_tr(f"c_{sid}_t", "list_today_tasks", {"date": d_s, "currentTimeISO": f"{d_s}T{t_s}{tz}", "taskCount": 1, "tasks": [{"ref": "T1", "title": "Quick admin wrap", "durationMinutes": 15, "sectionRaw": "morning", "isCompleted": False}]}))
        mid.extend(_lce(f"c_{sid}_c", f"{d_s}T00:00:00{tz}", f"{d_s}T23:59:59{tz}", cals, evs))
        mid.append(_tc(f"c_{sid}_p", "propose_calendar_changes", {"planTitle": "Calendar update" if lang == "en-US" else "Ajuste de calendario", "operations_json": json.dumps(ops, ensure_ascii=False)}))
        mid.append(_tr(f"c_{sid}_p", "propose_calendar_changes", {"status": "changes_preview_ready", "planTitle": "Calendar update" if lang == "en-US" else "Ajuste de calendario", "operationCount": len(ops), "summary": ops[0]["op"]}))
        rows.append(_row(sid, sp, lang, dl, "companion", tl, "calendar_nested_diversity", [
            {"role": "user", "content": u},
            *mid,
            {"role": "assistant", "content": a},
        ]))

    # Add 4 fresh rare_ws_ops examples (2 train, 2 test_ood) with grounded snapshot refs
    ws_cases = [
        ("V1-WS-TR-01", "train", "en-US", "English", "CURRENT TIME: Thursday, May 28, 2026 at 11:20 AM (America/New_York)",
         "Archive the obsolete Tax Docs list (L3) after shifting its items into Finance (L1), and rename L1 to Money & Taxes.",
         [{"ref": "L1", "name": "Finance", "isPinned": True}, {"ref": "L3", "name": "Tax Docs", "isPinned": False}],
         [{"ref": "T1", "title": "Save W-2 copy", "listRef": "L3", "durationMinutes": 10, "sectionRaw": "anytime", "isCompleted": False}],
         [{"op": "delete_list", "ref": "L3", "targetListRef": "L1"}, {"op": "update_list", "ref": "L1", "name": "Money & Taxes"}],
         "Ready to fold Tax Docs into Finance, rename it to Money & Taxes, and remove L3 once you confirm."),
        ("V1-WS-TR-02", "train", "es-MX", "Spanish", "CURRENT TIME: Wednesday, June 24, 2026 at 4:05 PM (America/Mexico_City)",
         "Pon primero T4, luego T2 y al final T1 en mi orden de prioridades, y convierte T4 en rutina matutina.",
         [{"ref": "L1", "name": "Hoy", "isPinned": True}],
         [{"ref": "T1", "title": "Leer correos", "listRef": "L1", "durationMinutes": 20, "sectionRaw": "morning", "isCompleted": False},
          {"ref": "T2", "title": "Revisar métricas", "listRef": "L1", "durationMinutes": 25, "sectionRaw": "morning", "isCompleted": False},
          {"ref": "T4", "title": "Estirar espalda", "listRef": "L1", "durationMinutes": 10, "sectionRaw": "morning", "isCompleted": False}],
         [{"op": "reorder_tasks", "secondaryRefs": ["T4", "T2", "T1"]},
          {"op": "convert_to_routine", "ref": "T4", "title": "Estirar espalda", "steps": ["Respirar hondo", "Estirar cuello y hombros"]}],
         "Organicé el nuevo orden (T4, T2, T1) y preparé la conversión de \"Estirar espalda\" en rutina diaria."),
        ("V1-WS-TE-01", "test_ood", "en-US", "English", "CURRENT TIME: Monday, November 9, 2026 at 9:12 AM (America/Chicago)",
         "Combine my duplicate bike tune-up cards (T2 and T5) into one cleaner task called \"Book bike shop tune-up\".",
         [{"ref": "L1", "name": "Errands", "isPinned": False}],
         [{"ref": "T2", "title": "Bike tune-up", "listRef": "L1", "durationMinutes": 20, "sectionRaw": "anytime", "isCompleted": False},
          {"ref": "T5", "title": "Take bicycle to shop", "listRef": "L1", "durationMinutes": 30, "sectionRaw": "anytime", "isCompleted": False}],
         [{"op": "merge_tasks", "ref": "T2", "secondaryRefs": ["T5"], "title": "Book bike shop tune-up"}],
         "Prepared merging T2 and T5 into a single \"Book bike shop tune-up\" card inside Errands."),
        ("V1-WS-TE-02", "test_ood", "es-MX", "Spanish", "CURRENT TIME: Friday, November 27, 2026 at 6:00 PM (America/Mexico_City)",
         "Quita la tarea vieja de cambiar filtros del refri (T8) y reordena T3 antes que T1.",
         [{"ref": "L2", "name": "Casa", "isPinned": False}],
         [{"ref": "T1", "title": "Sacar reciclaje", "listRef": "L2", "durationMinutes": 10, "sectionRaw": "evening", "isCompleted": False},
          {"ref": "T3", "title": "Regar helechos", "listRef": "L2", "durationMinutes": 15, "sectionRaw": "evening", "isCompleted": False},
          {"ref": "T8", "title": "Cambiar filtros del refri", "listRef": "L2", "durationMinutes": 20, "sectionRaw": "anytime", "isCompleted": False}],
         [{"op": "delete_task", "ref": "T8"}, {"op": "reorder_tasks", "secondaryRefs": ["T3", "T1"]}],
         "Dejé propuesta la baja de \"Cambiar filtros del refri\" y el nuevo orden con T3 antes de T1."),
    ]
    for sid, sp, lang, dl, tl, u, lists, tasks, ops, a in ws_cases:
        rows.append(_row(sid, sp, lang, dl, "companion", tl, "rare_ws_ops_organic", [
            {"role": "user", "content": u},
            *_ws(f"c_{sid}_ws", "active", lists, tasks),
            _tc(f"c_{sid}_p", "propose_workspace_changes", {"planTitle": "Workspace cleanup" if lang == "en-US" else "Limpieza de listas", "operations_json": json.dumps(ops, ensure_ascii=False)}),
            _tr(f"c_{sid}_p", "propose_workspace_changes", {"status": "changes_preview_ready", "planTitle": "Workspace cleanup" if lang == "en-US" else "Limpieza de listas", "operationCount": len(ops), "summary": ops[0]["op"]}),
            {"role": "assistant", "content": a},
        ]))

    # Add 2 multi-read 4-tool canonical chain examples (WS -> LTT -> LCE -> WX)
    rows.append(_row("V1-CHAIN4-EN-01", "train", "en-US", "English", "companion",
                     "CURRENT TIME: Saturday, August 8, 2026 at 8:00 AM (America/Denver)", "canonical_4_read_chain", [
                         {"role": "user", "content": "Check my lists, today's tasks, external calendar, and Denver weather before I schedule a 10 AM outdoor hike."},
                         *_ws("c_ch1_ws", "active", [{"ref": "L1", "name": "Weekend", "isPinned": True}], [{"ref": "T1", "title": "Pack trail snacks", "listRef": "L1", "durationMinutes": 15, "sectionRaw": "morning", "isCompleted": False}]),
                         *_ltt("c_ch1_t", "2026-08-08", "08:00:00", [{"ref": "T1", "title": "Pack trail snacks", "durationMinutes": 15, "sectionRaw": "morning", "isCompleted": False}]),
                         *_lce("c_ch1_c", "2026-08-08T00:00:00-06:00", "2026-08-08T23:59:59-06:00", [{"ref": "CAL1", "name": "Personal", "provider": "apple", "writable": True, "isPrimary": True}], []),
                         *_wx("c_ch1_w", "Denver", "2026-08-08T09:00:00-06:00", "2026-08-08T14:00:00-06:00", [], [{"date": "2026-08-08", "condition": "Clear skies", "highC": 26, "lowC": 13, "precipChancePct": 5}]),
                         {"role": "assistant", "content": "Everything is clear for 10:00 AM—only packing trail snacks is pending, no calendar clashes, and Denver looks sunny near 26°C."},
                     ]))
    rows.append(_row("V1-CHAIN4-ES-01", "test_ood", "es-MX", "Spanish", "companion",
                     "CURRENT TIME: Sunday, December 6, 2026 at 7:45 AM (America/Mexico_City)", "canonical_4_read_chain", [
                         {"role": "user", "content": "Revisa mis listas, pendientes de hoy, calendario y clima de Querétaro antes de salir a rodar bici a las 9 AM."},
                         *_ws("c_ch2_ws", "active", [{"ref": "L1", "name": "Deporte", "isPinned": False}], [{"ref": "T1", "title": "Inflar llantas", "listRef": "L1", "durationMinutes": 10, "sectionRaw": "morning", "isCompleted": False}]),
                         *_ltt("c_ch2_t", "2026-12-06", "07:45:00", [{"ref": "T1", "title": "Inflar llantas", "durationMinutes": 10, "sectionRaw": "morning", "isCompleted": False}]),
                         *_lce("c_ch2_c", "2026-12-06T00:00:00-06:00", "2026-12-06T23:59:59-06:00", [{"ref": "CAL1", "name": "Personal", "provider": "google", "writable": True, "isPrimary": True}], []),
                         *_wx("c_ch2_w", "Querétaro", "2026-12-06T08:00:00-06:00", "2026-12-06T13:00:00-06:00", [], [{"date": "2026-12-06", "condition": "Despejado y fresco", "highC": 21, "lowC": 8, "precipChancePct": 0}]),
                         {"role": "assistant", "content": "Las 9:00 AM están despejadas: no hay eventos ni choques, solo te falta inflar llantas y Querétaro amaneció fresco sin lluvia."},
                     ]))

    return rows


def build_dpo_pairs(
    system_prompt_builder: Any,
    tool_specs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build 80 compact bilingual DPO/ORPO pairs targeting Qwen3.5-2B's 4 exact failure modes.

    Categories (20 pairs each: 10 EN + 10 ES):
      1. wrong_read_order
      2. invalid_calendar_nested_json
      3. no_tool_false_positive
      4. rare_ws_ops_error
    """
    pairs: list[dict[str, Any]] = []

    def _add(pid: str, cat: str, lang: str, persona: str, dev_lang: str, tl: str, user_msg: str, chosen: list[dict[str, Any]], rejected: list[dict[str, Any]], history: list[dict[str, Any]] | None = None) -> None:
        prompt: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt_builder(persona, dev_lang, tl)},
            {"role": "user", "content": user_msg},
        ]
        if history:
            prompt.extend(history)
        pairs.append({
            "pair_id": pid,
            "category": cat,
            "language": lang,
            "tools": tool_specs,
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
        })

    # 1. wrong_read_order (20 pairs)
    ro_en = [
        ("Put a 30-min call with Priya tomorrow at 11 AM.", "2026-04-15", "09:00:00", "-05:00"),
        ("Block 45 minutes for tax prep on Thursday at 2 PM.", "2026-04-16", "09:10:00", "-05:00"),
        ("Schedule an oil change this Friday at 10:30 AM.", "2026-04-17", "08:40:00", "-06:00"),
        ("Fit a guitar practice session today at 6 PM.", "2026-04-20", "12:00:00", "-07:00"),
        ("Reserve 1 hour tomorrow at 3 PM for design critique.", "2026-04-21", "10:15:00", "-04:00"),
        ("Can I squeeze a dentist follow-up on Wednesday at 9 AM?", "2026-04-22", "08:00:00", "-05:00"),
        ("Find room for a 5 PM run if my afternoon is open.", "2026-04-23", "11:20:00", "-06:00"),
        ("Book a lunch catch-up with Leo next Monday at 12:30 PM.", "2026-04-27", "09:30:00", "-04:00"),
        ("Add a 40-min study block on Tuesday at 7 PM.", "2026-04-28", "13:05:00", "-05:00"),
        ("Hold 20 minutes tomorrow at 8:30 AM for standup prep.", "2026-04-29", "16:10:00", "-07:00"),
    ]
    for idx, (q, d_s, t_s, tz) in enumerate(ro_en, 1):
        chosen_turns = [
            {"role": "assistant", "tool_calls": [{"id": f"c{idx}a", "type": "function", "function": {"name": "list_today_tasks", "arguments": json.dumps({"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}"})}}]},
            {"role": "tool", "tool_call_id": f"c{idx}a", "name": "list_today_tasks", "content": json.dumps({"date": d_s, "currentTimeISO": f"{d_s}T{t_s}{tz}", "taskCount": 0, "tasks": []})},
            {"role": "assistant", "tool_calls": [{"id": f"c{idx}b", "type": "function", "function": {"name": "list_calendar_events", "arguments": json.dumps({"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}", "provider": "all"})}}]},
            {"role": "tool", "tool_call_id": f"c{idx}b", "name": "list_calendar_events", "content": json.dumps({"calendars": [{"ref": "CAL1", "name": "Personal", "provider": "apple", "writable": True, "isPrimary": True}], "eventCount": 0, "events": []})},
            {"role": "assistant", "content": "Checked today's tasks first and your calendar second—that slot is open on Personal."},
        ]
        rejected_turns = [
            {"role": "assistant", "tool_calls": [{"id": f"c{idx}r", "type": "function", "function": {"name": "list_calendar_events", "arguments": json.dumps({"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}", "provider": "all"})}}]},
        ]
        _add(f"DPO-RO-EN-{idx:02d}", "wrong_read_order", "en-US", "companion", "English",
             "CURRENT TIME: Tuesday, April 14, 2026 at 9:00 AM (America/Chicago)", q,
             chosen_turns, rejected_turns)

    ro_es = [
        ("Ponme una llamada con Sofía mañana a las 10 AM.", "2026-04-15", "09:00:00", "-06:00"),
        ("Apártame una hora el jueves a las 4 PM para revisar finanzas.", "2026-04-16", "09:10:00", "-06:00"),
        ("Agenda mi clase de natación este viernes a las 7 AM.", "2026-04-17", "08:40:00", "-06:00"),
        ("Mete media hora de lectura hoy a las 8 PM si no choca.", "2026-04-20", "12:00:00", "-06:00"),
        ("Reserva de 1 a 2 PM mañana para comer con Marcos.", "2026-04-21", "10:15:00", "-06:00"),
        ("Checa si puedo ir al oculista el miércoles a las 11:30 AM.", "2026-04-22", "08:00:00", "-06:00"),
        ("Busca espacio hoy a las 5:30 PM para pasear al perro.", "2026-04-23", "11:20:00", "-06:00"),
        ("Agéndame terapia el próximo lunes a las 6 PM.", "2026-04-27", "09:30:00", "-06:00"),
        ("Separa 45 minutos el martes a las 9:30 AM para preparar la demo.", "2026-04-28", "13:05:00", "-06:00"),
        ("Quiero bloquear 30 minutos mañana a las 3 PM para mandar facturas.", "2026-04-29", "16:10:00", "-06:00"),
    ]
    for idx, (q, d_s, t_s, tz) in enumerate(ro_es, 1):
        chosen_turns = [
            {"role": "assistant", "tool_calls": [{"id": f"e{idx}a", "type": "function", "function": {"name": "list_today_tasks", "arguments": json.dumps({"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}"})}}]},
            {"role": "tool", "tool_call_id": f"e{idx}a", "name": "list_today_tasks", "content": json.dumps({"date": d_s, "currentTimeISO": f"{d_s}T{t_s}{tz}", "taskCount": 0, "tasks": []})},
            {"role": "assistant", "tool_calls": [{"id": f"e{idx}b", "type": "function", "function": {"name": "list_calendar_events", "arguments": json.dumps({"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}", "provider": "all"})}}]},
            {"role": "tool", "tool_call_id": f"e{idx}b", "name": "list_calendar_events", "content": json.dumps({"calendars": [{"ref": "CAL1", "name": "Personal", "provider": "apple", "writable": True, "isPrimary": True}], "eventCount": 0, "events": []})},
            {"role": "assistant", "content": "Revisé primero tus tareas y después tu calendario; ese horario está libre en Personal."},
        ]
        rejected_turns = [
            {"role": "assistant", "tool_calls": [{"id": f"e{idx}r", "type": "function", "function": {"name": "list_calendar_events", "arguments": json.dumps({"startISO": f"{d_s}T00:00:00{tz}", "endISO": f"{d_s}T23:59:59{tz}", "provider": "all"})}}]},
        ]
        _add(f"DPO-RO-ES-{idx:02d}", "wrong_read_order", "es-MX", "companion", "Spanish",
             "CURRENT TIME: Tuesday, April 14, 2026 at 9:00 AM (America/Mexico_City)", q,
             chosen_turns, rejected_turns)

    # 2. invalid_calendar_nested_json (20 pairs)
    cal_bad_en = [
        ("Schedule team retro tomorrow 2–3 PM.", "Team retro", "2026-04-15T14:00:00-05:00", "2026-04-15T15:00:00-05:00", "truncated"),
        ("Add dentist visit Friday 9–9:45 AM.", "Dentist visit", "2026-04-17T09:00:00-05:00", "2026-04-17T09:45:00-05:00", "missing_end"),
        ("Book studio session Monday 5–7 PM.", "Studio session", "2026-04-20T17:00:00-05:00", "2026-04-20T19:00:00-05:00", "reversed_iso"),
        ("Create sprint kickoff Tuesday 10–11 AM.", "Sprint kickoff", "2026-04-21T10:00:00-05:00", "2026-04-21T11:00:00-05:00", "bad_op"),
        ("Drop vet appointment Wednesday 3–3:30 PM.", "Vet appointment", "2026-04-22T15:00:00-05:00", "2026-04-22T15:30:00-05:00", "missing_tz"),
        ("Add flight check-in Thursday 8–8:30 AM.", "Flight check-in", "2026-04-23T08:00:00-05:00", "2026-04-23T08:30:00-05:00", "truncated"),
        ("Book yoga class Saturday 9–10 AM.", "Yoga class", "2026-04-25T09:00:00-05:00", "2026-04-25T10:00:00-05:00", "missing_end"),
        ("Set piano recital Sunday 4–5:30 PM.", "Piano recital", "2026-04-26T16:00:00-05:00", "2026-04-26T17:30:00-05:00", "reversed_iso"),
        ("Delete event EV3 from my calendar.", "Delete EV3", "2026-04-27T10:00:00-05:00", "2026-04-27T10:30:00-05:00", "del_no_ref"),
        ("Link task T2 to event EV4.", "Link T2", "2026-04-28T11:00:00-05:00", "2026-04-28T11:30:00-05:00", "link_no_ev"),
    ]
    for idx, (q, title, s_iso, e_iso, mode) in enumerate(cal_bad_en, 1):
        d_s = s_iso[:10]
        hist = [
            {"role": "assistant", "tool_calls": [{"id": f"h{idx}t", "type": "function", "function": {"name": "list_today_tasks", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": f"h{idx}t", "name": "list_today_tasks", "content": json.dumps({"date": d_s, "currentTimeISO": f"{d_s}T08:00:00-05:00", "taskCount": 0, "tasks": []})},
            {"role": "assistant", "tool_calls": [{"id": f"h{idx}c", "type": "function", "function": {"name": "list_calendar_events", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": f"h{idx}c", "name": "list_calendar_events", "content": json.dumps({"calendars": [{"ref": "CAL1", "name": "Personal", "provider": "apple", "writable": True, "isPrimary": True}], "eventCount": 0, "events": []})},
        ]
        if mode == "del_no_ref":
            good_ops = json.dumps([{"op": "delete_event", "ref": "EV3"}])
            bad_ops = json.dumps([{"op": "delete_event"}])
        elif mode == "link_no_ev":
            good_ops = json.dumps([{"op": "link_task", "taskRef": "T2", "eventRef": "EV4"}])
            bad_ops = json.dumps([{"op": "link_task", "taskRef": "T2"}])
        else:
            good_ops = json.dumps([{"op": "create_event", "title": title, "startISO": s_iso, "endISO": e_iso}])
            if mode == "truncated":
                bad_ops = f'[{{"op":"create_event","title":"{title}","startISO":"{s_iso}"'
            elif mode == "missing_end":
                bad_ops = json.dumps([{"op": "create_event", "title": title, "startISO": s_iso}])
            elif mode == "reversed_iso":
                bad_ops = json.dumps([{"op": "create_event", "title": title, "startISO": e_iso, "endISO": s_iso}])
            elif mode == "missing_tz":
                bad_ops = json.dumps([{"op": "create_event", "title": title, "startISO": s_iso[:-6], "endISO": e_iso[:-6]}])
            else:
                bad_ops = json.dumps([{"op": "add_event", "title": title, "startISO": s_iso, "endISO": e_iso}])
        _add(f"DPO-CAL-EN-{idx:02d}", "invalid_calendar_nested_json", "en-US", "companion", "English",
             "CURRENT TIME: Tuesday, April 14, 2026 at 8:00 AM (America/Chicago)", q,
             [
                 {"role": "assistant", "tool_calls": [{"id": f"p{idx}a", "type": "function", "function": {"name": "propose_calendar_changes", "arguments": json.dumps({"planTitle": title, "operations_json": good_ops})}}]},
                 {"role": "tool", "tool_call_id": f"p{idx}a", "name": "propose_calendar_changes", "content": json.dumps({"status": "changes_preview_ready", "planTitle": title, "operationCount": 1, "summary": title})},
                 {"role": "assistant", "content": f"Staged \"{title}\" on your Personal calendar for 1-tap confirmation."},
             ],
             [{"role": "assistant", "tool_calls": [{"id": f"p{idx}r", "type": "function", "function": {"name": "propose_calendar_changes", "arguments": json.dumps({"planTitle": title, "operations_json": bad_ops})}}]}],
             history=hist)

    cal_bad_es = [
        ("Agenda junta de diseño mañana de 11 a 12.", "Junta de diseño", "2026-04-15T11:00:00-06:00", "2026-04-15T12:00:00-06:00", "truncated"),
        ("Pon cita con el dentista el viernes 9–9:45 AM.", "Cita con el dentista", "2026-04-17T09:00:00-06:00", "2026-04-17T09:45:00-06:00", "missing_end"),
        ("Aparta taller de cerámica el lunes de 6 a 8 PM.", "Taller de cerámica", "2026-04-20T18:00:00-06:00", "2026-04-20T20:00:00-06:00", "reversed_iso"),
        ("Crea comida familiar el domingo 2–4 PM.", "Comida familiar", "2026-04-26T14:00:00-06:00", "2026-04-26T16:00:00-06:00", "bad_op"),
        ("Reserva revisión médica el miércoles 10–10:30 AM.", "Revisión médica", "2026-04-22T10:00:00-06:00", "2026-04-22T10:30:00-06:00", "missing_tz"),
        ("Mete ensayo de coro el jueves de 7 a 8:30 PM.", "Ensayo de coro", "2026-04-23T19:00:00-06:00", "2026-04-23T20:30:00-06:00", "truncated"),
        ("Programa corte de cabello el sábado 12–12:45 PM.", "Corte de cabello", "2026-04-25T12:00:00-06:00", "2026-04-25T12:45:00-06:00", "missing_end"),
        ("Fija llamada con banco el martes 9–9:30 AM.", "Llamada con banco", "2026-04-21T09:00:00-06:00", "2026-04-21T09:30:00-06:00", "reversed_iso"),
        ("Borra el evento EV5 del calendario.", "Borrar EV5", "2026-04-27T10:00:00-06:00", "2026-04-27T10:30:00-06:00", "del_no_ref"),
        ("Vincula la tarea T4 con el evento EV2.", "Vincular T4", "2026-04-28T11:00:00-06:00", "2026-04-28T11:30:00-06:00", "link_no_ev"),
    ]
    for idx, (q, title, s_iso, e_iso, mode) in enumerate(cal_bad_es, 1):
        d_s = s_iso[:10]
        hist = [
            {"role": "assistant", "tool_calls": [{"id": f"hs{idx}t", "type": "function", "function": {"name": "list_today_tasks", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": f"hs{idx}t", "name": "list_today_tasks", "content": json.dumps({"date": d_s, "currentTimeISO": f"{d_s}T08:00:00-06:00", "taskCount": 0, "tasks": []})},
            {"role": "assistant", "tool_calls": [{"id": f"hs{idx}c", "type": "function", "function": {"name": "list_calendar_events", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": f"hs{idx}c", "name": "list_calendar_events", "content": json.dumps({"calendars": [{"ref": "CAL1", "name": "Personal", "provider": "apple", "writable": True, "isPrimary": True}], "eventCount": 0, "events": []})},
        ]
        if mode == "del_no_ref":
            good_ops = json.dumps([{"op": "delete_event", "ref": "EV5"}], ensure_ascii=False)
            bad_ops = json.dumps([{"op": "delete_event"}], ensure_ascii=False)
        elif mode == "link_no_ev":
            good_ops = json.dumps([{"op": "link_task", "taskRef": "T4", "eventRef": "EV2"}], ensure_ascii=False)
            bad_ops = json.dumps([{"op": "link_task", "taskRef": "T4"}], ensure_ascii=False)
        else:
            good_ops = json.dumps([{"op": "create_event", "title": title, "startISO": s_iso, "endISO": e_iso}], ensure_ascii=False)
            if mode == "truncated":
                bad_ops = f'[{{"op":"create_event","title":"{title}","startISO":"{s_iso}"'
            elif mode == "missing_end":
                bad_ops = json.dumps([{"op": "create_event", "title": title, "startISO": s_iso}], ensure_ascii=False)
            elif mode == "reversed_iso":
                bad_ops = json.dumps([{"op": "create_event", "title": title, "startISO": e_iso, "endISO": s_iso}], ensure_ascii=False)
            elif mode == "missing_tz":
                bad_ops = json.dumps([{"op": "create_event", "title": title, "startISO": s_iso[:-6], "endISO": e_iso[:-6]}], ensure_ascii=False)
            else:
                bad_ops = json.dumps([{"op": "new_event", "title": title, "startISO": s_iso, "endISO": e_iso}], ensure_ascii=False)
        _add(f"DPO-CAL-ES-{idx:02d}", "invalid_calendar_nested_json", "es-MX", "companion", "Spanish",
             "CURRENT TIME: Tuesday, April 14, 2026 at 8:00 AM (America/Mexico_City)", q,
             [
                 {"role": "assistant", "tool_calls": [{"id": f"ps{idx}a", "type": "function", "function": {"name": "propose_calendar_changes", "arguments": json.dumps({"planTitle": title, "operations_json": good_ops}, ensure_ascii=False)}}]},
                 {"role": "tool", "tool_call_id": f"ps{idx}a", "name": "propose_calendar_changes", "content": json.dumps({"status": "changes_preview_ready", "planTitle": title, "operationCount": 1, "summary": title}, ensure_ascii=False)},
                 {"role": "assistant", "content": f"Preparé \"{title}\" en tu calendario Personal para confirmar con un toque."},
             ],
             [{"role": "assistant", "tool_calls": [{"id": f"ps{idx}r", "type": "function", "function": {"name": "propose_calendar_changes", "arguments": json.dumps({"planTitle": title, "operations_json": bad_ops}, ensure_ascii=False)}}]}],
             history=hist)

    # 3. no_tool_false_positive (20 pairs)
    nt_en = [
        ("My mood feels like gloomy weather today and I just need a pause.", "warm", "get_weather",
         "Heavy gray days wear on your energy. Take a quiet breather before worrying about anything else."),
        ("I'm venting about my crowded calendar—please don't edit or check it.", "warm", "list_calendar_events",
         "A packed week leaves very little breathing room. Give yourself a few calm minutes tonight."),
        ("Funny idiom: 'clean slate' always sounds nicer than my actual inbox.", "companion", "get_workspace_snapshot",
         "A fresh page always feels lighter than a backlog. Start with whatever small piece feels easiest when you're ready."),
        ("Don't add tasks—just tell me why two-minute habits stick better.", "companion", "create_task",
         "Tiny habits lower friction so your brain stops resisting the start. Once begun, momentum carries you further."),
        ("I missed every single goal on my list and feel awful.", "warm", "list_today_tasks",
         "Falling behind on a tough day doesn't erase your effort. Let tonight be about rest instead of scorekeeping."),
        ("No tools needed: is Sunday evening planning calming or stressful?", "companion", "list_calendar_events",
         "A light ten-minute sketch on Sunday feels calming for most people; rigid hour-by-hour packing tends to backfire."),
        ("Why do storms make me crave organizing my pantry?", "companion", "get_weather",
         "Staying indoors with steady rain creates a cozy urge to tidy your nest and feel grounded."),
        ("Just chatting: how do you keep morning routines from feeling robotic?", "companion", "create_action_plan",
         "Leave a tiny swap option in the routine—stretching or a short walk—so it serves your mood rather than boxing you in."),
        ("I'm exhausted from switching tasks all afternoon, no planning please.", "warm", "list_today_tasks",
         "Context switching drains focus faster than deep work. Step away from screens for ten minutes and let your head clear."),
        ("Thanks for keeping things simple earlier, appreciate you.", "companion", "get_workspace_snapshot",
         "Anytime! Reach back whenever you want a hand sorting things out."),
    ]
    for idx, (q, pers, fp_tool, good_reply) in enumerate(nt_en, 1):
        _add(f"DPO-NT-EN-{idx:02d}", "no_tool_false_positive", "en-US", pers, "English",
             "CURRENT TIME: Wednesday, April 15, 2026 at 5:30 PM (America/New_York)", q,
             [{"role": "assistant", "content": good_reply}],
             [{"role": "assistant", "tool_calls": [{"id": f"nt{idx}", "type": "function", "function": {"name": fp_tool, "arguments": "{}"}}]}])

    nt_es = [
        ("Hoy amanecí con ánimo de tormenta y cero ganas de abrir mi lista.", "warm", "get_weather",
         "Hay mañanas que pesan más de lo normal. Respira hondo un momento y date permiso de arrancar despacio."),
        ("Solo me quiero desahogar de lo saturada que traigo la agenda, no la toques.", "warm", "list_calendar_events",
         "Cuando todo se empalma cuesta recuperar aire. Regálate unos minutos sin notificaciones para bajar el ritmo."),
        ("En plan charla: ¿sirve más una libreta física o una app de listas?", "companion", "get_workspace_snapshot",
         "El papel brilla para despejar ideas rápido, mientras que lo digital ayuda cuando necesitas recordatorios y mover pendientes."),
        ("No me crees ninguna tarea; solo dime un consejo para dormir mejor.", "companion", "create_task",
         "Apagar pantallas media hora antes y bajar la luz ayuda a que el cuerpo entre en modo descanso con naturalidad."),
        ("No completé nada de mi día y siento que fallé otra vez.", "warm", "list_today_tasks",
         "Un día difícil no borra lo que sí sostienes. Descansa hoy y mañana vuelves a empezar desde un paso chiquito."),
        ("Sin abrir herramientas: ¿por qué decimos 'al mal tiempo buena cara'?", "companion", "get_weather",
         "Es un refrán tradicional que anima a sostener serenidad cuando las cosas se complican."),
        ("Solo conversando: ¿cuántos hábitos conviene intentar a la vez?", "companion", "create_action_plan",
         "Elegir uno solo a la vez suele dar mejores resultados porque no divide tu atención ni te agota la fuerza de voluntad."),
        ("Me cansé muchísimo de las juntas seguidas hoy, no me organices nada.", "warm", "list_calendar_events",
         "Encadenar juntas sin pausa drena rápido. Cierra el día con algo ligero que te devuelva calma."),
        ("¿Qué opinas de agrupar mandados por colonia? Pura duda teórica.", "companion", "get_workspace_snapshot",
         "Agrupar por zona ahorra traslados y reduce la fricción mental de andar cruzando la ciudad."),
        ("Mil gracias por escucharme hace rato, ya voy más tranquila.", "companion", "list_today_tasks",
         "Con gusto. Aquí sigo cuando necesites ayuda o quieras platicar otro minuto."),
    ]
    for idx, (q, pers, fp_tool, good_reply) in enumerate(nt_es, 1):
        _add(f"DPO-NT-ES-{idx:02d}", "no_tool_false_positive", "es-MX", pers, "Spanish",
             "CURRENT TIME: Wednesday, April 15, 2026 at 5:30 PM (America/Mexico_City)", q,
             [{"role": "assistant", "content": good_reply}],
             [{"role": "assistant", "tool_calls": [{"id": f"nts{idx}", "type": "function", "function": {"name": fp_tool, "arguments": "{}"}}]}])

    # 4. rare_ws_ops_error (20 pairs)
    ws_en = [
        ("Delete list L3 and move its tasks to L1.", [{"op": "delete_list", "ref": "L3", "targetListRef": "L1"}], [{"op": "delete_list", "ref": "L99"}]),
        ("Merge T2 into T1 as \"Buy coffee\".", [{"op": "merge_tasks", "ref": "T1", "secondaryRefs": ["T2"], "title": "Buy coffee"}], [{"op": "merge_tasks", "ref": "T1"}]),
        ("Turn T1 into a morning routine.", [{"op": "convert_to_routine", "ref": "T1", "title": "Morning stretch"}], [{"op": "convert_to_routine"}]),
        ("Reorder T3 ahead of T1 and T2.", [{"op": "reorder_tasks", "secondaryRefs": ["T3", "T1", "T2"]}], [{"op": "reorder_tasks", "ref": "T3"}]),
        ("Rename list L1 to Home Admin.", [{"op": "update_list", "ref": "L1", "name": "Home Admin"}], [{"op": "update_list", "ref": "L9"}]),
        ("Delete obsolete task T2.", [{"op": "delete_task", "ref": "T2"}], [{"op": "delete_task", "ref": "T99"}]),
        ("Reopen completed task T1.", [{"op": "reopen_task", "ref": "T1"}], [{"op": "reopen_task"}]),
        ("Pin list L2.", [{"op": "update_list", "ref": "L2", "isPinned": True}], [{"op": "update_list", "isPinned": True}]),
        ("Move T2 to L2.", [{"op": "move_task", "ref": "T2", "targetListRef": "L2"}], [{"op": "move_task", "ref": "T2"}]),
        ("Add subtasks to T1 inside proposal.", [{"op": "add_subtasks", "ref": "T1", "steps": ["Draft", "Review"]}], [{"op": "add_subtasks", "ref": "T1"}]),
    ]
    snap_en = {"listCount": 3, "lists": [{"ref": "L1", "name": "Work"}, {"ref": "L2", "name": "Home"}, {"ref": "L3", "name": "Old"}],
               "taskCount": 3, "tasks": [{"ref": "T1", "title": "One", "listRef": "L1", "durationMinutes": 20, "sectionRaw": "morning", "isCompleted": False},
                                         {"ref": "T2", "title": "Two", "listRef": "L2", "durationMinutes": 15, "sectionRaw": "day", "isCompleted": False},
                                         {"ref": "T3", "title": "Three", "listRef": "L1", "durationMinutes": 10, "sectionRaw": "evening", "isCompleted": False}]}
    for idx, (q, good_ops, bad_ops) in enumerate(ws_en, 1):
        hist = [
            {"role": "assistant", "tool_calls": [{"id": f"ws{idx}", "type": "function", "function": {"name": "get_workspace_snapshot", "arguments": json.dumps({"scope": "active"})}}]},
            {"role": "tool", "tool_call_id": f"ws{idx}", "name": "get_workspace_snapshot", "content": json.dumps(snap_en)},
        ]
        _add(f"DPO-WS-EN-{idx:02d}", "rare_ws_ops_error", "en-US", "companion", "English",
             "CURRENT TIME: Thursday, April 16, 2026 at 10:00 AM (America/Chicago)", q,
             [
                 {"role": "assistant", "tool_calls": [{"id": f"wp{idx}a", "type": "function", "function": {"name": "propose_workspace_changes", "arguments": json.dumps({"planTitle": "Workspace edit", "operations_json": json.dumps(good_ops)})}}]},
                 {"role": "tool", "tool_call_id": f"wp{idx}a", "name": "propose_workspace_changes", "content": json.dumps({"status": "changes_preview_ready", "planTitle": "Workspace edit", "operationCount": len(good_ops), "summary": good_ops[0]["op"]})},
                 {"role": "assistant", "content": "Prepared that workspace edit using your exact snapshot refs for 1-tap confirmation."},
             ],
             [{"role": "assistant", "tool_calls": [{"id": f"wp{idx}r", "type": "function", "function": {"name": "propose_workspace_changes", "arguments": json.dumps({"planTitle": "Workspace edit", "operations_json": json.dumps(bad_ops)})}}]}],
             history=hist)

    ws_es = [
        ("Quita la carpeta L3 después de trasladar sus pendientes a L1.", [{"op": "delete_list", "ref": "L3", "targetListRef": "L1"}], [{"op": "delete_list", "ref": "L99"}]),
        ("Fusiona T2 con T1 como \"Comprar café\".", [{"op": "merge_tasks", "ref": "T1", "secondaryRefs": ["T2"], "title": "Comprar café"}], [{"op": "merge_tasks", "ref": "T1"}]),
        ("Convierte T1 en rutina de mañana.", [{"op": "convert_to_routine", "ref": "T1", "title": "Estiramiento"}], [{"op": "convert_to_routine"}]),
        ("Reordena T3 antes de T1 y T2.", [{"op": "reorder_tasks", "secondaryRefs": ["T3", "T1", "T2"]}], [{"op": "reorder_tasks", "ref": "T3"}]),
        ("Renombra la lista L1 a Finanzas Casa.", [{"op": "update_list", "ref": "L1", "name": "Finanzas Casa"}], [{"op": "update_list", "ref": "L9"}]),
        ("Borra la tarea vieja T2.", [{"op": "delete_task", "ref": "T2"}], [{"op": "delete_task", "ref": "T99"}]),
        ("Vuelve a dejar abierta T1 porque aún falta revisarla.", [{"op": "reopen_task", "ref": "T1"}], [{"op": "reopen_task"}]),
        ("Fija la lista L2 arriba.", [{"op": "update_list", "ref": "L2", "isPinned": True}], [{"op": "update_list", "isPinned": True}]),
        ("Mueve T2 a L2.", [{"op": "move_task", "ref": "T2", "targetListRef": "L2"}], [{"op": "move_task", "ref": "T2"}]),
        ("Agrega subtareas a T1 dentro de la propuesta.", [{"op": "add_subtasks", "ref": "T1", "steps": ["Borrador", "Revisión"]}], [{"op": "add_subtasks", "ref": "T1"}]),
    ]
    for idx, (q, good_ops, bad_ops) in enumerate(ws_es, 1):
        hist = [
            {"role": "assistant", "tool_calls": [{"id": f"wss{idx}", "type": "function", "function": {"name": "get_workspace_snapshot", "arguments": json.dumps({"scope": "active"})}}]},
            {"role": "tool", "tool_call_id": f"wss{idx}", "name": "get_workspace_snapshot", "content": json.dumps(snap_en)},
        ]
        _add(f"DPO-WS-ES-{idx:02d}", "rare_ws_ops_error", "es-MX", "companion", "Spanish",
             "CURRENT TIME: Thursday, April 16, 2026 at 10:00 AM (America/Mexico_City)", q,
             [
                 {"role": "assistant", "tool_calls": [{"id": f"wps{idx}a", "type": "function", "function": {"name": "propose_workspace_changes", "arguments": json.dumps({"planTitle": "Ajuste de listas", "operations_json": json.dumps(good_ops, ensure_ascii=False)}, ensure_ascii=False)}}]},
                 {"role": "tool", "tool_call_id": f"wps{idx}a", "name": "propose_workspace_changes", "content": json.dumps({"status": "changes_preview_ready", "planTitle": "Ajuste de listas", "operationCount": len(good_ops), "summary": good_ops[0]["op"]}, ensure_ascii=False)},
                 {"role": "assistant", "content": "Dejé lista la edición usando las referencias exactas de tu snapshot para confirmar con un toque."},
             ],
             [{"role": "assistant", "tool_calls": [{"id": f"wps{idx}r", "type": "function", "function": {"name": "propose_workspace_changes", "arguments": json.dumps({"planTitle": "Ajuste de listas", "operations_json": json.dumps(bad_ops, ensure_ascii=False)}, ensure_ascii=False)}}]}],
             history=hist)

    return pairs
