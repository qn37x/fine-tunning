"""Generation orchestrator, media map-reduce pipeline, export, and safe merge."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
from typing import Any, Sequence

from dataset_gen.agy_client import AgyClient, DEFAULT_MODEL
from dataset_gen.contracts import (
    BATCH_VISION_SYSTEM_PROMPT,
    CALENDAR_OPS,
    CALENDAR_PROVIDERS,
    COLOR_PALETTE,
    GAP_SCENARIOS,
    MODEL_PROFILE,
    TOOL_ALLOWED_ARGS,
    TOOL_ERROR_MESSAGES,
    TOOL_REQUIRED_ARGS,
    TOOL_SPECS,
    VALID_BRANDS,
    VALID_DEVICE_LANGUAGES,
    VALID_PERSONAS,
    VALID_PRIORITIES,
    VALID_SCOPES,
    VALID_SECTIONS,
    WORKSPACE_OPS,
    build_batch_extraction_prompt,
    build_consolidated_vision_prompt,
    get_generation_json_schema,
    get_system_prompt,
)
from dataset_gen.media import (
    MediaAsset,
    SUPPORTED_IMAGE_EXTENSIONS,
    effective_image_long_edge,
    generate_synthetic_image,
    image_batches,
    ingest_media_directory,
    should_use_batched_vision,
)
from dataset_gen.validator import (
    DedupeIndex,
    convert_arguments_format,
    messages_hash,
    record_hash,
    unwrap_record,
    validate_record,
)

VALID_LANGUAGES: tuple[str, ...] = ("en", "es", "both")
VALID_SPLITS: tuple[str, ...] = ("train", "valid", "test")
VALID_MEDIA_MODES: tuple[str, ...] = (
    "vlm_direct",
    "vlm_map_reduce_batch",
    "vlm_map_reduce_consolidate",
)

_SYNTHETIC_SEED_SCENES: tuple[dict[str, Any], ...] = (
    {
        "scene_type": "sticky_note",
        "title_en": "Morning Errands",
        "title_es": "Pendientes de Mañana",
        "items_en": ["Pay water bill", "Call dentist", "Pick up dry cleaning"],
        "items_es": ["Pagar recibo de agua", "Llamar al dentista", "Recoger tintorería"],
        "hint_en": "Extract these sticky note tasks for today.",
        "hint_es": "Extrae estas tareas de la nota adhesiva para hoy.",
    },
    {
        "scene_type": "errand_receipt",
        "title_en": "Hardware & Groceries",
        "title_es": "Ferretería y Súper",
        "items_en": ["Buy LED bulbs", "Oat milk", "Coffee beans", "AA batteries"],
        "items_es": ["Comprar focos LED", "Leche de avena", "Café en grano", "Pilas AA"],
        "hint_en": "",
        "hint_es": "",
    },
    {
        "scene_type": "notebook_list",
        "title_en": "Project Prep",
        "title_es": "Preparar Proyecto",
        "items_en": ["Draft outline", "Send review invite", "Update budget sheet", "Book room"],
        "items_es": ["Redactar esquema", "Enviar invitación", "Actualizar presupuesto", "Reservar sala"],
        "hint_en": "Organize tasks across these photos into a plan.",
        "hint_es": "Organiza las tareas de estas fotos en un plan.",
    },
    {
        "scene_type": "calendar_schedule",
        "title_en": "Today Blocks",
        "title_es": "Bloques de Hoy",
        "items_en": ["Team standup", "Client sync", "Lunch break", "Deep work"],
        "items_es": ["Daily equipo", "Junta cliente", "Comida", "Trabajo enfocado"],
        "hint_en": "Review my calendar photos and schedule open tasks.",
        "hint_es": "Revisa mis fotos de calendario y agenda tareas pendientes.",
    },
    {
        "scene_type": "whiteboard_plan",
        "title_en": "Weekly Sprint",
        "title_es": "Sprint Semanal",
        "items_en": ["Audit onboarding", "Fix empty states", "Record demo", "QA signoff"],
        "items_es": ["Auditar onboarding", "Corregir estados vacíos", "Grabar demo", "Validación QA"],
        "hint_en": "Turn this whiteboard into structured tasks.",
        "hint_es": "Convierte este pizarrón en tareas estructuradas.",
    },
    {
        "scene_type": "sticky_note",
        "title_en": "Car Maintenance",
        "title_es": "Servicio del Auto",
        "items_en": ["Schedule oil change", "Check tire pressure", "Renew insurance card"],
        "items_es": ["Agendar cambio de aceite", "Revisar presión de llantas", "Renovar póliza"],
        "hint_en": "Put these car reminders on my list for the week.",
        "hint_es": "Pasa estos recordatorios del auto a mi lista de la semana.",
    },
    {
        "scene_type": "notebook_list",
        "title_en": "Apartment Move",
        "title_es": "Mudanza Depa",
        "items_en": ["Label kitchen boxes", "Transfer internet service", "Photograph empty walls", "Book elevator"],
        "items_es": ["Etiquetar cajas cocina", "Cambiar servicio de internet", "Fotos de paredes vacías", "Apartar elevador"],
        "hint_en": "Break down this moving checklist with realistic durations.",
        "hint_es": "Desglosa esta lista de mudanza con duraciones realistas.",
    },
    {
        "scene_type": "whiteboard_plan",
        "title_en": "Podcast Launch",
        "title_es": "Lanzamiento Podcast",
        "items_en": ["Finalize show notes", "Edit intro audio", "Upload cover art", "Schedule teaser post"],
        "items_es": ["Cerrar notas del episodio", "Editar audio de intro", "Subir portada", "Programar avance"],
        "hint_en": "Create an action plan from this podcast board.",
        "hint_es": "Arma un plan de acción desde este pizarrón del podcast.",
    },
    {
        "scene_type": "calendar_schedule",
        "title_en": "Clinic Shift",
        "title_es": "Turno Clínica",
        "items_en": ["08:30 Triage rounds", "11:00 Lab review", "14:00 Patient follow-ups", "16:30 Chart sign-off"],
        "items_es": ["08:30 Pase de visita", "11:00 Revisar estudios", "14:00 Seguimiento pacientes", "16:30 Firmar notas"],
        "hint_en": "Find an open 30-minute slot for supply inventory.",
        "hint_es": "Encuentra un hueco libre de 30 minutos para inventario de insumos.",
    },
    {
        "scene_type": "errand_receipt",
        "title_en": "Meal Prep Basket",
        "title_es": "Prep de Comidas",
        "items_en": ["Brown rice", "Bell peppers", "Greek yogurt", "Chickpeas", "Olive oil"],
        "items_es": ["Arroz integral", "Pimientos", "Yogur griego", "Garbanzos", "Aceite de oliva"],
        "hint_en": "Turn this shopping note into one concise grocery task.",
        "hint_es": "Convierte esta nota de compras en una sola tarea concreta.",
    },
    {
        "scene_type": "sticky_note",
        "title_en": "Tax Filing Docs",
        "title_es": "Documentos Fiscales",
        "items_en": ["Download bank PDFs", "Gather clinic receipts", "Email accountant"],
        "items_es": ["Descargar estados PDF", "Reunir recibos médicos", "Enviar correo al contador"],
        "hint_en": "",
        "hint_es": "",
    },
    {
        "scene_type": "notebook_list",
        "title_en": "Midterm Study Plan",
        "title_es": "Estudio Parciales",
        "items_en": ["Summarize chapters 4-5", "Solve practice exam", "Review flashcards", "Ask TA about problem 7"],
        "items_es": ["Resumir capítulos 4 y 5", "Resolver examen prueba", "Repasar tarjetas", "Preguntar duda problema 7"],
        "hint_en": "Prioritize these study items with low/medium/high tags.",
        "hint_es": "Prioriza estos temas de estudio usando baja, media y alta.",
    },
    {
        "scene_type": "whiteboard_plan",
        "title_en": "Bakery Weekend Menu",
        "title_es": "Menú Fin de Semana",
        "items_en": ["Restock almond flour", "Test cardamom bun glaze", "Print price cards", "Confirm Saturday pickup"],
        "items_es": ["Surtir harina de almendra", "Probar glaseado cardamomo", "Imprimir etiquetas", "Confirmar pedidos sábado"],
        "hint_en": "Organize this kitchen prep board into a 4-task plan.",
        "hint_es": "Organiza este pizarrón de cocina en un plan de 4 tareas.",
    },
    {
        "scene_type": "calendar_schedule",
        "title_en": "Family Saturday",
        "title_es": "Sábado Familiar",
        "items_en": ["09:00 Soccer game", "12:00 Grandma lunch", "15:30 Free window", "18:00 Birthday dinner"],
        "items_es": ["09:00 Partido fútbol", "12:00 Comida abuela", "15:30 Espacio libre", "18:00 Cena cumpleaños"],
        "hint_en": "Slot wrapping the gift into the afternoon gap.",
        "hint_es": "Acomoda envolver el regalo en el espacio libre de la tarde.",
    },
    {
        "scene_type": "errand_receipt",
        "title_en": "Pet Vet Checklist",
        "title_es": "Lista Veterinario",
        "items_en": ["Vaccination booklet", "Flea refill", "Nail trim", "Ask about diet change"],
        "items_es": ["Cartilla vacunación", "Refuerzo antipulgas", "Corte de uñas", "Preguntar cambio dieta"],
        "hint_en": "Make one vet visit task with these items as subtasks.",
        "hint_es": "Crea una tarea de veterinario con estos puntos como subtareas.",
    },
    {
        "scene_type": "sticky_note",
        "title_en": "Design Critique Follow-ups",
        "title_es": "Ajustes de Diseño",
        "items_en": ["Increase button contrast", "Fix mobile header wrap", "Export SVG icons"],
        "items_es": ["Subir contraste botón", "Arreglar salto header móvil", "Exportar íconos SVG"],
        "hint_en": "Add this critique note as tasks without inventing extra work.",
        "hint_es": "Agrega esta nota de crítica sin inventar tareas extra.",
    },
    {
        "scene_type": "notebook_list",
        "title_en": "Travel Packing (Lisbon)",
        "title_es": "Maleta Viaje (Oaxaca)",
        "items_en": ["Passport copy", "EU plug adapter", "Light rain jacket", "Download offline maps"],
        "items_es": ["Copia identificación", "Cargador portátil", "Chamarra ligera", "Descargar mapas sin red"],
        "hint_en": "",
        "hint_es": "",
    },
    {
        "scene_type": "whiteboard_plan",
        "title_en": "Home Network Upgrade",
        "title_es": "Mejora Red de Casa",
        "items_en": ["Measure attic cable run", "Label patch panel", "Set guest VLAN", "Backup router config"],
        "items_es": ["Medir cableado techo", "Etiquetar panel", "Crear red invitados", "Respaldar router"],
        "hint_en": "Structure this home lab board with realistic effort estimates.",
        "hint_es": "Estructura este pizarrón técnico con estimaciones realistas.",
    },
    {
        "scene_type": "calendar_schedule",
        "title_en": "Remote Engineering Day",
        "title_es": "Día Remoto Ingeniería",
        "items_en": ["09:30 Arch review", "11:00 PR triage", "13:00 Lunch", "15:00 Demo rehearsal"],
        "items_es": ["09:30 Revisión arq", "11:00 Triaje PRs", "13:00 Comida", "15:00 Ensayo demo"],
        "hint_en": "Check if a 90-minute refactor fits without overlapping.",
        "hint_es": "Revisa si cabe una refactorización de 90 minutos sin empalmar.",
    },
    {
        "scene_type": "errand_receipt",
        "title_en": "Backyard Garden Run",
        "title_es": "Vivero y Jardín",
        "items_en": ["Potting soil bag", "Basil seedlings", "Watering can spout", "Garden gloves"],
        "items_es": ["Bolsa tierra negra", "Plantas albahaca", "Boquilla regadera", "Guantes jardinería"],
        "hint_en": "Save this nursery list for Saturday morning.",
        "hint_es": "Guarda esta lista del vivero para el sábado por la mañana.",
    },
    {
        "scene_type": "sticky_note",
        "title_en": "Freelance Admin",
        "title_es": "Admin Freelance",
        "items_en": ["Send invoice #104", "Follow up on deposit", "Archive signed NDA"],
        "items_es": ["Enviar factura #104", "Confirmar anticipo", "Archivar contrato firmado"],
        "hint_en": "Add these admin follow-ups cleanly.",
        "hint_es": "Registra estos pendientes administrativos.",
    },
    {
        "scene_type": "notebook_list",
        "title_en": "Half-Marathon Training",
        "title_es": "Plan Medio Maratón",
        "items_en": ["Easy 5K run", "Foam roll calves", "Buy electrolyte packets", "Track Sunday pace"],
        "items_es": ["Trote suave 5K", "Estirar pantorrillas", "Comprar electrolitos", "Registrar ritmo domingo"],
        "hint_en": "Turn this training log into actionable reminders.",
        "hint_es": "Convierte esta bitácora de entrenamiento en recordatorios claros.",
    },
    {
        "scene_type": "whiteboard_plan",
        "title_en": "Workshop Facilitation",
        "title_es": "Taller de Equipo",
        "items_en": ["Print agenda sheets", "Test projector HDMI", "Prepare breakout timers", "Collect feedback form"],
        "items_es": ["Imprimir agendas", "Probar proyector HDMI", "Preparar cronómetros", "Compartir encuesta final"],
        "hint_en": "",
        "hint_es": "",
    },
    {
        "scene_type": "calendar_schedule",
        "title_en": "Teacher Prep Block",
        "title_es": "Preparación Clase",
        "items_en": ["08:00 Period 1", "10:15 Prep period", "12:30 Faculty lunch", "14:00 Lab setup"],
        "items_es": ["08:00 Primera hora", "10:15 Hora libre", "12:30 Comida docentes", "14:00 Montar laboratorio"],
        "hint_en": "Schedule grading 20 essays in the prep period if it fits.",
        "hint_es": "Agenda calificar 20 ensayos en la hora libre si alcanza.",
    },
    {
        "scene_type": "errand_receipt",
        "title_en": "Pharmacy & Pantry",
        "title_es": "Farmacia y Despensa",
        "items_en": ["Allergy tablets", "Band-aids", "Whole-wheat pasta", "Canned tomatoes"],
        "items_es": ["Tabletas alergia", "Curitas", "Pasta integral", "Tomate en lata"],
        "hint_en": "Capture these errands for my evening run.",
        "hint_es": "Captura estos pendientes para mi vuelta de la tarde.",
    },
)


def _validate_safe_path(value: str | Path, name: str) -> Path:
    """Validate path string/Path without NUL bytes or '..' traversal components."""
    if isinstance(value, Path):
        text = str(value)
    elif isinstance(value, str):
        text = value
    else:
        raise ValueError(f"{name} must be a str or Path, got {type(value).__name__}")
    if "\x00" in text or not text.strip():
        raise ValueError(f"{name} must be a non-empty path without NUL bytes")
    path_obj = Path(text)
    normalized_parts = text.replace("\\", "/").split("/")
    if ".." in path_obj.parts or ".." in normalized_parts:
        raise ValueError(f"{name} contains forbidden path traversal '..': {text!r}")
    return path_obj


def _validate_positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _validate_common_options(
    *,
    language: str,
    brand: str,
    split: str,
    allow_test: bool,
) -> None:
    if language not in VALID_LANGUAGES:
        raise ValueError(f"Unsupported language {language!r}; expected one of {VALID_LANGUAGES}")
    if brand not in VALID_BRANDS:
        raise ValueError(f"Unsupported brand {brand!r}; expected one of {VALID_BRANDS}")
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported split {split!r}; expected one of {VALID_SPLITS}")
    if split == "test" and not allow_test:
        raise ValueError("Refusing to target 'test' split unless allow_test=True")


def _atomic_write_text(dest_path: Path, text: str) -> None:
    """Write UTF-8 LF text atomically using a temp file in the destination directory."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    existing_mode: int | None = None
    if dest_path.exists() and not dest_path.is_symlink():
        existing_mode = stat.S_IMODE(dest_path.stat().st_mode)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dest_path.parent),
        prefix=f".tmp_{dest_path.stem}_",
        suffix=dest_path.suffix or ".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if existing_mode is not None:
            os.chmod(tmp_path, existing_mode)
        os.replace(tmp_path, dest_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _split_lf_lines(raw: str) -> list[str]:
    """Split JSONL text strictly on LF without splitting U+2028/U+2029 inside JSON strings."""
    if not raw:
        return []
    lines = raw.split("\n")
    if raw.endswith("\n"):
        lines.pop()
    return lines


def _atomic_write_json(dest_path: Path, payload: Any) -> None:
    _atomic_write_text(
        dest_path,
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )


def _atomic_append_jsonl(dest_path: Path, new_rows: Sequence[dict[str, Any]]) -> None:
    """Append JSONL records atomically by rewriting existing lines + new lines via os.replace."""
    if not new_rows:
        return
    existing_lines: list[str] = []
    if dest_path.exists():
        raw = dest_path.read_text(encoding="utf-8")
        existing_lines = [line for line in _split_lf_lines(raw) if line.strip()]
    appended_lines = [json.dumps(row, ensure_ascii=False) for row in new_rows]
    combined = "\n".join(existing_lines + appended_lines) + "\n"
    _atomic_write_text(dest_path, combined)


def _read_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    raw = path.read_text(encoding="utf-8")
    for line_no, line in enumerate(_split_lf_lines(raw), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{line_no}: expected JSON object, got {type(obj).__name__}")
        records.append(obj)
    return records


def _build_dedupe_index(
    corpus_dir: Path,
    *,
    output_dir: Path | None = None,
    include_synthetic_manifest: bool = False,
) -> tuple[DedupeIndex, set[str]]:
    """Load DedupeIndex (non-batch records) and exact hashes (vlm_map_reduce_batch)."""
    index = DedupeIndex(ngram_size=3, track_ngrams=True)
    batch_hashes: set[str] = set()
    candidates: list[Path] = [
        corpus_dir / "train_clean.jsonl",
        corpus_dir / "valid_clean.jsonl",
        corpus_dir / "test_clean.jsonl",
        corpus_dir / "rejected_examples.jsonl",
    ]
    if include_synthetic_manifest:
        candidates.append(corpus_dir / "synthetic_examples.jsonl")
    if output_dir is not None:
        candidates.extend(
            [
                output_dir / "text_examples.jsonl",
                output_dir / "media_examples.jsonl",
            ]
        )
    for file_path in candidates:
        if not file_path.exists() or not file_path.is_file():
            continue
        for line_no, obj in enumerate(_read_jsonl_records(file_path), start=1):
            unwrapped = unwrap_record(obj)
            if unwrapped.get("modality") == "vlm_map_reduce_batch":
                batch_hashes.add(record_hash(unwrapped))
                batch_hashes.add(messages_hash(unwrapped))
            else:
                index.add_record(obj, source=f"{file_path.name}:{line_no}")
    return index, batch_hashes


def _collect_existing_synthetic_ids(*paths: Path) -> set[str]:
    ids: set[str] = set()
    for path in paths:
        if not path.exists() or not path.is_file():
            continue
        for line in _split_lf_lines(path.read_text(encoding="utf-8")):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("synthetic_id"), str):
                ids.add(obj["synthetic_id"])
    return ids


def _next_synthetic_id(prefix: str, existing_ids: set[str]) -> str:
    idx = 1
    while True:
        candidate = f"{prefix}-{idx:04d}"
        if candidate not in existing_ids:
            existing_ids.add(candidate)
            return candidate
        idx += 1


def _device_languages_for_option(language: str) -> tuple[str, ...]:
    if language == "en":
        return ("English",)
    if language == "es":
        return ("Spanish",)
    return VALID_DEVICE_LANGUAGES


def _brand_display_name(brand: str) -> str:
    return "Neblii" if brand == "neblii" else "Livii"


def _format_tool_specs_block() -> str:
    lines: list[str] = []
    for spec in TOOL_SPECS:
        fn = spec["function"]
        name = fn["name"]
        req = sorted(TOOL_REQUIRED_ARGS[name])
        allowed = sorted(TOOL_ALLOWED_ARGS[name])
        lines.append(
            f"- {name}: required={req}, allowed={allowed} — {fn['description']}"
        )
    return "\n".join(lines)


def _format_workspace_ops_block() -> str:
    lines: list[str] = []
    for op_name, spec in WORKSPACE_OPS.items():
        req = sorted(spec["required"])
        allowed = sorted(spec["allowed"])
        lines.append(f"- {op_name}: required={req}, allowed={allowed}")
    return "\n".join(lines)


def _format_calendar_ops_block() -> str:
    lines: list[str] = []
    for op_name, spec in CALENDAR_OPS.items():
        req = sorted(spec["required"])
        allowed = sorted(spec["allowed"])
        lines.append(f"- {op_name}: required={req}, allowed={allowed}")
    return "\n".join(lines)


def _validate_list_typed_fields(obj: dict[str, Any]) -> list[str]:
    """Ensure list-typed fields never contain bare str and image paths have no traversal."""
    errors: list[str] = []
    rec = unwrap_record(obj)

    if "images" in rec:
        imgs = rec["images"]
        if not isinstance(imgs, list):
            errors.append("'images' must be a list of paths, not bare str/scalar")
        else:
            for idx, item in enumerate(imgs):
                if isinstance(item, str) and (".." in Path(item).parts or ".." in item.replace("\\", "/").split("/")):
                    errors.append(f"images[{idx}] contains forbidden path traversal '..'")

    messages = rec.get("messages")
    if not isinstance(messages, list):
        return errors

    for msg_idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        if "images" in msg:
            m_imgs = msg["images"]
            if not isinstance(m_imgs, list):
                errors.append(f"messages[{msg_idx}].images must be a list, not bare str/scalar")
        tool_calls = msg.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            if not isinstance(fn, dict):
                continue
            tool_name = fn.get("name")
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    continue
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                continue
            if not isinstance(args, dict):
                continue

            if tool_name == "create_task" and "subtasks" in args:
                if not isinstance(args["subtasks"], list) or not all(isinstance(s, str) for s in args["subtasks"]):
                    errors.append(f"messages[{msg_idx}] create_task.subtasks must be a list of strings")
            if tool_name == "add_subtasks_to_task" and "steps" in args:
                if not isinstance(args["steps"], list) or not all(isinstance(s, str) for s in args["steps"]):
                    errors.append(f"messages[{msg_idx}] add_subtasks_to_task.steps must be a list of strings")
            if tool_name == "propose_workspace_changes" and isinstance(args.get("operations_json"), str):
                try:
                    ops = json.loads(args["operations_json"])
                except json.JSONDecodeError:
                    ops = []
                if isinstance(ops, list):
                    for op_idx, op in enumerate(ops):
                        if not isinstance(op, dict):
                            continue
                        for list_field in ("steps", "subtasks", "secondaryRefs"):
                            if list_field in op and (
                                not isinstance(op[list_field], list)
                                or not all(isinstance(x, str) for x in op[list_field])
                            ):
                                errors.append(
                                    f"messages[{msg_idx}] operations_json[{op_idx}].{list_field} must be a list of strings"
                                )
    return errors


def _build_contract_rules_block(brand: str, language: str) -> str:
    active_brand = _brand_display_name(brand)
    forbidden_brand = "Livii" if brand == "neblii" else "Neblii"
    error_examples = json.dumps(
        TOOL_ERROR_MESSAGES["neblii" if brand == "neblii" else "livii"],
        ensure_ascii=False,
    )
    lang_rule = (
        "Generate an even mix of English and Spanish examples."
        if language == "both"
        else f"Generate all examples with user_language={'English' if language == 'en' else 'Spanish'}."
    )
    return (
        f"BRAND & LANGUAGE RULES:\n"
        f"- Brand persona is {active_brand} (brand={brand!r}). NEVER mention {forbidden_brand} anywhere.\n"
        f"- {lang_rule}\n"
        f"- Every planTitle, task title, subtask, and final reply MUST match the user's exact language.\n\n"
        f"{len(TOOL_SPECS)} TOOL SPECS & REQUIRED ARGS:\n{_format_tool_specs_block()}\n"
        f"- Allowed pastel colorHex values: {list(COLOR_PALETTE)}\n"
        f"- Allowed priorities: {list(VALID_PRIORITIES)}; sections: {list(VALID_SECTIONS)}; scopes: {list(VALID_SCOPES)}; calendar providers: {list(CALENDAR_PROVIDERS)}\n"
        f"- Standard tool error strings: {error_examples}\n\n"
        f"{len(WORKSPACE_OPS)} WORKSPACE OPS (for propose_workspace_changes.operations_json):\n{_format_workspace_ops_block()}\n\n"
        f"{len(CALENDAR_OPS)} CALENDAR OPS (for propose_calendar_changes.operations_json):\n{_format_calendar_ops_block()}\n\n"
        f"MESSAGE & ANTI-COLLISION RULES:\n"
        f"- Tool-calling assistant messages MUST omit the 'content' key completely and emit exactly 1 tool call.\n"
        f"- 'function.arguments' MUST be a JSON object dict; 'operations_json' and 'tasksJSON' MUST be JSON-encoded strings inside that dict.\n"
        f"- Every 'tool' message MUST match the preceding tool_calls[0].id and function.name, with valid JSON string content.\n"
        f"- Assistant final replies MUST be plain text (1-3 sentences): NO <think>/<thought> tags, NO Markdown headings (#), NO bullet lists, NO LaTeX, NO code fences.\n"
        f"- Warm persona final replies MUST contain NO emojis.\n"
        f"- Avoid awkward doubled template verb collisions such as 'porfa organiza organizar', 'anota anotar', 'add plan', 'add create', or 'add organize'.\n"
        f"- DIVERSITY & QUALITY RULES (Qwen 3.5 2B/4B frontier bar):\n"
        f"  * Vary natural, idiomatic assistant replies—NEVER reuse canned openings like 'Revisé tu agenda y agendé...' or 'I checked today's schedule and placed...'.\n"
        f"  * NEVER leak user first-person state phrases into assistant replies (always use 'you/tu/te' when referring to the user).\n"
        f"  * Distribute colorHex across ALL 7 palette hexes (especially #D6ECFF, #FBF6E2; NEVER use purple/lavender like #E8E2FF), vary durationMinutes realistically across 15, 20, 25, 40, 45, 50, 60, 75, 90, 120 (keep 30 min <= 15% of tasks), and in simulated list_calendar_events tool results use canonical keys `writable` (never `isWritable`) and refs `C1`, `C2`, `C3`.\n"
        f"  * For create_action_plan: cover 2-6 main tasks, 2-5 subtasks each, mix high/medium/low priorities in non-monotonic order.\n"
        f"  * For scheduledStartISO: ground dates explicitly against the CURRENT TIME line in system prompt across varied years (2025-2028), timezones (Z, -08:00, -07:00, -05:00, +01:00, +02:00), and non-round minutes (:05, :15, :30, :45).\n"
    )


def build_text_generation_prompt(
    *,
    scenario: str,
    count: int,
    language: str,
    brand: str,
    persona: str,
    existing_examples_note: str = "",
) -> str:
    """Build a contract-complete SFT text generation prompt for a target gap scenario."""
    if scenario not in GAP_SCENARIOS:
        raise ValueError(f"Unsupported scenario {scenario!r}; expected one of {tuple(GAP_SCENARIOS.keys())}")
    _validate_positive_int(count, "count", minimum=1)
    if language not in VALID_LANGUAGES:
        raise ValueError(f"Unsupported language {language!r}; expected one of {VALID_LANGUAGES}")
    if brand not in VALID_BRANDS:
        raise ValueError(f"Unsupported brand {brand!r}; expected one of {VALID_BRANDS}")
    if persona not in VALID_PERSONAS:
        raise ValueError(f"Unsupported persona {persona!r}; expected one of {VALID_PERSONAS}")

    scenario_info = GAP_SCENARIOS[scenario]
    dev_langs = (
        VALID_DEVICE_LANGUAGES
        if (language == "both" or scenario == "cross_language")
        else _device_languages_for_option(language)
    )
    sys_blocks = []
    for dev_lang in dev_langs:
        sys_prompt = get_system_prompt(persona, dev_lang, brand=brand)
        sys_blocks.append(f"[System prompt for persona={persona!r}, device_language={dev_lang!r}]:\n{sys_prompt}")

    cross_lang_note = ""
    if scenario == "cross_language":
        cross_lang_note = (
            "\nCROSS-LANGUAGE REQUIREMENT: Set device_language != user_language "
            "(e.g., Spanish user on English device or English user on Spanish device) "
            "and verify every assistant reply and tool payload stays in user_language.\n"
        )

    extra_note = f"\nEXISTING EXAMPLES / DEDUPE NOTE:\n{existing_examples_note.strip()}\n" if existing_examples_note.strip() else ""

    return (
        f"Generate exactly {count} unique, realistic SFT conversation records for scenario '{scenario}'.\n\n"
        f"GAP OBJECTIVE:\n"
        f"- Description: {scenario_info['description']}\n"
        f"- Recommended tool sequence: {list(scenario_info['recommended_tool_sequence'])}\n"
        f"- Target gap notes: {scenario_info['target_gap_notes']}\n"
        f"{cross_lang_note}"
        f"\nEXACT SYSTEM PROMPT(S) TO USE IN messages[0].content:\n"
        + "\n\n".join(sys_blocks)
        + "\n\n"
        + _build_contract_rules_block(brand, language)
        + extra_note
        + "\nOUTPUT FORMAT:\n"
        + "Respond with ONLY raw valid JSON (no prose, no markdown fences): "
        + '{"records": [{"scenario_tag": "<str>", "persona": "companion"|"strategist"|"warm", '
        + '"device_language": "English"|"Spanish", "user_language": "English"|"Spanish", '
        + '"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, '
        + '{"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "...", "arguments": {...}}}]}, '
        + '{"role": "tool", "tool_call_id": "call_1", "name": "...", "content": "<JSON string>"}, '
        + '{"role": "assistant", "content": "..."}]}]}. '
        + "Do NOT include any extra keys on record or message objects.\n"
    )


def _format_assets_block(assets: Sequence[MediaAsset]) -> str:
    lines: list[str] = []
    for idx, asset in enumerate(assets, start=1):
        items_str = ", ".join(asset.expected_items) if asset.expected_items else "(inspect attached image)"
        lines.append(
            f"{idx}. path={asset.relative_path!r}, source={asset.source_kind}, "
            f"scene={asset.scene_type}, size={asset.width}x{asset.height}, "
            f"description={asset.description!r}, items={items_str}"
        )
    return "\n".join(lines)


def _build_unique_basename_map(assets: Sequence[MediaAsset]) -> dict[str, str]:
    """Map unambiguous asset filenames to their relative paths (omitting colliding basenames)."""
    counts: dict[str, int] = {}
    for asset in assets:
        counts[asset.filename] = counts.get(asset.filename, 0) + 1
    return {
        asset.filename: asset.relative_path
        for asset in assets
        if counts.get(asset.filename, 0) == 1
    }


def _default_media_goal(language: str) -> str:
    if language == "es":
        return "Analiza este contenido y organiza las tareas usando las herramientas disponibles."
    return str(MODEL_PROFILE["default_media_prompt"])


def _real_media_user_hint(language: str, *, batched: bool) -> str:
    if language == "es":
        return (
            "Analiza estas fotos reales y organiza las tareas en español."
            if batched
            else "Analiza las fotos reales adjuntas y crea las tareas correspondientes en español."
        )
    if language == "both":
        return (
            "Analyze these real photos and organize the tasks in the user's language (English or Spanish)."
            if batched
            else "Analyze the attached real photo(s) and create the appropriate tasks in English or Spanish."
        )
    return (
        "Analyze these real photos and organize the tasks."
        if batched
        else "Analyze the attached real photo(s) and create the appropriate tasks."
    )


def build_media_generation_prompt(
    *,
    assets: Sequence[MediaAsset],
    language: str,
    brand: str,
    persona: str,
    mode: str = "vlm_direct",
    user_hint: str = "",
    batch_summaries: Sequence[str] | None = None,
    batch_index: int | None = None,
    total_batches: int | None = None,
) -> str:
    """Build a multimodal SFT generation prompt aligned with Orbitoa direct and map-reduce vision flows."""
    if isinstance(assets, (str, bytes, bytearray)) or not isinstance(assets, Sequence) or len(assets) == 0:
        raise ValueError("assets must be a non-empty sequence of MediaAsset")
    if len(assets) > int(MODEL_PROFILE["max_images"]):
        raise ValueError(f"assets count ({len(assets)}) exceeds max_images ({MODEL_PROFILE['max_images']})")
    if mode not in VALID_MEDIA_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MEDIA_MODES}")
    if language not in VALID_LANGUAGES:
        raise ValueError(f"Unsupported language {language!r}; expected one of {VALID_LANGUAGES}")
    if brand not in VALID_BRANDS:
        raise ValueError(f"Unsupported brand {brand!r}; expected one of {VALID_BRANDS}")
    if persona not in VALID_PERSONAS:
        raise ValueError(f"Unsupported persona {persona!r}; expected one of {VALID_PERSONAS}")
    if batch_summaries is not None:
        if (
            isinstance(batch_summaries, (str, bytes, bytearray))
            or not isinstance(batch_summaries, Sequence)
            or len(batch_summaries) == 0
            or not all(isinstance(s, str) for s in batch_summaries)
        ):
            raise ValueError("batch_summaries must be a non-empty sequence of strings, not bare str/bytes")
    if (batch_index is None) != (total_batches is None):
        raise ValueError("batch_index and total_batches must both be provided or both be None")
    if batch_index is not None and total_batches is not None:
        _validate_positive_int(batch_index, "batch_index", minimum=1)
        _validate_positive_int(total_batches, "total_batches", minimum=1)
        if batch_index > total_batches:
            raise ValueError(f"batch_index ({batch_index}) cannot exceed total_batches ({total_batches})")

    goal = user_hint.strip() or _default_media_goal(language)
    assets_block = _format_assets_block(assets)

    if mode == "vlm_map_reduce_batch":
        batch_prompts: list[str] = []
        if batch_index is not None and total_batches is not None:
            bp = build_batch_extraction_prompt(
                batch_index=batch_index,
                total_batches=total_batches,
                image_count=len(assets),
                user_prompt=goal,
            )
            batch_paths = [a.relative_path for a in assets]
            batch_prompts.append(f"Batch {batch_index} images={batch_paths}:\n{bp}")
        else:
            batches = image_batches(assets, batch_size=int(MODEL_PROFILE["max_images_per_batch"]))
            for idx, batch in enumerate(batches, start=1):
                bp = build_batch_extraction_prompt(
                    batch_index=idx,
                    total_batches=len(batches),
                    image_count=len(batch),
                    user_prompt=goal,
                )
                batch_paths = [a.relative_path for a in batch]
                batch_prompts.append(f"Batch {idx} images={batch_paths}:\n{bp}")
        batch_lang_rule = (
            "Write user_language='Spanish' and bullet observations in Spanish."
            if language == "es"
            else (
                "Match English or Spanish consistently between the user request and bullet observations."
                if language == "both"
                else "Write user_language='English' and bullet observations in English."
            )
        )
        return (
            f"Generate SFT visual batch-extraction record(s) with modality='vlm_map_reduce_batch'.\n"
            f"Use EXACT system prompt in messages[0].content:\n{BATCH_VISION_SYSTEM_PROMPT}\n\n"
            f"LANGUAGE RULE ({language}): {batch_lang_rule}\n\n"
            f"ASSETS:\n{assets_block}\n\n"
            f"EXACT BATCH EXTRACTION PROMPT(S) FOR messages[1].content:\n"
            + "\n\n".join(batch_prompts)
            + "\n\nRules for vlm_map_reduce_batch:\n"
            "- Set top-level 'images' to the exact relative image paths of the batch.\n"
            "- Assistant reply should be concise, factual bullet observations matching the images (no tools called).\n"
            "- Return JSON matching {\"records\": [...]}.\n"
        )

    sys_blocks = "\n\n".join(
        f"[System prompt for persona={persona!r}, device_language={dev_lang!r}]:\n"
        f"{get_system_prompt(persona, dev_lang, brand=brand)}"
        for dev_lang in _device_languages_for_option(language)
    )

    if mode == "vlm_map_reduce_consolidate":
        batches = image_batches(assets, batch_size=int(MODEL_PROFILE["max_images_per_batch"]))
        if batch_summaries is not None:
            resolved_summaries = [s for s in batch_summaries]
        else:
            resolved_summaries = []
            for batch in batches:
                lines = []
                for asset in batch:
                    if asset.expected_items:
                        lines.extend(f"- {it}" for it in asset.expected_items)
                    else:
                        lines.append(f"- {asset.description}")
                resolved_summaries.append("\n".join(lines))
        consolidated_example = build_consolidated_vision_prompt(
            user_prompt=goal,
            batch_summaries=resolved_summaries,
            total_images=len(assets),
        )
        return (
            f"Generate 1 SFT consolidation record with modality='vlm_map_reduce_consolidate'.\n\n"
            f"EXACT SYSTEM PROMPT(S):\n{sys_blocks}\n\n"
            f"EXACT CONSOLIDATED USER PROMPT TEMPLATE:\n{consolidated_example}\n\n"
            f"ASSETS SYNTHESIZED:\n{assets_block}\n\n"
            + _build_contract_rules_block(brand, language)
            + "\nOUTPUT FORMAT: Respond with ONLY raw JSON (no prose): "
            + '{"records": [{"scenario_tag": "<str>", "persona": "companion"|"strategist"|"warm", '
            + '"device_language": "English"|"Spanish", "user_language": "English"|"Spanish", '
            + '"images": ["<relative path>"], "messages": [...]}]}.\n'
        )

    # mode == "vlm_direct"
    map_reduce_guidance = ""
    if len(assets) >= int(MODEL_PROFILE["batch_image_threshold"]):
        batches = image_batches(assets, batch_size=int(MODEL_PROFILE["max_images_per_batch"]))
        batch_sample = build_batch_extraction_prompt(1, len(batches), len(batches[0]), goal)
        consolidation_sample = build_consolidated_vision_prompt(
            goal,
            [f"- Observations from batch {i + 1}" for i in range(len(batches))],
            len(assets),
        )
        map_reduce_guidance = (
            f"\nCHUNKED MAP-REDUCE PIPELINE ({len(assets)} >= {MODEL_PROFILE['batch_image_threshold']} images):\n"
            f"- Batch system prompt: {BATCH_VISION_SYSTEM_PROMPT}\n"
            f"- Batch extraction prompt template:\n{batch_sample}\n"
            f"- Consolidation prompt template:\n{consolidation_sample}\n"
        )

    return (
        f"Generate multimodal SFT conversation record(s) with modality='vlm_direct'.\n"
        f"Image-only fallback prompt when user text is empty: {MODEL_PROFILE['default_media_prompt']!r}\n"
        f"Suggested user goal/hint: {user_hint.strip()!r}\n\n"
        f"ASSETS (use exact relative_path strings in record['images']):\n{assets_block}\n"
        f"{map_reduce_guidance}\n"
        f"EXACT SYSTEM PROMPT(S):\n{sys_blocks}\n\n"
        + _build_contract_rules_block(brand, language)
        + "\nOUTPUT FORMAT: Respond with ONLY raw JSON (no prose): "
        + '{"records": [{"scenario_tag": "<str>", "persona": "companion"|"strategist"|"warm", '
        + '"device_language": "English"|"Spanish", "user_language": "English"|"Spanish", '
        + '"images": ["<relative path>"], "messages": [...]}]}.\n'
    )


def _normalize_candidate(
    candidate: Any,
    *,
    default_modality: str = "text",
    default_images: Sequence[str] | None = None,
    asset_basename_map: dict[str, str] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any], list[str]]:
    """Normalize a raw generated candidate into an unwrapped record + metadata."""
    if not isinstance(candidate, dict):
        return None, {}, [f"Candidate must be a dict, got {type(candidate).__name__}"]

    rec_copy = copy.deepcopy(candidate)
    meta = {
        "scenario_tag": rec_copy.pop("scenario_tag", ""),
        "persona": rec_copy.pop("persona", ""),
        "device_language": rec_copy.pop("device_language", ""),
        "user_language": rec_copy.pop("user_language", ""),
        "target_split": rec_copy.pop("target_split", None),
    }
    rec_copy.pop("notes", None)

    errors: list[str] = []
    cand_modality = rec_copy.get("modality")
    if cand_modality is not None and cand_modality != default_modality:
        errors.append(
            f"Candidate modality {cand_modality!r} does not match expected {default_modality!r}"
        )
    if default_modality != "text" and "modality" not in rec_copy:
        rec_copy["modality"] = default_modality

    if default_modality != "vlm_map_reduce_batch" and "tools" not in rec_copy:
        rec_copy["tools"] = copy.deepcopy(TOOL_SPECS)

    if default_images and default_modality != "vlm_map_reduce_consolidate":
        has_msg_images = isinstance(rec_copy.get("messages"), list) and any(
            isinstance(m, dict) and "images" in m for m in rec_copy["messages"]
        )
        if "images" not in rec_copy and not has_msg_images:
            rec_copy["images"] = list(default_images)
        elif isinstance(rec_copy.get("images"), list) and asset_basename_map:
            normalized_imgs: list[Any] = []
            for img in rec_copy["images"]:
                if isinstance(img, str) and "/" not in img and "\\" not in img and img in asset_basename_map:
                    normalized_imgs.append(asset_basename_map[img])
                else:
                    normalized_imgs.append(img)
            rec_copy["images"] = normalized_imgs

    return rec_copy, meta, errors


def _format_provenance_language(user_language: str, fallback_lang: str) -> str:
    norm = user_language.strip().lower()
    if norm in ("spanish", "es", "es-mx", "es-es"):
        return "es-MX"
    if norm in ("english", "en", "en-us", "en-gb"):
        return "en-US"
    if not norm:
        return "es-MX" if fallback_lang == "es" else "en-US"
    return user_language.strip()


def _wrap_provenance_record(
    unwrapped_rec: dict[str, Any],
    *,
    synthetic_id: str,
    target_split: str,
    behavior_tag: str,
    user_language: str,
    provenance: str,
) -> dict[str, Any]:
    return {
        "synthetic_id": synthetic_id,
        "target_split": target_split,
        "behavior_tag": behavior_tag,
        "language": user_language,
        "provenance": provenance,
        "record": unwrapped_rec,
    }


def _detect_system_prompt_persona(sys_content: str) -> str | None:
    lower = sys_content.lower()
    if "warm and grounded companion" in lower or "no emojis" in lower:
        return "warm"
    if "productivity and planning strategist" in lower:
        return "strategist"
    if "personal daily planning companion" in lower:
        return "companion"
    return None


def _detect_system_prompt_device_language(sys_content: str) -> str | None:
    if "(English)" in sys_content or "device language, English" in sys_content:
        return "English"
    if "(Spanish)" in sys_content or "device language, Spanish" in sys_content:
        return "Spanish"
    return None


def _validate_runtime_options(*, timeout_seconds: int | float, max_retries: int) -> None:
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be a positive number")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be a non-negative integer")


def _validate_candidate_metadata_consistency(
    unwrapped: dict[str, Any],
    meta: dict[str, Any],
    *,
    default_modality: str,
    expected_persona: str | None,
    requested_language: str | None,
    allow_cross_language: bool,
    allowed_images: set[str] | None,
    media_root: Path | None,
    brand: str | None = None,
) -> list[str]:
    """Validate popped metadata (persona, languages, exact prompt) and candidate image allowlist."""
    errors: list[str] = []
    messages = unwrapped.get("messages")
    sys_content = (
        messages[0].get("content", "")
        if isinstance(messages, list) and messages and isinstance(messages[0], dict)
        else ""
    )

    if default_modality == "vlm_map_reduce_batch" and isinstance(sys_content, str):
        if sys_content != BATCH_VISION_SYSTEM_PROMPT:
            errors.append("Batch extraction system message must match BATCH_VISION_SYSTEM_PROMPT verbatim")

    meta_persona = str(meta.get("persona") or "").strip()
    if meta_persona:
        if meta_persona not in VALID_PERSONAS:
            errors.append(f"Invalid persona metadata {meta_persona!r}")
        else:
            if (
                default_modality != "vlm_map_reduce_batch"
                and expected_persona is not None
                and meta_persona != expected_persona
            ):
                errors.append(
                    f"Metadata persona {meta_persona!r} does not match expected {expected_persona!r}"
                )
            if default_modality != "vlm_map_reduce_batch" and isinstance(sys_content, str):
                prompt_persona = _detect_system_prompt_persona(sys_content)
                if prompt_persona is not None and meta_persona != prompt_persona:
                    errors.append(
                        f"Metadata persona {meta_persona!r} conflicts with system prompt persona {prompt_persona!r}"
                    )

    meta_dev_lang = str(meta.get("device_language") or "").strip()
    if meta_dev_lang:
        if meta_dev_lang not in VALID_DEVICE_LANGUAGES:
            errors.append(f"Invalid device_language metadata {meta_dev_lang!r}")
        elif default_modality != "vlm_map_reduce_batch" and isinstance(sys_content, str):
            prompt_dev_lang = _detect_system_prompt_device_language(sys_content)
            if prompt_dev_lang is not None and meta_dev_lang != prompt_dev_lang:
                errors.append(
                    f"Metadata device_language {meta_dev_lang!r} conflicts with system prompt ({prompt_dev_lang})"
                )

    meta_user_lang = str(meta.get("user_language") or "").strip()
    if meta_user_lang:
        if meta_user_lang not in VALID_DEVICE_LANGUAGES:
            errors.append(f"Invalid user_language metadata {meta_user_lang!r}")
        elif not allow_cross_language and requested_language in ("en", "es"):
            expected_lang = "English" if requested_language == "en" else "Spanish"
            if meta_user_lang != expected_lang:
                errors.append(
                    f"Metadata user_language {meta_user_lang!r} does not match requested language {expected_lang!r}"
                )

    if (
        default_modality != "vlm_map_reduce_batch"
        and brand is not None
        and meta_persona in VALID_PERSONAS
        and meta_dev_lang in VALID_DEVICE_LANGUAGES
        and isinstance(sys_content, str)
    ):
        expected_sys = get_system_prompt(meta_persona, meta_dev_lang, brand=brand)
        if sys_content != expected_sys:
            errors.append(
                f"System prompt does not match get_system_prompt({meta_persona!r}, {meta_dev_lang!r}, brand={brand!r})"
            )

    if allow_cross_language and meta_dev_lang in VALID_DEVICE_LANGUAGES and meta_user_lang in VALID_DEVICE_LANGUAGES:
        if meta_dev_lang == meta_user_lang:
            errors.append("Cross-language scenario requires device_language != user_language")

    if allowed_images is not None or media_root is not None:
        referenced_images: list[str] = []
        if isinstance(unwrapped.get("images"), list):
            referenced_images.extend(x for x in unwrapped["images"] if isinstance(x, str))
        if isinstance(messages, list):
            for msg in messages:
                if isinstance(msg, dict) and isinstance(msg.get("images"), list):
                    referenced_images.extend(x for x in msg["images"] if isinstance(x, str))
        for img_path_str in referenced_images:
            if Path(img_path_str).suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                errors.append(f"Referenced media file {img_path_str!r} is not a supported image extension")
            if allowed_images is not None and img_path_str not in allowed_images:
                errors.append(
                    f"Referenced media file {img_path_str!r} is outside this group's allowed image assets"
                )
    return errors


def _evaluate_and_partition_candidates(
    candidates: Sequence[Any],
    *,
    dedupe_index: DedupeIndex,
    batch_hashes: set[str],
    existing_ids: set[str],
    id_prefix: str,
    split: str,
    allow_test: bool,
    default_behavior_tag: str,
    brand: str,
    provenance: str,
    allow_media: bool = False,
    media_root: Path | None = None,
    default_modality: str = "text",
    default_images: Sequence[str] | None = None,
    asset_basename_map: dict[str, str] | None = None,
    fallback_lang: str = "en",
    expected_persona: str | None = None,
    requested_language: str | None = None,
    allow_cross_language: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    allowed_images = set(default_images) if default_images is not None else None

    for idx, raw_cand in enumerate(candidates):
        unwrapped, meta, norm_errors = _normalize_candidate(
            raw_cand,
            default_modality=default_modality,
            default_images=default_images,
            asset_basename_map=asset_basename_map,
        )
        errors = list(norm_errors)

        cand_split = meta.get("target_split") or split
        if cand_split not in VALID_SPLITS:
            errors.append(f"Invalid target_split {cand_split!r}")
        elif cand_split == "test" and not allow_test:
            errors.append("Candidate target_split='test' rejected when allow_test=False")

        modality = default_modality
        if unwrapped is not None:
            require_tools = modality != "vlm_map_reduce_batch"
            val_res = validate_record(
                unwrapped,
                allow_media=allow_media,
                media_root=media_root,
                expected_brand=brand,
                require_standard_tools=require_tools,
            )
            errors.extend(val_res.errors)
            errors.extend(_validate_list_typed_fields(unwrapped))
            errors.extend(
                _validate_candidate_metadata_consistency(
                    unwrapped,
                    meta,
                    default_modality=modality,
                    expected_persona=expected_persona,
                    requested_language=requested_language,
                    allow_cross_language=allow_cross_language,
                    allowed_images=allowed_images,
                    media_root=media_root,
                    brand=brand,
                )
            )

            if not errors:
                if modality == "vlm_map_reduce_batch":
                    r_h = record_hash(unwrapped)
                    m_h = messages_hash(unwrapped)
                    if r_h in batch_hashes or m_h in batch_hashes:
                        errors.append("exact_batch_duplicate: Batch extraction record already exists")
                else:
                    is_dup, dup_reason, dup_detail = dedupe_index.check(unwrapped)
                    if is_dup:
                        errors.append(f"{dup_reason}: {dup_detail}")

        if errors or unwrapped is None:
            rejected.append(
                {
                    "index": idx,
                    "scenario": default_behavior_tag,
                    "brand": brand,
                    "errors": errors,
                    "candidate": raw_cand,
                }
            )
            continue

        syn_id = _next_synthetic_id(id_prefix, existing_ids)
        lang_tag = _format_provenance_language(str(meta.get("user_language") or ""), fallback_lang)
        behavior_tag = str(meta.get("scenario_tag") or default_behavior_tag)
        wrapped = _wrap_provenance_record(
            unwrapped,
            synthetic_id=syn_id,
            target_split=cand_split,
            behavior_tag=behavior_tag,
            user_language=lang_tag,
            provenance=provenance,
        )
        if modality == "vlm_map_reduce_batch":
            batch_hashes.add(record_hash(unwrapped))
            batch_hashes.add(messages_hash(unwrapped))
        else:
            dedupe_index.add_record(wrapped, source=syn_id)
        accepted.append(wrapped)

    return accepted, rejected


def _extract_candidates_from_response(parsed_json: Any) -> list[Any]:
    if not isinstance(parsed_json, dict) or not isinstance(parsed_json.get("records"), list):
        raise ValueError("Model JSON response must be an object with a 'records' list")
    return parsed_json["records"]


def _client_usage_dict(active_client: Any, fallback_usage: dict[str, int | float]) -> dict[str, Any]:
    usage_obj = getattr(active_client, "usage", None) if active_client is not None else None
    to_dict_fn = getattr(usage_obj, "to_dict", None)
    if callable(to_dict_fn):
        return dict(to_dict_fn())
    return dict(fallback_usage)


def generate_text_examples(
    *,
    count: int,
    scenario: str,
    language: str,
    brand: str = "livii",
    split: str = "train",
    model: str = DEFAULT_MODEL,
    output_dir: str | Path = "generated",
    corpus_dir: str | Path = ".",
    client: Any = None,
    dry_run: bool = False,
    allow_test: bool = False,
    effort: str | None = None,
    timeout_seconds: int | float = 180,
    max_retries: int = 1,
    use_json_schema: bool = False,
) -> dict[str, Any]:
    """Generate, validate, deduplicate, and atomically store synthetic text SFT examples."""
    _validate_positive_int(count, "count", minimum=1)
    if scenario not in GAP_SCENARIOS:
        raise ValueError(f"Unsupported scenario {scenario!r}; expected one of {tuple(GAP_SCENARIOS.keys())}")
    _validate_common_options(language=language, brand=brand, split=split, allow_test=allow_test)
    _validate_runtime_options(timeout_seconds=timeout_seconds, max_retries=max_retries)

    out_path = _validate_safe_path(output_dir, "output_dir")
    corpus_path = _validate_safe_path(corpus_dir, "corpus_dir")
    out_path.mkdir(parents=True, exist_ok=True)

    persona = str(GAP_SCENARIOS[scenario]["persona"])
    prompt = build_text_generation_prompt(
        scenario=scenario,
        count=count,
        language=language,
        brand=brand,
        persona=persona,
    )
    schema = get_generation_json_schema()
    report_path = out_path / "run_report.json"

    if dry_run:
        report: dict[str, Any] = {
            "ok": True,
            "dry_run": True,
            "scenario": scenario,
            "persona": persona,
            "language": language,
            "brand": brand,
            "split": split,
            "model": model,
            "count": count,
            "requested_count": count,
            "output_dir": str(out_path),
            "corpus_dir": str(corpus_path),
            "accepted_count": 0,
            "rejected_count": 0,
            "prompt": prompt,
            "json_schema": schema,
            "usage": {},
        }
        _atomic_write_json(report_path, report)
        return report

    dedupe_index: DedupeIndex | None = None
    batch_hashes: set[str] = set()
    existing_ids: set[str] = set()
    if not dry_run:
        dedupe_index, batch_hashes = _build_dedupe_index(corpus_path, output_dir=out_path)
        existing_ids = _collect_existing_synthetic_ids(
            corpus_path / "synthetic_examples.jsonl",
            out_path / "text_examples.jsonl",
            out_path / "media_examples.jsonl",
        )

    active_client = client or AgyClient(
        model=model,
        effort=effort,
        no_server=False,
        timeout_seconds=timeout_seconds,
    )
    response = active_client.generate_json(
        prompt,
        json_schema=schema if use_json_schema else None,
        max_retries=max_retries,
    )
    candidates = _extract_candidates_from_response(response.parsed_json)

    accepted, rejected = _evaluate_and_partition_candidates(
        candidates,
        dedupe_index=dedupe_index,
        batch_hashes=batch_hashes,
        existing_ids=existing_ids,
        id_prefix="GEN-TXT",
        split=split,
        allow_test=allow_test,
        default_behavior_tag=scenario,
        brand=brand,
        provenance=f"agy_generated_{brand}",
        allow_media=False,
        fallback_lang="es" if language == "es" else "en",
        expected_persona=persona,
        requested_language=language,
        allow_cross_language=(scenario == "cross_language"),
    )

    text_out = out_path / "text_examples.jsonl"
    rej_out = out_path / "rejected_generated.jsonl"
    _atomic_append_jsonl(text_out, accepted)
    _atomic_append_jsonl(rej_out, rejected)

    usage_fallback: dict[str, int | float] = {}
    _accumulate_response_usage(usage_fallback, response)
    usage_dict = _client_usage_dict(active_client, usage_fallback)
    report = {
        "ok": True,
        "dry_run": False,
        "scenario": scenario,
        "persona": persona,
        "language": language,
        "brand": brand,
        "split": split,
        "model": model,
        "requested_count": count,
        "returned_count": len(candidates),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "text_examples_path": str(text_out),
        "rejected_path": str(rej_out),
        "usage": usage_dict,
    }
    _atomic_write_json(report_path, report)
    return report


def _preview_real_media_assets(
    media_dir: Path,
    *,
    out_root: Path,
) -> list[MediaAsset]:
    """Scan real media directory without copying/modifying files (used in dry_run)."""
    if not media_dir.exists():
        raise FileNotFoundError(f"media_dir does not exist: {media_dir}")
    if not media_dir.is_dir():
        raise NotADirectoryError(f"media_dir is not a directory: {media_dir}")
    media_resolved = media_dir.resolve()
    out_resolved = out_root.resolve(strict=False)
    cap = int(MODEL_PROFILE["max_images"])
    candidates: list[tuple[str, str]] = []

    for raw_dir, dirnames, filenames in os.walk(media_dir, topdown=True, followlinks=False):
        current_dir = Path(raw_dir)
        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            if dirname.startswith("."):
                continue
            dir_entry = current_dir / dirname
            if dir_entry.is_symlink():
                if not dir_entry.resolve(strict=False).is_relative_to(media_resolved):
                    raise ValueError(f"Directory symlink escapes media_dir: {dir_entry}")
                continue
            if dir_entry.resolve(strict=False) == out_resolved:
                continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            src = current_dir / fname
            if src.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                continue
            resolved = src.resolve(strict=False)
            if not resolved.is_relative_to(media_resolved):
                raise ValueError(f"Symlink escapes media_dir: {src}")
            resolved_rel = resolved.relative_to(media_resolved)
            if any(part.startswith(".") for part in resolved_rel.parts):
                continue
            if src.is_symlink() and resolved.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                raise ValueError(f"Symlink points to non-image target: {src}")
            if not resolved.exists() or not resolved.is_file() or resolved.stat().st_size == 0:
                continue
            rel = src.relative_to(media_dir).as_posix()
            candidates.append((rel, fname))

    candidates.sort(key=lambda item: item[0])
    assets: list[MediaAsset] = []
    for rel, fname in candidates[:cap]:
        rel_under_out = f"media_images/real/{rel}"
        assets.append(
            MediaAsset(
                filename=fname,
                relative_path=rel_under_out,
                abs_path=str((out_root / rel_under_out).resolve(strict=False)),
                source_kind="real",
                scene_type="real_photo",
                language="unknown",
                description=f"Real media asset preview from {rel}",
                expected_items=[],
                width=0,
                height=0,
            )
        )
    return assets


def _create_synthetic_fixture_groups(
    synth_dir: Path,
    *,
    out_root: Path,
    synthetic_count: int,
    batch_demo_count: int,
    language: str,
    dry_run: bool = False,
    scene_offset: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create deterministic synthetic PNG fixtures (or in-memory previews when dry_run=True)."""
    direct_groups: list[dict[str, Any]] = []
    batch_demos: list[dict[str, Any]] = []
    langs = ("en", "es") if language == "both" else (language,)

    def _make_asset(
        img_path: Path,
        *,
        scene_type: str,
        title: str,
        items: list[str],
        lang: str,
        max_dimension: int | None = None,
    ) -> MediaAsset:
        target_max = int(max_dimension or MODEL_PROFILE["default_image_max_dim"])
        if dry_run:
            rel_from_out = img_path.resolve(strict=False).relative_to(out_root.resolve()).as_posix()
            return MediaAsset(
                filename=img_path.name,
                relative_path=rel_from_out,
                abs_path=str(img_path.resolve(strict=False)),
                source_kind="synthetic",
                scene_type=scene_type,
                language=lang,
                description=f"Synthetic {scene_type} ({lang}) scene: {title}",
                expected_items=list(items),
                width=target_max,
                height=target_max,
            )
        asset = generate_synthetic_image(
            img_path,
            scene_type=scene_type,
            title=title,
            items=items,
            language=lang,
            max_dimension=target_max,
        )
        rel_from_out = Path(asset.abs_path).relative_to(out_root.resolve()).as_posix()
        asset.relative_path = rel_from_out
        return asset

    for idx in range(synthetic_count):
        lang = langs[idx % len(langs)]
        if idx % 3 == 0:
            photo_count = 1
            empty_user = False
        elif idx % 3 == 1:
            photo_count = 1
            empty_user = True
        else:
            photo_count = 2 if idx % 2 == 0 else 3
            empty_user = False

        group_dir = synth_dir / f"direct_{idx + 1}"
        group_max_dim = effective_image_long_edge(int(MODEL_PROFILE["default_image_max_dim"]), photo_count)
        assets: list[MediaAsset] = []
        hints: list[str] = []
        for p_idx in range(photo_count):
            seed = _SYNTHETIC_SEED_SCENES[(scene_offset + idx + p_idx) % len(_SYNTHETIC_SEED_SCENES)]
            title = seed[f"title_{lang}"]
            items = seed[f"items_{lang}"]
            hint = "" if empty_user else seed[f"hint_{lang}"]
            if hint:
                hints.append(hint)
            img_path = group_dir / f"scene_{p_idx + 1}_{seed['scene_type']}.png"
            assets.append(
                _make_asset(
                    img_path,
                    scene_type=seed["scene_type"],
                    title=title,
                    items=items,
                    lang=lang,
                    max_dimension=group_max_dim,
                )
            )

        direct_groups.append(
            {
                "assets": assets,
                "language": lang,
                "user_hint": "" if empty_user else (hints[0] if hints else ""),
                "scenario_tag": "media_single_photo" if len(assets) == 1 else "media_multi_photo",
                "add_dir": str(group_dir.resolve()),
            }
        )

    for demo_idx in range(batch_demo_count):
        lang = langs[demo_idx % len(langs)]
        photo_count = 4 + (demo_idx % 3)  # 4..6 photos
        demo_dir = synth_dir / f"batch_demo_{demo_idx + 1}"
        batch_max_dim = int(MODEL_PROFILE["batch_image_long_edge"])
        assets = []
        for p_idx in range(photo_count):
            seed = _SYNTHETIC_SEED_SCENES[
                (scene_offset + synthetic_count + demo_idx * 4 + p_idx) % len(_SYNTHETIC_SEED_SCENES)
            ]
            img_path = demo_dir / f"batch_{p_idx + 1}_{seed['scene_type']}.png"
            assets.append(
                _make_asset(
                    img_path,
                    scene_type=seed["scene_type"],
                    title=seed[f"title_{lang}"],
                    items=seed[f"items_{lang}"],
                    lang=lang,
                    max_dimension=batch_max_dim,
                )
            )
        batch_goal = (
            "Organiza todas las fotos en un plan semanal."
            if lang == "es"
            else "Organize all these photos into a unified weekly plan."
        )
        batch_demos.append(
            {
                "assets": assets,
                "language": lang,
                "user_hint": batch_goal,
                "add_dir": str(demo_dir.resolve()),
            }
        )

    return direct_groups, batch_demos


def _accumulate_response_usage(acc: dict[str, int | float], resp: Any) -> None:
    usage = getattr(resp, "usage", None)
    if isinstance(usage, dict):
        for key in ("input_tokens", "output_tokens", "thinking_tokens", "cache_read_tokens", "total_tokens"):
            val = usage.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                acc[key] = int(acc.get(key, 0)) + val
    dur = getattr(resp, "duration_seconds", 0.0)
    if isinstance(dur, (int, float)) and not isinstance(dur, bool):
        acc["duration_seconds"] = float(acc.get("duration_seconds", 0.0)) + float(dur)
    acc["calls"] = int(acc.get("calls", 0)) + 1


def _extract_batch_summary_text(accepted_batch_records: Sequence[dict[str, Any]], batch_assets: Sequence[MediaAsset]) -> str:
    for rec_wrapper in accepted_batch_records:
        msgs = rec_wrapper["record"]["messages"]
        if msgs and isinstance(msgs[-1].get("content"), str):
            return msgs[-1]["content"]
    fallback_lines = []
    for asset in batch_assets:
        if asset.expected_items:
            fallback_lines.extend(f"- {item}" for item in asset.expected_items)
        else:
            fallback_lines.append(f"- {asset.description}")
    return "\n".join(fallback_lines)


def _run_map_reduce_media_group(
    *,
    assets: Sequence[MediaAsset],
    language: str,
    brand: str,
    persona: str,
    user_hint: str,
    add_dirs: list[str],
    active_client: Any,
    schema: dict[str, Any],
    max_retries: int,
    dedupe_index: DedupeIndex,
    batch_hashes: set[str],
    existing_ids: set[str],
    split: str,
    allow_test: bool,
    out_path: Path,
    dry_run: bool,
    prompts_preview: list[dict[str, Any]],
    usage_acc: dict[str, int | float] | None = None,
    use_json_schema: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    accepted_all: list[dict[str, Any]] = []
    rejected_all: list[dict[str, Any]] = []

    batches = image_batches(assets, batch_size=int(MODEL_PROFILE["max_images_per_batch"]))
    batch_summaries: list[str] = []
    asset_map = _build_unique_basename_map(assets)
    any_batch_accepted = False

    for batch_idx, batch_assets in enumerate(batches, start=1):
        batch_prompt = build_media_generation_prompt(
            assets=batch_assets,
            language=language,
            brand=brand,
            persona=persona,
            mode="vlm_map_reduce_batch",
            user_hint=user_hint,
            batch_index=batch_idx,
            total_batches=len(batches),
        )
        if dry_run:
            prompts_preview.append(
                {
                    "mode": "vlm_map_reduce_batch",
                    "batch_index": batch_idx,
                    "total_batches": len(batches),
                    "images": [a.relative_path for a in batch_assets],
                    "prompt": batch_prompt,
                }
            )
            batch_summaries.append(f"- Observations from batch {batch_idx}")
            continue

        resp = active_client.generate_json(
            batch_prompt,
            json_schema=schema if use_json_schema else None,
            add_dirs=add_dirs,
            max_retries=max_retries,
        )
        if usage_acc is not None:
            _accumulate_response_usage(usage_acc, resp)
        candidates = _extract_candidates_from_response(resp.parsed_json)
        acc, rej = _evaluate_and_partition_candidates(
            candidates,
            dedupe_index=dedupe_index,
            batch_hashes=batch_hashes,
            existing_ids=existing_ids,
            id_prefix="GEN-MED",
            split=split,
            allow_test=allow_test,
            default_behavior_tag="media_batched_map_reduce",
            brand=brand,
            provenance=f"agy_generated_media_{brand}",
            allow_media=True,
            media_root=out_path,
            default_modality="vlm_map_reduce_batch",
            default_images=[a.relative_path for a in batch_assets],
            asset_basename_map=asset_map,
            fallback_lang="es" if language == "es" else "en",
            expected_persona=persona,
            requested_language=language,
        )
        accepted_all.extend(acc)
        rejected_all.extend(rej)
        if acc:
            any_batch_accepted = True
        if acc or any(a.expected_items for a in batch_assets):
            batch_summaries.append(_extract_batch_summary_text(acc, batch_assets))

    if not dry_run and not any_batch_accepted and not any(a.expected_items for a in assets):
        return accepted_all, rejected_all

    consolidate_prompt = build_media_generation_prompt(
        assets=assets,
        language=language,
        brand=brand,
        persona=persona,
        mode="vlm_map_reduce_consolidate",
        user_hint=user_hint,
        batch_summaries=None if dry_run else batch_summaries,
    )
    if dry_run:
        prompts_preview.append(
            {
                "mode": "vlm_map_reduce_consolidate",
                "total_images": len(assets),
                "prompt": consolidate_prompt,
            }
        )
        return accepted_all, rejected_all

    cons_resp = active_client.generate_json(
        consolidate_prompt,
        json_schema=schema if use_json_schema else None,
        add_dirs=add_dirs,
        max_retries=max_retries,
    )
    if usage_acc is not None:
        _accumulate_response_usage(usage_acc, cons_resp)
    cons_candidates = _extract_candidates_from_response(cons_resp.parsed_json)
    acc_c, rej_c = _evaluate_and_partition_candidates(
        cons_candidates,
        dedupe_index=dedupe_index,
        batch_hashes=batch_hashes,
        existing_ids=existing_ids,
        id_prefix="GEN-MED",
        split=split,
        allow_test=allow_test,
        default_behavior_tag="media_batched_map_reduce",
        brand=brand,
        provenance=f"agy_generated_media_{brand}",
        allow_media=True,
        media_root=out_path,
        default_modality="vlm_map_reduce_consolidate",
        default_images=[a.relative_path for a in assets],
        asset_basename_map=asset_map,
        fallback_lang="es" if language == "es" else "en",
        expected_persona=persona,
        requested_language=language,
    )
    accepted_all.extend(acc_c)
    rejected_all.extend(rej_c)
    return accepted_all, rejected_all


def generate_media_examples(
    *,
    media_dir: str | Path | None = None,
    synthetic_count: int = 3,
    batch_demo_count: int = 1,
    language: str = "both",
    brand: str = "livii",
    split: str = "train",
    model: str = DEFAULT_MODEL,
    output_dir: str | Path = "generated",
    corpus_dir: str | Path = ".",
    client: Any = None,
    dry_run: bool = False,
    allow_test: bool = False,
    effort: str | None = None,
    timeout_seconds: int | float = 180,
    max_retries: int = 1,
    use_json_schema: bool = False,
    scene_offset: int = 0,
) -> dict[str, Any]:
    """Generate multimodal SFT examples from real media_dir photos and synthetic fixtures."""
    _validate_positive_int(synthetic_count, "synthetic_count", minimum=0)
    _validate_positive_int(batch_demo_count, "batch_demo_count", minimum=0)
    _validate_common_options(language=language, brand=brand, split=split, allow_test=allow_test)
    _validate_runtime_options(timeout_seconds=timeout_seconds, max_retries=max_retries)
    if media_dir is None and synthetic_count == 0 and batch_demo_count == 0:
        raise ValueError("Provide media_dir or set synthetic_count > 0 or batch_demo_count > 0")

    out_path = _validate_safe_path(output_dir, "output_dir")
    corpus_path = _validate_safe_path(corpus_dir, "corpus_dir")
    out_path.mkdir(parents=True, exist_ok=True)
    media_images_root = out_path / "media_images"
    real_images_dir = media_images_root / "real"
    synth_images_dir = media_images_root / "synthetic"

    real_assets: list[MediaAsset] = []
    real_add_dirs: list[str] = []
    if media_dir is not None:
        media_dir_path = _validate_safe_path(media_dir, "media_dir")
        real_add_dirs = [str(real_images_dir.resolve())]
        if dry_run:
            real_assets = _preview_real_media_assets(media_dir_path, out_root=out_path)
        else:
            real_assets = ingest_media_directory(media_dir_path, real_images_dir)
            for asset in real_assets:
                asset.relative_path = Path(asset.abs_path).relative_to(out_path.resolve()).as_posix()

    direct_groups, batch_demos = _create_synthetic_fixture_groups(
        synth_images_dir,
        out_root=out_path,
        synthetic_count=synthetic_count,
        batch_demo_count=batch_demo_count,
        language=language,
        dry_run=dry_run,
        scene_offset=scene_offset,
    )

    schema = get_generation_json_schema()
    report_path = out_path / "media_run_report.json"
    prompts_preview: list[dict[str, Any]] = []
    dedupe_index: DedupeIndex | None = None
    batch_hashes: set[str] = set()
    existing_ids: set[str] = set()
    if not dry_run:
        dedupe_index, batch_hashes = _build_dedupe_index(corpus_path, output_dir=out_path)
        existing_ids = _collect_existing_synthetic_ids(
            corpus_path / "synthetic_examples.jsonl",
            out_path / "text_examples.jsonl",
            out_path / "media_examples.jsonl",
        )

    active_client = (
        None
        if dry_run
        else (
            client
            or AgyClient(
                model=model,
                effort=effort,
                no_server=False,
                timeout_seconds=timeout_seconds,
            )
        )
    )

    accepted_all: list[dict[str, Any]] = []
    rejected_all: list[dict[str, Any]] = []
    usage_fallback: dict[str, int | float] = {}

    def _run_direct_group(
        assets: Sequence[MediaAsset],
        *,
        grp_lang: str,
        user_hint: str,
        scenario_tag: str,
        add_dirs: list[str],
    ) -> None:
        prompt = build_media_generation_prompt(
            assets=assets,
            language=grp_lang,
            brand=brand,
            persona="companion",
            mode="vlm_direct",
            user_hint=user_hint,
        )
        if dry_run:
            prompts_preview.append(
                {
                    "mode": "vlm_direct",
                    "scenario_tag": scenario_tag,
                    "images": [a.relative_path for a in assets],
                    "add_dirs": add_dirs,
                    "prompt": prompt,
                }
            )
            return
        assert active_client is not None
        resp = active_client.generate_json(
            prompt,
            json_schema=schema if use_json_schema else None,
            add_dirs=add_dirs,
            max_retries=max_retries,
        )
        _accumulate_response_usage(usage_fallback, resp)
        candidates = _extract_candidates_from_response(resp.parsed_json)
        asset_map = _build_unique_basename_map(assets)
        acc, rej = _evaluate_and_partition_candidates(
            candidates,
            dedupe_index=dedupe_index,
            batch_hashes=batch_hashes,
            existing_ids=existing_ids,
            id_prefix="GEN-MED",
            split=split,
            allow_test=allow_test,
            default_behavior_tag=scenario_tag,
            brand=brand,
            provenance=f"agy_generated_media_{brand}",
            allow_media=True,
            media_root=out_path,
            default_modality="vlm_direct",
            default_images=[a.relative_path for a in assets],
            asset_basename_map=asset_map,
            fallback_lang="es" if grp_lang == "es" else "en",
            expected_persona="companion",
            requested_language=grp_lang,
        )
        accepted_all.extend(acc)
        rejected_all.extend(rej)

    # (a) Real media
    if real_assets:
        if should_use_batched_vision(len(real_assets)):
            acc_r, rej_r = _run_map_reduce_media_group(
                assets=real_assets,
                language=language,
                brand=brand,
                persona="companion",
                user_hint=_real_media_user_hint(language, batched=True),
                add_dirs=real_add_dirs,
                active_client=active_client,
                schema=schema,
                max_retries=max_retries,
                dedupe_index=dedupe_index,
                batch_hashes=batch_hashes,
                existing_ids=existing_ids,
                split=split,
                allow_test=allow_test,
                out_path=out_path,
                dry_run=dry_run,
                prompts_preview=prompts_preview,
                usage_acc=usage_fallback,
                use_json_schema=use_json_schema,
            )
            accepted_all.extend(acc_r)
            rejected_all.extend(rej_r)
        else:
            _run_direct_group(
                real_assets,
                grp_lang=language,
                user_hint=_real_media_user_hint(language, batched=False),
                scenario_tag="media_single_photo" if len(real_assets) == 1 else "media_multi_photo",
                add_dirs=real_add_dirs,
            )

    # (b) Synthetic direct groups
    for grp in direct_groups:
        _run_direct_group(
            grp["assets"],
            grp_lang=grp["language"],
            user_hint=grp["user_hint"],
            scenario_tag=grp["scenario_tag"],
            add_dirs=[grp["add_dir"]],
        )

    # (b) Synthetic batched map-reduce demos
    for demo in batch_demos:
        acc_b, rej_b = _run_map_reduce_media_group(
            assets=demo["assets"],
            language=demo["language"],
            brand=brand,
            persona="companion",
            user_hint=demo["user_hint"],
            add_dirs=[demo["add_dir"]],
            active_client=active_client,
            schema=schema,
            max_retries=max_retries,
            dedupe_index=dedupe_index,
            batch_hashes=batch_hashes,
            existing_ids=existing_ids,
            split=split,
            allow_test=allow_test,
            out_path=out_path,
            dry_run=dry_run,
            prompts_preview=prompts_preview,
            usage_acc=usage_fallback,
            use_json_schema=use_json_schema,
        )
        accepted_all.extend(acc_b)
        rejected_all.extend(rej_b)

    media_out = out_path / "media_examples.jsonl"
    rej_out = out_path / "rejected_generated.jsonl"
    if not dry_run:
        _atomic_append_jsonl(media_out, accepted_all)
        _atomic_append_jsonl(rej_out, rejected_all)

    usage_dict: dict[str, Any] = {} if dry_run else _client_usage_dict(active_client, usage_fallback)
    report: dict[str, Any] = {
        "ok": True,
        "dry_run": dry_run,
        "language": language,
        "brand": brand,
        "split": split,
        "model": model,
        "output_dir": str(out_path),
        "media_root": str(out_path),
        "real_asset_count": len(real_assets),
        "synthetic_direct_groups": len(direct_groups),
        "batch_demo_count": len(batch_demos),
        "accepted_count": len(accepted_all),
        "rejected_count": len(rejected_all),
        "media_examples_path": str(media_out),
        "rejected_path": str(rej_out),
        "usage": usage_dict,
    }
    if dry_run:
        report["prompts_preview"] = prompts_preview
        report["json_schema"] = schema

    _atomic_write_json(report_path, report)
    return report


def export_dataset(
    input_paths: Sequence[str | Path],
    output_path: str | Path,
    *,
    arguments_format: str = "json_string",
    unwrap: bool = True,
) -> dict[str, Any]:
    """Export one or more JSONL files with normalized function.arguments format atomically."""
    if isinstance(input_paths, (str, bytes, bytearray, Path)) or not isinstance(input_paths, Sequence):
        raise ValueError("input_paths must be a non-empty sequence of paths, not a bare str/Path")
    if len(input_paths) == 0:
        raise ValueError("input_paths must contain at least one input path")
    if arguments_format not in ("json_string", "dict"):
        raise ValueError(f"Unsupported arguments_format {arguments_format!r}; expected 'json_string' or 'dict'")

    validated_inputs = [_validate_safe_path(p, "input_paths entry") for p in input_paths]
    out_file = _validate_safe_path(output_path, "output_path")

    exported_lines: list[str] = []
    for in_path in validated_inputs:
        for obj in _read_jsonl_records(in_path):
            target = unwrap_record(obj) if unwrap else obj
            converted = convert_arguments_format(target, mode=arguments_format)
            exported_lines.append(json.dumps(converted, ensure_ascii=False))

    payload = ("\n".join(exported_lines) + "\n") if exported_lines else ""
    _atomic_write_text(out_file, payload)

    return {
        "ok": True,
        "input_paths": [str(p) for p in validated_inputs],
        "output_path": str(out_file),
        "total_rows": len(exported_lines),
        "arguments_format": arguments_format,
        "unwrap": unwrap,
    }


def _infer_language_from_record(unwrapped: dict[str, Any]) -> str:
    messages = unwrapped.get("messages")
    if isinstance(messages, list) and messages and isinstance(messages[0], dict):
        sys_content = str(messages[0].get("content") or "")
        dev_lang = _detect_system_prompt_device_language(sys_content)
        if dev_lang == "Spanish":
            return "es-MX"
    return "en-US"


def _collect_record_image_paths(unwrapped: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    if isinstance(unwrapped.get("images"), list):
        paths.extend(x for x in unwrapped["images"] if isinstance(x, str))
    messages = unwrapped.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict) and isinstance(msg.get("images"), list):
                paths.extend(x for x in msg["images"] if isinstance(x, str))
    return paths


def _copy_media_file_atomically(src_file: Path, dest_file: Path) -> None:
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dest_file.parent),
        prefix=f".tmp_{dest_file.stem}_",
        suffix=dest_file.suffix or ".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copyfile(src_file, tmp_path)
        os.chmod(tmp_path, 0o644)
        with tmp_path.open("rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest_file)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def merge_generated(
    input_path: str | Path,
    target_dir: str | Path = ".",
    *,
    apply: bool = False,
    allow_test: bool = False,
    backup_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate and optionally merge generated records into clean splits with timestamped backups."""
    in_file = _validate_safe_path(input_path, "input_path")
    target_root = _validate_safe_path(target_dir, "target_dir")
    custom_backup = _validate_safe_path(backup_dir, "backup_dir") if backup_dir is not None else None

    if not in_file.exists() or not in_file.is_file():
        raise FileNotFoundError(f"Input file does not exist: {in_file}")

    raw_rows = _read_jsonl_records(in_file)
    dedupe_index, batch_hashes = _build_dedupe_index(target_root, include_synthetic_manifest=True)
    existing_ids = _collect_existing_synthetic_ids(target_root / "synthetic_examples.jsonl")

    errors: list[dict[str, Any]] = []
    duplicate_rows = 0
    invalid_rows = 0
    staged_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "valid": [], "test": []}
    staged_provenance: list[dict[str, Any]] = []
    staged_media_paths: list[str] = []

    if (in_file.parent / "media_images").exists():
        media_root_candidate = in_file.parent
    elif (target_root / "media_images").exists():
        media_root_candidate = target_root
    else:
        media_root_candidate = in_file.parent

    for row_idx, row in enumerate(raw_rows, start=1):
        row_errors: list[str] = []
        split = row.get("target_split") if "target_split" in row else "train"
        if split not in VALID_SPLITS:
            row_errors.append(f"Invalid target_split {split!r}")
        elif split == "test" and not allow_test:
            raise ValueError(
                f"Refusing to merge row {row_idx} targeting 'test' split unless allow_test=True"
            )

        try:
            unwrapped = unwrap_record(row)
        except (TypeError, ValueError) as exc:
            invalid_rows += 1
            errors.append({"line": row_idx, "errors": [str(exc)]})
            continue

        has_media = ("images" in unwrapped) or (
            isinstance(unwrapped.get("messages"), list)
            and any(isinstance(m, dict) and "images" in m for m in unwrapped["messages"])
        )
        outer_modality = row.get("modality") if "modality" in row else None
        inner_modality = unwrapped.get("modality") if "modality" in unwrapped else None
        if outer_modality is not None and inner_modality is not None and outer_modality != inner_modality:
            row_errors.append(
                f"Conflicting outer modality {outer_modality!r} and record modality {inner_modality!r}"
            )
        modality = inner_modality if inner_modality is not None else outer_modality
        require_tools = modality != "vlm_map_reduce_batch"
        val_res = validate_record(
            row,
            allow_media=has_media,
            media_root=media_root_candidate if has_media else None,
            require_standard_tools=require_tools,
        )
        row_errors.extend(val_res.errors)
        row_errors.extend(_validate_list_typed_fields(row))

        if modality == "vlm_map_reduce_batch":
            r_h = record_hash(unwrapped)
            m_h = messages_hash(unwrapped)
            if r_h in batch_hashes or m_h in batch_hashes:
                duplicate_rows += 1
                row_errors.append("exact_batch_duplicate: Batch extraction record already exists")
        else:
            is_dup, dup_reason, dup_detail = dedupe_index.check(row)
            if is_dup:
                duplicate_rows += 1
                row_errors.append(f"{dup_reason}: {dup_detail}")

        if row_errors:
            invalid_rows += 1
            errors.append({"line": row_idx, "errors": row_errors})
            continue

        if modality == "vlm_map_reduce_batch":
            batch_hashes.add(record_hash(unwrapped))
            batch_hashes.add(messages_hash(unwrapped))
        else:
            dedupe_index.add_record(row, source=f"incoming:{row_idx}")
        syn_id = row.get("synthetic_id")
        if not isinstance(syn_id, str) or not syn_id.strip() or syn_id in existing_ids:
            syn_id = _next_synthetic_id("GEN-MRG", existing_ids)
        else:
            existing_ids.add(syn_id)

        inferred_lang = row.get("language") or _infer_language_from_record(unwrapped)
        prov_entry = _wrap_provenance_record(
            copy.deepcopy(unwrapped),
            synthetic_id=syn_id,
            target_split=str(split),
            behavior_tag=str(row.get("behavior_tag") or "generated"),
            user_language=str(inferred_lang),
            provenance=str(row.get("provenance") or "agy_generated"),
        )
        staged_by_split[str(split)].append(copy.deepcopy(unwrapped))
        staged_provenance.append(prov_entry)
        if has_media:
            img_paths = _collect_record_image_paths(unwrapped)
            for p_str in img_paths:
                if Path(p_str).is_absolute():
                    row_errors.append(f"Absolute image path not permitted during merge: {p_str}")
            if row_errors:
                invalid_rows += 1
                errors.append({"line": row_idx, "errors": row_errors})
                continue
            staged_media_paths.extend(img_paths)

    counts_by_split = {k: len(v) for k, v in staged_by_split.items() if v}
    ok = len(errors) == 0

    if not ok or not apply:
        return {
            "ok": ok,
            "applied": False,
            "dry_run": not apply,
            "input_path": str(in_file),
            "target_dir": str(target_root),
            "total_rows": len(raw_rows),
            "valid_rows": len(staged_provenance),
            "invalid_rows": invalid_rows,
            "duplicate_rows": duplicate_rows,
            "counts_by_split": counts_by_split,
            "backup_dir": None,
            "modified_files": [],
            "errors": errors,
        }

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_parent = custom_backup if custom_backup is not None else (target_root / "backups")
    base_backup = backup_parent / f"backup_{ts}"
    backup_root = base_backup
    suffix = 1
    while backup_root.exists():
        backup_root = backup_parent / f"backup_{ts}_{suffix}"
        suffix += 1
    backup_root.mkdir(parents=True, exist_ok=True)

    target_root.mkdir(parents=True, exist_ok=True)
    modified_files: list[str] = []

    files_to_modify: list[tuple[Path, list[dict[str, Any]]]] = [
        (target_root / f"{split_name}_clean.jsonl", rows)
        for split_name, rows in staged_by_split.items()
        if rows
    ]
    if staged_provenance:
        files_to_modify.append((target_root / "synthetic_examples.jsonl", staged_provenance))

    for dest_file, _ in files_to_modify:
        if dest_file.exists():
            shutil.copy2(dest_file, backup_root / dest_file.name)

    for dest_file, rows in files_to_modify:
        _atomic_append_jsonl(dest_file, rows)
        modified_files.append(str(dest_file))

    if staged_media_paths and target_root.resolve() != media_root_candidate.resolve():
        src_root_resolved = media_root_candidate.resolve()
        dst_root_resolved = target_root.resolve()
        for rel_img in dict.fromkeys(staged_media_paths):
            raw_path = Path(rel_img)
            if raw_path.is_absolute():
                raise ValueError(f"Absolute image path not permitted during merge: {rel_img}")
            src_img = (src_root_resolved / raw_path).resolve()
            dst_img = (dst_root_resolved / raw_path).resolve(strict=False)
            if (
                src_img.is_relative_to(src_root_resolved)
                and dst_img.is_relative_to(dst_root_resolved)
                and src_img.exists()
                and src_img.is_file()
            ):
                _copy_media_file_atomically(src_img, dst_img)
                modified_files.append(str(dst_img))

    return {
        "ok": True,
        "applied": True,
        "dry_run": False,
        "input_path": str(in_file),
        "target_dir": str(target_root),
        "total_rows": len(raw_rows),
        "valid_rows": len(staged_provenance),
        "invalid_rows": 0,
        "duplicate_rows": 0,
        "counts_by_split": counts_by_split,
        "backup_dir": str(backup_root),
        "modified_files": modified_files,
        "errors": [],
    }


def validate_jsonl_files(
    input_paths: Sequence[str | Path],
    *,
    corpus_dir: str | Path | None = None,
    allow_media: bool = False,
    media_root: str | Path | None = None,
    expected_brand: str | None = None,
) -> tuple[bool, list[dict[str, Any]]]:
    """Validate one or more JSONL files against contract and cross-file/corpus dedupe."""
    from dataset_gen.validator import validate_jsonl_file

    if isinstance(input_paths, (str, bytes, bytearray, Path)) or not isinstance(input_paths, Sequence):
        raise ValueError("input_paths must be a non-empty sequence of paths, not a bare str/Path")
    if len(input_paths) == 0:
        raise ValueError("input_paths must contain at least one input path")

    validated_inputs = [_validate_safe_path(p, "input_paths entry") for p in input_paths]
    validated_media_root = _validate_safe_path(media_root, "media_root") if media_root is not None else None
    resolved_inputs = {p.resolve() for p in validated_inputs}

    dedupe_index: DedupeIndex | None = None
    batch_hashes: set[str] = set()

    if corpus_dir is not None:
        corpus_path = _validate_safe_path(corpus_dir, "corpus_dir")
        dedupe_index = DedupeIndex(ngram_size=3, track_ngrams=True)
        for fname in (
            "train_clean.jsonl",
            "valid_clean.jsonl",
            "test_clean.jsonl",
            "rejected_examples.jsonl",
        ):
            cand = corpus_path / fname
            if cand.exists() and cand.is_file() and cand.resolve() not in resolved_inputs:
                for line_no, obj in enumerate(_read_jsonl_records(cand), start=1):
                    unwrapped = unwrap_record(obj)
                    if unwrapped.get("modality") == "vlm_map_reduce_batch":
                        batch_hashes.add(record_hash(unwrapped))
                        batch_hashes.add(messages_hash(unwrapped))
                    else:
                        dedupe_index.add_record(obj, source=f"{fname}:{line_no}")
    elif len(validated_inputs) > 1:
        dedupe_index = DedupeIndex(ngram_size=3, track_ngrams=True)

    reports: list[dict[str, Any]] = []
    all_ok = True
    for in_path in validated_inputs:
        res = validate_jsonl_file(
            in_path,
            dedupe_index=dedupe_index,
            allow_media=allow_media,
            media_root=validated_media_root,
            expected_brand=expected_brand,
        )
        if in_path.exists() and in_path.is_file():
            errored_lines = {entry.get("line") for entry in res.get("row_errors", [])}
            try:
                with in_path.open("r", encoding="utf-8") as fh:
                    raw_lines = fh.readlines()
            except (OSError, UnicodeDecodeError):
                raw_lines = []
            for line_no, raw_line in enumerate(raw_lines, start=1):
                if not raw_line.strip() or line_no in errored_lines:
                    continue
                try:
                    obj = json.loads(raw_line)
                    unwrapped = unwrap_record(obj)
                except (ValueError, json.JSONDecodeError) as exc:
                    res["row_errors"].append({"line": line_no, "errors": [str(exc)]})
                    res["invalid_rows"] += 1
                    res["valid_rows"] = max(0, res["valid_rows"] - 1)
                    res["ok"] = False
                    errored_lines.add(line_no)
                    continue
                list_errs = _validate_list_typed_fields(obj)
                if list_errs:
                    res["row_errors"].append({"line": line_no, "errors": list_errs})
                    res["invalid_rows"] += 1
                    res["valid_rows"] = max(0, res["valid_rows"] - 1)
                    res["ok"] = False
                    errored_lines.add(line_no)
                    continue
                if unwrapped.get("modality") == "vlm_map_reduce_batch":
                    r_h = record_hash(unwrapped)
                    m_h = messages_hash(unwrapped)
                    if r_h in batch_hashes or m_h in batch_hashes:
                        res["row_errors"].append(
                            {
                                "line": line_no,
                                "errors": ["exact_batch_duplicate: Batch extraction record already exists"],
                            }
                        )
                        res["duplicate_rows"] += 1
                        res["invalid_rows"] += 1
                        res["valid_rows"] = max(0, res["valid_rows"] - 1)
                        res["ok"] = False
                        errored_lines.add(line_no)
                    else:
                        batch_hashes.add(r_h)
                        batch_hashes.add(m_h)
                elif dedupe_index is not None and len(validated_inputs) > 1:
                    dedupe_index.add_record(obj, source=f"{in_path.name}:{line_no}")

        reports.append(res)
        if not res["ok"]:
            all_ok = False
    return all_ok, reports
