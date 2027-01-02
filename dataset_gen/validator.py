"""Pure-stdlib SFT dataset validator, deduplication index, and argument converter."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from dataset_gen.contracts import (
    CALENDAR_OPS,
    CALENDAR_PROVIDERS,
    CANONICAL_READ_ORDER,
    CANONICAL_READ_RANK,
    MODEL_PROFILE,
    TOOL_ALLOWED_ARGS,
    TOOL_REQUIRED_ARGS,
    TOOL_SPECS,
    TOOL_SPECS_BY_NAME,
    VALID_BRANDS,
    VALID_PERSONAS,
    VALID_PRIORITIES,
    WORKSPACE_OPS,
)

VALID_ROLES: frozenset[str] = frozenset({"system", "user", "assistant", "tool"})
VALID_MODALITIES: tuple[str, ...] = (
    "text",
    "vlm_direct",
    "vlm_map_reduce_batch",
    "vlm_map_reduce_consolidate",
)

_THINK_TAG_RE = re.compile(r"</?(?:think|thought)\b[^>]*>", re.IGNORECASE)
_BULLET_LIST_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+\S", re.MULTILINE)
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+\S", re.MULTILINE)
_LATEX_RE = re.compile(
    r"\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|\\begin\{[^}]+\}"
)
_CODE_FENCE_RE = re.compile(r"```|^\s*~~~", re.MULTILINE)
_EMOJI_RE = re.compile(
    r"[\U0001F300-\U0001FAFF\U0001F000-\U0001F0FF"
    r"\u2600-\u27BF\u231A-\u231B\u23E9-\u23F3\u23F8-\u23FA"
    r"\u2B50\u2B55]"
)
_COLLISION_RE = re.compile(
    r"\bporfa\s+organiza\s+organizar\b"
    r"|\banota\s+anotar\b"
    r"|\badd\s+plan\b"
    r"|\badd\s+create\b"
    r"|\badd\s+organize\b",
    re.IGNORECASE,
)
_BRAND_WORD_RE = {
    "livii": re.compile(r"\blivii\b", re.IGNORECASE),
    "neblii": re.compile(r"\bneblii\b", re.IGNORECASE),
}

_TASK_REQUIRED_KEYS: frozenset[str] = frozenset(
    {"title", "emoji", "priority", "durationMinutes", "subtasks"}
)


@dataclass
class ValidationResult:
    """Outcome of validating a single SFT conversation record."""

    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


def unwrap_record(obj: Any) -> dict[str, Any]:
    """Return the inner {messages, tools} dict for bare or wrapped records."""
    if not isinstance(obj, dict):
        raise TypeError(f"Record must be a dict, got {type(obj).__name__}")
    if "record" in obj and "messages" not in obj:
        inner = obj["record"]
        if not isinstance(inner, dict):
            raise ValueError("'record' field must be a dict")
        return inner
    return obj


def _canonical_json(value: Any) -> str:
    """Serialize value deterministically for content hashing."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _sha256_hex(text: str) -> str:
    """Compute SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_normalized_user_text(rec: dict[str, Any]) -> str:
    """Extract and whitespace/case-normalize concatenated user message content."""
    messages = rec.get("messages")
    if not isinstance(messages, list):
        return ""
    parts = [
        m.get("content", "")
        for m in messages
        if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)
    ]
    return " ".join("\n".join(parts).lower().split())


def record_hash(rec: dict[str, Any]) -> str:
    """Return SHA-256 hash of the canonical unwrapped record."""
    unwrapped = unwrap_record(rec)
    return _sha256_hex(_canonical_json(unwrapped))


def messages_hash(rec: dict[str, Any]) -> str:
    """Return SHA-256 hash of the canonical messages list."""
    unwrapped = unwrap_record(rec)
    return _sha256_hex(_canonical_json(unwrapped.get("messages", [])))


def user_text_hash(rec: dict[str, Any]) -> str:
    """Return SHA-256 hash of normalized user message text."""
    unwrapped = unwrap_record(rec)
    return _sha256_hex(_extract_normalized_user_text(unwrapped))


def char_ngrams(text: str, n: int = 3) -> set[str]:
    """Return character n-grams over whitespace/case-normalized text."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    norm = " ".join(text.lower().split())
    if not norm:
        return set()
    if len(norm) < n:
        return {norm}
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def jaccard_similarity(a: set[str] | frozenset[str], b: set[str] | frozenset[str]) -> float:
    """Compute Jaccard similarity between two n-gram sets."""
    if not a and not b:
        return 0.0
    intersection = len(a & b)
    return intersection / (len(a) + len(b) - intersection)


class DedupeIndex:
    """Exact and 3-gram Jaccard near-duplicate index across dataset splits."""

    record_hash = staticmethod(record_hash)
    messages_hash = staticmethod(messages_hash)
    user_text_hash = staticmethod(user_text_hash)
    char_ngrams = staticmethod(char_ngrams)
    jaccard_similarity = staticmethod(jaccard_similarity)

    def __init__(self, ngram_size: int = 3, *, track_ngrams: bool = True) -> None:
        if ngram_size <= 0:
            raise ValueError(f"ngram_size must be positive, got {ngram_size}")
        self.ngram_size = ngram_size
        self.track_ngrams = track_ngrams
        self._record_hashes: dict[str, str] = {}
        self._messages_hashes: dict[str, str] = {}
        self._user_hashes: dict[str, str] = {}
        self._ngram_entries: list[tuple[frozenset[str], str]] = []

    def add_record(self, rec: dict[str, Any], source: str = "") -> None:
        """Index a bare or wrapped record under the given source label."""
        unwrapped = unwrap_record(rec)
        label = source or "<unknown>"

        r_hash = record_hash(unwrapped)
        self._record_hashes.setdefault(r_hash, label)

        m_hash = messages_hash(unwrapped)
        self._messages_hashes.setdefault(m_hash, label)

        norm_user = _extract_normalized_user_text(unwrapped)
        if norm_user:
            u_hash = _sha256_hex(norm_user)
            self._user_hashes.setdefault(u_hash, label)
            if self.track_ngrams:
                grams = frozenset(char_ngrams(norm_user, n=self.ngram_size))
                if grams:
                    self._ngram_entries.append((grams, label))

    def add_jsonl(self, path: str | Path, source: str = "") -> int:
        """Load and index all records from a JSONL file, auto-unwrapping 'record'."""
        file_path = Path(path)
        src_prefix = source or str(file_path)
        count = 0
        with file_path.open("r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                self.add_record(obj, source=f"{src_prefix}:{line_no}")
                count += 1
        return count

    def check(
        self,
        rec: dict[str, Any],
        near_dup_threshold: float = 0.65,
    ) -> tuple[bool, str | None, str | None]:
        """Check rec against the index for exact or near duplicates."""
        if not 0.0 <= near_dup_threshold <= 1.0:
            raise ValueError(
                f"near_dup_threshold must be in [0.0, 1.0], got {near_dup_threshold}"
            )
        unwrapped = unwrap_record(rec)

        r_hash = record_hash(unwrapped)
        if r_hash in self._record_hashes:
            return (
                True,
                "exact_record_duplicate",
                f"Exact record match against {self._record_hashes[r_hash]}",
            )

        m_hash = messages_hash(unwrapped)
        if m_hash in self._messages_hashes:
            return (
                True,
                "exact_messages_duplicate",
                f"Exact messages match against {self._messages_hashes[m_hash]}",
            )

        norm_user = _extract_normalized_user_text(unwrapped)
        if not norm_user:
            return (False, None, None)

        u_hash = _sha256_hex(norm_user)
        if u_hash in self._user_hashes:
            return (
                True,
                "exact_user_duplicate",
                f"Exact user text match against {self._user_hashes[u_hash]}",
            )

        if not self._ngram_entries:
            return (False, None, None)

        grams = frozenset(char_ngrams(norm_user, n=self.ngram_size))
        if not grams:
            return (False, None, None)

        len_a = len(grams)
        min_len = math.ceil(near_dup_threshold * len_a) if near_dup_threshold > 0 else 0
        max_len = (len_a / near_dup_threshold) if near_dup_threshold > 0 else float("inf")

        best_sim = -1.0
        best_source = ""
        for cand_grams, cand_src in self._ngram_entries:
            len_b = len(cand_grams)
            if len_b < min_len or len_b > max_len:
                continue
            inter = len(grams & cand_grams)
            sim = inter / (len_a + len_b - inter)
            if sim >= near_dup_threshold and sim > best_sim:
                best_sim = sim
                best_source = cand_src

        if best_sim >= near_dup_threshold:
            return (
                True,
                "cross_split_near_duplicate",
                f"{self.ngram_size}-gram Jaccard similarity {best_sim:.3f} >= {near_dup_threshold:.2f} against {best_source}",
            )
        return (False, None, None)


def _validate_tools_field(tools: Any, errors: list[str]) -> None:
    """Validate that top-level tools structurally match TOOL_SPECS without extra keys."""
    if not isinstance(tools, list):
        errors.append("'tools' must be a list matching TOOL_SPECS")
        return

    seen_names: list[str] = []
    for idx, entry in enumerate(tools):
        if not isinstance(entry, dict):
            errors.append(f"tools[{idx}] must be a dict")
            continue
        if "returns" in entry:
            errors.append(f"tools[{idx}] has unexpected 'returns' key")
        extra_top = set(entry.keys()) - {"type", "function", "returns"}
        if extra_top:
            errors.append(f"tools[{idx}] has unexpected keys: {sorted(extra_top)}")
        if entry.get("type") != "function":
            errors.append(f"tools[{idx}].type must be 'function'")
        fn = entry.get("function")
        if not isinstance(fn, dict):
            errors.append(f"tools[{idx}].function must be a dict")
            continue
        if "returns" in fn:
            errors.append(f"tools[{idx}].function has unexpected 'returns' key")

        name = fn.get("name")
        if not isinstance(name, str) or name not in TOOL_SPECS_BY_NAME:
            errors.append(f"tools[{idx}].function.name {name!r} is not a recognized tool")
            continue
        seen_names.append(name)

        desc = fn.get("description")
        if not isinstance(desc, str) or not desc.strip():
            errors.append(f"tools[{idx}].function.description for {name} must be a non-empty string")

        params = fn.get("parameters")
        expected_params = TOOL_SPECS_BY_NAME[name]["function"]["parameters"]
        if not isinstance(params, dict):
            errors.append(f"tools[{idx}].function.parameters for {name} must be a dict")
            continue
        if params.get("type") != "object":
            errors.append(f"tools[{idx}].function.parameters.type for {name} must be 'object'")

        props = params.get("properties")
        expected_props = expected_params["properties"]
        if not isinstance(props, dict) or set(props.keys()) != set(expected_props.keys()):
            errors.append(
                f"tools[{idx}].function.parameters.properties for {name} does not match TOOL_SPECS"
            )
        else:
            for prop_name, expected_prop in expected_props.items():
                actual_prop = props[prop_name]
                if not isinstance(actual_prop, dict):
                    errors.append(
                        f"tools[{idx}] property {name}.{prop_name} must be a dict"
                    )
                    continue
                if actual_prop.get("type") != expected_prop.get("type"):
                    errors.append(
                        f"tools[{idx}] property {name}.{prop_name} type mismatch"
                    )
                if "items" in expected_prop and actual_prop.get("items") != expected_prop["items"]:
                    errors.append(
                        f"tools[{idx}] property {name}.{prop_name} items mismatch"
                    )

        raw_req = params.get("required", [])
        if (
            not isinstance(raw_req, list)
            or not all(isinstance(item, str) for item in raw_req)
            or len(raw_req) != len(set(raw_req))
            or frozenset(raw_req) != TOOL_REQUIRED_ARGS[name]
        ):
            errors.append(f"tools[{idx}] required args for {name} do not match TOOL_SPECS")

    if len(tools) != len(TOOL_SPECS) or set(seen_names) != set(TOOL_SPECS_BY_NAME.keys()):
        errors.append(
            f"'tools' must contain the exact {len(TOOL_SPECS)} tools from TOOL_SPECS"
        )


def _validate_images_list(
    images: Any,
    *,
    location: str,
    media_root: Path | None,
    errors: list[str],
) -> int:
    """Validate an images path list for bounds, path safety, and optional file checks."""
    if not isinstance(images, list):
        errors.append(f"{location} must be a list of image paths")
        return 0
    max_images = int(MODEL_PROFILE["max_images"])
    if not 1 <= len(images) <= max_images:
        errors.append(f"{location} must contain between 1 and {max_images} items, got {len(images)}")

    resolved_root = media_root.resolve() if media_root is not None else None
    for idx, item in enumerate(images):
        if not isinstance(item, str) or not item.strip():
            errors.append(f"{location}[{idx}] must be a non-empty string path")
            continue
        if "\x00" in item:
            errors.append(f"{location}[{idx}] contains NUL byte")
            continue

        path_obj = Path(item)
        normalized_parts = item.replace("\\", "/").split("/")
        if ".." in path_obj.parts or ".." in normalized_parts:
            errors.append(f"{location}[{idx}] contains forbidden path traversal '..': {item!r}")
            continue

        is_windows_abs = len(item) >= 2 and item[1] == ":" and item[0].isalpha()
        if resolved_root is None:
            if path_obj.is_absolute() or item.startswith(("/", "\\")) or is_windows_abs:
                errors.append(
                    f"{location}[{idx}] absolute path is not allowed without media_root: {item!r}"
                )
            continue

        if is_windows_abs or item.startswith("\\"):
            errors.append(
                f"{location}[{idx}] resolves outside media_root ({resolved_root}): {item!r}"
            )
            continue

        candidate = path_obj if path_obj.is_absolute() else (resolved_root / path_obj)
        try:
            resolved = candidate.resolve(strict=False)
        except OSError as exc:
            errors.append(f"{location}[{idx}] could not resolve path {item!r}: {exc}")
            continue
        if not resolved.is_relative_to(resolved_root):
            errors.append(
                f"{location}[{idx}] resolves outside media_root ({resolved_root}): {item!r}"
            )
            continue
        if not resolved.exists() or not resolved.is_file():
            errors.append(f"{location}[{idx}] does not exist as a file: {item!r}")
            continue
        if resolved.stat().st_size <= 0:
            errors.append(f"{location}[{idx}] is empty (0 bytes): {item!r}")
    return len(images)


def _validate_tasks_json(raw_value: Any, prefix: str, errors: list[str]) -> None:
    """Validate create_action_plan.tasksJSON nested JSON string."""
    if not isinstance(raw_value, str):
        errors.append(f"{prefix}: tasksJSON must be a JSON-encoded string")
        return
    try:
        decoded = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        errors.append(f"{prefix}: tasksJSON is not valid JSON: {exc}")
        return
    if isinstance(decoded, str):
        errors.append(f"{prefix}: tasksJSON must not be double-encoded")
        return
    if not isinstance(decoded, list) or len(decoded) == 0:
        errors.append(f"{prefix}: tasksJSON must decode to a non-empty list of task objects")
        return

    for idx, task in enumerate(decoded):
        if not isinstance(task, dict):
            errors.append(f"{prefix}: tasksJSON[{idx}] must be a dict")
            continue
        missing = _TASK_REQUIRED_KEYS - set(task.keys())
        if missing:
            errors.append(f"{prefix}: tasksJSON[{idx}] missing keys: {sorted(missing)}")
            continue
        if not isinstance(task["title"], str) or not task["title"].strip():
            errors.append(f"{prefix}: tasksJSON[{idx}].title must be a non-empty string")
        if not isinstance(task["emoji"], str) or not task["emoji"].strip():
            errors.append(f"{prefix}: tasksJSON[{idx}].emoji must be a non-empty string")
        if not isinstance(task["priority"], str) or task["priority"] not in VALID_PRIORITIES:
            errors.append(
                f"{prefix}: tasksJSON[{idx}].priority {task['priority']!r} not in {VALID_PRIORITIES}"
            )
        dur = task["durationMinutes"]
        if isinstance(dur, bool) or not isinstance(dur, int) or dur <= 0:
            errors.append(f"{prefix}: tasksJSON[{idx}].durationMinutes must be a positive int")
        subtasks = task["subtasks"]
        if (
            not isinstance(subtasks, list)
            or len(subtasks) == 0
            or not all(isinstance(s, str) and s.strip() for s in subtasks)
        ):
            errors.append(f"{prefix}: tasksJSON[{idx}].subtasks must be a non-empty list of non-empty strings")


def _validate_operations_json(raw_value: Any, prefix: str, errors: list[str]) -> None:
    """Validate propose_workspace_changes.operations_json nested JSON string."""
    if not isinstance(raw_value, str):
        errors.append(f"{prefix}: operations_json must be a JSON-encoded string")
        return
    try:
        decoded = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        errors.append(f"{prefix}: operations_json is not valid JSON: {exc}")
        return
    if isinstance(decoded, str):
        errors.append(f"{prefix}: operations_json must not be double-encoded")
        return
    if not isinstance(decoded, list) or len(decoded) == 0:
        errors.append(f"{prefix}: operations_json must decode to a non-empty list of operations")
        return

    for idx, op_obj in enumerate(decoded):
        if not isinstance(op_obj, dict):
            errors.append(f"{prefix}: operations_json[{idx}] must be a dict")
            continue
        op_name = op_obj.get("op")
        if not isinstance(op_name, str) or op_name not in WORKSPACE_OPS:
            errors.append(f"{prefix}: operations_json[{idx}].op {op_name!r} is invalid")
            continue
        spec = WORKSPACE_OPS[op_name]
        keys = set(op_obj.keys())
        missing = spec["required"] - keys
        if missing:
            errors.append(
                f"{prefix}: operations_json[{idx}] ({op_name}) missing required keys: {sorted(missing)}"
            )
        extra = keys - spec["allowed"]
        if extra:
            errors.append(
                f"{prefix}: operations_json[{idx}] ({op_name}) unexpected keys: {sorted(extra)}"
            )
        if "priority" in op_obj:
            prio = op_obj["priority"]
            if not isinstance(prio, str) or prio not in VALID_PRIORITIES:
                errors.append(
                    f"{prefix}: operations_json[{idx}] ({op_name}) priority {prio!r} not in {VALID_PRIORITIES}"
                )


def _parse_iso_datetime(
    value: Any,
    *,
    field_name: str,
    prefix: str,
    errors: list[str],
) -> datetime | None:
    """Parse an ISO-8601 date/time string or record a validation error."""
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{prefix} {field_name} must be a non-empty ISO-8601 string")
        return None
    raw = value.strip()
    if raw.endswith(("Z", "z")):
        raw = raw[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(raw)
    except ValueError as exc:
        errors.append(f"{prefix} {field_name} {value!r} is not valid ISO-8601: {exc}")
        return None


def _validate_calendar_operations_json(raw_value: Any, prefix: str, errors: list[str]) -> None:
    """Validate propose_calendar_changes.operations_json nested JSON string."""
    if not isinstance(raw_value, str):
        errors.append(f"{prefix}: operations_json must be a JSON-encoded string")
        return
    try:
        decoded = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        errors.append(f"{prefix}: operations_json is not valid JSON: {exc}")
        return
    if isinstance(decoded, str):
        errors.append(f"{prefix}: operations_json must not be double-encoded")
        return
    if not isinstance(decoded, list) or len(decoded) == 0:
        errors.append(f"{prefix}: operations_json must decode to a non-empty list of operations")
        return

    for idx, op_obj in enumerate(decoded):
        if not isinstance(op_obj, dict):
            errors.append(f"{prefix}: operations_json[{idx}] must be a dict")
            continue
        op_name = op_obj.get("op")
        if not isinstance(op_name, str) or op_name not in CALENDAR_OPS:
            errors.append(f"{prefix}: operations_json[{idx}].op {op_name!r} is invalid")
            continue
        spec = CALENDAR_OPS[op_name]
        keys = set(op_obj.keys())
        missing = spec["required"] - keys
        if missing:
            errors.append(
                f"{prefix}: operations_json[{idx}] ({op_name}) missing required keys: {sorted(missing)}"
            )
        extra = keys - spec["allowed"]
        if extra:
            errors.append(
                f"{prefix}: operations_json[{idx}] ({op_name}) unexpected keys: {sorted(extra)}"
            )
        if op_name in ("create_event", "update_event"):
            op_prefix = f"{prefix}: operations_json[{idx}] ({op_name})"
            start_dt = (
                _parse_iso_datetime(
                    op_obj["startISO"], field_name="startISO", prefix=op_prefix, errors=errors
                )
                if "startISO" in op_obj
                else None
            )
            end_dt = (
                _parse_iso_datetime(
                    op_obj["endISO"], field_name="endISO", prefix=op_prefix, errors=errors
                )
                if "endISO" in op_obj
                else None
            )
            if start_dt is not None and end_dt is not None:
                if (start_dt.tzinfo is None) != (end_dt.tzinfo is None):
                    errors.append(
                        f"{op_prefix} startISO and endISO must both include or both omit timezone info"
                    )
                elif not (start_dt < end_dt):
                    errors.append(
                        f"{op_prefix} startISO ({op_obj['startISO']!r}) must be strictly before endISO ({op_obj['endISO']!r})"
                    )


def _validate_tool_call(
    tc: Any,
    *,
    msg_idx: int,
    errors: list[str],
) -> tuple[str, str] | None:
    """Validate a single tool call dict and return (call_id, tool_name) when pairable."""
    prefix = f"messages[{msg_idx}].tool_calls[0]"
    if not isinstance(tc, dict):
        errors.append(f"{prefix} must be a dict")
        return None

    tc_id = tc.get("id")
    if not isinstance(tc_id, str) or not tc_id.strip():
        errors.append(f"{prefix}.id must be a non-empty string")
    if tc.get("type") != "function":
        errors.append(f"{prefix}.type must be 'function'")

    fn = tc.get("function")
    if not isinstance(fn, dict):
        errors.append(f"{prefix}.function must be a dict")
        return None

    name = fn.get("name")
    if not isinstance(name, str) or name not in TOOL_SPECS_BY_NAME:
        errors.append(f"{prefix}.function.name {name!r} is not in TOOL_SPECS_BY_NAME")
        return None

    raw_args = fn.get("arguments")
    if isinstance(raw_args, dict):
        args_dict = raw_args
    elif isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            errors.append(f"{prefix}.function.arguments is invalid JSON: {exc}")
            return (tc_id, name) if isinstance(tc_id, str) and tc_id.strip() else None
        if not isinstance(parsed, dict):
            errors.append(f"{prefix}.function.arguments JSON string must decode to a dict")
            return (tc_id, name) if isinstance(tc_id, str) and tc_id.strip() else None
        args_dict = parsed
    else:
        errors.append(f"{prefix}.function.arguments must be a dict or JSON string")
        return (tc_id, name) if isinstance(tc_id, str) and tc_id.strip() else None

    arg_keys = set(args_dict.keys())
    missing = TOOL_REQUIRED_ARGS[name] - arg_keys
    if missing:
        errors.append(f"{prefix} ({name}) missing required args: {sorted(missing)}")
    extra = arg_keys - TOOL_ALLOWED_ARGS[name]
    if extra:
        errors.append(f"{prefix} ({name}) unexpected args: {sorted(extra)}")

    if name == "create_action_plan" and "tasksJSON" in args_dict:
        _validate_tasks_json(args_dict["tasksJSON"], prefix, errors)
    elif name == "propose_workspace_changes" and "operations_json" in args_dict:
        _validate_operations_json(args_dict["operations_json"], prefix, errors)
    elif name == "propose_calendar_changes" and "operations_json" in args_dict:
        _validate_calendar_operations_json(args_dict["operations_json"], prefix, errors)
    elif name == "list_calendar_events" and "provider" in args_dict:
        provider = args_dict["provider"]
        if not isinstance(provider, str) or provider not in CALENDAR_PROVIDERS:
            errors.append(
                f"{prefix} (list_calendar_events) provider {provider!r} must be one of {CALENDAR_PROVIDERS}"
            )

    if isinstance(tc_id, str) and tc_id.strip():
        return (tc_id, name)
    return None


def _validate_assistant_text(
    content: Any,
    *,
    msg_idx: int,
    allow_bullets: bool,
    is_warm: bool,
    expected_brand: str | None,
    errors: list[str],
) -> None:
    """Validate non-tool assistant reply text against formatting and persona rules."""
    prefix = f"messages[{msg_idx}]"
    if not isinstance(content, str) or not content.strip():
        errors.append(f"{prefix}.content must be a non-empty string")
        return

    if _THINK_TAG_RE.search(content):
        errors.append(f"{prefix}.content contains forbidden <think>/<thought> tag")
    if not allow_bullets and _BULLET_LIST_RE.search(content):
        errors.append(f"{prefix}.content contains forbidden Markdown bullet list")
    if _HEADING_RE.search(content):
        errors.append(f"{prefix}.content contains forbidden Markdown heading")
    if _LATEX_RE.search(content):
        errors.append(f"{prefix}.content contains forbidden LaTeX block")
    if _CODE_FENCE_RE.search(content):
        errors.append(f"{prefix}.content contains forbidden code fence")
    if is_warm and _EMOJI_RE.search(content):
        errors.append(f"{prefix}.content contains emoji, which is forbidden for warm persona")
    if _COLLISION_RE.search(content):
        errors.append(f"{prefix}.content contains awkward template verb collision")

    if expected_brand is not None:
        other = "neblii" if expected_brand in ("livii", "livii-strict") else "livii"
        if _BRAND_WORD_RE[other].search(content):
            errors.append(
                f"{prefix}.content mentions wrong brand {other!r} for expected_brand={expected_brand!r}"
            )


def _detect_prompt_persona(sys_content: str) -> str | None:
    """Detect persona from system prompt markers."""
    lower = sys_content.lower()
    if "warm and grounded companion" in lower or "no emojis" in lower:
        return "warm"
    if "productivity and planning strategist" in lower:
        return "strategist"
    if "personal daily planning companion" in lower:
        return "companion"
    return None


def _resolve_persona(
    rec: dict[str, Any],
    outer: dict[str, Any],
    sys_content: str,
    errors: list[str],
) -> tuple[str | None, bool]:
    """Validate optional persona metadata against system prompt and return (persona, is_warm)."""
    meta_persona = rec.get("persona") if "persona" in rec else outer.get("persona")
    prompt_persona = _detect_prompt_persona(sys_content)

    valid_meta: str | None = None
    if meta_persona is not None:
        if not isinstance(meta_persona, str) or meta_persona not in VALID_PERSONAS:
            errors.append(f"Invalid persona metadata {meta_persona!r}; expected one of {VALID_PERSONAS}")
        else:
            valid_meta = meta_persona
            if prompt_persona is not None and valid_meta != prompt_persona:
                errors.append(
                    f"Metadata persona {valid_meta!r} conflicts with system prompt persona {prompt_persona!r}"
                )

    persona = prompt_persona or valid_meta
    is_warm = (prompt_persona == "warm") or (valid_meta == "warm")
    return persona, is_warm


def check_canonical_read_order(messages: list[Any]) -> list[str]:
    """Verify contiguous read-tool calls within each user turn follow CANONICAL_READ_RANK."""
    errors: list[str] = []
    block_reads: list[str] = []

    def _flush() -> None:
        if len(block_reads) >= 2:
            ranks = [CANONICAL_READ_RANK[name] for name in block_reads]
            if ranks != sorted(ranks):
                errors.append(
                    f"non_canonical_read_order: {' -> '.join(block_reads)} "
                    f"(expected order {list(CANONICAL_READ_ORDER)})"
                )
        block_reads.clear()

    for msg in messages[1:]:
        if not isinstance(msg, dict):
            _flush()
            continue
        role = msg.get("role")
        if role == "user":
            _flush()
        elif role == "assistant":
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        _flush()
                        continue
                    fn = tc.get("function")
                    fn_name = fn.get("name") if isinstance(fn, dict) else None
                    if isinstance(fn_name, str) and fn_name in CANONICAL_READ_RANK:
                        block_reads.append(fn_name)
                    else:
                        _flush()
            else:
                _flush()
        elif role != "tool":
            _flush()

    _flush()
    return errors


def validate_record(
    obj: Any,
    *,
    allow_media: bool = False,
    media_root: str | Path | None = None,
    expected_brand: str | None = None,
    require_standard_tools: bool = True,
) -> ValidationResult:
    """Validate an SFT conversation record against Orbitoa/Qwen3.5 dataset contracts."""
    if expected_brand is not None and expected_brand not in VALID_BRANDS:
        raise ValueError(f"Unsupported expected_brand {expected_brand!r}; expected one of {VALID_BRANDS}")

    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(obj, dict):
        return ValidationResult(ok=False, errors=["Record must be a dict"], warnings=[], stats={})

    try:
        rec = unwrap_record(obj)
    except (TypeError, ValueError) as exc:
        return ValidationResult(ok=False, errors=[str(exc)], warnings=[], stats={})

    modality = rec.get("modality") if "modality" in rec else obj.get("modality")
    if modality is not None:
        if not isinstance(modality, str) or modality not in VALID_MODALITIES:
            errors.append(f"Invalid modality {modality!r}; expected one of {VALID_MODALITIES}")
    is_batch_vision = modality == "vlm_map_reduce_batch"

    if require_standard_tools and not is_batch_vision:
        _validate_tools_field(rec.get("tools"), errors)

    root_path = Path(media_root) if media_root is not None else None
    total_images = 0
    top_images = rec.get("images") if "images" in rec else obj.get("images")
    if top_images is not None:
        if not allow_media:
            errors.append("Media field 'images' is not allowed when allow_media=False")
        else:
            total_images += _validate_images_list(
                top_images, location="images", media_root=root_path, errors=errors
            )

    messages = rec.get("messages")
    if not isinstance(messages, list) or len(messages) == 0:
        errors.append("'messages' must be a non-empty list")
        return ValidationResult(
            ok=False,
            errors=errors,
            warnings=warnings,
            stats={"message_count": 0, "modality": modality, "has_media": total_images > 0},
        )

    first_msg = messages[0]
    if not isinstance(first_msg, dict) or first_msg.get("role") != "system":
        errors.append("messages[0].role must be 'system'")
        sys_content = ""
    else:
        sys_content = first_msg.get("content") if isinstance(first_msg.get("content"), str) else ""
        if not sys_content.strip():
            errors.append("messages[0].content must be a non-empty string")

    persona, is_warm = _resolve_persona(rec, obj, sys_content, errors)

    if expected_brand is not None and sys_content:
        expected_key = "livii" if expected_brand in ("livii", "livii-strict") else "neblii"
        other_key = "neblii" if expected_key == "livii" else "livii"
        if not is_batch_vision and not _BRAND_WORD_RE[expected_key].search(sys_content):
            errors.append(f"System prompt does not match expected_brand={expected_brand!r}")
        if _BRAND_WORD_RE[other_key].search(sys_content):
            errors.append(
                f"System prompt contains wrong brand {other_key!r} for expected_brand={expected_brand!r}"
            )

    system_count = 0
    user_count = 0
    tool_names: list[str] = []
    seen_tool_call_ids: set[str] = set()
    pending_tool_call: tuple[str, str] | None = None

    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            errors.append(f"messages[{idx}] must be a dict")
            continue

        role = msg.get("role")
        if role not in VALID_ROLES:
            errors.append(f"messages[{idx}].role {role!r} is invalid")
            continue

        msg_images = msg.get("images")
        if msg_images is not None:
            if not allow_media:
                errors.append(f"messages[{idx}].images is not allowed when allow_media=False")
            elif role != "user":
                errors.append(f"messages[{idx}].images is only allowed on 'user' messages")
            else:
                total_images += _validate_images_list(
                    msg_images,
                    location=f"messages[{idx}].images",
                    media_root=root_path,
                    errors=errors,
                )

        if pending_tool_call is not None and role != "tool":
            errors.append(
                f"Unanswered tool_call_id {pending_tool_call[0]!r} before messages[{idx}] ({role})"
            )
            pending_tool_call = None

        if role == "system":
            system_count += 1
            if idx != 0:
                errors.append(f"Unexpected additional system message at messages[{idx}]")
        elif role == "user":
            user_count += 1
            u_content = msg.get("content")
            if not isinstance(u_content, str):
                errors.append(f"messages[{idx}].content must be a string")
            else:
                if not u_content.strip() and not (allow_media and (top_images or msg_images)):
                    errors.append(f"messages[{idx}].content must be a non-empty string")
                if _COLLISION_RE.search(u_content):
                    errors.append(f"messages[{idx}].content contains awkward template verb collision")
        elif role == "assistant":
            if "tool_calls" in msg:
                if "content" in msg:
                    errors.append(
                        f"messages[{idx}] is a tool-calling assistant message and must omit 'content'"
                    )
                tool_calls = msg["tool_calls"]
                if not isinstance(tool_calls, list) or len(tool_calls) != 1:
                    errors.append(
                        f"messages[{idx}].tool_calls must be a list of exactly 1 function call"
                    )
                else:
                    paired = _validate_tool_call(tool_calls[0], msg_idx=idx, errors=errors)
                    if paired is not None:
                        if paired[0] in seen_tool_call_ids:
                            errors.append(
                                f"messages[{idx}].tool_calls[0].id {paired[0]!r} is duplicated in conversation"
                            )
                        else:
                            seen_tool_call_ids.add(paired[0])
                        pending_tool_call = paired
                        tool_names.append(paired[1])
            else:
                _validate_assistant_text(
                    msg.get("content"),
                    msg_idx=idx,
                    allow_bullets=is_batch_vision,
                    is_warm=is_warm,
                    expected_brand=expected_brand,
                    errors=errors,
                )
        elif role == "tool":
            if pending_tool_call is None:
                errors.append(f"Unexpected 'tool' message at messages[{idx}] without preceding tool_call")
            else:
                expected_id, expected_name = pending_tool_call
                if msg.get("tool_call_id") != expected_id:
                    errors.append(
                        f"messages[{idx}].tool_call_id {msg.get('tool_call_id')!r} != {expected_id!r}"
                    )
                if msg.get("name") != expected_name:
                    errors.append(
                        f"messages[{idx}].name {msg.get('name')!r} != {expected_name!r}"
                    )
                pending_tool_call = None

            t_content = msg.get("content")
            if not isinstance(t_content, str):
                errors.append(f"messages[{idx}].content must be a JSON string")
            else:
                try:
                    json.loads(t_content)
                except json.JSONDecodeError as exc:
                    errors.append(f"messages[{idx}].content is not valid JSON: {exc}")

    if system_count != 1:
        errors.append(f"Expected exactly 1 system message, found {system_count}")
    if user_count == 0:
        errors.append("Conversation must include at least 1 user message")
    if pending_tool_call is not None:
        errors.append(f"Unanswered tool_call_id {pending_tool_call[0]!r} at end of conversation")

    errors.extend(check_canonical_read_order(messages))

    last_msg = messages[-1]
    if not isinstance(last_msg, dict) or last_msg.get("role") != "assistant" or "tool_calls" in last_msg:
        errors.append("Final message must be a non-tool-calling 'assistant' text reply")

    max_images = int(MODEL_PROFILE["max_images"])
    if allow_media and total_images > max_images:
        errors.append(f"Total images across record ({total_images}) exceeds max_images ({max_images})")

    stats = {
        "message_count": len(messages),
        "turn_count": user_count,
        "tool_call_count": len(tool_names),
        "tool_names": tool_names,
        "image_count": total_images,
        "modality": modality,
        "has_media": total_images > 0,
        "persona": persona,
    }
    return ValidationResult(ok=len(errors) == 0, errors=errors, warnings=warnings, stats=stats)


def convert_arguments_format(record: dict[str, Any], mode: str = "json_string") -> dict[str, Any]:
    """Deep-copy record and convert tool_calls function.arguments to 'json_string' or 'dict'."""
    if mode not in ("json_string", "dict"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'json_string' or 'dict'")

    converted = copy.deepcopy(record)
    target = unwrap_record(converted)
    messages = target.get("messages")
    if not isinstance(messages, list):
        return converted

    for msg in messages:
        if not isinstance(msg, dict) or "tool_calls" not in msg:
            continue
        tool_calls = msg["tool_calls"]
        if not isinstance(tool_calls, list):
            continue
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            if not isinstance(fn, dict) or "arguments" not in fn:
                continue
            args = fn["arguments"]
            if mode == "json_string":
                if isinstance(args, dict):
                    fn["arguments"] = json.dumps(args, ensure_ascii=False)
                elif isinstance(args, str):
                    parsed = json.loads(args)
                    if not isinstance(parsed, dict):
                        raise ValueError("function.arguments JSON string must decode to a dict")
                else:
                    raise ValueError(f"Unsupported function.arguments type {type(args).__name__}")
            else:
                if isinstance(args, str):
                    parsed = json.loads(args)
                    if not isinstance(parsed, dict):
                        raise ValueError("function.arguments JSON string must decode to a dict")
                    fn["arguments"] = parsed
                elif not isinstance(args, dict):
                    raise ValueError(f"Unsupported function.arguments type {type(args).__name__}")

    return converted


def validate_jsonl_file(
    path: str | Path,
    *,
    dedupe_index: DedupeIndex | None = None,
    allow_media: bool = False,
    media_root: str | Path | None = None,
    expected_brand: str | None = None,
    require_standard_tools: bool = True,
) -> dict[str, Any]:
    """Validate an entire JSONL file for encoding, schema, and duplicate invariants."""
    file_path = Path(path)
    file_errors: list[str] = []
    warnings: list[str] = []
    row_errors: list[dict[str, Any]] = []

    raw_bytes = file_path.read_bytes()
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        file_errors.append("File contains UTF-8 BOM")
        raw_bytes = raw_bytes[3:]

    if b"\r\n" in raw_bytes or b"\r" in raw_bytes:
        file_errors.append("File contains CR/CRLF line endings; expected LF only")

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        file_errors.append(f"Invalid UTF-8 encoding: {exc}")
        return {
            "ok": False,
            "path": str(file_path),
            "total_rows": 0,
            "valid_rows": 0,
            "invalid_rows": 0,
            "duplicate_rows": 0,
            "file_errors": file_errors,
            "row_errors": row_errors,
            "warnings": warnings,
        }

    if "\x00" in text:
        file_errors.append("File contains NUL character")
    if "\ufffd" in text:
        file_errors.append("File contains U+FFFD replacement character")
    if text and not text.endswith("\n"):
        warnings.append("File is missing a trailing newline")

    if not text:
        lines: list[str] = []
    else:
        lines = text.split("\n")
        if text.endswith("\n"):
            lines.pop()

    total_rows = 0
    valid_rows = 0
    invalid_rows = 0
    duplicate_rows = 0
    intra_index = DedupeIndex(track_ngrams=False)

    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            file_errors.append(f"Line {line_no}: empty/blank line")
            continue

        total_rows += 1
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            invalid_rows += 1
            row_errors.append({"line": line_no, "errors": [f"JSON parse error: {exc}"]})
            continue

        res = validate_record(
            obj,
            allow_media=allow_media,
            media_root=media_root,
            expected_brand=expected_brand,
            require_standard_tools=require_standard_tools,
        )
        errors = list(res.errors)

        is_dup = False
        if isinstance(obj, dict):
            try:
                if dedupe_index is not None:
                    dup, reason, detail = dedupe_index.check(obj)
                    if dup:
                        is_dup = True
                        errors.append(f"{reason}: {detail}")

                intra_dup, intra_reason, intra_detail = intra_index.check(
                    obj, near_dup_threshold=1.0
                )
                if intra_dup and intra_reason in (
                    "exact_record_duplicate",
                    "exact_messages_duplicate",
                    "exact_user_duplicate",
                ):
                    is_dup = True
                    errors.append(f"intra_file_{intra_reason}: {intra_detail}")
                else:
                    intra_index.add_record(obj, source=f"{file_path}:{line_no}")
            except (TypeError, ValueError):
                pass

        if is_dup:
            duplicate_rows += 1
        if errors:
            invalid_rows += 1
            row_errors.append({"line": line_no, "errors": errors})
        else:
            valid_rows += 1

    ok = not file_errors and invalid_rows == 0
    return {
        "ok": ok,
        "path": str(file_path),
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "invalid_rows": invalid_rows,
        "duplicate_rows": duplicate_rows,
        "file_errors": file_errors,
        "row_errors": row_errors,
        "warnings": warnings,
    }
