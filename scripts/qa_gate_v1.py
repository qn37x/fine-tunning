#!/usr/bin/env python3
"""Strict pre-merge QA gate for Livii v1 staged batches, MLX exports, and DPO pairs.

Enforces:
  - Canonical 9-tool schemas, v1 system prompts, and 100% canonical read order
  - Strict nested-JSON validation & fuzz checks for propose_calendar_changes (4 ops),
    propose_workspace_changes (all 13 ops), and create_action_plan
  - DPO pairs JSONL validation (--dpo-pairs)
  - Lexical diversity & opener cap (train user & assistant 4-gram openers <= 1.0%,
    distinct-1 / distinct-2, template-cluster concentration)
  - Cross-split leakage (--check-leakage: exact dup, 3-gram Jaccard < 0.35,
    TF-IDF (1,2) cosine < 0.40, offline char 4-gram/word hybrid similarity proxy < 0.45)
  - PyArrow JSONL validity (--exports)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from contracts_v1 import (  # noqa: E402
    ALLOWED_CAL_OPS,
    ALLOWED_HEXES,
    ALLOWED_WS_OPS,
    CALENDAR_OP_SPECS,
    CALENDAR_PROVIDERS,
    CANONICAL_READ_RANK,
    CANONICAL_TASK_ITEM_SCHEMAS,
    CANONICAL_TOOL_RESPONSES,
    TOOL_ALLOWED_ARGS,
    TOOL_REQUIRED_ARGS,
    TOOL_SPECS_BY_NAME,
    VALID_PRIORITIES,
    WORKSPACE_OP_SPECS,
)

ALLOWED_SPLITS = frozenset({"train", "valid", "test_ood"})
ALLOWED_LANGS = frozenset({"en-US", "es-MX"})
WEEKDAYS_EN = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
SYS_DATE_RE = re.compile(r"CURRENT TIME:\s*([A-Za-z]+),\s+([A-Za-z]+\s+\d{1,2},\s+\d{4})")
FORBIDDEN_RE = re.compile(r"\b(?:neblii|gemma)\b|</?think>", re.I)
TFIDF_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")
WORD_TOKEN_RE = re.compile(r"[a-záéíóúñü0-9']+")
HYBRID_WORD_RE = re.compile(r"[a-záéíóúñü0-9]+")
ISO_TZ_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})$")

DEFAULT_JACCARD_THRESHOLD = 0.35
DEFAULT_TFIDF_THRESHOLD = 0.40
DEFAULT_HYBRID_THRESHOLD = 0.45
DEFAULT_OPENER_MAX_SHARE = 0.01
DEFAULT_MIN_DISTINCT_1 = 0.05
DEFAULT_MIN_DISTINCT_2 = 0.20
DEFAULT_MAX_TEMPLATE_CLUSTER_SHARE = 0.05

_STRIPPED_EXPORT_KEYS = frozenset(
    {"behavior_tag", "scenario", "synthetic_id", "provenance", "target_split", "modality"}
)


def _is_nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_nonempty_str_list(val: Any) -> bool:
    return isinstance(val, list) and len(val) > 0 and all(_is_nonempty_str(item) for item in val)


def parse_tz_aware_iso(val: Any) -> datetime | None:
    """Parse an ISO-8601 date-time string that includes an explicit timezone offset or 'Z'."""
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not ISO_TZ_RE.match(s):
        return None
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt


def _decode_nested_json_list(raw_value: Any, field_name: str) -> tuple[list[dict[str, Any]], list[str]]:
    if not isinstance(raw_value, str):
        return [], [f"{field_name}_not_str"]
    try:
        decoded = json.loads(raw_value)
    except Exception:
        return [], [f"{field_name}_invalid_json"]
    if isinstance(decoded, str):
        return [], [f"{field_name}_double_encoded"]
    if not isinstance(decoded, list) or not decoded:
        return [], [f"{field_name}_empty_or_not_list"]
    return decoded, []


def validate_calendar_operations_json(raw_value: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Strictly validate propose_calendar_changes.operations_json across all 4 calendar ops."""
    ops, errs = _decode_nested_json_list(raw_value, "calendar_operations_json")
    if errs:
        return [], errs

    valid_ops: list[dict[str, Any]] = []
    for idx, o in enumerate(ops):
        if not isinstance(o, dict):
            errs.append(f"calendar_op_{idx}_not_dict")
            continue
        op_name = o.get("op")
        if not isinstance(op_name, str) or op_name not in ALLOWED_CAL_OPS:
            errs.append(f"invalid_calendar_op:{op_name!r}")
            continue
        valid_ops.append(o)
        spec = CALENDAR_OP_SPECS[op_name]
        extra = set(o.keys()) - spec["allowed"]
        if extra:
            errs.append(f"calendar_{op_name}_unexpected_keys:{sorted(extra)}")

        if op_name == "create_event":
            if not _is_nonempty_str(o.get("title")):
                errs.append("calendar_create_event_missing_title")
            start_dt = parse_tz_aware_iso(o.get("startISO"))
            end_dt = parse_tz_aware_iso(o.get("endISO"))
            if start_dt is None:
                errs.append("calendar_create_event_invalid_startISO")
            if end_dt is None:
                errs.append("calendar_create_event_invalid_endISO")
            if start_dt is not None and end_dt is not None and not (start_dt < end_dt):
                errs.append("calendar_create_event_start_not_before_end")
        elif op_name == "update_event":
            if not _is_nonempty_str(o.get("ref")):
                errs.append("calendar_update_event_missing_ref")
            has_start = "startISO" in o and o.get("startISO") is not None
            has_end = "endISO" in o and o.get("endISO") is not None
            start_dt = parse_tz_aware_iso(o.get("startISO")) if has_start else None
            end_dt = parse_tz_aware_iso(o.get("endISO")) if has_end else None
            if has_start and start_dt is None:
                errs.append("calendar_update_event_invalid_startISO")
            if has_end and end_dt is None:
                errs.append("calendar_update_event_invalid_endISO")
            if start_dt is not None and end_dt is not None and not (start_dt < end_dt):
                errs.append("calendar_update_event_start_not_before_end")
        elif op_name == "delete_event":
            if not _is_nonempty_str(o.get("ref")):
                errs.append("calendar_delete_event_missing_ref")
        elif op_name == "link_task":
            if not _is_nonempty_str(o.get("taskRef")) or not _is_nonempty_str(o.get("eventRef")):
                errs.append("calendar_link_task_missing_refs")

    return valid_ops, errs


def validate_workspace_operations_json(
    raw_value: Any,
    *,
    ws_refs: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Strictly validate propose_workspace_changes.operations_json across all 13 ops."""
    ops, errs = _decode_nested_json_list(raw_value, "ws_operations_json")
    if errs:
        return [], errs

    temps: set[str] = {
        o["tempId"].strip()
        for o in ops
        if isinstance(o, dict) and o.get("op") == "create_list" and _is_nonempty_str(o.get("tempId"))
    }
    known_refs = (ws_refs | temps) if ws_refs is not None else None

    valid_ops: list[dict[str, Any]] = []
    for idx, o in enumerate(ops):
        if not isinstance(o, dict):
            errs.append(f"ws_op_{idx}_not_dict")
            continue
        op_name = o.get("op")
        if not isinstance(op_name, str) or op_name not in ALLOWED_WS_OPS:
            errs.append(f"invalid_ws_op:{op_name!r}")
            continue
        valid_ops.append(o)
        spec = WORKSPACE_OP_SPECS[op_name]
        extra = set(o.keys()) - spec["allowed"]
        if extra:
            errs.append(f"ws_{op_name}_unexpected_keys:{sorted(extra)}")

        for req_key in sorted(spec["required"]):
            if req_key == "op":
                continue
            val = o.get(req_key)
            if req_key in ("steps", "secondaryRefs"):
                if not _is_nonempty_str_list(val):
                    errs.append(f"ws_{op_name}_invalid_{req_key}")
            elif not _is_nonempty_str(val):
                errs.append(f"ws_{op_name}_missing_{req_key}")

        if "priority" in o and o["priority"] is not None:
            if o["priority"] not in VALID_PRIORITIES:
                errs.append(f"ws_{op_name}_invalid_priority:{o['priority']!r}")
        if "durationMinutes" in o and o["durationMinutes"] is not None:
            dur = o["durationMinutes"]
            if not _is_strict_int(dur) or dur <= 0:
                errs.append(f"ws_{op_name}_invalid_durationMinutes:{dur!r}")
        if "isPinned" in o and o["isPinned"] is not None and not isinstance(o["isPinned"], bool):
            errs.append(f"ws_{op_name}_invalid_isPinned")
        for list_k in ("subtasks", "steps"):
            if list_k in o and o[list_k] is not None and not _is_nonempty_str_list(o[list_k]):
                errs.append(f"ws_{op_name}_invalid_{list_k}")
        if "colorHex" in o and isinstance(o["colorHex"], str):
            if o["colorHex"].upper() not in ALLOWED_HEXES:
                errs.append(f"ws_{op_name}_invalid_colorHex:{o['colorHex']}")
        if "scheduledStartISO" in o and o["scheduledStartISO"] is not None:
            if parse_tz_aware_iso(o["scheduledStartISO"]) is None:
                errs.append(f"ws_{op_name}_invalid_scheduledStartISO")

        if known_refs is not None:
            for ref_key in ("ref", "targetListRef"):
                rv = o.get(ref_key)
                if rv is not None and (not isinstance(rv, str) or rv not in known_refs):
                    errs.append(f"ungrounded_ws_ref:{ref_key}={rv}")
            if "secondaryRefs" in o and isinstance(o["secondaryRefs"], list):
                for sref in o["secondaryRefs"]:
                    if not isinstance(sref, str) or sref not in known_refs:
                        errs.append(f"ungrounded_ws_ref:secondaryRefs={sref}")

    return valid_ops, errs


def validate_action_plan_tasks_json(raw_value: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Strictly validate create_action_plan.tasksJSON (2-6 tasks, valid priority, 5..480m, 2-5 subtasks)."""
    tasks, errs = _decode_nested_json_list(raw_value, "tasksJSON")
    if errs:
        return [], errs

    if not (2 <= len(tasks) <= 6):
        errs.append(f"action_plan_task_count_out_of_range:{len(tasks)}")

    valid_tasks: list[dict[str, Any]] = []
    for idx, item in enumerate(tasks):
        if not isinstance(item, dict):
            errs.append(f"action_plan_task_{idx}_not_dict")
            continue
        valid_tasks.append(item)
        if not _is_nonempty_str(item.get("title")):
            errs.append(f"action_plan_task_{idx}_missing_title")
        if not _is_nonempty_str(item.get("emoji")):
            errs.append(f"action_plan_task_{idx}_missing_emoji")
        prio = item.get("priority")
        if prio not in VALID_PRIORITIES:
            errs.append(f"action_plan_task_{idx}_invalid_priority:{prio!r}")
        dur = item.get("durationMinutes")
        if not _is_strict_int(dur) or not (5 <= dur <= 480):
            errs.append(f"action_plan_task_{idx}_invalid_durationMinutes:{dur!r}")
        subtasks = item.get("subtasks")
        if not _is_nonempty_str_list(subtasks) or not (2 <= len(subtasks) <= 5):
            errs.append(f"action_plan_task_{idx}_invalid_subtasks")

    return valid_tasks, errs


def run_nested_json_fuzz_checks(seed: int = 20270101) -> list[str]:
    """Run adversarial fuzz mutations across calendar, workspace (all 13 ops), and action plan validators."""
    rng = random.Random(seed)
    failures: list[str] = []

    def _expect_reject(label: str, validator: Any, payload: Any, **kwargs: Any) -> None:
        try:
            _, errs = validator(payload, **kwargs)
        except Exception as exc:  # pragma: no cover - defensive guard
            failures.append(f"fuzz_exception:{label}:{type(exc).__name__}:{exc}")
            return
        if not errs:
            failures.append(f"fuzz_accepted_invalid:{label}")

    # 1. Malformed container-level inputs
    for label, raw in (
        ("dict_not_str", {"op": "delete_event", "ref": "EV1"}),
        ("bad_json", "[{broken"),
        ("empty_list", "[]"),
        ("double_encoded", json.dumps(json.dumps([{"op": "delete_event", "ref": "EV1"}]))),
        ("non_dict_elem", json.dumps(["not_a_dict"])),
    ):
        _expect_reject(f"cal:{label}", validate_calendar_operations_json, raw)
        _expect_reject(f"ws:{label}", validate_workspace_operations_json, raw)
        _expect_reject(f"plan:{label}", validate_action_plan_tasks_json, raw)

    # 2. All 4 calendar op mutations
    cal_bad_cases: list[tuple[str, dict[str, Any]]] = [
        ("unknown_op", {"op": "noop_event", "ref": "EV1"}),
        ("create_event_missing_title", {"op": "create_event", "startISO": "2026-03-10T10:00:00Z", "endISO": "2026-03-10T11:00:00Z"}),
        ("create_event_naive_start", {"op": "create_event", "title": "Meet", "startISO": "2026-03-10T10:00:00", "endISO": "2026-03-10T11:00:00Z"}),
        ("create_event_naive_end", {"op": "create_event", "title": "Meet", "startISO": "2026-03-10T10:00:00Z", "endISO": "2026-03-10T11:00:00"}),
        ("create_event_equal_times", {"op": "create_event", "title": "Meet", "startISO": "2026-03-10T10:00:00Z", "endISO": "2026-03-10T10:00:00Z"}),
        ("create_event_inverted_times", {"op": "create_event", "title": "Meet", "startISO": "2026-03-10T12:00:00-06:00", "endISO": "2026-03-10T11:00:00-06:00"}),
        ("create_event_bad_month", {"op": "create_event", "title": "Meet", "startISO": "2026-02-30T10:00:00Z", "endISO": "2026-03-01T11:00:00Z"}),
        ("create_event_extra_key", {"op": "create_event", "title": "Meet", "startISO": "2026-03-10T10:00:00Z", "endISO": "2026-03-10T11:00:00Z", "bogus": 1}),
        ("update_event_missing_ref", {"op": "update_event", "title": "Updated"}),
        ("update_event_inverted_times", {"op": "update_event", "ref": "EV1", "startISO": "2026-03-10T14:00:00Z", "endISO": "2026-03-10T13:00:00Z"}),
        ("update_event_naive_start", {"op": "update_event", "ref": "EV1", "startISO": "2026-03-10T14:00:00"}),
        ("delete_event_missing_ref", {"op": "delete_event", "ref": ""}),
        ("link_task_missing_eventRef", {"op": "link_task", "taskRef": "T1"}),
        ("link_task_missing_taskRef", {"op": "link_task", "eventRef": "EV1"}),
    ]
    for name, op_obj in cal_bad_cases:
        _expect_reject(f"cal:{name}", validate_calendar_operations_json, json.dumps([op_obj]))

    # 3. All 13 workspace op mutations
    ws_refs = {"L1", "T1", "T2"}
    ws_base: dict[str, dict[str, Any]] = {
        "create_list": {"op": "create_list", "name": "Home"},
        "update_list": {"op": "update_list", "ref": "L1", "isPinned": True},
        "delete_list": {"op": "delete_list", "ref": "L1"},
        "create_task": {"op": "create_task", "title": "Buy milk", "targetListRef": "L1"},
        "update_task": {"op": "update_task", "ref": "T1", "priority": "high"},
        "move_task": {"op": "move_task", "ref": "T1", "targetListRef": "L1"},
        "add_subtasks": {"op": "add_subtasks", "ref": "T1", "steps": ["Step 1"]},
        "complete_task": {"op": "complete_task", "ref": "T1"},
        "reopen_task": {"op": "reopen_task", "ref": "T1"},
        "merge_tasks": {"op": "merge_tasks", "ref": "T1", "secondaryRefs": ["T2"]},
        "delete_task": {"op": "delete_task", "ref": "T1"},
        "reorder_tasks": {"op": "reorder_tasks", "secondaryRefs": ["T2", "T1"]},
        "convert_to_routine": {"op": "convert_to_routine", "ref": "T1"},
    }
    for op_name, base in ws_base.items():
        # Drop each required field
        for req_k in WORKSPACE_OP_SPECS[op_name]["required"]:
            if req_k == "op":
                continue
            mut = copy.deepcopy(base)
            mut.pop(req_k, None)
            _expect_reject(f"ws:{op_name}:drop_{req_k}", validate_workspace_operations_json, json.dumps([mut]), ws_refs=ws_refs)
        # Inject unexpected key
        mut_extra = copy.deepcopy(base)
        mut_extra[f"unexpected_{rng.randint(1, 99)}"] = "bad"
        _expect_reject(f"ws:{op_name}:extra_key", validate_workspace_operations_json, json.dumps([mut_extra]), ws_refs=ws_refs)
        # Ungrounded ref/targetListRef/secondaryRefs
        for ref_k in ("ref", "targetListRef"):
            if ref_k in base:
                mut_ref = copy.deepcopy(base)
                mut_ref[ref_k] = "Z999"
                _expect_reject(f"ws:{op_name}:ungrounded_{ref_k}", validate_workspace_operations_json, json.dumps([mut_ref]), ws_refs=ws_refs)
        if "secondaryRefs" in base:
            mut_sref = copy.deepcopy(base)
            mut_sref["secondaryRefs"] = ["Z999"]
            _expect_reject(f"ws:{op_name}:ungrounded_secondaryRefs", validate_workspace_operations_json, json.dumps([mut_sref]), ws_refs=ws_refs)

    _expect_reject(
        "ws:create_task:bad_priority",
        validate_workspace_operations_json,
        json.dumps([{"op": "create_task", "title": "Task", "priority": "critical"}]),
        ws_refs=ws_refs,
    )
    _expect_reject(
        "ws:update_task:bool_duration",
        validate_workspace_operations_json,
        json.dumps([{"op": "update_task", "ref": "T1", "durationMinutes": True}]),
        ws_refs=ws_refs,
    )

    # 4. create_action_plan mutations
    base_task = {
        "title": "Plan step",
        "emoji": "📝",
        "priority": "medium",
        "durationMinutes": 30,
        "subtasks": ["Sub A", "Sub B"],
    }
    plan_bad_cases: list[tuple[str, Any]] = [
        ("too_few_tasks", [base_task]),
        ("too_many_tasks", [copy.deepcopy(base_task) for _ in range(7)]),
        ("bad_priority", [{**base_task, "priority": "urgent"}, base_task]),
        ("dur_too_small", [{**base_task, "durationMinutes": 4}, base_task]),
        ("dur_too_large", [{**base_task, "durationMinutes": 481}, base_task]),
        ("dur_bool", [{**base_task, "durationMinutes": False}, base_task]),
        ("too_few_subtasks", [{**base_task, "subtasks": ["Only one"]}, base_task]),
        ("too_many_subtasks", [{**base_task, "subtasks": ["1", "2", "3", "4", "5", "6"]}, base_task]),
        ("empty_subtask_item", [{**base_task, "subtasks": ["Valid", "   "]}, base_task]),
        ("missing_emoji", [{**base_task, "emoji": ""}, base_task]),
    ]
    for name, plan_obj in plan_bad_cases:
        _expect_reject(f"plan:{name}", validate_action_plan_tasks_json, json.dumps(plan_obj))

    return failures


def _extract_user_text(rec: dict[str, Any]) -> str:
    parts: list[str] = []
    for m in rec.get("messages", []):
        if m.get("role") == "user":
            c = m.get("content", "")
            if isinstance(c, list):
                parts.append(
                    " ".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
                )
            elif isinstance(c, str):
                parts.append(c)
    return " ".join(parts).strip()


def _extract_final_assistant(rec: dict[str, Any]) -> str:
    for m in reversed(rec.get("messages", [])):
        if m.get("role") == "assistant" and not m.get("tool_calls"):
            c = m.get("content", "")
            if isinstance(c, list):
                return " ".join(
                    p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text"
                ).strip()
            if isinstance(c, str):
                return c.strip()
    return ""


def _count_sentences_safe(text: str) -> int:
    if not text.strip():
        return 0
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", text)
    protected = re.sub(r"\b([ap])\.\s*m\.", r"\1<DOT>m<DOT>", protected, flags=re.I)
    return len([p for p in re.split(r"(?<=[.!?])\s+", protected.strip()) if p.strip()])


def _ngrams(text: str, n: int = 3) -> set[tuple[str, ...] | str]:
    toks = HYBRID_WORD_RE.findall(text.lower())
    if len(toks) < n:
        return set(toks)
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _tfidf_ngrams_1_2(text: str) -> Counter[str]:
    toks = TFIDF_TOKEN_RE.findall(text.lower())
    counts: Counter[str] = Counter(toks)
    for i in range(len(toks) - 1):
        counts[f"{toks[i]} {toks[i + 1]}"] += 1
    return counts


def _hybrid_feature_vec(text: str) -> dict[str, float]:
    norm_text = re.sub(r"\s+", " ", text.lower().strip())
    if not norm_text:
        return {}
    words = HYBRID_WORD_RE.findall(norm_text)
    feats: list[str] = []
    feats.extend(f"w:{w}" for w in words)
    feats.extend(f"w2:{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
    padded = f" {norm_text} "
    feats.extend(f"c4:{padded[i : i + 4]}" for i in range(max(0, len(padded) - 3)))
    counts = Counter(feats)
    norm = math.sqrt(sum(v * v for v in counts.values()))
    if norm == 0.0:
        return {}
    inv = 1.0 / norm
    return {k: v * inv for k, v in counts.items()}


def hybrid_similarity_proxy(text_a: str, text_b: str) -> float:
    """Offline char 4-gram + word (1,2)-gram cosine similarity proxy."""
    va = _hybrid_feature_vec(text_a)
    vb = _hybrid_feature_vec(text_b)
    if not va or not vb:
        return 0.0
    return sum(va[k] * vb[k] for k in va.keys() & vb.keys())


def check_canonical_read_order(msgs: list[dict[str, Any]]) -> list[str]:
    """Verify contiguous read-tool calls within each user turn follow CANONICAL_READ_RANK."""
    errs: list[str] = []
    block_reads: list[str] = []

    def _flush() -> None:
        if len(block_reads) >= 2:
            ranks = [CANONICAL_READ_RANK[t] for t in block_reads]
            if ranks != sorted(ranks):
                errs.append(f"non_canonical_read_order:{'->'.join(block_reads)}")
        block_reads.clear()

    for m in msgs[1:]:
        role = m.get("role")
        if role == "user":
            _flush()
        elif role == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc["function"]["name"]
                if fn in CANONICAL_READ_RANK:
                    block_reads.append(fn)
                else:
                    _flush()
        elif role == "assistant":
            _flush()
    _flush()
    return errs


def _validate_conversation_messages(
    msgs: list[dict[str, Any]],
    *,
    is_export: bool,
    check_read_order: bool,
    media_root: Path | None = None,
    require_system: bool = True,
) -> tuple[list[str], list[str]]:
    """Validate message sequence, tool calls, nested JSON, and tool responses.

    Returns (errors, referenced_images).
    """
    errs: list[str] = []
    if not isinstance(msgs, list) or not msgs:
        return ["missing_messages"], []

    start_idx = 0
    is_vision_batch = False
    sys_txt = ""
    if msgs[0].get("role") == "system":
        start_idx = 1
        sys_content = msgs[0].get("content", "")
        if isinstance(sys_content, list):
            sys_txt = " ".join(p.get("text", "") for p in sys_content if isinstance(p, dict))
        else:
            sys_txt = str(sys_content)

        is_vision_batch = "visual observations" in sys_txt.lower()
        if not is_vision_batch:
            m_date = SYS_DATE_RE.search(sys_txt)
            if not m_date:
                errs.append("missing_current_time_anchor")
            else:
                wd, date_str = m_date.group(1), m_date.group(2)
                try:
                    actual = WEEKDAYS_EN[datetime.strptime(date_str, "%B %d, %Y").weekday()]
                    if wd.lower() != actual.lower():
                        errs.append(f"wrong_weekday:{wd}!={actual}")
                except ValueError:
                    errs.append(f"unparseable_sys_date:{date_str}")
    elif require_system:
        return ["missing_system_prompt"], []

    seen_tools: list[str] = []
    turn_tools: list[str] = []
    pending_ids: list[str] = []
    ws_refs: set[str] = set()
    primary_cal_name: str | None = None
    omitted_cal_ref = False
    imgs: list[str] = []

    for m in msgs[start_idx:]:
        if not isinstance(m, dict):
            errs.append("message_not_dict")
            continue
        if isinstance(m.get("content"), list):
            for p in m["content"]:
                if isinstance(p, dict) and p.get("type") == "image" and p.get("image"):
                    imgs.append(p["image"])

        role = m.get("role")
        if role == "user":
            turn_tools.clear()
            if not is_export and "images" in m:
                errs.append("duplicate_images_key_inside_user_message")
        elif role == "assistant" and m.get("tool_calls"):
            if "content" in m and m["content"] not in (None, ""):
                errs.append("assistant_tool_call_has_content")
            for tc in m["tool_calls"]:
                pending_ids.append(tc.get("id", ""))
                fn = (tc.get("function") or {}).get("name", "")
                if fn not in TOOL_SPECS_BY_NAME:
                    errs.append(f"unknown_tool:{fn}")
                    continue
                raw_args = tc["function"].get("arguments")
                expected_type = str if is_export else dict
                if not isinstance(raw_args, expected_type):
                    errs.append(f"arg_type_mismatch:{fn}:{type(raw_args).__name__}")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception:
                    errs.append(f"invalid_json_args:{fn}")
                    continue
                if not isinstance(args, dict):
                    errs.append(f"args_not_dict:{fn}")
                    continue

                arg_keys = set(args.keys())
                missing = TOOL_REQUIRED_ARGS[fn] - arg_keys
                if missing:
                    errs.append(f"missing_tool_args:{fn}:{sorted(missing)}")
                extra = arg_keys - TOOL_ALLOWED_ARGS[fn]
                if extra:
                    errs.append(f"unexpected_tool_args:{fn}:{sorted(extra)}")

                color = args.get("colorHex")
                if isinstance(color, str) and color.upper() not in ALLOWED_HEXES:
                    errs.append(f"invalid_colorHex:{color}")

                if fn == "create_task" and args.get("scheduledStartISO"):
                    if parse_tz_aware_iso(args["scheduledStartISO"]) is None:
                        errs.append("create_task_invalid_scheduledStartISO")
                    if not {"list_today_tasks", "list_calendar_events"}.issubset(seen_tools):
                        errs.append("policy_violation:create_task_fixed_time_without_checks")

                if fn == "list_calendar_events" and "provider" in args and args["provider"] is not None:
                    if args["provider"] not in CALENDAR_PROVIDERS:
                        errs.append(f"invalid_calendar_provider:{args['provider']!r}")

                if fn == "create_action_plan" and "tasksJSON" in args:
                    _, plan_errs = validate_action_plan_tasks_json(args["tasksJSON"])
                    errs.extend(plan_errs)

                if fn == "propose_calendar_changes" and "operations_json" in args:
                    cal_ops, cal_errs = validate_calendar_operations_json(args["operations_json"])
                    errs.extend(cal_errs)
                    if any(o.get("op") == "create_event" for o in cal_ops):
                        if not {"list_today_tasks", "list_calendar_events"}.issubset(seen_tools):
                            errs.append("policy_violation:create_event_without_dual_checks")
                        if any(o.get("op") == "create_event" and not o.get("calendarRef") for o in cal_ops):
                            omitted_cal_ref = True

                if fn == "propose_workspace_changes" and "operations_json" in args:
                    _, ws_errs = validate_workspace_operations_json(args["operations_json"], ws_refs=ws_refs)
                    errs.extend(ws_errs)

                if fn == "add_subtasks_to_task" and "propose_workspace_changes" in turn_tools:
                    errs.append("policy_violation:mixed_proposal_and_direct_mutation")

                seen_tools.append(fn)
                turn_tools.append(fn)

        elif role == "tool":
            tid = m.get("tool_call_id", "")
            if tid in pending_ids:
                pending_ids.remove(tid)
            else:
                errs.append(f"unmatched_tool_call_id:{tid}")
            tname = m.get("name", "")
            raw_tc = m.get("content", "{}")
            if isinstance(raw_tc, list):
                raw_tc = " ".join(p.get("text", "") for p in raw_tc if isinstance(p, dict) and p.get("type") == "text")
            try:
                resp = json.loads(raw_tc)
            except Exception:
                errs.append(f"invalid_tool_resp_json:{tname}")
                continue
            if isinstance(resp, dict):
                keys = frozenset(resp.keys())
                if keys != frozenset({"error"}) and tname in CANONICAL_TOOL_RESPONSES:
                    if keys not in CANONICAL_TOOL_RESPONSES[tname]:
                        errs.append(f"non_canonical_tool_resp:{tname}:{sorted(keys)}")
                if tname in CANONICAL_TASK_ITEM_SCHEMAS and keys != frozenset({"error"}):
                    allowed_item_schemas = CANONICAL_TASK_ITEM_SCHEMAS[tname]
                    for item in resp.get("tasks", []):
                        if isinstance(item, dict) and frozenset(item.keys()) not in allowed_item_schemas:
                            errs.append(f"non_canonical_task_item:{tname}:{sorted(item.keys())}")
                if tname == "get_workspace_snapshot":
                    for item in resp.get("lists", []) + resp.get("tasks", []):
                        if isinstance(item, dict):
                            if "ref" in item:
                                ws_refs.add(item["ref"])
                            elif "id" in item:
                                errs.append("snapshot_uses_id_instead_of_ref")
                if tname == "list_calendar_events":
                    for c in resp.get("calendars", []):
                        if isinstance(c, dict) and c.get("isPrimary") and c.get("writable"):
                            primary_cal_name = c.get("name")
                            break

    if pending_ids:
        errs.append(f"unanswered_tool_calls:{pending_ids}")

    if check_read_order or "READ ORDER:" in sys_txt:
        errs.extend(check_canonical_read_order(msgs if start_idx == 1 else [{"role": "system", "content": ""}] + msgs))

    if not is_vision_batch:
        final_asst = _extract_final_assistant({"messages": msgs})
        if omitted_cal_ref and primary_cal_name and primary_cal_name.lower() not in final_asst.lower():
            errs.append(f"policy_violation:omitted_calRef_missing_primary_name:{primary_cal_name}")
        if _count_sentences_safe(final_asst) > 3:
            errs.append("policy_violation:reply_gt_3_sentences")

    if media_root:
        for rel_img in set(imgs):
            if not (media_root / rel_img).exists():
                errs.append(f"missing_image:{rel_img}")

    return errs, imgs


def check_v1_record(
    raw: dict[str, Any],
    *,
    is_export: bool = False,
    media_root: Path | None = None,
    max_tokens: int = 3584,
    check_read_order: bool = False,
) -> list[str]:
    """Validate a single staged or exported Livii v1 SFT record."""
    errs: list[str] = []
    rec = raw if is_export else raw.get("record", raw)

    if not is_export:
        if raw.get("target_split") not in ALLOWED_SPLITS:
            errs.append(f"bad_target_split:{raw.get('target_split')}")
        if raw.get("language") not in ALLOWED_LANGS:
            errs.append(f"bad_language:{raw.get('language')}")
    else:
        for forbidden_meta in _STRIPPED_EXPORT_KEYS:
            if forbidden_meta in raw:
                errs.append(f"unstripped_export_key:{forbidden_meta}")

    blob = json.dumps(rec, ensure_ascii=False)
    if "\ufffd" in blob or "\x00" in blob:
        errs.append("corrupt_unicode_or_nul")
    if FORBIDDEN_RE.search(blob):
        errs.append("forbidden_brand_or_think_leak")

    if "tools" in rec and rec["tools"] is not None:
        tools = rec["tools"]
        if not isinstance(tools, list):
            errs.append("tools_not_list")
        else:
            for idx, entry in enumerate(tools):
                if not isinstance(entry, dict) or entry.get("type") != "function":
                    errs.append(f"invalid_tool_entry:{idx}")
                    continue
                if "returns" in entry:
                    errs.append(f"tool_entry_has_returns:{idx}")
                tname = (entry.get("function") or {}).get("name")
                if tname not in TOOL_SPECS_BY_NAME:
                    errs.append(f"unknown_tool_spec:{tname!r}")

    msgs = rec.get("messages", [])
    msg_errs, msg_imgs = _validate_conversation_messages(
        msgs,
        is_export=is_export,
        check_read_order=check_read_order,
        media_root=media_root,
        require_system=True,
    )
    errs.extend(msg_errs)

    imgs = list(rec.get("images", [])) + msg_imgs
    if media_root:
        for rel_img in set(rec.get("images", [])):
            if not (media_root / rel_img).exists():
                errs.append(f"missing_image:{rel_img}")

    est_tokens = len(blob) / 3.8 + 512 * len(set(imgs))
    if est_tokens > max_tokens:
        errs.append(f"token_budget_exceeded:{int(est_tokens)}")

    return errs


def _normalize_dpo_side(prompt: Any, side: Any) -> list[dict[str, Any]]:
    if isinstance(prompt, list):
        prefix = [copy.deepcopy(m) for m in prompt if isinstance(m, dict)]
    elif isinstance(prompt, str):
        prefix = [{"role": "user", "content": prompt}]
    else:
        prefix = []

    if isinstance(side, list):
        body = [copy.deepcopy(m) for m in side if isinstance(m, dict)]
        if body and body[0].get("role") == "system":
            return body
        return prefix + body
    if isinstance(side, str):
        return prefix + [{"role": "assistant", "content": side}]
    return []


def extract_dpo_prompt_text(raw: dict[str, Any]) -> str:
    """Extract normalized prompt/user text from a DPO pair record."""
    prompt = raw.get("prompt")
    if isinstance(prompt, str):
        return prompt.strip()
    if isinstance(prompt, list):
        return _extract_user_text({"messages": prompt})
    chosen = raw.get("chosen")
    if isinstance(chosen, list):
        return _extract_user_text({"messages": chosen})
    return ""


def check_dpo_pair_record(
    raw: dict[str, Any],
    *,
    is_export: bool = False,
    check_read_order: bool = False,
) -> list[str]:
    """Validate a DPO preference pair JSONL record (prompt, chosen, rejected)."""
    errs: list[str] = []
    if not isinstance(raw, dict):
        return ["dpo_record_not_dict"]

    if "chosen" not in raw or "rejected" not in raw:
        return ["dpo_missing_chosen_or_rejected"]

    chosen = raw["chosen"]
    rejected = raw["rejected"]
    prompt = raw.get("prompt")

    if not chosen or not rejected:
        errs.append("dpo_empty_chosen_or_rejected")

    chosen_blob = json.dumps(chosen, ensure_ascii=False, sort_keys=True)
    rejected_blob = json.dumps(rejected, ensure_ascii=False, sort_keys=True)
    if chosen_blob == rejected_blob:
        errs.append("dpo_chosen_equals_rejected")

    full_blob = json.dumps(raw, ensure_ascii=False)
    if "\ufffd" in full_blob or "\x00" in full_blob:
        errs.append("corrupt_unicode_or_nul")

    prompt_and_chosen_blob = json.dumps({"prompt": prompt, "chosen": chosen}, ensure_ascii=False)
    if FORBIDDEN_RE.search(prompt_and_chosen_blob):
        errs.append("dpo_chosen_forbidden_brand_or_think_leak")

    chosen_msgs = _normalize_dpo_side(prompt, chosen)
    if not chosen_msgs:
        errs.append("dpo_invalid_chosen_shape")
    else:
        has_sys = chosen_msgs[0].get("role") == "system"
        c_errs, _ = _validate_conversation_messages(
            chosen_msgs,
            is_export=is_export,
            check_read_order=check_read_order,
            require_system=has_sys,
        )
        errs.extend(f"dpo_chosen:{e}" for e in c_errs)

    rejected_msgs = _normalize_dpo_side(prompt, rejected)
    if not rejected_msgs:
        errs.append("dpo_invalid_rejected_shape")
    else:
        for m in rejected_msgs:
            if m.get("role") not in ("system", "user", "assistant", "tool"):
                errs.append(f"dpo_rejected:invalid_role:{m.get('role')!r}")

    return errs


def _template_skeleton(text: str) -> str:
    s = text.lower().strip()
    s = re.sub(r"\d{4}-\d{2}-\d{2}t\d{2}:\d{2}(?::\d{2})?(?:z|[+-]\d{2}:\d{2})?", "<iso>", s)
    s = re.sub(r"\b(?:new_)?(?:l|t|c|ev)\d+\b", "<ref>", s)
    s = re.sub(r"\d+", "<n>", s)
    s = re.sub(r"\s+", " ", s)
    return s


def compute_lexical_diversity(
    records: list[dict[str, Any]],
    *,
    opener_max_share: float = DEFAULT_OPENER_MAX_SHARE,
    min_distinct_1: float = DEFAULT_MIN_DISTINCT_1,
    min_distinct_2: float = DEFAULT_MIN_DISTINCT_2,
    max_template_cluster_share: float = DEFAULT_MAX_TEMPLATE_CLUSTER_SHARE,
    min_opener_cap: int = 1,
) -> dict[str, Any]:
    """Compute user/assistant 4-gram opener caps, distinct-1/2, and template-cluster concentration."""
    user_openers: Counter[str] = Counter()
    asst_openers: Counter[str] = Counter()
    cluster_counts: Counter[str] = Counter()
    user_toks: list[str] = []
    asst_toks: list[str] = []
    user_bigrams: list[tuple[str, str]] = []
    asst_bigrams: list[tuple[str, str]] = []

    for item in records:
        rec = item.get("record", item)
        ut = _extract_user_text(rec)
        fa = _extract_final_assistant(rec)

        ut_words = WORD_TOKEN_RE.findall(ut.lower())
        if len(ut_words) >= 4:
            user_openers[" ".join(ut_words[:4])] += 1
        user_toks.extend(ut_words)
        user_bigrams.extend((ut_words[i], ut_words[i + 1]) for i in range(len(ut_words) - 1))

        fa_words = WORD_TOKEN_RE.findall(fa.lower())
        if len(fa_words) >= 4:
            asst_openers[" ".join(fa_words[:4])] += 1
        asst_toks.extend(fa_words)
        asst_bigrams.extend((fa_words[i], fa_words[i + 1]) for i in range(len(fa_words) - 1))

        if ut and not ut.startswith("Batch "):
            cluster_counts[_template_skeleton(ut)] += 1

    def _distinct(tokens: list[Any]) -> float:
        return (len(set(tokens)) / len(tokens)) if tokens else 1.0

    user_d1 = _distinct(user_toks)
    user_d2 = _distinct(user_bigrams)
    asst_d1 = _distinct(asst_toks)
    asst_d2 = _distinct(asst_bigrams)
    comb_toks = user_toks + asst_toks
    comb_bg = user_bigrams + asst_bigrams
    comb_d1 = _distinct(comb_toks)
    comb_d2 = _distinct(comb_bg)

    n_user_op = sum(user_openers.values())
    n_asst_op = sum(asst_openers.values())
    n_clusters = sum(cluster_counts.values())

    top_user_op, top_user_cnt = user_openers.most_common(1)[0] if user_openers else ("", 0)
    top_asst_op, top_asst_cnt = asst_openers.most_common(1)[0] if asst_openers else ("", 0)
    top_cluster, top_cluster_cnt = cluster_counts.most_common(1)[0] if cluster_counts else ("", 0)

    user_op_share = (top_user_cnt / n_user_op) if n_user_op else 0.0
    asst_op_share = (top_asst_cnt / n_asst_op) if n_asst_op else 0.0
    cluster_share = (top_cluster_cnt / n_clusters) if n_clusters else 0.0

    errors: list[str] = []
    if n_user_op >= 2:
        allowed_u = max(min_opener_cap, math.floor(n_user_op * opener_max_share))
        if top_user_cnt > allowed_u:
            errors.append(
                f"user_opener_cap_exceeded:{top_user_op!r}({top_user_cnt}/{n_user_op}={user_op_share:.3%}>{opener_max_share:.1%})"
            )
    if n_asst_op >= 2:
        allowed_a = max(min_opener_cap, math.floor(n_asst_op * opener_max_share))
        if top_asst_cnt > allowed_a:
            errors.append(
                f"assistant_opener_cap_exceeded:{top_asst_op!r}({top_asst_cnt}/{n_asst_op}={asst_op_share:.3%}>{opener_max_share:.1%})"
            )
    if n_clusters >= 2:
        allowed_c = max(1, math.floor(n_clusters * max_template_cluster_share))
        if top_cluster_cnt > allowed_c:
            errors.append(
                f"template_cluster_concentration_exceeded:{top_cluster_cnt}/{n_clusters}={cluster_share:.3%}>{max_template_cluster_share:.1%}"
            )
    if len(user_toks) >= 20 and user_d1 < min_distinct_1:
        errors.append(f"low_user_distinct_1:{user_d1:.4f}<{min_distinct_1}")
    if len(user_bigrams) >= 20 and user_d2 < min_distinct_2:
        errors.append(f"low_user_distinct_2:{user_d2:.4f}<{min_distinct_2}")
    if len(asst_toks) >= 20 and asst_d1 < min_distinct_1:
        errors.append(f"low_assistant_distinct_1:{asst_d1:.4f}<{min_distinct_1}")
    if len(asst_bigrams) >= 20 and asst_d2 < min_distinct_2:
        errors.append(f"low_assistant_distinct_2:{asst_d2:.4f}<{min_distinct_2}")

    return {
        "train_records": len(records),
        "user_opener_max_share": round(user_op_share, 4),
        "top_user_opener": top_user_op,
        "top_user_opener_count": top_user_cnt,
        "assistant_opener_max_share": round(asst_op_share, 4),
        "top_assistant_opener": top_asst_op,
        "top_assistant_opener_count": top_asst_cnt,
        "user_distinct_1": round(user_d1, 4),
        "user_distinct_2": round(user_d2, 4),
        "assistant_distinct_1": round(asst_d1, 4),
        "assistant_distinct_2": round(asst_d2, 4),
        "combined_distinct_1": round(comb_d1, 4),
        "combined_distinct_2": round(comb_d2, 4),
        "max_template_cluster_share": round(cluster_share, 4),
        "top_template_cluster": top_cluster,
        "top_template_cluster_count": top_cluster_cnt,
        "errors": errors,
    }


def _find_tfidf_semantic_leaks(
    split_records: list[tuple[str, str, int, str, set[Any]]],
    threshold: float = DEFAULT_TFIDF_THRESHOLD,
) -> list[tuple[str, int, list[str]]]:
    """Check TF-IDF (ngram_range=(1,2)) cosine similarity across different splits."""
    docs: list[tuple[str, str, int, Counter[str]]] = []
    df: Counter[str] = Counter()
    for sp, fp, ln, ut, _ in split_records:
        if not ut or ut.startswith("Batch "):
            continue
        tf = _tfidf_ngrams_1_2(ut)
        if not tf:
            continue
        docs.append((sp, fp, ln, tf))
        for term in tf:
            df[term] += 1

    n_docs = len(docs)
    if n_docs < 2:
        return []

    idf = {term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0 for term, freq in df.items()}

    doc_meta: list[tuple[str, str, int]] = []
    postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
    vecs: list[dict[str, float]] = []

    for sp, fp, ln, tf in docs:
        weights = {term: cnt * idf[term] for term, cnt in tf.items()}
        norm = math.sqrt(sum(w * w for w in weights.values()))
        if norm == 0.0:
            continue
        idx = len(doc_meta)
        doc_meta.append((sp, fp, ln))
        vec = {term: w / norm for term, w in weights.items()}
        vecs.append(vec)
        for term, val in vec.items():
            postings[term].append((idx, val))

    leaks: list[tuple[str, int, list[str]]] = []
    for i, (sp_i, fp_i, ln_i) in enumerate(doc_meta):
        if sp_i == "train":
            continue
        scores: dict[int, float] = defaultdict(float)
        for term, val in vecs[i].items():
            for j, j_val in postings[term]:
                if doc_meta[j][0] != sp_i:
                    scores[j] += val * j_val
        if not scores:
            continue
        best_j, best_sim = max(scores.items(), key=lambda kv: kv[1])
        if best_sim >= threshold:
            sp_j, fp_j, ln_j = doc_meta[best_j]
            leaks.append((fp_i, ln_i, [f"semantic_tfidf_leak:cos={best_sim:.3f}:{fp_j}:{ln_j}({sp_j})"]))
    return leaks


def check_cross_split_leakage(
    split_records: list[tuple[str, str, int, str, set[Any]]],
    *,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    tfidf_threshold: float = DEFAULT_TFIDF_THRESHOLD,
    hybrid_threshold: float = DEFAULT_HYBRID_THRESHOLD,
) -> list[tuple[str, int, list[str]]]:
    """Detect exact duplicates, 3-gram Jaccard, TF-IDF cosine, and hybrid proxy leaks."""
    failures: list[tuple[str, int, list[str]]] = []
    seen_exact: dict[str, tuple[str, str, int]] = {}
    hybrid_vecs = [
        _hybrid_feature_vec(ut) if (ut and not ut.startswith("Batch ")) else {}
        for _, _, _, ut, _ in split_records
    ]

    for i, (sp1, f1, l1, ut1, ng1) in enumerate(split_records):
        norm = re.sub(r"\s+", " ", ut1.lower().strip())
        if norm and not norm.startswith("batch "):
            if norm in seen_exact:
                sp0, f0, l0 = seen_exact[norm]
                failures.append((f1, l1, [f"exact_user_duplicate_with:{f0}:{l0}({sp0})"]))
            else:
                seen_exact[norm] = (sp1, f1, l1)

        v1 = hybrid_vecs[i]
        for j in range(i + 1, len(split_records)):
            sp2, f2, l2, ut2, ng2 = split_records[j]
            if sp1 == sp2 or ut1.startswith("Batch ") or ut2.startswith("Batch "):
                continue
            j_sim = _jaccard(ng1, ng2)
            if j_sim >= jaccard_threshold:
                failures.append((f1, l1, [f"cross_split_jaccard_leak:sim={j_sim:.3f}:{f2}:{l2}"]))
            v2 = hybrid_vecs[j]
            if v1 and v2:
                h_sim = sum(v1[k] * v2[k] for k in v1.keys() & v2.keys())
                if h_sim >= hybrid_threshold:
                    failures.append((f1, l1, [f"cross_split_hybrid_leak:sim={h_sim:.3f}:{f2}:{l2}"]))

    failures.extend(_find_tfidf_semantic_leaks(split_records, threshold=tfidf_threshold))
    return failures


def verify_pyarrow(path: Path) -> str | None:
    """Validate that PyArrow JSON reader accepts a JSONL file as a homogeneous schema."""
    try:
        import pyarrow.json as paj  # type: ignore[import-not-found]

        paj.read_json(path)
        return None
    except Exception as exc:
        return str(exc)


def _expand_jsonl_paths(raw_paths: list[str] | list[Path]) -> list[Path]:
    files: list[Path] = []
    for raw_p in raw_paths:
        p = Path(raw_p)
        if p.is_dir():
            files.extend(sorted(p.rglob("*.jsonl")))
        else:
            files.append(p)
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Strict Livii v1 QA gate.")
    parser.add_argument("paths", nargs="*", help="JSONL files or directories to validate.")
    parser.add_argument("--exports", action="store_true", help="Validate as MLX exports (str args, PyArrow check).")
    parser.add_argument("--dpo-pairs", nargs="+", default=None, help="DPO pair JSONL files or directories.")
    parser.add_argument("--media-root", type=Path, default=None, help="Root directory for resolving image paths.")
    parser.add_argument("--check-leakage", action="store_true", help="Run cross-split exact + Jaccard + TF-IDF + hybrid checks.")
    parser.add_argument("--check-read-order", action="store_true", help="Enforce v1 canonical multi-read ordering on all rows.")
    parser.add_argument("--fuzz", action="store_true", help="Run built-in nested-JSON adversarial fuzz checks.")
    parser.add_argument("--skip-diversity", action="store_true", help="Skip train lexical diversity & opener cap checks.")
    parser.add_argument("--jaccard-threshold", type=float, default=DEFAULT_JACCARD_THRESHOLD)
    parser.add_argument("--tfidf-threshold", type=float, default=DEFAULT_TFIDF_THRESHOLD)
    parser.add_argument("--hybrid-threshold", type=float, default=DEFAULT_HYBRID_THRESHOLD)
    parser.add_argument("--opener-max-share", type=float, default=DEFAULT_OPENER_MAX_SHARE)
    parser.add_argument("--min-distinct-1", type=float, default=DEFAULT_MIN_DISTINCT_1)
    parser.add_argument("--min-distinct-2", type=float, default=DEFAULT_MIN_DISTINCT_2)
    parser.add_argument("--max-template-cluster-share", type=float, default=DEFAULT_MAX_TEMPLATE_CLUSTER_SHARE)
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON QA summary.")
    args = parser.parse_args(argv)

    if not args.paths and not args.dpo_pairs and not args.fuzz:
        parser.error("Provide at least one path, --dpo-pairs, or --fuzz.")

    failures: list[tuple[str, int, list[str]]] = []
    split_records: list[tuple[str, str, int, str, set[Any]]] = []
    split_objects: dict[str, list[dict[str, Any]]] = {"train": [], "valid": [], "test_ood": []}
    total_rows = 0
    total_dpo_rows = 0

    if args.fuzz:
        fuzz_fails = run_nested_json_fuzz_checks()
        if fuzz_fails:
            failures.append(("<fuzz>", 0, fuzz_fails))

    files = _expand_jsonl_paths(args.paths)
    for fp in files:
        if args.exports:
            pa_err = verify_pyarrow(fp)
            if pa_err:
                failures.append((str(fp), 0, [f"pyarrow_schema_error:{pa_err}"]))

        mroot = args.media_root or fp.parent
        for ln, line in enumerate(fp.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            total_rows += 1
            obj = json.loads(line)
            errs = check_v1_record(
                obj,
                is_export=args.exports,
                media_root=mroot,
                check_read_order=args.check_read_order,
            )
            if errs:
                failures.append((str(fp), ln, errs))

            rec = obj if args.exports else obj.get("record", obj)
            split = (
                ("valid" if "valid" in fp.name else ("test_ood" if "test" in fp.name else "train"))
                if args.exports
                else obj.get("target_split", "train")
            )
            ut = _extract_user_text(rec)
            split_records.append((split, str(fp), ln, ut, _ngrams(ut, 3)))
            if split in split_objects:
                split_objects[split].append(obj)

    dpo_files = _expand_jsonl_paths(args.dpo_pairs or [])
    for fp in dpo_files:
        if args.exports:
            pa_err = verify_pyarrow(fp)
            if pa_err:
                failures.append((str(fp), 0, [f"dpo_pyarrow_schema_error:{pa_err}"]))
        dpo_split = (
            "valid"
            if "valid" in fp.name.lower()
            else ("test_ood" if ("test" in fp.name.lower() or "ood" in fp.name.lower()) else "train")
        )
        for ln, line in enumerate(fp.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            total_dpo_rows += 1
            obj = json.loads(line)
            errs = check_dpo_pair_record(
                obj,
                is_export=args.exports,
                check_read_order=args.check_read_order,
            )
            if errs:
                failures.append((str(fp), ln, errs))
            ut = extract_dpo_prompt_text(obj)
            if ut:
                split_records.append((dpo_split, str(fp), ln, ut, _ngrams(ut, 3)))

    diversity_report: dict[str, Any] = {}
    if not args.skip_diversity:
        if split_objects["train"]:
            diversity_report = compute_lexical_diversity(
                split_objects["train"],
                opener_max_share=args.opener_max_share,
                min_distinct_1=args.min_distinct_1,
                min_distinct_2=args.min_distinct_2,
                max_template_cluster_share=args.max_template_cluster_share,
                min_opener_cap=1,
            )
            if diversity_report["errors"]:
                failures.append(("<diversity:train>", 0, diversity_report["errors"]))
        for sp in ("valid", "test_ood"):
            if split_objects[sp]:
                sp_div = compute_lexical_diversity(
                    split_objects[sp],
                    opener_max_share=args.opener_max_share,
                    min_distinct_1=args.min_distinct_1,
                    min_distinct_2=args.min_distinct_2,
                    max_template_cluster_share=args.max_template_cluster_share,
                    min_opener_cap=2,
                )
                opener_errs = [
                    e
                    for e in sp_div["errors"]
                    if e.startswith("user_opener_cap_exceeded:")
                    or e.startswith("assistant_opener_cap_exceeded:")
                ]
                if opener_errs:
                    failures.append((f"<diversity:{sp}>", 0, opener_errs))

    if args.check_leakage:
        failures.extend(
            check_cross_split_leakage(
                split_records,
                jaccard_threshold=args.jaccard_threshold,
                tfidf_threshold=args.tfidf_threshold,
                hybrid_threshold=args.hybrid_threshold,
            )
        )

    print(
        f"v1 QA Gate checked {total_rows} SFT row(s) + {total_dpo_rows} DPO row(s) "
        f"across {len(files) + len(dpo_files)} file(s): {len(failures)} failure(s)."
    )
    if diversity_report:
        print(
            "  Diversity (train): "
            f"user_opener_max={diversity_report['user_opener_max_share']:.2%}, "
            f"asst_opener_max={diversity_report['assistant_opener_max_share']:.2%}, "
            f"d1={diversity_report['combined_distinct_1']:.4f}, "
            f"d2={diversity_report['combined_distinct_2']:.4f}, "
            f"cluster_max={diversity_report['max_template_cluster_share']:.2%}"
        )
    for f, ln, errs in failures[:30]:
        print(f"  FAIL {f}:{ln} -> {errs}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "rows_checked": total_rows,
                    "dpo_rows_checked": total_dpo_rows,
                    "failures_count": len(failures),
                    "diversity": diversity_report,
                    "failures": [{"file": f, "line": ln, "errors": errs} for f, ln, errs in failures[:100]],
                    "passed": len(failures) == 0,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
