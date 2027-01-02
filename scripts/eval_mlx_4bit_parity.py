#!/usr/bin/env python3
"""Evaluate a newly converted 4-bit MLX checkpoint in greedy decoding on OOD text eval
and enforce parity against BF16 benchmark thresholds (Livii v1).

Hard regression gates (fails with exit code 1 if any drop exceeds threshold):
  - XML schema validity          : drop > 1.5 percentage points (pp)
  - Exact first tool match       : drop > 2.0 percentage points (pp)
  - operations_json / tasksJSON  : drop > 2.5 percentage points (pp)
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import os
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

_SCRIPT_DIR = Path(__file__).resolve().parent


def _import_contracts_v1() -> Any | None:
    """Import contracts_v1 if available, falling back gracefully when not merged."""
    try:
        import contracts_v1  # type: ignore[import-not-found]

        return contracts_v1
    except ImportError:
        if str(_SCRIPT_DIR) not in sys.path:
            sys.path.insert(0, str(_SCRIPT_DIR))
        try:
            import contracts_v1  # type: ignore[import-not-found]

            return contracts_v1
        except ImportError:
            return None


_CONTRACTS_V1 = _import_contracts_v1()

_DEFAULT_ALLOWED_TOOLS: frozenset[str] = frozenset(
    {
        "get_workspace_snapshot",
        "propose_workspace_changes",
        "create_task",
        "add_subtasks_to_task",
        "list_today_tasks",
        "create_action_plan",
        "list_calendar_events",
        "propose_calendar_changes",
        "get_weather",
    }
)

_DEFAULT_WORKSPACE_OPS: dict[str, dict[str, frozenset[str]]] = {
    "create_list": {
        "required": frozenset({"op", "name"}),
        "allowed": frozenset({"op", "name", "title", "tempId", "emoji", "category", "details", "colorHex", "isPinned"}),
    },
    "update_list": {
        "required": frozenset({"op", "ref"}),
        "allowed": frozenset({"op", "ref", "name", "title", "emoji", "details", "category", "colorHex", "isPinned"}),
    },
    "delete_list": {
        "required": frozenset({"op", "ref"}),
        "allowed": frozenset({"op", "ref", "targetListRef"}),
    },
    "create_task": {
        "required": frozenset({"op", "title"}),
        "allowed": frozenset(
            {
                "op",
                "title",
                "targetListRef",
                "priority",
                "durationMinutes",
                "subtasks",
                "steps",
                "emoji",
                "colorHex",
                "category",
                "section",
                "scheduledStartISO",
            }
        ),
    },
    "update_task": {
        "required": frozenset({"op", "ref"}),
        "allowed": frozenset(
            {
                "op",
                "ref",
                "title",
                "emoji",
                "colorHex",
                "durationMinutes",
                "priority",
                "category",
                "scheduledStartISO",
                "section",
            }
        ),
    },
    "move_task": {
        "required": frozenset({"op", "ref", "targetListRef"}),
        "allowed": frozenset({"op", "ref", "targetListRef"}),
    },
    "add_subtasks": {
        "required": frozenset({"op", "ref", "steps"}),
        "allowed": frozenset({"op", "ref", "steps", "subtasks"}),
    },
    "complete_task": {
        "required": frozenset({"op", "ref"}),
        "allowed": frozenset({"op", "ref"}),
    },
    "reopen_task": {
        "required": frozenset({"op", "ref"}),
        "allowed": frozenset({"op", "ref"}),
    },
    "merge_tasks": {
        "required": frozenset({"op", "ref", "secondaryRefs"}),
        "allowed": frozenset({"op", "ref", "secondaryRefs", "title"}),
    },
    "delete_task": {
        "required": frozenset({"op", "ref"}),
        "allowed": frozenset({"op", "ref"}),
    },
    "reorder_tasks": {
        "required": frozenset({"op", "secondaryRefs"}),
        "allowed": frozenset({"op", "secondaryRefs"}),
    },
    "convert_to_routine": {
        "required": frozenset({"op", "ref"}),
        "allowed": frozenset({"op", "ref", "title", "steps", "subtasks", "emoji", "details"}),
    },
}

_DEFAULT_CALENDAR_OPS: dict[str, dict[str, frozenset[str]]] = {
    "create_event": {
        "required": frozenset({"op", "title", "startISO", "endISO"}),
        "allowed": frozenset(
            {"op", "title", "startISO", "endISO", "calendarRef", "isAllDay", "location", "notes", "recurrence"}
        ),
    },
    "update_event": {
        "required": frozenset({"op", "ref"}),
        "allowed": frozenset(
            {"op", "ref", "title", "startISO", "endISO", "calendarRef", "isAllDay", "location", "notes", "recurrence"}
        ),
    },
    "delete_event": {
        "required": frozenset({"op", "ref"}),
        "allowed": frozenset({"op", "ref"}),
    },
    "link_task": {
        "required": frozenset({"op", "taskRef", "eventRef"}),
        "allowed": frozenset({"op", "taskRef", "eventRef", "calendarRef"}),
    },
}

_DEFAULT_VALID_PRIORITIES: frozenset[str] = frozenset({"high", "medium", "low"})
_DEFAULT_TASK_REQUIRED_KEYS: frozenset[str] = frozenset(
    {"title", "emoji", "priority", "durationMinutes", "subtasks"}
)


def _normalize_ops_contract(
    raw_ops: Any, fallback: dict[str, dict[str, frozenset[str]]]
) -> dict[str, dict[str, frozenset[str]]]:
    if not isinstance(raw_ops, dict) or not raw_ops:
        return fallback
    out: dict[str, dict[str, frozenset[str]]] = {}
    for op_name, spec in raw_ops.items():
        if isinstance(spec, dict) and "required" in spec:
            req = frozenset(spec["required"])
            allowed = frozenset(spec.get("allowed", req))
            out[str(op_name)] = {"required": req, "allowed": allowed}
        elif isinstance(spec, (set, frozenset, list, tuple)):
            req = frozenset(spec)
            out[str(op_name)] = {"required": req, "allowed": req}
    return out or fallback


def resolve_contracts(contracts_mod: Any | None = None) -> dict[str, Any]:
    """Extract Livii v1 contracts from contracts_v1 with standalone fallbacks."""
    mod = contracts_mod if contracts_mod is not None else _CONTRACTS_V1

    allowed_tools = _DEFAULT_ALLOWED_TOOLS
    if mod is not None:
        specs = getattr(mod, "TOOL_SPECS_V1", None) or getattr(mod, "TOOL_SPECS", None)
        if isinstance(specs, list) and specs:
            names = {
                s["function"]["name"]
                for s in specs
                if isinstance(s, dict) and isinstance(s.get("function"), dict) and s["function"].get("name")
            }
            if names:
                allowed_tools = frozenset(names)
        else:
            raw_tools = getattr(mod, "ALLOWED_TOOLS", None)
            if isinstance(raw_tools, (set, frozenset, list, tuple)) and raw_tools:
                allowed_tools = frozenset(str(x) for x in raw_tools)

    raw_ws_ops = None
    raw_cal_ops = None
    if mod is not None:
        raw_ws_ops = getattr(mod, "WORKSPACE_OP_SPECS", None)
        if raw_ws_ops is None:
            raw_ws_ops = getattr(mod, "WORKSPACE_OPS", None)
        raw_cal_ops = getattr(mod, "CALENDAR_OP_SPECS", None)
        if raw_cal_ops is None:
            raw_cal_ops = getattr(mod, "CALENDAR_OPS", None)

    workspace_ops = _normalize_ops_contract(raw_ws_ops, _DEFAULT_WORKSPACE_OPS)
    calendar_ops = _normalize_ops_contract(raw_cal_ops, _DEFAULT_CALENDAR_OPS)

    raw_priorities = (
        (getattr(mod, "VALID_PRIORITIES", None) or getattr(mod, "ALLOWED_PRIORITIES", None))
        if mod is not None
        else None
    )
    valid_priorities = (
        frozenset(str(p) for p in raw_priorities)
        if isinstance(raw_priorities, (set, frozenset, list, tuple)) and raw_priorities
        else _DEFAULT_VALID_PRIORITIES
    )

    return {
        "allowed_tools": allowed_tools,
        "workspace_ops": workspace_ops,
        "calendar_ops": calendar_ops,
        "valid_priorities": valid_priorities,
    }


_RESOLVED_CONTRACTS = resolve_contracts(_CONTRACTS_V1)
ALLOWED_TOOLS: set[str] = set(_RESOLVED_CONTRACTS["allowed_tools"])
WORKSPACE_OPS: dict[str, dict[str, frozenset[str]]] = _RESOLVED_CONTRACTS["workspace_ops"]
CALENDAR_OPS: dict[str, dict[str, frozenset[str]]] = _RESOLVED_CONTRACTS["calendar_ops"]
ALLOWED_WS_OPS: set[str] = set(WORKSPACE_OPS.keys())
ALLOWED_CAL_OPS: set[str] = set(CALENDAR_OPS.keys())
VALID_PRIORITIES: frozenset[str] = _RESOLVED_CONTRACTS["valid_priorities"]

NESTED_JSON_TOOLS = {
    "propose_workspace_changes",
    "propose_calendar_changes",
    "create_action_plan",
}

XML_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([a-zA-Z0-9_]+)>(.*?)</function>\s*</tool_call>", re.S
)
XML_PARAM_RE = re.compile(r"<parameter=([a-zA-Z0-9_]+)>\s*(.*?)\s*</parameter>", re.S)
JSON_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
MARKDOWN_RE = re.compile(r"(^\s*#{1,6}\s|^\s*[-*]\s|```|\$\$)", re.M)

MAX_DROP_SCHEMA_PP = 1.5
MAX_DROP_FIRST_TOOL_PP = 2.0
MAX_DROP_NESTED_JSON_PP = 2.5
MIN_NESTED_JSON_TOTAL = 60
DEFAULT_EVAL_JSONL = Path("generated/v1/exports/stage1_text_test_ood_mlx.jsonl")


@dataclass
class ParityMetrics:
    rows: int
    schema_pct: float
    first_tool_pct: float
    nested_json_pct: float
    schema_ok: int
    first_tool_ok: int
    first_tool_total: int
    nested_json_ok: int
    nested_json_total: int
    concise_pct: float
    no_tool_fp_pct: float
    avg_latency_s: float
    order_agnostic_first_tool_pct: float = 0.0
    set_match_pct: float = 0.0
    eval_turns_total: int = 0
    top_errors: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ParityGateResult:
    passed: bool
    mlx_metrics: ParityMetrics
    bf16_baseline: dict[str, float]
    drops_pp: dict[str, float]
    thresholds_pp: dict[str, float]
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    quality_floors: dict[str, float] = field(default_factory=dict)


def parse_tool_call_args_for_jinja(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        m2 = copy.deepcopy(m)
        if m2.get("tool_calls"):
            for tc in m2["tool_calls"]:
                fn = tc.get("function") or {}
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"])
        out.append(m2)
    return out


def patch_qwen35_no_think_template(tokenizer: Any) -> None:
    tpl = getattr(tokenizer, "chat_template", None) or ""
    old_cond = "{%- if loop.index0 > ns.last_query_index %}"
    new_cond = "{%- if loop.index0 > ns.last_query_index and (enable_thinking is not defined or enable_thinking is true) %}"
    if old_cond in tpl and new_cond not in tpl:
        tokenizer.chat_template = tpl.replace(old_cond, new_cond, 1)


def parse_qwen35_calls(gen_text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse native Qwen3.5 XML tool calls (<function=...><parameter=...>), with JSON fallback."""
    parsed: list[tuple[str, dict[str, Any]]] = []
    for fn_name, body in XML_TOOL_CALL_RE.findall(gen_text):
        args: dict[str, Any] = {}
        for k, v in XML_PARAM_RE.findall(body):
            v_str = v.strip()
            if (
                v_str.startswith("[")
                or v_str.startswith("{")
                or v_str in ("true", "false")
                or re.fullmatch(r"-?\d+", v_str)
            ):
                try:
                    args[k] = (
                        json.loads(v_str)
                        if k not in ("operations_json", "tasksJSON")
                        else v_str
                    )
                except Exception:
                    args[k] = v_str
            else:
                args[k] = v_str
        parsed.append((fn_name, args))
    if parsed:
        return parsed
    for raw in JSON_TOOL_CALL_RE.findall(gen_text):
        try:
            obj = json.loads(raw)
            name = obj.get("name") or (obj.get("function") or {}).get("name")
            args = obj.get("arguments") or (obj.get("function") or {}).get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args)
            if name and isinstance(args, dict):
                parsed.append((name, args))
        except Exception:
            parsed.append(("__INVALID_JSON__", {}))
    return parsed


def _parse_iso_dt(value: Any) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("empty_iso")
    raw = value.strip()
    if raw.endswith(("Z", "z")):
        raw = raw[:-1] + "+00:00"
    return datetime.fromisoformat(raw)


def _decode_nested_list(raw: Any) -> tuple[list[Any] | None, str | None]:
    if raw is None:
        return None, "missing_payload"
    if isinstance(raw, str):
        try:
            decoded = json.loads(raw)
        except Exception:
            return None, "invalid_json"
        if isinstance(decoded, str):
            return None, "double_encoded_json"
    else:
        decoded = raw
    if not isinstance(decoded, list) or len(decoded) == 0:
        return None, "empty_or_non_list"
    return decoded, None


def _check_required_op_fields(
    op_obj: dict[str, Any],
    op_name: str,
    required_fields: frozenset[str],
    list_fields: frozenset[str] = frozenset({"steps", "secondaryRefs"}),
) -> str | None:
    for key in sorted(required_fields):
        if key not in op_obj or op_obj[key] is None:
            return f"missing_required_field:{op_name}.{key}"
        val = op_obj[key]
        if key in list_fields:
            if (
                not isinstance(val, list)
                or len(val) == 0
                or not all(isinstance(x, str) and x.strip() for x in val)
            ):
                return f"invalid_required_list:{op_name}.{key}"
        elif isinstance(val, str):
            if not val.strip():
                return f"empty_required_field:{op_name}.{key}"
        elif not isinstance(val, (int, float, bool)):
            return f"invalid_required_field:{op_name}.{key}"
    return None


def validate_nested_json_payload_detail(
    name: str, args: dict[str, Any]
) -> tuple[bool, str | None]:
    """Strictly validate nested-JSON payloads grounded in contracts_v1."""
    if name == "propose_workspace_changes":
        ops, err = _decode_nested_list(args.get("operations_json"))
        if err or ops is None:
            return False, err or "invalid_operations_json"
        for op_obj in ops:
            if not isinstance(op_obj, dict):
                return False, "op_not_dict"
            op_name = op_obj.get("op")
            if not isinstance(op_name, str) or op_name not in WORKSPACE_OPS:
                return False, f"invalid_ws_op:{op_name}"
            req_err = _check_required_op_fields(
                op_obj, op_name, WORKSPACE_OPS[op_name]["required"]
            )
            if req_err:
                return False, req_err
            if "priority" in op_obj and op_obj["priority"] is not None:
                if op_obj["priority"] not in VALID_PRIORITIES:
                    return False, f"invalid_priority:{op_obj['priority']}"
            if "durationMinutes" in op_obj and op_obj["durationMinutes"] is not None:
                dur = op_obj["durationMinutes"]
                if isinstance(dur, bool) or not isinstance(dur, int) or dur <= 0:
                    return False, "invalid_durationMinutes"
            if "scheduledStartISO" in op_obj and op_obj["scheduledStartISO"] is not None:
                try:
                    _parse_iso_dt(op_obj["scheduledStartISO"])
                except ValueError:
                    return False, "invalid_scheduledStartISO"
            if "subtasks" in op_obj and op_obj["subtasks"] is not None:
                subs = op_obj["subtasks"]
                if not isinstance(subs, list) or not all(
                    isinstance(s, str) and s.strip() for s in subs
                ):
                    return False, "invalid_subtasks"
        return True, None

    if name == "propose_calendar_changes":
        ops, err = _decode_nested_list(args.get("operations_json"))
        if err or ops is None:
            return False, err or "invalid_operations_json"
        for op_obj in ops:
            if not isinstance(op_obj, dict):
                return False, "op_not_dict"
            op_name = op_obj.get("op")
            if not isinstance(op_name, str) or op_name not in CALENDAR_OPS:
                return False, f"invalid_cal_op:{op_name}"
            req_err = _check_required_op_fields(
                op_obj,
                op_name,
                CALENDAR_OPS[op_name]["required"],
                list_fields=frozenset(),
            )
            if req_err:
                return False, req_err

            start_raw = op_obj.get("startISO")
            end_raw = op_obj.get("endISO")
            start_dt: datetime | None = None
            end_dt: datetime | None = None
            if start_raw is not None:
                try:
                    start_dt = _parse_iso_dt(start_raw)
                except ValueError:
                    return False, "invalid_startISO"
            if end_raw is not None:
                try:
                    end_dt = _parse_iso_dt(end_raw)
                except ValueError:
                    return False, "invalid_endISO"
            if start_dt is not None and end_dt is not None:
                try:
                    if not (start_dt < end_dt):
                        return False, "startISO_not_before_endISO"
                except TypeError:
                    return False, "mismatched_iso_timezone"
        return True, None

    if name == "create_action_plan":
        tasks, err = _decode_nested_list(args.get("tasksJSON"))
        if err or tasks is None:
            return False, err or "invalid_tasksJSON"
        for task in tasks:
            if not isinstance(task, dict):
                return False, "task_not_dict"
            missing = _DEFAULT_TASK_REQUIRED_KEYS - set(task.keys())
            if missing:
                return False, f"missing_task_fields:{','.join(sorted(missing))}"
            if not isinstance(task["title"], str) or not task["title"].strip():
                return False, "invalid_task_title"
            if not isinstance(task["emoji"], str) or not task["emoji"].strip():
                return False, "invalid_task_emoji"
            if task["priority"] not in VALID_PRIORITIES:
                return False, f"invalid_priority:{task['priority']}"
            dur = task["durationMinutes"]
            if isinstance(dur, bool) or not isinstance(dur, int) or dur <= 0:
                return False, "invalid_durationMinutes"
            subs = task["subtasks"]
            if (
                not isinstance(subs, list)
                or len(subs) == 0
                or not all(isinstance(s, str) and s.strip() for s in subs)
            ):
                return False, "invalid_subtasks"
        return True, None

    return True, None


def validate_nested_json_payload(name: str, args: dict[str, Any]) -> bool:
    """Validate operations_json / tasksJSON payload for nested-JSON tools."""
    ok, _ = validate_nested_json_payload_detail(name, args)
    return ok


def check_xml_schema_detail(
    gen_text: str,
) -> tuple[bool, list[str], int, int, list[str]]:
    """Return (schema_ok, predicted_tool_names, nested_json_ok, nested_json_total, nested_reasons)."""
    calls = parse_qwen35_calls(gen_text)
    if "<tool_call>" in gen_text and not calls:
        attempted_nested = any(t in gen_text for t in NESTED_JSON_TOOLS)
        reasons = ["malformed_xml"] if attempted_nested else []
        return False, [], 0, (1 if attempted_nested else 0), reasons

    names: list[str] = []
    schema_ok = True
    nested_ok = 0
    nested_total = 0
    nested_reasons: list[str] = []

    for name, args in calls:
        names.append(name)
        if name not in ALLOWED_TOOLS or not isinstance(args, dict):
            schema_ok = False
            continue
        if name in NESTED_JSON_TOOLS:
            nested_total += 1
            ok_nested, reason = validate_nested_json_payload_detail(name, args)
            if ok_nested:
                nested_ok += 1
            else:
                schema_ok = False
                nested_reasons.append(f"{name}:{reason or 'invalid'}")

    return schema_ok, names, nested_ok, nested_total, nested_reasons


def check_xml_schema(gen_text: str) -> tuple[bool, list[str], int, int]:
    """Return (schema_ok, predicted_tool_names, nested_json_ok, nested_json_total)."""
    schema_ok, names, nested_ok, nested_total, _ = check_xml_schema_detail(gen_text)
    return schema_ok, names, nested_ok, nested_total


def extract_prompt_prefix(row: dict[str, Any]) -> list[dict[str, Any]]:
    msgs = parse_tool_call_args_for_jinja(row["messages"])
    for i, m in enumerate(msgs):
        if m.get("role") == "assistant":
            return msgs[:i]
    return msgs[:-1]


def extract_target_tool_names(row: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for m in row.get("messages") or []:
        for tc in m.get("tool_calls") or []:
            names.append(tc["function"]["name"])
    return names


def extract_all_tool_turn_prefixes(
    row: dict[str, Any],
) -> list[tuple[list[dict[str, Any]], list[str], bool]]:
    """Return (prefix_messages, expected_turn_tools, is_first_assistant_turn) for each tool-calling turn.

    Always includes the first assistant turn (even if NO_TOOL) plus every subsequent
    assistant turn that invokes a tool call via teacher-forced prior `<tool_response>` history.
    """
    msgs = parse_tool_call_args_for_jinja(row["messages"])
    items: list[tuple[list[dict[str, Any]], list[str], bool]] = []
    first_seen = False
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        tcs = m.get("tool_calls") or []
        turn_tools = [tc["function"]["name"] for tc in tcs]
        if not first_seen:
            first_seen = True
            items.append((msgs[:i], turn_tools, True))
        elif turn_tools:
            items.append((msgs[:i], turn_tools, False))
    return items


def count_sentences(text: str) -> int:
    clean = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S)
    clean = re.sub(r"<think>.*?</think>", "", clean, flags=re.S).replace("<|im_end|>", "").strip()
    if not clean:
        return 0
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", clean)
    protected = re.sub(r"\b([ap])\.\s*m\.", r"\1<DOT>m<DOT>", protected, flags=re.I)
    return len([s for s in re.split(r"(?<=[.!?])\s+", protected) if s.strip()])


def evaluate_predictions(
    rows: list[dict[str, Any]],
    generations: list[str],
    latencies: list[float] | None = None,
    *,
    followup_targets: list[list[str]] | None = None,
    followup_generations: list[str] | None = None,
    followup_row_indices: list[int] | None = None,
) -> ParityMetrics:
    schema_ok = 0
    first_tool_ok = 0
    order_agnostic_ok = 0
    set_match_ok = 0
    first_tool_total = 0
    nested_json_ok = 0
    nested_json_total = 0
    concise_ok = 0
    no_tool_total = 0
    no_tool_fp = 0
    error_counts: Counter[str] = Counter()
    error_samples: dict[str, int] = {}

    def _record_err(bucket: str, sample_idx: int) -> None:
        error_counts[bucket] += 1
        if bucket not in error_samples:
            error_samples[bucket] = sample_idx

    turn1_pred_tools: list[list[str]] = []
    for idx, (row, text) in enumerate(zip(rows, generations)):
        ok_schema, pred_tools, n_ok, n_tot, nested_reasons = check_xml_schema_detail(text)
        turn1_pred_tools.append(pred_tools)
        if ok_schema:
            schema_ok += 1
        else:
            bad_name = pred_tools[0] if pred_tools else "malformed_xml"
            _record_err(f"invalid_schema:{bad_name}", idx)

        target_tools = extract_target_tool_names(row)
        if target_tools:
            first_tool_total += 1
            pred_first = pred_tools[0] if pred_tools else "NO_TOOL"
            if pred_tools and pred_tools[0] == target_tools[0]:
                first_tool_ok += 1
                order_agnostic_ok += 1
            else:
                _record_err(f"first_tool:{target_tools[0]}->{pred_first}", idx)
                if pred_tools and pred_tools[0] in set(target_tools):
                    order_agnostic_ok += 1
        else:
            no_tool_total += 1
            if pred_tools:
                no_tool_fp += 1
                _record_err(f"no_tool_fp:->{pred_tools[0]}", idx)

        nested_json_ok += n_ok
        nested_json_total += n_tot
        if n_tot > n_ok:
            for reason in nested_reasons or ["unknown"]:
                _record_err(f"invalid_nested_json:{reason}", idx)

        clean_text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S)
        clean_text = (
            re.sub(r"<think>.*?</think>", "", clean_text, flags=re.S)
            .replace("<|im_end|>", "")
            .strip()
        )
        if count_sentences(clean_text) <= 3 and not MARKDOWN_RE.search(clean_text):
            concise_ok += 1

    extra_turns = 0
    followup_preds_by_row: dict[int, list[str]] = {}
    if followup_targets and followup_generations:
        for f_idx, (exp_tools, text) in enumerate(zip(followup_targets, followup_generations)):
            extra_turns += 1
            row_ref = (
                followup_row_indices[f_idx]
                if followup_row_indices is not None and f_idx < len(followup_row_indices)
                else f_idx
            )
            ok_schema, pred_tools, n_ok, n_tot, nested_reasons = check_xml_schema_detail(text)
            if followup_row_indices is not None:
                followup_preds_by_row.setdefault(row_ref, []).extend(pred_tools)
            nested_json_ok += n_ok
            nested_json_total += n_tot
            if n_tot > n_ok:
                for reason in nested_reasons or [exp_tools[0] if exp_tools else "unknown"]:
                    _record_err(f"invalid_nested_json_followup:{reason}", row_ref)
            elif not ok_schema:
                _record_err(
                    f"invalid_schema_followup:{pred_tools[0] if pred_tools else 'malformed_xml'}",
                    row_ref,
                )
            if exp_tools:
                pred_first = pred_tools[0] if pred_tools else "NO_TOOL"
                if pred_first != exp_tools[0]:
                    _record_err(f"followup_tool:{exp_tools[0]}->{pred_first}", row_ref)

    for idx, row in enumerate(rows):
        target_tools = extract_target_tool_names(row)
        if not target_tools:
            continue
        pred_t1 = turn1_pred_tools[idx] if idx < len(turn1_pred_tools) else []
        if followup_row_indices is not None:
            combined_preds = pred_t1 + followup_preds_by_row.get(idx, [])
            if set(combined_preds) == set(target_tools):
                set_match_ok += 1
        else:
            if set(pred_t1) == set(target_tools[: len(pred_t1) or 1]) or (
                pred_t1 and set(pred_t1).issubset(set(target_tools))
            ):
                set_match_ok += 1

    n = max(1, len(rows))
    avg_lat = (sum(latencies) / len(latencies)) if latencies else 0.0
    top_errors = [
        {"error": bucket, "count": cnt, "sample_idx": error_samples[bucket]}
        for bucket, cnt in error_counts.most_common(10)
    ]
    return ParityMetrics(
        rows=len(rows),
        schema_pct=round(100.0 * schema_ok / n, 2),
        first_tool_pct=round(
            (100.0 * first_tool_ok / first_tool_total) if first_tool_total else 100.0, 2
        ),
        nested_json_pct=round(
            (100.0 * nested_json_ok / nested_json_total) if nested_json_total else 100.0, 2
        ),
        schema_ok=schema_ok,
        first_tool_ok=first_tool_ok,
        first_tool_total=first_tool_total,
        nested_json_ok=nested_json_ok,
        nested_json_total=nested_json_total,
        concise_pct=round(100.0 * concise_ok / n, 2),
        no_tool_fp_pct=round(
            (100.0 * no_tool_fp / no_tool_total) if no_tool_total else 0.0, 2
        ),
        avg_latency_s=round(avg_lat, 3),
        order_agnostic_first_tool_pct=round(
            (100.0 * order_agnostic_ok / first_tool_total) if first_tool_total else 100.0, 2
        ),
        set_match_pct=round(
            (100.0 * set_match_ok / first_tool_total) if first_tool_total else 100.0, 2
        ),
        eval_turns_total=len(rows) + extra_turns,
        top_errors=top_errors,
    )


def check_parity_gate(
    mlx_metrics: ParityMetrics,
    bf16_baseline: dict[str, float],
    *,
    max_drop_schema_pp: float = MAX_DROP_SCHEMA_PP,
    max_drop_first_tool_pp: float = MAX_DROP_FIRST_TOOL_PP,
    max_drop_nested_json_pp: float = MAX_DROP_NESTED_JSON_PP,
    min_nested_json_total: int = MIN_NESTED_JSON_TOTAL,
    min_nested_json_pct: float | None = None,
    max_no_tool_fp_pct: float | None = None,
    min_order_agnostic_first_tool_pct: float | None = None,
) -> ParityGateResult:
    required_keys = ("schema_pct", "first_tool_pct", "nested_json_pct")
    missing = [k for k in required_keys if k not in bf16_baseline]
    if missing:
        raise ValueError(f"BF16 baseline missing required keys: {missing}")

    drops = {
        "schema_pct": round(float(bf16_baseline["schema_pct"]) - mlx_metrics.schema_pct, 2),
        "first_tool_pct": round(
            float(bf16_baseline["first_tool_pct"]) - mlx_metrics.first_tool_pct, 2
        ),
        "nested_json_pct": round(
            float(bf16_baseline["nested_json_pct"]) - mlx_metrics.nested_json_pct, 2
        ),
    }
    thresholds = {
        "schema_pct": max_drop_schema_pp,
        "first_tool_pct": max_drop_first_tool_pp,
        "nested_json_pct": max_drop_nested_json_pp,
    }

    failures: list[str] = []
    if drops["schema_pct"] > max_drop_schema_pp:
        failures.append(
            f"XML schema dropped {drops['schema_pct']:.2f}pp > {max_drop_schema_pp:.2f}pp "
            f"(BF16={bf16_baseline['schema_pct']:.2f}%, MLX4={mlx_metrics.schema_pct:.2f}%)"
        )
    if drops["first_tool_pct"] > max_drop_first_tool_pp:
        failures.append(
            f"Exact 1st tool dropped {drops['first_tool_pct']:.2f}pp > {max_drop_first_tool_pp:.2f}pp "
            f"(BF16={bf16_baseline['first_tool_pct']:.2f}%, MLX4={mlx_metrics.first_tool_pct:.2f}%)"
        )
    if drops["nested_json_pct"] > max_drop_nested_json_pp:
        failures.append(
            f"operations_json/tasksJSON parse dropped {drops['nested_json_pct']:.2f}pp > {max_drop_nested_json_pp:.2f}pp "
            f"(BF16={bf16_baseline['nested_json_pct']:.2f}%, MLX4={mlx_metrics.nested_json_pct:.2f}%)"
        )

    quality_floors: dict[str, float] = {}
    if min_nested_json_pct is not None:
        quality_floors["min_nested_json_pct"] = min_nested_json_pct
        if mlx_metrics.nested_json_pct < min_nested_json_pct:
            failures.append(
                f"Nested JSON parse {mlx_metrics.nested_json_pct:.2f}% < floor {min_nested_json_pct:.2f}%"
            )
    if max_no_tool_fp_pct is not None:
        quality_floors["max_no_tool_fp_pct"] = max_no_tool_fp_pct
        if mlx_metrics.no_tool_fp_pct > max_no_tool_fp_pct:
            failures.append(
                f"No-tool false positive rate {mlx_metrics.no_tool_fp_pct:.2f}% > ceiling {max_no_tool_fp_pct:.2f}%"
            )
    if min_order_agnostic_first_tool_pct is not None:
        quality_floors["min_order_agnostic_first_tool_pct"] = min_order_agnostic_first_tool_pct
        if mlx_metrics.order_agnostic_first_tool_pct < min_order_agnostic_first_tool_pct:
            failures.append(
                f"Order-agnostic 1st tool {mlx_metrics.order_agnostic_first_tool_pct:.2f}% < floor {min_order_agnostic_first_tool_pct:.2f}%"
            )

    warnings: list[str] = []
    if mlx_metrics.nested_json_total < min_nested_json_total:
        warnings.append(
            f"Low sample count: nested_json_total={mlx_metrics.nested_json_total} < {min_nested_json_total}; "
            "run full teacher-forced multi-turn eval on complete OOD split for reliable nested-JSON parity."
        )

    return ParityGateResult(
        passed=len(failures) == 0,
        mlx_metrics=mlx_metrics,
        bf16_baseline={k: float(bf16_baseline[k]) for k in required_keys},
        drops_pp=drops,
        thresholds_pp=thresholds,
        failures=failures,
        warnings=warnings,
        quality_floors=quality_floors,
    )


def resolve_bf16_baseline(
    *,
    baseline_arg: str | None,
    hf_baseline_repo: str | None,
    model_size: str | None,
    hf_token: str | None = None,
) -> dict[str, float]:
    raw_obj: dict[str, Any] | None = None
    if baseline_arg and baseline_arg.strip():
        candidate = baseline_arg.strip()
        p = Path(candidate)
        if p.is_file():
            raw_obj = json.loads(p.read_text(encoding="utf-8"))
        else:
            raw_obj = json.loads(candidate)
    elif hf_baseline_repo:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        try:
            dl_path = hf_hub_download(
                repo_id=hf_baseline_repo,
                filename="bf16_benchmark_ood.json",
                token=hf_token or None,
            )
            raw_obj = json.loads(Path(dl_path).read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"Could not load bf16_benchmark_ood.json from {hf_baseline_repo} "
                f"and no --bf16-baseline-json was provided: {exc}"
            ) from exc

    if not isinstance(raw_obj, dict):
        raise RuntimeError(
            "BF16 baseline is required. Pass --bf16-baseline-json (file or JSON string) "
            "or include bf16_benchmark_ood.json in the merged HF repo."
        )

    if model_size and model_size in raw_obj and isinstance(raw_obj[model_size], dict):
        raw_obj = raw_obj[model_size]

    return {
        "schema_pct": float(raw_obj["schema_pct"]),
        "first_tool_pct": float(raw_obj["first_tool_pct"]),
        "nested_json_pct": float(raw_obj["nested_json_pct"]),
    }


def load_predictions_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def derive_bf16_baseline_from_predictions(
    predictions: list[dict[str, Any]],
) -> dict[str, float]:
    """Compute schema_pct, first_tool_pct, and nested_json_pct from saved BF16 prediction transcripts."""
    if not predictions:
        raise ValueError("Cannot derive BF16 baseline from empty predictions list.")
    n = len(predictions)
    schema_ok = sum(1 for r in predictions if bool(r.get("schema_ok")))
    first_total = 0
    first_ok = 0
    nested_ok = 0
    nested_total = 0
    for r in predictions:
        target = r.get("target_tools") or []
        pred = r.get("pred_tools") or []
        if target:
            first_total += 1
            if pred and pred[0] == target[0]:
                first_ok += 1
        nested_ok += int(r.get("nested_ok", 0))
        nested_total += int(r.get("nested_total", 0))
    return {
        "schema_pct": round(100.0 * schema_ok / n, 2),
        "first_tool_pct": round((100.0 * first_ok / first_total) if first_total else 100.0, 2),
        "nested_json_pct": round((100.0 * nested_ok / nested_total) if nested_total else 100.0, 2),
    }


def _eval_prediction_row_state(
    rec: dict[str, Any], target_tools_fallback: list[str]
) -> dict[str, Any]:
    target_tools = list(rec.get("target_tools") if rec.get("target_tools") is not None else target_tools_fallback)
    pred_tools = list(rec.get("pred_tools") or [])
    schema_ok = bool(rec.get("schema_ok", False))
    nested_ok = int(rec.get("nested_ok", 0))
    nested_total = int(rec.get("nested_total", 0))
    nested_all_ok = nested_ok >= nested_total if nested_total > 0 else True
    if target_tools:
        first_tool_ok = bool(pred_tools) and pred_tools[0] == target_tools[0]
    else:
        first_tool_ok = len(pred_tools) == 0
    overall_ok = schema_ok and first_tool_ok and nested_all_ok
    return {
        "target_tools": target_tools,
        "pred_tools": pred_tools,
        "schema_ok": schema_ok,
        "first_tool_ok": first_tool_ok,
        "nested_ok": nested_ok,
        "nested_total": nested_total,
        "nested_all_ok": nested_all_ok,
        "overall_ok": overall_ok,
    }


def _classify_flip(
    kind: str,
    target_tools: list[str],
    bf16: dict[str, Any],
    mlx: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Build a flip-diff entry and bucket label for a regression or improvement."""
    failed_side = mlx if kind == "regression" else bf16
    bf16_first = bf16["pred_tools"][0] if bf16["pred_tools"] else "NO_TOOL"
    mlx_first = mlx["pred_tools"][0] if mlx["pred_tools"] else "NO_TOOL"

    dims: list[str] = []
    if not failed_side["first_tool_ok"]:
        dims.append("first_tool" if target_tools else "no_tool_fp")
    if not failed_side["nested_all_ok"]:
        dims.append("nested_json")
    if not failed_side["schema_ok"] and "nested_json" not in dims:
        dims.append("schema")
    if not dims:
        dims.append("other")

    primary_dim = dims[0]
    if primary_dim == "first_tool":
        bucket = f"{kind}:first_tool:{bf16_first}->{mlx_first}"
    elif primary_dim == "no_tool_fp":
        bucket = (
            f"{kind}:no_tool_fp:NO_TOOL->{mlx_first}"
            if kind == "regression"
            else f"{kind}:no_tool_fp:{bf16_first}->NO_TOOL"
        )
    else:
        bucket = f"{kind}:{primary_dim}:{mlx_first}"

    entry = {
        "target_tools": target_tools,
        "bf16_pred_tools": bf16["pred_tools"],
        "mlx_pred_tools": mlx["pred_tools"],
        "flipped_dimensions": dims,
        "bucket": bucket,
        "bf16_nested": f"{bf16['nested_ok']}/{bf16['nested_total']}",
        "mlx_nested": f"{mlx['nested_ok']}/{mlx['nested_total']}",
    }
    return bucket, entry


def compute_flip_diffs(
    bf16_predictions: list[dict[str, Any]],
    mlx_predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute per-row BF16-vs-MLX4 flip diffs (regressions, improvements, flip_buckets)."""
    bf16_by_idx = {int(r["row_idx"]): r for r in bf16_predictions}
    mlx_by_idx = {int(r["row_idx"]): r for r in mlx_predictions}
    shared_indices = sorted(set(bf16_by_idx.keys()) & set(mlx_by_idx.keys()))

    both_pass = 0
    both_fail = 0
    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    bucket_counts: Counter[str] = Counter()

    for row_idx in shared_indices:
        bf16_raw = bf16_by_idx[row_idx]
        mlx_raw = mlx_by_idx[row_idx]
        fallback_target = list(bf16_raw.get("target_tools") or mlx_raw.get("target_tools") or [])
        bf16 = _eval_prediction_row_state(bf16_raw, fallback_target)
        mlx = _eval_prediction_row_state(mlx_raw, fallback_target)
        target_tools = bf16["target_tools"]

        if bf16["overall_ok"] and mlx["overall_ok"]:
            both_pass += 1
        elif not bf16["overall_ok"] and not mlx["overall_ok"]:
            both_fail += 1
        elif bf16["overall_ok"] and not mlx["overall_ok"]:
            bucket, entry = _classify_flip("regression", target_tools, bf16, mlx)
            bucket_counts[bucket] += 1
            regressions.append({"row_idx": row_idx, **entry})
        else:
            bucket, entry = _classify_flip("improvement", target_tools, bf16, mlx)
            bucket_counts[bucket] += 1
            improvements.append({"row_idx": row_idx, **entry})

    return {
        "compared_rows": len(shared_indices),
        "unmatched_bf16_rows": len(set(bf16_by_idx) - set(mlx_by_idx)),
        "unmatched_mlx_rows": len(set(mlx_by_idx) - set(bf16_by_idx)),
        "both_pass": both_pass,
        "both_fail": both_fail,
        "regression_count": len(regressions),
        "improvement_count": len(improvements),
        "regressions": regressions,
        "improvements": improvements,
        "flip_buckets": dict(bucket_counts.most_common()),
    }


def _call_mlx_greedy(
    generate_fn: Callable[..., Any],
    model: Any,
    processor: Any,
    prompt: str,
    max_tokens: int,
) -> str:
    """Invoke mlx_vlm.generate with greedy decoding across mlx_vlm versions."""
    sig = inspect.signature(generate_fn)
    params = sig.parameters
    kwargs: dict[str, Any] = {"max_tokens": max_tokens, "verbose": False}
    if "temperature" in params:
        kwargs["temperature"] = 0.0
    elif "temp" in params:
        kwargs["temp"] = 0.0
    if "top_p" in params:
        kwargs["top_p"] = 1.0
    if "repetition_penalty" in params:
        kwargs["repetition_penalty"] = None

    result = generate_fn(model, processor, prompt, **kwargs)
    if isinstance(result, str):
        return result
    if hasattr(result, "text"):
        return str(result.text)
    return str(result)


def run_mlx_greedy_eval(
    mlx_model_path: Path,
    eval_jsonl: Path,
    *,
    max_new_tokens: int = 384,
    limit: int | None = None,
    eval_all_tool_turns: bool = True,
    save_predictions: Path | None = None,
    predictions_out: list[dict[str, Any]] | None = None,
) -> ParityMetrics:
    import mlx_vlm  # type: ignore[import-not-found]

    rows = [
        json.loads(line)
        for line in eval_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is not None and limit > 0:
        rows = rows[:limit]

    model, processor = mlx_vlm.load(str(mlx_model_path))
    tokenizer = getattr(processor, "tokenizer", processor)
    patch_qwen35_no_think_template(tokenizer)

    generations: list[str] = []
    latencies: list[float] = []
    followup_targets: list[list[str]] = []
    followup_generations: list[str] = []
    followup_row_indices: list[int] = []
    prediction_records: list[dict[str, Any]] = []

    for row_idx, row in enumerate(rows):
        turn_items = (
            extract_all_tool_turn_prefixes(row)
            if eval_all_tool_turns
            else [(extract_prompt_prefix(row), extract_target_tool_names(row)[:1], True)]
        )
        if not turn_items:
            turn_items = [(extract_prompt_prefix(row), [], True)]
        row_pred_tools: list[str] = []
        row_nested_ok = 0
        row_nested_total = 0
        row_schema_ok = True
        row_latency_s = 0.0
        row_raw_generation = ""
        row_turns: list[dict[str, Any]] = []

        for turn_i, (prefix, exp_tools, is_first) in enumerate(turn_items):
            prompt = tokenizer.apply_chat_template(
                prefix,
                tools=row.get("tools") or None,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            t0 = time.perf_counter()
            gen_text = _call_mlx_greedy(
                mlx_vlm.generate, model, processor, prompt, max_tokens=max_new_tokens
            )
            turn_lat = time.perf_counter() - t0
            latencies.append(turn_lat)
            row_latency_s += turn_lat

            ok_schema, turn_preds, n_ok, n_tot = check_xml_schema(gen_text)
            row_pred_tools.extend(turn_preds)
            row_nested_ok += n_ok
            row_nested_total += n_tot
            if not ok_schema:
                row_schema_ok = False
            row_turns.append(
                {
                    "turn_idx": turn_i,
                    "is_first": is_first,
                    "target_tools": exp_tools,
                    "pred_tools": turn_preds,
                    "nested_ok": n_ok,
                    "nested_total": n_tot,
                    "schema_ok": ok_schema,
                    "raw_generation": gen_text,
                    "latency_s": round(turn_lat, 4),
                }
            )

            if is_first:
                row_raw_generation = gen_text
                generations.append(gen_text)
            else:
                followup_targets.append(exp_tools)
                followup_generations.append(gen_text)
                followup_row_indices.append(row_idx)

        prediction_records.append(
            {
                "row_idx": row_idx,
                "target_tools": extract_target_tool_names(row),
                "pred_tools": row_pred_tools,
                "nested_ok": row_nested_ok,
                "nested_total": row_nested_total,
                "schema_ok": row_schema_ok,
                "raw_generation": row_raw_generation,
                "latency_s": round(row_latency_s, 4),
                "turns": row_turns,
            }
        )

        done_count = row_idx + 1
        if done_count % 25 == 0 or done_count == len(rows):
            avg = sum(latencies) / len(latencies) if latencies else 0.0
            print(
                f"[parity progress] {done_count}/{len(rows)} rows (+{len(followup_generations)} followup turns) | avg={avg:.2f}s/turn",
                flush=True,
            )

    if predictions_out is not None:
        predictions_out.extend(prediction_records)

    if save_predictions is not None:
        save_predictions.parent.mkdir(parents=True, exist_ok=True)
        payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in prediction_records)
        save_predictions.write_text((payload + "\n") if payload else "", encoding="utf-8")

    return evaluate_predictions(
        rows,
        generations,
        latencies=latencies,
        followup_targets=followup_targets,
        followup_generations=followup_generations,
        followup_row_indices=followup_row_indices if eval_all_tool_turns else None,
    )


def format_parity_summary(
    result: ParityGateResult,
    model_label: str,
    flip_diffs: dict[str, Any] | None = None,
) -> str:
    status = "PASS" if result.passed else "FAIL"
    m = result.mlx_metrics
    b = result.bf16_baseline
    d = result.drops_pp
    t = result.thresholds_pp
    lines = [
        f"=== MLX 4-bit vs BF16 Parity Gate [{status}] ({model_label}) ===",
        f"OOD rows evaluated : {m.rows} | turns: {m.eval_turns_total} | avg latency: {m.avg_latency_s:.2f}s",
        f"XML schema         : MLX4={m.schema_pct:6.2f}% | BF16={b['schema_pct']:6.2f}% | drop={d['schema_pct']:+6.2f}pp (max {t['schema_pct']:.1f}pp)",
        f"Exact 1st tool     : MLX4={m.first_tool_pct:6.2f}% | BF16={b['first_tool_pct']:6.2f}% | drop={d['first_tool_pct']:+6.2f}pp (max {t['first_tool_pct']:.1f}pp)",
        f"Nested JSON parse  : MLX4={m.nested_json_pct:6.2f}% | BF16={b['nested_json_pct']:6.2f}% | drop={d['nested_json_pct']:+6.2f}pp (max {t['nested_json_pct']:.1f}pp)",
        f"Auxiliary          : concise={m.concise_pct:.2f}% | no_tool_fp={m.no_tool_fp_pct:.2f}% | "
        f"order_agnostic_1st={m.order_agnostic_first_tool_pct:.2f}% | set_match={m.set_match_pct:.2f}% | "
        f"nested_n={m.nested_json_total}",
    ]
    if m.top_errors:
        lines.append("")
        lines.append("Top errors:")
        for item in m.top_errors[:5]:
            lines.append(f"  - {item['error']} (x{item['count']}, sample_idx={item['sample_idx']})")
    if flip_diffs is not None:
        lines.append("")
        lines.append(
            f"BF16 vs MLX4 flips : compared={flip_diffs['compared_rows']} | "
            f"both_pass={flip_diffs['both_pass']} | both_fail={flip_diffs['both_fail']} | "
            f"regressions={flip_diffs['regression_count']} | improvements={flip_diffs['improvement_count']}"
        )
        for bucket, cnt in list(flip_diffs.get("flip_buckets", {}).items())[:5]:
            lines.append(f"  - {bucket}: {cnt}")
    if result.warnings:
        lines.append("")
        lines.append("Warnings:")
        for warn in result.warnings:
            lines.append(f"  - {warn}")
    if result.failures:
        lines.append("")
        lines.append("Gate failures:")
        for fail in result.failures:
            lines.append(f"  - {fail}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run greedy MLX 4-bit OOD parity check against BF16 benchmark."
    )
    parser.add_argument("--mlx-model-path", type=Path, required=True)
    parser.add_argument(
        "--eval-jsonl",
        type=Path,
        default=DEFAULT_EVAL_JSONL,
    )
    parser.add_argument("--model-size", default="", help="Model size key (e.g. 2b or 4b).")
    parser.add_argument(
        "--bf16-baseline-json",
        default="",
        help="BF16 baseline JSON string or path (keys: schema_pct, first_tool_pct, nested_json_pct).",
    )
    parser.add_argument(
        "--hf-baseline-repo",
        default="",
        help="Optional HF merged repo to auto-download bf16_benchmark_ood.json if --bf16-baseline-json is empty.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--max-drop-schema-pp", type=float, default=MAX_DROP_SCHEMA_PP)
    parser.add_argument("--max-drop-first-tool-pp", type=float, default=MAX_DROP_FIRST_TOOL_PP)
    parser.add_argument("--max-drop-nested-json-pp", type=float, default=MAX_DROP_NESTED_JSON_PP)
    parser.add_argument(
        "--min-nested-json-pct",
        type=float,
        default=None,
        help="Optional minimum absolute nested_json_pct quality floor.",
    )
    parser.add_argument(
        "--max-no-tool-fp-pct",
        type=float,
        default=None,
        help="Optional maximum absolute no_tool_fp_pct quality ceiling.",
    )
    parser.add_argument(
        "--min-order-agnostic-first-tool-pct",
        type=float,
        default=None,
        help="Optional minimum absolute order_agnostic_first_tool_pct quality floor.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit for smoke tests.")
    parser.add_argument(
        "--first-turn-only",
        action="store_true",
        help="Evaluate only the first assistant turn (disable teacher-forced follow-up turns).",
    )
    parser.add_argument(
        "--save-predictions",
        type=Path,
        default=None,
        help="Optional path to save per-row JSONL prediction transcripts.",
    )
    parser.add_argument(
        "--bf16-predictions",
        type=Path,
        default=None,
        help="Optional path to BF16 per-row predictions JSONL for computing flip diffs.",
    )
    parser.add_argument("--report-out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    bf16_preds: list[dict[str, Any]] | None = None
    if args.bf16_predictions is not None:
        bf16_preds = load_predictions_jsonl(args.bf16_predictions)

    if args.bf16_baseline_json or args.hf_baseline_repo:
        baseline = resolve_bf16_baseline(
            baseline_arg=args.bf16_baseline_json or None,
            hf_baseline_repo=args.hf_baseline_repo or None,
            model_size=args.model_size or None,
            hf_token=os.environ.get("HF_TOKEN"),
        )
    elif bf16_preds is not None:
        baseline = derive_bf16_baseline_from_predictions(bf16_preds)
    else:
        baseline = resolve_bf16_baseline(
            baseline_arg=None,
            hf_baseline_repo=None,
            model_size=args.model_size or None,
            hf_token=os.environ.get("HF_TOKEN"),
        )

    mlx_preds: list[dict[str, Any]] = []
    mlx_metrics = run_mlx_greedy_eval(
        args.mlx_model_path,
        args.eval_jsonl,
        max_new_tokens=args.max_new_tokens,
        limit=args.limit,
        eval_all_tool_turns=not args.first_turn_only,
        save_predictions=args.save_predictions,
        predictions_out=mlx_preds,
    )
    result = check_parity_gate(
        mlx_metrics,
        baseline,
        max_drop_schema_pp=args.max_drop_schema_pp,
        max_drop_first_tool_pp=args.max_drop_first_tool_pp,
        max_drop_nested_json_pp=args.max_drop_nested_json_pp,
        min_nested_json_pct=args.min_nested_json_pct,
        max_no_tool_fp_pct=args.max_no_tool_fp_pct,
        min_order_agnostic_first_tool_pct=args.min_order_agnostic_first_tool_pct,
    )
    flip_diffs = (
        compute_flip_diffs(bf16_preds, mlx_preds)
        if bf16_preds is not None
        else None
    )
    print(format_parity_summary(result, args.mlx_model_path.name, flip_diffs=flip_diffs))
    if result.warnings:
        for w in result.warnings:
            print(f"[parity warning] {w}", file=sys.stderr)
    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(result)
        if flip_diffs is not None:
            payload["flip_diffs"] = flip_diffs
        args.report_out.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
