#!/usr/bin/env python3
"""Evaluate a newly converted 4-bit MLX checkpoint in greedy decoding on OOD text eval
and enforce parity against BF16 benchmark thresholds.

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
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

ALLOWED_TOOLS = {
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
ALLOWED_WS_OPS = {
    "create_list",
    "update_list",
    "delete_list",
    "create_task",
    "update_task",
    "move_task",
    "add_subtasks",
    "complete_task",
    "reopen_task",
    "merge_tasks",
    "delete_task",
    "reorder_tasks",
    "convert_to_routine",
}
ALLOWED_CAL_OPS = {"create_event", "update_event", "delete_event", "link_task"}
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


def validate_nested_json_payload(name: str, args: dict[str, Any]) -> bool:
    """Validate operations_json / tasksJSON payload for nested-JSON tools."""
    if name == "propose_workspace_changes":
        raw = args.get("operations_json")
        if raw is None:
            return False
        try:
            ops = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            return False
        return (
            isinstance(ops, list)
            and len(ops) > 0
            and all(isinstance(o, dict) and o.get("op") in ALLOWED_WS_OPS for o in ops)
        )
    if name == "propose_calendar_changes":
        raw = args.get("operations_json")
        if raw is None:
            return False
        try:
            ops = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            return False
        return (
            isinstance(ops, list)
            and len(ops) > 0
            and all(isinstance(o, dict) and o.get("op") in ALLOWED_CAL_OPS for o in ops)
        )
    if name == "create_action_plan":
        raw = args.get("tasksJSON")
        if raw is None:
            return False
        try:
            tasks = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            return False
        return (
            isinstance(tasks, list)
            and len(tasks) > 0
            and all(isinstance(t, dict) and bool(t.get("title")) for t in tasks)
        )
    return True


def check_xml_schema(gen_text: str) -> tuple[bool, list[str], int, int]:
    """Return (schema_ok, predicted_tool_names, nested_json_ok, nested_json_total)."""
    calls = parse_qwen35_calls(gen_text)
    if "<tool_call>" in gen_text and not calls:
        # Malformed <tool_call> block; check if it attempted a nested JSON tool.
        attempted_nested = any(t in gen_text for t in NESTED_JSON_TOOLS)
        return False, [], 0, (1 if attempted_nested else 0)

    names: list[str] = []
    schema_ok = True
    nested_ok = 0
    nested_total = 0

    for name, args in calls:
        names.append(name)
        if name not in ALLOWED_TOOLS or not isinstance(args, dict):
            schema_ok = False
            continue
        if name in NESTED_JSON_TOOLS:
            nested_total += 1
            if validate_nested_json_payload(name, args):
                nested_ok += 1
            else:
                schema_ok = False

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
    assistant turn that invokes a nested-JSON or tool call via teacher-forced prior
    `<tool_response>` history.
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

    for idx, (row, text) in enumerate(zip(rows, generations)):
        ok_schema, pred_tools, n_ok, n_tot = check_xml_schema(text)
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
            if set(pred_tools) == set(target_tools[: len(pred_tools) or 1]) or (
                pred_tools and set(pred_tools).issubset(set(target_tools))
            ):
                set_match_ok += 1
        else:
            no_tool_total += 1
            if pred_tools:
                no_tool_fp += 1
                _record_err(f"no_tool_fp:->{pred_tools[0]}", idx)

        nested_json_ok += n_ok
        nested_json_total += n_tot
        if n_tot > n_ok:
            bad_nested = next((t for t in pred_tools if t in NESTED_JSON_TOOLS), "unknown")
            _record_err(f"invalid_nested_json:{bad_nested}", idx)

        clean_text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S)
        clean_text = (
            re.sub(r"<think>.*?</think>", "", clean_text, flags=re.S)
            .replace("<|im_end|>", "")
            .strip()
        )
        if count_sentences(clean_text) <= 3 and not MARKDOWN_RE.search(clean_text):
            concise_ok += 1

    extra_turns = 0
    if followup_targets and followup_generations:
        for f_idx, (exp_tools, text) in enumerate(zip(followup_targets, followup_generations)):
            extra_turns += 1
            ok_schema, pred_tools, n_ok, n_tot = check_xml_schema(text)
            nested_json_ok += n_ok
            nested_json_total += n_tot
            if n_tot > n_ok:
                bad_nested = next((t for t in pred_tools if t in NESTED_JSON_TOOLS), exp_tools[0] if exp_tools else "unknown")
                _record_err(f"invalid_nested_json_followup:{bad_nested}", f_idx)
            elif not ok_schema:
                _record_err(f"invalid_schema_followup:{pred_tools[0] if pred_tools else 'malformed_xml'}", f_idx)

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

    return ParityGateResult(
        passed=len(failures) == 0,
        mlx_metrics=mlx_metrics,
        bf16_baseline={k: float(bf16_baseline[k]) for k in required_keys},
        drops_pp=drops,
        thresholds_pp=thresholds,
        failures=failures,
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

    for idx, row in enumerate(rows, 1):
        turn_items = extract_all_tool_turn_prefixes(row) if eval_all_tool_turns else [
            (extract_prompt_prefix(row), extract_target_tool_names(row)[:1], True)
        ]
        for prefix, exp_tools, is_first in turn_items:
            if not is_first and not any(t in NESTED_JSON_TOOLS for t in exp_tools):
                continue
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
            latencies.append(time.perf_counter() - t0)
            if is_first:
                generations.append(gen_text)
            else:
                followup_targets.append(exp_tools)
                followup_generations.append(gen_text)
        if idx % 25 == 0 or idx == len(rows):
            avg = sum(latencies) / len(latencies)
            print(
                f"[parity progress] {idx}/{len(rows)} rows (+{len(followup_generations)} nested turns) | avg={avg:.2f}s/turn",
                flush=True,
            )

    return evaluate_predictions(
        rows,
        generations,
        latencies=latencies,
        followup_targets=followup_targets,
        followup_generations=followup_generations,
    )


def format_parity_summary(result: ParityGateResult, model_label: str) -> str:
    status = "PASS" if result.passed else "FAIL"
    m = result.mlx_metrics
    b = result.bf16_baseline
    d = result.drops_pp
    t = result.thresholds_pp
    lines = [
        f"=== MLX 4-bit vs BF16 Parity Gate [{status}] ({model_label}) ===",
        f"OOD rows evaluated : {m.rows} | avg latency: {m.avg_latency_s:.2f}s",
        f"XML schema         : MLX4={m.schema_pct:6.2f}% | BF16={b['schema_pct']:6.2f}% | drop={d['schema_pct']:+6.2f}pp (max {t['schema_pct']:.1f}pp)",
        f"Exact 1st tool     : MLX4={m.first_tool_pct:6.2f}% | BF16={b['first_tool_pct']:6.2f}% | drop={d['first_tool_pct']:+6.2f}pp (max {t['first_tool_pct']:.1f}pp)",
        f"Nested JSON parse  : MLX4={m.nested_json_pct:6.2f}% | BF16={b['nested_json_pct']:6.2f}% | drop={d['nested_json_pct']:+6.2f}pp (max {t['nested_json_pct']:.1f}pp)",
        f"Auxiliary          : concise={m.concise_pct:.2f}% | no_tool_fp={m.no_tool_fp_pct:.2f}% | "
        f"order_agnostic_1st={m.order_agnostic_first_tool_pct:.2f}% | set_match={m.set_match_pct:.2f}% | "
        f"nested_n={m.nested_json_total}",
    ]
    if result.failures:
        lines.append("")
        lines.append("Gate failures:")
        for fail in result.failures:
            lines.append(f"  - {fail}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run greedy MLX 4-bit OOD parity check against BF16 benchmark."
    )
    parser.add_argument("--mlx-model-path", type=Path, required=True)
    parser.add_argument(
        "--eval-jsonl",
        type=Path,
        default=Path("generated/v4_1/exports/stage1_text_test_ood_mlx.jsonl"),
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
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit for smoke tests.")
    parser.add_argument("--first-turn-only", action="store_true", help="Evaluate only the first assistant turn (disable teacher-forced follow-up nested JSON turns).")
    parser.add_argument("--report-out", type=Path, default=None)
    args = parser.parse_args(argv)

    import os

    baseline = resolve_bf16_baseline(
        baseline_arg=args.bf16_baseline_json or None,
        hf_baseline_repo=args.hf_baseline_repo or None,
        model_size=args.model_size or None,
        hf_token=os.environ.get("HF_TOKEN"),
    )
    mlx_metrics = run_mlx_greedy_eval(
        args.mlx_model_path,
        args.eval_jsonl,
        max_new_tokens=args.max_new_tokens,
        limit=args.limit,
        eval_all_tool_turns=not args.first_turn_only,
    )
    result = check_parity_gate(
        mlx_metrics,
        baseline,
        max_drop_schema_pp=args.max_drop_schema_pp,
        max_drop_first_tool_pp=args.max_drop_first_tool_pp,
        max_drop_nested_json_pp=args.max_drop_nested_json_pp,
    )
    print(format_parity_summary(result, args.mlx_model_path.name))
    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(
            json.dumps(asdict(result), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
