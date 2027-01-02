#!/usr/bin/env python3
"""Pre-training Livii v1 Release Gate with Qwen/Qwen3.5-2B tokenizer & chat_template dry-run.

Verifies all hard release-gate invariants across v1 MLX JSONL exports (and optional DPO pairs):
  1. 0 Jinja crashes rendering with Qwen/Qwen3.5-2B patched no-think chat_template.jinja
  2. 0 <think> / </think> leaks
  3. 0 truncations (all exact Qwen3.5-2B token counts < 4096, trunc=0), reporting p50/p95/p99/max
  4. PyArrow schema OK (pyarrow.json.read_json succeeds on every export & DPO file)
  5. Single canonical tool schema per tool (tool definitions + canonical tool responses)
  6. Cross-split TF-IDF (1,2) cosine leakage < 0.40
  7. P(empty | list_today_tasks) <= 35%
  8. Optional --dpo-pairs validation (schema, PyArrow, Jinja render, token budget, chosen vs rejected)
"""

from __future__ import annotations

import argparse
import copy
import fnmatch
import json
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import jinja2

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from contracts_v1 import (  # noqa: E402
    CANONICAL_TASK_ITEM_SCHEMAS,
    CANONICAL_TOOL_RESPONSES,
    TOOL_SPECS_V1,
)
from qa_gate_v1 import (  # noqa: E402
    _tfidf_ngrams_1_2,
    check_dpo_pair_record,
    verify_pyarrow,
)

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-2B"
DEFAULT_EXPORTS_DIR = Path("generated/v1/exports")
THINK_LEAK_RE = re.compile(r"</?think>", re.I)

CANONICAL_TOOL_DEF_JSON: dict[str, str] = {
    spec["function"]["name"]: json.dumps(spec, sort_keys=True, ensure_ascii=False)
    for spec in TOOL_SPECS_V1
}


@dataclass
class GateReport:
    model_id: str
    files_checked: int
    rows_checked: int
    dpo_files_checked: int = 0
    dpo_rows_checked: int = 0
    dpo_failures: int = 0
    jinja_crashes: int = 0
    think_leaks: int = 0
    truncations: int = 0
    max_tokens_limit: int = 4096
    p50_tokens: int = 0
    p95_tokens: int = 0
    p99_tokens: int = 0
    max_tokens_observed: int = 0
    pyarrow_failures: int = 0
    canonical_tool_def_violations: int = 0
    canonical_tool_resp_violations: int = 0
    tool_def_schema_counts: dict[str, int] = field(default_factory=dict)
    max_cross_split_cosine: float = 0.0
    cosine_leakage_threshold: float = 0.40
    cosine_leakage_pairs_count: int = 0
    list_today_tasks_total: int = 0
    list_today_tasks_empty: int = 0
    p_empty_given_list_today_tasks: float = 0.0
    max_empty_today_tasks_prob: float = 0.35
    passed: bool = False
    checks: dict[str, bool] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    top_cosine_leaks: list[dict[str, Any]] = field(default_factory=list)


def parse_tool_call_args_for_jinja(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert function.arguments from JSON str (PyArrow export) to dict for Qwen3.5 Jinja."""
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


def patch_qwen35_no_think_template(template_src: str) -> str:
    """Patch Qwen3.5 chat_template.jinja to suppress empty <think> blocks when enable_thinking=False."""
    old_cond = "{%- if loop.index0 > ns.last_query_index %}"
    new_cond = "{%- if loop.index0 > ns.last_query_index and (enable_thinking is not defined or enable_thinking is true) %}"
    if old_cond in template_src and new_cond not in template_src:
        return template_src.replace(old_cond, new_cond)
    return template_src


def build_jinja_template(template_src: str) -> jinja2.Template:
    env = jinja2.Environment(autoescape=False)

    def _raise_exception(msg: str) -> None:
        raise jinja2.TemplateError(str(msg))

    env.globals["raise_exception"] = _raise_exception
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    return env.from_string(template_src)


def load_tokenizer_encoder(tokenizer_json_path: Path) -> Any:
    """Load tokenizer.json compatible with both tokenizers 0.x and 1.x APIs."""
    from tokenizers import Tokenizer  # type: ignore[import-not-found]

    raw_tok = Tokenizer.from_file(str(tokenizer_json_path))
    if hasattr(raw_tok, "compile") and not hasattr(raw_tok, "encode"):
        return raw_tok.compile()
    return raw_tok


def count_tokens(encoder: Any, text: str) -> int:
    try:
        enc = encoder.encode(text, add_special_tokens=False)
    except TypeError:
        enc = encoder.encode(text)
    return len(enc.ids)


def resolve_hf_artifacts(
    model_id: str,
    tokenizer_json: Path | None,
    chat_template: Path | None,
) -> tuple[Path, Path]:
    if tokenizer_json and chat_template:
        return tokenizer_json, chat_template
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    tok_p = tokenizer_json or Path(hf_hub_download(model_id, "tokenizer.json"))
    tpl_p = chat_template or Path(hf_hub_download(model_id, "chat_template.jinja"))
    return tok_p, tpl_p


def extract_user_text(rec: dict[str, Any]) -> str:
    parts: list[str] = []
    for m in rec.get("messages", []):
        if m.get("role") == "user":
            c = m.get("content", "")
            if isinstance(c, list):
                parts.append(
                    " ".join(
                        p.get("text", "")
                        for p in c
                        if isinstance(p, dict) and p.get("type") == "text"
                    )
                )
            elif isinstance(c, str):
                parts.append(c)
    return " ".join(parts).strip()


def infer_split(path: Path) -> str:
    name = path.name.lower()
    if "valid" in name or "val" in name:
        return "valid"
    if "test" in name or "ood" in name:
        return "test_ood"
    return "train"


def infer_stage(path: Path) -> str:
    name = path.name.lower()
    if "vlm" in name or "stage2" in name:
        return "vlm"
    return "text"


def compute_cross_split_cosine_leaks(
    items: list[tuple[str, str, int, str]],
    threshold: float,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute max cross-split TF-IDF(1,2) cosine and any leaking pairs >= threshold."""
    import math
    from collections import Counter

    n = len(items)
    if n < 2:
        return 0.0, []

    doc_tfs: list[Counter[str]] = []
    df: Counter[str] = Counter()
    for _, _, _, text in items:
        tf = _tfidf_ngrams_1_2(text)
        doc_tfs.append(tf)
        for term in tf:
            df[term] += 1

    idf = {term: math.log((1.0 + n) / (1.0 + freq)) + 1.0 for term, freq in df.items()}
    vectors: list[dict[str, float]] = []
    postings: dict[str, list[tuple[int, float]]] = defaultdict(list)

    for idx, tf in enumerate(doc_tfs):
        if not tf:
            vectors.append({})
            continue
        vec = {term: count * idf[term] for term, count in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0.0:
            inv_norm = 1.0 / norm
            vec = {term: val * inv_norm for term, val in vec.items()}
        vectors.append(vec)
        for term, weight in vec.items():
            postings[term].append((idx, weight))

    max_sim = 0.0
    leaks: list[dict[str, Any]] = []
    for i in range(n):
        sp_i, f_i, ln_i, txt_i = items[i]
        vec_i = vectors[i]
        if not vec_i:
            continue
        dots: dict[int, float] = defaultdict(float)
        for term, w_i in vec_i.items():
            for j, w_j in postings[term]:
                if j > i and items[j][0] != sp_i:
                    dots[j] += w_i * w_j
        for j, sim in dots.items():
            if sim > max_sim:
                max_sim = sim
            if sim >= threshold:
                sp_j, f_j, ln_j, txt_j = items[j]
                leaks.append(
                    {
                        "cosine": round(sim, 4),
                        "a": f"{f_i}:{ln_i} ({sp_i})",
                        "b": f"{f_j}:{ln_j} ({sp_j})",
                        "a_snippet": txt_i[:120],
                        "b_snippet": txt_j[:120],
                    }
                )

    leaks.sort(key=lambda x: x["cosine"], reverse=True)
    return max_sim, leaks


def collect_jsonl_files(paths: list[Path], *, exclude_dpo: bool = True) -> list[Path]:
    """Collect JSONL files from paths, excluding *dpo*.jsonl when scanning directories by default."""
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            for fp in sorted(p.rglob("*.jsonl")):
                if exclude_dpo and fnmatch.fnmatch(fp.name.lower(), "*dpo*.jsonl"):
                    continue
                files.append(fp)
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"Path not found: {p}")
    return files


def _percentile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, int(q * (len(sorted_vals) - 1)))
    return sorted_vals[idx]


def _render_and_count(
    template: jinja2.Template,
    encoder: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    kwargs: dict[str, Any],
) -> tuple[str, int]:
    parsed_msgs = parse_tool_call_args_for_jinja(messages)
    render_kwargs = dict(kwargs)
    render_kwargs["enable_thinking"] = False
    rendered = template.render(
        messages=parsed_msgs,
        tools=tools or None,
        add_generation_prompt=False,
        **render_kwargs,
    )
    return rendered, count_tokens(encoder, rendered)


def _has_equal_first_assistant_turn(chosen: Any, rejected: Any) -> bool:
    """Return True when both sides are non-empty assistant turn lists with identical turn[0]."""
    return (
        isinstance(chosen, list)
        and isinstance(rejected, list)
        and bool(chosen)
        and bool(rejected)
        and isinstance(chosen[0], dict)
        and isinstance(rejected[0], dict)
        and chosen[0].get("role") == "assistant"
        and rejected[0].get("role") == "assistant"
        and chosen[0] == rejected[0]
    )


def run_release_gate(
    files: list[Path],
    *,
    dpo_pairs: list[Path] | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    tokenizer_json: Path | None = None,
    chat_template: Path | None = None,
    patch_no_think: bool = True,
    max_tokens: int = 4096,
    max_cosine_leakage: float = 0.40,
    max_empty_today_tasks_prob: float = 0.35,
) -> GateReport:
    tok_path, tpl_path = resolve_hf_artifacts(model_id, tokenizer_json, chat_template)
    encoder = load_tokenizer_encoder(tok_path)
    tpl_src = tpl_path.read_text(encoding="utf-8")
    if patch_no_think:
        tpl_src = patch_qwen35_no_think_template(tpl_src)
    template = build_jinja_template(tpl_src)

    dpo_file_list = collect_jsonl_files(dpo_pairs, exclude_dpo=False) if dpo_pairs else []
    report = GateReport(
        model_id=model_id,
        files_checked=len(files),
        rows_checked=0,
        dpo_files_checked=len(dpo_file_list),
        max_tokens_limit=max_tokens,
        cosine_leakage_threshold=max_cosine_leakage,
        max_empty_today_tasks_prob=max_empty_today_tasks_prob,
    )

    token_lengths: list[int] = []
    tool_def_schemas: dict[str, set[str]] = defaultdict(set)
    stage_split_items: dict[str, list[tuple[str, str, int, str]]] = defaultdict(list)

    for fp in files:
        pa_err = verify_pyarrow(fp)
        if pa_err is not None:
            report.pyarrow_failures += 1
            report.errors.append(f"pyarrow_fail:{fp.name}:{pa_err}")

        split = infer_split(fp)
        stage = infer_stage(fp)

        for ln, raw_line in enumerate(fp.read_text(encoding="utf-8").splitlines(), 1):
            if not raw_line.strip():
                continue
            report.rows_checked += 1
            try:
                row = json.loads(raw_line)
            except Exception as exc:
                report.jinja_crashes += 1
                report.errors.append(f"json_decode_fail:{fp.name}:{ln}:{exc}")
                continue

            for tool_def in row.get("tools") or []:
                fn = tool_def.get("function") or {}
                tname = fn.get("name", "<unnamed>")
                canon_str = json.dumps(tool_def, sort_keys=True, ensure_ascii=False)
                tool_def_schemas[tname].add(canon_str)
                expected_str = CANONICAL_TOOL_DEF_JSON.get(tname)
                if expected_str is None or canon_str != expected_str:
                    report.canonical_tool_def_violations += 1
                    if len(report.errors) < 100:
                        report.errors.append(f"non_canonical_tool_def:{fp.name}:{ln}:{tname}")

            for msg in row.get("messages") or []:
                if msg.get("role") != "tool":
                    continue
                tname = msg.get("name", "")
                raw_content = msg.get("content", "{}")
                if isinstance(raw_content, list):
                    raw_content = " ".join(
                        p.get("text", "")
                        for p in raw_content
                        if isinstance(p, dict) and p.get("type") == "text"
                    )
                try:
                    resp = json.loads(raw_content) if isinstance(raw_content, str) else raw_content
                except Exception as exc:
                    report.canonical_tool_resp_violations += 1
                    if len(report.errors) < 100:
                        report.errors.append(f"invalid_tool_resp_json:{fp.name}:{ln}:{tname}:{exc}")
                    continue

                if isinstance(resp, dict):
                    keys = frozenset(resp.keys())
                    if keys != frozenset({"error"}):
                        if tname in CANONICAL_TOOL_RESPONSES and keys not in CANONICAL_TOOL_RESPONSES[tname]:
                            report.canonical_tool_resp_violations += 1
                            if len(report.errors) < 100:
                                report.errors.append(
                                    f"non_canonical_tool_resp:{fp.name}:{ln}:{tname}:{sorted(keys)}"
                                )
                        if tname in CANONICAL_TASK_ITEM_SCHEMAS:
                            allowed_item_schemas = CANONICAL_TASK_ITEM_SCHEMAS[tname]
                            for item in resp.get("tasks", []):
                                if isinstance(item, dict) and frozenset(item.keys()) not in allowed_item_schemas:
                                    report.canonical_tool_resp_violations += 1
                                    if len(report.errors) < 100:
                                        report.errors.append(
                                            f"non_canonical_task_item:{fp.name}:{ln}:{tname}:{sorted(item.keys())}"
                                        )
                        if tname == "list_today_tasks":
                            report.list_today_tasks_total += 1
                            task_count = resp.get("taskCount")
                            tasks_list = resp.get("tasks", [])
                            if (isinstance(task_count, int) and task_count == 0) or (
                                task_count is None and isinstance(tasks_list, list) and len(tasks_list) == 0
                            ):
                                report.list_today_tasks_empty += 1

            try:
                rendered, n_tok = _render_and_count(
                    template,
                    encoder,
                    row.get("messages") or [],
                    row.get("tools") or None,
                    dict(row.get("chat_template_kwargs") or {}),
                )
            except Exception as exc:
                report.jinja_crashes += 1
                if len(report.errors) < 100:
                    report.errors.append(f"jinja_crash:{fp.name}:{ln}:{exc}")
                continue

            if THINK_LEAK_RE.search(rendered) or THINK_LEAK_RE.search(json.dumps(row.get("messages") or [], ensure_ascii=False)):
                report.think_leaks += 1
                if len(report.errors) < 100:
                    report.errors.append(f"think_leak:{fp.name}:{ln}")

            token_lengths.append(n_tok)
            if n_tok >= max_tokens:
                report.truncations += 1
                if len(report.errors) < 100:
                    report.errors.append(f"truncation_ge_{max_tokens}:{fp.name}:{ln}:{n_tok}")

            user_txt = extract_user_text(row)
            if user_txt and not user_txt.startswith("Batch "):
                stage_split_items[stage].append((split, fp.name, ln, user_txt))

    for dpo_fp in dpo_file_list:
        pa_err = verify_pyarrow(dpo_fp)
        if pa_err is not None:
            report.pyarrow_failures += 1
            report.dpo_failures += 1
            report.errors.append(f"dpo_pyarrow_fail:{dpo_fp.name}:{pa_err}")

        for ln, raw_line in enumerate(dpo_fp.read_text(encoding="utf-8").splitlines(), 1):
            if not raw_line.strip():
                continue
            report.dpo_rows_checked += 1
            try:
                dpo_row = json.loads(raw_line)
            except Exception as exc:
                report.dpo_failures += 1
                report.errors.append(f"dpo_json_decode_fail:{dpo_fp.name}:{ln}:{exc}")
                continue

            dpo_errs = check_dpo_pair_record(dpo_row, is_export=True, check_read_order=True)
            if _has_equal_first_assistant_turn(dpo_row.get("chosen"), dpo_row.get("rejected")):
                dpo_errs.append("dpo_chosen_first_turn_equals_rejected")
            if dpo_errs:
                report.dpo_failures += 1
                for e in dpo_errs[:5]:
                    if len(report.errors) < 100:
                        report.errors.append(f"dpo_fail:{dpo_fp.name}:{ln}:{e}")

            prompt = dpo_row.get("prompt")
            prefix = (
                list(prompt)
                if isinstance(prompt, list)
                else ([{"role": "user", "content": prompt}] if isinstance(prompt, str) else [])
            )
            for side_name in ("chosen", "rejected"):
                side = dpo_row.get(side_name)
                side_msgs = (
                    list(side)
                    if isinstance(side, list)
                    else ([{"role": "assistant", "content": side}] if isinstance(side, str) else [])
                )
                full_msgs = side_msgs if (side_msgs and side_msgs[0].get("role") == "system") else (prefix + side_msgs)
                if not full_msgs:
                    continue
                try:
                    rendered, n_tok = _render_and_count(
                        template,
                        encoder,
                        full_msgs,
                        dpo_row.get("tools") or None,
                        dict(dpo_row.get("chat_template_kwargs") or {}),
                    )
                except Exception as exc:
                    report.jinja_crashes += 1
                    report.dpo_failures += 1
                    if len(report.errors) < 100:
                        report.errors.append(f"dpo_jinja_crash:{dpo_fp.name}:{ln}:{side_name}:{exc}")
                    continue
                if side_name == "chosen" and THINK_LEAK_RE.search(rendered):
                    report.think_leaks += 1
                    report.dpo_failures += 1
                    if len(report.errors) < 100:
                        report.errors.append(f"dpo_think_leak:{dpo_fp.name}:{ln}:{side_name}")
                token_lengths.append(n_tok)
                if n_tok >= max_tokens:
                    report.truncations += 1
                    report.dpo_failures += 1
                    if len(report.errors) < 100:
                        report.errors.append(f"dpo_truncation_ge_{max_tokens}:{dpo_fp.name}:{ln}:{side_name}:{n_tok}")

    if token_lengths:
        sorted_lens = sorted(token_lengths)
        report.p50_tokens = _percentile(sorted_lens, 0.50)
        report.p95_tokens = _percentile(sorted_lens, 0.95)
        report.p99_tokens = _percentile(sorted_lens, 0.99)
        report.max_tokens_observed = sorted_lens[-1]

    report.tool_def_schema_counts = {k: len(v) for k, v in sorted(tool_def_schemas.items())}
    for tname, count in report.tool_def_schema_counts.items():
        if count != 1:
            report.canonical_tool_def_violations += 1
            report.errors.append(f"multiple_tool_schemas:{tname}:{count}")

    all_leaks: list[dict[str, Any]] = []
    max_cos = 0.0
    for stage, items in stage_split_items.items():
        stage_max, stage_leaks = compute_cross_split_cosine_leaks(items, max_cosine_leakage)
        if stage_max > max_cos:
            max_cos = stage_max
        for leak in stage_leaks:
            leak["stage"] = stage
            all_leaks.append(leak)
    all_leaks.sort(key=lambda x: x["cosine"], reverse=True)
    report.max_cross_split_cosine = round(max_cos, 4)
    report.cosine_leakage_pairs_count = len(all_leaks)
    report.top_cosine_leaks = all_leaks[:20]

    if report.list_today_tasks_total > 0:
        report.p_empty_given_list_today_tasks = round(
            report.list_today_tasks_empty / report.list_today_tasks_total, 4
        )

    report.checks = {
        "jinja_crashes_zero": report.jinja_crashes == 0,
        "think_leaks_zero": report.think_leaks == 0,
        "truncations_zero": report.truncations == 0,
        "pyarrow_ok": report.pyarrow_failures == 0,
        "single_canonical_tool_schema": (
            report.canonical_tool_def_violations == 0
            and report.canonical_tool_resp_violations == 0
        ),
        "cosine_leakage_below_threshold": (
            report.max_cross_split_cosine < max_cosine_leakage
            and report.cosine_leakage_pairs_count == 0
        ),
        "p_empty_list_today_tasks_ok": (
            report.p_empty_given_list_today_tasks <= max_empty_today_tasks_prob
        ),
        "dpo_pairs_ok": report.dpo_failures == 0,
    }
    report.passed = all(report.checks.values())
    return report


def format_report_summary(report: GateReport) -> str:
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"=== Livii v1 Release Gate [{status}] ===",
        f"Model artifacts : {report.model_id}",
        f"Files / rows    : {report.files_checked} file(s) / {report.rows_checked} SFT row(s), {report.dpo_files_checked} DPO file(s) / {report.dpo_rows_checked} DPO row(s)",
        "",
        f"[{'PASS' if report.checks['jinja_crashes_zero'] else 'FAIL'}] Jinja crashes                : {report.jinja_crashes} (required: 0)",
        f"[{'PASS' if report.checks['think_leaks_zero'] else 'FAIL'}] <think> leaks                : {report.think_leaks} (required: 0)",
        f"[{'PASS' if report.checks['truncations_zero'] else 'FAIL'}] Exact tokens < {report.max_tokens_limit:<4d}          : trunc={report.truncations} (p50={report.p50_tokens}, p95={report.p95_tokens}, p99={report.p99_tokens}, max={report.max_tokens_observed})",
        f"[{'PASS' if report.checks['pyarrow_ok'] else 'FAIL'}] PyArrow JSONL validation     : {report.pyarrow_failures} failure(s) (required: 0)",
        f"[{'PASS' if report.checks['single_canonical_tool_schema'] else 'FAIL'}] Single canonical tool schema : def_violations={report.canonical_tool_def_violations}, resp_violations={report.canonical_tool_resp_violations}",
        f"[{'PASS' if report.checks['cosine_leakage_below_threshold'] else 'FAIL'}] Cross-split cosine leakage   : max={report.max_cross_split_cosine:.4f}, pairs>={report.cosine_leakage_threshold:.2f}: {report.cosine_leakage_pairs_count} (required: < {report.cosine_leakage_threshold:.2f})",
        f"[{'PASS' if report.checks['p_empty_list_today_tasks_ok'] else 'FAIL'}] P(empty | list_today_tasks)  : {report.p_empty_given_list_today_tasks * 100:.2f}% ({report.list_today_tasks_empty}/{report.list_today_tasks_total}, required: <= {report.max_empty_today_tasks_prob * 100:.1f}%)",
        f"[{'PASS' if report.checks['dpo_pairs_ok'] else 'FAIL'}] DPO pairs validation         : {report.dpo_failures} failure(s) across {report.dpo_rows_checked} pair(s)",
    ]
    if report.top_cosine_leaks:
        lines.append("")
        lines.append(f"Top cross-split cosine leaks (>= {report.cosine_leakage_threshold:.2f}):")
        for leak in report.top_cosine_leaks[:10]:
            lines.append(f"  - [{leak['stage']}] cos={leak['cosine']:.4f} | {leak['a']} <-> {leak['b']}")
            lines.append(f"      A: {leak['a_snippet']}")
            lines.append(f"      B: {leak['b_snippet']}")
    if report.errors:
        lines.append("")
        lines.append(f"First {min(20, len(report.errors))} error(s):")
        for err in report.errors[:20]:
            lines.append(f"  - {err}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Qwen3.5-2B tokenizer + chat_template dry-run and Livii v1 release gate checks."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=[DEFAULT_EXPORTS_DIR],
        help="JSONL files or directories to verify (default: generated/v1/exports).",
    )
    parser.add_argument(
        "--dpo-pairs",
        nargs="+",
        type=Path,
        default=None,
        help="Optional DPO pair JSONL files or directories to validate.",
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--tokenizer-json", type=Path, default=None)
    parser.add_argument("--chat-template", type=Path, default=None)
    parser.add_argument("--no-patch-template", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-cosine-leakage", type=float, default=0.40)
    parser.add_argument("--max-empty-today-tasks-prob", type=float, default=0.35)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    files = collect_jsonl_files(args.paths)
    if not files:
        print("ERROR: No .jsonl files found to verify.", file=sys.stderr)
        return 1

    report = run_release_gate(
        files,
        dpo_pairs=args.dpo_pairs,
        model_id=args.model_id,
        tokenizer_json=args.tokenizer_json,
        chat_template=args.chat_template,
        patch_no_think=not args.no_patch_template,
        max_tokens=args.max_tokens,
        max_cosine_leakage=args.max_cosine_leakage,
        max_empty_today_tasks_prob=args.max_empty_today_tasks_prob,
    )
    print(format_report_summary(report))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(asdict(report), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
