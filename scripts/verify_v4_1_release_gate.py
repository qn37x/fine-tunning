#!/usr/bin/env python3
"""Pre-training v4.1 Release Gate with Qwen/Qwen3.5-2B tokenizer & chat_template dry-run.

Verifies all 7 hard release-gate invariants across v4.1 MLX JSONL exports:
  1. 0 Jinja crashes rendering with Qwen/Qwen3.5-2B chat_template.jinja
  2. 0 empty <think> blocks (<think>\\s*</think>)
  3. 0 truncations (> 4096 exact Qwen3.5-2B tokens)
  4. PyArrow schema OK (pyarrow.json.read_json succeeds on every export)
  5. Exactly 1 canonical schema per tool (tool definitions + canonical tool responses)
  6. Cross-split TF-IDF cosine leakage < 0.40
  7. P(empty | list_today_tasks) <= 35%
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import jinja2

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from contracts_v4_1 import (  # noqa: E402
    CANONICAL_TASK_ITEM_SCHEMAS,
    CANONICAL_TOOL_RESPONSES,
    TOOL_SPECS_V4_1,
)

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-2B"
DEFAULT_EXPORTS_DIR = Path("generated/v4_1/exports")
EMPTY_THINK_RE = re.compile(r"<think>\s*</think>", re.S)
TOKEN_WORD_RE = re.compile(r"(?u)\b\w\w+\b")

CANONICAL_TOOL_DEF_JSON: dict[str, str] = {
    spec["function"]["name"]: json.dumps(spec, sort_keys=True, ensure_ascii=False)
    for spec in TOOL_SPECS_V4_1
}


@dataclass
class GateReport:
    model_id: str
    files_checked: int
    rows_checked: int
    jinja_crashes: int = 0
    empty_think_count: int = 0
    truncations_gt_max: int = 0
    max_tokens_limit: int = 4096
    max_tokens_observed: int = 0
    p95_tokens: int = 0
    p99_tokens: int = 0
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
    """Apply the v4.1 training patch preventing empty <think>\\n\\n</think> when enable_thinking=False."""
    old_cond = "{%- if loop.index0 > ns.last_query_index %}"
    new_cond = "{%- if loop.index0 > ns.last_query_index and (enable_thinking is not defined or enable_thinking is true) %}"
    if old_cond in template_src and new_cond not in template_src:
        return template_src.replace(old_cond, new_cond, 1)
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


def _tfidf_terms(text: str) -> list[str]:
    words = TOKEN_WORD_RE.findall(text.lower())
    terms = list(words)
    for i in range(len(words) - 1):
        terms.append(f"{words[i]} {words[i + 1]}")
    return terms


def compute_cross_split_cosine_leaks(
    items: list[tuple[str, str, int, str]],
    threshold: float,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute TF-IDF(1,2) cosine similarity across different splits without sklearn dependency."""
    n = len(items)
    if n < 2:
        return 0.0, []

    doc_tfs: list[Counter[str]] = []
    df: Counter[str] = Counter()
    for _, _, _, text in items:
        tf = Counter(_tfidf_terms(text))
        doc_tfs.append(tf)
        for term in tf:
            df[term] += 1

    # Smooth IDF matching scikit-learn's TfidfVectorizer(smooth_idf=True, sublinear_tf=False)
    idf: dict[str, float] = {
        term: math.log((1.0 + n) / (1.0 + freq)) + 1.0 for term, freq in df.items()
    }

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


def verify_pyarrow_file(path: Path) -> str | None:
    try:
        import pyarrow.json as paj  # type: ignore[import-not-found]

        paj.read_json(path)
        return None
    except Exception as exc:
        return str(exc)


def collect_jsonl_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(p.rglob("*.jsonl")))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"Path not found: {p}")
    return files


def run_release_gate(
    files: list[Path],
    *,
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

    report = GateReport(
        model_id=model_id,
        files_checked=len(files),
        rows_checked=0,
        max_tokens_limit=max_tokens,
        cosine_leakage_threshold=max_cosine_leakage,
        max_empty_today_tasks_prob=max_empty_today_tasks_prob,
    )

    token_lengths: list[int] = []
    tool_def_schemas: dict[str, set[str]] = defaultdict(set)
    stage_split_items: dict[str, list[tuple[str, str, int, str]]] = defaultdict(list)

    for fp in files:
        pa_err = verify_pyarrow_file(fp)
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

            # 1) Canonical tool definition schemas (1 unique canonical schema per tool)
            for tool_def in row.get("tools") or []:
                fn = tool_def.get("function") or {}
                tname = fn.get("name", "<unnamed>")
                canon_str = json.dumps(tool_def, sort_keys=True, ensure_ascii=False)
                tool_def_schemas[tname].add(canon_str)
                expected_str = CANONICAL_TOOL_DEF_JSON.get(tname)
                if expected_str is None or canon_str != expected_str:
                    report.canonical_tool_def_violations += 1
                    if len(report.errors) < 100:
                        report.errors.append(
                            f"non_canonical_tool_def:{fp.name}:{ln}:{tname}"
                        )

            # 2) Canonical tool responses + P(empty | list_today_tasks)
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
                                if (
                                    isinstance(item, dict)
                                    and frozenset(item.keys()) not in allowed_item_schemas
                                ):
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

            # 3) Qwen3.5-2B chat_template.jinja dry-run + empty <think> + exact token count
            try:
                msgs = parse_tool_call_args_for_jinja(row.get("messages") or [])
                kwargs = dict(row.get("chat_template_kwargs") or {})
                kwargs["enable_thinking"] = False
                rendered = template.render(
                    messages=msgs,
                    tools=row.get("tools") or None,
                    add_generation_prompt=False,
                    **kwargs,
                )
            except Exception as exc:
                report.jinja_crashes += 1
                if len(report.errors) < 100:
                    report.errors.append(f"jinja_crash:{fp.name}:{ln}:{exc}")
                continue

            if EMPTY_THINK_RE.search(rendered):
                report.empty_think_count += 1
                if len(report.errors) < 100:
                    report.errors.append(f"empty_think:{fp.name}:{ln}")

            n_tok = count_tokens(encoder, rendered)
            token_lengths.append(n_tok)
            if n_tok > max_tokens:
                report.truncations_gt_max += 1
                if len(report.errors) < 100:
                    report.errors.append(f"truncation_gt_{max_tokens}:{fp.name}:{ln}:{n_tok}")

            user_txt = extract_user_text(row)
            if user_txt and not user_txt.startswith("Batch "):
                stage_split_items[stage].append((split, fp.name, ln, user_txt))

    # Aggregate token length stats
    if token_lengths:
        sorted_lens = sorted(token_lengths)
        report.max_tokens_observed = sorted_lens[-1]
        report.p95_tokens = sorted_lens[min(len(sorted_lens) - 1, int(0.95 * len(sorted_lens)))]
        report.p99_tokens = sorted_lens[min(len(sorted_lens) - 1, int(0.99 * len(sorted_lens)))]

    # Check tool definition uniqueness (exactly 1 schema per tool)
    report.tool_def_schema_counts = {k: len(v) for k, v in sorted(tool_def_schemas.items())}
    for tname, count in report.tool_def_schema_counts.items():
        if count != 1:
            report.canonical_tool_def_violations += 1
            report.errors.append(f"multiple_tool_schemas:{tname}:{count}")

    # Cross-split cosine leakage per stage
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

    # P(empty | list_today_tasks)
    if report.list_today_tasks_total > 0:
        report.p_empty_given_list_today_tasks = round(
            report.list_today_tasks_empty / report.list_today_tasks_total, 4
        )
    else:
        report.p_empty_given_list_today_tasks = 0.0

    report.checks = {
        "jinja_crashes_zero": report.jinja_crashes == 0,
        "empty_think_zero": report.empty_think_count == 0,
        "truncations_zero": report.truncations_gt_max == 0,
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
    }
    report.passed = all(report.checks.values())
    return report


def format_report_summary(report: GateReport) -> str:
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"=== Livii v4.1 Release Gate [{status}] ===",
        f"Model artifacts : {report.model_id}",
        f"Files / rows    : {report.files_checked} file(s) / {report.rows_checked} row(s)",
        "",
        f"[{'PASS' if report.checks['jinja_crashes_zero'] else 'FAIL'}] Jinja crashes                : {report.jinja_crashes} (required: 0)",
        f"[{'PASS' if report.checks['empty_think_zero'] else 'FAIL'}] Empty <think> blocks         : {report.empty_think_count} (required: 0)",
        f"[{'PASS' if report.checks['truncations_zero'] else 'FAIL'}] Truncations > {report.max_tokens_limit:<4d}           : {report.truncations_gt_max} (max={report.max_tokens_observed}, p95={report.p95_tokens}, p99={report.p99_tokens})",
        f"[{'PASS' if report.checks['pyarrow_ok'] else 'FAIL'}] PyArrow JSONL validation     : {report.pyarrow_failures} failure(s) (required: 0)",
        f"[{'PASS' if report.checks['single_canonical_tool_schema'] else 'FAIL'}] Single canonical tool schema : def_violations={report.canonical_tool_def_violations}, resp_violations={report.canonical_tool_resp_violations}",
        f"[{'PASS' if report.checks['cosine_leakage_below_threshold'] else 'FAIL'}] Cross-split cosine leakage   : max={report.max_cross_split_cosine:.4f}, pairs>={report.cosine_leakage_threshold:.2f}: {report.cosine_leakage_pairs_count} (required: < {report.cosine_leakage_threshold:.2f})",
        f"[{'PASS' if report.checks['p_empty_list_today_tasks_ok'] else 'FAIL'}] P(empty | list_today_tasks)  : {report.p_empty_given_list_today_tasks * 100:.2f}% ({report.list_today_tasks_empty}/{report.list_today_tasks_total}, required: <= {report.max_empty_today_tasks_prob * 100:.1f}%)",
    ]
    if report.top_cosine_leaks:
        lines.append("")
        lines.append(f"Top cross-split cosine leaks (>= {report.cosine_leakage_threshold:.2f}):")
        for leak in report.top_cosine_leaks[:10]:
            lines.append(
                f"  - [{leak['stage']}] cos={leak['cosine']:.4f} | {leak['a']} <-> {leak['b']}"
            )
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
        description="Run Qwen3.5-2B tokenizer + chat_template dry-run and v4.1 release gate checks."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=[DEFAULT_EXPORTS_DIR],
        help="JSONL files or directories to verify (default: generated/v4_1/exports).",
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help="Hugging Face model repo for tokenizer.json and chat_template.jinja.",
    )
    parser.add_argument(
        "--tokenizer-json",
        type=Path,
        default=None,
        help="Optional local path to tokenizer.json (skips HF download).",
    )
    parser.add_argument(
        "--chat-template",
        type=Path,
        default=None,
        help="Optional local path to chat_template.jinja (skips HF download).",
    )
    parser.add_argument(
        "--no-patch-template",
        action="store_true",
        help="Evaluate raw unpatched chat_template.jinja without the v4.1 no-think patch.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Maximum allowed token count per example (default: 4096).",
    )
    parser.add_argument(
        "--max-cosine-leakage",
        type=float,
        default=0.40,
        help="Strict upper bound for cross-split TF-IDF cosine similarity (default: 0.40).",
    )
    parser.add_argument(
        "--max-empty-today-tasks-prob",
        type=float,
        default=0.35,
        help="Maximum allowed P(empty | list_today_tasks) (default: 0.35).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full JSON gate report.",
    )
    args = parser.parse_args(argv)

    files = collect_jsonl_files(args.paths)
    if not files:
        print("ERROR: No .jsonl files found to verify.", file=sys.stderr)
        return 1

    report = run_release_gate(
        files,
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
