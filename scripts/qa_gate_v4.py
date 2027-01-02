#!/usr/bin/env python3
"""Strict pre-merge QA gate for v4.1 staged batches and homogeneous MLX exports."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from contracts_v4_1 import CANONICAL_TASK_ITEM_SCHEMAS, CANONICAL_TOOL_RESPONSES  # noqa: E402
from contracts_v4_2 import CANONICAL_READ_RANK  # noqa: E402

ALLOWED_CAL_OPS = {"create_event", "update_event", "delete_event", "link_task"}

ALLOWED_SPLITS = {"train", "valid", "test_ood"}
ALLOWED_LANGS = {"en-US", "es-MX"}
ALLOWED_HEXES = {"#C7E2F0", "#D7E7D0", "#FFF8E7", "#F4E9B8", "#F5D6C3", "#D6ECFF", "#FBF6E2"}
WEEKDAYS_EN = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
SYS_DATE_RE = re.compile(r"CURRENT TIME:\s*([A-Za-z]+),\s+([A-Za-z]+\s+\d{1,2},\s+\d{4})")
FORBIDDEN_RE = re.compile(r"\b(?:neblii|gemma)\b|</?think>", re.I)


def _extract_user_text(rec: dict[str, Any]) -> str:
    parts: list[str] = []
    for m in rec.get("messages", []):
        if m.get("role") == "user":
            c = m.get("content", "")
            if isinstance(c, list):
                parts.append(" ".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text"))
            elif isinstance(c, str):
                parts.append(c)
    return " ".join(parts).strip()


def _extract_final_assistant(rec: dict[str, Any]) -> str:
    for m in reversed(rec.get("messages", [])):
        if m.get("role") == "assistant" and not m.get("tool_calls"):
            c = m.get("content", "")
            if isinstance(c, list):
                return " ".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text").strip()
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
    toks = re.findall(r"[a-záéíóúñü0-9]+", text.lower())
    if len(toks) < n:
        return set(toks)
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


TFIDF_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def _tfidf_ngrams_1_2(text: str) -> Counter[str]:
    toks = TFIDF_TOKEN_RE.findall(text.lower())
    counts: Counter[str] = Counter(toks)
    for i in range(len(toks) - 1):
        counts[f"{toks[i]} {toks[i + 1]}"] += 1
    return counts


def _find_tfidf_semantic_leaks(
    split_records: list[tuple[str, str, int, str, set[Any]]],
    threshold: float = 0.40,
) -> list[tuple[str, int, list[str]]]:
    """Check TF-IDF (ngram_range=(1,2)) cosine similarity between train and valid/test_ood."""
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
    if n_docs == 0:
        return []

    idf = {term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0 for term, freq in df.items()}

    train_meta: list[tuple[str, int]] = []
    inverted_train: dict[str, list[tuple[int, float]]] = defaultdict(list)
    eval_vecs: list[tuple[str, str, int, dict[str, float]]] = []

    for sp, fp, ln, tf in docs:
        weights = {term: cnt * idf[term] for term, cnt in tf.items()}
        norm = math.sqrt(sum(w * w for w in weights.values()))
        if norm == 0.0:
            continue
        vec = {term: w / norm for term, w in weights.items()}
        if sp == "train":
            t_idx = len(train_meta)
            train_meta.append((fp, ln))
            for term, val in vec.items():
                inverted_train[term].append((t_idx, val))
        elif sp in ("valid", "test_ood"):
            eval_vecs.append((sp, fp, ln, vec))

    leaks: list[tuple[str, int, list[str]]] = []
    for sp, fp, ln, vec in eval_vecs:
        scores: dict[int, float] = defaultdict(float)
        for term, val in vec.items():
            postings = inverted_train.get(term)
            if postings:
                for t_idx, t_val in postings:
                    scores[t_idx] += val * t_val
        if not scores:
            continue
        best_idx, best_sim = max(scores.items(), key=lambda kv: kv[1])
        if best_sim >= threshold:
            tr_fp, tr_ln = train_meta[best_idx]
            leaks.append((fp, ln, [f"semantic_tfidf_leak:cos={best_sim:.3f}:{tr_fp}:{tr_ln}(train)"]))
    return leaks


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


def check_v4_1_record(
    raw: dict[str, Any],
    *,
    is_export: bool = False,
    media_root: Path | None = None,
    max_tokens: int = 3584,
    check_read_order: bool = False,
) -> list[str]:
    errs: list[str] = []
    rec = raw if is_export else raw.get("record", raw)

    if not is_export:
        if raw.get("target_split") not in ALLOWED_SPLITS:
            errs.append(f"bad_target_split:{raw.get('target_split')}")
        if raw.get("language") not in ALLOWED_LANGS:
            errs.append(f"bad_language:{raw.get('language')}")
    else:
        for forbidden_meta in ("behavior_tag", "scenario", "synthetic_id", "provenance", "target_split"):
            if forbidden_meta in raw:
                errs.append(f"unstripped_export_key:{forbidden_meta}")

    blob = json.dumps(rec, ensure_ascii=False)
    if "\ufffd" in blob or "\x00" in blob:
        errs.append("corrupt_unicode_or_nul")
    if FORBIDDEN_RE.search(blob):
        errs.append("forbidden_brand_or_think_leak")

    msgs = rec.get("messages", [])
    if not msgs or msgs[0].get("role") != "system":
        return errs + ["missing_system_prompt"]

    sys_content = msgs[0].get("content", "")
    if isinstance(sys_content, list):
        sys_txt = " ".join(p.get("text", "") for p in sys_content if isinstance(p, dict))
    else:
        sys_txt = str(sys_content)

    is_vision_batch = "visual observations" in sys_txt.lower()
    if not is_vision_batch:
        m = SYS_DATE_RE.search(sys_txt)
        if not m:
            errs.append("missing_current_time_anchor")
        else:
            wd, date_str = m.group(1), m.group(2)
            try:
                actual = WEEKDAYS_EN[datetime.strptime(date_str, "%B %d, %Y").weekday()]
                if wd.lower() != actual.lower():
                    errs.append(f"wrong_weekday:{wd}!={actual}")
            except ValueError:
                errs.append(f"unparseable_sys_date:{date_str}")

    seen_tools: list[str] = []
    turn_tools: list[str] = []
    pending_ids: list[str] = []
    ws_refs: set[str] = set()
    primary_cal_name: str | None = None
    omitted_cal_ref = False

    for m in msgs[1:]:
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
                fn = tc["function"]["name"]
                raw_args = tc["function"]["arguments"]
                expected_type = str if is_export else dict
                if not isinstance(raw_args, expected_type):
                    errs.append(f"arg_type_mismatch:{fn}:{type(raw_args).__name__}")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception:
                    errs.append(f"invalid_json_args:{fn}")
                    continue

                if isinstance(args, dict):
                    color = args.get("colorHex")
                    if isinstance(color, str) and color.upper() not in ALLOWED_HEXES:
                        errs.append(f"invalid_colorHex:{color}")

                    if fn == "create_task" and args.get("scheduledStartISO"):
                        if not {"list_today_tasks", "list_calendar_events"}.issubset(seen_tools):
                            errs.append("policy_violation:create_task_fixed_time_without_checks")

                    if fn == "propose_calendar_changes":
                        try:
                            ops = json.loads(args.get("operations_json", "[]"))
                        except Exception:
                            errs.append("invalid_calendar_operations_json")
                            ops = []
                        if not isinstance(ops, list) or not ops:
                            errs.append("empty_calendar_operations_json")
                        else:
                            for o in ops:
                                if not isinstance(o, dict) or o.get("op") not in ALLOWED_CAL_OPS:
                                    errs.append(f"invalid_calendar_op:{o.get('op') if isinstance(o, dict) else type(o).__name__}")
                                elif o.get("op") == "create_event":
                                    if not (o.get("title") and o.get("startISO") and o.get("endISO")):
                                        errs.append("calendar_create_event_missing_required")
                                elif o.get("op") in ("update_event", "delete_event"):
                                    if not o.get("ref"):
                                        errs.append(f"calendar_{o.get('op')}_missing_ref")
                                elif o.get("op") == "link_task":
                                    if not (o.get("taskRef") and o.get("eventRef")):
                                        errs.append("calendar_link_task_missing_refs")
                        if any(isinstance(o, dict) and o.get("op") == "create_event" for o in ops):
                            if not {"list_today_tasks", "list_calendar_events"}.issubset(seen_tools):
                                errs.append("policy_violation:create_event_without_dual_checks")
                            if any(isinstance(o, dict) and o.get("op") == "create_event" and not o.get("calendarRef") for o in ops):
                                omitted_cal_ref = True

                    if fn == "propose_workspace_changes":
                        try:
                            ops = json.loads(args.get("operations_json", "[]"))
                        except Exception:
                            errs.append("invalid_ws_operations_json")
                            ops = []
                        temps = {o["tempId"] for o in ops if isinstance(o, dict) and o.get("tempId")}
                        for o in ops:
                            if not isinstance(o, dict):
                                continue
                            for k in ("ref", "targetListRef"):
                                v = o.get(k)
                                if v and v not in ws_refs and v not in temps:
                                    errs.append(f"ungrounded_ws_ref:{k}={v}")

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
        errs.extend(check_canonical_read_order(msgs))

    if not is_vision_batch:
        final_asst = _extract_final_assistant(rec)
        if omitted_cal_ref and primary_cal_name and primary_cal_name.lower() not in final_asst.lower():
            errs.append(f"policy_violation:omitted_calRef_missing_primary_name:{primary_cal_name}")
        if _count_sentences_safe(final_asst) > 3:
            errs.append("policy_violation:reply_gt_3_sentences")

    imgs = list(rec.get("images", []))
    for m in msgs:
        if isinstance(m.get("content"), list):
            for p in m["content"]:
                if isinstance(p, dict) and p.get("type") == "image" and p.get("image"):
                    imgs.append(p["image"])
    if media_root:
        for rel_img in set(imgs):
            if not (media_root / rel_img).exists():
                errs.append(f"missing_image:{rel_img}")

    est_tokens = len(blob) / 3.8 + 512 * len(set(imgs))
    if est_tokens > max_tokens:
        errs.append(f"token_budget_exceeded:{int(est_tokens)}")

    return errs


def verify_pyarrow(path: Path) -> str | None:
    try:
        import pyarrow.json as paj  # type: ignore[import-not-found]

        paj.read_json(path)
        return None
    except Exception as exc:
        return str(exc)


def main() -> int:
    parser = argparse.ArgumentParser(description="Strict v4.1 QA gate.")
    parser.add_argument("paths", nargs="+", help="JSONL files or directories to validate.")
    parser.add_argument("--exports", action="store_true", help="Validate as MLX exports (str args, PyArrow check).")
    parser.add_argument("--media-root", type=Path, default=None, help="Root directory for resolving image paths.")
    parser.add_argument("--check-leakage", action="store_true", help="Run cross-split exact + 3-gram Jaccard + TF-IDF cosine check.")
    parser.add_argument("--tfidf-threshold", type=float, default=0.40, help="TF-IDF (1,2)-gram cosine threshold between train and valid/test_ood.")
    parser.add_argument("--check-read-order", action="store_true", help="Enforce v4.2 canonical multi-read ordering on all rows.")
    args = parser.parse_args()

    files: list[Path] = []
    for raw_p in args.paths:
        p = Path(raw_p)
        if p.is_dir():
            files.extend(sorted(p.rglob("*.jsonl")))
        else:
            files.append(p)

    failures: list[tuple[str, int, list[str]]] = []
    split_records: list[tuple[str, str, int, str, set[Any]]] = []
    openers: Counter[str] = Counter()
    total_rows = 0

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
            errs = check_v4_1_record(obj, is_export=args.exports, media_root=mroot, check_read_order=args.check_read_order)
            if errs:
                failures.append((str(fp), ln, errs))

            rec = obj if args.exports else obj.get("record", obj)
            split = (
                "valid" if "valid" in fp.name else ("test_ood" if "test" in fp.name else "train")
            ) if args.exports else obj.get("target_split", "train")
            ut = _extract_user_text(rec)
            split_records.append((split, str(fp), ln, ut, _ngrams(ut, 3)))
            if split == "train":
                fa = _extract_final_assistant(rec)
                toks = re.findall(r"[a-záéíóúñü0-9']+", fa.lower())
                if len(toks) >= 4:
                    openers[" ".join(toks[:4])] += 1

    if args.check_leakage:
        seen_exact: dict[str, tuple[str, str, int]] = {}
        for i, (sp1, f1, l1, ut1, ng1) in enumerate(split_records):
            norm = re.sub(r"\s+", " ", ut1.lower().strip())
            if norm and not norm.startswith("batch "):
                if norm in seen_exact:
                    sp0, f0, l0 = seen_exact[norm]
                    failures.append((f1, l1, [f"exact_user_duplicate_with:{f0}:{l0}({sp0})"]))
                else:
                    seen_exact[norm] = (sp1, f1, l1)
            for j in range(i + 1, len(split_records)):
                sp2, f2, l2, ut2, ng2 = split_records[j]
                if sp1 == sp2 or ut1.startswith("Batch ") or ut2.startswith("Batch "):
                    continue
                sim = _jaccard(ng1, ng2)
                if sim >= 0.45:
                    failures.append((f1, l1, [f"cross_split_leak:sim={sim:.2f}:{f2}:{l2}"]))
        failures.extend(_find_tfidf_semantic_leaks(split_records, threshold=args.tfidf_threshold))

    print(f"v4.1 QA Gate checked {total_rows} rows across {len(files)} file(s): {len(failures)} failure(s).")
    if openers:
        top_op, top_cnt = openers.most_common(1)[0]
        print(f"Top train 4-word opener: '{top_op}' ({top_cnt}x)")
    for f, ln, errs in failures[:30]:
        print(f"  FAIL {f}:{ln} -> {errs}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
