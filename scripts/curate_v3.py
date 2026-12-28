#!/usr/bin/env python3
"""Deterministic Phase A curation script producing generated/v3/ from *_clean.jsonl.

NEVER modifies the source *_clean.jsonl, synthetic_examples.jsonl, or
rejected_examples.jsonl files. Writes all outputs under --output-dir (default:
generated/v3).
"""

from __future__ import annotations

import argparse
import copy
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_gen.contracts import COLOR_PALETTE, TOOL_SPECS, get_system_prompt  # noqa: E402
from dataset_gen.validator import DedupeIndex, validate_record  # noqa: E402

_RNG_SEED = 20261227

_NEBLII_RE = re.compile(r"\bNeblii\b")
_NEBLII_LOWER_RE = re.compile(r"\bneblii\b")

# Timezone offsets representing realistic global users (hours, minutes, label)
_TIMEZONE_OFFSETS: tuple[tuple[int, str], ...] = (
    (0, "Z"),
    (-8, "-08:00"),
    (-7, "-07:00"),
    (-6, "-06:00"),
    (-5, "-05:00"),
    (-4, "-04:00"),
    (-3, "-03:00"),
    (1, "+01:00"),
    (2, "+02:00"),
)

_WEEKDAYS_EN = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

_ASST_PRONOUN_LEAK_RE = re.compile(
    r"(?:\bwhen i['’]ve\b|\bwhen i['’]m\b|\bwhen i feel\b|\bwhen i have\b|\bi['’]m rushing\b|"
    r"\bi['’]ve got a quiet\b|\bcuando traigo\b|\bcuando vengo\b|\bcuando siento que\b|"
    r"\bcuando estoy agotad|\bcuando voy corriendo\b|\bdespués de todo lo que cargué\b|"
    r"\btras haber tenido mi\b|\ben mi escritorio\b|\ben mi turno\b|\bcon mi junta\b|"
    r"\b(?:at|for|in) my desk\b|\(my desk\)|\(mi escritorio\)|\bmi tarea\b)",
    re.IGNORECASE,
)

_WARM_ENERGIZED_USER_RE = re.compile(
    r"(?:\bquiet stretch\b|\buse this gap well\b|\bgood energy\b|\bfeeling focused\b|"
    r"\bhighest-energy\b|\bmomentum\b|\bfresh start\b|\bbuen ritmo\b|\bcon buena energía\b|"
    r"\baprovechar este hueco\b|\brato tranquilo\b)",
    re.IGNORECASE,
)

_WARM_BURNOUT_ASST_RE = re.compile(
    r"(?:\bfeel drained\b|\bgenuinely heavy day\b|\bexhausted\b|\bfried\b|"
    r"\bagotad[oa]\b|\bqué pesado\b|\bdrenad[oa]\b|\bsentirte así de cansad)",
    re.IGNORECASE,
)

_ASST_BARE_INF_RE = re.compile(
    r"(?:\bof (?:inspect|review|check|send|draft|update|call|clean|fix|wash|sort|pull|prep|test|pack|confirm|pay|buy|drop|pick|schedule|organize|build|write|audit|book|reconcile|replace|vacuum|rotate|measure)\b|"
    r"\btackling (?:inspect|review|check|send|draft|update|call|clean|fix|wash|sort|pull|prep|test|pack|confirm|pay|buy|drop|pick|schedule|organize|build|write|audit|book|reconcile|replace|vacuum|rotate|measure)\b|"
    r"\b(?:with|about|on|for) (?:wash|buy|clean|call|send|draft|sort|pull|prep|test|pack|confirm|pay|fix|update|review|check) the\b)",
    re.IGNORECASE,
)

# Multi-verb collisions in Spanish (beyond exact same-stem repeats filtered in v1)
_ES_VERB_STACK_RE = re.compile(
    r"\b(?:organiza|organizar|anota|anotar|agrega|agregar|agendar|crea|crear|programa|programar|planea|planear|acomoda|acomodar|necesito meter|quiero sacar)\s+"
    r"(?:organizar|acomodar|instalar|revisar|confirmar|preparar|armar|limpiar|mandar|enviar|actualizar|llamar|pagar|comprar|reparar|ordenar|programar|planear|agendar|redactar|sacar|checar|hacer|llevar)\b",
    re.IGNORECASE,
)

_ES_FIJATE_INF_RE = re.compile(r"\bfíjate que\s+[a-záéíóúñ]+(?:ar|er|ir)\b", re.IGNORECASE)
_EN_ADD_BARE_VERB_RE = re.compile(
    r"\b(?:help me add|let's add|please add|add|log|to schedule|slot in)\s+"
    r"(?:buy|wash|clean|call|send|draft|sort|pull|prep|test|pack|confirm|pay|fix|update|review|check|schedule|organize|plan|create|build|write|audit|book|reconcile|replace|vacuum|rotate|take|renew|make|set|jump|pick|drop|measure|label|fold|wipe|rinse|trim|check)\b",
    re.IGNORECASE,
)
_EN_JUMP_VERB_RE = re.compile(r"\bjump straight into\s+(?:buy|wash|clean|call|send|draft|sort|pull|prep|test|pack|confirm|pay|fix|update|review|check|schedule|organize|plan|create|build|write|audit|book|reconcile|replace|vacuum|rotate|take|renew|make)\b", re.IGNORECASE)
_DOUBLED_TEMPORAL_RE = re.compile(r"(?:\bhoy\b.*\bhoy\b|\btoday\b.*\btoday\b)", re.IGNORECASE)

_BAD_LIST_CASING_RE = re.compile(r"(?:\bThe [a-z][a-z\s]+ Focus\b|\bPrioridad (?:la|el|los|las) [a-z])")

_ISO_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})([+-]\d{2}:\d{2}|Z)")

_COLOR_SWAP_SRC = set(COLOR_PALETTE)
_ALL_EIGHT_COLORS = list(COLOR_PALETTE)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _detect_persona_and_lang(sys_txt: str) -> tuple[str, str]:
    lang = "English" if ("(English)" in sys_txt or "English," in sys_txt) else "Spanish"
    if "productivity and planning strategist" in sys_txt:
        return "strategist", lang
    if "warm and grounded companion" in sys_txt:
        return "warm", lang
    return "companion", lang


def _replace_brand_in_text(text: str) -> str:
    text = _NEBLII_RE.sub("Livii", text)
    text = _NEBLII_LOWER_RE.sub("livii", text)
    return text


def _normalize_workspace_response_anomaly(msg: dict[str, Any]) -> None:
    """Normalize the 2 hand_curated_senior_audit_v2 mock tool response shapes."""
    name = msg.get("name")
    try:
        payload = json.loads(msg["content"])
    except (ValueError, TypeError):
        return
    if name == "get_workspace_snapshot" and "listCount" not in payload and "lists" in payload:
        lists_out = []
        list_name_by_ref: dict[str, str] = {}
        for item in payload.get("lists", []):
            ref = item.get("ref") or item.get("id") or "L1"
            lname = item.get("name", "List")
            list_name_by_ref[ref] = lname
            lists_out.append({
                "ref": ref,
                "name": lname,
                "emoji": item.get("emoji", "📋"),
                "category": item.get("category", "General"),
                "isPinned": bool(item.get("isPinned", False)),
                "taskCount": int(item.get("taskCount", 0)),
            })
        tasks_out = []
        for item in payload.get("tasks", []):
            tref = item.get("ref") or item.get("id") or "T1"
            lref = item.get("listRef") or item.get("targetListRef")
            t_dict: dict[str, Any] = {
                "ref": tref,
                "title": item.get("title", ""),
                "priority": item.get("priority", "medium"),
                "durationMinutes": int(item.get("durationMinutes", 20)),
                "section": item.get("section", "anytime"),
                "isScheduled": bool(item.get("isScheduled", False)),
                "isCompleted": bool(item.get("isCompleted", False)),
                "subtaskCount": int(item.get("subtaskCount", 0)),
            }
            if lref:
                t_dict["listRef"] = lref
                if lref in list_name_by_ref:
                    t_dict["listName"] = list_name_by_ref[lref]
            tasks_out.append(t_dict)
        norm = {
            "listCount": len(lists_out),
            "taskCount": len(tasks_out),
            "lists": lists_out,
            "tasks": tasks_out,
        }
        msg["content"] = json.dumps(norm, ensure_ascii=False)
    elif name == "propose_workspace_changes" and payload.get("status") == "proposed":
        op_count = int(payload.get("operationCount", 1))
        norm = {
            "status": "changes_preview_ready",
            "planTitle": payload.get("planTitle") or "Workspace Changes",
            "operationCount": op_count,
            "summary": f"{op_count} {'new task' if op_count == 1 else 'changes'}",
        }
        msg["content"] = json.dumps(norm, ensure_ascii=False)


def _format_iso_with_offset(dt_naive: datetime, tz_hours: int, tz_label: str) -> str:
    return f"{dt_naive.strftime('%Y-%m-%dT%H:%M:%S')}{tz_label}"


def _shift_timestamps_in_obj(obj: Any, day_delta: int, tz_label: str) -> Any:
    if isinstance(obj, str):
        def _repl(match: re.Match[str]) -> str:
            dt = datetime.strptime(match.group(1), "%Y-%m-%dT%H:%M:%S") + timedelta(days=day_delta)
            return f"{dt.strftime('%Y-%m-%dT%H:%M:%S')}{tz_label}"
        return _ISO_RE.sub(_repl, obj)
    if isinstance(obj, list):
        return [_shift_timestamps_in_obj(x, day_delta, tz_label) for x in obj]
    if isinstance(obj, dict):
        return {k: _shift_timestamps_in_obj(v, day_delta, tz_label) for k, v in obj.items()}
    return obj


def _extract_anchor_date(rec: dict[str, Any]) -> tuple[datetime | None, str]:
    for m in rec["messages"]:
        if m.get("tool_calls"):
            for tc in m["tool_calls"]:
                if tc["function"]["name"] == "create_task":
                    iso = tc["function"]["arguments"].get("scheduledStartISO")
                    if isinstance(iso, str):
                        match = _ISO_RE.search(iso)
                        if match:
                            return datetime.strptime(match.group(1), "%Y-%m-%dT%H:%M:%S"), match.group(2)
        if m["role"] == "tool":
            match = _ISO_RE.search(m.get("content", ""))
            if match:
                return datetime.strptime(match.group(1), "%Y-%m-%dT%H:%M:%S"), match.group(2)
    return None, "-06:00"


def _normalize_record(
    rec: dict[str, Any],
    *,
    rng: random.Random,
    reanchor_dates: bool,
    rebalance_colors: bool,
) -> tuple[dict[str, Any], bool]:
    """Return (normalized_record, was_anomaly_fixed)."""
    out = copy.deepcopy(rec)
    anomaly_fixed = False
    if any("returns" in t for t in out.get("tools", [])):
        anomaly_fixed = True
    out["tools"] = copy.deepcopy(TOOL_SPECS)

    persona, dev_lang = _detect_persona_and_lang(out["messages"][0]["content"])
    sys_prompt = get_system_prompt(persona, dev_lang, brand="livii")

    # Determine date shift & timezone offset (keep test_clean_normalized deterministic!)
    if reanchor_dates:
        # Spread dates evenly across 2025-01-15 .. 2028-11-30
        base_anchor, _ = _extract_anchor_date(out)
        if base_anchor is None:
            target_day = datetime(2025, 1, 15) + timedelta(days=rng.randint(0, 1400))
            tz_hours, tz_label = rng.choice(_TIMEZONE_OFFSETS)
            day_delta = 0
            anchor_dt = target_day.replace(hour=rng.randint(7, 11), minute=rng.choice((0, 15, 30, 45)), second=0)
        else:
            day_delta = rng.randint(-700, 680)
            tz_hours, tz_label = rng.choice(_TIMEZONE_OFFSETS)
            shifted = base_anchor + timedelta(days=day_delta)
            anchor_dt = shifted.replace(hour=min(shifted.hour, 8), minute=rng.choice((0, 15, 30)), second=0)
    else:
        base_anchor, tz_label = _extract_anchor_date(out)
        day_delta = 0
        tz_hours = 0 if tz_label == "Z" else int(tz_label.split(":")[0])
        if base_anchor is not None:
            anchor_dt = base_anchor.replace(hour=min(base_anchor.hour, 8), minute=0, second=0)
        else:
            anchor_dt = datetime(2026, 12, 27, 8, 30, 0)

    # Inject grounded current local date/time footer consistently across 100% of rows
    weekday = _WEEKDAYS_EN[anchor_dt.weekday()]
    date_line = f"CURRENT TIME: {anchor_dt.strftime('%Y-%m-%dT%H:%M:%S')}{tz_label} ({weekday})."
    out["messages"][0]["content"] = f"{sys_prompt}\n{date_line}"

    # Track optional color rebalance across create_task call + tool response consistently
    new_color: str | None = None
    old_color: str | None = None
    if rebalance_colors and rng.random() < 0.375:  # Brings #D6ECFF, #FBF6E2, #E8E2FF to ~12.5% each!
        new_color = rng.choice(("#D6ECFF", "#FBF6E2", "#E8E2FF"))

    for idx, msg in enumerate(out["messages"]):
        if idx == 0:
            continue
        role = msg["role"]
        if role in ("user", "assistant") and isinstance(msg.get("content"), str):
            msg["content"] = _replace_brand_in_text(msg["content"])
        if role == "tool":
            _normalize_workspace_response_anomaly(msg)
            raw_content = _replace_brand_in_text(msg["content"])
            if reanchor_dates and day_delta != 0 or tz_label != "-06:00":
                raw_content = _shift_timestamps_in_obj(raw_content, day_delta, tz_label)
            if new_color and old_color and msg.get("name") == "create_task":
                try:
                    t_obj = json.loads(raw_content)
                    if t_obj.get("badgeColorHex") == old_color:
                        t_obj["badgeColorHex"] = new_color
                        raw_content = json.dumps(t_obj, ensure_ascii=False)
                except ValueError:
                    pass
            msg["content"] = raw_content
        if role == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                fn = tc["function"]
                args = fn["arguments"]
                if isinstance(args, dict):
                    if fn["name"] == "create_task" and new_color and args.get("colorHex") in _COLOR_SWAP_SRC:
                        old_color = args["colorHex"]
                        args["colorHex"] = new_color
                    if reanchor_dates and (day_delta != 0 or tz_label != "-06:00"):
                        fn["arguments"] = _shift_timestamps_in_obj(args, day_delta, tz_label)
                    # Replace brand inside nested strings safely
                    if fn["name"] == "create_action_plan" and isinstance(args.get("tasksJSON"), str):
                        args["tasksJSON"] = _replace_brand_in_text(args["tasksJSON"])
                    if fn["name"] == "propose_workspace_changes" and isinstance(args.get("operations_json"), str):
                        args["operations_json"] = _replace_brand_in_text(args["operations_json"])
    return out, anomaly_fixed


def _check_semantic_defect(rec: dict[str, Any]) -> str | None:
    """Return quarantine reason_code if a clean row exhibits known ORB/template defects."""
    msgs = rec["messages"]
    persona, _ = _detect_persona_and_lang(msgs[0]["content"])
    user_texts = [m["content"] for m in msgs if m["role"] == "user" and isinstance(m.get("content"), str)]
    asst_texts = [m["content"] for m in msgs if m["role"] == "assistant" and isinstance(m.get("content"), str)]
    combined_user = " ".join(user_texts)
    combined_asst = " ".join(asst_texts)

    # Check non-synthetic only for aggressive ORB grammar filters? Check ALL for critical defects!
    tcs = [tc for m in msgs if m.get("tool_calls") for tc in m["tool_calls"]]
    is_orb = any(tc["id"].startswith("call_ORB") for tc in tcs)
    is_syn = any(tc["id"].startswith(("syn_", "call_ws_")) for tc in tcs)

    if _ASST_PRONOUN_LEAK_RE.search(combined_asst):
        return "assistant_pronoun_leak"
    if persona == "warm" and _WARM_ENERGIZED_USER_RE.search(combined_user) and _WARM_BURNOUT_ASST_RE.search(combined_asst):
        return "warm_affect_contradiction"
    if _ASST_BARE_INF_RE.search(combined_asst):
        return "assistant_bare_infinitive"

    for tc in tcs:
        if tc["function"]["name"] == "create_task":
            sub = tc["function"]["arguments"].get("subtasks")
            if isinstance(sub, list) and len(sub) < 3:
                return "create_task_too_few_subtasks"
        if tc["function"]["name"] == "propose_workspace_changes":
            try:
                ops = json.loads(tc["function"]["arguments"]["operations_json"])
                for op in ops:
                    name = str(op.get("name") or "")
                    if _BAD_LIST_CASING_RE.search(name):
                        return "bad_list_title_casing"
            except (ValueError, KeyError, TypeError):
                pass

    if not is_syn:
        if _ES_VERB_STACK_RE.search(combined_user):
            return "es_multi_verb_collision"
        if _ES_FIJATE_INF_RE.search(combined_user):
            return "es_fijate_infinitive"
        if _EN_ADD_BARE_VERB_RE.search(combined_user):
            return "en_add_bare_verb_collision"
        if _EN_JUMP_VERB_RE.search(combined_user):
            return "en_jump_bare_verb_collision"
        if _DOUBLED_TEMPORAL_RE.search(combined_user):
            return "doubled_temporal_adverb"
    if is_orb and _BAD_LIST_CASING_RE.search(combined_asst):
        return "bad_list_title_casing"
    return None


def _reply_template_key(rec: dict[str, Any]) -> str:
    """Group repetitive ORB final assistant reply templates (mask titles/numbers)."""
    final = next(
        (m["content"] for m in reversed(rec["messages"]) if m["role"] == "assistant" and isinstance(m.get("content"), str)),
        "",
    )
    tcs = tuple(tc["function"]["name"] for m in rec["messages"] if m.get("tool_calls") for tc in m["tool_calls"])
    # First 5 words with digits normalized captures exact ORB template family cleanly
    norm_final = re.sub(r"\d+", "N", final.lower())
    prefix = " ".join(norm_final.split()[:5])
    return f"{tcs}|{prefix}"


def _is_protected_non_orb(rec: dict[str, Any], syn_msgs_set: set[str]) -> bool:
    mh = json.dumps(rec["messages"], ensure_ascii=False, sort_keys=True)
    if mh in syn_msgs_set:
        return True
    tcs = [tc for m in rec["messages"] if m.get("tool_calls") for tc in m["tool_calls"]]
    if tcs and not any(tc["id"].startswith("call_ORB") for tc in tcs):
        return True
    # Protect all tool-error rows and workspace edits
    for m in rec["messages"]:
        if m["role"] == "tool" and '"error"' in m.get("content", ""):
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase A curated v3 dataset under generated/v3/")
    parser.add_argument("--corpus-dir", default=".")
    parser.add_argument("--output-dir", default="generated/v3")
    parser.add_argument("--max-per-template", type=int, default=45, help="Cap identical ORB reply-template clusters in train")
    parser.add_argument("--max-per-valid-template", type=int, default=8, help="Cap identical ORB reply-template clusters in valid")
    args = parser.parse_args()

    rng = random.Random(_RNG_SEED)
    corpus_dir = Path(args.corpus_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_raw = _load_jsonl(corpus_dir / "train_clean.jsonl")
    valid_raw = _load_jsonl(corpus_dir / "valid_clean.jsonl")
    test_raw = _load_jsonl(corpus_dir / "test_clean.jsonl")
    syn_raw = _load_jsonl(corpus_dir / "synthetic_examples.jsonl")
    rej_raw = _load_jsonl(corpus_dir / "rejected_examples.jsonl")

    syn_msgs_set = {
        json.dumps(r["record"]["messages"], ensure_ascii=False, sort_keys=True)
        for r in syn_raw
    }

    quarantined: list[dict[str, Any]] = []
    q_counts = Counter()
    anomalies_fixed = 0

    # 1. Normalize held-out test_clean -> test_clean_normalized.jsonl (DO NOT drop rows from regression set!)
    test_norm: list[dict[str, Any]] = []
    for rec in test_raw:
        nrec, fixed = _normalize_record(rec, rng=rng, reanchor_dates=False, rebalance_colors=False)
        anomalies_fixed += int(fixed)
        test_norm.append(nrec)

    # Index test_norm & rejected_examples for strict train/valid anti-leakage!
    test_index = DedupeIndex(ngram_size=3, track_ngrams=True)
    for idx, r in enumerate(test_norm):
        test_index.add_record(r, source=f"test_norm:{idx}")

    rej_index = DedupeIndex(ngram_size=3, track_ngrams=True)
    for idx, r in enumerate(rej_raw):
        rej_index.add_record(r, source=f"rejected:{idx}")

    # 2. Clean & filter valid_raw -> valid_v3_base.jsonl
    valid_kept: list[dict[str, Any]] = []
    valid_index = DedupeIndex(ngram_size=3, track_ngrams=True)
    valid_template_counts = Counter()
    for idx, rec in enumerate(valid_raw):
        is_prot = _is_protected_non_orb(rec, syn_msgs_set)
        is_syn_only = json.dumps(rec["messages"], ensure_ascii=False, sort_keys=True) in syn_msgs_set
        if not is_syn_only:
            defect = _check_semantic_defect(rec)
            if defect:
                q_counts[f"valid:{defect}"] += 1
                quarantined.append({"source_split": "valid", "source_index": idx, "reason_code": defect, "record": rec})
                continue
        nrec, fixed = _normalize_record(rec, rng=rng, reanchor_dates=True, rebalance_colors=True)
        anomalies_fixed += int(fixed)
        if not is_prot:
            is_dup, reason, detail = test_index.check(nrec, near_dup_threshold=0.65)
            if is_dup:
                q_counts["valid:leak_vs_test"] += 1
                quarantined.append({"source_split": "valid", "source_index": idx, "reason_code": "leak_vs_test", "detail": detail, "record": rec})
                continue
            is_dup_r, _, detail_r = rej_index.check(nrec, near_dup_threshold=0.65)
            if is_dup_r:
                q_counts["valid:leak_vs_rejected"] += 1
                quarantined.append({"source_split": "valid", "source_index": idx, "reason_code": "leak_vs_rejected", "detail": detail_r, "record": rec})
                continue
            vtkey = _reply_template_key(nrec)
            if valid_template_counts[vtkey] >= args.max_per_valid_template:
                q_counts["valid:template_cap_downsampled"] += 1
                quarantined.append({"source_split": "valid", "source_index": idx, "reason_code": "template_cap_downsampled", "detail": vtkey, "record": rec})
                continue
            valid_template_counts[vtkey] += 1
        valid_kept.append(nrec)
        valid_index.add_record(nrec, source=f"valid_v3:{len(valid_kept)}")

    # 3. Clean, anti-leak, and template-cap train_raw -> train_v3_base.jsonl
    template_counts = Counter()
    train_candidates: list[tuple[bool, int, dict[str, Any]]] = []
    for idx, rec in enumerate(train_raw):
        is_prot = _is_protected_non_orb(rec, syn_msgs_set)
        is_syn_only = json.dumps(rec["messages"], ensure_ascii=False, sort_keys=True) in syn_msgs_set
        if not is_syn_only:
            defect = _check_semantic_defect(rec)
            if defect:
                q_counts[f"train:{defect}"] += 1
                quarantined.append({"source_split": "train", "source_index": idx, "reason_code": defect, "record": rec})
                continue
        train_candidates.append((is_prot, idx, rec))

    # Shuffle non-protected ORB rows deterministically before capping template clusters
    prot_items = [x for x in train_candidates if x[0]]
    orb_items = [x for x in train_candidates if not x[0]]
    rng.shuffle(orb_items)

    train_kept: list[dict[str, Any]] = []
    train_index = DedupeIndex(ngram_size=3, track_ngrams=True)

    for is_prot, idx, rec in prot_items + orb_items:
        nrec, fixed = _normalize_record(rec, rng=rng, reanchor_dates=True, rebalance_colors=True)
        anomalies_fixed += int(fixed)
        if not is_prot:
            is_dup_t, _, detail_t = test_index.check(nrec, near_dup_threshold=0.65)
            if is_dup_t:
                q_counts["train:leak_vs_test"] += 1
                quarantined.append({"source_split": "train", "source_index": idx, "reason_code": "leak_vs_test", "detail": detail_t, "record": rec})
                continue
            is_dup_v, _, detail_v = valid_index.check(nrec, near_dup_threshold=0.65)
            if is_dup_v:
                q_counts["train:leak_vs_valid"] += 1
                quarantined.append({"source_split": "train", "source_index": idx, "reason_code": "leak_vs_valid", "detail": detail_v, "record": rec})
                continue
            is_dup_r, _, detail_r = rej_index.check(nrec, near_dup_threshold=0.65)
            if is_dup_r:
                q_counts["train:leak_vs_rejected"] += 1
                quarantined.append({"source_split": "train", "source_index": idx, "reason_code": "leak_vs_rejected", "detail": detail_r, "record": rec})
                continue
            is_dup_self, _, detail_self = train_index.check(nrec, near_dup_threshold=0.65)
            if is_dup_self:
                q_counts["train:intra_train_near_dup"] += 1
                quarantined.append({"source_split": "train", "source_index": idx, "reason_code": "intra_train_near_dup", "detail": detail_self, "record": rec})
                continue
            tkey = _reply_template_key(nrec)
            if template_counts[tkey] >= args.max_per_template:
                q_counts["train:template_cap_downsampled"] += 1
                quarantined.append({"source_split": "train", "source_index": idx, "reason_code": "template_cap_downsampled", "detail": tkey, "record": rec})
                continue
            template_counts[tkey] += 1
        train_kept.append(nrec)
        train_index.add_record(nrec, source=f"train_v3:{len(train_kept)}")

    # Strict validation pass on all 3 normalized splits!
    val_errors = Counter()
    for sp_name, rows in (("train", train_kept), ("valid", valid_kept), ("test_norm", test_norm)):
        for i, r in enumerate(rows):
            res = validate_record(r, expected_brand="livii", require_standard_tools=True)
            if not res.ok:
                val_errors[f"{sp_name}:{res.errors[0]}"] += 1

    _write_jsonl(out_dir / "train_v3_base.jsonl", train_kept)
    _write_jsonl(out_dir / "valid_v3_base.jsonl", valid_kept)
    _write_jsonl(out_dir / "test_clean_normalized.jsonl", test_norm)
    _write_jsonl(out_dir / "quarantined_v3.jsonl", quarantined)

    # Stats summary
    color_dist = Counter()
    tz_dist = Counter()
    year_dist = Counter()
    for r in train_kept:
        for m in r["messages"]:
            for tc in m.get("tool_calls") or []:
                if tc["function"]["name"] == "create_task":
                    ch = tc["function"]["arguments"].get("colorHex")
                    if ch:
                        color_dist[ch] += 1
                    iso = tc["function"]["arguments"].get("scheduledStartISO")
                    if isinstance(iso, str):
                        year_dist[iso[:4]] += 1
                        match = _ISO_RE.search(iso)
                        if match:
                            tz_dist[match.group(2)] += 1

    report = {
        "source_counts": {"train": len(train_raw), "valid": len(valid_raw), "test": len(test_raw)},
        "phase_a_counts": {
            "train_v3_base": len(train_kept),
            "valid_v3_base": len(valid_kept),
            "test_clean_normalized": len(test_norm),
            "quarantined": len(quarantined),
        },
        "anomalies_fixed": anomalies_fixed,
        "quarantine_breakdown": dict(q_counts.most_common()),
        "validation_errors": dict(val_errors),
        "train_color_hex_distribution": dict(color_dist.most_common()),
        "train_scheduled_year_distribution": dict(sorted(year_dist.items())),
        "train_scheduled_tz_distribution": dict(tz_dist.most_common()),
        "max_per_template": args.max_per_template,
        "rejected_file_count_ref": len(rej_raw),
    }
    (out_dir / "phase_a_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not val_errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
