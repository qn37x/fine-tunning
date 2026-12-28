#!/usr/bin/env python3
"""Assemble generated/v4/{train,valid,test_ood}_v4.jsonl + homogeneous Stage-1/Stage-2 MLX exports.

Frontier-grade v4 upgrades over assemble_v3.py:
- Completely retires legacy templated call_ORB* rows from train/valid/test_ood.
- Strips non-training metadata keys (including "behavior_tag") from exported JSONL roots.
- Strictly separates MLX exports into homogeneous schemas:
  * generated/v4/exports/stage1_text_{train,valid,test_ood}_mlx.jsonl (100% str content)
  * generated/v4/exports/stage2_vlm_{train,valid,test_ood}_mlx.jsonl (100% list[dict] content)
- Mandatory PyArrow (+ optional HF datasets) schema validation on every exported JSONL.
- Hybrid deduplication across splits: 3-gram Jaccard >= 0.35 + embedding cosine >= 0.85.
- Grammar & quality filters: blocks doubled template verbs, uncontracted "de el",
  purple/lavender colorHex (#E8E2FF), Neblii/Gemma leaks, and enforces <= 1% cap per
  4-word assistant opener.
- Photographic degradation utility (perspective, shadow gradient, Gaussian noise, JPEG)
  for realistic VLM augmentation alongside real camera photos.
- NEVER modifies original *_clean.jsonl files or scripts/assemble_v3.py.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
from datetime import datetime, timedelta
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_gen.contracts import COLOR_PALETTE, TOOL_ERROR_MESSAGES, TOOL_SPECS  # noqa: E402
from dataset_gen.validator import (  # noqa: E402
    DedupeIndex,
    convert_arguments_format,
    messages_hash,
    record_hash,
    validate_record,
)

_ISO_RE = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})([+-]\d{2}:\d{2}|Z)")
_WEEKDAYS_EN = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_TIMEZONES = ("Z", "-08:00", "-07:00", "-06:00", "-05:00", "-04:00", "-03:00", "+01:00", "+02:00")
_LIVII_ERRORS = TOOL_ERROR_MESSAGES["livii"]
_RNG_SEED = 20261228
_ALLOWED_HEXES = set(COLOR_PALETTE)
_FORBIDDEN_BRAND_RE = re.compile(r"\b(?:neblii|gemma)\b", re.I)

# Grammar & template-stitching rejection patterns
_GRAMMAR_DEFECT_PATTERNS: dict[str, re.Pattern[str]] = {
    "en_double_add_task": re.compile(r"\badd a task to add a task\b", re.I),
    "en_verb_verb_stitch": re.compile(
        r"\b(?:help me add|quickly set up|i have to log|i need to log|can you turn|quick one, turn|set up log|gotta add)\s+"
        r"(?:count|clear|trace|log|check|review|prepare|clean|sort|pack|restock|schedule|update|file|audit|grade|mix|bake|cook|paint|draft|send|call|book|order|wash|fold|fix|inspect|verify|measure|test|water|feed|walk|pay|submit|collect|organize|plan|write|build|design|edit|upload|backup|sync|record|print|scan|label|deliver|pick up|drop off|set up|follow up)\b",
        re.I,
    ),
    "es_porque_infinitive": re.compile(r"\b(?:ayúdame porque|necesito porque|porfa porque)\s+[a-záéíóúñ]+(?:ar|er|ir)\b", re.I),
    "es_de_el": re.compile(r"\bde el\b", re.I),
    "es_para_infinitive_double": re.compile(
        r"\b(?:crear tarea para|anota|ponme|agrega|organiza)\s+(?:crear|anotar|poner|agregar|organizar)\b",
        re.I,
    ),
}

_STRIPPED_EXPORT_KEYS = frozenset({"behavior_tag", "scenario", "synthetic_id", "provenance", "target_split", "modality"})


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _detect_persona(sys_msg: str) -> str:
    low = sys_msg.lower()
    if "productivity and planning strategist" in low:
        return "strategist"
    if "warm and grounded companion" in low:
        return "warm"
    if "visual observations" in low:
        return "vision_batch"
    return "companion"


def _extract_user_text(rec: dict[str, Any]) -> str:
    chunks: list[str] = []
    for m in rec.get("messages", []):
        if m.get("role") == "user":
            c = m.get("content", "")
            if isinstance(c, list):
                chunks.append(" ".join(p.get("text", "") for p in c if isinstance(p, dict)))
            elif isinstance(c, str):
                chunks.append(c)
    return " ".join(chunks).strip()


def _extract_final_assistant_text(rec: dict[str, Any]) -> str:
    for m in reversed(rec.get("messages", [])):
        if m.get("role") == "assistant" and isinstance(m.get("content"), str) and m["content"].strip():
            return m["content"].strip()
    return ""


def assistant_4word_opener(rec: dict[str, Any]) -> str:
    text = _extract_final_assistant_text(rec)
    toks = re.findall(r"[a-záéíóúñü0-9']+", text.lower())
    return " ".join(toks[:4])


def is_legacy_orb_record(rec: dict[str, Any]) -> bool:
    for m in rec.get("messages", []):
        for tc in m.get("tool_calls") or []:
            if str(tc.get("id", "")).startswith("call_ORB"):
                return True
        if m.get("role") == "tool" and str(m.get("tool_call_id", "")).startswith("call_ORB"):
            return True
    return False


def check_grammar_and_brand_defects(rec: dict[str, Any]) -> list[str]:
    defects: list[str] = []
    blob = json.dumps(rec, ensure_ascii=False)
    if _FORBIDDEN_BRAND_RE.search(blob):
        defects.append("forbidden_brand_leak")

    text_parts = [_extract_user_text(rec), _extract_final_assistant_text(rec)]
    for m in rec.get("messages", []):
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            if isinstance(args, dict):
                color = args.get("colorHex")
                if isinstance(color, str) and color.upper() not in _ALLOWED_HEXES:
                    defects.append(f"forbidden_color:{color}")
                for k in ("title", "planTitle"):
                    if isinstance(args.get(k), str):
                        text_parts.append(args[k])

    combined = " || ".join(text_parts)
    for name, pat in _GRAMMAR_DEFECT_PATTERNS.items():
        if pat.search(combined):
            defects.append(name)
    return defects


class HybridDedupeIndex:
    """Hybrid 3-gram Jaccard (>= 0.35) + embedding cosine (>= 0.85) deduplicator.

    Uses sentence-transformers if installed and enabled, with a fast deterministic
    char+word hashed TF-IDF cosine fallback in NumPy so it works offline in stdlib+numpy.
    """

    def __init__(
        self,
        *,
        jaccard_threshold: float = 0.35,
        cosine_threshold: float = 0.85,
        dim: int = 512,
        use_sentence_transformers: bool = False,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ) -> None:
        self.jaccard_threshold = jaccard_threshold
        self.cosine_threshold = cosine_threshold
        self.dim = dim
        self._dedupe = DedupeIndex(ngram_size=3, track_ngrams=True)
        self._vectors: list[np.ndarray] = []
        self._sources: list[str] = []
        self._st_model: Any = None
        if use_sentence_transformers:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

                self._st_model = SentenceTransformer(model_name)
            except Exception:
                self._st_model = None

    def _embed(self, text: str) -> np.ndarray:
        if self._st_model is not None:
            vec = np.asarray(self._st_model.encode(text, normalize_embeddings=True), dtype=np.float32)
            return vec
        vec = np.zeros(self.dim, dtype=np.float32)
        norm_text = re.sub(r"\s+", " ", text.lower().strip())
        words = re.findall(r"[a-záéíóúñü0-9]+", norm_text)
        features: list[str] = []
        features.extend(f"w:{w}" for w in words)
        features.extend(f"w2:{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
        padded = f" {norm_text} "
        features.extend(f"c4:{padded[i : i + 4]}" for i in range(max(0, len(padded) - 3)))
        for feat in features:
            h = int(hashlib.blake2b(feat.encode("utf-8"), digest_size=4).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if (h & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def check(self, rec: dict[str, Any]) -> tuple[bool, str, float]:
        is_dup, reason, _ = self._dedupe.check(rec, near_dup_threshold=self.jaccard_threshold)
        if is_dup:
            return True, f"jaccard:{reason}", 1.0
        text = _extract_user_text(rec)
        if not text:
            return False, "", 0.0
        vec = self._embed(text)
        if self._vectors:
            mat = np.vstack(self._vectors)
            sims = mat @ vec
            max_sim = float(np.max(sims))
            if max_sim >= self.cosine_threshold:
                return True, f"cosine:{max_sim:.3f}", max_sim
            return False, "", max_sim
        return False, "", 0.0

    def add(self, rec: dict[str, Any], source: str) -> None:
        self._dedupe.add_record(rec, source=source)
        text = _extract_user_text(rec)
        if text:
            self._vectors.append(self._embed(text))
            self._sources.append(source)


def degrade_image_photorealistic(src_path: Path, dst_path: Path, *, seed: int = 42) -> Path:
    """Apply realistic camera-photo degradations (perspective, shadow gradient, noise, JPEG)."""
    from PIL import Image, ImageEnhance, ImageFilter

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    img = Image.open(src_path).convert("RGB")
    w, h = img.size

    # 1. Mild rotation / perspective skew
    angle = rng.uniform(-3.5, 3.5)
    img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(238, 234, 226))

    # 2. Uneven ambient lighting / shadow gradient
    arr = np.asarray(img, dtype=np.float32)
    gx = np.linspace(rng.uniform(0.82, 0.96), rng.uniform(1.0, 1.08), w, dtype=np.float32)[None, :, None]
    gy = np.linspace(rng.uniform(0.88, 1.02), rng.uniform(0.85, 1.04), h, dtype=np.float32)[:, None, None]
    arr = np.clip(arr * gx * gy, 0, 255)

    # 3. Sensor Gaussian noise
    noise_sigma = rng.uniform(3.0, 8.5)
    arr = np.clip(arr + np_rng.normal(0.0, noise_sigma, size=arr.shape), 0, 255).astype(np.uint8)
    out = Image.fromarray(arr, mode="RGB")

    # 4. Slight focus softness + contrast jitter
    if rng.random() < 0.65:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.9)))
    out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.88, 1.08))

    # 5. JPEG compression artifacts
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    quality = rng.randint(58, 82)
    out.save(buf, format="JPEG", quality=quality)
    if dst_path.suffix.lower() in (".jpg", ".jpeg"):
        dst_path.write_bytes(buf.getvalue())
    else:
        buf.seek(0)
        Image.open(buf).save(dst_path)
    return dst_path


def _ensure_current_time_line(rec: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    out = copy.deepcopy(rec)
    if out.get("modality") == "vlm_map_reduce_batch":
        return out
    sys_msg = out["messages"][0]["content"]
    if not isinstance(sys_msg, str) or "CURRENT TIME:" in sys_msg:
        return out

    earliest_dt: datetime | None = None
    earliest_tz = "Z"
    for m in out["messages"]:
        txt = json.dumps(m, ensure_ascii=False)
        for match in _ISO_RE.finditer(txt):
            dt = datetime.strptime(f"{match.group(1)}T{match.group(2)}", "%Y-%m-%dT%H:%M:%S")
            if earliest_dt is None or dt < earliest_dt:
                earliest_dt = dt
                earliest_tz = match.group(3)

    if earliest_dt is not None:
        anchor_hour = max(5, min(earliest_dt.hour - 1, 8))
        anchor_minute = 30 if earliest_dt.hour <= 8 else rng.choice((0, 15, 30))
        anchor_dt = earliest_dt.replace(hour=anchor_hour, minute=anchor_minute, second=0)
        tz_label = earliest_tz
    else:
        day_offset = rng.randint(0, 1400)
        anchor_dt = (datetime(2025, 1, 15) + timedelta(days=day_offset)).replace(
            hour=rng.randint(6, 21),
            minute=rng.choice((0, 15, 30, 45)),
            second=0,
        )
        tz_label = rng.choice(_TIMEZONES)

    weekday = _WEEKDAYS_EN[anchor_dt.weekday()]
    out["messages"][0]["content"] = (
        f"{sys_msg}\nCURRENT TIME: {anchor_dt.strftime('%Y-%m-%dT%H:%M:%S')}{tz_label} ({weekday})."
    )
    return out


def _normalize_tool_error_payloads(rec: dict[str, Any]) -> int:
    fixed = 0
    for m in rec["messages"]:
        if m["role"] != "tool":
            continue
        try:
            payload = json.loads(m["content"])
        except (ValueError, TypeError):
            continue
        if not isinstance(payload, dict):
            continue
        is_error = payload.get("status") == "error" or "error" in payload or "errorCode" in payload
        if not is_error:
            continue
        keys = set(payload.keys())
        if keys == {"error"} and isinstance(payload["error"], str) and payload["error"] not in _LIVII_ERRORS:
            continue
        code_or_err = payload.get("errorCode") or payload.get("error") or ""
        msg = payload.get("message") or ""
        if code_or_err in _LIVII_ERRORS:
            canon_msg = _LIVII_ERRORS[code_or_err]
        elif isinstance(msg, str) and msg.strip():
            canon_msg = msg.strip()
        elif isinstance(code_or_err, str) and code_or_err.strip():
            canon_msg = code_or_err.strip()
        else:
            canon_msg = _LIVII_ERRORS["persistenceFailed"]
        m["content"] = json.dumps({"error": canon_msg}, ensure_ascii=False)
        fixed += 1
    return fixed


def to_stage1_text_mlx_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Export a pure-text record with 100% homogeneous str content schema (zero leaked metadata)."""
    out = convert_arguments_format(rec, mode="json_string")
    for k in list(out.keys()):
        if k in _STRIPPED_EXPORT_KEYS or k == "images":
            out.pop(k, None)

    msgs: list[dict[str, Any]] = []
    has_reasoning = False
    for m in out["messages"]:
        nm = copy.deepcopy(m)
        nm.pop("images", None)
        if isinstance(nm.get("reasoning_content"), str) and nm["reasoning_content"].strip():
            has_reasoning = True
        if "content" in nm and not isinstance(nm["content"], str):
            if isinstance(nm["content"], list):
                nm["content"] = " ".join(p.get("text", "") for p in nm["content"] if isinstance(p, dict)).strip()
            else:
                nm["content"] = "" if nm["content"] is None else str(nm["content"])
        msgs.append(nm)

    persona = _detect_persona(msgs[0]["content"])
    enable_thinking = persona == "strategist" and has_reasoning
    return {
        "messages": msgs,
        "tools": out.get("tools") if out.get("tools") is not None else copy.deepcopy(TOOL_SPECS),
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }


def to_stage2_vlm_mlx_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Export a VLM record with 100% homogeneous list[dict] content schema (zero leaked metadata)."""
    out = convert_arguments_format(rec, mode="json_string")
    images = list(out.get("images") or [])
    for k in list(out.keys()):
        if k in _STRIPPED_EXPORT_KEYS:
            out.pop(k, None)

    msgs: list[dict[str, Any]] = []
    inserted_images = False
    has_reasoning = False
    for m in out["messages"]:
        nm = copy.deepcopy(m)
        nm.pop("images", None)
        if isinstance(nm.get("reasoning_content"), str) and nm["reasoning_content"].strip():
            has_reasoning = True
        if "content" in nm:
            c = nm["content"]
            if isinstance(c, str):
                parts: list[dict[str, Any]] = []
                if nm["role"] == "user" and images and not inserted_images:
                    parts.extend({"type": "image", "image": p} for p in images)
                    inserted_images = True
                parts.append({"type": "text", "text": c})
                nm["content"] = parts
            elif isinstance(c, list):
                nm["content"] = c
                if nm["role"] == "user" and any(isinstance(p, dict) and p.get("type") == "image" for p in c):
                    inserted_images = True
        msgs.append(nm)

    sys_text = " ".join(p.get("text", "") for p in msgs[0].get("content", []) if isinstance(p, dict))
    persona = _detect_persona(sys_text)
    enable_thinking = persona == "strategist" and not images and has_reasoning
    return {
        "messages": msgs,
        "images": images,
        "tools": out.get("tools") if out.get("tools") is not None else [],
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }


def validate_exported_jsonl_schema(path: Path, *, expected_stage: str) -> dict[str, Any]:
    """Validate exported JSONL with PyArrow (+ HuggingFace datasets if installed)."""
    import pyarrow.json as paj

    rows = _load_jsonl(path)
    if not rows:
        return {"path": str(path), "rows": 0, "pyarrow_ok": True, "datasets_ok": None}

    for i, r in enumerate(rows):
        for forbidden_key in _STRIPPED_EXPORT_KEYS:
            if forbidden_key in r:
                raise ValueError(f"{path}:{i} contains leaked metadata key {forbidden_key!r}")
        for m in r["messages"]:
            if "content" in m:
                if expected_stage == "stage1_text" and not isinstance(m["content"], str):
                    raise TypeError(f"{path}:{i} stage1_text requires str content, got {type(m['content']).__name__}")
                if expected_stage == "stage2_vlm" and not isinstance(m["content"], list):
                    raise TypeError(f"{path}:{i} stage2_vlm requires list content, got {type(m['content']).__name__}")

    table = paj.read_json(str(path))
    assert table.num_rows == len(rows), f"PyArrow row mismatch: {table.num_rows} != {len(rows)}"

    datasets_ok: bool | None = None
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]

        ds = load_dataset("json", data_files=str(path), split="train")
        assert len(ds) == len(rows)
        datasets_ok = True
    except ImportError:
        datasets_ok = None

    return {"path": str(path), "rows": len(rows), "pyarrow_ok": True, "datasets_ok": datasets_ok}


def enforce_opener_cap(rows: list[dict[str, Any]], *, max_share: float = 0.01, min_cap: int = 1) -> tuple[list[dict[str, Any]], int]:
    """Enforce strict <= max_share cap per 4-word assistant opener."""
    if not rows:
        return [], 0
    cap = max(min_cap, int(math.floor(len(rows) * max_share)))
    counts: Counter[str] = Counter()
    kept: list[dict[str, Any]] = []
    dropped = 0
    for r in rows:
        opener = assistant_4word_opener(r)
        if opener and counts[opener] >= cap:
            dropped += 1
            continue
        if opener:
            counts[opener] += 1
        kept.append(r)
    return kept, dropped


def assemble_v4(
    v4_dir: Path,
    *,
    jaccard_threshold: float = 0.35,
    cosine_threshold: float = 0.85,
    opener_max_share: float = 0.01,
    apply_photo_degradation: bool = True,
    use_sentence_transformers: bool = False,
) -> dict[str, Any]:
    """Ingest generated batches under v4_dir, enforce 10/10 gates, and export homogeneous MLX splits."""
    rng = random.Random(_RNG_SEED)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "valid": [], "test_ood": []}
    skipped: Counter[str] = Counter()
    tool_errors_normalized = 0

    indexes = {
        "train": HybridDedupeIndex(
            jaccard_threshold=jaccard_threshold,
            cosine_threshold=cosine_threshold,
            use_sentence_transformers=use_sentence_transformers,
        ),
        "valid": HybridDedupeIndex(
            jaccard_threshold=jaccard_threshold,
            cosine_threshold=cosine_threshold,
            use_sentence_transformers=use_sentence_transformers,
        ),
        "test_ood": HybridDedupeIndex(
            jaccard_threshold=jaccard_threshold,
            cosine_threshold=cosine_threshold,
            use_sentence_transformers=use_sentence_transformers,
        ),
    }
    batch_hashes: set[str] = set()

    def _copy_media(wrapped: dict[str, Any], src_dir: Path, idx_seed: int) -> dict[str, Any]:
        rec = copy.deepcopy(wrapped["record"])
        mod = rec.get("modality") or wrapped.get("modality")
        if mod == "vlm_map_reduce_consolidate":
            rec.pop("images", None)
            for m in rec["messages"]:
                m.pop("images", None)
            return rec
        if mod == "vlm_map_reduce_batch":
            rec.pop("tools", None)

        new_imgs: list[str] = []
        for j, rel in enumerate(rec.get("images", [])):
            src = src_dir / rel
            if not src.exists():
                continue
            dest_rel = f"media_images/{src_dir.name}/{Path(rel).parent.name}_{Path(rel).name}"
            dest = v4_dir / dest_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if apply_photo_degradation and src.suffix.lower() in (".png", ".jpg", ".jpeg"):
                degrade_image_photorealistic(src, dest, seed=_RNG_SEED + idx_seed * 31 + j)
            else:
                shutil.copy2(src, dest)
            new_imgs.append(dest_rel)
        if new_imgs:
            rec["images"] = new_imgs
            for m in rec["messages"]:
                if isinstance(m.get("images"), list):
                    m["images"] = list(new_imgs)
        return rec

    row_counter = 0
    for folder in sorted(v4_dir.iterdir()):
        if not folder.is_dir() or folder.name in ("exports", "media_images"):
            continue
        for fname, is_media in (("text_examples.jsonl", False), ("media_examples.jsonl", True)):
            src_file = folder / fname
            if not src_file.exists():
                continue
            for raw in _load_jsonl(src_file):
                row_counter += 1
                raw_split = raw.get("target_split", "train")
                split = "test_ood" if raw_split in ("test", "test_ood") else raw_split
                if split not in splits:
                    split = "train"
                rec = _copy_media(raw, folder, row_counter) if is_media else copy.deepcopy(raw.get("record", raw))
                mod = rec.get("modality") or raw.get("modality") or "text"

                if is_legacy_orb_record(rec):
                    skipped[f"{folder.name}:legacy_orb_retired"] += 1
                    continue

                rec = _ensure_current_time_line(rec, rng)
                tool_errors_normalized += _normalize_tool_error_payloads(rec)

                defects = check_grammar_and_brand_defects(rec)
                if defects:
                    skipped[f"{folder.name}:defect:{defects[0]}"] += 1
                    continue

                allow_img_val = is_media and mod != "vlm_map_reduce_consolidate"
                res = validate_record(
                    rec,
                    allow_media=allow_img_val,
                    media_root=v4_dir if allow_img_val else None,
                    expected_brand="livii",
                    require_standard_tools=(mod != "vlm_map_reduce_batch"),
                )
                if not res.ok:
                    skipped[f"{folder.name}:invalid:{res.errors[0][:40]}"] += 1
                    continue

                if mod == "vlm_map_reduce_batch":
                    rh, mh = record_hash(rec), messages_hash(rec)
                    if rh in batch_hashes or mh in batch_hashes:
                        skipped[f"{folder.name}:dup_batch"] += 1
                        continue
                    batch_hashes.add(rh)
                    batch_hashes.add(mh)
                else:
                    dup_found = False
                    for idx_name, idx_obj in indexes.items():
                        is_dup, reason, _ = idx_obj.check(rec)
                        if is_dup:
                            skipped[f"{folder.name}:dup_vs_{idx_name}:{reason}"] += 1
                            dup_found = True
                            break
                    if dup_found:
                        continue
                    indexes[split].add(rec, source=f"{folder.name}:{row_counter}")

                splits[split].append(rec)

    opener_dropped: dict[str, int] = {}
    for sp_name in ("train", "valid", "test_ood"):
        splits[sp_name], dropped = enforce_opener_cap(splits[sp_name], max_share=opener_max_share)
        opener_dropped[sp_name] = dropped

    _write_jsonl(v4_dir / "train_v4.jsonl", splits["train"])
    _write_jsonl(v4_dir / "valid_v4.jsonl", splits["valid"])
    _write_jsonl(v4_dir / "test_ood_v4.jsonl", splits["test_ood"])

    exports_dir = v4_dir / "exports"
    schema_checks: list[dict[str, Any]] = []
    for sp_name, rows in splits.items():
        text_rows = [to_stage1_text_mlx_record(r) for r in rows if not r.get("images")]
        vlm_rows = [to_stage2_vlm_mlx_record(r) for r in rows if r.get("images")]

        s1_path = exports_dir / f"stage1_text_{sp_name}_mlx.jsonl"
        s2_path = exports_dir / f"stage2_vlm_{sp_name}_mlx.jsonl"
        _write_jsonl(s1_path, text_rows)
        _write_jsonl(s2_path, vlm_rows)
        schema_checks.append(validate_exported_jsonl_schema(s1_path, expected_stage="stage1_text"))
        schema_checks.append(validate_exported_jsonl_schema(s2_path, expected_stage="stage2_vlm"))

    report = {
        "counts": {k: len(v) for k, v in splits.items()},
        "opener_cap_dropped": opener_dropped,
        "skipped": dict(skipped),
        "tool_errors_normalized": tool_errors_normalized,
        "schema_checks": schema_checks,
    }
    (v4_dir / "v4_assembly_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Assemble v4 curated splits and homogeneous Stage-1/Stage-2 MLX exports.")
    parser.add_argument("--v4-dir", default="generated/v4")
    parser.add_argument("--jaccard-threshold", type=float, default=0.35)
    parser.add_argument("--cosine-threshold", type=float, default=0.85)
    parser.add_argument("--opener-max-share", type=float, default=0.01)
    parser.add_argument("--no-photo-degradation", action="store_true")
    parser.add_argument("--use-sentence-transformers", action="store_true")
    args = parser.parse_args()

    report = assemble_v4(
        Path(args.v4_dir),
        jaccard_threshold=args.jaccard_threshold,
        cosine_threshold=args.cosine_threshold,
        opener_max_share=args.opener_max_share,
        apply_photo_degradation=not args.no_photo_degradation,
        use_sentence_transformers=args.use_sentence_transformers,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
