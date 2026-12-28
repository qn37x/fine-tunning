# AGENTS.md

Guidance for AI agents working in `/home/qn37x/Projects/Livii/fine-tunning`.

## Overview

This directory contains the bilingual (**English / Spanish**) tool-calling SFT dataset for **Neblii**, a personal daily planning companion.

- **Current contents:** Curated v2 JSONL splits (5 files, ~31.4 MB) plus the `dataset_gen/` Python CLI package (pure stdlib, 115 unit tests), `scripts/curate_v3.py`, `scripts/assemble_v3.py`, and staged v3 datasets under gitignored `generated/v3/`.
- **Version control:** Local git repository on `main` (existing `*.jsonl` corpus files and `generated/` are gitignored).
- **Default assumption:** Treat the `*_clean.jsonl` files as curated source-of-truth v2 splits. Do not overwrite them without explicit approval and a post-edit validation pass; stage new work under `generated/v3/` or explicit backup/merge flows (`dataset_gen merge --apply`).

## Tooling & v3 Pipeline (`dataset_gen/` + `scripts/`)

- **`dataset_gen/`** (see [README.md](file:///home/qn37x/Projects/Livii/fine-tunning/README.md)): pure Python 3 stdlib CLI (`python3 -m dataset_gen`) aligned to `qn37x/Orbitoa` `main` (`mlx-community/Qwen3.5-2B-4bit` & `Qwen3.5-4B-4bit` VLM).
  - Subcommands: `generate`, `generate-media`, `validate`, `export`, `merge` (dry-run by default), `models`.
  - Brand options: `--brand livii` (default, v2 honesty/scoping rules with canonical `Livii` branding), `--brand neblii` (legacy v2 clean corpus), `--brand livii-strict` (verbatim `Orbitoa/main` prompts).
  - `agy` CLI note: defaults `use_json_schema=False` (passing `--json-schema` causes `agy -p` print timeouts on this host) and `no_server=False` (reuses shared CLI server for speed & prompt caching).
  - Media support: ingests real photos via `--media-dir` (ImageMagick resource limits, `-strip`, `[0]` frame selector, streaming JPEG pixel-bomb protection) and generates 25 bilingual SVG→PNG/JPEG fixtures covering 1–3 photo direct VLM (`1024px`/`512px`) and 4+ photo batched visual map-reduce (`512px`, `vlm_map_reduce_batch` omitting `tools`, `vlm_map_reduce_consolidate` omitting `images`).
- **Tests:** `python3 -m unittest discover -s tests` (115 tests passing).
- **Staged v3 corpus (`generated/v3/`, built via `scripts/curate_v3.py` & `scripts/assemble_v3.py`):**
  - `train_v3.jsonl` (**1,660** rows), `valid_v3.jsonl` (**133** rows), `test_ood_v3.jsonl` (**35** disjoint OOD rows), plus `test_clean_normalized.jsonl` (**244** legacy regression rows).
  - Exports under `generated/v3/exports/*_mlx.jsonl` have single-encoded `function.arguments` JSON strings, `chat_template_kwargs.enable_thinking` (`False` when `reasoning_content` is absent to prevent Qwen 3.5 empty-`<think>` collapse), and Qwen3.5-VL `[{"type":"image","image":...}, ..., {"type":"text","text":...}]` user content arrays (run `mlx_vlm.lora` with CWD = `generated/v3`).
  - Audited across 3 independent **Gemini Carbon (High)** rounds: **Overall `3.2 → 6.1 → 8.0 / 10`** (2B Reliability `8.3`, 4B Capability `8.6`, Eval Trustworthiness `7.6`, Multimodal `5.8`). `0` `Neblii` leaks, `0` wrong weekdays / past-scheduled tasks, `0` `>=0.50` cross-split leaks vs `test_ood_v3`, `0.00%` defect rate, canonical `TOOL_SPECS` & `{"error": "<msg>"}` tool-error JSON.

## File Inventory

| File | Size | Rows | Top-level keys | Role |
| --- | ---: | ---: | --- | --- |
| `train_clean.jsonl` | 25,878,093 B (~24.7 MB) | 4,147 | `messages`, `tools` | Clean training split (89.59% of clean corpus) |
| `valid_clean.jsonl` | 1,478,250 B (~1.4 MB) | 238 | `messages`, `tools` | Clean validation split (5.14% of clean corpus) |
| `test_clean.jsonl` | 1,515,275 B (~1.4 MB) | 244 | `messages`, `tools` | Clean held-out test split (5.27% of clean corpus) |
| `synthetic_examples.jsonl` | 407,216 B (~398 KB) | 64 | `synthetic_id`, `target_split`, `behavior_tag`, `language`, `provenance`, `record` | Provenance manifest of curated v2 synthetic rows (**already merged** into `*_clean.jsonl`) |
| `rejected_examples.jsonl` | 2,827,823 B (~2.7 MB) | 435 | `original_split`, `original_index`, `reason_code`, `detail`, `record` | Quarantine log of v1 rows excluded from `*_clean.jsonl` |

## Dataset Lineage & Split Accounting

The clean splits trace back to an exact 5,000-row v1 base corpus (4,500 train / 250 valid / 250 test):

| Split | v1 Base | Rejected | Retained Base | Synthetic Added (v2) | Clean Total | Share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 4,500 | -389 | 4,111 | +36 | **4,147** | 89.59% |
| `valid` | 250 | -26 | 224 | +14 | **238** | 5.14% |
| `test` | 250 | -20 | 230 | +14 | **244** | 5.27% |
| **Total** | **5,000** | **-435** | **4,565** | **+64** | **4,629** | **100.00%** |

> **Important:** Every record inside `synthetic_examples.jsonl` (`record` field) is **already present verbatim** in its `target_split` (`train_clean.jsonl`: 36, `valid_clean.jsonl`: 14, `test_clean.jsonl`: 14). **Never append `synthetic_examples.jsonl` into `*_clean.jsonl` again.**

## Record Format & Tool-Calling Contract

### Wrapper difference
- `train_clean.jsonl`, `valid_clean.jsonl`, `test_clean.jsonl`: bare `{"messages": [...], "tools": [...]}` per line.
- `synthetic_examples.jsonl` and `rejected_examples.jsonl`: wrap that exact object under `"record": {"messages": [...], "tools": [...]}` alongside metadata keys.

### Message shapes in `*_clean.jsonl`
- `system`: `{"role": "system", "content": "<str>"}` (always index 0; exactly one per conversation).
- `user`: `{"role": "user", "content": "<str>"}` (1 or 2 turns per conversation).
- `assistant` (tool call): `{"role": "assistant", "tool_calls": [{"id": "<str>", "type": "function", "function": {"name": "<str>", "arguments": {<dict>}}}]}`.
  - The `"content"` key is **omitted** on every tool-calling assistant message in the clean splits (never `null`, `""`, or `<think>`).
  - **`function.arguments` is a JSON object (`dict`), not a JSON-encoded string.** Many trainers and OpenAI-compatible chat templates expect `arguments` serialized via `json.dumps(...)`—convert at training/export time if your pipeline requires strings.
  - Exactly **1 tool call** per tool-calling assistant message across all 5,731 clean calls (no parallel tool calls).
- `tool`: `{"role": "tool", "tool_call_id": "<str>", "name": "<str>", "content": "<JSON string>"}`.
  - Every `tool_call_id` matches its preceding assistant `tool_calls[0].id`.
  - `content` is always a valid JSON-encoded string.
- `assistant` (final text): `{"role": "assistant", "content": "<str>"}` (plain text, 46–284 chars, speech-ready).

### Available tools (6 functions, ~6 KB repeated per row)

| Tool | Required args | Optional args | Clean calls (train / valid / test) | Notes |
| --- | --- | --- | --- | --- |
| `create_task` | `title` | `emoji`, `colorHex`, `durationMinutes`, `scheduledStartISO`, `subtasks` | 2,771 / 152 / 148 (**3,071**) | Pastel `colorHex` palette: `#C7E2F0`, `#D7E7D0`, `#FFF8E7`, `#F4E9B8`, `#F5D6C3`. Tool response `sectionRaw` values: `anytime`, `morning`, `day`, `evening`. |
| `list_today_tasks` | *(none)* | *(none)* | 1,299 / 68 / 71 (**1,438**) | Called before fixed-time `create_task` scheduling (`1,433` paired calls; `5` standalone conflict/empty/error rows). |
| `create_action_plan` | `planTitle`, `tasksJSON` | *(none)* | 580 / 27 / 36 (**643**) | `tasksJSON` is a **JSON-encoded string** array of objects with `title`, `emoji`, `priority`, `durationMinutes`, `subtasks`. |
| `add_subtasks_to_task` | `taskId`, `steps` | *(none)* | 188 / 10 / 6 (**204**) | `taskId` is the UUID returned by a prior `create_task` response (`203` paired; `1` error row). |
| `get_workspace_snapshot` | *(none)* | `scope` (`active`, `all`, `today`, `inbox`) | 155 / 19 / 16 (**190**) | Always called before `propose_workspace_changes` (`185` paired; `5` empty/error rows). |
| `propose_workspace_changes` | `planTitle`, `operations_json` | *(none)* | 154 / 17 / 14 (**185**) | `operations_json` is a **JSON-encoded string** array of operations (13 op types below). |

### Observed tool-call sequences across clean splits (4,629 rows)
- `('create_task',)` — 1,435 (1,287 / 76 / 72)
- `('list_today_tasks', 'create_task')` — 1,433 (1,297 / 66 / 70)
- `()` (no tool calls) — 719 (638 / 38 / 43)
- `('create_action_plan',)` — 643 (580 / 27 / 36)
- `('create_task', 'add_subtasks_to_task')` — 203 (187 / 10 / 6)
- `('get_workspace_snapshot', 'propose_workspace_changes')` — 185 (154 / 17 / 14)
- `('list_today_tasks',)` — 5 (2 / 2 / 1)
- `('get_workspace_snapshot',)` — 5 (1 / 2 / 2)
- `('add_subtasks_to_task',)` — 1 (1 / 0 / 0)

Conversation role topologies (all 4,629 clean rows):
- Single-turn (`4,244` rows): `sys→user→asst` (719), `sys→user→asst→tool→asst` (2,089), `sys→user→asst→tool→asst→tool→asst` (1,436).
- Two-turn (`385` rows): `sys→user→asst→tool→asst→user→asst→tool→asst` (203; add subtasks follow-up), `sys→user→asst→user→asst→tool→asst→tool→asst` (182; clarifying cutoff time before scheduling).

### `propose_workspace_changes` operations (clean totals)
`move_task` (153), `complete_task` (153), `create_list` (151), `update_task` (10), `merge_tasks` (4), `delete_task` (3), `convert_to_routine` (3), `update_list` (3), `add_subtasks` (3), `delete_list` (2), `reopen_task` (2), `create_task` (2), `reorder_tasks` (1).

## System Prompts (v2 Personas)

All clean records use exactly **6 v2 system prompts** (3 personas × 2 device-language variants: `English` and `Spanish`):

| Persona | Prompt length | Train (EN / ES) | Valid (EN / ES) | Test (EN / ES) | Clean Total | Tool behavior observed |
| --- | ---: | --- | --- | --- | ---: | --- |
| Daily planning companion | 1,705 chars | 3,342 (1,668 / 1,674) | 196 (100 / 96) | 199 (102 / 97) | **3,737** (80.73%) | All 6 tools + 470 no-tool rows |
| Productivity & planning strategist | 1,368 chars | 580 (296 / 284) | 27 (12 / 15) | 36 (18 / 18) | **643** (13.89%) | **100%** call `('create_action_plan',)` |
| Warm & grounded companion | 858 chars | 225 (116 / 109) | 15 (7 / 8) | 9 (3 / 6) | **249** (5.38%) | **0%** call tools |

Key v2 rules enforced by these prompts:
- Speak in first person as Neblii; never mention internal models, architectures, engines, or diagnostics.
- Respond—including `planTitle`, task titles, subtasks, and chat summary—in the exact language the user used (falling back to device language if unclear).
- Plain-text concise replies (1–3 sentences; 1–2 for strategist), no Markdown headings/long lists/LaTeX (and no emojis for the warm companion).
- Only create requested/strictly necessary tasks; report tool errors/empty results honestly without claiming success.
- Check `list_today_tasks` before fixed-time scheduling; check `get_workspace_snapshot` before editing existing lists/tasks via `propose_workspace_changes` using exact refs (`L1`, `T1`, `tempId`).

> `rejected_examples.jsonl` contains **older v1 system prompts** (lengths `1,055`, `1,368`, and `776` chars) without the honesty/scoping rules. Do not reuse prompts from `rejected_examples.jsonl`.

## Verified Cleanliness & Stats (`*_clean.jsonl`)

- **Encoding & syntax:** UTF-8 without BOM, LF line endings, trailing newline, 0 empty lines, 0 JSON parse errors, 0 `U+FFFD`/NUL characters.
- **Uniqueness & leakage:** 0 exact/message/user-text duplicates within or across `train`, `valid`, and `test`. 0 records from `rejected_examples.jsonl` appear in any clean split.
- **Tool integrity:** 0 missing required args, 0 unexpected arg keys, 0 invalid JSON inside `operations_json`/`tasksJSON`, 0 invalid JSON tool responses, 0 `tool_call_id` mismatches or unanswered calls.
- **Formatting hygiene:** 0 `<think>` tags, 0 Markdown bullet lists, 0 Markdown headings, 0 LaTeX blocks, 0 code fences in any clean message.
- **Language balance:** EN `2,322` (train `2,080` / valid `119` / test `123`) vs ES `2,307` (train `2,067` / valid `119` / test `121`).
- **Message sizes:** 3–9 messages/row (median 5, p95 9); total message `content` chars 1,152–3,050 (median ~2,248; excludes `tools` schema and `tool_calls` JSON); user chars 45–317; final assistant reply chars 46–284.
- **PII note:** 0 emails and 0 URLs across all 5 files. Phone-like regex matches are synthetic UUID fragments, not phone numbers.

## Synthetic & Rejected Files

### `synthetic_examples.jsonl` (64 rows)
- Language: exact 50/50 split (`32` `es-MX`, `32` `en-US`).
- Persona: `60` Daily planning companion (`1,705` chars), `4` Strategist (`1,368` chars), `0` Warm companion.
- Provenance: `62` `synthetic_v2_curated` (`SYN-0001`–`SYN-0062`) and `2` `hand_curated_senior_audit_v2` (`synth_ws_create_task_es_01` in `train`, `synth_ws_create_task_en_02` in `valid`).
- Covers **24 `behavior_tag`s** targeting edge cases: workspace mutations (`ws_update_task`, `ws_merge_duplicates`, `ws_delete_task`, `ws_delete_list`, `ws_reopen_task`, `ws_convert_routine` / `ws_convert_to_routine`, `ws_move_task`, `ws_complete_task`, `ws_update_list`, `ws_create_task_in_list`, `ws_reorder_tasks`, `ws_update_list_and_add_subtasks`, `ws_add_subtasks`), `out_of_scope_no_tool`, `schedule_conflict_no_fit`, `avoid_duplicate_existing_task`, `user_change_of_mind`, `clean_scoped_plan`, empty snapshots/schedules, and tool errors (`tool_error_persistence`, `tool_error_store_unavailable`, `tool_error_task_not_found`).

### `rejected_examples.jsonl` (435 rows)
Excluded from `*_clean.jsonl` for 4 `reason_code`s (208 EN / 227 ES; 389 train / 26 valid / 20 test):
- `semantic_cross_domain_contamination` (`347`): unrelated personal errands injected into `create_action_plan` (v1 strategist prompt; 16 unique injected task strings).
- `exact_structural_duplicate` (`47`): duplicate `(lang, tools, titles, ws_ops)` structure on `create_task` rows.
- `awkward_template_verb_collision` (`40`): doubled template verbs (e.g., `'Porfa organiza organizar'`, `'Anota anotar'`, `'add plan'`).
- `cross_split_near_duplicate` (`1`): valid row with 3-gram Jaccard similarity `0.659 >= 0.65` against an earlier split.

Note: `361` rejected rows also contain `<think>...</think>` text in `content` alongside `tool_calls`. Keep `rejected_examples.jsonl` out of SFT training; use it only for regression tests, filter calibration, or explicit negative-example analysis.

## Known Gaps, Skew & Gotchas

1. **Schema inconsistency on 2 hand-curated rows:** `synth_ws_create_task_es_01` (`train_clean.jsonl`) and `synth_ws_create_task_en_02` (`valid_clean.jsonl`) differ from all other 4,627 clean rows:
   - Each entry in `tools` includes an extra `"returns"` object.
   - `get_workspace_snapshot` tool response uses keys `("lists", "scope", "tasks")` with `id` instead of `("listCount", "lists", "taskCount", "tasks")` with `ref`.
   - `propose_workspace_changes` tool response uses `{"status": "proposed", "operationCount": ..., "requiresUserConfirmation": true}` instead of `{"status": "changes_preview_ready", "planTitle": ..., "operationCount": ..., "summary": ...}`.
   Normalize these if your trainer/evaluator enforces strict tool-definition equality or response schemas.
2. **`function.arguments` is a dict, not a string:** Serialize `arguments` to JSON string if targeting OpenAI/TRL/MLX templates that require string arguments, while keeping nested `operations_json` and `tasksJSON` intact (do not double-encode them).
3. **`create_action_plan` coverage gap:** Clean splits only have `2` or `3` main tasks (prompt allows 2–6), `2` or `3` subtasks per task (prompt allows 2–5), and **zero `low`-priority tasks** (`high` and `medium` only; `low` only existed in rejected rows).
4. **Workspace-edit operation skew:** Base `ORB` rows (`132` train / `10` valid / `8` test) exclusively perform `create_list` + `move_task` + `complete_task`. The other 10 `propose_workspace_changes` ops come **solely** from `synthetic_examples.jsonl` (only 1 `reorder_tasks` example across the entire corpus, in `train`; only 2 each for `delete_list`, `reopen_task`, `create_task`). Consider oversampling non-ORB workspace edits carefully if fine-tuning struggles with rare ops.
5. **Persona-to-tool shortcut risk:** Strategist (`1,368` chars) is 100% `create_action_plan` with zero clarifying-question or tool-error turns despite prompt rule 5. Warm companion (`858` chars) is 0% tool calls despite permitting calls on clear actionable intent.
6. **Sparse error recovery & zero parallel calls:** Only `6` tool-error rows exist across the entire clean corpus (`4` train / `1` valid / `1` test). Zero assistant turns emit multiple parallel `tool_calls`.
7. **No cross-language examples:** Device language in the system prompt matches the user message language 100% of the time in clean splits; cross-language input (e.g., Spanish user on an English-locale device) is untested.
8. **Narrow timestamp window:** All `1,433` `scheduledStartISO` values fall in `2026-12-26T08:40:00-06:00` to `2026-12-30T18:00:00-06:00` (fixed `-06:00` offset). If your training/eval injects a different "current date", verify the model does not memorize late-December 2026 timestamps.
9. **Minor tag typo in `synthetic_examples.jsonl`:** `ws_convert_routine` (2 rows) and `ws_convert_to_routine` (1 row) tag the same operation.
10. **Source ID distribution:** Non-synthetic clean rows are overwhelmingly templated `call_ORB-*` records (`3,462` train / `186` valid / `189` test), plus a small hand-authored batch (`call_0001`–`call_0018`: `14` train / `1` valid). Treat `valid_clean.jsonl` and `test_clean.jsonl` metrics alongside out-of-distribution real user prompts, since templated phrasing can inflate eval scores.

## Working Rules for Agents

- **Protect `test_clean.jsonl`:** Tune prompts, data curation, and hyperparameters against `valid_clean.jsonl`. Only evaluate on `test_clean.jsonl` for final reporting.
- **Prevent leakage:** Any newly added example must be checked against all existing splits for exact record/message duplicates, exact normalized user-text duplicates, and near-duplicate 3-gram Jaccard similarity (`>= 0.65`, matching the existing rejection threshold).
- **Preserve v2 contracts when augmenting data:**
  - Use only the 6 v2 system prompts and standard `tools` definitions (without `"returns"` unless intentionally unified across all rows).
  - Match `tool_call_id` 1:1 with `role: "tool"` responses; keep `content` omitted on tool-calling assistant turns; avoid `<think>` tags, Markdown lists/headings, and LaTeX.
  - Keep `operations_json` and `tasksJSON` valid JSON-encoded strings with required keys present.
  - Match EN/ES language across user prompt, tool payload strings (`planTitle`, `title`, `subtasks`), and final reply.
  - Record any new curated synthetic additions in `synthetic_examples.jsonl` with accurate `target_split`, `behavior_tag`, `language`, and `provenance`—and verify they appear once (not twice) in `*_clean.jsonl`.
- **Keep workspace clean:** Put temporary inspection scripts in scratch storage rather than leaving ad-hoc scripts in this directory.
- **Before finishing any dataset modification, verify with Python:**
  1. Valid JSONL (UTF-8, no BOM, LF, 0 blank/bad lines).
  2. Exact expected row counts and split accounting (`clean_base + synthetic = clean_total`).
  3. Zero duplicate `messages`/user-text within and across `train`/`valid`/`test`.
  4. Zero leakage from `rejected_examples.jsonl`.
  5. Valid tool names, required args, nested JSON (`operations_json`, `tasksJSON`), JSON tool responses, and 1:1 `tool_call_id` pairing.
  6. Consistent system prompt hashes (expected 6 v2 prompts) and `tools` schema hashes (note the 2 existing `hand_curated_senior_audit_v2` exceptions).
