# AGENTS.md

Guidance for AI agents working in `/home/qn37x/Projects/Livii/fine-tunning`.

## Overview

This repository houses the clean-slate **Livii v1 (Stage-1 Text)** bilingual (**English / Spanish**) tool-calling SFT/DPO dataset and verification pipeline for on-device **Qwen3.5-2B** and **Qwen3.5-4B** (4-bit MLX).

- All legacy versions and obsolete artifacts (`v2` `*_clean.jsonl`, `v3`, `v4`, `v4_1`, `v4_2`) were removed after harvesting diagnostics into [baseline_diagnostics.json](file:///home/qn37x/Projects/Livii/fine-tunning/generated/v1/baseline_diagnostics.json).
- Active corpus lives exclusively under `generated/v1/`.

## Active Architecture

| Path | Role |
| --- | --- |
| `scripts/contracts_v1.py` | Frozen 9-tool `TOOL_SPECS_V1`, `CANONICAL_READ_ORDER`, `V1_SYSTEM_PROMPTS`, canonical tool/task-item schemas, `WORKSPACE_OP_SPECS` (13 ops), `CALENDAR_OP_SPECS` (4 ops), `ALLOWED_HEXES`, `TOOL_ERROR_MESSAGES`, `SWIFT_PARITY_NOTES` |
| `scripts/organic_v1_data.py` | Non-templated bilingual contrastive pairs, trigger-word `NO_TOOL` abstentions, cross-language EN↔ES turns, rare workspace/calendar ops, 4-read chains, and 80 DPO pairs |
| `scripts/assemble_v1.py` | Self-contained v1 assembler, sanitizer, read-order canonicalizer, opener diversifier, leakage filter, and exporter |
| `scripts/qa_gate_v1.py` | Strict QA gate: nested-JSON fuzz/validation (`startISO < endISO`, `priority in {high,medium,low}`, grounded refs), canonical read order, opener caps (`<= 1%`), distinct-n, Jaccard (`< 0.35`), TF-IDF `(1,2)` cosine (`< 0.40`), offline hybrid proxy (`< 0.45`), PyArrow, DPO validation |
| `scripts/verify_v1_release_gate.py` | Exact `Qwen/Qwen3.5-2B` tokenizer + patched no-think `chat_template.jinja` release gate (`p50`/`p95`/`p99`/`max < 4096`, `0` Jinja crashes, `0` `<think>` leaks, `P(empty|list_today_tasks) <= 35%`, PyArrow, DPO pairs) |
| `scripts/eval_mlx_4bit_parity.py` | Teacher-forced multi-turn greedy 4-bit MLX vs. BF16 parity evaluator with strict nested-JSON checks, `order_agnostic_first_tool_pct`, `set_match_pct`, `top_errors`, `--save-predictions`, and `--bf16-predictions` flip diffs |
| `dataset_gen/` | Pure stdlib generation/validation CLI package aligned to Livii v1 contracts & canonical read order |
| `notebooks/livii_v1_lora_bf16_colab.ipynb` | Colab BF16 LoRA SFT notebook + optional DPO margin-widening cell |
| `.github/workflows/validate_v1_dataset.yml` | CI quality gate on `generated/v1/exports` and unit tests |
| `.github/workflows/convert_to_mlx.yml` | macOS-15 4-bit MLX conversion & greedy parity gate workflow |

## Canonical Contracts & Invariants

1. **Deterministic read order (100% enforced):**
   `get_workspace_snapshot -> list_today_tasks -> list_calendar_events -> get_weather`
2. **9 Orbitoa/Livii tools:** `get_workspace_snapshot`, `propose_workspace_changes`, `create_task`, `add_subtasks_to_task`, `list_today_tasks`, `create_action_plan`, `list_calendar_events`, `propose_calendar_changes`, `get_weather`.
3. **Export format (`generated/v1/exports/stage1_text_*_mlx.jsonl`):**
   - `function.arguments` is a single-encoded JSON `str` (for PyArrow schema homogeneity); parse to `dict` before Jinja `tojson`/`|items`.
   - `chat_template_kwargs.enable_thinking` is `false` (paired with Qwen3.5 no-think `chat_template.jinja` patch).
   - No `behavior_tag`, `scenario`, `synthetic_id`, `provenance`, `target_split`, or `modality` keys in exports.
   - `content` omitted on tool-calling assistant turns; no `<think>` tags or legacy `Neblii`/`Gemma` leaks.
4. **DPO export (`generated/v1/exports/stage1_text_dpo_pairs.jsonl`):**
   - 80 balanced bilingual pairs (20 each: `wrong_read_order`, `invalid_calendar_nested_json`, `no_tool_false_positive`, `rare_ws_ops_error`).
   - Every `chosen` completion is a complete, strictly valid conversation matching `tool_call_id` 1:1.

## Working Rules

- Protect `generated/v1/exports/stage1_text_test_ood_mlx.jsonl`: tune against `valid`, report final results on `test_ood`.
- Keep all legacy artifacts out of the repo; do not re-introduce versioned `v2`/`v3`/`v4*` directories or `*_clean.jsonl` files.
- Before committing dataset or validator changes, run `unittest`, `qa_gate_v1.py --exports --check-leakage --check-read-order --dpo-pairs ...`, and `verify_v1_release_gate.py`.
