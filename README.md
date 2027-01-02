# Livii v1 — On-Device Tool-Calling SFT/DPO Dataset Pipeline

Bilingual (**English / Spanish**) post-training dataset, contract validation, exact Qwen3.5 tokenizer release gate, and MLX 4-bit parity evaluation pipeline for **Livii** (`Qwen/Qwen3.5-2B` & `Qwen/Qwen3.5-4B` -> 4-bit MLX).

## Repository Layout

- `generated/v1/` — Canonical Livii v1 (Stage-1 Text) corpus (**2,348 SFT rows**: `1,700 train / 212 valid / 436 test_ood`, `max_tokens=3,309 < 4,096`, `P(empty|list_today_tasks)=10.81%`, `max_cross_split_cosine=0.3772`):
  - `staged/stage1_text_{train,valid,test_ood}.jsonl` (metadata-wrapped, `dict` `function.arguments`)
  - `exports/stage1_text_{train,valid,test_ood}_mlx.jsonl` (PyArrow-homogeneous MLX exports, JSON `str` `function.arguments`, `chat_template_kwargs.enable_thinking = false`)
  - `exports/stage1_text_dpo_pairs.jsonl` (**120** balanced bilingual DPO pairs across 6 categories × 20: `wrong_read_order`, `invalid_calendar_nested_json`, `no_tool_false_positive`, `rare_ws_ops_error`, `task_vs_calendar_disambiguation`, `weather_vs_tasks_disambiguation`)
  - `v1_assembly_report.json`, `v1_release_gate_report.json`, `baseline_diagnostics.json`
- `scripts/`:
  - `contracts_v1.py` — Frozen 9-tool specs, `CANONICAL_READ_ORDER`, `V1_SYSTEM_PROMPTS`, canonical responses, `WORKSPACE_OP_SPECS` (13 ops), `CALENDAR_OP_SPECS` (4 ops), `SWIFT_PARITY_NOTES`
  - `organic_v1_data.py` — Non-templated contrastive minimal pairs, trigger-word `NO_TOOL` abstentions, cross-language EN↔ES turns, prompt injections (`27/6/44` total), multi-turn disambiguations (`102/14/14` total), rare workspace/calendar ops, and 120 DPO pairs
  - `assemble_v1.py` — Self-contained, idempotent v1 sanitizer (`--base-staged-dir`), read-order canonicalizer, 3-split opener diversifier, cross-split leakage filter, and exporter
  - `qa_gate_v1.py` — Strict QA gate (nested-JSON fuzz checks, canonical read order, opener caps `<= 1%` train / `max(2, floor(n*0.01))` valid & test_ood, distinct-n, Jaccard/TF-IDF/hybrid cross-split leakage, PyArrow, DPO pairs)
  - `verify_v1_release_gate.py` — Exact `Qwen/Qwen3.5-2B` tokenizer + patched no-think `chat_template.jinja` release gate (excludes `*dpo*` on dir scans, enforces `chosen[0] != rejected[0]`)
  - `eval_mlx_4bit_parity.py` — Teacher-forced multi-turn greedy 4-bit MLX vs. BF16 parity evaluator wired to `WORKSPACE_OP_SPECS`/`CALENDAR_OP_SPECS`, quality floor flags (`--min-nested-json-pct`, `--max-no-tool-fp-pct`, `--min-order-agnostic-first-tool-pct`), `--save-predictions`, and `--bf16-predictions` flip diffs
- `dataset_gen/` — Pure Python 3 stdlib CLI package aligned to Livii v1 contracts and canonical read order
- `notebooks/livii_v1_lora_bf16_colab.ipynb` — Colab Stage-1 Text BF16 LoRA SFT notebook (`transformers>=5.x`, `epochs=2.5`, `EarlyStoppingCallback`, `README.md`, per-model HF uploads, `EVAL_BASE_MODELS=False`) + real TRL `DPOTrainer` cell (single divergent assistant turn `chosen[:1]` vs `rejected[:1]`) + auto-unassign (zero Stage-2 VLM)
- `.github/workflows/`:
  - `validate_v1_dataset.yml` — Unit tests, notebook JSON/AST check, `qa_gate_v1.py`, HF-cached `verify_v1_release_gate.py`
  - `convert_to_mlx.yml` — `macos-15` parallel matrix (`2b`/`4b`, `timeout-minutes: 300`, `mx.cpu` convert, `README.md`, `--bf16-predictions`, quality floors) + `collect-failed` → `fallback-g32` *fail-closed* workflow
- `tests/` — Unit test suite covering contracts, QA/fuzzing, release gate, parity floors/flip diffs, workflow YAML, and `dataset_gen`

## Quick Verification Commands

```bash
# 1. Unit tests
python3 -m unittest discover -s tests

# 2. Strict QA gate (nested-JSON, read order, diversity, leakage, PyArrow, DPO pairs)
python3 scripts/qa_gate_v1.py \
  generated/v1/exports/stage1_text_train_mlx.jsonl \
  generated/v1/exports/stage1_text_valid_mlx.jsonl \
  generated/v1/exports/stage1_text_test_ood_mlx.jsonl \
  --exports --check-leakage --check-read-order \
  --dpo-pairs generated/v1/exports/stage1_text_dpo_pairs.jsonl

# 3. Exact Qwen3.5 tokenizer & chat_template release gate
python3 scripts/verify_v1_release_gate.py \
  generated/v1/exports/stage1_text_train_mlx.jsonl \
  generated/v1/exports/stage1_text_valid_mlx.jsonl \
  generated/v1/exports/stage1_text_test_ood_mlx.jsonl \
  --dpo-pairs generated/v1/exports/stage1_text_dpo_pairs.jsonl \
  --json-out generated/v1/v1_release_gate_report.json

# 4. MLX 4-bit greedy parity check with quality floors & per-row BF16 flip diffs (on macOS Apple Silicon)
python3 scripts/eval_mlx_4bit_parity.py \
  --mlx-model-path dist_mlx/livii-qwen35-2b-v1-mlx-4bit \
  --eval-jsonl generated/v1/exports/stage1_text_test_ood_mlx.jsonl \
  --model-size 2b \
  --hf-baseline-repo qn37x/livii-qwen35-2b-v1-merged \
  --min-nested-json-pct 95.0 \
  --max-no-tool-fp-pct 3.0 \
  --save-predictions parity_reports/mlx_4bit_preds_2b_v1_g64.jsonl \
  --report-out parity_reports/mlx_4bit_parity_2b_v1_g64.json
```

## Canonical Read Order

Whenever multiple read tools are needed in one turn, Livii v1 enforces one deterministic sequence:

`get_workspace_snapshot -> list_today_tasks -> list_calendar_events -> get_weather`
