# Livii v1 — On-Device Tool-Calling SFT/DPO Dataset Pipeline

Bilingual (**English / Spanish**) post-training dataset, contract validation, exact Qwen3.5 tokenizer release gate, and MLX 4-bit parity evaluation pipeline for **Livii** (`Qwen/Qwen3.5-2B` & `Qwen/Qwen3.5-4B` -> 4-bit MLX).

## Repository Layout

- `generated/v1/` — Canonical Livii v1 (Stage-1 Text) corpus:
  - `staged/stage1_text_{train,valid,test_ood}.jsonl` (metadata-wrapped, `dict` `function.arguments`)
  - `exports/stage1_text_{train,valid,test_ood}_mlx.jsonl` (PyArrow-homogeneous MLX exports, JSON `str` `function.arguments`, `chat_template_kwargs.enable_thinking = false`)
  - `exports/stage1_text_dpo_pairs.jsonl` (80 quantization-resilient bilingual DPO/ORPO pairs targeting 2B MLX 4-bit failure modes)
  - `v1_assembly_report.json`, `v1_release_gate_report.json`, `baseline_diagnostics.json`
- `scripts/`:
  - `contracts_v1.py` — Frozen 9-tool specs, `CANONICAL_READ_ORDER`, `V1_SYSTEM_PROMPTS`, canonical responses, `SWIFT_PARITY_NOTES`
  - `organic_v1_data.py` — Non-templated contrastive minimal pairs, trigger-word `NO_TOOL` abstentions, cross-language EN↔ES turns, rare workspace/calendar ops, and 80 DPO pairs
  - `assemble_v1.py` — Self-contained v1 sanitizer, read-order canonicalizer, opener diversifier, cross-split leakage filter, and exporter
  - `qa_gate_v1.py` — Strict QA gate (nested-JSON fuzz checks, canonical read order, opener caps `<= 1%`, distinct-n, Jaccard/TF-IDF/hybrid cross-split leakage, PyArrow, DPO pairs)
  - `verify_v1_release_gate.py` — Exact `Qwen/Qwen3.5-2B` tokenizer + patched no-think `chat_template.jinja` release gate
  - `eval_mlx_4bit_parity.py` — Teacher-forced multi-turn greedy 4-bit MLX vs. BF16 parity evaluator with `--save-predictions` and `--bf16-predictions` flip diffs
- `dataset_gen/` — Pure Python 3 stdlib CLI package aligned to Livii v1 contracts and canonical read order
- `notebooks/livii_v1_lora_bf16_colab.ipynb` — Colab BF16 LoRA training notebook (+ optional DPO stage)
- `tests/` — Unit test suite covering contracts, QA/fuzzing, release gate, parity flip diffs, and `dataset_gen`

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

# 4. MLX 4-bit greedy parity check with per-row BF16 flip diffs (on macOS Apple Silicon)
python3 scripts/eval_mlx_4bit_parity.py \
  --mlx-model-path dist_mlx/livii-qwen35-2b-v1-mlx-4bit \
  --eval-jsonl generated/v1/exports/stage1_text_test_ood_mlx.jsonl \
  --model-size 2b \
  --hf-baseline-repo qn37x/livii-qwen35-2b-v1-merged \
  --save-predictions parity_reports/mlx_4bit_preds_2b_v1_g64.jsonl \
  --report-out parity_reports/mlx_4bit_parity_2b_v1_g64.json
```

## Canonical Read Order

Whenever multiple read tools are needed in one turn, Livii v1 enforces one deterministic sequence:

`get_workspace_snapshot -> list_today_tasks -> list_calendar_events -> get_weather`
