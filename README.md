# dataset_gen — Orbitoa / Qwen3.5 Bilingual SFT Dataset Pipeline

Pure Python 3 standard-library pipeline for generating, validating, deduplicating, exporting, and safely merging bilingual (**English / Spanish**) tool-calling and multimodal VLM SFT data for **Livii / Neblii** using the local `agy` CLI (`gemini-4-neon-high` by default).

## Orbitoa / Qwen3.5 Architecture Alignment

- **Target models (`MODEL_PROFILE`):** `mlx-community/Qwen3.5-2B-4bit` (compact) and `mlx-community/Qwen3.5-4B-4bit` (pro), VLM modality, `<|im_end|>` EOS token.
- **Tool contract:** Exact 6 Orbitoa tools (`get_workspace_snapshot`, `propose_workspace_changes`, `create_task`, `add_subtasks_to_task`, `list_today_tasks`, `create_action_plan`) and 13 `WORKSPACE_OPS`.
- **Personas:** `companion`, `strategist`, `warm` in `English` and `Spanish`.
- **Multimodal & Map-Reduce Vision (`batch_image_threshold = 4`, `max_images_per_batch = 2`, `max_images = 12`):**
  - `1–3` images use `vlm_direct` (including image-only turns using `default_media_prompt`).
  - `4–12` images use chunked 2-photo batches (`vlm_map_reduce_batch` with `BATCH_VISION_SYSTEM_PROMPT` and `build_batch_extraction_prompt`) followed by consolidation (`vlm_map_reduce_consolidate` with `build_consolidated_vision_prompt`).
- **Safety defaults:**
  - `split == "test"` is refused unless `--allow-test` is explicitly passed.
  - `*_clean.jsonl` files are never modified unless `merge --apply` is explicitly run (after full contract validation, cross-split/intra-batch deduplication, and timestamped backups).

## Brand Flag (`--brand`)

- `livii` *(default)*: v2 system prompts speaking in first person as **Livii** (with honesty, scheduling, and workspace-edit rules).
- `neblii`: v2 system prompts speaking in first person as **Neblii** (matching the existing `*_clean.jsonl` corpus brand).
- `livii-strict`: exact Orbitoa production system prompt templates for **Livii**.

## CLI Examples (`python3 -m dataset_gen`)

### 1. List available `agy` models
```bash
python3 -m dataset_gen models
```

### 2. Text generation (dry-run preview & live run)
```bash
# Dry-run: writes prompt + JSON schema preview to generated/run_report.json without calling agy
python3 -m dataset_gen generate \
  --scenario ws_rare_ops \
  --count 4 \
  --lang both \
  --brand livii \
  --dry-run

# Live run (writes generated/text_examples.jsonl, generated/rejected_generated.jsonl, generated/run_report.json)
python3 -m dataset_gen generate \
  --scenario tool_error_recovery \
  --count 5 \
  --lang both \
  --brand livii \
  --model gemini-4-neon-high \
  --split train
```

### 3. Real media ingestion + VLM generation
```bash
# Writes generated/media_examples.jsonl, generated/rejected_generated.jsonl, and generated/media_run_report.json
python3 -m dataset_gen generate-media \
  --media-dir ./raw_photos \
  --synthetic-count 0 \
  --batch-demo-count 0 \
  --lang both \
  --brand livii \
  --output-dir generated
```

### 4. Synthetic media & 4+ photo map-reduce pipeline
```bash
# Generates 3 direct synthetic groups (1-photo, image-only default prompt, 2-3 photo)
# plus 1 batched 4-6 photo map-reduce demo (emitting vlm_map_reduce_batch + vlm_map_reduce_consolidate)
# and writes summary + token usage to generated/media_run_report.json
python3 -m dataset_gen generate-media \
  --synthetic-count 3 \
  --batch-demo-count 1 \
  --lang both \
  --brand livii \
  --output-dir generated
```

### 5. Validate JSONL splits (text & media)
```bash
# Validate generated text records against existing corpus for duplicates
python3 -m dataset_gen validate \
  --input generated/text_examples.jsonl \
  --corpus-dir . \
  --brand livii

# Validate generated multimodal records with on-disk image checks
python3 -m dataset_gen validate \
  --input generated/media_examples.jsonl \
  --allow-media \
  --media-root generated \
  --brand livii
```

### 6. Export for training (`function.arguments` conversion)
```bash
# Unwrap provenance records and serialize function.arguments as JSON strings (without double-encoding operations_json/tasksJSON)
python3 -m dataset_gen export \
  --input generated/text_examples.jsonl generated/media_examples.jsonl \
  --output generated/train_export.jsonl \
  --arguments-format json_string
```

### 7. Safe merge (`dry-run` default, `--apply` with backups)
```bash
# Dry-run validation & dedupe check (does not modify *_clean.jsonl)
python3 -m dataset_gen merge --input generated/text_examples.jsonl --target-dir .

# Apply merge with timestamped backups in ./backups/
# Note: when merging media_examples.jsonl into a different --target-dir, referenced media_images/ files are copied automatically.
python3 -m dataset_gen merge --input generated/text_examples.jsonl --target-dir . --apply
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
