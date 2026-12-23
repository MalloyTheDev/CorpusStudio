# Data Model

## Project

```json
{
  "id": "coding_tutor_v1",
  "name": "Coding Tutor v1",
  "schema_id": "instruction",
  "created_at": "2026-06-30T00:00:00Z",
  "updated_at": "2026-06-30T00:00:00Z",
  "split_settings": {
    "train_ratio": 0.9,
    "validation_ratio": 0.05,
    "seed": 42
  },
  "lab_settings": {
    "evaluation": {
      "backend": "ollama",
      "model": "qwen2.5-coder:7b",
      "base_url": "http://localhost:11434",
      "timeout_seconds": 120
    },
    "ai_assist": {
      "backend": "ollama",
      "model": "qwen2.5-coder:7b",
      "base_url": "http://localhost:11434",
      "timeout_seconds": 120
    }
  }
}
```

## Dataset example

```json
{
  "id": "example_000001",
  "schema_id": "instruction",
  "fields": {
    "instruction": "Explain what a variable is.",
    "input": "",
    "output": "A variable is a named storage location."
  },
  "metadata": {
    "tags": ["programming", "beginner"],
    "source": "user_written",
    "license": "owned",
    "quality_score": null
  }
}
```

## Validation result

```json
{
  "example_id": "example_000001",
  "valid": true,
  "errors": [],
  "warnings": []
}
```

## Quality report

```json
{
  "dataset_id": "coding_tutor_v1",
  "example_count": 1000,
  "valid_count": 985,
  "invalid_count": 15,
  "duplicate_rate": 0.02,
  "average_tokens": 128
}
```

## Evaluation report run settings

Saved Evaluation reports include repeatable run settings so the desktop app can
rerun the same local configuration as a regression check. Reports also include
derived summaries by tag, failure reason, and score band so users can scan weak
areas without reading every row first.

```json
{
  "tag_summary": [
    {
      "tag": "recursion",
      "examples": 8,
      "failed_examples": 3,
      "average_score": 71.25
    }
  ],
  "failure_reason_summary": [
    {
      "reason": "score_below_threshold",
      "failed_examples": 5
    }
  ],
  "score_band_summary": [
    {
      "band": "70-84",
      "examples": 12,
      "failed_examples": 2,
      "average_score": 78.4
    }
  ],
  "run_settings": {
    "dataset_path": "data/projects/coding_tutor_v1/examples.jsonl",
    "schema_id": "instruction",
    "backend": "ollama",
    "base_url": "http://localhost:11434",
    "model": "qwen2.5-coder:7b",
    "limit": 10,
    "score_threshold": 70.0,
    "timeout_seconds": 120
  }
}
```

## Project-local artifacts

Project folders can also contain:

- `examples.jsonl`
- `drafts.jsonl`
- `quality_history.jsonl`
- `import_quarantine/`
- `ai_assist_reviews.jsonl`
- `ai_assist_queue_views.json`
- `ai_assist_rewrite_batches.json`
- `reviewed_fixes.json`
- `evaluation_failure_filters.json`
- `gate_thresholds.json` and `gate_reports/` (per-project gate config + saved gate reports)
- `provenance_allowlist.json` (approved non-frontier teacher/providers for the per-row provenance gate; it can never clear a Claude, OpenAI or Google teacher)
- `dataset_versions/` — immutable, content-addressed dataset snapshots (stored in `dataset_versions/row_store.jsonl`)
- `training_runs/` (the durable run registry) and `model_artifacts/` (tracked adapters/checkpoints)

`ai_assist_rewrite_batches.json` stores prepared synthetic batch rewrite
handoffs only. Each item keeps the affected row numbers, issue count, source
draft, and AI Assist instruction so a user can resume the rewrite after app
restart. It is not accepted training data.

`reviewed_fixes.json` tracks failed evaluation rows that a user opened for
editing. Each record keeps the example id, saved row number, originating report,
original score, and a version number that increments on repeat edits of the same
example. After the next evaluation run the record is reconciled to `resolved` or
`still-failing`, giving an inspectable audit trail of which failures were
addressed. It is workflow state, not accepted training data.

`evaluation_failure_filters.json` stores named Evaluation drilldowns. Each saved
filter keeps a status, tag, failure-reason, and score-band selection so a
reviewer can reapply the same failure slice across runs. It is workflow state,
not accepted training data.

`quality_history.jsonl` snapshots include `synthetic_pattern_issues` (individual
findings) and `synthetic_pattern_clusters`. A cluster groups same-kind issues
whose patterns overlap by token-set Jaccard similarity (default 0.5), keeping
`kind`, a representative `label`, the max `severity` across members,
`member_count`, merged `row_numbers`, and a `suggestion`, so near-duplicate
boilerplate families read as one finding instead of many fragmented warnings.

Export folders can contain:

- `export.jsonl`
- `export.jsonl.cleaning_manifest.json` (only when `--dedupe`/`--drop-low-information` cleaning ran; lists each removed row's number, reason, and a sample)
- `splits/train.jsonl`
- `splits/validation.jsonl`
- `splits/test.jsonl`
- `evaluation/*.json`
- `preference_review/*.json`
- generated training config files

---

## Dataset Cards

_Consolidated from the former `docs/DATASET_CARD.md`._

A dataset card is a single, inspectable summary of a Corpus Studio project. It
aggregates artifacts the studio already produces — nothing is recomputed by a
model and nothing is published automatically.

### What a card contains

- **Overview**: project id, schema (name, id, version), example count, and the
  project's created/updated timestamps plus the card generation time.
- **Schema fields**: each field's name, type, required flag, and description.
- **Quality summary**: example count, empty rows, exact and near duplicates,
  low-information rows, and synthetic-pattern issue count from the basic quality
  report.
- **Splits**: train/validation/test row counts when splits have been generated.
- **Evaluation**: the most recent saved evaluation report's model, examples
  tested, average score, failed examples, and weak tags.
- **Notes & warnings**: missing splits, missing evaluation runs, and quality
  issues that a reviewer should resolve before exporting or training.

### How it is produced

The engine builds the card by reading existing files only:

- `project.json` and `examples.jsonl` inside the project directory
- `splits/{train,validation,test}.jsonl` under the project's export directory
- the newest `evaluation/*_evaluation_report.json` under the export directory

#### CLI

```bash
corpus-studio dataset-card <project_dir> \
  --output-path exports/<project_id>/dataset_card.md \
  --export-dir exports/<project_id>
```

The command prints a JSON payload with the rendered `markdown`, the aggregated
`card` object, the resolved `output_path`, and any `warnings`. When
`--export-dir` is omitted it defaults to `CORPUS_STUDIO_EXPORT_DIR` (or
`exports/`) plus the project id. When `--schema` is omitted it uses the schema
recorded in `project.json`.

#### Desktop

The Export section of the desktop app has a **Generate Dataset Card** button. It
writes `exports/<project_id>/dataset_card.md` and shows the rendered card and any
warnings in place.

### Out of scope

- No dataset upload or publishing.
- No model-generated prose in the card body.
- No mutation of project files while building the card.
