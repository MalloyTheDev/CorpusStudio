# Evaluation Studio

Evaluation Studio tests datasets by running prompts through selected models and
comparing the responses with expected outputs, rubrics, or human scores — building
on the dataset-creation loop. (Training is now a shipped, opt-in capability via the `[train]` extra;
the eval path itself still needs no CUDA/ML deps — it only calls a serving endpoint.)

The engine `eval-run` command runs instruction or chat JSONL through Ollama or an
OpenAI-compatible local endpoint and exports a JSON report. The desktop Evaluation
tab collects backend settings, runs the same command, checks backend health, and
displays the report; it reloads saved reports from a history list, compares two
reports (score/failure/tag/example deltas), stores repeatable `run_settings`,
reruns saved configurations as regression checks, blocks runs when the pre-run
health check fails, filters review to failed rows, and saves manual per-example
scores/notes back into the report JSON. A failed row can be loaded into Writing
Studio for edit/validate/save/rerun, or prepared as a draft with an AI Assist
`rewrite-output` triage instruction. A separate multi-model `benchmark` command
ranks several models on one dataset. The default automatic score is
keyword-overlap recall — a lexical proxy, **not** a quality judgment; an opt-in
LLM-judge scorer (`--judge-model`) scores each answer 0–100 with a rationale.

## Purpose

The purpose of Evaluation Studio is to answer practical dataset questions before a
user trains or ships a model:

- Does a model already answer these examples well?
- Which examples are too vague, too easy, too hard, or inconsistent?
- Which categories fail most often?
- Did a dataset edit improve model behavior?
- Did a checkpoint regress compared with a previous run?

Evaluation Studio should treat model runs as repeatable dataset tests. A user
should be able to run a sample, inspect failures, edit examples, and rerun the
same test.

## Training Data vs Evaluation Data

Training data teaches the model. Evaluation data tests the model.

Training examples can be used to update model weights, adapters, or prompts.
Evaluation examples must be held out from training so they remain a meaningful
measurement of model behavior. If the same examples are used for both training
and evaluation, scores can look better than the model's real generalization.

Evaluation sets should be:

- separate from train splits
- stable across repeat runs
- representative of target behavior
- tagged by capability, topic, or failure mode
- small enough for fast iteration at first
- expandable into larger regression suites later

## Why Eval Sets Must Stay Separate

Mixing evaluation examples into training creates leakage. Leakage makes the
model look competent on memorized examples while hiding weak generalization. For
Corpus Studio, this means:

- train, validation, and test splits must be visible to the user
- evaluation exports should identify which examples were tested
- Training Studio must warn before using held-out eval files as training input
- before/after model comparisons must use the same held-out eval set

## Initial Workflows

Evaluation Studio should initially support these workflows:

- run a model on instruction examples
- run a model on chat examples
- compare model output against expected output
- score the model answer manually or with a simple rubric
- flag weak examples for editing
- export an evaluation report

The first version should favor human-readable evidence over clever automation.
Scores are useful, but the user needs to see the prompt, expected answer, model
answer, tags, and failure notes.

## Scope

Evaluation runs locally through the model-backend abstraction (Ollama /
OpenAI-compatible); the evaluation path needs no CUDA or heavyweight ML libraries
(those live only in the opt-in `[train]` extra, not the eval flow). Runs are one
dataset at a time, for instruction and chat data, with JSON report export.

Already shipped: multi-model comparison (`benchmark`), regression reruns,
report summaries by tag/failure/score-band, saved failure drilldowns, versioned
reviewed-fix tracking, and an opt-in judge-model scorer. Genuinely future:
rubric-based grading, checkpoint comparison, and prompt-template versioning.
- cost and token accounting

## Example Report Format

```json
{
  "dataset": "coding_tutor_v0.1",
  "model": "qwen2.5-coder:7b",
  "examples_tested": 100,
  "average_score": 86.4,
  "measured_examples": 100,
  "unavailable_examples": 0,
  "failed_examples": 9,
  "weak_tags": ["recursion", "oop", "error-handling"]
}
```

## Report Design Notes

An implementation-ready evaluation report should include summary fields plus
per-example details:

- dataset id and dataset version
- split or file path used
- model backend and model name
- repeatable run settings, including schema id, backend, base URL, limit, score threshold, and timeout
- prompt template id
- start and end timestamps
- score scale
- per-example prompt, expected output, model output, score, tags, and notes
- failed example count
- weak tags or categories
- measured and unavailable example counts
- tag summary with example count, measured/unavailable counts, failed count, and average score over measured rows
- failure reason summary from result notes or automatic score-threshold failures
- score band summary for measured rows in `0-49`, `50-69`, `70-84`, and `85-100`
- when zero rows are measured, `average_score` is null with a reason, never 0.0
- app and engine version metadata

Reports should be JSON first, with Markdown or HTML summaries later.

## Current CLI MVP

```powershell
python -m corpus_studio.cli eval-run examples\datasets\instruction\train.jsonl instruction --backend ollama --model qwen2.5-coder:7b --limit 10 --output-path exports\eval_report.json
```

The CLI validates the dataset first, extracts instruction/chat prompts, calls
the selected local backend, scores model output, and writes the serializable
evaluation report with a `metric` field, a `run_settings` object, plus derived
`tag_summary`, `failure_reason_summary`, and `score_band_summary` arrays. This
command requires the chosen local backend to already be running. A malformed
backend body, a deeply nested JSON reply, or a per-row runtime failure is
recorded as that row's `backend_error` (with the exception type) and does not
abort the rest of the run.

Add **`--progress`** to stream progress (`[k/N] evaluated`) to **stderr** during a long
run — the report JSON on stdout is unchanged, so `--output-path` and piping still work.
Output is throttled to ~100 updates (always the first and last), so a 10k-row run streams
a readable trickle instead of one line per example. The **desktop Evaluation tab surfaces
this as a live progress bar**: a run (and a regression rerun) passes `--progress`, streams the
`[k/N]` lines back to the UI, and shows an "Evaluating k/N…" bar until the run finishes.

### Scoring metric (read this)

The default automatic score (`metric: "keyword_overlap"`) is **keyword-overlap
recall**: the fraction of the expected output's words that appear in the model
output (case-folded, whitespace-split). It is a **lexical proxy, not a quality
judgment** — a model that echoes the expected keywords plus noise scores 100, and a
correct paraphrase using synonyms scores low. It also drives the benchmark ranking
and the training-regression / eval-score gates, so treat those as keyword-overlap
signals, not quality verdicts.

Trustworthy scoring comes from three deterministic-or-human paths (plus the opt-in judge):

- **Manual scoring** — per-example `manual_score` / `manual_notes` (`average_manual_score`
  on the report). Always available.
- **Schema-conformance scoring** (`metric: "schema_conformance"`) — opt-in via
  `eval-run --output-schema <schema-id>` (a builtin `DatasetSchema` under
  `schemas/builtin/`). The model's answer is parsed as JSON and scored **structurally**
  against the schema: required-field presence and type match, deterministically, with **no
  model call**. It is a structural check, **not** a quality judgment. A non-parseable answer
  (no `{...}` span, or JSON so deeply nested the parser bails) scores **0 with a typed
  reason** (e.g. `no_json_object`, `json_recursion_error`) — never a fabricated pass. Because
  the extraction never trusts unbounded input, an oversized backend response is refused rather
  than buffered without limit, and the `{...}` span search is a linear scan (first `{` to last `}`),
  so a brace-heavy response cannot stall scoring.
- **Judge-model scoring** (`metric: "llm_judge"`) — opt-in via
  `eval-run --judge-model <model> [--judge-backend … --judge-base-url … --judge-api-key …]`.
  An evaluator model scores each answer 0–100 with a `rationale` (stored per result). The
  judge provider must be **evaluator-authorized** by provider policy (so OpenAI/Anthropic
  are permitted as judges, local models fine); a run with no `--judge-model` makes no cloud
  call and stays on keyword overlap. A judge reply with no finite numeric score
  (prose, missing score, NaN, or Infinity) is an unavailable `scorer_error` row:
  it increments `unavailable_examples` and is excluded from `average_score`. It is
  never recorded as a measured 0 or a fabricated 100. Finite out-of-range values
  (for example 150) are still clamped to 0-100. The desktop Evaluation tab
  exposes the judge **model, backend, and base-url** (all optional): leaving the judge
  backend/base-url blank reuses the eval run's own provider, or set them for a **local eval
  (Ollama) scored by a cloud judge** (openai-compatible) — the classic mixed setup.
- **Reasoning-model scoring** (`eval-run --reasoning`): scoring uses a lenient
  splitter, separate from the strict training-import parser. If `</think>` appears,
  only the text after the last closing tag is scored (this covers templates that
  pre-fill `<think>`). If `<think>` has no closing tag, the row is a measured 0 with
  `reasoning_truncated` and is never scored against the reasoning text. `no_reasoning`
  is set only when the output has no reasoning markup. The full output is kept in
  the record for inspection. Works with either scorer above. See the trace loop in
  [TRACE_RECORDS.md](TRACE_RECORDS.md) and the trace commands in
  [CLI_REFERENCE.md](CLI_REFERENCE.md).

## Current Desktop MVP

The desktop Evaluation tab is a thin UI over the CLI MVP:

- backend, model, base URL, limit, score threshold, and timeout fields
- Refresh Models control that lists Ollama/OpenAI-compatible backend models
  through the engine `model-list` command
- input validation before any backend call
- single active project run using the project's `examples.jsonl`
- JSON report written under `exports/<project_id>/evaluation`
- summary and raw report JSON displayed in the app
- backend health summary for the configured provider and model
- pre-run backend health gate before evaluation generation
- saved report history loaded from `exports/<project_id>/evaluation`
- two-report comparison showing score, failure, weak-tag, and row-level deltas
- saved regression reruns that reuse report `run_settings` after a backend health gate
- summary lines for tag count/failure/average score, failure reasons, and score bands
- failed-example review filter
- failed-row edit handoff that loads the current saved row into Writing Studio
  for explicit validation, save, and rerun
- per-example result list with manual score and notes fields saved to report JSON
- failed-example AI Assist triage handoff that loads the expected answer as a
  draft and includes the prompt, expected output, model output, and score in the
  instruction
- reviewed-fix tracking that records each edited failed row, versions repeat
  edits of the same example, and marks a fix resolved or still-failing after the
  next evaluation run, persisted to `reviewed_fixes.json`
- interactive failure drilldowns that cross-filter the result list by status,
  tag, failure reason, and score band, plus named per-project failure filters
  saved to `evaluation_failure_filters.json` for repeated review passes

Multi-model benchmark comparison exists (`benchmark` runs one dataset across
several models and ranks them), and the Model Arena compares models on ad-hoc
prompt suites with optional evaluator-only judging. Streaming progress is shown live in
the desktop (a per-example progress bar, fed by `eval-run --progress`); hosted-provider
credential management and multi-run failure triage are not yet provided.

## UI Screen Basis

Evaluation Studio can become these screens:

- backend selector
- dataset and split selector
- prompt preview
- run progress
- model output review table
- report comparison panel
- score and notes panel
- weak-example queue
- report export panel

---

## Evaluation Suites

_Consolidated from the former `docs/EVALUATION_SUITES.md`._

A reusable, file-driven way to run several evaluation **cases** as one unit and get a
single pass/warn/block verdict — a regression suite for "does my model still clear
these bars across these datasets?". Pure orchestration over the existing evaluation
run + evaluation gate; it adds no new scoring.

### Define a suite (a JSON file you write)

```json
{
  "name": "release-gate",
  "cases": [
    {
      "name": "coding-tutor-keyword",
      "schema": "instruction",
      "dataset_path": "data/coding_tutor.jsonl",
      "model": "llama3",
      "backend": "ollama",
      "metric": "keyword_overlap",
      "min_score": 70,
      "min_pass_rate": 0.5
    },
    {
      "name": "coding-tutor-judged",
      "schema": "instruction",
      "dataset_path": "data/coding_tutor.jsonl",
      "model": "llama3",
      "backend": "ollama",
      "metric": "llm_judge",
      "judge_model": "llama3",
      "judge_backend": "ollama",
      "min_score": 75
    }
  ]
}
```

A case sources its dataset from **exactly one** of `dataset_path` (a file — mutable, may
drift between runs) or **`version_id`** (a pinned dataset version). A pinned case
reconstructs and **verifies** that version at run time (needs `--project-dir`) and
evaluates the verified rows — true reproducibility, and the report echoes the
`version_id` it ran. A pinned version that is unknown or unverifiable makes just that
case an isolated `error` (the rest of the suite still runs).

Each **case** is one dataset × model × metric × pass bars. `metric` is `keyword_overlap`
(a lexical proxy, the default) or `llm_judge` (needs a `judge_model`; the judge must be
evaluator-authorized by [provider policy](PROVIDER_POLICY.md), enforced in the engine).
`min_score` / `min_pass_rate` default to 70 / 0.5.

### Run it

```
python -m corpus_studio.cli suite-run release-gate.json --project-dir . [--strict]
```

`suite-run` runs each case's evaluation + the evaluation gate and prints a `SuiteReport`.
Every case is a **live backend evaluation** (it prints the case count first). With
`--project-dir` the report is saved to `suite_reports/<name>.json`.

- **Advisory by default** (exit `0`; the verdict is in the report). `--strict` exits `2`
  when the aggregate verdict is **block** — for CI / release gating.
- **Per-case isolation:** one unreachable/failing backend makes that case `error` (which
  blocks the suite), while the other cases still run.
- **Per-metric roll-up:** the report groups results **per metric** (e.g. keyword_overlap
  3/4 pass; llm_judge 2/2 pass). It **never folds non-comparable metric scales**
  (keyword_overlap vs llm_judge) into one number — the only cross-metric aggregate is the
  worst per-case status.
- **Honest record:** each case stores the dataset's content fingerprint at run time, so a
  saved report is honest about *what it ran on* (a case pins a mutable path; an unreadable
  path records a `null` fingerprint, never a fake one).

### Honesty

A suite **PASS** means every case cleared its threshold — **not** that the model is good
(keyword-overlap is lexical, not a quality judgment). Running a suite makes live model
calls; it is only ever user-invoked, never automatic.

### Registering suites (run by name)

Suites can live in the project as first-class files under `evaluation_suites/<name>.json`
instead of loose paths:

```
python -m corpus_studio.cli suite-init release-gate     # scaffold evaluation_suites/release-gate.json
## …edit its cases…
python -m corpus_studio.cli suite-list                  # release-gate — 2 case(s)
python -m corpus_studio.cli suite-run release-gate --project-dir . --strict
```

- **`suite-init <name> [--project-dir .] [--force]`** — writes an example definition to
  `evaluation_suites/<name>.json` for you to edit. **Refuses to overwrite** an existing
  suite unless `--force`.
- **`suite-list [--project-dir .] [--json]`** — lists registered suites (name + case
  count). A malformed file is shown as `invalid`, never crashing the listing.
- **`suite-run <suite>`** takes a **file path** (as before) **or** a registered **name**:
  if the argument isn't an existing file it's resolved to `evaluation_suites/<name>.json`
  (needs `--project-dir`); an unknown name exits `1`.

The suite `name` is validated (`letters, digits, . _ -`) and the filename stem is the
registry key, so a name can never escape `evaluation_suites/`. There is no edit/delete
command — edit the JSON directly, or `rm` the file.

### Shipped since M1

The `evaluation_suites/` **registry** (`suite-init` / `suite-list` / `suite-run` by name),
the desktop **Suites tab**, and **`version_id`-pinned cases** (a case re-evaluates the
verified reconstruction of a pinned dataset version) all shipped after M1.

### History & trend

Each `suite-run` (with `--project-dir`) appends a timestamped point to
`suite_reports/history/<suite>.jsonl` — the run's verdict + per-status case counts (capped to the
most recent runs). `suite-history <name> --project-dir <p> [--json]` reads it back, and the desktop
Suites tab shows it as a newest-first trend. The counts are a sum of case outcomes over time — a
count, **not** a folded quality score.

### Still future

No **non-evaluation cases** (chat/dataset gates in a suite) and no **weighting or cross-suite
comparison** — both future.
