# Current State

Single source of truth for what Corpus Studio actually does today. When another
doc disagrees with this file, this file wins (and the other doc should be fixed).

2026-12-23 - **frontier-model block tightened**: Claude (Anthropic), OpenAI and Google outputs are
kept out of training with no exceptions. One shared frontier-name matcher (`providers/policy.py`)
now catches Bedrock, Vertex, LiteLLM and proxy-style names and `gpt4`/`GPT4o`; the provenance
allowlist can no longer clear any frontier teacher, Google included (saving a frontier key is
refused); a local endpoint reporting a frontier model name is treated as frontier; `platform-plan`
refuses to seal a plan when any training row's declared teacher is a frontier model (untagged or
unknown teachers are a warning with a count); legacy trace rows and `trace-migrate` check
`meta.teacher`; AI Assist evaluator actions no longer return replacement rows, and trainable
suggestions carry `meta.teacher`. Honest limit unchanged: the check reads declared teachers only. See
[`PROVIDER_POLICY.md`](PROVIDER_POLICY.md#training-data-provenance).

Last reconciled: 2026-08-08 — **pairwise reward modeling (reward_model) is workload_verified** (the
first-party `RewardRunner` lane trains a QLoRA SEQ_CLS scalar score head under a Bradley-Terry loss end to
end - a Qwen2.5-0.5B GPU bring-up through the managed `execute_run`, supervisor-admitted evidence +
adapter reload-verify, promotion gate = held-out pairwise ranking accuracy 1.0; RL slice S5a). Prior this
arc: **full-parameter SFT (dense_full_finetune) is workload_verified** (the
first-party `FullFinetuneRunner` lane trains ALL model parameters end to end - a Qwen2.5-0.5B GPU bring-up
with supervisor-admitted full-model evidence + reload-verify; built across a clean 4-slice vertical
#816/#817/#818/#819 + the S0 shared-optimizer hardening #815). Prior: **offline DPO (preference) is
workload_verified** (the first-party `PreferenceRunner` lane trains a QLoRA adapter over a frozen reference
model end to end - a Qwen3-4B DPO GPU bring-up with supervisor-admitted evidence, adapter reload-verify) and
**from-scratch pretraining is workload_verified** (the `PretrainingRunner` lane, a 124M GPT-2 GPU bring-up, a
milestone wheel + sealed env) and **`create-model`** shipped (compose / base-on-a-family; #789/#791/#792);
this pass
also HARDENED the production `platform-run` execute_run + managed-subprocess path for pretraining
(RunManifest pretraining-fit admission, the subprocess runner lane, epoch-scheduled training, single-file
large-model saves, run-scoped output) - see the entries below. The offline **DPO / preference planning**
vertical shipped 2026-08-04 (admit-at-planning -> sealed `ResolvedPreferenceExecutionConfiguration`;
#775/#778/#779/#782/#783) and reached execution this pass (the DPO worker + `PreferenceRunner` + the
supervisor adapter reload-verify + the workload_verified promotion). Prior (2026-07-29) — the bounded autonomous engineering loop was **extracted to a separate
repo (`cs-loop`, #729)**; what remains here is the product, the **assurance plane**
(`scripts/assurance/`, `cs_assure`), and the IEEE research overlay. The 2026-07-18 engine
bug/hardening cluster is merged (#731-#736: worker fail-closed on a bad stdout byte / failed spawn,
trace-validator config seal, command-level CLI tests, a refused silent unrenderable-row drop, the
wired `samples_per_second`, and tty-aware worker-stderr capture). **The WPF/Avalonia desktop was
removed (#545):** the "desktop *&lt;X&gt;* tab" phrasings below describe that removed prototype's
surfaces (historical) — the engine **CLI is the current surface** and the Tauri/React `apps/web`
client is in progress; per-line reframing is tracked in #560. Prior reconciliation — 2026-07-18
(through **v1.3** — Evaluation Suites & Chat Gates — plus the **platform
run lifecycle** re-scope: profile → plan → predict-fit → run → measure-fit → artifacts, a multi-backend
registry, and subprocess reliability. The pre-Phase-9B real GPU workload evidence remains historical
native Windows/WDDM evidence. The managed native-Linux environments now separately seal the legacy
minimal hardware tuple, preserved readiness tuples, and separate manager-1.2 research math/flash
QLoRA tuples. The preserved manager-1.2 matched 0.5B attempts exposed and then motivated correction of
the pre- versus post-accumulation gradient-verifier mismatch. A later manager-1.3 v4 math attempt used
the corrected post-accumulation verifier and accurately found that pinned TRL recast the sealed FP32
QLoRA parameters to BF16 during `SFTTrainer` construction; it failed before optimizer step 1 with
`GRADIENT_FAILURE` at `backward`. The paired v4 flash plan was not dispatched. The worker now restores
the sealed master dtype on the same parameter identities after trainer construction and re-runs the
complete placement/quantization/precision verification before training. That latest ordering
correction has CPU/unit evidence only. Training-success admission also requires canonical
adapter-state change, honest gradient coverage, a real optimizer, one finite loss per exact completed
step, and all output/artifact integrity gates before measured fit becomes proven. Package admission
requires complete positive RECORD counts. Real optimizer steps have since passed through `platform-run`
(the sealed v6/v7 0.5B smokes), and an **exploratory product run** (NOT a sealed IEEE cell) trained 7B
QLoRA at sequence length 4096 on this host (flash SDPA + liger fused-CE + bnb paged-8bit-AdamW +
`max_split_size_mb:128`; see [`POST_4096_ROADMAP_RESEARCH.md`](POST_4096_ROADMAP_RESEARCH.md) and
`examples/wbg/README.md`). The **product** lineage has since reproduced this end to end
(2026-07-30) on a `HARDWARE_VERIFIED` v9-**product** env - `NATIVE_TIGHT` measured fit and a passing
held-out completeness eval; canonical run and eval detail live in `examples/wbg/README.md` and
`docs/HOST_STATE.md`. This is exploratory/product evidence: real offload paths remain unverified and
the sealed IEEE ladder (e.g. the v8 math-2048 OOM cell) stands unchanged.
The post-v1.3 additions reconciled below include the **reasoning-traces** data loop, a dataset
**truncation guardrail** +
external-trainer **checkpoint retention**, and a dependency-light **storage safe-spill** profiler —
plus the sealed **Environment Manager** reference lifecycle, the static MoE-safe
**ModelDescriptor / TokenizerDescriptor** foundation with allowlisted **MoE topology inspection**,
the backend-independent **TrainingObjective registry**, and the identity-bound **backend worker
protocol 2.0** — plus the deep bug/security audit, 19 fixes
across data integrity, gate/policy
hardening, and quality/split correctness, PRs #104–118; a residual-audit pass
hardening the v1.3 surface, PRs #133–142; the CI dependency refresh, PRs
#94–101; and the Avalonia-migration decomposition (historical - the WPF/Avalonia desktop was later removed, #545) — **all per-tab view-models
were extracted** and the WPF code-behind engine handlers converted to shared
testable commands behind `IEngineService`/`IDialogService`/`IFilePickerService`
seams, PRs #146–243). Earlier
milestones: the Workspace shell, desktop polish, the LLM-judge evaluation scorer,
a crash-safe / distributable build, a unified JSONL reader, backend retry +
per-item error isolation, and off-thread document opens.

## What works today (implemented and tested)

Windows CI (#973): a `windows-engine` job on `windows-latest` runs the engine test suite in `.github/workflows/engine-tests.yml`; that file describes it as intentionally non-blocking for now ("soak first"), with no `continue-on-error`, and records the plan to make it blocking once it has been green for a while. On `main` at `5057d96`, the job's log reports 3878 passed, 96 skipped, 0 failed (Engine Tests run 51245658119).

**Author & validate**
- Local project creation from built-in schema templates with pre-filled examples.
- Schema validation through the Python engine: required non-empty fields,
  declared field types, list element types, enum/label sets, numeric bounds,
  nested object shapes, and chat message structure, with selectable issue
  navigation in the desktop.
- JSONL / CSV / TSV / Parquet import preview with failed-row quarantine, review, and
  retry (CSV/TSV/Parquet convert to a staging JSONL and flow through the same
  preview/commit path; CSV/TSV cells import as text so schema type mismatches
  quarantine like a bad JSONL row, while Parquet keeps its column types. Parquet
  needs the engine's optional `[parquet]` extra — a clear install hint when absent).
- **Hugging Face Hub dataset import** (read-only, public): `hf-inspect` /
  `hf-import` fetch rows via the public datasets-server JSON API (stdlib urllib,
  no `datasets`/`huggingface_hub` dependency), map columns to a schema, and write
  a *staging* JSONL that flows through the normal import-preview/quarantine path —
  the engine's `examples-append` is the sanctioned single writer of `examples.jsonl`, gated/private datasets are refused, and
  the dataset license is surfaced with a "not assumed training-licensed" caveat. A
  desktop **Import from Hugging Face** dialog (inspect → pick config/split → map
  columns to the project schema → stage) drives it end to end through that same
  preview flow. See [`IMPORT_EXPORT.md`](IMPORT_EXPORT.md).
- Full Unicode correctness end to end: NFKC-aware tokenization and UTF-8 stdio
  so CJK/Cyrillic/accented text round-trips between the desktop and engine.

**Clean & measure**
- Quality report: empty rows, exact + normalized duplicates, low-information
  rows, synthetic-pattern warnings with near-duplicate clustering, PII/secret
  detection (emails, SSNs, private keys, AWS/API keys including current OpenAI, Anthropic,
  Hugging Face and GitHub token formats, JWTs, Luhn-valid cards, all with
  masked samples), token-length outliers, and category-imbalance warnings, with
  project-level quality history.
- Dataset **debt** ledger (`dataset-debt`): the quality signals, normalized by
  dataset size, ranked by severity, and graded A–F so you know what to fix first.
  Secrets/PII are graded by *presence* (a single leaked key is critical),
  everything else by rate; each item carries a concrete remediation. Surfaced in a
  desktop **Debt** tab (color-coded grade + ranked remediation list) whose grade
  invalidates the moment the dataset changes, so it never shows a stale verdict.
  See [`DEBT.md`](DEBT.md).
- **Signal applicability (the quality signals say what they could not assess).** The quality
  signals are TEXT signals, so on a non-text record (an object-detection corpus of normalized
  boxes, a numeric table) they have nothing to read, and their silence is not evidence of
  cleanliness. `quality --schema <id>` and `dataset-debt --schema <id>` (project-local first,
  then builtin; `--project-dir` to resolve a project's own) assess which signals the declared
  shape supports: a signal with no applicable field is reported in
  `applicability.not_applicable_signals` and is NOT computed, so its zero can never be read as
  a pass, and `dataset-debt` WITHHOLDS the letter grade (`grade: null` plus a `grade_reason`)
  rather than returning an A that would read as clean or a D earned by heuristics that read
  nothing. Roles come from the declared `FieldType` (`text`/`markdown`/`code`/`messages` are
  prose; `string` is a short scalar), never guessed from values, and the applicable coverage is
  the MEASURED share of the dataset's tokens that live in prose fields. With no schema the
  applicability is reported `unmeasured`, and a run that finds no debt withholds the grade
  instead of publishing a clean bill of health it cannot support. Templating detection no
  longer reads fields that are structurally required to repeat: with a schema it reads only the
  declared prose leaves, and without one it drops the leaves measured as constant across the
  dataset or path-shaped. A stable `source_dataset` / `source_version` / `source_url` across a
  licensing lane is mandatory, not debt.
  Without a schema the templating signal reads whatever the row carries, which on a chat corpus
  with a generation-metadata sidecar means the sidecar: the in-repo WBG example's 62 flagged
  openings come from `meta.module` / `meta.desiredType` / `meta.hasCtx` / `meta.teacher`, not from
  its conversations. `--schema chat` reads the turns instead. Prefer the schema-aware invocation
  for any real verdict; the bare one is a weaker fallback that says so.
- Leakage-checked splits: `detect_split_leakage` reports exact and
  near-duplicate rows shared across train/validation/test.
- Validation failures name the **field path** that failed, including the list index
  (`annotations[2].x_center`, 1-based like the row number beside it), in both the plain and the
  `--json` output of `schema-validate` - triage on a large corpus needs more than
  `row 3: Value must be <= 1.0.`.
- `gate-run` and `chat-gate` resolve a **project-local schema** (project-local first, builtin
  second) through the same helper `schema-validate` uses, so the gate pipeline works with a
  project's own schema instead of failing as an unknown id. The resolved schema also drives the
  quality signals' applicability for that run.
- **Opt-in path existence** on `file_path` / `image_path` fields: a schema field declaring
  `path_must_exist` is existence-checked only when the caller also supplies a root
  (`schema-validate --path-root <dir>`), because a staging lane legitimately references files
  that have not been fetched yet. `schema-validate` always reports which declared checks ran and
  which were skipped. The path value is untrusted input, so the root is a containment boundary:
  an absolute path, a `..` climb, or a symlink leading out of the root is rejected rather than
  probed.
- Two cross-field validation rules a non-text shape also needs are **not** built: a declared
  id/name mapping so a `class_id` / `class_name` pair cannot drift (#953), and a declared normalized
  box that must lie inside the unit frame, which per-field `minimum`/`maximum` cannot express
  (#954). Rows carrying either defect validate clean today. `split` also assigns rows independently
  and its leakage check is a text measure, so it must not be used for video-derived corpora (#955).
- Export with an optional cleaning pass (dedupe / drop low-information) that
  writes a removal manifest; verbatim exports warn when duplicates remain.
- Export format is JSONL by default (model-ready, all schemas); **CSV/TSV export**
  is available for flat schemas (a chat/nested-object schema is refused, not
  lossy-flattened) and **Parquet export** for every schema (columnar, chat/nested
  included; needs the optional `[parquet]` extra) — all through the same
  validate/gate/clean pipeline.
- Preference exports (DPO/KTO/reward) with a pair-integrity gate.
- Dataset card summarizing metadata, schema, splits, quality, and evaluation.

**Govern & gate**
- Role-based provider/model capability policy, enforced **in the engine** (not
  just the UI): OpenAI/Anthropic/Google evaluator-only with no override; Ollama/local
  generation only when explicitly approved via project-local
  `provider_policy_overrides.json`; OpenRouter route-aware. CLI `provider-policy`
  / `provider-approve`; surfaced by a **Provider Generation Policy** panel in the
  desktop Settings tab (which providers may generate, approve/revoke a local
  model). See [`PROVIDER_POLICY.md`](PROVIDER_POLICY.md).
- A gate runner producing serializable pass/warn/block reports over the existing
  schema, quality, leakage, PII, and evaluation logic (no new detection).
  CLI `gate-run`; the export gate blocks on schema/PII failures. Per-project
  thresholds via `gate_thresholds.json` (fail-closed, BOM-tolerant; each report
  records the effective thresholds); `gate-thresholds` prints them. Surfaced by a
  **Run Gates** button in the desktop Quality tab. See [`GATES.md`](GATES.md).
- **Chat gates** (`chat-gate`, `chat_suite` scope): gate a chat dataset's
  conversation *structure* — assistant-not-first, role alternation (tool-aware),
  both-parties-present, no dangling user turn, system placement, turn-count bounds
  — separate from the per-message shape the validator already enforces. Advisory
  by default (warns); `block_chat_malformed` makes training-breaking faults block.
  Verdicts structure, not semantic quality. Surfaced by a **Run chat gates** button in
  the desktop Quality tab (shown for chat datasets), reusing the gate/Problems display.
- **Provenance gate** (`provenance-gate`): a per-row *licensing* check — reads each row's
  declared `meta.teacher` and quarantines rows generated by a provider you can't train on
  (e.g. Anthropic/OpenAI/Google Gemini or PaLM), the counterpart to `provider-policy`
  (generation-time). Buckets
  into trainable / quarantined / unknown; **blocks** on quarantined (`--strict` also on
  unknown). Reuses the provider policy and the shared frontier-name matcher; a
  `provenance_allowlist.json` / `--allow-teacher` clears open teachers but never a frontier one
  (2026-12-23). `platform-plan` also refuses to seal on a frontier-teacher row. Surfaced by a **Check provenance** button in the desktop Gates panel,
  and enforced before writing a training deliverable via `export --check-provenance`
  (refuses the export on a quarantined row). Trusts the *declared* teacher; unknown ≠ safe.
  See [`GATES.md`](GATES.md).

**Evaluate & assist**
- Evaluation Studio against local Ollama or OpenAI-compatible endpoints: health
  checks, model discovery, report history, two-report comparison, regression
  reruns, tag/failure/score-band summaries, failed-row edit loops, manual
  scoring, saved failure filters. The default automatic score is **keyword-overlap
  recall** (`metric: "keyword_overlap"`) — a lexical proxy, **not** a quality judgment.
  An opt-in **LLM-judge scorer** (`eval-run --judge-model …`, `metric: "llm_judge"`)
  scores each answer 0-100 with a rationale, reusing the evaluator-only judge (provider
  policy enforced; no judge configured => no cloud call). A judge reply with no finite
  score is an unavailable `scorer_error` row, not a measured 0. A deterministic
  **schema-conformance scorer** (`eval-run --output-schema <schema-id>`,
  `metric: "schema_conformance"`) parses the model's answer as JSON and scores it against a
  builtin `DatasetSchema` (required-field presence / type match) — a structural check, not a
  quality judgment; a non-parseable answer scores 0 with a typed reason, never a fabricated
  pass. Decoding is reproducible via `eval-run --seed/--temperature/--max-output-tokens`
  (recorded in the run settings). Manual scoring stays the human-trustworthy path. See
  `docs/EVALUATION_STUDIO.md`. *(Judge + schema-conformance scorers: engine + CLI; the
  desktop Evaluation-tab field is a pending follow-up.)*
- Multi-model benchmark (`benchmark`): one dataset across several models, ranked
  by the same keyword-overlap score, with per-model deltas and the examples every
  model failed.
- **Evaluation suites** (`suite-run`): a file-driven, reusable set of evaluation
  *cases* (dataset × model × metric × pass bars) run as one unit → a `SuiteReport`
  with a **per-metric** roll-up and an aggregate pass/warn/block verdict. Reuses the
  eval run + evaluation gate (no new scoring); per-case failure isolation; each case
  records its dataset fingerprint; advisory by default, `--strict` exits 2 on block.
  Never folds non-comparable metric scales. See [`EVALUATION_STUDIO.md`](EVALUATION_STUDIO.md).
  A per-project `evaluation_suites/` **registry** (`suite-init` / `suite-list` /
  `suite-run` by name), a desktop **Suites** tab (list / run / view), and
  **`version_id`-pinned cases** (a case re-evaluates the verified reconstruction of a
  pinned dataset version) all ship. **Suite run history + trend** (`suite-history`): each run
  appends a timestamped point (verdict + per-status case counts, capped) that the Suites tab shows
  as a newest-first trend — a count over time, never a folded quality score.
- Model Arena (`arena-run`): run a prompt suite across several models side by
  side; responses are comparison artifacts, not trainable rows. Optional
  evaluator-only judging (`--judge-model`) scores each response and picks a
  winner (per-model win counts + average judge score); judging is an evaluator
  activity, so OpenAI/Anthropic are permitted as the judge. Saved reports under
  `arena_reports/`. A desktop **Arena** tab surfaces prompts + model list +
  optional judge with side-by-side responses.
- Review-first AI Assist: persistent accept/reject queue, saved views, bulk
  triage with undo, resumable rewrite batches. AI Assist output is always
  `review_required` and never auto-accepted. Generated candidate rows are run
  through the existing dataset gate runner (schema/quality/PII) before review and
  the verdict is attached as `candidate_gate` — a pre-review signal only: a clean
  gate is not approval, a block does not auto-reject, and provider policy is still
  enforced before generation. See [`AI_ASSIST.md`](AI_ASSIST.md).

**Train & track**
- Training config export for axolotl / TRL / Unsloth / Hugging Face /
  LLaMA-Factory with compatibility warnings, a real token budget
  (tokens-per-epoch after truncation, over-length counts), a rough arithmetic
  VRAM planning estimate (never inspects hardware), a LoRA rank/alpha suggestion,
  and the exact launch command.
- The former WPF/Avalonia Training Studio (removed #545) launched reviewed, no-shell argv for installed
  **external** trainers. It emitted no direct first-party launch and refused the old mutable-config path. The
  Tauri/React Platform client plans and executes first-party work through `platform-plan` →
  `platform-run`, streaming the live RunEvent log back into the client. Supporting first-party commands
  are `train-check`, `train-merge`, and `model-fetch`;
  low-level `train-run` is an explicitly acknowledged and labeled development-only route.
- **Truncation guardrail** (`dataset-tokens`): measures a dataset's token-length distribution and how
  many examples a given `sequence_len` would **truncate** (cutting the end - including the model's
  answer). New platform plans render and tokenize the complete hash-pinned JSONL with the exact pinned
  tokenizer/template; over-length rows fail closed unless `allow_truncation` is explicit in the seal.
  At execution the adapter SFT and full-parameter SFT workers enforce this before any weights load
  (#861). The DPO, reward and on-policy RL workers do the same before the kernel probe or any model
  load (#937): DPO and reward measure every train and held-out pair against
  `min(sequence.max_sequence_len, data.max_length)` and the sealed `data.max_prompt_length`, and
  on-policy RL measures every train and held-out prompt against `experience.max_prompt_length`. An
  over-length refusal under the default refuse policy is `UNSUPPORTED_CONFIGURATION` at the preflight
  stage reached, and the coverage is recorded as a `truncation_analysis` payload bound to the execution
  hash.
  The standalone report retains a documented heuristic when the tokenizer extra is absent.
- **Resolved checkpoint/output policy**: by default a first-party plan seals checkpointing off
  (`save_strategy="no"`, null cadence/retention) and each run writes beneath
  `<output-root>/runs/<run-id>/`; `platform-plan --checkpoint-cadence N [--checkpoint-keep-last M]` opts a
  plan INTO sealed intermediate checkpoints on the adapter SFT lane. Legacy step-checkpoint documents remain
  readable but the runner and trainer refuse them before training; an unexpected worker checkpoint fails the
  run. The trainer saves the **LoRA adapter** + tokenizer + model card, not a full base copy. Exact sealed
  resume + checkpoint lineage are now SHIPPED
  ([#486](https://github.com/MalloyTheDev/CorpusStudio/issues/486) on
  [#440](https://github.com/MalloyTheDev/CorpusStudio/issues/440)): intermediate-checkpoint WRITE (#827) +
  exact-lineage RESUME (`platform-run --resume-from`, #828) wired through the managed `--subprocess` dispatch
  (#830), all `workload_verified` at 7B/seq-4096 (see [`docs/HOST_STATE.md`](HOST_STATE.md)); the earlier
  >30-minute block is lifted.
- **Resolved training-success evidence**: the trainer hashes the complete sorted trainable adapter
  state before and after optimization and requires at least one changed tensor. It records at least
  one materialized post-accumulation gradient with honest observed/eligible coverage, observes a real
  optimizer from `on_train_begin`, and binds exactly one finite loss to every completed step under
  sealed per-step/no-filter logging; final trainable tensors must also be finite. A separate canonical
  PEFT-export state hash binds the trained tensor keys/shapes/dtypes/bytes to the exact saved
  Safetensors, while a complete semantic config hash binds the in-memory adapter configuration to
  `adapter_config.json`. The runner and subprocess parent reject link-like output descendants,
  alternate/nested weights, malformed or gapped Safetensors, and independent weight/config drift.
  Artifact and terminal manifests are persisted before terminal success is released, and a claimed
  proven fit is reconstructed from the raw measured peak. Failed non-spilling runs remain
  `NATIVE_UNPROVEN`, and structured failure taxonomy retains the last verified stage and child detail.
- **Per-variant subprocess-parent admission (#860)**: the `platform-run --subprocess` parent re-derives a
  succeeded terminal for every resolved variant (adapter SFT, preference/DPO, reward, on-policy RL,
  full-parameter SFT, pretraining) through one binding table (`execution_config.resolved_execution_binding`),
  torch-free. Before spawn it re-verifies the dispatched variant's seal and refuses a `max_steps` override;
  `run_accepted` must echo that variant's configuration hash (null only for an echo plan). A succeeded
  terminal must carry exactly that variant's evidence family (a foreign family is a protocol violation) and
  exactly one run-scoped artifact of its kind whose integrity hash still matches. Adapter exports pass the
  adapter-tree policy and full-model exports the model-tree policy (one root `model.safetensors`; no links,
  shards, sharding index, alternate formats or `checkpoint-*` directories), both before any byte is hashed.
  For non-SFT variants the parent also re-checks the sealed step schedule, the proposed Safetensors/config
  digests and the canonical tensor state against the trained export state; a claimed fit is reconstructed
  from the raw peak. An echo terminal may claim no evidence, artifact or fit. The in-process supervisor
  (`supervisor.execute_run`, the default `platform-run` path) re-verifies the dispatched variant's seal
  through the same binding table, so a tampered DPO, reward, on-policy RL, full-parameter SFT or
  pretraining body is refused with `UNSUPPORTED_CONFIGURATION` on both paths, not only under `--subprocess`.
  Compatibility: worker wheels built before #860 echo only the adapter-SFT hash, so their DPO, reward,
  full-parameter SFT and pretraining runs fail closed at `run_accepted` until the pinned worker wheel is
  rebuilt. Known limit: the full-model tensor-state check has not yet been exercised against a real
  `save_pretrained` export on the GPU host.
- **Lane conformance matrix (test-only assurance)**: `engine/tests/lane_conformance.py` declares, for
  each of the six resolved execution variants and each of fourteen execution guarantees, one cell -
  `ENFORCED` with the test that proves it, `GAP` with its tracking issue, `UNPROVEN` where the code
  applies the guarantee but no test covers that lane, or `NOT_APPLICABLE` with the reason. A new
  resolved variant cannot reach execution without declaring all fourteen, which is the defect class
  behind #860 to #863 (a lane added by copying an older one, silently dropping a guarantee). An
  `ENFORCED` cell's proof is resolved by importing the test module and reading its real
  `parametrize` marks, so a lane dropped from a proof's lane list fails the matrix instead of quietly
  voiding the cell. Current non-`ENFORCED` cells, all tracked: adapter SFT export-tree ordering
  (#918), formatter identity unchecked on the DPO/reward/on-policy RL/full-parameter SFT lanes
  (#919), pretraining sealed corpus and architecture hashes unverified (#921), pretraining
  precision/attention/placement sealed but not lowered (#922), and four guarantees enforced in
  code with no test on one lane each (#923). `--max-steps` is refused before dispatch on every
  sealed variant, in-process and under `--subprocess` (#920).
- **Versioned reasoning/tool trace foundation** — the language-neutral, hash-sealed `TraceRecord`
  preserves exact source-row lineage, ordered role context, reasoning/action/tool/result/final-answer
  boundaries, producer/model/prompt/request/response evidence, typed validation findings, and a
  separate immutable human-review decision. `trace-generate` now fails closed on requested-provider
  policy before any backend call, reauthorizes the backend-reported model, writes pending records plus
  a sanitized per-attempt report, and never promotes self-filtering to review. `trace-migrate`
  explicitly seals legacy rows (refusing a frontier `meta.teacher`, 2026-12-23); `trace-review` recomputes engine validation and writes
  approved/rejected successors; `trace-validate --require-approved` and first-party trainer admission recheck
  validation, current external project policy (unknown/frontier default-deny), and segment semantics,
  then refuse pending/rejected/tampered/unsupported records before model loading. The built-in `trace` draft
  schema makes the ordinary desktop Writing Studio the authoring foundation. Legacy rows and the
  `<think>reasoning</think>answer` training renderer/no-think baseline remain compatible, and
  `eval-run --reasoning` scores only the final answer, including close-tag-only
  output; an unclosed `<think>` block is a measured 0 (`reasoning_truncated`).
  Generated/imported reasoning remains
  explicitly unverified. No dedicated graphical Trace Studio, tool executor, semantic correctness
  judge, or tool/process trainer is claimed. See [`TRACE_RECORDS.md`](TRACE_RECORDS.md).

**Platform run lifecycle** (headless, contract-first)
- A language-neutral contracts substrate (`engine/corpus_studio/platform/`) turns goal + data +
  hardware into a validated run: **profile** the host + functional capability probes → **plan** a
  hash-sealed RunPlan → predict the **fit** (never `NATIVE_SAFE` from an estimate) → **run** it (via
  the supervisor, in-process or a kill-able **subprocess** worker) → **measure** the fit (watchdog) →
  account for the **artifact** (integrity-checked). CLI: `platform-probe / -plan / -run / -backends /
  -profiles / -storage / -schemas`.
- **Storage safe-spill profiler** (`platform-storage`): a dependency-light, **non-destructive** probe
  of the host's storage topology (mount / capacity / interface — NVMe / SATA / USB / network / virtual;
  no benchmark, no SMART read) plus a **per-role suitability** verdict that refuses an offload /
  checkpoint / scratch path on a USB bridge, a cloud-sync folder, a nearly-full disk, or inside the
  source repository — and flags the *runtime* risks a USB SSD or a WSL `/mnt` host drive creates for
  the model cache, dataset, repo, and venv (small-file / load-latency stalls). `--diagnose "<error>"`
  triages a training failure as storage-implicated (I/O error, dropped drive, full disk) vs a
  VRAM/kernel failure the disk can't explain; `--recommend` prints the per-role storage tier. The
  prerequisite for honest offload planning. See [`HARDWARE_STORAGE_PROFILE.md`](HARDWARE_STORAGE_PROFILE.md).
- **Environment Manager reference lifecycle** (`env-runtimes` / `env-plan` / `env-create` /
  `env-status` / `env-probe` / `env-lock` / `env-remove` / `env-recreate`): the 3-layer dependency
  model in code — a lightweight always-installable **control plane**, opt-in **capability profiles**,
  and **isolated per-backend worker environments**. The side-effectful path is deliberately limited
  to the legacy `backend-corpus-studio` rollback recipe, the exact-pinned math
  `backend-corpus-studio-readiness-v2` recipe, and the exact-pinned flash
  `backend-corpus-studio-readiness-flash-v1` recipe. It discovers Python runtimes, renders concrete
  no-shell argv + explicit indexes, binds a byte-exact worker wheel for readiness recipes, and
  requires the exact plan hash before mutation. Installation captures sanitized pip source/artifact
  evidence, validates the worker wheel's own METADATA/RECORD before install, compares its immutable
  payload files with the installed worker, and inventories every installed `RECORD` byte plus a
  manager-computed digest of every listed file. A new `verified` PackageLock carries
  `record_count_semantics="all_record_rows_v2"` and requires positive counts with
  `record_verified_entries == record_entries == installed_file_count` and no failed row;
  unrecorded site-package files and symlinks fail before
  installed torch is imported in a second process; a final lock is sealed only after the required
  probes and a stable post-probe inventory.
  Health/capability probes are also bracketed by clean inventories. Manager 1.4 keeps legacy-count
  contracts hash-verifiable for reconstruction, returns a non-mutating health admission refusal, and
  requires explicit complete RECORD semantics plus stronger measured configuration for
  every new creation. The existing manager-1.1 flash lock is preserved as historical evidence but is not
  grandfathered across the new adapter-state equality requirement; it requires replacement before a
  manager-1.2 health claim. Readiness-v2 requires one complete BF16/NF4/double-quant
  QLoRA math-SDPA forward/loss/backward/optimizer/adapter-reload tuple. Flash readiness-v1 requires
  the same complete QLoRA evidence under forced `SDPBackend.FLASH_ATTENTION` (no math/mem-efficient
  fallback), with CUDA bf16 autocast on the forced forward/backward so attention dtypes match real
  TRL/PEFT QLoRA training, plus scoped GPU allocator, `nvidia-smi` process-memory, host-RSS, phase
  timing, and optional temperature/power evidence. Flash readiness is Linux-only; independent probes
  cannot be unioned across either complete tuple. The math readiness-v2 environment is the preserved
  safety/rollback baseline and must not be mutated by flash work. Bounded manager and
  per-environment inter-process locks serialize lifecycle mutations; health/planning transactions
  take a consistent lease, and a managed run holds that lease until its worker exits. The manager
  detects worker/dependency drift and removes only contained owned paths. Sealed environment IDs are
  immutable evidence identities: replacement is blue/green under a new ID, while `env-recreate` is
  limited to an unsealed failed attempt.
  `RunPlan.environment_ref` pins the immutable
  lock hash and `platform-run --subprocess` dispatches with that managed interpreter after a live
  health check. Tests use fake installers and bounded synthetic probe evidence. Separately, the current
  native-Linux host has preserved the legacy/readiness identities and separate manager-1.2 research
  environments. The v2 matched 0.5B attempts each failed before step 1 on the earlier pre- versus
  post-accumulation verifier mismatch; the later v3 pair was never dispatched and cannot authorize
  work under manager-1.3 RECORD semantics. Fresh manager-1.3 v4 environments and normalized-equal
  plans were then sealed. The v4 math plan ran once and failed before step 1 when the
  post-accumulation verifier observed TRL's constructor-time BF16 recast of sealed FP32 adapter state;
  the v4 flash plan was withheld. No attempt produced an artifact or checkpoint. See
  [`HOST_STATE.md`](HOST_STATE.md). None of those facts is full-workload or offload proof. See
  [`ENVIRONMENT_MANAGER.md`](ENVIRONMENT_MANAGER.md); the full
  3-layer + MoE-safe forward plan is [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) +
  [`MOE_ARCHITECTURE.md`](MOE_ARCHITECTURE.md).
- **Static Model/Tokenizer foundation** (`model-inspect`): two versioned root contracts,
  `ModelDescriptor` and `TokenizerDescriptor`, plus deterministic JSON Schema and generated
  TypeScript types. The dependency-light inspector inventories a local snapshot without network
  access, importing torch/transformers/tokenizers, following links, or executing repository code. It
  separates requested revision from an immutable resolved commit; records file/hash/serialization
  risk and independent metadata/integrity/license/custom-code evidence; normalizes tokenizer base,
  added, effective-vocabulary, special-token, chat-template, and context metadata; and reports static
  model/tokenizer compatibility (compatible / resize required / incompatible / unverified). The model
  representation is MoE-safe: counts are scoped records, storage dtype/quantization are per component,
  semantic routing is separate from the `RunPlan` physical-execution specification, and unsupported
  topology remains unknown. A pure static parser recognizes hash-pinned Mixtral, Qwen2-MoE, DeepSeek
  V2, and DeepSeek V3 config structure; emits routed/shared/logical/active-per-token **expert-instance**
  counts; and labels runtime capability unverified. Malformed allowlisted metadata fails closed and
  MoE-like unsupported families are never guessed. This is **not** model loading, tokenizer
  training/editing, MoE execution, backend support proof, parameter-coordinate activity/residency, or
  hardware-fit proof. See [`MODEL_TOKENIZER_CONTRACTS.md`](MODEL_TOKENIZER_CONTRACTS.md) and
  [`MOE_ARCHITECTURE.md`](MOE_ARCHITECTURE.md) for the exact static evidence boundary.
- **Training objective foundation** (`training-objectives` / `training-objective-check`): a
  hash-sealed registry of 30 backend-independent definitions spanning pretraining, full/adapter SFT,
  completion/response masks, preference and reward optimization, four distillation modes,
  process/verifier/tool-use training, embedding/reranking/classification/multimodal work, and
  evaluation/merge/conversion/quantization-only operations. Every definition carries explicit
  dataset fields, label construction, masks, separately keyed loss components, model requirements,
  expected artifacts, resume/evaluation/hardware implications, and limitations. MoE-safe update
  policies can express shared/router/selected-expert/all-expert scopes, stable identity, exposure,
  optimizer clocks, starvation, and routing-collapse gates without owning physical placement. The
  compatibility report keeps dataset/model/backend evidence independent: a static manifest can earn
  only `declared_compatible`; installed packages or broad `TaskType` support never become verified
  objective support. This does **not** modify `RunPlan` or add new trainers. See
  [`TRAINING_SYSTEMS_ARCHITECTURE.md`](TRAINING_SYSTEMS_ARCHITECTURE.md).
- **MoE-safe parameter-accounting foundation** (`model-inspect --parameter-accounting` /
  `parameter-account`): a hash-sealed `ParameterAccountingReport` keeps logical, per-token,
  per-sequence, touched, resident, updated, exposed, and optional effective counts distinct. Every
  observation carries an exact model/coordinate scope, structured window, evidence source, coverage,
  value relation, identity basis, and resolved tied/shared/replica/quantized/state handling; unknown is
  an explicit gap, never zero. The static producer preserves descriptor declarations and performs
  bounded safetensors-header validation, promoting a header total to exact logical evidence only when
  the complete snapshot matches its recorded content hashes, identity handling is resolved, and the
  declaration agrees. Typed `RunEvent` observations can be reconciled into complete/incomplete/
  conflicting runtime reports, while allocator bytes are never converted into resident coordinates.
  `RunPlan`, `RunManifest`, `ArtifactManifest`, and `EvaluationResult` carry report refs. Existing
  trainers do not yet emit the complete measured runtime axes. Static expert-instance counts do not
  populate active/resident parameter-coordinate evidence, prove fit, or make a runtime speed claim.
  See [`PARAMETER_ACCOUNTING.md`](PARAMETER_ACCOUNTING.md).
- **Physical RunPlan foundation** (`platform-plan --physical-spec`): every newly planned run seals a
  `PhysicalExecutionSpec` containing concrete memory-tier resources, authoritative/cache/replica state
  placements, explicit offload rules, rank bindings, and parallel groups. Parameter-scoped plans pin a
  verified Phase 5 report; storage-backed plans pin and reproduce the exact `StorageProfile`
  assessment, with unsuitable targets refused and marginal/unknown risk requiring explicit acceptance.
  Static backend declarations and passing probes are both required for every non-trivial placement,
  offload, parallelism, and communication token. `platform-run` and workers recompute the canonical
  plan hash before execution. Built-in runners currently support only one explicit CPU or GPU resource;
  non-trivial plans are `PLANNED_UNPROVEN` and refused before trainer invocation. This is a planning
  boundary, not DeepSpeed/FSDP/NVMe or MoE execution proof. See
  [`RUN_PLAN_PHYSICAL_EXECUTION.md`](RUN_PLAN_PHYSICAL_EXECUTION.md).
- **Multi-backend registry with execution-contract admission**: a `BackendManifest` registry currently
  describes `corpus_studio` and `unsloth`. The first-party backend declares and proves the exact dense
  execution-contract surface. Unsloth has no Phase 9B execution-contract declaration or matching
  functional proof, so newly planned training is refused on every host rather than inferred from an
  import or static feature list. Native-Windows/WDDM Blackwell remains an additional hard refusal
  because its required math path is unavailable there.
- **From-scratch full-parameter pretraining (`workload_verified`, EXECUTABLE)**: `create-model` composes a
  from-scratch architecture config (compose-your-own / base-on-a-family; the custom-block path is
  security-gated and not built). `platform-plan --task-type pretraining` seals a random-init / continued
  plan (`ModelInitializationSpec` + a `TokenizerSourceSpec` that trains a BPE tokenizer from the corpus OR
  imports a hash-pinned one + the sharded `PretrainingDataPolicy`), and `platform-run` routes it to the
  first-party full-parameter `PretrainingRunner` - NOT the SFT/DPO adapter lane. The worker packs the corpus,
  random-inits from the arch config, trains full-parameter, and returns `PretrainingSuccessEvidence`; the
  supervisor INDEPENDENTLY reload-verifies the saved `model.safetensors` reproduces the trained export state
  before admitting `RunManifest.pretraining_success_evidence`. Promoted to `workload_verified` by a measured
  GPU bring-up (a 124M GPT-2 trained on the RTX 5070, seq 1024, supervisor-admitted evidence; see
  [`HOST_STATE.md`](HOST_STATE.md)). A PRODUCT claim, not a sealed IEEE cell; continued-pretraining from a
  checkpoint is the main remaining slice.
- **Offline DPO (preference) (`workload_verified`, EXECUTABLE)**: `platform-plan --task-type preference
  --objective dpo_qlora` admits a QLoRA-DPO plan AT PLANNING and lowers it into a sealed
  `ResolvedPreferenceExecutionConfiguration` (its own byte-locked seal, sibling to the SFT config) - a
  `PreferenceDataPolicy` (pair schema + preference formatter + prompt/response budget) + a
  `PreferenceOptimizationSpec` (beta / sigmoid loss / label-smoothing / frozen-base reference) bound to the
  `dpo_qlora` objective, with `--dpo-beta` / `--dpo-label-smoothing` / `--max-prompt-length` as fail-closed
  knobs. `platform-run` routes it to the first-party `PreferenceRunner` - NOT the SFT/pretraining lane. The
  worker consumes the sealed config directly, trains via a sequence-chunked log-prob primitive (which
  reaches seq 4096 on a 12 GB card where trl / off-the-shelf-liger cap at ~1024) over a frozen reference
  model, and returns `PreferenceExecutionEvidence`; the supervisor INDEPENDENTLY reload-verifies the saved
  `adapter.safetensors` reproduces the trained export state before admitting
  `RunManifest.preference_success_evidence`. Promoted to `workload_verified` by a measured GPU bring-up
  (Qwen3-4B-Instruct-2507, nf4 r16, seq 1024, 15 steps, loss 0.6931->0.0739, reward margin 0.0->31.64,
  504/504 LoRA tensors changed with observed gradients, peak 5.79 GiB; see [`HOST_STATE.md`](HOST_STATE.md)).
  A PRODUCT claim, not a sealed IEEE cell. The managed `platform-run --subprocess` route (a DPO worker
  wheel + sealed env) is the deployment follow-up, exactly as for pretraining (in-process routes now).
  Consumption guard (#862): the `PreferenceRunner` reads the sealed dataset ONCE before it dispatches the
  worker (`training/sealed_inputs.py`: one stable read, sha256 compared with
  `inputs.dataset.content_sha256`, the same bytes parsed), and the worker consumes only those verified rows.
  A post-plan or mid-read change, a missing or linked file, or a malformed or empty file is refused as
  `UNSUPPORTED_CONFIGURATION` at `dataset_verification` before any tokenizer or model load or output
  directory; the verified digest, byte/row counts and configuration hash are recorded in that stage event's
  payload. The GPU bring-up above predates this guard.
  Sealed loader (#863, `training/sealed_loader.py`): the worker loads the model and the tokenizer each from
  its own sealed binding (an immutable Hub commit or a digest-pinned local directory; local bindings are
  re-hashed by the runner before dispatch and again after the load), safetensors-only with
  trust_remote_code=False. Before any weights are allocated it applies and probes the sealed attention API
  and SDPA kernel, loads onto the sealed root device (cuda:0), observes placement, and lowers the sealed nf4
  compute dtype and trainable master dtype; training runs inside the exclusive sealed-kernel context. A
  value the worker cannot lower is refused at planning, at runner admission and in the worker, and the
  admitted identity is recorded in the `execution_config_verified` stage payload. The bring-up above
  predates this enforcement; GPU re-validation with a rebuilt worker wheel is pending.
- **Pairwise reward model (`reward_model`, `workload_verified`, EXECUTABLE)**: `platform-plan --task-type
  reward --objective reward_model` admits a plan AT PLANNING and lowers it into a sealed
  `ResolvedRewardExecutionConfiguration` (its own byte-locked seal, sibling to the DPO config) - a
  `RewardModelingSpec` (pairwise / Bradley-Terry / last-token pooling / margin) reusing the
  `PreferenceDataPolicy`, with `adapter_task_type=SEQ_CLS` and the `reward_model` export family. `platform-run`
  routes it to the first-party `RewardRunner` - NOT the SFT/DPO adapter lane. The worker (`run_reward`) loads
  a nf4 `AutoModelForSequenceClassification(num_labels=1)` + LoRA(SEQ_CLS) (the randomly-initialized score
  head trains via PEFT `modules_to_save`), scores each branch at the explicit last content token, trains a
  Bradley-Terry pairwise loss (cheaper than DPO - no reference model, no `[seq x vocab]` log-prob), carves a
  seeded held-out ranking set, and returns `RewardExecutionEvidence`; the supervisor INDEPENDENTLY
  reload-verifies the saved `adapter.safetensors` before admitting `RunManifest.reward_success_evidence`. The
  PROMOTION GATE is HELD-OUT pairwise ranking accuracy, never a falling training loss. Promoted to
  `workload_verified` by a measured GPU bring-up (Qwen2.5-0.5B-Instruct, nf4 QLoRA SEQ_CLS, seq 512, 20 steps,
  loss 0.7563->0.0, score margin -0.07->46.65, held-out accuracy 1.0/2, 337/337 tensors changed, NATIVE_SAFE,
  peak 0.95 GiB; see [`HOST_STATE.md`](HOST_STATE.md)). A PRODUCT claim, not a sealed IEEE cell. The managed
  `platform-run --subprocess` route (a reward worker wheel + sealed env) is the deployment follow-up.
  Consumption guard (#862): the `RewardRunner` reads the sealed dataset ONCE before it dispatches the worker
  (`training/sealed_inputs.py`: one stable read, sha256 compared with `inputs.dataset.content_sha256`, the
  same bytes parsed), and the worker consumes only those verified rows. A post-plan or mid-read change, a
  missing or linked file, or a malformed or empty file is refused as `UNSUPPORTED_CONFIGURATION` at
  `dataset_verification` before any tokenizer or model load or output directory; the verified digest,
  byte/row counts and configuration hash are recorded in that stage event's payload. The GPU bring-up above
  predates this guard.
  Sealed loader (#863, `training/sealed_loader.py`): the worker loads the model and the tokenizer each from
  its own sealed binding (an immutable Hub commit or a digest-pinned local directory; local bindings are
  re-hashed by the runner before dispatch and again after the load), safetensors-only with
  trust_remote_code=False. Before any weights are allocated it applies and probes the sealed attention API
  and SDPA kernel, loads onto the sealed root device (cuda:0), observes placement, and lowers the sealed nf4
  compute dtype and trainable master dtype; training runs inside the exclusive sealed-kernel context. A
  value the worker cannot lower is refused at planning, at runner admission and in the worker, and the
  admitted identity is recorded in the `execution_config_verified` stage payload. The bring-up above
  predates this enforcement; GPU re-validation with a rebuilt worker wheel is pending.
- **Full-parameter SFT (`dense_full_finetune`, `workload_verified`, EXECUTABLE)**: `platform-plan
  --task-type sft --adapter-method full_finetune --export-format merged_safetensors` seals a full-MODEL
  `ResolvedFullFinetuneExecutionConfiguration` (its own byte-locked seal, sibling to the adapter SFT config)
  - all parameters trainable, unquantized, full-state checkpoints, merged full-model export, the
  `full_parameter_sft` objective. `platform-run` routes it to the first-party `FullFinetuneRunner` - NOT the
  adapter SFT lane. The worker (`run_full_finetune`) reuses the pretraining full-model machinery (from a real
  base via `from_pretrained` + an SFT dataset), and the supervisor INDEPENDENTLY reload-verifies the saved
  `model.safetensors` before admitting `RunManifest.full_finetune_success_evidence`. Promoted to
  `workload_verified` by a measured GPU bring-up (Qwen2.5-0.5B-Instruct, bf16, seq 512, 12 steps, loss
  2.28->0.17, 290/290 tensors with observed gradients, peak 5.01 GiB; see [`HOST_STATE.md`](HOST_STATE.md)).
  This also FIXED a latent mis-seal (`full_parameter_sft` previously lowered silently to QLoRA). A PRODUCT
  claim, not a sealed IEEE cell; the managed subprocess wheel route is the deployment follow-up.
  Consumption guard (#862): the `FullFinetuneRunner` reads the sealed dataset ONCE before it dispatches the
  worker (`training/sealed_inputs.py`: one stable read, sha256 compared with
  `inputs.dataset.content_sha256`, the same bytes parsed), and the worker consumes only those verified rows.
  A post-plan or mid-read change, a missing or linked file, or a malformed or empty file is refused as
  `UNSUPPORTED_CONFIGURATION` at `dataset_verification` before any weights or tokenizer load or output
  directory; the verified digest, byte/row counts and configuration hash are recorded in that stage event's
  payload. The GPU bring-up above predates this guard.
  Sealed loader (#863, `training/sealed_loader.py`): the worker loads the model and the tokenizer each from
  its own sealed binding (an immutable Hub commit or a digest-pinned local directory; local bindings are
  re-hashed by the runner before dispatch and again after the load), safetensors-only with
  trust_remote_code=False. Before any weights are allocated it applies and probes the sealed attention API
  and SDPA kernel, loads onto the sealed root device (cuda:0; cpu_toy on cpu), observes placement, and
  lowers the sealed full-parameter storage dtype; training runs inside the exclusive sealed-kernel context.
  A value the worker cannot lower is refused at planning, at runner admission and in the worker, and the
  admitted identity is recorded in the `execution_config_verified` stage payload. The bring-up above
  predates this enforcement; GPU re-validation with a rebuilt worker wheel is pending. Known gap:
  full-parameter plans seal master, gradient and optimizer-state dtypes as fp32 while the worker trains in
  the storage dtype; those three are not enforced on this lane.
  No silent truncation (#861): after the pinned tokenizer loads and before the kernel probe or any weights
  load, the worker runs the adapter SFT lane's own full-content preflight (`trainer.preflight_sft_dataset`)
  over every verified row with the bound tokenizer (chat template included) and trains exactly the ids it
  measured. Under the default refuse policy an over-length, unrenderable or empty row anywhere is refused as
  `UNSUPPORTED_CONFIGURATION`; truncation needs both `data.truncation_policy` and
  `sequence.truncation_allowed`, and is then explicit and recorded as a deterministic token-coverage payload
  on the `truncation_analysis` stage, bound to the execution hash. The bring-up above ran on the earlier
  worker, which cut over-length rows silently; whether any of its rows exceeded 512 tokens has not been
  re-checked.
- **Worker wheel rebuild pending for the newer training-lane changes**: the rollout promotion gate
  bound to the sealed stability bounds (#886), GRPO reward scoring with the reward template and
  trailing-EOS pooling (#883), the over-length data preflight before model load (#937), the
  `optimizer_created` and per-step metric RunEvents on the DPO, reward, on-policy RL, pretraining and
  full-parameter SFT lanes (#942), and the pinned reward base and tokenizer bindings on
  `RewardSourceRef` (#925) all change worker code (`training/rollout_worker.py`,
  `training/reward_worker.py`, `training/preference_worker.py`, `training/trainer.py`,
  `training/full_finetune_trainer.py`, `training/pretraining_trainer.py`, `training/sealed_loader.py`)
  and the parent's admission in `platform/supervisor.py` and `platform/runners.py`. Other changes in
  the same batch are also inside the worker's import set (among them `quality/basic_quality.py`, which
  now imports `quality/image_near_dups.py` and `quality/images.py`, and `importers/jsonl_importer.py`).
  The managed environments pin the worker wheel by hash, so these changes do not reach a managed
  `--subprocess` run until the wheel is rebuilt, and after #942 the parent refuses a success from an
  older wheel that does not emit those RunEvents. They are proven by the torch-free test suite only;
  GPU re-validation with a rebuilt worker wheel is pending (tracked with the earlier rebuild in #924).
- **Identity-bound backend worker protocol 2.0**: every newly generated RunPlan hash-pins the exact
  static BackendManifest. A subprocess worker must send `hello` first with that manifest and its exact
  environment/lock ref; only then can the core dispatch. The parent enforces protocol/direction/body,
  correlation and run IDs, unique message IDs, acceptance/order, monotonic event sequence, terminal
  lineage/outcome, and artifact linkage. Managed dispatch additionally checks descriptor/lock recipe
  identity, current recipe digest/layer/target, backend digest, live health, and drift. Legacy unpinned
  plans remain readable but must be regenerated for protocol-2 subprocess dispatch. Both public run
  entry points verify the plan seal before a runner is invoked or spawned. Workers/installers own a
  POSIX session or Windows process group and use bounded process-tree termination; the fake-worker
  suite verifies a timed-out descendant does not survive. `run_accepted` echoes the sealed
  configuration hash of the one execution variant the plan carries (null only for echo), and the parent
  binds it to the dispatched variant (#860). See
  [`BACKEND_WORKER_PROTOCOL.md`](BACKEND_WORKER_PROTOCOL.md).
- **Effective execution contract (Phase 9B)**: every new first-party training plan embeds a separately
  hash-sealed `ResolvedExecutionConfiguration`. It pins exact dataset bytes, immutable model/tokenizer
  revisions or local hashes, objective/environment/capability/backend identities, per-state precision,
  quantization, the model attention API and all three PyTorch SDPA toggles, one explicit device map,
  every LoRA/optimizer/loss/schedule/checkpoint/data-format default, and the exact installed trainer
  interface. Backend admission requires one complete passing execution-combination probe plus the
  matching trainer surface; independent precision/quantization/optimizer/loss/kernel results cannot
  be unioned into support. The worker verifies and echoes the configuration hash before model
  loading, reapplies kernel toggles, consumes stabilized dataset bytes, rechecks local model/tokenizer
  roots after load, inventories singleton placement from every parameter and registered buffer, rejects
  hidden Accelerate CPU/disk offload state, and observes post-adapter placement/precision. Echo cannot execute a training
  plan. Runtime lane/`max_steps` flags are assertions only; they cannot alter the seal. Chat-template
  errors block and truncation analysis covers the complete pinned JSONL unless the plan explicitly
  permits truncation. Runner selection derives from the pinned backend manifest. Successful training
  requires canonical adapter change, honest materialized-gradient coverage, a real optimizer, exact
  per-step finite losses, verified output containment, recognized adapter bytes, and artifact
  integrity before measured fit becomes proven. Every execution gets a fresh UUIDv7 run ID, and
  final-adapter output is isolated under `<output-root>/runs/<run-id>/`; intermediate checkpoints are
  off by default and opt-in via `--checkpoint-cadence` on the adapter SFT lane, with exact-lineage
  `--resume-from` now shipped (#486, `workload_verified` at 7B/seq-4096). Adapter IDs include the
  run, role, and weight-content hash; persisted manifests live under `<record-root>/runs/<run-id>/`.
  Legacy plans remain readable but are not executable by the training runner; regenerate them.
  Consumption verification (#862) covers every single-file dataset lane (adapter SFT in the trainer;
  DPO, reward, full-parameter SFT and, once admitted, on-policy RL in their runners) through the shared
  torch-free `training/sealed_inputs.py`. `read_jsonl_bytes` splits lines exactly like `read_jsonl`
  (universal newlines only, so raw U+2028/U+2029/U+0085 inside a JSON string no longer split a row that
  planning accepted), and the stable read is bounded to the size seen at open. Known gap: pretraining
  corpus shards (`PretrainingShard.content_sha256`) and the pinned architecture config are not yet
  verified at consumption. See
  [`EFFECTIVE_EXECUTION_CONFIGURATION.md`](EFFECTIVE_EXECUTION_CONFIGURATION.md).
- **Reliability**: an in-process watchdog detects a stall/spill + captures a measured fit; the
  subprocess worker can **KILL a hung run** (→ `KERNEL_STALL`) and isolates a crash. The pre-Phase-9B
  lifecycle ran end to end on a real RTX 5070 under native Windows/WDDM, in-process and subprocess.
  That historical run does not verify the new effective-execution enforcement and is not bare-Linux,
  NVMe/offload, full-sequence 7B, or MoE-runtime proof.
- Consumed by the **Tauri 2 + React** contract-first client (`apps/web`); the former WPF/Avalonia heads
  were removed (#545).
- Checkpoint tracking during and after runs, resume-from-latest for targets
  with a CLI resume flag, and before/after evaluation comparison against the
  baseline captured at launch.
- A durable **training run registry** under `training_runs/` (`training-run-list`
  / `training-run-update`): launch metadata (argv, config, output dir), status
  lifecycle, pid, exit code, checkpoints, before-eval link. The desktop writes
  records directly; a run left `running` whose process is gone reconciles to
  `interrupted` on load. A read-only run history shows past runs in the Training
  tab. A `training_run` **regression gate** (`training-run-gate`) blocks when the
  trained model's **keyword-overlap score** dropped vs the baseline (a lexical proxy,
  not a quality verdict) and warns with "unverified linkage" when the after-eval
  targeted the base model. Surfaced by a "Gate run" button.
- A durable **model artifact registry** under `model_artifacts/`
  (`artifact-register`/`-list`/`-update`): the adapters/checkpoints a run produced,
  referenced by path (never moved). Base model + eval resolve live through the
  source `run_id`, not stored. **Path integrity** is re-checked on load and flags
  `missing` or `modified` if the weights change on disk: the artifact **list** uses a
  cheap size+mtime check over the weight files + descriptor (fast to glance), while the
  **weight card and promote gate** — the points where a decision is made — do a
  **byte-exact SHA-256** of the weight bytes, so even a size/mtime-preserving swap is
  caught. A live weight card
  (`artifact-card`, never stored) and a `model_artifact` **promote gate**
  (`artifact-gate`) that blocks "keep" when the artifact is `modified`/`missing`
  or the source run regressed. A desktop **Artifacts** tab registers from a run
  and keeps/rejects (promote-gated — a block refuses the keep).

**Version & restore**
- Durable dataset version records under `dataset_versions/` (`dataset-version-create`
  / `-list` / `-show`): each pins the dataset's identity — `row_count` + a
  streaming SHA-256 `content_fingerprint` over the ordered per-row exact
  signatures — plus links to source training runs, model artifacts, an evaluation
  report, and a dataset gate report. Nothing derivable is stored; scores/integrity/
  gate status resolve live in a version card. Live drift detection reports
  `matches` / `drifted` / `unreadable`, so a version can never silently
  misrepresent a changed dataset.
- A content-addressed, deduped **row store** (`dataset_versions/row_store.jsonl`)
  with a per-version ordered manifest, captured in one pass with the fingerprint.
  `dataset-version-diff` compares two versions (multiset added/removed/common +
  sample rows). `dataset-version-restore` reconstructs a version's rows to an
  `--output` file, verified against the recorded fingerprint (all-or-nothing,
  atomic, overwrite-safe), or **in place** with `--in-place` (undo-captured). The
  sanctioned single writer of `examples.jsonl` is the engine's `examples-append`.
  Capture/publication (store append -> manifest -> record) and row-store GC (manifest
  scan -> replace) are serialized by a cross-process version-store lock
  (`dataset_versions/.version_store.lock`: portable, bounded wait, same-thread
  reentrant, released on crash), so a version published while GC runs never loses
  rows (#859). The examples.jsonl writer lock is always taken before it. GC is
  fail-closed: it refuses (exit 1, nothing pruned) on a busy store, a manifest that is
  not UTF-8, a torn manifest line, a manifest whose row count disagrees with its
  record, or a failed replace. A capture killed mid-append leaves only states the next
  capture and GC recover without manual repair (a torn tail is newline-terminated at
  the byte level; readers skip torn or undecodable lines); see
  [`VERSIONING.md`](VERSIONING.md). Records, manifests, the GC-rewritten store and the
  lock file are created 0600 (single-owner projects).
- A desktop **Versions** tab: read-only history with a live integrity badge, an
  opt-in **Capture version** button, **View card**, a **diff view** ("Set diff
  base" → "Diff base → selected"), and **Restore this version** (in-place). The
  desktop in-place restore first captures the current dataset as an undo version
  and *refuses* if that undo isn't a genuine recovery point (rows couldn't be
  stored); then the engine reconstructs the selected version to a verified temp and
  the desktop atomically swaps it onto `examples.jsonl`. Any failure before the
  swap leaves the dataset untouched. See [`VERSIONING.md`](VERSIONING.md).
- After an import commit that added rows, the desktop **auto-captures a dataset
  version** (best-effort — an honest note if the snapshot can't be written, never a
  fake one).

**Workspace shell & desktop (v1.2.1–v1.2.15)**
- An **IDE-like workspace shell** with an activity bar: a **Start Center** (recent
  workspaces registry, a New Project wizard with a live folder-structure preview,
  open/initialize an existing folder — manifest-primary via `.corpus/project.json`),
  a **Universal Explorer** (VS Code-style file tree with file-type chips + an
  active-tab highlight, document tabs, text/JSON/image/binary viewers, a metadata
  panel; generated reports open read-only; `examples.jsonl` carries a single-writer
  caution), and the **Studio** (Dashboard, Writing Studio, Examples,
  Preference Review, Quarantine, Splits, Evaluation, AI Assist, Training, Arena,
  Artifacts, **Suites**, Versions, Debt, Settings) — a flat 15-tab strip in the
  retiring WPF prototype head (#545), re-skinned to the **Nocturne** grouped workflow-phase sidebar
  (Overview · Author · Measure · Evaluate · Train) on the cross-platform Avalonia
  shell (see [`design/`](design/)). Both New Project entry points open the one
  wizard. See [`WORKSPACE_SYSTEM.md`](WORKSPACE_SYSTEM.md).
- Two bottom-docked panels (mutually exclusive), toggled from the activity bar: a
  **Problems** panel (the dataset gate findings as a block-first list with fix hints
  and a count badge) and an **Output / Logs** panel (an ephemeral, local-only record of
  every engine CLI invocation — verb, outcome, duration, stderr on failure).
- Studio desktop refinements: a glanceable **dataset-debt grade badge** in the
  dashboard header (never auto-runs, marks itself stale on dataset change), a **debt
  trend** mini-chart (quality issue rate over recorded runs — labelled a lexical proxy,
  not the A–F grade), a **structured Quality metric grid** (PII-aware status banner +
  coloured rows, replacing the old text blob), a dark-themed **Projects** list, and the
  desktop surfacing of the **AI Assist candidate gate** (verdict + confirm-on-block).

**Distributable, resilient & crash-safe (v1.2.15)**
- A global exception handler (dialog + crash log at `%LOCALAPPDATA%/CorpusStudio/`)
  instead of silent process death; the engine service **never throws from its
  constructor** — a missing engine shows an in-app **"Python engine not found" setup
  screen** (locate the folder / set `CORPUS_STUDIO_ENGINE_DIR` / retry) rather than
  crashing. A **self-contained single-file** Windows publish profile
  (`dotnet publish -p:PublishProfile=win-x64`) needs no installed .NET runtime (the
  Python engine remains a runtime prerequisite). App + engine are versioned together.
- **Backend resilience:** local/OpenAI-compatible HTTP calls retry transient
  failures (HTTP 429/5xx + connection errors) with bounded exponential backoff and
  **fail fast on other 4xx**; health/model-list probes stay single-attempt. Each
  arena/evaluation/judge batch **isolates per-item failures** — one model's outage is
  recorded as a per-response backend error (surfaced in the Arena view) and the run
  finishes for every other model instead of aborting.
- **Data path:** one shared streaming JSONL reader backs strict reads, import
  preview, and file validation, so encoding (BOM-tolerant), blank-line skipping, and
  malformed-line handling can't drift; a declared-but-optional `orjson` accelerates
  the hot path when present with a stdlib fallback. Opening a document in the Explorer
  runs the read **off the UI thread** so a large file never stalls the window.
- Architecture: the desktop view-model has been decomposed from a single god-object
  into per-tab view-models behind interfaces, composed via a DI container
  (`Microsoft.Extensions.DependencyInjection`) with a shared `ViewModelBase`; **all tabs are
  extracted** (18 `IXxxViewModel` + `XxxViewModel`, incl. Training + Evaluation, the Quality
  panel, and the connection/rewrite-batch sub-VMs). Dashboard stays a composition view over the
  extracted children. Run-orchestration is being consolidated off the per-head code-behind into
  the VM as testable commands behind an **`IEngineService`** seam (issue #184): code-behind
  `_Click` handlers are down from 108 to ~59, with ~55 `ICommand`s.
- The WPF/Avalonia desktop that presented these views has been **removed** (#545); the target UI is
  the **Tauri 2 + React** frontend (`apps/web`, port in progress). See
  [`AVALONIA_MIGRATION_PLAN.md`](AVALONIA_MIGRATION_PLAN.md) (superseded, kept as history).

## Hard boundaries (by design)

- The engine **control plane** is dependency-light and is **not** a deep-learning framework
  (no backprop/optimizers/distributed training of its own). CUDA/PyTorch/Transformers live in an
  opt-in `[train]` worker runtime. The authoritative first-party path is sealed
  `platform-plan` -> supervised `platform-run`; the low-level `train-run` compatibility command is
  refused by default and labeled non-reproducible when explicitly enabled. See
  [`TRAINING.md`](TRAINING.md).
- External trainer launches show exact argv and require confirmation. First-party launches bind an
  exact backend/runner/environment/input/effective-configuration chain, use no shell, and write
  inspectable per-run metadata. No hidden lane switching.
- The engine never moves, copies, or deletes the user's weight files or
  `examples.jsonl` (reference paths only; the engine's `examples-append` is the
  sanctioned single writer of `examples.jsonl`).
- No silent cloud behavior, publishing, dataset upload, or auto-acceptance of
  AI-generated dataset rows. Provider permissions are enforced in the engine, not
  just the UI.

## Not built yet (future roadmap)

- **Surface the LLM judge in the Evaluation tab** — the `--judge-model` scorer ships in
  the engine and in suites; the desktop **Evaluation** tab still defaults to keyword
  overlap with no judge-model field.
- **A standalone tokenizer training/editing surface and isolated functional probes.** (The from-scratch
  pretraining vertical already trains a corpus BPE tokenizer as part of a run - see the pretraining entry
  above; what is unbuilt is a *dedicated* Studio surface to train/edit/inspect a tokenizer on its own.)
  Exact per-model counts already work when the optional `[model-tokenizer]` (`tokenizers`) extra can load
  the target tokenizer; tiktoken and the documented Unicode heuristic remain fallbacks. The static
  descriptor inspector deliberately does not execute a tokenizer, and the dependency-light core never
  makes a heavy tokenizer mandatory.
- **HF export/push** (upload/publishing) — see the hard boundary above; it stays a
  deliberate non-goal for now. (Read-only Hub *import* already ships.)
- **Decommission the WPF/Avalonia desktop** — it is a retiring prototype (#545); the target UI is the
  **Tauri 2 + React** frontend (`apps/web`). Dataset authoring is being re-homed to the engine CLI
  first (`examples-append`, in-place restore — #546, done); `apps/desktop` has been removed (#545). See
  `AVALONIA_MIGRATION_PLAN.md` (superseded, kept as history).
- Dataset-version **reorder detection** and a normalized row identity are still future.

  _Previously listed here but now **shipped** (see `CLI_REFERENCE.md`): row-store garbage collection
  (`dataset-version-gc`, fail-closed, `--dry-run`, serialized with version capture by the
  version-store lock, #859), opt-in export PII/secret redaction
  (`export --redact-pii`, with a redaction manifest — known patterns only, not de-identification), the
  desktop per-project gate-threshold editor (`gate-thresholds` read + `gate-thresholds-set` validated
  write), and the validator's recursive **lists-of-objects** checking (`SchemaField.item_fields`)._
- Smaller deferrals: an
  app icon. (CI hardening — ruff, mypy, pytest gate, dependabot, and CodeQL — is
  in place.)
