# Changelog

All notable changes to Corpus Studio are recorded in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

Corpus Studio is pre-alpha. No versioned releases yet. The one existing tag,
`wpf-avalonia-final`, is an archive tag that preserves the last commit with the old
WPF/Avalonia desktop; it is not a release.

## [Unreleased]

Changes on `main` since October 3, 2026.

### Added

- `schema-validate` gains `--check-images`, which opens each declared `image_path` image and reports its dimensions, mode, alpha, frame count, palette size and any integer upscale. It fails a row whose image cannot be decoded, is multi-frame, uses a mode that needs conversion, or whose extension contradicts its real format. It requires `--path-root`, because an image is opened only after its path resolves inside that root, and it needs the optional `[images]` extra (Pillow); without the extra the command refuses and names it instead of reporting a pass. (`949120c`, issue #971)
- CI gained a `windows-engine` job on `windows-latest` that runs the engine suite on Windows. It is not a required status check yet. (`85cff66`, issue #973)
- `schema-validate --check-images` gains `--image-near-dups`, a report-only check that groups exact, canonical and near-duplicate images and flip pairs, adds `image_duplicate_count` to the quality report and an `image_near_duplicates` category to the debt report, and removes nothing. `--near-dup-distance` sets the distance threshold (default 20, provisional). It needs the optional `[images]` extra. (#1043, issue #976)
- The security workflow gained an `Environment pin audit (pip-audit)` job that audits the pinned requirements of the six locked training-environment specs. It reports known advisories today, so it is red until those are resolved (#1001, #1049); it is not a required check. (#1037)

### Changed

- The quality and gate layers no longer report verdicts on dataset shapes they cannot assess. Each quality signal declares the field roles it needs; a signal with nothing to read is not computed and is named in `applicability.not_applicable_signals`. `dataset-debt` withholds the letter grade (`grade: null` with a `grade_reason`, replacing the `"N/A"` string) when there are no rows, when the shape does not support the text signals a grade rests on, or when no debt was found and applicability was never measured. Validation failures now name the field path, including the 1-based list index. `schema-validate` can check that `file_path`/`image_path` values exist when the schema declares `path_must_exist` and `--path-root` is given, and always reports which of those checks ran and which were skipped. `gate-run` and `chat-gate` resolve project-local schemas the same way `schema-validate` does. (`2b2da20`)
- The secret and PII detection used by the export gate, quality and debt reports, and `--redact-pii` now also recognizes OpenAI `sk-proj-`, `sk-svcacct-` and `sk-admin-` keys, Anthropic `sk-ant-api` and `sk-ant-admin` keys, Hugging Face `hf_` tokens, GitHub fine-grained `github_pat_` tokens, and the `gho_`, `ghu_`, `ghs_` and `ghr_` GitHub prefixes. (`29216dc`) It now also detects keys written directly after CJK text, and no longer treats a hyphenated slug with no digit, such as `sk-admin-dashboard-settings-page`, as a key. (#1011)
- The top-bar theme control in the web client keeps the fixed name "Dark theme" and exposes its state with `aria-pressed`, instead of swapping its label between Dark and Light. (#1018)
- A restrictive Content-Security-Policy is now set for the Tauri webview in `apps/web/src-tauri/tauri.conf.json`, where `app.security.csp` was previously `null`. It has not yet been exercised in a running desktop app. (#1014, issue #570)
- Evaluation and benchmark reports keep unavailable rows out of tag and score-band averages, weak tags, commonly failed examples and model ranking. `average_score` and the tag, band and benchmark averages are null, with a reason, when no row was measured; benchmark summaries report measured and unavailable counts and coverage, and a model whose measured rows differ from the reference set gets no rank. The regression gate warns instead of blocking when the baseline has no measured average. (#1030, issue #890)
- The on-policy RL (GRPO) promotion gate is bound to the seal: `StabilityController` seals `max_heldout_kl` (default 0.05) and `min_heldout_reward_lift` (default 0.0), admission refuses a held-out reward lift that does not exceed the sealed minimum or a KL bound that differs from the sealed ceiling, and a non-null `kl_target` is refused. Default values are left out of the hash payloads, so already-sealed plans keep their hashes. (#1027, issue #886)
- A served reward source (`RewardSourceRef`) can carry its own pinned reward base and tokenizer bindings and an adapter config digest, so the reward model no longer has to share the policy's base model. The bindings are re-hashed before dispatch and verified after load, and a served reward source without them is refused. Unset fields are left out of the hash payloads. (#1040, issue #925)
- DPO, reward, on-policy RL, pretraining and full-parameter SFT workers emit `optimizer_created` and per-step metric RunEvents and honour cancellation within a step, and admission checks that the recorded step losses match those events. A success reported by a worker built before this change lacks those events and is refused. (#1035, issue #942)
- The JSONL reader keeps integers outside orjson's exact range (below -2**63 or above 2**64 - 1) exact, instead of rounding them to a float or rejecting them, by parsing only such lines with the standard library. (#1047)
- The `[images]` extra now requires `pillow>=13.0.0` (was `>=10.0`). (#1048)

### Fixed

- `import-convert` writes its CSV, TSV and Parquet conversions to a temporary file and replaces the output only after the last row succeeds, so a failure mid-stream no longer leaves a partial staging file. CSV parsing errors, including oversized fields, are reported as errors instead of a traceback. (#948)
- `import-convert` keeps the existing permissions of an output file it replaces. (#948)
- JSON span extraction from model output in the evaluation scorers and the arena judge now runs in linear time instead of a quadratic regular expression search, so a degenerate or hostile response with many `{` characters can no longer stall a run. (`232a93d`)
- Run ids that consist only of dots, such as `.` or `..`, are refused, so run records stay inside `<out>/runs/`. `RunManifest.run_id` and `ArtifactManifest.artifact_id` require at least one character that is not a dot. (`9d3f42e`)
- Record ids that end with a dot, and reserved Windows device names such as `CON`, `nul` or `com1.txt`, are refused. The worker rejects such an id with `run_rejected` before `run_accepted`. (#1011)
- A minimal schema-valid worker heartbeat decodes as a heartbeat. (#1011)
- JSONL input is decoded line by line: a line that is not valid UTF-8 becomes a rejected row with an "Invalid UTF-8" error, and its neighbouring lines are still checked. A UTF-8 byte-order mark on the first line is ignored consistently, so a BOM-prefixed dataset reads the same in `examples-list`, `examples-clean` and the other examples commands as in the strict readers. (`07f1f69`)
- `examples-list`, `examples-clean`, `examples-edit` and `examples-delete` report a line of `examples.jsonl` that is not valid UTF-8 as `line N: Invalid UTF-8` and leave the file unchanged. (#1011)
- `examples-append` and `import-commit` now report the same `line N: Invalid UTF-8` error, without a traceback, when the existing `examples.jsonl` contains invalid UTF-8, and leave the file unchanged. Ported from #1007 by @mikeyerke. (#1013)
- `new-project` reports an invalid project id as a single error line instead of a traceback. (#1011)
- `platform-run` refuses a `--max-steps` value that differs from the schedule sealed in the RunPlan, before dispatch, on every variant, both in-process and with `--subprocess`. (#1010)
- Training lanes (adapter SFT, full-parameter SFT, DPO, reward and on-policy RL) verify that the formatter identity sealed in the execution configuration matches the worker's renderer, and refuse a mismatch before dataset reads or worker imports. Existing sealed plans remain compatible. (#1031, issue #919)
- An evaluation judge reply with no finite numeric score is now recorded as an unavailable `scorer_error` row instead of a measured 0. It increments `unavailable_examples` and is excluded from `average_score`. NaN and Infinity no longer produce a score, while finite out-of-range values such as 150 still clamp to 0-100. (#1024, issue #891)
- `eval-run --reasoning` scores the answer even when the model output has only a closing `</think>` tag, using the text after the last `</think>`. An unclosed `<think>` block is a measured 0 marked `reasoning_truncated`, not an unavailable row, and `no_reasoning` is set only when the output has no reasoning markup. Strict training-import parsing is unchanged. (#1029, issue #888)
- Reward-model runs are now checked against sealed promotion-gate thresholds: held-out pairwise ranking accuracy must strictly exceed `min_heldout_accuracy` (default 0.5, which is chance level and fails), and at least `min_heldout_pairs` held-out pairs (default 2) must be evaluated. The worker, supervisor admission and GRPO reward-source binding all enforce the gate. Default values are left out of the hash payloads, so already-sealed plans keep their hashes. (#1025, issue #871)
- `import-convert` and `preference-export` now refuse an output that targets a project's `examples.jsonl`, including a name in any letter case, a symlink to it, and a hard link to it in the project folder. They print a refusal that points to `import-commit` or `examples-append` and exit 2 without writing anything. `preference-export` also writes a multiply linked output through a temporary file and replace, so a hard link kept in another directory does not change the dataset. (#1039, issue #873)
- One malformed backend response, a deeply nested JSON response body, or a per-row `RuntimeError` no longer aborts `eval-run`. The failing row is recorded as an unavailable `backend_error` (or `scorer_error` for a scorer failure) with the exception type, and later rows are still scored. `KeyboardInterrupt` and `SystemExit` still propagate. The HTTP backend adapters now raise `ValueError` on unexpected response bodies, deeply nested JSON is treated as unparseable in the backends, the arena judge and AI Assist, and an Ollama response with `content: null` is read as an empty string instead of `"None"`. Arena judge scores that are not finite are dropped, and finite scores are clamped to 0-100. (#1026, issue #892)
- `build-worker-wheel` checks for its setuptools build backend first and refuses with the install line instead of a traceback. `setuptools>=64` and `wheel>=0.43` are now declared in the `[dev]` extra. This affected Python 3.12 virtual environments on any platform, which no longer seed setuptools. (`8a86dcd`)
- GRPO rollout rewards are scored with the reward model's own chat template and trailing-EOS pooling, the same token ids the reward model was trained on, for both training and held-out evaluation. (#1028, issue #883)
- The DPO, reward and on-policy RL workers refuse over-length data before the kernel probe or any model load, instead of only after the model loads. The refusal is `UNSUPPORTED_CONFIGURATION`, and the token coverage is recorded as a `truncation_analysis` payload bound to the execution hash. (#1033, issue #937)

### Windows

- The documented engine gate can now be collected and run on a Windows checkout. (`b4d682f`, `148c52c`)
- Durable checkpoint writes no longer fail on Windows with `OSError: [Errno 9] Bad file descriptor`. (`8f1a949`)
- The worker protocol channel is pinned to UTF-8, so a run whose dispatch contains non-ASCII text, for example under an accented or CJK user-profile path, is no longer refused for tampering on a Windows host with a non-UTF-8 locale. (`9e9d5c9`)
- JSONL and manifest records, and exported JSON schemas, are written with LF line endings on every platform. (`5ac2524`, `f83ae94`)
- Tests that need to create symlinks are skipped through a capability probe on hosts that cannot create them, such as unprivileged Windows, instead of failing. (#1046, part of #972)

### Internal

- The remaining "Eval Lab" and "Evaluation Lab" display text in the training evaluation handoff steps (`engine/corpus_studio/training/eval_handoff.py`) and in the description of the built-in evaluation schema (`schemas/builtin/evaluation.schema.json`) now reads "Evaluation Studio". (#1036, part of #541)
- The required `web` check now always reports: the `web` workflow no longer uses a path filter, and it skips its build steps only when no web-related path changed. (#1012)
- The security workflow gained a pip-audit job for the packaged engine's runtime dependencies, installed from the built wheel. (#1019)
- The documented local gate now runs the same commands as the Linux CI job, including coverage. (#1010)
- The `tauri-rust` CI job now runs `cargo test --locked`, so the Content-Security-Policy unit test added in #1014 runs in CI, and `apps/web/src-tauri/Cargo.toml` declares `rust-version = "1.92"`, matching the minimum declared by the `tauri` and `tauri-build` crates. (#1034)
- Added this changelog and refreshed the README, CLI reference and developer docs. (#1038)
- `engine/constraints.txt` now pins the full dependency set CI resolves for the `[dev]` install, not only pydantic and ruff, so an upstream release cannot change what CI installs without a reviewed change. (#1045, part of #1002)
- Dependabot dependency bumps: #864, #869, #870, #949, #950, #951, #961, #964, #965, #966, #967, #968, #994, #995, #996, #1009, #1020, #1021, #1022, #1023.
