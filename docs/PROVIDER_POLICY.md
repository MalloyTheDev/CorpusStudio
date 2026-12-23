# Provider Policy

Corpus Studio enforces **role-based provider/model capability policy in the
engine** — not only in the desktop UI. The same guard runs for the CLI, the
desktop, and tests, so no surface can bypass it.

## Roles

- **Trainable Output Generator** — may produce trainable dataset content
  (rewritten rows, drafted/synthetic examples, preference-pair candidates) only
  when the exact provider/model/route policy allows it.
- **Evaluator / Judge / Critic** — may score, critique, classify, label, compare
  outputs, and judge preference strength, producing **non-trainable metadata**.

Trainable-generating actions today: `rewrite-output`, `draft-example`, `generate-trace`.
Evaluator actions: `review`, `suggest-tags`, `judge-preference-strength`.

## Defaults

| Provider | Trainable generation | Notes |
|---|---|---|
| **OpenAI** | **Blocked** (evaluator-only) | The generator role is on `blocked_roles`; a user override cannot re-enable it. |
| **Anthropic** | **Blocked** (evaluator-only) | Same as OpenAI. |
| **Google Gemini / PaLM** | **Blocked** (evaluator-only) | Same as OpenAI. A user override cannot re-enable generation, and the provenance allowlist cannot clear a Google teacher (no exceptions). |
| **OpenRouter** | **Route-aware** | Routes to `openai/*`, `anthropic/*`, and `google/*` inherit the block; other routes may generate only when that exact route is approved. |
| **Ollama** (local) | **Off until approved** | Approve a specific model (`outputs_trainable` + `user_approved_generation`). A model name that matches a frontier name is treated as frontier. |
| **Local OpenAI-compatible** | **Off until *explicitly acknowledged*** | Host-inferred, so unverifiable (could be a local model OR a proxy fronting a frontier API). Generation approval requires `acknowledge_untrusted_endpoint` **in addition to** `outputs_trainable` + `user_approved_generation`. A requested or reported model name that matches a frontier name is treated as frontier, whatever the approval. |
| Unknown provider | Blocked (evaluator-only) | Safest fallback. |

`requires_human_review` is always true for trainable generation. Every generated
candidate is returned `review_required` and must go through
**generate → validate → quality check → gates → human review → accept/edit/reject → save**.
Evaluator-only output never enters trainable fields through the normal save flow.

## Policy resolution

`resolve_policy(provider_id, model_id, route_id, overrides)`:
0. Normalize provider identity to a lowercase canonical ID; blank IDs are invalid.
1. Start from the built-in default for `provider_id` (evaluator-only fallback if unknown).
2. For OpenRouter, apply route inheritance (`openai/*`, `anthropic/*`, `google/*` → blocked; others → generator role allowed but still needs approval).
3. Apply the most-specific project override (`provider/route:…`, `provider/model:…`, or `provider`).

Provider identity is inferred from the transport backend + `base_url` by exact
hostname (`api.openai.com → openai`, `openrouter.ai → openrouter`, otherwise a
local OpenAI-compatible server). This is a **heuristic** — set an explicit
provider id when it matters (a provider reached through a proxy/gateway URL
cannot be identified from the host alone).

**Safety invariants (enforced):**
- User overrides may only set a safe key allowlist (`outputs_trainable`,
  `user_approved_generation`, `acknowledge_untrusted_endpoint`, notes, display
  name). Role and blocking fields are **not** overridable, and the frontier block
  is re-asserted last — so no override can re-enable generation for
  OpenAI/Anthropic/Google/frontier routes.
- A host-inferred `openai_compatible` endpoint can't generate trainable rows on
  `user_approved_generation` alone — it also needs `acknowledge_untrusted_endpoint`
  (a conscious "this is a trusted local model, not a frontier proxy"), so a local
  proxy fronting a frontier API can't be silently approved to launder its outputs
  into training data.
- A requested or backend-reported model name that matches a frontier name is
  treated as frontier **whatever the provider id**. A local endpoint (Ollama or
  OpenAI-compatible) that reports `claude-3-opus`, `gpt-4o` or `gemini-1.5-pro`
  is blocked like the vendor itself, at generation time and again at training
  admission. Matching uses the shared frontier-name matcher described under
  **Training-data provenance** below.
- The provenance allowlist can never clear a frontier teacher (Anthropic,
  OpenAI or Google): the frontier check runs before the allowlist, and saving an
  allowlist with a frontier key is refused.
- OpenRouter routes must be fully qualified (`vendor/model`). A bare, slash-less
  route id (e.g. `gpt-4o`) cannot be vetted and is treated as frontier — denied.
- `authorize_action` is default-deny: an action that is neither a known trainable
  nor a known evaluator action is rejected, not permitted as an evaluator call.
- A `TraceRecord` policy snapshot is provenance, not authority. Trace review and training reload the
  project-local override file, re-resolve both requested and backend-reported model identities, and
  require the current authoritative policy to reproduce the stored snapshot. Unknown providers,
  case tricks, revocation, drift, and frontier routes therefore fail closed at admission time too.

## Training-data provenance

The rule: output from Claude (Anthropic), OpenAI and Google models is kept out of
training, with **no exceptions**. Generation-time policy (above) stops those
providers from producing trainable rows here; the provenance check stops rows
that were produced elsewhere and carry a frontier teacher.

**Shared frontier-name matcher.** One matcher in `providers/policy.py`
(`frontier_provider_for_name`) is used by policy resolution, the provenance gate,
trace checks and AI Assist. Before matching it folds the name: NFKC, case-fold,
invisible format characters (zero-width spaces, soft hyphens) removed, every dash
character mapped to `-`, and common Cyrillic and Greek lookalike letters mapped to
Latin. It then matches anywhere in the string:

- Anthropic: `claude`, `anthropic`.
- OpenAI: `openai` (also `azureopenai`), `chatgpt`, `gpt-3` through `gpt-9` with a
  hyphen, underscore, dot, space or nothing between (`gpt4`, `GPT4o`, `gpt_4o`,
  `gpt 4`), `gpt-image`, `dall-e`, `davinci`, `babbage`, `text-` or `code-` with
  `curie` / `ada` / `cushman`, `codex-mini`, `computer-use-preview`, and the
  o-series (`o1` to `o9`) where a model name starts (the whole string or after a
  `/`, `:` or space), so open models such as `Marco-o1` are not matched.
- Google: `gemini`, `palm`, `bard`, `text-` / `chat-` / `code-` / `codechat-` with
  `bison` / `unicorn` / `gecko`, `learnlm`, and the vendor names `google`,
  `googleai`, `google-genai`.

So Bedrock IDs (`anthropic.claude-3-sonnet...`), Vertex names
(`vertex_ai/gemini-1.5-pro`), LiteLLM names (`litellm/claude-3-opus`) and proxy
tags (`openai_compatible/claude-3-opus`) are all caught. For a `vendor/model` tag
both halves and the whole string are checked. A structured teacher value (an
object or list) is read by joining its string values. Open-weight names such as
`gpt2`, `gpt-neo`, `gpt-j`, `gpt-oss`, `gemma` and `olmo` are **not** matched, and
neither are open weights published under a frontier vendor's own name
(`google/gemma-2-9b`, `openai/gpt-oss-20b`, `openai-community/gpt2`): those stay
unknown under the normal rules and can be allow-listed by exact tag.
`openai_compatible` (a local server protocol) is not the vendor. Known false
positives that cannot be cleared: any name containing `claude` or `anthropic`
(for example `Claudette`), because a miss here would let frontier output through.

**The allowlist cannot clear a frontier teacher.** The project
`provenance_allowlist.json` (and `--allow-teacher`) exists to declare an open
teacher the gate does not recognize as trainable-clean. The frontier check runs
**before** the allowlist, so an entry never clears a Claude, OpenAI or Google
teacher, Google included. Saving an allowlist refuses frontier keys:
`provenance-allowlist-set`, `export --allow-teacher` and the engine save function
all reject them. A frontier key already sitting in a hand-edited file has no
effect.

**Unknown is not safe, but not a refusal either.** An untagged or unrecognized
teacher is `unknown`: it warns with a count (most datasets carry no teacher tag),
and blocks only where a strict mode is set (`provenance-gate --strict`,
`export --provenance-strict`).

**Honest limit.** Every check reads the *declared* teacher (`meta.teacher` by
default). A row whose origin is omitted or misstated is not caught by its
content; the check cannot detect undeclared origin.

### Where the check runs

- **Generation time**: `resolve_policy` / `authorize_action` before any backend
  call (`ai-assist`, `trace-generate`), with the backend-reported model
  re-resolved before a candidate is kept.
- **`provenance-gate`**: per-row report over a dataset; advisory standalone
  (exit 0, verdict in the report).
- **`export --check-provenance`**: refuses the export (exit 2) on any frontier
  teacher row.
- **`platform-plan`**: runs the check on the training dataset and GRPO prompts at
  the sealed dataset digest, and on every pretraining shard found at plan time at
  that shard's declared `content_sha256`, and **refuses to seal the plan** when any
  row's declared teacher is a frontier model. Unknown teachers are a warning with a
  count. A pretraining shard not found at plan time (it may live under a different
  `--corpus-root` at run time) is reported as unchecked, not refused. Runs are not
  re-checked at execution time, so a plan sealed before this check existed is not
  re-scanned. No contract change.
- **Legacy trace rows and `trace-migrate`**: `meta.teacher` is read; a frontier
  teacher is refused, never converted into an `imported` record.
- **`trace-review`, `trace-validate --require-approved` and trainer admission**:
  re-resolve the requested and backend-reported model identities against current
  policy, so a frontier model name fails closed.
- **AI Assist**: evaluator actions (`review`, `suggest-tags`,
  `judge-preference-strength`) return no replacement rows; rows suggested by a
  trainable action carry `meta.teacher` set to the provider/model that produced
  them, so later checks can see their origin.

## Approving a local model (local-first, inspectable)

Approvals live in project-local `provider_policy_overrides.json`:

```
python -m corpus_studio.cli provider-approve --provider ollama \
  --project-dir path/to/project --model llama3
```

Inspect effective policy:

```
python -m corpus_studio.cli provider-policy --provider ollama \
  --model llama3 --project-dir path/to/project
```

Revoke with `--revoke`. Approving an evaluator-only provider (OpenAI/Anthropic/Google)
is refused (exit code 2).

## Not implemented

Real OpenAI/Anthropic/OpenRouter API clients — policy is enforced regardless of
whether a given transport is implemented (evaluator-only providers are configured,
not embedded). The approved-generation → review-queue pipeline shipped in v1.2 as
candidate gating; see [`AI_ASSIST.md`](AI_ASSIST.md).
