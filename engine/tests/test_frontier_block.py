"""Claude, OpenAI and Google output never becomes training data.

One shared matcher (providers.policy.frontier_provider_for_name) names frontier models in every
form a teacher tag, model id or route can take. Generation policy, the training-time trace recheck,
the dataset provenance gate, legacy trace admission and AI Assist all go through it. These tests are
library-level; the CLI paths are covered beside each command's existing tests.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from corpus_studio.ai_assist.assistant import build_ai_assist_prompt, run_ai_assist
from corpus_studio.gates.models import GateStatus
from corpus_studio.gates.provenance_gate import (
    ProvenanceScanError,
    TeacherStatus,
    classify_teacher,
    frontier_allowlist_keys,
    frontier_teacher_provider,
    load_provenance_allowlist,
    run_provenance_gate,
    save_provenance_allowlist,
    scan_jsonl_file_provenance,
)
from corpus_studio.model_backends.base import BackendGenerateResponse
from corpus_studio.platform.trace_records import (
    TraceRecordError,
    artifact_trace_source,
    build_reasoning_trace_record,
    check_trace_dataset_for_training,
    model_trace_producer,
    seal_trace_record,
    trace_record_from_legacy_row,
    trace_record_training_issues,
)
from corpus_studio.providers.policy import (
    ProviderPolicy,
    ProviderPolicyError,
    ProviderRole,
    authorize_action,
    frontier_provider_for_name,
    is_frontier_generation_source,
    resolve_policy,
)
from corpus_studio.training.traces import Trace
import corpus_studio.platform as P

# ---- the shared matcher -------------------------------------------------------------------------

FRONTIER_NAMES = {
    # Anthropic, including Bedrock, LiteLLM and proxy forms
    "claude-opus-4-8": "anthropic",
    "Claude-3-5-Sonnet": "anthropic",
    "anthropic": "anthropic",
    "anthropic/claude-x": "anthropic",
    "anthropic.claude-3-5-sonnet-v2": "anthropic",
    "us.anthropic.claude-sonnet-4": "anthropic",
    "bedrock/anthropic.claude": "anthropic",
    "litellm/claude": "anthropic",
    "openai_compatible/claude-3-opus": "anthropic",
    # OpenAI
    "openai": "openai",
    "azure-openai": "openai",
    "chatgpt-4o-latest": "openai",
    "gpt-3.5-turbo": "openai",
    "gpt-35-turbo": "openai",
    "gpt-4o": "openai",
    "gpt4": "openai",
    "GPT4o": "openai",
    "gpt-5": "openai",
    "o1": "openai",
    "o1-mini": "openai",
    "o3-mini": "openai",
    "o4-mini": "openai",
    "openai/o3": "openai",
    "davinci-002": "openai",
    "text-davinci-003": "openai",
    "ollama/gpt-4o": "openai",
    # Google
    "gemini-2.5-pro": "google",
    "models/gemini-2.5": "google",
    "vertex_ai/gemini": "google",
    "google": "google",
    "google/gemini-2.5-pro": "google",
    "palm-2": "google",
    "palm2": "google",
    "palm/text-bison": "google",
    "text-bison": "google",
    "bard": "google",
    # Review round: separators, invisible and dash characters, lookalike letters, more model names.
    "gpt_4o": "openai",
    "GPT 4": "openai",
    "gpt.4": "openai",
    "gpt\u20114o": "openai",
    "gpt\u20134o": "openai",
    "gpt\u00ad4o": "openai",
    "c\u200blaude-3-opus": "anthropic",
    "\u0441laude-3-haiku": "anthropic",
    "gpt-image-1": "openai",
    "dall-e-3": "openai",
    "text-curie-001": "openai",
    "text-ada-001": "openai",
    "code-cushman-001": "openai",
    "codex-mini-latest": "openai",
    "computer-use-preview": "openai",
    "learnlm-2.0-flash": "google",
    "openai/o3-mini": "openai",
}

OPEN_WEIGHT_NAMES = (
    "gpt2",
    "gpt-2",
    "gpt-neo-2.7b",
    "gpt-neox-20b",
    "gpt-j-6b",
    "gemma-2-9b",
    "google/gemma-2-9b",
    "olmo-2-13b",
    "llama3",
    "meta-llama/llama-3-70b-instruct",
    "qwen2.5-7b-instruct",
    "mistral-7b",
    "phi-3-mini",
    "foo1",
    "yolo1",
    "palmyra-x-004",
    "openai_compatible",
    "openai-compatible",
    "openai-community/gpt2",
    "openai/gpt-oss-20b",
    "gpt4all-falcon",
    "z-ai/glm-5.2",
    "ollama",
    "AIDC-AI/Marco-o1",
    "Skywork/Skywork-o1-Open-Llama-3.1-8B",
)


@pytest.mark.parametrize(("name", "provider"), sorted(FRONTIER_NAMES.items()))
def test_matcher_names_every_frontier_form(name: str, provider: str):
    assert frontier_provider_for_name(name) == provider
    assert frontier_teacher_provider(name) == provider


@pytest.mark.parametrize("name", OPEN_WEIGHT_NAMES)
def test_matcher_leaves_open_weights_alone(name: str):
    assert frontier_provider_for_name(name) is None
    assert frontier_teacher_provider(name) is None


def test_matcher_handles_blank_and_folded_input():
    assert frontier_provider_for_name(None) is None
    assert frontier_provider_for_name("   ") is None
    # NFKC folding: full-width letters cannot dodge the match.
    assert frontier_provider_for_name("\uff23\uff2c\uff21\uff35\uff24\uff25") == "anthropic"


def test_bare_frontier_vendor_alias_counts_as_frontier_teacher():
    assert frontier_teacher_provider("vertex") == "google"
    assert frontier_teacher_provider("vertex_ai/llama-3") is None
    assert frontier_teacher_provider(None) is None


# ---- G7: generation policy reads the model name, not only the provider id -----------------------

_APPROVE_ALL = {
    "outputs_trainable": True,
    "user_approved_generation": True,
    "acknowledge_untrusted_endpoint": True,
}


@pytest.mark.parametrize("model", ["claude-3-opus", "us.anthropic.claude-sonnet-4", "gpt-4o"])
def test_local_endpoint_reporting_a_frontier_model_is_blocked(model: str):
    for provider in ("openai_compatible", "ollama"):
        policy = resolve_policy(
            provider,
            model_id=model,
            overrides={f"{provider}/model:{model}": _APPROVE_ALL},
        )
        assert policy.can_generate_trainable() is False
        assert ProviderRole.TRAINABLE_OUTPUT_GENERATOR in policy.blocked_roles
        with pytest.raises(ProviderPolicyError, match="blocked from trainable generation"):
            authorize_action(policy, "generate-trace")
        assert is_frontier_generation_source(provider, None, model)


def test_local_open_model_stays_approvable():
    policy = resolve_policy(
        "openai_compatible",
        model_id="llama3",
        overrides={"openai_compatible/model:llama3": _APPROVE_ALL},
    )
    assert policy.can_generate_trainable() is True
    assert not is_frontier_generation_source("openai_compatible", None, "llama3")


def test_frontier_route_name_is_blocked_whatever_the_provider():
    assert is_frontier_generation_source("openrouter", "meta-llama/claude-tuned")
    assert is_frontier_generation_source("azure-openai")


# ---- G1, G5, G6: the provenance gate --------------------------------------------------------------


def test_allowlist_can_never_clear_a_frontier_teacher():
    allowlist = {
        "claude-opus-4-8": "x",
        "claude": "x",
        "anthropic": "x",
        "openai_compatible/claude-3-opus": "x",
        "google": "x",
        "gpt-4o": "x",
    }
    for teacher in ("claude-opus-4-8", "openai_compatible/claude-3-opus", "gemini-2.5-pro", "gpt-4o"):
        status, provider, note = classify_teacher(teacher, allowlist)
        assert status is TeacherStatus.QUARANTINED, teacher
        assert provider in {"anthropic", "openai", "google"}
        assert "never be allow-listed" in note


@pytest.mark.parametrize(
    "teacher",
    [
        "openai_compatible/claude-3-opus",
        "ollama/gpt-4o",
        "anthropic.claude-3-5-sonnet-v2",
        "us.anthropic.claude-sonnet-4",
        "bedrock/anthropic.claude",
        "models/gemini-2.5",
        "vertex_ai/gemini",
        "litellm/claude",
        "gpt4",
        "GPT4o",
    ],
)
def test_proxy_and_cloud_tags_are_quarantined_not_passed_or_unknown(teacher: str):
    assert classify_teacher(teacher)[0] is TeacherStatus.QUARANTINED


def test_open_weights_under_a_frontier_vendor_name_are_unverified_and_allowlistable():
    status, provider, _ = classify_teacher("google/gemma-2-9b")
    assert status is TeacherStatus.UNKNOWN and provider == "google"
    cleared = classify_teacher("google/gemma-2-9b", {"google/gemma-2-9b": "Gemma terms"})
    assert cleared[0] is TeacherStatus.PASS


def test_unverifiable_endpoint_and_router_tags_are_unknown():
    assert classify_teacher("openai_compatible")[0] is TeacherStatus.UNKNOWN
    assert classify_teacher("openrouter")[0] is TeacherStatus.UNKNOWN
    assert classify_teacher("openrouter/meta-llama/llama-3-70b")[0] is TeacherStatus.UNKNOWN
    assert classify_teacher("openrouter/openai/gpt-4o")[0] is TeacherStatus.QUARANTINED
    assert classify_teacher("openai_compatible/llama3")[0] is TeacherStatus.PASS


def test_save_refuses_frontier_keys_and_writes_nothing(tmp_path: Path):
    for key in ("claude", "anthropic", "google", "vertex", "openai_compatible/claude-3-opus"):
        with pytest.raises(ValueError, match="Refusing to allow-list"):
            save_provenance_allowlist(tmp_path, {"mistral": "Apache-2.0", key: "x"})
        assert not (tmp_path / "provenance_allowlist.json").exists()
    save_provenance_allowlist(tmp_path, {"google/gemma-2-9b": "Gemma terms"})
    assert load_provenance_allowlist(tmp_path) == {"google/gemma-2-9b": "Gemma terms"}


def test_load_ignores_frontier_keys_left_in_an_old_file(tmp_path: Path):
    (tmp_path / "provenance_allowlist.json").write_text(
        json.dumps({"claude": "old approval", "anthropic": "old", "qwen": "Apache-2.0"}),
        encoding="utf-8",
    )
    assert load_provenance_allowlist(tmp_path) == {"qwen": "Apache-2.0"}


def test_frontier_allowlist_keys_lists_only_frontier_names():
    assert frontier_allowlist_keys({"claude": "", "qwen": "", "gpt-4o": ""}) == ["claude", "gpt-4o"]
    assert frontier_allowlist_keys(["z-ai/glm-5.2"]) == []


def test_gate_reads_trace_record_producer_identity():
    trace_row = {
        "trace_id": "t",
        "segments": [],
        "producer": {
            "kind": "model",
            "provider_id": "openai_compatible",
            "requested_model_id": "local-model",
            "model_id": "claude-3-5-sonnet",
        },
    }
    clean_row = {
        "trace_id": "u",
        "segments": [],
        "producer": {"kind": "model", "provider_id": "ollama", "model_id": "llama3"},
    }
    report = run_provenance_gate([trace_row, clean_row])
    assert report.quarantined_rows == 1
    assert report.trainable_rows == 1
    assert report.overall_status is GateStatus.BLOCK


# ---- G2 core: streaming file scan at the sealed digest --------------------------------------------


def test_file_scan_counts_rows_and_checks_the_sealed_digest(tmp_path: Path):
    dataset = tmp_path / "train.jsonl"
    rows = [
        {"instruction": "a", "output": "b", "meta": {"teacher": "claude-opus-4-8"}},
        {"instruction": "c", "output": "d"},
        {"instruction": "e", "output": "f", "meta": {"teacher": "ollama/llama3"}},
    ]
    dataset.write_text(
        "\ufeff" + "".join(json.dumps(row) + "\n" for row in rows) + "\nnot json\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()

    report, read_digest = scan_jsonl_file_provenance(dataset, expected_sha256=digest)
    assert read_digest == digest
    assert report.total_rows == 4
    assert report.quarantined_rows == 1
    assert report.trainable_rows == 1
    assert report.unknown_rows == 2  # untagged plus the non-JSON line

    with pytest.raises(ProvenanceScanError, match="changed after it was hashed"):
        scan_jsonl_file_provenance(dataset, expected_sha256="0" * 64)
    with pytest.raises(ProvenanceScanError, match="cannot read"):
        scan_jsonl_file_provenance(tmp_path / "missing.jsonl")


# ---- G7 at training time and G8: trace admission and migration ------------------------------------


def _source() -> P.TraceSource:
    return P.TraceSource(
        artifact_ref="source.jsonl",
        artifact_sha256="a" * 64,
        source_row_id="b" * 64,
        source_row_index=1,
    )


def test_trace_recheck_refuses_a_reported_frontier_model_on_a_local_endpoint():
    overrides = {
        "openai_compatible/model:local-model": _APPROVE_ALL,
        "openai_compatible/model:claude-3-5-sonnet": _APPROVE_ALL,
    }
    snapshot = resolve_policy(
        "openai_compatible", model_id="claude-3-5-sonnet", overrides=overrides
    ).model_dump(mode="json")
    # Forge a snapshot that claims approval, as an old or tampered record might.
    snapshot.update(
        {
            "allowed_roles": ["trainable_output_generator"],
            "blocked_roles": [],
            "outputs_trainable": True,
        }
    )
    producer = model_trace_producer(
        backend="openai-compatible",
        provider_id="openai_compatible",
        provider_kind="local",
        requested_model_id="local-model",
        model_id="claude-3-5-sonnet",
        route_id=None,
        prompt_template_version="reasoning-system-v1",
        prompt_template="Reason carefully.",
        request={"messages": [{"role": "user", "content": "Q"}]},
        response_sha256="c" * 64,
        response_metadata={},
        decoding={},
        seed=None,
        policy_snapshot=snapshot,
        policy_source="user_override",
        captured_at="2026-07-13T12:00:00+00:00",
    )
    pending = build_reasoning_trace_record(
        trace=Trace(prompt="Q", thinking="A sufficiently detailed reasoning process.", answer="A"),
        source=_source(),
        producer=producer,
        created_at="2026-07-13T12:00:00+00:00",
        trace_id="trace-reported-frontier",
    )
    approved = seal_trace_record(
        P.TraceRecord.model_validate(
            pending.model_copy(
                update={
                    "trace_hash": "0" * 64,
                    "review": P.TraceReview(
                        status="approved",
                        reviewer="human",
                        reviewed_at="2026-07-13T12:30:00+00:00",
                    ),
                }
            ).model_dump(mode="json")
        )
    )
    issues = trace_record_training_issues(approved, overrides)
    assert any("frontier providers/routes/models" in issue for issue in issues)


_LEGACY = {
    "prompt": "Q",
    "thinking": "A sufficiently detailed reasoning process for the answer.",
    "answer": "A",
}


def test_legacy_trace_row_with_a_frontier_teacher_is_refused_for_training():
    claude_row = {**_LEGACY, "meta": {"teacher": "claude-opus-4-8"}}
    check = check_trace_dataset_for_training([claude_row])
    assert not check.ready
    assert "frontier model" in check.blocked[0]
    assert check_trace_dataset_for_training([{**_LEGACY, "meta": {"teacher": "llama3"}}]).ready


def test_trace_migrate_refuses_a_frontier_teacher_and_keeps_others_as_a_note():
    claude_row = {**_LEGACY, "meta": {"teacher": "us.anthropic.claude-sonnet-4"}}
    source = artifact_trace_source(
        artifact_ref="legacy.jsonl", artifact_sha256="d" * 64, row=claude_row, row_index=1
    )
    with pytest.raises(TraceRecordError, match="cannot be migrated"):
        trace_record_from_legacy_row(claude_row, source=source)

    open_row = {**_LEGACY, "meta": {"teacher": "ollama/llama3"}}
    record = trace_record_from_legacy_row(
        open_row,
        source=artifact_trace_source(
            artifact_ref="legacy.jsonl", artifact_sha256="d" * 64, row=open_row, row_index=1
        ),
    )
    assert record.producer.kind == "imported"
    assert "Legacy row declared meta.teacher: ollama/llama3" in record.notes


# ---- G9: AI Assist --------------------------------------------------------------------------------

_APPROVED_LOCAL = ProviderPolicy(
    provider_id="ollama",
    allowed_roles=[ProviderRole.TRAINABLE_OUTPUT_GENERATOR, ProviderRole.EVALUATOR],
    outputs_trainable=True,
    user_approved_generation=True,
)

_ROW = {"instruction": "Explain a loop.", "input": "", "output": "A loop repeats code."}


class _RowProposingBackend:
    """A model that proposes a replacement row and claims to be a human teacher."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, request):
        self.prompts.append(request.prompt)
        row = {**_ROW, "output": "A loop repeats a block of code.", "meta": {"teacher": "human"}}
        return BackendGenerateResponse(
            text=json.dumps({"summary": "s", "suggested_jsonl": json.dumps(row), "tags": []}),
            model_name="m",
        )


@pytest.mark.parametrize("action", ["review", "suggest-tags", "judge-preference-strength"])
def test_evaluator_actions_never_return_rows(action: str):
    backend = _RowProposingBackend()
    result = run_ai_assist(
        schema_id="instruction",
        action=action,
        rows=[_ROW],
        backend=backend,
        model="claude-opus-4-8",
        policy=resolve_policy("anthropic", model_id="claude-opus-4-8"),
    )
    assert result.suggested_jsonl == ""
    assert result.candidate_gate is None
    assert any("returns no dataset rows" in warning for warning in result.warnings)
    assert "suggested_jsonl" not in backend.prompts[0]


def test_evaluator_prompt_does_not_ask_for_rows_but_trainable_prompt_does():
    review = build_ai_assist_prompt(schema_id="instruction", action="review", rows=[_ROW])
    assert "suggested_jsonl" not in review
    assert "Do not write replacement rows" in review
    draft = build_ai_assist_prompt(schema_id="instruction", action="draft-example", rows=[_ROW])
    assert "suggested_jsonl" in draft


def test_trainable_suggestions_are_stamped_with_the_producing_model():
    result = run_ai_assist(
        schema_id="instruction",
        action="rewrite-output",
        rows=[_ROW],
        backend=_RowProposingBackend(),
        model="llama3",
        policy=_APPROVED_LOCAL,
    )
    stamped = json.loads(result.suggested_jsonl)
    assert stamped["meta"]["teacher"] == "ollama/llama3"  # the model's own claim is overwritten
    assert classify_teacher(stamped["meta"]["teacher"])[0] is TeacherStatus.PASS


def test_trainable_stamp_keeps_non_object_lines_and_uses_the_route():
    class _MixedBackend:
        def generate(self, request):
            return BackendGenerateResponse(
                text=json.dumps({"suggested_jsonl": json.dumps(_ROW) + "\n[1, 2]"}),
                model_name="m",
            )

    routed = ProviderPolicy(
        provider_id="openrouter",
        route_id="meta-llama/llama-3-70b",
        allowed_roles=[ProviderRole.TRAINABLE_OUTPUT_GENERATOR],
        outputs_trainable=True,
        user_approved_generation=True,
    )
    result = run_ai_assist(
        schema_id="instruction",
        action="draft-example",
        rows=[_ROW],
        backend=_MixedBackend(),
        model="meta-llama/llama-3-70b",
        policy=routed,
    )
    first, second = result.suggested_jsonl.splitlines()
    assert json.loads(first)["meta"]["teacher"] == "openrouter/meta-llama/llama-3-70b"
    assert second == "[1, 2]"


def test_structured_teacher_values_are_read_not_treated_as_untagged():
    row = {"text": "x", "meta": {"teacher": {"provider": "anthropic", "model": "claude-3"}}}
    report = run_provenance_gate([row])
    assert report.quarantined_rows == 1
