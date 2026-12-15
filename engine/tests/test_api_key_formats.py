"""The secret detector recognizes current API key and token formats (issue #874).

Before #874 only the legacy ``sk-<alphanumerics>`` shape, Slack ``xox*-`` and GitHub classic ``ghp_``
tokens matched. Project-scoped OpenAI keys, Anthropic keys, Hugging Face tokens and GitHub
fine-grained / OAuth / app tokens passed the export gate and survived ``--redact-pii``.

Every key here is SYNTHETIC: built at runtime from the real prefix plus a repeated filler of the real
shape, so no literal in this file looks like a live credential to a secret scanner.
"""

from __future__ import annotations

import json
import time

import pytest

from corpus_studio.exporters.redaction import redact_rows, redact_text
from corpus_studio.gates.models import GateStatus
from corpus_studio.gates.runner import run_export_gates
from corpus_studio.quality.basic_quality import _PII_API_KEY_RE, build_basic_quality_report

# The four shapes from the issue's reproduction, then the remaining GitHub classic token prefixes.
CURRENT_FORMAT_KEYS = {
    "openai_project": "sk-proj-" + "Ab3dEf6hIj9k" * 4 + "_" + "Lm2nOp5q" * 3,
    "openai_service_account": "sk-svcacct-" + "Zx9Yw8Vu7Ts6" * 3 + "-" + "Qr5Po4" * 2,
    "openai_admin": "sk-admin-" + "Mn3Bv4Cx5Za6" * 3,
    "anthropic_api": "sk-ant-api03-" + "Ab3dEf6hIj9k" * 7 + "-AA",
    "anthropic_admin": "sk-ant-admin01-" + "Hg7Fd6Sa5Lk4" * 6 + "_x",
    "hugging_face": "hf_" + "AbCdEfGhIj" * 3 + "0123",
    "github_fine_grained": "github_pat_11" + "ABCDEFGHIJ" * 2 + "_" + "abcdefghij" * 6,
    "github_oauth": "gho_" + "A1b2C3d4E5" * 3 + "f6g7h8",
    "github_user_to_server": "ghu_" + "Q9w8E7r6T5" * 3 + "y4u3i2",
    "github_server_to_server": "ghs_" + "Z1x2C3v4B5" * 3 + "n6m7k8",
    "github_refresh": "ghr_" + "P0o9I8u7Y6" * 3 + "t5r4e3",
}
LEGACY_KEYS = {
    "openai_legacy": "sk-" + "A" * 48,
    "stripe_style": "pk-" + "Ab12Cd34Ef56Gh78",
    "slack_bot": "xoxb-" + "1234567890-abcdefghij",
    "github_classic_personal": "ghp_" + "AbCdEfGhIj" * 2 + "Kl",
}
ALL_KEYS = {**CURRENT_FORMAT_KEYS, **LEGACY_KEYS}


def _row(key: str) -> dict[str, str]:
    return {"text": f"deploy token for the staging box: {key} (rotate monthly)"}


@pytest.mark.parametrize("name", sorted(ALL_KEYS))
def test_each_format_is_matched_in_full(name: str) -> None:
    key = ALL_KEYS[name]
    assert _PII_API_KEY_RE.findall(_row(key)["text"]) == [key]


@pytest.mark.parametrize("name", sorted(CURRENT_FORMAT_KEYS))
def test_quality_report_flags_current_formats(name: str) -> None:
    report = build_basic_quality_report([_row(CURRENT_FORMAT_KEYS[name])])
    findings = {finding.kind: finding for finding in report.pii_findings}
    assert "api_key" in findings
    assert findings["api_key"].severity == "high"
    # The sample is masked: never the raw key.
    assert CURRENT_FORMAT_KEYS[name] not in findings["api_key"].sample


@pytest.mark.parametrize("name", sorted(CURRENT_FORMAT_KEYS))
def test_export_gate_blocks_current_formats(name: str) -> None:
    gate_report = run_export_gates([_row(CURRENT_FORMAT_KEYS[name])], "raw_text")
    assert gate_report.overall_status == GateStatus.BLOCK


@pytest.mark.parametrize("name", sorted(ALL_KEYS))
def test_redaction_masks_the_whole_key(name: str) -> None:
    key = ALL_KEYS[name]
    redacted, hits = redact_text(_row(key)["text"])
    assert hits == {"api_key": 1}
    assert redacted == "deploy token for the staging box: [REDACTED:api_key] (rotate monthly)"


def test_redacted_export_no_longer_blocks_and_leaks_nothing() -> None:
    rows = [_row(key) for key in CURRENT_FORMAT_KEYS.values()]
    assert run_export_gates(rows, "raw_text").overall_status == GateStatus.BLOCK

    redacted, report = redact_rows(rows)

    dumped = json.dumps(redacted)
    for key in CURRENT_FORMAT_KEYS.values():
        assert key not in dumped
    assert {hit.kind: hit.count for hit in report.by_kind} == {"api_key": len(CURRENT_FORMAT_KEYS)}
    assert build_basic_quality_report(redacted).pii_finding_count == 0
    assert run_export_gates(redacted, "raw_text").overall_status != GateStatus.BLOCK


@pytest.mark.parametrize(
    "text",
    [
        # Prefixes in ordinary prose, or bodies too short to be a credential.
        "Use a task-management tool and a risk-assessment-framework.",
        "sk-proj-short is not a key",
        "the sk-ant-api03-tiny placeholder",
        "load hf_model_name_v2 from the hub",
        "github_pat_ followed by nothing useful",
        "ghs_abc and gho_def are too short",
        "my_hf_" + "AbCdEfGhIj" * 4,  # embedded after a word character, not a token boundary
        "ask-proj-" + "a" * 30,  # 'sk-' inside a longer word
    ],
)
def test_near_misses_are_not_flagged(text: str) -> None:
    assert _PII_API_KEY_RE.findall(text) == []
    report = build_basic_quality_report([{"text": text}])
    assert "api_key" not in {finding.kind for finding in report.pii_findings}


def test_hyphenated_slug_is_not_an_api_key() -> None:
    text = "Open sk-admin-dashboard-settings-page for details"
    assert _PII_API_KEY_RE.findall(text) == []
    report = build_basic_quality_report([{"text": text}])
    assert "api_key" not in {finding.kind for finding in report.pii_findings}


@pytest.mark.parametrize("name", sorted(ALL_KEYS))
def test_key_directly_after_cjk_text_is_flagged(name: str) -> None:
    key = ALL_KEYS[name]
    text = "密钥" + key
    assert _PII_API_KEY_RE.findall(text) == [key]


def test_api_key_scan_of_a_long_slug_stays_fast() -> None:
    # One prefix plus a long hyphenated body with no digit. A quadratic rescan
    # of that body would blow this bound; a single pass does not.
    blob = "sk-admin-" + ("ab-" * 20000)
    started = time.perf_counter()
    assert _PII_API_KEY_RE.search(blob) is None
    assert time.perf_counter() - started < 0.5
