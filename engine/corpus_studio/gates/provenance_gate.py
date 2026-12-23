"""Per-row dataset **provenance** gate (data-safety).

Reads each row's declared *teacher* (the model/provider that GENERATED the row, e.g.
``meta.teacher``) and applies the provider policy per row, so a dataset can be checked for
**non-trainable-provenance** rows *before* it is used to train. This is the licensing counterpart
to ``provider-policy`` (which gates generation time: which provider you may generate/train *with*)
and ``run-provenance`` (which fingerprints a whole run). Neither of those walks an existing dataset
and quarantines rows by who produced them; this does.

Each distinct teacher is bucketed:

* **quarantined**: the teacher names a frontier model or provider (Anthropic / OpenAI / Google,
  matched by the shared ``frontier_provider_for_name`` matcher on the whole tag and on the model
  half of a ``vendor/model`` tag). Training on these rows would distill a restricted model into
  yours. The frontier check runs BEFORE the allowlist, so no allowlist entry can ever clear it,
  and the allowlist refuses to store a frontier key at all.
* **pass**: the teacher is declared trainable-clean: a recognized local/open provider, or one
  the user allow-listed (e.g. an MIT-licensed open model).
* **unknown**: no teacher tag, or an unrecognized teacher whose license can't be determined:
  quarantine-until-verified (never assumed safe).

**Honesty boundary (read before trusting the verdict):** this trusts each row's *self-declared*
teacher. A row that omits or misstates its teacher is NOT caught by content, an ``unknown``
teacher is treated as unsafe (not clean), and a ``pass`` reflects a declared/allow-listed license,
not a proof of origin. It is a licensing/provenance check over declared metadata, not a detector
of where text actually came from.
"""

from __future__ import annotations

from collections.abc import Iterable
import hashlib
import json
import os
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field

from corpus_studio.gates.models import GateStatus
from corpus_studio.providers.policy import (
    FRONTIER_PROVIDER_IDS,
    ProviderRole,
    frontier_provider_for_name,
    resolve_policy,
)

PROVENANCE_ALLOWLIST_FILENAME = "provenance_allowlist.json"
DEFAULT_TEACHER_FIELD = "meta.teacher"
UNTAGGED_LABEL = "(untagged)"

# The role whose licensing terms this gate enforces (shown in the report header).
CHECKED_ROLE = ProviderRole.TRAINABLE_OUTPUT_GENERATOR.value

# Fully-qualified ``vendor/model`` prefixes (as used in ``meta.teacher`` tags) and bare provider
# names, mapped to a provider id so the gate can apply that provider's policy. Frontier MODEL names
# are not listed here: ``frontier_provider_for_name`` in providers/policy.py is the one source of
# truth for them.
_VENDOR_ALIASES: dict[str, str] = {
    "anthropic": "anthropic",
    "claude": "anthropic",
    "openai": "openai",
    "azure-openai": "openai",
    "azure_openai": "openai",
    "google": "google",
    "gemini": "google",
    "palm": "google",
    "vertex": "google",
    "vertex-ai": "google",
    "vertex_ai": "google",
    "vertexai": "google",
    "openrouter": "openrouter",
    "ollama": "ollama",
    "openai_compatible": "openai_compatible",
    "openai-compatible": "openai_compatible",
}

_FRONTIER_NOTE_SUFFIX = "frontier-model output can never be allow-listed as training data"


class TeacherStatus(str, Enum):
    """Per-teacher provenance verdict (distinct from the row-level gate status)."""

    PASS = "pass"  # trainable-clean provenance
    QUARANTINED = "quarantined"  # known-restricted provider, non-trainable
    UNKNOWN = "unknown"  # untagged / unrecognized, quarantine-until-verified


# Display order: most-severe first, so the human table leads with what blocks.
_TEACHER_STATUS_ORDER = {
    TeacherStatus.QUARANTINED: 0,
    TeacherStatus.UNKNOWN: 1,
    TeacherStatus.PASS: 2,
}


class TeacherProvenanceBucket(BaseModel):
    """One distinct teacher's roll-up: its resolved status, row count, and reason."""

    teacher: str  # the declared meta.teacher value, or the untagged label
    provider_id: str = ""  # the provider the teacher resolved to (best-effort)
    status: TeacherStatus
    row_count: int
    note: str = ""  # licensing / reason note (never a raw secret)


class ProvenanceGateReport(BaseModel):
    """Per-row provenance verdict for a dataset. Counts are row tallies, never a
    folded quality score; the verdict is a licensing/provenance judgment over the
    rows' *declared* teachers."""

    role: str = CHECKED_ROLE
    teacher_field: str = DEFAULT_TEACHER_FIELD
    target: str = ""
    generated_at: str | None = None
    total_rows: int = 0
    trainable_rows: int = 0  # PASS
    quarantined_rows: int = 0  # QUARANTINED
    unknown_rows: int = 0  # UNKNOWN
    strict: bool = False  # True => UNKNOWN rows also BLOCK
    overall_status: GateStatus = GateStatus.PASS
    summary: str = ""
    buckets: list[TeacherProvenanceBucket] = Field(default_factory=list)


def _extract_teacher(row: dict, teacher_field: str) -> str | None:
    """Read a dotted-path field (default ``meta.teacher``) as a trimmed string, or
    None when absent/blank. Non-string scalars are coerced; containers yield None."""
    current: object = row
    for part in teacher_field.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    if current is None:
        return None
    if isinstance(current, (dict, list)):
        # A structured teacher ({"provider": "anthropic", "model": "claude-3"}) is read by joining its
        # string values, so a frontier name inside it is still found instead of reading as untagged.
        text = " ".join(_teacher_strings(current)).strip()
        return text or None
    text = str(current).strip()
    return text or None


def _teacher_strings(value: object) -> list[str]:
    """Every scalar string inside a nested teacher value, in order."""
    if isinstance(value, dict):
        return [part for item in value.values() for part in _teacher_strings(item)]
    if isinstance(value, list):
        return [part for item in value for part in _teacher_strings(item)]
    if value is None:
        return []
    text = str(value).strip()
    return [text] if text else []


def _split_tag(teacher: str) -> tuple[str, str | None]:
    """Split a ``vendor/model`` tag into (vendor, model); a bare name has no model half."""
    normalized = teacher.strip().lower()
    if "/" not in normalized:
        return normalized, None
    vendor, model = normalized.split("/", 1)
    return vendor, model


def frontier_teacher_provider(teacher: str | None) -> str | None:
    """The frontier provider a teacher tag names ("anthropic" / "openai" / "google"), or None.

    Checks the whole tag and the model half of a ``vendor/model`` tag with the shared matcher, so
    proxy and cloud forms (``openai_compatible/claude-3-opus``, ``ollama/gpt-4o``,
    ``bedrock/anthropic.claude``, ``vertex_ai/gemini``) are caught. A bare vendor alias
    (``vertex``, ``azure-openai``) also counts. An open-weight model published under a frontier
    vendor's own name (``google/gemma-2-9b``, ``openai/gpt-oss-20b``) is NOT frontier output.
    """
    if teacher is None or not teacher.strip():
        return None
    name = teacher.strip()
    vendor, model = _split_tag(name)
    for candidate in (name, model):
        provider = frontier_provider_for_name(candidate)
        if provider is not None:
            return provider
    if model is None:
        alias = _VENDOR_ALIASES.get(vendor, vendor)
        if alias in FRONTIER_PROVIDER_IDS:
            return alias
    return None


def frontier_allowlist_keys(keys: Iterable[str]) -> list[str]:
    """The keys of an allowlist (or any iterable of teacher names) that name a frontier model or
    provider. Such a key may never be stored or honored: frontier output is never trainable."""
    return sorted(
        {key for key in keys if isinstance(key, str) and frontier_teacher_provider(key) is not None}
    )


def frontier_allowlist_refusal(keys: list[str]) -> str:
    """One ASCII sentence explaining why these allowlist keys are refused."""
    listed = ", ".join(f"'{key}'" for key in keys)
    return (
        f"Refusing to allow-list {listed}: Claude (Anthropic), OpenAI and Google models are "
        f"evaluator-only and their output can never be used as training data."
    )


def _provider_for_teacher(teacher: str) -> str:
    """Best-effort provider id for a teacher model string. A ``vendor/model`` tag uses its vendor
    prefix; a bare name uses the frontier matcher, then the alias table; otherwise the string is
    treated as its own provider id (unrecognized, so UNKNOWN)."""
    vendor, model = _split_tag(teacher)
    if model is not None:
        return _VENDOR_ALIASES.get(vendor, vendor)
    frontier = frontier_provider_for_name(vendor)
    if frontier is not None:
        return frontier
    return _VENDOR_ALIASES.get(vendor, vendor)


def classify_teacher(
    teacher: str | None,
    allowlist: dict[str, str] | None = None,
) -> tuple[TeacherStatus, str, str]:
    """Classify one teacher into (status, provider_id, note).

    Order of precedence: untagged: UNKNOWN; a frontier model or provider: QUARANTINED, checked
    BEFORE the allowlist so no allowlist entry can clear it; user allow-listed: PASS; a recognized
    restricted provider: QUARANTINED; a recognized open/local provider: PASS; anything else:
    UNKNOWN (quarantine-until-verified, never a false PASS).
    """
    allowlist = allowlist or {}
    if teacher is None or not teacher.strip():
        return (
            TeacherStatus.UNKNOWN,
            "",
            "untagged - quarantine until the generating model is verified",
        )

    name = teacher.strip()
    frontier = frontier_teacher_provider(name)
    if frontier is not None:
        terms = resolve_policy(frontier).license_or_terms_note or (
            "provider terms restrict using outputs to train competing models"
        )
        return TeacherStatus.QUARANTINED, frontier, f"{terms} ({_FRONTIER_NOTE_SUFFIX})"

    provider_id = _provider_for_teacher(name)
    vendor, model = _split_tag(name)

    # An explicit user declaration (by exact teacher or by provider) clears a non-frontier teacher
    # the gate can't recognize. A frontier key is never honored even if a caller passes one.
    for key in (name, name.lower(), provider_id):
        if key in allowlist and frontier_teacher_provider(key) is None:
            note = allowlist[key].strip() or "user-declared trainable-clean"
            return TeacherStatus.PASS, provider_id, note

    if provider_id in FRONTIER_PROVIDER_IDS:
        # A frontier vendor's namespace holding a name the matcher does not flag: an open-weight
        # release such as google/gemma-2-9b. Not frontier output, but its license is unverified.
        return (
            TeacherStatus.UNKNOWN,
            provider_id,
            "open-weight model under a frontier vendor's name - verify its license, then "
            "allow-list this exact teacher",
        )
    if provider_id == "openai_compatible" and model is None:
        return (
            TeacherStatus.UNKNOWN,
            provider_id,
            "an OpenAI-compatible endpoint with no model name cannot be verified - tag the model",
        )
    if provider_id == "openrouter":
        # A non-frontier OpenRouter route is still a hosted third-party model whose terms this gate
        # does not know, so it is unverified rather than restricted or clean.
        return (
            TeacherStatus.UNKNOWN,
            provider_id,
            "hosted model routed through OpenRouter - verify the routed model's terms, then "
            "allow-list this exact teacher",
        )

    # Resolve the provider policy WITHOUT project overrides: the provenance verdict is about the
    # teacher's licensing terms, not this project's generation approval (and resolve_policy
    # re-asserts the frontier block regardless of overrides).
    policy = resolve_policy(provider_id, model_id=name)
    blocked = ProviderRole.TRAINABLE_OUTPUT_GENERATOR in policy.blocked_roles
    recognized = policy.default_policy_source != "fallback"

    if blocked and recognized:
        note = policy.license_or_terms_note or (
            "provider terms restrict using outputs to train competing models"
        )
        return TeacherStatus.QUARANTINED, provider_id, note
    if recognized and not blocked:
        note = policy.license_or_terms_note or "recognized local/open provider - trainable"
        return TeacherStatus.PASS, provider_id, note
    return (
        TeacherStatus.UNKNOWN,
        provider_id,
        "unrecognized teacher - quarantine until its license is verified "
        "(allow-list it if you know it is trainable-clean)",
    )


def _verdict(quarantined: int, unknown: int, total: int, strict: bool) -> tuple[GateStatus, str]:
    """Map the tallies to a gate status + human summary. BLOCK on any quarantined
    row (and, under strict, any unknown row); WARN when unknown rows remain."""
    if quarantined > 0:
        extra = f" and {unknown} unknown-provenance row(s)" if (strict and unknown) else ""
        return (
            GateStatus.BLOCK,
            f"BLOCK - {quarantined} row(s) from restricted teacher(s){extra} must be removed "
            "before training (data availability is not data permission).",
        )
    if unknown > 0 and strict:
        return (
            GateStatus.BLOCK,
            f"BLOCK (strict) - {unknown} row(s) have unknown provenance; verify or allow-list "
            "their teacher before training.",
        )
    if unknown > 0:
        return (
            GateStatus.WARN,
            f"PASS with warnings - all teachers are trainable-clean, but {unknown} row(s) have "
            "unknown provenance (quarantine-until-verified). Re-run with --strict to block them.",
        )
    return (
        GateStatus.PASS,
        f"PASS - all {total} row(s) have trainable-clean provenance.",
    )


def _is_trace_record_shaped(row: dict) -> bool:
    """Same shape test as platform.trace_records.is_trace_record_row, kept local so this gate stays
    importable without the platform package."""
    return (
        "trace_hash" in row
        or ("trace_id" in row and "segments" in row)
        or (row.get("contract_version") == "1.0.0" and "producer" in row and "segments" in row)
    )


def row_teacher_label(row: object, teacher_field: str = DEFAULT_TEACHER_FIELD) -> str | None:
    """The declared identity that produced one row, or None when it declares none.

    A plain row reads ``teacher_field`` (default ``meta.teacher``). A TraceRecord row reads its
    producer: any producer identity field (provider id, requested model, reported model, route)
    that names a frontier model wins, so a frontier identity hidden in any one of them is caught;
    otherwise a model producer is labelled ``provider/model``."""
    if not isinstance(row, dict):
        return None
    if _is_trace_record_shaped(row):
        producer = row.get("producer")
        if isinstance(producer, dict):
            identities = [
                value.strip()
                for value in (
                    producer.get("provider_id"),
                    producer.get("requested_model_id"),
                    producer.get("model_id"),
                    producer.get("route_id"),
                )
                if isinstance(value, str) and value.strip()
            ]
            for identity in identities:
                if frontier_teacher_provider(identity) is not None:
                    return identity
            provider = producer.get("provider_id")
            model = producer.get("model_id")
            if (
                producer.get("kind") == "model"
                and isinstance(provider, str)
                and provider.strip()
                and isinstance(model, str)
                and model.strip()
            ):
                return f"{provider.strip()}/{model.strip()}"
    return _extract_teacher(row, teacher_field)


def _report_from_counts(
    counts: dict[str, int],
    total: int,
    *,
    teacher_field: str,
    allowlist: dict[str, str],
    strict: bool,
    target: str,
    generated_at: str | None,
) -> ProvenanceGateReport:
    """Classify each teacher label once and roll the row counts up into a report."""
    buckets: list[TeacherProvenanceBucket] = []
    trainable = quarantined = unknown = 0
    for label, count in counts.items():
        raw_teacher = None if label == UNTAGGED_LABEL else label
        status, provider_id, note = classify_teacher(raw_teacher, allowlist)
        if status == TeacherStatus.PASS:
            trainable += count
        elif status == TeacherStatus.QUARANTINED:
            quarantined += count
        else:
            unknown += count
        buckets.append(
            TeacherProvenanceBucket(
                teacher=label,
                provider_id=provider_id,
                status=status,
                row_count=count,
                note=note,
            )
        )

    # Most-severe teacher first, then by row count desc, then name: stable + readable.
    buckets.sort(key=lambda b: (_TEACHER_STATUS_ORDER[b.status], -b.row_count, b.teacher))

    overall, summary = _verdict(quarantined, unknown, total, strict)
    return ProvenanceGateReport(
        teacher_field=teacher_field,
        target=target,
        generated_at=generated_at,
        total_rows=total,
        trainable_rows=trainable,
        quarantined_rows=quarantined,
        unknown_rows=unknown,
        strict=strict,
        overall_status=overall,
        summary=summary,
        buckets=buckets,
    )


def run_provenance_gate(
    rows: list[dict],
    *,
    teacher_field: str = DEFAULT_TEACHER_FIELD,
    allowlist: dict[str, str] | None = None,
    strict: bool = False,
    target: str = "",
    generated_at: str | None = None,
) -> ProvenanceGateReport:
    """Pure per-row provenance gate. Buckets rows by declared teacher, classifies
    each teacher, and returns the roll-up + BLOCK/WARN/PASS verdict. Non-dict rows
    count as untagged (UNKNOWN)."""
    # Aggregate rows per teacher label (untagged rows share one bucket).
    counts: dict[str, int] = {}
    for row in rows:
        label = row_teacher_label(row, teacher_field) or UNTAGGED_LABEL
        counts[label] = counts.get(label, 0) + 1
    return _report_from_counts(
        counts,
        len(rows),
        teacher_field=teacher_field,
        allowlist=allowlist or {},
        strict=strict,
        target=target,
        generated_at=generated_at,
    )


class ProvenanceScanError(ValueError):
    """A dataset file could not be scanned at the exact bytes a plan seals."""


def scan_jsonl_file_provenance(
    path: Path | str,
    *,
    expected_sha256: str | None = None,
    teacher_field: str = DEFAULT_TEACHER_FIELD,
    allowlist: dict[str, str] | None = None,
) -> tuple[ProvenanceGateReport, str]:
    """Stream a JSONL file once, hashing every byte while bucketing rows by declared teacher.

    Returns the provenance report and the sha256 of the bytes that were read. When
    ``expected_sha256`` is given (the digest a plan seals) and the bytes read differ, raises
    ``ProvenanceScanError``, so the verdict always describes the sealed dataset. Blank lines are
    skipped; a line that is not a JSON object counts as untagged (UNKNOWN). Memory use is bounded
    by the number of distinct teachers, not the file size."""
    source = Path(path)
    digest = hashlib.sha256()
    counts: dict[str, int] = {}
    total = 0
    try:
        with source.open("rb") as handle:
            for raw in handle:
                digest.update(raw)
                text = raw.decode("utf-8", errors="replace").lstrip("\ufeff").strip()
                if not text:
                    continue
                total += 1
                try:
                    row = json.loads(text)
                except (ValueError, RecursionError):
                    row = None
                label = row_teacher_label(row, teacher_field) or UNTAGGED_LABEL
                counts[label] = counts.get(label, 0) + 1
    except OSError as exc:
        raise ProvenanceScanError(f"cannot read {source} for the provenance check: {exc}") from exc
    sha256 = digest.hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ProvenanceScanError(
            f"{source} changed after it was hashed for the plan; the provenance check must read "
            "the exact sealed bytes"
        )
    report = _report_from_counts(
        counts,
        total,
        teacher_field=teacher_field,
        allowlist=allowlist or {},
        strict=False,
        target=str(source),
        generated_at=None,
    )
    return report, sha256


_STATUS_MARK = {
    TeacherStatus.QUARANTINED: "QUARANTINED",
    TeacherStatus.UNKNOWN: "UNKNOWN",
    TeacherStatus.PASS: "PASS",
}


def render_provenance_gate_text(report: ProvenanceGateReport) -> str:
    """Human-readable table + verdict (for the CLI's stderr / a screenshot). The
    machine-readable verdict lives in the JSON report; this mirrors it for people."""
    lines = [
        f"Provenance gate - {report.role} ({report.total_rows} row(s), teacher={report.teacher_field})",
    ]
    for bucket in report.buckets:
        mark = _STATUS_MARK[bucket.status]
        lines.append(
            f"  {mark:<12} {bucket.row_count:>6}  {bucket.teacher}"
            + (f"  ({bucket.note})" if bucket.note else "")
        )
    lines.append(f"VERDICT: {report.summary}")
    return "\n".join(lines)


def provenance_allowlist_path(project_dir: Path | str) -> Path:
    return Path(project_dir) / PROVENANCE_ALLOWLIST_FILENAME


def load_provenance_allowlist(project_dir: Path | str) -> dict[str, str]:
    """Load the project's teacher allow-list (``{teacher-or-provider: license note}``), or an empty
    mapping when absent/unreadable. Fails closed: a non-dict file or a non-string value is dropped,
    so a hand-edited file can never crash the gate or silently turn a note into an approval. A key
    naming a frontier model or provider (written by an older version or by hand) is dropped too and
    never honored. Values are coerced to strings (the note)."""
    path = provenance_allowlist_path(project_dir)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, OSError, UnicodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    result: dict[str, str] = {}
    for key, value in data.items():
        if not isinstance(key, str) or isinstance(value, (dict, list)):
            continue
        if frontier_teacher_provider(key) is not None:
            continue
        result[key] = "" if value is None else str(value)
    return result


def save_provenance_allowlist(project_dir: Path | str, allowlist: dict[str, str]) -> Path:
    """Write the allow-list atomically (temp file + replace) to avoid partial writes.

    Raises ``ValueError`` (and writes nothing) when any key names a frontier model or provider:
    Claude, OpenAI and Google output can never be declared trainable-clean."""
    refused = frontier_allowlist_keys(allowlist)
    if refused:
        raise ValueError(frontier_allowlist_refusal(refused))
    path = provenance_allowlist_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(allowlist, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path
