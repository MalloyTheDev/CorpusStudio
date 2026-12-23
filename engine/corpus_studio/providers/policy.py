"""Role-based provider/model capability policy.

Enforced in the engine (not only the desktop UI): the same
``authorize_action`` guard runs for the CLI, the desktop, and tests. Trainable
generation is only permitted when the resolved policy explicitly allows it AND
a human review step follows.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
import re
from typing import Any
import unicodedata
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, computed_field


class ProviderRole(str, Enum):
    """What a provider/model/route is permitted to do."""

    TRAINABLE_OUTPUT_GENERATOR = "trainable_output_generator"
    EVALUATOR = "evaluator"


# AI Assist actions that produce trainable dataset content (rows a user could
# accept into the dataset). These require generation-approved policy.
TRAINABLE_ACTIONS = frozenset({"rewrite-output", "draft-example", "generate-trace"})
# Evaluator/critic actions producing non-trainable metadata only.
EVALUATOR_ACTIONS = frozenset({"review", "suggest-tags", "judge-preference-strength"})


class ProviderPolicyError(Exception):
    """Raised when an action is not permitted for the resolved provider policy."""


class ProviderPolicy(BaseModel):
    """Capability policy for a provider, or a specific model/route under it."""

    provider_id: str
    provider_kind: str = "unknown"  # hosted | local | router | unknown
    model_id: str | None = None
    route_id: str | None = None
    display_name: str = ""
    allowed_roles: list[ProviderRole] = Field(default_factory=list)
    blocked_roles: list[ProviderRole] = Field(default_factory=list)
    outputs_trainable: bool = False
    requires_human_review: bool = True
    local_only: bool = False
    requires_api_key: bool = False
    route_parent: str | None = None
    license_or_terms_note: str = ""
    safety_notes: str = ""
    default_policy_source: str = "builtin"
    user_approved_generation: bool = False
    # A host-inferred ``openai_compatible`` endpoint is unverifiable - it could be a trusted
    # local model OR a proxy fronting a frontier API, and the engine does NOT probe it (a proxy
    # could spoof any probe anyway). Generation approval for it additionally requires this
    # explicit acknowledgment - a HUMAN attestation that it is a trusted local model, not a
    # verification the engine performed - so a frontier proxy can't be silently approved to
    # launder outputs into training data. This flag is the speed-bump by design: it converts an
    # unverifiable identity into a deliberate, on-the-record user decision.
    acknowledge_untrusted_endpoint: bool = False

    def can_generate_trainable(self) -> bool:
        """True only when this policy is explicitly cleared to generate trainable rows."""

        if ProviderRole.TRAINABLE_OUTPUT_GENERATOR in self.blocked_roles:
            return False
        if ProviderRole.TRAINABLE_OUTPUT_GENERATOR not in self.allowed_roles:
            return False
        if not (self.outputs_trainable and self.user_approved_generation):
            return False
        # An unverifiable OpenAI-compatible endpoint needs the extra explicit acknowledgment.
        if self.provider_id == "openai_compatible" and not self.acknowledge_untrusted_endpoint:
            return False
        return True

    def can_evaluate(self) -> bool:
        return (
            ProviderRole.EVALUATOR in self.allowed_roles
            and ProviderRole.EVALUATOR not in self.blocked_roles
        )

    # Serialized so any consumer (desktop, tooling) can show the effective
    # decision without re-implementing the role logic.
    # mypy doesn't model pydantic's @computed_field stacked on @property; the
    # pattern is correct at runtime, so silence the known false positive.
    @computed_field  # type: ignore[prop-decorator]
    @property
    def generation_allowed(self) -> bool:
        return self.can_generate_trainable()

    @computed_field  # type: ignore[prop-decorator]
    @property
    def evaluation_allowed(self) -> bool:
        return self.can_evaluate()


# Typed as dict[str, Any] so it can be splatted into ProviderPolicy(**...) without
# mypy inferring the heterogeneous literal as dict[str, object].
_EVALUATOR_ONLY: dict[str, Any] = {
    "allowed_roles": [ProviderRole.EVALUATOR],
    "blocked_roles": [ProviderRole.TRAINABLE_OUTPUT_GENERATOR],
    "outputs_trainable": False,
}

# Built-in defaults. Trainable generation is off by default everywhere; hosted
# frontier providers are hard-blocked from it, local providers can be approved.
DEFAULT_PROVIDER_POLICIES: dict[str, ProviderPolicy] = {
    "openai": ProviderPolicy(
        provider_id="openai",
        provider_kind="hosted",
        display_name="OpenAI",
        requires_api_key=True,
        license_or_terms_note=(
            "Provider terms restrict using outputs to train competing models; "
            "evaluator-only by default."
        ),
        default_policy_source="builtin",
        **_EVALUATOR_ONLY,
    ),
    "anthropic": ProviderPolicy(
        provider_id="anthropic",
        provider_kind="hosted",
        display_name="Anthropic",
        requires_api_key=True,
        license_or_terms_note=(
            "Provider terms restrict using outputs to train competing models; "
            "evaluator-only by default."
        ),
        default_policy_source="builtin",
        **_EVALUATOR_ONLY,
    ),
    "google": ProviderPolicy(
        provider_id="google",
        provider_kind="hosted",
        display_name="Google Gemini / PaLM",
        requires_api_key=True,
        license_or_terms_note=(
            "Google-hosted Gemini/PaLM output is evaluator-only under CorpusStudio's "
            "fail-closed provenance policy; it can never be authorized as trainable data."
        ),
        default_policy_source="builtin",
        **_EVALUATOR_ONLY,
    ),
    "openrouter": ProviderPolicy(
        provider_id="openrouter",
        provider_kind="router",
        display_name="OpenRouter",
        requires_api_key=True,
        safety_notes="Route-aware: routes to OpenAI/Anthropic/Google inherit their restrictions.",
        default_policy_source="builtin",
        # Base is evaluator-only; a specific approved non-frontier route may
        # upgrade to generation via resolve_policy + overrides.
        **_EVALUATOR_ONLY,
    ),
    "ollama": ProviderPolicy(
        provider_id="ollama",
        provider_kind="local",
        display_name="Ollama (local)",
        local_only=True,
        allowed_roles=[ProviderRole.EVALUATOR, ProviderRole.TRAINABLE_OUTPUT_GENERATOR],
        outputs_trainable=False,  # requires explicit per-model approval
        user_approved_generation=False,
        default_policy_source="builtin",
    ),
    "openai_compatible": ProviderPolicy(
        provider_id="openai_compatible",
        provider_kind="local",
        display_name="Local OpenAI-compatible server",
        local_only=True,
        allowed_roles=[ProviderRole.EVALUATOR, ProviderRole.TRAINABLE_OUTPUT_GENERATOR],
        outputs_trainable=False,  # requires explicit per-model approval
        user_approved_generation=False,
        safety_notes="A base_url can point at a hosted provider; approve generation deliberately.",
        default_policy_source="builtin",
    ),
}

# Hosted frontier vendors whose output may never become training data. They are evaluator-only and
# no override, approval, allowlist or acknowledgment can re-enable trainable generation for them.
FRONTIER_PROVIDER_IDS = frozenset({"openai", "anthropic", "google"})
_FRONTIER_ROUTE_PARENTS = FRONTIER_PROVIDER_IDS

# Left and right token boundaries for the frontier-name matcher: the neighbour must not be a letter
# or digit, so "o1" does not match inside "foo1" and "palm" does not match inside "napalm".
_LEFT = r"(?<![a-z0-9])"
_RIGHT = r"(?![a-z0-9])"

# Model-family names served only by a frontier vendor. Any one of these anywhere in a name is
# decisive. The GPT pattern is version-shaped (gpt-3 to gpt-9, hyphen optional) so open GPT-family
# weights (gpt2, gpt-2, gpt-neo, gpt-neox, gpt-j) and the gpt4all runtime are not matched.
_FRONTIER_MODEL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"claude"), "anthropic"),
    (re.compile(r"anthropic"), "anthropic"),
    (re.compile(r"chatgpt"), "openai"),
    (re.compile(_LEFT + r"gpt[-_. ]?[3-9](?!all)"), "openai"),
    (re.compile(_LEFT + r"gpt[-_. ]?image"), "openai"),
    # The o-series is matched only where a model name starts (the whole string, or after a vendor
    # separator), so open models that end in "-o1" (Marco-o1, Skywork-o1) are not quarantined.
    (re.compile(r"(?:^|[/:\s])o[1-9]" + _RIGHT), "openai"),
    (re.compile(_LEFT + r"(?:davinci|babbage)(?![a-z])"), "openai"),
    (re.compile(_LEFT + r"(?:text|code)-(?:curie|ada|cushman)" + _RIGHT), "openai"),
    (re.compile(_LEFT + r"codex-mini"), "openai"),
    (re.compile(_LEFT + r"computer-use-preview"), "openai"),
    (re.compile(_LEFT + r"dall-?e" + _RIGHT), "openai"),
    (re.compile(_LEFT + r"learnlm"), "google"),
    (re.compile(r"gemini"), "google"),
    (re.compile(_LEFT + r"palm(?![a-z])"), "google"),
    (re.compile(_LEFT + r"bard" + _RIGHT), "google"),
    (re.compile(_LEFT + r"(?:text|chat|code|codechat)-(?:bison|unicorn|gecko)"), "google"),
)

# Vendor names. A bare vendor (or a vendor plus an unrecognized model) is frontier, but OpenAI and
# Google also publish open weights under their own names (gpt-oss, gpt2, Gemma, T5, BERT), so a
# vendor match is dropped when the same name carries one of that vendor's open-weight families.
# "openai_compatible" (a local server protocol) and "openai-community" (the Hugging Face org for
# GPT-2 weights) are not the vendor. Anthropic publishes no open weights, so it is a model pattern.
_FRONTIER_VENDOR_PATTERNS: tuple[tuple[re.Pattern[str], str, re.Pattern[str]], ...] = (
    (
        re.compile(_LEFT + r"(?:azure)?openai(?![-_ ]?(?:compat|community))"),
        "openai",
        re.compile(r"gpt-?oss|" + _LEFT + r"gpt-?2(?![0-9])|whisper|" + _LEFT + r"clip" + _RIGHT),
    ),
    (
        re.compile(_LEFT + r"google(?:ai|[-_ ]?genai)?" + _RIGHT),
        "google",
        re.compile(
            r"gemma|flan|bert|pegasus|electra|siglip|bigbird|"
            + _LEFT
            + r"(?:mt|byt|long|umt)?t5(?![0-9])|"
            + _LEFT
            + r"ul2"
            + _RIGHT
            + "|"
            + _LEFT
            + r"vit"
            + _RIGHT
        ),
    ),
)


# Common Cyrillic and Greek letters that look like the Latin letters in frontier names. Folding them
# keeps a lookalike spelling (a Cyrillic "c" in "claude") from slipping past the matcher.
_LOOKALIKES = str.maketrans(
    {
        "\u0430": "a", "\u0441": "c", "\u0435": "e", "\u043e": "o", "\u0440": "p",
        "\u0445": "x", "\u0443": "y", "\u0456": "i", "\u04cf": "l", "\u0501": "d",
        "\u0261": "g", "\u03bf": "o", "\u03b1": "a", "\u03c1": "p", "\u03b5": "e",
    }
)


def _normalize_identity(name: object) -> str:
    """Fold a declared identity for matching: NFKC, case-fold, drop invisible format characters
    (zero-width spaces, soft hyphens), map every dash character to "-" and fold lookalike letters."""

    text = unicodedata.normalize("NFKC", str(name)).casefold()
    folded = []
    for char in text:
        category = unicodedata.category(char)
        if category == "Cf":
            continue
        if category == "Pd":
            folded.append("-")
            continue
        folded.append(char)
    return "".join(folded).translate(_LOOKALIKES).strip()


def frontier_provider_for_name(name: str | None) -> str | None:
    """Return "anthropic", "openai" or "google" when ``name`` names a frontier model, else None.

    ``name`` may be any identity string: a bare model id (``claude-opus-4-8``, ``GPT4o``), a routed
    or proxied tag (``openai_compatible/claude-3-opus``, ``litellm/claude``), a cloud form
    (``us.anthropic.claude-sonnet-4``, ``bedrock/anthropic.claude``, ``models/gemini-2.5``,
    ``vertex_ai/gemini``) or a provider id. The match is case-insensitive (after NFKC folding) and
    looks anywhere in the string with token boundaries. Open-weight names (gpt2, gpt-neo, gpt-j,
    gemma, olmo, llama, qwen, mistral, phi) return None.

    This is the single source of truth for frontier names: generation policy, the training-time
    trace recheck and the dataset provenance gate all call it. It reads a declared name only and
    cannot tell where text actually came from.
    """

    if name is None:
        return None
    normalized = _normalize_identity(name)
    if not normalized:
        return None
    for pattern, provider in _FRONTIER_MODEL_PATTERNS:
        if pattern.search(normalized):
            return provider
    for pattern, provider, open_weights in _FRONTIER_VENDOR_PATTERNS:
        if pattern.search(normalized) and not open_weights.search(normalized):
            return provider
    return None


def route_parent(route_id: str) -> str:
    """OpenRouter route ids look like 'openai/gpt-4o' - the parent is the prefix."""

    return route_id.split("/", 1)[0].strip().lower()


def infer_provider_id(backend: str | None, base_url: str | None) -> str:
    """Best-effort provider identity from the transport backend and base URL.

    Heuristic: a base_url host of api.openai.com / api.anthropic.com /
    openrouter.ai maps to that provider; otherwise an OpenAI-compatible backend
    is treated as a local server. Documented as a heuristic - set an explicit
    provider_id when it matters.

    Trust boundary (honest scope): identity is inferred from the URL HOSTNAME only -
    it is not a probe and does not verify what actually answers at ``base_url``. A
    reverse proxy on a benign-looking host can front any frontier API, and this cannot
    tell. That is exactly why generation for a host-inferred ``openai_compatible``
    endpoint additionally requires ``acknowledge_untrusted_endpoint`` (a human vouch,
    see ProviderPolicy): the classification narrows the risk, the acknowledgment - not
    this function - is what authorizes trainable generation.
    """

    normalized = (backend or "").replace("_", "-").lower()
    if normalized == "ollama":
        return "ollama"

    # Match the exact hostname, not a substring of the whole URL, so a path or
    # query containing 'openai'/'openrouter' cannot misclassify a local server
    # (and 'api.openai.com.evil.example' is not treated as OpenAI).
    host = ""
    if base_url:
        parsed = urlsplit(base_url if "://" in base_url else f"//{base_url}")
        host = (parsed.hostname or "").lower()

    if host == "openrouter.ai" or host.endswith(".openrouter.ai"):
        return "openrouter"
    if host == "openai.com" or host.endswith(".openai.com"):
        return "openai"
    if host == "anthropic.com" or host.endswith(".anthropic.com"):
        return "anthropic"
    return "openai_compatible"


def _fallback_policy(provider_id: str) -> ProviderPolicy:
    """Unknown providers default to the safest posture: evaluator-only."""

    return ProviderPolicy(
        provider_id=provider_id,
        provider_kind="unknown",
        display_name=provider_id,
        default_policy_source="fallback",
        **_EVALUATOR_ONLY,
    )


# User overrides (from an editable JSON file) may only touch these fields. Role
# and blocking fields are NOT overridable, so an override can never re-enable a
# hard-blocked frontier provider.
_OVERRIDE_ALLOWED_KEYS = frozenset(
    {
        "outputs_trainable",
        "user_approved_generation",
        "acknowledge_untrusted_endpoint",
        "license_or_terms_note",
        "safety_notes",
        "display_name",
        "requires_api_key",
    }
)


def _is_frontier(
    provider_id: str, route_id: str | None, model_id: str | None = None
) -> bool:
    """Whether generation must be hard-blocked regardless of overrides/approval.

    A frontier model name in the provider id, the model id or the route id is decisive whatever
    the provider id says, so a local ``openai_compatible`` or ``ollama`` endpoint that reports
    ``claude-...`` is blocked even when the user acknowledged it as a trusted local endpoint.
    """

    provider_id = provider_id.strip().lower()
    if provider_id in _FRONTIER_ROUTE_PARENTS:
        return True
    if any(
        frontier_provider_for_name(value) is not None
        for value in (provider_id, model_id, route_id)
    ):
        return True
    if provider_id == "openrouter" and route_id:
        # A bare (slash-less) route id can't be vetted, so treat it as frontier
        # and deny generation; a fully-qualified route inherits its vendor.
        if "/" not in route_id:
            return True
        return route_parent(route_id) in _FRONTIER_ROUTE_PARENTS
    return False


def is_frontier_generation_source(
    provider_id: str, route_id: str | None = None, model_id: str | None = None
) -> bool:
    """Public fail-closed classifier used again when trace data reaches training.

    Provider-policy snapshots are provenance, not authority. Admission code must reapply this
    non-overridable built-in rule instead of trusting a self-contained snapshot to authorize a
    frontier provider, OpenRouter route or frontier-named model (requested or backend-reported).
    """

    return _is_frontier(provider_id, route_id, model_id)


def _apply_frontier_block(policy: ProviderPolicy) -> ProviderPolicy:
    return policy.model_copy(
        update={
            "allowed_roles": [ProviderRole.EVALUATOR],
            "blocked_roles": [ProviderRole.TRAINABLE_OUTPUT_GENERATOR],
            "outputs_trainable": False,
        }
    )


def resolve_policy(
    provider_id: str,
    model_id: str | None = None,
    route_id: str | None = None,
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> ProviderPolicy:
    """Resolve the effective policy for a provider/model/route.

    Applies OpenRouter route inheritance, then any user overrides (restricted to
    a safe key allowlist), then re-asserts the frontier block last so no override,
    route-id spelling or local endpoint serving a frontier-named model can grant
    generation to a frontier provider, route or model.
    """

    provider_id = provider_id.strip().lower()
    if not provider_id:
        raise ValueError("provider_id cannot be blank")
    base = DEFAULT_PROVIDER_POLICIES.get(provider_id) or _fallback_policy(provider_id)
    policy = base.model_copy(update={"model_id": model_id, "route_id": route_id})
    frontier = _is_frontier(provider_id, route_id, model_id)

    if provider_id == "openrouter" and route_id:
        policy = policy.model_copy(update={"route_parent": route_parent(route_id)})
        if not frontier:
            # Fully-qualified non-frontier route: generation is *possible* but
            # still requires explicit approval.
            policy = policy.model_copy(
                update={
                    "allowed_roles": [
                        ProviderRole.EVALUATOR,
                        ProviderRole.TRAINABLE_OUTPUT_GENERATOR,
                    ],
                    "blocked_roles": [],
                }
            )

    if overrides:
        for key in _override_keys(provider_id, model_id, route_id):
            override = overrides.get(key)
            if override:
                safe = {k: v for k, v in override.items() if k in _OVERRIDE_ALLOWED_KEYS}
                policy = policy.model_copy(
                    update={**safe, "default_policy_source": "user_override"}
                )
                break

    if frontier:
        policy = _apply_frontier_block(policy)

    return policy


def most_specific_override_key(
    provider_id: str, model_id: str | None = None, route_id: str | None = None
) -> str:
    """The single most-specific override key for a provider/model/route."""

    provider_id = provider_id.strip().lower()
    if not provider_id:
        raise ValueError("provider_id cannot be blank")
    if route_id:
        return f"{provider_id}/route:{route_id}"
    if model_id:
        return f"{provider_id}/model:{model_id}"
    return provider_id


def _override_keys(
    provider_id: str, model_id: str | None, route_id: str | None
) -> list[str]:
    """Override lookup keys, most specific first."""

    keys: list[str] = []
    if route_id:
        keys.append(f"{provider_id}/route:{route_id}")
    if model_id:
        keys.append(f"{provider_id}/model:{model_id}")
    keys.append(provider_id)
    return keys


def is_trainable_action(action: str) -> bool:
    return action in TRAINABLE_ACTIONS


def authorize_evaluation(policy: ProviderPolicy) -> None:
    """Raise if the policy may not act as an evaluator/judge (non-trainable).

    Judging (e.g. arena response ranking) is an evaluator activity, so
    evaluator-only providers like OpenAI/Anthropic are permitted.
    """

    if not policy.can_evaluate():
        raise ProviderPolicyError(
            f"{policy.provider_id} is not permitted to evaluate/judge."
        )


def _policy_label(policy: ProviderPolicy) -> str:
    label = policy.provider_id
    if policy.route_id:
        label += f" route '{policy.route_id}'"
    elif policy.model_id:
        label += f" model '{policy.model_id}'"
    return label


def authorize_action(policy: ProviderPolicy | None, action: str) -> None:
    """Raise ``ProviderPolicyError`` if ``action`` is not permitted for ``policy``.

    Trainable-generating actions require a generation-approved policy; all other
    (evaluator/critic) actions require the evaluator role.

    A trainable action with **no policy** FAILS CLOSED: a missing policy is an
    unverified provider, and trainable data must never be generated without an
    explicitly approved one. Evaluator actions with no policy are permitted - they
    create no trainable data, and the CLI always resolves a policy in practice.
    """

    # Default-deny: an action that is neither a known trainable nor a known
    # evaluator action must not fall through to the permissive evaluator path.
    if action not in TRAINABLE_ACTIONS and action not in EVALUATOR_ACTIONS:
        who = _policy_label(policy) if policy is not None else "the provider"
        raise ProviderPolicyError(
            f"{who} was asked to run unrecognized action '{action}'; "
            "only explicitly categorized trainable/evaluator actions are permitted."
        )

    if is_trainable_action(action):
        if policy is None:
            raise ProviderPolicyError(
                f"Trainable-generating action '{action}' requires an explicit, "
                "generation-approved provider policy, but none was resolved (fail-closed). "
                "Trainable candidates still require human review before they can be saved."
            )
        if not policy.can_generate_trainable():
            label = _policy_label(policy)
            if ProviderRole.TRAINABLE_OUTPUT_GENERATOR in policy.blocked_roles:
                reason = "this provider is evaluator-only by default and is blocked from trainable generation"
            elif (
                policy.provider_id == "openai_compatible"
                and policy.outputs_trainable
                and policy.user_approved_generation
                and not policy.acknowledge_untrusted_endpoint
            ):
                reason = (
                    "this is a host-inferred OpenAI-compatible endpoint, which could be a "
                    "trusted local model OR a proxy fronting a frontier API; set "
                    "'acknowledge_untrusted_endpoint: true' in the override to vouch it is a "
                    "trusted local model before generating trainable rows"
                )
            else:
                reason = (
                    "this model is not generation-approved; approve it explicitly "
                    "(outputs_trainable + user_approved_generation) before generating trainable rows"
                )
            raise ProviderPolicyError(
                f"{label} may not run trainable-generating action '{action}': {reason}. "
                "Trainable candidates still require human review before they can be saved."
            )
    elif policy is not None and not policy.can_evaluate():
        raise ProviderPolicyError(
            f"{_policy_label(policy)} may not run evaluator action '{action}': "
            "the evaluator role is not allowed."
        )
