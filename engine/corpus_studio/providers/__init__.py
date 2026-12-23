"""Provider role/capability policy, enforced in the engine.

Providers/models/routes carry roles (evaluator vs trainable-output generator).
OpenAI, Anthropic and Google are evaluator-only, and no override can change that;
local providers (Ollama, local OpenAI-compatible servers) may generate trainable
output only when a user explicitly approves the specific model, and never when the
requested or reported model name is a frontier model; OpenRouter is route-aware and
inherits the restriction of the route's upstream provider.
"""

from corpus_studio.providers.policy import (
    DEFAULT_PROVIDER_POLICIES,
    EVALUATOR_ACTIONS,
    FRONTIER_PROVIDER_IDS,
    TRAINABLE_ACTIONS,
    ProviderPolicy,
    ProviderPolicyError,
    ProviderRole,
    authorize_action,
    authorize_evaluation,
    frontier_provider_for_name,
    infer_provider_id,
    is_frontier_generation_source,
    is_trainable_action,
    resolve_policy,
)

__all__ = [
    "DEFAULT_PROVIDER_POLICIES",
    "EVALUATOR_ACTIONS",
    "FRONTIER_PROVIDER_IDS",
    "TRAINABLE_ACTIONS",
    "ProviderPolicy",
    "ProviderPolicyError",
    "ProviderRole",
    "authorize_action",
    "authorize_evaluation",
    "frontier_provider_for_name",
    "infer_provider_id",
    "is_frontier_generation_source",
    "is_trainable_action",
    "resolve_policy",
]
