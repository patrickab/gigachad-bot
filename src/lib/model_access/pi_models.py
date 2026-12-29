"""Pi as a model source: chats reach Pi's logins through genai-host's completion gateway.

- Consumes genai-host's OpenAI-compatible gateway (`genai_host.gateway_url()`, bearer `genai_host.token()`): `/v1/models`
  lists Pi's providers (Anthropic subscription and API keys, D13) with each model's `thinking_levels`
- Provides stored-selector -> gateway id translation, the gateway catalog for the settings panel, and each model's
  effort ladder for `reasoning_levels`

A Pi model is an ordinary selector string on every call path, `litellm_proxy/anthropic/claude-opus-4-5`, and every
backend completion goes to the gateway under `gateway_model_id(selector)` (`lib/model_access/completions.py`).
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from lib.foundation.ttl_cache import TtlCache
from lib.foundation.upstream import ContractModel, UpstreamContractError, tls_context, validate_answer
from lib.model_access import genai_host

log = logging.getLogger(__name__)

# The provider prefix of a Pi model in stored selectors (a LiteLLM provider id until P7). Stored selectors carry it, so it
# never changes.
LITELLM_ID = "litellm_proxy"
# Stored selectors keep their historical provider ids, the gateway names these providers differently.
_GATEWAY_PROVIDER_ALIASES = {"gemini": "google"}


def gateway_model_id(selector: str) -> str:
    """The gateway's `<provider>/<id>` of a stored selector: `litellm_proxy/x` -> `x`, `gemini/m` -> `google/m`."""
    if selector.startswith(f"{LITELLM_ID}/"):
        return selector.removeprefix(f"{LITELLM_ID}/")
    provider, separator, model = selector.partition("/")
    if not separator:
        return selector
    return f"{_GATEWAY_PROVIDER_ALIASES.get(provider, provider)}/{model}"


# Every gateway pick shares one provider row, labelled and sourced by these two values.
PROVIDER_LABEL = "Pi"
SOURCE = "pi"

_CATALOG_TTL_SECONDS = 60.0
_REQUEST_TIMEOUT_SECONDS = 3.0

_PROVIDER_LABELS = {"openai": "OpenAI", "openrouter": "OpenRouter", "xai": "xAI", "zai": "Z.AI"}

# A catalog caches its failure too (a stopped genai-host is a normal state), vision and thinking levels only a successful read.
_catalog = TtlCache[dict[str, Any]](_CATALOG_TTL_SECONDS)
_vision = TtlCache[set[str]](_CATALOG_TTL_SECONDS)
_thinking = TtlCache[dict[str, list[str]]](_CATALOG_TTL_SECONDS)


class GatewayUnavailable(RuntimeError):
    """genai-host's gateway does not answer, has no token yet, or sent an unreadable model list."""


class CompletionModel(ContractModel):
    """The fields read of a `/v1/models` row, `CompletionModel` in `packages/completion-bridge/src/contract.ts`."""

    id: str
    owned_by: str
    context_window: int
    input: list[str]
    thinking_levels: list[str]
    """Holds `off` only when thinking can be off, empty when the model cannot reason."""


class _ModelList(ContractModel):
    data: list[CompletionModel]


def provider_label(provider_id: str) -> str:
    known = _PROVIDER_LABELS.get(provider_id)
    return known if known else provider_id.replace("-", " ").replace("_", " ").title()


def served_models() -> list[CompletionModel]:
    """The models the gateway serves, uncached. Raises `GatewayUnavailable`."""
    try:
        response = httpx.get(
            f"{genai_host.gateway_url()}/models",
            headers=genai_host.request_headers(),
            timeout=_REQUEST_TIMEOUT_SECONDS,
            verify=tls_context(),
        )
        response.raise_for_status()
        return validate_answer(_ModelList, response.content, label=genai_host.LABEL, path="/v1/models").data
    except (genai_host.GenaiHostUnavailable, httpx.HTTPError, UpstreamContractError) as exc:
        raise GatewayUnavailable(f"no Pi gateway at {genai_host.gateway_url()} ({exc})") from exc


def group_by_provider(served: list[CompletionModel]) -> list[dict[str, Any]]:
    """Fold the flat gateway model list into its providers."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for model in served:
        grouped.setdefault(model.owned_by, []).append({"id": model.id, "context_window": model.context_window})
    return [
        {"id": provider_id, "label": provider_label(provider_id), "models": sorted(models, key=lambda model: model["id"])}
        for provider_id, models in sorted(grouped.items())
    ]


def _installed() -> bool:
    """True once genai-host has started on this machine (it writes its token on first start)."""
    try:
        genai_host.token()
    except genai_host.GenaiHostUnavailable:
        return False
    return True


def _read_catalog() -> dict[str, Any]:
    result: dict[str, Any] = {
        "installed": _installed(),
        "online": False,
        "gateway": genai_host.gateway_url(),
        "provider_id": LITELLM_ID,
        "providers": [],
    }
    if not result["installed"]:
        return result
    try:
        result["providers"] = group_by_provider(served_models())
        result["online"] = True
    except GatewayUnavailable as exc:
        log.warning("Pi's models are missing: %s", exc)
    return result


def catalog(*, refresh: bool = False) -> dict[str, Any]:
    """Pi's providers and their models, `online: false` instead of a failure while they cannot be read."""
    return _catalog.get(_read_catalog, refresh=refresh)


def sees_images(model_id: str) -> bool:
    """Whether `<provider>/<model>` takes images; False for a model the gateway does not serve now.

    True when the gateway's list cannot be read: Pi leaves images out for a model that takes none, while a wrong False
    would keep them from one that does.
    """
    try:
        return gateway_model_id(model_id) in _vision.get(_vision_models)
    except GatewayUnavailable:
        return True


def _vision_models() -> set[str]:
    return {model.id for model in served_models() if "image" in model.input}


def reset_cache() -> None:
    _catalog.clear()
    _vision.clear()
    _thinking.clear()


def thinking_registry() -> dict[str, list[str]]:
    """`<provider>/<model>` -> its effort ladder, empty for non-reasoning models, uncached. Raises `GatewayUnavailable`."""
    return {model.id: model.thinking_levels for model in served_models()}


def served_ladders() -> dict[str, list[str]] | None:
    """Every model the gateway serves -> its effort ladder, cached, None when the gateway is unreachable."""
    try:
        return _thinking.get(thinking_registry)
    except GatewayUnavailable:
        return None


def thinking_levels(model_id: str) -> list[str] | None:
    """Effort levels the gateway accepts for `<provider>/<model>`, None when it is unreachable or lacks the model."""
    ladders = served_ladders()
    return None if ladders is None else ladders.get(model_id)
