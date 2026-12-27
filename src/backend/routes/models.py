"""Model catalog, model settings, provider usage, Claude account and prompt routes.

- Every JSON route declares a response model mirroring `lib/domain/types.ts`, so the OpenAPI schema types it
- The models never change the answer: optional keys the libs leave out stay out (`response_model_exclude_unset`)
- Works with `lib.model_access.model_provider_store`, `lib.model_access.pi_models`, `lib.model_access.provider_usage`
  and `lib.model_access.prompt_store`, which own the shapes
"""

import asyncio
from contextlib import AbstractContextManager
import re
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path
from pydantic import BaseModel, Field, SecretStr

from backend.http_plumbing import UnquotedRoute, http_errors
from backend.identity import get_request_identity, host_access_only
from lib.foundation.upstream import UpstreamRequestFailed, UpstreamUnavailable
from lib.machine_sync import claude_accounts, claude_api_keys
from lib.machine_sync.claude_accounts import AccountRefused, AccountUnknown, ClaudeAccounts, ProfileUnavailable
from lib.machine_sync.login_sync import LoginsUnreadable
from lib.model_access import genai_host, ollama_models, pi_models, reasoning_levels
from lib.model_access.model_provider_store import ModelProviderStore, providers_for_ui
from lib.model_access.prompt_store import PromptNameConflict, PromptStore
from lib.model_access.provider_usage import UsageUnavailable, forget_report, provider_usage, redeem_reset
from lib.storage.postgres_pool import get_postgres_pool

from .deps import get_model_provider_store, get_prompt_store

# The catalogue and usage routes take no user store, so the login is demanded here.
router = APIRouter(prefix="/api", tags=["models"], dependencies=[Depends(get_request_identity)], route_class=UnquotedRoute)

_ACCOUNTS_ACCESS = host_access_only("managing Claude accounts")

Models = Annotated[ModelProviderStore, Depends(get_model_provider_store)]
Prompts = Annotated[PromptStore, Depends(get_prompt_store)]

# Restrict slugs to a flat filename. Blocks path traversal (../, %2F) at the boundary.
Slug = Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]+$")]


# Store calls block on Postgres, so they run in a worker thread (or the handler is sync, run in FastAPI's threadpool):
# a blocking call on the event loop would stall every concurrent request, SSE streams included.
async def _models_payload(
    store: ModelProviderStore,
    *,
    providers: dict | None = None,
    defaults: dict | None = None,
    tab_order: list[str] | None = None,
) -> dict:
    """The models catalog, where a part the caller just saved replaces re-reading it from the store."""

    def stored() -> tuple[dict, dict, list[str]]:
        return (
            store.load() if providers is None else providers,
            store.load_defaults() if defaults is None else defaults,
            store.load_tab_order() if tab_order is None else tab_order,
        )

    def ollama() -> tuple[list[str], dict[str, list[str]] | None]:
        """Installed Ollama chat models as selectors, synced into Pi first so the gateway lists a new pull, then its models."""
        return [f"ollama/{tag}" for tag in ollama_models.sync_pi_provider()], pi_models.served_ladders()

    # Ollama's API runs alongside the store reads instead of after them.
    (installed, served), (all_providers, all_defaults, all_tab_order) = await asyncio.gather(
        asyncio.to_thread(ollama), asyncio.to_thread(stored)
    )

    visible = providers_for_ui(all_providers)
    catalog = [f"{provider['provider_id']}/{model}" for provider in visible.values() for model in provider["models"]]
    selectors = installed + catalog
    return {
        "ollama": installed,
        "providers": [{"label": label, **provider} for label, provider in visible.items()],
        # Catalog models the gateway does not list (D16), empty while the gateway is unreachable and nothing is known.
        "unavailable": [] if served is None else [s for s in selectors if pi_models.gateway_model_id(s) not in served],
        "defaults": all_defaults,
        "tab_order": all_tab_order,
    }


class OrderBody(BaseModel):
    order: list[str]


class ProviderDefinition(BaseModel):
    provider_id: str
    models: list[str]
    # Marks where the models came from (`pi_models.SOURCE`, the gateway row). Absent for hand-entered
    # providers. The store drops the key rather than persisting a null.
    source: str | None = None


class ProviderCatalog(BaseModel):
    providers: dict[str, ProviderDefinition]


class ModelDefaults(BaseModel):
    small_model: str
    vision_model: str


class ModelProvider(ProviderDefinition):
    """A catalog provider under its display label."""

    label: str


class ModelsResponse(BaseModel):
    ollama: list[str]
    providers: list[ModelProvider]
    unavailable: list[str]
    defaults: ModelDefaults
    tab_order: list[str]


class ProviderUsageWindow(BaseModel):
    id: str
    percent: float
    resets_in_minutes: int | None


class ProviderUsageReset(BaseModel):
    id: str
    kind: Literal["5h", "weekly", "model", "full"]
    count: int
    ends_at: str | None


class ProviderUsageReport(BaseModel):
    provider: str
    account: str | None
    no_limits: bool
    unavailable: bool | None = None
    windows: list[ProviderUsageWindow]
    resets: list[ProviderUsageReset] | None = None


class ProviderUsage(BaseModel):
    generated_at: str | None
    reports: list[ProviderUsageReport]


class ClaudeAccountChoice(BaseModel):
    account: str = Field(min_length=1)


class ClaudeApiKey(ClaudeAccountChoice):
    key: SecretStr = Field(description="An Anthropic API key, `sk-ant-api...`")
    monthly_usd: float = Field(gt=0, le=100_000)
    renewal_day: int = Field(ge=1, le=31)


class UsageResetRequest(BaseModel):
    account: str = Field(min_length=1)
    grant_id: str = Field(pattern=r"^[a-z0-9_-]{1,40}$")
    request_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")


class UsageResetResult(BaseModel):
    result: str


class ReasoningLevels(BaseModel):
    levels: list[str]


class PiModel(BaseModel):
    id: str
    name: str
    vision: bool
    context_window: int | None
    thinking_levels: list[str]


class PiProvider(BaseModel):
    id: str
    label: str
    models: list[PiModel]


class PiCatalog(BaseModel):
    installed: bool
    online: bool
    gateway: str
    provider_id: str
    providers: list[PiProvider]
    error: str | None


class PromptsResponse(BaseModel):
    prompts: dict[str, str]


class PromptMeta(BaseModel):
    slug: str
    name: str
    includes: list[str]


class PromptSource(BaseModel):
    slug: str
    content: str


class PromptOrderSaved(BaseModel):
    ok: bool


class SavedPrompt(BaseModel):
    slug: str
    name: str


class PromptDeleted(BaseModel):
    deleted: bool


# A hand-entered provider has no `source` key: unset fields stay out of the answer instead of turning into nulls.
@router.get("/models", response_model=ModelsResponse, response_model_exclude_unset=True)
async def get_models(store: Models) -> dict:
    return await _models_payload(store)


@router.get("/preview-models", response_model=genai_host.PreviewModels | None)
async def get_preview_models() -> genai_host.PreviewModels | None:
    """What a preview's model calls run on whatever model they name, null outside a preview."""
    return await genai_host.preview_models()


class PickedModel(BaseModel):
    model: str


@router.post("/preview-models", response_model=genai_host.PreviewModels)
async def pick_preview_model(body: PickedModel) -> genai_host.PreviewModels:
    """Let the preview run the selector the user just picked in a model menu. Requests, chats and roles naming it do not count."""
    return await genai_host.pick_preview_model(pi_models.gateway_model_id(body.model))


# The libs never set `unavailable`; it stays out of the answer like `source` above.
@router.get("/provider-usage", response_model=ProviderUsage, response_model_exclude_unset=True)
async def get_provider_usage(refresh: bool = False) -> dict:
    """Subscription rate-limit usage of Pi's login; `refresh` bypasses genai-host's 60 s cache."""
    with http_errors((UsageUnavailable, 502, None)):
        return await asyncio.to_thread(provider_usage, refresh)


def _account_errors() -> AbstractContextManager[None]:
    return http_errors(
        (AccountUnknown, 404, None),
        (AccountRefused, 409, None),
        (LoginsUnreadable, 503, None),
        (UpstreamUnavailable, 503, None),
        ((ProfileUnavailable, UpstreamRequestFailed), 502, None),
    )


# Sync handlers: `lib.machine_sync.claude_accounts` blocks and needs FastAPI's threadpool.
@router.get("/claude-accounts", dependencies=[_ACCOUNTS_ACCESS])
def get_claude_accounts() -> ClaudeAccounts:
    """The Claude subscriptions Pi can use: the one it uses now and the others."""
    with _account_errors():
        return claude_accounts.accounts(get_postgres_pool())


@router.post("/claude-accounts/switch", status_code=204, dependencies=[_ACCOUNTS_ACCESS])
def switch_claude_account(body: ClaudeAccountChoice) -> None:
    """Have Pi use another subscription, on every host and in running threads too."""
    with _account_errors():
        claude_accounts.switch(get_postgres_pool(), body.account)
    forget_report("anthropic")


@router.post("/provider-usage/reset", dependencies=[_ACCOUNTS_ACCESS])
def reset_provider_usage(body: UsageResetRequest) -> UsageResetResult:
    """Spend a banked rate-limit reset of the Claude account Pi uses, which must still be `account`."""
    with (
        _account_errors(),
        http_errors((UsageUnavailable, 502, None)),
        claude_accounts.while_active(get_postgres_pool(), body.account),
    ):
        try:
            result = redeem_reset(body.grant_id, body.request_id)
        finally:
            forget_report("anthropic")  # a failed redemption may still have spent the reset
    return UsageResetResult(result=result)


@router.post("/claude-accounts/remove", status_code=204, dependencies=[_ACCOUNTS_ACCESS])
def remove_claude_account(body: ClaudeAccountChoice) -> None:
    """Forget a subscription Pi does not use now."""
    with _account_errors():
        claude_accounts.remove(get_postgres_pool(), body.account)


@router.get("/claude-api-keys", dependencies=[_ACCOUNTS_ACCESS])
def get_claude_api_keys() -> list[claude_api_keys.ApiCredit]:
    """The accounts with an API key and an estimate of the credit each has left. Never the keys."""
    return claude_api_keys.credits_of(get_postgres_pool())


@router.post("/claude-api-keys", status_code=204, dependencies=[_ACCOUNTS_ACCESS])
def save_claude_api_key(body: ClaudeApiKey) -> None:
    """Store an account's API key, whose credits are used once every subscription is used up."""
    if re.fullmatch(claude_api_keys.KEY_PATTERN, body.key.get_secret_value()) is None:
        raise HTTPException(status_code=422, detail="This is no Anthropic API key: they start with sk-ant-api")
    claude_api_keys.save_key(get_postgres_pool(), body.account, body.key, body.monthly_usd, body.renewal_day)


@router.post("/claude-api-keys/remove", status_code=204, dependencies=[_ACCOUNTS_ACCESS])
def remove_claude_api_key(body: ClaudeAccountChoice) -> None:
    with http_errors((claude_api_keys.KeyUnknown, 404, None)):
        claude_api_keys.remove_key(get_postgres_pool(), body.account)


@router.get("/models/reasoning-levels", response_model=ReasoningLevels)
async def get_reasoning_levels(model: str) -> dict:
    """Ordered `reasoning_effort` levels `model` accepts per the gateway, empty when it can't reason or isn't listed."""
    return {"levels": await asyncio.to_thread(reasoning_levels.levels, model)}


@router.put("/models/providers", response_model=ModelsResponse, response_model_exclude_unset=True)
async def save_model_providers(
    body: ProviderCatalog, store: Models
) -> dict:
    with http_errors((ValueError, 422, None)):
        providers = await asyncio.to_thread(store.save, {label: provider.model_dump() for label, provider in body.providers.items()})
    return await _models_payload(store, providers=providers)


@router.put("/models/defaults", response_model=ModelsResponse, response_model_exclude_unset=True)
async def save_model_defaults(body: ModelDefaults, store: Models) -> dict:
    with http_errors((ValueError, 422, None)):
        defaults = await asyncio.to_thread(store.save_defaults, body.model_dump())
    return await _models_payload(store, defaults=defaults)


@router.put("/models/tab-order", response_model=ModelsResponse, response_model_exclude_unset=True)
async def save_model_tab_order(body: OrderBody, store: Models) -> dict:
    with http_errors((ValueError, 422, None)):
        tab_order = await asyncio.to_thread(store.save_tab_order, body.order)
    return await _models_payload(store, tab_order=tab_order)


@router.get("/models/pi", response_model=PiCatalog)
async def get_pi_models(refresh: bool = False) -> dict:
    """Providers genai-host's gateway serves, and their models.

    Reachability is part of the payload, never an HTTP error: genai-host can be
    stopped, and the settings panel renders that instead of failing to load.
    """
    return await asyncio.to_thread(pi_models.catalog, refresh=refresh)


@router.get("/prompts", response_model=PromptsResponse)
def get_prompts(store: Prompts) -> dict[str, dict[str, str]]:
    return {"prompts": store.prompt_map()}


@router.get("/prompts/list", response_model=list[PromptMeta])
def list_prompts(store: Prompts) -> list[dict]:
    return store.list_prompts()


@router.get("/prompts/blocks")
def list_blocks(store: Prompts) -> dict[str, str]:
    return store.blocks()


@router.get("/prompts/{slug}", response_model=PromptSource)
def get_prompt(slug: Slug, store: Prompts) -> dict[str, str]:
    raw = store.get_raw(slug)
    if raw is None:
        raise HTTPException(status_code=404, detail="Prompt not found")
    return {"slug": slug, "content": raw}


@router.put("/prompt-order", response_model=PromptOrderSaved)
def set_prompt_order(body: OrderBody, store: Prompts) -> dict[str, bool]:
    store.set_order(body.order)
    return {"ok": True}


class PromptSave(BaseModel):
    """A prompt's text. With `create` the prompt is new, so a taken slug is refused instead of overwritten."""

    content: str
    create: bool = False


@router.put("/prompts/{slug}", response_model=SavedPrompt)
def save_prompt(slug: Slug, body: PromptSave, store: Prompts) -> dict[str, str]:
    with http_errors((PromptNameConflict, 409, None)):
        name = store.create(slug, body.content) if body.create else store.save(slug, body.content)
    return {"slug": slug, "name": name}


@router.delete("/prompts/{slug}", response_model=PromptDeleted)
def delete_prompt(slug: Slug, store: Prompts) -> dict[str, bool]:
    ok = store.delete(slug)
    if not ok:
        raise HTTPException(status_code=404, detail="Prompt not found")
    return {"deleted": True}
