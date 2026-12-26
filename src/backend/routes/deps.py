"""FastAPI dependencies shared by the routes: per-request user stores, services and access checks.

- Each store is built per request from the request identity's user (`backend.identity`)
- `owned_thread` guards every agent-thread route: host access (403), then ownership via `lib.threads.thread_owners` (404)
- `changes_thread` guards every route that changes a thread or its workspace (contract own-threads): in a preview a
  foreign thread, one the preview did not create, answers 409 before any effect. genai-host refuses too, but only once
  the route has already reached the real factory workspace. A new changing route must list it
"""

from collections.abc import Callable
from dataclasses import replace
from functools import partial
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Annotated, Any
from uuid import UUID

from fastapi import Depends, HTTPException
from psycopg_pool import ConnectionPool

from backend.http_plumbing import http_errors
from backend.identity import RequestIdentity, get_request_identity, host_access_only
from lib.assistant.agent_sandbox_adapter import AgentSandboxRunnerAdapter, SandboxRunner
from lib.assistant.chat_cleanup import ChatCleanup
from lib.assistant.sandbox_service import SandboxRuntimeState, SandboxService
from lib.content import document_service
from lib.content.architecture_workspace import ArchitectureStore
from lib.content.canvas_store import CanvasMutationStore
from lib.content.chat_store import ChatStore
from lib.content.document_service import Relocate
from lib.content.project_rename import PostgresKeyRelocator, PostgresProjectRenamer
from lib.content.project_store import ProjectStore
from lib.content.references import References
from lib.content.share_links import ShareLinks
from lib.host_files.disk_files import DiskFiles
from lib.host_files.file_roots import FileRoots
from lib.host_files.file_roots_repository import PostgresFileRootRepository
from lib.model_access import pi_models
from lib.model_access.model_provider_store import ModelProviderStore
from lib.model_access.prompt_store import PromptStore, seed_prompts
from lib.storage.asset_store import AssetStore
from lib.storage.changes import UserScope
from lib.storage.data_store import DataStore, InvalidStorageKey, StorageNotFoundError, validate_key
from lib.storage.postgres_data_store import PostgresDataStore
from lib.storage.postgres_pool import get_postgres_pool
from lib.storage.user_settings import UserSettingsStore
from lib.threads.own_threads import is_foreign_thread
from lib.threads.thread_configs import ThreadConfigs
from lib.threads.thread_imports import ThreadImports
from lib.threads.thread_owners import ThreadNotOwned, ThreadOwners
from lib.threads.thread_secrets import ThreadSecrets
from lib.threads.thread_tool_status import ThreadToolStatus
from lib.threads.thread_ui_parts import ThreadUiParts

ExtractionPublisher = Callable[[str, str, str], None]

# A saved plot, a Plotly figure as JSON (`VisualActions.tsx`).
PLOT_SUFFIX = ".plot.json"

# The same text as genai-host's refusal.
FOREIGN_THREAD = (
    "This thread belongs to the running app: a preview can read it but not change it. Start a new thread to try something."
)


def get_pool() -> ConnectionPool:
    """The backend's Postgres pool, for libraries that take it per call (`lib.threads.thread_workspaces`)."""
    return get_postgres_pool()


def get_user_scope(identity: RequestIdentity = Depends(get_request_identity)) -> UserScope:
    return UserScope(get_postgres_pool(), identity.user_id, identity.device_id)


def get_thread_owners(identity: RequestIdentity = Depends(get_request_identity)) -> ThreadOwners:
    return ThreadOwners(get_postgres_pool(), identity.user_id)


def get_thread_imports() -> ThreadImports:
    return ThreadImports(get_postgres_pool())


def get_thread_secrets() -> ThreadSecrets:
    return ThreadSecrets(get_postgres_pool())


Secrets = Annotated[ThreadSecrets, Depends(get_thread_secrets)]


def get_thread_ui_parts() -> ThreadUiParts:
    return ThreadUiParts(get_postgres_pool())


UiParts = Annotated[ThreadUiParts, Depends(get_thread_ui_parts)]


def get_thread_tool_status() -> ThreadToolStatus:
    return ThreadToolStatus(get_postgres_pool())


ToolStatus = Annotated[ThreadToolStatus, Depends(get_thread_tool_status)]


def get_thread_configs() -> ThreadConfigs:
    return ThreadConfigs(get_postgres_pool())


Configs = Annotated[ThreadConfigs, Depends(get_thread_configs)]


def owned_thread(
    thread_id: str,
    _host_access: None = host_access_only("agent threads"),
    owners: ThreadOwners = Depends(get_thread_owners),
) -> str:
    """The path's thread id once the request's user owns it; another user's and unknown threads answer the same 404."""
    with http_errors((ThreadNotOwned, 404, "Thread not found")):
        owners.require(thread_id)
    return thread_id


def refuse_foreign_thread(thread_id: Annotated[str, Depends(owned_thread)]) -> None:
    if is_foreign_thread(thread_id):
        raise HTTPException(status_code=409, detail=FOREIGN_THREAD)


changes_thread = Depends(refuse_foreign_thread)


def get_user_settings(identity: RequestIdentity = Depends(get_request_identity)) -> UserSettingsStore:
    return UserSettingsStore(get_postgres_pool(), identity.user_id)


def get_document_store(scope: UserScope = Depends(get_user_scope)) -> DataStore:
    return PostgresDataStore(scope)


def get_asset_store(scope: UserScope = Depends(get_user_scope)) -> AssetStore:
    return AssetStore(scope)


def get_chat_store(docs: DataStore = Depends(get_document_store)) -> ChatStore:
    return ChatStore(data_store=docs)


def get_canvas_store(scope: UserScope = Depends(get_user_scope)) -> CanvasMutationStore:
    return CanvasMutationStore(scope)


def get_share_links(scope: UserScope = Depends(get_user_scope)) -> ShareLinks:
    return ShareLinks(scope)


_sandbox_runner: SandboxRunner | None = None
# Slot locks outlive a request.
_sandbox_runtime = SandboxRuntimeState()


def get_sandbox_runner() -> SandboxRunner:
    global _sandbox_runner
    if _sandbox_runner is None:
        _sandbox_runner = AgentSandboxRunnerAdapter()
    return _sandbox_runner


def get_model_provider_store(docs: DataStore = Depends(get_document_store)) -> ModelProviderStore:
    return ModelProviderStore(docs)


def get_model_defaults(models: ModelProviderStore = Depends(get_model_provider_store)) -> dict[str, str]:
    """The user's model defaults, read once per request (FastAPI caches a dependency within a request)."""
    return models.load_defaults()


def get_sandbox_service(
    identity: RequestIdentity = Depends(get_request_identity),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
    defaults: dict[str, str] = Depends(get_model_defaults),
    settings: UserSettingsStore = Depends(get_user_settings),
) -> SandboxService:
    # Per-user sandbox slot namespace without exposing the user id.
    slot_prefix = hashlib.sha256(str(identity.user_id).encode("utf-8")).hexdigest()[:16]
    return SandboxService(
        data_store=docs,
        asset_store=assets,
        runner=get_sandbox_runner(),
        runtime_state=_sandbox_runtime,
        # The sandbox's Pi reaches the gateway directly, so it runs the selector's gateway id: the user's most recently
        # used model, the small model until the user has used one.
        model=pi_models.gateway_model_id(settings.load().last_model or defaults["small_model"]),
        profile="gigachad",
        slot_prefix=slot_prefix,
    )


def get_references(
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
) -> References:
    return References(docs, assets)


def get_chat_cleanup(
    references: References = Depends(get_references),
    sandbox: SandboxService = Depends(get_sandbox_service),
) -> ChatCleanup:
    return ChatCleanup(references, sandbox)


def get_project_store(
    scope: UserScope = Depends(get_user_scope),
    chats: ChatStore = Depends(get_chat_store),
    identity: RequestIdentity = Depends(get_request_identity),
) -> ProjectStore:
    return ProjectStore(chats, rename=PostgresProjectRenamer(scope, has_host_access=identity.has_host_access).rename)


def get_relocate(scope: UserScope = Depends(get_user_scope)) -> Relocate:
    return PostgresKeyRelocator(scope).relocate


def get_extraction_publisher(scope: UserScope = Depends(get_user_scope)) -> ExtractionPublisher:
    """List a finished extraction `(slug, pdf path, markdown)` in a project's files.

    Written as no device, so the device that queued the extraction refreshes its sidebar too.
    """
    background = replace(scope, device_id=None)
    docs = PostgresDataStore(background)
    store = ProjectStore(ChatStore(data_store=docs), rename=PostgresProjectRenamer(background, has_host_access=False).rename)
    return partial(document_service.add_extraction, store, docs)


def get_file_roots(
    identity: RequestIdentity = Depends(get_request_identity),
    scope: UserScope = Depends(get_user_scope),
) -> FileRoots:
    return FileRoots(repository=PostgresFileRootRepository(scope), host_access=identity.has_host_access)


def resolve_allowed(path: str, roots: FileRoots) -> Path:
    """The live file-root file at *path*, 403 outside the allowed roots and 404 when no file lives there."""
    with http_errors((ValueError, 403, "Unknown file path"), (FileNotFoundError, 404, "File not found")):
        return roots.resolve(path)


def saved_plot(key: str, docs: DataStore, roots: FileRoots) -> tuple[str, dict[str, Any]]:
    """Name and figure of the saved plot *key*, a stored document or a file on disk that a project lists by its absolute path.

    400 for a document that is no plot, 403 for a file outside the allowed roots, 404 for one that is gone.
    """
    if not key.endswith(PLOT_SUFFIX):
        raise HTTPException(status_code=400, detail="Not a saved plot")
    if Path(key).is_absolute():
        content = resolve_allowed(key, roots).read_bytes()
    else:
        with http_errors((InvalidStorageKey, 400, None), (StorageNotFoundError, 404, "This plot no longer exists")):
            content, _ = docs.read_bytes(validate_key(key))
    try:
        figure = json.loads(content)
    except ValueError:
        figure = None
    if not isinstance(figure, dict):
        raise HTTPException(status_code=422, detail="This file holds no plot")
    return PurePosixPath(key).name.removesuffix(PLOT_SUFFIX), figure


def get_disk_files(roots: FileRoots = Depends(get_file_roots), scope: UserScope = Depends(get_user_scope)) -> DiskFiles:
    return DiskFiles(roots, scope)


def get_architecture_store(
    slug: str,
    docs: DataStore = Depends(get_document_store),
    roots: FileRoots = Depends(get_file_roots),
) -> ArchitectureStore:
    """The project's architecture: its linked file mount's ``docs/architecture`` when present, else the database copy."""
    return ArchitectureStore.for_project(docs, slug, roots.roots())


# Users whose prompt collection this process has seeded or found. Seeding never re-runs once the collection exists.
_seeded_prompt_users: set[UUID] = set()


def get_prompt_store(
    scope: Annotated[UserScope, Depends(get_user_scope)], docs: Annotated[DataStore, Depends(get_document_store)],
) -> PromptStore:
    if scope.user_id not in _seeded_prompt_users:
        seed_prompts(docs)
        _seeded_prompt_users.add(scope.user_id)
    return PromptStore(docs)
