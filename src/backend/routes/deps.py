"""FastAPI dependencies shared by the routes: per-request user stores, services and access checks.

- Each store is built per request from the request identity's user (`backend.identity`)
- `owned_thread` guards every agent-thread route: host access (403), then ownership via `lib.thread_owners` (404)
- `changes_thread` guards every route that changes a thread or its workspace (contract own-threads): in a preview a
  foreign thread, one the preview did not create, answers 409 before any effect. genai-host refuses too, but only once
  the route has already reached the real factory workspace. A new changing route must list it
"""

from collections.abc import Callable
from dataclasses import replace
from functools import partial
import hashlib
import logging
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import Depends, HTTPException
from psycopg_pool import ConnectionPool
from pydantic import TypeAdapter

from backend.http_plumbing import http_errors
from backend.identity import RequestIdentity, get_request_identity, host_access_only
from config import own_threads_file
from lib import document_service, pi_models
from lib.agent_sandbox_adapter import AgentSandboxRunnerAdapter, SandboxRunner
from lib.architecture_workspace import ArchitectureStore
from lib.asset_store import AssetStore
from lib.canvas_store import CanvasMutationStore
from lib.changes import UserScope
from lib.chat_cleanup import ChatCleanup
from lib.chat_store import ChatStore
from lib.data_store import DataStore
from lib.disk_files import DiskFiles
from lib.document_service import Relocate
from lib.file_roots import FileRoots
from lib.file_roots_repository import PostgresFileRootRepository
from lib.model_provider_store import ModelProviderStore
from lib.postgres_data_store import PostgresDataStore
from lib.postgres_pool import get_postgres_pool
from lib.project_rename import PostgresKeyRelocator, PostgresProjectRenamer
from lib.project_store import ProjectStore
from lib.prompt_store import PromptStore, seed_prompts
from lib.references import References
from lib.sandbox_service import SandboxRuntimeState, SandboxService
from lib.share_links import ShareLinks
from lib.thread_configs import ThreadConfigs
from lib.thread_imports import ThreadImports
from lib.thread_owners import ThreadNotOwned, ThreadOwners
from lib.thread_secrets import ThreadSecrets
from lib.thread_tool_status import ThreadToolStatus
from lib.thread_ui_parts import ThreadUiParts
from lib.user_settings import UserSettingsStore

log = logging.getLogger(__name__)

ExtractionPublisher = Callable[[str, str, str], None]

# The same text as genai-host's refusal.
FOREIGN_THREAD = (
    "This thread belongs to the running app: a preview can read it but not change it. Start a new thread to try something."
)
_OWN_THREAD_IDS = TypeAdapter(list[str])


def get_pool() -> ConnectionPool:
    """The backend's Postgres pool, for libraries that take it per call (`lib.thread_workspaces`)."""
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


def is_foreign_thread(thread_id: str) -> bool:
    """Whether this process is a preview that did not create the thread; an unreadable list makes every thread foreign."""
    own_threads = own_threads_file()
    if own_threads is None:
        return False
    try:
        return thread_id not in _OWN_THREAD_IDS.validate_json(own_threads.read_bytes())
    except FileNotFoundError:
        return True
    except (OSError, ValueError):
        log.exception("The own-threads file %s is unreadable: refusing changes to thread %s", own_threads, thread_id)
        return True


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
