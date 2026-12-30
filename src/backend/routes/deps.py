"""FastAPI dependencies shared by the routes: the requesting user's stores, services and access checks."""

from collections.abc import Callable
from dataclasses import replace
from functools import partial
import json
from pathlib import Path, PurePosixPath
from typing import Annotated, Any
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from psycopg_pool import ConnectionPool

from backend.http_plumbing import http_errors
from backend.identity import RequestIdentity, get_request_identity, host_access_only
from lib.assistant.agent_sandbox_adapter import AgentSandboxRunnerAdapter, SandboxRunner
from lib.assistant.chat_cleanup import ChatCleanup
from lib.assistant.sandbox_files import SandboxFiles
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
from lib.model_access.model_provider_store import ModelProviderStore
from lib.model_access.prompt_store import PromptStore, seed_prompts
from lib.storage.asset_store import AssetStore
from lib.storage.changes import UserScope
from lib.storage.data_store import DataStore, InvalidStorageKey, StorageNotFoundError, validate_key
from lib.storage.postgres_data_store import PostgresDataStore
from lib.storage.postgres_pool import get_postgres_pool
from lib.storage.user_settings import UserSettingsStore
from lib.threads.own_threads import is_foreign_thread
from lib.threads.session_log import SessionLogs
from lib.threads.thread_configs import ThreadConfigs
from lib.threads.thread_imports import ThreadImports
from lib.threads.thread_owners import ThreadNotOwned, ThreadOwners
from lib.threads.thread_secrets import ThreadSecrets
from lib.threads.thread_tool_status import ThreadToolStatus
from lib.threads.thread_ui_parts import ThreadUiParts

ExtractionPublisher = Callable[[str, str, str], None]

# File name ending of a saved plot, a Plotly figure as JSON.
PLOT_SUFFIX = ".plot.json"

# genai-host refuses with the same text (`genai-host/src/engine/ownThreads.ts`).
FOREIGN_THREAD = (
    "This thread belongs to the running app: a preview can read it but not change it. Start a new thread to try something."
)


def get_pool() -> ConnectionPool:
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


def get_session_logs() -> SessionLogs:
    return SessionLogs(get_postgres_pool())


Logs = Annotated[SessionLogs, Depends(get_session_logs)]


def get_thread_tool_status() -> ThreadToolStatus:
    return ThreadToolStatus(get_postgres_pool())


ToolStatus = Annotated[ThreadToolStatus, Depends(get_thread_tool_status)]


def get_thread_configs() -> ThreadConfigs:
    return ThreadConfigs(get_postgres_pool())


Configs = Annotated[ThreadConfigs, Depends(get_thread_configs)]


def thread_open_to_previews(
    thread_id: str,
    _host_access: None = host_access_only("agent threads"),
    owners: ThreadOwners = Depends(get_thread_owners),
) -> str:
    """The path's thread id, for the few changing routes a preview may call on a thread it did not create.

    403 without host access, 404 for an unknown or another user's thread.
    """
    with http_errors((ThreadNotOwned, 404, "Thread not found")):
        owners.require(thread_id)
    return thread_id


ThreadOpenToPreviews = Annotated[str, Depends(thread_open_to_previews)]


def owned_thread(request: Request, thread_id: ThreadOpenToPreviews) -> str:
    """The path's thread id; in a preview, anything but a GET answers 409 for a thread the preview did not create.

    403 without host access, 404 for an unknown or another user's thread.
    """
    is_change = request.method != "GET"
    if is_change and is_foreign_thread(thread_id):
        raise HTTPException(status_code=409, detail=FOREIGN_THREAD)
    return thread_id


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


def get_sandbox_runner() -> SandboxRunner:
    global _sandbox_runner
    if _sandbox_runner is None:
        _sandbox_runner = AgentSandboxRunnerAdapter()
    return _sandbox_runner


def get_model_provider_store(docs: DataStore = Depends(get_document_store)) -> ModelProviderStore:
    return ModelProviderStore(docs)


def get_model_defaults(models: ModelProviderStore = Depends(get_model_provider_store)) -> dict[str, str]:
    return models.load_defaults()


def get_sandbox_files(docs: DataStore = Depends(get_document_store), assets: AssetStore = Depends(get_asset_store)) -> SandboxFiles:
    return SandboxFiles(docs, assets)


def get_references(
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
) -> References:
    return References(docs, assets)


def get_chat_cleanup(
    references: References = Depends(get_references),
    sandbox: SandboxFiles = Depends(get_sandbox_files),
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
    """Lists a finished extraction `(slug, pdf path, markdown)` in a project's files."""
    # Written as no device, so the device that queued the extraction refreshes its sidebar too.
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
    """The file at *path*, 403 outside the allowed roots and 404 when none lies there."""
    with http_errors((ValueError, 403, "Unknown file path"), (FileNotFoundError, 404, "File not found")):
        return roots.resolve(path)


def saved_plot(key: str, docs: DataStore, roots: FileRoots) -> tuple[str, dict[str, Any]]:
    """Name and figure of the saved plot *key*, a stored document's key or a file's absolute path.

    400 for another kind of file, 403 outside the allowed roots, 404 when it is gone, 422 when it holds no figure.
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
    return ArchitectureStore.for_project(docs, slug, roots.roots())


_seeded_prompt_users: set[UUID] = set()


def get_prompt_store(
    scope: Annotated[UserScope, Depends(get_user_scope)], docs: Annotated[DataStore, Depends(get_document_store)],
) -> PromptStore:
    if scope.user_id not in _seeded_prompt_users:
        seed_prompts(docs)
        _seeded_prompt_users.add(scope.user_id)
    return PromptStore(docs)
