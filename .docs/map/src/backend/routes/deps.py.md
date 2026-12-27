# `src/backend/routes/deps.py`

Shared building blocks of the routes: per-user stores and services, and the access checks on threads and files.

Routes declare what they need and get it built here for the user behind the request, so no route has to pass on the identity itself. The guards that keep agent threads private to their owner, and keep a preview copy of the app from changing threads of the real one, live here too.

Consumes:
- Request identity: user id, device id and host access.
- The process-wide Postgres pool.
- `lib.threads.own_threads`, which decides whether a thread is foreign to this preview.

Provides:
- Stores scoped to the requesting user, built anew for each request.
- A guard for agent-thread routes: 403 without host access, then the same 404 for unknown and foreign-owned threads.
- A guard for routes that change a thread: 409 in a preview for a thread the preview did not create.
- File resolution that answers 403 outside the allowed roots and 404 for a missing file.

Invariants:
- A route that changes a thread or its workspace needs the change guard, or its own foreign-thread check as the browser socket and the preview selection have: genai-host refuses too, but only after the route already reached the real factory workspace.
- The refusal text for foreign threads equals genai-host's.

State:
- Process-wide: the sandbox runner, the sandbox slot locks (they outlive a request) and the set of users whose prompts were seeded.

Facts:
- Finished PDF extractions are published as no device, so the device that queued one refreshes its sidebar too.
- Sandbox slots are prefixed with a hash of the user id, which separates users without exposing the id.
- The sandbox runs the user's last used model, the small default model until there is one.
- Default prompts are seeded on a user's first prompt request in this process, unless the user has a prompt collection already.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/lib/assistant/agent_sandbox_adapter.py`](../../lib/assistant/agent_sandbox_adapter.py.md)
- [`src/lib/assistant/chat_cleanup.py`](../../lib/assistant/chat_cleanup.py.md)
- [`src/lib/assistant/sandbox_service.py`](../../lib/assistant/sandbox_service.py.md)
- [`src/lib/content/architecture_workspace.py`](../../lib/content/architecture_workspace.py.md)
- [`src/lib/content/canvas_store.py`](../../lib/content/canvas_store.py.md)
- [`src/lib/content/chat_store.py`](../../lib/content/chat_store.py.md)
- [`src/lib/content/document_service.py`](../../lib/content/document_service.py.md)
- [`src/lib/content/project_rename.py`](../../lib/content/project_rename.py.md)
- [`src/lib/content/project_store.py`](../../lib/content/project_store.py.md)
- [`src/lib/content/references.py`](../../lib/content/references.py.md)
- [`src/lib/content/share_links.py`](../../lib/content/share_links.py.md)
- [`src/lib/host_files/disk_files.py`](../../lib/host_files/disk_files.py.md)
- [`src/lib/host_files/file_roots.py`](../../lib/host_files/file_roots.py.md)
- [`src/lib/host_files/file_roots_repository.py`](../../lib/host_files/file_roots_repository.py.md)
- [`src/lib/model_access/model_provider_store.py`](../../lib/model_access/model_provider_store.py.md)
- [`src/lib/model_access/pi_models.py`](../../lib/model_access/pi_models.py.md)
- [`src/lib/model_access/prompt_store.py`](../../lib/model_access/prompt_store.py.md)
- [`src/lib/storage/asset_store.py`](../../lib/storage/asset_store.py.md)
- [`src/lib/storage/changes.py`](../../lib/storage/changes.py.md)
- [`src/lib/storage/data_store.py`](../../lib/storage/data_store.py.md)
- [`src/lib/storage/postgres_data_store.py`](../../lib/storage/postgres_data_store.py.md)
- [`src/lib/storage/postgres_pool.py`](../../lib/storage/postgres_pool.py.md)
- [`src/lib/storage/user_settings.py`](../../lib/storage/user_settings.py.md)
- [`src/lib/threads/own_threads.py`](../../lib/threads/own_threads.py.md)
- [`src/lib/threads/thread_configs.py`](../../lib/threads/thread_configs.py.md)
- [`src/lib/threads/thread_imports.py`](../../lib/threads/thread_imports.py.md)
- [`src/lib/threads/thread_owners.py`](../../lib/threads/thread_owners.py.md)
- [`src/lib/threads/thread_secrets.py`](../../lib/threads/thread_secrets.py.md)
- [`src/lib/threads/thread_tool_status.py`](../../lib/threads/thread_tool_status.py.md)
- [`src/lib/threads/thread_ui_parts.py`](../../lib/threads/thread_ui_parts.py.md)

## Imported by

- [`src/backend/routes/architecture.py`](architecture.py.md)
- [`src/backend/routes/assets.py`](assets.py.md)
- [`src/backend/routes/canvases.py`](canvases.py.md)
- [`src/backend/routes/chat.py`](chat.py.md)
- [`src/backend/routes/config.py`](config.py.md)
- [`src/backend/routes/documents.py`](documents.py.md)
- [`src/backend/routes/factory.py`](factory.py.md)
- [`src/backend/routes/file_attach.py`](file_attach.py.md)
- [`src/backend/routes/file_git.py`](file_git.py.md)
- [`src/backend/routes/file_roots.py`](file_roots.py.md)
- [`src/backend/routes/file_watch.py`](file_watch.py.md)
- [`src/backend/routes/files.py`](files.py.md)
- [`src/backend/routes/fileviewer.py`](fileviewer.py.md)
- [`src/backend/routes/histories.py`](histories.py.md)
- [`src/backend/routes/jupyter.py`](jupyter.py.md)
- [`src/backend/routes/latex.py`](latex.py.md)
- [`src/backend/routes/models.py`](models.py.md)
- [`src/backend/routes/neovim.py`](neovim.py.md)
- [`src/backend/routes/ocr.py`](ocr.py.md)
- [`src/backend/routes/pi.py`](pi.py.md)
- [`src/backend/routes/plugins.py`](plugins.py.md)
- [`src/backend/routes/projects.py`](projects.py.md)
- [`src/backend/routes/scheduled_tasks.py`](scheduled_tasks.py.md)
- [`src/backend/routes/share_links.py`](share_links.py.md)
- [`src/backend/routes/terminal.py`](terminal.py.md)
- [`src/backend/routes/thread_workspace.py`](thread_workspace.py.md)
- [`src/backend/routes/threads.py`](threads.py.md)
- [`src/backend/routes/tool_server.py`](tool_server.py.md)
- [`src/backend/routes/workbench.py`](workbench.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`get_file_roots`](#interface-get_file_roots) | function | ×14 | ×49 |  | `src/backend/routes/deps.py:235-239` |
| [`get_asset_store`](#interface-get_asset_store) | function | ×7 | ×17 |  | `src/backend/routes/deps.py:139-140` |
| [`get_project_store`](#interface-get_project_store) | function | ×7 | ×27 |  | `src/backend/routes/deps.py:212-217` |
| [`get_document_store`](#interface-get_document_store) | function | ×5 | ×16 |  | `src/backend/routes/deps.py:135-136` |
| [`get_thread_owners`](#interface-get_thread_owners) | function | ×5 | ×6 |  | `src/backend/routes/deps.py:76-77` |
| [`get_disk_files`](#interface-get_disk_files) | function | ×4 | ×8 |  | `src/backend/routes/deps.py:269-270` |
| [`Configs`](#interface-Configs) | constant | ×3 | ×10 |  | `src/backend/routes/deps.py:109` |
| [`Secrets`](#interface-Secrets) | constant | ×3 | ×8 |  | `src/backend/routes/deps.py:88` |
| [`get_model_provider_store`](#interface-get_model_provider_store) | function | ×3 | ×3 |  | `src/backend/routes/deps.py:167-168` |
| [`get_pool`](#interface-get_pool) | function | ×3 | ×5 | The backend's Postgres pool, for libraries that take it per call (`lib.threads.thread_workspaces`). | `src/backend/routes/deps.py:67-69` |
| [`get_thread_imports`](#interface-get_thread_imports) | function | ×3 | ×3 |  | `src/backend/routes/deps.py:80-81` |
| [`resolve_allowed`](#interface-resolve_allowed) | function | ×3 | ×11 | The live file-root file at *path*, 403 outside the allowed roots and 404 when no file lives there. | `src/backend/routes/deps.py:242-245` |
| [`ExtractionPublisher`](#interface-ExtractionPublisher) | constant | ×2 | ×2 |  | `src/backend/routes/deps.py:56` |
| [`FOREIGN_THREAD`](#interface-FOREIGN_THREAD) | constant | ×2 | ×2 |  | `src/backend/routes/deps.py:62-64` |
| [`ToolStatus`](#interface-ToolStatus) | constant | ×2 | ×2 |  | `src/backend/routes/deps.py:102` |
| [`UiParts`](#interface-UiParts) | constant | ×2 | ×7 |  | `src/backend/routes/deps.py:95` |
| [`changes_thread`](#interface-changes_thread) | constant | ×2 | ×19 |  | `src/backend/routes/deps.py:128` |
| [`get_architecture_store`](#interface-get_architecture_store) | function | ×2 | ×6 | The project's architecture: its linked file mount's ``docs/architecture`` when present, else the database copy. | `src/backend/routes/deps.py:273-279` |
| [`get_chat_cleanup`](#interface-get_chat_cleanup) | function | ×2 | ×4 |  | `src/backend/routes/deps.py:205-209` |
| [`get_extraction_publisher`](#interface-get_extraction_publisher) | function | ×2 | ×2 | List a finished extraction `(slug, pdf path, markdown)` in a project's files. | `src/backend/routes/deps.py:224-232` |
| [`get_references`](#interface-get_references) | function | ×2 | ×3 |  | `src/backend/routes/deps.py:198-202` |
| [`get_relocate`](#interface-get_relocate) | function | ×2 | ×4 |  | `src/backend/routes/deps.py:220-221` |
| [`owned_thread`](#interface-owned_thread) | function | ×2 | ×2 | The path's thread id once the request's user owns it; another user's and unknown threads answer the same 404. | `src/backend/routes/deps.py:112-120` |
| [`saved_plot`](#interface-saved_plot) | function | ×2 | ×2 | Name and figure of the saved plot *key*, a stored document or a file on disk that a project lists by its absolute path. | `src/backend/routes/deps.py:248-266` |
| [`get_canvas_store`](#interface-get_canvas_store) | function | ×1 | ×2 |  | `src/backend/routes/deps.py:147-148` |
| [`get_chat_store`](#interface-get_chat_store) | function | ×1 | ×11 |  | `src/backend/routes/deps.py:143-144` |
| [`get_model_defaults`](#interface-get_model_defaults) | function | ×1 | ×1 | The user's model defaults, read once per request (FastAPI caches a dependency within a request). | `src/backend/routes/deps.py:171-173` |
| [`get_prompt_store`](#interface-get_prompt_store) | function | ×1 | ×1 |  | `src/backend/routes/deps.py:286-292` |
| [`get_sandbox_runner`](#interface-get_sandbox_runner) | function | ×1 | ×1 |  | `src/backend/routes/deps.py:160-164` |
| [`get_sandbox_service`](#interface-get_sandbox_service) | function | ×1 | ×1 |  | `src/backend/routes/deps.py:176-195` |
| [`get_share_links`](#interface-get_share_links) | function | ×1 | ×3 |  | `src/backend/routes/deps.py:151-152` |
| [`get_user_scope`](#interface-get_user_scope) | function | ×1 | ×1 |  | `src/backend/routes/deps.py:72-73` |
| [`get_user_settings`](#interface-get_user_settings) | function | ×1 | ×2 |  | `src/backend/routes/deps.py:131-132` |
| [`is_foreign_thread`](../../lib/threads/own_threads.py.md#interface-is_foreign_thread) | re-export | ×1 | ×1 | from src/lib/threads/own_threads.py | `src/backend/routes/deps.py:48` |
| [`PLOT_SUFFIX`](#interface-PLOT_SUFFIX) | constant | ×0 | ×0 |  | `src/backend/routes/deps.py:59` |
| [`get_thread_configs`](#interface-get_thread_configs) | function | ×0 | ×0 |  | `src/backend/routes/deps.py:105-106` |
| [`get_thread_secrets`](#interface-get_thread_secrets) | function | ×0 | ×0 |  | `src/backend/routes/deps.py:84-85` |
| [`get_thread_tool_status`](#interface-get_thread_tool_status) | function | ×0 | ×0 |  | `src/backend/routes/deps.py:98-99` |
| [`get_thread_ui_parts`](#interface-get_thread_ui_parts) | function | ×0 | ×0 |  | `src/backend/routes/deps.py:91-92` |
| [`refuse_foreign_thread`](#interface-refuse_foreign_thread) | function | ×0 | ×0 |  | `src/backend/routes/deps.py:123-125` |

<a id="interface-get_file_roots"></a>

**`get_file_roots`** · `src/backend/routes/deps.py:235-239` · function · ×14 files · ×49 uses

```python
def get_file_roots(
    identity: RequestIdentity = Depends(get_request_identity),
    scope: UserScope = Depends(get_user_scope),
) -> FileRoots
```

<a id="interface-get_asset_store"></a>

**`get_asset_store`** · `src/backend/routes/deps.py:139-140` · function · ×7 files · ×17 uses

```python
def get_asset_store(scope: UserScope = Depends(get_user_scope)) -> AssetStore
```

<a id="interface-get_project_store"></a>

**`get_project_store`** · `src/backend/routes/deps.py:212-217` · function · ×7 files · ×27 uses

```python
def get_project_store(
    scope: UserScope = Depends(get_user_scope),
    chats: ChatStore = Depends(get_chat_store),
    identity: RequestIdentity = Depends(get_request_identity),
) -> ProjectStore
```

<a id="interface-get_document_store"></a>

**`get_document_store`** · `src/backend/routes/deps.py:135-136` · function · ×5 files · ×16 uses

```python
def get_document_store(scope: UserScope = Depends(get_user_scope)) -> DataStore
```

<a id="interface-get_thread_owners"></a>

**`get_thread_owners`** · `src/backend/routes/deps.py:76-77` · function · ×5 files · ×6 uses

```python
def get_thread_owners(identity: RequestIdentity = Depends(get_request_identity)) -> ThreadOwners
```

<a id="interface-get_disk_files"></a>

**`get_disk_files`** · `src/backend/routes/deps.py:269-270` · function · ×4 files · ×8 uses

```python
def get_disk_files(roots: FileRoots = Depends(get_file_roots), scope: UserScope = Depends(get_user_scope)) -> DiskFiles
```

<a id="interface-Configs"></a>

**`Configs`** · `src/backend/routes/deps.py:109` · constant · ×3 files · ×10 uses

```python
Configs
```

<a id="interface-Secrets"></a>

**`Secrets`** · `src/backend/routes/deps.py:88` · constant · ×3 files · ×8 uses

```python
Secrets
```

<a id="interface-get_model_provider_store"></a>

**`get_model_provider_store`** · `src/backend/routes/deps.py:167-168` · function · ×3 files · ×3 uses

```python
def get_model_provider_store(docs: DataStore = Depends(get_document_store)) -> ModelProviderStore
```

<a id="interface-get_pool"></a>

**`get_pool`** · `src/backend/routes/deps.py:67-69` · function · ×3 files · ×5 uses

```python
def get_pool() -> ConnectionPool
```

The backend's Postgres pool, for libraries that take it per call (`lib.threads.thread_workspaces`).

<a id="interface-get_thread_imports"></a>

**`get_thread_imports`** · `src/backend/routes/deps.py:80-81` · function · ×3 files · ×3 uses

```python
def get_thread_imports() -> ThreadImports
```

<a id="interface-resolve_allowed"></a>

**`resolve_allowed`** · `src/backend/routes/deps.py:242-245` · function · ×3 files · ×11 uses

```python
def resolve_allowed(path: str, roots: FileRoots) -> Path
```

The live file-root file at *path*, 403 outside the allowed roots and 404 when no file lives there.

<a id="interface-ExtractionPublisher"></a>

**`ExtractionPublisher`** · `src/backend/routes/deps.py:56` · constant · ×2 files · ×2 uses

```python
ExtractionPublisher
```

<a id="interface-FOREIGN_THREAD"></a>

**`FOREIGN_THREAD`** · `src/backend/routes/deps.py:62-64` · constant · ×2 files · ×2 uses

```python
FOREIGN_THREAD
```

<a id="interface-ToolStatus"></a>

**`ToolStatus`** · `src/backend/routes/deps.py:102` · constant · ×2 files · ×2 uses

```python
ToolStatus
```

<a id="interface-UiParts"></a>

**`UiParts`** · `src/backend/routes/deps.py:95` · constant · ×2 files · ×7 uses

```python
UiParts
```

<a id="interface-changes_thread"></a>

**`changes_thread`** · `src/backend/routes/deps.py:128` · constant · ×2 files · ×19 uses

```python
changes_thread
```

<a id="interface-get_architecture_store"></a>

**`get_architecture_store`** · `src/backend/routes/deps.py:273-279` · function · ×2 files · ×6 uses

```python
def get_architecture_store(
    slug: str,
    docs: DataStore = Depends(get_document_store),
    roots: FileRoots = Depends(get_file_roots),
) -> ArchitectureStore
```

The project's architecture: its linked file mount's ``docs/architecture`` when present, else the database copy.

<a id="interface-get_chat_cleanup"></a>

**`get_chat_cleanup`** · `src/backend/routes/deps.py:205-209` · function · ×2 files · ×4 uses

```python
def get_chat_cleanup(
    references: References = Depends(get_references),
    sandbox: SandboxService = Depends(get_sandbox_service),
) -> ChatCleanup
```

<a id="interface-get_extraction_publisher"></a>

**`get_extraction_publisher`** · `src/backend/routes/deps.py:224-232` · function · ×2 files · ×2 uses

```python
def get_extraction_publisher(scope: UserScope = Depends(get_user_scope)) -> ExtractionPublisher
```

List a finished extraction `(slug, pdf path, markdown)` in a project's files.

Written as no device, so the device that queued the extraction refreshes its sidebar too.

<a id="interface-get_references"></a>

**`get_references`** · `src/backend/routes/deps.py:198-202` · function · ×2 files · ×3 uses

```python
def get_references(
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
) -> References
```

<a id="interface-get_relocate"></a>

**`get_relocate`** · `src/backend/routes/deps.py:220-221` · function · ×2 files · ×4 uses

```python
def get_relocate(scope: UserScope = Depends(get_user_scope)) -> Relocate
```

<a id="interface-owned_thread"></a>

**`owned_thread`** · `src/backend/routes/deps.py:112-120` · function · ×2 files · ×2 uses

```python
def owned_thread(
    thread_id: str,
    _host_access: None = host_access_only("agent threads"),
    owners: ThreadOwners = Depends(get_thread_owners),
) -> str
```

The path's thread id once the request's user owns it; another user's and unknown threads answer the same 404.

<a id="interface-saved_plot"></a>

**`saved_plot`** · `src/backend/routes/deps.py:248-266` · function · ×2 files · ×2 uses

```python
def saved_plot(key: str, docs: DataStore, roots: FileRoots) -> tuple[str, dict[str, Any]]
```

Name and figure of the saved plot *key*, a stored document or a file on disk that a project lists by its absolute path.

400 for a document that is no plot, 403 for a file outside the allowed roots, 404 for one that is gone.

<a id="interface-get_canvas_store"></a>

**`get_canvas_store`** · `src/backend/routes/deps.py:147-148` · function · ×1 files · ×2 uses

```python
def get_canvas_store(scope: UserScope = Depends(get_user_scope)) -> CanvasMutationStore
```

<a id="interface-get_chat_store"></a>

**`get_chat_store`** · `src/backend/routes/deps.py:143-144` · function · ×1 files · ×11 uses

```python
def get_chat_store(docs: DataStore = Depends(get_document_store)) -> ChatStore
```

<a id="interface-get_model_defaults"></a>

**`get_model_defaults`** · `src/backend/routes/deps.py:171-173` · function · ×1 files · ×1 uses

```python
def get_model_defaults(models: ModelProviderStore = Depends(get_model_provider_store)) -> dict[str, str]
```

The user's model defaults, read once per request (FastAPI caches a dependency within a request).

<a id="interface-get_prompt_store"></a>

**`get_prompt_store`** · `src/backend/routes/deps.py:286-292` · function · ×1 files · ×1 uses

```python
def get_prompt_store(
    scope: Annotated[UserScope, Depends(get_user_scope)], docs: Annotated[DataStore, Depends(get_document_store)],
) -> PromptStore
```

<a id="interface-get_sandbox_runner"></a>

**`get_sandbox_runner`** · `src/backend/routes/deps.py:160-164` · function · ×1 files · ×1 uses

```python
def get_sandbox_runner() -> SandboxRunner
```

<a id="interface-get_sandbox_service"></a>

**`get_sandbox_service`** · `src/backend/routes/deps.py:176-195` · function · ×1 files · ×1 uses

```python
def get_sandbox_service(
    identity: RequestIdentity = Depends(get_request_identity),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
    defaults: dict[str, str] = Depends(get_model_defaults),
    settings: UserSettingsStore = Depends(get_user_settings),
) -> SandboxService
```

<a id="interface-get_share_links"></a>

**`get_share_links`** · `src/backend/routes/deps.py:151-152` · function · ×1 files · ×3 uses

```python
def get_share_links(scope: UserScope = Depends(get_user_scope)) -> ShareLinks
```

<a id="interface-get_user_scope"></a>

**`get_user_scope`** · `src/backend/routes/deps.py:72-73` · function · ×1 files · ×1 uses

```python
def get_user_scope(identity: RequestIdentity = Depends(get_request_identity)) -> UserScope
```

<a id="interface-get_user_settings"></a>

**`get_user_settings`** · `src/backend/routes/deps.py:131-132` · function · ×1 files · ×2 uses

```python
def get_user_settings(identity: RequestIdentity = Depends(get_request_identity)) -> UserSettingsStore
```

<a id="interface-is_foreign_thread"></a>

**`is_foreign_thread`** · `src/backend/routes/deps.py:48` · re-export · ×1 files · ×1 uses

Defined in [`src/lib/threads/own_threads.py`](../../lib/threads/own_threads.py.md#interface-is_foreign_thread)

<a id="interface-PLOT_SUFFIX"></a>

**`PLOT_SUFFIX`** · `src/backend/routes/deps.py:59` · constant · ×0 files · ×0 uses

```python
PLOT_SUFFIX
```

<a id="interface-get_thread_configs"></a>

**`get_thread_configs`** · `src/backend/routes/deps.py:105-106` · function · ×0 files · ×0 uses

```python
def get_thread_configs() -> ThreadConfigs
```

<a id="interface-get_thread_secrets"></a>

**`get_thread_secrets`** · `src/backend/routes/deps.py:84-85` · function · ×0 files · ×0 uses

```python
def get_thread_secrets() -> ThreadSecrets
```

<a id="interface-get_thread_tool_status"></a>

**`get_thread_tool_status`** · `src/backend/routes/deps.py:98-99` · function · ×0 files · ×0 uses

```python
def get_thread_tool_status() -> ThreadToolStatus
```

<a id="interface-get_thread_ui_parts"></a>

**`get_thread_ui_parts`** · `src/backend/routes/deps.py:91-92` · function · ×0 files · ×0 uses

```python
def get_thread_ui_parts() -> ThreadUiParts
```

<a id="interface-refuse_foreign_thread"></a>

**`refuse_foreign_thread`** · `src/backend/routes/deps.py:123-125` · function · ×0 files · ×0 uses

```python
def refuse_foreign_thread(thread_id: Annotated[str, Depends(owned_thread)]) -> None
```
