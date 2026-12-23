# `src/lib`

The backend's libraries: storage, model calls, agent threads, factory access, previews, files and documents.

The HTTP routes stay thin and call into these modules, which hold the backend's logic and its clients of other services: PostgreSQL, pi-host (the service for model calls and agent threads) and the factory's command line.

## Parent

- [`src/`](../src.md)

## Contents

| Name                                                            | Description |
| --------------------------------------------------------------- | --- |
| [`prompts/`](lib/prompts.md)                                    | ? |
| [`workbench/`](lib/workbench.md)                                | ? |
| [`agent_sandbox_adapter.py`](lib/agent_sandbox_adapter.py.md)   | Adapt native sandbox calls to Gigachad's asynchronous runner seam. |
| [`app_slots.py`](lib/app_slots.py.md)                           | App slots: a pool of warm, running applications whose code is switched to whichever worktree claims one. |
| [`architecture_service.py`](lib/architecture_service.py.md)     | Validated architecture writes: read the workspace, apply through the C4 service, commit, retry on a lost race. |
| [`architecture_workspace.py`](lib/architecture_workspace.py.md) | Storage for LikeC4 architecture workspaces. |
| [`asset_store.py`](lib/asset_store.py.md)                       | PostgreSQL storage for binary application state (uploads, PDFs, drawings). |
| [`async_utils.py`](lib/async_utils.py.md)                       | Bridges from blocking code to asyncio. |
| [`atomic_write.py`](lib/atomic_write.py.md)                     | Replace a file in one rename, so a reader sees the old content or the whole new one, never half a file. |
| [`attachment_materialize.py`](lib/attachment_materialize.py.md) | Shared attach/parse core for the documents/files/file_roots routes. |
| [`attachments.py`](lib/attachments.py.md)                       | Chat attachments: uploads with their parsed-markdown sidecars, and mounted files attached as live references. |
| [`c4_service.py`](lib/c4_service.py.md)                         | Client for the loopback LikeC4 service in ``src/c4`` (parsing, layout, surgical edits). |
| [`canvas_store.py`](lib/canvas_store.py.md)                     | Transactional authority for collaborative ``.canvas`` mutation batches. |
| [`changes.py`](lib/changes.py.md)                               | Per-user change log: `UserScope` (pool, user, device) writes rows, `latest_changes` and `head_cursor` read them for… |
| [`chat_cleanup.py`](lib/chat_cleanup.py.md)                     | Release what deleted chats leave behind once a store deletion committed: uploads, derived data, sandbox state. |
| [`chat_store.py`](lib/chat_store.py.md)                         | Single seam for all chat-file I/O, validation, indexing, and cleanup. |
| [`clock.py`](lib/clock.py.md)                                   | Shared timestamp helpers. |
| [`completions.py`](lib/completions.py.md)                       | Chat completions through pi-host's OpenAI-compatible gateway, the one path every backend model call takes. |
| [`data_store.py`](lib/data_store.py.md)                         | Backend-neutral storage for application-owned data. |
| [`database_copy.py`](lib/database_copy.py.md)                   | Copies a PostgreSQL database under a new name on its own server. |
| [`db_schema.py`](lib/db_schema.py.md)                           | Apply checksum-protected PostgreSQL schema steps. |
| [`decision_asks.py`](lib/decision_asks.py.md)                   | Decision asks and "Decided for you" entries: their store, validation and delivery (contract decision-asks-api). |
| [`disk_files.py`](lib/disk_files.py.md)                         | Writes of file-root files that tell the user's other devices. |
| [`document_library.py`](lib/document_library.py.md)             | Helpers for document metadata and storage keys. |
| [`document_service.py`](lib/document_service.py.md)             | Where a stored document lives (the notes collection or one project's documents). |
| [`engine.py`](lib/engine.py.md)                                 | The backend's one client of the agent engine: threads over pi-host's engine bridge. |
| [`extract_queue.py`](lib/extract_queue.py.md)                   | Background MinerU extraction queue. |
| [`factory_changes.py`](lib/factory_changes.py.md)               | Notices that the factory's state changed on disk, for `WS /api/factory/changes` (contract pi-tab-threads). |
| [`factory_cli.py`](lib/factory_cli.py.md)                       | Runs agent-factory's factory CLI actions for the backend; keeps no factory state. |
| [`factory_images.py`](lib/factory_images.py.md)                 | Images attached to a factory task's request or message, stored on the host where the coder's `read` tool opens them. |
| [`factory_preview.py`](lib/factory_preview.py.md)               | On-demand previews of a factory task's code, and where the browser reaches them. |
| [`factory_revert.py`](lib/factory_revert.py.md)                 | Drop a merged factory task's code from its repository before the task is deleted. |
| [`factory_sessions.py`](lib/factory_sessions.py.md)             | Background sweep that adopts settled terminal Pi sessions the engine lists as threads of the owner login's user. |
| [`factory_task_code.py`](lib/factory_task_code.py.md)           | A factory task's code and diff, computed from the repo's refs instead of the core's worktree folder. |
| [`file_roots.py`](lib/file_roots.py.md)                         | Per-user registry of mounted file roots (folders) and validated access to files under them. |
| [`file_roots_repository.py`](lib/file_roots_repository.py.md)   | Stores a user's file root list as vault_roots rows. |
| [`file_walk.py`](lib/file_walk.py.md)                           | Ignore-aware listing of a directory, as the file tree and the flat file lists show it. |
| [`file_watch.py`](lib/file_watch.py.md)                         | Live reports of changed files: a replaceable set of files and folders watched with `watchfiles`. |
| [`git.py`](lib/git.py.md)                                       | One way to run git: captured output, a timeout, and a locale-independent environment. |
| [`git_diff.py`](lib/git_diff.py.md)                             | Working-tree changes of a git directory, as the file list and unified patches the diff viewer shows. |
| [`git_worktree.py`](lib/git_worktree.py.md)                     | Clones and their worktrees: clone, list, create, remove, and delete branches. |
| [`host_access.py`](lib/host_access.py.md)                       | What logins with host access reach outside the file roots: the home directory minus credential stores. |
| [`identity_store.py`](lib/identity_store.py.md)                 | Database users and browser devices behind a trusted login. |
| [`image_paths.py`](lib/image_paths.py.md)                       | Resolve chat upload filenames into image payloads. |
| [`json_docs.py`](lib/json_docs.py.md)                           | JSON documents over a ``DataStore``: one reader with a fallback, one writer in the stored byte format. |
| [`json_io.py`](lib/json_io.py.md)                               | The stored JSON byte format, shared by ``JsonDocs`` and atomic multi-document writes. |
| [`jupyter.py`](lib/jupyter.py.md)                               | Jupyter notebooks on the host: a private Jupyter Server, kernelspecs, one kernel per notebook, and the proxy to reach… |
| [`jupyter_service.py`](lib/jupyter_service.py.md)               | The backend workers' side of the Jupyter service (`backend.jupyter_service`), over its Unix socket… |
| [`latex.py`](lib/latex.py.md)                                   | ? |
| [`latex_references.py`](lib/latex_references.py.md)             | Repoints the references a LaTeX project holds to a file that was renamed. |
| [`latex_templates.py`](lib/latex_templates.py.md)               | ? |
| [`llm_json.py`](lib/llm_json.py.md)                             | Extract JSON from chatty LLM responses. |
| [`mime.py`](lib/mime.py.md)                                     | MIME types and image suffixes of stored and referenced document paths. |
| [`mineru.py`](lib/mineru.py.md)                                 | The MinerU PDF extraction engine. |
| [`model_provider_store.py`](lib/model_provider_store.py.md)     | User-managed model provider catalog and model defaults (small/vision) stored as YAML documents. |
| [`naming.py`](lib/naming.py.md)                                 | Shared naming utilities. |
| [`neovim_rpc.py`](lib/neovim_rpc.py.md)                         | Msgpack-RPC with a running Neovim, plus the Lua that bridges its `:w`, yanks and selections back to the caller. |
| [`neovim_session.py`](lib/neovim_session.py.md)                 | Neovim in a PTY, editing private copies of documents. |
| [`neovim_setup.lua`](lib/neovim_setup.lua.md)                   | ? |
| [`ollama_models.py`](lib/ollama_models.py.md)                   | Installed Ollama chat models, served to chats through Pi as the custom provider `ollama`. |
| [`os_theme.py`](lib/os_theme.py.md)                             | Turns the user's desktop color scheme file into CSS variables that override the app's built-in colors. |
| [`pi_host.py`](lib/pi_host.py.md)                               | The backend's only client of pi-host: URL, tokens, HTTP plumbing, secrets, memory calls and browser stream. |
| [`pi_models.py`](lib/pi_models.py.md)                           | Pi as a model source: chats reach Pi's logins through pi-host's completion gateway. |
| [`pi_models_json.py`](lib/pi_models_json.py.md)                 | Locked read-change-write of Pi's models.json providers, the only thing the backend writes in Pi's agent dir. |
| [`pi_pastes.py`](lib/pi_pastes.py.md)                           | Videos pasted into a Pi composer, stored in the session folder's `.pi/pastes/` where the user's Pi extension… |
| [`pi_session_files.py`](lib/pi_session_files.py.md)             | Read-only parser and lister of Pi and OMP session files: headers, facts, branch transcripts and images. |
| [`plugin_runner.py`](lib/plugin_runner.py.md)                   | Runs one plugin's `server.py` in its project's Python, and checks a plugin folder from the command line. |
| [`plugin_service.py`](lib/plugin_service.py.md)                 | The backend workers' way to the one `lib.plugins.PluginHost`, which the plugin service (`backend.plugin_service`) runs. |
| [`plugins.py`](lib/plugins.py.md)                               | Project plugins: folders that add a page, a server or both to one project. |
| [`postgres_data_store.py`](lib/postgres_data_store.py.md)       | PostgreSQL implementation of the application DataStore contract. |
| [`postgres_pool.py`](lib/postgres_pool.py.md)                   | The process-wide PostgreSQL connection pool. |
| [`preview_cleanup.py`](lib/preview_cleanup.py.md)               | Live previews nobody uses end without anyone opening their thread: a background sweep stops the idle ones… |
| [`process_owner.py`](lib/process_owner.py.md)                   | Host processes the backend starts never outlive it: each carries its owner, which stops what is left of them. |
| [`project_rename.py`](lib/project_rename.py.md)                 | Rewrite stored references in one transaction: rename a project, or relocate one stored document to a new key or disk… |
| [`project_store.py`](lib/project_store.py.md)                   | The project catalog: slug-named projects with kanban cards, chat tabs, files and an optional linked folder. |
| [`prompt_store.py`](lib/prompt_store.py.md)                     | Prompt store backed by the database-native ``prompt`` namespace. |
| [`provider_usage.py`](lib/provider_usage.py.md)                 | Subscription quota usage of Pi's logins, read from pi-host's `/usage`. |
| [`pty_process.py`](lib/pty_process.py.md)                       | A child process on a pseudo-terminal: bytes in and out, resizes, and a hangup on close. |
| [`reasoning_levels.py`](lib/reasoning_levels.py.md)             | Which `reasoning_effort` levels a model accepts, read from the gateway's `/v1/models` `thinking_levels`. |
| [`references.py`](lib/references.py.md)                         | What stored items reference, and the cleanup every delete runs to drop derived data nothing references any more. |
| [`repository_index.py`](lib/repository_index.py.md)             | Scans the home folder for where Pi sessions may start and keeps the host-wide list in the repositories table. |
| [`research.py`](lib/research.py.md)                             | Configure and execute serialized GPT-Researcher runs, its chat models served by pi-host's gateway. |
| [`sandbox_plot.py`](lib/sandbox_plot.py.md)                     | Create interactive Plotly figures through the fast or persistent sandbox path. |
| [`sandbox_service.py`](lib/sandbox_service.py.md)               | Coordinate workspace snapshots and durable rich sandbox outputs. |
| [`sandbox_store.py`](lib/sandbox_store.py.md)                   | Persist chat-scoped sandbox metadata. |
| [`secret_allow_list.py`](lib/secret_allow_list.py.md)           | Reads the owner's secret allow list file (secrets.env) that pi-host's tools may use by name. |
| [`share_links.py`](lib/share_links.py.md)                       | Share links: a revocable secret granting one stored resource of its owner to whoever holds it. |
| [`storage_namespace.py`](lib/storage_namespace.py.md)           | Canonical database namespaces for application-owned artifacts. |
| [`synctex.py`](lib/synctex.py.md)                               | ? |
| [`tex_source.py`](lib/tex_source.py.md)                         | ? |
| [`text_merge.py`](lib/text_merge.py.md)                         | Three-way text merge through `git merge-file`, conflicting hunks take the other side's text. |
| [`thread_configs.py`](lib/thread_configs.py.md)                 | Each agent thread's configuration record (contract thread-config): its role name and its deviations. |
| [`thread_imports.py`](lib/thread_imports.py.md)                 | Reads and serves the existing imported_threads records: threads made earlier from old Pi/OMP session files. |
| [`thread_owners.py`](lib/thread_owners.py.md)                   | Records which user owns which agent thread (agent_threads), plus hidden-thread and adoption bookkeeping. |
| [`thread_secrets.py`](lib/thread_secrets.py.md)                 | Per-thread secret requests: store, answer by reference (bw/op CLI) or value, and resolution at use. |
| [`thread_sends.py`](lib/thread_sends.py.md)                     | A user's message to an agent thread with everything gigachad does before its turn. |
| [`thread_shell.py`](lib/thread_shell.py.md)                     | The Pi tab's `!` and `!!` on agent threads: a shell command run by gigachad, not by the harness (contract… |
| [`thread_tool_status.py`](lib/thread_tool_status.py.md)         | Stores tool-server status lines of threads and relays their notices live over Postgres NOTIFY, never storing notices. |
| [`thread_ui_parts.py`](lib/thread_ui_parts.py.md)               | UI-only parts of agent threads: long tool output for people (contract gigachad-tool-server), never model context. |
| [`thread_workspaces.py`](lib/thread_workspaces.py.md)           | Which factory workspace an agent thread works in (contract thread-workspaces), and its life from start to end. |
| [`tool_context.py`](lib/tool_context.py.md)                     | Request-owned settings and dependencies handed to one built-in tool call. |
| [`toolcalling.py`](lib/toolcalling.py.md)                       | Offer, parse, dispatch, and answer with at most one tool call per turn. |
| [`tools.py`](lib/tools.py.md)                                   | Bind Gigachad's built-in tools to the generic one-call runtime. |
| [`ttl_cache.py`](lib/ttl_cache.py.md)                           | A single value cached for a fixed number of seconds. |
| [`upstream.py`](lib/upstream.py.md)                             | Shared HTTP plumbing of the server-to-server adapters (the factory engine, C4, the Jupyter Server). |
| [`usage_report.py`](lib/usage_report.py.md)                     | Token and cost usage across every harness's session files, for the usage dashboard. |
| [`user_settings.py`](lib/user_settings.py.md)                   | Per-user settings kept in the users.settings jsonb column; only values the user changed are stored. |
| [`web_search.py`](lib/web_search.py.md)                         | Plan queries and retrieve citation-ready Brave evidence. |
| [`wiki_links.py`](lib/wiki_links.py.md)                         | Obsidian-style markdown to standard markdown: `![[embed]]`, `[[link]]` and relative images point at mounted files. |
| [`workspace_follow_ups.py`](lib/workspace_follow_ups.py.md)     | Carries on by itself what a review or merge started, by the agent's tools or a click (contract workspace-follow-ups). |
| [`workspace_preview.py`](lib/workspace_preview.py.md)           | Live previews of factory workspaces (contract thread-workspaces), on `lib.factory_preview`'s machinery. |

## Imports from

- [`src/`](../src.md)

## Imported by

- [`src/backend/`](backend.md)
- [`src/backend/routes/`](backend/routes.md)
- [`templates/latex/`](../templates/latex.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileRoots`](lib/file_roots.py.md#interface-FileRoots) | class | ×14 | ×72 | All access to the user's file-root roots goes through this class. | `src/lib/file_roots.py:34-260` |
| [`AssetStore`](lib/asset_store.py.md#interface-AssetStore) | class | ×8 | ×29 | A binary asset store permanently scoped to one authenticated user. | `src/lib/asset_store.py:51-186` |
| [`ProjectStore`](lib/project_store.py.md#interface-ProjectStore) | class | ×8 | ×32 | Owns all project-catalog reads/writes, slug generation, kanban CRUD, and tab management. | `src/lib/project_store.py:66-365` |
| [`get_postgres_pool`](lib/postgres_pool.py.md#interface-get_postgres_pool) | function | ×8 | ×24 | Return the process-wide connection pool for Postgres storage. | `src/lib/postgres_pool.py:14-26` |
| [`DiskFiles`](lib/disk_files.py.md#interface-DiskFiles) | class | ×5 | ×8 | Creates and overwrites files under the file roots and records the change. | `src/lib/disk_files.py:18-46` |
| [`StorageNotFoundError`](lib/data_store.py.md#interface-StorageNotFoundError) | class | ×5 | ×9 | A requested storage key does not exist. | `src/lib/data_store.py:29-30` |
| [`UpstreamUnavailable`](lib/upstream.py.md#interface-UpstreamUnavailable) | class | ×5 | ×6 | The upstream service does not answer. | `src/lib/upstream.py:25-26` |
| [`ArchitectureStore`](lib/architecture_workspace.py.md#interface-ArchitectureStore) | class | ×4 | ×9 | Reads and commits the workspace rooted at one location of *files*. | `src/lib/architecture_workspace.py:158-247` |
| [`DataStore`](lib/data_store.py.md#interface-DataStore) | class | ×4 | ×27 | Key-addressed byte store. A stale `expected` revision raises StorageConflictError. | `src/lib/data_store.py:64-98` |
| [`GitError`](lib/git.py.md#interface-GitError) | class | ×4 | ×4 | A git command failed, with git's own message (or the timeout/OS error). | `src/lib/git.py:32-33` |
| [`InvalidStorageKey`](lib/data_store.py.md#interface-InvalidStorageKey) | class | ×4 | ×6 | A caller supplied an absolute or traversal-containing storage key. | `src/lib/data_store.py:33-34` |
| [`ModelProviderStore`](lib/model_provider_store.py.md#interface-ModelProviderStore) | class | ×4 | ×7 | Persists the editable provider catalog, defaults and tab order in the ``model`` namespace. | `src/lib/model_provider_store.py:147-226` |
| [`StorageConflictError`](lib/data_store.py.md#interface-StorageConflictError) | class | ×4 | ×6 | A file changed after the caller read the revision it is trying to save. | `src/lib/data_store.py:25-26` |
| [`ThreadImports`](lib/thread_imports.py.md#interface-ThreadImports) | class | ×4 | ×10 | The `imported_threads` record of every user; ownership stays with `lib.thread_owners`. | `src/lib/thread_imports.py:68-107` |
| [`ThreadNotOwned`](lib/thread_owners.py.md#interface-ThreadNotOwned) | class | ×4 | ×8 | The user does not own the thread, or no such thread is registered. | `src/lib/thread_owners.py:70-71` |
| [`ThreadOwners`](lib/thread_owners.py.md#interface-ThreadOwners) | class | ×4 | ×16 | One user's view of thread ownership. | `src/lib/thread_owners.py:83-190` |
| [`ArchitectureError`](lib/architecture_workspace.py.md#interface-ArchitectureError) | class | ×3 | ×3 | A request the workspace cannot honour. | `src/lib/architecture_workspace.py:48-49` |
| [`CanvasMutationStore`](lib/canvas_store.py.md#interface-CanvasMutationStore) | class | ×3 | ×9 | Serialize one user's canvas mutations and materialize them atomically. | `src/lib/canvas_store.py:185-285` |
| [`ChatCleanup`](lib/chat_cleanup.py.md#interface-ChatCleanup) | class | ×3 | ×6 | Runs a chat-deleting store call, then releases what it deleted and clears each deleted chat's sandbox state. | `src/lib/chat_cleanup.py:13-33` |
| [`PluginNotFound`](lib/plugins.py.md#interface-PluginNotFound) | class | ×3 | ×4 | No such plugin, or it has no page. | `src/lib/plugins.py:55-56` |
| [`References`](lib/references.py.md#interface-References) | class | ×3 | ×6 | One user's references, and the release of derived data nothing uses any more. | `src/lib/references.py:247-452` |
| [`Relocate`](lib/document_service.py.md#interface-Relocate) | constant | ×3 | ×5 |  | `src/lib/document_service.py:25` |
| [`ThreadConfig`](lib/thread_configs.py.md#interface-ThreadConfig) | class | ×3 | ×8 | A thread's role (file `roles/&lt;role>.role.md`) and its deviations. | `src/lib/thread_configs.py:67-73` |
| [`UserScope`](lib/changes.py.md#interface-UserScope) | class | ×3 | ×16 | One authenticated user (and the device acting for them) over the shared connection pool. | `src/lib/changes.py:25-58` |
| [`WorkspaceEnded`](lib/thread_workspaces.py.md#interface-WorkspaceEnded) | class | ×3 | ×4 | The thread's workspace ended and no turn or `!` command can start now; the message says why. | `src/lib/thread_workspaces.py:118-119` |
| [`pdf_stem`](lib/storage_namespace.py.md#interface-pdf_stem) | function | ×3 | ×3 | *name* without a case-insensitive `.pdf` suffix, the stem its MinerU output is keyed by. | `src/lib/storage_namespace.py:75-77` |
| [`stop_owned`](lib/process_owner.py.md#interface-stop_owned) | function | ×3 | ×3 | SIGKILL what is left of this process's marked children and their descendants, for its end, return their pids. | `src/lib/process_owner.py:102-105` |
| [`sync_pdf`](lib/attachments.py.md#interface-sync_pdf) | function | ×3 | ×4 | Sync a PDF into the shared library and queue its extraction, returning the parsed markdown when already cached. | `src/lib/attachments.py:72-78` |
| [`validate_key`](lib/data_store.py.md#interface-validate_key) | function | ×3 | ×4 | Normalize a logical key and reject paths outside the storage root. | `src/lib/data_store.py:127-144` |
| [`ArchitectureNotFound`](lib/architecture_workspace.py.md#interface-ArchitectureNotFound) | class | ×2 | ×2 | The project has no architecture workspace yet. | `src/lib/architecture_workspace.py:52-53` |
| [`Asset`](lib/asset_store.py.md#interface-Asset) | class | ×2 | ×3 |  | `src/lib/asset_store.py:40-48` |
| [`AttachResult`](lib/attachments.py.md#interface-AttachResult) | class | ×2 | ×6 |  | `src/lib/attachments.py:35-41` |
| [`CanvasBatch`](lib/canvas_store.py.md#interface-CanvasBatch) | class | ×2 | ×5 |  | `src/lib/canvas_store.py:70-80` |
| [`ChatStore`](lib/chat_store.py.md#interface-ChatStore) | class | ×2 | ×15 | Owns all chat-file reads, writes, deletes, branching, merging, and indexing. | `src/lib/chat_store.py:70-509` |
| [`ContractModel`](lib/pi_host.py.md#interface-ContractModel) | class | ×2 | ×48 | pi-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes). | `src/lib/pi_host.py:80-83` |
| [`Deviations`](lib/thread_configs.py.md#interface-Deviations) | class | ×2 | ×4 | A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`. | `src/lib/thread_configs.py:41-64` |
| [`DocumentNameConflict`](lib/document_service.py.md#interface-DocumentNameConflict) | class | ×2 | ×2 | Another document already has the destination name. | `src/lib/document_service.py:33-34` |
| [`DocumentNotFound`](lib/document_service.py.md#interface-DocumentNotFound) | class | ×2 | ×3 | The document is unknown, outside the scope it was named in, or not stored. | `src/lib/document_service.py:29-30` |
| [`FactoryTaskRef`](lib/factory_task_code.py.md#interface-FactoryTaskRef) | class | ×2 | ×3 | What locates a task's code: its core view and the target branch of its timeline. | `src/lib/factory_task_code.py:31-39` |
| [`FollowUpPending`](lib/thread_workspaces.py.md#interface-FollowUpPending) | class | ×2 | ×3 | The workspace has a pending follow-up: no review or landing starts until it is done. | `src/lib/thread_workspaces.py:145-149` |
| [`KernelRef`](lib/jupyter.py.md#interface-KernelRef) | class | ×2 | ×4 |  | `src/lib/jupyter.py:149-151` |
| [`KernelSpecList`](lib/jupyter.py.md#interface-KernelSpecList) | class | ×2 | ×4 |  | `src/lib/jupyter.py:144-146` |
| [`NOTE`](lib/storage_namespace.py.md#interface-NOTE) | constant | ×2 | ×2 |  | `src/lib/storage_namespace.py:17` |
| [`NoThreadWorkspace`](lib/thread_workspaces.py.md#interface-NoThreadWorkspace) | class | ×2 | ×4 | The thread works in no workspace. | `src/lib/thread_workspaces.py:114-115` |
| [`NoticeLevel`](lib/thread_tool_status.py.md#interface-NoticeLevel) | constant | ×2 | ×2 |  | `src/lib/thread_tool_status.py:37` |
| [`Plugin`](lib/plugins.py.md#interface-Plugin) | class | ×2 | ×4 |  | `src/lib/plugins.py:64-71` |
| [`PluginFailed`](lib/plugins.py.md#interface-PluginFailed) | class | ×2 | ×3 | The plugin's own failure: its server does not start or ended, its page does not compile, its action raised. | `src/lib/plugins.py:59-60` |
| [`PreviewError`](lib/factory_preview.py.md#interface-PreviewError) | class | ×2 | ×2 | A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why. | `src/lib/factory_preview.py:95-96` |
| [`PromptStore`](lib/prompt_store.py.md#interface-PromptStore) | class | ×2 | ×3 | Reads, resolves, and manages stored prompt definitions. The library is read on first use. | `src/lib/prompt_store.py:64-157` |
| [`SandboxService`](lib/sandbox_service.py.md#interface-SandboxService) | class | ×2 | ×4 | Architecture & Behavior. | `src/lib/sandbox_service.py:168-493` |
| [`SecretReferenceRefused`](lib/thread_secrets.py.md#interface-SecretReferenceRefused) | class | ×2 | ×2 | A reference that cannot be used: malformed, of another scheme, or not resolvable now. | `src/lib/thread_secrets.py:60-61` |
| [`SecretRequestNotFound`](lib/thread_secrets.py.md#interface-SecretRequestNotFound) | class | ×2 | ×2 | No such request for the thread, or it is not in the state the operation needs. | `src/lib/thread_secrets.py:52-53` |
| [`ShareLinks`](lib/share_links.py.md#interface-ShareLinks) | class | ×2 | ×5 | The owner's side: create, inspect and revoke the links of their own resources. | `src/lib/share_links.py:96-131` |
| [`TaskCodeUnavailable`](lib/factory_task_code.py.md#interface-TaskCodeUnavailable) | class | ×2 | ×2 | The task's code or its base cannot be found any more (or yet). | `src/lib/factory_task_code.py:42-43` |
| [`TaskDiff`](lib/factory_task_code.py.md#interface-TaskDiff) | class | ×2 | ×2 |  | `src/lib/factory_task_code.py:54-59` |
| [`ThreadConfigs`](lib/thread_configs.py.md#interface-ThreadConfigs) | class | ×2 | ×5 | The configuration record of every thread; callers check thread ownership themselves. | `src/lib/thread_configs.py:76-137` |
| [`ThreadWorkspace`](lib/thread_workspaces.py.md#interface-ThreadWorkspace) | class | ×2 | ×3 | A thread's factory workspace: its branch, its folder (None once released) and its state. | `src/lib/thread_workspaces.py:236-256` |
| [`ToolNotice`](lib/thread_tool_status.py.md#interface-ToolNotice) | class | ×2 | ×2 | A notice of a thread's tool server; `notice_id` is unique per notice, `action` harness-bridge's `NoticeAction`. | `src/lib/thread_tool_status.py:49-57` |
| [`UiPart`](lib/thread_ui_parts.py.md#interface-UiPart) | class | ×2 | ×2 | One tool call's output for people; `tool_call_id` is the harness's id of the call, where it sent one. | `src/lib/thread_ui_parts.py:43-50` |
| [`UpstreamContractError`](lib/upstream.py.md#interface-UpstreamContractError) | class | ×2 | ×5 | The upstream service answered with a shape the adapter does not know. | `src/lib/upstream.py:29-30` |
| [`UpstreamRequestFailed`](lib/upstream.py.md#interface-UpstreamRequestFailed) | class | ×2 | ×4 | The upstream service refused the request, `status` and `message` are its own. | `src/lib/upstream.py:33-38` |
| [`UserSettingsStore`](lib/user_settings.py.md#interface-UserSettingsStore) | class | ×2 | ×5 | One user's settings. | `src/lib/user_settings.py:72-92` |
| [`WorkspaceBusy`](lib/thread_workspaces.py.md#interface-WorkspaceBusy) | class | ×2 | ×3 | The workspace's state allows no review or merge now; the message names the state. | `src/lib/thread_workspaces.py:129-133` |
| [`forwardable_headers`](lib/upstream.py.md#interface-forwardable_headers) | function | ×2 | ×2 | *headers* of a proxied message without the hop-by-hop fields and the lowercase names in *dropped*. | `src/lib/upstream.py:63-66` |
| [`is_neovim_installed`](lib/neovim_session.py.md#interface-is_neovim_installed) | function | ×2 | ×2 | `nvim` on PATH and a config (under `XDG_CONFIG_HOME`) to load. | `src/lib/neovim_session.py:86-89` |
| [`kind_of`](lib/attachments.py.md#interface-kind_of) | function | ×2 | ×4 | What an attachment is, by *mime* when given, else by the suffix of *name* alone. | `src/lib/attachments.py:60-69` |
| [`kind_of`](lib/workbench/__init__.py.md#interface-kind_of) | function | ×2 | ×2 | The workbench kind of *path* by its suffix, case-insensitive, None for a file the workbench does not edit. | `src/lib/workbench/__init__.py:31-33` |
| [`project_states`](lib/project_store.py.md#interface-project_states) | function | ×2 | ×2 | `(slug, state)` of the projects in *slugs*, of every user: for callers that know a folder, not whose project it is. | `src/lib/project_store.py:58-63` |
| [`reap_orphans`](lib/process_owner.py.md#interface-reap_orphans) | function | ×2 | ×2 | SIGKILL the processes of this user whose owner no longer runs (left behind by an earlier backend), return their pids. | `src/lib/process_owner.py:108-110` |
| [`task_diff`](lib/factory_task_code.py.md#interface-task_diff) | function | ×2 | ×2 | The task's code against where it branched off its target, lockfiles last. | `src/lib/factory_task_code.py:146-154` |
| [`under`](lib/document_service.py.md#interface-under) | function | ×2 | ×3 | Whether *key* is *prefix* itself or lies below it. | `src/lib/document_service.py:45-47` |
| [`Access`](lib/share_links.py.md#interface-Access) | constant | ×1 | ×3 |  | `src/lib/share_links.py:34` |
| [`AgentSandboxRunnerAdapter`](lib/agent_sandbox_adapter.py.md#interface-AgentSandboxRunnerAdapter) | class | ×1 | ×1 | Bridge one application-lifetime native sandbox into asyncio. | `src/lib/agent_sandbox_adapter.py:21-37` |
| [`AllowListRefused`](lib/secret_allow_list.py.md#interface-AllowListRefused) | class | ×1 | ×2 | The allow-list file is shared with group or others, or holds a malformed line or a repeated name. | `src/lib/secret_allow_list.py:27-28` |
| [`AnswerRequest`](lib/decision_asks.py.md#interface-AnswerRequest) | class | ×1 | ×1 | Exactly one of `option` (an index into the ask's options) or `text` (the owner's own answer). | `src/lib/decision_asks.py:125-137` |
| [`ApplyResult`](lib/c4_service.py.md#interface-ApplyResult) | class | ×1 | ×1 |  | `src/lib/c4_service.py:44-47` |
| [`Ask`](lib/decision_asks.py.md#interface-Ask) | class | ×1 | ×7 |  | `src/lib/decision_asks.py:146-157` |
| [`C4Model`](lib/c4_service.py.md#interface-C4Model) | class | ×1 | ×1 | The model as the UI draws it; only its parse errors are read here, the rest passes through to the browser as is. | `src/lib/c4_service.py:31-36` |
| [`C4ServiceUnavailable`](lib/c4_service.py.md#interface-C4ServiceUnavailable) | class | ×1 | ×1 | The C4 service is not running or failed internally. | `src/lib/c4_service.py:19-20` |
| [`CanvasMutation`](lib/canvas_store.py.md#interface-CanvasMutation) | class | ×1 | ×1 |  | `src/lib/canvas_store.py:50-66` |
| [`CanvasNotFound`](lib/canvas_store.py.md#interface-CanvasNotFound) | class | ×1 | ×1 | The authenticated user does not own the requested canvas snapshot. | `src/lib/canvas_store.py:37-38` |
| [`Change`](lib/architecture_service.py.md#interface-Change) | class | ×1 | ×4 | Operations over the workspace sources, or over ``edit(sources)`` (hand edits, deletions). | `src/lib/architecture_service.py:26-37` |
| [`ChatKind`](lib/workbench/prompts.py.md#interface-ChatKind) | constant | ×1 | ×2 |  | `src/lib/workbench/prompts.py:9` |
| [`ChatUploads`](lib/attachments.py.md#interface-ChatUploads) | class | ×1 | ×3 | The files uploaded into one chat. A filename that would escape the chat's prefix raises InvalidStorageKey. | `src/lib/attachments.py:110-228` |
| [`ClipboardError`](lib/neovim_session.py.md#interface-ClipboardError) | class | ×1 | ×1 | The clipboard could not be read, Neovim shows the message. | `src/lib/neovim_session.py:121-122` |
| [`DRAWING`](lib/storage_namespace.py.md#interface-DRAWING) | constant | ×1 | ×1 |  | `src/lib/storage_namespace.py:19` |
| [`DecidedEntry`](lib/decision_asks.py.md#interface-DecidedEntry) | class | ×1 | ×5 |  | `src/lib/decision_asks.py:191-198` |
| [`DocumentScope`](lib/document_service.py.md#interface-DocumentScope) | class | ×1 | ×5 | The notes collection (empty slug) or one project's documents: where its files are stored and how they are referenced. | `src/lib/document_service.py:51-111` |
| [`EVENT_KEYS`](lib/changes.py.md#interface-EVENT_KEYS) | constant | ×1 | ×1 |  | `src/lib/changes.py:15` |
| [`Entity`](lib/canvas_store.py.md#interface-Entity) | constant | ×1 | ×1 |  | `src/lib/canvas_store.py:23` |
| [`Entry`](lib/data_store.py.md#interface-Entry) | class | ×1 | ×2 | Listing item. `size` and `revision` are None for directories, `modified` (last write) is set for files where it is… | `src/lib/data_store.py:45-51` |
| [`FactoryCallError`](lib/factory_cli.py.md#interface-FactoryCallError) | class | ×1 | ×1 | The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence, `detail`… | `src/lib/factory_cli.py:70-78` |
| [`FactoryChanges`](lib/factory_changes.py.md#interface-FactoryChanges) | class | ×1 | ×3 | The shared watch of the factory's state: `listen` registers a callback run once per notice on the event loop. | `src/lib/factory_changes.py:113-189` |
| [`FactoryPluginMissing`](lib/factory_cli.py.md#interface-FactoryPluginMissing) | class | ×1 | ×1 | No factory CLI could be started: the message names the command and where the factory comes from. | `src/lib/factory_cli.py:66-67` |
| [`FileWatcher`](lib/file_watch.py.md#interface-FileWatcher) | class | ×1 | ×2 | Reports changed paths to *on_change* for one watch set that `replace` swaps as a whole. | `src/lib/file_watch.py:53-120` |
| [`GRAPH`](lib/storage_namespace.py.md#interface-GRAPH) | constant | ×1 | ×1 |  | `src/lib/storage_namespace.py:20` |
| [`ImportedThread`](lib/thread_imports.py.md#interface-ImportedThread) | class | ×1 | ×3 | One import; `archived` is the read-only thread's own state (continuable threads archive in the engine). | `src/lib/thread_imports.py:38-65` |
| [`InvalidCanvasMutation`](lib/canvas_store.py.md#interface-InvalidCanvasMutation) | class | ×1 | ×1 | A mutation would violate the canvas's ID-keyed entity invariant. | `src/lib/canvas_store.py:45-46` |
| [`InvalidCanvasSnapshot`](lib/canvas_store.py.md#interface-InvalidCanvasSnapshot) | class | ×1 | ×1 | A stored canvas cannot be safely materialized as a mutation target. | `src/lib/canvas_store.py:41-42` |
| [`InvalidDocumentName`](lib/document_service.py.md#interface-InvalidDocumentName) | class | ×1 | ×1 | A rename target without a usable file name. | `src/lib/document_service.py:41-42` |
| [`KeyedLocks`](lib/async_utils.py.md#interface-KeyedLocks) | class | ×1 | ×2 | One `asyncio.Lock` per key, forgotten once nobody holds or waits for it. | `src/lib/async_utils.py:22-32` |
| [`Kind`](lib/share_links.py.md#interface-Kind) | constant | ×1 | ×4 |  | `src/lib/share_links.py:33` |
| [`Kind`](lib/workbench/__init__.py.md#interface-Kind) | constant | ×1 | ×5 |  | `src/lib/workbench/__init__.py:23` |
| [`Link`](lib/workbench/links.py.md#interface-Link) | class | ×1 | ×3 | The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path. | `src/lib/workbench/links.py:40-62` |
| [`MINERU`](lib/storage_namespace.py.md#interface-MINERU) | constant | ×1 | ×1 |  | `src/lib/storage_namespace.py:26` |
| [`MutationKind`](lib/canvas_store.py.md#interface-MutationKind) | constant | ×1 | ×1 |  | `src/lib/canvas_store.py:24` |
| [`NeovimSession`](lib/neovim_session.py.md#interface-NeovimSession) | class | ×1 | ×6 | One `nvim` process in a PTY, editing temporary copies of documents. | `src/lib/neovim_session.py:195-534` |
| [`NewAsk`](lib/decision_asks.py.md#interface-NewAsk) | class | ×1 | ×1 |  | `src/lib/decision_asks.py:98-122` |
| [`NewDecided`](lib/decision_asks.py.md#interface-NewDecided) | class | ×1 | ×1 |  | `src/lib/decision_asks.py:160-170` |
| [`OpenedWorkspace`](lib/thread_workspaces.py.md#interface-OpenedWorkspace) | class | ×1 | ×1 | A workspace opened for a thread about to start, with the context file that tells its agent so. | `src/lib/thread_workspaces.py:267-277` |
| [`OutcomeState`](lib/thread_secrets.py.md#interface-OutcomeState) | constant | ×1 | ×1 |  | `src/lib/thread_secrets.py:49` |
| [`OverruleRequest`](lib/decision_asks.py.md#interface-OverruleRequest) | class | ×1 | ×1 |  | `src/lib/decision_asks.py:173-181` |
| [`PDFS`](lib/storage_namespace.py.md#interface-PDFS) | constant | ×1 | ×2 |  | `src/lib/storage_namespace.py:25` |
| [`PREVIEW_PORTS`](lib/factory_preview.py.md#interface-PREVIEW_PORTS) | constant | ×1 | ×1 |  | `src/lib/factory_preview.py:69` |
| [`ParentDiverged`](lib/chat_store.py.md#interface-ParentDiverged) | class | ×1 | ×1 | The parent chat gained pairs after the branch point, so a merge would interleave histories. | `src/lib/chat_store.py:22-23` |
| [`PluginHost`](lib/plugins.py.md#interface-PluginHost) | class | ×1 | ×1 | Starts, watches and stops the servers of the plugins in use. Lives on the event loop. | `src/lib/plugins.py:318-444` |
| [`PostgresDataStore`](lib/postgres_data_store.py.md#interface-PostgresDataStore) | class | ×1 | ×2 | A document store permanently scoped to one authenticated user. | `src/lib/postgres_data_store.py:27-304` |
| [`PostgresFileRootRepository`](lib/file_roots_repository.py.md#interface-PostgresFileRootRepository) | class | ×1 | ×1 | The registry is ``vault_roots`` rows for one authenticated user. | `src/lib/file_roots_repository.py:21-57` |
| [`PostgresKeyRelocator`](lib/project_rename.py.md#interface-PostgresKeyRelocator) | class | ×1 | ×1 | Relocates stored documents of one user, rewriting every reference to them in a single Postgres transaction. | `src/lib/project_rename.py:263-317` |
| [`PostgresProjectRenamer`](lib/project_rename.py.md#interface-PostgresProjectRenamer) | class | ×1 | ×2 | Renames projects of one user in a single Postgres transaction over documents, assets and canvas mutations. | `src/lib/project_rename.py:191-260` |
| [`Preview`](lib/factory_preview.py.md#interface-Preview) | class | ×1 | ×4 | A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail. | `src/lib/factory_preview.py:113-118` |
| [`PreviewNotConfigured`](lib/factory_preview.py.md#interface-PreviewNotConfigured) | class | ×1 | ×1 | The workspace's `factory.yaml` has no `preview` section. | `src/lib/factory_preview.py:99-100` |
| [`ProjectExists`](lib/project_store.py.md#interface-ProjectExists) | class | ×1 | ×1 | A new project's directory is already taken. | `src/lib/project_store.py:28-29` |
| [`ProjectNotFound`](lib/document_service.py.md#interface-ProjectNotFound) | class | ×1 | ×1 | A project scope names a project the catalog does not have. | `src/lib/document_service.py:37-38` |
| [`PtyProcess`](lib/pty_process.py.md#interface-PtyProcess) | class | ×1 | ×3 | One process in its own session on a PTY. | `src/lib/pty_process.py:39-140` |
| [`ROLE_NAME_PATTERN`](lib/thread_configs.py.md#interface-ROLE_NAME_PATTERN) | constant | ×1 | ×1 |  | `src/lib/thread_configs.py:29` |
| [`Released`](lib/references.py.md#interface-Released) | class | ×1 | ×1 | What a delete let go of, cleaned up by `References.release` once the delete committed. | `src/lib/references.py:172-186` |
| [`RemoteJupyterHost`](lib/jupyter_service.py.md#interface-RemoteJupyterHost) | class | ×1 | ×6 | `JupyterHost` in the Jupyter service, safe to call from any thread. | `src/lib/jupyter_service.py:62-161` |
| [`RemotePluginHost`](lib/plugin_service.py.md#interface-RemotePluginHost) | class | ×1 | ×1 | `PluginHost` in the plugin service. Lives on the event loop. | `src/lib/plugin_service.py:37-93` |
| [`ReviewLimitReached`](lib/thread_workspaces.py.md#interface-ReviewLimitReached) | class | ×1 | ×1 | The agent had its `MAX_REVIEWS` reviews since the user last had a say. | `src/lib/thread_workspaces.py:136-142` |
| [`RoleName`](lib/thread_configs.py.md#interface-RoleName) | constant | ×1 | ×1 |  | `src/lib/thread_configs.py:30` |
| [`SYS_OCR_TEXT_EXTRACTION`](lib/prompts/non_user_prompts.py.md#interface-SYS_OCR_TEXT_EXTRACTION) | constant | ×1 | ×1 |  | `src/lib/prompts/non_user_prompts.py:57-77` |
| [`SandboxRunner`](lib/agent_sandbox_adapter.py.md#interface-SandboxRunner) | class | ×1 | ×2 |  | `src/lib/agent_sandbox_adapter.py:15-18` |
| [`SandboxRuntimeState`](lib/sandbox_service.py.md#interface-SandboxRuntimeState) | class | ×1 | ×1 | Per-slot locks and the asset lock of this process. | `src/lib/sandbox_service.py:104-110` |
| [`SecretHandleUnusable`](lib/thread_secrets.py.md#interface-SecretHandleUnusable) | class | ×1 | ×1 | The thread's request holds no reference to fetch: still open, declined, or answered with a value. | `src/lib/thread_secrets.py:56-57` |
| [`SecretNameUnknown`](lib/secret_allow_list.py.md#interface-SecretNameUnknown) | class | ×1 | ×1 | The name is not on the allow list. | `src/lib/secret_allow_list.py:31-32` |
| [`SecretRequest`](lib/thread_secrets.py.md#interface-SecretRequest) | class | ×1 | ×1 |  | `src/lib/thread_secrets.py:69-73` |
| [`SessionLinks`](lib/workbench/links.py.md#interface-SessionLinks) | class | ×1 | ×4 | One user's thread links (`WORKBENCH_CHATS`). | `src/lib/workbench/links.py:65-164` |
| [`ShareGrant`](lib/share_links.py.md#interface-ShareGrant) | class | ×1 | ×10 | What a live secret grants: its owner's resource, acted on with the owner's authority. | `src/lib/share_links.py:84-88` |
| [`ShareTarget`](lib/share_links.py.md#interface-ShareTarget) | class | ×1 | ×2 | One shareable resource of a user: a document key or an asset path. | `src/lib/share_links.py:64-80` |
| [`ShareTargetNotFound`](lib/share_links.py.md#interface-ShareTargetNotFound) | class | ×1 | ×1 | The owner has no such resource to share. | `src/lib/share_links.py:38-39` |
| [`Snapshot`](lib/architecture_workspace.py.md#interface-Snapshot) | class | ×1 | ×1 | Workspace contents plus the revisions a commit must still match. | `src/lib/architecture_workspace.py:64-72` |
| [`StatusLine`](lib/thread_tool_status.py.md#interface-StatusLine) | class | ×1 | ×1 |  | `src/lib/thread_tool_status.py:41-45` |
| [`ThreadSecrets`](lib/thread_secrets.py.md#interface-ThreadSecrets) | class | ×1 | ×3 | The secret requests of every thread; callers check thread ownership themselves (`lib.thread_owners`). | `src/lib/thread_secrets.py:84-217` |
| [`ThreadToolStatus`](lib/thread_tool_status.py.md#interface-ThreadToolStatus) | class | ×1 | ×3 | Every thread's tool-server status lines and notices; callers check thread ownership themselves. | `src/lib/thread_tool_status.py:60-109` |
| [`ThreadUiParts`](lib/thread_ui_parts.py.md#interface-ThreadUiParts) | class | ×1 | ×3 | The UI-only parts of every thread; callers check thread ownership themselves (`lib.thread_owners`). | `src/lib/thread_ui_parts.py:53-143` |
| [`ToolContext`](lib/tool_context.py.md#interface-ToolContext) | class | ×1 | ×1 | Provide one tool call with request-owned dependencies. | `src/lib/tool_context.py:31-44` |
| [`ToolOptions`](lib/tool_context.py.md#interface-ToolOptions) | class | ×1 | ×2 | Hold the per-request settings the browser already owns. | `src/lib/tool_context.py:16-27` |
| [`UsageUnavailable`](lib/provider_usage.py.md#interface-UsageUnavailable) | class | ×1 | ×1 | pi-host did not answer, or answered something unreadable, and no provider has a recent report. | `src/lib/provider_usage.py:34-35` |
| [`UserSettings`](lib/user_settings.py.md#interface-UserSettings) | class | ×1 | ×5 | Every per-user setting; None means unset, the frontend's default applies. | `src/lib/user_settings.py:38-56` |
| [`View`](lib/share_links.py.md#interface-View) | constant | ×1 | ×1 |  | `src/lib/share_links.py:35` |
| [`WorkspacePreview`](lib/workspace_preview.py.md#interface-WorkspacePreview) | class | ×1 | ×1 | A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`). | `src/lib/workspace_preview.py:79-90` |
| [`WorkspaceTargets`](lib/thread_workspaces.py.md#interface-WorkspaceTargets) | class | ×1 | ×1 | The branches a workspace can fork from and land on; `current` is the checkout's own, preselected. | `src/lib/thread_workspaces.py:259-263` |
| [`aiter_in_thread`](lib/async_utils.py.md#interface-aiter_in_thread) | function | ×1 | ×1 | Iterate a blocking iterable, pulling each item in a worker thread. | `src/lib/async_utils.py:15-19` |
| [`annotation_canvas`](lib/references.py.md#interface-annotation_canvas) | function | ×1 | ×1 | The annotation canvas key of the PDF with *sha256*, created empty on first use, recording the *host* file opened with… | `src/lib/references.py:154-168` |
| [`architecture_prefix`](lib/storage_namespace.py.md#interface-architecture_prefix) | function | ×1 | ×1 | One LikeC4 workspace per project: its `.c4` sources plus `.likec4/` saved layouts. | `src/lib/storage_namespace.py:91-93` |
| [`attach_host_file`](lib/attachments.py.md#interface-attach_host_file) | function | ×1 | ×1 | A mounted *file* as a live reference: a PDF with its cached markdown, anything else with its UTF-8 text. | `src/lib/attachments.py:81-88` |
| [`attach_library_pdf`](lib/attachments.py.md#interface-attach_library_pdf) | function | ×1 | ×1 | A library PDF key (`PDFs/&lt;name>`, what older chats stored) with its cached markdown. Raises StorageNotFoundError. | `src/lib/attachments.py:91-101` |
| [`build_tree`](lib/file_walk.py.md#interface-build_tree) | function | ×1 | ×1 | Folder and file nodes below *directory*, folders without listed files pruned. | `src/lib/file_walk.py:130-142` |
| [`close_postgres_pool`](lib/postgres_pool.py.md#interface-close_postgres_pool) | function | ×1 | ×1 | Release database connections during backend shutdown. | `src/lib/postgres_pool.py:29-34` |
| [`database_url`](lib/db_schema.py.md#interface-database_url) | function | ×1 | ×2 | Return an explicit URL or the required runtime configuration value. | `src/lib/db_schema.py:40-47` |
| [`document_folder`](lib/workbench/__init__.py.md#interface-document_folder) | function | ×1 | ×3 | The folder of document *stem* of project *slug*, ValueError for an empty, nested or hidden segment or a control… | `src/lib/workbench/__init__.py:46-48` |
| [`document_meta`](lib/document_library.py.md#interface-document_meta) | function | ×1 | ×2 | Describe a document for the API: path (logical key, or absolute for a FileRoots reference), name, MIME. | `src/lib/document_library.py:19-22` |
| [`find_grant`](lib/share_links.py.md#interface-find_grant) | function | ×1 | ×2 | What a live secret grants, None for an unknown, rotated or revoked one. | `src/lib/share_links.py:134-147` |
| [`get_preview`](lib/factory_preview.py.md#interface-get_preview) | function | ×1 | ×1 | The preview of *task_id*, None when none was started or it was stopped. | `src/lib/factory_preview.py:459-468` |
| [`head_cursor`](lib/changes.py.md#interface-head_cursor) | function | ×1 | ×1 | Return this user's highest change sequence, 0 before their first change. | `src/lib/changes.py:84-87` |
| [`holds_root_document`](lib/latex.py.md#interface-holds_root_document) | function | ×1 | ×1 | Whether *folder* itself holds a root `.tex` document, so it is a LaTeX project folder. | `src/lib/latex.py:348-350` |
| [`kill_all_mineru_servers`](lib/mineru.py.md#interface-kill_all_mineru_servers) | function | ×1 | ×1 | Set the cancel flag and stop every registered server. | `src/lib/mineru.py:30-40` |
| [`kind_directory`](lib/workbench/__init__.py.md#interface-kind_directory) | function | ×1 | ×3 | The folder of every *kind* document, where their chats run unless they have a project folder of their own. | `src/lib/workbench/__init__.py:41-43` |
| [`latest_changes`](lib/changes.py.md#interface-latest_changes) | function | ×1 | ×1 | Return this user's latest change per resource after `since`, oldest first, keyed by `EVENT_KEYS`. | `src/lib/changes.py:61-81` |
| [`library_markdown`](lib/storage_namespace.py.md#interface-library_markdown) | function | ×1 | ×1 | MinerU markdown extracted from the library PDF with *stem*. | `src/lib/storage_namespace.py:80-82` |
| [`library_pdf`](lib/storage_namespace.py.md#interface-library_pdf) | function | ×1 | ×1 | A PDF in the user's shared library. | `src/lib/storage_namespace.py:70-72` |
| [`list_directories`](lib/host_access.py.md#interface-list_directories) | function | ×1 | ×1 | Resolve *path* (`~` expanded) and list its subdirectory names, hidden ones included. | `src/lib/host_access.py:68-79` |
| [`main_checkout`](lib/git.py.md#interface-main_checkout) | function | ×1 | ×1 | The primary checkout of the repository whose work tree holds *directory*, None outside a work tree. | `src/lib/git.py:57-69` |
| [`mime_for`](lib/mime.py.md#interface-mime_for) | function | ×1 | ×3 | Best-effort MIME for a document path: PDF and registered types by suffix, everything else is text. | `src/lib/mime.py:9-18` |
| [`new_folder`](lib/workbench/__init__.py.md#interface-new_folder) | function | ×1 | ×2 | Create *folder* with its missing parents. When the block raises, the topmost folder it created is removed with… | `src/lib/workbench/__init__.py:52-61` |
| [`normalize_canvas_key`](lib/canvas_store.py.md#interface-normalize_canvas_key) | function | ×1 | ×1 | Return a logical canvas key, rejecting paths outside document storage. | `src/lib/canvas_store.py:83-91` |
| [`project_document`](lib/storage_namespace.py.md#interface-project_document) | function | ×1 | ×1 |  | `src/lib/storage_namespace.py:50-51` |
| [`provider_usage`](lib/provider_usage.py.md#interface-provider_usage) | function | ×1 | ×1 | Usage per provider, the shape the route returns as is. | `src/lib/provider_usage.py:123-161` |
| [`providers_for_ui`](lib/model_provider_store.py.md#interface-providers_for_ui) | function | ×1 | ×1 | The stored catalog plus the OpenAI default when `OPENAI_API_KEY` is set. | `src/lib/model_provider_store.py:44-48` |
| [`read_text`](lib/data_store.py.md#interface-read_text) | function | ×1 | ×1 |  | `src/lib/data_store.py:101-103` |
| [`read_text_or_none`](lib/attachments.py.md#interface-read_text_or_none) | function | ×1 | ×1 | The UTF-8 text of *path* (universal newlines), `None` when it is not valid UTF-8. | `src/lib/attachments.py:52-57` |
| [`render_theme_css`](lib/os_theme.py.md#interface-render_theme_css) | function | ×1 | ×1 | CSS overriding the fallback scheme, or None when there is no usable palette file. | `src/lib/os_theme.py:16-28` |
| [`require_project`](lib/architecture_service.py.md#interface-require_project) | function | ×1 | ×3 | Raise ``ArchitectureNotFound`` unless *slug* is one of the user's projects. | `src/lib/architecture_service.py:40-45` |
| [`reset_cancel`](lib/mineru.py.md#interface-reset_cancel) | function | ×1 | ×1 |  | `src/lib/mineru.py:43-44` |
| [`resolve_chat_image_paths`](lib/image_paths.py.md#interface-resolve_chat_image_paths) | function | ×1 | ×1 | Load chat upload images, optionally downscaled to 2048 tokens. Missing files are skipped. | `src/lib/image_paths.py:38-50` |
| [`resolve_sandbox_prompt_images`](lib/image_paths.py.md#interface-resolve_sandbox_prompt_images) | function | ×1 | ×1 | Read only this user's chat uploads for the workspace agent. | `src/lib/image_paths.py:29-35` |
| [`resolve_user`](lib/identity_store.py.md#interface-resolve_user) | function | ×1 | ×1 | Return the user owning *login*, registering the user and *device_id* when new, reassigned or not seen recently. | `src/lib/identity_store.py:17-49` |
| [`restore_library_image`](lib/attachment_materialize.py.md#interface-restore_library_image) | function | ×1 | ×1 | Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy. | `src/lib/attachment_materialize.py:75-92` |
| [`seed_prompts`](lib/prompt_store.py.md#interface-seed_prompts) | function | ×1 | ×1 | Initialize editable prompts once from the shipped defaults. | `src/lib/prompt_store.py:45-61` |
| [`split_source_path`](lib/architecture_workspace.py.md#interface-split_source_path) | function | ×1 | ×1 | ``("shop", "backend/api.c4")`` for the logical path ``graph/shop/backend/api.c4``, else None. | `src/lib/architecture_workspace.py:56-60` |
| [`start_preview`](lib/factory_preview.py.md#interface-start_preview) | function | ×1 | ×1 | Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it… | `src/lib/factory_preview.py:292-308` |
| [`stop_preview`](lib/factory_preview.py.md#interface-stop_preview) | function | ×1 | ×1 | End the preview of *task_id*: its process groups (SIGTERM, then SIGKILL), its database, its directory. | `src/lib/factory_preview.py:471-480` |
| [`stream_chat_with_tools`](lib/tools.py.md#interface-stream_chat_with_tools) | function | ×1 | ×1 | Stream one optional tool call and the answer, each call bound to *context* with its id. | `src/lib/tools.py:230-250` |
| [`suffix_of`](lib/workbench/__init__.py.md#interface-suffix_of) | function | ×1 | ×2 | The file suffix of a new document of *kind*. | `src/lib/workbench/__init__.py:36-38` |
| [`upgrade`](lib/db_schema.py.md#interface-upgrade) | function | ×1 | ×1 | Apply each unapplied step in a single transaction. | `src/lib/db_schema.py:85-104` |
| [`walk_files`](lib/file_walk.py.md#interface-walk_files) | function | ×1 | ×1 | Yield listed files below *base*, skipping ignored entries and not following directory symlinks. | `src/lib/file_walk.py:120-127` |

**`FileRoots`** · `src/lib/file_roots.py:34-260` · class · ×14 files · ×72 uses

```python
class FileRoots
```

All access to the user's file-root roots goes through this class.

**`AssetStore`** · `src/lib/asset_store.py:51-186` · class · ×8 files · ×29 uses

```python
class AssetStore
```

A binary asset store permanently scoped to one authenticated user.

**`ProjectStore`** · `src/lib/project_store.py:66-365` · class · ×8 files · ×32 uses

```python
class ProjectStore
```

Owns all project-catalog reads/writes, slug generation, kanban CRUD, and tab management.

**`get_postgres_pool`** · `src/lib/postgres_pool.py:14-26` · function · ×8 files · ×24 uses

```python
def get_postgres_pool() -> ConnectionPool
```

Return the process-wide connection pool for Postgres storage.

**`DiskFiles`** · `src/lib/disk_files.py:18-46` · class · ×5 files · ×8 uses

```python
class DiskFiles
```

Creates and overwrites files under the file roots and records the change.

**`StorageNotFoundError`** · `src/lib/data_store.py:29-30` · class · ×5 files · ×9 uses

```python
class StorageNotFoundError(StorageError, FileNotFoundError)
```

A requested storage key does not exist.

**`UpstreamUnavailable`** · `src/lib/upstream.py:25-26` · class · ×5 files · ×6 uses

```python
class UpstreamUnavailable(Exception)
```

The upstream service does not answer.

**`ArchitectureStore`** · `src/lib/architecture_workspace.py:158-247` · class · ×4 files · ×9 uses

```python
class ArchitectureStore
```

Reads and commits the workspace rooted at one location of *files*.

**`DataStore`** · `src/lib/data_store.py:64-98` · class · ×4 files · ×27 uses

```python
class DataStore(ByteStore, Protocol)
```

Key-addressed byte store. A stale `expected` revision raises StorageConflictError.

**`GitError`** · `src/lib/git.py:32-33` · class · ×4 files · ×4 uses

```python
class GitError(RuntimeError)
```

A git command failed, with git's own message (or the timeout/OS error).

**`InvalidStorageKey`** · `src/lib/data_store.py:33-34` · class · ×4 files · ×6 uses

```python
class InvalidStorageKey(ValueError)
```

A caller supplied an absolute or traversal-containing storage key.

**`ModelProviderStore`** · `src/lib/model_provider_store.py:147-226` · class · ×4 files · ×7 uses

```python
class ModelProviderStore
```

Persists the editable provider catalog, defaults and tab order in the ``model`` namespace.

**`StorageConflictError`** · `src/lib/data_store.py:25-26` · class · ×4 files · ×6 uses

```python
class StorageConflictError(StorageError)
```

A file changed after the caller read the revision it is trying to save.

**`ThreadImports`** · `src/lib/thread_imports.py:68-107` · class · ×4 files · ×10 uses

```python
class ThreadImports
```

The `imported_threads` record of every user; ownership stays with `lib.thread_owners`.

**`ThreadNotOwned`** · `src/lib/thread_owners.py:70-71` · class · ×4 files · ×8 uses

```python
class ThreadNotOwned(LookupError)
```

The user does not own the thread, or no such thread is registered.

**`ThreadOwners`** · `src/lib/thread_owners.py:83-190` · class · ×4 files · ×16 uses

```python
class ThreadOwners
```

One user's view of thread ownership.

**`ArchitectureError`** · `src/lib/architecture_workspace.py:48-49` · class · ×3 files · ×3 uses

```python
class ArchitectureError(ValueError)
```

A request the workspace cannot honour.

**`CanvasMutationStore`** · `src/lib/canvas_store.py:185-285` · class · ×3 files · ×9 uses

```python
class CanvasMutationStore
```

Serialize one user's canvas mutations and materialize them atomically.

**`ChatCleanup`** · `src/lib/chat_cleanup.py:13-33` · class · ×3 files · ×6 uses

```python
class ChatCleanup
```

Runs a chat-deleting store call, then releases what it deleted and clears each deleted chat's sandbox state.

**`PluginNotFound`** · `src/lib/plugins.py:55-56` · class · ×3 files · ×4 uses

```python
class PluginNotFound(LookupError)
```

No such plugin, or it has no page.

**`References`** · `src/lib/references.py:247-452` · class · ×3 files · ×6 uses

```python
class References
```

One user's references, and the release of derived data nothing uses any more.

**`Relocate`** · `src/lib/document_service.py:25` · constant · ×3 files · ×5 uses

```python
Relocate
```

**`ThreadConfig`** · `src/lib/thread_configs.py:67-73` · class · ×3 files · ×8 uses

```python
class ThreadConfig(BaseModel)
```

A thread's role (file `roles/<role>.role.md`) and its deviations.

**`UserScope`** · `src/lib/changes.py:25-58` · class · ×3 files · ×16 uses

```python
class UserScope
```

One authenticated user (and the device acting for them) over the shared connection pool.

**`WorkspaceEnded`** · `src/lib/thread_workspaces.py:118-119` · class · ×3 files · ×4 uses

```python
class WorkspaceEnded(Exception)
```

The thread's workspace ended and no turn or `!` command can start now; the message says why.

**`pdf_stem`** · `src/lib/storage_namespace.py:75-77` · function · ×3 files · ×3 uses

```python
def pdf_stem(name: str) -> str
```

*name* without a case-insensitive `.pdf` suffix, the stem its MinerU output is keyed by.

**`stop_owned`** · `src/lib/process_owner.py:102-105` · function · ×3 files · ×3 uses

```python
def stop_owned() -> list[int]
```

SIGKILL what is left of this process's marked children and their descendants, for its end, return their pids.

**`sync_pdf`** · `src/lib/attachments.py:72-78` · function · ×3 files · ×4 uses

```python
def sync_pdf(assets: AssetStore, name: str, content: bytes, on_markdown: OnMarkdown | None = None) -> str | None
```

Sync a PDF into the shared library and queue its extraction, returning the parsed markdown when already cached.

*on_markdown* receives the markdown once it is cached, see `materialize`.

**`validate_key`** · `src/lib/data_store.py:127-144` · function · ×3 files · ×4 uses

```python
def validate_key(key: str, *, allow_empty: bool = False) -> str
```

Normalize a logical key and reject paths outside the storage root.

**`ArchitectureNotFound`** · `src/lib/architecture_workspace.py:52-53` · class · ×2 files · ×2 uses

```python
class ArchitectureNotFound(ArchitectureError, FileNotFoundError)
```

The project has no architecture workspace yet.

**`Asset`** · `src/lib/asset_store.py:40-48` · class · ×2 files · ×3 uses

```python
class Asset
```

**`AttachResult`** · `src/lib/attachments.py:35-41` · class · ×2 files · ×6 uses

```python
class AttachResult(BaseModel)
```

**`CanvasBatch`** · `src/lib/canvas_store.py:70-80` · class · ×2 files · ×5 uses

```python
class CanvasBatch
```

**`ChatStore`** · `src/lib/chat_store.py:70-509` · class · ×2 files · ×15 uses

```python
class ChatStore
```

Owns all chat-file reads, writes, deletes, branching, merging, and indexing.

**`ContractModel`** · `src/lib/pi_host.py:80-83` · class · ×2 files · ×48 uses

```python
class ContractModel(BaseModel)
```

pi-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes).

**`Deviations`** · `src/lib/thread_configs.py:41-64` · class · ×2 files · ×4 uses

```python
class Deviations(BaseModel)
```

A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`.

**`DocumentNameConflict`** · `src/lib/document_service.py:33-34` · class · ×2 files · ×2 uses

```python
class DocumentNameConflict(Exception)
```

Another document already has the destination name.

**`DocumentNotFound`** · `src/lib/document_service.py:29-30` · class · ×2 files · ×3 uses

```python
class DocumentNotFound(Exception)
```

The document is unknown, outside the scope it was named in, or not stored.

**`FactoryTaskRef`** · `src/lib/factory_task_code.py:31-39` · class · ×2 files · ×3 uses

```python
class FactoryTaskRef
```

What locates a task's code: its core view and the target branch of its timeline.

**`FollowUpPending`** · `src/lib/thread_workspaces.py:145-149` · class · ×2 files · ×3 uses

```python
class FollowUpPending(Exception)
```

The workspace has a pending follow-up: no review or landing starts until it is done.

**`KernelRef`** · `src/lib/jupyter.py:149-151` · class · ×2 files · ×4 uses

```python
class KernelRef(BaseModel)
```

**`KernelSpecList`** · `src/lib/jupyter.py:144-146` · class · ×2 files · ×4 uses

```python
class KernelSpecList(BaseModel)
```

**`NOTE`** · `src/lib/storage_namespace.py:17` · constant · ×2 files · ×2 uses

```python
NOTE
```

**`NoThreadWorkspace`** · `src/lib/thread_workspaces.py:114-115` · class · ×2 files · ×4 uses

```python
class NoThreadWorkspace(Exception)
```

The thread works in no workspace.

**`NoticeLevel`** · `src/lib/thread_tool_status.py:37` · constant · ×2 files · ×2 uses

```python
NoticeLevel
```

**`Plugin`** · `src/lib/plugins.py:64-71` · class · ×2 files · ×4 uses

```python
class Plugin
```

**`PluginFailed`** · `src/lib/plugins.py:59-60` · class · ×2 files · ×3 uses

```python
class PluginFailed(Exception)
```

The plugin's own failure: its server does not start or ended, its page does not compile, its action raised.

**`PreviewError`** · `src/lib/factory_preview.py:95-96` · class · ×2 files · ×2 uses

```python
class PreviewError(RuntimeError)
```

A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why.

**`PromptStore`** · `src/lib/prompt_store.py:64-157` · class · ×2 files · ×3 uses

```python
class PromptStore
```

Reads, resolves, and manages stored prompt definitions. The library is read on first use.

**`SandboxService`** · `src/lib/sandbox_service.py:168-493` · class · ×2 files · ×4 uses

```python
class SandboxService
```

Architecture & Behavior.

Invocation:
    Materialize Gigachad workspace bytes, then call the native sandbox seam.
Persistence:
    Persist a run's workspace snapshot, outputs and record when it returns.
Safety:
    Contain native failures, remove restore files, and release every native run.

**`SecretReferenceRefused`** · `src/lib/thread_secrets.py:60-61` · class · ×2 files · ×2 uses

```python
class SecretReferenceRefused(ValueError)
```

A reference that cannot be used: malformed, of another scheme, or not resolvable now.

**`SecretRequestNotFound`** · `src/lib/thread_secrets.py:52-53` · class · ×2 files · ×2 uses

```python
class SecretRequestNotFound(LookupError)
```

No such request for the thread, or it is not in the state the operation needs.

**`ShareLinks`** · `src/lib/share_links.py:96-131` · class · ×2 files · ×5 uses

```python
class ShareLinks
```

The owner's side: create, inspect and revoke the links of their own resources.

**`TaskCodeUnavailable`** · `src/lib/factory_task_code.py:42-43` · class · ×2 files · ×2 uses

```python
class TaskCodeUnavailable(LookupError)
```

The task's code or its base cannot be found any more (or yet).

**`TaskDiff`** · `src/lib/factory_task_code.py:54-59` · class · ×2 files · ×2 uses

```python
class TaskDiff(BaseModel)
```

**`ThreadConfigs`** · `src/lib/thread_configs.py:76-137` · class · ×2 files · ×5 uses

```python
class ThreadConfigs
```

The configuration record of every thread; callers check thread ownership themselves.

**`ThreadWorkspace`** · `src/lib/thread_workspaces.py:236-256` · class · ×2 files · ×3 uses

```python
class ThreadWorkspace(BaseModel)
```

A thread's factory workspace: its branch, its folder (None once released) and its state.

**`ToolNotice`** · `src/lib/thread_tool_status.py:49-57` · class · ×2 files · ×2 uses

```python
class ToolNotice
```

A notice of a thread's tool server; `notice_id` is unique per notice, `action` harness-bridge's `NoticeAction`.

**`UiPart`** · `src/lib/thread_ui_parts.py:43-50` · class · ×2 files · ×2 uses

```python
class UiPart
```

One tool call's output for people; `tool_call_id` is the harness's id of the call, where it sent one.

**`UpstreamContractError`** · `src/lib/upstream.py:29-30` · class · ×2 files · ×5 uses

```python
class UpstreamContractError(Exception)
```

The upstream service answered with a shape the adapter does not know.

**`UpstreamRequestFailed`** · `src/lib/upstream.py:33-38` · class · ×2 files · ×4 uses

```python
class UpstreamRequestFailed(Exception)
```

The upstream service refused the request, `status` and `message` are its own.

**`UserSettingsStore`** · `src/lib/user_settings.py:72-92` · class · ×2 files · ×5 uses

```python
class UserSettingsStore
```

One user's settings.

**`WorkspaceBusy`** · `src/lib/thread_workspaces.py:129-133` · class · ×2 files · ×3 uses

```python
class WorkspaceBusy(Exception)
```

The workspace's state allows no review or merge now; the message names the state.

**`forwardable_headers`** · `src/lib/upstream.py:63-66` · function · ×2 files · ×2 uses

```python
def forwardable_headers(headers: Iterable[tuple[str, str]], dropped: frozenset[str] = frozenset()) -> list[tuple[str, str]]
```

*headers* of a proxied message without the hop-by-hop fields and the lowercase names in *dropped*.

**`is_neovim_installed`** · `src/lib/neovim_session.py:86-89` · function · ×2 files · ×2 uses

```python
def is_neovim_installed() -> bool
```

`nvim` on PATH and a config (under `XDG_CONFIG_HOME`) to load.

**`kind_of`** · `src/lib/attachments.py:60-69` · function · ×2 files · ×4 uses

```python
def kind_of(name: str, mime: str = "") -> AttachmentKind
```

What an attachment is, by *mime* when given, else by the suffix of *name* alone.

**`kind_of`** · `src/lib/workbench/__init__.py:31-33` · function · ×2 files · ×2 uses

```python
def kind_of(path: str | Path) -> Kind | None
```

The workbench kind of *path* by its suffix, case-insensitive, None for a file the workbench does not edit.

**`project_states`** · `src/lib/project_store.py:58-63` · function · ×2 files · ×2 uses

```python
def project_states(pool: ConnectionPool, slugs: list[str]) -> list[tuple[str, dict[str, Any]]]
```

`(slug, state)` of the projects in *slugs*, of every user: for callers that know a folder, not whose project it is.

**`reap_orphans`** · `src/lib/process_owner.py:108-110` · function · ×2 files · ×2 uses

```python
def reap_orphans() -> list[int]
```

SIGKILL the processes of this user whose owner no longer runs (left behind by an earlier backend), return their pids.

**`task_diff`** · `src/lib/factory_task_code.py:146-154` · function · ×2 files · ×2 uses

```python
def task_diff(task: FactoryTaskRef) -> TaskDiff
```

The task's code against where it branched off its target, lockfiles last.

**`under`** · `src/lib/document_service.py:45-47` · function · ×2 files · ×3 uses

```python
def under(key: str, prefix: str) -> bool
```

Whether *key* is *prefix* itself or lies below it.

**`Access`** · `src/lib/share_links.py:34` · constant · ×1 files · ×3 uses

```python
Access
```

**`AgentSandboxRunnerAdapter`** · `src/lib/agent_sandbox_adapter.py:21-37` · class · ×1 files · ×1 uses

```python
class AgentSandboxRunnerAdapter
```

Bridge one application-lifetime native sandbox into asyncio.

**`AllowListRefused`** · `src/lib/secret_allow_list.py:27-28` · class · ×1 files · ×2 uses

```python
class AllowListRefused(ValueError)
```

The allow-list file is shared with group or others, or holds a malformed line or a repeated name.

**`AnswerRequest`** · `src/lib/decision_asks.py:125-137` · class · ×1 files · ×1 uses

```python
class AnswerRequest(_Request)
```

Exactly one of `option` (an index into the ask's options) or `text` (the owner's own answer).

**`ApplyResult`** · `src/lib/c4_service.py:44-47` · class · ×1 files · ×1 uses

```python
class ApplyResult(RenderResult)
```

**`Ask`** · `src/lib/decision_asks.py:146-157` · class · ×1 files · ×7 uses

```python
class Ask(_Model)
```

**`C4Model`** · `src/lib/c4_service.py:31-36` · class · ×1 files · ×1 uses

```python
class C4Model(BaseModel)
```

The model as the UI draws it; only its parse errors are read here, the rest passes through to the browser as is.

**`C4ServiceUnavailable`** · `src/lib/c4_service.py:19-20` · class · ×1 files · ×1 uses

```python
class C4ServiceUnavailable(RuntimeError)
```

The C4 service is not running or failed internally.

**`CanvasMutation`** · `src/lib/canvas_store.py:50-66` · class · ×1 files · ×1 uses

```python
class CanvasMutation
```

**`CanvasNotFound`** · `src/lib/canvas_store.py:37-38` · class · ×1 files · ×1 uses

```python
class CanvasNotFound(CanvasError)
```

The authenticated user does not own the requested canvas snapshot.

**`Change`** · `src/lib/architecture_service.py:26-37` · class · ×1 files · ×4 uses

```python
class Change
```

Operations over the workspace sources, or over ``edit(sources)`` (hand edits, deletions).

New top-level elements go into *file*. With *strict*, any parse error refuses the
change: hand edits must leave a model the diagram can show. Otherwise operations
only refuse errors they introduce.

**`ChatKind`** · `src/lib/workbench/prompts.py:9` · constant · ×1 files · ×2 uses

```python
ChatKind
```

**`ChatUploads`** · `src/lib/attachments.py:110-228` · class · ×1 files · ×3 uses

```python
class ChatUploads
```

The files uploaded into one chat. A filename that would escape the chat's prefix raises InvalidStorageKey.

**`ClipboardError`** · `src/lib/neovim_session.py:121-122` · class · ×1 files · ×1 uses

```python
class ClipboardError(RuntimeError)
```

The clipboard could not be read, Neovim shows the message.

**`DRAWING`** · `src/lib/storage_namespace.py:19` · constant · ×1 files · ×1 uses

```python
DRAWING
```

**`DecidedEntry`** · `src/lib/decision_asks.py:191-198` · class · ×1 files · ×5 uses

```python
class DecidedEntry(_Model)
```

**`DocumentScope`** · `src/lib/document_service.py:51-111` · class · ×1 files · ×5 uses

```python
class DocumentScope
```

The notes collection (empty slug) or one project's documents: where its files are stored and how they are referenced.

Notes are referenced by their location alone, a project additionally lists its files in its catalog entry.

**`EVENT_KEYS`** · `src/lib/changes.py:15` · constant · ×1 files · ×1 uses

```python
EVENT_KEYS
```

**`Entity`** · `src/lib/canvas_store.py:23` · constant · ×1 files · ×1 uses

```python
Entity
```

**`Entry`** · `src/lib/data_store.py:45-51` · class · ×1 files · ×2 uses

```python
class Entry
```

Listing item. `size` and `revision` are None for directories, `modified` (last write) is set for files where it is known.

**`FactoryCallError`** · `src/lib/factory_cli.py:70-78` · class · ×1 files · ×1 uses

```python
class FactoryCallError(RuntimeError)
```

The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence,
`detail` the core's structured hint when it gives one (`{"force": true}`: `force` would allow the refused removal).

**`FactoryChanges`** · `src/lib/factory_changes.py:113-189` · class · ×1 files · ×3 uses

```python
class FactoryChanges
```

The shared watch of the factory's state: `listen` registers a callback run once per notice on the event loop.

**`FactoryPluginMissing`** · `src/lib/factory_cli.py:66-67` · class · ×1 files · ×1 uses

```python
class FactoryPluginMissing(RuntimeError)
```

No factory CLI could be started: the message names the command and where the factory comes from.

**`FileWatcher`** · `src/lib/file_watch.py:53-120` · class · ×1 files · ×2 uses

```python
class FileWatcher
```

Reports changed paths to *on_change* for one watch set that `replace` swaps as a whole.

Every watch blocks a thread of its own, started here and never taken from the event loop's executor or anyio's shared
pool, which sync routes depend on. A watch ends within a polling step of its set being replaced or closed.

**`GRAPH`** · `src/lib/storage_namespace.py:20` · constant · ×1 files · ×1 uses

```python
GRAPH
```

**`ImportedThread`** · `src/lib/thread_imports.py:38-65` · class · ×1 files · ×3 uses

```python
class ImportedThread
```

One import; `archived` is the read-only thread's own state (continuable threads archive in the engine).

`synced_last_entry` is the original file's last entry time the engine copy holds; None when not known.

**`InvalidCanvasMutation`** · `src/lib/canvas_store.py:45-46` · class · ×1 files · ×1 uses

```python
class InvalidCanvasMutation(CanvasError)
```

A mutation would violate the canvas's ID-keyed entity invariant.

**`InvalidCanvasSnapshot`** · `src/lib/canvas_store.py:41-42` · class · ×1 files · ×1 uses

```python
class InvalidCanvasSnapshot(CanvasError)
```

A stored canvas cannot be safely materialized as a mutation target.

**`InvalidDocumentName`** · `src/lib/document_service.py:41-42` · class · ×1 files · ×1 uses

```python
class InvalidDocumentName(ValueError)
```

A rename target without a usable file name.

**`KeyedLocks`** · `src/lib/async_utils.py:22-32` · class · ×1 files · ×2 uses

```python
class KeyedLocks[K]
```

One `asyncio.Lock` per key, forgotten once nobody holds or waits for it.

**`Kind`** · `src/lib/share_links.py:33` · constant · ×1 files · ×4 uses

```python
Kind
```

**`Kind`** · `src/lib/workbench/__init__.py:23` · constant · ×1 files · ×5 uses

```python
Kind
```

**`Link`** · `src/lib/workbench/links.py:40-62` · class · ×1 files · ×3 uses

```python
class Link
```

The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path.

**`MINERU`** · `src/lib/storage_namespace.py:26` · constant · ×1 files · ×1 uses

```python
MINERU
```

**`MutationKind`** · `src/lib/canvas_store.py:24` · constant · ×1 files · ×1 uses

```python
MutationKind
```

**`NeovimSession`** · `src/lib/neovim_session.py:195-534` · class · ×1 files · ×6 uses

```python
class NeovimSession
```

One `nvim` process in a PTY, editing temporary copies of documents.

Examples
--------
>>> session = NeovimSession.spawn("notes.md", "# Notes\\n", rows=40, cols=120)
>>> await session.connect(save, on_yank)  # `:w` calls `save(path, text)`, yanks call `on_yank(text)`
>>> await session.open_file("/notes/ideas.md", Path("/notes/ideas.md"))  # a second document, shown now
>>> while (output := await session.read_output()) is not None: ...
>>> await session.close()

**`NewAsk`** · `src/lib/decision_asks.py:98-122` · class · ×1 files · ×1 uses

```python
class NewAsk(_Request)
```

**`NewDecided`** · `src/lib/decision_asks.py:160-170` · class · ×1 files · ×1 uses

```python
class NewDecided(_Request)
```

**`OpenedWorkspace`** · `src/lib/thread_workspaces.py:267-277` · class · ×1 files · ×1 uses

```python
class OpenedWorkspace
```

A workspace opened for a thread about to start, with the context file that tells its agent so.

**`OutcomeState`** · `src/lib/thread_secrets.py:49` · constant · ×1 files · ×1 uses

```python
OutcomeState
```

**`OverruleRequest`** · `src/lib/decision_asks.py:173-181` · class · ×1 files · ×1 uses

```python
class OverruleRequest(_Request)
```

**`PDFS`** · `src/lib/storage_namespace.py:25` · constant · ×1 files · ×2 uses

```python
PDFS
```

**`PREVIEW_PORTS`** · `src/lib/factory_preview.py:69` · constant · ×1 files · ×1 uses

```python
PREVIEW_PORTS
```

**`ParentDiverged`** · `src/lib/chat_store.py:22-23` · class · ×1 files · ×1 uses

```python
class ParentDiverged(ValueError)
```

The parent chat gained pairs after the branch point, so a merge would interleave histories.

**`PluginHost`** · `src/lib/plugins.py:318-444` · class · ×1 files · ×1 uses

```python
class PluginHost
```

Starts, watches and stops the servers of the plugins in use. Lives on the event loop.

**`PostgresDataStore`** · `src/lib/postgres_data_store.py:27-304` · class · ×1 files · ×2 uses

```python
class PostgresDataStore
```

A document store permanently scoped to one authenticated user.

**`PostgresFileRootRepository`** · `src/lib/file_roots_repository.py:21-57` · class · ×1 files · ×1 uses

```python
class PostgresFileRootRepository
```

The registry is ``vault_roots`` rows for one authenticated user.

Stored paths are whatever spelling the caller registered; ``FileRoots``
re-resolves them on load, so a row migrated from another host is resolved
against *this* host's filesystem.

**`PostgresKeyRelocator`** · `src/lib/project_rename.py:263-317` · class · ×1 files · ×1 uses

```python
class PostgresKeyRelocator
```

Relocates stored documents of one user, rewriting every reference to them in a single Postgres transaction.

**`PostgresProjectRenamer`** · `src/lib/project_rename.py:191-260` · class · ×1 files · ×2 uses

```python
class PostgresProjectRenamer
```

Renames projects of one user in a single Postgres transaction over documents, assets and canvas mutations.

Workbench folders under `config.WORKBENCH` move first and move back when the transaction fails.

**`Preview`** · `src/lib/factory_preview.py:113-118` · class · ×1 files · ×4 uses

```python
class Preview(BaseModel)
```

A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail.

**`PreviewNotConfigured`** · `src/lib/factory_preview.py:99-100` · class · ×1 files · ×1 uses

```python
class PreviewNotConfigured(LookupError)
```

The workspace's `factory.yaml` has no `preview` section.

**`ProjectExists`** · `src/lib/project_store.py:28-29` · class · ×1 files · ×1 uses

```python
class ProjectExists(ValueError)
```

A new project's directory is already taken.

**`ProjectNotFound`** · `src/lib/document_service.py:37-38` · class · ×1 files · ×1 uses

```python
class ProjectNotFound(Exception)
```

A project scope names a project the catalog does not have.

**`PtyProcess`** · `src/lib/pty_process.py:39-140` · class · ×1 files · ×3 uses

```python
class PtyProcess
```

One process in its own session on a PTY.

Examples
--------
>>> shell = PtyProcess.spawn(["bash", "-l"], cwd=Path.home(), rows=40, cols=120)
>>> shell.write_input(b"ls\\r")
>>> while (output := await shell.read_output()) is not None: ...
>>> await shell.close()

**`ROLE_NAME_PATTERN`** · `src/lib/thread_configs.py:29` · constant · ×1 files · ×1 uses

```python
ROLE_NAME_PATTERN
```

**`Released`** · `src/lib/references.py:172-186` · class · ×1 files · ×1 uses

```python
class Released
```

What a delete let go of, cleaned up by `References.release` once the delete committed.

`owned` keys are the deleted item's own data and always go, `refs` only once nothing uses them,
`chats` are deleted chats `(chat_id, project slug)` whose uploads go with them.

**`RemoteJupyterHost`** · `src/lib/jupyter_service.py:62-161` · class · ×1 files · ×6 uses

```python
class RemoteJupyterHost
```

`JupyterHost` in the Jupyter service, safe to call from any thread.

**`RemotePluginHost`** · `src/lib/plugin_service.py:37-93` · class · ×1 files · ×1 uses

```python
class RemotePluginHost
```

`PluginHost` in the plugin service. Lives on the event loop.

**`ReviewLimitReached`** · `src/lib/thread_workspaces.py:136-142` · class · ×1 files · ×1 uses

```python
class ReviewLimitReached(Exception)
```

The agent had its `MAX_REVIEWS` reviews since the user last had a say.

**`RoleName`** · `src/lib/thread_configs.py:30` · constant · ×1 files · ×1 uses

```python
RoleName
```

**`SYS_OCR_TEXT_EXTRACTION`** · `src/lib/prompts/non_user_prompts.py:57-77` · constant · ×1 files · ×1 uses

```python
SYS_OCR_TEXT_EXTRACTION
```

**`SandboxRunner`** · `src/lib/agent_sandbox_adapter.py:15-18` · class · ×1 files · ×2 uses

```python
class SandboxRunner(Protocol)
```

**`SandboxRuntimeState`** · `src/lib/sandbox_service.py:104-110` · class · ×1 files · ×1 uses

```python
class SandboxRuntimeState
```

Per-slot locks and the asset lock of this process.

**`SecretHandleUnusable`** · `src/lib/thread_secrets.py:56-57` · class · ×1 files · ×1 uses

```python
class SecretHandleUnusable(SecretRequestNotFound)
```

The thread's request holds no reference to fetch: still open, declined, or answered with a value.

**`SecretNameUnknown`** · `src/lib/secret_allow_list.py:31-32` · class · ×1 files · ×1 uses

```python
class SecretNameUnknown(LookupError)
```

The name is not on the allow list.

**`SecretRequest`** · `src/lib/thread_secrets.py:69-73` · class · ×1 files · ×1 uses

```python
class SecretRequest
```

**`SessionLinks`** · `src/lib/workbench/links.py:65-164` · class · ×1 files · ×4 uses

```python
class SessionLinks
```

One user's thread links (`WORKBENCH_CHATS`).

Every change rereads the links and retries when another process wrote them meanwhile, raising
`StorageConflictError` only when they keep changing.

**`ShareGrant`** · `src/lib/share_links.py:84-88` · class · ×1 files · ×10 uses

```python
class ShareGrant
```

What a live secret grants: its owner's resource, acted on with the owner's authority.

**`ShareTarget`** · `src/lib/share_links.py:64-80` · class · ×1 files · ×2 uses

```python
class ShareTarget
```

One shareable resource of a user: a document key or an asset path.

**`ShareTargetNotFound`** · `src/lib/share_links.py:38-39` · class · ×1 files · ×1 uses

```python
class ShareTargetNotFound(LookupError)
```

The owner has no such resource to share.

**`Snapshot`** · `src/lib/architecture_workspace.py:64-72` · class · ×1 files · ×1 uses

```python
class Snapshot
```

Workspace contents plus the revisions a commit must still match.

**`StatusLine`** · `src/lib/thread_tool_status.py:41-45` · class · ×1 files · ×1 uses

```python
class StatusLine
```

**`ThreadSecrets`** · `src/lib/thread_secrets.py:84-217` · class · ×1 files · ×3 uses

```python
class ThreadSecrets
```

The secret requests of every thread; callers check thread ownership themselves (`lib.thread_owners`).

**`ThreadToolStatus`** · `src/lib/thread_tool_status.py:60-109` · class · ×1 files · ×3 uses

```python
class ThreadToolStatus
```

Every thread's tool-server status lines and notices; callers check thread ownership themselves.

**`ThreadUiParts`** · `src/lib/thread_ui_parts.py:53-143` · class · ×1 files · ×3 uses

```python
class ThreadUiParts
```

The UI-only parts of every thread; callers check thread ownership themselves (`lib.thread_owners`).

**`ToolContext`** · `src/lib/tool_context.py:31-44` · class · ×1 files · ×1 uses

```python
class ToolContext
```

Provide one tool call with request-owned dependencies.

**`ToolOptions`** · `src/lib/tool_context.py:16-27` · class · ×1 files · ×2 uses

```python
class ToolOptions(BaseModel)
```

Hold the per-request settings the browser already owns.

**`UsageUnavailable`** · `src/lib/provider_usage.py:34-35` · class · ×1 files · ×1 uses

```python
class UsageUnavailable(RuntimeError)
```

pi-host did not answer, or answered something unreadable, and no provider has a recent report.

**`UserSettings`** · `src/lib/user_settings.py:38-56` · class · ×1 files · ×5 uses

```python
class UserSettings(BaseModel)
```

Every per-user setting; None means unset, the frontend's default applies.

**`View`** · `src/lib/share_links.py:35` · constant · ×1 files · ×1 uses

```python
View
```

**`WorkspacePreview`** · `src/lib/workspace_preview.py:79-90` · class · ×1 files · ×1 uses

```python
class WorkspacePreview(BaseModel)
```

A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`).

**`WorkspaceTargets`** · `src/lib/thread_workspaces.py:259-263` · class · ×1 files · ×1 uses

```python
class WorkspaceTargets(BaseModel)
```

The branches a workspace can fork from and land on; `current` is the checkout's own, preselected.

**`aiter_in_thread`** · `src/lib/async_utils.py:15-19` · function · ×1 files · ×1 uses

```python
async def aiter_in_thread[T](iterable: Iterable[T]) -> AsyncIterator[T]
```

Iterate a blocking iterable, pulling each item in a worker thread.

**`annotation_canvas`** · `src/lib/references.py:154-168` · function · ×1 files · ×1 uses

```python
def annotation_canvas(docs: DataStore, sha256: str, host: str | None = None) -> str
```

The annotation canvas key of the PDF with *sha256*, created empty on first use, recording the *host* file opened with it.

**`architecture_prefix`** · `src/lib/storage_namespace.py:91-93` · function · ×1 files · ×1 uses

```python
def architecture_prefix(slug: str) -> str
```

One LikeC4 workspace per project: its `.c4` sources plus `.likec4/` saved layouts.

**`attach_host_file`** · `src/lib/attachments.py:81-88` · function · ×1 files · ×1 uses

```python
def attach_host_file(assets: AssetStore, file: Path) -> AttachResult
```

A mounted *file* as a live reference: a PDF with its cached markdown, anything else with its UTF-8 text.

**`attach_library_pdf`** · `src/lib/attachments.py:91-101` · function · ×1 files · ×1 uses

```python
def attach_library_pdf(assets: AssetStore, path: str) -> AttachResult
```

A library PDF key (`PDFs/<name>`, what older chats stored) with its cached markdown. Raises StorageNotFoundError.

**`build_tree`** · `src/lib/file_walk.py:130-142` · function · ×1 files · ×1 uses

```python
def build_tree(directory: Path | str, inherited: _IgnoreLayers = ()) -> list[dict]
```

Folder and file nodes below *directory*, folders without listed files pruned.

**`close_postgres_pool`** · `src/lib/postgres_pool.py:29-34` · function · ×1 files · ×1 uses

```python
def close_postgres_pool() -> None
```

Release database connections during backend shutdown.

**`database_url`** · `src/lib/db_schema.py:40-47` · function · ×1 files · ×2 uses

```python
def database_url(explicit_url: str | None = None) -> str
```

Return an explicit URL or the required runtime configuration value.

**`document_folder`** · `src/lib/workbench/__init__.py:46-48` · function · ×1 files · ×3 uses

```python
def document_folder(root: Path, kind: Kind, slug: str, stem: str) -> Path
```

The folder of document *stem* of project *slug*, ValueError for an empty, nested or hidden segment or a control character.

**`document_meta`** · `src/lib/document_library.py:19-22` · function · ×1 files · ×2 uses

```python
def document_meta(path: str | Path) -> dict[str, str]
```

Describe a document for the API: path (logical key, or absolute for a FileRoots reference), name, MIME.

**`find_grant`** · `src/lib/share_links.py:134-147` · function · ×1 files · ×2 uses

```python
def find_grant(pool: ConnectionPool, secret: str) -> ShareGrant | None
```

What a live secret grants, None for an unknown, rotated or revoked one.

**`get_preview`** · `src/lib/factory_preview.py:459-468` · function · ×1 files · ×1 uses

```python
def get_preview(task_id: str) -> Preview | None
```

The preview of *task_id*, None when none was started or it was stopped.

`ready` once every `ready_url` answers, `failed` when a process no longer runs or `ready_timeout_s` passed
without all of them answering, else `starting`. A failed preview keeps its logs and ports until it is stopped
or started again.

**`head_cursor`** · `src/lib/changes.py:84-87` · function · ×1 files · ×1 uses

```python
def head_cursor(pool: ConnectionPool, user_id: UUID) -> int
```

Return this user's highest change sequence, 0 before their first change.

**`holds_root_document`** · `src/lib/latex.py:348-350` · function · ×1 files · ×1 uses

```python
def holds_root_document(folder: Path) -> bool
```

Whether *folder* itself holds a root `.tex` document, so it is a LaTeX project folder.

**`kill_all_mineru_servers`** · `src/lib/mineru.py:30-40` · function · ×1 files · ×1 uses

```python
def kill_all_mineru_servers() -> None
```

Set the cancel flag and stop every registered server.

**`kind_directory`** · `src/lib/workbench/__init__.py:41-43` · function · ×1 files · ×3 uses

```python
def kind_directory(root: Path, kind: Kind) -> Path
```

The folder of every *kind* document, where their chats run unless they have a project folder of their own.

**`latest_changes`** · `src/lib/changes.py:61-81` · function · ×1 files · ×1 uses

```python
def latest_changes(pool: ConnectionPool, user_id: UUID, since: int) -> list[dict]
```

Return this user's latest change per resource after `since`, oldest first, keyed by `EVENT_KEYS`.

- Clients reload by resource, so superseded rows add replay size and no information
- `UserScope.record` prunes them, this query still collapses rows a concurrent write left behind

**`library_markdown`** · `src/lib/storage_namespace.py:80-82` · function · ×1 files · ×1 uses

```python
def library_markdown(stem: str) -> str
```

MinerU markdown extracted from the library PDF with *stem*.

**`library_pdf`** · `src/lib/storage_namespace.py:70-72` · function · ×1 files · ×1 uses

```python
def library_pdf(name: str) -> str
```

A PDF in the user's shared library.

**`list_directories`** · `src/lib/host_access.py:68-79` · function · ×1 files · ×1 uses

```python
def list_directories(path: str) -> tuple[Path, list[str]]
```

Resolve *path* (`~` expanded) and list its subdirectory names, hidden ones included.

- Used to pick a new root, so it browses the whole host, not only registered roots
- Raises NotADirectoryError for a missing or non-directory path, PermissionError when unreadable

**`main_checkout`** · `src/lib/git.py:57-69` · function · ×1 files · ×1 uses

```python
def main_checkout(directory: Path) -> Path | None
```

The primary checkout of the repository whose work tree holds *directory*, None outside a work tree.

- A linked worktree maps to the clone it branched off, so every worktree of a repository shares one answer
- A repository without a `.git` folder (bare clone, separate git dir) has no primary checkout: its own top answers

**`mime_for`** · `src/lib/mime.py:9-18` · function · ×1 files · ×3 uses

```python
def mime_for(path: str | Path) -> str
```

Best-effort MIME for a document path: PDF and registered types by suffix, everything else is text.

**`new_folder`** · `src/lib/workbench/__init__.py:52-61` · function · ×1 files · ×2 uses

```python
def new_folder(folder: Path) -> Iterator[Path]
```

Create *folder* with its missing parents. When the block raises, the topmost folder it created is removed with everything inside, a folder that existed before never is.

**`normalize_canvas_key`** · `src/lib/canvas_store.py:83-91` · function · ×1 files · ×1 uses

```python
def normalize_canvas_key(canvas_key: str) -> str
```

Return a logical canvas key, rejecting paths outside document storage.

**`project_document`** · `src/lib/storage_namespace.py:50-51` · function · ×1 files · ×1 uses

```python
def project_document(slug: str, name: str) -> str
```

**`provider_usage`** · `src/lib/provider_usage.py:123-161` · function · ×1 files · ×1 uses

```python
def provider_usage(refresh: bool = False) -> dict[str, Any]
```

Usage per provider, the shape the route returns as is.

`{"generated_at", "reports": [{"provider", "account", "no_limits", "windows": [window]}]}`,
a window being `{"id", "percent", "resets_in_minutes"}`; a provider whose quota could not be read
carries `"unavailable": true` instead, after its last good report has stood in for an hour.

**`providers_for_ui`** · `src/lib/model_provider_store.py:44-48` · function · ×1 files · ×1 uses

```python
def providers_for_ui(providers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]
```

The stored catalog plus the OpenAI default when `OPENAI_API_KEY` is set.

**`read_text`** · `src/lib/data_store.py:101-103` · function · ×1 files · ×1 uses

```python
def read_text(store: DataStore, key: str) -> tuple[str, Revision]
```

**`read_text_or_none`** · `src/lib/attachments.py:52-57` · function · ×1 files · ×1 uses

```python
def read_text_or_none(path: Path) -> str | None
```

The UTF-8 text of *path* (universal newlines), `None` when it is not valid UTF-8.

**`render_theme_css`** · `src/lib/os_theme.py:16-28` · function · ×1 files · ×1 uses

```python
def render_theme_css(path: Path = PALETTE_FILE) -> str | None
```

CSS overriding the fallback scheme, or None when there is no usable palette file.

**`require_project`** · `src/lib/architecture_service.py:40-45` · function · ×1 files · ×3 uses

```python
def require_project(projects: ProjectStore, slug: str) -> None
```

Raise ``ArchitectureNotFound`` unless *slug* is one of the user's projects.

**`reset_cancel`** · `src/lib/mineru.py:43-44` · function · ×1 files · ×1 uses

```python
def reset_cancel() -> None
```

**`resolve_chat_image_paths`** · `src/lib/image_paths.py:38-50` · function · ×1 files · ×1 uses

```python
def resolve_chat_image_paths(
    chat_id: str,
    slug: str | None,
    filenames: list[str],
    downscale: bool,
    assets: AssetStore,
) -> list[bytes | str]
```

Load chat upload images, optionally downscaled to 2048 tokens. Missing files are skipped.

**`resolve_sandbox_prompt_images`** · `src/lib/image_paths.py:29-35` · function · ×1 files · ×1 uses

```python
def resolve_sandbox_prompt_images(chat_id: str, slug: str | None, filenames: list[str], assets: AssetStore) -> tuple[PromptImage, ...]
```

Read only this user's chat uploads for the workspace agent.

**`resolve_user`** · `src/lib/identity_store.py:17-49` · function · ×1 files · ×1 uses

```python
def resolve_user(pool: ConnectionPool, login: str, device_id: UUID | None) -> UUID
```

Return the user owning *login*, registering the user and *device_id* when new, reassigned or not seen recently.

**`restore_library_image`** · `src/lib/attachment_materialize.py:75-92` · function · ×1 files · ×1 uses

```python
def restore_library_image(assets: AssetStore, logical_path: str) -> Asset | None
```

Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy.

- Looks at the mirror layout `Mineru/images/<stem>/<name>`, then the flat `Mineru/images/<name>` older extractions wrote
- Lets a migrated database fill images it lacks on first open, without moving folders

**`seed_prompts`** · `src/lib/prompt_store.py:45-61` · function · ×1 files · ×1 uses

```python
def seed_prompts(store: DataStore) -> None
```

Initialize editable prompts once from the shipped defaults.

An existing collection is authoritative, including deleted prompts. Defaults
remain source assets; all subsequent editor writes go to persistent storage.

**`split_source_path`** · `src/lib/architecture_workspace.py:56-60` · function · ×1 files · ×1 uses

```python
def split_source_path(path: str) -> tuple[str, str] | None
```

``("shop", "backend/api.c4")`` for the logical path ``graph/shop/backend/api.c4``, else None.

**`start_preview`** · `src/lib/factory_preview.py:292-308` · function · ×1 files · ×1 uses

```python
def start_preview(task: FactoryTaskRef) -> Preview
```

Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it serves.

A preview that already starts or serves is answered as it is, a failed one is torn down and started again.
`PreviewNotConfigured` without a `preview` section, `PreviewError` when the task's code, a port, the database, a
setup command or a process fails.

**`stop_preview`** · `src/lib/factory_preview.py:471-480` · function · ×1 files · ×1 uses

```python
def stop_preview(task_id: str) -> None
```

End the preview of *task_id*: its process groups (SIGTERM, then SIGKILL), its database, its directory.

Nothing to stop is fine. `PreviewError` when the database cannot be dropped: the state stays for another try.

**`stream_chat_with_tools`** · `src/lib/tools.py:230-250` · function · ×1 files · ×1 uses

```python
async def stream_chat_with_tools(
    context: ToolContext,
    *,
    system_prompt: str,
    enabled: list[str],
    **kwargs: Any,  # noqa: ANN401 - completion options pass through to the provider
) -> AsyncIterator[tuple[str, Any]]
```

Stream one optional tool call and the answer, each call bound to *context* with its id.

**`suffix_of`** · `src/lib/workbench/__init__.py:36-38` · function · ×1 files · ×2 uses

```python
def suffix_of(kind: Kind) -> str
```

The file suffix of a new document of *kind*.

**`upgrade`** · `src/lib/db_schema.py:85-104` · function · ×1 files · ×1 uses

```python
def upgrade(url: str) -> list[str]
```

Apply each unapplied step in a single transaction.

**`walk_files`** · `src/lib/file_walk.py:120-127` · function · ×1 files · ×1 uses

```python
def walk_files(base: Path | str, inherited: _IgnoreLayers = ()) -> Iterator[os.DirEntry]
```

Yield listed files below *base*, skipping ignored entries and not following directory symlinks.
