# `src/lib`

The backend's logic behind its routes: storage, model calls, agent threads, factory access, previews and documents.

The web routes call into these modules, which hold the rules, the stored state and the clients of other services. Most app data lies in PostgreSQL; the workbench's LaTeX and Markdown documents and mounted folders are real files on disk. genai-host, a companion service, runs model calls and agent threads (one thread is one agent conversation). The agent factory, which has coding agents build changes in the background, is driven through its command line tool, and its state files are watched for changes. The database and stores lie in `storage/`, host files and LaTeX builds in `host_files/`, the factory client in `factory_client/`, projects, chats, documents and canvases in `content/`, model access, prompts and usage in `model_access/`, the plain chat's tools and sandbox in `assistant/`, the user's machines and their shared settings in `machine_sync/`, app previews in `previews/`, agent threads, their workspaces and the chats beside a document in `threads/`, and the programs run for the browser (terminal, Neovim, Jupyter, project plugins) in `host_programs/`.

Stores of documents, uploads and mounted folders are bound to one user and enter each change in that user's change log, from which other devices catch up; a write to a file on disk that is reported through `host_files/disk_files.py` is logged only after it happened, while pasted videos and the architecture files of a linked repository are written without a log entry. Deleting a chat or project commits first, then `content/references.py` removes the uploads, library PDFs, PDF annotations and project documents nothing else uses; an upload stays while another stored chat shows it. A chat save that names the revision its caller read is refused when the stored chat changed since. A save of a mounted file, note, project document or architecture source that names the text it was made from follows one rule in `foundation/text_merge.py`: separate changes made since are merged, and it is refused when both changed the same lines, or for any change of a canvas or notebook. Without that revision or text, the last writer wins.

Starting, forking, side questions, archiving and deleting of a user's agent thread go through `threads/user_threads.py`, which makes or removes the engine's session, its owner, its settings record and its workspace, if any. A user's message passes `threads/thread_sends.py`, which adds what the agent must know, and `threads/engine.py` hands it to genai-host. For a thread with a workspace, `threads/thread_workspaces.py` decides where that turn runs: in the thread's worktree (its own git checkout), or reading the repository's main checkout without changing it, as while a merge runs and, unless the agent asked for a new worktree, after it landed. It opens, reviews, lands and releases workspaces through `factory_client/factory_workspaces.py`. The steps still due after a review or merge was started are stored by `threads/workspace_follow_up_store.py`, and the background job `threads/workspace_follow_ups.py` carries them out: it passes review results to the agent, starts a merge that was approved or asked for once the turn it waits for completed and no session works in the worktree, and wakes the agent after a merge that an approved review led to by itself, unless a user's message came first. A step that starts a review or merge or gives the agent a text is claimed in the database before it runs, so it is not repeated after a restart; when a worker died in such a step, the effect is not tried again. Merging the target into the worktree and opening a fresh worktree can come before the claim and then run again.

The workbench, where a user edits a document beside an agent's chat, has its rules in `content/workbench*.py` and `threads/workbench_chats.py`.

Periodic work, such as adopting terminal sessions, is a job in its own module that `foundation/background.py` repeats, also after a failed run; the backend decides which jobs start.

## Boundaries

- The backend app, its routes and the LaTeX template scripts import from here; modules here do not import the routes
- `threads/engine.py`, `threads/user_threads.py` and the stores of thread settings, secrets, status lines and tool output do not check who owns a thread: the routes a browser calls check it through `threads/thread_owners.py`, the routes genai-host calls check its token instead
- Factory actions go through `factory_client/factory_cli.py`, which keeps backend-only variables out of the environment the factory's runners inherit; other programs started for a user get their environment without those variables from `foundation/process_owner.py`, which also marks child processes so that leftovers can be ended
- `host_programs/plugin_runner.py` runs in a project's own Python when the project has a `.venv`, else in the backend's: standard library only, valid on Python 3.9
- The backend's workspace actions go through `factory_client/factory_workspaces.py`
- The modules are grouped into packages; which imports the packages allow each other stands in the root's `pyproject.toml` and is checked there

## Where to change

- Change what is kept or removed when a chat, project, document or upload is deleted: `src/lib/assistant/chat_cleanup.py`, `src/lib/content/references.py`
- Store a new kind of data that links to other documents, so that renames and cleanup follow it: `src/lib/content/project_rename.py`, `src/lib/content/references.py`, `src/lib/storage/storage_namespace.py`
- Change what an agent is told along with a user's message: `src/lib/threads/thread_sends.py`, `src/lib/threads/thread_workspaces.py`
- Change what happens by itself after an agent's review or merge: `src/lib/threads/thread_workspaces.py`, `src/lib/threads/workspace_follow_up_store.py`, `src/lib/threads/workspace_follow_ups.py`
- Change how running previews of the app get their ports, processes and database: `src/lib/previews/preview_runtime.py`
- Keep another credential file outside the mounted folders from being opened through the file views: `src/lib/host_files/host_access.py`

## Parent

- [`src/`](../src.md)

## Contents

| Name                                       | Description |
| ------------------------------------------ | --- |
| [`assistant/`](lib/assistant.md)           | Gives the plain chat its tools and skills, and draws the plots that chats and agent threads show. |
| [`content/`](lib/content.md)               | Manages what users create in the app: projects, chats, documents, canvases, diagrams, attachments and share links. |
| [`factory_client/`](lib/factory_client.md) | The backend's client of the agent factory: calls its actions, watches its state and reads a task's code. |
| [`foundation/`](lib/foundation.md)         | Small helpers without knowledge of the app: running git, locks, safe file writes, text merging, child processes. |
| [`host_files/`](lib/host_files.md)         | Reads, lists, watches and writes the host's files and mounted folders, and builds LaTeX projects. |
| [`host_programs/`](lib/host_programs.md)   | Runs the host programs the browser works with: terminal processes, Neovim, Jupyter and project plugins. |
| [`machine_sync/`](lib/machine_sync.md)     | Keeps the user's machines in step, manages the Claude accounts Pi uses and chooses a machine for a job. |
| [`model_access/`](lib/model_access.md)     | The backend's access to language models: model calls, the model catalogue, stored prompts and usage figures. |
| [`previews/`](lib/previews.md)             | Runs extra copies of the app: previews of factory tasks and workspaces, and warm copies that agents claim. |
| [`storage/`](lib/storage.md)               | Keeps the users' data in PostgreSQL: documents, binary assets, settings, identities, changes and the schema. |
| [`threads/`](lib/threads.md)               | Manages agent threads: who owns them, how they are started and configured, their workspaces and chats beside files. |

## Imports from

- [`perf/`](../perf.md)
- [`src/`](../src.md)

## Imported by

- [`factory/`](../factory.md)
- [`perf/`](../perf.md)
- [`scripts/`](../scripts.md)
- [`src/backend/`](backend.md)
- [`src/backend/routes/`](backend/routes.md)
- [`templates/latex/`](../templates/latex.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileRoots`](lib/host_files/file_roots.py.md#interface-FileRoots) | class | ×16 | ×75 | All access to the user's file-root roots goes through this class. | `src/lib/host_files/file_roots.py:85-327` |
| [`get_postgres_pool`](lib/storage/postgres_pool.py.md#interface-get_postgres_pool) | function | ×13 | ×49 | Return the process-wide connection pool for Postgres storage. | `src/lib/storage/postgres_pool.py:111-125` |
| [`AssetStore`](lib/storage/asset_store.py.md#interface-AssetStore) | class | ×9 | ×28 | A binary asset store permanently scoped to one authenticated user. | `src/lib/storage/asset_store.py:51-186` |
| [`ProjectStore`](lib/content/project_store.py.md#interface-ProjectStore) | class | ×9 | ×33 | Owns all project-catalog reads/writes, slug generation, kanban CRUD, and tab management. | `src/lib/content/project_store.py:103-482` |
| [`UpstreamUnavailable`](lib/foundation/upstream.py.md#interface-UpstreamUnavailable) | class | ×9 | ×9 | The upstream service does not answer. | `src/lib/foundation/upstream.py:25-26` |
| [`ThreadOwners`](lib/threads/thread_owners.py.md#interface-ThreadOwners) | class | ×7 | ×12 | One user's view of thread ownership. | `src/lib/threads/thread_owners.py:117-250` |
| [`DataStore`](lib/storage/data_store.py.md#interface-DataStore) | class | ×6 | ×29 | Key-addressed byte store. A stale `expected` revision raises StorageConflictError, as does `ABSENT` for a key that is… | `src/lib/storage/data_store.py:68-112` |
| [`InvalidStorageKey`](lib/storage/data_store.py.md#interface-InvalidStorageKey) | class | ×6 | ×7 | A caller supplied an absolute or traversal-containing storage key. | `src/lib/storage/data_store.py:33-34` |
| [`StorageNotFoundError`](lib/storage/data_store.py.md#interface-StorageNotFoundError) | class | ×6 | ×11 | A requested storage key does not exist. | `src/lib/storage/data_store.py:29-30` |
| [`UpstreamRequestFailed`](lib/foundation/upstream.py.md#interface-UpstreamRequestFailed) | class | ×6 | ×7 | The upstream service refused the request, `status` and `message` are its own. | `src/lib/foundation/upstream.py:33-38` |
| [`DiskFiles`](lib/host_files/disk_files.py.md#interface-DiskFiles) | class | ×5 | ×11 | Creates and overwrites files under the file roots and records the change. | `src/lib/host_files/disk_files.py:23-68` |
| [`StorageConflictError`](lib/storage/data_store.py.md#interface-StorageConflictError) | class | ×5 | ×8 | A file changed after the caller read the revision it is trying to save. | `src/lib/storage/data_store.py:25-26` |
| [`ThreadImports`](lib/threads/thread_imports.py.md#interface-ThreadImports) | class | ×5 | ×6 | The `imported_threads` record of every user; ownership stays with `lib.threads.thread_owners`. | `src/lib/threads/thread_imports.py:68-106` |
| [`ThreadNotOwned`](lib/threads/thread_owners.py.md#interface-ThreadNotOwned) | class | ×5 | ×9 | The user does not own the thread, or no such thread is registered. | `src/lib/threads/thread_owners.py:83-84` |
| [`UserScope`](lib/storage/changes.py.md#interface-UserScope) | class | ×5 | ×24 | One authenticated user (and the device acting for them) over the shared connection pool. | `src/lib/storage/changes.py:29-63` |
| [`ArchitectureStore`](lib/content/architecture_workspace.py.md#interface-ArchitectureStore) | class | ×4 | ×11 | Reads and commits the workspace rooted at one location of *files*. | `src/lib/content/architecture_workspace.py:164-258` |
| [`ContractModel`](lib/model_access/genai_host.py.md#interface-ContractModel) | class | ×4 | ×62 | genai-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes). | `src/lib/model_access/genai_host.py:100-103` |
| [`GitError`](lib/foundation/git.py.md#interface-GitError) | class | ×4 | ×5 | A git command failed, with git's own message (or the timeout/OS error). | `src/lib/foundation/git.py:67-68` |
| [`ModelProviderStore`](lib/model_access/model_provider_store.py.md#interface-ModelProviderStore) | class | ×4 | ×7 | Persists the editable provider catalog, defaults and tab order in the ``model`` namespace. | `src/lib/model_access/model_provider_store.py:176-259` |
| [`UpstreamContractError`](lib/foundation/upstream.py.md#interface-UpstreamContractError) | class | ×4 | ×6 | The upstream service answered with a shape the adapter does not know. | `src/lib/foundation/upstream.py:29-30` |
| [`is_foreign_thread`](lib/threads/own_threads.py.md#interface-is_foreign_thread) | function | ×4 | ×4 | Whether this process is a preview that did not create the thread. | `src/lib/threads/own_threads.py:19-30` |
| [`validate_key`](lib/storage/data_store.py.md#interface-validate_key) | function | ×4 | ×4 | Normalize a logical key and reject paths outside the storage root. | `src/lib/storage/data_store.py:147-164` |
| [`ArchitectureError`](lib/content/architecture_workspace.py.md#interface-ArchitectureError) | class | ×3 | ×3 | A request the workspace cannot honour. | `src/lib/content/architecture_workspace.py:50-51` |
| [`CanvasMutationStore`](lib/content/canvas_store.py.md#interface-CanvasMutationStore) | class | ×3 | ×9 | Serialize one user's canvas mutations and materialize them atomically. | `src/lib/content/canvas_store.py:274-361` |
| [`ChatCleanup`](lib/assistant/chat_cleanup.py.md#interface-ChatCleanup) | class | ×3 | ×6 | Runs a chat-deleting store call, then releases what it deleted and clears each deleted chat's sandbox state. | `src/lib/assistant/chat_cleanup.py:13-39` |
| [`ChatStore`](lib/content/chat_store.py.md#interface-ChatStore) | class | ×3 | ×16 | Owns all chat-file reads, writes, deletes, branching, merging, and indexing. | `src/lib/content/chat_store.py:93-611` |
| [`PluginNotFound`](lib/host_programs/plugins.py.md#interface-PluginNotFound) | class | ×3 | ×4 | No such plugin, or it has no page. | `src/lib/host_programs/plugins.py:48-49` |
| [`PreviewError`](lib/previews/preview_runtime.py.md#interface-PreviewError) | class | ×3 | ×3 | A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why. | `src/lib/previews/preview_runtime.py:102-103` |
| [`References`](lib/content/references.py.md#interface-References) | class | ×3 | ×6 | One user's references, and the release of derived data nothing uses any more. | `src/lib/content/references.py:299-510` |
| [`Relocate`](lib/content/document_service.py.md#interface-Relocate) | constant | ×3 | ×5 |  | `src/lib/content/document_service.py:46` |
| [`TextMergeConflict`](lib/foundation/text_merge.py.md#interface-TextMergeConflict) | class | ×3 | ×3 | Both sides changed the same lines, or a file that is never merged. | `src/lib/foundation/text_merge.py:27-28` |
| [`TextMergeError`](lib/foundation/text_merge.py.md#interface-TextMergeError) | class | ×3 | ×3 | `git` is missing or `git merge-file` failed. | `src/lib/foundation/text_merge.py:23-24` |
| [`WorkspaceEnded`](lib/threads/thread_workspaces.py.md#interface-WorkspaceEnded) | class | ×3 | ×9 | The thread's workspace ended and no turn or `!` command can start now; the message says why. | `src/lib/threads/thread_workspaces.py:150-151` |
| [`record`](../perf/recorder.py.md#interface-record) | re-export | ×3 | ×5 | from perf/recorder.py | `src/lib/foundation/perf.py:27` |
| [`stop_owned`](lib/foundation/process_owner.py.md#interface-stop_owned) | function | ×3 | ×3 | SIGKILL what is left of this process's marked children and their descendants, for its end, return their pids. | `src/lib/foundation/process_owner.py:142-145` |
| [`AccountRefused`](lib/machine_sync/claude_accounts.py.md#interface-AccountRefused) | class | ×2 | ×2 | The change is not possible with the logins as they are; the text says why. | `src/lib/machine_sync/claude_accounts.py:106-107` |
| [`ArchitectureNotFound`](lib/content/architecture_workspace.py.md#interface-ArchitectureNotFound) | class | ×2 | ×2 | The project has no architecture workspace yet. | `src/lib/content/architecture_workspace.py:54-55` |
| [`Asset`](lib/storage/asset_store.py.md#interface-Asset) | class | ×2 | ×3 |  | `src/lib/storage/asset_store.py:40-48` |
| [`AttachResult`](lib/content/attachments.py.md#interface-AttachResult) | class | ×2 | ×6 |  | `src/lib/content/attachments.py:38-48` |
| [`CanvasBatch`](lib/content/canvas_store.py.md#interface-CanvasBatch) | class | ×2 | ×5 |  | `src/lib/content/canvas_store.py:86-96` |
| [`DiffStart`](lib/factory_client/factory_task_code.py.md#interface-DiffStart) | unknown | ×2 | ×3 |  | `src/lib/factory_client/factory_task_code.py` |
| [`DocumentNameConflict`](lib/content/document_service.py.md#interface-DocumentNameConflict) | class | ×2 | ×2 | Another document already has the destination name. | `src/lib/content/document_service.py:57-58` |
| [`DocumentNotFound`](lib/content/document_service.py.md#interface-DocumentNotFound) | class | ×2 | ×3 | The document is unknown, outside the scope it was named in, or not stored. | `src/lib/content/document_service.py:53-54` |
| [`FactoryCallError`](lib/factory_client/factory_cli.py.md#interface-FactoryCallError) | class | ×2 | ×2 | The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence, `detail`… | `src/lib/factory_client/factory_cli.py:53-61` |
| [`FactoryPluginMissing`](lib/factory_client/factory_cli.py.md#interface-FactoryPluginMissing) | class | ×2 | ×2 | No factory CLI could be started: the message names the command and where the factory comes from. | `src/lib/factory_client/factory_cli.py:49-50` |
| [`FactoryTaskRef`](lib/factory_client/factory_task_code.py.md#interface-FactoryTaskRef) | class | ×2 | ×4 | What locates a task's code. `target` is the branch it merges into, None until the task started. | `src/lib/factory_client/factory_task_code.py:35-42` |
| [`FollowUpPending`](lib/threads/workspace_follow_up_store.py.md#interface-FollowUpPending) | class | ×2 | ×4 | The workspace has a pending follow-up: no review or landing starts until it is done. | `src/lib/threads/workspace_follow_up_store.py:63-67` |
| [`InvalidCanvasSnapshot`](lib/content/canvas_store.py.md#interface-InvalidCanvasSnapshot) | class | ×2 | ×2 | A stored canvas cannot be safely materialized as a mutation target. | `src/lib/content/canvas_store.py:57-58` |
| [`KernelRef`](lib/host_programs/jupyter.py.md#interface-KernelRef) | class | ×2 | ×4 |  | `src/lib/host_programs/jupyter.py:127-129` |
| [`KernelSpecList`](lib/host_programs/jupyter.py.md#interface-KernelSpecList) | class | ×2 | ×4 |  | `src/lib/host_programs/jupyter.py:122-124` |
| [`LoginsUnreadable`](lib/machine_sync/login_sync.py.md#interface-LoginsUnreadable) | class | ×2 | ×2 | `auth.json` holds no JSON object right now. | `src/lib/machine_sync/login_sync.py:134-135` |
| [`MachinesFileInvalid`](lib/machine_sync/machines.py.md#interface-MachinesFileInvalid) | class | ×2 | ×4 | The machines file does not parse. | `src/lib/machine_sync/machines.py:109-110` |
| [`NOTE`](lib/storage/storage_namespace.py.md#interface-NOTE) | constant | ×2 | ×2 |  | `src/lib/storage/storage_namespace.py:17` |
| [`NoThreadWorkspace`](lib/threads/thread_workspaces.py.md#interface-NoThreadWorkspace) | class | ×2 | ×6 | The thread works in no workspace. | `src/lib/threads/thread_workspaces.py:146-147` |
| [`NoticeLevel`](lib/threads/thread_tool_status.py.md#interface-NoticeLevel) | constant | ×2 | ×2 |  | `src/lib/threads/thread_tool_status.py:38` |
| [`PLOTLY_MEDIA_TYPE`](lib/assistant/sandbox_files.py.md#interface-PLOTLY_MEDIA_TYPE) | constant | ×2 | ×2 |  | `src/lib/assistant/sandbox_files.py:23` |
| [`Plugin`](lib/host_programs/plugins.py.md#interface-Plugin) | class | ×2 | ×4 |  | `src/lib/host_programs/plugins.py:57-64` |
| [`PluginFailed`](lib/host_programs/plugins.py.md#interface-PluginFailed) | class | ×2 | ×3 | The plugin's own code or page failed. | `src/lib/host_programs/plugins.py:52-53` |
| [`PostgresDataStore`](lib/storage/postgres_data_store.py.md#interface-PostgresDataStore) | class | ×2 | ×3 | A document store permanently scoped to one authenticated user. | `src/lib/storage/postgres_data_store.py:28-349` |
| [`PostgresFileRootRepository`](lib/host_files/file_roots_repository.py.md#interface-PostgresFileRootRepository) | class | ×2 | ×2 | The registry is ``vault_roots`` rows for one authenticated user. | `src/lib/host_files/file_roots_repository.py:41-99` |
| [`PostgresProjectRenamer`](lib/content/project_rename.py.md#interface-PostgresProjectRenamer) | class | ×2 | ×3 | Renames projects of one user in a single Postgres transaction over documents, assets and canvas mutations. | `src/lib/content/project_rename.py:255-340` |
| [`ProfileUnavailable`](lib/machine_sync/login_sync.py.md#interface-ProfileUnavailable) | re-export | ×2 | ×2 | from src/lib/machine_sync/login_sync.py | `src/lib/machine_sync/claude_accounts.py:40` |
| [`ProfileUnavailable`](lib/machine_sync/login_sync.py.md#interface-ProfileUnavailable) | class | ×2 | ×2 | Anthropic did not say whose login this is. | `src/lib/machine_sync/login_sync.py:138-139` |
| [`PromptStore`](lib/model_access/prompt_store.py.md#interface-PromptStore) | class | ×2 | ×3 | Reads, resolves, and manages stored prompt definitions. The library is read on first use. | `src/lib/model_access/prompt_store.py:77-183` |
| [`SandboxFiles`](lib/assistant/sandbox_files.py.md#interface-SandboxFiles) | class | ×2 | ×4 |  | `src/lib/assistant/sandbox_files.py:29-83` |
| [`SandboxRunner`](lib/assistant/agent_sandbox_adapter.py.md#interface-SandboxRunner) | class | ×2 | ×3 |  | `src/lib/assistant/agent_sandbox_adapter.py:15-16` |
| [`ScheduledTask`](lib/threads/scheduled_tasks.py.md#interface-ScheduledTask) | class | ×2 | ×8 | `next_run_at` is None while the task is paused and once a single run is over. | `src/lib/threads/scheduled_tasks.py:103-110` |
| [`ScheduledTasks`](lib/threads/scheduled_tasks.py.md#interface-ScheduledTasks) | class | ×2 | ×5 | One user's scheduled tasks. | `src/lib/threads/scheduled_tasks.py:239-374` |
| [`SecretReferenceRefused`](lib/threads/thread_secrets.py.md#interface-SecretReferenceRefused) | class | ×2 | ×2 | A reference that cannot be used: malformed, of another scheme, or not resolvable now. | `src/lib/threads/thread_secrets.py:61-62` |
| [`SecretRequestNotFound`](lib/threads/thread_secrets.py.md#interface-SecretRequestNotFound) | class | ×2 | ×2 | No such request for the thread, or it is not in the state the operation needs. | `src/lib/threads/thread_secrets.py:53-54` |
| [`ShareLinks`](lib/content/share_links.py.md#interface-ShareLinks) | class | ×2 | ×5 | The owner's side: create, inspect and revoke the links of their own resources. | `src/lib/content/share_links.py:96-131` |
| [`TaskCodeUnavailable`](lib/factory_client/factory_task_code.py.md#interface-TaskCodeUnavailable) | class | ×2 | ×3 | The task's code or its base cannot be found any more (or yet). | `src/lib/factory_client/factory_task_code.py:45-46` |
| [`TaskDefinition`](lib/threads/scheduled_tasks.py.md#interface-TaskDefinition) | class | ×2 | ×5 | Either `cwd`, the folder each run starts a new thread in (on `model`, None for the default one), or `thread_id`. | `src/lib/threads/scheduled_tasks.py:80-88` |
| [`TaskDiff`](lib/factory_client/factory_task_code.py.md#interface-TaskDiff) | class | ×2 | ×2 | *files* are all changed files, *omitted* those of them that `diff` leaves out to stay within its size limit. | `src/lib/factory_client/factory_task_code.py:69-77` |
| [`ThreadSecrets`](lib/threads/thread_secrets.py.md#interface-ThreadSecrets) | class | ×2 | ×4 | The secret requests of every thread; callers check thread ownership themselves (`lib.threads.thread_owners`). | `src/lib/threads/thread_secrets.py:85-234` |
| [`ThreadToolStatus`](lib/threads/thread_tool_status.py.md#interface-ThreadToolStatus) | class | ×2 | ×5 | Every thread's tool-server status lines and notices; callers check thread ownership themselves. | `src/lib/threads/thread_tool_status.py:61-110` |
| [`ThreadUiParts`](lib/threads/thread_ui_parts.py.md#interface-ThreadUiParts) | class | ×2 | ×4 | The UI-only parts of every thread; callers check thread ownership themselves (`lib.threads.thread_owners`). | `src/lib/threads/thread_ui_parts.py:72-182` |
| [`ToolNotice`](lib/threads/thread_tool_status.py.md#interface-ToolNotice) | class | ×2 | ×2 | A notice of a thread's tool server; `notice_id` is unique per notice, `action` harness-bridge's `NoticeAction`. | `src/lib/threads/thread_tool_status.py:50-58` |
| [`UiPart`](lib/threads/thread_ui_parts.py.md#interface-UiPart) | class | ×2 | ×2 | One tool call's output for people. | `src/lib/threads/thread_ui_parts.py:50-56` |
| [`UserSettingsStore`](lib/storage/user_settings.py.md#interface-UserSettingsStore) | class | ×2 | ×4 | One user's settings. | `src/lib/storage/user_settings.py:109-129` |
| [`WorkspaceBusy`](lib/threads/thread_workspaces.py.md#interface-WorkspaceBusy) | class | ×2 | ×4 | The workspace's state allows no review or merge now; the message names the state. | `src/lib/threads/thread_workspaces.py:181-185` |
| [`database_url`](lib/storage/db_schema.py.md#interface-database_url) | function | ×2 | ×3 | Return an explicit URL or the required runtime configuration value. | `src/lib/storage/db_schema.py:40-47` |
| [`document_folder`](lib/content/workbench.py.md#interface-document_folder) | function | ×2 | ×4 | The folder of document *stem* of project *slug*, ValueError for an empty, nested or hidden segment or a control… | `src/lib/content/workbench.py:58-60` |
| [`forwardable_headers`](lib/foundation/upstream.py.md#interface-forwardable_headers) | function | ×2 | ×2 | *headers* of a proxied message without the hop-by-hop fields and the lowercase names in *dropped*. | `src/lib/foundation/upstream.py:63-66` |
| [`is_neovim_installed`](lib/host_programs/neovim_session.py.md#interface-is_neovim_installed) | function | ×2 | ×2 | Whether `nvim` is on PATH and the user has a config for it. | `src/lib/host_programs/neovim_session.py:46-49` |
| [`is_project_document`](lib/content/references.py.md#interface-is_project_document) | function | ×2 | ×2 |  | `src/lib/content/references.py:157-159` |
| [`kind_of`](lib/content/attachments.py.md#interface-kind_of) | function | ×2 | ×5 | What an attachment is, by *mime* when given, else by the suffix of *name* alone. | `src/lib/content/attachments.py:67-76` |
| [`machine_settings`](lib/foundation/machine_settings.py.md#interface-machine_settings) | function | ×2 | ×2 | Read the settings; `MachineFileError` for a refused file, `MachineSettingsUnavailable` when the reader fails. | `src/lib/foundation/machine_settings.py:46-55` |
| [`reap_orphans`](lib/foundation/process_owner.py.md#interface-reap_orphans) | function | ×2 | ×2 | SIGKILL the processes of this user whose owner no longer runs (left behind by an earlier backend), return their pids. | `src/lib/foundation/process_owner.py:148-150` |
| [`repeat`](lib/foundation/background.py.md#interface-repeat) | function | ×2 | ×3 | Run now and `every_seconds` after each run's end, or `retry_seconds` after one that failed. | `src/lib/foundation/background.py:22-34` |
| [`resolve_user`](lib/storage/identity_store.py.md#interface-resolve_user) | function | ×2 | ×2 | Return the user owning *login*, registering the user and *device_id* when new, reassigned or not seen recently. | `src/lib/storage/identity_store.py:17-49` |
| [`sync_pdf`](lib/content/attachments.py.md#interface-sync_pdf) | function | ×2 | ×3 | Sync a PDF into the shared library and queue its extraction, returning the parsed markdown when already cached. | `src/lib/content/attachments.py:79-85` |
| [`task_diff`](lib/factory_client/factory_task_code.py.md#interface-task_diff) | function | ×2 | ×2 | The task's code against its base, lockfiles last. A diff over the limit leaves out whole files. | `src/lib/factory_client/factory_task_code.py:196-212` |
| [`under`](lib/content/document_service.py.md#interface-under) | function | ×2 | ×3 | Whether *key* is *prefix* itself or lies below it. | `src/lib/content/document_service.py:69-71` |
| [`upgrade`](lib/storage/db_schema.py.md#interface-upgrade) | function | ×2 | ×2 | Apply each unapplied step in a single transaction. | `src/lib/storage/db_schema.py:85-104` |
| [`Access`](lib/content/share_links.py.md#interface-Access) | constant | ×1 | ×3 |  | `src/lib/content/share_links.py:34` |
| [`AccountUnknown`](lib/machine_sync/claude_accounts.py.md#interface-AccountUnknown) | class | ×1 | ×1 | No parked login has this name. | `src/lib/machine_sync/claude_accounts.py:102-103` |
| [`Action`](../perf/recorder.py.md#interface-Action) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:15` |
| [`AgentRef`](lib/threads/thread_configs.py.md#interface-AgentRef) | class | ×1 | ×2 | harness-bridge's `AgentRef`; `version` None: read live, or, to start with, whatever is current. | `src/lib/threads/thread_configs.py:70-80` |
| [`AgentSandboxRunnerAdapter`](lib/assistant/agent_sandbox_adapter.py.md#interface-AgentSandboxRunnerAdapter) | class | ×1 | ×1 | Bridge one application-lifetime native sandbox into asyncio. | `src/lib/assistant/agent_sandbox_adapter.py:19-32` |
| [`AllowListRefused`](lib/threads/secret_allow_list.py.md#interface-AllowListRefused) | class | ×1 | ×2 | The allow-list file is shared with group or others, or holds a malformed line or a repeated name. | `src/lib/threads/secret_allow_list.py:27-28` |
| [`AnswerRequest`](lib/threads/decision_asks.py.md#interface-AnswerRequest) | class | ×1 | ×1 | Exactly one of `option` (an index into the ask's options) or `text` (the owner's own answer). | `src/lib/threads/decision_asks.py:146-158` |
| [`Ask`](lib/threads/decision_asks.py.md#interface-Ask) | class | ×1 | ×7 |  | `src/lib/threads/decision_asks.py:167-178` |
| [`BackgroundJobs`](lib/foundation/background.py.md#interface-BackgroundJobs) | class | ×1 | ×2 | The jobs that run for the backend's lifetime. | `src/lib/foundation/background.py:37-51` |
| [`C4Model`](lib/content/c4_service.py.md#interface-C4Model) | class | ×1 | ×2 | The model as the UI draws it; only its parse errors are read here, the rest passes through to the browser as is. | `src/lib/content/c4_service.py:35-40` |
| [`C4ServiceUnavailable`](lib/content/c4_service.py.md#interface-C4ServiceUnavailable) | class | ×1 | ×1 | The C4 service is not running or failed internally. | `src/lib/content/c4_service.py:23-24` |
| [`CHAT_SKILLS`](lib/assistant/chat_skills.py.md#interface-CHAT_SKILLS) | constant | ×1 | ×1 |  | `src/lib/assistant/chat_skills.py:25-33` |
| [`COPY_ACTIONS`](lib/previews/preview_plans.py.md#interface-COPY_ACTIONS) | constant | ×1 | ×1 |  | `src/lib/previews/preview_plans.py:59` |
| [`CanvasMutation`](lib/content/canvas_store.py.md#interface-CanvasMutation) | class | ×1 | ×1 |  | `src/lib/content/canvas_store.py:66-82` |
| [`CanvasNotFound`](lib/content/canvas_store.py.md#interface-CanvasNotFound) | class | ×1 | ×1 | The authenticated user does not own the requested canvas snapshot. | `src/lib/content/canvas_store.py:53-54` |
| [`Change`](lib/content/architecture_service.py.md#interface-Change) | class | ×1 | ×5 | Operations over the workspace sources, or over ``edit(sources)`` (hand edits, deletions). | `src/lib/content/architecture_service.py:27-40` |
| [`ChatFileNotFound`](lib/threads/workbench_chats.py.md#interface-ChatFileNotFound) | class | ×1 | ×1 | No file or stored canvas lives at the path. | `src/lib/threads/workbench_chats.py:50-51` |
| [`ChatList`](lib/threads/workbench_chats.py.md#interface-ChatList) | class | ×1 | ×1 | The file's link and its linked threads the user owns and the engine still has, unarchived, in link order. | `src/lib/threads/workbench_chats.py:86-90` |
| [`ChatThreadNotFound`](lib/threads/workbench_chats.py.md#interface-ChatThreadNotFound) | class | ×1 | ×1 | The thread asked for by id is not the user's, or the engine lost it. | `src/lib/threads/workbench_chats.py:54-55` |
| [`ChatTools`](lib/assistant/chat_tools.py.md#interface-ChatTools) | class | ×1 | ×1 | Runs the calls of one turn. Its labels stay unique across all of the turn's calls. | `src/lib/assistant/chat_tools.py:121-231` |
| [`ChatUploads`](lib/content/attachments.py.md#interface-ChatUploads) | class | ×1 | ×3 | The files uploaded into one chat. A filename that would escape the chat's prefix raises InvalidStorageKey. | `src/lib/content/attachments.py:131-253` |
| [`CheckoutReport`](lib/host_files/checkout_watch.py.md#interface-CheckoutReport) | class | ×1 | ×1 | What the watch tells of a checkout. | `src/lib/host_files/checkout_watch.py:55-60` |
| [`CheckoutWatcher`](lib/host_files/checkout_watch.py.md#interface-CheckoutWatcher) | class | ×1 | ×2 | Tells *on_report* of the checkouts of one watch set, by the paths the caller gave; `replace` swaps the set. | `src/lib/host_files/checkout_watch.py:265-308` |
| [`ClaudeAccounts`](lib/machine_sync/claude_accounts.py.md#interface-ClaudeAccounts) | class | ×1 | ×1 |  | `src/lib/machine_sync/claude_accounts.py:83-85` |
| [`ClipboardError`](lib/host_programs/neovim_session.py.md#interface-ClipboardError) | class | ×1 | ×1 | The clipboard could not be read, Neovim shows the message. | `src/lib/host_programs/neovim_session.py:78-79` |
| [`DecidedEntry`](lib/threads/decision_asks.py.md#interface-DecidedEntry) | class | ×1 | ×5 |  | `src/lib/threads/decision_asks.py:212-219` |
| [`DetailValue`](lib/foundation/perf.py.md#interface-DetailValue) | re-export | ×1 | ×12 |  | `src/lib/foundation/perf.py:14-31` |
| [`Deviations`](lib/threads/thread_configs.py.md#interface-Deviations) | class | ×1 | ×1 | A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`. | `src/lib/threads/thread_configs.py:44-67` |
| [`DocumentChats`](lib/threads/workbench_chats.py.md#interface-DocumentChats) | class | ×1 | ×3 | The chats of one user's workbench files. | `src/lib/threads/workbench_chats.py:103-200` |
| [`DocumentScope`](lib/content/document_service.py.md#interface-DocumentScope) | class | ×1 | ×6 | The notes collection (empty slug) or one project's documents: where its files are stored and how they are referenced. | `src/lib/content/document_service.py:75-135` |
| [`EVENT_KEYS`](lib/storage/changes.py.md#interface-EVENT_KEYS) | constant | ×1 | ×1 |  | `src/lib/storage/changes.py:19` |
| [`Entity`](lib/content/canvas_store.py.md#interface-Entity) | constant | ×1 | ×1 |  | `src/lib/content/canvas_store.py:37` |
| [`Entry`](lib/storage/data_store.py.md#interface-Entry) | class | ×1 | ×2 | Listing item. `size` and `revision` are None for directories, `modified` (last write) is set for files where it is… | `src/lib/storage/data_store.py:49-55` |
| [`FACTORY_CLI`](lib/previews/preview_plans.py.md#interface-FACTORY_CLI) | constant | ×1 | ×1 |  | `src/lib/previews/preview_plans.py:55` |
| [`FactoryChanges`](lib/factory_client/factory_changes.py.md#interface-FactoryChanges) | class | ×1 | ×3 | The shared watch of the factory's state: `listen` registers a callback run once per notice on the event loop. | `src/lib/factory_client/factory_changes.py:308-429` |
| [`FedFolders`](lib/previews/preview_plans.py.md#interface-FedFolders) | class | ×1 | ×2 | Where a preview with the data folder *data_dir* and the memory stores *stores* keeps what it is fed. | `src/lib/previews/preview_plans.py:78-108` |
| [`FigureNotDrawable`](lib/assistant/plot_image.py.md#interface-FigureNotDrawable) | class | ×1 | ×1 | Plotly itself fails on the figure, so the user would see no plot either; the message is for the script's author. | `src/lib/assistant/plot_image.py:88-89` |
| [`FileWatcher`](lib/host_files/file_watch.py.md#interface-FileWatcher) | class | ×1 | ×2 | Reports changed paths to *on_change* for one watch set that `replace` swaps as a whole. | `src/lib/host_files/file_watch.py:131-213` |
| [`FindingOutcome`](lib/threads/workspace_reviews.py.md#interface-FindingOutcome) | class | ×1 | ×1 | What the agent did about the finding of this number: fixed it, or rejected it, and how or why in a few words. | `src/lib/threads/workspace_reviews.py:84-89` |
| [`GRAPH`](lib/storage/storage_namespace.py.md#interface-GRAPH) | constant | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:19` |
| [`HostChoice`](lib/machine_sync/machines.py.md#interface-HostChoice) | class | ×1 | ×1 | A host the composer lists. `origin` is where its gigachad answers, None while it does not. | `src/lib/machine_sync/machines.py:183-189` |
| [`InvalidCanvasMutation`](lib/content/canvas_store.py.md#interface-InvalidCanvasMutation) | class | ×1 | ×1 | A mutation would violate the canvas's ID-keyed entity invariant. | `src/lib/content/canvas_store.py:61-62` |
| [`InvalidDocumentName`](lib/content/document_service.py.md#interface-InvalidDocumentName) | class | ×1 | ×1 | A rename target without a usable file name. | `src/lib/content/document_service.py:65-66` |
| [`Kind`](lib/content/share_links.py.md#interface-Kind) | constant | ×1 | ×4 |  | `src/lib/content/share_links.py:33` |
| [`Kind`](lib/content/workbench.py.md#interface-Kind) | constant | ×1 | ×5 |  | `src/lib/content/workbench.py:23` |
| [`LinkedSession`](lib/threads/workbench_chats.py.md#interface-LinkedSession) | class | ×1 | ×1 | The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path. | `src/lib/threads/workbench_chats.py:58-63` |
| [`Login`](lib/model_access/genai_host.py.md#interface-Login) | class | ×1 | ×1 |  | `src/lib/model_access/genai_host.py:305-311` |
| [`LoginMethod`](lib/model_access/genai_host.py.md#interface-LoginMethod) | constant | ×1 | ×1 |  | `src/lib/model_access/genai_host.py:297` |
| [`MAX_REQUEST_TIMEOUT_SECONDS`](lib/threads/thread_secrets.py.md#interface-MAX_REQUEST_TIMEOUT_SECONDS) | constant | ×1 | ×1 |  | `src/lib/threads/thread_secrets.py:42` |
| [`Machine`](lib/machine_sync/machines.py.md#interface-Machine) | class | ×1 | ×3 | One machine; `ssh` is what follows `ssh` on the command line, None for the machine gigachad runs on. | `src/lib/machine_sync/machines.py:121-142` |
| [`MachineFileError`](lib/foundation/machine_settings.py.md#interface-MachineFileError) | class | ×1 | ×1 | The machine file is refused; the message names the file and, if one is at fault, the entry. | `src/lib/foundation/machine_settings.py:19-20` |
| [`MachineSettingsUnavailable`](lib/foundation/machine_settings.py.md#interface-MachineSettingsUnavailable) | class | ×1 | ×1 | The reader itself failed, e.g. without `bun` on PATH: nothing is known about the machine file. | `src/lib/foundation/machine_settings.py:23-24` |
| [`MachineStatus`](lib/machine_sync/machines.py.md#interface-MachineStatus) | class | ×1 | ×1 | What a machine reported just now; `problem` says why it cannot take work, the rest is then unknown or partial. | `src/lib/machine_sync/machines.py:154-167` |
| [`Meta`](lib/storage/data_store.py.md#interface-Meta) | constant | ×1 | ×1 |  | `src/lib/storage/data_store.py:18` |
| [`MutationKind`](lib/content/canvas_store.py.md#interface-MutationKind) | constant | ×1 | ×1 |  | `src/lib/content/canvas_store.py:38` |
| [`NeovimSession`](lib/host_programs/neovim_session.py.md#interface-NeovimSession) | class | ×1 | ×6 | One `nvim` process editing temporary copies of documents, each identified by its app path. | `src/lib/host_programs/neovim_session.py:149-508` |
| [`NewAsk`](lib/threads/decision_asks.py.md#interface-NewAsk) | class | ×1 | ×1 |  | `src/lib/threads/decision_asks.py:119-143` |
| [`NewDecided`](lib/threads/decision_asks.py.md#interface-NewDecided) | class | ×1 | ×1 |  | `src/lib/threads/decision_asks.py:181-191` |
| [`NoHeldMerge`](lib/threads/thread_workspaces.py.md#interface-NoHeldMerge) | class | ×1 | ×1 | No review runs whose merge is on hold. | `src/lib/threads/thread_workspaces.py:212-219` |
| [`NoMergePending`](lib/threads/thread_workspaces.py.md#interface-NoMergePending) | class | ×1 | ×1 | No merge is to follow by itself, or it started already. | `src/lib/threads/thread_workspaces.py:205-209` |
| [`NoReviewToAnswer`](lib/threads/workspace_reviews.py.md#interface-NoReviewToAnswer) | class | ×1 | ×1 | The workspace has no ended review with findings, or not the ones the agent names. | `src/lib/threads/workspace_reviews.py:66-67` |
| [`NoRunner`](lib/machine_sync/machines.py.md#interface-NoRunner) | class | ×1 | ×1 | No machine can take the task; the message says why for each. | `src/lib/machine_sync/machines.py:113-114` |
| [`NotReading`](lib/threads/thread_workspaces.py.md#interface-NotReading) | class | ×1 | ×1 | The agent asked for a worktree though it can change files where it is. | `src/lib/threads/thread_workspaces.py:165-171` |
| [`OpenedChat`](lib/threads/workbench_chats.py.md#interface-OpenedChat) | class | ×1 | ×1 | The thread (camelCase), the file's link, the chat's kind and folder, for a PDF its text and for LaTeX the absolute… | `src/lib/threads/workbench_chats.py:74-83` |
| [`Outcome`](../perf/recorder.py.md#interface-Outcome) | re-export | ×1 | ×2 | from perf/recorder.py | `src/lib/foundation/perf.py:19` |
| [`OutcomeState`](lib/threads/thread_secrets.py.md#interface-OutcomeState) | constant | ×1 | ×1 |  | `src/lib/threads/thread_secrets.py:50` |
| [`OverruleRequest`](lib/threads/decision_asks.py.md#interface-OverruleRequest) | class | ×1 | ×1 |  | `src/lib/threads/decision_asks.py:194-202` |
| [`PDFS`](lib/storage/storage_namespace.py.md#interface-PDFS) | constant | ×1 | ×2 |  | `src/lib/storage/storage_namespace.py:24` |
| [`PREVIEW_PORTS`](lib/foundation/addresses.py.md#interface-PREVIEW_PORTS) | constant | ×1 | ×1 |  | `src/lib/foundation/addresses.py:34` |
| [`PROMPT_MAX_LENGTH`](lib/threads/scheduled_tasks.py.md#interface-PROMPT_MAX_LENGTH) | constant | ×1 | ×1 |  | `src/lib/threads/scheduled_tasks.py:39` |
| [`ParentDiverged`](lib/content/chat_store.py.md#interface-ParentDiverged) | class | ×1 | ×1 | The parent chat gained pairs after the branch point, so a merge would interleave histories. | `src/lib/content/chat_store.py:39-40` |
| [`PathNotAllowed`](lib/threads/workbench_chats.py.md#interface-PathNotAllowed) | class | ×1 | ×1 | The path lies outside the user's file roots. | `src/lib/threads/workbench_chats.py:46-47` |
| [`PlotFailed`](lib/assistant/plots.py.md#interface-PlotFailed) | class | ×1 | ×1 | The script failed or left no figure; the message says why. | `src/lib/assistant/plots.py:111-112` |
| [`PlotImageFailed`](lib/assistant/plot_image.py.md#interface-PlotImageFailed) | class | ×1 | ×1 | The figure could not be drawn as an image; the message says why. | `src/lib/assistant/plot_image.py:84-85` |
| [`PluginHost`](lib/host_programs/plugins.py.md#interface-PluginHost) | class | ×1 | ×1 | Runs the servers of the plugins in use. Lives on the event loop. | `src/lib/host_programs/plugins.py:312-443` |
| [`PostgresKeyRelocator`](lib/content/project_rename.py.md#interface-PostgresKeyRelocator) | class | ×1 | ×1 | Relocates stored documents of one user, rewriting every reference to them in a single Postgres transaction. | `src/lib/content/project_rename.py:343-402` |
| [`Preview`](lib/previews/preview_runtime.py.md#interface-Preview) | class | ×1 | ×4 | A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail. | `src/lib/previews/preview_runtime.py:124-129` |
| [`PreviewNotConfigured`](lib/previews/preview_runtime.py.md#interface-PreviewNotConfigured) | class | ×1 | ×1 | The workspace's `factory.yaml` has no `preview` section. | `src/lib/previews/preview_runtime.py:110-111` |
| [`ProjectExists`](lib/content/project_store.py.md#interface-ProjectExists) | class | ×1 | ×1 | A new project's directory is already taken. | `src/lib/content/project_store.py:30-31` |
| [`ProjectNotFound`](lib/content/document_service.py.md#interface-ProjectNotFound) | class | ×1 | ×1 | A project scope names a project the catalog does not have. | `src/lib/content/document_service.py:61-62` |
| [`PromptNameConflict`](lib/model_access/prompt_store.py.md#interface-PromptNameConflict) | class | ×1 | ×1 | Another prompt already has the slug of the new one. | `src/lib/model_access/prompt_store.py:73-74` |
| [`PtyProcess`](lib/host_programs/pty_process.py.md#interface-PtyProcess) | class | ×1 | ×3 | One process in its own session on a PTY; a program whose output is not read gets blocked. | `src/lib/host_programs/pty_process.py:50-185` |
| [`ROLE_NAME_PATTERN`](lib/threads/thread_configs.py.md#interface-ROLE_NAME_PATTERN) | constant | ×1 | ×1 |  | `src/lib/threads/thread_configs.py:32` |
| [`Released`](lib/content/references.py.md#interface-Released) | class | ×1 | ×1 | What a delete let go of, cleaned up by `References.release` once the delete committed. | `src/lib/content/references.py:185-205` |
| [`RemoteJupyterHost`](lib/host_programs/jupyter_service.py.md#interface-RemoteJupyterHost) | class | ×1 | ×6 | `JupyterHost` in the Jupyter service, safe to call from any thread. | `src/lib/host_programs/jupyter_service.py:56-157` |
| [`RemotePluginHost`](lib/host_programs/plugin_service.py.md#interface-RemotePluginHost) | class | ×1 | ×1 | `PluginHost` in the plugin service; `UpstreamUnavailable` when it does not answer. Lives on the event loop. | `src/lib/host_programs/plugin_service.py:29-85` |
| [`ReviewFix`](lib/threads/workspace_reviews.py.md#interface-ReviewFix) | class | ×1 | ×1 |  | `src/lib/threads/workspace_reviews.py:92-94` |
| [`ReviewLimitReached`](lib/threads/thread_workspaces.py.md#interface-ReviewLimitReached) | class | ×1 | ×1 | The agent had its `MAX_REVIEWS` reviews since the user last had a say. | `src/lib/threads/thread_workspaces.py:196-202` |
| [`RoleName`](lib/threads/thread_configs.py.md#interface-RoleName) | constant | ×1 | ×1 |  | `src/lib/threads/thread_configs.py:33` |
| [`Runner`](lib/machine_sync/machines.py.md#interface-Runner) | class | ×1 | ×1 | A reserved place on a machine: the session to run the job in. | `src/lib/machine_sync/machines.py:192-200` |
| [`RunnerRequest`](lib/machine_sync/machines.py.md#interface-RunnerRequest) | class | ×1 | ×1 | What a task needs. | `src/lib/machine_sync/machines.py:170-180` |
| [`SYS_OCR_TEXT_EXTRACTION`](lib/assistant/non_user_prompts.py.md#interface-SYS_OCR_TEXT_EXTRACTION) | constant | ×1 | ×1 |  | `src/lib/assistant/non_user_prompts.py:8-28` |
| [`Schedule`](lib/threads/scheduled_tasks.py.md#interface-Schedule) | class | ×1 | ×2 | Exactly one of `cron`, `every_minutes` and `run_at`; a `run_at` without an offset is a wall time of `timezone`. | `src/lib/threads/scheduled_tasks.py:67-77` |
| [`SecretHandleUnusable`](lib/threads/thread_secrets.py.md#interface-SecretHandleUnusable) | class | ×1 | ×1 | The thread's request holds no reference to fetch: still open, declined, or answered with a value. | `src/lib/threads/thread_secrets.py:57-58` |
| [`SecretNameUnknown`](lib/threads/secret_allow_list.py.md#interface-SecretNameUnknown) | class | ×1 | ×1 | The name is not on the allow list. | `src/lib/threads/secret_allow_list.py:31-32` |
| [`SecretRequest`](lib/threads/thread_secrets.py.md#interface-SecretRequest) | class | ×1 | ×1 |  | `src/lib/threads/thread_secrets.py:70-74` |
| [`SessionsAtWork`](lib/threads/thread_workspaces.py.md#interface-SessionsAtWork) | class | ×1 | ×1 | Sessions work in the worktree that was to be released; the message names them. | `src/lib/threads/thread_workspaces.py:188-193` |
| [`SettingChange`](lib/machine_sync/settings_sync.py.md#interface-SettingChange) | class | ×1 | ×2 | A value and when it was chosen; `value` is None once it was removed, a document's value is its text. | `src/lib/machine_sync/settings_sync.py:80-84` |
| [`ShareGrant`](lib/content/share_links.py.md#interface-ShareGrant) | class | ×1 | ×10 | What a live secret grants: its owner's resource, acted on with the owner's authority. | `src/lib/content/share_links.py:84-88` |
| [`ShareTarget`](lib/content/share_links.py.md#interface-ShareTarget) | class | ×1 | ×2 | One shareable resource of a user: a document key or an asset path. | `src/lib/content/share_links.py:64-80` |
| [`ShareTargetNotFound`](lib/content/share_links.py.md#interface-ShareTargetNotFound) | class | ×1 | ×1 | The owner has no such resource to share. | `src/lib/content/share_links.py:38-39` |
| [`SignInFlow`](lib/model_access/genai_host.py.md#interface-SignInFlow) | class | ×1 | ×3 |  | `src/lib/model_access/genai_host.py:346-354` |
| [`Snapshot`](lib/content/architecture_workspace.py.md#interface-Snapshot) | class | ×1 | ×1 | Workspace contents plus the revisions a commit must still match. | `src/lib/content/architecture_workspace.py:66-74` |
| [`StandInScope`](lib/previews/preview_plans.py.md#interface-StandInScope) | class | ×1 | ×1 | What a stand-in shows and lets a preview change. | `src/lib/previews/preview_plans.py:112-139` |
| [`StatusLine`](lib/threads/thread_tool_status.py.md#interface-StatusLine) | class | ×1 | ×1 |  | `src/lib/threads/thread_tool_status.py:42-46` |
| [`StoreItemDetail`](lib/model_access/genai_host.py.md#interface-StoreItemDetail) | class | ×1 | ×3 |  | `src/lib/model_access/genai_host.py:414-418` |
| [`StoreItemPage`](lib/model_access/genai_host.py.md#interface-StoreItemPage) | class | ×1 | ×1 |  | `src/lib/model_access/genai_host.py:421-424` |
| [`THUMBNAIL_MIME`](lib/model_access/completions.py.md#interface-THUMBNAIL_MIME) | constant | ×1 | ×1 |  | `src/lib/model_access/completions.py:201` |
| [`TITLE_MAX_LENGTH`](lib/threads/scheduled_tasks.py.md#interface-TITLE_MAX_LENGTH) | constant | ×1 | ×1 |  | `src/lib/threads/scheduled_tasks.py:38` |
| [`TaskNotFound`](lib/threads/scheduled_tasks.py.md#interface-TaskNotFound) | class | ×1 | ×1 | The user has no such task. | `src/lib/threads/scheduled_tasks.py:59-60` |
| [`TaskRefused`](lib/threads/scheduled_tasks.py.md#interface-TaskRefused) | class | ×1 | ×1 | The task cannot be as asked; the message says why. | `src/lib/threads/scheduled_tasks.py:55-56` |
| [`TaskRun`](lib/threads/scheduled_tasks.py.md#interface-TaskRun) | class | ×1 | ×1 | `thread_id` is None until the run reached a thread. | `src/lib/threads/scheduled_tasks.py:91-100` |
| [`TaskRunning`](lib/threads/scheduled_tasks.py.md#interface-TaskRunning) | class | ×1 | ×1 | The task's last run has not ended yet. | `src/lib/threads/scheduled_tasks.py:63-64` |
| [`ThreadConfig`](lib/threads/thread_configs.py.md#interface-ThreadConfig) | class | ×1 | ×3 | A thread's role (file `roles/&lt;role>.role.md`), its agent and its deviations. | `src/lib/threads/thread_configs.py:98-101` |
| [`ThreadConfigs`](lib/threads/thread_configs.py.md#interface-ThreadConfigs) | class | ×1 | ×3 | The configuration record of every thread; callers check thread ownership themselves. | `src/lib/threads/thread_configs.py:104-174` |
| [`ThreadWorkspace`](lib/threads/thread_workspaces.py.md#interface-ThreadWorkspace) | class | ×1 | ×3 | A thread's factory workspace: its branch, its folder (None once released) and its state. | `src/lib/threads/thread_workspaces.py:248-267` |
| [`ToolOptions`](lib/assistant/chat_tools.py.md#interface-ToolOptions) | class | ×1 | ×2 | The per-request settings the browser owns. | `src/lib/assistant/chat_tools.py:78-82` |
| [`Topics`](lib/factory_client/factory_changes.py.md#interface-Topics) | unknown | ×1 | ×1 |  | `src/lib/factory_client/factory_changes.py` |
| [`UnsupportedPath`](lib/content/workbench.py.md#interface-UnsupportedPath) | class | ×1 | ×2 | The workbench does not work on what the path names, the message says why. | `src/lib/content/workbench.py:31-32` |
| [`UpstreamClient`](lib/foundation/upstream.py.md#interface-UpstreamClient) | class | ×1 | ×1 | One upstream service: its URL (from *env*, else *default*), its *label* in errors and its default timeout. | `src/lib/foundation/upstream.py:93-159` |
| [`UsageUnavailable`](lib/model_access/provider_usage.py.md#interface-UsageUnavailable) | class | ×1 | ×2 | genai-host did not answer, or answered something unreadable, and no provider has a recent report. | `src/lib/model_access/provider_usage.py:41-42` |
| [`UserSettings`](lib/storage/user_settings.py.md#interface-UserSettings) | class | ×1 | ×5 | Every per-user setting; None means unset, the frontend's default applies. | `src/lib/storage/user_settings.py:75-93` |
| [`View`](lib/content/share_links.py.md#interface-View) | constant | ×1 | ×1 |  | `src/lib/content/share_links.py:35` |
| [`WorkspacePreview`](lib/previews/workspace_preview.py.md#interface-WorkspacePreview) | class | ×1 | ×2 | A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`). | `src/lib/previews/workspace_preview.py:93-104` |
| [`WorkspaceTargets`](lib/factory_client/factory_workspaces.py.md#interface-WorkspaceTargets) | class | ×1 | ×1 | The branches a workspace can fork from and land on; `current` is the checkout's own, preselected. | `src/lib/factory_client/factory_workspaces.py:185-195` |
| [`_is_chat_key`](lib/content/chat_store.py.md#interface-_is_chat_key) | function | ×1 | ×1 | Whether the file at storage *key* is a chat. | `src/lib/content/chat_store.py:619-621` |
| [`_tree_meta`](lib/content/chat_store.py.md#interface-_tree_meta) | function | ×1 | ×1 | Tree fields, title and what the messages of a parsed chat use, stored beside it. None when *raw* is no chat. | `src/lib/content/chat_store.py:708-728` |
| [`action`](../perf/recorder.py.md#interface-action) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:21` |
| [`address`](lib/foundation/addresses.py.md#interface-address) | function | ×1 | ×1 | The address of *entry* in one of `ADDRESS_SECTIONS`; an unknown name raises `KeyError`. | `src/lib/foundation/addresses.py:37-39` |
| [`all_mounted_folders`](lib/host_files/file_roots_repository.py.md#interface-all_mounted_folders) | function | ×1 | ×1 | The mounted folders of every user, as registered: `~` may stand for the home directory. | `src/lib/host_files/file_roots_repository.py:18-22` |
| [`annotation_canvas`](lib/content/references.py.md#interface-annotation_canvas) | function | ×1 | ×1 | The annotation canvas key of the PDF with *sha256*, created empty on first use, recording the *host* file opened with… | `src/lib/content/references.py:167-181` |
| [`architecture_prefix`](lib/storage/storage_namespace.py.md#interface-architecture_prefix) | function | ×1 | ×1 | One LikeC4 workspace per project: its `.c4` sources plus `.likec4/` saved layouts. | `src/lib/storage/storage_namespace.py:90-92` |
| [`attach_host_file`](lib/content/attachments.py.md#interface-attach_host_file) | function | ×1 | ×1 | A mounted *file* as a live reference: a PDF with its cached markdown, anything else with its UTF-8 text. | `src/lib/content/attachments.py:97-104` |
| [`attach_library_pdf`](lib/content/attachments.py.md#interface-attach_library_pdf) | function | ×1 | ×1 | A library PDF key (`PDFs/&lt;name>`, what older chats stored) with its cached markdown. Raises StorageNotFoundError. | `src/lib/content/attachments.py:114-123` |
| [`attach_project_pdf`](lib/content/attachments.py.md#interface-attach_project_pdf) | function | ×1 | ×1 | The stored project PDF *key* with its cached markdown, its bytes *content* first synced into the shared library. | `src/lib/content/attachments.py:107-111` |
| [`build_tree`](lib/host_files/file_walk.py.md#interface-build_tree) | function | ×1 | ×1 | Folder and file nodes below *directory*, folders without listed files pruned. | `src/lib/host_files/file_walk.py:193-214` |
| [`bun_program`](lib/previews/preview_plans.py.md#interface-bun_program) | function | ×1 | ×1 | The bun program itself on *path*: a version manager's shim needs a PATH the stand-in does not give. | `src/lib/previews/preview_plans.py:244-249` |
| [`called_skill`](lib/assistant/chat_skills.py.md#interface-called_skill) | function | ×1 | ×1 | The skill the typed text of *message* opens with and what it asks of it, attached files included. None when it calls… | `src/lib/assistant/chat_skills.py:40-46` |
| [`cancel_jobs`](lib/foundation/heavy_jobs.py.md#interface-cancel_jobs) | function | ×1 | ×1 | Stop every running job and refuse new ones until `reset_cancel`. | `src/lib/foundation/heavy_jobs.py:59-64` |
| [`canonical_snapshot`](lib/content/canvas_store.py.md#interface-canonical_snapshot) | function | ×1 | ×1 | Parse stored canvas bytes into the ID-keyed v1 shape; fail closed on anything else. | `src/lib/content/canvas_store.py:135-173` |
| [`canvas_key`](lib/threads/workbench_chats.py.md#interface-canvas_key) | function | ×1 | ×1 | *path* as a stored `.canvas` key, None for anything else. Its chat is linked by the key, which renames and moves… | `src/lib/threads/workbench_chats.py:203-209` |
| [`canvas_meta`](lib/content/references.py.md#interface-canvas_meta) | function | ×1 | ×1 | The meta stored beside a canvas: its references. | `src/lib/content/references.py:105-107` |
| [`close_postgres_pool`](lib/storage/postgres_pool.py.md#interface-close_postgres_pool) | function | ×1 | ×1 | Release database connections during backend shutdown. | `src/lib/storage/postgres_pool.py:128-133` |
| [`data_dir`](../perf/recorder.py.md#interface-data_dir) | re-export | ×1 | ×2 | from perf/recorder.py | `src/lib/foundation/perf.py:23` |
| [`decision_changes`](lib/threads/decision_asks.py.md#interface-decision_changes) | function | ×1 | ×1 | Listen on one dedicated connection; yields the `DecisionList` of each announced change, on any worker. | `src/lib/threads/decision_asks.py:295-298` |
| [`document_meta`](lib/content/document_library.py.md#interface-document_meta) | function | ×1 | ×2 | Describe a document for the API: path (logical key, or absolute for a FileRoots reference), name, MIME. | `src/lib/content/document_library.py:19-22` |
| [`dump_json`](lib/foundation/json_io.py.md#interface-dump_json) | function | ×1 | ×1 | Serialize *data* in the stored format: compact, unescaped unicode, UTF-8. ValueError when a text cannot be encoded. | `src/lib/foundation/json_io.py:21-27` |
| [`factory_actions`](lib/factory_client/factory_cli.py.md#interface-factory_actions) | function | ×1 | ×1 | The factory core's `ACTIONS`: each action's summary, JSON schema of its params and whether it changes anything. | `src/lib/factory_client/factory_cli.py:113-118` |
| [`factory_call`](lib/factory_client/factory_cli.py.md#interface-factory_call) | function | ×1 | ×1 | Run the factory core's *action* with *params*, as the Pi session *origin* when given; its result, None without one. | `src/lib/factory_client/factory_cli.py:64-72` |
| [`factory_home`](lib/factory_client/factory_changes.py.md#interface-factory_home) | function | ×1 | ×2 | The factory's state folder in Pi's agent folder, resolved on every call. | `src/lib/factory_client/factory_changes.py:151-153` |
| [`find_grant`](lib/content/share_links.py.md#interface-find_grant) | function | ×1 | ×2 | What a live secret grants, None for an unknown, rotated or revoked one. | `src/lib/content/share_links.py:134-147` |
| [`folders_shown`](lib/host_files/file_roots.py.md#interface-folders_shown) | function | ×1 | ×1 | Which folders `FileRoots.tree` lists: the *expanded* ones, everything in the *whole* ones, and the way to both. | `src/lib/host_files/file_roots.py:67-82` |
| [`forget_report`](lib/model_access/provider_usage.py.md#interface-forget_report) | function | ×1 | ×2 | Drop the last good report of *provider*: it belongs to another account now. | `src/lib/model_access/provider_usage.py:187-190` |
| [`get_preview`](lib/previews/factory_preview.py.md#interface-get_preview) | function | ×1 | ×1 | The preview of *task_id*, None when none was started or it was stopped. | `src/lib/previews/factory_preview.py:162-171` |
| [`git_text`](lib/foundation/git.py.md#interface-git_text) | function | ×1 | ×3 | Stdout of ``git -C directory *args``, *errors* as in `run_git`. Any failure raises GitError with git's stderr (else… | `src/lib/foundation/git.py:71-84` |
| [`head_cursor`](lib/storage/changes.py.md#interface-head_cursor) | function | ×1 | ×1 | Return this user's highest change sequence, 0 before their first change. | `src/lib/storage/changes.py:89-92` |
| [`holds_root_document`](lib/host_files/latex.py.md#interface-holds_root_document) | function | ×1 | ×1 | Whether *folder* itself holds a root `.tex` document, so it is a LaTeX project folder. | `src/lib/host_files/latex.py:430-432` |
| [`image_thumbnail`](lib/model_access/completions.py.md#interface-image_thumbnail) | function | ×1 | ×1 | *content* as a small WebP, None when it is no image Pillow reads or is smaller as it is. | `src/lib/model_access/completions.py:206-215` |
| [`install_stand_in`](lib/previews/preview_plans.py.md#interface-install_stand_in) | function | ×1 | ×1 | Write the stand-in for the factory's CLI *command*, its two factory homes, what it runs with, and last the command… | `src/lib/previews/preview_plans.py:252-285` |
| [`is_canvas_key`](lib/content/canvas_store.py.md#interface-is_canvas_key) | function | ×1 | ×3 |  | `src/lib/content/canvas_store.py:110-111` |
| [`is_recording`](../perf/recorder.py.md#interface-is_recording) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:24` |
| [`kind_of`](lib/content/workbench.py.md#interface-kind_of) | function | ×1 | ×1 | The workbench kind of *path* by its suffix, case-insensitive, None for a file the workbench does not edit. | `src/lib/content/workbench.py:35-37` |
| [`latest_changes`](lib/storage/changes.py.md#interface-latest_changes) | function | ×1 | ×1 | Return this user's latest change per resource after `since`, oldest first, keyed by `EVENT_KEYS`. | `src/lib/storage/changes.py:66-86` |
| [`library_pdf`](lib/storage/storage_namespace.py.md#interface-library_pdf) | function | ×1 | ×1 | A PDF in the user's shared library. | `src/lib/storage/storage_namespace.py:69-71` |
| [`list_directories`](lib/host_files/host_access.py.md#interface-list_directories) | function | ×1 | ×1 | Resolve *path* (`~` expanded) and list its subdirectory names, hidden ones included. | `src/lib/host_files/host_access.py:101-112` |
| [`load_json`](lib/foundation/json_io.py.md#interface-load_json) | function | ×1 | ×1 | Parse a stored document. ValueError when it is malformed. | `src/lib/foundation/json_io.py:12-18` |
| [`main_checkout`](lib/foundation/git.py.md#interface-main_checkout) | function | ×1 | ×3 | The primary checkout of the repository whose work tree holds *directory*, None outside a work tree. | `src/lib/foundation/git.py:129-141` |
| [`may_move_project_folders`](lib/content/project_store.py.md#interface-may_move_project_folders) | function | ×1 | ×1 | Whether a rename by *user_id* of project *slug* may take the host's folders of that name along. | `src/lib/content/project_store.py:94-100` |
| [`mime_for`](lib/foundation/mime.py.md#interface-mime_for) | function | ×1 | ×3 | Best-effort MIME for a document path: PDF and registered types by suffix, everything else is text. | `src/lib/foundation/mime.py:9-18` |
| [`new_folder`](lib/content/workbench.py.md#interface-new_folder) | function | ×1 | ×2 | Create *folder* with its missing parents. When the block raises, the topmost folder it created is removed with… | `src/lib/content/workbench.py:64-74` |
| [`normalize_canvas_key`](lib/content/canvas_store.py.md#interface-normalize_canvas_key) | function | ×1 | ×1 | Return a logical canvas key, rejecting paths outside document storage. | `src/lib/content/canvas_store.py:99-107` |
| [`offered_tools`](lib/assistant/chat_tools.py.md#interface-offered_tools) | function | ×1 | ×1 | Every tool of the chat route for such a login. | `src/lib/assistant/chat_tools.py:107-110` |
| [`owned_environment`](lib/foundation/process_owner.py.md#interface-owned_environment) | function | ×1 | ×1 | *environment* for a child of this process, marked as owned by it. | `src/lib/foundation/process_owner.py:81-83` |
| [`prepare_search`](lib/host_files/file_search.py.md#interface-prepare_search) | function | ×1 | ×1 | Have a listing ready for the searches about to come. | `src/lib/host_files/file_search.py:70-72` |
| [`project_folder`](lib/host_files/project_folder.py.md#interface-project_folder) | function | ×1 | ×1 | The project's linked root, else the first mount named like it, else None. | `src/lib/host_files/project_folder.py:24-28` |
| [`project_states`](lib/content/project_store.py.md#interface-project_states) | function | ×1 | ×1 | `(slug, state)` of the projects in *slugs*, of every user but *except_user*: for callers that know a folder, not its… | `src/lib/content/project_store.py:83-91` |
| [`provider_usage`](lib/model_access/provider_usage.py.md#interface-provider_usage) | function | ×1 | ×1 | Usage per provider, the shape the route returns as is. | `src/lib/model_access/provider_usage.py:193-232` |
| [`providers_for_ui`](lib/model_access/model_provider_store.py.md#interface-providers_for_ui) | function | ×1 | ×1 | The stored catalog plus the OpenAI default when `OPENAI_API_KEY` is set, and in a preview the factory's models. | `src/lib/model_access/model_provider_store.py:46-51` |
| [`read_text`](lib/storage/data_store.py.md#interface-read_text) | function | ×1 | ×1 |  | `src/lib/storage/data_store.py:115-117` |
| [`read_text_or_none`](lib/content/attachments.py.md#interface-read_text_or_none) | function | ×1 | ×1 | The UTF-8 text of *path* (universal newlines), `None` when it is not valid UTF-8. | `src/lib/content/attachments.py:59-64` |
| [`receive`](lib/machine_sync/settings_sync.py.md#interface-receive) | function | ×1 | ×1 | Take over what another host has newer, return what this one has newer. | `src/lib/machine_sync/settings_sync.py:284-290` |
| [`redeem_reset`](lib/model_access/provider_usage.py.md#interface-redeem_reset) | function | ×1 | ×1 | Spend one banked reset of the Claude login Pi uses; returns Anthropic's result (`reset`, `cooldown`, ...). | `src/lib/model_access/provider_usage.py:96-116` |
| [`remove_fed_data`](lib/previews/preview_plans.py.md#interface-remove_fed_data) | function | ×1 | ×1 | Remove all a feeding wrote, the stand-in last: while fed data is there, it guards it. | `src/lib/previews/preview_plans.py:194-201` |
| [`render_theme_css`](lib/host_files/os_theme.py.md#interface-render_theme_css) | function | ×1 | ×1 | CSS overriding the fallback scheme, or None when there is no usable palette file. | `src/lib/host_files/os_theme.py:16-28` |
| [`repository_top`](lib/foundation/git.py.md#interface-repository_top) | function | ×1 | ×1 | The top of the work tree holding *directory*, None outside one. | `src/lib/foundation/git.py:187-192` |
| [`request_runner`](lib/machine_sync/machines.py.md#interface-request_runner) | function | ×1 | ×1 | Reserve a place on the best machine for *request*. Raises `NoRunner`. | `src/lib/machine_sync/machines.py:265-299` |
| [`require_diffable`](lib/factory_client/factory_task_code.py.md#interface-require_diffable) | function | ×1 | ×1 | Raise `TaskCodeUnavailable` unless the task is merged, or has a target and a branch with a commit. | `src/lib/factory_client/factory_task_code.py:122-131` |
| [`require_kind`](lib/content/workbench.py.md#interface-require_kind) | function | ×1 | ×1 | `kind_of` *path*, `UnsupportedPath` for a file the workbench does not edit. | `src/lib/content/workbench.py:40-45` |
| [`require_project`](lib/content/architecture_service.py.md#interface-require_project) | function | ×1 | ×3 | Raise ``ArchitectureNotFound`` unless *slug* is one of the user's projects. | `src/lib/content/architecture_service.py:43-48` |
| [`reset_cancel`](lib/foundation/heavy_jobs.py.md#interface-reset_cancel) | function | ×1 | ×1 |  | `src/lib/foundation/heavy_jobs.py:67-68` |
| [`resolve_chat_image_paths`](lib/assistant/image_paths.py.md#interface-resolve_chat_image_paths) | function | ×1 | ×1 | Load the named uploads, optionally downscaled to 2048 tokens. | `src/lib/assistant/image_paths.py:57-69` |
| [`restore_library_image`](lib/content/attachment_materialize.py.md#interface-restore_library_image) | function | ×1 | ×1 | Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy. | `src/lib/content/attachment_materialize.py:100-117` |
| [`sandbox_asset`](lib/storage/storage_namespace.py.md#interface-sandbox_asset) | function | ×1 | ×1 | Content-addressed asset key shared across all chats. | `src/lib/storage/storage_namespace.py:168-170` |
| [`search_files`](lib/host_files/file_search.py.md#interface-search_files) | function | ×1 | ×1 | The *limit* best matches of *query* as ``{path, name}``, best first. Within *folder* only its files, by their path in… | `src/lib/host_files/file_search.py:92-108` |
| [`seed_prompts`](lib/model_access/prompt_store.py.md#interface-seed_prompts) | function | ×1 | ×1 | Initialize editable prompts once from the shipped defaults. | `src/lib/model_access/prompt_store.py:54-70` |
| [`split_source_path`](lib/content/architecture_workspace.py.md#interface-split_source_path) | function | ×1 | ×1 | ``("shop", "backend/api.c4")`` for the logical path ``graph/shop/backend/api.c4``, else None. | `src/lib/content/architecture_workspace.py:58-62` |
| [`start_preview`](lib/previews/factory_preview.py.md#interface-start_preview) | function | ×1 | ×1 | Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it… | `src/lib/previews/factory_preview.py:60-77` |
| [`start_recording`](../perf/recorder.py.md#interface-start_recording) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:28` |
| [`stop_preview`](lib/previews/preview_runtime.py.md#interface-stop_preview) | function | ×1 | ×1 | End the preview of *task_id*: its process groups (SIGTERM, then SIGKILL), its database, its directory. | `src/lib/previews/preview_runtime.py:436-445` |
| [`stop_recording`](../perf/recorder.py.md#interface-stop_recording) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:29` |
| [`stream_chat_with_tools`](lib/assistant/chat_tools.py.md#interface-stream_chat_with_tools) | function | ×1 | ×1 | Stream a turn that may call the *enabled* tools. | `src/lib/assistant/chat_tools.py:234-248` |
| [`suffix_of`](lib/content/workbench.py.md#interface-suffix_of) | function | ×1 | ×2 | The file suffix of a new document of *kind*. | `src/lib/content/workbench.py:48-50` |
| [`sync_library_pdf`](lib/content/attachment_materialize.py.md#interface-sync_library_pdf) | function | ×1 | ×1 | `replace_library_pdf`, skipped when the library copy already equals *content*. Returns the SHA-256 of *content*. | `src/lib/content/attachment_materialize.py:58-63` |
| [`tally`](../perf/recorder.py.md#interface-tally) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:30` |
| [`task_folder`](lib/factory_client/factory_task_code.py.md#interface-task_folder) | function | ×1 | ×1 | The folder that holds the task's code now; `TaskCodeUnavailable` when an unmerged task has none. | `src/lib/factory_client/factory_task_code.py:90-97` |
| [`text_over`](lib/foundation/text_merge.py.md#interface-text_over) | function | ×1 | ×1 | The text to store when *content*, made from *base*, is written to the file *name* that holds *stored*. | `src/lib/foundation/text_merge.py:31-42` |
| [`thread_changes`](lib/threads/thread_owners.py.md#interface-thread_changes) | function | ×1 | ×1 | Listen on one dedicated connection; yields the ids `announce_change` was given, of every user, on any worker. | `src/lib/threads/thread_owners.py:93-96` |
| [`walk_files`](lib/host_files/file_walk.py.md#interface-walk_files) | function | ×1 | ×1 | Yield listed files below *base*, skipping ignored entries and not following directory symlinks. | `src/lib/host_files/file_walk.py:168-175` |
| [`with_packed_points`](lib/content/canvas_store.py.md#interface-with_packed_points) | function | ×1 | ×1 | A copy of the canonical *document* for the wire whose strokes hold `packedPoints` in place of `points`. | `src/lib/content/canvas_store.py:382-393` |
| [`write_atomically`](lib/foundation/atomic_write.py.md#interface-write_atomically) | function | ×1 | ×1 | Replace *path* with *content*, False instead when *unless* holds after the write, right before the rename. | `src/lib/foundation/atomic_write.py:22-44` |

**`FileRoots`** · `src/lib/host_files/file_roots.py:85-327` · class · ×16 files · ×75 uses

```python
class FileRoots
```

All access to the user's file-root roots goes through this class.

**`get_postgres_pool`** · `src/lib/storage/postgres_pool.py:111-125` · function · ×13 files · ×49 uses

```python
def get_postgres_pool() -> ConnectionPool
```

Return the process-wide connection pool for Postgres storage.

**`AssetStore`** · `src/lib/storage/asset_store.py:51-186` · class · ×9 files · ×28 uses

```python
class AssetStore
```

A binary asset store permanently scoped to one authenticated user.

**`ProjectStore`** · `src/lib/content/project_store.py:103-482` · class · ×9 files · ×33 uses

```python
class ProjectStore
```

Owns all project-catalog reads/writes, slug generation, kanban CRUD, and tab management.

**`UpstreamUnavailable`** · `src/lib/foundation/upstream.py:25-26` · class · ×9 files · ×9 uses

```python
class UpstreamUnavailable(Exception)
```

The upstream service does not answer.

**`ThreadOwners`** · `src/lib/threads/thread_owners.py:117-250` · class · ×7 files · ×12 uses

```python
class ThreadOwners
```

One user's view of thread ownership.

**`DataStore`** · `src/lib/storage/data_store.py:68-112` · class · ×6 files · ×29 uses

```python
class DataStore(ByteStore, Protocol)
```

Key-addressed byte store. A stale `expected` revision raises StorageConflictError, as does `ABSENT` for a key that is taken.

**`InvalidStorageKey`** · `src/lib/storage/data_store.py:33-34` · class · ×6 files · ×7 uses

```python
class InvalidStorageKey(ValueError)
```

A caller supplied an absolute or traversal-containing storage key.

**`StorageNotFoundError`** · `src/lib/storage/data_store.py:29-30` · class · ×6 files · ×11 uses

```python
class StorageNotFoundError(StorageError, FileNotFoundError)
```

A requested storage key does not exist.

**`UpstreamRequestFailed`** · `src/lib/foundation/upstream.py:33-38` · class · ×6 files · ×7 uses

```python
class UpstreamRequestFailed(Exception)
```

The upstream service refused the request, `status` and `message` are its own.

**`DiskFiles`** · `src/lib/host_files/disk_files.py:23-68` · class · ×5 files · ×11 uses

```python
class DiskFiles
```

Creates and overwrites files under the file roots and records the change.

**`StorageConflictError`** · `src/lib/storage/data_store.py:25-26` · class · ×5 files · ×8 uses

```python
class StorageConflictError(StorageError)
```

A file changed after the caller read the revision it is trying to save.

**`ThreadImports`** · `src/lib/threads/thread_imports.py:68-106` · class · ×5 files · ×6 uses

```python
class ThreadImports
```

The `imported_threads` record of every user; ownership stays with `lib.threads.thread_owners`.

**`ThreadNotOwned`** · `src/lib/threads/thread_owners.py:83-84` · class · ×5 files · ×9 uses

```python
class ThreadNotOwned(LookupError)
```

The user does not own the thread, or no such thread is registered.

**`UserScope`** · `src/lib/storage/changes.py:29-63` · class · ×5 files · ×24 uses

```python
class UserScope
```

One authenticated user (and the device acting for them) over the shared connection pool.

**`ArchitectureStore`** · `src/lib/content/architecture_workspace.py:164-258` · class · ×4 files · ×11 uses

```python
class ArchitectureStore
```

Reads and commits the workspace rooted at one location of *files*.

**`ContractModel`** · `src/lib/model_access/genai_host.py:100-103` · class · ×4 files · ×62 uses

```python
class ContractModel(BaseModel)
```

genai-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes).

**`GitError`** · `src/lib/foundation/git.py:67-68` · class · ×4 files · ×5 uses

```python
class GitError(RuntimeError)
```

A git command failed, with git's own message (or the timeout/OS error).

**`ModelProviderStore`** · `src/lib/model_access/model_provider_store.py:176-259` · class · ×4 files · ×7 uses

```python
class ModelProviderStore
```

Persists the editable provider catalog, defaults and tab order in the ``model`` namespace.

**`UpstreamContractError`** · `src/lib/foundation/upstream.py:29-30` · class · ×4 files · ×6 uses

```python
class UpstreamContractError(Exception)
```

The upstream service answered with a shape the adapter does not know.

**`is_foreign_thread`** · `src/lib/threads/own_threads.py:19-30` · function · ×4 files · ×4 uses

```python
def is_foreign_thread(thread_id: str) -> bool
```

Whether this process is a preview that did not create the thread.

**`validate_key`** · `src/lib/storage/data_store.py:147-164` · function · ×4 files · ×4 uses

```python
def validate_key(key: str, *, allow_empty: bool = False) -> str
```

Normalize a logical key and reject paths outside the storage root.

**`ArchitectureError`** · `src/lib/content/architecture_workspace.py:50-51` · class · ×3 files · ×3 uses

```python
class ArchitectureError(ValueError)
```

A request the workspace cannot honour.

**`CanvasMutationStore`** · `src/lib/content/canvas_store.py:274-361` · class · ×3 files · ×9 uses

```python
class CanvasMutationStore
```

Serialize one user's canvas mutations and materialize them atomically.

**`ChatCleanup`** · `src/lib/assistant/chat_cleanup.py:13-39` · class · ×3 files · ×6 uses

```python
class ChatCleanup
```

Runs a chat-deleting store call, then releases what it deleted and clears each deleted chat's sandbox state.

**`ChatStore`** · `src/lib/content/chat_store.py:93-611` · class · ×3 files · ×16 uses

```python
class ChatStore
```

Owns all chat-file reads, writes, deletes, branching, merging, and indexing.

**`PluginNotFound`** · `src/lib/host_programs/plugins.py:48-49` · class · ×3 files · ×4 uses

```python
class PluginNotFound(LookupError)
```

No such plugin, or it has no page.

**`PreviewError`** · `src/lib/previews/preview_runtime.py:102-103` · class · ×3 files · ×3 uses

```python
class PreviewError(RuntimeError)
```

A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why.

**`References`** · `src/lib/content/references.py:299-510` · class · ×3 files · ×6 uses

```python
class References
```

One user's references, and the release of derived data nothing uses any more.

**`Relocate`** · `src/lib/content/document_service.py:46` · constant · ×3 files · ×5 uses

```python
Relocate
```

**`TextMergeConflict`** · `src/lib/foundation/text_merge.py:27-28` · class · ×3 files · ×3 uses

```python
class TextMergeConflict(Exception)
```

Both sides changed the same lines, or a file that is never merged.

**`TextMergeError`** · `src/lib/foundation/text_merge.py:23-24` · class · ×3 files · ×3 uses

```python
class TextMergeError(RuntimeError)
```

`git` is missing or `git merge-file` failed.

**`WorkspaceEnded`** · `src/lib/threads/thread_workspaces.py:150-151` · class · ×3 files · ×9 uses

```python
class WorkspaceEnded(Exception)
```

The thread's workspace ended and no turn or `!` command can start now; the message says why.

**`record`** · `src/lib/foundation/perf.py:27` · re-export · ×3 files · ×5 uses

Defined in [`perf/recorder.py`](../perf/recorder.py.md#interface-record)

**`stop_owned`** · `src/lib/foundation/process_owner.py:142-145` · function · ×3 files · ×3 uses

```python
def stop_owned() -> list[int]
```

SIGKILL what is left of this process's marked children and their descendants, for its end, return their pids.

**`AccountRefused`** · `src/lib/machine_sync/claude_accounts.py:106-107` · class · ×2 files · ×2 uses

```python
class AccountRefused(Exception)
```

The change is not possible with the logins as they are; the text says why.

**`ArchitectureNotFound`** · `src/lib/content/architecture_workspace.py:54-55` · class · ×2 files · ×2 uses

```python
class ArchitectureNotFound(ArchitectureError, FileNotFoundError)
```

The project has no architecture workspace yet.

**`Asset`** · `src/lib/storage/asset_store.py:40-48` · class · ×2 files · ×3 uses

```python
class Asset
```

**`AttachResult`** · `src/lib/content/attachments.py:38-48` · class · ×2 files · ×6 uses

```python
class AttachResult(BaseModel)
```

**`CanvasBatch`** · `src/lib/content/canvas_store.py:86-96` · class · ×2 files · ×5 uses

```python
class CanvasBatch
```

**`DiffStart`** · `src/lib/factory_client/factory_task_code.py` · unknown · ×2 files · ×3 uses

**`DocumentNameConflict`** · `src/lib/content/document_service.py:57-58` · class · ×2 files · ×2 uses

```python
class DocumentNameConflict(Exception)
```

Another document already has the destination name.

**`DocumentNotFound`** · `src/lib/content/document_service.py:53-54` · class · ×2 files · ×3 uses

```python
class DocumentNotFound(Exception)
```

The document is unknown, outside the scope it was named in, or not stored.

**`FactoryCallError`** · `src/lib/factory_client/factory_cli.py:53-61` · class · ×2 files · ×2 uses

```python
class FactoryCallError(RuntimeError)
```

The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence,
`detail` the core's structured hint when it gives one (`{"force": true}`: `force` would allow the refused removal).

**`FactoryPluginMissing`** · `src/lib/factory_client/factory_cli.py:49-50` · class · ×2 files · ×2 uses

```python
class FactoryPluginMissing(RuntimeError)
```

No factory CLI could be started: the message names the command and where the factory comes from.

**`FactoryTaskRef`** · `src/lib/factory_client/factory_task_code.py:35-42` · class · ×2 files · ×4 uses

```python
class FactoryTaskRef
```

What locates a task's code. `target` is the branch it merges into, None until the task started.

**`FollowUpPending`** · `src/lib/threads/workspace_follow_up_store.py:63-67` · class · ×2 files · ×4 uses

```python
class FollowUpPending(Exception)
```

The workspace has a pending follow-up: no review or landing starts until it is done.

**`InvalidCanvasSnapshot`** · `src/lib/content/canvas_store.py:57-58` · class · ×2 files · ×2 uses

```python
class InvalidCanvasSnapshot(CanvasError)
```

A stored canvas cannot be safely materialized as a mutation target.

**`KernelRef`** · `src/lib/host_programs/jupyter.py:127-129` · class · ×2 files · ×4 uses

```python
class KernelRef(BaseModel)
```

**`KernelSpecList`** · `src/lib/host_programs/jupyter.py:122-124` · class · ×2 files · ×4 uses

```python
class KernelSpecList(BaseModel)
```

**`LoginsUnreadable`** · `src/lib/machine_sync/login_sync.py:134-135` · class · ×2 files · ×2 uses

```python
class LoginsUnreadable(Exception)
```

`auth.json` holds no JSON object right now.

**`MachinesFileInvalid`** · `src/lib/machine_sync/machines.py:109-110` · class · ×2 files · ×4 uses

```python
class MachinesFileInvalid(Exception)
```

The machines file does not parse.

**`NOTE`** · `src/lib/storage/storage_namespace.py:17` · constant · ×2 files · ×2 uses

```python
NOTE
```

**`NoThreadWorkspace`** · `src/lib/threads/thread_workspaces.py:146-147` · class · ×2 files · ×6 uses

```python
class NoThreadWorkspace(Exception)
```

The thread works in no workspace.

**`NoticeLevel`** · `src/lib/threads/thread_tool_status.py:38` · constant · ×2 files · ×2 uses

```python
NoticeLevel
```

**`PLOTLY_MEDIA_TYPE`** · `src/lib/assistant/sandbox_files.py:23` · constant · ×2 files · ×2 uses

```python
PLOTLY_MEDIA_TYPE
```

**`Plugin`** · `src/lib/host_programs/plugins.py:57-64` · class · ×2 files · ×4 uses

```python
class Plugin
```

**`PluginFailed`** · `src/lib/host_programs/plugins.py:52-53` · class · ×2 files · ×3 uses

```python
class PluginFailed(Exception)
```

The plugin's own code or page failed.

**`PostgresDataStore`** · `src/lib/storage/postgres_data_store.py:28-349` · class · ×2 files · ×3 uses

```python
class PostgresDataStore
```

A document store permanently scoped to one authenticated user.

**`PostgresFileRootRepository`** · `src/lib/host_files/file_roots_repository.py:41-99` · class · ×2 files · ×2 uses

```python
class PostgresFileRootRepository
```

The registry is ``vault_roots`` rows for one authenticated user.

Stored paths are whatever spelling the caller registered; ``FileRoots``
re-resolves them on load, so a row migrated from another host is resolved
against *this* host's filesystem.

**`PostgresProjectRenamer`** · `src/lib/content/project_rename.py:255-340` · class · ×2 files · ×3 uses

```python
class PostgresProjectRenamer
```

Renames projects of one user in a single Postgres transaction over documents, assets and canvas mutations.

Workbench folders under `config.WORKBENCH` that may move with the project do so first and move back when the transaction fails.

**`ProfileUnavailable`** · `src/lib/machine_sync/claude_accounts.py:40` · re-export · ×2 files · ×2 uses

Defined in [`src/lib/machine_sync/login_sync.py`](lib/machine_sync/login_sync.py.md#interface-ProfileUnavailable)

**`ProfileUnavailable`** · `src/lib/machine_sync/login_sync.py:138-139` · class · ×2 files · ×2 uses

```python
class ProfileUnavailable(Exception)
```

Anthropic did not say whose login this is.

**`PromptStore`** · `src/lib/model_access/prompt_store.py:77-183` · class · ×2 files · ×3 uses

```python
class PromptStore
```

Reads, resolves, and manages stored prompt definitions. The library is read on first use.

**`SandboxFiles`** · `src/lib/assistant/sandbox_files.py:29-83` · class · ×2 files · ×4 uses

```python
class SandboxFiles
```

**`SandboxRunner`** · `src/lib/assistant/agent_sandbox_adapter.py:15-16` · class · ×2 files · ×3 uses

```python
class SandboxRunner(Protocol)
```

**`ScheduledTask`** · `src/lib/threads/scheduled_tasks.py:103-110` · class · ×2 files · ×8 uses

```python
class ScheduledTask(TaskDefinition)
```

`next_run_at` is None while the task is paused and once a single run is over.

**`ScheduledTasks`** · `src/lib/threads/scheduled_tasks.py:239-374` · class · ×2 files · ×5 uses

```python
class ScheduledTasks
```

One user's scheduled tasks.

**`SecretReferenceRefused`** · `src/lib/threads/thread_secrets.py:61-62` · class · ×2 files · ×2 uses

```python
class SecretReferenceRefused(ValueError)
```

A reference that cannot be used: malformed, of another scheme, or not resolvable now.

**`SecretRequestNotFound`** · `src/lib/threads/thread_secrets.py:53-54` · class · ×2 files · ×2 uses

```python
class SecretRequestNotFound(LookupError)
```

No such request for the thread, or it is not in the state the operation needs.

**`ShareLinks`** · `src/lib/content/share_links.py:96-131` · class · ×2 files · ×5 uses

```python
class ShareLinks
```

The owner's side: create, inspect and revoke the links of their own resources.

**`TaskCodeUnavailable`** · `src/lib/factory_client/factory_task_code.py:45-46` · class · ×2 files · ×3 uses

```python
class TaskCodeUnavailable(LookupError)
```

The task's code or its base cannot be found any more (or yet).

**`TaskDefinition`** · `src/lib/threads/scheduled_tasks.py:80-88` · class · ×2 files · ×5 uses

```python
class TaskDefinition(ContractModel)
```

Either `cwd`, the folder each run starts a new thread in (on `model`, None for the default one), or `thread_id`.

**`TaskDiff`** · `src/lib/factory_client/factory_task_code.py:69-77` · class · ×2 files · ×2 uses

```python
class TaskDiff(BaseModel)
```

*files* are all changed files, *omitted* those of them that `diff` leaves out to stay within its size limit.

**`ThreadSecrets`** · `src/lib/threads/thread_secrets.py:85-234` · class · ×2 files · ×4 uses

```python
class ThreadSecrets
```

The secret requests of every thread; callers check thread ownership themselves (`lib.threads.thread_owners`).

**`ThreadToolStatus`** · `src/lib/threads/thread_tool_status.py:61-110` · class · ×2 files · ×5 uses

```python
class ThreadToolStatus
```

Every thread's tool-server status lines and notices; callers check thread ownership themselves.

**`ThreadUiParts`** · `src/lib/threads/thread_ui_parts.py:72-182` · class · ×2 files · ×4 uses

```python
class ThreadUiParts
```

The UI-only parts of every thread; callers check thread ownership themselves (`lib.threads.thread_owners`).

**`ToolNotice`** · `src/lib/threads/thread_tool_status.py:50-58` · class · ×2 files · ×2 uses

```python
class ToolNotice
```

A notice of a thread's tool server; `notice_id` is unique per notice, `action` harness-bridge's `NoticeAction`.

**`UiPart`** · `src/lib/threads/thread_ui_parts.py:50-56` · class · ×2 files · ×2 uses

```python
class UiPart
```

One tool call's output for people.

**`UserSettingsStore`** · `src/lib/storage/user_settings.py:109-129` · class · ×2 files · ×4 uses

```python
class UserSettingsStore
```

One user's settings.

**`WorkspaceBusy`** · `src/lib/threads/thread_workspaces.py:181-185` · class · ×2 files · ×4 uses

```python
class WorkspaceBusy(Exception)
```

The workspace's state allows no review or merge now; the message names the state.

**`database_url`** · `src/lib/storage/db_schema.py:40-47` · function · ×2 files · ×3 uses

```python
def database_url(explicit_url: str | None = None) -> str
```

Return an explicit URL or the required runtime configuration value.

**`document_folder`** · `src/lib/content/workbench.py:58-60` · function · ×2 files · ×4 uses

```python
def document_folder(root: Path, kind: Kind, slug: str, stem: str) -> Path
```

The folder of document *stem* of project *slug*, ValueError for an empty, nested or hidden segment or a control character.

**`forwardable_headers`** · `src/lib/foundation/upstream.py:63-66` · function · ×2 files · ×2 uses

```python
def forwardable_headers(headers: Iterable[tuple[str, str]], dropped: frozenset[str] = frozenset()) -> list[tuple[str, str]]
```

*headers* of a proxied message without the hop-by-hop fields and the lowercase names in *dropped*.

**`is_neovim_installed`** · `src/lib/host_programs/neovim_session.py:46-49` · function · ×2 files · ×2 uses

```python
def is_neovim_installed() -> bool
```

Whether `nvim` is on PATH and the user has a config for it.

**`is_project_document`** · `src/lib/content/references.py:157-159` · function · ×2 files · ×2 uses

```python
def is_project_document(key: str) -> bool
```

**`kind_of`** · `src/lib/content/attachments.py:67-76` · function · ×2 files · ×5 uses

```python
def kind_of(name: str, mime: str = "") -> AttachmentKind
```

What an attachment is, by *mime* when given, else by the suffix of *name* alone.

**`machine_settings`** · `src/lib/foundation/machine_settings.py:46-55` · function · ×2 files · ×2 uses

```python
def machine_settings() -> MachineSettings
```

Read the settings; `MachineFileError` for a refused file, `MachineSettingsUnavailable` when the reader fails.

**`reap_orphans`** · `src/lib/foundation/process_owner.py:148-150` · function · ×2 files · ×2 uses

```python
def reap_orphans() -> list[int]
```

SIGKILL the processes of this user whose owner no longer runs (left behind by an earlier backend), return their pids.

**`repeat`** · `src/lib/foundation/background.py:22-34` · function · ×2 files · ×3 uses

```python
async def repeat(
    run: Callable[[], Awaitable[object]], every_seconds: float, failure_message: str, retry_seconds: float | None = None
) -> None
```

Run now and `every_seconds` after each run's end, or `retry_seconds` after one that failed.

**`resolve_user`** · `src/lib/storage/identity_store.py:17-49` · function · ×2 files · ×2 uses

```python
def resolve_user(pool: ConnectionPool, login: str, device_id: UUID | None) -> UUID
```

Return the user owning *login*, registering the user and *device_id* when new, reassigned or not seen recently.

**`sync_pdf`** · `src/lib/content/attachments.py:79-85` · function · ×2 files · ×3 uses

```python
def sync_pdf(assets: AssetStore, name: str, content: bytes, on_markdown: OnMarkdown | None = None) -> str | None
```

Sync a PDF into the shared library and queue its extraction, returning the parsed markdown when already cached.

*on_markdown* receives the markdown once it is cached, see `materialize`.

**`task_diff`** · `src/lib/factory_client/factory_task_code.py:196-212` · function · ×2 files · ×2 uses

```python
def task_diff(task: FactoryTaskRef, factory_base: str | None = None) -> TaskDiff
```

The task's code against its base, lockfiles last. A diff over the limit leaves out whole files.

factory_base : str | None
    str -> the commit the factory diffs an unmerged task against; a merged task ignores it
    None -> where the task's branch left its target

**`under`** · `src/lib/content/document_service.py:69-71` · function · ×2 files · ×3 uses

```python
def under(key: str, prefix: str) -> bool
```

Whether *key* is *prefix* itself or lies below it.

**`upgrade`** · `src/lib/storage/db_schema.py:85-104` · function · ×2 files · ×2 uses

```python
def upgrade(url: str) -> list[str]
```

Apply each unapplied step in a single transaction.

**`Access`** · `src/lib/content/share_links.py:34` · constant · ×1 files · ×3 uses

```python
Access
```

**`AccountUnknown`** · `src/lib/machine_sync/claude_accounts.py:102-103` · class · ×1 files · ×1 uses

```python
class AccountUnknown(Exception)
```

No parked login has this name.

**`Action`** · `src/lib/foundation/perf.py:15` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../perf/recorder.py.md#interface-Action)

**`AgentRef`** · `src/lib/threads/thread_configs.py:70-80` · class · ×1 files · ×2 uses

```python
class AgentRef(BaseModel)
```

harness-bridge's `AgentRef`; `version` None: read live, or, to start with, whatever is current.

**`AgentSandboxRunnerAdapter`** · `src/lib/assistant/agent_sandbox_adapter.py:19-32` · class · ×1 files · ×1 uses

```python
class AgentSandboxRunnerAdapter
```

Bridge one application-lifetime native sandbox into asyncio.

**`AllowListRefused`** · `src/lib/threads/secret_allow_list.py:27-28` · class · ×1 files · ×2 uses

```python
class AllowListRefused(ValueError)
```

The allow-list file is shared with group or others, or holds a malformed line or a repeated name.

**`AnswerRequest`** · `src/lib/threads/decision_asks.py:146-158` · class · ×1 files · ×1 uses

```python
class AnswerRequest(_Request)
```

Exactly one of `option` (an index into the ask's options) or `text` (the owner's own answer).

**`Ask`** · `src/lib/threads/decision_asks.py:167-178` · class · ×1 files · ×7 uses

```python
class Ask(_Model)
```

**`BackgroundJobs`** · `src/lib/foundation/background.py:37-51` · class · ×1 files · ×2 uses

```python
class BackgroundJobs
```

The jobs that run for the backend's lifetime.

**`C4Model`** · `src/lib/content/c4_service.py:35-40` · class · ×1 files · ×2 uses

```python
class C4Model(BaseModel)
```

The model as the UI draws it; only its parse errors are read here, the rest passes through to the browser as is.

**`C4ServiceUnavailable`** · `src/lib/content/c4_service.py:23-24` · class · ×1 files · ×1 uses

```python
class C4ServiceUnavailable(RuntimeError)
```

The C4 service is not running or failed internally.

**`CHAT_SKILLS`** · `src/lib/assistant/chat_skills.py:25-33` · constant · ×1 files · ×1 uses

```python
CHAT_SKILLS
```

**`COPY_ACTIONS`** · `src/lib/previews/preview_plans.py:59` · constant · ×1 files · ×1 uses

```python
COPY_ACTIONS
```

**`CanvasMutation`** · `src/lib/content/canvas_store.py:66-82` · class · ×1 files · ×1 uses

```python
class CanvasMutation
```

**`CanvasNotFound`** · `src/lib/content/canvas_store.py:53-54` · class · ×1 files · ×1 uses

```python
class CanvasNotFound(CanvasError)
```

The authenticated user does not own the requested canvas snapshot.

**`Change`** · `src/lib/content/architecture_service.py:27-40` · class · ×1 files · ×5 uses

```python
class Change
```

Operations over the workspace sources, or over ``edit(sources)`` (hand edits, deletions).

New top-level elements go into *file*. With *strict*, any parse error refuses the
change: hand edits must leave a model the diagram can show. Otherwise operations
only refuse errors they introduce. With *prune*, connections, view entries, views and
``extend`` blocks naming an element that ``edit`` removed go with it.

**`ChatFileNotFound`** · `src/lib/threads/workbench_chats.py:50-51` · class · ×1 files · ×1 uses

```python
class ChatFileNotFound(Exception)
```

No file or stored canvas lives at the path.

**`ChatList`** · `src/lib/threads/workbench_chats.py:86-90` · class · ×1 files · ×1 uses

```python
class ChatList(BaseModel)
```

The file's link and its linked threads the user owns and the engine still has, unarchived, in link order.

**`ChatThreadNotFound`** · `src/lib/threads/workbench_chats.py:54-55` · class · ×1 files · ×1 uses

```python
class ChatThreadNotFound(Exception)
```

The thread asked for by id is not the user's, or the engine lost it.

**`ChatTools`** · `src/lib/assistant/chat_tools.py:121-231` · class · ×1 files · ×1 uses

```python
class ChatTools
```

Runs the calls of one turn. Its labels stay unique across all of the turn's calls.

**`ChatUploads`** · `src/lib/content/attachments.py:131-253` · class · ×1 files · ×3 uses

```python
class ChatUploads
```

The files uploaded into one chat. A filename that would escape the chat's prefix raises InvalidStorageKey.

**`CheckoutReport`** · `src/lib/host_files/checkout_watch.py:55-60` · class · ×1 files · ×1 uses

```python
class CheckoutReport(StrEnum)
```

What the watch tells of a checkout.

**`CheckoutWatcher`** · `src/lib/host_files/checkout_watch.py:265-308` · class · ×1 files · ×2 uses

```python
class CheckoutWatcher
```

Tells *on_report* of the checkouts of one watch set, by the paths the caller gave; `replace` swaps the set.

**`ClaudeAccounts`** · `src/lib/machine_sync/claude_accounts.py:83-85` · class · ×1 files · ×1 uses

```python
class ClaudeAccounts(BaseModel)
```

**`ClipboardError`** · `src/lib/host_programs/neovim_session.py:78-79` · class · ×1 files · ×1 uses

```python
class ClipboardError(RuntimeError)
```

The clipboard could not be read, Neovim shows the message.

**`DecidedEntry`** · `src/lib/threads/decision_asks.py:212-219` · class · ×1 files · ×5 uses

```python
class DecidedEntry(_Model)
```

**`DetailValue`** · `src/lib/foundation/perf.py:14-31` · re-export · ×1 files · ×12 uses

**`Deviations`** · `src/lib/threads/thread_configs.py:44-67` · class · ×1 files · ×1 uses

```python
class Deviations(BaseModel)
```

A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`.

**`DocumentChats`** · `src/lib/threads/workbench_chats.py:103-200` · class · ×1 files · ×3 uses

```python
class DocumentChats
```

The chats of one user's workbench files.

**`DocumentScope`** · `src/lib/content/document_service.py:75-135` · class · ×1 files · ×6 uses

```python
class DocumentScope
```

The notes collection (empty slug) or one project's documents: where its files are stored and how they are referenced.

Notes are referenced by their location alone, a project additionally lists its files in its catalog entry.

**`EVENT_KEYS`** · `src/lib/storage/changes.py:19` · constant · ×1 files · ×1 uses

```python
EVENT_KEYS
```

**`Entity`** · `src/lib/content/canvas_store.py:37` · constant · ×1 files · ×1 uses

```python
Entity
```

**`Entry`** · `src/lib/storage/data_store.py:49-55` · class · ×1 files · ×2 uses

```python
class Entry
```

Listing item. `size` and `revision` are None for directories, `modified` (last write) is set for files where it is known.

**`FACTORY_CLI`** · `src/lib/previews/preview_plans.py:55` · constant · ×1 files · ×1 uses

```python
FACTORY_CLI
```

**`FactoryChanges`** · `src/lib/factory_client/factory_changes.py:308-429` · class · ×1 files · ×3 uses

```python
class FactoryChanges
```

The shared watch of the factory's state: `listen` registers a callback run once per notice on the event loop.

**`FedFolders`** · `src/lib/previews/preview_plans.py:78-108` · class · ×1 files · ×2 uses

```python
class FedFolders
```

Where a preview with the data folder *data_dir* and the memory stores *stores* keeps what it is fed.

**`FigureNotDrawable`** · `src/lib/assistant/plot_image.py:88-89` · class · ×1 files · ×1 uses

```python
class FigureNotDrawable(PlotImageFailed)
```

Plotly itself fails on the figure, so the user would see no plot either; the message is for the script's author.

**`FileWatcher`** · `src/lib/host_files/file_watch.py:131-213` · class · ×1 files · ×2 uses

```python
class FileWatcher
```

Reports changed paths to *on_change* for one watch set that `replace` swaps as a whole.

Every watch blocks a thread of its own, started here and never taken from the event loop's executor or anyio's shared
pool, which sync routes depend on. A watch ends within a polling step of its folder leaving the set or `close`.

**`FindingOutcome`** · `src/lib/threads/workspace_reviews.py:84-89` · class · ×1 files · ×1 uses

```python
class FindingOutcome(BaseModel)
```

What the agent did about the finding of this number: fixed it, or rejected it, and how or why in a few words.

**`GRAPH`** · `src/lib/storage/storage_namespace.py:19` · constant · ×1 files · ×1 uses

```python
GRAPH
```

**`HostChoice`** · `src/lib/machine_sync/machines.py:183-189` · class · ×1 files · ×1 uses

```python
class HostChoice(BaseModel)
```

A host the composer lists. `origin` is where its gigachad answers, None while it does not.

**`InvalidCanvasMutation`** · `src/lib/content/canvas_store.py:61-62` · class · ×1 files · ×1 uses

```python
class InvalidCanvasMutation(CanvasError)
```

A mutation would violate the canvas's ID-keyed entity invariant.

**`InvalidDocumentName`** · `src/lib/content/document_service.py:65-66` · class · ×1 files · ×1 uses

```python
class InvalidDocumentName(ValueError)
```

A rename target without a usable file name.

**`Kind`** · `src/lib/content/share_links.py:33` · constant · ×1 files · ×4 uses

```python
Kind
```

**`Kind`** · `src/lib/content/workbench.py:23` · constant · ×1 files · ×5 uses

```python
Kind
```

**`LinkedSession`** · `src/lib/threads/workbench_chats.py:58-63` · class · ×1 files · ×1 uses

```python
class LinkedSession(BaseModel)
```

The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path.

**`Login`** · `src/lib/model_access/genai_host.py:305-311` · class · ×1 files · ×1 uses

```python
class Login(ContractModel)
```

**`LoginMethod`** · `src/lib/model_access/genai_host.py:297` · constant · ×1 files · ×1 uses

```python
LoginMethod
```

**`MAX_REQUEST_TIMEOUT_SECONDS`** · `src/lib/threads/thread_secrets.py:42` · constant · ×1 files · ×1 uses

```python
MAX_REQUEST_TIMEOUT_SECONDS
```

**`Machine`** · `src/lib/machine_sync/machines.py:121-142` · class · ×1 files · ×3 uses

```python
class Machine(BaseModel)
```

One machine; `ssh` is what follows `ssh` on the command line, None for the machine gigachad runs on.

**`MachineFileError`** · `src/lib/foundation/machine_settings.py:19-20` · class · ×1 files · ×1 uses

```python
class MachineFileError(ValueError)
```

The machine file is refused; the message names the file and, if one is at fault, the entry.

**`MachineSettingsUnavailable`** · `src/lib/foundation/machine_settings.py:23-24` · class · ×1 files · ×1 uses

```python
class MachineSettingsUnavailable(RuntimeError)
```

The reader itself failed, e.g. without `bun` on PATH: nothing is known about the machine file.

**`MachineStatus`** · `src/lib/machine_sync/machines.py:154-167` · class · ×1 files · ×1 uses

```python
class MachineStatus(BaseModel)
```

What a machine reported just now; `problem` says why it cannot take work, the rest is then unknown or partial.

**`Meta`** · `src/lib/storage/data_store.py:18` · constant · ×1 files · ×1 uses

```python
Meta
```

**`MutationKind`** · `src/lib/content/canvas_store.py:38` · constant · ×1 files · ×1 uses

```python
MutationKind
```

**`NeovimSession`** · `src/lib/host_programs/neovim_session.py:149-508` · class · ×1 files · ×6 uses

```python
class NeovimSession
```

One `nvim` process editing temporary copies of documents, each identified by its app path.

**`NewAsk`** · `src/lib/threads/decision_asks.py:119-143` · class · ×1 files · ×1 uses

```python
class NewAsk(_Request)
```

**`NewDecided`** · `src/lib/threads/decision_asks.py:181-191` · class · ×1 files · ×1 uses

```python
class NewDecided(_Request)
```

**`NoHeldMerge`** · `src/lib/threads/thread_workspaces.py:212-219` · class · ×1 files · ×1 uses

```python
class NoHeldMerge(Exception)
```

No review runs whose merge is on hold.

**`NoMergePending`** · `src/lib/threads/thread_workspaces.py:205-209` · class · ×1 files · ×1 uses

```python
class NoMergePending(Exception)
```

No merge is to follow by itself, or it started already.

**`NoReviewToAnswer`** · `src/lib/threads/workspace_reviews.py:66-67` · class · ×1 files · ×1 uses

```python
class NoReviewToAnswer(Exception)
```

The workspace has no ended review with findings, or not the ones the agent names.

**`NoRunner`** · `src/lib/machine_sync/machines.py:113-114` · class · ×1 files · ×1 uses

```python
class NoRunner(Exception)
```

No machine can take the task; the message says why for each.

**`NotReading`** · `src/lib/threads/thread_workspaces.py:165-171` · class · ×1 files · ×1 uses

```python
class NotReading(Exception)
```

The agent asked for a worktree though it can change files where it is.

**`OpenedChat`** · `src/lib/threads/workbench_chats.py:74-83` · class · ×1 files · ×1 uses

```python
class OpenedChat(BaseModel)
```

The thread (camelCase), the file's link, the chat's kind and folder, for a PDF its text and for LaTeX the
absolute folder of the template sets.

**`Outcome`** · `src/lib/foundation/perf.py:19` · re-export · ×1 files · ×2 uses

Defined in [`perf/recorder.py`](../perf/recorder.py.md#interface-Outcome)

**`OutcomeState`** · `src/lib/threads/thread_secrets.py:50` · constant · ×1 files · ×1 uses

```python
OutcomeState
```

**`OverruleRequest`** · `src/lib/threads/decision_asks.py:194-202` · class · ×1 files · ×1 uses

```python
class OverruleRequest(_Request)
```

**`PDFS`** · `src/lib/storage/storage_namespace.py:24` · constant · ×1 files · ×2 uses

```python
PDFS
```

**`PREVIEW_PORTS`** · `src/lib/foundation/addresses.py:34` · constant · ×1 files · ×1 uses

```python
PREVIEW_PORTS
```

**`PROMPT_MAX_LENGTH`** · `src/lib/threads/scheduled_tasks.py:39` · constant · ×1 files · ×1 uses

```python
PROMPT_MAX_LENGTH
```

**`ParentDiverged`** · `src/lib/content/chat_store.py:39-40` · class · ×1 files · ×1 uses

```python
class ParentDiverged(ValueError)
```

The parent chat gained pairs after the branch point, so a merge would interleave histories.

**`PathNotAllowed`** · `src/lib/threads/workbench_chats.py:46-47` · class · ×1 files · ×1 uses

```python
class PathNotAllowed(Exception)
```

The path lies outside the user's file roots.

**`PlotFailed`** · `src/lib/assistant/plots.py:111-112` · class · ×1 files · ×1 uses

```python
class PlotFailed(Exception)
```

The script failed or left no figure; the message says why.

**`PlotImageFailed`** · `src/lib/assistant/plot_image.py:84-85` · class · ×1 files · ×1 uses

```python
class PlotImageFailed(Exception)
```

The figure could not be drawn as an image; the message says why.

**`PluginHost`** · `src/lib/host_programs/plugins.py:312-443` · class · ×1 files · ×1 uses

```python
class PluginHost
```

Runs the servers of the plugins in use. Lives on the event loop.

A server starts on demand, restarts once a `.py` of its plugin changed and stops `IDLE_SECONDS` after its last use.

**`PostgresKeyRelocator`** · `src/lib/content/project_rename.py:343-402` · class · ×1 files · ×1 uses

```python
class PostgresKeyRelocator
```

Relocates stored documents of one user, rewriting every reference to them in a single Postgres transaction.

**`Preview`** · `src/lib/previews/preview_runtime.py:124-129` · class · ×1 files · ×4 uses

```python
class Preview(BaseModel)
```

A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail.

**`PreviewNotConfigured`** · `src/lib/previews/preview_runtime.py:110-111` · class · ×1 files · ×1 uses

```python
class PreviewNotConfigured(LookupError)
```

The workspace's `factory.yaml` has no `preview` section.

**`ProjectExists`** · `src/lib/content/project_store.py:30-31` · class · ×1 files · ×1 uses

```python
class ProjectExists(ValueError)
```

A new project's directory is already taken.

**`ProjectNotFound`** · `src/lib/content/document_service.py:61-62` · class · ×1 files · ×1 uses

```python
class ProjectNotFound(Exception)
```

A project scope names a project the catalog does not have.

**`PromptNameConflict`** · `src/lib/model_access/prompt_store.py:73-74` · class · ×1 files · ×1 uses

```python
class PromptNameConflict(Exception)
```

Another prompt already has the slug of the new one.

**`PtyProcess`** · `src/lib/host_programs/pty_process.py:50-185` · class · ×1 files · ×3 uses

```python
class PtyProcess
```

One process in its own session on a PTY; a program whose output is not read gets blocked.

**`ROLE_NAME_PATTERN`** · `src/lib/threads/thread_configs.py:32` · constant · ×1 files · ×1 uses

```python
ROLE_NAME_PATTERN
```

**`Released`** · `src/lib/content/references.py:185-205` · class · ×1 files · ×1 uses

```python
class Released
```

What a delete let go of, cleaned up by `References.release` once the delete committed.

- `owned` keys are the deleted item's own data and go, except an upload another chat shows
- `refs` go only once nothing uses them
- `chats` are deleted chats `(chat_id, project slug)`, whose uploads go unless a stored chat shows them
- `uploads` are what the deleted chats showed (`upload_id`), gone once no chat shows them and their own chat is gone too
- `sandbox_assets` are the SHA-256 of the sandbox files the deleted chats showed, released by `ChatCleanup`

**`RemoteJupyterHost`** · `src/lib/host_programs/jupyter_service.py:56-157` · class · ×1 files · ×6 uses

```python
class RemoteJupyterHost
```

`JupyterHost` in the Jupyter service, safe to call from any thread.

`move_kernel` and `shutdown_kernels_under` only log a warning when the service does not answer.

**`RemotePluginHost`** · `src/lib/host_programs/plugin_service.py:29-85` · class · ×1 files · ×1 uses

```python
class RemotePluginHost
```

`PluginHost` in the plugin service; `UpstreamUnavailable` when it does not answer. Lives on the event loop.

**`ReviewFix`** · `src/lib/threads/workspace_reviews.py:92-94` · class · ×1 files · ×1 uses

```python
class ReviewFix(BaseModel)
```

**`ReviewLimitReached`** · `src/lib/threads/thread_workspaces.py:196-202` · class · ×1 files · ×1 uses

```python
class ReviewLimitReached(Exception)
```

The agent had its `MAX_REVIEWS` reviews since the user last had a say.

**`RoleName`** · `src/lib/threads/thread_configs.py:33` · constant · ×1 files · ×1 uses

```python
RoleName
```

**`Runner`** · `src/lib/machine_sync/machines.py:192-200` · class · ×1 files · ×1 uses

```python
class Runner(BaseModel)
```

A reserved place on a machine: the session to run the job in.

**`RunnerRequest`** · `src/lib/machine_sync/machines.py:170-180` · class · ×1 files · ×1 uses

```python
class RunnerRequest(BaseModel)
```

What a task needs.

`machine` names one by its id, or by its name where only one has it. It is the only way to one with preference `manual`.

**`SYS_OCR_TEXT_EXTRACTION`** · `src/lib/assistant/non_user_prompts.py:8-28` · constant · ×1 files · ×1 uses

```python
SYS_OCR_TEXT_EXTRACTION
```

**`Schedule`** · `src/lib/threads/scheduled_tasks.py:67-77` · class · ×1 files · ×2 uses

```python
class Schedule(ContractModel)
```

Exactly one of `cron`, `every_minutes` and `run_at`; a `run_at` without an offset is a wall time of `timezone`.

`biweekly` skips every other week of a `cron` that names one weekday and time.

**`SecretHandleUnusable`** · `src/lib/threads/thread_secrets.py:57-58` · class · ×1 files · ×1 uses

```python
class SecretHandleUnusable(SecretRequestNotFound)
```

The thread's request holds no reference to fetch: still open, declined, or answered with a value.

**`SecretNameUnknown`** · `src/lib/threads/secret_allow_list.py:31-32` · class · ×1 files · ×1 uses

```python
class SecretNameUnknown(LookupError)
```

The name is not on the allow list.

**`SecretRequest`** · `src/lib/threads/thread_secrets.py:70-74` · class · ×1 files · ×1 uses

```python
class SecretRequest
```

**`SessionsAtWork`** · `src/lib/threads/thread_workspaces.py:188-193` · class · ×1 files · ×1 uses

```python
class SessionsAtWork(Exception)
```

Sessions work in the worktree that was to be released; the message names them.

**`SettingChange`** · `src/lib/machine_sync/settings_sync.py:80-84` · class · ×1 files · ×2 uses

```python
class SettingChange(BaseModel)
```

A value and when it was chosen; `value` is None once it was removed, a document's value is its text.

**`ShareGrant`** · `src/lib/content/share_links.py:84-88` · class · ×1 files · ×10 uses

```python
class ShareGrant
```

What a live secret grants: its owner's resource, acted on with the owner's authority.

**`ShareTarget`** · `src/lib/content/share_links.py:64-80` · class · ×1 files · ×2 uses

```python
class ShareTarget
```

One shareable resource of a user: a document key or an asset path.

**`ShareTargetNotFound`** · `src/lib/content/share_links.py:38-39` · class · ×1 files · ×1 uses

```python
class ShareTargetNotFound(LookupError)
```

The owner has no such resource to share.

**`SignInFlow`** · `src/lib/model_access/genai_host.py:346-354` · class · ×1 files · ×3 uses

```python
class SignInFlow(ContractModel)
```

**`Snapshot`** · `src/lib/content/architecture_workspace.py:66-74` · class · ×1 files · ×1 uses

```python
class Snapshot
```

Workspace contents plus the revisions a commit must still match.

**`StandInScope`** · `src/lib/previews/preview_plans.py:112-139` · class · ×1 files · ×1 uses

```python
class StandInScope
```

What a stand-in shows and lets a preview change.

Attributes
----------
fed_stores : list[str]
    Memory stores of the shown plans, which `remove_fed_data` removes.
changeable_repositories : Path
    The brainstorms of the repositories below it can be changed.
workspace_folders : Path
    A thread can start in a folder below it: the stand-in answers that the repository is not registered.
thread_folder : Path
    The repository whose plans are shown.
copy_actions : tuple[str, ...]
    Actions that run with the factory home that knows no repository.
allows_approval : bool
    A plan can be approved: only where the repositories have no `factory.yaml`, for which the factory refuses its start.
notice : str
    Why every other change is refused, as the user reads it.

**`StatusLine`** · `src/lib/threads/thread_tool_status.py:42-46` · class · ×1 files · ×1 uses

```python
class StatusLine
```

**`StoreItemDetail`** · `src/lib/model_access/genai_host.py:414-418` · class · ×1 files · ×3 uses

```python
class StoreItemDetail(StoreItem)
```

**`StoreItemPage`** · `src/lib/model_access/genai_host.py:421-424` · class · ×1 files · ×1 uses

```python
class StoreItemPage(ContractModel)
```

**`THUMBNAIL_MIME`** · `src/lib/model_access/completions.py:201` · constant · ×1 files · ×1 uses

```python
THUMBNAIL_MIME
```

**`TITLE_MAX_LENGTH`** · `src/lib/threads/scheduled_tasks.py:38` · constant · ×1 files · ×1 uses

```python
TITLE_MAX_LENGTH
```

**`TaskNotFound`** · `src/lib/threads/scheduled_tasks.py:59-60` · class · ×1 files · ×1 uses

```python
class TaskNotFound(LookupError)
```

The user has no such task.

**`TaskRefused`** · `src/lib/threads/scheduled_tasks.py:55-56` · class · ×1 files · ×1 uses

```python
class TaskRefused(ValueError)
```

The task cannot be as asked; the message says why.

**`TaskRun`** · `src/lib/threads/scheduled_tasks.py:91-100` · class · ×1 files · ×1 uses

```python
class TaskRun(ContractModel)
```

`thread_id` is None until the run reached a thread.

**`TaskRunning`** · `src/lib/threads/scheduled_tasks.py:63-64` · class · ×1 files · ×1 uses

```python
class TaskRunning(Exception)
```

The task's last run has not ended yet.

**`ThreadConfig`** · `src/lib/threads/thread_configs.py:98-101` · class · ×1 files · ×3 uses

```python
class ThreadConfig(ThreadIdentity)
```

A thread's role (file `roles/<role>.role.md`), its agent and its deviations.

**`ThreadConfigs`** · `src/lib/threads/thread_configs.py:104-174` · class · ×1 files · ×3 uses

```python
class ThreadConfigs
```

The configuration record of every thread; callers check thread ownership themselves.

**`ThreadWorkspace`** · `src/lib/threads/thread_workspaces.py:248-267` · class · ×1 files · ×3 uses

```python
class ThreadWorkspace(WorkspaceBase)
```

A thread's factory workspace: its branch, its folder (None once released) and its state.

- `has_uncommitted_changes`: its folder holds changed or new files no commit holds. Filled by `as_shown` for the UI only
- `has_unmerged_work`: its target lacks commits of its branch or uncommitted files. Filled by `as_shown` for the UI only
- `gate_progress`: how far the gates of its landing or full run are. Filled by `as_shown` for the UI only
- `review_rounds`: every review with its fix, the oldest first. Filled by `as_shown` for the UI only

**`ToolOptions`** · `src/lib/assistant/chat_tools.py:78-82` · class · ×1 files · ×2 uses

```python
class ToolOptions(BaseModel)
```

The per-request settings the browser owns.

**`Topics`** · `src/lib/factory_client/factory_changes.py` · unknown · ×1 files · ×1 uses

**`UnsupportedPath`** · `src/lib/content/workbench.py:31-32` · class · ×1 files · ×2 uses

```python
class UnsupportedPath(ValueError)
```

The workbench does not work on what the path names, the message says why.

**`UpstreamClient`** · `src/lib/foundation/upstream.py:93-159` · class · ×1 files · ×1 uses

```python
class UpstreamClient
```

One upstream service: its URL (from *env*, else *default*), its *label* in errors and its default timeout.

**`UsageUnavailable`** · `src/lib/model_access/provider_usage.py:41-42` · class · ×1 files · ×2 uses

```python
class UsageUnavailable(RuntimeError)
```

genai-host did not answer, or answered something unreadable, and no provider has a recent report.

**`UserSettings`** · `src/lib/storage/user_settings.py:75-93` · class · ×1 files · ×5 uses

```python
class UserSettings(BaseModel)
```

Every per-user setting; None means unset, the frontend's default applies.

**`View`** · `src/lib/content/share_links.py:35` · constant · ×1 files · ×1 uses

```python
View
```

**`WorkspacePreview`** · `src/lib/previews/workspace_preview.py:93-104` · class · ×1 files · ×2 uses

```python
class WorkspacePreview(BaseModel)
```

A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`).

**`WorkspaceTargets`** · `src/lib/factory_client/factory_workspaces.py:185-195` · class · ×1 files · ×1 uses

```python
class WorkspaceTargets(BaseModel)
```

The branches a workspace can fork from and land on; `current` is the checkout's own, preselected.

`no_worktree` says why a session gets none: no committed `factory.yaml`, or one with `worktree: false`.

**`_is_chat_key`** · `src/lib/content/chat_store.py:619-621` · function · ×1 files · ×1 uses

```python
def _is_chat_key(key: str) -> bool
```

Whether the file at storage *key* is a chat.

**`_tree_meta`** · `src/lib/content/chat_store.py:708-728` · function · ×1 files · ×1 uses

```python
def _tree_meta(raw: object) -> Meta | None
```

Tree fields, title and what the messages of a parsed chat use, stored beside it. None when *raw* is no chat.

**`action`** · `src/lib/foundation/perf.py:21` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../perf/recorder.py.md#interface-action)

**`address`** · `src/lib/foundation/addresses.py:37-39` · function · ×1 files · ×1 uses

```python
def address(section: str, entry: str) -> Address
```

The address of *entry* in one of `ADDRESS_SECTIONS`; an unknown name raises `KeyError`.

**`all_mounted_folders`** · `src/lib/host_files/file_roots_repository.py:18-22` · function · ×1 files · ×1 uses

```python
def all_mounted_folders(pool: ConnectionPool) -> list[str]
```

The mounted folders of every user, as registered: `~` may stand for the home directory.

**`annotation_canvas`** · `src/lib/content/references.py:167-181` · function · ×1 files · ×1 uses

```python
def annotation_canvas(docs: DataStore, sha256: str, host: str | None = None) -> str
```

The annotation canvas key of the PDF with *sha256*, created empty on first use, recording the *host* file opened with it.

**`architecture_prefix`** · `src/lib/storage/storage_namespace.py:90-92` · function · ×1 files · ×1 uses

```python
def architecture_prefix(slug: str) -> str
```

One LikeC4 workspace per project: its `.c4` sources plus `.likec4/` saved layouts.

**`attach_host_file`** · `src/lib/content/attachments.py:97-104` · function · ×1 files · ×1 uses

```python
def attach_host_file(assets: AssetStore, file: Path) -> AttachResult
```

A mounted *file* as a live reference: a PDF with its cached markdown, anything else with its UTF-8 text.

**`attach_library_pdf`** · `src/lib/content/attachments.py:114-123` · function · ×1 files · ×1 uses

```python
def attach_library_pdf(assets: AssetStore, path: str) -> AttachResult
```

A library PDF key (`PDFs/<name>`, what older chats stored) with its cached markdown. Raises StorageNotFoundError.

**`attach_project_pdf`** · `src/lib/content/attachments.py:107-111` · function · ×1 files · ×1 uses

```python
def attach_project_pdf(assets: AssetStore, key: str, content: bytes) -> AttachResult
```

The stored project PDF *key* with its cached markdown, its bytes *content* first synced into the shared library.

**`build_tree`** · `src/lib/host_files/file_walk.py:193-214` · function · ×1 files · ×1 uses

```python
def build_tree(
    directory: Path | str, inherited: _IgnoreLayers = (), is_open: Callable[[str], bool] | None = None
) -> list[dict]
```

Folder and file nodes below *directory*, folders without listed files pruned.

With *is_open*, only the folders whose path it accepts have `children`: the others are not listed.

**`bun_program`** · `src/lib/previews/preview_plans.py:244-249` · function · ×1 files · ×1 uses

```python
def bun_program(path: str) -> str
```

The bun program itself on *path*: a version manager's shim needs a PATH the stand-in does not give.

**`called_skill`** · `src/lib/assistant/chat_skills.py:40-46` · function · ×1 files · ×1 uses

```python
def called_skill(message: str) -> tuple[ChatSkill, str] | None
```

The skill the typed text of *message* opens with and what it asks of it, attached files included. None when it calls none.

**`cancel_jobs`** · `src/lib/foundation/heavy_jobs.py:59-64` · function · ×1 files · ×1 uses

```python
def cancel_jobs() -> None
```

Stop every running job and refuse new ones until `reset_cancel`.

**`canonical_snapshot`** · `src/lib/content/canvas_store.py:135-173` · function · ×1 files · ×1 uses

```python
def canonical_snapshot(content: bytes) -> dict[str, Any]
```

Parse stored canvas bytes into the ID-keyed v1 shape; fail closed on anything else.

Top-level fields this version does not know stay, so a write never loses what a newer version stored.

**`canvas_key`** · `src/lib/threads/workbench_chats.py:203-209` · function · ×1 files · ×1 uses

```python
def canvas_key(path: str) -> str | None
```

*path* as a stored `.canvas` key, None for anything else. Its chat is linked by the key, which renames and moves rewrite.

**`canvas_meta`** · `src/lib/content/references.py:105-107` · function · ×1 files · ×1 uses

```python
def canvas_meta(document: object) -> Meta
```

The meta stored beside a canvas: its references.

**`close_postgres_pool`** · `src/lib/storage/postgres_pool.py:128-133` · function · ×1 files · ×1 uses

```python
def close_postgres_pool() -> None
```

Release database connections during backend shutdown.

**`data_dir`** · `src/lib/foundation/perf.py:23` · re-export · ×1 files · ×2 uses

Defined in [`perf/recorder.py`](../perf/recorder.py.md#interface-data_dir)

**`decision_changes`** · `src/lib/threads/decision_asks.py:295-298` · function · ×1 files · ×1 uses

```python
async def decision_changes(pool: ConnectionPool) -> AsyncIterator[AsyncIterator[str]]
```

Listen on one dedicated connection; yields the `DecisionList` of each announced change, on any worker.

**`document_meta`** · `src/lib/content/document_library.py:19-22` · function · ×1 files · ×2 uses

```python
def document_meta(path: str | Path) -> dict[str, str]
```

Describe a document for the API: path (logical key, or absolute for a FileRoots reference), name, MIME.

**`dump_json`** · `src/lib/foundation/json_io.py:21-27` · function · ×1 files · ×1 uses

```python
def dump_json(data: dict[str, Any] | list[Any]) -> bytes
```

Serialize *data* in the stored format: compact, unescaped unicode, UTF-8. ValueError when a text cannot be encoded.

**`factory_actions`** · `src/lib/factory_client/factory_cli.py:113-118` · function · ×1 files · ×1 uses

```python
async def factory_actions() -> dict[str, Any]
```

The factory core's `ACTIONS`: each action's summary, JSON schema of its params and whether it changes anything.

**`factory_call`** · `src/lib/factory_client/factory_cli.py:64-72` · function · ×1 files · ×1 uses

```python
async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> Any
```

Run the factory core's *action* with *params*, as the Pi session *origin* when given; its result, None without one.

**`factory_home`** · `src/lib/factory_client/factory_changes.py:151-153` · function · ×1 files · ×2 uses

```python
def factory_home() -> Path
```

The factory's state folder in Pi's agent folder, resolved on every call.

**`find_grant`** · `src/lib/content/share_links.py:134-147` · function · ×1 files · ×2 uses

```python
def find_grant(pool: ConnectionPool, secret: str) -> ShareGrant | None
```

What a live secret grants, None for an unknown, rotated or revoked one.

**`folders_shown`** · `src/lib/host_files/file_roots.py:67-82` · function · ×1 files · ×1 uses

```python
def folders_shown(expanded: Iterable[str], whole: Iterable[str]) -> Callable[[str], bool]
```

Which folders `FileRoots.tree` lists: the *expanded* ones, everything in the *whole* ones, and the way to both.

The folders directly in an expanded one are listed too, so that opening one of them next needs no wait.
The paths are only compared with those of listed folders, so one outside the roots shows nothing.

**`forget_report`** · `src/lib/model_access/provider_usage.py:187-190` · function · ×1 files · ×2 uses

```python
def forget_report(provider: str) -> None
```

Drop the last good report of *provider*: it belongs to another account now.

**`get_preview`** · `src/lib/previews/factory_preview.py:162-171` · function · ×1 files · ×1 uses

```python
def get_preview(task_id: str) -> Preview | None
```

The preview of *task_id*, None when none was started or it was stopped.

`ready` once every `ready_url` answers, `failed` when a process no longer runs or `ready_timeout_s` passed
without all of them answering, else `starting`. A failed preview keeps its logs and ports until it is stopped
or started again.

**`git_text`** · `src/lib/foundation/git.py:71-84` · function · ×1 files · ×3 uses

```python
def git_text(
    directory: Path,
    *args: str,
    timeout: float | None = DEFAULT_TIMEOUT_SECONDS,
    env: Mapping[str, str] | None = None,
    errors: str | None = None,
) -> str
```

Stdout of ``git -C directory *args``, *errors* as in `run_git`. Any failure raises GitError with git's stderr (else stdout).

**`head_cursor`** · `src/lib/storage/changes.py:89-92` · function · ×1 files · ×1 uses

```python
def head_cursor(pool: ConnectionPool, user_id: UUID) -> int
```

Return this user's highest change sequence, 0 before their first change.

**`holds_root_document`** · `src/lib/host_files/latex.py:430-432` · function · ×1 files · ×1 uses

```python
def holds_root_document(folder: Path) -> bool
```

Whether *folder* itself holds a root `.tex` document, so it is a LaTeX project folder.

**`image_thumbnail`** · `src/lib/model_access/completions.py:206-215` · function · ×1 files · ×1 uses

```python
def image_thumbnail(content: bytes) -> bytes | None
```

*content* as a small WebP, None when it is no image Pillow reads or is smaller as it is.

**`install_stand_in`** · `src/lib/previews/preview_plans.py:252-285` · function · ×1 files · ×1 uses

```python
def install_stand_in(command: list[str], folders: FedFolders, scope: StandInScope) -> None
```

Write the stand-in for the factory's CLI *command*, its two factory homes, what it runs with, and last the command itself.

**`is_canvas_key`** · `src/lib/content/canvas_store.py:110-111` · function · ×1 files · ×3 uses

```python
def is_canvas_key(key: str) -> bool
```

**`is_recording`** · `src/lib/foundation/perf.py:24` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../perf/recorder.py.md#interface-is_recording)

**`kind_of`** · `src/lib/content/workbench.py:35-37` · function · ×1 files · ×1 uses

```python
def kind_of(path: str | Path) -> Kind | None
```

The workbench kind of *path* by its suffix, case-insensitive, None for a file the workbench does not edit.

**`latest_changes`** · `src/lib/storage/changes.py:66-86` · function · ×1 files · ×1 uses

```python
def latest_changes(pool: ConnectionPool, user_id: UUID, since: int) -> list[dict]
```

Return this user's latest change per resource after `since`, oldest first, keyed by `EVENT_KEYS`.

- Clients reload by resource, so superseded rows add replay size and no information
- `UserScope.record` prunes them, this query still collapses rows a concurrent write left behind

**`library_pdf`** · `src/lib/storage/storage_namespace.py:69-71` · function · ×1 files · ×1 uses

```python
def library_pdf(name: str) -> str
```

A PDF in the user's shared library.

**`list_directories`** · `src/lib/host_files/host_access.py:101-112` · function · ×1 files · ×1 uses

```python
def list_directories(path: str) -> tuple[Path, list[str]]
```

Resolve *path* (`~` expanded) and list its subdirectory names, hidden ones included.

- Used to pick a new root, so it browses the whole host, not only registered roots
- Raises NotADirectoryError for a missing or non-directory path, PermissionError when unreadable

**`load_json`** · `src/lib/foundation/json_io.py:12-18` · function · ×1 files · ×1 uses

```python
def load_json(content: bytes) -> Any
```

Parse a stored document. ValueError when it is malformed.

**`main_checkout`** · `src/lib/foundation/git.py:129-141` · function · ×1 files · ×3 uses

```python
def main_checkout(directory: Path) -> Path | None
```

The primary checkout of the repository whose work tree holds *directory*, None outside a work tree.

- A linked worktree maps to the clone it branched off, so every worktree of a repository shares one answer
- A repository without a `.git` folder (bare clone, separate git dir) has no primary checkout: its own top answers

**`may_move_project_folders`** · `src/lib/content/project_store.py:94-100` · function · ×1 files · ×1 uses

```python
def may_move_project_folders(pool: ConnectionPool, slug: str, *, user_id: UUID, has_host_access: bool) -> bool
```

Whether a rename by *user_id* of project *slug* may take the host's folders of that name along.

- Such folders (workbench, plugins) are one per host and named by slug, which is unique per user only
- Only a login with host access moves them, and never from under another user's project of that name

**`mime_for`** · `src/lib/foundation/mime.py:9-18` · function · ×1 files · ×3 uses

```python
def mime_for(path: str | Path) -> str
```

Best-effort MIME for a document path: PDF and registered types by suffix, everything else is text.

**`new_folder`** · `src/lib/content/workbench.py:64-74` · function · ×1 files · ×2 uses

```python
def new_folder(folder: Path) -> Iterator[Path]
```

Create *folder* with its missing parents. When the block raises, the topmost folder it created is removed with
everything inside, a folder that existed before never is.

**`normalize_canvas_key`** · `src/lib/content/canvas_store.py:99-107` · function · ×1 files · ×1 uses

```python
def normalize_canvas_key(canvas_key: str) -> str
```

Return a logical canvas key, rejecting paths outside document storage.

**`offered_tools`** · `src/lib/assistant/chat_tools.py:107-110` · function · ×1 files · ×1 uses

```python
async def offered_tools(chat_id: str = "", *, has_host_access: bool) -> list[Tool]
```

Every tool of the chat route for such a login.

**`owned_environment`** · `src/lib/foundation/process_owner.py:81-83` · function · ×1 files · ×1 uses

```python
def owned_environment(environment: Mapping[str, str]) -> dict[str, str]
```

*environment* for a child of this process, marked as owned by it.

**`prepare_search`** · `src/lib/host_files/file_search.py:70-72` · function · ×1 files · ×1 uses

```python
def prepare_search(roots: FileRoots) -> None
```

Have a listing ready for the searches about to come.

**`project_folder`** · `src/lib/host_files/project_folder.py:24-28` · function · ×1 files · ×1 uses

```python
def project_folder(slug: str, linked_root: str | None, mounts: Iterable[str]) -> str | None
```

The project's linked root, else the first mount named like it, else None.

**`project_states`** · `src/lib/content/project_store.py:83-91` · function · ×1 files · ×1 uses

```python
def project_states(pool: ConnectionPool, slugs: list[str], *, except_user: UUID | None = None) -> list[tuple[str, dict[str, Any]]]
```

`(slug, state)` of the projects in *slugs*, of every user but *except_user*: for callers that know a folder, not its owner.

**`provider_usage`** · `src/lib/model_access/provider_usage.py:193-232` · function · ×1 files · ×1 uses

```python
def provider_usage(refresh: bool = False) -> dict[str, Any]
```

Usage per provider, the shape the route returns as is.

`{"generated_at", "reports": [{"provider", "account", "no_limits", "windows": [window]}]}`,
a window being `{"id", "percent", "resets_in_minutes"}`; a provider whose quota could not be read
additionally carries `"unavailable": true`, with `no_limits` false and no windows, after its last good report
has stood in for an hour.

**`providers_for_ui`** · `src/lib/model_access/model_provider_store.py:46-51` · function · ×1 files · ×1 uses

```python
def providers_for_ui(providers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]
```

The stored catalog plus the OpenAI default when `OPENAI_API_KEY` is set, and in a preview the factory's models.

**`read_text`** · `src/lib/storage/data_store.py:115-117` · function · ×1 files · ×1 uses

```python
def read_text(store: DataStore, key: str) -> tuple[str, Revision]
```

**`read_text_or_none`** · `src/lib/content/attachments.py:59-64` · function · ×1 files · ×1 uses

```python
def read_text_or_none(path: Path) -> str | None
```

The UTF-8 text of *path* (universal newlines), `None` when it is not valid UTF-8.

**`receive`** · `src/lib/machine_sync/settings_sync.py:284-290` · function · ×1 files · ×1 uses

```python
def receive(pool: ConnectionPool, user_id: UUID, incoming: Changes) -> Changes
```

Take over what another host has newer, return what this one has newer.

**`redeem_reset`** · `src/lib/model_access/provider_usage.py:96-116` · function · ×1 files · ×1 uses

```python
def redeem_reset(grant_id: str, request_id: str) -> str
```

Spend one banked reset of the Claude login Pi uses; returns Anthropic's result (`reset`, `cooldown`, ...).

Raises `UsageUnavailable`. A repeated *request_id* redeems once.

**`remove_fed_data`** · `src/lib/previews/preview_plans.py:194-201` · function · ×1 files · ×1 uses

```python
def remove_fed_data(folders: FedFolders) -> None
```

Remove all a feeding wrote, the stand-in last: while fed data is there, it guards it.

**`render_theme_css`** · `src/lib/host_files/os_theme.py:16-28` · function · ×1 files · ×1 uses

```python
def render_theme_css(path: Path = PALETTE_FILE) -> str | None
```

CSS overriding the fallback scheme, or None when there is no usable palette file.

**`repository_top`** · `src/lib/foundation/git.py:187-192` · function · ×1 files · ×1 uses

```python
def repository_top(directory: Path) -> Path | None
```

The top of the work tree holding *directory*, None outside one.

**`request_runner`** · `src/lib/machine_sync/machines.py:265-299` · function · ×1 files · ×1 uses

```python
async def request_runner(request: RunnerRequest) -> Runner
```

Reserve a place on the best machine for *request*. Raises `NoRunner`.

**`require_diffable`** · `src/lib/factory_client/factory_task_code.py:122-131` · function · ×1 files · ×1 uses

```python
def require_diffable(task: FactoryTaskRef) -> None
```

Raise `TaskCodeUnavailable` unless the task is merged, or has a target and a branch with a commit.

**`require_kind`** · `src/lib/content/workbench.py:40-45` · function · ×1 files · ×1 uses

```python
def require_kind(path: str | Path) -> Kind
```

`kind_of` *path*, `UnsupportedPath` for a file the workbench does not edit.

**`require_project`** · `src/lib/content/architecture_service.py:43-48` · function · ×1 files · ×3 uses

```python
def require_project(projects: ProjectStore, slug: str) -> None
```

Raise ``ArchitectureNotFound`` unless *slug* is one of the user's projects.

**`reset_cancel`** · `src/lib/foundation/heavy_jobs.py:67-68` · function · ×1 files · ×1 uses

```python
def reset_cancel() -> None
```

**`resolve_chat_image_paths`** · `src/lib/assistant/image_paths.py:57-69` · function · ×1 files · ×1 uses

```python
def resolve_chat_image_paths(
    chat_id: str,
    slug: str | None,
    images: list[str],
    downscale: bool,
    assets: AssetStore,
) -> list[bytes | str]
```

Load the named uploads, optionally downscaled to 2048 tokens.

**`restore_library_image`** · `src/lib/content/attachment_materialize.py:100-117` · function · ×1 files · ×1 uses

```python
def restore_library_image(assets: AssetStore, logical_path: str) -> Asset | None
```

Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy.

- Looks at the mirror layout `Mineru/images/<stem>/<name>`, then the flat `Mineru/images/<name>` older extractions wrote
- Lets a migrated database fill images it lacks on first open, without moving folders

**`sandbox_asset`** · `src/lib/storage/storage_namespace.py:168-170` · function · ×1 files · ×1 uses

```python
def sandbox_asset(sha256: str) -> str
```

Content-addressed asset key shared across all chats.

**`search_files`** · `src/lib/host_files/file_search.py:92-108` · function · ×1 files · ×1 uses

```python
def search_files(roots: FileRoots, query: str, folder: str | None, limit: int) -> list[dict[str, str]]
```

The *limit* best matches of *query* as ``{path, name}``, best first. Within *folder* only its files, by their path in it.

**`seed_prompts`** · `src/lib/model_access/prompt_store.py:54-70` · function · ×1 files · ×1 uses

```python
def seed_prompts(store: DataStore) -> None
```

Initialize editable prompts once from the shipped defaults.

An existing collection is authoritative, including deleted prompts. Defaults
remain source assets; all subsequent editor writes go to persistent storage.
The files appear at once: `lib.machine_sync.settings_sync` takes one missing from the collection for a deleted one.

**`split_source_path`** · `src/lib/content/architecture_workspace.py:58-62` · function · ×1 files · ×1 uses

```python
def split_source_path(path: str) -> tuple[str, str] | None
```

``("shop", "backend/api.c4")`` for the logical path ``graph/shop/backend/api.c4``, else None.

**`start_preview`** · `src/lib/previews/factory_preview.py:60-77` · function · ×1 files · ×1 uses

```python
def start_preview(task: FactoryTaskRef) -> Preview
```

Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it serves.

A preview that already starts or serves is answered as it is, a failed one is torn down and started again.
`PreviewNotConfigured` without a `preview` section, `PreviewError` when the gate's address, the task's code, a port,
the database, a setup command or a process fails.

**`start_recording`** · `src/lib/foundation/perf.py:28` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../perf/recorder.py.md#interface-start_recording)

**`stop_preview`** · `src/lib/previews/preview_runtime.py:436-445` · function · ×1 files · ×1 uses

```python
def stop_preview(task_id: str) -> None
```

End the preview of *task_id*: its process groups (SIGTERM, then SIGKILL), its database, its directory.

Nothing to stop is fine. `PreviewError` when the database cannot be dropped: the state stays for another try.

**`stop_recording`** · `src/lib/foundation/perf.py:29` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../perf/recorder.py.md#interface-stop_recording)

**`stream_chat_with_tools`** · `src/lib/assistant/chat_tools.py:234-248` · function · ×1 files · ×1 uses

```python
async def stream_chat_with_tools(
    tools: ChatTools,
    *,
    enabled: list[str],
    **turn: Any,  # noqa: ANN401 - the turn's fields pass through to the loop
) -> AsyncGenerator[tuple[str, Any], None]
```

Stream a turn that may call the *enabled* tools.

**`suffix_of`** · `src/lib/content/workbench.py:48-50` · function · ×1 files · ×2 uses

```python
def suffix_of(kind: Kind) -> str
```

The file suffix of a new document of *kind*.

**`sync_library_pdf`** · `src/lib/content/attachment_materialize.py:58-63` · function · ×1 files · ×1 uses

```python
def sync_library_pdf(assets: AssetStore, name: str, content: bytes) -> str
```

`replace_library_pdf`, skipped when the library copy already equals *content*. Returns the SHA-256 of *content*.

**`tally`** · `src/lib/foundation/perf.py:30` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../perf/recorder.py.md#interface-tally)

**`task_folder`** · `src/lib/factory_client/factory_task_code.py:90-97` · function · ×1 files · ×1 uses

```python
def task_folder(task: FactoryTaskRef) -> Path
```

The folder that holds the task's code now; `TaskCodeUnavailable` when an unmerged task has none.

**`text_over`** · `src/lib/foundation/text_merge.py:31-42` · function · ×1 files · ×1 uses

```python
def text_over(name: str, content: str, base: str | None, stored: str | None) -> str
```

The text to store when *content*, made from *base*, is written to the file *name* that holds *stored*.

- No *base* or nothing *stored*: *content*
- Changes *stored* got since *base* are merged in, TextMergeConflict when they touch those of *content*
- A file that is never merged raises TextMergeConflict on any such change

**`thread_changes`** · `src/lib/threads/thread_owners.py:93-96` · function · ×1 files · ×1 uses

```python
async def thread_changes(pool: ConnectionPool) -> AsyncIterator[AsyncIterator[str]]
```

Listen on one dedicated connection; yields the ids `announce_change` was given, of every user, on any worker.

**`walk_files`** · `src/lib/host_files/file_walk.py:168-175` · function · ×1 files · ×1 uses

```python
def walk_files(base: Path | str, inherited: _IgnoreLayers = ()) -> Iterator[os.DirEntry]
```

Yield listed files below *base*, skipping ignored entries and not following directory symlinks.

**`with_packed_points`** · `src/lib/content/canvas_store.py:382-393` · function · ×1 files · ×1 uses

```python
def with_packed_points(document: dict[str, Any]) -> dict[str, Any]
```

A copy of the canonical *document* for the wire whose strokes hold `packedPoints` in place of `points`.

- x and y count in hundredths and pressure in thousandths, the precision ink is stored in, as steps from the point before
- A stroke with finer points, drawn before ink was rounded, keeps `points`: nothing is lost on the way

**`write_atomically`** · `src/lib/foundation/atomic_write.py:22-44` · function · ×1 files · ×1 uses

```python
def write_atomically(
    path: Path, content: bytes, *, mode: int | None = None, unless: Callable[[], bool] | None = None
) -> bool
```

Replace *path* with *content*, False instead when *unless* holds after the write, right before the rename.

*path*'s directory must exist. *mode* sets the file's permission bits exactly, regardless of the umask.
