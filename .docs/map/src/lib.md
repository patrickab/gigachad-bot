# `src/lib`

The backend's logic behind its routes: storage, model calls, agent threads, factory access, previews and documents.

The web routes call into these modules, which hold the rules, the stored state and the clients of other services. Most app data lies in PostgreSQL; the workbench's LaTeX and Markdown documents and mounted folders are real files on disk. genai-host, a companion service, runs model calls and agent threads (a thread is one agent conversation). The agent factory, which has coding agents build changes in the background, is driven through its command line tool, and its state files are watched and read directly. The workbench, where a user edits a document beside an agent's chat, has its rules in `content/workbench*.py` and `threads/workbench_chats.py`.

Stores of documents, uploads and mounted folders are bound to one user and enter each change in that user's change log, from which other devices catch up; a write to a file on disk that is reported through `host_files/disk_files.py` is logged only after it happened, while pasted videos and the architecture files of a linked repository are written without a log entry. Deleting a chat or project commits first, then `content/references.py` removes the uploads, library PDFs, PDF annotations and project documents nothing else uses; an upload stays while another stored chat shows it. A chat save that names the revision its caller read is refused when the stored chat changed since. A save of a mounted file, note, project document or architecture source that names the text it was made from follows one rule in `foundation/text_merge.py`: separate changes made since are merged, and it is refused when both changed the same lines, or for any change of a canvas or notebook. Without that revision or text, the last writer wins.

Starting, forking, side questions, archiving and deleting of a user's agent thread go through `threads/user_threads.py`, which orders the engine's session, the owner and settings records and the workspace (a git worktree on a branch of its own), if any. A user's message or a due scheduled task passes `threads/thread_sends.py`, which adds what the agent must know, and `threads/engine.py` hands it to genai-host; for a thread with a workspace, `threads/thread_workspaces.py` decides whether the turn runs in the worktree or reads the repository's main checkout. A requested review or merge is stored as a follow-up (`threads/workspace_follow_up_store.py`), which background rounds in every backend worker carry on (`threads/workspace_follow_ups.py`), retrying a step that raised. Periodic work is a job in its own module that `foundation/background.py` repeats, also after a failed run.

## Boundaries

- The backend app, its routes, the LaTeX template scripts, `factory/` and `perf/` import from here; modules here do not import the routes
- The packages and the imports allowed between them are listed in the root `pyproject.toml` and checked there (`pyproject.toml`)
- `foundation/` imports no other package of `src/lib`, and from the app's own code takes no more than the settings in `src/config.py`
- `threads/engine.py`, `threads/user_threads.py` and the stores of thread secrets, status lines and tool output do not check who owns a thread: the routes a browser calls check it through `threads/thread_owners.py`, the routes genai-host calls check its token instead
- Factory actions go through `factory_client/factory_cli.py`, which keeps backend-only variables out of the environment the factory's runners inherit; other programs started for a user get their environment without those variables from `foundation/process_owner.py`, which also marks child processes so that leftovers can be ended
- `host_programs/plugin_runner.py` runs in a project's own Python when the project has a `.venv`, else in the backend's: standard library only, valid on Python 3.9
- The backend's workspace actions go through `factory_client/factory_workspaces.py`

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
| [`foundation/`](lib/foundation.md)         | Shared low-level helpers of the backend: running git, locks, safe file writes, text merging and child processes. |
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
- [`src/backend/`](backend.md)
- [`src/backend/routes/`](backend/routes.md)
- [`templates/latex/`](../templates/latex.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileRoots`](lib/host_files/file_roots.py.md#interface-FileRoots) | class | ×16 | ×75 |  | `src/lib/host_files/file_roots.py:69-296` |
| [`get_postgres_pool`](lib/storage/postgres_pool.py.md#interface-get_postgres_pool) | function | ×14 | ×59 |  | `src/lib/storage/postgres_pool.py:105-118` |
| [`ProjectStore`](lib/content/project_store.py.md#interface-ProjectStore) | class | ×9 | ×33 | Reads and changes one user's projects. A change made while another device writes is applied to what that device stored. | `src/lib/content/project_store.py:91-451` |
| [`UpstreamUnavailable`](lib/foundation/upstream.py.md#interface-UpstreamUnavailable) | class | ×9 | ×9 | The upstream service does not answer. | `src/lib/foundation/upstream.py:23-24` |
| [`AssetStore`](lib/storage/asset_store.py.md#interface-AssetStore) | class | ×8 | ×27 | One user's binary assets. | `src/lib/storage/asset_store.py:45-173` |
| [`ThreadOwners`](lib/threads/thread_owners.py.md#interface-ThreadOwners) | class | ×8 | ×13 | The threads one user owns. | `src/lib/threads/thread_owners.py:115-245` |
| [`DataStore`](lib/storage/data_store.py.md#interface-DataStore) | class | ×6 | ×29 | One user's files by key. | `src/lib/storage/data_store.py:70-117` |
| [`InvalidStorageKey`](lib/storage/data_store.py.md#interface-InvalidStorageKey) | class | ×6 | ×7 | The key is empty, absolute or leaves the storage root. | `src/lib/storage/data_store.py:33-34` |
| [`StorageNotFoundError`](lib/storage/data_store.py.md#interface-StorageNotFoundError) | class | ×6 | ×11 | No file is stored under the key. | `src/lib/storage/data_store.py:29-30` |
| [`ThreadNotOwned`](lib/threads/thread_owners.py.md#interface-ThreadNotOwned) | class | ×6 | ×15 | The user does not own the thread, or no such thread is registered. | `src/lib/threads/thread_owners.py:64-65` |
| [`UpstreamRequestFailed`](lib/foundation/upstream.py.md#interface-UpstreamRequestFailed) | class | ×6 | ×7 | The upstream service refused the request, `status` and `message` are its own. | `src/lib/foundation/upstream.py:31-36` |
| [`ContractModel`](lib/foundation/upstream.py.md#interface-ContractModel) | class | ×5 | ×71 | A frozen model in camelCase that is written in camelCase: it reads both names and ignores unknown fields. | `src/lib/foundation/upstream.py:51-54` |
| [`DiskFiles`](lib/host_files/disk_files.py.md#interface-DiskFiles) | class | ×5 | ×11 |  | `src/lib/host_files/disk_files.py:44-86` |
| [`GitError`](lib/foundation/git.py.md#interface-GitError) | class | ×5 | ×6 | A git command failed, with git's own message (or the timeout/OS error). | `src/lib/foundation/git.py:62-63` |
| [`ArchitectureStore`](lib/content/architecture_workspace.py.md#interface-ArchitectureStore) | class | ×4 | ×11 | The architecture workspace at one location of *files*. | `src/lib/content/architecture_workspace.py:154-241` |
| [`ModelProviderStore`](lib/model_access/model_provider_store.py.md#interface-ModelProviderStore) | class | ×4 | ×7 |  | `src/lib/model_access/model_provider_store.py:135-191` |
| [`ThreadImports`](lib/threads/thread_imports.py.md#interface-ThreadImports) | class | ×4 | ×5 | The imports of every user; callers check ownership. | `src/lib/threads/thread_imports.py:60-93` |
| [`UpstreamContractError`](lib/foundation/upstream.py.md#interface-UpstreamContractError) | class | ×4 | ×6 | The upstream service answered in an unknown shape. | `src/lib/foundation/upstream.py:27-28` |
| [`UserScope`](lib/storage/changes.py.md#interface-UserScope) | class | ×4 | ×22 | The user, and the device they act from, that database access is limited to. | `src/lib/storage/changes.py:28-69` |
| [`is_foreign_thread`](lib/threads/own_threads.py.md#interface-is_foreign_thread) | function | ×4 | ×5 | Whether this backend is a preview that did not create the thread; also when it cannot tell. | `src/lib/threads/own_threads.py:14-25` |
| [`validate_key`](lib/storage/data_store.py.md#interface-validate_key) | function | ×4 | ×4 | *key* in its normal form, InvalidStorageKey when it is empty, absolute or leaves the storage root. | `src/lib/storage/data_store.py:154-170` |
| [`ArchitectureError`](lib/content/architecture_workspace.py.md#interface-ArchitectureError) | class | ×3 | ×3 | A request the workspace cannot honour. | `src/lib/content/architecture_workspace.py:45-46` |
| [`CanvasMutationStore`](lib/content/canvas_store.py.md#interface-CanvasMutationStore) | class | ×3 | ×9 | One user's canvases. | `src/lib/content/canvas_store.py:267-351` |
| [`ChatCleanup`](lib/assistant/chat_cleanup.py.md#interface-ChatCleanup) | class | ×3 | ×6 |  | `src/lib/assistant/chat_cleanup.py:13-31` |
| [`ChatStore`](lib/content/chat_store.py.md#interface-ChatStore) | class | ×3 | ×16 | The chats of one user, addressed by their file name below the chat root. | `src/lib/content/chat_store.py:83-566` |
| [`FactoryCallError`](lib/factory_client/factory_cli.py.md#interface-FactoryCallError) | class | ×3 | ×4 | The factory refused an action or gave no answer. | `src/lib/factory_client/factory_cli.py:28-38` |
| [`FactoryCliMissing`](lib/factory_client/factory_cli.py.md#interface-FactoryCliMissing) | class | ×3 | ×5 | No factory CLI could be started. | `src/lib/factory_client/factory_cli.py:24-25` |
| [`PluginNotFound`](lib/host_programs/plugins.py.md#interface-PluginNotFound) | class | ×3 | ×4 | No such plugin, or it has no page. | `src/lib/host_programs/plugins.py:48-49` |
| [`PreviewError`](lib/previews/preview_runtime.py.md#interface-PreviewError) | class | ×3 | ×3 | A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why. | `src/lib/previews/preview_runtime.py:75-76` |
| [`References`](lib/content/references.py.md#interface-References) | class | ×3 | ×6 | One user's references, and the release of derived data nothing uses any more. | `src/lib/content/references.py:272-463` |
| [`Relocate`](lib/content/document_service.py.md#interface-Relocate) | constant | ×3 | ×5 |  | `src/lib/content/document_service.py:44` |
| [`TextMergeConflict`](lib/foundation/text_merge.py.md#interface-TextMergeConflict) | class | ×3 | ×3 | Both sides changed the same lines, or a file that is never merged. | `src/lib/foundation/text_merge.py:22-23` |
| [`TextMergeError`](lib/foundation/text_merge.py.md#interface-TextMergeError) | class | ×3 | ×3 | `git` is missing or `git merge-file` failed. | `src/lib/foundation/text_merge.py:18-19` |
| [`ThreadSecrets`](lib/threads/thread_secrets.py.md#interface-ThreadSecrets) | class | ×3 | ×5 | The secret requests of every thread; whether the user owns the thread is for the caller to check. | `src/lib/threads/thread_secrets.py:89-255` |
| [`WorkspaceEnded`](lib/threads/thread_workspaces.py.md#interface-WorkspaceEnded) | class | ×3 | ×11 | No turn or `!` command can start in the thread now; the message says why. | `src/lib/threads/thread_workspaces.py:83-84` |
| [`record`](../perf/recorder.py.md#interface-record) | re-export | ×3 | ×5 | from perf/recorder.py | `src/lib/foundation/perf.py:24` |
| [`stop_owned`](lib/foundation/process_owner.py.md#interface-stop_owned) | function | ×3 | ×3 | SIGKILL what still runs of this process's marked children and their descendants, return their pids. | `src/lib/foundation/process_owner.py:153-156` |
| [`AccountRefused`](lib/machine_sync/claude_accounts.py.md#interface-AccountRefused) | class | ×2 | ×2 | The change is not possible with the logins as they are; the text says why. | `src/lib/machine_sync/claude_accounts.py:101-102` |
| [`ArchitectureNotFound`](lib/content/architecture_workspace.py.md#interface-ArchitectureNotFound) | class | ×2 | ×2 | The project has no architecture workspace yet. | `src/lib/content/architecture_workspace.py:49-50` |
| [`Asset`](lib/storage/asset_store.py.md#interface-Asset) | class | ×2 | ×3 |  | `src/lib/storage/asset_store.py:34-42` |
| [`AttachResult`](lib/content/attachments.py.md#interface-AttachResult) | class | ×2 | ×6 |  | `src/lib/content/attachments.py:40-50` |
| [`CanvasBatch`](lib/content/canvas_store.py.md#interface-CanvasBatch) | class | ×2 | ×5 |  | `src/lib/content/canvas_store.py:79-89` |
| [`DiffStart`](lib/factory_client/factory_task_code.py.md#interface-DiffStart) | unknown | ×2 | ×3 |  | `src/lib/factory_client/factory_task_code.py` |
| [`DocumentNameConflict`](lib/content/document_service.py.md#interface-DocumentNameConflict) | class | ×2 | ×2 | Another document already has the destination name. | `src/lib/content/document_service.py:51-52` |
| [`DocumentNotFound`](lib/content/document_service.py.md#interface-DocumentNotFound) | class | ×2 | ×3 | The document is unknown, outside the scope it was named in, or not stored. | `src/lib/content/document_service.py:47-48` |
| [`FactoryTaskRef`](lib/factory_client/factory_task_code.py.md#interface-FactoryTaskRef) | class | ×2 | ×4 | What locates a task's code. | `src/lib/factory_client/factory_task_code.py:29-36` |
| [`FollowUpPending`](lib/threads/workspace_follow_up_store.py.md#interface-FollowUpPending) | class | ×2 | ×4 | The workspace has a pending follow-up: no review or landing starts until it is done. | `src/lib/threads/workspace_follow_up_store.py:42-46` |
| [`KernelRef`](lib/host_programs/jupyter.py.md#interface-KernelRef) | class | ×2 | ×4 |  | `src/lib/host_programs/jupyter.py:127-129` |
| [`KernelSpecList`](lib/host_programs/jupyter.py.md#interface-KernelSpecList) | class | ×2 | ×4 |  | `src/lib/host_programs/jupyter.py:122-124` |
| [`LoginsUnreadable`](lib/machine_sync/login_sync.py.md#interface-LoginsUnreadable) | class | ×2 | ×2 | `auth.json` holds no JSON object right now. | `src/lib/machine_sync/login_sync.py:115-116` |
| [`MachinesFileInvalid`](lib/machine_sync/machines.py.md#interface-MachinesFileInvalid) | class | ×2 | ×4 |  | `src/lib/machine_sync/machines.py:80-81` |
| [`NOTE`](lib/storage/storage_namespace.py.md#interface-NOTE) | constant | ×2 | ×2 |  | `src/lib/storage/storage_namespace.py:11` |
| [`NoThreadWorkspace`](lib/threads/thread_workspaces.py.md#interface-NoThreadWorkspace) | class | ×2 | ×6 | The thread works in no workspace. | `src/lib/threads/thread_workspaces.py:79-80` |
| [`NoticeLevel`](lib/threads/thread_tool_status.py.md#interface-NoticeLevel) | constant | ×2 | ×2 |  | `src/lib/threads/thread_tool_status.py:29` |
| [`Plugin`](lib/host_programs/plugins.py.md#interface-Plugin) | class | ×2 | ×4 |  | `src/lib/host_programs/plugins.py:57-64` |
| [`PluginFailed`](lib/host_programs/plugins.py.md#interface-PluginFailed) | class | ×2 | ×3 | The plugin's own code or page failed. | `src/lib/host_programs/plugins.py:52-53` |
| [`PostgresDataStore`](lib/storage/postgres_data_store.py.md#interface-PostgresDataStore) | class | ×2 | ×3 | One user's files. Every write and delete is logged for the user's devices. | `src/lib/storage/postgres_data_store.py:28-336` |
| [`PostgresFileRootRepository`](lib/host_files/file_roots_repository.py.md#interface-PostgresFileRootRepository) | class | ×2 | ×2 |  | `src/lib/host_files/file_roots_repository.py:40-90` |
| [`PostgresProjectRenamer`](lib/content/project_rename.py.md#interface-PostgresProjectRenamer) | class | ×2 | ×3 | Renames projects of one user. | `src/lib/content/project_rename.py:235-314` |
| [`PromptStore`](lib/model_access/prompt_store.py.md#interface-PromptStore) | class | ×2 | ×3 |  | `src/lib/model_access/prompt_store.py:69-174` |
| [`SandboxFiles`](lib/assistant/sandbox_files.py.md#interface-SandboxFiles) | class | ×2 | ×4 |  | `src/lib/assistant/sandbox_files.py:22-65` |
| [`SandboxRunner`](lib/assistant/agent_sandbox_adapter.py.md#interface-SandboxRunner) | class | ×2 | ×3 |  | `src/lib/assistant/agent_sandbox_adapter.py:19-20` |
| [`ScheduledTask`](lib/threads/scheduled_tasks.py.md#interface-ScheduledTask) | class | ×2 | ×8 | `next_run_at` is None while the task is paused and once a single run is over. | `src/lib/threads/scheduled_tasks.py:97-104` |
| [`ScheduledTasks`](lib/threads/scheduled_tasks.py.md#interface-ScheduledTasks) | class | ×2 | ×5 |  | `src/lib/threads/scheduled_tasks.py:233-366` |
| [`SecretReferenceRefused`](lib/threads/thread_secrets.py.md#interface-SecretReferenceRefused) | class | ×2 | ×7 | A reference that cannot be used: malformed, of another scheme, or not resolvable now. | `src/lib/threads/thread_secrets.py:53-54` |
| [`SecretRequestNotFound`](lib/threads/thread_secrets.py.md#interface-SecretRequestNotFound) | class | ×2 | ×4 | The thread has no such request, or it is not in the state the operation needs. | `src/lib/threads/thread_secrets.py:45-46` |
| [`SessionLogs`](lib/threads/session_log.py.md#interface-SessionLogs) | class | ×2 | ×4 | The logs of every thread; whether the user owns a thread is for the caller to check. | `src/lib/threads/session_log.py:198-350` |
| [`SessionTopic`](lib/threads/session_log.py.md#interface-SessionTopic) | class | ×2 | ×2 | What the session did on one subject, in the few lines its agent keeps of it. | `src/lib/threads/session_log.py:101-108` |
| [`ShareLinks`](lib/content/share_links.py.md#interface-ShareLinks) | class | ×2 | ×5 | The owner's side: create, inspect and revoke the links of their own resources. | `src/lib/content/share_links.py:94-131` |
| [`TaskCodeUnavailable`](lib/factory_client/factory_task_code.py.md#interface-TaskCodeUnavailable) | class | ×2 | ×3 | The task's code or its base cannot be found any more (or yet). | `src/lib/factory_client/factory_task_code.py:39-40` |
| [`TaskDefinition`](lib/threads/scheduled_tasks.py.md#interface-TaskDefinition) | class | ×2 | ×5 | Either `cwd`, the folder each run starts a new thread in (on `model`, None for the default one), or `thread_id`. | `src/lib/threads/scheduled_tasks.py:74-82` |
| [`TaskDiff`](lib/factory_client/factory_task_code.py.md#interface-TaskDiff) | class | ×2 | ×2 | *files* are all changed files, *omitted* those that `diff` leaves out to stay within its size limit. | `src/lib/factory_client/factory_task_code.py:63-71` |
| [`ThreadToolStatus`](lib/threads/thread_tool_status.py.md#interface-ThreadToolStatus) | class | ×2 | ×5 | Status lines and notices of every thread; whether the user owns the thread is for the caller to check. | `src/lib/threads/thread_tool_status.py:50-96` |
| [`ThreadUiParts`](lib/threads/thread_ui_parts.py.md#interface-ThreadUiParts) | class | ×2 | ×4 | The parts of every thread; whether the user owns the thread is for the caller to check. | `src/lib/threads/thread_ui_parts.py:62-169` |
| [`ToolNotice`](lib/threads/thread_tool_status.py.md#interface-ToolNotice) | class | ×2 | ×2 |  | `src/lib/threads/thread_tool_status.py:41-47` |
| [`UiPart`](lib/threads/thread_ui_parts.py.md#interface-UiPart) | class | ×2 | ×2 |  | `src/lib/threads/thread_ui_parts.py:40-46` |
| [`UserSettingsStore`](lib/storage/user_settings.py.md#interface-UserSettingsStore) | class | ×2 | ×4 |  | `src/lib/storage/user_settings.py:101-119` |
| [`WorkspaceBusy`](lib/threads/thread_workspaces.py.md#interface-WorkspaceBusy) | class | ×2 | ×4 | The workspace's state allows no review or merge now; the message names the state. | `src/lib/threads/thread_workspaces.py:118-122` |
| [`database_url`](lib/storage/db_schema.py.md#interface-database_url) | function | ×2 | ×2 | *explicit_url*, else that of the environment. RuntimeError without either. | `src/lib/storage/db_schema.py:48-55` |
| [`document_folder`](lib/content/workbench.py.md#interface-document_folder) | function | ×2 | ×4 | The folder of document *stem* of project *slug*, ValueError when either cannot name a folder. | `src/lib/content/workbench.py:48-50` |
| [`factory_call`](lib/factory_client/factory_cli.py.md#interface-factory_call) | function | ×2 | ×3 | The result of the factory's *action*, None when it answers nothing; *origin* is the Pi session it runs for. | `src/lib/factory_client/factory_cli.py:41-49` |
| [`forwardable_headers`](lib/foundation/upstream.py.md#interface-forwardable_headers) | function | ×2 | ×2 | *headers* of a proxied message without the hop-by-hop fields and the lowercase names in *dropped*. | `src/lib/foundation/upstream.py:79-82` |
| [`git_text`](lib/foundation/git.py.md#interface-git_text) | function | ×2 | ×4 | What git prints in *directory*, *errors* as in `run_git`. Any failure raises GitError. | `src/lib/foundation/git.py:66-79` |
| [`is_neovim_installed`](lib/host_programs/neovim_session.py.md#interface-is_neovim_installed) | function | ×2 | ×2 | Whether `nvim` is on PATH and the user has a config for it. | `src/lib/host_programs/neovim_session.py:46-49` |
| [`is_project_document`](lib/content/references.py.md#interface-is_project_document) | function | ×2 | ×2 |  | `src/lib/content/references.py:136-138` |
| [`is_recording`](../perf/recorder.py.md#interface-is_recording) | re-export | ×2 | ×2 | from perf/recorder.py | `src/lib/foundation/perf.py:21` |
| [`kind_of`](lib/content/attachments.py.md#interface-kind_of) | function | ×2 | ×5 | The kind of an attachment by its *mime* and suffix. An image is only known by its *mime*. | `src/lib/content/attachments.py:69-78` |
| [`machine_settings`](lib/foundation/machine_settings.py.md#interface-machine_settings) | function | ×2 | ×2 | Read the settings anew, waiting for a subprocess. Raises `MachineFileError` or `MachineSettingsUnavailable`. | `src/lib/foundation/machine_settings.py:40-43` |
| [`reap_orphans`](lib/foundation/process_owner.py.md#interface-reap_orphans) | function | ×2 | ×2 | SIGKILL this user's marked processes whose owner no longer runs, return their pids. | `src/lib/foundation/process_owner.py:159-161` |
| [`repeat`](lib/foundation/background.py.md#interface-repeat) | function | ×2 | ×3 | Run now and *every_seconds* after each run's end, until cancelled. | `src/lib/foundation/background.py:15-30` |
| [`resolve_user`](lib/storage/identity_store.py.md#interface-resolve_user) | function | ×2 | ×2 | The user owning *login*, registered with *device_id* when new. Refreshes the device every `DEVICE_SEEN_INTERVAL`. | `src/lib/storage/identity_store.py:16-47` |
| [`sync_pdf`](lib/content/attachments.py.md#interface-sync_pdf) | function | ×2 | ×3 | Store a PDF in the library and return its markdown, or None and its extraction is queued. | `src/lib/content/attachments.py:81-87` |
| [`task_diff`](lib/factory_client/factory_task_code.py.md#interface-task_diff) | function | ×2 | ×2 | The task's code against its base, lockfiles last; a diff over `MAX_PATCH_CHARS` leaves out whole files. | `src/lib/factory_client/factory_task_code.py:213-232` |
| [`under`](lib/content/document_service.py.md#interface-under) | function | ×2 | ×3 | Whether *key* is *prefix* itself or lies below it. | `src/lib/content/document_service.py:63-65` |
| [`upgrade`](lib/storage/db_schema.py.md#interface-upgrade) | function | ×2 | ×2 | Apply all pending steps or none, return their names. | `src/lib/storage/db_schema.py:101-123` |
| [`write_atomically`](lib/foundation/atomic_write.py.md#interface-write_atomically) | function | ×2 | ×2 | Replace *path*, whose directory must exist, with *content*. | `src/lib/foundation/atomic_write.py:15-32` |
| [`Access`](lib/content/share_links.py.md#interface-Access) | constant | ×1 | ×3 |  | `src/lib/content/share_links.py:29` |
| [`AccountUnknown`](lib/machine_sync/claude_accounts.py.md#interface-AccountUnknown) | class | ×1 | ×1 | No parked login has this name. | `src/lib/machine_sync/claude_accounts.py:97-98` |
| [`Action`](../perf/recorder.py.md#interface-Action) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:12` |
| [`AgentRef`](lib/threads/thread_configs.py.md#interface-AgentRef) | class | ×1 | ×2 | An agent in one version; None stands for whatever version is current. | `src/lib/threads/thread_configs.py:62-72` |
| [`AgentSandboxRunnerAdapter`](lib/assistant/agent_sandbox_adapter.py.md#interface-AgentSandboxRunnerAdapter) | class | ×1 | ×1 | Runs scripts side by side, those beyond `_MAX_PARALLEL_SCRIPTS` once an earlier one ends. | `src/lib/assistant/agent_sandbox_adapter.py:23-37` |
| [`AllowListRefused`](lib/threads/secret_allow_list.py.md#interface-AllowListRefused) | class | ×1 | ×2 | The allow-list file is shared with group or others, or holds a malformed line or a repeated name. | `src/lib/threads/secret_allow_list.py:20-21` |
| [`BITWARDEN_REFERENCE`](lib/threads/thread_secrets.py.md#interface-BITWARDEN_REFERENCE) | constant | ×1 | ×1 |  | `src/lib/threads/thread_secrets.py:35` |
| [`BackgroundJobs`](lib/foundation/background.py.md#interface-BackgroundJobs) | class | ×1 | ×2 | Coroutines that run until they are stopped together. | `src/lib/foundation/background.py:51-65` |
| [`Briefing`](lib/threads/session_log.py.md#interface-Briefing) | class | ×1 | ×1 | A session's newest report and how many of its decisions wait. | `src/lib/threads/session_log.py:112-120` |
| [`C4Model`](lib/content/c4_service.py.md#interface-C4Model) | class | ×1 | ×2 | The model as the UI draws it; all but its parse errors passes through to the browser as is. | `src/lib/content/c4_service.py:35-40` |
| [`C4ServiceUnavailable`](lib/content/c4_service.py.md#interface-C4ServiceUnavailable) | class | ×1 | ×1 | The C4 service is not running or failed internally. | `src/lib/content/c4_service.py:23-24` |
| [`CHANNEL`](lib/storage/changes.py.md#interface-CHANNEL) | constant | ×1 | ×1 |  | `src/lib/storage/changes.py:17` |
| [`CHAT_SKILLS`](lib/assistant/chat_skills.py.md#interface-CHAT_SKILLS) | constant | ×1 | ×1 |  | `src/lib/assistant/chat_skills.py:24-32` |
| [`COPY_ACTIONS`](lib/previews/preview_plans.py.md#interface-COPY_ACTIONS) | constant | ×1 | ×1 |  | `src/lib/previews/preview_plans.py:41` |
| [`CanvasMutation`](lib/content/canvas_store.py.md#interface-CanvasMutation) | class | ×1 | ×1 |  | `src/lib/content/canvas_store.py:59-75` |
| [`CanvasNotFound`](lib/content/canvas_store.py.md#interface-CanvasNotFound) | class | ×1 | ×1 | The user has no canvas under this key. | `src/lib/content/canvas_store.py:46-47` |
| [`Change`](lib/content/architecture_service.py.md#interface-Change) | class | ×1 | ×5 | What to change in the sources: first *edit* rewrites their texts, then *ops* apply. | `src/lib/content/architecture_service.py:20-30` |
| [`ChatFileNotFound`](lib/threads/workbench_chats.py.md#interface-ChatFileNotFound) | class | ×1 | ×1 | No file or stored canvas lives at the path. | `src/lib/threads/workbench_chats.py:39-40` |
| [`ChatList`](lib/threads/workbench_chats.py.md#interface-ChatList) | class | ×1 | ×1 | The file's link, and those of its threads that still exist and are not archived, in link order. | `src/lib/threads/workbench_chats.py:74-78` |
| [`ChatThreadNotFound`](lib/threads/workbench_chats.py.md#interface-ChatThreadNotFound) | class | ×1 | ×1 | The thread asked for by id is not the user's, or the engine lost it. | `src/lib/threads/workbench_chats.py:43-44` |
| [`ChatTools`](lib/assistant/chat_tools.py.md#interface-ChatTools) | class | ×1 | ×1 | Runs the tool calls of one turn. | `src/lib/assistant/chat_tools.py:120-224` |
| [`ChatUploads`](lib/content/attachments.py.md#interface-ChatUploads) | class | ×1 | ×3 | The files uploaded into one chat. A filename that leaves the chat's folder raises `InvalidStorageKey`. | `src/lib/content/attachments.py:132-243` |
| [`CheckoutReport`](lib/host_files/checkout_watch.py.md#interface-CheckoutReport) | class | ×1 | ×1 | What the watch tells of a checkout. | `src/lib/host_files/checkout_watch.py:45-55` |
| [`CheckoutWatcher`](lib/host_files/checkout_watch.py.md#interface-CheckoutWatcher) | class | ×1 | ×2 | Watches a set of checkouts and tells *on_report* about each by the path the caller gave. | `src/lib/host_files/checkout_watch.py:262-305` |
| [`ChildRefused`](lib/threads/child_sessions.py.md#interface-ChildRefused) | class | ×1 | ×1 | The session cannot start or message this child. | `src/lib/threads/child_sessions.py:60-61` |
| [`ChildSession`](lib/threads/child_sessions.py.md#interface-ChildSession) | class | ×1 | ×1 |  | `src/lib/threads/child_sessions.py:64-69` |
| [`ClaudeAccounts`](lib/machine_sync/claude_accounts.py.md#interface-ClaudeAccounts) | class | ×1 | ×1 |  | `src/lib/machine_sync/claude_accounts.py:78-80` |
| [`ClipboardError`](lib/host_programs/neovim_session.py.md#interface-ClipboardError) | class | ×1 | ×1 | The clipboard could not be read, Neovim shows the message. | `src/lib/host_programs/neovim_session.py:78-79` |
| [`DecidedEntry`](lib/threads/decisions.py.md#interface-DecidedEntry) | class | ×1 | ×3 |  | `src/lib/threads/decisions.py:87-94` |
| [`DetailValue`](lib/foundation/perf.py.md#interface-DetailValue) | re-export | ×1 | ×12 |  | `src/lib/foundation/perf.py:11-28` |
| [`Deviations`](lib/threads/thread_configs.py.md#interface-Deviations) | class | ×1 | ×1 | A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`. | `src/lib/threads/thread_configs.py:36-59` |
| [`DisputeUndecided`](lib/threads/workspace_reviews.py.md#interface-DisputeUndecided) | class | ×1 | ×1 | The user has not decided yet on rejections the reviewer did not accept; the message names their findings. | `src/lib/threads/workspace_reviews.py:49-56` |
| [`DocumentChats`](lib/threads/workbench_chats.py.md#interface-DocumentChats) | class | ×1 | ×3 | The chats of one user's workbench files. | `src/lib/threads/workbench_chats.py:91-166` |
| [`DocumentScope`](lib/content/document_service.py.md#interface-DocumentScope) | class | ×1 | ×6 | The notes (empty slug) or the documents of one project. | `src/lib/content/document_service.py:69-122` |
| [`EVENT_KEYS`](lib/storage/changes.py.md#interface-EVENT_KEYS) | constant | ×1 | ×1 |  | `src/lib/storage/changes.py:18` |
| [`Entity`](lib/content/canvas_store.py.md#interface-Entity) | constant | ×1 | ×1 |  | `src/lib/content/canvas_store.py:27` |
| [`Entry`](lib/storage/data_store.py.md#interface-Entry) | class | ×1 | ×2 | A stored file or directory. A directory has neither size, revision nor `modified`, the time of a file's last write. | `src/lib/storage/data_store.py:49-56` |
| [`FACTORY_CLI`](lib/previews/preview_plans.py.md#interface-FACTORY_CLI) | constant | ×1 | ×1 |  | `src/lib/previews/preview_plans.py:37` |
| [`FactoryBusy`](lib/factory_client/factory_workspaces.py.md#interface-FactoryBusy) | class | ×1 | ×1 | No free slot, or a session's turn still holds the workspace. | `src/lib/factory_client/factory_workspaces.py:95-96` |
| [`FactoryChanges`](lib/factory_client/factory_changes.py.md#interface-FactoryChanges) | class | ×1 | ×3 | One watch of the factory's state for all listeners, running while there is one. | `src/lib/factory_client/factory_changes.py:265-386` |
| [`FedFolders`](lib/previews/preview_plans.py.md#interface-FedFolders) | class | ×1 | ×2 | Where a preview keeps what it is fed. | `src/lib/previews/preview_plans.py:60-90` |
| [`FigureNotDrawable`](lib/assistant/plot_image.py.md#interface-FigureNotDrawable) | class | ×1 | ×1 | Plotly itself fails on the figure, so the user would see no plot either. The message is for the script's author. | `src/lib/assistant/plot_image.py:78-79` |
| [`FileWatcher`](lib/host_files/file_watch.py.md#interface-FileWatcher) | class | ×1 | ×2 | Tells *on_change* the changed paths of one watch set, spelled as the caller gave them. | `src/lib/host_files/file_watch.py:122-206` |
| [`FindingAnswer`](lib/factory_client/generated_models.py.md#interface-FindingAnswer) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:286-292` |
| [`FindingRuling`](lib/factory_client/generated_models.py.md#interface-FindingRuling) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:302-308` |
| [`FixReport`](lib/threads/workspace_reviews.py.md#interface-FixReport) | class | ×1 | ×1 | The agent's answers to all findings of a round, and what the user decided on any of them. | `src/lib/threads/workspace_reviews.py:77-82` |
| [`GRAPH`](lib/storage/storage_namespace.py.md#interface-GRAPH) | constant | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:13` |
| [`HostChoice`](lib/machine_sync/machines.py.md#interface-HostChoice) | class | ×1 | ×1 | A host the composer lists. `origin` is where its gigachad answers, None while it does not. | `src/lib/machine_sync/machines.py:153-159` |
| [`InvalidCanvasMutation`](lib/content/canvas_store.py.md#interface-InvalidCanvasMutation) | class | ×1 | ×1 | A mutation whose id and value do not fit its kind. | `src/lib/content/canvas_store.py:54-55` |
| [`InvalidCanvasSnapshot`](lib/content/canvas_store.py.md#interface-InvalidCanvasSnapshot) | class | ×1 | ×1 | The stored content is not a canvas this version can read. | `src/lib/content/canvas_store.py:50-51` |
| [`InvalidDocumentName`](lib/content/document_service.py.md#interface-InvalidDocumentName) | class | ×1 | ×1 | A rename target without a usable file name. | `src/lib/content/document_service.py:59-60` |
| [`JupyterHost`](lib/host_programs/jupyter.py.md#interface-JupyterHost) | class | ×1 | ×1 | The Jupyter Server and the kernels of the notebooks, safe to call from any thread. | `src/lib/host_programs/jupyter.py:261-616` |
| [`Kind`](lib/content/share_links.py.md#interface-Kind) | constant | ×1 | ×4 |  | `src/lib/content/share_links.py:28` |
| [`Kind`](lib/content/workbench.py.md#interface-Kind) | constant | ×1 | ×5 |  | `src/lib/content/workbench.py:17` |
| [`LinkedSession`](lib/threads/workbench_chats.py.md#interface-LinkedSession) | class | ×1 | ×1 | The threads of a file: the active one (null: a new one starts), all in the order they were linked, and in `moved` those… | `src/lib/threads/workbench_chats.py:47-53` |
| [`Login`](lib/model_access/generated_models.py.md#interface-Login) | class | ×1 | ×1 |  | `src/lib/model_access/generated_models.py:94-100` |
| [`LoginMethod`](lib/model_access/generated_models.py.md#interface-LoginMethod) | constant | ×1 | ×1 |  | `src/lib/model_access/generated_models.py:86` |
| [`MAX_REQUEST_TIMEOUT_SECONDS`](lib/threads/thread_secrets.py.md#interface-MAX_REQUEST_TIMEOUT_SECONDS) | constant | ×1 | ×2 |  | `src/lib/threads/thread_secrets.py:32` |
| [`Machine`](lib/machine_sync/machines.py.md#interface-Machine) | class | ×1 | ×3 | A machine of the user. A `host` runs gigachad itself, a `workhorse` only takes jobs. | `src/lib/machine_sync/machines.py:92-115` |
| [`MachineFileError`](lib/foundation/machine_settings.py.md#interface-MachineFileError) | class | ×1 | ×1 | The machine file is refused, the message names the file and the entry at fault, if there is one. | `src/lib/foundation/machine_settings.py:13-14` |
| [`MachineSettingsUnavailable`](lib/foundation/machine_settings.py.md#interface-MachineSettingsUnavailable) | class | ×1 | ×1 | The settings could not be read, e.g. without `bun` on PATH. Nothing is known about the machine file. | `src/lib/foundation/machine_settings.py:17-18` |
| [`MachineStatus`](lib/machine_sync/machines.py.md#interface-MachineStatus) | class | ×1 | ×1 | What a machine reported just now; with a `problem` it takes no work and the rest is unknown or partial. | `src/lib/machine_sync/machines.py:127-140` |
| [`MessageAlreadySent`](lib/threads/thread_workspaces.py.md#interface-MessageAlreadySent) | class | ×1 | ×1 | The thread holds a message with this key: the send is a repeat and must change nothing. | `src/lib/threads/thread_workspaces.py:98-99` |
| [`MutationKind`](lib/content/canvas_store.py.md#interface-MutationKind) | constant | ×1 | ×1 |  | `src/lib/content/canvas_store.py:28` |
| [`NAME_PATTERN`](lib/threads/secret_allow_list.py.md#interface-NAME_PATTERN) | constant | ×1 | ×1 |  | `src/lib/threads/secret_allow_list.py:15` |
| [`NEW_DOCUMENT_SUFFIXES`](lib/content/workbench.py.md#interface-NEW_DOCUMENT_SUFFIXES) | constant | ×1 | ×1 |  | `src/lib/content/workbench.py:22` |
| [`NameTaken`](lib/storage/data_store.py.md#interface-NameTaken) | class | ×1 | ×1 | Something else already has the name or key an item was to get. | `src/lib/storage/data_store.py:25-26` |
| [`NeovimSession`](lib/host_programs/neovim_session.py.md#interface-NeovimSession) | class | ×1 | ×6 | One `nvim` process editing temporary copies of documents, each identified by its app path. | `src/lib/host_programs/neovim_session.py:149-504` |
| [`NoHeldMerge`](lib/threads/thread_workspaces.py.md#interface-NoHeldMerge) | class | ×1 | ×1 | No review runs whose merge is on hold. | `src/lib/threads/thread_workspaces.py:149-156` |
| [`NoMergePending`](lib/threads/thread_workspaces.py.md#interface-NoMergePending) | class | ×1 | ×1 | No merge is to follow by itself, or it started already. | `src/lib/threads/thread_workspaces.py:142-146` |
| [`NoReviewToAnswer`](lib/threads/workspace_reviews.py.md#interface-NoReviewToAnswer) | class | ×1 | ×1 | The workspace has no ended review with findings, or not the ones the agent names. | `src/lib/threads/workspace_reviews.py:45-46` |
| [`NoRunner`](lib/machine_sync/machines.py.md#interface-NoRunner) | class | ×1 | ×1 | No machine can take the task; the message says why for each. | `src/lib/machine_sync/machines.py:84-85` |
| [`NotReading`](lib/threads/thread_workspaces.py.md#interface-NotReading) | class | ×1 | ×1 | The agent asked for a worktree though it can change files where it is. | `src/lib/threads/thread_workspaces.py:102-108` |
| [`ONE_PASSWORD_REFERENCE`](lib/threads/thread_secrets.py.md#interface-ONE_PASSWORD_REFERENCE) | constant | ×1 | ×1 |  | `src/lib/threads/thread_secrets.py:36` |
| [`OpenedChat`](lib/threads/workbench_chats.py.md#interface-OpenedChat) | class | ×1 | ×1 | The opened chat of a file. Only a PDF has `pdf_text`, only LaTeX has `templates`, the folder of the template sets. | `src/lib/threads/workbench_chats.py:63-71` |
| [`Outcome`](../perf/recorder.py.md#interface-Outcome) | re-export | ×1 | ×2 | from perf/recorder.py | `src/lib/foundation/perf.py:16` |
| [`OutcomeState`](lib/threads/thread_secrets.py.md#interface-OutcomeState) | constant | ×1 | ×2 |  | `src/lib/threads/thread_secrets.py:41` |
| [`OverruleRequest`](lib/threads/decisions.py.md#interface-OverruleRequest) | class | ×1 | ×1 |  | `src/lib/threads/decisions.py:69-77` |
| [`PDFS`](lib/storage/storage_namespace.py.md#interface-PDFS) | constant | ×1 | ×2 |  | `src/lib/storage/storage_namespace.py:19` |
| [`PLOTLY_MEDIA_TYPE`](lib/assistant/sandbox_files.py.md#interface-PLOTLY_MEDIA_TYPE) | constant | ×1 | ×1 |  | `src/lib/assistant/sandbox_files.py:17` |
| [`PREVIEW_PORTS`](lib/foundation/addresses.py.md#interface-PREVIEW_PORTS) | constant | ×1 | ×1 |  | `src/lib/foundation/addresses.py:30` |
| [`PROMPT_MAX_LENGTH`](lib/threads/scheduled_tasks.py.md#interface-PROMPT_MAX_LENGTH) | constant | ×1 | ×3 |  | `src/lib/threads/scheduled_tasks.py:33` |
| [`ParentDiverged`](lib/content/chat_store.py.md#interface-ParentDiverged) | class | ×1 | ×1 | The parent chat gained pairs after the branch point, so a merge would interleave histories. | `src/lib/content/chat_store.py:32-33` |
| [`PathNotAllowed`](lib/threads/workbench_chats.py.md#interface-PathNotAllowed) | class | ×1 | ×1 | The path lies outside the user's file roots. | `src/lib/threads/workbench_chats.py:35-36` |
| [`PlotFailed`](lib/assistant/plots.py.md#interface-PlotFailed) | class | ×1 | ×1 | The script failed or left no figure. The message tells its author why. | `src/lib/assistant/plots.py:102-103` |
| [`PlotImageFailed`](lib/assistant/plot_image.py.md#interface-PlotImageFailed) | class | ×1 | ×1 | The image could not be drawn. The message says why. | `src/lib/assistant/plot_image.py:74-75` |
| [`PluginHost`](lib/host_programs/plugins.py.md#interface-PluginHost) | class | ×1 | ×1 | Runs the servers of the plugins in use. Lives on the event loop. | `src/lib/host_programs/plugins.py:312-446` |
| [`PluginPage`](lib/host_programs/plugins.py.md#interface-PluginPage) | class | ×1 | ×2 |  | `src/lib/host_programs/plugins.py:68-71` |
| [`PostgresKeyRelocator`](lib/content/project_rename.py.md#interface-PostgresKeyRelocator) | class | ×1 | ×1 | Moves single documents of one user together with every stored reference to them. | `src/lib/content/project_rename.py:317-372` |
| [`Preview`](lib/previews/preview_runtime.py.md#interface-Preview) | class | ×1 | ×4 | A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail. | `src/lib/previews/preview_runtime.py:97-102` |
| [`PreviewNotConfigured`](lib/previews/preview_runtime.py.md#interface-PreviewNotConfigured) | class | ×1 | ×1 | The folder's `factory.yaml` has no `preview` section. | `src/lib/previews/preview_runtime.py:83-84` |
| [`ProfileUnavailable`](lib/machine_sync/login_sync.py.md#interface-ProfileUnavailable) | re-export | ×1 | ×1 | from src/lib/machine_sync/login_sync.py | `src/lib/machine_sync/claude_accounts.py:34` |
| [`ProfileUnavailable`](lib/machine_sync/login_sync.py.md#interface-ProfileUnavailable) | class | ×1 | ×1 | Anthropic did not say whose login this is. | `src/lib/machine_sync/login_sync.py:119-120` |
| [`ProjectNotFound`](lib/content/document_service.py.md#interface-ProjectNotFound) | class | ×1 | ×1 | A project scope names a project the catalog does not have. | `src/lib/content/document_service.py:55-56` |
| [`PromptNameConflict`](lib/model_access/prompt_store.py.md#interface-PromptNameConflict) | class | ×1 | ×1 | Another prompt already has the slug of the new one. | `src/lib/model_access/prompt_store.py:65-66` |
| [`PtyProcess`](lib/host_programs/pty_process.py.md#interface-PtyProcess) | class | ×1 | ×3 | One process in its own session on a PTY; a program whose output is not read gets blocked. | `src/lib/host_programs/pty_process.py:50-197` |
| [`Released`](lib/content/references.py.md#interface-Released) | class | ×1 | ×1 | What a delete let go of, for `References.release` once the delete committed. | `src/lib/content/references.py:164-183` |
| [`RemoteJupyterHost`](lib/host_programs/jupyter_service.py.md#interface-RemoteJupyterHost) | class | ×1 | ×1 | `JupyterHost` in the Jupyter service, safe to call from any thread. | `src/lib/host_programs/jupyter_service.py:56-157` |
| [`RemotePluginHost`](lib/host_programs/plugin_service.py.md#interface-RemotePluginHost) | class | ×1 | ×1 | `PluginHost` in the plugin service; `UpstreamUnavailable` when it does not answer. Lives on the event loop. | `src/lib/host_programs/plugin_service.py:29-85` |
| [`RemovedTask`](lib/factory_client/generated_models.py.md#interface-RemovedTask) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:260-262` |
| [`ReviewLimitReached`](lib/threads/thread_workspaces.py.md#interface-ReviewLimitReached) | class | ×1 | ×1 | The agent had its `MAX_REVIEWS` reviews since the user last had a say. | `src/lib/threads/thread_workspaces.py:133-139` |
| [`Runner`](lib/machine_sync/machines.py.md#interface-Runner) | class | ×1 | ×1 | A reserved place on a machine: the session to run the job in. | `src/lib/machine_sync/machines.py:162-170` |
| [`RunnerRequest`](lib/machine_sync/machines.py.md#interface-RunnerRequest) | class | ×1 | ×1 | What a job needs. `machine` is an id or an unambiguous name, and the only way to one with preference `manual`. | `src/lib/machine_sync/machines.py:143-150` |
| [`SHARE_LINK`](lib/content/share_links.py.md#interface-SHARE_LINK) | constant | ×1 | ×1 |  | `src/lib/content/share_links.py:33` |
| [`SYS_OCR_TEXT_EXTRACTION`](lib/assistant/non_user_prompts.py.md#interface-SYS_OCR_TEXT_EXTRACTION) | constant | ×1 | ×1 |  | `src/lib/assistant/non_user_prompts.py:4-24` |
| [`Schedule`](lib/threads/scheduled_tasks.py.md#interface-Schedule) | class | ×1 | ×2 | Exactly one of `cron`, `every_minutes` and `run_at`; a `run_at` without an offset is a wall time of `timezone`. | `src/lib/threads/scheduled_tasks.py:61-71` |
| [`SecretHandleUnusable`](lib/threads/thread_secrets.py.md#interface-SecretHandleUnusable) | class | ×1 | ×1 | The request holds no reference to fetch: still open, declined, or answered with a value. | `src/lib/threads/thread_secrets.py:49-50` |
| [`SecretNameUnknown`](lib/threads/secret_allow_list.py.md#interface-SecretNameUnknown) | class | ×1 | ×2 |  | `src/lib/threads/secret_allow_list.py:24-25` |
| [`SecretRequest`](lib/threads/thread_secrets.py.md#interface-SecretRequest) | class | ×1 | ×1 | An open request as the browser gets it: never give it the reference or the value. | `src/lib/threads/thread_secrets.py:62-72` |
| [`SessionBusy`](lib/threads/thread_workspaces.py.md#interface-SessionBusy) | class | ×1 | ×1 | The same works in a moment, once the session has moved or its running turn ended. | `src/lib/threads/thread_workspaces.py:94-95` |
| [`SessionDecision`](lib/threads/session_log.py.md#interface-SessionDecision) | class | ×1 | ×1 | A decision with what became of it: open until `answered_at` is set. | `src/lib/threads/session_log.py:83-97` |
| [`SessionLogEntry`](lib/threads/session_log.py.md#interface-SessionLogEntry) | class | ×1 | ×1 |  | `src/lib/threads/session_log.py:72-79` |
| [`SessionReport`](lib/threads/session_log.py.md#interface-SessionReport) | class | ×1 | ×1 | One report: where the session stands, what got done since the last one and which decisions opened or closed. | `src/lib/threads/session_log.py:59-68` |
| [`SessionsAtWork`](lib/threads/thread_workspaces.py.md#interface-SessionsAtWork) | class | ×1 | ×1 | Sessions work in the worktree that was to be released; the message names them. | `src/lib/threads/thread_workspaces.py:125-130` |
| [`SettingChange`](lib/machine_sync/settings_sync.py.md#interface-SettingChange) | class | ×1 | ×2 | A value and when it was chosen; `value` is None once it was removed, a document's value is its text. | `src/lib/machine_sync/settings_sync.py:72-76` |
| [`ShareGrant`](lib/content/share_links.py.md#interface-ShareGrant) | class | ×1 | ×10 | What a live secret grants: its owner's resource, acted on with the owner's authority. | `src/lib/content/share_links.py:82-86` |
| [`ShareTarget`](lib/content/share_links.py.md#interface-ShareTarget) | class | ×1 | ×2 | One shareable resource of a user: a document key or an asset path. | `src/lib/content/share_links.py:62-78` |
| [`ShareTargetNotFound`](lib/content/share_links.py.md#interface-ShareTargetNotFound) | class | ×1 | ×1 | The owner has no such resource to share. | `src/lib/content/share_links.py:36-37` |
| [`SignInFlow`](lib/model_access/generated_models.py.md#interface-SignInFlow) | class | ×1 | ×3 |  | `src/lib/model_access/generated_models.py:134-142` |
| [`Snapshot`](lib/content/architecture_workspace.py.md#interface-Snapshot) | class | ×1 | ×1 | Workspace contents plus the revisions a commit must still match. | `src/lib/content/architecture_workspace.py:61-69` |
| [`StandInScope`](lib/previews/preview_plans.py.md#interface-StandInScope) | class | ×1 | ×1 | What a stand-in shows and lets a preview change. | `src/lib/previews/preview_plans.py:94-121` |
| [`StatusLine`](lib/threads/thread_tool_status.py.md#interface-StatusLine) | class | ×1 | ×1 |  | `src/lib/threads/thread_tool_status.py:33-37` |
| [`StorageConflictError`](lib/storage/data_store.py.md#interface-StorageConflictError) | class | ×1 | ×1 | A file changed after the caller read the revision it is trying to save. | `src/lib/storage/data_store.py:21-22` |
| [`StoreItemDetail`](lib/model_access/generated_models.py.md#interface-StoreItemDetail) | class | ×1 | ×3 |  | `src/lib/model_access/generated_models.py:171-185` |
| [`StoreItemPage`](lib/model_access/generated_models.py.md#interface-StoreItemPage) | class | ×1 | ×1 |  | `src/lib/model_access/generated_models.py:188-191` |
| [`SubagentReport`](lib/model_access/generated_models.py.md#interface-SubagentReport) | class | ×1 | ×1 |  | `src/lib/model_access/generated_models.py:75-76` |
| [`SubagentRow`](lib/model_access/generated_models.py.md#interface-SubagentRow) | class | ×1 | ×1 | A subagent a thread started; a completed one has a report. | `src/lib/model_access/generated_models.py:63-72` |
| [`THUMBNAIL_MIME`](lib/model_access/completions.py.md#interface-THUMBNAIL_MIME) | constant | ×1 | ×1 |  | `src/lib/model_access/completions.py:172` |
| [`TITLE_MAX_LENGTH`](lib/threads/scheduled_tasks.py.md#interface-TITLE_MAX_LENGTH) | constant | ×1 | ×2 |  | `src/lib/threads/scheduled_tasks.py:32` |
| [`TaskDiffBase`](lib/factory_client/generated_models.py.md#interface-TaskDiffBase) | class | ×1 | ×1 |  | `src/lib/factory_client/generated_models.py:255-257` |
| [`TaskLocation`](lib/factory_client/generated_models.py.md#interface-TaskLocation) | class | ×1 | ×2 | Where a task's code is, of the answer of `tasks.get`. | `src/lib/factory_client/generated_models.py:242-252` |
| [`TaskNotFound`](lib/threads/scheduled_tasks.py.md#interface-TaskNotFound) | class | ×1 | ×1 | The user has no such task. | `src/lib/threads/scheduled_tasks.py:53-54` |
| [`TaskRefused`](lib/threads/scheduled_tasks.py.md#interface-TaskRefused) | class | ×1 | ×1 | The task cannot be as asked; the message says why. | `src/lib/threads/scheduled_tasks.py:49-50` |
| [`TaskRun`](lib/threads/scheduled_tasks.py.md#interface-TaskRun) | class | ×1 | ×1 | `thread_id` is None until the run reached a thread. | `src/lib/threads/scheduled_tasks.py:85-94` |
| [`TaskRunning`](lib/threads/scheduled_tasks.py.md#interface-TaskRunning) | class | ×1 | ×1 | The task's last run has not ended yet. | `src/lib/threads/scheduled_tasks.py:57-58` |
| [`ThreadConfig`](lib/threads/thread_configs.py.md#interface-ThreadConfig) | class | ×1 | ×3 | A thread's role (file `roles/&lt;role>.role.md`), its agent and its deviations. | `src/lib/threads/thread_configs.py:90-93` |
| [`ThreadConfigs`](lib/threads/thread_configs.py.md#interface-ThreadConfigs) | class | ×1 | ×3 | The configuration record of every thread; callers check ownership. | `src/lib/threads/thread_configs.py:96-163` |
| [`ThreadWorkspace`](lib/threads/thread_workspaces.py.md#interface-ThreadWorkspace) | class | ×1 | ×5 | A thread's factory workspace: its branch, its folder (None once released) and its state. | `src/lib/threads/thread_workspaces.py:185-207` |
| [`ToolOptions`](lib/assistant/chat_tools.py.md#interface-ToolOptions) | class | ×1 | ×2 |  | `src/lib/assistant/chat_tools.py:67-69` |
| [`Topics`](lib/factory_client/factory_changes.py.md#interface-Topics) | unknown | ×1 | ×1 |  | `src/lib/factory_client/factory_changes.py` |
| [`UnknownDecision`](lib/threads/session_log.py.md#interface-UnknownDecision) | class | ×1 | ×1 | A report settles codes the thread has no decision for. | `src/lib/threads/session_log.py:123-124` |
| [`UnsupportedPath`](lib/content/workbench.py.md#interface-UnsupportedPath) | class | ×1 | ×2 | The workbench does not work on what the path names. The message is fit for the user. | `src/lib/content/workbench.py:27-28` |
| [`UpstreamClient`](lib/foundation/upstream.py.md#interface-UpstreamClient) | class | ×1 | ×1 | One upstream service: its URL (from *env*, else *default*), its *label* in errors and its default timeout. | `src/lib/foundation/upstream.py:112-178` |
| [`UsageReset`](lib/model_access/provider_usage.py.md#interface-UsageReset) | class | ×1 | ×1 |  | `src/lib/model_access/provider_usage.py:39-43` |
| [`UsageUnavailable`](lib/model_access/provider_usage.py.md#interface-UsageUnavailable) | class | ×1 | ×2 | The quota could not be read. | `src/lib/model_access/provider_usage.py:86-87` |
| [`UserSettings`](lib/storage/user_settings.py.md#interface-UserSettings) | class | ×1 | ×5 | Every per-user setting; None means unset, the frontend's default applies. | `src/lib/storage/user_settings.py:67-84` |
| [`View`](lib/content/share_links.py.md#interface-View) | constant | ×1 | ×1 |  | `src/lib/content/share_links.py:30` |
| [`WorkspacePreview`](lib/previews/workspace_preview.py.md#interface-WorkspacePreview) | class | ×1 | ×4 | A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`). | `src/lib/previews/workspace_preview.py:66-77` |
| [`WorkspaceTargets`](lib/factory_client/generated_models.py.md#interface-WorkspaceTargets) | re-export | ×1 | ×1 | from src/lib/factory_client/generated_models.py | `src/lib/factory_client/factory_workspaces.py:36` |
| [`WorkspaceTargets`](lib/factory_client/generated_models.py.md#interface-WorkspaceTargets) | class | ×1 | ×1 | The branches a workspace can fork from and land on; `current` is the one it takes when none is named. | `src/lib/factory_client/generated_models.py:16-22` |
| [`action`](../perf/recorder.py.md#interface-action) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:18` |
| [`address`](lib/foundation/addresses.py.md#interface-address) | function | ×1 | ×1 | The address of *entry* in one of `ADDRESS_SECTIONS`; an unknown name raises `KeyError`. | `src/lib/foundation/addresses.py:33-35` |
| [`all_mounted_folders`](lib/host_files/file_roots_repository.py.md#interface-all_mounted_folders) | function | ×1 | ×1 | The mounted folders of every user as registered, some with `~` for the home directory. | `src/lib/host_files/file_roots_repository.py:14-18` |
| [`annotation_canvas`](lib/content/references.py.md#interface-annotation_canvas) | function | ×1 | ×1 | Key of the annotation canvas of the PDF with *sha256*, created on first use. It stays while the file *host* has that… | `src/lib/content/references.py:146-160` |
| [`architecture_prefix`](lib/storage/storage_namespace.py.md#interface-architecture_prefix) | function | ×1 | ×1 | A project's LikeC4 workspace: `.c4` sources and the saved layouts in `.likec4/`. | `src/lib/storage/storage_namespace.py:83-85` |
| [`attach_host_file`](lib/content/attachments.py.md#interface-attach_host_file) | function | ×1 | ×1 | A mounted *file* as a live reference: a PDF with its markdown if extracted, anything else with its text if UTF-8. | `src/lib/content/attachments.py:99-106` |
| [`attach_library_pdf`](lib/content/attachments.py.md#interface-attach_library_pdf) | function | ×1 | ×1 | The library PDF at *path* (`PDFs/&lt;name>`, as older chats name it). Raises `StorageNotFoundError` when it is gone. | `src/lib/content/attachments.py:116-125` |
| [`attach_project_pdf`](lib/content/attachments.py.md#interface-attach_project_pdf) | function | ×1 | ×1 | The project PDF *key*, whose bytes are *content*, as a live reference with its markdown if extracted. | `src/lib/content/attachments.py:109-113` |
| [`build_tree`](lib/host_files/file_walk.py.md#interface-build_tree) | function | ×1 | ×1 | Nodes of the folders and files below *directory*, folders first. Folders without listed files are left out. | `src/lib/host_files/file_walk.py:173-193` |
| [`bun_program`](lib/previews/preview_plans.py.md#interface-bun_program) | function | ×1 | ×1 | The bun program itself on *path*: a version manager's shim needs a PATH the stand-in does not give. | `src/lib/previews/preview_plans.py:226-231` |
| [`called_skill`](lib/assistant/chat_skills.py.md#interface-called_skill) | function | ×1 | ×1 | The skill the typed text of *message* opens with and what it asks of it, attached files included. None when it calls… | `src/lib/assistant/chat_skills.py:44-53` |
| [`cancel_jobs`](lib/foundation/heavy_jobs.py.md#interface-cancel_jobs) | function | ×1 | ×1 | Stop every running job and refuse new ones until `reset_cancel`. | `src/lib/foundation/heavy_jobs.py:54-59` |
| [`canvas_key`](lib/threads/workbench_chats.py.md#interface-canvas_key) | function | ×1 | ×1 | *path* as the key of a stored canvas, None when it is none. | `src/lib/threads/workbench_chats.py:169-175` |
| [`close_postgres_pool`](lib/storage/postgres_pool.py.md#interface-close_postgres_pool) | function | ×1 | ×1 |  | `src/lib/storage/postgres_pool.py:121-125` |
| [`data_dir`](../perf/recorder.py.md#interface-data_dir) | re-export | ×1 | ×2 | from perf/recorder.py | `src/lib/foundation/perf.py:20` |
| [`decision_changes`](lib/threads/decisions.py.md#interface-decision_changes) | function | ×1 | ×1 | One item per change of the decided list from now on, on any backend worker. | `src/lib/threads/decisions.py:116-118` |
| [`document_meta`](lib/content/document_library.py.md#interface-document_meta) | function | ×1 | ×2 | Path, name and MIME type of the document at the storage key or absolute *path*. | `src/lib/content/document_library.py:10-13` |
| [`factory_actions`](lib/factory_client/factory_cli.py.md#interface-factory_actions) | function | ×1 | ×1 | Each action by name: its summary, the JSON schema of its params and whether it changes anything. | `src/lib/factory_client/factory_cli.py:95-100` |
| [`factory_home`](lib/factory_client/factory_changes.py.md#interface-factory_home) | function | ×1 | ×2 | The factory's state folder in Pi's agent folder. | `src/lib/factory_client/factory_changes.py:110-112` |
| [`fetch_reference`](lib/threads/thread_secrets.py.md#interface-fetch_reference) | function | ×1 | ×1 | The value behind `bw://&lt;item>/&lt;field>` or `op://&lt;vault>/&lt;item>/&lt;field>`, fetched from its password manager now. | `src/lib/threads/thread_secrets.py:275-281` |
| [`find_grant`](lib/content/share_links.py.md#interface-find_grant) | function | ×1 | ×2 | What a live secret grants, None for an unknown, rotated or revoked one. | `src/lib/content/share_links.py:134-147` |
| [`finding_answers`](lib/threads/workspace_reviews.py.md#interface-finding_answers) | function | ×1 | ×1 | The agent's answers to the round's findings by their ids; empty until it reported. | `src/lib/threads/workspace_reviews.py:302-319` |
| [`folders_shown`](lib/host_files/file_roots.py.md#interface-folders_shown) | function | ×1 | ×1 | The folders a tree lists: *expanded* ones and the folders directly in them, all in *whole* ones, and the way to both. | `src/lib/host_files/file_roots.py:55-66` |
| [`forget_report`](lib/model_access/provider_usage.py.md#interface-forget_report) | function | ×1 | ×1 | Stop answering the last good report of *provider*, whose quota has changed since. | `src/lib/model_access/provider_usage.py:233-236` |
| [`get_preview`](lib/previews/factory_preview.py.md#interface-get_preview) | function | ×1 | ×1 | The preview of *task_id*, None when none was started or it was stopped. | `src/lib/previews/factory_preview.py:146-153` |
| [`head_cursor`](lib/storage/changes.py.md#interface-head_cursor) | function | ×1 | ×1 | The user's highest sequence number, 0 before their first change. | `src/lib/storage/changes.py:91-94` |
| [`holds_root_document`](lib/host_files/latex.py.md#interface-holds_root_document) | function | ×1 | ×1 |  | `src/lib/host_files/latex.py:394-395` |
| [`image_thumbnail`](lib/model_access/completions.py.md#interface-image_thumbnail) | function | ×1 | ×1 | *content* as a small WebP, None when it is no image Pillow reads or is smaller as it is. | `src/lib/model_access/completions.py:177-186` |
| [`install_stand_in`](lib/previews/preview_plans.py.md#interface-install_stand_in) | function | ×1 | ×1 | Put a stand-in before the factory's CLI *command* that shows and lets change only what *scope* allows. | `src/lib/previews/preview_plans.py:234-267` |
| [`kind_of`](lib/content/workbench.py.md#interface-kind_of) | function | ×1 | ×1 | The kind of *path* by its suffix, None for a file the workbench does not edit. | `src/lib/content/workbench.py:31-33` |
| [`latest_changes`](lib/storage/changes.py.md#interface-latest_changes) | function | ×1 | ×1 | The user's latest change per resource after the sequence number *since*, oldest first, keyed by `EVENT_KEYS`. | `src/lib/storage/changes.py:72-88` |
| [`library_pdf`](lib/storage/storage_namespace.py.md#interface-library_pdf) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:63-64` |
| [`list_directories`](lib/host_files/host_access.py.md#interface-list_directories) | function | ×1 | ×1 | The resolved *path* anywhere on the host, `~` expanded, and the names of its subdirectories, hidden ones included. | `src/lib/host_files/host_access.py:93-100` |
| [`listen`](lib/storage/postgres_pool.py.md#interface-listen) | function | ×1 | ×1 | The payloads sent to *channel* of the pool's database from now on, over a connection outside the pool. | `src/lib/storage/postgres_pool.py:129-137` |
| [`main_checkout`](lib/foundation/git.py.md#interface-main_checkout) | function | ×1 | ×3 | The clone whose worktree holds *directory*, the same for every worktree of a repository; None outside a work tree. | `src/lib/foundation/git.py:121-132` |
| [`may_move_project_folders`](lib/content/project_store.py.md#interface-may_move_project_folders) | function | ×1 | ×1 | Whether a rename by *user_id* of project *slug* may take the host's folders of that name along. | `src/lib/content/project_store.py:85-88` |
| [`mime_for`](lib/foundation/mime.py.md#interface-mime_for) | function | ×1 | ×3 | The MIME type *path*'s suffix stands for, plain text for an unknown one. | `src/lib/foundation/mime.py:9-18` |
| [`new_folder`](lib/content/workbench.py.md#interface-new_folder) | function | ×1 | ×2 | Create *folder* with its missing parents. When the block raises, what was created goes again with everything inside. | `src/lib/content/workbench.py:54-63` |
| [`normalize_canvas_key`](lib/content/canvas_store.py.md#interface-normalize_canvas_key) | function | ×1 | ×1 | The canonical form of *canvas_key*; raises `CanvasNotFound` for a key that cannot name a canvas. | `src/lib/content/canvas_store.py:92-100` |
| [`offered_tools`](lib/assistant/chat_tools.py.md#interface-offered_tools) | function | ×1 | ×1 | Every tool a chat may call, fewer without host access. | `src/lib/assistant/chat_tools.py:95-101` |
| [`owned_environment`](lib/foundation/process_owner.py.md#interface-owned_environment) | function | ×1 | ×1 | *environment* for a child of this process, marked so that `stop_owned` and `reap_orphans` find it and its descendants. | `src/lib/foundation/process_owner.py:92-94` |
| [`prepare_search`](lib/host_files/file_search.py.md#interface-prepare_search) | function | ×1 | ×1 | List the files now, so that the first search need not wait for it. | `src/lib/host_files/file_search.py:67-69` |
| [`project_folder`](lib/host_files/project_folder.py.md#interface-project_folder) | function | ×1 | ×1 |  | `src/lib/host_files/project_folder.py:22-25` |
| [`project_states`](lib/content/project_store.py.md#interface-project_states) | function | ×1 | ×1 | `(slug, state)` of the projects in *slugs*, across all users but *except_user*. | `src/lib/content/project_store.py:74-82` |
| [`provider_usage`](lib/model_access/provider_usage.py.md#interface-provider_usage) | function | ×1 | ×1 | Usage per provider with a login; *refresh* reads it anew instead of up to a minute old. | `src/lib/model_access/provider_usage.py:239-279` |
| [`providers_for_ui`](lib/model_access/model_provider_store.py.md#interface-providers_for_ui) | function | ×1 | ×1 | *providers* plus OpenAI when `OPENAI_API_KEY` is set, and in a preview the factory's models. | `src/lib/model_access/model_provider_store.py:32-37` |
| [`read_text`](lib/storage/data_store.py.md#interface-read_text) | function | ×1 | ×1 |  | `src/lib/storage/data_store.py:120-122` |
| [`read_text_or_none`](lib/content/attachments.py.md#interface-read_text_or_none) | function | ×1 | ×1 | None when *path* is not UTF-8. | `src/lib/content/attachments.py:61-66` |
| [`receive`](lib/machine_sync/settings_sync.py.md#interface-receive) | function | ×1 | ×1 | Take over what another host has newer, return what this one has newer. | `src/lib/machine_sync/settings_sync.py:274-280` |
| [`redeem_reset`](lib/model_access/provider_usage.py.md#interface-redeem_reset) | function | ×1 | ×1 | Spend one banked reset of the Claude login Pi uses; returns Anthropic's result (`reset`, `cooldown`, ...). | `src/lib/model_access/provider_usage.py:178-198` |
| [`remove_fed_data`](lib/previews/preview_plans.py.md#interface-remove_fed_data) | function | ×1 | ×1 | Remove all a feeding wrote. | `src/lib/previews/preview_plans.py:176-184` |
| [`render_theme_css`](lib/host_files/os_theme.py.md#interface-render_theme_css) | function | ×1 | ×1 | CSS that overrides the app's own color variables, None when there is no usable palette file. | `src/lib/host_files/os_theme.py:12-24` |
| [`repository_top`](lib/foundation/git.py.md#interface-repository_top) | function | ×1 | ×1 | The top of the work tree that holds *directory*, None outside one. | `src/lib/foundation/git.py:178-183` |
| [`request_runner`](lib/machine_sync/machines.py.md#interface-request_runner) | function | ×1 | ×1 | Reserve a place on the best machine for *request*. Raises `NoRunner`. | `src/lib/machine_sync/machines.py:235-269` |
| [`require_diffable`](lib/factory_client/factory_task_code.py.md#interface-require_diffable) | function | ×1 | ×1 | Raise `TaskCodeUnavailable` unless the task is merged, or has a target and a branch with a commit. | `src/lib/factory_client/factory_task_code.py:120-132` |
| [`require_kind`](lib/content/workbench.py.md#interface-require_kind) | function | ×1 | ×1 |  | `src/lib/content/workbench.py:36-40` |
| [`require_project`](lib/content/architecture_service.py.md#interface-require_project) | function | ×1 | ×3 |  | `src/lib/content/architecture_service.py:33-37` |
| [`reset_cancel`](lib/foundation/heavy_jobs.py.md#interface-reset_cancel) | function | ×1 | ×1 |  | `src/lib/foundation/heavy_jobs.py:62-63` |
| [`resolve_chat_image_paths`](lib/assistant/image_paths.py.md#interface-resolve_chat_image_paths) | function | ×1 | ×1 | The uploads *images* name, each once. Missing ones and names of anything but a chat upload are skipped. | `src/lib/assistant/image_paths.py:52-69` |
| [`restore_library_image`](lib/content/attachment_materialize.py.md#interface-restore_library_image) | function | ×1 | ×1 | Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy. | `src/lib/content/attachment_materialize.py:117-131` |
| [`search_files`](lib/host_files/file_search.py.md#interface-search_files) | function | ×1 | ×1 | The *limit* best matches of *query* as ``{path, name}``, best first. Within *folder* only its files, by their path in… | `src/lib/host_files/file_search.py:89-105` |
| [`seed_prompts`](lib/model_access/prompt_store.py.md#interface-seed_prompts) | function | ×1 | ×1 | Store the shipped prompts unless there is a collection already, even an emptied one. | `src/lib/model_access/prompt_store.py:50-62` |
| [`split_source_path`](lib/content/architecture_workspace.py.md#interface-split_source_path) | function | ×1 | ×1 | The project and workspace-relative path in `graph/&lt;slug>/&lt;relative>.c4`, None for any other path. | `src/lib/content/architecture_workspace.py:53-57` |
| [`start_preview`](lib/previews/factory_preview.py.md#interface-start_preview) | function | ×1 | ×1 | Start the preview of *task* in a fresh export of its code and answer `starting` at once. | `src/lib/previews/factory_preview.py:48-64` |
| [`start_recording`](../perf/recorder.py.md#interface-start_recording) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:25` |
| [`stop_preview`](lib/previews/preview_runtime.py.md#interface-stop_preview) | function | ×1 | ×1 | End the preview under state key *key* and remove its database and directory. Nothing to stop is fine. | `src/lib/previews/preview_runtime.py:396-413` |
| [`stop_recording`](../perf/recorder.py.md#interface-stop_recording) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:26` |
| [`stored_findings`](lib/threads/workspace_reviews.py.md#interface-stored_findings) | function | ×1 | ×1 | The round's findings, also those of an older round, stored as lines. | `src/lib/threads/workspace_reviews.py:288-295` |
| [`stream_chat_with_tools`](lib/assistant/chat_tools.py.md#interface-stream_chat_with_tools) | function | ×1 | ×1 | Stream the events of a turn that may call the *enabled* tools. | `src/lib/assistant/chat_tools.py:227-241` |
| [`sync_library_pdf`](lib/content/attachment_materialize.py.md#interface-sync_library_pdf) | function | ×1 | ×1 | `replace_library_pdf`, skipped when the library copy already equals *content*. Returns the SHA-256 of *content*. | `src/lib/content/attachment_materialize.py:51-57` |
| [`tally`](../perf/recorder.py.md#interface-tally) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:27` |
| [`task_folder`](lib/factory_client/factory_task_code.py.md#interface-task_folder) | function | ×1 | ×1 | The folder that holds the task's code now: its worktree, or the repository's checkout once it merged. | `src/lib/factory_client/factory_task_code.py:91-98` |
| [`text_over`](lib/foundation/text_merge.py.md#interface-text_over) | function | ×1 | ×1 | The text to store when *content*, made from *base*, is written to the file *name* that holds *stored*. | `src/lib/foundation/text_merge.py:26-36` |
| [`thread_changes`](lib/threads/thread_owners.py.md#interface-thread_changes) | function | ×1 | ×1 | Yields the ids given to `announce_change` from now on, of every user and by any worker. | `src/lib/threads/thread_owners.py:84-87` |
| [`walk_files`](lib/host_files/file_walk.py.md#interface-walk_files) | function | ×1 | ×1 | Yield the listed files at any depth below *base*. | `src/lib/host_files/file_walk.py:148-155` |
| [`with_packed_points`](lib/content/canvas_store.py.md#interface-with_packed_points) | function | ×1 | ×1 | A smaller copy of *document* whose strokes hold `packedPoints` in place of `points`. | `src/lib/content/canvas_store.py:372-383` |

**`FileRoots`** · `src/lib/host_files/file_roots.py:69-296` · class · ×16 files · ×75 uses

```python
class FileRoots
```

**`get_postgres_pool`** · `src/lib/storage/postgres_pool.py:105-118` · function · ×14 files · ×59 uses

```python
def get_postgres_pool() -> ConnectionPool
```

**`ProjectStore`** · `src/lib/content/project_store.py:91-451` · class · ×9 files · ×33 uses

```python
class ProjectStore
```

Reads and changes one user's projects. A change made while another device writes is applied to what that device stored.

**`UpstreamUnavailable`** · `src/lib/foundation/upstream.py:23-24` · class · ×9 files · ×9 uses

```python
class UpstreamUnavailable(Exception)
```

The upstream service does not answer.

**`AssetStore`** · `src/lib/storage/asset_store.py:45-173` · class · ×8 files · ×27 uses

```python
class AssetStore
```

One user's binary assets.

**`ThreadOwners`** · `src/lib/threads/thread_owners.py:115-245` · class · ×8 files · ×13 uses

```python
class ThreadOwners
```

The threads one user owns.

**`DataStore`** · `src/lib/storage/data_store.py:70-117` · class · ×6 files · ×29 uses

```python
class DataStore(ByteStore, Protocol)
```

One user's files by key.

- A stale `expected` revision raises StorageConflictError, as does `ABSENT` for a key that is taken
- Every write replaces the file's meta, or clears it when none is given

**`InvalidStorageKey`** · `src/lib/storage/data_store.py:33-34` · class · ×6 files · ×7 uses

```python
class InvalidStorageKey(ValueError)
```

The key is empty, absolute or leaves the storage root.

**`StorageNotFoundError`** · `src/lib/storage/data_store.py:29-30` · class · ×6 files · ×11 uses

```python
class StorageNotFoundError(StorageError, FileNotFoundError)
```

No file is stored under the key.

**`ThreadNotOwned`** · `src/lib/threads/thread_owners.py:64-65` · class · ×6 files · ×15 uses

```python
class ThreadNotOwned(LookupError)
```

The user does not own the thread, or no such thread is registered.

**`UpstreamRequestFailed`** · `src/lib/foundation/upstream.py:31-36` · class · ×6 files · ×7 uses

```python
class UpstreamRequestFailed(Exception)
```

The upstream service refused the request, `status` and `message` are its own.

**`ContractModel`** · `src/lib/foundation/upstream.py:51-54` · class · ×5 files · ×71 uses

```python
class ContractModel(BaseModel)
```

A frozen model in camelCase that is written in camelCase: it reads both names and ignores unknown fields.

**`DiskFiles`** · `src/lib/host_files/disk_files.py:44-86` · class · ×5 files · ×11 uses

```python
class DiskFiles
```

**`GitError`** · `src/lib/foundation/git.py:62-63` · class · ×5 files · ×6 uses

```python
class GitError(RuntimeError)
```

A git command failed, with git's own message (or the timeout/OS error).

**`ArchitectureStore`** · `src/lib/content/architecture_workspace.py:154-241` · class · ×4 files · ×11 uses

```python
class ArchitectureStore
```

The architecture workspace at one location of *files*.

**`ModelProviderStore`** · `src/lib/model_access/model_provider_store.py:135-191` · class · ×4 files · ×7 uses

```python
class ModelProviderStore
```

**`ThreadImports`** · `src/lib/threads/thread_imports.py:60-93` · class · ×4 files · ×5 uses

```python
class ThreadImports
```

The imports of every user; callers check ownership.

**`UpstreamContractError`** · `src/lib/foundation/upstream.py:27-28` · class · ×4 files · ×6 uses

```python
class UpstreamContractError(Exception)
```

The upstream service answered in an unknown shape.

**`UserScope`** · `src/lib/storage/changes.py:28-69` · class · ×4 files · ×22 uses

```python
class UserScope
```

The user, and the device they act from, that database access is limited to.

**`is_foreign_thread`** · `src/lib/threads/own_threads.py:14-25` · function · ×4 files · ×5 uses

```python
def is_foreign_thread(thread_id: str) -> bool
```

Whether this backend is a preview that did not create the thread; also when it cannot tell.

**`validate_key`** · `src/lib/storage/data_store.py:154-170` · function · ×4 files · ×4 uses

```python
def validate_key(key: str, *, allow_empty: bool = False) -> str
```

*key* in its normal form, InvalidStorageKey when it is empty, absolute or leaves the storage root.

**`ArchitectureError`** · `src/lib/content/architecture_workspace.py:45-46` · class · ×3 files · ×3 uses

```python
class ArchitectureError(ValueError)
```

A request the workspace cannot honour.

**`CanvasMutationStore`** · `src/lib/content/canvas_store.py:267-351` · class · ×3 files · ×9 uses

```python
class CanvasMutationStore
```

One user's canvases.

**`ChatCleanup`** · `src/lib/assistant/chat_cleanup.py:13-31` · class · ×3 files · ×6 uses

```python
class ChatCleanup
```

**`ChatStore`** · `src/lib/content/chat_store.py:83-566` · class · ×3 files · ×16 uses

```python
class ChatStore
```

The chats of one user, addressed by their file name below the chat root.

**`FactoryCallError`** · `src/lib/factory_client/factory_cli.py:28-38` · class · ×3 files · ×4 uses

```python
class FactoryCallError(RuntimeError)
```

The factory refused an action or gave no answer.

`detail` is the core's hint, if any: `{"force": true}` when the parameter `force` would allow a refused removal.

**`FactoryCliMissing`** · `src/lib/factory_client/factory_cli.py:24-25` · class · ×3 files · ×5 uses

```python
class FactoryCliMissing(RuntimeError)
```

No factory CLI could be started.

**`PluginNotFound`** · `src/lib/host_programs/plugins.py:48-49` · class · ×3 files · ×4 uses

```python
class PluginNotFound(LookupError)
```

No such plugin, or it has no page.

**`PreviewError`** · `src/lib/previews/preview_runtime.py:75-76` · class · ×3 files · ×3 uses

```python
class PreviewError(RuntimeError)
```

A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why.

**`References`** · `src/lib/content/references.py:272-463` · class · ×3 files · ×6 uses

```python
class References
```

One user's references, and the release of derived data nothing uses any more.

**`Relocate`** · `src/lib/content/document_service.py:44` · constant · ×3 files · ×5 uses

```python
Relocate
```

**`TextMergeConflict`** · `src/lib/foundation/text_merge.py:22-23` · class · ×3 files · ×3 uses

```python
class TextMergeConflict(Exception)
```

Both sides changed the same lines, or a file that is never merged.

**`TextMergeError`** · `src/lib/foundation/text_merge.py:18-19` · class · ×3 files · ×3 uses

```python
class TextMergeError(RuntimeError)
```

`git` is missing or `git merge-file` failed.

**`ThreadSecrets`** · `src/lib/threads/thread_secrets.py:89-255` · class · ×3 files · ×5 uses

```python
class ThreadSecrets
```

The secret requests of every thread; whether the user owns the thread is for the caller to check.

**`WorkspaceEnded`** · `src/lib/threads/thread_workspaces.py:83-84` · class · ×3 files · ×11 uses

```python
class WorkspaceEnded(Exception)
```

No turn or `!` command can start in the thread now; the message says why.

**`record`** · `src/lib/foundation/perf.py:24` · re-export · ×3 files · ×5 uses

Defined in [`perf/recorder.py`](../perf/recorder.py.md#interface-record)

**`stop_owned`** · `src/lib/foundation/process_owner.py:153-156` · function · ×3 files · ×3 uses

```python
def stop_owned() -> list[int]
```

SIGKILL what still runs of this process's marked children and their descendants, return their pids.

**`AccountRefused`** · `src/lib/machine_sync/claude_accounts.py:101-102` · class · ×2 files · ×2 uses

```python
class AccountRefused(Exception)
```

The change is not possible with the logins as they are; the text says why.

**`ArchitectureNotFound`** · `src/lib/content/architecture_workspace.py:49-50` · class · ×2 files · ×2 uses

```python
class ArchitectureNotFound(ArchitectureError, FileNotFoundError)
```

The project has no architecture workspace yet.

**`Asset`** · `src/lib/storage/asset_store.py:34-42` · class · ×2 files · ×3 uses

```python
class Asset
```

**`AttachResult`** · `src/lib/content/attachments.py:40-50` · class · ×2 files · ×6 uses

```python
class AttachResult(BaseModel)
```

**`CanvasBatch`** · `src/lib/content/canvas_store.py:79-89` · class · ×2 files · ×5 uses

```python
class CanvasBatch
```

**`DiffStart`** · `src/lib/factory_client/factory_task_code.py` · unknown · ×2 files · ×3 uses

**`DocumentNameConflict`** · `src/lib/content/document_service.py:51-52` · class · ×2 files · ×2 uses

```python
class DocumentNameConflict(Exception)
```

Another document already has the destination name.

**`DocumentNotFound`** · `src/lib/content/document_service.py:47-48` · class · ×2 files · ×3 uses

```python
class DocumentNotFound(Exception)
```

The document is unknown, outside the scope it was named in, or not stored.

**`FactoryTaskRef`** · `src/lib/factory_client/factory_task_code.py:29-36` · class · ×2 files · ×4 uses

```python
class FactoryTaskRef
```

What locates a task's code.

**`FollowUpPending`** · `src/lib/threads/workspace_follow_up_store.py:42-46` · class · ×2 files · ×4 uses

```python
class FollowUpPending(Exception)
```

The workspace has a pending follow-up: no review or landing starts until it is done.

**`KernelRef`** · `src/lib/host_programs/jupyter.py:127-129` · class · ×2 files · ×4 uses

```python
class KernelRef(BaseModel)
```

**`KernelSpecList`** · `src/lib/host_programs/jupyter.py:122-124` · class · ×2 files · ×4 uses

```python
class KernelSpecList(BaseModel)
```

**`LoginsUnreadable`** · `src/lib/machine_sync/login_sync.py:115-116` · class · ×2 files · ×2 uses

```python
class LoginsUnreadable(Exception)
```

`auth.json` holds no JSON object right now.

**`MachinesFileInvalid`** · `src/lib/machine_sync/machines.py:80-81` · class · ×2 files · ×4 uses

```python
class MachinesFileInvalid(Exception)
```

**`NOTE`** · `src/lib/storage/storage_namespace.py:11` · constant · ×2 files · ×2 uses

```python
NOTE
```

**`NoThreadWorkspace`** · `src/lib/threads/thread_workspaces.py:79-80` · class · ×2 files · ×6 uses

```python
class NoThreadWorkspace(Exception)
```

The thread works in no workspace.

**`NoticeLevel`** · `src/lib/threads/thread_tool_status.py:29` · constant · ×2 files · ×2 uses

```python
NoticeLevel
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

**`PostgresDataStore`** · `src/lib/storage/postgres_data_store.py:28-336` · class · ×2 files · ×3 uses

```python
class PostgresDataStore
```

One user's files. Every write and delete is logged for the user's devices.

**`PostgresFileRootRepository`** · `src/lib/host_files/file_roots_repository.py:40-90` · class · ×2 files · ×2 uses

```python
class PostgresFileRootRepository
```

**`PostgresProjectRenamer`** · `src/lib/content/project_rename.py:235-314` · class · ×2 files · ×3 uses

```python
class PostgresProjectRenamer
```

Renames projects of one user.

**`PromptStore`** · `src/lib/model_access/prompt_store.py:69-174` · class · ×2 files · ×3 uses

```python
class PromptStore
```

**`SandboxFiles`** · `src/lib/assistant/sandbox_files.py:22-65` · class · ×2 files · ×4 uses

```python
class SandboxFiles
```

**`SandboxRunner`** · `src/lib/assistant/agent_sandbox_adapter.py:19-20` · class · ×2 files · ×3 uses

```python
class SandboxRunner(Protocol)
```

**`ScheduledTask`** · `src/lib/threads/scheduled_tasks.py:97-104` · class · ×2 files · ×8 uses

```python
class ScheduledTask(TaskDefinition)
```

`next_run_at` is None while the task is paused and once a single run is over.

**`ScheduledTasks`** · `src/lib/threads/scheduled_tasks.py:233-366` · class · ×2 files · ×5 uses

```python
class ScheduledTasks
```

**`SecretReferenceRefused`** · `src/lib/threads/thread_secrets.py:53-54` · class · ×2 files · ×7 uses

```python
class SecretReferenceRefused(ValueError)
```

A reference that cannot be used: malformed, of another scheme, or not resolvable now.

**`SecretRequestNotFound`** · `src/lib/threads/thread_secrets.py:45-46` · class · ×2 files · ×4 uses

```python
class SecretRequestNotFound(LookupError)
```

The thread has no such request, or it is not in the state the operation needs.

**`SessionLogs`** · `src/lib/threads/session_log.py:198-350` · class · ×2 files · ×4 uses

```python
class SessionLogs
```

The logs of every thread; whether the user owns a thread is for the caller to check.

**`SessionTopic`** · `src/lib/threads/session_log.py:101-108` · class · ×2 files · ×2 uses

```python
class SessionTopic
```

What the session did on one subject, in the few lines its agent keeps of it.

**`ShareLinks`** · `src/lib/content/share_links.py:94-131` · class · ×2 files · ×5 uses

```python
class ShareLinks
```

The owner's side: create, inspect and revoke the links of their own resources.

**`TaskCodeUnavailable`** · `src/lib/factory_client/factory_task_code.py:39-40` · class · ×2 files · ×3 uses

```python
class TaskCodeUnavailable(LookupError)
```

The task's code or its base cannot be found any more (or yet).

**`TaskDefinition`** · `src/lib/threads/scheduled_tasks.py:74-82` · class · ×2 files · ×5 uses

```python
class TaskDefinition(ContractModel)
```

Either `cwd`, the folder each run starts a new thread in (on `model`, None for the default one), or `thread_id`.

**`TaskDiff`** · `src/lib/factory_client/factory_task_code.py:63-71` · class · ×2 files · ×2 uses

```python
class TaskDiff(BaseModel)
```

*files* are all changed files, *omitted* those that `diff` leaves out to stay within its size limit.

**`ThreadToolStatus`** · `src/lib/threads/thread_tool_status.py:50-96` · class · ×2 files · ×5 uses

```python
class ThreadToolStatus
```

Status lines and notices of every thread; whether the user owns the thread is for the caller to check.

**`ThreadUiParts`** · `src/lib/threads/thread_ui_parts.py:62-169` · class · ×2 files · ×4 uses

```python
class ThreadUiParts
```

The parts of every thread; whether the user owns the thread is for the caller to check.

**`ToolNotice`** · `src/lib/threads/thread_tool_status.py:41-47` · class · ×2 files · ×2 uses

```python
class ToolNotice
```

**`UiPart`** · `src/lib/threads/thread_ui_parts.py:40-46` · class · ×2 files · ×2 uses

```python
class UiPart
```

**`UserSettingsStore`** · `src/lib/storage/user_settings.py:101-119` · class · ×2 files · ×4 uses

```python
class UserSettingsStore
```

**`WorkspaceBusy`** · `src/lib/threads/thread_workspaces.py:118-122` · class · ×2 files · ×4 uses

```python
class WorkspaceBusy(Exception)
```

The workspace's state allows no review or merge now; the message names the state.

**`database_url`** · `src/lib/storage/db_schema.py:48-55` · function · ×2 files · ×2 uses

```python
def database_url(explicit_url: str | None = None) -> str
```

*explicit_url*, else that of the environment. RuntimeError without either.

**`document_folder`** · `src/lib/content/workbench.py:48-50` · function · ×2 files · ×4 uses

```python
def document_folder(root: Path, kind: Kind, slug: str, stem: str) -> Path
```

The folder of document *stem* of project *slug*, ValueError when either cannot name a folder.

**`factory_call`** · `src/lib/factory_client/factory_cli.py:41-49` · function · ×2 files · ×3 uses

```python
async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> Any
```

The result of the factory's *action*, None when it answers nothing; *origin* is the Pi session it runs for.

**`forwardable_headers`** · `src/lib/foundation/upstream.py:79-82` · function · ×2 files · ×2 uses

```python
def forwardable_headers(headers: Iterable[tuple[str, str]], dropped: frozenset[str] = frozenset()) -> list[tuple[str, str]]
```

*headers* of a proxied message without the hop-by-hop fields and the lowercase names in *dropped*.

**`git_text`** · `src/lib/foundation/git.py:66-79` · function · ×2 files · ×4 uses

```python
def git_text(
    directory: Path,
    *args: str,
    timeout: float | None = DEFAULT_TIMEOUT_SECONDS,
    env: Mapping[str, str] | None = None,
    errors: str | None = None,
) -> str
```

What git prints in *directory*, *errors* as in `run_git`. Any failure raises GitError.

**`is_neovim_installed`** · `src/lib/host_programs/neovim_session.py:46-49` · function · ×2 files · ×2 uses

```python
def is_neovim_installed() -> bool
```

Whether `nvim` is on PATH and the user has a config for it.

**`is_project_document`** · `src/lib/content/references.py:136-138` · function · ×2 files · ×2 uses

```python
def is_project_document(key: str) -> bool
```

**`is_recording`** · `src/lib/foundation/perf.py:21` · re-export · ×2 files · ×2 uses

Defined in [`perf/recorder.py`](../perf/recorder.py.md#interface-is_recording)

**`kind_of`** · `src/lib/content/attachments.py:69-78` · function · ×2 files · ×5 uses

```python
def kind_of(name: str, mime: str = "") -> AttachmentKind
```

The kind of an attachment by its *mime* and suffix. An image is only known by its *mime*.

**`machine_settings`** · `src/lib/foundation/machine_settings.py:40-43` · function · ×2 files · ×2 uses

```python
def machine_settings() -> MachineSettings
```

Read the settings anew, waiting for a subprocess. Raises `MachineFileError` or `MachineSettingsUnavailable`.

**`reap_orphans`** · `src/lib/foundation/process_owner.py:159-161` · function · ×2 files · ×2 uses

```python
def reap_orphans() -> list[int]
```

SIGKILL this user's marked processes whose owner no longer runs, return their pids.

**`repeat`** · `src/lib/foundation/background.py:15-30` · function · ×2 files · ×3 uses

```python
async def repeat(
    run: Callable[[], Awaitable[object]], every_seconds: float, failure_message: str, retry_seconds: float | None = None
) -> None
```

Run now and *every_seconds* after each run's end, until cancelled.

A run that fails is logged with *failure_message*; the next one then comes after *retry_seconds*, if given.

**`resolve_user`** · `src/lib/storage/identity_store.py:16-47` · function · ×2 files · ×2 uses

```python
def resolve_user(pool: ConnectionPool, login: str, device_id: UUID | None) -> UUID
```

The user owning *login*, registered with *device_id* when new. Refreshes the device every `DEVICE_SEEN_INTERVAL`.

**`sync_pdf`** · `src/lib/content/attachments.py:81-87` · function · ×2 files · ×3 uses

```python
def sync_pdf(assets: AssetStore, name: str, content: bytes, on_markdown: OnMarkdown | None = None) -> str | None
```

Store a PDF in the library and return its markdown, or None and its extraction is queued.

*on_markdown* receives the markdown now or after the extraction.

**`task_diff`** · `src/lib/factory_client/factory_task_code.py:213-232` · function · ×2 files · ×2 uses

```python
def task_diff(task: FactoryTaskRef, factory_base: str | None = None) -> TaskDiff
```

The task's code against its base, lockfiles last; a diff over `MAX_PATCH_CHARS` leaves out whole files.

factory_base : str | None
    str -> the commit the factory diffs an unmerged task against; a merged task ignores it
    None -> where the task's branch left its target

**`under`** · `src/lib/content/document_service.py:63-65` · function · ×2 files · ×3 uses

```python
def under(key: str, prefix: str) -> bool
```

Whether *key* is *prefix* itself or lies below it.

**`upgrade`** · `src/lib/storage/db_schema.py:101-123` · function · ×2 files · ×2 uses

```python
def upgrade(url: str) -> list[str]
```

Apply all pending steps or none, return their names.

RuntimeError when an applied one was edited, or the database misses steps the base replaced.

**`write_atomically`** · `src/lib/foundation/atomic_write.py:15-32` · function · ×2 files · ×2 uses

```python
def write_atomically(path: Path, content: bytes, *, mode: int | None = None) -> None
```

Replace *path*, whose directory must exist, with *content*.

*mode* sets the permission bits exactly, regardless of the umask. Without it they are those of a plain `open`.

**`Access`** · `src/lib/content/share_links.py:29` · constant · ×1 files · ×3 uses

```python
Access
```

**`AccountUnknown`** · `src/lib/machine_sync/claude_accounts.py:97-98` · class · ×1 files · ×1 uses

```python
class AccountUnknown(Exception)
```

No parked login has this name.

**`Action`** · `src/lib/foundation/perf.py:12` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../perf/recorder.py.md#interface-Action)

**`AgentRef`** · `src/lib/threads/thread_configs.py:62-72` · class · ×1 files · ×2 uses

```python
class AgentRef(BaseModel)
```

An agent in one version; None stands for whatever version is current.

**`AgentSandboxRunnerAdapter`** · `src/lib/assistant/agent_sandbox_adapter.py:23-37` · class · ×1 files · ×1 uses

```python
class AgentSandboxRunnerAdapter
```

Runs scripts side by side, those beyond `_MAX_PARALLEL_SCRIPTS` once an earlier one ends.

**`AllowListRefused`** · `src/lib/threads/secret_allow_list.py:20-21` · class · ×1 files · ×2 uses

```python
class AllowListRefused(ValueError)
```

The allow-list file is shared with group or others, or holds a malformed line or a repeated name.

**`BITWARDEN_REFERENCE`** · `src/lib/threads/thread_secrets.py:35` · constant · ×1 files · ×1 uses

```python
BITWARDEN_REFERENCE
```

**`BackgroundJobs`** · `src/lib/foundation/background.py:51-65` · class · ×1 files · ×2 uses

```python
class BackgroundJobs
```

Coroutines that run until they are stopped together.

**`Briefing`** · `src/lib/threads/session_log.py:112-120` · class · ×1 files · ×1 uses

```python
class Briefing
```

A session's newest report and how many of its decisions wait.

**`C4Model`** · `src/lib/content/c4_service.py:35-40` · class · ×1 files · ×2 uses

```python
class C4Model(BaseModel)
```

The model as the UI draws it; all but its parse errors passes through to the browser as is.

**`C4ServiceUnavailable`** · `src/lib/content/c4_service.py:23-24` · class · ×1 files · ×1 uses

```python
class C4ServiceUnavailable(RuntimeError)
```

The C4 service is not running or failed internally.

**`CHANNEL`** · `src/lib/storage/changes.py:17` · constant · ×1 files · ×1 uses

```python
CHANNEL
```

**`CHAT_SKILLS`** · `src/lib/assistant/chat_skills.py:24-32` · constant · ×1 files · ×1 uses

```python
CHAT_SKILLS
```

**`COPY_ACTIONS`** · `src/lib/previews/preview_plans.py:41` · constant · ×1 files · ×1 uses

```python
COPY_ACTIONS
```

**`CanvasMutation`** · `src/lib/content/canvas_store.py:59-75` · class · ×1 files · ×1 uses

```python
class CanvasMutation
```

**`CanvasNotFound`** · `src/lib/content/canvas_store.py:46-47` · class · ×1 files · ×1 uses

```python
class CanvasNotFound(CanvasError)
```

The user has no canvas under this key.

**`Change`** · `src/lib/content/architecture_service.py:20-30` · class · ×1 files · ×5 uses

```python
class Change
```

What to change in the sources: first *edit* rewrites their texts, then *ops* apply.

**`ChatFileNotFound`** · `src/lib/threads/workbench_chats.py:39-40` · class · ×1 files · ×1 uses

```python
class ChatFileNotFound(Exception)
```

No file or stored canvas lives at the path.

**`ChatList`** · `src/lib/threads/workbench_chats.py:74-78` · class · ×1 files · ×1 uses

```python
class ChatList(BaseModel)
```

The file's link, and those of its threads that still exist and are not archived, in link order.

**`ChatThreadNotFound`** · `src/lib/threads/workbench_chats.py:43-44` · class · ×1 files · ×1 uses

```python
class ChatThreadNotFound(Exception)
```

The thread asked for by id is not the user's, or the engine lost it.

**`ChatTools`** · `src/lib/assistant/chat_tools.py:120-224` · class · ×1 files · ×1 uses

```python
class ChatTools
```

Runs the tool calls of one turn.

**`ChatUploads`** · `src/lib/content/attachments.py:132-243` · class · ×1 files · ×3 uses

```python
class ChatUploads
```

The files uploaded into one chat. A filename that leaves the chat's folder raises `InvalidStorageKey`.

**`CheckoutReport`** · `src/lib/host_files/checkout_watch.py:45-55` · class · ×1 files · ×1 uses

```python
class CheckoutReport(StrEnum)
```

What the watch tells of a checkout.

- `CHANGED`: git's status, the commit or a branch differs, or the watch just started
- `SAVED`: the git state is the same, but a file that counts as changed was written again
- `UNWATCHED`: more than `MAX_FOLDERS` folders, the last report of this checkout

**`CheckoutWatcher`** · `src/lib/host_files/checkout_watch.py:262-305` · class · ×1 files · ×2 uses

```python
class CheckoutWatcher
```

Watches a set of checkouts and tells *on_report* about each by the path the caller gave.

**`ChildRefused`** · `src/lib/threads/child_sessions.py:60-61` · class · ×1 files · ×1 uses

```python
class ChildRefused(Exception)
```

The session cannot start or message this child.

**`ChildSession`** · `src/lib/threads/child_sessions.py:64-69` · class · ×1 files · ×1 uses

```python
class ChildSession(ContractModel)
```

**`ClaudeAccounts`** · `src/lib/machine_sync/claude_accounts.py:78-80` · class · ×1 files · ×1 uses

```python
class ClaudeAccounts(BaseModel)
```

**`ClipboardError`** · `src/lib/host_programs/neovim_session.py:78-79` · class · ×1 files · ×1 uses

```python
class ClipboardError(RuntimeError)
```

The clipboard could not be read, Neovim shows the message.

**`DecidedEntry`** · `src/lib/threads/decisions.py:87-94` · class · ×1 files · ×3 uses

```python
class DecidedEntry(_Model)
```

**`DetailValue`** · `src/lib/foundation/perf.py:11-28` · re-export · ×1 files · ×12 uses

**`Deviations`** · `src/lib/threads/thread_configs.py:36-59` · class · ×1 files · ×1 uses

```python
class Deviations(BaseModel)
```

A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`.

**`DisputeUndecided`** · `src/lib/threads/workspace_reviews.py:49-56` · class · ×1 files · ×1 uses

```python
class DisputeUndecided(Exception)
```

The user has not decided yet on rejections the reviewer did not accept; the message names their findings.

**`DocumentChats`** · `src/lib/threads/workbench_chats.py:91-166` · class · ×1 files · ×3 uses

```python
class DocumentChats
```

The chats of one user's workbench files.

**`DocumentScope`** · `src/lib/content/document_service.py:69-122` · class · ×1 files · ×6 uses

```python
class DocumentScope
```

The notes (empty slug) or the documents of one project.

**`EVENT_KEYS`** · `src/lib/storage/changes.py:18` · constant · ×1 files · ×1 uses

```python
EVENT_KEYS
```

**`Entity`** · `src/lib/content/canvas_store.py:27` · constant · ×1 files · ×1 uses

```python
Entity
```

**`Entry`** · `src/lib/storage/data_store.py:49-56` · class · ×1 files · ×2 uses

```python
class Entry
```

A stored file or directory. A directory has neither size, revision nor `modified`, the time of a file's last write.

**`FACTORY_CLI`** · `src/lib/previews/preview_plans.py:37` · constant · ×1 files · ×1 uses

```python
FACTORY_CLI
```

**`FactoryBusy`** · `src/lib/factory_client/factory_workspaces.py:95-96` · class · ×1 files · ×1 uses

```python
class FactoryBusy(FactoryCallError)
```

No free slot, or a session's turn still holds the workspace.

**`FactoryChanges`** · `src/lib/factory_client/factory_changes.py:265-386` · class · ×1 files · ×3 uses

```python
class FactoryChanges
```

One watch of the factory's state for all listeners, running while there is one.

Changes within `window_seconds` are one notice. Without given roots it watches the machine's factory and memory store.

**`FedFolders`** · `src/lib/previews/preview_plans.py:60-90` · class · ×1 files · ×2 uses

```python
class FedFolders
```

Where a preview keeps what it is fed.

**`FigureNotDrawable`** · `src/lib/assistant/plot_image.py:78-79` · class · ×1 files · ×1 uses

```python
class FigureNotDrawable(PlotImageFailed)
```

Plotly itself fails on the figure, so the user would see no plot either. The message is for the script's author.

**`FileWatcher`** · `src/lib/host_files/file_watch.py:122-206` · class · ×1 files · ×2 uses

```python
class FileWatcher
```

Tells *on_change* the changed paths of one watch set, spelled as the caller gave them.

**`FindingAnswer`** · `src/lib/factory_client/generated_models.py:286-292` · class · ×1 files · ×1 uses

```python
class FindingAnswer(AnswerModel)
```

**`FindingRuling`** · `src/lib/factory_client/generated_models.py:302-308` · class · ×1 files · ×1 uses

```python
class FindingRuling(AnswerModel)
```

**`FixReport`** · `src/lib/threads/workspace_reviews.py:77-82` · class · ×1 files · ×1 uses

```python
class FixReport(BaseModel)
```

The agent's answers to all findings of a round, and what the user decided on any of them.

**`GRAPH`** · `src/lib/storage/storage_namespace.py:13` · constant · ×1 files · ×1 uses

```python
GRAPH
```

**`HostChoice`** · `src/lib/machine_sync/machines.py:153-159` · class · ×1 files · ×1 uses

```python
class HostChoice(BaseModel)
```

A host the composer lists. `origin` is where its gigachad answers, None while it does not.

**`InvalidCanvasMutation`** · `src/lib/content/canvas_store.py:54-55` · class · ×1 files · ×1 uses

```python
class InvalidCanvasMutation(CanvasError)
```

A mutation whose id and value do not fit its kind.

**`InvalidCanvasSnapshot`** · `src/lib/content/canvas_store.py:50-51` · class · ×1 files · ×1 uses

```python
class InvalidCanvasSnapshot(CanvasError)
```

The stored content is not a canvas this version can read.

**`InvalidDocumentName`** · `src/lib/content/document_service.py:59-60` · class · ×1 files · ×1 uses

```python
class InvalidDocumentName(ValueError)
```

A rename target without a usable file name.

**`JupyterHost`** · `src/lib/host_programs/jupyter.py:261-616` · class · ×1 files · ×1 uses

```python
class JupyterHost
```

The Jupyter Server and the kernels of the notebooks, safe to call from any thread.

**`Kind`** · `src/lib/content/share_links.py:28` · constant · ×1 files · ×4 uses

```python
Kind
```

**`Kind`** · `src/lib/content/workbench.py:17` · constant · ×1 files · ×5 uses

```python
Kind
```

**`LinkedSession`** · `src/lib/threads/workbench_chats.py:47-53` · class · ×1 files · ×1 uses

```python
class LinkedSession(BaseModel)
```

The threads of a file: the active one (null: a new one starts), all in the order they were linked, and in `moved` those
still to be told the file's new path.

**`Login`** · `src/lib/model_access/generated_models.py:94-100` · class · ×1 files · ×1 uses

```python
class Login(ContractModel)
```

**`LoginMethod`** · `src/lib/model_access/generated_models.py:86` · constant · ×1 files · ×1 uses

```python
LoginMethod
```

**`MAX_REQUEST_TIMEOUT_SECONDS`** · `src/lib/threads/thread_secrets.py:32` · constant · ×1 files · ×2 uses

```python
MAX_REQUEST_TIMEOUT_SECONDS
```

**`Machine`** · `src/lib/machine_sync/machines.py:92-115` · class · ×1 files · ×3 uses

```python
class Machine(BaseModel)
```

A machine of the user. A `host` runs gigachad itself, a `workhorse` only takes jobs.

**`MachineFileError`** · `src/lib/foundation/machine_settings.py:13-14` · class · ×1 files · ×1 uses

```python
class MachineFileError(ValueError)
```

The machine file is refused, the message names the file and the entry at fault, if there is one.

**`MachineSettingsUnavailable`** · `src/lib/foundation/machine_settings.py:17-18` · class · ×1 files · ×1 uses

```python
class MachineSettingsUnavailable(RuntimeError)
```

The settings could not be read, e.g. without `bun` on PATH. Nothing is known about the machine file.

**`MachineStatus`** · `src/lib/machine_sync/machines.py:127-140` · class · ×1 files · ×1 uses

```python
class MachineStatus(BaseModel)
```

What a machine reported just now; with a `problem` it takes no work and the rest is unknown or partial.

**`MessageAlreadySent`** · `src/lib/threads/thread_workspaces.py:98-99` · class · ×1 files · ×1 uses

```python
class MessageAlreadySent(Exception)
```

The thread holds a message with this key: the send is a repeat and must change nothing.

**`MutationKind`** · `src/lib/content/canvas_store.py:28` · constant · ×1 files · ×1 uses

```python
MutationKind
```

**`NAME_PATTERN`** · `src/lib/threads/secret_allow_list.py:15` · constant · ×1 files · ×1 uses

```python
NAME_PATTERN
```

**`NEW_DOCUMENT_SUFFIXES`** · `src/lib/content/workbench.py:22` · constant · ×1 files · ×1 uses

```python
NEW_DOCUMENT_SUFFIXES: dict[Kind, str]
```

**`NameTaken`** · `src/lib/storage/data_store.py:25-26` · class · ×1 files · ×1 uses

```python
class NameTaken(StorageError)
```

Something else already has the name or key an item was to get.

**`NeovimSession`** · `src/lib/host_programs/neovim_session.py:149-504` · class · ×1 files · ×6 uses

```python
class NeovimSession
```

One `nvim` process editing temporary copies of documents, each identified by its app path.

**`NoHeldMerge`** · `src/lib/threads/thread_workspaces.py:149-156` · class · ×1 files · ×1 uses

```python
class NoHeldMerge(Exception)
```

No review runs whose merge is on hold.

**`NoMergePending`** · `src/lib/threads/thread_workspaces.py:142-146` · class · ×1 files · ×1 uses

```python
class NoMergePending(Exception)
```

No merge is to follow by itself, or it started already.

**`NoReviewToAnswer`** · `src/lib/threads/workspace_reviews.py:45-46` · class · ×1 files · ×1 uses

```python
class NoReviewToAnswer(Exception)
```

The workspace has no ended review with findings, or not the ones the agent names.

**`NoRunner`** · `src/lib/machine_sync/machines.py:84-85` · class · ×1 files · ×1 uses

```python
class NoRunner(Exception)
```

No machine can take the task; the message says why for each.

**`NotReading`** · `src/lib/threads/thread_workspaces.py:102-108` · class · ×1 files · ×1 uses

```python
class NotReading(Exception)
```

The agent asked for a worktree though it can change files where it is.

**`ONE_PASSWORD_REFERENCE`** · `src/lib/threads/thread_secrets.py:36` · constant · ×1 files · ×1 uses

```python
ONE_PASSWORD_REFERENCE
```

**`OpenedChat`** · `src/lib/threads/workbench_chats.py:63-71` · class · ×1 files · ×1 uses

```python
class OpenedChat(BaseModel)
```

The opened chat of a file. Only a PDF has `pdf_text`, only LaTeX has `templates`, the folder of the template sets.

**`Outcome`** · `src/lib/foundation/perf.py:16` · re-export · ×1 files · ×2 uses

Defined in [`perf/recorder.py`](../perf/recorder.py.md#interface-Outcome)

**`OutcomeState`** · `src/lib/threads/thread_secrets.py:41` · constant · ×1 files · ×2 uses

```python
OutcomeState
```

**`OverruleRequest`** · `src/lib/threads/decisions.py:69-77` · class · ×1 files · ×1 uses

```python
class OverruleRequest(_Request)
```

**`PDFS`** · `src/lib/storage/storage_namespace.py:19` · constant · ×1 files · ×2 uses

```python
PDFS
```

**`PLOTLY_MEDIA_TYPE`** · `src/lib/assistant/sandbox_files.py:17` · constant · ×1 files · ×1 uses

```python
PLOTLY_MEDIA_TYPE
```

**`PREVIEW_PORTS`** · `src/lib/foundation/addresses.py:30` · constant · ×1 files · ×1 uses

```python
PREVIEW_PORTS
```

**`PROMPT_MAX_LENGTH`** · `src/lib/threads/scheduled_tasks.py:33` · constant · ×1 files · ×3 uses

```python
PROMPT_MAX_LENGTH
```

**`ParentDiverged`** · `src/lib/content/chat_store.py:32-33` · class · ×1 files · ×1 uses

```python
class ParentDiverged(ValueError)
```

The parent chat gained pairs after the branch point, so a merge would interleave histories.

**`PathNotAllowed`** · `src/lib/threads/workbench_chats.py:35-36` · class · ×1 files · ×1 uses

```python
class PathNotAllowed(Exception)
```

The path lies outside the user's file roots.

**`PlotFailed`** · `src/lib/assistant/plots.py:102-103` · class · ×1 files · ×1 uses

```python
class PlotFailed(Exception)
```

The script failed or left no figure. The message tells its author why.

**`PlotImageFailed`** · `src/lib/assistant/plot_image.py:74-75` · class · ×1 files · ×1 uses

```python
class PlotImageFailed(Exception)
```

The image could not be drawn. The message says why.

**`PluginHost`** · `src/lib/host_programs/plugins.py:312-446` · class · ×1 files · ×1 uses

```python
class PluginHost
```

Runs the servers of the plugins in use. Lives on the event loop.

A server starts on demand, restarts once a `.py` of its plugin changed and stops `IDLE_SECONDS` after its last use.

**`PluginPage`** · `src/lib/host_programs/plugins.py:68-71` · class · ×1 files · ×2 uses

```python
class PluginPage
```

**`PostgresKeyRelocator`** · `src/lib/content/project_rename.py:317-372` · class · ×1 files · ×1 uses

```python
class PostgresKeyRelocator
```

Moves single documents of one user together with every stored reference to them.

**`Preview`** · `src/lib/previews/preview_runtime.py:97-102` · class · ×1 files · ×4 uses

```python
class Preview(BaseModel)
```

A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail.

**`PreviewNotConfigured`** · `src/lib/previews/preview_runtime.py:83-84` · class · ×1 files · ×1 uses

```python
class PreviewNotConfigured(LookupError)
```

The folder's `factory.yaml` has no `preview` section.

**`ProfileUnavailable`** · `src/lib/machine_sync/claude_accounts.py:34` · re-export · ×1 files · ×1 uses

Defined in [`src/lib/machine_sync/login_sync.py`](lib/machine_sync/login_sync.py.md#interface-ProfileUnavailable)

**`ProfileUnavailable`** · `src/lib/machine_sync/login_sync.py:119-120` · class · ×1 files · ×1 uses

```python
class ProfileUnavailable(Exception)
```

Anthropic did not say whose login this is.

**`ProjectNotFound`** · `src/lib/content/document_service.py:55-56` · class · ×1 files · ×1 uses

```python
class ProjectNotFound(Exception)
```

A project scope names a project the catalog does not have.

**`PromptNameConflict`** · `src/lib/model_access/prompt_store.py:65-66` · class · ×1 files · ×1 uses

```python
class PromptNameConflict(Exception)
```

Another prompt already has the slug of the new one.

**`PtyProcess`** · `src/lib/host_programs/pty_process.py:50-197` · class · ×1 files · ×3 uses

```python
class PtyProcess
```

One process in its own session on a PTY; a program whose output is not read gets blocked.

**`Released`** · `src/lib/content/references.py:164-183` · class · ×1 files · ×1 uses

```python
class Released
```

What a delete let go of, for `References.release` once the delete committed.

- `owned`: keys of the deleted item's own data, deleted unless another chat shows them
- `refs`: keys and paths the item referenced, deleted once nothing uses them
- `chats`: the deleted chats as `(chat_id, project slug)`, whose uploads go with them unless another chat shows them
- `uploads`: `upload_id` of what the deleted chats showed
- `sandbox_assets`: SHA-256 of the sandbox files the deleted chats showed, left to `ChatCleanup`

**`RemoteJupyterHost`** · `src/lib/host_programs/jupyter_service.py:56-157` · class · ×1 files · ×1 uses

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

**`RemovedTask`** · `src/lib/factory_client/generated_models.py:260-262` · class · ×1 files · ×1 uses

```python
class RemovedTask(AnswerModel)
```

**`ReviewLimitReached`** · `src/lib/threads/thread_workspaces.py:133-139` · class · ×1 files · ×1 uses

```python
class ReviewLimitReached(Exception)
```

The agent had its `MAX_REVIEWS` reviews since the user last had a say.

**`Runner`** · `src/lib/machine_sync/machines.py:162-170` · class · ×1 files · ×1 uses

```python
class Runner(BaseModel)
```

A reserved place on a machine: the session to run the job in.

**`RunnerRequest`** · `src/lib/machine_sync/machines.py:143-150` · class · ×1 files · ×1 uses

```python
class RunnerRequest(BaseModel)
```

What a job needs. `machine` is an id or an unambiguous name, and the only way to one with preference `manual`.

**`SHARE_LINK`** · `src/lib/content/share_links.py:33` · constant · ×1 files · ×1 uses

```python
SHARE_LINK
```

**`SYS_OCR_TEXT_EXTRACTION`** · `src/lib/assistant/non_user_prompts.py:4-24` · constant · ×1 files · ×1 uses

```python
SYS_OCR_TEXT_EXTRACTION
```

**`Schedule`** · `src/lib/threads/scheduled_tasks.py:61-71` · class · ×1 files · ×2 uses

```python
class Schedule(ContractModel)
```

Exactly one of `cron`, `every_minutes` and `run_at`; a `run_at` without an offset is a wall time of `timezone`.

`biweekly` skips every other week of a `cron` that names one weekday and time.

**`SecretHandleUnusable`** · `src/lib/threads/thread_secrets.py:49-50` · class · ×1 files · ×1 uses

```python
class SecretHandleUnusable(SecretRequestNotFound)
```

The request holds no reference to fetch: still open, declined, or answered with a value.

**`SecretNameUnknown`** · `src/lib/threads/secret_allow_list.py:24-25` · class · ×1 files · ×2 uses

```python
class SecretNameUnknown(LookupError)
```

**`SecretRequest`** · `src/lib/threads/thread_secrets.py:62-72` · class · ×1 files · ×1 uses

```python
class SecretRequest
```

An open request as the browser gets it: never give it the reference or the value.

**`SessionBusy`** · `src/lib/threads/thread_workspaces.py:94-95` · class · ×1 files · ×1 uses

```python
class SessionBusy(WorkspaceEnded)
```

The same works in a moment, once the session has moved or its running turn ended.

**`SessionDecision`** · `src/lib/threads/session_log.py:83-97` · class · ×1 files · ×1 uses

```python
class SessionDecision
```

A decision with what became of it: open until `answered_at` is set.

**`SessionLogEntry`** · `src/lib/threads/session_log.py:72-79` · class · ×1 files · ×1 uses

```python
class SessionLogEntry
```

**`SessionReport`** · `src/lib/threads/session_log.py:59-68` · class · ×1 files · ×1 uses

```python
class SessionReport(ContractModel)
```

One report: where the session stands, what got done since the last one and which decisions opened or closed.

**`SessionsAtWork`** · `src/lib/threads/thread_workspaces.py:125-130` · class · ×1 files · ×1 uses

```python
class SessionsAtWork(Exception)
```

Sessions work in the worktree that was to be released; the message names them.

**`SettingChange`** · `src/lib/machine_sync/settings_sync.py:72-76` · class · ×1 files · ×2 uses

```python
class SettingChange(BaseModel)
```

A value and when it was chosen; `value` is None once it was removed, a document's value is its text.

**`ShareGrant`** · `src/lib/content/share_links.py:82-86` · class · ×1 files · ×10 uses

```python
class ShareGrant
```

What a live secret grants: its owner's resource, acted on with the owner's authority.

**`ShareTarget`** · `src/lib/content/share_links.py:62-78` · class · ×1 files · ×2 uses

```python
class ShareTarget
```

One shareable resource of a user: a document key or an asset path.

**`ShareTargetNotFound`** · `src/lib/content/share_links.py:36-37` · class · ×1 files · ×1 uses

```python
class ShareTargetNotFound(LookupError)
```

The owner has no such resource to share.

**`SignInFlow`** · `src/lib/model_access/generated_models.py:134-142` · class · ×1 files · ×3 uses

```python
class SignInFlow(ContractModel)
```

**`Snapshot`** · `src/lib/content/architecture_workspace.py:61-69` · class · ×1 files · ×1 uses

```python
class Snapshot
```

Workspace contents plus the revisions a commit must still match.

**`StandInScope`** · `src/lib/previews/preview_plans.py:94-121` · class · ×1 files · ×1 uses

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

**`StatusLine`** · `src/lib/threads/thread_tool_status.py:33-37` · class · ×1 files · ×1 uses

```python
class StatusLine
```

**`StorageConflictError`** · `src/lib/storage/data_store.py:21-22` · class · ×1 files · ×1 uses

```python
class StorageConflictError(StorageError)
```

A file changed after the caller read the revision it is trying to save.

**`StoreItemDetail`** · `src/lib/model_access/generated_models.py:171-185` · class · ×1 files · ×3 uses

```python
class StoreItemDetail(ContractModel)
```

**`StoreItemPage`** · `src/lib/model_access/generated_models.py:188-191` · class · ×1 files · ×1 uses

```python
class StoreItemPage(ContractModel)
```

**`SubagentReport`** · `src/lib/model_access/generated_models.py:75-76` · class · ×1 files · ×1 uses

```python
class SubagentReport(ContractModel)
```

**`SubagentRow`** · `src/lib/model_access/generated_models.py:63-72` · class · ×1 files · ×1 uses

```python
class SubagentRow(ContractModel)
```

A subagent a thread started; a completed one has a report.

**`THUMBNAIL_MIME`** · `src/lib/model_access/completions.py:172` · constant · ×1 files · ×1 uses

```python
THUMBNAIL_MIME
```

**`TITLE_MAX_LENGTH`** · `src/lib/threads/scheduled_tasks.py:32` · constant · ×1 files · ×2 uses

```python
TITLE_MAX_LENGTH
```

**`TaskDiffBase`** · `src/lib/factory_client/generated_models.py:255-257` · class · ×1 files · ×1 uses

```python
class TaskDiffBase(AnswerModel)
```

**`TaskLocation`** · `src/lib/factory_client/generated_models.py:242-252` · class · ×1 files · ×2 uses

```python
class TaskLocation(AnswerModel)
```

Where a task's code is, of the answer of `tasks.get`.

**`TaskNotFound`** · `src/lib/threads/scheduled_tasks.py:53-54` · class · ×1 files · ×1 uses

```python
class TaskNotFound(LookupError)
```

The user has no such task.

**`TaskRefused`** · `src/lib/threads/scheduled_tasks.py:49-50` · class · ×1 files · ×1 uses

```python
class TaskRefused(ValueError)
```

The task cannot be as asked; the message says why.

**`TaskRun`** · `src/lib/threads/scheduled_tasks.py:85-94` · class · ×1 files · ×1 uses

```python
class TaskRun(ContractModel)
```

`thread_id` is None until the run reached a thread.

**`TaskRunning`** · `src/lib/threads/scheduled_tasks.py:57-58` · class · ×1 files · ×1 uses

```python
class TaskRunning(Exception)
```

The task's last run has not ended yet.

**`ThreadConfig`** · `src/lib/threads/thread_configs.py:90-93` · class · ×1 files · ×3 uses

```python
class ThreadConfig(ThreadIdentity)
```

A thread's role (file `roles/<role>.role.md`), its agent and its deviations.

**`ThreadConfigs`** · `src/lib/threads/thread_configs.py:96-163` · class · ×1 files · ×3 uses

```python
class ThreadConfigs
```

The configuration record of every thread; callers check ownership.

**`ThreadWorkspace`** · `src/lib/threads/thread_workspaces.py:185-207` · class · ×1 files · ×5 uses

```python
class ThreadWorkspace(WorkspaceBase)
```

A thread's factory workspace: its branch, its folder (None once released) and its state.

These hold their defaults until `as_shown` fills them:

- `has_uncommitted_changes`: new files count too
- `has_unmerged_work`: its target lacks commits of its branch or uncommitted files
- `gate_progress`: how far the gates of its landing or full run are
- `review_rounds`: the oldest first

**`ToolOptions`** · `src/lib/assistant/chat_tools.py:67-69` · class · ×1 files · ×2 uses

```python
class ToolOptions(BaseModel)
```

**`Topics`** · `src/lib/factory_client/factory_changes.py` · unknown · ×1 files · ×1 uses

**`UnknownDecision`** · `src/lib/threads/session_log.py:123-124` · class · ×1 files · ×1 uses

```python
class UnknownDecision(ValueError)
```

A report settles codes the thread has no decision for.

**`UnsupportedPath`** · `src/lib/content/workbench.py:27-28` · class · ×1 files · ×2 uses

```python
class UnsupportedPath(ValueError)
```

The workbench does not work on what the path names. The message is fit for the user.

**`UpstreamClient`** · `src/lib/foundation/upstream.py:112-178` · class · ×1 files · ×1 uses

```python
class UpstreamClient
```

One upstream service: its URL (from *env*, else *default*), its *label* in errors and its default timeout.

**`UsageReset`** · `src/lib/model_access/provider_usage.py:39-43` · class · ×1 files · ×1 uses

```python
class UsageReset(AnswerModel)
```

**`UsageUnavailable`** · `src/lib/model_access/provider_usage.py:86-87` · class · ×1 files · ×2 uses

```python
class UsageUnavailable(RuntimeError)
```

The quota could not be read.

**`UserSettings`** · `src/lib/storage/user_settings.py:67-84` · class · ×1 files · ×5 uses

```python
class UserSettings(BaseModel)
```

Every per-user setting; None means unset, the frontend's default applies.

**`View`** · `src/lib/content/share_links.py:30` · constant · ×1 files · ×1 uses

```python
View
```

**`WorkspacePreview`** · `src/lib/previews/workspace_preview.py:66-77` · class · ×1 files · ×4 uses

```python
class WorkspacePreview(BaseModel)
```

A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`).

**`WorkspaceTargets`** · `src/lib/factory_client/factory_workspaces.py:36` · re-export · ×1 files · ×1 uses

Defined in [`src/lib/factory_client/generated_models.py`](lib/factory_client/generated_models.py.md#interface-WorkspaceTargets)

**`WorkspaceTargets`** · `src/lib/factory_client/generated_models.py:16-22` · class · ×1 files · ×1 uses

```python
class WorkspaceTargets(AnswerModel)
```

The branches a workspace can fork from and land on; `current` is the one it takes when none is named.

**`action`** · `src/lib/foundation/perf.py:18` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../perf/recorder.py.md#interface-action)

**`address`** · `src/lib/foundation/addresses.py:33-35` · function · ×1 files · ×1 uses

```python
def address(section: str, entry: str) -> Address
```

The address of *entry* in one of `ADDRESS_SECTIONS`; an unknown name raises `KeyError`.

**`all_mounted_folders`** · `src/lib/host_files/file_roots_repository.py:14-18` · function · ×1 files · ×1 uses

```python
def all_mounted_folders(pool: ConnectionPool) -> list[str]
```

The mounted folders of every user as registered, some with `~` for the home directory.

**`annotation_canvas`** · `src/lib/content/references.py:146-160` · function · ×1 files · ×1 uses

```python
def annotation_canvas(docs: DataStore, sha256: str, host: str | None = None) -> str
```

Key of the annotation canvas of the PDF with *sha256*, created on first use. It stays while the file *host* has that hash.

**`architecture_prefix`** · `src/lib/storage/storage_namespace.py:83-85` · function · ×1 files · ×1 uses

```python
def architecture_prefix(slug: str) -> str
```

A project's LikeC4 workspace: `.c4` sources and the saved layouts in `.likec4/`.

**`attach_host_file`** · `src/lib/content/attachments.py:99-106` · function · ×1 files · ×1 uses

```python
def attach_host_file(assets: AssetStore, file: Path) -> AttachResult
```

A mounted *file* as a live reference: a PDF with its markdown if extracted, anything else with its text if UTF-8.

**`attach_library_pdf`** · `src/lib/content/attachments.py:116-125` · function · ×1 files · ×1 uses

```python
def attach_library_pdf(assets: AssetStore, path: str) -> AttachResult
```

The library PDF at *path* (`PDFs/<name>`, as older chats name it). Raises `StorageNotFoundError` when it is gone.

**`attach_project_pdf`** · `src/lib/content/attachments.py:109-113` · function · ×1 files · ×1 uses

```python
def attach_project_pdf(assets: AssetStore, key: str, content: bytes) -> AttachResult
```

The project PDF *key*, whose bytes are *content*, as a live reference with its markdown if extracted.

**`build_tree`** · `src/lib/host_files/file_walk.py:173-193` · function · ×1 files · ×1 uses

```python
def build_tree(
    directory: Path | str, inherited: _IgnoreLayers = (), is_open: Callable[[str], bool] | None = None
) -> list[dict]
```

Nodes of the folders and files below *directory*, folders first. Folders without listed files are left out.

With *is_open* only folders whose path it accepts have `children`.

**`bun_program`** · `src/lib/previews/preview_plans.py:226-231` · function · ×1 files · ×1 uses

```python
def bun_program(path: str) -> str
```

The bun program itself on *path*: a version manager's shim needs a PATH the stand-in does not give.

**`called_skill`** · `src/lib/assistant/chat_skills.py:44-53` · function · ×1 files · ×1 uses

```python
def called_skill(message: str) -> tuple[ChatSkill, str] | None
```

The skill the typed text of *message* opens with and what it asks of it, attached files included. None when it calls none.

**`cancel_jobs`** · `src/lib/foundation/heavy_jobs.py:54-59` · function · ×1 files · ×1 uses

```python
def cancel_jobs() -> None
```

Stop every running job and refuse new ones until `reset_cancel`.

**`canvas_key`** · `src/lib/threads/workbench_chats.py:169-175` · function · ×1 files · ×1 uses

```python
def canvas_key(path: str) -> str | None
```

*path* as the key of a stored canvas, None when it is none.

**`close_postgres_pool`** · `src/lib/storage/postgres_pool.py:121-125` · function · ×1 files · ×1 uses

```python
def close_postgres_pool() -> None
```

**`data_dir`** · `src/lib/foundation/perf.py:20` · re-export · ×1 files · ×2 uses

Defined in [`perf/recorder.py`](../perf/recorder.py.md#interface-data_dir)

**`decision_changes`** · `src/lib/threads/decisions.py:116-118` · function · ×1 files · ×1 uses

```python
def decision_changes(pool: ConnectionPool) -> AbstractAsyncContextManager[AsyncIterator[str]]
```

One item per change of the decided list from now on, on any backend worker.

**`document_meta`** · `src/lib/content/document_library.py:10-13` · function · ×1 files · ×2 uses

```python
def document_meta(path: str | Path) -> dict[str, str]
```

Path, name and MIME type of the document at the storage key or absolute *path*.

**`factory_actions`** · `src/lib/factory_client/factory_cli.py:95-100` · function · ×1 files · ×1 uses

```python
async def factory_actions() -> dict[str, Any]
```

Each action by name: its summary, the JSON schema of its params and whether it changes anything.

**`factory_home`** · `src/lib/factory_client/factory_changes.py:110-112` · function · ×1 files · ×2 uses

```python
def factory_home() -> Path
```

The factory's state folder in Pi's agent folder.

**`fetch_reference`** · `src/lib/threads/thread_secrets.py:275-281` · function · ×1 files · ×1 uses

```python
def fetch_reference(reference: str) -> str
```

The value behind `bw://<item>/<field>` or `op://<vault>/<item>/<field>`, fetched from its password manager now.

**`find_grant`** · `src/lib/content/share_links.py:134-147` · function · ×1 files · ×2 uses

```python
def find_grant(pool: ConnectionPool, secret: str) -> ShareGrant | None
```

What a live secret grants, None for an unknown, rotated or revoked one.

**`finding_answers`** · `src/lib/threads/workspace_reviews.py:302-319` · function · ×1 files · ×1 uses

```python
def finding_answers(row: dict) -> dict[str, FindingAnswer]
```

The agent's answers to the round's findings by their ids; empty until it reported.

**`folders_shown`** · `src/lib/host_files/file_roots.py:55-66` · function · ×1 files · ×1 uses

```python
def folders_shown(expanded: Iterable[str], whole: Iterable[str]) -> Callable[[str], bool]
```

The folders a tree lists: *expanded* ones and the folders directly in them, all in *whole* ones, and the way to both.

**`forget_report`** · `src/lib/model_access/provider_usage.py:233-236` · function · ×1 files · ×1 uses

```python
def forget_report(provider: str) -> None
```

Stop answering the last good report of *provider*, whose quota has changed since.

**`get_preview`** · `src/lib/previews/factory_preview.py:146-153` · function · ×1 files · ×1 uses

```python
def get_preview(task_id: str) -> Preview | None
```

The preview of *task_id*, None when none was started or it was stopped.

`failed` when a process no longer runs or `ready_timeout_s` passed without all of them answering.

**`head_cursor`** · `src/lib/storage/changes.py:91-94` · function · ×1 files · ×1 uses

```python
def head_cursor(pool: ConnectionPool, user_id: UUID) -> int
```

The user's highest sequence number, 0 before their first change.

**`holds_root_document`** · `src/lib/host_files/latex.py:394-395` · function · ×1 files · ×1 uses

```python
def holds_root_document(folder: Path) -> bool
```

**`image_thumbnail`** · `src/lib/model_access/completions.py:177-186` · function · ×1 files · ×1 uses

```python
def image_thumbnail(content: bytes) -> bytes | None
```

*content* as a small WebP, None when it is no image Pillow reads or is smaller as it is.

**`install_stand_in`** · `src/lib/previews/preview_plans.py:234-267` · function · ×1 files · ×1 uses

```python
def install_stand_in(command: list[str], folders: FedFolders, scope: StandInScope) -> None
```

Put a stand-in before the factory's CLI *command* that shows and lets change only what *scope* allows.

**`kind_of`** · `src/lib/content/workbench.py:31-33` · function · ×1 files · ×1 uses

```python
def kind_of(path: str | Path) -> Kind | None
```

The kind of *path* by its suffix, None for a file the workbench does not edit.

**`latest_changes`** · `src/lib/storage/changes.py:72-88` · function · ×1 files · ×1 uses

```python
def latest_changes(pool: ConnectionPool, user_id: UUID, since: int) -> list[dict]
```

The user's latest change per resource after the sequence number *since*, oldest first, keyed by `EVENT_KEYS`.

**`library_pdf`** · `src/lib/storage/storage_namespace.py:63-64` · function · ×1 files · ×1 uses

```python
def library_pdf(name: str) -> str
```

**`list_directories`** · `src/lib/host_files/host_access.py:93-100` · function · ×1 files · ×1 uses

```python
def list_directories(path: str) -> tuple[Path, list[str]]
```

The resolved *path* anywhere on the host, `~` expanded, and the names of its subdirectories, hidden ones included.

**`listen`** · `src/lib/storage/postgres_pool.py:129-137` · function · ×1 files · ×1 uses

```python
async def listen(pool: ConnectionPool, channel: str) -> AsyncIterator[AsyncIterator[str]]
```

The payloads sent to *channel* of the pool's database from now on, over a connection outside the pool.

**`main_checkout`** · `src/lib/foundation/git.py:121-132` · function · ×1 files · ×3 uses

```python
def main_checkout(directory: Path) -> Path | None
```

The clone whose worktree holds *directory*, the same for every worktree of a repository; None outside a work tree.

A repository without a `.git` folder (bare clone, separate git dir) has no such clone: the worktree's own top answers.

**`may_move_project_folders`** · `src/lib/content/project_store.py:85-88` · function · ×1 files · ×1 uses

```python
def may_move_project_folders(pool: ConnectionPool, slug: str, *, user_id: UUID, has_host_access: bool) -> bool
```

Whether a rename by *user_id* of project *slug* may take the host's folders of that name along.

**`mime_for`** · `src/lib/foundation/mime.py:9-18` · function · ×1 files · ×3 uses

```python
def mime_for(path: str | Path) -> str
```

The MIME type *path*'s suffix stands for, plain text for an unknown one.

**`new_folder`** · `src/lib/content/workbench.py:54-63` · function · ×1 files · ×2 uses

```python
def new_folder(folder: Path) -> Iterator[Path]
```

Create *folder* with its missing parents. When the block raises, what was created goes again with everything inside.

**`normalize_canvas_key`** · `src/lib/content/canvas_store.py:92-100` · function · ×1 files · ×1 uses

```python
def normalize_canvas_key(canvas_key: str) -> str
```

The canonical form of *canvas_key*; raises `CanvasNotFound` for a key that cannot name a canvas.

**`offered_tools`** · `src/lib/assistant/chat_tools.py:95-101` · function · ×1 files · ×1 uses

```python
async def offered_tools(chat_id: str = "", *, has_host_access: bool) -> list[Tool]
```

Every tool a chat may call, fewer without host access.

**`owned_environment`** · `src/lib/foundation/process_owner.py:92-94` · function · ×1 files · ×1 uses

```python
def owned_environment(environment: Mapping[str, str]) -> dict[str, str]
```

*environment* for a child of this process, marked so that `stop_owned` and `reap_orphans` find it and its descendants.

**`prepare_search`** · `src/lib/host_files/file_search.py:67-69` · function · ×1 files · ×1 uses

```python
def prepare_search(roots: FileRoots) -> None
```

List the files now, so that the first search need not wait for it.

**`project_folder`** · `src/lib/host_files/project_folder.py:22-25` · function · ×1 files · ×1 uses

```python
def project_folder(slug: str, linked_root: str | None, mounts: Iterable[str]) -> str | None
```

**`project_states`** · `src/lib/content/project_store.py:74-82` · function · ×1 files · ×1 uses

```python
def project_states(pool: ConnectionPool, slugs: list[str], *, except_user: UUID | None = None) -> list[tuple[str, dict[str, Any]]]
```

`(slug, state)` of the projects in *slugs*, across all users but *except_user*.

**`provider_usage`** · `src/lib/model_access/provider_usage.py:239-279` · function · ×1 files · ×1 uses

```python
def provider_usage(refresh: bool = False) -> dict[str, Any]
```

Usage per provider with a login; *refresh* reads it anew instead of up to a minute old.

While a quota cannot be read, the last good report of the same login stands in for an hour, then the provider is
`unavailable`. A renewed token counts as a new login.

**`providers_for_ui`** · `src/lib/model_access/model_provider_store.py:32-37` · function · ×1 files · ×1 uses

```python
def providers_for_ui(providers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]
```

*providers* plus OpenAI when `OPENAI_API_KEY` is set, and in a preview the factory's models.

**`read_text`** · `src/lib/storage/data_store.py:120-122` · function · ×1 files · ×1 uses

```python
def read_text(store: DataStore, key: str) -> tuple[str, Revision]
```

**`read_text_or_none`** · `src/lib/content/attachments.py:61-66` · function · ×1 files · ×1 uses

```python
def read_text_or_none(path: Path) -> str | None
```

None when *path* is not UTF-8.

**`receive`** · `src/lib/machine_sync/settings_sync.py:274-280` · function · ×1 files · ×1 uses

```python
def receive(pool: ConnectionPool, user_id: UUID, incoming: Changes) -> Changes
```

Take over what another host has newer, return what this one has newer.

**`redeem_reset`** · `src/lib/model_access/provider_usage.py:178-198` · function · ×1 files · ×1 uses

```python
def redeem_reset(grant_id: str, request_id: str) -> str
```

Spend one banked reset of the Claude login Pi uses; returns Anthropic's result (`reset`, `cooldown`, ...).

A repeated *request_id* redeems once.

**`remove_fed_data`** · `src/lib/previews/preview_plans.py:176-184` · function · ×1 files · ×1 uses

```python
def remove_fed_data(folders: FedFolders) -> None
```

Remove all a feeding wrote.

**`render_theme_css`** · `src/lib/host_files/os_theme.py:12-24` · function · ×1 files · ×1 uses

```python
def render_theme_css() -> str | None
```

CSS that overrides the app's own color variables, None when there is no usable palette file.

**`repository_top`** · `src/lib/foundation/git.py:178-183` · function · ×1 files · ×1 uses

```python
def repository_top(directory: Path) -> Path | None
```

The top of the work tree that holds *directory*, None outside one.

**`request_runner`** · `src/lib/machine_sync/machines.py:235-269` · function · ×1 files · ×1 uses

```python
async def request_runner(request: RunnerRequest) -> Runner
```

Reserve a place on the best machine for *request*. Raises `NoRunner`.

**`require_diffable`** · `src/lib/factory_client/factory_task_code.py:120-132` · function · ×1 files · ×1 uses

```python
def require_diffable(task: FactoryTaskRef) -> None
```

Raise `TaskCodeUnavailable` unless the task is merged, or has a target and a branch with a commit.

**`require_kind`** · `src/lib/content/workbench.py:36-40` · function · ×1 files · ×1 uses

```python
def require_kind(path: str | Path) -> Kind
```

**`require_project`** · `src/lib/content/architecture_service.py:33-37` · function · ×1 files · ×3 uses

```python
def require_project(projects: ProjectStore, slug: str) -> None
```

**`reset_cancel`** · `src/lib/foundation/heavy_jobs.py:62-63` · function · ×1 files · ×1 uses

```python
def reset_cancel() -> None
```

**`resolve_chat_image_paths`** · `src/lib/assistant/image_paths.py:52-69` · function · ×1 files · ×1 uses

```python
def resolve_chat_image_paths(
    chat_id: str,
    slug: str | None,
    images: list[str],
    downscale: bool,
    assets: AssetStore,
) -> list[bytes | str]
```

The uploads *images* name, each once. Missing ones and names of anything but a chat upload are skipped.

images : list[str]
    with a `/` -> storage key of an upload of any of the user's chats
    bare name -> an upload of this chat, as older clients send it

**`restore_library_image`** · `src/lib/content/attachment_materialize.py:117-131` · function · ×1 files · ×1 uses

```python
def restore_library_image(assets: AssetStore, logical_path: str) -> Asset | None
```

Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy.

**`search_files`** · `src/lib/host_files/file_search.py:89-105` · function · ×1 files · ×1 uses

```python
def search_files(roots: FileRoots, query: str, folder: str | None, limit: int) -> list[dict[str, str]]
```

The *limit* best matches of *query* as ``{path, name}``, best first. Within *folder* only its files, by their path in it.

**`seed_prompts`** · `src/lib/model_access/prompt_store.py:50-62` · function · ×1 files · ×1 uses

```python
def seed_prompts(store: DataStore) -> None
```

Store the shipped prompts unless there is a collection already, even an emptied one.

**`split_source_path`** · `src/lib/content/architecture_workspace.py:53-57` · function · ×1 files · ×1 uses

```python
def split_source_path(path: str) -> tuple[str, str] | None
```

The project and workspace-relative path in `graph/<slug>/<relative>.c4`, None for any other path.

**`start_preview`** · `src/lib/previews/factory_preview.py:48-64` · function · ×1 files · ×1 uses

```python
def start_preview(task: FactoryTaskRef) -> Preview
```

Start the preview of *task* in a fresh export of its code and answer `starting` at once.

A preview that already starts or serves is answered as it is, a failed one is started again.
`PreviewNotConfigured` without a `preview` section, `PreviewError` when anything else keeps it from starting.

**`start_recording`** · `src/lib/foundation/perf.py:25` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../perf/recorder.py.md#interface-start_recording)

**`stop_preview`** · `src/lib/previews/preview_runtime.py:396-413` · function · ×1 files · ×1 uses

```python
def stop_preview(key: str) -> None
```

End the preview under state key *key* and remove its database and directory. Nothing to stop is fine.

- One whose state cannot be read is removed too; its processes end only by themselves, the log names their pids
- `PreviewError` when the database cannot be dropped: the state stays for another try

**`stop_recording`** · `src/lib/foundation/perf.py:26` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../perf/recorder.py.md#interface-stop_recording)

**`stored_findings`** · `src/lib/threads/workspace_reviews.py:288-295` · function · ×1 files · ×1 uses

```python
def stored_findings(row: dict) -> list[WorkspaceFinding]
```

The round's findings, also those of an older round, stored as lines.

**`stream_chat_with_tools`** · `src/lib/assistant/chat_tools.py:227-241` · function · ×1 files · ×1 uses

```python
async def stream_chat_with_tools(
    tools: ChatTools,
    *,
    enabled: list[str],
    **turn: Any,  # noqa: ANN401 - the turn's fields pass through to the loop
) -> AsyncGenerator[tuple[str, Any], None]
```

Stream the events of a turn that may call the *enabled* tools.

**`sync_library_pdf`** · `src/lib/content/attachment_materialize.py:51-57` · function · ×1 files · ×1 uses

```python
def sync_library_pdf(assets: AssetStore, name: str, content: bytes) -> str
```

`replace_library_pdf`, skipped when the library copy already equals *content*. Returns the SHA-256 of *content*.

**`tally`** · `src/lib/foundation/perf.py:27` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../perf/recorder.py.md#interface-tally)

**`task_folder`** · `src/lib/factory_client/factory_task_code.py:91-98` · function · ×1 files · ×1 uses

```python
def task_folder(task: FactoryTaskRef) -> Path
```

The folder that holds the task's code now: its worktree, or the repository's checkout once it merged.

**`text_over`** · `src/lib/foundation/text_merge.py:26-36` · function · ×1 files · ×1 uses

```python
def text_over(name: str, content: str, base: str | None, stored: str | None) -> str
```

The text to store when *content*, made from *base*, is written to the file *name* that holds *stored*.

Changes *stored* got since *base* are merged in, TextMergeConflict when they touch those of *content* or when the file
is a canvas or notebook, which is never merged. Without *base* or *stored* it is *content*.

**`thread_changes`** · `src/lib/threads/thread_owners.py:84-87` · function · ×1 files · ×1 uses

```python
async def thread_changes(pool: ConnectionPool) -> AsyncIterator[AsyncIterator[str]]
```

Yields the ids given to `announce_change` from now on, of every user and by any worker.

**`walk_files`** · `src/lib/host_files/file_walk.py:148-155` · function · ×1 files · ×1 uses

```python
def walk_files(base: Path | str, inherited: _IgnoreLayers = ()) -> Iterator[os.DirEntry]
```

Yield the listed files at any depth below *base*.

**`with_packed_points`** · `src/lib/content/canvas_store.py:372-383` · function · ×1 files · ×1 uses

```python
def with_packed_points(document: dict[str, Any]) -> dict[str, Any]
```

A smaller copy of *document* whose strokes hold `packedPoints` in place of `points`.

- `packedPoints` is flat: x and y in hundredths, pressure in thousandths, each as the step from the point before
- A stroke with finer points than that keeps `points`
