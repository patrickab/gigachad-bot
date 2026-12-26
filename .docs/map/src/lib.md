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

| Name                                                            | Description |
| --------------------------------------------------------------- | --- |
| [`prompts/`](lib/prompts.md)                                    | System prompts the backend uses itself: study mind maps, Mermaid diagrams and text recognition from images. |
| [`workbench/`](lib/workbench.md)                                | Backend rules of the workbench: where its documents live on disk and which agent chats belong to each file. |
| [`addresses.py`](lib/addresses.py.md)                           | The app's ports and loopback addresses for Python code, read from `deploy/addresses.json` of its own checkout. |
| [`agent_sandbox_adapter.py`](lib/agent_sandbox_adapter.py.md)   | Lets async backend code run commands and scripts in the blocking native sandbox. |
| [`app_slots.py`](lib/app_slots.py.md)                           | Keeps a pool of warm running apps and switches one to the code of whichever worktree claims it. |
| [`architecture_service.py`](lib/architecture_service.py.md)     | Applies edits to a project's architecture diagram, checks them and saves them, retrying when another edit came first. |
| [`architecture_workspace.py`](lib/architecture_workspace.py.md) | Reads and saves a project's architecture diagram files, from the database or from a linked repository on disk. |
| [`asset_store.py`](lib/asset_store.py.md)                       | Stores one user's binary files (uploads, PDFs, drawings, parsed output) in PostgreSQL. |
| [`async_utils.py`](lib/async_utils.py.md)                       | Helper for async code: take a lock per key, so work on the same thing runs one after another. |
| [`atomic_write.py`](lib/atomic_write.py.md)                     | Replaces a file on disk in one step, so readers never see half-written content. |
| [`attachment_materialize.py`](lib/attachment_materialize.py.md) | Keeps each user's shared PDF library: the PDFs, their extracted markdown and images, and the Nextcloud copy. |
| [`attachments.py`](lib/attachments.py.md)                       | Handles files attached to chats: uploads, their parsed text, and mounted files and project PDFs referenced in place. |
| [`background.py`](lib/background.py.md)                         | Periodic background work of the backend: how a job repeats, and how all jobs start and stop together. |
| [`c4_service.py`](lib/c4_service.py.md)                         | Client for the local diagram service that parses, lays out and edits LikeC4 architecture files. |
| [`canvas_store.py`](lib/canvas_store.py.md)                     | Saves edits to drawing canvases so that several devices can work on the same canvas at once. |
| [`changes.py`](lib/changes.py.md)                               | Records what changed in each user's data, so that the user's other devices can catch up. |
| [`chat_cleanup.py`](lib/chat_cleanup.py.md)                     | Cleans up after deleted chats: their uploads, derived data and sandbox state. |
| [`chat_store.py`](lib/chat_store.py.md)                         | Stores all chats and does everything to them: save, delete, move, branch, merge, list and search. |
| [`claude_accounts.py`](lib/claude_accounts.py.md)               | The owner's Claude subscriptions, of which Pi uses one at a time. |
| [`clock.py`](lib/clock.py.md)                                   | Gives the current UTC time as an ISO 8601 text. |
| [`completions.py`](lib/completions.py.md)                       | Sends the backend's own model calls through the local model gateway, streaming or not. |
| [`data_store.py`](lib/data_store.py.md)                         | Defines the storage contract for the app's files: what a store must offer, its errors and its key rules. |
| [`database_copy.py`](lib/database_copy.py.md)                   | Copies a PostgreSQL database under a new name on the same server, for previews that work on real data. |
| [`db_schema.py`](lib/db_schema.py.md)                           | Brings the PostgreSQL schema up to date by applying the numbered SQL files in `db/schema`. |
| [`decision_asks.py`](lib/decision_asks.py.md)                   | Stores questions agents put to the owner and decisions they took for them, and delivers the owner's replies. |
| [`disk_files.py`](lib/disk_files.py.md)                         | Creates and overwrites files in the user's mounted folders and tells their other devices about it. |
| [`document_library.py`](lib/document_library.py.md)             | Tells app-owned documents from external files by their path and describes a document for the API. |
| [`document_service.py`](lib/document_service.py.md)             | Writes, moves and renames notes and project documents while keeping every reference to them intact. |
| [`engine.py`](lib/engine.py.md)                                 | The backend's only client of the agent engine: creates, drives, lists and streams agent threads through genai-host. |
| [`extract_queue.py`](lib/extract_queue.py.md)                   | Background queue that extracts the text and images of PDFs with MinerU, one at a time. |
| [`factory_changes.py`](lib/factory_changes.py.md)               | Watches the agent factory's state on disk and notifies listeners when it changes, so the interface need not poll. |
| [`factory_cli.py`](lib/factory_cli.py.md)                       | Runs the agent factory's actions for the backend by calling its command line tool. |
| [`factory_images.py`](lib/factory_images.py.md)                 | Stores images attached to a factory task or message where the coding agent can open them. |
| [`factory_preview.py`](lib/factory_preview.py.md)               | Starts and checks previews of a factory task's code and of the commit a wave's final review looks at. |
| [`factory_revert.py`](lib/factory_revert.py.md)                 | Reverts a merged factory task's commit in its repository, so deleting the task also removes its code. |
| [`factory_sessions.py`](lib/factory_sessions.py.md)             | Background job that turns agent sessions started in the terminal into the owner's threads in the app. |
| [`factory_supervisors.py`](lib/factory_supervisors.py.md)       | Which sessions started a factory wave: the app calls them supervisors. |
| [`factory_task_code.py`](lib/factory_task_code.py.md)           | Finds a factory task's current code and computes its diff or exports it, without touching the task's worktree. |
| [`factory_workspaces.py`](lib/factory_workspaces.py.md)         | Client of the factory's `workspaces.*` actions (contract factory-workspaces): one typed function per action the backend… |
| [`file_lock.py`](lib/file_lock.py.md)                           | Locks held across processes: production runs several backend workers, which no lock in memory excludes from each other. |
| [`file_roots.py`](lib/file_roots.py.md)                         | Guards and serves access to the folders a user has mounted: listing, reading, writing and renaming their files. |
| [`file_roots_repository.py`](lib/file_roots_repository.py.md)   | Stores which folders a user has mounted and which they unmounted, as database rows per user. |
| [`file_search.py`](lib/file_search.py.md)                       | Fuzzy search over the names and paths of every file-root file, for clients too slow to load and rank the whole list. |
| [`file_walk.py`](lib/file_walk.py.md)                           | Lists the files of a folder for the file tree and picker, leaving out git-ignored files, build output and app internals. |
| [`file_watch.py`](lib/file_watch.py.md)                         | Watches a changeable set of files and folders on disk and reports each changed path live. |
| [`genai_host.py`](lib/genai_host.py.md)                         | The backend's client for genai-host, the companion service that runs model calls, agent threads and agent tools. |
| [`git.py`](lib/git.py.md)                                       | The common way to run git commands, with a timeout and one error type, and to snapshot a folder's files as a tree. |
| [`git_diff.py`](lib/git_diff.py.md)                             | Computes a folder's uncommitted git changes for the diff viewer: changed files, line counts, patches and both versions. |
| [`git_worktree.py`](lib/git_worktree.py.md)                     | Clones git repositories and manages their worktrees and branches in a fixed folder layout under the home directory. |
| [`host_access.py`](lib/host_access.py.md)                       | Decides which host files privileged logins may open outside their mounted folders: the home directory minus secrets. |
| [`identity_store.py`](lib/identity_store.py.md)                 | Maps a trusted login name to its database user and keeps track of the user's browser devices. |
| [`image_paths.py`](lib/image_paths.py.md)                       | Loads the images a user uploaded to a chat so they can be sent along with a prompt. |
| [`json_docs.py`](lib/json_docs.py.md)                           | Reads and writes JSON documents in the app's data store, with revisions and small listing metadata. |
| [`json_io.py`](lib/json_io.py.md)                               | Defines how the app writes and parses its stored JSON documents. |
| [`jupyter.py`](lib/jupyter.py.md)                               | Runs a private Jupyter Server with one kernel per notebook and controls what the browser may reach of it. |
| [`jupyter_service.py`](lib/jupyter_service.py.md)               | The web backend's client for the separate Jupyter service that runs notebook kernels. |
| [`latex.py`](lib/latex.py.md)                                   | Builds PDFs from LaTeX files and works out which main document a file of a LaTeX project belongs to. |
| [`latex_references.py`](lib/latex_references.py.md)             | Updates the references in a LaTeX project's sources after one of its files was renamed. |
| [`latex_templates.py`](lib/latex_templates.py.md)               | Loads the LaTeX template sets that new documents and presentation slides are made from. |
| [`llm_json.py`](lib/llm_json.py.md)                             | Pulls the JSON object out of a model's answer that wraps it in code fences or prose. |
| [`login_sync.py`](lib/login_sync.py.md)                         | Pi's logins, the same on every host of the network: the newest login of a provider wins. |
| [`machine_settings.py`](lib/machine_settings.py.md)             | This machine's settings for Python code: the values of `packages/machine-settings`, asked through its shell reader. |
| [`machines.py`](lib/machines.py.md)                             | The machines whose compute this gigachad may use, and the choice of one for a task. |
| [`mime.py`](lib/mime.py.md)                                     | Guesses the content type of a file from its name and lists which file endings count as images. |
| [`mineru.py`](lib/mineru.py.md)                                 | Converts a PDF into Markdown with its images by running the MinerU extraction tool. |
| [`model_provider_store.py`](lib/model_provider_store.py.md)     | Stores the user's editable list of model providers, the default models and the order of the model selector's tabs. |
| [`naming.py`](lib/naming.py.md)                                 | Turns titles into short slugs and checks that a name is safe as a single folder or file name. |
| [`neovim_rpc.py`](lib/neovim_rpc.py.md)                         | Minimal client for talking to a running Neovim over its RPC socket, in both directions |
| [`neovim_session.py`](lib/neovim_session.py.md)                 | Runs the Neovim behind the app's embedded editor: its terminal, open documents, saving and merging |
| [`neovim_setup.lua`](lib/neovim_setup.lua.md)                   | Script run inside the embedded Neovim that ties its saves, yanks, clipboard and keys to the app |
| [`ollama_models.py`](lib/ollama_models.py.md)                   | Makes the chat models installed in the local Ollama available to chats by registering them with Pi |
| [`os_theme.py`](lib/os_theme.py.md)                             | Turns the user's system-wide colour palette file into CSS that overrides the app's built-in colours |
| [`own_threads.py`](lib/own_threads.py.md)                       | Which threads this backend may change (contract own-threads): a preview only those it created. |
| [`pi_models.py`](lib/pi_models.py.md)                           | Lists the models Pi can serve and translates the app's stored model names into the gateway's names |
| [`pi_models_json.py`](lib/pi_models_json.py.md)                 | Safely edits the provider list in Pi's model configuration file, `models.json` |
| [`pi_pastes.py`](lib/pi_pastes.py.md)                           | Stores videos pasted into an agent chat inside the session's folder so the agent can look at them |
| [`pi_session_files.py`](lib/pi_session_files.py.md)             | Reads the session files that terminal Pi and OMP leave on disk, to list and show them in the app. |
| [`plan_starts.py`](lib/plan_starts.py.md)                       | Background job that has the agent factory resume missed work: approved plans and the explaining of findings. |
| [`plugin_runner.py`](lib/plugin_runner.py.md)                   | Runs a plugin's server code in its project's own Python if it has one, and checks a plugin from the command line |
| [`plugin_service.py`](lib/plugin_service.py.md)                 | Connects each backend worker to the one shared service that runs the project plugins |
| [`plugins.py`](lib/plugins.py.md)                               | Finds the plugins of each project and starts, watches and stops the processes behind them |
| [`postgres_data_store.py`](lib/postgres_data_store.py.md)       | Stores a user's documents in PostgreSQL behind the app's file-like storage interface |
| [`postgres_pool.py`](lib/postgres_pool.py.md)                   | Keeps the pool of PostgreSQL connections a backend process shares, and listens to notification channels beside it |
| [`preview_cleanup.py`](lib/preview_cleanup.py.md)               | Background job that stops idle live previews and removes those of finished workspaces, removed tasks and old age |
| [`preview_plans.py`](lib/preview_plans.py.md)                   | Feed a running preview with the owner's present plans, so that the plan graph is judged in the real app. |
| [`preview_runtime.py`](lib/preview_runtime.py.md)               | Shared machinery of all previews: configuration, ports, processes, throwaway databases, state files and locks. |
| [`process_owner.py`](lib/process_owner.py.md)                   | Decides what programs the backend starts for a user inherit from it, and ends those it marked as its own |
| [`project_folder.py`](lib/project_folder.py.md)                 | Which folder on disk is a project's: the one the user linked, else the mount named like the project's slug. |
| [`project_rename.py`](lib/project_rename.py.md)                 | Renames a project or moves one stored document, rewriting references to it in the app's documents in one transaction. |
| [`project_store.py`](lib/project_store.py.md)                   | Stores a user's projects: the catalog, and each project's kanban cards, open tabs, file list and linked folder. |
| [`prompt_store.py`](lib/prompt_store.py.md)                     | Stores the user's editable prompt library and expands the shared text blocks prompts include. |
| [`provider_usage.py`](lib/provider_usage.py.md)                 | Reads how much of each model provider's subscription quota is used, for the app's usage display. |
| [`pty_process.py`](lib/pty_process.py.md)                       | Runs a program on a pseudo-terminal, so a shell or terminal app can be driven from the backend. |
| [`reasoning_levels.py`](lib/reasoning_levels.py.md)             | Tells which reasoning effort levels a model accepts and turns a chosen level into request arguments. |
| [`references.py`](lib/references.py.md)                         | Works out which stored files are still used, and deletes derived data once a delete leaves it unused. |
| [`repository_index.py`](lib/repository_index.py.md)             | Keeps the list of folders on the host where a coding session may start. |
| [`research.py`](lib/research.py.md)                             | Runs a deep web research job with GPT-Researcher and returns its report, sources and cost. |
| [`sandbox_plot.py`](lib/sandbox_plot.py.md)                     | Draws interactive charts for a chat by letting a model write a plot script and running it in a sandbox. |
| [`sandbox_service.py`](lib/sandbox_service.py.md)               | Runs agent tasks and scripts in an isolated sandbox and keeps each chat's workspace between runs. |
| [`sandbox_store.py`](lib/sandbox_store.py.md)                   | Stores the JSON records of a chat's sandbox: its runs, workspace manifests and which manifest is current. |
| [`secret_allow_list.py`](lib/secret_allow_list.py.md)           | Reads the owner's list of secrets that agent tools may use by name without asking. |
| [`settings_sync.py`](lib/settings_sync.py.md)                   | The user's selections, kept the same on every host of the network: settings, model catalog and defaults, system prompts. |
| [`share_links.py`](lib/share_links.py.md)                       | Creates, checks and revokes secret links that give anyone holding them access to one stored item. |
| [`storage_namespace.py`](lib/storage_namespace.py.md)           | Defines the key layout under which the app stores chats, projects, attachments, PDFs and sandbox data. |
| [`synctex.py`](lib/synctex.py.md)                               | Jumps between a spot in a built PDF and the LaTeX source line that produced it, in both directions. |
| [`tex_source.py`](lib/tex_source.py.md)                         | Text helpers for LaTeX sources: find the slide around a line, place a new slide, fill an image placeholder. |
| [`text_merge.py`](lib/text_merge.py.md)                         | Merges two edited versions of a text with their original, and decides what a save made from an older text stores. |
| [`thread_configs.py`](lib/thread_configs.py.md)                 | Stores each agent thread's role and the settings in which it differs from the defaults. |
| [`thread_imports.py`](lib/thread_imports.py.md)                 | Serves agent threads that were once imported from old Pi and OMP session files on disk. |
| [`thread_owners.py`](lib/thread_owners.py.md)                   | Records which user owns which agent thread and answers every ownership check. |
| [`thread_secrets.py`](lib/thread_secrets.py.md)                 | Handles secrets an agent asks the user for: stores the requests and fetches the answered values. |
| [`thread_sends.py`](lib/thread_sends.py.md)                     | Sends a user's message or harness command to an agent thread, first settling what must happen before its turn. |
| [`thread_shell.py`](lib/thread_shell.py.md)                     | Runs the shell commands a user types with `!` or `!!` in an agent thread and records their output. |
| [`thread_tool_status.py`](lib/thread_tool_status.py.md)         | Keeps the status lines that agents' tool servers show in a thread and passes on their one-time notices. |
| [`thread_ui_parts.py`](lib/thread_ui_parts.py.md)               | Stores tool output that agent threads show to people only, such as widgets, notices and command output. |
| [`thread_workspaces.py`](lib/thread_workspaces.py.md)           | Ties agent threads to their own git worktree and guides it through sync, review, merge and end. |
| [`tool_context.py`](lib/tool_context.py.md)                     | Defines what a built-in chat tool receives with each call: request settings, models and conversation. |
| [`toolcalling.py`](lib/toolcalling.py.md)                       | Runs a chat turn in which the model may call at most one tool and then answers with its result. |
| [`tools.py`](lib/tools.py.md)                                   | Defines the chat's built-in tools: web search, deep research, charts, diagrams, mind maps, OCR, workspace agent. |
| [`ttl_cache.py`](lib/ttl_cache.py.md)                           | A small in-memory cache that keeps one computed value for a fixed number of seconds. |
| [`upstream.py`](lib/upstream.py.md)                             | Shared HTTP client for the backend's calls to other services such as genai-host, C4 and the repo-map explorer. |
| [`usage_report.py`](lib/usage_report.py.md)                     | Collects token usage and cost from all coding agents' session files and builds the usage dashboard's report. |
| [`usage_sync.py`](lib/usage_sync.py.md)                         | Copies the token usage records of the user's other hosts, so the usage dashboard counts every machine. |
| [`user_settings.py`](lib/user_settings.py.md)                   | Stores each user's app settings (theme, editor, last model, enabled tools) so they follow the user to every device. |
| [`user_threads.py`](lib/user_threads.py.md)                     | The life of a user's agent thread: start, fork, side question, archive, delete and list. |
| [`web_search.py`](lib/web_search.py.md)                         | Web search for chats: fetches citable evidence for a query from the Brave search API. |
| [`wiki_links.py`](lib/wiki_links.py.md)                         | Converts Obsidian-style wiki links and embeds in Markdown into standard links and images the app can open. |
| [`workspace_follow_ups.py`](lib/workspace_follow_ups.py.md)     | Background driver that carries an agent workspace's review and merge through to the end without the user stepping in. |
| [`workspace_preview.py`](lib/workspace_preview.py.md)           | Runs a live preview of an agent's workspace, so its edits show in a running copy of the app at once. |

## Entry points

- [`src/lib/app_slots.py`](lib/app_slots.py.md) — Command line for app slots (claim, refresh, release, visit, status, maintain), run by `factory/preview.sh app`
- [`src/lib/db_schema.py`](lib/db_schema.py.md) — Command line for the database schema: `status` and `upgrade`
- [`src/lib/factory_preview.py`](lib/factory_preview.py.md) — Review preview command the factory runs: python -m lib.factory_preview review-start|review-stop
- [`src/lib/jupyter.py`](lib/jupyter.py.md) — Notebook kernels: the host object the Jupyter service process runs
- [`src/lib/references.py`](lib/references.py.md) — Command `python -m lib.references --dry-run`: lists unused stored data per user

## Imports from

- [`src/`](../src.md)

## Imported by

- [`scripts/`](../scripts.md)
- [`src/backend/`](backend.md)
- [`src/backend/routes/`](backend/routes.md)
- [`templates/latex/`](../templates/latex.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileRoots`](lib/file_roots.py.md#interface-FileRoots) | class | ×15 | ×69 | All access to the user's file-root roots goes through this class. | `src/lib/file_roots.py:85-325` |
| [`get_postgres_pool`](lib/postgres_pool.py.md#interface-get_postgres_pool) | function | ×11 | ×35 | Return the process-wide connection pool for Postgres storage. | `src/lib/postgres_pool.py:21-33` |
| [`AssetStore`](lib/asset_store.py.md#interface-AssetStore) | class | ×9 | ×28 | A binary asset store permanently scoped to one authenticated user. | `src/lib/asset_store.py:51-186` |
| [`UpstreamUnavailable`](lib/upstream.py.md#interface-UpstreamUnavailable) | class | ×9 | ×9 | The upstream service does not answer. | `src/lib/upstream.py:25-26` |
| [`ProjectStore`](lib/project_store.py.md#interface-ProjectStore) | class | ×8 | ×32 | Owns all project-catalog reads/writes, slug generation, kanban CRUD, and tab management. | `src/lib/project_store.py:103-482` |
| [`UpstreamRequestFailed`](lib/upstream.py.md#interface-UpstreamRequestFailed) | class | ×6 | ×7 | The upstream service refused the request, `status` and `message` are its own. | `src/lib/upstream.py:33-38` |
| [`DataStore`](lib/data_store.py.md#interface-DataStore) | class | ×5 | ×26 | Key-addressed byte store. A stale `expected` revision raises StorageConflictError, as does `ABSENT` for a key that is… | `src/lib/data_store.py:68-112` |
| [`DiskFiles`](lib/disk_files.py.md#interface-DiskFiles) | class | ×5 | ×8 | Creates and overwrites files under the file roots and records the change. | `src/lib/disk_files.py:23-68` |
| [`InvalidStorageKey`](lib/data_store.py.md#interface-InvalidStorageKey) | class | ×5 | ×6 | A caller supplied an absolute or traversal-containing storage key. | `src/lib/data_store.py:33-34` |
| [`StorageConflictError`](lib/data_store.py.md#interface-StorageConflictError) | class | ×5 | ×8 | A file changed after the caller read the revision it is trying to save. | `src/lib/data_store.py:25-26` |
| [`StorageNotFoundError`](lib/data_store.py.md#interface-StorageNotFoundError) | class | ×5 | ×10 | A requested storage key does not exist. | `src/lib/data_store.py:29-30` |
| [`ThreadImports`](lib/thread_imports.py.md#interface-ThreadImports) | class | ×5 | ×6 | The `imported_threads` record of every user; ownership stays with `lib.thread_owners`. | `src/lib/thread_imports.py:66-104` |
| [`ThreadNotOwned`](lib/thread_owners.py.md#interface-ThreadNotOwned) | class | ×5 | ×8 | The user does not own the thread, or no such thread is registered. | `src/lib/thread_owners.py:85-86` |
| [`ThreadOwners`](lib/thread_owners.py.md#interface-ThreadOwners) | class | ×5 | ×10 | One user's view of thread ownership. | `src/lib/thread_owners.py:119-273` |
| [`ArchitectureStore`](lib/architecture_workspace.py.md#interface-ArchitectureStore) | class | ×4 | ×11 | Reads and commits the workspace rooted at one location of *files*. | `src/lib/architecture_workspace.py:164-258` |
| [`GitError`](lib/git.py.md#interface-GitError) | class | ×4 | ×4 | A git command failed, with git's own message (or the timeout/OS error). | `src/lib/git.py:49-50` |
| [`ModelProviderStore`](lib/model_provider_store.py.md#interface-ModelProviderStore) | class | ×4 | ×7 | Persists the editable provider catalog, defaults and tab order in the ``model`` namespace. | `src/lib/model_provider_store.py:164-247` |
| [`UpstreamContractError`](lib/upstream.py.md#interface-UpstreamContractError) | class | ×4 | ×6 | The upstream service answered with a shape the adapter does not know. | `src/lib/upstream.py:29-30` |
| [`UserScope`](lib/changes.py.md#interface-UserScope) | class | ×4 | ×20 | One authenticated user (and the device acting for them) over the shared connection pool. | `src/lib/changes.py:29-63` |
| [`ArchitectureError`](lib/architecture_workspace.py.md#interface-ArchitectureError) | class | ×3 | ×3 | A request the workspace cannot honour. | `src/lib/architecture_workspace.py:50-51` |
| [`CanvasMutationStore`](lib/canvas_store.py.md#interface-CanvasMutationStore) | class | ×3 | ×9 | Serialize one user's canvas mutations and materialize them atomically. | `src/lib/canvas_store.py:274-361` |
| [`ChatCleanup`](lib/chat_cleanup.py.md#interface-ChatCleanup) | class | ×3 | ×6 | Runs a chat-deleting store call, then releases what it deleted and clears each deleted chat's sandbox state. | `src/lib/chat_cleanup.py:13-39` |
| [`ContractModel`](lib/genai_host.py.md#interface-ContractModel) | class | ×3 | ×54 | genai-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes). | `src/lib/genai_host.py:88-91` |
| [`PluginNotFound`](lib/plugins.py.md#interface-PluginNotFound) | class | ×3 | ×4 | No such plugin, or it has no page. | `src/lib/plugins.py:56-57` |
| [`PreviewError`](lib/preview_runtime.py.md#interface-PreviewError) | class | ×3 | ×3 | A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why. | `src/lib/preview_runtime.py:99-100` |
| [`References`](lib/references.py.md#interface-References) | class | ×3 | ×6 | One user's references, and the release of derived data nothing uses any more. | `src/lib/references.py:299-510` |
| [`Relocate`](lib/document_service.py.md#interface-Relocate) | constant | ×3 | ×5 |  | `src/lib/document_service.py:45` |
| [`TextMergeConflict`](lib/text_merge.py.md#interface-TextMergeConflict) | class | ×3 | ×3 | Both sides changed the same lines, or a file that is never merged. | `src/lib/text_merge.py:27-28` |
| [`TextMergeError`](lib/text_merge.py.md#interface-TextMergeError) | class | ×3 | ×3 | `git` is missing or `git merge-file` failed. | `src/lib/text_merge.py:23-24` |
| [`WorkspaceEnded`](lib/thread_workspaces.py.md#interface-WorkspaceEnded) | class | ×3 | ×8 | The thread's workspace ended and no turn or `!` command can start now; the message says why. | `src/lib/thread_workspaces.py:160-161` |
| [`is_foreign_thread`](lib/own_threads.py.md#interface-is_foreign_thread) | function | ×3 | ×3 | Whether this process is a preview that did not create the thread. | `src/lib/own_threads.py:19-30` |
| [`stop_owned`](lib/process_owner.py.md#interface-stop_owned) | function | ×3 | ×3 | SIGKILL what is left of this process's marked children and their descendants, for its end, return their pids. | `src/lib/process_owner.py:141-144` |
| [`validate_key`](lib/data_store.py.md#interface-validate_key) | function | ×3 | ×3 | Normalize a logical key and reject paths outside the storage root. | `src/lib/data_store.py:147-164` |
| [`ArchitectureNotFound`](lib/architecture_workspace.py.md#interface-ArchitectureNotFound) | class | ×2 | ×2 | The project has no architecture workspace yet. | `src/lib/architecture_workspace.py:54-55` |
| [`Asset`](lib/asset_store.py.md#interface-Asset) | class | ×2 | ×3 |  | `src/lib/asset_store.py:40-48` |
| [`AttachResult`](lib/attachments.py.md#interface-AttachResult) | class | ×2 | ×6 |  | `src/lib/attachments.py:37-45` |
| [`CanvasBatch`](lib/canvas_store.py.md#interface-CanvasBatch) | class | ×2 | ×5 |  | `src/lib/canvas_store.py:86-96` |
| [`ChatStore`](lib/chat_store.py.md#interface-ChatStore) | class | ×2 | ×15 | Owns all chat-file reads, writes, deletes, branching, merging, and indexing. | `src/lib/chat_store.py:93-611` |
| [`DocumentNameConflict`](lib/document_service.py.md#interface-DocumentNameConflict) | class | ×2 | ×2 | Another document already has the destination name. | `src/lib/document_service.py:56-57` |
| [`DocumentNotFound`](lib/document_service.py.md#interface-DocumentNotFound) | class | ×2 | ×3 | The document is unknown, outside the scope it was named in, or not stored. | `src/lib/document_service.py:52-53` |
| [`FactoryTaskRef`](lib/factory_task_code.py.md#interface-FactoryTaskRef) | class | ×2 | ×4 | What locates a task's code. `target` is the branch it merges into, None until the task started. | `src/lib/factory_task_code.py:34-41` |
| [`FollowUpPending`](lib/thread_workspaces.py.md#interface-FollowUpPending) | class | ×2 | ×3 | The workspace has a pending follow-up: no review or landing starts until it is done. | `src/lib/thread_workspaces.py:232-236` |
| [`InvalidCanvasSnapshot`](lib/canvas_store.py.md#interface-InvalidCanvasSnapshot) | class | ×2 | ×2 | A stored canvas cannot be safely materialized as a mutation target. | `src/lib/canvas_store.py:57-58` |
| [`KernelRef`](lib/jupyter.py.md#interface-KernelRef) | class | ×2 | ×4 |  | `src/lib/jupyter.py:149-151` |
| [`KernelSpecList`](lib/jupyter.py.md#interface-KernelSpecList) | class | ×2 | ×4 |  | `src/lib/jupyter.py:144-146` |
| [`MachinesFileInvalid`](lib/machines.py.md#interface-MachinesFileInvalid) | class | ×2 | ×4 | The machines file does not parse. | `src/lib/machines.py:109-110` |
| [`NOTE`](lib/storage_namespace.py.md#interface-NOTE) | constant | ×2 | ×2 |  | `src/lib/storage_namespace.py:17` |
| [`NoThreadWorkspace`](lib/thread_workspaces.py.md#interface-NoThreadWorkspace) | class | ×2 | ×5 | The thread works in no workspace. | `src/lib/thread_workspaces.py:156-157` |
| [`NoticeLevel`](lib/thread_tool_status.py.md#interface-NoticeLevel) | constant | ×2 | ×2 |  | `src/lib/thread_tool_status.py:38` |
| [`PLOTLY_MEDIA_TYPE`](lib/sandbox_service.py.md#interface-PLOTLY_MEDIA_TYPE) | constant | ×2 | ×2 |  | `src/lib/sandbox_service.py:54` |
| [`Plugin`](lib/plugins.py.md#interface-Plugin) | class | ×2 | ×4 |  | `src/lib/plugins.py:65-72` |
| [`PluginFailed`](lib/plugins.py.md#interface-PluginFailed) | class | ×2 | ×3 | The plugin's own failure: its server does not start or ended, its page does not compile, its action raised. | `src/lib/plugins.py:60-61` |
| [`PromptStore`](lib/prompt_store.py.md#interface-PromptStore) | class | ×2 | ×3 | Reads, resolves, and manages stored prompt definitions. The library is read on first use. | `src/lib/prompt_store.py:69-175` |
| [`SandboxService`](lib/sandbox_service.py.md#interface-SandboxService) | class | ×2 | ×4 | Architecture & Behavior. | `src/lib/sandbox_service.py:170-514` |
| [`SecretReferenceRefused`](lib/thread_secrets.py.md#interface-SecretReferenceRefused) | class | ×2 | ×2 | A reference that cannot be used: malformed, of another scheme, or not resolvable now. | `src/lib/thread_secrets.py:61-62` |
| [`SecretRequestNotFound`](lib/thread_secrets.py.md#interface-SecretRequestNotFound) | class | ×2 | ×2 | No such request for the thread, or it is not in the state the operation needs. | `src/lib/thread_secrets.py:53-54` |
| [`ShareLinks`](lib/share_links.py.md#interface-ShareLinks) | class | ×2 | ×5 | The owner's side: create, inspect and revoke the links of their own resources. | `src/lib/share_links.py:96-131` |
| [`TaskCodeUnavailable`](lib/factory_task_code.py.md#interface-TaskCodeUnavailable) | class | ×2 | ×2 | The task's code or its base cannot be found any more (or yet). | `src/lib/factory_task_code.py:44-45` |
| [`TaskDiff`](lib/factory_task_code.py.md#interface-TaskDiff) | class | ×2 | ×2 | *files* are all changed files, *omitted* those of them that `diff` leaves out to stay within its size limit. | `src/lib/factory_task_code.py:66-74` |
| [`ThreadConfig`](lib/thread_configs.py.md#interface-ThreadConfig) | class | ×2 | ×4 | A thread's role (file `roles/&lt;role>.role.md`) and its deviations. | `src/lib/thread_configs.py:67-73` |
| [`ThreadSecrets`](lib/thread_secrets.py.md#interface-ThreadSecrets) | class | ×2 | ×4 | The secret requests of every thread; callers check thread ownership themselves (`lib.thread_owners`). | `src/lib/thread_secrets.py:85-234` |
| [`ThreadToolStatus`](lib/thread_tool_status.py.md#interface-ThreadToolStatus) | class | ×2 | ×5 | Every thread's tool-server status lines and notices; callers check thread ownership themselves. | `src/lib/thread_tool_status.py:61-110` |
| [`ThreadUiParts`](lib/thread_ui_parts.py.md#interface-ThreadUiParts) | class | ×2 | ×4 | The UI-only parts of every thread; callers check thread ownership themselves (`lib.thread_owners`). | `src/lib/thread_ui_parts.py:69-169` |
| [`ToolNotice`](lib/thread_tool_status.py.md#interface-ToolNotice) | class | ×2 | ×2 | A notice of a thread's tool server; `notice_id` is unique per notice, `action` harness-bridge's `NoticeAction`. | `src/lib/thread_tool_status.py:50-58` |
| [`UiPart`](lib/thread_ui_parts.py.md#interface-UiPart) | class | ×2 | ×2 | One tool call's output for people. | `src/lib/thread_ui_parts.py:47-53` |
| [`UserSettingsStore`](lib/user_settings.py.md#interface-UserSettingsStore) | class | ×2 | ×5 | One user's settings. | `src/lib/user_settings.py:73-93` |
| [`WorkspaceBusy`](lib/thread_workspaces.py.md#interface-WorkspaceBusy) | class | ×2 | ×3 | The workspace's state allows no review or merge now; the message names the state. | `src/lib/thread_workspaces.py:191-195` |
| [`database_url`](lib/db_schema.py.md#interface-database_url) | function | ×2 | ×3 | Return an explicit URL or the required runtime configuration value. | `src/lib/db_schema.py:40-47` |
| [`forwardable_headers`](lib/upstream.py.md#interface-forwardable_headers) | function | ×2 | ×2 | *headers* of a proxied message without the hop-by-hop fields and the lowercase names in *dropped*. | `src/lib/upstream.py:63-66` |
| [`is_neovim_installed`](lib/neovim_session.py.md#interface-is_neovim_installed) | function | ×2 | ×2 | `nvim` on PATH and a config (under `XDG_CONFIG_HOME`) to load. | `src/lib/neovim_session.py:91-94` |
| [`is_project_document`](lib/references.py.md#interface-is_project_document) | function | ×2 | ×2 |  | `src/lib/references.py:157-159` |
| [`kind_of`](lib/attachments.py.md#interface-kind_of) | function | ×2 | ×5 | What an attachment is, by *mime* when given, else by the suffix of *name* alone. | `src/lib/attachments.py:64-73` |
| [`reap_orphans`](lib/process_owner.py.md#interface-reap_orphans) | function | ×2 | ×2 | SIGKILL the processes of this user whose owner no longer runs (left behind by an earlier backend), return their pids. | `src/lib/process_owner.py:147-149` |
| [`sync_pdf`](lib/attachments.py.md#interface-sync_pdf) | function | ×2 | ×3 | Sync a PDF into the shared library and queue its extraction, returning the parsed markdown when already cached. | `src/lib/attachments.py:76-82` |
| [`task_diff`](lib/factory_task_code.py.md#interface-task_diff) | function | ×2 | ×2 | The task's code against its base, lockfiles last. A diff over the limit leaves out whole files. | `src/lib/factory_task_code.py:181-197` |
| [`under`](lib/document_service.py.md#interface-under) | function | ×2 | ×3 | Whether *key* is *prefix* itself or lies below it. | `src/lib/document_service.py:68-70` |
| [`Access`](lib/share_links.py.md#interface-Access) | constant | ×1 | ×3 |  | `src/lib/share_links.py:34` |
| [`AccountRefused`](lib/claude_accounts.py.md#interface-AccountRefused) | class | ×1 | ×1 | The change is not possible with the logins as they are; the text says why. | `src/lib/claude_accounts.py:57-58` |
| [`AccountUnknown`](lib/claude_accounts.py.md#interface-AccountUnknown) | class | ×1 | ×1 | No parked login has this name. | `src/lib/claude_accounts.py:53-54` |
| [`AgentSandboxRunnerAdapter`](lib/agent_sandbox_adapter.py.md#interface-AgentSandboxRunnerAdapter) | class | ×1 | ×1 | Bridge one application-lifetime native sandbox into asyncio. | `src/lib/agent_sandbox_adapter.py:21-37` |
| [`AllowListRefused`](lib/secret_allow_list.py.md#interface-AllowListRefused) | class | ×1 | ×2 | The allow-list file is shared with group or others, or holds a malformed line or a repeated name. | `src/lib/secret_allow_list.py:27-28` |
| [`AnswerRequest`](lib/decision_asks.py.md#interface-AnswerRequest) | class | ×1 | ×1 | Exactly one of `option` (an index into the ask's options) or `text` (the owner's own answer). | `src/lib/decision_asks.py:132-144` |
| [`Ask`](lib/decision_asks.py.md#interface-Ask) | class | ×1 | ×7 |  | `src/lib/decision_asks.py:153-164` |
| [`BackgroundJobs`](lib/background.py.md#interface-BackgroundJobs) | class | ×1 | ×2 | The jobs that run for the backend's lifetime. | `src/lib/background.py:37-51` |
| [`C4Model`](lib/c4_service.py.md#interface-C4Model) | class | ×1 | ×2 | The model as the UI draws it; only its parse errors are read here, the rest passes through to the browser as is. | `src/lib/c4_service.py:35-40` |
| [`C4ServiceUnavailable`](lib/c4_service.py.md#interface-C4ServiceUnavailable) | class | ×1 | ×1 | The C4 service is not running or failed internally. | `src/lib/c4_service.py:23-24` |
| [`CanvasMutation`](lib/canvas_store.py.md#interface-CanvasMutation) | class | ×1 | ×1 |  | `src/lib/canvas_store.py:66-82` |
| [`CanvasNotFound`](lib/canvas_store.py.md#interface-CanvasNotFound) | class | ×1 | ×1 | The authenticated user does not own the requested canvas snapshot. | `src/lib/canvas_store.py:53-54` |
| [`Change`](lib/architecture_service.py.md#interface-Change) | class | ×1 | ×5 | Operations over the workspace sources, or over ``edit(sources)`` (hand edits, deletions). | `src/lib/architecture_service.py:27-40` |
| [`ChatFileNotFound`](lib/workbench/chats.py.md#interface-ChatFileNotFound) | class | ×1 | ×1 | No file or stored canvas lives at the path. | `src/lib/workbench/chats.py:48-49` |
| [`ChatList`](lib/workbench/chats.py.md#interface-ChatList) | class | ×1 | ×1 | The file's link and its linked threads the user owns and the engine still has, unarchived, in link order. | `src/lib/workbench/chats.py:84-88` |
| [`ChatThreadNotFound`](lib/workbench/chats.py.md#interface-ChatThreadNotFound) | class | ×1 | ×1 | The thread asked for by id is not the user's, or the engine lost it. | `src/lib/workbench/chats.py:52-53` |
| [`ChatUploads`](lib/attachments.py.md#interface-ChatUploads) | class | ×1 | ×3 | The files uploaded into one chat. A filename that would escape the chat's prefix raises InvalidStorageKey. | `src/lib/attachments.py:125-244` |
| [`ClaudeAccounts`](lib/claude_accounts.py.md#interface-ClaudeAccounts) | class | ×1 | ×1 |  | `src/lib/claude_accounts.py:48-50` |
| [`ClipboardError`](lib/neovim_session.py.md#interface-ClipboardError) | class | ×1 | ×1 | The clipboard could not be read, Neovim shows the message. | `src/lib/neovim_session.py:126-127` |
| [`DecidedEntry`](lib/decision_asks.py.md#interface-DecidedEntry) | class | ×1 | ×5 |  | `src/lib/decision_asks.py:198-205` |
| [`Deviations`](lib/thread_configs.py.md#interface-Deviations) | class | ×1 | ×2 | A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`. | `src/lib/thread_configs.py:41-64` |
| [`DocumentChats`](lib/workbench/chats.py.md#interface-DocumentChats) | class | ×1 | ×3 | The chats of one user's workbench files. | `src/lib/workbench/chats.py:101-196` |
| [`DocumentScope`](lib/document_service.py.md#interface-DocumentScope) | class | ×1 | ×6 | The notes collection (empty slug) or one project's documents: where its files are stored and how they are referenced. | `src/lib/document_service.py:74-134` |
| [`EVENT_KEYS`](lib/changes.py.md#interface-EVENT_KEYS) | constant | ×1 | ×1 |  | `src/lib/changes.py:19` |
| [`Entity`](lib/canvas_store.py.md#interface-Entity) | constant | ×1 | ×1 |  | `src/lib/canvas_store.py:37` |
| [`Entry`](lib/data_store.py.md#interface-Entry) | class | ×1 | ×2 | Listing item. `size` and `revision` are None for directories, `modified` (last write) is set for files where it is… | `src/lib/data_store.py:49-55` |
| [`FactoryCallError`](lib/factory_cli.py.md#interface-FactoryCallError) | class | ×1 | ×1 | The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence, `detail`… | `src/lib/factory_cli.py:51-59` |
| [`FactoryChanges`](lib/factory_changes.py.md#interface-FactoryChanges) | class | ×1 | ×3 | The shared watch of the factory's state: `listen` registers a callback run once per notice on the event loop. | `src/lib/factory_changes.py:219-352` |
| [`FactoryPluginMissing`](lib/factory_cli.py.md#interface-FactoryPluginMissing) | class | ×1 | ×1 | No factory CLI could be started: the message names the command and where the factory comes from. | `src/lib/factory_cli.py:47-48` |
| [`FileWatcher`](lib/file_watch.py.md#interface-FileWatcher) | class | ×1 | ×2 | Reports changed paths to *on_change* for one watch set that `replace` swaps as a whole. | `src/lib/file_watch.py:131-213` |
| [`GRAPH`](lib/storage_namespace.py.md#interface-GRAPH) | constant | ×1 | ×1 |  | `src/lib/storage_namespace.py:19` |
| [`HostChoice`](lib/machines.py.md#interface-HostChoice) | class | ×1 | ×1 | A host the composer lists. `origin` is where its gigachad answers, None while it does not. | `src/lib/machines.py:183-189` |
| [`InvalidCanvasMutation`](lib/canvas_store.py.md#interface-InvalidCanvasMutation) | class | ×1 | ×1 | A mutation would violate the canvas's ID-keyed entity invariant. | `src/lib/canvas_store.py:61-62` |
| [`InvalidDocumentName`](lib/document_service.py.md#interface-InvalidDocumentName) | class | ×1 | ×1 | A rename target without a usable file name. | `src/lib/document_service.py:64-65` |
| [`Kind`](lib/share_links.py.md#interface-Kind) | constant | ×1 | ×4 |  | `src/lib/share_links.py:33` |
| [`Kind`](lib/workbench/__init__.py.md#interface-Kind) | constant | ×1 | ×5 |  | `src/lib/workbench/__init__.py:23` |
| [`LinkedSession`](lib/workbench/chats.py.md#interface-LinkedSession) | class | ×1 | ×1 | The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path. | `src/lib/workbench/chats.py:56-61` |
| [`LoginsUnreadable`](lib/login_sync.py.md#interface-LoginsUnreadable) | class | ×1 | ×1 | `auth.json` holds no JSON object right now. | `src/lib/login_sync.py:128-129` |
| [`MAX_REQUEST_TIMEOUT_SECONDS`](lib/thread_secrets.py.md#interface-MAX_REQUEST_TIMEOUT_SECONDS) | constant | ×1 | ×1 |  | `src/lib/thread_secrets.py:42` |
| [`Machine`](lib/machines.py.md#interface-Machine) | class | ×1 | ×3 | One machine; `ssh` is what follows `ssh` on the command line, None for the machine gigachad runs on. | `src/lib/machines.py:121-142` |
| [`MachineFileError`](lib/machine_settings.py.md#interface-MachineFileError) | class | ×1 | ×1 | The machine file is refused; the message names the file and, if one is at fault, the entry. | `src/lib/machine_settings.py:19-20` |
| [`MachineSettingsUnavailable`](lib/machine_settings.py.md#interface-MachineSettingsUnavailable) | class | ×1 | ×1 | The reader itself failed, e.g. without `bun` on PATH: nothing is known about the machine file. | `src/lib/machine_settings.py:23-24` |
| [`MachineStatus`](lib/machines.py.md#interface-MachineStatus) | class | ×1 | ×1 | What a machine reported just now; `problem` says why it cannot take work, the rest is then unknown or partial. | `src/lib/machines.py:154-167` |
| [`Meta`](lib/data_store.py.md#interface-Meta) | constant | ×1 | ×1 |  | `src/lib/data_store.py:18` |
| [`MutationKind`](lib/canvas_store.py.md#interface-MutationKind) | constant | ×1 | ×1 |  | `src/lib/canvas_store.py:38` |
| [`NeovimSession`](lib/neovim_session.py.md#interface-NeovimSession) | class | ×1 | ×6 | One `nvim` process in a PTY, editing temporary copies of documents. | `src/lib/neovim_session.py:200-586` |
| [`NewAsk`](lib/decision_asks.py.md#interface-NewAsk) | class | ×1 | ×1 |  | `src/lib/decision_asks.py:105-129` |
| [`NewDecided`](lib/decision_asks.py.md#interface-NewDecided) | class | ×1 | ×1 |  | `src/lib/decision_asks.py:167-177` |
| [`NoHeldMerge`](lib/thread_workspaces.py.md#interface-NoHeldMerge) | class | ×1 | ×1 | No review runs whose merge is on hold. | `src/lib/thread_workspaces.py:222-229` |
| [`NoMergePending`](lib/thread_workspaces.py.md#interface-NoMergePending) | class | ×1 | ×1 | No merge is to follow by itself, or it started already. | `src/lib/thread_workspaces.py:215-219` |
| [`NoRunner`](lib/machines.py.md#interface-NoRunner) | class | ×1 | ×1 | No machine can take the task; the message says why for each. | `src/lib/machines.py:113-114` |
| [`NotReading`](lib/thread_workspaces.py.md#interface-NotReading) | class | ×1 | ×1 | The agent asked for a worktree though it can change files where it is. | `src/lib/thread_workspaces.py:175-181` |
| [`OpenedChat`](lib/workbench/chats.py.md#interface-OpenedChat) | class | ×1 | ×1 | The thread (camelCase), the file's link, the chat's kind and folder, for a PDF its text and for LaTeX the absolute… | `src/lib/workbench/chats.py:72-81` |
| [`OutcomeState`](lib/thread_secrets.py.md#interface-OutcomeState) | constant | ×1 | ×1 |  | `src/lib/thread_secrets.py:50` |
| [`OverruleRequest`](lib/decision_asks.py.md#interface-OverruleRequest) | class | ×1 | ×1 |  | `src/lib/decision_asks.py:180-188` |
| [`PDFS`](lib/storage_namespace.py.md#interface-PDFS) | constant | ×1 | ×2 |  | `src/lib/storage_namespace.py:24` |
| [`PREVIEW_PORTS`](lib/addresses.py.md#interface-PREVIEW_PORTS) | constant | ×1 | ×1 |  | `src/lib/addresses.py:34` |
| [`ParentDiverged`](lib/chat_store.py.md#interface-ParentDiverged) | class | ×1 | ×1 | The parent chat gained pairs after the branch point, so a merge would interleave histories. | `src/lib/chat_store.py:39-40` |
| [`PathNotAllowed`](lib/workbench/chats.py.md#interface-PathNotAllowed) | class | ×1 | ×1 | The path lies outside the user's file roots. | `src/lib/workbench/chats.py:44-45` |
| [`PluginHost`](lib/plugins.py.md#interface-PluginHost) | class | ×1 | ×1 | Starts, watches and stops the servers of the plugins in use. Lives on the event loop. | `src/lib/plugins.py:326-454` |
| [`PostgresDataStore`](lib/postgres_data_store.py.md#interface-PostgresDataStore) | class | ×1 | ×2 | A document store permanently scoped to one authenticated user. | `src/lib/postgres_data_store.py:28-349` |
| [`PostgresFileRootRepository`](lib/file_roots_repository.py.md#interface-PostgresFileRootRepository) | class | ×1 | ×1 | The registry is ``vault_roots`` rows for one authenticated user. | `src/lib/file_roots_repository.py:33-91` |
| [`PostgresKeyRelocator`](lib/project_rename.py.md#interface-PostgresKeyRelocator) | class | ×1 | ×1 | Relocates stored documents of one user, rewriting every reference to them in a single Postgres transaction. | `src/lib/project_rename.py:343-402` |
| [`PostgresProjectRenamer`](lib/project_rename.py.md#interface-PostgresProjectRenamer) | class | ×1 | ×2 | Renames projects of one user in a single Postgres transaction over documents, assets and canvas mutations. | `src/lib/project_rename.py:255-340` |
| [`Preview`](lib/preview_runtime.py.md#interface-Preview) | class | ×1 | ×4 | A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail. | `src/lib/preview_runtime.py:117-122` |
| [`PreviewNotConfigured`](lib/preview_runtime.py.md#interface-PreviewNotConfigured) | class | ×1 | ×1 | The workspace's `factory.yaml` has no `preview` section. | `src/lib/preview_runtime.py:103-104` |
| [`ProfileUnavailable`](lib/login_sync.py.md#interface-ProfileUnavailable) | re-export | ×1 | ×1 | from src/lib/login_sync.py | `src/lib/claude_accounts.py:26` |
| [`ProfileUnavailable`](lib/login_sync.py.md#interface-ProfileUnavailable) | class | ×1 | ×1 | Anthropic did not say whose login this is. | `src/lib/login_sync.py:132-133` |
| [`ProjectExists`](lib/project_store.py.md#interface-ProjectExists) | class | ×1 | ×1 | A new project's directory is already taken. | `src/lib/project_store.py:30-31` |
| [`ProjectNotFound`](lib/document_service.py.md#interface-ProjectNotFound) | class | ×1 | ×1 | A project scope names a project the catalog does not have. | `src/lib/document_service.py:60-61` |
| [`PromptNameConflict`](lib/prompt_store.py.md#interface-PromptNameConflict) | class | ×1 | ×1 | Another prompt already has the slug of the new one. | `src/lib/prompt_store.py:65-66` |
| [`PtyProcess`](lib/pty_process.py.md#interface-PtyProcess) | class | ×1 | ×3 | One process in its own session on a PTY. | `src/lib/pty_process.py:58-201` |
| [`ROLE_NAME_PATTERN`](lib/thread_configs.py.md#interface-ROLE_NAME_PATTERN) | constant | ×1 | ×1 |  | `src/lib/thread_configs.py:29` |
| [`Released`](lib/references.py.md#interface-Released) | class | ×1 | ×1 | What a delete let go of, cleaned up by `References.release` once the delete committed. | `src/lib/references.py:185-205` |
| [`RemoteJupyterHost`](lib/jupyter_service.py.md#interface-RemoteJupyterHost) | class | ×1 | ×6 | `JupyterHost` in the Jupyter service, safe to call from any thread. | `src/lib/jupyter_service.py:62-161` |
| [`RemotePluginHost`](lib/plugin_service.py.md#interface-RemotePluginHost) | class | ×1 | ×1 | `PluginHost` in the plugin service. Lives on the event loop. | `src/lib/plugin_service.py:37-93` |
| [`ReviewLimitReached`](lib/thread_workspaces.py.md#interface-ReviewLimitReached) | class | ×1 | ×1 | The agent had its `MAX_REVIEWS` reviews since the user last had a say. | `src/lib/thread_workspaces.py:206-212` |
| [`RoleName`](lib/thread_configs.py.md#interface-RoleName) | constant | ×1 | ×1 |  | `src/lib/thread_configs.py:30` |
| [`Runner`](lib/machines.py.md#interface-Runner) | class | ×1 | ×1 | A reserved place on a machine: the session to run the job in. | `src/lib/machines.py:192-200` |
| [`RunnerRequest`](lib/machines.py.md#interface-RunnerRequest) | class | ×1 | ×1 | What a task needs. | `src/lib/machines.py:170-180` |
| [`SYS_OCR_TEXT_EXTRACTION`](lib/prompts/non_user_prompts.py.md#interface-SYS_OCR_TEXT_EXTRACTION) | constant | ×1 | ×1 |  | `src/lib/prompts/non_user_prompts.py:57-77` |
| [`SandboxRunner`](lib/agent_sandbox_adapter.py.md#interface-SandboxRunner) | class | ×1 | ×2 |  | `src/lib/agent_sandbox_adapter.py:15-18` |
| [`SandboxRuntimeState`](lib/sandbox_service.py.md#interface-SandboxRuntimeState) | class | ×1 | ×1 | Per-slot locks and the asset lock of this process. | `src/lib/sandbox_service.py:106-112` |
| [`SecretHandleUnusable`](lib/thread_secrets.py.md#interface-SecretHandleUnusable) | class | ×1 | ×1 | The thread's request holds no reference to fetch: still open, declined, or answered with a value. | `src/lib/thread_secrets.py:57-58` |
| [`SecretNameUnknown`](lib/secret_allow_list.py.md#interface-SecretNameUnknown) | class | ×1 | ×1 | The name is not on the allow list. | `src/lib/secret_allow_list.py:31-32` |
| [`SecretRequest`](lib/thread_secrets.py.md#interface-SecretRequest) | class | ×1 | ×1 |  | `src/lib/thread_secrets.py:70-74` |
| [`SessionsAtWork`](lib/thread_workspaces.py.md#interface-SessionsAtWork) | class | ×1 | ×1 | Sessions work in the worktree that was to be released; the message names them. | `src/lib/thread_workspaces.py:198-203` |
| [`SettingChange`](lib/settings_sync.py.md#interface-SettingChange) | class | ×1 | ×2 | A value and when it was chosen; `value` is None once it was removed, a document's value is its text. | `src/lib/settings_sync.py:79-83` |
| [`ShareGrant`](lib/share_links.py.md#interface-ShareGrant) | class | ×1 | ×10 | What a live secret grants: its owner's resource, acted on with the owner's authority. | `src/lib/share_links.py:84-88` |
| [`ShareTarget`](lib/share_links.py.md#interface-ShareTarget) | class | ×1 | ×2 | One shareable resource of a user: a document key or an asset path. | `src/lib/share_links.py:64-80` |
| [`ShareTargetNotFound`](lib/share_links.py.md#interface-ShareTargetNotFound) | class | ×1 | ×1 | The owner has no such resource to share. | `src/lib/share_links.py:38-39` |
| [`Snapshot`](lib/architecture_workspace.py.md#interface-Snapshot) | class | ×1 | ×1 | Workspace contents plus the revisions a commit must still match. | `src/lib/architecture_workspace.py:66-74` |
| [`StatusLine`](lib/thread_tool_status.py.md#interface-StatusLine) | class | ×1 | ×1 |  | `src/lib/thread_tool_status.py:42-46` |
| [`THUMBNAIL_MIME`](lib/completions.py.md#interface-THUMBNAIL_MIME) | constant | ×1 | ×1 |  | `src/lib/completions.py:190` |
| [`ThreadConfigs`](lib/thread_configs.py.md#interface-ThreadConfigs) | class | ×1 | ×3 | The configuration record of every thread; callers check thread ownership themselves. | `src/lib/thread_configs.py:76-137` |
| [`ThreadWorkspace`](lib/thread_workspaces.py.md#interface-ThreadWorkspace) | class | ×1 | ×3 | A thread's factory workspace: its branch, its folder (None once released) and its state. | `src/lib/thread_workspaces.py:307-316` |
| [`ToolContext`](lib/tool_context.py.md#interface-ToolContext) | class | ×1 | ×1 | Provide one tool call with request-owned dependencies. | `src/lib/tool_context.py:31-43` |
| [`ToolOptions`](lib/tool_context.py.md#interface-ToolOptions) | class | ×1 | ×2 | Hold the per-request settings the browser already owns. | `src/lib/tool_context.py:16-27` |
| [`UnsupportedPath`](lib/workbench/__init__.py.md#interface-UnsupportedPath) | class | ×1 | ×2 | The workbench does not work on what the path names, the message says why. | `src/lib/workbench/__init__.py:31-32` |
| [`UpstreamClient`](lib/upstream.py.md#interface-UpstreamClient) | class | ×1 | ×1 | One upstream service: its URL (from *env*, else *default*), its *label* in errors and its default timeout. | `src/lib/upstream.py:93-159` |
| [`UsageUnavailable`](lib/provider_usage.py.md#interface-UsageUnavailable) | class | ×1 | ×1 | genai-host did not answer, or answered something unreadable, and no provider has a recent report. | `src/lib/provider_usage.py:34-35` |
| [`UserSettings`](lib/user_settings.py.md#interface-UserSettings) | class | ×1 | ×5 | Every per-user setting; None means unset, the frontend's default applies. | `src/lib/user_settings.py:39-57` |
| [`View`](lib/share_links.py.md#interface-View) | constant | ×1 | ×1 |  | `src/lib/share_links.py:35` |
| [`WorkspacePreview`](lib/workspace_preview.py.md#interface-WorkspacePreview) | class | ×1 | ×2 | A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`). | `src/lib/workspace_preview.py:92-103` |
| [`WorkspaceTargets`](lib/factory_workspaces.py.md#interface-WorkspaceTargets) | class | ×1 | ×1 | The branches a workspace can fork from and land on; `current` is the checkout's own, preselected. | `src/lib/factory_workspaces.py:136-140` |
| [`_is_chat_key`](lib/chat_store.py.md#interface-_is_chat_key) | function | ×1 | ×1 | Whether the file at storage *key* is a chat. | `src/lib/chat_store.py:619-621` |
| [`_tree_meta`](lib/chat_store.py.md#interface-_tree_meta) | function | ×1 | ×1 | Tree fields, title and what the messages of a parsed chat use, stored beside it. None when *raw* is no chat. | `src/lib/chat_store.py:708-728` |
| [`address`](lib/addresses.py.md#interface-address) | function | ×1 | ×1 | The address of *entry* in one of `ADDRESS_SECTIONS`; an unknown name raises `KeyError`. | `src/lib/addresses.py:37-39` |
| [`annotation_canvas`](lib/references.py.md#interface-annotation_canvas) | function | ×1 | ×1 | The annotation canvas key of the PDF with *sha256*, created empty on first use, recording the *host* file opened with… | `src/lib/references.py:167-181` |
| [`architecture_prefix`](lib/storage_namespace.py.md#interface-architecture_prefix) | function | ×1 | ×1 | One LikeC4 workspace per project: its `.c4` sources plus `.likec4/` saved layouts. | `src/lib/storage_namespace.py:90-92` |
| [`attach_host_file`](lib/attachments.py.md#interface-attach_host_file) | function | ×1 | ×1 | A mounted *file* as a live reference: a PDF with its cached markdown, anything else with its UTF-8 text. | `src/lib/attachments.py:91-98` |
| [`attach_library_pdf`](lib/attachments.py.md#interface-attach_library_pdf) | function | ×1 | ×1 | A library PDF key (`PDFs/&lt;name>`, what older chats stored) with its cached markdown. Raises StorageNotFoundError. | `src/lib/attachments.py:108-117` |
| [`attach_project_pdf`](lib/attachments.py.md#interface-attach_project_pdf) | function | ×1 | ×1 | The stored project PDF *key* with its cached markdown, its bytes *content* first synced into the shared library. | `src/lib/attachments.py:101-105` |
| [`build_tree`](lib/file_walk.py.md#interface-build_tree) | function | ×1 | ×1 | Folder and file nodes below *directory*, folders without listed files pruned. | `src/lib/file_walk.py:193-214` |
| [`cancel_parses`](lib/mineru.py.md#interface-cancel_parses) | function | ×1 | ×1 | Set the cancel flag and stop every running parse. | `src/lib/mineru.py:58-63` |
| [`canonical_snapshot`](lib/canvas_store.py.md#interface-canonical_snapshot) | function | ×1 | ×1 | Parse stored canvas bytes into the ID-keyed v1 shape; fail closed on anything else. | `src/lib/canvas_store.py:135-173` |
| [`canvas_key`](lib/workbench/chats.py.md#interface-canvas_key) | function | ×1 | ×1 | *path* as a stored `.canvas` key, None for anything else. Its chat is linked by the key, which renames and moves… | `src/lib/workbench/chats.py:199-205` |
| [`canvas_meta`](lib/references.py.md#interface-canvas_meta) | function | ×1 | ×1 | The meta stored beside a canvas: its references. | `src/lib/references.py:105-107` |
| [`close_postgres_pool`](lib/postgres_pool.py.md#interface-close_postgres_pool) | function | ×1 | ×1 | Release database connections during backend shutdown. | `src/lib/postgres_pool.py:36-41` |
| [`document_folder`](lib/workbench/__init__.py.md#interface-document_folder) | function | ×1 | ×3 | The folder of document *stem* of project *slug*, ValueError for an empty, nested or hidden segment or a control… | `src/lib/workbench/__init__.py:58-60` |
| [`document_meta`](lib/document_library.py.md#interface-document_meta) | function | ×1 | ×2 | Describe a document for the API: path (logical key, or absolute for a FileRoots reference), name, MIME. | `src/lib/document_library.py:19-22` |
| [`dump_json`](lib/json_io.py.md#interface-dump_json) | function | ×1 | ×1 | Serialize *data* in the stored format: compact, unescaped unicode, UTF-8. ValueError when a text cannot be encoded. | `src/lib/json_io.py:21-27` |
| [`find_grant`](lib/share_links.py.md#interface-find_grant) | function | ×1 | ×2 | What a live secret grants, None for an unknown, rotated or revoked one. | `src/lib/share_links.py:134-147` |
| [`folders_shown`](lib/file_roots.py.md#interface-folders_shown) | function | ×1 | ×1 | Which folders `FileRoots.tree` lists: the *expanded* ones, everything in the *whole* ones, and the way to both. | `src/lib/file_roots.py:67-82` |
| [`forget_report`](lib/provider_usage.py.md#interface-forget_report) | function | ×1 | ×1 | Drop the last good report of *provider*: it belongs to another account now. | `src/lib/provider_usage.py:126-129` |
| [`get_preview`](lib/factory_preview.py.md#interface-get_preview) | function | ×1 | ×1 | The preview of *task_id*, None when none was started or it was stopped. | `src/lib/factory_preview.py:162-171` |
| [`head_cursor`](lib/changes.py.md#interface-head_cursor) | function | ×1 | ×1 | Return this user's highest change sequence, 0 before their first change. | `src/lib/changes.py:89-92` |
| [`holds_root_document`](lib/latex.py.md#interface-holds_root_document) | function | ×1 | ×1 | Whether *folder* itself holds a root `.tex` document, so it is a LaTeX project folder. | `src/lib/latex.py:430-432` |
| [`image_thumbnail`](lib/completions.py.md#interface-image_thumbnail) | function | ×1 | ×1 | *content* as a small WebP, None when it is no image Pillow reads or is smaller as it is. | `src/lib/completions.py:195-204` |
| [`is_canvas_key`](lib/canvas_store.py.md#interface-is_canvas_key) | function | ×1 | ×3 |  | `src/lib/canvas_store.py:110-111` |
| [`kind_of`](lib/workbench/__init__.py.md#interface-kind_of) | function | ×1 | ×1 | The workbench kind of *path* by its suffix, case-insensitive, None for a file the workbench does not edit. | `src/lib/workbench/__init__.py:35-37` |
| [`latest_changes`](lib/changes.py.md#interface-latest_changes) | function | ×1 | ×1 | Return this user's latest change per resource after `since`, oldest first, keyed by `EVENT_KEYS`. | `src/lib/changes.py:66-86` |
| [`library_pdf`](lib/storage_namespace.py.md#interface-library_pdf) | function | ×1 | ×1 | A PDF in the user's shared library. | `src/lib/storage_namespace.py:69-71` |
| [`list_directories`](lib/host_access.py.md#interface-list_directories) | function | ×1 | ×1 | Resolve *path* (`~` expanded) and list its subdirectory names, hidden ones included. | `src/lib/host_access.py:81-92` |
| [`load_json`](lib/json_io.py.md#interface-load_json) | function | ×1 | ×1 | Parse a stored document. ValueError when it is malformed. | `src/lib/json_io.py:12-18` |
| [`machine_settings`](lib/machine_settings.py.md#interface-machine_settings) | function | ×1 | ×1 | Read the settings; `MachineFileError` for a refused file, `MachineSettingsUnavailable` when the reader fails. | `src/lib/machine_settings.py:45-54` |
| [`main_checkout`](lib/git.py.md#interface-main_checkout) | function | ×1 | ×1 | The primary checkout of the repository whose work tree holds *directory*, None outside a work tree. | `src/lib/git.py:111-123` |
| [`may_move_project_folders`](lib/project_store.py.md#interface-may_move_project_folders) | function | ×1 | ×1 | Whether a rename by *user_id* of project *slug* may take the host's folders of that name along. | `src/lib/project_store.py:94-100` |
| [`mime_for`](lib/mime.py.md#interface-mime_for) | function | ×1 | ×3 | Best-effort MIME for a document path: PDF and registered types by suffix, everything else is text. | `src/lib/mime.py:9-18` |
| [`new_folder`](lib/workbench/__init__.py.md#interface-new_folder) | function | ×1 | ×2 | Create *folder* with its missing parents. When the block raises, the topmost folder it created is removed with… | `src/lib/workbench/__init__.py:64-74` |
| [`normalize_canvas_key`](lib/canvas_store.py.md#interface-normalize_canvas_key) | function | ×1 | ×1 | Return a logical canvas key, rejecting paths outside document storage. | `src/lib/canvas_store.py:99-107` |
| [`prepare_search`](lib/file_search.py.md#interface-prepare_search) | function | ×1 | ×1 | Have a listing ready for the searches about to come. | `src/lib/file_search.py:70-72` |
| [`project_folder`](lib/project_folder.py.md#interface-project_folder) | function | ×1 | ×1 | The project's linked root, else the first mount named like it, else None. | `src/lib/project_folder.py:24-28` |
| [`project_states`](lib/project_store.py.md#interface-project_states) | function | ×1 | ×1 | `(slug, state)` of the projects in *slugs*, of every user but *except_user*: for callers that know a folder, not its… | `src/lib/project_store.py:83-91` |
| [`provider_usage`](lib/provider_usage.py.md#interface-provider_usage) | function | ×1 | ×1 | Usage per provider, the shape the route returns as is. | `src/lib/provider_usage.py:132-171` |
| [`providers_for_ui`](lib/model_provider_store.py.md#interface-providers_for_ui) | function | ×1 | ×1 | The stored catalog plus the OpenAI default when `OPENAI_API_KEY` is set. | `src/lib/model_provider_store.py:44-48` |
| [`read_text`](lib/data_store.py.md#interface-read_text) | function | ×1 | ×1 |  | `src/lib/data_store.py:115-117` |
| [`read_text_or_none`](lib/attachments.py.md#interface-read_text_or_none) | function | ×1 | ×1 | The UTF-8 text of *path* (universal newlines), `None` when it is not valid UTF-8. | `src/lib/attachments.py:56-61` |
| [`receive`](lib/settings_sync.py.md#interface-receive) | function | ×1 | ×1 | Take over what another host has newer, return what this one has newer. | `src/lib/settings_sync.py:283-289` |
| [`render_theme_css`](lib/os_theme.py.md#interface-render_theme_css) | function | ×1 | ×1 | CSS overriding the fallback scheme, or None when there is no usable palette file. | `src/lib/os_theme.py:16-28` |
| [`request_runner`](lib/machines.py.md#interface-request_runner) | function | ×1 | ×1 | Reserve a place on the best machine for *request*. Raises `NoRunner`. | `src/lib/machines.py:265-299` |
| [`require_diffable`](lib/factory_task_code.py.md#interface-require_diffable) | function | ×1 | ×1 | Raise `TaskCodeUnavailable` unless the task is merged, or has a target and a branch with a commit. | `src/lib/factory_task_code.py:109-118` |
| [`require_kind`](lib/workbench/__init__.py.md#interface-require_kind) | function | ×1 | ×1 | `kind_of` *path*, `UnsupportedPath` for a file the workbench does not edit. | `src/lib/workbench/__init__.py:40-45` |
| [`require_project`](lib/architecture_service.py.md#interface-require_project) | function | ×1 | ×3 | Raise ``ArchitectureNotFound`` unless *slug* is one of the user's projects. | `src/lib/architecture_service.py:43-48` |
| [`reset_cancel`](lib/mineru.py.md#interface-reset_cancel) | function | ×1 | ×1 |  | `src/lib/mineru.py:66-67` |
| [`resolve_chat_image_paths`](lib/image_paths.py.md#interface-resolve_chat_image_paths) | function | ×1 | ×1 | Load the named uploads, optionally downscaled to 2048 tokens. | `src/lib/image_paths.py:81-93` |
| [`resolve_sandbox_prompt_images`](lib/image_paths.py.md#interface-resolve_sandbox_prompt_images) | function | ×1 | ×1 | Read the named image uploads for the workspace agent, which refuses two images of one filename. | `src/lib/image_paths.py:70-78` |
| [`resolve_user`](lib/identity_store.py.md#interface-resolve_user) | function | ×1 | ×1 | Return the user owning *login*, registering the user and *device_id* when new, reassigned or not seen recently. | `src/lib/identity_store.py:17-49` |
| [`restore_library_image`](lib/attachment_materialize.py.md#interface-restore_library_image) | function | ×1 | ×1 | Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy. | `src/lib/attachment_materialize.py:100-117` |
| [`sandbox_asset`](lib/storage_namespace.py.md#interface-sandbox_asset) | function | ×1 | ×1 | Content-addressed asset key shared across all chats. | `src/lib/storage_namespace.py:172-174` |
| [`search_files`](lib/file_search.py.md#interface-search_files) | function | ×1 | ×1 | The *limit* best matches of *query* as ``{path, name}``, best first. Within *folder* only its files, by their path in… | `src/lib/file_search.py:92-108` |
| [`seed_prompts`](lib/prompt_store.py.md#interface-seed_prompts) | function | ×1 | ×1 | Initialize editable prompts once from the shipped defaults. | `src/lib/prompt_store.py:46-62` |
| [`split_source_path`](lib/architecture_workspace.py.md#interface-split_source_path) | function | ×1 | ×1 | ``("shop", "backend/api.c4")`` for the logical path ``graph/shop/backend/api.c4``, else None. | `src/lib/architecture_workspace.py:58-62` |
| [`start_preview`](lib/factory_preview.py.md#interface-start_preview) | function | ×1 | ×1 | Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it… | `src/lib/factory_preview.py:60-77` |
| [`stop_preview`](lib/preview_runtime.py.md#interface-stop_preview) | function | ×1 | ×1 | End the preview of *task_id*: its process groups (SIGTERM, then SIGKILL), its database, its directory. | `src/lib/preview_runtime.py:425-434` |
| [`stream_chat_with_tools`](lib/tools.py.md#interface-stream_chat_with_tools) | function | ×1 | ×1 | Stream one optional tool call and the answer, each call bound to *context* with its id. | `src/lib/tools.py:251-270` |
| [`suffix_of`](lib/workbench/__init__.py.md#interface-suffix_of) | function | ×1 | ×2 | The file suffix of a new document of *kind*. | `src/lib/workbench/__init__.py:48-50` |
| [`sync_library_pdf`](lib/attachment_materialize.py.md#interface-sync_library_pdf) | function | ×1 | ×1 | `replace_library_pdf`, skipped when the library copy already equals *content*. Returns the SHA-256 of *content*. | `src/lib/attachment_materialize.py:58-63` |
| [`text_over`](lib/text_merge.py.md#interface-text_over) | function | ×1 | ×1 | The text to store when *content*, made from *base*, is written to the file *name* that holds *stored*. | `src/lib/text_merge.py:31-42` |
| [`thread_changes`](lib/thread_owners.py.md#interface-thread_changes) | function | ×1 | ×1 | Listen on one dedicated connection; yields the ids `announce_change` was given, of every user, on any worker. | `src/lib/thread_owners.py:95-98` |
| [`upgrade`](lib/db_schema.py.md#interface-upgrade) | function | ×1 | ×1 | Apply each unapplied step in a single transaction. | `src/lib/db_schema.py:85-104` |
| [`walk_files`](lib/file_walk.py.md#interface-walk_files) | function | ×1 | ×1 | Yield listed files below *base*, skipping ignored entries and not following directory symlinks. | `src/lib/file_walk.py:168-175` |
| [`with_packed_points`](lib/canvas_store.py.md#interface-with_packed_points) | function | ×1 | ×1 | A copy of the canonical *document* for the wire whose strokes hold `packedPoints` in place of `points`. | `src/lib/canvas_store.py:382-393` |

**`FileRoots`** · `src/lib/file_roots.py:85-325` · class · ×15 files · ×69 uses

```python
class FileRoots
```

All access to the user's file-root roots goes through this class.

**`get_postgres_pool`** · `src/lib/postgres_pool.py:21-33` · function · ×11 files · ×35 uses

```python
def get_postgres_pool() -> ConnectionPool
```

Return the process-wide connection pool for Postgres storage.

**`AssetStore`** · `src/lib/asset_store.py:51-186` · class · ×9 files · ×28 uses

```python
class AssetStore
```

A binary asset store permanently scoped to one authenticated user.

**`UpstreamUnavailable`** · `src/lib/upstream.py:25-26` · class · ×9 files · ×9 uses

```python
class UpstreamUnavailable(Exception)
```

The upstream service does not answer.

**`ProjectStore`** · `src/lib/project_store.py:103-482` · class · ×8 files · ×32 uses

```python
class ProjectStore
```

Owns all project-catalog reads/writes, slug generation, kanban CRUD, and tab management.

**`UpstreamRequestFailed`** · `src/lib/upstream.py:33-38` · class · ×6 files · ×7 uses

```python
class UpstreamRequestFailed(Exception)
```

The upstream service refused the request, `status` and `message` are its own.

**`DataStore`** · `src/lib/data_store.py:68-112` · class · ×5 files · ×26 uses

```python
class DataStore(ByteStore, Protocol)
```

Key-addressed byte store. A stale `expected` revision raises StorageConflictError, as does `ABSENT` for a key that is taken.

**`DiskFiles`** · `src/lib/disk_files.py:23-68` · class · ×5 files · ×8 uses

```python
class DiskFiles
```

Creates and overwrites files under the file roots and records the change.

**`InvalidStorageKey`** · `src/lib/data_store.py:33-34` · class · ×5 files · ×6 uses

```python
class InvalidStorageKey(ValueError)
```

A caller supplied an absolute or traversal-containing storage key.

**`StorageConflictError`** · `src/lib/data_store.py:25-26` · class · ×5 files · ×8 uses

```python
class StorageConflictError(StorageError)
```

A file changed after the caller read the revision it is trying to save.

**`StorageNotFoundError`** · `src/lib/data_store.py:29-30` · class · ×5 files · ×10 uses

```python
class StorageNotFoundError(StorageError, FileNotFoundError)
```

A requested storage key does not exist.

**`ThreadImports`** · `src/lib/thread_imports.py:66-104` · class · ×5 files · ×6 uses

```python
class ThreadImports
```

The `imported_threads` record of every user; ownership stays with `lib.thread_owners`.

**`ThreadNotOwned`** · `src/lib/thread_owners.py:85-86` · class · ×5 files · ×8 uses

```python
class ThreadNotOwned(LookupError)
```

The user does not own the thread, or no such thread is registered.

**`ThreadOwners`** · `src/lib/thread_owners.py:119-273` · class · ×5 files · ×10 uses

```python
class ThreadOwners
```

One user's view of thread ownership.

**`ArchitectureStore`** · `src/lib/architecture_workspace.py:164-258` · class · ×4 files · ×11 uses

```python
class ArchitectureStore
```

Reads and commits the workspace rooted at one location of *files*.

**`GitError`** · `src/lib/git.py:49-50` · class · ×4 files · ×4 uses

```python
class GitError(RuntimeError)
```

A git command failed, with git's own message (or the timeout/OS error).

**`ModelProviderStore`** · `src/lib/model_provider_store.py:164-247` · class · ×4 files · ×7 uses

```python
class ModelProviderStore
```

Persists the editable provider catalog, defaults and tab order in the ``model`` namespace.

**`UpstreamContractError`** · `src/lib/upstream.py:29-30` · class · ×4 files · ×6 uses

```python
class UpstreamContractError(Exception)
```

The upstream service answered with a shape the adapter does not know.

**`UserScope`** · `src/lib/changes.py:29-63` · class · ×4 files · ×20 uses

```python
class UserScope
```

One authenticated user (and the device acting for them) over the shared connection pool.

**`ArchitectureError`** · `src/lib/architecture_workspace.py:50-51` · class · ×3 files · ×3 uses

```python
class ArchitectureError(ValueError)
```

A request the workspace cannot honour.

**`CanvasMutationStore`** · `src/lib/canvas_store.py:274-361` · class · ×3 files · ×9 uses

```python
class CanvasMutationStore
```

Serialize one user's canvas mutations and materialize them atomically.

**`ChatCleanup`** · `src/lib/chat_cleanup.py:13-39` · class · ×3 files · ×6 uses

```python
class ChatCleanup
```

Runs a chat-deleting store call, then releases what it deleted and clears each deleted chat's sandbox state.

**`ContractModel`** · `src/lib/genai_host.py:88-91` · class · ×3 files · ×54 uses

```python
class ContractModel(BaseModel)
```

genai-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes).

**`PluginNotFound`** · `src/lib/plugins.py:56-57` · class · ×3 files · ×4 uses

```python
class PluginNotFound(LookupError)
```

No such plugin, or it has no page.

**`PreviewError`** · `src/lib/preview_runtime.py:99-100` · class · ×3 files · ×3 uses

```python
class PreviewError(RuntimeError)
```

A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why.

**`References`** · `src/lib/references.py:299-510` · class · ×3 files · ×6 uses

```python
class References
```

One user's references, and the release of derived data nothing uses any more.

**`Relocate`** · `src/lib/document_service.py:45` · constant · ×3 files · ×5 uses

```python
Relocate
```

**`TextMergeConflict`** · `src/lib/text_merge.py:27-28` · class · ×3 files · ×3 uses

```python
class TextMergeConflict(Exception)
```

Both sides changed the same lines, or a file that is never merged.

**`TextMergeError`** · `src/lib/text_merge.py:23-24` · class · ×3 files · ×3 uses

```python
class TextMergeError(RuntimeError)
```

`git` is missing or `git merge-file` failed.

**`WorkspaceEnded`** · `src/lib/thread_workspaces.py:160-161` · class · ×3 files · ×8 uses

```python
class WorkspaceEnded(Exception)
```

The thread's workspace ended and no turn or `!` command can start now; the message says why.

**`is_foreign_thread`** · `src/lib/own_threads.py:19-30` · function · ×3 files · ×3 uses

```python
def is_foreign_thread(thread_id: str) -> bool
```

Whether this process is a preview that did not create the thread.

**`stop_owned`** · `src/lib/process_owner.py:141-144` · function · ×3 files · ×3 uses

```python
def stop_owned() -> list[int]
```

SIGKILL what is left of this process's marked children and their descendants, for its end, return their pids.

**`validate_key`** · `src/lib/data_store.py:147-164` · function · ×3 files · ×3 uses

```python
def validate_key(key: str, *, allow_empty: bool = False) -> str
```

Normalize a logical key and reject paths outside the storage root.

**`ArchitectureNotFound`** · `src/lib/architecture_workspace.py:54-55` · class · ×2 files · ×2 uses

```python
class ArchitectureNotFound(ArchitectureError, FileNotFoundError)
```

The project has no architecture workspace yet.

**`Asset`** · `src/lib/asset_store.py:40-48` · class · ×2 files · ×3 uses

```python
class Asset
```

**`AttachResult`** · `src/lib/attachments.py:37-45` · class · ×2 files · ×6 uses

```python
class AttachResult(BaseModel)
```

**`CanvasBatch`** · `src/lib/canvas_store.py:86-96` · class · ×2 files · ×5 uses

```python
class CanvasBatch
```

**`ChatStore`** · `src/lib/chat_store.py:93-611` · class · ×2 files · ×15 uses

```python
class ChatStore
```

Owns all chat-file reads, writes, deletes, branching, merging, and indexing.

**`DocumentNameConflict`** · `src/lib/document_service.py:56-57` · class · ×2 files · ×2 uses

```python
class DocumentNameConflict(Exception)
```

Another document already has the destination name.

**`DocumentNotFound`** · `src/lib/document_service.py:52-53` · class · ×2 files · ×3 uses

```python
class DocumentNotFound(Exception)
```

The document is unknown, outside the scope it was named in, or not stored.

**`FactoryTaskRef`** · `src/lib/factory_task_code.py:34-41` · class · ×2 files · ×4 uses

```python
class FactoryTaskRef
```

What locates a task's code. `target` is the branch it merges into, None until the task started.

**`FollowUpPending`** · `src/lib/thread_workspaces.py:232-236` · class · ×2 files · ×3 uses

```python
class FollowUpPending(Exception)
```

The workspace has a pending follow-up: no review or landing starts until it is done.

**`InvalidCanvasSnapshot`** · `src/lib/canvas_store.py:57-58` · class · ×2 files · ×2 uses

```python
class InvalidCanvasSnapshot(CanvasError)
```

A stored canvas cannot be safely materialized as a mutation target.

**`KernelRef`** · `src/lib/jupyter.py:149-151` · class · ×2 files · ×4 uses

```python
class KernelRef(BaseModel)
```

**`KernelSpecList`** · `src/lib/jupyter.py:144-146` · class · ×2 files · ×4 uses

```python
class KernelSpecList(BaseModel)
```

**`MachinesFileInvalid`** · `src/lib/machines.py:109-110` · class · ×2 files · ×4 uses

```python
class MachinesFileInvalid(Exception)
```

The machines file does not parse.

**`NOTE`** · `src/lib/storage_namespace.py:17` · constant · ×2 files · ×2 uses

```python
NOTE
```

**`NoThreadWorkspace`** · `src/lib/thread_workspaces.py:156-157` · class · ×2 files · ×5 uses

```python
class NoThreadWorkspace(Exception)
```

The thread works in no workspace.

**`NoticeLevel`** · `src/lib/thread_tool_status.py:38` · constant · ×2 files · ×2 uses

```python
NoticeLevel
```

**`PLOTLY_MEDIA_TYPE`** · `src/lib/sandbox_service.py:54` · constant · ×2 files · ×2 uses

```python
PLOTLY_MEDIA_TYPE
```

**`Plugin`** · `src/lib/plugins.py:65-72` · class · ×2 files · ×4 uses

```python
class Plugin
```

**`PluginFailed`** · `src/lib/plugins.py:60-61` · class · ×2 files · ×3 uses

```python
class PluginFailed(Exception)
```

The plugin's own failure: its server does not start or ended, its page does not compile, its action raised.

**`PromptStore`** · `src/lib/prompt_store.py:69-175` · class · ×2 files · ×3 uses

```python
class PromptStore
```

Reads, resolves, and manages stored prompt definitions. The library is read on first use.

**`SandboxService`** · `src/lib/sandbox_service.py:170-514` · class · ×2 files · ×4 uses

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

**`SecretReferenceRefused`** · `src/lib/thread_secrets.py:61-62` · class · ×2 files · ×2 uses

```python
class SecretReferenceRefused(ValueError)
```

A reference that cannot be used: malformed, of another scheme, or not resolvable now.

**`SecretRequestNotFound`** · `src/lib/thread_secrets.py:53-54` · class · ×2 files · ×2 uses

```python
class SecretRequestNotFound(LookupError)
```

No such request for the thread, or it is not in the state the operation needs.

**`ShareLinks`** · `src/lib/share_links.py:96-131` · class · ×2 files · ×5 uses

```python
class ShareLinks
```

The owner's side: create, inspect and revoke the links of their own resources.

**`TaskCodeUnavailable`** · `src/lib/factory_task_code.py:44-45` · class · ×2 files · ×2 uses

```python
class TaskCodeUnavailable(LookupError)
```

The task's code or its base cannot be found any more (or yet).

**`TaskDiff`** · `src/lib/factory_task_code.py:66-74` · class · ×2 files · ×2 uses

```python
class TaskDiff(BaseModel)
```

*files* are all changed files, *omitted* those of them that `diff` leaves out to stay within its size limit.

**`ThreadConfig`** · `src/lib/thread_configs.py:67-73` · class · ×2 files · ×4 uses

```python
class ThreadConfig(BaseModel)
```

A thread's role (file `roles/<role>.role.md`) and its deviations.

**`ThreadSecrets`** · `src/lib/thread_secrets.py:85-234` · class · ×2 files · ×4 uses

```python
class ThreadSecrets
```

The secret requests of every thread; callers check thread ownership themselves (`lib.thread_owners`).

**`ThreadToolStatus`** · `src/lib/thread_tool_status.py:61-110` · class · ×2 files · ×5 uses

```python
class ThreadToolStatus
```

Every thread's tool-server status lines and notices; callers check thread ownership themselves.

**`ThreadUiParts`** · `src/lib/thread_ui_parts.py:69-169` · class · ×2 files · ×4 uses

```python
class ThreadUiParts
```

The UI-only parts of every thread; callers check thread ownership themselves (`lib.thread_owners`).

**`ToolNotice`** · `src/lib/thread_tool_status.py:50-58` · class · ×2 files · ×2 uses

```python
class ToolNotice
```

A notice of a thread's tool server; `notice_id` is unique per notice, `action` harness-bridge's `NoticeAction`.

**`UiPart`** · `src/lib/thread_ui_parts.py:47-53` · class · ×2 files · ×2 uses

```python
class UiPart
```

One tool call's output for people.

**`UserSettingsStore`** · `src/lib/user_settings.py:73-93` · class · ×2 files · ×5 uses

```python
class UserSettingsStore
```

One user's settings.

**`WorkspaceBusy`** · `src/lib/thread_workspaces.py:191-195` · class · ×2 files · ×3 uses

```python
class WorkspaceBusy(Exception)
```

The workspace's state allows no review or merge now; the message names the state.

**`database_url`** · `src/lib/db_schema.py:40-47` · function · ×2 files · ×3 uses

```python
def database_url(explicit_url: str | None = None) -> str
```

Return an explicit URL or the required runtime configuration value.

**`forwardable_headers`** · `src/lib/upstream.py:63-66` · function · ×2 files · ×2 uses

```python
def forwardable_headers(headers: Iterable[tuple[str, str]], dropped: frozenset[str] = frozenset()) -> list[tuple[str, str]]
```

*headers* of a proxied message without the hop-by-hop fields and the lowercase names in *dropped*.

**`is_neovim_installed`** · `src/lib/neovim_session.py:91-94` · function · ×2 files · ×2 uses

```python
def is_neovim_installed() -> bool
```

`nvim` on PATH and a config (under `XDG_CONFIG_HOME`) to load.

**`is_project_document`** · `src/lib/references.py:157-159` · function · ×2 files · ×2 uses

```python
def is_project_document(key: str) -> bool
```

**`kind_of`** · `src/lib/attachments.py:64-73` · function · ×2 files · ×5 uses

```python
def kind_of(name: str, mime: str = "") -> AttachmentKind
```

What an attachment is, by *mime* when given, else by the suffix of *name* alone.

**`reap_orphans`** · `src/lib/process_owner.py:147-149` · function · ×2 files · ×2 uses

```python
def reap_orphans() -> list[int]
```

SIGKILL the processes of this user whose owner no longer runs (left behind by an earlier backend), return their pids.

**`sync_pdf`** · `src/lib/attachments.py:76-82` · function · ×2 files · ×3 uses

```python
def sync_pdf(assets: AssetStore, name: str, content: bytes, on_markdown: OnMarkdown | None = None) -> str | None
```

Sync a PDF into the shared library and queue its extraction, returning the parsed markdown when already cached.

*on_markdown* receives the markdown once it is cached, see `materialize`.

**`task_diff`** · `src/lib/factory_task_code.py:181-197` · function · ×2 files · ×2 uses

```python
def task_diff(task: FactoryTaskRef, factory_base: str | None = None) -> TaskDiff
```

The task's code against its base, lockfiles last. A diff over the limit leaves out whole files.

factory_base : str | None
    str -> the commit the factory diffs an unmerged task against; a merged task ignores it
    None -> where the task's branch left its target

**`under`** · `src/lib/document_service.py:68-70` · function · ×2 files · ×3 uses

```python
def under(key: str, prefix: str) -> bool
```

Whether *key* is *prefix* itself or lies below it.

**`Access`** · `src/lib/share_links.py:34` · constant · ×1 files · ×3 uses

```python
Access
```

**`AccountRefused`** · `src/lib/claude_accounts.py:57-58` · class · ×1 files · ×1 uses

```python
class AccountRefused(Exception)
```

The change is not possible with the logins as they are; the text says why.

**`AccountUnknown`** · `src/lib/claude_accounts.py:53-54` · class · ×1 files · ×1 uses

```python
class AccountUnknown(Exception)
```

No parked login has this name.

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

**`AnswerRequest`** · `src/lib/decision_asks.py:132-144` · class · ×1 files · ×1 uses

```python
class AnswerRequest(_Request)
```

Exactly one of `option` (an index into the ask's options) or `text` (the owner's own answer).

**`Ask`** · `src/lib/decision_asks.py:153-164` · class · ×1 files · ×7 uses

```python
class Ask(_Model)
```

**`BackgroundJobs`** · `src/lib/background.py:37-51` · class · ×1 files · ×2 uses

```python
class BackgroundJobs
```

The jobs that run for the backend's lifetime.

**`C4Model`** · `src/lib/c4_service.py:35-40` · class · ×1 files · ×2 uses

```python
class C4Model(BaseModel)
```

The model as the UI draws it; only its parse errors are read here, the rest passes through to the browser as is.

**`C4ServiceUnavailable`** · `src/lib/c4_service.py:23-24` · class · ×1 files · ×1 uses

```python
class C4ServiceUnavailable(RuntimeError)
```

The C4 service is not running or failed internally.

**`CanvasMutation`** · `src/lib/canvas_store.py:66-82` · class · ×1 files · ×1 uses

```python
class CanvasMutation
```

**`CanvasNotFound`** · `src/lib/canvas_store.py:53-54` · class · ×1 files · ×1 uses

```python
class CanvasNotFound(CanvasError)
```

The authenticated user does not own the requested canvas snapshot.

**`Change`** · `src/lib/architecture_service.py:27-40` · class · ×1 files · ×5 uses

```python
class Change
```

Operations over the workspace sources, or over ``edit(sources)`` (hand edits, deletions).

New top-level elements go into *file*. With *strict*, any parse error refuses the
change: hand edits must leave a model the diagram can show. Otherwise operations
only refuse errors they introduce. With *prune*, connections, view entries, views and
``extend`` blocks naming an element that ``edit`` removed go with it.

**`ChatFileNotFound`** · `src/lib/workbench/chats.py:48-49` · class · ×1 files · ×1 uses

```python
class ChatFileNotFound(Exception)
```

No file or stored canvas lives at the path.

**`ChatList`** · `src/lib/workbench/chats.py:84-88` · class · ×1 files · ×1 uses

```python
class ChatList(BaseModel)
```

The file's link and its linked threads the user owns and the engine still has, unarchived, in link order.

**`ChatThreadNotFound`** · `src/lib/workbench/chats.py:52-53` · class · ×1 files · ×1 uses

```python
class ChatThreadNotFound(Exception)
```

The thread asked for by id is not the user's, or the engine lost it.

**`ChatUploads`** · `src/lib/attachments.py:125-244` · class · ×1 files · ×3 uses

```python
class ChatUploads
```

The files uploaded into one chat. A filename that would escape the chat's prefix raises InvalidStorageKey.

**`ClaudeAccounts`** · `src/lib/claude_accounts.py:48-50` · class · ×1 files · ×1 uses

```python
class ClaudeAccounts(BaseModel)
```

**`ClipboardError`** · `src/lib/neovim_session.py:126-127` · class · ×1 files · ×1 uses

```python
class ClipboardError(RuntimeError)
```

The clipboard could not be read, Neovim shows the message.

**`DecidedEntry`** · `src/lib/decision_asks.py:198-205` · class · ×1 files · ×5 uses

```python
class DecidedEntry(_Model)
```

**`Deviations`** · `src/lib/thread_configs.py:41-64` · class · ×1 files · ×2 uses

```python
class Deviations(BaseModel)
```

A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`.

**`DocumentChats`** · `src/lib/workbench/chats.py:101-196` · class · ×1 files · ×3 uses

```python
class DocumentChats
```

The chats of one user's workbench files.

**`DocumentScope`** · `src/lib/document_service.py:74-134` · class · ×1 files · ×6 uses

```python
class DocumentScope
```

The notes collection (empty slug) or one project's documents: where its files are stored and how they are referenced.

Notes are referenced by their location alone, a project additionally lists its files in its catalog entry.

**`EVENT_KEYS`** · `src/lib/changes.py:19` · constant · ×1 files · ×1 uses

```python
EVENT_KEYS
```

**`Entity`** · `src/lib/canvas_store.py:37` · constant · ×1 files · ×1 uses

```python
Entity
```

**`Entry`** · `src/lib/data_store.py:49-55` · class · ×1 files · ×2 uses

```python
class Entry
```

Listing item. `size` and `revision` are None for directories, `modified` (last write) is set for files where it is known.

**`FactoryCallError`** · `src/lib/factory_cli.py:51-59` · class · ×1 files · ×1 uses

```python
class FactoryCallError(RuntimeError)
```

The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence,
`detail` the core's structured hint when it gives one (`{"force": true}`: `force` would allow the refused removal).

**`FactoryChanges`** · `src/lib/factory_changes.py:219-352` · class · ×1 files · ×3 uses

```python
class FactoryChanges
```

The shared watch of the factory's state: `listen` registers a callback run once per notice on the event loop.

**`FactoryPluginMissing`** · `src/lib/factory_cli.py:47-48` · class · ×1 files · ×1 uses

```python
class FactoryPluginMissing(RuntimeError)
```

No factory CLI could be started: the message names the command and where the factory comes from.

**`FileWatcher`** · `src/lib/file_watch.py:131-213` · class · ×1 files · ×2 uses

```python
class FileWatcher
```

Reports changed paths to *on_change* for one watch set that `replace` swaps as a whole.

Every watch blocks a thread of its own, started here and never taken from the event loop's executor or anyio's shared
pool, which sync routes depend on. A watch ends within a polling step of its folder leaving the set or `close`.

**`GRAPH`** · `src/lib/storage_namespace.py:19` · constant · ×1 files · ×1 uses

```python
GRAPH
```

**`HostChoice`** · `src/lib/machines.py:183-189` · class · ×1 files · ×1 uses

```python
class HostChoice(BaseModel)
```

A host the composer lists. `origin` is where its gigachad answers, None while it does not.

**`InvalidCanvasMutation`** · `src/lib/canvas_store.py:61-62` · class · ×1 files · ×1 uses

```python
class InvalidCanvasMutation(CanvasError)
```

A mutation would violate the canvas's ID-keyed entity invariant.

**`InvalidDocumentName`** · `src/lib/document_service.py:64-65` · class · ×1 files · ×1 uses

```python
class InvalidDocumentName(ValueError)
```

A rename target without a usable file name.

**`Kind`** · `src/lib/share_links.py:33` · constant · ×1 files · ×4 uses

```python
Kind
```

**`Kind`** · `src/lib/workbench/__init__.py:23` · constant · ×1 files · ×5 uses

```python
Kind
```

**`LinkedSession`** · `src/lib/workbench/chats.py:56-61` · class · ×1 files · ×1 uses

```python
class LinkedSession(BaseModel)
```

The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path.

**`LoginsUnreadable`** · `src/lib/login_sync.py:128-129` · class · ×1 files · ×1 uses

```python
class LoginsUnreadable(Exception)
```

`auth.json` holds no JSON object right now.

**`MAX_REQUEST_TIMEOUT_SECONDS`** · `src/lib/thread_secrets.py:42` · constant · ×1 files · ×1 uses

```python
MAX_REQUEST_TIMEOUT_SECONDS
```

**`Machine`** · `src/lib/machines.py:121-142` · class · ×1 files · ×3 uses

```python
class Machine(BaseModel)
```

One machine; `ssh` is what follows `ssh` on the command line, None for the machine gigachad runs on.

**`MachineFileError`** · `src/lib/machine_settings.py:19-20` · class · ×1 files · ×1 uses

```python
class MachineFileError(ValueError)
```

The machine file is refused; the message names the file and, if one is at fault, the entry.

**`MachineSettingsUnavailable`** · `src/lib/machine_settings.py:23-24` · class · ×1 files · ×1 uses

```python
class MachineSettingsUnavailable(RuntimeError)
```

The reader itself failed, e.g. without `bun` on PATH: nothing is known about the machine file.

**`MachineStatus`** · `src/lib/machines.py:154-167` · class · ×1 files · ×1 uses

```python
class MachineStatus(BaseModel)
```

What a machine reported just now; `problem` says why it cannot take work, the rest is then unknown or partial.

**`Meta`** · `src/lib/data_store.py:18` · constant · ×1 files · ×1 uses

```python
Meta
```

**`MutationKind`** · `src/lib/canvas_store.py:38` · constant · ×1 files · ×1 uses

```python
MutationKind
```

**`NeovimSession`** · `src/lib/neovim_session.py:200-586` · class · ×1 files · ×6 uses

```python
class NeovimSession
```

One `nvim` process in a PTY, editing temporary copies of documents.

Examples
--------
>>> session = NeovimSession.spawn("notes.md", "# Notes\\n", rows=40, cols=120)
>>> await session.connect(save, on_yank)  # `:w` calls `save(path, text, base)`, yanks call `on_yank(text)`
>>> await session.open_file("/notes/ideas.md", Path("/notes/ideas.md"))  # a second document, shown now
>>> while (output := await session.read_output()) is not None: ...
>>> await session.close()

**`NewAsk`** · `src/lib/decision_asks.py:105-129` · class · ×1 files · ×1 uses

```python
class NewAsk(_Request)
```

**`NewDecided`** · `src/lib/decision_asks.py:167-177` · class · ×1 files · ×1 uses

```python
class NewDecided(_Request)
```

**`NoHeldMerge`** · `src/lib/thread_workspaces.py:222-229` · class · ×1 files · ×1 uses

```python
class NoHeldMerge(Exception)
```

No review runs whose merge is on hold.

**`NoMergePending`** · `src/lib/thread_workspaces.py:215-219` · class · ×1 files · ×1 uses

```python
class NoMergePending(Exception)
```

No merge is to follow by itself, or it started already.

**`NoRunner`** · `src/lib/machines.py:113-114` · class · ×1 files · ×1 uses

```python
class NoRunner(Exception)
```

No machine can take the task; the message says why for each.

**`NotReading`** · `src/lib/thread_workspaces.py:175-181` · class · ×1 files · ×1 uses

```python
class NotReading(Exception)
```

The agent asked for a worktree though it can change files where it is.

**`OpenedChat`** · `src/lib/workbench/chats.py:72-81` · class · ×1 files · ×1 uses

```python
class OpenedChat(BaseModel)
```

The thread (camelCase), the file's link, the chat's kind and folder, for a PDF its text and for LaTeX the
absolute folder of the template sets.

**`OutcomeState`** · `src/lib/thread_secrets.py:50` · constant · ×1 files · ×1 uses

```python
OutcomeState
```

**`OverruleRequest`** · `src/lib/decision_asks.py:180-188` · class · ×1 files · ×1 uses

```python
class OverruleRequest(_Request)
```

**`PDFS`** · `src/lib/storage_namespace.py:24` · constant · ×1 files · ×2 uses

```python
PDFS
```

**`PREVIEW_PORTS`** · `src/lib/addresses.py:34` · constant · ×1 files · ×1 uses

```python
PREVIEW_PORTS
```

**`ParentDiverged`** · `src/lib/chat_store.py:39-40` · class · ×1 files · ×1 uses

```python
class ParentDiverged(ValueError)
```

The parent chat gained pairs after the branch point, so a merge would interleave histories.

**`PathNotAllowed`** · `src/lib/workbench/chats.py:44-45` · class · ×1 files · ×1 uses

```python
class PathNotAllowed(Exception)
```

The path lies outside the user's file roots.

**`PluginHost`** · `src/lib/plugins.py:326-454` · class · ×1 files · ×1 uses

```python
class PluginHost
```

Starts, watches and stops the servers of the plugins in use. Lives on the event loop.

**`PostgresDataStore`** · `src/lib/postgres_data_store.py:28-349` · class · ×1 files · ×2 uses

```python
class PostgresDataStore
```

A document store permanently scoped to one authenticated user.

**`PostgresFileRootRepository`** · `src/lib/file_roots_repository.py:33-91` · class · ×1 files · ×1 uses

```python
class PostgresFileRootRepository
```

The registry is ``vault_roots`` rows for one authenticated user.

Stored paths are whatever spelling the caller registered; ``FileRoots``
re-resolves them on load, so a row migrated from another host is resolved
against *this* host's filesystem.

**`PostgresKeyRelocator`** · `src/lib/project_rename.py:343-402` · class · ×1 files · ×1 uses

```python
class PostgresKeyRelocator
```

Relocates stored documents of one user, rewriting every reference to them in a single Postgres transaction.

**`PostgresProjectRenamer`** · `src/lib/project_rename.py:255-340` · class · ×1 files · ×2 uses

```python
class PostgresProjectRenamer
```

Renames projects of one user in a single Postgres transaction over documents, assets and canvas mutations.

Workbench folders under `config.WORKBENCH` that may move with the project do so first and move back when the transaction fails.

**`Preview`** · `src/lib/preview_runtime.py:117-122` · class · ×1 files · ×4 uses

```python
class Preview(BaseModel)
```

A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail.

**`PreviewNotConfigured`** · `src/lib/preview_runtime.py:103-104` · class · ×1 files · ×1 uses

```python
class PreviewNotConfigured(LookupError)
```

The workspace's `factory.yaml` has no `preview` section.

**`ProfileUnavailable`** · `src/lib/claude_accounts.py:26` · re-export · ×1 files · ×1 uses

Defined in [`src/lib/login_sync.py`](lib/login_sync.py.md#interface-ProfileUnavailable)

**`ProfileUnavailable`** · `src/lib/login_sync.py:132-133` · class · ×1 files · ×1 uses

```python
class ProfileUnavailable(Exception)
```

Anthropic did not say whose login this is.

**`ProjectExists`** · `src/lib/project_store.py:30-31` · class · ×1 files · ×1 uses

```python
class ProjectExists(ValueError)
```

A new project's directory is already taken.

**`ProjectNotFound`** · `src/lib/document_service.py:60-61` · class · ×1 files · ×1 uses

```python
class ProjectNotFound(Exception)
```

A project scope names a project the catalog does not have.

**`PromptNameConflict`** · `src/lib/prompt_store.py:65-66` · class · ×1 files · ×1 uses

```python
class PromptNameConflict(Exception)
```

Another prompt already has the slug of the new one.

**`PtyProcess`** · `src/lib/pty_process.py:58-201` · class · ×1 files · ×3 uses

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

**`Released`** · `src/lib/references.py:185-205` · class · ×1 files · ×1 uses

```python
class Released
```

What a delete let go of, cleaned up by `References.release` once the delete committed.

- `owned` keys are the deleted item's own data and go, except an upload another chat shows
- `refs` go only once nothing uses them
- `chats` are deleted chats `(chat_id, project slug)`, whose uploads go unless a stored chat shows them
- `uploads` are what the deleted chats showed (`upload_id`), gone once no chat shows them and their own chat is gone too
- `sandbox_assets` are the SHA-256 of the sandbox files the deleted chats showed, released by `ChatCleanup`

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

**`ReviewLimitReached`** · `src/lib/thread_workspaces.py:206-212` · class · ×1 files · ×1 uses

```python
class ReviewLimitReached(Exception)
```

The agent had its `MAX_REVIEWS` reviews since the user last had a say.

**`RoleName`** · `src/lib/thread_configs.py:30` · constant · ×1 files · ×1 uses

```python
RoleName
```

**`Runner`** · `src/lib/machines.py:192-200` · class · ×1 files · ×1 uses

```python
class Runner(BaseModel)
```

A reserved place on a machine: the session to run the job in.

**`RunnerRequest`** · `src/lib/machines.py:170-180` · class · ×1 files · ×1 uses

```python
class RunnerRequest(BaseModel)
```

What a task needs.

`machine` names one by its id, or by its name where only one has it. It is the only way to one with preference `manual`.

**`SYS_OCR_TEXT_EXTRACTION`** · `src/lib/prompts/non_user_prompts.py:57-77` · constant · ×1 files · ×1 uses

```python
SYS_OCR_TEXT_EXTRACTION
```

**`SandboxRunner`** · `src/lib/agent_sandbox_adapter.py:15-18` · class · ×1 files · ×2 uses

```python
class SandboxRunner(Protocol)
```

**`SandboxRuntimeState`** · `src/lib/sandbox_service.py:106-112` · class · ×1 files · ×1 uses

```python
class SandboxRuntimeState
```

Per-slot locks and the asset lock of this process.

**`SecretHandleUnusable`** · `src/lib/thread_secrets.py:57-58` · class · ×1 files · ×1 uses

```python
class SecretHandleUnusable(SecretRequestNotFound)
```

The thread's request holds no reference to fetch: still open, declined, or answered with a value.

**`SecretNameUnknown`** · `src/lib/secret_allow_list.py:31-32` · class · ×1 files · ×1 uses

```python
class SecretNameUnknown(LookupError)
```

The name is not on the allow list.

**`SecretRequest`** · `src/lib/thread_secrets.py:70-74` · class · ×1 files · ×1 uses

```python
class SecretRequest
```

**`SessionsAtWork`** · `src/lib/thread_workspaces.py:198-203` · class · ×1 files · ×1 uses

```python
class SessionsAtWork(Exception)
```

Sessions work in the worktree that was to be released; the message names them.

**`SettingChange`** · `src/lib/settings_sync.py:79-83` · class · ×1 files · ×2 uses

```python
class SettingChange(BaseModel)
```

A value and when it was chosen; `value` is None once it was removed, a document's value is its text.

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

**`Snapshot`** · `src/lib/architecture_workspace.py:66-74` · class · ×1 files · ×1 uses

```python
class Snapshot
```

Workspace contents plus the revisions a commit must still match.

**`StatusLine`** · `src/lib/thread_tool_status.py:42-46` · class · ×1 files · ×1 uses

```python
class StatusLine
```

**`THUMBNAIL_MIME`** · `src/lib/completions.py:190` · constant · ×1 files · ×1 uses

```python
THUMBNAIL_MIME
```

**`ThreadConfigs`** · `src/lib/thread_configs.py:76-137` · class · ×1 files · ×3 uses

```python
class ThreadConfigs
```

The configuration record of every thread; callers check thread ownership themselves.

**`ThreadWorkspace`** · `src/lib/thread_workspaces.py:307-316` · class · ×1 files · ×3 uses

```python
class ThreadWorkspace(WorkspaceBase)
```

A thread's factory workspace: its branch, its folder (None once released) and its state.

**`ToolContext`** · `src/lib/tool_context.py:31-43` · class · ×1 files · ×1 uses

```python
class ToolContext
```

Provide one tool call with request-owned dependencies.

**`ToolOptions`** · `src/lib/tool_context.py:16-27` · class · ×1 files · ×2 uses

```python
class ToolOptions(BaseModel)
```

Hold the per-request settings the browser already owns.

**`UnsupportedPath`** · `src/lib/workbench/__init__.py:31-32` · class · ×1 files · ×2 uses

```python
class UnsupportedPath(ValueError)
```

The workbench does not work on what the path names, the message says why.

**`UpstreamClient`** · `src/lib/upstream.py:93-159` · class · ×1 files · ×1 uses

```python
class UpstreamClient
```

One upstream service: its URL (from *env*, else *default*), its *label* in errors and its default timeout.

**`UsageUnavailable`** · `src/lib/provider_usage.py:34-35` · class · ×1 files · ×1 uses

```python
class UsageUnavailable(RuntimeError)
```

genai-host did not answer, or answered something unreadable, and no provider has a recent report.

**`UserSettings`** · `src/lib/user_settings.py:39-57` · class · ×1 files · ×5 uses

```python
class UserSettings(BaseModel)
```

Every per-user setting; None means unset, the frontend's default applies.

**`View`** · `src/lib/share_links.py:35` · constant · ×1 files · ×1 uses

```python
View
```

**`WorkspacePreview`** · `src/lib/workspace_preview.py:92-103` · class · ×1 files · ×2 uses

```python
class WorkspacePreview(BaseModel)
```

A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`).

**`WorkspaceTargets`** · `src/lib/factory_workspaces.py:136-140` · class · ×1 files · ×1 uses

```python
class WorkspaceTargets(BaseModel)
```

The branches a workspace can fork from and land on; `current` is the checkout's own, preselected.

**`_is_chat_key`** · `src/lib/chat_store.py:619-621` · function · ×1 files · ×1 uses

```python
def _is_chat_key(key: str) -> bool
```

Whether the file at storage *key* is a chat.

**`_tree_meta`** · `src/lib/chat_store.py:708-728` · function · ×1 files · ×1 uses

```python
def _tree_meta(raw: object) -> Meta | None
```

Tree fields, title and what the messages of a parsed chat use, stored beside it. None when *raw* is no chat.

**`address`** · `src/lib/addresses.py:37-39` · function · ×1 files · ×1 uses

```python
def address(section: str, entry: str) -> Address
```

The address of *entry* in one of `ADDRESS_SECTIONS`; an unknown name raises `KeyError`.

**`annotation_canvas`** · `src/lib/references.py:167-181` · function · ×1 files · ×1 uses

```python
def annotation_canvas(docs: DataStore, sha256: str, host: str | None = None) -> str
```

The annotation canvas key of the PDF with *sha256*, created empty on first use, recording the *host* file opened with it.

**`architecture_prefix`** · `src/lib/storage_namespace.py:90-92` · function · ×1 files · ×1 uses

```python
def architecture_prefix(slug: str) -> str
```

One LikeC4 workspace per project: its `.c4` sources plus `.likec4/` saved layouts.

**`attach_host_file`** · `src/lib/attachments.py:91-98` · function · ×1 files · ×1 uses

```python
def attach_host_file(assets: AssetStore, file: Path) -> AttachResult
```

A mounted *file* as a live reference: a PDF with its cached markdown, anything else with its UTF-8 text.

**`attach_library_pdf`** · `src/lib/attachments.py:108-117` · function · ×1 files · ×1 uses

```python
def attach_library_pdf(assets: AssetStore, path: str) -> AttachResult
```

A library PDF key (`PDFs/<name>`, what older chats stored) with its cached markdown. Raises StorageNotFoundError.

**`attach_project_pdf`** · `src/lib/attachments.py:101-105` · function · ×1 files · ×1 uses

```python
def attach_project_pdf(assets: AssetStore, key: str, content: bytes) -> AttachResult
```

The stored project PDF *key* with its cached markdown, its bytes *content* first synced into the shared library.

**`build_tree`** · `src/lib/file_walk.py:193-214` · function · ×1 files · ×1 uses

```python
def build_tree(
    directory: Path | str, inherited: _IgnoreLayers = (), is_open: Callable[[str], bool] | None = None
) -> list[dict]
```

Folder and file nodes below *directory*, folders without listed files pruned.

With *is_open*, only the folders whose path it accepts have `children`: the others are not listed.

**`cancel_parses`** · `src/lib/mineru.py:58-63` · function · ×1 files · ×1 uses

```python
def cancel_parses() -> None
```

Set the cancel flag and stop every running parse.

**`canonical_snapshot`** · `src/lib/canvas_store.py:135-173` · function · ×1 files · ×1 uses

```python
def canonical_snapshot(content: bytes) -> dict[str, Any]
```

Parse stored canvas bytes into the ID-keyed v1 shape; fail closed on anything else.

Top-level fields this version does not know stay, so a write never loses what a newer version stored.

**`canvas_key`** · `src/lib/workbench/chats.py:199-205` · function · ×1 files · ×1 uses

```python
def canvas_key(path: str) -> str | None
```

*path* as a stored `.canvas` key, None for anything else. Its chat is linked by the key, which renames and moves rewrite.

**`canvas_meta`** · `src/lib/references.py:105-107` · function · ×1 files · ×1 uses

```python
def canvas_meta(document: object) -> Meta
```

The meta stored beside a canvas: its references.

**`close_postgres_pool`** · `src/lib/postgres_pool.py:36-41` · function · ×1 files · ×1 uses

```python
def close_postgres_pool() -> None
```

Release database connections during backend shutdown.

**`document_folder`** · `src/lib/workbench/__init__.py:58-60` · function · ×1 files · ×3 uses

```python
def document_folder(root: Path, kind: Kind, slug: str, stem: str) -> Path
```

The folder of document *stem* of project *slug*, ValueError for an empty, nested or hidden segment or a control character.

**`document_meta`** · `src/lib/document_library.py:19-22` · function · ×1 files · ×2 uses

```python
def document_meta(path: str | Path) -> dict[str, str]
```

Describe a document for the API: path (logical key, or absolute for a FileRoots reference), name, MIME.

**`dump_json`** · `src/lib/json_io.py:21-27` · function · ×1 files · ×1 uses

```python
def dump_json(data: dict[str, Any] | list[Any]) -> bytes
```

Serialize *data* in the stored format: compact, unescaped unicode, UTF-8. ValueError when a text cannot be encoded.

**`find_grant`** · `src/lib/share_links.py:134-147` · function · ×1 files · ×2 uses

```python
def find_grant(pool: ConnectionPool, secret: str) -> ShareGrant | None
```

What a live secret grants, None for an unknown, rotated or revoked one.

**`folders_shown`** · `src/lib/file_roots.py:67-82` · function · ×1 files · ×1 uses

```python
def folders_shown(expanded: Iterable[str], whole: Iterable[str]) -> Callable[[str], bool]
```

Which folders `FileRoots.tree` lists: the *expanded* ones, everything in the *whole* ones, and the way to both.

The folders directly in an expanded one are listed too, so that opening one of them next needs no wait.
The paths are only compared with those of listed folders, so one outside the roots shows nothing.

**`forget_report`** · `src/lib/provider_usage.py:126-129` · function · ×1 files · ×1 uses

```python
def forget_report(provider: str) -> None
```

Drop the last good report of *provider*: it belongs to another account now.

**`get_preview`** · `src/lib/factory_preview.py:162-171` · function · ×1 files · ×1 uses

```python
def get_preview(task_id: str) -> Preview | None
```

The preview of *task_id*, None when none was started or it was stopped.

`ready` once every `ready_url` answers, `failed` when a process no longer runs or `ready_timeout_s` passed
without all of them answering, else `starting`. A failed preview keeps its logs and ports until it is stopped
or started again.

**`head_cursor`** · `src/lib/changes.py:89-92` · function · ×1 files · ×1 uses

```python
def head_cursor(pool: ConnectionPool, user_id: UUID) -> int
```

Return this user's highest change sequence, 0 before their first change.

**`holds_root_document`** · `src/lib/latex.py:430-432` · function · ×1 files · ×1 uses

```python
def holds_root_document(folder: Path) -> bool
```

Whether *folder* itself holds a root `.tex` document, so it is a LaTeX project folder.

**`image_thumbnail`** · `src/lib/completions.py:195-204` · function · ×1 files · ×1 uses

```python
def image_thumbnail(content: bytes) -> bytes | None
```

*content* as a small WebP, None when it is no image Pillow reads or is smaller as it is.

**`is_canvas_key`** · `src/lib/canvas_store.py:110-111` · function · ×1 files · ×3 uses

```python
def is_canvas_key(key: str) -> bool
```

**`kind_of`** · `src/lib/workbench/__init__.py:35-37` · function · ×1 files · ×1 uses

```python
def kind_of(path: str | Path) -> Kind | None
```

The workbench kind of *path* by its suffix, case-insensitive, None for a file the workbench does not edit.

**`latest_changes`** · `src/lib/changes.py:66-86` · function · ×1 files · ×1 uses

```python
def latest_changes(pool: ConnectionPool, user_id: UUID, since: int) -> list[dict]
```

Return this user's latest change per resource after `since`, oldest first, keyed by `EVENT_KEYS`.

- Clients reload by resource, so superseded rows add replay size and no information
- `UserScope.record` prunes them, this query still collapses rows a concurrent write left behind

**`library_pdf`** · `src/lib/storage_namespace.py:69-71` · function · ×1 files · ×1 uses

```python
def library_pdf(name: str) -> str
```

A PDF in the user's shared library.

**`list_directories`** · `src/lib/host_access.py:81-92` · function · ×1 files · ×1 uses

```python
def list_directories(path: str) -> tuple[Path, list[str]]
```

Resolve *path* (`~` expanded) and list its subdirectory names, hidden ones included.

- Used to pick a new root, so it browses the whole host, not only registered roots
- Raises NotADirectoryError for a missing or non-directory path, PermissionError when unreadable

**`load_json`** · `src/lib/json_io.py:12-18` · function · ×1 files · ×1 uses

```python
def load_json(content: bytes) -> Any
```

Parse a stored document. ValueError when it is malformed.

**`machine_settings`** · `src/lib/machine_settings.py:45-54` · function · ×1 files · ×1 uses

```python
def machine_settings() -> MachineSettings
```

Read the settings; `MachineFileError` for a refused file, `MachineSettingsUnavailable` when the reader fails.

**`main_checkout`** · `src/lib/git.py:111-123` · function · ×1 files · ×1 uses

```python
def main_checkout(directory: Path) -> Path | None
```

The primary checkout of the repository whose work tree holds *directory*, None outside a work tree.

- A linked worktree maps to the clone it branched off, so every worktree of a repository shares one answer
- A repository without a `.git` folder (bare clone, separate git dir) has no primary checkout: its own top answers

**`may_move_project_folders`** · `src/lib/project_store.py:94-100` · function · ×1 files · ×1 uses

```python
def may_move_project_folders(pool: ConnectionPool, slug: str, *, user_id: UUID, has_host_access: bool) -> bool
```

Whether a rename by *user_id* of project *slug* may take the host's folders of that name along.

- Such folders (workbench, plugins) are one per host and named by slug, which is unique per user only
- Only a login with host access moves them, and never from under another user's project of that name

**`mime_for`** · `src/lib/mime.py:9-18` · function · ×1 files · ×3 uses

```python
def mime_for(path: str | Path) -> str
```

Best-effort MIME for a document path: PDF and registered types by suffix, everything else is text.

**`new_folder`** · `src/lib/workbench/__init__.py:64-74` · function · ×1 files · ×2 uses

```python
def new_folder(folder: Path) -> Iterator[Path]
```

Create *folder* with its missing parents. When the block raises, the topmost folder it created is removed with
everything inside, a folder that existed before never is.

**`normalize_canvas_key`** · `src/lib/canvas_store.py:99-107` · function · ×1 files · ×1 uses

```python
def normalize_canvas_key(canvas_key: str) -> str
```

Return a logical canvas key, rejecting paths outside document storage.

**`prepare_search`** · `src/lib/file_search.py:70-72` · function · ×1 files · ×1 uses

```python
def prepare_search(roots: FileRoots) -> None
```

Have a listing ready for the searches about to come.

**`project_folder`** · `src/lib/project_folder.py:24-28` · function · ×1 files · ×1 uses

```python
def project_folder(slug: str, linked_root: str | None, mounts: Iterable[str]) -> str | None
```

The project's linked root, else the first mount named like it, else None.

**`project_states`** · `src/lib/project_store.py:83-91` · function · ×1 files · ×1 uses

```python
def project_states(pool: ConnectionPool, slugs: list[str], *, except_user: UUID | None = None) -> list[tuple[str, dict[str, Any]]]
```

`(slug, state)` of the projects in *slugs*, of every user but *except_user*: for callers that know a folder, not its owner.

**`provider_usage`** · `src/lib/provider_usage.py:132-171` · function · ×1 files · ×1 uses

```python
def provider_usage(refresh: bool = False) -> dict[str, Any]
```

Usage per provider, the shape the route returns as is.

`{"generated_at", "reports": [{"provider", "account", "no_limits", "windows": [window]}]}`,
a window being `{"id", "percent", "resets_in_minutes"}`; a provider whose quota could not be read
additionally carries `"unavailable": true`, with `no_limits` false and no windows, after its last good report
has stood in for an hour.

**`providers_for_ui`** · `src/lib/model_provider_store.py:44-48` · function · ×1 files · ×1 uses

```python
def providers_for_ui(providers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]
```

The stored catalog plus the OpenAI default when `OPENAI_API_KEY` is set.

**`read_text`** · `src/lib/data_store.py:115-117` · function · ×1 files · ×1 uses

```python
def read_text(store: DataStore, key: str) -> tuple[str, Revision]
```

**`read_text_or_none`** · `src/lib/attachments.py:56-61` · function · ×1 files · ×1 uses

```python
def read_text_or_none(path: Path) -> str | None
```

The UTF-8 text of *path* (universal newlines), `None` when it is not valid UTF-8.

**`receive`** · `src/lib/settings_sync.py:283-289` · function · ×1 files · ×1 uses

```python
def receive(pool: ConnectionPool, user_id: UUID, incoming: Changes) -> Changes
```

Take over what another host has newer, return what this one has newer.

**`render_theme_css`** · `src/lib/os_theme.py:16-28` · function · ×1 files · ×1 uses

```python
def render_theme_css(path: Path = PALETTE_FILE) -> str | None
```

CSS overriding the fallback scheme, or None when there is no usable palette file.

**`request_runner`** · `src/lib/machines.py:265-299` · function · ×1 files · ×1 uses

```python
async def request_runner(request: RunnerRequest) -> Runner
```

Reserve a place on the best machine for *request*. Raises `NoRunner`.

**`require_diffable`** · `src/lib/factory_task_code.py:109-118` · function · ×1 files · ×1 uses

```python
def require_diffable(task: FactoryTaskRef) -> None
```

Raise `TaskCodeUnavailable` unless the task is merged, or has a target and a branch with a commit.

**`require_kind`** · `src/lib/workbench/__init__.py:40-45` · function · ×1 files · ×1 uses

```python
def require_kind(path: str | Path) -> Kind
```

`kind_of` *path*, `UnsupportedPath` for a file the workbench does not edit.

**`require_project`** · `src/lib/architecture_service.py:43-48` · function · ×1 files · ×3 uses

```python
def require_project(projects: ProjectStore, slug: str) -> None
```

Raise ``ArchitectureNotFound`` unless *slug* is one of the user's projects.

**`reset_cancel`** · `src/lib/mineru.py:66-67` · function · ×1 files · ×1 uses

```python
def reset_cancel() -> None
```

**`resolve_chat_image_paths`** · `src/lib/image_paths.py:81-93` · function · ×1 files · ×1 uses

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

**`resolve_sandbox_prompt_images`** · `src/lib/image_paths.py:70-78` · function · ×1 files · ×1 uses

```python
def resolve_sandbox_prompt_images(chat_id: str, slug: str | None, images: list[str], assets: AssetStore) -> tuple[PromptImage, ...]
```

Read the named image uploads for the workspace agent, which refuses two images of one filename.

**`resolve_user`** · `src/lib/identity_store.py:17-49` · function · ×1 files · ×1 uses

```python
def resolve_user(pool: ConnectionPool, login: str, device_id: UUID | None) -> UUID
```

Return the user owning *login*, registering the user and *device_id* when new, reassigned or not seen recently.

**`restore_library_image`** · `src/lib/attachment_materialize.py:100-117` · function · ×1 files · ×1 uses

```python
def restore_library_image(assets: AssetStore, logical_path: str) -> Asset | None
```

Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy.

- Looks at the mirror layout `Mineru/images/<stem>/<name>`, then the flat `Mineru/images/<name>` older extractions wrote
- Lets a migrated database fill images it lacks on first open, without moving folders

**`sandbox_asset`** · `src/lib/storage_namespace.py:172-174` · function · ×1 files · ×1 uses

```python
def sandbox_asset(sha256: str) -> str
```

Content-addressed asset key shared across all chats.

**`search_files`** · `src/lib/file_search.py:92-108` · function · ×1 files · ×1 uses

```python
def search_files(roots: FileRoots, query: str, folder: str | None, limit: int) -> list[dict[str, str]]
```

The *limit* best matches of *query* as ``{path, name}``, best first. Within *folder* only its files, by their path in it.

**`seed_prompts`** · `src/lib/prompt_store.py:46-62` · function · ×1 files · ×1 uses

```python
def seed_prompts(store: DataStore) -> None
```

Initialize editable prompts once from the shipped defaults.

An existing collection is authoritative, including deleted prompts. Defaults
remain source assets; all subsequent editor writes go to persistent storage.
The files appear at once: `lib.settings_sync` takes one missing from the collection for a deleted one.

**`split_source_path`** · `src/lib/architecture_workspace.py:58-62` · function · ×1 files · ×1 uses

```python
def split_source_path(path: str) -> tuple[str, str] | None
```

``("shop", "backend/api.c4")`` for the logical path ``graph/shop/backend/api.c4``, else None.

**`start_preview`** · `src/lib/factory_preview.py:60-77` · function · ×1 files · ×1 uses

```python
def start_preview(task: FactoryTaskRef) -> Preview
```

Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it serves.

A preview that already starts or serves is answered as it is, a failed one is torn down and started again.
`PreviewNotConfigured` without a `preview` section, `PreviewError` when the gate's address, the task's code, a port,
the database, a setup command or a process fails.

**`stop_preview`** · `src/lib/preview_runtime.py:425-434` · function · ×1 files · ×1 uses

```python
def stop_preview(task_id: str) -> None
```

End the preview of *task_id*: its process groups (SIGTERM, then SIGKILL), its database, its directory.

Nothing to stop is fine. `PreviewError` when the database cannot be dropped: the state stays for another try.

**`stream_chat_with_tools`** · `src/lib/tools.py:251-270` · function · ×1 files · ×1 uses

```python
def stream_chat_with_tools(
    context: ToolContext,
    *,
    system_prompt: str,
    enabled: list[str],
    **kwargs: Any,  # noqa: ANN401 - completion options pass through to the provider
) -> AsyncGenerator[tuple[str, Any], None]
```

Stream one optional tool call and the answer, each call bound to *context* with its id.

**`suffix_of`** · `src/lib/workbench/__init__.py:48-50` · function · ×1 files · ×2 uses

```python
def suffix_of(kind: Kind) -> str
```

The file suffix of a new document of *kind*.

**`sync_library_pdf`** · `src/lib/attachment_materialize.py:58-63` · function · ×1 files · ×1 uses

```python
def sync_library_pdf(assets: AssetStore, name: str, content: bytes) -> str
```

`replace_library_pdf`, skipped when the library copy already equals *content*. Returns the SHA-256 of *content*.

**`text_over`** · `src/lib/text_merge.py:31-42` · function · ×1 files · ×1 uses

```python
def text_over(name: str, content: str, base: str | None, stored: str | None) -> str
```

The text to store when *content*, made from *base*, is written to the file *name* that holds *stored*.

- No *base* or nothing *stored*: *content*
- Changes *stored* got since *base* are merged in, TextMergeConflict when they touch those of *content*
- A file that is never merged raises TextMergeConflict on any such change

**`thread_changes`** · `src/lib/thread_owners.py:95-98` · function · ×1 files · ×1 uses

```python
async def thread_changes(pool: ConnectionPool) -> AsyncIterator[AsyncIterator[str]]
```

Listen on one dedicated connection; yields the ids `announce_change` was given, of every user, on any worker.

**`upgrade`** · `src/lib/db_schema.py:85-104` · function · ×1 files · ×1 uses

```python
def upgrade(url: str) -> list[str]
```

Apply each unapplied step in a single transaction.

**`walk_files`** · `src/lib/file_walk.py:168-175` · function · ×1 files · ×1 uses

```python
def walk_files(base: Path | str, inherited: _IgnoreLayers = ()) -> Iterator[os.DirEntry]
```

Yield listed files below *base*, skipping ignored entries and not following directory symlinks.

**`with_packed_points`** · `src/lib/canvas_store.py:382-393` · function · ×1 files · ×1 uses

```python
def with_packed_points(document: dict[str, Any]) -> dict[str, Any]
```

A copy of the canonical *document* for the wire whose strokes hold `packedPoints` in place of `points`.

- x and y count in hundredths and pressure in thousandths, the precision ink is stored in, as steps from the point before
- A stroke with finer points, drawn before ink was rounded, keeps `points`: nothing is lost on the way
