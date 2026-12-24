Generated from 27160813 on 2026-12-23 with /repomix.

# Architecture

What must hold between the parts, and why. Concepts and workflows: [system overview](system-overview.md). Which file owns what: [module map](module-map.md) and the pages under `map/`. A module's own contract stands in its docstring; this document holds what spans modules.

## Runtime

```text
browser: workspace /  phone /m  desktop app (Tauri)
  | HTTP + SSE + WebSocket
  v
FastAPI backend: identity, per-user stores, file access
  |          |          |            |                 \
PostgreSQL  disk    LikeC4 (C4)   Jupyter service    factory CLI
  |                               genai-host -> Pi engine
change log + SSE                    |-- /v1 completion gateway
                                    |-- /engine agent threads
                                    '-- MCP tool server -> backend /api/internal/tools
```

| Process | Development | Production | Role |
| --- | --- | --- | --- |
| Frontend | `localhost:2999` | Private origin or Vercel | Next.js; holds no file or identity authority |
| Backend | `127.0.0.1:8001` | `127.0.0.1:8002`, several workers | `src/backend/server.py`; routes are the HTTP boundary, logic lives in `src/lib` |
| LikeC4 service | `127.0.0.1:8011` | `127.0.0.1:8012` | `src/c4`; stateless parsing, layout and source edits |
| Jupyter service | Unix socket | Unix socket | `src/backend/jupyter_service.py`; the one owner of the Jupyter Server and its kernels |
| Plugin service | Unix socket | Unix socket | `src/backend/plugin_service.py`; the one owner of the project plugins' servers |
| genai-host | `127.0.0.1:8300` | `127.0.0.1:8301` | Bun service: gateway, engine bridge, tool server |
| genai-host tool server | `8320` by default | `GIGACHAD_TOOLS_PORT` | MCP server `gigachad` for agent threads |
| Pi engine | One per machine, shared by both | Same | `gigachad-bot-pi-engine.service`; runs the agent threads |
| Preview gate | `127.0.0.1:30185` | Same, behind Tailscale Serve | `src/backend/preview_gate.py`; the only browser path to previews |

- `run.sh` starts all of them. Only the backend or the frontend ending ends the run.
- `run-backend.sh` starts LikeC4, the Jupyter service and the plugin service before the workers. LikeC4 failing its health check fails the launch.
- **Never block the event loop**: store, file and git IO blocks, so its handler is a plain `def` or uses `asyncio.to_thread`. One blocking `async def` stalls every request and stream of the worker (`tests/test_route_concurrency.py`).
- **Several workers run in production**: state in process memory is per worker. What all must see goes through PostgreSQL (rows, `NOTIFY`, advisory locks), a file lock or a single process of its own.
- `openai` and GPT-Researcher are imported on first use: a module-level import moves their cost into startup.
- Upstream failures escape the routes and are mapped once, in `UPSTREAM_ERRORS` (`routes/upstream.py`): unavailable 503, unexpected answer 502.
- `TransferMiddleware` (`backend/http_plumbing.py`) adds weak `ETag`s and gzip to whole `200` JSON and text bodies. Streams, files, ranges and routes with their own validator pass through.

### Child processes

- Every long-lived child ends with its owner, also when the owner is killed: the Jupyter Server watches its parent, kernels get the parent-death signal, Neovim gets the PTY hangup. A MinerU parse relies on the safety net: after a killed backend it runs until it finishes or the next start reaps it.
- Safety net `lib/process_owner.py`: children carry `GIGACHAD_PROCESS_OWNER`. Startup kills what a dead backend left, shutdown kills what still carries its own mark. Linux only.
- Shell terminals are deliberately not marked: programs the user detached survive.
- Previews and factory runners outlive the backend on purpose.

## Frontend

### Data layer

- Every backend read and write goes through `src/frontend/lib/client/`: `http/` (requests, SSE), `api/` (one module per backend area), `streams/` (sockets and feeds), `state/` (shared values), `urls.ts`. It holds no UI; ESLint enforces the boundary.
- A page calls `configureClient` (`lib/clientSetup.ts`) before its first request. It is also what lets the phone UI and the desktop app reuse the layer. Tauri-aware code lives only in `lib/platform/`.
- User-wide values are resources (`state/resource.ts`, instances in `state/resources.ts`): one cached value, one request. A mutation sets its response or refreshes the resource, never a local copy.
- Freshness has three sources:
  - Lists with change rows: `watchDocumentLists`, mounted once in `AppShell`
  - Values without change rows: `revalidateOnActivation`, when a tab comes to the front
  - The factory: `WS /api/factory/changes`
- `StartupReadContext` bounds the first reads, shows failures in one banner and retries only the failed ones, so drafts survive.
- Use `appPath` (`lib/paths.ts`) and `apiRoot` (`lib/client/urls.ts`) for every address: a preview serves the app under a base path, and a hard-coded path breaks there.

### State and rendering

- Every tab stays mounted with its own surface, chat and top bar. The sidebar, the pickers and the prompt editor exist once per app (`AppChrome`) and act on the tab in front.
- A chat's messages belong to its tab (`features/chat/chatStore.ts`). A thread's live state belongs to the thread (`liveThread(threadId)`), so two views of one thread show the same run.
- Both sit on `lib/store.ts`, which changes synchronously: a `send` right after an `update` sees the new list.
- A streamed frame re-renders only the live turn and the readouts that show it. Nothing handed to a settled turn may change identity because the message list changed.
- Keep the `memo` on the wrapper around `Sidebar`, not on `Sidebar` itself: React 19.2 kept stale `useEffectEvent` closures in a directly memoized one.
- Heavy surfaces (PDF, canvas, architecture, diff, workbench, factory, settings) load through their `Lazy*` module. A static import of the target, also from a test mock, defeats the split.
- Conversations of chats and threads share one column and one turn card (`features/conversation/`, `packages/chat-ui`). What only one side has stays on its side.
- Tool rows render through registries: `features/conversation/tools/renderers.ts` for tool calls, `features/threads/renderers.ts` for extension items. Registration is a side effect of importing the registering module.
- `features/pi` never imports `features/factory`; shapes both need live in `lib/domain/factory.ts`. Features never import harness-bridge types.
- `/m` is the phone UI (`app/m`, `features/mobile`): its own screens on the same data layer.

### Settings

A new setting goes into exactly one registry:

| Follows | Registry | Stored in |
| --- | --- | --- |
| The user, to every device | `lib/settings/userSettings.ts` (defaults), `lib/user_settings.py` (schema) | `users.settings`, only what the user changed; cached in `localStorage` for the first paint |
| The device | `lib/settings/deviceSettings.ts` | `localStorage` only |

## Identity and access

- Production listens on loopback behind Tailscale Serve, which strips client-sent identity headers and injects its own. Exposing the backend directly breaks the whole model.
- `Tailscale-User-Login` names the user. Development uses `GIGACHAD_ENV=development` with `GIGACHAD_DEV_USER`, which has host access.
- **Host access** is the capability `gigachad.local/cap/host`. It guards everything that runs code or reaches the host: agent threads, factory, decisions, Neovim, shell, notebooks, workbench, LaTeX builds, mounting, redeploy.
- `X-Device-Id` attributes writes and suppresses echoes. It is never authorization.
- Agent threads need host access (403) and ownership (`lib/thread_owners.py`). Unknown and foreign threads answer the same 404, so existence never leaks.
- CORS does not protect WebSockets: every socket checks its origin itself (`backend/websocket_origin.py`). Production `GIGACHAD_CORS_ORIGINS` must be explicit.
- `/api/internal/tools` is authenticated only by genai-host's full token and has no user identity.

| File access | Policy |
| --- | --- |
| Everyone | The user's mounted roots and the worktrees of a mounted clone, always through `lib/file_roots.py` |
| Host access | Also the service user's home, except credential stores and env files (`lib/host_access.py`) |
| Mounted root | Readable in full, credentials included. That is why mounting is a host action |
| Listings | Honor layered `.gitignore`, hide LaTeX build output, never follow directory symlinks |
| Text | Non-UTF-8 is refused (415) instead of overwritten with loss |
| Share link | The secret grants one resource, as its owner without a device. Unknown and revoked secrets answer the same 404 |

## Persistence and synchronization

| Data | Authority |
| --- | --- |
| Chats, projects, notes, canvases, prompts, model configuration | PostgreSQL `documents`, through the domain stores on `lib/data_store.py` |
| Uploads, PDF library, extracted Markdown and images | PostgreSQL assets (`lib/asset_store.py`), copied to the Nextcloud mirror. The mirror is read back only to restore a missing MinerU image |
| Mounted files | The disk file. Projects and chats store its path, never a copy |
| Workbench documents | Disk, under `GIGACHAD_BASE_DIR/workbench` |
| Architecture | `docs/architecture/` of the linked clone when present, else PostgreSQL `graph/<slug>/` |
| PDF annotations | A canvas keyed by the PDF's SHA-256: copies share it, renames keep it, changed bytes start fresh |
| Agent threads | The Pi engine; moved and frozen threads in genai-host's threads store. The backend holds ownership, configuration, workspace and UI-only parts |
| Factory state | The factory core (`~/.pi/agent/factory`). The backend keeps none |
| User memory | memory-store files under `~/.pi/memory_store`, read and written only by genai-host |
| Decision asks | PostgreSQL, host-wide: no user column |
| Diff notes, drafts, device settings | The browser |

- Stores are scoped to the authenticated user at construction. No store operation takes a user id.
- Writes check the revision they read. `DataStore.apply(writes, deletes)` is atomic: one stale revision aborts the batch.
- `documents.meta` caches chat tree metadata and outgoing references, so listings and delete cleanup never read bodies. It is derived: missing or stale meta is rebuilt from the body.
- Development and production have separate databases but share the document mirror, the Pi engine, genai-host's Pi agent directory and the factory.
- `db/schema/` holds numbered steps with recorded checksums. An applied step is frozen: a change is always a new file.
- Setup, credentials and recovery: [database setup](database-setup.md).

### Change delivery

```text
committed write -> changes row -> PostgreSQL NOTIFY -> ChangeBroker (per worker)
  -> /api/sync/stream (SSE, per user) -> the client refetches the resource
```

- Events carry metadata, never content.
- The stream resumes from the last applied sequence and replays the latest change per resource. A lagging subscriber is closed and recovers through replay.
- Readers wait for the stream's cursor (`syncCursorReady`) before their first read, so a write racing the read still arrives as an event.
- Superseded rows are deleted on write, so the log keeps about one row per resource.
- A device does not see its own changes unless it asks to.
- Disk files written through the app record a change keyed by their absolute path (`lib/disk_files.py`). Writes by other programs reach the browser through `WS /api/files/watch`.

### Canvases

- `canvas_mutations` is the ordered, idempotent log, `documents` holds the materialized snapshot. Both change in one transaction under the document's row lock (`lib/canvas_store.py`).
- Clients send batches with mutation ids, so a retried batch applies once.
- Canvas undo is local editing history and separate from the undo of a resource deletion.

### Renames and moves

- `lib/project_rename.py` rewrites every exact reference and the key in one transaction, then records changes that carry the new key. Devices move their tabs instead of closing them.
- A project rename also moves its workbench folders on disk before the transaction. A failed transaction moves them back; a crash in between is not recovered.
- Renaming a file of a LaTeX project rewrites its references in `.tex` and `.bib` (`lib/latex_references.py`). A failure there is logged and keeps the rename.
- Every change of `project.json` goes through `ProjectStore`'s reread-and-reapply loop: devices edit it concurrently.
- A name in use is refused, never overwritten.

### Deletion

- `lib/references.py` is the one model of what references what. A delete commits first and then releases derived data nobody else references, so a failed delete never loses shared data.
- Released: uploads, library PDFs, annotation canvases, sandbox state, workbench folders. Never deleted: MinerU output, mounted files, the mirror.
- A workbench document's whole folder goes from disk. That is final once the deferred delete has fired.
- Nothing purges orphans automatically: `python -m lib.references --dry-run` (from `src/`) lists them.
- Deletions in the UI are deferred with one undo. Scheduling the next one or hiding the page commits the pending one.

### Share links

- Only the secret's SHA-256 is stored, one link per resource. Creating again rotates, revoking deletes.
- The row references its resource by foreign key: it follows renames and dies with it.
- Canvases are edited together with the owner, everything else is view-only. A new kind is an entry in `lib/share_links.py` plus its referencing column.

## Models and chat

- Every model call of the backend goes through `lib/completions.py` to genai-host's gateway, Ollama models included. Provider logins and keys live in Pi, not in the backend.
- Stored model selectors keep their historical spelling and are translated in one place (`pi_models.gateway_model_id`). A model the gateway does not serve fails with its name; nothing falls back silently.
- The backend's only write into Pi's agent directory is the `ollama` entry of `models.json` (`lib/pi_models_json.py`).
- `/api/chat` streams one turn as SSE. A request on a dead connection is sent again, so a reply may be generated twice.
- Tools of the local chat live in `lib/tools.py`. Unknown tool names from old clients are dropped, not refused.
- Editing a question removes it and all later turns, saves, then sends. A failed save keeps the turns.
- Deep research runs one at a time per worker: GPT-Researcher takes its configuration from the process environment.
- The local chat has no memory. User memory belongs to agent threads.

### Attachments and extraction

- A mounted file is a live reference (`Attachment.vaultPath`), read again on send and on open. A missing one keeps its last text, read-only. Pasted images and drawings are snapshots.
- Text edits save to the source first, then update the chat.
- The PDF library is keyed by file name, its extraction by the name's stem: another PDF with the same name replaces both.
- Extraction runs in one queue per backend process. While a changed PDF is parsed again, the old text stays in use.
- `MINERU_SERVER_URL` selects a remote parser: [remote inference](remote-inference.md).

### Sandbox

- Runs are scoped by user, chat and sandbox scope and serialized within one worker. Two workers can still run one scope at once.
- A run stores its workspace, outputs and record when it returns, independent of saving the chat. A failed run records itself and leaves the last good workspace active.
- A recorded tool call id is replayed, not run again.
- The container reaches models only with the gateway token.

## Agent threads

A thread is an agent session in the Pi engine, the only engine. Decision: [ADR 0003](adr/0003-pi-as-agent-runtime.md); gateway and Pi extensions: [Pi in gigachad](pi-migration.md).

```text
browser -> /api/threads/* + WS /api/threads/ws -> lib/engine.py
  -> genai-host /engine/* -> harness-bridge Pi engine -> Pi process per running thread
                                                       '-> MCP: gigachad tools, factory tools
```

### genai-host

- Only `lib/genai_host.py` knows its URL and token, only `lib/engine.py` speaks its engine routes. Engine errors are mapped by their code, never by status.
- Two tokens: the full one opens every route, the gateway one only `/v1/*`. Sandboxes and containers only ever get the gateway token.
- The gateway's routes sit on one `CompletionBridge` (`packages/completion-bridge`), which runs the completions and reads catalogue and quota. genai-host picks its adapters (Pi, OMP) when it creates the bridge and knows nothing else of them. It imports nothing of harness-bridge, which runs the threads.
- genai-host holds no runs: they continue across restarts of genai-host and the backend, and without any client.
- Thread events resume from a cursor sent as the socket's first frame, never in the URL.
- Images travel as ids, never as base64.
- Threads of the retired engine keep their ids (`genai-host/src/engine/threadsStore.ts`): moved ones continue as a Pi session under the old id, frozen ones are read-only.

### Roles and places

- A thread stores only its role and what the user changed (`lib/thread_configs.py`). Its harness, model, tools, extensions and context files are resolved from these layers, the later one winning:
  1. Global place file `~/.config/agents/place.md`
  2. Role file `roles/<role>.role.md`: `coding`, `supervisor`, `workbench-<kind>`
  3. The repository's `.agents/place.md`, as committed on the default branch: an edit counts once it is merged
  4. The thread's deviations
- genai-host alone resolves; the backend asks it. It resolves again before every turn, so an edited file reaches existing threads. A running turn is never changed.
- A thread's harness never changes.
- The user's skill library (harness-bridge `listSkills`, `readSkill`: `~/.os/chezmoi/dot_agents/skills`, helper files from its deployed copy `~/.agents/skills`) is no part of a place, so it costs no context: `thread_sends.send` puts a skill into the message that calls it with `/skill:<name>`.

### Tool server

- genai-host serves one MCP server, `gigachad` (`genai-host/src/tools/`): terminal, web, browser, intercom, secrets, memory, widgets, file previews. Each thread gets a grant for the tools its role lists; deleting the thread revokes it.
- Supervisor threads also get agent-factory's tools, through a grant issued by the `factory` CLI.
- **Secrets**: a tool asks, the user answers in the browser with a `bw://` or `op://` reference or a value. A value is never stored, logged or shown to the agent, which gets a handle. The owner's allow list (`GIGACHAD_SECRETS_FILE`) is refused when others can read it.
- **Browser**: every thread has its own agent-browser session. The Browser panel watches it over genai-host and can take control; while it does, the agent's actions are refused.
- **Memory**: memory-store's `user_memory` plugin owns format and rules. Only genai-host uses it, the memory window included (`/api/pi/memory/*` relays). No Python code touches memory.

- **Widgets**: `show_widget` shows the user an HTML page in the thread. The pages are untrusted: served and framed in a sandbox with an opaque origin and no network access from scripts. Each version is a UI-only part of the thread.
  - Script errors of an open widget are stored as pending context (at most three per version) and reach the agent before the next message.
- **Shown files**: `show_preview` publishes a file inside the thread's working directory. Symlinks out of it are refused. HTML gets the same sandbox as a widget.

### Ownership and adoption

- Every thread is registered to its creator before its id reaches a browser.
- Terminal Pi sessions become the owner's threads (`lib/factory_sessions.py`): a sweep adopts what no user owns once it is a minute old.
- Development and production share one engine, so each backend records the threads it creates in a shared file and adoption skips them. Without that record one instance would adopt the other's threads.
- Side questions (`/btw`) are hidden forks: owned, but in no list.

### Workspaces

- Role `coding` asks for its own worktree. In a repository registered with the factory, each thread works in its own factory workspace, forks and side questions in their opener's.
- A new thread starts from the branch picked in the composer, by default the one the checkout is on (`workspaces.targets`), and merges back into it. Only a landing on the repository's default branch is pushed and deployed; one on any other branch stays local.
- A worktree's session belongs to its repository: its file lies in the repository's session folder, so `pi -r` there lists it, while the header's `cwd` names the worktree it runs in. Once the workspace ended, `moveSession` sets that to the repository.
- `lib/thread_workspaces.py` is the only writer of that link and reaches the factory only through its CLI. Only the opening thread releases the workspace.
- Landing, review and sync with the target branch are the factory's. The backend tells the thread about a conflict once.
- Review and merge are asked for by the agent's tools `review_fix_merge` and `merge_now` or by a click, held by its tool `hold_merge`, and carry on by themselves (`lib/workspace_follow_ups.py`), with no browser open and across restarts: findings and failed landings go back to the agent. Each step is claimed on the thread's row before it runs, so it happens at most once. An injection is repeated only when it provably never reached the engine (`EngineUnreached`).
- What the backend tells an agent by itself is injected context (`engine.inject`), never a user message: the agent must be able to tell what the user said. `thread_sends.send` is for user messages only, since a merge that did not start yet waits for the turn they start, and they reset a used-up review limit.
- Only a landing, or archiving or deleting the opening thread, ends a workspace; its age never does. The folder of a landed one is gone.
- After a landing the thread's next message opens a fresh workspace from the target and moves the engine session there (`workspace_for_turn`, `moveSession`), so one conversation spans many merges. The binding changes last: a failure in between leaves the landed one and the next message retries. The agent is told, since its history names a folder another session may hold by now.
- An engine older than the code cannot move sessions, and is replaced only once no session runs a turn. The send is refused before a workspace is opened, and the browser holds the message and repeats it until it goes out. A page reload loses it, as it does held follow-ups.
- A released workspace is never replaced: its branch may hold work the target lacks. A workspace the factory no longer knows counts as released.

## Agent factory

The factory is `packages/agent-factory`, installed as a release and run through its CLI. Behaviour, states and checks: [agent factory](agent-factory.md). The backend keeps only this:

- **CLI**: `lib/factory_cli.py` runs `factory <action>` once per call and passes the core's JSON through. The command is resolved per call, so a newly promoted release serves the next call without a restart.
- **Refusals** keep the core's code: `invalid` 400, `not_found` 404, `busy` and `refused` 409, `failed` 500. No CLI: 503 `factory_plugin_missing`.
- **Own behaviour**: deleting a merged task reverts its commit in the checkout, after a dry run that refuses conflicts. The revert comes last because it rewrites files a dev server watches.
- **Task diffs** come from the repository's refs, not from the task's folder: the factory reuses folders.
- **Answer types** in `src/frontend/lib/factory-answers/` are committed copies from the installed release, so builds without a release pass. `scripts/sync-factory-answers.sh` writes them; never edit them.
- **Decisions** (`lib/decision_asks.py`): an answer is stored first, then delivered to the asking session. A failed delivery keeps the answer.

### Previews

| | Task preview (`lib/factory_preview.py`) | Live preview (`lib/workspace_preview.py`) |
| --- | --- | --- |
| Shows | A plain export of a task's code | The workspace's folder, with hot reload |
| Starts | From the task view | When the user selects it; reading its status never starts one |
| Database | Empty | Empty, or a fresh copy of the development database (`database: copy`) |
| Ends | On stop or task removal | When idle for 15 minutes, when two others of the repository are newer, or with its workspace |

- Both are defined by the `preview` section of `factory.yaml` and share ports 8100-8199, the state root and one file lock.
- A preview runs agent code as the host user. The gate lets only host logins through and gives previews an origin of their own, apart from the real API.
- Preview processes get a minimal environment, never the backend's. A preview starts no background work of the real factory and leaves follow-ups of other instances' threads alone.
- A preview's genai-host shares the machine's Pi engine and sees the owner's real threads. It may change only threads it created; everything else answers 409. A new route that changes a thread must use the `changes_thread` dependency.

## Neovim and shell

- One `nvim` PTY per `WS /api/neovim/session`, drawn by xterm.js. Needs host access, `nvim` on the backend's `PATH` and the user's Neovim configuration. It is host code execution.
- Each document is a private temporary copy. `:w` goes through the browser to the document's normal save path, validation included; a failed save leaves the buffer modified. Disconnecting loses unsaved text.
- Incoming changes merge into a modified buffer without conflict markers, and overlapping lines take the incoming text (`lib/text_merge.py`). `:w` merges first, so it never overwrites an edit the user has not seen.
- The clipboard is the browser's, never the server's.
- Keymaps that notify the browser are one list, `neovim_session._KEYMAPS`. Frame types: `features/editor/neovimProtocol.ts`.
- A hit-enter prompt would block Neovim's RPC, so the session turns `more` off after loading the user's configuration.
- The shell terminal is one login shell per tab. It ends with the tab, a disconnect or a backend restart.

## Jupyter notebooks

- **One server**: only `lib/jupyter.py`, inside the Jupyter service, knows the Jupyter Server. Workers go through `lib/jupyter_service.py` and never hold a `JupyterHost`: each would get its own server and kernels. Kernels survive a backend reload.
- **One place in the frontend**: `@datalayer/*`, `@jupyterlab/*`, `@jupyter/*` and `@lumino/*` are imported only in `features/notebook/` (ESLint enforces it).
- **Proxy** `/api/jupyter/server/`: an allowlist of kernel, session and status paths. The server's token is added there and reaches neither the browser nor a kernel. Contents and terminals of the Jupyter Server are closed on purpose.
- **Kernels** start only through `POST /api/jupyter/kernel` and are keyed by the notebook's resolved path. A rename moves the kernel, a delete or closing the last tab ends it, two idle hours cull it.
- **Environments**: a `.venv` near the notebook is offered as a kernel. A missing `ipykernel` is installed into it on first start.
- **Files**: the file API owns load and save, the library only edits the model. Saving keeps the file's formatting and skips equal content. Incoming edits merge per cell; where both sides changed a field, the file wins.
- **With Neovim** the model in the browser is the only truth. Neovim holds the notebook as percent text (`notebookText.ts`), and `:w` is refused while the notebook holds a change that text has not seen.
- **Dependency traps**: the package overrides and the ban on patch-package are in [AGENTS.md](../AGENTS.md#packages).

### Release of the jupyter-react fork

`@datalayer/jupyter-react` is a tarball of the fork `patrickab/jupyter-ui`: it adds the `editorExtensions` prop that cell highlighting needs ([upstream PR](https://github.com/datalayer/jupyter-ui/pull/515)). Once that is on npm, set the npm version and delete this section.

```bash
# in ~/git/jupyter-ui: remotes `origin` (upstream) and `fork` (patrickab), Node >= 20
git fetch origin && git checkout feat/notebook-editor-extensions && git rebase origin/main
git push --force-with-lease fork feat/notebook-editor-extensions
V=$(node -p "require('./packages/react/package.json').version"); N=1   # N counts fork releases
git checkout -B release/$V-gc.$N feat/notebook-editor-extensions && npm install
cd packages/react && npm version $V-gc.$N --no-git-tag-version && npm run build:lib
mkdir -p /tmp/fork-pack && npm pack --pack-destination /tmp/fork-pack && cd ../..
git add packages/react/package.json && git commit -m "chore(release): $V-gc.$N"
git push -u fork release/$V-gc.$N && git tag v$V-gc.$N && git push fork v$V-gc.$N
gh release create v$V-gc.$N /tmp/fork-pack/datalayer-jupyter-react-$V-gc.$N.tgz -R patrickab/jupyter-ui --title "$V-gc.$N" --prerelease --notes "Tarball only."
# in src/frontend of this repository
npm install https://github.com/patrickab/jupyter-ui/releases/download/v$V-gc.$N/datalayer-jupyter-react-$V-gc.$N.tgz
```

## Workbench

```text
open a file -> POST /api/workbench/prepare -> path on disk + working folder + kind
  -> WorkbenchFrame: Neovim | rendered view | chat (a thread of role workbench-<kind>)
any writer -> WS /api/files/watch -> every open view follows -> Neovim merges
```

- Agents edit files on disk, so a stored document moves to disk on its first open and stays there. Notes are never moved and never open in the workbench.
- Prompts are `templates/workbench/<kind>.md`, carried by the role. The backend never renders them.
- Chats are linked to a file, a LaTeX project folder or a canvas in `workbench/chats.json`, written only by `lib/workbench/links.py`. After a move the next message tells the agent the new path.
- A rename keeps the workbench and its Neovim session mounted, so unsaved text survives.
- `lib/file_watch.py` watches a file through its parent folder: a watch on the file itself misses saves that replace it by rename.
- Users who share a project slug share its workbench folder.
- Moving hosts needs the same absolute `GIGACHAD_BASE_DIR`, plus `~/.pi/agent/sessions`, `~/.pi/agent/factory/sessions` and `~/.local/state/gigachad-bot/threads`.

### LaTeX

- `latex.project_of` finds the root document: a `% !TEX root` line in the first 5 lines, the file itself, `main.tex`, then the only root document of the folder. It never reads above the mount.
- Builds queue per project and publish the last good PDF atomically under a new name, so a viewer never reads a half-written file. Output lives in `.latex-build/` and is hidden everywhere.
- The browser queues a build on any change in the folder. Agents therefore never compile.
- SyncTeX maps both ways (`lib/synctex.py`). Beamer reports only the end of a frame, so a clicked word refines the line.
- A pasted image is stored in `imgs/` beside the document and inserted as a reference.

### Presentations

- A template set is a folder in `templates/latex/` with `template.toml` and `skeleton.tex`; `primitives/` makes it a presentation set. Editing rules: [templates/latex/AGENTS.md](../templates/latex/AGENTS.md).
- A project copies its set's files and may diverge, so it builds anywhere.
- A document is a presentation when its `\usetheme` names a presentation set. Nothing is stored.
- Presenter and audience windows talk over a `BroadcastChannel`. The presenter keeps the PDF it opened with, so a rebuild needs a reopen.

## Architecture workspaces

- All `.c4` files of a workspace merge into one LikeC4 model. The text is the only model: diagram edits are syntax-tree edits of the sources (`src/c4`).
- An edit reads the workspace, applies it in the LikeC4 service, parses again and commits only what changed, retrying on a lost race (`lib/architecture_service.py`).
- Only changed files that already existed are revision-checked. Two devices creating or deleting the same file can overwrite each other; accepted, as one user edits one workspace.
- On disk, files are replaced one by one: a batch is not atomic there.
- Layouts are LikeC4's own files in `.likec4/`. An invalid one falls back to automatic layout.
- A linked clone is matched by folder name and project slug. Switching the mount's worktree does not move the source.

## Git

- Diffs compare the working tree with `HEAD`. Review notes are anchored by text and context, not by line number, and stay in the browser.
- New worktrees go to `~/git/worktrees/<repository>/<name>`, the layout the agents use as well.
- The main checkout is never pulled or switched. Dirty worktrees and unmerged branches need confirmation, remote branches are never deleted.
- Remote git runs without prompts and with the user's SSH configuration only, because the service sandbox cannot read `/etc/ssh`.

## Provider usage

- `GET /api/provider-usage` relays genai-host's `/usage`: the subscription limits of each provider Pi is logged in to.
- A failing provider keeps its last good report for up to an hour, then shows as unavailable.
- A weekly value never stands in for a missing five-hour limit.

## Redeploy

- `POST /api/deploy/redeploy` starts `redeploy.sh` as its own systemd user unit, so it survives the backend restart it causes. A second start while one runs answers 409.
- Steps, verification and rollback: [deployment](deployment.md).
