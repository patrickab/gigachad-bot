Refreshed from fac155f2 on 2026-12-24 with /repomix.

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

- **`src/lib` is split into packages**, one per concern, each with its own modules, tests and dependencies. Which package may import which, and which of its modules others may use, is declared in `[tool.importlinter]` of `pyproject.toml` and enforced by the types check, so lower layers stay free of the higher ones.
- **`deploy/addresses.json` is the home of every port and loopback address**, also of the preview ports and the HTTPS ports in the tailnet; the table above is a copy for reading. Shell reads it with `address` (`deploy/lib.sh`), Python with `lib.foundation.addresses`, TypeScript by importing the file. Environment variables such as `GIGACHAD_BACKEND_URL` override single addresses.
  - Packages under `packages/` never import it: genai-host passes them what they need. Browser code gets its value from `next.config.mjs` at build time.
  - systemd units keep literals, compared with the file by a test.
- What differs per machine (its name, its tailnet, its capacity) comes from the optional machine file, read only through `packages/machine-settings`. Tailnet addresses are derived from it; without a `tailnet` the loopback address or nothing takes their place.
- `run.sh` starts all of them. Only the backend ending ends the run: the frontend and genai-host are started again.
- `run-backend.sh` starts LikeC4, the Jupyter service and the plugin service before the workers. LikeC4 failing its health check fails the launch.
- **Never block the event loop**: store, file and git IO blocks, so its handler is a plain `def` or uses `asyncio.to_thread`. One blocking `async def` stalls every request and stream of the worker (`tests/test_route_concurrency.py`).
- **Several workers run in production**: state in process memory is per worker. What all must see goes through PostgreSQL (rows, `NOTIFY`, advisory locks), a file lock or a single process of its own.
- The Jupyter service, the plugin service or PostgreSQL failing its health check fails the launch too. Once running, one of the backend's services ending ends the others.
- PostgreSQL runs in Docker, one container per profile: development `127.0.0.1:5432`, production `127.0.0.2:5433`. Previews and app slots of both keep their databases on the development server. Every launch brings the container to `compose.yaml`, recreating a changed one on its data volume, which drops its open connections.
- In development genai-host restarts itself only after a commit that touches `genai-host/`, `packages/` or `bun.lock`. Uncommitted edits need a restart by hand.
- `openai` is imported on first use: a module-level import moves its cost into startup.
- Upstream failures escape the routes and are mapped once, in `UPSTREAM_ERRORS` (`routes/upstream.py`): unavailable 503, unexpected answer 502, a refusal keeps its status. A preview that cannot be set up (`PreviewError`) answers 503 there too. LikeC4 failures are mapped in `server.py`.
- `TransferMiddleware` (`backend/http_plumbing.py`) adds weak `ETag`s and brotli or gzip to whole `200` JSON and text bodies. Streams, files, ranges and routes with their own strong validator pass through; a route's weak `ETag` is kept and its body still compressed.

### Child processes

- The backend's long-lived children end with it, also when it is killed: the Jupyter Server watches its parent, kernels get the parent-death signal, Neovim gets the PTY hangup, a plugin's server ends when its stdin closes. A MinerU parse relies on the safety net: after a killed backend it runs until it finishes or the next start reaps it.
- Safety net `lib/foundation/process_owner.py`: children carry `GIGACHAD_PROCESS_OWNER`. Startup kills what a dead backend left, shutdown kills what still carries its own mark. Linux only.
- Shell terminals are deliberately not marked: programs the user detached survive.
- Factory runners and app slots run in systemd units of their own and outlive the backend. A preview outlives only a backend reload: restarting the backend service ends it.

## Frontend

### Data layer

- Every backend read and write goes through `src/frontend/lib/client/`; the Neovim, shell and Jupyter connections take only their address from it: `http/` (requests, SSE), `api/` (one module per backend area), `streams/` (sockets and feeds), `state/` (shared values), `urls.ts`. It holds no UI; ESLint enforces the boundary.
- A page calls `configureClient` (`lib/clientSetup.ts`) before its first request. It is also what lets the phone UI and the desktop app reuse the layer. Tauri-aware code lives only in `lib/platform/`, which `eslint.config.mjs` enforces.
- The theme scripts of `app/layout.tsx` run before any module: they are the source text of functions in `lib/clientSetup.ts`, `lib/platform/desktop.ts` and `lib/theme/startupTheme.ts`, which the app also calls. Such a function uses only its parameters and browser globals, never an import or a constant of its file.
- Performance records of the page (`lib/perf`): the app's page and the phone's frame turn them on, the share and presentation pages do not. Then every request carries `X-Trace-Id` and `X-Page`; views mark what the user waits for with `startInteraction` and `interactionPainted`. Records never hold user text, paths or ids.
- User-wide values are resources (`state/resource.ts`, instances in `state/resources.ts`): one cached value, one request. A mutation sets its response or refreshes the resource, never a local copy.
- A value the backend announces as changed is a resource too: a view reads it with `useAnnouncedResource` and calls `readAgain` on the notice. Summary, items and history of an open thread stay outside (`state/liveThread.ts`), as their reads are ordered with its event stream.
- Where fresh values come from:
  - Lists with change rows: `watchDocumentLists`, mounted once in `AppShell`. The phone has no `AppShell`: its lists subscribe themselves
  - Plugins, project lists with folder entries or architecture sources, and architectures: `revalidateOnActivation`, when a tab comes to the front
  - Mount trees, worktrees and git marks: `watchCheckouts` over `WS /api/files/watch`, while the sidebar is open. `lib/host_files/checkout_watch.py` reports a checkout when git's answer for it changes; further saves of a changed file and a checkout above its folder limit are frames of their own, which the sidebar ignores. It follows no ignored file, no folder outside a repository and no checkout above its folder limit: `revalidateMounts` reads those when a tab comes to the front or the sidebar opens
  - The folder diff (`useRootDiff`) and a workspace's diff (`useLiveBranchDiff`): the same watch and its further saves, only while the view is visible. They poll only a checkout the server does not watch, or after a failed read
  - Threads: `WS /api/threads/ws`. A thread's workspace is polled
  - Open disk files: `WS /api/files/watch`
  - The factory: `WS /api/factory/changes`
- `StartupReadContext` bounds the first reads, shows failures in one banner and retries only the failed ones, so drafts survive.
- Use `appPath` (`lib/paths.ts`) and `apiRoot` (`lib/client/urls.ts`) for every address: a preview serves the app under a base path, and a hard-coded path breaks there.

### State and rendering

- A tab mounts its own surface, chat and top bar when it is first in front or previewed in the tab picker, and keeps them until it closes. A restored tab nobody opened yet is only its record in `TabManager`: renames, moves and deletions must work on that record, not inside the mounted content.
- The sidebar's content is loaded and rendered only while the sidebar is open. The sidebar, the pickers and the prompt editor exist once per app (`AppChrome`) and act on the tab in front.
- A chat's messages belong to its tab (`features/chat/chatStore.ts`). A thread's live state belongs to the thread (`liveThread(threadId)`), so two views of one thread show the same run.
- Both sit on `lib/store.ts`, which changes synchronously: a `send` right after an `update` sees the new list.
- A streamed frame re-renders only the live turn and the readouts that show it. Nothing handed to a settled turn may change identity because the message list changed.
- Keep the `memo` on the wrapper around `Sidebar`, not on `Sidebar` itself: React 19.2 kept stale `useEffectEvent` closures in a directly memoized one.
- What builds the sidebar's rows (`WorkspaceTree` in `SidebarBody.tsx` and its hooks) never subscribes to the tab in front, or a tab switch renders every row. `MarkedTree` below it marks the front tab's rows; actions read the tab when pressed (`useReadFront`).
- Heavy surfaces (PDF, canvas, architecture, diff, workbench, factory, settings) load through their `Lazy*` module or `next/dynamic` at their one use. A static import of the target, also from a test mock, defeats the split; lint refuses it for the panels in `ON_DEMAND_PANELS` (`src/frontend/eslint.config.mjs`), so add a new one there.
- Conversations of chats and threads share one column and one turn card (`features/conversation/`, `packages/chat-ui`). What only one side has stays on its side.
- The message box, its drafts and attachment previews are shared there too (`features/conversation/composer/`, `preview/`). One side adds its own actions through the box's slots (the chat its tools menu).
- Tool rows render through registries: `features/conversation/tools/renderers.ts` for tool calls, `features/threads/renderers.ts` for extension items. Registration is a side effect of importing the registering module.
- `features/threads` holds what the desktop's thread views (`features/pi`) and the phone share; the phone imports nothing from `features/pi`.
- `features/pi` and `features/threads` import of `features/factory` only the panel (`features/factory/panel`), which imports neither of them nor the rest of `features/factory`; shapes both need live in `lib/domain/factory.ts`. Features never import harness-bridge types.
- Following the phone offer stores the choice of the phone UI in the browser: a head script (`lib/settings/phoneStart.ts`) then sends the bare `/` on a phone-sized touch screen to `/m/sessions`, until the sessions screen's Desktop UI link clears it. A query or fragment (`?open=`, host hand-over) keeps the desktop page.
- `/m` is the phone UI (`app/m`, `features/mobile`): its own screens on the same data layer. It does not use the thread renderer registry: a new item also needs a case in `features/mobile/thread/transcriptParts.tsx`. The type check reports a missing `ThreadItem` kind, but not a missing UI part tool, which shows as JSON.
  - What a session shows (widget, file, app preview) opens above the chat as the `show` parameter of the thread's address: Back closes it and the chat keeps its place.
  - Rules both UIs need (workspace states, factory states and actions) come from `features/threads` or the desktop feature that owns them, never copied. Lint allows `features/mobile` to import only the features listed for it in `eslint.config.mjs`.
  - What the user typed is kept on the device until sent or saved: composer drafts in `drafts.ts`, unsaved file edits in `files/SourceEditor`.
  - `drafts.ts` also carries every send, outside the screens: a screen left during a send neither loses nor repeats the message. Never hold a draft or a sending state in a component.
- A new kind of tab needs an entry in `ITEM_KINDS` (`features/navigation/itemKinds.ts`) and a case in `WorkspaceSurface`; the type check reports either when missing. The entry also decides when two items are the same, what the performance records call them and which sidebar row is marked.
- Asking about or commenting on selected text goes through `components/content/passages`: a viewer supplies its root, a `read` that names the passage and its source, and who receives the comments. On a plan's page the chat it was opened from is asked and gets the comments. The diff review keeps its own notes so far.
  - A comment stores its quote, the text around it, its lines and a hash of the document. `locate` finds it again by plain comparison and never guesses: without one clear match the comment counts as changed.
  - Sending uses the places the last search found; it runs while the content changes, at most every 250 ms. Comments on a built PDF are instead found again in the saved source when sending. A document's bar removes comments from the store only once the send succeeded. A composer takes them out at once and puts them back when the send fails or the text was a command, so a reload in between loses them.
  - Highlights are CSS highlights, not elements: they survive re-rendering, but presses and hovers are found by position.
- In a factory task's changes, Ask opens a hidden read-only agent in the task's folder (`POST /api/factory/tasks/{id}/questions`), never a fork of the coder, which would carry the coder's factory tools; comments are the diff review's own notes and go to the coder

### Settings

A new setting goes into exactly one registry:

| Follows | Registry | Stored in |
| --- | --- | --- |
| The user, to every device | `lib/settings/userSettings.ts` (defaults), `lib/storage/user_settings.py` (schema) | `users.settings`, only what the user changed; cached in `localStorage` for the first paint; the owner's follow to the other hosts (`lib/machine_sync/settings_sync.py`). Every write records a change per setting, on which open pages read them again |
| The device | `lib/settings/deviceSettings.ts` | `localStorage` only |

## Identity and access

- Production listens on loopback behind Tailscale Serve, which strips client-sent identity headers and injects its own. Exposing the backend directly breaks the whole model.
- The backend and the preview gate refuse every HTTP request (403) and WebSocket whose `Host` they do not know, before an identity header is read (`KnownHostMiddleware` in `backend/websocket_origin.py`). A foreign name that resolves to loopback (DNS rebinding) makes its page same-origin, and Serve never strips the identity headers it forges. Known are loopback, the hosts of `GIGACHAD_CORS_ORIGINS` and this machine's own Tailscale name, never `*.ts.net`.
- `Tailscale-User-Login` names the user. Development uses `GIGACHAD_ENV=development` with `GIGACHAD_DEV_USER`, which has host access. A request gets it only without a Tailscale login and with a `Host` that names localhost, any other known host answers 401 (`request_login` in `backend/identity.py`).
- A login becomes a user only with host access or an entry in `GIGACHAD_ALLOWED_LOGINS` ([deployment.md](deployment.md#4-provide-secrets-and-configuration)). Every other tailnet login gets 403 and no account.
- **Host access** is the capability `gigachad.local/cap/host`. It guards everything that runs code or reaches the host: agent threads, factory, decisions, plugins, Neovim, shell, notebooks, workbench, LaTeX builds, mounting, redeploy.
- `X-Device-Id` attributes writes and suppresses echoes. It is never authorization. Each loaded page is a device of its own, its id held in memory only, so a browser's tabs hear of each other's changes. Devices unseen for a week are removed (`lib/storage/identity_store.py`).
- Agent threads need host access (403) and ownership (`lib/threads/thread_owners.py`). Unknown and foreign threads answer the same 404, so existence never leaks.
- The app refuses every HTTP request, reads included, whose `Origin` is present and untrusted: 403 before its route runs, a new route is covered by itself (`ForeignOriginMiddleware`). CORS alone only keeps a foreign page from reading the answer.
- Every host route also refuses a request without `Origin` whose `Sec-Fetch-Site` names another site (`host_access_only`). Without both headers it is a script or service and passes. The app's images, frames and links carry no `Origin` and may be cross-site, so their few GET addresses are exempt (`_EMBEDDED_PATHS` in `backend/websocket_origin.py`); a new one belongs there.
- Every route demands a right or stands in the written-out list of `tests/test_route_access.py`.
- CORS does not protect WebSockets: only their `Host` is checked app-wide, every browser socket of the backend checks its origin itself (`backend/websocket_origin.py`). The preview gate takes sockets and requests only from its own origin, lets other sites do no more than navigate to a preview, and then replaces the origin with the preview's own. Production `GIGACHAD_CORS_ORIGINS` must be explicit.
- `/api/internal/tools` is authenticated only by genai-host's full token and has no user identity.

| File access | Policy |
| --- | --- |
| Everyone | The user's mounted roots and the worktrees of a mounted clone, always through `lib/host_files/file_roots.py` |
| Host access | Also the rest of the file system, except credential stores, env files, the app's own secret files and system runtime folders (`lib/host_files/host_access.py`) |
| Mounted root | Readable in full, credentials included. That is why mounting is a host action |
| Listings | Honor layered `.gitignore`, hide LaTeX build output, never follow directory symlinks |
| Text | Non-UTF-8 is refused (415) instead of overwritten with loss |
| Share link | The secret grants one resource, as its owner without a device. Unknown and revoked secrets answer the same 404 |

## Persistence and synchronization

| Data | Authority |
| --- | --- |
| Chats, projects, notes, canvases, prompts, model configuration | PostgreSQL `documents`, through the domain stores on `lib/storage/data_store.py` |
| Uploads, PDF library, extracted Markdown and images | PostgreSQL assets (`lib/storage/asset_store.py`). Only library PDFs and MinerU output are copied to the Nextcloud mirror. It is read back to restore a missing MinerU image, and PDF chats read the extracted text there |
| Mounted files | The disk file. Projects store its path, chats also the text last read. An attached PDF is copied into the PDF library |
| Workbench documents | Disk, under `GIGACHAD_BASE_DIR/workbench` |
| Architecture | `docs/architecture/` of the linked clone when present, else PostgreSQL `graph/<slug>/` |
| PDF annotations | A canvas keyed by the PDF's SHA-256: copies share it, renames keep it, changed bytes start fresh |
| Agent threads | The Pi engine; moved and frozen threads in genai-host's threads store. The backend holds ownership, configuration, workspace and UI-only parts |
| Scheduled tasks and their last runs | PostgreSQL `scheduled_tasks`, `scheduled_task_runs`, per user (`lib/threads/scheduled_tasks.py`) |
| Factory state | The factory core (`~/.pi/agent/factory`). The backend keeps none |
| User memory | memory-store files under `~/.pi/memory_store`, written only by genai-host. Its Pi extension `genai-host/extensions/user-memory.ts` reads them into a session's prompt |
| Token usage | PostgreSQL `usage_*`, host-wide, rebuilt from the session files of Pi, OMP, Claude Code and Codex by `lib/model_access/usage_report.py`, with a copy of the other hosts' records kept by `lib/machine_sync/usage_sync.py`. Empty and without the dashboard in a live preview: `.docs/agent-factory.md`, "Live preview" |
| Project plugins | Disk, `~/.config/gigachad/plugins/<project>/<plugin>/`: one set per host, no user |
| Overrules of decisions taken for the owner | PostgreSQL `decision_overrules`, host-wide: no user column |
| Session reports of a removed feature | PostgreSQL `thread_log_entries`, `thread_decisions`, `thread_topics`: kept, nothing reads or writes them |
| Diff notes, drafts, device settings | The browser |

Four folders in the home directory hold state, and all but the zettelkasten are shared by several programs. Each can be moved; paths in this document name the defaults.

| Folder | Moved by | Default | Resolved by |
| --- | --- | --- | --- |
| Pi's agent folder, the factory's home `factory/` in it | `PI_CODING_AGENT_DIR` | `~/.pi/agent` | `pi_agent_dir()` (`src/config.py`), `piAgentDir()` (harness-bridge), `pi_agent_dir` (`deploy/lib.sh`) |
| Zettelkasten | `ZK_ROOT` (default set in `deploy/lib.sh`) | `~/zettelkasten` | genai-host (`src/zettelkasten/noteFile.ts`), threads editing notes |
| Memory store | `MEMORY_STORE_ROOT` | `~/.pi/memory_store` | `memory_store_root()` (`src/config.py`), memory-store itself |
| State folder `gigachad-bot/` | `XDG_STATE_HOME` | `~/.local/state` | `state_dir()` (`src/config.py`), `stateDir` (`genai-host/src/auth.ts`), `state_dir` (`deploy/lib.sh`) |

- Never build these paths elsewhere. Python resolves them at every call: a module constant would miss a test's environment.
- `completion-bridge` imports no harness-bridge and uses `getAgentDir` of the Pi SDK.

- Stores are scoped to the authenticated user at construction. No store operation takes a user id.
- A write is checked only when it passes the revision it read: `project.json` updates, the project catalog, prompts, model configuration, architecture, and every write and delete of a chat. Listing, branch, merge, move and delete of chats pass the revision they read themselves: after a conflict they run again on the newer chat, at most 10 times, then answer 412. A chat save is refused when its `expected_revision` is stale; without one it replaces the stored messages. A stale revision answers 412 (`StorageConflictError`), a taken name 409 (`NameTaken`). Assets are unguarded: the last writer wins. A write to a mounted file replaces it whole (`lib/foundation/atomic_write.py`).
- A write of a mounted file, note, project document or architecture source that names its `base`, the text it was made from, follows `text_over` (`lib/foundation/text_merge.py`): changes made since are merged in; changes to the same lines, and any change of a `.canvas` or `.ipynb` file (JSON a text merge would break), are refused (409). Without `base` it is unguarded. A mounted file that is gone is refused too (409, code `file_gone`), so an automatic save does not bring it back. Only an empty `base` creates it: an editor sends that with the user's second save by hand, never with a save of its own (autosave, closing, switching).
- `DataStore.apply(writes, deletes)` is atomic: one stale revision aborts the batch, that of a delete included.
- A moved chat carries its version on (`continued`). Started again at 1, it would reach the revision an open tab read before the move, and that tab's stale save would pass.
- `documents.meta` caches chat tree metadata, outgoing references and the uploads a chat shows, so listings and delete cleanup never read bodies. Missing or stale meta is rebuilt from the body, except `hosts` of an annotation canvas (the files opened with it): losing it lets cleanup delete annotations still in use.
- Development and production have separate databases but share the document mirror, the workbench folder, user memory, plugins, the Pi engine, genai-host's Pi agent directory and threads store, and the factory.
- `db/schema/` holds the base (`0057_schema.sql`), which creates the whole schema of a new database, and the numbered steps after it, all with recorded checksums. An applied file is frozen, the base included: a change is always a new file.
- A database from before the base goes on from it when it has every step the base replaced. Any other is refused at startup and stays unchanged.
- Setup, credentials and recovery: [database setup](database-setup.md).

### Change delivery

```text
committed write -> changes row -> PostgreSQL NOTIFY -> ChangeBroker (per worker)
  -> /api/sync/stream (SSE, per user) -> the client refetches the resource
```

- Events carry metadata, never content.
- A change gets its sequence number at commit, under a lock per user, so a user's changes are numbered in the order they become visible. The number an insert returns is provisional.
- The stream resumes from the last applied sequence and replays the latest change per resource. A lagging subscriber is closed and recovers through replay, and so is every subscriber once a lost listener connection stands again.
- Readers wait for the stream's cursor (`syncCursorReady`) before their first read, so a write racing the read still arrives as an event.
- All live streams share one heartbeat: the backend sends a visible `ping` every 15 s (`live_stream` and `heartbeat` in `backend/http_plumbing.py`), and a page reconnects one silent for about 45 s (`lib/client/streams/connection.ts`). Only a connection that already got a ping is judged, so a page also works with a backend that sends none. A new live socket of the shared core needs `heartbeat`.
- Superseded rows are deleted on write, so the log keeps about one row per resource.
- A device, which is one loaded page, does not see its own changes unless it asks to.
- Disk files written through the app record a change keyed by their absolute path (`lib/host_files/disk_files.py`). Writes by other programs reach the browser through `WS /api/files/watch`.

### Canvases

- `canvas_mutations` is the ordered, idempotent log, `documents` holds the materialized snapshot. Both change in one transaction under the document's row lock (`lib/content/canvas_store.py`).
- Clients send batches with mutation ids, so a retried batch applies once, as long as its log rows exist.
- A batch removes its canvas's log rows older than 30 days, never the newest revision's or rows older than the retention itself. A client asking to follow from below a gap gets `resync` and loads the snapshot again.
- Accepted batches reach a signed-in page over one `WS /api/canvases/ws` for all its canvases, since one SSE connection per canvas used up the browser's six per host. A share link's guest follows its one canvas by SSE, with its secret checked per update and when the link changes.
- Canvas undo is local editing history and separate from the undo of a resource deletion.

### Renames and moves

- `lib/content/project_rename.py` rewrites every exact reference and the key in one transaction, change records included. A document's rename or move records the new key or disk path, so other devices' tabs follow it. After a project rename only the acting page moves its tabs.
- What a rename changes in a stored canvas is also logged as that canvas's next revision. Without it an open canvas keeps the old path and writes it back.
- A project rename also moves its workbench folders on disk before the transaction. A failed transaction moves them back; a crash in between is not recovered.
- Workbench and plugins folders are one per host: a rename moves them only for a login with host access, and only while no other user owns a project of the old slug (`may_move_project_folders` in `lib/content/project_store.py`). Workbench folders also stay while another user's document names a path into them (`lib/content/project_rename.py`). Otherwise they stay, as do the stored paths into them.
- Renaming a file of a LaTeX project rewrites its references in `.tex` and `.bib` (`lib/host_files/latex_references.py`). A failure there is logged and keeps the rename.
- Card, tab and file changes of `project.json` go through `ProjectStore`'s reread-and-reapply loop: devices edit it concurrently. Deleting a chat rewrites its tab list in the same commit, guarded and retried the same way (`ChatStore`).
- A name in use is refused, never overwritten.

### Deletion

- `lib/content/references.py` is the one model of what references what. A delete commits first and then releases derived data nobody else references, so a failed delete never loses shared data. It sees only references of the same user in the same database, while workbench folders are shared more widely.
- A chat can show uploads stored under another chat's ID, as branches copy messages and merges move them: an upload stays while any stored chat shows it. Sandbox files stay likewise.
- Released: uploads, stored project documents, library PDFs, annotation canvases, sandbox files, workbench folders. Never deleted: MinerU output, mounted files, the mirror.
- A workbench document's whole folder goes from disk. That is final once the deferred delete has fired.
- Nothing purges orphans automatically: `python -m lib.content.references --dry-run` (from `src/`) lists them.
- Deletions in the UI are deferred with one undo. Scheduling the next one or hiding the page commits the pending one.

### Share links

- Only the secret's SHA-256 is stored, one link per resource. Creating again rotates, revoking deletes. Both are announced on the change channel (`UserScope.announce`), so an open guest stream ends at once on every worker.
- The row references its resource by foreign key: it follows renames and dies with it.
- Canvases are edited together with the owner, everything else is view-only. A new kind is an entry in `lib/content/share_links.py` plus its referencing column.

## Models and chat

- The backend's completions go through `lib/model_access/completions.py` to genai-host's gateway, Ollama models included. Provider logins and keys live in Pi, not in the backend.
- Stored model selectors keep their historical spelling and are translated by `pi_models.gateway_model_id` and its frontend mirror `gatewayModelId` (`lib/models.ts`): change both together. A model the gateway does not serve fails with its name; nothing falls back silently.
- The backend's only write into Pi's agent directory is the `ollama` entry of `models.json` (`lib/model_access/pi_models_json.py`).
- All completions run through Pi with Pi's own logins, so a switched Claude account is billed from the next request.
- A call refused with 429 for a used-up allowance is repeated as the backend's `relieve` says (another account or an API key), in completion-bridge for chats and by its extension `apiCreditsExtension.ts` in every agent's Pi, threads and factory agents. An agent reaches it through genai-host's `/v1/relief` and `/v1/spend` with the gateway token. A factory agent already waiting for a reset learns from genai-host's `/usage/credit` that paid credit takes over
- `/api/chat` streams one turn as SSE. A request on a dead connection is sent again, so a reply may be generated twice.
- A stopped chat or OCR stream closes its gateway request, which stops the model, and cancels the running tool. This holds only while every generator on the way is read inside `aclosing`.
- The local chat has no tools of its own: `lib/assistant/chat_tools.py` lists and calls those of the agents' tool server through genai-host's `POST /tools/chat`, without an agent session.
  - The route needs the full token and allows only the tools of one list, `CHAT_TOOLS` in `genai-host/src/tools/chatTools.ts`. A name added there is offered in the composer's menu, runs and gets a card without further code. A tool that needs an agent session does not belong there. Chats are open to logins without host access, so a tool added there must not reach the host. The memory tools read and change the host's one user memory: they stand in `HOST_CHAT_TOOLS`, which only the chats of a login with host access can see and call; the backend names such a login with every message to the route.
  - Unknown tool names from old clients are dropped, not refused. Stored calls of removed tools are still shown (`src/frontend/lib/toolCalls.ts`).
  - A model that cannot see images shows its plots unseen, and the page says so.
- A named chat is saved when a question is sent, with an empty answer so that messages stay pairs, and again when the answer ends. A reload in between keeps the question without its answer. An unnamed chat is not saved.
- Editing a question removes it and all later turns, saves, then sends. A failed save keeps the turns.
- MinerU runs in the heavy jobs' environment (`src/lib/foundation/heavy_jobs.py`); without a current one it fails with the install command.
- The local chat has no memory. User memory belongs to agent threads.

### Attachments and extraction

- A mounted file is a live reference (`Attachment.vaultPath`), read again on send and on open. A missing one keeps its last text, read-only. Pasted images and drawings are snapshots.
- An image of an agent thread's draft is an upload only so that it survives a reload: it is deleted once its message arrived, not while that is held, or when it is taken out of the draft.
- Text edits save to the source first, then update the chat.
- The PDF library is keyed by file name, its extraction by the name's stem: a different PDF with the same name, uploaded, mounted or from a project, replaces the PDF and deletes the old extraction. Attaching a mounted or project PDF, and opening a project PDF's agent chat, brings the library to that PDF first, so switching between two namesakes extracts again.
- Extraction runs in the backend, one MinerU process per PDF (`lib/content/mineru.py`). Mounted and project PDFs wait in a queue per backend process. One uploaded into a chat is parsed inside the send, outside the queue. A lock shared by all of them lets only one PDF be parsed at a time, and the queues pause before taking it, so that a waiting chat goes first.
- A request for a PDF already waiting or being extracted joins that extraction: one parse, stored for every request. A PDF that another process or a chat stored in the user's library meanwhile is not parsed again, neither by a queue nor by a chat.
- A PDF that failed in the queue is remembered by name and content hash for 10 minutes, per backend process (`lib/content/extract_queue.py`). In that time it is not queued again and the attach answer reports it as `extractionFailed`: an open PDF is attached again every few seconds and would otherwise repeat the failure without end.
- A missing or outdated heavy jobs environment is no failure of the PDF and is not remembered: every request tries again, and while it lasts the attach answer also carries `extractionAdvice` with the install command.
- A changed PDF drops its extraction at once. A chat attachment keeps its last text until the new one is there.
- `MINERU_SERVER_URL` selects a remote parser: [remote inference](remote-inference.md).

### Sandbox

- The sandbox is the external package `agent-sandbox` (Docker). It runs the scripts of plots, without network, files or secrets.
- A chat's figures, and the files older chats got from the removed workspace agent, are kept as long as a chat shows them (`lib/assistant/sandbox_files.py`).

## Agent threads

A thread is an agent session in the Pi engine, the only engine. Decision: [ADR 0003](adr/0003-pi-as-agent-runtime.md); gateway and Pi extensions: [Pi in gigachad](pi-migration.md).

```text
browser -> /api/threads/* + WS /api/threads/ws -> lib/threads/engine.py
  -> genai-host /engine/* -> harness-bridge Pi engine -> Pi process per running thread
                                                       '-> MCP: gigachad tools, factory tools
```

### genai-host

- Only `lib/model_access/genai_host.py` knows its URL and token, only `lib/threads/engine.py` speaks its engine routes. Engine errors are mapped by their code, never by status.
- Two tokens: the full one opens every route, the gateway one only `/v1/*`. Sandboxes and containers only ever get the gateway token.
- The gateway's routes sit on one `CompletionBridge` (`packages/completion-bridge`), which runs the completions and reads catalogue and quota. genai-host creates the bridge with the Pi adapter and knows nothing else of it. It imports nothing of harness-bridge, which runs the threads.
- genai-host holds no runs: they continue across restarts of genai-host and the backend, and without any client.
- Thread events resume from a cursor sent as the socket's first frame, never in the URL.
- A transcript's images travel as ids and are fetched one by one. Only the send that attaches an image carries it as base64.
- The store (`/library/*`, `genai-host/src/library.ts`) joins the sources of `packages/agent-catalogues`, the machine's one library of installed items (harness-bridge's `openLibrary`), the owner's own agents and connectors added by address. A new source is added in `agent-catalogues` alone.
  - The routes and the agents a thread can choose use the same library instance (`genai-host/src/engine/agents.ts`). In a preview, marked by `FACTORY_SANDBOX_ENV` (set, even when empty), it lies in `library/` below `GIGACHAD_TOOLS_STATE_DIR`, else in `~/.local/share/gigachad/library`, which development and production share.
- Threads of the retired engine keep their ids (`genai-host/src/engine/threadsStore.ts`): moved ones continue as a Pi session under the old id, frozen ones are read-only.

### Roles and places

- A thread stores only its role, its agent and what the user changed (`lib/threads/thread_configs.py`). Its harness, model, tools, extensions and context files are resolved from these layers, the later one winning:
  1. Global place file `~/.config/agents/place.md`
  2. Role file `roles/<role>.role.md`: `coding`, `supervisor`, `workbench-<kind>`. Each includes `thread.role.md`, the base with what every thread gets, and lists only what it adds: a tool added to `coding` reaches no other role
  3. The repository's `.agents/place.md`, as committed on the default branch: an edit counts once it is merged
  4. The agent chosen on top of the role `coding`, if any. Its version is fixed when the thread starts
  5. The thread's deviations
- genai-host alone resolves; the backend asks it. It resolves again before every turn, so an edited file reaches existing threads. A running turn is never changed.
- A thread's harness never changes.
- The user's skill library (harness-bridge `listSkills`, `readSkill`: `~/.os/chezmoi/dot_agents/skills`, helper files from its deployed copy `~/.agents/skills`) is no part of a place, so it costs no context: `thread_sends.send` puts a skill into the message that calls it with `$<name>` (`/skill:<name>` is still accepted).

### Tool server

- genai-host serves one MCP server, `gigachad` (`genai-host/src/tools/`): terminal, web, browser, intercom, subagents, secrets, memory, zettelkasten, widgets, file previews, project plugins, review and merge, worktree request, scheduled tasks, child sessions. Each thread gets a grant for the tools its role lists, the plugin tools only when its project has a plugin. Deleting the thread revokes it.
- Supervisor threads also get agent-factory's tools, through a grant issued by the `factory` CLI. Other threads have them from agent-factory's Pi extension, hidden until `/skill:factory` or `/skill:brainstorm`.
- **Secrets**: a tool asks, the user answers in the browser with a `bw://` or `op://` reference or a value. A value is never stored, logged or shown to the agent, which gets a handle. The owner's allow list is this host's file (`GIGACHAD_SECRETS_FILE`, refused when others can read it) plus the names from the settings, shared by all hosts.
- **Passkeys of agents** (`genai-host/src/tools/passkeys.ts`): a passkey is in the thread's Chrome only while the tool presses the page's button, in a virtual authenticator that ends with its debugger session. The site asked for is the open page's, never what the agent says. A new passkey is approved, and its vault checked, before the site registers it.
- **Browser**: every thread has its own agent-browser session. The Browser panel watches it over genai-host, which starts no browser, and can take control; while it does, the agent's actions are refused. The panel's tab goes 10 minutes after the agent's last call unless the user opened it or took control: a watched browser would never be idle.
- **Subagents** (`tools/subagents.ts`, over `harness-bridge/subagents`): `spawn_subagent` starts a hidden session in the thread's folder. The call names its tools and model, `roles/subagent.role.md` gives the rest.
  - Each report is added to the thread quietly, the one that leaves no other at work wakes it. A failed or cancelled subagent counts as ended.
  - They survive a restart of genai-host. Archiving the thread cancels them, deleting it also removes their sessions and reports. They start none of their own.
  - Agent-factory's Pi extension registers a tool of the same name, its scouts, whose reports wake nobody: threads that have gigachad's tool do not get it (`placeSetup`). The terminal Pi and the factory's own agents still use scouts.
- **Intercom**: all sessions share one message pool of harness-bridge (`harness-bridge/message-pools`), which stores a message before the tool answers and delivers it until the recipient's conversation holds it, also after a restart. `tools/intercom.ts` only says who is in the pool. How pools work: `packages/harness-bridge/.docs/message-pools.md`.
  - Messages lie in genai-host's tool state directory. One genai-host holds them open; one that cannot open them does not start.
  - A message to a deleted session goes back to its sender. An engine that does not answer never counts as a deleted session.
  - Terminal sessions the engine does not know are remembered for 30 days after their last call.
- **Memory**: memory-store's `user_memory` plugin owns format and rules. Only genai-host and its Pi extension use it, the memory view included (`/api/pi/memory/*` relays). No Python code touches memory.
- **Factory view of a session**: a sidebar tool may name a `companion`, a view that opens with its mode (`components/ui/snap-view/defineSnapView.ts`). The factory's is `factory-page`: the graph of the plans its sidebar lists and the factory's analytics. A tool may refuse the session in front (`isOfferedToSession`): the factory does for one known to have no waves or plans, and while that is unknown it shows no plans at all.
- **Zettelkasten**: its images lie together in `imgs`, which is no folder of notes, and notes name them from the zettelkasten's root, so moving a note breaks nothing. Only threads started in the composer (role `coding`) get its tools, not document chats, supervisors or terminal Pi. `zettelkasten_search` answers file paths as `$ZK_ROOT/...`, which agents read and edit with their own file tools. Pi's file tools expand no variables, so the Pi extension `genai-host/extensions/zettelkasten.ts` does it for them; it also marks a note they changed as unread, which a change through bash or another program does not. `zettelkasten_write` writes a new note: it returns at once and asks the thread's own model through `Engine.btw`: the whole context on cached input, no tools, nothing added to the conversation. genai-host stores the answer and keeps each write under way in a state file, so the next start writes a note that a restart interrupted. The `cheap` tier (`genai-host/src/gateway/cheapModel.ts`) then picks folder and tags; its failure leaves the note unsorted and untagged. The app reads and changes the files through genai-host, `/api/pi/zettelkasten/*`.
- **Widgets**: `show_widget` shows the user an HTML page in the thread. The pages are untrusted: served and framed in a sandbox with an opaque origin. Fetch, sockets and form posts are blocked, but scripts, styles and images load from any https address, so a page can still send data out in a URL. Each version is a UI-only part of the thread.
  - Script errors of an open widget are stored as pending context (at most three per version) and reach the agent before the next message.
- **Shown files**: `show_preview` publishes a file inside the thread's working directory. Symlinks out of it are refused. HTML gets the same sandbox as a widget.
- **Plots**: `show_plot` draws a Plotly figure from a script, run in the plot sandbox, or from a figure file of the working directory. A call with a script draws a numbered draft, which its agent gets as an image and the user sees in the call. A call with `draft` and `edits` draws a new one from its script, failed ones included. A call with only `draft` shows that draft, so nothing is shown that its agent has not seen. A chat whose model shows none gets its latest draft. Figures are written for white paper: copies, downloads and documents keep those colors, and only a dark app turns their lightness around while it draws them.
- **Saved visuals**: plots, diagrams and mind maps of chats and threads are stored only when the user presses Save, as documents of their own (`.plot.json`, `.diagram.md`), so they outlive their chat. Canvases show the live document. LaTeX, Markdown and notes get a copy that does not follow later changes: a plot as a still image (`lib/assistant/plot_image.py`; PDF for LaTeX, else PNG), a diagram as its text, in LaTeX as a PDF that the app draws (`diagramPrint.ts`) and the backend prints.

### Usage limits and child sessions

- `lib/threads/limit_resumes.py` notes a listed thread whose last turn failed on a rate limit while its provider's login is used up (`thread_limit_waits`), and sends it on when `provider_usage` tells quota again, two threads per pass. A throttle of a login with room is never noted: resuming it would loop. Factory agents wait in the factory instead.
- `lib/threads/child_sessions.py` starts a thread for another one (`child_sessions`) and wakes the parent with its last answer. Only the parent's own messages make it wait, so what the user writes to a child wakes nobody. A child in `thread_limit_waits` or with a subagent at work has not stopped. A result is told before it is noted: after a crash it may come twice, never not at all. Starts, messages and wakes of one parent's children hold one lock across the backend processes. A deleted child's row stays until its parent was told. Where a session gets no worktree, no child is started.

### Scheduled tasks

```text
window -> /api/scheduled-tasks ----\
                                    > PostgreSQL <- task_scheduler (every worker) -> new or existing thread
agent -> MCP tools -> /api/internal -/
```

- MCP is only the agents' way to edit the list: a tool server cannot start anything by itself, so the backend keeps the time (`lib/threads/task_scheduler.py`).
- **At most once**: a claim records the run and moves the next due time on in one transaction, before anything is sent. A run lost between claim and send ends as failed and is never repeated, since its prompt may have taken effect.
  - Only an engine that was out of reach gives the claim back, because then nothing was sent.
  - A worker holds a lock while it starts a run, so a slow start is never taken for a lost one.
- A run ends with the outcome of its turn. Until then the task starts no other run.
- A prompt into an existing thread counts as a message of the user. Between a landing and the turn the agent planned for after it, the prompt takes that turn's place.
- A task names its thread without a foreign key: a deleted thread has to pause the task, not delete it.
- A thread nobody owns, such as a terminal Pi session, cannot use the tools: tasks belong to a user.

### Ownership and adoption

- Every thread is registered to its creator before its id reaches a browser.
- Terminal Pi sessions become the owner's threads (`lib/threads/factory_sessions.py`): a sweep adopts what no user owns once it is a minute old, but never a session the engine calls hidden, as the factory creates its agents' sessions.
- Development and production share one engine, so each backend records the threads it creates in a shared file and adoption skips them. Without that record one instance would adopt the other's threads.
- Side questions (`/btw`) are hidden forks: owned, but in no list.

### Workspaces

- Role `coding` asks for its own worktree. In a repository registered with the factory, each thread works in its own factory workspace, forks and side questions in their opener's.
  - A new session usually takes over a spare: a hidden thread with its worktree and a running process, kept per place used in the last 24 hours (`lib/threads/spare_threads.py`). A place whose start the browser announces while the message is typed (`POST /api/threads/expected`) counts as used, so that the upkeep prepares one at once. Whatever a new thread gets at its start, a spare must get too or be replaced for.
- A new thread starts from the branch picked in the composer, by default the one the checkout is on (`workspaces.targets`), and merges back into it. Only a landing on the repository's default branch is pushed and deployed; one on any other branch stays local.
- A worktree's session belongs to its repository: its file lies in the repository's session folder, so `pi -r` there lists it, while the header's `cwd` names the folder it runs in: its worktree, or the main checkout while it reads ("Reading sessions" below). `moveSession` changes it.
- What the backend still has to do for a workspace (pending review or merge, worktree request, review rounds) is stored only by `lib/threads/workspace_follow_up_store.py`, which also has the locks and decides nothing.
- `lib/threads/thread_workspaces.py` is the only writer of that link and reaches the factory only through `lib/factory_client/factory_workspaces.py`, the typed client of its `workspaces.*` actions, which knows no threads. Only the opening thread releases the workspace.
- Landing, review and sync with the target branch are the factory's. A conflict is told once: by the factory's Pi extension within a running turn, else by the backend.
- A worktree follows its target branch: the factory merges new commits whose gates passed, into a resting workspace from outside, into a running one between two steps of its turn.
- A landing waits only for the blocking checks, Merge now for none. The full run follows on the landed commit; a failure there starts a repair task and never undoes the landing.
- Review and merge are asked for by the agent's tools `review_fix_merge` and `merge_now` or by a click, held by its tool `hold_merge` (`resume_merge` lifts that during a review), and carry on by themselves (`lib/threads/workspace_follow_ups.py`), with no browser open and across restarts: findings and failed landings go back to the agent. A review that failed judged nothing: the agent is told why and asks again with the same brief, no fix or merge follows, and it uses up one of the reviews the agent may start. Each step is claimed on the thread's row before it runs, so it happens at most once. Only a review's result is repeated until the engine answers, also over restarts: its injection key names the review request, and the engine gives a session one text per key. A conflict notice is injected again only when the engine provably did not take it (`_is_undelivered`).
- **Shown on top of the factory's answer** (`as_shown`), for the UI only:
  - How far the gates of a merge or full run are (`gate_progress`), read from the factory's file, never by a call
  - Every review of the workspace with its fix (`review_rounds`, table `workspace_reviews`, `lib/threads/workspace_reviews.py`), since the factory keeps only the latest review. The agent answers every finding by its id with its tool `report_fixes` (fixed, rejected or left open); one that never does leaves the findings without an answer. The next review is given the findings with their answers, and what it does not settle stays open under its old id. A rejection the reviewer does not accept is the user's to decide, once per finding: until the agent reported the ruling, it can start no review (409), while Merge now stays possible. The cheap model translates each review once for the user (`lib/threads/review_translations.py`): a summary, and per finding, tied to its id, the problem and its implications. It reads the findings and the code around their places from the git tree the review judged (`reviewed_tree`), without which it goes by the findings alone, as it does for one carried over from an earlier review. No request waits for it: until then the findings show as the reviewer wrote them, and the translation never reaches an agent. A failed review is a round with its reason, without verdict and findings
- `POST workspace/retry` tries a failed merge again with its gates, unlike `land`, which skips them.
- **A session counts as running while a subagent works for it** (`GET /api/threads/subagents`): its own subagents and scouts of the factory outlive the turn that started them. Subagents built into a harness run inside a turn. Waves are read separately (`useSupervisedWork`).
- **A central worktree is never merged or deleted while an agent works in it** (terms: `CONTEXT.md`), because both take the folder away. Sessions of other workspaces never matter.
  - A merge waits until every session that works in the worktree is idle, the opener, its forks and side questions alike, and then starts by itself. A session whose subagents work counts as working, also after its turn ended. A reading session does not work there: it holds up neither a landing nor a release and is not named in `waits_for`. A session the engine no longer knows counts as idle; an engine that does not answer keeps the merge waiting.
  - The idle check, the claim of the step and the landing happen under one hold of the workspace's `folder_lock`, which a message or harness command takes too: it either comes first, and the merge waits for its turn, or it runs as a reading turn beside the merge.
  - Only the asking thread's own turns in the worktree can call a merge off, by ending other than completed: the one it waits for, or the latest one. A message still queued there keeps it waiting.
  - The factory is the last guard, since some turns start without the backend (genai-host waking a session, a terminal Pi): it refuses to land or release with `busy` while a turn runs, and lets no turn begin from the start of a landing until the folder is freed or the landing failed. A running subagent holds a turn lock too (`workspace-turn-extension.ts`), which also keeps the target sync away. A queued one is the backend's check alone. The backend takes `busy` as "not yet": the merge goes on waiting, with no error and no attempt used up.
  - Deleting or archiving the opening thread is refused (409, naming the sessions) while another session of the worktree works. The opener's own running turn and its subagents are ended first.
- What the backend tells an agent by itself is injected context (`engine.inject`), never a user message: the agent must be able to tell what the user said. `thread_sends.send` is for user messages only, since a merge that did not start yet waits for the turn they start, and they reset a used-up review limit.
- A landing, archiving or deleting the opening thread, or parking ends a workspace. An ended one gives its folder back to the factory's pool, where another session may get it.
- **Parking**: a workspace unused for one hour gives its slot back, its open work committed to its branch (`park_unused`). Never with a turn, review, merge, conflict or process in it. Files git ignores are lost.
- A thread goes on after the end in a fresh workspace, and its engine session moves there, so one conversation spans many merges. After a landing only a worktree request opens it, from the target; after a release the next message does too, on the same branch. The binding changes last: a failure in between leaves the ended one and the next message retries. The agent is told, since its history names a folder another session may hold by now.
- An engine older than the code cannot move sessions or cannot make them read-only (`EngineOutdated`), and is replaced only once no session runs a turn. The send is refused before a workspace is opened, and the browser holds the message and repeats it until it goes out. A page reload loses it. Messages sent while the agent works wait in the engine instead: they survive a reload, but not a crash of the Pi service or of the session's own Pi process.
- A workspace the factory no longer knows counts as released, but is not gone on with: nothing tells what its branch held.

#### Reading sessions

A session with a workspace is either in its worktree or **reading**: in the repository's main checkout, read-only, without a slot. So the user can go on talking while the worktree merges and after it is gone.

| Situation | A user's message goes |
| --- | --- |
| The thread runs a turn | Into that turn, wherever it runs; refused (409) when that turn works in a worktree that landed or is merging |
| Its merge starts or runs | Into a reading turn, which neither pauses nor delays the merge |
| Landed | Into a reading turn: no workspace is opened |
| Released (parked) | Into a fresh workspace on its branch |
| Open, no merge under way, also one that still waits for idle sessions | Into the worktree; a reading session is moved back first |
| A worktree request is pending, no merge under way | Into the worktree the request asks for, after the request's task; the request is then done |

- Harness commands and `!` commands also read the main checkout while the merge runs and after the landing. After a release both are refused (409): the work is on the branch, not in the checkout.
- `place_for_turn` (`lib/threads/thread_workspaces.py`) decides this and holds the thread there until the turn started.
- **What the agent is told of its place** (reads the main checkout, new worktree, back in it, conflict, task it asked a worktree for) is injected context before the message (`engine.add_context`), one thin row in the chat. That it reads is told once per merge state (`thread_workspaces.told_reading`) and again after turns were removed, not with every message. Text the backend gives the agent by itself (a review, a fix, a conflict, a child's result) carries the same note of the folder at its start (`thread_workspaces.with_folder_note`).
- **One place for the fact**: the engine's session file holds the read-only mark beside `cwd`, both written at once, so a crash leaves neither without the other. The backend stores no copy and reads it from the summary (`is_read_only`, `isReadOnly` in JSON). Forks and side questions of a reading session read too.
- **Every move into the main checkout is read-only** (`engine.move_thread(..., read_only=True)`), also after a release and for the report after a merge. A session found there writable is moved again.
- **Enforced by a mount, not by the prompt**: the engine starts the session's Pi process through `bwrap` with the checkout, its `.git` included, mounted read-only. Tools, shell, extensions and subagents all get the system's read-only error; every other path stays as it is. `!` commands run with the same mount.
  - Never silently writable: without a working `bwrap` the turn fails with a message naming bubblewrap.
  - Processes of the `terminal` tool run outside the session's process, so the mount does not cover them: the tool refuses `start`, `send` and `keys` for a reading session.
- Tools and system prompt stay the same. Each message of a reading turn carries a note instead: the checkout cannot be changed, whether it holds the merge yet, and that a change needs `request_worktree`.
- What the backend tells an agent to do in the worktree (fix a failed merge, a conflict, a review's result) waits until that session is idle and has moved back. A click on Review during a reading turn is refused instead.
- **Worktree request**: a reading agent asks for a worktree with the tool `request_worktree`, giving the task it goes on with, and ends its turn. Only role `coding` has the tool.
  - Stored on the thread's row (`thread_workspaces.worktree_request`), beside a pending follow-up and never inside it: it survives a restart, and a second request replaces the first.
  - Carried out once the thread is idle, no merge of the workspace is under way and the thread's own follow-up is done: back into a worktree that is still open, else into a fresh workspace. The agent is then woken there with its task, at most once; only a wake that provably did not reach it is repeated.
  - Without a free slot or an answering engine it is tried again a limited number of times, then the user is told.

## Agent factory

The factory is `packages/agent-factory`, installed as a release and run through its CLI. Behaviour, states and checks: [agent factory](agent-factory.md). The backend keeps only this:

- **CLI**: `lib/factory_client/factory_cli.py` runs `factory <action>` once per call and passes the core's JSON through. Equal list reads at one time share a run. The command is resolved per call, so a newly promoted release serves the next call without a restart.
- **Refusals** keep the core's code: `invalid` 400, `not_found` 404, `busy` and `refused` 409, `failed` 500. No CLI: 503 `factory_plugin_missing`.
- **Own behaviour**: deleting a merged task reverts its commit in the checkout, after a dry run that refuses another checked-out branch, an open revert, merge or rebase, and conflicts with later commits or uncommitted changes. The revert comes last because it rewrites files a dev server watches.
- **Task diffs** are computed in the backend (`lib/factory_client/factory_task_code.py`). The task's folder counts only while git shows it on the task's branch, because the factory reuses folders; else the branch or the merged commit does. The base of an unmerged task comes from the factory (`base` of `tasks.diff`), which leaves out the predecessors a task is stacked on; a release without that field gets the merge base with the target.
- **Answer types** in `src/frontend/lib/factory-answers/` are committed copies of what `packages/agent-factory` of the same checkout publishes, so builds need no installed release. `scripts/sync-factory-answers.sh` writes them and the `openapi` check fails while one is stale; never edit them.
- **Decisions** taken for the owner (`lib/threads/decisions.py`): an overrule is stored first, then delivered to the thread of the session that decided. A session that is no thread of the app stays pending, and nothing sends it later. A failed delivery keeps the overrule.

### Previews

| | Task preview (`lib/previews/factory_preview.py`) | Live preview (`lib/previews/workspace_preview.py`) |
| --- | --- | --- |
| Shows | A plain export of a task's code | The workspace's folder, with hot reload |
| Starts | From the task view | When the user opens it, or the agent opens its address with the `browser` tool. Reading its status restarts one that crashed. For a released session, opening it first gives the session a worktree on its branch again |
| Database | Empty | Empty, or a copy of the development database that outlasts a stop (`database: copy`) |
| Ends | On stop or task removal | When the user closes it with no agent's browser on it, when idle for 15 minutes with none on it, when two others of the repository are newer, or with its workspace |

- Two more kinds: a **review preview** runs a wave's commit for its final review, behind a gate of its own. An **app slot** (`lib/previews/app_slots.py`) is a warm app that factory agents claim: a claim switches its code to the claimant's files, and the backend freezes, ends and at last removes unused ones. `factory/preview_seed.py`, run as an `on_claim` step, fills it with a mounted repository, a document and a thread, and needs `GIGACHAD_ENGINE_DIR` for the thread's session file.
- All four are defined by the `preview` section of `factory.yaml` and run on `lib/previews/preview_runtime.py`: ports 8100-8299, processes, throwaway databases, the state root and one file lock are shared there. It knows no kind of preview, and no kind imports another's module for them.
- A preview runs agent code as the host user. The gate lets only host logins through and gives previews an origin of their own, apart from the real API.
- Preview processes get a minimal environment, never the backend's. A preview starts no background work of the real factory and leaves follow-ups of other instances' threads alone.
- The gate adds `preview_picker.js` to a framed HTML page and to no other. It and the app talk by `postMessage` and check each other's origin; what a page sends is untrusted text.
- "Open this page" in the Browser panel opens the user's own copy of the agent's page: genai-host reads its address and `sessionStorage`, the gate's `/preview-copy` page takes them by message from the app's origins only and goes on to the address. Afterwards the two share only the preview's data. View state that a copy should show (open tabs, windows, the scheduled tasks window) therefore belongs in `sessionStorage`, stored through `writeSessionState` (`src/frontend/lib/storage.ts`).
- All previews share the gate's origin and reuse ports: state that names data of one database goes through `readSessionState` and `writeSessionState` (`src/frontend/lib/storage.ts`), else one preview restores another's tabs.
- In the native app these two use `localStorage`, apart per server, as its `sessionStorage` ends with the app: open tabs, views and sidebar modes come back after a restart.
- A live preview's genai-host shares the machine's Pi engine: it sees the owner's real threads and may change only those it created (`GIGACHAD_OWN_THREADS_FILE`), everything else answers 409. `owned_thread` refuses every request but a GET on a foreign thread in a preview; a route that must take one uses `ThreadOpenToPreviews` and is listed in `tests/test_own_threads.py`.
- The other kinds set `GIGACHAD_ENGINE_DIR` to a folder in their data directory: genai-host runs a Pi engine of its own there (`sessions/`, `state/`), with the owner's Pi logins and its own gateway. The service ends with genai-host's process group, so whatever ends genai-host must signal the group; the sessions stay in the folder.

## Neovim and shell

- One `nvim` PTY per `WS /api/neovim/session`, drawn by xterm.js. Needs host access, `nvim` on the backend's `PATH` and the user's Neovim configuration. It is host code execution.
- Each document is a private temporary copy; a notebook's text never touches the disk. `:w` goes through the browser to the document's normal save path, validation included; a failed save leaves the buffer modified. Disconnecting loses unsaved text.
- Incoming changes merge into a modified buffer without conflict markers, and overlapping lines take the incoming text (`lib/foundation/text_merge.py`). `:w` merges first, so it never overwrites an edit the user has not seen.
- The clipboard is the browser's, never the server's.
- Keymaps that notify the browser: `neovim_session._KEYMAPS`; running a cell and leaving are set in `lib/host_programs/neovim_setup.lua`. The frame protocol is the docstring of `routes/neovim.py`.
- A hit-enter prompt would block Neovim's RPC, so the session turns `more` off after loading the user's configuration.
- The shell terminal is one login shell per tab. It ends with the tab, a disconnect or a backend restart.

## Jupyter notebooks

- **One server**: only `lib/host_programs/jupyter.py`, inside the Jupyter service, knows the Jupyter Server. Workers go through `lib/host_programs/jupyter_service.py` and never hold a `JupyterHost`: each would get its own server and kernels. Kernels survive a backend reload.
- **One place in the frontend**: `@datalayer/*`, `@jupyterlab/*`, `@jupyter/*` and `@lumino/*` are imported only in `features/notebook/` (ESLint enforces it).
- **Proxy** `/api/jupyter/server/`: an allowlist of kernel, session and status paths. The server's token is added there and reaches neither the browser nor a kernel. Contents and terminals of the Jupyter Server are closed on purpose.
- **Kernels** start only through `POST /api/jupyter/kernel` and are keyed by the notebook's resolved path. A rename moves the kernel, a delete or closing the browser window's last tab of it ends it, also when another device shows it. Two idle hours cull it once no browser is connected.
- **Environments**: a `.venv` near the notebook is offered as a kernel. A missing `ipykernel` is installed into it on first start.
- **Files**: the file API owns load and save, the library only edits the model. Saving keeps the file's formatting and skips equal content. Incoming edits merge per cell; where both sides changed a field, the file wins. Cell text the last save loses after the editor closed is offered in the app-wide message (`components/ui/ReplacedTexts.tsx`).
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
open a file -> POST /api/workbench/prepare -> path on disk + kind (notebooks skip this)
  -> LaTeX, notebook: DocumentFrame with PDF or cells, or Neovim, chat in the right panel. Markdown: MarkdownWorkbench with chat | MarkdownEditor in the right panel (chat: POST /api/workbench/chat: a thread of role workbench-<kind> and its working folder)
any writer -> WS /api/files/watch -> every open view follows -> Neovim or the next save merges
```

- Agents edit files on disk, so a stored Markdown or LaTeX document moves to disk on its first open and stays there. Stored PDFs and canvases stay stored. Notes are never moved and never open in the workbench.
- Prompts are `templates/workbench/<kind>.md`, carried by the role. The backend never renders them.
- Chats are linked to a file, a LaTeX project folder or a canvas in `workbench/chats.json`, owned by `lib/content/workbench_links.py`; renames rewrite it in SQL (`lib/content/project_rename.py`). After a move the next message tells the agent the new path.
- A document attached to a chat that began elsewhere keeps that chat's role and folder; its next message names the document's path once (`moved` in the link), also when typed in the chat's own tab (`owedLeads`).
- `features/editor/MarkdownEditor.tsx` is the one editor of Markdown files on disk, in the workbench and for files opened from a chat. It never starts Neovim. Stored documents and notes outside the workbench keep `TextDocumentEditor`.
- `features/workbench/DocumentFrame.tsx` keeps the rendered half (PDF, notebook cells) and Neovim mounted and hides one of them, so a switch neither restarts Neovim nor redraws the page.
- A rename keeps the workbench mounted with its Neovim session or Markdown editor, so unsaved text survives and is stored at the new path.
- A Markdown document can leave the tab for a window, the side panel or the sidebar while the chat fills the tab. The tab goes on rendering it, so unsaved text survives (`components/ui/snap-view/README.md`). LaTeX documents and notebooks stay in their tab.
- `lib/host_files/file_watch.py` watches a file through its parent folder: a watch on the file itself misses saves that replace it by rename. Each folder's watch runs on while the followed set changes; a path that joins one is reported once, since a write before it would go unseen.
- Users who share a project slug share its workbench folder.
- Moving hosts needs the same absolute `GIGACHAD_BASE_DIR`, plus `~/.pi/agent/sessions`, `~/.pi/agent/harness-bridge` (archived and pinned marks, thread setups), `~/.pi/agent/factory/sessions` and `~/.local/state/gigachad-bot/threads`.

### LaTeX

- `latex.project_of` finds the root document: a `% !TEX root` line in the first 5 lines, the file itself, `main.tex`, then the only root document of the folder. Other files (`.bib`, `.sty`) take the root of their folder or the two above. It never reads above the mount, or the home folder outside every mount.
- Builds of one root document run one after the other, whichever view or backend worker they come from (`lib/foundation/file_lock.py`). They publish the last good PDF atomically under a new name, so a viewer never reads a half-written file. Output lives in `.latex-build/`, hidden from file lists and watches; the diff view shows it unless git ignores it.
- The browser queues a build on any change in the folder. Agents therefore never compile.
- SyncTeX maps both ways (`lib/host_files/synctex.py`). Beamer reports only the end of a frame, so a clicked word refines the line.
- A pasted image is stored in `imgs/`, beside a Markdown document or in the LaTeX project's folder, and inserted as a reference.

### Presentations

- How LaTeX is written has one home, the skill `skills/gigachad-latex`: coding chats see its one line and read it when needed, the LaTeX chat holds it from the start.
- A template set is a folder in `templates/latex/` with `template.toml` and `skeleton.tex`; `primitives/` makes it a presentation set. Editing rules: [templates/latex/AGENTS.md](../templates/latex/AGENTS.md).
- A project copies its set's files and may diverge, so it builds anywhere.
- A document is a presentation when its `\usetheme` names a presentation set. Nothing is stored.
- Presenter and audience windows talk over a `BroadcastChannel`. The presenter keeps the PDF it opened with, so a rebuild needs a reopen.

## Project plugins

- A plugin is a folder of the host (`lib/host_programs/plugins.py`), outside the repository and the database: a page, a `server.py` with actions, or both. How to write one: [skill](../skills/gigachad-plugin/SKILL.md).
- Page and agents run the same actions: the page with host access, agents through genai-host and `/api/internal/tools/plugins`.
- `page.tsx` runs inside the app with its full rights and `server.py` with the backend user's. Only `page.html` is sandboxed.
- Written plugins import the module `gigachad` (`features/plugins/hostApi.ts`): add exports, never rename them.
- A server starts on demand and stops ten minutes after its last use.
- A project rename moves its plugins under the same rule as its workbench folders, and only when the new name has none.

## Architecture workspaces

- All `.c4` files of a workspace merge into one LikeC4 model. The text is the only model: diagram edits are syntax-tree edits of the sources (`src/c4`).
- An edit reads the workspace, applies it in the LikeC4 service, parses again and commits only what changed, retrying on a lost race (`lib/content/architecture_service.py`).
- Only changed files that already existed are revision-checked. Two devices creating or deleting the same file can overwrite each other; accepted, as one user edits one workspace.
- On disk, files are replaced one by one: a batch is not atomic there.
- Layouts are LikeC4's own files in `.likec4/`. An unreadable one is reported and never overwritten: its view falls back to automatic layout, and saving positions for it is refused.
- A layout is deleted only when its view is gone from a model that parses without errors.
- A project's `linked_root` names its clone. Only a project without one is matched by a mount folder named like its slug. Switching the mount's worktree does not move the source.

## Git

- The diffs of a project and of a session without an open worktree compare the checkout's working tree with `HEAD`, those of tasks and workspaces show a branch's changes, uncommitted work included, since it left its target or, on request, since the commit it started on. The first leaves out what others landed meanwhile, the second includes what was merged in. Review notes are anchored by text and context, not by line number, and stay in the browser.
- New worktrees go to `~/git/worktrees/<repository>/<name>`, the layout the agents use as well; those of a preview's sample repository go to its own data folder (`GIGACHAD_WORKTREES_DIR`), a workspace's live preview works on the real repositories and keeps the usual place.
- The main checkout is never switched. Creating a worktree fast-forwards its base branch in whichever checkout holds it, the main one included. Dirty worktrees and unmerged branches need confirmation, remote branches are never deleted.
- Remote git runs without prompts and with the user's SSH configuration only, unless `GIT_SSH_COMMAND` is set.

## Provider usage

- `GET /api/provider-usage` relays genai-host's `/usage`: the limits of Anthropic (subscription) and Mistral (budget), when Pi holds their login. Other providers have no report.
- A failing provider keeps its last good report for up to an hour, then shows as unavailable. A report holds only for the login it was read with, so a changed login shows as unavailable at once. A renewed token counts as a new login.
- genai-host caches its answer for a minute without looking at the login. After each write of Pi's `auth.json`, also by a switch from another host, the backend has the quotas read anew before it answers.
- A weekly value never stands in for a missing five-hour limit.
- `POST /api/provider-usage/reset` spends a banked Claude limit reset. It holds the account lock during the call, a request id is repeated until the claim is settled, and the backend's timeout stays above genai-host's own limits.

## Redeploy

- `POST /api/deploy/redeploy` starts `redeploy.sh` as its own systemd user unit, so it survives the backend restart it causes. A second start while one runs answers 409.
- Steps, verification and rollback: [deployment](deployment.md).
