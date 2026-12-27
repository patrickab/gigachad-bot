# `src/frontend/lib/client/api`

The web frontend's typed calls to the backend's HTTP routes, grouped into files by topic.

Keeps the route paths, request shapes and error quirks of ordinary requests in one place, so most of the browser code asks for a result instead of building requests; the addresses of sockets, event streams and most files are built outside it, mainly in the sibling `urls.ts`. The shared live state of the client is built on these calls; its event streams open connections of their own.

Each call sends its request through the shared HTTP client and returns the answer; where the backend's generated schema is loose, the answer is usually only cast to a hand-kept domain type, not checked, and a factory action's answer takes whatever type its caller names. A request answered with an error status throws an `ApiError`, except in the check whether the backend is reachable, and several families give 409 a meaning of its own, such as already answered or uncommitted changes. `index.ts` gathers the modules into one import, except `references.ts`, which builds on that import to attach a file by its path or save a text one, and except the requests that delete, rename and move documents, which the sibling `state` directory wraps with the announcements and list re-reads they need. Nothing is kept between calls apart from recently uploaded media and the `blob:` URLs of files, which `uploads.ts` holds in memory.

## Boundaries

- Generic request helpers belong in the sibling `http` directory: every export of a module `index.ts` re-exports whole becomes public; of `documents.ts` it lists the public names one by one
- No module listed in `index.ts` may import `references.ts`, and `index.ts` must not list it: it imports from the index, so either would make a cycle
- Application code imports it only from within `src/frontend/lib/client`: its top level, `state` and `streams`; tests elsewhere in the frontend mock or load it directly

## Where to change

- Call a new backend route family from the frontend: `src/frontend/lib/client/api/index.ts`
- Let a new kind of file be attached to a chat as a live reference or saved back to its source: `src/frontend/lib/client/api/references.ts`
- Open a new kind of resource through a share link: `src/frontend/lib/client/api/canvases.ts`, `src/frontend/lib/client/api/shareLinks.ts`
- Change how an agent's code changes are reviewed, landed or previewed: `src/frontend/lib/client/api/factory.ts`, `src/frontend/lib/client/api/threadWorkspace.ts`
- Change how a chat is saved, inside a project or outside one: `src/frontend/lib/client/api/chat.ts`, `src/frontend/lib/client/api/projects.ts`

## Parent

- [`src/frontend/lib/client/`](../client.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`architecture.ts`](api/architecture.ts.md)       | Backend calls that read and edit a project's architecture model (C4 diagrams and their source files). |
| [`canvases.ts`](api/canvases.ts.md)               | Backend calls that load a drawing canvas, submit its edits and find a PDF's annotation canvas. |
| [`chat.ts`](api/chat.ts.md)                       | Backend calls for the plain chat: streaming a reply, saved histories, branches and search. |
| [`decisions.ts`](api/decisions.ts.md)             | Backend calls for questions agents ask the user and for decisions they took on the user's behalf. |
| [`documents.ts`](api/documents.ts.md)             | Backend calls that list, create, move, rename and delete the documents of projects and loose notes. |
| [`factory.ts`](api/factory.ts.md)                 | Backend calls to the agent factory: run any factory action, control task previews and read task diffs. |
| [`fileroots.ts`](api/fileroots.ts.md)             | Backend calls for folders mounted from the backend's disk: listing, mounting, cloning, reading and writing files. |
| [`findings.ts`](api/findings.ts.md)               | The findings of a repository's explorations through the backend relay `/api/pi/findings*` (contract findings-panel):… |
| [`git.ts`](api/git.ts.md)                         | Backend calls for git worktrees and uncommitted changes of mounted folders. |
| [`index.ts`](api/index.ts.md)                     | Collects the backend call modules, one per route family, into one import. |
| [`jupyter.ts`](api/jupyter.ts.md)                 | Backend calls that list, start and shut down the Jupyter kernel of a notebook. |
| [`latex.ts`](api/latex.ts.md)                     | Backend calls that build LaTeX documents, jump between source and PDF, and offer slide templates. |
| [`library.ts`](api/library.ts.md)                 | What the store offers and the owner installed: agents, skills and connectors (contract library-http). Host access only. |
| [`logins.ts`](api/logins.ts.md)                   | The sign-in flow for everything that needs a login (contract sign-in). Host-access logins only. |
| [`memory.ts`](api/memory.ts.md)                   | Backend calls that read and edit the memory agents keep about the user. |
| [`models.ts`](api/models.ts.md)                   | Backend calls for the model catalogue, model settings and the system prompts. |
| [`perf.ts`](api/perf.ts.md)                       | The route that stores what the page measured about itself (contract browser-records); `lib/perf` fills and sends the… |
| [`pi.ts`](api/pi.ts.md)                           | Backend calls that support the agent composer: repositories, agents, file completion, pasted videos and Pi packages. |
| [`plugins.ts`](api/plugins.ts.md)                 | Backend calls that list a project's plugins, load a plugin's page and run its actions. |
| [`projects.ts`](api/projects.ts.md)               | Backend calls for projects, their kanban cards and the chats saved inside them. |
| [`references.ts`](api/references.ts.md)           | Attaches any app or disk file to a chat as a live reference and saves text edits back to its source. |
| [`schedules.ts`](api/schedules.ts.md)             | The user's scheduled tasks (`/api/scheduled-tasks`); typed by the backend's schema through `apiClient`. |
| [`shareLinks.ts`](api/shareLinks.ts.md)           | Backend calls to create, check, revoke and open share links for documents and canvases. |
| [`system.ts`](api/system.ts.md)                   | Backend calls for app config, user settings, provider usage, text recognition, dictation and redeploy. |
| [`threadWorkspace.ts`](api/threadWorkspace.ts.md) | Backend calls to review, land, rename, preview and diff the code workspace of an agent thread. |
| [`threads.ts`](api/threads.ts.md)                 | Backend calls for agent threads: start, send, interrupt, rewind, fork, read transcripts and answer requests. |
| [`uploads.ts`](api/uploads.ts.md)                 | Uploads, parses and deletes chat attachments, and keeps recent media in memory to avoid downloading it again. |
| [`workbench.ts`](api/workbench.ts.md)             | Backend calls that prepare a file for the workbench editor and open the agent chat attached to it. |
| [`zettelkasten.ts`](api/zettelkasten.ts.md)       | The user's zettelkasten, a folder of notes on the host, through the backend relay `/api/pi/zettelkasten/*`. |

## Imports from

- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../client.md)
- [`src/frontend/lib/client/http/`](http.md)
- [`src/frontend/lib/client/state/`](state.md)
- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/lib/client/`](../client.md)
- [`src/frontend/lib/client/state/`](state.md)
- [`src/frontend/lib/client/streams/`](streams.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`callFactory`](api/factory.ts.md#interface-callFactory) | function | ×22 | ×37 | Run the core's action `action` with `params` and answer its result as is. A refusal throws `ApiError` with the core's… | `src/frontend/lib/client/api/factory.ts:20-30` |
| [`loadFileViewerText`](api/fileroots.ts.md#interface-loadFileViewerText) | function | ×11 | ×18 | Read a file's text content (markdown / unknown-treated-as-text). | `src/frontend/lib/client/api/fileroots.ts:83-86` |
| [`sendToThread`](api/threads.ts.md#interface-sendToThread) | function | ×7 | ×9 |  | `src/frontend/lib/client/api/threads.ts:158-160` |
| [`writeRootFile`](api/fileroots.ts.md#interface-writeRootFile) | function | ×7 | ×7 | Write a mounted file. | `src/frontend/lib/client/api/fileroots.ts:77-80` |
| [`PiRepository`](api/pi.ts.md#interface-PiRepository) | type | ×6 | ×21 |  | `src/frontend/lib/client/api/pi.ts:9` |
| [`ChatListing`](api/chat.ts.md#interface-ChatListing) | type | ×5 | ×16 | A chat of the login, project chats included. `historyFile` is what `loadChatHistory` and `TabManager.showChat` take. | `src/frontend/lib/client/api/chat.ts:93` |
| [`ZettelkastenEntry`](api/zettelkasten.ts.md#interface-ZettelkastenEntry) | type | ×5 | ×11 | A note as the list shows it; `name` identifies it and is what `[[name]]` links to. | `src/frontend/lib/client/api/zettelkasten.ts:6` |
| [`canvasEndpoint`](api/canvases.ts.md#interface-canvasEndpoint) | function | ×5 | ×5 |  | `src/frontend/lib/client/api/canvases.ts:18-20` |
| [`CanvasEndpoint`](api/canvases.ts.md#interface-CanvasEndpoint) | type | ×4 | ×9 | API path of one canvas's snapshot and `/mutations` routes: the owner's by key, or a share link's (with `/stream`). | `src/frontend/lib/client/api/canvases.ts:16` |
| [`attachReference`](api/references.ts.md#interface-attachReference) | function | ×4 | ×5 | Attach any document as a live reference, re-read on every send. | `src/frontend/lib/client/api/references.ts:26-32` |
| [`fetchThreadBranches`](api/threads.ts.md#interface-fetchThreadBranches) | function | ×4 | ×5 | The branches a new thread in `cwd` can start from; null when it gets no workspace of its own. | `src/frontend/lib/client/api/threads.ts:64-66` |
| [`loadChatHistory`](api/chat.ts.md#interface-loadChatHistory) | function | ×4 | ×6 |  | `src/frontend/lib/client/api/chat.ts:51-55` |
| [`mediaSource`](api/uploads.ts.md#interface-mediaSource) | function | ×4 | ×7 | The source to show an attachment from: the uploaded file while this page has it, else `url`. | `src/frontend/lib/client/api/uploads.ts:60-63` |
| [`uploadFile`](api/uploads.ts.md#interface-uploadFile) | function | ×4 | ×5 |  | `src/frontend/lib/client/api/uploads.ts:81-88` |
| [`ApiCredit`](api/system.ts.md#interface-ApiCredit) | type | ×3 | ×4 |  | `src/frontend/lib/client/api/system.ts:38` |
| [`FindingRef`](api/findings.ts.md#interface-FindingRef) | type | ×3 | ×21 |  | `src/frontend/lib/client/api/findings.ts:10` |
| [`FindingsPanel`](api/findings.ts.md#interface-FindingsPanel) | type | ×3 | ×11 |  | `src/frontend/lib/client/api/findings.ts:8` |
| [`Login`](api/logins.ts.md#interface-Login) | type | ×3 | ×6 |  | `src/frontend/lib/client/api/logins.ts:7` |
| [`archiveThread`](api/threads.ts.md#interface-archiveThread) | function | ×3 | ×3 |  | `src/frontend/lib/client/api/threads.ts:187-189` |
| [`createDocument`](api/documents.ts.md#interface-createDocument) | function | ×3 | ×3 | Store the new document `name`, rejected with 409 when the name is taken. | `src/frontend/lib/client/api/documents.ts:63-65` |
| [`deleteThread`](api/threads.ts.md#interface-deleteThread) | function | ×3 | ×4 |  | `src/frontend/lib/client/api/threads.ts:191-193` |
| [`fetchThreadItems`](api/threads.ts.md#interface-fetchThreadItems) | function | ×3 | ×4 |  | `src/frontend/lib/client/api/threads.ts:99-104` |
| [`interruptThread`](api/threads.ts.md#interface-interruptThread) | function | ×3 | ×3 |  | `src/frontend/lib/client/api/threads.ts:171-173` |
| [`listRootFiles`](api/fileroots.ts.md#interface-listRootFiles) | function | ×3 | ×3 |  | `src/frontend/lib/client/api/fileroots.ts:10-12` |
| [`prepareWorkbench`](api/workbench.ts.md#interface-prepareWorkbench) | function | ×3 | ×3 | Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back. | `src/frontend/lib/client/api/workbench.ts:16-18` |
| [`saveChat`](api/projects.ts.md#interface-saveChat) | function | ×3 | ×3 | Save a chat to `historyFile`: through its project's tab when it belongs to `projectSlug`, as a plain history otherwise.… | `src/frontend/lib/client/api/projects.ts:82-90` |
| [`writeBinaryDocument`](api/documents.ts.md#interface-writeBinaryDocument) | function | ×3 | ×3 |  | `src/frontend/lib/client/api/documents.ts:78-81` |
| [`FindingHead`](api/findings.ts.md#interface-FindingHead) | type | ×2 | ×17 |  | `src/frontend/lib/client/api/findings.ts:11` |
| [`HostChoice`](api/system.ts.md#interface-HostChoice) | type | ×2 | ×3 |  | `src/frontend/lib/client/api/system.ts:123` |
| [`LoginMethod`](api/logins.ts.md#interface-LoginMethod) | type | ×2 | ×4 |  | `src/frontend/lib/client/api/logins.ts:8` |
| [`MachineStatus`](api/system.ts.md#interface-MachineStatus) | type | ×2 | ×4 |  | `src/frontend/lib/client/api/system.ts:122` |
| [`OpenedWorkbenchChat`](api/workbench.ts.md#interface-OpenedWorkbenchChat) | interface | ×2 | ×9 | An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute… | `src/frontend/lib/client/api/workbench.ts:65-72` |
| [`PageRecord`](api/perf.ts.md#interface-PageRecord) | interface | ×2 | ×4 |  | `src/frontend/lib/client/api/perf.ts:9-19` |
| [`PiFileScope`](api/pi.ts.md#interface-PiFileScope) | type | ×2 | ×4 | Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd). | `src/frontend/lib/client/api/pi.ts:12` |
| [`SignInFlow`](api/logins.ts.md#interface-SignInFlow) | type | ×2 | ×6 |  | `src/frontend/lib/client/api/logins.ts:9` |
| [`StoreItem`](api/library.ts.md#interface-StoreItem) | type | ×2 | ×7 |  | `src/frontend/lib/client/api/library.ts:8` |
| [`StoreItemDetail`](api/library.ts.md#interface-StoreItemDetail) | type | ×2 | ×2 |  | `src/frontend/lib/client/api/library.ts:9` |
| [`ThreadListFilter`](api/threads.ts.md#interface-ThreadListFilter) | interface | ×2 | ×5 |  | `src/frontend/lib/client/api/threads.ts:18-23` |
| [`UserSettingsData`](api/system.ts.md#interface-UserSettingsData) | type | ×2 | ×23 |  | `src/frontend/lib/client/api/system.ts:87` |
| [`addFileRoot`](api/fileroots.ts.md#interface-addFileRoot) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/fileroots.ts:46-48` |
| [`answerAsk`](api/decisions.ts.md#interface-answerAsk) | function | ×2 | ×2 | Stores the answer, then delivers it; the returned ask's `delivery` says whether it reached the asker. 409 once answered. | `src/frontend/lib/client/api/decisions.ts:15-18` |
| [`applyArchitectureOperations`](api/architecture.ts.md#interface-applyArchitectureOperations) | function | ×2 | ×3 | `file` is the editing window's source, where top-level elements drawn there are written; null for ops that name their… | `src/frontend/lib/client/api/architecture.ts:24-26` |
| [`callFactory`](api/factory.ts.md#interface-callFactory) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/api/index.ts:30` |
| [`cascadeDelete`](api/chat.ts.md#interface-cascadeDelete) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/chat.ts:86-90` |
| [`fetchHosts`](api/system.ts.md#interface-fetchHosts) | function | ×2 | ×2 | The hosts of the network, each asked now whether its gigachad answers. | `src/frontend/lib/client/api/system.ts:129-131` |
| [`fetchLegacySessionItems`](api/threads.ts.md#interface-fetchLegacySessionItems) | function | ×2 | ×3 | The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript). | `src/frontend/lib/client/api/threads.ts:141-149` |
| [`fetchModels`](api/models.ts.md#interface-fetchModels) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/models.ts:6-8` |
| [`fetchPiCatalog`](api/models.ts.md#interface-fetchPiCatalog) | function | ×2 | ×3 |  | `src/frontend/lib/client/api/models.ts:25-27` |
| [`fetchPiRepositories`](api/pi.ts.md#interface-fetchPiRepositories) | function | ×2 | ×2 | Git checkouts directly under `~/git` a Pi session may start in. | `src/frontend/lib/client/api/pi.ts:17-19` |
| [`fetchPrompts`](api/models.ts.md#interface-fetchPrompts) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/models.ts:33-36` |
| [`fetchRootDiffFiles`](api/git.ts.md#interface-fetchRootDiffFiles) | function | ×2 | ×2 | Files of the git working tree at a mounted root that differ from HEAD. | `src/frontend/lib/client/api/git.ts:35-39` |
| [`fetchThread`](api/threads.ts.md#interface-fetchThread) | function | ×2 | ×3 |  | `src/frontend/lib/client/api/threads.ts:81-83` |
| [`fetchThreadCommands`](api/threads.ts.md#interface-fetchThreadCommands) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:195-199` |
| [`fetchThreadDefaults`](api/threads.ts.md#interface-fetchThreadDefaults) | function | ×2 | ×2 | The harness, model and thinking a new coding thread in `cwd`, with `agent` if given, starts on when created without a… | `src/frontend/lib/client/api/threads.ts:53-55` |
| [`fetchThreadHistory`](api/threads.ts.md#interface-fetchThreadHistory) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`fetchThreadHistory`](api/threads.ts.md#interface-fetchThreadHistory) | function | ×2 | ×2 | An imported thread's history before the import, read from its original file (contract imported-threads). | `src/frontend/lib/client/api/threads.ts:152-156` |
| [`fetchThreadItems`](api/threads.ts.md#interface-fetchThreadItems) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`findSynctexSource`](api/latex.ts.md#interface-findSynctexSource) | function | ×2 | ×2 | The source line and column SyncTeX finds for the spot `x`, `y` (PDF points from the top-left corner) on 1-based *page*… | `src/frontend/lib/client/api/latex.ts:19-22` |
| [`hostKey`](api/system.ts.md#interface-hostKey) | constant | ×2 | ×5 | Tells hosts of one name apart. | `src/frontend/lib/client/api/system.ts:126` |
| [`listAllChats`](api/chat.ts.md#interface-listAllChats) | function | ×2 | ×2 | Every chat of the login, newest first. | `src/frontend/lib/client/api/chat.ts:102-105` |
| [`loadCanvasSnapshot`](api/canvases.ts.md#interface-loadCanvasSnapshot) | function | ×2 | ×2 | Canvas snapshots carry their durable mutation revision for gapless stream resume. | `src/frontend/lib/client/api/canvases.ts:44-48` |
| [`loadTexProject`](api/latex.ts.md#interface-loadTexProject) | function | ×2 | ×2 | The LaTeX project of the file at absolute *path*: its folder, root `.tex` and, when no root was found, the candidates. | `src/frontend/lib/client/api/latex.ts:14-16` |
| [`markZettelkastenNoteRead`](api/zettelkasten.ts.md#interface-markZettelkastenNoteRead) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/zettelkasten.ts:19-21` |
| [`parseFiles`](api/uploads.ts.md#interface-parseFiles) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/uploads.ts:97-101` |
| [`pinThread`](api/threads.ts.md#interface-pinThread) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:179-181` |
| [`postSideQuestion`](api/threads.ts.md#interface-postSideQuestion) | function | ×2 | ×2 | A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it. | `src/frontend/lib/client/api/threads.ts:275-278` |
| [`readArchitecture`](api/architecture.ts.md#interface-readArchitecture) | function | ×2 | ×2 | The whole model: every view, with saved positions applied; empty for a project without an architecture. | `src/frontend/lib/client/api/architecture.ts:19-21` |
| [`readThreadWorkspaceDiff`](api/threadWorkspace.ts.md#interface-readThreadWorkspaceDiff) | function | ×2 | ×2 | The workspace's code, uncommitted changes included, against where its branch left the target; shaped like a factory… | `src/frontend/lib/client/api/threadWorkspace.ts:59-61` |
| [`reportWidgetError`](api/threads.ts.md#interface-reportWidgetError) | function | ×2 | ×2 | Hand a script error of a shown widget to the thread's agent, with the next message. | `src/frontend/lib/client/api/threads.ts:337-340` |
| [`retryThreadWorkspace`](api/threadWorkspace.ts.md#interface-retryThreadWorkspace) | function | ×2 | ×2 | Merge the workspace again after a failed merge, checks included. | `src/frontend/lib/client/api/threadWorkspace.ts:34-36` |
| [`runThreadCommand`](api/threads.ts.md#interface-runThreadCommand) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:206-208` |
| [`searchChats`](api/chat.ts.md#interface-searchChats) | function | ×2 | ×2 | Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats. | `src/frontend/lib/client/api/chat.ts:108-111` |
| [`uploadFactoryImage`](api/factory.ts.md#interface-uploadFactoryImage) | function | ×2 | ×2 | Store an image for a task's request or message on the host, resolves to its absolute path. | `src/frontend/lib/client/api/factory.ts:58-63` |
| [`writeArchitectureSource`](api/architecture.ts.md#interface-writeArchitectureSource) | function | ×2 | ×2 | Replaces `path` with `content`; rejected unless the model then parses without errors. | `src/frontend/lib/client/api/architecture.ts:33-36` |
| [`zettelkastenNote`](api/zettelkasten.ts.md#interface-zettelkastenNote) | function | ×2 | ×3 |  | `src/frontend/lib/client/api/zettelkasten.ts:15-17` |
| [`ApiCredit`](api/system.ts.md#interface-ApiCredit) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`ApiError`](http/request.ts.md#interface-ApiError) | re-export | ×1 | ×2 | from src/frontend/lib/client/http/request.ts | `src/frontend/lib/client/api/index.ts:3` |
| [`ChatSearchHit`](api/chat.ts.md#interface-ChatSearchHit) | type | ×1 | ×1 | A chat holding the query, with its matches (capped per chat by the backend). | `src/frontend/lib/client/api/chat.ts:99` |
| [`ChatSearchMatch`](api/chat.ts.md#interface-ChatSearchMatch) | type | ×1 | ×1 | One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text. | `src/frontend/lib/client/api/chat.ts:96` |
| [`ClaudeAccounts`](api/system.ts.md#interface-ClaudeAccounts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`ClaudeAccounts`](api/system.ts.md#interface-ClaudeAccounts) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:13` |
| [`Explanation`](api/findings.ts.md#interface-Explanation) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:13` |
| [`FindingDetails`](api/findings.ts.md#interface-FindingDetails) | type | ×1 | ×3 |  | `src/frontend/lib/client/api/findings.ts:12` |
| [`LegacySessionItems`](api/threads.ts.md#interface-LegacySessionItems) | interface | ×1 | ×2 |  | `src/frontend/lib/client/api/threads.ts:112-116` |
| [`Machine`](api/system.ts.md#interface-Machine) | type | ×1 | ×12 |  | `src/frontend/lib/client/api/system.ts:121` |
| [`NewThread`](api/threads.ts.md#interface-NewThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`NewThread`](api/threads.ts.md#interface-NewThread) | type | ×1 | ×1 | A new thread; `role` names a role file, absent for a plain coding thread. | `src/frontend/lib/client/api/threads.ts:26` |
| [`PanelSection`](api/findings.ts.md#interface-PanelSection) | type | ×1 | ×1 | A collapsed section, filled only when asked for. | `src/frontend/lib/client/api/findings.ts:17` |
| [`PluginEntry`](api/plugins.ts.md#interface-PluginEntry) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/plugins.ts:6` |
| [`PreparedWorkbench`](api/workbench.ts.md#interface-PreparedWorkbench) | interface | ×1 | ×2 | What `prepareWorkbench` resolves: the file's absolute disk path. The response's `kind` is not read, the client derives… | `src/frontend/lib/client/api/workbench.ts:11-13` |
| [`RemoveTurnOptions`](api/threads.ts.md#interface-RemoveTurnOptions) | interface | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:220-225` |
| [`ShareAccess`](api/shareLinks.ts.md#interface-ShareAccess) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:11` |
| [`ShareTarget`](api/shareLinks.ts.md#interface-ShareTarget) | type | ×1 | ×2 | One shareable resource of the owner: a document key or an asset path. | `src/frontend/lib/client/api/shareLinks.ts:14` |
| [`SharedResource`](api/shareLinks.ts.md#interface-SharedResource) | type | ×1 | ×1 | What a link opens and how. Only the resource's name is shown, never the owner's key. | `src/frontend/lib/client/api/shareLinks.ts:17` |
| [`ShownFolders`](api/fileroots.ts.md#interface-ShownFolders) | interface | ×1 | ×3 | What a read of the mount tree lists besides the mounts and their own entries. | `src/frontend/lib/client/api/fileroots.ts:32-39` |
| [`ShownFolders`](api/fileroots.ts.md#interface-ShownFolders) | re-export | ×1 | ×3 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/api/index.ts:10` |
| [`SignInQuestion`](api/logins.ts.md#interface-SignInQuestion) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/logins.ts:10` |
| [`StoreItemIdentity`](api/library.ts.md#interface-StoreItemIdentity) | type | ×1 | ×2 | What tells an item from every other, installed or not. | `src/frontend/lib/client/api/library.ts:13` |
| [`StoreItemKind`](api/library.ts.md#interface-StoreItemKind) | type | ×1 | ×2 |  | `src/frontend/lib/client/api/library.ts:11` |
| [`ThreadItemsRange`](api/threads.ts.md#interface-ThreadItemsRange) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`ThreadItemsRange`](api/threads.ts.md#interface-ThreadItemsRange) | interface | ×1 | ×1 | Which part of a transcript to read: the newest page, or the one before item `before`; it reaches back to item `since`,… | `src/frontend/lib/client/api/threads.ts:93-97` |
| [`ThreadListFilter`](api/threads.ts.md#interface-ThreadListFilter) | re-export | ×1 | ×4 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`UsageReset`](api/system.ts.md#interface-UsageReset) | type | ×1 | ×3 |  | `src/frontend/lib/client/api/system.ts:20` |
| [`ZettelkastenNote`](api/zettelkasten.ts.md#interface-ZettelkastenNote) | type | ×1 | ×1 | A note with its Markdown text. | `src/frontend/lib/client/api/zettelkasten.ts:8` |
| [`addDocument`](api/documents.ts.md#interface-addDocument) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/documents.ts:33-35` |
| [`addProjectCard`](api/projects.ts.md#interface-addProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:42-45` |
| [`addRootFilesToProject`](api/documents.ts.md#interface-addRootFilesToProject) | function | ×1 | ×1 | Add file-root files to a project's documents: a folder holding a root `.tex` stays one folder entry, other folders… | `src/frontend/lib/client/api/documents.ts:17-19` |
| [`answerSignIn`](api/logins.ts.md#interface-answerSignIn) | function | ×1 | ×1 | Answer an open question; 409 when it is no longer open, e.g. as the browser's callback came first. | `src/frontend/lib/client/api/logins.ts:27-29` |
| [`answerThreadDialog`](api/threads.ts.md#interface-answerThreadDialog) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:210-213` |
| [`answerThreadSecret`](api/threads.ts.md#interface-answerThreadSecret) | function | ×1 | ×1 | Answer with a `bw://` or `op://` reference (resolved by the backend), else with the literal value; a refused answer… | `src/frontend/lib/client/api/threads.ts:311-316` |
| [`archiveThread`](api/threads.ts.md#interface-archiveThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`browseDirectories`](api/fileroots.ts.md#interface-browseDirectories) | function | ×1 | ×1 | List a backend directory for picking a workspace; `~` is the backend user's home. | `src/frontend/lib/client/api/fileroots.ts:61-63` |
| [`buildLatex`](api/latex.ts.md#interface-buildLatex) | function | ×1 | ×1 | Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError… | `src/frontend/lib/client/api/latex.ts:9-11` |
| [`callPluginAction`](api/plugins.ts.md#interface-callPluginAction) | function | ×1 | ×1 | The JSON result of `action`; starts the plugin's server when it is not running. | `src/frontend/lib/client/api/plugins.ts:19-22` |
| [`cancelSignIn`](api/logins.ts.md#interface-cancelSignIn) | function | ×1 | ×1 | Resolves once the sign-in has ended; one cancelled at the last moment can still be `done`. | `src/frontend/lib/client/api/logins.ts:32-34` |
| [`chooseTexRoot`](api/latex.ts.md#interface-chooseTexRoot) | function | ×1 | ×1 | Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project. | `src/frontend/lib/client/api/latex.ts:35-37` |
| [`cloneFileRoot`](api/fileroots.ts.md#interface-cloneFileRoot) | function | ×1 | ×1 | Clone an https or ssh git link into `~/git/&lt;repository>` on the backend host and mount it. | `src/frontend/lib/client/api/fileroots.ts:51-53` |
| [`createArchitectureSource`](api/architecture.ts.md#interface-createArchitectureSource) | function | ×1 | ×1 | Adds a source file exactly as named, empty: for writing `.c4` by hand. | `src/frontend/lib/client/api/architecture.ts:39-42` |
| [`createBranch`](api/chat.ts.md#interface-createBranch) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:78-80` |
| [`createChatStream`](api/chat.ts.md#interface-createChatStream) | function | ×1 | ×1 | Every field goes out as it is, so a new one needs no change here. Tool options are sent only when a tool is offered. | `src/frontend/lib/client/api/chat.ts:14-24` |
| [`createOCRStream`](api/system.ts.md#interface-createOCRStream) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:99-104` |
| [`createProject`](api/projects.ts.md#interface-createProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:25-27` |
| [`createPrompt`](api/models.ts.md#interface-createPrompt) | function | ×1 | ×1 | Store the new prompt `slug`, rejected with 409 when the slug is taken. | `src/frontend/lib/client/api/models.ts:51-53` |
| [`createScheduledTask`](api/schedules.ts.md#interface-createScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:11-13` |
| [`createShare`](api/shareLinks.ts.md#interface-createShare) | function | ×1 | ×1 | Issue the target's link secret, replacing any previous link. The backend never shows it again. | `src/frontend/lib/client/api/shareLinks.ts:29-31` |
| [`createTexProjectFile`](api/latex.ts.md#interface-createTexProjectFile) | function | ×1 | ×1 | Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path. | `src/frontend/lib/client/api/latex.ts:40-43` |
| [`createWorkbenchDocument`](api/workbench.ts.md#interface-createWorkbenchDocument) | function | ×1 | ×1 | Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path. | `src/frontend/lib/client/api/workbench.ts:25-28` |
| [`createWorktree`](api/git.ts.md#interface-createWorktree) | function | ×1 | ×1 | Pull `base`, then branch worktree `name` off it, returns the new worktree's path. | `src/frontend/lib/client/api/git.ts:12-14` |
| [`createZettelkastenFolder`](api/zettelkasten.ts.md#interface-createZettelkastenFolder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/zettelkasten.ts:47-49` |
| [`declineThreadSecret`](api/threads.ts.md#interface-declineThreadSecret) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:318-321` |
| [`deleteArchitectureSources`](api/architecture.ts.md#interface-deleteArchitectureSources) | function | ×1 | ×1 | Deletes the files together, rejected while the remaining files still use what they declare. | `src/frontend/lib/client/api/architecture.ts:45-49` |
| [`deleteAttachment`](api/uploads.ts.md#interface-deleteAttachment) | function | ×1 | ×3 |  | `src/frontend/lib/client/api/uploads.ts:103-107` |
| [`deleteProject`](api/projects.ts.md#interface-deleteProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:29-32` |
| [`deleteProjectCard`](api/projects.ts.md#interface-deleteProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:52-55` |
| [`deletePrompt`](api/models.ts.md#interface-deletePrompt) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:60-63` |
| [`deleteScheduledTask`](api/schedules.ts.md#interface-deleteScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:27-29` |
| [`deleteThread`](api/threads.ts.md#interface-deleteThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`deleteWorktreeBranch`](api/git.ts.md#interface-deleteWorktreeBranch) | function | ×1 | ×1 | Throws ApiError 409 when the branch is not fully merged and `force` is off. | `src/frontend/lib/client/api/git.ts:29-32` |
| [`deleteZettelkastenFolder`](api/zettelkasten.ts.md#interface-deleteZettelkastenFolder) | function | ×1 | ×1 | Delete an empty folder; one that holds anything is refused. | `src/frontend/lib/client/api/zettelkasten.ts:56-58` |
| [`deleteZettelkastenNote`](api/zettelkasten.ts.md#interface-deleteZettelkastenNote) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/zettelkasten.ts:23-25` |
| [`dismissFindings`](api/findings.ts.md#interface-dismissFindings) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:36-38` |
| [`editTopics`](api/memory.ts.md#interface-editTopics) | function | ×1 | ×1 | Apply `edits` as the user; edits on one topic are all-or-nothing, each reports its result in order. | `src/frontend/lib/client/api/memory.ts:17-20` |
| [`editZettelkastenNote`](api/zettelkasten.ts.md#interface-editZettelkastenNote) | function | ×1 | ×1 | Replace a note's whole file, header included; refused when it no longer is `replaced`, the `source` it was read with. | `src/frontend/lib/client/api/zettelkasten.ts:28-30` |
| [`enableScheduledTask`](api/schedules.ts.md#interface-enableScheduledTask) | function | ×1 | ×2 |  | `src/frontend/lib/client/api/schedules.ts:19-21` |
| [`fetchAgents`](api/pi.ts.md#interface-fetchAgents) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/api/index.ts:25` |
| [`fetchAgents`](api/pi.ts.md#interface-fetchAgents) | function | ×1 | ×1 | The agents a new thread can start with on the asked host, the owner's own first. | `src/frontend/lib/client/api/pi.ts:22-24` |
| [`fetchBackendConfig`](api/system.ts.md#interface-fetchBackendConfig) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`fetchBackendConfig`](api/system.ts.md#interface-fetchBackendConfig) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:66-68` |
| [`fetchBranchMeta`](api/chat.ts.md#interface-fetchBranchMeta) | function | ×1 | ×1 | An unreadable chat's entry is `{}`: callers read every field optionally. | `src/frontend/lib/client/api/chat.ts:46-49` |
| [`fetchBranchMeta`](api/chat.ts.md#interface-fetchBranchMeta) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/api/index.ts:8` |
| [`fetchChatSkills`](api/chat.ts.md#interface-fetchChatSkills) | function | ×1 | ×1 | The skills a plain chat calls by opening a message with `$&lt;name>`. | `src/frontend/lib/client/api/chat.ts:27-29` |
| [`fetchChatTools`](api/chat.ts.md#interface-fetchChatTools) | function | ×1 | ×1 | The names of the tools a chat may enable. | `src/frontend/lib/client/api/chat.ts:114-116` |
| [`fetchChatTools`](api/chat.ts.md#interface-fetchChatTools) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/api/index.ts:8` |
| [`fetchClaudeAccounts`](api/system.ts.md#interface-fetchClaudeAccounts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`fetchClaudeAccounts`](api/system.ts.md#interface-fetchClaudeAccounts) | function | ×1 | ×1 | The Claude subscriptions Pi can use: the one it uses now and the others. Host-access logins only, like the calls below. | `src/frontend/lib/client/api/system.ts:16-18` |
| [`fetchClaudeApiKeys`](api/system.ts.md#interface-fetchClaudeApiKeys) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`fetchClaudeApiKeys`](api/system.ts.md#interface-fetchClaudeApiKeys) | function | ×1 | ×1 | The Claude accounts with an API key and an estimate of what is left of their credits, never the keys. | `src/frontend/lib/client/api/system.ts:41-43` |
| [`fetchHarnesses`](api/threads.ts.md#interface-fetchHarnesses) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`fetchHarnesses`](api/threads.ts.md#interface-fetchHarnesses) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:48-50` |
| [`fetchHosts`](api/system.ts.md#interface-fetchHosts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`fetchKernelSpecs`](api/jupyter.ts.md#interface-fetchKernelSpecs) | function | ×1 | ×1 | The kernel environments for the notebook at absolute `path`, and the one it opens with. | `src/frontend/lib/client/api/jupyter.ts:6-8` |
| [`fetchLogins`](api/logins.ts.md#interface-fetchLogins) | function | ×1 | ×1 | What can be signed in to, of one `kind` such as `provider`. | `src/frontend/lib/client/api/logins.ts:13-15` |
| [`fetchMachineStatuses`](api/system.ts.md#interface-fetchMachineStatuses) | function | ×1 | ×1 | Asks every machine now; takes seconds when one does not answer. | `src/frontend/lib/client/api/system.ts:144-146` |
| [`fetchMachines`](api/system.ts.md#interface-fetchMachines) | function | ×1 | ×1 | The machines whose compute agents may use. | `src/frontend/lib/client/api/system.ts:134-136` |
| [`fetchModels`](api/models.ts.md#interface-fetchModels) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/api/index.ts:4` |
| [`fetchPiCatalog`](api/models.ts.md#interface-fetchPiCatalog) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/api/index.ts:4` |
| [`fetchPiFiles`](api/pi.ts.md#interface-fetchPiFiles) | function | ×1 | ×1 | Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion. | `src/frontend/lib/client/api/pi.ts:27-31` |
| [`fetchPiPackages`](api/pi.ts.md#interface-fetchPiPackages) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/pi.ts:44-46` |
| [`fetchPlotFigure`](api/chat.ts.md#interface-fetchPlotFigure) | function | ×1 | ×1 | The figure of a plot stored as the sandbox file `assetPath`, which never changes. | `src/frontend/lib/client/api/chat.ts:32-34` |
| [`fetchPreviewModels`](api/system.ts.md#interface-fetchPreviewModels) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`fetchPreviewModels`](api/system.ts.md#interface-fetchPreviewModels) | function | ×1 | ×1 | What this preview's model calls run on, as gateway ids; null outside a preview. | `src/frontend/lib/client/api/system.ts:57-59` |
| [`fetchPromptBlocks`](api/models.ts.md#interface-fetchPromptBlocks) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:42-44` |
| [`fetchPromptList`](api/models.ts.md#interface-fetchPromptList) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:38-40` |
| [`fetchPromptRaw`](api/models.ts.md#interface-fetchPromptRaw) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:46-48` |
| [`fetchPrompts`](api/models.ts.md#interface-fetchPrompts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/api/index.ts:4` |
| [`fetchProviderUsage`](api/system.ts.md#interface-fetchProviderUsage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`fetchProviderUsage`](api/system.ts.md#interface-fetchProviderUsage) | function | ×1 | ×1 | Subscription usage per Pi login; `refresh` skips the server's 5 minute cache. | `src/frontend/lib/client/api/system.ts:9-11` |
| [`fetchReasoningLevels`](api/models.ts.md#interface-fetchReasoningLevels) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/api/index.ts:4` |
| [`fetchReasoningLevels`](api/models.ts.md#interface-fetchReasoningLevels) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:10-12` |
| [`fetchRootDiffContent`](api/git.ts.md#interface-fetchRootDiffContent) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/git.ts:46-48` |
| [`fetchRootFileDiff`](api/git.ts.md#interface-fetchRootFileDiff) | function | ×1 | ×1 | Unified patch of one changed file, `supported` is false for binary or oversized files. | `src/frontend/lib/client/api/git.ts:42-44` |
| [`fetchScheduledTasks`](api/schedules.ts.md#interface-fetchScheduledTasks) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:7-9` |
| [`fetchSideQuestions`](api/threads.ts.md#interface-fetchSideQuestions) | function | ×1 | ×1 | The thread's side-question forks, oldest first. | `src/frontend/lib/client/api/threads.ts:281-284` |
| [`fetchSignIn`](api/logins.ts.md#interface-fetchSignIn) | function | ×1 | ×2 |  | `src/frontend/lib/client/api/logins.ts:22-24` |
| [`fetchSkills`](api/threads.ts.md#interface-fetchSkills) | function | ×1 | ×1 | The user's skill library; it belongs to no thread. | `src/frontend/lib/client/api/threads.ts:202-204` |
| [`fetchStoreItem`](api/library.ts.md#interface-fetchStoreItem) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/library.ts:22-24` |
| [`fetchStoreItems`](api/library.ts.md#interface-fetchStoreItems) | function | ×1 | ×1 | `source`: a catalogue's id, `installed` or `own`; absent: everything but the catalogues that only their own search… | `src/frontend/lib/client/api/library.ts:16-20` |
| [`fetchTaskRuns`](api/schedules.ts.md#interface-fetchTaskRuns) | function | ×1 | ×1 | The task's last runs, newest first. | `src/frontend/lib/client/api/schedules.ts:32-34` |
| [`fetchThread`](api/threads.ts.md#interface-fetchThread) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`fetchThreadCheckpoints`](api/threads.ts.md#interface-fetchThreadCheckpoints) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`fetchThreadCheckpoints`](api/threads.ts.md#interface-fetchThreadCheckpoints) | function | ×1 | ×1 | The turns the thread can return to, one checkpoint per completed turn, oldest first. | `src/frontend/lib/client/api/threads.ts:216-218` |
| [`fetchThreadConfiguration`](api/threads.ts.md#interface-fetchThreadConfiguration) | function | ×1 | ×1 | What the thread runs on now; rejects with 404 or 400 once its agent was deleted or became invalid. | `src/frontend/lib/client/api/threads.ts:58-61` |
| [`fetchThreadContextBreakdown`](api/threads.ts.md#interface-fetchThreadContextBreakdown) | function | ×1 | ×1 | Where the thread's context tokens go; 409 when the harness cannot tell. | `src/frontend/lib/client/api/threads.ts:256-258` |
| [`fetchThreadContextUsage`](api/threads.ts.md#interface-fetchThreadContextUsage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`fetchThreadContextUsage`](api/threads.ts.md#interface-fetchThreadContextUsage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:296-299` |
| [`fetchThreadPending`](api/threads.ts.md#interface-fetchThreadPending) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`fetchThreadPending`](api/threads.ts.md#interface-fetchThreadPending) | function | ×1 | ×1 | The messages waiting for delivery, oldest first; 409 when the harness has neither steer nor queue. | `src/frontend/lib/client/api/threads.ts:239-241` |
| [`fetchThreadPlot`](api/threads.ts.md#interface-fetchThreadPlot) | function | ×1 | ×1 | The figure of a plot the thread's agent showed, by the id of its part. | `src/frontend/lib/client/api/threads.ts:343-346` |
| [`fetchThreadSecrets`](api/threads.ts.md#interface-fetchThreadSecrets) | function | ×1 | ×1 | The thread's open secret requests, oldest first. | `src/frontend/lib/client/api/threads.ts:302-306` |
| [`fetchThreadToolStatus`](api/threads.ts.md#interface-fetchThreadToolStatus) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`fetchThreadToolStatus`](api/threads.ts.md#interface-fetchThreadToolStatus) | function | ×1 | ×1 | The tool-server status lines set now on the thread. | `src/frontend/lib/client/api/threads.ts:261-266` |
| [`fetchThreadUiParts`](api/threads.ts.md#interface-fetchThreadUiParts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`fetchThreadUiParts`](api/threads.ts.md#interface-fetchThreadUiParts) | function | ×1 | ×1 | The thread's UI-only tool output, oldest first. | `src/frontend/lib/client/api/threads.ts:324-329` |
| [`fetchThreadUsage`](api/threads.ts.md#interface-fetchThreadUsage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`fetchThreadUsage`](api/threads.ts.md#interface-fetchThreadUsage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:331-334` |
| [`fetchThreads`](api/threads.ts.md#interface-fetchThreads) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`fetchThreads`](api/threads.ts.md#interface-fetchThreads) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:68-70` |
| [`fetchToolOutput`](api/threads.ts.md#interface-fetchToolOutput) | function | ×1 | ×1 | The whole text of a tool output that the items carry shortened. | `src/frontend/lib/client/api/threads.ts:107-110` |
| [`fetchUsageReport`](api/threads.ts.md#interface-fetchUsageReport) | function | ×1 | ×1 | The usage dashboard's report; `refresh` makes the backend read changed session files first instead of serving its last… | `src/frontend/lib/client/api/threads.ts:287-294` |
| [`fetchUserSettings`](api/system.ts.md#interface-fetchUserSettings) | function | ×1 | ×1 | The signed-in user's settings; unset ones are absent. | `src/frontend/lib/client/api/system.ts:90-92` |
| [`fetchWorkbenchChats`](api/workbench.ts.md#interface-fetchWorkbenchChats) | function | ×1 | ×1 | The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order. | `src/frontend/lib/client/api/workbench.ts:98-101` |
| [`fetchWorktrees`](api/git.ts.md#interface-fetchWorktrees) | function | ×1 | ×1 | The clone's worktrees, with counts for those the sidebar shows; `checkout` names the selected one. | `src/frontend/lib/client/api/git.ts:7-9` |
| [`fetchWorktrees`](api/git.ts.md#interface-fetchWorktrees) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/api/index.ts:12` |
| [`fileRootPaths`](api/fileroots.ts.md#interface-fileRootPaths) | function | ×1 | ×1 | The absolute paths of the mounts that exist, without listing their files. | `src/frontend/lib/client/api/fileroots.ts:26-29` |
| [`fileRootTree`](api/fileroots.ts.md#interface-fileRootTree) | function | ×1 | ×1 | Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead. | `src/frontend/lib/client/api/fileroots.ts:42-44` |
| [`fileRootTree`](api/fileroots.ts.md#interface-fileRootTree) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/api/index.ts:10` |
| [`fileRootsEnabled`](api/fileroots.ts.md#interface-fileRootsEnabled) | function | ×1 | ×1 | Whether any file root is mounted, without listing its files. | `src/frontend/lib/client/api/fileroots.ts:21-23` |
| [`fileRootsEnabled`](api/fileroots.ts.md#interface-fileRootsEnabled) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/api/index.ts:10` |
| [`findSlideEnd`](api/latex.ts.md#interface-findSlideEnd) | function | ×1 | ×1 | The source line after the slide on 1-based *page* of the PDF the root at absolute *root* built, where Neovim's cursor… | `src/frontend/lib/client/api/latex.ts:30-32` |
| [`findSynctexView`](api/latex.ts.md#interface-findSynctexView) | function | ×1 | ×1 | The PDF spot SyncTeX finds for 1-based *line* of the source *file* (absolute) in the PDF the root at absolute *root*… | `src/frontend/lib/client/api/latex.ts:25-27` |
| [`forkThread`](api/threads.ts.md#interface-forkThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`forkThread`](api/threads.ts.md#interface-forkThread) | function | ×1 | ×1 | A new thread holding the transcript up to the checkpoint, registered to the current user. | `src/frontend/lib/client/api/threads.ts:269-272` |
| [`getFactoryPreview`](api/factory.ts.md#interface-getFactoryPreview) | function | ×1 | ×1 | The task's preview, null when none was started. | `src/frontend/lib/client/api/factory.ts:45-47` |
| [`getFactoryTaskDiff`](api/factory.ts.md#interface-getFactoryTaskDiff) | function | ×1 | ×1 | The backend's diff of the task's code (its branch, or its worktree while that still holds the branch) against its… | `src/frontend/lib/client/api/factory.ts:35-37` |
| [`installConnectorAt`](api/library.ts.md#interface-installConnectorAt) | function | ×1 | ×1 | Install the MCP server that answers at `url`. | `src/frontend/lib/client/api/library.ts:32-34` |
| [`installStoreItem`](api/library.ts.md#interface-installStoreItem) | function | ×1 | ×1 | Install the item, or update it to its present version. | `src/frontend/lib/client/api/library.ts:27-29` |
| [`isBackendReachable`](api/system.ts.md#interface-isBackendReachable) | function | ×1 | ×1 | Whether the backend answers requests right now; never rejects. | `src/frontend/lib/client/api/system.ts:78-85` |
| [`keepLocalFile`](api/uploads.ts.md#interface-keepLocalFile) | function | ×1 | ×1 | Show and read the attachment at `url` from `file` from now on. | `src/frontend/lib/client/api/uploads.ts:43-52` |
| [`keepThreadPreview`](api/threadWorkspace.ts.md#interface-keepThreadPreview) | function | ×1 | ×1 | Count the running preview as used, so the backend does not stop it as idle; starts nothing. | `src/frontend/lib/client/api/threadWorkspace.ts:49-51` |
| [`landThreadWorkspace`](api/threadWorkspace.ts.md#interface-landThreadWorkspace) | function | ×1 | ×1 | Land the thread's workspace on its target branch. | `src/frontend/lib/client/api/threadWorkspace.ts:29-31` |
| [`listAllDocuments`](api/documents.ts.md#interface-listAllDocuments) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/documents.ts:25-27` |
| [`listAllDocuments`](api/documents.ts.md#interface-listAllDocuments) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/api/index.ts:14` |
| [`listChatHistories`](api/chat.ts.md#interface-listChatHistories) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:41-43` |
| [`listChatHistories`](api/chat.ts.md#interface-listChatHistories) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/api/index.ts:8` |
| [`listDecided`](api/decisions.ts.md#interface-listDecided) | function | ×1 | ×1 | Recorded entries, plus the factory's decisions of the Pi session `origin` when given; newest first. | `src/frontend/lib/client/api/decisions.ts:21-25` |
| [`listNotes`](api/documents.ts.md#interface-listNotes) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/documents.ts:29-31` |
| [`listNotes`](api/documents.ts.md#interface-listNotes) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/api/index.ts:14` |
| [`listOpenAsks`](api/decisions.ts.md#interface-listOpenAsks) | function | ×1 | ×1 | The open asks, oldest first. | `src/frontend/lib/client/api/decisions.ts:9-12` |
| [`listPlugins`](api/plugins.ts.md#interface-listPlugins) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/plugins.ts | `src/frontend/lib/client/api/index.ts:21` |
| [`listPlugins`](api/plugins.ts.md#interface-listPlugins) | function | ×1 | ×1 | The plugins of every project that has one, by project slug. | `src/frontend/lib/client/api/plugins.ts:10-12` |
| [`listProjectDocuments`](api/documents.ts.md#interface-listProjectDocuments) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/documents.ts:21-23` |
| [`listProjectDocuments`](api/documents.ts.md#interface-listProjectDocuments) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/api/index.ts:14` |
| [`listProjects`](api/projects.ts.md#interface-listProjects) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/api/index.ts:20` |
| [`listProjects`](api/projects.ts.md#interface-listProjects) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:13-16` |
| [`loadLatexTemplates`](api/latex.ts.md#interface-loadLatexTemplates) | function | ×1 | ×1 | The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation. | `src/frontend/lib/client/api/latex.ts:52-54` |
| [`loadPluginPage`](api/plugins.ts.md#interface-loadPluginPage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/plugins.ts:14-16` |
| [`loadProject`](api/projects.ts.md#interface-loadProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:21-23` |
| [`loadTemplateSets`](api/latex.ts.md#interface-loadTemplateSets) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/api/index.ts:29` |
| [`loadTemplateSets`](api/latex.ts.md#interface-loadTemplateSets) | function | ×1 | ×1 | The template sets a new presentation can start from. | `src/frontend/lib/client/api/latex.ts:57-59` |
| [`localFile`](api/uploads.ts.md#interface-localFile) | function | ×1 | ×1 | The file this page uploaded as the attachment at `url`, none when it is not kept. | `src/frontend/lib/client/api/uploads.ts:55-57` |
| [`markWorkbenchChatInformed`](api/workbench.ts.md#interface-markWorkbenchChatInformed) | function | ×1 | ×1 | Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link. | `src/frontend/lib/client/api/workbench.ts:104-107` |
| [`mergeBranch`](api/chat.ts.md#interface-mergeBranch) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:82-84` |
| [`moveHistoryItem`](api/chat.ts.md#interface-moveHistoryItem) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:74-76` |
| [`moveProjectCard`](api/projects.ts.md#interface-moveProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:47-50` |
| [`moveZettelkastenNote`](api/zettelkasten.ts.md#interface-moveZettelkastenNote) | function | ×1 | ×1 | Move a note into `folder`, "" for unsorted. | `src/frontend/lib/client/api/zettelkasten.ts:38-40` |
| [`objectUrlOf`](api/uploads.ts.md#interface-objectUrlOf) | function | ×1 | ×1 | The `blob:` URL of `file`, the same one on every call until `releaseObjectUrl`. | `src/frontend/lib/client/api/uploads.ts:26-32` |
| [`openDefaultWorktree`](api/git.ts.md#interface-openDefaultWorktree) | function | ×1 | ×1 | Open the inferred default branch without pulling or switching the main checkout. | `src/frontend/lib/client/api/git.ts:17-19` |
| [`openPdfAnnotations`](api/canvases.ts.md#interface-openPdfAnnotations) | function | ×1 | ×1 | Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use. | `src/frontend/lib/client/api/canvases.ts:10-13` |
| [`openWorkbenchChat`](api/workbench.ts.md#interface-openWorkbenchChat) | function | ×1 | ×4 | Open the chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the… | `src/frontend/lib/client/api/workbench.ts:86-95` |
| [`overruleDecided`](api/decisions.ts.md#interface-overruleDecided) | function | ×1 | ×1 | Stores the overrule, then delivers it to the decider. 409 once overruled. | `src/frontend/lib/client/api/decisions.ts:28-30` |
| [`pastePiVideo`](api/pi.ts.md#interface-pastePiVideo) | function | ×1 | ×1 | Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`). | `src/frontend/lib/client/api/pi.ts:34-39` |
| [`pickPreviewModel`](api/system.ts.md#interface-pickPreviewModel) | function | ×1 | ×1 | Let this preview run `model`, a stored selector. Only for a pick in a model menu. | `src/frontend/lib/client/api/system.ts:62-64` |
| [`pinThread`](api/threads.ts.md#interface-pinThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`postTaskQuestion`](api/factory.ts.md#interface-postTaskQuestion) | function | ×1 | ×1 | A hidden thread that reads the task's folder, for a question about its changes; the caller deletes it. | `src/frontend/lib/client/api/factory.ts:40-42` |
| [`postThread`](api/threads.ts.md#interface-postThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`postThread`](api/threads.ts.md#interface-postThread) | function | ×1 | ×1 | Start a thread, registered to the current user. | `src/frontend/lib/client/api/threads.ts:73-75` |
| [`promoteToTexProject`](api/latex.ts.md#interface-promoteToTexProject) | function | ×1 | ×1 | Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder. | `src/frontend/lib/client/api/latex.ts:46-49` |
| [`putThreadModel`](api/threads.ts.md#interface-putThreadModel) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:175-177` |
| [`readArchitecture`](api/architecture.ts.md#interface-readArchitecture) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/api/index.ts:19` |
| [`readFileRootRendered`](api/fileroots.ts.md#interface-readFileRootRendered) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/fileroots.ts:65-68` |
| [`readFindingDetails`](api/findings.ts.md#interface-readFindingDetails) | function | ×1 | ×1 | The details of `findings` in the order asked. | `src/frontend/lib/client/api/findings.ts:30-34` |
| [`readFindingsPanel`](api/findings.ts.md#interface-readFindingsPanel) | function | ×1 | ×1 | With `sessions` narrowed to the findings these agent sessions saw; `open` names the collapsed sections to fill. | `src/frontend/lib/client/api/findings.ts:20-27` |
| [`readShareAccess`](api/shareLinks.ts.md#interface-readShareAccess) | function | ×1 | ×1 | What the target's live link allows, null without one. | `src/frontend/lib/client/api/shareLinks.ts:23-26` |
| [`readSharedResource`](api/shareLinks.ts.md#interface-readSharedResource) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:38-40` |
| [`readSubagentThreads`](api/threadWorkspace.ts.md#interface-readSubagentThreads) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`readSubagentThreads`](api/threadWorkspace.ts.md#interface-readSubagentThreads) | function | ×1 | ×1 | The ids of the user's threads whose subagents (the factory's scouts and explainers) still work, also while the thread… | `src/frontend/lib/client/api/threadWorkspace.ts:19-21` |
| [`readThreadWorkspace`](api/threadWorkspace.ts.md#interface-readThreadWorkspace) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`readThreadWorkspace`](api/threadWorkspace.ts.md#interface-readThreadWorkspace) | function | ×1 | ×1 | The thread's workspace and its preview's status; never starts a preview. | `src/frontend/lib/client/api/threadWorkspace.ts:9-11` |
| [`readTopic`](api/memory.ts.md#interface-readTopic) | function | ×1 | ×1 | A topic with its facts. | `src/frontend/lib/client/api/memory.ts:12-14` |
| [`readUnmergedThreads`](api/threadWorkspace.ts.md#interface-readUnmergedThreads) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`readUnmergedThreads`](api/threadWorkspace.ts.md#interface-readUnmergedThreads) | function | ×1 | ×1 | The ids of the user's threads whose workspace holds work not merged yet, a released one's branch included. | `src/frontend/lib/client/api/threadWorkspace.ts:14-16` |
| [`releaseObjectUrl`](api/uploads.ts.md#interface-releaseObjectUrl) | function | ×1 | ×1 | Drop the `blob:` URL of `file`, unless the file is kept for its attachment (`keepLocalFile`). | `src/frontend/lib/client/api/uploads.ts:35-40` |
| [`removeClaudeAccount`](api/system.ts.md#interface-removeClaudeAccount) | function | ×1 | ×1 | Forget a subscription Pi does not use now. | `src/frontend/lib/client/api/system.ts:34-36` |
| [`removeClaudeApiKey`](api/system.ts.md#interface-removeClaudeApiKey) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:50-52` |
| [`removeFileRoot`](api/fileroots.ts.md#interface-removeFileRoot) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/fileroots.ts:55-58` |
| [`removeStoreItem`](api/library.ts.md#interface-removeStoreItem) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/library.ts:36-38` |
| [`removeThreadTurn`](api/threads.ts.md#interface-removeThreadTurn) | function | ×1 | ×1 | Remove `turn` and every later turn; answers them, oldest first. The engine emits no item removal, so after a non-dry… | `src/frontend/lib/client/api/threads.ts:231-236` |
| [`removeWorktree`](api/git.ts.md#interface-removeWorktree) | function | ×1 | ×2 | Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off. | `src/frontend/lib/client/api/git.ts:24-26` |
| [`renameProject`](api/projects.ts.md#interface-renameProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:38-40` |
| [`renameThread`](api/threads.ts.md#interface-renameThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`renameThread`](api/threads.ts.md#interface-renameThread) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:183-185` |
| [`renameThreadWorkspace`](api/threadWorkspace.ts.md#interface-renameThreadWorkspace) | function | ×1 | ×1 | Rename the branch of the thread's workspace; the factory refuses a taken or invalid name and a workspace that lands or… | `src/frontend/lib/client/api/threadWorkspace.ts:39-41` |
| [`renameZettelkastenFolder`](api/zettelkasten.ts.md#interface-renameZettelkastenFolder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/zettelkasten.ts:51-53` |
| [`reopenFindings`](api/findings.ts.md#interface-reopenFindings) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:40-42` |
| [`replaceScheduledTask`](api/schedules.ts.md#interface-replaceScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:15-17` |
| [`resetProviderUsage`](api/system.ts.md#interface-resetProviderUsage) | function | ×1 | ×1 | Spend a banked rate-limit reset of `account`, which Pi must still use; a repeated `requestId` spends it once. | `src/frontend/lib/client/api/system.ts:23-26` |
| [`reviewThreadWorkspace`](api/threadWorkspace.ts.md#interface-reviewThreadWorkspace) | function | ×1 | ×1 | Start the review of the thread's workspace. | `src/frontend/lib/client/api/threadWorkspace.ts:24-26` |
| [`revokeShare`](api/shareLinks.ts.md#interface-revokeShare) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:33-36` |
| [`runScheduledTask`](api/schedules.ts.md#interface-runScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:23-25` |
| [`runThreadShell`](api/threads.ts.md#interface-runThreadShell) | function | ×1 | ×1 | Run a shell command in the thread's folder, recorded as a UI part; with `context` (`!`) its output goes with the next… | `src/frontend/lib/client/api/threads.ts:166-169` |
| [`saveClaudeApiKey`](api/system.ts.md#interface-saveClaudeApiKey) | function | ×1 | ×1 | Store or replace the API key of `account`; its credit of `monthlyUsd` renews on `renewalDay` of each month. | `src/frontend/lib/client/api/system.ts:46-48` |
| [`saveMachines`](api/system.ts.md#interface-saveMachines) | function | ×1 | ×1 | Replace the whole list. | `src/frontend/lib/client/api/system.ts:139-141` |
| [`saveModelDefaults`](api/models.ts.md#interface-saveModelDefaults) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:29-31` |
| [`saveModelProviders`](api/models.ts.md#interface-saveModelProviders) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:14-19` |
| [`saveModelTabOrder`](api/models.ts.md#interface-saveModelTabOrder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:21-23` |
| [`savePrompt`](api/models.ts.md#interface-savePrompt) | function | ×1 | ×1 | Save the prompt `slug`, over the stored one when it exists. | `src/frontend/lib/client/api/models.ts:56-58` |
| [`savePromptOrder`](api/models.ts.md#interface-savePromptOrder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:65-67` |
| [`searchRootFiles`](api/fileroots.ts.md#interface-searchRootFiles) | function | ×1 | ×2 | The files that match `query` best, ranked on the host; only those in `folder` when given. A blank query prepares the… | `src/frontend/lib/client/api/fileroots.ts:15-18` |
| [`searchThreads`](api/threads.ts.md#interface-searchThreads) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`searchThreads`](api/threads.ts.md#interface-searchThreads) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:77-79` |
| [`selectThreadPreview`](api/threadWorkspace.ts.md#interface-selectThreadPreview) | function | ×1 | ×1 | Start the preview of the thread's open workspace: the user opens it. | `src/frontend/lib/client/api/threadWorkspace.ts:44-46` |
| [`sendPageRecords`](api/perf.ts.md#interface-sendPageRecords) | function | ×1 | ×1 | Store 1 to 200 `records`; `isAgent`: an agent's browser measured them. `keepalive` outlives the page, up to 64 KiB. | `src/frontend/lib/client/api/perf.ts:22-24` |
| [`setProjectArchived`](api/projects.ts.md#interface-setProjectArchived) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:34-36` |
| [`shareLinkUrl`](api/shareLinks.ts.md#interface-shareLinkUrl) | function | ×1 | ×1 | The page opening a link. The secret rides in the fragment, which browsers never send to the page's host. | `src/frontend/lib/client/api/shareLinks.ts:51-53` |
| [`sharedCanvasEndpoint`](api/shareLinks.ts.md#interface-sharedCanvasEndpoint) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:46-48` |
| [`sharedContentUrl`](api/shareLinks.ts.md#interface-sharedContentUrl) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:42-44` |
| [`shutdownKernel`](api/jupyter.ts.md#interface-shutdownKernel) | function | ×1 | ×1 | Shut the kernel of the notebook at `path` down, whether or not one runs. | `src/frontend/lib/client/api/jupyter.ts:16-18` |
| [`signOut`](api/logins.ts.md#interface-signOut) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/logins.ts:36-38` |
| [`startFactoryPreview`](api/factory.ts.md#interface-startFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/factory.ts:49-51` |
| [`startFindingsCleanUp`](api/findings.ts.md#interface-startFindingsCleanUp) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:44-46` |
| [`startKernel`](api/jupyter.ts.md#interface-startKernel) | function | ×1 | ×2 | Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one. | `src/frontend/lib/client/api/jupyter.ts:11-13` |
| [`startRedeploy`](api/system.ts.md#interface-startRedeploy) | function | ×1 | ×1 | Start the production redeploy, the backend restarts shortly after. Host-access logins only. | `src/frontend/lib/client/api/system.ts:117-119` |
| [`startSignIn`](api/logins.ts.md#interface-startSignIn) | function | ×1 | ×1 | Start a sign-in, which cancels a running one of the same login. It asks nothing yet: read it again for its questions. | `src/frontend/lib/client/api/logins.ts:18-20` |
| [`steerThreadMessage`](api/threads.ts.md#interface-steerThreadMessage) | function | ×1 | ×1 | Give a waiting follow-up to the running turn; refused as `takeBackThreadMessage`. | `src/frontend/lib/client/api/threads.ts:250-253` |
| [`stopFactoryPreview`](api/factory.ts.md#interface-stopFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/factory.ts:53-55` |
| [`stopThreadPreview`](api/threadWorkspace.ts.md#interface-stopThreadPreview) | function | ×1 | ×1 | Stop the preview until the user or the agent opens it again. | `src/frontend/lib/client/api/threadWorkspace.ts:54-56` |
| [`storeWorkbenchDiagram`](api/workbench.ts.md#interface-storeWorkbenchDiagram) | function | ×1 | ×1 | Store a diagram's drawing (`drawDiagramForPrint`) as PDF next to the LaTeX file at *path*, its file named after *name*. | `src/frontend/lib/client/api/workbench.ts:43-45` |
| [`storeWorkbenchImage`](api/workbench.ts.md#interface-storeWorkbenchImage) | function | ×1 | ×1 | Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder… | `src/frontend/lib/client/api/workbench.ts:31-35` |
| [`storeWorkbenchPlot`](api/workbench.ts.md#interface-storeWorkbenchPlot) | function | ×1 | ×1 | Store the saved plot *plot* as a still image next to the workbench file at *path*: a PDF for LaTeX, a PNG for Markdown. | `src/frontend/lib/client/api/workbench.ts:38-40` |
| [`storeZettelkastenPlot`](api/zettelkasten.ts.md#interface-storeZettelkastenPlot) | function | ×1 | ×1 | Store the saved plot *plot* as a still image for the notes, resolving to the Markdown that shows it in any of them. | `src/frontend/lib/client/api/zettelkasten.ts:33-35` |
| [`submitCanvasMutations`](api/canvases.ts.md#interface-submitCanvasMutations) | function | ×1 | ×1 | Resolves with the revision holding these mutations; the stream delivers their content. | `src/frontend/lib/client/api/canvases.ts:51-53` |
| [`switchClaudeAccount`](api/system.ts.md#interface-switchClaudeAccount) | function | ×1 | ×1 | Have Pi use another subscription, on every host and in running threads too. | `src/frontend/lib/client/api/system.ts:29-31` |
| [`takeBackThreadMessage`](api/threads.ts.md#interface-takeBackThreadMessage) | function | ×1 | ×2 | Take a waiting message off the queue and answer its content; 409 once the agent is taking it, 404 once it is gone. | `src/frontend/lib/client/api/threads.ts:244-247` |
| [`threadImageUrl`](api/threads.ts.md#interface-threadImageUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`threadImageUrl`](api/threads.ts.md#interface-threadImageUrl) | function | ×1 | ×1 | URL of an image a transcript item refers to, usable as an `&lt;img>` src; the backend serves it as the ref's type. | `src/frontend/lib/client/api/threads.ts:38-41` |
| [`threadThumbnailUrl`](api/threads.ts.md#interface-threadThumbnailUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`threadThumbnailUrl`](api/threads.ts.md#interface-threadThumbnailUrl) | function | ×1 | ×1 | URL of a small preview of the engine's image at `imageUrl` (`threadImageUrl`), sharp up to 200 CSS px at a phone's… | `src/frontend/lib/client/api/threads.ts:44-46` |
| [`topicTree`](api/memory.ts.md#interface-topicTree) | function | ×1 | ×1 | The topics below `path` with all levels under them, the whole tree without it. | `src/frontend/lib/client/api/memory.ts:7-9` |
| [`transcribeDictation`](api/system.ts.md#interface-transcribeDictation) | function | ×1 | ×2 | Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence. | `src/frontend/lib/client/api/system.ts:110-114` |
| [`updateUserSettings`](api/system.ts.md#interface-updateUserSettings) | function | ×1 | ×2 | Change the named settings; `null` resets one to its default. Returns the stored settings. Outlives the page, for… | `src/frontend/lib/client/api/system.ts:95-97` |
| [`writeDocument`](api/documents.ts.md#interface-writeDocument) | function | ×1 | ×1 | Save the document `name`, over the stored one when it exists. | `src/frontend/lib/client/api/documents.ts:72-76` |
| [`writeReference`](api/references.ts.md#interface-writeReference) | function | ×1 | ×1 | Save `content` to the source of the text reference `path` (an `Attachment.vaultPath`) and tell every open view of it. | `src/frontend/lib/client/api/references.ts:44-50` |
| [`zettelkastenFolders`](api/zettelkasten.ts.md#interface-zettelkastenFolders) | function | ×1 | ×1 | The names of all folders, the empty ones too. | `src/frontend/lib/client/api/zettelkasten.ts:43-45` |
| [`zettelkastenNotes`](api/zettelkasten.ts.md#interface-zettelkastenNotes) | function | ×1 | ×2 | The notes that hold every word of `query`, the last changed first; all of them for an empty one. | `src/frontend/lib/client/api/zettelkasten.ts:11-13` |

**`callFactory`** · `src/frontend/lib/client/api/factory.ts:20-30` · function · ×22 files · ×37 uses

```ts
export function callFactory<T>(
  action: FactoryActionName,
  params: Record<string, unknown> = {},
  options: { origin?: string } = {},
): Promise<T>
```

Run the core's action `action` with `params` and answer its result as is. A refusal throws `ApiError` with the
core's one-sentence message, its `code` (`invalid`, `not_found`, `busy`, `refused`, `failed`) and its `detail`
(`{force: true}` on a removal `force` would allow). `options.origin` names the calling Pi session, sent beside the
params: the factory reads it from the CLI's environment, never from params.

**`loadFileViewerText`** · `src/frontend/lib/client/api/fileroots.ts:83-86` · function · ×11 files · ×18 uses

```ts
export async function loadFileViewerText(path: string): Promise<string>
```

Read a file's text content (markdown / unknown-treated-as-text).

**`sendToThread`** · `src/frontend/lib/client/api/threads.ts:158-160` · function · ×7 files · ×9 uses

```ts
export function sendToThread(threadId: ThreadId, text: string, images: OutgoingImage[], mode: SendMode): Promise<void>
```

**`writeRootFile`** · `src/frontend/lib/client/api/fileroots.ts:77-80` · function · ×7 files · ×7 uses

```ts
export async function writeRootFile(path: string, content: string, base: string | undefined): Promise<string | undefined>
```

Write a mounted file.
- With `base`, the text `content` was made from, changes the file got since are merged in and the stored text is answered;
  an `ApiError` of status 409 when they cannot be, nothing is written then: they touch the same lines, or the file is a
  `.canvas` or `.ipynb`, which is never merged
- With `base` undefined, for a caller that does not know that text, the file is overwritten whatever it holds

**`PiRepository`** · `src/frontend/lib/client/api/pi.ts:9` · type · ×6 files · ×21 uses

```ts
export type PiRepository
```

**`ChatListing`** · `src/frontend/lib/client/api/chat.ts:93` · type · ×5 files · ×16 uses

```ts
export type ChatListing
```

A chat of the login, project chats included. `historyFile` is what `loadChatHistory` and `TabManager.showChat` take.

**`ZettelkastenEntry`** · `src/frontend/lib/client/api/zettelkasten.ts:6` · type · ×5 files · ×11 uses

```ts
export type ZettelkastenEntry
```

A note as the list shows it; `name` identifies it and is what `[[name]]` links to.

**`canvasEndpoint`** · `src/frontend/lib/client/api/canvases.ts:18-20` · function · ×5 files · ×5 uses

```ts
export function canvasEndpoint(canvasKey: string): CanvasEndpoint
```

**`CanvasEndpoint`** · `src/frontend/lib/client/api/canvases.ts:16` · type · ×4 files · ×9 uses

```ts
export type CanvasEndpoint
```

API path of one canvas's snapshot and `/mutations` routes: the owner's by key, or a share link's (with `/stream`).

**`attachReference`** · `src/frontend/lib/client/api/references.ts:26-32` · function · ×4 files · ×5 uses

```ts
export async function attachReference(path: string): Promise<Attachment>
```

Attach any document as a live reference, re-read on every send.

- Mount files (absolute paths) go through the attach route, which follows moved files
- So do library PDFs (`PDFs/<name>`) and stored project PDFs, whose extracted text it answers
- Other app documents (logical keys) are read by key, text only

**`fetchThreadBranches`** · `src/frontend/lib/client/api/threads.ts:64-66` · function · ×4 files · ×5 uses

```ts
export function fetchThreadBranches(cwd: string, signal?: AbortSignal): Promise<ThreadBranches | null>
```

The branches a new thread in `cwd` can start from; null when it gets no workspace of its own.

**`loadChatHistory`** · `src/frontend/lib/client/api/chat.ts:51-55` · function · ×4 files · ×6 uses

```ts
export async function loadChatHistory(filename: string): Promise<ChatHistory>
```

**`mediaSource`** · `src/frontend/lib/client/api/uploads.ts:60-63` · function · ×4 files · ×7 uses

```ts
export function mediaSource(url: string): string
```

The source to show an attachment from: the uploaded file while this page has it, else `url`.

**`uploadFile`** · `src/frontend/lib/client/api/uploads.ts:81-88` · function · ×4 files · ×5 uses

```ts
export async function uploadFile(chatId: string, file: File, slug: string | null = null, overwrite = false): Promise<Attachment>
```

**`ApiCredit`** · `src/frontend/lib/client/api/system.ts:38` · type · ×3 files · ×4 uses

```ts
export type ApiCredit
```

**`FindingRef`** · `src/frontend/lib/client/api/findings.ts:10` · type · ×3 files · ×21 uses

```ts
export type FindingRef
```

**`FindingsPanel`** · `src/frontend/lib/client/api/findings.ts:8` · type · ×3 files · ×11 uses

```ts
export type FindingsPanel
```

**`Login`** · `src/frontend/lib/client/api/logins.ts:7` · type · ×3 files · ×6 uses

```ts
export type Login
```

**`archiveThread`** · `src/frontend/lib/client/api/threads.ts:187-189` · function · ×3 files · ×3 uses

```ts
export function archiveThread(threadId: ThreadId, archived: boolean): Promise<void>
```

**`createDocument`** · `src/frontend/lib/client/api/documents.ts:63-65` · function · ×3 files · ×3 uses

```ts
export async function createDocument(slug: string, name: string, content: string = ""): Promise<ProjectDocument>
```

Store the new document `name`, rejected with 409 when the name is taken.

**`deleteThread`** · `src/frontend/lib/client/api/threads.ts:191-193` · function · ×3 files · ×4 uses

```ts
export function deleteThread(threadId: ThreadId): Promise<void>
```

**`fetchThreadItems`** · `src/frontend/lib/client/api/threads.ts:99-104` · function · ×3 files · ×4 uses

```ts
export async function fetchThreadItems(threadId: ThreadId, { signal, ...range }: ThreadItemsRange & { signal?: AbortSignal } = {}): Promise<ThreadItemsPage>
```

**`interruptThread`** · `src/frontend/lib/client/api/threads.ts:171-173` · function · ×3 files · ×3 uses

```ts
export function interruptThread(threadId: ThreadId): Promise<void>
```

**`listRootFiles`** · `src/frontend/lib/client/api/fileroots.ts:10-12` · function · ×3 files · ×3 uses

```ts
export async function listRootFiles(signal?: AbortSignal): Promise<{ enabled: boolean; files: RootFile[] }>
```

**`prepareWorkbench`** · `src/frontend/lib/client/api/workbench.ts:16-18` · function · ×3 files · ×3 uses

```ts
export function prepareWorkbench(path: string): Promise<PreparedWorkbench>
```

Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back.

**`saveChat`** · `src/frontend/lib/client/api/projects.ts:82-90` · function · ×3 files · ×3 uses

```ts
export async function saveChat(
  historyFile: string, projectSlug: string | null, messages: Message[],
  opts: { chatId: string; title: string; usage?: Usage; expectedRevision?: string },
): Promise<string>
```

Save a chat to `historyFile`: through its project's tab when it belongs to `projectSlug`, as a plain history otherwise.
Resolves to the chat's new revision. With an `expectedRevision` the file no longer has, rejects with an `ApiError` of status 412.

**`writeBinaryDocument`** · `src/frontend/lib/client/api/documents.ts:78-81` · function · ×3 files · ×3 uses

```ts
export async function writeBinaryDocument(slug: string, filename: string, blob: Blob): Promise<ProjectDocument>
```

**`FindingHead`** · `src/frontend/lib/client/api/findings.ts:11` · type · ×2 files · ×17 uses

```ts
export type FindingHead
```

**`HostChoice`** · `src/frontend/lib/client/api/system.ts:123` · type · ×2 files · ×3 uses

```ts
export type HostChoice
```

**`LoginMethod`** · `src/frontend/lib/client/api/logins.ts:8` · type · ×2 files · ×4 uses

```ts
export type LoginMethod
```

**`MachineStatus`** · `src/frontend/lib/client/api/system.ts:122` · type · ×2 files · ×4 uses

```ts
export type MachineStatus
```

**`OpenedWorkbenchChat`** · `src/frontend/lib/client/api/workbench.ts:65-72` · interface · ×2 files · ×9 uses

```ts
export interface OpenedWorkbenchChat
```

An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute folder of the template sets.

**`PageRecord`** · `src/frontend/lib/client/api/perf.ts:9-19` · interface · ×2 files · ×4 uses

```ts
export interface PageRecord
```

**`PiFileScope`** · `src/frontend/lib/client/api/pi.ts:12` · type · ×2 files · ×4 uses

```ts
export type PiFileScope
```

Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd).

**`SignInFlow`** · `src/frontend/lib/client/api/logins.ts:9` · type · ×2 files · ×6 uses

```ts
export type SignInFlow
```

**`StoreItem`** · `src/frontend/lib/client/api/library.ts:8` · type · ×2 files · ×7 uses

```ts
export type StoreItem
```

**`StoreItemDetail`** · `src/frontend/lib/client/api/library.ts:9` · type · ×2 files · ×2 uses

```ts
export type StoreItemDetail
```

**`ThreadListFilter`** · `src/frontend/lib/client/api/threads.ts:18-23` · interface · ×2 files · ×5 uses

```ts
export interface ThreadListFilter
```

**`UserSettingsData`** · `src/frontend/lib/client/api/system.ts:87` · type · ×2 files · ×23 uses

```ts
export type UserSettingsData
```

**`addFileRoot`** · `src/frontend/lib/client/api/fileroots.ts:46-48` · function · ×2 files · ×2 uses

```ts
export async function addFileRoot(path: string): Promise<void>
```

**`answerAsk`** · `src/frontend/lib/client/api/decisions.ts:15-18` · function · ×2 files · ×2 uses

```ts
export async function answerAsk(askId: string, choice: AskAnswerChoice): Promise<Ask>
```

Stores the answer, then delivers it; the returned ask's `delivery` says whether it reached the asker. 409 once answered.

**`applyArchitectureOperations`** · `src/frontend/lib/client/api/architecture.ts:24-26` · function · ×2 files · ×3 uses

```ts
export function applyArchitectureOperations(slug: string, ops: ArchitectureOperation[], file: string | null): Promise<ArchitectureWorkspace>
```

`file` is the editing window's source, where top-level elements drawn there are written; null for ops that name their own file, e.g. creating a system.

**`callFactory`** · `src/frontend/lib/client/api/index.ts:30` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](api/factory.ts.md#interface-callFactory)

**`cascadeDelete`** · `src/frontend/lib/client/api/chat.ts:86-90` · function · ×2 files · ×2 uses

```ts
export async function cascadeDelete(filename: string): Promise<{ status: string; deleted: string[] }>
```

**`fetchHosts`** · `src/frontend/lib/client/api/system.ts:129-131` · function · ×2 files · ×2 uses

```ts
export async function fetchHosts(signal?: AbortSignal): Promise<HostChoice[]>
```

The hosts of the network, each asked now whether its gigachad answers.

**`fetchLegacySessionItems`** · `src/frontend/lib/client/api/threads.ts:141-149` · function · ×2 files · ×3 uses

```ts
export async function fetchLegacySessionItems(sessionId: string, signal?: AbortSignal, held: ThreadItem[] = []): Promise<LegacySessionItems>
```

The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript).

With the items `held` of an earlier read only what follows those that can no longer change is sent: up to the first tool call
without a result, which fills in later. The answer is the whole transcript either way.

**`fetchModels`** · `src/frontend/lib/client/api/models.ts:6-8` · function · ×2 files · ×2 uses

```ts
export async function fetchModels(signal?: AbortSignal): Promise<ModelsResponse>
```

**`fetchPiCatalog`** · `src/frontend/lib/client/api/models.ts:25-27` · function · ×2 files · ×3 uses

```ts
export async function fetchPiCatalog(refresh = false): Promise<PiCatalog>
```

**`fetchPiRepositories`** · `src/frontend/lib/client/api/pi.ts:17-19` · function · ×2 files · ×2 uses

```ts
export async function fetchPiRepositories(): Promise<PiRepository[]>
```

Git checkouts directly under `~/git` a Pi session may start in.

**`fetchPrompts`** · `src/frontend/lib/client/api/models.ts:33-36` · function · ×2 files · ×2 uses

```ts
export async function fetchPrompts(signal?: AbortSignal): Promise<Record<string, string>>
```

**`fetchRootDiffFiles`** · `src/frontend/lib/client/api/git.ts:35-39` · function · ×2 files · ×2 uses

```ts
export async function fetchRootDiffFiles(root: string, counts = true): Promise<RootDiffFiles>
```

Files of the git working tree at a mounted root that differ from HEAD.

**`fetchThread`** · `src/frontend/lib/client/api/threads.ts:81-83` · function · ×2 files · ×3 uses

```ts
export function fetchThread(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary>
```

**`fetchThreadCommands`** · `src/frontend/lib/client/api/threads.ts:195-199` · function · ×2 files · ×2 uses

```ts
export async function fetchThreadCommands(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadCommand[]>
```

**`fetchThreadDefaults`** · `src/frontend/lib/client/api/threads.ts:53-55` · function · ×2 files · ×2 uses

```ts
export function fetchThreadDefaults(cwd: string, agent?: string | null, signal?: AbortSignal): Promise<ThreadDefaults>
```

The harness, model and thinking a new coding thread in `cwd`, with `agent` if given, starts on when created without a model.

**`fetchThreadHistory`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadHistory)

**`fetchThreadHistory`** · `src/frontend/lib/client/api/threads.ts:152-156` · function · ×2 files · ×2 uses

```ts
export async function fetchThreadHistory(threadId: ThreadId, signal?: AbortSignal): Promise<LegacySessionItems>
```

An imported thread's history before the import, read from its original file (contract imported-threads).

**`fetchThreadItems`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadItems)

**`findSynctexSource`** · `src/frontend/lib/client/api/latex.ts:19-22` · function · ×2 files · ×2 uses

```ts
export function findSynctexSource(root: string, page: number, x: number, y: number, word = "", offset = 0, occurrence = 0): Promise<SynctexClickedSource>
```

The source line and column SyncTeX finds for the spot `x`, `y` (PDF points from the top-left corner) on 1-based *page* of the PDF the root at absolute *root* built. The double-clicked *word* picks its own line of a beamer frame, whose whole body SyncTeX puts on `\end{frame}`, then the clicked character's 0-based *offset* in it and the word's 0-based *occurrence* among equal words of its rendered line give the column. Rejects with ApiError 404 when there is none, 503 without `synctex`.

**`hostKey`** · `src/frontend/lib/client/api/system.ts:126` · constant · ×2 files · ×5 uses

```ts
export const hostKey
```

Tells hosts of one name apart.

**`listAllChats`** · `src/frontend/lib/client/api/chat.ts:102-105` · function · ×2 files · ×2 uses

```ts
export async function listAllChats(signal?: AbortSignal): Promise<ChatListing[]>
```

Every chat of the login, newest first.

**`loadCanvasSnapshot`** · `src/frontend/lib/client/api/canvases.ts:44-48` · function · ×2 files · ×2 uses

```ts
export async function loadCanvasSnapshot(endpoint: CanvasEndpoint): Promise<CanvasSnapshot>
```

Canvas snapshots carry their durable mutation revision for gapless stream resume.

**`loadTexProject`** · `src/frontend/lib/client/api/latex.ts:14-16` · function · ×2 files · ×2 uses

```ts
export function loadTexProject(path: string): Promise<TexProject>
```

The LaTeX project of the file at absolute *path*: its folder, root `.tex` and, when no root was found, the candidates.

**`markZettelkastenNoteRead`** · `src/frontend/lib/client/api/zettelkasten.ts:19-21` · function · ×2 files · ×2 uses

```ts
export async function markZettelkastenNoteRead(name: string): Promise<void>
```

**`parseFiles`** · `src/frontend/lib/client/api/uploads.ts:97-101` · function · ×2 files · ×2 uses

```ts
export async function parseFiles(chatId: string, filenames: string[], slug: string | null = null): Promise<ParsedAttachment[]>
```

**`pinThread`** · `src/frontend/lib/client/api/threads.ts:179-181` · function · ×2 files · ×2 uses

```ts
export function pinThread(threadId: ThreadId, pinned: boolean): Promise<void>
```

**`postSideQuestion`** · `src/frontend/lib/client/api/threads.ts:275-278` · function · ×2 files · ×2 uses

```ts
export function postSideQuestion(threadId: ThreadId): Promise<ThreadSummary>
```

A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it.

**`readArchitecture`** · `src/frontend/lib/client/api/architecture.ts:19-21` · function · ×2 files · ×2 uses

```ts
export function readArchitecture(slug: string): Promise<ArchitectureWorkspace>
```

The whole model: every view, with saved positions applied; empty for a project without an architecture.

**`readThreadWorkspaceDiff`** · `src/frontend/lib/client/api/threadWorkspace.ts:59-61` · function · ×2 files · ×2 uses

```ts
export function readThreadWorkspaceDiff(threadId: ThreadId, since: DiffStart = "target"): Promise<BranchChanges>
```

The workspace's code, uncommitted changes included, against where its branch left the target; shaped like a factory task's diff.

**`reportWidgetError`** · `src/frontend/lib/client/api/threads.ts:337-340` · function · ×2 files · ×2 uses

```ts
export async function reportWidgetError(threadId: string, widget: string, message: string): Promise<void>
```

Hand a script error of a shown widget to the thread's agent, with the next message.

**`retryThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:34-36` · function · ×2 files · ×2 uses

```ts
export function retryThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Merge the workspace again after a failed merge, checks included.

**`runThreadCommand`** · `src/frontend/lib/client/api/threads.ts:206-208` · function · ×2 files · ×2 uses

```ts
export function runThreadCommand(threadId: ThreadId, name: string, args: string): Promise<void>
```

**`searchChats`** · `src/frontend/lib/client/api/chat.ts:108-111` · function · ×2 files · ×2 uses

```ts
export async function searchChats(query: string, limit = 20, signal?: AbortSignal): Promise<ChatSearchHit[]>
```

Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats.

**`uploadFactoryImage`** · `src/frontend/lib/client/api/factory.ts:58-63` · function · ×2 files · ×2 uses

```ts
export async function uploadFactoryImage(image: File): Promise<string>
```

Store an image for a task's request or message on the host, resolves to its absolute path.

**`writeArchitectureSource`** · `src/frontend/lib/client/api/architecture.ts:33-36` · function · ×2 files · ×2 uses

```ts
export function writeArchitectureSource(slug: string, path: string, content: string, base?: string): Promise<ArchitectureWorkspace>
```

Replaces `path` with `content`; rejected unless the model then parses without errors.
- With `base`, the text `content` was made from, changes the file got since are merged in; an `ApiError` of status 409
  when they touch the same lines, nothing is written then

**`zettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:15-17` · function · ×2 files · ×3 uses

```ts
export async function zettelkastenNote(name: string, signal?: AbortSignal): Promise<ZettelkastenNote>
```

**`ApiCredit`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-ApiCredit)

**`ApiError`** · `src/frontend/lib/client/api/index.ts:3` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/http/request.ts`](http/request.ts.md#interface-ApiError)

**`ChatSearchHit`** · `src/frontend/lib/client/api/chat.ts:99` · type · ×1 files · ×1 uses

```ts
export type ChatSearchHit
```

A chat holding the query, with its matches (capped per chat by the backend).

**`ChatSearchMatch`** · `src/frontend/lib/client/api/chat.ts:96` · type · ×1 files · ×1 uses

```ts
export type ChatSearchMatch
```

One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text.

**`ClaudeAccounts`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-ClaudeAccounts)

**`ClaudeAccounts`** · `src/frontend/lib/client/api/system.ts:13` · type · ×1 files · ×1 uses

```ts
export type ClaudeAccounts
```

**`Explanation`** · `src/frontend/lib/client/api/findings.ts:13` · type · ×1 files · ×1 uses

```ts
export type Explanation
```

**`FindingDetails`** · `src/frontend/lib/client/api/findings.ts:12` · type · ×1 files · ×3 uses

```ts
export type FindingDetails
```

**`LegacySessionItems`** · `src/frontend/lib/client/api/threads.ts:112-116` · interface · ×1 files · ×2 uses

```ts
export interface LegacySessionItems
```

**`Machine`** · `src/frontend/lib/client/api/system.ts:121` · type · ×1 files · ×12 uses

```ts
export type Machine
```

**`NewThread`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-NewThread)

**`NewThread`** · `src/frontend/lib/client/api/threads.ts:26` · type · ×1 files · ×1 uses

```ts
export type NewThread
```

A new thread; `role` names a role file, absent for a plain coding thread.

**`PanelSection`** · `src/frontend/lib/client/api/findings.ts:17` · type · ×1 files · ×1 uses

```ts
export type PanelSection
```

A collapsed section, filled only when asked for.

**`PluginEntry`** · `src/frontend/lib/client/api/plugins.ts:6` · type · ×1 files · ×1 uses

```ts
export type PluginEntry
```

**`PreparedWorkbench`** · `src/frontend/lib/client/api/workbench.ts:11-13` · interface · ×1 files · ×2 uses

```ts
export interface PreparedWorkbench
```

What `prepareWorkbench` resolves: the file's absolute disk path. The response's `kind` is not read, the client derives it from the path.

**`RemoveTurnOptions`** · `src/frontend/lib/client/api/threads.ts:220-225` · interface · ×1 files · ×1 uses

```ts
export interface RemoveTurnOptions
```

**`ShareAccess`** · `src/frontend/lib/client/api/shareLinks.ts:11` · type · ×1 files · ×1 uses

```ts
export type ShareAccess
```

**`ShareTarget`** · `src/frontend/lib/client/api/shareLinks.ts:14` · type · ×1 files · ×2 uses

```ts
export type ShareTarget
```

One shareable resource of the owner: a document key or an asset path.

**`SharedResource`** · `src/frontend/lib/client/api/shareLinks.ts:17` · type · ×1 files · ×1 uses

```ts
export type SharedResource
```

What a link opens and how. Only the resource's name is shown, never the owner's key.

**`ShownFolders`** · `src/frontend/lib/client/api/fileroots.ts:32-39` · interface · ×1 files · ×3 uses

```ts
export interface ShownFolders
```

What a read of the mount tree lists besides the mounts and their own entries.

**`ShownFolders`** · `src/frontend/lib/client/api/index.ts:10` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](api/fileroots.ts.md#interface-ShownFolders)

**`SignInQuestion`** · `src/frontend/lib/client/api/logins.ts:10` · type · ×1 files · ×1 uses

```ts
export type SignInQuestion
```

**`StoreItemIdentity`** · `src/frontend/lib/client/api/library.ts:13` · type · ×1 files · ×2 uses

```ts
export type StoreItemIdentity
```

What tells an item from every other, installed or not.

**`StoreItemKind`** · `src/frontend/lib/client/api/library.ts:11` · type · ×1 files · ×2 uses

```ts
export type StoreItemKind
```

**`ThreadItemsRange`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-ThreadItemsRange)

**`ThreadItemsRange`** · `src/frontend/lib/client/api/threads.ts:93-97` · interface · ×1 files · ×1 uses

```ts
export interface ThreadItemsRange
```

Which part of a transcript to read: the newest page, or the one before item `before`; it reaches back to item `since`, or with `whole` to the first.

**`ThreadListFilter`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-ThreadListFilter)

**`UsageReset`** · `src/frontend/lib/client/api/system.ts:20` · type · ×1 files · ×3 uses

```ts
export type UsageReset
```

**`ZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:8` · type · ×1 files · ×1 uses

```ts
export type ZettelkastenNote
```

A note with its Markdown text.

**`addDocument`** · `src/frontend/lib/client/api/documents.ts:33-35` · function · ×1 files · ×1 uses

```ts
export async function addDocument(slug: string, path: string): Promise<ProjectDocument>
```

**`addProjectCard`** · `src/frontend/lib/client/api/projects.ts:42-45` · function · ×1 files · ×1 uses

```ts
export async function addProjectCard(name: string, title: string, description: string = "", state: string = "backlog"): Promise<KanbanCard>
```

**`addRootFilesToProject`** · `src/frontend/lib/client/api/documents.ts:17-19` · function · ×1 files · ×1 uses

```ts
export async function addRootFilesToProject(slug: string, paths: string[]): Promise<ProjectDocument[]>
```

Add file-root files to a project's documents: a folder holding a root `.tex` stays one folder entry, other folders expand to their valid files.

**`answerSignIn`** · `src/frontend/lib/client/api/logins.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function answerSignIn(flow: string, question: string, value: string): Promise<void>
```

Answer an open question; 409 when it is no longer open, e.g. as the browser's callback came first.

**`answerThreadDialog`** · `src/frontend/lib/client/api/threads.ts:210-213` · function · ×1 files · ×1 uses

```ts
export function answerThreadDialog(threadId: ThreadId, dialogId: string, answer: Json): Promise<void>
```

**`answerThreadSecret`** · `src/frontend/lib/client/api/threads.ts:311-316` · function · ×1 files · ×1 uses

```ts
export function answerThreadSecret(threadId: ThreadId, requestId: string, answer: string): Promise<void>
```

Answer with a `bw://` or `op://` reference (resolved by the backend), else with the literal value; a refused answer throws its 422 message.

**`archiveThread`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-archiveThread)

**`browseDirectories`** · `src/frontend/lib/client/api/fileroots.ts:61-63` · function · ×1 files · ×1 uses

```ts
export async function browseDirectories(path: string): Promise<DirectoryListing>
```

List a backend directory for picking a workspace; `~` is the backend user's home.

**`buildLatex`** · `src/frontend/lib/client/api/latex.ts:9-11` · function · ×1 files · ×1 uses

```ts
export function buildLatex(path: string): Promise<LatexBuild>
```

Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError 503.

**`callPluginAction`** · `src/frontend/lib/client/api/plugins.ts:19-22` · function · ×1 files · ×1 uses

```ts
export async function callPluginAction(slug: string, name: string, action: string, input: Record<string, unknown> = {}): Promise<unknown>
```

The JSON result of `action`; starts the plugin's server when it is not running.

**`cancelSignIn`** · `src/frontend/lib/client/api/logins.ts:32-34` · function · ×1 files · ×1 uses

```ts
export async function cancelSignIn(flow: string): Promise<void>
```

Resolves once the sign-in has ended; one cancelled at the last moment can still be `done`.

**`chooseTexRoot`** · `src/frontend/lib/client/api/latex.ts:35-37` · function · ×1 files · ×1 uses

```ts
export function chooseTexRoot(path: string, root: string): Promise<TexProject>
```

Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project.

**`cloneFileRoot`** · `src/frontend/lib/client/api/fileroots.ts:51-53` · function · ×1 files · ×1 uses

```ts
export async function cloneFileRoot(url: string): Promise<void>
```

Clone an https or ssh git link into `~/git/<repository>` on the backend host and mount it.

**`createArchitectureSource`** · `src/frontend/lib/client/api/architecture.ts:39-42` · function · ×1 files · ×1 uses

```ts
export function createArchitectureSource(slug: string, path: string): Promise<ArchitectureWorkspace>
```

Adds a source file exactly as named, empty: for writing `.c4` by hand.

**`createBranch`** · `src/frontend/lib/client/api/chat.ts:78-80` · function · ×1 files · ×1 uses

```ts
export async function createBranch(parentFile: string, branchMessageIdx: number): Promise<{ status: string; child_file: string; chat_id: string }>
```

**`createChatStream`** · `src/frontend/lib/client/api/chat.ts:14-24` · function · ×1 files · ×1 uses

```ts
export function createChatStream({ tools, tool_options, reasoning_effort, ...fields }: ChatRequest): SSEStreamResult
```

Every field goes out as it is, so a new one needs no change here. Tool options are sent only when a tool is offered.

**`createOCRStream`** · `src/frontend/lib/client/api/system.ts:99-104` · function · ×1 files · ×1 uses

```ts
export function createOCRStream(
  imgBase64: string,
  model?: string
): SSEStreamResult
```

**`createProject`** · `src/frontend/lib/client/api/projects.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function createProject(name: string): Promise<ProjectData>
```

**`createPrompt`** · `src/frontend/lib/client/api/models.ts:51-53` · function · ×1 files · ×1 uses

```ts
export async function createPrompt(slug: string, content: string): Promise<{ slug: string; name: string }>
```

Store the new prompt `slug`, rejected with 409 when the slug is taken.

**`createScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function createScheduledTask(task: TaskDefinition): Promise<ScheduledTask>
```

**`createShare`** · `src/frontend/lib/client/api/shareLinks.ts:29-31` · function · ×1 files · ×1 uses

```ts
export async function createShare(target: ShareTarget): Promise<{ secret: string; access: ShareAccess }>
```

Issue the target's link secret, replacing any previous link. The backend never shows it again.

**`createTexProjectFile`** · `src/frontend/lib/client/api/latex.ts:40-43` · function · ×1 files · ×1 uses

```ts
export async function createTexProjectFile(folder: string, name: string): Promise<string>
```

Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path.

**`createWorkbenchDocument`** · `src/frontend/lib/client/api/workbench.ts:25-28` · function · ×1 files · ×1 uses

```ts
export async function createWorkbenchDocument(slug: string, name: string, template?: string): Promise<string>
```

Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path.

- *template* names a LaTeX template set: the document becomes a presentation folder `<stem>/main.tex` with the theme beside it

**`createWorktree`** · `src/frontend/lib/client/api/git.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function createWorktree(root: string, name: string, base: string): Promise<RootFile>
```

Pull `base`, then branch worktree `name` off it, returns the new worktree's path.

**`createZettelkastenFolder`** · `src/frontend/lib/client/api/zettelkasten.ts:47-49` · function · ×1 files · ×1 uses

```ts
export async function createZettelkastenFolder(folder: string): Promise<void>
```

**`declineThreadSecret`** · `src/frontend/lib/client/api/threads.ts:318-321` · function · ×1 files · ×1 uses

```ts
export function declineThreadSecret(threadId: ThreadId, requestId: string): Promise<void>
```

**`deleteArchitectureSources`** · `src/frontend/lib/client/api/architecture.ts:45-49` · function · ×1 files · ×1 uses

```ts
export function deleteArchitectureSources(slug: string, paths: string[]): Promise<ArchitectureWorkspace>
```

Deletes the files together, rejected while the remaining files still use what they declare.

**`deleteAttachment`** · `src/frontend/lib/client/api/uploads.ts:103-107` · function · ×1 files · ×3 uses

```ts
export async function deleteAttachment(chatId: string, filename: string, slug: string | null = null): Promise<void>
```

**`deleteProject`** · `src/frontend/lib/client/api/projects.ts:29-32` · function · ×1 files · ×1 uses

```ts
export async function deleteProject(name: string): Promise<void>
```

**`deleteProjectCard`** · `src/frontend/lib/client/api/projects.ts:52-55` · function · ×1 files · ×1 uses

```ts
export async function deleteProjectCard(name: string, cardId: string): Promise<void>
```

**`deletePrompt`** · `src/frontend/lib/client/api/models.ts:60-63` · function · ×1 files · ×1 uses

```ts
export async function deletePrompt(slug: string): Promise<void>
```

**`deleteScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function deleteScheduledTask(taskId: string): Promise<void>
```

**`deleteThread`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-deleteThread)

**`deleteWorktreeBranch`** · `src/frontend/lib/client/api/git.ts:29-32` · function · ×1 files · ×1 uses

```ts
export async function deleteWorktreeBranch(root: string, branch: string, force = false): Promise<void>
```

Throws ApiError 409 when the branch is not fully merged and `force` is off.

**`deleteZettelkastenFolder`** · `src/frontend/lib/client/api/zettelkasten.ts:56-58` · function · ×1 files · ×1 uses

```ts
export async function deleteZettelkastenFolder(folder: string): Promise<void>
```

Delete an empty folder; one that holds anything is refused.

**`deleteZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:23-25` · function · ×1 files · ×1 uses

```ts
export async function deleteZettelkastenNote(name: string): Promise<void>
```

**`dismissFindings`** · `src/frontend/lib/client/api/findings.ts:36-38` · function · ×1 files · ×1 uses

```ts
export async function dismissFindings(repo: string, findings: readonly FindingRef[], reason: string): Promise<void>
```

**`editTopics`** · `src/frontend/lib/client/api/memory.ts:17-20` · function · ×1 files · ×1 uses

```ts
export async function editTopics(edits: TopicEdit[]): Promise<EditResult[]>
```

Apply `edits` as the user; edits on one topic are all-or-nothing, each reports its result in order.

**`editZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:28-30` · function · ×1 files · ×1 uses

```ts
export async function editZettelkastenNote(name: string, source: string, replaced: string): Promise<void>
```

Replace a note's whole file, header included; refused when it no longer is `replaced`, the `source` it was read with.

**`enableScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:19-21` · function · ×1 files · ×2 uses

```ts
export function enableScheduledTask(taskId: string, enabled: boolean): Promise<ScheduledTask>
```

**`fetchAgents`** · `src/frontend/lib/client/api/index.ts:25` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](api/pi.ts.md#interface-fetchAgents)

**`fetchAgents`** · `src/frontend/lib/client/api/pi.ts:22-24` · function · ×1 files · ×1 uses

```ts
export function fetchAgents(signal?: AbortSignal): Promise<AgentChoice[]>
```

The agents a new thread can start with on the asked host, the owner's own first.

**`fetchBackendConfig`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-fetchBackendConfig)

**`fetchBackendConfig`** · `src/frontend/lib/client/api/system.ts:66-68` · function · ×1 files · ×1 uses

```ts
export async function fetchBackendConfig(signal?: AbortSignal): Promise<BackendConfig>
```

**`fetchBranchMeta`** · `src/frontend/lib/client/api/chat.ts:46-49` · function · ×1 files · ×1 uses

```ts
export async function fetchBranchMeta(signal?: AbortSignal): Promise<Record<string, BranchMeta>>
```

An unreadable chat's entry is `{}`: callers read every field optionally.

**`fetchBranchMeta`** · `src/frontend/lib/client/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](api/chat.ts.md#interface-fetchBranchMeta)

**`fetchChatSkills`** · `src/frontend/lib/client/api/chat.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function fetchChatSkills(): Promise<Schemas["ChatSkillEntry"][]>
```

The skills a plain chat calls by opening a message with `$<name>`.

**`fetchChatTools`** · `src/frontend/lib/client/api/chat.ts:114-116` · function · ×1 files · ×1 uses

```ts
export async function fetchChatTools(signal?: AbortSignal): Promise<string[]>
```

The names of the tools a chat may enable.

**`fetchChatTools`** · `src/frontend/lib/client/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](api/chat.ts.md#interface-fetchChatTools)

**`fetchClaudeAccounts`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-fetchClaudeAccounts)

**`fetchClaudeAccounts`** · `src/frontend/lib/client/api/system.ts:16-18` · function · ×1 files · ×1 uses

```ts
export async function fetchClaudeAccounts(signal?: AbortSignal): Promise<ClaudeAccounts>
```

The Claude subscriptions Pi can use: the one it uses now and the others. Host-access logins only, like the calls below.

**`fetchClaudeApiKeys`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-fetchClaudeApiKeys)

**`fetchClaudeApiKeys`** · `src/frontend/lib/client/api/system.ts:41-43` · function · ×1 files · ×1 uses

```ts
export async function fetchClaudeApiKeys(signal?: AbortSignal): Promise<ApiCredit[]>
```

The Claude accounts with an API key and an estimate of what is left of their credits, never the keys.

**`fetchHarnesses`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchHarnesses)

**`fetchHarnesses`** · `src/frontend/lib/client/api/threads.ts:48-50` · function · ×1 files · ×1 uses

```ts
export function fetchHarnesses(signal?: AbortSignal): Promise<Harness[]>
```

**`fetchHosts`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-fetchHosts)

**`fetchKernelSpecs`** · `src/frontend/lib/client/api/jupyter.ts:6-8` · function · ×1 files · ×1 uses

```ts
export function fetchKernelSpecs(path: string, signal?: AbortSignal): Promise<KernelSpecs>
```

The kernel environments for the notebook at absolute `path`, and the one it opens with.

**`fetchLogins`** · `src/frontend/lib/client/api/logins.ts:13-15` · function · ×1 files · ×1 uses

```ts
export async function fetchLogins(kind: string, signal?: AbortSignal): Promise<Login[]>
```

What can be signed in to, of one `kind` such as `provider`.

**`fetchMachineStatuses`** · `src/frontend/lib/client/api/system.ts:144-146` · function · ×1 files · ×1 uses

```ts
export async function fetchMachineStatuses(signal?: AbortSignal): Promise<MachineStatus[]>
```

Asks every machine now; takes seconds when one does not answer.

**`fetchMachines`** · `src/frontend/lib/client/api/system.ts:134-136` · function · ×1 files · ×1 uses

```ts
export async function fetchMachines(signal?: AbortSignal): Promise<Machine[]>
```

The machines whose compute agents may use.

**`fetchModels`** · `src/frontend/lib/client/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-fetchModels)

**`fetchPiCatalog`** · `src/frontend/lib/client/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-fetchPiCatalog)

**`fetchPiFiles`** · `src/frontend/lib/client/api/pi.ts:27-31` · function · ×1 files · ×1 uses

```ts
export async function fetchPiFiles(scope: PiFileScope): Promise<string[]>
```

Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion.

**`fetchPiPackages`** · `src/frontend/lib/client/api/pi.ts:44-46` · function · ×1 files · ×1 uses

```ts
export async function fetchPiPackages(signal?: AbortSignal): Promise<PiInstalledPackage[]>
```

**`fetchPlotFigure`** · `src/frontend/lib/client/api/chat.ts:32-34` · function · ×1 files · ×1 uses

```ts
export async function fetchPlotFigure(assetPath: string): Promise<PlotFigure>
```

The figure of a plot stored as the sandbox file `assetPath`, which never changes.

**`fetchPreviewModels`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-fetchPreviewModels)

**`fetchPreviewModels`** · `src/frontend/lib/client/api/system.ts:57-59` · function · ×1 files · ×1 uses

```ts
export async function fetchPreviewModels(signal?: AbortSignal): Promise<PreviewModels | null>
```

What this preview's model calls run on, as gateway ids; null outside a preview.

**`fetchPromptBlocks`** · `src/frontend/lib/client/api/models.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptBlocks(): Promise<Record<string, string>>
```

**`fetchPromptList`** · `src/frontend/lib/client/api/models.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptList(): Promise<PromptMeta[]>
```

**`fetchPromptRaw`** · `src/frontend/lib/client/api/models.ts:46-48` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptRaw(slug: string): Promise<{ slug: string; content: string }>
```

**`fetchPrompts`** · `src/frontend/lib/client/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-fetchPrompts)

**`fetchProviderUsage`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-fetchProviderUsage)

**`fetchProviderUsage`** · `src/frontend/lib/client/api/system.ts:9-11` · function · ×1 files · ×1 uses

```ts
export async function fetchProviderUsage(refresh = false): Promise<{ reports: ProviderUsageReport[] }>
```

Subscription usage per Pi login; `refresh` skips the server's 5 minute cache.

**`fetchReasoningLevels`** · `src/frontend/lib/client/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-fetchReasoningLevels)

**`fetchReasoningLevels`** · `src/frontend/lib/client/api/models.ts:10-12` · function · ×1 files · ×1 uses

```ts
export async function fetchReasoningLevels(model: string, signal?: AbortSignal): Promise<ReasoningLevels>
```

**`fetchRootDiffContent`** · `src/frontend/lib/client/api/git.ts:46-48` · function · ×1 files · ×1 uses

```ts
export async function fetchRootDiffContent(root: string, path: string): Promise<{ base_content: string; content: string }>
```

**`fetchRootFileDiff`** · `src/frontend/lib/client/api/git.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function fetchRootFileDiff(root: string, path: string): Promise<components["schemas"]["FileDiffResponse"]>
```

Unified patch of one changed file, `supported` is false for binary or oversized files.

**`fetchScheduledTasks`** · `src/frontend/lib/client/api/schedules.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function fetchScheduledTasks(signal?: AbortSignal): Promise<ScheduledTask[]>
```

**`fetchSideQuestions`** · `src/frontend/lib/client/api/threads.ts:281-284` · function · ×1 files · ×1 uses

```ts
export function fetchSideQuestions(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary[]>
```

The thread's side-question forks, oldest first.

**`fetchSignIn`** · `src/frontend/lib/client/api/logins.ts:22-24` · function · ×1 files · ×2 uses

```ts
export async function fetchSignIn(flow: string, signal?: AbortSignal): Promise<SignInFlow>
```

**`fetchSkills`** · `src/frontend/lib/client/api/threads.ts:202-204` · function · ×1 files · ×1 uses

```ts
export function fetchSkills(): Promise<SkillSummary[]>
```

The user's skill library; it belongs to no thread.

**`fetchStoreItem`** · `src/frontend/lib/client/api/library.ts:22-24` · function · ×1 files · ×1 uses

```ts
export async function fetchStoreItem({ kind, catalogue, entry }: StoreItemIdentity, signal?: AbortSignal): Promise<StoreItemDetail>
```

**`fetchStoreItems`** · `src/frontend/lib/client/api/library.ts:16-20` · function · ×1 files · ×1 uses

```ts
export async function fetchStoreItems(
  request: { kind: StoreItemKind; source?: string; query?: string; cursor?: string }, signal?: AbortSignal,
): Promise<StoreItemPage>
```

`source`: a catalogue's id, `installed` or `own`; absent: everything but the catalogues that only their own search reaches.

**`fetchTaskRuns`** · `src/frontend/lib/client/api/schedules.ts:32-34` · function · ×1 files · ×1 uses

```ts
export function fetchTaskRuns(taskId: string, signal?: AbortSignal): Promise<TaskRun[]>
```

The task's last runs, newest first.

**`fetchThread`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThread)

**`fetchThreadCheckpoints`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadCheckpoints)

**`fetchThreadCheckpoints`** · `src/frontend/lib/client/api/threads.ts:216-218` · function · ×1 files · ×1 uses

```ts
export function fetchThreadCheckpoints(threadId: ThreadId, signal?: AbortSignal): Promise<Checkpoint[]>
```

The turns the thread can return to, one checkpoint per completed turn, oldest first.

**`fetchThreadConfiguration`** · `src/frontend/lib/client/api/threads.ts:58-61` · function · ×1 files · ×1 uses

```ts
export function fetchThreadConfiguration(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadConfiguration>
```

What the thread runs on now; rejects with 404 or 400 once its agent was deleted or became invalid.

**`fetchThreadContextBreakdown`** · `src/frontend/lib/client/api/threads.ts:256-258` · function · ×1 files · ×1 uses

```ts
export function fetchThreadContextBreakdown(threadId: ThreadId, signal?: AbortSignal): Promise<ContextBreakdown>
```

Where the thread's context tokens go; 409 when the harness cannot tell.

**`fetchThreadContextUsage`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadContextUsage)

**`fetchThreadContextUsage`** · `src/frontend/lib/client/api/threads.ts:296-299` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadContextUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ContextUsage>
```

**`fetchThreadPending`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadPending)

**`fetchThreadPending`** · `src/frontend/lib/client/api/threads.ts:239-241` · function · ×1 files · ×1 uses

```ts
export function fetchThreadPending(threadId: ThreadId, signal?: AbortSignal): Promise<PendingMessage[]>
```

The messages waiting for delivery, oldest first; 409 when the harness has neither steer nor queue.

**`fetchThreadPlot`** · `src/frontend/lib/client/api/threads.ts:343-346` · function · ×1 files · ×1 uses

```ts
export function fetchThreadPlot(threadId: ThreadId, callId: string): Promise<PlotFigure>
```

The figure of a plot the thread's agent showed, by the id of its part.

**`fetchThreadSecrets`** · `src/frontend/lib/client/api/threads.ts:302-306` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadSecrets(threadId: ThreadId, signal?: AbortSignal): Promise<OpenSecretRequest[]>
```

The thread's open secret requests, oldest first.

**`fetchThreadToolStatus`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadToolStatus)

**`fetchThreadToolStatus`** · `src/frontend/lib/client/api/threads.ts:261-266` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadToolStatus(threadId: ThreadId, signal?: AbortSignal): Promise<ToolStatusLine[]>
```

The tool-server status lines set now on the thread.

**`fetchThreadUiParts`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadUiParts)

**`fetchThreadUiParts`** · `src/frontend/lib/client/api/threads.ts:324-329` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadUiParts(threadId: ThreadId, signal?: AbortSignal): Promise<UiPart[]>
```

The thread's UI-only tool output, oldest first.

**`fetchThreadUsage`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadUsage)

**`fetchThreadUsage`** · `src/frontend/lib/client/api/threads.ts:331-334` · function · ×1 files · ×1 uses

```ts
export function fetchThreadUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadUsage>
```

**`fetchThreads`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreads)

**`fetchThreads`** · `src/frontend/lib/client/api/threads.ts:68-70` · function · ×1 files · ×1 uses

```ts
export function fetchThreads(filter: ThreadListFilter = {}, signal?: AbortSignal): Promise<ThreadSummary[]>
```

**`fetchToolOutput`** · `src/frontend/lib/client/api/threads.ts:107-110` · function · ×1 files · ×1 uses

```ts
export async function fetchToolOutput(threadId: ThreadId, callId: string): Promise<string>
```

The whole text of a tool output that the items carry shortened.

**`fetchUsageReport`** · `src/frontend/lib/client/api/threads.ts:287-294` · function · ×1 files · ×1 uses

```ts
export async function fetchUsageReport(
  range: UsageTimeRange,
  granularity: UsageGranularity,
  { refresh = false, signal }: { refresh?: boolean, signal?: AbortSignal } = {},
): Promise<UsageReport>
```

The usage dashboard's report; `refresh` makes the backend read changed session files first instead of serving its last refresh.

**`fetchUserSettings`** · `src/frontend/lib/client/api/system.ts:90-92` · function · ×1 files · ×1 uses

```ts
export async function fetchUserSettings(signal?: AbortSignal): Promise<UserSettingsData>
```

The signed-in user's settings; unset ones are absent.

**`fetchWorkbenchChats`** · `src/frontend/lib/client/api/workbench.ts:98-101` · function · ×1 files · ×1 uses

```ts
export async function fetchWorkbenchChats(path: string): Promise<{ link: WorkbenchChatLink; threads: ThreadSummary[] }>
```

The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order.

**`fetchWorktrees`** · `src/frontend/lib/client/api/git.ts:7-9` · function · ×1 files · ×1 uses

```ts
export async function fetchWorktrees(root: string, checkout?: string): Promise<WorktreeList>
```

The clone's worktrees, with counts for those the sidebar shows; `checkout` names the selected one.

**`fetchWorktrees`** · `src/frontend/lib/client/api/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](api/git.ts.md#interface-fetchWorktrees)

**`fileRootPaths`** · `src/frontend/lib/client/api/fileroots.ts:26-29` · function · ×1 files · ×1 uses

```ts
export async function fileRootPaths(): Promise<string[]>
```

The absolute paths of the mounts that exist, without listing their files.

**`fileRootTree`** · `src/frontend/lib/client/api/fileroots.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function fileRootTree({ worktrees = [], expanded = [], whole = [] }: ShownFolders = {}, signal?: AbortSignal): Promise<RootTree>
```

Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead.

**`fileRootTree`** · `src/frontend/lib/client/api/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](api/fileroots.ts.md#interface-fileRootTree)

**`fileRootsEnabled`** · `src/frontend/lib/client/api/fileroots.ts:21-23` · function · ×1 files · ×1 uses

```ts
export async function fileRootsEnabled(signal?: AbortSignal): Promise<{ enabled: boolean }>
```

Whether any file root is mounted, without listing its files.

**`fileRootsEnabled`** · `src/frontend/lib/client/api/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](api/fileroots.ts.md#interface-fileRootsEnabled)

**`findSlideEnd`** · `src/frontend/lib/client/api/latex.ts:30-32` · function · ×1 files · ×1 uses

```ts
export function findSlideEnd(root: string, page: number): Promise<SynctexSource>
```

The source line after the slide on 1-based *page* of the PDF the root at absolute *root* built, where Neovim's cursor makes "Add slide" put the next frame: the slide's `\end{frame}`, or the heading of a theme's chapter slide. Rejects with ApiError 404 when there is none, 403 for a file outside the roots.

**`findSynctexView`** · `src/frontend/lib/client/api/latex.ts:25-27` · function · ×1 files · ×1 uses

```ts
export function findSynctexView(root: string, file: string, line: number): Promise<SynctexView>
```

The PDF spot SyncTeX finds for 1-based *line* of the source *file* (absolute) in the PDF the root at absolute *root* built. Rejects with ApiError 404 when there is none, 403 for a file outside the roots, 503 without `synctex`.

**`forkThread`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-forkThread)

**`forkThread`** · `src/frontend/lib/client/api/threads.ts:269-272` · function · ×1 files · ×1 uses

```ts
export function forkThread(threadId: ThreadId, checkpointId: CheckpointId): Promise<ThreadSummary>
```

A new thread holding the transcript up to the checkpoint, registered to the current user.

**`getFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function getFactoryPreview(id: string): Promise<FactoryPreview | null>
```

The task's preview, null when none was started.

**`getFactoryTaskDiff`** · `src/frontend/lib/client/api/factory.ts:35-37` · function · ×1 files · ×1 uses

```ts
export function getFactoryTaskDiff(id: string, since: DiffStart): Promise<BranchChanges>
```

The backend's diff of the task's code (its branch, or its worktree while that still holds the branch) against its target branch or the commit it started on.

**`installConnectorAt`** · `src/frontend/lib/client/api/library.ts:32-34` · function · ×1 files · ×1 uses

```ts
export async function installConnectorAt(url: string, name?: string): Promise<StoreItemDetail>
```

Install the MCP server that answers at `url`.

**`installStoreItem`** · `src/frontend/lib/client/api/library.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function installStoreItem({ kind, catalogue, entry }: StoreItemIdentity): Promise<StoreItemDetail>
```

Install the item, or update it to its present version.

**`isBackendReachable`** · `src/frontend/lib/client/api/system.ts:78-85` · function · ×1 files · ×1 uses

```ts
export async function isBackendReachable(): Promise<boolean>
```

Whether the backend answers requests right now; never rejects.

Asks an `/api` route, not `/healthz`: the dev stack over the tailnet routes only `/api` to the backend. A 4xx is still
an answer, a 5xx is a proxy without a backend or a backend without its database.

**`keepLocalFile`** · `src/frontend/lib/client/api/uploads.ts:43-52` · function · ×1 files · ×1 uses

```ts
export function keepLocalFile(url: string, file: File): void
```

Show and read the attachment at `url` from `file` from now on.

**`keepThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:49-51` · function · ×1 files · ×1 uses

```ts
export function keepThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Count the running preview as used, so the backend does not stop it as idle; starts nothing.

**`landThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:29-31` · function · ×1 files · ×1 uses

```ts
export function landThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Land the thread's workspace on its target branch.

**`listAllDocuments`** · `src/frontend/lib/client/api/documents.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function listAllDocuments(): Promise<ProjectDocument[]>
```

**`listAllDocuments`** · `src/frontend/lib/client/api/index.ts:14` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](api/documents.ts.md#interface-listAllDocuments)

**`listChatHistories`** · `src/frontend/lib/client/api/chat.ts:41-43` · function · ×1 files · ×1 uses

```ts
export async function listChatHistories(signal?: AbortSignal): Promise<ChatHistoriesResponse>
```

**`listChatHistories`** · `src/frontend/lib/client/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](api/chat.ts.md#interface-listChatHistories)

**`listDecided`** · `src/frontend/lib/client/api/decisions.ts:21-25` · function · ×1 files · ×1 uses

```ts
export async function listDecided(origin: string | null = null): Promise<DecidedEntry[]>
```

Recorded entries, plus the factory's decisions of the Pi session `origin` when given; newest first.

**`listNotes`** · `src/frontend/lib/client/api/documents.ts:29-31` · function · ×1 files · ×1 uses

```ts
export async function listNotes(signal?: AbortSignal): Promise<ProjectDocument[]>
```

**`listNotes`** · `src/frontend/lib/client/api/index.ts:14` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](api/documents.ts.md#interface-listNotes)

**`listOpenAsks`** · `src/frontend/lib/client/api/decisions.ts:9-12` · function · ×1 files · ×1 uses

```ts
export async function listOpenAsks(): Promise<Ask[]>
```

The open asks, oldest first.

**`listPlugins`** · `src/frontend/lib/client/api/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/plugins.ts`](api/plugins.ts.md#interface-listPlugins)

**`listPlugins`** · `src/frontend/lib/client/api/plugins.ts:10-12` · function · ×1 files · ×1 uses

```ts
export async function listPlugins(signal?: AbortSignal): Promise<Record<string, PluginEntry[]>>
```

The plugins of every project that has one, by project slug.

**`listProjectDocuments`** · `src/frontend/lib/client/api/documents.ts:21-23` · function · ×1 files · ×1 uses

```ts
export async function listProjectDocuments(slug: string, signal?: AbortSignal): Promise<ProjectDocument[]>
```

**`listProjectDocuments`** · `src/frontend/lib/client/api/index.ts:14` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](api/documents.ts.md#interface-listProjectDocuments)

**`listProjects`** · `src/frontend/lib/client/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](api/projects.ts.md#interface-listProjects)

**`listProjects`** · `src/frontend/lib/client/api/projects.ts:13-16` · function · ×1 files · ×1 uses

```ts
export async function listProjects(signal?: AbortSignal): Promise<ProjectListItem[]>
```

**`loadLatexTemplates`** · `src/frontend/lib/client/api/latex.ts:52-54` · function · ×1 files · ×1 uses

```ts
export function loadLatexTemplates(root: string): Promise<LatexTemplates>
```

The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation.

**`loadPluginPage`** · `src/frontend/lib/client/api/plugins.ts:14-16` · function · ×1 files · ×1 uses

```ts
export function loadPluginPage(slug: string, name: string, signal?: AbortSignal): Promise<PluginPage>
```

**`loadProject`** · `src/frontend/lib/client/api/projects.ts:21-23` · function · ×1 files · ×1 uses

```ts
export async function loadProject(name: string): Promise<ProjectData>
```

**`loadTemplateSets`** · `src/frontend/lib/client/api/index.ts:29` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](api/latex.ts.md#interface-loadTemplateSets)

**`loadTemplateSets`** · `src/frontend/lib/client/api/latex.ts:57-59` · function · ×1 files · ×1 uses

```ts
export function loadTemplateSets(): Promise<TemplateSetInfo[]>
```

The template sets a new presentation can start from.

**`localFile`** · `src/frontend/lib/client/api/uploads.ts:55-57` · function · ×1 files · ×1 uses

```ts
export function localFile(url: string): File | undefined
```

The file this page uploaded as the attachment at `url`, none when it is not kept.

**`markWorkbenchChatInformed`** · `src/frontend/lib/client/api/workbench.ts:104-107` · function · ×1 files · ×1 uses

```ts
export async function markWorkbenchChatInformed(path: string, threadId: string): Promise<WorkbenchChatLink>
```

Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link.

**`mergeBranch`** · `src/frontend/lib/client/api/chat.ts:82-84` · function · ×1 files · ×1 uses

```ts
export async function mergeBranch(childFile: string): Promise<{ status: string }>
```

**`moveHistoryItem`** · `src/frontend/lib/client/api/chat.ts:74-76` · function · ×1 files · ×1 uses

```ts
export async function moveHistoryItem(filename: string, targetDir: string): Promise<{ status: string; new_path: string }>
```

**`moveProjectCard`** · `src/frontend/lib/client/api/projects.ts:47-50` · function · ×1 files · ×1 uses

```ts
export async function moveProjectCard(name: string, cardId: string, state: string): Promise<KanbanCard>
```

**`moveZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function moveZettelkastenNote(name: string, folder: string): Promise<void>
```

Move a note into `folder`, "" for unsorted.

**`objectUrlOf`** · `src/frontend/lib/client/api/uploads.ts:26-32` · function · ×1 files · ×1 uses

```ts
export function objectUrlOf(file: File): string
```

The `blob:` URL of `file`, the same one on every call until `releaseObjectUrl`.

**`openDefaultWorktree`** · `src/frontend/lib/client/api/git.ts:17-19` · function · ×1 files · ×1 uses

```ts
export async function openDefaultWorktree(root: string): Promise<RootFile>
```

Open the inferred default branch without pulling or switching the main checkout.

**`openPdfAnnotations`** · `src/frontend/lib/client/api/canvases.ts:10-13` · function · ×1 files · ×1 uses

```ts
export async function openPdfAnnotations(path: string): Promise<string>
```

Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use.

**`openWorkbenchChat`** · `src/frontend/lib/client/api/workbench.ts:86-95` · function · ×1 files · ×4 uses

```ts
export async function openWorkbenchChat({ path, threadId, new: fresh = false, model }: { path: string; threadId?: string; new?: boolean; model?: ModelRef | null }): Promise<OpenedWorkbenchChat>
```

Open the chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the file's active one.

- *threadId* resumes that thread, *new* starts one, otherwise the active thread resumes (a new one without)
- *model* applies to a new thread only (none: the role's defaults), a resumed one keeps its own

**`overruleDecided`** · `src/frontend/lib/client/api/decisions.ts:28-30` · function · ×1 files · ×1 uses

```ts
export async function overruleDecided(overrule: OverruleRequest): Promise<DecidedEntry>
```

Stores the overrule, then delivers it to the decider. 409 once overruled.

**`pastePiVideo`** · `src/frontend/lib/client/api/pi.ts:34-39` · function · ×1 files · ×1 uses

```ts
export async function pastePiVideo(video: File, scope: PiFileScope): Promise<string>
```

Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`).

**`pickPreviewModel`** · `src/frontend/lib/client/api/system.ts:62-64` · function · ×1 files · ×1 uses

```ts
export async function pickPreviewModel(model: string): Promise<PreviewModels>
```

Let this preview run `model`, a stored selector. Only for a pick in a model menu.

**`pinThread`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-pinThread)

**`postTaskQuestion`** · `src/frontend/lib/client/api/factory.ts:40-42` · function · ×1 files · ×1 uses

```ts
export function postTaskQuestion(id: string): Promise<ThreadSummary>
```

A hidden thread that reads the task's folder, for a question about its changes; the caller deletes it.

**`postThread`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-postThread)

**`postThread`** · `src/frontend/lib/client/api/threads.ts:73-75` · function · ×1 files · ×1 uses

```ts
export function postThread(thread: NewThread): Promise<ThreadSummary>
```

Start a thread, registered to the current user.

**`promoteToTexProject`** · `src/frontend/lib/client/api/latex.ts:46-49` · function · ×1 files · ×1 uses

```ts
export async function promoteToTexProject(slug: string, path: string): Promise<string>
```

Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder.

**`putThreadModel`** · `src/frontend/lib/client/api/threads.ts:175-177` · function · ×1 files · ×1 uses

```ts
export function putThreadModel(threadId: ThreadId, model: ModelRef): Promise<void>
```

**`readArchitecture`** · `src/frontend/lib/client/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](api/architecture.ts.md#interface-readArchitecture)

**`readFileRootRendered`** · `src/frontend/lib/client/api/fileroots.ts:65-68` · function · ×1 files · ×1 uses

```ts
export async function readFileRootRendered(path: string): Promise<string>
```

**`readFindingDetails`** · `src/frontend/lib/client/api/findings.ts:30-34` · function · ×1 files · ×1 uses

```ts
export async function readFindingDetails(repo: string, findings: readonly FindingRef[]): Promise<FindingDetails[]>
```

The details of `findings` in the order asked.

**`readFindingsPanel`** · `src/frontend/lib/client/api/findings.ts:20-27` · function · ×1 files · ×1 uses

```ts
export async function readFindingsPanel(
  repo: string,
  request: { sessions?: readonly string[]; exploration?: string; open?: readonly PanelSection[] },
): Promise<FindingsPanel>
```

With `sessions` narrowed to the findings these agent sessions saw; `open` names the collapsed sections to fill.

**`readShareAccess`** · `src/frontend/lib/client/api/shareLinks.ts:23-26` · function · ×1 files · ×1 uses

```ts
export async function readShareAccess(target: ShareTarget): Promise<ShareAccess | null>
```

What the target's live link allows, null without one.

**`readSharedResource`** · `src/frontend/lib/client/api/shareLinks.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function readSharedResource(secret: string): Promise<SharedResource>
```

**`readSubagentThreads`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](api/threadWorkspace.ts.md#interface-readSubagentThreads)

**`readSubagentThreads`** · `src/frontend/lib/client/api/threadWorkspace.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function readSubagentThreads(signal?: AbortSignal): Promise<ThreadId[]>
```

The ids of the user's threads whose subagents (the factory's scouts and explainers) still work, also while the thread itself is idle.

**`readThreadWorkspace`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](api/threadWorkspace.ts.md#interface-readThreadWorkspace)

**`readThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:9-11` · function · ×1 files · ×1 uses

```ts
export function readThreadWorkspace(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadWorkspaceState>
```

The thread's workspace and its preview's status; never starts a preview.

**`readTopic`** · `src/frontend/lib/client/api/memory.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function readTopic(path: string): Promise<Topic>
```

A topic with its facts.

**`readUnmergedThreads`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](api/threadWorkspace.ts.md#interface-readUnmergedThreads)

**`readUnmergedThreads`** · `src/frontend/lib/client/api/threadWorkspace.ts:14-16` · function · ×1 files · ×1 uses

```ts
export function readUnmergedThreads(signal?: AbortSignal): Promise<ThreadId[]>
```

The ids of the user's threads whose workspace holds work not merged yet, a released one's branch included.

**`releaseObjectUrl`** · `src/frontend/lib/client/api/uploads.ts:35-40` · function · ×1 files · ×1 uses

```ts
export function releaseObjectUrl(file: File): void
```

Drop the `blob:` URL of `file`, unless the file is kept for its attachment (`keepLocalFile`).

**`removeClaudeAccount`** · `src/frontend/lib/client/api/system.ts:34-36` · function · ×1 files · ×1 uses

```ts
export async function removeClaudeAccount(account: string): Promise<void>
```

Forget a subscription Pi does not use now.

**`removeClaudeApiKey`** · `src/frontend/lib/client/api/system.ts:50-52` · function · ×1 files · ×1 uses

```ts
export async function removeClaudeApiKey(account: string): Promise<void>
```

**`removeFileRoot`** · `src/frontend/lib/client/api/fileroots.ts:55-58` · function · ×1 files · ×1 uses

```ts
export async function removeFileRoot(path: string): Promise<void>
```

**`removeStoreItem`** · `src/frontend/lib/client/api/library.ts:36-38` · function · ×1 files · ×1 uses

```ts
export async function removeStoreItem(installedId: string): Promise<void>
```

**`removeThreadTurn`** · `src/frontend/lib/client/api/threads.ts:231-236` · function · ×1 files · ×1 uses

```ts
export async function removeThreadTurn(threadId: ThreadId, turn: TurnId, { dryRun = false, restoreFiles = true }: RemoveTurnOptions = {}): Promise<TurnId[]>
```

Remove `turn` and every later turn; answers them, oldest first. The engine emits no item removal, so after a
non-dry run the caller re-reads the items. 409 while a turn runs.

**`removeWorktree`** · `src/frontend/lib/client/api/git.ts:24-26` · function · ×1 files · ×2 uses

```ts
export async function removeWorktree(root: string, path: string, force = false): Promise<void>
```

Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off.

**`renameProject`** · `src/frontend/lib/client/api/projects.ts:38-40` · function · ×1 files · ×1 uses

```ts
export function renameProject(slug: string, name: string): Promise<{ name: string; slug: string; archived: boolean }>
```

**`renameThread`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-renameThread)

**`renameThread`** · `src/frontend/lib/client/api/threads.ts:183-185` · function · ×1 files · ×1 uses

```ts
export function renameThread(threadId: ThreadId, title: string): Promise<void>
```

**`renameThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:39-41` · function · ×1 files · ×1 uses

```ts
export function renameThreadWorkspace(threadId: ThreadId, branch: string): Promise<ThreadWorkspaceState>
```

Rename the branch of the thread's workspace; the factory refuses a taken or invalid name and a workspace that lands or is reviewed.

**`renameZettelkastenFolder`** · `src/frontend/lib/client/api/zettelkasten.ts:51-53` · function · ×1 files · ×1 uses

```ts
export async function renameZettelkastenFolder(folder: string, to: string): Promise<void>
```

**`reopenFindings`** · `src/frontend/lib/client/api/findings.ts:40-42` · function · ×1 files · ×1 uses

```ts
export async function reopenFindings(repo: string, findings: readonly FindingRef[]): Promise<void>
```

**`replaceScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function replaceScheduledTask(taskId: string, task: TaskDefinition): Promise<ScheduledTask>
```

**`resetProviderUsage`** · `src/frontend/lib/client/api/system.ts:23-26` · function · ×1 files · ×1 uses

```ts
export async function resetProviderUsage(account: string, grantId: string, requestId: string): Promise<string>
```

Spend a banked rate-limit reset of `account`, which Pi must still use; a repeated `requestId` spends it once.

**`reviewThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:24-26` · function · ×1 files · ×1 uses

```ts
export function reviewThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Start the review of the thread's workspace.

**`revokeShare`** · `src/frontend/lib/client/api/shareLinks.ts:33-36` · function · ×1 files · ×1 uses

```ts
export async function revokeShare(target: ShareTarget): Promise<void>
```

**`runScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:23-25` · function · ×1 files · ×1 uses

```ts
export function runScheduledTask(taskId: string): Promise<ScheduledTask>
```

**`runThreadShell`** · `src/frontend/lib/client/api/threads.ts:166-169` · function · ×1 files · ×1 uses

```ts
export function runThreadShell(threadId: ThreadId, command: string, context: boolean): Promise<ThreadShellRun>
```

Run a shell command in the thread's folder, recorded as a UI part; with `context` (`!`) its output goes with the next send.

**`saveClaudeApiKey`** · `src/frontend/lib/client/api/system.ts:46-48` · function · ×1 files · ×1 uses

```ts
export async function saveClaudeApiKey(account: string, key: string, monthlyUsd: number, renewalDay: number): Promise<void>
```

Store or replace the API key of `account`; its credit of `monthlyUsd` renews on `renewalDay` of each month.

**`saveMachines`** · `src/frontend/lib/client/api/system.ts:139-141` · function · ×1 files · ×1 uses

```ts
export async function saveMachines(machines: Machine[]): Promise<Machine[]>
```

Replace the whole list.

**`saveModelDefaults`** · `src/frontend/lib/client/api/models.ts:29-31` · function · ×1 files · ×1 uses

```ts
export async function saveModelDefaults(defaults: ModelDefaults): Promise<ModelsResponse>
```

**`saveModelProviders`** · `src/frontend/lib/client/api/models.ts:14-19` · function · ×1 files · ×1 uses

```ts
export async function saveModelProviders(providers: ModelProvider[]): Promise<ModelsResponse>
```

**`saveModelTabOrder`** · `src/frontend/lib/client/api/models.ts:21-23` · function · ×1 files · ×1 uses

```ts
export async function saveModelTabOrder(order: string[]): Promise<ModelsResponse>
```

**`savePrompt`** · `src/frontend/lib/client/api/models.ts:56-58` · function · ×1 files · ×1 uses

```ts
export async function savePrompt(slug: string, content: string): Promise<{ slug: string; name: string }>
```

Save the prompt `slug`, over the stored one when it exists.

**`savePromptOrder`** · `src/frontend/lib/client/api/models.ts:65-67` · function · ×1 files · ×1 uses

```ts
export async function savePromptOrder(order: string[]): Promise<void>
```

**`searchRootFiles`** · `src/frontend/lib/client/api/fileroots.ts:15-18` · function · ×1 files · ×2 uses

```ts
export async function searchRootFiles(query: string, folder: string | null, signal?: AbortSignal): Promise<RootFile[]>
```

The files that match `query` best, ranked on the host; only those in `folder` when given. A blank query prepares the next search.

**`searchThreads`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-searchThreads)

**`searchThreads`** · `src/frontend/lib/client/api/threads.ts:77-79` · function · ×1 files · ×1 uses

```ts
export function searchThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

**`selectThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:44-46` · function · ×1 files · ×1 uses

```ts
export function selectThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Start the preview of the thread's open workspace: the user opens it.

**`sendPageRecords`** · `src/frontend/lib/client/api/perf.ts:22-24` · function · ×1 files · ×1 uses

```ts
export async function sendPageRecords(records: PageRecord[], isAgent: boolean, { keepalive = false } = {}): Promise<void>
```

Store 1 to 200 `records`; `isAgent`: an agent's browser measured them. `keepalive` outlives the page, up to 64 KiB.

**`setProjectArchived`** · `src/frontend/lib/client/api/projects.ts:34-36` · function · ×1 files · ×1 uses

```ts
export async function setProjectArchived(slug: string, archived: boolean): Promise<void>
```

**`shareLinkUrl`** · `src/frontend/lib/client/api/shareLinks.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function shareLinkUrl(secret: string): string
```

The page opening a link. The secret rides in the fragment, which browsers never send to the page's host.

**`sharedCanvasEndpoint`** · `src/frontend/lib/client/api/shareLinks.ts:46-48` · function · ×1 files · ×1 uses

```ts
export function sharedCanvasEndpoint(secret: string): CanvasEndpoint
```

**`sharedContentUrl`** · `src/frontend/lib/client/api/shareLinks.ts:42-44` · function · ×1 files · ×1 uses

```ts
export function sharedContentUrl(secret: string): string
```

**`shutdownKernel`** · `src/frontend/lib/client/api/jupyter.ts:16-18` · function · ×1 files · ×1 uses

```ts
export function shutdownKernel(path: string): Promise<void>
```

Shut the kernel of the notebook at `path` down, whether or not one runs.

**`signOut`** · `src/frontend/lib/client/api/logins.ts:36-38` · function · ×1 files · ×1 uses

```ts
export async function signOut(login: string): Promise<void>
```

**`startFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:49-51` · function · ×1 files · ×1 uses

```ts
export function startFactoryPreview(id: string): Promise<FactoryPreview>
```

**`startFindingsCleanUp`** · `src/frontend/lib/client/api/findings.ts:44-46` · function · ×1 files · ×1 uses

```ts
export async function startFindingsCleanUp(repo: string): Promise<void>
```

**`startKernel`** · `src/frontend/lib/client/api/jupyter.ts:11-13` · function · ×1 files · ×2 uses

```ts
export function startKernel(path: string, name: string): Promise<RunningKernel>
```

Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one.

**`startRedeploy`** · `src/frontend/lib/client/api/system.ts:117-119` · function · ×1 files · ×1 uses

```ts
export async function startRedeploy(): Promise<void>
```

Start the production redeploy, the backend restarts shortly after. Host-access logins only.

**`startSignIn`** · `src/frontend/lib/client/api/logins.ts:18-20` · function · ×1 files · ×1 uses

```ts
export async function startSignIn(login: string, method: LoginMethod): Promise<SignInFlow>
```

Start a sign-in, which cancels a running one of the same login. It asks nothing yet: read it again for its questions.

**`steerThreadMessage`** · `src/frontend/lib/client/api/threads.ts:250-253` · function · ×1 files · ×1 uses

```ts
export function steerThreadMessage(threadId: ThreadId, messageId: string): Promise<void>
```

Give a waiting follow-up to the running turn; refused as `takeBackThreadMessage`.

**`stopFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:53-55` · function · ×1 files · ×1 uses

```ts
export function stopFactoryPreview(id: string): Promise<FactoryPreview>
```

**`stopThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:54-56` · function · ×1 files · ×1 uses

```ts
export function stopThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Stop the preview until the user or the agent opens it again.

**`storeWorkbenchDiagram`** · `src/frontend/lib/client/api/workbench.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchDiagram(path: string, name: string, drawing: { svg: string; width: number; height: number }): Promise<StoredImage>
```

Store a diagram's drawing (`drawDiagramForPrint`) as PDF next to the LaTeX file at *path*, its file named after *name*.

**`storeWorkbenchImage`** · `src/frontend/lib/client/api/workbench.ts:31-35` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchImage(path: string, image: Blob): Promise<StoredImage>
```

Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder path and the line to insert.

**`storeWorkbenchPlot`** · `src/frontend/lib/client/api/workbench.ts:38-40` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchPlot(path: string, plot: string): Promise<StoredImage>
```

Store the saved plot *plot* as a still image next to the workbench file at *path*: a PDF for LaTeX, a PNG for Markdown.

**`storeZettelkastenPlot`** · `src/frontend/lib/client/api/zettelkasten.ts:33-35` · function · ×1 files · ×1 uses

```ts
export async function storeZettelkastenPlot(plot: string): Promise<string>
```

Store the saved plot *plot* as a still image for the notes, resolving to the Markdown that shows it in any of them.

**`submitCanvasMutations`** · `src/frontend/lib/client/api/canvases.ts:51-53` · function · ×1 files · ×1 uses

```ts
export async function submitCanvasMutations(endpoint: CanvasEndpoint, mutations: CanvasMutation[]): Promise<{ revision: number }>
```

Resolves with the revision holding these mutations; the stream delivers their content.

**`switchClaudeAccount`** · `src/frontend/lib/client/api/system.ts:29-31` · function · ×1 files · ×1 uses

```ts
export async function switchClaudeAccount(account: string): Promise<void>
```

Have Pi use another subscription, on every host and in running threads too.

**`takeBackThreadMessage`** · `src/frontend/lib/client/api/threads.ts:244-247` · function · ×1 files · ×2 uses

```ts
export function takeBackThreadMessage(threadId: ThreadId, messageId: string): Promise<TakenBackMessage>
```

Take a waiting message off the queue and answer its content; 409 once the agent is taking it, 404 once it is gone.

**`threadImageUrl`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-threadImageUrl)

**`threadImageUrl`** · `src/frontend/lib/client/api/threads.ts:38-41` · function · ×1 files · ×1 uses

```ts
export function threadImageUrl(threadId: ThreadId, image: ImageRef): string
```

URL of an image a transcript item refers to, usable as an `<img>` src; the backend serves it as the ref's type.

**`threadThumbnailUrl`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-threadThumbnailUrl)

**`threadThumbnailUrl`** · `src/frontend/lib/client/api/threads.ts:44-46` · function · ×1 files · ×1 uses

```ts
export function threadThumbnailUrl(imageUrl: string): string
```

URL of a small preview of the engine's image at `imageUrl` (`threadImageUrl`), sharp up to 200 CSS px at a phone's density.

**`topicTree`** · `src/frontend/lib/client/api/memory.ts:7-9` · function · ×1 files · ×1 uses

```ts
export async function topicTree(path?: string): Promise<TopicNode[]>
```

The topics below `path` with all levels under them, the whole tree without it.

**`transcribeDictation`** · `src/frontend/lib/client/api/system.ts:110-114` · function · ×1 files · ×2 uses

```ts
export async function transcribeDictation(wav: Blob): Promise<string>
```

Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence.

**`updateUserSettings`** · `src/frontend/lib/client/api/system.ts:95-97` · function · ×1 files · ×2 uses

```ts
export async function updateUserSettings(changes: UserSettingsData): Promise<UserSettingsData>
```

Change the named settings; `null` resets one to its default. Returns the stored settings. Outlives the page, for changes stored as it closes.

**`writeDocument`** · `src/frontend/lib/client/api/documents.ts:72-76` · function · ×1 files · ×1 uses

```ts
export async function writeDocument(slug: string, name: string, content: string, base: string | undefined): Promise<ProjectDocument & { content?: string }>
```

Save the document `name`, over the stored one when it exists.
- With `base`, the text `content` was made from, changes the document got since are merged in and the stored text is
  answered; an `ApiError` of status 409 when they cannot be, nothing is written then

**`writeReference`** · `src/frontend/lib/client/api/references.ts:44-50` · function · ×1 files · ×1 uses

```ts
export async function writeReference(path: string, content: string, base: string | undefined): Promise<string>
```

Save `content` to the source of the text reference `path` (an `Attachment.vaultPath`) and tell every open view of it.

- Mount files in place, project documents (`project/<slug>/document/<name>`) and loose notes (`note/<name>`) by name, architecture sources in their workspace, whose shared value is updated
- `base` is the text `content` was made from: changes the source got since are merged in, an `ApiError` of status 409 when
  they cannot be, nothing is written then
- Answers the text the source holds afterwards
- Stored documents are announced (`announceFileChange`), the file watch reports mount files
- Throws for sources that are not text documents (PDFs, images), so a text edit never overwrites them

**`zettelkastenFolders`** · `src/frontend/lib/client/api/zettelkasten.ts:43-45` · function · ×1 files · ×1 uses

```ts
export async function zettelkastenFolders(signal?: AbortSignal): Promise<string[]>
```

The names of all folders, the empty ones too.

**`zettelkastenNotes`** · `src/frontend/lib/client/api/zettelkasten.ts:11-13` · function · ×1 files · ×2 uses

```ts
export async function zettelkastenNotes(query: string, signal?: AbortSignal): Promise<ZettelkastenEntry[]>
```

The notes that hold every word of `query`, the last changed first; all of them for an empty one.
